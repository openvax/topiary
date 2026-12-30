"""Shared pytest configuration."""

import ctypes
import gc
import sys

import pytest


def _malloc_trim() -> None:
    """Return freed glibc heap arenas to the OS on Linux CI runners."""
    if sys.platform != "linux":
        return
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def _seq_data_loaded(genome, attr: str) -> bool:
    seq_data = genome.__dict__.get(attr)
    if seq_data is None or not hasattr(seq_data, "__dict__"):
        return False
    return seq_data.__dict__.get("_fasta_dictionary") is not None


def _genome_has_object_caches(genome) -> bool:
    raw = getattr(genome, "__dict__", {})
    if any(bool(raw.get(attr)) for attr in ("_genes", "_transcripts", "_exons")):
        return True
    return raw.get("_db") is not None


_OPEN_TEMP_GENOMES: list = []


def register_temp_genome(genome):
    """Track a temporary test pyensembl.Genome so its SQLite handle closes before GC."""
    _OPEN_TEMP_GENOMES.append(genome)
    return genome


def _close_registered_temp_genomes() -> None:
    while _OPEN_TEMP_GENOMES:
        genome = _OPEN_TEMP_GENOMES.pop()
        db = getattr(genome, "__dict__", {}).get("_db")
        close = getattr(db, "close", None)
        if callable(close):
            close()


def _release_loaded_pyensembl_caches() -> None:
    """Evict heavy PyEnsembl in-memory caches between test modules (#939).

    Never imports ``pyensembl`` or triggers lazy properties on unloaded
    genomes, so collection and offline reference audits remain untouched.
    Always clears lightweight object/DB query caches; evicts the multi-GB
    transcript FASTA dict (or all sequence caches when multiple releases are
    resident simultaneously) and trims glibc arenas on Linux.
    """
    _close_registered_temp_genomes()
    pyensembl = sys.modules.get("pyensembl")
    if pyensembl is None:
        return

    genomes = []
    seen: set[int] = set()
    release_cls = getattr(pyensembl, "EnsemblRelease", None)
    cache = getattr(release_cls, "_genome_cache", None)
    if cache is not None:
        for genome in list(cache.values()):
            if id(genome) not in seen:
                seen.add(id(genome))
                genomes.append(genome)
    for attr in ("ensembl_grch37", "ensembl_grch38"):
        genome = getattr(pyensembl, attr, None)
        if genome is not None and id(genome) not in seen:
            seen.add(id(genome))
            genomes.append(genome)

    loaded_fasta_genomes = [
        g for g in genomes
        if _seq_data_loaded(g, "_transcript_sequences") or _seq_data_loaded(g, "_protein_sequences")
    ]
    multiple_genomes_resident = len(loaded_fasta_genomes) > 1
    reclaimed = False

    for genome in genomes:
        raw = getattr(genome, "__dict__", None)
        if not isinstance(raw, dict):
            continue
        has_transcript_fasta = _seq_data_loaded(genome, "_transcript_sequences")
        has_protein_fasta = _seq_data_loaded(genome, "_protein_sequences")
        has_objects = _genome_has_object_caches(genome)
        if not (has_transcript_fasta or has_protein_fasta or has_objects):
            continue

        if multiple_genomes_resident or has_transcript_fasta:
            clear_cache = getattr(genome, "clear_cache", None)
            if callable(clear_cache):
                clear_cache()
                reclaimed = True
        elif has_objects:
            for attr in ("_genes", "_transcripts", "_exons"):
                obj_cache = raw.get(attr)
                if isinstance(obj_cache, dict) and obj_cache:
                    obj_cache.clear()
                    reclaimed = True
            db = raw.get("_db")
            clear_db = getattr(db, "clear_cache", None)
            if callable(clear_db):
                clear_db()
                reclaimed = True

    if reclaimed:
        gc.collect()
        _malloc_trim()


@pytest.fixture(scope="module", autouse=True)
def _reclaim_pyensembl_memory_after_module():
    yield
    _release_loaded_pyensembl_caches()


@pytest.fixture(scope="module")
def additional_indel_rna(tmp_path_factory):
    """Load the pinned GLIS3/KTN1 records only when an integration test runs."""
    from .osteosarc_helpers import load_osteosarc

    return load_osteosarc(tmp_path_factory.mktemp("two-indels"), "osteosarc_indels")


@pytest.fixture(scope="module")
def cancer_test_variants():
    """Real BRAF V600E and TP53 R248W variants, constructed only on demand."""
    from varcode import Variant, VariantCollection
    from pyensembl import ensembl_grch38

    return VariantCollection([
        # COSMIC mutation entries 476 (BRAF) and 10656 (TP53).
        Variant(7, 140753336, "A", "T", ensembl_grch38),
        Variant(17, 7674221, "G", "A", ensembl_grch38),
    ])


@pytest.fixture(scope="module")
def cancer_test_effects(cancer_test_variants):
    """Compute real variant effects during fixture setup, never collection."""
    return cancer_test_variants.effects()


def pytest_configure(config):
    """Refresh installed indexes once before collection and xdist worker startup."""
    import os

    if hasattr(config, "workerinput") or config.option.collectonly or "PYTEST_CURRENT_TEST" in os.environ:
        return

    from pyensembl import EnsemblRelease, ensembl_grch38

    releases = (("human", 75), ("human", ensembl_grch38.release))
    for species, release in releases:
        with EnsemblRelease(release, species=species) as genome:
            # Missing or read-only installations may be intentional. Never download here.
            state = genome.inspect_data()
            if not state["installed"]:
                continue
            database = state["files"]["gtf_index"].path
            if os.access(database, os.W_OK) and os.access(os.path.dirname(database), os.W_OK):
                genome.upgrade_index()
