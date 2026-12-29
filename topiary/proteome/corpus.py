"""Stage 1: Species-general proteome corpus selection and lossless multi-context extraction (#956).

Resolves reference Ensembl proteomes (via ``pyensembl``), optional noncanonical
ORFs and viral catalogs (via ``orfdata``), custom FASTA/GTF proteomes, plain
sequence dictionaries, or pre-extracted somatic peptide tables into a single
deduplicated :class:`ProteomeCorpus` with full ``(protein_id, transcript_id,
gene_id, gene_symbol, biotype, orf_source, protein_length, seq_id)``
provenance.

Multi-context peptide extraction iterates one peptide length ``L`` at a time so
genome-wide scans (e.g. 245k Ensembl proteins, 6M+ distinct 15-aa flanking
contexts) remain bounded in host memory while preserving every distinct
``(peptide, n_flank, c_flank)`` context and auditing skipped non-standard amino
acids.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pyensembl import normalize_species_name

from ..amino_acids import AMINO_ACIDS
from ..inputs import read_fasta
from ..protein_synthesis import (
    NONCODING_TRANSCRIPT_BIOTYPES,
    normalize_transcript_id,
)
from ..sources import ensembl_genome

logger = logging.getLogger(__name__)

CANONICAL_AMINO_ACID_SET: frozenset[str] = frozenset(AMINO_ACIDS)

PROTEIN_CATALOG_COLUMNS: tuple[str, ...] = (
    "protein_id",
    "transcript_id",
    "gene_id",
    "gene_symbol",
    "biotype",
    "orf_source",
    "protein_length",
    "seq_id",
    "sequence",
)

OCCURRENCE_COLUMNS: tuple[str, ...] = (
    "peptide",
    "seq_id",
    "start_pos",
    "n_flank",
    "c_flank",
)


@dataclass(frozen=True)
class ProteomeCorpus:
    """Resolved proteome catalog and optional spliced-transcript or pre-extracted peptide tables.

    Attributes
    ----------
    proteins_df : pandas.DataFrame
        One row per ``(protein_id, transcript_id, orf_source)`` mapping with
        deterministic integer ``seq_id`` deduplicating identical amino-acid
        sequences while retaining every encoding transcript for downstream
        ``peptide_tpm`` and synthesis-rate aggregation.
    transcripts_df : pandas.DataFrame or None
        Optional spliced mRNA table with ``transcript_id``, ``tx_sequence``,
        ``utr5_size``, ``cds_size`` (and optional ``gene_id``, ``gene_symbol``,
        ``biotype``) used for live ``orfdata`` translation-efficiency scoring.
    preextracted_peptides_df : pandas.DataFrame or None
        Optional pre-extracted candidate peptide+flank table supplied via
        ``--input-peptides`` (standalone somatic mutant / custom table mode).
    extra_peptides_df : pandas.DataFrame or None
        Optional additive mutant peptide+flank overlay supplied via
        ``--extra-peptides`` composed ON TOP of a reference proteome.
    extra_fragments : tuple
        Optional additive somatic mutant :class:`topiary.ProteinFragment`
        overlays translated from ``--extra-variants`` (VCF/MAF/VariantCollection).
    provenance : dict
        JSON-serializable provenance metadata recorded in ``manifest.json``
        (species, assembly, Ensembl release, ``orfdata`` version and ncORF
        sources, custom input SHA-256 digests, and corpus counts).
    """

    proteins_df: pd.DataFrame
    transcripts_df: pd.DataFrame | None = None
    preextracted_peptides_df: pd.DataFrame | None = None
    extra_peptides_df: pd.DataFrame | None = None
    extra_fragments: tuple[Any, ...] = ()
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def is_preextracted(self) -> bool:
        """Whether this corpus came from a pre-extracted peptide table."""
        return self.preextracted_peptides_df is not None

    @property
    def unique_sequences(self) -> pd.DataFrame:
        """Return unique ``(seq_id, sequence, protein_length)`` rows sorted by ``seq_id``."""
        if self.proteins_df.empty:
            return pd.DataFrame(columns=["seq_id", "sequence", "protein_length"])
        return (
            self.proteins_df[["seq_id", "sequence", "protein_length"]]
            .drop_duplicates(subset=["seq_id"])
            .sort_values("seq_id", kind="mergesort")
            .reset_index(drop=True)
        )


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file using 1 MiB streaming chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strip_id_version(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if "." in text and text.upper().startswith("ENS"):
        head, tail = text.rsplit(".", 1)
        if tail.isdigit():
            return head
        if "_" in tail and tail.split("_", 1)[0].isdigit():
            suffix = tail.split("_", 1)[1]
            return f"{head}_{suffix}"
    return text


def _assign_seq_ids(rows_df: pd.DataFrame) -> pd.DataFrame:
    """Assign deterministic integer ``seq_id`` values to identical protein sequences."""
    if rows_df.empty:
        return pd.DataFrame(columns=list(PROTEIN_CATALOG_COLUMNS))
    df = rows_df.copy()
    df["sequence"] = df["sequence"].astype(str).str.strip().str.upper().str.rstrip("*")
    df = df[df["sequence"].str.len() > 0].reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(columns=list(PROTEIN_CATALOG_COLUMNS))
    df["protein_length"] = df["sequence"].str.len().astype("int64")
    # Deterministic integer seq_id assignment ordered by first appearance after sorting
    # by (protein_id, transcript_id, orf_source) so identical corpora yield identical IDs.
    df = df.sort_values(
        ["protein_id", "transcript_id", "orf_source", "sequence"],
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)
    unique_seqs = pd.Index(df["sequence"].drop_duplicates())
    seq_to_id = {seq: idx for idx, seq in enumerate(unique_seqs)}
    df["seq_id"] = df["sequence"].map(seq_to_id).astype("int64")
    for col in PROTEIN_CATALOG_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[list(PROTEIN_CATALOG_COLUMNS)].reset_index(drop=True)


def _filter_biotypes(
    df: pd.DataFrame,
    *,
    biotypes: Sequence[str] | None,
    exclude_noncoding: bool,
) -> pd.DataFrame:
    if df.empty or "biotype" not in df.columns:
        return df
    lowered = df["biotype"].fillna("").astype(str).str.strip().str.lower()
    if biotypes is not None:
        allowed = {str(b).strip().lower() for b in biotypes if str(b).strip()}
        if not allowed:
            raise ValueError("biotypes cannot be empty when specified.")
        mask = lowered.isin(allowed)
        return df.loc[mask].reset_index(drop=True)
    if exclude_noncoding:
        mask = (lowered == "") | (~lowered.isin(NONCODING_TRANSCRIPT_BIOTYPES))
        return df.loc[mask].reset_index(drop=True)
    return df


def _load_ensembl_protein_rows(
    genome: Any,
    *,
    include_transcript_sequences: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Load Ensembl protein-to-transcript-to-gene provenance using bulk SQLite CDS queries.

    Handles Ensembl 115's unversioned ``protein_id`` in the SQLite ``CDS`` table
    versus versioned ``ENSP...version`` FASTA keys so 100% of annotated proteins
    resolve to their exact transcript and gene provenance.
    """
    db = getattr(genome, "db", None)
    conn = getattr(db, "connection", None)
    protein_sequences = getattr(genome, "protein_sequences", None)
    fasta_dict = (
        getattr(protein_sequences, "fasta_dictionary", None)
        if protein_sequences is not None
        else None
    )

    records: list[dict[str, Any]] = []
    if db is not None and conn is not None and isinstance(fasta_dict, Mapping):
        try:
            # Index unversioned protein IDs -> FASTA sequences once in O(N).
            unversioned_fasta: dict[str, str] = {}
            for raw_key, seq in fasta_dict.items():
                if not seq:
                    continue
                unversioned_fasta.setdefault(str(raw_key), str(seq))
                stripped = _strip_id_version(raw_key)
                if stripped:
                    unversioned_fasta.setdefault(stripped, str(seq))

            column_exists = getattr(db, "column_exists", None)
            has_pver = bool(callable(column_exists) and column_exists("CDS", "protein_version"))
            has_tver = bool(callable(column_exists) and column_exists("CDS", "transcript_version"))
            has_tbiotype = bool(
                callable(column_exists) and column_exists("transcript", "biotype")
            )
            has_tgene = bool(
                callable(column_exists) and column_exists("transcript", "gene_name")
            )
            biotype_by_tx: dict[str, str] = {}
            if has_tbiotype:
                for tx_id, bt in conn.execute(
                    "SELECT DISTINCT transcript_id, biotype FROM transcript "
                    "WHERE transcript_id IS NOT NULL AND transcript_id != ''"
                ).fetchall():
                    biotype_by_tx[str(tx_id)] = str(bt or "")
            gene_name_by_tx: dict[str, str] = {}
            if has_tgene:
                for tx_id, gname in conn.execute(
                    "SELECT DISTINCT transcript_id, gene_name FROM transcript "
                    "WHERE transcript_id IS NOT NULL AND transcript_id != ''"
                ).fetchall():
                    gene_name_by_tx[str(tx_id)] = str(gname or "")

            select_cols = ["protein_id", "transcript_id", "gene_id", "gene_name"]
            if has_pver:
                select_cols.append("protein_version")
            if has_tver:
                select_cols.append("transcript_version")
            query = (
                f"SELECT DISTINCT {', '.join(select_cols)} FROM CDS "
                "WHERE protein_id IS NOT NULL AND protein_id != ''"
            )
            for row in conn.execute(query).fetchall():
                row_map = dict(zip(select_cols, row, strict=True))
                pid = str(row_map["protein_id"])
                pver = str(row_map.get("protein_version") or "").strip()
                tid_raw = str(row_map.get("transcript_id") or "").strip()
                tver = str(row_map.get("transcript_version") or "").strip()
                versioned_tid = f"{tid_raw}.{tver}" if (tid_raw and tver) else tid_raw
                gid = str(row_map.get("gene_id") or "").strip()
                gsym = str(row_map.get("gene_name") or gene_name_by_tx.get(tid_raw, "") or "").strip()
                biotype = biotype_by_tx.get(tid_raw, "")

                seq = None
                if pver:
                    seq = fasta_dict.get(f"{pid}.{pver}")
                if seq is None:
                    seq = fasta_dict.get(pid) or unversioned_fasta.get(_strip_id_version(pid))
                if not seq:
                    seq = genome.protein_sequence(pid)
                if not seq:
                    continue
                records.append({
                    "protein_id": pid,
                    "transcript_id": versioned_tid or tid_raw,
                    "gene_id": gid,
                    "gene_symbol": gsym,
                    "biotype": biotype,
                    "orf_source": "ensembl",
                    "sequence": str(seq),
                })
        except Exception as exc:
            logger.debug("Bulk SQLite CDS query fell back to pyensembl API: %s", exc)
            records = []

    if not records:
        for pid in genome.protein_ids():
            seq = genome.protein_sequence(pid)
            if not seq:
                continue
            tid = ""
            gid = ""
            gsym = ""
            biotype = ""
            try:
                tx = genome.transcript_by_protein_id(pid)
                tid = str(getattr(tx, "id", "") or "")
                gid = str(getattr(tx, "gene_id", "") or "")
                gsym = str(getattr(tx, "gene_name", "") or "")
                biotype = str(getattr(tx, "biotype", "") or "")
            except Exception:
                try:
                    gid = str(genome.gene_id_of_protein_id(pid) or "")
                except Exception:
                    gid = ""
            records.append({
                "protein_id": str(pid),
                "transcript_id": tid,
                "gene_id": gid,
                "gene_symbol": gsym,
                "biotype": biotype,
                "orf_source": "ensembl",
                "sequence": str(seq),
            })

    proteins_df = pd.DataFrame(records)
    transcripts_df: pd.DataFrame | None = None
    if include_transcript_sequences and not proteins_df.empty:
        tx_rows: list[dict[str, Any]] = []
        seen_tids: set[str] = set()
        for tid in proteins_df["transcript_id"].tolist():
            stable_tid = normalize_transcript_id(tid)
            if not stable_tid or stable_tid in seen_tids:
                continue
            seen_tids.add(stable_tid)
            try:
                tx = genome.transcript_by_id(stable_tid)
                cdna = getattr(tx, "sequence", None)
                if not cdna or not getattr(tx, "complete", False):
                    continue
                start_offsets = getattr(tx, "start_codon_spliced_offsets", None)
                stop_offsets = getattr(tx, "stop_codon_spliced_offsets", None)
                if not start_offsets or not stop_offsets:
                    continue
                utr5_size = int(min(start_offsets))
                cds_end = int(max(stop_offsets)) + 1
                cds_size = cds_end - utr5_size
                if utr5_size < 0 or cds_size <= 0 or cds_end > len(cdna):
                    continue
                tx_rows.append({
                    "transcript_id": str(tid),
                    "gene_id": str(getattr(tx, "gene_id", "") or ""),
                    "gene_symbol": str(getattr(tx, "gene_name", "") or ""),
                    "biotype": str(getattr(tx, "biotype", "") or ""),
                    "tx_sequence": str(cdna).upper(),
                    "utr5_size": utr5_size,
                    "cds_size": cds_size,
                    "utr3_size": len(cdna) - cds_end,
                })
            except Exception:
                continue
        if tx_rows:
            transcripts_df = pd.DataFrame(tx_rows)

    return proteins_df, transcripts_df


def _load_orfdata_ncorfs(
    *,
    genome: Any,
    species: str,
    nc_orf_sources: str | Sequence[str],
    include_viral: bool,
    collections: Sequence[str] | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load noncanonical ORFs or viral catalogs from ``orfdata`` when requested."""
    import orfdata

    meta: dict[str, Any] = {
        "orfdata_version": getattr(orfdata, "__version__", "unknown"),
        "nc_orf_sources": (
            nc_orf_sources if isinstance(nc_orf_sources, str) else list(nc_orf_sources)
        ),
        "include_viral": bool(include_viral),
        "collections": list(collections) if collections is not None else [],
    }
    rows: list[dict[str, Any]] = []

    if nc_orf_sources != "none":
        load_catalog = getattr(orfdata, "load_catalog", None)
        if load_catalog is None:
            raise NotImplementedError(
                f"Installed orfdata {meta['orfdata_version']} does not expose load_catalog()."
            )
        norm_sp = normalize_species_name(species)
        catalog_kwargs: dict[str, Any] = {"species": norm_sp}
        if isinstance(nc_orf_sources, str) and nc_orf_sources in ("ms", "all"):
            catalog_kwargs["preset"] = nc_orf_sources
        elif not isinstance(nc_orf_sources, str):
            catalog_kwargs["sources"] = list(nc_orf_sources)
        try:
            catalog = load_catalog(**catalog_kwargs)
        except TypeError:
            catalog = load_catalog(species=norm_sp)
        records = getattr(catalog, "orfs", None) or getattr(catalog, "records", None) or catalog
        for rec in records:
            seq = getattr(rec, "protein_sequence", None) or getattr(rec, "sequence", None)
            if not seq:
                continue
            orf_id = str(getattr(rec, "orf_id", None) or getattr(rec, "id", "") or "")
            tx_id = str(getattr(rec, "transcript_id", "") or "")
            gene_id = str(getattr(rec, "gene_id", "") or "")
            gene_name = str(getattr(rec, "gene_name", None) or getattr(rec, "gene_symbol", "") or "")
            src = str(getattr(rec, "source", None) or getattr(rec, "orf_type", "orfdata_ncorf") or "orfdata_ncorf")
            rows.append({
                "protein_id": orf_id or f"ncorf:{tx_id}",
                "transcript_id": tx_id,
                "gene_id": gene_id,
                "gene_symbol": gene_name,
                "biotype": str(getattr(rec, "biotype", "ncorf") or "ncorf"),
                "orf_source": f"orfdata:{src}",
                "sequence": str(seq),
            })

    if include_viral or collections:
        viral_loader = getattr(orfdata, "load_viral_proteome", None)
        if viral_loader is None:
            viral_mod = getattr(orfdata, "viral", None)
            viral_loader = getattr(viral_mod, "load_viral_proteome", None) if viral_mod is not None else None
        if viral_loader is not None:
            viral_obj = viral_loader(collections=list(collections) if collections else None)
            viral_items = viral_obj.items() if isinstance(viral_obj, Mapping) else viral_obj
            for item in viral_items:
                if isinstance(item, tuple) and len(item) == 2:
                    pid, seq = item
                    rows.append({
                        "protein_id": str(pid),
                        "transcript_id": "",
                        "gene_id": "",
                        "gene_symbol": str(pid),
                        "biotype": "viral_orf",
                        "orf_source": "orfdata:viral",
                        "sequence": str(seq),
                    })
                else:
                    seq = getattr(item, "protein_sequence", None) or getattr(item, "sequence", None)
                    if not seq:
                        continue
                    pid = str(getattr(item, "protein_id", None) or getattr(item, "id", "viral_orf"))
                    rows.append({
                        "protein_id": pid,
                        "transcript_id": str(getattr(item, "transcript_id", "") or ""),
                        "gene_id": str(getattr(item, "gene_id", "") or ""),
                        "gene_symbol": str(getattr(item, "gene_name", "") or pid),
                        "biotype": "viral_orf",
                        "orf_source": "orfdata:viral",
                        "sequence": str(seq),
                    })

    return pd.DataFrame(rows), meta


def _load_preextracted_peptides(
    source: str | Path | pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load pre-extracted somatic/custom ``(peptide, n_flank, c_flank, ...)`` rows."""
    digest_map: dict[str, str] = {}
    if isinstance(source, pd.DataFrame):
        df = source.copy().reset_index(drop=True)
    else:
        path = Path(source).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"input_peptides file not found: {path}")
        digest_map[str(path)] = sha256_file(path)
        suffix = path.suffix.lower()
        if suffix in (".parquet", ".pq"):
            df = pd.read_parquet(path)
        elif suffix == ".csv":
            df = pd.read_csv(path)
        else:
            df = pd.read_csv(path, sep="\t")
        df = df.reset_index(drop=True)

    if "peptide" not in df.columns:
        raise ValueError(
            f"input_peptides table missing required 'peptide' column; found {list(df.columns)}."
        )
    df["peptide"] = df["peptide"].astype(str).str.strip().str.upper()
    if (df["peptide"] == "").any():
        raise ValueError("input_peptides contains empty peptide strings.")
    for flank_col in ("n_flank", "c_flank"):
        if flank_col not in df.columns:
            df[flank_col] = ""
        else:
            df[flank_col] = df[flank_col].fillna("").astype(str).str.strip().str.upper()
    if "orf_source" not in df.columns:
        if "antigen_class" in df.columns:
            df["orf_source"] = df["antigen_class"].fillna("somatic").astype(str)
        else:
            df["orf_source"] = "input_peptides"
    return df, digest_map


def _load_extra_proteins_overlay(
    extra_proteins: str | Path | Mapping[str, str],
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Load additive custom proteoform/fusion sequences (FASTA path or mapping)."""
    digests: dict[str, str] = {}
    if isinstance(extra_proteins, Mapping):
        seq_map = {str(k): str(v) for k, v in extra_proteins.items()}
    else:
        path = Path(extra_proteins).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"extra_proteins file not found: {path}")
        digests[str(path)] = sha256_file(path)
        seq_map = read_fasta(str(path))
    rows = [
        {
            "protein_id": str(pid),
            "transcript_id": "",
            "gene_id": "",
            "gene_symbol": "",
            "biotype": "extra_protein",
            "orf_source": "extra_protein",
            "sequence": str(seq),
        }
        for pid, seq in seq_map.items()
        if str(seq).strip()
    ]
    return pd.DataFrame(rows), digests


def _load_extra_variants_overlay(
    extra_variants: str | Path | Any,
    *,
    genome: Any = None,
) -> tuple[tuple[Any, ...], dict[str, str]]:
    """Resolve additive somatic variants (VCF/MAF/VariantCollection/ProteinFragments) into fragments."""
    from ..io_isovar import fragments_from_variants
    from ..protein_fragment import ProteinFragment

    digests: dict[str, str] = {}
    if isinstance(extra_variants, (str, Path)):
        path = Path(extra_variants).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"extra_variants file not found: {path}")
        digests[str(path)] = sha256_file(path)
        import varcode

        lower_name = path.name.lower()
        if lower_name.endswith(".maf") or lower_name.endswith(".maf.gz"):
            variants_obj = varcode.load_maf(str(path))
        else:
            variants_obj = varcode.load_vcf(
                str(path), genome=genome, parse_structural_variants=True
            )
        frags = fragments_from_variants(
            variants_obj,
            alignment_file=None,
            padding_around_mutation=30,
            all_isoforms=True,
        )
        return tuple(frags), digests

    # Already a single ProteinFragment or iterable of ProteinFragments
    if isinstance(extra_variants, ProteinFragment):
        return (extra_variants,), digests
    if isinstance(extra_variants, Iterable) and not isinstance(extra_variants, (bytes, Mapping)):
        items = list(extra_variants)
        if not items:
            return (), digests
        if all(isinstance(x, ProteinFragment) for x in items):
            return tuple(items), digests
        # Otherwise treat as iterable of varcode.Variant / VariantCollection
        frags = fragments_from_variants(
            items,
            alignment_file=None,
            padding_around_mutation=30,
            all_isoforms=True,
        )
        return tuple(frags), digests

    # varcode.VariantCollection or compatible object
    frags = fragments_from_variants(
        extra_variants,
        alignment_file=None,
        padding_around_mutation=30,
        all_isoforms=True,
    )
    return tuple(frags), digests


def load_proteome_corpus(
    *,
    species: str = "human",
    ensembl_release: int | None = None,
    assembly: str | None = None,
    genome: Any = None,
    nc_orf_sources: str | Sequence[str] = "none",
    include_viral: bool = False,
    collections: Sequence[str] | None = None,
    biotypes: Sequence[str] | None = None,
    exclude_noncoding: bool = True,
    proteome_fasta: str | Path | None = None,
    transcriptome_gtf: str | Path | None = None,
    transcript_fasta: str | Path | None = None,
    sequences: Mapping[str, str] | None = None,
    transcript_metadata: pd.DataFrame | None = None,
    input_peptides: str | Path | pd.DataFrame | None = None,
    extra_variants: str | Path | Any | None = None,
    extra_proteins: str | Path | Mapping[str, str] | None = None,
    extra_peptides: str | Path | pd.DataFrame | None = None,
    include_transcript_sequences: bool = False,
    orf_source: str = "custom",
) -> ProteomeCorpus:
    """Resolve an exact, provenance-bearing proteome corpus for whole-proteome scoring.

    Supports four mutually exclusive input sources (plus optional ``orfdata``
    ncORF/viral augmentation on reference corpora):

    1. **Pre-extracted somatic/custom peptide table** (``input_peptides``):
       Parquet/TSV/CSV or DataFrame with ``peptide`` and optional ``n_flank``,
       ``c_flank``, ``transcript_id``, ``gene_id``, ``alt_tpm``, ``wt_peptide``,
       ``mutation_summary``, and ``antigen_class``.
    2. **In-memory protein sequences** (``sequences``): ``dict[str, str]`` with
       optional ``transcript_metadata`` DataFrame mapping ``protein_id`` to
       ``transcript_id``, ``gene_id``, ``gene_symbol``, ``biotype``, and
       ``orf_source``.
    3. **Custom FASTA proteome** (``proteome_fasta``): plain or gzipped protein
       FASTA with optional ``transcriptome_gtf`` / ``transcript_fasta`` and
       SHA-256 input digests.
    4. **Reference Ensembl proteome** (default, or explicit ``genome``):
       resolves ``pyensembl.Genome`` for any species and release via
       :func:`topiary.ensembl_genome` (never hard-coding GRCh38) and optionally
       appends ``orfdata`` ncORF / viral catalogs.

    Parameters
    ----------
    species : str, default "human"
        Species name normalized via ``pyensembl.normalize_species_name``.
    ensembl_release : int, optional
        Ensembl release number (required for non-human reference proteomes).
    assembly : str, optional
        Genome assembly string (inferred from *genome* when available).
    genome : pyensembl.Genome, optional
        Explicit preloaded ``pyensembl.Genome`` instance.
    nc_orf_sources : {"none", "ms", "all"} or sequence of str, default "none"
        Optional ``orfdata`` noncanonical ORF sources to append.
    include_viral : bool, default False
        Whether to append ``orfdata`` viral ORFs.
    collections : sequence of str, optional
        Optional ``orfdata`` viral / custom collection names.
    biotypes : sequence of str, optional
        Explicit allowlist of transcript biotypes. When ``None`` and
        ``exclude_noncoding=True``, excludes :data:`NONCODING_TRANSCRIPT_BIOTYPES`.
    exclude_noncoding : bool, default True
        Exclude retained-intron, NMD, and non-coding biotypes by default.
    proteome_fasta : str or Path, optional
        Custom protein FASTA file path.
    transcriptome_gtf, transcript_fasta : str or Path, optional
        Optional companion transcriptome GTF / transcript FASTA paths recorded
        in provenance digests.
    sequences : mapping of str to str, optional
        In-memory mapping ``{protein_id: amino_acid_sequence}``.
    transcript_metadata : pandas.DataFrame, optional
        Optional protein/transcript metadata table joined onto *sequences* or
        *proteome_fasta* (and carrying optional spliced ``tx_sequence``,
        ``utr5_size``, ``cds_size`` columns for live translation scoring).
    input_peptides : str, Path, or pandas.DataFrame, optional
        Pre-extracted somatic/custom candidate peptide table.
    include_transcript_sequences : bool, default False
        When ``True`` on an Ensembl genome, extract spliced transcript
        ``tx_sequence``, ``utr5_size``, and ``cds_size`` for live ``orfdata``
        translation-efficiency scoring.
    orf_source : str, default "custom"
        Source label assigned to ``proteome_fasta`` or ``sequences`` inputs.

    Returns
    -------
    ProteomeCorpus
    """
    norm_species = normalize_species_name(species)
    input_sources = sum(
        x is not None for x in (input_peptides, sequences, proteome_fasta, genome)
    )
    if input_sources > 1:
        raise ValueError(
            "Specify at most one of input_peptides, sequences, proteome_fasta, or genome."
        )

    input_digests: dict[str, str] = {}
    for opt_path in (transcriptome_gtf, transcript_fasta):
        if opt_path is not None:
            p = Path(opt_path).expanduser()
            if not p.is_file():
                raise FileNotFoundError(f"Companion transcriptome file not found: {p}")
            input_digests[str(p)] = sha256_file(p)

    # Mode 1: pre-extracted somatic / custom peptide table (standalone mode)
    if input_peptides is not None:
        if any(x is not None for x in (extra_variants, extra_proteins, extra_peptides)):
            raise ValueError(
                "input_peptides runs in standalone pre-extracted mode; use "
                "extra_variants / extra_proteins / extra_peptides alongside a "
                "reference proteome instead of combining them with input_peptides."
            )
        pep_df, pep_digests = _load_preextracted_peptides(input_peptides)
        input_digests.update(pep_digests)
        transcripts_df = (
            transcript_metadata.copy().reset_index(drop=True)
            if transcript_metadata is not None
            else None
        )
        provenance: dict[str, Any] = {
            "corpus_mode": "input_peptides",
            "input_peptides": str(Path(input_peptides).expanduser())
            if isinstance(input_peptides, (str, Path))
            else None,
            "species": norm_species,
            "assembly": assembly,
            "ensembl_release": ensembl_release,
            "input_digests": input_digests,
            "input_peptide_rows": int(len(pep_df)),
            "unique_peptides": int(pep_df["peptide"].nunique()),
            "protein_count": 0,
            "unique_sequence_count": 0,
        }
        return ProteomeCorpus(
            proteins_df=pd.DataFrame(columns=list(PROTEIN_CATALOG_COLUMNS)),
            transcripts_df=transcripts_df,
            preextracted_peptides_df=pep_df,
            provenance=provenance,
        )

    transcripts_df = None
    orfdata_meta: dict[str, Any] = {}
    resolved_release = ensembl_release
    resolved_assembly = assembly
    resolved_genome = genome

    # Mode 2 or 3: custom FASTA or in-memory sequences
    if proteome_fasta is not None or sequences is not None:
        if proteome_fasta is not None:
            fasta_path = Path(proteome_fasta).expanduser()
            if not fasta_path.is_file():
                raise FileNotFoundError(f"proteome_fasta file not found: {fasta_path}")
            input_digests[str(fasta_path)] = sha256_file(fasta_path)
            seq_map = read_fasta(str(fasta_path))
            corpus_mode = "proteome_fasta"
        else:
            assert sequences is not None
            seq_map = {str(k): str(v) for k, v in sequences.items()}
            corpus_mode = "sequences"

        if transcript_metadata is not None and not transcript_metadata.empty:
            meta_df = transcript_metadata.copy().reset_index(drop=True)
            if "protein_id" not in meta_df.columns:
                raise ValueError(
                    "transcript_metadata must include a 'protein_id' column when paired with "
                    "sequences or proteome_fasta."
                )
            rows_list: list[dict[str, Any]] = []
            matched_pids: set[str] = set()
            for row in meta_df.to_dict(orient="records"):
                pid = str(row["protein_id"])
                seq = seq_map.get(pid) or seq_map.get(_strip_id_version(pid))
                if not seq:
                    continue
                matched_pids.add(pid)
                rows_list.append({
                    "protein_id": pid,
                    "transcript_id": str(row.get("transcript_id", "") or ""),
                    "gene_id": str(row.get("gene_id", "") or ""),
                    "gene_symbol": str(
                        row.get("gene_symbol", row.get("gene_name", "")) or ""
                    ),
                    "biotype": str(row.get("biotype", "") or ""),
                    "orf_source": str(row.get("orf_source", orf_source) or orf_source),
                    "sequence": str(seq),
                })
            for pid, seq in seq_map.items():
                if pid not in matched_pids:
                    rows_list.append({
                        "protein_id": pid,
                        "transcript_id": "",
                        "gene_id": "",
                        "gene_symbol": "",
                        "biotype": "",
                        "orf_source": orf_source,
                        "sequence": str(seq),
                    })
            raw_proteins_df = pd.DataFrame(rows_list)
            if {"transcript_id", "tx_sequence", "utr5_size", "cds_size"}.issubset(
                meta_df.columns
            ):
                transcripts_df = (
                    meta_df.drop_duplicates(subset=["transcript_id"])
                    .reset_index(drop=True)
                )
        else:
            raw_proteins_df = pd.DataFrame([
                {
                    "protein_id": pid,
                    "transcript_id": "",
                    "gene_id": "",
                    "gene_symbol": "",
                    "biotype": "",
                    "orf_source": orf_source,
                    "sequence": str(seq),
                }
                for pid, seq in seq_map.items()
            ])
    else:
        # Mode 4: Reference Ensembl proteome via pyensembl
        corpus_mode = "ensembl"
        resolved_genome = (
            genome if genome is not None else ensembl_genome(ensembl_release, species)
        )
        if resolved_release is None:
            resolved_release = getattr(resolved_genome, "release", None)
        if resolved_assembly is None:
            resolved_assembly = getattr(resolved_genome, "reference_name", None)
        raw_proteins_df, transcripts_df = _load_ensembl_protein_rows(
            resolved_genome,
            include_transcript_sequences=include_transcript_sequences,
        )

    # Optional orfdata ncORF / viral augmentation
    if nc_orf_sources != "none" or include_viral or collections:
        nc_df, orfdata_meta = _load_orfdata_ncorfs(
            genome=genome,
            species=norm_species,
            nc_orf_sources=nc_orf_sources,
            include_viral=include_viral,
            collections=collections,
        )
        if not nc_df.empty:
            raw_proteins_df = pd.concat([raw_proteins_df, nc_df], ignore_index=True)

    # Optional additive overlays (extra_proteins, extra_variants, extra_peptides)
    # composed cleanly ON TOP of the reference proteome (#962).
    n_extra_proteins = 0
    if extra_proteins is not None:
        ep_df, ep_digests = _load_extra_proteins_overlay(extra_proteins)
        input_digests.update(ep_digests)
        n_extra_proteins = int(len(ep_df))
        if not ep_df.empty:
            raw_proteins_df = pd.concat([raw_proteins_df, ep_df], ignore_index=True)

    extra_fragments: tuple[Any, ...] = ()
    if extra_variants is not None:
        extra_fragments, var_digests = _load_extra_variants_overlay(
            extra_variants,
            genome=resolved_genome,
        )
        input_digests.update(var_digests)

    extra_peptides_df: pd.DataFrame | None = None
    if extra_peptides is not None:
        extra_peptides_df, xp_digests = _load_preextracted_peptides(extra_peptides)
        input_digests.update(xp_digests)
        extra_peptides_df = extra_peptides_df.copy()
        if "context_source" not in extra_peptides_df.columns:
            extra_peptides_df["context_source"] = "somatic_variant"
        if "is_mutant" not in extra_peptides_df.columns:
            extra_peptides_df["is_mutant"] = True

    filtered_df = _filter_biotypes(
        raw_proteins_df,
        biotypes=biotypes,
        exclude_noncoding=exclude_noncoding,
    )
    proteins_df = _assign_seq_ids(filtered_df)
    n_unique_seqs = int(proteins_df["seq_id"].nunique()) if not proteins_df.empty else 0
    n_transcripts = (
        int(proteins_df["transcript_id"].replace("", pd.NA).dropna().nunique())
        if not proteins_df.empty
        else 0
    )

    provenance = {
        "corpus_mode": corpus_mode,
        "proteome_fasta": str(Path(proteome_fasta).expanduser()) if proteome_fasta is not None else None,
        "transcriptome_gtf": str(Path(transcriptome_gtf).expanduser()) if transcriptome_gtf is not None else None,
        "transcript_fasta": str(Path(transcript_fasta).expanduser()) if transcript_fasta is not None else None,
        "extra_variants": str(Path(extra_variants).expanduser()) if isinstance(extra_variants, (str, Path)) else None,
        "extra_proteins": str(Path(extra_proteins).expanduser()) if isinstance(extra_proteins, (str, Path)) else None,
        "extra_peptides": str(Path(extra_peptides).expanduser()) if isinstance(extra_peptides, (str, Path)) else None,
        "species": norm_species,
        "assembly": resolved_assembly,
        "ensembl_release": resolved_release,
        "exclude_noncoding": bool(exclude_noncoding),
        "biotypes": list(biotypes) if biotypes is not None else None,
        "input_digests": input_digests,
        "protein_count": int(len(proteins_df)),
        "unique_sequence_count": n_unique_seqs,
        "transcript_count": n_transcripts,
        "extra_protein_count": n_extra_proteins,
        "extra_variant_fragment_count": len(extra_fragments),
        "extra_peptide_rows": int(len(extra_peptides_df)) if extra_peptides_df is not None else 0,
        **orfdata_meta,
    }
    return ProteomeCorpus(
        proteins_df=proteins_df,
        transcripts_df=transcripts_df,
        preextracted_peptides_df=None,
        extra_peptides_df=extra_peptides_df,
        extra_fragments=extra_fragments,
        provenance=provenance,
    )


def _normalize_lengths(lengths: Sequence[int]) -> tuple[int, ...]:
    if not lengths:
        raise ValueError("lengths must contain at least one positive integer.")
    cleaned: list[int] = []
    for raw in lengths:
        if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
            raise ValueError(f"Peptide length must be an integer, got {raw!r}.")
        val = int(raw)
        if val < 1:
            raise ValueError(f"Peptide length must be >= 1, got {val}.")
        if val not in cleaned:
            cleaned.append(val)
    return tuple(sorted(cleaned))


def _is_canonical_aa_string(text: str) -> bool:
    return bool(text) and set(text).issubset(CANONICAL_AMINO_ACID_SET)


def _classify_context_source(orf_source: Any) -> str:
    text = str(orf_source or "").strip().lower()
    if text == "extra_protein":
        return "extra_protein"
    if text == "somatic_variant":
        return "somatic_variant"
    if text == "orfdata:viral" or "viral" in text:
        return "viral"
    if text.startswith("orfdata:") or text == "ncorf":
        return "ncorf"
    return "reference"


def _extract_overlay_fragment_contexts(
    extra_fragments: Sequence[Any],
    *,
    length_tuple: tuple[int, ...],
    flank_length: int,
    drop_nonstandard_aa: bool,
) -> tuple[pd.DataFrame, int]:
    """Extract mutation-overlapping ``(peptide, n_flank, c_flank)`` rows from somatic ProteinFragments."""
    rows: list[dict[str, Any]] = []
    n_nonstandard = 0
    for frag in extra_fragments:
        seq = str(
            getattr(frag, "sequence", None) or getattr(frag, "amino_acids", "") or ""
        ).strip().upper().rstrip("*")
        if not seq:
            continue
        seq_len = len(seq)
        intervals = list(getattr(frag, "target_intervals", ()) or ())
        frag_id = str(getattr(frag, "fragment_id", "") or "")
        tx_id = str(
            getattr(frag, "transcript_id", None)
            or getattr(frag, "source_transcript_id", "")
            or ""
        )
        gene_id = str(getattr(frag, "gene_id", "") or "")
        gene_sym = str(getattr(frag, "gene", "") or "")
        variant_label = str(getattr(frag, "variant", "") or "")

        for length in length_tuple:
            if seq_len < length:
                continue
            for start in range(seq_len - length + 1):
                end = start + length
                if intervals and not any(start < int(iv_end) and end > int(iv_start) for iv_start, iv_end in intervals):
                    continue
                pep = seq[start:end]
                if drop_nonstandard_aa and not set(pep).issubset(CANONICAL_AMINO_ACID_SET):
                    n_nonstandard += 1
                    continue
                nf = seq[max(0, start - flank_length) : start] if flank_length > 0 else ""
                cf = seq[end : min(seq_len, end + flank_length)] if flank_length > 0 else ""
                rows.append({
                    "peptide": pep,
                    "n_flank": nf,
                    "c_flank": cf,
                    "peptide_length": int(length),
                    "n_occurrences": 1,
                    "n_unique_sequences": 1,
                    "primary_seq_id": -1,
                    "primary_protein_id": frag_id,
                    "primary_gene_id": gene_id,
                    "primary_gene_symbol": gene_sym,
                    "primary_orf_source": "somatic_variant",
                    "transcript_id": tx_id,
                    "gene_id": gene_id,
                    "gene_symbol": gene_sym,
                    "mutation_summary": variant_label,
                    "context_source": "somatic_variant",
                    "is_mutant": True,
                    "always_include": True,
                })
    if not rows:
        return pd.DataFrame(), n_nonstandard
    df = pd.DataFrame(rows).drop_duplicates(
        subset=["peptide", "n_flank", "c_flank"], keep="first"
    ).reset_index(drop=True)
    return df, n_nonstandard


def _normalize_extra_peptides_overlay(
    extra_peptides_df: pd.DataFrame,
    *,
    flank_length: int,
    drop_nonstandard_aa: bool,
) -> tuple[pd.DataFrame, int]:
    raw = extra_peptides_df.copy().reset_index(drop=True)
    n_nonstandard = 0
    if drop_nonstandard_aa:
        valid_mask = raw["peptide"].map(_is_canonical_aa_string)
        n_nonstandard = int((~valid_mask).sum())
        raw = raw.loc[valid_mask].reset_index(drop=True)
    if raw.empty:
        return raw, n_nonstandard
    raw["peptide_length"] = raw["peptide"].str.len().astype("int64")
    if flank_length > 0:
        raw["n_flank"] = raw["n_flank"].str[-flank_length:]
        raw["c_flank"] = raw["c_flank"].str[:flank_length]
    else:
        raw["n_flank"] = ""
        raw["c_flank"] = ""
    if "context_source" not in raw.columns:
        raw["context_source"] = "somatic_variant"
    if "is_mutant" not in raw.columns:
        raw["is_mutant"] = True
    else:
        raw["is_mutant"] = raw["is_mutant"].fillna(True).astype(bool)
    raw["always_include"] = True
    if "n_occurrences" not in raw.columns:
        raw["n_occurrences"] = 1
    if "n_unique_sequences" not in raw.columns:
        raw["n_unique_sequences"] = 1
    if "primary_seq_id" not in raw.columns:
        raw["primary_seq_id"] = -1
    if "primary_protein_id" not in raw.columns:
        raw["primary_protein_id"] = raw["transcript_id"].fillna("").astype(str) if "transcript_id" in raw.columns else ""
    if "primary_gene_id" not in raw.columns:
        raw["primary_gene_id"] = raw["gene_id"].fillna("").astype(str) if "gene_id" in raw.columns else ""
    if "primary_gene_symbol" not in raw.columns:
        raw["primary_gene_symbol"] = raw["gene_symbol"].fillna("").astype(str) if "gene_symbol" in raw.columns else ""
    if "primary_orf_source" not in raw.columns:
        raw["primary_orf_source"] = raw["orf_source"].fillna("somatic_variant").astype(str)
    return raw.drop_duplicates(subset=["peptide", "n_flank", "c_flank"], keep="first").reset_index(drop=True), n_nonstandard


def _assign_context_ids(contexts_df: pd.DataFrame) -> pd.DataFrame:
    out = contexts_df.copy().reset_index(drop=True)
    out.insert(0, "context_id", np.arange(len(out), dtype="uint32"))
    return out


def extract_peptide_contexts(
    corpus: ProteomeCorpus,
    *,
    lengths: Sequence[int] = (8, 9, 10, 11, 12),
    flank_length: int = 15,
    drop_nonstandard_aa: bool = True,
    always_include_peptides: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Extract lossless multi-context peptides one length at a time.

    For protein corpora, scans deduplicated ``seq_id -> sequence`` records one
    peptide length ``L`` at a time so memory stays bounded even across entire
    mammalian proteomes. Retains every distinct ``(peptide, n_flank, c_flank)``
    context (crucial because ~21% of human reference peptides occur in multiple
    15-aa flanking contexts). For ``--input-peptides`` corpora, normalizes and
    deduplicates the supplied ``(peptide, n_flank, c_flank)`` rows without
    re-slicing parent proteins.

    Parameters
    ----------
    corpus : ProteomeCorpus
        Resolved corpus from :func:`load_proteome_corpus`.
    lengths : sequence of int, default (8, 9, 10, 11, 12)
        Peptide lengths to extract.
    flank_length : int, default 15
        Maximum N- and C-terminal flanking residues retained per occurrence.
    drop_nonstandard_aa : bool, default True
        When ``True``, skip peptides containing non-standard amino acids
        (``U``, ``X``, ``B``, ``Z``, etc.) and report the exact audit count.
    always_include_peptides : iterable of str, optional
        Peptide sequences forced to survive downstream prefiltering.

    Returns
    -------
    occurrences_df : pandas.DataFrame
        Columns ``(peptide, seq_id, start_pos, n_flank, c_flank)``.
    contexts_df : pandas.DataFrame
        One row per distinct ``(peptide, n_flank, c_flank)`` context with
        length, occurrence/protein counts, primary provenance, and
        ``always_include`` flag.
    stats : dict
        Audit summary (counts of unique peptides, unique contexts, occurrences,
        and skipped non-standard peptides).
    """
    if isinstance(flank_length, bool) or not isinstance(flank_length, int) or flank_length < 0:
        raise ValueError(f"flank_length must be an int >= 0, got {flank_length!r}.")
    length_tuple = _normalize_lengths(lengths)
    always_set = (
        {str(p).strip().upper() for p in always_include_peptides if str(p).strip()}
        if always_include_peptides is not None
        else set()
    )

    # Pre-extracted somatic / custom peptide mode
    if corpus.preextracted_peptides_df is not None:
        raw = corpus.preextracted_peptides_df.copy().reset_index(drop=True)
        raw["peptide_length"] = raw["peptide"].str.len().astype("int64")
        n_before = len(raw)
        n_nonstandard = 0
        if drop_nonstandard_aa:
            valid_mask = raw["peptide"].map(_is_canonical_aa_string)
            n_nonstandard = int((~valid_mask).sum())
            raw = raw.loc[valid_mask].reset_index(drop=True)
        if flank_length > 0:
            raw["n_flank"] = raw["n_flank"].str[-flank_length:]
            raw["c_flank"] = raw["c_flank"].str[:flank_length]
        else:
            raw["n_flank"] = ""
            raw["c_flank"] = ""
        if "context_source" not in raw.columns:
            raw["context_source"] = raw["orf_source"].map(
                lambda x: "somatic_variant" if str(x or "").strip().lower() in ("", "input_peptides", "somatic", "snv", "indel", "fusion") else str(x)
            )
        if "is_mutant" not in raw.columns:
            raw["is_mutant"] = True
        else:
            raw["is_mutant"] = raw["is_mutant"].fillna(True).astype(bool)
        raw["always_include"] = raw["peptide"].isin(always_set) | raw["is_mutant"]
        if "n_occurrences" not in raw.columns:
            counts = (
                raw.groupby(["peptide", "n_flank", "c_flank"], sort=False)
                .size()
                .rename("n_occurrences")
            )
            contexts_df = (
                raw.drop_duplicates(subset=["peptide", "n_flank", "c_flank"], keep="first")
                .merge(counts.reset_index(), on=["peptide", "n_flank", "c_flank"], how="left")
                .reset_index(drop=True)
            )
        else:
            contexts_df = raw.drop_duplicates(
                subset=["peptide", "n_flank", "c_flank"], keep="first"
            ).reset_index(drop=True)
        contexts_df = _assign_context_ids(contexts_df)
        occurrences_df = pd.DataFrame({
            "peptide": raw["peptide"],
            "seq_id": np.full(len(raw), -1, dtype="int64"),
            "start_pos": np.full(len(raw), -1, dtype="int64"),
            "n_flank": raw["n_flank"],
            "c_flank": raw["c_flank"],
        })
        stats = {
            "lengths": list(length_tuple),
            "flank_length": flank_length,
            "n_input_rows": n_before,
            "n_occurrences": int(len(occurrences_df)),
            "n_unique_contexts": int(len(contexts_df)),
            "n_unique_peptides": int(contexts_df["peptide"].nunique()) if not contexts_df.empty else 0,
            "n_mutant_contexts": int(contexts_df["is_mutant"].sum()) if not contexts_df.empty else 0,
            "n_nonstandard_skipped": n_nonstandard,
            "n_always_include_matched": int(contexts_df["always_include"].sum()) if not contexts_df.empty else 0,
        }
        return occurrences_df, contexts_df, stats

    # Protein-scanning mode: extract one peptide length L at a time
    unique_seqs = corpus.unique_sequences
    if unique_seqs.empty and not corpus.extra_fragments and corpus.extra_peptides_df is None:
        empty_occ = pd.DataFrame(columns=list(OCCURRENCE_COLUMNS))
        empty_ctx = pd.DataFrame(
            columns=[
                "context_id",
                "peptide",
                "n_flank",
                "c_flank",
                "peptide_length",
                "n_occurrences",
                "n_unique_sequences",
                "primary_seq_id",
                "primary_protein_id",
                "primary_gene_id",
                "primary_gene_symbol",
                "primary_orf_source",
                "context_source",
                "is_mutant",
                "matches_reference_proteome",
                "always_include",
            ]
        )
        return empty_occ, empty_ctx, {
            "lengths": list(length_tuple),
            "flank_length": flank_length,
            "n_occurrences": 0,
            "n_unique_contexts": 0,
            "n_unique_peptides": 0,
            "n_mutant_contexts": 0,
            "n_nonstandard_skipped": 0,
            "n_always_include_matched": 0,
        }

    seq_ids = unique_seqs["seq_id"].to_numpy(dtype="int64")
    seq_strs = unique_seqs["sequence"].tolist()

    occ_chunks: list[pd.DataFrame] = []
    ctx_chunks: list[pd.DataFrame] = []
    n_nonstandard = 0

    for length in length_tuple:
        peps: list[str] = []
        sids: list[int] = []
        starts: list[int] = []
        nflanks: list[str] = []
        cflanks: list[str] = []

        for sid, seq in zip(seq_ids, seq_strs, strict=True):
            seq_len = len(seq)
            if seq_len < length:
                continue
            limit = seq_len - length + 1
            for start in range(limit):
                end = start + length
                pep = seq[start:end]
                if drop_nonstandard_aa and not set(pep).issubset(CANONICAL_AMINO_ACID_SET):
                    n_nonstandard += 1
                    continue
                if flank_length > 0:
                    nf = seq[max(0, start - flank_length) : start]
                    cf = seq[end : min(seq_len, end + flank_length)]
                else:
                    nf = ""
                    cf = ""
                peps.append(pep)
                sids.append(int(sid))
                starts.append(start)
                nflanks.append(nf)
                cflanks.append(cf)

        if not peps:
            continue
        occ_len = pd.DataFrame({
            "peptide": peps,
            "seq_id": np.asarray(sids, dtype="int64"),
            "start_pos": np.asarray(starts, dtype="int64"),
            "n_flank": nflanks,
            "c_flank": cflanks,
        })
        occ_chunks.append(occ_len)

        # Per-length deduplication into distinct (peptide, n_flank, c_flank) contexts
        grouped = (
            occ_len.groupby(["peptide", "n_flank", "c_flank"], sort=False)
            .agg(
                n_occurrences=("seq_id", "size"),
                n_unique_sequences=("seq_id", "nunique"),
                primary_seq_id=("seq_id", "min"),
            )
            .reset_index()
        )
        grouped["peptide_length"] = np.int64(length)
        ctx_chunks.append(grouped)

    if not occ_chunks:
        occurrences_df = pd.DataFrame(columns=list(OCCURRENCE_COLUMNS))
        contexts_df = pd.DataFrame(
            columns=[
                "peptide",
                "n_flank",
                "c_flank",
                "peptide_length",
                "n_occurrences",
                "n_unique_sequences",
                "primary_seq_id",
                "primary_protein_id",
                "primary_gene_id",
                "primary_gene_symbol",
                "primary_orf_source",
                "always_include",
            ]
        )
    else:
        occurrences_df = pd.concat(occ_chunks, ignore_index=True)
        contexts_df = (
            pd.concat(ctx_chunks, ignore_index=True)
            .sort_values(["peptide_length", "peptide", "n_flank", "c_flank"], kind="mergesort")
            .reset_index(drop=True)
        )
        primary_meta = (
            corpus.proteins_df.drop_duplicates(subset=["seq_id"], keep="first")[
                ["seq_id", "protein_id", "gene_id", "gene_symbol", "orf_source"]
            ]
            .rename(
                columns={
                    "seq_id": "primary_seq_id",
                    "protein_id": "primary_protein_id",
                    "gene_id": "primary_gene_id",
                    "gene_symbol": "primary_gene_symbol",
                    "orf_source": "primary_orf_source",
                }
            )
        )
        contexts_df = contexts_df.merge(primary_meta, on="primary_seq_id", how="left")
        contexts_df["context_source"] = contexts_df["primary_orf_source"].map(_classify_context_source)
        contexts_df["is_mutant"] = contexts_df["context_source"] == "extra_protein"
        ref_peptides = set(
            contexts_df.loc[~contexts_df["is_mutant"], "peptide"].tolist()
        )
        contexts_df["matches_reference_proteome"] = contexts_df["peptide"].isin(ref_peptides)
        contexts_df["always_include"] = contexts_df["peptide"].isin(always_set) | contexts_df["is_mutant"]

    # Compose additive overlays (extra_variants fragments + extra_peptides table)
    overlay_frames: list[pd.DataFrame] = []
    if corpus.extra_fragments:
        frag_ctx, frag_ns = _extract_overlay_fragment_contexts(
            corpus.extra_fragments,
            length_tuple=length_tuple,
            flank_length=flank_length,
            drop_nonstandard_aa=drop_nonstandard_aa,
        )
        n_nonstandard += frag_ns
        if not frag_ctx.empty:
            overlay_frames.append(frag_ctx)
    if corpus.extra_peptides_df is not None and not corpus.extra_peptides_df.empty:
        xp_ctx, xp_ns = _normalize_extra_peptides_overlay(
            corpus.extra_peptides_df,
            flank_length=flank_length,
            drop_nonstandard_aa=drop_nonstandard_aa,
        )
        n_nonstandard += xp_ns
        if not xp_ctx.empty:
            overlay_frames.append(xp_ctx)

    if overlay_frames:
        if "context_source" not in contexts_df.columns:
            contexts_df["context_source"] = "reference"
        if "is_mutant" not in contexts_df.columns:
            contexts_df["is_mutant"] = False
        ref_peptides = (
            set(contexts_df.loc[~contexts_df["is_mutant"].fillna(False).astype(bool), "peptide"].tolist())
            if not contexts_df.empty
            else set()
        )
        if "matches_reference_proteome" not in contexts_df.columns:
            contexts_df["matches_reference_proteome"] = contexts_df["peptide"].isin(ref_peptides)

        overlay_all = pd.concat(overlay_frames, ignore_index=True)
        overlay_all["matches_reference_proteome"] = overlay_all["peptide"].isin(ref_peptides)
        overlay_all["always_include"] = True

        # Deduplicate overlays against existing reference contexts on (peptide, n_flank, c_flank),
        # upgrading matching rows' always_include=True so requested overlay peptides are never dropped.
        if not contexts_df.empty:
            overlay_keys = set(
                zip(
                    overlay_all["peptide"].tolist(),
                    overlay_all["n_flank"].tolist(),
                    overlay_all["c_flank"].tolist(),
                    strict=True,
                )
            )
            existing_keys = set(
                zip(
                    contexts_df["peptide"].tolist(),
                    contexts_df["n_flank"].tolist(),
                    contexts_df["c_flank"].tolist(),
                    strict=True,
                )
            )
            hit_existing = [
                (p, nf, cf) in overlay_keys
                for p, nf, cf in zip(
                    contexts_df["peptide"].tolist(),
                    contexts_df["n_flank"].tolist(),
                    contexts_df["c_flank"].tolist(),
                    strict=True,
                )
            ]
            if any(hit_existing):
                contexts_df["always_include"] = contexts_df["always_include"] | pd.Series(hit_existing, index=contexts_df.index)
            novel_mask = [
                (p, nf, cf) not in existing_keys
                for p, nf, cf in zip(
                    overlay_all["peptide"].tolist(),
                    overlay_all["n_flank"].tolist(),
                    overlay_all["c_flank"].tolist(),
                    strict=True,
                )
            ]
            overlay_novel = overlay_all.loc[novel_mask].reset_index(drop=True)
            if not overlay_novel.empty:
                contexts_df = pd.concat([contexts_df, overlay_novel], ignore_index=True)
        else:
            contexts_df = overlay_all.reset_index(drop=True)

        contexts_df["is_mutant"] = contexts_df["is_mutant"].fillna(False).astype(bool)
        contexts_df["always_include"] = contexts_df["always_include"].fillna(False).astype(bool)
        contexts_df["matches_reference_proteome"] = (
            contexts_df["matches_reference_proteome"].fillna(False).astype(bool)
        )
        # Also record overlay occurrences (seq_id=-1) for complete provenance
        ov_occ = pd.DataFrame({
            "peptide": overlay_all["peptide"],
            "seq_id": np.full(len(overlay_all), -1, dtype="int64"),
            "start_pos": np.full(len(overlay_all), -1, dtype="int64"),
            "n_flank": overlay_all["n_flank"],
            "c_flank": overlay_all["c_flank"],
        })
        occurrences_df = (
            pd.concat([occurrences_df, ov_occ], ignore_index=True)
            if not occurrences_df.empty
            else ov_occ
        )

    if "context_source" not in contexts_df.columns:
        contexts_df["context_source"] = pd.Series(dtype="object")
    if "is_mutant" not in contexts_df.columns:
        contexts_df["is_mutant"] = pd.Series(dtype="bool")
    if "matches_reference_proteome" not in contexts_df.columns:
        contexts_df["matches_reference_proteome"] = pd.Series(dtype="bool")

    contexts_df = _assign_context_ids(contexts_df)
    source_counts = (
        contexts_df["context_source"].value_counts().to_dict()
        if not contexts_df.empty and "context_source" in contexts_df.columns
        else {}
    )

    stats = {
        "lengths": list(length_tuple),
        "flank_length": flank_length,
        "n_occurrences": int(len(occurrences_df)),
        "n_unique_contexts": int(len(contexts_df)),
        "n_unique_peptides": int(contexts_df["peptide"].nunique()) if not contexts_df.empty else 0,
        "n_mutant_contexts": int(contexts_df["is_mutant"].sum()) if not contexts_df.empty else 0,
        "context_source_counts": {str(k): int(v) for k, v in source_counts.items()},
        "n_nonstandard_skipped": n_nonstandard,
        "n_always_include_matched": int(contexts_df["always_include"].sum()) if not contexts_df.empty else 0,
    }
    return occurrences_df, contexts_df, stats


def sample_reference_peptides(
    contexts_df: pd.DataFrame,
    *,
    n_peptides: int = 10_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Deterministically sample background ``(peptide, n_flank, c_flank)`` rows for ``%Rank`` calibration.

    Sampling directly from the target proteome guarantees smooth, leak-free
    per-allele percentile-rank calibration across any allele (including
    unlisted human alleles and canine/murine/NHP alleles).
    """
    if isinstance(n_peptides, bool) or not isinstance(n_peptides, int) or n_peptides < 1:
        raise ValueError(f"n_peptides must be an int >= 1, got {n_peptides!r}.")
    if contexts_df.empty:
        return contexts_df[["peptide", "n_flank", "c_flank"]].copy()
    dedup = (
        contexts_df[["peptide", "n_flank", "c_flank"]]
        .drop_duplicates(subset=["peptide"], keep="first")
        .sort_values(["peptide", "n_flank", "c_flank"], kind="mergesort")
        .reset_index(drop=True)
    )
    if len(dedup) <= n_peptides:
        return dedup
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(dedup), size=n_peptides, replace=False))
    return dedup.iloc[idx].reset_index(drop=True)
