"""
Built-in protein sequence sources from Ensembl, OncoRef, and PirlyGenes.

Provides functions to load protein sequences for prediction from:
- Full Ensembl proteome (any species/release)
- Gene lists (by name or ID)
- Transcript lists (by name or ID)
- Cancer-testis and tumor antigen (CTA/CA/RA) genes (via OncoRef)
- Non-CTA genes (for exclusion sets)
- Tissue-expressed genes (via PirlyGenes expression data)

All functions return ``dict[str, str]`` (name -> amino acid sequence),
compatible with :meth:`TopiaryPredictor.predict_from_named_sequences`.

Ensembl data is downloaded on first use via pyensembl.

Which Ensembl release
---------------------
These functions take ``release=None`` by default. For human that is the
release the installed pyensembl exposes as ``ensembl_grch38``, so the default
moves when pyensembl is upgraded rather than tracking whichever releases you
have downloaded. That release's data must already be installed
(``pyensembl install --release <n> --species human``); having an older release
installed does not make the default usable. Non-human species have no default
and require an explicit ``release``.

Pass ``release`` explicitly for any analysis meant to be reproducible: the
proteome, transcript choices and peptide coordinates all move between releases.
"""

import dataclasses
import hashlib
import inspect
import json
import logging
import math
from collections.abc import Iterable, Mapping
from typing import Any

import pyensembl

from .dependencies import require_dependency
from .amino_acids import AMINO_ACIDS


def ensembl_genome(release=None, species="human"):
    """The pyensembl genome Topiary reads for a release and species.

    Every Topiary entry point that takes ``release`` resolves it here, so
    the proteome a caller gets from :func:`cta_sequences`, from
    :meth:`topiary.SelfProteome.from_ensembl` and from the command line is
    the same one.

    Parameters
    ----------
    release : int, optional
        Ensembl release number. ``None`` means the default described under
        "Which Ensembl release" in the module docstring: for human, the
        release the installed pyensembl exposes as ``ensembl_grch38``.
    species : str
        Species name or latin name (default ``"human"``). Any spelling
        pyensembl accepts, so ``"homo_sapiens"`` and ``"Homo sapiens"``
        name the same species as ``"human"``.

    Returns
    -------
    pyensembl.Genome
        The genome for that release. Its data must already be installed
        (``pyensembl install --release <n> --species <species>``).

    Raises
    ------
    ValueError
        When ``release`` is None for a non-human species. Only human has a
        default: pyensembl publishes one GRCh38 release as its current
        human genome, and no equivalent for other species. Choosing a
        release on the caller's behalf would silently fix the proteome and
        the coordinates an analysis is reported in.
    """
    if release is not None:
        return pyensembl.EnsemblRelease(release=release, species=species)
    if pyensembl.normalize_species_name(species) != "homo_sapiens":
        raise ValueError(
            "Must specify release for non-human species %r; only human has "
            "a default Ensembl release (the one pyensembl exposes as "
            "ensembl_grch38)." % (species,)
        )
    return pyensembl.ensembl_grch38


# ---------------------------------------------------------------------------
# Ensembl proteome
# ---------------------------------------------------------------------------


def _evict_genome_object_caches(genome) -> None:
    """Drop per-gene/transcript/exon and SQLite query caches while keeping FASTA dicts warm."""
    for attr in ("_genes", "_transcripts", "_exons"):
        cache = getattr(genome, attr, None)
        if isinstance(cache, dict):
            cache.clear()
    db = genome.__dict__.get("_db") if hasattr(genome, "__dict__") else None
    clear_db = getattr(db, "clear_cache", None)
    if callable(clear_db):
        clear_db()


def _protein_sequences_from_genome(genome, *, exclude_gene_ids=None):
    """Load protein_id -> sequence from a genome, using one bulk CDS query when supported.

    When ``genome`` exposes a PyEnsembl SQLite connection and loaded protein
    FASTA dictionary, reads ``CDS`` in a single query instead of executing one
    SQLite query per protein (~245k queries on GRCh38) while preserving exact
    ``gene_id_of_protein_id`` / ``protein_sequence`` semantics. Falls back to
    the public ``protein_ids()`` loop for custom or non-SQLite genomes.
    """
    db = getattr(genome, "db", None)
    conn = getattr(db, "connection", None)
    protein_sequences = getattr(genome, "protein_sequences", None)
    fasta_dict = (
        getattr(protein_sequences, "fasta_dictionary", None)
        if protein_sequences is not None
        else None
    )
    if db is not None and conn is not None and isinstance(fasta_dict, Mapping):
        try:
            column_exists = getattr(db, "column_exists", None)
            has_version = bool(
                callable(column_exists)
                and column_exists("CDS", "protein_version")
            )
            if exclude_gene_ids is not None:
                if has_version:
                    rows = conn.execute(
                        "SELECT DISTINCT protein_id, protein_version, gene_id FROM CDS "
                        "WHERE protein_id IS NOT NULL AND protein_id != ''"
                    ).fetchall()
                else:
                    rows = [
                        (pid, "", gid)
                        for pid, gid in conn.execute(
                            "SELECT DISTINCT protein_id, gene_id FROM CDS "
                            "WHERE protein_id IS NOT NULL AND protein_id != ''"
                        ).fetchall()
                    ]
                gene_ids_by_protein: dict[str, set[str]] = {}
                versions_by_protein: dict[str, set[str]] = {}
                for protein_id, version, gene_id in rows:
                    gene_ids_by_protein.setdefault(protein_id, set()).add(gene_id)
                    if version:
                        versions_by_protein.setdefault(protein_id, set()).add(str(version))
                sequences = {}
                for protein_id, gene_ids in gene_ids_by_protein.items():
                    if len(gene_ids) != 1 or next(iter(gene_ids)) in exclude_gene_ids:
                        continue
                    seq = _lookup_protein_sequence(
                        genome, fasta_dict, protein_id, versions_by_protein.get(protein_id)
                    )
                    if seq:
                        sequences[protein_id] = seq
                return sequences

            if has_version:
                rows = conn.execute(
                    "SELECT DISTINCT protein_id, protein_version FROM CDS "
                    "WHERE protein_id IS NOT NULL AND protein_id != ''"
                ).fetchall()
            else:
                rows = [
                    (pid, "")
                    for (pid,) in conn.execute(
                        "SELECT DISTINCT protein_id FROM CDS "
                        "WHERE protein_id IS NOT NULL AND protein_id != ''"
                    ).fetchall()
                ]
            versions_by_protein = {}
            for protein_id, version in rows:
                versions_by_protein.setdefault(protein_id, set())
                if version:
                    versions_by_protein[protein_id].add(str(version))
            sequences = {}
            for protein_id, versions in versions_by_protein.items():
                seq = _lookup_protein_sequence(genome, fasta_dict, protein_id, versions)
                if seq:
                    sequences[protein_id] = seq
            return sequences
        except Exception:
            # Custom or minimal SQLite fixtures fall back cleanly to the public API loop.
            pass

    sequences = {}
    for protein_id in genome.protein_ids():
        if exclude_gene_ids is not None:
            try:
                gene_id = genome.gene_id_of_protein_id(protein_id)
            except ValueError:
                continue
            if gene_id in exclude_gene_ids:
                continue
        seq = genome.protein_sequence(protein_id)
        if seq:
            sequences[protein_id] = seq
    return sequences


def _lookup_protein_sequence(genome, fasta_dict, protein_id, versions):
    """Resolve a protein sequence from the FASTA dict before falling back to pyensembl."""
    if versions and len(versions) == 1:
        seq = fasta_dict.get(f"{protein_id}.{next(iter(versions))}")
        if seq is not None:
            return seq
    elif not versions:
        seq = fasta_dict.get(protein_id)
        if seq is not None:
            return seq
    return genome.protein_sequence(protein_id)


def ensembl_proteome(release=None, species="human"):
    """All protein sequences from an Ensembl release.

    Parameters
    ----------
    release : int, optional
        Ensembl release number. Defaults as described under "Which Ensembl
        release" in the module docstring; non-human species require one.

    species : str
        Species name (default "human").

    Returns
    -------
    dict : protein_id -> amino acid sequence
    """
    genome = ensembl_genome(release, species)
    sequences = _protein_sequences_from_genome(genome)
    logging.info("Loaded %d protein sequences from Ensembl %s", len(sequences), genome)
    return sequences


# ---------------------------------------------------------------------------
# Gene / transcript lookups
# ---------------------------------------------------------------------------


def sequences_from_gene_names(gene_names, release=None, species="human"):
    """Protein sequences for a list of gene names.

    For each gene, uses the shared :func:`representative_transcript` selector.

    Parameters
    ----------
    gene_names : list of str
        e.g. ["BRAF", "TP53", "EGFR"]

    release : int, optional
        Ensembl release number. Defaults as described under "Which Ensembl
        release" in the module docstring; non-human species require one.

    species : str
        Species name (default "human").

    Returns
    -------
    dict : "GENE_NAME|TRANSCRIPT_ID" -> amino acid sequence
    """
    if not gene_names:
        raise ValueError("gene_names must be a non-empty list")
    genome = ensembl_genome(release, species)
    return _sequences_for_genes(genome, gene_names, by="name")


def sequences_from_gene_ids(gene_ids, release=None, species="human"):
    """Protein sequences for a list of Ensembl gene IDs.

    Uses the shared :func:`representative_transcript` selector.

    Parameters
    ----------
    gene_ids : list of str
        e.g. ["ENSG00000157764", "ENSG00000141510"]

    release : int, optional
        Ensembl release number. Defaults as described under "Which Ensembl
        release" in the module docstring; non-human species require one.

    species : str
        Species name (default "human").
    """
    if not gene_ids:
        raise ValueError("gene_ids must be a non-empty list")
    genome = ensembl_genome(release, species)
    return _sequences_for_genes(genome, gene_ids, by="id")


def sequences_from_transcript_ids(transcript_ids, release=None, species="human"):
    """Protein sequences for a list of Ensembl transcript IDs.

    Parameters
    ----------
    transcript_ids : list of str
        e.g. ["ENST00000288602", "ENST00000269305"]

    release : int, optional
        Ensembl release number. Defaults as described under "Which Ensembl
        release" in the module docstring; non-human species require one.

    species : str
        Species name (default "human").
    """
    if not transcript_ids:
        raise ValueError("transcript_ids must be a non-empty list")
    genome = ensembl_genome(release, species)
    sequences = {}
    for tid in transcript_ids:
        try:
            t = genome.transcript_by_id(tid)
        except ValueError:
            logging.warning("Transcript %s not found in Ensembl %s", tid, genome)
            continue
        seq = t.protein_sequence
        if seq:
            sequences[f"{t.gene.name}|{tid}"] = seq
    return sequences


def sequences_from_transcript_names(transcript_names, release=None, species="human"):
    """Protein sequences for a list of transcript names.

    Parameters
    ----------
    transcript_names : list of str
        e.g. ["BRAF-001", "TP53-001"]

    release : int, optional
        Ensembl release number. Defaults as described under "Which Ensembl
        release" in the module docstring; non-human species require one.

    species : str
        Species name (default "human").
    """
    if not transcript_names:
        raise ValueError("transcript_names must be a non-empty list")
    genome = ensembl_genome(release, species)
    sequences = {}
    for tname in transcript_names:
        try:
            transcripts = genome.transcripts_by_name(tname)
        except ValueError:
            logging.warning("Transcript %s not found in Ensembl %s", tname, genome)
            continue
        for t in transcripts:
            seq = t.protein_sequence
            if seq:
                sequences[f"{t.gene.name}|{t.id}"] = seq
    return sequences


# ---------------------------------------------------------------------------
# CTA / non-CTA (human, dog, mouse via OncoRef)
# ---------------------------------------------------------------------------


def cta_sequences(
    release=None,
    *,
    species="human",
    group="CTA",
    origin=None,
    exclude_origin=None,
    sex=None,
    pregnant=False,
    lactating=False,
    protect=(),
    accept_loss=(),
    absent=(),
    allow_incomplete_scope=False,
    ectopic_only=False,
    replicated_only=False,
    min_fold=10.0,
    min_patients=0,
    criteria=None,
    mode="all",
    expression=None,
    min_expression=None,
    allow_cohort_proxy=False,
):
    """Protein sequences from OncoRef cancer-testis / tumor antigen genes.

    Supports human, dog, and mouse via :func:`cta_gene_ids` (non-human species
    require an explicit ``release``). Optionally gates genes by patient bulk
    RNA (or explicitly opted-in OncoRef cohort proxy) expression, and selects
    one :func:`representative_transcript` per gene.

    Parameters
    ----------
    release : int, optional
        Ensembl release number. Defaults as described under "Which Ensembl
        release" in the module docstring; non-human species require one.
    species : str, optional
        Species name (``"human"``, ``"dog"``, ``"mouse"``, or Ensembl/Latin
        aliases; default ``"human"``).
    group : str, optional
        OncoRef candidate antigen group forwarded to :func:`cta_gene_ids`
        (default ``"CTA"``). Supports ``"CTA"``, ``"CA"``, ``"RA"``,
        ``"CA|RA"``, sex-restricted sets (e.g. ``"CTA-M"``, ``"CTA-F"``),
        and origin-code groups (e.g. ``"CTA-G"``, ``"CTA-Dev"``, ``"CTA-Pl"``,
        ``"CTA-O"``, or composites such as ``"CTA-G+Dev"``).
    origin, exclude_origin, sex, pregnant, lactating, protect, accept_loss, absent, allow_incomplete_scope, ectopic_only, replicated_only, min_fold, min_patients, criteria, mode
        OncoRef ``oncoref.antigens`` filtering options forwarded directly to
        :func:`cta_gene_ids`.
    expression : BulkGeneExpressionLookup, CohortProxyExpressionLookup, GeneExpressionTable, or Mapping, optional
        Optional whole-gene expression source used to filter antigen genes.
        Requires ``min_expression`` to be specified explicitly.
    min_expression : float, optional
        Minimum expression value (e.g. ``1.0`` TPM) required to retain a gene
        when ``expression`` is supplied.
    allow_cohort_proxy : bool, optional
        Cohort medians are not patient RNA measurements; gating selection
        with a :class:`~topiary.rna.CohortProxyExpressionLookup` raises
        ``ValueError`` unless ``allow_cohort_proxy=True`` is passed explicitly.

    Returns
    -------
    dict : "GENE_NAME|TRANSCRIPT_ID" -> amino acid sequence
    """
    if min_expression is not None and expression is None:
        raise ValueError("min_expression requires expression to be supplied.")
    if expression is not None and min_expression is None:
        raise ValueError(
            "Pass min_expression (for example min_expression=1.0) when "
            "filtering cta_sequences() by expression."
        )
    if expression is not None:
        fragments = cta_fragments(
            release=release,
            species=species,
            group=group,
            origin=origin,
            exclude_origin=exclude_origin,
            sex=sex,
            pregnant=pregnant,
            lactating=lactating,
            protect=protect,
            accept_loss=accept_loss,
            absent=absent,
            allow_incomplete_scope=allow_incomplete_scope,
            ectopic_only=ectopic_only,
            replicated_only=replicated_only,
            min_fold=min_fold,
            min_patients=min_patients,
            criteria=criteria,
            mode=mode,
            expression=expression,
            min_expression=min_expression,
            allow_cohort_proxy=allow_cohort_proxy,
        )
        return {
            f"{fragment.gene}|{fragment.transcript_id}": fragment.sequence
            for fragment in fragments
        }
    gene_ids = _resolve_cta_gene_ids_for_source(
        species=species,
        group=group,
        origin=origin,
        exclude_origin=exclude_origin,
        sex=sex,
        pregnant=pregnant,
        lactating=lactating,
        protect=protect,
        accept_loss=accept_loss,
        absent=absent,
        allow_incomplete_scope=allow_incomplete_scope,
        ectopic_only=ectopic_only,
        replicated_only=replicated_only,
        min_fold=min_fold,
        min_patients=min_patients,
        criteria=criteria,
        mode=mode,
    )
    if not gene_ids:
        return {}
    if species == "human":
        return sequences_from_gene_ids(list(gene_ids), release=release)
    return sequences_from_gene_ids(list(gene_ids), release=release, species=species)


def cta_fragments(
    release=None,
    *,
    species="human",
    group="CTA",
    origin=None,
    exclude_origin=None,
    sex=None,
    pregnant=False,
    lactating=False,
    protect=(),
    accept_loss=(),
    absent=(),
    allow_incomplete_scope=False,
    ectopic_only=False,
    replicated_only=False,
    min_fold=10.0,
    min_patients=0,
    criteria=None,
    mode="all",
    expression=None,
    min_expression=None,
    allow_cohort_proxy=False,
    sample_name=None,
):
    """Build :class:`~topiary.ProteinFragment` records for OncoRef antigen genes.

    Supports human, dog, and mouse via :func:`cta_gene_ids` (non-human species
    require an explicit ``release``) and selects one
    :func:`representative_transcript` per gene. When ``expression`` is
    provided, attaches whole-gene expression and provenance via
    :func:`~topiary.rna.attach_expression_to_fragments`, and optionally filters
    to fragments meeting ``gene_expression >= min_expression``.

    Parameters
    ----------
    release : int, optional
        Ensembl release number. Defaults as described under "Which Ensembl
        release" in the module docstring; non-human species require one.
    species : str, optional
        Species name (``"human"``, ``"dog"``, ``"mouse"``, or Ensembl/Latin
        aliases; default ``"human"``).
    group : str, optional
        OncoRef candidate antigen group forwarded to :func:`cta_gene_ids`
        (default ``"CTA"``).
    origin, exclude_origin, sex, pregnant, lactating, protect, accept_loss, absent, allow_incomplete_scope, ectopic_only, replicated_only, min_fold, min_patients, criteria, mode
        OncoRef ``oncoref.antigens`` filtering options forwarded directly to
        :func:`cta_gene_ids`.
    expression : BulkGeneExpressionLookup, CohortProxyExpressionLookup, GeneExpressionTable, or Mapping, optional
        Optional whole-gene expression source to attach to every fragment.
    min_expression : float, optional
        Minimum ``gene_expression`` value required to keep a fragment.
        Requires ``expression``. When ``expression`` is a
        :class:`~topiary.rna.CohortProxyExpressionLookup`, also requires
        ``allow_cohort_proxy=True``.
    allow_cohort_proxy : bool, optional
        Must be ``True`` to gate fragments with a
        :class:`~topiary.rna.CohortProxyExpressionLookup`.
    sample_name : str, optional
        Optional sample label applied to each returned fragment.

    Returns
    -------
    list of ProteinFragment
        One ``source_type="cta"`` fragment per retained gene, ordered by
        gene ID.
    """
    from .protein_fragment import ProteinFragment, fragments_for_sample, make_fragment_id
    from .rna.proxy_expression import (
        CohortProxyExpressionLookup,
        attach_expression_to_fragments,
        coerce_gene_expression_lookup,
    )

    if min_expression is not None and expression is None:
        raise ValueError("min_expression requires expression to be supplied.")
    lookup = coerce_gene_expression_lookup(expression) if expression is not None else None
    if (
        min_expression is not None
        and isinstance(lookup, CohortProxyExpressionLookup)
        and not allow_cohort_proxy
    ):
        raise ValueError(
            "Gating CTA targets with OncoRef cohort proxy expression requires "
            "allow_cohort_proxy=True; cohort medians are not patient RNA measurements."
        )

    raw_gene_ids = _resolve_cta_gene_ids_for_source(
        species=species,
        group=group,
        origin=origin,
        exclude_origin=exclude_origin,
        sex=sex,
        pregnant=pregnant,
        lactating=lactating,
        protect=protect,
        accept_loss=accept_loss,
        absent=absent,
        allow_incomplete_scope=allow_incomplete_scope,
        ectopic_only=ectopic_only,
        replicated_only=replicated_only,
        min_fold=min_fold,
        min_patients=min_patients,
        criteria=criteria,
        mode=mode,
    )
    gene_ids = sorted(raw_gene_ids)
    if not gene_ids:
        return []
    genome = ensembl_genome(release, species)

    fragments: list[ProteinFragment] = []
    for idx, gene_id in enumerate(gene_ids, 1):
        try:
            gene = genome.gene_by_id(gene_id)
        except ValueError:
            logging.warning("Gene %s not found in Ensembl %s", gene_id, genome)
            continue
        transcript = representative_transcript(gene.transcripts)
        if transcript is None or not transcript.protein_sequence:
            continue
        seq = transcript.protein_sequence
        fragments.append(
            ProteinFragment(
                fragment_id=make_fragment_id(f"cta:{gene.name}:{transcript.id}", seq),
                source_type="cta",
                sequence=seq,
                gene=gene.name,
                gene_id=gene.id,
                transcript_id=transcript.id,
                transcript_name=transcript.name,
            )
        )
        if idx % _GENE_CACHE_EVICT_BATCH == 0:
            _evict_genome_object_caches(genome)

    if lookup is not None:
        fragments = attach_expression_to_fragments(fragments, lookup)
        if min_expression is not None:
            threshold = float(min_expression)
            fragments = [
                fragment
                for fragment in fragments
                if fragment.gene_expression is not None
                and fragment.gene_expression >= threshold
            ]

    if sample_name is not None:
        fragments = fragments_for_sample(fragments, sample_name)
    return fragments


_ONCOREF_BUNDLE_POLICIES = frozenset({
    "direct_cta",
    "cancer_antigen",
    "reproductive_antigen",
    "allowed",
})


def fragments_from_oncoref_bundle(
    bundle=None,
    *,
    expected_id=None,
    require_current=False,
    target_policy="direct_cta",
    include_roles=("allow",),
    expression=None,
    min_expression=None,
    allow_cohort_proxy=False,
    sample_name=None,
):
    """Build :class:`~topiary.ProteinFragment` records from a verified OncoRef sequence bundle.

    Works across any species supported by the supplied OncoRef
    ``SequenceBundle`` (human, mouse, canine) rather than picking a single
    Ensembl representative transcript. Records marked ``"exclude"`` (Unsafe)
    are omitted by default.

    Parameters
    ----------
    bundle : oncoref.sequence_bundle.SequenceBundle, str, Path, or None, optional
        Verified OncoRef sequence bundle object, local bundle path, or ``None``
        to load the cached default bundle via ``oncoref.sequence_bundle.load``.
    expected_id : str, optional
        Expected bundle identity string verified against ``bundle.identity``.
    require_current : bool, optional
        Forwarded to ``oncoref.sequence_bundle.load`` when loading by path/None.
    target_policy : {"direct_cta", "cancer_antigen", "reproductive_antigen", "allowed"}, optional
        Which OncoRef occurrence flag selects target fragments (default
        ``"direct_cta"``, requiring ``direct_target_candidate=True``).
    include_roles : iterable of str, optional
        Allowed ``shared_sequence`` roles (default ``("allow",)``; never
        includes ``"exclude"`` / Unsafe unless explicitly requested).
    expression : BulkGeneExpressionLookup, CohortProxyExpressionLookup, GeneExpressionTable, or Mapping, optional
        Optional whole-gene expression source to attach via
        :func:`~topiary.rna.attach_expression_to_fragments`.
    min_expression : float, optional
        Minimum ``gene_expression`` required to retain a fragment. Requires
        ``expression``, and requires ``allow_cohort_proxy=True`` when gating
        with a :class:`~topiary.rna.CohortProxyExpressionLookup`.
    allow_cohort_proxy : bool, optional
        Must be ``True`` to gate fragments with cohort proxy expression.
    sample_name : str, optional
        Optional sample label applied to each returned fragment.

    Returns
    -------
    list of ProteinFragment
        One ``source_type="cta"`` fragment per selected bundle occurrence.
    """
    from .protein_fragment import ProteinFragment, fragments_for_sample, make_fragment_id
    from .rna.proxy_expression import (
        CohortProxyExpressionLookup,
        attach_expression_to_fragments,
        coerce_gene_expression_lookup,
    )
    from .self_proteome import _load_oncoref_bundle

    if target_policy not in _ONCOREF_BUNDLE_POLICIES:
        raise ValueError(
            f"Unsupported target_policy {target_policy!r}; use one of "
            f"{sorted(_ONCOREF_BUNDLE_POLICIES)}."
        )
    allowed_roles = frozenset(str(r) for r in include_roles)
    if not allowed_roles:
        raise ValueError("include_roles must be a non-empty collection of roles.")
    if min_expression is not None and expression is None:
        raise ValueError("min_expression requires expression to be supplied.")
    lookup = coerce_gene_expression_lookup(expression) if expression is not None else None
    if (
        min_expression is not None
        and isinstance(lookup, CohortProxyExpressionLookup)
        and not allow_cohort_proxy
    ):
        raise ValueError(
            "Gating OncoRef bundle targets with cohort proxy expression requires "
            "allow_cohort_proxy=True; cohort medians are not patient RNA measurements."
        )

    loaded = _load_oncoref_bundle(
        bundle,
        expected_id=expected_id,
        require_current=require_current,
    )
    bundle_id = str(getattr(loaded, "identity", ""))
    manifest = getattr(loaded, "manifest", {}) or {}
    species = str(manifest.get("species") or "")

    policy_flag = {
        "direct_cta": "direct_target_candidate",
        "cancer_antigen": "cancer_antigen_candidate",
        "reproductive_antigen": "reproductive_antigen_candidate",
        "allowed": None,
    }[target_policy]

    fragments: list[ProteinFragment] = []
    seen: set[tuple[str, str, str, str]] = set()
    for record in loaded.records():
        seq = record.get("sequence")
        if not isinstance(seq, str) or not seq:
            continue
        rec_id = str(record.get("record_id") or "")
        rec_role = str(record.get("shared_sequence") or "")
        seq_sha256 = str(record.get("sequence_sha256") or "")
        for occ in record.get("occurrences") or ():
            occ_role = str(occ.get("shared_sequence") or rec_role)
            if occ_role not in allowed_roles:
                continue
            if policy_flag is not None and not bool(occ.get(policy_flag)):
                continue
            gene_id = str(occ.get("gene_id") or "")
            gene_name = str(
                occ.get("gene_symbol")
                or occ.get("gene_name")
                or occ.get("symbol")
                or gene_id
            )
            raw_tid = occ.get("transcript_id")
            if raw_tid is not None and str(raw_tid).strip():
                from pyensembl import normalize_ensembl_id

                transcript_id = normalize_ensembl_id(
                    str(raw_tid).strip(), preserve_par_y=True
                )
            else:
                transcript_id = rec_id
            dedup_key = (rec_id, gene_id, transcript_id, seq)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            annotations: dict = {
                "sequence_source": "oncoref_sequence_bundle",
                "oncoref_bundle_id": bundle_id,
                "oncoref_record_id": rec_id,
                "oncoref_shared_sequence_role": occ_role,
                "oncoref_target_policy": target_policy,
            }
            if species:
                annotations["species"] = species
            if seq_sha256:
                annotations["oncoref_sequence_sha256"] = seq_sha256
            decision_ids = occ.get("decision_ids")
            if decision_ids:
                annotations["oncoref_decision_ids"] = [str(d) for d in decision_ids]

            prefix = f"oncoref:{gene_name or rec_id}"
            if transcript_id:
                prefix = f"{prefix}:{transcript_id}"
            fragments.append(
                ProteinFragment(
                    fragment_id=make_fragment_id(prefix, f"{rec_id}|{gene_id}|{seq}"),
                    source_type="cta",
                    sequence=seq,
                    gene=gene_name or None,
                    gene_id=gene_id or None,
                    transcript_id=transcript_id or None,
                    annotations=annotations,
                )
            )

    if lookup is not None:
        fragments = attach_expression_to_fragments(fragments, lookup)
        if min_expression is not None:
            threshold = float(min_expression)
            fragments = [
                fragment
                for fragment in fragments
                if fragment.gene_expression is not None
                and fragment.gene_expression >= threshold
            ]

    if sample_name is not None:
        fragments = fragments_for_sample(fragments, sample_name)
    return fragments


def fragments_from_named_sequences(
    sequences,
    *,
    source_type="synthetic",
    sequence_source="direct_sequence",
    species=None,
    sample_name=None,
    annotations=None,
):
    """Build provenance-bearing :class:`~topiary.ProteinFragment` records from named proteins.

    Useful for viral protein panels (e.g. ``source_type="viral:hpv16"``),
    synthetic antigens, allergens, or curated protein dictionaries that need to
    compose with variant, ncORF, and CTA fragments in one prediction pipeline.

    Parameters
    ----------
    sequences : Mapping[str, str]
        Mapping of ``name -> amino_acid_sequence``.
    source_type : str, optional
        Biological origin label (e.g. ``"viral:hpv16"``, ``"cta"``,
        ``"synthetic"``).
    sequence_source : str, optional
        Provenance string stored in ``annotations["sequence_source"]``.
    species : str, optional
        Optional species / pathogen label stored in ``annotations["species"]``.
    sample_name : str, optional
        Optional sample label applied to each returned fragment.
    annotations : Mapping[str, Any], optional
        Extra per-batch annotations merged onto every returned fragment.

    Returns
    -------
    list of ProteinFragment
        One fragment per entry in ``sequences``, preserving insertion order.
    """
    from collections.abc import Mapping

    from .protein_fragment import ProteinFragment, fragments_for_sample, make_fragment_id

    if not isinstance(sequences, Mapping):
        raise TypeError(
            f"sequences must be a mapping of name -> amino acid sequence; "
            f"got {type(sequences).__name__}."
        )

    extra_ann = dict(annotations or {})
    fragments: list[ProteinFragment] = []
    for raw_name, raw_seq in sequences.items():
        name = str(raw_name).strip()
        if not name:
            raise ValueError("Sequence name must be a non-empty string.")
        if not isinstance(raw_seq, str) or not raw_seq.strip():
            raise ValueError(f"Sequence for {name!r} must be a non-empty string.")
        seq = raw_seq.strip()
        frag_ann = dict(extra_ann)
        frag_ann["sequence_source"] = sequence_source
        frag_ann["source_sequence_name"] = name
        if species is not None:
            frag_ann["species"] = str(species)
        fragments.append(
            ProteinFragment(
                fragment_id=make_fragment_id(name, seq),
                source_type=source_type,
                sequence=seq,
                annotations=frag_ann,
            )
        )

    if sample_name is not None:
        fragments = fragments_for_sample(fragments, sample_name)
    return fragments


def fragments_from_fasta(
    path,
    *,
    source_type="synthetic",
    sequence_source="fasta",
    species=None,
    sample_name=None,
    annotations=None,
):
    """Build :class:`~topiary.ProteinFragment` records from a protein FASTA file.

    Reads plain or gzip-compressed FASTA via :func:`topiary.inputs.read_fasta`
    and delegates to :func:`fragments_from_named_sequences`.

    Parameters
    ----------
    path : str or Path
        Input protein FASTA file.
    source_type : str, optional
        Biological origin label (e.g. ``"viral:hpv16"``, ``"cta"``, ``"synthetic"``).
    sequence_source : str, optional
        Provenance string stored in ``annotations["sequence_source"]`` (default ``"fasta"``).
    species : str, optional
        Optional species / pathogen label.
    sample_name : str, optional
        Optional sample label applied to each fragment.
    annotations : Mapping[str, Any], optional
        Additional annotations attached to every fragment.

    Returns
    -------
    list of ProteinFragment
    """
    from pathlib import Path

    from .inputs import read_fasta

    filepath = Path(path)
    sequences = read_fasta(filepath)
    merged = dict(annotations or {})
    merged.setdefault("fasta_file", filepath.name)
    return fragments_from_named_sequences(
        sequences,
        source_type=source_type,
        sequence_source=sequence_source,
        species=species,
        sample_name=sample_name,
        annotations=merged,
    )



def non_cta_sequences(
    release=None,
    *,
    species="human",
    group="CTA",
    origin=None,
    exclude_origin=None,
    sex=None,
    pregnant=False,
    lactating=False,
    protect=(),
    accept_loss=(),
    absent=(),
    allow_incomplete_scope=False,
    ectopic_only=False,
    replicated_only=False,
    min_fold=10.0,
    min_patients=0,
    criteria=None,
    mode="all",
):
    """Protein sequences from all non-CTA (complement of selected antigen group) genes.

    Supports human, dog, and mouse via :func:`cta_gene_ids` (non-human species
    require an explicit ``release``). Useful as an exclusion source — peptides
    from non-CTA proteins are likely presented on normal tissues.

    Parameters
    ----------
    release : int, optional
        Ensembl release number. Defaults as described under "Which Ensembl
        release" in the module docstring; non-human species require one.
    species : str, optional
        Species name (``"human"``, ``"dog"``, ``"mouse"``, or Ensembl/Latin
        aliases; default ``"human"``).
    group : str, optional
        OncoRef candidate antigen group excluded from the returned background
        proteome (default ``"CTA"``).
    origin, exclude_origin, sex, pregnant, lactating, protect, accept_loss, absent, allow_incomplete_scope, ectopic_only, replicated_only, min_fold, min_patients, criteria, mode
        OncoRef ``oncoref.antigens`` filtering options forwarded directly to
        :func:`cta_gene_ids`.

    Returns
    -------
    dict : protein_id -> amino acid sequence
    """
    cta_ids = _resolve_cta_gene_ids_for_source(
        species=species,
        group=group,
        origin=origin,
        exclude_origin=exclude_origin,
        sex=sex,
        pregnant=pregnant,
        lactating=lactating,
        protect=protect,
        accept_loss=accept_loss,
        absent=absent,
        allow_incomplete_scope=allow_incomplete_scope,
        ectopic_only=ectopic_only,
        replicated_only=replicated_only,
        min_fold=min_fold,
        min_patients=min_patients,
        criteria=criteria,
        mode=mode,
    )
    genome = ensembl_genome(release, species)
    sequences = _protein_sequences_from_genome(genome, exclude_gene_ids=cta_ids)
    logging.info(
        "Loaded %d non-CTA protein sequences (excluded %d %s genes)",
        len(sequences), len(cta_ids), group,
    )
    return sequences


# ---------------------------------------------------------------------------
# Tissue-expressed genes (via PirlyGenes expression data)
# ---------------------------------------------------------------------------


def tissue_expressed_gene_ids(tissues, min_ntpm=1.0):
    """Gene IDs expressed in specified tissues above a threshold.

    Parameters
    ----------
    tissues : list of str
        Tissue names, e.g. ["heart_muscle", "lung", "brain"].
        Use :func:`available_tissues` to see the full list.

    min_ntpm : float
        Minimum normalized TPM to consider a gene "expressed".

    Returns
    -------
    set of str : Ensembl gene IDs
    """
    if not tissues:
        raise ValueError("tissues must be a non-empty list")
    pirlygenes = _check_pirlygenes("pan_cancer_expression")
    pce = pirlygenes.pan_cancer_expression()

    cols = _tissue_columns(pce, tissues)

    mask = pce[cols].max(axis=1) >= min_ntpm
    return set(pce.loc[mask, "Ensembl_Gene_ID"])


def tissue_expressed_sequences(tissues, min_ntpm=1.0, release=None):
    """Protein sequences of genes expressed in specified tissues.

    Resolves tissue gene membership, then uses :func:`sequences_from_gene_ids`.

    Parameters
    ----------
    tissues : list of str
    min_ntpm : float
    release : int, optional
        Ensembl release number. Defaults as described under "Which Ensembl
        release" in the module docstring.

    Returns
    -------
    dict : "GENE_NAME|TRANSCRIPT_ID" -> amino acid sequence
    """
    gene_ids = tissue_expressed_gene_ids(tissues, min_ntpm=min_ntpm)
    return sequences_from_gene_ids(list(gene_ids), release=release) if gene_ids else {}


def available_tissues():
    """List all available tissue names from PirlyGenes expression data."""
    pirlygenes = _check_pirlygenes("pan_cancer_expression")
    return sorted(_tissue_column_map(pirlygenes.pan_cancer_expression()))


# ---------------------------------------------------------------------------
# Transcript selection
# ---------------------------------------------------------------------------


_STANDARD_AMINO_ACIDS = frozenset(AMINO_ACIDS)
_GENE_CACHE_EVICT_BATCH = 256


def representative_transcript(transcripts):
    """The transcript whose translation stands for a protein.

    Ensembl can provide several translations of the same protein. For
    IZUMO2, C16orf90 and LLCFC1, choosing only by length selected
    incomplete-start alternatives beginning with ``X`` and caused MHCflurry
    to reject the CTA input (#573). This is topiary's one answer to "which
    translation?", shared by every gene source and by ``--protein-change``.

    Parameters
    ----------
    transcripts : iterable of pyensembl.Transcript
        The candidates to choose between: a gene's transcripts, or the
        subset of them that carries some further feature, such as the
        reference residue a protein change names. Candidates without a
        protein sequence are ignored.

    Returns
    -------
    pyensembl.Transcript or None
        The best transcript by, in order: a complete protein-coding
        translation first, then one using only the standard amino-acid
        alphabet, then the longest. Ties go to the lowest transcript ID, so
        the same release always gives the same answer. ``None`` when no
        candidate translates.

    Notes
    -----
    Completeness uses PyEnsembl's ``Transcript.complete`` property: annotated
    three-base start and stop codons and a coding sequence divisible by three.
    A GTF without annotated start codons leaves every transcript incomplete;
    the remaining rules still choose. The alphabet preference is a sequence
    property, not a claim about a predictor's accepted inputs or canonical
    transcript status. The selected sequence is returned without modification.
    """
    # Sorted by ID, so the first of several equally good transcripts is
    # deterministic on every run.
    translated = sorted(
        (t for t in transcripts if t.protein_sequence), key=lambda t: t.id)
    if not translated:
        return None
    if len(translated) == 1:
        return translated[0]

    # Sort once by the secondary rank keys (standard alphabet, then length,
    # preserving ascending transcript ID on ties via Timsort stability). The
    # first protein-coding transcript with `complete=True` in this order is
    # mathematically guaranteed to maximize (protein_coding and complete,
    # standard_aa, length, -id), avoiding `Transcript.complete` (and its
    # per-transcript exon/codon queries) on every lower-ranked isoform.
    ranked = sorted(
        translated,
        key=lambda t: (
            not _STANDARD_AMINO_ACIDS.issuperset(t.protein_sequence),
            -len(t.protein_sequence),
        ),
    )
    for transcript in ranked:
        if transcript.biotype == "protein_coding" and transcript.complete:
            return transcript
    return ranked[0]


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _sequences_for_genes(genome, identifiers, by="name"):
    """Get protein sequences for genes, one representative protein each."""
    sequences = {}
    for idx, ident in enumerate(identifiers, 1):
        try:
            if by == "name":
                genes = genome.genes_by_name(ident)
            else:
                genes = [genome.gene_by_id(ident)]
        except ValueError:
            logging.warning("Gene %s not found in Ensembl %s", ident, genome)
            continue
        for gene in genes:
            transcript = representative_transcript(gene.transcripts)
            if transcript:
                key = f"{gene.name}|{transcript.id}"
                sequences[key] = transcript.protein_sequence
        # Periodically evict unbounded per-gene/transcript/SQLite caches during
        # large proteome scans (e.g. >10k tissue-expressed genes) without
        # dropping the loaded FASTA dictionaries (#939).
        if idx % _GENE_CACHE_EVICT_BATCH == 0:
            _evict_genome_object_caches(genome)
    return sequences


# PirlyGenes has named its per-tissue normalized-TPM columns both ways:
# the prefix form (nTPM_lung) through 5.1, and the suffix form
# (lung_nTPM) in current releases, matching the suffix convention its
# own FPKM/TPM helpers accept.  Read tissue names under either spelling
# rather than pinning topiary to one of them.
_NTPM_PREFIX = "nTPM_"
_NTPM_SUFFIX = "_nTPM"


def _tissue_column_map(pce):
    """Map tissue name -> expression column, under either naming form."""
    columns: dict[str, str] = {}
    for col in pce.columns:
        if not isinstance(col, str):
            continue
        if col.endswith(_NTPM_SUFFIX):
            columns.setdefault(col[:-len(_NTPM_SUFFIX)], col)
        elif col.startswith(_NTPM_PREFIX):
            columns.setdefault(col[len(_NTPM_PREFIX):], col)
    return columns


def _tissue_columns(pce, tissues):
    """Resolve tissue names to expression columns, or explain what's there."""
    columns = _tissue_column_map(pce)
    bad = [t for t in tissues if t not in columns]
    if bad:
        raise ValueError(
            "Unknown tissue(s): %s. Available: %s"
            % (bad, sorted(columns))
        )
    return [columns[t] for t in tissues]


def _check_pirlygenes(*required_callables):
    """Load the PirlyGenes API used for tissue-expression data."""
    return require_dependency(
        "pirlygenes",
        feature="tissue-expression gene lists",
        required_callables=required_callables,
    )


ONCOREF_CTA_SPECIES = ("human", "dog", "mouse")
ONCOREF_EXCLUDED_ANTIGEN_GROUPS = frozenset({
    "all",
    "Unsafe",
    "Other",
    "Unsafe|Other",
})
ONCOREF_ORIGIN_COMPONENTS = frozenset({
    "germline",
    "embryo_fetal",
    "placenta",
    "sex_organ",
    "g",
    "dev",
    "pl",
    "o",
})
ONCOREF_ANTIGEN_FILTER_DEFAULTS: dict[str, Any] = {
    "origin": None,
    "exclude_origin": None,
    "sex": None,
    "pregnant": False,
    "lactating": False,
    "protect": (),
    "accept_loss": (),
    "absent": (),
    "allow_incomplete_scope": False,
    "ectopic_only": False,
    "replicated_only": False,
    "min_fold": 10.0,
    "min_patients": 0,
    "criteria": None,
    "mode": "all",
}
_BOOL_ANTIGEN_FILTERS = frozenset({
    "pregnant",
    "lactating",
    "allow_incomplete_scope",
    "ectopic_only",
    "replicated_only",
})
_COMPARTMENT_ANTIGEN_FILTERS = frozenset({
    "protect",
    "accept_loss",
    "absent",
})
_STR_ANTIGEN_FILTERS = frozenset({
    "origin",
    "exclude_origin",
    "sex",
    "mode",
})
_ONCOREF_SPECIES_ALIASES = {
    "human": "human",
    "homo_sapiens": "human",
    "homo sapiens": "human",
    "mouse": "mouse",
    "mus_musculus": "mouse",
    "mus musculus": "mouse",
    "dog": "dog",
    "canine": "dog",
    "canis_familiaris": "dog",
    "canis familiaris": "dog",
    "canis_lupus_familiaris": "dog",
    "canis lupus familiaris": "dog",
}
_ORIGIN_SUFFIXES = frozenset({"G", "Dev", "Pl", "O"})


def canonical_cta_species(species: str) -> str | None:
    """Return the canonical packaged OncoRef CTA species name or ``None``.

    Normalizes common, Latin, and ``pyensembl.normalize_species_name``
    spellings for human, dog, and mouse without importing ``oncoref`` during
    CLI startup.

    Parameters
    ----------
    species : str
        Species name or alias (for example ``"human"``, ``"dog"``,
        ``"canis_familiaris"``, ``"mouse"``, or ``"mus_musculus"``).

    Returns
    -------
    str or None
        ``"human"``, ``"dog"``, or ``"mouse"`` when supported by OncoRef's
        packaged CTA catalogs, otherwise ``None``.
    """
    if not isinstance(species, str):
        return None
    return _ONCOREF_SPECIES_ALIASES.get(species.strip().lower())


def validate_cta_group(group: str) -> str:
    """Validate and normalize an OncoRef candidate antigen group name.

    Rejects background and exclusion categories (``"all"``, ``"Unsafe"``,
    ``"Other"``, ``"Unsafe|Other"``) because passing one where a CTA or target
    candidate set is expected would invert self-proteome exclusion.

    Parameters
    ----------
    group : str
        OncoRef candidate antigen group such as ``"CTA"``, ``"CA"``, ``"RA"``,
        ``"CA|RA"``, ``"CTA-M"``, ``"CTA-F"``, ``"CTA-G"``, ``"CTA-Dev"``,
        ``"CTA-Pl"``, ``"CTA-O"``, or composite origin codes like
        ``"CTA-G+Dev"``.

    Returns
    -------
    str
        Stripped group name.

    Raises
    ------
    ValueError
        If ``group`` is not a non-empty string or names an exclusion/background
        category rather than a candidate antigen set.
    """
    if not isinstance(group, str) or not group.strip():
        raise ValueError(
            f"group must be a non-empty OncoRef candidate antigen group string; got {group!r}."
        )
    cleaned = group.strip()
    if cleaned in ONCOREF_EXCLUDED_ANTIGEN_GROUPS or cleaned.lower() == "all":
        raise ValueError(
            f"Unsupported OncoRef antigen group {group!r}: background and exclusion "
            f"categories ({', '.join(sorted(ONCOREF_EXCLUDED_ANTIGEN_GROUPS))}) are not "
            f"candidate target sets. Select a candidate set such as 'CTA', 'CA', 'RA', "
            f"'CA|RA', 'CTA-M', 'CTA-F', 'CTA-G', 'CTA-Dev', 'CTA-Pl', or 'CTA-O'."
        )
    return cleaned


def normalize_cta_filters(filters: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate and canonicalize ``oncoref.antigens`` filter arguments.

    Returns a deterministic mapping containing only active (non-default)
    filter values, sorted by key. Compartment iterables (``protect``,
    ``accept_loss``, ``absent``) are normalized to sorted unique tuples of
    strings; bare strings are rejected so callers do not accidentally iterate
    character-by-character (tracked upstream in ``pirl-unc/oncoref#921``).

    Parameters
    ----------
    filters : Mapping[str, Any], optional
        Mapping of ``oncoref.antigens.table`` keyword arguments.

    Returns
    -------
    dict[str, Any]
        Canonical active filter mapping with default entries omitted.

    Raises
    ------
    ValueError
        On unknown filter names or invalid value types/ranges.
    """
    if filters is None:
        return {}
    if not isinstance(filters, Mapping):
        raise ValueError(
            f"cta_filters must be a mapping of oncoref.antigens filter names to values; "
            f"got {type(filters).__name__}."
        )
    unknown = sorted(set(filters) - ONCOREF_ANTIGEN_FILTER_DEFAULTS.keys())
    if unknown:
        raise ValueError(
            f"Unsupported OncoRef antigen filter(s): {', '.join(map(repr, unknown))}. "
            f"Supported filters: {', '.join(sorted(ONCOREF_ANTIGEN_FILTER_DEFAULTS))}."
        )

    active: dict[str, Any] = {}
    for key in sorted(filters):
        raw = filters[key]
        default = ONCOREF_ANTIGEN_FILTER_DEFAULTS[key]
        if key in _BOOL_ANTIGEN_FILTERS:
            if not isinstance(raw, bool):
                raise ValueError(f"{key} must be a bool; got {raw!r}.")
            val: Any = raw
        elif key in _COMPARTMENT_ANTIGEN_FILTERS:
            if raw is None:
                val = ()
            elif isinstance(raw, (str, bytes)):
                raise ValueError(
                    f"{key} must be an iterable of compartment names, not a string; "
                    f"pass ({raw!r},) instead of {raw!r}."
                )
            elif not isinstance(raw, Iterable):
                raise ValueError(f"{key} must be an iterable of compartment names; got {raw!r}.")
            else:
                items = [str(item).strip() for item in raw]
                if any(not item for item in items):
                    raise ValueError(f"{key} entries must be non-empty strings; got {raw!r}.")
                val = tuple(sorted(set(items)))
        elif key in _STR_ANTIGEN_FILTERS:
            if raw is None:
                if key == "mode":
                    raise ValueError("mode must be a non-empty string (for example 'all').")
                val = None
            elif not isinstance(raw, str) or not raw.strip():
                raise ValueError(f"{key} must be a non-empty string or None; got {raw!r}.")
            else:
                val = raw.strip()
        elif key == "min_fold":
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"min_fold must be a positive finite number; got {raw!r}.")
            val = float(raw)
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"min_fold must be a positive finite number; got {raw!r}.")
        elif key == "min_patients":
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise ValueError(f"min_patients must be a non-negative integer; got {raw!r}.")
            if raw < 0:
                raise ValueError(f"min_patients must be a non-negative integer; got {raw!r}.")
            val = int(raw)
        elif key == "criteria":
            if raw is not None:
                is_default_fn = getattr(raw, "is_default", None)
                if callable(is_default_fn) and is_default_fn():
                    val = None
                else:
                    val = raw
            else:
                val = None
        else:
            val = raw

        if val != default:
            active[key] = val
    return active


def _canonical_json_value(value: Any) -> Any:
    """Convert dataclass/set/tuple structures into canonical JSON-serializable objects."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _canonical_json_value(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(k): _canonical_json_value(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (set, frozenset)):
        return sorted((_canonical_json_value(v) for v in value), key=lambda x: json.dumps(x, sort_keys=True))
    if isinstance(value, (list, tuple)):
        return [_canonical_json_value(v) for v in value]
    return value


def format_cta_filter_label(
    group: str = "CTA",
    filters: Mapping[str, Any] | None = None,
) -> str:
    """Format a deterministic ``reference_version`` label suffix for OncoRef CTA filters.

    Returns ``""`` when ``group == "CTA"`` and no non-default filters are
    active, preserving the default ``non_cta+cta-oncoref-<version>`` label.

    Parameters
    ----------
    group : str, optional
        OncoRef candidate antigen group (default ``"CTA"``).
    filters : Mapping[str, Any], optional
        OncoRef ``oncoref.antigens`` filter arguments.

    Returns
    -------
    str
        Deterministic suffix starting with ``"+"`` when any non-default option
        is set, otherwise ``""``.
    """
    cleaned_group = validate_cta_group(group)
    active = normalize_cta_filters(filters)
    parts: list[str] = []
    if cleaned_group != "CTA":
        parts.append(f"+group-{cleaned_group}")
    for key, val in active.items():
        if isinstance(val, bool):
            parts.append(f"+{key}-{'true' if val else 'false'}")
        elif isinstance(val, tuple):
            parts.append(f"+{key}-{','.join(val)}")
        elif key == "criteria":
            payload = json.dumps(_canonical_json_value(val), sort_keys=True, default=repr)
            digest = hashlib.sha256(payload.encode()).hexdigest()[:12]
            parts.append(f"+criteria-sha256:{digest}")
        else:
            parts.append(f"+{key}-{val}")
    return "".join(parts)


def _normalize_gene_id(gene_id: Any) -> str:
    """Strip numeric Ensembl version suffixes while preserving ``_PAR_Y`` suffixes."""
    from pyensembl import normalize_ensembl_id

    return normalize_ensembl_id(str(gene_id), preserve_par_y=True)


def _extract_gene_ids(series):
    """Extract normalized string gene IDs from an OncoRef gene_ids column.

    Strips numeric Ensembl version suffixes (``ENSG00000182378.14`` →
    ``ENSG00000182378``) while preserving GENCODE pseudoautosomal Y suffixes
    (``ENSG00000182378.14_PAR_Y`` → ``ENSG00000182378_PAR_Y``) so Y-linked PAR
    copies never collapse onto the unsuffixed X-linked gene ID.
    """
    out: set[str] = set()
    for members in series:
        if isinstance(members, str):
            members = json.loads(members)
        for gene_id in members:
            out.add(_normalize_gene_id(gene_id))
    return out


def _gene_id_series(table):
    """Return the member gene-ID column from an OncoRef antigens or dispositions frame."""
    if "member_gene_ids" in table.columns:
        return table["member_gene_ids"]
    return table["gene_ids"]


def _shared_sequence_roles(table):
    """Derive ``exclude``/``allow``/``review`` shared-sequence roles from ``oncoref.antigens``."""
    import pandas as pd

    if "shared_sequence" in table.columns:
        return table["shared_sequence"]
    roles = pd.Series("review", index=table.index, dtype="object")
    is_unsafe = table["category"].eq("Unsafe").fillna(False)
    assessed = (
        table["assessment_status"].eq("screened").fillna(False)
        if "assessment_status" in table.columns
        else pd.Series(False, index=table.index, dtype=bool)
    )
    ident_ok = (
        table["identity_translation_pass"].eq(True).fillna(False)
        if "identity_translation_pass" in table.columns
        else pd.Series(True, index=table.index, dtype=bool)
    )
    roles = roles.mask((~is_unsafe) & assessed & ident_ok, "allow")
    roles = roles.mask(is_unsafe, "exclude")
    return roles


def _callable_accepts_kwarg(fn, kwarg_name: str) -> bool:
    """Return True if *fn* accepts *kwarg_name* explicitly or via ``**kwargs``."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return kwarg_name in params or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
    )


def _is_valid_origin_code(antigens, value: str) -> bool:
    """Return True if *value* is a valid single or composite OncoRef origin code."""
    checker = getattr(antigens, "is_origin_code", None)
    if callable(checker):
        return bool(checker(value))
    if value.startswith("CTA-"):
        body = value[4:]
    elif value.startswith("RA-"):
        body = value[3:]
    else:
        return False
    parts = body.split("+")
    return bool(parts) and all(p in _ORIGIN_SUFFIXES for p in parts) and len(parts) == len(set(parts))


def _validate_origin_token(antigens, param_name: str, value: str) -> None:
    """Validate ``origin`` / ``exclude_origin`` before forwarding to OncoRef.

    Guards against silent empty/no-op filtering on unrecognized tokens
    (tracked upstream in ``pirl-unc/oncoref#921``).
    """
    if value.lower() in ONCOREF_ORIGIN_COMPONENTS or _is_valid_origin_code(antigens, value):
        return
    raise ValueError(
        f"Unsupported OncoRef {param_name}={value!r}. Use a component token "
        f"('germline'/'G', 'embryo_fetal'/'Dev', 'placenta'/'Pl', 'sex_organ'/'O') "
        f"or an origin code (for example 'CTA-G', 'CTA-Dev', 'CTA-Pl', 'CTA-O', "
        f"'CTA-G+Dev', or 'RA-G')."
    )


def _load_oncoref_dispositions(antigens, oncoref_species: str, requested_species: str):
    """Load packaged OncoRef dispositions without unused annotation joins when supported."""
    kwargs: dict[str, object] = {"species": oncoref_species}
    if _callable_accepts_kwarg(antigens.table, "include_annotations"):
        kwargs["include_annotations"] = False
    try:
        return antigens.table("all", **kwargs)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Packaged oncoref cancer-testis antigen lists are unavailable "
            f"for species={requested_species!r} (supported packaged species: "
            f"{', '.join(ONCOREF_CTA_SPECIES)}). Pass a species-appropriate "
            f"set/callable or use SelfProteome.from_oncoref_bundle(...)."
        ) from exc


def _resolve_cta_gene_ids_for_source(
    *,
    species="human",
    group="CTA",
    origin=None,
    exclude_origin=None,
    sex=None,
    pregnant=False,
    lactating=False,
    protect=(),
    accept_loss=(),
    absent=(),
    allow_incomplete_scope=False,
    ectopic_only=False,
    replicated_only=False,
    min_fold=10.0,
    min_patients=0,
    criteria=None,
    mode="all",
) -> set[str]:
    """Forward CTA/antigen selection from sequence/fragment loaders to :func:`cta_gene_ids`."""
    cleaned_group = validate_cta_group(group)
    active = normalize_cta_filters({
        "origin": origin,
        "exclude_origin": exclude_origin,
        "sex": sex,
        "pregnant": pregnant,
        "lactating": lactating,
        "protect": protect,
        "accept_loss": accept_loss,
        "absent": absent,
        "allow_incomplete_scope": allow_incomplete_scope,
        "ectopic_only": ectopic_only,
        "replicated_only": replicated_only,
        "min_fold": min_fold,
        "min_patients": min_patients,
        "criteria": criteria,
        "mode": mode,
    })
    if species == "human" and cleaned_group == "CTA" and not active:
        return cta_gene_ids()
    return cta_gene_ids(cleaned_group, species=species, **active)


def cta_gene_ids(
    group: str = "CTA",
    *,
    species: str = "human",
    origin: str | None = None,
    exclude_origin: str | None = None,
    sex: str | None = None,
    pregnant: bool = False,
    lactating: bool = False,
    protect: Iterable[str] = (),
    accept_loss: Iterable[str] = (),
    absent: Iterable[str] = (),
    allow_incomplete_scope: bool = False,
    ectopic_only: bool = False,
    replicated_only: bool = False,
    min_fold: float = 10.0,
    min_patients: int = 0,
    criteria=None,
    mode: str = "all",
) -> set[str]:
    """Return Ensembl gene IDs for an OncoRef candidate antigen group.

    One implementation for every caller that needs antigen membership:
    :func:`cta_sequences`, :func:`cta_fragments`, :func:`non_cta_sequences`,
    and :meth:`topiary.SelfProteome.from_ensembl` (``include="non_cta"``).
    Delegates directly to :mod:`oncoref.antigens` so Topiary and OncoRef share
    one taxonomy and filtering contract.

    Parameters
    ----------
    group : str, optional
        OncoRef candidate antigen group (default ``"CTA"``). Accepted values
        include ``"CTA"``, ``"CA"``, ``"RA"``, ``"CA|RA"``, sex-restricted
        sets (``"CTA-M"``, ``"CTA-F"``, ``"CTA-E"``, ``"CTA-MF"``, ``"CTA-P"``,
        ``"RA-*"``), and single or composite origin codes (``"CTA-G"``,
        ``"CTA-Dev"``, ``"CTA-Pl"``, ``"CTA-O"``, ``"CTA-G+Dev"``,
        ``"RA-*"``). Background/exclusion categories (``"all"``, ``"Unsafe"``,
        ``"Other"``, ``"Unsafe|Other"``) are refused.
    species : str, optional
        Packaged screened catalogs exist for ``"human"``, ``"dog"``, and
        ``"mouse"`` (including Ensembl/Latin aliases). Unsupported or
        unassessed species raise rather than silently returning another
        species' list.
    origin : str, optional
        OncoRef coarse biological-origin filter. Component tokens
        (``"germline"``/``"G"``, ``"embryo_fetal"``/``"Dev"``,
        ``"placenta"``/``"Pl"``, ``"sex_organ"``/``"O"``) perform a
        non-disjoint membership check across ``reproductive_origin_classes``;
        exact composite codes (e.g. ``"CTA-O"``, ``"CTA-Dev+Pl"``) match
        ``cta_origin_code`` exactly.
    exclude_origin : str, optional
        Coarse biological-origin exclusion with the same component vs exact
        code semantics as ``origin``.
    sex : {"male", "female"}, optional
        Protect adult male or female reproductive and resting mammary organs
        in OncoRef host-context filtering.
    pregnant : bool, optional
        Protect embryonic, placental, and lactating-mammary compartments
        (fails closed to empty unless ``allow_incomplete_scope=True``).
    lactating : bool, optional
        Protect lactating mammary compartment.
    protect, accept_loss, absent : iterable of str, optional
        Compartment overrides forwarded to ``oncoref.antigens.table``.
    allow_incomplete_scope : bool, optional
        Allow host-context screening over compartments with incomplete fetal
        coverage (for example when ``pregnant=True``).
    ectopic_only : bool, optional
        Keep only targets with confirmed ectopic tumor activation outside
        homologous source organs.
    replicated_only : bool, optional
        Keep only targets supported by at least two independent patients or
        tumor samples.
    min_fold : float, optional
        Minimum tumor enrichment fold (default ``10.0``).
    min_patients : int, optional
        Minimum supporting tumor patients (default ``0``).
    criteria : oncoref.antigens.AntigenCriteria, optional
        Custom OncoRef ``AntigenCriteria`` object.
    mode : {"all", "loose", "standard", "strict"}, optional
        OncoRef target-filter stringency preset (default ``"all"``).

    Returns
    -------
    set of str
        Normalized Ensembl gene IDs (version suffixes stripped, ``_PAR_Y``
        preserved).

    Raises
    ------
    ValueError
        If ``group``, ``species``, or any OncoRef filter option is unsupported
        or unassessed.
    ImportError
        If ``oncoref.antigens`` is missing or incompatible.
    """
    cleaned_group = validate_cta_group(group)
    active = normalize_cta_filters({
        "origin": origin,
        "exclude_origin": exclude_origin,
        "sex": sex,
        "pregnant": pregnant,
        "lactating": lactating,
        "protect": protect,
        "accept_loss": accept_loss,
        "absent": absent,
        "allow_incomplete_scope": allow_incomplete_scope,
        "ectopic_only": ectopic_only,
        "replicated_only": replicated_only,
        "min_fold": min_fold,
        "min_patients": min_patients,
        "criteria": criteria,
        "mode": mode,
    })
    oncoref_species = canonical_cta_species(species) or species

    # Fast path for the default unmodified CTA catalog: avoids cold
    # target_selection / annotation overhead while staying exact-parity with
    # oncoref.antigens.gene_ids("CTA", species=...) and enforcing the
    # fail-closed assessment_status == "screened" guard.
    if cleaned_group == "CTA" and not active:
        antigens = require_dependency(
            "oncoref.antigens",
            feature="cancer-testis antigen gene lists",
            required_callables=("table",),
        )
        dispositions = _load_oncoref_dispositions(antigens, oncoref_species, species)
        has_screened = (
            "assessment_status" in dispositions.columns
            and bool((dispositions["assessment_status"] == "screened").any())
        )
        if not has_screened:
            raise ValueError(
                f"Packaged oncoref cancer-testis antigen lists for "
                f"species={species!r} are unassessed in the installed wheel. "
                f"Use SelfProteome.from_oncoref_bundle(...) with a verified "
                f"species bundle or pass an explicit cta_source set/callable."
            )
        roles = _shared_sequence_roles(dispositions)
        selected = dispositions[
            (dispositions["category"] == "CTA") & (roles == "allow")
        ]
        return _extract_gene_ids(_gene_id_series(selected))

    antigens = require_dependency(
        "oncoref.antigens",
        feature="cancer-testis antigen gene lists",
        required_callables=("gene_ids",),
    )
    try:
        import oncoref.antigen_sets as oncoref_antigen_sets
    except ImportError:
        oncoref_antigen_sets = None
    if oncoref_antigen_sets is not None and cleaned_group in getattr(
        oncoref_antigen_sets, "EXCLUSION_CATEGORIES", ()
    ):
        raise ValueError(
            f"Unsupported OncoRef antigen group {group!r}: exclusion categories "
            f"are not candidate target sets."
        )

    if "origin" in active:
        _validate_origin_token(antigens, "origin", active["origin"])
    if "exclude_origin" in active:
        _validate_origin_token(antigens, "exclude_origin", active["exclude_origin"])

    call_kwargs: dict[str, Any] = {"species": oncoref_species, **active}
    if _callable_accepts_kwarg(antigens.gene_ids, "include_annotations"):
        call_kwargs["include_annotations"] = False
    try:
        raw_ids = antigens.gene_ids(cleaned_group, **call_kwargs)
    except KeyError as exc:
        if "mode" in active:
            valid_modes = ("all", "loose", "standard", "strict")
            try:
                import oncoref.target_filters as oncoref_target_filters

                modes = getattr(oncoref_target_filters, "FILTER_MODES", None)
                if modes:
                    valid_modes = tuple(modes)
            except ImportError:
                pass
            raise ValueError(
                f"Unsupported OncoRef filter mode {active['mode']!r}. "
                f"Use one of {', '.join(map(repr, valid_modes))}."
            ) from exc
        raise
    except (TypeError, ValueError) as exc:
        if canonical_cta_species(species) is None:
            raise ValueError(
                f"Packaged oncoref cancer-testis antigen lists are unavailable "
                f"for species={species!r} (supported packaged species: "
                f"{', '.join(ONCOREF_CTA_SPECIES)}). Pass a species-appropriate "
                f"set/callable or use SelfProteome.from_oncoref_bundle(...)."
            ) from exc
        raise
    return {_normalize_gene_id(g) for g in raw_ids}
