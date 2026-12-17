"""
Built-in protein sequence sources from Ensembl and PirlyGenes.

Provides functions to load protein sequences for prediction from:
- Full Ensembl proteome (any species/release)
- Gene lists (by name or ID)
- Transcript lists (by name or ID)
- Cancer-testis antigen (CTA) genes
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

import logging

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
    sequences = {}
    for protein_id in genome.protein_ids():
        seq = genome.protein_sequence(protein_id)
        if seq:
            sequences[protein_id] = seq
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
    tier="default",
    expression=None,
    min_expression=None,
    allow_cohort_proxy=False,
):
    """Protein sequences from cancer-testis antigen (CTA) genes.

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
    tier : str, optional
        OncoRef CTA tier passed to :func:`cta_gene_ids` (default ``"default"``).
    expression : BulkGeneExpressionLookup, CohortProxyExpressionLookup, GeneExpressionTable, or Mapping, optional
        Optional whole-gene expression source used to filter CTA genes.
        Requires ``min_expression`` to be specified explicitly.
    min_expression : float, optional
        Minimum expression value (e.g. ``1.0`` TPM) required to retain a CTA
        gene when ``expression`` is supplied.
    allow_cohort_proxy : bool, optional
        Cohort medians are not patient RNA measurements; gating CTA selection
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
            tier=tier,
            expression=expression,
            min_expression=min_expression,
            allow_cohort_proxy=allow_cohort_proxy,
        )
        return {
            f"{fragment.gene}|{fragment.transcript_id}": fragment.sequence
            for fragment in fragments
        }
    if species == "human":
        gene_ids = cta_gene_ids() if tier == "default" else cta_gene_ids(tier=tier)
        return sequences_from_gene_ids(list(gene_ids), release=release) if gene_ids else {}
    gene_ids = cta_gene_ids(tier=tier, species=species)
    return (
        sequences_from_gene_ids(list(gene_ids), release=release, species=species)
        if gene_ids
        else {}
    )


def cta_fragments(
    release=None,
    *,
    species="human",
    tier="default",
    expression=None,
    min_expression=None,
    allow_cohort_proxy=False,
    sample_name=None,
):
    """Build :class:`~topiary.ProteinFragment` records for OncoRef CTA genes.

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
    tier : str, optional
        OncoRef CTA tier passed to :func:`cta_gene_ids` (default ``"default"``).
    expression : BulkGeneExpressionLookup, CohortProxyExpressionLookup, GeneExpressionTable, or Mapping, optional
        Optional whole-gene expression source to attach to every CTA fragment.
    min_expression : float, optional
        Minimum ``gene_expression`` value required to keep a CTA fragment.
        Requires ``expression``. When ``expression`` is a
        :class:`~topiary.rna.CohortProxyExpressionLookup`, also requires
        ``allow_cohort_proxy=True``.
    allow_cohort_proxy : bool, optional
        Must be ``True`` to gate CTA fragments with a
        :class:`~topiary.rna.CohortProxyExpressionLookup`.
    sample_name : str, optional
        Optional sample label applied to each returned fragment.

    Returns
    -------
    list of ProteinFragment
        One ``source_type="cta"`` fragment per retained CTA gene, ordered by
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

    if species == "human":
        raw_gene_ids = cta_gene_ids() if tier == "default" else cta_gene_ids(tier=tier)
    else:
        raw_gene_ids = cta_gene_ids(tier=tier, species=species)
    gene_ids = sorted(raw_gene_ids)
    if not gene_ids:
        return []
    genome = ensembl_genome(release, species)

    fragments: list[ProteinFragment] = []
    for gene_id in gene_ids:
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
            raw_tid = str(occ.get("transcript_id") or rec_id)
            transcript_id = raw_tid.split(".", 1)[0] if raw_tid else ""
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



def non_cta_sequences(release=None, *, species="human"):
    """Protein sequences from all non-CTA genes.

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

    Returns
    -------
    dict : protein_id -> amino acid sequence
    """
    cta_ids = cta_gene_ids() if species == "human" else cta_gene_ids(species=species)
    genome = ensembl_genome(release, species)
    sequences = {}
    for protein_id in genome.protein_ids():
        try:
            gene_id = genome.gene_id_of_protein_id(protein_id)
        except ValueError:
            continue
        if gene_id not in cta_ids:
            seq = genome.protein_sequence(protein_id)
            if seq:
                sequences[protein_id] = seq
    logging.info(
        "Loaded %d non-CTA protein sequences (excluded %d CTA genes)",
        len(sequences), len(cta_ids),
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
    def rank(transcript):
        sequence = transcript.protein_sequence
        return (
            transcript.biotype == "protein_coding" and transcript.complete,
            set(AMINO_ACIDS).issuperset(sequence),
            len(sequence),
        )

    # Sorted by ID, so the first of several equally good transcripts — which
    # is the one max() returns — is the same on every run.
    translated = sorted(
        (t for t in transcripts if t.protein_sequence), key=lambda t: t.id)
    return max(translated, key=rank) if translated else None


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _sequences_for_genes(genome, identifiers, by="name"):
    """Get protein sequences for genes, one representative protein each."""
    sequences = {}
    for ident in identifiers:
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
    """Load the PirlyGenes API used for CTA and tissue-expression data."""
    return require_dependency(
        "pirlygenes",
        feature="cancer-testis antigen and tissue-expression gene lists",
        required_callables=required_callables,
    )


ONCOREF_CTA_SPECIES = ("human", "dog", "mouse")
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


def canonical_cta_species(species: str) -> str | None:
    """Return the canonical packaged OncoRef CTA species name or ``None``.

    Normalizes common, Latin, and ``pyensembl.normalize_species_name``
    spellings for human, dog, and mouse (including ``"canis_familiaris"``,
    tracked upstream in ``pirl-unc/oncoref#917``).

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


# oncoref is the single authority for cancer-testis antigen membership.
# ``"pirlygenes"`` and ``"tsarina"`` are retained as compatibility aliases
# pointing to ``"oncoref"`` so every spelling resolves through the same
# versioned ``oncoref.antigens`` policy without drift (topiary#124, #649, #686).
_CTA_SOURCES = {
    "oncoref": ("oncoref.antigens", "antigens"),
}
_CTA_SOURCE_ALIASES = {
    "pirlygenes": "oncoref",
    "tsarina": "oncoref",
}

# Which genes count as cancer-testis antigens is a real decision with a wide
# spread, so it belongs to the caller. These are the tiers that answer it.
# oncoref's complements (``excluded``, ``never_expressed``) and its
# clinical-target list are deliberately absent: passing one where a CTA
# definition is expected would exclude the wrong genes from a self proteome.
CTA_TIERS = {
    "default": "cta_selection_default",                        # category == "CTA" & shared_sequence == "allow"
    "filtered": "cta_selection_filtered",                      # shared_sequence == "allow" (CTA + allowed non-Unsafe)
    "unfiltered": "unfiltered_gene_ids",                       # all non-Unsafe entities in oncoref.antigens
    "testis_restricted": "testis_restricted_gene_ids",         # oncoref.antigens.gene_ids("CTA", origin="germline")
    "placental_restricted": "placental_restricted_gene_ids",   # oncoref.antigens.gene_ids("CTA", origin="placenta")
    "legacy": "legacy_antigen_set",                            # compatibility alias -> oncoref.antigens.gene_ids("CTA")
}


def _extract_gene_ids(series):
    """Extract normalized string gene IDs from an OncoRef gene_ids column.

    Strips numeric Ensembl version suffixes (``ENSG00000182378.14`` →
    ``ENSG00000182378``) while preserving GENCODE pseudoautosomal Y suffixes
    (``ENSG00000182378.14_PAR_Y`` → ``ENSG00000182378_PAR_Y``) so Y-linked PAR
    copies never collapse onto the unsuffixed X-linked gene ID.
    """
    import json
    import re

    out: set[str] = set()
    for members in series:
        if isinstance(members, str):
            members = json.loads(members)
        for gene_id in members:
            out.add(re.sub(r"\.\d+(?=$|_PAR_Y$)", "", str(gene_id)))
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


def _load_oncoref_dispositions(antigens, oncoref_species: str, requested_species: str):
    """Load packaged OncoRef dispositions without unused annotation joins when supported."""
    import inspect

    kwargs: dict[str, object] = {"species": oncoref_species}
    try:
        params = inspect.signature(antigens.table).parameters
        if "include_annotations" in params or any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        ):
            kwargs["include_annotations"] = False
    except (TypeError, ValueError):
        pass
    try:
        return antigens.table("all", **kwargs)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Packaged oncoref cancer-testis antigen lists are unavailable "
            f"for species={requested_species!r} (supported packaged species: "
            f"{', '.join(ONCOREF_CTA_SPECIES)}). Pass a species-appropriate "
            f"set/callable or use SelfProteome.from_oncoref_bundle(...)."
        ) from exc


def cta_gene_ids(source=None, tier="default", species="human"):
    """The Ensembl gene IDs that count as cancer-testis antigens.

    One implementation for every caller that needs the membership: the
    ``cta_sequences`` / ``non_cta_sequences`` exclusion sources here, and
    ``SelfProteome``'s ``include="non_cta"`` scope. Two copies could
    disagree about which genes leave a self proteome.

    Parameters
    ----------
    source : str, optional
        ``"oncoref"`` (the default and single authority), or its compatibility
        aliases ``"pirlygenes"`` and ``"tsarina"``. All three select the same
        ``oncoref.antigens`` catalog.
    tier : str
        Which membership counts as a CTA:

        - ``"default"``: OncoRef's current ``oncoref.antigens`` screened direct
          CTA set (``category == "CTA"`` and ``shared_sequence == "allow"``;
          never includes ``Unsafe`` genes).
        - ``"filtered"``: OncoRef's current ``oncoref.antigens`` shared-sequence
          allowlist (``shared_sequence == "allow"``, covering screened ``CTA``
          and allowed non-``Unsafe`` entities; never includes ``Unsafe`` genes).
        - ``"unfiltered"``: All non-``Unsafe`` entities in ``oncoref.antigens``.
        - ``"testis_restricted"`` / ``"placental_restricted"``: OncoRef's
          germline and placental CTA origin subsets.
        - ``"legacy"``: Compatibility alias resolving through
          ``oncoref.antigens.gene_ids("CTA", species=...)`` (equivalent to
          ``"default"`` on ``oncoref >= 1.67.16`` without depending on
          ``oncoref.antigen_sets``).

        See :data:`CTA_TIERS`.
    species : str
        Packaged screened catalogs exist for ``"human"``, ``"dog"``, and
        ``"mouse"`` (including Ensembl/Latin aliases). Unsupported or
        unassessed species raise rather than silently returning another
        species' list.

    Returns
    -------
    set of str
        Ensembl gene IDs.

    Raises
    ------
    ValueError
        The source, tier or species is unsupported.
    ImportError
        The installed source is missing, broken or incompatible.
    """
    source = _CTA_SOURCE_ALIASES.get(source, source or "oncoref")
    if source not in _CTA_SOURCES:
        raise ValueError(
            f"Unsupported CTA source: {source!r}. Use "
            f"{', '.join(map(repr, sorted({**_CTA_SOURCES, **_CTA_SOURCE_ALIASES})))}."
        )
    if tier not in CTA_TIERS:
        raise ValueError(
            f"Unsupported CTA tier: {tier!r}. Use "
            f"{', '.join(map(repr, sorted(CTA_TIERS)))}."
        )
    if source == "oncoref":
        oncoref_species = canonical_cta_species(species) or species
        if tier in ("default", "filtered", "unfiltered", "legacy"):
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
            if tier in ("default", "legacy"):
                selected = dispositions[
                    (dispositions["category"] == "CTA") & (roles == "allow")
                ]
                return _extract_gene_ids(_gene_id_series(selected))
            if tier == "filtered":
                selected = dispositions[roles == "allow"]
                return _extract_gene_ids(_gene_id_series(selected))
            non_unsafe = dispositions[dispositions["category"] != "Unsafe"]
            return _extract_gene_ids(_gene_id_series(non_unsafe))
        if tier in ("testis_restricted", "placental_restricted"):
            antigens = require_dependency(
                "oncoref.antigens",
                feature="cancer-testis antigen gene lists",
                required_callables=("gene_ids",),
            )
            origin = "germline" if tier == "testis_restricted" else "placenta"
            try:
                raw_ids = antigens.gene_ids(
                    "CTA", species=oncoref_species, origin=origin
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Packaged oncoref cancer-testis antigen lists for "
                    f"tier={tier!r} are unavailable for species={species!r} "
                    f"(supported packaged species: {', '.join(ONCOREF_CTA_SPECIES)}). "
                    f"Pass a species-appropriate set or callable."
                ) from exc
            return {str(g) for g in raw_ids}
    raise ValueError(f"Unsupported CTA source: {source!r}.")
