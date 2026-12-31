"""Isovar ``RNACandidate`` conversion and persisted Isovar table reconstruction (#1012).

Extracted from :mod:`topiary.io_isovar` to keep candidate-level conversion
(:func:`fragment_from_rna_candidate`, :func:`fragments_from_isovar`,
:func:`reconstruct_isovar_fragments`) cleanly decoupled from live Isovar BAM
assembly. Public functions remain re-exported from :mod:`topiary.io_isovar`
and :mod:`topiary`.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from numbers import Integral
import os
from pathlib import Path
from typing import Optional

from .dependencies import require_dependency
from .evidence import ISOVAR_ASSEMBLY, RNA_ALIGNMENT
from .isovar_evidence import rna_initiation_annotations, sv_junction_evidence
from .isovar_rna_support import normal_rna_annotations
from .protein_fragment import (
    ProteinFragment,
    format_variant_label,
    make_fragment_id,
    require_sample_name,
)
from .serialization import normalize_python_types


def _as_finite_float(value) -> Optional[float]:
    """Return a finite float, or None when absent / NaN / non-numeric."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _extract_library_normalization_annotations(
    rates: Mapping | None = None,
    library_counts=None,
) -> dict:
    """Extract uniform Isovar 2.7+ RPM/FPM rates and denominator provenance annotations.

    Keeps ``N_total`` rates (``rna_reads_per_million``, ``rna_fragments_per_million``)
    and ``N_aligned`` rates (``rna_aligned_reads_per_million``,
    ``rna_aligned_fragments_per_million``) separate without conflating denominators.
    Returns an empty dict when neither rates nor *library_counts* are present.
    """
    out: dict = {}
    if isinstance(rates, Mapping):
        for src_key, dst_key in (
            ("reads_per_million", "rna_reads_per_million"),
            ("fragments_per_million", "rna_fragments_per_million"),
            ("aligned_reads_per_million", "rna_aligned_reads_per_million"),
            ("aligned_fragments_per_million", "rna_aligned_fragments_per_million"),
        ):
            val = _as_finite_float(rates.get(src_key))
            if val is not None:
                out[dst_key] = val

    if library_counts is not None:
        if isinstance(library_counts, Mapping):
            lc_data = library_counts
        elif callable(getattr(library_counts, "to_dict", None)):
            lc_data = library_counts.to_dict()
        else:
            lc_data = {
                "count_method": getattr(library_counts, "count_method", None),
                "denominator_basis": getattr(library_counts, "denominator_basis", None),
                "total_reads": getattr(library_counts, "total_reads", None),
                "total_fragments": getattr(library_counts, "total_fragments", None),
                "aligned_reads": getattr(
                    library_counts,
                    "effective_aligned_reads",
                    getattr(library_counts, "aligned_reads", None),
                ),
                "aligned_fragments": getattr(
                    library_counts,
                    "effective_aligned_fragments",
                    getattr(library_counts, "aligned_fragments", None),
                ),
                "unmapped_reads": getattr(library_counts, "unmapped_reads", None),
                "mapping_rate": getattr(library_counts, "mapping_rate", None),
                "unmapped_records_unavailable": getattr(
                    library_counts, "unmapped_records_unavailable", None
                ),
            }
        if isinstance(lc_data, Mapping):
            for src_key, dst_key in (
                ("count_method", "rna_library_count_method"),
                ("denominator_basis", "rna_library_denominator_basis"),
                ("total_reads", "rna_library_total_reads"),
                ("total_fragments", "rna_library_total_fragments"),
                ("aligned_reads", "rna_library_aligned_reads"),
                ("aligned_fragments", "rna_library_aligned_fragments"),
                ("unmapped_reads", "rna_library_unmapped_reads"),
                ("mapping_rate", "rna_library_mapping_rate"),
                ("unmapped_records_unavailable", "rna_library_unmapped_records_unavailable"),
            ):
                val = lc_data.get(src_key)
                if val is not None:
                    out[dst_key] = normalize_python_types(val)
    return out



def _disposition(value, name):
    """A filter outcome as ``True``/``False``, or ``None`` when unknown."""
    import math
    import numpy as np

    if value is None or (isinstance(value, (float, np.floating)) and math.isnan(value)):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)
    raise ValueError(f"Isovar filter outcome {name!r} must be boolean; got {value!r}.")


def _as_count(value, field="count"):
    """Keep omitted Isovar measurements distinct from malformed counts."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"Isovar {field} must be a nonnegative integer or None, got {value!r}")
    return int(value)


def _candidate_fragment_id(kind, candidate_id, sequence):
    # Keep the raw ID in the hash, as sanitizing the readable prefix can
    # otherwise merge distinct candidate IDs containing punctuation.
    return make_fragment_id(f"isovar:{kind}:{candidate_id}", sequence, qualifiers=(candidate_id,))


ISOVAR_KIND_TO_SOURCE_TYPE: dict[str, str] = {
    "variant": "variant:rna_assembled",
    "ncorf": "variant:ncorf_rna_assembled",
    "sv": "variant:sv_rna_assembled",
    "fusion": "sv:fusion_rna_assembled",
    "viral": "viral:rna_assembled",
    "antigen_isoform": "cta:isoform_rna_assembled",
}


def _format_candidate_variant_label(origin: dict) -> Optional[str]:
    """Format a variant coordinate label from ``RNACandidate.origin`` when present."""
    raw = origin.get("variant")
    if raw is None:
        return None
    if isinstance(raw, str):
        text = raw.strip()
        return text or None
    if isinstance(raw, dict):
        contig = raw.get("contig")
        start = raw.get("start")
        ref = raw.get("ref")
        alt = raw.get("alt")
        if contig is not None and start is not None and ref is not None and alt is not None:
            contig_s = str(contig)
            if not contig_s.startswith("chr"):
                contig_s = f"chr{contig_s}"
            return f"{contig_s}:{start}:{ref}>{alt}"
    return format_variant_label(raw)


def fragment_from_rna_candidate(
    candidate,
    *,
    sample_name: Optional[str] = None,
    source_label: Optional[str] = None,
    reference_name: Optional[str] = None,
    default_species: Optional[str] = None,
    gene_expression: float | Mapping[str, float] | None = None,
    transcript_expression: float | Mapping[str, float] | None = None,
    library_counts=None,
) -> ProteinFragment:
    """Convert one ``isovar.RNACandidate`` into a :class:`~topiary.ProteinFragment`.

    Covers all six Isovar RNA target families (``variant``, ``ncorf``, ``sv``,
    ``fusion``, ``viral``, ``antigen_isoform``) with uniform 0-based half-open
    ``target_intervals``, translation-verified sequences, native ``measured``
    RNA read/fragment support, and explicit partial/ambiguous provenance.

    Parameters
    ----------
    candidate : isovar.RNACandidate
        Unified RNA candidate from Isovar >= 1.119.0.
    sample_name : str, optional
        Sample label applied to the returned fragment.
    source_label : str, optional
        Isovar ``source`` identifier from the owning ``RNACandidateSet``.
    reference_name : str, optional
        Reference genome build name from the owning ``RNACandidateSet``.
    default_species : str, optional
        Fallback species from the owning ``RNACandidateSet`` when
        ``candidate.species`` is ``None``.
    gene_expression, transcript_expression : float or mapping, optional
        Pre-resolved abundance, or values keyed by gene or transcript ID.
        Lookup requires a single unambiguous identifier. The full source
        lists remain in annotations.
    library_counts : mapping or VariantLibraryCounts, optional
        Whole-library denominators for the supplied rates.

    Returns
    -------
    ProteinFragment
    """
    from .protein_fragment import MEASURED

    kind = str(getattr(candidate, "kind", ""))
    if kind not in ISOVAR_KIND_TO_SOURCE_TYPE:
        raise ValueError(
            f"Unsupported RNACandidate.kind {kind!r}; expected one of "
            f"{sorted(ISOVAR_KIND_TO_SOURCE_TYPE)}."
        )
    amino_acids = str(candidate.amino_acids)
    if not amino_acids:
        raise ValueError("RNACandidate.amino_acids must be a non-empty string.")

    target_intervals = (
        [tuple(pair) for pair in candidate.target_intervals]
        if candidate.target_intervals
        else None
    )

    if kind == "fusion" and not target_intervals:
        raise ValueError(f"Missing junction target for Isovar fusion {candidate.candidate_id}")

    support = getattr(candidate, "rna_support", None)
    support_reads = _as_count(getattr(support, "reads", None), "reads")
    support_fragments = _as_count(getattr(support, "fragments", None), "fragments")
    support_extra = getattr(support, "extra", None) or {}
    origin = dict(getattr(candidate, "origin", None) or {})

    counts: dict[str, Optional[int]] = {
        "n_rna_alt_reads_supporting_protein_sequence": support_reads,
        "n_rna_alt_fragments_supporting_protein_sequence": support_fragments,
    }
    for src_key, dst_field in (
        ("overlapping_reads", "n_rna_overlapping_reads"),
        ("alt_reads", "n_rna_alt_reads"),
        ("ref_reads", "n_rna_ref_reads"),
        ("other_reads", "n_rna_other_reads"),
        ("overlapping_fragments", "n_rna_overlapping_fragments"),
        ("alt_fragments", "n_rna_alt_fragments"),
        ("ref_fragments", "n_rna_ref_fragments"),
        ("other_fragments", "n_rna_other_fragments"),
    ):
        val = _as_count(support_extra.get(src_key), src_key)
        if val is not None:
            counts[dst_field] = val

    provenance: dict[str, str] = {
        field_name: MEASURED
        for field_name, value in counts.items()
        if value is not None
    }

    gene_names = tuple(getattr(candidate, "gene_names", ()) or ())
    gene_ids = tuple(getattr(candidate, "gene_ids", ()) or ())
    transcript_ids = tuple(getattr(candidate, "transcript_ids", ()) or ())
    # Isovar sorts these collections independently. Position is not a join key.
    multiple_genes = len(set(gene_ids)) > 1 or len(set(gene_names)) > 1
    gene_id = gene_ids[0] if gene_ids and not multiple_genes else None
    gene = gene_names[0] if gene_names and not multiple_genes else None
    transcript_id = (
        transcript_ids[0]
        if transcript_ids and not multiple_genes and len(set(transcript_ids)) == 1
        else None
    )
    if isinstance(gene_expression, Mapping):
        gene_expression = gene_expression.get(gene_id) if gene_id else None
    if isinstance(transcript_expression, Mapping):
        transcript_expression = transcript_expression.get(transcript_id) if transcript_id else None
    species = getattr(candidate, "species", None) or default_species

    variant_label = _format_candidate_variant_label(origin)

    annotations: dict = {
        "sequence_source": ISOVAR_ASSEMBLY,
        "rna_evidence_method": RNA_ALIGNMENT,
        "isovar_candidate_id": str(candidate.candidate_id),
        "isovar_kind": kind,
        "isovar_completeness": str(candidate.completeness),
        "isovar_partial": bool(candidate.partial),
        "isovar_ambiguous": bool(candidate.ambiguous),
        "isovar_ends_with_stop_codon": bool(candidate.ends_with_stop_codon),
        "isovar_translation_table": int(candidate.translation_table),
        "nucleotide_sequence": str(candidate.nucleotide_sequence),
    }
    annotations.update(normal_rna_annotations(origin.get("normal_rna")))
    if candidate.starts_at_reference_start is not None:
        annotations["isovar_starts_at_reference_start"] = bool(
            candidate.starts_at_reference_start
        )
    if source_label:
        annotations["isovar_source"] = str(source_label)
    if reference_name:
        annotations["reference_name"] = str(reference_name)
    if species:
        annotations["species"] = str(species)
    if getattr(candidate, "orf_id", None):
        annotations["orf_id"] = str(candidate.orf_id)
    if gene_ids:
        annotations["gene_ids"] = list(gene_ids)
    if gene_names:
        annotations["gene_names"] = list(gene_names)
    if transcript_ids:
        annotations["supporting_reference_transcripts"] = list(transcript_ids)
    if support is not None:
        if getattr(support, "umis", None) is not None:
            annotations["rna_support_umis"] = int(support.umis)
        if getattr(support, "cells", None) is not None:
            annotations["rna_support_cells"] = int(support.cells)
        if getattr(support, "evidence_set_id", None):
            annotations["rna_support_evidence_set_id"] = str(support.evidence_set_id)
        if getattr(support, "scope", None):
            annotations["rna_support_scope"] = str(support.scope)
    annotations.update(
        _extract_library_normalization_annotations(support_extra, library_counts)
    )
    coding_support = getattr(candidate, "coding_support", None)
    if coding_support:
        annotations["coding_support"] = normalize_python_types(coding_support)
    if origin:
        annotations["isovar_origin"] = normalize_python_types(origin)
        annotations.update(rna_initiation_annotations(origin))
        if origin.get("isovar_rank") is not None:
            annotations["isovar_rank"] = int(origin["isovar_rank"])
        filters = origin.get("filters")
        if filters is not None and not isinstance(filters, Mapping):
            raise ValueError("Isovar filters must be a mapping or None")
        flags = {
            key: origin.get(key) for key in (
                "representative", "passes_all_filters", "protein_hypotheses_complete",
                "is_amino_acid_changing",
            )
        }
        if filters is not None and filters.get("passes_all_filters") is not None:
            passed = filters["passes_all_filters"]
            if flags["passes_all_filters"] is not None and flags["passes_all_filters"] is not passed:
                raise ValueError("Conflicting Isovar passes_all_filters flags")
            flags["passes_all_filters"] = passed
        for key, value in flags.items():
            if value is not None:
                if type(value) is not bool:
                    raise ValueError(f"Isovar {key} must be a boolean or None")
                annotations[f"isovar_{key}"] = value
        if origin.get("protein_sequence_limit") is not None:
            annotations["isovar_protein_sequence_limit"] = int(origin["protein_sequence_limit"])
        if origin.get("sv_mode"):
            for key in ("event_id", "path_id"):
                if origin.get(key) is not None:
                    annotations["sv_" + key] = origin[key]
        raw_variant = origin.get("variant")
        if isinstance(raw_variant, dict):
            for coord_key in ("contig", "start", "ref", "alt", "reference_name"):
                if raw_variant.get(coord_key) is not None:
                    annotations[f"variant_{coord_key}"] = normalize_python_types(
                        raw_variant[coord_key]
                    )

    # Isovar exports can carry a failed filter in either field. Project
    # both views once, so selection and downstream reporting agree.
    reasons: list[str] = list(getattr(candidate, "reasons", ()))
    if "isovar_filters_failed" in reasons:
        if annotations.get("isovar_passes_all_filters") is True:
            raise ValueError("Isovar passes_all_filters contradicts isovar_filters_failed")
        annotations["isovar_passes_all_filters"] = False
    elif annotations.get("isovar_passes_all_filters") is False:
        reasons.append("isovar_filters_failed")
    if reasons:
        annotations["isovar_reasons"] = reasons

    return ProteinFragment(
        fragment_id=_candidate_fragment_id(kind, candidate.candidate_id, amino_acids),
        source_type=ISOVAR_KIND_TO_SOURCE_TYPE[kind],
        sequence=amino_acids,
        reference_sequence=getattr(candidate, "reference_protein", None),
        germline_sequence=getattr(candidate, "counterfactual_protein", None),
        target_intervals=target_intervals,
        variant=variant_label,
        gene=gene,
        gene_id=gene_id,
        transcript_id=transcript_id,
        gene_expression=gene_expression,
        transcript_expression=transcript_expression,
        n_rna_overlapping_reads=counts.get("n_rna_overlapping_reads"),
        n_rna_alt_reads=counts.get("n_rna_alt_reads"),
        n_rna_ref_reads=counts.get("n_rna_ref_reads"),
        n_rna_other_reads=counts.get("n_rna_other_reads"),
        n_rna_alt_reads_supporting_protein_sequence=counts.get(
            "n_rna_alt_reads_supporting_protein_sequence"
        ),
        n_rna_overlapping_fragments=counts.get("n_rna_overlapping_fragments"),
        n_rna_alt_fragments=counts.get("n_rna_alt_fragments"),
        n_rna_ref_fragments=counts.get("n_rna_ref_fragments"),
        n_rna_other_fragments=counts.get("n_rna_other_fragments"),
        n_rna_alt_fragments_supporting_protein_sequence=counts.get(
            "n_rna_alt_fragments_supporting_protein_sequence"
        ),
        field_provenance=provenance,
        annotations=annotations,
        sample_name=require_sample_name(sample_name) if sample_name is not None else None,
    )


def fragments_from_isovar(
    source,
    *,
    kinds=None,
    allow_partial: bool = True,
    allow_ambiguous: bool = True,
    require_passing_filters: bool = False,
    only_representatives: bool = False,
    sample_name: Optional[str] = None,
    source_label: Optional[str] = None,
    gene_expression=None,
    transcript_expression=None,
) -> list[ProteinFragment]:
    """Convert any unified or per-family Isovar output into :class:`ProteinFragment`s.

    Accepts any input supported by Isovar >= 1.119.0's unified candidate
    contract:

    - An :class:`isovar.RNACandidateSet`
    - A path to a serialized ``RNACandidateSet`` JSON/JSON.gz file (or
      per-family Isovar JSON export accepted by :func:`isovar.load_rna_candidates`)
    - A raw JSON dictionary accepted by :func:`isovar.candidates_from_result`
    - A live ``isovar.IsovarResult`` or iterable of ``IsovarResult`` objects

    Covers all six target families (``variant``, ``ncorf``, ``sv``, ``fusion``,
    ``viral``, ``antigen_isoform``) through one codepath.

    Parameters
    ----------
    source : RNACandidateSet, str, Path, Mapping, IsovarResult, or iterable
        Isovar output or serialized file path.
    kinds : iterable of str, optional
        Optional subset of Isovar candidate kinds to retain (from
        ``{"variant", "ncorf", "sv", "fusion", "viral", "antigen_isoform"}``).
    allow_partial : bool, optional
        Keep partial/truncated RNA candidates (default ``True``; provenance is
        always carried in ``annotations["isovar_partial"]``).
    allow_ambiguous : bool, optional
        Keep ambiguous RNA candidates (default ``True``; provenance is always
        carried in ``annotations["isovar_ambiguous"]``).
    require_passing_filters : bool, default False
        When ``True``, drop candidates recorded as failing Isovar's filters
        (``origin["filters"]["passes_all_filters"] is False`` or
        ``"isovar_filters_failed" in candidate.reasons``).
    only_representatives : bool, default False
        When ``True``, drop non-representative protein hypotheses
        (``origin.get("representative") is False``), matching the direct
        representative view of :func:`fragments_from_variants`.
    sample_name : str, optional
        Expected Isovar ``sample_id``. Supply it for unlabelled live results.
        A conflicting recorded sample raises for every input representation.
    source_label : str, optional
        Expected Isovar ``source``. Supply it for live results without a
        recorded source. It must agree with any recorded source.
    gene_expression : dict, BulkGeneExpressionLookup, CohortProxyExpressionLookup, or GeneExpressionTable, optional
        Optional whole-gene expression to attach to emitted fragments.
    transcript_expression : dict, optional
        Optional ``{transcript_id: value}`` mapping attached to emitted fragments.

    Returns
    -------
    list of ProteinFragment
    """
    for name, value in (
        ("allow_partial", allow_partial), ("allow_ambiguous", allow_ambiguous),
        ("require_passing_filters", require_passing_filters),
        ("only_representatives", only_representatives),
    ):
        if type(value) is not bool:
            raise TypeError(f"{name} must be a bool; got {value!r}.")
    if sample_name is not None:
        require_sample_name(sample_name)

    isovar = require_dependency(
        "isovar",
        feature="loading unified Isovar RNA candidates",
        required_callables=("RNACandidateSet", "candidates_from_result", "load_rna_candidates"),
    )

    allowed_kinds: Optional[set[str]] = None
    if kinds is not None:
        allowed_kinds = {str(k) for k in kinds}
        unknown = allowed_kinds - set(ISOVAR_KIND_TO_SOURCE_TYPE)
        if unknown:
            raise ValueError(
                f"Unknown Isovar candidate kind(s) {sorted(unknown)}; expected subset of "
                f"{sorted(ISOVAR_KIND_TO_SOURCE_TYPE)}."
            )

    if isinstance(source, (str, Path)):
        candidate_set = isovar.load_rna_candidates(
            source,
            sample_id=sample_name,
            source_name=source_label,
        )
    else:
        candidate_set = isovar.candidates_from_result(
            source,
            sample_id=sample_name,
            source=source_label,
        )

    # Reciprocal orientations can have the same path ID. Each path can
    # have several junctions, shared by multiple translated candidates.
    by_path: dict[tuple, list] = {}
    for row in sv_junction_evidence(candidate_set):
        by_path.setdefault((row["event_id"], row["path_id"]), []).append(row)
    effective_sample = require_sample_name(candidate_set.sample_id)
    gene_values = gene_expression if isinstance(gene_expression, Mapping) else None
    raw_metadata = getattr(candidate_set, "metadata", None)
    set_library_counts = (
        raw_metadata.get("library_counts") if isinstance(raw_metadata, Mapping) else None
    )

    fragments: list[ProteinFragment] = []
    for candidate in candidate_set:
        if allowed_kinds is not None and candidate.kind not in allowed_kinds:
            continue
        if not allow_partial and candidate.partial:
            continue
        if not allow_ambiguous and candidate.ambiguous:
            continue
        fragment = fragment_from_rna_candidate(
            candidate,
            sample_name=effective_sample,
            source_label=candidate_set.source,
            reference_name=candidate_set.reference_name,
            default_species=candidate_set.species,
            gene_expression=gene_values,
            transcript_expression=transcript_expression,
            library_counts=set_library_counts,
        )
        flags = fragment.annotations
        if require_passing_filters and flags.get("isovar_passes_all_filters") is False:
            continue
        if only_representatives and flags.get("isovar_representative") is False:
            continue
        if by_path and candidate.kind == "sv":
            key = candidate.origin.get("event_id"), candidate.origin.get("path_id")
            if key in by_path:
                fragment.annotations["sv_junctions"] = normalize_python_types(by_path[key])
        fragments.append(fragment)

    if gene_expression is not None and gene_values is None:
        from .rna.proxy_expression import attach_expression_to_fragments

        fragments = attach_expression_to_fragments(fragments, gene_expression)

    return fragments


def reconstruct_isovar_fragments(
    *,
    sample_name: str,
    source: str = "isovar",
    alignment_file=None,
    reference_filename: Optional[str | os.PathLike[str]] = None,
    variants=None,
    sv_variants=None,
    nc_orf_catalog=None,
    germline_variants=None,
    variant_orf_inputs=(),
    fusion_inputs=(),
    viral_genome_fasta=None,
    viral_contigs=None,
    viral_reference_profile: Optional[str] = None,
    viral_reference_name: Optional[str] = None,
    isoform_targets=None,
    read_collector=None,
    protein_sequence_creator=None,
    run_isovar_kwargs=None,
    viral_kwargs=None,
    isoform_kwargs=None,
    library_counts=None,
    kinds=None,
    allow_partial: bool = True,
    allow_ambiguous: bool = True,
    gene_expression=None,
    transcript_expression=None,
) -> list[ProteinFragment]:
    """Run :func:`isovar.reconstruct_candidates` across any target families and return fragments.

    Single entry point for reconstructing RNA-backed ``ProteinFragment``s from
    BAM/CRAM alignments across canonical variants, ncORFs, structural variants,
    fusions, viruses, and CTA/antigen isoforms. When *reference_filename* is
    provided for a CRAM input, it is forwarded to ``run_isovar`` (including
    multiprocess workers) and used when opening path-based CRAM alignments for
    viral or antigen-isoform reconstruction.
    """
    isovar = require_dependency(
        "isovar",
        feature="reconstructing unified Isovar RNA candidates",
        required_callables=("reconstruct_candidates",),
    )
    if reference_filename is not None and alignment_file is None:
        raise TypeError("reference_filename requires alignment_file.")
    if library_counts is not None and alignment_file is None:
        raise TypeError("library_counts requires alignment_file.")
    validated_sample = require_sample_name(sample_name)

    effective_run_isovar_kwargs = dict(run_isovar_kwargs) if run_isovar_kwargs is not None else None
    if (
        library_counts is not None
        and effective_run_isovar_kwargs is not None
        and "library_counts" in effective_run_isovar_kwargs
        and effective_run_isovar_kwargs["library_counts"] is not None
        and effective_run_isovar_kwargs["library_counts"] != library_counts
    ):
        raise ValueError(
            "Conflicting library_counts values passed directly and via run_isovar_kwargs."
        )
    resolved_ref = os.fspath(reference_filename) if reference_filename is not None else None
    if resolved_ref is not None:
        if effective_run_isovar_kwargs is None:
            effective_run_isovar_kwargs = {"reference_filename": resolved_ref}
        else:
            existing_ref = effective_run_isovar_kwargs.get("reference_filename")
            if existing_ref is not None and os.fspath(existing_ref) != resolved_ref:
                raise ValueError(
                    f"Conflicting reference_filename values: {resolved_ref!r} vs "
                    f"run_isovar_kwargs['reference_filename']={existing_ref!r}."
                )
            effective_run_isovar_kwargs["reference_filename"] = resolved_ref

    opened_alignment = None
    effective_alignment = alignment_file
    if (
        isinstance(alignment_file, (str, bytes, os.PathLike))
        and (viral_genome_fasta is not None or isoform_targets is not None)
    ):
        from isovar.alignment_open import open_alignment_file, resolve_cram_reference

        effective_open_ref = resolve_cram_reference(
            alignment_file,
            reference_filename=resolved_ref,
            genome_fasta=viral_genome_fasta,
        )
        opened_alignment = open_alignment_file(
            alignment_file,
            reference_filename=effective_open_ref,
        )
        effective_alignment = opened_alignment

    try:
        candidate_set = isovar.reconstruct_candidates(
            sample_id=validated_sample,
            source=source,
            alignment_file=effective_alignment,
            variants=variants,
            sv_variants=sv_variants,
            nc_orf_catalog=nc_orf_catalog,
            germline_variants=germline_variants,
            variant_orf_inputs=variant_orf_inputs,
            fusion_inputs=fusion_inputs,
            viral_genome_fasta=viral_genome_fasta,
            viral_contigs=viral_contigs,
            viral_reference_profile=viral_reference_profile,
            viral_reference_name=viral_reference_name,
            isoform_targets=isoform_targets,
            read_collector=read_collector,
            protein_sequence_creator=protein_sequence_creator,
            run_isovar_kwargs=effective_run_isovar_kwargs,
            viral_kwargs=viral_kwargs,
            isoform_kwargs=isoform_kwargs,
            library_counts=library_counts,
        )
    finally:
        if opened_alignment is not None:
            opened_alignment.close()
    return fragments_from_isovar(
        candidate_set,
        kinds=kinds,
        allow_partial=allow_partial,
        allow_ambiguous=allow_ambiguous,
        sample_name=validated_sample,
        gene_expression=gene_expression,
        transcript_expression=transcript_expression,
    )
