"""isovar → :class:`ProteinFragment`.

isovar assembles a mutant protein sequence from RNA reads rather than
translating one from the reference, and counts the reads that support it.
That makes it the only source topiary reads that can populate the read
counts natively — everything else derives or approximates them.

Isovar supplies the reconstruction defaults and CLI options. Its RNA
engine loads when a run needs it.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import replace as _replace_dataclass
import math
from numbers import Integral
import os
from pathlib import Path
from typing import Optional

from isovar import DEFAULT_SV_SOURCE_PROFILE
from varcode import DEFAULT_RAISE_ON_ERROR

from .defaults import (
    DEFAULT_CLASS1_EPITOPE_LENGTHS,
    DEFAULT_MIN_RNA_ALT_READS,
    DEFAULT_PROTEIN_SEQUENCE_LENGTH,
    DEFAULT_REFERENCE_FALLBACK,
    REFERENCE_FALLBACK_MODES,
)
from .protein_fragment import (
    ProteinFragment,
    format_variant_label,
    fragments_for_sample,
    make_fragment_id,
    require_sample_name,
    target_window,
    variant_coordinate_annotations,
)
from .evidence import (
    ISOVAR_ASSEMBLY,
    ISOVAR_ASSEMBLY_WITH_REFERENCE_FLANK,
    PREDICTED_EFFECT_RNA_ALT_CONFIRMED,
    RNA_ALIGNMENT,
)
from .dependencies import require_dependency
from .initiation import dna_initiation_assessments, initiation_summary, rna_initiation_assessment
from .isovar_rna_support import normal_rna_annotations
from .serialization import normalize_python_types
from .varcode_evidence import initiation_annotations, orf_initiation_annotations


def _check_isovar():
    """Load the Isovar API used to assemble variants from RNA reads.

    Refuses an installed release older than Topiary's declared floor:
    older releases run, but can return wrong evidence (1.17.x miscounts
    reads at insertion boundaries), which is worse than failing.
    """
    return require_dependency(
        "isovar",
        feature="assembling protein fragments from RNA alignments",
        required_callables=("run_isovar", "ProteinSequenceCreator"),
    )


#: Valid policies for ``reference_fallback`` when Isovar RNA assembly fails.
def _validate_reference_fallback(reference_fallback: str) -> str:
    if not isinstance(reference_fallback, str) or reference_fallback not in REFERENCE_FALLBACK_MODES:
        raise ValueError(
            f"reference_fallback must be one of {REFERENCE_FALLBACK_MODES}; "
            f"got {reference_fallback!r}."
        )
    return reference_fallback


def _validate_all_isoforms(all_isoforms: bool) -> bool:
    if not isinstance(all_isoforms, bool):
        raise TypeError(f"all_isoforms must be a bool; got {all_isoforms!r}.")
    return all_isoforms


def _extend_rna_sequence_from_predicted_effect(
    isovar_result,
    amino_acids: str,
    start: Optional[int],
    end: Optional[int],
    min_flank_aa: int,
    *,
    predicted_effect=None,
):
    """Extend a truncated RNA-assembled SNV/indel window from ``predicted_effect``.

    Verifies exact residue agreement on the mutation core and on each flank
    being extended before splicing reference residues, so phased germline
    variants on an unextended flank stay intact while divergent/frameshift
    sequences are never silently spliced.
    """
    if isinstance(min_flank_aa, bool) or not isinstance(min_flank_aa, Integral) or min_flank_aa < 1:
        raise ValueError(f"min_flank_aa must be a positive integer; got {min_flank_aa!r}.")
    if start is None or end is None or not (0 <= start <= end <= len(amino_acids)):
        return None
    right_flank = len(amino_acids) - end
    if start >= min_flank_aa and right_flank >= min_flank_aa:
        return None

    if predicted_effect is None:
        predicted_effect = getattr(isovar_result, "predicted_effect", None)
    if predicted_effect is None:
        return None
    mut_prot = getattr(predicted_effect, "mutant_protein_sequence", None)
    if not isinstance(mut_prot, str) or not mut_prot:
        return None

    from ._predictor_frames import _effect_protein_interval

    interval = _effect_protein_interval(predicted_effect)
    if interval is None:
        return None
    mut_start, mut_end = interval
    first_stop = mut_prot.find("*")
    if first_stop < 0:
        first_stop = len(mut_prot)
    if mut_end > first_stop or (mut_end - mut_start) != (end - start):
        return None
    if mut_prot[mut_start:mut_end] != amino_acids[start:end]:
        return None

    left_prefix = ""
    if start < min_flank_aa:
        eff_left = mut_start - start
        if eff_left >= 0 and mut_prot[eff_left:mut_start] == amino_acids[:start]:
            ext_left = max(0, mut_start - int(min_flank_aa))
            left_prefix = mut_prot[ext_left:eff_left]

    right_suffix = ""
    if right_flank < min_flank_aa:
        eff_right = mut_end + right_flank
        if eff_right <= first_stop and mut_prot[mut_end:eff_right] == amino_acids[end:]:
            ext_right = min(first_stop, mut_end + int(min_flank_aa))
            right_suffix = mut_prot[eff_right:ext_right]

    if not left_prefix and not right_suffix:
        return None

    extended_seq = left_prefix + amino_acids + right_suffix
    offset = len(left_prefix)
    rna_interval = [offset, offset + len(amino_acids)]
    return extended_seq, start + offset, end + offset, rna_interval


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


def _attach_rna_alt_metadata(base: ProteinFragment, extracted: dict) -> ProteinFragment:
    """Attach Isovar measured allele-level RNA counts and fallback provenance to *base*."""
    allele_count_fields = (
        ("n_rna_alt_reads", "num_alt_reads"),
        ("n_rna_alt_fragments", "num_alt_fragments"),
        ("n_rna_ref_reads", "num_ref_reads"),
        ("n_rna_ref_fragments", "num_ref_fragments"),
        ("n_rna_other_reads", "num_other_reads"),
        ("n_rna_other_fragments", "num_other_fragments"),
        ("n_rna_overlapping_reads", "num_total_reads"),
        ("n_rna_overlapping_fragments", "num_total_fragments"),
    )
    counts = {field: extracted[key] for field, key in allele_count_fields}
    provenance = dict(base.field_provenance)
    for name, value in counts.items():
        if value is not None:
            provenance[name] = "measured"

    annotations = dict(base.annotations)
    annotations["sequence_source"] = PREDICTED_EFFECT_RNA_ALT_CONFIRMED
    annotations["rna_evidence_method"] = RNA_ALIGNMENT
    annotations["rna_assembly_failed"] = True
    annotations.update(extracted["normal_rna"])
    library_norm = extracted.get("library_normalization")
    if library_norm:
        annotations.update(library_norm)

    return ProteinFragment(
        fragment_id=base.fragment_id,
        source_type="variant:rna_alt_confirmed",
        sequence=base.sequence,
        reference_sequence=base.reference_sequence,
        germline_sequence=base.germline_sequence,
        target_intervals=base.target_intervals,
        variant=base.variant,
        effect=base.effect,
        effect_type=base.effect_type,
        gene=base.gene,
        gene_id=base.gene_id,
        transcript_id=base.transcript_id,
        transcript_name=base.transcript_name,
        gene_expression=base.gene_expression,
        transcript_expression=base.transcript_expression,
        field_provenance=provenance,
        annotations=annotations,
        **counts,
    )


def _resolve_expression_value(expression, identifier: Optional[str]):
    """Resolve scalar or Mapping expression for a single unambiguous identifier."""
    if expression is None:
        return None
    if isinstance(expression, Mapping):
        return expression.get(identifier) if identifier else None
    return expression


def _build_fallback_base_fragments(
    isovar_result,
    *,
    gene_expression,
    transcript_expression,
    padding_around_mutation: int,
    all_isoforms: bool = False,
    raise_on_error: Optional[bool] = DEFAULT_RAISE_ON_ERROR,
    germline=None,
    phase_resolver=None,
    annotate_noncanonical_coding: bool = False,
    cryptic_splice_policy=None,
) -> list[ProteinFragment]:
    """Translate Varcode fallback fragment(s) for an unassembled IsovarResult."""
    variant = getattr(isovar_result, "variant", None)
    retained_effects = getattr(isovar_result, "varcode_effects", None)
    if all_isoforms and (
        (retained_effects is not None and phase_resolver is None)
        or (variant is not None and callable(getattr(variant, "effects", None)))
    ):
        if retained_effects is not None and phase_resolver is None:
            effects = retained_effects
        else:
            effects = _resolve_effects(
                [variant],
                raise_on_error=raise_on_error,
                germline=germline,
                phase_resolver=phase_resolver,
                annotate_noncanonical_coding=annotate_noncanonical_coding,
                cryptic_splice_policy=cryptic_splice_policy,
            )
        gene_expr_dict = gene_expression if isinstance(gene_expression, Mapping) else None
        tx_expr_dict = transcript_expression if isinstance(transcript_expression, Mapping) else None
        built = fragments_from_effects(
            effects,
            padding_around_mutation,
            gene_expression=gene_expr_dict,
            transcript_expression=tx_expr_dict,
            all_isoforms=True,
        )
        scalar_gene = None if isinstance(gene_expression, Mapping) else gene_expression
        scalar_tx = None if isinstance(transcript_expression, Mapping) else transcript_expression
        if scalar_gene is not None or scalar_tx is not None:
            built = [
                _replace_dataclass(
                    frag,
                    gene_expression=(
                        frag.gene_expression if frag.gene_expression is not None else scalar_gene
                    ),
                    transcript_expression=(
                        frag.transcript_expression
                        if frag.transcript_expression is not None
                        else scalar_tx
                    ),
                )
                for frag in built
            ]
        return built

    predicted_effect = getattr(isovar_result, "predicted_effect", None)
    if predicted_effect is None:
        return []

    from ._predictor_frames import _effect_protein_interval, fragment_from_effect

    if (
        not getattr(predicted_effect, "mutant_protein_sequence", None)
        or _effect_protein_interval(predicted_effect) is None
    ):
        return []

    gene_expr_val = _resolve_expression_value(
        gene_expression, getattr(predicted_effect, "gene_id", None)
    )
    tx_expr_val = _resolve_expression_value(
        transcript_expression, getattr(predicted_effect, "transcript_id", None)
    )
    base = fragment_from_effect(
        predicted_effect,
        padding_around_mutation,
        gene_expression=gene_expr_val,
        transcript_expression=tx_expr_val,
    )
    return [base] if base is not None else []


def _rna_alt_fallback_fragments(
    isovar_result,
    extracted: dict,
    *,
    gene_expression,
    transcript_expression,
    min_rna_alt_reads: int,
    padding_around_mutation: int,
    all_isoforms: bool = False,
    raise_on_error: Optional[bool] = DEFAULT_RAISE_ON_ERROR,
    germline=None,
    phase_resolver=None,
    annotate_noncanonical_coding: bool = False,
    cryptic_splice_policy=None,
) -> list[ProteinFragment]:
    """Build ``predicted_effect`` fallback fragment(s) when RNA alt reads exist without assembly."""
    if (
        isinstance(min_rna_alt_reads, bool)
        or not isinstance(min_rna_alt_reads, Integral)
        or min_rna_alt_reads < 1
    ):
        raise ValueError(
            f"min_rna_alt_reads must be a positive integer; got {min_rna_alt_reads!r}."
        )
    alt_reads = extracted["num_alt_reads"]
    alt_frags = extracted["num_alt_fragments"]
    observed_alt = alt_reads if alt_reads is not None else alt_frags
    if observed_alt is None or observed_alt < min_rna_alt_reads:
        return []

    bases = _build_fallback_base_fragments(
        isovar_result,
        gene_expression=gene_expression,
        transcript_expression=transcript_expression,
        padding_around_mutation=padding_around_mutation,
        all_isoforms=all_isoforms,
        raise_on_error=raise_on_error,
        germline=germline,
        phase_resolver=phase_resolver,
        annotate_noncanonical_coding=annotate_noncanonical_coding,
        cryptic_splice_policy=cryptic_splice_policy,
    )
    return [_attach_rna_alt_metadata(base, extracted) for base in bases]


def _rna_alt_fallback_fragment(
    isovar_result,
    extracted: dict,
    *,
    gene_expression,
    transcript_expression,
    min_rna_alt_reads: int,
    padding_around_mutation: int,
) -> Optional[ProteinFragment]:
    """Build a single ``predicted_effect`` fragment when RNA alt reads exist without assembly."""
    frags = _rna_alt_fallback_fragments(
        isovar_result,
        extracted,
        gene_expression=gene_expression,
        transcript_expression=transcript_expression,
        min_rna_alt_reads=min_rna_alt_reads,
        padding_around_mutation=padding_around_mutation,
        all_isoforms=False,
    )
    return frags[0] if frags else None


def fragment_from_isovar_result(
    isovar_result,
    *,
    gene_expression=None,
    transcript_expression=None,
    min_flank_aa: Optional[int] = None,
    reference_fallback: str = DEFAULT_REFERENCE_FALLBACK,
    min_rna_alt_reads: int = DEFAULT_MIN_RNA_ALT_READS,
    fallback_padding_around_mutation: Optional[int] = None,
) -> Optional[ProteinFragment]:
    """Build a :class:`ProteinFragment` from one ``isovar.IsovarResult``.

    The RNA arm of the multi-source fragment story. The sequence is
    *assembled from reads* rather than translated from the reference, so
    it carries the patient's other variants and whatever phasing the
    reads support — which is what makes ``sequence_source`` worth
    recording alongside it.

    The read counts are **native**: isovar counted them, so they are
    marked ``measured`` rather than carrying a derivation. That is the
    distinction the whole evidence vocabulary exists for — every other
    source either estimates them or counts something adjacent.

    Parameters
    ----------
    isovar_result : isovar.IsovarResult
        A result with a ``top_protein_sequence``.
    gene_expression, transcript_expression : float, optional
        Abundance to carry onto the fragment. Left ``None`` when the
        caller has none, which is not the same as zero.
    min_flank_aa : int, optional
        When set (for example ``14``), if Isovar assembled a sequence whose
        left or right flank around the mutation is shorter than
        ``min_flank_aa``, extend each verified matching flank from
        ``isovar_result.predicted_effect`` and record
        ``sequence_source="isovar_assembly_with_reference_flank"`` plus
        ``rna_assembled_interval`` in annotations. ``None`` (default) never
        extends RNA-assembled sequences.
    reference_fallback : {"never", "rna_alt", "always"}, optional
        Policy when Isovar assembled no protein sequence:

        - ``"never"`` (default): return ``None``.
        - ``"rna_alt"``: fall back to ``isovar_result.predicted_effect`` only
          when Isovar measured at least ``min_rna_alt_reads`` alt RNA reads
          (or fragments), preserving those measured allele-level counts under
          ``source_type="variant:rna_alt_confirmed"`` and
          ``sequence_source="predicted_effect_rna_alt_confirmed"``.
        - ``"always"``: fall back to ``predicted_effect`` whenever assembly
          fails, preserving measured RNA-ALT provenance when alt reads exist
          or emitting plain ``varcode_translation`` when 0 alt reads exist.
    min_rna_alt_reads : int, optional
        Minimum measured RNA alt read (or fragment) count required to confirm
        RNA-ALT support under ``reference_fallback="rna_alt"`` or ``"always"``
        (default ``1``).
    fallback_padding_around_mutation : int, optional
        Flank padding used when falling back to ``predicted_effect``
        (defaults to ``max(min_flank_aa or 0, 14)``).

    Returns
    -------
    ProteinFragment or None
        ``None`` when isovar assembled no protein sequence for the
        variant (and ``reference_fallback`` did not apply) — an absence, not
        an error: a variant with no RNA support is a normal result.

    Examples
    --------
    >>> fragments = [                          # doctest: +SKIP
    ...     fragment_from_isovar_result(r) for r in isovar_results
    ... ]
    >>> fragments = [f for f in fragments if f is not None]  # doctest: +SKIP
    """
    _validate_reference_fallback(reference_fallback)
    return _fragment_from_extracted(
        isovar_result,
        _extract_isovar_result(isovar_result),
        gene_expression=gene_expression,
        transcript_expression=transcript_expression,
        min_flank_aa=min_flank_aa,
        reference_fallback=reference_fallback,
        min_rna_alt_reads=min_rna_alt_reads,
        fallback_padding_around_mutation=fallback_padding_around_mutation,
    )


def _fragment_from_extracted(
    isovar_result,
    extracted,
    *,
    gene_expression,
    transcript_expression,
    min_flank_aa: Optional[int] = None,
    reference_fallback: str = DEFAULT_REFERENCE_FALLBACK,
    min_rna_alt_reads: int = DEFAULT_MIN_RNA_ALT_READS,
    fallback_padding_around_mutation: Optional[int] = None,
    assessments=(),
    protein_index=0,
):
    """The fragment for one result, from its already extracted values."""
    amino_acids = extracted["protein_sequence"]
    if amino_acids is None:
        if reference_fallback == "never":
            return None
        pad = (
            int(fallback_padding_around_mutation)
            if fallback_padding_around_mutation is not None
            else max(int(min_flank_aa or 0), 14)
        )
        rna_alt_frag = _rna_alt_fallback_fragment(
            isovar_result,
            extracted,
            gene_expression=gene_expression,
            transcript_expression=transcript_expression,
            min_rna_alt_reads=min_rna_alt_reads,
            padding_around_mutation=pad,
        )
        if rna_alt_frag is not None or reference_fallback == "rna_alt":
            return rna_alt_frag
        # reference_fallback == "always" with 0 alt RNA reads -> plain varcode translation.
        bases = _build_fallback_base_fragments(
            isovar_result,
            gene_expression=gene_expression,
            transcript_expression=transcript_expression,
            padding_around_mutation=pad,
            all_isoforms=False,
        )
        if not bases:
            return None
        fragment = bases[0]
        fragment.annotations.update(extracted["normal_rna"])
        return fragment

    # isovar reports both units for every count, so carry both under
    # names that say which is which. Putting the fragment count in a
    # field named for reads was the same mistake as the CDS-overlap
    # column: a real count of one thing under a name for another.
    counts = {
        field: extracted[key] for field, key in _FRAGMENT_COUNT_SOURCES.items()
    }
    provenance = {
        name: "measured" for name, value in counts.items() if value is not None
    }
    start = extracted["protein_sequence_mutation_start_idx"]
    end = extracted["protein_sequence_mutation_end_idx"]
    transcript_ids = extracted["transcript_ids"]
    transcript_names = extracted["transcript_names"]
    variant = getattr(isovar_result, "variant", None)
    variant_label = format_variant_label(variant)
    germline_sequence = extracted["germline_sequence"]
    sequence_source = ISOVAR_ASSEMBLY
    rna_assembled_interval = None
    rna_assembled_sequence = None

    if min_flank_aa is not None and not extracted["is_sv_rna"]:
        extended = _extend_rna_sequence_from_predicted_effect(
            isovar_result,
            amino_acids,
            start,
            end,
            min_flank_aa,
            predicted_effect=extracted.get("_resolved_effect"),
        )
        if extended is not None:
            rna_assembled_sequence = amino_acids
            amino_acids, start, end, rna_assembled_interval = extended
            sequence_source = ISOVAR_ASSEMBLY_WITH_REFERENCE_FLANK
            if germline_sequence is not None and len(germline_sequence) != len(amino_acids):
                germline_sequence = None

    annotations: dict = {
        "sequence_source": sequence_source,
        "rna_evidence_method": RNA_ALIGNMENT,
        # Every transcript consistent with the assembled sequence,
        # not just the one named above. A release mismatch that
        # leaves these unresolvable downstream is visible rather
        # than an empty list.
        "supporting_reference_transcripts": transcript_ids,
    }
    if rna_assembled_interval is not None:
        annotations["rna_assembled_interval"] = rna_assembled_interval
        annotations["rna_assembled_sequence"] = rna_assembled_sequence
    annotations.update(variant_coordinate_annotations(variant))
    annotations.update(extracted["normal_rna"])
    annotations.update(extracted["rna_initiation"])
    if extracted["sv_translations"]:
        annotations.update(sv_translation_annotations(
            extracted["sv_summary"], extracted["sv_translations"],
            assessments=assessments,
        ))
    elif assessments:
        annotations.update(initiation_summary(
            r for r in assessments if r.get("protein_index") == protein_index
        ))
    for key in (
        "protein_completeness",
        "phased_germline_variants",
        "phased_co_somatic_variants",
        "unexplained_edit_count",
        "nc_orf_status",
        "nc_orf_candidate_count",
        "sv_event_id",
        "sv_type",
        "sv_source_kind",
        "sv_departure_relations",
        "sv_gene_names",
        "sv_limitations",
    ):
        if extracted[key] is not None:
            annotations[key] = normalize_python_types(extracted[key])
    library_norm = extracted.get("library_normalization")
    if library_norm:
        annotations.update(library_norm)

    source_type = (
        "variant:sv_rna_assembled"
        if extracted["is_sv_rna"]
        else "variant:rna_assembled"
    )

    unambiguous_tx_id = (
        transcript_ids[0] if len(set(transcript_ids)) == 1 else None
    )
    resolved_gene_expression = _resolve_expression_value(
        gene_expression, extracted["gene_id"]
    )
    resolved_transcript_expression = _resolve_expression_value(
        transcript_expression, unambiguous_tx_id
    )

    return ProteinFragment(
        fragment_id=make_fragment_id(variant_label or "isovar", amino_acids),
        source_type=source_type,
        sequence=amino_acids,
        germline_sequence=germline_sequence,
        target_intervals=None if start is None else [(start, end)],
        variant=variant_label,
        effect=extracted["effect"],
        effect_type=extracted["effect_type"],
        gene=extracted["gene"],
        gene_id=extracted["gene_id"],
        # Isovar's supporting transcripts are an unordered set; the
        # first after sorting is a reproducible choice, not a ranking.
        transcript_id=transcript_ids[0] if transcript_ids else None,
        transcript_name=transcript_names[0] if transcript_names else None,
        gene_expression=resolved_gene_expression,
        transcript_expression=resolved_transcript_expression,
        field_provenance=provenance,
        annotations=annotations,
        **counts,
    )


def fragments_from_isovar_result(
    isovar_result,
    *,
    gene_expression=None,
    transcript_expression=None,
    min_flank_aa: Optional[int] = None,
    reference_fallback: str = DEFAULT_REFERENCE_FALLBACK,
    min_rna_alt_reads: int = DEFAULT_MIN_RNA_ALT_READS,
    fallback_padding_around_mutation: Optional[int] = None,
    all_isoforms: bool = False,
) -> list[ProteinFragment]:
    """Build :class:`ProteinFragment` objects for one ``isovar.IsovarResult``.

    Emits one fragment per distinct expressed coding reading frame returned by
    Isovar (``isovar_result.distinct_reading_frame_protein_sequences`` when
    present, falling back to ``top_protein_sequence``). For single-frame loci
    this returns at most one fragment, matching :func:`fragment_from_isovar_result`;
    for dual-reading-frame loci such as ``CDKN2A`` (``p16INK4a`` / ``p14ARF``),
    both expressed reading frames are emitted with frame-consistent transcript
    and effect annotations. When ``all_isoforms=True`` (requires
    ``reference_fallback="rna_alt"`` or ``"always"``) and local RNA assembly
    fails, fallback translation emits one fragment per distinct coding isoform
    protein window instead of only ``predicted_effect``.
    """
    _validate_reference_fallback(reference_fallback)
    _validate_all_isoforms(all_isoforms)
    if all_isoforms and reference_fallback == "never":
        raise ValueError(
            "all_isoforms=True requires reference_fallback='rna_alt' or 'always' "
            "(RNA-assembled results already emit all distinct expressed reading frames)."
        )
    proteins = _distinct_isovar_proteins(isovar_result)
    if len(proteins) == 0 and all_isoforms:
        extracted = _extract_isovar_result(isovar_result)
        pad = (
            int(fallback_padding_around_mutation)
            if fallback_padding_around_mutation is not None
            else max(int(min_flank_aa or 0), 14)
        )
        rna_alt_frags = _rna_alt_fallback_fragments(
            isovar_result,
            extracted,
            gene_expression=gene_expression,
            transcript_expression=transcript_expression,
            min_rna_alt_reads=min_rna_alt_reads,
            padding_around_mutation=pad,
            all_isoforms=True,
        )
        if rna_alt_frags or reference_fallback == "rna_alt":
            return rna_alt_frags
        fallback = _build_fallback_base_fragments(
            isovar_result,
            gene_expression=gene_expression,
            transcript_expression=transcript_expression,
            padding_around_mutation=pad,
            all_isoforms=True,
        )
        for fragment in fallback:
            fragment.annotations.update(extracted["normal_rna"])
        return fallback
    if len(proteins) <= 1:
        fragment = fragment_from_isovar_result(
            isovar_result,
            gene_expression=gene_expression,
            transcript_expression=transcript_expression,
            min_flank_aa=min_flank_aa,
            reference_fallback=reference_fallback,
            min_rna_alt_reads=min_rna_alt_reads,
            fallback_padding_around_mutation=fallback_padding_around_mutation,
        )
        return [fragment] if fragment is not None else []

    return _fragments_for_reading_frames(
        isovar_result, proteins, gene_expression, transcript_expression, min_flank_aa,
    )


def _fragments_for_reading_frames(isovar_result, proteins, gene_expression, transcript_expression,
                                  min_flank_aa, assessments=()):
    fragments: list[ProteinFragment] = []
    seen: set[tuple[str, str]] = set()
    for index, protein in enumerate(proteins):
        extracted = _extract_isovar_result(isovar_result, protein=protein)
        fragment = _fragment_from_extracted(
            isovar_result,
            extracted,
            gene_expression=gene_expression,
            transcript_expression=transcript_expression,
            min_flank_aa=min_flank_aa,
            assessments=assessments, protein_index=index,
        )
        if fragment is None:
            continue
        key = (fragment.fragment_id, fragment.sequence)
        if key not in seen:
            seen.add(key)
            fragments.append(fragment)
    return fragments


def fragments_from_isovar_results(
    isovar_results,
    *,
    min_flank_aa: Optional[int] = None,
    reference_fallback: str = DEFAULT_REFERENCE_FALLBACK,
    min_rna_alt_reads: int = DEFAULT_MIN_RNA_ALT_READS,
    fallback_padding_around_mutation: Optional[int] = None,
    all_isoforms: bool = False,
):
    """Fragments for every result that assembled a protein sequence.

    Results with no RNA support are dropped rather than yielding
    ``None`` entries a caller has to filter — the absence is the answer,
    and a list comprehension over it should not need a guard.
    """
    _validate_reference_fallback(reference_fallback)
    _validate_all_isoforms(all_isoforms)
    if all_isoforms and reference_fallback == "never":
        raise ValueError(
            "all_isoforms=True requires reference_fallback='rna_alt' or 'always' "
            "(RNA-assembled results already emit all distinct expressed reading frames)."
        )
    fragments = []
    for result in isovar_results:
        fragments.extend(
            fragments_from_isovar_result(
                result,
                min_flank_aa=min_flank_aa,
                reference_fallback=reference_fallback,
                min_rna_alt_reads=min_rna_alt_reads,
                fallback_padding_around_mutation=fallback_padding_around_mutation,
                all_isoforms=all_isoforms,
            )
        )
    return fragments


def nc_orf_fragments_from_isovar_result(
    isovar_result,
    *,
    gene_expression=None,
    transcript_expression=None,
) -> list[ProteinFragment]:
    """Build :class:`ProteinFragment` objects from Isovar 1.106+ ncORF candidates.

    Reads ``isovar_result.nc_orf_protein_candidates`` (amino-acid-changing
    candidates produced by Isovar's bundled or supplied ``orfdata`` ncORF
    screening in ``run_isovar``) and returns one ``variant:ncorf_rna_assembled``
    fragment per candidate with a non-empty protein sequence.
    """
    candidates = getattr(isovar_result, "nc_orf_protein_candidates", None) or ()
    if not candidates:
        return []

    extracted = _extract_isovar_result(isovar_result)
    variant = getattr(isovar_result, "variant", None)
    variant_label = format_variant_label(variant)
    variant_coords = variant_coordinate_annotations(variant)
    nc_orf_result = getattr(isovar_result, "nc_orf_result", None)
    models_by_id: dict = {}
    if isinstance(nc_orf_result, dict):
        inner = nc_orf_result.get("result")
        if isinstance(inner, dict):
            for model in inner.get("models") or ():
                if isinstance(model, dict) and model.get("model_id") is not None:
                    models_by_id[model["model_id"]] = model

    allele_counts = {
        field: extracted[key]
        for field, key in _FRAGMENT_COUNT_SOURCES.items()
        if key not in ("protein_supporting_reads", "protein_supporting_fragments")
    }

    fragments: list[ProteinFragment] = []
    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        amino_acids = cand.get("protein_sequence") or None
        if not isinstance(amino_acids, str) or not amino_acids:
            continue
        interval = cand.get("mutation_interval")
        target_intervals = None
        if (
            isinstance(interval, (list, tuple))
            and len(interval) == 2
            and interval[0] is not None
            and interval[1] is not None
        ):
            target_intervals = [tuple(interval)]

        support = cand.get("coding_support") or cand.get("rna_support") or {}
        counts = dict(allele_counts)
        counts["n_rna_alt_reads_supporting_protein_sequence"] = _as_count(
            support.get("reads") if isinstance(support, dict) else None
        )
        counts["n_rna_alt_fragments_supporting_protein_sequence"] = _as_count(
            support.get("fragments") if isinstance(support, dict) else None
        )
        provenance = {
            name: "measured" for name, value in counts.items() if value is not None
        }

        orf_id = cand.get("orf_id")
        model = models_by_id.get(cand.get("model_id")) or {}
        phased_germline = _extract_variant_descriptions(cand.get("phased_germline_variants"))
        phased_co_somatic = _extract_variant_descriptions(cand.get("phased_co_somatic_variants"))
        unexplained_edits = _as_count(cand.get("unexplained_edit_count"))
        completeness = _extract_protein_completeness(cand)

        counterfactual = cand.get("reference_allele_counterfactual_protein")
        germline_sequence = (
            counterfactual
            if phased_germline
            and isinstance(counterfactual, str)
            and len(counterfactual) == len(amino_acids)
            else None
        )

        annotations: dict = {
            "sequence_source": ISOVAR_ASSEMBLY,
            "rna_evidence_method": RNA_ALIGNMENT,
        }
        annotations.update(variant_coords)
        annotations.update(extracted["normal_rna"])
        annotations.update(rna_initiation_annotations(cand))
        library_counts = getattr(isovar_result, "library_counts", None)
        if library_counts is not None:
            nc_rates = None
            if callable(getattr(library_counts, "normalize_counts", None)):
                nc_rates = library_counts.normalize_counts(
                    reads=counts.get("n_rna_alt_reads_supporting_protein_sequence"),
                    fragments=counts.get("n_rna_alt_fragments_supporting_protein_sequence"),
                )
            annotations.update(
                _extract_library_normalization_annotations(nc_rates, library_counts)
            )
        for ann_key, ann_val in (
            ("orf_id", orf_id),
            ("orf_candidate_id", cand.get("candidate_id")),
            ("orf_class", model.get("orf_class") or cand.get("orf_class")),
            ("orf_source_ids", list(model["source_ids"]) if model.get("source_ids") else None),
            ("evidence_state", cand.get("evidence_state")),
            ("sequence_extent", cand.get("sequence_extent")),
            ("frameshift", cand.get("frameshift")),
            ("protein_completeness", completeness),
            ("phased_germline_variants", phased_germline),
            ("phased_co_somatic_variants", phased_co_somatic),
            ("unexplained_edit_count", unexplained_edits),
        ):
            if ann_val is not None:
                annotations[ann_key] = normalize_python_types(ann_val)

        candidate_id = cand.get("candidate_id")
        if candidate_id:
            fragment_id = _candidate_fragment_id("ncorf", candidate_id, amino_acids)
        else:
            fragment_id = make_fragment_id(
                "isovar-ncorf", amino_acids, variant=variant_label,
                qualifiers=(orf_id, cand.get("model_id"), cand.get("transcript_id"), str(target_intervals)),
            )

        cand_gene_id = cand.get("gene_id") or extracted["gene_id"]
        cand_tx_id = cand.get("transcript_id")
        fragments.append(
            ProteinFragment(
                fragment_id=fragment_id,
                source_type="variant:ncorf_rna_assembled",
                sequence=amino_acids,
                germline_sequence=germline_sequence,
                target_intervals=target_intervals,
                variant=variant_label,
                gene=cand.get("gene_name"),
                gene_id=cand_gene_id,
                transcript_id=cand_tx_id,
                gene_expression=_resolve_expression_value(gene_expression, cand_gene_id),
                transcript_expression=_resolve_expression_value(
                    transcript_expression, cand_tx_id
                ),
                field_provenance=provenance,
                annotations=annotations,
                **counts,
            )
        )
    return fragments


def rna_initiation_annotations(record):
    """Expose an Isovar start prediction and its focal-reference comparison.

    Parameters
    ----------
    record : mapping
        Result of ``isovar.protein_initiation``, an RNA candidate's
        ``origin``, or an individual RNA ORF candidate.

    Returns
    -------
    dict
        Observed-context prediction and, when available, the prediction
        with only the focal variant reverted on the same RNA background.
        The latter fields start with ``reference_initiation_``. Preserve
        Isovar's signed difference, including zero. An unscored or
        conflicting context supplies no prediction. These are predicted
        reporter values and do not establish translation.
    """
    fields = initiation_annotations(record.get("initiation_efficiency"))
    reference = initiation_annotations(record.get("reference_initiation_efficiency"))
    fields.update({"reference_" + k: v for k, v in reference.items()})
    if "initiation_efficiency_delta" in record:
        fields["initiation_efficiency_delta"] = record["initiation_efficiency_delta"]
    return fields


def sv_junction_evidence(outcome):
    """Select individual RNA junctions from an Isovar outcome or variant row.

    Parameters
    ----------
    outcome : dict or isovar.RNACandidateSet
        A native Isovar RNA view, a portable candidate set or its mapping,
        the output of ``describe_isovar_result`` or one decoded ``VariantReport`` row.

    Returns
    -------
    list of dict
        One record per oriented event, path and junction in input order.
        Retains Isovar's direct counts, exact windows and splice overlap
        witnesses separately. Blank table cells are omitted. A measured
        zero and an unassessed window with a null count remain distinct.
        Returns an empty list when no junction was reported.
    """
    if not isinstance(outcome, Mapping):
        outcome = dict(sv_path_rows=outcome.sv_path_rows)
    elif outcome.get("schema") == "isovar.sv_rna_candidates.v5":
        from isovar import sv_path_rows

        outcome = dict(sv_path_rows=sv_path_rows(outcome, junctions_only=True))
    return [
        {k: v for k, v in row.items() if k != "row_type" and v != ""}
        for result in outcome.get("rna_outcomes", [outcome])
        for row in result.get("sv_path_rows", ())
        if row["row_type"] == "junction"
    ]


def sv_orf_evidence(summary):
    """Retain individual start predictions even when ORF contexts disagree.

    Parameters
    ----------
    summary : dict
        Isovar's ``sv_rna_result`` for one input event.

    Returns
    -------
    list of dict
        One entry per exported exploratory ORF. Occurrences retain their
        own path, interval and prediction. Only Isovar's consensus is shown
        on the candidate. An empty search returns an empty list.
    """
    return [
        dict(
            event_id=export["event_id"], candidate_id=candidate["candidate_id"],
            amino_acids=candidate["amino_acids"],
            initiation_observed=candidate["initiation_observed"],
            translation_observed=candidate["translation_observed"],
            uncertainty_flags=candidate["uncertainty_flags"],
            occurrences=[
                dict(path_id=occ["path_id"], query_interval=occ["query_interval"],
                     **initiation_annotations(occ["start_evidence"].get("initiation_efficiency")))
                for occ in candidate["occurrences"]
            ],
            **initiation_annotations(candidate.get("initiation_efficiency")),
        )
        for export in summary.get("exploratory_orfs") or ()
        for candidate in export["candidates"]
    ]


def rna_initiation_assessments(result, *, extra_scorers=()):
    """Assess available RNA paths without extending them with reference sequence.

    Parameters
    ----------
    result : isovar.IsovarResult
        A live assembly, including untranslated structural paths when available.
    extra_scorers : sequence of orfdata.models.SiteScorer, optional
        Reusable models for Isovar's path assessment.

    Returns
    -------
    list of dict
        One assessment per oriented structural path or contributing local
        translation. Protein indices follow Isovar's distinct expressed
        reading frames. No assembly gives an empty list.
    """
    from isovar.translation_helpers import starts_at_annotated_start_codon

    records = []
    summary = getattr(result, "sv_rna_result", None)
    if summary is not None:
        if summary.get("status") == "unassessed":
            return []
        for view in summary.get("views") or ():
            source = view.get("event_provenance") or {}
            for path in view.get("paths") or ():
                observed = dict(path, coding=path.get("coding") or path.get("translations"))
                records.append(dict(
                    rna_initiation_assessment(observed, extra_scorers=extra_scorers),
                    source="sv_rna", event_id=source.get("record_id"), view_id=source.get("view_id"),
                ))
        return records
    for index, protein in enumerate(_distinct_isovar_proteins(result)):
        for i, tr in enumerate(getattr(protein, "translations", ()) or ()):
            context = getattr(tr, "reference_context", None)
            orf = getattr(tr, "variant_orf", None)
            record: dict = dict(source="rna", protein_index=index, translation_index=i)
            if orf is None or not orf.cdna_sequence or context is None:
                record.update(status="unavailable", reason="missing_translation_context")
            else:
                record["transcript_ids"] = sorted(tx.id for tx in context.transcripts)
                path = dict(
                    path_id=f"protein_{index}_translation_{i}", sequence=orf.cdna_sequence,
                    coding=[dict(translation_table=context.translation_table,
                                 translation_start=orf.offset_to_first_complete_codon,
                                 complete_5prime=starts_at_annotated_start_codon(tr))],
                )
                record.update(rna_initiation_assessment(path, extra_scorers=extra_scorers))
            records.append(record)
    return records


def sv_translation_annotations(summary, translations, *, assessments=()):
    """Link supporting translations to their own RNA paths.

    Parameters
    ----------
    summary : dict
        Isovar's ``sv_rna_result`` for one input event.
    translations : iterable of isovar.SVTranslation
        Translations supporting one protein.
    assessments : iterable of dict, optional
        Initiation assessments for this result, keyed by event, view and path.

    Returns
    -------
    dict
        Junctions on linked paths and any exploratory ORF candidate IDs.
        The junctions describe the path, including untranslated regions.
        Report a scalar prediction only if every translation maps to the
        same estimate and context. Missing links give no annotations.
    """
    from isovar import sv_path_rows

    paths = set()
    predictions = []
    candidate_ids = []
    for tr in translations:
        key = (tr.event_id, tr.view_id)
        if tr.path_id:
            paths.add((*key, tr.path_id))
        if tr.source_kind != "sv_rna_exploratory_orf":
            predictions.append(None)
            continue
        matches = []
        for export in summary.get("exploratory_orfs") or ():
            source = export.get("event_provenance") or {}
            if (source.get("record_id"), source.get("view_id")) != key:
                continue
            for candidate in export["candidates"]:
                if (candidate["nucleotide_sequence"] == tr.cdna_sequence
                        and candidate["amino_acids"] == tr.amino_acids
                        and candidate["ends_with_stop_codon"] == tr.ends_with_stop_codon):
                    matches.append(candidate)
        if len(matches) != 1:
            predictions.append(None)
            continue
        candidate, = matches
        candidate_ids.append(candidate["candidate_id"])
        predictions.append(candidate.get("initiation_efficiency"))
        paths.update((*key, occ["path_id"]) for occ in candidate["occurrences"])
    annotations = {}
    if candidate_ids:
        annotations["sv_orf_candidate_ids"] = list(dict.fromkeys(candidate_ids))
    if predictions and all(p == predictions[0] for p in predictions):
        annotations.update(initiation_annotations(predictions[0]))
    junctions = []
    for view in summary.get("views") or ():
        source = view.get("event_provenance") or {}
        path_ids = {path for record, orientation, path in paths
                    if record == source.get("record_id") and orientation == source.get("view_id")}
        if path_ids:
            rows = sv_junction_evidence({"sv_path_rows": sv_path_rows(view, junctions_only=True)})
            junctions.extend(row for row in rows if row["path_id"] in path_ids)
    if junctions:
        annotations["sv_junctions"] = normalize_python_types(junctions)
    if assessments:
        linked = [r for r in assessments if (r["event_id"], r["view_id"], r["path_id"]) in paths]
        if len(linked) == len(paths):
            annotations.update(initiation_summary(linked))
    return annotations


def describe_isovar_result(isovar_result):
    """Describe reconstruction and filter outcomes, including empty results.

    Parameters
    ----------
    isovar_result : isovar.IsovarResult
        A completed result from ``run_isovar``. Acquisition failures and
        exceptions are not results and must be reported separately by callers.

    Returns
    -------
    dict
        JSON-compatible variant identity, native RNA counts, protein sequence,
        RNA-local mutation interval, DNA-effect mutation offsets, transcript
        IDs, named failed filters and ``status``. The explicit
        ``protein_sequence_mutation_*`` fields describe the assembled protein;
        ``predicted_effect_aa_mutation_*`` describes the separately predicted
        DNA effect and remains null when that effect has no single offset.
        ``mutation_start`` and ``mutation_end`` are compatibility aliases for
        the RNA-local interval.
        A stopped SV scan is ``unassessed`` with null counts, its reason in
        ``sv_rna_budget_exceeded`` and scan audit in ``sv_rna_budget``.
        ``sv_path_rows`` preserves Isovar's per-orientation status, retained
        paths, junction support and translations. Join records by event and
        path ID. The same reads can contribute to multiple orientations.
        With zero event reads a retained path can still be an
        ``event_linked_candidates``, ``splice_ambiguous_candidates`` or
        ``regional_candidates_only`` result.
        Other statuses distinguish ``passing``, ``filtered``, ``no_usable_reads``,
        ``no_alt_reads``, ``no_predicted_coding_change`` and
        ``no_protein_sequence``; a protein with unknown filter disposition has
        ``filter_status_unavailable``. Counts unavailable on an object remain null,
        not zero. ``passing`` means only that the supplied result has a protein
        and passes its recorded filters; it is not a clinical or presentation
        judgment, and does not imply the caller used default filters.

    Notes
    -----
    Fragment-producing APIs intentionally omit empty results. Use this function
    on every upstream result to retain the reason a variant yielded no accepted
    fragment. A reconstructed but filtered sequence remains visible for audit;
    it must not silently become an accepted prediction input. Native read and
    fragment counts remain separate and are not independent-molecule counts.
    """
    return _describe_result(isovar_result, _extract_isovar_result(isovar_result))


def _describe_result(result, extracted):
    """Format fields already extracted for fragment selection."""
    variant = getattr(result, "variant", None)
    counts = {key: extracted[key] for key in _ISOVAR_COUNT_KEYS}
    passing = extracted["passes_all_filters"]
    summary = getattr(result, "sv_rna_result", None)
    views = summary.get("views", ()) if isinstance(summary, dict) else ()
    if extracted["sv_rna_status"] == "unassessed":
        status = "unassessed"
    elif extracted["protein_sequence"]:
        status = ("filter_status_unavailable" if passing is None else
                  "passing" if passing else "filtered")
    elif counts["num_total_reads"] == 0:
        # Reads that establish a local RNA path may not qualify as
        # evidence for the DNA event. Retain the strongest view separately.
        observed = {view["status"] for view in views if view["paths"]}
        status = next((label for label in (
            "event_linked_candidates", "splice_ambiguous_candidates", "regional_candidates_only",
        ) if label in observed), "no_usable_reads")
    elif counts["num_alt_reads"] == 0:
        status = "no_alt_reads"
    elif getattr(result, "has_protein_changing_predicted_effect", None) is False:
        status = "no_predicted_coding_change"
    else:
        status = "no_protein_sequence"
    filters = extracted["filter_values"]
    rna_start = extracted["protein_sequence_mutation_start_idx"]
    rna_end = extracted["protein_sequence_mutation_end_idx"]
    dna_start = extracted["predicted_effect_aa_mutation_start_offset"]
    dna_end = extracted["predicted_effect_aa_mutation_end_offset"]
    described = dict(
        status=status,
        variant=str(variant) if variant is not None else None,
        reference_name=getattr(variant, "reference_name", None),
        contig=getattr(variant, "contig", None),
        start=getattr(variant, "start", None),
        ref=getattr(variant, "ref", None),
        alt=getattr(variant, "alt", None),
        **counts,
        **extracted["normal_rna"],
        passes_all_filters=passing,
        filter_values=filters,
        failed_filters=sorted(name for name, passed in filters.items() if not passed),
        predicted_effect_class=extracted["effect_type"],
        predicted_effect=extracted["effect"],
        protein_sequence=extracted["protein_sequence"],
        protein_sequence_mutation_start_idx=rna_start,
        protein_sequence_mutation_end_idx=rna_end,
        predicted_effect_aa_mutation_start_offset=dna_start,
        predicted_effect_aa_mutation_end_offset=dna_end,
        # Compatibility aliases: these have always described the interval in
        # top_protein_sequence, never the separately predicted DNA effect.
        mutation_start=rna_start,
        mutation_end=rna_end,
        transcript_ids=extracted["transcript_ids"],
        protein_supporting_reads=extracted["protein_supporting_reads"],
        protein_supporting_fragments=extracted["protein_supporting_fragments"],
        protein_completeness=extracted["protein_completeness"],
        germline_sequence=extracted["germline_sequence"],
        phased_germline_variants=extracted["phased_germline_variants"],
        phased_co_somatic_variants=extracted["phased_co_somatic_variants"],
        unexplained_edit_count=extracted["unexplained_edit_count"],
        nc_orf_status=extracted["nc_orf_status"],
        nc_orf_candidate_count=extracted["nc_orf_candidate_count"],
        **extracted["rna_initiation"],
    )
    if extracted["is_sv_rna"]:
        from isovar import sv_path_rows

        described.update(
            is_sv_rna=True,
            sv_rna_status=extracted["sv_rna_status"],
            sv_rna_budget_exceeded=extracted["sv_rna_budget_exceeded"],
            sv_rna_budget=extracted["sv_rna_budget"],
            sv_event_id=extracted["sv_event_id"],
            sv_type=extracted["sv_type"],
            sv_source_kind=extracted["sv_source_kind"],
            sv_departure_relations=extracted["sv_departure_relations"],
            sv_gene_names=extracted["sv_gene_names"],
            sv_limitations=extracted["sv_limitations"],
            sv_path_rows=[row for view in views for row in sv_path_rows(view)],
        )
        if isinstance(summary, dict) and summary.get("exploratory_orfs") is not None:
            described["sv_orfs"] = sv_orf_evidence(summary)
    if extracted.get("library_normalization"):
        described.update(extracted["library_normalization"])
    dna_effect = getattr(result, "dna_predicted_effect", None)
    if dna_effect is not None:
        described["predicted_effect_stage"] = getattr(
            result, "predicted_effect_stage", "rna_phase_refined"
        )
        described["dna_predicted_effect_class"] = type(dna_effect).__name__
        described["dna_predicted_effect"] = getattr(
            dna_effect, "short_description", str(dna_effect)
        )
    return normalize_python_types(described)


#: Isovar's native count attributes, in the order outcomes report them.
_ISOVAR_COUNT_KEYS = tuple(
    f"num_{category}_{unit}"
    for unit in ("reads", "fragments")
    for category in ("total", "ref", "alt", "other")
)

#: Fragment count field → the extracted value that fills it.
_FRAGMENT_COUNT_SOURCES = {
    "n_rna_overlapping_reads": "num_total_reads",
    "n_rna_alt_reads": "num_alt_reads",
    "n_rna_ref_reads": "num_ref_reads",
    "n_rna_other_reads": "num_other_reads",
    "n_rna_alt_reads_supporting_protein_sequence": "protein_supporting_reads",
    "n_rna_overlapping_fragments": "num_total_fragments",
    "n_rna_alt_fragments": "num_alt_fragments",
    "n_rna_ref_fragments": "num_ref_fragments",
    "n_rna_other_fragments": "num_other_fragments",
    "n_rna_alt_fragments_supporting_protein_sequence": "protein_supporting_fragments",
}


def _extract_protein_completeness(protein) -> Optional[str]:
    """Read RNA protein start/stop completeness from an Isovar protein or ncORF dict."""
    if protein is None:
        return None
    if isinstance(protein, dict):
        starts = protein.get("starts_at_reference_start")
        stops = protein.get("ends_with_stop_codon")
        if isinstance(starts, bool) and isinstance(stops, bool):
            if starts and stops:
                return "start_to_stop"
            if starts:
                return "start_only"
            if stops:
                return "stop_only"
            return "internal"
        return None
    explicit = getattr(protein, "protein_completeness", None)
    if explicit is not None:
        val = getattr(explicit, "value", explicit)
        text = str(val).strip()
        return text or None
    translations = getattr(protein, "translations", None)
    if not translations:
        return None
    from importlib import import_module

    translation_protein_completeness = import_module(
        "isovar.translation_helpers"
    ).translation_protein_completeness

    labels = {translation_protein_completeness(t) for t in translations}
    return next(iter(labels)) if len(labels) == 1 else "unknown"


def _extract_variant_descriptions(raw) -> Optional[list[str]]:
    """Return sorted short descriptions for an iterable of phased variants or dicts."""
    if raw is None:
        return None
    descriptions: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            contig = item.get("contig")
            start = item.get("start")
            ref = item.get("ref")
            alt = item.get("alt")
            if contig is not None and start is not None and ref is not None and alt is not None:
                descriptions.append(f"chr{contig} g.{start}{ref}>{alt}")
            else:
                descriptions.append(str(item.get("short_description", item)))
        else:
            descriptions.append(str(getattr(item, "short_description", item)))
    return sorted(descriptions)


def _extract_germline_sequence(
    result,
    sequence: Optional[str],
    effect,
    phased_germline: Optional[list[str]],
) -> Optional[str]:
    """Return a 1:1 aligned patient germline baseline window when present."""
    if not sequence:
        return None
    for attr in ("germline_sequence", "germline_protein_sequence"):
        explicit = getattr(result, attr, None)
        if isinstance(explicit, str) and len(explicit) == len(sequence):
            return explicit
    original = getattr(effect, "original_protein_sequence", None)
    canonical = getattr(getattr(effect, "transcript", None), "protein_sequence", None)
    has_germline_baseline = bool(phased_germline) or (
        isinstance(original, str)
        and isinstance(canonical, str)
        and original != canonical
    )
    if not has_germline_baseline:
        return None
    try:
        trimmed = getattr(result, "trimmed_reference_protein_sequence", None)
    except Exception:
        return None
    if isinstance(trimmed, str) and len(trimmed) == len(sequence):
        return trimmed
    return None


def _distinct_isovar_proteins(result) -> list:
    """Return one top-ranked ProteinSequence per distinct expressed reading frame."""
    distinct = getattr(result, "distinct_reading_frame_protein_sequences", None)
    if distinct is not None:
        return [p for p in distinct if p is not None]
    top = getattr(result, "top_protein_sequence", None)
    return [top] if top is not None else []


def _resolve_effect_for_protein(result, protein):
    """Return a reading-frame-matched Varcode effect for *protein* when available."""
    effect = getattr(result, "predicted_effect", None)
    if protein is None:
        return effect
    protein_txs = tuple(getattr(protein, "transcripts", ()) or ())
    if not protein_txs:
        return effect
    protein_tx_ids = {getattr(tx, "id", None) for tx in protein_txs} - {None}
    effect_tx_id = getattr(getattr(effect, "transcript", None), "id", None)
    if effect_tx_id is not None and effect_tx_id in protein_tx_ids:
        return effect
    sequence = getattr(protein, "amino_acids", None) or ""
    mut_prot = getattr(effect, "mutant_protein_sequence", None)
    if (
        effect is not None
        and isinstance(mut_prot, str)
        and sequence
        and sequence in mut_prot
    ):
        return effect
    variant = getattr(result, "variant", None)
    effect_on_transcript = getattr(variant, "effect_on_transcript", None)
    if not callable(effect_on_transcript):
        return effect
    tx_effects = []
    for tx in protein_txs:
        try:
            tx_effect = effect_on_transcript(tx)
        except Exception:
            continue
        if tx_effect is not None:
            tx_effects.append(tx_effect)
    if not tx_effects:
        return effect
    try:
        from varcode import EffectCollection

        resolved = EffectCollection(tx_effects).top_priority_effect()
        if resolved is not None:
            return resolved
    except Exception:
        pass
    return tx_effects[0]


def _extract_isovar_result(result, *, protein=None):
    """Everything topiary reads from one result, read one way.

    The single reader behind :func:`describe_isovar_result` and
    :func:`fragment_from_isovar_result`, so the outcome report and the
    fragment cannot disagree about a count, interval or transcript.
    Attributes are read by name, so duck-typed results work; a missing
    attribute is ``None`` (unknown), never zero.

    The RNA-derived mutation interval is clamped to the assembled sequence and
    dropped when either end is missing. DNA-effect offsets are kept separate
    and remain ``None`` when the effect has no single protein location; they
    are not replaced with the RNA interval. Supporting transcripts are sorted
    by ID (Isovar keeps them as a set, whose order varies between processes),
    with each name kept parallel to its ID (``None`` when unavailable). Filter
    disposition is Isovar's ``passes_all_filters`` when the result states it,
    otherwise Isovar's own rule over a recorded ``filter_values`` (every filter
    passed), and ``None`` (unknown) when neither is available or a recorded
    outcome is unknown. Only booleans (and NumPy booleans, and 0/1) are
    outcomes; NaN and ``None`` are unknown, and anything else, such as the
    string ``"False"``, raises rather than being read by its truthiness.
    """
    top_protein = getattr(result, "top_protein_sequence", None)
    is_alternate_protein = protein is not None and protein is not top_protein
    if protein is None:
        protein = top_protein
    effect = _resolve_effect_for_protein(result, protein)
    sequence = getattr(protein, "amino_acids", None) or None
    start = getattr(protein, "mutation_start_idx", None)
    end = getattr(protein, "mutation_end_idx", None)
    if sequence is None or start is None or end is None:
        start = end = None
    else:
        start = max(0, min(int(start), len(sequence)))
        end = max(start, min(int(end), len(sequence)))
    ids = list(getattr(protein, "transcript_ids", ()) or ())
    names = list(getattr(protein, "transcript_names", ()) or ())
    if len(names) != len(ids):
        names = [None] * len(ids)
    transcripts = sorted(zip(ids, names), key=lambda pair: str(pair[0]))
    recorded = getattr(result, "filter_values", None)
    filters = dict(recorded or {})
    passing = _disposition(getattr(result, "passes_all_filters", None), "passes_all_filters")
    if passing is None and recorded is not None:
        # Isovar's own rule: a result passes when every recorded filter did.
        outcomes = [_disposition(value, name) for name, value in filters.items()]
        passing = None if None in outcomes else all(outcomes)
    if is_alternate_protein:
        germline_raw = (
            [
                edit.variant
                for edit in (getattr(protein, "known_germline_transcript_edits", ()) or ())
                if getattr(edit, "variant", None) is not None
            ]
            if sequence is not None
            else None
        )
        co_somatic_raw = (
            [
                edit.variant
                for edit in (getattr(protein, "known_somatic_transcript_edits", ()) or ())
                if getattr(edit, "variant", None) is not None
                and edit.variant != getattr(result, "variant", None)
            ]
            if sequence is not None
            else None
        )
        unexplained_raw = (
            len(getattr(protein, "unexplained_transcript_edits", ()) or ())
            if sequence is not None
            else None
        )
    else:
        germline_raw = (
            getattr(result, "germline_variants_in_top_protein_sequence", None)
            if sequence is not None
            else None
        )
        co_somatic_raw = (
            getattr(result, "co_somatic_variants_in_top_protein_sequence", None)
            if sequence is not None
            else None
        )
        unexplained_raw = (
            getattr(result, "num_unexplained_edits_in_top_protein_sequence", None)
            if sequence is not None
            else None
        )
    phased_germline = _extract_variant_descriptions(germline_raw)
    phased_co_somatic = _extract_variant_descriptions(co_somatic_raw)
    unexplained_edits = _as_count(unexplained_raw)
    protein_completeness = _extract_protein_completeness(protein)
    germline_sequence = (
        None
        if is_alternate_protein
        else _extract_germline_sequence(result, sequence, effect, phased_germline)
    )
    nc_orf_result = getattr(result, "nc_orf_result", None)
    nc_orf_status = (
        str(nc_orf_result.get("status"))
        if isinstance(nc_orf_result, dict) and nc_orf_result.get("status") is not None
        else None
    )
    nc_orf_candidates = getattr(result, "nc_orf_protein_candidates", None)
    nc_orf_candidate_count = (
        len(nc_orf_candidates)
        if isinstance(nc_orf_result, dict) and nc_orf_candidates is not None
        else None
    )
    sv_rna_result = getattr(result, "sv_rna_result", None)
    translations = getattr(protein, "translations", None) or ()
    sv_translations = [
        tr for tr in translations if getattr(tr, "is_sv_translation", False)
    ]
    is_sv_rna = isinstance(sv_rna_result, dict) or bool(sv_translations)
    initiation = {}
    if translations and not is_sv_rna:
        from isovar import protein_initiation

        initiation = rna_initiation_annotations(protein_initiation(protein))
    sv_summary = sv_rna_result if isinstance(sv_rna_result, dict) else {}
    # A stopped scan carries empty placeholder ReadEvidence. Neither counts
    # nor library-normalized rates from it are observations.
    assessed = sv_summary.get("status") != "unassessed"
    sv_event_id = None
    sv_type = None
    sv_gene_names = None
    sv_limitations = None
    sv_source_kind = None
    sv_departure_relations = None
    if is_sv_rna:
        if isinstance(sv_rna_result, dict):
            raw_event_id = sv_rna_result.get("event_id")
            if raw_event_id is not None and str(raw_event_id).strip():
                sv_event_id = str(raw_event_id)
            raw_sv_type = sv_rna_result.get("sv_type")
            if raw_sv_type is not None and str(raw_sv_type).strip():
                sv_type = str(raw_sv_type)
            raw_genes = [
                str(g) for g in (sv_rna_result.get("gene_names") or ()) if g
            ]
            if raw_genes:
                sv_gene_names = raw_genes
            raw_limits = [
                str(item) for item in (sv_rna_result.get("limitations") or ()) if item
            ]
            if raw_limits:
                sv_limitations = raw_limits
        if sv_event_id is None:
            for tr in sv_translations:
                raw_tr_event = getattr(tr, "event_id", None)
                if raw_tr_event is not None and str(raw_tr_event).strip():
                    sv_event_id = str(raw_tr_event)
                    break
        if sv_type is None:
            raw_variant_sv_type = getattr(getattr(result, "variant", None), "sv_type", None)
            if raw_variant_sv_type is not None and str(raw_variant_sv_type).strip():
                sv_type = str(raw_variant_sv_type)
        for tr in sv_translations:
            raw_kind = getattr(tr, "source_kind", None)
            if raw_kind is not None and str(raw_kind).strip():
                sv_source_kind = str(raw_kind)
                break
        relations = sorted({
            str(rel)
            for tr in sv_translations
            for rel in (getattr(tr, "departure_relations", ()) or ())
            if rel
        })
        if relations:
            sv_departure_relations = relations

    gene = getattr(protein, "gene_name", None) or None
    if gene is None and sv_gene_names:
        gene = "::".join(sv_gene_names)
    gene_id = getattr(effect, "gene_id", None)
    if gene_id is None:
        gene_id = getattr(result, "gene_id", None)
    library_counts = getattr(result, "library_counts", None)
    rate_values = {
        "reads_per_million": getattr(result, "alt_reads_per_million", None),
        "fragments_per_million": getattr(result, "alt_fragments_per_million", None),
        "aligned_reads_per_million": getattr(result, "alt_aligned_reads_per_million", None),
        "aligned_fragments_per_million": getattr(result, "alt_aligned_fragments_per_million", None),
    }
    library_normalization = _extract_library_normalization_annotations(
        rate_values if assessed else None,
        library_counts,
    )
    return dict(
        {key: _as_count(getattr(result, key, None)) if assessed else None
         for key in _ISOVAR_COUNT_KEYS},
        sv_rna_status=sv_summary.get("status"),
        sv_rna_budget_exceeded=sv_summary.get("budget_exceeded"),
        sv_rna_budget=sv_summary.get("budget"),
        normal_rna=normal_rna_annotations(getattr(result, "normal_rna", None)),
        rna_initiation=initiation,
        protein_sequence=sequence,
        effect=getattr(effect, "short_description", None),
        effect_type=type(effect).__name__ if effect is not None else None,
        gene=gene,
        gene_id=gene_id,
        protein_sequence_mutation_start_idx=start,
        protein_sequence_mutation_end_idx=end,
        predicted_effect_aa_mutation_start_offset=(
            getattr(effect, "aa_mutation_start_offset", None)
        ),
        predicted_effect_aa_mutation_end_offset=(
            getattr(effect, "aa_mutation_end_offset", None)
        ),
        transcript_ids=[transcript_id for transcript_id, _ in transcripts],
        transcript_names=[name for _, name in transcripts],
        protein_supporting_reads=_as_count(getattr(protein, "num_supporting_reads", None)),
        protein_supporting_fragments=_as_count(getattr(protein, "num_supporting_fragments", None)),
        protein_completeness=protein_completeness,
        germline_sequence=germline_sequence,
        phased_germline_variants=phased_germline,
        phased_co_somatic_variants=phased_co_somatic,
        unexplained_edit_count=unexplained_edits,
        nc_orf_status=nc_orf_status,
        nc_orf_candidate_count=nc_orf_candidate_count,
        is_sv_rna=is_sv_rna,
        sv_summary=sv_summary,
        sv_translations=sv_translations,
        sv_event_id=sv_event_id,
        sv_type=sv_type,
        sv_source_kind=sv_source_kind,
        sv_departure_relations=sv_departure_relations,
        sv_gene_names=sv_gene_names,
        sv_limitations=sv_limitations,
        library_normalization=library_normalization,
        filter_values=filters,
        passes_all_filters=passing,
        _resolved_effect=effect,
    )


def fragments_from_effects(
    effects,
    padding_around_mutation: int,
    *,
    gene_expression=None,
    transcript_expression=None,
    all_isoforms: bool = False,
    variant_report=None,
):
    """Fragments translated from reference, one per variant effect group (or per distinct isoform window).

    The no-RNA arm of :func:`fragments_from_variants`, public because a
    caller with variants and no alignment file wants exactly this and
    should not have to reach into a private helper for it.

    Effects with no protein-changing candidate are filtered first —
    several varcode effect classes expose a ``mutant_protein_sequence``
    while leaving the amino-acid offsets ``None``, and
    :func:`~topiary.fragment_from_effect` raises on those by design.
    Without the filter one such effect anywhere in a batch discards
    every fragment already built.

    Parameters
    ----------
    effects : varcode.EffectCollection or iterable of effects
        Effects to translate. Grouped by variant; by default the top-priority
        annotation of each group is selected, or the top-*expression*
        annotation when *transcript_expression* is given. Its highest-priority
        usable concrete candidate becomes the fragment. Alternatives and their
        baseline, phase and RNA evidence remain in the fragment annotations.
        Extra ORFs supplied to Varcode are additive. Each protein-changing
        outcome is retained separately, including when two possible phases
        produce the same protein. ``all_isoforms`` applies to ordinary
        transcript selection only.
    padding_around_mutation : int
        Residues kept either side of the mutated span.
    gene_expression, transcript_expression : dict, optional
        ``{gene_id: value}`` / ``{transcript_id: value}``. When
        transcript expression is present it also drives transcript
        selection, matching what
        :meth:`TopiaryPredictor.predict_from_mutation_effects` does —
        the same variants must not pick a different transcript
        depending on which entry point was used.
    all_isoforms : bool, default False
        When ``True``, translate every protein-modifying transcript in each
        variant/haplotype group in priority (or transcript-expression) order
        and emit one fragment per distinct candidate protein window
        ``(sequence, target_intervals, reference_sequence, germline_sequence)``.
        Collapsed transcript IDs sharing an identical window are recorded in
        ``annotations["supporting_reference_transcripts"]`` in priority order.

    Returns
    -------
    list of ProteinFragment
    """
    _validate_all_isoforms(all_isoforms)

    from varcode import EffectCollection, classification_priority, iter_candidate_paths
    from varcode.effects import StructuralVariantEffect
    from varcode.effects.effect_ordering import multi_gene_effect_sort_key
    from varcode.effects.sequence_change import structural_sequence_changes

    from ._predictor_frames import _effect_protein_interval
    from .filters import filter_silent_and_noncoding_effects
    from .predictor import fragment_from_effect
    from .varcode_evidence import varcode_candidate_provenance

    if not isinstance(effects, EffectCollection):
        effects = EffectCollection(list(effects))

    def _joint_members(effect):
        members = getattr(effect, "variants", None)
        if isinstance(members, (tuple, list)) and len(members) > 1:
            return tuple(members)
        return ()

    # Fail closed on cis-phased clusters (varcode>=14.4): drop superseded
    # per-variant ghost effects on transcripts covered by a joint haplotype,
    # including silent, Unresolved, or Failure joint haplotypes.
    effects = effects.collapse_cis_haplotypes()
    # An ORF has its own coding frame and paired products. Its internal
    # transcript view cannot stand in for the annotated transcript.
    orfs = effects.orf_annotations
    if orfs:
        if variant_report is not None:
            variant_report.start_catalog(effects.groupby_variant(include_haplotype_members=True))
        effects = effects.filter(lambda effect: effect.orf_annotation is None)
    assessments = variant_report.record_effects(effects) if variant_report is not None else {}

    effects = filter_silent_and_noncoding_effects(effects)

    def _select_top_effect(group):
        if transcript_expression:
            return group.top_expression_effect(transcript_expression)
        return group.top_priority_effect()

    def _rank_group_effects(group):
        top = _select_top_effect(group)
        if transcript_expression:
            expr_map = group.effect_expression(transcript_expression)
            ordered = [
                effect
                for effect, _expr in sorted(
                    expr_map.items(),
                    key=lambda pair: (pair[1], multi_gene_effect_sort_key(pair[0])),
                    reverse=True,
                )
            ]
            seen_ids = {id(e) for e in ordered}
            ordered.extend(
                sorted(
                    (e for e in group if id(e) not in seen_ids),
                    key=multi_gene_effect_sort_key,
                    reverse=True,
                )
            )
        else:
            ordered = sorted(group, key=multi_gene_effect_sort_key, reverse=True)
        if top is not None:
            # Guarantee exact parity with single-isoform selection for index 0
            # (handles per-gene or ExonicSpliceSite tie-breakers identically).
            ordered = [top, *(e for e in ordered if e is not top)]
        return ordered

    def _disambiguate_fragment_id(fragment: ProteinFragment, used_ids: set[str]) -> str:
        tx_suffix = fragment.transcript_id or "isoform"
        candidate_id = f"{fragment.fragment_id}:{tx_suffix}"
        if candidate_id not in used_ids:
            return candidate_id
        idx = 2
        while f"{candidate_id}:{idx}" in used_ids:
            idx += 1
        return f"{candidate_id}:{idx}"

    def _build_fragment_from_annotated(annotated_effect):
        if annotated_effect is None:
            return None
        paths = list(iter_candidate_paths(annotated_effect))
        # A selected Intronic/Silent comparison can retain a protein-changing
        # alternative. Rank the concrete comparison, not its siblings' severity.
        for index, (effect, _) in sorted(
                enumerate(paths), key=lambda item: -classification_priority(item[1][0])
                if item[1][0] is not None else float("inf")):
            if effect is None:
                continue
            changed = (structural_sequence_changes(effect)[1]
                       if isinstance(effect, StructuralVariantEffect)
                       else getattr(effect, "modifies_protein_sequence", None))
            if changed is not True:
                continue
            if (effect.mutant_protein_sequence is None
                    or _effect_protein_interval(effect) is None):
                continue
            fragment = fragment_from_effect(
                effect,
                padding_around_mutation,
                gene_expression=(gene_expression.get(effect.gene_id)
                                 if gene_expression else None),
                transcript_expression=(transcript_expression.get(effect.transcript_id)
                                       if transcript_expression else None),
            )
            if fragment is None:
                continue
            if assessments:
                fragment.annotations.update(initiation_summary(
                    r for r in assessments[id(annotated_effect)] if r["candidate_index"] == index
                ))
            if any(path for _candidate, path in paths):
                fragment.annotations["varcode_candidate_selection"] = dict(
                    rule="highest consequence priority among usable comparisons in the selected transcript",
                    selected_alternative_index=index,
                    alternatives=[dict(
                        effect_type=type(candidate).__name__ if candidate is not None else None,
                        description=candidate.short_description if candidate is not None else None,
                        path=[varcode_candidate_provenance(c) for c in path],
                    ) for candidate, path in paths],
                )
            return fragment
        return None

    used_fragment_ids: set[str] = set()

    def _fragments_for_group(group):
        if not all_isoforms:
            top = _select_top_effect(group)
            frag = _build_fragment_from_annotated(top)
            if frag is None:
                return [], ()
            used_fragment_ids.add(frag.fragment_id)
            return [frag], _joint_members(top)

        by_window: dict[tuple, tuple[ProteinFragment, list[str]]] = {}
        joint_members_covered: set = set()
        for annotated_effect in _rank_group_effects(group):
            frag = _build_fragment_from_annotated(annotated_effect)
            if frag is None:
                continue
            joint_members_covered.update(_joint_members(annotated_effect))
            wkey = (
                frag.sequence,
                tuple(tuple(iv) for iv in (frag.target_intervals or ())),
                frag.reference_sequence,
                frag.germline_sequence,
            )
            tx_id = frag.transcript_id
            existing = by_window.get(wkey)
            if existing is not None:
                _rep, supporting = existing
                if assessments:
                    _rep.annotations.update(initiation_summary([
                        *_rep.annotations["initiation_assessments"], *frag.annotations["initiation_assessments"],
                    ]))
                if tx_id and tx_id not in supporting:
                    supporting.append(tx_id)
            else:
                if frag.fragment_id in used_fragment_ids:
                    frag = _replace_dataclass(
                        frag,
                        fragment_id=_disambiguate_fragment_id(frag, used_fragment_ids),
                    )
                used_fragment_ids.add(frag.fragment_id)
                supporting = [tx_id] if tx_id else []
                by_window[wkey] = (frag, supporting)

        emitted: list[ProteinFragment] = []
        for rep, supporting in by_window.values():
            if supporting:
                rep.annotations["supporting_reference_transcripts"] = supporting
            emitted.append(rep)
        return emitted, tuple(joint_members_covered)

    joint_effects = [e for e in effects if _joint_members(e)]
    single_effects = [e for e in effects if not _joint_members(e)]

    fragments = []
    covered_variants = set()
    if joint_effects:
        joint_groups = effects.clone_with_new_elements(joint_effects).groupby(
            key_fn=lambda effect: (
                "haplotype",
                tuple(sorted(
                    (
                        str(getattr(v, "contig", "")),
                        int(getattr(v, "start", -1) or -1),
                        str(getattr(v, "ref", "")),
                        str(getattr(v, "alt", "")),
                    )
                    for v in _joint_members(effect)
                )),
            )
        )
        for group in joint_groups.values():
            group_frags, members = _fragments_for_group(group)
            if variant_report is not None:
                variant_report.record_group(group, group_frags)
            fragments.extend(group_frags)
            if not all_isoforms and group_frags:
                covered_variants.update(members)

    if single_effects:
        # collapse_cis_haplotypes() already removed superseded per-variant
        # effects on transcripts covered by a joint haplotype; in all_isoforms
        # mode keep surviving single-variant effects on uncovered transcripts.
        remaining = (
            single_effects
            if all_isoforms
            else [
                e for e in single_effects
                if e.variant is None or e.variant not in covered_variants
            ]
        )
        if remaining:
            groups = effects.clone_with_new_elements(remaining).groupby(
                key_fn=lambda effect: (
                    ("variant", effect.variant) if effect.variant is not None
                    else ("variantless_effect", id(effect))
                )
            )
            for group in groups.values():
                group_frags, _members = _fragments_for_group(group)
                if variant_report is not None:
                    variant_report.record_group(group, group_frags)
                fragments.extend(group_frags)
    if orfs:
        fragments.extend(fragments_from_orf_annotations(
            orfs, padding_around_mutation, gene_expression=gene_expression,
            transcript_expression=transcript_expression, variant_report=variant_report,
        ))
    return fragments


def fragments_from_ncorf_variants(
    variants,
    catalog,
    *,
    padding_around_mutation: Optional[int] = None,
    epitope_lengths=DEFAULT_CLASS1_EPITOPE_LENGTHS,
    gene_expression=None,
    transcript_expression=None,
    sample_name: Optional[str] = None,
    transcripts=None,
    variant_report=None,
    germline=None,
    phase_resolver=None,
    **varcode_orf_kwargs,
) -> list[ProteinFragment]:
    """Build DNA-only :class:`~topiary.ProteinFragment` records for ncORF/uORF variants.

    Translates somatic variants across reference noncanonical ORFs (uORFs,
    lncRNA ORFs, dORFs, etc.) using :func:`varcode.predict_orf_effects` without
    requiring a tumor RNA BAM or Isovar run. Emits ``variant:ncorf_reference``
    fragments tagged ``annotations["sequence_source"] = "reference_translation"``
    and leaves variant-level RNA read/fragment counts ``None``.

    Parameters
    ----------
    variants : varcode.VariantCollection, iterable of Variant, or str
        Somatic variants to evaluate against *catalog*.
    catalog : orfdata.ORFCatalog, str, or Path
        Loaded ``orfdata.ORFCatalog`` or path loadable via
        :func:`varcode.load_orf_catalog`.
    padding_around_mutation : int, optional
        Residues kept either side of the mutated span in the translated ncORF.
        Validated against *epitope_lengths* when provided.
    epitope_lengths : sequence of int, optional
        MHC ligand lengths used for padding (default ``DEFAULT_CLASS1_EPITOPE_LENGTHS``, 8–12).
    gene_expression : dict, BulkGeneExpressionLookup, CohortProxyExpressionLookup, or GeneExpressionTable, optional
        Optional whole-gene expression to attach to emitted fragments.
    transcript_expression : dict, optional
        Optional ``{transcript_id: value}`` mapping attached to emitted fragments.
    sample_name : str, optional
        Optional sample label applied to each returned fragment.
    transcripts : iterable, optional
        Optional explicit transcript collection forwarded to
        :func:`varcode.predict_orf_effects`.
    variant_report : topiary.VariantReport, optional
        Keep all catalog outcomes, including unchanged and unresolved ones.
    germline : varcode.GermlineContext, optional
        Use Varcode's catalog annotator to apply inherited calls to each
        transcript. This requires genome-backed transcript lookup and
        cannot be combined with low-level ORF annotation overrides.
    phase_resolver : optional
        Evidence for phase between tumor and inherited calls.
    **varcode_orf_kwargs
        Additional keyword arguments forwarded to :func:`varcode.predict_orf_effects`.

    Returns
    -------
    list of ProteinFragment
        One ``variant:ncorf_reference`` fragment per protein-modifying ncORF outcome.
    """
    from pathlib import Path

    from varcode import load_orf_catalog, predict_orf_effects
    from varcode.extra_orfs import ExtraORFInput

    from .sequence_helpers import check_padding_around_mutation

    if sample_name is not None:
        sample_name = require_sample_name(sample_name)

    if padding_around_mutation is None:
        padding = max(
            max(epitope_lengths) - 1,
            (DEFAULT_PROTEIN_SEQUENCE_LENGTH - 1) // 2,
        )
    else:
        padding = check_padding_around_mutation(
            padding_around_mutation, epitope_lengths
        )

    if isinstance(catalog, (str, Path)):
        resolved_catalog = load_orf_catalog(catalog)
    elif catalog is None:
        raise ValueError("catalog must be an orfdata.ORFCatalog or catalog path.")
    else:
        resolved_catalog = catalog

    if variant_report is not None:
        variants = variant_report.start_catalog(variants, sample_name=sample_name)
    if isinstance(variants, (str, Path)):
        from varcode import load_vcf
        variants = load_vcf(str(variants))
    patient_catalog = None
    if germline is not None:
        if transcripts is not None or varcode_orf_kwargs:
            raise ValueError("germline uses the genome's transcripts and the context's phase settings. "
                             "Omit transcripts and low-level Varcode ORF options.")
        patient_catalog = ExtraORFInput(resolved_catalog)

    def annotations():
        for variant in variants:
            if patient_catalog is None:
                yield from predict_orf_effects(
                    variant, catalog=resolved_catalog, transcripts=transcripts,
                    phase_resolver=phase_resolver, **varcode_orf_kwargs,
                )
            else:
                for effect in patient_catalog.effects(
                    variant, germline=germline, phase_resolver=phase_resolver,
                ):
                    yield effect.orf_annotation

    fragments = fragments_from_orf_annotations(
        annotations(), padding, gene_expression=gene_expression,
        transcript_expression=transcript_expression, variant_report=variant_report,
    )
    return _labelled(fragments, sample_name)


def fragments_from_orf_annotations(
    annotations,
    padding_around_mutation: int,
    *,
    gene_expression=None,
    transcript_expression=None,
    variant_report=None,
) -> list[ProteinFragment]:
    """Translate Varcode ORF annotations without selecting a parent transcript.

    Parameters
    ----------
    annotations : iterable of varcode.ORFAnnotation
        Results from Varcode's catalog annotator or the extra ORFs in a
        cis-collapsed effect collection. Each annotation carries its own calls.
    padding_around_mutation : int
        Number of residues retained on each side of the altered span.
    gene_expression, transcript_expression : optional
        Gene expression lookup or dictionary and transcript expression
        dictionary. Expression annotates each ORF without ranking it.
    variant_report : VariantReport, optional
        Record every outcome, including silent and unresolved comparisons.

    Returns
    -------
    list of ProteinFragment
        One fragment per protein-changing outcome, in input order. The
        outcome index identifies the paired products in the original
        annotation. An empty input or no altered products gives an empty list.
    """
    from varcode.orf import orf_annotation_key
    from ._predictor_frames import (
        _effect_protein_interval, _MUTATION_START_KEY,
        _MUTATION_END_KEY, _SUBSEQ_OFFSET_KEY,
    )
    from .evidence import VARCODE_TRANSLATION

    padding = padding_around_mutation
    if variant_report is not None:
        annotations = variant_report.start_orf_annotations(annotations)

    fragments: list[ProteinFragment] = []
    for ann in annotations:
        before = len(fragments)
        if not ann.variants:
            raise ValueError("An ORF annotation requires its input variants.")
        labels = [format_variant_label(v) or str(v) for v in ann.variants]
        variant_label = ";".join(labels)
        variant_coords = (variant_coordinate_annotations(ann.variants[0]) if len(labels) == 1
                          else {"phased_variants": labels})
        records = []
        archive = None
        record = ann.record
        reference = ann.reference
        orf_id = ann.orf_id
        model = reference if reference is not None else record
        orf_biotype = reference.orf_type if reference is not None else record.biotype
        orf_source = model.source
        gene_id = model.gene_id
        gene_name = model.gene_name
        transcript_id = model.transcript_id
        assessments = []
        if variant_report is not None and variant_report.assess_initiation and ann.effect is not None:
            assessments = [
                dict(r, source="dna_orf", orf_id=orf_id, transcript_id=transcript_id)
                for r in dna_initiation_assessments(ann.effect, extra_scorers=variant_report.initiation_scorers)
            ]
            if len(assessments) != len(ann.outcomes):
                raise ValueError(f"Transcript comparisons do not match the outcomes of {orf_id}.")
        if variant_report is not None and not ann.outcomes:
            records.append(dict(
                orf_id=orf_id, orf_source=orf_source, transcript_id=transcript_id,
                unresolved_reason=ann.unresolved_reason or "no_orf_outcome",
            ))
        for index, outcome in enumerate(ann.outcomes):
            initiation = orf_initiation_annotations(outcome)
            effect = outcome.effect
            phase = ([[format_variant_label(v), state] for v, state in outcome.hypothesis.phase]
                     if outcome.hypothesis is not None else [])
            if assessments and assessments[index]["phase"] != phase:
                raise ValueError(f"Transcript comparison has a different phase from {orf_id} outcome {index}.")
            if variant_report is not None:
                records.append(dict(
                    orf_id=orf_id, orf_source=orf_source, transcript_id=transcript_id, outcome_index=index,
                    effect_type=type(effect).__name__ if effect is not None else None,
                    unresolved_reason=outcome.unresolved_reason, phase=phase, **initiation,
                ))
            if outcome.unresolved_reason:
                continue
            if effect is None or getattr(effect, "modifies_protein_sequence", None) is not True:
                continue
            mutant_prod = outcome.mutant
            baseline_prod = outcome.baseline
            mut_seq = (
                getattr(mutant_prod, "protein_sequence", None)
                or getattr(effect, "mutant_protein_sequence", None)
            )
            if not isinstance(mut_seq, str) or not mut_seq:
                continue

            interval = _effect_protein_interval(effect)
            if interval is None:
                start_idx, end_idx = 0, len(mut_seq)
            else:
                start_idx = max(0, min(int(interval[0]), len(mut_seq)))
                end_idx = max(start_idx, min(int(interval[1]), len(mut_seq)))

            spans = getattr(effect, "altered_protein_intervals", None) or [(start_idx, end_idx)]
            win_start, win_end, target_intervals = target_window(len(mut_seq), spans, padding)
            window_seq = mut_seq[win_start:win_end]
            if not window_seq:
                continue

            base_seq = getattr(baseline_prod, "protein_sequence", None)
            reference_window = None
            if (
                isinstance(base_seq, str)
                and len(base_seq) == len(mut_seq)
            ):
                reference_window = base_seq[win_start:win_end]

            if archive is None:
                # The public export preserves both products, phase and model
                # evidence without serializing an internal transcript view.
                archive = ann.to_dict()
            frag_annotations: dict = {
                _SUBSEQ_OFFSET_KEY: win_start,
                _MUTATION_START_KEY: start_idx,
                _MUTATION_END_KEY: end_idx,
                "varcode_orf_annotation": archive,
                "sequence_source": VARCODE_TRANSLATION,
                "orf_id": str(orf_id),
                "orf_outcome_index": index,
                "orf_phase": phase,
                **initiation,
            }
            frag_annotations.update(variant_coords)
            if assessments:
                frag_annotations.update(initiation_summary([assessments[index]]))
            for key, val in (
                ("orf_biotype", orf_biotype),
                ("orf_source", orf_source),
                ("orf_start_codon", getattr(model, "start_codon", None)),
                ("orf_termination", getattr(mutant_prod, "termination", None)),
                ("orf_start_codon_present", getattr(mutant_prod, "start_codon_present", None)),
            ):
                if val is not None:
                    frag_annotations[key] = normalize_python_types(val)

            tx_expr = (
                transcript_expression.get(transcript_id)
                if isinstance(transcript_expression, Mapping) and transcript_id
                else None
            )
            gene_expr_scalar = (
                gene_expression.get(gene_id)
                if isinstance(gene_expression, Mapping) and gene_id
                else None
            )

            prefix_parts = [variant_label] if variant_label else []
            prefix_parts.append(str(orf_id))
            if len(ann.outcomes) > 1:
                # Different baselines can encode the same altered protein.
                prefix_parts.append(f"outcome{index}")
            id_prefix = ":".join(prefix_parts)
            fragments.append(
                ProteinFragment(
                    fragment_id=make_fragment_id(
                        id_prefix, window_seq,
                        qualifiers=(orf_annotation_key(reference),) if reference is not None else (),
                    ),
                    source_type="variant:ncorf_reference",
                    sequence=window_seq,
                    reference_sequence=reference_window,
                    target_intervals=target_intervals,
                    variant=variant_label,
                    effect=getattr(effect, "short_description", None),
                    effect_type=type(effect).__name__,
                    gene=gene_name,
                    gene_id=gene_id,
                    transcript_id=transcript_id,
                    gene_expression=gene_expr_scalar,
                    transcript_expression=tx_expr,
                    annotations=frag_annotations,
                )
            )
        if variant_report is not None:
            variant_report.record_orf_annotation(ann, records, fragments[before:], assessments=assessments)

    if gene_expression is not None and not isinstance(gene_expression, Mapping):
        from .rna.proxy_expression import attach_expression_to_fragments

        fragments = attach_expression_to_fragments(fragments, gene_expression)

    return fragments


def write_isovar_results(
    results,
    directory: str | os.PathLike[str],
    *,
    sample_id: str,
    source: str,
    filter_thresholds=None,
    config=None,
    read_collector=None,
    library_ids=None,
    library_counts=None,
) -> Path:
    """Save native Isovar tables and replay inputs from one reconstruction.

    Parameters
    ----------
    results : iterable of IsovarResult
        The live results before Topiary selects reading frames or filters.
        Only proteins retained by the original run can be exported.
    directory : path
        New directory in an existing parent. Existing files are never replaced.
    sample_id : str
        Sample label used to scope evidence identities.
    source : str
        Alignment path or read-set identifier for this sample.
    filter_thresholds : mapping, optional
        Thresholds used for the live Isovar run.
    config : isovar.IsovarRunConfig, optional
        Effective Isovar run configuration recorded as ``retention_policy``
        and ``run_settings`` metadata inside ``candidates.json``.
    read_collector : isovar.ReadCollector, optional
        Read collector used for the live run, forwarded to hypothesis and
        candidate export.
    library_ids : sequence of str, optional
        Explicit library identifiers recorded in ``candidates.json``.
    library_counts : isovar.VariantLibraryCounts, optional
        Whole-library denominators added to ``results.tsv`` and applied to
        ``candidates.json``.

    Returns
    -------
    pathlib.Path
        Directory with results.tsv, hypotheses.json, hypotheses.tsv and
        candidates.json. The result table includes failed and empty outcomes.
        Use the candidate or hypothesis file with --input-isovar to inspect
        alternatives independently of the live fragment selection.

    Raises
    ------
    ValueError
        The destination exists or the results belong to another sample.
    """
    from tempfile import TemporaryDirectory

    import isovar

    directory = Path(directory).expanduser()
    if directory.exists():
        raise ValueError(f"Isovar output directory already exists: {directory}")
    rows = results if isinstance(results, list) else list(results)
    if any(getattr(row, "sample_id", None) not in (None, sample_id) for row in rows):
        raise ValueError("Isovar results and export must identify the same sample")
    effective_collector = (
        read_collector
        if read_collector is not None
        else (getattr(config, "read_collector", None) if config is not None else None)
    )
    with TemporaryDirectory(dir=directory.parent) as temporary:
        staged = Path(temporary) / "results"
        staged.mkdir()
        table = isovar.isovar_results_to_dataframe(rows)
        if library_counts is not None and callable(getattr(library_counts, "add_to_dataframe", None)):
            table = library_counts.add_to_dataframe(table)
        table.to_csv(staged / "results.tsv", sep="\t", index=False)
        hyp_kwargs: dict = dict(
            sample_id=sample_id,
            source=source,
            filter_thresholds=filter_thresholds,
        )
        if effective_collector is not None:
            hyp_kwargs["read_collector"] = effective_collector
        hypotheses = isovar.export_protein_hypotheses(rows, **hyp_kwargs)
        isovar.write_protein_hypotheses(hypotheses, staged / "hypotheses.json")
        candidates = isovar.build_live_candidate_set(
            rows,
            sample_id=sample_id,
            source=source,
            config=config,
            library_ids=library_ids,
            library_counts=library_counts,
            filter_thresholds=filter_thresholds,
            read_collector=effective_collector,
        )
        isovar.write_rna_candidates(candidates, staged / "candidates.json", write_tsv=False)
        # A nested evidence set can have its own scope. Validate the actual
        # saved data before exposing any part of the export to the caller.
        isovar.load_rna_candidates(staged / "candidates.json")
        staged.rename(directory)
    return directory


def _build_isovar_run_config(
    *,
    creator,
    filter_thresholds,
    sv_source_profile: str,
    sv_options,
    run_kwargs: Mapping,
):
    """Build ``isovar.IsovarRunConfig`` for live candidate export when native objects are used."""
    from isovar import (
        DEFAULT_NC_ORF_CATALOG,
        IsovarRunConfig,
        ProteinSequenceCreator,
        ReadCollector,
    )

    if not isinstance(creator, ProteinSequenceCreator):
        return None
    read_collector = run_kwargs.get("read_collector")
    if read_collector is not None and not isinstance(read_collector, ReadCollector):
        return None

    cfg_kwargs: dict = {
        "protein_sequence_creator": creator,
        "nc_orf_catalog": run_kwargs.get("nc_orf_catalog", DEFAULT_NC_ORF_CATALOG),
        "sv_source_profile": sv_source_profile,
    }
    if read_collector is not None:
        cfg_kwargs["read_collector"] = read_collector
    if filter_thresholds is not None:
        cfg_kwargs["filter_thresholds"] = dict(filter_thresholds)
    if run_kwargs.get("filter_flags") is not None:
        cfg_kwargs["filter_flags"] = tuple(run_kwargs["filter_flags"])
    if sv_options is not None:
        cfg_kwargs["sv_options"] = dict(sv_options)
    for key in (
        "min_shared_fragments_for_phasing",
        "phasing_error_rate",
        "max_p_value_for_phasing",
        "phasing_error_rates",
        "decompression_threads",
        "num_workers",
        "germline_window_bp",
        "germline_overlap",
        "dna_annotation_options",
    ):
        if key in run_kwargs and run_kwargs[key] is not None:
            cfg_kwargs[key] = run_kwargs[key]
    return IsovarRunConfig(**cfg_kwargs)


def fragments_from_variants(
    variants,
    alignment_file=None,
    *,
    reference_filename: Optional[str | os.PathLike[str]] = None,
    normal_bam: Optional[str | os.PathLike[str]] = None,
    normal_cram_reference: Optional[str | os.PathLike[str]] = None,
    protein_sequence_length: Optional[int] = None,
    protein_context_peptide_length: Optional[int] = None,
    protein_sequence_preference: Optional[str] = None,
    min_protein_sequence_support_fraction: Optional[float] = None,
    min_variant_sequence_coverage: Optional[int] = None,
    max_protein_sequences_per_variant: Optional[int] = None,
    protein_sequence_creator=None,
    raise_on_error: Optional[bool] = DEFAULT_RAISE_ON_ERROR,
    padding_around_mutation: Optional[int] = None,
    epitope_lengths=DEFAULT_CLASS1_EPITOPE_LENGTHS,
    reference_fallback: str = DEFAULT_REFERENCE_FALLBACK,
    min_rna_alt_reads: int = DEFAULT_MIN_RNA_ALT_READS,
    min_flank_aa: Optional[int] = None,
    all_isoforms: bool = False,
    require_passing_filters: bool = True,
    gene_expression=None,
    transcript_expression=None,
    transcript_id_whitelist=None,
    filter_thresholds=None,
    sample_name: Optional[str] = None,
    germline=None,
    phase_resolver=None,
    annotate_noncanonical_coding: bool = False,
    cryptic_splice_policy=None,
    nc_orf_catalog=None,
    include_nc_orf_candidates: bool = False,
    sv_variants=None,
    sv_source_profile: str = DEFAULT_SV_SOURCE_PROFILE,
    sv_genome=None,
    sv_options=None,
    library_counts=None,
    variant_report=None,
    output_isovar_dir: str | os.PathLike[str] | None = None,
    output_effects_json: str | os.PathLike[str] | None = None,
    **isovar_kwargs,
):
    """Fragments for *variants*, assembled from RNA when RNA is available.

    The entry point that makes the sources interchangeable: give it an
    ``alignment_file`` and the protein context is **assembled from
    reads**, carrying the patient's other variants and whatever phasing
    the reads support; leave it out and the same variants are
    **translated from the reference**. Either way the result is a list
    of :class:`~topiary.ProteinFragment` with the same core, so the rest
    of a pipeline does not change when the RNA does or does not exist.

    The desired peptide size and the RNA context length are distinct.
    By default Isovar targets ``2 * protein_context_peptide_length - 1``
    residues, enough for every overlapping peptide placement around a
    centered single-residue substitution. Wider edits and deletion junctions
    have different overlap geometry, and reads may support less context.
    No reference residues are appended to an RNA-supported fragment.

    Parameters
    ----------
    variants : varcode.VariantCollection, iterable of Variant, or str
        Variants to build fragments for. A path is passed to isovar,
        which loads it; on the reference arm it is loaded with varcode.
    alignment_file : pysam.AlignmentFile, str, or os.PathLike, optional
        RNA BAM/CRAM alignment (open handle or path). When given, isovar
        assembles the protein sequence from reads covering each variant and
        counts the reads supporting it. When ``None``, every fragment comes
        from reference translation and carries no read counts.
    reference_filename : str or os.PathLike, optional
        Optional reference genome FASTA path for decoding CRAM alignments when
        ``REF_PATH`` / ``@SQ UR:`` headers do not resolve locally. Forwarded
        to :func:`isovar.run_isovar` (including multiprocessing workers).
        Requires *alignment_file*.
    normal_bam : str or os.PathLike, optional
        Indexed matched-normal RNA BAM or CRAM, separate from the tumor
        *alignment_file*. Isovar reports control status and allele counts
        as annotations without changing tumor assembly or selection.
    normal_cram_reference : str or os.PathLike, optional
        Reference FASTA used only to decode *normal_bam*.
    protein_sequence_length : int, optional
        Explicit positive RNA context target, in amino acids. When omitted,
        Isovar derives the target from *protein_context_peptide_length*.
        A target is not a promise that enough RNA context exists.
    protein_context_peptide_length : int, optional
        Peptide size used to evaluate mutation-overlapping RNA context.
        Inherits Isovar's default independently of MHC ligand lengths.
        To request the former ligand-sized context, pass max(epitope_lengths).
    protein_sequence_preference : str, optional
        Isovar's ``balanced`` default favors useful context within the
        relative support budget. ``support`` prioritizes support and
        ``context`` prioritizes context without that relative budget.
        The absolute per-base floor applies to every preference.
    min_protein_sequence_support_fraction : float, optional
        Balanced selection's minimum fraction of the best mutant candidate's
        compatible read-name support (Isovar default 0.85). Not per-base
        depth, total-alt VAF, a confidence probability, or a count of names
        spanning the entire peptide.
    min_variant_sequence_coverage : int, optional
        Independent absolute floor of RNA read objects covering each retained
        base (Isovar default 2). It is never relaxed to meet a length target.
    max_protein_sequences_per_variant : int, optional
        Maximum RNA protein hypotheses retained per variant by Isovar
        (``0`` retains all hypotheses; default inherits Isovar's ``1``).
    raise_on_error : bool or None, optional
        Varcode collection policy for DNA annotation and reference fallback.
        None keeps missing contigs as failures and propagates other errors.
    protein_sequence_creator : isovar.ProteinSequenceCreator, optional
        Use this configured creator unchanged. Cannot be combined with any
        explicit creator option above, even one equal to its default. Unknown
        settings on custom creators are left unknown in provenance.
    padding_around_mutation : int, optional
        Residues kept either side of the mutation on the reference arm.
        Validated against *epitope_lengths* by
        :func:`~topiary.check_padding_around_mutation`, so a padding too
        small to contain any epitope is refused rather than producing
        fragments the sliding window cannot use. The default retains the
        historical padding rule using an explicit *protein_sequence_length*
        or 21 aa; the new RNA peptide objective does not change this rule.
    epitope_lengths : sequence of int
        MHC ligand lengths. Used for reference-padding validation and, when
        no RNA peptide size or custom creator is given, the RNA objective.
    reference_fallback : {"never", "rna_alt", "always"}, optional
        Policy when Isovar cannot assemble a protein sequence for a variant
        on the RNA arm:

        - ``"never"`` (default): drop variants where RNA assembly fails.
        - ``"rna_alt"``: fall back to ``predicted_effect`` only when Isovar
          measured at least ``min_rna_alt_reads`` alt RNA reads (or fragments),
          keeping those measured counts under
          ``source_type="variant:rna_alt_confirmed"`` and
          ``sequence_source="predicted_effect_rna_alt_confirmed"``.
        - ``"always"``: fall back to reference translation whenever assembly
          fails — keeping measured RNA-ALT provenance when alt reads exist, or
          emitting plain ``varcode_translation`` when 0 alt reads exist.
    min_rna_alt_reads : int, optional
        Minimum measured RNA alt reads/fragments required to confirm RNA-ALT
        support under ``reference_fallback="rna_alt"`` or ``"always"``
        (default ``1``).
    min_flank_aa : int, optional
        When set (for example ``14``), extend any verified matching flank of a
        truncated RNA-assembled SNV/indel fragment from ``predicted_effect``
        up to ``min_flank_aa`` residues, recording
        ``sequence_source="isovar_assembly_with_reference_flank"`` and
        ``rna_assembled_interval``. ``None`` (default) never extends RNA
        fragments with reference residues.
    all_isoforms : bool, default False
        When ``True``, emit one fragment per distinct coding isoform protein
        window (deduplicated by mutant sequence/window, with collapsed
        transcript IDs recorded in ``supporting_reference_transcripts``) on
        DNA-only runs (``alignment_file=None``) and on RNA fallback runs
        (``reference_fallback="rna_alt"`` or ``"always"``). Rejected when
        ``alignment_file`` is given with ``reference_fallback="never"`` because
        RNA assembly already emits all distinct expressed reading frames.
    require_passing_filters : bool
        Drop isovar results that fail their filters. **isovar records
        filter outcomes but never drops anything**, so without this a
        caller's ``filter_thresholds`` — and isovar's own defaults —
        annotate results that then flow on as RNA-backed evidence.
    gene_expression, transcript_expression : dict, optional
        Expression to attach, and on the reference arm to drive
        transcript selection.
    transcript_id_whitelist, filter_thresholds
        Passed to :func:`isovar.run_isovar`.
    sample_name : str, optional
        Label every returned fragment as this sample's observation, through
        :func:`~topiary.fragments_for_sample`; prediction writes it to the
        ``sample_name`` column. Needed to combine fragments from more than
        one alignment (or one alignment under two settings) in a single
        prediction; unlabelled, the same candidate would appear twice with
        different evidence, which prediction refuses. Checked before any
        alignment is read.
    germline : varcode.GermlineContext, optional
        Patient-germline context passed to Varcode for reference translation
        and to Isovar for RNA phasing, retaining its scope and VCF metadata.
    phase_resolver : object, optional
        Varcode phase resolver forwarded on the reference (no-RNA or fallback)
        arm to collapse cis in-codon SNVs with ``varcode.combine_cis_snvs``
        and emit joint cis-haplotype fragments without duplicate unphased
        member fragments.
    sv_variants : str, Path, or iterable of StructuralVariant / SVSourceRecord, optional
        Structural variants (or path to an SV VCF/BEDPE/fusion table) forwarded
        to ``isovar.run_isovar`` (Isovar >= 1.108.0) for RNA-backed SV
        reconstruction alongside small variants. Emits
        ``variant:sv_rna_assembled`` fragments carrying SV provenance.
    sv_source_profile : str, optional
        Input profile forwarded to ``isovar.run_isovar`` for *sv_variants*
        (default ``"standard"``).
    sv_genome : pyensembl.Genome or str, optional
        Genome forwarded to ``isovar.run_isovar`` as ``sv_genome`` when
        *sv_variants* need an explicit reference (e.g. SV-only runs with
        ``variants=()``).
    sv_options : dict, optional
        Additional keyword options forwarded to ``isovar.run_isovar`` as
        ``sv_options``.
    library_counts : isovar.VariantLibraryCounts, optional
        Optional whole-library denominator object (e.g.
        ``isovar.LibraryCounts.from_flagstat(...)``) forwarded to
        ``isovar.run_isovar`` so emitted RNA fragments carry
        ``rna_reads_per_million``, ``rna_fragments_per_million`` (``N_total``),
        ``rna_aligned_reads_per_million``, ``rna_aligned_fragments_per_million``
        (``N_aligned``), and ``rna_library_*`` provenance annotations.
        Requires *alignment_file*.
    variant_report : topiary.VariantReport, optional
        Fresh report to receive each input, including cases without a
        translated product. Observes the same selection and fallback run.
    output_effects_json : path, optional
        Write the complete Varcode DNA effect graph before transcript
        selection on either DNA-only or RNA-backed runs. On RNA runs this
        exports the input-stage annotation from the same Isovar pass without
        re-running Varcode.
    output_isovar_dir : path, optional
        Save native RNA results before fragment selection with
        write_isovar_results. Requires a named alignment and a new directory.
    **isovar_kwargs
        Passed to ``run_isovar``, for example ``read_collector`` and
        ``filter_flags``. Creator options above are not passed here. Rejected when no
        *alignment_file* is given, rather than silently ignored.

    Returns
    -------
    list of ProteinFragment
        In input-variant order.

    Notes
    -----
    Imports the installed Isovar integration when *alignment_file* is given;
    an installed Isovar older than the declared floor is refused. Explicit
    RNA-only options are rejected without an alignment file. RNA fragments
    record the Isovar version, creator class and available creator settings
    as ``isovar_*`` annotations, preserved by fragment IO and prediction.
    """
    if sample_name is not None:
        sample_name = require_sample_name(sample_name)
    _validate_reference_fallback(reference_fallback)
    _validate_all_isoforms(all_isoforms)
    if min_flank_aa is not None and (
        isinstance(min_flank_aa, bool)
        or not isinstance(min_flank_aa, Integral)
        or min_flank_aa < 1
    ):
        raise ValueError(f"min_flank_aa must be a positive integer; got {min_flank_aa!r}.")
    if (
        isinstance(min_rna_alt_reads, bool)
        or not isinstance(min_rna_alt_reads, Integral)
        or min_rna_alt_reads < 1
    ):
        raise ValueError(
            f"min_rna_alt_reads must be a positive integer; got {min_rna_alt_reads!r}."
        )
    if protein_sequence_length is not None and (
        isinstance(protein_sequence_length, bool)
        or not isinstance(protein_sequence_length, Integral)
        or protein_sequence_length < 1
    ):
        raise ValueError(
            f"protein_sequence_length is a count of amino acids and must "
            f"be positive (an integer); got {protein_sequence_length}."
        )
    if max_protein_sequences_per_variant is not None and (
        isinstance(max_protein_sequences_per_variant, bool)
        or not isinstance(max_protein_sequences_per_variant, Integral)
        or max_protein_sequences_per_variant < 0
    ):
        raise ValueError(
            "max_protein_sequences_per_variant must be a non-negative integer; "
            f"got {max_protein_sequences_per_variant!r}."
        )
    creator_options = {
        name: value for name, value in (
            ("protein_sequence_length", protein_sequence_length),
            ("protein_context_peptide_length", protein_context_peptide_length),
            ("protein_sequence_preference", protein_sequence_preference),
            ("min_protein_sequence_support_fraction", min_protein_sequence_support_fraction),
            ("min_variant_sequence_coverage", min_variant_sequence_coverage),
            ("max_protein_sequences_per_variant", max_protein_sequences_per_variant),
        ) if value is not None
    }
    if padding_around_mutation is None:
        padding_around_mutation = max(
            max(epitope_lengths) - 1,
            ((protein_sequence_length or DEFAULT_PROTEIN_SEQUENCE_LENGTH) - 1) // 2,
        )
    else:
        from .sequence_helpers import check_padding_around_mutation
        padding_around_mutation = check_padding_around_mutation(
            padding_around_mutation, epitope_lengths
        )

    from .path_safety import PlannedOutput, extract_filesystem_paths, validate_output_paths

    effects_json_path: Optional[Path] = None
    if output_effects_json is not None:
        effects_json_path = Path(output_effects_json).expanduser()
        if effects_json_path.is_dir() or not effects_json_path.parent.is_dir():
            raise ValueError(
                f"output_effects_json requires a file path in an existing directory: {effects_json_path}"
            )
    filename = None
    if output_isovar_dir is not None:
        filename = getattr(alignment_file, "filename", alignment_file)
        if not isinstance(filename, (str, bytes, os.PathLike)):
            raise ValueError("output_isovar_dir requires a named alignment_file")
        destination = Path(output_isovar_dir).expanduser()
        if destination.exists() or not destination.parent.is_dir():
            raise ValueError(f"Isovar output requires a new directory in an existing parent: {destination}")

    planned_outputs = [
        PlannedOutput("output_effects_json", output_effects_json),
        PlannedOutput("output_isovar_dir", output_isovar_dir, is_dir=True),
        PlannedOutput("output_varcode_effects", isovar_kwargs.get("output_varcode_effects")),
        PlannedOutput(
            "output_phase_refined_effects",
            isovar_kwargs.get("output_phase_refined_effects"),
        ),
    ]
    if any(spec.path is not None for spec in planned_outputs):
        input_entries: list[tuple[str, Path, bool]] = []
        for label, value in (
            ("alignment_file", alignment_file),
            ("normal_bam", normal_bam),
            ("reference_filename", reference_filename),
            ("normal_cram_reference", normal_cram_reference),
            ("nc_orf_catalog", nc_orf_catalog),
            ("germline", germline),
            ("phase_resolver", phase_resolver),
            ("sv_variants", sv_variants),
            ("gene_expression", gene_expression),
            ("transcript_expression", transcript_expression),
        ):
            for path in extract_filesystem_paths(value):
                input_entries.append((label, path, path.is_dir()))
        validate_output_paths(planned_outputs, input_entries)
    if normal_cram_reference is not None and normal_bam is None:
        raise ValueError("normal_cram_reference requires normal_bam.")
    if variant_report is not None:
        variants = variant_report.start(
            variants, sample_name=sample_name, rna=alignment_file is not None,
            peptide_lengths=epitope_lengths,
            phase_resolver=phase_resolver, germline=germline,
            cryptic_splice_policy=cryptic_splice_policy,
            annotate_noncanonical_coding=annotate_noncanonical_coding,
        )
    if alignment_file is None:
        rejected = sorted(
            set(isovar_kwargs)
            | (set(creator_options) - {"protein_sequence_length"})
            | {k for k, v in (
                ("reference_filename", reference_filename),
                ("normal_bam", normal_bam),
                ("transcript_id_whitelist", transcript_id_whitelist),
                ("filter_thresholds", filter_thresholds),
                ("protein_sequence_creator", protein_sequence_creator),
                (
                    "include_nc_orf_candidates",
                    (include_nc_orf_candidates or None) if nc_orf_catalog is None else None,
                ),
                ("sv_variants", sv_variants),
                ("sv_source_profile", sv_source_profile if sv_source_profile != DEFAULT_SV_SOURCE_PROFILE else None),
                ("sv_genome", sv_genome),
                ("sv_options", sv_options),
                ("library_counts", library_counts),
                ("min_flank_aa", min_flank_aa),
                ("reference_fallback", reference_fallback if reference_fallback != "never" else None),
                ("min_rna_alt_reads", min_rna_alt_reads if min_rna_alt_reads != DEFAULT_MIN_RNA_ALT_READS else None),
            ) if v is not None}
        )
        if rejected:
            extra_hint = (
                " For DNA-only ncORF translation without a BAM, pass nc_orf_catalog=<ORFCatalog>."
                if "include_nc_orf_candidates" in rejected
                else ""
            )
            raise TypeError(
                f"{rejected} only apply when an alignment_file is given; "
                f"without one there is no isovar run to configure. Drop "
                f"them, or pass the alignment file.{extra_hint}"
            )
        if nc_orf_catalog is not None and isinstance(variants, Iterator):
            variants = list(variants)
        effects = _resolve_effects(
            variants,
            output_effects_json=output_effects_json,
            raise_on_error=raise_on_error,
            germline=germline,
            phase_resolver=phase_resolver,
            annotate_noncanonical_coding=annotate_noncanonical_coding,
            cryptic_splice_policy=cryptic_splice_policy,
        )
        gene_expr_dict = gene_expression if isinstance(gene_expression, Mapping) else None
        out_fragments = fragments_from_effects(
            effects,
            padding_around_mutation,
            variant_report=variant_report,
            gene_expression=gene_expr_dict,
            transcript_expression=transcript_expression,
            all_isoforms=all_isoforms,
        )
        if nc_orf_catalog is not None:
            out_fragments.extend(
                fragments_from_ncorf_variants(
                    variants,
                    nc_orf_catalog,
                    variant_report=variant_report,
                    germline=germline,
                    phase_resolver=phase_resolver,
                    padding_around_mutation=padding_around_mutation,
                    epitope_lengths=epitope_lengths,
                    gene_expression=gene_expr_dict,
                    transcript_expression=transcript_expression,
                )
            )
        out_fragments = _attach_optional_gene_expression(out_fragments, gene_expression)
        return _labelled(out_fragments, sample_name)

    if all_isoforms and reference_fallback == "never":
        raise ValueError(
            "all_isoforms=True with an alignment_file requires "
            "reference_fallback='rna_alt' or 'always' (RNA-assembled variants "
            "already emit all distinct expressed reading frames)."
        )

    isovar = _check_isovar()
    creator = protein_sequence_creator
    if creator is not None and creator_options:
        raise ValueError(
            f"protein_sequence_creator and {sorted(creator_options)} both "
            "configure RNA reconstruction; pass one configuration source."
        )
    if creator is None:
        creator = isovar.ProteinSequenceCreator(**creator_options)

    reconstruction_annotations = {
        "isovar_version": getattr(isovar, "__version__", None),
        "isovar_creator": f"{type(creator).__module__}.{type(creator).__qualname__}",
    }
    settings = creator.settings() if callable(getattr(creator, "settings", None)) else {}
    for name, value in settings.items():
        if value is not None:
            reconstruction_annotations[f"isovar_{name}"] = normalize_python_types(value)

    run_kwargs = dict(isovar_kwargs)
    if sample_name is not None:
        # Isovar scopes evidence IDs during reconstruction, before any export.
        if run_kwargs.get("sample_id") not in (None, sample_name):
            raise ValueError("sample_name and Isovar sample_id must identify the same sample")
        run_kwargs["sample_id"] = sample_name
    if effects_json_path is not None:
        if "output_varcode_effects" in run_kwargs and run_kwargs["output_varcode_effects"] is not None:
            raise ValueError("Pass either output_effects_json or output_varcode_effects, not both.")
        run_kwargs["output_varcode_effects"] = os.fspath(effects_json_path)
        if phase_resolver is None and (
            reference_fallback == "always" or (reference_fallback == "rna_alt" and all_isoforms)
        ):
            run_kwargs.setdefault("retain_varcode_effects", True)

    has_dna_annotation_overrides = (
        bool(annotate_noncanonical_coding)
        or cryptic_splice_policy is not None
        or raise_on_error is not DEFAULT_RAISE_ON_ERROR
    )
    if has_dna_annotation_overrides:
        if "dna_annotation_options" in run_kwargs and run_kwargs["dna_annotation_options"] is not None:
            raise ValueError(
                "Pass either dna_annotation_options or Topiary DNA annotation flags "
                "(raise_on_error, annotate_noncanonical_coding, cryptic_splice_policy), not both."
            )
        from isovar import DNAAnnotationOptions
        from varcode import DNAEffectAnnotator

        annotator = (
            DNAEffectAnnotator(
                cryptic_policy=cryptic_splice_policy,
                annotate_noncanonical_coding=bool(annotate_noncanonical_coding),
            )
            if annotate_noncanonical_coding or cryptic_splice_policy is not None
            else None
        )
        run_kwargs["dna_annotation_options"] = DNAAnnotationOptions(
            annotator=annotator,
            raise_on_error=raise_on_error,
        )

    if normal_bam is not None:
        run_kwargs["normal_bam"] = os.fspath(normal_bam)
    if normal_cram_reference is not None:
        run_kwargs["normal_cram_reference"] = os.fspath(normal_cram_reference)
    if nc_orf_catalog is not None:
        if "nc_orf_catalog" in run_kwargs:
            raise ValueError("Pass nc_orf_catalog once, not duplicated in kwargs.")
        run_kwargs["nc_orf_catalog"] = nc_orf_catalog
    if germline is not None:
        if "germline_variants" in run_kwargs:
            raise ValueError(
                "Pass either germline or germline_variants, not both."
            )
        run_kwargs["germline_variants"] = germline
    if variant_report is not None and sv_variants is not None:
        sv_variants = variant_report.add_structural_inputs(
            sv_variants, genome=sv_genome or (variants[0].genome if variants else None),
            profile=sv_source_profile,
        )
    has_embedded_svs = False
    if hasattr(variants, "partition_structural_variants"):
        small_variants, partitioned_svs = variants.partition_structural_variants()
        if len(partitioned_svs) > 0:
            has_embedded_svs = True
            if isinstance(sv_variants, (str, bytes)) or hasattr(sv_variants, "__fspath__"):
                raise ValueError(
                    "Pass structural variants either inside variants or as a separate "
                    "sv_variants path, not both."
                )
            if sv_genome is None and len(small_variants) == 0:
                sv_genome = getattr(partitioned_svs[0], "genome", None)

    if sv_variants is None and not has_embedded_svs:
        dangling_sv = sorted(
            name
            for name, val in (
                ("sv_source_profile", sv_source_profile if sv_source_profile != DEFAULT_SV_SOURCE_PROFILE else None),
                ("sv_genome", sv_genome),
                ("sv_options", sv_options),
            )
            if val is not None
        )
        if dangling_sv:
            raise ValueError(
                f"{dangling_sv} require sv_variants to be supplied."
            )
    else:
        if sv_variants is not None:
            run_kwargs["sv_variants"] = sv_variants
            run_kwargs["sv_source_profile"] = sv_source_profile
        elif sv_source_profile != DEFAULT_SV_SOURCE_PROFILE:
            run_kwargs["sv_source_profile"] = sv_source_profile
        if sv_genome is not None:
            run_kwargs["sv_genome"] = sv_genome
        if sv_options is not None:
            run_kwargs["sv_options"] = sv_options
    if reference_filename is not None:
        run_kwargs["reference_filename"] = os.fspath(reference_filename)
    if library_counts is not None:
        run_kwargs["library_counts"] = library_counts
    export_source: Optional[str] = None
    if output_isovar_dir is not None:
        assert filename is not None
        export_source = run_kwargs.get("source") or os.fsdecode(filename)
        run_kwargs["source"] = export_source
    results = isovar.run_isovar(
        variants=variants,
        alignment_file=alignment_file,
        transcript_id_whitelist=transcript_id_whitelist,
        protein_sequence_creator=creator,
        filter_thresholds=filter_thresholds,
        **run_kwargs,
    )

    if output_isovar_dir is not None:
        assert filename is not None
        results = list(results)
        run_config = _build_isovar_run_config(
            creator=creator,
            filter_thresholds=filter_thresholds,
            sv_source_profile=sv_source_profile,
            sv_options=sv_options,
            run_kwargs=run_kwargs,
        )
        write_isovar_results(
            results,
            output_isovar_dir,
            sample_id=sample_name or run_kwargs.get("sample_id") or "sample",
            source=export_source or os.fsdecode(filename),
            filter_thresholds=filter_thresholds,
            config=run_config,
            read_collector=run_kwargs.get("read_collector"),
            library_ids=run_kwargs.get("library_ids"),
            library_counts=library_counts,
        )

    gene_expr_dict = gene_expression if isinstance(gene_expression, Mapping) else None
    fragments = []
    unsupported = []
    unsupported_results = []
    fallback_controls = {}
    for result in results:
        extracted = _extract_isovar_result(result)
        before = len(fragments)
        assessments = ()
        if variant_report is not None:
            outcome = _describe_result(result, extracted)
            outcome.update(
                reconstruction=normalize_python_types(settings),
                representative_protein_count=len(_distinct_isovar_proteins(result)),
                require_passing_filters=require_passing_filters,
                nc_orf_emission_requested=include_nc_orf_candidates,
                reference_fallback=reference_fallback,
                retained_protein_count=getattr(result, "num_protein_sequences", None),
            )
            assessments = variant_report.record_rna(result, outcome)
        gene_expr = (
            gene_expr_dict.get(extracted["gene_id"])
            if gene_expr_dict else None
        )
        gene_expr_arg = gene_expr_dict if gene_expr_dict is not None else gene_expr
        emitted_any = False
        # A result whose filter disposition is unknown is not shown to pass.
        rna_alt_enabled = reference_fallback in ("rna_alt", "always")
        fallback_pad = max(padding_around_mutation, int(min_flank_aa or 0))
        if not require_passing_filters or extracted["passes_all_filters"] is True:
            distinct_proteins = _distinct_isovar_proteins(result)
            if len(distinct_proteins) == 0 and rna_alt_enabled and all_isoforms:
                result_fragments = _rna_alt_fallback_fragments(
                    result,
                    extracted,
                    gene_expression=gene_expr_arg,
                    transcript_expression=transcript_expression,
                    min_rna_alt_reads=min_rna_alt_reads,
                    padding_around_mutation=fallback_pad,
                    all_isoforms=True,
                    raise_on_error=raise_on_error,
                    germline=germline,
                    phase_resolver=phase_resolver,
                    annotate_noncanonical_coding=annotate_noncanonical_coding,
                    cryptic_splice_policy=cryptic_splice_policy,
                )
            elif len(distinct_proteins) <= 1:
                result_fragments = []
                fragment = _fragment_from_extracted(
                    result, extracted,
                    gene_expression=gene_expr_arg,
                    transcript_expression=transcript_expression,
                    min_flank_aa=min_flank_aa,
                    reference_fallback="rna_alt" if rna_alt_enabled else "never",
                    min_rna_alt_reads=min_rna_alt_reads,
                    fallback_padding_around_mutation=fallback_pad,
                    assessments=assessments,
                )
                if fragment is not None:
                    result_fragments.append(fragment)
            else:
                result_fragments = _fragments_for_reading_frames(
                    result, distinct_proteins, gene_expr_arg, transcript_expression,
                    min_flank_aa, assessments,
                )
            for fragment in result_fragments:
                fragment.annotations.update(reconstruction_annotations)
                fragments.append(fragment)
                emitted_any = True
        elif rna_alt_enabled and extracted["protein_sequence"] is None:
            # Local assembly failed (which causes Isovar's protein-support filter to fail),
            # but measured allele-level RNA alt reads may still confirm variant expression.
            fallback_frags = _rna_alt_fallback_fragments(
                result,
                extracted,
                gene_expression=gene_expr_arg,
                transcript_expression=transcript_expression,
                min_rna_alt_reads=min_rna_alt_reads,
                padding_around_mutation=fallback_pad,
                all_isoforms=all_isoforms,
                raise_on_error=raise_on_error,
                germline=germline,
                phase_resolver=phase_resolver,
                annotate_noncanonical_coding=annotate_noncanonical_coding,
                cryptic_splice_policy=cryptic_splice_policy,
            )
            for fragment in fallback_frags:
                fragment.annotations.update(reconstruction_annotations)
                fragments.append(fragment)
                emitted_any = True
        before_nc_orfs = len(fragments)
        if include_nc_orf_candidates:
            for nc_fragment in nc_orf_fragments_from_isovar_result(
                result,
                gene_expression=gene_expr_arg,
                transcript_expression=transcript_expression,
            ):
                nc_fragment.annotations.update(reconstruction_annotations)
                fragments.append(nc_fragment)
                emitted_any = True
        if variant_report is not None:
            outcome["nc_orf_fragments"] = len(fragments) - before_nc_orfs
            outcome["selected_fragment_ids"] = [f.fragment_id for f in fragments[before:]]
            variant_report.record_fragments(result.variant, fragments[before:])
        if not emitted_any:
            # Never resurrect a variant whose Isovar RNA assembly succeeded
            # but explicitly failed Isovar's filter thresholds (#980).
            filtered_out_assembled = (
                require_passing_filters
                and extracted["protein_sequence"] is not None
                and extracted["passes_all_filters"] is not True
            )
            if not filtered_out_assembled:
                variant = getattr(result, "variant", None)
                unsupported.append(variant)
                if variant is not None:
                    unsupported_results.append(result)
                    if extracted["normal_rna"]:
                        fallback_controls[format_variant_label(variant)] = extracted["normal_rna"]

    if unsupported and reference_fallback == "always":
        fallback_variants = [v for v in unsupported if v is not None]
        if (
            phase_resolver is None
            and unsupported_results
            and len(unsupported_results) == len(fallback_variants)
            and all(getattr(r, "varcode_effects", None) is not None for r in unsupported_results)
        ):
            from varcode import EffectCollection

            fallback_effects = EffectCollection(
                [effect for r in unsupported_results for effect in r.varcode_effects]
            )
        else:
            fallback_effects = _resolve_effects(
                fallback_variants,
                raise_on_error=raise_on_error,
                germline=germline,
                phase_resolver=phase_resolver,
                annotate_noncanonical_coding=annotate_noncanonical_coding,
                cryptic_splice_policy=cryptic_splice_policy,
            )
        fallback = fragments_from_effects(
            fallback_effects,
            padding_around_mutation,
            variant_report=variant_report,
            gene_expression=gene_expr_dict,
            transcript_expression=transcript_expression,
            all_isoforms=all_isoforms,
        )
        for fragment in fallback:
            if fragment.variant in fallback_controls:
                fragment.annotations.update(fallback_controls[fragment.variant])
            elif fallback_controls:
                # A phased effect may combine calls into a new allele. Its
                # component observations cannot be pooled into one count.
                members = (fragment.annotations.get("source_variants")
                           or fragment.annotations.get("phased_variants") or ())
                observations = {key: fallback_controls[key] for key in members if key in fallback_controls}
                if observations:
                    fragment.annotations["normal_rna_by_variant"] = observations
        fragments.extend(fallback)
    fragments = _attach_optional_gene_expression(fragments, gene_expression)
    return _labelled(fragments, sample_name)


def _resolve_effects(
    variants,
    *,
    raise_on_error: Optional[bool] = DEFAULT_RAISE_ON_ERROR,
    output_effects_json=None,
    germline=None,
    phase_resolver=None,
    annotate_noncanonical_coding: bool = False,
    cryptic_splice_policy=None,
):
    """Call ``_effects_for`` without extra kwargs when no advanced options are set."""
    if (
        output_effects_json is not None
        or raise_on_error is not DEFAULT_RAISE_ON_ERROR
        or germline is not None
        or phase_resolver is not None
        or annotate_noncanonical_coding
        or cryptic_splice_policy is not None
    ):
        return _effects_for(
            variants,
            output_effects_json=output_effects_json,
            raise_on_error=raise_on_error,
            germline=germline,
            phase_resolver=phase_resolver,
            annotate_noncanonical_coding=annotate_noncanonical_coding,
            cryptic_splice_policy=cryptic_splice_policy,
        )
    return _effects_for(variants)


def _attach_optional_gene_expression(fragments, gene_expression):
    """Attach non-mapping expression lookups (bulk or cohort proxy) uniformly."""
    if gene_expression is None or isinstance(gene_expression, Mapping):
        return fragments
    from .rna.proxy_expression import attach_expression_to_fragments

    return attach_expression_to_fragments(fragments, gene_expression)


def _labelled(fragments, sample_name):
    """*fragments*, labelled with *sample_name* when one was given."""
    return fragments if sample_name is None else fragments_for_sample(fragments, sample_name)


def _effects_for(
    variants,
    *,
    raise_on_error: Optional[bool] = DEFAULT_RAISE_ON_ERROR,
    output_effects_json=None,
    germline=None,
    phase_resolver=None,
    annotate_noncanonical_coding: bool = False,
    cryptic_splice_policy=None,
):
    """Variant effects with optional cis phasing, germline context, and varcode 14.7 annotator options."""
    from pathlib import Path
    from varcode import (
        DNAEffectAnnotator,
        EffectCollection,
        Variant,
        VariantCollection,
        annotate_variants,
        combine_cis_snvs,
        load_vcf,
    )

    if isinstance(variants, (str, Path)):
        variants = load_vcf(str(variants), parse_structural_variants=True)

    annotator = (
        DNAEffectAnnotator(
            cryptic_policy=cryptic_splice_policy,
            annotate_noncanonical_coding=bool(annotate_noncanonical_coding),
        )
        if annotate_noncanonical_coding or cryptic_splice_policy is not None
        else None
    )
    has_advanced_options = (
        germline is not None
        or phase_resolver is not None
        or annotator is not None
    )

    if isinstance(variants, VariantCollection):
        collection = variants
    elif output_effects_json is not None:
        collection = VariantCollection(list(variants))
    elif hasattr(variants, "effects") and not has_advanced_options:
        return variants.effects(raise_on_error=raise_on_error)
    else:
        items = list(variants)
        if not has_advanced_options and not all(isinstance(v, Variant) for v in items):
            collected = []
            for variant in items:
                collected.extend(variant.effects())
            return EffectCollection(collected)
        collection = VariantCollection(items)

    if phase_resolver is not None:
        collection = combine_cis_snvs(collection, phase_resolver=phase_resolver)
    if output_effects_json is not None:
        # Request the native graph only for an archive. Varcode fingerprints
        # the reference FASTA for this operation. Collapse phased products
        # after archiving, as in VariantCollection.effects(collapse_cis=True).
        annotation = annotate_variants(
            collection, annotator=annotator, phase_resolver=phase_resolver,
            germline=germline, raise_on_error=raise_on_error,
            output_effects_json=Path(output_effects_json).expanduser(),
        )
        if phase_resolver is not None:
            return annotation.effects.collapse_cis_haplotypes()
        return annotation.effects
    if not has_advanced_options:
        return collection.effects(raise_on_error=raise_on_error)
    return collection.effects(
        raise_on_error=raise_on_error,
        annotator=annotator,
        phase_resolver=phase_resolver,
        germline=germline,
        collapse_cis=(phase_resolver is not None),
    )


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
