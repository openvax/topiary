"""Transcript and observed RNA initiation evidence, independent of protein selection."""

from __future__ import annotations

import importlib

from .protein_fragment import format_variant_label


def _orfdata_translation_initiation_module():
    """Return ``orfdata.translation_initiation`` (>=0.89) or legacy ``orfdata.models``."""
    try:
        return importlib.import_module("orfdata.translation_initiation")
    except ImportError:
        return importlib.import_module("orfdata.models")


def initiation_record(selection):
    """Summarize ORFdata's competing starts without storing transcript sequences.

    Parameters
    ----------
    selection : orfdata.models.InitiationAssessment or InitiationComparison
        A single molecule or a comparison with its paired baseline.

    Returns
    -------
    dict
        Separate leading, frame-preserving and canonical output conclusions.
        Site details cover the two selections, their alternatives and the
        annotated start. Paired scores also retain a lost annotated start.
        Offsets count from zero on each oriented cDNA.
    """
    InitiationComparison = _orfdata_translation_initiation_module().InitiationComparison

    paired = isinstance(selection, InitiationComparison)
    assessment = selection.alternate if paired else selection
    leading = selection.leading_initiation
    frame = selection.frame_preserving
    offsets = {assessment.annotation_anchor, leading.primary_offset, frame.best_offset,
               *leading.alternative_offsets, *frame.alternative_offsets}
    offsets.discard(None)
    ranks = {r.start_offset: r for r in assessment.ranked_candidates}
    sites = []
    for candidate in assessment.candidates:
        if candidate.start_offset in offsets:
            sites.append(dict(
                **ranks[candidate.start_offset].to_dict(),
                stop_offset=candidate.stop_offset, stop_complete=candidate.stop_complete,
                scores=[s.to_dict() for s in candidate.scores],
            ))
    record = dict(
        status="paired" if paired else "path_only",
        sequence_length=assessment.transcript.length,
        annotation_anchor=assessment.annotation_anchor,
        model_versions=list(assessment.model_versions),
        candidate_count=len(assessment.candidates),
        leading_initiation=leading.to_dict(),
        frame_preserving=frame.to_dict(),
        canonical_output=selection.canonical_output.to_dict(),
        sites=sites,
    )
    if paired:
        record["paired_sites"] = [
            site.to_dict() for site in selection.paired_candidates
            if site.alt_offset in offsets or site is selection.lost_annotated_start
        ]
    return record


def dna_initiation_assessments(effect, *, extra_scorers=()):
    """Assess the paired products behind each Varcode candidate.

    Parameters
    ----------
    effect : varcode.MutationEffect
        One annotated effect, including phase and splice alternatives.
    extra_scorers : sequence of orfdata.models.SiteScorer, optional
        Reusable additional models for both alleles.

    Returns
    -------
    list of dict
        One record per outcome in Varcode order. Multiple hypotheses can
        belong to one candidate. Missing products retain an explicit reason.
    """
    from varcode import compare_initiation, iter_transcript_outcomes
    from varcode.genomic_layout import SequenceUnavailable

    # iter_transcript_outcomes walks iter_candidate_paths once and yields
    # all outcomes for each candidate consecutively with the same path tuple.
    # Retaining prev_path avoids a second traversal that regenerates fresh
    # wrapper objects on HaplotypeEffect and StructuralVariantEffect (#928).
    records = []
    candidate_index = -1
    prev_path = None
    for index, (outcome, path) in enumerate(iter_transcript_outcomes(effect)):
        if prev_path is None or path is not prev_path:
            candidate_index += 1
            prev_path = path
        node = outcome.effect if outcome else (path[-1].effect if path else effect)
        phase = outcome.hypothesis.phase if outcome else next((c.phase for c in path if c.phase), ())
        record = dict(
            path_index=index, candidate_index=candidate_index,
            transcript_id=getattr(node, "transcript_id", None),
            partner_id=getattr(getattr(node, "partner_transcript", None), "id", None),
            effect_type=type(node).__name__,
            phase=[[format_variant_label(v), state] for v, state in phase],
        )
        if outcome is None:
            record.update(status="unavailable", reason="missing_product_pair")
        else:
            try:
                comparison = compare_initiation(outcome.baseline, outcome.mutant, extra_scorers=extra_scorers)
            except SequenceUnavailable as error:
                record.update(status="unavailable", reason=str(error))
            else:
                record.update(initiation_record(comparison))
        records.append(record)
    return records


def rna_initiation_assessment(path, *, transcript=None, reference=None, extra_scorers=()):
    """Assess initiation on an observed Isovar path and retain exact RNA support.

    Parameters
    ----------
    path : dict
        An oriented RNA assembly accepted by isovar.assess_rna_initiation.
    transcript : orfdata.models.TranscriptInput, optional
        Known boundaries or annotation for exactly the observed sequence.
    reference : varcode.RealizedTranscriptProduct, optional
        Normal copy for Isovar to compare when ends and mapping permit.
    extra_scorers : sequence of orfdata.models.SiteScorer, optional
        Additional local models.

    Returns
    -------
    dict
        Selection and per-site fragment counts. Missing matches, truncated
        scans and incomplete windows give unknown support. An empty set of
        measured witnesses gives zero. Coverage does not establish translation.
    """
    from isovar import assess_rna_initiation

    result = assess_rna_initiation(path, transcript=transcript, reference=reference, extra_scorers=extra_scorers)
    record = initiation_record(result.selection) if result.selection is not None else {}
    record.update(path_id=path.get("path_id", path.get("id")), status=result.status)
    limit = next((k for k in ("path_match_timeout", "path_match_limit_reached") if path.get(k)), None)
    if limit or path.get("exact_matches") is None or result.assessment is None:
        record["support_unavailable"] = limit or ("missing_exact_matches" if result.assessment else result.status)
    else:
        evidence = {row["start"]: row for row in result.evidence()}
        for site in record["sites"]:
            row = evidence.get(site["start_offset"])
            if row:
                site["rna_support"] = {
                    key: len(row[key]) if row[key] is not None else None
                    for key in ("codon_fragments", "context_11nt_fragments",
                                "context_203nt_fragments", "through_stop_fragments")
                }
    return record


def initiation_summary(assessments):
    """Project shared conclusions onto a fragment for filtering and replay.

    Parameters
    ----------
    assessments : iterable of dict
        Only the DNA or RNA paths contributing to this fragment.

    Returns
    -------
    dict
        Path records and consensus fields. A disagreement or a missing
        assessment leaves the corresponding scalar unknown. Scores refer
        to the leading site only, never a substitute chosen by rank.
        No input records give an empty mapping.
    """
    records = list(assessments)
    if not records:
        return {}
    rows = []
    for record in records:
        leading = record.get("leading_initiation", {})
        offset = leading.get("primary_offset")
        scores = {s["model"]: s["value"] for site in record.get("sites", ())
                  if site["start_offset"] == offset for s in site["scores"] if s["applicable"]}
        rows.append(dict(
            initiation_selection_status=leading.get("status"),
            initiation_leading_start=offset,
            initiation_access_uncertain=leading.get("uncertain_access"),
            initiation_model_conflict=bool(leading["model_conflicts"]) if leading else None,
            initiation_frame_start=record.get("frame_preserving", {}).get("best_offset"),
            initiation_canonical_output=record.get("canonical_output", {}).get("direction"),
            initiation_leading_noderer=scores.get("noderer2014"),
            initiation_leading_titer=scores.get("titer_context"),
        ))
    shared = {k: v if all(row[k] == v for row in rows) else None for k, v in rows[0].items()}
    return dict(initiation_assessments=records, **shared)
