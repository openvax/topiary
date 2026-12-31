"""Isovar RNA translation-initiation and structural-variant evidence helpers (#1012).

Extracted from :mod:`topiary.io_isovar` to keep SV junction/ORF and RNA
translation-initiation evidence serialization cleanly separated from variant
assembly orchestration. Public functions remain re-exported from
:mod:`topiary.io_isovar` and :mod:`topiary`.
"""

from __future__ import annotations

from collections.abc import Mapping

from .initiation import initiation_summary, rna_initiation_assessment
from .serialization import normalize_python_types
from .varcode_evidence import initiation_annotations


def _distinct_isovar_proteins(result) -> list:
    """Return one top-ranked ProteinSequence per distinct expressed reading frame."""
    distinct = getattr(result, "distinct_reading_frame_protein_sequences", None)
    if distinct is not None:
        return [p for p in distinct if p is not None]
    top = getattr(result, "top_protein_sequence", None)
    return [top] if top is not None else []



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


