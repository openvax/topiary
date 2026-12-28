"""Portable provenance from Varcode's native candidate wrappers."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from serializable.helpers import to_json

_MISSING = object()


def initiation_annotations(prediction):
    """Flatten a start prediction from Isovar or Varcode for a fragment.

    Parameters
    ----------
    prediction : dict, varcode.ORFProduct or None
        Isovar's per-occurrence initiation prediction or a Varcode product.

    Returns
    -------
    dict
        Model, input context, relative reporter efficiency and 95% bounds,
        with an ``initiation_`` prefix. An absent prediction gives no fields.
        Values can exceed 100 and do not establish translation in the sample.
    """
    from collections.abc import Mapping
    from dataclasses import asdict

    if prediction is None:
        return {}
    if isinstance(prediction, Mapping):
        values = prediction
    else:
        score = prediction.initiation_efficiency
        if score is None:
            return {}
        context = prediction.initiation_context
        values = dict(asdict(score), context=context.upstream[-6:] + context.start_codon + context.downstream[:2])
    return {"initiation_" + key: values[key]
            for key in ("context", "model", "efficiency", "lower_bound", "upper_bound")}


def orf_initiation_annotations(outcome):
    """Report Varcode's paired initiation predictions without imputing a score.

    Parameters
    ----------
    outcome : varcode.ORFOutcome
        One catalog ORF hypothesis, including unresolved or silent outcomes.

    Returns
    -------
    dict
        Mutant fields, baseline fields prefixed with ``baseline_`` and the
        mutant minus baseline difference. A missing delta is distinct from
        a predicted difference of zero.
    """
    return {
        **initiation_annotations(outcome.mutant),
        **{"baseline_" + k: v for k, v in initiation_annotations(outcome.baseline).items()},
        "initiation_efficiency_delta": outcome.initiation_efficiency_delta,
    }


def normal_product_record(product, *, paired_baseline=False):
    """Identify a comparator and preserve Varcode's chromosome assignment.

    Parameters
    ----------
    product : varcode.RealizedTranscriptProduct
        One reference isoform, patient copy or modeled baseline.
    paired_baseline : bool
        Whether this is the baseline of the classified outcome.

    Returns
    -------
    dict
        Transcript identity and, when supplied, phase, coverage and edits.
        Assignment numbers are local to a sample, transcript and exon path.
    """
    evidence = product.evidence
    record = dict(transcript_id=getattr(product.transcript, "id", None),
                  paired_baseline=paired_baseline)
    if "phase_assignment" in evidence or "germline_completeness" in evidence:
        for name in ("sample", "source", "phase_uncertain", "phase_assignment",
                     "phase_assignment_count", "germline_completeness"):
            if name in evidence:
                record[name] = str(evidence[name]) if name == "source" else evidence[name]
        record["skip_exons"] = list(evidence.get("skip_exons", ()))
        record["variants"] = [
            dict(contig=v.contig, start=v.start, ref=v.ref, alt=v.alt)
            for v in evidence.get("variants", ())
        ]
    return record


def compare_normal_products(product, *, normals=(), peptide_lengths=(9,)):
    """Compare a predicted transcript and its translation with normal products.

    Parameters
    ----------
    product : varcode.RealizedTranscriptProduct or varcode.ClassifiedOutcome
        One predicted path. A classified outcome adds its own paired baseline
        after the supplied normals, keeping competing phase hypotheses apart.
    normals : iterable of varcode.RealizedTranscriptProduct, optional
        Compatible annotated isoforms or explicitly phased normal products at
        this locus. Varcode requires a normal product or a paired outcome.
    peptide_lengths : iterable of int
        Lengths for Varcode's changed or uncertain windows. Pass an empty
        iterable for whole-product and interval comparisons alone.

    Returns
    -------
    dict
        Compact JSON evidence. Each molecule has its own whole-sequence
        status and zero-based indices into ``normals``. Exact matches remain
        visible when phase or germline coverage makes the answer unresolved.
        Peptide residue intervals are relative to the individual peptide.
        Varcode's intervals are zero-based and half-open, and its junctions
        are cDNA cut positions. No expression or germline origin is inferred.
    """
    from varcode import compare_transcript_products
    from varcode.product_comparison import NormalPanel, complete_protein, partial_cdna

    normals = tuple(normals)
    comparison = compare_transcript_products([product], normals=normals, peptide_lengths=peptide_lengths)
    path, = comparison.paths
    predicted = path.product
    panel = comparison.normals
    result = dict(
        transcript_id=getattr(predicted.transcript, "id", None),
        normals=[normal_product_record(p, paired_baseline=i == len(normals))
                 for i, p in enumerate(panel)],
        peptides=[dict(
            start=w.start, sequence=w.sequence, status=w.status,
            cdna_interval=list(w.cdna_interval) if w.cdna_interval is not None else None,
            junctions=list(w.junctions), ambiguous_junctions=list(w.ambiguous_junctions),
            normal_matches=list(w.normal_matches),
            possible_encodings=[list(pair) for pair in w.possible_encodings],
            ambiguity_reasons=list(w.ambiguity_reasons),
            novel_residues=[list(run) for run in w.novel_residues],
            ambiguous_residues=[list(run) for run in w.ambiguous_residues],
            shifted_residues=[list(run) for run in w.shifted_residues],
        ) for w in path.peptides],
        novel_junctions=list(path.novel_junctions),
        ambiguous_junctions=list(path.ambiguous_junctions),
        absent_intervals=[None if runs is None else [list(run) for run in runs]
                          for runs in path.absent_intervals],
    )
    for key in ("novel_bases", "ambiguous_bases", "novel_residues", "ambiguous_residues", "shifted_residues"):
        result[key] = [list(run) for run in getattr(path, key)]
    # Only a patient panel needs Varcode's assignment and coverage checks.
    patient = NormalPanel(panel) if any(
        p.evidence.get("phase_uncertain") or "germline_completeness" in p.evidence for p in panel
    ) else None
    for molecule in ("cdna", "protein"):
        sequences = []
        for p in (*panel, predicted):
            sequence = getattr(p, molecule + "_sequence")
            complete = (complete_protein(p) if molecule == "protein"
                        else sequence and set(sequence) <= set("ACGT"))
            sequences.append(sequence if complete and not partial_cdna(p) else None)
        query = sequences.pop()
        # Annotated noncoding transcripts can supply cDNA without being
        # incomplete coding sequences. Keep Varcode's distinction.
        missing = (list(comparison.incomplete_normal_proteins) if molecule == "protein"
                   else [i for i, s in enumerate(sequences) if s is None])
        matches = [i for i, s in enumerate(sequences) if query is not None and query == s]
        reasons = []
        if query is None:
            reasons.append("incomplete_prediction")
        if patient is not None:
            if patient.sparse:
                reasons.append("incomplete_germline")
            if matches and not patient.phase_independent_match(tuple(matches)):
                reasons.append("uncertain_phase")
        if not matches and missing:
            reasons.append("incomplete_normal_" + molecule)
        status = "unresolved" if reasons else "equivalent" if matches else "different"
        result[molecule] = dict(status=status, normal_indices=matches,
                                ambiguity_reasons=reasons,
                                incomplete_normal_indices=missing, complete=query is not None)
    return result


def compare_effect_products(effect, *, normals=None, germline=None, patient_germline=None,
                            peptide_lengths=(9,), phase_resolver=None,
                            cryptic_splice_policy=None, annotate_noncanonical_coding=False):
    """Report each Varcode transcript-model hypothesis for a DNA effect.

    Parameters
    ----------
    effect : varcode.MutationEffect
        Transcript effect, including a known-cis group. Reuse enumerated
        outcomes when available. Otherwise model the same edits separately
        from the effect used for fragment selection.
    normals : iterable of varcode.RealizedTranscriptProduct, optional
        Normal panel for this locus. Defaults to annotated isoforms of the
        gene. Pass an empty iterable for the paired baseline alone.
    germline : varcode.GermlineContext, optional
        Patient baseline for newly modeled outcomes.
    patient_germline : varcode.GermlineContext, optional
        Original normal calls for a separate patient comparison. Only a
        single genotyped VCF can establish copies. The translation baseline
        alone does not establish which normal calls were excluded.
    peptide_lengths : iterable of int
        Lengths for both comparisons. Empty skips peptide enumeration.
    phase_resolver : optional
        Phase evidence for the patient baseline.
    cryptic_splice_policy : varcode.CrypticSplicePolicy, optional
        Splice search policy for newly modeled outcomes.
    annotate_noncanonical_coding : bool
        Include noncanonical coding annotations in the transcript model.

    Returns
    -------
    list of dict
        Comparisons in Varcode candidate and hypothesis order, or a record
        explaining why an effect could not be assessed. Each comparison is
        conditional on its own baseline and phase assignment.
    """
    from varcode import (
        annotate_transcript_with_context, germline_transcript_products, iter_candidate_paths,
        predict_transcript_model_effect, transcript_product,
    )
    from varcode.errors import GenotypeConflictError, ReferenceMismatchError
    from .protein_fragment import format_variant_label

    tx = getattr(effect, "transcript", None)
    if tx is None:
        return [dict(status="unassessed", reason="no_transcript")]
    if not any(c.outcomes for c in effect.candidates):
        raw_variants = getattr(effect, "variants", None)
        edits = (
            tuple(raw_variants)
            if raw_variants
            else ((effect.variant,) if getattr(effect, "variant", None) is not None else ())
        )
        if not edits or any(v is None for v in edits):
            return [dict(transcript_id=tx.id, status="unassessed", reason="no_genomic_variant")]
        options = dict(phase_resolver=phase_resolver, cryptic_policy=cryptic_splice_policy,
                       annotate_noncanonical_coding=annotate_noncanonical_coding)
        if germline is None:
            effect = predict_transcript_model_effect(edits, tx, **options)
        else:
            effect = annotate_transcript_with_context(edits, tx, germline, **options)
    if effect is NotImplemented:
        return [dict(transcript_id=tx.id, status="unassessed", reason="unsupported_edit")]
    lengths = tuple(peptide_lengths)
    copies = None
    unavailable = None
    if patient_germline is not None:
        try:
            if len(patient_germline.metadata.get("source_paths", ())) > 1:
                raise ValueError("Supply one germline VCF per comparison")
            copies = germline_transcript_products(tx, patient_germline)
        except (GenotypeConflictError, ReferenceMismatchError):
            raise
        except ValueError as exc:
            # A multi-source, ungenotyped or unsupported panel cannot be
            # reduced to whichever subset happens to be interpretable.
            unavailable = dict(status="unassessed", reason=str(exc))
    panel = tuple(map(transcript_product, tx.gene.transcripts) if normals is None else normals)
    records = []
    for index, (_, path) in enumerate(iter_candidate_paths(effect)):
        for outcome in (path[-1].outcomes if path else ()):
            hypothesis = outcome.hypothesis
            record = dict(
                **compare_normal_products(outcome, normals=panel, peptide_lengths=lengths),
                candidate_index=index, hypothesis_index=hypothesis.enumeration_index,
                effect_type=type(outcome.effect).__name__,
                phase=[[format_variant_label(v), state] for v, state in hypothesis.phase],
            )
            if copies is not None:
                # Never add an annotated or hypothetical baseline to the
                # patient's copies. It could supply an unconditional match.
                record["patient"] = compare_normal_products(
                    outcome.mutant, normals=copies, peptide_lengths=lengths,
                )
            elif unavailable is not None:
                record["patient"] = unavailable
            records.append(record)
    if not records:
        return [dict(transcript_id=tx.id, status="unassessed",
                     reason=getattr(effect, "reason", None) or "no_transcript_product")]
    return records


def _compact_genomic_positions(positions: list[Any]) -> tuple[int, str]:
    """Replace huge per-base genomic coordinate arrays with a deterministic digest."""
    payload = json.dumps(positions, separators=(",", ":")).encode("utf-8")
    return len(positions), hashlib.sha256(payload).hexdigest()


def _plain_record(value: dict[str, Any]) -> Any:
    """Keep type identity as data, without Serializable's reconstruction tags."""
    cls = value.get("__class__")
    if isinstance(cls, dict) and "__module__" in cls and "__name__" in cls:
        value.pop("__class__")
        module, name = cls["__module__"], cls["__name__"]
        if module == "builtins" and name in ("tuple", "set", "frozenset"):
            return value["__value__"]
        if (module, name) in (("builtins", "dict"), ("collections", "OrderedDict")) and (
            len(value) == 1 and isinstance(value.get("__value__"), list)
        ):
            pairs = value["__value__"]
            if all(
                isinstance(entry, list)
                and len(entry) == 2
                and (entry[0] is None or isinstance(entry[0], (str, int, float, bool)))
                for entry in pairs
            ):
                return {k: v for k, v in pairs}
            return pairs
        if len(value) == 1 and "__member__" in value:
            return value["__member__"]
        value["record_type"] = f"{module}.{name}"
    if isinstance(value.get("genomic_positions"), list):
        positions = value.pop("genomic_positions")
        count, sha256 = _compact_genomic_positions(positions)
        value["genomic_positions_count"] = count
        value["genomic_positions_sha256"] = sha256
    return value


def _safe_effect_attr(effect: Any, name: str, default: Any = None) -> Any:
    """Read an optional effect attribute without failing on transcriptless effects."""
    try:
        return getattr(effect, name)
    except (AttributeError, ValueError):
        return default


def _transcript_product_provenance(
    model: Any,
    fallback_protein: str | None = None,
) -> dict[str, Any]:
    """Extract JSON-ready sequences and MutantTranscript metadata without cycles."""
    cdna_sequence = getattr(model, "cdna_sequence", None) if model is not None else None
    protein_sequence = (
        getattr(model, "mutant_protein_sequence", None)
        if model is not None
        else None
    )
    if protein_sequence is None:
        protein_sequence = fallback_protein
    product: dict[str, Any] = {
        "cdna_sequence": cdna_sequence,
        "protein_sequence": protein_sequence,
    }
    if model is not None:
        product["is_complete"] = bool(
            getattr(model, "is_complete", cdna_sequence is not None)
        )
        is_structural = getattr(model, "is_structural", None)
        if is_structural is not None:
            product["is_structural"] = bool(is_structural)
        annotator_name = getattr(model, "annotator_name", None)
        if annotator_name is not None:
            product["annotator_name"] = annotator_name
        product["novel_junctions"] = getattr(model, "novel_junctions", ())
        product["back_junctions"] = getattr(model, "back_junctions", ())
        product["wildtype_junctions"] = getattr(model, "wildtype_junctions", ())
        product["mate_region"] = getattr(model, "mate_region", None)
        product["exit_frame"] = getattr(model, "exit_frame", None)
        model_evidence = getattr(model, "evidence", None)
        if model_evidence:
            product["evidence"] = dict(model_evidence)
    return product


def varcode_candidate_provenance(candidate: Any) -> dict[str, Any]:
    """Retain the native evidence for one candidate without copying its siblings.

    Parameters
    ----------
    candidate : varcode.EffectCandidate
        An original wrapper from ``varcode.iter_candidate_paths``.

    Returns
    -------
    dict
        JSON-compatible provenance for one candidate. For non-enumerated
        ``EffectCandidate`` wrappers (default ``"dna"`` annotator and external
        candidates), this retains ``source``, ``mechanisms``, ``phase``,
        ``uncertainty``, optional ``ordinal_key`` / ``probability``,
        ``baseline`` and ``mutant`` sequences and ``MutantTranscript``
        junction/template metadata (``is_complete``, ``novel_junctions``,
        ``back_junctions``, ``wildtype_junctions``, ``mate_region``,
        ``exit_frame``, and compacted evidence), plus ``evidence``. For
        enumerated transcript-model ``EffectCandidate`` wrappers (from
        ``varcode.predict_transcript_model_effect`` or
        ``varcode.annotate_transcript_with_context``), this retains every hypothesis, full baseline/mutant product,
        ordinal preference, phase mass, and probability. The ``effect`` itself
        is omitted because it can point back to all alternatives. Extra
        ORF candidates identify the coding model once in reference_orf.
        For all paired ORF outcomes use fragments_from_orf_annotations.

    Raises
    ------
    TypeError
        If the input is not a supported native candidate wrapper.
    """
    from varcode.effect_candidates import EffectCandidate

    if not isinstance(candidate, EffectCandidate):
        raise TypeError(f"Unsupported Varcode candidate {type(candidate).__name__}")

    # Varcode 14 represents enumerated transcript-model comparisons with
    # EffectCandidate. Keep the evidence shape used by existing fragment files.
    enumerated = (
        candidate.source == "varcode.transcript_model"
        and candidate.has_enumerated_outcomes
    )
    if not enumerated:
        effect = candidate.effect
        baseline_model = _safe_effect_attr(effect, "baseline_transcript")
        mutant_model = _safe_effect_attr(effect, "mutant_transcript")
        baseline_protein = _safe_effect_attr(effect, "original_protein_sequence")
        mutant_protein = _safe_effect_attr(effect, "mutant_protein_sequence")
        record: dict[str, Any] = {
            "source": candidate.source,
            "mechanisms": candidate.mechanisms,
            "phase": candidate.phase,
            "uncertainty": candidate.uncertainty,
            "baseline": _transcript_product_provenance(
                baseline_model,
                fallback_protein=baseline_protein,
            ),
            "mutant": _transcript_product_provenance(
                mutant_model,
                fallback_protein=mutant_protein,
            ),
            "evidence": dict(candidate.evidence),
        }
        ordinal_key = getattr(candidate, "ordinal_key", None)
        if ordinal_key is None:
            ordinal_key = getattr(effect, "mechanism_rank", _MISSING)
        if ordinal_key is not _MISSING:
            record["ordinal_key"] = ordinal_key

        probability = getattr(candidate, "probability", None)
        if probability is None:
            probability = getattr(effect, "probability", _MISSING)
        if probability is not _MISSING:
            record["probability"] = probability

        result: dict[str, Any] = json.loads(
            to_json(record),
            object_hook=_plain_record,
        )
        return result

    evidence = dict(
        ordinal_key=candidate.ordinal_key,
        probability=candidate.probability,
        phase_mass=candidate.phase_mass,
        first_enumeration_index=candidate.first_enumeration_index,
        outcomes=[dict(
            hypothesis=outcome.hypothesis,
            baseline=outcome.baseline,
            mutant=outcome.mutant,
            change_aa_offset=outcome.change_aa_offset,
            change_cdna_offset=outcome.change_cdna_offset,
        ) for outcome in candidate.outcomes],
    )
    reference = getattr(candidate.effect, "orf", None)
    if reference is not None:
        from dataclasses import replace

        # An individual candidate can be a secondary alternative without
        # the enclosing ORFAnnotation. Keep the bound model once, outside
        # the realized products, in place of their internal coding view.
        evidence["reference_orf"] = reference.to_dict()
        for comparison in evidence["outcomes"]:
            for key in ("baseline", "mutant"):
                if comparison[key] is not None:
                    comparison[key] = replace(comparison[key], transcript=None)
    return dict(
        source="varcode.transcript_model",
        evidence=json.loads(to_json(evidence), object_hook=_plain_record),
    )
