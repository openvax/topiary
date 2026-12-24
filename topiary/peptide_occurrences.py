"""Predict explicitly supplied peptide occurrences without scanning proteins."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from .alleles import canonical_allele_name

from .predictor import from_predictions
from .prediction_batch import predict_with_cache_miss_report
from .ranking import format_allele_set, split_allele_set, prediction_mhc_scope
from .sequence_helpers import peptide_occurrence_flanks
from .wide import PREDICTION_COLUMNS, concat_frames


_RESERVED_OCCURRENCE_COLUMNS = PREDICTION_COLUMNS | {
    "allele",
    "value_unit",
    "measurement_context",
    "predictor_name",
    "offset",
    "prediction_mhc_dependence",
    "prediction_flanks_supplied",
    "prediction_n_flank_limit",
    "prediction_c_flank_limit",
    "candidate_id",
    "candidate_allele",
    "candidate_mhc_class",
}


@dataclass(frozen=True)
class _OccurrenceModelSpec:
    """Validated predictor capabilities and configuration for occurrence scoring."""

    model: Any
    support: dict[str, dict[str, Any]]
    alleles: list[str]
    flank_model: bool
    contextual_predict: Callable[..., Any] | None

    @property
    def flank_dependent(self) -> bool:
        return self.flank_model or self.contextual_predict is not None


def _validate_occurrence_model(model: Any) -> _OccurrenceModelSpec:
    """Validate predictor protocol and return its normalized occurrence spec."""
    if not callable(getattr(model, "predict_dataframe", None)) or not callable(getattr(model, "kind_support", None)):
        raise TypeError("model must expose predict_dataframe and kind_support")
    support = {str(getattr(kind, "value", kind)): spec for kind, spec in model.kind_support().items()}
    if not support or any(
        spec.get("mhc_dependence") not in {"none", "single_allele", "haplotype"}
        for spec in support.values()
    ):
        raise ValueError("Model must declare MHC dependence for every prediction kind")
    alleles = sorted({
        canonical_allele_name(allele)
        for allele in (getattr(model, "alleles", ()) or ())
    })
    if any(spec["mhc_dependence"] != "none" for spec in support.values()) and not alleles:
        raise ValueError("Allele-dependent models require configured alleles")
    from .protein_inputs import protein_scan_flank_lengths

    flank_model = bool(getattr(model, "uses_flanking_sequences", False))
    if callable(getattr(model, "protein_input_flank_lengths", None)):
        flank_model = any(protein_scan_flank_lengths(model) or ())
    contextual_predict = getattr(model, "predict_contextual_peptides_dataframe", None)
    if not callable(contextual_predict):
        contextual_predict = None
    return _OccurrenceModelSpec(
        model=model,
        support=support,
        alleles=alleles,
        flank_model=flank_model,
        contextual_predict=contextual_predict,
    )


def _normalize_occurrence_peptide_inputs(frame):
    """Validate optional ``peptide_input`` records and derive inference identities."""
    if "peptide_input" not in frame:
        return frame, [None] * len(frame), False

    from .cached import coerce_peptide_input
    from .serialization import normalize_python_types

    parsed_peptide_inputs: list[Any] = []
    normalized_input_dicts: list[Any] = []
    derived_identities: list[str] = []
    for peptide, raw_input in zip(frame.peptide.tolist(), frame["peptide_input"].tolist()):
        parsed = (
            coerce_peptide_input(raw_input)
            if raw_input is not None and not (pd.api.types.is_scalar(raw_input) and pd.isna(raw_input))
            else None
        )
        if parsed is not None:
            if parsed.sequence != peptide:
                raise ValueError(
                    f"peptide_input.sequence {parsed.sequence!r} disagrees with peptide {peptide!r}"
                )
            parsed_peptide_inputs.append(parsed)
            normalized_input_dicts.append(normalize_python_types(parsed.to_dict()))
            derived_identities.append(str(parsed.inference_identity_sha256))
        else:
            parsed_peptide_inputs.append(None)
            normalized_input_dicts.append(None)
            derived_identities.append("")
    frame["peptide_input"] = pd.Series(normalized_input_dicts, index=frame.index, dtype=object)
    if "peptide_inference_identity" in frame:
        for existing, expected in zip(frame["peptide_inference_identity"].tolist(), derived_identities):
            if isinstance(existing, str) and existing.strip() and expected and existing.strip() != expected:
                raise ValueError("peptide_inference_identity disagrees with peptide_input")
    frame["peptide_inference_identity"] = derived_identities
    return frame, parsed_peptide_inputs, True


def _prepare_wt_comparators(frame, *, use_flanks, flank_dependent):
    """Validate and derive context columns for explicit ``wt_peptide`` comparators."""
    comparators = frame.loc[frame.wt_peptide.notna()]
    if not comparators.wt_peptide.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("wt_peptide must be a nonempty string or missing")
    prepared = _prepare_occurrence_context(comparators, prefix="wt_")
    for column in prepared:
        if column not in frame:
            frame[column] = None
        frame.loc[prepared.index, column] = prepared[column]
    comparators = frame.loc[comparators.index]
    if use_flanks and flank_dependent and not comparators.empty:
        if any(
            column not in comparators or not comparators[column].map(lambda value: isinstance(value, str)).all()
            for column in ("wt_n_flank", "wt_c_flank")
        ):
            raise ValueError(
                "Flank-dependent comparator prediction requires both flanks or its own source sequence and offset"
            )
    return frame


def _partition_occurrence_indices(frame, *, use_flanks, has_flanks, genotypes, has_peptide_input, model):
    """Group occurrence row indices by sample, flank, genotype, and chemical identity."""
    from .class1_presentation import Class1Presentation

    expression = isinstance(model, Class1Presentation) and "alt_tpm" in frame
    partitions: dict[tuple[Any, ...], list[int]] = {}
    for index, row in frame.iterrows():
        flanks = (row.n_flank, row.c_flank) if use_flanks and has_flanks.iloc[index] else (None, None)
        samples = tuple(
            None if pd.isna(row.get(column)) else row[column]
            for column in ("sample_name", "candidate_sample")
        )
        inference_id = row["peptide_inference_identity"] if has_peptide_input else ""
        tpm = row.alt_tpm if expression and pd.notna(row.alt_tpm) else None
        partitions.setdefault((*samples, tpm, *flanks, genotypes.iloc[index], inference_id), []).append(index)
    return partitions


def _validate_partition_predictions(
    predicted, *, peptides, model_spec: _OccurrenceModelSpec, n_flank, c_flank,
):
    """Validate coverage, MHC scope, and flank compatibility for one predicted partition."""
    support = model_spec.support
    alleles = model_spec.alleles
    if predicted.empty:
        raise ValueError(f"Model returned no prediction for {peptides}")
    if not predicted.peptide.isin(peptides).all():
        raise ValueError("Model returned a different peptide than the requested occurrences")
    if not predicted.kind.isin(support).all():
        raise ValueError("Model returned an undeclared prediction kind")
    predicted["allele"] = predicted.allele.map(
        lambda value: canonical_allele_name(value) if isinstance(value, str) and value.strip() else ""
    )
    for peptide in peptides:
        for kind, spec in support.items():
            rows = predicted[predicted.peptide.eq(peptide) & predicted.kind.eq(kind)]
            dependence = spec["mhc_dependence"]
            expected_alleles = set(alleles) if dependence == "single_allele" else None
            actual = set(rows.allele)
            if rows.empty or (expected_alleles is not None and expected_alleles != actual):
                raise ValueError(f"Model returned no complete {kind} prediction for {peptide}/{','.join(alleles)}")
            if dependence == "none" and actual != {""}:
                raise ValueError(f"Allele-free {kind} output must not name an allele")
            if dependence == "haplotype" and not actual <= set(alleles) | {""}:
                raise ValueError("Haplotype output names an allele outside the configured genotype")
            # Composite and component processing share a kind, never a method.
            identity = ["allele"]
            if kind == "antigen_processing" and "prediction_method_name" in rows:
                identity.append("prediction_method_name")
            if rows.duplicated(identity).any() or (dependence == "haplotype" and len(rows) != 1):
                raise ValueError(f"Conflicting or ambiguous {kind} predictions for {peptide}")
    for column, context in (("n_flank", n_flank), ("c_flank", c_flank)):
        if column not in predicted:
            continue
        reported = predicted[column].dropna()
        if context is None:
            matches = reported.eq("")
        elif model_spec.flank_model:
            matches = reported.map(
                lambda value: isinstance(value, str) and (
                    context.endswith(value) if column == "n_flank" else context.startswith(value)
                )
            )
        else:
            matches = pd.Series(True, index=reported.index)
        if not matches.all():
            raise ValueError("Returned flank context does not match the requested occurrence")


def _predict_occurrence_partition(
    inputs,
    *,
    model_spec: _OccurrenceModelSpec,
    parsed_peptide_inputs,
    n_flank,
    c_flank,
    genotype,
    frame_columns,
):
    """Deduplicate peptides in one partition, invoke the model, validate, and expand back."""
    from mhctools import DeepTAP, ERAMER, peptide_results_dataframe
    from .protein_inputs import predict_precursor_evidence
    from .class1_presentation import Class1Presentation

    unique_rows = inputs.drop_duplicates(subset=["peptide"])
    peptides = unique_rows.peptide.tolist()
    partition_peptide_inputs = [parsed_peptide_inputs[i] for i in unique_rows.index]
    kwargs: dict[str, Any] = (
        {}
        if n_flank is None
        else dict(n_flanks=[n_flank] * len(peptides), c_flanks=[c_flank] * len(peptides))
    )
    if isinstance(model_spec.model, Class1Presentation) and "alt_tpm" in inputs:
        kwargs["alt_tpm"] = [None if pd.isna(x) else x for x in unique_rows.alt_tpm]
    predict = model_spec.contextual_predict or model_spec.model.predict_dataframe
    if any(item is not None for item in partition_peptide_inputs):
        if model_spec.contextual_predict is not None:
            kwargs["peptide_inputs"] = partition_peptide_inputs
            predicted = from_predictions(predict(peptides, **kwargs))
        else:
            query_items = [
                item if item is not None else seq
                for seq, item in zip(peptides, partition_peptide_inputs)
            ]
            predicted = from_predictions(predict(query_items, **kwargs))
    elif kwargs and isinstance(model_spec.model, (DeepTAP, ERAMER)):
        predicted = from_predictions(peptide_results_dataframe(
            predict_precursor_evidence(model_spec.model, peptides, **kwargs)))
    else:
        predicted = from_predictions(predict(peptides, **kwargs))

    _validate_partition_predictions(
        predicted,
        peptides=peptides,
        model_spec=model_spec,
        n_flank=n_flank,
        c_flank=c_flank,
    )
    predicted["prediction_mhc_dependence"] = predicted.kind.map(
        lambda kind: model_spec.support[kind]["mhc_dependence"]
    )
    predicted["prediction_flanks_supplied"] = n_flank is not None
    if "allele_set" in predicted:
        reported = predicted.loc[predicted.prediction_mhc_dependence.eq("haplotype"), "allele_set"]
        if any(
            value and value != format_allele_set(model_spec.alleles)
            for value in reported.map(
                lambda value: "" if pd.isna(value) else format_allele_set(
                    canonical_allele_name(name) for name in split_allele_set(value)
                )
            )
        ):
            raise ValueError("Returned haplotype allele_set differs from the configured model")
    predicted["allele_set"] = np.where(
        predicted.prediction_mhc_dependence.eq("haplotype"),
        format_allele_set(model_spec.alleles),
        genotype,
    )
    # Input context is authoritative; prediction values remain model-owned.
    payload = predicted.drop(
        columns=[column for column in frame_columns if column != "peptide"]
        + ["source_sequence_name", "peptide_offset", "sample_name"],
        errors="ignore",
    )
    if "allele_set" in frame_columns:
        payload["allele_set"] = predicted.allele_set
    context = inputs.drop(columns=["allele_set"], errors="ignore")
    return context.merge(payload, on="peptide", how="left", validate="many_to_many")


def _assemble_occurrence_output(
    expanded, frame, identity_columns, *, model, use_flanks, predict_wt,
):
    """Concatenate predicted partitions in original occurrence order and attach comparators."""
    output = concat_frames(expanded)
    positions = pd.MultiIndex.from_frame(frame[identity_columns]).get_indexer(
        pd.MultiIndex.from_frame(output[identity_columns])
    )
    order = np.argsort(positions, kind="stable")
    output = output.iloc[order].reset_index(drop=True)
    if "source_sequence_name" not in output:
        output["source_sequence_name"] = output.prediction_id
    if "sample_name" not in output:
        output["sample_name"] = ""
    if predict_wt:
        output = _attach_comparators(output, frame, positions[order], model, use_flanks)
    return output


def predict_peptide_occurrences(occurrences, model, *, use_flanks=True, predict_wt=False, on_miss=None):
    """Score exact peptide occurrences with one configured mhctools model.

    Parameters
    ----------
    occurrences : pandas.DataFrame or iterable of mappings
        Nonempty string ``prediction_id`` and ``peptide`` identify each row
        together with ``peptide_offset`` and any supplied ``sample_name`` /
        ``candidate_sample``. This compound identity must be unique; an ID may
        name several peptide windows in one source.
        Optional ``peptide_offset`` is a nonnegative source coordinate; absent
        coordinates remain unknown. A nonempty ``source_sequence`` plus an
        offset must contain the exact peptide and derives either missing flank.
        Explicit ``n_flank`` and ``c_flank`` strings remain unchanged but must
        agree with that source window; an empty string states a known terminus.
        Class1Presentation uses optional numeric ``alt_tpm`` per occurrence.
        Other non-prediction columns (source IDs, genes, RNA evidence, etc.)
        survive unchanged.
        Prediction columns and allele-specific ``candidate_id`` /
        ``candidate_allele`` / ``candidate_mhc_class`` are refused: keep historical measurements in their
        original table and use :func:`rescore_candidates` for additive features.
        A supplied ``allele_set`` must match a haplotype model's configuration.
    model : mhctools predictor
        Configured model exposing ``predict_dataframe`` and ``kind_support``.
        Its alleles define the requested prediction scope. Every declared kind
        must cover every input, including every configured allele for per-allele
        kinds. Unsupported inputs, missing coverage and ambiguous outputs raise.
    use_flanks : bool
        Forward known flanks through mhctools' flank-aware API. Models declaring
        ``uses_flanking_sequences`` require both flanks unless False explicitly
        requests peptide-only inference. Original context is retained either way.
    predict_wt : bool
        Also score supplied ``wt_peptide`` comparators. Their missing flanks can
        be derived from their own ``wt_source_sequence`` and
        ``wt_peptide_offset``; otherwise supply ``wt_n_flank`` / ``wt_c_flank``.
        Missing comparators keep missing scores. No baseline, coordinate
        correspondence or context is inferred from the primary peptide.
    on_miss : callable, optional
        Explicitly report and skip cache coverage failures, using
        :func:`predict_with_cache_miss_report`. The report's source name is the
        occurrence ID, with peptide, offset and supplied sample keys identifying
        the window. Other errors still raise; partial results emit a warning.

    Returns
    -------
    pandas.DataFrame
        Topiary long-form predictions in occurrence order, with model/version,
        ``prediction_mhc_dependence``, ``prediction_flanks_supplied`` and genotype
        scope. Equal inputs within a sample/flank/genotype partition are inferred
        once and expanded back to all occurrences; biological support is never
        summed. Empty input calls no model and returns an empty prediction frame.
        No sliding windows, additional peptide sequences or source candidates
        are created. Model errors propagate; input tables are never mutated.
    """
    from .historical import HistoricalPredictor
    if isinstance(model, HistoricalPredictor):
        raise TypeError("HistoricalPredictor is a sparse source; use lookup_occurrences or rescore_candidates")
    if not isinstance(use_flanks, bool) or not isinstance(predict_wt, bool):
        raise TypeError("use_flanks and predict_wt must be explicit booleans")
    if on_miss is not None and not callable(on_miss):
        raise TypeError("on_miss must be callable or None")
    frame = pd.DataFrame(occurrences).copy().reset_index(drop=True)
    if not frame.columns.is_unique:
        raise ValueError("Occurrence columns must be unique")
    if frame.empty:
        return from_predictions([], extra_columns={column: [] for column in frame})
    for column in ("prediction_id", "peptide"):
        if column not in frame or not frame[column].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"Occurrences require nonempty string {column}")
    reserved = _RESERVED_OCCURRENCE_COLUMNS & set(frame)
    if reserved:
        raise ValueError(f"Occurrence input contains prediction columns: {sorted(reserved)}")

    model_spec = _validate_occurrence_model(model)
    frame = _prepare_occurrence_context(frame)
    frame, parsed_peptide_inputs, has_peptide_input = _normalize_occurrence_peptide_inputs(frame)

    identity_columns = ["prediction_id", "peptide", "peptide_offset"] + [
        column for column in ("sample_name", "candidate_sample") if column in frame
    ]
    if has_peptide_input:
        identity_columns.append("peptide_inference_identity")
    if frame.duplicated(identity_columns).any():
        raise ValueError("Occurrence identity must be unique by prediction_id, peptide, peptide_offset and sample")
    if "peptide_length" in frame and not frame.peptide_length.eq(frame.peptide.str.len()).all():
        raise ValueError("peptide_length disagrees with peptide")

    has_flanks = (
        frame.n_flank.map(lambda value: isinstance(value, str))
        & frame.c_flank.map(lambda value: isinstance(value, str))
    )
    if use_flanks and model_spec.flank_dependent and not has_flanks.all():
        raise ValueError("Flank-dependent prediction requires both flanks; set use_flanks=False explicitly")
    if predict_wt and "wt_peptide" in frame:
        frame = _prepare_wt_comparators(
            frame, use_flanks=use_flanks, flank_dependent=model_spec.flank_dependent,
        )

    genotypes = frame.get("allele_set", pd.Series(None, index=frame.index, dtype=object)).map(
        lambda value: "" if pd.isna(value) else format_allele_set(
            canonical_allele_name(name) for name in split_allele_set(value)
        )
    )
    if any(spec["mhc_dependence"] == "haplotype" for spec in model_spec.support.values()):
        if any(genotype and genotype != format_allele_set(model_spec.alleles) for genotype in genotypes):
            raise ValueError("Haplotype occurrence allele_set must match the configured model")

    if on_miss is not None:
        def report_miss(report):
            row = frame.iloc[int(report["source_sequence_name"])]
            identity = {column: None if pd.isna(row[column]) else row[column] for column in identity_columns}
            on_miss(dict(report, **identity, source_sequence_name=row.prediction_id))

        reported = predict_with_cache_miss_report(
            lambda inputs: predict_peptide_occurrences(
                frame.iloc[[int(index) for index in inputs]], model,
                use_flanks=use_flanks, predict_wt=predict_wt,
            ),
            {str(index): peptide for index, peptide in frame.peptide.items()},
            on_miss=report_miss,
            context=dict(
                stage="occurrence",
                prediction_method_name=str(
                    getattr(model, "prediction_method_name", getattr(model, "predictor_name", type(model).__name__))
                ),
                predictor_version=str(getattr(model, "predictor_version", "")),
                configured_alleles=model_spec.alleles,
                use_flanks=use_flanks,
            ),
        )
        return reported if not reported.empty else predict_peptide_occurrences(frame.iloc[:0], model)

    partitions = _partition_occurrence_indices(
        frame,
        use_flanks=use_flanks,
        has_flanks=has_flanks,
        genotypes=genotypes,
        has_peptide_input=has_peptide_input,
        model=model,
    )
    expanded = [
        _predict_occurrence_partition(
            frame.iloc[indices],
            model_spec=model_spec,
            parsed_peptide_inputs=parsed_peptide_inputs,
            n_flank=n_flank,
            c_flank=c_flank,
            genotype=genotype,
            frame_columns=frame.columns,
        )
        for (*_, n_flank, c_flank, genotype, _inference_id), indices in partitions.items()
    ]
    return _assemble_occurrence_output(
        expanded,
        frame,
        identity_columns,
        model=model,
        use_flanks=use_flanks,
        predict_wt=predict_wt,
    )


def _attach_comparators(output, occurrences, positions, model, use_flanks):
    """Plumbing for the explicit comparator pass of predict_peptide_occurrences."""
    present = occurrences.get("wt_peptide", pd.Series(None, index=occurrences.index, dtype=object)).map(
        lambda value: isinstance(value, str) and bool(value))
    fields = ("value", "score", "affinity", "percentile_rank", "prediction_method_name", "predictor_version")
    if not present.any():
        for field in fields:
            output["wt_" + field] = np.nan
        return output
    comparators = occurrences.loc[present].copy()
    # Comparator sequence/offset need not match the primary occurrence. Use
    # its original row position for this private pass, retaining public IDs.
    comparators["prediction_id"] = comparators.index.astype(str)
    comparators["peptide"] = comparators.wt_peptide
    comparators = comparators.drop(columns=["peptide_length", "alt_tpm"], errors="ignore")
    for column in ("n_flank", "c_flank", "peptide_offset"):
        comparators[column] = comparators.get("wt_" + column)
    if "wt_source_sequence" in comparators:
        comparators["source_sequence"] = comparators.wt_source_sequence
    else:
        comparators = comparators.drop(columns="source_sequence", errors="ignore")
    comparators = comparators.drop(columns=[column for column in comparators if column.startswith("wt_")])
    scores = predict_peptide_occurrences(comparators, model, use_flanks=use_flanks)
    # A haplotype's deconvolved presenter may change for the comparator. Its
    # score still describes the same configured genotype, not that one allele.
    def key(identity, row):
        return (identity, row.kind, getattr(row, "prediction_method_name", ""), prediction_mhc_scope(
            row.allele, dependence=row.prediction_mhc_dependence, allele_set=row.allele_set))
    by_scope = {key(row.prediction_id, row): row for row in scores.itertuples(index=False)}
    matches = [by_scope.get(key(str(position), row))
               for position, row in zip(positions, output.itertuples(index=False))]
    for field in fields:
        output["wt_" + field] = [getattr(row, field, np.nan) for row in matches]
    return output


def _prepare_occurrence_context(frame, prefix=""):
    """Validate and complete one occurrence-context column family."""
    frame = frame.copy()
    peptide_column = prefix + "peptide"
    offset_column = prefix + "peptide_offset"
    source_column = prefix + "source_sequence"
    flank_columns = (prefix + "n_flank", prefix + "c_flank")
    for column in flank_columns:
        if column not in frame:
            frame[column] = None
        if not frame[column].map(lambda value: isinstance(value, str) or
                                 (pd.api.types.is_scalar(value) and pd.isna(value))).all():
            raise ValueError(f"{column} must contain strings or missing values")
    if offset_column not in frame:
        frame[offset_column] = pd.array([None] * len(frame), dtype="Int64")
    offsets = frame[offset_column].dropna()
    if not offsets.map(lambda value: not isinstance(value, (bool, np.bool_))
                       and isinstance(value, (int, float, np.integer, np.floating))
                       and np.isfinite(value) and value >= 0 and value == int(value)).all():
        raise ValueError(f"{offset_column} must be a nonnegative integer or missing")
    if source_column not in frame:
        return frame
    if not frame[source_column].map(lambda value: isinstance(value, str) or
                                    (pd.api.types.is_scalar(value) and pd.isna(value))).all():
        raise ValueError(f"{source_column} must contain strings or missing values")
    for index, row in frame.iterrows():
        source = row[source_column]
        offset = row[offset_column]
        if not isinstance(source, str) or not source or pd.isna(offset):
            continue
        try:
            derived = peptide_occurrence_flanks(source, row[peptide_column], int(offset))
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{prefix or 'primary '}peptide does not match its source sequence and offset") from error
        for side, column, actual in zip(("N", "C"), flank_columns, derived):
            stated = row[column]
            if pd.isna(stated):
                frame.at[index, column] = actual
                continue
            agrees = actual == "" if stated == "" else (
                actual.endswith(stated) if side == "N" else actual.startswith(stated))
            if not agrees:
                raise ValueError(f"{column} disagrees with {source_column} at {offset_column}")
    return frame
