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
    flank_limits: tuple[int | None, int | None] | None = None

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
    flank_limits = None
    if callable(getattr(model, "protein_input_flank_lengths", None)) or callable(
        getattr(model, "protein_flank_lengths", None)
    ):
        flank_limits = protein_scan_flank_lengths(model)
        if flank_limits is not None:
            flank_model = any(flank_limits)
    contextual_predict = getattr(model, "predict_contextual_peptides_dataframe", None)
    if not callable(contextual_predict):
        contextual_predict = None
    return _OccurrenceModelSpec(
        model=model,
        support=support,
        alleles=alleles,
        flank_model=flank_model,
        contextual_predict=contextual_predict,
        flank_limits=flank_limits,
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


def _iter_panel_leaf_steps(model):
    """Yield leaf predictors inside a ``mhctools.Panel`` in declaration order."""
    from mhctools import Panel

    if isinstance(model, Panel):
        if not model.steps:
            raise ValueError("Panel must contain at least one predictor step")
        for _, step in model.steps:
            yield from _iter_panel_leaf_steps(step)
    else:
        yield model


def _partition_occurrence_batches(
    frame, *, use_flanks, has_flanks, genotypes, has_peptide_input, model_spec: _OccurrenceModelSpec,
):
    """Group occurrences into conflict-free batched inference rounds (#826, #982).

    Partitions first by batch-incompatible keys ``(sample_name,
    candidate_sample, has_flank_flag, genotype)``, ignores flanks for
    flank-blind models, deduplicates identical
    ``(peptide, n_flank, c_flank, alt_tpm, inference_id)`` contexts within each
    partition, and packs distinct peptides into the same batched model call.
    """
    import mhctools
    from .class1_presentation import Class1Presentation

    model = model_spec.model
    presentation_types = tuple(
        cls
        for cls in (Class1Presentation, getattr(mhctools, "Class1Presentation", None))
        if isinstance(cls, type)
    )
    expression = isinstance(model, presentation_types) and "alt_tpm" in frame
    has_sample = "sample_name" in frame
    has_cand_sample = "candidate_sample" in frame
    flank_dep = model_spec.flank_dependent

    # outer_key -> {context_key -> [row_indices]}
    outer_groups: dict[tuple[Any, ...], dict[tuple[Any, ...], list[int]]] = {}
    peptides_col = frame["peptide"].tolist()
    n_flanks_col = frame["n_flank"].tolist()
    c_flanks_col = frame["c_flank"].tolist()
    has_flanks_col = has_flanks.tolist()
    genotypes_col = genotypes.tolist()
    sample_col = frame["sample_name"].tolist() if has_sample else [None] * len(frame)
    cand_sample_col = frame["candidate_sample"].tolist() if has_cand_sample else [None] * len(frame)
    inf_col = frame["peptide_inference_identity"].tolist() if has_peptide_input else [""] * len(frame)
    tpm_col = frame["alt_tpm"].tolist() if expression else [None] * len(frame)

    for index in range(len(frame)):
        flank_flag = bool(use_flanks and flank_dep and has_flanks_col[index])
        nf = n_flanks_col[index] if flank_flag else None
        cf = c_flanks_col[index] if flank_flag else None
        s1 = None if (sample_col[index] is None or pd.isna(sample_col[index])) else sample_col[index]
        s2 = None if (cand_sample_col[index] is None or pd.isna(cand_sample_col[index])) else cand_sample_col[index]
        raw_tpm = tpm_col[index]
        tpm_key = None if (not expression or raw_tpm is None or pd.isna(raw_tpm)) else float(raw_tpm)
        outer_key = (s1, s2, flank_flag, genotypes_col[index])
        context_key = (peptides_col[index], nf, cf, tpm_key, inf_col[index])
        outer_groups.setdefault(outer_key, {}).setdefault(context_key, []).append(index)

    batches: list[tuple[bool, str, list[int], list[int]]] = []
    for (_s1, _s2, flank_flag, genotype), context_map in outer_groups.items():
        # Greedy conflict-free round packing: each round contains at most one
        # context per distinct peptide string.
        rounds_unique: list[list[int]] = []
        rounds_all: list[list[int]] = []
        peptide_next_round: dict[str, int] = {}
        for context_key, row_indices in context_map.items():
            peptide = context_key[0]
            round_idx = peptide_next_round.get(peptide, 0)
            peptide_next_round[peptide] = round_idx + 1
            if round_idx == len(rounds_unique):
                rounds_unique.append([])
                rounds_all.append([])
            rounds_unique[round_idx].append(row_indices[0])
            rounds_all[round_idx].extend(row_indices)
        for unique_indices, all_indices in zip(rounds_unique, rounds_all, strict=True):
            batches.append((flank_flag, genotype, unique_indices, all_indices))
    return batches


def _validate_partition_predictions(
    predicted, *, peptides, model_spec: _OccurrenceModelSpec, flank_contexts,
):
    """Validate coverage, MHC scope, and per-peptide flank compatibility for one batch."""
    from .protein_predictions import MULTI_METHOD_OCCURRENCE_KINDS

    support = model_spec.support
    alleles = model_spec.alleles
    if predicted.empty:
        raise ValueError(f"Model returned no prediction for {peptides}")
    peptide_set = set(peptides)
    if not predicted["peptide"].isin(peptide_set).all():
        raise ValueError("Model returned a different peptide than the requested occurrences")
    if not predicted["kind"].isin(support).all():
        raise ValueError("Model returned an undeclared prediction kind")

    uniq_alleles = pd.unique(predicted["allele"].to_numpy(copy=False))
    allele_map = {
        value: (canonical_allele_name(value) if isinstance(value, str) and value.strip() else "")
        for value in uniq_alleles
    }
    predicted["allele"] = predicted["allele"].map(allele_map).fillna("")

    allele_set = set(alleles)
    n_peptides = len(peptide_set)
    n_alleles = len(allele_set)
    has_method_col = "prediction_method_name" in predicted.columns

    # Vectorized per-kind coverage & duplicate checks instead of O(N_peptides) groupby (#982).
    for kind, spec in support.items():
        k_rows = predicted.loc[predicted["kind"].eq(kind)]
        dependence = spec["mhc_dependence"]
        if k_rows.empty:
            raise ValueError(
                f"Model returned no complete {kind} prediction for {peptides[0]}/{','.join(alleles)}"
            )
        if dependence == "none":
            if not k_rows["allele"].eq("").all():
                raise ValueError(f"Allele-free {kind} output must not name an allele")
            if k_rows["peptide"].nunique() != n_peptides:
                present_peps = set(k_rows["peptide"].unique())
                missing_pep = next(p for p in peptides if p not in present_peps)
                raise ValueError(
                    f"Model returned no complete {kind} prediction for {missing_pep}/{','.join(alleles)}"
                )
        elif dependence == "haplotype":
            if not k_rows["allele"].isin(allele_set | {""}).all():
                raise ValueError("Haplotype output names an allele outside the configured genotype")
            if k_rows["peptide"].nunique() != n_peptides:
                present_peps = set(k_rows["peptide"].unique())
                missing_pep = next(p for p in peptides if p not in present_peps)
                raise ValueError(
                    f"Model returned no complete {kind} prediction for {missing_pep}/{','.join(alleles)}"
                )
            if len(k_rows) != n_peptides:
                dup_pep = k_rows.loc[k_rows["peptide"].duplicated(keep=False), "peptide"].iloc[0]
                raise ValueError(f"Conflicting or ambiguous {kind} predictions for {dup_pep}")
        else:
            # single_allele
            if not k_rows["allele"].isin(allele_set).all():
                bad_pep = k_rows.loc[~k_rows["allele"].isin(allele_set), "peptide"].iloc[0]
                raise ValueError(
                    f"Model returned no complete {kind} prediction for {bad_pep}/{','.join(alleles)}"
                )

        dup_cols = ["peptide", "allele"]
        if kind in MULTI_METHOD_OCCURRENCE_KINDS and has_method_col:
            dup_cols.append("prediction_method_name")
        if k_rows.duplicated(subset=dup_cols).any():
            dup_pep = k_rows.loc[k_rows.duplicated(subset=dup_cols, keep=False), "peptide"].iloc[0]
            raise ValueError(f"Conflicting or ambiguous {kind} predictions for {dup_pep}")

        if dependence == "single_allele":
            if kind in MULTI_METHOD_OCCURRENCE_KINDS and has_method_col:
                n_pairs = len(k_rows.drop_duplicates(subset=["peptide", "allele"]))
            else:
                n_pairs = len(k_rows)
            if n_pairs != n_peptides * n_alleles:
                counts_by_pep = k_rows.groupby("peptide", sort=False)["allele"].nunique()
                missing_pep = next(
                    p for p in peptides if int(counts_by_pep.get(p, 0)) != n_alleles
                )
                raise ValueError(
                    f"Model returned no complete {kind} prediction for {missing_pep}/{','.join(alleles)}"
                )

    for side_idx, column in enumerate(("n_flank", "c_flank")):
        if column not in predicted:
            continue
        reported_col = predicted[column]
        not_null = reported_col.notna()
        if not not_null.any():
            continue
        peps_nonnull = predicted.loc[not_null, "peptide"].tolist()
        vals_nonnull = reported_col.loc[not_null].tolist()
        if flank_contexts is None:
            if any(val != "" for val in vals_nonnull):
                raise ValueError("Returned flank context does not match the requested occurrence")
        elif model_spec.flank_model:
            side_limit = (
                model_spec.flank_limits[side_idx]
                if model_spec.flank_limits is not None
                else None
            )
            supplied_col = (
                predicted.loc[not_null, "prediction_flanks_supplied"].tolist()
                if "prediction_flanks_supplied" in predicted.columns
                else [False] * len(peps_nonnull)
            )
            for pep, val, row_supplied in zip(
                peps_nonnull, vals_nonnull, supplied_col, strict=True
            ):
                expected = flank_contexts[pep][side_idx]
                flanks_claimed = isinstance(row_supplied, (bool, np.bool_)) and bool(row_supplied)
                if expected and val == "" and flanks_claimed and (side_limit is None or side_limit > 0):
                    raise ValueError("Returned flank context does not match the requested occurrence")
                ok = isinstance(val, str) and (
                    expected.endswith(val) if side_idx == 0 else expected.startswith(val)
                )
                if not ok:
                    raise ValueError("Returned flank context does not match the requested occurrence")


def _predict_occurrence_partition(
    inputs,
    *,
    unique_rows,
    model_spec: _OccurrenceModelSpec,
    parsed_peptide_inputs,
    has_flank_flag: bool,
    genotype,
    frame_columns,
):
    """Invoke the model once for one conflict-free batch, validate, and expand back."""
    import mhctools
    from mhctools import DeepTAP, ERAMER, peptide_results_dataframe
    from .protein_inputs import predict_precursor_evidence
    from .class1_presentation import Class1Presentation

    presentation_types = tuple(
        cls
        for cls in (Class1Presentation, getattr(mhctools, "Class1Presentation", None))
        if isinstance(cls, type)
    )

    peptides = unique_rows.peptide.tolist()
    partition_peptide_inputs = [parsed_peptide_inputs[i] for i in unique_rows.index]
    if has_flank_flag:
        n_flanks = unique_rows.n_flank.tolist()
        c_flanks = unique_rows.c_flank.tolist()
        kwargs: dict[str, Any] = dict(n_flanks=n_flanks, c_flanks=c_flanks)
        flank_contexts: dict[str, tuple[str, str]] | None = dict(
            zip(peptides, zip(n_flanks, c_flanks, strict=True), strict=True)
        )
    else:
        kwargs = {}
        flank_contexts = None
    if isinstance(model_spec.model, presentation_types) and "alt_tpm" in unique_rows:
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
        flank_contexts=flank_contexts,
    )
    predicted["prediction_mhc_dependence"] = predicted.kind.map(
        lambda kind: model_spec.support[kind]["mhc_dependence"]
    )
    predicted["prediction_flanks_supplied"] = has_flank_flag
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


def _validate_and_prepare_occurrence_frame(
    occurrences,
    *,
    use_flanks: bool,
    predict_wt: bool,
    any_flank_dependent: bool,
):
    """Validate and normalize occurrence input columns once per call (shared across Panel steps, #982)."""
    frame = pd.DataFrame(occurrences).copy().reset_index(drop=True)
    if not frame.columns.is_unique:
        raise ValueError("Occurrence columns must be unique")
    if frame.empty:
        return frame, [], False, [], pd.Series([], dtype=bool), pd.Series([], dtype=object)
    for column in ("prediction_id", "peptide"):
        if column not in frame or not frame[column].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"Occurrences require nonempty string {column}")
    reserved = _RESERVED_OCCURRENCE_COLUMNS & set(frame)
    if reserved:
        raise ValueError(f"Occurrence input contains prediction columns: {sorted(reserved)}")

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
    if use_flanks and any_flank_dependent and not has_flanks.all():
        raise ValueError("Flank-dependent prediction requires both flanks; set use_flanks=False explicitly")
    if predict_wt and "wt_peptide" in frame:
        frame = _prepare_wt_comparators(
            frame, use_flanks=use_flanks, flank_dependent=any_flank_dependent,
        )

    if "allele_set" in frame.columns:
        uniq_asets = pd.unique(frame["allele_set"].to_numpy(copy=False))
        aset_map = {
            value: (
                "" if pd.isna(value) else format_allele_set(
                    canonical_allele_name(name) for name in split_allele_set(value)
                )
            )
            for value in uniq_asets
        }
        genotypes = frame["allele_set"].map(aset_map).fillna("")
    else:
        genotypes = pd.Series("", index=frame.index, dtype=object)

    return frame, parsed_peptide_inputs, has_peptide_input, identity_columns, has_flanks, genotypes


def _predict_validated_occurrences(
    frame,
    model_spec: _OccurrenceModelSpec,
    *,
    parsed_peptide_inputs,
    has_peptide_input: bool,
    identity_columns: list[str],
    has_flanks: pd.Series,
    genotypes: pd.Series,
    use_flanks: bool,
    predict_wt: bool,
    on_miss=None,
):
    """Execute one leaf model over an already-validated occurrence frame."""
    model = model_spec.model
    if any(spec["mhc_dependence"] == "haplotype" for spec in model_spec.support.values()):
        expected_aset = format_allele_set(model_spec.alleles)
        if any(genotype and genotype != expected_aset for genotype in pd.unique(genotypes.to_numpy(copy=False))):
            raise ValueError("Haplotype occurrence allele_set must match the configured model")

    if on_miss is not None:
        def report_miss(report):
            row = frame.iloc[int(report["source_sequence_name"])]
            identity = {column: None if pd.isna(row[column]) else row[column] for column in identity_columns}
            on_miss(dict(report, **identity, source_sequence_name=row.prediction_id))

        reported = predict_with_cache_miss_report(
            lambda inputs: _predict_validated_occurrences(
                frame.iloc[[int(index) for index in inputs]].reset_index(drop=True),
                model_spec,
                parsed_peptide_inputs=[parsed_peptide_inputs[int(index)] for index in inputs],
                has_peptide_input=has_peptide_input,
                identity_columns=identity_columns,
                has_flanks=has_flanks.iloc[[int(index) for index in inputs]].reset_index(drop=True),
                genotypes=genotypes.iloc[[int(index) for index in inputs]].reset_index(drop=True),
                use_flanks=use_flanks,
                predict_wt=predict_wt,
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
        return reported if not reported.empty else from_predictions([], extra_columns={column: [] for column in frame})

    batches = _partition_occurrence_batches(
        frame,
        use_flanks=use_flanks,
        has_flanks=has_flanks,
        genotypes=genotypes,
        has_peptide_input=has_peptide_input,
        model_spec=model_spec,
    )
    expanded = [
        _predict_occurrence_partition(
            frame.iloc[all_indices],
            unique_rows=frame.iloc[unique_indices],
            model_spec=model_spec,
            parsed_peptide_inputs=parsed_peptide_inputs,
            has_flank_flag=has_flank_flag,
            genotype=genotype,
            frame_columns=frame.columns,
        )
        for has_flank_flag, genotype, unique_indices, all_indices in batches
    ]
    return _assemble_occurrence_output(
        expanded,
        frame,
        identity_columns,
        model=model,
        use_flanks=use_flanks,
        predict_wt=predict_wt,
    )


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
    from mhctools import Panel
    from .historical import HistoricalPredictor
    if isinstance(model, HistoricalPredictor):
        raise TypeError("HistoricalPredictor is a sparse source; use lookup_occurrences or rescore_candidates")
    if not isinstance(use_flanks, bool) or not isinstance(predict_wt, bool):
        raise TypeError("use_flanks and predict_wt must be explicit booleans")
    if on_miss is not None and not callable(on_miss):
        raise TypeError("on_miss must be callable or None")
    if isinstance(model, Panel):
        leaf_steps = list(_iter_panel_leaf_steps(model))
        # Validate every leaf step once upfront before preparing the frame (#826, #982).
        step_specs: list[_OccurrenceModelSpec] = []
        for step in leaf_steps:
            if isinstance(step, HistoricalPredictor):
                raise TypeError("HistoricalPredictor is a sparse source; use lookup_occurrences or rescore_candidates")
            step_specs.append(_validate_occurrence_model(step))
        (
            frame,
            parsed_peptide_inputs,
            has_peptide_input,
            identity_columns,
            has_flanks,
            genotypes,
        ) = _validate_and_prepare_occurrence_frame(
            occurrences,
            use_flanks=use_flanks,
            predict_wt=predict_wt,
            any_flank_dependent=any(spec.flank_dependent for spec in step_specs),
        )
        if frame.empty:
            return from_predictions([], extra_columns={column: [] for column in frame})
        step_frames = [
            _predict_validated_occurrences(
                frame,
                spec,
                parsed_peptide_inputs=parsed_peptide_inputs,
                has_peptide_input=has_peptide_input,
                identity_columns=identity_columns,
                has_flanks=has_flanks,
                genotypes=genotypes,
                use_flanks=use_flanks,
                predict_wt=predict_wt,
                on_miss=on_miss,
            )
            for spec in step_specs
        ]
        non_empty = [sf for sf in step_frames if not sf.empty]
        if not non_empty:
            return step_frames[0]
        combined = concat_frames(non_empty)
        # Restore stable occurrence order across panel steps.
        if all(col in frame and col in combined for col in identity_columns):
            positions = pd.MultiIndex.from_frame(frame[identity_columns]).get_indexer(
                pd.MultiIndex.from_frame(combined[identity_columns])
            )
            if (positions >= 0).all():
                order = np.argsort(positions, kind="stable")
                combined = combined.iloc[order].reset_index(drop=True)
        return combined

    model_spec = _validate_occurrence_model(model)
    (
        frame,
        parsed_peptide_inputs,
        has_peptide_input,
        identity_columns,
        has_flanks,
        genotypes,
    ) = _validate_and_prepare_occurrence_frame(
        occurrences,
        use_flanks=use_flanks,
        predict_wt=predict_wt,
        any_flank_dependent=model_spec.flank_dependent,
    )
    if frame.empty:
        return from_predictions([], extra_columns={column: [] for column in frame})
    return _predict_validated_occurrences(
        frame,
        model_spec,
        parsed_peptide_inputs=parsed_peptide_inputs,
        has_peptide_input=has_peptide_input,
        identity_columns=identity_columns,
        has_flanks=has_flanks,
        genotypes=genotypes,
        use_flanks=use_flanks,
        predict_wt=predict_wt,
        on_miss=on_miss,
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
    comparators = comparators.drop(
        columns=["peptide_length", "alt_tpm", "peptide_input", "peptide_inference_identity"],
        errors="ignore",
    )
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
    sources_col = frame[source_column].tolist()
    offsets_col = frame[offset_column].tolist()
    peptides_col = frame[peptide_column].tolist()
    n_flanks_col = frame[flank_columns[0]].tolist()
    c_flanks_col = frame[flank_columns[1]].tolist()
    changed_n = False
    changed_c = False
    for idx, (source, offset, pep) in enumerate(zip(sources_col, offsets_col, peptides_col, strict=True)):
        if not isinstance(source, str) or not source or pd.isna(offset):
            continue
        try:
            actual_n, actual_c = peptide_occurrence_flanks(source, pep, int(offset))
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{prefix or 'primary '}peptide does not match its source sequence and offset") from error
        stated_n = n_flanks_col[idx]
        if pd.isna(stated_n):
            n_flanks_col[idx] = actual_n
            changed_n = True
        else:
            agrees_n = actual_n == "" if stated_n == "" else actual_n.endswith(stated_n)
            if not agrees_n:
                raise ValueError(f"{flank_columns[0]} disagrees with {source_column} at {offset_column}")
        stated_c = c_flanks_col[idx]
        if pd.isna(stated_c):
            c_flanks_col[idx] = actual_c
            changed_c = True
        else:
            agrees_c = actual_c == "" if stated_c == "" else actual_c.startswith(stated_c)
            if not agrees_c:
                raise ValueError(f"{flank_columns[1]} disagrees with {source_column} at {offset_column}")
    if changed_n:
        frame[flank_columns[0]] = n_flanks_col
    if changed_c:
        frame[flank_columns[1]] = c_flanks_col
    return frame
