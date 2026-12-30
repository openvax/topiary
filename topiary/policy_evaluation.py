"""Occurrence-level policy evaluation with retained evidence and replay context."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any

import numpy as np
import pandas as pd

from .ranking import EvalContext, as_dsl_node, is_stated
from .ranking.apply import evaluate_filter
from .ranking.nodes import _PeptideAlleleLookup, _peptide_keys
from .result import TopiaryResult
from .selection_policy import SelectionPolicy
from .serialization import normalize_python_types
from .criterion_evaluation import evaluate_selection_criteria


_DECISION_COLUMNS = ["occurrence_id", "evidence_rows", "supporting_rows", "filter_value",
                     "filter_retained", "raw_score", "score", "eligible", "reason"]
_PRESERVED_IDENTITY_COLUMNS = (
    "candidate_id", "candidate_mhc_class", "candidate_sample",
    "source_observation_id", "source_label",
)


_NA_KEY = object()
_UNSET = object()


def _json_value(value):
    if value is None or value is pd.NA:
        return None
    vtype = type(value)
    if vtype is str or vtype is int or vtype is bool:
        return value
    if vtype is float:
        return None if math.isnan(value) else value
    if vtype is list:
        return [_json_value(item) for item in value]
    if vtype is dict:
        return {key: _json_value(item) for key, item in value.items()}
    value = normalize_python_types(value)
    if isinstance(value, Mapping):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return None if value is None or pd.isna(value) else value


def _key(values):
    return json.dumps(_json_value(values), sort_keys=True, separators=(",", ":"), allow_nan=False)


def _scalar_is_na(value) -> bool:
    if value is None or value is pd.NA:
        return True
    if type(value) is float:
        return math.isnan(value)
    if isinstance(value, (str, int, bool)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _tuple_part(value):
    """Hashable lookup component matching pandas NA equality without JSON serialization."""
    if _scalar_is_na(value):
        return _NA_KEY
    vtype = type(value)
    if vtype is str or vtype is int or vtype is float or vtype is bool:
        return (vtype, value)
    norm = normalize_python_types(value)
    if isinstance(norm, (list, dict)):
        return ("json", json.dumps(norm, sort_keys=True, separators=(",", ":"), allow_nan=False))
    return (type(norm), norm)


def _unique_group_value(arr, local_indices: list[int], column: str):
    """Return the single distinct value across *local_indices*, raising on conflicts (#827)."""
    if not local_indices:
        return None
    has_na = False
    first_na = None
    first_val = _UNSET
    for idx in local_indices:
        val = arr[idx]
        if _scalar_is_na(val):
            if first_val is not _UNSET:
                raise ValueError(
                    f"Occurrence group collapses distinct {column}; include it in group_keys"
                )
            if not has_na:
                has_na = True
                first_na = val
        else:
            if has_na:
                raise ValueError(
                    f"Occurrence group collapses distinct {column}; include it in group_keys"
                )
            if first_val is _UNSET:
                first_val = val
            elif val != first_val:
                raise ValueError(
                    f"Occurrence group collapses distinct {column}; include it in group_keys"
                )
    return first_na if first_val is _UNSET else first_val


def describe_evaluation_context(context):
    """Materialize a DSL runtime context for portable occurrence replay.

    Parameters
    ----------
    context : EvalContext
        Context on the complete source frame. Genotype callbacks are called
        once per peptide identity, including peptides later excluded.

    Returns
    -------
    dict
        JSON-compatible grouping, model defaults, kind support, and allele
        declarations. No Python callable is retained. Empty frames yield empty
        allele declarations. None and an explicitly empty declaration differ.
        Model defaults remain ambiguity-resolution choices, not strict model
        requirements; the retained evidence records the actual measurements.
    """
    if not isinstance(context, EvalContext):
        raise TypeError("context must be an EvalContext")
    alleles = context.alleles
    declaration = None
    if alleles is not None:
        keys = _peptide_keys(context.group_keys)
        if callable(alleles) or isinstance(alleles, Mapping):
            lookup = _PeptideAlleleLookup(alleles, keys)
            rows = context.key_frame[keys].drop_duplicates().to_dict("records")
            declaration = [dict(keys=row, alleles=list(lookup.for_peptide(row))) for row in rows]
            lookup.check_all_used()
        else:
            # A flat declaration is also valid for an allele-only grouping.
            declaration = list(alleles)
    return _json_value(dict(
        group_keys=list(context.group_keys), default_methods=dict(context.default_methods),
        default_versions=[dict(kind=k, method=m, version=v)
                          for (k, m), v in sorted(context.default_versions.items())],
        kind_support=deepcopy(context.kind_support), alleles=declaration,
    ))


def _context_options(record):
    alleles = record["alleles"]
    if alleles and isinstance(alleles[0], dict):
        lookup = {_key(item["keys"]): item["alleles"] for item in alleles}
        def alleles(keys):
            return lookup.get(_key(keys), ())
    elif alleles == []:
        def alleles(keys):
            return ()
    return dict(
        group_keys=record["group_keys"], alleles=alleles,
        default_methods=record["default_methods"], kind_support=record["kind_support"],
        default_versions={(item["kind"], item["method"]): item["version"]
                          for item in record["default_versions"]},
    )


@dataclass
class PolicyEvaluation:
    """Full source evidence and occurrence decisions from a selection policy.

    ``evidence`` is a TopiaryResult containing every original row, with policy
    definition, digest, runtime contexts, and any representative selection in
    ``extra['policy_evaluation']``. Save this object through Topiary's CSV/TSV
    or Parquet writers to retain rejected alternatives and replay decisions via
    :func:`replay_selection_policy`.
    ``occurrences`` has one row per evaluation group, including projected allele
    groups with no direct measurement. Row links are positional in
    ``evidence.long_df``; supporting rows are references, never additional
    biological observations or additive read support.
    """

    evidence: TopiaryResult
    occurrences: pd.DataFrame

    @property
    def selected(self):
        """Eligible occurrence records, without collapsing candidates."""
        return self.occurrences.loc[self.occurrences.eligible].copy()

    @property
    def policy(self):
        """The immutable effective policy evaluated against this evidence."""
        return SelectionPolicy.from_dict(self.evidence.extra["policy_evaluation"]["definition"])

    @property
    def audit(self):
        """One criterion decision per occurrence, with all identity/row links."""
        records: list[dict[Any, Any]] = []
        selection = self.evidence.extra["policy_evaluation"].get("representative_selection", {})
        choices = {alternative: (row["occurrence_id"], row["representative_reason"])
                   for row in selection.get("records", []) for alternative in row["alternative_occurrences"]}
        for row in self.occurrences.to_dict("records"):
            criteria = row.pop("criteria", [])
            chosen, rationale = choices.get(row["occurrence_id"], (None, None))
            row.update(representative_occurrence_id=chosen, representative_reason=rationale)
            records.extend({**row, **criterion} for criterion in criteria)
        return pd.DataFrame(records)


def _partition_decisions(frame, positions, context, policy, partition):
    options = _context_options(context)
    ctx = EvalContext(frame, **options)
    if set(ctx.group_keys) & set(_DECISION_COLUMNS):
        raise ValueError("group_keys collide with reserved policy decision columns")
    expanded = policy.expanded
    filter_criteria = None
    filter_node = policy.filter_by
    if policy.criteria:
        ctx = ctx.derive(preserve_unknown=True)
        filter_refs = [] if expanded["filter_by"] is None else expanded["filter_by"]["references"]
        filter_criteria = evaluate_selection_criteria(policy, ctx.derive(filter_context=True), references=filter_refs)
        filter_node = None if policy.filter_by is None else filter_criteria.expression(policy.filter_by)
    filtered = evaluate_filter(frame, filter_node, context=ctx, unknown=policy.unknown)
    retained = filtered.retained.to_numpy()
    kept = frame.iloc[np.flatnonzero(retained[ctx.row_group_codes()])]
    score_options = dict(options)
    if score_options.get("alleles") is not None and "allele" in ctx.group_keys:
        # Restrict declared alleles to the exact retained groups so filtered-out
        # allele groups are never re-injected into score_ctx or population stats (#981).
        group_key_list = list(ctx.group_keys)
        retained_index = ctx.group_index[retained]
        if len(group_key_list) == 1:
            kept_alleles = list(
                dict.fromkeys(v for v in retained_index.tolist() if is_stated(v))
            )
            score_options["alleles"] = kept_alleles or None
        else:
            pkeys = _peptide_keys(group_key_list)
            allele_pos = group_key_list.index("allele")
            p_positions = [group_key_list.index(k) for k in pkeys]
            retained_alleles_by_key: dict[Any, list[Any]] = {}
            for entry in retained_index:
                pkey = (
                    entry[p_positions[0]]
                    if len(p_positions) == 1
                    else tuple(entry[p] for p in p_positions)
                )
                al = entry[allele_pos]
                if is_stated(al):
                    bucket = retained_alleles_by_key.setdefault(pkey, [])
                    if al not in bucket:
                        bucket.append(al)

            def _retained_alleles(
                key_dict,
                _mapping=retained_alleles_by_key,
                _pkeys=pkeys,
            ):
                lookup_key = (
                    key_dict[_pkeys[0]]
                    if len(_pkeys) == 1
                    else tuple(key_dict[k] for k in _pkeys)
                )
                return _mapping.get(lookup_key, ())

            score_options["alleles"] = _retained_alleles if retained_alleles_by_key else None
    score_ctx = EvalContext(kept, **score_options, preserve_unknown=bool(policy.criteria))
    score_criteria = None
    score_node = as_dsl_node(expanded["score_by"]["expression"])
    if policy.criteria:
        score_refs = list(dict.fromkeys([
            *expanded["score_by"]["references"],
            *(name for term in expanded["ranking_by"] for name in term["references"]),
        ]))
        score_criteria = evaluate_selection_criteria(policy, score_ctx, references=score_refs)
        score_node = score_criteria.expression(policy.score_by)
    raw = score_node.eval(score_ctx).reindex(score_ctx.group_index)
    raw = pd.to_numeric(raw, errors="raise").reindex(ctx.group_index).where(filtered.retained)
    effective = raw.fillna(policy.score_fill) if policy.score_fill is not None else raw.copy()
    # A removed occurrence must never be restored by score filling.
    effective = effective.where(filtered.retained)
    groups = ctx.group_index.to_frame(index=False)
    tie_scores = []
    for term, resolved in zip(policy.ranking_by, expanded["ranking_by"]):
        node = score_criteria.expression(term.expression) if score_criteria else as_dsl_node(resolved["expression"])
        tie_scores.append(node.eval(score_ctx).reindex(ctx.group_index))
    criterion_records: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    group_keys = list(ctx.group_keys)
    for measurements in (filter_criteria, score_criteria):
        if measurements is None or measurements.decisions.empty:
            continue
        dec = measurements.decisions
        gkey_cols = [dec[key].tolist() for key in group_keys]
        crit_col = dec["criterion"].tolist()
        role_col = dec["role"].tolist()
        val_col = dec["value"].tolist()
        status_col = dec["status"].tolist()
        reason_col = dec["reason"].tolist()
        detail_col = dec["detail"].tolist()
        for gvals, crit, role, val, status, reason, detail in zip(
            zip(*gkey_cols), crit_col, role_col, val_col, status_col, reason_col, detail_col
        ):
            identity_key = tuple(_tuple_part(v) for v in gvals)
            slot = criterion_records.setdefault(identity_key, {})
            if status != "not_evaluated" or crit not in slot:
                slot[crit] = {
                    "criterion": crit,
                    "role": role,
                    "value": val,
                    "status": status,
                    "reason": reason,
                    "detail": detail,
                }
    peptide_keys = _peptide_keys(group_keys)
    by_peptide_pos: dict[tuple[Any, ...], list[int]] = {}
    by_peptide_local: dict[tuple[Any, ...], list[int]] = {}
    key_cols = [ctx.key_frame[k].tolist() for k in peptide_keys]
    positions_list = [int(p) for p in positions]
    for local_idx, (pos, *pvals) in enumerate(zip(positions_list, *key_cols)):
        pkey = tuple(_tuple_part(v) for v in pvals)
        by_peptide_pos.setdefault(pkey, []).append(pos)
        by_peptide_local.setdefault(pkey, []).append(local_idx)

    by_group_pos: dict[int, list[int]] = {}
    by_group_local: dict[int, list[int]] = {}
    for local_idx, (code, pos) in enumerate(zip(ctx.row_group_codes().tolist(), positions_list)):
        by_group_pos.setdefault(code, []).append(pos)
        by_group_local.setdefault(code, []).append(local_idx)

    # Pre-extract preserved columns and scored vectors once in O(N) instead of
    # slicing frame.loc[rows] per occurrence (#827).
    group_key_set = set(group_keys)
    preserved_arrays = {
        col: frame[col].to_numpy()
        for col in _PRESERVED_IDENTITY_COLUMNS
        if col in frame.columns and col not in group_key_set
    }
    group_cols = [groups[k].tolist() for k in group_keys]
    peptide_key_indices = [group_keys.index(k) for k in peptide_keys]
    effective_list = effective.tolist()
    raw_list = raw.tolist()
    filter_val_list = filtered.value.tolist()
    retained_list = retained.tolist()
    tie_lists = [values.tolist() for values in tie_scores]
    min_score = policy.min_score
    has_criteria = bool(policy.criteria)
    partition_json = _json_value(partition)

    allele_class_cache: dict[Any, Any] = {}
    mhc_class_resolver = None
    candidate_id_fn = None

    decisions = []
    for i, gvals in enumerate(zip(*group_cols)):
        rows = by_group_pos.get(i, [])
        pkey = tuple(_tuple_part(gvals[idx]) for idx in peptide_key_indices)
        support = by_peptide_pos.get(pkey, [])
        local_rows = by_group_local.get(i) or by_peptide_local.get(pkey, [])
        score = effective_list[i]
        raw_val = raw_list[i]
        score_not_na = not _scalar_is_na(score)
        raw_is_na = _scalar_is_na(raw_val)
        is_retained = bool(retained_list[i])
        eligible = bool(is_retained and (min_score is None or (score_not_na and score >= min_score)))
        reason = (
            "filtered" if not is_retained else
            "below_min_score" if score_not_na and not eligible else
            "missing_score" if raw_is_na else "eligible"
        )
        identity = dict(zip(group_keys, gvals))
        record = dict(identity)
        has_rows = bool(rows)
        for column, arr in preserved_arrays.items():
            if not has_rows and column in {"candidate_id", "candidate_mhc_class"}:
                continue
            record[column] = _unique_group_value(arr, local_rows, column)
        if not has_rows and is_stated(record.get("candidate_sample")):
            if candidate_id_fn is None or mhc_class_resolver is None:
                from .candidates import candidate_identifier as candidate_id_fn
                from .alleles import _class_of_allele as mhc_class_resolver
            allele_val = identity.get("allele")
            record["candidate_id"] = candidate_id_fn(
                record["candidate_sample"], identity.get("peptide"), allele_val
            )
            if not isinstance(allele_val, str):
                record["candidate_mhc_class"] = pd.NA
            else:
                if allele_val not in allele_class_cache:
                    allele_class_cache[allele_val] = mhc_class_resolver(allele_val)
                record["candidate_mhc_class"] = allele_class_cache[allele_val]
        id_payload = json.dumps(
            [partition_json, _json_value(identity)],
            sort_keys=True, separators=(",", ":"), allow_nan=False,
        )
        record.update(
            occurrence_id=hashlib.sha256(id_payload.encode()).hexdigest(),
            evidence_rows=rows,
            supporting_rows=support,
            filter_value=filter_val_list[i],
            filter_retained=is_retained,
            raw_score=raw_val,
            score=score,
            eligible=eligible,
            reason=reason,
        )
        for j, tlist in enumerate(tie_lists):
            record[f"ranking_{j}"] = tlist[i]
        if has_criteria:
            id_tuple = tuple(_tuple_part(v) for v in gvals)
            audit = criterion_records.get(id_tuple, {})
            record["criteria"] = []
            for criterion in policy.criteria:
                detail = dict(audit.get(criterion.name, dict(
                    criterion=criterion.name, role=criterion.role, value=None,
                    status="not_evaluated", reason="not_referenced", detail=None)))
                if detail["status"] == "not_evaluated" and not is_retained and criterion.name in score_refs:
                    detail["reason"] = "filtered_before_scoring"
                record["criteria"].append(detail)
        decisions.append(record)
    return decisions


def evaluate_selection_policy(result, policy, *, group_keys=None, alleles=None,
                              kind_support=None, source_contexts=None, provenance=None):
    """Evaluate a saved policy before selecting candidate representatives.

    Parameters
    ----------
    result : TopiaryResult
        Complete long/wide evidence, including enriched source columns. A
        combined result is optional when explicit group_keys identify the input.
        Empty inputs with their identity schema return empty decisions.
    policy : SelectionPolicy
        Filter, scoring, fill and post-score minimum. No predictor is invoked.
    group_keys : sequence of str, optional
        Occurrence identity; for Vaxrank typically prediction_id, peptide,
        peptide_offset, allele. None uses EvalContext's inference.
    alleles : sequence, mapping or callable, optional
        Per-occurrence genotype, with exactly EvalContext's semantics. A
        callback is materialized before evaluation and is not saved as code.
    kind_support : mapping, optional
        Model MHC context. None uses the source result's recorded metadata.
    source_contexts : mapping, optional
        Source-label to context overrides (default_methods, default_versions,
        kind_support, alleles). If supplied, every input source must be named;
        each source is evaluated separately. Values replace global defaults,
        rather than implicitly merging model choices across sources.
    provenance : mapping, optional
        JSON-compatible derivation information, outside the policy digest.

    Returns
    -------
    PolicyEvaluation
        All evidence plus decisions including rejected, missing-score, zero
        and projected groups. Raw scores for pre-filtered groups are missing:
        they were not scored. Missing scores stay eligible when min_score is
        None, matching candidate ranking's explicit unranked state. Set a gate
        to exclude them; score_fill is applied before the gate. Raw evidence
        and the input object remain unchanged.
    """
    from . import __version__

    if not isinstance(result, TopiaryResult) or not isinstance(policy, SelectionPolicy):
        raise TypeError("Expected a TopiaryResult and SelectionPolicy")
    if provenance is not None and not isinstance(provenance, Mapping):
        raise ValueError("provenance must be a mapping or None")
    derivation = json.loads(json.dumps(provenance, allow_nan=False))
    frame = result.long_df.copy().reset_index(drop=True)
    if not frame.columns.is_unique:
        raise ValueError("Evidence must have distinct column names")
    from .alleles import alleles_incompatible_with_species
    from .class1_processing import SpeciesMismatchWarning
    from .selection_policy import policy_species_only_methods
    import warnings

    species_methods = policy_species_only_methods(policy)
    if species_methods and "allele" in frame.columns:
        unique_alleles = frame["allele"].dropna().unique()
        for expected_species, methods in species_methods.items():
            incompatible = alleles_incompatible_with_species(unique_alleles, expected_species)
            if incompatible:
                formatted = ", ".join(f"{allele} ({sp})" for allele, sp in incompatible)
                if expected_species == "Homo sapiens":
                    warnings.warn(
                        f"SelectionPolicy {policy.name!r} references human-trained processing/TAP/ERAP "
                        f"method(s) ({', '.join(methods)}) on non-human MHC allele(s): {formatted}.",
                        SpeciesMismatchWarning,
                        stacklevel=2,
                    )
                else:
                    warnings.warn(
                        f"SelectionPolicy {policy.name!r} references {expected_species}-specific "
                        f"processing/TAP method(s) ({', '.join(methods)}) on incompatible MHC "
                        f"allele(s): {formatted}.",
                        SpeciesMismatchWarning,
                        stacklevel=2,
                    )
    options = dict(group_keys=group_keys, alleles=alleles,
                   default_methods=policy.default_methods, default_versions=policy.default_versions,
                   kind_support=result._kind_support() if kind_support is None else kind_support)
    partitions: list[tuple[Any, np.ndarray, Any]]
    if source_contexts is None:
        partitions = [(None, np.arange(len(frame)), {})]
    else:
        if not isinstance(source_contexts, Mapping) or "source_label" not in frame:
            raise ValueError("source_contexts requires a mapping and a source_label column")
        if not frame.source_label.map(is_stated).all() or set(source_contexts) != set(frame.source_label):
            raise ValueError("source_contexts must name every source_label exactly once")
        partitions = [(label, np.flatnonzero(frame.source_label.eq(label)), settings)
                      for label, settings in source_contexts.items()]
    executions, decisions = [], []
    for label, positions, overrides in partitions:
        if not isinstance(overrides, Mapping) or set(overrides) - {
                "default_methods", "default_versions", "kind_support", "alleles"}:
            raise ValueError("Unsupported source context settings")
        part = frame.iloc[positions]
        context = describe_evaluation_context(EvalContext(part, **dict(options, **overrides)))
        executions.append(dict(source_label=label, context=context))
        decisions.extend(_partition_decisions(part, positions, context, policy, label))
    occurrences = pd.DataFrame(decisions)
    if not decisions:
        preserved = [col for col in _PRESERVED_IDENTITY_COLUMNS if col in frame]
        columns = list(dict.fromkeys([
            *(group_keys or EvalContext(frame).group_keys), *preserved, *_DECISION_COLUMNS,
        ]))
        occurrences = pd.DataFrame(columns=columns).astype({"eligible": bool, "filter_retained": bool})
    extra = deepcopy(result.extra)
    extra["policy_evaluation"] = dict(
        schema_version=1, definition=policy.to_dict(), sha256=policy.sha256,
        provenance=derivation, topiary_version=__version__,
        input_topiary_version=result.topiary_version, partitions=executions,
    )
    evidence = TopiaryResult(frame, metadata=result.metadata, form="long", extra=extra)
    return PolicyEvaluation(evidence, occurrences)


def replay_selection_policy(result):
    """Re-evaluate a saved occurrence policy using its retained evidence.

    Parameters
    ----------
    result : TopiaryResult
        Evidence exported from PolicyEvaluation.evidence and optionally read
        back through CSV/TSV. A representative-only export is insufficient.

    Returns
    -------
    PolicyEvaluation
        Fresh decisions using the saved definition and materialized contexts.
        Missing/unsupported metadata or a mismatched policy digest raises.
        Empty saved evaluations replay as empty. Predictors are never called.
    """
    record = result.extra.get("policy_evaluation", {})
    if record.get("schema_version") != 1:
        raise ValueError("Missing or unsupported policy_evaluation metadata")
    policy = SelectionPolicy.from_dict(record["definition"])
    if policy.sha256 != record["sha256"]:
        raise ValueError("Saved selection policy digest does not match its definition")
    partitions = record["partitions"]
    def finish(replay):
        selection = record.get("representative_selection")
        if selection is not None:
            select_policy_representatives(replay, candidate_keys=selection["candidate_keys"],
                                          strata=selection["strata"])
        return replay

    if len(partitions) == 1 and partitions[0]["source_label"] is None:
        options = _context_options(partitions[0]["context"])
        groups = options.pop("group_keys")
        # Source-local model choices are already part of this runtime context.
        from dataclasses import replace
        runtime_policy = replace(policy, default_methods=options.pop("default_methods"),
                                 default_versions=options.pop("default_versions"))
        replay = evaluate_selection_policy(result, runtime_policy, group_keys=groups,
                                          provenance=record["provenance"], **options)
        replay.evidence.extra["policy_evaluation"].update(definition=policy.to_dict(), sha256=policy.sha256)
        return finish(replay)
    groups = [item["context"]["group_keys"] for item in partitions]
    if groups and any(keys != groups[0] for keys in groups):
        raise ValueError("Saved source contexts must share group_keys")
    contexts = {}
    for item in partitions:
        context = _context_options(item["context"])
        context.pop("group_keys")
        contexts[item["source_label"]] = context
    return finish(evaluate_selection_policy(result, policy, group_keys=groups[0] if groups else None,
                                            source_contexts=contexts, provenance=record["provenance"]))


def select_policy_representatives(evaluation, *, candidate_keys=("candidate_id",), strata=None):
    """Select actual scored occurrences without adding repeated evidence.

    Parameters
    ----------
    evaluation : PolicyEvaluation
        Complete occurrence decisions. Records the selection in this object's
        evidence metadata, without narrowing observations or changing scores.
        Save evaluation.evidence to persist the choice and its runtime keys.
    candidate_keys : sequence of str
        Columns identifying candidates in the occurrence table. For a direct
        consumer, pass its explicit candidate identity (e.g. peptide, allele).
        Rows with absent candidate identity are supporting evidence, not targets.
    strata : sequence of str, optional
        Independent partitions; None uses the saved policy's strata.

    Returns
    -------
    pandas.DataFrame
        One eligible occurrence per candidate and stratum, with alternative
        occurrence IDs and an explicit selection rationale. Best/worst/error
        duplicate handling and score direction come from the saved policy.
        Missing scores sort last. Empty input returns an empty selection.
        Evidence links identify real input rows; counts are never summed.
    """
    policy = evaluation.policy
    frame = evaluation.selected
    strata = policy.strata if strata is None else strata
    if isinstance(candidate_keys, str) or isinstance(strata, str) or not candidate_keys:
        raise ValueError("candidate_keys and strata must be column-name sequences")
    keys = list(dict.fromkeys([*strata, *candidate_keys]))
    if set(keys) - set(frame):
        raise ValueError(f"Unknown representative keys: {sorted(set(keys) - set(frame))}")
    from .ranking.kinds import stated_values

    stated_mask = np.ones(len(frame), dtype=bool)
    for col in candidate_keys:
        stated_mask &= stated_values(frame[col]).to_numpy(dtype=bool)
    frame = frame.iloc[np.flatnonzero(stated_mask)]

    sort_columns = ["score", *(f"ranking_{i}" for i in range(len(policy.ranking_by)))]
    sort_directions = [policy.ascending, *(term.ascending for term in policy.ranking_by)]
    dedup_directions = (
        sort_directions
        if policy.duplicates != "worst"
        else [not d for d in sort_directions]
    )
    reason_text = (
        f"{policy.duplicates}; ordered keys {sort_columns}; "
        "missing last; stable input order breaks ties"
    )

    if frame.empty:
        selected = pd.DataFrame(
            columns=[*frame.columns, "alternative_occurrences", "representative_reason"]
        )
        evaluation.evidence.extra["policy_evaluation"]["representative_selection"] = dict(
            candidate_keys=list(candidate_keys),
            strata=list(strata),
            records=[],
        )
        return selected

    occurrences = evaluation.occurrences
    occ_gids = occurrences.groupby(keys, sort=False, dropna=False).ngroup().to_numpy()
    n_occ_groups = int(occ_gids.max()) + 1
    alt_by_gid: list[list[Any]] = [[] for _ in range(n_occ_groups)]
    for gid, oid in zip(occ_gids.tolist(), occurrences["occurrence_id"].tolist()):
        alt_by_gid[gid].append(oid)

    if occurrences.index.is_unique and frame.index.isin(occurrences.index).all():
        occ_pos = occurrences.index.get_indexer(frame.index)
        frame_gids = occ_gids[occ_pos]
    else:
        # Fallback when a caller manually modified evaluation.occurrences.index.
        key_to_gid = {
            tuple(_tuple_part(v) for v in row): gid
            for row, gid in zip(
                zip(*(occurrences[k].tolist() for k in keys)), occ_gids.tolist()
            )
        }
        frame_gids = np.fromiter(
            (
                key_to_gid[tuple(_tuple_part(v) for v in row)]
                for row in zip(*(frame[k].tolist() for k in keys))
            ),
            dtype=np.intp,
            count=len(frame),
        )

    gid_counts = np.bincount(frame_gids, minlength=n_occ_groups)
    is_dup = gid_counts[frame_gids] > 1
    if policy.duplicates == "error" and is_dup.any():
        dup_scores = frame["score"].iloc[is_dup]
        if dup_scores.groupby(frame_gids[is_dup], sort=False).nunique(dropna=False).gt(1).any():
            raise ValueError("Candidate occurrences have conflicting scores; choose duplicates='best' or 'worst'")

    if not is_dup.any():
        selected = frame.copy()
        selected["alternative_occurrences"] = [alt_by_gid[gid] for gid in frame_gids.tolist()]
        selected["representative_reason"] = reason_text
    else:
        work_order = (
            frame[sort_columns]
            .reset_index(drop=True)
            .sort_values(sort_columns, ascending=dedup_directions, na_position="last", kind="stable")
            .index.to_numpy()
        )
        ordered_gids = frame_gids[work_order]
        first_winner_mask = ~pd.Index(ordered_gids).duplicated(keep="first")
        winner_by_gid = np.full(n_occ_groups, -1, dtype=np.intp)
        winner_by_gid[ordered_gids[first_winner_mask]] = work_order[first_winner_mask]
        # Preserve first-seen group order in frame before final stable sort so
        # tie-breaking matches per-group groupby(..., sort=False) identically (#985).
        present_gids = frame_gids[~pd.Index(frame_gids).duplicated(keep="first")]
        winner_positions = winner_by_gid[present_gids]
        selected = frame.iloc[winner_positions].copy()
        selected["alternative_occurrences"] = [alt_by_gid[gid] for gid in present_gids.tolist()]
        selected["representative_reason"] = reason_text

    selected = selected.sort_values(
        sort_columns, ascending=sort_directions, na_position="last", kind="stable"
    ).reset_index(drop=True)
    evaluation.evidence.extra["policy_evaluation"]["representative_selection"] = dict(
        candidate_keys=list(candidate_keys),
        strata=list(strata),
        records=_json_value(selected.to_dict("records")),
    )
    return selected
