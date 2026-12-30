"""Named-criterion measurements and reasons, evaluated by the Topiary DSL."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .ranking import DSLNode, PeptideView, parse
from .ranking.apply import _check_boolean_like, _collect_column_names, _collect_kinds
from .selection_criteria import _References


class _MeasuredCriterion(DSLNode):
    def __init__(self, values, node):
        self.values = values
        self.prediction_kinds = _collect_kinds(node)

    def child_nodes(self):
        return []

    def eval(self, ctx):
        return self.values.reindex(ctx.group_index)


@dataclass
class CriterionEvaluation:
    """Named measurements and group-indexed audit records.

    ``values`` maps criterion names to nullable per-group series, and
    ``decisions`` contains group keys, criterion identity, role, status, value,
    reason and detail. Use ``expression`` to compose the measured terms through
    the existing DSL without introducing input columns or evaluating predictors.
    """

    values: dict
    decisions: pd.DataFrame
    definitions: dict

    def expression(self, expression):
        """Resolve an explicit DSL expression against these measured criteria."""
        return parse(expression, criteria={name: _MeasuredCriterion(value, self.definitions[name])
                                          for name, value in self.values.items()})


def evaluate_selection_criteria(policy, context, *, references):
    """Measure referenced criteria and retain distinct evidence states.

    Parameters
    ----------
    policy : SelectionPolicy
        Complete definitions, already validated for roles and cycles.
    context : EvalContext
        Context on this evaluation stage's evidence. Predicate evaluation uses
        nullable boolean semantics; the caller decides whether unknown excludes.
    references : sequence of str
        Criteria used in this stage. Dependencies are evaluated recursively.
        Unreferenced definitions are reported as not_evaluated, not failures.

    Returns
    -------
    CriterionEvaluation
        Values plus per-group records. False applicability is not_applicable;
        absent measurements remain unknown; observed numeric zero is a value.
        Missing columns, ambiguous/conflicting models and out-of-domain results
        have distinct reasons. Unrecognized DSL errors still raise. A model
        ambiguity affecting a vector expression marks that expression unknown
        for its context; use source_contexts to express independent choices.
        Empty contexts return empty records with the same columns.
    """
    ctx = context.derive(preserve_unknown=True)
    definitions = {item.name: item for item in policy.criteria}
    expanded = policy.expanded
    nodes = {name: parse(record["expression"]["expression"]) for name, record in expanded["criteria"].items()}
    values: dict[str, pd.Series] = {}
    chunks: list[pd.DataFrame] = []
    index = ctx.group_index
    id_frame = index.to_frame(index=False)
    n_groups = len(index)

    def measured(text):
        node = parse(text, criteria=_References(lambda name: _MeasuredCriterion(measure(name), nodes[name])))
        missing = sorted(_collect_column_names(node) - set(ctx.df))
        if missing:
            return pd.Series(np.nan, index=index), "missing_column", ", ".join(missing)
        try:
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                result = node.eval(ctx).reindex(index)
        except ValueError as error:
            message = str(error)
            if "Conflicting prediction measurements" in message:
                reason = "conflicting_evidence"
            elif "Ambiguous" in message:
                reason = "ambiguous_model"
            elif "predictions" in message and ("No " in message or "not found" in message):
                reason = "missing_model"
            else:
                raise
            return pd.Series(np.nan, index=index), reason, message
        return result, None, None

    def measure(name):
        if name in values:
            return values[name]
        if name not in definitions:
            raise ValueError(f"Unresolved criterion {name!r}")
        criterion = definitions[name]
        applicable = pd.Series(True, index=index, dtype="boolean")
        if criterion.applies_to is not None:
            applicable, _, _ = measured(criterion.applies_to)
            _check_boolean_like(applicable)
            applicable = applicable.astype("boolean")
        result, failure, detail = measured(criterion.expression)
        if criterion.role == "eligibility":
            _check_boolean_like(result)
            result = result.astype("boolean")
        else:
            result = pd.to_numeric(result, errors="raise")
            if pd.api.types.is_bool_dtype(result):
                raise ValueError(f"Criterion {name!r} requires numeric {criterion.role} values, not booleans")
        numeric = pd.to_numeric(result, errors="raise").to_numpy(dtype=float, na_value=np.nan)
        nonfinite = ~np.isfinite(numeric) & ~np.isnan(numeric)
        # Missing leaf inputs distinguish absent evidence from undefined math.
        leaf_missing = np.zeros(n_groups, dtype=bool)
        if failure is None and result.isna().any():
            node = nodes[name]
            stack = [node]
            while stack:
                child = stack.pop()
                children = [] if isinstance(child, PeptideView) else child.child_nodes()
                if children:
                    stack.extend(children)
                else:
                    try:
                        leaf_missing |= child.eval(ctx).reindex(index).isna().to_numpy(dtype=bool)
                    except ValueError:
                        leaf_missing[:] = True
        result = result.mask(nonfinite).where(applicable.fillna(False))
        values[name] = result
        if n_groups:
            applies_na = applicable.isna().to_numpy(dtype=bool)
            applies_false = (~applies_na) & (~applicable.fillna(False).to_numpy(dtype=bool))
            val_na = result.isna().to_numpy(dtype=bool)
            if failure:
                status_arr = np.select(
                    [applies_na, applies_false],
                    ["unknown", "not_applicable"],
                    default="unknown",
                )
                reason_arr = np.select(
                    [applies_na, applies_false],
                    ["unknown_applicability", "applicability_false"],
                    default=failure,
                )
            elif criterion.role == "eligibility":
                out_of_domain = val_na & (nonfinite | ~leaf_missing)
                val_true = (~val_na) & result.fillna(False).to_numpy(dtype=bool)
                status_arr = np.select(
                    [applies_na, applies_false, val_na, val_true],
                    ["unknown", "not_applicable", "unknown", "pass"],
                    default="fail",
                )
                reason_arr = np.select(
                    [applies_na, applies_false, out_of_domain, val_na, val_true],
                    ["unknown_applicability", "applicability_false", "out_of_domain", "missing_evidence", "predicate_true"],
                    default="predicate_false",
                )
            else:
                out_of_domain = val_na & (nonfinite | ~leaf_missing)
                val_num = result.to_numpy(dtype=float, na_value=np.nan)
                val_zero = (~val_na) & (val_num == 0.0)
                status_arr = np.select(
                    [applies_na, applies_false, val_na],
                    ["unknown", "not_applicable", "unknown"],
                    default="value",
                )
                reason_arr = np.select(
                    [applies_na, applies_false, out_of_domain, val_na, val_zero],
                    ["unknown_applicability", "applicability_false", "out_of_domain", "missing_evidence", "observed_zero"],
                    default="observed_value",
                )
            chunk = id_frame.copy()
            chunk["criterion"] = name
            chunk["role"] = criterion.role
            chunk["value"] = result.to_numpy(dtype=object)
            chunk["status"] = status_arr
            chunk["reason"] = reason_arr
            chunk["detail"] = detail
            chunks.append(chunk)
        return result

    for name in references:
        measure(name)
    for name, criterion in definitions.items():
        if name not in values and n_groups:
            chunk = id_frame.copy()
            chunk["criterion"] = name
            chunk["role"] = criterion.role
            chunk["value"] = None
            chunk["status"] = "not_evaluated"
            chunk["reason"] = "not_referenced"
            chunk["detail"] = None
            chunks.append(chunk)
    columns = [*ctx.group_keys, "criterion", "role", "value", "status", "reason", "detail"]
    decisions = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=columns)
    return CriterionEvaluation(values, decisions, nodes)
