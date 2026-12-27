"""Top-level entry points: :func:`apply_filter` and :func:`apply_sort`."""

from __future__ import annotations

import numpy as np
import pandas as pd
from mhctools import Kind

from .nodes import (
    stated_values,
    ALLELE_SET_COLUMN,
    _CONTEXT_KEYWORDS,
    BestAlleleField,
    Column,
    EvalContext,
    Field,
    kind_value,
    _peptide_keys,
    kind_matches,
    _missing_column_error,
    _normalize_group_keys,
    _unwrap_peptide_view,
)
from .parser import as_dsl_node, as_dsl_nodes
from .population import FillMissing


def _check_group_keys(df, group_keys):
    """Validate explicit *group_keys* on a path that returns early.

    The normal path validates inside :class:`EvalContext`, but an empty
    frame or a no-op node returns before a context is ever built — a
    typo must not pass silently just because a pipeline has degenerated
    to zero rows or dropped its expression.
    """
    if group_keys is None:
        return
    # With no frame there are no columns to check against, but the shape
    # of the argument is still wrong or right on its own terms.
    _normalize_group_keys(pd.DataFrame() if df is None else df, group_keys)


def _check_boolean_like(values: pd.Series):
    """Error if *values* has non-boolean-like entries.

    Accepts: True, False, 0, 1, 0.0, 1.0, NaN.
    """
    if values.dtype == bool:
        return
    try:
        arr = values.astype(float).to_numpy()
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"Filter expression produced non-numeric values ({exc}). "
            f"Filters must be boolean-valued; use <= or >= to compare."
        ) from exc
    mask = ~np.isnan(arr)
    non_bool = arr[mask]
    if len(non_bool) == 0:
        return
    bad = non_bool[(non_bool != 0.0) & (non_bool != 1.0)]
    if len(bad) > 0:
        raise ValueError(
            f"Filter expression produced non-boolean values like {bad[0]!r}. "
            f"Filters must evaluate to True/False (or 0/1). "
            f"Use <= or >= to produce a boolean comparison, e.g. "
            f"`affinity.score >= 0.5`."
        )


def _collect_column_names(node):
    """Walk a DSLNode tree and return all explicit column references.

    Composites contribute via ``DSLNode.child_nodes()``; leaves that
    reference a column do so by exposing a ``col_name: str`` attribute
    (``Column``, ``IsIn``, future column-bearing leaves).  Both axes
    are open: adding a new composite just needs ``child_nodes()``,
    adding a new column-referencing leaf just needs ``col_name``.
    """
    names = set()
    stack = [node]
    while stack:
        n = stack.pop()
        if n is None:
            continue
        if isinstance(n, FillMissing) and hasattr(n.inner, 'col_name'):
            # fillna explicitly permits an absent numeric Column (or
            # TranslationEfficiency column). Its eval still checks
            # contradictions when evidence is present.
            from .translation import TranslationEfficiency

            if isinstance(n.inner, (Column, TranslationEfficiency)):
                continue
        col_name = getattr(n, "col_name", None)
        if isinstance(col_name, str):
            names.add(col_name)
        stack.extend(n.child_nodes())
    return names


def _validate_columns(df, node):
    """Raise early if *node* references columns not in *df*."""
    needed = _collect_column_names(node)
    if not needed:
        return
    missing = sorted(needed - set(df.columns))
    if not missing:
        return
    raise _missing_column_error(missing, df.columns)


def _blank(values):
    series = pd.Series(values)
    return (~stated_values(series)).to_numpy()


def _peptide_level_groups(ctx):
    """Boolean array: which groups are about the peptide, not one allele.

    Two shapes qualify.  An allele-free prediction — antigen processing,
    say — has nothing in its ``allele`` column.  A genotype-level one
    names an allele (the predictor's deconvolved best presenter) but
    carries an ``allele_set``, which is what it is actually about.
    Either way the group holds no evidence about a single allele.
    """
    peptide_level = _blank(ctx.group_index.get_level_values("allele"))
    if ALLELE_SET_COLUMN in ctx.group_keys:
        peptide_level = peptide_level | ~_blank(
            ctx.group_index.get_level_values(ALLELE_SET_COLUMN)
        )
    return peptide_level


def _collect_kinds(node):
    """Every prediction kind a DSL tree reads."""
    kinds = set()
    stack = [node]
    while stack:
        n = stack.pop()
        if n is None:
            continue
        kind = getattr(n, "kind", None)
        if kind is not None:
            kinds.add(kind_value(kind))
        kinds.update(getattr(n, "prediction_kinds", ()))
        stack.extend(n.child_nodes())
    return kinds


def _keep_allele_free_evidence(ctx, node, mask):
    """Let allele-free evidence ride along with its peptide.

    An allele-free prediction lands in a group of its own, and a filter
    on an allele-scoped kind has nothing to say about it — that group
    holds no rows of the kind being filtered on, so it evaluates to NaN,
    which pandas turns into False, which drops the row.  The evidence a
    later ``peptide_view()`` would have read is then simply gone, and
    the peptide scores as if the prediction had never been made.

    So an allele-free group holding none of the kinds the filter reads
    is kept whenever the filter kept at least one of that peptide's
    allele groups: it is peptide-level evidence and the peptide
    survived.  A group the filter *does* read — ``processing.score >=
    0.9`` against the processing row itself — keeps its own answer, and
    a peptide excluded entirely takes its evidence with it.
    """
    peptide_keys = _peptide_keys(ctx.group_keys)
    if "allele" not in ctx.group_keys or not peptide_keys:
        return mask
    if "kind" not in ctx.df.columns:
        return mask
    node_kinds = _collect_kinds(node)
    if not node_kinds:
        return mask

    # Groups holding at least one row of a kind this filter reads.
    read = np.zeros(len(ctx.group_index), dtype=bool)
    codes = ctx.row_group_codes()
    read[codes[ctx.df["kind"].isin(node_kinds).to_numpy()]] = True

    candidates = _peptide_level_groups(ctx) & ~read & ~mask
    if not candidates.any():
        return mask

    groups = ctx.group_index.to_frame(index=False)
    groups["_kept"] = mask
    peptide_kept = groups.groupby(
        peptide_keys, sort=False, dropna=False,
    )["_kept"].transform("any").to_numpy()
    return mask | (candidates & peptide_kept)


#: Output columns whose meaning is lower-is-better whichever prediction kind
#: the row holds: a percentile rank in any peptide scope (``percentile_rank``,
#: ``wt_percentile_rank``, ``self_nearest_percentile_rank``, ...) or an IC50
#: in nM (``affinity``, ``wt_affinity``).  Under ``sort_direction="auto"`` a
#: bare column reference to one of them sorts ascending, like the DSL field
#: that reads the same column (``affinity.rank``, ``wt.affinity.rank``), so
#: ``--sort-by percentile_rank`` puts the strongest binder first (#572).
#: The rank columns are derived from the scope keywords so a new scope can't
#: be left out.  ``value`` is deliberately absent: it is an IC50 on affinity
#: rows and a higher-is-better score on others, so its direction can't be
#: read off the column name.
LOWER_IS_BETTER_COLUMNS = frozenset(
    {"percentile_rank", "affinity", "wt_affinity"}
    | {f"{scope}_percentile_rank" for scope in _CONTEXT_KEYWORDS}
)


def _infer_sort_direction(node):
    """Natural sort direction for a node (asc = smaller is better).

    Reads through the wrappers that reduce a field to one value per
    peptide — they change *which* row is read, never whether small or
    large is better, so ``peptide_view(Affinity.value)`` and
    ``Affinity.best_value`` sort ascending like the bare field.

    A bare column reference sorts ascending when it names one of
    :data:`LOWER_IS_BETTER_COLUMNS`; any other column sorts descending.
    """
    node = _unwrap_peptide_view(node)
    if isinstance(node, Column) and node.col_name in LOWER_IS_BETTER_COLUMNS:
        return "asc"
    if isinstance(node, (Field, BestAlleleField)):
        if node.field == "percentile_rank":
            return "asc"
        if kind_matches(node.kind, Kind.pMHC_affinity) and node.field == "value":
            return "asc"
    return "desc"


def _neutral_ranked_key(values, ascending):
    """Rank one sort key, placing missing values in the middle.

    Comparing raw values pairwise and skipping a key when either side is
    missing is not an ordering: "equal" stops being transitive, so the
    result depends on the order the rows arrived in, and a worse group
    can outrank a better one.  Ranking fixes that — every group gets a
    definite position — while keeping the property that made the skip
    attractive: a group with no value for this key neither gains nor
    loses by it, sitting at the average rank of the groups that do have
    one, so the remaining keys decide.

    Returned smallest-sorts-first, whichever direction the key runs in.
    """
    present = ~np.isnan(values)
    ranked = np.zeros(len(values), dtype=float)
    if not present.any():
        # Nothing to rank: the key can't distinguish anyone.
        return ranked
    oriented = values if ascending else -values
    ranks = pd.Series(oriented[present]).rank(method="average").to_numpy()
    ranked[present] = ranks
    ranked[~present] = ranks.mean()
    return ranked


def _resolve_sort_direction(node, sort_direction):
    if sort_direction == "auto":
        return _infer_sort_direction(node)
    return sort_direction


def _resolve_context(df, context, *, filter_context, group_keys,
                     default_methods, kind_support, alleles,
                     default_versions):
    """Build the context for an entry point, or adopt the caller's.

    A context caches its grouping against one specific frame, so reusing
    one across a frame it was not built on would silently score rows
    against another frame's groups.  The check is identity, not
    equality: ``apply_filter`` and ``apply_sort`` both return new
    frames, so a context is only reusable for operations on the frame it
    was built from -- several ``evaluate_scores`` calls for different
    score columns, say, or a filter and a sort keyed the same way.
    """
    if context is None:
        return EvalContext(
            df, group_keys=group_keys, filter_context=filter_context,
            default_methods=default_methods, kind_support=kind_support,
            alleles=alleles, default_versions=default_versions,
        )
    if not isinstance(context, EvalContext):
        raise TypeError(
            f"context must be an EvalContext, got "
            f"{type(context).__name__}"
        )
    conflicting = [
        name for name, value in (
            ("group_keys", group_keys),
            ("default_methods", default_methods),
            ("default_versions", default_versions),
            ("kind_support", kind_support),
            ("alleles", alleles),
        ) if value is not None
    ]
    if conflicting:
        raise ValueError(
            f"Pass either context= or the individual context options, "
            f"not both; got context= with {', '.join(sorted(conflicting))}. "
            f"Use context.derive({conflicting[0]}=...) to change one."
        )
    if not context.is_built_on(df):
        raise ValueError(
            "context was built on a different DataFrame. A context caches "
            "its grouping against one frame, so reusing it on another "
            "would map rows to the wrong groups. Note that apply_filter "
            "and apply_sort return new frames -- build a context per "
            "frame, or share one across operations on the same frame."
        )
    if context.filter_context == filter_context:
        return context
    return context.derive(filter_context=filter_context)


def evaluate_scores(df, node, *, group_keys=None, default_methods=None,
                    kind_support=None, alleles=None, fill=np.nan,
                    context=None, default_versions=None):
    """Evaluate a DSL *node* against *df* and align the result to ``df.index``.

    ``DSLNode.eval`` returns a Series indexed by the peptide-allele
    ``EvalContext.group_index`` — one value per group, not one per row.
    This helper wraps the group→row mapping every consumer ends up
    writing by hand:

    1. Build an :class:`EvalContext`.
    2. Call ``node.eval(ctx)``.
    3. Map each of ``df``'s rows to its group's value via
       :meth:`EvalContext.row_group_tuples`.

    *fill* controls NaN behavior for rows whose group was not scored
    (e.g. the node's kind is absent for a group).  Default is ``NaN`` so
    callers pick semantics — ``.fillna(0.0)`` for additive scoring,
    ``.fillna(-inf)`` for ranking.

    *group_keys*, *default_methods*, *default_versions*, *kind_support*
    and *alleles* are the shared context options, forwarded to
    :class:`EvalContext` — see its docstring.  Pass *context* instead to reuse a prebuilt
    :class:`EvalContext` and skip rebuilding the grouping; it must have
    been built on this same *df*, and it is mutually exclusive with the
    individual options above.

    *node* is anything :func:`as_dsl_node` accepts: a DSL string, a node,
    or a kind accessor such as ``Affinity``.

    Returns a ``pd.Series`` with ``df.index`` and a numeric dtype.
    """
    if node is None:
        raise ValueError("evaluate_scores requires a DSL node")
    node = as_dsl_node(node)
    if df is None or df.empty:
        _check_group_keys(df, group_keys)
        return pd.Series([], index=df.index if df is not None else None,
                         dtype=float)


    ctx = _resolve_context(
        df, context, filter_context=False, group_keys=group_keys,
        default_methods=default_methods, kind_support=kind_support,
        alleles=alleles, default_versions=default_versions,
    )
    scored = node.eval(ctx).reindex(ctx.group_index)
    aligned = pd.Series(
        scored.to_numpy()[ctx.row_group_codes()], index=df.index,
    )
    aligned = pd.to_numeric(aligned, errors="coerce")
    if not (isinstance(fill, float) and np.isnan(fill)):
        aligned = aligned.fillna(fill)
    aligned.name = None
    return aligned


def apply_filter(df, node, *, group_keys=None, default_methods=None,
                 kind_support=None, alleles=None, context=None,
                 default_versions=None):
    """Apply a boolean-valued DSL expression to *df*.

    Keeps all rows for peptide-allele groups whose evaluated value is
    truthy.  *node* is anything :func:`as_dsl_node` accepts; ``None`` is
    a no-op.

    *group_keys*, *default_methods*, *default_versions*, *kind_support*
    and *alleles* are the shared context options, forwarded to
    :class:`EvalContext` — see its docstring.  Pass *context* instead to reuse a prebuilt
    :class:`EvalContext` and skip rebuilding the grouping; it must have
    been built on this same *df*, and it is mutually exclusive with the
    individual options above.
    """
    if node is not None:
        node = as_dsl_node(node)
    if node is None or df.empty:
        _check_group_keys(df, group_keys)
        return df if node is None else df.reset_index(drop=True)

    ctx = _resolve_context(
        df, context, filter_context=True, group_keys=group_keys,
        default_methods=default_methods, kind_support=kind_support,
        alleles=alleles, default_versions=default_versions,
    )
    decisions = evaluate_filter(df, node, context=ctx)
    keep = decisions.retained.to_numpy()[ctx.row_group_codes()]
    return df[keep].reset_index(drop=True)


def evaluate_filter(df, node, *, context=None, group_keys=None,
                    default_methods=None, default_versions=None,
                    kind_support=None, alleles=None, unknown="exclude"):
    """Evaluate a filter without discarding observations.

    Parameters
    ----------
    df : pandas.DataFrame
        Long-form evidence, including an empty frame with its identity columns.
    node : str or DSLNode or None
        Boolean expression; None retains every group.
    context : EvalContext, optional
        Context built on this frame. Mutually exclusive with the other context
        options, which have the same meaning as in :func:`apply_filter`.
    group_keys, default_methods, default_versions, kind_support, alleles : optional
        Explicit identity, model choices, and per-occurrence allele context.
    unknown : {'exclude', 'include', 'error'}
        Decision for missing predicate values. To preserve unknown comparisons,
        pass a context with preserve_unknown=True. Default retains legacy rules.

    Returns
    -------
    pandas.DataFrame
        Group-indexed ``value`` and boolean ``retained`` columns. Retention
        uses exactly :func:`apply_filter` semantics, including preservation of
        allele-free supporting evidence for surviving peptides. Thus a retained
        supporting row need not itself have a true filter value.
    """
    if unknown not in {"exclude", "include", "error"}:
        raise ValueError("unknown must be exclude, include, or error")
    ctx = _resolve_context(
        df, context, filter_context=True, group_keys=group_keys,
        default_methods=default_methods, default_versions=default_versions,
        kind_support=kind_support, alleles=alleles,
    )
    if node is None or df.empty:
        return pd.DataFrame({"value": True, "retained": True}, index=ctx.group_index)
    node = as_dsl_node(node)
    _validate_columns(df, node)
    values = node.eval(ctx).reindex(ctx.group_index)
    _check_boolean_like(values)
    if unknown == "error" and values.isna().any():
        raise ValueError("Unknown eligibility evidence under unknown='error'")
    mask = _keep_allele_free_evidence(ctx, node, values.fillna(unknown == "include").astype(bool).to_numpy())
    return pd.DataFrame({"value": values, "retained": mask}, index=ctx.group_index)


def apply_sort(df, sort_nodes, sort_direction="auto", *, group_keys=None,
               default_methods=None, kind_support=None, alleles=None,
               context=None, default_versions=None):
    """Sort groups by one or more DSL nodes (lexicographic fallthrough).

    *sort_nodes* is one expression or a list of them, each anything
    :func:`as_dsl_node` accepts; ``None`` or an empty list is a no-op.
    The first is the primary key.  Each node's direction is inferred
    from its shape (percentile_rank → asc; affinity.value → asc; a bare
    column in :data:`LOWER_IS_BETTER_COLUMNS` → asc; other → desc) when *sort_direction* is ``"auto"``; otherwise the string
    value is used for all nodes.

    A group with no value for a key is neutral on it: it takes the
    average rank of the groups that do have one, so the key neither
    promotes nor penalizes it and the remaining keys decide.  Ties keep
    the order the groups appear in the frame.

    *group_keys*, *default_methods*, *default_versions*, *kind_support*
    and *alleles* are the shared context options, forwarded to
    :class:`EvalContext` — see its docstring.  Pass *context* instead to reuse a prebuilt
    :class:`EvalContext` and skip rebuilding the grouping; it must have
    been built on this same *df*, and it is mutually exclusive with the
    individual options above.
    """
    sort_nodes = as_dsl_nodes(sort_nodes)
    if not sort_nodes or df.empty:
        _check_group_keys(df, group_keys)
        return df if not sort_nodes else df.reset_index(drop=True)

    for node in sort_nodes:
        _validate_columns(df, node)

    ctx = _resolve_context(
        df, context, filter_context=False, group_keys=group_keys,
        default_methods=default_methods, kind_support=kind_support,
        alleles=alleles, default_versions=default_versions,
    )
    n_groups = len(ctx.group_index)
    n_keys = len(sort_nodes)
    values_matrix = np.empty((n_groups, n_keys), dtype=float)
    for j, node in enumerate(sort_nodes):
        arr = node.eval(ctx).reindex(ctx.group_index).to_numpy(
            dtype=float, na_value=np.nan,
        )
        values_matrix[:, j] = arr
    directions = np.array(
        [_resolve_sort_direction(n, sort_direction) == "asc" for n in sort_nodes],
        dtype=bool,
    )

    lex_keys = [
        _neutral_ranked_key(values_matrix[:, col], ascending=directions[col])
        for col in range(n_keys)
    ]
    # np.lexsort reads its last argument as the primary key.
    sorted_idx = np.lexsort(tuple(reversed(lex_keys)))
    rank_of_group = np.empty(n_groups, dtype=int)
    rank_of_group[sorted_idx] = np.arange(n_groups)

    positions = rank_of_group[ctx.row_group_codes()]
    ordered = df.assign(_sort_pos=positions).sort_values(
        "_sort_pos", kind="mergesort",
    )
    return ordered.drop(columns=["_sort_pos"]).reset_index(drop=True)
