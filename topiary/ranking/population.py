"""Report-wide transforms over evaluated occurrence values, never raw rows."""

import math

import numpy as np
import pandas as pd

from .context import _missing_column_error, _prediction_field_values_by_codes
from .nodes import (
    AlleleMetadata, Column, DSLNode, _as_node, is_stated, stated_values,
)


def _one_sample(ctx):
    if ctx._one_sample_verified:
        return
    df = ctx.df
    for name in ('sample_name', 'candidate_sample', 'patient_id'):
        if name in df.columns:
            uniques = pd.unique(df[name].to_numpy(copy=False))
            stated = [v for v in uniques if is_stated(v)]
            if len(stated) > 1 and pd.Series(stated, dtype=object).nunique() > 1:
                raise ValueError('Population transforms require one sample per evaluation partition')
    ctx._one_sample_verified = True


class ZScore(DSLNode):
    """Standardize evaluated occurrence values in one sample.

    Parameters
    ----------
    inner : DSLNode
        Numeric expression. Nonfinite observations remain missing.
    by : BestAlleleField or Column, optional
        Group by a best-allele label or categorical column. Unknown labels
        remain unscored. Omit to use the entire evaluation partition.

    Returns
    -------
    ZScore
        Expression using population SD. Constant groups (including a
        singleton) contribute zero for their finite values.
    """

    def __init__(self, inner, by=None):
        from .fields import BestAlleleField

        if by is not None and not isinstance(by, (Column, AlleleMetadata)) and not (
            isinstance(by, BestAlleleField) and by.return_allele
        ):
            raise ValueError("zscore grouping requires a column, allele metadata accessor, or best allele label")
        self.inner, self.by = _as_node(inner), by

    def eval(self, ctx):
        _one_sample(ctx)
        values = self.inner.eval(ctx).astype(float)
        values = values.where(np.isfinite(values))
        if self.by is None:
            sd = values.std(ddof=0)
            if pd.notna(sd) and sd == 0:
                return values * 0.0
            return (values - values.mean()) / sd
        if isinstance(self.by, Column):
            if self.by.col_name not in ctx.df.columns:
                raise _missing_column_error(self.by.col_name, ctx.df.columns)
            if self.by.col_name in ctx.group_keys:
                raw_keys = (
                    ctx.group_index
                    if len(ctx.group_keys) == 1
                    else ctx.group_index.get_level_values(self.by.col_name)
                )
                key_series = pd.Series(raw_keys, index=values.index)
                keys = key_series.where(stated_values(key_series))
            else:
                labels = ctx.df[self.by.col_name]
                groups = labels.where(stated_values(labels)).groupby(ctx.row_group_codes())
                if (groups.nunique() > 1).any():
                    raise ValueError(f"Conflicting zscore group labels for {self.by.col_name}")
                keys = groups.first().reindex(range(len(values))).set_axis(values.index)
        else:
            keys = self.by.eval(ctx)
        grouped = values.groupby(keys)
        sd = grouped.transform("std", ddof=0)
        return ((values - grouped.transform("mean")) / sd).mask(sd.eq(0) & values.notna(), 0.0)

    def child_nodes(self):
        return [self.inner] if self.by is None else [self.inner, self.by]

    def __repr__(self):
        arg = "" if self.by is None else repr(self.by)
        return f"({self.inner!r}).zscore({arg})"

    def to_ast_string(self):
        return "ZScore(" + ", ".join(n.to_ast_string() for n in self.child_nodes()) + ")"


class PopulationQuantile(DSLNode):
    """Broadcast a linearly interpolated quantile within one sample.

    Parameters
    ----------
    inner : DSLNode
        Numeric expression evaluated once per occurrence group.
    q : float
        Quantile between 0 and 1, inclusive.
    where : DSLNode, optional
        Include only groups satisfying this boolean expression.

    Returns
    -------
    PopulationQuantile
        Expression returning the same cutoff for all groups. An empty
        subset or absence of finite observations gives missing values.
    """

    def __init__(self, inner, q, where=None):
        if isinstance(q, bool) or not isinstance(q, (int, float)) or not 0 <= q <= 1:
            raise ValueError("q must be a number between 0 and 1")
        if where is not None and not isinstance(where, DSLNode):
            raise ValueError("where must be a boolean expression")
        self.inner, self.q, self.where = _as_node(inner), float(q), where

    def eval(self, ctx):
        _one_sample(ctx)
        values = self.inner.eval(ctx).astype(float)
        if self.where is not None:
            mask = self.where.eval(ctx)
            if not pd.api.types.is_bool_dtype(mask):
                raise ValueError("where must be a boolean expression")
            values = values.where(mask)
        return pd.Series(values[np.isfinite(values)].quantile(self.q), index=ctx.group_index)

    def child_nodes(self):
        return [self.inner] if self.where is None else [self.inner, self.where]

    def __repr__(self):
        subset = "" if self.where is None else f", {self.where!r}"
        return f"({self.inner!r}).population_quantile({self.q!r}{subset})"

    def to_ast_string(self):
        subset = "" if self.where is None else ", " + self.where.to_ast_string()
        return f"PopulationQuantile({self.inner.to_ast_string()}, {self.q!r}{subset})"


class PopulationMaximum(DSLNode):
    """Broadcast the maximum finite occurrence value within one partition.

    Missing/nonfinite observations do not contribute. An empty or entirely
    missing population yields missing values. This is not a row aggregation:
    repeated predictions have already been resolved by the inner expression.
    Evaluate distinct reports separately; mixed named samples raise.
    """

    def __init__(self, inner):
        self.inner = _as_node(inner)

    def eval(self, ctx):
        _one_sample(ctx)
        values = self.inner.eval(ctx).astype(float)
        finite = values[np.isfinite(values)]
        return pd.Series(finite.max() if len(finite) else np.nan, index=ctx.group_index)

    def child_nodes(self):
        return [self.inner]

    def __repr__(self):
        return f'({self.inner!r}).population_max()'

    def to_ast_string(self):
        return f'PopulationMaximum({self.inner.to_ast_string()})'


class DenseRank(DSLNode):
    """Dense ranks of finite occurrence values in one report, starting at 1.

    Parameters
    ----------
    inner : DSLNode
        Numeric occurrence expression.
    ascending : bool or {0, 1}
        True places smaller values first; False places larger values first.
    missing_bottom : bool or {0, 1}
        False preserves missing/nonfinite scores. True assigns them the single
        rank after all finite values, matching pVACseq's dense bottom ranks.
    """

    def __init__(self, inner, ascending=True, missing_bottom=False):
        if ascending not in (0, 1) or missing_bottom not in (0, 1):
            raise ValueError('Dense rank direction and missing_bottom must be 0 or 1')
        self.inner = _as_node(inner)
        self.ascending = bool(ascending)
        self.missing_bottom = bool(missing_bottom)

    def eval(self, ctx):
        _one_sample(ctx)
        values = self.inner.eval(ctx).astype(float)
        values = values.where(np.isfinite(values))
        return values.rank(method='dense', ascending=self.ascending,
                           na_option='bottom' if self.missing_bottom else 'keep')

    def child_nodes(self):
        return [self.inner]

    def __repr__(self):
        return f'({self.inner!r}).dense_rank({int(self.ascending)}, {int(self.missing_bottom)})'

    def to_ast_string(self):
        return f'DenseRank({self.inner.to_ast_string()}, {self.ascending}, {self.missing_bottom})'


class FillMissing(DSLNode):
    """Explicitly replace missing numeric evidence, including an absent column.

    Contradictory evidence and ambiguous prediction models still raise. Only a
    missing arbitrary Column is treated as all missing; model lookup errors
    are never hidden. Nonfinite values remain nonfinite for domain auditing.
    """

    def __init__(self, inner, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('Missing fill must be a finite numeric constant')
        self.inner, self.value = _as_node(inner), float(value)

    def eval(self, ctx):
        if isinstance(self.inner, Column) and self.inner.col_name not in ctx.df:
            return pd.Series(self.value, index=ctx.group_index)
        return self.inner.eval(ctx).fillna(self.value)

    def child_nodes(self):
        return [self.inner]

    def __repr__(self):
        return f'({self.inner!r}).fillna({self.value!r})'

    def to_ast_string(self):
        return f'FillMissing({self.inner.to_ast_string()}, {self.value!r})'


class OrdinalRank(DSLNode):
    """Dense lexicographic ranks over numeric expressions and text columns.

    Keys sort ascending in the supplied order; negate a numeric key for the
    opposite direction. Missing values sort last. Equal key tuples share a
    rank, so input ordering never resolves ties. Column keys can carry either
    numeric values or strings, but conflicting values within an occurrence
    raise. No values or source rows are modified.
    """

    def __init__(self, *keys):
        if not keys:
            raise ValueError('ordinal_rank requires at least one key')
        self.keys = tuple(_as_node(key) for key in keys)

    def eval(self, ctx):
        _one_sample(ctx)
        n_groups = len(ctx.group_index)
        codes = ctx.row_group_codes()
        columns = []
        for node in self.keys:
            if isinstance(node, Column):
                if node.col_name not in ctx.df:
                    raise ValueError(f'Missing ordinal rank column {node.col_name!r}')
                raw_col = ctx.df[node.col_name]
                uniques = pd.unique(raw_col.to_numpy(copy=False))
                stated_uniques = [v for v in uniques if is_stated(v)]
                if stated_uniques and not all(isinstance(value, str) for value in stated_uniques):
                    series = _prediction_field_values_by_codes(
                        ctx, ctx.df, codes, node.col_name, errors='raise',
                    )
                    numeric = series.to_numpy(dtype=float, copy=False)
                    columns.append([
                        (0, float(value)) if np.isfinite(value) else (1, 0.)
                        for value in numeric.tolist()
                    ])
                    continue
                stated_mask = stated_values(raw_col).to_numpy(dtype=bool)
                if not stated_mask.any():
                    columns.append([(1, '')] * n_groups)
                    continue
                s_codes = codes[stated_mask]
                s_vals = raw_col.to_numpy(copy=False)[stated_mask]
                v_codes, v_uniques = pd.factorize(s_vals, sort=False)
                v_counts = np.bincount(s_codes, minlength=n_groups)
                if int(np.max(v_counts)) <= 1:
                    group_v = np.full(n_groups, -1, dtype=np.intp)
                    group_v[s_codes] = v_codes
                else:
                    v_min = np.full(n_groups, len(v_uniques), dtype=np.intp)
                    v_max = np.full(n_groups, -1, dtype=np.intp)
                    np.minimum.at(v_min, s_codes, v_codes)
                    np.maximum.at(v_max, s_codes, v_codes)
                    seen = v_counts > 0
                    if (v_min[seen] != v_max[seen]).any():
                        raise ValueError(f'Conflicting ordinal rank evidence in {node.col_name!r}')
                    group_v = np.where(seen, v_min, -1)
                uniq_list = v_uniques.tolist()
                columns.append([
                    (0, uniq_list[idx]) if idx >= 0 else (1, '')
                    for idx in group_v.tolist()
                ])
                continue
            series = node.eval(ctx).reindex(ctx.group_index)
            uniques = pd.unique(series.to_numpy(copy=False))
            known_uniques = [v for v in uniques if is_stated(v)]
            if known_uniques and all(isinstance(value, str) for value in known_uniques):
                columns.append([
                    (0, value) if is_stated(value) else (1, '')
                    for value in series.tolist()
                ])
            else:
                numeric = pd.to_numeric(series, errors='raise').to_numpy(dtype=float, copy=False)
                columns.append([
                    (0, float(value)) if np.isfinite(value) else (1, 0.)
                    for value in numeric.tolist()
                ])
        tuples = list(zip(*columns))
        ranks = {key: i + 1. for i, key in enumerate(sorted(set(tuples)))}
        return pd.Series([ranks[key] for key in tuples], index=ctx.group_index, dtype=float)

    def child_nodes(self):
        return list(self.keys)

    def __repr__(self):
        return 'ordinal_rank(' + ', '.join(repr(key) for key in self.keys) + ')'

    def to_ast_string(self):
        return 'OrdinalRank(' + ', '.join(key.to_ast_string() for key in self.keys) + ')'


def ordinal_rank(*keys):
    """Return an ascending lexicographic occurrence-rank DSL node.

    Parameters
    ----------
    *keys : DSLNode
        Ordered numeric expressions or Column nodes carrying text or numbers.

    Returns
    -------
    OrdinalRank
        A portable rank expression. Use ``1 / ordinal_rank(...)`` for a
        higher-is-better score. Missing keys sort last; equal keys stay tied.
    """
    return OrdinalRank(*keys)
