"""Core DSLNode base class and non-prediction leaf nodes."""

from __future__ import annotations

import math
import operator

import numpy as np
import pandas as pd

from .context import (
    EvalContext,
    _missing_column_error,
    _prediction_field_values_by_codes,
    stated_values,
)
from .kinds import split_allele_set


def _group_first_series(ctx: EvalContext, col_name: str) -> pd.Series:
    """First non-null value of *col_name* per group, using integer row codes (#985)."""
    col = ctx.df[col_name]
    first_pos = ctx.first_row_positions()
    if (first_pos >= 0).all() and col.notna().all():
        return pd.Series(col.to_numpy(copy=False)[first_pos], index=ctx.group_index)
    codes = ctx.row_group_codes()
    n_groups = len(ctx.group_index)
    return (
        col.groupby(codes, sort=False)
        .first()
        .reindex(range(n_groups))
        .set_axis(ctx.group_index)
    )


def _group_level_series(ctx: EvalContext, col_name: str) -> pd.Series | None:
    """Return *col_name* directly from ``ctx.group_index`` when it is a group key (#981)."""
    if col_name not in ctx.group_keys:
        return None
    values = (
        ctx.group_index
        if len(ctx.group_keys) == 1
        else ctx.group_index.get_level_values(col_name)
    )
    return pd.Series(values, index=ctx.group_index)


# =============================================================================
# DSLNode — unified base class
# =============================================================================


class DSLNode:
    """Base class for all DSL nodes.

    Subclasses override :meth:`eval` to return a ``pd.Series`` indexed by
    ``ctx.group_index``.  Arithmetic and comparison/boolean operators
    produce composite nodes — the tree is built lazily and evaluated on
    demand.

    Read prediction rows from :attr:`EvalContext.df` and group them by
    ``ctx.group_keys``.  Those are the keys ``ctx.group_index`` was built
    from, so a result grouped that way reindexes onto it cleanly.
    Grouping some other frame — the one you passed to ``EvalContext``,
    say — can key results to groups the index does not carry, and every
    such value reads back as ``NaN``.
    """

    # -- subclass contract --

    def eval(self, ctx: EvalContext) -> pd.Series:
        raise NotImplementedError

    def child_nodes(self) -> "list[DSLNode]":
        """Direct DSLNode children of this node.

        Leaves return ``[]``. Composite nodes return their sub-nodes in
        a stable order.  Used by generic tree walkers (e.g. column
        validation) so adding a new node type doesn't require touching
        every walker.
        """
        return []

    def to_expr_string(self) -> str:
        """Parseable DSL expression string.

        ``parse(node.to_expr_string())`` must produce a functionally
        equivalent tree for every DSLNode type.
        """
        return repr(self)

    def to_ast_string(self) -> str:
        """Canonical structural AST string for debugging / hashing."""
        return repr(self)

    # -- scalar convenience for tests and single-group frames --

    def evaluate(self, df):
        """Scalar convenience wrapper over :meth:`eval`.

        For a DataFrame with a single group, returns the scalar value.
        For empty or all-NaN inputs returns ``float("nan")``.  This is
        mainly for test-suite ergonomics; production code should build
        an :class:`EvalContext` once and call ``eval(ctx)`` directly.
        """
        if df is None:
            return float("nan")
        if isinstance(df, pd.DataFrame) and df.empty:
            return float("nan")
        result = self.eval(EvalContext(df))
        if len(result) == 0:
            return float("nan")
        val = result.iloc[0]
        if val is None:
            return float("nan")
        if isinstance(val, (bool, np.bool_)):
            return bool(val)
        if isinstance(val, float) and math.isnan(val):
            return float("nan")
        try:
            return float(val)
        except (ValueError, TypeError):
            return val

    # -- arithmetic --

    def __add__(self, other):
        from .ops import BinOp
        return BinOp(self, _as_node(other), operator.add)

    def __radd__(self, other):
        from .ops import BinOp
        return BinOp(_as_node(other), self, operator.add)

    def __sub__(self, other):
        from .ops import BinOp
        return BinOp(self, _as_node(other), operator.sub)

    def __rsub__(self, other):
        from .ops import BinOp
        return BinOp(_as_node(other), self, operator.sub)

    def __mul__(self, other):
        from .ops import BinOp
        return BinOp(self, _as_node(other), operator.mul)

    def __rmul__(self, other):
        from .ops import BinOp
        return BinOp(_as_node(other), self, operator.mul)

    def __truediv__(self, other):
        from .ops import BinOp
        return BinOp(self, _as_node(other), operator.truediv)

    def __rtruediv__(self, other):
        from .ops import BinOp
        return BinOp(_as_node(other), self, operator.truediv)

    def __neg__(self):
        from .ops import BinOp
        return BinOp(Const(-1), self, operator.mul)

    def __abs__(self):
        from .ops import UnaryOp
        return UnaryOp(self, abs)

    def __pow__(self, other):
        from .ops import BinOp
        return BinOp(self, _as_node(other), operator.pow)

    def __rpow__(self, other):
        from .ops import BinOp
        return BinOp(_as_node(other), self, operator.pow)

    # -- comparison — return Comparison (a DSLNode) --

    def __le__(self, other):
        from .ops import Comparison
        return Comparison(self, operator.le, _as_node(other))

    def __ge__(self, other):
        from .ops import Comparison
        return Comparison(self, operator.ge, _as_node(other))

    def __lt__(self, other):
        from .ops import Comparison
        return Comparison(self, operator.lt, _as_node(other))

    def __gt__(self, other):
        from .ops import Comparison
        return Comparison(self, operator.gt, _as_node(other))

    # NOTE: __eq__ / __ne__ intentionally not overridden so DSLNodes
    # remain hashable and usable in sets/dicts.  Users who want an
    # equality filter can build Comparison(node, operator.eq, ...).

    # -- boolean composition --

    def __and__(self, other):
        from .ops import _combine_bool
        return _combine_bool(operator.and_, self, _as_node(other))

    def __rand__(self, other):
        from .ops import _combine_bool
        return _combine_bool(operator.and_, _as_node(other), self)

    def __or__(self, other):
        from .ops import _combine_bool
        return _combine_bool(operator.or_, self, _as_node(other))

    def __ror__(self, other):
        from .ops import _combine_bool
        return _combine_bool(operator.or_, _as_node(other), self)

    def __invert__(self):
        from .ops import BoolOp
        return BoolOp(operator.invert, [self])

    # -- transforms --

    def ascending_cdf(self, mean=0.0, std=1.0):
        """Gaussian left CDF: higher input → higher output."""
        from .ops import NormExpr
        return NormExpr(self, mean, std)

    norm = ascending_cdf

    def descending_cdf(self, mean=0.0, std=1.0):
        """Gaussian survival (1 - CDF): lower input → higher output."""
        from .ops import SurvivalExpr
        return SurvivalExpr(self, mean, std)

    def logistic(self, midpoint=0.0, width=1.0):
        """Logistic sigmoid: lower input → higher output.

        Returns the raw sigmoid ``1/(1+exp((x-m)/w))``. Use
        :meth:`logistic_normalized` for nonnegative inputs when the score
        should equal 1 at the best possible input, ``x = 0``.
        """
        from .ops import LogisticExpr
        return LogisticExpr(self, midpoint, width)

    def logistic_normalized(self, midpoint=0.0, width=1.0):
        """Divide the logistic sigmoid by its value at ``x = 0``.

        With positive ``width`` and nonnegative inputs, the result decreases
        from 1 toward 0 and stays in ``(0, 1]``. Negative inputs can produce
        values greater than 1.
        """
        from .ops import LogisticNormalizedExpr
        return LogisticNormalizedExpr(self, midpoint, width)

    def clip(self, lo=None, hi=None):
        """Clamp value to [lo, hi]. None = unbounded."""
        from .ops import ClipExpr
        return ClipExpr(self, lo, hi)

    def hinge(self):
        """``max(0, x)``. Zeroes out negative values."""
        from .ops import ClipExpr
        return ClipExpr(self, lo=0, hi=None)

    def log(self):
        from .ops import UnaryOp
        return UnaryOp(self, math.log)

    def log2(self):
        from .ops import UnaryOp
        return UnaryOp(self, math.log2)

    def log10(self):
        from .ops import UnaryOp
        return UnaryOp(self, math.log10)

    def log1p(self):
        from .ops import UnaryOp
        return UnaryOp(self, math.log1p)

    def exp(self):
        from .ops import UnaryOp
        return UnaryOp(self, math.exp)

    def sqrt(self):
        from .ops import UnaryOp
        return UnaryOp(self, math.sqrt)

    def odds(self, max_p=0.9999):
        """Uncompressed odds ``p / (1 - p)`` with ``p = expr.clip(0.0, max_p)``."""
        from .ops import OddsExpr
        return OddsExpr(self, max_p)

    def inv_rank(self, floor=0.01):
        """Uncompressed inverse percentile rank ``1 / (max(rank, 0) + floor)``."""
        from .ops import InvRankExpr
        return InvRankExpr(self, floor)

    def zscore(self, by=None):
        """Standardize finite values, optionally within a best allele or column."""
        from .population import ZScore
        return ZScore(self, by)

    def population_quantile(self, q, where=None):
        """Broadcast a quantile of finite values, optionally over a subset."""
        from .population import PopulationQuantile
        return PopulationQuantile(self, q, where)

    def population_max(self):
        """Maximum finite value across this report's evaluated occurrences."""
        from .population import PopulationMaximum
        return PopulationMaximum(self)

    def dense_rank(self, ascending=True, missing_bottom=False):
        """Dense occurrence ranks; direction and missing handling are explicit."""
        from .population import DenseRank
        return DenseRank(self, ascending, missing_bottom)

    def fillna(self, value):
        """Explicit numeric fill for missing evidence, including absent columns."""
        from .population import FillMissing
        return FillMissing(self, value)


def _as_node(x):
    """Coerce scalars / KindAccessors to DSLNodes."""
    if isinstance(x, DSLNode):
        return x
    from .accessors import KindAccessor
    if isinstance(x, KindAccessor):
        return x.value
    if isinstance(x, bool):
        return Const(1.0 if x else 0.0)
    if isinstance(x, (int, float, np.integer, np.floating)):
        return Const(float(x))
    raise TypeError(
        f"Cannot convert {type(x).__name__} to DSLNode (value: {x!r})"
    )


# =============================================================================
# Const / Column / Field / Len / Count — leaves
# =============================================================================


class Const(DSLNode):
    """A constant scalar value."""

    __slots__ = ("val",)

    def __init__(self, val):
        self.val = float(val)

    def eval(self, ctx: EvalContext) -> pd.Series:
        return pd.Series(self.val, index=ctx.group_index, dtype=float)

    def __repr__(self):
        v = self.val
        if math.isfinite(v) and v == int(v):
            return str(int(v))
        return repr(v)

    def to_ast_string(self):
        return f"Const({_fmt_num(self.val)})"


def _fmt_num(v):
    """Format a number for repr: 500.0 → '500', 0.5 → '0.5'."""
    if v is None:
        return "None"
    if isinstance(v, float) and math.isfinite(v) and v == int(v):
        return str(int(v))
    return repr(v)


class Column(DSLNode):
    """Reference an arbitrary column in the predictions DataFrame.

    Reads one consistent numeric value per peptide-allele group. Equal repeats
    and missing values follow :func:`prediction_field_values`; contradictory
    values raise instead of selecting a row by input order. Select a model
    with a prediction field such as ``affinity['netmhcpan'].rank``, or retain
    independent observation identities in ``group_keys``.
    """

    __slots__ = ("col_name",)

    def __init__(self, col_name: str):
        self.col_name = col_name

    def eval(self, ctx: EvalContext) -> pd.Series:
        if ctx.df.empty:
            return ctx.empty_series()
        return _prediction_field_values_by_codes(
            ctx, ctx.df, ctx.row_group_codes(), self.col_name, errors="raise",
        )

    def __repr__(self):
        name = self.col_name
        is_identifier = (
            bool(name) and (name[0].isalpha() or name[0] == "_")
            and all(char.isalnum() or char == "_" for char in name)
        )
        if not is_identifier:
            name = repr(name)
        return f"column({name})"

    def to_ast_string(self):
        return f"Column({self.col_name!r})"

    # -- categorical / non-numeric equality --
    #
    # DSLNode intentionally doesn't override ``__eq__`` (keeps nodes
    # hashable for sets/dicts), and the column-eval path raises on
    # non-numeric values.  These helpers route categorical equality
    # (mhc_class, source, gene, ...) around both restrictions by
    # producing an ``IsIn`` node that reads the column raw.

    def eq(self, value) -> "IsIn":
        """Categorical equality: ``Column("mhc_class").eq("I")``."""
        return IsIn(self.col_name, [value])

    def ne(self, value) -> "IsIn":
        """Categorical inequality: ``Column("mhc_class").ne("II")``."""
        return IsIn(self.col_name, [value], negate=True)

    def includes(self, value) -> "Includes":
        """Membership in this column's delimited set — see :class:`Includes`."""
        return Includes(self.col_name, value)

    def isin(self, values) -> "IsIn":
        """Membership: ``Column("mhc_class").isin(["I", "II"])``."""
        return IsIn(self.col_name, values)


class Includes(DSLNode):
    """Membership test against a delimited set stored in one column.

    ``allele_set`` holds a comma-joined set, so asking whether a
    genotype-level prediction covers an allele is a membership question,
    not an equality one.  ``Column("allele").eq(x)`` keeps meaning
    exactly what it says — the row's ``allele`` is ``x`` — while
    ``Column("allele_set").includes(x)`` asks whether ``x`` is in the
    set the prediction was scored against.

    Comparison is by whole token, never substring: allele names prefix
    one another (``HLA-A*02:01`` is a prefix of ``HLA-A*02:010``, both
    real alleles), so a substring test reports membership that isn't
    there.  Tokens are compared as stored, so writers are responsible
    for canonical names — ``HLA-A*02:1`` will not match a stored
    ``HLA-A*02:01`` even though mhcgnomes considers them the same
    allele.
    """

    __slots__ = ("col_name", "value", "negate")

    def __init__(self, col_name: str, value, negate: bool = False):
        if not isinstance(value, str):
            raise TypeError(
                f"includes() takes one member name as a string, got "
                f"{type(value).__name__}. For several, combine with | ."
            )
        self.col_name = col_name
        self.value = value.strip()
        self.negate = negate

    def child_nodes(self):
        return []

    def __invert__(self):
        return Includes(self.col_name, self.value, negate=not self.negate)

    def eval(self, ctx: EvalContext) -> pd.Series:
        df = ctx.df
        if df.empty:
            return ctx.empty_series().astype("boolean")
        if self.col_name not in df.columns:
            raise _missing_column_error(self.col_name, df.columns)
        col = df[self.col_name]
        uniq = pd.unique(col.to_numpy(copy=False))
        member_map = {v: (self.value in split_allele_set(v)) for v in uniq}
        member = col.map(member_map).fillna(False).to_numpy(dtype=bool)
        codes = ctx.row_group_codes()
        n_groups = len(ctx.group_index)
        has_group = np.zeros(n_groups, dtype=bool)
        has_group[codes] = True
        any_member = np.zeros(n_groups, dtype=bool)
        np.logical_or.at(any_member, codes, member)
        result_arr = (~any_member & has_group) if self.negate else any_member
        result = pd.Series(result_arr, index=ctx.group_index, dtype="boolean")
        if ctx.preserve_unknown:
            known_row = stated_values(col).to_numpy(dtype=bool)
            any_known = np.zeros(n_groups, dtype=bool)
            np.logical_or.at(any_known, codes, known_row)
            result = result.where(any_known)
        return result

    def __repr__(self):
        prefix = "~" if self.negate else ""
        return f"{prefix}{Column(self.col_name)!r}.includes({self.value!r})"

    def to_expr_string(self):
        return repr(self)

    def to_ast_string(self):
        return (
            f"Includes(col={self.col_name!r}, value={self.value!r}, "
            f"negate={self.negate})"
        )


class IsIn(DSLNode):
    """Categorical membership test against scalar values.

    Unlike :class:`Comparison`, which routes through :class:`Column`'s
    numeric-cast eval path, ``IsIn`` reads the raw Series directly — either
    from a named DataFrame column (``str``) or from a categorical
    :class:`DSLNode` such as :data:`mhc_gene`, :data:`mhc_species`, or
    :data:`mhc_class` — and applies pandas ``.isin()`` so string, boolean,
    or mixed dtypes work cleanly.

    Construct directly or via ``.eq()`` / ``.ne()`` / ``.isin()`` on
    :class:`Column` or :class:`AlleleMetadata`.  Negation through ``~`` or
    the ``negate=True`` constructor kwarg.
    """

    __slots__ = ("target", "values", "negate")

    def __init__(self, target: "str | DSLNode", values, negate: bool = False):
        if not isinstance(target, (str, DSLNode)):
            raise TypeError(
                f"IsIn target must be a column name or DSLNode, got "
                f"{type(target).__name__}"
            )
        if isinstance(values, (str, int, float, bool, type(None))):
            # Scalar — wrap so .isin gets a singleton.  float covers NaN
            # too (NaN is a float in Python's type system).
            values = (values,)
        else:
            try:
                values = tuple(values)
            except TypeError as exc:
                raise TypeError(
                    f"IsIn values must be a scalar or iterable, got "
                    f"{type(values).__name__}"
                ) from exc
        self.target = target
        self.values = values
        self.negate = negate

    @property
    def col_name(self) -> "str | None":
        """Referenced column name when targeting a DataFrame column, else None."""
        return self.target if isinstance(self.target, str) else None

    def child_nodes(self):
        return [] if isinstance(self.target, str) else [self.target]

    def eval(self, ctx: EvalContext) -> pd.Series:
        df = ctx.df
        if df.empty:
            # Mirror Column.eval's empty path so the result aligns with
            # ctx.group_index regardless of whether the context happens
            # to carry a stale non-empty index.
            return ctx.empty_series().astype("boolean")
        if isinstance(self.target, str):
            if self.target not in df.columns:
                raise _missing_column_error(self.target, df.columns)
            level_vals = _group_level_series(ctx, self.target)
            if level_vals is not None:
                vals = level_vals
            else:
                vals = _group_first_series(ctx, self.target)
        else:
            vals = self.target.eval(ctx).reindex(ctx.group_index)
        mask = vals.isin(self.values)
        if self.negate:
            mask = ~mask
        if ctx.preserve_unknown:
            mask = mask.astype("boolean").where(vals.notna())
        return mask

    def __invert__(self):
        return IsIn(self.target, self.values, negate=not self.negate)

    def __repr__(self):
        # Single-value: render as .eq(v) / .ne(v).  Multi-value: render
        # as .isin([...]) or ~.isin([...]) when negated.
        # NumPy scalar reprs name constructors (np.int64(...), etc.); the
        # categorical grammar accepts literals, not Python function calls.
        scalar_types = (np.bool_, np.integer, np.floating, np.str_)
        values = [value.item() if isinstance(value, scalar_types) else value for value in self.values]
        target_repr = (
            repr(Column(self.target))
            if isinstance(self.target, str)
            else repr(self.target)
        )
        if len(values) == 1:
            method = "ne" if self.negate else "eq"
            return f"{target_repr}.{method}({values[0]!r})"
        prefix = "~" if self.negate else ""
        return f"{prefix}{target_repr}.isin({values!r})"

    def to_ast_string(self):
        name = "NotIn" if self.negate else "In"
        target_ast = (
            repr(self.target)
            if isinstance(self.target, str)
            else self.target.to_ast_string()
        )
        return f"{name}({target_ast}, {list(self.values)!r})"


class AlleleMetadata(DSLNode):
    """Base class for ``mhcgnomes``-backed MHC allele metadata DSL accessors.

    Evaluates to a categorical string Series indexed by ``ctx.group_index``
    (with ``pd.NA`` for missing, unparseable, or allele-free rows). Follows
    the same categorical contract as :class:`Column`: use ``.eq()``, ``.ne()``,
    and ``.isin()`` in Python (preserving ``DSLNode`` hashability) and either
    those methods or ``==`` / ``!=`` in :func:`topiary.ranking.parse`.
    """

    __slots__ = ()
    _dsl_name: str = ""
    _ast_name: str = ""
    _explicit_column: str | None = None

    def _derive_from_alleles(self, alleles: pd.Series) -> pd.Series:
        raise NotImplementedError

    def _group_consistent_series(
        self, raw_values: pd.Series, ctx: EvalContext,
    ) -> tuple[pd.Series, np.ndarray]:
        """Group row-level values by ``ctx.row_group_codes()`` and reject conflicts."""
        codes = ctx.row_group_codes()
        n_groups = len(ctx.group_index)
        observed = np.zeros(n_groups, dtype=bool)
        if len(codes):
            observed[codes] = True
        grouped = raw_values.groupby(codes, sort=False)
        nunique = grouped.nunique(dropna=True)
        if (nunique > 1).any():
            raise ValueError(
                f"Conflicting {self._dsl_name} values within a single group; "
                "include 'allele' in group_keys to keep alleles separate."
            )
        first = grouped.first()
        series = first.reindex(range(n_groups)).set_axis(ctx.group_index)
        return series, observed

    def _eval_from_alleles(self, ctx: EvalContext) -> pd.Series:
        if len(ctx.group_index) == 0:
            return pd.Series([], index=ctx.group_index, dtype=object)
        if "allele" in ctx.group_keys:
            raw_alleles = pd.Series(
                ctx.group_index.get_level_values("allele"),
                index=ctx.group_index,
                dtype=object,
            )
            return self._derive_from_alleles(raw_alleles)
        if "allele" not in ctx.df.columns:
            return pd.Series(pd.NA, index=ctx.group_index, dtype=object)
        derived = self._derive_from_alleles(ctx.df["allele"])
        series, _ = self._group_consistent_series(derived, ctx)
        return series

    def eval(self, ctx: EvalContext) -> pd.Series:
        if len(ctx.group_index) == 0:
            return pd.Series([], index=ctx.group_index, dtype=object)
        if self._explicit_column is not None and self._explicit_column in ctx.df.columns:
            from .kinds import stated_values

            raw_col = ctx.df[self._explicit_column]
            cleaned = raw_col.where(stated_values(raw_col), pd.NA)
            series, observed = self._group_consistent_series(cleaned, ctx)
            if not observed.all():
                derived = self._eval_from_alleles(ctx)
                series = series.where(observed, derived)
            return series
        return self._eval_from_alleles(ctx)

    def eq(self, value) -> IsIn:
        """Categorical equality: ``mhc_gene.eq("C")``."""
        return IsIn(self, [value])

    def ne(self, value) -> IsIn:
        """Categorical inequality: ``mhc_gene.ne("C")``."""
        return IsIn(self, [value], negate=True)

    def isin(self, values) -> IsIn:
        """Categorical membership: ``mhc_gene.isin(["A", "B"])``."""
        return IsIn(self, values)

    def __repr__(self):
        return self._dsl_name

    def to_ast_string(self):
        return f"{self._ast_name}()"


class AlleleGene(AlleleMetadata):
    """``mhcgnomes``-parsed MHC gene / locus name (e.g. ``"A"``, ``"C"``, ``"K"``, ``"88"``)."""

    __slots__ = ()
    _dsl_name = "mhc_gene"
    _ast_name = "AlleleGene"

    def _derive_from_alleles(self, alleles: pd.Series) -> pd.Series:
        from ..alleles import derive_mhc_gene

        return derive_mhc_gene(alleles)


class AlleleSpecies(AlleleMetadata):
    """``mhcgnomes``-parsed MHC species prefix (e.g. ``"HLA"``, ``"H2"``, ``"DLA"``, ``"Mamu"``)."""

    __slots__ = ()
    _dsl_name = "mhc_species"
    _ast_name = "AlleleSpecies"

    def _derive_from_alleles(self, alleles: pd.Series) -> pd.Series:
        from ..alleles import derive_mhc_species

        return derive_mhc_species(alleles)


class AlleleClass(AlleleMetadata):
    """MHC class accessor (``"I"`` / ``"II"``), column-first with ``mhcgnomes`` fallback.

    Reads an explicit ``mhc_class`` column when present (matching existing
    pVACseq and annotated tables), validating intra-group consistency and
    deriving via :func:`topiary.derive_mhc_class` for projected allele groups
    or frames without a ``mhc_class`` column.
    """

    __slots__ = ()
    _dsl_name = "mhc_class"
    _ast_name = "AlleleClass"
    _explicit_column = "mhc_class"

    def _derive_from_alleles(self, alleles: pd.Series) -> pd.Series:
        from ..alleles import derive_mhc_class

        return derive_mhc_class(alleles)


#: ``mhcgnomes``-backed MHC gene accessor (e.g. ``where(mhc_gene.eq("C"), 0.35, 1.0)``).
mhc_gene = AlleleGene()

#: ``mhcgnomes``-backed MHC species prefix accessor (e.g. ``mhc_species.eq("HLA")``).
mhc_species = AlleleSpecies()

#: MHC class accessor (``"I"`` / ``"II"``), column-first with ``mhcgnomes`` fallback.
mhc_class = AlleleClass()

class Len(DSLNode):
    """Peptide length, read from a precomputed ``peptide_length`` column."""

    __slots__ = ("scope",)

    def __init__(self, scope: str = ""):
        self.scope = scope

    def eval(self, ctx: EvalContext) -> pd.Series:
        col = self.scope + "peptide_length"
        if ctx.df.empty or col not in ctx.df.columns:
            return ctx.empty_series()
        vals = _group_first_series(ctx, col)
        result = vals.astype(float)
        if self.scope == "" and result.isna().any():
            peptides = _group_level_series(ctx, "peptide")
            if peptides is not None:
                fallback = peptides.map(
                    lambda p: float(len(p)) if isinstance(p, str) and p else float("nan")
                ).astype(float)
                result = result.where(result.notna(), fallback)
        return result

    def __repr__(self):
        if self.scope:
            return f"{self.scope.rstrip('_')}.len"
        return "len"


class Count(DSLNode):
    """Count occurrences of amino acid character(s) in the peptide string."""

    __slots__ = ("chars", "scope")

    def __init__(self, chars: str, scope: str = ""):
        if not chars:
            raise ValueError("count() requires at least one amino acid character")
        self.chars = chars.upper()
        self.scope = scope

    def eval(self, ctx: EvalContext) -> pd.Series:
        peptide_col = self.scope + "peptide" if self.scope else "peptide"
        if ctx.df.empty or peptide_col not in ctx.df.columns:
            return ctx.empty_series()
        peptides = _group_level_series(ctx, peptide_col)
        if peptides is None:
            peptides = _group_first_series(ctx, peptide_col)
        chars = self.chars

        def _count_chars(p):
            if not isinstance(p, str) or not p:
                return float("nan")
            return float(sum(p.count(c) for c in chars))

        return peptides.map(_count_chars).astype(float)

    def __repr__(self):
        scope_str = self.scope.rstrip("_") + "." if self.scope else ""
        return f"{scope_str}count('{self.chars}')"


class PeptideProperty(DSLNode):
    """Amino-acid property of the peptide string as a DSL node.

    The peptide string is uniform within a peptide-allele group, so
    we take ``.first()`` per group, hand the resulting Series to the
    registered compute function, and reindex back onto
    ``ctx.group_index``. Groups whose peptide is missing or empty
    come out as NaN.

    The node always recomputes from the ``peptide`` column. It does
    not pick up columns previously materialized by
    :func:`topiary.properties.add_peptide_properties` — if you've
    already written those columns and want to skip the recompute,
    reference them through :class:`Column`.
    """

    __slots__ = ("name", "compute_fn", "scope")

    def __init__(self, name: str, compute_fn, scope: str = ""):
        self.name = name
        self.compute_fn = compute_fn
        self.scope = scope

    def eval(self, ctx: EvalContext) -> pd.Series:
        peptide_col = self.scope + "peptide" if self.scope else "peptide"
        if ctx.df.empty or peptide_col not in ctx.df.columns:
            return ctx.empty_series()
        peptides = _group_level_series(ctx, peptide_col)
        if peptides is None:
            peptides = _group_first_series(ctx, peptide_col)
        valid = peptides.notna() & peptides.astype(str).str.len().gt(0)
        result = pd.Series(np.nan, index=ctx.group_index, dtype=float)
        if valid.any():
            computed = self.compute_fn(peptides[valid].astype(str))
            result.loc[valid] = pd.to_numeric(computed, errors="coerce").to_numpy(
                dtype=float, na_value=np.nan
            )
        return result

    def __repr__(self):
        scope_str = self.scope.rstrip("_") + "." if self.scope else ""
        return f"{scope_str}{self.name}"
