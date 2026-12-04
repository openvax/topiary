"""Arithmetic, transform, aggregation, comparison, and boolean DSL nodes."""

from __future__ import annotations

import math
import operator

import numpy as np
import pandas as pd

from .base import DSLNode, _as_node, _fmt_num
from .context import EvalContext
from .fields import Field
from .kinds import kind_value


# =============================================================================
# BinOp / UnaryOp — arithmetic composition
# =============================================================================


_OP_SYMBOLS = {
    operator.add: "+", operator.sub: "-",
    operator.mul: "*", operator.truediv: "/",
    operator.pow: "**",
}

_OP_PREC = {
    operator.add: 1, operator.sub: 1,
    operator.mul: 2, operator.truediv: 2,
    operator.pow: 3,
}


def _op_prec(op):
    return _OP_PREC.get(op, 0)


class BinOp(DSLNode):
    """Binary arithmetic: ``left op right`` applied elementwise."""

    __slots__ = ("left", "right", "op")

    def __init__(self, left: DSLNode, right: DSLNode, op):
        self.left = left
        self.right = right
        self.op = op

    def eval(self, ctx: EvalContext) -> pd.Series:
        a = self.left.eval(ctx)
        b = self.right.eval(ctx)
        # Coerce booleans to numeric when mixing with numeric
        if a.dtype == bool and b.dtype != bool:
            a = a.astype(float)
        if b.dtype == bool and a.dtype != bool:
            b = b.astype(float)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return self.op(a, b)

    def child_nodes(self):
        return [self.left, self.right]

    def __repr__(self):
        sym = _OP_SYMBOLS.get(self.op, "?")
        left_str = repr(self.left)
        right_str = repr(self.right)
        # Powers associate to the right; all other arithmetic associates to
        # the left. Preserve the actual tree even for + and *: floating-point
        # rounding and overflow make regrouping observably different.
        if isinstance(self.left, BinOp) and (
            _op_prec(self.left.op) < _op_prec(self.op)
            or self.op is operator.pow and self.left.op is operator.pow
        ):
            left_str = f"({left_str})"
        if isinstance(self.right, BinOp) and (
            _op_prec(self.right.op) < _op_prec(self.op)
            or _op_prec(self.right.op) == _op_prec(self.op) and self.op is not operator.pow
        ):
            right_str = f"({right_str})"
        # Comparisons have lower precedence than arithmetic → parenthesize
        if isinstance(self.left, (Comparison, BoolOp)):
            left_str = f"({left_str})"
        if isinstance(self.right, (Comparison, BoolOp)):
            right_str = f"({right_str})"
        return f"{left_str} {sym} {right_str}"

    def to_ast_string(self):
        sym = _OP_SYMBOLS.get(self.op, "?")
        return f"BinOp({self.left.to_ast_string()}, {sym!r}, {self.right.to_ast_string()})"


_UNARY_NAMES = {
    abs: "abs", math.log: "log", math.log2: "log2",
    math.log10: "log10", math.log1p: "log1p",
    math.exp: "exp", math.sqrt: "sqrt",
}

_UNARY_NP = {
    abs: np.abs,
    math.log: np.log,
    math.log2: np.log2,
    math.log10: np.log10,
    math.log1p: np.log1p,
    math.exp: np.exp,
    math.sqrt: np.sqrt,
}


class UnaryOp(DSLNode):
    """Apply a unary function elementwise."""

    __slots__ = ("inner", "fn")

    def __init__(self, inner: DSLNode, fn):
        self.inner = inner
        self.fn = fn

    def child_nodes(self):
        return [self.inner]

    def eval(self, ctx: EvalContext) -> pd.Series:
        vals = self.inner.eval(ctx)
        npfn = _UNARY_NP.get(self.fn)
        if npfn is None:
            return vals.map(
                lambda v: float("nan") if v is None or (
                    isinstance(v, float) and math.isnan(v)
                ) else float(self.fn(v))
            )
        with np.errstate(divide="ignore", invalid="ignore"):
            result = npfn(vals)
        if isinstance(result, pd.Series):
            return result
        return pd.Series(result, index=vals.index)

    def __repr__(self):
        name = _UNARY_NAMES.get(self.fn)
        if name == "abs":
            return f"abs({repr(self.inner)})"
        if name:
            return f"({self.inner!r}).{name}()"
        return f"({self.inner!r}).<?>()"

    def to_ast_string(self):
        name = _UNARY_NAMES.get(self.fn, "<?>")
        return f"UnaryOp({self.inner.to_ast_string()}, {name!r})"


# =============================================================================
# Gaussian CDF / survival / logistic / clip
# =============================================================================


_ERF_UFUNC = np.frompyfunc(math.erf, 1, 1)


def _gauss_cdf(x):
    """Standard Gaussian CDF of a scalar (kept for test compat)."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _gauss_cdf_vec(values: pd.Series) -> pd.Series:
    """Vectorized Gaussian CDF of a pd.Series; preserves the index."""
    arr = values.to_numpy(dtype=float, na_value=np.nan)
    result = np.empty_like(arr)
    mask = ~np.isnan(arr)
    # frompyfunc returns object arrays; cast back to float
    if mask.any():
        transformed = np.asarray(_ERF_UFUNC(arr[mask] / math.sqrt(2.0)), dtype=float)
        result[mask] = 0.5 * (1.0 + transformed)
    result[~mask] = np.nan
    return pd.Series(result, index=values.index)


class NormExpr(DSLNode):
    """Gaussian CDF of an inner expression (ascending)."""

    __slots__ = ("inner", "mean", "std")

    def __init__(self, inner: DSLNode, mean, std):
        self.inner = inner
        self.mean = float(mean)
        self.std = float(std)

    def child_nodes(self):
        return [self.inner]

    def eval(self, ctx: EvalContext) -> pd.Series:
        vals = self.inner.eval(ctx)
        if self.std == 0:
            return pd.Series(np.nan, index=vals.index)
        z = (vals - self.mean) / self.std
        return _gauss_cdf_vec(z)

    def __repr__(self):
        return (
            f"({self.inner!r}).ascending_cdf"
            f"({_fmt_num(self.mean)}, {_fmt_num(self.std)})"
        )

    def to_ast_string(self):
        return (
            f"AscendingCDF({self.inner.to_ast_string()}, "
            f"mean={_fmt_num(self.mean)}, std={_fmt_num(self.std)})"
        )


class SurvivalExpr(DSLNode):
    """Gaussian survival (1 - CDF): descending."""

    __slots__ = ("inner", "mean", "std")

    def __init__(self, inner: DSLNode, mean, std):
        self.inner = inner
        self.mean = float(mean)
        self.std = float(std)

    def child_nodes(self):
        return [self.inner]

    def eval(self, ctx: EvalContext) -> pd.Series:
        vals = self.inner.eval(ctx)
        if self.std == 0:
            return pd.Series(np.nan, index=vals.index)
        z = (vals - self.mean) / self.std
        return 1.0 - _gauss_cdf_vec(z)

    def __repr__(self):
        return (
            f"({self.inner!r}).descending_cdf"
            f"({_fmt_num(self.mean)}, {_fmt_num(self.std)})"
        )

    def to_ast_string(self):
        return (
            f"DescendingCDF({self.inner.to_ast_string()}, "
            f"mean={_fmt_num(self.mean)}, std={_fmt_num(self.std)})"
        )


class LogisticExpr(DSLNode):
    """Logistic sigmoid: lower input → higher output."""

    __slots__ = ("inner", "midpoint", "width")

    def __init__(self, inner: DSLNode, midpoint, width):
        self.inner = inner
        self.midpoint = float(midpoint)
        self.width = float(width)

    def child_nodes(self):
        return [self.inner]

    def eval(self, ctx: EvalContext) -> pd.Series:
        vals = self.inner.eval(ctx)
        if self.width == 0:
            return pd.Series(np.nan, index=vals.index)
        z = (vals - self.midpoint) / self.width
        # Clip to avoid overflow in exp; 700 is near the float max exponent
        z_clipped = z.clip(lower=-700, upper=700)
        with np.errstate(over="ignore"):
            result = 1.0 / (1.0 + np.exp(z_clipped))
        return result

    def __repr__(self):
        return (
            f"({self.inner!r}).logistic"
            f"({_fmt_num(self.midpoint)}, {_fmt_num(self.width)})"
        )

    def to_ast_string(self):
        return (
            f"Logistic({self.inner.to_ast_string()}, "
            f"midpoint={_fmt_num(self.midpoint)}, width={_fmt_num(self.width)})"
        )


class LogisticNormalizedExpr(DSLNode):
    """Value-at-zero-normalized logistic for nonnegative inputs.

    This transform evaluates
    ``raw_logistic(x, m, w) / raw_logistic(0, m, w)``. It preserves
    Vaxrank's IC50 scoring convention: with positive ``width``, zero maps to
    1 and nonnegative values map to ``(0, 1]``. At ``x = m`` the result is
    ``0.5 / raw_logistic(0, m, w)``, not 0.5. Negative inputs are outside the
    intended domain and can produce values greater than 1.

    Parameters
    ----------
    inner : DSLNode
        Expression producing the values to transform.
    midpoint : float
        Input where the unnormalized logistic equals 0.5.
    width : float
        Scale and direction of the sigmoid. The normalized scoring contract
        assumes a positive value.
    """

    __slots__ = ("inner", "midpoint", "width")

    def __init__(self, inner: DSLNode, midpoint, width):
        self.inner = inner
        self.midpoint = float(midpoint)
        self.width = float(width)

    def child_nodes(self):
        return [self.inner]

    def eval(self, ctx: EvalContext) -> pd.Series:
        vals = self.inner.eval(ctx)
        if self.width == 0:
            return pd.Series(np.nan, index=vals.index)
        z = (vals - self.midpoint) / self.width
        z_clipped = z.clip(lower=-700, upper=700)
        with np.errstate(over="ignore"):
            raw = 1.0 / (1.0 + np.exp(z_clipped))
            # Normalize at the best input in the intended x >= 0 domain.
            norm = 1.0 / (1.0 + math.exp(-self.midpoint / self.width))
        return raw / norm

    def __repr__(self):
        return (
            f"({self.inner!r}).logistic_normalized"
            f"({_fmt_num(self.midpoint)}, {_fmt_num(self.width)})"
        )

    def to_ast_string(self):
        return (
            f"LogisticNormalized({self.inner.to_ast_string()}, "
            f"midpoint={_fmt_num(self.midpoint)}, width={_fmt_num(self.width)})"
        )


class ClipExpr(DSLNode):
    """Clamp an inner expression to [lo, hi]."""

    __slots__ = ("inner", "lo", "hi")

    def __init__(self, inner: DSLNode, lo, hi):
        self.inner = inner
        self.lo = lo
        self.hi = hi

    def child_nodes(self):
        return [self.inner]

    def eval(self, ctx: EvalContext) -> pd.Series:
        vals = self.inner.eval(ctx)
        result = vals
        if self.lo is not None:
            result = result.clip(lower=self.lo)
        if self.hi is not None:
            result = result.clip(upper=self.hi)
        return result

    def __repr__(self):
        if self.lo == 0 and self.hi is None:
            return f"({self.inner!r}).hinge()"
        return f"({self.inner!r}).clip({_fmt_num(self.lo)}, {_fmt_num(self.hi)})"

    def to_ast_string(self):
        return (
            f"Clip({self.inner.to_ast_string()}, "
            f"lo={_fmt_num(self.lo)}, hi={_fmt_num(self.hi)})"
        )


# =============================================================================
# AggExpr — vectorized row-wise aggregation over multiple expressions
# =============================================================================


class AggExpr(DSLNode):
    """Aggregate multiple expressions with a named reducer.

    Each child expression is evaluated to a Series indexed by
    ``ctx.group_index``; those Series are stacked column-wise and
    reduced along axis=1 with NaN-skipping semantics.

    Supported names: ``mean``, ``geomean``, ``minimum``, ``maximum``,
    ``median``.  All reducers are vectorized via pandas / numpy;
    ``geomean`` additionally treats non-positive values as missing.
    """

    __slots__ = ("exprs", "name")

    def __init__(self, exprs, name):
        self.exprs = list(exprs)
        self.name = name

    def child_nodes(self):
        return list(self.exprs)

    def eval(self, ctx: EvalContext) -> pd.Series:
        if not self.exprs:
            return ctx.empty_series()
        columns = {str(i): e.eval(ctx) for i, e in enumerate(self.exprs)}
        df_vals = pd.DataFrame(columns, index=ctx.group_index)

        if self.name == "mean":
            return df_vals.mean(axis=1, skipna=True)
        if self.name == "minimum":
            return df_vals.min(axis=1, skipna=True)
        if self.name == "maximum":
            return df_vals.max(axis=1, skipna=True)
        if self.name == "median":
            return df_vals.median(axis=1, skipna=True)
        if self.name == "geomean":
            arr = df_vals.to_numpy(dtype=float)
            # Treat non-positive values as missing so log() is well-defined.
            positive = np.where(arr > 0, arr, np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                log_mean = np.nanmean(np.log(positive), axis=1)
            return pd.Series(np.exp(log_mean), index=df_vals.index)

        raise ValueError(f"Unknown aggregator {self.name!r}")

    def __repr__(self):
        args = ", ".join(repr(e) for e in self.exprs)
        return f"{self.name}({args})"

    def to_ast_string(self):
        args = ", ".join(e.to_ast_string() for e in self.exprs)
        return f"Agg({self.name!r}, {args})"


def mean(*exprs):
    """Arithmetic mean of expressions. NaN values are skipped."""
    return AggExpr([_as_node(e) for e in exprs], "mean")


def geomean(*exprs):
    """Geometric mean. NaN and non-positive values are skipped."""
    return AggExpr([_as_node(e) for e in exprs], "geomean")


def minimum(*exprs):
    """Minimum of expressions. NaN values are skipped."""
    return AggExpr([_as_node(e) for e in exprs], "minimum")


def maximum(*exprs):
    """Maximum of expressions. NaN values are skipped."""
    return AggExpr([_as_node(e) for e in exprs], "maximum")


def median(*exprs):
    """Median of expressions. NaN values are skipped."""
    return AggExpr([_as_node(e) for e in exprs], "median")

# =============================================================================
# Comparison — returns a boolean Series
# =============================================================================


_CMP_SYMBOLS = {
    operator.le: "<=",
    operator.ge: ">=",
    operator.lt: "<",
    operator.gt: ">",
    operator.eq: "==",
    operator.ne: "!=",
}

_AGG_OPS = (operator.lt, operator.le, operator.gt, operator.ge)


def _collect_unqualified_kinds(node):
    """Canonical kind values of every unqualified Field ref in *node*."""
    kinds = set()
    stack = [node]
    while stack:
        n = stack.pop()
        if n is None:
            continue
        if isinstance(n, Field) and n.method is None:
            kinds.add(kind_value(n.kind))
        stack.extend(n.child_nodes())
    return kinds


class Comparison(DSLNode):
    """Pointwise comparison between two DSL nodes.

    Returns a boolean-valued Series.  Composes with arithmetic
    (``True`` → 1, ``False`` → 0) and with boolean operators.
    """

    __slots__ = ("left", "op", "right")

    def __init__(self, left: DSLNode, op, right: DSLNode):
        self.left = left
        self.op = op
        self.right = right

    def child_nodes(self):
        return [self.left, self.right]

    def eval(self, ctx: EvalContext) -> pd.Series:
        if self._should_auto_aggregate(ctx):
            result = self._auto_aggregate(ctx)
            if result is not None:
                return result
        a = self.left.eval(ctx)
        b = self.right.eval(ctx)
        # pandas comparison returns False for NaN comparisons — matches
        # the intended "missing values fail the filter" behavior.
        return self._compare(a, b, ctx)

    def _compare(self, left, right, ctx):
        result = self.op(left, right)
        if not ctx.preserve_unknown:
            return result
        valid = np.isfinite(left.to_numpy(dtype=float, na_value=np.nan)) & np.isfinite(
            right.to_numpy(dtype=float, na_value=np.nan))
        return result.astype("boolean").where(valid)

    def _should_auto_aggregate(self, ctx):
        """Gate check for the narrow auto-aggregation scope (issue #118).

        Fires only when the comparison is evaluated as a filter (not in
        sort, not in scalar score arithmetic), the operator is a
        directional inequality, and we haven't already entered the
        per-method binding loop (no override set).

        `default_methods` (issue #140) takes precedence: if every
        unqualified kind reference in this comparison has a default,
        `Field.eval` will resolve it cleanly without ambiguity — skip
        auto-agg so the explicit user choice wins.
        """
        if not (
            ctx.filter_context
            and ctx._method_override is None
            and self.op in _AGG_OPS
        ):
            return False
        if ctx.default_methods:
            kinds = (
                _collect_unqualified_kinds(self.left)
                | _collect_unqualified_kinds(self.right)
            )
            if kinds and kinds.issubset(ctx.default_methods):
                return False
        return True

    def _auto_aggregate(self, ctx):
        """Try to auto-aggregate across methods for this comparison.

        Returns a boolean ``pd.Series`` indexed by ``ctx.group_index``
        on success, or ``None`` to signal the caller should fall back
        to strict per-side eval (which raises the ambiguity error
        when warranted).
        """
        kinds = _collect_unqualified_kinds(self.left) | _collect_unqualified_kinds(
            self.right
        )
        if len(kinds) != 1:
            return None
        kind_val = next(iter(kinds))

        df = ctx.df
        if df.empty or "kind" not in df.columns:
            return None
        kind_rows = df[df["kind"] == kind_val]
        if "prediction_method_name" not in kind_rows.columns:
            return None
        methods = sorted(
            kind_rows["prediction_method_name"].dropna().unique()
        )
        if len(methods) <= 1:
            return None

        left_per_method = []
        right_per_method = []
        saved_override = ctx._method_override
        try:
            for m in methods:
                ctx._method_override = (kind_val, m)
                left_per_method.append(self.left.eval(ctx))
                right_per_method.append(self.right.eval(ctx))
        finally:
            ctx._method_override = saved_override

        left_df = pd.concat(left_per_method, axis=1)
        right_df = pd.concat(right_per_method, axis=1)

        # For "lower is better" comparisons (<, <=), aggregate the LHS
        # with nanmin and the RHS with nanmax — giving the "any method
        # satisfies" interpretation the issue specifies.  Mirrored for
        # >, >=.
        if self.op in (operator.lt, operator.le):
            left_agg = left_df.min(axis=1, skipna=True)
            right_agg = right_df.max(axis=1, skipna=True)
        else:
            left_agg = left_df.max(axis=1, skipna=True)
            right_agg = right_df.min(axis=1, skipna=True)

        return self._compare(left_agg, right_agg, ctx)

    def __repr__(self):
        sym = _CMP_SYMBOLS.get(self.op, "?")
        left_str = repr(self.left)
        right_str = repr(self.right)
        # The grammar accepts one comparison at a time, so nested
        # comparisons need parentheses just like boolean children.
        if isinstance(self.left, (Comparison, BoolOp)):
            left_str = f"({left_str})"
        if isinstance(self.right, (Comparison, BoolOp)):
            right_str = f"({right_str})"
        return f"{left_str} {sym} {right_str}"

    def to_ast_string(self):
        sym = _CMP_SYMBOLS.get(self.op, "?")
        return (
            f"Comparison({self.left.to_ast_string()}, {sym!r}, "
            f"{self.right.to_ast_string()})"
        )


# =============================================================================
# BoolOp — AND / OR / NOT over boolean-valued DSL nodes
# =============================================================================


_BOOL_SYMBOLS = {
    operator.and_: "&",
    operator.or_: "|",
    operator.invert: "~",
}


class BoolOp(DSLNode):
    """Boolean combinator over 1+ boolean-valued DSL nodes."""

    __slots__ = ("op", "children")

    def __init__(self, op, children):
        self.op = op
        self.children = list(children)

    def child_nodes(self):
        return list(self.children)

    def eval(self, ctx: EvalContext) -> pd.Series:
        # Policy: NaN is treated as False.  Naive `astype(bool)` coerces
        # NaN / None to True (any object is truthy), so we explicitly
        # map NaN → False per-dtype before applying the boolean op.
        convert = (lambda value: value.astype("boolean")) if ctx.preserve_unknown else _as_bool_series
        if self.op is operator.invert:
            return ~convert(self.children[0].eval(ctx))
        values = [convert(c.eval(ctx)) for c in self.children]
        if self.op is operator.and_:
            result = values[0]
            for v in values[1:]:
                result = result & v
            return result
        if self.op is operator.or_:
            result = values[0]
            for v in values[1:]:
                result = result | v
            return result
        raise ValueError(f"Unknown boolean op: {self.op!r}")

    def __repr__(self):
        if self.op is operator.invert:
            inner = self.children[0]
            inner_str = repr(inner)
            # ~ binds tighter than comparison & boolean combinators in
            # the parser grammar, so wrap anything that isn't a bare
            # atom / unary-invert.
            if isinstance(inner, (BinOp, Comparison, BoolOp)):
                if not (isinstance(inner, BoolOp) and inner.op is operator.invert):
                    inner_str = f"({inner_str})"
            return f"~{inner_str}"
        sym = _BOOL_SYMBOLS.get(self.op, "?")
        parts = []
        for c in self.children:
            s = repr(c)
            # Parenthesize lower-precedence boolean children (| inside &)
            if isinstance(c, BoolOp) and c.op is operator.or_ and self.op is operator.and_:
                s = f"({s})"
            parts.append(s)
        return f" {sym} ".join(parts)

    def to_ast_string(self):
        if self.op is operator.invert:
            return f"Not({self.children[0].to_ast_string()})"
        name = "And" if self.op is operator.and_ else "Or"
        args = ", ".join(c.to_ast_string() for c in self.children)
        return f"{name}({args})"


def _as_bool_series(s: pd.Series) -> pd.Series:
    """Coerce a Series to bool under the NaN → False policy.

    Straight ``astype(bool)`` turns NaN / None into True (non-empty
    object → truthy), which violates the policy used by ``apply_filter``.
    Dispatches per-dtype to stay numpy-native on common cases.
    """
    if s.dtype == bool:
        return s
    if s.dtype.kind == "f":
        arr = s.to_numpy()
        return pd.Series((arr != 0) & ~np.isnan(arr), index=s.index)
    if s.dtype.kind in "iu":
        return s.astype(bool)

    def _bool_of(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return False
        return bool(v)
    return s.map(_bool_of).astype(bool)


def _combine_bool(op, left: DSLNode, right: DSLNode) -> BoolOp:
    """Build a BoolOp, flattening when the child has the same op."""
    children = []
    for node in (left, right):
        if isinstance(node, BoolOp) and node.op is op:
            children.extend(node.children)
        else:
            children.append(node)
    return BoolOp(op, children)
