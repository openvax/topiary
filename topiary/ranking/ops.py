"""Arithmetic, transform, aggregation, comparison, and boolean DSL nodes."""

from __future__ import annotations

import math
from numbers import Real
import operator

import numpy as np
import pandas as pd

from .base import DSLNode, _as_node, _fmt_num
from .context import EvalContext
from .fields import Field
from .kinds import kind_value

DEFAULT_ODDS_MAX_P = 0.9999
DEFAULT_INV_RANK_FLOOR = 0.01


def _validate_finite_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return num


def _validate_weights(weights, n_exprs: int) -> "tuple[float, ...] | None":
    if weights is None:
        return None
    if isinstance(weights, (str, bytes)):
        raise ValueError(f"weights must be a sequence of numbers, got {type(weights).__name__}")
    try:
        items = list(weights)
    except TypeError as exc:
        raise ValueError(
            f"weights must be a sequence of numbers, got {type(weights).__name__}"
        ) from exc
    if n_exprs == 0:
        raise ValueError("weights requires at least one expression")
    if len(items) != n_exprs:
        raise ValueError(
            f"weights length ({len(items)}) must match number of expressions ({n_exprs})"
        )
    parsed: list[float] = []
    for raw in items:
        w = _validate_finite_float("weight", raw)
        if w < 0.0:
            raise ValueError(f"weights must be non-negative, got {raw!r}")
        parsed.append(w)
    if not any(w > 0.0 for w in parsed):
        raise ValueError("weights must contain at least one strictly positive value")
    return tuple(parsed)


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
        # BinOp is strictly arithmetic (+, -, *, /, **): coerce numpy bool and
        # pandas nullable boolean operands to float so (c1) + (c2) counts hits
        # (2.0, not True) and (c1) - (c2) works under preserve_unknown (#981).
        if pd.api.types.is_bool_dtype(a.dtype):
            a = pd.Series(a.to_numpy(dtype=float, na_value=np.nan), index=a.index)
        if pd.api.types.is_bool_dtype(b.dtype):
            b = pd.Series(b.to_numpy(dtype=float, na_value=np.nan), index=b.index)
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


class OddsExpr(DSLNode):
    """Uncompressed odds ``p / (1 - p)`` with ``p = expr.clip(0.0, max_p)`` (#861).

    Prevents sigmoid saturation near ``1.0`` from compressing odds gaps when
    multiplying presentation probability by abundance.
    """

    __slots__ = ("inner", "max_p")

    def __init__(self, inner: DSLNode, max_p: float = DEFAULT_ODDS_MAX_P):
        mp = _validate_finite_float("max_p", max_p)
        if not (0.0 < mp < 1.0):
            raise ValueError(f"max_p must be strictly between 0 and 1, got {max_p!r}")
        self.inner = _as_node(inner)
        self.max_p = mp

    def child_nodes(self):
        return [self.inner]

    def eval(self, ctx: EvalContext) -> pd.Series:
        vals = self.inner.eval(ctx).astype(float)
        clipped = vals.clip(lower=0.0, upper=self.max_p)
        with np.errstate(divide="ignore", invalid="ignore"):
            return clipped / (1.0 - clipped)

    def __repr__(self):
        return f"({self.inner!r}).odds({_fmt_num(self.max_p)})"

    def to_ast_string(self):
        return f"Odds({self.inner.to_ast_string()}, max_p={_fmt_num(self.max_p)})"


def odds(expr, max_p: float = DEFAULT_ODDS_MAX_P) -> OddsExpr:
    """Standalone uncompressed odds transform ``p / (1 - p)`` with ``p = clip(expr, 0, max_p)``.

    Parameters
    ----------
    expr : DSLNode or KindAccessor or number
        Probability expression on ``[0, 1]`` (e.g. ``Presentation["mhcflurry"].score``).
    max_p : float, default 0.9999
        Upper clip strictly between ``0`` and ``1`` preventing division by zero.

    Returns
    -------
    OddsExpr
        Uncompressed odds DSL node identical to ``expr.odds(max_p)``.
    """
    return OddsExpr(expr, max_p=max_p)


class InvRankExpr(DSLNode):
    """Uncompressed inverse percentile-rank ``1 / (max(rank, 0) + floor)`` (#861).

    Assumes percentile ranks on ``0..100`` (default ``floor=0.01`` corresponds
    to top 0.01%). Composes identically with ``geomean`` (Soft-AND) and
    ``mean`` (Soft-OR).
    """

    __slots__ = ("inner", "floor")

    def __init__(self, inner: DSLNode, floor: float = DEFAULT_INV_RANK_FLOOR):
        fl = _validate_finite_float("floor", floor)
        if fl <= 0.0:
            raise ValueError(f"floor must be strictly positive, got {floor!r}")
        self.inner = _as_node(inner)
        self.floor = fl

    def child_nodes(self):
        return [self.inner]

    def eval(self, ctx: EvalContext) -> pd.Series:
        vals = self.inner.eval(ctx).astype(float)
        floored = vals.clip(lower=0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return 1.0 / (floored + self.floor)

    def __repr__(self):
        return f"({self.inner!r}).inv_rank({_fmt_num(self.floor)})"

    def to_ast_string(self):
        return f"InvRank({self.inner.to_ast_string()}, floor={_fmt_num(self.floor)})"


def inv_rank(expr, floor: float = DEFAULT_INV_RANK_FLOOR) -> InvRankExpr:
    """Standalone inverse percentile-rank transform ``1 / (max(r, 0) + floor)``.

    Parameters
    ----------
    expr : DSLNode or KindAccessor or number
        Percentile-rank expression (e.g. ``Presentation["mhcflurry"].rank``).
    floor : float, default 0.01
        Strictly positive stabilizing floor added to ``max(r, 0)``.

    Returns
    -------
    InvRankExpr
        Inverse-rank DSL node identical to ``expr.inv_rank(floor)``.
    """
    return InvRankExpr(expr, floor=floor)


class WhereExpr(DSLNode):
    """Vectorized conditional selection ``where(cond, true_expr, false_expr)`` (#860).

    Selects ``true_expr`` where *cond* evaluates to ``True`` (or ``1``) and
    ``false_expr`` where *cond* evaluates to ``False``, ``0``, or missing
    (``NaN`` / ``pd.NA``, including under ``preserve_unknown=True``).
    """

    __slots__ = ("cond", "true_expr", "false_expr")

    def __init__(self, cond, true_expr, false_expr):
        if isinstance(cond, (bool, np.bool_)):
            raise TypeError(
                f"where() condition must be a DSL boolean expression, got bool {cond!r}. "
                "DSLNode keeps Python equality; use .eq(), .ne(), or .isin() in Python "
                "(e.g. mhc_gene.eq('C')) or string DSL 'where(mhc_gene == \"C\", ...)'."
            )
        self.cond = _as_node(cond)
        self.true_expr = _as_node(true_expr)
        self.false_expr = _as_node(false_expr)

    def child_nodes(self):
        return [self.cond, self.true_expr, self.false_expr]

    def eval(self, ctx: EvalContext) -> pd.Series:
        if len(ctx.group_index) == 0:
            return ctx.empty_series()
        cond_vals = self.cond.eval(ctx).reindex(ctx.group_index)
        if pd.api.types.is_bool_dtype(cond_vals.dtype):
            mask = cond_vals.fillna(False).to_numpy(dtype=bool)
        else:
            try:
                arr = cond_vals.to_numpy(dtype=float, na_value=np.nan)
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    f"where() condition produced non-boolean values ({exc})."
                ) from exc
            finite = arr[~np.isnan(arr)]
            bad = finite[(finite != 0.0) & (finite != 1.0)]
            if len(bad) > 0:
                raise ValueError(
                    f"where() condition produced non-boolean value {bad[0]!r}; "
                    "pass a boolean comparison or .eq()/.ne()/.isin() predicate."
                )
            mask = arr == 1.0

        t_vals = self.true_expr.eval(ctx).reindex(ctx.group_index)
        f_vals = self.false_expr.eval(ctx).reindex(ctx.group_index)
        if pd.api.types.is_bool_dtype(t_vals.dtype) and pd.api.types.is_bool_dtype(f_vals.dtype):
            if ctx.preserve_unknown:
                t_nullable = t_vals.astype("boolean")
                f_nullable = f_vals.astype("boolean")
                return t_nullable.where(mask, f_nullable)
            t_bool = t_vals.fillna(False).to_numpy(dtype=bool)
            f_bool = f_vals.fillna(False).to_numpy(dtype=bool)
            return pd.Series(np.where(mask, t_bool, f_bool), index=ctx.group_index, dtype=bool)
        t_arr = t_vals.to_numpy(dtype=float, na_value=np.nan)
        f_arr = f_vals.to_numpy(dtype=float, na_value=np.nan)
        return pd.Series(np.where(mask, t_arr, f_arr), index=ctx.group_index, dtype=float)

    def __repr__(self):
        return f"where({self.cond!r}, {self.true_expr!r}, {self.false_expr!r})"

    def to_ast_string(self):
        return (
            f"Where({self.cond.to_ast_string()}, "
            f"{self.true_expr.to_ast_string()}, "
            f"{self.false_expr.to_ast_string()})"
        )


def where(cond, true_expr, false_expr) -> WhereExpr:
    """Vectorized conditional ``where(cond, true_expr, false_expr)``.

    Parameters
    ----------
    cond : DSLNode
        Boolean-valued condition (e.g. ``mhc_gene.eq("C")`` or
        ``Affinity.value <= 500``). Missing/``NaN`` condition entries select
        *false_expr*.
    true_expr : DSLNode or scalar
        Value selected where *cond* is true.
    false_expr : DSLNode or scalar
        Value selected where *cond* is false or missing.

    Returns
    -------
    WhereExpr
        Conditional DSL node round-tripping through :func:`topiary.ranking.parse`.
    """
    return WhereExpr(cond, true_expr, false_expr)


# =============================================================================
# AggExpr — vectorized row-wise aggregation over multiple expressions
# =============================================================================


class AggExpr(DSLNode):
    """Aggregate multiple expressions with a named reducer.

    Each child expression is evaluated to a Series indexed by
    ``ctx.group_index``; those Series are stacked column-wise and
    reduced along axis=1 with NaN-skipping semantics.

    Supported names: ``mean``, ``geomean``, ``minimum``, ``maximum``,
    ``median``.  ``mean`` and ``geomean`` accept optional non-negative
    *weights* (at least one strictly positive); per row, weights are
    renormalized over the valid (finite, and strictly positive for
    ``geomean``) entries so missing predictors (e.g. 15-mer MHCPrime or
    unsupported alleles) never drop rows or skew scale.
    """

    __slots__ = ("exprs", "name", "weights")

    def __init__(self, exprs, name, weights=None):
        self.exprs = list(exprs)
        self.name = name
        if weights is not None and name not in ("mean", "geomean"):
            raise ValueError(f"weights is only supported for mean and geomean, not {name!r}")
        self.weights = _validate_weights(weights, len(self.exprs))

    def child_nodes(self):
        return list(self.exprs)

    def eval(self, ctx: EvalContext) -> pd.Series:
        if not self.exprs:
            return ctx.empty_series()
        columns = {str(i): e.eval(ctx) for i, e in enumerate(self.exprs)}
        df_vals = pd.DataFrame(columns, index=ctx.group_index)
        arr = df_vals.to_numpy(dtype=float, na_value=np.nan)

        if self.name == "mean":
            if self.weights is None:
                valid = ~np.isnan(arr)
                counts = valid.sum(axis=1)
                with np.errstate(invalid="ignore"):
                    total = np.where(valid, arr, 0.0).sum(axis=1)
                    out = np.where(counts > 0, total / np.where(counts > 0, counts, 1), np.nan)
                return pd.Series(out, index=df_vals.index, dtype=float)
            w = np.asarray(self.weights, dtype=float)
            valid = (~np.isnan(arr)) & (w[None, :] > 0.0)
            w_sum = np.where(valid, w[None, :], 0.0).sum(axis=1)
            safe_arr = np.where(valid, arr, 0.0)
            with np.errstate(invalid="ignore"):
                weighted = (w[None, :] * safe_arr).sum(axis=1)
                out = np.where(w_sum > 0.0, weighted / np.where(w_sum > 0.0, w_sum, 1.0), np.nan)
            return pd.Series(out, index=df_vals.index, dtype=float)

        if self.name == "minimum":
            return df_vals.min(axis=1, skipna=True)
        if self.name == "maximum":
            return df_vals.max(axis=1, skipna=True)
        if self.name == "median":
            return df_vals.median(axis=1, skipna=True)
        if self.name == "geomean":
            if self.weights is None:
                valid = (~np.isnan(arr)) & (arr > 0.0)
                counts = valid.sum(axis=1)
                safe_log = np.log(np.where(valid, arr, 1.0))
                with np.errstate(over="ignore", invalid="ignore"):
                    log_sum = np.where(valid, safe_log, 0.0).sum(axis=1)
                    out = np.where(
                        counts > 0,
                        np.exp(log_sum / np.where(counts > 0, counts, 1)),
                        np.nan,
                    )
                return pd.Series(out, index=df_vals.index, dtype=float)
            w = np.asarray(self.weights, dtype=float)
            valid = (~np.isnan(arr)) & (arr > 0.0) & (w[None, :] > 0.0)
            w_sum = np.where(valid, w[None, :], 0.0).sum(axis=1)
            safe_log = np.log(np.where(valid, arr, 1.0))
            with np.errstate(over="ignore", invalid="ignore"):
                log_weighted = (w[None, :] * safe_log).sum(axis=1)
                out = np.where(
                    w_sum > 0.0,
                    np.exp(log_weighted / np.where(w_sum > 0.0, w_sum, 1.0)),
                    np.nan,
                )
            return pd.Series(out, index=df_vals.index, dtype=float)

        raise ValueError(f"Unknown aggregator {self.name!r}")

    def __repr__(self):
        args = ", ".join(repr(e) for e in self.exprs)
        if self.weights is not None:
            w_str = ", ".join(_fmt_num(w) for w in self.weights)
            return f"{self.name}({args}, weights=[{w_str}])"
        return f"{self.name}({args})"

    def to_ast_string(self):
        args = ", ".join(e.to_ast_string() for e in self.exprs)
        if self.weights is not None:
            w_str = ", ".join(_fmt_num(w) for w in self.weights)
            return f"Agg({self.name!r}, {args}, weights=[{w_str}])"
        return f"Agg({self.name!r}, {args})"


def mean(*exprs, weights=None):
    """Arithmetic mean of expressions with NaN-skipping weight renormalization."""
    return AggExpr([_as_node(e) for e in exprs], "mean", weights=weights)


def geomean(*exprs, weights=None):
    """Geometric mean with NaN/non-positive skipping and weight renormalization."""
    return AggExpr([_as_node(e) for e in exprs], "geomean", weights=weights)


def minimum(*exprs):
    """Minimum of expressions. NaN values are skipped."""
    return AggExpr([_as_node(e) for e in exprs], "minimum")


def maximum(*exprs):
    """Maximum of expressions. NaN values are skipped."""
    return AggExpr([_as_node(e) for e in exprs], "maximum")


def median(*exprs):
    """Median of expressions. NaN values are skipped."""
    return AggExpr([_as_node(e) for e in exprs], "median")


class InvRankAgg(DSLNode):
    """Multi-rank inverse-percentile-rank consensus (``inv_rank_geomean`` / ``inv_rank_mean``).

    Evaluates ``AggExpr([InvRankExpr(r, floor) for r in ranks], reducer, weights=weights)``
    so Soft-AND (``geomean(1 / (r_i + floor)) == 1 / geomean(r_i + floor)``) and
    Soft-OR (``mean(1 / (r_i + floor))``) share one exact vectorized NaN-safe
    weighted reducer while serializing concisely in ``SelectionPolicy`` strings.
    """

    __slots__ = ("exprs", "reducer", "floor", "weights")

    def __init__(
        self,
        exprs,
        reducer: str,
        *,
        floor: float = DEFAULT_INV_RANK_FLOOR,
        weights=None,
    ):
        if reducer not in ("geomean", "mean"):
            raise ValueError(f"reducer must be 'geomean' or 'mean', got {reducer!r}")
        nodes = [_as_node(e) for e in exprs]
        if not nodes:
            raise ValueError(f"inv_rank_{reducer}() requires at least one rank expression")
        fl = _validate_finite_float("floor", floor)
        if fl <= 0.0:
            raise ValueError(f"floor must be strictly positive, got {floor!r}")
        self.exprs = nodes
        self.reducer = reducer
        self.floor = fl
        self.weights = _validate_weights(weights, len(nodes))

    def child_nodes(self):
        return list(self.exprs)

    def eval(self, ctx: EvalContext) -> pd.Series:
        if self.reducer == "geomean":
            # Compute 1 / geomean(max(r_i, 0) + floor) directly so +inf ranks
            # propagate to geomean = +inf -> 0.0 instead of being dropped as 0.0.
            shifted = [e.clip(0.0, None) + self.floor for e in self.exprs]
            gm = AggExpr(shifted, "geomean", weights=self.weights).eval(ctx)
            with np.errstate(divide="ignore", invalid="ignore"):
                return 1.0 / gm
        inv_nodes = [InvRankExpr(e, floor=self.floor) for e in self.exprs]
        return AggExpr(inv_nodes, self.reducer, weights=self.weights).eval(ctx)

    def __repr__(self):
        parts = [repr(e) for e in self.exprs]
        if not math.isclose(self.floor, DEFAULT_INV_RANK_FLOOR, rel_tol=0.0, abs_tol=1e-12):
            parts.append(f"floor={_fmt_num(self.floor)}")
        if self.weights is not None:
            w_str = ", ".join(_fmt_num(w) for w in self.weights)
            parts.append(f"weights=[{w_str}]")
        return f"inv_rank_{self.reducer}({', '.join(parts)})"

    def to_ast_string(self):
        name = "InvRankGeomean" if self.reducer == "geomean" else "InvRankMean"
        parts = [e.to_ast_string() for e in self.exprs]
        parts.append(f"floor={_fmt_num(self.floor)}")
        if self.weights is not None:
            w_str = ", ".join(_fmt_num(w) for w in self.weights)
            parts.append(f"weights=[{w_str}]")
        return f"{name}({', '.join(parts)})"


def inv_rank_geomean(*ranks, floor: float = DEFAULT_INV_RANK_FLOOR, weights=None) -> InvRankAgg:
    """Soft-AND multi-rank consensus ``geomean(1 / (max(r_i, 0) + floor))``.

    Algebraically identical to ``1 / geomean(max(r_i, 0) + floor)`` with
    per-row NaN-skipping weight renormalization.

    Parameters
    ----------
    *ranks : DSLNode or KindAccessor
        One or more percentile-rank expressions on ``0..100``.
    floor : float, default 0.01
        Strictly positive stabilizing floor.
    weights : sequence of float, optional
        Optional non-negative per-expression weights (renormalized per row over
        non-missing models).

    Returns
    -------
    InvRankAgg
        Consensus DSL node.
    """
    return InvRankAgg(ranks, "geomean", floor=floor, weights=weights)


def inv_rank_mean(*ranks, floor: float = DEFAULT_INV_RANK_FLOOR, weights=None) -> InvRankAgg:
    """Soft-OR multi-rank rescue ``mean(1 / (max(r_i, 0) + floor))``.

    Parameters
    ----------
    *ranks : DSLNode or KindAccessor
        One or more percentile-rank expressions on ``0..100``.
    floor : float, default 0.01
        Strictly positive stabilizing floor.
    weights : sequence of float, optional
        Optional non-negative per-expression weights (renormalized per row over
        non-missing models).

    Returns
    -------
    InvRankAgg
        Rescue consensus DSL node.
    """
    return InvRankAgg(ranks, "mean", floor=floor, weights=weights)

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

        left_kinds = _collect_unqualified_kinds(self.left)
        right_kinds = _collect_unqualified_kinds(self.right)
        saved_override = ctx._method_override
        fixed_left = None if kind_val in left_kinds else self.left.eval(ctx)
        fixed_right = None if kind_val in right_kinds else self.right.eval(ctx)

        per_method_results = []
        try:
            for m in methods:
                ctx._method_override = (kind_val, m)
                left_m = fixed_left if fixed_left is not None else self.left.eval(ctx)
                right_m = fixed_right if fixed_right is not None else self.right.eval(ctx)
                per_method_results.append(self._compare(left_m, right_m, ctx))
        finally:
            ctx._method_override = saved_override

        # Reduce per-method comparisons with "any present method satisfies" so
        # LHS from method A is never compared against RHS from method B (#981).
        if not ctx.preserve_unknown:
            combined = per_method_results[0].astype(bool)
            for res in per_method_results[1:]:
                combined = combined | res.astype(bool)
            return combined

        any_true = pd.Series(False, index=ctx.group_index)
        any_known = pd.Series(False, index=ctx.group_index)
        for res in per_method_results:
            any_true = any_true | res.fillna(False).astype(bool)
            any_known = any_known | res.notna()
        return any_true.astype("boolean").where(any_known)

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
    if pd.api.types.is_bool_dtype(s.dtype):
        return s.fillna(False).astype(bool)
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
