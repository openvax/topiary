"""DSL nodes for translation efficiency, translated flux, and odds/rank-space scoring (#855)."""

from __future__ import annotations

import functools
import math
from numbers import Real

import numpy as np
import pandas as pd

from ..alleles import AlleleError, parse_allele
from ..translation_flux import (
    ABUNDANCE_COLUMN_PRIORITY,
    DEFAULT_HLA_C_WEIGHT,
    DEFAULT_ODDS_MAX_PROB,
    DEFAULT_RANK_EPS,
    DEFAULT_TE_ALPHA,
    TE_COLUMN_PRIORITY,
    TRANSLATED_FLUX_COLUMN,
)
from .base import Column, DSLNode, _as_node, _fmt_num
from .context import EvalContext, _missing_column_error


def _validate_finite_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return num


@functools.lru_cache(maxsize=4096)
def _is_human_hla_c(allele_text: str) -> bool:
    """Classify human HLA-C alleles strictly via mhcgnomes (never string prefixes)."""
    if not allele_text or not allele_text.strip():
        return False
    try:
        parsed = parse_allele(allele_text)
    except AlleleError:
        return False
    species = getattr(parsed, "species", None)
    if species is None or not getattr(species, "is_human", False):
        return False
    return getattr(parsed, "gene_name", None) == "C"


class OddsExpr(DSLNode):
    """Uncompressed odds transform ``p / (1 - min(p, max_prob))`` for probabilities in ``[0, 1]``.

    Prevents sigmoid saturation near ``1.0`` from collapsing odds gaps when
    multiplying presentation probability by abundance (#855).
    """

    __slots__ = ("inner", "max_prob")

    def __init__(self, inner: DSLNode, max_prob: float = DEFAULT_ODDS_MAX_PROB):
        mp = _validate_finite_float("max_prob", max_prob)
        if not (0.0 < mp < 1.0):
            raise ValueError(f"max_prob must be strictly between 0 and 1, got {max_prob!r}")
        self.inner = _as_node(inner)
        self.max_prob = mp

    def child_nodes(self):
        return [self.inner]

    def eval(self, ctx: EvalContext) -> pd.Series:
        vals = self.inner.eval(ctx).astype(float)
        nonneg = vals.clip(lower=0.0)
        capped = nonneg.clip(upper=self.max_prob)
        with np.errstate(divide="ignore", invalid="ignore"):
            return nonneg / (1.0 - capped)

    def __repr__(self):
        return f"({self.inner!r}).odds({_fmt_num(self.max_prob)})"

    def to_ast_string(self):
        return f"Odds({self.inner.to_ast_string()}, max_prob={_fmt_num(self.max_prob)})"


class InverseRankExpr(DSLNode):
    """Uncompressed inverse percentile-rank transform ``1 / (max(rank, 0) + eps)`` (#855)."""

    __slots__ = ("inner", "eps")

    def __init__(self, inner: DSLNode, eps: float = DEFAULT_RANK_EPS):
        e = _validate_finite_float("eps", eps)
        if e <= 0.0:
            raise ValueError(f"eps must be strictly positive, got {eps!r}")
        self.inner = _as_node(inner)
        self.eps = e

    def child_nodes(self):
        return [self.inner]

    def eval(self, ctx: EvalContext) -> pd.Series:
        vals = self.inner.eval(ctx).astype(float)
        floored = vals.clip(lower=0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return 1.0 / (floored + self.eps)

    def __repr__(self):
        return f"({self.inner!r}).inverse_rank({_fmt_num(self.eps)})"

    def to_ast_string(self):
        return f"InverseRank({self.inner.to_ast_string()}, eps={_fmt_num(self.eps)})"


class LocusWeight(DSLNode):
    """MHC locus surface-expression weight (down-weighting human HLA-C via ``mhcgnomes``).

    Returns ``c_weight`` (default ``0.35``) for human ``HLA-C`` alleles and
    ``1.0`` for ``HLA-A``, ``HLA-B``, non-human alleles (``H2``, ``DLA``, etc.),
    and allele-free rows.
    """

    __slots__ = ("c_weight",)

    def __init__(self, c_weight: float = DEFAULT_HLA_C_WEIGHT):
        w = _validate_finite_float("c_weight", c_weight)
        if w < 0.0:
            raise ValueError(f"c_weight must be non-negative, got {c_weight!r}")
        self.c_weight = w

    def eval(self, ctx: EvalContext) -> pd.Series:
        if len(ctx.group_index) == 0:
            return pd.Series([], index=ctx.group_index, dtype=float)
        if "allele" in ctx.group_keys:
            alleles = ctx.group_index.get_level_values("allele")
            unique_alleles = pd.unique(alleles)
            weight_map = {
                a: (self.c_weight if isinstance(a, str) and _is_human_hla_c(a) else 1.0)
                for a in unique_alleles
            }
            return pd.Series(
                [weight_map[a] for a in alleles],
                index=ctx.group_index,
                dtype=float,
            )
        if "allele" in ctx.df.columns:
            allele_col = ctx.df["allele"]
            grouped = allele_col.groupby(ctx.row_group_codes()).first()
            weights = grouped.map(
                lambda a: self.c_weight if isinstance(a, str) and _is_human_hla_c(a) else 1.0
            )
            return weights.reindex(range(len(ctx.group_index)), fill_value=1.0).set_axis(ctx.group_index)
        return pd.Series(1.0, index=ctx.group_index, dtype=float)

    def __repr__(self):
        return f"locus_weight({_fmt_num(self.c_weight)})"

    def to_ast_string(self):
        return f"LocusWeight(c_weight={_fmt_num(self.c_weight)})"


class TranslationEfficiency(DSLNode):
    """Read transcript-level log2 translation efficiency ``TE`` preserving explicit ``NaN``.

    Resolves an explicit column name when provided, or the first present column
    in :data:`~topiary.translation_flux.TE_COLUMN_PRIORITY`
    (``translation_efficiency``, ``ribonn_te``, ``predicted_te``, ``te``).
    Missing 5' UTRs (such as unannotated canine transcripts) remain ``NaN``
    rather than being silently coerced to zero.
    """

    __slots__ = ("column",)

    def __init__(self, column: str | None = None):
        if column is not None and (not isinstance(column, str) or not column.strip()):
            raise ValueError(f"column must be a nonempty string or None, got {column!r}")
        self.column = column.strip() if column is not None else None

    @property
    def col_name(self) -> str | None:
        return self.column

    def eval(self, ctx: EvalContext) -> pd.Series:
        if self.column is not None:
            return Column(self.column).eval(ctx)
        for cand in TE_COLUMN_PRIORITY:
            if cand in ctx.df.columns:
                return Column(cand).eval(ctx)
        raise _missing_column_error(list(TE_COLUMN_PRIORITY), ctx.df.columns, label="Translation efficiency column")

    def __repr__(self):
        if self.column is None:
            return "translation_efficiency()"
        return f"translation_efficiency({self.column!r})"

    def to_ast_string(self):
        if self.column is None:
            return "TranslationEfficiency()"
        return f"TranslationEfficiency({self.column!r})"


class TranslatedFlux(DSLNode):
    """Abundance × translation-efficiency flux ``TPM * 2^(alpha * TE)`` with DNA-only fallback (#855).

    Evaluation rules:

    - **Precomputed per-transcript flux**: when called with no explicit
      ``abundance``/``te`` nodes and ``"translated_flux"`` is present in the
      DataFrame (and either ``alpha is None`` or ``alpha`` matches
      ``df.attrs["topiary_translated_flux_alpha"]``), reads the precomputed
      ``translated_flux`` column verbatim (preserving exact per-transcript sums
      ``sum_t TPM(t) * 2^(alpha * TE(t))``).
    - **RNA + TE mode**: resolves *abundance* (or the first present column in
      ``coding_tx_tpm_sum``, ``alt_tpm``, ``transcript_expression``,
      ``transcript_tpm``, ``gene_expression``, ``gene_tpm``) and scales by
      ``2^(alpha * TE_eff)``. When ``neutral_missing_te=True`` (default),
      missing/``NaN`` TE values (e.g. unannotated canine 5' UTRs) are treated
      neutrally as ``0.0`` (multiplier ``1.0``) so expressed candidates are
      never dropped.
    - **DNA-only fallback**: when no abundance column is present and a TE
      column is available, returns ``2^(alpha * TE)`` preserving explicit
      ``NaN`` where TE itself is missing.
    """

    __slots__ = ("abundance", "te", "alpha", "neutral_missing_te")

    def __init__(
        self,
        abundance: DSLNode | str | None = None,
        te: DSLNode | str | None = None,
        *,
        alpha: float | None = None,
        neutral_missing_te: bool = True,
    ):
        if isinstance(abundance, str):
            abundance = Column(abundance)
        elif abundance is not None:
            abundance = _as_node(abundance)
        if isinstance(te, str):
            te = Column(te)
        elif te is not None:
            te = _as_node(te)
        if alpha is not None:
            alpha = _validate_finite_float("alpha", alpha)
        if not isinstance(neutral_missing_te, bool):
            raise TypeError(
                f"neutral_missing_te must be a bool, got {neutral_missing_te!r}"
            )
        self.abundance = abundance
        self.te = te
        self.alpha = alpha
        self.neutral_missing_te = neutral_missing_te

    def child_nodes(self):
        children: list[DSLNode] = []
        if self.abundance is not None:
            children.append(self.abundance)
        if self.te is not None:
            children.append(self.te)
        return children

    def _resolve_te_series(self, ctx: EvalContext) -> pd.Series | None:
        if self.te is not None:
            return self.te.eval(ctx).astype(float)
        for cand in TE_COLUMN_PRIORITY:
            if cand in ctx.df.columns:
                return Column(cand).eval(ctx).astype(float)
        return None

    def _resolve_abundance_series(self, ctx: EvalContext) -> pd.Series | None:
        if self.abundance is not None:
            return self.abundance.eval(ctx).astype(float)
        for cand in ABUNDANCE_COLUMN_PRIORITY:
            if cand in ctx.df.columns and bool(ctx.df[cand].notna().any()):
                return Column(cand).eval(ctx).astype(float)
        return None

    def eval(self, ctx: EvalContext) -> pd.Series:
        effective_alpha = DEFAULT_TE_ALPHA if self.alpha is None else self.alpha
        precomputed_col_present = TRANSLATED_FLUX_COLUMN in ctx.df.columns
        precomputed_alpha = ctx.df.attrs.get("topiary_translated_flux_alpha")

        if self.abundance is None and self.te is None and precomputed_col_present:
            if self.alpha is None or (
                precomputed_alpha is not None
                and math.isclose(float(precomputed_alpha), self.alpha, rel_tol=1e-9, abs_tol=1e-12)
            ):
                return Column(TRANSLATED_FLUX_COLUMN).eval(ctx).astype(float)

        abund = self._resolve_abundance_series(ctx)
        te_vals = self._resolve_te_series(ctx)

        if abund is not None:
            if te_vals is None:
                return abund
            if self.neutral_missing_te:
                te_eff = te_vals.fillna(0.0)
            else:
                te_eff = te_vals
            with np.errstate(over="ignore", invalid="ignore"):
                return abund * np.power(2.0, effective_alpha * te_eff)

        if te_vals is not None:
            # DNA-only fallback: preserve explicit NaN for unannotated 5' UTRs.
            with np.errstate(over="ignore", invalid="ignore"):
                return np.power(2.0, effective_alpha * te_vals)

        if precomputed_col_present and self.alpha is not None:
            raise ValueError(
                f"Precomputed {TRANSLATED_FLUX_COLUMN!r} cannot be rescaled to "
                f"alpha={_fmt_num(self.alpha)} without a raw abundance column "
                f"({', '.join(ABUNDANCE_COLUMN_PRIORITY)}); omit alpha to read the "
                "precomputed column directly."
            )

        raise ValueError(
            "TranslatedFlux requires 'translated_flux', an abundance column "
            f"({', '.join(ABUNDANCE_COLUMN_PRIORITY)}), or a DNA-only translation "
            f"efficiency column ({', '.join(TE_COLUMN_PRIORITY)}). "
            f"Available columns: {sorted(str(c) for c in ctx.df.columns)}"
        )

    def __repr__(self):
        if not self.neutral_missing_te:
            abund_s = "None" if self.abundance is None else repr(self.abundance)
            te_s = "None" if self.te is None else repr(self.te)
            alpha_s = "None" if self.alpha is None else _fmt_num(self.alpha)
            return f"translated_flux({abund_s}, {te_s}, {alpha_s}, False)"
        if self.abundance is None and self.te is not None:
            parts = ["None", repr(self.te)]
            if self.alpha is not None:
                parts.append(_fmt_num(self.alpha))
            return f"translated_flux({', '.join(parts)})"
        parts: list[str] = []
        if self.abundance is not None:
            parts.append(repr(self.abundance))
        if self.te is not None:
            parts.append(repr(self.te))
        if self.alpha is not None:
            parts.append(_fmt_num(self.alpha))
        return f"translated_flux({', '.join(parts)})"

    def to_ast_string(self):
        parts: list[str] = []
        if self.abundance is not None:
            parts.append(f"abundance={self.abundance.to_ast_string()}")
        if self.te is not None:
            parts.append(f"te={self.te.to_ast_string()}")
        if self.alpha is not None:
            parts.append(f"alpha={_fmt_num(self.alpha)}")
        if not self.neutral_missing_te:
            parts.append("neutral_missing_te=False")
        return f"TranslatedFlux({', '.join(parts)})"
