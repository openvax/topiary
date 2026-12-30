"""Prediction field lookup, best-allele aggregation, and peptide-level views."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
# Canonical "best direction" per (kind, field) lives upstream in
# mhctools (since 3.14.0) so consumers don't replicate the table —
# see openvax/mhctools#211.
from mhctools import best_direction as _best_direction

from .base import DSLNode
from .context import (
    EvalContext,
    _ALLELE_DIMENSION_KEYS,
    _peptide_keys,
    _prediction_field_values_by_codes,
)
from .defaults import _method_not_found_error
from .kinds import (
    _reported_dependences,
    _resolve_mhc_dependence,
    kind_name,
    kind_short_name,
    kind_value,
    known_versions,
    stated_values,
)


def _filter_kind_method_version_with_codes(
    ctx: EvalContext,
    kind,
    method,
    version,
) -> tuple[pd.DataFrame, np.ndarray] | None:
    """Cached, integer-code implementation backing :func:`_filter_kind_method_version` (#985)."""
    df = ctx.df
    if df.empty or "kind" not in df.columns:
        return None

    kind_val = kind_value(kind)

    # Method binding: explicit method wins; else Comparison auto-agg
    # may have set ctx._method_override for our kind.
    effective_method = method
    if effective_method is None:
        override = ctx._method_override
        if override is not None and override[0] == kind_val:
            effective_method = override[1]

    cache_key = (kind_val, effective_method, version)
    if cache_key in ctx._kind_subset_cache:
        return ctx._kind_subset_cache[cache_key]

    kind_pos = np.flatnonzero(df["kind"].to_numpy() == kind_val)
    if len(kind_pos) == 0:
        ctx._kind_subset_cache[cache_key] = None
        return None

    sub = df.iloc[kind_pos]
    sub_codes = ctx.row_group_codes()[kind_pos]

    # Prefer an exact model name, then a case-insensitive substring.
    if effective_method is not None:
        col = "prediction_method_name"
        if col in sub.columns:
            method_lower = effective_method.lower()
            names = sub[col].str.lower()
            method_mask = names.eq(method_lower)
            if not method_mask.any():
                method_mask = names.str.contains(method_lower, na=False, regex=False)
            mask_arr = method_mask.to_numpy(dtype=bool)
            if not mask_arr.any():
                available = sorted(sub[col].dropna().unique())
                raise _method_not_found_error(
                    kind_name(kind), effective_method, available
                )
            sub = sub.iloc[mask_arr]
            sub_codes = sub_codes[mask_arr]

    # Filter by exact version string
    if version is not None:
        col = "predictor_version"
        if col in sub.columns:
            # Only a row that names a version can be selected by one.
            # Comparing stringified values would let a missing version
            # be addressed as "nan" — the same conflation the ambiguity
            # check and resolve_default_versions were fixed for, and the
            # two must not disagree about it.
            named = known_versions(sub[col])
            version_mask = named & (
                sub[col].astype(str).str.strip() == str(version).strip()
            )
            mask_arr = version_mask.to_numpy(dtype=bool)
            if not mask_arr.any():
                available = sorted(
                    sub[col][named].astype(str).str.strip().unique()
                )
                raise ValueError(
                    f"No {kind_name(kind)} predictions from "
                    f"predictor_version {version!r}. "
                    f"Available: {available}"
                )
            sub = sub.iloc[mask_arr]
            sub_codes = sub_codes[mask_arr]

    # A partial qualifier must not silently choose its first matching model.
    # Short-circuit when <=1 non-null method exists across the subset (#985).
    if "prediction_method_name" in sub.columns:
        unique_methods = sub["prediction_method_name"].dropna().unique()
        if len(unique_methods) > 1:
            methods_per_group = sub["prediction_method_name"].groupby(
                sub_codes, sort=False
            ).nunique()
            if (methods_per_group > 1).any():
                default = (
                    ctx.default_methods.get(kind_val)
                    if effective_method is None else None
                )
                if default is not None:
                    col = "prediction_method_name"
                    default_lower = default.lower()
                    names = sub[col].str.lower()
                    method_mask = names.eq(default_lower)
                    if not method_mask.any():
                        method_mask = names.str.contains(default_lower, na=False, regex=False)
                    mask_arr = method_mask.to_numpy(dtype=bool)
                    if not mask_arr.any():
                        available = sorted(sub[col].dropna().unique())
                        raise _method_not_found_error(
                            kind_name(kind), default, available
                        )
                    sub = sub.iloc[mask_arr]
                    sub_codes = sub_codes[mask_arr]
                    if (
                        sub[col].dropna().nunique() > 1
                        and sub[col].groupby(sub_codes, sort=False).nunique().gt(1).any()
                    ):
                        raise ValueError(
                            f"Ambiguous default method {default!r}: use an exact model name"
                        )
                else:
                    method_list = ", ".join(sorted(unique_methods))
                    raise ValueError(
                        f"Ambiguous: multiple models produce "
                        f"{kind_name(kind)} ({method_list}). "
                        f"Use {kind_short_name(kind)}['modelname'] "
                        f"to disambiguate, or pass "
                        f"default_methods={{{kind_val!r}: "
                        f"'modelname'}} to EvalContext."
                    )

    # Same ambiguity one level down: a single method present at two
    # versions. Without this the groupby below would silently take
    # whichever row came first, which is an arbitrary choice between two
    # real predictions rather than an answer.
    # A configured default resolves the version the same way
    # ``default_methods`` resolves the model one level up.
    effective_version = version
    if (
        effective_version is None
        and ctx.default_versions
        and "prediction_method_name" in sub.columns
        and "predictor_version" in sub.columns
    ):
        present_methods = {
            str(m) for m in sub["prediction_method_name"].dropna().unique()
        }
        applicable_defaults = {
            m: ctx.default_versions[(kind_val, m)]
            for m in present_methods
            if (kind_val, m) in ctx.default_versions
        }
        if applicable_defaults:
            methods_series = sub["prediction_method_name"].astype(str)
            versions = sub["predictor_version"]
            has_version = known_versions(versions)
            stripped_versions = versions.astype(str).str.strip()
            keep_mask = np.ones(len(sub), dtype=bool)
            applied_any = False
            for method_name, wanted_ver in applicable_defaults.items():
                is_method = (
                    sub["prediction_method_name"].notna().to_numpy(dtype=bool)
                    & (methods_series == method_name).to_numpy(dtype=bool)
                )
                matched_method = (
                    is_method
                    & has_version.to_numpy(dtype=bool)
                    & (stripped_versions == wanted_ver).to_numpy(dtype=bool)
                )
                if matched_method.any():
                    # Filter per method so other methods in *sub* are preserved and
                    # multi-method resolve_default_versions(df) maps apply cleanly (#981).
                    keep_mask &= (~is_method) | matched_method
                    applied_any = True
            if applied_any:
                sub = sub.iloc[keep_mask]
                sub_codes = sub_codes[keep_mask]

    if (
        effective_version is None
        and "predictor_version" in sub.columns
        and "prediction_method_name" in sub.columns
    ):
        # Only rows that name a version can disagree about one. Short-circuit
        # when <=1 distinct (method, stripped_version) pair exists (#985).
        named_mask = known_versions(sub["predictor_version"]).to_numpy(dtype=bool)
        if named_mask.any():
            named = sub.iloc[named_mask]
            dedup_pairs = named[
                ["prediction_method_name", "predictor_version"]
            ].drop_duplicates()
            distinct_pair_keys = {
                (str(m), str(v).strip())
                for m, v in zip(
                    dedup_pairs["prediction_method_name"].tolist(),
                    dedup_pairs["predictor_version"].tolist(),
                )
            }
            if len(distinct_pair_keys) > 1:
                pair_series = (
                    named["prediction_method_name"].astype(str)
                    + "\x00"
                    + named["predictor_version"].astype(str).str.strip()
                )
                named_codes = sub_codes[named_mask]
                pairs_per_group = pair_series.groupby(named_codes, sort=False).nunique()
                if (pairs_per_group > 1).any():
                    listed = ", ".join(
                        f"{m} {v}" for m, v in sorted(
                            {
                                (m, str(v))
                                for m, v in zip(
                                    dedup_pairs["prediction_method_name"].tolist(),
                                    dedup_pairs["predictor_version"].tolist(),
                                )
                                if pd.notna(m)
                            }
                        )
                    )
                    raise ValueError(
                        f"Ambiguous: {kind_name(kind)} is present at more than "
                        f"one predictor version ({listed}). Use "
                        f"{kind_short_name(kind)}['modelname', 'version'] "
                        f"to pick one, or pass default_versions="
                        f"{{{(kind_val, 'modelname')!r}: 'version'}} to "
                        f"EvalContext (resolve_default_versions(df) builds one)."
                    )

    entry = (sub, sub_codes)
    ctx._kind_subset_cache[cache_key] = entry
    return entry


def _filter_kind_method_version(ctx, kind, method, version):
    """Filter ``ctx.df`` to rows of a given kind/method/version.

    Returns the filtered sub-DataFrame, or ``None`` if no rows survived
    (callers should fall back to an empty Series). Raises on
    method-not-found, version-not-found, or unresolvable method
    ambiguity. Centralizes the filter logic shared between
    :class:`Field` and :class:`BestAlleleField`.
    """
    entry = _filter_kind_method_version_with_codes(ctx, kind, method, version)
    return entry[0] if entry is not None else None


class Field(DSLNode):
    """Reference to a column of a specific prediction kind.

    Parameters
    ----------
    kind : mhctools Kind
        Prediction kind (e.g. ``Kind.pMHC_affinity``).
    field : str
        Column name within the kind rows (e.g. ``"value"``,
        ``"percentile_rank"``, ``"score"``).
    method : str, optional
        Case-insensitive exact ``prediction_method_name``, or a substring
        matching one model per group when no exact name matches.
    version : str, optional
        Exact match against ``predictor_version`` (string-compared).
    scope : str
        Column-name prefix for alternate peptide contexts
        (``""``, ``"wt_"``, ``"shuffled_"``, ``"self_"``,
        ``"self_nearest_"``).
    """

    __slots__ = ("kind", "field", "method", "version", "scope")

    def __init__(self, kind, field: str, method: Optional[str] = None,
                 version: Optional[str] = None, scope: str = ""):
        self.kind = kind
        self.field = field
        self.method = method
        self.version = version
        self.scope = scope

    def eval(self, ctx: EvalContext) -> pd.Series:
        entry = _filter_kind_method_version_with_codes(
            ctx, self.kind, self.method, self.version,
        )
        if entry is None:
            return ctx.empty_series()
        sub, sub_codes = entry

        col_name = self.scope + self.field
        if col_name not in sub.columns:
            self._warn_missing_scope_column(ctx, col_name)
            return ctx.empty_series()

        vals = _prediction_field_values_by_codes(ctx, sub, sub_codes, col_name)
        projected = self._maybe_project_peptide_level(ctx, sub)
        if projected is not None:
            return projected

        return vals

    def _warn_missing_scope_column(self, ctx, col_name):
        """Say so when a filter reads a comparator column that isn't there.

        A scoped reference — ``wt.``, ``self_nearest.``, ``shuffled.`` —
        reads a column a producer may simply not have written.  Absent,
        it evaluates to NaN, and NaN in a filter drops every group: the
        frame comes back empty with nothing said.  Outside a filter NaN
        is a sensible answer, so this only fires where it silently
        changes the outcome.
        """
        if not self.scope or not ctx.filter_context:
            return
        import warnings
        warnings.warn(
            f"{self!r} reads {col_name!r}, which this frame does not "
            f"have, so it is NaN for every group — in a filter that "
            f"drops everything. Populate the "
            f"{self.scope.rstrip('_')}_* columns, or drop the clause.",
            UserWarning, stacklevel=4,
        )

    def _maybe_project_peptide_level(self, ctx, sub):
        """Read a peptide-level kind as the peptide-level fact it is.

        Grouping by allele puts a prediction that isn't about one allele
        in a group of its own, so a plain read leaves the peptide's
        other allele groups NaN — not a different answer to the
        question, but no answer at all, since the row can never be in
        those groups.  There is exactly one thing the reference can
        sensibly mean, so mean it: project the peptide's value across
        its groups, the same as :func:`peptide_view`.

        Both peptide-level modes qualify.  ``mhc_dependence='none'`` is
        the processing case — no allele anywhere.  ``'haplotype'`` is a
        score for a whole genotype, which mhctools stamps with the
        deconvolved best allele; reading it plainly hands the joint
        score to that one allele and leaves the rest of the genotype
        NaN, which is the same failure wearing an allele name.

        ``single_allele`` is untouched: a per-allele kind read plainly
        returns a real row, and choosing *which* row is a genuine
        decision that stays with the caller and ``best_*`` /
        ``peptide_view``.

        Returns ``None`` when no projection applies, so the caller falls
        through to the plain read.
        """
        if "allele" not in ctx.group_keys:
            return None
        if not _peptide_keys(ctx.group_keys):
            return None
        dependence = _resolve_mhc_dependence(ctx, self.kind, sub)
        if dependence not in ("none", "haplotype"):
            return None

        kind_name = kind_short_name(self.kind)
        if dependence == "none":
            # Say which shape the rows are actually in. A frame whose
            # peptide-level rows name alleles is no longer broadcast
            # wholesale (#232), and telling that user their rows "carry
            # no allele" describes the opposite of what happened —
            # exactly when their scores just narrowed.
            named = (
                "allele" in sub.columns and stated_values(sub["allele"]).any()
            )
            if named:
                all_named = stated_values(sub["allele"]).all()
                subject = (
                    f"{kind_name}, which is peptide-level but whose rows "
                    f"name alleles,"
                )
                reading = (
                    "credits each row to the allele it names and no other"
                    if all_named else
                    "credits each allele-naming row to that allele, and "
                    "projects the allele-free rows across the rest"
                )
            else:
                subject = f"{kind_name}, which carries no allele,"
                reading = (
                    "projects its peptide-level value across them — "
                    "reading it directly would leave every allele group NaN"
                )
        else:
            subject = (
                f"{kind_name}, which is predicted for a whole genotype "
                f"rather than one allele,"
            )
            reading = (
                "projects it across the genotype — reading it directly "
                "would hand that joint score to the single allele "
                "mhctools deconvolved as the best one, leaving the rest "
                "of the genotype NaN"
            )
        import warnings
        warnings.warn(
            f"{self!r} reads {subject} in a grouping keyed by allele, so "
            f"topiary {reading}. Write peptide_view({self!r}) to say so "
            f"explicitly and silence this warning.",
            UserWarning, stacklevel=4,
        )
        return PeptideView(self).eval(ctx)

    def __repr__(self):
        kind_name = kind_short_name(self.kind)
        if self.field == "percentile_rank":
            field_str = "rank"
        else:
            field_str = self.field
        if self.method is not None and self.version is not None:
            accessor = f"{kind_name}[{self.method!r}, {self.version!r}]"
        elif self.method is not None:
            accessor = f"{kind_name}[{self.method!r}]"
        else:
            accessor = kind_name
        scope_str = self.scope.rstrip("_") + "." if self.scope else ""
        return f"{scope_str}{accessor}.{field_str}"

    def to_ast_string(self):
        kind_name = kind_short_name(self.kind)
        parts = [f"kind={kind_name}", f"field={self.field!r}"]
        if self.method is not None:
            parts.append(f"method={self.method!r}")
        if self.version is not None:
            parts.append(f"version={self.version!r}")
        if self.scope:
            parts.append(f"scope={self.scope!r}")
        return f"Field({', '.join(parts)})"

def _has_best_direction(kind, field) -> bool:
    """Whether mhctools defines an ordering for this (kind, field).

    Without one there is no "best" row to pick — e.g. a processing
    score has no per-allele ranking — so aggregating across alleles is
    meaningless and the value must already be one per peptide.
    """
    try:
        _best_direction(kind, field)
    except (ValueError, KeyError):
        return False
    return True


def _field_short(field: str) -> str:
    return "rank" if field == "percentile_rank" else field


class BestAlleleField(DSLNode):
    """Per-peptide aggregation of a (kind, field) value across alleles.

    For each peptide group (``ctx.group_keys`` minus ``allele``), picks
    the row with the best value of ``field`` and broadcasts either that
    value (``return_allele=False``) or the corresponding allele name
    (``return_allele=True``) to every per-(peptide, allele) entry in
    ``ctx.group_index``. Composes naturally with the rest of the DSL.

    Direction is taken from :func:`mhctools.best_direction`: ``score``
    is max, ``percentile_rank`` is min, ``value`` is per-kind (IC50 →
    min, half-life → max).

    **Semantics depend on the upstream predictor's allele mode.** With
    mhctools >=3.13.7 these are reported via ``predictor.kind_support()``:

    - ``mhc_dependence='haplotype'`` (e.g. MHCflurry presentation in
      haplotype mode): mhctools already emits one row per peptide, with
      ``allele`` set to MHCflurry's deconvolved best_allele. This
      aggregator is a no-op — it picks that single row and broadcasts.
    - ``mhc_dependence='single_allele'`` (e.g. NetMHCpan, MHCflurry in
      per-allele mode): rows are per-(peptide, allele) with independent
      scores. This aggregator returns the best per-allele score, **not**
      a true joint multi-allele aggregate — the predictor never saw the
      alleles together. Pass the topiary predictor's ``kind_support``
      to :class:`EvalContext` and a UserWarning fires to flag this.
    - ``mhc_dependence='none'`` (processing kinds): allele isn't part of
      the model — using ``best_*`` is meaningless.

    Parameters mirror :class:`Field`. ``return_allele=True`` returns a
    Series of allele-name strings (NaN for groups with no rows).
    """

    __slots__ = (
        "kind", "field", "method", "version", "scope", "return_allele",
    )

    def __init__(self, kind, field: str, method: Optional[str] = None,
                 version: Optional[str] = None, scope: str = "",
                 return_allele: bool = False):
        self.kind = kind
        self.field = field
        self.method = method
        self.version = version
        self.scope = scope
        self.return_allele = return_allele

    def _empty_result(self, ctx):
        if self.return_allele:
            return pd.Series(np.nan, index=ctx.group_index, dtype=object)
        return ctx.empty_series(fill=np.nan)

    def _maybe_warn_dependence(self, ctx, label=None, stacklevel=3):
        """Warn if any matching (model, kind) reports
        ``mhc_dependence='single_allele'``: the result is the best
        per-allele score, not a true joint multi-allele aggregate.

        *label* names the expression the user actually wrote — when this
        aggregation was reached through ``peptide_view``, saying
        ``best_score`` would name a node they never typed.
        """
        method = self.method.lower() if self.method else None
        reported = _reported_dependences(
            getattr(ctx, "kind_support", None), self.kind,
            {method} if method else None,
        )
        for model_key, dep in reported.items():
            if dep == "single_allele":
                import warnings
                default_label = (
                    f"best_{_field_short(self.field)}"
                    f"{'_allele' if self.return_allele else ''}"
                )
                warnings.warn(
                    f"{label or default_label} on "
                    f"({kind_short_name(self.kind)}, model={model_key!r}) "
                    f"where mhc_dependence='single_allele': returns the "
                    f"best per-allele score, not a joint multi-allele "
                    f"aggregate. Use a haplotype-mode predictor (e.g. "
                    f"MHCflurry presentation in haplotype mode) for a "
                    f"true joint aggregate.",
                    UserWarning, stacklevel=stacklevel,
                )
                return  # one warning per eval is enough

    def eval(self, ctx: EvalContext, warn_label=None,
             stacklevel: int = 3) -> pd.Series:
        # Validate (kind, field) direction up front: an undefined
        # combination is a structural error and should fail loudly even
        # when the frame happens to lack matching rows.
        direction = _best_direction(self.kind, self.field)
        self._maybe_warn_dependence(ctx, warn_label, stacklevel)

        entry = _filter_kind_method_version_with_codes(
            ctx, self.kind, self.method, self.version,
        )
        if entry is None:
            return self._empty_result(ctx)
        sub, sub_codes = entry

        col_name = self.scope + self.field
        if col_name not in sub.columns or "allele" not in sub.columns:
            return self._empty_result(ctx)

        measurements = _prediction_field_values_by_codes(ctx, sub, sub_codes, col_name)
        peptide_keys = _peptide_keys(ctx.group_keys)
        if "allele" not in ctx.group_keys or not peptide_keys:
            # No allele dimension to aggregate over. For the value form,
            # degenerate to Field. For the allele form, no meaningful
            # attribution — emit an object NaN Series so callers can
            # detect the no-op rather than misinterpret floats.
            if self.return_allele:
                return pd.Series(np.nan, index=ctx.group_index, dtype=object)
            return Field(
                self.kind, self.field,
                method=self.method, version=self.version, scope=self.scope,
            ).eval(ctx)

        valid_mask = measurements.notna()
        if not valid_mask.any():
            return self._empty_result(ctx)
        valid = measurements.loc[valid_mask].rename("__best_value").reset_index()[
            [*peptide_keys, "allele", "__best_value"]
        ]

        groups = valid.groupby(
            peptide_keys, sort=False, dropna=False
        )["__best_value"]
        best_idx = groups.idxmax() if direction == "max" else groups.idxmin()

        target = "allele" if self.return_allele else "__best_value"
        per_peptide = valid.loc[best_idx].set_index(peptide_keys)[target]

        result = _broadcast_per_peptide(ctx, per_peptide, peptide_keys)
        if self.return_allele:
            return result.astype(object)
        return pd.to_numeric(result, errors="coerce")

    def __repr__(self):
        kind_name = kind_short_name(self.kind)
        if self.return_allele:
            field_label = f"best_{_field_short(self.field)}_allele"
        else:
            field_label = f"best_{_field_short(self.field)}"
        if self.method is not None and self.version is not None:
            accessor = f"{kind_name}[{self.method!r}, {self.version!r}]"
        elif self.method is not None:
            accessor = f"{kind_name}[{self.method!r}]"
        else:
            accessor = kind_name
        scope_str = self.scope.rstrip("_") + "." if self.scope else ""
        return f"{scope_str}{accessor}.{field_label}"

    def to_ast_string(self):
        parts = [
            f"kind={kind_short_name(self.kind)}",
            f"field={self.field!r}",
        ]
        if self.method is not None:
            parts.append(f"method={self.method!r}")
        if self.version is not None:
            parts.append(f"version={self.version!r}")
        if self.scope:
            parts.append(f"scope={self.scope!r}")
        if self.return_allele:
            parts.append("return_allele=True")
        return f"BestAlleleField({', '.join(parts)})"

def _broadcast_per_peptide(ctx, per_peptide, peptide_keys):
    """Spread one value per peptide across that peptide's groups.

    ``per_peptide`` is indexed by *peptide_keys*; the result is indexed
    by ``ctx.group_index``.  Shared by every node that reduces to the
    peptide level, so index shape and null-key handling have one
    definition.
    """
    allele_levels = [k for k in _ALLELE_DIMENSION_KEYS if k in ctx.group_keys]
    if allele_levels:
        peptide_index = ctx.group_index.droplevel(allele_levels)
    else:
        # Groups are already peptide-level: the "broadcast" is identity.
        peptide_index = ctx.group_index
    aligned = per_peptide.reindex(peptide_index)
    result = pd.Series(aligned.to_numpy(), index=ctx.group_index)
    return result


def _unwrap_peptide_view(node):
    """The field a projection wrapper reads.

    ``peptide_view`` changes which row is read, not which column, so
    guards and direction inference look through it.
    """
    if isinstance(node, PeptideView):
        return node.inner
    return node


class PeptideView(DSLNode):
    """One value per peptide, reduced correctly for the kind's allele mode.

    The right per-peptide reduction depends on how the predictor treats
    alleles, and until now the caller had to know which:

    ================= ========================= ========================
    ``mhc_dependence`` rows per peptide          peptide-level value
    ================= ========================= ========================
    ``single_allele``  one per (peptide, allele) best across alleles
    ``haplotype``      one per peptide           that row, read directly
    ``none``           one per peptide           that row, read directly
    ================= ========================= ========================

    ``peptide_view(Affinity.score)`` and
    ``peptide_view(Processing.score)`` therefore both mean "this
    peptide's value", and compose in one expression without the caller
    tracking which kind needs ``best_*`` and which is allele-free.

    The allele-free case is the one that could not be written before:
    a processing row carries no allele, so it lands in its own group and
    every per-allele group reads ``NaN``.  Producers worked around this
    by duplicating the row across the patient's alleles.  Here the
    peptide-level value is broadcast to each of the peptide's groups
    instead, leaving one canonical row in the frame.

    The mode comes from ``EvalContext.kind_support`` when present; see
    :func:`_resolve_mhc_dependence` for the fallback.
    """

    __slots__ = ("inner",)

    def __init__(self, inner: DSLNode):
        if getattr(inner, "return_allele", False):
            raise TypeError(
                "peptide_view returns one value per peptide, but "
                f"{inner!r} returns an allele name. Read it directly — "
                "best_*_allele already reports one allele per peptide."
            )
        if not isinstance(inner, (Field, BestAlleleField)):
            raise TypeError(
                f"peptide_view expects a kind field such as "
                f"Affinity.score or processing.score, got "
                f"{type(inner).__name__}. Wrap the field, not the "
                f"expression around it: "
                f"peptide_view(Affinity.score) * 2, not "
                f"peptide_view(Affinity.score * 2)."
            )
        self.inner = inner

    def child_nodes(self):
        return [self.inner]

    def eval(self, ctx: EvalContext) -> pd.Series:
        inner = self.inner
        peptide_keys = _peptide_keys(ctx.group_keys)
        if "allele" in ctx.group_keys and not peptide_keys:
            # Grouping by allele alone has no peptide to project onto, so
            # the contract ("one value per peptide") can't be honored —
            # and a plain read would leave every allele group but the
            # peptide-level row's own NaN.
            raise ValueError(
                f"peptide_view needs a peptide dimension, but group_keys is "
                f"{ctx.group_keys!r} — allele alone. Add the peptide "
                f"identity columns, e.g. group_keys=['peptide', 'allele']."
            )

        # Select once: the rows read here are also the rows the mode is
        # resolved from, so metadata and data can't disagree about which
        # model this expression is about.
        entry = _filter_kind_method_version_with_codes(
            ctx, inner.kind, inner.method, inner.version,
        )
        sub = entry[0] if entry is not None else None
        sub_codes = entry[1] if entry is not None else None
        dependence = _resolve_mhc_dependence(ctx, inner.kind, sub)
        aggregable = _has_best_direction(inner.kind, inner.field)

        if dependence == "single_allele" and aggregable:
            if isinstance(inner, BestAlleleField):
                return inner.eval(ctx, warn_label=repr(self), stacklevel=5)
            return BestAlleleField(
                inner.kind, inner.field, method=inner.method,
                version=inner.version, scope=inner.scope,
            ).eval(ctx, warn_label=repr(self), stacklevel=5)

        if isinstance(inner, BestAlleleField):
            raise self._nothing_to_aggregate_error(dependence, aggregable)
        return self._eval_peptide_level(
            ctx, sub, sub_codes, peptide_keys, dependence, aggregable,
        )

    def _nothing_to_aggregate_error(self, dependence, aggregable):
        """Explain a best_* field that cannot be aggregated here."""
        inner = self.inner
        kind_name = kind_short_name(inner.kind)
        best_label = f"best_{_field_short(inner.field)}"
        plain = f"peptide_view({kind_name}.{_field_short(inner.field)})"
        if not aggregable:
            return ValueError(
                f"peptide_view({best_label}) on {kind_name}: "
                f"{kind_short_name(inner.kind)}.{inner.field} has no "
                f"defined best direction, so there is no best row to pick "
                f"across alleles. Use {plain} to read the peptide's value."
            )
        return ValueError(
            f"peptide_view({best_label}) on {kind_name} where "
            f"mhc_dependence={dependence!r}: there is one row per "
            f"peptide, so there is nothing to aggregate across alleles. "
            f"Use {plain} instead."
        )

    def _eval_peptide_level(self, ctx, sub, sub_codes, peptide_keys, dependence,
                            aggregable):
        """Read the one row per peptide and broadcast it to its groups.

        A row that *names* an allele is not broadcast. Peptide-level
        evidence usually carries no allele, and then there is exactly
        one thing the reference can mean — this peptide's value, for
        every allele. But a producer that writes such a row onto one
        allele is saying something narrower, and projecting it anyway
        credits a score to alleles the row explicitly did not name.
        Blank-allele rows broadcast; named rows land in their own group
        and nowhere else.

        ``haplotype`` is deliberately exempt. mhctools stamps a
        genotype-level score with the allele it deconvolved as the best
        presenter, so the allele there is an artifact of reporting
        rather than a restriction — treating it as one would strand a
        joint score on a single allele, which is the failure projection
        exists to prevent.
        """
        inner = self.inner
        if sub is None or sub_codes is None:
            return ctx.empty_series()
        col_name = inner.scope + inner.field
        if col_name not in sub.columns:
            return ctx.empty_series()

        measurements = _prediction_field_values_by_codes(ctx, sub, sub_codes, col_name)
        valid_mask = measurements.notna()
        if not valid_mask.any():
            return ctx.empty_series()
        sub_groups = measurements.loc[valid_mask].rename("__peptide_val").reset_index()
        values = sub_groups["__peptide_val"]
        keep = pd.Series(True, index=sub_groups.index)

        restricts = (
            dependence == "none"
            and "allele" in ctx.group_keys
            and "allele" in sub.columns
        )
        named = (
            stated_values(sub_groups["allele"]) if restricts
            else pd.Series(False, index=sub_groups.index)
        )

        broadcast = self._broadcast_unnamed(
            ctx, sub_groups, peptide_keys, values, keep & ~named,
            dependence, aggregable,
        )
        if not named.any():
            return broadcast
        return self._overlay_named(ctx, sub_groups, values, named, broadcast)

    def _broadcast_unnamed(self, ctx, sub, peptide_keys, values, keep,
                           dependence, aggregable):
        """The classic path: one value per peptide, across its groups."""
        if not keep.any():
            return ctx.empty_series()
        valid = sub.loc[keep, peptide_keys].assign(
            __peptide_value=values[keep],
        )
        stats = valid.groupby(peptide_keys, sort=False, dropna=False)[
            "__peptide_value"
        ].agg(["first", "min", "max"])
        self._check_one_value_per_peptide(stats, dependence, aggregable)
        return _broadcast_per_peptide(ctx, stats["min"], peptide_keys)

    def _overlay_named(self, ctx, sub, values, named, broadcast):
        """Write allele-restricted rows onto their own groups only (NaN-safe, #981)."""
        array = broadcast.to_numpy(dtype=float, copy=True)
        rows = sub.loc[named, list(ctx.group_keys)]
        if len(ctx.group_keys) == 1:
            key = ctx.group_keys[0]
            named_index = pd.Index(rows[key].infer_objects(), name=key)
        else:
            named_index = pd.MultiIndex.from_frame(rows)
        positions = ctx.group_index.get_indexer(named_index)
        valid = positions >= 0
        if valid.any():
            array[positions[valid]] = values.loc[named].to_numpy(dtype=float)[valid]
        return pd.Series(array, index=ctx.group_index)

    def _check_one_value_per_peptide(self, stats, dependence, aggregable):
        """A peptide-level read must not find the peptide disagreeing.

        Compared with a tolerance: one row round-tripped through a CSV
        and one computed in-process can differ in the last bit and still
        be the same number.
        """
        spread = (stats["max"] - stats["min"]).abs()
        scale = stats[["min", "max"]].abs().max(axis=1).clip(lower=1.0)
        conflicting = stats[spread > 1e-9 * scale]
        if conflicting.empty:
            return
        inner = self.inner
        kind_name = kind_short_name(inner.kind)
        if not aggregable:
            # We are reading per peptide because the field has no
            # ordering, not because the kind is peptide-level — say that,
            # rather than blaming a mode the rows may not be in.
            reason = (
                f"{kind_name}.{inner.field} has no defined best direction, "
                f"so its value must already be one per peptide"
            )
        else:
            reason = (
                f"mhc_dependence={dependence!r} means one row per peptide"
            )
        raise ValueError(
            f"peptide_view on {kind_name}: {reason}, but "
            f"{len(conflicting)} peptide(s) carry several different "
            f"{inner.field} values (first: {conflicting.index[0]!r}). "
            f"Filter to one row per peptide first, or qualify the kind by "
            f"method/version."
        )

    def __repr__(self):
        return f"peptide_view({repr(self.inner)})"

    def to_ast_string(self):
        return f"PeptideView({self.inner.to_ast_string()})"


def peptide_view(node):
    """One value per peptide, reduced for the kind's allele mode.

    See :class:`PeptideView`.  Accepts a kind accessor
    (``peptide_view(Affinity)``) or a field
    (``peptide_view(Affinity.score)``).
    """
    from .accessors import KindAccessor
    if isinstance(node, KindAccessor):
        node = node.value
    return PeptideView(node)
