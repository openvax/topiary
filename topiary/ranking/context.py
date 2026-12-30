"""Group key inference, consistent field reading, and EvalContext."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from difflib import get_close_matches
import functools

import numpy as np
import pandas as pd

from ..alleles import canonical_allele_name
from .defaults import _normalize_default_methods, _normalize_default_versions
from .kinds import (
    ALLELE_SET_COLUMN,
    NULL_TEXT,
    _has_real_values,
    is_stated,
    split_allele_set,
    stated_values,
)


# =============================================================================
# Group key detection and EvalContext
# =============================================================================


def _missing_column_error(col_names, available, label="Column"):
    """ValueError for referenced column(s) that aren't in the DataFrame.

    Takes one name or several; naming all of them at once saves the
    caller a round-trip per typo.
    """
    names = (
        list(col_names) if isinstance(col_names, (list, tuple, set))
        else [col_names]
    )
    # Suggest only real string labels — a frame is allowed non-string
    # column labels, and str()ing them would suggest a '7' that isn't a
    # usable key.  The displayed list is stringified so it can be sorted.
    string_labels = sorted(c for c in available if isinstance(c, str))

    def renamed_to(name):
        """The recorded new name, when this column was renamed.

        Consulted before fuzzy matching because fuzzy matching gets the
        important case wrong: the closest surviving name to ``vaf`` is
        ``rna_vaf``, a different quantity, while ``vaf`` actually became
        ``lens_vaf``.
        """
        from ..evidence import renamed_column

        if not isinstance(name, str):
            return None
        new_name = renamed_column(name)
        return new_name if new_name in string_labels else None

    def suggest(name):
        if not isinstance(name, str):
            return []
        return get_close_matches(name, string_labels, n=3, cutoff=0.6)

    if len(names) == 1:
        msg = f"{label} {names[0]!r} not found in DataFrame."
        new_name = renamed_to(names[0])
        if new_name:
            return ValueError(
                msg + f" It was renamed to {new_name!r}."
            )
        close = suggest(names[0])
        if close:
            return ValueError(msg + f" Did you mean: {close}?")
        return ValueError(
            msg + f" Available columns: {sorted(str(c) for c in available)}"
        )

    msg = f"{label}s {names!r} not found in DataFrame."
    hints = [
        f"{n!r} -> renamed to {new_name!r}" if (new_name := renamed_to(n))
        else f"{n!r} -> {close}"
        for n in names
        if renamed_to(n) or (close := suggest(n))
    ]
    if hints:
        return ValueError(msg + f" Did you mean: {'; '.join(hints)}?")
    return ValueError(
        msg + f" Available columns: {sorted(str(c) for c in available)}"
    )


_SAMPLE_GROUP_KEY = "sample_name"


#: Group-key columns that describe *which alleles* a row is about.
#: Everything else in the group key identifies the peptide.
_ALLELE_DIMENSION_KEYS = ("allele", ALLELE_SET_COLUMN)


_GROUP_KEYS = ["source_sequence_name", "peptide", "peptide_offset", "allele"]
_GROUP_KEYS_VARIANT = ["variant", "peptide", "peptide_offset", "allele"]


_GROUP_KEYS_FRAGMENT = ["fragment_id", "peptide", "peptide_offset", "allele"]


@functools.lru_cache(maxsize=4096)
def _prediction_mhc_scope_cached(
    allele: str | None,
    dependence: str,
    allele_set_key: str | tuple[str, ...] | None,
):
    """Memoized scalar fast path for :func:`prediction_mhc_scope` (#984)."""
    if dependence == "single_allele":
        return (dependence, canonical_allele_name(allele)) if is_stated(allele) else None
    if isinstance(allele_set_key, tuple):
        names = allele_set_key
    else:
        names = split_allele_set(allele_set_key) if is_stated(allele_set_key) else []
    canonical = sorted({canonical_allele_name(name) for name in names})
    return (dependence, *canonical) if canonical else None


def prediction_mhc_scope(allele, *, dependence, allele_set=None):
    """Return a canonical MHC identity for matching prediction measurements.

    Parameters
    ----------
    allele : str or None
        The measured allele for per-allele predictions. A haplotype's reported
        presenter is deliberately not its measurement identity.
    dependence : str
        ``single_allele``, ``haplotype`` or ``none``, as resolved by
        :func:`mhc_dependence` or declared by the configured model.
    allele_set : str or sequence of str, optional
        Full genotype for haplotype measurements, as comma-separated names or
        a sequence. Alleles are parsed with mhcgnomes and sorted/deduplicated.

    Returns
    -------
    tuple or None
        Dependence plus canonical allele(s), or ``('none',)`` for allele-free
        measurements. Missing required allele/genotype returns None: it is
        unmatchable, not an allele-free scope. Exclude missing comparator keys
        before joining; pandas otherwise matches null keys to one another.
        The tuple identifies only MHC scope; callers must also match occurrence,
        kind and model identity. Different haplotype presenters can share a
        scope; different genotypes cannot.
    """
    if dependence == "none":
        return ("none",)
    if dependence == "single_allele":
        if isinstance(allele, str):
            return _prediction_mhc_scope_cached(allele, "single_allele", None)
        return (dependence, canonical_allele_name(allele)) if is_stated(allele) else None
    if dependence != "haplotype":
        raise ValueError(f"Unknown MHC dependence: {dependence!r}")
    if isinstance(allele_set, str):
        return _prediction_mhc_scope_cached(None, "haplotype", allele_set)
    if isinstance(allele_set, (list, tuple, set, frozenset)):
        if all(isinstance(name, str) for name in allele_set):
            key = tuple(sorted(set(allele_set)))
            return _prediction_mhc_scope_cached(None, "haplotype", key)
        names = allele_set
    else:
        names = split_allele_set(allele_set) if is_stated(allele_set) else []
    names = sorted({canonical_allele_name(name) for name in names})
    return (dependence, *names) if names else None


def _peptide_keys(group_keys):
    """The group keys that identify the peptide rather than the alleles."""
    return [k for k in group_keys if k not in _ALLELE_DIMENSION_KEYS]


def _with_optional_allele_set_key(df, group_keys):
    """Add ``allele_set`` to the group key when the frame populates it.

    A genotype-level row names one allele (the predictor's deconvolved
    best presenter) but is not *about* that allele, so it must not share
    a group with that allele's own predictions.  Keying on the set
    separates them while leaving ``allele`` readable.  Frames with no
    genotype-level rows keep their narrower key, the same way a blank
    ``sample_name`` is left out.
    """
    group_keys = list(group_keys)
    if (
        ALLELE_SET_COLUMN in df.columns
        and ALLELE_SET_COLUMN not in group_keys
        and "allele" in group_keys
        and _has_real_values(df[ALLELE_SET_COLUMN])
    ):
        group_keys.insert(group_keys.index("allele") + 1, ALLELE_SET_COLUMN)
    return group_keys


def _with_optional_peptide_identity_key(df, group_keys):
    """Add ``peptide_inference_identity`` to the group key when needed.

    Two chemically distinct forms of the same sequence (for example free
    versus acetylated termini, attachments, or explicit ``PeptideContext``
    assay conditions) must stay distinct groups in DSL filtering and ranking,
    and modified chemistry must never silently project onto plain-sequence
    MHC rows. When every populated identity is only the natural unmodified
    sequence shorthand (for example stacking plain-string ``PeptiVerse``
    output beside a plain-string MHC predictor that omits ``peptide_input``),
    keep the narrower peptide key so ``peptide_view`` still joins them.
    """
    group_keys = list(group_keys)
    column = "peptide_inference_identity"
    if (
        column not in df.columns
        or column in group_keys
        or "peptide" not in group_keys
        or not _has_real_values(df[column])
    ):
        return group_keys
    stated = df.loc[stated_values(df[column]), ["peptide", column]]
    if stated.groupby("peptide")[column].nunique().gt(1).any():
        group_keys.insert(group_keys.index("peptide") + 1, column)
        return group_keys
    from mhctools import PeptideInput
    from mhctools.unsupported_residue import UnsupportedResidueError

    for peptide, identity in stated.drop_duplicates().itertuples(index=False):
        try:
            natural_id = str(PeptideInput(str(peptide).strip().upper()).inference_identity_sha256)
        except (ValueError, UnsupportedResidueError):
            natural_id = None
        if str(identity).strip() != natural_id:
            group_keys.insert(group_keys.index("peptide") + 1, column)
            return group_keys
    return group_keys


def _with_optional_sample_key(df, group_keys):
    group_keys = list(group_keys)
    if (
        _SAMPLE_GROUP_KEY in df.columns
        and _SAMPLE_GROUP_KEY not in group_keys
        and _has_real_values(df[_SAMPLE_GROUP_KEY])
    ):
        group_keys.insert(0, _SAMPLE_GROUP_KEY)
    return group_keys


def _pick_group_keys(df):
    # Combined source tables retain independent observations of one candidate.
    # Their scores/evidence must not be merged just because a fragment or
    # variant identifier happens to be shared across discovery pipelines.
    if "source_observation_id" in df.columns:
        keys = ["source_observation_id", "peptide", "allele"]
    elif "fragment_id" in df.columns:
        keys = _GROUP_KEYS_FRAGMENT
    elif "variant" in df.columns:
        keys = _GROUP_KEYS_VARIANT
    else:
        keys = _GROUP_KEYS
    _check_inferred_group_keys(df, keys)
    if "source_observation_id" not in df.columns:
        keys = list(keys)
        for key in ("source_label", "prediction_run_name"):
            if key in df.columns and _has_real_values(df[key]):
                keys.insert(0, key)
    return _with_optional_sample_key(
        df, _with_optional_peptide_identity_key(df, _with_optional_allele_set_key(df, keys)),
    )


def _check_inferred_group_keys(df, keys):
    """Explain a frame that inference can't key, instead of a KeyError.

    Inference works from a fixed set of identity columns.  A frame
    missing one of them used to reach ``df[self.group_keys]`` and raise
    a bare ``KeyError``; say what's missing and point at the way out.
    """
    if len(df.columns) == 0:
        # Nothing to infer from at all (e.g. ``pd.DataFrame()``); there is
        # no identity to get wrong, so stay quiet.
        return
    missing = [k for k in keys if k not in df.columns]
    if not missing:
        return
    raise ValueError(
        f"Cannot infer group keys: this DataFrame is missing "
        f"{missing!r}, expected alongside "
        f"{[k for k in keys if k in df.columns]!r}. "
        f"Pass group_keys=[...] to name the group identity explicitly."
    )


def _normalize_group_keys(df, group_keys):
    """Validate explicit *group_keys* against *df* and return them as a list.

    Fails loudly on a bare string, an empty sequence, duplicate entries,
    or names that aren't columns, so a caller with a stable provenance
    identity finds out here rather than through a KeyError deep inside a
    node.
    """
    if isinstance(group_keys, str):
        raise ValueError(
            f"group_keys must be a sequence of column names, not the string "
            f"{group_keys!r}; pass [{group_keys!r}] for a single key."
        )
    keys = list(group_keys)
    if not keys:
        raise ValueError(
            "group_keys must be a non-empty sequence of column names; "
            "pass group_keys=None to infer them from the DataFrame."
        )
    # Compare by repr, not ==: a key may be array-like, whose __eq__
    # returns an array and would raise before the real error is reached.
    counts = Counter(repr(k) for k in keys)
    duplicates = sorted(k for k, n in counts.items() if n > 1)
    if duplicates:
        raise ValueError(f"group_keys has duplicate entries: {duplicates}")
    for key in keys:
        try:
            hash(key)
        except TypeError:
            raise ValueError(
                f"group_keys entries must be column names, got a "
                f"{type(key).__name__}: {key!r}"
            ) from None
        if key not in df.columns:
            raise _missing_column_error(
                key, df.columns, label="group_keys column",
            )
    return keys


def _series_to_float64(series: pd.Series, column: str, *, errors: str) -> np.ndarray:
    """Convert a DataFrame column to a float64 NumPy array following DSL coercion rules."""
    dtype = series.dtype
    if errors == "raise":
        if (
            pd.api.types.is_float_dtype(dtype)
            or pd.api.types.is_integer_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
        ):
            return series.to_numpy(dtype=np.float64, na_value=np.nan)
        try:
            # Keep Column's float conversion, including booleans and textual
            # NaN, while accepting pandas' nullable dtypes as missing values.
            return (
                series.astype(object)
                .where(series.notna(), np.nan)
                .astype(float)
                .to_numpy(dtype=np.float64, copy=False)
            )
        except (ValueError, TypeError) as exc:
            raise TypeError(
                f"Column {column!r} contains non-numeric values ({exc}). "
                "Only numeric columns can be used in DSL expressions."
            ) from exc
    if pd.api.types.is_float_dtype(dtype) or pd.api.types.is_integer_dtype(dtype):
        return series.to_numpy(dtype=np.float64, na_value=np.nan)
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)


def _prediction_field_values_by_codes(
    ctx: "EvalContext",
    df_sub: pd.DataFrame,
    row_codes: np.ndarray,
    column: str,
    *,
    errors: str = "coerce",
) -> pd.Series:
    """Integer-code fast path for :func:`prediction_field_values` aligned to ``ctx.group_index`` (#985)."""
    if column not in df_sub.columns:
        raise _missing_column_error(column, df_sub.columns)
    if errors not in {"coerce", "raise"}:
        raise ValueError("errors must be 'coerce' or 'raise'")
    vals = _series_to_float64(df_sub[column], column, errors=errors)
    n_groups = len(ctx.group_index)
    if n_groups == 0 or len(vals) == 0:
        return pd.Series(np.nan, index=ctx.group_index, dtype=float, name=column)
    valid = ~np.isnan(vals)
    if not valid.any():
        return pd.Series(np.nan, index=ctx.group_index, dtype=float, name=column)
    valid_codes = row_codes[valid]
    valid_vals = vals[valid]
    counts = np.bincount(valid_codes, minlength=n_groups)
    if int(np.max(counts)) <= 1:
        out = np.full(n_groups, np.nan, dtype=np.float64)
        out[valid_codes] = valid_vals
        return pd.Series(out, index=ctx.group_index, dtype=float, name=column)

    low = np.full(n_groups, np.inf, dtype=np.float64)
    high = np.full(n_groups, -np.inf, dtype=np.float64)
    seen = counts > 0
    np.minimum.at(low, valid_codes, valid_vals)
    np.maximum.at(high, valid_codes, valid_vals)
    low[~seen] = np.nan
    high[~seen] = np.nan

    multi = counts > 1
    low_m = low[multi]
    high_m = high[multi]
    equal = low_m == high_m
    scale = np.maximum(np.maximum(np.abs(low_m), np.abs(high_m)), 1.0)
    with np.errstate(invalid="ignore"):
        conflicting_m = ~equal & (
            ~np.isfinite(low_m) | ~np.isfinite(high_m) | ((high_m - low_m) > (1e-9 * scale))
        )
    if conflicting_m.any():
        conflict_positions = np.flatnonzero(multi)[conflicting_m]
        examples = ctx.group_index[conflict_positions[:3]].tolist()
        raise ValueError(
            f"Conflicting prediction measurements in {column!r} for "
            f"group_keys={list(ctx.group_keys)!r}: {examples!r}. Select a model/version or "
            "keep independent sources/runs in group_keys (for example, "
            "prediction_run_name); duplicate measurements must agree."
        )
    return pd.Series(low, index=ctx.group_index, dtype=float, name=column)


def prediction_field_values(df, column, *, group_keys, errors="coerce"):
    """Read one consistent numeric measurement or annotation per group.

    Parameters
    ----------
    df : pandas.DataFrame
        Prediction rows already selected for the desired kind, model and
        version, or rows carrying a numeric annotation. The input is not
        modified. An empty frame with the requested columns returns an empty
        Series.
    column : str
        Measurement column, including any comparator prefix, such as
        ``value``, ``percentile_rank`` or ``wt_score``, or a numeric annotation.
    group_keys : sequence of str
        Columns identifying an observation and its peptide/allele. Include
        independent source or run identities when they should remain separate.
    errors : {'coerce', 'raise'}
        Default 'coerce' treats unparseable values as missing, as prediction
        fields do. 'raise' requires numeric values and raises TypeError for
        invalid input, as arbitrary DSL column expressions do.

    Returns
    -------
    pandas.Series
        One numeric value per group, indexed by the keys in first-seen group
        order. Equal repeats and floating-point noise within ``1e-9`` times
        ``max(1, abs(minimum), abs(maximum))`` are compatible, matching existing
        peptide-level reads. The minimum of these equivalent values is used
        for an order-independent answer, never an average. Missing measurements
        neither erase nor contradict a stated value; an entirely missing group
        stays missing.

    Raises
    ------
    ValueError
        A group contains distinct nonmissing values, or its keys are invalid.
        Conflicting measurements require explicit selection or independent
        observation identities, never an input-order choice or an average.
    TypeError
        A value is not numeric and ``errors='raise'``.
    """
    keys = _normalize_group_keys(df, group_keys)
    if column not in df.columns:
        raise _missing_column_error(column, df.columns)
    if errors not in {"coerce", "raise"}:
        raise ValueError("errors must be 'coerce' or 'raise'")
    try:
        if errors == "raise":
            # Keep Column's float conversion, including booleans and textual
            # NaN, while accepting pandas' nullable dtypes as missing values.
            numeric = df[column].astype(object).where(df[column].notna(), np.nan).astype(float)
        else:
            numeric = pd.to_numeric(df[column], errors="coerce")
    except (ValueError, TypeError) as exc:
        raise TypeError(
            f"Column {column!r} contains non-numeric values ({exc}). "
            "Only numeric columns can be used in DSL expressions."
        ) from exc
    groups = numeric.groupby([df[key] for key in keys], sort=False, dropna=False)
    bounds = groups.agg(["min", "max"])
    low, high = bounds["min"], bounds["max"]
    equal = low.eq(high) | bounds.isna().all(axis=1)
    scale = bounds.abs().max(axis=1).clip(lower=1.)
    with np.errstate(invalid="ignore"):
        conflicting = ~equal & (
            ~np.isfinite(low) | ~np.isfinite(high) | (high - low).gt(1e-9 * scale)
        )
    if conflicting.any():
        examples = conflicting[conflicting].index[:3].tolist()
        raise ValueError(
            f"Conflicting prediction measurements in {column!r} for "
            f"group_keys={keys!r}: {examples!r}. Select a model/version or "
            "keep independent sources/runs in group_keys (for example, "
            "prediction_run_name); duplicate measurements must agree."
        )
    return low.rename(column)


class _PeptideAlleleLookup:
    """Resolve the alleles declared for one peptide.

    A mapping may be keyed by the full peptide-key tuple, or — when its
    keys are not tuples — by the ``peptide`` value alone, which is the
    spelling a caller reaches for first. Whichever it is, a key that
    matches no peptide in the frame is an error rather than a silent
    no-op: a typo'd peptide would otherwise declare nothing and look
    exactly like a peptide deliberately left undeclared.
    """

    __slots__ = ("_source", "_peptide_keys", "_by_peptide_column", "_seen", "_validated_cache")

    def __init__(self, source, peptide_keys):
        self._source = source
        self._peptide_keys = list(peptide_keys)
        self._seen = set()
        self._validated_cache = {}
        self._by_peptide_column = False
        if isinstance(source, Mapping) and source:
            tupled = all(isinstance(k, tuple) for k in source)
            if not tupled:
                if "peptide" not in self._peptide_keys:
                    raise ValueError(
                        "alleles mapping is keyed by peptide, but 'peptide' "
                        "is not one of the group keys "
                        f"({self._peptide_keys}). Key it by the group-key "
                        "tuple instead."
                    )
                self._by_peptide_column = True

    def for_peptide(self, row):
        """Alleles declared for the peptide described by *row*, or ``()``."""
        if callable(self._source):
            declared = self._source(dict(row))
        else:
            key = (
                row["peptide"] if self._by_peptide_column
                else tuple(row[k] for k in self._peptide_keys)
            )
            if key not in self._source:
                return ()
            self._seen.add(key)
            declared = self._source[key]
        if declared is None:
            return ()
        if isinstance(declared, str):
            raise ValueError(
                f"alleles for a peptide must be a sequence of allele "
                f"names, not the string {declared!r}; pass "
                f"[{declared!r}] for a single allele."
            )
        if isinstance(declared, (tuple, list)):
            if not declared:
                # Empty is meaningful per peptide — "declare nothing for this
                # one" — where an empty frame-wide sequence is a mistake, so
                # it must not go through the frame-level check.
                return ()
            if all(type(a) is str for a in declared):
                cache_key = tuple(declared)
                cached = self._validated_cache.get(cache_key)
                if cached is not None:
                    return cached
                validated = tuple(_validate_declared_alleles(declared) or ())
                self._validated_cache[cache_key] = validated
                return validated
            return _validate_declared_alleles(declared) or ()
        declared = list(declared)
        if not declared:
            # Empty is meaningful per peptide — "declare nothing for this
            # one" — where an empty frame-wide sequence is a mistake, so
            # it must not go through the frame-level check.
            return ()
        return _validate_declared_alleles(declared) or ()

    def check_all_used(self):
        """Raise if a mapping entry named a peptide the frame lacks."""
        if callable(self._source):
            return
        unused = sorted(
            (repr(k) for k in self._source if k not in self._seen),
            key=str,
        )
        if unused:
            raise ValueError(
                f"alleles mapping names {len(unused)} peptide(s) not in the "
                f"frame: {unused[:5]}. A key that matches nothing declares "
                f"nothing, which is indistinguishable from a peptide left "
                f"undeclared on purpose."
            )


def _validate_declared_alleles(alleles):
    """Validate a declared allele set and return it as a list (or None).

    A mapping or callable is per-peptide and is kept as-is; only the
    flat "same set for every peptide" form is materialized here.

    Checks the declaration's *shape*, and rejects a blank name, but
    never rewrites one: the names come back exactly as the caller
    spelled them.  It is deliberately not the allele-name
    canonicalization that :mod:`topiary.io_pvacseq` and
    :mod:`topiary.io_lens` do through mhcgnomes — those normalize a
    reader's alleles while the frame is being built, whereas these are
    matched against whatever spelling the frame already carries, so
    canonicalizing one side alone would stop equal alleles comparing
    equal.  Named apart from :func:`topiary.alleles.canonical_allele_names_or_raw`
    because this one was once called ``_normalize_alleles`` too and the
    collision invited the opposite conclusion.
    """
    if alleles is None:
        return None
    if callable(alleles) or isinstance(alleles, Mapping):
        return alleles
    if isinstance(alleles, str):
        raise ValueError(
            f"alleles must be a sequence of allele names, not the string "
            f"{alleles!r}; pass [{alleles!r}] for a single allele."
        )
    declared = list(alleles)
    if not declared:
        raise ValueError(
            "alleles must be a non-empty sequence of allele names; pass "
            "alleles=None to use only the alleles present in the DataFrame."
        )
    blank = [a for a in declared if not is_stated(a)]
    if blank:
        raise ValueError(
            "alleles must all name an allele; got a blank entry. An "
            "allele-free prediction is expressed by leaving the row's "
            "allele empty, not by declaring a blank allele."
        )
    return declared

class EvalContext:
    """Context for vectorized DSL evaluation.

    Wraps a prediction DataFrame and exposes the unique group-key
    index.  Every :class:`DSLNode` ``.eval(ctx)`` returns a
    ``pd.Series`` indexed by :attr:`group_index` (one value per
    peptide-allele group).

    Parameters
    ----------
    df : pandas.DataFrame
        Prediction rows, long-form.
    alleles : sequence, mapping, or callable, optional
        Alleles to evaluate peptides against — a patient's genotype,
        typically.  Group keys otherwise come only from the rows, so a
        peptide whose evidence is allele-free has no per-allele group to
        read; declaring the set adds one group per peptide per allele
        for :func:`peptide_view` to broadcast into.  Added groups carry
        no rows, so allele-scoped fields read NaN there.

        Three forms, the same shape
        :func:`~topiary.from_predictions` takes for ``allele_set``:

        - a **sequence** — the same alleles for every peptide;
        - a **mapping** — per peptide, keyed by the ``peptide`` value or
          by the full peptide-key tuple;
        - a **callable** — receives a dict of the peptide keys, returns
          that peptide's alleles.

        Per-peptide sets matter when peptides were not each reported
        against the whole genotype, which is the normal case for a
        reader that emits one row per (peptide, allele) passing its own
        threshold.  Declaring the union there invents groups for
        pairings that were never scored, and an expression reading only
        peptide-level evidence gives every one of them a real number.

        A peptide the mapping or callable declares nothing for keeps
        only the groups its own rows name.  A mapping key matching no
        peptide in the frame raises, since a key that declares nothing
        is indistinguishable from a peptide left undeclared on purpose.
    group_keys : list of str, optional
        Override the auto-detected peptide-allele group keys.  Use this
        when the frame carries a stable provenance identity (e.g. a
        variant or prediction ID) that inferred sequence-oriented keys
        would collapse: two rows with the same peptide, context and
        offset but different origins stay in separate groups.  The names
        are validated against ``df`` up front.
        :func:`~topiary.ranking.apply_filter`,
        :func:`~topiary.ranking.apply_sort` and
        :func:`~topiary.ranking.evaluate_scores` forward the same kwarg,
        so filtering, sorting and scoring can share one grouping.
    default_methods : dict, optional
        Per-kind default ``prediction_method_name`` for resolving
        unqualified Field references when multiple methods produce
        the same kind.  Keys may be canonical kind names
        (``"pMHC_affinity"``), short names (``"affinity"``, ``"ba"``,
        ``"el"``, ...), or mhctools ``Kind`` constants.  Without
        this kwarg, ambiguous references raise ``ValueError`` — the
        safety behavior is preserved by default.

        Example::

            ctx = EvalContext(
                df,
                default_methods={
                    "pMHC_affinity": "mhcflurry",
                    "pMHC_stability": "netmhcstabpan",
                },
            )
    default_versions : dict, optional
        Per-(kind, model) default ``predictor_version``, for resolving
        unqualified references when one model produced the same kind at
        several versions.  Keyed on the pair because a version is only
        meaningful within a model: ``4.2`` says nothing on its own.
        Keys accept the same kind spellings as *default_methods*::

            EvalContext(
                df,
                default_versions={("pMHC_affinity", "netmhcpan"): "4.2"},
            )

        :func:`resolve_default_versions` builds one for the common
        "newest wins" case.  Without this kwarg an ambiguous version
        raises, as an ambiguous method does.
    filter_context : bool, optional
        When true, directional ``Comparison`` nodes
        (``<``, ``<=``, ``>``, ``>=``) with unqualified same-kind refs
        auto-aggregate across methods (nanmin for ``<``/``<=``, nanmax
        for ``>``/``>=``) instead of raising on ambiguity.
        :func:`apply_filter` sets this to ``True`` automatically;
        :func:`apply_sort` leaves it ``False`` so sort stays strict.
    preserve_unknown : bool, optional
        Preserve missing comparisons and categorical predicates as nullable
        booleans, with three-valued AND/OR/NOT. Default False keeps historical
        filter behavior. Named-policy audits opt in explicitly.
    """

    __slots__ = (
        "_source_df", "group_keys", "default_methods", "default_versions",
        "filter_context", "kind_support", "alleles",
        "_group_index", "_key_frame", "_group_tuples_cache",
        "_group_codes_cache", "_first_row_positions_cache",
        "_kind_subset_cache", "_one_sample_verified",
        "_df", "_method_override", "preserve_unknown",
    )

    def __init__(
        self, df, group_keys=None, default_methods=None, filter_context=False,
        kind_support=None, alleles=None, default_versions=None, preserve_unknown=False,
    ):
        self._source_df = df
        if group_keys is None:
            self.group_keys = _pick_group_keys(df)
        else:
            self.group_keys = _normalize_group_keys(df, group_keys)
        self.default_methods = (
            _normalize_default_methods(default_methods) if default_methods else {}
        )
        self.default_versions = (
            _normalize_default_versions(default_versions)
            if default_versions else {}
        )
        self.filter_context = filter_context
        self.preserve_unknown = preserve_unknown
        # mhctools >=3.13.7 per-(model, kind) metadata. Optional; when
        # provided (typically from ``TopiaryPredictor.kind_support``),
        # nodes that care about allele dependence (e.g.
        # :class:`BestAlleleField`) can warn or branch on it. Shape:
        # ``{model_key: {kind_value: {"mhc_dependence", "mhc_class"}}}``.
        self.kind_support = kind_support
        self.alleles = _validate_declared_alleles(alleles)
        self._group_index = None
        self._key_frame = None
        self._group_tuples_cache = None
        self._group_codes_cache = None
        self._first_row_positions_cache = None
        self._kind_subset_cache = {}
        self._one_sample_verified = False
        self._df = None
        # Internal: when Comparison auto-aggregates across methods, it
        # binds Field(method=None, kind=K) references to a specific
        # method per iteration by setting (kind_value, method_name) here.
        self._method_override = None

    def derive(self, **overrides) -> "EvalContext":
        """A context on the same frame with some options changed.

        The expensive part of a context is frame-derived — the key
        frame, the unique group index, the row→group codes — and none of
        it depends on ``default_methods``, ``filter_context`` or
        ``kind_support``.  So a derived context that leaves ``df``,
        ``group_keys`` and ``alleles`` alone inherits those caches
        outright rather than recomputing them, which is what lets
        :func:`~topiary.ranking.apply_filter` (which needs
        ``filter_context=True``) and :func:`~topiary.ranking.apply_sort`
        (which needs it ``False``) share one grouping.

        Overriding a frame-shaping option is allowed but drops the
        caches, since they would no longer describe the result.
        """
        unknown = set(overrides) - {
            "df", "group_keys", "default_methods", "default_versions",
            "filter_context", "kind_support", "alleles", "preserve_unknown",
        }
        if unknown:
            raise TypeError(
                f"Unknown EvalContext option(s): {sorted(unknown)}"
            )
        df = overrides.get("df", self._source_df)
        group_keys = overrides.get("group_keys", self.group_keys)
        alleles = overrides.get("alleles", self.alleles)
        derived = EvalContext(
            df,
            group_keys=group_keys,
            default_methods=overrides.get(
                "default_methods", self.default_methods or None
            ),
            default_versions=overrides.get(
                "default_versions", self.default_versions or None
            ),
            filter_context=overrides.get(
                "filter_context", self.filter_context
            ),
            kind_support=overrides.get("kind_support", self.kind_support),
            alleles=alleles,
            preserve_unknown=overrides.get("preserve_unknown", self.preserve_unknown),
        )
        reshaped = (
            df is not self._source_df
            or list(group_keys) != list(self.group_keys)
            or alleles is not self.alleles
        )
        if not reshaped:
            derived._key_frame = self._key_frame
            derived._group_index = self._group_index
            derived._group_tuples_cache = self._group_tuples_cache
            derived._group_codes_cache = self._group_codes_cache
            derived._first_row_positions_cache = self._first_row_positions_cache
            derived._df = self._df
            derived._one_sample_verified = self._one_sample_verified
            if (
                derived.default_methods == self.default_methods
                and derived.default_versions == self.default_versions
            ):
                derived._kind_subset_cache = self._kind_subset_cache
        return derived

    @property
    def key_frame(self) -> pd.DataFrame:
        """The group-key columns, with every not-stated spelling collapsed.

        ``groupby(dropna=False)`` — which every node evaluates through —
        treats ``None``, ``NaN`` and ``pd.NA`` in an object column as one
        group, but a plain ``drop_duplicates`` keeps them apart.  Building
        the group index from raw values therefore produces groups no node
        result can ever key, and rows would silently score NaN.  Collapse
        them once here so the index, the row mapping and every node agree.

        The collapse covers :data:`NULL_TEXT` as well as real nulls, so
        a key that went through ``astype(str)`` somewhere — carrying
        ``"nan"`` where it carried ``NaN`` — lands in the null group
        rather than becoming an allele literally named ``"nan"``.  A
        blank string is left alone: it is a stated-but-empty value, and
        frames use it as a group of its own.
        """
        if self._key_frame is None:
            frame = self._source_df[self.group_keys]
            replacements = {}
            for key in self.group_keys:
                raw_col = frame[key]
                dtype = raw_col.dtype
                if isinstance(dtype, pd.CategoricalDtype):
                    bad_cats = [
                        c for c in raw_col.cat.categories
                        if str(c).strip().lower() in NULL_TEXT
                    ]
                    if raw_col.isna().any() or bad_cats:
                        column = raw_col.astype(object)
                        missing = column.isna() | (
                            raw_col.isin(bad_cats) if bad_cats else False
                        )
                        replacements[key] = column.where(~missing, np.nan)
                elif dtype == object:
                    column = raw_col.astype(object)
                    missing = column.isna() | column.astype(str).str.strip().str.lower().isin(NULL_TEXT)
                    if missing.any():
                        replacements[key] = column.where(~missing, np.nan)
                elif pd.api.types.is_string_dtype(dtype):
                    # Avoid boxing clean StringDtype columns into object unless
                    # a null or NULL_TEXT spelling is actually present (#985).
                    missing = raw_col.isna() | raw_col.str.strip().str.lower().isin(NULL_TEXT).fillna(False)
                    if missing.any():
                        replacements[key] = raw_col.astype(object).where(~missing, np.nan)
            if replacements:
                frame = frame.assign(**replacements)
            self._key_frame = frame
        return self._key_frame

    @property
    def df(self) -> pd.DataFrame:
        """The prediction rows, keyed to match :attr:`group_index`.

        This is the frame every node groups — built-in and yours alike.
        Its group-key columns are :attr:`key_frame`'s, so a
        ``groupby(ctx.group_keys)`` over it cannot produce a key
        ``group_index`` lacks.

        Normalization lands on a copy, and only when some key actually
        spells a missing value more than one way; the DataFrame handed
        to :class:`EvalContext` is never mutated, and is not necessarily
        this object — to ask whether a context belongs to a frame, use
        :meth:`is_built_on`.
        """
        if self._df is None:
            replacements = {
                key: self.key_frame[key]
                for key in self.group_keys
                if not self.key_frame[key].equals(self._source_df[key])
            }
            self._df = (
                self._source_df.assign(**replacements)
                if replacements else self._source_df
            )
        return self._df

    def is_built_on(self, df) -> bool:
        """Whether this context was built on ``df`` itself.

        Identity, not equality: a copy has its own row order to account
        for, so it needs its own context. This is the check
        :func:`~topiary.ranking.apply_filter` and friends make before
        accepting a ``context=``, and the one to make yourself before
        reusing a context you did not build. Comparing against
        :attr:`df` will not do it — that is the normalized frame, which
        is a different object whenever a key needed normalizing.
        """
        return self._source_df is df

    @property
    def group_index(self) -> pd.Index:
        """Index of unique group keys, preserving row order.

        A MultiIndex of key tuples, or a flat Index of bare values when
        there is a single group key.  That mirrors what
        ``DataFrame.groupby`` produces, so node results — which are all
        groupby output reindexed onto this — align in both cases.  A
        1-level MultiIndex here would silently reindex to all-NaN
        against a groupby's flat Index.
        """
        if self._group_index is None:
            single_key = len(self.group_keys) == 1
            if self.df.empty:
                if single_key:
                    self._group_index = pd.Index([], name=self.group_keys[0])
                else:
                    self._group_index = pd.MultiIndex(
                        levels=[[] for _ in self.group_keys],
                        codes=[[] for _ in self.group_keys],
                        names=self.group_keys,
                    )
            else:
                key_df = self._declared_key_frame()
                if single_key:
                    key = self.group_keys[0]
                    self._group_index = pd.Index(key_df[key].infer_objects(), name=key)
                else:
                    self._group_index = pd.MultiIndex.from_frame(key_df)
        return self._group_index

    def _declared_key_frame(self):
        """Unique group keys, extended by any declared allele set.

        Rows only ever produce the groups they name, so a peptide whose
        evidence is allele-free — an antigen-processing prediction, with
        nothing in its ``allele`` column — has no per-allele group for a
        consumer to read.  Declaring ``alleles`` (a patient's genotype,
        say) adds a group per peptide per allele, so
        :class:`PeptideView` has somewhere to broadcast the peptide's
        value to.  The added groups hold no rows: allele-scoped fields
        read NaN for them, which is the truth — that allele has no
        prediction of its own.
        """
        key_df = self.key_frame.drop_duplicates()
        peptide_keys = _peptide_keys(self.group_keys)
        if self.alleles is None or "allele" not in self.group_keys:
            return key_df
        per_peptide = callable(self.alleles) or isinstance(
            self.alleles, Mapping
        )
        if not per_peptide and not self.alleles:
            return key_df
        if not peptide_keys:
            if per_peptide:
                raise ValueError(
                    "Per-peptide alleles need a peptide in the group key, "
                    "but the group key is allele-only. Pass a flat "
                    "sequence instead."
                )
            declared = pd.DataFrame({"allele": list(self.alleles)})
        else:
            declared = self._declared_allele_rows(key_df, peptide_keys)
            if declared is None:
                return key_df
        if ALLELE_SET_COLUMN in self.group_keys:
            # A declared group is an ordinary per-allele group; it makes
            # no claim about a genotype the predictor scored.
            declared[ALLELE_SET_COLUMN] = ""
        # Observed groups first so row order is preserved; the declared
        # extras follow, and duplicates of observed ones fall away.
        return pd.concat(
            [key_df, declared[self.group_keys]], ignore_index=True,
        ).drop_duplicates()

    def _declared_allele_rows(self, key_df, peptide_keys):
        """Peptide keys crossed with the alleles declared for each.

        A flat sequence declares one set for every peptide. A mapping or
        callable declares a set per peptide, which is what a frame whose
        peptides were each reported against a different subset of a
        genotype needs: crossing every peptide with the union would
        invent per-allele groups for pairings that were never scored,
        and an expression reading only peptide-level evidence gives each
        of those a real number.

        Returns ``None`` when nothing was declared for any peptide.
        """
        peptides = key_df[peptide_keys].drop_duplicates()
        if not (callable(self.alleles) or isinstance(self.alleles, Mapping)):
            return peptides.merge(
                pd.DataFrame({"allele": list(self.alleles)}), how="cross",
            )

        lookup = _PeptideAlleleLookup(self.alleles, peptide_keys)
        counts = np.zeros(len(peptides), dtype=np.intp)
        alleles_out = []
        for i, row in enumerate(peptides.to_dict("records")):
            declared = lookup.for_peptide(row)
            if not declared:
                # No declaration for this peptide: it keeps only the
                # groups its rows actually name. Silence here is the
                # point — an undeclared peptide must not inherit
                # another's genotype.
                continue
            counts[i] = len(declared)
            alleles_out.extend(declared)
        lookup.check_all_used()
        if not alleles_out:
            return None
        expanded = peptides.iloc[
            np.repeat(np.arange(len(peptides)), counts)
        ].reset_index(drop=True)
        expanded.insert(0, "allele", alleles_out)
        return expanded

    def row_group_codes(self) -> np.ndarray:
        """Position within :attr:`group_index` of each row's group.

        The way to map a per-group Series back onto rows.  Prefer this
        over matching :meth:`row_group_tuples` against a set of keys:
        ``NaN`` never equals itself, and since Python 3.10 hashes by
        identity, so key lookups drop rows whose group key is null.
        Positions sidestep both.
        """
        if self._group_codes_cache is None:
            if self.df.empty:
                self._group_codes_cache = np.empty(0, dtype=int)
            else:
                if len(self.group_keys) == 1:
                    key = self.group_keys[0]
                    row_index = pd.Index(self.key_frame[key].infer_objects(), name=key)
                else:
                    row_index = pd.MultiIndex.from_frame(self.key_frame)
                codes = self.group_index.get_indexer(row_index)
                assert (codes >= 0).all(), (
                    "internal: row group key missing from group_index"
                )
                self._group_codes_cache = codes
        return self._group_codes_cache

    def first_row_positions(self) -> np.ndarray:
        """First positional row index in ``self.df`` for each group (``-1`` if projected)."""
        if self._first_row_positions_cache is None:
            n_groups = len(self.group_index)
            first_pos = np.full(n_groups, -1, dtype=np.intp)
            codes = self.row_group_codes()
            if len(codes):
                first_mask = ~pd.Index(codes).duplicated(keep="first")
                first_pos[codes[first_mask]] = np.flatnonzero(first_mask)
            self._first_row_positions_cache = first_pos
        return self._first_row_positions_cache

    def row_group_tuples(self) -> pd.Series:
        """Per-row group key, aligned to ``self.df.index``.

        A tuple of group-key values per row — or the bare value when
        there is a single group key, matching :attr:`group_index`.
        For mapping group results back onto rows, use
        :meth:`row_group_codes`: null keys make key-based lookups
        unreliable.
        """
        if self._group_tuples_cache is None:
            if self.df.empty:
                self._group_tuples_cache = pd.Series(
                    [], index=self.df.index, dtype=object
                )
            elif len(self.group_keys) == 1:
                self._group_tuples_cache = pd.Series(
                    self.key_frame[self.group_keys[0]].to_numpy(),
                    index=self.df.index,
                )
            else:
                self._group_tuples_cache = pd.Series(
                    list(zip(*[self.key_frame[k] for k in self.group_keys])),
                    index=self.df.index,
                )
        return self._group_tuples_cache

    def empty_series(self, fill=np.nan) -> pd.Series:
        """A Series of ``fill`` indexed by this context's group_index."""
        return pd.Series(fill, index=self.group_index, dtype=float)
