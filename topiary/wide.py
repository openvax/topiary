"""Wide/long DataFrame conversion for Topiary prediction DataFrames.

Long form: one row per (peptide, allele, model, kind).
Wide form: one row per (peptide, allele, source), prediction columns become
``{model_key}_{kind}_{field}`` (e.g. ``netmhcpan_affinity_value``), where
*model_key* is the method name, or ``{method}_{version}`` where one
method is present at several versions and the bare name could not hold
both. Wildtype predictions use ``wt_value``, ``wt_score``, ``wt_rank``,
``wt_method``, and ``wt_version`` field suffixes.
``attrs["topiary_model_keys"]`` records which model key is which.
"""

from collections.abc import Mapping
import functools
from typing import Any
import warnings

import numpy as np
import pandas as pd

from .io import model_version_str
from .prediction_columns import MODEL_IDENTITY_COLUMNS
from .ranking import known_kinds, kind_name, kind_short_name, KIND_ALIASES

# Columns that are prediction-specific and get pivoted in wide form.
PREDICTION_COLUMNS = frozenset({
    *MODEL_IDENTITY_COLUMNS,
    "kind", "score", "value", "percentile_rank",
    "prediction_method_name", "predictor_version", "prediction_run_name",
    "affinity", "wt_value", "wt_score", "wt_percentile_rank",
    "wt_prediction_method_name", "wt_predictor_version", "wt_affinity",
})

#: Model/kind-specific scanner declarations, not source-occurrence annotations.
#: Wide tables pivot these fields alongside each model's measurements. Actual
#: n_flank/c_flank strings remain occurrence context.
PROTEIN_SCAN_METADATA_COLUMNS = (
    "prediction_flanks_supplied", "prediction_n_flank_limit", "prediction_c_flank_limit",
)
MODEL_METADATA_COLUMNS = PROTEIN_SCAN_METADATA_COLUMNS + MODEL_IDENTITY_COLUMNS

# Combined-source tables retain measurement identity even when all scores are
# absent. These columns also prevent sparse unions from inventing model rows.
SOURCE_PREDICTION_COLUMNS = {
    "kind": "source_prediction_kind",
    "prediction_method_name": "source_prediction_method",
    "predictor_version": "source_predictor_version",
    "prediction_run_name": "source_prediction_run_name",
}

# Wide-form field suffixes.
WIDE_FIELDS = frozenset({"value", "score", "rank"})

# Long column name → wide field suffix.
LONG_TO_WIDE_FIELD = {
    "value": "value",
    "score": "score",
    "percentile_rank": "rank",
    "wt_value": "wt_value",
    "wt_score": "wt_score",
    "wt_percentile_rank": "wt_rank",
    "wt_prediction_method_name": "wt_method",
    "wt_predictor_version": "wt_version",
    **{column: column.removeprefix("prediction_") for column in MODEL_METADATA_COLUMNS},
}

# Wide field suffix → long column name.
WIDE_TO_LONG_FIELD: dict[str, str | None] = {v: k for k, v in LONG_TO_WIDE_FIELD.items()}
# A presence bit preserves rows whose scores and input declarations are all
# missing, and distinguishes them from another model's absent measurement.
WIDE_TO_LONG_FIELD["present"] = None


def concat_frames(frames):
    """Concatenate DataFrames while preserving nullable dtypes across all-NA columns.

    Pandas infers ``object`` or ``float`` for columns containing only
    ``None`` / ``NaN``, and pandas 3+ changes how all-NA inputs influence
    concatenation dtypes. This helper gives all-NA placeholder columns the
    concrete nullable dtype supplied by sibling frames while keeping
    explicitly nullable extension dtypes and columns missing in every input.

    Parameters
    ----------
    frames : sequence of pandas.DataFrame
        Non-empty sequence of DataFrames to stack vertically with a fresh
        ``RangeIndex``.

    Returns
    -------
    pandas.DataFrame
        Concatenated frame with consolidated block layout when placeholder
        columns were normalized.
    """
    untyped = [
        {column for column in frame
         if not isinstance(frame[column].dtype, pd.api.extensions.ExtensionDtype)
         and frame[column].dtype.kind in "Of" and frame[column].isna().all()}
        for frame in frames
    ]
    replacements: list[dict[str, pd.Series]] = [{} for _ in frames]
    for column in set().union(*untyped):
        typed = [frame[column] for frame, missing in zip(frames, untyped)
                 if column in frame and column not in missing]
        if not typed or not any(values.notna().any() for values in typed):
            continue
        # Determine common dtype on 0-row slices rather than concatenating full
        # Series data across sibling frames (#985).
        dtype = pd.concat([values.iloc[:0] for values in typed], ignore_index=True).dtype
        if dtype == object or (
            dtype.kind in "biu" and not isinstance(dtype, pd.api.extensions.ExtensionDtype)
        ):
            # NumPy integers and booleans cannot hold a missing value.
            continue
        for frame, missing, replacement in zip(frames, untyped, replacements):
            if column in missing:
                replacement[column] = pd.Series(index=frame.index, dtype=dtype)
    prepared = []
    for frame, replacement in zip(frames, replacements):
        if replacement:
            frame = frame.copy(deep=False)
            for column, values in replacement.items():
                frame[column] = values
        prepared.append(frame)
    combined = pd.concat(prepared, ignore_index=True)
    # Replacing columns can fragment wide reports into hundreds of blocks.
    # Consolidate after normalization so subsequent column additions stay cheap.
    return combined.copy() if any(replacements) else combined


@functools.lru_cache(maxsize=1)
def known_kind_short_names():
    """Return known prediction-kind short names sorted longest-first.

    Longest-first ordering ensures multi-word kinds such as
    ``"antigen_processing"`` match before shorter suffixes when parsing
    wide-form column names.

    Returns
    -------
    tuple of str
        Unique short kind names from :func:`~topiary.known_kinds` formatted
        via :func:`~topiary.kind_short_name`, sorted by descending length.
    """
    names = set()
    for kind in known_kinds():
        names.add(kind_short_name(kind))
    return tuple(sorted(names, key=len, reverse=True))


def _kind_short_to_canonical(short_name):
    """Map a short kind name back to the canonical mhctools kind name string."""
    kind = KIND_ALIASES.get(short_name)
    if kind is None:
        return short_name
    return kind_name(kind)


def _parse_wide_column(col_name):
    """Parse a wide-form column name into (model_key, kind_short, field).

    Returns None if the column does not match the
    ``{model_key}_{kind}_{field}`` pattern where kind is a known
    prediction kind and field is one of value/score/rank or their
    wt_value/wt_score/wt_rank/wt_method/wt_version companions. The model key
    is returned whole: whether it encodes a version is not decidable from the
    name, and ``from_wide`` resolves it from
    ``attrs["topiary_model_keys"]`` instead.
    """
    # WT fields contain an underscore, so match the longest suffix rather
    # than splitting only the final token.
    field = next(
        (
            candidate for candidate in sorted(
                WIDE_TO_LONG_FIELD, key=len, reverse=True,
            )
            if col_name.endswith(f"_{candidate}")
        ),
        None,
    )
    if field is None:
        return None
    prefix = col_name[:-(len(field) + 1)]

    # Try matching against known kind short names, longest first, so
    # multi-underscore kinds like "antigen_processing" match before
    # shorter kinds.
    for kind_short in known_kind_short_names():
        if prefix == kind_short:
            # Kind-only column with no model prefix — unusual but valid
            return (None, kind_short, field)
        if prefix.endswith("_" + kind_short):
            model_key = prefix[: -(len(kind_short) + 1)]
            if model_key:
                return (model_key, kind_short, field)

    return None


#: Marks a stand-in built for a container cell, so it cannot collide
#: with a string cell that happens to look like one.
_GROUP_TOKEN_TAG = "__topiary_group_token__"
_GROUP_BOOLEAN_TAG = object()

#: One stand-in for every spelling of a missing value, so two rows that
#: are both missing an annotation land in the same group. Comparing the
#: raw values would not: ``nan != nan``.
_GROUP_MISSING = ("__topiary_group_missing__",)


def _token_sort_key(item):
    if isinstance(item, tuple) and item and item[0] is _GROUP_BOOLEAN_TAG:
        return ("bool", "1" if item[1] else "0")
    return (type(item).__qualname__, repr(item))


def _normalized_container(value):
    """A hashable, order-canonical copy of one container cell.

    Sequences keep their order — two orders of the same transcripts are
    two different annotations — while sets and mappings do not, because
    iteration order is not part of their value. Preserve the container
    kind at every depth: a mapping is not a sequence of key/value pairs.
    """
    if isinstance(value, (bool, np.bool_)):
        return (_GROUP_BOOLEAN_TAG, bool(value))
    try:
        if pd.isna(value):
            return _GROUP_MISSING
    except (TypeError, ValueError):
        pass
    if isinstance(value, Mapping):
        items = [
            (_normalized_container(key), _normalized_container(item))
            for key, item in value.items()
        ]
        return (
            "mapping",
            tuple(
                sorted(
                    items,
                    key=lambda kv: (_token_sort_key(kv[0]), _token_sort_key(kv[1])),
                )
            ),
        )
    if isinstance(value, (set, frozenset)):
        normalized_items = [_normalized_container(item) for item in value]
        return ("set", tuple(sorted(normalized_items, key=_token_sort_key)))
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return ("sequence", tuple(_normalized_container(item) for item in value))
    return value


def group_token(value):
    """Return a hashable equality token for one annotation or metadata cell.

    Topiary frames can carry unhashable containers (for example
    ``supporting_reference_transcripts`` lists or ``measurement_context``
    dicts) as well as mixed missing-value spellings (``None``, ``NaN``,
    ``pd.NA``) and booleans alongside integers. Grouping or comparing cells
    directly raises ``TypeError: unhashable type``, fails ``nan == nan``, or
    conflates ``True`` with ``1``.

    Parameters
    ----------
    value : object
        Any scalar, missing value, sequence, set, mapping, or array cell.

    Returns
    -------
    object
        A hashable token suitable for grouping, deduplication, and equality
        checks. Missing values collapse to one sentinel, booleans stay
        distinct from ``0`` / ``1``, sequences preserve element order, and
        mappings and sets normalize key/element order. The caller's original
        value is never mutated.
    """
    if isinstance(value, (bool, np.bool_)):
        # Boolean provenance must not compare equal to numeric zero or one.
        return (_GROUP_BOOLEAN_TAG, bool(value))
    if isinstance(value, (Mapping, set, frozenset, list, tuple, np.ndarray)):
        return (_GROUP_TOKEN_TAG, _normalized_container(value))
    # pd.isna(None) is already True, so a separate `value is None` check
    # ahead of it would only re-decide a case this one already covers.
    try:
        if pd.isna(value):
            return _GROUP_MISSING
    except (TypeError, ValueError):
        # pd.isna on a container answers elementwise; a container is
        # present by definition, so fall through to tokenizing it.
        pass
    try:
        hash(value)
    except TypeError:
        return (_GROUP_TOKEN_TAG, _normalized_container(value))
    return value


def _group_ids(df, group_cols):
    """A group id per row, in first-appearance order.

    **The one place that decides which rows are the same group**, so the
    id attached to a melted row and the row written to the output cannot
    disagree about it. Columns are coded independently and the codes
    combined, which keeps pandas' own null handling: two rows missing the
    same annotation group together, where comparing ``nan`` to ``nan``
    would have split them.
    """
    if not group_cols:
        return np.zeros(len(df), dtype=int)
    codes = []
    for column in group_cols:
        series = df[column]
        if pd.api.types.is_object_dtype(series):
            # Mixed scalar columns need the same typed comparison as nested
            # annotations; pandas otherwise coalesces False/0 and True/1.
            series = series.map(group_token)
        try:
            column_codes, _ = pd.factorize(series, use_na_sentinel=True)
        except TypeError:
            column_codes, _ = pd.factorize(
                series.map(group_token), use_na_sentinel=True
            )
        codes.append(column_codes)
    ids, _ = pd.factorize(pd.Series(list(zip(*codes))))
    return ids


def _distinct_group_rows(df, group_cols, ids=None):
    """One row per distinct group, first-appearance order, values intact.

    The rows come back by position rather than being rebuilt, so a
    container-valued annotation is the same object it was on the way in
    — deduplicating through a hashable stand-in would otherwise hand the
    caller the stand-in.

    Pass *ids* when the caller has already grouped the same rows, so the
    id attached to a melted row and the row written to the output are
    the same answer rather than two computations of it.
    """
    columns = list(group_cols)
    if len(df) == 0 or not columns:
        return df[columns].drop_duplicates().reset_index(drop=True)
    if ids is None:
        ids = _group_ids(df, columns)
    _, first_positions = np.unique(ids, return_index=True)
    return df.iloc[first_positions][columns].reset_index(drop=True)


def detect_form(df):
    """Detect whether a DataFrame is in long or wide form.

    Returns ``"long"``, ``"wide"``, or ``"unknown"``.
    """
    if "kind" in df.columns:
        return "long"
    for col in df.columns:
        if _parse_wide_column(col) is not None:
            return "wide"
    return "unknown"


def to_wide(df):
    """Convert a long-form prediction DataFrame to wide form.

    Parameters
    ----------
    df : pandas.DataFrame
        Long-form DataFrame with a ``kind`` column.

    Returns
    -------
    pandas.DataFrame
        Wide-form DataFrame where prediction columns become
        ``{model_key}_{kind}_{field}`` columns. Wildtype fields use
        ``wt_value``, ``wt_score``, ``wt_rank``, ``wt_method``, and
        ``wt_version`` as their field suffixes.
        Scanner declarations and model identity use per-model/kind fields
        and a ``present`` bit. Conflicting metadata for one slot raises
        ValueError. Retain long form or export those models separately.
    """
    if hasattr(df, "wide_df") and hasattr(df, "metadata") and hasattr(df, "df"):
        return df.wide_df

    if "kind" not in df.columns:
        raise ValueError(
            "DataFrame is not in long form: missing 'kind' column"
        )

    group_cols = [c for c in df.columns
                  if c not in PREDICTION_COLUMNS and c not in PROTEIN_SCAN_METADATA_COLUMNS]

    if df.empty:
        return _distinct_group_rows(df, group_cols)

    # Determine model keys. Include version only when one method has multiple
    # distinct *stated* versions (blank/null versions are unstated, #981).
    # Deduplicate (method, version) pairs once instead of mapping every row (#985).
    version_collision = False
    has_method = "prediction_method_name" in df.columns
    has_version = "predictor_version" in df.columns
    model_versions: dict[str, str] = {}
    observed_methods: set[str] = set()
    if has_method:
        pair_cols = ["prediction_method_name", "predictor_version"] if has_version else ["prediction_method_name"]
        dedup_pairs = df[pair_cols].drop_duplicates()
        methods_by_ver: dict[Any, set[str]] = {}
        method_arr = dedup_pairs["prediction_method_name"].to_numpy(copy=False)
        ver_arr = dedup_pairs["predictor_version"].to_numpy(copy=False) if has_version else None
        for idx, raw_method in enumerate(method_arr):
            if pd.isna(raw_method):
                continue
            method_str = str(raw_method).strip()
            if method_str:
                observed_methods.add(method_str)
            if ver_arr is not None:
                v_str = model_version_str(ver_arr[idx])
                if v_str:
                    methods_by_ver.setdefault(raw_method, set()).add(v_str)
                    if method_str and method_str not in model_versions:
                        model_versions[method_str] = v_str
        colliding = [m for m, vers in methods_by_ver.items() if len(vers) > 1]
        if colliding:
            version_collision = True
            warnings.warn(
                f"Multiple predictor versions for {colliding}; "
                "including version in wide column names",
                UserWarning,
                stacklevel=2,
            )

    attr_models = getattr(df, "attrs", {}).get("topiary_models", {})
    if observed_methods and hasattr(attr_models, "items"):
        for method, version in attr_models.items():
            method_str = str(method).strip()
            if not method_str or method_str not in observed_methods:
                continue
            version_str = model_version_str(version)
            if version_str and not model_versions.get(method_str):
                model_versions[method_str] = version_str

    # Build per-row model_key and kind_short via unique-value maps (no full df copy).
    if has_method:
        raw_method_col = df["prediction_method_name"]
        uniq_methods = pd.unique(raw_method_col.to_numpy(copy=False))
        method_str_map = {
            m: ("unknown" if pd.isna(m) else str(m)) for m in uniq_methods
        }
        model_col = raw_method_col.map(method_str_map)
        if model_col.isna().any():
            model_col = model_col.fillna("unknown")
    else:
        model_col = pd.Series("unknown", index=df.index, dtype="object")

    model_key_parts: dict[str, list[str | None]] = {}
    if version_collision and has_version:
        raw_ver_col = df["predictor_version"]
        uniq_vers = pd.unique(raw_ver_col.to_numpy(copy=False))
        ver_str_map = {v: model_version_str(v) for v in uniq_vers}
        version_col = raw_ver_col.map(ver_str_map).fillna("")
        model_key_series = model_col.astype(str) + "_" + version_col.astype(str)
        uniq_mk_pairs = pd.DataFrame(
            {"_mk": model_key_series, "_m": model_col, "_v": version_col}
        ).drop_duplicates(subset=["_mk"], keep="last")
        for key, method, version in zip(
            uniq_mk_pairs["_mk"].tolist(),
            uniq_mk_pairs["_m"].tolist(),
            uniq_mk_pairs["_v"].tolist(),
        ):
            model_key_parts[str(key)] = [str(method), str(version) or None]
    else:
        model_key_series = model_col.astype(str)
        for method in pd.unique(model_key_series.to_numpy(copy=False)):
            method_s = str(method)
            model_key_parts[method_s] = [method_s, None]

    raw_kind_col = df["kind"]
    kind_short_map = {k: kind_short_name(k) for k in pd.unique(raw_kind_col.to_numpy(copy=False))}
    kind_short_series = raw_kind_col.map(kind_short_map)

    # Group each row before scattering, and carry the id rather than merging
    # on every annotation column (which may hold unhashable lists/dicts, #287).
    group_ids = _group_ids(df, group_cols)
    n_groups = int(group_ids.max()) + 1 if len(group_ids) else 0
    if group_cols:
        group_index = _distinct_group_rows(df, group_cols, ids=group_ids)
    else:
        group_index = pd.DataFrame(index=pd.RangeIndex(1))
        n_groups = 1

    # Factorize (model_key, kind_short) slots into compact integer IDs so duplicate
    # detection, conflict checking, and native-dtype scatter avoid object-dtype
    # melt + pivot_table completely (#985).
    slot_tuples = list(
        zip(model_key_series.tolist(), kind_short_series.tolist())
    )
    slot_codes, unique_slots_arr = pd.factorize(pd.Series(slot_tuples, dtype=object), sort=False)
    unique_slots = list(unique_slots_arr)
    n_slots = len(unique_slots)

    context_columns = [column for column in MODEL_METADATA_COLUMNS if column in df.columns]
    present_fields = [
        (long_field, wide_field)
        for long_field, wide_field in LONG_TO_WIDE_FIELD.items()
        if long_field in df.columns
    ]

    if not present_fields and not context_columns:
        return _distinct_group_rows(df, group_cols, ids=group_ids)

    use_int_pair = n_groups * n_slots < (1 << 62)
    if use_int_pair:
        pair_key: Any = group_ids.astype(np.int64) * np.int64(n_slots) + slot_codes.astype(np.int64)
        dup_mask = pd.Index(pair_key).duplicated(keep="first")
    else:
        pair_key = pd.MultiIndex.from_arrays([group_ids, slot_codes])
        dup_mask = pair_key.duplicated(keep="first")

    if dup_mask.any():
        if context_columns:
            # Only duplicated (group, model, kind) slots can carry conflicting
            # scanner declarations or model identities.
            dup_all = (
                pd.Index(pair_key).duplicated(keep=False)
                if use_int_pair
                else pair_key.duplicated(keep=False)
            )
            dup_positions = np.flatnonzero(dup_all)
            dup_keys = pair_key[dup_positions]
            if (
                df[context_columns]
                .iloc[dup_positions]
                .groupby(dup_keys, sort=False, dropna=False)
                .nunique(dropna=False)
                .gt(1)
                .any(axis=None)
            ):
                raise ValueError(
                    "Conflicting scanner input policies or model identity for one wide model/kind slot. "
                    "Retain long form or convert each separately."
                )
        n_dupes = int(
            pd.Index(pair_key[dup_mask]).nunique()
            if use_int_pair
            else pair_key[dup_mask].nunique()
        )
        warnings.warn(
            f"{n_dupes} duplicate (group, model, kind) entries found; "
            "keeping first value",
            UserWarning,
            stacklevel=2,
        )
        keep_pos = np.flatnonzero(~dup_mask)
        keep_gids = group_ids[keep_pos]
        keep_slots = slot_codes[keep_pos]
    else:
        keep_pos = np.arange(len(df), dtype=np.intp)
        keep_gids = group_ids
        keep_slots = slot_codes

    # Partition surviving row positions by slot in one O(N) pass.
    if n_slots == 1:
        slot_order_slices = [(0, keep_pos, keep_gids)]
    else:
        slot_sort = np.argsort(keep_slots, kind="stable")
        sorted_slots = keep_slots[slot_sort]
        sorted_pos = keep_pos[slot_sort]
        sorted_gids = keep_gids[slot_sort]
        boundaries = np.flatnonzero(np.diff(sorted_slots)) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [len(sorted_slots)]))
        slot_order_slices = [
            (int(sorted_slots[s]), sorted_pos[s:e], sorted_gids[s:e])
            for s, e in zip(starts, ends)
        ]

    string_wide_fields = frozenset(("wt_method", "wt_version", *MODEL_IDENTITY_COLUMNS))
    regular_cols: dict[str, Any] = {}
    all_na_context_cols: dict[str, Any] = {}

    for slot_idx, row_positions, target_gids in slot_order_slices:
        mk, ks = unique_slots[slot_idx]
        prefix = f"{mk}_{ks}_"
        for long_field, wide_field in present_fields:
            col_name = prefix + wide_field
            vals = df[long_field].iloc[row_positions]
            is_meta = long_field in MODEL_METADATA_COLUMNS
            if vals.isna().all():
                if not is_meta:
                    continue
                if wide_field == "flanks_supplied":
                    all_na_context_cols[col_name] = pd.array([pd.NA] * n_groups, dtype="boolean")
                elif wide_field in string_wide_fields:
                    all_na_context_cols[col_name] = np.full(n_groups, np.nan, dtype=object)
                else:
                    all_na_context_cols[col_name] = np.full(n_groups, np.nan, dtype=np.float64)
                continue

            if wide_field == "flanks_supplied":
                arr = pd.array([pd.NA] * n_groups, dtype="boolean")
                arr[target_gids] = pd.array(vals, dtype="boolean")
                regular_cols[col_name] = arr
            elif wide_field in string_wide_fields:
                arr_obj = np.full(n_groups, np.nan, dtype=object)
                arr_obj[target_gids] = vals.to_numpy(dtype=object, copy=False)
                regular_cols[col_name] = arr_obj
            else:
                num = pd.to_numeric(vals, errors="coerce").to_numpy(dtype=np.float64, copy=False)
                arr_f = np.full(n_groups, np.nan, dtype=np.float64)
                arr_f[target_gids] = num
                regular_cols[col_name] = arr_f

        if context_columns:
            pres_col = prefix + "present"
            pres_arr = pd.array([pd.NA] * n_groups, dtype="boolean")
            pres_arr[target_gids] = True
            regular_cols[pres_col] = pres_arr

    ordered_cols: dict[str, Any] = {}
    for col_name in sorted(regular_cols):
        ordered_cols[col_name] = regular_cols[col_name]
    for col_name in sorted(all_na_context_cols):
        if col_name not in ordered_cols:
            ordered_cols[col_name] = all_na_context_cols[col_name]

    generated = set(ordered_cols)
    clash = sorted(set(group_index.columns) & generated)
    if clash:
        raise ValueError(
            f"Column name(s) {clash} already exist on the frame and would "
            f"collide with the wide-form prediction column(s) to_wide "
            f"generates for the same name. Rename or drop them before "
            f"converting; keeping both is not possible, since a wide "
            f"frame addresses a prediction by exactly that name."
        )

    wide_values = pd.DataFrame(ordered_cols, index=group_index.index)
    if group_cols:
        wide = pd.concat([group_index, wide_values], axis=1)
    else:
        wide = wide_values.reset_index(drop=True)

    if model_versions:
        wide.attrs["topiary_models"] = model_versions
    if model_key_parts:
        # What each model key was built from. from_wide reads this rather
        # than trying to reverse the concatenation by guessing at a
        # suffix: a method genuinely named "netmhcpan_4.1b" and an
        # encoded (netmhcpan, 4.1b) are the same string, and only the
        # writer knows which it made.
        wide.attrs["topiary_model_keys"] = model_key_parts

    return wide


def from_wide(df, metadata=None):
    """Convert a wide-form prediction DataFrame back to long form.

    Parameters
    ----------
    df : pandas.DataFrame
        Wide-form DataFrame with ``{model_key}_{kind}_{field}`` columns.
    metadata : topiary.io.Metadata, optional
        If provided, model versions are used to populate
        ``predictor_version``.

    Returns
    -------
    pandas.DataFrame
        Long-form DataFrame with ``kind``, ``score``, ``value``,
        ``percentile_rank``, ``prediction_method_name``, and
        ``predictor_version`` columns, plus the corresponding ``wt_*``
        prediction fields when the wide input states them.
        Per-model scanner metadata and presence bits restore only recorded
        measurements, including all-null scores. Legacy flat scanner metadata
        remains readable; mixing flat and per-model declarations for the same
        field raises ValueError instead of choosing one silently.
    """
    if hasattr(df, "long_df") and hasattr(df, "metadata") and hasattr(df, "df"):
        return df.long_df

    # Classify columns.
    pred_mapping: dict[tuple[str, str], dict[str, str]] = {}  # (model_key, kind_short) → {field: col_name}
    group_cols = []

    for col in df.columns:
        parsed = _parse_wide_column(col)
        if parsed is not None:
            model_key, kind_short, field = parsed
            key = (model_key, kind_short)
            pred_mapping.setdefault(key, {})[field] = col
        else:
            group_cols.append(col)

    source_identity = set(SOURCE_PREDICTION_COLUMNS.values()) <= set(df)
    if not pred_mapping:
        # No prediction columns found — return as-is with empty long columns.
        result = df.copy()
        for col in ["kind", "score", "value", "percentile_rank",
                     "prediction_method_name", "predictor_version", "affinity"]:
            if col not in result.columns:
                result[col] = np.nan
        if source_identity:
            for column, source_column in SOURCE_PREDICTION_COLUMNS.items():
                result[column] = result[source_column]
        return result

    # Build version lookup from metadata.
    version_lookup: dict[str, Any] = {}
    if metadata is not None and hasattr(metadata, "models"):
        version_lookup = metadata.models or {}
    # Also check .attrs if available.
    if not version_lookup and hasattr(df, "attrs"):
        version_lookup = df.attrs.get("topiary_models", {})
    key_parts: dict[str, Any] = {}
    if metadata is not None and hasattr(metadata, "extra"):
        key_parts = (metadata.extra or {}).get("topiary_model_keys") or {}
    if not key_parts and hasattr(df, "attrs"):
        key_parts = df.attrs.get("topiary_model_keys") or {}

    # For each group-key row, emit one long row per (model, kind).
    group_df = df[group_cols]
    long_rows = []
    represented = pd.Series(False, index=df.index)

    for mk_kind, field_map in pred_mapping.items():
        model_key, kind_short = mk_kind
        canonical_kind = _kind_short_to_canonical(kind_short)

        chunk = group_df.copy()
        chunk["kind"] = canonical_kind

        # Prefer what the writer recorded: when one method has several
        # versions its key is "{method}_{version}", and only the writer
        # knows whether a given key was built that way or is simply a
        # method whose name ends in something that looks like one.
        recorded = key_parts.get(model_key)
        if recorded:
            method_name, version = recorded[0], recorded[1]
            if version is None:
                version = version_lookup.get(model_key, np.nan)
        else:
            method_name = model_key
            version = version_lookup.get(model_key, np.nan)
        chunk["prediction_method_name"] = method_name
        chunk["predictor_version"] = version

        for wide_field, long_col in WIDE_TO_LONG_FIELD.items():
            if long_col is None:
                continue
            if wide_field in field_map:
                if long_col in MODEL_METADATA_COLUMNS and long_col in group_cols:
                    raise ValueError(f"Both flat and model-specific metadata supplied for {long_col}")
                chunk[long_col] = df[field_map[wide_field]].values
            elif long_col not in MODEL_METADATA_COLUMNS:
                chunk[long_col] = np.nan

        # Old wide frames have only numeric WT fields. Preserve their
        # established interpretation that WT was produced by the MT model,
        # while allowing new frames to state distinct WT method/version
        # metadata explicitly and round-trip it without loss.
        has_wt_prediction = any(field.startswith("wt_") for field in field_map)
        if "wt_method" not in field_map:
            chunk["wt_prediction_method_name"] = (
                method_name if has_wt_prediction else np.nan
            )
        if "wt_version" not in field_map:
            chunk["wt_predictor_version"] = (
                version if has_wt_prediction else np.nan
            )

        if source_identity:
            # Combined tables retain one source row per measurement. Sparse
            # unions and ORF-only rows must not acquire invented model rows
            # merely because another source supplied that wide column.
            mask = (chunk.source_prediction_kind.eq(canonical_kind)
                    & chunk.source_prediction_method.astype(object).fillna("unknown").astype(str).eq(method_name))
            if recorded and model_key != method_name:
                mask &= chunk.source_predictor_version.map(model_version_str).eq(model_version_str(recorded[1]))
            represented |= mask
            chunk = chunk.loc[mask].copy()
            for column, source_column in SOURCE_PREDICTION_COLUMNS.items():
                chunk[column] = chunk[source_column]
        elif "present" in field_map:
            present = pd.Series(pd.array(df[field_map["present"]], dtype="boolean"), index=df.index)
            chunk = chunk.loc[present.fillna(False)].copy()
        long_rows.append(chunk)

    if source_identity:
        # Includes both ORF-only evidence and predictions whose all-null
        # numeric fields were dropped by the wide pivot.
        unpredicted = group_df.loc[~represented].copy()
        if not unpredicted.empty:
            for column, source_column in SOURCE_PREDICTION_COLUMNS.items():
                unpredicted[column] = unpredicted[source_column]
            long_rows.append(unpredicted)

    result = concat_frames(long_rows)

    # Reconstruct the affinity convenience column.
    is_affinity = result["kind"].apply(kind_name) == "pMHC_affinity"
    result["affinity"] = np.where(is_affinity, result["value"], np.nan)
    result["wt_affinity"] = np.where(
        is_affinity, result["wt_value"], np.nan,
    )

    return result
