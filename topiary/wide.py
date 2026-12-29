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
        dtype = pd.concat(typed, ignore_index=True).dtype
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
    version_collision = False
    if "prediction_method_name" in df.columns and "predictor_version" in df.columns:
        named_df = df.dropna(subset=["prediction_method_name"])
        if not named_df.empty:
            normalized_versions = named_df["predictor_version"].map(model_version_str)
            stated_mask = normalized_versions.astype(bool)
            if stated_mask.any():
                version_counts = (
                    normalized_versions[stated_mask]
                    .groupby(named_df.loc[stated_mask, "prediction_method_name"])
                    .nunique()
                )
                if (version_counts > 1).any():
                    version_collision = True
                    colliding = version_counts[version_counts > 1].index.tolist()
                    warnings.warn(
                        f"Multiple predictor versions for {colliding}; "
                        "including version in wide column names",
                        UserWarning,
                        stacklevel=2,
                    )

    work = df.copy()

    # Build model key per row.
    if "prediction_method_name" in work.columns:
        model_col = work["prediction_method_name"].astype(object).fillna("unknown").astype(str)
    else:
        model_col = pd.Series("unknown", index=work.index)

    model_key_parts = {}
    if version_collision and "predictor_version" in work.columns:
        version_col = work["predictor_version"].map(model_version_str).fillna("")
        work["_model_key"] = model_col + "_" + version_col
        for key, method, version in zip(
            work["_model_key"], model_col, version_col
        ):
            model_key_parts[str(key)] = [str(method), str(version) or None]
    else:
        work["_model_key"] = model_col
        for key, method in zip(work["_model_key"], model_col):
            model_key_parts[str(key)] = [str(method), None]

    work["_kind_short"] = work["kind"].apply(kind_short_name)

    # Build model→version metadata for .attrs.
    model_versions = {}
    observed_methods = set()
    if "prediction_method_name" in df.columns:
        observed_methods = {
            str(method).strip()
            for method in df["prediction_method_name"].dropna().unique()
            if str(method).strip()
        }
    if "prediction_method_name" in df.columns and "predictor_version" in df.columns:
        for method, rows in (
            df.dropna(subset=["prediction_method_name"])
            .groupby("prediction_method_name", sort=False)
        ):
            method_str = str(method).strip()
            if not method_str:
                continue
            for version in rows["predictor_version"]:
                version_str = model_version_str(version)
                if version_str:
                    model_versions[method_str] = version_str
                    break
    attr_models = getattr(df, "attrs", {}).get("topiary_models", {})
    if observed_methods and hasattr(attr_models, "items"):
        for method, version in attr_models.items():
            method_str = str(method).strip()
            if not method_str or method_str not in observed_methods:
                continue
            version_str = model_version_str(version)
            if version_str and not model_versions.get(method_str):
                model_versions[method_str] = version_str

    # Group each row before melting, and carry the id through the melt.
    # Recovering the grouping afterwards by merging the melted frame back
    # on every group column required each of those columns to be
    # hashable, which an annotation topiary itself produces need not be:
    # an RNA-derived fragment carries a list of supporting transcripts
    # (#287). The id says which rows belong together; the values only
    # have to survive the trip.
    group_ids = _group_ids(work, group_cols)
    work["_topiary_group_id"] = group_ids
    context_columns = [column for column in MODEL_METADATA_COLUMNS if column in work]
    if context_columns and work.groupby(
            ["_topiary_group_id", "_model_key", "_kind_short"], dropna=False
            )[context_columns].nunique(dropna=False).gt(1).any(axis=None):
        raise ValueError("Conflicting scanner input policies or model identity for one wide model/kind slot. "
                         "Retain long form or convert each separately.")
    if group_cols:
        group_index = _distinct_group_rows(work, group_cols, ids=group_ids)
        group_index["_topiary_group_id"] = range(len(group_index))
    else:
        group_index = pd.DataFrame({"_topiary_group_id": [0]})

    # Check and drop duplicate (group, model, kind) rows before melting so all
    # wide fields come from the same first row rather than stitching non-NA
    # cells across duplicate rows (#981).
    carried = ["_topiary_group_id", "_model_key", "_kind_short"]
    dup_mask = work.duplicated(subset=carried, keep="first")
    if dup_mask.any():
        n_dupes = int(work.loc[dup_mask, carried].drop_duplicates().shape[0])
        warnings.warn(
            f"{n_dupes} duplicate (group, model, kind) entries found; "
            "keeping first value",
            UserWarning,
            stacklevel=2,
        )
        work = work.loc[~dup_mask]

    # Melt each long field into wide column entries.
    records = []
    context_wide_columns = set()
    for long_field, wide_field in LONG_TO_WIDE_FIELD.items():
        if long_field not in work.columns:
            continue
        temp = work[carried + [long_field]].copy()
        temp["_wide_col"] = (
            temp["_model_key"] + "_" + temp["_kind_short"] + "_" + wide_field
        )
        if long_field in MODEL_METADATA_COLUMNS:
            context_wide_columns.update(temp["_wide_col"])
        temp = temp.rename(columns={long_field: "_wide_val"})
        records.append(temp[["_topiary_group_id", "_wide_col", "_wide_val"]])

    if context_columns:
        presence = work[carried].copy()
        presence["_wide_col"] = presence["_model_key"] + "_" + presence["_kind_short"] + "_present"
        presence["_wide_val"] = True
        records.append(presence[["_topiary_group_id", "_wide_col", "_wide_val"]])

    if not records:
        return _distinct_group_rows(work, group_cols, ids=group_ids)

    melted = pd.concat(records, ignore_index=True)

    wide_values = melted.pivot_table(
        index="_topiary_group_id",
        columns="_wide_col",
        values="_wide_val",
        aggfunc="first",
    ).reset_index()
    wide_values.columns.name = None
    # Unknown declarations are meaningful schema, even when every value is
    # missing and pivot_table would otherwise drop the entire column.
    for column in sorted(context_wide_columns - set(wide_values)):
        wide_values[column] = np.nan
    # ``_wide_val`` becomes object-typed when numeric predictions and string
    # WT metadata share the melt. Restore the declared numeric prediction
    # fields after pivoting so callers can rank/filter without another cast.
    for column in wide_values.columns:
        parsed = _parse_wide_column(column)
        if parsed is not None and parsed[2] in {"flanks_supplied", "present"}:
            wide_values[column] = pd.array(wide_values[column], dtype="boolean")
        elif parsed is not None and parsed[2] not in ("wt_method", "wt_version", *MODEL_IDENTITY_COLUMNS):
            wide_values[column] = pd.to_numeric(wide_values[column], errors="coerce")
    # An annotation column carried through from the long frame can be
    # named exactly like a column about to be generated. pandas would
    # rename *both* sides to _x / _y, silently: the canonical name would
    # then not exist at all, from_wide would find no value for it, and
    # the prediction would be lost with nothing said — the same silent
    # round-trip loss as #208 and #211, one layer up, at the point where
    # the names are finally assembled. Refuse it, naming the columns.
    generated = set(wide_values.columns) - {"_topiary_group_id"}
    clash = sorted(set(group_index.columns) & generated)
    if clash:
        raise ValueError(
            f"Column name(s) {clash} already exist on the frame and would "
            f"collide with the wide-form prediction column(s) to_wide "
            f"generates for the same name. Rename or drop them before "
            f"converting; keeping both is not possible, since a wide "
            f"frame addresses a prediction by exactly that name."
        )
    wide = (
        group_index
        .merge(wide_values, on="_topiary_group_id", how="left")
        .drop(columns=["_topiary_group_id"])
    )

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
