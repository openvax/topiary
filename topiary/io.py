"""Read and write Topiary DataFrames with comment-block metadata.

File format
-----------
A topiary TSV/CSV file may begin with ``#key=value`` comment lines::

    #topiary_version=4.11.0
    #form=long
    #model:netmhcpan=4.1b
    #model:mhcflurry=2.1.1
    peptide\\tallele\\tkind\\t...

Standard tools (``pd.read_csv(comment="#")``) skip these lines and read
the data normally.  Topiary's ``read_tsv`` / ``read_csv`` additionally
parse the comment block into a :class:`Metadata` object.

Files containing ``n_flank`` or ``c_flank`` also record
``#topiary_flank_encoding=escaped-v1``. In those columns only, an empty cell is
a known empty sequence and ``<NA>`` is missing context. Literal ``<NA>`` and
strings starting with a backslash are escaped with one leading backslash.
Readers of unmarked legacy files keep the original pandas NA interpretation;
their blank cells cannot establish known termini.

Other columns containing only strings and missing values use the same cell
encoding, declared by ``#topiary_text_encoding`` with its version and column
names. This preserves identifiers such as ``001`` and literal sequence text
such as ``NA`` without changing numeric measurement columns.

Columns containing dicts or lists, such as
``measurement_context``, are written as one JSON document per cell and
declared by ``#topiary_json_encoding``; missing cells are ``<NA>``. Readers
decode them back into dicts and lists. Homogeneous structured columns use
``json-v1``; mixed structured/scalar columns use ``json-v2`` to preserve scalar
types too, including literal strings that resemble JSON. Object columns with
integer/boolean annotations and nullable integer/boolean columns also use
``json-v2`` so missing cells cannot
promote integers to floats. Ordinary numeric measurement columns keep numeric
inference. Values follow JSON's data model:
tuples come back as lists and non-string keys as strings.
"""

from __future__ import annotations

import ast
import gzip
import json
import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field as dataclass_field, replace
from pathlib import Path
from os import PathLike
from typing import Any, TYPE_CHECKING, TextIO, cast

if TYPE_CHECKING:
    from .result import TopiaryResult

import numpy as np
import pandas as pd

from .prediction_columns import MODEL_IDENTITY_COLUMNS
from .serialization import normalize_python_types


_JSON_EXTRA_PREFIX = "json:"
_SCALAR_METADATA_KEYS = frozenset((
    "topiary_version", "form", "filter_by", "sort_by", "topiary_flank_encoding",
))
_STRUCTURED_METADATA_KEYS = frozenset(("topiary_text_encoding", "topiary_json_encoding"))
_TEXT_ENCODING = "escaped-v1"
_JSON_ENCODING = "json-v1"
_MIXED_JSON_ENCODING = "json-v2"
_PARQUET_METADATA_KEY = b"topiary_metadata"
_PARQUET_METADATA_ZSTD_KEY = b"topiary_metadata_zstd"
_PARQUET_ZSTD_THRESHOLD_BYTES = 65536
_FLANK_COLUMNS = ("n_flank", "c_flank")
_MISSING_TEXT = "<NA>"
_PANDAS_DEFAULT_NA_VALUES: frozenset[str] = frozenset((
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
    "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None",
    "n/a", "nan", "null",
))
_JSON_PRIMITIVE_TYPES = (str, int, bool, float, type(None))
_FLAT_DICT_EXACT_TYPES = (str, int, bool, type(None))


def _float_precision_kwargs():
    """Keep exact float reads without Pandas 3.1's deprecated argument."""
    return ({"float_precision": "round_trip"}
            if tuple(map(int, pd.__version__.split(".")[:2])) < (3, 1) else {})


@dataclass
class Metadata:
    """Comment-block metadata for a topiary file.

    ``extra`` holds custom comment keys. Writers reject top-level keys used
    by built-in metadata (``topiary_version``, ``form``, ``source``,
    ``filter_by``, ``sort_by``, ``topiary_flank_encoding``,
    ``topiary_text_encoding``, ``topiary_json_encoding``, and the ``model:``
    prefix). Nest such names under a custom key when they describe a dataset
    rather than this result.
    Keys in ``extra`` and ``models`` must be nonempty strings without
    surrounding whitespace, line breaks or ``=``. Validation occurs before the
    output file is opened.
    Built-in and extra metadata strings that could be interpreted as comment
    syntax or lose whitespace (including multiline expressions in ``filter_by``
    or ``sort_by``) use the ``json:`` encoding with a JSON string value.

    ``topiary_flank_encoding`` records the file's representation of empty versus
    missing flank sequences. Writers derive it from the columns being written;
    readers decode it into the cells rather than carrying it as result metadata.
    ``topiary_text_encoding`` does the same for other literal text columns,
    recording a mapping with ``version`` and ``columns``, and
    ``topiary_json_encoding`` for columns of dicts and lists.
    """

    topiary_version: str | None = None
    form: str | None = None
    models: dict[str, str] = dataclass_field(default_factory=OrderedDict)
    sources: list[str] = dataclass_field(default_factory=list)
    filter_by: str | None = None
    sort_by: str | None = None
    extra: dict[str, Any] = dataclass_field(default_factory=OrderedDict)
    topiary_flank_encoding: str | None = None
    topiary_text_encoding: dict[str, Any] | None = None
    topiary_json_encoding: dict[str, Any] | None = None


# -- Comment block parsing / formatting ------------------------------------


def _parse_comment_block(lines):
    """Parse ``#key=value`` lines into a Metadata object.

    Returns (Metadata, n_comment_lines).
    """
    meta = Metadata()
    n = 0
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("#"):
            break
        n += 1
        content = stripped[1:]
        if "=" not in content:
            continue
        key, _, value = content.partition("=")
        key = key.strip()
        value = value.strip()

        if key in _SCALAR_METADATA_KEYS:
            setattr(meta, key, _parse_comment_text(value))
        elif key in _STRUCTURED_METADATA_KEYS:
            setattr(meta, key, _parse_extra_value(key, value))
        elif key == "source":
            meta.sources.append(_parse_comment_text(value))
        elif key.startswith("model:"):
            model_name = key[len("model:"):]
            meta.models[model_name] = _parse_comment_text(value)
        else:
            meta.extra[key] = _parse_extra_value(key, value)

    # Also parse bare #model:name lines (no =, version-less).
    # These were skipped by the "=" check above, so re-scan.
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped.startswith("#"):
            break
        content = stripped[1:]
        if "=" not in content and content.startswith("model:"):
            model_name = content[len("model:"):]
            if model_name and model_name not in meta.models:
                meta.models[model_name] = ""

    return meta, n


def _validate_comment_key(key: Any, *, label: str) -> None:
    """Validate a comment-block key before writing any output."""
    if (not isinstance(key, str) or not key or key != key.strip()
            or any(c in key for c in "=\r\n") or len(key.splitlines()) > 1):
        raise ValueError(
            f"{label} {key!r} must be a nonempty string without "
            "surrounding whitespace, line breaks or '='")


def _format_comment_text(value: Any) -> str:
    """Format a metadata string for one comment line."""
    text = str(value)
    if ("\n" in text or "\r" in text or len(text.splitlines()) > 1
            or text != text.strip() or text.startswith(_JSON_EXTRA_PREFIX)):
        return _JSON_EXTRA_PREFIX + json.dumps(text)
    return text


def _parse_comment_text(value: str) -> str:
    """Decode a built-in metadata string, keeping legacy plain values intact."""
    if value.startswith(_JSON_EXTRA_PREFIX):
        try:
            decoded = json.loads(value[len(_JSON_EXTRA_PREFIX):])
        except json.JSONDecodeError:
            return value
        if isinstance(decoded, str):
            return decoded
    return value


def _format_comment_block(meta):
    """Format a Metadata object as ``#key=value`` lines."""
    lines = []
    if meta.topiary_version:
        lines.append(f"#topiary_version={_format_comment_text(meta.topiary_version)}")
    if meta.form:
        lines.append(f"#form={_format_comment_text(meta.form)}")
    for source in meta.sources:
        lines.append(f"#source={_format_comment_text(source)}")
    for model_name, version in meta.models.items():
        _validate_comment_key(model_name, label="Metadata.models key")
        if version:
            lines.append(f"#model:{model_name}={_format_comment_text(version)}")
        else:
            lines.append(f"#model:{model_name}")
    if meta.filter_by:
        lines.append(f"#filter_by={_format_comment_text(meta.filter_by)}")
    if meta.sort_by:
        lines.append(f"#sort_by={_format_comment_text(meta.sort_by)}")
    if meta.topiary_flank_encoding:
        lines.append(f"#topiary_flank_encoding={_format_comment_text(meta.topiary_flank_encoding)}")
    if meta.topiary_text_encoding:
        lines.append(f"#topiary_text_encoding={_format_extra_value(meta.topiary_text_encoding)}")
    if meta.topiary_json_encoding:
        lines.append(f"#topiary_json_encoding={_format_extra_value(meta.topiary_json_encoding)}")
    for key, value in meta.extra.items():
        _validate_comment_key(key, label="Metadata.extra key")
        if key in _SCALAR_METADATA_KEYS | _STRUCTURED_METADATA_KEYS or key == "source" or key.startswith("model:"):
            raise ValueError(
                f"Metadata.extra key {key!r} is reserved for built-in metadata; "
                "set the corresponding metadata field or nest it under a custom extra key")
        lines.append(f"#{key}={_format_extra_value(value, key=key)}")
    return "\n".join(lines)


def _parse_extra_value(key, value):
    """Parse a comment-block extra value."""
    if value.startswith(_JSON_EXTRA_PREFIX):
        json_value = value[len(_JSON_EXTRA_PREFIX):]
        try:
            return json.loads(json_value, object_pairs_hook=OrderedDict)
        except json.JSONDecodeError:
            return value

    if key == "kind_support":
        # Compatibility for files written before structured extras used an
        # explicit JSON marker.
        for parser in (
            lambda v: json.loads(v, object_pairs_hook=OrderedDict),
            ast.literal_eval,
        ):
            try:
                parsed = parser(value)
            except (SyntaxError, ValueError, TypeError, json.JSONDecodeError):
                continue
            if isinstance(parsed, dict):
                return parsed

    return value


def _format_extra_value(value, *, key=None):
    """Format a Metadata.extra value for the comment block."""
    value = normalize_python_types(value)
    if isinstance(value, (dict, list)):
        try:
            return _JSON_EXTRA_PREFIX + json.dumps(value, separators=(",", ":"))
        except TypeError:
            pass
    text = str(value)
    # Quote ambiguous text, including fallback representations of non-JSON
    # objects. kind_support also has an unmarked legacy dictionary decoder;
    # an explicit JSON string keeps that text out of the legacy branch.
    if key == "kind_support":
        return _JSON_EXTRA_PREFIX + json.dumps(text)
    return _format_comment_text(text)


def _models_from_long_rows(df):
    """Extract observed model versions from long-form rows without copying *df*."""
    if "prediction_method_name" not in df.columns or df.empty:
        return None

    has_ver = "predictor_version" in df.columns
    cols = ["prediction_method_name", "predictor_version"] if has_ver else ["prediction_method_name"]
    dedup = df[cols].drop_duplicates()
    methods_arr = dedup["prediction_method_name"].to_numpy(copy=False)
    versions_arr = dedup["predictor_version"].to_numpy(copy=False) if has_ver else None

    models: OrderedDict[str, str] = OrderedDict()
    for idx, method in enumerate(methods_arr):
        if pd.isna(method):
            continue
        method_str = str(method).strip()
        if not method_str:
            continue
        if method_str not in models:
            models[method_str] = ""
        if has_ver and not models[method_str]:
            assert versions_arr is not None
            version_str = model_version_str(versions_arr[idx])
            if version_str:
                models[method_str] = version_str
    return models or None


def _version_from_rows(rows):
    if "predictor_version" not in rows.columns:
        return ""
    for version in rows["predictor_version"]:
        version_str = model_version_str(version)
        if version_str:
            return version_str
    return ""


def model_version_str(value: Any) -> str:
    """Normalize a predictor version value to stripped text, or ``""`` when absent.

    Delegates the "was a version named at all" test to
    :func:`~topiary.is_named_version` rather than calling ``str(value).strip()``
    directly — plain stringification turns missing values into literal
    ``"nan"`` or ``"None"`` strings, which would leak phantom versions into
    model keys and metadata headers.

    Parameters
    ----------
    value : object
        A predictor version scalar (for example ``"4.1b"``, ``None``,
        ``np.nan``, ``""``, or ``"unknown"``).

    Returns
    -------
    str
        Stripped version text when :func:`~topiary.is_named_version` accepts
        *value*, otherwise ``""``.
    """
    from .ranking import is_named_version
    return str(value).strip() if is_named_version(value) else ""


def _observed_model_names(df):
    """Return model names visible in prediction columns, or None if unknown."""
    if "prediction_method_name" in df.columns:
        return {
            str(method).strip()
            for method in df["prediction_method_name"].dropna().unique()
            if str(method).strip()
        }

    from .wide import _parse_wide_column

    model_keys = df.attrs.get("topiary_model_keys") if hasattr(df, "attrs") else None
    models = set()
    for column in df.columns:
        parsed = _parse_wide_column(str(column))
        if parsed is not None and parsed[0]:
            raw_key = str(parsed[0])
            if isinstance(model_keys, Mapping) and raw_key in model_keys:
                spec = model_keys[raw_key]
                if isinstance(spec, (list, tuple)) and spec and spec[0]:
                    models.add(str(spec[0]).strip())
                    continue
            models.add(raw_key)
    return models if models else None


def _models_from_attrs(df):
    """Extract non-stale model attrs by intersecting with observed models."""
    if not hasattr(df, "attrs"):
        return OrderedDict()

    attr_models = df.attrs.get("topiary_models")
    if not attr_models:
        return OrderedDict()

    observed = _observed_model_names(df)
    if observed is None:
        return OrderedDict()

    return OrderedDict(
        (str(model), str(version))
        for model, version in attr_models.items()
        if str(model) in observed
    )


def _models_from_dataframe(df, *, row_models=None):
    """Extract model metadata from the DataFrame contents before attrs."""
    if row_models is None:
        row_models = _models_from_long_rows(df)
    if row_models is not None:
        return _fill_missing_model_versions(row_models, _models_from_attrs(df))
    return _models_from_attrs(df)


def _fill_missing_model_versions(models, *fallbacks):
    models = OrderedDict(models)
    fallback_models = [
        OrderedDict(
            (str(model).strip(), model_version_str(version))
            for model, version in fallback.items()
            if str(model).strip()
        )
        for fallback in fallbacks
        if fallback
    ]
    for model, version in models.items():
        if version:
            continue
        for fallback in fallback_models:
            if fallback.get(model):
                models[model] = fallback[model]
                break
    return models


# -- Read ------------------------------------------------------------------


def _decode_text(value, *, label="text"):
    """Decode one cell in the explicitly marked nullable text wire format."""
    if value == _MISSING_TEXT:
        return None
    if value == "\\" + _MISSING_TEXT or value.startswith("\\\\"):
        return value[1:]
    if value.startswith("\\"):
        raise ValueError(f"Invalid escaped {label} cell: {value!r}")
    return value


def _decode_json(value, *, allow_scalar=False):
    """Decode a declared JSON cell, preserving the wire version's types."""
    if value == _MISSING_TEXT:
        return None
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError:
        raise ValueError(f"Invalid JSON cell: {value!r}") from None
    if not allow_scalar and not isinstance(decoded, (dict, list)):
        raise ValueError(f"Invalid JSON cell: {value!r}")
    return decoded


def _declared_columns(encoding, *, version, label):
    """Validate a file-only column declaration before applying its cell decoder."""
    if encoding is None:
        return []
    if (not isinstance(encoding, dict) or set(encoding) != {"version", "columns"}
            or encoding["version"] not in (version if isinstance(version, tuple) else (version,))):
        raise ValueError(f"Unsupported {label} encoding: {encoding!r}")
    columns = encoding["columns"]
    if (not isinstance(columns, list) or any(not isinstance(c, str) for c in columns)
            or len(set(columns)) != len(columns)):
        raise ValueError(f"{label[0].upper()}{label[1:]} encoding columns must be distinct strings")
    return columns


_GZIP_MAGIC = b"\x1f\x8b"


def _is_gzip_file(path: Path) -> bool:
    """Return True if *path* begins with the 2-byte gzip magic header."""
    with open(path, "rb") as f:
        return f.read(2) == _GZIP_MAGIC


def _decode_text_column(series: pd.Series, *, label: str = "text") -> pd.Series:
    """Vectorized decoder for explicitly marked nullable text/flank columns."""
    if series.empty:
        return pd.Series([], index=series.index, dtype="str")
    bs_mask = series.str.startswith("\\", na=False)
    if bool(bs_mask.any()):
        for candidate in series[bs_mask].unique():
            if candidate != "\\" + _MISSING_TEXT and not candidate.startswith("\\\\"):
                raise ValueError(f"Invalid escaped {label} cell: {candidate!r}")
        decoded = series.mask(series.eq(_MISSING_TEXT))
        return decoded.where(~bs_mask, series.str.slice(1))
    return series.mask(series.eq(_MISSING_TEXT))


def _decode_json_column(series: pd.Series, *, allow_scalar: bool = False) -> pd.Series:
    """Memoized, mutation-safe decoder for declared JSON columns."""
    if series.empty:
        return pd.Series([], index=series.index, dtype=object)
    arr = series.to_numpy(copy=False)
    # Cache maps raw JSON text -> (kind, decoded) where:
    #   0: immutable scalar -> return decoded directly
    #   1: flat dict of immutable scalars -> return decoded.copy()
    #   2: flat list of immutable scalars -> return decoded.copy()
    #   3: nested dict/list -> re-parse via C json.loads for mutation isolation
    cache: dict[str, tuple[int, Any]] = {}
    out: list[Any] = []
    append = out.append
    loads = json.loads
    prim_types = _JSON_PRIMITIVE_TYPES
    missing = _MISSING_TEXT

    for raw in arr:
        if raw == missing:
            append(None)
            continue
        entry = cache.get(raw)
        if entry is not None:
            kind, val = entry
            if kind == 0:
                append(val)
            elif kind == 1 or kind == 2:
                append(val.copy())
            else:
                append(loads(raw))
            continue
        decoded = _decode_json(raw, allow_scalar=allow_scalar)
        t = type(decoded)
        if t is dict:
            if all(type(v) in prim_types for v in decoded.values()):
                cache[raw] = (1, decoded)
                append(decoded.copy())
            else:
                cache[raw] = (3, None)
                append(decoded)
        elif t is list:
            if all(type(v) in prim_types for v in decoded):
                cache[raw] = (2, decoded)
                append(decoded.copy())
            else:
                cache[raw] = (3, None)
                append(decoded)
        else:
            cache[raw] = (0, decoded)
            append(decoded)
    return pd.Series(out, index=series.index, dtype=object)


def _read_delimited(path: str | PathLike[str], sep: str, tag: str | None = None) -> TopiaryResult:
    from .result import TopiaryResult
    from .wide import _parse_wide_column

    path = Path(path)
    is_gzip = _is_gzip_file(path)
    comment_lines: list[str] = []
    has_data = False
    with (gzip.open(path, "rt") if is_gzip else open(path, "r")) as raw_f:
        f = cast(TextIO, raw_f)
        for line in f:
            if line.strip().startswith("#"):
                comment_lines.append(line)
            else:
                if line.strip():
                    has_data = True
                    break
                for rest in f:
                    if rest.strip():
                        has_data = True
                        break
                break

    meta, n_comment = _parse_comment_block(comment_lines)
    if meta.topiary_flank_encoding not in (None, _TEXT_ENCODING):
        raise ValueError(f"Unsupported flank encoding: {meta.topiary_flank_encoding!r}")
    text_columns = _declared_columns(
        meta.topiary_text_encoding, version=_TEXT_ENCODING, label="text")
    json_columns = _declared_columns(
        meta.topiary_json_encoding, version=(_JSON_ENCODING, _MIXED_JSON_ENCODING), label="JSON")
    mixed_json = bool(meta.topiary_json_encoding and
                      meta.topiary_json_encoding['version'] == _MIXED_JSON_ENCODING)
    if set(text_columns) & set(json_columns):
        raise ValueError("Text and JSON encodings both name the same column")

    if not has_data:
        df = pd.DataFrame()
    else:
        compression = "gzip" if is_gzip else None
        # Versions are opaque labels: inference would turn "01" into 1 or
        # "1.10" into 1.1 before the wide decoder can match model identities.
        # Keep measurement and annotation columns under normal numeric inference.
        columns = pd.read_csv(
            path, sep=sep, skiprows=n_comment, nrows=0, compression=compression,
        ).columns
        if set(text_columns) - set(columns):
            raise ValueError("Text encoding names columns absent from the file")
        if set(json_columns) - set(columns):
            raise ValueError("JSON encoding names columns absent from the file")

        flank_cols = (
            [column for column in _FLANK_COLUMNS if column in columns]
            if meta.topiary_flank_encoding
            else []
        )
        encoded_text_cols = [*text_columns, *flank_cols]
        encoded_set = set(encoded_text_cols) | set(json_columns)

        dtype_map: dict[Any, Any] = {}
        for column in columns:
            if column in encoded_set:
                continue
            parsed = _parse_wide_column(column)
            if (column in ("prediction_method_name", "predictor_version", *MODEL_IDENTITY_COLUMNS)
                    or column.endswith("_predictor_version")
                    or (parsed is not None and parsed[2] in ("wt_version", *MODEL_IDENTITY_COLUMNS))):
                dtype_map[column] = str
        for column in encoded_text_cols:
            dtype_map[column] = "str"
        for column in json_columns:
            dtype_map[column] = object

        # Keep C-engine parsing on encoded columns without Python converters:
        # disable default NA inference globally and attach standard pandas NA
        # tokens only to unencoded columns so missing sentinels, literal "NA",
        # empty strings, and malformed JSON stay exact raw strings until decoded.
        if encoded_set:
            na_values: Any = {
                column: _PANDAS_DEFAULT_NA_VALUES
                for column in columns
                if column not in encoded_set
            }
            keep_default_na = False
        else:
            na_values = None
            keep_default_na = True

        df = pd.read_csv(
            path,
            sep=sep,
            skiprows=n_comment,
            compression=compression,
            dtype=dtype_map,
            keep_default_na=keep_default_na,
            na_values=na_values,
            low_memory=False,
            **_float_precision_kwargs(),
        )
        for column in text_columns:
            df[column] = _decode_text_column(df[column], label="text")
        for column in flank_cols:
            df[column] = _decode_text_column(df[column], label="flank")
        for column in json_columns:
            df[column] = _decode_json_column(df[column], allow_scalar=mixed_json)

    # Record source (tag overrides filename).
    source_label = tag if tag is not None else path.name
    if source_label and source_label not in meta.sources:
        meta.sources.append(source_label)

    # Add a per-row source column if it's not already present.
    if "source" not in df.columns and len(df) > 0:
        df["source"] = source_label

    return TopiaryResult(df, meta)


def read_tsv(path: str | PathLike[str], tag: str | None = None) -> TopiaryResult:
    """Read a topiary TSV file with comment-block metadata.

    Decode explicitly marked flank columns so empty strings remain known
    termini and missing cells remain unknown. Legacy unmarked blank cells
    retain their missing-value interpretation.
    Marked text columns preserve literal identifiers and sequences without
    numeric or missing-value inference. Marked JSON columns decode back into
    dicts and lists, with missing cells as ``None``.

    Parameters
    ----------
    path : str or Path
    tag : str, optional
        Label for this file's rows.  Defaults to the filename.
        Used to populate the ``source`` column and Metadata.sources.

    Returns
    -------
    TopiaryResult
    """
    return _read_delimited(path, sep="\t", tag=tag)


def read_csv(path: str | PathLike[str], tag: str | None = None) -> TopiaryResult:
    """Read a topiary CSV file with comment-block metadata.

    Decode explicitly marked flank columns so empty strings remain known
    termini and missing cells remain unknown. Legacy unmarked blank cells
    retain their missing-value interpretation.
    Marked text columns preserve literal identifiers and sequences without
    numeric or missing-value inference. Marked JSON columns decode back into
    dicts and lists, with missing cells as ``None``.

    Parameters
    ----------
    path : str or Path
    tag : str, optional
        Label for this file's rows.  Defaults to the filename.

    Returns
    -------
    TopiaryResult
    """
    return _read_delimited(path, sep=",", tag=tag)


# -- Write -----------------------------------------------------------------


def _encode_text(value, *, label="Text"):
    """Keep text readable while distinguishing missing cells."""
    if isinstance(value, str):
        return "\\" + value if value == _MISSING_TEXT or value.startswith("\\") else value
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return _MISSING_TEXT
    raise TypeError(f"{label} cells must be strings or missing, got {value!r}")


def _classify_delimited_columns(
    df: pd.DataFrame,
    *,
    exclude=(),
) -> tuple[list[str], list[str], bool]:
    """Classify columns into text, JSON, and mixed-JSON in one dtype-aware pass."""
    excluded = set(exclude)
    text_columns: list[str] = []
    json_columns: list[str] = []
    mixed_json = False

    for column in df.columns:
        if not isinstance(column, str) or column in excluded:
            continue
        series = df[column]
        dtype = series.dtype

        if isinstance(dtype, pd.StringDtype):
            if bool(series.notna().any()):
                text_columns.append(column)
            continue

        if isinstance(dtype, pd.CategoricalDtype):
            codes = series.cat.codes.to_numpy(copy=False)
            valid_codes = codes[codes >= 0]
            if valid_codes.size == 0:
                continue
            used_vals = series.cat.categories[np.unique(valid_codes)].tolist()
            if all(isinstance(v, str) for v in used_vals):
                text_columns.append(column)
            elif any(isinstance(v, (dict, list)) for v in used_vals):
                json_columns.append(column)
                if not all(isinstance(v, (dict, list)) for v in used_vals):
                    mixed_json = True
            continue

        if pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
            if (
                isinstance(dtype, pd.api.extensions.ExtensionDtype)
                and bool(series.isna().any())
                and bool(series.notna().any())
            ):
                json_columns.append(column)
                mixed_json = True
            continue

        if not pd.api.types.is_object_dtype(dtype):
            continue

        # Single Python pass over object columns only, short-circuiting as soon
        # as mixed JSON status is established.
        arr = series.to_numpy(copy=False)
        has_stated = False
        has_str = False
        has_float = False
        all_str = True
        has_structured = False
        all_structured = True
        has_typed_scalar = False
        for value in arr:
            if value is None:
                continue
            t = type(value)
            if t is str:
                has_stated = True
                has_str = True
                all_structured = False
                if has_structured or has_typed_scalar or has_float:
                    break
                continue
            if t is dict or t is list:
                has_stated = True
                all_str = False
                has_structured = True
                if not all_structured:
                    break
                continue
            if t is float:
                if value != value:
                    continue
                has_stated = True
                has_float = True
                all_str = False
                all_structured = False
                if has_structured or has_typed_scalar or has_str:
                    break
                continue
            if t is int or t is bool:
                has_stated = True
                all_str = False
                all_structured = False
                has_typed_scalar = True
                break
            if isinstance(value, (dict, list)):
                has_stated = True
                all_str = False
                has_structured = True
                if not all_structured:
                    break
                continue
            if pd.api.types.is_scalar(value) and pd.isna(value):
                continue
            has_stated = True
            if isinstance(value, str):
                has_str = True
                all_structured = False
                if has_structured or has_typed_scalar or has_float:
                    break
            else:
                all_str = False
                all_structured = False
                norm_val = normalize_python_types(value)
                if isinstance(norm_val, (int, bool)):
                    has_typed_scalar = True
                    break
                if isinstance(norm_val, float):
                    has_float = True
                    if has_str:
                        break
                if has_structured:
                    break

        if not has_stated:
            continue
        if all_str:
            text_columns.append(column)
        elif has_structured or has_typed_scalar or (has_str and has_float):
            json_columns.append(column)
            if not all_structured:
                mixed_json = True

    return text_columns, json_columns, mixed_json


def _json_columns(df, exclude=()):
    """Columns containing structured cells, including mixed source types."""
    return _classify_delimited_columns(df, exclude=exclude)[1]


def _encode_text_column(series: pd.Series, *, label: str = "Text") -> pd.Series:
    """Vectorized encoder for nullable text/flank columns."""
    if series.empty:
        return pd.Series([], index=series.index, dtype="str")
    dtype = series.dtype
    if isinstance(dtype, pd.StringDtype):
        needs = series.eq(_MISSING_TEXT).fillna(False) | series.str.startswith("\\", na=False)
        if bool(needs.any()):
            return series.where(~needs, "\\" + series).fillna(_MISSING_TEXT)
        return series.fillna(_MISSING_TEXT)
    if isinstance(dtype, pd.CategoricalDtype):
        codes = series.cat.codes.to_numpy(copy=False)
        out = np.full(len(series), _MISSING_TEXT, dtype=object)
        valid = codes >= 0
        if bool(valid.any()):
            used_codes = np.unique(codes[valid])
            categories = series.cat.categories
            encoded_cats = np.empty(len(categories), dtype=object)
            for code in used_codes:
                idx = int(code)
                encoded_cats[idx] = _encode_text(categories[idx], label=label)
            out[valid] = encoded_cats[codes[valid]]
        return pd.Series(out, index=series.index, dtype="str")
    if pd.api.types.is_float_dtype(dtype):
        if bool(series.isna().all()):
            return pd.Series(_MISSING_TEXT, index=series.index, dtype="str")
        first_valid = series.dropna().iloc[0]
        _encode_text(first_valid, label=label)
    arr = series.to_numpy(copy=False)
    missing = _MISSING_TEXT
    out_list: list[str] = []
    append = out_list.append
    for value in arr:
        if value is None:
            append(missing)
        elif type(value) is str:
            append("\\" + value if value == missing or value.startswith("\\") else value)
        else:
            append(_encode_text(value, label=label))
    return pd.Series(out_list, index=series.index, dtype="str")


def _flat_dict_cache_key(value: dict[Any, Any]) -> tuple[Any, ...] | None:
    """Return a type-preserving hashable key for small flat string-keyed dicts."""
    if len(value) > 32:
        return None
    exact_types = _FLAT_DICT_EXACT_TYPES
    parts: list[Any] = []
    for k, v in value.items():
        if type(k) is not str:
            return None
        tv = type(v)
        if tv in exact_types:
            parts.append((k, tv, v))
        elif tv is float and math.isfinite(v):
            parts.append((k, float, v, math.copysign(1.0, v)))
        else:
            return None
    return tuple(parts)


def _flat_list_cache_key(value: list[Any], *, _depth: int = 0) -> tuple[Any, ...] | None:
    """Return a type-preserving hashable key for small flat or 1-level nested lists."""
    if len(value) > 32:
        return None
    exact_types = _FLAT_DICT_EXACT_TYPES
    parts: list[Any] = []
    for item in value:
        ti = type(item)
        if ti in exact_types:
            parts.append((ti, item))
        elif ti is float and math.isfinite(item):
            parts.append((float, item, math.copysign(1.0, item)))
        elif ti is list and _depth == 0:
            nested = _flat_list_cache_key(item, _depth=1)
            if nested is None:
                return None
            parts.append((list, nested))
        else:
            return None
    return tuple(parts)


def _encode_json_column(series: pd.Series, *, column: str, allow_scalar: bool) -> pd.Series:
    """Memoized encoder for declared JSON columns."""
    if series.empty:
        return pd.Series([], index=series.index, dtype=object)
    dtype = series.dtype
    if allow_scalar and pd.api.types.is_bool_dtype(dtype):
        return series.map({True: "true", False: "false"}, na_action="ignore").fillna(_MISSING_TEXT)
    if allow_scalar and pd.api.types.is_integer_dtype(dtype):
        return series.astype("str").fillna(_MISSING_TEXT)

    arr = series.to_numpy(copy=False)
    by_id: dict[int, str] = {}
    by_flat_dict: dict[tuple[Any, ...], str] = {}
    by_flat_list: dict[tuple[Any, ...], str] = {}
    by_scalar: dict[tuple[Any, ...], str] = {}
    out: list[str] = []
    append = out.append
    missing = _MISSING_TEXT

    for value in arr:
        if value is None:
            append(missing)
            continue
        obj_id = id(value)
        cached = by_id.get(obj_id)
        if cached is not None:
            append(cached)
            continue
        t = type(value)
        if t is dict:
            flat_key = _flat_dict_cache_key(value)
            if flat_key is not None:
                cached = by_flat_dict.get(flat_key)
                if cached is None:
                    cached = _encode_json(value, column=column, allow_scalar=allow_scalar)
                    by_flat_dict[flat_key] = cached
                by_id[obj_id] = cached
                append(cached)
                continue
            encoded = _encode_json(value, column=column, allow_scalar=allow_scalar)
            by_id[obj_id] = encoded
            append(encoded)
            continue
        if t is list:
            list_key = _flat_list_cache_key(value)
            if list_key is not None:
                cached = by_flat_list.get(list_key)
                if cached is None:
                    cached = _encode_json(value, column=column, allow_scalar=allow_scalar)
                    by_flat_list[list_key] = cached
                by_id[obj_id] = cached
                append(cached)
                continue
            encoded = _encode_json(value, column=column, allow_scalar=allow_scalar)
            by_id[obj_id] = encoded
            append(encoded)
            continue
        if t is float:
            if value != value:
                append(missing)
                continue
            if not allow_scalar:
                append(missing)
                continue
            s_key: tuple[Any, ...] = (float, value, math.copysign(1.0, value))
            cached = by_scalar.get(s_key)
            if cached is None:
                cached = _encode_json(value, column=column, allow_scalar=allow_scalar)
                by_scalar[s_key] = cached
            by_id[obj_id] = cached
            append(cached)
            continue
        if t is int or t is bool or t is str:
            if not allow_scalar:
                append(missing)
                continue
            s_key = (t, value)
            cached = by_scalar.get(s_key)
            if cached is None:
                cached = _encode_json(value, column=column, allow_scalar=allow_scalar)
                by_scalar[s_key] = cached
            by_id[obj_id] = cached
            append(cached)
            continue
        encoded = _encode_json(value, column=column, allow_scalar=allow_scalar)
        append(encoded)

    return pd.Series(out, index=series.index, dtype=object)


def _encode_json(value, *, column, allow_scalar=False):
    """One JSON document per stated cell; the missing-text sentinel otherwise."""
    if not isinstance(value, (dict, list)):
        if not allow_scalar or (pd.api.types.is_scalar(value) and pd.isna(value)):
            return _MISSING_TEXT
    try:
        return json.dumps(normalize_python_types(value), separators=(",", ":"))
    except (TypeError, ValueError) as error:
        raise TypeError(f"Column {column!r} has a cell JSON cannot represent: {value!r}") from error


def _validate_metadata_keys(meta: Metadata) -> None:
    """Validate ``Metadata.models`` and ``Metadata.extra`` keys before writing."""
    for model_name in meta.models:
        _validate_comment_key(model_name, label="Metadata.models key")
    for key in meta.extra:
        _validate_comment_key(key, label="Metadata.extra key")
        if (
            key in _SCALAR_METADATA_KEYS | _STRUCTURED_METADATA_KEYS
            or key == "source"
            or key.startswith("model:")
        ):
            raise ValueError(
                f"Metadata.extra key {key!r} is reserved for built-in metadata; "
                "set the corresponding metadata field or nest it under a custom extra key"
            )


def _prepare_write_frame_and_metadata(
    df_or_result: pd.DataFrame | TopiaryResult,
    metadata: Metadata | None,
) -> tuple[pd.DataFrame, Metadata]:
    """Normalize a DataFrame or TopiaryResult and its Metadata before writing."""
    from . import __version__
    from .wide import detect_form

    metadata_from_result = False
    if isinstance(df_or_result, pd.DataFrame):
        frame = df_or_result
    else:
        if metadata is None:
            metadata = df_or_result.metadata
            metadata_from_result = True
        frame = df_or_result.df

    if metadata is None:
        metadata = Metadata()
    else:
        metadata = replace(
            metadata,
            models=OrderedDict(metadata.models),
            sources=list(metadata.sources),
            extra=OrderedDict(metadata.extra),
        )

    if not metadata.topiary_version:
        metadata.topiary_version = __version__

    if not metadata.form:
        metadata.form = detect_form(frame)

    row_models = _models_from_long_rows(frame)
    df_models = _models_from_dataframe(frame, row_models=row_models)
    if metadata_from_result and row_models is not None:
        metadata.models = _fill_missing_model_versions(
            df_models, metadata.models,
        )
    elif not metadata.models:
        metadata.models.update(df_models)

    # The encoder knows whether a model key includes a version; its spelling
    # alone cannot distinguish a real method suffix from an encoded version.
    # Carry that existing mapping through files as well as in-memory frames.
    model_keys = frame.attrs.get("topiary_model_keys")
    if metadata.form == "wide" and model_keys:
        metadata.extra = OrderedDict(metadata.extra)
        metadata.extra["topiary_model_keys"] = normalize_python_types(model_keys)

    _validate_metadata_keys(metadata)
    return frame, metadata


def _format_delimited_header_if_comment_like(
    df: pd.DataFrame, *, sep: str, index: bool
) -> str | None:
    """Return a quoted header block if pandas' default header could be read as a '#' comment (#965).

    ``_read_delimited`` skips leading lines whose stripped text starts with ``#``.
    When the serialized header line starts with optional whitespace followed by
    ``#`` (for example a first column named ``#id`` or ``  #id``, or a TSV with
    ``index=True`` whose first data column starts with ``#``), quoting the first
    header field prevents readers from treating the header as a comment line and
    dropping the first data row.
    """
    if len(df.columns) == 0 and not index:
        return None
    header_text = df.iloc[:0].to_csv(sep=sep, index=index)
    first_nl = header_text.find("\n")
    if first_nl == -1:
        first_line, rest = header_text, ""
    else:
        first_line, rest = header_text[:first_nl], header_text[first_nl:]
    if not first_line.lstrip().startswith("#"):
        return None
    cr = "\r" if first_line.endswith("\r") else ""
    body = first_line[:-1] if cr else first_line
    # Pandas QUOTE_MINIMAL already quotes any field containing sep, '"', '\n',
    # or '\r'. Reaching here means field 0 was emitted unquoted and therefore
    # cannot contain sep, so body.find(sep) marks its exact end.
    sep_pos = body.find(sep)
    if sep_pos == -1:
        quoted_first = '"' + body.replace('"', '""') + '"'
        remainder = ""
    else:
        quoted_first = '"' + body[:sep_pos].replace('"', '""') + '"'
        remainder = body[sep_pos:]
    return f"{quoted_first}{remainder}{cr}{rest}"


def _write_delimited(df, path, sep, metadata, index):
    df, metadata = _prepare_write_frame_and_metadata(df, metadata)
    path = Path(path)

    flank_columns = [column for column in _FLANK_COLUMNS if column in df.columns]
    text_columns, json_columns, mixed_json = _classify_delimited_columns(
        df, exclude=flank_columns,
    )
    if flank_columns or text_columns or json_columns:
        df = df.copy(deep=False)
        for column in flank_columns:
            # Encode every cell, including missing categorical values, rather
            # than relying on an extension array's category-level mapping.
            df[column] = _encode_text_column(df[column], label="Flank")
        for column in text_columns:
            df[column] = _encode_text_column(df[column], label="Text")
        for column in json_columns:
            # Nullable integer map() can coerce to floats before invoking the
            # mapper. Encode each column with exact scalar/structured types.
            df[column] = _encode_json_column(df[column], column=column, allow_scalar=mixed_json)
    # The flag describes this particular file, not the source result. Derive
    # it anew on every write, including after columns/rows have been removed.
    file_metadata = replace(
        metadata, topiary_flank_encoding=_TEXT_ENCODING if flank_columns else None,
        topiary_text_encoding=dict(version=_TEXT_ENCODING, columns=text_columns) if text_columns else None,
        topiary_json_encoding=dict(version=_MIXED_JSON_ENCODING if mixed_json else _JSON_ENCODING,
                                  columns=json_columns) if json_columns else None)
    comment_block = _format_comment_block(file_metadata)
    safe_header = _format_delimited_header_if_comment_like(df, sep=sep, index=index)

    def _emit(stream: TextIO) -> None:
        if comment_block:
            stream.write(comment_block + "\n")
        if safe_header is not None:
            stream.write(safe_header)
            df.to_csv(stream, sep=sep, index=index, header=False)
        else:
            df.to_csv(stream, sep=sep, index=index)

    if path.suffix == ".gz":
        with gzip.open(path, "wt", compresslevel=1) as raw_f:
            _emit(cast(TextIO, raw_f))
    else:
        with open(path, "w") as f:
            _emit(f)


def _encode_parquet_json_column(series: pd.Series, *, column: str, allow_scalar: bool) -> pd.Series:
    """Encode a structured/mixed object column as nullable UTF-8 JSON strings for Parquet."""
    encoded = _encode_json_column(series, column=column, allow_scalar=allow_scalar)
    return encoded.mask(encoded.eq(_MISSING_TEXT), None)


def _decode_parquet_json_column(series: pd.Series, *, allow_scalar: bool = False) -> pd.Series:
    """Decode a Parquet nullable JSON string column back to Python objects."""
    if series.empty:
        return pd.Series([], index=series.index, dtype=object)
    filled = series.astype(object).where(series.notna(), _MISSING_TEXT)
    return _decode_json_column(filled, allow_scalar=allow_scalar)


def _validate_flank_column_for_parquet(series: pd.Series, *, column: str) -> pd.Series:
    """Validate flank cells match TSV/CSV rules and normalize to nullable strings."""
    dtype = series.dtype
    if isinstance(dtype, pd.StringDtype):
        return series
    if pd.api.types.is_float_dtype(dtype) and bool(series.isna().all()):
        return pd.Series([None] * len(series), index=series.index, dtype="str")
    out: list[str | None] = []
    for value in series.to_numpy(copy=False):
        if value is None or (pd.api.types.is_scalar(value) and pd.isna(value)):
            out.append(None)
        elif isinstance(value, str):
            out.append(value)
        else:
            raise TypeError(f"Flank cells in {column!r} must be strings or missing, got {value!r}")
    return pd.Series(out, index=series.index, dtype="str")


def _serialize_parquet_metadata(meta: Metadata) -> tuple[bytes, bytes]:
    """Encode normalized Metadata into Arrow schema metadata ``(key, bytes)``."""
    import pyarrow as pa

    payload: dict[str, Any] = {
        "topiary_version": meta.topiary_version,
        "form": meta.form,
        "models": OrderedDict(meta.models),
        "sources": list(meta.sources),
        "filter_by": meta.filter_by,
        "sort_by": meta.sort_by,
        "extra": normalize_python_types(OrderedDict(meta.extra)),
    }
    if meta.topiary_json_encoding is not None:
        payload["topiary_json_encoding"] = meta.topiary_json_encoding
    raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(raw) > _PARQUET_ZSTD_THRESHOLD_BYTES:
        sink = pa.BufferOutputStream()
        with pa.CompressedOutputStream(sink, "zstd") as stream:
            stream.write(raw)
        return _PARQUET_METADATA_ZSTD_KEY, sink.getvalue().to_pybytes()
    return _PARQUET_METADATA_KEY, raw


def _deserialize_parquet_metadata(schema_metadata: Mapping[bytes, bytes] | None) -> Metadata:
    """Decode Topiary ``Metadata`` from Arrow schema metadata, if present."""
    import pyarrow as pa

    if not schema_metadata:
        return Metadata()
    if _PARQUET_METADATA_ZSTD_KEY in schema_metadata:
        comp = schema_metadata[_PARQUET_METADATA_ZSTD_KEY]
        with pa.CompressedInputStream(pa.BufferReader(comp), "zstd") as stream:
            raw = stream.readall()
    elif _PARQUET_METADATA_KEY in schema_metadata:
        raw = schema_metadata[_PARQUET_METADATA_KEY]
    else:
        return Metadata()
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=OrderedDict)
    if not isinstance(data, dict):
        raise ValueError("Invalid topiary Parquet metadata payload")
    return Metadata(
        topiary_version=data.get("topiary_version"),
        form=data.get("form"),
        models=OrderedDict(data.get("models") or ()),
        sources=list(data.get("sources") or ()),
        filter_by=data.get("filter_by"),
        sort_by=data.get("sort_by"),
        extra=OrderedDict(data.get("extra") or ()),
        topiary_json_encoding=data.get("topiary_json_encoding"),
    )


def to_parquet(
    df: pd.DataFrame | TopiaryResult,
    path: str | PathLike[str],
    metadata: Metadata | None = None,
    *,
    compression: str = "zstd",
) -> None:
    """Write a topiary DataFrame or TopiaryResult to Parquet with Arrow metadata.

    Preserves ``Metadata`` (version, form, models, sources, filter/sort expressions,
    and ``extra``), exact primitive and nullable dtypes, empty versus missing flank
    strings, and structured dict/list columns without TSV comment escaping.

    Parameters
    ----------
    df : pandas.DataFrame or TopiaryResult
        Prediction table or result to write.
    path : str or Path
        Destination Parquet path.
    metadata : Metadata, optional
        Explicit metadata override when writing a bare DataFrame.
    compression : str, default "zstd"
        Parquet compression codec passed to ``pyarrow.parquet.write_table``.

    Raises
    ------
    ValueError
        A ``Metadata.models`` or ``Metadata.extra`` key is reserved or invalid.
        The output file is not opened in this case.
    TypeError
        A flank cell is neither a string nor missing, or a structured cell holds
        a value JSON cannot represent. The output file is not opened.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    frame, resolved_meta = _prepare_write_frame_and_metadata(df, metadata)
    flank_columns = [column for column in _FLANK_COLUMNS if column in frame.columns]
    _text_columns, candidate_json_cols, mixed_json = _classify_delimited_columns(
        frame, exclude=flank_columns,
    )
    # Arrow preserves nullable integer/boolean extension dtypes natively; only
    # structured or heterogeneous object/categorical columns need JSON encoding.
    json_columns = [
        column
        for column in candidate_json_cols
        if isinstance(frame[column].dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(frame[column].dtype)
    ]

    if flank_columns or json_columns:
        frame = frame.copy(deep=False)
        for column in flank_columns:
            frame[column] = _validate_flank_column_for_parquet(
                frame[column], column=column,
            )
        for column in json_columns:
            frame[column] = _encode_parquet_json_column(
                frame[column], column=column, allow_scalar=mixed_json,
            )

    file_metadata = replace(
        resolved_meta,
        topiary_flank_encoding=None,
        topiary_text_encoding=None,
        topiary_json_encoding=(
            dict(version=_MIXED_JSON_ENCODING if mixed_json else _JSON_ENCODING, columns=json_columns)
            if json_columns
            else None
        ),
    )
    meta_key, meta_bytes = _serialize_parquet_metadata(file_metadata)

    if len(frame.columns) == 0:
        table = pa.table({})
    else:
        table = pa.Table.from_pandas(frame, preserve_index=False)
    merged_schema_meta = dict(table.schema.metadata or {})
    merged_schema_meta[meta_key] = meta_bytes
    table = table.replace_schema_metadata(merged_schema_meta)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, target, compression=compression)


def read_parquet(
    path: str | PathLike[str],
    tag: str | None = None,
    *,
    columns: Sequence[str] | None = None,
) -> TopiaryResult:
    """Read a topiary Parquet file with embedded Arrow metadata.

    Parameters
    ----------
    path : str or Path
        Parquet file to read.
    tag : str, optional
        Label for this file's rows. Defaults to the filename.
        Used to populate the ``source`` column and ``Metadata.sources``.
    columns : sequence of str, optional
        Optional subset of column names to read via Parquet projection.

    Returns
    -------
    TopiaryResult
    """
    import pyarrow.parquet as pq
    from .result import TopiaryResult

    target = Path(path)
    parquet_file = pq.ParquetFile(target)
    schema = parquet_file.schema_arrow
    meta = _deserialize_parquet_metadata(schema.metadata)
    json_columns = _declared_columns(
        meta.topiary_json_encoding,
        version=(_JSON_ENCODING, _MIXED_JSON_ENCODING),
        label="JSON",
    )
    mixed_json = bool(
        meta.topiary_json_encoding
        and meta.topiary_json_encoding["version"] == _MIXED_JSON_ENCODING
    )
    file_columns = set(schema.names)
    if set(json_columns) - file_columns:
        raise ValueError("JSON encoding names columns absent from the file")

    requested_cols: list[str] | None = None
    want_synthesized_source = columns is None
    if columns is not None:
        requested_cols = list(columns)
        missing_requested = [
            c for c in requested_cols if c not in file_columns and c != "source"
        ]
        if missing_requested:
            raise ValueError(
                f"Requested columns not found in Parquet file {target}: {missing_requested}"
            )
        want_synthesized_source = "source" in requested_cols and "source" not in file_columns
        read_cols = [c for c in requested_cols if c in file_columns]
    else:
        read_cols = None

    if len(schema.names) == 0:
        df = pd.DataFrame()
    elif read_cols is not None and len(read_cols) == 0:
        df = pd.DataFrame(index=pd.RangeIndex(parquet_file.metadata.num_rows))
    else:
        table = parquet_file.read(columns=read_cols)
        df = table.to_pandas()

    for column in json_columns:
        if column in df.columns:
            df[column] = _decode_parquet_json_column(df[column], allow_scalar=mixed_json)

    source_label = tag if tag is not None else target.name
    if source_label and source_label not in meta.sources:
        meta.sources.append(source_label)

    if want_synthesized_source and "source" not in df.columns and len(df) > 0:
        df["source"] = source_label

    if requested_cols is not None:
        ordered = [c for c in requested_cols if c in df.columns]
        df = df[ordered]

    return TopiaryResult(df, meta)


def to_tsv(df: pd.DataFrame | TopiaryResult, path: str | PathLike[str],
           metadata: Metadata | None = None, index: bool = False) -> None:
    """Write a topiary DataFrame to TSV with comment-block metadata.

    Canonical flank columns preserve empty strings versus missing context
    through :func:`read_tsv`. Columns of dicts and lists, such as
    ``measurement_context``, are written as JSON and read back as the same
    values. Other columns retain normal pandas formatting.

    Raises
    ------
    ValueError
        A top-level ``Metadata.extra`` key is reserved or cannot be represented
        in the comment syntax. The output file is not opened in this case.
        See :class:`Metadata` for key restrictions.
    TypeError
        A flank cell is neither a string nor missing, or a dict/list cell
        holds a value JSON cannot represent. The output is not opened.
    """
    _write_delimited(df, path, sep="\t", metadata=metadata, index=index)


def to_csv(df: pd.DataFrame | TopiaryResult, path: str | PathLike[str],
           metadata: Metadata | None = None, index: bool = False) -> None:
    """Write a topiary DataFrame to CSV with comment-block metadata.

    Canonical flank columns preserve empty strings versus missing context
    through :func:`read_csv`. Columns of dicts and lists, such as
    ``measurement_context``, are written as JSON and read back as the same
    values. Other columns retain normal pandas formatting.

    Raises
    ------
    ValueError
        A top-level ``Metadata.extra`` key is reserved or cannot be represented
        in the comment syntax. The output file is not opened in this case.
        See :class:`Metadata` for key restrictions.
    TypeError
        A flank cell is neither a string nor missing, or a dict/list cell
        holds a value JSON cannot represent. The output is not opened.
    """
    _write_delimited(df, path, sep=",", metadata=metadata, index=index)
