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
import copy
import gzip
import json
from collections import OrderedDict
from dataclasses import dataclass, field as dataclass_field, replace
from io import StringIO, TextIOBase
from pathlib import Path
from os import PathLike
from typing import Any, TYPE_CHECKING, TextIO, cast

if TYPE_CHECKING:
    from .result import TopiaryResult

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
_FLANK_COLUMNS = ("n_flank", "c_flank")
_MISSING_TEXT = "<NA>"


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
    """Extract observed model versions from long-form rows, if possible."""
    if "prediction_method_name" not in df.columns:
        return None

    models = OrderedDict()
    for method, rows in (
        df.dropna(subset=["prediction_method_name"])
        .groupby("prediction_method_name", sort=False)
    ):
        method_str = str(method).strip()
        if not method_str:
            continue
        models[method_str] = _version_from_rows(rows)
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

    models = set()
    for column in df.columns:
        parsed = _parse_wide_column(str(column))
        if parsed is not None and parsed[0]:
            models.add(str(parsed[0]))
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


def _models_from_dataframe(df):
    """Extract model metadata from the DataFrame contents before attrs."""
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


class _ChainedTextReader(TextIOBase):
    """Stream one already-read leading line followed by the remainder of a text handle."""

    def __init__(self, first_line: str, remainder: TextIO):
        self._prefix = first_line
        self._remainder = remainder

    def readable(self) -> bool:
        return True

    def read(self, size: int | None = -1) -> str:
        if self._prefix:
            if size is None or size < 0:
                prefix, self._prefix = self._prefix, ""
                return prefix + self._remainder.read()
            if size <= len(self._prefix):
                out, self._prefix = self._prefix[:size], self._prefix[size:]
                return out
            prefix, self._prefix = self._prefix, ""
            return prefix + self._remainder.read(size - len(prefix))
        return self._remainder.read(-1 if size is None else size)

    def readline(self, size: int | None = -1) -> str:
        if self._prefix:
            if size is None or size < 0 or size >= len(self._prefix):
                prefix, self._prefix = self._prefix, ""
                return prefix
            out, self._prefix = self._prefix[:size], self._prefix[size:]
            return out
        return self._remainder.readline(-1 if size is None else size)

    def __iter__(self):
        if self._prefix:
            prefix, self._prefix = self._prefix, ""
            yield prefix
        yield from self._remainder


def _decode_text_column(series: pd.Series, *, label: str = "text") -> pd.Series:
    cache: dict[Any, Any] = {}
    out: list[Any] = []
    for boxed in series:
        raw = boxed[0]
        if raw in cache:
            out.append(cache[raw])
        else:
            decoded = _decode_text(raw, label=label)
            cache[raw] = decoded
            out.append(decoded)
    return pd.Series(out, index=series.index, dtype="str")


def _is_flat_json_dict(value: Any) -> bool:
    return isinstance(value, dict) and all(
        v is None or isinstance(v, (bool, int, float, str)) for v in value.values()
    )


def _decode_json_column(series: pd.Series, *, allow_scalar: bool = False) -> pd.Series:
    cache: dict[Any, tuple[Any, int]] = {}
    out: list[Any] = []
    for boxed in series:
        raw = boxed[0]
        hit = cache.get(raw)
        if hit is not None:
            val, mode = hit
            if mode == 0:
                out.append(val)
            elif mode == 1:
                out.append(dict(val))
            else:
                out.append(copy.deepcopy(val))
            continue
        decoded = _decode_json(raw, allow_scalar=allow_scalar)
        if decoded is None or isinstance(decoded, (bool, int, float, str)):
            cache[raw] = (decoded, 0)
            out.append(decoded)
        elif _is_flat_json_dict(decoded):
            cache[raw] = (decoded, 1)
            out.append(dict(decoded))
        else:
            cache[raw] = (decoded, 2)
            out.append(copy.deepcopy(decoded))
    return pd.Series(out, index=series.index, dtype=object)


def _read_delimited(path: str | PathLike[str], sep: str, tag: str | None = None) -> TopiaryResult:
    from .result import TopiaryResult
    from .wide import _parse_wide_column

    path = Path(path)
    is_gzip = _is_gzip_file(path)
    opener = gzip.open if is_gzip else open
    with opener(path, "rt" if is_gzip else "r") as handle:
        text_handle = cast(TextIO, handle)
        comment_lines: list[str] = []
        first_data_line: str | None = None
        for raw_line in text_handle:
            if raw_line.strip().startswith("#"):
                comment_lines.append(raw_line)
            else:
                first_data_line = raw_line
                break

        meta, _ = _parse_comment_block(comment_lines)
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

        # Skip any blank lines after the comment block to match empty-body check.
        while first_data_line is not None and not first_data_line.strip():
            next_line = text_handle.readline()
            first_data_line = next_line if next_line else None

        if first_data_line is None:
            df = pd.DataFrame()
        else:
            # Versions are opaque labels: inference would turn "01" into 1 or
            # "1.10" into 1.1 before the wide decoder can match model identities.
            # Keep measurement and annotation columns under normal numeric inference.
            columns = pd.read_csv(StringIO(first_data_line), sep=sep, nrows=0).columns
            if set(text_columns) - set(columns):
                raise ValueError("Text encoding names columns absent from the file")
            if set(json_columns) - set(columns):
                raise ValueError("JSON encoding names columns absent from the file")
            version_types = {}
            for column in columns:
                parsed = _parse_wide_column(column)
                if (column in ("prediction_method_name", "predictor_version", *MODEL_IDENTITY_COLUMNS)
                        or column.endswith("_predictor_version")
                        or (parsed is not None and parsed[2] in ("wt_version", *MODEL_IDENTITY_COLUMNS))):
                    version_types[column] = str
            # Pandas 3.1 applies NA inference even to converter results. Box each
            # explicitly encoded cell until after parsing so its missing sentinel,
            # literal "NA", empty string, and malformed JSON stay distinct.
            converters = {column: lambda value: (value,)
                          for column in (*text_columns, *json_columns)}
            if meta.topiary_flank_encoding:
                converters.update({column: lambda value: (value,)
                                   for column in _FLANK_COLUMNS if column in columns})
            version_types = {key: value for key, value in version_types.items() if key not in converters}
            stream = _ChainedTextReader(first_data_line, text_handle)
            df = pd.read_csv(cast(TextIO, stream), sep=sep, dtype=version_types,
                             converters=converters, low_memory=False, **_float_precision_kwargs())
            for column in text_columns:
                df[column] = _decode_text_column(df[column], label="text")
            if meta.topiary_flank_encoding:
                for column in _FLANK_COLUMNS:
                    if column in df:
                        df[column] = _decode_text_column(df[column], label="flank")
            # Decode after pandas inference. A converter returning int/None can
            # itself be inferred as floats, losing the declared scalar cell types.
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


def _json_columns(df, exclude=()):
    """Columns containing structured cells, including mixed source types."""
    exclude_set = set(exclude)
    columns = []
    for column in df.columns:
        if not isinstance(column, str) or column in exclude_set:
            continue
        series = df[column]
        dtype = series.dtype
        if pd.api.types.is_string_dtype(dtype) and not pd.api.types.is_object_dtype(dtype):
            continue
        if pd.api.types.is_float_dtype(dtype):
            continue
        if pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
            if series.isna().any() and series.notna().any():
                columns.append(column)
            continue
        stated = series.dropna()
        if stated.empty:
            continue
        structured = any(isinstance(value, (dict, list)) for value in stated)
        typed_scalar = False
        if not structured and pd.api.types.is_object_dtype(dtype):
            typed_scalar = any(
                isinstance(normalize_python_types(value), (int, bool))
                for value in stated
            )
        if structured or typed_scalar:
            columns.append(column)
    return columns


def _encode_text_column(series: pd.Series, *, label: str = "Text") -> pd.Series:
    dtype = series.dtype
    if pd.api.types.is_string_dtype(dtype) and not pd.api.types.is_object_dtype(dtype):
        needs_escape = (
            series.eq(_MISSING_TEXT).fillna(False).any()
            or series.str.startswith("\\").fillna(False).any()
        )
        if not needs_escape:
            return series.astype(object).fillna(_MISSING_TEXT)
    cache: dict[str, str] = {}
    out: list[str] = []
    for value in series.astype(object):
        if isinstance(value, str):
            hit = cache.get(value)
            if hit is None:
                hit = "\\" + value if value == _MISSING_TEXT or value.startswith("\\") else value
                cache[value] = hit
            out.append(hit)
        elif pd.api.types.is_scalar(value) and pd.isna(value):
            out.append(_MISSING_TEXT)
        else:
            raise TypeError(f"{label} cells must be strings or missing, got {value!r}")
    return pd.Series(out, index=series.index, dtype=object)


def _encode_json_column(series: pd.Series, *, column: str, allow_scalar: bool = False) -> pd.Series:
    by_id: dict[int, tuple[Any, str]] = {}
    by_scalar: dict[tuple[type, Any], str] = {}
    out: list[str] = []
    for value in series:
        if isinstance(value, (dict, list)):
            vid = id(value)
            hit = by_id.get(vid)
            if hit is not None and hit[0] is value:
                out.append(hit[1])
            else:
                encoded = _encode_json(value, column=column, allow_scalar=allow_scalar)
                by_id[vid] = (value, encoded)
                out.append(encoded)
        elif not allow_scalar or (pd.api.types.is_scalar(value) and pd.isna(value)):
            out.append(_MISSING_TEXT)
        else:
            skey: tuple[type, Any] | None = (type(value), value)
            try:
                encoded_scalar = by_scalar.get(skey)
            except TypeError:
                encoded_scalar = None
                skey = None
            if encoded_scalar is None:
                encoded_scalar = _encode_json(value, column=column, allow_scalar=allow_scalar)
                if skey is not None:
                    by_scalar[skey] = encoded_scalar
            out.append(encoded_scalar)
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


def _write_delimited(df, path, sep, metadata, index):
    from . import __version__
    from .wide import detect_form

    metadata_from_result = False
    # Accept TopiaryResult too — pull out its df and metadata.
    # Use duck typing to avoid a circular import.
    if hasattr(df, "df") and hasattr(df, "metadata"):
        if metadata is None:
            metadata = df.metadata
            metadata_from_result = True
        df = df.df

    path = Path(path)

    if metadata is None:
        metadata = Metadata()

    if not metadata.topiary_version:
        metadata.topiary_version = __version__

    if not metadata.form:
        metadata.form = detect_form(df)

    row_models = _models_from_long_rows(df)
    df_models = _models_from_dataframe(df)
    if metadata_from_result and row_models is not None:
        metadata.models = _fill_missing_model_versions(
            df_models, metadata.models,
        )
    elif not metadata.models:
        metadata.models.update(df_models)

    # The encoder knows whether a model key includes a version; its spelling
    # alone cannot distinguish a real method suffix from an encoded version.
    # Carry that existing mapping through files as well as in-memory frames.
    model_keys = df.attrs.get("topiary_model_keys")
    if metadata.form == "wide" and model_keys:
        metadata.extra = OrderedDict(metadata.extra)
        metadata.extra["topiary_model_keys"] = normalize_python_types(model_keys)

    flank_columns = [column for column in _FLANK_COLUMNS if column in df.columns]
    flank_set = set(flank_columns)
    text_columns = []
    for column in df.columns:
        if not isinstance(column, str) or column in flank_set:
            continue
        series = df[column]
        dtype = series.dtype
        if pd.api.types.is_string_dtype(dtype) and not pd.api.types.is_object_dtype(dtype):
            if series.notna().any():
                text_columns.append(column)
            continue
        if (
            pd.api.types.is_float_dtype(dtype)
            or pd.api.types.is_integer_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
        ):
            continue
        stated = series.dropna()
        if len(stated) and all(isinstance(value, str) for value in stated):
            text_columns.append(column)
    json_columns = _json_columns(df, exclude=flank_columns + text_columns)
    mixed_json = any(
        not all(isinstance(value, (dict, list)) for value in df[column].dropna())
        for column in json_columns
    )
    if flank_columns or text_columns or json_columns:
        df = df.copy()
        for column in flank_columns:
            # Encode every cell, including missing categorical values, rather
            # than relying on an extension array's category-level mapping.
            df[column] = _encode_text_column(df[column], label="Flank")
        for column in text_columns:
            df[column] = _encode_text_column(df[column], label="Text")
        for column in json_columns:
            # Nullable integer map() can coerce to floats before invoking the
            # mapper. Iterate the original cells to encode their actual types.
            df[column] = _encode_json_column(df[column], column=column, allow_scalar=mixed_json)
    # The flag describes this particular file, not the source result. Derive
    # it anew on every write, including after columns/rows have been removed.
    file_metadata = replace(
        metadata, topiary_flank_encoding=_TEXT_ENCODING if flank_columns else None,
        topiary_text_encoding=dict(version=_TEXT_ENCODING, columns=text_columns) if text_columns else None,
        topiary_json_encoding=dict(version=_MIXED_JSON_ENCODING if mixed_json else _JSON_ENCODING,
                                  columns=json_columns) if json_columns else None)
    comment_block = _format_comment_block(file_metadata)

    if path.suffix == ".gz":
        with gzip.open(path, "wt", compresslevel=1) as f:
            if comment_block:
                f.write(comment_block + "\n")
            df.to_csv(f, sep=sep, index=index)
    else:
        with open(path, "w") as f:
            if comment_block:
                f.write(comment_block + "\n")
            df.to_csv(f, sep=sep, index=index)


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
