"""
Generic expression data loader with auto-detection for common formats.

Supports Salmon, Kallisto, RSEM, StringTie GTF, Cufflinks, and generic
TSV/CSV files. Returns a DataFrame with an ID column and one or more
numeric value columns.
"""

import logging
import lzma
import os
import zipfile
import zlib

import pandas as pd

from .common import infer_delimiter, strip_compression_suffix

logger = logging.getLogger(__name__)

# Default column mappings for auto-detected formats
_FORMAT_DEFAULTS = {
    "salmon": {"id_col": "Name", "val_col": "TPM"},
    "kallisto": {"id_col": "target_id", "val_col": "tpm"},
    "rsem_gene": {"id_col": "gene_id", "val_col": "TPM"},
    "rsem_transcript": {"id_col": "transcript_id", "val_col": "TPM"},
    "stringtie_gtf": {"id_col": "reference_id", "val_col": "FPKM"},
    "cufflinks": {"id_col": "tracking_id", "val_col": "FPKM"},
}


def _read_tsv_header(filepath):
    """Read column names from the first line of a tab-delimited file.

    Returns ``None`` if the file cannot be opened or parsed as a TSV header.
    """
    try:
        return pd.read_csv(filepath, sep="\t", nrows=0).columns.tolist()
    except (
        OSError,
        ValueError,
        zlib.error,
        lzma.LZMAError,
        zipfile.BadZipFile,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ) as exc:
        logger.debug("Could not read TSV header from %s: %s", filepath, exc)
        return None


def detect_format(filepath):
    """Detect expression file format from filename and header.

    Returns a format key from _FORMAT_DEFAULTS, or None for generic files.
    """
    basename = strip_compression_suffix(os.path.basename(filepath).lower())

    if basename.endswith(".sf"):
        return "salmon"
    if basename.endswith(".gtf"):
        return "stringtie_gtf"
    if basename.endswith(".fpkm_tracking"):
        return "cufflinks"
    if basename.endswith(".genes.results"):
        return "rsem_gene"
    if basename.endswith(".isoforms.results"):
        return "rsem_transcript"

    header = _read_tsv_header(filepath)
    if header is None:
        return None

    # Check header for Kallisto
    if "abundance" in basename and basename.endswith(".tsv"):
        if "target_id" in header and "tpm" in header:
            return "kallisto"

    # Check header for Salmon (if not caught by .sf extension)
    if "Name" in header and "TPM" in header and "NumReads" in header:
        return "salmon"

    return None


def load_expression(filepath, id_col=None, val_cols=None):
    """Load expression data from a file.

    Parameters
    ----------
    filepath : str
        Path to expression file.
    id_col : str, optional
        Column name for IDs. Auto-detected if None.
    val_cols : str or list of str, optional
        Column name(s) for values. If None, auto-detect from format.
        If "*", load all numeric columns except the ID column.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: id_col (renamed to original name), plus
        one or more value columns.
    """
    fmt = detect_format(filepath)

    if fmt == "stringtie_gtf":
        return load_gtf_expression(filepath, id_col, val_cols)

    if fmt == "cufflinks":
        defaults = _FORMAT_DEFAULTS["cufflinks"]
        eff_id_col = id_col or defaults["id_col"]
        eff_val_cols = val_cols if val_cols is not None else defaults["val_col"]
        if isinstance(eff_val_cols, str) and eff_val_cols != "*":
            from .cufflinks import load_cufflinks_dataframe

            logger.info(
                "Detected %s format for %s (id=%s, value=%s)",
                fmt, filepath, eff_id_col, eff_val_cols,
            )
            cuff_df = load_cufflinks_dataframe(
                filepath,
                id_column=eff_id_col,
                fpkm_column=eff_val_cols,
            )
            result = cuff_df[["id", "fpkm"]].rename(
                columns={"id": eff_id_col, "fpkm": eff_val_cols}
            )
            result[eff_val_cols] = pd.to_numeric(
                result[eff_val_cols], errors="coerce"
            )
            result = result.dropna(subset=[eff_id_col])
            logger.info(
                "Loaded %d rows from %s (%s)",
                len(result), filepath, eff_val_cols,
            )
            return result

    # Determine defaults from format
    if fmt and fmt in _FORMAT_DEFAULTS:
        defaults = _FORMAT_DEFAULTS[fmt]
        if id_col is None:
            id_col = defaults["id_col"]
        if val_cols is None:
            val_cols = defaults["val_col"]
        logger.info(
            "Detected %s format for %s (id=%s, value=%s)",
            fmt, filepath, id_col, val_cols,
        )
    elif id_col is None or val_cols is None:
        # Generic file — try to read header and pick columns
        return _load_generic(filepath, id_col, val_cols)

    # Read the file
    sep = _infer_sep(filepath)
    df = pd.read_csv(filepath, sep=sep, comment="#")

    if fmt == "cufflinks":
        from .cufflinks import STATUS_COLUMN, filter_cufflinks_status

        if STATUS_COLUMN in df.columns:
            df = filter_cufflinks_status(df, filepath)

    # Normalize val_cols to a list
    if isinstance(val_cols, str):
        if val_cols == "*":
            numeric_cols = df.select_dtypes(include="number").columns.tolist()
            val_cols = [c for c in numeric_cols if c != id_col]
        else:
            val_cols = [val_cols]

    # Validate columns exist
    _check_columns(df, filepath, id_col, val_cols)

    keep = [id_col] + val_cols
    result = df[keep].copy()

    # Convert value columns to float
    for vc in val_cols:
        result[vc] = pd.to_numeric(result[vc], errors="coerce")

    # Drop rows with missing IDs
    result = result.dropna(subset=[id_col])

    logger.info(
        "Loaded %d rows from %s (%s)",
        len(result), filepath, ", ".join(val_cols),
    )
    return result


_GTF_FIXED_COLUMNS = frozenset(
    ("seqname", "source", "feature", "start", "end", "score", "strand", "frame")
)
_GTF_MISSING_TOKENS = frozenset(("", ".", "na", "n/a", "nan", "none", "null", "<na>"))


def _gtf_numeric_attribute_columns(
    df: pd.DataFrame,
    *,
    id_col: str,
    feature_col: str,
) -> list[str]:
    """Select GTF attribute columns whose non-missing values parse as numeric."""
    selected: list[str] = []
    excluded = _GTF_FIXED_COLUMNS | {id_col, feature_col}
    for col in df.columns:
        if col in excluded:
            continue
        series = df[col]
        if pd.api.types.is_numeric_dtype(series.dtype):
            if series.notna().any():
                selected.append(col)
            continue
        non_null = series.dropna()
        if non_null.empty:
            continue
        cleaned = non_null.astype(str).str.strip()
        present = cleaned[~cleaned.str.lower().isin(_GTF_MISSING_TOKENS)]
        if present.empty:
            continue
        if pd.to_numeric(present, errors="coerce").notna().all():
            selected.append(col)
    return selected


def load_gtf_expression(filepath, id_col=None, val_cols=None, feature_col="feature"):
    """Load transcript-level expression values from a StringTie GTF file.

    Parameters
    ----------
    filepath : str or Path
        Path to a StringTie GTF file.
    id_col : str, optional
        Transcript ID attribute column (defaults to ``"reference_id"``).
    val_cols : str or list of str, optional
        Expression column(s) to extract. Defaults to ``"TPM"`` if present,
        otherwise ``"FPKM"``. Pass ``"*"`` for all numeric columns.
    feature_col : str, optional
        Feature type column used to select ``"transcript"`` rows
        (defaults to ``"feature"``).

    Returns
    -------
    pd.DataFrame
        DataFrame with ``id_col`` followed by numeric expression column(s).
    """
    import gtfparse

    # Keep the backend explicit: filtering and numeric conversion below
    # use pandas, which is also gtfparse 3's default result type.
    df = gtfparse.read_gtf(filepath, result_type="pandas")
    # Filter to transcript features only
    if feature_col in df.columns:
        df = df[df[feature_col] == "transcript"]
    elif feature_col != "feature":
        available = sorted(df.columns.tolist())
        raise ValueError(
            f"Feature column {feature_col!r} not found in {filepath}. "
            f"Available: {available}"
        )

    id_col = id_col or "reference_id"
    if val_cols is None:
        # Prefer TPM if available, fall back to FPKM
        if "TPM" in df.columns:
            val_cols = ["TPM"]
        elif "FPKM" in df.columns:
            val_cols = ["FPKM"]
        else:
            raise ValueError(
                f"GTF file {filepath} has neither TPM nor FPKM columns"
            )
    elif isinstance(val_cols, str):
        if val_cols == "*":
            val_cols = _gtf_numeric_attribute_columns(
                df, id_col=id_col, feature_col=feature_col
            )
            if not val_cols:
                raise ValueError(
                    f"No numeric expression attribute columns found in GTF {filepath}"
                )
        else:
            val_cols = [val_cols]

    _check_columns(df, filepath, id_col, val_cols)

    result = df[[id_col] + val_cols].copy()
    for vc in val_cols:
        result[vc] = pd.to_numeric(result[vc], errors="coerce")
    result = result.dropna(subset=[id_col])

    logger.info("Loaded %d rows from GTF %s", len(result), filepath)
    return result


def _load_generic(filepath, id_col=None, val_cols=None):
    """Load a generic TSV/CSV, inferring columns if needed."""
    sep = _infer_sep(filepath)
    df = pd.read_csv(filepath, sep=sep, comment="#")

    if id_col is None:
        # Use first column as ID
        id_col = df.columns[0]
        logger.info("Using first column %r as ID for %s", id_col, filepath)

    if val_cols is None or val_cols == "*":
        # All numeric columns except ID
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        val_cols = [c for c in numeric_cols if c != id_col]
        if not val_cols:
            raise ValueError(
                f"No numeric columns found in {filepath} "
                f"(besides ID column {id_col!r})"
            )
        logger.info(
            "Auto-detected value columns for %s: %s", filepath, val_cols,
        )

    if isinstance(val_cols, str):
        val_cols = [val_cols]

    _check_columns(df, filepath, id_col, val_cols)

    result = df[[id_col] + val_cols].copy()
    for vc in val_cols:
        result[vc] = pd.to_numeric(result[vc], errors="coerce")
    result = result.dropna(subset=[id_col])

    logger.info("Loaded %d rows from %s", len(result), filepath)
    return result


def _infer_sep(filepath):
    """Infer delimiter, defaulting to tab."""
    try:
        sep = infer_delimiter(filepath)
        # Convert literal-tab regex to "\t" for pd.read_csv C engine;
        # keep r"\s+" directly (C engine handles r"\s+" natively without
        # ParserWarning, unlike sep=None).
        if sep == r"\t":
            return "\t"
        return sep
    except (ValueError, FileNotFoundError):
        return "\t"


def _check_columns(df, filepath, id_col, val_cols):
    """Validate that required columns exist and are unambiguous."""
    if id_col not in df.columns:
        available = sorted(df.columns.tolist())
        raise ValueError(
            f"ID column {id_col!r} not found in {filepath}. "
            f"Available: {available}"
        )
    if isinstance(val_cols, list):
        seen: set[str] = set()
        for vc in val_cols:
            if vc not in df.columns:
                available = sorted(df.columns.tolist())
                raise ValueError(
                    f"Value column {vc!r} not found in {filepath}. "
                    f"Available: {available}"
                )
            if vc == id_col:
                raise ValueError(
                    f"Value column {vc!r} cannot be the same as ID column "
                    f"{id_col!r} in {filepath}."
                )
            if vc in seen:
                raise ValueError(
                    f"Duplicate value column {vc!r} requested for {filepath}."
                )
            seen.add(vc)


def parse_expression_spec(spec):
    """Parse a CLI expression spec string.

    Formats:
        "file.tsv"                          → (None, "file.tsv", None, None)
        "gene:file.tsv"                     → ("gene", "file.tsv", None, None)
        "gene:file.tsv:Name:TPM"            → ("gene", "file.tsv", "Name", "TPM")
        "file.tsv:Name:TPM"                 → (None, "file.tsv", "Name", "TPM")

    The name is a column *prefix*: joined values land in
    ``{name}_{column}`` (lower case), so ``gene:file.tsv:Name:TPM`` adds
    ``gene_tpm`` while ``gene_tpm:file.tsv:Name:TPM`` adds ``gene_tpm_tpm``.
    A column that already starts with the name is not prefixed again.

    Returns (name, filepath, id_col, val_cols).
    """
    parts = spec.split(":")

    # Handle the case where path might look like a single element
    # or where the first part is a name vs a filepath
    if len(parts) == 1:
        # Just a file path
        return None, parts[0], None, None

    if len(parts) == 2:
        # Could be name:file or file:id_col
        # Heuristic: if the first part looks like a file (has extension or /), treat as file
        if _looks_like_file(parts[0]):
            return None, parts[0], parts[1], None
        return parts[0], parts[1], None, None

    if len(parts) == 3:
        # Could be name:file:id_col or file:id_col:val_col
        if _looks_like_file(parts[0]):
            return None, parts[0], parts[1], parts[2]
        return parts[0], parts[1], parts[2], None

    if len(parts) == 4:
        return parts[0], parts[1], parts[2], parts[3]

    raise ValueError(
        f"Invalid expression spec {spec!r}. "
        f"Expected: [name:]file[:id_col[:val_col]]"
    )


def _looks_like_file(s):
    """Heuristic: does this string look like a file path?"""
    return "/" in s or "\\" in s or "." in s


def load_expression_from_spec(spec, default_name=None):
    """Parse a spec string and load the expression data.

    Parameters
    ----------
    spec : str
        CLI expression spec (see parse_expression_spec).
    default_name : str, optional
        Default name prefix if not specified in spec.

    Returns
    -------
    (name, id_col, DataFrame)
        The name prefix, the original ID column name, and the loaded data.
    """
    name, filepath, id_col, val_cols = parse_expression_spec(spec)
    name = name or default_name

    df = load_expression(filepath, id_col=id_col, val_cols=val_cols)

    # The first column is the ID column
    actual_id_col = df.columns[0]

    return name, actual_id_col, df
