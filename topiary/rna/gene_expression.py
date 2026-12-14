"""Unit-typed gene expression loading and additive transcript-to-gene TPM roll-up.

Provides a single canonical loader (:func:`load_gene_expression`) for
gene-level and transcript-level bulk RNA expression tables (Salmon, Kallisto,
piscem, oarfish, RSEM, StringTie GTF, Cufflinks, and generic TSV/CSV) with:

- Explicit unit classification and enforcement (:func:`classify_expression_unit`)
- Exact-first, case-collision-rejecting column resolution (:func:`resolve_column`)
- Verbatim identifier preservation (no numeric coercion of IDs like ``"0012"``)
- GENCODE ``_PAR_Y`` preservation via :func:`pyensembl.normalize_ensembl_id` and
  :func:`pyensembl.parse_gencode_fasta_id`
- Additive (``tximport``-style) linear TPM roll-up across isoforms per gene
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
import csv
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
from typing import Any, Optional

import pandas as pd
from pyensembl import normalize_ensembl_id, parse_gencode_fasta_id

from .common import detect_compression, open_text_auto, strip_compression_suffix
from .expression_loader import _infer_sep, detect_format


@dataclass(frozen=True)
class GeneExpressionTable:
    """Canonical gene-level expression table with unit and roll-up provenance.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with canonical columns ``["gene_id", "gene_symbol", "value"]``.
    unit : str
        Classified expression unit (e.g. ``"tpm"``, ``"ntpm"``, ``"fpkm"``,
        ``"rpkm"``, ``"cpm"``, ``"counts"``, or ``"unknown"`` for an explicit
        unrecognized custom header).
    source_format : str
        Detected source format (``"salmon"``, ``"kallisto"``, ``"piscem"``,
        ``"oarfish"``, ``"rsem_gene"``, ``"rsem_transcript"``,
        ``"stringtie_gtf"``, ``"cufflinks"``, or ``"generic"``).
    rolled_up_from_transcripts : bool
        Whether values were summed from transcript-level rows to gene level.
    unmapped_transcript_count : int, optional
        Number of transcript rows that could not be mapped to a gene when
        ``allow_unmapped=True`` (default ``0``).
    unmapped_tpm_mass : float, optional
        Total expression mass dropped across unmapped transcript rows when
        ``allow_unmapped=True`` (default ``0.0``).
    id_column : str, optional
        Resolved primary identifier column name in the input table.
    value_column : str, optional
        Resolved expression value column name in the input table.
    """

    df: pd.DataFrame
    unit: str
    source_format: str
    rolled_up_from_transcripts: bool
    unmapped_transcript_count: int = 0
    unmapped_tpm_mass: float = 0.0
    id_column: str = ""
    value_column: str = ""


_LOG_UNIT_RE = re.compile(
    r"^(?:[a-z0-9]+[_\s.-]+)*(?:log2?|log10|log1p|ln)"
    r"(?:[_\s.-]*(?:tpm|ntpm|fpkm|rpkm|cpm|counts?|expr(?:ession)?|val(?:ue)?|fc))?$|"
    r"^(?:[a-z0-9]+[_\s.-]+)*(?:tpm|ntpm|fpkm|rpkm|cpm|counts?|expr(?:ession)?)"
    r"[_\s.-]*(?:log2?|log10|log1p|ln)(?:fc)?$"
)
_ZSCORE_UNIT_RE = re.compile(
    r"^(?:[a-z0-9]+[_\s.-]+)*z[_\s.-]?scores?$|"
    r"^(?:[a-z0-9]+[_\s.-]+)*(?:tpm|ntpm|expr(?:ession)?)[_\s.-]+z[_\s.-]?scores?$"
)
_NTPM_UNIT_RE = re.compile(
    r"^(?:(?:[a-z0-9]+[_\s.-]+)*(?:n[_\s.-]?tpm|normalized[_\s.-]?tpm)|"
    r"(?:n[_\s.-]?tpm|normalized[_\s.-]?tpm)(?:[_\s.-]+[a-z0-9]+)*|nx)$"
)
_NON_LINEAR_TPM_TOKENS = frozenset(
    (
        "rank",
        "ratio",
        "fc",
        "fold",
        "diff",
        "delta",
        "pct",
        "percentile",
        "pvalue",
        "pval",
        "qvalue",
        "qval",
        "padj",
        "fdr",
        "sd",
        "std",
        "var",
        "sem",
        "se",
        "cv",
        "flag",
        "status",
        "pass",
        "log",
        "log2",
        "log10",
        "log1p",
        "ln",
        "zscore",
        "zscores",
        "fpkm",
        "rpkm",
        "cpm",
        "ntpm",
        "count",
        "counts",
        "reads",
        "numreads",
    )
)
_TPM_UNIT_RE = re.compile(
    r"^(?:tpm(?:[_\s.-]+[a-z0-9]+)*|(?:[a-z0-9]+[_\s.-]+)+tpm)$"
)
_FPKM_UNIT_RE = re.compile(
    r"^(?:fpkm(?:[_\s.-]+(?:unstranded|uq(?:[_\s.-]+unstranded)?))?|"
    r"(?:[a-z0-9]+[_\s.-]+)+fpkm)$"
)
_RPKM_UNIT_RE = re.compile(r"^(?:rpkm|(?:[a-z0-9]+[_\s.-]+)+rpkm)$")
_CPM_UNIT_RE = re.compile(r"^(?:cpm|(?:[a-z0-9]+[_\s.-]+)+cpm)$")
_COUNTS_UNIT_RE = re.compile(
    r"^(?:num[_\s.-]?reads|est[_\s.-]?counts?|expected[_\s.-]?counts?|"
    r"(?:raw[_\s.-]?|read[_\s.-]?)?counts?|"
    r"unstranded|stranded[_\s.-]?(?:first|second))$"
)

_NON_NEGATIVE_UNITS = frozenset({"tpm", "ntpm", "fpkm", "rpkm", "cpm", "counts"})
_MISSING_TEXT_TOKENS = frozenset({"na", "n/a", "nan", "none", "null", "<na>", "."})

_ENSEMBL_TRANSCRIPT_ID_RE = re.compile(
    r"^ENS[A-Z]*T\d+(?:\.(?:0|[1-9][0-9]*))?(?:_PAR_Y)?$"
)

_GENE_ID_CANDIDATES = (
    "ensembl_gene_id",
    "ref_gene_id",
    "gene_id",
    "ensembl_id",
)
_GENE_SYMBOL_CANDIDATES = (
    "gene_symbol",
    "symbol",
    "ref_gene_name",
    "gene_name",
    "hgnc_symbol",
    "gene",
)
_TRANSCRIPT_ID_CANDIDATES = (
    "transcript_id",
    "target_id",
    "tname",
    "transcript",
    "reference_id",
)
_GENERIC_TRANSCRIPT_NAME_CANDIDATES = ("name",)
_TPM_VALUE_CANDIDATES = (
    "tpm",
    "tpm_unstranded",
    "tpm_clean",
    "gene_tpm",
    "transcript_tpm",
    "tx_tpm",
    "expression_tpm",
    "tpm_expression",
    "tpm_value",
    "mean_tpm",
    "median_tpm",
    "bulk_tpm",
)
_ALL_VALUE_CANDIDATES = _TPM_VALUE_CANDIDATES + (
    "ntpm",
    "n_tpm",
    "normalized_tpm",
    "fpkm",
    "fpkm_unstranded",
    "fpkm_uq_unstranded",
    "rpkm",
    "cpm",
    "numreads",
    "num_reads",
    "est_counts",
    "expected_count",
    "counts",
    "count",
)
_TRANSCRIPT_FORMATS = frozenset(
    ("salmon", "kallisto", "piscem", "oarfish", "rsem_transcript", "stringtie_gtf")
)


def classify_expression_unit(column_name: str) -> Optional[str]:
    """Classify an expression column header by measurement unit.

    Parameters
    ----------
    column_name : str
        Column header string (e.g. ``"TPM"``, ``"FPKM"``, ``"NumReads"``,
        ``"log2_tpm"``, ``"z_score"``).

    Returns
    -------
    str or None
        One of ``"tpm"``, ``"ntpm"``, ``"fpkm"``, ``"rpkm"``, ``"cpm"``,
        ``"counts"``, ``"log_expression"``, ``"zscore"``, or ``None`` if
        unrecognized.
    """
    if not isinstance(column_name, str):
        return None
    normalized = column_name.strip().lower()
    if not normalized:
        return None
    if _LOG_UNIT_RE.fullmatch(normalized):
        return "log_expression"
    if _ZSCORE_UNIT_RE.fullmatch(normalized):
        return "zscore"
    if _NTPM_UNIT_RE.fullmatch(normalized):
        return "ntpm"
    if _TPM_UNIT_RE.fullmatch(normalized):
        tokens = [tok for tok in re.split(r"[_\s.-]+", normalized) if tok]
        if not any(tok in _NON_LINEAR_TPM_TOKENS for tok in tokens):
            return "tpm"
        return None
    if _FPKM_UNIT_RE.fullmatch(normalized):
        return "fpkm"
    if _RPKM_UNIT_RE.fullmatch(normalized):
        return "rpkm"
    if _CPM_UNIT_RE.fullmatch(normalized):
        return "cpm"
    if _COUNTS_UNIT_RE.fullmatch(normalized):
        return "counts"
    return None


def resolve_column(
    columns: Sequence[str],
    requested: Optional[str],
    *,
    candidates: Sequence[str] = (),
    role: str = "column",
    path: str | Path = "",
) -> Optional[str]:
    """Resolve a column name exact-first, rejecting ambiguous case collisions.

    Parameters
    ----------
    columns : sequence of str
        Ordered column names present in the table.
    requested : str or None
        Explicit column name requested by the caller, or ``None`` to
        auto-detect from ``candidates``.
    candidates : sequence of str, optional
        Priority-ordered lowercase candidate names for auto-detection.
    role : str, optional
        Human-readable role label used in error messages.
    path : str or Path, optional
        Source file path included in error messages.

    Returns
    -------
    str or None
        Resolved column name from ``columns``, or ``None`` when ``requested``
        is ``None`` and no candidate matches.

    Raises
    ------
    ValueError
        If ``requested`` is missing, appears more than once, or matches
        multiple columns case-insensitively, or if auto-detection hits
        multiple case-colliding columns.
    """
    col_list = list(columns)
    location = f" in {path}" if path else ""

    if requested is not None:
        exact = [c for c in col_list if c == requested]
        if len(exact) == 1:
            return exact[0]
        if len(exact) > 1:
            raise ValueError(
                f"Duplicate exact {role} {requested!r}{location}: {exact}"
            )
        lowered = requested.strip().lower()
        ci_matches = [c for c in col_list if c.strip().lower() == lowered]
        if len(ci_matches) == 1:
            return ci_matches[0]
        if len(ci_matches) > 1:
            raise ValueError(
                f"Ambiguous {role} {requested!r}{location}: matches multiple columns "
                f"differing only in case: {ci_matches}"
            )
        raise ValueError(
            f"{role.capitalize()} {requested!r} not found{location}. "
            f"Available columns: {col_list}"
        )

    for candidate in candidates:
        matches = [c for c in col_list if c.strip().lower() == candidate]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous {role} auto-detection{location}: multiple columns match "
                f"{candidate!r}: {matches}. Pass an explicit column name."
            )
    return None


def detect_expression_format(filepath: str | Path, columns: Sequence[str]) -> str:
    """Detect quantifier/table format from filename and parsed header columns."""
    path_str = str(filepath)
    basename = strip_compression_suffix(os.path.basename(path_str).lower())
    col_set = set(columns)
    lower_set = {c.strip().lower() for c in columns}

    # Check piscem / oarfish explicitly before generic fallback.
    if basename.endswith(".quant") or (
        {"tname", "len", "num_reads"}.issubset(lower_set)
    ):
        return "oarfish"
    if "piscem" in basename and (
        ("tpm" in lower_set or "numreads" in lower_set or "est_counts" in lower_set)
        and any(k in lower_set for k in ("target_id", "name", "transcript_id"))
    ):
        return "piscem"

    base_fmt = detect_format(path_str)
    if base_fmt is not None:
        return base_fmt

    if {"target_id", "length", "eff_length", "est_counts", "tpm"}.issubset(lower_set):
        return "kallisto"
    if {"Name", "Length", "EffectiveLength", "TPM", "NumReads"}.issubset(col_set):
        return "salmon"
    if {"gene_id", "transcript_id(s)", "TPM"}.issubset(col_set):
        return "rsem_gene"
    if {"transcript_id", "gene_id", "TPM"}.issubset(col_set) and (
        "IsoPct" in col_set or "effective_length" in lower_set
    ):
        return "rsem_transcript"
    return "generic"


def _read_raw_table(path: Path) -> tuple[pd.DataFrame, str]:
    """Read raw table preserving identifier text verbatim (no numeric ID coercion)."""
    stripped_name = strip_compression_suffix(path.name.lower())
    if stripped_name.endswith(".gtf"):
        import gtfparse

        gtf_df = gtfparse.read_gtf(str(path), result_type="pandas")
        if "feature" in gtf_df.columns:
            gtf_df = gtf_df[gtf_df["feature"] == "transcript"].copy()
        return gtf_df, "stringtie_gtf"
    sep = _infer_sep(str(path))
    detected_compression = detect_compression(path)
    compression = detected_compression or "infer"
    # Detect duplicate exact headers loudly from the raw first header line
    # before pandas deduplicates identical names with .1 suffixes.
    if sep in ("\t", ","):
        with open_text_auto(path) as handle:
            for line in handle:
                if line.startswith("#") or not line.strip():
                    continue
                header_cells = [
                    cell.strip() for cell in next(csv.reader([line], delimiter=sep))
                ]
                seen_exact: set[str] = set()
                dups: list[str] = []
                for h in header_cells:
                    if h in seen_exact:
                        dups.append(h)
                    else:
                        seen_exact.add(h)
                if dups:
                    raise ValueError(
                        f"Duplicate exact column header(s) {dups} in {path}"
                    )
                break
    # Read with dtype=str and keep_default_na=False so numeric-looking IDs
    # ("0012", "1" alongside blank "") never coerce to int/float and collide.
    df = pd.read_csv(
        path,
        sep=sep,
        comment="#",
        dtype=str,
        keep_default_na=False,
        compression=compression,
    )
    source_format = detect_expression_format(path, df.columns.tolist())
    return df, source_format


def _is_transcript_value(value: str) -> bool:
    if not value:
        return False
    if parse_gencode_fasta_id(value) is not None:
        return True
    return _ENSEMBL_TRANSCRIPT_ID_RE.fullmatch(value) is not None


def _looks_transcript_level(
    source_format: str,
    df: pd.DataFrame,
    id_col: str,
    explicit_transcript_col: Optional[str],
) -> bool:
    if source_format in _TRANSCRIPT_FORMATS:
        return True
    if explicit_transcript_col is not None:
        return True
    sample = [str(v).strip() for v in df[id_col].head(50) if str(v).strip()]
    if not sample:
        return False
    tx_hits = sum(1 for v in sample if _is_transcript_value(v))
    return tx_hits > 0 and tx_hits >= len(sample) / 2


def _clean_text_cell(raw: Any) -> str:
    if raw is None or (isinstance(raw, float) and not math.isfinite(raw)):
        return ""
    text = str(raw).strip()
    if not text or text.lower() in _MISSING_TEXT_TOKENS:
        return ""
    return text


def _normalize_required_units(
    require_unit: Optional[str | Collection[str]],
) -> Optional[frozenset[str]]:
    if require_unit is None:
        return None
    if isinstance(require_unit, str):
        cleaned = require_unit.strip().lower()
        if not cleaned:
            raise ValueError("require_unit cannot be an empty string")
        return frozenset((cleaned,))
    units = set()
    for item in require_unit:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Invalid unit in require_unit: {item!r}")
        units.add(item.strip().lower())
    if not units:
        raise ValueError("require_unit collection cannot be empty")
    return frozenset(units)


def _select_value_column(
    columns: Sequence[str],
    value_column: Optional[str],
    require_unit: Optional[str | Collection[str]],
    path: Path,
) -> tuple[str, str]:
    required_units = _normalize_required_units(require_unit)

    if value_column is not None:
        resolved = resolve_column(
            columns, value_column, role="value column", path=path
        )
        assert resolved is not None
        unit = classify_expression_unit(resolved)
        if required_units is not None and unit is not None and unit not in required_units:
            raise ValueError(
                f"Expression column {resolved!r} in {path} has unit {unit!r}, "
                f"but require_unit={require_unit!r} was requested."
            )
        return resolved, unit or "unknown"

    if required_units is not None:
        matching = [
            (c, u)
            for c in columns
            if (u := classify_expression_unit(c)) is not None and u in required_units
        ]
        if len(matching) == 1:
            return matching[0]
        if len(matching) > 1:
            names = [c for c, _ in matching]
            raise ValueError(
                f"Ambiguous expression value columns in {path}: multiple columns "
                f"match require_unit={require_unit!r}: {names}. "
                "Pass value_column explicitly."
            )
        # No column matches required_units: check if any column has a conflicting
        # recognized unit so we emit a clear unit-mismatch error.
        other = resolve_column(
            columns,
            None,
            candidates=_ALL_VALUE_CANDIDATES,
            role="value column",
            path=path,
        )
        if other is not None:
            other_unit = classify_expression_unit(other)
            detected_desc = other_unit if other_unit is not None else "unrecognized"
            raise ValueError(
                f"Expression column {other!r} in {path} has unit {detected_desc!r}, "
                f"but require_unit={require_unit!r} was requested."
            )
        other_classified = [
            (c, u)
            for c in columns
            if (u := classify_expression_unit(c)) is not None
        ]
        if other_classified:
            col_name, other_unit = other_classified[0]
            raise ValueError(
                f"Expression column {col_name!r} in {path} has unit {other_unit!r}, "
                f"but require_unit={require_unit!r} was requested."
            )
        raise ValueError(
            f"Could not detect an expression value column in {path}. "
            f"Available columns: {list(columns)}"
        )

    resolved = resolve_column(
        columns, None, candidates=_ALL_VALUE_CANDIDATES, role="value column", path=path
    )
    if resolved is not None:
        return resolved, classify_expression_unit(resolved) or "unknown"
    classified = [
        (c, u)
        for c in columns
        if (u := classify_expression_unit(c)) is not None
    ]
    if len(classified) == 1:
        return classified[0]
    if len(classified) > 1:
        names = [c for c, _ in classified]
        raise ValueError(
            f"Ambiguous expression value columns in {path}: {names}. "
            "Pass value_column explicitly."
        )
    raise ValueError(
        f"Could not detect an expression value column in {path}. "
        f"Available columns: {list(columns)}"
    )


def load_gene_expression(
    path: str | Path,
    *,
    require_unit: Optional[str | Collection[str]] = "tpm",
    id_column: Optional[str] = None,
    value_column: Optional[str] = None,
    genome: Any = None,
    allow_unmapped: bool = False,
    require_transcript_rollup: bool = False,
) -> GeneExpressionTable:
    """Load a gene-level or transcript-level expression table into canonical gene-level expression.

    Parameters
    ----------
    path : str or Path
        Path to a gene-level or transcript-level expression table (Salmon,
        Kallisto, piscem, oarfish, RSEM, StringTie GTF, Cufflinks, or generic
        TSV/CSV, plain or compressed with ``.gz`` / ``.bz2`` / ``.xz``).
    require_unit : str, collection of str, or None, optional
        Required expression unit or set of accepted units (default ``"tpm"``
        for linear TPM; e.g. ``("tpm", "ntpm")`` to accept either TPM or nTPM).
        When ``value_column`` is passed explicitly, known conflicting units
        (e.g. ``counts``, ``fpkm``, ``rpkm``, ``cpm``, ``log_expression``,
        ``zscore``) are still rejected while unrecognized custom headers are
        allowed. Pass ``None`` to accept any unit without enforcement.
    id_column : str, optional
        Explicit identifier column name. Exact spelling matches first;
        ambiguous case-only collisions raise ``ValueError``.
    value_column : str, optional
        Explicit expression value column name. Exact spelling matches first;
        ambiguous case-only collisions raise ``ValueError``.
    genome : pyensembl.Genome, optional
        Reference genome used to map bare or versioned Ensembl transcript IDs
        to ``(gene_id, gene_symbol)`` via :meth:`~pyensembl.Genome.transcript_to_gene_map`
        when the table lacks explicit gene columns or GENCODE pipe headers.
    allow_unmapped : bool, optional
        When ``False`` (default), raise ``ValueError`` with count, example IDs,
        and dropped expression mass if any transcript rows cannot map to a
        gene. When ``True``, drop unmapped transcript rows and record their
        count and mass on the returned :class:`GeneExpressionTable`.
    require_transcript_rollup : bool, optional
        When ``True``, raise ``ValueError`` if the input table is loaded at
        gene level instead of rolling up from transcripts (default ``False``).

    Returns
    -------
    GeneExpressionTable
        Canonical gene-level expression table with columns
        ``["gene_id", "gene_symbol", "value"]`` and resolved ``id_column`` /
        ``value_column`` provenance.
    """
    filepath = Path(path)
    df, source_format = _read_raw_table(filepath)
    columns = df.columns.tolist()

    val_col, unit = _select_value_column(columns, value_column, require_unit, filepath)

    explicit_tx_col = resolve_column(
        columns, None, candidates=_TRANSCRIPT_ID_CANDIDATES, role="transcript ID column", path=filepath
    )
    gene_id_col = resolve_column(
        columns, None, candidates=_GENE_ID_CANDIDATES, role="gene ID column", path=filepath
    )
    gene_symbol_col = resolve_column(
        columns, None, candidates=_GENE_SYMBOL_CANDIDATES, role="gene symbol column", path=filepath
    )
    name_col = resolve_column(
        columns, None, candidates=_GENERIC_TRANSCRIPT_NAME_CANDIDATES, role="ID column", path=filepath
    )

    if id_column is not None:
        selected_id_col = resolve_column(
            columns, id_column, role="ID column", path=filepath
        )
        assert selected_id_col is not None
    elif source_format == "stringtie_gtf" and "reference_id" in columns:
        selected_id_col = "reference_id"
    elif explicit_tx_col is not None:
        selected_id_col = explicit_tx_col
    elif source_format in ("salmon", "piscem") and name_col is not None:
        selected_id_col = name_col
    elif gene_id_col is not None:
        selected_id_col = gene_id_col
    elif gene_symbol_col is not None:
        selected_id_col = gene_symbol_col
    elif name_col is not None:
        selected_id_col = name_col
    else:
        non_val = [c for c in columns if c != val_col]
        if not non_val:
            raise ValueError(f"No identifier column found in {filepath}")
        selected_id_col = non_val[0]

    if selected_id_col == val_col:
        raise ValueError(
            f"ID column and value column resolved to the same column {val_col!r} in {filepath}"
        )

    is_transcript_table = _looks_transcript_level(
        source_format,
        df,
        selected_id_col,
        explicit_tx_col if id_column is None or selected_id_col == explicit_tx_col else None,
    )
    if require_transcript_rollup and not is_transcript_table:
        raise ValueError(
            f"Transcript-to-gene roll-up for {filepath} requires a transcript-level "
            f"expression table (detected format {source_format!r} was loaded at gene level)."
        )

    required_units = _normalize_required_units(require_unit)
    enforce_non_negative = (
        unit in _NON_NEGATIVE_UNITS
        or (required_units is not None and required_units.issubset(_NON_NEGATIVE_UNITS))
    )

    numeric_values = pd.to_numeric(df[val_col], errors="coerce")

    if is_transcript_table:
        tx_col = (
            selected_id_col
            if (
                id_column is not None
                or explicit_tx_col is None
                or source_format == "stringtie_gtf"
            )
            else explicit_tx_col
        )
        tx_to_gene: dict[str, tuple[str, str]] = {}
        if genome is not None:
            if hasattr(genome, "transcript_to_gene_map"):
                tx_to_gene = genome.transcript_to_gene_map()
            else:
                # Fallback for custom mock genomes without bulk mapping.
                for raw_tid in df[tx_col].tolist():
                    tid_str = str(raw_tid).strip()
                    if not tid_str:
                        continue
                    norm_tid = normalize_ensembl_id(tid_str, preserve_par_y=True)
                    if norm_tid in tx_to_gene:
                        continue
                    try:
                        tx_obj = genome.transcript_by_id(norm_tid)
                        tx_to_gene[norm_tid] = (
                            normalize_ensembl_id(tx_obj.gene_id, preserve_par_y=True),
                            tx_obj.gene_name or "",
                        )
                    except Exception:
                        pass

        # Sum linear TPM additively per gene (tximport-style).
        # Key by gene_id when non-empty (preserving _PAR_Y), else by symbol.
        totals_by_key: dict[tuple[str, str], float] = {}
        symbol_for_gene_id: dict[str, str] = {}
        unmapped_count = 0
        unmapped_mass = 0.0
        unmapped_examples: list[str] = []

        raw_tx_ids = df[tx_col].tolist()
        raw_gene_ids = (
            df[gene_id_col].tolist()
            if (gene_id_col is not None and gene_id_col != tx_col)
            else None
        )
        raw_symbols = (
            df[gene_symbol_col].tolist()
            if (gene_symbol_col is not None and gene_symbol_col != tx_col)
            else None
        )
        val_list = numeric_values.tolist()

        for i, (raw_tid, val) in enumerate(zip(raw_tx_ids, val_list)):
            tid_str = _clean_text_cell(raw_tid)
            if val is None or not isinstance(val, (int, float)) or not math.isfinite(val):
                continue
            fval = float(val)
            if enforce_non_negative and fval < 0.0:
                continue

            gid = ""
            sym = ""
            if raw_gene_ids is not None:
                raw_g = _clean_text_cell(raw_gene_ids[i])
                if raw_g:
                    gid = normalize_ensembl_id(raw_g, preserve_par_y=True)
            if raw_symbols is not None:
                sym = _clean_text_cell(raw_symbols[i])

            if not gid:
                gencode = parse_gencode_fasta_id(tid_str)
                if gencode is not None:
                    gid = gencode.gene_id
                    if not sym:
                        sym = gencode.gene_name
                elif tx_to_gene:
                    norm_tid = normalize_ensembl_id(tid_str, preserve_par_y=True)
                    mapped = tx_to_gene.get(norm_tid)
                    if mapped is not None:
                        gid, mapped_sym = mapped
                        if not sym:
                            sym = mapped_sym

            if not gid and not sym:
                unmapped_count += 1
                unmapped_mass += fval
                if len(unmapped_examples) < 5:
                    unmapped_examples.append(tid_str or "<blank>")
                continue

            if gid:
                if sym and gid not in symbol_for_gene_id:
                    symbol_for_gene_id[gid] = sym
                key = ("id", gid)
            else:
                key = ("sym", sym)
            totals_by_key[key] = totals_by_key.get(key, 0.0) + fval

        if unmapped_count > 0 and not allow_unmapped:
            examples_str = ", ".join(repr(e) for e in unmapped_examples)
            raise ValueError(
                f"Failed to map {unmapped_count} transcript target(s) in {filepath} "
                f"(examples: {examples_str}; dropped {unit.upper()} mass={unmapped_mass:.4g}). "
                "Provide a matching pyensembl genome, GENCODE pipe-delimited headers, "
                "or explicit gene_id/gene_symbol columns (or pass allow_unmapped=True)."
            )

        out_rows = []
        for (kind, key_val), total in totals_by_key.items():
            if kind == "id":
                out_rows.append((key_val, symbol_for_gene_id.get(key_val, ""), total))
            else:
                out_rows.append(("", key_val, total))
        out_df = pd.DataFrame(out_rows, columns=["gene_id", "gene_symbol", "value"])
        if out_df.empty:
            out_df = pd.DataFrame(
                {
                    "gene_id": pd.Series([], dtype="str"),
                    "gene_symbol": pd.Series([], dtype="str"),
                    "value": pd.Series([], dtype="float64"),
                }
            )
        else:
            out_df["gene_id"] = out_df["gene_id"].astype("str")
            out_df["gene_symbol"] = out_df["gene_symbol"].astype("str")
            out_df["value"] = out_df["value"].astype("float64")
        return GeneExpressionTable(
            df=out_df,
            unit=unit,
            source_format=source_format,
            rolled_up_from_transcripts=True,
            unmapped_transcript_count=unmapped_count,
            unmapped_tpm_mass=unmapped_mass,
            id_column=tx_col,
            value_column=val_col,
        )

    # Gene-level table: preserve rows that have EITHER gene_id OR gene_symbol,
    # keeping _PAR_Y distinct and never coercing numeric-looking IDs.
    if id_column is not None:
        if selected_id_col == gene_symbol_col:
            id_col_use = gene_id_col
            sym_col_use = selected_id_col
        elif selected_id_col == gene_id_col:
            id_col_use = selected_id_col
            sym_col_use = gene_symbol_col
        else:
            # Custom explicit ID column treated as gene_id, with optional companion symbol.
            id_col_use = selected_id_col
            sym_col_use = gene_symbol_col if gene_symbol_col != selected_id_col else None
    else:
        id_col_use = gene_id_col if gene_id_col is not None else (
            selected_id_col if selected_id_col != gene_symbol_col else None
        )
        sym_col_use = gene_symbol_col

    raw_gids = df[id_col_use].tolist() if id_col_use is not None else [""] * len(df)
    raw_syms = df[sym_col_use].tolist() if sym_col_use is not None else [""] * len(df)
    val_list = numeric_values.tolist()

    gene_rows: list[tuple[str, str, float]] = []
    for raw_g, raw_s, val in zip(raw_gids, raw_syms, val_list):
        if val is None or not isinstance(val, (int, float)) or not math.isfinite(val):
            continue
        fval = float(val)
        if enforce_non_negative and fval < 0.0:
            continue
        cleaned_g = _clean_text_cell(raw_g)
        gid = normalize_ensembl_id(cleaned_g, preserve_par_y=True) if cleaned_g else ""
        sym = _clean_text_cell(raw_s)
        if not gid and not sym:
            continue
        gene_rows.append((gid, sym, fval))

    out_df = pd.DataFrame(gene_rows, columns=["gene_id", "gene_symbol", "value"])
    if out_df.empty:
        out_df = pd.DataFrame(
            {
                "gene_id": pd.Series([], dtype="str"),
                "gene_symbol": pd.Series([], dtype="str"),
                "value": pd.Series([], dtype="float64"),
            }
        )
    else:
        out_df["gene_id"] = out_df["gene_id"].astype("str")
        out_df["gene_symbol"] = out_df["gene_symbol"].astype("str")
        out_df["value"] = out_df["value"].astype("float64")

    return GeneExpressionTable(
        df=out_df,
        unit=unit,
        source_format=source_format,
        rolled_up_from_transcripts=False,
        id_column=selected_id_col,
        value_column=val_col,
    )
