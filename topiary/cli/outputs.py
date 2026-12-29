# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Common commandline arguments for output files
"""


import argparse
import html
import json
import sys
from pathlib import Path

from ..prediction_columns import MODEL_IDENTITY_COLUMNS
from .help import style_table_header
from .targets import initiation_requested


# Six significant digits. A predictor reporting 6.296 was written as
# 6.296000000000002, and an affinity as 11927.161249112096 (#326); the
# digits past the sixth are noise from binary floating point.
_FLOAT_PRECISION = "%.6g"
_SOURCE_ORDER = "_topiary_source_order"
_PREVIEW_ROWS = 20
_PREVIEW_COLUMNS = (
    "peptide", "allele", "kind", "value", "value_unit", "score",
    "percentile_rank", "source_sequence_name",
)

#: Verbose per-variant provenance columns omitted from CLI CSV/HTML rows by
#: default so multi-variant runs do not repeat tens of kilobytes of JSON on
#: every peptide row (#570). Opt in with ``--include-provenance`` (or name the
#: column in ``--subset-output-columns``), or write deduplicated
#: records once with ``--output-provenance PATH``.
PROVENANCE_COLUMNS = ("varcode_candidate_selection", "varcode_orf_annotation", "initiation_assessments")

_CORE_OUTPUT_COLUMNS = (
    "sample_name",
    "peptide",
    "peptide_length",
    "peptide_offset",
    "n_flank",
    "c_flank",
    "source_sequence_name",
    "allele",
    "allele_set",
    "tcr",
    "kind",
    "value",
    "value_unit",
    "score",
    "affinity",
    "percentile_rank",
    "prediction_method_name",
    "predictor_version",
    *MODEL_IDENTITY_COLUMNS,
    "measurement_context",
    "peptide_input",
    "cache_key",
    "prediction_flanks_supplied",
    "prediction_mhc_dependence",
    "prediction_n_flank_limit",
    "prediction_c_flank_limit",
)

_VARIANT_OUTPUT_COLUMNS = (
    "fragment_id",
    "source_type",
    "variant",
    "effect",
    "effect_type",
    "gene",
    "gene_id",
    "transcript_id",
    "transcript_name",
    "gene_expression",
    "transcript_expression",
    "overlaps_target",
    "contains_mutant_residues",
    "wt_peptide",
    "wt_peptide_length",
    "mutation_input",
    "mutation_start_in_peptide",
    "mutation_end_in_peptide",
    "novel_epitope",
)

_WT_OUTPUT_COLUMNS = (
    "wt_value",
    "wt_score",
    "wt_affinity",
    "wt_percentile_rank",
    "wt_prediction_method_name",
    "wt_predictor_version",
)

_SELF_NEAREST_OUTPUT_COLUMNS = (
    "self_nearest_peptide",
    "self_nearest_peptide_length",
    "self_nearest_edit_distance",
    "self_nearest_blosum_distance",
    "self_nearest_gene_id",
    "self_nearest_transcript_id",
    "self_nearest_reference_offset",
    "self_nearest_reference_version",
)

_SELF_NEAREST_PREDICTION_COLUMNS = (
    "self_nearest_value",
    "self_nearest_score",
    "self_nearest_percentile_rank",
)


def _single_character(value):
    """argparse type for --output-csv-sep: pandas writes only one-character separators.

    Checked while parsing, so a bad separator fails before predicting
    rather than after, leaving an empty file behind (#310).
    """
    if len(value) != 1:
        raise argparse.ArgumentTypeError(f"must be a single character, got {value!r}")
    return value


def _format_float(value):
    """Six significant digits, still recognizable as a float.

    ``"%.6g" % 2.0`` is ``"2"``, which pandas reads back as ``int64``, so
    writing the output and reloading it -- replaying a CLI file as a
    prediction cache, say -- would change a measurement column's dtype.
    Keeping the decimal point holds the dtype steady. Values needing an
    exponent already read back as floats.
    """
    text = _FLOAT_PRECISION % value
    return f"{text}.0" if text.lstrip("-").isdigit() else text


def has_explicit_ranking(args) -> bool:
    """Return True when CLI args specify an explicit ranking (``--sort-by`` or ``--selection-policy``)."""
    return bool(
        args is not None
        and (getattr(args, "sort_by", None) or getattr(args, "selection_policy", None))
    )


def _ordered_rows(df, args):
    """Put the rows in the order the output should present them.

    With ``--sort-by`` or ``--selection-policy``, keep the order the ranking
    produced. Without explicit ranking, a protein scan came out alphabetical
    by peptide, so a window at offset 16 preceded one at offset 1 (#326).
    Rows now keep the order their source sequences first appeared and run in
    position order within each one. A peptide list, which has one row per
    source sequence, keeps its input order either way.
    """
    if has_explicit_ranking(args) or df.empty:
        return df
    if not {"source_sequence_name", "peptide_offset"} <= set(df.columns):
        return df
    first_seen = df.groupby("source_sequence_name", sort=False).ngroup()
    return (
        df.assign(**{_SOURCE_ORDER: first_seen})
        .sort_values([_SOURCE_ORDER, "peptide_offset"], kind="mergesort")
        .drop(columns=[_SOURCE_ORDER])
        .reset_index(drop=True)
    )


def _with_output_row(df, args):
    """Number the rows of a sorted result so their order survives re-sorting.

    Only with ``--sort-by``: without one the order is the scan's own
    positions, which ``peptide_offset`` already states.

    ``output_row`` is the row's 1-based position in this file, not a
    per-candidate rank. Sorting on a measurement puts the rows that have
    one first, so a peptide's other kinds sit further down rather than
    beside it; ``rank_candidates`` produces ``candidate_rank`` for a real
    per-candidate ranking.
    """
    if not has_explicit_ranking(args) or df.empty or "output_row" in df.columns:
        return df
    numbered = df.copy()
    numbered.insert(0, "output_row", range(1, len(numbered) + 1))
    return numbered


def _write_html(df, path):
    """Write a standalone page, not a bare ``<table>`` fragment (#18, #326).

    Missing cells are emptied to match the CSV writer, which renders both
    ``None`` and ``NaN`` as an empty cell; ``to_html`` printed the literal
    text ``None`` beside empty strings for the same missing value. Its
    ``na_rep`` does not reach ``None`` in an object column, so the cells
    are replaced here. A cell holding the *string* ``"None"`` is real text
    and is left alone.
    """
    display = df.copy()
    import pandas as pd

    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(
                lambda value: "" if pd.isna(value) else _format_float(value))
    display = display.astype(object).where(display.notna(), "")
    table = display.to_html(index=False)
    Path(path).write_text(
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{html.escape(Path(path).stem)}</title>\n"
        "</head>\n<body>\n"
        f"{table}\n"
        "</body>\n</html>\n",
        encoding="utf-8",
    )


def add_output_args(arg_parser):
    output_group = arg_parser.add_argument_group(
        title="Output & Error Handling",
        description=(
            "How and where to write prediction results, plus error policies. "
            "With no output path, show the first 20 prediction rows as a compact table."
        ),
    )

    output_group.add_argument(
        "--output",
        "--output-csv",
        dest="output_csv",
        default=None,
        metavar="PATH",
        help="Write CSV or TSV (.tsv) predictions. Append .gz to compress "
             "(.csv.gz or .tsv.gz), or use '-' for CSV on stdout.",
    )

    output_group.add_argument(
        "--output-html", default=None, help="Path to output HTML file"
    )

    output_group.add_argument(
        "--output-sep",
        "--output-csv-sep",
        dest="output_csv_sep",
        type=_single_character,
        metavar="CHAR",
        help="Override the separator (one character). Defaults to a tab "
             "for .tsv and .tsv.gz, otherwise a comma.",
    )

    output_group.add_argument(
        "--subset-output-columns", nargs="*",
        help="Columns to include in the table preview and output files",
    )

    output_group.add_argument(
        "--rename-output-column",
        nargs=2,
        action="append",
        help=(
            "Rename original column (first parameter) to new" " name (second parameter)"
        ),
    )

    output_group.add_argument(
        "--print-columns",
        default=False,
        action="store_true",
        help="Print available output columns (or run 'topiary list-columns'; "
             "writes to stderr when CSV uses stdout)",
    )

    output_group.add_argument(
        "--include-provenance",
        default=False,
        action="store_true",
        help="Include varcode_candidate_selection, varcode_orf_annotation and initiation_assessments "
             "in CSV/HTML output rows",
    )

    output_group.add_argument(
        "--output-provenance",
        default=None,
        help="Write deduplicated JSON provenance by variant. Runs with extra ORF "
             "annotations or initiation assessments use fragment IDs.",
    )

    return output_group


def _expression_output_columns(expression_data):
    """Return column names that ``_attach_expression_data`` will join."""
    if not expression_data:
        return []
    columns = []
    for entries in expression_data.values():
        for name_prefix, id_col, expr_df in entries:
            for col in expr_df.columns:
                if col == id_col:
                    continue
                if name_prefix:
                    col_lower = col.lower()
                    new_name = (
                        col_lower
                        if col_lower.startswith(name_prefix)
                        else f"{name_prefix}_{col_lower}"
                    )
                else:
                    new_name = col
                if new_name not in columns:
                    columns.append(new_name)
    return columns


def default_output_columns(args=None, *, include_variant=True, expression_data=None):
    """Return the static list of standard Topiary CLI output columns.

    Parameters
    ----------
    args : argparse.Namespace, optional
        Parsed CLI options. Controls optional columns (``output_row`` when
        ``--sort-by`` is set, ``wt_*`` when ``--predict-wt`` is set,
        verbose provenance when ``--include-provenance`` is set)
        as well as ``--subset-output-columns`` and ``--rename-output-column``.
    include_variant : bool, default True
        Whether to include variant / mutation-effect columns alongside the
        core prediction schema.
    expression_data : dict, optional
        Expression tables loaded by ``expression_data_from_args`` whose
        joined columns should be included.

    Returns
    -------
    list of str
        Ordered output column names.
    """
    columns = []
    if has_explicit_ranking(args):
        columns.append("output_row")
    columns.extend(_CORE_OUTPUT_COLUMNS)
    if include_variant:
        columns.extend(_VARIANT_OUTPUT_COLUMNS)
        if initiation_requested(args):
            columns.extend((
                "initiation_selection_status", "initiation_leading_start", "initiation_access_uncertain",
                "initiation_model_conflict", "initiation_frame_start", "initiation_canonical_output",
                "initiation_leading_noderer", "initiation_leading_titer",
            ))
    if args is not None and getattr(args, "predict_wt", False):
        columns.extend(_WT_OUTPUT_COLUMNS)
    if args is not None and (
        getattr(args, "nearest_self_oncoref", None) is not None
        or getattr(args, "nearest_self_fasta", None)
        or getattr(args, "nearest_self_ensembl", False)
    ):
        columns.extend(_SELF_NEAREST_OUTPUT_COLUMNS)
    if args is not None and getattr(args, "predict_self_nearest", False):
        columns.extend(_SELF_NEAREST_PREDICTION_COLUMNS)
    for col in _expression_output_columns(expression_data):
        if col not in columns:
            columns.append(col)
    if args is not None and (
        getattr(args, "include_provenance", False)
        or any(
            col in PROVENANCE_COLUMNS
            for col in (getattr(args, "subset_output_columns", None) or ())
        )
        or any(
            old in PROVENANCE_COLUMNS
            for old, _ in (getattr(args, "rename_output_column", None) or ())
        )
    ):
        for col in PROVENANCE_COLUMNS:
            if col not in columns:
                columns.append(col)
    if args is None:
        return columns

    all_columns = list(columns)
    subset = getattr(args, "subset_output_columns", None)
    if subset:
        unknown = [c for c in subset if c not in all_columns]
        if unknown:
            raise ValueError(
                f"--subset-output-columns: no column named {', '.join(map(repr, unknown))}; "
                f"available: {', '.join(all_columns)}"
            )
        columns = list(subset)
    renames = getattr(args, "rename_output_column", None)
    if renames:
        for old_name, new_name in renames:
            if old_name not in columns:
                reason = (
                    "--subset-output-columns removed it"
                    if old_name in all_columns
                    else "no such column"
                )
                raise ValueError(
                    f"--rename-output-column: cannot rename {old_name!r}: {reason}; "
                    f"available: {', '.join(map(str, columns))}"
                )
            columns = [new_name if c == old_name else c for c in columns]
    return columns


def validate_output_column_args(
    args,
    *,
    is_variant=False,
    expression_data=None,
    allow_extra_columns=False,
):
    """Fail fast on unknown ``--subset-output-columns`` or ``--rename-output-column``.

    Checked before building MHC predictors so typos fail in milliseconds
    rather than after a full prediction run (#574). When *allow_extra_columns*
    is True (for example, an arbitrary cache table whose extra columns are not
    known statically), only self-consistency between subset and rename flags
    is checked up front; exact column availability is still verified in
    :func:`write_outputs`.
    """
    subset = getattr(args, "subset_output_columns", None)
    renames = getattr(args, "rename_output_column", None)
    if not subset and not renames:
        return
    if not allow_extra_columns:
        default_output_columns(
            args,
            include_variant=is_variant,
            expression_data=expression_data,
        )
        return
    if subset and renames:
        current = list(subset)
        for old_name, new_name in renames:
            if old_name not in current:
                raise ValueError(
                    f"--rename-output-column: cannot rename {old_name!r}: "
                    f"--subset-output-columns removed it; "
                    f"available: {', '.join(map(str, current))}"
                )
            current = [new_name if c == old_name else c for c in current]


def print_default_columns(args):
    """Print the static Topiary output column list for standalone ``--print-columns``."""
    csv_stdout = getattr(args, "output_csv", None) == "-"
    stream = sys.stderr if csv_stdout else sys.stdout
    columns = default_output_columns(args)
    print("Columns:", file=stream)
    for column in columns:
        print("-- %s" % column, file=stream)


def _provenance_key_column(df):
    # A single call can have both a CDS and several additional coding frames.
    if "fragment_id" in df and any(
        name in df and df[name].notna().any() for name in ("varcode_orf_annotation", "initiation_assessments")
    ):
        return "fragment_id"
    for candidate in ("variant", "fragment_id", "source_sequence_name"):
        if candidate in df.columns and df[candidate].notna().any():
            return candidate
    return None


def _write_provenance_sidecar(df, path, provenance_columns):
    """Write deduplicated provenance JSON once per key (#570, #690).

    Identical normalized records under the same key are deduplicated to one
    entry. Conflicting records under the same key — or a missing-key fallback
    row index that collides with a real key — raise ``ValueError`` identifying
    the key and both rows before creating or replacing *path*.
    """
    import pandas as pd

    from ..serialization import normalize_python_types

    key_col = _provenance_key_column(df)
    records = {}
    first_row_for_key = {}
    key_from_fallback = {}
    for row_idx, row in df.iterrows():
        entry = {}
        for col in provenance_columns:
            value = row.get(col)
            if isinstance(value, (dict, list, tuple)) or bool(pd.notna(value)):
                entry[col] = value
        if not entry:
            continue
        normalized_entry = normalize_python_types(entry)
        if key_col is not None and pd.notna(row[key_col]):
            key = str(row[key_col])
            is_fallback = False
        else:
            key = str(row_idx)
            is_fallback = True
        if key in records:
            prev_row = first_row_for_key[key]
            if key_from_fallback[key] != is_fallback:
                raise ValueError(
                    f"Provenance sidecar key collision for {key!r} "
                    f"(rows {prev_row!r} and {row_idx!r}): a {key_col!r} value "
                    f"collides with a fallback row index for a missing {key_col!r}."
                )
            if records[key] != normalized_entry:
                raise ValueError(
                    f"Conflicting provenance records for key {key!r} "
                    f"(rows {prev_row!r} and {row_idx!r})."
                )
            continue
        records[key] = normalized_entry
        first_row_for_key[key] = row_idx
        key_from_fallback[key] = is_fallback
    payload = json.dumps(records, indent=2) + "\n"
    Path(path).write_text(payload, encoding="utf-8")


def _provenance_columns_to_drop(df, args):
    """Return provenance columns to omit from row-level CSV/HTML outputs."""
    present = [c for c in PROVENANCE_COLUMNS if c in df.columns]
    if not present or getattr(args, "include_provenance", False):
        return []
    explicitly_requested = set(getattr(args, "subset_output_columns", None) or ()) | {
        old for old, _ in (getattr(args, "rename_output_column", None) or ())
    }
    return [c for c in present if c not in explicitly_requested]


def write_outputs(
    df, args, print_df_before_filtering=False, print_df_after_filtering=False
):
    """Write exports or a compact preview of an already filtered result.

    Parameters
    ----------
    df : pandas.DataFrame
        Prediction rows in their final filtered and ranked order. An empty
        frame produces no preview rows; explicit exports are still written.
    args : argparse.Namespace
        Options from :func:`add_output_args`. A CSV path of ``'-'`` writes
        all rows to stdout. Without an output path, show up to 20 rows.
        Column selection and renaming apply to both exports and the preview.
    print_df_before_filtering, print_df_after_filtering : bool
        Legacy diagnostic prints before/after output-column selection.
        These go to stderr when stdout carries CSV, to keep it parseable.
    """
    csv_stdout = args.output_csv == "-"
    diagnostic_stream = sys.stderr if csv_stdout else sys.stdout
    if print_df_before_filtering:
        print(df, file=diagnostic_stream)

    df = _with_output_row(_ordered_rows(df, args), args)

    present_provenance = [c for c in PROVENANCE_COLUMNS if c in df.columns]
    provenance_path = getattr(args, "output_provenance", None)
    if provenance_path:
        print("Saving %s..." % provenance_path, file=sys.stderr)
        _write_provenance_sidecar(df, provenance_path, present_provenance)

    drop_provenance = _provenance_columns_to_drop(df, args)
    if drop_provenance:
        df = df.drop(columns=drop_provenance)

    # An unknown column is an error, raised before anything is written: a
    # warning let a typo produce an index-only file and exit 0 (#326).
    all_columns = list(df.columns)
    if args.subset_output_columns:
        unknown = [c for c in args.subset_output_columns if c not in all_columns]
        if unknown:
            raise ValueError(
                f"--subset-output-columns: no column named {', '.join(map(repr, unknown))}; "
                f"available: {', '.join(all_columns)}")
        df = df.loc[:, args.subset_output_columns].copy()

    preview_columns = (
        list(df.columns) if args.subset_output_columns else
        [column for column in _PREVIEW_COLUMNS if column in df.columns]
    )
    if not preview_columns:
        preview_columns = list(df.columns)

    if args.rename_output_column:
        for old_name, new_name in args.rename_output_column:
            if old_name not in df.columns:
                reason = ("--subset-output-columns removed it"
                          if old_name in all_columns else "no such column")
                raise ValueError(
                    f"--rename-output-column: cannot rename {old_name!r}: {reason}; "
                    f"available: {', '.join(map(str, df.columns))}")
            df = df.rename(columns={old_name: new_name})
            preview_columns = [
                new_name if column == old_name else column
                for column in preview_columns
            ]

    if print_df_after_filtering:
        print(df, file=diagnostic_stream)

    if args.print_columns:
        print("Columns:", file=diagnostic_stream)
        for column in df.columns:
            print("-- %s" % column, file=diagnostic_stream)

    # Dicts and lists such as measurement_context would otherwise be written
    # as Python reprs, which only Python can read back. Missing cells stay
    # missing: these outputs carry no topiary encoding declaration.
    from ..io import _encode_json, _json_columns

    json_columns = _json_columns(df)
    if json_columns:
        df = df.copy()
        for column in json_columns:
            df[column] = df[column].map(
                lambda value, column=column: _encode_json(value, column=column)
                if isinstance(value, (dict, list)) else value)

    # Finish file outputs before streaming: a pipe consumer may stop early.
    if args.output_html:
        print("Saving %s..." % args.output_html, file=sys.stderr)
        _write_html(df, args.output_html)

    if args.output_csv:
        from ..io import _format_delimited_header_if_comment_like

        destination = sys.stdout if csv_stdout else args.output_csv
        if not csv_stdout:
            print("Saving %s..." % args.output_csv, file=sys.stderr)
        # index=False: the row number was written under the header "#", so
        # every reader that treats '#' as a comment -- including topiary's
        # own read_csv -- skipped the header and lost a row (#326).
        separator = args.output_csv_sep
        if separator is None:
            separator = "\t" if str(args.output_csv).lower().endswith((".tsv", ".tsv.gz")) else ","
        safe_header = _format_delimited_header_if_comment_like(
            df, sep=separator, index=False
        )
        if safe_header is None:
            df.to_csv(destination, index=False, sep=separator,
                      float_format=_format_float)
        elif csv_stdout:
            sys.stdout.write(safe_header)
            df.to_csv(sys.stdout, index=False, sep=separator,
                      float_format=_format_float, header=False)
        elif str(args.output_csv).lower().endswith(".gz"):
            import gzip

            with gzip.open(args.output_csv, "wt") as stream:
                stream.write(safe_header)
                df.to_csv(stream, index=False, sep=separator,
                          float_format=_format_float, header=False)
        else:
            with open(args.output_csv, "w") as stream:
                stream.write(safe_header)
                df.to_csv(stream, index=False, sep=separator,
                          float_format=_format_float, header=False)

    if not args.output_csv and not args.output_html and len(df):
        preview = df.head(_PREVIEW_ROWS).loc[:, preview_columns].to_string(index=False)
        print(style_table_header(preview, sys.stdout))
        if len(df) > _PREVIEW_ROWS:
            print(
                f"Showing {_PREVIEW_ROWS} of {len(df)} prediction rows "
                f"({len(df) - _PREVIEW_ROWS} omitted). "
                "Use --output-csv PATH or --output-csv - for all rows.",
                file=sys.stderr,
            )
