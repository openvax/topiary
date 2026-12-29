"""Tests for topiary.io — read/write with comment-block metadata."""

import numpy as np
import pandas as pd
import pytest

from topiary.io import (
    Metadata,
    _format_comment_block,
    _parse_comment_block,
    read_csv,
    read_tsv,
    to_csv,
    to_tsv,
)
from topiary.wide import to_wide
from topiary import TopiaryResult
from .test_api_consistency import DELIMITED_IO_PATHS


# ---------------------------------------------------------------------------
# Comment block parsing
# ---------------------------------------------------------------------------


class TestParseCommentBlock:
    def test_well_formed(self):
        lines = [
            "#topiary_version=4.11.0\n",
            "#form=long\n",
            "#model:netmhcpan=4.1b\n",
            "#model:mhcflurry=2.1.1\n",
            "peptide\tallele\n",
        ]
        meta, n = _parse_comment_block(lines)
        assert n == 4
        assert meta.topiary_version == "4.11.0"
        assert meta.form == "long"
        assert meta.models == {"netmhcpan": "4.1b", "mhcflurry": "2.1.1"}

    def test_unknown_keys_in_extra(self):
        lines = [
            "#topiary_version=4.11.0\n",
            "#custom_key=custom_value\n",
            "#other_key=other_value\n",
            "peptide\n",
        ]
        meta, n = _parse_comment_block(lines)
        assert n == 3
        assert meta.extra == {"custom_key": "custom_value", "other_key": "other_value"}

    def test_kind_support_legacy_literal_extra(self):
        lines = [
            "#kind_support={'netmhcpan': {'pMHC_affinity': "
            "{'mhc_dependence': 'single_allele', 'mhc_class': 'I'}}}\n",
            "peptide\n",
        ]
        meta, n = _parse_comment_block(lines)
        assert n == 1
        assert meta.extra["kind_support"] == {
            "netmhcpan": {
                "pMHC_affinity": {
                    "mhc_dependence": "single_allele",
                    "mhc_class": "I",
                },
            },
        }

    def test_source_lines(self):
        lines = [
            "#source=patient01.tsv\n",
            "#source=patient02.tsv\n",
            "peptide\n",
        ]
        meta, n = _parse_comment_block(lines)
        assert n == 2
        assert meta.sources == ["patient01.tsv", "patient02.tsv"]

    def test_no_comments(self):
        lines = ["peptide\tallele\n", "SIINFEKL\tHLA-A*02:01\n"]
        meta, n = _parse_comment_block(lines)
        assert n == 0
        assert meta.topiary_version is None
        assert meta.models == {}

    def test_empty_lines(self):
        meta, n = _parse_comment_block([])
        assert n == 0

    def test_malformed_comment_skipped(self):
        lines = [
            "#topiary_version=4.11.0\n",
            "#no-equals-sign\n",
            "#form=wide\n",
            "data\n",
        ]
        meta, n = _parse_comment_block(lines)
        assert n == 3
        assert meta.topiary_version == "4.11.0"
        assert meta.form == "wide"

    def test_model_entries(self):
        lines = [
            "#model:netmhcpan=4.1b\n",
            "#model:mhcflurry=2.1.1\n",
            "#model:netmhcstabpan=1.0\n",
            "data\n",
        ]
        meta, _ = _parse_comment_block(lines)
        assert len(meta.models) == 3
        assert meta.models["netmhcstabpan"] == "1.0"


# ---------------------------------------------------------------------------
# Comment block formatting
# ---------------------------------------------------------------------------


class TestFormatCommentBlock:
    def test_full_metadata(self):
        meta = Metadata(
            topiary_version="4.11.0",
            form="long",
            models={"netmhcpan": "4.1b"},
        )
        block = _format_comment_block(meta)
        assert "#topiary_version=4.11.0" in block
        assert "#form=long" in block
        assert "#model:netmhcpan=4.1b" in block

    def test_empty_metadata(self):
        meta = Metadata()
        block = _format_comment_block(meta)
        assert block == ""

    def test_extra_keys_preserved(self):
        meta = Metadata(extra={"custom_key": "custom_value"})
        block = _format_comment_block(meta)
        assert "#custom_key=custom_value" in block

    def test_structured_extra_roundtrip(self):
        kind_support = {
            "netmhcpan": {
                "pMHC_affinity": {
                    "mhc_dependence": "single_allele",
                    "mhc_class": "I",
                },
            },
        }
        meta = Metadata(extra={"kind_support": kind_support})
        block = _format_comment_block(meta)
        assert "#kind_support=json:" in block

        lines = [line + "\n" for line in block.split("\n")] + ["data\n"]
        parsed, _ = _parse_comment_block(lines)

        assert parsed.extra["kind_support"] == kind_support

    def test_sources_formatted(self):
        meta = Metadata(sources=["patient01.tsv", "patient02.tsv"])
        block = _format_comment_block(meta)
        assert "#source=patient01.tsv" in block
        assert "#source=patient02.tsv" in block

    def test_format_parse_roundtrip(self):
        meta = Metadata(
            topiary_version="4.11.0",
            form="wide",
            models={"netmhcpan": "4.1b", "mhcflurry": "2.1.1"},
            sources=["lens-v1.9.tsv"],
            extra={"custom_key": "custom_value"},
        )
        block = _format_comment_block(meta)
        lines = [line + "\n" for line in block.split("\n")] + ["data\n"]
        parsed, _ = _parse_comment_block(lines)
        assert parsed.topiary_version == meta.topiary_version
        assert parsed.form == meta.form
        assert dict(parsed.models) == dict(meta.models)
        assert parsed.sources == meta.sources
        assert dict(parsed.extra) == dict(meta.extra)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _sample_long_df():
    return pd.DataFrame([
        dict(
            peptide="SIINFEKL", allele="HLA-A*02:01",
            source_sequence_name="prot1",
            peptide_offset=3, peptide_length=8,
            kind="pMHC_affinity", score=0.85, value=120.0,
            percentile_rank=0.5, affinity=120.0,
            prediction_method_name="netmhcpan", predictor_version="4.1b",
        ),
        dict(
            peptide="ELAGIGILT", allele="HLA-A*02:01",
            source_sequence_name="prot1",
            peptide_offset=10, peptide_length=9,
            kind="pMHC_affinity", score=0.3, value=5000.0,
            percentile_rank=15.0, affinity=5000.0,
            prediction_method_name="netmhcpan", predictor_version="4.1b",
        ),
    ])


def _sample_long_df_with_version_state(version_state):
    df = _sample_long_df().iloc[[0]].copy()
    if version_state == "missing":
        return df.drop(columns=["predictor_version"])
    if version_state == "blank":
        df["predictor_version"] = ""
        return df
    if version_state == "na":
        df["predictor_version"] = pd.NA
        return df
    raise ValueError(f"unknown version state: {version_state}")


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("call_style", ["dataframe", "result-function", "result-method"])
@pytest.mark.parametrize("dtype", [object, "string", "category"])
def test_flank_io_formats_preserve_known_empty_and_unknown_context(tmp_path, wide, call_style, dtype):
    values = ["", "AAA", None, pd.NA, np.nan, "NA", "<NA>", r"\N", r"\\tail", r"\<NA>"]
    frame = pd.concat([_sample_long_df().iloc[[0]]] * len(values), ignore_index=True)
    frame["row_id"] = range(len(frame))
    frame["n_flank"] = pd.Series(values, dtype=dtype)
    frame["c_flank"] = pd.Series(values[::-1], dtype=dtype)
    frame.loc[2, "value"] = np.nan
    frame.index = [7] * len(frame)
    original = frame.copy(deep=True)
    results = []
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        result = TopiaryResult(frame, extra={"keep": "annotation"})
        if wide:
            result = result.to_wide()
        before = result.df.copy(deep=True)
        path = tmp_path / ("flanks." + suffix)
        if call_style == "dataframe":
            writer(result.df, path, metadata=result.metadata)
        elif call_style == "result-function":
            writer(result, path)
        else:
            method(result, path)
        pd.testing.assert_frame_equal(result.df, before)
        restored = reader(path, tag="output")
        assert restored.extra["keep"] == "annotation"
        restored_frame = restored.long_df.sort_values("row_id")
        for column in ("n_flank", "c_flank"):
            for expected, actual in zip(frame[column], restored_frame[column]):
                assert pd.isna(actual) if pd.isna(expected) else actual == expected
        assert pd.isna(restored_frame.iloc[2].value)
        assert restored_frame.iloc[0].value == 120.
        results.append(restored_frame.reset_index(drop=True))

        # Reordering/filtering and rewriting must not reuse stale positional
        # restoration data from the original file.
        selected = restored_frame.iloc[[9, 0, 2]].copy()
        rewritten = TopiaryResult(selected, extra=restored.extra)
        second = tmp_path / ("selected." + suffix)
        method(rewritten, second)
        again = reader(second, tag="output").long_df
        assert again.row_id.tolist() == [9, 0, 2]
        assert again.n_flank.iloc[:2].tolist() == [r"\<NA>", ""]
        assert pd.isna(again.n_flank.iloc[2])
    pd.testing.assert_frame_equal(*results)
    pd.testing.assert_frame_equal(frame, original)


def test_flank_io_formats_keep_legacy_blank_cells_unknown(tmp_path):
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        sep = "\t" if suffix == "tsv" else ","
        path = tmp_path / ("legacy-flanks." + suffix)
        path.write_text(sep.join(["peptide", "n_flank", "c_flank"]) + "\n"
                        + sep.join(["SIINFEKL", "", "GGG"]) + "\n")
        restored = reader(path)
        assert pd.isna(restored.df.n_flank.iloc[0])
        assert restored.df.c_flank.iloc[0] == "GGG"


@pytest.mark.parametrize("call_style", ["dataframe", "result-function", "result-method"])
@pytest.mark.parametrize("dtype", [object, "string", "category"])
def test_literal_text_io_formats_preserve_ids_missingness_and_numeric_values(tmp_path, call_style, dtype):
    values = ["001", "NA", "NULL", "", None, pd.NA, "<NA>", r"\<NA>", r"\tail", "1e10"]
    frame = pd.DataFrame({
        "sample_name": pd.Series(values, dtype=dtype),
        "value": [1., 2., np.nan, 4., 5., 6., 7., 8., 9., 10.],
        "row_id": range(len(values)),
    })
    original = frame.copy(deep=True)
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("literal-text." + suffix)
        result = TopiaryResult(frame)
        if call_style == "dataframe":
            writer(frame, path)
        elif call_style == "result-function":
            writer(result, path)
        else:
            method(result, path)
        restored = reader(path)
        for expected, actual in zip(values, restored.df.sample_name):
            assert pd.isna(actual) if pd.isna(expected) else actual == expected
        pd.testing.assert_series_equal(restored.df.value, frame.value)
        pd.testing.assert_series_equal(restored.df.row_id, frame.row_id)
        assert "topiary_text_encoding" not in restored.extra
        # The declaration follows the table being written, not stale metadata.
        selected = restored.df.iloc[[7, 0, 4]].copy()
        second = tmp_path / ("rewritten." + suffix)
        writer(selected, second, metadata=restored.metadata)
        again = reader(second).df
        assert again.sample_name.iloc[:2].tolist() == [r"\<NA>", "001"]
        assert pd.isna(again.sample_name.iloc[2])
        writer(selected.drop(columns="sample_name"), second, metadata=restored.metadata)
        assert "sample_name" not in reader(second).df
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("encoding", [
    "unknown", {"version": "future", "columns": ["sample_name"]},
    {"version": "escaped-v1", "columns": "sample_name"},
    {"version": "escaped-v1", "columns": [1]},
    {"version": "escaped-v1", "columns": ["sample_name", "sample_name"]},
    {"version": "escaped-v1", "columns": ["absent"]},
])
def test_literal_text_io_formats_refuse_malformed_declarations(tmp_path, encoding):
    import json

    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("invalid-text." + suffix)
        path.write_text("#topiary_text_encoding=json:" + json.dumps(encoding) + "\nsample_name\n001\n")
        with pytest.raises(ValueError, match="[Tt]ext encoding"):
            reader(path)


def test_literal_text_io_formats_keep_unmarked_files_under_legacy_inference(tmp_path):
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        sep = "\t" if suffix == "tsv" else ","
        path = tmp_path / ("legacy-text." + suffix)
        path.write_text(sep.join(["sample_name", "sequence"]) + "\n" + sep.join(["001", "NA"]) + "\n")
        restored = reader(path).df
        assert restored.sample_name.iloc[0] == 1
        assert pd.isna(restored.sequence.iloc[0])


# Cells a delimiter, quote, line break or the missing sentinel could corrupt
# if they were written as reprs or unescaped text.
_JSON_CELLS = [
    {"estimate_type": "ml_predicted", "unit": "nM", "analyte": None, "timepoint": 1.5},
    {"detail": {"note": 'a,b\t"c"\nd', "tags": ["x", "<NA>"]}, "count": 3},
    [1, "two", None, {"three": 3.0}],
    {}, [], None, np.nan,
    {"label": "\\<NA>", "unicode": "α-β"},
]


def test_json_io_formats_keep_all_missing_declared_cells(tmp_path):
    for suffix, _, _, reader in DELIMITED_IO_PATHS:
        sep = "\t" if suffix == "tsv" else ","
        path = tmp_path / ("missing-json." + suffix)
        path.write_text(
            '#topiary_json_encoding=json:{"version":"json-v1","columns":["context"]}\n'
            + sep.join(["context", "row"]) + "\n"
            + sep.join(["<NA>", "1"]) + "\n"
            + sep.join(["<NA>", "2"]) + "\n")
        restored = reader(path).df
        assert restored.context.tolist() == [None, None]
        assert restored.row.tolist() == [1, 2]


@pytest.mark.parametrize("call_style", ["dataframe", "result-function", "result-method"])
def test_json_io_formats_round_trip_dicts_lists_and_missing(tmp_path, call_style):
    frame = pd.DataFrame({
        "measurement_context": pd.Series(_JSON_CELLS, dtype=object),
        "value": np.arange(len(_JSON_CELLS), dtype=float),
        "row_id": range(len(_JSON_CELLS)),
    })
    original = frame.copy(deep=True)
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("json-cells." + suffix)
        result = TopiaryResult(frame)
        if call_style == "dataframe":
            writer(frame, path)
        elif call_style == "result-function":
            writer(result, path)
        else:
            method(result, path)
        restored = reader(path)
        for expected, actual in zip(_JSON_CELLS, restored.df.measurement_context):
            if expected is None or expected is np.nan:
                assert actual is None
            else:
                assert type(actual) is type(expected) and actual == expected
        pd.testing.assert_series_equal(restored.df.value, frame.value)
        assert "topiary_json_encoding" not in restored.extra
        # The declaration follows the table being written, not stale metadata.
        selected = restored.df.iloc[[5, 1]].copy()
        second = tmp_path / ("rewritten." + suffix)
        writer(selected, second, metadata=restored.metadata)
        again = reader(second).df
        assert again.measurement_context.iloc[0] is None
        assert again.measurement_context.iloc[1] == _JSON_CELLS[1]
        writer(selected.drop(columns="measurement_context"), second, metadata=restored.metadata)
        assert "topiary_json_encoding" not in second.read_text()
        assert "measurement_context" not in reader(second).df
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize('call_style', ['dataframe', 'result-function', 'result-method'])
def test_json_io_formats_preserve_mixed_structures_and_scalars(tmp_path, call_style):
    cells = [[[7, 8]], '[[7, 8]]', {'count': 0}, [], {}, False, 0, 1.5,
             '', 'NA', '<NA>', 'a,b\t"c"\nd', None, np.nan]
    frame = pd.DataFrame({'source_annotation': pd.Series(cells, dtype=object),
                          'row': range(len(cells))})
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ('mixed.' + suffix)
        result = TopiaryResult(frame)
        if call_style == 'dataframe':
            writer(frame, path)
        elif call_style == 'result-function':
            writer(result, path)
        else:
            method(result, path)
        restored = reader(path)
        for expected, actual in zip(cells, restored.df.source_annotation):
            if expected is None or expected is np.nan:
                assert actual is None
            else:
                assert type(actual) is type(expected) and actual == expected
        assert '"version":"json-v2"' in path.read_text()
        # A subset containing only structured cells uses the older encoding.
        writer(restored.df.iloc[[0, 2]], path, metadata=restored.metadata)
        assert '"version":"json-v1"' in path.read_text()
        assert reader(path).df.source_annotation.tolist() == [cells[0], cells[2]]


@pytest.mark.parametrize('call_style', ['dataframe', 'result-function', 'result-method'])
def test_json_io_formats_preserve_nullable_scalar_annotations(tmp_path, call_style):
    cells = [9, None, 0, np.nan, 1.5, '9', False, True]
    frame = pd.DataFrame({'annotation': pd.Series(cells, dtype=object),
                          'peptide_length': pd.Series([9, None, 0, None, 9, 9, 9, 9], dtype='Int64'),
                          'known': pd.Series([True, None, False, None, True, True, True, True], dtype='boolean'),
                          'numeric_measurement': np.arange(len(cells), dtype=float)})
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ('scalar.' + suffix)
        result = TopiaryResult(frame)
        if call_style == 'dataframe':
            writer(frame, path)
        elif call_style == 'result-function':
            writer(result, path)
        else:
            method(result, path)
        restored = reader(path)
        for expected, actual in zip(cells, restored.df.annotation):
            if expected is None or expected is np.nan:
                assert actual is None
            else:
                assert type(actual) is type(expected) and actual == expected
        pd.testing.assert_series_equal(restored.df.numeric_measurement, frame.numeric_measurement)
        assert restored.df.peptide_length.tolist() == [9, None, 0, None, 9, 9, 9, 9]
        assert type(restored.df.peptide_length.iloc[0]) is int
        assert restored.df.known.tolist() == [True, None, False, None, True, True, True, True]
        # With only integers and missing cells, pandas' converter inference
        # must not turn the JSON integer into a float after decoding.
        method(TopiaryResult(restored.df.iloc[:4]), path)
        values = reader(path).df.annotation.tolist()
        assert values == [9, None, 0, None] and type(values[0]) is int


@pytest.mark.parametrize("encoding,error", [
    ("unknown", "Unsupported JSON encoding"),
    ({"version": "future", "columns": ["context"]}, "Unsupported JSON encoding"),
    ({"version": "json-v1", "columns": "context"}, "JSON encoding columns must be distinct strings"),
    ({"version": "json-v1", "columns": ["context", "context"]}, "JSON encoding columns must be distinct strings"),
    ({"version": "json-v1", "columns": ["absent"]}, "JSON encoding names columns absent"),
])
def test_json_io_formats_refuse_malformed_declarations(tmp_path, encoding, error):
    import json

    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("invalid-json." + suffix)
        path.write_text("#topiary_json_encoding=json:" + json.dumps(encoding) + "\ncontext\n[]\n")
        with pytest.raises(ValueError, match=error):
            reader(path)


@pytest.mark.parametrize("cell", ["{not json", "3", '"text"', "null", ""])
def test_json_io_formats_refuse_cells_that_are_not_dicts_or_lists(tmp_path, cell):
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        sep = "\t" if suffix == "tsv" else ","
        path = tmp_path / ("invalid-cell." + suffix)
        path.write_text('#topiary_json_encoding=json:{"version":"json-v1","columns":["context"]}\n'
                        + sep.join(["context", "row"]) + "\n" + sep.join([cell, "1"]) + "\n")
        with pytest.raises(ValueError, match="Invalid JSON cell"):
            reader(path)


def test_json_io_formats_refuse_a_column_declared_under_both_encodings(tmp_path):
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("both." + suffix)
        path.write_text('#topiary_text_encoding=json:{"version":"escaped-v1","columns":["context"]}\n'
                        '#topiary_json_encoding=json:{"version":"json-v1","columns":["context"]}\n'
                        "context\n[]\n")
        with pytest.raises(ValueError, match="both name the same column"):
            reader(path)


@pytest.mark.parametrize("bad_cell", [{"when": object()}, {"ids": {1, 2}}, [b"bytes"]])
def test_json_io_formats_reject_unrepresentable_cells_before_touching_output(tmp_path, bad_cell):
    frame = pd.DataFrame({"context": pd.Series([{"fine": 1}, bad_cell], dtype=object)})
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("unrepresentable." + suffix)
        path.write_bytes(b"keep original\n")
        for write in (writer, method):
            with pytest.raises(TypeError, match="'context' has a cell JSON cannot represent"):
                write(TopiaryResult(frame), path)
            assert path.read_bytes() == b"keep original\n"


@pytest.mark.parametrize("values", [[], [""], [None], ["", None]])
@pytest.mark.parametrize("column", ["n_flank", "c_flank"])
def test_flank_io_formats_handle_empty_tables_and_single_columns(tmp_path, values, column):
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("minimal." + suffix)
        writer(pd.DataFrame({column: values}), path)
        restored = reader(path).df
        assert len(restored) == len(values)
        for expected, actual in zip(values, restored[column]):
            assert pd.isna(actual) if expected is None else actual == expected


@pytest.mark.parametrize("bad_value", [0, False, [], {}])
def test_flank_io_formats_reject_invalid_context_before_touching_output(tmp_path, bad_value):
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("invalid." + suffix)
        path.write_bytes(b"keep original\n")
        for write in (writer, method):
            with pytest.raises(TypeError, match="Flank cells must be strings or missing"):
                write(TopiaryResult(pd.DataFrame({"n_flank": [bad_value]})), path)
            assert path.read_bytes() == b"keep original\n"


@pytest.mark.parametrize("encoding,cell,error", [
    ("future-version", "AAA", "Unsupported flank encoding"),
    ("escaped-v1", r"\AAA", "Invalid escaped flank cell"),
])
def test_flank_io_formats_refuse_unknown_or_malformed_encodings(tmp_path, encoding, cell, error):
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("invalid-encoding." + suffix)
        path.write_text(f"#topiary_flank_encoding={encoding}\nn_flank\n{cell}\n")
        with pytest.raises(ValueError, match=error):
            reader(path)


def _write_extra_case(writer, method, path, extra, call_style):
    meta = Metadata(extra=extra)
    result = TopiaryResult(_sample_long_df())
    # Exercise late mutation as well as explicit Metadata: construction-time
    # validation alone cannot protect the public mutable extra mapping.
    result.extra.update(extra)
    if call_style == "dataframe":
        writer(result.df, path, metadata=meta)
    elif call_style == "result-function":
        writer(result, path)
    elif call_style == "result-method":
        method(result, path)
    else:
        result.extra.clear()
        writer(result, path, metadata=meta)


@pytest.mark.parametrize("call_style", ["dataframe", "result-function", "result-method", "override"])
@pytest.mark.parametrize("key", [
    "topiary_version", "form", "source", "filter_by", "sort_by", "topiary_flank_encoding", "topiary_text_encoding",
    "model:", "model:netmhcpan",
    " source", "form\t", "", " ", "custom=source", "custom\n#source", "custom\r#form", 1, None,
])
def test_metadata_extra_keys_fail_before_touching_output(tmp_path, key, call_style):
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("predictions." + suffix)
        original = b"existing output must survive\n"
        path.write_bytes(original)
        with pytest.raises(ValueError, match="Metadata.extra key"):
            _write_extra_case(writer, method, path, {key: "custom value"}, call_style)
        assert path.read_bytes() == original
        path.unlink()
        with pytest.raises(ValueError, match="Metadata.extra key"):
            _write_extra_case(writer, method, path, {key: "custom value"}, call_style)
        assert not path.exists()


@pytest.mark.parametrize("call_style", ["dataframe", "result-function", "result-method", "override"])
def test_metadata_extra_formats_preserve_nested_reserved_names(tmp_path, call_style):
    extra = {
        "dataset": {"source": "a" * 64, "form": "source reads", "topiary_version": "producer",
                    "filter_by": {"passed": True, "missing": None}, "sort_by": [3, 1],
                    "model:netmhcpan": {"version": "producer model"}},
        "settings": [False, {"text": "line 1\n#source=still nested data", "threshold": 0.5}],
        # These names are not built-in comment keys and must remain accepted.
        "model": "custom", "models": "custom models", "sources": "custom sources",
        "source_digest": "sha256", "custom:source": "custom namespace",
    }
    frames = []
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("predictions." + suffix)
        _write_extra_case(writer, method, path, extra, call_style)
        restored = reader(path, tag="output")
        assert restored.extra == extra
        assert restored.sources == ["output"]
        assert restored.form == "long"
        assert restored.models == {"netmhcpan": "4.1b"}
        assert restored.filter_by_str is None and restored.sort_by_str is None
        frames.append(restored.df)
    pd.testing.assert_frame_equal(*frames)


class _ExtraText:
    """Exercise the existing fallback for objects without a JSON encoder."""

    def __init__(self, text):
        self.text = text

    def __str__(self):
        return self.text


class _UnprintableExtra:
    def __str__(self):
        raise ValueError("extra has no text representation")


@pytest.mark.parametrize("call_style", ["dataframe", "result-function", "result-method", "override"])
@pytest.mark.parametrize("key,value", [
    ("notes", "note\n#source=unexpected-source"),
    ("notes", "note\r#source=unexpected-source"),
    ("notes", "note\r\n#source=unexpected-source"),
    ("notes", "note\n#topiary_version=wrong\n#form=wide\n#model:netmhcpan=wrong\n"
              "#model:unexpected\n#filter_by=wrong\n#sort_by=wrong\n#injected=wrong"),
    ("notes", "note\nnot-a-comment\nextra,data,row"),
    ("notes", 'json:{"flag":true}'),
    ("notes", "json:[1,true,null]"),
    ("notes", 'json:"literal"'),
    ("notes", "json:true"),
    ("notes", "json:null"),
    ("notes", "json:12.5"),
    ("notes", "json:NaN"),
    ("notes", "json:not-json"),
    ("notes", "json:"),
    ("notes", " leading and trailing \t"),
    ("notes", "\u00a0Unicode whitespace\u00a0"),
    ("notes", "\t \r\n"),
    ("notes", ""),
    ("notes", r"literal\n#source=still-text"),
    ("notes", 'quotes " and \\ and café\n#source=still-text'),
    ("kind_support", '{}'),
    ("kind_support", '{"fixture":{"enabled":true}}'),
    ("kind_support", "{'fixture': {'enabled': True}}"),
    ("kind_support", "unresolved"),
    ("notes", _ExtraText("fallback\n#source=unexpected-source")),
    ("notes", _ExtraText('json:{"flag":true}')),
    ("kind_support", _ExtraText("{'fixture': {'enabled': True}}")),
])
def test_metadata_extra_text_formats_preserve_values_and_builtins(tmp_path, key, value, call_style):
    from topiary import __version__

    frames = []
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("text." + suffix)
        _write_extra_case(writer, method, path, {key: value}, call_style)
        restored = reader(path, tag="output")
        assert restored.extra == {key: str(value)}
        assert type(restored.extra[key]) is str
        assert restored.topiary_version == __version__
        assert restored.sources == ["output"]
        assert restored.form == "long"
        assert restored.models == {"netmhcpan": "4.1b"}
        assert restored.filter_by_str is None and restored.sort_by_str is None
        pd.testing.assert_frame_equal(restored.df.drop(columns="source"), _sample_long_df())
        frames.append(restored.df)
        # Rewriting must not add another marker or decode the literal twice.
        second = tmp_path / ("second." + suffix)
        method(restored, second)
        repeated = reader(second, tag="output")
        assert repeated.metadata == restored.metadata
        pd.testing.assert_frame_equal(repeated.df, restored.df)
    pd.testing.assert_frame_equal(*frames)


@pytest.mark.parametrize("call_style", ["dataframe", "result-function", "result-method", "override"])
def test_metadata_extra_text_conversion_failure_preserves_output(tmp_path, call_style):
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("failed." + suffix)
        for existing in (False, True):
            if existing:
                path.write_bytes(b"keep original output\n")
            with pytest.raises(ValueError, match="extra has no text representation"):
                _write_extra_case(writer, method, path, {"notes": _UnprintableExtra()}, call_style)
            if existing:
                assert path.read_bytes() == b"keep original output\n"
            else:
                assert not path.exists()


def test_legacy_comment_metadata_keeps_builtins_and_custom_values(tmp_path):
    comments = (
        "#topiary_version=4.11.0\n#form=long\n#source=input.tsv\n"
        "#model:fixture=1\n#model:unversioned\n"
        "#filter_by=review_score <= 20\n#sort_by=review_score\n"
        "#patient=PT01\n#settings=json:{\"source\":\"dataset\",\"enabled\":true}\n"
        "#kind_support={'fixture': {'custom': {'mhc_dependence': 'independent'}}}\n"
    )
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("legacy." + suffix)
        separator = "\t" if suffix == "tsv" else ","
        path.write_text(comments + separator.join(["peptide", "kind", "value"]) + "\n"
                        + separator.join(["SIINFEKL", "custom", "1"]) + "\n")
        restored = reader(path, tag="legacy")
        assert restored.topiary_version == "4.11.0"
        assert restored.form == "long"
        assert restored.sources == ["input.tsv", "legacy"]
        assert restored.models == {"fixture": "1", "unversioned": ""}
        assert restored.filter_by_str == "review_score <= 20"
        assert restored.sort_by_str == "review_score"
        assert restored.extra == {
            "patient": "PT01", "settings": {"source": "dataset", "enabled": True},
            "kind_support": {"fixture": {"custom": {"mhc_dependence": "independent"}}},
        }


# ---------------------------------------------------------------------------
# Read/write round-trip tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("form", ["long", "wide"])
def test_binary_floats_round_trip_exactly_through_both_writers(tmp_path, form):
    from .test_candidate_tables import source

    boundary = 0.12345678901234567
    values = [boundary, np.nextafter(boundary, np.inf)]
    result = source(values=values, review_score=values, score=values)
    if form == "wide":
        result = result.to_wide()
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        for write in (writer, method):
            path = tmp_path / ("precise." + suffix)
            write(result, path)
            restored = reader(path).to_long().df.set_index("peptide")
            for column in ("value", "score", "review_score"):
                actual = restored.loc[["SIINFEKL", "GILGFVFTL"], column].tolist()
                assert [x.hex() for x in actual] == [x.hex() for x in values]
                assert [x <= boundary for x in actual] == [True, False]


class TestReadWriteTSV:
    def test_long_form_roundtrip(self, tmp_path):
        df = _sample_long_df()
        path = tmp_path / "out.tsv"
        to_tsv(df, path)
        result = read_tsv(path)
        df2, meta = result.df, result.metadata
        assert meta.form == "long"
        assert result.df is result.long_df
        assert "netmhcpan_affinity_value" in result.wide_df.columns
        assert meta.topiary_version is not None
        assert meta.models.get("netmhcpan") == "4.1b"
        assert len(df2) == len(df)
        assert list(df2["peptide"]) == list(df["peptide"])
        assert df2.iloc[0]["value"] == pytest.approx(120.0)

    def test_wide_form_roundtrip(self, tmp_path):
        df = _sample_long_df()
        wide = to_wide(df)
        path = tmp_path / "out.wide.tsv"
        to_tsv(wide, path)
        result = read_tsv(path)
        df2, meta = result.df, result.metadata
        assert meta.form == "wide"
        assert result.df is result.wide_df
        assert "kind" in result.long_df.columns
        assert "netmhcpan_affinity_value" in df2.columns
        assert len(df2) == len(wide)

    def test_metadata_preserved(self, tmp_path):
        df = _sample_long_df()
        meta = Metadata(
            sources=["test_cohort"],
            extra={"patient": "PT01"},
        )
        path = tmp_path / "out.tsv"
        to_tsv(df, path, metadata=meta)
        meta2 = read_tsv(path).metadata
        assert "test_cohort" in meta2.sources
        assert meta2.extra.get("patient") == "PT01"

    @pytest.mark.parametrize("writer,reader", [(to_tsv, read_tsv), (to_csv, read_csv)])
    def test_numpy_scalars_in_structured_metadata(self, tmp_path, writer, reader):
        settings = {"enabled": np.bool_(True), "disabled": np.bool_(False),
                    "limits": [np.int64(2**60 + 1), np.float32(0.5)]}
        meta = Metadata(extra={"settings": settings})
        path = tmp_path / "out.txt"
        writer(_sample_long_df(), path, metadata=meta)
        restored = reader(path).metadata.extra["settings"]
        assert restored == {"enabled": True, "disabled": False, "limits": [2**60 + 1, 0.5]}
        assert restored["enabled"] is True
        assert restored["disabled"] is False
        assert type(restored["limits"][0]) is int
        assert type(restored["limits"][1]) is float
        assert type(settings["enabled"]) is np.bool_

    @pytest.mark.parametrize("writer,reader", [(to_tsv, read_tsv), (to_csv, read_csv)])
    @pytest.mark.parametrize("dtype", [np.datetime64, np.timedelta64])
    @pytest.mark.parametrize("unit", ["s", "ns"])
    @pytest.mark.parametrize("nested", [False, True])
    def test_temporal_metadata_keeps_its_existing_text_format(
        self, tmp_path, writer, reader, dtype, unit, nested,
    ):
        value = dtype(1, unit)
        original = {"value": value} if nested else value
        path = tmp_path / "temporal.txt"
        writer(_sample_long_df(), path, metadata=Metadata(extra={"temporal": original}))
        # Non-JSON metadata has historically used a text representation.
        # Do not introduce a new encoding or silently drop the temporal unit.
        assert reader(path).metadata.extra["temporal"] == str(original)

    def test_model_versions_auto_extracted(self, tmp_path):
        df = _sample_long_df()
        path = tmp_path / "out.tsv"
        to_tsv(df, path)
        meta = read_tsv(path).metadata
        assert meta.models.get("netmhcpan") == "4.1b"

    def test_model_attrs_filtered_to_observed_long_rows(self, tmp_path):
        df = _sample_long_df()
        df.loc[1, "prediction_method_name"] = "mhcflurry"
        df.loc[1, "predictor_version"] = "2.1.1"
        df.attrs["topiary_models"] = {
            "netmhcpan": "4.1b",
            "mhcflurry": "2.1.1",
        }
        filtered = df[df["prediction_method_name"] == "netmhcpan"]

        path = tmp_path / "filtered.tsv"
        to_tsv(filtered, path)
        meta = read_tsv(path).metadata

        assert meta.models == {"netmhcpan": "4.1b"}

    def test_result_metadata_filtered_to_observed_long_rows(self, tmp_path):
        from topiary import TopiaryResult

        df = _sample_long_df()
        df.loc[1, "prediction_method_name"] = "mhcflurry"
        df.loc[1, "predictor_version"] = "2.1.1"
        result = TopiaryResult(
            df,
            models={"netmhcpan": "4.1b", "mhcflurry": "2.1.1"},
        )
        filtered = result[result["prediction_method_name"] == "netmhcpan"]

        path = tmp_path / "filtered_result.tsv"
        to_tsv(filtered, path)
        meta = read_tsv(path).metadata

        assert meta.models == {"netmhcpan": "4.1b"}

    @pytest.mark.parametrize("version_state", ["missing", "blank", "na"])
    @pytest.mark.parametrize(
        "writer,reader,suffix",
        [(to_tsv, read_tsv, "tsv"), (to_csv, read_csv, "csv")],
    )
    def test_dataframe_writer_fills_blank_row_versions_from_attrs(
        self, tmp_path, version_state, writer, reader, suffix,
    ):
        df = _sample_long_df_with_version_state(version_state)
        df.attrs["topiary_models"] = {
            "netmhcpan": "4.1b",
            "old_model": "0.1",
        }

        path = tmp_path / f"attrs.{suffix}"
        writer(df, path)

        meta = reader(path).metadata
        assert meta.models == {"netmhcpan": "4.1b"}

    @pytest.mark.parametrize("version_state", ["missing", "blank", "na"])
    @pytest.mark.parametrize(
        "writer,method_name,reader,suffix",
        [
            (to_tsv, "to_tsv", read_tsv, "tsv"),
            (to_csv, "to_csv", read_csv, "csv"),
        ],
    )
    @pytest.mark.parametrize("call_style", ["function", "method"])
    def test_result_writer_fills_blank_row_versions_from_metadata(
        self, tmp_path, version_state, writer, method_name, reader, suffix,
        call_style,
    ):
        from topiary import TopiaryResult

        df = _sample_long_df_with_version_state(version_state)
        result = TopiaryResult(
            df,
            models={"netmhcpan": "4.1b", "old_model": "0.1"},
        )

        path = tmp_path / f"result.{suffix}"
        if call_style == "function":
            writer(result, path)
        else:
            getattr(result, method_name)(path)

        meta = reader(path).metadata
        assert meta.models == {"netmhcpan": "4.1b"}

    @pytest.mark.parametrize(
        "writer,method_name,reader,suffix",
        [
            (to_tsv, "to_tsv", read_tsv, "tsv"),
            (to_csv, "to_csv", read_csv, "csv"),
        ],
    )
    @pytest.mark.parametrize("call_style", ["function", "method"])
    def test_result_writer_preserves_empty_result_model_metadata(
        self, tmp_path, writer, method_name, reader, suffix, call_style,
    ):
        from topiary import TopiaryResult

        df = _sample_long_df().iloc[0:0].copy()
        result = TopiaryResult(
            df,
            models={"netmhcpan": "4.1b"},
            sources=["empty-run"],
        )

        path = tmp_path / f"empty_result.{suffix}"
        if call_style == "function":
            writer(result, path)
        else:
            getattr(result, method_name)(path)

        reloaded = reader(path)
        assert reloaded.form == "long"
        assert reloaded.models == {"netmhcpan": "4.1b"}
        assert reloaded.sources[:1] == ["empty-run"]
        assert reloaded.long_df.empty
        assert reloaded.wide_df.empty
        assert "peptide" in reloaded.wide_df.columns


class TestReadWriteCSV:
    def test_csv_roundtrip(self, tmp_path):
        df = _sample_long_df()
        path = tmp_path / "out.csv"
        to_csv(df, path)
        result = read_csv(path)
        df2, meta = result.df, result.metadata
        assert meta.form == "long"
        assert result.df is result.long_df
        assert "netmhcpan_affinity_value" in result.wide_df.columns
        assert len(df2) == len(df)
        assert df2.iloc[0]["value"] == pytest.approx(120.0)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_file_without_comments(self, tmp_path):
        path = tmp_path / "plain.tsv"
        df = pd.DataFrame({"peptide": ["SIINFEKL"], "allele": ["A"]})
        df.to_csv(path, sep="\t", index=False)
        result = read_tsv(path)
        df2, meta = result.df, result.metadata
        assert meta.topiary_version is None
        assert meta.models == {}
        assert len(df2) == 1

    def test_empty_df_roundtrip(self, tmp_path):
        df = pd.DataFrame(columns=["peptide", "allele", "kind"])
        path = tmp_path / "empty.tsv"
        to_tsv(df, path)
        result = read_tsv(path)
        df2, meta = result.df, result.metadata
        assert len(df2) == 0
        assert meta.form == "long"

    def test_header_only_file(self, tmp_path):
        path = tmp_path / "header_only.tsv"
        with open(path, "w") as f:
            f.write("#topiary_version=4.11.0\n")
            f.write("#form=long\n")
            f.write("peptide\tallele\tkind\n")
        result = read_tsv(path)
        df, meta = result.df, result.metadata
        assert len(df) == 0
        assert meta.topiary_version == "4.11.0"

    def test_all_metadata_fields(self, tmp_path):
        meta = Metadata(
            topiary_version="4.11.0",
            form="wide",
            models={"netmhcpan": "4.1b", "mhcflurry": "2.1.1"},
            sources=["lens-v1.9.tsv"],
            extra={"patient": "PT01"},
        )
        df = pd.DataFrame({"peptide": ["A"], "netmhcpan_affinity_value": [100]})
        path = tmp_path / "full.tsv"
        to_tsv(df, path, metadata=meta)
        result = read_tsv(path)
        meta2 = result.metadata
        assert meta2.topiary_version == "4.11.0"
        assert meta2.form == "wide"
        assert meta2.models == {"netmhcpan": "4.1b", "mhcflurry": "2.1.1"}
        # The read function appends the filename to sources too
        assert "lens-v1.9.tsv" in meta2.sources
        assert meta2.extra == {"patient": "PT01"}

    def test_pandas_read_csv_with_comment_hash(self, tmp_path):
        """Standard pandas can still read our files (losing metadata)."""
        df = _sample_long_df()
        path = tmp_path / "compat.tsv"
        to_tsv(df, path)
        df2 = pd.read_csv(path, sep="\t", comment="#")
        assert len(df2) == 2
        assert "peptide" in df2.columns

    def test_write_index_false_by_default(self, tmp_path):
        df = _sample_long_df()
        path = tmp_path / "no_idx.tsv"
        to_tsv(df, path)
        with open(path) as f:
            lines = f.readlines()
        # First non-comment line is the header; should not start with ","
        for line in lines:
            if not line.startswith("#"):
                assert not line.startswith(",")
                assert not line.startswith("\t,")
                break


# ---------------------------------------------------------------------------
# Full round-trip integration tests with real predictor
# ---------------------------------------------------------------------------


class TestRoundTripIntegration:
    """End-to-end: predict → to_wide → to_tsv → read_tsv → from_wide → verify."""

    def test_predict_to_wide_tsv_roundtrip(self, tmp_path):
        from mhctools import RandomBindingPredictor
        from topiary import TopiaryPredictor
        from topiary.wide import to_wide, from_wide

        predictor = TopiaryPredictor(
            models=RandomBindingPredictor, alleles=["A0201"],
        )
        long_orig = predictor.predict_from_named_sequences(
            {"prot": "MASIINFEKLGGGLLLAAA"}
        )
        assert len(long_orig) > 0

        # Long → wide
        wide = to_wide(long_orig)
        assert "kind" not in wide.columns

        # Wide → TSV → read back
        path = tmp_path / "roundtrip.wide.tsv"
        to_tsv(wide, path)
        read_result = read_tsv(path)
        wide_read, meta = read_result.df, read_result.metadata
        assert meta.form == "wide"
        assert len(wide_read) == len(wide)

        # Read back → long
        long_back = from_wide(wide_read, metadata=meta)
        assert "kind" in long_back.columns
        assert len(long_back) == len(long_orig)

        # Values round-trip correctly
        orig_values = sorted(long_orig["value"].dropna().tolist())
        back_values = sorted(long_back["value"].dropna().tolist())
        assert orig_values == pytest.approx(back_values)

    def test_predict_long_tsv_roundtrip(self, tmp_path):
        from mhctools import RandomBindingPredictor
        from topiary import TopiaryPredictor

        predictor = TopiaryPredictor(
            models=RandomBindingPredictor, alleles=["A0201"],
        )
        long_orig = predictor.predict_from_named_sequences(
            {"prot": "MASIINFEKLGGGLLLAAA"}
        )

        # Long → TSV → read back
        path = tmp_path / "roundtrip.tsv"
        to_tsv(long_orig, path)
        read_result = read_tsv(path)
        long_read, meta = read_result.df, read_result.metadata
        assert meta.form == "long"
        assert len(long_read) == len(long_orig)
        assert list(long_read["peptide"]) == list(long_orig["peptide"])

    def test_predict_wide_csv_roundtrip(self, tmp_path):
        from mhctools import RandomBindingPredictor
        from topiary import TopiaryPredictor
        from topiary.wide import to_wide, from_wide

        predictor = TopiaryPredictor(
            models=RandomBindingPredictor, alleles=["A0201", "B0702"],
        )
        long_orig = predictor.predict_from_named_sequences(
            {"braf": "MASIINFEKLGGG", "tp53": "MRKKLLQQREEY"}
        )
        wide = to_wide(long_orig)

        path = tmp_path / "roundtrip.wide.csv"
        to_csv(wide, path)
        read_result = read_csv(path)
        wide_read, meta = read_result.df, read_result.metadata
        long_back = from_wide(wide_read, metadata=meta)

        assert set(long_back["kind"].unique()) == set(long_orig["kind"].unique())
        assert len(long_back) == len(long_orig)

    def test_from_wide_to_wide_roundtrip(self, tmp_path):
        """Reverse direction: from_wide then to_wide should be identity."""
        from topiary.wide import to_wide, from_wide

        wide_orig = pd.DataFrame({
            "peptide": ["SIINFEKL", "ELAGIGILT"],
            "allele": ["HLA-A*02:01", "HLA-A*02:01"],
            "source_sequence_name": ["prot1", "prot1"],
            "netmhcpan_affinity_value": [120.0, 5000.0],
            "netmhcpan_affinity_score": [0.85, 0.3],
            "netmhcpan_affinity_rank": [0.5, 15.0],
        })
        long = from_wide(wide_orig)
        wide_back = to_wide(long)

        assert "netmhcpan_affinity_value" in wide_back.columns
        assert len(wide_back) == 2
        vals = sorted(wide_back["netmhcpan_affinity_value"].tolist())
        assert vals == pytest.approx([120.0, 5000.0])

    def test_sample_name_survives_roundtrip(self):
        """sample_name column from mhctools should survive wide/long."""
        from topiary.wide import to_wide, from_wide

        df = pd.DataFrame([
            dict(
                peptide="SIINFEKL", allele="HLA-A*02:01",
                sample_name="patient_01",
                kind="pMHC_affinity", score=0.85, value=120.0,
                percentile_rank=0.5, affinity=120.0,
                prediction_method_name="netmhcpan", predictor_version="4.1b",
            ),
        ])
        wide = to_wide(df)
        assert "sample_name" in wide.columns
        long = from_wide(wide)
        assert "sample_name" in long.columns
        assert long.iloc[0]["sample_name"] == "patient_01"

    def test_model_versions_in_metadata_after_write(self, tmp_path):
        """Model versions auto-extracted on write, available on read."""
        from mhctools import RandomBindingPredictor
        from topiary import TopiaryPredictor

        predictor = TopiaryPredictor(
            models=RandomBindingPredictor, alleles=["A0201"],
        )
        df = predictor.predict_from_named_sequences({"prot": "MASIINFEKLGGG"})
        path = tmp_path / "models.tsv"
        to_tsv(df, path)
        meta = read_tsv(path).metadata
        assert len(meta.models) > 0

    @pytest.mark.parametrize(
        "writer,reader,ext",
        [(to_tsv, read_tsv, ".tsv"), (to_csv, read_csv, ".csv")],
    )
    def test_gzipped_delimited_file_without_gz_suffix(self, tmp_path, writer, reader, ext):
        """Gzipped TSV/CSV files are detected by magic bytes even without .gz suffix (#641)."""
        df = _sample_long_df()
        gz_path = tmp_path / f"source{ext}.gz"
        writer(df, gz_path)
        renamed = tmp_path / f"renamed_without_gz{ext}"
        renamed.write_bytes(gz_path.read_bytes())

        result = reader(renamed)
        assert len(result.df) == len(df)
        assert result.metadata.form == "long"
        assert result.df.iloc[0]["value"] == pytest.approx(120.0)


@pytest.mark.parametrize(
    "expr",
    [
        "score > 0.1\nand rank < 2",
        "score > 0.1\r\n#source=injected\r\nfake_header",
        "score > 0.1\r#sort_by=wrong",
        "score > 0.1\u2028and rank < 2",
        "  score > 0.1  ",
        'json:"literal"',
        "json:not-json",
    ],
)
def test_builtin_multiline_and_ambiguous_metadata_roundtrips_cleanly(tmp_path, expr):
    """Built-in string metadata fields preserve newlines and ambiguous text without corrupting tables (#668)."""
    df = pd.DataFrame({"peptide": ["TEST"]})
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / f"report.{suffix}"
        meta = Metadata(
            topiary_version=f"5.126.12\n{expr}",
            form="long",
            filter_by=expr,
            sort_by=f"rank\n{expr}",
            sources=[f"input\n{expr}"],
            models={"netmhcpan": f"4.1b\n{expr}"},
        )
        writer(df, path, metadata=meta)
        restored = reader(path, tag="output")

        assert list(restored.df.columns) == ["peptide", "source"]
        assert len(restored.df) == 1
        assert restored.df.iloc[0]["peptide"] == "TEST"
        assert restored.metadata.filter_by == expr
        assert restored.filter_by_str == expr
        assert restored.metadata.sort_by == f"rank\n{expr}"
        assert restored.sort_by_str == f"rank\n{expr}"
        assert restored.metadata.topiary_version == f"5.126.12\n{expr}"
        assert restored.metadata.sources == [f"input\n{expr}", "output"]
        assert restored.metadata.models == {"netmhcpan": f"4.1b\n{expr}"}

        # Rewriting through TopiaryResult.to_tsv/to_csv must stay idempotent.
        second = tmp_path / f"report2.{suffix}"
        method(restored, second)
        repeated = reader(second, tag="output")
        assert repeated.metadata == restored.metadata
        pd.testing.assert_frame_equal(repeated.df, restored.df)


def test_multiline_filter_by_dsl_result_roundtrips_cleanly(tmp_path):
    """TopiaryResult.filter_by with a multiline DSL string survives TSV and CSV round-trip (#668)."""
    df = pd.DataFrame(
        [
            {
                "source_sequence_name": "P1",
                "peptide_offset": 0,
                "peptide": "SIINFEKL",
                "allele": "HLA-A*02:01",
                "kind": "pMHC_affinity",
                "value": 100.0,
                "score": 0.9,
                "percentile_rank": 0.5,
                "prediction_method_name": "netmhcpan",
                "predictor_version": "4.1b",
            },
            {
                "source_sequence_name": "P2",
                "peptide_offset": 0,
                "peptide": "AAAAAAAA",
                "allele": "HLA-A*02:01",
                "kind": "pMHC_affinity",
                "value": 5000.0,
                "score": 0.1,
                "percentile_rank": 20.0,
                "prediction_method_name": "netmhcpan",
                "predictor_version": "4.1b",
            },
        ]
    )
    multiline_expr = "affinity <= 500\n& affinity.rank <= 2"
    filtered = TopiaryResult(df).filter_by(multiline_expr)
    assert len(filtered) == 1

    for suffix, _writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / f"filtered.{suffix}"
        method(filtered, path)
        restored = reader(path, tag="filtered")
        assert restored.filter_by_str == multiline_expr
        assert len(restored.df) == 1
        assert restored.df.iloc[0]["peptide"] == "SIINFEKL"


@pytest.mark.parametrize(
    "bad_model",
    ["", " ", " netmhcpan", "netmhcpan\t", "net=mhc", "net\n#source=injected", "net\r#form=wide"],
)
def test_metadata_models_invalid_keys_fail_before_touching_output(tmp_path, bad_model):
    """Invalid Metadata.models keys are rejected before opening or truncating output (#668)."""
    df = pd.DataFrame({"peptide": ["TEST"]})
    for suffix, writer, _method, _reader in DELIMITED_IO_PATHS:
        path = tmp_path / f"models.{suffix}"
        original = b"existing output must survive\n"
        path.write_bytes(original)
        with pytest.raises(ValueError, match="Metadata.models key"):
            writer(df, path, metadata=Metadata(models={bad_model: "1.0"}))
        assert path.read_bytes() == original
        path.unlink()
        with pytest.raises(ValueError, match="Metadata.models key"):
            writer(df, path, metadata=Metadata(models={bad_model: "1.0"}))
        assert not path.exists()


def test_delimited_json_memoization_isolates_mutations_and_scalar_types(tmp_path):
    """Memoized JSON encoding/decoding preserves scalar type distinctions and never shares mutable containers (#854)."""
    flat_dict = {"status": "measured", "n_flank_used": 15}
    nested_dict = {"outer": {"items": [1, 2]}, "flag": True}
    flat_list = ["a", "b"]
    df = pd.DataFrame({
        "peptide": ["SIINFEKL", "SLLQHLIGL", "ELAGIGILT", "GILGFVFTL", "NA", "<NA>", "\\x"],
        "n_flank": ["", "<NA>", "\\<NA>", None, "AAA", "BBB", "CCC"],
        "ctx": [
            flat_dict,
            {"status": "measured", "n_flank_used": 15},  # equal flat dict, different id
            {"status": "measured", "n_flank_used": True},  # bool vs int must NOT collide
            {"status": "measured", "n_flank_used": 1.0},  # float vs int must NOT collide
            {"status": "measured", "n_flank_used": -0.0},
            {"status": "measured", "n_flank_used": 0.0},
            None,
        ],
        "nested": [nested_dict, {"outer": {"items": [1, 2]}, "flag": True}, flat_list, ["a", "b"], 1, True, None],
        "nullable_int": pd.Series([1, 2, pd.NA, 4, 5, 6, 7], dtype="Int64"),
        "nullable_bool": pd.Series([True, False, pd.NA, True, False, True, False], dtype="boolean"),
        "cat_text": pd.Categorical(["TP53", "BRAF", None, "<NA>", "\\esc", "NA", "001"]),
        "score": [0.1, 0.2, float("nan"), 0.4, 0.5, 0.6, 0.7],
    })
    orig_snapshot = df.copy(deep=True)

    for suffix in ("tsv", "tsv.gz", "csv"):
        path = tmp_path / f"memo.{suffix}"
        if suffix == "csv":
            to_csv(df, path)
            restored = read_csv(path).df
        else:
            to_tsv(df, path)
            restored = read_tsv(path).df

        # Writing must not mutate caller DataFrame.
        assert list(df["n_flank"].iloc[:2]) == ["", "<NA>"]
        assert orig_snapshot["peptide"].tolist() == df["peptide"].tolist()

        # Scalar types inside equal-looking flat dicts stayed distinct.
        assert restored["ctx"].iloc[0] == {"status": "measured", "n_flank_used": 15}
        assert type(restored["ctx"].iloc[0]["n_flank_used"]) is int
        assert restored["ctx"].iloc[2]["n_flank_used"] is True
        assert type(restored["ctx"].iloc[2]["n_flank_used"]) is bool
        assert type(restored["ctx"].iloc[3]["n_flank_used"]) is float
        assert restored["ctx"].iloc[6] is None

        # Decoded flat dicts, flat lists, and nested dicts are mutation-isolated across rows.
        assert restored["ctx"].iloc[0] is not restored["ctx"].iloc[1]
        restored["ctx"].iloc[0]["status"] = "mutated"
        assert restored["ctx"].iloc[1]["status"] == "measured"

        assert restored["nested"].iloc[0] is not restored["nested"].iloc[1]
        restored["nested"].iloc[0]["outer"]["items"].append(99)
        assert restored["nested"].iloc[1]["outer"]["items"] == [1, 2]

        assert restored["nested"].iloc[2] is not restored["nested"].iloc[3]
        restored["nested"].iloc[2].append("z")
        assert restored["nested"].iloc[3] == ["a", "b"]

        # Mixed scalars and nullable discrete columns preserve exact Python types.
        assert restored["nested"].iloc[4] == 1 and type(restored["nested"].iloc[4]) is int
        assert restored["nested"].iloc[5] is True and type(restored["nested"].iloc[5]) is bool
        assert restored["nullable_int"].iloc[0] == 1 and type(restored["nullable_int"].iloc[0]) is int
        assert restored["nullable_int"].iloc[2] is None
        assert restored["nullable_bool"].iloc[0] is True and restored["nullable_bool"].iloc[2] is None

        # Escaped text, literal NA, leading zeros, and categorical text round-trip identically.
        assert restored["peptide"].iloc[4] == "NA"
        assert restored["peptide"].iloc[5] == "<NA>"
        assert restored["peptide"].iloc[6] == "\\x"
        assert restored["n_flank"].iloc[0] == ""
        assert restored["n_flank"].iloc[1] == "<NA>"
        assert restored["n_flank"].iloc[2] == "\\<NA>"
        assert pd.isna(restored["n_flank"].iloc[3])
        assert restored["cat_text"].iloc[3] == "<NA>"
        assert restored["cat_text"].iloc[4] == "\\esc"
        assert restored["cat_text"].iloc[5] == "NA"
        assert restored["cat_text"].iloc[6] == "001"
        assert pd.isna(restored["cat_text"].iloc[2])
        assert pd.isna(restored["score"].iloc[2])


def test_read_delimited_streams_magic_gzip_and_comment_only_files(tmp_path):
    """Streaming reader handles magic-byte gzip without .gz suffix, blank lines after comments, and comment-only files (#854)."""
    df = pd.DataFrame({"peptide": ["SIINFEKL"], "score": [0.9]})
    gz_path = tmp_path / "compressed.tsv.gz"
    to_tsv(df, gz_path)
    disguised = tmp_path / "compressed_no_ext.tsv"
    disguised.write_bytes(gz_path.read_bytes())
    assert read_tsv(disguised).df["peptide"].tolist() == ["SIINFEKL"]

    comment_only = tmp_path / "comments_only.tsv"
    comment_only.write_text("#topiary_version=6.44.0\n#form=long\n\n  \n")
    empty_res = read_tsv(comment_only)
    assert empty_res.df.empty
    assert empty_res.metadata.topiary_version == "6.44.0"


def test_observed_model_names_preserves_version_qualified_wide_models_897(tmp_path):
    from topiary import TopiaryResult
    from topiary.wide import to_wide

    long_df = pd.DataFrame([
        dict(
            peptide="SIINFEKL", allele="HLA-A*02:01", kind="pMHC_affinity",
            score=0.9, value=50.0, percentile_rank=0.2, affinity=50.0,
            prediction_method_name="netmhcpan", predictor_version="4.1",
        ),
        dict(
            peptide="SIINFEKL", allele="HLA-A*02:01", kind="pMHC_affinity",
            score=0.88, value=55.0, percentile_rank=0.3, affinity=55.0,
            prediction_method_name="netmhcpan", predictor_version="4.1b",
        ),
    ])
    with pytest.warns(UserWarning, match="Multiple predictor versions"):
        wide = to_wide(long_df)
    res = TopiaryResult(wide)
    assert "netmhcpan" in res.models

    path = tmp_path / "multi_version_wide.tsv"
    to_tsv(wide, path)
    reloaded = read_tsv(path)
    assert "netmhcpan" in reloaded.models
    assert reloaded.extra.get("topiary_model_keys") == wide.attrs["topiary_model_keys"]


def test_write_delimited_does_not_mutate_caller_metadata_899(tmp_path):
    meta = Metadata(sources=["s1"])
    wide_df = pd.DataFrame({
        "peptide": ["SIINFEKL"],
        "allele": ["HLA-A*02:01"],
        "netmhcpan_affinity_value": [100.0],
    })
    long_df = _sample_long_df()

    p1 = tmp_path / "w.tsv"
    p2 = tmp_path / "l.tsv"
    to_tsv(wide_df, p1, metadata=meta)
    assert meta.form is None
    assert meta.models == {}
    assert meta.extra == {}

    to_tsv(long_df, p2, metadata=meta)
    assert read_tsv(p1).metadata.form == "wide"
    assert read_tsv(p2).metadata.form == "long"
    assert meta.form is None


def test_encode_text_column_ignores_unused_non_string_categories_900(tmp_path):
    df = pd.DataFrame({
        "peptide": ["SIINFEKL", "GILGFVFTL"],
        "c": pd.Categorical(["a", "b"], categories=["a", "b", 1]),
    })
    path = tmp_path / "cat_unused.tsv"
    to_tsv(df, path)
    reloaded = read_tsv(path).df
    assert reloaded["c"].tolist() == ["a", "b"]


@pytest.mark.parametrize(
    "suffix,writer,reader",
    [
        (".tsv", to_tsv, read_tsv),
        (".csv", to_csv, read_csv),
        (".tsv.gz", to_tsv, read_tsv),
        (".csv.gz", to_csv, read_csv),
    ],
)
def test_first_column_starting_with_hash_round_trips_csv_and_tsv_965(
    tmp_path, suffix, writer, reader
):
    """A first column starting with '#' must not be mistaken for metadata or drop row 0 (#965)."""
    # Exact #965 reproduction: numeric table with first column '#id'
    table = pd.DataFrame({"#id": [10, 20], "count": [2, 3]})
    p = tmp_path / f"counts{suffix}"
    writer(table, p)
    loaded = reader(p).df
    assert list(loaded.columns[:2]) == ["#id", "count"]
    assert loaded["#id"].tolist() == [10, 20]
    assert loaded["count"].tolist() == [2, 3]

    # Single-column table, leading whitespace before '#', and metadata-looking header
    for col_name in ("#only", "  #spaced", "#topiary_version=0.0.0"):
        df_case = pd.DataFrame({col_name: [1, 2], "val": [3, 4]})
        p_case = tmp_path / f"case_{abs(hash(col_name))}{suffix}"
        writer(df_case, p_case)
        res = reader(p_case)
        assert list(res.df.columns[:2]) == [col_name, "val"]
        assert res.df[col_name].tolist() == [1, 2]
        assert res.df["val"].tolist() == [3, 4]
        assert res.topiary_version != "0.0.0"

    # Empty table with '#id' preserves header
    empty = pd.DataFrame({"#id": pd.Series([], dtype="int64"), "count": pd.Series([], dtype="int64")})
    p_empty = tmp_path / f"empty{suffix}"
    writer(empty, p_empty)
    assert list(reader(p_empty).df.columns) == ["#id", "count"]

    # index=True on a table whose first data column starts with '#' (especially TSV leading '\t#id')
    p_idx = tmp_path / f"indexed{suffix}"
    writer(table, p_idx, index=True)
    loaded_idx = reader(p_idx).df
    assert "#id" in loaded_idx.columns
    assert loaded_idx["#id"].tolist() == [10, 20]
    assert loaded_idx["count"].tolist() == [2, 3]


def test_cli_write_outputs_quotes_hash_prefixed_first_column_965(tmp_path):
    """CLI --rename-output-column to '#...' produces a TSV/CSV readable without losing row 0 (#965)."""
    from topiary.cli.args import arg_parser
    from topiary.cli.outputs import write_outputs

    df = pd.DataFrame({
        "peptide": ["SIINFEKL", "GILGFVFTL"],
        "allele": ["HLA-A*02:01", "HLA-A*02:01"],
        "affinity": [15.0, 25.0],
    })
    for suffix, reader in ((".tsv", read_tsv), (".csv", read_csv), (".tsv.gz", read_tsv)):
        out = tmp_path / f"cli_hash{suffix}"
        args = arg_parser.parse_args([
            "--output", str(out),
            "--rename-output-column", "peptide", "#peptide",
        ])
        write_outputs(df, args)
        reloaded = reader(out).df
        assert reloaded["#peptide"].tolist() == ["SIINFEKL", "GILGFVFTL"]
        assert reloaded["affinity"].tolist() == [15.0, 25.0]

