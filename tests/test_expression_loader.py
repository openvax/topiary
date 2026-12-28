"""Tests for topiary.rna.expression_loader — generic expression data loading."""

import os
import math

import pandas as pd
import pytest

from topiary.rna.expression_loader import (
    detect_format,
    load_expression,
    load_expression_from_spec,
    parse_expression_spec,
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


@pytest.mark.parametrize("contents", ["", "\n\n", "# comment\n\n"])
def test_empty_delimiter_input_is_rejected(tmp_path, contents):
    from topiary.rna.common import infer_delimiter
    path = tmp_path / "empty.csv"
    path.write_text(contents)
    with pytest.raises(ValueError, match="No data lines"):
        infer_delimiter(path)


# ---------------------------------------------------------------------------
# Format detection
# ---------------------------------------------------------------------------


def test_detect_format_salmon():
    assert detect_format(os.path.join(DATA_DIR, "salmon_quant.sf")) == "salmon"


def test_detect_format_kallisto():
    assert detect_format(os.path.join(DATA_DIR, "kallisto_abundance.tsv")) == "kallisto"


def test_detect_format_cufflinks():
    assert detect_format(os.path.join(DATA_DIR, "genes.fpkm_tracking")) == "cufflinks"


def test_detect_format_stringtie_gtf():
    path = os.path.join(DATA_DIR, "B16-StringTie-chr1-subset.gtf")
    if os.path.exists(path):
        assert detect_format(path) == "stringtie_gtf"


def test_detect_format_unknown():
    assert detect_format("random_file.txt") is None


def test_detect_format_reads_header_once(tmp_path, monkeypatch):
    path = tmp_path / "salmon_abundance.tsv"
    path.write_text("Name\tLength\tEffectiveLength\tTPM\tNumReads\nT1\t100\t80\t1.0\t5\n")
    calls = []
    real_read_csv = pd.read_csv

    def counting_read_csv(*args, **kwargs):
        calls.append((args, kwargs))
        return real_read_csv(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", counting_read_csv)
    assert detect_format(str(path)) == "salmon"
    assert len(calls) == 1


def test_detect_format_logs_debug_on_unreadable_file(tmp_path, caplog):
    missing = tmp_path / "does_not_exist.tsv"
    with caplog.at_level("DEBUG", logger="topiary.rna.expression_loader"):
        assert detect_format(str(missing)) is None
    assert any("Could not read TSV header" in record.message for record in caplog.records)


@pytest.mark.parametrize("suffix", [".tsv.gz", ".tsv.xz", ".tsv.zip"])
def test_detect_format_returns_none_on_corrupt_compressed_file(tmp_path, suffix):
    corrupt = tmp_path / f"corrupt{suffix}"
    corrupt.write_bytes(b"not valid compressed payload")
    assert detect_format(str(corrupt)) is None


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def test_load_salmon_defaults():
    df = load_expression(os.path.join(DATA_DIR, "salmon_quant.sf"))
    assert "Name" in df.columns
    assert "TPM" in df.columns
    assert len(df) == 4
    assert df.iloc[0]["TPM"] == 42.5


def test_load_salmon_explicit_columns():
    df = load_expression(
        os.path.join(DATA_DIR, "salmon_quant.sf"),
        id_col="Name",
        val_cols="NumReads",
    )
    assert "NumReads" in df.columns
    assert "TPM" not in df.columns


def test_load_salmon_all_numeric():
    df = load_expression(
        os.path.join(DATA_DIR, "salmon_quant.sf"),
        id_col="Name",
        val_cols="*",
    )
    # Should have all numeric columns except Name
    assert "TPM" in df.columns
    assert "NumReads" in df.columns
    assert "Length" in df.columns


def test_load_kallisto():
    df = load_expression(os.path.join(DATA_DIR, "kallisto_abundance.tsv"))
    assert "target_id" in df.columns
    assert "tpm" in df.columns
    assert len(df) == 3


def test_load_isovar_multi_column():
    """Isovar TSV has many numeric columns per variant."""
    df = load_expression(
        os.path.join(DATA_DIR, "isovar_output.tsv"),
        id_col="variant",
        val_cols="*",
    )
    assert "variant" in df.columns
    assert "num_alt_reads" in df.columns
    assert "fraction_alt_reads" in df.columns
    assert "num_alt_fragments" in df.columns
    assert len(df) == 3


def test_load_isovar_single_column():
    df = load_expression(
        os.path.join(DATA_DIR, "isovar_output.tsv"),
        id_col="variant",
        val_cols="num_alt_reads",
    )
    assert list(df.columns) == ["variant", "num_alt_reads"]


def test_load_missing_column_raises():
    with pytest.raises(ValueError, match="not found"):
        load_expression(
            os.path.join(DATA_DIR, "salmon_quant.sf"),
            id_col="nonexistent",
        )


def test_load_missing_value_column_raises():
    with pytest.raises(ValueError, match="not found"):
        load_expression(
            os.path.join(DATA_DIR, "salmon_quant.sf"),
            id_col="Name",
            val_cols="nonexistent",
        )


# ---------------------------------------------------------------------------
# Spec parsing
# ---------------------------------------------------------------------------


def test_parse_spec_file_only():
    assert parse_expression_spec("quant.sf") == (None, "quant.sf", None, None)


def test_parse_spec_name_and_file():
    assert parse_expression_spec("gene_tpm:quant.sf") == (
        "gene_tpm", "quant.sf", None, None
    )


def test_parse_spec_full():
    assert parse_expression_spec("gene_tpm:quant.sf:Name:TPM") == (
        "gene_tpm", "quant.sf", "Name", "TPM"
    )


def test_parse_spec_file_with_path():
    name, path, id_col, val_col = parse_expression_spec("data/salmon/quant.sf")
    assert name is None
    assert path == "data/salmon/quant.sf"


def test_parse_spec_file_and_id_col():
    name, path, id_col, val_col = parse_expression_spec("quant.sf:Name")
    assert name is None
    assert path == "quant.sf"
    assert id_col == "Name"


# ---------------------------------------------------------------------------
# End-to-end: spec → load
# ---------------------------------------------------------------------------


def test_load_from_spec_salmon():
    spec = os.path.join(DATA_DIR, "salmon_quant.sf")
    name, id_col, df = load_expression_from_spec(spec, default_name="gene")
    assert name == "gene"
    assert id_col == "Name"
    assert "TPM" in df.columns
    assert len(df) == 4


def test_load_from_spec_with_name():
    spec = f"gene_tpm:{os.path.join(DATA_DIR, 'salmon_quant.sf')}:Name:TPM"
    name, id_col, df = load_expression_from_spec(spec)
    assert name == "gene_tpm"
    assert id_col == "Name"
    assert list(df.columns) == ["Name", "TPM"]


def test_load_cufflinks_drops_fail_and_hidata_matching_dataframe_reader():
    from topiary.rna.cufflinks import load_cufflinks_dataframe

    path = os.path.join(DATA_DIR, "genes.fpkm_tracking")
    df = load_expression(path)
    loaded = dict(zip(df["tracking_id"], df["FPKM"]))
    expected_df = load_cufflinks_dataframe(path)
    expected = dict(zip(expected_df["id"], expected_df["fpkm"]))
    assert loaded == expected
    assert "CUFF.6" not in loaded  # FAIL
    assert "CUFF.8" not in loaded  # HIDATA
    assert "CUFF.7" in loaded  # LOWDATA retained by default


def test_load_cufflinks_routes_through_load_cufflinks_dataframe(monkeypatch):
    from topiary.rna import cufflinks

    called = {}
    orig = cufflinks.load_cufflinks_dataframe

    def spy(*args, **kwargs):
        called["args"] = args
        called["kwargs"] = kwargs
        return orig(*args, **kwargs)

    monkeypatch.setattr(cufflinks, "load_cufflinks_dataframe", spy)
    path = os.path.join(DATA_DIR, "genes.fpkm_tracking")
    df = load_expression(path)
    assert called["args"] == (path,)
    assert called["kwargs"] == {"id_column": "tracking_id", "fpkm_column": "FPKM"}
    assert list(df.columns) == ["tracking_id", "FPKM"]


def test_load_gtf_expression_missing_custom_feature_col_raises():
    from topiary.rna.gtf import load_transcript_fpkm_dict_from_gtf

    path = os.path.join(DATA_DIR, "B16-StringTie-chr1-subset.gtf")
    with pytest.raises(ValueError, match="Feature column 'nonexistent_feature' not found"):
        load_transcript_fpkm_dict_from_gtf(
            path, feature_column_name="nonexistent_feature"
        )


def test_load_expression_rejects_duplicate_or_id_value_columns(tmp_path):
    path = tmp_path / "expr.tsv"
    path.write_text("gene_id\tTPM\tFPKM\nENSG1\t10.0\t5.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate value column 'TPM'"):
        load_expression(str(path), id_col="gene_id", val_cols=["TPM", "TPM"])
    with pytest.raises(ValueError, match="cannot be the same as ID column"):
        load_expression(str(path), id_col="gene_id", val_cols=["gene_id"])


def test_load_gtf_expression_wildcard_selects_expression_attributes_not_coordinates_925():
    from topiary.rna import load_gtf_expression

    path = os.path.join(DATA_DIR, "B16-StringTie-chr1-subset.gtf")
    for df in (
        load_gtf_expression(path, val_cols="*"),
        load_expression(path, val_cols="*"),
    ):
        cols = list(df.columns)
        assert cols[0] == "reference_id"
        assert set(cols[1:]) == {"cov", "FPKM", "TPM"}
        for coord_col in ("seqname", "source", "feature", "start", "end", "score", "strand", "frame"):
            assert coord_col not in cols
        assert len(df) == 3
        assert df["TPM"].notna().all()
        assert df["FPKM"].notna().all()
        assert df["cov"].notna().all()
