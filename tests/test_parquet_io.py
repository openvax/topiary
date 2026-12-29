"""Tests for Topiary Parquet I/O and parity with TSV/CSV serialization (#968)."""

from collections import OrderedDict

import pandas as pd
import pyarrow.parquet as pq
import pytest

from topiary import Metadata, TopiaryResult, read_parquet, read_tsv, to_parquet


def test_parquet_tsv_parity_for_flanks_text_json_and_metadata(tmp_path):
    """to_parquet/read_parquet matches to_tsv/read_tsv across flanks, text, JSON, and metadata."""
    df = pd.DataFrame({
        "source_sequence_name": ["001", "NA", "#comment"],
        "peptide": ["SIINFEKL", "GILGFVFTL", "ELAGIGILTV"],
        "peptide_offset": [0, 5, 10],
        "peptide_length": [8, 9, 10],
        "allele": ["HLA-A*02:01", "HLA-A*02:01", "HLA-B*07:02"],
        "kind": ["pMHC_affinity", "pMHC_affinity", "pMHC_affinity"],
        "value": [12.5, 45.0, 250.0],
        "percentile_rank": [0.1, 0.5, 2.0],
        "prediction_method_name": ["mhcflurry", "mhcflurry", "netmhcpan"],
        "predictor_version": ["2.1.1", "2.1.1", "4.1b"],
        "n_flank": ["", "ABC", None],
        "c_flank": [None, "", "XYZ"],
        "measurement_context": [
            {"status": "available", "reads": 4},
            {"status": "available", "reads": 4},
            None,
        ],
        "mixed_col": [{"k": 1}, "literal_text", 7],
    })
    meta = Metadata(
        form="long",
        models=OrderedDict([("mhcflurry", "2.1.1"), ("netmhcpan", "4.1b")]),
        filter_by="affinity <= 500",
        sort_by="affinity.asc()",
        extra=OrderedDict([
            ("dataset", {"schema": "test.v1", "nested": [1, 2, 3]}),
            ("note", "line1\nline2"),
        ]),
    )
    original = TopiaryResult(df, meta)

    tsv_path = tmp_path / "preds.tsv"
    pq_path = tmp_path / "preds.parquet"
    original.to_tsv(tsv_path)
    original.to_parquet(pq_path)

    from_tsv = read_tsv(tsv_path, tag="run1")
    from_pq = read_parquet(pq_path, tag="run1")

    assert list(from_pq.df.columns) == list(from_tsv.df.columns)
    assert from_pq.form == from_tsv.form == "long"
    assert dict(from_pq.models) == dict(from_tsv.models)
    assert from_pq.sources == from_tsv.sources == ["run1"]
    assert from_pq.filter_by_str == from_tsv.filter_by_str == "affinity <= 500"
    assert from_pq.sort_by_str == from_tsv.sort_by_str == "affinity.asc()"
    assert dict(from_pq.extra) == dict(from_tsv.extra)

    # Exact string identifiers and comment-prefixed strings survive untouched.
    assert from_pq.df["source_sequence_name"].tolist() == ["001", "NA", "#comment"]
    assert from_pq.df["source"].tolist() == ["run1", "run1", "run1"]

    # Empty string vs missing flank distinction survives identically across TSV and Parquet.
    assert from_pq.df["n_flank"].iloc[0] == from_tsv.df["n_flank"].iloc[0] == ""
    assert pd.notna(from_pq.df["n_flank"].iloc[0])
    assert from_pq.df["n_flank"].iloc[1] == from_tsv.df["n_flank"].iloc[1] == "ABC"
    assert pd.isna(from_pq.df["n_flank"].iloc[2]) and pd.isna(from_tsv.df["n_flank"].iloc[2])
    assert pd.isna(from_pq.df["c_flank"].iloc[0]) and pd.isna(from_tsv.df["c_flank"].iloc[0])
    assert from_pq.df["c_flank"].iloc[1] == from_tsv.df["c_flank"].iloc[1] == ""
    assert pd.notna(from_pq.df["c_flank"].iloc[1])

    # Structured JSON columns decode cleanly without row aliasing.
    assert from_pq.df["measurement_context"].tolist() == from_tsv.df["measurement_context"].tolist()
    from_pq.df["measurement_context"].iloc[0]["status"] = "mutated"
    assert from_pq.df["measurement_context"].iloc[1]["status"] == "available"
    assert from_pq.df["mixed_col"].tolist() == [{"k": 1}, "literal_text", 7]


def test_parquet_preserves_physical_source_column_and_column_projection(tmp_path):
    """Explicit physical source columns survive, and columns=... projects without reading extra data."""
    df = pd.DataFrame({
        "peptide": ["SIINFEKL", "GILGFVFTL"],
        "allele": ["HLA-A*02:01", "HLA-B*07:02"],
        "value": [10.0, 20.0],
        "source": ["origin.tsv", "origin.tsv"],
        "measurement_context": [{"a": 1}, {"a": 2}],
    })
    pq_path = tmp_path / "renamed.parquet"
    to_parquet(df, pq_path)

    full = read_parquet(pq_path)
    assert full.df["source"].tolist() == ["origin.tsv", "origin.tsv"]

    projected = read_parquet(pq_path, columns=["peptide", "value"])
    assert list(projected.df.columns) == ["peptide", "value"]
    assert projected.df["peptide"].tolist() == ["SIINFEKL", "GILGFVFTL"]

    with pytest.raises(ValueError, match="not found in Parquet file"):
        read_parquet(pq_path, columns=["peptide", "nonexistent_col"])


def test_parquet_large_metadata_uses_zstd_and_round_trips(tmp_path):
    """Large Metadata.extra payloads transparently use Zstd-compressed Arrow metadata."""
    large_blob = {"records": {f"item_{i:04d}": {"seq": "A" * 100, "idx": i} for i in range(600)}}
    df = pd.DataFrame({"peptide": ["SIINFEKL"], "allele": ["HLA-A*02:01"], "value": [15.0]})
    result = TopiaryResult(df, extra={"vaxrank_payload": large_blob})

    pq_path = tmp_path / "large_meta.parquet"
    result.to_parquet(pq_path)

    schema_meta = pq.ParquetFile(pq_path).schema_arrow.metadata
    assert b"topiary_metadata_zstd" in schema_meta
    assert b"topiary_metadata" not in schema_meta

    loaded = read_parquet(pq_path)
    assert loaded.extra["vaxrank_payload"] == large_blob


def test_parquet_empty_frames_wide_model_keys_and_validation(tmp_path):
    """Empty frames, wide topiary_model_keys, and reserved-key/flank validation match TSV rules."""
    empty_path = tmp_path / "empty.parquet"
    TopiaryResult(pd.DataFrame()).to_parquet(empty_path)
    loaded_empty = read_parquet(empty_path)
    assert loaded_empty.df.empty
    assert list(loaded_empty.df.columns) == []

    # Wide frame topiary_model_keys survives round-trip.
    wide_df = pd.DataFrame({
        "peptide": ["SIINFEKL"],
        "allele": ["HLA-A*02:01"],
        "mhcflurry_affinity": [12.0],
    })
    wide_df.attrs["topiary_model_keys"] = {"mhcflurry": ["mhcflurry", ""]}
    wide_path = tmp_path / "wide.parquet"
    TopiaryResult(wide_df, form="wide").to_parquet(wide_path)
    loaded_wide = read_parquet(wide_path)
    assert loaded_wide.extra["topiary_model_keys"] == {"mhcflurry": ["mhcflurry", ""]}

    # Reserved extra key fails before opening output path.
    bad_meta_path = tmp_path / "never_created.parquet"
    with pytest.raises(ValueError, match="reserved"):
        to_parquet(wide_df, bad_meta_path, metadata=Metadata(extra={"source": "bad"}))
    assert not bad_meta_path.exists()

    # Non-string flank cell raises TypeError before opening output path.
    bad_flank_path = tmp_path / "never_created_flank.parquet"
    bad_flank_df = pd.DataFrame({"peptide": ["SIINFEKL"], "n_flank": [123]})
    with pytest.raises(TypeError, match="Flank"):
        to_parquet(bad_flank_df, bad_flank_path)
    assert not bad_flank_path.exists()
