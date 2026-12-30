"""Correctness parity and regression tests for P1 allele, cache, and IO optimizations (#984)."""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
import pytest

from topiary import (
    CachedPredictor,
    canonical_allele_name,
    mhc_dependence,
    parse_allele,
    prediction_mhc_scope,
    read_parquet,
    read_tsv,
    row_mhc_dependence,
    to_parquet,
    to_tsv,
)
from topiary._cached_parsers import _explode_mhcflurry_kinds
from topiary.alleles import AlleleError, log_allele_caveat_once
from topiary.io import _encode_json_column, _models_from_long_rows


@pytest.mark.parametrize(
    "row",
    [
        {"kind": "pMHC_affinity", "allele": "HLA-A*02:01"},
        {"kind": "antigen_processing", "allele": ""},
        {"kind": "pMHC_presentation", "allele": "HLA-A*02:01", "allele_set": "HLA-A*02:01,HLA-B*07:02"},
        {"kind": "pMHC_presentation", "allele": "HLA-A*02:01", "source_prediction_mhc_dependence": "haplotype"},
        {"kind": "pMHC_presentation", "allele": "HLA-A*02:01", "source_prediction_mhc_dependence": "single_allele"},
        {"kind": "custom_unknown_kind", "allele": "HLA-A*02:01"},
        {"kind": "custom_unknown_kind", "allele": ""},
        {"kind": "custom_unknown_kind"},
    ],
)
def test_row_mhc_dependence_matches_dataframe_mhc_dependence(row):
    frame = pd.DataFrame([row])
    expected = mhc_dependence(row["kind"], rows=frame)
    actual = row_mhc_dependence(
        row["kind"],
        allele=row.get("allele"),
        allele_set=row.get("allele_set"),
        source_dependence=row.get("source_prediction_mhc_dependence"),
        has_allele_field="allele" in row,
    )
    assert actual == expected


def test_row_mhc_dependence_validates_invalid_and_warns_missing_allele():
    with pytest.raises(ValueError, match="Unknown source MHC dependence"):
        row_mhc_dependence("pMHC_affinity", source_dependence="bogus_mode")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dep = row_mhc_dependence("pMHC_affinity", allele="", has_allele_field=True)
    assert dep == "single_allele"
    assert any("carry no allele" in str(w.message) for w in caught)


def test_memoized_allele_parsing_and_scope_preserve_caveats_and_errors(caplog):
    log_allele_caveat_once.cache_clear()
    assert canonical_allele_name("A0201") == "HLA-A*02:01"
    assert canonical_allele_name("  HLA-A*02:01  ") == "HLA-A*02:01"
    assert canonical_allele_name("HLA-DQA1*01:01;DQB1*06:02") == "HLA-DQA1*01:01/DQB1*06:02"
    assert parse_allele("H-2-Kb", species="mouse").to_string() == "H2-K*b"

    # Caveat warning must still fire after log_allele_caveat_once.cache_clear()
    # even when the allele parse itself is cached.
    with caplog.at_level(logging.WARNING, logger="topiary.alleles"):
        assert canonical_allele_name("HLA-A*24:02:01:02L") == "HLA-A*24:02:01:02L"
        first_count = len(caplog.records)
        assert first_count >= 1
        log_allele_caveat_once.cache_clear()
        assert canonical_allele_name("HLA-A*24:02:01:02L") == "HLA-A*24:02:01:02L"
        assert len(caplog.records) > first_count

    with pytest.raises(AlleleError):
        canonical_allele_name("not-an-allele")
    with pytest.raises(ValueError, match="species"):
        canonical_allele_name("HLA-A*02:01", species="martian")

    assert prediction_mhc_scope(None, dependence="none") == ("none",)
    assert prediction_mhc_scope("A0201", dependence="single_allele") == ("single_allele", "HLA-A*02:01")
    assert prediction_mhc_scope(
        None, dependence="haplotype", allele_set=["HLA-B*07:02", "A0201"]
    ) == ("haplotype", "HLA-A*02:01", "HLA-B*07:02")
    assert prediction_mhc_scope(
        None, dependence="haplotype", allele_set="HLA-B*07:02,HLA-A*02:01"
    ) == ("haplotype", "HLA-A*02:01", "HLA-B*07:02")


def test_cached_predictor_lookup_and_protein_scan_avoid_full_dict_materialization_and_rescan(monkeypatch):
    rows = [
        {
            "peptide": pep,
            "allele": "HLA-A*02:01",
            "peptide_length": len(pep),
            "kind": "pMHC_affinity",
            "value": 50.0 + idx,
            "affinity": 50.0 + idx,
            "percentile_rank": 0.5,
            "score": 0.8,
            "prediction_method_name": "mock",
            "predictor_version": "1.0",
        }
        for idx, pep in enumerate(["AAASIINFE", "AASIINFEK", "ASIINFEKL", "SIINFEKLA"])
    ]
    cache = CachedPredictor(pd.DataFrame(rows))

    original_to_dict = pd.DataFrame.to_dict

    def forbid_records(self, orient="dict", *args, **kwargs):
        if orient == "records":
            raise AssertionError("CachedPredictor hot path must not call DataFrame.to_dict('records')")
        return original_to_dict(self, orient, *args, **kwargs)

    scan_calls = 0
    orig_scan = cache._scan_cached_occurrences

    def counting_scan(*args, **kwargs):
        nonlocal scan_calls
        scan_calls += 1
        return orig_scan(*args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_dict", forbid_records)
    monkeypatch.setattr(cache, "_scan_cached_occurrences", counting_scan)

    hit = cache._lookup_by_prefix("SIINFEKLA", "HLA-A*02:01", 9)
    assert len(hit) == 1
    assert hit[0]["affinity"] == pytest.approx(53.0)

    peps_df = cache.predict_peptides_dataframe(["SIINFEKLA", "ASIINFEKL"])
    assert set(peps_df["peptide"]) == {"SIINFEKLA", "ASIINFEKL"}

    prot_df = cache.predict_proteins_dataframe({"p1": "AAASIINFEKLA"})
    assert len(prot_df) == 4
    assert scan_calls == 1


def test_cached_predictor_fallback_incremental_index_and_from_directory_single_normalize(tmp_path, monkeypatch):
    seed = pd.DataFrame(
        [
            {
                "peptide": "SIINFEKLA",
                "allele": "HLA-A*02:01",
                "peptide_length": 9,
                "kind": "pMHC_affinity",
                "value": 100.0,
                "affinity": 100.0,
                "percentile_rank": 1.0,
                "score": 0.7,
                "prediction_method_name": "mock",
                "predictor_version": "1.0",
            }
        ]
    )

    class _Fallback:
        alleles = ["HLA-A*02:01"]

        def predict_peptides_dataframe(self, peptides):
            return pd.DataFrame(
                [
                    {
                        "peptide": pep,
                        "allele": "HLA-A*02:01",
                        "peptide_length": len(pep),
                        "kind": "pMHC_affinity",
                        "value": 42.0,
                        "affinity": 42.0,
                        "percentile_rank": 0.4,
                        "score": 0.9,
                        "prediction_method_name": "mock",
                        "predictor_version": "1.0",
                    }
                    for pep in peptides
                ]
            )

    cache = CachedPredictor(seed, fallback=_Fallback())
    monkeypatch.setattr(
        CachedPredictor,
        "_build_index",
        classmethod(lambda cls, df: (_ for _ in ()).throw(AssertionError("Must update index incrementally"))),
    )
    out = cache.predict_peptides_dataframe(["SIINFEKLA", "GILGFVFTL", "ELAGIGILTV"])
    assert set(out["peptide"]) == {"SIINFEKLA", "GILGFVFTL", "ELAGIGILTV"}
    assert cache._lookup_by_prefix("ELAGIGILTV", "HLA-A*02:01", 10)[0]["affinity"] == pytest.approx(42.0)

    # Restore _build_index and verify from_directory normalizes once per shard.
    monkeypatch.undo()
    shard1 = seed.copy()
    shard2 = seed.copy()
    shard2["peptide"] = "GILGFVFTL"
    shard1_path = tmp_path / "shard1.parquet"
    shard2_path = tmp_path / "shard2.parquet"
    to_parquet(shard1, shard1_path)
    to_parquet(shard2, shard2_path)

    normalize_calls = 0
    orig_normalize = CachedPredictor._normalize

    def counting_normalize(df):
        nonlocal normalize_calls
        normalize_calls += 1
        return orig_normalize(df)

    monkeypatch.setattr(CachedPredictor, "_normalize", staticmethod(counting_normalize))
    merged = CachedPredictor.from_directory(tmp_path, pattern="*.parquet")
    assert normalize_calls == 2
    assert set(merged.to_dataframe()["peptide"]) == {"SIINFEKLA", "GILGFVFTL"}


def test_vectorized_explode_mhcflurry_kinds_preserves_order_and_semantics():
    wide = pd.DataFrame(
        [
            {
                "peptide": "SIINFEKLA",
                "allele": "HLA-A*02:01",
                "offset": 3,
                "mhcflurry_affinity": 25.0,
                "mhcflurry_affinity_percentile": 0.2,
                "mhcflurry_presentation_score": 0.9,
                "mhcflurry_presentation_percentile": 0.1,
                "mhcflurry_processing_score": 0.8,
            },
            {
                "peptide": "GILGFVFTL",
                "allele": "HLA-A*02:01",
                "offset": 10,
                "mhcflurry_affinity": 80.0,
                "mhcflurry_affinity_percentile": 0.9,
                "mhcflurry_presentation_score": np.nan,
                "mhcflurry_presentation_percentile": np.nan,
                "mhcflurry_processing_score": 0.4,
            },
        ]
    )
    exploded = _explode_mhcflurry_kinds(wide)
    assert list(exploded["peptide"]) == [
        "SIINFEKLA", "SIINFEKLA", "SIINFEKLA", "GILGFVFTL", "GILGFVFTL"
    ]
    assert list(exploded["kind"]) == [
        "pMHC_affinity", "pMHC_presentation", "antigen_processing",
        "pMHC_affinity", "antigen_processing",
    ]
    assert list(exploded["peptide_offset"]) == [3, 3, 3, 10, 10]
    assert list(exploded["allele"]) == ["HLA-A*02:01", "HLA-A*02:01", "", "HLA-A*02:01", ""]
    assert exploded.loc[0, "value"] == pytest.approx(25.0)
    assert exploded.loc[1, "value"] == pytest.approx(0.9)
    assert exploded.loc[2, "value"] == pytest.approx(0.8)


def test_io_models_metadata_avoids_full_dropna_and_memoizes_flat_lists(tmp_path, monkeypatch):
    df = pd.DataFrame(
        {
            "peptide": ["SIINFEKL", "GILGFVFTL", "ELAGIGILTV"],
            "allele": ["HLA-A*02:01"] * 3,
            "kind": ["pMHC_affinity"] * 3,
            "value": [10.0, 20.0, 30.0],
            "prediction_method_name": ["mhcflurry", "mhcflurry", "netmhcpan"],
            "predictor_version": ["2.2.0", "2.2.0", "4.2c"],
            "target_intervals": [[[3, 4]], [[3, 4]], [[1, 2], [5, 6]]],
        }
    )
    assert dict(_models_from_long_rows(df) or {}) == {
        "mhcflurry": "2.2.0",
        "netmhcpan": "4.2c",
    }

    encoded = _encode_json_column(df["target_intervals"], column="target_intervals", allow_scalar=False)
    assert list(encoded) == ["[[3,4]]", "[[3,4]]", "[[1,2],[5,6]]"]

    orig_dropna = pd.DataFrame.dropna

    def forbid_full_dropna(self, *args, **kwargs):
        raise AssertionError("Table write must not call DataFrame.dropna() on the full frame")

    monkeypatch.setattr(pd.DataFrame, "dropna", forbid_full_dropna)
    tsv_path = tmp_path / "out.tsv"
    pq_path = tmp_path / "out.parquet"
    to_tsv(df, tsv_path)
    to_parquet(df, pq_path)
    monkeypatch.setattr(pd.DataFrame, "dropna", orig_dropna)

    reloaded_tsv = read_tsv(tsv_path)
    reloaded_pq = read_parquet(pq_path)
    assert dict(reloaded_tsv.metadata.models) == {"mhcflurry": "2.2.0", "netmhcpan": "4.2c"}
    assert dict(reloaded_pq.metadata.models) == {"mhcflurry": "2.2.0", "netmhcpan": "4.2c"}
    assert reloaded_tsv.df["target_intervals"].tolist() == [[[3, 4]], [[3, 4]], [[1, 2], [5, 6]]]
    assert reloaded_pq.df["target_intervals"].tolist() == [[[3, 4]], [[3, 4]], [[1, 2], [5, 6]]]
