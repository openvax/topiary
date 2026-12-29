"""Tests for topiary.result — TopiaryResult wrapper and stack_results()."""

import pandas as pd
import pytest

from topiary import (
    TopiaryResult,
    from_wide,
    read_tsv,
    stack_results,
    to_tsv,
    to_wide,
)
from topiary.io import Metadata


def _sample_long_df():
    return pd.DataFrame([
        dict(
            peptide="SIINFEKL", allele="HLA-A*02:01",
            source_sequence_name="prot1",
            kind="pMHC_affinity", score=0.85, value=120.0,
            percentile_rank=0.5, affinity=120.0,
            prediction_method_name="netmhcpan", predictor_version="4.1b",
        ),
        dict(
            peptide="ELAGIGILT", allele="HLA-A*02:01",
            source_sequence_name="prot1",
            kind="pMHC_affinity", score=0.3, value=5000.0,
            percentile_rank=15.0, affinity=5000.0,
            prediction_method_name="netmhcpan", predictor_version="4.1b",
        ),
    ])


# ---------------------------------------------------------------------------
# Construction and properties
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_from_df_only(self):
        df = _sample_long_df()
        r = TopiaryResult(df)
        assert r.form == "long"
        assert len(r) == 2

    def test_with_metadata(self):
        df = _sample_long_df()
        meta = Metadata(
            models={"netmhcpan": "4.1b"},
            sources=["patient01.tsv"],
        )
        r = TopiaryResult(df, meta)
        assert r.models == {"netmhcpan": "4.1b"}
        assert r.sources == ["patient01.tsv"]

    def test_form_autodetected(self):
        wide_df = pd.DataFrame({
            "peptide": ["A"],
            "netmhcpan_affinity_value": [100.0],
        })
        r = TopiaryResult(wide_df)
        assert r.form == "wide"

    def test_explicit_form_preserved(self):
        df = _sample_long_df()
        meta = Metadata(form="long")
        r = TopiaryResult(df, meta)
        assert r.form == "long"


# ---------------------------------------------------------------------------
# DataFrame delegation
# ---------------------------------------------------------------------------


class TestDelegation:
    def test_len(self):
        r = TopiaryResult(_sample_long_df())
        assert len(r) == 2

    def test_columns(self):
        r = TopiaryResult(_sample_long_df())
        assert "peptide" in r.columns

    def test_getitem_column(self):
        r = TopiaryResult(_sample_long_df())
        peptides = r["peptide"]
        assert list(peptides) == ["SIINFEKL", "ELAGIGILT"]

    def test_getitem_returns_series_for_column(self):
        r = TopiaryResult(_sample_long_df())
        assert isinstance(r["peptide"], pd.Series)

    def test_getitem_returns_result_for_multi_column(self):
        r = TopiaryResult(_sample_long_df())
        sub = r[["peptide", "allele"]]
        assert isinstance(sub, TopiaryResult)
        assert list(sub.columns) == ["peptide", "allele"]

    def test_contains(self):
        r = TopiaryResult(_sample_long_df())
        assert "peptide" in r
        assert "nonexistent" not in r

    def test_iter_yields_columns(self):
        r = TopiaryResult(_sample_long_df())
        cols = list(r)
        assert "peptide" in cols

    def test_shape(self):
        r = TopiaryResult(_sample_long_df())
        assert r.shape[0] == 2
        assert r.shape[1] == len(_sample_long_df().columns)

    def test_empty(self):
        r = TopiaryResult(pd.DataFrame())
        assert r.empty

    def test_head(self):
        r = TopiaryResult(_sample_long_df())
        top1 = r.head(1)
        assert isinstance(top1, TopiaryResult)
        assert len(top1) == 1

    def test_iterrows(self):
        r = TopiaryResult(_sample_long_df())
        rows = list(r.iterrows())
        assert len(rows) == 2


# ---------------------------------------------------------------------------
# Form conversion
# ---------------------------------------------------------------------------


class TestFormConversion:
    def test_to_wide(self):
        r = TopiaryResult(_sample_long_df())
        wide = r.to_wide()
        assert wide.form == "wide"
        assert "netmhcpan_affinity_value" in wide.columns
        assert "kind" not in wide.columns

    def test_to_long_from_wide(self):
        r = TopiaryResult(_sample_long_df())
        wide = r.to_wide()
        back = wide.to_long()
        assert back.form == "long"
        assert "kind" in back.columns

    def test_form_conversion_preserves_metadata(self):
        meta = Metadata(
            models={"netmhcpan": "4.1b"},
            sources=["patient01.tsv"],
        )
        r = TopiaryResult(_sample_long_df(), meta)
        wide = r.to_wide()
        assert wide.models == {"netmhcpan": "4.1b"}
        assert wide.sources == ["patient01.tsv"]

    def test_result_exposes_cached_long_and_wide_views(self):
        r = TopiaryResult(_sample_long_df())
        wide_df = r.wide_df

        assert r.form == "long"
        assert r.long_df is r.df
        assert "netmhcpan_affinity_value" in wide_df.columns
        assert r.wide_df is wide_df

        wide = r.to_wide()
        assert wide.form == "wide"
        assert wide.df is wide.wide_df
        assert "kind" in wide.long_df.columns

    def test_to_wide_result_does_not_alias_source_cache(self):
        r = TopiaryResult(_sample_long_df())
        source_wide = r.wide_df

        wide = r.to_wide()
        wide.df.loc[
            wide.df["peptide"] == "SIINFEKL",
            "netmhcpan_affinity_value",
        ] = 999.0

        assert wide.df is not source_wide
        source_row = r.wide_df[r.wide_df["peptide"] == "SIINFEKL"].iloc[0]
        converted_row = wide.wide_df[wide.wide_df["peptide"] == "SIINFEKL"].iloc[0]
        assert source_row["netmhcpan_affinity_value"] == 120.0
        assert converted_row["netmhcpan_affinity_value"] == 999.0

    def test_to_long_result_does_not_alias_source_cache(self):
        wide_source = TopiaryResult(_sample_long_df()).to_wide()
        source_long = wide_source.long_df

        long = wide_source.to_long()
        long.df.loc[long.df["peptide"] == "SIINFEKL", "value"] = 999.0

        assert long.df is not source_long
        source_row = wide_source.long_df[
            wide_source.long_df["peptide"] == "SIINFEKL"
        ].iloc[0]
        converted_row = long.long_df[long.long_df["peptide"] == "SIINFEKL"].iloc[0]
        assert source_row["value"] == 120.0
        assert converted_row["value"] == 999.0

    def test_wide_view_recomputes_after_active_long_mutation(self):
        r = TopiaryResult(_sample_long_df())
        wide_before = r.wide_df

        r.df.loc[0, "value"] = 999.0
        r.df.loc[0, "affinity"] = 999.0
        wide_after = r.wide_df

        assert wide_after is not wide_before
        row = wide_after[wide_after["peptide"] == "SIINFEKL"].iloc[0]
        assert row["netmhcpan_affinity_value"] == 999.0

    def test_long_view_recomputes_after_active_wide_mutation(self):
        r = TopiaryResult(_sample_long_df()).to_wide()
        long_before = r.long_df

        r.df.loc[
            r.df["peptide"] == "SIINFEKL",
            "netmhcpan_affinity_value",
        ] = 999.0
        long_after = r.long_df

        assert long_after is not long_before
        row = long_after[long_after["peptide"] == "SIINFEKL"].iloc[0]
        assert row["value"] == 999.0

    def test_filter_on_wide_result_materializes_long_form(self):
        wide = TopiaryResult(_multi_row_df()).to_wide()

        filtered = wide.filter_by("affinity <= 500")

        assert filtered.form == "long"
        assert "kind" in filtered.columns
        assert len(filtered) < len(wide.long_df)

    def test_top_level_converters_accept_result(self):
        r = TopiaryResult(_sample_long_df())
        wide_df = to_wide(r)
        long_df = from_wide(r.to_wide())

        assert "netmhcpan_affinity_value" in wide_df.columns
        assert "kind" in long_df.columns

    def test_form_assignment_switches_active_view(self):
        r = TopiaryResult(_sample_long_df())

        r.form = "wide"
        assert "netmhcpan_affinity_value" in r.df.columns
        r.form = "long"
        assert "kind" in r.df.columns


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_to_tsv_from_result(self, tmp_path):
        r = TopiaryResult(
            _sample_long_df(),
            Metadata(
                models={"netmhcpan": "4.1b"},
                sources=["test_cohort"],
            ),
        )
        path = tmp_path / "out.tsv"
        r.to_tsv(path)

        r2 = read_tsv(path)
        assert r2.form == "long"
        assert r2.models.get("netmhcpan") == "4.1b"
        assert "test_cohort" in r2.sources

    def test_to_csv_from_result(self, tmp_path):
        r = TopiaryResult(_sample_long_df())
        path = tmp_path / "out.csv"
        r.to_csv(path)
        from topiary import read_csv
        r2 = read_csv(path)
        assert len(r2) == 2

    def test_to_tsv_accepts_bare_df(self, tmp_path):
        """Top-level writers still accept a bare DataFrame."""
        df = _sample_long_df()
        path = tmp_path / "bare.tsv"
        to_tsv(df, path)
        r = read_tsv(path)
        assert len(r) == 2


# ---------------------------------------------------------------------------
# Loader populates source
# ---------------------------------------------------------------------------


class TestLoaderSource:
    def test_source_column_added(self, tmp_path):
        df = _sample_long_df()
        path = tmp_path / "mydata.tsv"
        to_tsv(df, path)
        r = read_tsv(path)
        assert "source" in r.columns
        assert (r["source"] == "mydata.tsv").all()

    def test_tag_overrides_filename(self, tmp_path):
        df = _sample_long_df()
        path = tmp_path / "mydata.tsv"
        to_tsv(df, path)
        r = read_tsv(path, tag="patient01")
        assert (r["source"] == "patient01").all()
        assert "patient01" in r.sources

    def test_source_column_not_overwritten(self, tmp_path):
        df = _sample_long_df()
        df["source"] = "manual_tag"
        path = tmp_path / "mydata.tsv"
        to_tsv(df, path)
        r = read_tsv(path, tag="patient01")
        # Existing source column preserved
        assert (r["source"] == "manual_tag").all()


# ---------------------------------------------------------------------------
# stack_results()
# ---------------------------------------------------------------------------


class TestStackResults:
    def _make_r(self, value, source_tag, model_version="4.1b"):
        df = pd.DataFrame([dict(
            peptide="SIINFEKL", allele="HLA-A*02:01",
            kind="pMHC_affinity", score=0.8, value=value,
            percentile_rank=0.5, affinity=value,
            prediction_method_name="netmhcpan",
            predictor_version=model_version,
            source=source_tag,
        )])
        meta = Metadata(
            form="long",
            models={"netmhcpan": model_version},
            sources=[source_tag],
        )
        return TopiaryResult(df, meta)

    def test_stack_basic(self):
        r1 = self._make_r(100.0, "patient01")
        r2 = self._make_r(200.0, "patient02")
        combined = stack_results([r1, r2])
        assert len(combined) == 2

    @pytest.mark.parametrize("missing", [None, float("nan"), pd.NA])
    @pytest.mark.parametrize("empty", [False, True])
    def test_sparse_stack_preserves_values_schema_and_inputs(
        self, missing, empty,
    ):
        measured = _sample_long_df()
        measured["predictor_version"] = "01.10"
        measured["rna_count"] = pd.Series([1, 2], dtype="Int64")
        measured["unknown_measurement"] = pd.Series([pd.NA, pd.NA], dtype="Float64")
        measured["unknown_count"] = pd.Series([pd.NA, pd.NA], dtype="Int64")
        sparse = measured.iloc[:1].copy()
        sparse["prediction_method_name"] = "unversioned_model"
        sparse["unknown_count"] = float("nan")
        for column in ("value", "affinity", "predictor_version", "rna_count"):
            sparse[column] = missing
        sparse["source_only_annotation"] = missing
        if empty:
            sparse = sparse.iloc[:0]
        originals = [frame.copy(deep=True) for frame in (measured, sparse)]

        for frames in ([measured, sparse], [sparse, measured]):
            stacked = stack_results([TopiaryResult(frame) for frame in frames]).df
            assert len(stacked) == 2 + len(sparse)
            assert stacked.value.dropna().tolist() == [120.0, 5000.0]
            assert stacked.predictor_version.dropna().tolist() == ["01.10", "01.10"]
            assert stacked.rna_count.dropna().tolist() == [1, 2]
            for column in ("value", "predictor_version", "rna_count", "unknown_measurement"):
                assert stacked[column].dtype == measured[column].dtype
            assert stacked.unknown_measurement.isna().all()
            assert stacked.unknown_count.isna().all()
            assert str(stacked.unknown_count.dtype) == "Float64"
            assert stacked.source_only_annotation.isna().all()
            assert list(stacked.columns) == list(dict.fromkeys(
                column for frame in frames for column in frame.columns
            ))
            assert stacked.peptide.tolist() == [
                peptide for frame in frames for peptide in frame.peptide
            ]
        for frame, original in zip((measured, sparse), originals):
            pd.testing.assert_frame_equal(frame, original)

    def test_result_stack_with_convenience(self):
        r1 = self._make_r(100.0, "patient01")
        r2 = self._make_r(200.0, "patient02")
        r3 = self._make_r(300.0, "patient03")

        combined = r1.stack_with([r2, r3])

        assert len(combined) == 3
        assert combined.sources == ["patient01", "patient02", "patient03"]

    def test_stack_sources_merged(self):
        r1 = self._make_r(100.0, "patient01")
        r2 = self._make_r(200.0, "patient02")
        combined = stack_results([r1, r2])
        assert combined.sources == ["patient01", "patient02"]

    def test_stack_preserves_source_column(self):
        r1 = self._make_r(100.0, "patient01")
        r2 = self._make_r(200.0, "patient02")
        combined = stack_results([r1, r2])
        assert set(combined["source"].unique()) == {"patient01", "patient02"}

    def test_stack_models_union(self):
        r1 = self._make_r(100.0, "p1", model_version="4.1b")
        r2 = pd.DataFrame([dict(
            peptide="X", allele="A",
            kind="pMHC_presentation", score=0.5, value=0.5,
            percentile_rank=1.0, affinity=float("nan"),
            prediction_method_name="mhcflurry", predictor_version="2.1.1",
            source="p2",
        )])
        r2 = TopiaryResult(r2, Metadata(form="long", models={"mhcflurry": "2.1.1"}, sources=["p2"]))
        combined = stack_results([r1, r2])
        assert combined.models == {"netmhcpan": "4.1b", "mhcflurry": "2.1.1"}

    def test_stack_version_conflict_warns(self):
        r1 = self._make_r(100.0, "p1", model_version="4.1b")
        r2 = self._make_r(200.0, "p2", model_version="4.2")
        with pytest.warns(UserWarning, match="conflicting versions"):
            stack_results([r1, r2])

    def test_stack_mixed_forms_materializes_long_result(self):
        r_long = self._make_r(100.0, "p1")
        r_wide = self._make_r(200.0, "p2").to_wide()

        combined = stack_results([r_long, r_wide])

        assert combined.form == "long"
        assert "kind" in combined.columns
        assert len(combined) == 2
        assert combined.sources == ["p1", "p2"]

    def test_stack_all_wide_preserves_wide_active_form(self):
        r1 = self._make_r(100.0, "p1").to_wide()
        r2 = self._make_r(200.0, "p2").to_wide()

        combined = stack_results([r1, r2])

        assert combined.form == "wide"
        assert "netmhcpan_affinity_value" in combined.columns
        assert "kind" not in combined.columns

    def test_stack_empty_list(self):
        combined = stack_results([])
        assert isinstance(combined, TopiaryResult)
        assert len(combined) == 0

    def test_stack_single(self):
        r = self._make_r(100.0, "p1")
        combined = stack_results([r])
        assert len(combined) == 1

    def test_stack_requires_topiary_results(self):
        with pytest.raises(TypeError, match="TopiaryResult"):
            stack_results([self._make_r(100.0, "p1").df])

    def test_stack_then_write_roundtrip(self, tmp_path):
        """Stack + write + read preserves sources in comment block."""
        r1 = self._make_r(100.0, "patient01")
        r2 = self._make_r(200.0, "patient02")
        combined = stack_results([r1, r2])

        path = tmp_path / "merged.tsv"
        combined.to_tsv(path)

        r_back = read_tsv(path)
        # Source column survives
        assert set(r_back["source"].unique()) == {"patient01", "patient02"}
        # Metadata sources include both original tags
        for src in ["patient01", "patient02"]:
            assert src in r_back.sources


# ---------------------------------------------------------------------------
# filter_by() method
# ---------------------------------------------------------------------------


def _multi_row_df():
    """Long-form DataFrame with two peptides × two kinds each."""
    rows = []
    for peptide, affinity_val, pres_rank in [
        ("SIINFEKL",  120.0,  0.3),
        ("ELAGIGILT", 5000.0, 15.0),
        ("AAAAAAAA",  300.0,  1.5),
    ]:
        for kind, value, score, rank in [
            ("pMHC_affinity",     affinity_val, 0.8,  0.5),
            ("pMHC_presentation", 0.9,          0.92, pres_rank),
        ]:
            rows.append(dict(
                peptide=peptide,
                allele="HLA-A*02:01",
                source_sequence_name="prot1",
                peptide_offset=0,
                kind=kind,
                score=score,
                value=value,
                percentile_rank=rank,
                affinity=value if kind == "pMHC_affinity" else float("nan"),
                prediction_method_name="netmhcpan",
                predictor_version="4.1b",
            ))
    return pd.DataFrame(rows)


class TestFilterBy:
    def test_string_filter_reduces_rows(self):
        r = TopiaryResult(_multi_row_df())
        n_before = len(r)
        filtered = r.filter_by("affinity <= 500")
        assert len(filtered) < n_before
        assert len(filtered) > 0

    def test_string_filter_records_history(self):
        r = TopiaryResult(_multi_row_df())
        filtered = r.filter_by("affinity <= 500")
        assert filtered.filter_by_str == "affinity <= 500"
        assert filtered.filter_by_ast is not None

    def test_filter_ands_with_existing(self):
        r = TopiaryResult(_multi_row_df())
        r2 = r.filter_by("affinity <= 1000")
        r3 = r2.filter_by("presentation.rank <= 2")
        # ANDed — both clauses in metadata
        assert "affinity <= 1000" in r3.filter_by_str
        assert "presentation.rank <= 2" in r3.filter_by_str
        assert "&" in r3.filter_by_str

    def test_dsl_object_filter(self):
        from topiary import Affinity
        r = TopiaryResult(_multi_row_df())
        filtered = r.filter_by(Affinity <= 500)
        assert len(filtered) < len(r)
        # AST captured
        assert filtered.filter_by_ast is not None
        # String form round-trippable (recognizable DSL syntax)
        assert "affinity" in filtered.filter_by_str.lower()

    def test_dsl_object_and_string_equivalent(self):
        from topiary import Affinity
        df = _multi_row_df()
        a = TopiaryResult(df).filter_by(Affinity <= 500)
        b = TopiaryResult(df).filter_by("affinity <= 500")
        assert len(a) == len(b)

    def test_invalid_type_raises(self):
        r = TopiaryResult(_multi_row_df())
        with pytest.raises(TypeError, match="Expected a DSL expression"):
            r.filter_by(500)

    def test_filter_on_empty_df_is_noop(self):
        df = pd.DataFrame(columns=_multi_row_df().columns)
        r = TopiaryResult(df)
        filtered = r.filter_by("affinity <= 500")
        assert filtered.empty
        # History still recorded
        assert filtered.filter_by_str == "affinity <= 500"

    def test_filter_preserves_other_metadata(self):
        r = TopiaryResult(
            _multi_row_df(),
            models={"netmhcpan": "4.1b"},
            sources=["patient01"],
        )
        filtered = r.filter_by("affinity <= 500")
        assert filtered.models == {"netmhcpan": "4.1b"}
        assert filtered.sources == ["patient01"]

    def test_filter_roundtrip_through_tsv(self, tmp_path):
        r = TopiaryResult(_multi_row_df()).filter_by("affinity <= 500")
        path = tmp_path / "filtered.tsv"
        r.to_tsv(path)
        r_back = read_tsv(path)
        assert r_back.filter_by_str == r.filter_by_str

    def test_filter_returns_new_result(self):
        """filter_by must not mutate the original."""
        r = TopiaryResult(_multi_row_df())
        n_before = len(r)
        _ = r.filter_by("affinity <= 500")
        assert len(r) == n_before
        assert r.filter_by_str is None


# ---------------------------------------------------------------------------
# sort_by() method
# ---------------------------------------------------------------------------


class TestSortBy:
    def test_string_sort_reorders(self):
        r = TopiaryResult(_multi_row_df())
        sorted_r = r.sort_by("affinity.score")
        # Can't easily check exact order without knowing DSL semantics,
        # but the result should have same rows reordered.
        assert len(sorted_r) == len(r)

    def test_string_sort_records_history(self):
        r = TopiaryResult(_multi_row_df())
        sorted_r = r.sort_by("affinity.score")
        assert sorted_r.sort_by_str == "affinity.score"
        assert sorted_r.sort_by_ast is not None

    def test_sort_replaces_history(self):
        r = TopiaryResult(_multi_row_df())
        r2 = r.sort_by("affinity.score")
        r3 = r2.sort_by("presentation.score")
        # sort_by REPLACES, doesn't combine
        assert r3.sort_by_str == "presentation.score"

    def test_dsl_object_sort(self):
        from topiary import Presentation
        r = TopiaryResult(_multi_row_df())
        sorted_r = r.sort_by(Presentation.score)
        assert sorted_r.sort_by_str == "presentation.score"
        assert sorted_r.sort_by_ast is not None

    def test_invalid_type_raises(self):
        r = TopiaryResult(_multi_row_df())
        with pytest.raises(TypeError, match="Expected a DSL expression"):
            r.sort_by(42)

    def test_sort_on_empty_df_is_noop(self):
        df = pd.DataFrame(columns=_multi_row_df().columns)
        r = TopiaryResult(df)
        sorted_r = r.sort_by("affinity.score")
        assert sorted_r.empty
        assert sorted_r.sort_by_str == "affinity.score"

    def test_sort_preserves_other_metadata(self):
        r = TopiaryResult(
            _multi_row_df(),
            models={"netmhcpan": "4.1b"},
            sources=["patient01"],
            filter_by_str="affinity <= 1000",
        )
        sorted_r = r.sort_by("affinity.score")
        assert sorted_r.models == {"netmhcpan": "4.1b"}
        assert sorted_r.sources == ["patient01"]
        assert sorted_r.filter_by_str == "affinity <= 1000"

    def test_sort_roundtrip_through_tsv(self, tmp_path):
        r = TopiaryResult(_multi_row_df()).sort_by("affinity.score")
        path = tmp_path / "sorted.tsv"
        r.to_tsv(path)
        r_back = read_tsv(path)
        assert r_back.sort_by_str == r.sort_by_str

    def test_sort_returns_new_result(self):
        r = TopiaryResult(_multi_row_df())
        _ = r.sort_by("affinity.score")
        assert r.sort_by_str is None


class TestFilterSortComposition:
    def test_filter_then_sort(self):
        r = (
            TopiaryResult(_multi_row_df())
            .filter_by("affinity <= 1000")
            .sort_by("affinity.score")
        )
        assert r.filter_by_str == "affinity <= 1000"
        assert r.sort_by_str == "affinity.score"

    def test_sort_then_filter(self):
        r = (
            TopiaryResult(_multi_row_df())
            .sort_by("affinity.score")
            .filter_by("affinity <= 1000")
        )
        assert r.filter_by_str == "affinity <= 1000"
        assert r.sort_by_str == "affinity.score"


# ---------------------------------------------------------------------------
# stack_results warnings for dropped filter/sort history
# ---------------------------------------------------------------------------


class TestStackHistoryDrop:
    def _make_r(self, value, source_tag, filter_str=None, sort_str=None):
        df = pd.DataFrame([dict(
            peptide="SIINFEKL", allele="HLA-A*02:01",
            kind="pMHC_affinity", score=0.8, value=value,
            percentile_rank=0.5, affinity=value,
            prediction_method_name="netmhcpan",
            predictor_version="4.1b",
            source=source_tag,
        )])
        return TopiaryResult(
            df,
            form="long",
            models={"netmhcpan": "4.1b"},
            sources=[source_tag],
            filter_by_str=filter_str,
            sort_by_str=sort_str,
        )

    def test_matching_filters_preserved_silently(self, recwarn):
        r1 = self._make_r(100, "p1", filter_str="affinity <= 500")
        r2 = self._make_r(200, "p2", filter_str="affinity <= 500")
        combined = stack_results([r1, r2])
        assert combined.filter_by_str == "affinity <= 500"
        # No warning about filter/sort drop
        filter_warnings = [w for w in recwarn.list if "Dropping" in str(w.message)]
        assert not filter_warnings

    def test_differing_filters_warn_and_drop(self):
        r1 = self._make_r(100, "p1", filter_str="affinity <= 500")
        r2 = self._make_r(200, "p2", filter_str="affinity <= 1000")
        with pytest.warns(UserWarning, match="Dropping filter_by metadata"):
            combined = stack_results([r1, r2])
        assert combined.filter_by_str is None

    def test_one_has_filter_one_doesnt_warns(self):
        r1 = self._make_r(100, "p1", filter_str="affinity <= 500")
        r2 = self._make_r(200, "p2", filter_str=None)
        with pytest.warns(UserWarning, match="Dropping filter_by metadata"):
            combined = stack_results([r1, r2])
        assert combined.filter_by_str is None

    def test_differing_sorts_warn_and_drop(self):
        r1 = self._make_r(100, "p1", sort_str="affinity.score")
        r2 = self._make_r(200, "p2", sort_str="presentation.score")
        with pytest.warns(UserWarning, match="Dropping sort_by metadata"):
            combined = stack_results([r1, r2])
        assert combined.sort_by_str is None

    def test_matching_sorts_preserved_silently(self, recwarn):
        r1 = self._make_r(100, "p1", sort_str="affinity.score")
        r2 = self._make_r(200, "p2", sort_str="affinity.score")
        combined = stack_results([r1, r2])
        assert combined.sort_by_str == "affinity.score"
        sort_warnings = [w for w in recwarn.list if "Dropping sort_by" in str(w.message)]
        assert not sort_warnings


# ---------------------------------------------------------------------------
# Real predictor integration
# ---------------------------------------------------------------------------


class TestPredictorIntegration:
    def test_wrap_predictor_output(self):
        from mhctools import RandomBindingPredictor
        from topiary import TopiaryPredictor

        predictor = TopiaryPredictor(
            models=RandomBindingPredictor, alleles=["A0201"],
        )
        df = predictor.predict_from_named_sequences({"prot": "MASIINFEKLGGG"})
        r = TopiaryResult(df)
        assert r.form == "long"
        assert len(r) > 0

        # Can convert, write, read back
        wide = r.to_wide()
        assert wide.form == "wide"


def test_stack_results_deep_merges_kind_support_and_model_keys_896():
    import os
    from topiary.io_pvacseq import read_pvacseq

    data_dir = os.path.join(os.path.dirname(__file__), "data", "pvacseq", "osteosarc")
    r_c1 = read_pvacseq(os.path.join(data_dir, "2025.04.27.mhc_class_i.all_epitopes.tsv"))
    r_c2 = read_pvacseq(os.path.join(data_dir, "2025.04.27.mhc_class_ii.all_epitopes.tsv"))

    stacked = stack_results([r_c1, r_c2])
    ks = stacked.extra["kind_support"]
    # Class I and Class II methods are both retained.
    for method in r_c1.extra["kind_support"]:
        assert method in ks
    for method in r_c2.extra["kind_support"]:
        assert method in ks
    assert ks["pvacseq"]["pMHC_affinity"]["mhc_class"] == "both"

    # Conflicting mhc_dependence raises loudly.
    bad_a = TopiaryResult(
        _sample_long_df(),
        extra={"kind_support": {"m": {"pMHC_affinity": {"mhc_dependence": "single_allele", "mhc_class": "I"}}}},
    )
    bad_b = TopiaryResult(
        _sample_long_df(),
        extra={"kind_support": {"m": {"pMHC_affinity": {"mhc_dependence": "haplotype", "mhc_class": "I"}}}},
    )
    with pytest.raises(ValueError, match="Conflicting mhc_dependence"):
        stack_results([bad_a, bad_b])

    # Stacking wide results with version-qualified columns preserves topiary_model_keys through to_long().
    long_multi = pd.DataFrame([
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
        w1 = TopiaryResult(long_multi).to_wide()
    with pytest.warns(UserWarning, match="Multiple predictor versions"):
        w2 = TopiaryResult(
            long_multi.assign(peptide="GILGFVFTL")
        ).to_wide()
    stacked_wide = stack_results([w1, w2])
    assert stacked_wide.form == "wide"
    assert "topiary_model_keys" in stacked_wide.extra
    assert "topiary_model_keys" in stacked_wide.df.attrs
    back_long = stacked_wide.to_long().df
    assert set(back_long["prediction_method_name"]) == {"netmhcpan"}
    assert set(back_long["predictor_version"]) == {"4.1", "4.1b"}


def test_filter_by_preserves_persisted_filter_by_str_after_read_tsv_898(tmp_path):
    from topiary import read_tsv, to_tsv

    df = _sample_long_df().assign(peptide_offset=0)
    r1 = TopiaryResult(df).filter_by("affinity <= 500")
    assert r1.filter_by_str == "affinity <= 500"
    path = tmp_path / "filtered.tsv"
    to_tsv(r1, path)

    r2 = read_tsv(path)
    assert r2.filter_by_str == "affinity <= 500"
    assert r2.filter_by_ast is None

    r3 = r2.filter_by("affinity.rank <= 1.0")
    assert r3.filter_by_str == "(affinity <= 500) & (affinity.rank <= 1.0)"


def test_converted_view_cache_tracks_inplace_row_order_both_directions_966():
    """In-place sorting preserving index labels must invalidate cached wide_df and long_df (#966)."""
    import warnings

    def _sort_inplace(frame: pd.DataFrame) -> None:
        # Exercise pandas 3.x sort_values(inplace=True) directly (reproducing #966)
        # while suppressing pandas 3.1's Pandas4Warning deprecation notice.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            frame.sort_values("peptide", inplace=True)

    # Long -> wide direction (exact #966 reproduction)
    long_df = pd.DataFrame({
        "peptide": ["B", "A"],
        "allele": ["X", "X"],
        "prediction_method_name": ["demo", "demo"],
        "kind": ["affinity", "affinity"],
        "value": [20.0, 10.0],
    })
    res_long = TopiaryResult(long_df, form="long")
    assert res_long.wide_df["peptide"].tolist() == ["B", "A"]

    _sort_inplace(res_long.df)
    fresh_wide = TopiaryResult(res_long.df.copy(), form="long").wide_df
    assert res_long.wide_df["peptide"].tolist() == fresh_wide["peptide"].tolist() == ["A", "B"]

    # Wide -> long direction
    wide_df = pd.DataFrame({
        "peptide": ["B", "A"],
        "allele": ["X", "X"],
        "demo_affinity_value": [20.0, 10.0],
    })
    res_wide = TopiaryResult(wide_df, form="wide")
    assert res_wide.long_df["peptide"].tolist() == ["B", "A"]

    _sort_inplace(res_wide.df)
    fresh_long = TopiaryResult(res_wide.df.copy(), form="wide").long_df
    assert res_wide.long_df["peptide"].tolist() == fresh_long["peptide"].tolist() == ["A", "B"]

    # Unhashable object columns (dicts) also respect row order via stringified fallback
    long_unhashable = pd.DataFrame({
        "peptide": ["B", "A"],
        "allele": ["X", "X"],
        "prediction_method_name": ["demo", "demo"],
        "kind": ["affinity", "affinity"],
        "value": [20.0, 10.0],
        "ctx": [{"rank": 2}, {"rank": 1}],
    })
    res_ctx = TopiaryResult(long_unhashable, form="long")
    assert res_ctx.wide_df["peptide"].tolist() == ["B", "A"]
    _sort_inplace(res_ctx.df)
    assert res_ctx.wide_df["peptide"].tolist() == ["A", "B"]

