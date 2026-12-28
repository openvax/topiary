"""Tests for topiary.cached.CachedPredictor — core invariants, loader
round-trips, fallback + version enforcement, and integration with
:class:`TopiaryPredictor`."""

import pathlib

import numpy as np
import pandas as pd
import pytest
from mhctools import RandomBindingPredictor

from topiary import (
    CachedPredictor,
    CachedPredictorCoverageError,
    TopiaryPredictor,
)
from topiary.cached import mhcflurry_composite_version


ALLELES = ["HLA-A*02:01"]


def _row(
    peptide="SIINFEKLA",
    allele="HLA-A*02:01",
    *,
    score=0.5,
    affinity=150.0,
    percentile_rank=2.0,
    kind="pMHC_affinity",
    predictor_name="random",
    predictor_version="1.0",
):
    return {
        "peptide": peptide,
        "allele": allele,
        "peptide_length": len(peptide),
        "kind": kind,
        "score": score,
        "affinity": affinity,
        "percentile_rank": percentile_rank,
        "prediction_method_name": predictor_name,
        "predictor_version": predictor_version,
    }


def _df(rows):
    return pd.DataFrame(rows)


@pytest.mark.parametrize("field", ["software_version", "model_name", "weights_version", "weights_sha256"])
def test_cache_checks_known_model_identity_before_overlap_resolution(field):
    left = _df([dict(_row(), **{field: "a" * 64})])
    right = _df([dict(_row(), **{field: "b" * 64})])
    for overlap in ("raise", "first", "last", lambda a, b: a):
        with pytest.raises(ValueError, match=field):
            CachedPredictor.concat([CachedPredictor(left), CachedPredictor(right)], on_overlap=overlap)
    with pytest.raises(ValueError, match=field):
        CachedPredictor(pd.concat([left, right.assign(peptide="ACDEFGHIK")]))


def test_legacy_cache_keeps_unknown_weight_identity_separate(tmp_path):
    path = tmp_path / "untyped.tsv"
    _df([_row()]).assign(software_version="2.10", model_name="001",
                         weights_version="0007", weights_sha256="0" * 64).to_csv(path, sep="\t", index=False)
    fresh = CachedPredictor.from_tsv(path)
    old = CachedPredictor(_df([_row(peptide="ACDEFGHIK")]))
    cache = CachedPredictor.concat([old, fresh])
    replay = cache.predict_peptides_dataframe(["ACDEFGHIK", "SIINFEKLA"])
    fields = ["software_version", "model_name", "weights_version", "weights_sha256"]
    assert replay.iloc[0][fields].isna().all()
    assert replay.iloc[1][fields].tolist() == ["2.10", "001", "0007", "0" * 64]


def test_scan_length_selection_can_be_changed_and_reset_without_losing_rows(tmp_path):
    cache = CachedPredictor(_df([_row(peptide="SIINFEKL"), _row(peptide="SIINFEKLA")]))
    original = cache.to_dataframe()
    requested = [9, 9]
    cache.default_peptide_lengths = requested
    requested.append(10)
    reported = cache.default_peptide_lengths
    reported.append(11)
    assert cache.default_peptide_lengths == [9]
    assert cache.available_peptide_lengths == [8, 9]
    path = tmp_path / "cache.csv"
    cache.save(path)
    restored = CachedPredictor.from_topiary_output(path)
    assert restored.default_peptide_lengths == [8, 9]
    pd.testing.assert_frame_equal(
        restored.to_dataframe()[["peptide", "affinity"]],
        original[["peptide", "affinity"]],
    )
    cache.default_peptide_lengths = [8]
    assert cache.default_peptide_lengths == [8]
    cache.default_peptide_lengths = None
    assert cache.default_peptide_lengths == [8, 9]
    pd.testing.assert_frame_equal(original, cache.to_dataframe())


@pytest.mark.parametrize("lengths", [[], [0], [-9], [9.5], [True], ["9"], [10]])
def test_invalid_scan_lengths_leave_the_previous_selection_intact(lengths):
    cache = CachedPredictor(_df([_row()]))
    cache.default_peptide_lengths = [9]
    with pytest.raises(ValueError, match="lengths"):
        cache.default_peptide_lengths = lengths
    assert cache.default_peptide_lengths == [9]


def test_selected_lengths_can_use_fallback_coverage_without_losing_existing_values():
    cache = CachedPredictor(
        _df([_row(peptide="SIINFEKL", affinity=11.0)]),
        fallback=_matched_fallback(name="random", version="1.0"),
    )
    cache.default_peptide_lengths = [9]
    assert cache.available_peptide_lengths == [8, 9]
    scanned = cache.predict_proteins_dataframe({"protein": "SIINFEKLA"})
    assert list(scanned.peptide) == ["SIINFEKLA"]
    replayed = cache.predict_peptides_dataframe(["SIINFEKL"])
    assert replayed.affinity.tolist() == [11.0]
    assert cache.default_peptide_lengths == [9]


# ---------------------------------------------------------------------------
# Construction + invariant
# ---------------------------------------------------------------------------


def _key(peptide, allele="HLA-A*02:01", length=9, kind="pMHC_affinity",
         n_flank=None, c_flank=None, allele_set=None):
    """The cache key, asked of the builder rather than hand-written.

    Spelling the tuple out in a test pins the key's *shape*, so adding a
    dimension to the key breaks every such test for no behavioral reason
    — and passes just as happily if the key is wrong. Ask the thing
    under test what its key is; assert that the entry is indexed.
    """
    return CachedPredictor._row_key_from_values(
        peptide, allele, length, kind, n_flank, c_flank, allele_set,
    )


class TestConstruction:
    def test_tsv_mapped_identity_preserves_lexical_values(self, tmp_path):
        frame = _df([_row(predictor_name="007", predictor_version="2.10")])
        frame = frame.rename(columns={
            "prediction_method_name": "Method", "predictor_version": "Version",
        })
        path = tmp_path / "mapped.tsv"
        frame.to_csv(path, sep="\t", index=False)
        cache = CachedPredictor.from_tsv(path, columns={
            "prediction_method_name": "Method", "predictor_version": "Version",
        })
        assert cache.prediction_method_name == "007"
        assert cache.predictor_version == "2.10"

    def test_from_dataframe_minimal(self):
        cache = CachedPredictor.from_dataframe(_df([_row()]))
        assert cache.prediction_method_name == "random"
        assert cache.predictor_version == "1.0"
        assert cache.alleles == ["HLA-A*02:01"]
        assert cache.default_peptide_lengths == [9]

    def test_from_dataframe_backfills_from_args(self):
        df = _df([_row()]).drop(
            columns=["prediction_method_name", "predictor_version"],
        )
        cache = CachedPredictor.from_dataframe(
            df,
            prediction_method_name="mhcflurry",
            predictor_version="2.1.0",
        )
        assert cache.prediction_method_name == "mhcflurry"
        assert cache.predictor_version == "2.1.0"

    def test_from_dataframe_derives_peptide_length(self):
        df = _df([_row()]).drop(columns=["peptide_length"])
        cache = CachedPredictor.from_dataframe(df)
        assert cache.default_peptide_lengths == [9]

    def test_missing_required_columns_raises(self):
        df = _df([_row()]).drop(columns=["prediction_method_name"])
        with pytest.raises(ValueError, match="missing required columns"):
            CachedPredictor(df)

    def test_empty_df_and_no_fallback_raises(self):
        df = pd.DataFrame(columns=list(_row().keys()))
        with pytest.raises(ValueError, match="either .df. .* or .fallback."):
            CachedPredictor(df)

    @pytest.mark.parametrize("column", [
        "score", "affinity", "percentile_rank", "value",
    ])
    def test_malformed_numeric_value_is_rejected(self, column):
        row = _row()
        row[column] = "not-a-number"

        with pytest.raises(ValueError, match=column):
            CachedPredictor(_df([row]))


class TestVersionInvariant:
    def test_mixed_versions_reject(self):
        rows = [
            _row(peptide="SIINFEKLA", predictor_version="1.0"),
            _row(peptide="SIINFEKLB", predictor_version="1.1"),
        ]
        with pytest.raises(ValueError, match="multiple"):
            CachedPredictor(_df(rows))

    def test_mixed_predictor_names_reject(self):
        rows = [
            _row(peptide="SIINFEKLA", predictor_name="random"),
            _row(peptide="SIINFEKLB", predictor_name="mhcflurry"),
        ]
        with pytest.raises(ValueError, match="multiple"):
            CachedPredictor(_df(rows))

    def test_version_preserved_in_output_rows(self):
        cache = CachedPredictor.from_dataframe(_df([_row()]))
        out = cache.predict_peptides_dataframe(["SIINFEKLA"])
        assert (out["prediction_method_name"] == "random").all()
        assert (out["predictor_version"] == "1.0").all()


# ---------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------


class TestPredictPeptides:
    def test_hit_returns_row(self):
        cache = CachedPredictor.from_dataframe(_df([_row()]))
        out = cache.predict_peptides_dataframe(["SIINFEKLA"])
        assert len(out) == 1
        assert out.iloc[0]["peptide"] == "SIINFEKLA"
        assert out.iloc[0]["affinity"] == 150.0

    def test_index_stores_row_positions_not_row_dicts(self):
        cache = CachedPredictor.from_dataframe(_df([
            _row(peptide="SIINFEKLA", kind="pMHC_affinity"),
            _row(peptide="SIINFEKLA", kind="pMHC_presentation"),
        ]))
        key = _key("SIINFEKLA")
        assert isinstance(cache._index[key], int)
        assert cache._prefix_index[("SIINFEKLA", "HLA-A*02:01", 9)] == [0, 1]

    def test_build_index_does_not_materialize_record_dicts(self, monkeypatch):
        original_to_dict = pd.DataFrame.to_dict

        def fail_records(frame, orient="dict", *args, **kwargs):
            if orient == "records":
                raise AssertionError("index build materialized row dicts")
            return original_to_dict(frame, orient=orient, *args, **kwargs)

        monkeypatch.setattr(pd.DataFrame, "to_dict", fail_records)
        cache = CachedPredictor.from_dataframe(_df([
            _row(peptide="SIINFEKLA", kind="pMHC_affinity"),
            _row(peptide="SIINFEKLA", kind="pMHC_presentation"),
        ]))
        key = _key("SIINFEKLA")
        assert cache._index[key] == 0

    def test_miss_raises_without_fallback(self):
        cache = CachedPredictor.from_dataframe(_df([_row()]))
        with pytest.raises(KeyError, match="missed"):
            cache.predict_peptides_dataframe(["QQQQQQQQQ"])

    def test_coverage_error_str_has_no_repr_quoting(self):
        """KeyError.__str__ reprs its argument; this one must not.

        Tested directly rather than only through the CLI: the CLI test
        that would notice is the one place this was covered, and the
        other tests here match substrings of str(excinfo.value), which
        pass whether or not the message arrives wrapped in quotes.
        """
        message = "CachedPredictor: 'SIINFEKLA' occurs in 'prot'."

        assert str(CachedPredictorCoverageError(message)) == message
        # Multiple args keep KeyError's behavior rather than silently
        # dropping all but the first.
        assert str(CachedPredictorCoverageError(message, ["PEP"])) == str(
            (message, ["PEP"])
        )

    def test_miss_without_fallback_raises_the_documented_subclass(self):
        """Not just any KeyError -- CachedPredictorCoverageError
        specifically, which is what lets a caller (the CLI) catch this
        exact failure without also catching an unrelated KeyError bug
        elsewhere."""
        cache = CachedPredictor.from_dataframe(_df([_row()]))
        with pytest.raises(CachedPredictorCoverageError):
            cache.predict_peptides_dataframe(["QQQQQQQQQ"])

    def test_multiple_alleles_cross_product(self):
        rows = [
            _row(peptide="SIINFEKLA", allele="HLA-A*02:01"),
            _row(peptide="SIINFEKLA", allele="HLA-B*07:02"),
            _row(peptide="GILGFVFTL", allele="HLA-A*02:01"),
            _row(peptide="GILGFVFTL", allele="HLA-B*07:02"),
        ]
        cache = CachedPredictor.from_dataframe(_df(rows))
        out = cache.predict_peptides_dataframe(["SIINFEKLA", "GILGFVFTL"])
        assert len(out) == 4
        assert set(out["allele"]) == {"HLA-A*02:01", "HLA-B*07:02"}
        assert set(out["peptide"]) == {"SIINFEKLA", "GILGFVFTL"}


class TestPredictProteins:
    def test_sliding_window_hits(self):
        # 9-mer sliding window over 'MASIINFEKLG' → positions 0..2
        rows = [
            _row(peptide="MASIINFEK"),
            _row(peptide="ASIINFEKL"),
            _row(peptide="SIINFEKLG"),
        ]
        cache = CachedPredictor.from_dataframe(_df(rows))
        out = cache.predict_proteins_dataframe({"prot": "MASIINFEKLG"})
        assert len(out) == 3
        assert sorted(out["offset"].tolist()) == [0, 1, 2]
        assert (out["source_sequence_name"] == "prot").all()

    def test_sliding_window_miss_raises(self):
        cache = CachedPredictor.from_dataframe(
            _df([_row(peptide="MASIINFEK")]),
        )
        # Second window 'ASIINFEKL' isn't in the cache
        with pytest.raises(KeyError):
            cache.predict_proteins_dataframe({"prot": "MASIINFEKLG"})


# ---------------------------------------------------------------------------
# Fallback
# ---------------------------------------------------------------------------


def _matched_fallback(name="random", version=None):
    """A live predictor whose output will match the cache's (name, version)
    once we re-tag its output."""
    return _TaggedRandomPredictor(
        alleles=ALLELES,
        default_peptide_lengths=[9],
        predictor_name=name,
        predictor_version=version,
    )


class _TaggedRandomPredictor(RandomBindingPredictor):
    """RandomBindingPredictor that stamps caller-chosen
    ``prediction_method_name`` / ``predictor_version`` on its output —
    lets us test the version-match invariant deterministically."""

    def __init__(self, *, predictor_name, predictor_version, **kwargs):
        super().__init__(**kwargs)
        self._stamp_name = predictor_name
        self._stamp_version = predictor_version

    def _stamp(self, df):
        df = df.copy()
        df["prediction_method_name"] = self._stamp_name
        df["predictor_version"] = self._stamp_version
        if "kind" not in df.columns:
            df["kind"] = "pMHC_affinity"
        return df

    def predict_dataframe(self, peptides, sample_name="", n_flanks=None, c_flanks=None):
        return self._stamp(super().predict_dataframe(
            peptides, sample_name=sample_name, n_flanks=n_flanks, c_flanks=c_flanks))

    def predict_proteins_dataframe(self, name_to_seq):
        return self._stamp(super().predict_proteins_dataframe(name_to_seq))


class TestFallback:
    def test_legacy_only_fallback_still_fills_misses(self):
        from types import SimpleNamespace

        predictor = _matched_fallback(name="random", version="1.0")
        fallback = SimpleNamespace(
            predict_peptides_dataframe=predictor.predict_dataframe,
            alleles=predictor.alleles,
        )
        cache = CachedPredictor.from_dataframe(_df([_row()]), fallback=fallback)
        assert cache.predict_dataframe(["GILGFVFTL"]).peptide.tolist() == ["GILGFVFTL"]

    def test_current_fallback_api_takes_precedence(self, monkeypatch):
        fallback = _matched_fallback(name="random", version="1.0")

        def deprecated(*args, **kwargs):
            pytest.fail("Cache called the deprecated fallback API")

        monkeypatch.setattr(fallback, "predict_peptides_dataframe", deprecated)
        cache = CachedPredictor.from_dataframe(_df([_row()]), fallback=fallback)
        assert cache.predict_dataframe(["GILGFVFTL"]).peptide.tolist() == ["GILGFVFTL"]

    def test_fallback_fills_miss(self):
        cache = CachedPredictor.from_dataframe(
            _df([_row()]),
            fallback=_matched_fallback(name="random", version="1.0"),
        )
        out = cache.predict_peptides_dataframe(["GILGFVFTL"])
        assert len(out) == 1
        assert out.iloc[0]["peptide"] == "GILGFVFTL"

    def test_fallback_populates_cache(self):
        cache = CachedPredictor.from_dataframe(
            _df([_row()]),
            fallback=_matched_fallback(name="random", version="1.0"),
        )
        cache.predict_peptides_dataframe(["GILGFVFTL"])
        # Second call should NOT hit fallback (we can verify by
        # observing the cache's internal df grew and contains it).
        assert _key("GILGFVFTL") in cache._index
        assert len(cache._df) == 2

    def test_fallback_version_mismatch_rejects(self):
        cache = CachedPredictor.from_dataframe(
            _df([_row(predictor_version="1.0")]),
            fallback=_matched_fallback(name="random", version="2.0"),
        )
        with pytest.raises(ValueError, match="version mismatch"):
            cache.predict_peptides_dataframe(["GILGFVFTL"])

    def test_fallback_predictor_name_mismatch_rejects(self):
        cache = CachedPredictor.from_dataframe(
            _df([_row(predictor_name="random", predictor_version="1.0")]),
            fallback=_matched_fallback(name="mhcflurry", version="1.0"),
        )
        with pytest.raises(ValueError, match="predictor_name mismatch"):
            cache.predict_peptides_dataframe(["GILGFVFTL"])

    def test_partial_allele_cache_preserves_existing_rows(self):
        """Regression for vaxrank review concern #1: when a cache has
        peptide P for allele A but not B, a fallback call triggered by
        the (P, B) miss returns rows for ALL the fallback's alleles
        including A.  The pre-loaded (P, A) row must not be overwritten
        by the fallback's output."""
        cache = CachedPredictor.from_dataframe(
            _df([_row(
                peptide="SIINFEKLA", allele="HLA-A*02:01",
                affinity=42.0,  # sentinel we can check survives
            )]),
            fallback=_matched_fallback(name="random", version="1.0"),
        )
        # Trigger fallback: SIINFEKLA is a hit for A*02:01 but the
        # fallback's own alleles may include it too, so without the
        # preserve-existing guard, the random-predictor output would
        # overwrite the 42.0 sentinel.
        cache.predict_peptides_dataframe(["SIINFEKLA"])
        preserved_idx = cache._index[
            _key("SIINFEKLA")
        ]
        preserved = cache._df.iloc[preserved_idx]
        assert preserved["affinity"] == 42.0


# ---------------------------------------------------------------------------
# Null / empty version rejection
# ---------------------------------------------------------------------------


class TestNullVersionRejection:
    def test_none_version_rejected(self):
        row = _row()
        row["predictor_version"] = None
        with pytest.raises(ValueError, match="must be a non-empty string"):
            CachedPredictor(_df([row]))

    def test_nan_version_rejected(self):
        row = _row()
        row["predictor_version"] = np.nan
        with pytest.raises(ValueError, match="must be a non-empty string"):
            CachedPredictor(_df([row]))

    def test_empty_string_version_rejected(self):
        row = _row()
        row["predictor_version"] = ""
        with pytest.raises(ValueError, match="must be a non-empty string"):
            CachedPredictor(_df([row]))

    def test_none_predictor_name_rejected(self):
        row = _row()
        row["prediction_method_name"] = None
        with pytest.raises(ValueError, match="must be a non-empty string"):
            CachedPredictor(_df([row]))


# ---------------------------------------------------------------------------
# Empty cache + fallback — lazy identity discovery
# ---------------------------------------------------------------------------


class TestEmptyCacheWithFallback:
    def test_empty_cache_plus_fallback_discovers_identity(self):
        cache = CachedPredictor(
            fallback=_matched_fallback(name="random", version="3.0"),
        )
        # Pre-query: identity is unset
        assert cache.prediction_method_name is None
        assert cache.predictor_version is None
        # First query: identity is adopted from fallback output
        out = cache.predict_peptides_dataframe(["SIINFEKLA"])
        assert len(out) == 1
        assert cache.prediction_method_name == "random"
        assert cache.predictor_version == "3.0"

    def test_empty_cache_plus_fallback_caches_results(self):
        cache = CachedPredictor(
            fallback=_matched_fallback(name="random", version="3.0"),
        )
        cache.predict_peptides_dataframe(["SIINFEKLA"])
        assert _key("SIINFEKLA") in cache._index

    def test_empty_df_value_and_no_fallback_still_raises(self):
        empty = pd.DataFrame(columns=list(_row().keys()))
        with pytest.raises(ValueError, match="either .df. .* or .fallback."):
            CachedPredictor(empty)

    def test_save_before_any_query_raises(self, tmp_path):
        """Regression for vaxrank review concern #5: saving an
        un-queried empty-cache-plus-fallback would write a schema-only
        file that can't be round-tripped through from_topiary_output.
        Fail fast instead."""
        cache = CachedPredictor(
            fallback=_matched_fallback(name="random", version="1.0"),
        )
        path = tmp_path / "cache.tsv"
        with pytest.raises(ValueError, match="no rows to persist"):
            cache.save(path)
        assert not path.exists()

    def test_save_works_after_fallback_populates(self, tmp_path):
        """Once identity is locked in and rows exist, save() proceeds."""
        cache = CachedPredictor(
            fallback=_matched_fallback(name="random", version="1.0"),
        )
        cache.predict_peptides_dataframe(["SIINFEKLA"])
        path = tmp_path / "cache.tsv"
        cache.save(path)
        assert path.exists()
        reloaded = CachedPredictor.from_topiary_output(path)
        assert reloaded.prediction_method_name == "random"


# ---------------------------------------------------------------------------
# Version equivalence (also_accept_versions)
# ---------------------------------------------------------------------------


class TestAlsoAcceptVersions:
    def test_equivalent_version_accepted(self):
        cache = CachedPredictor.from_dataframe(
            _df([_row(predictor_version="2.2.0rc2")]),
            fallback=_matched_fallback(name="random", version="2.2.0"),
            also_accept_versions={"2.2.0"},
        )
        out = cache.predict_peptides_dataframe(["GILGFVFTL"])
        assert len(out) == 1
        # Cache's own identity doesn't change — only acceptance widens.
        assert cache.predictor_version == "2.2.0rc2"

    def test_non_equivalent_version_still_rejects(self):
        cache = CachedPredictor.from_dataframe(
            _df([_row(predictor_version="2.2.0rc2")]),
            fallback=_matched_fallback(name="random", version="1.0"),
            also_accept_versions={"2.2.0"},  # different version in set
        )
        with pytest.raises(ValueError, match="version mismatch"):
            cache.predict_peptides_dataframe(["GILGFVFTL"])

    def test_default_empty_set_is_strict(self):
        cache = CachedPredictor.from_dataframe(
            _df([_row(predictor_version="2.2.0rc2")]),
            fallback=_matched_fallback(name="random", version="2.2.0"),
        )
        with pytest.raises(ValueError, match="version mismatch"):
            cache.predict_peptides_dataframe(["GILGFVFTL"])


# ---------------------------------------------------------------------------
# mhcflurry_composite_version helper + auto-default in from_mhcflurry
# ---------------------------------------------------------------------------


class TestMhcflurryCompositeVersion:
    """Tests use stubbed mhcflurry / mhcflurry.downloads modules to
    avoid importing tensorflow (which collides with pandas' libomp on
    macOS and isn't needed to verify the helper's composition logic)."""

    @staticmethod
    def _stub_mhcflurry(monkeypatch, *, version="2.2.1", release="2.2.0"):
        import sys
        import types
        fake_mhcflurry = types.ModuleType("mhcflurry")
        fake_mhcflurry.__version__ = version
        fake_downloads = types.ModuleType("mhcflurry.downloads")
        fake_downloads.get_current_release = lambda: release
        fake_downloads.get_path = lambda *args, **kwargs: "/models/official"
        fake_downloads.get_default_class1_presentation_models_dir = \
            lambda **kwargs: "/models/official"
        fake_mhcflurry.downloads = fake_downloads
        monkeypatch.setitem(sys.modules, "mhcflurry", fake_mhcflurry)
        monkeypatch.setitem(sys.modules, "mhcflurry.downloads", fake_downloads)

    def test_returns_composite_string(self, monkeypatch):
        from tests.test_api_consistency import mhcflurry_version_paths

        self._stub_mhcflurry(monkeypatch, version="2.2.1", release="2.2.0")
        assert {compose() for _, compose in mhcflurry_version_paths()} == {"2.2.1+release-2.2.0"}

    def test_raises_when_mhcflurry_missing(self, monkeypatch):
        import sys
        from tests.test_api_consistency import mhcflurry_version_paths

        monkeypatch.setitem(sys.modules, "mhcflurry", None)
        for _, compose in mhcflurry_version_paths():
            with pytest.raises(RuntimeError, match="not installed"):
                compose()

    def test_raises_when_release_missing(self, monkeypatch):
        from tests.test_api_consistency import mhcflurry_version_paths

        self._stub_mhcflurry(monkeypatch, release="")
        for _, compose in mhcflurry_version_paths():
            with pytest.raises(RuntimeError, match="no active model release"):
                compose()

    def test_both_refuse_default_directory_overridden_with_custom_weights(self, monkeypatch):
        import sys
        from tests.test_api_consistency import mhcflurry_version_paths

        self._stub_mhcflurry(monkeypatch)
        sys.modules["mhcflurry.downloads"].get_default_class1_presentation_models_dir = \
            lambda **kwargs: "/models/custom"
        for _, compose in mhcflurry_version_paths():
            with pytest.raises(RuntimeError, match="custom"):
                compose()

    def test_from_mhcflurry_autocomposes_version(self, monkeypatch, tmp_path):
        self._stub_mhcflurry(monkeypatch, version="2.2.1", release="2.2.0")
        df = pd.DataFrame([{
            "peptide": "SIINFEKLA",
            "allele": "HLA-A*02:01",
            "mhcflurry_affinity": 100.0,
        }])
        path = tmp_path / "mhcflurry.csv"
        df.to_csv(path, index=False)
        cache = CachedPredictor.from_mhcflurry(path)  # no predictor_version
        assert cache.prediction_method_name == "mhcflurry"
        assert cache.predictor_version == "2.2.1+release-2.2.0"

    def test_from_mhcflurry_explicit_version_overrides_autocompose(
        self, monkeypatch, tmp_path,
    ):
        # Even with mhcflurry stubbed in, an explicit predictor_version wins.
        self._stub_mhcflurry(monkeypatch, version="2.2.1", release="2.2.0")
        df = pd.DataFrame([{
            "peptide": "SIINFEKLA", "allele": "HLA-A*02:01",
            "mhcflurry_affinity": 100.0,
        }])
        path = tmp_path / "mhcflurry.csv"
        df.to_csv(path, index=False)
        cache = CachedPredictor.from_mhcflurry(
            path, predictor_version="custom-label",
        )
        assert cache.predictor_version == "custom-label"


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


class TestLoaders:
    def test_from_topiary_output_roundtrip_tsv(self, tmp_path):
        path = tmp_path / "cache.tsv"
        cache = CachedPredictor.from_dataframe(_df([_row()]))
        cache.save(path)
        reloaded = CachedPredictor.from_topiary_output(path)
        assert reloaded.prediction_method_name == "random"
        assert reloaded.predictor_version == "1.0"
        out = reloaded.predict_peptides_dataframe(["SIINFEKLA"])
        assert out.iloc[0]["affinity"] == 150.0

    def test_from_topiary_output_roundtrip_parquet(self, tmp_path):
        path = tmp_path / "cache.parquet"
        cache = CachedPredictor.from_dataframe(_df([_row()]))
        cache.save(path)
        reloaded = CachedPredictor.from_topiary_output(path)
        assert reloaded.prediction_method_name == "random"

    def test_parquet_goes_through_pyarrow_whatever_pandas_would_choose(self, tmp_path):
        # Topiary declares pyarrow and names it, rather than relying on
        # pandas' engine="auto" (#587).
        path = tmp_path / "cache.parquet"
        cache = CachedPredictor.from_dataframe(_df([_row()]))
        with pd.option_context("io.parquet.engine", "fastparquet"):
            cache.save(path)
            reloaded = CachedPredictor.from_topiary_output(path)
        assert reloaded.predict_peptides_dataframe(["SIINFEKLA"]).iloc[0]["affinity"] == 150.0

    def test_from_tsv_with_column_mapping(self, tmp_path):
        # Simulate a third-party TSV with non-canonical column names.
        # kind column is required — single-kind table simulated by
        # stamping every row with the same kind value.
        df = pd.DataFrame([{
            "peptide": "SIINFEKLA",
            "allele": "HLA-A*02:01",
            "ic50_nM": 150.0,
            "rank": 2.0,
            "kind": "pMHC_affinity",
        }])
        path = tmp_path / "third_party.tsv"
        df.to_csv(path, sep="\t", index=False)
        cache = CachedPredictor.from_tsv(
            path,
            columns={"affinity": "ic50_nM", "percentile_rank": "rank"},
            prediction_method_name="thirdparty",
            predictor_version="0.9",
        )
        out = cache.predict_peptides_dataframe(["SIINFEKLA"])
        assert out.iloc[0]["affinity"] == 150.0
        assert out.iloc[0]["percentile_rank"] == 2.0

    def test_from_mhcflurry_affinity_plus_presentation(self, tmp_path):
        """mhcflurry CSV with both affinity + presentation columns
        emits two kinds, one row per kind per (peptide, allele)."""
        df = pd.DataFrame([{
            "peptide": "SIINFEKLA",
            "allele": "HLA-A*02:01",
            "mhcflurry_affinity": 100.0,
            "mhcflurry_affinity_percentile": 1.5,
            "mhcflurry_presentation_score": 0.8,
        }])
        path = tmp_path / "mhcflurry.csv"
        df.to_csv(path, index=False)
        cache = CachedPredictor.from_mhcflurry(path, predictor_version="2.2.0")
        out = cache.predict_peptides_dataframe(["SIINFEKLA"])
        assert len(out) == 2
        by_kind = out.set_index("kind")
        assert by_kind.loc["pMHC_affinity", "affinity"] == 100.0
        assert by_kind.loc["pMHC_affinity", "percentile_rank"] == 1.5
        assert by_kind.loc["pMHC_presentation", "score"] == 0.8

    def test_from_mhcflurry_full_presentation_pipeline(self, tmp_path):
        """Full class1_presentation pipeline — affinity + presentation
        + processing in one row → 3 kinds out."""
        df = pd.DataFrame([{
            "peptide": "SIINFEKLA",
            "allele": "HLA-A*02:01",
            "n_flank": "ABC",
            "c_flank": "XYZ",
            "mhcflurry_affinity": 100.0,
            "mhcflurry_affinity_percentile": 1.5,
            "mhcflurry_presentation_score": 0.8,
            "mhcflurry_presentation_percentile": 0.6,
            "mhcflurry_processing_score": 0.45,
        }])
        path = tmp_path / "mhcflurry.csv"
        df.to_csv(path, index=False)
        cache = CachedPredictor.from_mhcflurry(path, predictor_version="2.2.0")
        out = cache.predict_peptides_dataframe(["SIINFEKLA"])
        assert len(out) == 3
        by_kind = out.set_index("kind")
        assert by_kind.loc["pMHC_affinity", "affinity"] == 100.0
        assert by_kind.loc["pMHC_presentation", "percentile_rank"] == 0.6
        assert by_kind.loc["antigen_processing", "score"] == 0.45
        # n_flank / c_flank carry through on every kind's row.
        assert (out["n_flank"] == "ABC").all()
        assert (out["c_flank"] == "XYZ").all()

    def test_from_mhcflurry_same_peptide_different_flanks(self, tmp_path):
        """Same peptide in two protein contexts (different n_flank /
        c_flank) with mhcflurry's processing predictor should produce
        two distinct cache rows — flanks are part of the input for
        antigen_processing and pMHC_presentation kinds, so they're
        part of the cache key."""
        df = pd.DataFrame([
            {
                "peptide": "SIINFEKLA",
                "allele": "HLA-A*02:01",
                "n_flank": "ABC",
                "c_flank": "XYZ",
                "mhcflurry_processing_score": 0.30,
            },
            {
                "peptide": "SIINFEKLA",
                "allele": "HLA-A*02:01",
                "n_flank": "DEF",
                "c_flank": "UVW",
                "mhcflurry_processing_score": 0.75,
            },
        ])
        path = tmp_path / "mhcflurry.csv"
        df.to_csv(path, index=False)
        cache = CachedPredictor.from_mhcflurry(path, predictor_version="2.2.0")
        out = cache.predict_peptides_dataframe(["SIINFEKLA"])
        # Both flank contexts preserved — would have collided under
        # the old 4-tuple key, last write winning silently.
        assert len(out) == 2
        assert set(out["n_flank"]) == {"ABC", "DEF"}
        assert set(out["score"]) == {0.30, 0.75}

    def test_from_mhcflurry_affinity_only(self, tmp_path):
        """Affinity-only mhcflurry output emits only the affinity kind."""
        df = pd.DataFrame([{
            "peptide": "SIINFEKLA",
            "allele": "HLA-A*02:01",
            "mhcflurry_affinity": 100.0,
            "mhcflurry_affinity_percentile": 1.5,
        }])
        path = tmp_path / "mhcflurry.csv"
        df.to_csv(path, index=False)
        cache = CachedPredictor.from_mhcflurry(path, predictor_version="2.2.0")
        out = cache.predict_peptides_dataframe(["SIINFEKLA"])
        assert len(out) == 1
        assert out.iloc[0]["kind"] == "pMHC_affinity"


# ---------------------------------------------------------------------------
# TopiaryPredictor integration
# ---------------------------------------------------------------------------


class TestTopiaryPredictorIntegration:
    def test_cache_as_model_predict_from_sequences(self):
        # Pre-populate a cache for every 9-mer of 'MASIINFEKLGGG'
        seq = "MASIINFEKLGGG"
        rows = [
            _row(peptide=seq[i:i + 9])
            for i in range(len(seq) - 8)
        ]
        cache = CachedPredictor.from_dataframe(_df(rows))
        predictor = TopiaryPredictor(models=cache)
        df = predictor.predict_from_named_sequences({"prot": seq})
        assert len(df) == len(seq) - 8
        assert "peptide_offset" in df.columns
        assert "prediction_method_name" in df.columns

    def test_cache_as_model_with_fallback_fills_sequence(self):
        # Cache has only the first 9-mer; fallback covers the rest.
        cache = CachedPredictor.from_dataframe(
            _df([_row(peptide="MASIINFEK")]),
            fallback=_matched_fallback(name="random", version="1.0"),
        )
        predictor = TopiaryPredictor(models=cache)
        df = predictor.predict_from_named_sequences({"prot": "MASIINFEKLGGG"})
        assert len(df) == 5  # 5 sliding 9-mers over the 13-aa sequence


# ---------------------------------------------------------------------------
# NetMHC-family loaders (via mhctools.parsing.*_stdout)
# ---------------------------------------------------------------------------


_NETMHCPAN_41_STDOUT = """NetMHCpan version 4.1b
# Rank Threshold for Strong binding peptides   0.500
---------------------------------------------------------------------------------------------------------------------------
 Pos         MHC        Peptide      Core Of Gp Gl Ip Il        Icore        Identity  Score_EL %Rank_EL Score_BA %Rank_BA  Aff(nM) BindLevel
---------------------------------------------------------------------------------------------------------------------------
   1 HLA-A*02:01  SIINFEKLA SIINFEKLA  0  0  0  0  0  SIINFEKLA            seq1 0.5000000    1.000 0.500000    2.000 150.00 <=WB
   2 HLA-A*02:01  GILGFVFTL GILGFVFTL  0  0  0  0  0  GILGFVFTL            seq1 0.9000000    0.100 0.950000    0.500  25.00 <=SB
---------------------------------------------------------------------------------------------------------------------------

Protein seq1. Allele HLA-A*02:01. Number of high binders 1. Number of weak binders 1. Number of peptides 2

"""


_NETMHC_4_STDOUT = """# NetMHC version 4.0

# Input is in FSA format

# Peptide length 9

-----------------------------------------------------------------------------------
 pos\tHLA\tpeptide\tCore\tOffset\tI_pos\tI_len\tD_pos\tD_len\tiCore\tIdentity\t1-log50k\t nM \tRank\tBindLevel
-----------------------------------------------------------------------------------
   1 HLA-A0201     SIINFEKLA     SIINFEKLA  0  0  0  0  0     SIINFEKLA       seq1     0.456    234.5     2.5 <= WB
-----------------------------------------------------------------------------------

Protein seq1. Allele HLA-A0201. Number of high binders 0. Number of weak binders 1. Number of peptides 1
"""


_NETMHCSTABPAN_STDOUT = """# NetMHCstabpan version 1.0

# Threshold for Strong binding peptides (%Rank)\t0.500
# Threshold for Weak binding peptides (%Rank)\t2.000
--------------------------------------------------------------------------------------------------
 Pos          HLA         Peptide       Identity       Pred    Thalf(h)     %Rank_Stab BindLevel
--------------------------------------------------------------------------------------------------
   1  HLA-A*02:01       SIINFEKLA           seq1      0.600        4.50         2.500 <=WB
--------------------------------------------------------------------------------------------------

Protein seq1. Allele HLA-A*02:01. Number of high binders 0. Number of weak binders 1. Number of peptides 1
"""


class TestNetMHCLoaders:
    def _write(self, tmp_path, name, text):
        p = tmp_path / name
        p.write_text(text)
        return p

    def test_from_netmhcpan_stdout(self, tmp_path):
        """NetMHCpan 4.1 -BA stdout carries both affinity + elution
        score per (peptide, allele).  parse_netmhcpan_to_preds surfaces
        both; the cache stores one row per (peptide, allele, kind)."""
        path = self._write(tmp_path, "pan.out", _NETMHCPAN_41_STDOUT)
        cache = CachedPredictor.from_netmhcpan_stdout(path)
        assert cache.prediction_method_name == "netmhcpan"
        # Version should be parsed from the "NetMHCpan version 4.1b" header.
        assert cache.predictor_version == "4.1b"
        assert cache.alleles == ["HLA-A*02:01"]
        assert cache.default_peptide_lengths == [9]
        out = cache.predict_peptides_dataframe(["SIINFEKLA", "GILGFVFTL"])
        # Two peptides × two kinds (affinity + presentation) = 4 rows.
        assert len(out) == 4
        assert set(out["peptide"]) == {"SIINFEKLA", "GILGFVFTL"}
        assert set(out["kind"]) == {"pMHC_affinity", "pMHC_presentation"}

    def test_from_netmhcpan_stdout_explicit_version(self, tmp_path):
        path = self._write(tmp_path, "pan.out", _NETMHCPAN_41_STDOUT)
        cache = CachedPredictor.from_netmhcpan_stdout(
            path, predictor_version="custom-label",
        )
        assert cache.predictor_version == "custom-label"

    def test_from_netmhc_stdout_v4(self, tmp_path):
        path = self._write(tmp_path, "netmhc.out", _NETMHC_4_STDOUT)
        cache = CachedPredictor.from_netmhc_stdout(path, version="4")
        assert cache.prediction_method_name == "netmhc"
        # Version parsed from "NetMHC version 4.0"
        assert cache.predictor_version == "4.0"
        out = cache.predict_peptides_dataframe(["SIINFEKLA"])
        assert len(out) == 1

    def test_from_netmhc_stdout_unsupported_version_rejects(self, tmp_path):
        path = self._write(tmp_path, "x.out", _NETMHC_4_STDOUT)
        with pytest.raises(ValueError, match="not supported"):
            CachedPredictor.from_netmhc_stdout(path, version="5")

    def test_from_netmhc_stdout_points_4_1_at_the_netmhcpan_loader(self, tmp_path):
        # mhctools' parse_netmhc41_stdout read NetMHCpan 4.1 output and was
        # removed in mhctools 4.5.4; referring to it broke every version.
        path = self._write(tmp_path, "x.out", _NETMHC_4_STDOUT)
        with pytest.raises(ValueError, match="'4.1' is not supported.*from_netmhcpan_stdout"):
            CachedPredictor.from_netmhc_stdout(path, version="4.1")

    def test_from_netmhcstabpan_stdout(self, tmp_path):
        path = self._write(tmp_path, "stab.out", _NETMHCSTABPAN_STDOUT)
        cache = CachedPredictor.from_netmhcstabpan_stdout(path)
        assert cache.prediction_method_name == "netmhcstabpan"
        assert cache.predictor_version == "1.0"
        out = cache.predict_peptides_dataframe(["SIINFEKLA"])
        assert len(out) == 1

    def test_from_netmhciipan_stdout_unsupported_version_rejects(self, tmp_path):
        # Use the NetMHCpan sample as a stand-in — we only want to hit
        # the version guard before any parsing happens.
        path = self._write(tmp_path, "ii.out", _NETMHCPAN_41_STDOUT)
        with pytest.raises(ValueError, match="not supported"):
            CachedPredictor.from_netmhciipan_stdout(path, version="99")


# ---------------------------------------------------------------------------
# Sharding: concat + from_directory
# ---------------------------------------------------------------------------


class TestConcat:
    def test_concat_merges_disjoint_shards(self):
        a = CachedPredictor.from_dataframe(_df([_row(peptide="SIINFEKLA")]))
        b = CachedPredictor.from_dataframe(_df([_row(peptide="GILGFVFTL")]))
        merged = CachedPredictor.concat([a, b])
        assert set(merged._df["peptide"]) == {"SIINFEKLA", "GILGFVFTL"}
        assert merged.prediction_method_name == "random"
        assert merged.predictor_version == "1.0"

    def test_concat_empty_list_rejects(self):
        with pytest.raises(ValueError, match="no caches given"):
            CachedPredictor.concat([])

    def test_concat_mixed_versions_rejects(self):
        a = CachedPredictor.from_dataframe(
            _df([_row(peptide="SIINFEKLA", predictor_version="1.0")]),
        )
        b = CachedPredictor.from_dataframe(
            _df([_row(peptide="GILGFVFTL", predictor_version="2.0")]),
        )
        with pytest.raises(ValueError, match="multiple"):
            CachedPredictor.concat([a, b])

    def test_concat_overlap_raises_by_default(self):
        a = CachedPredictor.from_dataframe(
            _df([_row(peptide="SIINFEKLA", affinity=100.0)]),
        )
        b = CachedPredictor.from_dataframe(
            _df([_row(peptide="SIINFEKLA", affinity=999.0)]),
        )
        # Wording changed with topiary#231: concat now names the
        # disagreement rather than the mere overlap, because an overlap
        # that agrees is no longer an error.
        with pytest.raises(ValueError, match="more than one answer"):
            CachedPredictor.concat([a, b])

    def test_concat_overlap_last_wins(self):
        a = CachedPredictor.from_dataframe(
            _df([_row(peptide="SIINFEKLA", affinity=100.0)]),
        )
        b = CachedPredictor.from_dataframe(
            _df([_row(peptide="SIINFEKLA", affinity=999.0)]),
        )
        merged = CachedPredictor.concat([a, b], on_overlap="last")
        assert merged._df.iloc[0]["affinity"] == 999.0

    def test_concat_overlap_first_wins(self):
        a = CachedPredictor.from_dataframe(
            _df([_row(peptide="SIINFEKLA", affinity=100.0)]),
        )
        b = CachedPredictor.from_dataframe(
            _df([_row(peptide="SIINFEKLA", affinity=999.0)]),
        )
        merged = CachedPredictor.concat([a, b], on_overlap="first")
        assert merged._df.iloc[0]["affinity"] == 100.0

    def test_concat_overlap_callable_resolver(self):
        a = CachedPredictor.from_dataframe(
            _df([_row(peptide="SIINFEKLA", affinity=100.0)]),
        )
        b = CachedPredictor.from_dataframe(
            _df([_row(peptide="SIINFEKLA", affinity=999.0)]),
        )
        # Keep the lower affinity (stronger binder) — caller's choice.
        def keep_lower(x, y):
            return x if x["affinity"] <= y["affinity"] else y
        merged = CachedPredictor.concat([a, b], on_overlap=keep_lower)
        assert merged._df.iloc[0]["affinity"] == 100.0

    def test_concat_overlap_invalid_policy_rejects(self):
        a = CachedPredictor.from_dataframe(
            _df([_row(peptide="SIINFEKLA", affinity=100.0)]),
        )
        b = CachedPredictor.from_dataframe(
            _df([_row(peptide="SIINFEKLA", affinity=999.0)]),
        )
        with pytest.raises(ValueError, match="on_overlap"):
            CachedPredictor.concat([a, b], on_overlap="random-policy")


class TestFromDirectory:
    def test_from_directory_loads_all_shards(self, tmp_path):
        # Two shards with disjoint peptides
        shard_a = CachedPredictor.from_dataframe(
            _df([_row(peptide="SIINFEKLA")]),
        )
        shard_b = CachedPredictor.from_dataframe(
            _df([_row(peptide="GILGFVFTL")]),
        )
        shard_a.save(tmp_path / "shard_a.tsv")
        shard_b.save(tmp_path / "shard_b.tsv")

        merged = CachedPredictor.from_directory(tmp_path, pattern="*.tsv")
        assert set(merged._df["peptide"]) == {"SIINFEKLA", "GILGFVFTL"}

    def test_from_directory_nonexistent_raises(self, tmp_path):
        missing = tmp_path / "nope"
        with pytest.raises(ValueError, match="not a directory"):
            CachedPredictor.from_directory(missing)

    def test_from_directory_no_matching_files_raises(self, tmp_path):
        # Empty dir with a pattern that can't match
        with pytest.raises(ValueError, match="no files matching"):
            CachedPredictor.from_directory(tmp_path, pattern="*.parquet")

    def test_from_directory_accepts_shards_that_share_a_row(self, tmp_path):
        """topiary#231: this used to fail on a perfectly consistent cache.

        Sharding a table so that one row lands in two files is ordinary;
        concat raised on any repeated key without looking at whether the
        rows agreed, so from_directory refused to load it.
        """
        shared = _row(peptide="SIINFEKLA", affinity=100.0)
        CachedPredictor.from_dataframe(_df([shared])).save(tmp_path / "a.tsv")
        CachedPredictor.from_dataframe(
            _df([shared, _row(peptide="SIINFEKLV", affinity=200.0)]),
        ).save(tmp_path / "b.tsv")

        merged = CachedPredictor.from_directory(tmp_path, pattern="*.tsv")

        peptides = sorted(merged._df["peptide"].tolist())
        assert peptides == ["SIINFEKLA", "SIINFEKLV"], (
            "the shared row should appear once, not be rejected or doubled"
        )

    def test_from_directory_propagates_on_overlap(self, tmp_path):
        shard_a = CachedPredictor.from_dataframe(
            _df([_row(peptide="SIINFEKLA", affinity=100.0)]),
        )
        shard_b = CachedPredictor.from_dataframe(
            _df([_row(peptide="SIINFEKLA", affinity=999.0)]),
        )
        shard_a.save(tmp_path / "a.tsv")
        shard_b.save(tmp_path / "b.tsv")
        # Default policy raises -- these shards genuinely disagree (100
        # vs 999). Shards sharing an *identical* row no longer raise;
        # see test_from_directory_accepts_shards_that_share_a_row.
        with pytest.raises(ValueError, match="more than one answer"):
            CachedPredictor.from_directory(tmp_path, pattern="*.tsv")
        # last-wins policy succeeds
        merged = CachedPredictor.from_directory(
            tmp_path, pattern="*.tsv", on_overlap="last",
        )
        # sorted(["a.tsv", "b.tsv"]) → b wins (affinity=999.0)
        assert merged._df.iloc[0]["affinity"] == 999.0


# ---------------------------------------------------------------------------
# Real NetMHC-family fixtures captured from the netmhc-bundle binaries
# on peptide SLLQHLIGL at HLA-A*02:01 / A*24:02 / B*07:02 (substituted
# for B*07:01 which NetMHCpan doesn't recognize).
#
# Numeric assertions below (``affinity == 8.82`` etc.) pin the specific
# NetMHC binary versions used to generate the fixtures — regenerating
# them on a different machine or with a newer netmhc-bundle will likely
# shift the numbers within pytest.approx tolerances.  Fixture headers
# carry machine-specific comment lines (paths, timestamps, hostnames)
# that don't affect parsing; they're left intact so the captures remain
# byte-faithful reproductions of what the binaries emitted.
# ---------------------------------------------------------------------------

_FIXTURE_DIR = (
    pathlib.Path(__file__).parent / "data" / "netmhc_fixtures"
)


@pytest.mark.skipif(
    not _FIXTURE_DIR.exists(),
    reason="NetMHC fixtures not available",
)
class TestRealNetMHCFixtures:
    """Parse the committed real-binary outputs end-to-end through
    each loader.  Values are the ground-truth numbers produced by
    the corresponding NetMHC binary for SLLQHLIGL — regressions here
    mean either our loader broke or we regenerated fixtures with a
    different version."""

    def test_netmhcpan_41_A0201_real_values(self):
        cache = CachedPredictor.from_netmhcpan_stdout(
            _FIXTURE_DIR / "netmhcpan_41_SLLQHLIGL_A0201.out",
        )
        assert cache.prediction_method_name == "netmhcpan"
        assert cache.predictor_version == "4.1b"
        out = cache.predict_peptides_dataframe(["SLLQHLIGL"])
        row = out.iloc[0]
        assert row["peptide"] == "SLLQHLIGL"
        assert row["allele"] == "HLA-A*02:01"
        assert row["affinity"] == pytest.approx(8.82, rel=1e-3)
        assert row["percentile_rank"] == pytest.approx(0.105, rel=1e-2)

    def test_netmhcpan_41_A2402_real_values(self):
        cache = CachedPredictor.from_netmhcpan_stdout(
            _FIXTURE_DIR / "netmhcpan_41_SLLQHLIGL_A2402.out",
        )
        out = cache.predict_peptides_dataframe(["SLLQHLIGL"])
        row = out.iloc[0]
        assert row["allele"] == "HLA-A*24:02"
        # Weak binder at A*24:02 — affinity ~16000 nM
        assert row["affinity"] > 10000

    def test_netmhcpan_41_B0702_real_values(self):
        cache = CachedPredictor.from_netmhcpan_stdout(
            _FIXTURE_DIR / "netmhcpan_41_SLLQHLIGL_B0702.out",
        )
        out = cache.predict_peptides_dataframe(["SLLQHLIGL"])
        row = out.iloc[0]
        assert row["allele"] == "HLA-B*07:02"

    def test_netmhcpan_40_real_values(self):
        cache = CachedPredictor.from_netmhcpan_stdout(
            _FIXTURE_DIR / "netmhcpan_40_SLLQHLIGL_A0201.out",
        )
        out = cache.predict_peptides_dataframe(["SLLQHLIGL"])
        assert out.iloc[0]["peptide"] == "SLLQHLIGL"

    def test_netmhc_classic_multi_allele_real(self):
        # NetMHC classic 4.0 happens to handle multi-allele output fine
        # via mhctools' parse_netmhc4_stdout.
        cache = CachedPredictor.from_netmhc_stdout(
            _FIXTURE_DIR / "netmhc_40_SLLQHLIGL.out",
            version="4",
        )
        # All three alleles populated from one multi-allele run.
        assert set(cache.alleles) == {
            "HLA-A*02:01", "HLA-A*24:02", "HLA-B*07:02",
        }
        out = cache.predict_peptides_dataframe(["SLLQHLIGL"])
        assert len(out) == 3
        # A*02:01 should be the strongest binder (lowest IC50)
        by_allele = out.set_index("allele")
        assert by_allele.loc["HLA-A*02:01", "affinity"] < by_allele.loc[
            "HLA-A*24:02", "affinity"
        ]

    def test_netmhcstabpan_real_values(self):
        cache = CachedPredictor.from_netmhcstabpan_stdout(
            _FIXTURE_DIR / "netmhcstabpan_SLLQHLIGL_A0201.out",
        )
        assert cache.prediction_method_name == "netmhcstabpan"
        out = cache.predict_peptides_dataframe(["SLLQHLIGL"])
        assert len(out) == 1

    def test_netmhccons_real_values(self):
        cache_a = CachedPredictor.from_netmhcpan_cons_stdout(
            _FIXTURE_DIR / "netmhccons-a0101.stdout",
            predictor_version="1.1",
        )
        cache_b = CachedPredictor.from_netmhcpan_cons_stdout(
            _FIXTURE_DIR / "netmhccons-b0801.stdout",
            predictor_version="1.1",
        )
        assert cache_a.prediction_method_name == "netmhccons"
        assert cache_a.predictor_version == "1.1"
        assert cache_a.alleles == ["HLA-A*01:01"]
        assert cache_b.alleles == ["HLA-B*08:01"]

        out_a = cache_a.predict_peptides_dataframe(["ATAVYPTDL", "KIILNFTTL"]).set_index("peptide")
        out_b = cache_b.predict_peptides_dataframe(["ATAVYPTDL", "KIILNFTTL"]).set_index("peptide")
        assert out_a.loc["ATAVYPTDL", "affinity"] == pytest.approx(13722.81, rel=1e-4)
        assert out_a.loc["ATAVYPTDL", "percentile_rank"] == pytest.approx(6.0, rel=1e-4)
        assert out_b.loc["KIILNFTTL", "affinity"] == pytest.approx(2797.01, rel=1e-4)
        assert out_b.loc["KIILNFTTL", "percentile_rank"] == pytest.approx(4.0, rel=1e-4)
        assert out_b.loc["KIILNFTTL", "affinity"] < out_a.loc["KIILNFTTL", "affinity"]


@pytest.mark.skipif(
    not _FIXTURE_DIR.exists(),
    reason="NetMHC fixtures not available",
)
class TestMultiAlleleFixtures:
    """Multi-allele outputs from netmhc-bundle.  Previously xfail'd
    due to mhctools#195 (per-allele header lines crashing the parser).
    The switch to parse_netmhcpan_to_preds in from_netmhcpan_stdout
    resolved the issue — these are now happy-path tests.

    Each fixture carries SLLQHLIGL at 3 alleles (A*02:01, A*24:02,
    B*07:02)."""

    def test_multi_allele_netmhcpan_41_parses(self):
        cache = CachedPredictor.from_netmhcpan_stdout(
            _FIXTURE_DIR / "netmhcpan_41_SLLQHLIGL.out",
        )
        assert set(cache.alleles) == {
            "HLA-A*02:01", "HLA-A*24:02", "HLA-B*07:02",
        }
        out = cache.predict_peptides_dataframe(["SLLQHLIGL"])
        # 3 alleles × 2 kinds (affinity + presentation) = 6 rows.
        assert len(out) == 6

    def test_multi_allele_netmhcpan_40_parses(self):
        cache = CachedPredictor.from_netmhcpan_stdout(
            _FIXTURE_DIR / "netmhcpan_40_SLLQHLIGL.out",
        )
        assert len(cache.alleles) == 3

    def test_multi_allele_netmhcstabpan_parses(self):
        cache = CachedPredictor.from_netmhcstabpan_stdout(
            _FIXTURE_DIR / "netmhcstabpan_SLLQHLIGL.out",
        )
        assert len(cache.alleles) == 3


# ---------------------------------------------------------------------------
# Score-only values and unit-aware conversion (issue #521)
# ---------------------------------------------------------------------------


def test_bindings_to_dataframe_preserves_score_only_presentation():
    from mhctools import BindingPrediction
    from topiary.cached import _bindings_to_dataframe

    preds = [
        BindingPrediction(
            peptide="SIINFEKL", allele="HLA-A*02:01",
            score=0.42, affinity=None, percentile_rank=2.0,
            source_sequence_name=None, offset=0,
        ),
    ]
    df = _bindings_to_dataframe(preds, kind="pMHC_presentation")
    assert pd.isna(df.iloc[0]["value"])
    assert df.iloc[0]["score"] == 0.42


def test_bindings_to_dataframe_preserves_affinity_unit():
    from mhctools import BindingPrediction
    from topiary.cached import _bindings_to_dataframe

    preds = [
        BindingPrediction(
            peptide="SIINFEKL", allele="HLA-A*02:01",
            score=0.8, affinity=120.0, percentile_rank=0.5,
            source_sequence_name=None, offset=0,
        ),
    ]
    df = _bindings_to_dataframe(preds, kind="pMHC_affinity")
    assert df.iloc[0]["value"] == 120.0
    assert df.iloc[0]["affinity"] == 120.0


def test_predictions_to_dataframe_preserves_typed_quantities():
    from mhctools import Prediction
    from topiary.cached import _predictions_to_dataframe

    preds = [
        Prediction(
            peptide="SIINFEKL", allele="HLA-A*02:01", kind="pMHC_presentation",
            score=0.33, value=None, percentile_rank=3.0,
            source_sequence_name=None, offset=0, n_flank="", c_flank="",
        ),
        Prediction(
            peptide="SIINFEKL", allele="HLA-A*02:01", kind="pMHC_affinity",
            score=0.8, value=120.0, percentile_rank=0.5,
            source_sequence_name=None, offset=0, n_flank="", c_flank="",
        ),
    ]
    df = _predictions_to_dataframe(preds)
    pres = df[df["kind"] == "pMHC_presentation"].iloc[0]
    aff = df[df["kind"] == "pMHC_affinity"].iloc[0]
    assert pd.isna(pres["value"])
    assert pres["score"] == 0.33
    assert pres["measurement_context"]["unit"] is None
    assert aff["measurement_context"]["unit"] == "nM"
    assert aff["value"] == 120.0
    assert aff["affinity"] == 120.0


def test_lookup_record_cache_isolation_and_fallback_invalidation():
    """Regression for #679: cached record dicts must not leak caller mutations
    and must invalidate cleanly when fallback merges new rows."""
    seed = _df([_row(peptide="SIINFEKLA", affinity=120.0)])

    class _StubFallback:
        alleles = ["HLA-A*02:01"]
        default_peptide_lengths = [9]

        def predict_peptides_dataframe(self, peptides):
            return _df([_row(peptide=p, affinity=45.0) for p in peptides])

    cache = CachedPredictor(seed, fallback=_StubFallback())
    first = cache._lookup_by_prefix("SIINFEKLA", "HLA-A*02:01", 9)
    assert len(first) == 1
    assert first[0]["affinity"] == 120.0
    # Mutating a returned dict must not corrupt the cached record snapshot.
    first[0]["affinity"] = -1.0
    second = cache._lookup_by_prefix("SIINFEKLA", "HLA-A*02:01", 9)
    assert second[0]["affinity"] == 120.0

    # Fallback merge must invalidate _records and _alleles_cache so newly
    # resolved peptides are immediately visible on subsequent lookups.
    out = cache.predict_peptides_dataframe(["SIINFEKLA", "GILGFVFTL"])
    assert set(out["peptide"]) == {"SIINFEKLA", "GILGFVFTL"}
    merged = cache._lookup_by_prefix("GILGFVFTL", "HLA-A*02:01", 9)
    assert len(merged) == 1
    assert merged[0]["affinity"] == 45.0


def test_flank_key_preserves_valid_amino_acid_nan_flank_891():
    from topiary._cached_identity import _flank_key

    assert _flank_key("NAN") == "NAN"
    assert _flank_key(" nan ") == "NAN"
    assert _flank_key(None) == ""
    assert _flank_key(float("nan")) == ""
    assert _flank_key("") == ""

    # Both n_flank="NAN" and true terminus n_flank="" coexist cleanly without colliding,
    # and protein scanning finds its own cached "NAN"-flanked window.
    rows = [
        dict(
            _row(peptide="SIINFEKL", affinity=40.0),
            n_flank="NAN",
            c_flank="GGG",
            prediction_flanks_supplied=True,
            prediction_n_flank_limit=15,
            prediction_c_flank_limit=15,
            prediction_mhc_dependence="single_allele",
        ),
        dict(
            _row(peptide="SIINFEKL", affinity=120.0),
            n_flank="",
            c_flank="GGG",
            prediction_flanks_supplied=True,
            prediction_n_flank_limit=15,
            prediction_c_flank_limit=15,
            prediction_mhc_dependence="single_allele",
        ),
    ]
    cache = CachedPredictor(_df(rows))
    scanned = cache.predict_proteins_dataframe(
        {"p_nan": "NANSIINFEKLGGG", "p_term": "SIINFEKLGGG"},
        windows=[("p_nan", 3, 8), ("p_term", 0, 8)],
    )
    by_src = scanned.set_index("source_sequence_name")
    assert by_src.loc["p_nan", "n_flank"] == "NAN"
    assert by_src.loc["p_nan", "affinity"] == pytest.approx(40.0)
    assert by_src.loc["p_term", "n_flank"] == ""
    assert by_src.loc["p_term", "affinity"] == pytest.approx(120.0)


def test_from_mhcflurry_antigen_processing_rows_are_allele_free_892(tmp_path):
    from topiary import predict_peptide_occurrences

    df = pd.DataFrame([
        {
            "peptide": "SIINFEKL",
            "allele": "HLA-A*02:01",
            "mhcflurry_affinity": 80.0,
            "mhcflurry_affinity_percentile": 0.4,
            "mhcflurry_presentation_score": 0.9,
            "mhcflurry_presentation_percentile": 0.2,
            "mhcflurry_processing_score": 0.65,
        },
        {
            "peptide": "SIINFEKL",
            "allele": "HLA-B*07:02",
            "mhcflurry_affinity": 5000.0,
            "mhcflurry_affinity_percentile": 20.0,
            "mhcflurry_presentation_score": 0.1,
            "mhcflurry_presentation_percentile": 15.0,
            "mhcflurry_processing_score": 0.65,
        },
    ])
    path = tmp_path / "mhcflurry_multi.csv"
    df.to_csv(path, index=False)
    cache = CachedPredictor.from_mhcflurry(path, predictor_version="2.2.0")

    proc_rows = cache._df[cache._df["kind"] == "antigen_processing"]
    assert len(proc_rows) == 1
    assert proc_rows.iloc[0]["allele"] == ""
    assert proc_rows.iloc[0]["score"] == pytest.approx(0.65)

    # Passes predict_peptide_occurrences validation without allele-on-processing errors.
    out = predict_peptide_occurrences(
        [{"prediction_id": "p1", "peptide": "SIINFEKL"}],
        cache,
        use_flanks=False,
    )
    out_proc = out[out["kind"] == "antigen_processing"]
    assert len(out_proc) == 1
    assert out_proc.iloc[0]["allele"] == ""
    assert out_proc.iloc[0]["score"] == pytest.approx(0.65)


def test_contextual_fallback_normalizes_flanks_and_stages_transactionally_893():
    from mhctools import Kind, PeptideResult, Prediction

    # Partial-kind legacy cache has pMHC_affinity with uppercase flanks; fallback adds
    # pMHC_presentation plus a different pMHC_affinity value.
    seed = _df([
        dict(
            _row(
                peptide="SIINFEKL",
                kind="pMHC_affinity",
                affinity=50.0,
                predictor_name="mhcflurry",
                predictor_version="2.2.0",
            ),
            value=50.0,
            n_flank="AAA",
            c_flank="GGG",
        ),
    ])

    class _MultiKindFallback:
        alleles = ["HLA-A*02:01"]
        uses_flanking_sequences = True

        def kind_support(self):
            return {
                Kind.pMHC_affinity: {"mhc_dependence": "single_allele", "mhc_class": "I"},
                Kind.pMHC_presentation: {"mhc_dependence": "single_allele", "mhc_class": "I"},
            }

        def predict(self, peptides, n_flanks=None, c_flanks=None):
            nf_list = n_flanks if n_flanks is not None else [""] * len(peptides)
            cf_list = c_flanks if c_flanks is not None else [""] * len(peptides)
            return [
                PeptideResult(preds=(
                    Prediction(
                        peptide=p, allele="HLA-A*02:01", kind=Kind.pMHC_affinity,
                        value=99.0, score=0.5, n_flank=nf.strip().upper(), c_flank=cf.strip().upper(),
                        predictor_name="mhcflurry", predictor_version="2.2.0",
                    ),
                    Prediction(
                        peptide=p, allele="HLA-A*02:01", kind=Kind.pMHC_presentation,
                        score=0.85, n_flank=nf.strip().upper(), c_flank=cf.strip().upper(),
                        predictor_name="mhcflurry", predictor_version="2.2.0",
                    ),
                ))
                for p, nf, cf in zip(peptides, nf_list, cf_list)
            ]

        def predict_with_flanks(self, peptides, n_flanks, c_flanks):
            return self.predict(peptides, n_flanks=n_flanks, c_flanks=c_flanks)

        def predict_dataframe(self, peptides, n_flanks=None, c_flanks=None):
            from mhctools.pred import peptide_results_dataframe
            return peptide_results_dataframe(self.predict(peptides, n_flanks=n_flanks, c_flanks=c_flanks))

    cache = CachedPredictor(seed, fallback=_MultiKindFallback())
    out = cache.predict_contextual_peptides_dataframe(
        ["SIINFEKL"], n_flanks=[" aaa "], c_flanks=[" ggg "],
    )
    by_kind = out.set_index("kind")
    # Retained legacy affinity=50.0 (not duplicated/conflicted by fallback's 99.0) + added presentation.
    assert by_kind.loc["pMHC_affinity", "affinity"] == pytest.approx(50.0)
    assert by_kind.loc["pMHC_presentation", "score"] == pytest.approx(0.85)

    # A post-insert coverage failure (fallback covers only one of two cached alleles)
    # must NOT leave self._df mutated with partial fallback rows.
    two_allele_seed = _df([
        dict(
            _row(
                peptide="SIINFEKL",
                allele="HLA-A*02:01",
                kind="pMHC_affinity",
                affinity=50.0,
                predictor_name="mhcflurry",
                predictor_version="2.2.0",
            ),
            value=50.0,
            n_flank="AAA",
            c_flank="GGG",
        ),
        dict(
            _row(
                peptide="SIINFEKL",
                allele="HLA-B*07:02",
                kind="pMHC_affinity",
                affinity=200.0,
                predictor_name="mhcflurry",
                predictor_version="2.2.0",
            ),
            value=200.0,
            n_flank="AAA",
            c_flank="GGG",
        ),
    ])
    tx_cache = CachedPredictor(two_allele_seed, fallback=_MultiKindFallback())
    before_len = len(tx_cache._df)
    with pytest.raises(CachedPredictorCoverageError):
        tx_cache.predict_contextual_peptides_dataframe(
            ["SIINFEKL"], n_flanks=["AAA"], c_flanks=["GGG"],
        )
    assert len(tx_cache._df) == before_len
    assert set(tx_cache._df["kind"]) == {"pMHC_affinity"}


@pytest.mark.parametrize("on_overlap", ["last", "first", lambda a, b: b])
def test_concat_with_on_overlap_rejects_mixed_method_or_version_shards_894(on_overlap):
    c1 = CachedPredictor(_df([
        _row(peptide="SIINFEKL", predictor_name="netmhcpan", predictor_version="4.1", affinity=100.0),
    ]))
    c2_diff_ver = CachedPredictor(_df([
        _row(peptide="SIINFEKL", predictor_name="netmhcpan", predictor_version="4.1b", affinity=120.0),
    ]))
    c3_diff_method = CachedPredictor(_df([
        _row(peptide="SIINFEKL", predictor_name="mhcflurry", predictor_version="2.1", affinity=120.0),
    ]))

    with pytest.raises(ValueError, match="multiple.*prediction_method_name, predictor_version"):
        CachedPredictor.concat([c1, c2_diff_ver], on_overlap=on_overlap)
    with pytest.raises(ValueError, match="multiple.*prediction_method_name, predictor_version"):
        CachedPredictor.concat([c1, c3_diff_method], on_overlap=on_overlap)
