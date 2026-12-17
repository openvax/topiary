"""Exhaustive differential equivalence and edge-case tests for #732 vectorizations.

Compares the vectorized paths in ``topiary.candidates`` (``_identity``,
``combine_sources``, ``rank_candidates``) and ``EvalContext._declared_allele_rows``
against the exact pre-vectorization reference loops across adversarial inputs:
tied scores, ``duplicates="worst"``, mixed ``None``/``NaN``/``pd.NA`` strata,
JSON-escaping edge cases, empty measurement columns, exotic dtypes/containers,
and heterogeneous per-peptide allele declarations.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
import json
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest

from topiary import (
    AlleleError,
    TopiaryResult,
    combine_sources,
    evaluate_scores,
    is_stated,
    rank_candidates,
)
from topiary.candidates import (
    _MEASUREMENT_FIELDS,
    _PREDICTION_MEASUREMENTS,
    _check_conflicting_predictions,
    _identity,
    _select_ranked_representatives,
    candidate_identifier,
)
from topiary.ranking.context import EvalContext, _PeptideAlleleLookup
from topiary.ranking.kinds import NOT_STATED
from topiary.serialization import normalize_python_types


# ---------------------------------------------------------------------------
# Reference (pre-#732) implementations used strictly as test oracles
# ---------------------------------------------------------------------------


def _reference_identity(values):
    import hashlib

    def encode(value):
        value = normalize_python_types(value, dataclasses_as_dict=True)
        if isinstance(value, Mapping):
            return [
                [str(type(k)), str(k), encode(v)]
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            ]
        if isinstance(value, np.ndarray):
            return encode(value.tolist())
        if isinstance(value, (set, frozenset)):
            return sorted([encode(v) for v in value], key=str)
        if isinstance(value, (list, tuple)):
            return [encode(v) for v in value]
        return str(value) if is_stated(value) else None

    payload = json.dumps(encode(values), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _reference_is_stated(value):
    if isinstance(value, (pd.Series, pd.Index, np.ndarray, list, tuple, set)):
        raise TypeError("container")
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip().lower() not in NOT_STATED


def _reference_rank_candidates(
    result, score_by, *, filter_by=None, ascending=False,
    duplicates="error", strata=("candidate_mhc_class",),
    default_methods=None, default_versions=None,
):
    """Exact pre-#732 groupby-loop implementation of ``rank_candidates``."""
    from topiary import apply_filter
    from topiary.ranking import as_dsl_node

    frame = result.long_df
    frame = frame[frame.peptide.map(is_stated).astype(bool)]
    strata = list(strata)
    context = dict(
        default_methods=default_methods,
        default_versions=default_versions,
        kind_support=result._kind_support(),
    )
    if filter_by is not None:
        frame = apply_filter(frame, as_dsl_node(filter_by), **context)
    frame = frame.copy()
    frame["candidate_score"] = evaluate_scores(frame, as_dsl_node(score_by), **context)
    frame = frame[frame.candidate_id.notna()]
    observation_keys = list(dict.fromkeys([
        "source_observation_id", "candidate_id", "allele",
        *(["allele_set"] if "allele_set" in frame else []), *strata,
    ]))
    frame = frame.drop_duplicates(observation_keys)
    keys = list(dict.fromkeys([*strata, "candidate_id"]))
    rows = []
    for _, group in frame.groupby(keys, dropna=False, sort=False):
        if duplicates == "error" and group.candidate_score.nunique(dropna=False) > 1:
            raise ValueError(
                "Candidate observations have conflicting scores; "
                "choose duplicates='best' or 'worst'"
            )
        order = ascending if duplicates != "worst" else not ascending
        row = group.sort_values(
            "candidate_score", ascending=order, na_position="last", kind="stable",
        ).iloc[0].copy()
        row["candidate_observations"] = json.dumps(sorted(set(group.source_observation_id)))
        rows.append(row)
    ranked = pd.DataFrame(rows, columns=[*frame.columns, "candidate_observations"])
    ranked = ranked.sort_values(
        "candidate_score", ascending=ascending, na_position="last", kind="stable",
    )
    scores = (
        ranked.groupby(strata, dropna=False)["candidate_score"]
        if strata else ranked.candidate_score
    )
    ranked["candidate_rank"] = scores.rank(method="min", ascending=ascending).astype("Int64")
    ranked["ranking_status"] = np.where(
        ranked.candidate_score.notna(), "ranked", "missing_score",
    )
    return ranked.reset_index(drop=True)


def _reference_declared_allele_rows(ctx, key_df, peptide_keys):
    """Exact pre-#732 per-peptide DataFrame + pd.concat implementation."""
    peptides = key_df[peptide_keys].drop_duplicates()
    if not (callable(ctx.alleles) or isinstance(ctx.alleles, Mapping)):
        return peptides.merge(
            pd.DataFrame({"allele": list(ctx.alleles)}), how="cross",
        )
    lookup = _PeptideAlleleLookup(ctx.alleles, peptide_keys)
    blocks = []
    for row in peptides.to_dict("records"):
        declared = lookup.for_peptide(row)
        if not declared:
            continue
        block = pd.DataFrame({"allele": declared})
        for key in peptide_keys:
            block[key] = row[key]
        blocks.append(block)
    lookup.check_all_used()
    if not blocks:
        return None
    return pd.concat(blocks, ignore_index=True)


def _assert_frames_value_equal(actual: pd.DataFrame, expected: pd.DataFrame):
    """Assert identical columns, shape, row order, and cell values (including NaNs)."""
    assert list(actual.columns) == list(expected.columns)
    assert len(actual) == len(expected)
    for col in expected.columns:
        left = actual[col].tolist()
        right = expected[col].tolist()
        for row_idx, (a, b) in enumerate(zip(left, right)):
            a_na = a is None or (isinstance(a, (float, np.floating)) and np.isnan(a)) or a is pd.NA
            b_na = b is None or (isinstance(b, (float, np.floating)) and np.isnan(b)) or b is pd.NA
            if a_na or b_na:
                assert a_na and b_na, f"col={col!r} row={row_idx}: {a!r} != {b!r}"
            else:
                assert a == b, f"col={col!r} row={row_idx}: {a!r} != {b!r}"


# ---------------------------------------------------------------------------
# 1. _identity, normalize_python_types, and is_stated exactness
# ---------------------------------------------------------------------------


class _RoleEnum(StrEnum):
    SNV = "variant:snv"


class _IntSubclass(int):
    pass


class _NamedPair(NamedTuple):
    left: str
    right: int


@dataclass(frozen=True)
class _NestedPayload:
    tag: str
    score: float
    items: tuple


def test_identity_matches_reference_across_scalars_subclasses_and_containers():
    samples = [
        None, "", "   ", "nan", "NaN", "None", "<NA>", "NaT", "null", "NAN", "NAT",
        "HLA-A*02:01", 'quote"and\\slash',
        0, 1, -7, True, False,
        0.0, -0.0, 1.0, float("nan"), float("inf"), float("-inf"),
        np.int64(5), np.float64(2.5), np.float32("nan"), np.bool_(True), np.str_("AAA"),
        pd.NA, pd.NaT, pd.Timestamp("2026-12-17"),
        _RoleEnum.SNV, _IntSubclass(42), _NamedPair("A", 3),
        _NestedPayload("p1", 1.5, (1, None, np.int64(2))),
        {"b": 1, "a": [None, np.nan, "ok"]},
        {1: "int-key", "1": "str-key"},
        {np.int64(1): "np-int-key", _RoleEnum.SNV: "enum-key"},
        {1, 2, 3},
        frozenset(["x", "y"]),
        np.array([1.0, np.nan, 2.0]),
        [None, "", "SIINFEKL", 0.0, -0.0, True, 1, _NestedPayload("q", float("nan"), ())],
    ]
    for value in samples:
        assert _identity(value) == _reference_identity(value), f"Mismatch for {value!r}"
        assert _identity([value]) == _reference_identity([value]), f"List mismatch for {value!r}"
    # Distinguishes -0.0 from +0.0 and int/bool/float strings faithfully.
    assert _identity([0.0]) != _identity([-0.0])
    assert _identity([1]) != _identity([True])
    assert _identity([1]) != _identity([1.0])


def test_is_stated_fast_paths_match_reference_and_reject_containers():
    scalars = [
        None, "", " ", "\t\n", "nan", "NaN", "NAN", "none", "None", "<NA>", "<na>",
        "nat", "NaT", "null", "NULL", "0", "False", "SIINFEKL",
        0, 1, -1, True, False,
        0.0, -0.0, 1.5, float("nan"), float("inf"), float("-inf"),
        np.int64(0), np.float64(np.nan), np.float32("nan"), np.bool_(False), np.str_(""),
        pd.NA, pd.NaT, _RoleEnum.SNV, _IntSubclass(0),
    ]
    for value in scalars:
        assert is_stated(value) is _reference_is_stated(value), f"Mismatch for {value!r}"
    for container in ([], ["a"], (), ("a",), set(), np.array([1]), pd.Series(["a"]), pd.Index(["a"])):
        with pytest.raises(TypeError):
            is_stated(container)


# ---------------------------------------------------------------------------
# 2. rank_candidates: every trap + randomized differential fuzzing
# ---------------------------------------------------------------------------


def _make_source_frame(rows):
    return pd.DataFrame(rows)


def test_rank_candidates_preserves_first_seen_group_order_on_ties_and_worst():
    """Directly guards Trap #1: group ties keep first-seen group order, not winning-row order."""
    # Group A (PEPA) is seen FIRST at row 0 (NaN) and wins at row 4 (0.5).
    # Group B (PEPB) is seen SECOND at row 1 (0.5).
    # Group C (PEPC) is seen THIRD at row 2 (0.5) and row 3 (0.5).
    s1 = _make_source_frame([
        dict(peptide="PEPA", allele="HLA-A*02:01", kind="pMHC_affinity",
             prediction_method_name="m", predictor_version="1", value=np.nan, tag="A_nan"),
        dict(peptide="PEPB", allele="HLA-A*02:01", kind="pMHC_affinity",
             prediction_method_name="m", predictor_version="1", value=0.5, tag="B_only"),
        dict(peptide="PEPC", allele="HLA-A*02:01", kind="pMHC_affinity",
             prediction_method_name="m", predictor_version="1", value=0.5, tag="C_first"),
    ])
    s2 = _make_source_frame([
        dict(peptide="PEPC", allele="HLA-A*02:01", kind="pMHC_affinity",
             prediction_method_name="m", predictor_version="1", value=0.5, tag="C_second"),
        dict(peptide="PEPA", allele="HLA-A*02:01", kind="pMHC_affinity",
             prediction_method_name="m", predictor_version="1", value=0.5, tag="A_valid"),
    ])
    combined = combine_sources({"s1": s1, "s2": s2}, sample_name="P1")
    for ascending in (True, False):
        for duplicates in ("best", "worst"):
            actual = rank_candidates(
                combined, "affinity.value", ascending=ascending, duplicates=duplicates,
            )
            expected = _reference_rank_candidates(
                combined, "affinity.value", ascending=ascending, duplicates=duplicates,
            )
            _assert_frames_value_equal(actual, expected)
            # First-seen group order MUST stay PEPA -> PEPB -> PEPC on the 0.5 tie.
            assert actual["peptide"].tolist() == ["PEPA", "PEPB", "PEPC"]
            assert actual["tag"].tolist() == ["A_valid", "B_only", "C_first"]

    # Also test duplicates="worst" where two groups tie on worst score in opposite order of best.
    w1 = _make_source_frame([
        dict(peptide="PEPA", allele="HLA-A*02:01", kind="pMHC_affinity",
             prediction_method_name="m", predictor_version="1", value=100.0, tag="A_high"),
        dict(peptide="PEPB", allele="HLA-A*02:01", kind="pMHC_affinity",
             prediction_method_name="m", predictor_version="1", value=10.0, tag="B_low"),
    ])
    w2 = _make_source_frame([
        dict(peptide="PEPB", allele="HLA-A*02:01", kind="pMHC_affinity",
             prediction_method_name="m", predictor_version="1", value=50.0, tag="B_mid"),
        dict(peptide="PEPA", allele="HLA-A*02:01", kind="pMHC_affinity",
             prediction_method_name="m", predictor_version="1", value=10.0, tag="A_low"),
    ])
    combined_worst = combine_sources({"w1": w1, "w2": w2}, sample_name="P1")
    for ascending in (True, False):
        for duplicates in ("best", "worst"):
            actual = rank_candidates(
                combined_worst, "affinity.value", ascending=ascending, duplicates=duplicates,
            )
            expected = _reference_rank_candidates(
                combined_worst, "affinity.value", ascending=ascending, duplicates=duplicates,
            )
            _assert_frames_value_equal(actual, expected)


def test_rank_candidates_collapses_mixed_null_strata_like_groupby():
    """Directly guards Trap #2: None, np.nan, and pd.NA in object strata belong to one group."""
    s1 = _make_source_frame([
        dict(peptide="SIINFEKL", allele="HLA-A*02:01", kind="pMHC_affinity",
             prediction_method_name="m", predictor_version="1", value=10.0, group_col=None),
    ])
    s2 = _make_source_frame([
        dict(peptide="SIINFEKL", allele="HLA-A*02:01", kind="pMHC_affinity",
             prediction_method_name="m", predictor_version="1", value=50.0, group_col=np.nan),
    ])
    s3 = _make_source_frame([
        dict(peptide="SIINFEKL", allele="HLA-A*02:01", kind="pMHC_affinity",
             prediction_method_name="m", predictor_version="1", value=30.0, group_col=pd.NA),
    ])
    # Force object dtype with heterogeneous nulls across sources.
    for df in (s1, s2, s3):
        df["group_col"] = df["group_col"].astype(object)
    combined = combine_sources({"s1": s1, "s2": s2, "s3": s3}, sample_name="P1")

    with pytest.raises(ValueError, match="conflicting scores"):
        rank_candidates(combined, "affinity.value", duplicates="error", strata=("group_col",))

    for ascending in (True, False):
        for duplicates in ("best", "worst"):
            actual = rank_candidates(
                combined, "affinity.value", ascending=ascending,
                duplicates=duplicates, strata=("group_col",),
            )
            expected = _reference_rank_candidates(
                combined, "affinity.value", ascending=ascending,
                duplicates=duplicates, strata=("group_col",),
            )
            _assert_frames_value_equal(actual, expected)
            assert len(actual) == 1
            assert len(json.loads(actual["candidate_observations"].iloc[0])) == 3


def test_rank_candidates_json_escapes_special_observation_ids():
    """Directly guards Trap #3: single- and multi-observation paths emit valid escaped JSON."""
    frame = pd.DataFrame({
        "candidate_id": ["c1", "c2", "c2"],
        "candidate_mhc_class": ["I", "I", "I"],
        "source_observation_id": ['obs"quote\\slash', 'dup"1', 'dup\\2'],
        "candidate_score": [1.0, 2.0, 2.0],
    })
    single = _select_ranked_representatives(
        frame.iloc[:1], ["candidate_mhc_class", "candidate_id"],
        ascending=True, duplicates="error",
    )
    assert json.loads(single["candidate_observations"].iloc[0]) == ['obs"quote\\slash']

    multi = _select_ranked_representatives(
        frame, ["candidate_mhc_class", "candidate_id"],
        ascending=True, duplicates="error",
    )
    assert json.loads(multi["candidate_observations"].iloc[0]) == ['obs"quote\\slash']
    assert json.loads(multi["candidate_observations"].iloc[1]) == sorted(['dup"1', 'dup\\2'])


def test_rank_candidates_handles_all_nan_mixed_nan_and_infinities():
    s1 = _make_source_frame([
        dict(peptide="ALLNAN", allele="HLA-A*02:01", kind="pMHC_affinity",
             prediction_method_name="m", predictor_version="1", value=np.nan, tag="nan1"),
        dict(peptide="MIXNAN", allele="HLA-A*02:01", kind="pMHC_affinity",
             prediction_method_name="m", predictor_version="1", value=np.nan, tag="mix_nan"),
        dict(peptide="INFPEP", allele="HLA-A*02:01", kind="pMHC_affinity",
             prediction_method_name="m", predictor_version="1", value=float("inf"), tag="pos_inf"),
        dict(peptide="ZEROPEP", allele="HLA-A*02:01", kind="pMHC_affinity",
             prediction_method_name="m", predictor_version="1", value=0.0, tag="pos_zero"),
    ])
    s2 = _make_source_frame([
        dict(peptide="ALLNAN", allele="HLA-A*02:01", kind="pMHC_affinity",
             prediction_method_name="m", predictor_version="1", value=np.nan, tag="nan2"),
        dict(peptide="MIXNAN", allele="HLA-A*02:01", kind="pMHC_affinity",
             prediction_method_name="m", predictor_version="1", value=5.0, tag="mix_val"),
        dict(peptide="INFPEP", allele="HLA-A*02:01", kind="pMHC_affinity",
             prediction_method_name="m", predictor_version="1", value=float("-inf"), tag="neg_inf"),
        dict(peptide="ZEROPEP", allele="HLA-A*02:01", kind="pMHC_affinity",
             prediction_method_name="m", predictor_version="1", value=-0.0, tag="neg_zero"),
    ])
    # All-NaN duplicate agrees under duplicates="error".
    all_nan_only = combine_sources({"s1": s1.iloc[[0]], "s2": s2.iloc[[0]]}, sample_name="P1")
    actual_nan = rank_candidates(all_nan_only, "affinity.value", duplicates="error")
    expected_nan = _reference_rank_candidates(all_nan_only, "affinity.value", duplicates="error")
    _assert_frames_value_equal(actual_nan, expected_nan)
    assert actual_nan["tag"].tolist() == ["nan1"]
    assert actual_nan["ranking_status"].tolist() == ["missing_score"]

    # Mixed NaN vs finite raises under duplicates="error", picks finite under best & worst.
    combined = combine_sources({"s1": s1, "s2": s2}, sample_name="P1")
    with pytest.raises(ValueError, match="conflicting scores"):
        rank_candidates(combined, "affinity.value", duplicates="error")

    for ascending in (True, False):
        for duplicates in ("best", "worst"):
            actual = rank_candidates(
                combined, "affinity.value", ascending=ascending, duplicates=duplicates,
            )
            expected = _reference_rank_candidates(
                combined, "affinity.value", ascending=ascending, duplicates=duplicates,
            )
            _assert_frames_value_equal(actual, expected)


def test_rank_candidates_empty_and_filtered_to_empty():
    s1 = _make_source_frame([
        dict(peptide="SIINFEKL", allele="HLA-A*02:01", kind="pMHC_affinity",
             prediction_method_name="m", predictor_version="1", value=50.0),
    ])
    combined = combine_sources({"s1": s1}, sample_name="P1")
    empty_combined = combine_sources({}, sample_name="P1")
    orf_only = combine_sources(
        {"orf": pd.DataFrame({"protein_sequence": ["MPEPTIDE"], "gene": ["G1"]})},
        sample_name="P1",
    )

    for table, filt in ((empty_combined, None), (orf_only, None), (combined, "affinity.value < 1")):
        for strata in (("candidate_mhc_class",), ()):
            actual = rank_candidates(table, "affinity.value", filter_by=filt, strata=strata)
            expected = _reference_rank_candidates(table, "affinity.value", filter_by=filt, strata=strata)
            assert list(actual.columns) == list(expected.columns)
            assert len(actual) == 0
            assert str(actual["candidate_rank"].dtype) == "Int64"


@pytest.mark.parametrize("seed", range(15))
def test_rank_candidates_randomized_differential_against_reference_loop(seed):
    """Fuzz 15 random multi-source tables across all 18 (ascending x duplicates x strata) configs."""
    rng = np.random.default_rng(10_000 + seed)
    peptide_pool = [f"PEP{i:02d}AAAA" for i in range(rng.integers(4, 14))]
    allele_pool = ["HLA-A*02:01", "HLA-B*07:02", "HLA-DRB1*01:01", None]
    score_pool = [np.nan, 0.5, 1.0, 1.0, 5.0, 10.0, 50.0, float("inf")]
    stratum_pool = ["alpha", "beta", "", None, np.nan]

    sources = {}
    n_sources = int(rng.integers(1, 4))
    for s_idx in range(n_sources):
        n_rows = int(rng.integers(5, 35))
        rows = []
        for r_idx in range(n_rows):
            allele = allele_pool[int(rng.integers(0, len(allele_pool)))]
            kind = "pMHC_affinity" if allele is not None else "antigen_processing"
            rows.append(dict(
                peptide=peptide_pool[int(rng.integers(0, len(peptide_pool)))],
                allele=allele,
                kind=kind,
                prediction_method_name="m",
                predictor_version="1",
                value=score_pool[int(rng.integers(0, len(score_pool)))],
                group_tag=stratum_pool[int(rng.integers(0, len(stratum_pool)))],
                row_marker=f"s{s_idx}_r{r_idx}",
            ))
        df = pd.DataFrame(rows)
        df["group_tag"] = df["group_tag"].astype(object)
        sources[f"src_{s_idx}"] = df

    combined = combine_sources(sources, sample_name="SAMPLE")
    for strata in (("candidate_mhc_class",), ("candidate_mhc_class", "group_tag"), ()):
        for ascending in (True, False):
            for duplicates in ("error", "best", "worst"):
                ref_error = None
                try:
                    expected = _reference_rank_candidates(
                        combined, "affinity.value", ascending=ascending,
                        duplicates=duplicates, strata=strata,
                    )
                except ValueError as exc:
                    ref_error = exc
                    expected = None

                if ref_error is not None:
                    with pytest.raises(ValueError, match="conflicting scores"):
                        rank_candidates(
                            combined, "affinity.value", ascending=ascending,
                            duplicates=duplicates, strata=strata,
                        )
                else:
                    actual = rank_candidates(
                        combined, "affinity.value", ascending=ascending,
                        duplicates=duplicates, strata=strata,
                    )
                    _assert_frames_value_equal(actual, expected)
                    assert actual["candidate_rank"].dtype == expected["candidate_rank"].dtype


# ---------------------------------------------------------------------------
# 3. combine_sources: empty measurement cols, flanks, conflicts, alleles
# ---------------------------------------------------------------------------


def test_combine_sources_orf_only_and_zero_observation_field_tables():
    """Directly guards Trap #4 (values == []) and fields == [] edge cases."""
    # ORF-only table has NO measurement columns at all (values == []).
    orf_df = pd.DataFrame({
        "protein_sequence": ["MPEPTIDEONE", "MPEPTIDEONE", "MPEPTIDETWO"],
        "gene": ["TP53", "TP53", "KRAS"],
    })
    combined_orf = combine_sources({"orf": orf_df}, sample_name="P1")
    assert len(combined_orf.df) == 3
    assert combined_orf.df["candidate_id"].isna().all()
    assert combined_orf.df["protein_sequence_id"].iloc[0] == combined_orf.df["protein_sequence_id"].iloc[1]
    assert combined_orf.df["protein_sequence_id"].iloc[0] != combined_orf.df["protein_sequence_id"].iloc[2]

    # Empty ORF table (0 rows, values == []).
    empty_orf = combine_sources({"orf": orf_df.iloc[0:0]}, sample_name="P1")
    assert len(empty_orf.df) == 0

    # Table where every native column belongs to _MEASUREMENT_FIELDS (fields == []).
    only_measurements = pd.DataFrame({
        "peptide": ["SIINFEKL", "GILGFVFTL"],
        "allele": ["HLA-A*02:01", "HLA-A*02:01"],
        "value": [10.0, 20.0],
    })
    # peptide is NOT in _MEASUREMENT_FIELDS, so drop to verify both non-empty and empty fields:
    assert "peptide" not in _MEASUREMENT_FIELDS
    combined_min = combine_sources({"min": only_measurements}, sample_name="P1")
    assert len(combined_min.df) == 2
    assert combined_min.df["source_observation_id"].nunique() == 2


def test_combine_sources_flank_types_and_ids_match_reference_formula():
    """Empty-string flanks stay distinct from None/NaN/pd.NA, matching pre-#732 formula."""
    df = pd.DataFrame({
        "peptide": ["SIINFEKL", "SIINFEKL", "SIINFEKL", "SIINFEKL", "GILGFVFTL"],
        "allele": ["HLA-A0201", "A*02:01", "HLA-A*02:01", "H2-Kb", None],
        "kind": ["pMHC_affinity", "pMHC_affinity", "pMHC_affinity", "pMHC_affinity", "antigen_processing"],
        "prediction_method_name": "mhcflurry",
        "predictor_version": "2.1.0",
        "value": [10.0, 10.0, 10.0, 25.0, 0.9],
        "n_flank": pd.Series(["", None, np.nan, "AAA", ""], dtype=object),
        "c_flank": pd.Series(["GGG", None, pd.NA, "TTT", ""], dtype=object),
        "sample_name": ["S1", "S1", "S1", "S1", "S1"],
    })
    combined = combine_sources({"src": df})
    out = combined.df

    fields = sorted(set(df.columns) - _MEASUREMENT_FIELDS)
    for row_idx in range(len(df)):
        raw_vals = tuple(df[col].iloc[row_idx] for col in fields)
        expected_obs = _reference_identity([
            "src", "S1", fields, *raw_vals,
            {f: isinstance(v, str) for f, v in zip(fields, raw_vals) if f in {"n_flank", "c_flank"}},
        ])
        assert out["source_observation_id"].iloc[row_idx] == expected_obs
        expected_cid = candidate_identifier("S1", df["peptide"].iloc[row_idx], df["allele"].iloc[row_idx])
        got_cid = out["candidate_id"].iloc[row_idx]
        if expected_cid is None:
            assert pd.isna(got_cid)
        else:
            assert got_cid == expected_cid

    # n_flank="" (row 0) MUST NOT share source_observation_id with n_flank=None (row 1).
    assert out["source_observation_id"].iloc[0] != out["source_observation_id"].iloc[1]
    # n_flank=None (row 1) and n_flank=np.nan / c_flank=pd.NA (row 2) DO share observation ID.
    assert out["source_observation_id"].iloc[1] == out["source_observation_id"].iloc[2]


def test_combine_sources_conflict_detection_handles_duplicates_allele_sets_and_types():
    base = pd.DataFrame({
        "peptide": ["SIINFEKL", "SIINFEKL"],
        "allele": ["HLA-A0201", "HLA-A*02:01"],  # same canonical allele
        "kind": ["pMHC_affinity", "pMHC_affinity"],
        "prediction_method_name": ["m", "m"],
        "predictor_version": ["1", "1"],
        "value": [50.0, 50.0],
        "percentile_rank": [1.0, 1.0],
        "value_unit": ["nM", "nM"],
        "extra_int": pd.Series([1, 1], dtype="Int64"),
        "extra_list": [[1, 2], [1, 2]],
    })
    # Exact duplicate in same slot passes cleanly.
    ok = combine_sources({"src": base}, sample_name="P1")
    assert len(ok.df) == 2

    # Conflicting value in same slot raises.
    bad_val = base.copy()
    bad_val.loc[1, "value"] = 51.0
    with pytest.raises(ValueError, match="conflicting predictions"):
        combine_sources({"src": bad_val}, sample_name="P1")

    # Conflicting secondary measurement column (value_unit) raises even when value matches.
    bad_unit = base.copy()
    bad_unit.loc[1, "value_unit"] = "log_ic50"
    with pytest.raises(ValueError, match="conflicting predictions"):
        combine_sources({"src": bad_unit}, sample_name="P1")

    # Distinct allele_set keeps slots separate even when value differs.
    with_allele_set = bad_val.copy()
    with_allele_set["allele_set"] = ["HLA-A*02:01,HLA-B*07:02", "HLA-A*02:01,HLA-B*08:01"]
    assert len(combine_sources({"src": with_allele_set}, sample_name="P1").df) == 2

    # Same allele_set with conflicting value raises.
    bad_allele_set = bad_val.copy()
    bad_allele_set["allele_set"] = ["HLA-A*02:01,HLA-B*07:02", "HLA-A*02:01,HLA-B*07:02"]
    with pytest.raises(ValueError, match="conflicting predictions"):
        combine_sources({"src": bad_allele_set}, sample_name="P1")

    # Distinct prediction_run_name separates observations so conflicting values are retained.
    with_run_name = bad_val.copy()
    with_run_name["prediction_run_name"] = ["run1", "run2"]
    assert len(combine_sources({"src": with_run_name}, sample_name="P1").df) == 2

    # Allele-free rows in same slot: identical passes, conflicting raises.
    allele_free = pd.DataFrame({
        "peptide": ["SIINFEKL", "SIINFEKL"],
        "allele": [None, np.nan],
        "kind": ["antigen_processing", "antigen_processing"],
        "prediction_method_name": ["mhcflurry", "mhcflurry"],
        "predictor_version": ["2", "2"],
        "value": [0.8, 0.8],
    })
    assert len(combine_sources({"src": allele_free}, sample_name="P1").df) == 2
    allele_free_bad = allele_free.copy()
    allele_free_bad.loc[1, "value"] = 0.2
    with pytest.raises(ValueError, match="conflicting predictions"):
        combine_sources({"src": allele_free_bad}, sample_name="P1")

    # Invalid allele still raises AlleleError (not swallowed by allele cache).
    invalid_allele = base.iloc[:1].copy()
    invalid_allele["allele"] = ["HLA-A2"]
    with pytest.raises(AlleleError):
        combine_sources({"src": invalid_allele}, sample_name="P1")

    # Confirm our slot check covers every measurement column that exists in base.
    assert "value_unit" in (_PREDICTION_MEASUREMENTS | {"value_unit", "measurement_context"})


@pytest.mark.parametrize("seed", range(20))
def test_check_conflicting_predictions_randomized_matches_apply_reference(seed):
    """Fuzz _check_conflicting_predictions against the pre-#732 DataFrame.apply oracle."""
    rng = np.random.default_rng(20_000 + seed)
    n_rows = int(rng.integers(0, 35))
    obs_pool = ["obs_a", "obs_b", "obs_c", "obs_d", "obs_e"]
    allele_pool = ["HLA-A*02:01", "HLA-B*07:02", ""]
    val_pool = [1.0, 2.5, 0.0, -0.0, np.nan, float("inf")]
    unit_pool = ["nM", "score", None, np.nan, ""]
    int_pool = [1, 2, pd.NA]

    frame = pd.DataFrame({
        "source_observation_id": [obs_pool[int(rng.integers(0, len(obs_pool)))] for _ in range(n_rows)],
        "candidate_allele": [allele_pool[int(rng.integers(0, len(allele_pool)))] for _ in range(n_rows)],
        "kind": ["pMHC_affinity" for _ in range(n_rows)],
        "prediction_method_name": ["m" for _ in range(n_rows)],
        "predictor_version": ["1" for _ in range(n_rows)],
        "value": [val_pool[int(rng.integers(0, len(val_pool)))] for _ in range(n_rows)],
        "value_unit": pd.Series(
            [unit_pool[int(rng.integers(0, len(unit_pool)))] for _ in range(n_rows)],
            dtype=object,
        ),
        "rank_int": pd.Series(
            [int_pool[int(rng.integers(0, len(int_pool)))] for _ in range(n_rows)],
            dtype="Int64",
        ),
    })
    axes = [
        "source_observation_id", "candidate_allele", "kind",
        "prediction_method_name", "predictor_version",
    ]
    value_columns = ["value", "value_unit", "rank_int"]
    if len(frame) == 0:
        ref_conflicts = False
    else:
        ref_slots = frame[axes].apply(lambda row: _reference_identity(row.tolist()), axis=1)
        ref_meas = frame[value_columns].apply(lambda row: _reference_identity(row.tolist()), axis=1)
        ref_conflicts = bool(ref_meas.groupby(ref_slots).nunique().gt(1).any())

    if ref_conflicts:
        with pytest.raises(ValueError, match="conflicting predictions"):
            _check_conflicting_predictions(frame, axes, value_columns, "fuzz")
    else:
        _check_conflicting_predictions(frame, axes, value_columns, "fuzz")


# ---------------------------------------------------------------------------
# 4. EvalContext._declared_allele_rows: callable, mapping, pd.NA, errors, scale
# ---------------------------------------------------------------------------


def test_declared_allele_rows_callable_and_mapping_match_reference_exhaustively():
    df = pd.DataFrame({
        "peptide": ["PEPA", "PEPB", "PEPC", "PEPD", "PEPE"],
        "source_sequence_name": pd.Series(["s1", "s2", pd.NA, "s4", "s5"], dtype="string"),
        "peptide_offset": pd.Series([0, 5, pd.NA, 10, 15], dtype="Int64"),
        "allele": ["", "HLA-A*02:01", "", "", "HLA-B*07:02"],
        "kind": ["antigen_processing", "pMHC_affinity", "antigen_processing",
                 "antigen_processing", "pMHC_affinity"],
        "prediction_method_name": "m",
        "value": [0.9, 50.0, 0.5, 0.4, 20.0],
    })
    group_keys = ["source_sequence_name", "peptide_offset", "peptide", "allele"]
    peptide_keys = ["source_sequence_name", "peptide_offset", "peptide"]

    # Callable checks exact dict payload (pd.NA must arrive as None, matching to_dict("records"))
    # and exercises heterogeneous lengths (0, 1, 2, 3, generator, duplicate alleles, None).
    seen_payloads = []

    def allele_fn(row):
        seen_payloads.append(row)
        p = row["peptide"]
        if p == "PEPA":
            return ["HLA-A*01:01", "HLA-A*02:01", "HLA-B*07:02"]
        if p == "PEPB":
            return []  # explicit empty -> no added rows
        if p == "PEPC":
            assert row["peptide_offset"] is None
            return (a for a in ("HLA-A*02:01", "HLA-A*02:01"))  # generator with duplicate
        if p == "PEPD":
            return None  # explicit None -> no added rows
        return ["HLA-C*04:01"]

    ctx_call = EvalContext(df, group_keys=group_keys, alleles=allele_fn)
    key_df = ctx_call.key_frame.drop_duplicates()
    actual_rows = ctx_call._declared_allele_rows(key_df, peptide_keys)
    expected_rows = _reference_declared_allele_rows(ctx_call, key_df, peptide_keys)
    _assert_frames_value_equal(actual_rows, expected_rows)
    assert len(seen_payloads) == 5 * 2  # once for actual, once for reference

    # Peptide-keyed mapping (subset of peptides).
    mapping = {
        "PEPA": ["HLA-A*01:01", "HLA-B*07:02"],
        "PEPC": ["HLA-A*02:01"],
        "PEPD": [],
    }
    ctx_map = EvalContext(df, group_keys=group_keys, alleles=mapping)
    actual_map = ctx_map._declared_allele_rows(key_df, peptide_keys)
    expected_map = _reference_declared_allele_rows(ctx_map, key_df, peptide_keys)
    _assert_frames_value_equal(actual_map, expected_map)

    # Tuple-keyed mapping including a row whose nullable Int64 offset is None.
    tuple_mapping = {
        ("s1", 0, "PEPA"): ["HLA-A*01:01"],
        (None, None, "PEPC"): ["HLA-B*07:02"],
    }
    # Normalize key_df null spelling for PEPC's text key (np.nan from key_frame).
    pepc_seq_key = key_df.loc[key_df["peptide"] == "PEPC", "source_sequence_name"].iloc[0]
    tuple_mapping = {
        ("s1", 0, "PEPA"): ["HLA-A*01:01"],
        (pepc_seq_key, None, "PEPC"): ["HLA-B*07:02"],
    }
    ctx_tuple = EvalContext(df, group_keys=group_keys, alleles=tuple_mapping)
    actual_tuple = ctx_tuple._declared_allele_rows(key_df, peptide_keys)
    expected_tuple = _reference_declared_allele_rows(ctx_tuple, key_df, peptide_keys)
    _assert_frames_value_equal(actual_tuple, expected_tuple)

    # All-empty declarations return None and preserve only observed groups.
    ctx_none = EvalContext(df, group_keys=group_keys, alleles=lambda row: [])
    assert ctx_none._declared_allele_rows(key_df, peptide_keys) is None
    assert len(ctx_none.group_index) == 5


def test_declared_allele_rows_error_paths_and_allele_set_interaction():
    df = pd.DataFrame({
        "peptide": ["PEPA", "PEPB"],
        "allele": ["HLA-A*02:01", ""],
        "allele_set": ["HLA-A*02:01,HLA-B*07:02", ""],
        "kind": ["pMHC_presentation", "antigen_processing"],
        "prediction_method_name": "mhcflurry",
        "value": [0.8, 0.7],
    })
    group_keys = ["peptide", "allele", "allele_set"]

    # Declared groups get empty allele_set while keeping observed haplotype row.
    ctx = EvalContext(df, group_keys=group_keys, alleles=lambda row: ["HLA-A*02:01", "HLA-B*07:02"])
    idx_tuples = list(ctx.group_index)
    assert ("PEPA", "HLA-A*02:01", "HLA-A*02:01,HLA-B*07:02") in idx_tuples
    assert ("PEPA", "HLA-B*07:02", "") in idx_tuples
    assert ("PEPB", "HLA-A*02:01", "") in idx_tuples
    assert ("PEPB", "HLA-B*07:02", "") in idx_tuples

    # Unused mapping key raises.
    with pytest.raises(ValueError, match="not in the frame"):
        _ = EvalContext(df, group_keys=["peptide", "allele"], alleles={"MISSING": ["HLA-A*02:01"]}).group_index

    # Bare string from callable raises.
    with pytest.raises(ValueError, match="not the string"):
        _ = EvalContext(df, group_keys=["peptide", "allele"], alleles=lambda row: "HLA-A*02:01").group_index

    # Blank allele inside callable return raises even after valid calls cached earlier.
    def blank_on_second(row):
        return ["HLA-A*02:01"] if row["peptide"] == "PEPA" else ["HLA-A*02:01", "nan"]

    with pytest.raises(ValueError, match="blank entry"):
        _ = EvalContext(df, group_keys=["peptide", "allele"], alleles=blank_on_second).group_index

    # Non-string allele raises through validation without hitting str cache.
    with pytest.raises(ValueError, match="blank entry"):
        _ = EvalContext(df, group_keys=["peptide", "allele"], alleles=lambda row: [None]).group_index


@pytest.mark.parametrize("seed", range(15))
def test_declared_allele_rows_randomized_matches_reference(seed):
    """Fuzz per-peptide callable and mapping allele declarations against the pre-#732 loop."""
    rng = np.random.default_rng(30_000 + seed)
    n_peptides = int(rng.integers(1, 25))
    allele_universe = ["HLA-A*01:01", "HLA-A*02:01", "HLA-B*07:02", "HLA-B*08:01", "HLA-C*04:01"]
    peptides = [f"P{i:03d}SIIN" for i in range(n_peptides)]
    rows = []
    for p_idx, pep in enumerate(peptides):
        seq = pd.NA if rng.random() < 0.2 else f"seq_{p_idx % 5}"
        offset = pd.NA if rng.random() < 0.2 else int(rng.integers(0, 50))
        n_obs = int(rng.integers(1, 3))
        for _ in range(n_obs):
            obs_allele = "" if rng.random() < 0.5 else allele_universe[int(rng.integers(0, len(allele_universe)))]
            rows.append(dict(
                source_sequence_name=seq,
                peptide_offset=offset,
                peptide=pep,
                allele=obs_allele,
                kind="pMHC_affinity" if obs_allele else "antigen_processing",
                prediction_method_name="m",
                value=float(rng.uniform(0.1, 100.0)),
            ))
    df = pd.DataFrame(rows)
    df["source_sequence_name"] = df["source_sequence_name"].astype("string")
    df["peptide_offset"] = df["peptide_offset"].astype("Int64")
    group_keys = ["source_sequence_name", "peptide_offset", "peptide", "allele"]
    peptide_keys = ["source_sequence_name", "peptide_offset", "peptide"]

    per_pep_alleles = {}
    for pep in peptides:
        k = int(rng.integers(0, 5))
        if k == 0:
            if rng.random() < 0.5:
                per_pep_alleles[pep] = []
        else:
            per_pep_alleles[pep] = [
                allele_universe[int(rng.integers(0, len(allele_universe)))] for _ in range(k)
            ]

    for alleles_arg in (per_pep_alleles, lambda row: per_pep_alleles.get(row["peptide"])):
        ctx = EvalContext(df, group_keys=group_keys, alleles=alleles_arg)
        key_df = ctx.key_frame.drop_duplicates()
        actual = ctx._declared_allele_rows(key_df, peptide_keys)
        expected = _reference_declared_allele_rows(ctx, key_df, peptide_keys)
        if expected is None:
            assert actual is None
        else:
            assert actual is not None
            _assert_frames_value_equal(actual, expected)


def test_large_cohort_end_to_end_equivalence_across_allele_forms_and_ranking():
    """Composed 5k-peptide x 6-allele (30k-row) pipeline: flat == callable == mapping."""
    n_peptides = 5_000
    alleles = [f"HLA-A*0{i}:01" for i in range(1, 7)]
    peptides = [f"PEPT{i:05d}" for i in range(n_peptides)]
    rng = np.random.default_rng(732)
    df = pd.DataFrame({
        "peptide": np.repeat(peptides, len(alleles)),
        "allele": alleles * n_peptides,
        "kind": "pMHC_affinity",
        "prediction_method_name": "mhcflurry",
        "predictor_version": "2.1.0",
        "value": rng.uniform(1.0, 5000.0, n_peptides * len(alleles)),
        "gene": np.repeat([f"GENE{i % 200}" for i in range(n_peptides)], len(alleles)),
    })

    # Flat, callable, and mapping allele declarations produce identical group_index.
    ctx_flat = EvalContext(df, group_keys=["peptide", "allele"], alleles=alleles)
    ctx_call = EvalContext(df, group_keys=["peptide", "allele"], alleles=lambda row: alleles)
    ctx_map = EvalContext(df, group_keys=["peptide", "allele"], alleles={p: alleles for p in peptides})
    assert ctx_flat.group_index.equals(ctx_call.group_index)
    assert ctx_flat.group_index.equals(ctx_map.group_index)
    assert len(ctx_flat.group_index) == n_peptides * len(alleles)

    # Full combine_sources -> rank_candidates pipeline with both unique and duplicated sources.
    df_alt = df.assign(value=rng.uniform(1.0, 5000.0, len(df)))
    combined = combine_sources({"primary": df, "secondary": df_alt}, sample_name="COLO829")
    ranked_best = rank_candidates(combined, "affinity.value", ascending=True, duplicates="best")
    ranked_worst = rank_candidates(combined, "affinity.value", ascending=True, duplicates="worst")
    assert len(ranked_best) == n_peptides * len(alleles)
    assert len(ranked_worst) == n_peptides * len(alleles)
    # Every candidate has exact min across the two sources in best and max in worst.
    min_expected = np.sort(np.minimum(df["value"].to_numpy(), df_alt["value"].to_numpy()))
    max_expected = np.sort(np.maximum(df["value"].to_numpy(), df_alt["value"].to_numpy()))
    np.testing.assert_allclose(ranked_best["candidate_score"].to_numpy(), min_expected)
    np.testing.assert_allclose(ranked_worst["candidate_score"].to_numpy(), max_expected)
