"""Regression tests for ranking DSL, policy evaluation, and wide-table correctness bugs (#981)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from topiary import (
    Affinity,
    Aromaticity,
    Column,
    Count,
    EvalContext,
    Len,
    Presentation,
    RankingTerm,
    SelectionCriterion,
    SelectionPolicy,
    TopiaryResult,
    apply_filter,
    apply_sort,
    evaluate_scores,
    evaluate_selection_policy,
    mhc_gene,
    parse,
    peptide_view,
    resolve_default_versions,
    select_policy_representatives,
    to_wide,
)
from topiary.ranking import Processing

GK = ["peptide", "allele"]


def test_default_versions_filters_per_method_and_handles_multi_method_maps_981():
    """default_versions filters each method independently without dropping other methods (#981)."""
    df = pd.DataFrame([
        dict(
            peptide="SIINFEKL", allele="HLA-A*02:01", kind="pMHC_affinity",
            value=50.0, score=0.9, prediction_method_name="netmhcpan", predictor_version="4.1b",
        ),
        dict(
            peptide="SIINFEKL", allele="HLA-A*02:01", kind="pMHC_affinity",
            value=30.0, score=0.95, prediction_method_name="netmhcpan", predictor_version="4.2",
        ),
        dict(
            peptide="GILGFVFTL", allele="HLA-A*02:01", kind="pMHC_affinity",
            value=80.0, score=0.85, prediction_method_name="mhcflurry", predictor_version="2.1",
        ),
    ])

    # Single-method default_versions must keep mhcflurry rows intact
    single_ctx = EvalContext(
        df, group_keys=GK, default_versions={("pMHC_affinity", "netmhcpan"): "4.2"}
    )
    scores_single = Affinity.value.eval(single_ctx)
    assert scores_single.loc[("SIINFEKL", "HLA-A*02:01")] == pytest.approx(30.0)
    assert scores_single.loc[("GILGFVFTL", "HLA-A*02:01")] == pytest.approx(80.0)

    # Multi-method map returned by resolve_default_versions(df) must also resolve cleanly
    df_multi = pd.concat(
        [
            df,
            pd.DataFrame([
                dict(
                    peptide="GILGFVFTL", allele="HLA-A*02:01", kind="pMHC_affinity",
                    value=120.0, score=0.75, prediction_method_name="mhcflurry", predictor_version="2.0",
                ),
            ]),
        ],
        ignore_index=True,
    )
    resolved = resolve_default_versions(df_multi)
    assert len(resolved) == 2
    multi_ctx = EvalContext(df_multi, group_keys=GK, default_versions=resolved)
    scores_multi = Affinity.value.eval(multi_ctx)
    assert scores_multi.loc[("SIINFEKL", "HLA-A*02:01")] == pytest.approx(30.0)
    assert scores_multi.loc[("GILGFVFTL", "HLA-A*02:01")] == pytest.approx(80.0)

    # Whitespace-only version spelling differences must not raise Ambiguous
    ws_df = pd.DataFrame([
        dict(
            peptide="SIINFEKL", allele="HLA-A*02:01", kind="pMHC_affinity",
            value=50.0, score=0.9, prediction_method_name="netmhcpan", predictor_version="4.1b",
        ),
        dict(
            peptide="SIINFEKL", allele="HLA-A*02:01", kind="pMHC_affinity",
            value=50.0, score=0.9, prediction_method_name="netmhcpan", predictor_version=" 4.1b ",
        ),
    ])
    assert Affinity.value.eval(EvalContext(ws_df, group_keys=GK)).iloc[0] == pytest.approx(50.0)


def test_binop_coerces_bool_and_nullable_boolean_operands_to_float_981():
    """(cond1) + (cond2) counts hits as 2.0 (not True) and (cond1) - (cond2) works (#981)."""
    df = pd.DataFrame([
        dict(peptide="P1", allele="A", kind="pMHC_affinity", value=100.0, percentile_rank=1.0, prediction_method_name="m"),
        dict(peptide="P1", allele="A", kind="pMHC_presentation", value=0.9, percentile_rank=0.5, prediction_method_name="m"),
        dict(peptide="P2", allele="A", kind="pMHC_affinity", value=100.0, percentile_rank=1.0, prediction_method_name="m"),
        dict(peptide="P2", allele="A", kind="pMHC_presentation", value=0.1, percentile_rank=10.0, prediction_method_name="m"),
        dict(peptide="P3", allele="A", kind="pMHC_affinity", value=900.0, percentile_rank=20.0, prediction_method_name="m"),
    ])

    add_expr = (Affinity.value <= 500) + (Presentation.rank <= 2)
    sub_expr = (Affinity.value <= 500) - (Presentation.rank <= 2)

    ctx = EvalContext(df, group_keys=GK)
    added = add_expr.eval(ctx)
    subbed = sub_expr.eval(ctx)
    assert added.tolist() == [2.0, 1.0, 0.0]
    assert subbed.tolist() == [0.0, 1.0, 0.0]

    # Nullable boolean under preserve_unknown=True (used by SelectionCriterion)
    unknown_ctx = EvalContext(df, group_keys=GK, preserve_unknown=True)
    added_u = add_expr.eval(unknown_ctx)
    assert added_u.iloc[0] == pytest.approx(2.0)
    assert added_u.iloc[1] == pytest.approx(1.0)
    assert pd.isna(added_u.iloc[2])

    policy = SelectionPolicy(
        name="hit-count",
        score_by='criterion("hits")',
        criteria=(SelectionCriterion("hits", "(affinity.value <= 500) + (presentation.rank <= 2)", "score"),),
        strata=(),
    )
    ev = evaluate_selection_policy(TopiaryResult(df), policy, group_keys=GK)
    by_pep = ev.occurrences.set_index("peptide")["raw_score"]
    assert by_pep["P1"] == pytest.approx(2.0)
    assert by_pep["P2"] == pytest.approx(1.0)
    assert pd.isna(by_pep["P3"])


def test_comparison_auto_aggregate_evaluates_per_method_without_cross_mixing_981():
    """affinity.value < wt.affinity.value must not compare method A mt against method B wt (#981)."""
    df = pd.DataFrame([
        # Neither method satisfies mt < wt: m1 has 400 vs 200; m2 has 1000 vs 800.
        dict(peptide="BAD", allele="A", kind="pMHC_affinity", value=400.0, wt_value=200.0, prediction_method_name="m1"),
        dict(peptide="BAD", allele="A", kind="pMHC_affinity", value=1000.0, wt_value=800.0, prediction_method_name="m2"),
        # Method m2 genuinely satisfies mt < wt (100 < 800).
        dict(peptide="GOOD", allele="A", kind="pMHC_affinity", value=400.0, wt_value=200.0, prediction_method_name="m1"),
        dict(peptide="GOOD", allele="A", kind="pMHC_affinity", value=100.0, wt_value=800.0, prediction_method_name="m2"),
        # Only m1 scored (failed), m2 absent -> must be False (known fail), not NA.
        dict(peptide="ONE_FAIL", allele="A", kind="pMHC_affinity", value=400.0, wt_value=200.0, prediction_method_name="m1"),
        # Missing wt_value on all methods -> NA under preserve_unknown=True.
        dict(peptide="MISSING", allele="A", kind="pMHC_affinity", value=400.0, wt_value=np.nan, prediction_method_name="m1"),
    ])

    expr = parse("affinity.value < wt.affinity.value")
    filtered = apply_filter(df, expr, group_keys=GK)
    assert filtered["peptide"].unique().tolist() == ["GOOD"]

    # Matches algebraically equivalent subtraction expression
    sub_filtered = apply_filter(df, parse("affinity.value - wt.affinity.value < 0"), group_keys=GK)
    assert sub_filtered["peptide"].unique().tolist() == ["GOOD"]

    # Under preserve_unknown=True: ONE_FAIL is False (not NA), MISSING is NA
    ctx = EvalContext(df, group_keys=GK, filter_context=True, preserve_unknown=True)
    res = expr.eval(ctx)
    assert bool(res.loc[("BAD", "A")]) is False
    assert bool(res.loc[("GOOD", "A")]) is True
    assert bool(res.loc[("ONE_FAIL", "A")]) is False
    assert pd.isna(res.loc[("MISSING", "A")])


def test_evaluate_selection_policy_does_not_reinject_filtered_declared_alleles_981():
    """Filtered-out declared alleles must not leak into score_ctx raw_score or zscore (#981)."""
    df = pd.DataFrame([
        dict(peptide="P1", allele="HLA-A*02:01", kind="pMHC_affinity", value=50.0, score=0.9, prediction_method_name="m"),
        dict(peptide="P1", allele="HLA-B*07:02", kind="pMHC_affinity", value=5000.0, score=0.1, prediction_method_name="m"),
        dict(peptide="P2", allele="HLA-A*02:01", kind="pMHC_affinity", value=200.0, score=0.7, prediction_method_name="m"),
    ])
    policy = SelectionPolicy(
        name="zscore-policy",
        score_by="affinity.score.fillna(0.0).zscore()",
        filter_by="affinity.value <= 500",
        strata=(),
    )
    ev = evaluate_selection_policy(
        TopiaryResult(df),
        policy,
        group_keys=GK,
        alleles=["HLA-A*02:01", "HLA-B*07:02"],
    )
    occ = ev.occurrences.set_index(["peptide", "allele"])
    # Filtered-out (P1, HLA-B*07:02) and (P2, HLA-B*07:02) must have missing raw_score
    # and NOT be re-injected as 0.0 into zscore()
    assert pd.isna(occ.loc[("P1", "HLA-B*07:02"), "raw_score"])
    assert pd.isna(occ.loc[("P1", "HLA-B*07:02"), "score"])
    assert pd.isna(occ.loc[("P2", "HLA-B*07:02"), "raw_score"])
    # With only 2 retained groups (P1=0.9, P2=0.7), exact population z-scores are +1.0 and -1.0
    assert occ.loc[("P1", "HLA-A*02:01"), "raw_score"] == pytest.approx(1.0)
    assert occ.loc[("P2", "HLA-A*02:01"), "raw_score"] == pytest.approx(-1.0)


def test_peptide_view_overlay_named_handles_nan_group_keys_981():
    """PeptideView._overlay_named must preserve allele-restricted values when a group key is NaN (#981)."""
    df = pd.DataFrame([
        dict(
            peptide="SIINFEKL", peptide_offset=np.nan, allele="HLA-A*02:01",
            kind="antigen_processing", value=0.9, score=0.9, prediction_method_name="proc",
        ),
        dict(
            peptide="SIINFEKL", peptide_offset=np.nan, allele="HLA-B*07:02",
            kind="antigen_processing", value=0.2, score=0.2, prediction_method_name="proc",
        ),
    ])
    ctx = EvalContext(
        df,
        group_keys=["peptide", "peptide_offset", "allele"],
    )
    vals = peptide_view(Processing.score).eval(ctx)
    assert vals.iloc[0] == pytest.approx(0.9)
    assert vals.iloc[1] == pytest.approx(0.2)


def test_includes_negation_obeys_de_morgan_and_stated_unknown_981():
    """~Column(...).includes(...) negates after grouping and treats unstated values as unknown (#981)."""
    df = pd.DataFrame([
        # Group G1 has two rows: one contains A, one does not.
        dict(peptide="P1", allele="X", kind="pMHC_affinity", value=10.0, prediction_method_name="m1", allele_set="A,B"),
        dict(peptide="P1", allele="X", kind="pMHC_presentation", value=0.9, prediction_method_name="m2", allele_set="B"),
        # Group G2 has no A on any row.
        dict(peptide="P2", allele="X", kind="pMHC_affinity", value=20.0, prediction_method_name="m1", allele_set="B,C"),
        # Group G3 has unstated allele_set.
        dict(peptide="P3", allele="X", kind="pMHC_affinity", value=30.0, prediction_method_name="m1", allele_set=""),
    ])
    pos_node = Column("allele_set").includes("A")
    neg_node = ~pos_node

    ctx = EvalContext(df, group_keys=GK)
    pos = pos_node.eval(ctx)
    neg = neg_node.eval(ctx)
    assert bool(pos.loc[("P1", "X")]) is True
    assert bool(neg.loc[("P1", "X")]) is False
    assert bool(pos.loc[("P2", "X")]) is False
    assert bool(neg.loc[("P2", "X")]) is True

    # Under preserve_unknown=True, blank "" allele_set is unknown (pd.NA), not False
    ctx_u = EvalContext(df, group_keys=GK, preserve_unknown=True)
    assert pd.isna(pos_node.eval(ctx_u).loc[("P3", "X")])
    assert pd.isna(neg_node.eval(ctx_u).loc[("P3", "X")])

    # Projected groups without backing rows must not pass ~includes
    proj_ctx = EvalContext(df, group_keys=GK, alleles=["X", "Y"])
    assert bool(neg_node.eval(proj_ctx).loc[("P1", "Y")]) is False


def test_select_policy_representatives_preserves_ranking_by_in_final_sort_981():
    """select_policy_representatives applies policy.ranking_by tie-breakers in final candidate order (#981)."""
    df = pd.DataFrame([
        dict(peptide="WEAK", allele="HLA-A*02:01", kind="pMHC_affinity", value=500.0, score=0.5, prediction_method_name="m"),
        dict(peptide="STRONG", allele="HLA-A*02:01", kind="pMHC_affinity", value=10.0, score=0.5, prediction_method_name="m"),
    ])
    policy = SelectionPolicy(
        name="tiebreak",
        score_by="affinity.score",
        ranking_by=(RankingTerm("affinity.value", ascending=True),),
        strata=(),
    )
    ev = evaluate_selection_policy(TopiaryResult(df), policy, group_keys=GK)
    reps = select_policy_representatives(ev, candidate_keys=["peptide", "allele"])
    assert reps["peptide"].tolist() == ["STRONG", "WEAK"]


def test_projected_allele_groups_support_group_key_nodes_and_zscore_981():
    """Projected allele groups evaluate Column('allele'), Len, Count, PeptideProperty, and ZScore(by=Column) (#981)."""
    df = pd.DataFrame([
        dict(
            peptide="SIINFEKL", peptide_length=8, allele="",
            kind="antigen_processing", value=0.8, score=0.8, prediction_method_name="proc",
        ),
        dict(
            peptide="GILGFVFTL", peptide_length=9, allele="",
            kind="antigen_processing", value=0.4, score=0.4, prediction_method_name="proc",
        ),
    ])
    ctx = EvalContext(df, group_keys=GK, alleles=["HLA-A*02:01", "HLA-B*07:02"])
    proj_key = ("SIINFEKL", "HLA-A*02:01")

    assert bool(Column("allele").eq("HLA-A*02:01").eval(ctx).loc[proj_key]) is True
    assert bool(Column("allele").ne("HLA-A*02:01").eval(ctx).loc[proj_key]) is False
    assert bool(mhc_gene.eq("A").eval(ctx).loc[proj_key]) is True
    assert Len().eval(ctx).loc[proj_key] == pytest.approx(8.0)
    assert Count("S").eval(ctx).loc[proj_key] == pytest.approx(1.0)
    assert Aromaticity.eval(ctx).loc[proj_key] == pytest.approx(1.0)

    z = peptide_view(Processing.score).zscore(by=Column("allele")).eval(ctx)
    assert z.loc[("SIINFEKL", "HLA-A*02:01")] == pytest.approx(1.0)
    assert z.loc[("GILGFVFTL", "HLA-A*02:01")] == pytest.approx(-1.0)


def test_to_wide_ignores_blank_versions_and_does_not_stitch_duplicate_rows_981():
    """to_wide ignores unstated blank versions and keeps duplicate fields from the first row only (#981)."""
    # Blank version alongside one stated version must NOT trigger a version collision
    df_blank = pd.DataFrame([
        dict(peptide="SIINFEKL", allele="HLA-A*02:01", kind="pMHC_affinity", value=10.0, score=0.9,
             prediction_method_name="netmhcpan", predictor_version="4.1b"),
        dict(peptide="GILGFVFTL", allele="HLA-A*02:01", kind="pMHC_affinity", value=20.0, score=0.8,
             prediction_method_name="netmhcpan", predictor_version=""),
    ])
    wide_blank = to_wide(df_blank)
    assert "netmhcpan_affinity_value" in wide_blank.columns
    assert not any("netmhcpan__" in c for c in wide_blank.columns)

    # Duplicate (group, model, kind) rows must NOT stitch non-NA fields across rows
    df_dup = pd.DataFrame([
        dict(peptide="SIINFEKL", allele="HLA-A*02:01", kind="pMHC_affinity", value=10.0, score=np.nan,
             prediction_method_name="m"),
        dict(peptide="SIINFEKL", allele="HLA-A*02:01", kind="pMHC_affinity", value=20.0, score=0.9,
             prediction_method_name="m"),
        dict(peptide="GILGFVFTL", allele="HLA-A*02:01", kind="pMHC_affinity", value=30.0, score=0.5,
             prediction_method_name="m"),
    ])
    with pytest.warns(UserWarning, match="1 duplicate"):
        wide_dup = to_wide(df_dup)
    siin = wide_dup.loc[wide_dup["peptide"] == "SIINFEKL"].iloc[0]
    assert siin["m_affinity_value"] == pytest.approx(10.0)
    assert pd.isna(siin["m_affinity_score"])


def test_ranking_and_result_validation_edge_cases_981():
    """Reject invalid sort_direction, FillMissing(bool), missing ZScore column, and stale form on column slice (#981)."""
    df = pd.DataFrame([
        dict(peptide="P1", allele="A", kind="pMHC_affinity", value=100.0, score=0.8, prediction_method_name="m"),
        dict(peptide="P2", allele="A", kind="pMHC_affinity", value=200.0, score=0.4, prediction_method_name="m"),
    ])
    with pytest.raises(ValueError, match="sort_direction must be"):
        apply_sort(df, Affinity.value, sort_direction="ascending", group_keys=GK)

    with pytest.raises(ValueError, match="finite numeric constant"):
        Affinity.value.fillna(True)

    with pytest.raises(ValueError, match="Column 'nope' not found"):
        Affinity.value.zscore(by=Column("nope")).eval(EvalContext(df, group_keys=GK))

    # Near-constant float values where std == 0.0 must return 0.0, not NaN/inf
    const_df = pd.DataFrame([
        dict(peptide="P1", allele="A", kind="pMHC_affinity", value=1.0, prediction_method_name="m"),
        dict(peptide="P2", allele="A", kind="pMHC_affinity", value=1.0, prediction_method_name="m"),
    ])
    assert evaluate_scores(const_df, Affinity.value.zscore(), group_keys=GK).tolist() == [0.0, 0.0]

    # TopiaryResult.__getitem__ redetects form when dropping 'kind'
    res = TopiaryResult(df, form="long")
    subset = res[["peptide", "allele"]]
    assert isinstance(subset, TopiaryResult)
    assert subset.form == "unknown"
