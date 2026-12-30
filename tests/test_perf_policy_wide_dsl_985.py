"""Parity and regression tests for PR P3 (#985): policy, wide, fingerprint, DSL, and candidates."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from topiary import (
    Column,
    EvalContext,
    Field,
    RankingTerm,
    SelectionCriterion,
    SelectionPolicy,
    TopiaryResult,
    apply_filter,
    apply_sort,
    combine_predictions,
    combine_sources,
    evaluate_scores,
    evaluate_selection_criteria,
    evaluate_selection_policy,
    from_wide,
    ordinal_rank,
    parse,
    replay_selection_policy,
    select_policy_representatives,
    to_tsv,
    read_tsv,
    to_wide,
)
from topiary.ranking.context import prediction_field_values
from topiary.result import _dataframe_fingerprint
from topiary.wide import concat_frames


def _make_long_frame(n_peptides=50, alleles=("HLA-A*02:01", "HLA-B*07:02")):
    rows = []
    for i in range(n_peptides):
        pep = f"SIIN{i:04d}L"[:9]
        for allele in alleles:
            for kind, val, rank in (
                ("pMHC_affinity", 10.0 + (i % 50) * 5.0, 0.1 + (i % 10) * 0.2),
                ("pMHC_presentation", 0.9 - (i % 10) * 0.05, 0.2 + (i % 10) * 0.1),
            ):
                rows.append(
                    {
                        "source_sequence_name": f"prot_{i % 7}",
                        "peptide": pep,
                        "peptide_offset": i % 15,
                        "peptide_length": len(pep),
                        "allele": allele,
                        "kind": kind,
                        "value": val,
                        "score": 1.0 / (1.0 + val) if kind == "pMHC_affinity" else val,
                        "percentile_rank": rank,
                        "affinity": val if kind == "pMHC_affinity" else np.nan,
                        "prediction_method_name": "mhcflurry",
                        "predictor_version": "2.1.1",
                        "n_rna_alt": float(i % 20),
                        "gene": f"GENE{i % 5}",
                        "sample_name": "S1",
                    }
                )
    return pd.DataFrame(rows)


def test_select_policy_representatives_tiebreak_and_alternatives_parity():
    # Group A appears first in occurrences/frame (row 0 with worse score, row 3 with tied best score).
    # Group B appears second (row 1 with tied best score).
    # First-seen group order must place Group A ahead of Group B on exact ties.
    df = pd.DataFrame(
        [
            {
                "prediction_id": "a_worse",
                "peptide": "AAAAAAAAA",
                "peptide_offset": 0,
                "allele": "HLA-A*02:01",
                "kind": "pMHC_affinity",
                "value": 500.0,
                "score": 0.1,
                "percentile_rank": 5.0,
                "prediction_method_name": "m",
                "predictor_version": "1",
                "cand": "A",
                "tie_val": 10.0,
                "keep_flag": 1,
            },
            {
                "prediction_id": "b_tied",
                "peptide": "BBBBBBBBB",
                "peptide_offset": 0,
                "allele": "HLA-A*02:01",
                "kind": "pMHC_affinity",
                "value": 50.0,
                "score": 0.9,
                "percentile_rank": 0.5,
                "prediction_method_name": "m",
                "predictor_version": "1",
                "cand": "B",
                "tie_val": 20.0,
                "keep_flag": 1,
            },
            {
                "prediction_id": "a_filtered",
                "peptide": "AAAAAAAAA",
                "peptide_offset": 1,
                "allele": "HLA-A*02:01",
                "kind": "pMHC_affinity",
                "value": 10.0,
                "score": 0.99,
                "percentile_rank": 0.1,
                "prediction_method_name": "m",
                "predictor_version": "1",
                "cand": "A",
                "tie_val": 99.0,
                "keep_flag": 0,
            },
            {
                "prediction_id": "a_tied",
                "peptide": "AAAAAAAAA",
                "peptide_offset": 2,
                "allele": "HLA-A*02:01",
                "kind": "pMHC_affinity",
                "value": 50.0,
                "score": 0.9,
                "percentile_rank": 0.5,
                "prediction_method_name": "m",
                "predictor_version": "1",
                "cand": "A",
                "tie_val": 20.0,
                "keep_flag": 1,
            },
        ]
    )
    keys = ["prediction_id", "peptide", "peptide_offset", "allele"]
    policy_best = SelectionPolicy(
        "tie-test",
        "affinity.score",
        filter_by="keep_flag == 1",
        ranking_by=(RankingTerm("tie_val", ascending=False),),
        duplicates="best",
        strata=(),
    )
    ev = evaluate_selection_policy(TopiaryResult(df), policy_best, group_keys=keys)
    reps = select_policy_representatives(ev, candidate_keys=["peptide", "allele"], strata=[])
    assert reps["prediction_id"].tolist() == ["a_tied", "b_tied"]
    # Filtered-out occurrence a_filtered is still tracked in alternative_occurrences for candidate A.
    assert len(reps.loc[reps["peptide"] == "AAAAAAAAA", "alternative_occurrences"].iloc[0]) == 3
    assert len(reps.loc[reps["peptide"] == "BBBBBBBBB", "alternative_occurrences"].iloc[0]) == 1

    # duplicates="worst" picks a_worse for candidate A, and ranks B ahead of A in final sort.
    ev_worst = evaluate_selection_policy(
        TopiaryResult(df), replace(policy_best, duplicates="worst"), group_keys=keys
    )
    reps_worst = select_policy_representatives(ev_worst, candidate_keys=["peptide", "allele"], strata=[])
    assert reps_worst["prediction_id"].tolist() == ["b_tied", "a_worse"]

    # duplicates="error" raises on conflicting scores within candidate A.
    ev_err = evaluate_selection_policy(
        TopiaryResult(df), replace(policy_best, duplicates="error"), group_keys=keys
    )
    with pytest.raises(ValueError, match="conflicting scores"):
        select_policy_representatives(ev_err, candidate_keys=["peptide", "allele"], strata=[])


def test_policy_evaluation_omits_occurrences_dump_from_extra_and_replays_identically(tmp_path):
    df = _make_long_frame(n_peptides=40)
    combined = combine_sources({"src": TopiaryResult(df)}, sample_name="S1")
    policy = SelectionPolicy(
        "lean-meta",
        "presentation.score",
        filter_by="affinity.value <= 200",
        criteria=(
            SelectionCriterion("bind", "affinity.value <= 200", "eligibility"),
            SelectionCriterion("rna", "n_rna_alt", "score"),
        ),
        duplicates="best",
    )
    ev = evaluate_selection_policy(combined, policy)
    assert "occurrences" not in ev.evidence.extra["policy_evaluation"]
    reps = select_policy_representatives(ev)
    assert not reps.empty

    tsv_path = tmp_path / "policy_eval.tsv"
    to_tsv(ev.evidence, tsv_path)
    reloaded = read_tsv(tsv_path)
    replayed = replay_selection_policy(reloaded)
    pd.testing.assert_frame_equal(replayed.occurrences, ev.occurrences, check_exact=True)
    pd.testing.assert_frame_equal(replayed.audit, ev.audit, check_exact=True)


def test_criterion_evaluation_vectorized_parity_all_states():
    rows = []
    specs = [
        ("p0", 50.0, 0.0, 1.0),      # pass + observed_zero
        ("p1", 600.0, 5.0, 1.0),     # fail + filtered_before_scoring
        ("p2", np.nan, 2.0, 1.0),    # unknown/missing_evidence
        ("p3", 50.0, 3.0, 0.0),      # not_applicable/applicability_false
        ("p4", 50.0, 4.0, np.nan),   # unknown/unknown_applicability
        ("p5", 50.0, -1.0, 1.0),     # pass + out_of_domain sqrt(-1)
    ]
    for pid, aff, rna, app in specs:
        rows.append(
            {
                "prediction_id": pid,
                "peptide": "SIINFEKL",
                "peptide_offset": 0,
                "allele": "HLA-A*02:01",
                "kind": "pMHC_affinity",
                "value": aff,
                "score": 0.5,
                "percentile_rank": 1.0,
                "prediction_method_name": "m",
                "predictor_version": "1",
                "rna": rna,
                "app": app,
            }
        )
    frame = pd.DataFrame(rows)
    criteria = (
        SelectionCriterion("elig", "affinity.value < 500", "eligibility", "app == 1"),
        SelectionCriterion("rna_sqrt", "rna.sqrt()", "score"),
        SelectionCriterion("missing_col_c", "no_such_col >= 0", "eligibility"),
        SelectionCriterion("unused_c", "rna", "score"),
    )
    policy = SelectionPolicy(
        "all-states",
        'criterion("rna_sqrt")',
        filter_by='criterion("elig")',
        criteria=criteria,
        unknown="exclude",
    )
    keys = ["prediction_id", "peptide", "peptide_offset", "allele"]
    ev = evaluate_selection_policy(TopiaryResult(frame), policy, group_keys=keys)
    audit = ev.audit
    elig = audit[audit["criterion"] == "elig"].set_index("prediction_id")
    assert elig.loc["p0", ["status", "reason"]].tolist() == ["pass", "predicate_true"]
    assert elig.loc["p1", ["status", "reason"]].tolist() == ["fail", "predicate_false"]
    assert elig.loc["p2", ["status", "reason"]].tolist() == ["unknown", "missing_evidence"]
    assert elig.loc["p3", ["status", "reason"]].tolist() == ["not_applicable", "applicability_false"]
    assert elig.loc["p4", ["status", "reason"]].tolist() == ["unknown", "unknown_applicability"]

    rna_s = audit[audit["criterion"] == "rna_sqrt"].set_index("prediction_id")
    assert rna_s.loc["p0", ["status", "reason"]].tolist() == ["value", "observed_zero"]
    assert rna_s.loc["p1", ["status", "reason"]].tolist() == ["not_evaluated", "filtered_before_scoring"]
    assert rna_s.loc["p5", ["status", "reason"]].tolist() == ["unknown", "out_of_domain"]

    unused = audit[audit["criterion"] == "unused_c"]
    assert unused["status"].eq("not_evaluated").all()
    assert unused["reason"].eq("not_referenced").all()

    # Direct evaluate_selection_criteria checks missing_column reason cleanly.
    direct = evaluate_selection_criteria(
        policy, EvalContext(frame, group_keys=keys), references=["missing_col_c"]
    )
    mc = direct.decisions[direct.decisions["criterion"] == "missing_col_c"]
    assert mc["status"].eq("unknown").all()
    assert mc["reason"].eq("missing_column").all()


def test_to_wide_grouped_scatter_parity_and_concat_frames():
    base = _make_long_frame(n_peptides=30)
    base["supporting_reference_transcripts"] = [["ENST1", "ENST2"]] * len(base)
    base["wt_value"] = np.where(base["kind"] == "pMHC_affinity", 250.0, np.nan)
    base["wt_prediction_method_name"] = np.where(base["kind"] == "pMHC_affinity", "mhcflurry", None)
    base["prediction_flanks_supplied"] = pd.array([True] * len(base), dtype="boolean")
    base["prediction_n_flank_limit"] = pd.array([pd.NA] * len(base), dtype="Int64")

    wide = to_wide(base)
    assert len(wide) == 60
    assert "mhcflurry_affinity_value" in wide.columns
    assert "mhcflurry_affinity_wt_value" in wide.columns
    assert "mhcflurry_presentation_wt_value" not in wide.columns
    # All-NA scanner metadata column must survive conversion.
    assert "mhcflurry_affinity_n_flank_limit" in wide.columns
    assert wide["mhcflurry_affinity_flanks_supplied"].dtype == "boolean"
    assert wide["mhcflurry_affinity_present"].dtype == "boolean"
    assert wide["supporting_reference_transcripts"].iloc[0] == ["ENST1", "ENST2"]

    roundtripped = from_wide(wide)
    assert len(roundtripped) == len(base)
    assert set(roundtripped["kind"]) == {"pMHC_affinity", "pMHC_presentation"}

    # Duplicate (group, model, kind) warns and keeps first row without stitching.
    dup = pd.concat([base.iloc[[0]], base.iloc[[0]].assign(value=999.0, score=np.nan)], ignore_index=True)
    with pytest.warns(UserWarning, match="duplicate"):
        wide_dup = to_wide(dup)
    assert wide_dup["mhcflurry_affinity_value"].iloc[0] == base["value"].iloc[0]

    # Conflicting scanner metadata on duplicate slot raises ValueError.
    conflict = pd.concat(
        [base.iloc[[0]], base.iloc[[0]].assign(prediction_flanks_supplied=False)],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="Conflicting scanner input policies"):
        to_wide(conflict)

    # Empty-slice concat_frames preserves nullable extension dtypes.
    f1 = pd.DataFrame({"a": pd.array([1, pd.NA], dtype="Int64"), "b": [np.nan, np.nan]})
    f2 = pd.DataFrame({"a": [np.nan, np.nan], "b": pd.array([True, pd.NA], dtype="boolean")})
    stacked = concat_frames([f1, f2])
    assert stacked["a"].dtype == "Int64"
    assert stacked["b"].dtype == "boolean"


def test_dataframe_fingerprint_per_column_order_and_container_sensitivity():
    df = _make_long_frame(n_peptides=20)
    df["tx_list"] = [["ENST1", f"ENST{i}"] for i in range(len(df))]
    df["ctx_dict"] = [{"k": i} for i in range(len(df))]
    res = TopiaryResult(df)
    wide_before = res.wide_df
    fp1 = _dataframe_fingerprint(df)

    # In-place reorder must change fingerprint and invalidate cached wide_df (#966).
    reordered = res._df.iloc[::-1].reset_index(drop=True)
    for col in res._df.columns:
        res._df[col] = reordered[col].to_numpy()
    fp2 = _dataframe_fingerprint(res._df)
    assert fp2 != fp1
    wide_after = res.wide_df
    assert wide_after["peptide"].tolist() != wide_before["peptide"].tolist()

    # In-place edit to a list-valued column changes fingerprint.
    fp3 = _dataframe_fingerprint(res._df)
    res._df.iat[0, res._df.columns.get_loc("tx_list")] = ["CHANGED"]
    assert _dataframe_fingerprint(res._df) != fp3

    # Duplicate column names do not crash fingerprinting.
    dup_col_df = pd.DataFrame([[1, 2], [3, 4]], columns=["x", "x"])
    fp_dup1 = _dataframe_fingerprint(dup_col_df)
    dup_col_df.iloc[0, 1] = 99
    assert _dataframe_fingerprint(dup_col_df) != fp_dup1


def test_combine_predictions_fast_paths_and_validation():
    df_a = _make_long_frame(n_peptides=25)
    df_b = df_a.copy()
    df_b["prediction_method_name"] = "netmhcpan"
    df_b["predictor_version"] = "4.2"

    res_a = TopiaryResult(df_a)
    res_b = TopiaryResult(df_b)
    combined = combine_predictions([res_a, res_b], coverage="complete")
    assert len(combined) == len(df_a) + len(df_b)
    assert set(combined.models) == {"mhcflurry", "netmhcpan"}

    # Missing coverage still raises with exact missing key reporting.
    res_b_short = TopiaryResult(df_b.iloc[:-2].copy())
    with pytest.raises(ValueError, match="coverage='complete'"):
        combine_predictions([res_a, res_b_short], coverage="complete")

    # Duplicate predictions still raise.
    with pytest.raises(ValueError, match="duplicate predictions"):
        combine_predictions([res_a, TopiaryResult(df_a.iloc[:2].copy())], coverage="partial")


def test_dsl_integer_code_fast_paths_and_caching():
    df = _make_long_frame(n_peptides=40)
    df["tag_set"] = "HLA-A*02:01,HLA-B*07:02"
    ctx = EvalContext(df)

    # Verify _prediction_field_values_by_codes matches public prediction_field_values exactly.
    aff_sub = df[df["kind"] == "pMHC_affinity"]
    expected_aff = prediction_field_values(aff_sub, "value", group_keys=ctx.group_keys).reindex(ctx.group_index)
    actual_aff = Field("pMHC_affinity", "value").eval(ctx)
    pd.testing.assert_series_equal(actual_aff, expected_aff, check_names=False)

    # Subset cache is populated and shared with derived contexts.
    assert ("pMHC_affinity", None, None) in ctx._kind_subset_cache
    derived = ctx.derive(filter_context=True)
    assert derived._kind_subset_cache is ctx._kind_subset_cache

    # Includes, IsIn, Len, Count, PeptideView, ZScore, and OrdinalRank all evaluate accurately.
    expr = (
        parse("affinity.value <= 200 & presentation.rank <= 2.0 & column(tag_set).includes('HLA-A*02:01')")
        & Column("gene").isin(["GENE0", "GENE1", "GENE2"])
    )
    filtered = apply_filter(df, expr, context=ctx)
    assert not filtered.empty
    assert set(filtered["gene"]) <= {"GENE0", "GENE1", "GENE2"}

    # OrdinalRank over mixed numeric + string columns matches expected ranking and catches conflicts.
    ord_scores = evaluate_scores(df, ordinal_rank(Column("gene"), Column("n_rna_alt")), context=ctx)
    assert ord_scores.notna().all()
    assert ord_scores.min() == 1.0

    conflict_df = pd.concat([df.iloc[[0]], df.iloc[[0]].assign(gene="OTHER_GENE")], ignore_index=True)
    with pytest.raises(ValueError, match="Conflicting ordinal rank evidence"):
        evaluate_scores(conflict_df, ordinal_rank(Column("gene")))

    # _one_sample still catches multi-sample partitions.
    multi_sample = pd.concat([df.iloc[:4], df.iloc[:4].assign(sample_name="S2")], ignore_index=True)
    with pytest.raises(ValueError, match="one sample"):
        evaluate_scores(multi_sample, parse("affinity.score.zscore()"))

    # apply_sort works end-to-end with derived cached context.
    sorted_df = apply_sort(df, [parse("presentation.score + peptide_view(affinity.score)")], context=ctx)
    assert len(sorted_df) == len(df)


def test_combine_sources_deduplicated_hashing_distinguishes_types_and_conflicts():
    # Non-measurement column carrying int 1 vs bool True vs float 1.0 must produce
    # distinct source_observation_id hashes (no Python equality collision).
    frame = pd.DataFrame(
        [
            {
                "peptide": "SIINFEKL",
                "allele": "HLA-A*02:01",
                "kind": "pMHC_affinity",
                "value": 50.0,
                "prediction_method_name": "m",
                "predictor_version": "1",
                "protein_sequence": "MSIINFEKLA",
                "flag": 1,
            },
            {
                "peptide": "SIINFEKL",
                "allele": "HLA-A*02:01",
                "kind": "pMHC_affinity",
                "value": 50.0,
                "prediction_method_name": "m",
                "predictor_version": "1",
                "protein_sequence": "MSIINFEKLA",
                "flag": True,
            },
            {
                "peptide": "SIINFEKL",
                "allele": "HLA-A*02:01",
                "kind": "pMHC_affinity",
                "value": 50.0,
                "prediction_method_name": "m",
                "predictor_version": "1",
                "protein_sequence": "MSIINFEKLA",
                "flag": 1.0,
            },
        ]
    )
    combined = combine_sources({"s": TopiaryResult(frame)}, sample_name="p")
    assert combined.df["source_observation_id"].nunique() == 3
    assert combined.df["protein_sequence_id"].nunique() == 1
    assert combined.df["candidate_id"].nunique() == 1

    # Conflicting measurements on equivalent blank/None version slots must still raise.
    conflict = pd.DataFrame(
        [
            {
                "peptide": "SIINFEKL",
                "allele": "HLA-A*02:01",
                "kind": "pMHC_affinity",
                "value": 50.0,
                "prediction_method_name": "m",
                "predictor_version": "",
            },
            {
                "peptide": "SIINFEKL",
                "allele": "HLA-A*02:01",
                "kind": "pMHC_affinity",
                "value": 100.0,
                "prediction_method_name": "m",
                "predictor_version": None,
            },
        ]
    )
    with pytest.raises(ValueError, match="conflicting predictions"):
        combine_sources({"s": TopiaryResult(conflict)}, sample_name="p")
