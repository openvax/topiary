"""Tests for #860 (mhc_gene/mhc_species/mhc_class + where), #861 (inv_rank/odds/weighted), #862 (4-quantity vocabulary)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from topiary import (
    ABUNDANCE_VOCABULARY_COLUMNS,
    DEFAULT_HLA_C_WEIGHT,
    DEFAULT_INV_RANK_FLOOR,
    DEFAULT_ODDS_MAX_P,
    LINEAR_MEAN_RIBOSOME_LOAD_UNITS,
    LINEAR_TRANSLATION_RATE_UNITS,
    LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
    LN_TRANSLATION_EFFICIENCY_COLUMN,
    LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN,
    LN_TRANSLATION_EFFICIENCY_UNITS,
    LOG2_TRANSLATION_EFFICIENCY_COLUMN,
    LOG2_TRANSLATION_EFFICIENCY_UNITS,
    PEPTIDE_TPM_COLUMN,
    PROTEIN_ABUNDANCE_COLUMN,
    PROTEIN_SYNTHESIS_RATE_COLUMN,
    RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN,
    RELATIVE_TRANSLATION_WEIGHT_COLUMN,
    RELATIVE_TRANSLATION_WEIGHT_UNITS,
    TRANSLATION_RATE_COLUMN,
    Affinity,
    AlleleClass,
    AlleleGene,
    AlleleSpecies,
    Column,
    EvalContext,
    InvRankAgg,
    InvRankExpr,
    IsIn,
    OddsExpr,
    Presentation,
    TopiaryResult,
    WhereExpr,
    allele_gene_name,
    allele_species_prefix,
    apply_filter,
    attach_protein_synthesis_rate,
    derive_mhc_class,
    derive_mhc_gene,
    derive_mhc_species,
    evaluate_scores,
    geomean,
    hla_c_locus_weight,
    inv_rank,
    inv_rank_geomean,
    inv_rank_mean,
    inv_rank_synthesis_expression,
    load_orfdata_translation_table,
    mean,
    mhc_class,
    mhc_gene,
    mhc_species,
    normalize_transcript_id,
    odds_synthesis_expression,
    predict_protein_synthesis_rate,
    where,
)
from topiary.ranking import parse


def _make_pred_df(rows: list[dict]) -> pd.DataFrame:
    defaults = {
        "kind": "pMHC_presentation",
        "prediction_method_name": "mhcflurry",
        "predictor_version": "2.5.0",
        "source_sequence_name": "src",
        "peptide_offset": 0,
        "peptide_length": 9,
    }
    records = [{**defaults, **r} for r in rows]
    df = pd.DataFrame(records)
    if "peptide" in df.columns and not df.empty:
        df["peptide_length"] = df["peptide"].str.len()
    return df


# ---------------------------------------------------------------------------
# #860: mhcgnomes-backed allele metadata accessors and where()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "allele,expected_gene,expected_species,expected_class",
    [
        ("HLA-A*01:01", "A", "HLA", "I"),
        ("HLA-A*02:01:01:01", "A", "HLA", "I"),
        ("HLA-B*07:02", "B", "HLA", "I"),
        ("HLA-C*03:04", "C", "HLA", "I"),
        ("HLA-E*01:01", "E", "HLA", "I"),
        ("HLA-C*03", "C", "HLA", "I"),
        ("HLA-C*04:09N", "C", "HLA", "I"),
        ("HLA-DRB1*04:05", "DRB1", "HLA", "II"),
        ("HLA-DQA1*01:01/DQB1*06:02", "DQA1/DQB1", "HLA", "II"),
        ("H-2-Kb", "K", "H2", "I"),
        ("H-2-Db", "D", "H2", "I"),
        ("H2-Ld", "L", "H2", "I"),
        ("H2-IAb", "AA/AB", "H2", "II"),
        ("DLA-88*508:01", "88", "DLA", "I"),
        ("DLA-12*001:01", "12", "DLA", "I"),
        ("DLA-64*001:01", "64", "DLA", "I"),
        ("Mamu-A1*001:01", "A1", "Mamu", "I"),
        ("BoLA-T2c", None, "BoLA", "I"),
        ("Patr-C*03:01", "C", "Patr", "I"),
    ],
)
def test_allele_metadata_helpers_cover_human_mouse_dog_and_pairs(
    allele, expected_gene, expected_species, expected_class
):
    assert allele_gene_name(allele) == expected_gene
    assert allele_species_prefix(allele) == expected_species
    s = pd.Series([allele])
    gene_val = derive_mhc_gene(s).iloc[0]
    species_val = derive_mhc_species(s).iloc[0]
    class_val = derive_mhc_class(s).iloc[0]
    if expected_gene is None:
        assert pd.isna(gene_val)
    else:
        assert gene_val == expected_gene
    assert species_val == expected_species
    assert class_val == expected_class


@pytest.mark.parametrize("bad", [None, float("nan"), "", "   ", "not-an-allele", 42])
def test_allele_metadata_helpers_handle_missing_and_unparseable_safely(bad):
    assert allele_gene_name(bad) is None
    assert allele_species_prefix(bad) is None
    s = pd.Series([bad], dtype=object)
    assert pd.isna(derive_mhc_gene(s).iloc[0])
    assert pd.isna(derive_mhc_species(s).iloc[0])
    assert pd.isna(derive_mhc_class(s).iloc[0])


def test_dsl_allele_accessors_and_where_across_species_and_missing():
    df = _make_pred_df([
        {"source_sequence_name": "S1", "peptide": "AAAAAAAAA", "allele": "HLA-A*01:01", "score": 0.9, "percentile_rank": 0.1},
        {"source_sequence_name": "S2", "peptide": "BBBBBBBBB", "allele": "HLA-C*03:04", "score": 0.9, "percentile_rank": 0.1},
        {"source_sequence_name": "S3", "peptide": "CCCCCCCCC", "allele": "H-2-Kb", "score": 0.9, "percentile_rank": 0.1},
        {"source_sequence_name": "S4", "peptide": "DDDDDDDDD", "allele": "H-2-Db", "score": 0.9, "percentile_rank": 0.1},
        {"source_sequence_name": "S5", "peptide": "EEEEEEEEE", "allele": "DLA-88*508:01", "score": 0.9, "percentile_rank": 0.1},
        {"source_sequence_name": "S6", "peptide": "FFFFFFFFF", "allele": "Patr-C*03:01", "score": 0.9, "percentile_rank": 0.1},
        {"source_sequence_name": "S7", "peptide": "GGGGGGGGG", "allele": "not-an-allele", "score": 0.9, "percentile_rank": 0.1},
        {"source_sequence_name": "S8", "peptide": "HHHHHHHHH", "allele": None, "score": 0.9, "percentile_rank": 0.1},
    ])

    # General gene weighting: HLA-C and Patr-C have gene "C"
    w_gene = where(mhc_gene.eq("C"), 0.35, 1.0)
    assert evaluate_scores(df, w_gene).tolist() == [1.0, 0.35, 1.0, 1.0, 1.0, 0.35, 1.0, 1.0]

    # Species-qualified HLA-C only excludes Patr-C
    w_human_c = where(mhc_species.eq("HLA") & mhc_gene.eq("C"), 0.35, 1.0)
    assert evaluate_scores(df, w_human_c).tolist() == [1.0, 0.35, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

    # Mouse H-2-K/D filtering via mhc_gene.isin and mhc_species
    mouse_kd = apply_filter(df, mhc_species.eq("H2") & mhc_gene.isin(["K", "D"]))
    assert mouse_kd["allele"].tolist() == ["H-2-Kb", "H-2-Db"]

    # Dog DLA-88 via parsed string DSL
    dog_88 = apply_filter(df, parse("mhc_species == 'DLA' & mhc_gene == '88'"))
    assert dog_88["allele"].tolist() == ["DLA-88*508:01"]

    # mhc_class derives from allele when no mhc_class column exists
    class_i_rows = apply_filter(df, parse("mhc_class == 'I'"))
    assert len(class_i_rows) == 6  # excludes not-an-allele and None

    # mhc_class respects explicit mhc_class column when present
    df_explicit = df.copy()
    df_explicit["mhc_class"] = ["II", "I", "I", "I", "I", "I", "II", None]
    explicit_ii = apply_filter(df_explicit, parse("mhc_class == 'II'"))
    assert explicit_ii["source_sequence_name"].tolist() == ["S1", "S7"]

    # String DSL round-trip for where() with arbitrary DSLNode branches
    df_with_alleles = df.dropna(subset=["allele"]).reset_index(drop=True)
    branch_expr = where(
        mhc_gene.eq("C"),
        0.35 * Presentation["mhcflurry"].score,
        Presentation["mhcflurry"].score + 0.1,
    )
    reparsed = parse(branch_expr.to_expr_string())
    assert repr(reparsed) == repr(branch_expr)
    pd.testing.assert_series_equal(
        evaluate_scores(df_with_alleles, branch_expr),
        evaluate_scores(df_with_alleles, reparsed),
        check_names=False,
    )
    assert evaluate_scores(df_with_alleles, branch_expr).iloc[0] == pytest.approx(1.0)
    assert evaluate_scores(df_with_alleles, branch_expr).iloc[1] == pytest.approx(0.315)

    # preserve_unknown=True still maps missing/unparseable allele to false branch in where()
    ctx_unknown = EvalContext(df, preserve_unknown=True)
    vals_unknown = w_gene.eval(ctx_unknown).tolist()
    assert vals_unknown == [1.0, 0.35, 1.0, 1.0, 1.0, 0.35, 1.0, 1.0]


def test_where_validation_boolean_branches_and_edge_cases():
    df = _make_pred_df([
        {"source_sequence_name": "S1", "peptide": "AAAAAAAAA", "allele": "HLA-A*01:01", "score": 0.9, "percentile_rank": 0.1},
        {"source_sequence_name": "S2", "peptide": "BBBBBBBBB", "allele": "HLA-C*03:04", "score": 0.4, "percentile_rank": 2.0},
    ])

    # Accidental Python `mhc_gene == "C"` evaluates to False and must fail loudly
    with pytest.raises(TypeError, match=r"\.eq\(\)"):
        where(mhc_gene == "C", 0.35, 1.0)

    # Non-boolean numeric condition fails loudly
    with pytest.raises(ValueError, match="non-boolean"):
        evaluate_scores(df, where(Presentation.score, 1.0, 0.0))

    # Wrong arg count in string parser fails loudly
    with pytest.raises(ValueError, match="exactly 3 arguments"):
        parse("where(mhc_gene == 'C', 0.35)")

    # Boolean branches work inside apply_filter
    cond_filter = where(
        mhc_gene.eq("C"),
        Presentation.rank <= 3.0,
        Presentation.rank <= 0.5,
    )
    assert len(apply_filter(df, cond_filter)) == 2

    # NaN branch serializes cleanly without crashing Const.__repr__
    nan_branch = where(mhc_gene.eq("C"), float("nan"), 1.0)
    assert "nan" in repr(nan_branch)
    res = evaluate_scores(df, nan_branch)
    assert res.iloc[0] == 1.0 and math.isnan(res.iloc[1])

    # Conflicting alleles inside a non-allele-keyed group raise loudly
    conflict_df = _make_pred_df([
        {"source_sequence_name": "S1", "peptide": "AAAAAAAAA", "allele": "HLA-A*01:01", "score": 0.9, "percentile_rank": 0.1},
        {"source_sequence_name": "S1", "peptide": "AAAAAAAAA", "allele": "HLA-C*03:04", "score": 0.8, "percentile_rank": 0.2},
    ])
    with pytest.raises(ValueError, match="Conflicting mhc_gene"):
        evaluate_scores(conflict_df, where(mhc_gene.eq("C"), 0.35, 1.0), group_keys=["peptide"])

    # Allele-free frame evaluates safely without raising
    allele_free = df.drop(columns=["allele"])
    assert evaluate_scores(
        allele_free, where(mhc_gene.eq("C"), 0.35, 1.0), group_keys=["peptide"]
    ).tolist() == [1.0, 1.0]

    # zscore(by=mhc_gene) groups cleanly by parsed gene
    z_df = _make_pred_df([
        {"source_sequence_name": "S1", "peptide": "AAAAAAAAA", "allele": "HLA-A*01:01", "score": 0.2, "percentile_rank": 1.0},
        {"source_sequence_name": "S2", "peptide": "BBBBBBBBB", "allele": "HLA-A*02:01", "score": 0.8, "percentile_rank": 0.2},
        {"source_sequence_name": "S3", "peptide": "CCCCCCCCC", "allele": "HLA-C*03:04", "score": 0.5, "percentile_rank": 0.5},
    ])
    z = evaluate_scores(z_df, Presentation.score.zscore(by=mhc_gene))
    assert z.tolist() == pytest.approx([-1.0, 1.0, 0.0])


# ---------------------------------------------------------------------------
# #861: .odds(), .inv_rank(), inv_rank(), weighted geomean/mean, consensus
# ---------------------------------------------------------------------------


def test_odds_and_inv_rank_edge_cases_and_kind_accessor_parity():
    df = _make_pred_df([
        {"source_sequence_name": "S1", "peptide": "P11111111", "allele": "HLA-A*02:01", "value": 1.0, "score": 1.0, "percentile_rank": 0.0},
        {"source_sequence_name": "S2", "peptide": "P22222222", "allele": "HLA-A*02:01", "value": 0.5, "score": 0.5, "percentile_rank": 0.99},
        {"source_sequence_name": "S3", "peptide": "P33333333", "allele": "HLA-A*02:01", "value": -0.2, "score": -0.2, "percentile_rank": -0.5},
        {"source_sequence_name": "S4", "peptide": "P44444444", "allele": "HLA-A*02:01", "value": 1.5, "score": 1.5, "percentile_rank": float("nan")},
        {"source_sequence_name": "S5", "peptide": "P55555555", "allele": "HLA-A*02:01", "value": float("nan"), "score": float("nan"), "percentile_rank": 1.99},
    ])

    # .odds(max_p=0.9999): p = clip(0.0, 0.9999) -> p / (1 - p) == 9999.0 at p >= 1.0
    odds_vals = evaluate_scores(df, Presentation.score.odds())
    assert odds_vals.iloc[0] == pytest.approx(0.9999 / 0.0001)  # 9999.0
    assert odds_vals.iloc[1] == pytest.approx(1.0)
    assert odds_vals.iloc[2] == pytest.approx(0.0)
    assert odds_vals.iloc[3] == pytest.approx(9999.0)
    assert math.isnan(odds_vals.iloc[4])

    # KindAccessor delegates .odds() and .inv_rank() identically to parser
    pd.testing.assert_series_equal(
        evaluate_scores(df, Presentation.odds()),
        evaluate_scores(df, parse("presentation.odds()")),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        evaluate_scores(df, Presentation.inv_rank(0.05)),
        evaluate_scores(df, parse("presentation.inv_rank(floor=0.05)")),
        check_names=False,
    )

    # .inv_rank(floor=0.01) and standalone inv_rank()
    ir_method = evaluate_scores(df, Presentation.rank.inv_rank())
    ir_fn = evaluate_scores(df, inv_rank(Presentation.rank))
    pd.testing.assert_series_equal(ir_method, ir_fn, check_names=False)
    assert ir_method.iloc[0] == pytest.approx(100.0)   # r = 0 -> 1 / 0.01
    assert ir_method.iloc[1] == pytest.approx(1.0)     # r = 0.99 -> 1 / 1.0
    assert ir_method.iloc[2] == pytest.approx(100.0)   # negative r clipped to 0
    assert math.isnan(ir_method.iloc[3])
    assert ir_method.iloc[4] == pytest.approx(0.5)     # r = 1.99 -> 1 / 2.0

    # Keyword syntax in string DSL
    assert repr(parse("presentation.score.odds(max_p=0.99)")) == repr(Presentation.score.odds(0.99))
    assert repr(parse("inv_rank(presentation.rank, floor=0.05)")) == repr(Presentation.rank.inv_rank(0.05))

    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        OddsExpr(Presentation.score, max_p=1.0)
    with pytest.raises(ValueError, match="strictly positive"):
        InvRankExpr(Presentation.rank, floor=0.0)


def test_weighted_geomean_mean_and_inv_rank_consensus_nan_renormalization():
    """Exact algebraic equivalence + 15-mer MHCPrime missingness weight renormalization (#861)."""
    df = pd.DataFrame([
        # Row 0 (9-mer): all 4 models present (2 EL + 2 BA)
        {"source_sequence_name": "S1", "peptide": "SIINFEKLA", "peptide_offset": 0, "allele": "HLA-A*02:01",
         "kind": "pMHC_presentation", "prediction_method_name": "mhcflurry", "percentile_rank": 0.1, "score": 0.98},
        {"source_sequence_name": "S1", "peptide": "SIINFEKLA", "peptide_offset": 0, "allele": "HLA-A*02:01",
         "kind": "pMHC_presentation", "prediction_method_name": "mhcprime", "percentile_rank": 0.4, "score": 0.92},
        {"source_sequence_name": "S1", "peptide": "SIINFEKLA", "peptide_offset": 0, "allele": "HLA-A*02:01",
         "kind": "pMHC_affinity", "prediction_method_name": "mhcflurry", "percentile_rank": 0.2, "score": 0.95},
        {"source_sequence_name": "S1", "peptide": "SIINFEKLA", "peptide_offset": 0, "allele": "HLA-A*02:01",
         "kind": "pMHC_affinity", "prediction_method_name": "netmhcpan", "percentile_rank": 0.5, "score": 0.90},
        # Row 1 (15-mer): mhcprime missing (NaN) -> remaining weights [0.4, 0.1, 0.1] renormalize to [2/3, 1/6, 1/6]
        {"source_sequence_name": "S2", "peptide": "AAAAAAAAAAAAAAA", "peptide_offset": 0, "allele": "HLA-A*02:01",
         "kind": "pMHC_presentation", "prediction_method_name": "mhcflurry", "percentile_rank": 0.1, "score": 0.98},
        {"source_sequence_name": "S2", "peptide": "AAAAAAAAAAAAAAA", "peptide_offset": 0, "allele": "HLA-A*02:01",
         "kind": "pMHC_affinity", "prediction_method_name": "mhcflurry", "percentile_rank": 0.2, "score": 0.95},
        {"source_sequence_name": "S2", "peptide": "AAAAAAAAAAAAAAA", "peptide_offset": 0, "allele": "HLA-A*02:01",
         "kind": "pMHC_affinity", "prediction_method_name": "netmhcpan", "percentile_rank": 0.5, "score": 0.90},
        # Row 2: discordant models (0.01 vs 50.0) to contrast Soft-AND vs Soft-OR
        {"source_sequence_name": "S3", "peptide": "DDDDDDDDD", "peptide_offset": 0, "allele": "HLA-A*02:01",
         "kind": "pMHC_presentation", "prediction_method_name": "mhcflurry", "percentile_rank": 0.01, "score": 0.99},
        {"source_sequence_name": "S3", "peptide": "DDDDDDDDD", "peptide_offset": 0, "allele": "HLA-A*02:01",
         "kind": "pMHC_presentation", "prediction_method_name": "mhcprime", "percentile_rank": 50.0, "score": 0.05},
        # Row 3: balanced consensus (0.5 vs 0.5)
        {"source_sequence_name": "S4", "peptide": "EEEEEEEEE", "peptide_offset": 0, "allele": "HLA-A*02:01",
         "kind": "pMHC_presentation", "prediction_method_name": "mhcflurry", "percentile_rank": 0.5, "score": 0.90},
        {"source_sequence_name": "S4", "peptide": "EEEEEEEEE", "peptide_offset": 0, "allele": "HLA-A*02:01",
         "kind": "pMHC_presentation", "prediction_method_name": "mhcprime", "percentile_rank": 0.5, "score": 0.90},
    ])

    r_mf_el = Presentation["mhcflurry"].rank
    r_mp_el = Presentation["mhcprime"].rank
    r_mf_ba = Affinity["mhcflurry"].rank
    r_nmp_ba = Affinity["netmhcpan"].rank

    # 1. Exact algebraic equivalence:
    #    1 / geomean(r1 + eps, r2 + eps) == geomean(r1.inv_rank(eps), r2.inv_rank(eps)) == inv_rank_geomean(r1, r2, floor=eps)
    eps = 0.01
    lhs = 1.0 / geomean(r_mf_el.clip(0.0, None) + eps, r_mp_el.clip(0.0, None) + eps)
    mid = geomean(r_mf_el.inv_rank(eps), r_mp_el.inv_rank(eps))
    rhs = inv_rank_geomean(r_mf_el, r_mp_el, floor=eps)
    pd.testing.assert_series_equal(evaluate_scores(df, lhs), evaluate_scores(df, mid), check_names=False)
    pd.testing.assert_series_equal(evaluate_scores(df, mid), evaluate_scores(df, rhs), check_names=False)

    # 2. Weighted 4-model EL+BA mix with 15-mer MHCPrime missingness renormalization
    weights = [0.4, 0.4, 0.1, 0.1]
    expr_geo = inv_rank_geomean(r_mf_el, r_mp_el, r_mf_ba, r_nmp_ba, weights=weights)
    scores_geo = evaluate_scores(df, expr_geo)
    by_pep = pd.Series(scores_geo.to_numpy(), index=df["peptide"]).groupby(level=0).first()

    # Exact manual check for 15-mer (mhcprime missing -> weights [0.4, 0.1, 0.1] / 0.6)
    expected_15mer_geo = math.exp(
        (0.4 * math.log(1.0 / 0.11) + 0.1 * math.log(1.0 / 0.21) + 0.1 * math.log(1.0 / 0.51))
        / 0.6
    )
    assert by_pep["AAAAAAAAAAAAAAA"] == pytest.approx(expected_15mer_geo)

    # Same check for weighted Soft-OR mean
    expr_mean = inv_rank_mean(r_mf_el, r_mp_el, r_mf_ba, r_nmp_ba, weights=weights)
    scores_mean = evaluate_scores(df, expr_mean)
    by_pep_mean = pd.Series(scores_mean.to_numpy(), index=df["peptide"]).groupby(level=0).first()
    expected_15mer_mean = (
        0.4 * (1.0 / 0.11) + 0.1 * (1.0 / 0.21) + 0.1 * (1.0 / 0.51)
    ) / 0.6
    assert by_pep_mean["AAAAAAAAAAAAAAA"] == pytest.approx(expected_15mer_mean)

    # 3. Soft-AND vs Soft-OR on discordant (0.01, 50.0) vs consensus (0.5, 0.5)
    soft_and = pd.Series(
        evaluate_scores(df, inv_rank_geomean(r_mf_el, r_mp_el)).to_numpy(),
        index=df["peptide"],
    ).groupby(level=0).first()
    soft_or = pd.Series(
        evaluate_scores(df, inv_rank_mean(r_mf_el, r_mp_el)).to_numpy(),
        index=df["peptide"],
    ).groupby(level=0).first()
    assert soft_and["EEEEEEEEE"] > soft_and["DDDDDDDDD"]
    assert soft_or["DDDDDDDDD"] > soft_or["EEEEEEEEE"]

    # 4. Unnormalized weights [4, 4, 1, 1] agree with [0.4, 0.4, 0.1, 0.1]
    pd.testing.assert_series_equal(
        evaluate_scores(df, inv_rank_geomean(r_mf_el, r_mp_el, r_mf_ba, r_nmp_ba, weights=[4, 4, 1, 1])),
        scores_geo,
        check_names=False,
    )

    # 5. Parser round-trip with keyword weights and floor
    parsed_geo = parse(
        "inv_rank_geomean(presentation['mhcflurry'].rank, presentation['mhcprime'].rank, "
        "affinity['mhcflurry'].rank, affinity['netmhcpan'].rank, weights=[0.4, 0.4, 0.1, 0.1])"
    )
    assert repr(parsed_geo) == repr(expr_geo)
    pd.testing.assert_series_equal(evaluate_scores(df, parsed_geo), scores_geo, check_names=False)


def test_weighted_aggregators_edge_cases_and_validation():
    df = _make_pred_df([
        {"source_sequence_name": "S1", "peptide": "P11111111", "allele": "HLA-A*02:01", "a": 4.0, "b": 0.0, "c": float("nan")},
        {"source_sequence_name": "S2", "peptide": "P22222222", "allele": "HLA-A*02:01", "a": -1.0, "b": float("nan"), "c": 0.0},
        {"source_sequence_name": "S3", "peptide": "P33333333", "allele": "HLA-A*02:01", "a": 2.0, "b": 8.0, "c": -5.0},
    ])

    # geomean skips non-positive and NaN and renormalizes; all non-positive -> NaN
    g = evaluate_scores(df, geomean(Column("a"), Column("b"), Column("c"), weights=[0.5, 0.3, 0.2]))
    assert g.iloc[0] == pytest.approx(4.0)
    assert math.isnan(g.iloc[1])
    assert g.iloc[2] == pytest.approx(math.exp((0.5 * math.log(2.0) + 0.3 * math.log(8.0)) / 0.8))

    # Zero-weight entry ignores invalid/negative value without poisoning log
    g_zero = evaluate_scores(df, geomean(Column("a"), Column("b"), Column("c"), weights=[0.5, 0.5, 0.0]))
    assert g_zero.iloc[2] == pytest.approx(4.0)

    # mean keeps 0.0 and negative values, skips only NaN
    m = evaluate_scores(df, mean(Column("a"), Column("b"), weights=[0.25, 0.75]))
    assert m.iloc[0] == pytest.approx(1.0)
    assert m.iloc[1] == pytest.approx(-1.0)

    # Validation errors
    with pytest.raises(ValueError, match="length"):
        geomean(Column("a"), Column("b"), weights=[0.5])
    with pytest.raises(ValueError, match="non-negative"):
        mean(Column("a"), Column("b"), weights=[-0.2, 1.2])
    with pytest.raises(ValueError, match="strictly positive"):
        geomean(Column("a"), Column("b"), weights=[0.0, 0.0])
    with pytest.raises(ValueError, match="at least one"):
        inv_rank_geomean()
    with pytest.raises(ValueError, match="Unknown keyword"):
        parse("geomean(a, b, bogus=[1, 2])")
    with pytest.raises(ValueError, match="Duplicate keyword"):
        parse("inv_rank_geomean(a, b, floor=0.01, floor=0.02)")
    with pytest.raises(ValueError, match="Positional argument cannot follow"):
        parse("geomean(a, weights=[0.5, 0.5], b)")


# ---------------------------------------------------------------------------
# #862: Standardized 4-quantity abundance vocabulary & protein_synthesis
# ---------------------------------------------------------------------------


def test_normalize_transcript_id_preserves_par_y_and_strips_version():
    assert normalize_transcript_id("ENST00000367770.8") == "ENST00000367770"
    assert normalize_transcript_id("enst00000381657.7_par_y") == "ENST00000381657_PAR_Y"
    assert normalize_transcript_id("ENSCAFT00000012345.3") == "ENSCAFT00000012345"
    assert normalize_transcript_id("novel_pb_isoform_1") == "novel_pb_isoform_1"
    assert normalize_transcript_id(None) == ""
    assert normalize_transcript_id(float("nan")) == ""
    assert normalize_transcript_id("  ") == ""


def test_predict_protein_synthesis_rate_paralog_sum_log2_and_linear_rate():
    peptide_tx = pd.DataFrame([
        # MAGEA paralog peptide: 3 coding transcripts + retained intron + NMD + duplicate
        {"peptide": "YEFLWGPRAL", "transcript_id": "ENST00000370274.4", "biotype": "protein_coding"},
        {"peptide": "YEFLWGPRAL", "transcript_id": "ENST00000370274.4", "biotype": "protein_coding"},
        {"peptide": "YEFLWGPRAL", "transcript_id": "ENST00000370275.3", "biotype": "protein_coding"},
        {"peptide": "YEFLWGPRAL", "transcript_id": "ENST00000370276.2", "biotype": "protein_coding"},
        {"peptide": "YEFLWGPRAL", "transcript_id": "ENST00000499999.1", "biotype": "retained_intron"},
        {"peptide": "YEFLWGPRAL", "transcript_id": "ENST00000488888.1", "biotype": "nonsense_mediated_decay"},
        # Divergent translation efficiency isoforms: 10 * 2^2 + 10 * 2^-2 = 42.5 != 20.0
        {"peptide": "ELAGIGILTV", "transcript_id": "ENST00000100001.1", "biotype": "protein_coding"},
        {"peptide": "ELAGIGILTV", "transcript_id": "ENST00000100002.1", "biotype": "protein_coding"},
        # Canine unannotated 5' UTR (NaN translation efficiency): neutral 1.0x in synthesis, explicit NaN in translation_rate
        {"peptide": "CANINEPEP", "transcript_id": "ENSCAFT00000000001.1", "biotype": "protein_coding"},
        {"peptide": "CANINEPEP", "transcript_id": "ENSCAFT00000000002.1", "biotype": "protein_coding"},
        # PAR_Y preservation
        {"peptide": "SIINFEKL", "transcript_id": "ENST00000381657.7", "biotype": "protein_coding"},
        {"peptide": "SIINFEKL", "transcript_id": "ENST00000381657.7_PAR_Y", "biotype": "protein_coding"},
    ])
    tpm = {
        "ENST00000370274.4": 10.0,
        "ENST00000370275.3": 20.0,
        "ENST00000370276.2": 30.0,
        "ENST00000499999.1": 500.0,
        "ENST00000488888.1": 400.0,
        "ENST00000100001.1": 10.0,
        "ENST00000100002.1": 10.0,
        "ENSCAFT00000000001.1": 12.0,
        "ENSCAFT00000000002.1": 8.0,
        "ENST00000381657.7": 4.0,
        "ENST00000381657.7_PAR_Y": 6.0,
    }
    log2_eff = {
        "ENST00000370274.4": 0.0,
        "ENST00000370275.3": 0.0,
        "ENST00000370276.2": 0.0,
        "ENST00000100001.1": 2.0,
        "ENST00000100002.1": -2.0,
        "ENSCAFT00000000001.1": float("nan"),
        "ENST00000381657.7": 1.0,
        "ENST00000381657.7_PAR_Y": 1.0,
    }

    res = predict_protein_synthesis_rate(
        peptide_tx,
        transcript_tpm=tpm,
        transcript_translation=log2_eff,
        translation_units=LOG2_TRANSLATION_EFFICIENCY_UNITS,
        alpha=1.0,
    )
    by_pep = res.set_index("peptide")

    assert by_pep.loc["YEFLWGPRAL", PEPTIDE_TPM_COLUMN] == pytest.approx(60.0)
    assert by_pep.loc["YEFLWGPRAL", PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(60.0)
    assert by_pep.loc["YEFLWGPRAL", TRANSLATION_RATE_COLUMN] == pytest.approx(1.0)
    assert by_pep.loc["YEFLWGPRAL", LOG2_TRANSLATION_EFFICIENCY_COLUMN] == pytest.approx(0.0)

    # True per-transcript weighting: 10*4 + 10*0.25 = 42.5; effective rate = 42.5 / 20 = 2.125
    assert by_pep.loc["ELAGIGILTV", PEPTIDE_TPM_COLUMN] == pytest.approx(20.0)
    assert by_pep.loc["ELAGIGILTV", PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(42.5)
    assert by_pep.loc["ELAGIGILTV", TRANSLATION_RATE_COLUMN] == pytest.approx(2.125)
    assert by_pep.loc["ELAGIGILTV", LOG2_TRANSLATION_EFFICIENCY_COLUMN] == pytest.approx(0.0)

    # Canine missing 5' UTR: neutral 1.0x in synthesis, explicit NaN in translation_rate & log2_translation_efficiency
    assert by_pep.loc["CANINEPEP", PEPTIDE_TPM_COLUMN] == pytest.approx(20.0)
    assert by_pep.loc["CANINEPEP", PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(20.0)
    assert math.isnan(by_pep.loc["CANINEPEP", TRANSLATION_RATE_COLUMN])
    assert math.isnan(by_pep.loc["CANINEPEP", LOG2_TRANSLATION_EFFICIENCY_COLUMN])

    # PAR_Y non-collision
    assert by_pep.loc["SIINFEKL", PEPTIDE_TPM_COLUMN] == pytest.approx(10.0)
    assert by_pep.loc["SIINFEKL", PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(20.0)

    # Direct linear translation_rate (e.g. Ribo-seq RPF / RNA) matches exact values
    linear_rates = {
        "ENST00000100001.1": 4.0,
        "ENST00000100002.1": 0.25,
        "ENSCAFT00000000001.1": float("nan"),
    }
    res_linear = predict_protein_synthesis_rate(
        {"ELAGIGILTV": ["ENST00000100001.1", "ENST00000100002.1"], "CANINEPEP": ["ENSCAFT00000000001.1"]},
        transcript_tpm=tpm,
        transcript_translation=linear_rates,
        translation_units=LINEAR_TRANSLATION_RATE_UNITS,
    ).set_index("peptide")
    assert res_linear.loc["ELAGIGILTV", PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(42.5)
    assert res_linear.loc["ELAGIGILTV", TRANSLATION_RATE_COLUMN] == pytest.approx(2.125)
    assert math.isnan(res_linear.loc["ELAGIGILTV", LOG2_TRANSLATION_EFFICIENCY_COLUMN])
    assert res_linear.loc["CANINEPEP", PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(12.0)
    assert math.isnan(res_linear.loc["CANINEPEP", TRANSLATION_RATE_COLUMN])

    # Untagged DataFrame with a single canonical column infers units automatically;
    # ambiguous multi-column DataFrame and bare dict without translation_units fail loudly.
    untagged_linear_df = pd.DataFrame([
        {"transcript_id": "ENST00000100001.1", "translation_rate": 4.0},
        {"transcript_id": "ENST00000100002.1", "translation_rate": 0.25},
    ])
    inferred_lin = predict_protein_synthesis_rate(
        {"ELAGIGILTV": ["ENST00000100001.1", "ENST00000100002.1"]},
        transcript_tpm=tpm,
        transcript_translation=untagged_linear_df,
    ).set_index("peptide")
    assert inferred_lin.loc["ELAGIGILTV", PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(42.5)

    ambiguous_df = pd.DataFrame([
        {
            "transcript_id": "ENST00000100001.1",
            "log2_translation_efficiency": 2.0,
            "ln_translation_efficiency": math.log(4.0),
        }
    ])
    with pytest.raises(ValueError, match="multiple canonical translation columns"):
        predict_protein_synthesis_rate(
            {"ELAGIGILTV": ["ENST00000100001.1"]},
            transcript_tpm=tpm,
            transcript_translation=ambiguous_df,
        )

    with pytest.raises(ValueError, match="Cannot infer translation scale"):
        predict_protein_synthesis_rate(
            peptide_tx,
            transcript_tpm=tpm,
            transcript_translation=log2_eff,
        )
    with pytest.raises(ValueError, match="without transcript_translation"):
        predict_protein_synthesis_rate(
            peptide_tx,
            transcript_tpm=tpm,
            translation_units=LOG2_TRANSLATION_EFFICIENCY_UNITS,
        )
    with pytest.raises(ValueError, match="already-linear"):
        predict_protein_synthesis_rate(
            peptide_tx,
            transcript_translation=linear_rates,
            translation_units=LINEAR_TRANSLATION_RATE_UNITS,
            alpha=0.5,
        )
    with pytest.raises(TypeError):
        predict_protein_synthesis_rate(peptide_tx, tpm, log2_eff)  # type: ignore[misc]


def test_predict_protein_synthesis_rate_dna_only_keeps_synthesis_and_tpm_nan():
    """DNA-only mode never conflates dimensionless translation_rate with protein_synthesis_rate (#862)."""
    peptide_tx = {
        "HIGH_TE": ["ENST00000200001.1", "ENST00000200002.1"],
        "CANINE_NO_UTR": ["ENSCAFT00000011111.1"],
    }
    log2_eff = {
        "ENST00000200001.1": 1.0,
        "ENST00000200002.1": 3.0,
        "ENSCAFT00000011111.1": float("nan"),
    }
    res = predict_protein_synthesis_rate(
        peptide_tx,
        transcript_tpm=None,
        transcript_translation=log2_eff,
        translation_units=LOG2_TRANSLATION_EFFICIENCY_UNITS,
        alpha=0.5,
    )
    by_pep = res.set_index("peptide")

    assert math.isnan(by_pep.loc["HIGH_TE", PEPTIDE_TPM_COLUMN])
    assert math.isnan(by_pep.loc["HIGH_TE", PROTEIN_SYNTHESIS_RATE_COLUMN])
    assert by_pep.loc["HIGH_TE", LOG2_TRANSLATION_EFFICIENCY_COLUMN] == pytest.approx(2.0)
    # Arithmetic mean of per-transcript linear rates 2^(0.5*1.0) and 2^(0.5*3.0),
    # matching equal-TPM and 0-TPM RNA-mode averaging (#980).
    assert by_pep.loc["HIGH_TE", TRANSLATION_RATE_COLUMN] == pytest.approx(
        0.5 * (2.0 ** 0.5 + 2.0 ** 1.5)
    )

    assert math.isnan(by_pep.loc["CANINE_NO_UTR", PEPTIDE_TPM_COLUMN])
    assert math.isnan(by_pep.loc["CANINE_NO_UTR", PROTEIN_SYNTHESIS_RATE_COLUMN])
    assert math.isnan(by_pep.loc["CANINE_NO_UTR", LOG2_TRANSLATION_EFFICIENCY_COLUMN])
    assert math.isnan(by_pep.loc["CANINE_NO_UTR", TRANSLATION_RATE_COLUMN])


def test_predict_protein_synthesis_rate_release_checks_and_attach_container_preservation():
    pt_df = pd.DataFrame([
        {"peptide": "SIINFEKL", "transcript_id": "ENST00000370001.1", "ensembl_release": 115},
    ])
    tpm_r93 = pd.DataFrame([
        {"transcript_id": "ENST00000370001.1", "tpm": 15.0, "ensembl_release": 93},
    ])
    with pytest.raises(ValueError, match="Ensembl release mismatch"):
        predict_protein_synthesis_rate(pt_df, transcript_tpm=tpm_r93)

    with pytest.raises(ValueError, match="Zero transcript ID overlap"):
        predict_protein_synthesis_rate(
            {"NOMO1PEP": ["ENST00000561111.1"]},
            transcript_tpm={"ENST00000999999.1": 50.0},
        )

    df = _make_pred_df([
        {"peptide": "SIINFEKL", "allele": "HLA-A*02:01", "score": 0.95, "percentile_rank": 0.2},
    ])
    orig_cols = list(df.columns)
    res_df = attach_protein_synthesis_rate(
        df,
        {"SIINFEKL": ["ENST00000370001.1"]},
        transcript_tpm={"ENST00000370001.1": 15.0},
        transcript_translation={"ENST00000370001.1": 1.0},
        translation_units=LOG2_TRANSLATION_EFFICIENCY_UNITS,
        include_counts=True,
    )
    assert isinstance(res_df, pd.DataFrame)
    assert list(df.columns) == orig_cols
    assert res_df.loc[0, PEPTIDE_TPM_COLUMN] == pytest.approx(15.0)
    assert res_df.loc[0, TRANSLATION_RATE_COLUMN] == pytest.approx(2.0)
    assert res_df.loc[0, PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(30.0)

    res_obj = attach_protein_synthesis_rate(
        TopiaryResult(df),
        {"SIINFEKL": ["ENST00000370001.1"]},
        transcript_tpm={"ENST00000370001.1": 15.0},
        transcript_translation={"ENST00000370001.1": 1.0},
        translation_units=LOG2_TRANSLATION_EFFICIENCY_UNITS,
    )
    assert isinstance(res_obj, TopiaryResult)
    assert res_obj.df.loc[0, PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(30.0)


def test_load_orfdata_translation_table_adapter(monkeypatch):
    import sys

    fake_missing = SimpleNamespace(__version__="0.81.1")
    monkeypatch.setitem(sys.modules, "orfdata", fake_missing)
    with pytest.raises(NotImplementedError, match="orfdata#282"):
        load_orfdata_translation_table("human")

    # Log2 translation efficiency table from orfdata -> derives linear translation_rate and preserves NaN
    te_table = pd.DataFrame([
        {"ensembl_transcript_id": "ENST00000367770.8", "mean_predicted_te": 1.0, "ensembl_release": 115},
        {"ensembl_transcript_id": "ENSCAFT00000012345.1", "mean_predicted_te": float("nan"), "ensembl_release": 115},
    ])
    fake_te = SimpleNamespace(
        __version__="0.90.0",
        load_translation_efficiency=lambda **kwargs: te_table,
    )
    monkeypatch.setitem(sys.modules, "orfdata", fake_te)
    loaded = load_orfdata_translation_table("human", ensembl_release=115, alpha=1.0)
    assert loaded["transcript_id"].tolist() == ["ENST00000367770", "ENSCAFT00000012345"]
    assert loaded[TRANSLATION_RATE_COLUMN].iloc[0] == pytest.approx(2.0)
    assert math.isnan(loaded[TRANSLATION_RATE_COLUMN].iloc[1])

    with pytest.raises(ValueError, match="does not match requested release"):
        load_orfdata_translation_table("human", ensembl_release=93)

    # Linear rate table from orfdata -> passed through directly
    rate_table = pd.DataFrame([
        {"transcript_id": "ENST00000367770.8", "translation_rate": 3.5},
    ])
    fake_linear = SimpleNamespace(
        __version__="0.90.0",
        load_translation_rate=lambda **kwargs: rate_table,
    )
    monkeypatch.setitem(sys.modules, "orfdata", fake_linear)
    loaded_lin = load_orfdata_translation_table("human")
    assert loaded_lin[TRANSLATION_RATE_COLUMN].iloc[0] == pytest.approx(3.5)


def test_all_four_abundance_vocabulary_columns_work_bare_and_as_column_without_collision():
    """Every #862 canonical column parses cleanly as a bare identifier and Column(...) without colliding."""
    row = {
        "source_sequence_name": "S1", "peptide": "SIINFEKLA", "allele": "HLA-A*02:01",
        "score": 0.95, "percentile_rank": 0.2,
    }
    for i, col in enumerate(ABUNDANCE_VOCABULARY_COLUMNS, start=1):
        row[col] = float(i * 5)
    df = _make_pred_df([row])

    for i, col in enumerate(ABUNDANCE_VOCABULARY_COLUMNS, start=1):
        bare = parse(col)
        explicit = Column(col)
        assert isinstance(bare, Column), col
        assert bare.col_name == col
        assert evaluate_scores(df, bare).iloc[0] == pytest.approx(float(i * 5))
        assert evaluate_scores(df, explicit).iloc[0] == pytest.approx(float(i * 5))

    # Missing protein_abundance (NaN) stays distinct from 0.0
    ms_df = _make_pred_df([
        {"source_sequence_name": "S1", "peptide": "AAAAAAAAA", "allele": "HLA-A*02:01",
         "score": 0.9, "percentile_rank": 0.2, PROTEIN_ABUNDANCE_COLUMN: 0.0},
        {"source_sequence_name": "S2", "peptide": "BBBBBBBBB", "allele": "HLA-A*02:01",
         "score": 0.9, "percentile_rank": 0.2, PROTEIN_ABUNDANCE_COLUMN: float("nan")},
    ])
    ms_expr = parse(
        "where(mhc_gene == 'C', 0.35, 1.0) * presentation['mhcflurry'].rank.inv_rank() "
        "* (1 + protein_abundance).log2()"
    )
    ms_scores = evaluate_scores(ms_df, ms_expr)
    assert ms_scores.iloc[0] == pytest.approx(0.0)
    assert math.isnan(ms_scores.iloc[1])


def test_synthesis_expression_builders_defaults_and_validation():
    assert isinstance(hla_c_locus_weight(), WhereExpr)
    assert DEFAULT_HLA_C_WEIGHT == 0.35
    assert DEFAULT_ODDS_MAX_P == 0.9999
    assert DEFAULT_INV_RANK_FLOOR == 0.01

    rna_odds = odds_synthesis_expression()
    assert PROTEIN_SYNTHESIS_RATE_COLUMN in repr(rna_odds)
    assert repr(parse(repr(rna_odds))) == repr(rna_odds)

    dna_odds = odds_synthesis_expression(dna_only=True)
    assert "translation_rate" in repr(dna_odds)
    assert repr(parse(repr(dna_odds))) == repr(dna_odds)

    multi_inv = inv_rank_synthesis_expression(
        presentation_methods=("mhcflurry", "mhcprime"),
        weights=[0.6, 0.4],
        consensus="geomean",
    )
    assert "inv_rank_geomean" in repr(multi_inv)
    assert PROTEIN_SYNTHESIS_RATE_COLUMN in repr(multi_inv)
    assert repr(parse(repr(multi_inv))) == repr(multi_inv)

    multi_mean = inv_rank_synthesis_expression(
        presentation_methods=("mhcflurry", "mhcprime"),
        consensus="mean",
        dna_only=True,
    )
    assert "inv_rank_mean" in repr(multi_mean)
    assert repr(parse(repr(multi_mean))) == repr(multi_mean)

    with pytest.raises(ValueError, match="abundance_column"):
        odds_synthesis_expression(dna_only=True, abundance_column="peptide_tpm")
    with pytest.raises(ValueError, match="abundance_column"):
        inv_rank_synthesis_expression(dna_only=True, abundance_column="peptide_tpm")
    with pytest.raises(ValueError, match="consensus"):
        inv_rank_synthesis_expression(presentation_methods=("a", "b"), consensus="median")
    with pytest.raises(ValueError, match="weights requires multiple"):
        inv_rank_synthesis_expression(presentation_methods="mhcflurry", weights=[1.0])
    assert isinstance(mhc_gene, AlleleGene)
    assert isinstance(mhc_species, AlleleSpecies)
    assert isinstance(mhc_class, AlleleClass)
    assert isinstance(mhc_gene.eq("C"), IsIn)
    assert isinstance(inv_rank_geomean(Presentation.rank), InvRankAgg)


# ---------------------------------------------------------------------------
# PR 1 regressions & standalone odds() (#866-#874)
# ---------------------------------------------------------------------------


def test_standalone_odds_function_python_parser_and_geomean_composition():
    """Standalone odds(expr, max_p=...) matches .odds() in Python and parse() (#866)."""
    from topiary import odds
    from topiary.ranking import odds as ranking_odds

    assert odds is ranking_odds
    df = pd.DataFrame([
        {
            "source_sequence_name": "S1", "peptide": "SIINFEKLA", "peptide_offset": 0,
            "allele": "HLA-A*02:01", "kind": "pMHC_presentation",
            "prediction_method_name": "mhcflurry", "score": 0.99, "percentile_rank": 0.1,
        },
        {
            "source_sequence_name": "S1", "peptide": "SIINFEKLA", "peptide_offset": 0,
            "allele": "HLA-A*02:01", "kind": "pMHC_presentation",
            "prediction_method_name": "mhcprime", "score": 0.95, "percentile_rank": 0.4,
        },
        {
            "source_sequence_name": "S2", "peptide": "YLQPRTFLL", "peptide_offset": 0,
            "allele": "HLA-A*02:01", "kind": "pMHC_presentation",
            "prediction_method_name": "mhcflurry", "score": 1.0, "percentile_rank": 0.0,
        },
    ])

    expr_default = odds(Presentation["mhcflurry"].score)
    assert isinstance(expr_default, OddsExpr)
    assert repr(parse("odds(presentation['mhcflurry'].score)")) == repr(expr_default)
    assert repr(parse("odds(presentation['mhcflurry'].score, 0.995)")) == repr(
        odds(Presentation["mhcflurry"].score, 0.995)
    )
    assert repr(parse("odds(presentation['mhcflurry'].score, max_p=0.995)")) == repr(
        Presentation["mhcflurry"].score.odds(0.995)
    )
    # Bare column named "odds" still parses as Column("odds")
    assert isinstance(parse("odds"), Column)
    assert parse("odds").col_name == "odds"

    py_combo = geomean(
        odds(Presentation["mhcflurry"].score),
        inv_rank(Presentation["mhcprime"].rank),
        weights=[0.5, 0.5],
    )
    str_combo = parse(
        "geomean(odds(presentation[mhcflurry].score), "
        "inv_rank(presentation[mhcprime].rank), weights=[0.5, 0.5])"
    )
    assert repr(str_combo) == repr(py_combo)
    pd.testing.assert_series_equal(
        evaluate_scores(df, py_combo),
        evaluate_scores(df, str_combo),
        check_names=False,
    )
    with pytest.raises(ValueError, match="expects"):
        parse("odds()")


def test_eval_context_allele_only_grouping_preserves_observed_alleles():
    """Allele-only group_keys with declared alleles never drops observed rows (#867)."""
    df = pd.DataFrame({
        "allele": ["HLA-A*02:01", "HLA-B*07:02"],
        "value": [10.0, 20.0],
    })
    ctx = EvalContext(df, group_keys=["allele"], alleles=["HLA-A*02:01", "HLA-C*07:01"])
    codes = ctx.row_group_codes()
    assert codes.tolist() == [0, 1]
    assert list(ctx.group_index) == ["HLA-A*02:01", "HLA-B*07:02", "HLA-C*07:01"]

    df_set = pd.DataFrame({
        "allele": ["HLA-A*02:01", "HLA-B*07:02"],
        "allele_set": ["HLA-A*02:01,HLA-B*07:02", ""],
        "value": [10.0, 20.0],
    })
    ctx_set = EvalContext(
        df_set,
        group_keys=["allele", "allele_set"],
        alleles=["HLA-C*07:01"],
    )
    assert ctx_set.row_group_codes().tolist() == [0, 1]
    assert ("HLA-C*07:01", "") in set(ctx_set.group_index)


def test_where_boolean_branches_preserve_unknown_in_criteria_evaluation():
    """WhereExpr boolean branches keep pd.NA under preserve_unknown=True (#868)."""
    from topiary import (
        SelectionCriterion,
        SelectionPolicy,
        evaluate_selection_criteria,
        evaluate_selection_policy,
    )

    df = _make_pred_df([
        {"source_sequence_name": "S1", "peptide": "AAAAAAAAA", "allele": "HLA-C*03:04", "percentile_rank": 0.2},
        {"source_sequence_name": "S2", "peptide": "BBBBBBBBB", "allele": "HLA-C*03:04", "percentile_rank": float("nan")},
        {"source_sequence_name": "S3", "peptide": "CCCCCCCCC", "allele": "HLA-A*02:01", "percentile_rank": float("nan")},
        {"source_sequence_name": "S4", "peptide": "DDDDDDDDD", "allele": "HLA-A*02:01", "percentile_rank": 3.0},
    ])
    expr = where(mhc_gene.eq("C"), Presentation.rank <= 0.5, Presentation.rank <= 2.0)

    ctx_unknown = EvalContext(df, preserve_unknown=True)
    res_unknown = expr.eval(ctx_unknown)
    assert res_unknown.dtype == "boolean"
    assert bool(res_unknown.iloc[0]) is True
    assert pd.isna(res_unknown.iloc[1])
    assert pd.isna(res_unknown.iloc[2])
    assert bool(res_unknown.iloc[3]) is False

    # End-to-end CriterionEvaluation & SelectionPolicy unknown="include"|"exclude"|"error"
    crit = SelectionCriterion(name="locus_rank", expression=repr(expr), role="eligibility")
    pol_inc = SelectionPolicy(
        name="locus-inc",
        score_by="presentation.score",
        filter_by="criterion('locus_rank')",
        criteria=(crit,),
        unknown="include",
    )
    crit_ev = evaluate_selection_criteria(pol_inc, ctx_unknown, references=("locus_rank",))
    assert crit_ev.decisions["status"].tolist() == ["pass", "unknown", "unknown", "fail"]
    assert crit_ev.decisions["reason"].tolist() == [
        "predicate_true", "missing_evidence", "missing_evidence", "predicate_false",
    ]

    ev_inc = evaluate_selection_policy(TopiaryResult(df), pol_inc)
    assert ev_inc.occurrences["filter_retained"].tolist() == [True, True, True, False]

    pol_exc = SelectionPolicy(
        name="locus-exc",
        score_by="presentation.score",
        filter_by="criterion('locus_rank')",
        criteria=(crit,),
        unknown="exclude",
    )
    ev_exc = evaluate_selection_policy(TopiaryResult(df), pol_exc)
    assert ev_exc.occurrences["filter_retained"].tolist() == [True, False, False, False]

    pol_err = SelectionPolicy(
        name="locus-err",
        score_by="presentation.score",
        filter_by="criterion('locus_rank')",
        criteria=(crit,),
        unknown="error",
    )
    with pytest.raises(ValueError, match="unknown"):
        evaluate_selection_policy(TopiaryResult(df), pol_err)


def test_allele_class_conflict_detection_and_projected_allele_groups():
    """AlleleClass rejects conflicting explicit classes and derives projected allele groups (#869)."""
    conflict_df = _make_pred_df([
        {"source_sequence_name": "S1", "peptide": "AAAAAAAAA", "allele": "HLA-A*02:01", "mhc_class": "I"},
        {"source_sequence_name": "S1", "peptide": "AAAAAAAAA", "allele": "HLA-DRB1*01:01", "mhc_class": "II"},
    ])
    with pytest.raises(ValueError, match="Conflicting mhc_class"):
        evaluate_scores(conflict_df, where(mhc_class.eq("I"), 1.0, 0.0), group_keys=["peptide"])

    # Projected allele groups derive class via mhcgnomes while observed explicit values stand
    proj_df = _make_pred_df([
        {"source_sequence_name": "S1", "peptide": "AAAAAAAAA", "allele": "HLA-A*02:01", "mhc_class": "I"},
        {"source_sequence_name": "S2", "peptide": "BBBBBBBBB", "allele": "HLA-A*02:01", "mhc_class": None},
    ])
    ctx = EvalContext(
        proj_df,
        group_keys=["peptide", "allele"],
        alleles=["HLA-A*02:01", "HLA-B*07:02", "HLA-DRB1*04:01"],
    )
    classes = mhc_class.eval(ctx)
    assert classes.loc[("AAAAAAAAA", "HLA-A*02:01")] == "I"
    assert pd.isna(classes.loc[("BBBBBBBBB", "HLA-A*02:01")])  # observed explicit None preserved
    assert classes.loc[("AAAAAAAAA", "HLA-B*07:02")] == "I"    # projected group derived
    assert classes.loc[("AAAAAAAAA", "HLA-DRB1*04:01")] == "II"  # projected class II derived


def test_const_nan_and_inf_roundtrip_through_parse():
    """Const(nan) / Const(inf) / -inf round-trip cleanly through parse(repr(expr)) (#870)."""
    df = _make_pred_df([
        {"source_sequence_name": "S1", "peptide": "AAAAAAAAA", "allele": "HLA-A*01:01"},
        {"source_sequence_name": "S2", "peptide": "BBBBBBBBB", "allele": "HLA-C*03:04"},
    ])
    nan_expr = where(mhc_gene.eq("C"), float("nan"), 1.0)
    reparsed_nan = parse(repr(nan_expr))
    assert repr(reparsed_nan) == repr(nan_expr)
    vals = evaluate_scores(df, reparsed_nan)
    assert vals.iloc[0] == 1.0 and math.isnan(vals.iloc[1])

    inf_expr = where(mhc_gene.eq("C"), float("inf"), float("-inf"))
    reparsed_inf = parse(repr(inf_expr))
    vals_inf = evaluate_scores(df, reparsed_inf)
    assert vals_inf.iloc[0] == float("-inf")
    assert vals_inf.iloc[1] == float("inf")

    # Explicit column("nan") still references a column named "nan"
    assert isinstance(parse("column(nan)"), Column)
    assert parse("column(nan)").col_name == "nan"


def test_mean_geomean_and_inv_rank_geomean_preserve_infinity():
    """mean/geomean keep ±inf and inv_rank_geomean(0.5, inf) yields 0.0 (#871)."""
    from topiary.ranking import Const

    df = _make_pred_df([
        {"source_sequence_name": "S1", "peptide": "AAAAAAAAA", "allele": "HLA-A*02:01"},
    ])
    assert evaluate_scores(df, mean(Const(2.0), Const(float("inf")))).iloc[0] == float("inf")
    assert evaluate_scores(df, mean(Const(2.0), Const(float("-inf")))).iloc[0] == float("-inf")
    assert math.isnan(evaluate_scores(df, mean(Const(float("inf")), Const(float("-inf")))).iloc[0])
    assert evaluate_scores(df, mean(Const(2.0), Const(float("inf")), weights=[0.5, 0.5])).iloc[0] == float("inf")
    assert evaluate_scores(df, mean(Const(2.0), Const(float("inf")), weights=[1.0, 0.0])).iloc[0] == pytest.approx(2.0)

    assert evaluate_scores(df, geomean(Const(2.0), Const(float("inf")))).iloc[0] == float("inf")
    assert evaluate_scores(df, geomean(Const(2.0), Const(float("inf")), weights=[0.5, 0.5])).iloc[0] == float("inf")
    assert evaluate_scores(df, geomean(Const(2.0), Const(float("inf")), weights=[1.0, 0.0])).iloc[0] == pytest.approx(2.0)

    # inv_rank_geomean with an +inf rank yields 0.0 instead of skipping +inf
    assert evaluate_scores(df, inv_rank_geomean(Const(0.5), Const(float("inf")))).iloc[0] == pytest.approx(0.0)
    assert evaluate_scores(
        df, inv_rank_geomean(Const(0.5), Const(float("inf")), weights=[0.5, 0.5])
    ).iloc[0] == pytest.approx(0.0)
    # Soft-OR inv_rank_mean averages 1/(0.5+0.01) with 0.0
    assert evaluate_scores(
        df, inv_rank_mean(Const(0.5), Const(float("inf")))
    ).iloc[0] == pytest.approx(0.5 / 0.51)


def test_predict_protein_synthesis_rate_preserves_explicit_nan_tpm():
    """Explicit NaN transcript TPM stays NaN rather than becoming 0.0 (#872)."""
    res = predict_protein_synthesis_rate(
        {
            "UNMEASURED_ONLY": ["ENST00000000001"],
            "MIXED_UNMEASURED": ["ENST00000000001", "ENST00000000002"],
            "ABSENT_ONLY": ["ENST00000000003"],
        },
        transcript_tpm={
            "ENST00000000001": float("nan"),
            "ENST00000000002": 15.0,
        },
        transcript_translation={"ENST00000000001": 1.0, "ENST00000000002": 1.0},
        translation_units=LOG2_TRANSLATION_EFFICIENCY_UNITS,
    ).set_index("peptide")

    assert math.isnan(res.loc["UNMEASURED_ONLY", PEPTIDE_TPM_COLUMN])
    assert math.isnan(res.loc["UNMEASURED_ONLY", PROTEIN_SYNTHESIS_RATE_COLUMN])
    assert res.loc["UNMEASURED_ONLY", TRANSLATION_RATE_COLUMN] == pytest.approx(2.0)

    assert math.isnan(res.loc["MIXED_UNMEASURED", PEPTIDE_TPM_COLUMN])
    assert math.isnan(res.loc["MIXED_UNMEASURED", PROTEIN_SYNTHESIS_RATE_COLUMN])

    # Transcript absent from transcript_tpm (not explicitly NaN) still sums to 0.0
    assert res.loc["ABSENT_ONLY", PEPTIDE_TPM_COLUMN] == pytest.approx(0.0)
    assert res.loc["ABSENT_ONLY", PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(0.0)


def test_load_orfdata_translation_table_case_insensitive_and_alpha(monkeypatch):
    """load_orfdata_translation_table handles mixed-case rate columns and propagates alpha (#873)."""
    import sys

    mixed_rate = pd.DataFrame([
        {"transcript_id": "ENST00000367770.8", "Translation_Rate": 3.5},
    ])
    monkeypatch.setitem(
        sys.modules,
        "orfdata",
        SimpleNamespace(__version__="0.90.0", load_translation_rate=lambda **kwargs: mixed_rate),
    )
    loaded = load_orfdata_translation_table("human")
    assert loaded[TRANSLATION_RATE_COLUMN].iloc[0] == pytest.approx(3.5)

    # Non-default alpha on linear-only table must fail loudly instead of silently ignoring alpha
    with pytest.raises(ValueError, match="alpha=0.5"):
        load_orfdata_translation_table("human", alpha=0.5)

    # When both linear rate and log2 efficiency exist, non-default alpha recomputes 2^(alpha * score)
    # and propagates alpha cleanly into predict_protein_synthesis_rate() without double-scaling
    both_cols = pd.DataFrame([
        {"transcript_id": "ENST00000367770.8", "Translation_Rate": 4.0, "log2_translation_efficiency": 2.0},
    ])
    monkeypatch.setitem(
        sys.modules,
        "orfdata",
        SimpleNamespace(__version__="0.90.0", load_translation_rate=lambda **kwargs: both_cols),
    )
    loaded_alpha = load_orfdata_translation_table("human", alpha=0.5)
    assert loaded_alpha[TRANSLATION_RATE_COLUMN].iloc[0] == pytest.approx(2.0)
    synth_alpha = predict_protein_synthesis_rate(
        {"PEP": ["ENST00000367770"]},
        transcript_tpm={"ENST00000367770": 10.0},
        transcript_translation=loaded_alpha,
    ).set_index("peptide")
    assert synth_alpha.loc["PEP", TRANSLATION_RATE_COLUMN] == pytest.approx(2.0)
    assert synth_alpha.loc["PEP", PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(20.0)


def test_normalize_transcript_id_and_extract_ensembl_release_edge_cases():
    """normalize_transcript_id delegates to is_stated and release rejects np.bool_/fractional floats (#874)."""
    from topiary.protein_synthesis import _extract_ensembl_release

    assert normalize_transcript_id(pd.NaT) == ""
    assert normalize_transcript_id(pd.NA) == ""
    assert normalize_transcript_id("null") == ""
    assert normalize_transcript_id("NaT") == ""
    assert normalize_transcript_id("NA") == ""

    with pytest.raises(ValueError, match="integer"):
        _extract_ensembl_release(pd.DataFrame({"ensembl_release": [np.bool_(True)]}), label="x")
    with pytest.raises(ValueError, match="integer"):
        _extract_ensembl_release(pd.DataFrame({"ensembl_release": [115.5]}), label="x")
    with pytest.raises(ValueError, match="integer"):
        predict_protein_synthesis_rate(
            {"SIINFEKL": ["ENST00000000001"]},
            ensembl_release=np.bool_(True),  # type: ignore[arg-type]
        )
    assert _extract_ensembl_release(pd.DataFrame({"ensembl_release": [115.0]}), label="x") == 115


# ---------------------------------------------------------------------------
# #936 & #946: orfdata load_translation_table / SimpleTE + exp(score) synthesis
# ---------------------------------------------------------------------------


def _grch38_r115_orfdata_slice(*, include_tissues: bool = True, units: str = "compositional_regression_residual") -> pd.DataFrame:
    """Offline slice matching orfdata 0.85.0 TranslationTable GRCh38 Ensembl 115 schema."""
    rows = [
        {
            "transcript_id": "ENST00000290219",
            "transcript_version": 11,
            "gene_id": "ENSG00000100001",
            "is_canonical": True,
            "utr5_len": 120,
            "missing_5utr": False,
            "cds_len": 900,
            "utr3_len": 300,
            "mean_predicted_te": -0.0860,
            "std_predicted_te": 0.035,
            "unavailable_reason": pd.NA,
            "species": "homo_sapiens",
            "assembly": "GRCh38",
            "ensembl_release": 115,
            "model": "ribonn",
            "model_version": "zenodo:17258709",
            "modality": "predicted",
            "units": units,
            "transfer": False,
        },
        {
            "transcript_id": "ENST00000007722",
            "transcript_version": 11,
            "gene_id": "ENSG00000100002",
            "is_canonical": True,
            "utr5_len": 0,
            "missing_5utr": True,
            "cds_len": 600,
            "utr3_len": 150,
            "mean_predicted_te": float("nan"),
            "std_predicted_te": float("nan"),
            "unavailable_reason": "missing_5utr",
            "species": "homo_sapiens",
            "assembly": "GRCh38",
            "ensembl_release": 115,
            "model": "ribonn",
            "model_version": "zenodo:17258709",
            "modality": "predicted",
            "units": units,
            "transfer": False,
        },
    ]
    df = pd.DataFrame(rows)
    if include_tissues:
        df["te_HepG2"] = [-0.050, float("nan")]
        df["te_K562"] = [-0.120, float("nan")]
    return df


def test_ln_compositional_regression_residual_and_ln_vs_log2_bases():
    """#946 + base-e vs base-2 audit: exp(ln(2)) -> 25.0 vs 2**(ln(2)) -> 21.17."""
    links = {"PEP_EXP": ["ENST00000100001.1", "ENST00000100002.1"]}
    tpm = {"ENST00000100001.1": 10.0, "ENST00000100002.1": 5.0}
    scores = {"ENST00000100001.1": math.log(2.0), "ENST00000100002.1": 0.0}

    rel = predict_protein_synthesis_rate(
        links,
        transcript_tpm=tpm,
        transcript_translation=scores,
        translation_units=LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
        ensembl_release=115,
    ).set_index("peptide")
    assert rel.loc["PEP_EXP", PEPTIDE_TPM_COLUMN] == pytest.approx(15.0)
    assert rel.loc["PEP_EXP", RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(25.0)
    assert rel.loc["PEP_EXP", RELATIVE_TRANSLATION_WEIGHT_COLUMN] == pytest.approx(25.0 / 15.0)
    assert rel.loc["PEP_EXP", LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN] == pytest.approx(
        (10.0 * math.log(2.0)) / 15.0
    )
    assert PROTEIN_SYNTHESIS_RATE_COLUMN not in rel.columns
    assert TRANSLATION_RATE_COLUMN not in rel.columns

    # Natural-log ratio models (UTR-LM translation efficiency heads, Cao-RF, MTtrans RP): self-describing DataFrame -> exp(alpha * score)
    ln_df = pd.DataFrame([
        {
            "transcript_id": "ENST00000100001.1",
            "te_log": math.log(2.0),
            "units": LN_TRANSLATION_EFFICIENCY_UNITS,
            "ensembl_release": 115,
        },
        {
            "transcript_id": "ENST00000100002.1",
            "te_log": 0.0,
            "units": LN_TRANSLATION_EFFICIENCY_UNITS,
            "ensembl_release": 115,
        },
    ])
    ln_res = predict_protein_synthesis_rate(
        links,
        transcript_tpm=tpm,
        transcript_translation=ln_df,
        ensembl_release=115,
    )
    assert ln_res.attrs["translation_score_units"] == LN_TRANSLATION_EFFICIENCY_UNITS
    assert ln_res.attrs["topiary_translation_efficiency_alpha"] == pytest.approx(1.0)
    ln_by_pep = ln_res.set_index("peptide")
    assert ln_by_pep.loc["PEP_EXP", PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(25.0)
    assert ln_by_pep.loc["PEP_EXP", TRANSLATION_RATE_COLUMN] == pytest.approx(25.0 / 15.0)
    assert ln_by_pep.loc["PEP_EXP", LN_TRANSLATION_EFFICIENCY_COLUMN] == pytest.approx(
        (10.0 * math.log(2.0)) / 15.0
    )

    # alpha scaling on natural-log ratio: exp(0.5 * ln(4)) == 2.0
    ln_alpha = predict_protein_synthesis_rate(
        {"PEP": ["ENST00000100001.1"]},
        transcript_tpm={"ENST00000100001.1": 10.0},
        transcript_translation={"ENST00000100001.1": math.log(4.0)},
        translation_units=LN_TRANSLATION_EFFICIENCY_UNITS,
        alpha=0.5,
    ).set_index("peptide")
    assert ln_alpha.loc["PEP", TRANSLATION_RATE_COLUMN] == pytest.approx(2.0)
    assert ln_alpha.loc["PEP", PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(20.0)

    # Base-2 log ratio (classical paired Ribo-seq): 2**s -> ~21.17
    log2_res = predict_protein_synthesis_rate(
        links,
        transcript_tpm=tpm,
        transcript_translation=scores,
        translation_units=LOG2_TRANSLATION_EFFICIENCY_UNITS,
        ensembl_release=115,
    )
    assert log2_res.attrs["translation_score_units"] == LOG2_TRANSLATION_EFFICIENCY_UNITS
    assert log2_res.attrs["topiary_translation_efficiency_alpha"] == pytest.approx(1.0)
    log2_by_pep = log2_res.set_index("peptide")
    assert log2_by_pep.loc["PEP_EXP", PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(
        10.0 * (2.0 ** math.log(2.0)) + 5.0
    )
    assert log2_by_pep.loc["PEP_EXP", PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(21.17, abs=0.01)

    # Cross-unit mismatches and linear MRL units must fail loudly
    with pytest.raises(ValueError, match="Conflicting translation units"):
        predict_protein_synthesis_rate(
            links,
            transcript_tpm=tpm,
            transcript_translation=ln_df,
            translation_units=LOG2_TRANSLATION_EFFICIENCY_UNITS,
        )
    log2_tagged = pd.DataFrame([
        {
            "transcript_id": "ENST00000100001.1",
            "log2_translation_efficiency": 1.0,
            "units": LOG2_TRANSLATION_EFFICIENCY_UNITS,
        }
    ])
    with pytest.raises(ValueError, match="Conflicting translation units"):
        predict_protein_synthesis_rate(
            links,
            transcript_tpm=tpm,
            transcript_translation=log2_tagged,
            translation_units=LN_TRANSLATION_EFFICIENCY_UNITS,
        )
    for bad_mrl in (LINEAR_MEAN_RIBOSOME_LOAD_UNITS, "mean_ribosome_load"):
        mrl_df = pd.DataFrame([
            {
                "transcript_id": "ENST00000100001.1",
                "mean_ribosome_load": 6.2,
                "units": bad_mrl,
            }
        ])
        with pytest.raises(ValueError, match="Mean Ribosome Load"):
            predict_protein_synthesis_rate(
                links,
                transcript_tpm=tpm,
                transcript_translation=mrl_df,
            )
        with pytest.raises(ValueError, match="Mean Ribosome Load"):
            predict_protein_synthesis_rate(
                links,
                transcript_tpm=tpm,
                transcript_translation=scores,
                translation_units=bad_mrl,
            )

    # DNA-only mode leaves relative_protein_synthesis_rate and peptide_tpm NaN,
    # applying exp(s) per transcript before averaging weights.
    dna_only = predict_protein_synthesis_rate(
        links,
        transcript_tpm=None,
        transcript_translation=scores,
        translation_units=LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
    ).set_index("peptide")
    assert math.isnan(dna_only.loc["PEP_EXP", PEPTIDE_TPM_COLUMN])
    assert math.isnan(dna_only.loc["PEP_EXP", RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN])
    assert dna_only.loc["PEP_EXP", RELATIVE_TRANSLATION_WEIGHT_COLUMN] == pytest.approx(1.5)
    assert dna_only.loc["PEP_EXP", LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN] == pytest.approx(
        0.5 * math.log(2.0)
    )

    # attach_protein_synthesis_rate attaches ln_translation_efficiency cleanly
    pred_df = _make_pred_df([
        {"peptide": "PEP_EXP", "allele": "HLA-A*02:01", "score": 0.95, "percentile_rank": 0.2},
    ])
    attached_ln = attach_protein_synthesis_rate(
        pred_df,
        links,
        transcript_tpm=tpm,
        transcript_translation=ln_df,
        ensembl_release=115,
    )
    assert attached_ln.loc[0, LN_TRANSLATION_EFFICIENCY_COLUMN] == pytest.approx(
        (10.0 * math.log(2.0)) / 15.0
    )
    assert attached_ln.loc[0, PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(25.0)
    assert attached_ln.attrs["translation_score_units"] == LN_TRANSLATION_EFFICIENCY_UNITS


def test_load_orfdata_translation_table_grch38_slice_versions_panels_and_missingness(
    monkeypatch, tmp_path
):
    """Connect load_orfdata_translation_table to orfdata.load_translation_table (#936, #946)."""
    import sys

    class FakeTranslationTable:
        def __init__(self, frame: pd.DataFrame, *, species: str, assembly: str, ensembl_release: int):
            self.species = species
            self.assembly = assembly
            self.ensembl_release = ensembl_release
            self.frame = frame.set_index("transcript_id", drop=False)

    calls: list[dict] = []

    def fake_load_translation_table(**kwargs):
        calls.append(dict(kwargs))
        if kwargs.get("path") is not None:
            frame = pd.read_parquet(kwargs["path"])
        else:
            frame = _grch38_r115_orfdata_slice(include_tissues=bool(kwargs.get("include_tissues")))
        return FakeTranslationTable(
            frame,
            species=kwargs["species"],
            assembly=kwargs["assembly"],
            ensembl_release=kwargs["ensembl_release"],
        )

    fake_orfdata = SimpleNamespace(
        __version__="0.85.0",
        translation_releases=lambda: [
            {"species": "homo_sapiens", "assembly": "GRCh38", "ensembl_release": 115},
            {"species": "mus_musculus", "assembly": "GRCm39", "ensembl_release": 115},
            {"species": "canis_lupus_familiaris", "assembly": "ROS_Cfam_1.0", "ensembl_release": 115},
        ],
        load_translation_table=fake_load_translation_table,
    )
    monkeypatch.setitem(sys.modules, "orfdata", fake_orfdata)

    # Mean summary (auto-resolving unique pinned GRCh38/115 release for human)
    mean_df = load_orfdata_translation_table("human")
    assert calls[-1]["assembly"] == "GRCh38"
    assert calls[-1]["ensembl_release"] == 115
    assert calls[-1]["include_tissues"] is False
    assert mean_df["versioned_transcript_id"].tolist() == [
        "ENST00000290219.11",
        "ENST00000007722.11",
    ]
    assert mean_df.loc[0, LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN] == pytest.approx(-0.0860)
    assert mean_df.loc[0, RELATIVE_TRANSLATION_WEIGHT_COLUMN] == pytest.approx(math.exp(-0.0860))
    assert math.isnan(mean_df.loc[1, RELATIVE_TRANSLATION_WEIGHT_COLUMN])
    assert mean_df.loc[1, "unavailable_reason"] == "missing_5utr"
    assert mean_df.attrs["units"] == LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS
    assert mean_df.loc[0, "units"] == LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS
    assert mean_df.attrs["panel"] == "mean"
    assert mean_df.attrs["ensembl_release"] == 115
    assert mean_df.attrs["assembly"] == "GRCh38"

    # Explicit tissue panel selection (both bare 'HepG2' and 'te_K562')
    hepg2_df = load_orfdata_translation_table(
        "human", assembly="GRCh38", ensembl_release=115, panel="HepG2"
    )
    assert calls[-1]["include_tissues"] is True
    assert hepg2_df.loc[0, LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN] == pytest.approx(-0.050)
    assert hepg2_df.loc[0, RELATIVE_TRANSLATION_WEIGHT_COLUMN] == pytest.approx(math.exp(-0.050))
    assert hepg2_df.attrs["panel"] == "HepG2"

    k562_df = load_orfdata_translation_table(
        "human", assembly="GRCh38", ensembl_release=115, cell_type="te_K562"
    )
    assert k562_df.loc[0, LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN] == pytest.approx(-0.120)
    assert k562_df.attrs["panel"] == "K562"

    with pytest.raises(ValueError, match="Unknown orfdata translation panel"):
        load_orfdata_translation_table("human", assembly="GRCh38", ensembl_release=115, panel="NoSuchCell")

    with pytest.raises(ValueError, match="ln_compositional_regression_residual"):
        load_orfdata_translation_table("human", assembly="GRCh38", ensembl_release=115, alpha=0.5)

    # Local Parquet slice path round-trip
    parquet_path = tmp_path / "grch38_r115_slice.parquet"
    _grch38_r115_orfdata_slice(include_tissues=True).to_parquet(parquet_path)
    from_path = load_orfdata_translation_table(
        "human", assembly="GRCh38", ensembl_release=115, panel="HepG2", path=parquet_path
    )
    assert from_path.loc[0, RELATIVE_TRANSLATION_WEIGHT_COLUMN] == pytest.approx(math.exp(-0.050))

    # End-to-end predict_protein_synthesis_rate with self-describing normalized DataFrame
    # AND directly with raw FakeTranslationTable (no double exp!)
    links = {
        "SCORED_PEP": ["ENST00000290219.11"],
        "UNSCORED_PEP": ["ENST00000007722.11"],
    }
    tpm = {"ENST00000290219.11": 10.0, "ENST00000007722.11": 10.0}
    raw_table = fake_load_translation_table(
        species="homo_sapiens", assembly="GRCh38", ensembl_release=115, include_tissues=False
    )
    for src in (mean_df, raw_table):
        synth = predict_protein_synthesis_rate(
            links,
            transcript_tpm=tpm,
            transcript_translation=src,
            ensembl_release=115,
        ).set_index("peptide")
        assert synth.loc["SCORED_PEP", RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(
            10.0 * math.exp(-0.0860)
        )
        assert synth.loc["SCORED_PEP", RELATIVE_TRANSLATION_WEIGHT_COLUMN] == pytest.approx(
            math.exp(-0.0860)
        )
        assert synth.loc["SCORED_PEP", LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN] == pytest.approx(
            -0.0860
        )
        assert synth.loc["SCORED_PEP", "n_translation_matched_transcripts"] == 1
        assert synth.loc["UNSCORED_PEP", RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(10.0)
        assert math.isnan(synth.loc["UNSCORED_PEP", RELATIVE_TRANSLATION_WEIGHT_COLUMN])
        assert synth.loc["UNSCORED_PEP", "n_translation_missing_transcripts"] == 1
        assert synth.loc["UNSCORED_PEP", "unavailable_reasons"] == "missing_5utr"

    # Explicit compatible translation_units="relative_translation_weight" on normalized table works too
    synth_explicit_w = predict_protein_synthesis_rate(
        links,
        transcript_tpm=tpm,
        transcript_translation=mean_df,
        translation_units=RELATIVE_TRANSLATION_WEIGHT_UNITS,
        ensembl_release=115,
    ).set_index("peptide")
    assert synth_explicit_w.loc["SCORED_PEP", RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(
        10.0 * math.exp(-0.0860)
    )

    # Without RNA, synthesis rate stays NaN
    no_rna = predict_protein_synthesis_rate(
        links,
        transcript_tpm=None,
        transcript_translation=mean_df,
        ensembl_release=115,
    ).set_index("peptide")
    assert math.isnan(no_rna.loc["SCORED_PEP", RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN])
    assert math.isnan(no_rna.loc["UNSCORED_PEP", RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN])

    # Transcript version mismatch MUST fail before stripping Ensembl versions
    with pytest.raises(ValueError, match="Transcript version mismatch"):
        predict_protein_synthesis_rate(
            {"BAD_VER": ["ENST00000290219.10"]},
            transcript_tpm={"ENST00000290219.10": 10.0},
            transcript_translation=mean_df,
            ensembl_release=115,
        )

    # Assembly mismatch fails loudly
    with pytest.raises(ValueError, match="Assembly mismatch"):
        predict_protein_synthesis_rate(
            links,
            transcript_tpm=tpm,
            transcript_translation=mean_df,
            assembly="GRCh37",
            ensembl_release=115,
        )

    # Requesting log2, ln_translation_efficiency, or calibrated linear_translation_rate on
    # a compositional regression residual table fails loudly.
    for incompatible_unit in (
        LOG2_TRANSLATION_EFFICIENCY_UNITS,
        LN_TRANSLATION_EFFICIENCY_UNITS,
        LINEAR_TRANSLATION_RATE_UNITS,
    ):
        with pytest.raises(ValueError, match="Conflicting translation units"):
            predict_protein_synthesis_rate(
                links,
                transcript_tpm=tpm,
                transcript_translation=mean_df,
                translation_units=incompatible_unit,
            )

    # attach_protein_synthesis_rate attaches relative_* columns cleanly onto TopiaryResult & DataFrame
    pred_df = _make_pred_df([
        {"peptide": "SCORED_PEP", "allele": "HLA-A*02:01", "score": 0.95, "percentile_rank": 0.2},
        {"peptide": "UNSCORED_PEP", "allele": "HLA-A*02:01", "score": 0.95, "percentile_rank": 0.2},
    ])
    attached = attach_protein_synthesis_rate(
        TopiaryResult(pred_df),
        links,
        transcript_tpm=tpm,
        transcript_translation=mean_df,
        ensembl_release=115,
        include_counts=True,
    )
    assert isinstance(attached, TopiaryResult)
    assert attached.df.loc[0, RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(
        10.0 * math.exp(-0.0860)
    )
    assert attached.df.loc[1, "unavailable_reasons"] == "missing_5utr"
    expr = odds_synthesis_expression(abundance_column=RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN)
    assert repr(parse(repr(expr))) == repr(expr)
    scores = evaluate_scores(attached.df, expr)
    assert scores.iloc[0] < scores.iloc[1]  # weight ~0.918 < neutral 1.0


def test_load_orfdata_translation_table_dog_transfer_and_unknown_units_rejection(monkeypatch):
    """Dog transfer tables preserve transfer metadata; unknown score units fail loudly (#936, #946)."""
    import sys

    dog_df = pd.DataFrame([
        {
            "transcript_id": "ENSCAFT00000010001",
            "transcript_version": 2,
            "gene_id": "ENSCAFG00000010001",
            "is_canonical": True,
            "utr5_len": 40,
            "missing_5utr": False,
            "cds_len": 600,
            "utr3_len": 200,
            "mean_predicted_te": 0.15,
            "std_predicted_te": float("nan"),
            "human_mean_predicted_te": 0.10,
            "mouse_mean_predicted_te": 0.20,
            "unavailable_reason": pd.NA,
            "species": "canis_lupus_familiaris",
            "assembly": "ROS_Cfam_1.0",
            "ensembl_release": 115,
            "model": "ribonn",
            "model_version": "zenodo:17258709",
            "modality": "predicted",
            "units": "compositional_regression_residual",
            "transfer": True,
        }
    ])

    def fake_dog_loader(**kwargs):
        if kwargs.get("include_tissues"):
            raise ValueError("Cross-species transfer has no native tissue predictions")
        return SimpleNamespace(frame=dog_df.set_index("transcript_id", drop=False))

    monkeypatch.setitem(
        sys.modules,
        "orfdata",
        SimpleNamespace(
            __version__="0.85.0",
            translation_releases=lambda: [
                {"species": "canis_lupus_familiaris", "assembly": "ROS_Cfam_1.0", "ensembl_release": 115},
            ],
            load_translation_table=fake_dog_loader,
        ),
    )
    loaded_dog = load_orfdata_translation_table("dog")
    assert loaded_dog.attrs["transfer"] is True
    assert loaded_dog.attrs["assembly"] == "ROS_Cfam_1.0"
    assert loaded_dog.attrs["units"] == LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS
    assert loaded_dog.loc[0, RELATIVE_TRANSLATION_WEIGHT_COLUMN] == pytest.approx(math.exp(0.15))
    assert loaded_dog.loc[0, "human_mean_predicted_te"] == pytest.approx(0.10)
    with pytest.raises(ValueError, match="no native tissue predictions"):
        load_orfdata_translation_table("dog", panel="HepG2")

    # Unknown score units and linear Mean Ribosome Load rejected loudly
    bad_units = _grch38_r115_orfdata_slice(include_tissues=False, units="arbitrary_zscore")
    monkeypatch.setitem(
        sys.modules,
        "orfdata",
        SimpleNamespace(
            __version__="0.85.0",
            load_translation_table=lambda **kwargs: SimpleNamespace(
                frame=bad_units.set_index("transcript_id", drop=False)
            ),
        ),
    )
    with pytest.raises(ValueError, match="Unsupported translation score units"):
        load_orfdata_translation_table("human", assembly="GRCh38", ensembl_release=115)
    with pytest.raises(ValueError, match="Unsupported translation score units"):
        predict_protein_synthesis_rate(
            {"PEP": ["ENST00000290219.11"]},
            transcript_tpm={"ENST00000290219.11": 10.0},
            transcript_translation=bad_units,
        )

    for bad_mrl in (LINEAR_MEAN_RIBOSOME_LOAD_UNITS, "mean_ribosome_load"):
        mrl_units = _grch38_r115_orfdata_slice(include_tissues=False, units=bad_mrl)
        monkeypatch.setitem(
            sys.modules,
            "orfdata",
            SimpleNamespace(
                __version__="0.85.0",
                load_translation_table=lambda frame=mrl_units, **kwargs: SimpleNamespace(
                    frame=frame.set_index("transcript_id", drop=False)
                ),
            ),
        )
        with pytest.raises(ValueError, match="Mean Ribosome Load"):
            load_orfdata_translation_table("human", assembly="GRCh38", ensembl_release=115)

    # Natural-log ratio table (UTR-LM / Cao-RF / MTtrans) loads via exp(alpha * score)
    ln_units = _grch38_r115_orfdata_slice(
        include_tissues=False, units=LN_TRANSLATION_EFFICIENCY_UNITS
    )
    ln_units["ln_translation_efficiency"] = [math.log(2.0), float("nan")]
    monkeypatch.setitem(
        sys.modules,
        "orfdata",
        SimpleNamespace(
            __version__="0.85.0",
            load_translation_table=lambda **kwargs: SimpleNamespace(
                frame=ln_units.set_index("transcript_id", drop=False)
            ),
        ),
    )
    loaded_ln = load_orfdata_translation_table("human", assembly="GRCh38", ensembl_release=115)
    assert loaded_ln.loc[0, LN_TRANSLATION_EFFICIENCY_COLUMN] == pytest.approx(math.log(2.0))
    assert loaded_ln.loc[0, TRANSLATION_RATE_COLUMN] == pytest.approx(2.0)

    # Expanded future orfdata#292 residual & tissue panel column names load seamlessly
    expanded_df = _grch38_r115_orfdata_slice(
        include_tissues=False, units=LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS
    ).rename(columns={"mean_predicted_te": "mean_ln_translation_efficiency_residual"})
    expanded_df["ln_translation_efficiency_residual_HepG2"] = [-0.050, float("nan")]
    monkeypatch.setitem(
        sys.modules,
        "orfdata",
        SimpleNamespace(
            __version__="0.90.0",
            load_translation_table=lambda **kwargs: SimpleNamespace(
                frame=expanded_df.set_index("transcript_id", drop=False)
            ),
        ),
    )
    loaded_exp = load_orfdata_translation_table(
        "human", assembly="GRCh38", ensembl_release=115, panel="HepG2"
    )
    assert loaded_exp.loc[0, LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN] == pytest.approx(-0.050)
    assert loaded_exp.loc[0, RELATIVE_TRANSLATION_WEIGHT_COLUMN] == pytest.approx(math.exp(-0.050))


def test_predict_orfdata_translation_weights_simplete_offline_and_dna_expressions(monkeypatch):
    """Offline SimpleTE adapter scores spliced transcripts into exp(score) weights (#936, #946)."""
    import sys
    from topiary import predict_orfdata_translation_weights

    class FakeSimpleTE:
        name = "simple"
        model_version = "3"
        training_revision = "c765f17b584a"

        def predict(self, transcripts: pd.DataFrame, *, species: str | None = None) -> pd.DataFrame:
            return pd.DataFrame(
                {"mean_te": [-0.3449] * len(transcripts), "HepG2": [-0.20] * len(transcripts)},
                index=transcripts["transcript_id"],
            )

    def fake_exclusion(seq, start, end, species):
        return "missing_5utr" if start < 1 else None

    monkeypatch.setitem(
        sys.modules,
        "orfdata",
        SimpleNamespace(
            __version__="0.85.0",
            load_simple_te=lambda sp, **kw: FakeSimpleTE(),
            ribonn_exclusion=fake_exclusion,
        ),
    )

    tx_rows = pd.DataFrame([
        {
            "transcript_id": "ENST00000290219.11",
            "tx_sequence": "AAACCCATGGCTGCTTAAGGG",
            "utr5_size": 6,
            "cds_size": 12,
        },
        {
            "transcript_id": "ENST00000007722.11",
            "tx_sequence": "ATGGCTGCTTAAGGG",
            "utr5_size": 0,
            "cds_size": 12,
        },
    ])

    mean_w = predict_orfdata_translation_weights(
        tx_rows, species="human", assembly="GRCh38", ensembl_release=115
    )
    assert mean_w.loc[0, LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN] == pytest.approx(-0.3449)
    assert mean_w.loc[0, RELATIVE_TRANSLATION_WEIGHT_COLUMN] == pytest.approx(math.exp(-0.3449))
    assert math.isnan(mean_w.loc[1, RELATIVE_TRANSLATION_WEIGHT_COLUMN])
    assert mean_w.loc[1, "unavailable_reason"] == "missing_5utr"
    assert mean_w.attrs["units"] == LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS
    assert mean_w.attrs["training_revision"] == "c765f17b584a"
    assert mean_w.attrs["model_version"] == "3"

    hepg2_w = predict_orfdata_translation_weights(tx_rows, species="human", panel="HepG2")
    assert hepg2_w.loc[0, LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN] == pytest.approx(-0.20)
    assert hepg2_w.loc[0, RELATIVE_TRANSLATION_WEIGHT_COLUMN] == pytest.approx(math.exp(-0.20))

    with pytest.raises(ValueError, match="Unknown orfdata CPU translation model panel"):
        predict_orfdata_translation_weights(tx_rows, species="human", panel="MissingCell")
    with pytest.raises(ValueError, match="human and mouse"):
        predict_orfdata_translation_weights(tx_rows, species="dog", model_mode="simple")

    # Cross-species dog transfer via model_mode="auto"/"joint" averages human+mouse with transfer=True
    class FakeJointModel:
        name = "joint"
        model_version = "3"
        training_revision = "c765f17b584a"

        def predict(self, transcripts: pd.DataFrame, *, species: str | None = None) -> pd.DataFrame:
            val = 0.10 if species == "human" else 0.30
            return pd.DataFrame(
                {"mean_ln_translation_efficiency_residual": [val] * len(transcripts)},
                index=transcripts["transcript_id"],
            )

    dog_w = predict_orfdata_translation_weights(
        tx_rows,
        species="dog",
        model=FakeJointModel(),
        model_mode="auto",
        weight_alpha=0.5,
    )
    assert dog_w.attrs["transfer"] is True
    assert dog_w.loc[0, LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN] == pytest.approx(0.20)
    assert dog_w.loc[0, RELATIVE_TRANSLATION_WEIGHT_COLUMN] == pytest.approx(math.exp(0.10))
    assert dog_w.loc[0, "human_mean_ln_translation_efficiency_residual"] == pytest.approx(0.10)
    assert dog_w.loc[0, "mouse_mean_ln_translation_efficiency_residual"] == pytest.approx(0.30)
    with pytest.raises(ValueError, match="Cross-species transfer"):
        predict_orfdata_translation_weights(tx_rows, species="dog", model=FakeJointModel(), panel="HepG2")

    synth = predict_protein_synthesis_rate(
        {"P1": ["ENST00000290219.11"], "P2": ["ENST00000007722.11"]},
        transcript_tpm={"ENST00000290219.11": 20.0, "ENST00000007722.11": 20.0},
        transcript_translation=mean_w,
        ensembl_release=115,
    ).set_index("peptide")
    assert synth.loc["P1", RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(
        20.0 * math.exp(-0.3449)
    )
    assert synth.loc["P2", RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(20.0)

    # DNA-only DSL builders support rate_column="relative_translation_weight"
    dna_odds = odds_synthesis_expression(
        dna_only=True, rate_column=RELATIVE_TRANSLATION_WEIGHT_COLUMN
    )
    dna_inv = inv_rank_synthesis_expression(
        dna_only=True, rate_column=RELATIVE_TRANSLATION_WEIGHT_COLUMN
    )
    assert RELATIVE_TRANSLATION_WEIGHT_COLUMN in repr(dna_odds)
    assert repr(parse(repr(dna_odds))) == repr(dna_odds)
    assert repr(parse(repr(dna_inv))) == repr(dna_inv)
    with pytest.raises(ValueError, match="rate_column applies only when dna_only=True"):
        odds_synthesis_expression(rate_column=RELATIVE_TRANSLATION_WEIGHT_COLUMN)


def test_load_orfdata_translation_table_with_real_orfdata_translation_table_when_installed(
    tmp_path,
):
    """Exercise real orfdata>=0.85.0 load_translation_table() offline via a local Parquet slice (#936, #946)."""
    import orfdata

    if not hasattr(orfdata, "load_translation_table"):
        pytest.skip(f"orfdata {getattr(orfdata, '__version__', 'unknown')} predates load_translation_table")

    slice_df = _grch38_r115_orfdata_slice(include_tissues=False)
    slice_df["unavailable_reason"] = slice_df["unavailable_reason"].astype("string")
    parquet_path = tmp_path / "real_grch38_r115_summary.parquet"
    slice_df.to_parquet(parquet_path, index=False)

    loaded = load_orfdata_translation_table(
        species="human",
        assembly="GRCh38",
        ensembl_release=115,
        path=parquet_path,
    )
    assert loaded.loc[0, "versioned_transcript_id"] == "ENST00000290219.11"
    assert loaded.loc[0, LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN] == pytest.approx(-0.0860)
    assert loaded.loc[0, RELATIVE_TRANSLATION_WEIGHT_COLUMN] == pytest.approx(math.exp(-0.0860))
    assert math.isnan(loaded.loc[1, RELATIVE_TRANSLATION_WEIGHT_COLUMN])
    assert loaded.loc[1, "unavailable_reason"] == "missing_5utr"

    synth = predict_protein_synthesis_rate(
        {"SCORED": ["ENST00000290219.11"], "UNSCORED": ["ENST00000007722.11"]},
        transcript_tpm={"ENST00000290219.11": 10.0, "ENST00000007722.11": 10.0},
        transcript_translation=loaded,
        ensembl_release=115,
    ).set_index("peptide")
    assert synth.loc["SCORED", RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(
        10.0 * math.exp(-0.0860)
    )
    assert synth.loc["UNSCORED", RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(10.0)
    assert synth.loc["UNSCORED", "unavailable_reasons"] == "missing_5utr"
