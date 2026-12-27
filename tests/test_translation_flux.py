"""Tests for peptide-level coding-transcript summed TPM, TE flux, and odds/rank DSL (#855)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from topiary import (
    CODING_TX_TPM_SUM_COLUMN,
    DEFAULT_HLA_C_WEIGHT,
    DEFAULT_ODDS_MAX_PROB,
    DEFAULT_RANK_EPS,
    DEFAULT_TE_ALPHA,
    Column,
    EvalContext,
    InverseRankExpr,
    LocusWeight,
    OddsExpr,
    Presentation,
    SelectionPolicy,
    TopiaryResult,
    TranslatedFlux,
    TranslationEfficiency,
    attach_translated_flux,
    compute_peptide_translated_flux,
    evaluate_scores,
    evaluate_selection_policy,
    inverse_rank_flux_expression,
    load_orfdata_translation_efficiency,
    normalize_transcript_id,
    odds_flux_expression,
)
from topiary.ranking import parse


def _make_presentation_df(rows: list[dict]) -> pd.DataFrame:
    """Build a minimal Topiary-shaped prediction DataFrame with mhcflurry presentation."""
    defaults = {
        "kind": "pMHC_presentation",
        "prediction_method_name": "mhcflurry",
        "prediction_method_version": "2.5.0",
        "source_sequence_name": "src",
        "peptide_offset": 0,
        "peptide_length": 9,
    }
    records = [{**defaults, **r} for r in rows]
    df = pd.DataFrame(records)
    if "peptide" in df.columns:
        df["peptide_length"] = df["peptide"].str.len()
    return df


def test_normalize_transcript_id_preserves_par_y_and_strips_version():
    assert normalize_transcript_id("ENST00000367770.8") == "ENST00000367770"
    assert normalize_transcript_id("enst00000381657.7_par_y") == "ENST00000381657_PAR_Y"
    assert normalize_transcript_id("ENSCAFT00000012345.3") == "ENSCAFT00000012345"
    assert normalize_transcript_id("novel_pb_isoform_1") == "novel_pb_isoform_1"
    assert normalize_transcript_id(None) == ""
    assert normalize_transcript_id(float("nan")) == ""
    assert normalize_transcript_id("  ") == ""


def test_compute_peptide_translated_flux_paralog_sum_biotype_filter_and_par_y():
    """Shared MAGEA peptide sums across coding paralogs while excluding NMD/retained-intron."""
    peptide_tx = pd.DataFrame([
        # Shared MAGEA3/4/6 peptide: 3 expressed coding paralogs + 1 retained intron + 1 duplicate row
        {"peptide": "YEFLWGPRAL", "transcript_id": "ENST00000370274.4", "biotype": "protein_coding"},
        {"peptide": "YEFLWGPRAL", "transcript_id": "ENST00000370274.4", "biotype": "protein_coding"},
        {"peptide": "YEFLWGPRAL", "transcript_id": "ENST00000370275.3", "biotype": "protein_coding"},
        {"peptide": "YEFLWGPRAL", "transcript_id": "ENST00000370276.2", "biotype": "protein_coding"},
        {"peptide": "YEFLWGPRAL", "transcript_id": "ENST00000499999.1", "biotype": "retained_intron"},
        {"peptide": "YEFLWGPRAL", "transcript_id": "ENST00000488888.1", "biotype": "nonsense_mediated_decay"},
        # PAR_Y vs X transcript must not collide after version stripping
        {"peptide": "SIINFEKL", "transcript_id": "ENST00000381657.7", "biotype": "protein_coding"},
        {"peptide": "SIINFEKL", "transcript_id": "ENST00000381657.7_PAR_Y", "biotype": "protein_coding"},
        # Single-transcript gene with explicit is_coding=False filtered out
        {"peptide": "GILGFVFTL", "transcript_id": "ENST00000555555.1", "biotype": "protein_coding", "is_coding": True},
        {"peptide": "GILGFVFTL", "transcript_id": "ENST00000555556.1", "biotype": "protein_coding", "is_coding": False},
    ])
    tpm = {
        "ENST00000370274.4": 10.0,
        "ENST00000370275.3": 20.0,
        "ENST00000370276.2": 30.0,
        "ENST00000499999.1": 500.0,  # retained intron: must NOT enter coding sum
        "ENST00000488888.1": 400.0,  # NMD: must NOT enter coding sum
        "ENST00000381657.7": 4.0,
        "ENST00000381657.7_PAR_Y": 6.0,
        "ENST00000555555.1": 8.0,
        "ENST00000555556.1": 90.0,  # is_coding=False: excluded
    }

    res = compute_peptide_translated_flux(peptide_tx, transcript_tpm=tpm)
    by_pep = res.set_index("peptide")

    # Paralog sum = 10 + 20 + 30 = 60 (not max=30, not +500/+400 noncoding)
    assert by_pep.loc["YEFLWGPRAL", CODING_TX_TPM_SUM_COLUMN] == pytest.approx(60.0)
    assert by_pep.loc["YEFLWGPRAL", "translated_flux"] == pytest.approx(60.0)
    assert by_pep.loc["YEFLWGPRAL", "n_encoding_coding_transcripts"] == 3
    assert by_pep.loc["YEFLWGPRAL", "n_expressed_coding_transcripts"] == 3

    # X + PAR_Y summed cleanly without collision
    assert by_pep.loc["SIINFEKL", CODING_TX_TPM_SUM_COLUMN] == pytest.approx(10.0)
    assert by_pep.loc["SIINFEKL", "n_encoding_coding_transcripts"] == 2

    # is_coding=False excluded
    assert by_pep.loc["GILGFVFTL", CODING_TX_TPM_SUM_COLUMN] == pytest.approx(8.0)
    assert by_pep.loc["GILGFVFTL", "n_encoding_coding_transcripts"] == 1

    # exclude_noncoding=False includes retained_intron + NMD + is_coding=False
    res_all = compute_peptide_translated_flux(
        peptide_tx, transcript_tpm=tpm, exclude_noncoding=False
    ).set_index("peptide")
    assert res_all.loc["YEFLWGPRAL", CODING_TX_TPM_SUM_COLUMN] == pytest.approx(960.0)
    assert res_all.loc["GILGFVFTL", CODING_TX_TPM_SUM_COLUMN] == pytest.approx(98.0)


def test_compute_peptide_translated_flux_true_per_transcript_te_weighting():
    """Per-transcript sum_t TPM(t) * 2^(alpha * TE(t)) differs from mean-TE approximation."""
    peptide_tx = {
        "ELAGIGILTV": ["ENST00000100001.1", "ENST00000100002.1"],
        # Canine / novel transcript with missing/NaN 5' UTR TE in RNA+TE mode -> neutral 1.0x
        "CANINEPEP": ["ENSCAFT00000000001.1", "ENSCAFT00000000002.1"],
    }
    tpm = pd.DataFrame([
        {"Name": "ENST00000100001.1", "TPM": 10.0},  # high TE (+2 -> 4x)
        {"Name": "ENST00000100002.1", "TPM": 10.0},  # low TE (-2 -> 0.25x)
        {"Name": "ENSCAFT00000000001.1", "TPM": 12.0},
        {"Name": "ENSCAFT00000000002.1", "TPM": 8.0},
    ])
    te = pd.DataFrame([
        {"transcript_id": "ENST00000100001.1", "mean_predicted_te": 2.0},
        {"transcript_id": "ENST00000100002.1", "mean_predicted_te": -2.0},
        {"transcript_id": "ENSCAFT00000000001.1", "mean_predicted_te": float("nan")},
        # ENSCAFT00000000002 absent from TE table completely
    ])

    res = compute_peptide_translated_flux(peptide_tx, transcript_tpm=tpm, transcript_te=te, alpha=1.0)
    by_pep = res.set_index("peptide")

    # True per-transcript flux: 10 * 2^2 + 10 * 2^(-2) = 40 + 2.5 = 42.5
    # (Whereas TPM_sum * 2^(mean_TE=0) would wrongly give 20.0!)
    assert by_pep.loc["ELAGIGILTV", CODING_TX_TPM_SUM_COLUMN] == pytest.approx(20.0)
    assert by_pep.loc["ELAGIGILTV", "translated_flux"] == pytest.approx(42.5)
    assert by_pep.loc["ELAGIGILTV", "translation_efficiency"] == pytest.approx(0.0)
    assert by_pep.loc["ELAGIGILTV", "n_te_matched_transcripts"] == 2
    assert by_pep.loc["ELAGIGILTV", "n_te_missing_transcripts"] == 0

    # Canine unannotated 5' UTRs: neutral 1.0x in RNA+TE mode (never dropped / zeroed),
    # while translation_efficiency stays explicitly NaN.
    assert by_pep.loc["CANINEPEP", CODING_TX_TPM_SUM_COLUMN] == pytest.approx(20.0)
    assert by_pep.loc["CANINEPEP", "translated_flux"] == pytest.approx(20.0)
    assert math.isnan(by_pep.loc["CANINEPEP", "translation_efficiency"])
    assert by_pep.loc["CANINEPEP", "n_te_matched_transcripts"] == 0
    assert by_pep.loc["CANINEPEP", "n_te_missing_transcripts"] == 2


def test_compute_peptide_translated_flux_dna_only_preserves_missing_te_and_nan_tpm():
    """DNA-only mode keeps coding_tx_tpm_sum=NaN and explicit NaN for unannotated 5' UTRs."""
    peptide_tx = {
        "HIGH_TE": ["ENST00000200001.1", "ENST00000200002.1"],
        "CANINE_NO_UTR": ["ENSCAFT00000011111.1"],
    }
    te = {
        "ENST00000200001.1": 1.0,
        "ENST00000200002.1": 3.0,
        "ENSCAFT00000011111.1": float("nan"),
    }
    res = compute_peptide_translated_flux(peptide_tx, transcript_tpm=None, transcript_te=te, alpha=0.5)
    by_pep = res.set_index("peptide")

    assert math.isnan(by_pep.loc["HIGH_TE", CODING_TX_TPM_SUM_COLUMN])
    assert by_pep.loc["HIGH_TE", "translation_efficiency"] == pytest.approx(2.0)
    assert by_pep.loc["HIGH_TE", "translated_flux"] == pytest.approx(2.0 ** (0.5 * 2.0))

    assert math.isnan(by_pep.loc["CANINE_NO_UTR", CODING_TX_TPM_SUM_COLUMN])
    assert math.isnan(by_pep.loc["CANINE_NO_UTR", "translation_efficiency"])
    assert math.isnan(by_pep.loc["CANINE_NO_UTR", "translated_flux"])


def test_compute_peptide_translated_flux_release_provenance_and_validation_errors():
    """Ensembl release mismatch and NOMO1-style zero-ID-overlap fail loudly."""
    pt_df = pd.DataFrame([
        {"peptide": "SIINFEKL", "transcript_id": "ENST00000370001.1", "ensembl_release": 115},
    ])
    tpm_r93 = pd.DataFrame([
        {"transcript_id": "ENST00000370001.1", "tpm": 15.0, "ensembl_release": 93},
    ])
    with pytest.raises(ValueError, match="Ensembl release mismatch"):
        compute_peptide_translated_flux(pt_df, transcript_tpm=tpm_r93)

    with pytest.raises(ValueError, match="Ensembl release mismatch"):
        compute_peptide_translated_flux(pt_df, transcript_tpm={"ENST00000370001": 15.0}, ensembl_release=93)

    # Zero transcript ID overlap (e.g. NOMO1 ID churn between releases) raises by default
    with pytest.raises(ValueError, match="Zero transcript ID overlap"):
        compute_peptide_translated_flux(
            {"NOMO1PEP": ["ENST00000561111.1"]},
            transcript_tpm={"ENST00000999999.1": 50.0},
        )

    # Explicit opt-out allows zero-overlap table
    relaxed = compute_peptide_translated_flux(
        {"NOMO1PEP": ["ENST00000561111.1"]},
        transcript_tpm={"ENST00000999999.1": 50.0},
        require_release_match=False,
    )
    assert relaxed.loc[0, CODING_TX_TPM_SUM_COLUMN] == 0.0

    # Negative TPM and conflicting duplicates rejected loudly
    with pytest.raises(ValueError, match="non-negative"):
        compute_peptide_translated_flux({"A": ["ENST00000000001"]}, transcript_tpm={"ENST00000000001": -1.0})

    with pytest.raises(ValueError, match="Conflicting duplicate"):
        compute_peptide_translated_flux(
            {"A": ["ENST00000000001"]},
            transcript_tpm=pd.DataFrame([
                {"transcript_id": "ENST00000000001.1", "tpm": 5.0},
                {"transcript_id": "ENST00000000001.2", "tpm": 9.0},
            ]),
        )


def test_attach_translated_flux_preserves_container_and_does_not_mutate():
    df = _make_presentation_df([
        {"peptide": "YEFLWGPRAL", "allele": "HLA-A*02:01", "score": 0.95, "percentile_rank": 0.2},
        {"peptide": "UNMAPPED", "allele": "HLA-A*02:01", "score": 0.50, "percentile_rank": 2.0},
    ])
    orig_cols = list(df.columns)
    pt = {"YEFLWGPRAL": ["ENST00000370274", "ENST00000370275"]}
    tpm = {"ENST00000370274": 10.0, "ENST00000370275": 15.0}
    te = {"ENST00000370274": 1.0, "ENST00000370275": 0.0}

    attached_df = attach_translated_flux(df, pt, transcript_tpm=tpm, transcript_te=te, include_counts=True)
    assert isinstance(attached_df, pd.DataFrame)
    assert list(df.columns) == orig_cols  # input untouched
    assert attached_df.loc[0, CODING_TX_TPM_SUM_COLUMN] == pytest.approx(25.0)
    assert attached_df.loc[0, "translated_flux"] == pytest.approx(10.0 * 2.0 + 15.0 * 1.0)
    assert attached_df.loc[0, "n_encoding_coding_transcripts"] == 2
    assert math.isnan(attached_df.loc[1, "translated_flux"])

    result = TopiaryResult(df)
    attached_res = attach_translated_flux(result, pt, transcript_tpm=tpm, transcript_te=te)
    assert isinstance(attached_res, TopiaryResult)
    assert attached_res.df.loc[0, "translated_flux"] == pytest.approx(35.0)


def test_locus_weight_uses_mhcgnomes_across_species():
    """Human HLA-C gets c_weight; HLA-A/B, mouse H2, canine DLA, and allele-free rows get 1.0."""
    df = _make_presentation_df([
        {"peptide": "PEPA", "allele": "HLA-A*02:01", "score": 0.9, "percentile_rank": 0.1},
        {"peptide": "PEPB", "allele": "HLA-B*07:02", "score": 0.9, "percentile_rank": 0.1},
        {"peptide": "PEPC1", "allele": "HLA-C*03:04", "score": 0.9, "percentile_rank": 0.1},
        {"peptide": "PEPC2", "allele": "Cw*07:02", "score": 0.9, "percentile_rank": 0.1},
        {"peptide": "PEPM", "allele": "H2-Kb", "score": 0.9, "percentile_rank": 0.1},
        {"peptide": "PEPD", "allele": "DLA-88*508:01", "score": 0.9, "percentile_rank": 0.1},
        {"peptide": "PEPNONE", "allele": "", "score": 0.9, "percentile_rank": 0.1},
    ])
    scores = evaluate_scores(df, LocusWeight(DEFAULT_HLA_C_WEIGHT))
    by_pep = dict(zip(df["peptide"], scores))

    assert by_pep["PEPA"] == pytest.approx(1.0)
    assert by_pep["PEPB"] == pytest.approx(1.0)
    assert by_pep["PEPC1"] == pytest.approx(DEFAULT_HLA_C_WEIGHT)
    assert by_pep["PEPC2"] == pytest.approx(DEFAULT_HLA_C_WEIGHT)
    assert by_pep["PEPM"] == pytest.approx(1.0)
    assert by_pep["PEPD"] == pytest.approx(1.0)
    assert by_pep["PEPNONE"] == pytest.approx(1.0)


def test_odds_and_inverse_rank_geometry_beats_naive_sigmoid_product():
    """Uncompressed odds and inverse-rank preserve elite binders over abundant mediocre binders."""
    # Elite low-abundance binder vs abundant mediocre binder (#855 scoring geometry)
    df = _make_presentation_df([
        {
            "peptide": "ELITE_LOW_RNA",
            "allele": "HLA-A*02:01",
            "score": 0.995,
            "percentile_rank": 0.02,
            "translated_flux": 5.0,
        },
        {
            "peptide": "MEDIOCRE_HIGH_RNA",
            "allele": "HLA-A*02:01",
            "score": 0.65,
            "percentile_rank": 1.2,
            "translated_flux": 500.0,
        },
        {
            "peptide": "ELITE_HLA_C",
            "allele": "HLA-C*07:02",
            "score": 0.995,
            "percentile_rank": 0.02,
            "translated_flux": 5.0,
        },
        {
            "peptide": "UNEXPRESSED",
            "allele": "HLA-A*02:01",
            "score": 0.995,
            "percentile_rank": 0.02,
            "translated_flux": 0.0,
        },
    ])

    # Naive sigmoid product wrongly ranks MEDIOCRE_HIGH_RNA above ELITE_LOW_RNA
    naive = evaluate_scores(df, Presentation["mhcflurry"].score * (1.0 + Column("translated_flux")).log2())
    naive_by_pep = dict(zip(df["peptide"], naive))
    assert naive_by_pep["MEDIOCRE_HIGH_RNA"] > naive_by_pep["ELITE_LOW_RNA"]

    # Uncompressed odds × log2(1 + flux) × locus_weight gets the biology right
    odds_expr = odds_flux_expression()
    odds_scores = evaluate_scores(df, odds_expr)
    odds_by_pep = dict(zip(df["peptide"], odds_scores))
    assert odds_by_pep["ELITE_LOW_RNA"] > odds_by_pep["MEDIOCRE_HIGH_RNA"]
    assert odds_by_pep["ELITE_LOW_RNA"] > odds_by_pep["ELITE_HLA_C"]
    assert odds_by_pep["ELITE_HLA_C"] == pytest.approx(DEFAULT_HLA_C_WEIGHT * odds_by_pep["ELITE_LOW_RNA"])
    assert odds_by_pep["UNEXPRESSED"] == pytest.approx(0.0)
    assert all(v >= 0.0 for v in odds_by_pep.values())

    # Inverse-rank × log2(1 + flux) × locus_weight agrees
    inv_expr = inverse_rank_flux_expression(presentation_method="mhcflurry")
    inv_scores = evaluate_scores(df, inv_expr)
    inv_by_pep = dict(zip(df["peptide"], inv_scores))
    assert inv_by_pep["ELITE_LOW_RNA"] > inv_by_pep["MEDIOCRE_HIGH_RNA"]
    assert inv_by_pep["ELITE_HLA_C"] == pytest.approx(DEFAULT_HLA_C_WEIGHT * inv_by_pep["ELITE_LOW_RNA"])
    assert inv_by_pep["UNEXPRESSED"] == pytest.approx(0.0)

    # Exact cap behavior at p=1.0 and rank=0.0
    edge_df = _make_presentation_df([
        {"peptide": "SATURATED", "allele": "HLA-A*02:01", "score": 1.0, "percentile_rank": 0.0},
        {"peptide": "NEGNOISE", "allele": "HLA-A*02:01", "score": -1e-9, "percentile_rank": -0.1},
    ])
    edge_odds = evaluate_scores(edge_df, Presentation.score.odds(DEFAULT_ODDS_MAX_PROB))
    edge_inv = evaluate_scores(edge_df, Presentation.rank.inverse_rank(DEFAULT_RANK_EPS))
    assert edge_odds.iloc[0] == pytest.approx(1.0 / (1.0 - DEFAULT_ODDS_MAX_PROB))
    assert edge_odds.iloc[1] == pytest.approx(0.0)
    assert edge_inv.iloc[0] == pytest.approx(1.0 / DEFAULT_RANK_EPS)
    assert edge_inv.iloc[1] == pytest.approx(1.0 / DEFAULT_RANK_EPS)


def test_translated_flux_dsl_modes_and_bare_column_compatibility():
    """Verify precomputed, RNA+TE, DNA-only, custom-alpha, and bare-column semantics."""
    # 1. Precomputed column read verbatim by TranslatedFlux(); bare 'translated_flux' is still Column
    df_pre = _make_presentation_df([
        {
            "peptide": "P1",
            "allele": "HLA-A*02:01",
            "score": 0.9,
            "percentile_rank": 0.2,
            "coding_tx_tpm_sum": 20.0,
            "translation_efficiency": 0.0,
            "translated_flux": 42.5,  # true per-transcript sum != 20 * 2^0
        },
        {
            "peptide": "P2",
            "allele": "HLA-A*02:01",
            "score": 0.9,
            "percentile_rank": 0.2,
            "coding_tx_tpm_sum": 10.0,
            "translation_efficiency": float("nan"),  # canine unannotated 5' UTR
            "translated_flux": 10.0,
        },
    ])
    df_pre.attrs["topiary_translated_flux_alpha"] = 1.0

    assert isinstance(parse("translated_flux"), Column)
    assert isinstance(parse("translation_efficiency"), Column)
    assert isinstance(parse("translated_flux()"), TranslatedFlux)
    assert isinstance(parse("translation_efficiency()"), TranslationEfficiency)
    assert isinstance(parse("locus_weight()"), LocusWeight)
    assert isinstance(parse("presentation.score.odds(0.9999)"), OddsExpr)
    assert isinstance(parse("presentation.rank.inverse_rank(0.01)"), InverseRankExpr)

    # Precomputed alpha matches -> returns exact 42.5 (not recomputed 20.0)
    s_default = evaluate_scores(df_pre, TranslatedFlux())
    s_same_alpha = evaluate_scores(df_pre, TranslatedFlux(alpha=1.0))
    assert s_default.iloc[0] == pytest.approx(42.5)
    assert s_same_alpha.iloc[0] == pytest.approx(42.5)

    # Explicit different alpha recomputes from coding_tx_tpm_sum + TE, treating NaN TE neutrally
    s_half = evaluate_scores(df_pre, TranslatedFlux(alpha=0.5))
    assert s_half.iloc[0] == pytest.approx(20.0)
    assert s_half.iloc[1] == pytest.approx(10.0)

    # neutral_missing_te=False propagates NaN for P2
    s_strict = evaluate_scores(df_pre, TranslatedFlux(alpha=0.5, neutral_missing_te=False))
    assert s_strict.iloc[0] == pytest.approx(20.0)
    assert math.isnan(s_strict.iloc[1])

    # Precomputed-only frame refuses silent rescaling when explicit alpha mismatches
    df_pre_only = df_pre.drop(columns=["coding_tx_tpm_sum", "translation_efficiency"])
    with pytest.raises(ValueError, match="cannot be rescaled"):
        evaluate_scores(df_pre_only, TranslatedFlux(alpha=0.5))

    # 2. DNA-only frame (all-NaN coding_tx_tpm_sum) skips empty RNA column and uses 2^(alpha*TE)
    df_dna = _make_presentation_df([
        {
            "peptide": "P1",
            "allele": "HLA-A*02:01",
            "score": 0.9,
            "percentile_rank": 0.2,
            "coding_tx_tpm_sum": float("nan"),
            "translation_efficiency": 2.0,
        },
        {
            "peptide": "P2",
            "allele": "HLA-A*02:01",
            "score": 0.9,
            "percentile_rank": 0.2,
            "coding_tx_tpm_sum": float("nan"),
            "translation_efficiency": float("nan"),
        },
    ])
    dna_flux = evaluate_scores(df_dna, TranslatedFlux(alpha=0.5))
    assert dna_flux.iloc[0] == pytest.approx(2.0)
    assert math.isnan(dna_flux.iloc[1])

    # 3. dna_only=True strictly ignores RNA columns even when present, and tolerates absent TE column
    df_both = _make_presentation_df([
        {
            "peptide": "P1",
            "allele": "HLA-A*02:01",
            "score": 0.9,
            "percentile_rank": 0.2,
            "coding_tx_tpm_sum": 1000.0,
            "translation_efficiency": 1.0,
        },
        {
            "peptide": "P2",
            "allele": "HLA-A*02:01",
            "score": 0.9,
            "percentile_rank": 0.2,
            "coding_tx_tpm_sum": 1.0,
            "translation_efficiency": float("nan"),
        },
    ])
    dna_expr = odds_flux_expression(dna_only=True, alpha=1.0)
    dna_scores = evaluate_scores(df_both, dna_expr)
    # P1 has TE=1.0 (2x) vs P2 has NaN TE (neutral 1x), ignoring 1000 vs 1 TPM
    assert dna_scores.iloc[0] == pytest.approx(2.0 * dna_scores.iloc[1])

    # Absent TE column: bare translation_efficiency() fails loudly, while dna_only fills 0.0 -> 1.0x
    df_no_te = df_both.drop(columns=["translation_efficiency"])
    with pytest.raises(ValueError, match="Translation efficiency column"):
        evaluate_scores(df_no_te, TranslationEfficiency())
    no_te_scores = evaluate_scores(df_no_te, dna_expr)
    assert no_te_scores.iloc[0] == pytest.approx(no_te_scores.iloc[1])

    # abundance + dna_only=True rejected loudly
    with pytest.raises(ValueError, match="dna_only=True"):
        odds_flux_expression(dna_only=True, abundance="coding_tx_tpm_sum")
    with pytest.raises(ValueError, match="dna_only=True"):
        inverse_rank_flux_expression(dna_only=True, abundance="coding_tx_tpm_sum")


def test_load_orfdata_translation_efficiency_unimplemented_and_adapter(monkeypatch):
    """Raises helpful NotImplementedError today; normalizes columns and release when available."""
    import orfdata

    if getattr(orfdata, "load_translation_efficiency", None) is None:
        with pytest.raises(NotImplementedError, match="openvax/orfdata#282"):
            load_orfdata_translation_efficiency("human")

    calls = []

    def fake_loader(*, species, ensembl_release=None, cell_type=None):
        calls.append((species, ensembl_release, cell_type))
        tbl = pd.DataFrame([
            {"ensembl_transcript_id": "ENST00000370274.4", "mean_predicted_te": 1.25},
            {"ensembl_transcript_id": "ENST00000370275.3", "mean_predicted_te": float("nan")},
        ])
        tbl.attrs["ensembl_release"] = 115
        return tbl

    monkeypatch.setattr(orfdata, "load_translation_efficiency", fake_loader, raising=False)
    loaded = load_orfdata_translation_efficiency("Homo sapiens", ensembl_release=115)
    assert calls == [("homo_sapiens", 115, None)]
    assert list(loaded["transcript_id"]) == ["ENST00000370274", "ENST00000370275"]
    assert loaded.loc[0, "translation_efficiency"] == pytest.approx(1.25)
    assert math.isnan(loaded.loc[1, "translation_efficiency"])

    with pytest.raises(ValueError, match="does not match requested release"):
        load_orfdata_translation_efficiency("human", ensembl_release=93)


def test_translation_dsl_validation_errors():
    with pytest.raises(ValueError, match="max_prob"):
        OddsExpr(Column("x"), max_prob=1.0)
    with pytest.raises(ValueError, match="max_prob"):
        OddsExpr(Column("x"), max_prob=0.0)
    with pytest.raises(ValueError, match="eps"):
        InverseRankExpr(Column("x"), eps=0.0)
    with pytest.raises(ValueError, match="non-negative"):
        LocusWeight(c_weight=-0.1)
    with pytest.raises(ValueError, match="non-negative"):
        parse("locus_weight(-0.1)")
    with pytest.raises(ValueError, match="alpha"):
        TranslatedFlux(alpha=float("nan"))
    with pytest.raises(ValueError, match="column"):
        TranslationEfficiency("")
    # Ensure SelectionPolicy compiles cleanly with both new expression builders
    policy = SelectionPolicy(
        name="odds-flux-v1",
        score_by=repr(odds_flux_expression()),
    )
    assert policy.sha256 == SelectionPolicy.from_dict(policy.to_dict()).sha256
    # Verify EvalContext evaluates directly
    df = _make_presentation_df([
        {"peptide": "SIINFEKL", "allele": "HLA-A*02:01", "score": 0.9, "percentile_rank": 0.2, "translated_flux": 10.0},
    ])
    ev = evaluate_selection_policy(TopiaryResult(df), policy)
    assert ev.selected.iloc[0]["score"] == pytest.approx(
        odds_flux_expression().eval(EvalContext(df)).iloc[0]
    )
    assert DEFAULT_TE_ALPHA == 1.0
    assert SimpleNamespace(ok=True).ok
