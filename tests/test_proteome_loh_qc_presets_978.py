"""Tests for functional MHC LOH audit, tryptic carryover QC, allele exclusions/weights, and v2 presets (#978)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pytest

import topiary
from topiary.cli.proteome import main as proteome_cli_main
from topiary.proteome import (
    RANKING_PRESETS,
    AlleleDepletionRecord,
    TrypticQcSummary,
    allele_locus,
    audit_allele_depletion,
    audit_tryptic_contamination,
    mask_loh_alleles,
    materialize_sample_table,
    normalize_excluded_alleles,
    parse_allele_weights,
    plan_proteome_run,
    predict_proteome,
)
from topiary.proteome.archive import write_parquet_atomic
from topiary.proteome.pipeline import _evaluate_archive_rankings
from topiary.ranking import evaluate_scores, parse


def test_allele_locus_and_parsers_use_mhcgnomes_across_species():
    assert allele_locus("HLA-A*02:01") == "HLA-A"
    assert allele_locus("B*08:01") == "HLA-B"
    assert allele_locus("HLA-C*07:06") == "HLA-C"
    assert allele_locus("H2-Kb") == "H2-K"
    assert allele_locus("DLA-88*508:01") == "DLA-88"
    assert allele_locus("HLA-DQA1*01:01/DQB1*06:02") == "HLA-DQA1/DQB1"
    assert allele_locus("") == ""

    assert normalize_excluded_alleles("B0801, HLA-C*07:06, HLA-B*08:01") == (
        "HLA-B*08:01",
        "HLA-C*07:06",
    )
    assert normalize_excluded_alleles(["H2-Kb", "H-2-Kb"]) == ("H2-K*b",)

    weights = parse_allele_weights("B*08:01=0.0, HLA-C*07:06=0.25")
    assert weights == {"HLA-B*08:01": 0.0, "HLA-C*07:06": 0.25}
    assert parse_allele_weights(["A*02:01=1.5"]) == {"HLA-A*02:01": 1.5}
    assert parse_allele_weights({"C*07:06": 0.4}) == {"HLA-C*07:06": 0.4}

    with pytest.raises(ValueError, match="ALLELE=WEIGHT"):
        parse_allele_weights("HLA-A*02:01")
    with pytest.raises(ValueError, match="finite number >= 0"):
        parse_allele_weights({"HLA-A*02:01": -0.1})
    with pytest.raises(ValueError, match="finite number >= 0"):
        parse_allele_weights({"HLA-A*02:01": float("nan")})
    with pytest.raises(ValueError, match="bool"):
        parse_allele_weights({"HLA-A*02:01": True})

    # Verify top-level lazy exports
    assert topiary.audit_allele_depletion is audit_allele_depletion
    assert topiary.audit_tryptic_contamination is audit_tryptic_contamination
    assert topiary.mask_loh_alleles is mask_loh_alleles
    assert topiary.parse_allele_weights is parse_allele_weights


def _build_loh_benchmark_frame(*, b08_active: bool = False) -> pd.DataFrame:
    """Synthetic 6-allele proteome frame modeling COLO829 LOH vs HCC1395 active B*08:01."""
    rows: list[dict[str, Any]] = []
    # (allele, n_sb, n_hits_sb, p2, p9)
    allele_specs = [
        ("HLA-A*01:01", 100, 18, "T", "Y"),
        ("HLA-A*02:01", 100, 20, "L", "V"),
        ("HLA-B*40:02", 100, 22, "E", "L"),
        ("HLA-B*08:01", 100, 16 if b08_active else 1, "L", "L"),
        ("HLA-C*03:04", 100, 13, "A", "L"),
        ("HLA-C*07:06", 100, 11 if b08_active else 1, "R", "L"),
    ]
    idx = 0
    for allele, n_sb, n_hits, p2, p9 in allele_specs:
        for i in range(n_sb):
            idx += 1
            c5 = chr(65 + (i % 20))
            c6 = chr(65 + ((i // 20) % 20))
            c7 = chr(65 + ((idx // 100) % 20))
            rows.append({
                "peptide": f"A{p2}DE{c5}{c6}{c7}K{p9}",
                "netmhcpan_best_allele": allele,
                "netmhcpan_el_pr": 0.05,
                "peptide_tpm": 25.0,
                "is_cta": 0,
                "is_ms_hit": 1 if i < n_hits else 0,
            })
    # Add low-TPM strong binders (must be excluded by min_tpm=10) and CTA rows (excluded by is_cta==0)
    rows.append({
        "peptide": "ATDEFGHKY",
        "netmhcpan_best_allele": "HLA-B*08:01",
        "netmhcpan_el_pr": 0.02,
        "peptide_tpm": 1.0,
        "is_cta": 0,
        "is_ms_hit": 1,
    })
    rows.append({
        "peptide": "ALDEFGHKL",
        "netmhcpan_best_allele": "HLA-B*08:01",
        "netmhcpan_el_pr": 0.02,
        "peptide_tpm": 50.0,
        "is_cta": 1,
        "is_ms_hit": 1,
    })
    return pd.DataFrame(rows)


def test_audit_allele_depletion_flags_loh_and_handles_active_and_nonhuman():
    # COLO829-like LOH: B*08:01 (1% vs 22% best A/B & 0.045x sister B*40:02) and
    # C*07:06 (1% vs 22% best A/B & 0.077x sister C*03:04) are flagged.
    loh_df = _build_loh_benchmark_frame(b08_active=False)
    records = audit_allele_depletion(loh_df)
    by_allele = {r.allele: r for r in records}
    assert isinstance(by_allele["HLA-B*08:01"], AlleleDepletionRecord)
    assert by_allele["HLA-B*08:01"].flagged_loh is True
    assert by_allele["HLA-C*07:06"].flagged_loh is True
    assert by_allele["HLA-A*01:01"].flagged_loh is False
    assert by_allele["HLA-A*02:01"].flagged_loh is False
    assert by_allele["HLA-B*40:02"].flagged_loh is False
    assert by_allele["HLA-C*03:04"].flagged_loh is False
    assert by_allele["HLA-A*02:01"].locus == "HLA-A"
    assert "L:100%" in by_allele["HLA-A*02:01"].motif_p2
    assert "V:100%" in by_allele["HLA-A*02:01"].motif_p9
    # Low-TPM & CTA rows were excluded from strong-binder counts
    assert by_allele["HLA-B*08:01"].n_strong_binders == 100
    assert by_allele["HLA-B*08:01"].n_strong_binder_hits == 1

    # HCC1395-like active B*08:01 & C*07:06: zero alleles flagged
    active_df = _build_loh_benchmark_frame(b08_active=True)
    active_records = audit_allele_depletion(active_df)
    assert [r.allele for r in active_records if r.flagged_loh] == []

    # Non-human species (mouse H2-K/D) via mhcgnomes (no HLA-A/B locus present)
    mouse_rows = []
    for i in range(50):
        mouse_rows.append({
            "peptide": f"SIINF{chr(65 + (i % 20))}KL{chr(65 + ((i // 20) % 20))}",
            "allele": "H2-Kb",
            "mhcflurry_pres_pr": 0.05,
            "peptide_tpm": 20.0,
            "hitlist_ms_observed": i < 12,
        })
        mouse_rows.append({
            "peptide": f"ASNEN{chr(65 + (i % 20))}TM{chr(65 + ((i // 20) % 20))}",
            "allele": "H2-Db",
            "mhcflurry_pres_pr": 0.05,
            "peptide_tpm": 20.0,
            "hitlist_ms_observed": i < 10,
        })
    mouse_recs = {r.allele: r for r in audit_allele_depletion(pd.DataFrame(mouse_rows))}
    assert mouse_recs["H2-K*b"].locus == "H2-K"
    assert mouse_recs["H2-D*b"].locus == "H2-D"
    assert not any(r.flagged_loh for r in mouse_recs.values())


def test_audit_allele_depletion_collapses_long_materialized_tables():
    # In a long (peptide, allele) table, every peptide appears once per allele.
    # Each peptide must be credited ONLY to its minimum-rank allele so an LOH allele
    # is not falsely credited with hits bound by an active allele.
    long_rows = []
    for i in range(50):
        pep_a = f"AL{chr(65 + (i % 20))}{chr(65 + (i // 20))}FGHKV"
        hit_a = i < 15
        long_rows.append({
            "peptide": pep_a, "allele": "HLA-A*02:01", "mhcflurry_pres_pr": 0.04,
            "peptide_tpm": 30.0, "hitlist_ms_observed": hit_a,
        })
        long_rows.append({
            "peptide": pep_a, "allele": "HLA-B*08:01", "mhcflurry_pres_pr": 4.0,
            "peptide_tpm": 30.0, "hitlist_ms_observed": hit_a,
        })
        pep_b = f"EL{chr(65 + (i % 20))}{chr(65 + (i // 20))}FGHKL"
        long_rows.append({
            "peptide": pep_b, "allele": "HLA-B*40:02", "mhcflurry_pres_pr": 0.04,
            "peptide_tpm": 30.0, "hitlist_ms_observed": i < 12,
        })
        long_rows.append({
            "peptide": pep_b, "allele": "HLA-B*08:01", "mhcflurry_pres_pr": 4.0,
            "peptide_tpm": 30.0, "hitlist_ms_observed": i < 12,
        })
        pep_lost = f"FL{chr(65 + (i % 20))}{chr(65 + (i // 20))}FGHKL"
        long_rows.append({
            "peptide": pep_lost, "allele": "HLA-B*08:01", "mhcflurry_pres_pr": 0.05,
            "peptide_tpm": 30.0, "hitlist_ms_observed": False,
        })
        long_rows.append({
            "peptide": pep_lost, "allele": "HLA-A*02:01", "mhcflurry_pres_pr": 5.0,
            "peptide_tpm": 30.0, "hitlist_ms_observed": False,
        })
    recs = {r.allele: r for r in audit_allele_depletion(pd.DataFrame(long_rows))}
    assert recs["HLA-B*08:01"].flagged_loh is True
    assert recs["HLA-B*08:01"].total_hits == 0
    assert recs["HLA-A*02:01"].total_hits == 15
    assert recs["HLA-B*40:02"].total_hits == 12


def test_audit_tryptic_contamination_flags_carryover_and_passes_clean_runs():
    # Contaminated run: 20% non-binders (>5% rank), 75% full-tryptic (Prev K/R & C-term K/R)
    rows = []
    for i in range(80):
        rows.append({
            "peptide": f"ALDE{chr(65 + (i % 20))}{chr(65 + ((i // 20) % 20))}GHV",
            "n_flank": "AAAAAG",
            "netmhcpan_el_pr": 0.3,
            "primary_gene_symbol": "ACTB",
            "is_ms_hit": 1,
        })
    for i in range(15):
        rows.append({
            "peptide": f"VLDESGH{chr(65 + (i % 15))}K",
            "n_flank": "AAAAAR",
            "netmhcpan_el_pr": 18.0,
            "primary_gene_symbol": "APOB" if i < 10 else "C3",
            "is_ms_hit": 1,
        })
    for i in range(5):
        rows.append({
            "peptide": f"QLDESGH{chr(65 + i)}A",
            "n_flank": "AAAAAG",
            "netmhcpan_el_pr": 12.0,
            "primary_gene_symbol": "ALB",
            "is_ms_hit": 1,
        })
    qc = audit_tryptic_contamination(pd.DataFrame(rows))
    assert isinstance(qc, TrypticQcSummary)
    assert qc.total_hits == 100
    assert qc.n_nonbinders == 20
    assert qc.nonbinder_pct == 20.0
    assert qc.full_tryptic_pct == 75.0
    assert qc.flagged_tryptic_carryover is True
    assert qc.top_nonbinder_genes["APOB"] == 10
    assert qc.top_nonbinder_genes["C3"] == 5

    # Without flanks: uses C-term K/R >= 50% rule
    no_flank_qc = audit_tryptic_contamination(pd.DataFrame(rows).drop(columns=["n_flank"]))
    assert no_flank_qc.c_term_kr_pct == 75.0
    assert no_flank_qc.flagged_tryptic_carryover is True

    # Clean immunopeptidomics dataset (< 5% non-binders)
    clean_df = pd.DataFrame(rows[:82])
    clean_qc = audit_tryptic_contamination(clean_df)
    assert clean_qc.nonbinder_pct < 5.0
    assert clean_qc.flagged_tryptic_carryover is False


def test_mask_loh_alleles_preserves_denominator_on_wide_and_long_tables():
    # Wide table where netmhcpan_best_allele is shared across EL and BA columns
    wide = pd.DataFrame([
        {
            "peptide": "SIINFEKLA",
            "netmhcpan_best_allele": "B0801",
            "netmhcpan_el_pr": 0.05,
            "netmhcpan_el": 0.95,
            "netmhcpan_ba_pr": 0.08,
            "netmhcpan_ba": 12.0,
        },
        {
            "peptide": "YLQPRTFLL",
            "netmhcpan_best_allele": "HLA-A*02:01",
            "netmhcpan_el_pr": 0.03,
            "netmhcpan_el": 0.98,
            "netmhcpan_ba_pr": 0.04,
            "netmhcpan_ba": 8.0,
        },
    ])
    masked_wide = mask_loh_alleles(wide, ["HLA-B*08:01"])
    assert len(masked_wide) == 2  # full denominator preserved
    assert masked_wide.loc[0, "netmhcpan_el_pr"] == 100.0
    assert masked_wide.loc[0, "netmhcpan_el"] == 0.0
    # Shared allele column must still mask BA columns before being cleared!
    assert masked_wide.loc[0, "netmhcpan_ba_pr"] == 100.0
    assert masked_wide.loc[0, "netmhcpan_ba"] == 50000.0
    assert masked_wide.loc[0, "netmhcpan_best_allele"] == ""
    assert masked_wide.loc[1, "netmhcpan_el_pr"] == 0.03
    assert masked_wide.loc[1, "netmhcpan_best_allele"] == "HLA-A*02:01"

    # Long (peptide, allele) table
    long_df = pd.DataFrame([
        {"peptide": "SIINFEKLA", "allele": "HLA-B*08:01", "mhcflurry_pres_pr": 0.1, "mhcflurry_pres": 0.9, "mhcflurry_ba": 20.0},
        {"peptide": "SIINFEKLA", "allele": "HLA-A*02:01", "mhcflurry_pres_pr": 0.4, "mhcflurry_pres": 0.7, "mhcflurry_ba": 120.0},
    ])
    masked_long = mask_loh_alleles(long_df, ["B*08:01"])
    assert len(masked_long) == 2
    assert masked_long.loc[0, "mhcflurry_pres_pr"] == 100.0
    assert masked_long.loc[0, "mhcflurry_pres"] == 0.0
    assert masked_long.loc[0, "mhcflurry_ba"] == 50000.0
    assert masked_long.loc[0, "allele_weight"] == 0.0
    assert masked_long.loc[1, "mhcflurry_pres_pr"] == 0.4
    assert masked_long.loc[1, "allele_weight"] == 1.0


def test_all_v2_ranking_presets_parse_and_evaluate_cleanly(tmp_path):
    expected_presets = {
        "open-source-default",
        "open-source-3model",
        "explicit-cysteine-rescue",
        "three-model-equal",
        "pan-mammalian",
        "mhcflurry-synthesis",
    }
    assert expected_presets.issubset(set(RANKING_PRESETS))
    # NetMHCstabpan must remain excluded from every ranking preset
    for name, expr in RANKING_PRESETS.items():
        assert "stab" not in expr.lower(), f"{name} unexpectedly references stability predictor"
        assert parse(expr) is not None

    # Build a synthetic multi-predictor v2 archive to drive _evaluate_archive_rankings end to end
    contexts = pd.DataFrame([
        {
            "context_id": 0,
            "peptide": "SIINFEKLA",
            "n_flank": "AAAAAAAA",
            "c_flank": "BBBBBBBB",
            "peptide_length": 9,
            "peptide_tpm": 15.0,
            "relative_protein_synthesis_rate": 15.0,
        },
        {
            "context_id": 1,
            "peptide": "SIINCEKLA",
            "n_flank": "AAAAAAAA",
            "c_flank": "BBBBBBBB",
            "peptide_length": 9,
            "peptide_tpm": 15.0,
            "relative_protein_synthesis_rate": 15.0,
        },
    ])
    write_parquet_atomic(contexts, tmp_path / "contexts.parquet")
    write_parquet_atomic(
        pd.DataFrame([
            {"peptide": "SIINFEKLA", "n_flank": "AAAAAAAA", "c_flank": "BBBBBBBB", "pepsickle_human_nterm_cterm": 0.8},
            {"peptide": "SIINCEKLA", "n_flank": "AAAAAAAA", "c_flank": "BBBBBBBB", "pepsickle_human_nterm_cterm": 0.6},
        ]),
        tmp_path / "processing" / "pepsickle.parquet",
    )

    for allele, safe, c_mult in (("HLA-A*02:01", "HLA-A_02_01", 1.0), ("HLA-C*07:01", "HLA-C_07_01", 1.0)):
        write_parquet_atomic(
            pd.DataFrame([
                {"peptide": "SIINFEKLA", "n_flank": "AAAAAAAA", "c_flank": "BBBBBBBB", "allele": allele, "mhcflurry_pres": 0.9, "mhcflurry_pres_pr": 0.2, "mhcflurry_ba": 20.0, "mhcflurry_ba_pr": 0.2},
                {"peptide": "SIINCEKLA", "n_flank": "AAAAAAAA", "c_flank": "BBBBBBBB", "allele": allele, "mhcflurry_pres": 0.2, "mhcflurry_pres_pr": 2.0, "mhcflurry_ba": 400.0, "mhcflurry_ba_pr": 2.0},
            ]),
            tmp_path / "pmhc" / "mhcflurry" / f"{safe}.parquet",
        )
        write_parquet_atomic(
            pd.DataFrame([
                {"peptide": "SIINFEKLA", "allele": allele, "mhcprime_score": 0.85, "mhcprime_pr": 0.3},
                {"peptide": "SIINCEKLA", "allele": allele, "mhcprime_score": 0.25, "mhcprime_pr": 2.5},
            ]),
            tmp_path / "pmhc" / "mhcprime" / f"{safe}.parquet",
        )
        write_parquet_atomic(
            pd.DataFrame([
                {"peptide": "SIINFEKLA", "allele": allele, "bigmhc_el": 0.8, "bigmhc_el_pr": 0.4},
                {"peptide": "SIINCEKLA", "allele": allele, "bigmhc_el": 0.2, "bigmhc_el_pr": 3.0},
            ]),
            tmp_path / "pmhc" / "bigmhc-el" / f"{safe}.parquet",
        )
        write_parquet_atomic(
            pd.DataFrame([
                {"peptide": "SIINFEKLA", "n_flank": "AAAAAAAA", "c_flank": "BBBBBBBB", "allele": allele, "hlapollo_logit": 2.0, "hlapollo_per_allele_pr": 0.25},
                {"peptide": "SIINCEKLA", "n_flank": "AAAAAAAA", "c_flank": "BBBBBBBB", "allele": allele, "hlapollo_logit": -0.5, "hlapollo_per_allele_pr": 2.2},
            ]),
            tmp_path / "pmhc" / "hlapollo" / f"{safe}.parquet",
        )
        write_parquet_atomic(
            pd.DataFrame([
                {"peptide": "SIINFEKLA", "allele": allele, "netmhcpan_el": 0.9, "netmhcpan_el_pr": 0.35, "netmhcpan_ba": 40.0, "netmhcpan_ba_pr": 0.15},
                {"peptide": "SIINCEKLA", "allele": allele, "netmhcpan_el": 0.2, "netmhcpan_el_pr": 2.4, "netmhcpan_ba": 18.0, "netmhcpan_ba_pr": 0.08},
            ]),
            tmp_path / "pmhc" / "netmhcpan" / f"{safe}.parquet",
        )

    alleles = ["HLA-A*02:01", "HLA-C*07:01"]
    results = {}
    for preset_name in expected_presets:
        ranked = _evaluate_archive_rankings(tmp_path, alleles=alleles, rank_expr=preset_name)
        assert len(ranked) == 4
        assert ranked["rank_score"].notna().all()
        assert (ranked["allele"] != "").all()
        results[preset_name] = ranked.set_index(["peptide", "allele"])["rank_score"]

    # HLA-C weight is 0.50x HLA-A for identical ranks
    os_scores = results["open-source-default"]
    assert np.isclose(
        os_scores[("SIINFEKLA", "HLA-C*07:01")],
        0.5 * os_scores[("SIINFEKLA", "HLA-A*02:01")],
    )
    # Explicit Cysteine Rescue leaves non-Cys peptides identical to open-source-default
    # while strongly rescuing Cys-containing strong NetMHCpan BA binders
    cys_scores = results["explicit-cysteine-rescue"]
    assert np.isclose(
        cys_scores[("SIINFEKLA", "HLA-A*02:01")],
        os_scores[("SIINFEKLA", "HLA-A*02:01")],
    )
    assert cys_scores[("SIINCEKLA", "HLA-A*02:01")] > 5.0 * os_scores[("SIINCEKLA", "HLA-A*02:01")]

    # Allele exclusion & allele_weights propagate into rankings and materialize_sample_table
    weighted = _evaluate_archive_rankings(
        tmp_path,
        alleles=alleles,
        rank_expr="open-source-default",
        allele_weights={"HLA-C*07:01": 0.25},
    ).set_index(["peptide", "allele"])["rank_score"]
    assert np.isclose(
        weighted[("SIINFEKLA", "HLA-C*07:01")],
        0.25 * os_scores[("SIINFEKLA", "HLA-C*07:01")],
    )
    assert np.isclose(
        weighted[("SIINFEKLA", "HLA-A*02:01")],
        os_scores[("SIINFEKLA", "HLA-A*02:01")],
    )

    excl_mat = materialize_sample_table(
        tmp_path,
        alleles=alleles,
        exclude_alleles=["C*07:01"],
        allele_weights={"HLA-A*02:01": 0.8},
    )
    assert set(excl_mat["allele"]) == {"HLA-A*02:01"}
    assert np.allclose(excl_mat["allele_weight"], 0.8)

    # Contradictory exclude_alleles + positive allele_weights raises early
    with pytest.raises(ValueError, match="Contradictory exclude_alleles and allele_weights"):
        materialize_sample_table(
            tmp_path,
            alleles=alleles,
            exclude_alleles=["HLA-C*07:01"],
            allele_weights={"HLA-C*07:01": 0.5},
        )


@dataclass
class _StubPresentationPredictor:
    name: str = "mhcflurry"
    flank_radius_n: int = 0
    flank_radius_c: int = 0
    min_peptide_length: int = 8
    max_peptide_length: int = 12
    is_allele_dependent: bool = True
    mhc_class: str = "I"
    license_tier: str = "open"
    alleles: tuple[str, ...] = ("HLA-A*02:01",)

    def for_genotype(self, alleles):
        return _StubPresentationPredictor(alleles=tuple(alleles))

    def predict(self, peptides, **_kwargs):
        from mhctools import Kind, Prediction

        out = []
        for al in self.alleles:
            for p in peptides:
                pr = 0.2 if "SIIN" in p else 5.0
                out.append(
                    Prediction(
                        peptide=p,
                        allele=al,
                        kind=Kind.pMHC_presentation,
                        score=1.0 / (pr + 0.1),
                        percentile_rank=pr,
                        predictor_name="mhcflurry",
                        predictor_version="test",
                    )
                )
        return out


def test_predict_proteome_and_cli_exclude_alleles_and_weights(tmp_path):
    fasta = tmp_path / "tiny.fasta"
    fasta.write_text(">P1\nAAAASIINFEKLAAA\n", encoding="utf-8")
    out_dir = tmp_path / "archive"
    flat_out = tmp_path / "flat.parquet"

    plan = plan_proteome_run(
        proteome_fasta=fasta,
        alleles=["HLA-A*02:01", "HLA-B*08:01", "HLA-C*07:06"],
        exclude_alleles=["B0801"],
        allele_weights={"HLA-C*07:06": 0.25},
        predictors=[_StubPresentationPredictor()],
        lengths=[9],
        flank_length=0,
        translation_model="none",
        backend="local",
        output_dir=out_dir,
    )
    assert plan.alleles == ("HLA-A*02:01", "HLA-C*07:06")
    assert plan.excluded_alleles == ("HLA-B*08:01",)
    assert plan.allele_weights == {"HLA-C*07:06": 0.25}
    summary = plan.format_summary()
    assert "Excluded alleles" in summary
    assert "HLA-B*08:01" in summary
    assert "Allele weights" in summary

    archive = predict_proteome(
        output_dir=out_dir,
        proteome_fasta=fasta,
        alleles=["HLA-A*02:01", "HLA-B*08:01", "HLA-C*07:06"],
        exclude_alleles=["HLA-B*08:01"],
        allele_weights={"HLA-C*07:06": 0.25},
        predictors=[_StubPresentationPredictor()],
        lengths=[9],
        flank_length=0,
        translation_model="none",
        transcript_tpm={"P1": 10.0},
        rank_expr="where(mhc_gene == 'C', 0.50, 1.0) * presentation['mhcflurry'].rank.inv_rank(0.01)",
        backend="local",
        materialize_output=flat_out,
    )
    assert archive.manifest["excluded_alleles"] == ["HLA-B*08:01"]
    assert archive.manifest["allele_weights"] == {"HLA-C*07:06": 0.25}
    assert set(archive.pmhc_alleles("mhcflurry")) == {"HLA-A*02:01", "HLA-C*07:06"}

    mat = pd.read_parquet(flat_out)
    assert set(mat["allele"]) == {"HLA-A*02:01", "HLA-C*07:06"}
    assert set(mat.loc[mat["allele"] == "HLA-C*07:06", "allele_weight"]) == {0.25}
    assert set(mat.loc[mat["allele"] == "HLA-A*02:01", "allele_weight"]) == {1.0}

    # CLI --dry-run-json supports --exclude-alleles and --allele-weights
    rc = proteome_cli_main([
        "--proteome-fasta", str(fasta),
        "--alleles", "HLA-A*02:01", "HLA-B*08:01", "HLA-C*07:06",
        "--exclude-alleles", "HLA-B*08:01",
        "--allele-weights", "HLA-C*07:06=0.25",
        "--predictors", "mhcflurry",
        "--lengths", "9",
        "--flank-length", "0",
        "--translation-model", "none",
        "--backend", "local",
        "--dry-run",
        "--output-dir", str(tmp_path / "cli_dry"),
    ])
    assert rc == 0


def test_open_source_default_works_without_pepsickle_rows():
    # Graceful degradation when an archive lacks Pepsickle processing scores
    df = pd.DataFrame([
        {
            "peptide": "SIINFEKLA",
            "allele": "HLA-A*02:01",
            "kind": "pMHC_presentation",
            "prediction_method_name": "mhcflurry",
            "predictor_version": "",
            "score": 0.9,
            "value": float("nan"),
            "percentile_rank": 0.2,
            "relative_protein_synthesis_rate": 15.0,
        },
        {
            "peptide": "SIINFEKLA",
            "allele": "HLA-A*02:01",
            "kind": "pMHC_presentation",
            "prediction_method_name": "mhcprime",
            "predictor_version": "",
            "score": 0.85,
            "value": float("nan"),
            "percentile_rank": 0.3,
            "relative_protein_synthesis_rate": 15.0,
        },
    ])
    scores = evaluate_scores(
        df,
        parse(RANKING_PRESETS["open-source-default"]),
        group_keys=["peptide", "allele"],
    )
    assert np.isfinite(scores.iloc[0])
    assert scores.iloc[0] > 0.0
