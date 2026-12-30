"""Tests for scientific proteome diagnostic reporting (`topiary proteome-report` & `--report`, #979)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

import numpy as np
import pandas as pd
import pytest

import topiary
from topiary.cli.script import main as topiary_cli_main
from topiary.proteome import (
    ChemistryBiasRecord,
    PredictorMetricRecord,
    ProteomeReportResult,
    audit_chemistry_bias,
    build_standard_score_vectors,
    compute_auroc,
    compute_average_precision,
    compute_precision_at_k,
    detect_proteome_columns,
    evaluate_proteome_predictors,
    generate_proteome_report,
    predict_proteome,
    required_proteome_columns,
)
from topiary.proteome.archive import write_parquet_atomic


def test_pure_numpy_metrics_match_exact_definitions_and_ties():
    # Exact step-function AUPRC, AUROC, and P@k with ties
    y = np.array([1, 0, 1, 0, 0, 1, 0, 0], dtype=np.int8)
    s = np.array([0.9, 0.8, 0.8, 0.5, 0.4, 0.3, 0.2, 0.1], dtype=np.float64)

    # Tied block at 0.8 has 1 pos + 1 neg -> cumulative at 0.9: tp=1, tot=1, p=1.0, r=1/3;
    # at 0.8: tp=2, tot=3, p=2/3, r=2/3; at 0.3: tp=3, tot=6, p=3/6, r=1.0
    expected_ap = (1.0 / 3.0) * 1.0 + (1.0 / 3.0) * (2.0 / 3.0) + (1.0 / 3.0) * 0.5
    assert np.isclose(compute_average_precision(y, s), expected_ap)

    # Prevalence-matched at exact empirical prevalence == raw AUPRC
    emp_prev = float(y.mean())
    assert np.isclose(
        compute_average_precision(y, s, target_prevalence=emp_prev),
        expected_ap,
    )
    # Lower target prevalence lowers precision at every threshold
    ap_low_prev = compute_average_precision(y, s, target_prevalence=0.05)
    assert 0.0 < ap_low_prev < expected_ap

    # Tie-aware AUROC: pos scores [0.9, 0.8, 0.3], neg scores [0.8, 0.5, 0.4, 0.2, 0.1]
    # Pairs: 0.9 beats 5 neg; 0.8 beats 4 + ties 1 (4.5); 0.3 beats 2 -> 11.5 / 15
    assert np.isclose(compute_auroc(y, s), 11.5 / 15.0)
    assert compute_auroc([0, 0, 0], [0.1, 0.2, 0.3]) == 0.5
    assert compute_average_precision([0, 0, 0], [0.1, 0.2, 0.3]) == 0.0
    assert compute_average_precision([1, 1], [0.1, 0.2]) == 1.0

    assert np.isclose(compute_precision_at_k(y, s, k=3), 200.0 / 3.0)
    p_low = compute_precision_at_k(y, s, k=3, target_prevalence=0.05)
    assert 0.0 <= p_low <= 100.0

    # Top-level lazy exports
    assert topiary.generate_proteome_report is generate_proteome_report
    assert topiary.compute_average_precision is compute_average_precision
    assert topiary.compute_auroc is compute_auroc
    assert topiary.compute_precision_at_k is compute_precision_at_k


def _build_synthetic_ms_wide_table(*, include_loh: bool = True, include_tryptic: bool = True) -> pd.DataFrame:
    """Create a synthetic wide proteome table with multi-model scores, LOH, Cys bias, and tryptic carryover."""
    rng = np.random.default_rng(17)
    rows: list[dict[str, Any]] = []
    n_peps = 360
    alleles = ["HLA-A*02:01", "HLA-B*40:02", "HLA-B*08:01", "HLA-C*03:04"]
    genes = ["ACTB", "GAPDH", "PRAME", "TP53", "MAGEA4", "RPL10"]

    for i in range(n_peps):
        al = alleles[i % len(alleles)]
        is_cys = (i % 5) == 0
        c3 = "C" if is_cys else chr(65 + (i % 20))
        c4 = chr(65 + ((i // 20) % 20))
        c5 = chr(65 + ((i // 7) % 20))
        p2 = "L" if al == "HLA-A*02:01" else ("E" if al == "HLA-B*40:02" else "A")
        p9 = "V" if al == "HLA-A*02:01" else "L"
        pep = f"A{p2}{c3}{c4}{c5}FGH{p9}"
        gene_idx = i % len(genes)
        is_cta = 1 if (i % 11 == 0) else 0
        gene_name = "PRAME" if is_cta else genes[gene_idx % 4]

        # Assign strong binders & MS detections; silence HLA-B*08:01 when include_loh=True
        is_strong = (i % 3) == 0
        base_rank = 0.05 if is_strong else float(rng.uniform(0.6, 12.0))
        # Simulate EL Cysteine depletion relative to NetMHCpan BA
        el_rank = min(100.0, base_rank * (6.0 if is_cys else 1.0))
        ba_rank = base_rank
        tpm = float(rng.choice([0.05, 0.5, 3.0, 12.0, 40.0, 120.0, 250.0]))
        if is_strong:
            tpm = max(tpm, 25.0)

        ms_hit = 0
        if is_strong and not is_cys and (not include_loh or al != "HLA-B*08:01"):
            ms_hit = 1 if ((i // 12) % 2 == 0) else 0
        elif is_strong and is_cys and (not include_loh or al != "HLA-B*08:01"):
            ms_hit = 1 if ((i // 12) % 4 == 0) else 0

        rows.append({
            "peptide": pep,
            "primary_gene_symbol": gene_name,
            "primary_gene_id": f"ENSG0000{gene_idx:04d}",
            "n_flank": "AAAAAAG",
            "c_flank": "GGGGGGG",
            "peptide_tpm": tpm,
            "ln_translation_efficiency_residual": float(rng.normal(0.0, 0.5)),
            "pepsickle_human_nterm_cterm": float(rng.uniform(0.2, 0.95)),
            "is_cta": is_cta,
            "is_ms_hit": ms_hit,
            "mhcflurry_pres_pr": el_rank,
            "mhcflurry_pres": 1.0 / (el_rank + 0.1),
            "mhcflurry_best_allele": al,
            "mhcflurry_ba_pr": ba_rank * 1.2,
            "mhcflurry_ba": ba_rank * 50.0,
            "mhcflurry_ba_best_allele": al,
            "mhcprime_pr": min(100.0, el_rank * 1.1),
            "mhcprime_score": 1.0 / (el_rank + 0.2),
            "mhcprime_best_allele": al,
            "bigmhc_el_pr": min(100.0, el_rank * 0.95),
            "bigmhc_el": 1.0 / (el_rank + 0.15),
            "bigmhc_el_best_allele": al,
            "hlapollo_per_allele_pr": min(100.0, el_rank * 0.9),
            "hlapollo_logit": 2.0 - 0.3 * el_rank,
            "hlapollo_best_allele": al,
            "netmhcpan_el_pr": el_rank,
            "netmhcpan_el": 1.0 / (el_rank + 0.1),
            "netmhcpan_best_allele": al,
            "netmhcpan_ba_pr": ba_rank,
            "netmhcpan_ba": ba_rank * 40.0,
            "netmhcpan_ba_best_allele": al,
        })

    if include_tryptic:
        # Append 12 full-tryptic non-binder carryover hits (APOB / C3)
        for j in range(12):
            rows.append({
                "peptide": f"VLDE{chr(65 + j)}FGHK",
                "primary_gene_symbol": "APOB" if j < 8 else "C3",
                "primary_gene_id": "ENSG99990001" if j < 8 else "ENSG99990002",
                "n_flank": "AAAAAR",
                "c_flank": "GGGGGG",
                "peptide_tpm": 80.0,
                "ln_translation_efficiency_residual": 0.1,
                "pepsickle_human_nterm_cterm": 0.5,
                "is_cta": 0,
                "is_ms_hit": 1,
                "mhcflurry_pres_pr": 22.0,
                "mhcflurry_pres": 0.01,
                "mhcflurry_best_allele": "HLA-A*02:01",
                "mhcflurry_ba_pr": 25.0,
                "mhcflurry_ba": 8000.0,
                "mhcflurry_ba_best_allele": "HLA-A*02:01",
                "mhcprime_pr": 24.0,
                "mhcprime_score": 0.01,
                "mhcprime_best_allele": "HLA-A*02:01",
                "bigmhc_el_pr": 21.0,
                "bigmhc_el": 0.01,
                "bigmhc_el_best_allele": "HLA-A*02:01",
                "hlapollo_per_allele_pr": 23.0,
                "hlapollo_logit": -3.0,
                "hlapollo_best_allele": "HLA-A*02:01",
                "netmhcpan_el_pr": 20.0,
                "netmhcpan_el": 0.01,
                "netmhcpan_best_allele": "HLA-A*02:01",
                "netmhcpan_ba_pr": 25.0,
                "netmhcpan_ba": 9000.0,
                "netmhcpan_ba_best_allele": "HLA-A*02:01",
            })

    return pd.DataFrame(rows)


def test_schema_detection_column_projection_and_score_vectors():
    df = _build_synthetic_ms_wide_table()
    df["unrelated_giant_blob"] = "X" * 50
    schema = detect_proteome_columns(df.columns)
    assert schema["ms_col"] == "is_ms_hit"
    assert schema["pepsickle_col"] == "pepsickle_human_nterm_cterm"
    assert {"mhcflurry_pres", "mhcprime", "bigmhc_el", "hlapollo", "netmhcpan_el", "netmhcpan_ba"}.issubset(
        set(schema["predictors"])
    )
    needed = required_proteome_columns(schema, available_columns=list(df.columns))
    assert "unrelated_giant_blob" not in needed
    assert "peptide" in needed and "netmhcpan_el_pr" in needed

    vectors = build_standard_score_vectors(df, schema=schema)
    assert "Open-Source Default (MHCflurry x MHCPrime)" in vectors
    assert "Open-Source 3-Model (43/43/14 + BigMHC EL)" in vectors
    assert "Explicit Cysteine Rescue (50/50 NetMHCpan BA)" in vectors
    assert "Three-Model Equal (MHCflurry x MHCPrime x HLApollo)" in vectors

    metrics, _ = evaluate_proteome_predictors(df, schema=schema, ms_col="is_ms_hit", top_k=50)
    assert len(metrics) >= 8
    assert isinstance(metrics[0], PredictorMetricRecord)
    chem = audit_chemistry_bias(
        df,
        peptide_col="peptide",
        ba_rank_col="netmhcpan_ba_pr",
        ms_col="is_ms_hit",
        cta_col="is_cta",
        score_vectors=vectors,
    )
    assert len(chem) >= 5
    assert isinstance(chem[0], ChemistryBiasRecord)


def test_generate_proteome_report_ms_validated_loh_and_tryptic_parquet(tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("reportlab")

    df = _build_synthetic_ms_wide_table(include_loh=True, include_tryptic=True)
    in_pq = tmp_path / "colo_like_full_proteome.parquet"
    df.to_parquet(in_pq, index=False)
    out_dir = tmp_path / "ms_report"

    res = generate_proteome_report(
        in_pq,
        out_dir,
        sample_id="Synthetic-LOH-Line",
        target_prevalence=0.0025,
        top_k=50,
        dpi=120,
    )
    assert isinstance(res, ProteomeReportResult)
    assert res.mode == "ms_validated"
    assert res.pdf_path.is_file() and res.pdf_path.stat().st_size > 2000
    assert res.summary_json_path.is_file()
    assert "HLA-B*08:01" in res.flagged_loh_alleles
    assert res.tryptic_qc is not None and res.tryptic_qc.flagged_tryptic_carryover is True
    assert len(res.germline_predictor_metrics) == len(res.predictor_metrics)
    assert len(res.predictor_metrics) >= 8
    # All 6 independent single-panel figures rendered cleanly
    assert set(res.figure_paths) == {
        "allele_audit",
        "tryptic_qc",
        "predictor_benchmark",
        "predictor_concordance",
        "chemistry_bias",
        "expression_strat",
    }
    for fpath in res.figure_paths.values():
        assert fpath.is_file() and fpath.stat().st_size > 1000

    payload = json.loads(res.summary_json_path.read_text(encoding="utf-8"))
    assert payload["sample_id"] == "Synthetic-LOH-Line"
    assert payload["mode"] == "ms_validated"
    assert "HLA-B*08:01" in payload["flagged_loh_alleles"]


def test_generate_proteome_report_prediction_only_and_long_tsv(tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("reportlab")

    # Long (peptide, allele) TSV without MS labels -> prediction-only mode + auto best-allele collapse
    rows = []
    for i in range(60):
        pep = f"AL{chr(65 + (i % 20))}{chr(65 + ((i // 20) % 20))}FGHKV" if i % 2 == 0 else f"AL{chr(65 + (i % 20))}{chr(65 + ((i // 20) % 20))}CFGHKV"
        for al, r_shift in (("HLA-A*02:01", 0.0), ("HLA-C*07:01", 0.5)):
            r = 0.2 + r_shift + (i % 10) * 0.2
            rows.append({
                "peptide": pep,
                "primary_gene_symbol": f"G{i % 5}",
                "allele": al,
                "peptide_tpm": float(1.0 + i * 2.0),
                "mhcflurry_pres_pr": r,
                "mhcflurry_pres": 1.0 / (r + 0.1),
                "mhcprime_pr": r * 1.1,
                "mhcprime_score": 1.0 / (r + 0.2),
            })
    tsv_path = tmp_path / "long_materialized.tsv"
    pd.DataFrame(rows).to_csv(tsv_path, sep="\t", index=False)

    out_dir = tmp_path / "pred_only_report"
    rc = topiary_cli_main([
        "proteome-report",
        str(tsv_path),
        "--output-dir", str(out_dir),
        "--sample-id", "PredOnly-Sample",
        "--dpi", "100",
    ])
    assert rc == 0
    assert (out_dir / "proteome_report.pdf").is_file()
    summary = json.loads((out_dir / "proteome_report_summary.json").read_text(encoding="utf-8"))
    assert summary["mode"] == "prediction_only"
    assert summary["n_rows"] == 60  # collapsed cleanly from 120 (peptide, allele) rows
    assert "allele_audit" in summary["figure_paths"]
    assert "length_dist" in summary["figure_paths"]
    assert "predictor_concordance" in summary["figure_paths"]
    assert "expression_strat" in summary["figure_paths"]


@dataclass
class _StubReportPredictor:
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
        return _StubReportPredictor(alleles=tuple(alleles))

    def predict(self, peptides, **_kwargs):
        from mhctools import Kind, Prediction

        out = []
        for al in self.alleles:
            for p in peptides:
                pr = 0.15 if ("SIIN" in p and al == "HLA-A*02:01") else (0.25 if "YLQP" in p else 3.5)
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


def test_proteome_archive_report_and_predict_proteome_report_flag(tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("reportlab")

    fasta = tmp_path / "mini.fasta"
    fasta.write_text(
        ">P1\nAAAASIINFEKLAAA\n>P2\nCCCYLQPRTFLLCCC\n>P3\nDDDGLCTLVAMLDDD\n",
        encoding="utf-8",
    )
    arch_dir = tmp_path / "mini_archive"

    # End-to-end predict_proteome(..., report=True) auto-generates <archive>/report/
    archive = predict_proteome(
        output_dir=arch_dir,
        proteome_fasta=fasta,
        alleles=["HLA-A*02:01", "HLA-B*08:01"],
        predictors=[_StubReportPredictor()],
        lengths=[9],
        flank_length=0,
        translation_model="none",
        backend="local",
        report=True,
    )
    assert "report" in archive.manifest
    assert (arch_dir / "report" / "proteome_report.pdf").is_file()
    assert (arch_dir / "report" / "proteome_report_summary.json").is_file()

    # Running CLI `topiary proteome-report <archive> --output-dir <archive>/report_loh --exclude-alleles HLA-B*08:01`
    # succeeds (allowing report subdir inside archive) and falls back to remaining active alleles!
    rc = topiary_cli_main([
        "proteome-report",
        str(arch_dir),
        "--output-dir", str(arch_dir / "report_loh"),
        "--exclude-alleles", "B0801",
        "--dpi", "100",
    ])
    assert rc == 0
    loh_summary = json.loads((arch_dir / "report_loh" / "proteome_report_summary.json").read_text(encoding="utf-8"))
    assert loh_summary["flagged_loh_alleles"] == ["HLA-B*08:01"]
    assert loh_summary["n_rows"] > 0

    # Refuses writing directly onto the archive root directory itself
    with pytest.raises(SystemExit) as exc_info:
        topiary_cli_main([
            "proteome-report",
            str(arch_dir),
            "--output-dir", str(arch_dir),
        ])
    assert exc_info.value.code == 1


def test_archive_report_with_ms_columns_and_loh_fallback_to_active_allele(tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("reportlab")

    # Build a v2 ProteomeArchive directly with hitlist_ms_observed and verify that
    # when HLA-B*08:01 is LOH, a peptide binding BOTH HLA-B*08:01 (0.04%) and HLA-A*02:01 (0.15%)
    # falls back to HLA-A*02:01 instead of losing its active binding score!
    ctx_rows = []
    a02_rows = []
    b08_rows = []
    b40_rows = []
    for i in range(60):
        pep = f"AL{chr(65 + (i % 20))}{chr(65 + ((i // 20) % 20))}FGHKV"
        # First 20 strongly bind A*02:01 (many MS hits)
        # Next 20 strongly bind B*40:02 (many MS hits)
        # Last 20 strongly bind B*08:01 (0 MS hits -> LOH!), and pep #40 ALSO binds A*02:01!
        ms_hit = (i < 12) or (20 <= i < 32)
        ctx_rows.append({
            "context_id": i,
            "peptide": pep,
            "n_flank": "AAAAAG",
            "c_flank": "GGGGGG",
            "peptide_length": 9,
            "primary_gene_symbol": f"G{i % 6}",
            "primary_gene_id": f"ENSG000{i % 6:03d}",
            "peptide_tpm": 30.0,
            "hitlist_ms_observed": ms_hit,
        })
        a02_pr = 0.05 if i < 20 else (0.15 if i == 40 else 8.0)
        b40_pr = 0.05 if 20 <= i < 40 else 8.0
        b08_pr = 0.04 if i >= 40 else 8.0
        a02_rows.append({"context_id": i, "peptide": pep, "allele": "HLA-A*02:01", "mhcflurry_pres_pr": a02_pr, "mhcflurry_pres": 1.0 / (a02_pr + 0.1)})
        b40_rows.append({"context_id": i, "peptide": pep, "allele": "HLA-B*40:02", "mhcflurry_pres_pr": b40_pr, "mhcflurry_pres": 1.0 / (b40_pr + 0.1)})
        b08_rows.append({"context_id": i, "peptide": pep, "allele": "HLA-B*08:01", "mhcflurry_pres_pr": b08_pr, "mhcflurry_pres": 1.0 / (b08_pr + 0.1)})

    arch = tmp_path / "ms_archive"
    write_parquet_atomic(pd.DataFrame(ctx_rows), arch / "contexts.parquet")
    write_parquet_atomic(pd.DataFrame(a02_rows), arch / "pmhc" / "mhcflurry" / "HLA-A_02_01.parquet")
    write_parquet_atomic(pd.DataFrame(b40_rows), arch / "pmhc" / "mhcflurry" / "HLA-B_40_02.parquet")
    write_parquet_atomic(pd.DataFrame(b08_rows), arch / "pmhc" / "mhcflurry" / "HLA-B_08_01.parquet")

    res = generate_proteome_report(arch, arch / "report", dpi=100, top_k=20)
    assert res.mode == "ms_validated"
    assert res.flagged_loh_alleles == ("HLA-B*08:01",)
    assert len(res.germline_predictor_metrics) == len(res.predictor_metrics) == 1
    # LOH-aware AUPRC beats germline AUPRC because unexpressed B*08:01 decoys no longer crowd the top
    assert res.predictor_metrics[0].auprc > res.germline_predictor_metrics[0].auprc
