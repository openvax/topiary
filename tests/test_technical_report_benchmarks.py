"""Tests verifying the Living Technical Report, bioRxiv Preprint, and benchmark suite."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "examples" / "technical-report"
BENCH_SCRIPT = BENCH_DIR / "run_benchmarks.py"
BENCH_JSON = BENCH_DIR / "benchmark_results.json"
FIG_DIR = REPO_ROOT / "docs" / "assets" / "technical-report" / "figures"
REPORT_MD = REPO_ROOT / "docs" / "technical-report.md"
REPORT_PDF = REPO_ROOT / "docs" / "assets" / "technical-report" / "topiary-technical-report.pdf"
PREPRINT_DIR = REPO_ROOT / "preprint"
PREPRINT_MD = PREPRINT_DIR / "manuscript.md"

EXPECTED_FIGURES = [
    "fig1_workflow.svg",
    "fig2_species_affinity.svg",
    "fig3_mutant_vs_wt.svg",
    "fig4_cis_mnv_phasing.svg",
    "fig5_ranking_policies.svg",
    "fig6_oncoref_self_proteome.svg",
]


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_committed_technical_report_and_preprint_artifacts():
    """All committed report, preprint, figure, and benchmark JSON artifacts exist and are non-empty."""
    assert BENCH_SCRIPT.is_file()
    assert BENCH_JSON.is_file()
    assert REPORT_MD.is_file()
    assert REPORT_PDF.is_file() and REPORT_PDF.stat().st_size > 10_000
    assert PREPRINT_MD.is_file()

    for pdf_name in (
        "topiary-preprint-main.pdf",
        "topiary-preprint-supplement.pdf",
        "topiary-preprint-combined.pdf",
    ):
        pdf_path = PREPRINT_DIR / pdf_name
        assert pdf_path.is_file() and pdf_path.stat().st_size > 10_000

    for svg_name in EXPECTED_FIGURES:
        svg_path = FIG_DIR / svg_name
        assert svg_path.is_file() and svg_path.stat().st_size > 2_000
        pdf_fig = PREPRINT_DIR / "figures" / svg_name.replace(".svg", ".pdf")
        assert pdf_fig.is_file() and pdf_fig.stat().st_size > 2_000

    data = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    for key in (
        "versions",
        "module_1_multipredictor_multispecies",
        "module_2_variants_phasing_varcode147",
        "module_3_pipelines_policies_io",
        "module_4_oncoref_self_proteome",
        "module_5_cache_and_scalar_perf",
    ):
        assert key in data

    assert data["module_1_multipredictor_multispecies"]["dsl_exact_parity"] is True
    assert data["module_1_multipredictor_multispecies"]["wt_dsl_exact_parity"] is True
    assert data["module_1_multipredictor_multispecies"]["n_canonical_dsl_kinds"] == 19
    assert data["module_3_pipelines_policies_io"]["wide_structured_roundtrip_verified"] is True
    assert data["module_4_oncoref_self_proteome"]["presentation_tiers"]["tsv_roundtrip_verified"] is True
    assert data["module_5_cache_and_scalar_perf"]["cache"]["speedup"] > 1.0
    assert data["module_5_cache_and_scalar_perf"]["peptide_properties"]["scalar_vs_1row_df_speedup"] > 10.0


def test_technical_report_html_and_preprint_tex_converters():
    """Both report HTML and preprint LaTeX converters render without errors."""
    preprint_builder = _load_module(
        PREPRINT_DIR / "build_preprint.py",
        "topiary_build_preprint",
    )
    raw = PREPRINT_MD.read_text(encoding="utf-8")
    assert preprint_builder.SUPPLEMENT_MARKER in raw
    main_md, supp_md = raw.split(preprint_builder.SUPPLEMENT_MARKER, 1)
    abstract_tex, main_tex = preprint_builder.md_body_to_tex(main_md, is_supplement=False)
    _, supp_tex = preprint_builder.md_body_to_tex(supp_md, is_supplement=True)
    assert "Topiary" in abstract_tex
    assert "fig1_workflow.pdf" in main_tex
    assert "fig6_oncoref_self_proteome.pdf" in main_tex
    assert "SelectionPolicy" in supp_tex

    pytest.importorskip("markdown")
    report_builder = _load_module(
        REPO_ROOT / "scripts" / "build_technical_report.py",
        "topiary_build_technical_report",
    )
    html = report_builder.render_report_html(REPORT_MD.read_text(encoding="utf-8"))
    dated = report_builder.render_report_html(
        "# Topiary\n<span><strong>Software:</strong> Topiary v1.0.0, 2027-03-12</span>\n### Abstract"
    )
    assert "Living Technical Report · March 2027" in dated
    assert "Topiary Technical Report" in html
    assert "fig1_workflow.svg" in html
    assert "fig6_oncoref_self_proteome.svg" in html


def test_benchmark_suite_offline_smoke(tmp_path: Path):
    """Run all 5 benchmark modules and SVG generators in offline-smoke mode."""
    pytest.importorskip("matplotlib")
    out_dir = tmp_path / "bench"
    fig_dir = tmp_path / "figs"
    mpl_dir = tmp_path / "mpl"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(mpl_dir))
    proc = subprocess.run(
        [
            sys.executable,
            str(BENCH_SCRIPT),
            "--offline-smoke",
            "--output-dir",
            str(out_dir),
            "--figures-dir",
            str(fig_dir),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    results_path = out_dir / "benchmark_results.json"
    assert results_path.is_file()
    smoke = json.loads(results_path.read_text(encoding="utf-8"))
    assert smoke["offline_smoke"] is True
    assert smoke["module_1_multipredictor_multispecies"]["dsl_exact_parity"] is True
    assert smoke["module_3_pipelines_policies_io"]["wide_structured_roundtrip_verified"] is True
    assert smoke["module_4_oncoref_self_proteome"]["presentation_tiers"]["tsv_roundtrip_verified"] is True
    for svg_name in EXPECTED_FIGURES:
        assert (fig_dir / svg_name).is_file()
