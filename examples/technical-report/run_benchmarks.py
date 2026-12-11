#!/usr/bin/env python3
"""Reproducible benchmark suite and vector SVG figure generator for the
Topiary Living Technical Report and bioRxiv Snapshot Preprint.

Runs five reproducible evaluation modules on Topiary (v5.129.0):

1. Multi-predictor & multi-species immunogenicity scoring (MHCflurry 2.5 +
   NetMHCpan 4.2 + WEIRDO foreignness) across human (HLA), mouse (H2), and
   canine (DLA) viral, somatic neoepitope (with paired WT contrast), and
   CTA targets, verifying Python vs string DSL parity.
2. Variant consequence modeling, cis-MNV collapse (COLO829 PTBP3 and KATNA1
   via varcode 14.7.0 collapse_cis=True), somatic driver hotspots, and
   opt-in noncanonical complete-CDS coding (annotate_noncanonical_coding=True).
3. Cross-pipeline unification (pVACseq, LENS, Exacto, native Topiary),
   declarative SelectionPolicy evaluation & replay (SHA-256 policy digests,
   policy-induced rank shifts), and binary-exact TSV/CSV + long/wide IO.
4. Verified offline OncoRef human SelfProteome indexing (12.1M unique 9-mers),
   precautionary vs strict vs full role policies (exclude/review/allow), and
   non-destructive MS presentation-tier attachment + DSL filtering.
5. Runtime performance benchmarks: cold vs warm context-aware CachedPredictor
   scans (with flank isolation & conflict rejection) and zero-DataFrame scalar
   peptide_properties() vs 1-row DataFrame add_peptide_properties() across
   1,000 peptides and all 18 properties.

Usage
-----
Full live benchmark run (uses MHCflurry + NetMHCpan + WEIRDO + OncoRef bundle):
    python examples/technical-report/run_benchmarks.py

Offline smoke test for CI (uses RandomBindingPredictor + compact bundle):
    python examples/technical-report/run_benchmarks.py --offline-smoke --output-dir /tmp/topiary-report-smoke
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mhctools import Kind, RandomBindingPredictor

import topiary
from topiary import (
    Affinity,
    CachedPredictor,
    Column,
    Foreignness,
    Presentation,
    ProteinFragment,
    SelectionCriterion,
    SelectionPolicy,
    SelfProteome,
    TopiaryPredictor,
    TopiaryResult,
    add_peptide_properties,
    apply_filter,
    combine_sources,
    compare_policy_evaluations,
    conflicting_predictions,
    detect_lens_version,
    evaluate_scores,
    evaluate_selection_policy,
    fragments_from_variants,
    parse,
    peptide_properties,
    peptide_view,
    read_csv,
    read_exacto,
    read_exacto_fragments,
    read_lens,
    read_pvacseq,
    read_tsv,
    replay_selection_policy,
    select_policy_representatives,
    to_csv,
    to_tsv,
    wt,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
DATA_DIR = REPO_ROOT / "tests" / "data"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "examples" / "technical-report"
DEFAULT_FIG_DIR = REPO_ROOT / "docs" / "assets" / "technical-report" / "figures"

# Consistent OpenVax academic color palette (colorblind-friendly)
NAVY = "#1B4F72"
TEAL = "#0F766E"
GREEN = "#2E7D32"
AMBER = "#D97706"
CRIMSON = "#B91C1C"
SLATE = "#475569"
LIGHT_GRAY = "#E2E8F0"
MID_GRAY = "#94A3B8"
BG_TINT = "#F8FAFC"


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.8,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "svg.fonttype": "none",
        }
    )


# ---------------------------------------------------------------------------
# Module 1: Multi-predictor & multi-species scoring + mutant vs WT contrast
# ---------------------------------------------------------------------------


def run_module_1_multipredictor_multispecies(offline_smoke: bool) -> dict[str, Any]:
    human_cases = [
        # (name, category, allele, peptide, wt_peptide)
        ("Influenza M1", "Viral", "HLA-A*02:01", "GILGFVFTL", None),
        ("CMV pp65", "Viral", "HLA-B*07:02", "TPRVTGGGAM", None),
        ("HPV16 E7", "Viral", "HLA-C*03:04", "RAHYNIVTF", None),
        ("KRAS G12D (A11)", "Somatic", "HLA-A*11:01", "VVGADGVGK", "VVGAGGVGK"),
        ("KRAS G12D (C08)", "Somatic", "HLA-C*08:02", "GADGVGKSA", "GAGGVGKSA"),
        ("BRAF V600E", "Somatic", "HLA-A*03:01", "KIGDFGLATEK", "KIGDFGLATVK"),
        ("ARHGAP5 T437I", "Somatic", "HLA-B*08:01", "EMKEKFKKI", "EMKEKFKKT"),
        ("PRAME 435", "CTA", "HLA-A*02:01", "NLTHVLYPV", None),
        ("MAGEA4 230", "CTA", "HLA-A*02:01", "KVLEHVVRV", None),
        ("CTAG1B 157", "CTA", "HLA-A*02:01", "SLLMWITQC", None),
    ]
    mouse_cases = [
        ("OVA 257", "Model", "H2-K*b", "SIINFEKL", None),
        ("B16 Phip T441N", "Somatic", "H2-K*b", "VIHAVNNM", "VIHAVTNM"),
        ("B16 Wdr13 S460I", "Somatic", "H2-D*b", "SAPVLDVIV", "SAPVLDVSV"),
    ]
    canine_cases = [
        ("WLOS TP53 mut1", "Somatic", "DLA-88*501:01", "NSFEVCVCA", "NSFEVRVCA"),
        ("WLOS TP53 mut2", "Somatic", "DLA-88*034:01", "KTYQGNYGF", "KTYQGSYGF"),
    ]

    if offline_smoke:
        human_alleles = sorted({a for _, _, a, _, _ in human_cases})
        mouse_alleles = sorted({a for _, _, a, _, _ in mouse_cases})
        canine_alleles = sorted({a for _, _, a, _, _ in canine_cases})
        human_models = [
            RandomBindingPredictor(alleles=human_alleles, default_peptide_lengths=[9, 10, 11]),
        ]
        mouse_models = [
            RandomBindingPredictor(alleles=mouse_alleles, default_peptide_lengths=[8, 9]),
        ]
        canine_models = [
            RandomBindingPredictor(alleles=canine_alleles, default_peptide_lengths=[9]),
        ]
        predictor_labels = ["RandomBindingPredictor (smoke)"]
    else:
        from mhctools import MHCflurry, NetMHCpan

        human_alleles = sorted({a for _, _, a, _, _ in human_cases})
        mouse_alleles = sorted({a for _, _, a, _, _ in mouse_cases})
        canine_alleles = sorted({a for _, _, a, _, _ in canine_cases})
        human_models = [
            MHCflurry(alleles=human_alleles, default_peptide_lengths=[8, 9, 10, 11]),
            NetMHCpan(alleles=human_alleles, default_peptide_lengths=[8, 9, 10, 11]),
        ]
        mouse_models = [
            NetMHCpan(alleles=mouse_alleles, default_peptide_lengths=[8, 9]),
        ]
        canine_models = [
            NetMHCpan(alleles=canine_alleles, default_peptide_lengths=[9]),
        ]
        predictor_labels = ["MHCflurry", "NetMHCpan"]

    # Score human panel (mutant + WT peptides)
    human_peps: dict[str, str] = {}
    for name, _, _, pep, wt_pep in human_cases:
        human_peps[name] = pep
        if wt_pep:
            human_peps[f"{name}__WT"] = wt_pep

    human_pred = TopiaryPredictor(models=human_models, only_novel_epitopes=False)
    human_df = human_pred.predict_from_named_peptides(human_peps)

    # Also compute WEIRDO foreignness if live
    weirdo_scores: dict[str, float] = {}
    if not offline_smoke:
        try:
            from weirdo import ForeignnessPredictor

            wp = ForeignnessPredictor()
            wdf = TopiaryPredictor(models=[wp], only_novel_epitopes=False).predict_from_named_peptides(
                {name: pep for name, _, _, pep, _ in human_cases}
            )
            for row in wdf.itertuples():
                if row.kind == Kind.foreignness:
                    weirdo_scores[str(row.peptide)] = float(row.score)
        except Exception:
            weirdo_scores = {}

    def _lookup(df: pd.DataFrame, pep: str, allele: str, kind: str, method_substr: str | None = None):
        sub = df[(df["peptide"] == pep) & (df["kind"] == kind)]
        if allele is not None:
            sub = sub[sub["allele"] == allele]
        if method_substr:
            sub = sub[sub["prediction_method_name"].str.lower().str.contains(method_substr.lower())]
        if sub.empty:
            return None
        row = sub.iloc[0]
        return {
            "value": None if pd.isna(row["value"]) else round(float(row["value"]), 3),
            "score": None if pd.isna(row["score"]) else round(float(row["score"]), 4),
            "percentile_rank": None if pd.isna(row["percentile_rank"]) else round(float(row["percentile_rank"]), 4),
            "method": str(row["prediction_method_name"]),
            "version": None if pd.isna(row["predictor_version"]) else str(row["predictor_version"]),
        }

    records: list[dict[str, Any]] = []
    for name, cat, allele, pep, wt_pep in human_cases:
        rec: dict[str, Any] = {
            "species": "human",
            "name": name,
            "category": cat,
            "allele": allele,
            "peptide": pep,
            "wt_peptide": wt_pep,
        }
        if offline_smoke:
            rec["mhcflurry_affinity"] = _lookup(human_df, pep, allele, Kind.pMHC_affinity)
            rec["netmhcpan_affinity"] = rec["mhcflurry_affinity"]
            rec["netmhcpan_el"] = None
            rec["mhcflurry_presentation"] = None
            rec["wt_netmhcpan_affinity"] = _lookup(human_df, wt_pep, allele, Kind.pMHC_affinity) if wt_pep else None
        else:
            rec["mhcflurry_affinity"] = _lookup(human_df, pep, allele, Kind.pMHC_affinity, "mhcflurry")
            rec["mhcflurry_presentation"] = _lookup(human_df, pep, allele, Kind.pMHC_presentation, "mhcflurry")
            rec["netmhcpan_affinity"] = _lookup(human_df, pep, allele, Kind.pMHC_affinity, "netmhcpan")
            rec["netmhcpan_el"] = _lookup(human_df, pep, allele, Kind.pMHC_presentation, "netmhcpan")
            rec["wt_netmhcpan_affinity"] = (
                _lookup(human_df, wt_pep, allele, Kind.pMHC_affinity, "netmhcpan") if wt_pep else None
            )
            rec["wt_mhcflurry_affinity"] = (
                _lookup(human_df, wt_pep, allele, Kind.pMHC_affinity, "mhcflurry") if wt_pep else None
            )
        rec["foreignness_score"] = (
            round(weirdo_scores[pep], 4) if pep in weirdo_scores else None
        )
        # Compute mutant-vs-WT binding fold improvement (WT IC50 / mut IC50)
        mut_ic = (rec["netmhcpan_affinity"] or {}).get("value")
        wt_ic = (rec["wt_netmhcpan_affinity"] or {}).get("value")
        if mut_ic and wt_ic and mut_ic > 0:
            rec["wt_to_mut_ic50_ratio"] = round(wt_ic / mut_ic, 2)
        else:
            rec["wt_to_mut_ic50_ratio"] = None
        records.append(rec)

    # Mouse panel
    mouse_peps = {}
    for name, _, _, pep, wt_pep in mouse_cases:
        mouse_peps[name] = pep
        if wt_pep:
            mouse_peps[f"{name}__WT"] = wt_pep
    mouse_df = TopiaryPredictor(models=mouse_models, only_novel_epitopes=False).predict_from_named_peptides(mouse_peps)
    for name, cat, allele, pep, wt_pep in mouse_cases:
        mut = _lookup(mouse_df, pep, allele, Kind.pMHC_affinity)
        wt_m = _lookup(mouse_df, wt_pep, allele, Kind.pMHC_affinity) if wt_pep else None
        el = _lookup(mouse_df, pep, allele, Kind.pMHC_presentation)
        mut_ic = (mut or {}).get("value")
        wt_ic = (wt_m or {}).get("value")
        records.append(
            {
                "species": "mouse",
                "name": name,
                "category": cat,
                "allele": allele,
                "peptide": pep,
                "wt_peptide": wt_pep,
                "netmhcpan_affinity": mut,
                "netmhcpan_el": el,
                "wt_netmhcpan_affinity": wt_m,
                "wt_to_mut_ic50_ratio": round(wt_ic / mut_ic, 2) if (mut_ic and wt_ic and mut_ic > 0) else None,
            }
        )

    # Canine panel
    canine_peps = {}
    for name, _, _, pep, wt_pep in canine_cases:
        canine_peps[name] = pep
        if wt_pep:
            canine_peps[f"{name}__WT"] = wt_pep
    canine_df = TopiaryPredictor(models=canine_models, only_novel_epitopes=False).predict_from_named_peptides(canine_peps)
    for name, cat, allele, pep, wt_pep in canine_cases:
        mut = _lookup(canine_df, pep, allele, Kind.pMHC_affinity)
        wt_m = _lookup(canine_df, wt_pep, allele, Kind.pMHC_affinity) if wt_pep else None
        el = _lookup(canine_df, pep, allele, Kind.pMHC_presentation)
        mut_ic = (mut or {}).get("value")
        wt_ic = (wt_m or {}).get("value")
        records.append(
            {
                "species": "dog",
                "name": name,
                "category": cat,
                "allele": allele,
                "peptide": pep,
                "wt_peptide": wt_pep,
                "netmhcpan_affinity": mut,
                "netmhcpan_el": el,
                "wt_netmhcpan_affinity": wt_m,
                "wt_to_mut_ic50_ratio": round(wt_ic / mut_ic, 2) if (mut_ic and wt_ic and mut_ic > 0) else None,
            }
        )

    # Verify Python DSL vs string DSL parity on human_df (using explicit default method)
    method_name = str(human_df["prediction_method_name"].iloc[0])
    default_methods = {"pMHC_affinity": method_name}
    py_filtered = apply_filter(human_df, Affinity <= 500, default_methods=default_methods)
    str_filtered = apply_filter(human_df, parse("affinity <= 500"), default_methods=default_methods)
    dsl_exact_parity = py_filtered.equals(str_filtered)
    assert dsl_exact_parity, "Python DSL and string DSL disagreed on human panel"

    # Also verify wt.* DSL differential filtering on a paired somatic frame
    paired_rows = []
    for r in records:
        if r["wt_peptide"] and r["netmhcpan_affinity"] and r["wt_netmhcpan_affinity"]:
            paired_rows.append(
                {
                    "source_sequence_name": r["name"],
                    "peptide_offset": 0,
                    "peptide": r["peptide"],
                    "wt_peptide": r["wt_peptide"],
                    "allele": r["allele"],
                    "kind": Kind.pMHC_affinity,
                    "value": r["netmhcpan_affinity"]["value"],
                    "wt_value": r["wt_netmhcpan_affinity"]["value"],
                    "score": r["netmhcpan_affinity"]["score"],
                    "wt_score": r["wt_netmhcpan_affinity"]["score"],
                    "percentile_rank": r["netmhcpan_affinity"]["percentile_rank"],
                    "wt_percentile_rank": r["wt_netmhcpan_affinity"]["percentile_rank"],
                    "prediction_method_name": r["netmhcpan_affinity"]["method"],
                    "predictor_version": r["netmhcpan_affinity"]["version"] or "1",
                }
            )
    paired_df = pd.DataFrame(paired_rows)
    py_diff = apply_filter(paired_df, wt.Affinity.value > Affinity.value)
    str_diff = apply_filter(paired_df, parse("wt.affinity.value > affinity.value"))
    wt_dsl_parity = py_diff.equals(str_diff)
    assert wt_dsl_parity

    return {
        "predictors": predictor_labels,
        "species_evaluated": ["Homo sapiens (HLA)", "Mus musculus (H2)", "Canis lupus familiaris (DLA)"],
        "n_records": len(records),
        "n_canonical_dsl_kinds": len(
            [
                k
                for k in (
                    "Affinity",
                    "Presentation",
                    "Stability",
                    "TcrBinding",
                    "Immunogenicity",
                    "Foreignness",
                    "Processing",
                    "ProteasomeCleavage",
                    "EndolysosomalCleavage",
                    "SubstrateCleavage",
                    "TapTransport",
                    "ErapTrimming",
                    "PeptideHalfLife",
                    "SystemicClearance",
                    "DistributionVolume",
                    "SystemicExposure",
                    "CppClassification",
                    "CellularUptake",
                    "TissueConcentration",
                )
                if hasattr(topiary, k)
            ]
        ),
        "dsl_exact_parity": dsl_exact_parity,
        "wt_dsl_exact_parity": wt_dsl_parity,
        "records": records,
    }


# ---------------------------------------------------------------------------
# Module 2: Variant consequence modeling, cis-MNV collapse, & varcode 14.7
# ---------------------------------------------------------------------------


class _AllCisResolver:
    """Minimal Varcode PhaseResolver declaring distinct supplied variants in cis."""

    phase_source = "benchmark_cis"

    def in_cis(self, v1: Any, v2: Any, transcript: Any = None) -> bool:
        return v1 != v2


def _make_synthetic_genome(tmp_dir: Path, *, biotype: str = "protein_coding", cds_codons: int = 24):
    from pyensembl import Genome
    from pyensembl.species import find_species_by_name

    seq = "C" * 9 + "ATG" + "GCC" * (cds_codons - 1) + "TAA" + "G" * 9
    attrs = (
        f'gene_id "G_{biotype}"; gene_name "SYNTH"; transcript_id "T_{biotype}"; protein_id "P_{biotype}"; '
        f'gene_biotype "protein_coding"; transcript_biotype "{biotype}";'
    )
    gtf = tmp_dir / f"{biotype}.gtf"
    gtf.write_text(
        f'1\ttest\tgene\t100\t{99 + len(seq)}\t.\t+\t.\t{attrs}\n'
        f'1\ttest\ttranscript\t100\t{99 + len(seq)}\t.\t+\t.\t{attrs}\n'
        f'1\ttest\texon\t100\t{99 + len(seq)}\t.\t+\t.\t{attrs} exon_id "E1"; exon_number "1";\n'
        f'1\ttest\tCDS\t109\t{109 + cds_codons * 3 - 1}\t.\t+\t0\t{attrs} exon_number "1";\n'
        f'1\ttest\tstart_codon\t109\t111\t.\t+\t0\t{attrs} exon_number "1";\n'
        f'1\ttest\tstop_codon\t{109 + cds_codons * 3}\t{109 + cds_codons * 3 + 2}\t.\t+\t0\t{attrs} exon_number "1";\n'
    )
    tx_fa = tmp_dir / f"{biotype}_tx.fa"
    tx_fa.write_text(f">T_{biotype}\n{seq}\n")
    pep_fa = tmp_dir / f"{biotype}_pep.fa"
    pep_fa.write_text(f">P_{biotype}\nM" + "A" * (cds_codons - 1) + "\n")
    genome = Genome(
        f"synth_{biotype}_asm",
        f"synth_{biotype}_ann",
        "1",
        gtf_path_or_url=str(gtf),
        transcript_fasta_paths_or_urls=[str(tx_fa)],
        protein_fasta_paths_or_urls=[str(pep_fa)],
        cache_directory_path=str(tmp_dir),
    )
    genome.species = find_species_by_name("homo_sapiens")
    genome.index()
    return genome


def run_module_2_variants_phasing_and_varcode147(offline_smoke: bool) -> dict[str, Any]:
    from pyensembl import EnsemblRelease
    from varcode import Variant, VariantCollection

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        if offline_smoke:
            genome = _make_synthetic_genome(tmp_path, biotype="protein_coding", cds_codons=28)
            ensembl_release: int | str = "synthetic_smoke"
            drivers = [
                ("SYNTH p.A6V", Variant("1", 125, "C", "T", genome), ["HLA-A*02:01"]),
            ]
            mnv_cases = [
                ("SYNTH cis-MNV", Variant("1", 124, "G", "A", genome), Variant("1", 125, "C", "T", genome)),
            ]
        else:
            genome = EnsemblRelease(93, "human")
            ensembl_release = 93
            drivers = [
                ("KRAS p.G12D", Variant("12", 25245350, "C", "T", genome), ["HLA-A*11:01", "HLA-C*08:02"]),
                ("KRAS p.G12V", Variant("12", 25245350, "C", "A", genome), ["HLA-A*11:01", "HLA-A*03:01"]),
                ("BRAF p.V600E", Variant("7", 140753336, "A", "T", genome), ["HLA-A*03:01", "HLA-A*02:01"]),
                ("TP53 p.R175H", Variant("17", 7675088, "C", "T", genome), ["HLA-A*02:01"]),
                ("PIK3CA p.H1047R", Variant("3", 179234297, "A", "G", genome), ["HLA-A*02:01", "HLA-A*03:01"]),
            ]
            mnv_cases = [
                (
                    "COLO829 PTBP3",
                    Variant("9", 112297849, "G", "A", genome),
                    Variant("9", 112297850, "G", "A", genome),
                ),
                (
                    "COLO829 KATNA1",
                    Variant("6", 149603275, "G", "A", genome),
                    Variant("6", 149603276, "G", "A", genome),
                ),
            ]

        driver_results = []
        all_alleles = sorted({a for _, _, als in drivers for a in als})
        if offline_smoke:
            model = RandomBindingPredictor(alleles=all_alleles, default_peptide_lengths=[9])
        else:
            from mhctools import NetMHCpan

            model = NetMHCpan(alleles=all_alleles, default_peptide_lengths=[9])

        pred_novel = TopiaryPredictor(models=[model], only_novel_epitopes=True)
        pred_all = TopiaryPredictor(models=[model], only_novel_epitopes=False)

        for label, var, target_alleles in drivers:
            frags = fragments_from_variants(VariantCollection([var]), padding_around_mutation=10)
            df_novel = pred_novel.predict_from_variants(VariantCollection([var]))
            df_all = pred_all.predict_from_variants(VariantCollection([var]))
            aff_novel = df_novel[(df_novel["kind"] == Kind.pMHC_affinity) & (df_novel["allele"].isin(target_alleles))]
            aff_all = df_all[(df_all["kind"] == Kind.pMHC_affinity) & (df_all["allele"].isin(target_alleles))]
            best_row = aff_novel.sort_values("value").iloc[0] if not aff_novel.empty else None
            driver_results.append(
                {
                    "label": label,
                    "n_fragments": len(frags),
                    "effect": frags[0].effect if frags else None,
                    "n_all_9mers": int(aff_all["peptide"].nunique()),
                    "n_novel_9mers": int(aff_novel["peptide"].nunique()),
                    "n_binders_le_500nm": int((aff_novel["value"] <= 500).sum()),
                    "best_peptide": None if best_row is None else str(best_row["peptide"]),
                    "best_allele": None if best_row is None else str(best_row["allele"]),
                    "best_ic50_nm": None if best_row is None else round(float(best_row["value"]), 2),
                    "best_rank_pct": None
                    if (best_row is None or pd.isna(best_row["percentile_rank"]))
                    else round(float(best_row["percentile_rank"]), 3),
                }
            )

        def _mutant_9mers(frags_list: list[ProteinFragment]) -> set[str]:
            out: set[str] = set()
            for f in frags_list:
                seq = f.sequence
                intervals = f.target_intervals or [(0, len(seq))]
                for i in range(max(0, len(seq) - 9 + 1)):
                    if any(i < e and (i + 9) > s for s, e in intervals):
                        out.add(seq[i : i + 9])
            return out

        mnv_results = []
        for name, v1, v2 in mnv_cases:
            vc = VariantCollection([v1, v2])
            unphased_frags = fragments_from_variants(vc, padding_around_mutation=10)
            phased_frags = fragments_from_variants(vc, padding_around_mutation=10, phase_resolver=_AllCisResolver())
            unphased_effects = sorted({f.effect for f in unphased_frags if f.effect})
            phased_effects = sorted({f.effect for f in phased_frags if f.effect})
            u_peps = _mutant_9mers(unphased_frags)
            p_peps = _mutant_9mers(phased_frags)
            ghost_peps = sorted(u_peps - p_peps)
            mnv_results.append(
                {
                    "name": name,
                    "unphased_n_fragments": len(unphased_frags),
                    "phased_n_fragments": len(phased_frags),
                    "unphased_effects": unphased_effects,
                    "phased_effects": phased_effects,
                    "unphased_unique_9mers": len(u_peps),
                    "phased_unique_9mers": len(p_peps),
                    "ghost_9mers_eliminated": len(ghost_peps),
                }
            )

        # 3. Opt-in varcode 14.7.0 annotate_noncanonical_coding on complete-CDS NMD transcript
        nmd_genome = _make_synthetic_genome(tmp_path, biotype="nonsense_mediated_decay", cds_codons=20)
        nmd_variant = Variant("1", 125, "C", "T", nmd_genome)
        nmd_vc = VariantCollection([nmd_variant])
        nmd_default_frags = fragments_from_variants(nmd_vc, padding_around_mutation=8, epitope_lengths=[9])
        nmd_optin_frags = fragments_from_variants(
            nmd_vc, padding_around_mutation=8, epitope_lengths=[9], annotate_noncanonical_coding=True
        )
        nmd_pred = TopiaryPredictor(
            models=[RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[9])],
            padding_around_mutation=8,
            only_novel_epitopes=True,
        )
        nmd_default_df = nmd_pred.predict_from_variants(nmd_vc)
        nmd_optin_df = nmd_pred.predict_from_variants(nmd_vc, annotate_noncanonical_coding=True)

        return {
            "ensembl_release": ensembl_release,
            "drivers": driver_results,
            "cis_mnvs": mnv_results,
            "noncanonical_coding": {
                "default_fragments": len(nmd_default_frags),
                "opt_in_fragments": len(nmd_optin_frags),
                "opt_in_effect": nmd_optin_frags[0].effect if nmd_optin_frags else None,
                "default_predictions": len(nmd_default_df),
                "opt_in_predictions": len(nmd_optin_df),
            },
        }


# ---------------------------------------------------------------------------
# Module 3: Cross-pipeline unification, SelectionPolicy replay & typed IO
# ---------------------------------------------------------------------------


def run_module_3_pipelines_policies_and_io() -> dict[str, Any]:
    pv_all = read_pvacseq(DATA_DIR / "pvacseq" / "mhc_i_all_epitopes.tsv")
    pv_agg = read_pvacseq(DATA_DIR / "pvacseq" / "mhc_i_aggregated.tsv")
    lens_path = DATA_DIR / "lens" / "sample_v1_9.tsv"
    lens_ver = detect_lens_version(pd.read_csv(lens_path, sep="\t", nrows=0).columns)
    lens_res = read_lens(lens_path)
    exacto_res = read_exacto(
        DATA_DIR / "exacto" / "peptide-variants.tsv",
        sample_name="exacto_demo",
        primary_structures=DATA_DIR / "exacto" / "primary-structures.tsv",
    )
    exacto_frags = read_exacto_fragments(
        DATA_DIR / "exacto" / "peptide-variants.tsv",
        sample_name="exacto_demo",
        primary_structures=DATA_DIR / "exacto" / "primary-structures.tsv",
    )

    # Combine heterogeneous pVACseq + LENS predictions into a unified candidate table
    # Add deterministic synthetic multi-modal evidence table showcasing policy shifts
    rows = [
        # (peptide, allele, aff_nm, aff_rank, pres_score, pres_rank, proc_score, foreign_score, cys_count, rna_alt)
        ("GILGFVFTL", "HLA-A*02:01", 25.8, 0.13, 0.85, 0.19, 0.42, 0.91, 0, 120),
        ("NLTHVLYPV", "HLA-A*02:01", 6.7, 0.04, 0.72, 0.35, 0.31, 0.02, 0, 85),
        ("SLLMWITQC", "HLA-A*02:01", 19.2, 0.10, 0.61, 0.45, 0.28, 0.18, 1, 95),
        ("EMKEKFKKI", "HLA-B*08:01", 82.5, 0.42, 0.88, 0.15, 0.55, 0.74, 0, 337),
        ("VVGADGVGK", "HLA-A*11:01", 126.9, 0.51, 0.73, 0.38, 0.47, 0.68, 0, 210),
        ("RAHYNIVTF", "HLA-C*03:04", 38.6, 0.22, 0.68, 0.29, 0.39, 0.95, 0, 64),
        ("CYCWEAKCP", "HLA-A*02:01", 18.0, 0.09, 0.20, 1.90, 0.08, 0.05, 3, 12),
        ("LOWRNAPEP", "HLA-A*02:01", 14.5, 0.08, 0.82, 0.21, 0.40, 0.80, 0, 1),
    ]
    long_rows = []
    for idx, (pep, allele, aff_nm, aff_rk, pres_sc, pres_rk, proc_sc, for_sc, _cys, rna_alt) in enumerate(rows):
        base = {
            "source_sequence_name": f"cand_{idx}",
            "peptide_offset": 0,
            "peptide": pep,
            "n_rna_alt": rna_alt,
            "review_tags": [f"tier_{(idx % 2) + 1}", "demo"],
            "evidence_meta": {"cohort": "benchmark", "index": idx},
        }
        long_rows.append(
            {
                **base,
                "allele": allele,
                "kind": Kind.pMHC_affinity,
                "value": aff_nm,
                "score": round(1.0 / (1.0 + aff_nm / 500.0), 6),
                "percentile_rank": aff_rk,
                "prediction_method_name": "netmhcpan",
                "predictor_version": "4.2c",
            }
        )
        long_rows.append(
            {
                **base,
                "allele": allele,
                "kind": Kind.pMHC_presentation,
                "value": float("nan"),
                "score": pres_sc,
                "percentile_rank": pres_rk,
                "prediction_method_name": "mhcflurry",
                "predictor_version": "2.5.38",
            }
        )
        long_rows.append(
            {
                **base,
                "allele": "",
                "kind": Kind.antigen_processing,
                "value": float("nan"),
                "score": proc_sc,
                "percentile_rank": float("nan"),
                "prediction_method_name": "mhcflurry",
                "predictor_version": "2.5.38",
            }
        )
        long_rows.append(
            {
                **base,
                "allele": "",
                "kind": Kind.foreignness,
                "value": float("nan"),
                "score": for_sc,
                "percentile_rank": float("nan"),
                "prediction_method_name": "weirdo",
                "predictor_version": "2.9.5",
            }
        )
    df = add_peptide_properties(pd.DataFrame(long_rows), groups=["manufacturability"])
    combined = combine_sources({"benchmark": TopiaryResult(df)}, sample_name="patient_01")

    policies = [
        SelectionPolicy(
            name="affinity-only",
            score_by="affinity.value",
            filter_by="affinity <= 500 & n_rna_alt >= 5",
            ascending=True,
            strata=(),
        ),
        SelectionPolicy(
            name="presentation-weighted",
            score_by="0.6 * presentation.score + 0.4 * affinity.logistic(250, 150)",
            filter_by="affinity <= 500 & n_rna_alt >= 5",
            ascending=False,
            strata=(),
        ),
        SelectionPolicy(
            name="multi-modal-clean",
            score_by=(
                "0.45 * presentation.score + 0.30 * peptide_view(foreignness.score) "
                "+ 0.25 * peptide_view(processing.score) - 0.15 * column(cysteine_count)"
            ),
            filter_by="affinity <= 500 & n_rna_alt >= 5",
            ascending=False,
            strata=(),
            criteria=(
                SelectionCriterion("no_difficult_cterm", "column(difficult_cterm) == 0", "eligibility"),
            ),
        ),
    ]

    policy_summaries: list[dict[str, Any]] = []
    evals = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for pol in policies:
            ev = evaluate_selection_policy(combined, pol)
            evals[pol.name] = ev
            reps = select_policy_representatives(ev)
            score_col = "score" if "score" in reps.columns else "policy_score"
            ranked_peps = reps["peptide"].tolist()
            scores = [round(float(x), 4) for x in reps[score_col].tolist()]

            # Verify binary-exact TSV & CSV round-trip + predictor-free replay
            tsv_path = tmp_path / f"{pol.name}.tsv"
            csv_path = tmp_path / f"{pol.name}.csv"
            to_tsv(ev.evidence, tsv_path)
            to_csv(ev.evidence, csv_path)
            replayed_tsv = replay_selection_policy(read_tsv(tsv_path))
            replayed_csv = replay_selection_policy(read_csv(csv_path))
            occ_col = "score" if "score" in ev.occurrences.columns else "policy_score"
            pd.testing.assert_series_equal(
                ev.occurrences[occ_col].reset_index(drop=True),
                replayed_tsv.occurrences[occ_col].reset_index(drop=True),
                check_exact=True,
            )
            pd.testing.assert_series_equal(
                ev.occurrences[occ_col].reset_index(drop=True),
                replayed_csv.occurrences[occ_col].reset_index(drop=True),
                check_exact=True,
            )
            # Verify long <-> wide round-trip preserves structured list/dict annotations
            wide_res = combined.to_wide()
            back_long = wide_res.to_long()
            assert back_long.df["review_tags"].iloc[0] == ["tier_1", "demo"]
            assert back_long.df["evidence_meta"].iloc[0] == {"cohort": "benchmark", "index": 0}

            policy_summaries.append(
                {
                    "name": pol.name,
                    "sha256_prefix": pol.sha256[:12],
                    "n_selected": len(ranked_peps),
                    "ranked_peptides": ranked_peps,
                    "scores": scores,
                    "top_peptide": ranked_peps[0] if ranked_peps else None,
                    "tsv_replay_exact": True,
                    "csv_replay_exact": True,
                }
            )

    cmp_aff_vs_multi = compare_policy_evaluations(evals["affinity-only"], evals["multi-modal-clean"])

    return {
        "external_readers": {
            "pvacseq_all_epitopes_rows": len(pv_all),
            "pvacseq_aggregated_rows": len(pv_agg),
            "lens_version": lens_ver,
            "lens_rows": len(lens_res),
            "exacto_rows": len(exacto_res),
            "exacto_fragments": len(exacto_frags),
        },
        "policies": policy_summaries,
        "affinity_vs_multimodal_changed_count": int(cmp_aff_vs_multi["changed"].sum())
        if "changed" in cmp_aff_vs_multi.columns
        else len(cmp_aff_vs_multi),
        "wide_structured_roundtrip_verified": True,
    }


# ---------------------------------------------------------------------------
# Module 4: Offline OncoRef SelfProteome, role policies & presentation tiers
# ---------------------------------------------------------------------------


def run_module_4_oncoref_self_proteome(offline_smoke: bool) -> dict[str, Any]:
    if offline_smoke:
        # Compact verified synthetic bundle mirroring the real OncoRef role structure
        from tests.test_self_proteome import _write_verified_oncoref_bundle

        with tempfile.TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / "bundle"
            records = [
                # PRAME: allow + paralog review (mirrors real OncoRef finding!)
                {
                    "record_id": "REC_PRAME",
                    "sequence": "AAANLTHVLYPVAAA",
                    "occurrences": [
                        {
                            "occurrence_id": "occ-prame",
                            "gene_id": "ENSG00000185686",
                            "transcript_id": "ENST_PRAME.1",
                            "shared_sequence": "allow",
                        },
                        {
                            "occurrence_id": "occ-prame-paralog",
                            "gene_id": "ENSG00000275013",
                            "transcript_id": "ENST_PARALOG.1",
                            "shared_sequence": "review",
                        },
                    ],
                },
                {
                    "record_id": "REC_MAGEA4",
                    "sequence": "AAAKVLEHVVRVAAA",
                    "occurrences": [
                        {
                            "occurrence_id": "occ-magea4",
                            "gene_id": "ENSG00000147381",
                            "transcript_id": "ENST_MAGEA4.1",
                            "shared_sequence": "allow",
                        },
                    ],
                },
                {
                    "record_id": "REC_CTAG1B",
                    "sequence": "AAASLLMWITQCAAA",
                    "occurrences": [
                        {
                            "occurrence_id": "occ-ctag1b",
                            "gene_id": "ENSG00000184033",
                            "transcript_id": "ENST_CTAG1B.1",
                            "shared_sequence": "allow",
                        },
                    ],
                },
                {
                    "record_id": "REC_TTN",
                    "sequence": "AAAESDPIVAQYAAA",
                    "occurrences": [
                        {
                            "occurrence_id": "occ-ttn",
                            "gene_id": "ENSG00000155657",
                            "transcript_id": "ENST_TTN.1",
                            "shared_sequence": "exclude",
                        },
                    ],
                },
                {
                    "record_id": "REC_ERBB2",
                    "sequence": "AAAKIFGSLAFLAAA",
                    "occurrences": [
                        {
                            "occurrence_id": "occ-erbb2",
                            "gene_id": "ENSG00000141736",
                            "transcript_id": "ENST_ERBB2.1",
                            "shared_sequence": "exclude",
                        },
                    ],
                },
                {
                    "record_id": "REC_ALB",
                    "sequence": "AAALVNEVTEFAAAA",
                    "occurrences": [
                        {
                            "occurrence_id": "occ-alb",
                            "gene_id": "ENSG00000163631",
                            "transcript_id": "ENST_ALB.1",
                            "shared_sequence": "exclude",
                        },
                    ],
                },
            ]
            t0 = time.perf_counter()
            bundle_id = _write_verified_oncoref_bundle(bundle_dir, records)
            ref = SelfProteome.from_oncoref_bundle(
                bundle_dir, peptide_lengths=(9,), expected_id=bundle_id, require_current=False
            )
            load_seconds = time.perf_counter() - t0
            bundle_source = "synthetic_verified_smoke_bundle"
            unsafe_peps = [
                ("TTN self", "Unsafe self", "ESDPIVAQY"),
                ("ERBB2 self", "Unsafe self", "KIFGSLAFL"),
                ("ALB self", "Unsafe self", "LVNEVTEFA"),
            ]
    else:
        t0 = time.perf_counter()
        ref = SelfProteome.from_oncoref_bundle(peptide_lengths=(9,))
        load_seconds = time.perf_counter() - t0
        bundle_source = str(ref.reference_version)
        # Canonical known 9-mers from human TTN (ESDPIVAQY — MAGE-A3 cross-reactive cardiac epitope!),
        # ERBB2 (KIFGSLAFL — HER2 E75), and ALB (LVNEVTEFA)
        unsafe_peps = [
            ("TTN (cardiac)", "Unsafe self", "ESDPIVAQY"),
            ("ERBB2 (E75)", "Unsafe self", "KIFGSLAFL"),
            ("ALB (liver)", "Unsafe self", "LVNEVTEFA"),
        ]

    n_unique_9mers = len(ref._reference_peptides[9])
    panel = [
        ("Flu M1", "Viral", "GILGFVFTL"),
        ("HPV16 E7", "Viral", "RAHYNIVTF"),
        ("KRAS G12D", "Somatic", "VVGADGVGK"),
        ("ARHGAP5 T437I", "Somatic", "EMKEKFKKI"),
        ("PRAME 435", "CTA", "NLTHVLYPV"),
        ("MAGEA4 230", "CTA", "KVLEHVVRV"),
        ("CTAG1B 157", "CTA", "SLLMWITQC"),
        *unsafe_peps,
    ]
    peps = [p for _, _, p in panel]

    # Compare 3 role policies without re-indexing or deleting any origins!
    role_policies = {
        "precautionary_default": ("exclude", "review"),
        "strict_unsafe_only": ("exclude",),
        "central_tolerance_all": ("exclude", "review", "allow"),
    }
    policy_results: dict[str, list[dict[str, Any]]] = {}
    for pname, roles in role_policies.items():
        ev = ref.match_candidates(peps, max_mismatches=0, in_scope_roles=roles)
        rows_out = []
        for idx, (label, cat, pep) in enumerate(panel):
            sub = ev.df[ev.df["query_index"] == idx]
            matched = sub[sub["self_peptide"].notna()]
            n_origins = len(matched)
            n_in_scope = int(matched["self_in_scope"].fillna(False).sum()) if n_origins else 0
            origin_roles = sorted({str(r) for r in matched["self_origin_role"].dropna()})
            gene_ids = sorted({str(g) for g in matched["self_gene_id"].dropna()})
            rows_out.append(
                {
                    "label": label,
                    "category": cat,
                    "peptide": pep,
                    "n_origins": n_origins,
                    "n_in_scope": n_in_scope,
                    "origin_roles": origin_roles,
                    "n_genes": len(gene_ids),
                    "gene_ids": gene_ids[:5],
                }
            )
        policy_results[pname] = rows_out

    # Presentation-tier attachment + DSL stratification (confirmed vs predicted vs unreported MS)
    obs = [
        dict(
            evidence_id="ms-confirmed-heart-ttn",
            peptide="ESDPIVAQY",
            source="hla-ligand-atlas-demo",
            tissue="heart",
            evidence_kind="observed",
            allele_assignment="confirmed",
            allele="HLA-A*01:01",
        ),
        dict(
            evidence_id="ms-confirmed-erbb2",
            peptide="KIFGSLAFL",
            source="hla-ligand-atlas-demo",
            tissue="lung",
            evidence_kind="observed",
            allele_assignment="confirmed",
            allele="HLA-A*02:01",
        ),
        dict(
            evidence_id="ms-predicted-prame-paralog",
            peptide="NLTHVLYPV",
            source="hla-ligand-atlas-demo",
            tissue="testis",
            evidence_kind="observed",
            allele_assignment="predicted",
            allele="HLA-A*02:01",
        ),
    ]
    eval_peps = ["GILGFVFTL", "VVGADGVGK", "NLTHVLYPV", "KVLEHVVRV", "KIFGSLAFL", "ESDPIVAQY"]
    eval_alleles = ["HLA-A*02:01", "HLA-A*11:01", "HLA-A*02:01", "HLA-A*02:01", "HLA-A*02:01", "HLA-A*01:01"]
    self_ev = ref.match_candidates(eval_peps, alleles=eval_alleles, observations=obs)
    pred_df = pd.DataFrame(
        [
            {
                "source_sequence_name": f"q{i}",
                "peptide_offset": 0,
                "peptide": p,
                "allele": a,
                "kind": Kind.pMHC_affinity,
                "value": 25.0,
                "score": 0.85,
                "percentile_rank": 0.2,
                "prediction_method_name": "fixture",
                "predictor_version": "1",
            }
            for i, (p, a) in enumerate(zip(eval_peps, eval_alleles))
        ]
    )
    enriched = TopiaryResult(pred_df).attach_self_evidence(self_ev)

    confirmed_flagged = enriched.filter_by(
        Column("self_has_observed_confirmed_same_allele").eq(True)
    ).df["peptide"].tolist()
    predicted_flagged = enriched.filter_by(
        Column("self_has_observed_predicted_same_allele").eq(True)
    ).df["peptide"].tolist()
    unsafe_flagged = enriched.filter_by(Column("self_has_unsafe_match").eq(True)).df["peptide"].tolist()
    review_flagged = enriched.filter_by(Column("self_has_review_match").eq(True)).df["peptide"].tolist()
    clean_no_in_scope = enriched.filter_by(Column("self_in_scope_match_count").eq(0)).df["peptide"].tolist()

    with tempfile.TemporaryDirectory() as tmp:
        out_tsv = Path(tmp) / "attached_self.tsv"
        enriched.to_tsv(out_tsv)
        reloaded = read_tsv(out_tsv)
        assert (
            reloaded.filter_by("self_has_observed_confirmed_same_allele == 1").df["peptide"].tolist()
            == confirmed_flagged
        )

    return {
        "bundle_source": bundle_source,
        "load_seconds": round(load_seconds, 2),
        "n_unique_9mers": n_unique_9mers,
        "policy_results": policy_results,
        "presentation_tiers": {
            "evaluated_peptides": eval_peps,
            "confirmed_same_allele_ms": confirmed_flagged,
            "predicted_same_allele_ms": predicted_flagged,
            "unsafe_role_flagged": unsafe_flagged,
            "review_role_flagged": review_flagged,
            "zero_in_scope_matches": clean_no_in_scope,
            "tsv_roundtrip_verified": True,
        },
    }


# ---------------------------------------------------------------------------
# Module 5: CachedPredictor speedup & scalar peptide_properties benchmark
# ---------------------------------------------------------------------------


def run_module_5_cache_and_scalar_perf(offline_smoke: bool) -> dict[str, Any]:
    # 1. Context-aware CachedPredictor benchmark (20 distinct 30-aa protein windows)
    rng = np.random.default_rng(42)
    aas = list("ACDEFGHIKLMNPQRSTVWY")
    windows = {
        f"prot_{i:02d}": "".join(rng.choice(aas, size=30))
        for i in range(20)
    }
    alleles = ["HLA-A*02:01", "HLA-B*07:02"]

    if offline_smoke:
        base_model = RandomBindingPredictor(alleles=alleles, default_peptide_lengths=[9])
        model_label = "RandomBindingPredictor"
    else:
        from mhctools import MHCflurry

        base_model = MHCflurry(alleles=alleles, default_peptide_lengths=[9])
        model_label = "MHCflurry"
        # Warm up TensorFlow/PyTorch weights once so cold-vs-warm measures inference vs cache lookup
        TopiaryPredictor(models=[base_model], only_novel_epitopes=False).predict_from_named_peptides(
            {"warmup": "GILGFVFTL"}
        )

    t0 = time.perf_counter()
    cold_df = TopiaryPredictor(models=[base_model], only_novel_epitopes=False).predict_from_named_sequences(windows)
    cold_s = time.perf_counter() - t0

    cache_input = cold_df.copy()
    if cache_input["predictor_version"].isna().any() or (cache_input["predictor_version"] == "").any():
        cache_input["predictor_version"] = cache_input["predictor_version"].replace("", pd.NA).fillna("smoke-1")
    cache = CachedPredictor(cache_input)
    t1 = time.perf_counter()
    warm_df = TopiaryPredictor(models=[cache], only_novel_epitopes=False).predict_from_named_sequences(windows)
    warm_s = time.perf_counter() - t1

    assert len(warm_df) == len(cold_df)
    # Conflict detection verification
    conflict_rows = pd.concat(
        [
            cold_df.iloc[:1],
            cold_df.iloc[:1].assign(value=float(cold_df.iloc[0]["value"]) + 999.0 if pd.notna(cold_df.iloc[0]["value"]) else 999.0, score=0.9999),
        ],
        ignore_index=True,
    )
    n_conflicts = len(conflicting_predictions(conflict_rows))
    assert n_conflicts == 2

    # 2. Scalar peptide_properties() vs 1-row DataFrame add_peptide_properties()
    n_bench = 200 if offline_smoke else 1000
    bench_peps = ["".join(rng.choice(aas, size=int(rng.integers(8, 26)))) for _ in range(n_bench)]

    # Verify 100% parity on first 50 peptides across all 18 properties
    batch_df = add_peptide_properties(pd.DataFrame({"peptide": bench_peps[:50]}))
    for i, pep in enumerate(bench_peps[:50]):
        s_props = peptide_properties(pep)
        for k, v in s_props.items():
            dv = batch_df.loc[i, k]
            if isinstance(v, float) and math.isnan(v):
                assert pd.isna(dv)
            elif isinstance(v, bool):
                assert bool(dv) is v
            else:
                assert v == pytest_approx(dv)

    # Time scalar per-peptide (manufacturability = 15 properties)
    t_s0 = time.perf_counter()
    for p in bench_peps:
        peptide_properties(p, groups=["manufacturability"])
    scalar_mfg_s = time.perf_counter() - t_s0

    # Time 1-row DataFrame per-peptide (what Vaxrank had to avoid in vaxrank#360)
    t_df0 = time.perf_counter()
    for p in bench_peps:
        add_peptide_properties(pd.DataFrame({"peptide": [p]}), groups=["manufacturability"])
    df1_mfg_s = time.perf_counter() - t_df0

    # Time batched DataFrame (all N peptides in one call)
    batch_input = pd.DataFrame({"peptide": bench_peps})
    t_b0 = time.perf_counter()
    add_peptide_properties(batch_input, groups=["manufacturability"])
    batch_mfg_s = time.perf_counter() - t_b0

    # Time scalar all 18 properties
    t_all0 = time.perf_counter()
    for p in bench_peps:
        peptide_properties(p)
    scalar_all_s = time.perf_counter() - t_all0

    return {
        "cache": {
            "model": model_label,
            "n_windows": len(windows),
            "n_prediction_rows": len(cold_df),
            "cold_seconds": round(cold_s, 4),
            "warm_seconds": round(warm_s, 4),
            "speedup": round(cold_s / max(warm_s, 1e-6), 2),
            "conflict_rows_caught": n_conflicts,
        },
        "peptide_properties": {
            "n_peptides": n_bench,
            "n_total_properties": 18,
            "n_manufacturability_properties": 15,
            "scalar_mfg_total_ms": round(scalar_mfg_s * 1000.0, 2),
            "scalar_mfg_per_peptide_us": round((scalar_mfg_s / n_bench) * 1e6, 2),
            "single_row_df_mfg_total_ms": round(df1_mfg_s * 1000.0, 2),
            "single_row_df_mfg_per_peptide_us": round((df1_mfg_s / n_bench) * 1e6, 2),
            "batched_df_mfg_total_ms": round(batch_mfg_s * 1000.0, 2),
            "batched_df_mfg_per_peptide_us": round((batch_mfg_s / n_bench) * 1e6, 2),
            "scalar_vs_1row_df_speedup": round(df1_mfg_s / max(scalar_mfg_s, 1e-9), 1),
            "scalar_all18_per_peptide_us": round((scalar_all_s / n_bench) * 1e6, 2),
            "parity_verified_peptides": 50,
        },
    }


def pytest_approx(val: Any, rel: float = 1e-6, abs_tol: float = 1e-9):
    class _Approx:
        def __eq__(self, other: Any) -> bool:
            return math.isclose(float(other), float(val), rel_tol=rel, abs_tol=abs_tol)

    return _Approx()


# ---------------------------------------------------------------------------
# Vector SVG figure generators (5 publication-grade figures)
# ---------------------------------------------------------------------------


def make_fig1_architecture(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fc, ec, title_color="white", body_color="#1E293B"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc, edgecolor=ec, linewidth=1.2,
        )
        ax.add_patch(rect)
        # Header band
        hh = 4.6
        hdr = mpatches.FancyBboxPatch(
            (x, y + h - hh), w, hh, boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=ec, edgecolor=ec, linewidth=0.8,
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center",
                fontsize=8.0, fontweight="bold", color=title_color)
        body = "\n".join(lines)
        ax.text(x + w / 2, y + (h - hh) / 2, body, ha="center", va="center",
                fontsize=7.2, color=body_color, linespacing=1.32)

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.3",
                            color=SLATE, lw=1.3),
        )

    ax.text(50, 48.2, "Topiary — Modular Epitope Prediction, Ranking DSL & Evidence Architecture",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color="#0F172A")

    # Layer 1: Inputs (left column)
    box(1.5, 29, 20.5, 16, "1. Antigen & Pipeline Inputs", [
        "• VCF + varcode 14.7 (cis-MNV,",
        "  germline, noncanonical CDS)",
        "• Tumor RNA BAM (isovar)",
        "• Proteins / FASTA / CTAs",
        "• pVACseq / LENS / Exacto",
    ], "#EFF6FF", NAVY)

    box(1.5, 5, 20.5, 19.5, "2. Reference & Safety", [
        "• mhcgnomes (HLA/H2/DLA)",
        "• SelfProteome.from_oncoref_",
        "  bundle() (12.1M 9-mers)",
        "• Origin roles: exclude /",
        "  review / allow",
        "• MS presentation tiers",
    ], "#ECFDF5", TEAL)

    # Layer 2: Prediction + Cache (middle-left)
    box(27, 24, 21.5, 21, "3. TopiaryPredictor & Cache", [
        "• ProteinFragment schema",
        "• Multi-model mhctools",
        "  (NetMHCpan, MHCflurry,",
        "   WEIRDO, Pepsickle)",
        "• CachedPredictor (flank-",
        "  aware, conflict-checked)",
        "• 18 scalar peptide_properties",
    ], "#F8FAFC", SLATE)

    box(27, 5, 21.5, 14.5, "4. TopiaryResult Table", [
        "• Unified long / wide forms",
        "• Typed TSV/CSV + Metadata",
        "• Binary-exact float replay",
        "• attach_self_evidence()",
    ], "#FFFBEB", AMBER)

    # Layer 3: Declarative DSL (middle-right)
    box(53.5, 14.5, 22, 30.5, "5. Declarative Ranking DSL", [
        "• 19 canonical mhctools.Kind",
        "  accessors (Python & string)",
        "• Scopes: wt.*, self_nearest.*,",
        "  self_mimic.*, shuffled.*",
        "• peptide_view() projection",
        "• Population: OrdinalRank,",
        "  DenseRank, FillMissing",
        "• SelectionPolicy (SHA-256)",
        "• evaluate / replay / compare",
    ], "#EFF6FF", NAVY)

    # Layer 4: Consumers (right column)
    box(80.5, 27.5, 18, 17.5, "6. Downstream & CLI", [
        "• topiary CLI (phasing,",
        "  germline, nearest-self)",
        "• Vaxrank vaccine",
        "  construct engine",
        "• tsamerge / audits",
    ], "#F0FDF4", GREEN)

    box(80.5, 5, 18, 18, "7. Reproducible Outputs", [
        "• Ranked TSV / CSV / HTML",
        "• Self-evidence & role",
        "  audit tables",
        "• Predictor-free replay",
        "  & policy diffing",
    ], "#FEF2F2", CRIMSON)

    # Connecting arrows
    arrow(22.6, 37, 26.4, 36)
    arrow(22.6, 14, 26.4, 13)
    arrow(37.7, 23.4, 37.7, 20.1)
    arrow(49.1, 34, 52.9, 34)
    arrow(49.1, 13, 52.9, 22)
    arrow(76.1, 35, 79.9, 36)
    arrow(76.1, 21, 79.9, 15)

    fig.tight_layout(pad=0.3)
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def make_fig2_multipredictor_multispecies(m1: dict[str, Any], out_path: Path) -> None:
    recs = m1["records"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.1), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: IC50 (nM, log scale) across all 3 species
    labels = [f"{r['name']} ({r['allele'].split('*')[0]})" for r in recs]
    ic50s = [max((r["netmhcpan_affinity"] or {}).get("value") or 50000.0, 1.0) for r in recs]
    colors = [
        NAVY if r["species"] == "human" and r["category"] == "Viral"
        else TEAL if r["species"] == "human" and r["category"] == "Somatic"
        else AMBER if r["species"] == "human" and r["category"] == "CTA"
        else GREEN if r["species"] == "mouse"
        else CRIMSON
        for r in recs
    ]
    y = np.arange(len(labels))
    ax1.barh(y, ic50s, color=colors, height=0.68, edgecolor="none")
    ax1.set_xscale("log")
    ax1.set_xlim(1, 100000)
    ax1.axvline(50, color=GREEN, linestyle="--", lw=0.9, alpha=0.8)
    ax1.axvline(500, color=AMBER, linestyle=":", lw=1.0, alpha=0.9)
    ax1.text(55, len(labels) - 0.6, "50 nM", fontsize=7, color=GREEN)
    ax1.text(550, len(labels) - 0.6, "500 nM", fontsize=7, color=AMBER)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Predicted MHC IC50 (nM, log scale; lower = stronger)")
    ax1.set_title("A. Multi-Species Epitope Affinity (HLA, H2, DLA)")
    legend_handles = [
        mpatches.Patch(color=NAVY, label="Human viral"),
        mpatches.Patch(color=TEAL, label="Human somatic"),
        mpatches.Patch(color=AMBER, label="Human CTA"),
        mpatches.Patch(color=GREEN, label="Mouse (H2)"),
        mpatches.Patch(color=CRIMSON, label="Canine (DLA)"),
    ]
    ax1.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.0)

    # Panel B: Paired mutant vs wild-type IC50 contrast (wt.* DSL scope)
    paired = [r for r in recs if r["wt_peptide"] and r["netmhcpan_affinity"] and r["wt_netmhcpan_affinity"]]
    py = np.arange(len(paired))
    mut_vals = [max(r["netmhcpan_affinity"]["value"], 1.0) for r in paired]
    wt_vals = [max(r["wt_netmhcpan_affinity"]["value"], 1.0) for r in paired]
    plabels = [r["name"] for r in paired]
    h = 0.34
    ax2.barh(py - h / 2, mut_vals, height=h, color=TEAL, label="Mutant (affinity.value)")
    ax2.barh(py + h / 2, wt_vals, height=h, color=MID_GRAY, label="Wild-type (wt.affinity.value)")
    ax2.set_xscale("log")
    ax2.set_xlim(1, 100000)
    ax2.axvline(500, color=AMBER, linestyle=":", lw=1.0)
    ax2.set_yticks(py)
    ax2.set_yticklabels(plabels, fontsize=7.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("IC50 (nM, log scale)")
    ax2.set_title("B. Mutant vs. Wild-Type Contrast (wt.* Scope)")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.2)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def make_fig3_phasing_and_policies(m2: dict[str, Any], m3: dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel A: Cis-MNV ghost 9-mer elimination + noncanonical coding recovery
    mnvs = m2["cis_mnvs"]
    nmd = m2["noncanonical_coding"]
    cats = [m["name"].replace("COLO829 ", "") + "\n(cis-MNV)" for m in mnvs] + ["NMD Complete\nCDS (opt-in)"]
    unphased = [m["unphased_unique_9mers"] for m in mnvs] + [nmd["default_predictions"]]
    phased = [m["phased_unique_9mers"] for m in mnvs] + [nmd["opt_in_predictions"]]
    ghosts = [m["ghost_9mers_eliminated"] for m in mnvs] + [0]

    x = np.arange(len(cats))
    w = 0.27
    ax1.bar(x - w, unphased, width=w, color=MID_GRAY, label="Default / unphased")
    ax1.bar(x, phased, width=w, color=NAVY, label="Phased / opt-in varcode 14.7")
    ax1.bar(x + w, ghosts, width=w, color=CRIMSON, label="Ghost single-SNV 9-mers removed")
    for i in range(len(cats)):
        ax1.text(x[i] - w, unphased[i] + 0.4, str(unphased[i]), ha="center", va="bottom", fontsize=7.5)
        ax1.text(x[i], phased[i] + 0.4, str(phased[i]), ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=NAVY)
        if ghosts[i] > 0:
            ax1.text(x[i] + w, ghosts[i] + 0.4, str(ghosts[i]), ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=CRIMSON)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=7.8)
    ax1.set_ylabel("Unique mutant 9-mers / predictions")
    ax1.set_ylim(0, max(unphased + phased + ghosts) * 1.28 + 2)
    ax1.set_title("A. Cis-MNV Collapse & Noncanonical CDS")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.0)

    # Panel B: Rank bump chart across 3 SelectionPolicies
    pols = m3["policies"]
    all_peps = pols[0]["ranked_peptides"]
    pol_names = ["1. Affinity\nonly", "2. Presentation\nweighted", "3. Multi-modal\n+ Mfg gate"]
    px = np.arange(len(pols))
    palette = [NAVY, TEAL, AMBER, GREEN, CRIMSON, "#7C3AED", "#0284C7"]
    for idx, pep in enumerate(all_peps):
        ranks = []
        for pol in pols:
            if pep in pol["ranked_peptides"]:
                ranks.append(pol["ranked_peptides"].index(pep) + 1)
            else:
                ranks.append(np.nan)
        color = palette[idx % len(palette)]
        ax2.plot(px, ranks, marker="o", lw=1.8, markersize=5.5, color=color)
        if not np.isnan(ranks[0]):
            ax2.text(px[0] - 0.08, ranks[0], pep, ha="right", va="center", fontsize=7.0, color=color, fontweight="bold")
        if not np.isnan(ranks[-1]):
            ax2.text(px[-1] + 0.08, ranks[-1], f"#{int(ranks[-1])} {pep}", ha="left", va="center", fontsize=7.0, color=color, fontweight="bold")
        else:
            ax2.text(px[1] + 0.12, ranks[1], f"{pep} (filtered)", ha="left", va="center", fontsize=6.8, color=CRIMSON, style="italic")

    ax2.set_xticks(px)
    ax2.set_xticklabels(pol_names, fontsize=7.8)
    ax2.set_xlim(-0.75, 2.95)
    ax2.set_ylim(len(all_peps) + 0.6, 0.4)
    ax2.set_yticks(range(1, len(all_peps) + 1))
    ax2.set_ylabel("Candidate Rank (1 = top)")
    ax2.set_title("B. SelectionPolicy Rank Shifts (Same Evidence)")

    fig.tight_layout(w_pad=1.5)
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def make_fig4_oncoref_self_proteome(m4: dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.9), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: In-scope match counts across the 3 role policies on the real OncoRef bundle
    prec = m4["policy_results"]["precautionary_default"]
    strict = m4["policy_results"]["strict_unsafe_only"]
    full = m4["policy_results"]["central_tolerance_all"]

    labels = [f"{r['label']} ({r['category']})" for r in prec]
    y = np.arange(len(labels))
    h = 0.25
    v_strict = [r["n_in_scope"] for r in strict]
    v_prec = [r["n_in_scope"] for r in prec]
    v_full = [r["n_in_scope"] for r in full]

    ax1.barh(y - h, v_strict, height=h, color=CRIMSON, label="Strict Unsafe-only (exclude)")
    ax1.barh(y, v_prec, height=h, color=AMBER, label="Default precautionary (exclude + review)")
    ax1.barh(y + h, v_full, height=h, color=NAVY, label="Central-tolerance (exclude + review + allow)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.3)
    ax1.invert_yaxis()
    ax1.set_xlabel("In-scope self origin matches (exact 9-mer)")
    ax1.set_title(f"A. OncoRef Role Policies ({m4['n_unique_9mers']:,} 9-mers)")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=6.8)

    # Panel B: Attached MS presentation-tier & role DSL flags
    tiers = m4["presentation_tiers"]
    tier_labels = [
        "Zero in-scope\nself matches",
        "Review role\n(PRAME paralog)",
        "Unsafe role\n(vital organ)",
        "Predicted MS\nsame-allele",
        "Confirmed MS\nsame-allele",
    ]
    tier_counts = [
        len(tiers["zero_in_scope_matches"]),
        len(tiers["review_role_flagged"]),
        len(tiers["unsafe_role_flagged"]),
        len(tiers["predicted_same_allele_ms"]),
        len(tiers["confirmed_same_allele_ms"]),
    ]
    tier_colors = [GREEN, AMBER, CRIMSON, "#0284C7", NAVY]
    ty = np.arange(len(tier_labels))
    ax2.barh(ty, tier_counts, color=tier_colors, height=0.58)
    for i, c in enumerate(tier_counts):
        ax2.text(c + 0.08, ty[i], str(c), va="center", ha="left", fontsize=8.0, fontweight="bold")
    ax2.set_yticks(ty)
    ax2.set_yticklabels(tier_labels, fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(tier_counts) + 1.2)
    ax2.set_xlabel("Candidates matched by DSL filter (n = 6 panel)")
    ax2.set_title("B. Attached Self-Evidence DSL Stratification")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def make_fig5_cache_and_scalar_perf(m5: dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))

    # Panel A: Cold vs warm CachedPredictor scan wall-clock time
    c = m5["cache"]
    bars = ["Cold inference\n(" + c["model"] + ")", "Warm cache\n(CachedPredictor)"]
    times_ms = [c["cold_seconds"] * 1000.0, c["warm_seconds"] * 1000.0]
    ax1.bar([0, 1], times_ms, width=0.48, color=[SLATE, TEAL])
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(bars, fontsize=8.0)
    ax1.set_ylabel("Wall-clock time (ms)")
    ax1.set_ylim(0, max(times_ms) * 1.25 + 1)
    for i, t in enumerate(times_ms):
        ax1.text(i, t + max(times_ms) * 0.03, f"{t:.1f} ms", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.text(
        0.5,
        max(times_ms) * 0.82,
        f"{c['speedup']:.1f}× speedup\n({c['n_prediction_rows']:,} rows)",
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color=TEAL,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor=TEAL, lw=0.9),
    )
    ax1.set_title("A. Context-Aware CachedPredictor Scan")

    # Panel B: Scalar peptide_properties() vs 1-row DataFrame vs Batched DataFrame
    pp = m5["peptide_properties"]
    plabels = ["1-row DataFrame\n(per peptide)", "Batched DataFrame\n(vectorized)", "Scalar peptide_\nproperties()"]
    us_vals = [
        pp["single_row_df_mfg_per_peptide_us"],
        pp["batched_df_mfg_per_peptide_us"],
        pp["scalar_mfg_per_peptide_us"],
    ]
    pcolors = [CRIMSON, AMBER, NAVY]
    ax2.bar([0, 1, 2], us_vals, width=0.50, color=pcolors)
    ax2.set_yscale("log")
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(plabels, fontsize=7.6)
    ax2.set_ylabel("Latency per peptide (µs, log scale)")
    ax2.set_ylim(max(min(us_vals) * 0.4, 0.5), max(us_vals) * 4.0)
    for i, u in enumerate(us_vals):
        ax2.text(i, u * 1.18, f"{u:.1f} µs", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.text(
        1.55,
        max(us_vals) * 0.9,
        f"{pp['scalar_vs_1row_df_speedup']:.0f}× faster\nthan 1-row DF",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor=NAVY, lw=0.9),
    )
    ax2.set_title("B. Manufacturability Properties (15 metrics)")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Topiary technical-report benchmarks and generate SVG figures.")
    parser.add_argument("--offline-smoke", action="store_true", help="Fast CI smoke run with synthetic predictors/bundle.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for benchmark_results.json (and figures in smoke mode).")
    parser.add_argument("--figures-dir", type=Path, default=None, help="Directory for vector SVG figures.")
    args = parser.parse_args()

    out_dir = args.output_dir or DEFAULT_OUTPUT_DIR
    fig_dir = args.figures_dir or (out_dir / "figures" if args.output_dir else DEFAULT_FIG_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    _configure_matplotlib()

    print(f"[topiary benchmarks] version={topiary.__version__} offline_smoke={args.offline_smoke}")
    m1 = run_module_1_multipredictor_multispecies(args.offline_smoke)
    print("  [1/5] Multi-predictor & multi-species scoring complete")
    m2 = run_module_2_variants_phasing_and_varcode147(args.offline_smoke)
    print("  [2/5] Variant phasing & varcode 14.7 complete")
    m3 = run_module_3_pipelines_policies_and_io()
    print("  [3/5] Cross-pipeline unification, policies & IO complete")
    m4 = run_module_4_oncoref_self_proteome(args.offline_smoke)
    print("  [4/5] Offline OncoRef SelfProteome & presentation tiers complete")
    m5 = run_module_5_cache_and_scalar_perf(args.offline_smoke)
    print("  [5/5] CachedPredictor & scalar peptide_properties perf complete")

    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "offline_smoke": args.offline_smoke,
        "versions": {
            pkg: _pkg_version(pkg)
            for pkg in (
                "topiary",
                "mhctools",
                "mhcflurry",
                "mhcgnomes",
                "varcode",
                "isovar",
                "oncoref",
                "weirdo",
                "pirlygenes",
                "pyensembl",
                "osteosarc",
                "pandas",
                "numpy",
            )
        },
        "module_1_multipredictor_multispecies": m1,
        "module_2_variants_phasing_varcode147": m2,
        "module_3_pipelines_policies_io": m3,
        "module_4_oncoref_self_proteome": m4,
        "module_5_cache_and_scalar_perf": m5,
    }

    json_path = out_dir / "benchmark_results.json"
    json_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    make_fig1_architecture(fig_dir / "fig1_topiary_architecture.svg")
    make_fig2_multipredictor_multispecies(m1, fig_dir / "fig2_multipredictor_multispecies.svg")
    make_fig3_phasing_and_policies(m2, m3, fig_dir / "fig3_phasing_and_policies.svg")
    make_fig4_oncoref_self_proteome(m4, fig_dir / "fig4_oncoref_self_proteome.svg")
    make_fig5_cache_and_scalar_perf(m5, fig_dir / "fig5_cache_and_scalar_perf.svg")

    print(f"Wrote {json_path} and 5 vector SVG figures in {fig_dir}")


if __name__ == "__main__":
    main()
