#!/usr/bin/env python3
"""Reproducible benchmark suite and vector SVG figure generator for the
Topiary Living Technical Report and bioRxiv Snapshot Preprint.

Runs five reproducible evaluation modules on Topiary:

1. Multi-predictor & multi-species immunogenicity scoring (MHCflurry +
   NetMHCpan + WEIRDO foreignness) across human (HLA), mouse (H2), and
   canine (DLA) viral, somatic neoepitope (with paired WT contrast), and
   CTA targets, verifying Python vs string DSL parity.
2. Variant consequence modeling, cis-MNV collapse (COLO829 PTBP3 and KATNA1
   via Varcode collapse_cis=True), somatic driver hotspots, and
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
            "font.size": 8.8,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.titlecolor": "#0F172A",
            "axes.labelsize": 8.8,
            "axes.labelcolor": "#334155",
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "xtick.color": "#475569",
            "ytick.color": "#1E293B",
            "legend.fontsize": 8.0,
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
            from mhctools import WEIRDO

            wp = WEIRDO()
            wdf = TopiaryPredictor(models=[wp], only_novel_epitopes=False).predict_from_named_peptides(
                {name: pep for name, _, _, pep, _ in human_cases}
            )
            for row in wdf.itertuples():
                if row.kind == Kind.foreignness:
                    weirdo_scores[str(row.peptide)] = float(row.score)
            if weirdo_scores:
                predictor_labels.append("WEIRDO")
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
            frags = fragments_from_variants(VariantCollection([var]), padding_around_mutation=11)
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
            unphased_frags = fragments_from_variants(vc, padding_around_mutation=11)
            phased_frags = fragments_from_variants(vc, padding_around_mutation=11, phase_resolver=_AllCisResolver())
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
    mhcflurry_ver = _pkg_version("mhcflurry") or "2.5.45"
    weirdo_ver = _pkg_version("weirdo") or "2.9.7"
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
                "predictor_version": mhcflurry_ver,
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
                "predictor_version": mhcflurry_ver,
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
                "predictor_version": weirdo_ver,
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
# Independent single-panel vector SVG figure generators (6 figures)
# ---------------------------------------------------------------------------


def make_fig1_workflow(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 3.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 32)
    ax.axis("off")

    def card(x, y, w, h, step, title, lines, accent):
        # Clean flat white card with thin border and subtle top accent rule
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
            facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=0.9,
        )
        ax.add_patch(rect)
        ax.plot([x + 0.3, x + w - 0.3], [y + h + 0.15, y + h + 0.15],
                color=accent, lw=2.8, solid_capstyle="butt")
        ax.text(x + 1.3, y + h - 2.6, f"{step}  {title}", ha="left", va="center",
                fontsize=8.8, fontweight="bold", color="#0F172A")
        ax.plot([x + 1.2, x + w - 1.2], [y + h - 4.7, y + h - 4.7],
                color="#E2E8F0", lw=0.7)
        body = "\n".join(lines)
        ax.text(x + 1.3, y + (h - 5.4) / 2, body, ha="left", va="center",
                fontsize=7.6, color="#334155", linespacing=1.48)

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.28",
                            color="#64748B", lw=1.2),
        )

    y0, h0, w0 = 2.0, 26.5, 21.2
    card(1.0, y0, w0, h0, "1.", "Inputs", [
        "Somatic variants (VCF/MAF)",
        "Tumor RNA assemblies",
        "Protein or peptide FASTA",
        "External reports:",
        "  pVACseq, LENS, Exacto",
    ], NAVY)

    card(26.5, y0, w0, h0, "2.", "Predict", [
        "Translate variants into",
        "  candidate peptides",
        "Normalize MHC alleles",
        "  (human, mouse, dog)",
        "Score binding, presentation,",
        "  processing & foreignness",
    ], SLATE)

    card(52.0, y0, w0, h0, "3.", "Annotate & rank", [
        "Match against reference",
        "  self-proteome roles",
        "Compute peptide properties",
        "Filter & rank with Python",
        "  or string expressions",
    ], TEAL)

    card(77.5, y0, w0, h0, "4.", "Outputs", [
        "Ranked DataFrames and",
        "  TSV, CSV, HTML tables",
        "Re-rank saved tables without",
        "  re-running predictors",
        "CLI, Python API & Vaxrank",
    ], GREEN)

    ym = y0 + h0 / 2
    arrow(22.8, ym, 25.9, ym)
    arrow(48.3, ym, 51.4, ym)
    arrow(73.8, ym, 76.9, ym)

    fig.tight_layout(pad=0.15)
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def make_fig2_species_affinity(m1: dict[str, Any], out_path: Path) -> None:
    """Single-panel affinity plot: vertical grouping = species, color = antigen source."""
    recs = m1["records"]
    species_order = [
        ("human", "Human (HLA)"),
        ("mouse", "Mouse (H2)"),
        ("dog", "Dog (DLA)"),
    ]
    source_colors = {
        "Viral": NAVY,
        "Model": NAVY,
        "Viral/Model": NAVY,
        "Somatic": TEAL,
        "CTA": AMBER,
    }

    def _clean_name(r: dict[str, Any]) -> str:
        name = r["name"].replace(" (A11)", "").replace(" (C08)", "")
        return f"{name}  ({r['allele']})"

    # Build y positions with clear gaps between species groups
    rows: list[tuple[float, dict[str, Any]]] = []
    group_spans: list[tuple[str, float, float]] = []
    divider_ys: list[float] = []
    y_cursor = 0.0
    for g_idx, (sp_key, sp_label) in enumerate(species_order):
        sp_recs = [r for r in recs if r["species"] == sp_key]
        if not sp_recs:
            continue
        if g_idx > 0:
            divider_ys.append(y_cursor - 0.15)
            y_cursor += 0.7
        start_y = y_cursor
        for r in sp_recs:
            rows.append((y_cursor, r))
            y_cursor += 1.0
        group_spans.append((sp_label, start_y, y_cursor - 1.0))

    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    ax.grid(axis="x", which="major", color="#F1F5F9", lw=0.8, zorder=0)
    ax.set_axisbelow(True)

    for y_pos, r in rows:
        ic50 = max((r["netmhcpan_affinity"] or {}).get("value") or 50000.0, 1.0)
        color = source_colors.get(r["category"], SLATE)
        ax.barh(y_pos, ic50, height=0.62, color=color, edgecolor="none", zorder=3)
        lbl = f"{ic50:,.0f} nM" if ic50 >= 100 else f"{ic50:.1f} nM"
        ax.text(ic50 * 1.18, y_pos, lbl, va="center", ha="left", fontsize=7.4, color="#334155")

    for dy in divider_ys:
        ax.axhline(dy, color="#E2E8F0", lw=0.9, zorder=1)

    ax.axvline(50, color=GREEN, linestyle="--", lw=0.9, alpha=0.75, zorder=2)
    ax.axvline(500, color=AMBER, linestyle=":", lw=1.0, alpha=0.85, zorder=2)

    ax.set_xscale("log")
    ax.set_xlim(1, 220000)
    y_max = rows[-1][0] + 0.7
    ax.set_ylim(y_max, -1.15)
    ax.text(50, -0.72, "50 nM", fontsize=7.3, color=GREEN, ha="center", va="bottom")
    ax.text(500, -0.72, "500 nM", fontsize=7.3, color=AMBER, ha="center", va="bottom")

    # Right-side species group brackets / labels (species != color!)
    for sp_label, y_start, y_end in group_spans:
        y_mid = (y_start + y_end) / 2.0
        ax.plot([130000, 130000], [y_start - 0.25, y_end + 0.25], color="#94A3B8", lw=1.1, clip_on=False)
        ax.text(145000, y_mid, sp_label, va="center", ha="left", fontsize=8.0, fontweight="bold", color="#334155")

    ax.set_yticks([y for y, _ in rows])
    ax.set_yticklabels([_clean_name(r) for _, r in rows], fontsize=7.9)
    ax.set_xlabel("Predicted NetMHCpan 4.2c IC50 (nM, log scale; lower = stronger binding)")
    ax.set_title("Predicted MHC binding affinity by species and antigen source", pad=26, loc="left")

    legend_handles = [
        mpatches.Patch(color=NAVY, label="Viral / model antigen"),
        mpatches.Patch(color=TEAL, label="Somatic mutation"),
        mpatches.Patch(color=AMBER, label="Cancer-testis antigen (CTA)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.005),
        ncol=3,
        frameon=False,
        fontsize=8.0,
        columnspacing=1.4,
    )

    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def make_fig3_mutant_vs_wt(m1: dict[str, Any], out_path: Path) -> None:
    """Single-panel dumbbell plot comparing mutant vs wild-type IC50 across somatic epitopes."""
    paired = [
        r for r in m1["records"]
        if r["wt_peptide"] and r["netmhcpan_affinity"] and r["wt_netmhcpan_affinity"]
    ]
    species_order = [
        ("human", "Human"),
        ("mouse", "Mouse"),
        ("dog", "Dog"),
    ]

    rows: list[tuple[float, dict[str, Any]]] = []
    group_spans: list[tuple[str, float, float]] = []
    divider_ys: list[float] = []
    y_cursor = 0.0
    for g_idx, (sp_key, sp_label) in enumerate(species_order):
        sp_recs = [r for r in paired if r["species"] == sp_key]
        if not sp_recs:
            continue
        if g_idx > 0:
            divider_ys.append(y_cursor - 0.15)
            y_cursor += 0.65
        start_y = y_cursor
        for r in sp_recs:
            rows.append((y_cursor, r))
            y_cursor += 1.0
        group_spans.append((sp_label, start_y, y_cursor - 1.0))

    fig, ax = plt.subplots(figsize=(8.2, 4.1))
    ax.grid(axis="x", which="major", color="#F1F5F9", lw=0.8, zorder=0)
    ax.set_axisbelow(True)

    for dy in divider_ys:
        ax.axhline(dy, color="#E2E8F0", lw=0.9, zorder=1)

    for y_pos, r in rows:
        mut = max(r["netmhcpan_affinity"]["value"], 1.0)
        wt_v = max(r["wt_netmhcpan_affinity"]["value"], 1.0)
        gain = wt_v / mut
        stronger_mut = gain >= 1.5
        seg_color = TEAL if stronger_mut else "#94A3B8"
        ax.plot([wt_v, mut], [y_pos, y_pos], color=seg_color, lw=2.0, zorder=2)
        ax.scatter([wt_v], [y_pos], s=48, facecolor="white", edgecolor="#64748B", lw=1.4, zorder=3)
        ax.scatter([mut], [y_pos], s=54, facecolor=seg_color, edgecolor=seg_color, lw=1.0, zorder=4)
        right_x = max(mut, wt_v)
        if gain >= 1.5:
            ax.text(
                right_x * 1.25, y_pos, f"{gain:.2f}× tighter mutant",
                va="center", ha="left", fontsize=7.6, fontweight="bold", color=TEAL,
            )
        else:
            ax.text(
                right_x * 1.25, y_pos, f"{gain:.2f}×",
                va="center", ha="left", fontsize=7.4, color="#64748B",
            )

    ax.axvline(500, color=AMBER, linestyle=":", lw=1.0, alpha=0.85, zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(10, 900000)
    ax.set_ylim(rows[-1][0] + 0.7, -0.95)
    ax.text(500, -0.62, "500 nM", fontsize=7.3, color=AMBER, ha="center", va="bottom")

    for sp_label, y_start, y_end in group_spans:
        y_mid = (y_start + y_end) / 2.0
        ax.plot([600000, 600000], [y_start - 0.22, y_end + 0.22], color="#94A3B8", lw=1.1)
        ax.text(680000, y_mid, sp_label, va="center", ha="left", fontsize=8.0, fontweight="bold", color="#334155")

    def _clean_pair_label(r: dict[str, Any]) -> str:
        name = r["name"].replace(" (A11)", "").replace(" (C08)", "")
        return f"{name}  ({r['allele']})"

    ax.set_yticks([y for y, _ in rows])
    ax.set_yticklabels([_clean_pair_label(r) for _, r in rows], fontsize=7.9)
    ax.set_xlabel("Predicted NetMHCpan 4.2c IC50 (nM, log scale; lower = stronger binding)")
    ax.set_title("Mutant vs. wild-type MHC binding affinity", pad=26, loc="left")

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=TEAL, markersize=7, label="Mutant (binds tighter than WT)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#94A3B8", markersize=7, label="Mutant (similar/weaker than WT)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#64748B", markeredgewidth=1.4, markersize=7, label="Wild-type"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.005),
        ncol=3,
        frameon=False,
        fontsize=7.6,
        columnspacing=1.1,
    )

    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def make_fig4_cis_mnv_phasing(m2: dict[str, Any], out_path: Path) -> None:
    """Single-panel horizontal stacked bar chart for COLO829 cis-MNV phasing."""
    mnvs = m2["cis_mnvs"]
    fig, ax = plt.subplots(figsize=(7.8, 3.2))
    ax.grid(axis="x", color="#F1F5F9", lw=0.8, zorder=0)
    ax.set_axisbelow(True)

    y_positions = []
    y_labels = []
    y_cursor = 0.0
    for idx, m in enumerate(mnvs):
        gene = m["name"].replace("COLO829 ", "")
        unphased_effs = " + ".join(m.get("unphased_effects", []))
        phased_effs = ", ".join(m.get("phased_effects", []))
        unphased_tot = m["unphased_unique_9mers"]
        ghosts = m["ghost_9mers_eliminated"]
        real_in_unphased = max(unphased_tot - ghosts, 0)
        phased_tot = m["phased_unique_9mers"]

        if idx > 0:
            ax.axhline(y_cursor - 0.1, color="#E2E8F0", lw=0.9)
            y_cursor += 0.6

        # Unphased bar
        ax.barh(y_cursor, real_in_unphased, height=0.55, color=SLATE, zorder=3,
                label="Shared with phased sequence" if idx == 0 else None)
        ax.barh(y_cursor, ghosts, left=real_in_unphased, height=0.55, color=CRIMSON, zorder=3,
                label="Ghost single-SNV 9-mers (absent from tumor)" if idx == 0 else None)
        ax.text(unphased_tot + 0.4, y_cursor, f"{unphased_tot} 9-mers ({ghosts} ghost)  [{unphased_effs}]",
                va="center", ha="left", fontsize=7.6, color=CRIMSON, fontweight="bold")
        y_positions.append(y_cursor)
        y_labels.append(f"{gene}  unphased")
        y_cursor += 0.9

        # Phased bar
        ax.barh(y_cursor, phased_tot, height=0.55, color=NAVY, zorder=3,
                label="Phased joint haplotype (collapse_cis=True)" if idx == 0 else None)
        ax.text(phased_tot + 0.4, y_cursor, f"{phased_tot} 9-mers (0 ghost)  [{phased_effs}]",
                va="center", ha="left", fontsize=7.6, color=NAVY, fontweight="bold")
        y_positions.append(y_cursor)
        y_labels.append(f"{gene}  phased")
        y_cursor += 1.0

    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 32)
    ax.set_xlabel("Unique mutant 9-mers generated")
    ax.set_title("Eliminating ghost peptides by phasing cis dinucleotide variants (COLO829)", pad=40, loc="left")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=2,
        frameon=False,
        fontsize=7.6,
        columnspacing=1.2,
    )

    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def make_fig5_ranking_policies(m3: dict[str, Any], out_path: Path) -> None:
    """Single-panel spacious bump chart for candidate rank shifts across scoring rules."""
    pols = m3["policies"]
    all_peps = pols[0]["ranked_peptides"]
    pol_names = [
        "1. Affinity only",
        "2. Presentation + affinity",
        "3. Presentation + foreignness\n+ synthesis checks",
    ]
    pep_context = {
        "NLTHVLYPV": "PRAME 435",
        "CYCWEAKCP": "decoy",
        "SLLMWITQC": "CTAG1B 157",
        "GILGFVFTL": "Flu M1",
        "RAHYNIVTF": "HPV16 E7",
        "EMKEKFKKI": "ARHGAP5 T437I",
        "VVGADGVGK": "KRAS G12D",
    }

    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    px = np.arange(len(pols))
    palette = [NAVY, CRIMSON, AMBER, GREEN, "#7C3AED", TEAL, "#0284C7"]

    for x_tick in px:
        ax.axvline(x_tick, color="#F1F5F9", lw=1.2, zorder=0)

    for idx, pep in enumerate(all_peps):
        ranks = [
            pol["ranked_peptides"].index(pep) + 1 if pep in pol["ranked_peptides"] else np.nan
            for pol in pols
        ]
        color = palette[idx % len(palette)]
        ax.plot(px, ranks, marker="o", lw=2.0, markersize=6.2, color=color, zorder=3)
        ctx = pep_context.get(pep, "")
        left_lbl = f"{pep} ({ctx})" if ctx else pep
        right_lbl = f"#{int(ranks[-1])}  {pep}" + (" (ineligible)" if pep == "CYCWEAKCP" else "")
        ax.text(px[0] - 0.08, ranks[0], left_lbl, ha="right", va="center", fontsize=7.8, color=color, fontweight="bold")
        ax.text(px[-1] + 0.08, ranks[-1], right_lbl, ha="left", va="center", fontsize=7.8, color=color, fontweight="bold")

    ax.set_xticks(px)
    ax.set_xticklabels(pol_names, fontsize=8.3)
    ax.set_xlim(-1.25, 2.98)
    ax.set_ylim(len(all_peps) + 0.55, 0.45)
    ax.set_yticks(range(1, len(all_peps) + 1))
    ax.set_ylabel("Rank (1 = top)")
    ax.set_title("Candidate rank changes under three scoring policies on the same table", pad=14, loc="left")

    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)


def make_fig6_oncoref_self_proteome(m4: dict[str, Any], out_path: Path) -> None:
    """Single-panel human OncoRef proteome match counts grouped by epitope category."""
    prec = m4["policy_results"]["precautionary_default"]
    strict = m4["policy_results"]["strict_unsafe_only"]
    full = m4["policy_results"]["central_tolerance_all"]

    # Group cleanly by category with dividers
    cat_order = [
        ("Viral", "Viral"),
        ("Somatic", "Somatic"),
        ("CTA", "CTA"),
        ("Unsafe self", "Unsafe normal tissue"),
    ]
    rows: list[tuple[float, int]] = []
    divider_ys: list[float] = []
    y_cursor = 0.0
    for c_idx, (cat_key, _) in enumerate(cat_order):
        idxs = [i for i, r in enumerate(prec) if r["category"] == cat_key]
        if not idxs:
            continue
        if c_idx > 0:
            divider_ys.append(y_cursor - 0.15)
            y_cursor += 0.55
        for i in idxs:
            rows.append((y_cursor, i))
            y_cursor += 1.0

    fig, ax = plt.subplots(figsize=(8.4, 4.7))
    ax.grid(axis="x", color="#F1F5F9", lw=0.8, zorder=0)
    ax.set_axisbelow(True)

    for dy in divider_ys:
        ax.axhline(dy, color="#E2E8F0", lw=0.9, zorder=1)

    h = 0.24
    for idx_pos, (y_pos, i) in enumerate(rows):
        v_s = strict[i]["n_in_scope"]
        v_p = prec[i]["n_in_scope"]
        v_f = full[i]["n_in_scope"]
        ax.barh(y_pos - h, v_s, height=h, color=CRIMSON, zorder=3,
                label="Unsafe only (exclude)" if idx_pos == 0 else None)
        ax.barh(y_pos, v_p, height=h, color=AMBER, zorder=3,
                label="Precautionary (exclude + review)" if idx_pos == 0 else None)
        ax.barh(y_pos + h, v_f, height=h, color=NAVY, zorder=3,
                label="All human proteins (exclude + review + allow)" if idx_pos == 0 else None)

        if "PRAME" in prec[i]["label"] and v_p > 0:
            ax.text(
                max(v_f, v_p) + 1.0, y_pos,
                f"{v_p} review hits (paralog ENSG00000275013) + {v_f - v_p} allow (PRAME)",
                va="center", ha="left", fontsize=7.6, color=AMBER, fontweight="bold",
            )
        elif v_f == 0:
            ax.text(0.7, y_pos, "0", va="center", ha="left", fontsize=7.4, color="#94A3B8")

    ax.set_yticks([y for y, _ in rows])
    ax.set_yticklabels([f"{prec[i]['label']}  ({prec[i]['category']})" for _, i in rows], fontsize=8.0)
    ax.invert_yaxis()
    max_val = max([r["n_in_scope"] for r in full] + [10])
    ax.set_xlim(0, max_val * 1.15)
    ax.set_xlabel("Matching protein origins in the human OncoRef bundle (exact 9-mer)")
    ax.set_title(f"Human proteome matches by OncoRef safety role ({m4['n_unique_9mers']:,} unique 9-mers)", pad=26, loc="left")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.005),
        ncol=3,
        frameon=False,
        fontsize=7.6,
        columnspacing=1.1,
    )

    fig.tight_layout()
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
    print("  [2/5] Variant phasing & noncanonical coding complete")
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
                "orfdata",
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

    make_fig1_workflow(fig_dir / "fig1_workflow.svg")
    make_fig2_species_affinity(m1, fig_dir / "fig2_species_affinity.svg")
    make_fig3_mutant_vs_wt(m1, fig_dir / "fig3_mutant_vs_wt.svg")
    make_fig4_cis_mnv_phasing(m2, fig_dir / "fig4_cis_mnv_phasing.svg")
    make_fig5_ranking_policies(m3, fig_dir / "fig5_ranking_policies.svg")
    make_fig6_oncoref_self_proteome(m4, fig_dir / "fig6_oncoref_self_proteome.svg")

    print(f"Wrote {json_path} and 6 single-panel vector SVG figures in {fig_dir}")


if __name__ == "__main__":
    main()
