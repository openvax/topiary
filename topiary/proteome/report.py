"""Proteome-wide epitope prediction scientific diagnostic report generator (#979).

Analyzes a ``topiary predict-proteome`` :class:`~topiary.proteome.ProteomeArchive`
directory or any flat Parquet/TSV/CSV proteome prediction table (for example
materialized Topiary tables or ``tsamerge`` unified Ensembl archives) in either:

- **Mass-spectrometry validated mode** (when an immunopeptidomics detection
  column such as ``hitlist_ms_observed``, ``is_ms_bioworks_astral``,
  ``is_ms_biognosys``, or ``is_ms_hit`` is present or supplied via ``ms_col``),
- **Prediction-only mode** (when no MS ground-truth column is available).

Outputs written to ``output_dir``:

1. ``proteome_report.pdf`` — multi-page publication-clean summary PDF
   embedding every figure, functional MHC LOH audit table, tryptic carryover
   QC, prevalence-matched predictor scoreboard, physicochemical bias audit,
   and top-20 ranked candidate preview.
2. ``figures/*.png`` — independent 300-DPI single-panel PNG figures suitable
   for slides, technical reports, or manuscripts.
3. ``proteome_report_summary.json`` — complete machine-readable summary of all
   computed metrics and artifact paths.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import importlib
import logging
from pathlib import Path
import re
from typing import Any
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

from ..alleles import (
    allele_gene_name,
    allele_species_prefix,
    canonical_allele_name,
    derive_mhc_gene,
    derive_mhc_species,
)
from .archive import ProteomeArchive, write_json_atomic
from .corpus import contexts_need_flank_reconstruction, reconstruct_context_flanks
from .qc import (
    AlleleDepletionRecord,
    TrypticQcSummary,
    audit_allele_depletion,
    audit_tryptic_contamination,
    mask_loh_alleles,
    normalize_excluded_alleles,
)

logger = logging.getLogger(__name__)

KYTE_DOOLITTLE: dict[str, float] = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

# Known predictor column mappings:
# (canonical_id, display_name, rank_candidates, allele_candidates, score_candidates, is_ba)
KNOWN_PREDICTOR_SPECS: tuple[
    tuple[str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...], bool], ...
] = (
    (
        "mhcflurry_pres",
        "MHCflurry Flanked",
        ("mhcflurry_pres_pr", "mf_flank_pres_pct"),
        ("mhcflurry_best_allele", "mf_flank_best_allele"),
        ("mhcflurry_pres", "mf_flank_pres"),
        False,
    ),
    (
        "mhcflurry_pres_no_flank",
        "MHCflurry No-Flank",
        ("mhcflurry_pres_no_flank_pr", "mhcflurry_pres_pr_no_flank", "mf_noflank_pres_pct", "mf_pres_pct"),
        ("mhcflurry_best_allele_no_flank", "mf_noflank_best_allele", "mf_pres_best_allele"),
        ("mhcflurry_pres_no_flank", "mf_noflank_pres", "mf_pres"),
        False,
    ),
    (
        "mhcprime",
        "MHCPrime",
        ("mhcprime_pr", "mhcprime_pct"),
        ("mhcprime_best_allele",),
        ("mhcprime_score",),
        False,
    ),
    (
        "hlapollo",
        "HLApollo",
        ("hlapollo_per_allele_pr", "hlapollo_global_pr", "hlapollo_pr", "hlapollo_global_pct", "hlapollo_per_allele_pct"),
        ("hlapollo_best_allele", "hlapollo_global_best_allele"),
        ("hlapollo_logit",),
        False,
    ),
    (
        "netmhcpan_el",
        "NetMHCpan EL",
        ("netmhcpan_el_pr", "netmhcpan42_el_pr", "nmp42_el_pct"),
        ("netmhcpan_best_allele", "netmhcpan_el_best_allele", "nmp42_el_best_allele"),
        ("netmhcpan_el", "nmp42_el", "nmp42_el_score"),
        False,
    ),
    (
        "bigmhc_el",
        "BigMHC EL",
        ("bigmhc_el_pr", "bigmhc_el_pct"),
        ("bigmhc_el_best_allele", "bigmhc_best_allele"),
        ("bigmhc_el",),
        False,
    ),
    (
        "caphla_el",
        "CapHLA EL",
        ("caphla_el_pr", "caphla_el_pct"),
        ("caphla_el_best_allele", "caphla_best_allele"),
        ("caphla_el",),
        False,
    ),
    (
        "netmhcpan_ba",
        "NetMHCpan BA",
        ("netmhcpan_ba_pr", "netmhcpan42_ba_pr", "nmp42_ba_pct"),
        ("netmhcpan_ba_best_allele", "nmp42_ba_best_allele", "netmhcpan_best_allele"),
        ("netmhcpan_ba", "nmp42_ba_nm"),
        True,
    ),
    (
        "mhcflurry_ba",
        "MHCflurry BA",
        ("mhcflurry_ba_pr", "mf_flank_aff_pct", "mf_aff_pct"),
        ("mhcflurry_ba_best_allele", "mf_flank_best_allele", "mf_aff_best_allele"),
        ("mhcflurry_ba", "mf_flank_aff_nm", "mf_aff_nm"),
        True,
    ),
)

# Archive pmhc/<predictor>/ mappings -> canonical report predictor columns
_ARCHIVE_PREDICTOR_MAPPINGS: tuple[
    tuple[str, tuple[str, ...], str, str, str, str], ...
] = (
    # (archive_name_prefix, (rank_col, score_col), out_rank, out_score, out_allele, kind_tag)
    ("mhcflurry", ("mhcflurry_pres_pr", "mhcflurry_pres"), "mhcflurry_pres_pr", "mhcflurry_pres", "mhcflurry_best_allele", "el"),
    ("mhcflurry", ("mhcflurry_ba_pr", "mhcflurry_ba"), "mhcflurry_ba_pr", "mhcflurry_ba", "mhcflurry_ba_best_allele", "ba"),
    ("mhcflurry-no-flank", ("mhcflurry_pres_no_flank_pr", "mhcflurry_pres_no_flank"), "mhcflurry_pres_no_flank_pr", "mhcflurry_pres_no_flank", "mhcflurry_best_allele_no_flank", "el"),
    ("mhcprime", ("mhcprime_pr", "mhcprime_score"), "mhcprime_pr", "mhcprime_score", "mhcprime_best_allele", "el"),
    ("hlapollo", ("hlapollo_per_allele_pr", "hlapollo_logit"), "hlapollo_per_allele_pr", "hlapollo_logit", "hlapollo_best_allele", "el"),
    ("hlapollo", ("hlapollo_global_pr", "hlapollo_logit"), "hlapollo_global_pr", "hlapollo_logit", "hlapollo_global_best_allele", "el"),
    ("netmhcpan", ("netmhcpan_el_pr", "netmhcpan_el"), "netmhcpan_el_pr", "netmhcpan_el", "netmhcpan_el_best_allele", "el"),
    ("netmhcpan", ("netmhcpan_ba_pr", "netmhcpan_ba"), "netmhcpan_ba_pr", "netmhcpan_ba", "netmhcpan_ba_best_allele", "ba"),
    ("bigmhc-el", ("bigmhc_el_pr", "bigmhc_el"), "bigmhc_el_pr", "bigmhc_el", "bigmhc_el_best_allele", "el"),
    ("caphla-el", ("caphla_el_pr", "caphla_el"), "caphla_el_pr", "caphla_el", "caphla_el_best_allele", "el"),
)


@dataclass(frozen=True)
class ChemistryBiasRecord:
    """Cysteine and physicochemical MS-observability / predictor selection ratios."""

    label: str
    cys_top1_ratio: float
    cys_top5_ratio: float
    met_top5_ratio: float
    hydrophilic_top5_ratio: float
    p1_basic_top5_ratio: float


@dataclass(frozen=True)
class PredictorMetricRecord:
    """Ranking accuracy metrics for a single predictor or ensemble recipe."""

    name: str
    auprc: float
    auprc_prev_matched: float
    auroc: float
    precision_at_k: float
    precision_at_k_prev_matched: float
    cta_auprc: float | None = None
    cys_top1_ratio: float | None = None
    cys_top5_ratio: float | None = None


@dataclass(frozen=True)
class ProteomeReportResult:
    """Artifacts and summary diagnostics returned by :func:`generate_proteome_report`."""

    sample_id: str
    mode: str
    output_dir: Path
    pdf_path: Path
    summary_json_path: Path
    figure_paths: dict[str, Path]
    n_rows: int
    n_genes: int
    n_ms_hits: int
    prevalence_pct: float
    flagged_loh_alleles: tuple[str, ...]
    allele_audit: tuple[AlleleDepletionRecord, ...]
    tryptic_qc: TrypticQcSummary | None
    predictor_metrics: tuple[PredictorMetricRecord, ...]
    germline_predictor_metrics: tuple[PredictorMetricRecord, ...]
    chemistry_bias: tuple[ChemistryBiasRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete report summary into JSON-compatible primitives."""
        return {
            "sample_id": self.sample_id,
            "mode": self.mode,
            "output_dir": str(self.output_dir),
            "pdf_path": str(self.pdf_path),
            "summary_json_path": str(self.summary_json_path),
            "figure_paths": {k: str(v) for k, v in self.figure_paths.items()},
            "n_rows": self.n_rows,
            "n_genes": self.n_genes,
            "n_ms_hits": self.n_ms_hits,
            "prevalence_pct": self.prevalence_pct,
            "flagged_loh_alleles": list(self.flagged_loh_alleles),
            "allele_audit": [asdict(r) for r in self.allele_audit],
            "tryptic_qc": asdict(self.tryptic_qc) if self.tryptic_qc is not None else None,
            "predictor_metrics": [asdict(r) for r in self.predictor_metrics],
            "germline_predictor_metrics": [asdict(r) for r in self.germline_predictor_metrics],
            "chemistry_bias": [asdict(r) for r in self.chemistry_bias],
        }


# ---------------------------------------------------------------------------
# Optional plotting/PDF dependency loader & pure-NumPy exact metrics
# ---------------------------------------------------------------------------


def load_report_dependencies() -> tuple[Any, Any]:
    """Import optional ``matplotlib.pyplot`` and ``reportlab.platypus`` lazily."""
    try:
        matplotlib = importlib.import_module("matplotlib")
        matplotlib.use("Agg")
        plt = importlib.import_module("matplotlib.pyplot")
        reportlab_platypus = importlib.import_module("reportlab.platypus")
    except ImportError as exc:
        raise ImportError(
            "Proteome PDF/PNG reporting requires matplotlib and reportlab. "
            "Install with `pip install 'topiary[report]'`."
        ) from exc
    return plt, reportlab_platypus


def compute_average_precision(
    y_true: Any,
    scores: Any,
    *,
    target_prevalence: float | None = None,
) -> float:
    """Compute exact step-function average precision (AUPRC), optionally prevalence-matched.

    Parameters
    ----------
    y_true : array-like of {0, 1}
        Binary ground-truth detection indicator.
    scores : array-like of float
        Higher-is-better ranking scores.
    target_prevalence : float, optional
        When supplied (for example ``0.0025`` for 0.25%), analytically
        reweights negative examples so the effective positive base rate equals
        ``target_prevalence``.

    Returns
    -------
    float
        Exact area under the step-function precision-recall curve in
        ``[0.0, 1.0]``.
    """
    y = np.asarray(y_true, dtype=np.int8)
    s = np.nan_to_num(
        np.asarray(scores, dtype=np.float64),
        nan=-1e12,
        posinf=1e12,
        neginf=-1e12,
    )
    n_pos = int(y.sum())
    if len(y) == 0 or n_pos == 0:
        return 0.0
    if n_pos == len(y):
        return 1.0

    w_neg = 1.0
    if target_prevalence is not None:
        if not (0.0 < float(target_prevalence) < 1.0):
            raise ValueError(
                f"target_prevalence must be strictly between 0 and 1, got {target_prevalence!r}."
            )
        prev = float(n_pos) / float(len(y))
        w_neg = (prev / (1.0 - prev)) / (float(target_prevalence) / (1.0 - float(target_prevalence)))

    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    s_ord = s[order]
    w_ord = np.where(y_ord == 1, 1.0, w_neg)

    distinct_idx = np.where(np.diff(s_ord) != 0)[0]
    threshold_idxs = np.concatenate([distinct_idx, np.array([len(s_ord) - 1])])
    tps = np.cumsum(y_ord, dtype=np.float64)[threshold_idxs]
    totals = np.cumsum(w_ord, dtype=np.float64)[threshold_idxs]
    precisions = tps / np.maximum(totals, 1e-12)
    recalls = tps / float(n_pos)
    prev_recalls = np.concatenate([np.array([0.0]), recalls[:-1]])
    return float(np.sum((recalls - prev_recalls) * precisions))


def compute_auroc(y_true: Any, scores: Any) -> float:
    """Compute exact tie-aware AUROC via Mann-Whitney U rank sum in pure NumPy.

    Parameters
    ----------
    y_true : array-like of {0, 1}
        Binary ground-truth detection labels.
    scores : array-like of float
        Higher-is-better ranking scores.

    Returns
    -------
    float
        Area under the ROC curve in ``[0.0, 1.0]``.
    """
    y = np.asarray(y_true, dtype=np.int8)
    s = np.nan_to_num(
        np.asarray(scores, dtype=np.float64),
        nan=-1e12,
        posinf=1e12,
        neginf=-1e12,
    )
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(s, kind="mergesort")
    s_ord = s[order]
    y_ord = y[order]
    n = len(s_ord)
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    diff[1:] = s_ord[1:] != s_ord[:-1]
    starts = np.flatnonzero(diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    ranks = np.repeat(0.5 * (starts + 1 + ends), ends - starts)
    rank_sum_pos = float(ranks[y_ord == 1].sum())
    u_stat = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def compute_precision_at_k(
    y_true: Any,
    scores: Any,
    k: int = 500,
    *,
    target_prevalence: float | None = None,
) -> float:
    """Compute Top-k precision (%) optionally prevalence-matched at ``target_prevalence``.

    Parameters
    ----------
    y_true : array-like of {0, 1}
        Binary ground-truth detection labels.
    scores : array-like of float
        Higher-is-better ranking scores.
    k : int, default 500
        Number of top candidates inspected.
    target_prevalence : float, optional
        When provided, analytically reweights negative examples to
        ``target_prevalence`` at the same top fraction ``k / N``.

    Returns
    -------
    float
        Precision in percent ``[0.0, 100.0]``.
    """
    y = np.asarray(y_true, dtype=np.int8)
    s = np.nan_to_num(
        np.asarray(scores, dtype=np.float64),
        nan=-1e12,
        posinf=1e12,
        neginf=-1e12,
    )
    if len(y) == 0:
        return 0.0
    k_eff = max(1, min(int(k), len(y)))
    if target_prevalence is None:
        idx = np.argpartition(-s, k_eff - 1)[:k_eff]
        return float(100.0 * y[idx].mean())

    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        return 0.0 if n_pos == 0 else 100.0
    prev = float(n_pos) / float(len(y))
    w_neg = (prev / (1.0 - prev)) / (float(target_prevalence) / (1.0 - float(target_prevalence)))
    order = np.argsort(-s, kind="mergesort")
    y_ord = y[order]
    w_ord = np.where(y_ord == 1, 1.0, w_neg)
    target_w = k_eff * (float(w_ord.sum()) / float(len(y_ord)))
    csum = np.cumsum(w_ord)
    cut = max(1, min(int(np.searchsorted(csum, target_w, side="right")), len(y_ord)))
    return float(100.0 * y_ord[:cut].sum() / max(float(csum[cut - 1]), 1e-12))


# ---------------------------------------------------------------------------
# Schema detection & low-memory archive / table loading
# ---------------------------------------------------------------------------


def detect_proteome_columns(
    df_or_columns: pd.DataFrame | Iterable[str],
    *,
    ms_col: str | None = None,
) -> dict[str, Any]:
    """Detect peptide, expression, synthesis, processing, MS, and predictor columns.

    Supports both canonical Topiary explicit column names
    (``peptide_tpm``, ``ln_translation_efficiency_residual``,
    ``relative_protein_synthesis_rate``, ``hitlist_ms_observed``,
    ``pepsickle_human_nterm_cterm``, ``mhcflurry_pres_pr``, etc.) and
    ``tsamerge`` unified proteome archive layouts.

    Parameters
    ----------
    df_or_columns : pandas.DataFrame or iterable of str
        Input DataFrame or sequence of column names (for example from
        ``pyarrow.parquet.read_schema(path).names``).
    ms_col : str, optional
        Explicit binary MS detection column name. Auto-detected when omitted.

    Returns
    -------
    dict
        Resolved column mapping including a ``predictors`` dictionary keyed by
        canonical predictor ID.
    """
    cols_list = (
        list(df_or_columns.columns)
        if isinstance(df_or_columns, pd.DataFrame)
        else list(df_or_columns)
    )
    cols = set(cols_list)

    def _first(candidates: Sequence[str]) -> str | None:
        for c in candidates:
            if c in cols:
                return c
        return None

    resolved_ms = (
        ms_col
        if (ms_col and ms_col in cols)
        else _first(
            (
                "is_ms_bioworks_astral",
                "is_ms_biognosys",
                "hitlist_ms_observed",
                "hitlist_dia_observed",
                "is_ms_hit",
                "ms_hit",
                "is_detected",
                "detected",
            )
        )
    )
    predictors: dict[str, dict[str, Any]] = {}
    for pid, label, rank_cands, al_cands, score_cands, is_ba in KNOWN_PREDICTOR_SPECS:
        rcol = _first(rank_cands)
        if rcol is None:
            continue
        acol = _first(al_cands)
        if acol is None and "allele" in cols:
            acol = "allele"
        predictors[pid] = {
            "id": pid,
            "label": label,
            "rank_col": rcol,
            "allele_col": acol,
            "score_col": _first(score_cands),
            "is_ba": is_ba,
        }

    # Dynamically detect versioned and -no-flank / -flank<N> NetMHCpan / NetMHCIIpan columns
    # (e.g. netmhcpan_4_2f_el_pr, netmhcpan_el_no_flank_pr, netmhciipan_4_3k_static_el_pr).
    _pan_pr_re = re.compile(
        r"^(netmhcpan|netmhciipan)(_[0-9]+_[0-9]+[a-z0-9_]*)?_(el|ba)(_no_flank|_flank\d+)?_pr$"
    )
    used_rank_cols = {p["rank_col"] for p in predictors.values()}
    for col in cols_list:
        if col in used_rank_cols:
            continue
        m = _pan_pr_re.match(col)
        if not m:
            continue
        fam, ver_tag, mode_tag, nf_tag = m.groups("")
        base_id = col[: -len("_pr")]
        if base_id in predictors:
            continue
        fam_label = "NetMHCIIpan" if fam == "netmhciipan" else "NetMHCpan"
        ver_label = ""
        if ver_tag:
            ver_parts = ver_tag.lstrip("_").split("_")
            if len(ver_parts) >= 2:
                ver_label = f" {ver_parts[0]}.{ver_parts[1]}"
                if len(ver_parts) > 2:
                    ver_label += "-" + "-".join(ver_parts[2:])
            else:
                ver_label = " " + ver_tag.lstrip("_")
        mode_label = "BA" if mode_tag == "ba" else "EL"
        if nf_tag == "_no_flank":
            nf_label = " (no-flank)"
        elif nf_tag.startswith("_flank"):
            nf_label = f" ({nf_tag[len('_flank'):]}-aa flanks)"
        else:
            nf_label = ""
        label = f"{fam_label}{ver_label} {mode_label}{nf_label}"
        acol = _first((f"{base_id}_best_allele", f"{fam}{ver_tag}_best_allele"))
        if acol is None and "allele" in cols:
            acol = "allele"
        predictors[base_id] = {
            "id": base_id,
            "label": label,
            "rank_col": col,
            "allele_col": acol,
            "score_col": base_id if base_id in cols else None,
            "is_ba": mode_tag == "ba",
        }
        used_rank_cols.add(col)

    # Dynamically detect generic <model>_flank<N> / <model>_no_flank rank columns (#1007)
    _generic_flank_pr_re = re.compile(
        r"^(mhcflurry|hlapollo|deepmhciipro|mixmhc2pred|graph_pmhc)(_flank\d+|_no_flank)_(pres|ba|el|per_allele|global|score)?_?pr$"
    )
    _pretty_family = {
        "mhcflurry": "MHCflurry",
        "hlapollo": "HLApollo",
        "deepmhciipro": "DeepMHCIIpro",
        "mixmhc2pred": "MixMHC2pred",
        "graph_pmhc": "Graph-pMHC",
    }
    for col in cols_list:
        if col in used_rank_cols:
            continue
        gm = _generic_flank_pr_re.match(col)
        if not gm:
            continue
        fam, fl_tag, metric = gm.groups("")
        base_id = col[: -len("_pr")]
        if base_id in predictors:
            continue
        fl_label = (
            "no-flank" if fl_tag == "_no_flank" else f"{fl_tag[len('_flank'):]}-aa flanks"
        )
        metric_label = f" {metric.upper()}" if metric in ("ba", "el") else ""
        label = f"{_pretty_family.get(fam, fam)}{metric_label} ({fl_label})"
        score_cand = (
            f"{fam}{fl_tag}_logit"
            if fam == "hlapollo"
            else (base_id if base_id in cols else f"{fam}{fl_tag}_score")
        )
        acol = _first((f"{base_id}_best_allele", f"{fam}{fl_tag}_best_allele"))
        if acol is None and "allele" in cols:
            acol = "allele"
        predictors[base_id] = {
            "id": base_id,
            "label": label,
            "rank_col": col,
            "allele_col": acol,
            "score_col": score_cand if score_cand in cols else None,
            "is_ba": metric == "ba",
        }
        used_rank_cols.add(col)

    # Alias an unambiguous single pinned NetMHCpan release to canonical netmhcpan_el /
    # netmhcpan_ba when generic columns are absent so built-in ensemble diagnostics work.
    for mode_tag, canonical_pid in (("el", "netmhcpan_el"), ("ba", "netmhcpan_ba")):
        if canonical_pid not in predictors:
            pinned = [
                pinfo
                for pid, pinfo in predictors.items()
                if pid.startswith("netmhcpan_")
                and pid.endswith(f"_{mode_tag}")
                and not pid.endswith("_no_flank")
            ]
            if len(pinned) == 1:
                predictors[canonical_pid] = dict(pinned[0], id=canonical_pid)

    return {
        "peptide_col": _first(("peptide", "bare_peptide", "sequence")) or "peptide",
        "gene_col": _first(("primary_gene_symbol", "primary_gene", "gene_symbol", "gene_name", "gene")),
        "gene_id_col": _first(("primary_gene_id", "gene_id")),
        "n_flank_col": _first(("n_flank", "n_flank_15", "prev_aa")),
        "c_flank_col": _first(("c_flank", "c_flank_15", "next_aa")),
        "length_col": _first(("peptide_length", "length")),
        "tpm_col": _first(("peptide_tpm", "tpm", "alt_tpm", "bulk_gene_tpm", "gene_tpm")),
        "bulk_tpm_col": _first(("bulk_gene_tpm", "gene_tpm", "tpm")),
        "synthesis_col": _first(("relative_protein_synthesis_rate", "protein_synthesis_rate", "alt_protein_synthesis_rate")),
        "te_col": _first(
            (
                "ln_translation_efficiency_residual",
                "ln_translation_efficiency",
                "simple_te_human",
                "ribonn_te",
                "simple_te_joint",
                "translation_efficiency",
            )
        ),
        "pepsickle_col": _first(
            (
                "pepsickle_human_nterm_cterm",
                "pep_human_nterm_cterm",
                "pepsickle_human_cterm",
                "pep_human_cterm",
                "pepsickle_cterm",
            )
        ),
        "mf_proc_col": _first(("mhcflurry_proc", "mf_flank_proc")),
        "cta_col": _first(("is_cta", "cta")),
        "ms_col": resolved_ms,
        "allele_col": "allele" if "allele" in cols else None,
        "predictors": predictors,
    }


def required_proteome_columns(
    schema: Mapping[str, Any],
    *,
    available_columns: Sequence[str] | None = None,
) -> list[str]:
    """Return the minimal deduplicated column list needed to generate a proteome report."""
    avail = set(available_columns) if available_columns is not None else None
    seen: set[str] = set()
    needed: list[str] = []

    def _add(col: str | None) -> None:
        if not col or col in seen:
            return
        if avail is not None and col not in avail:
            return
        seen.add(col)
        needed.append(col)

    for key in (
        "peptide_col",
        "gene_col",
        "gene_id_col",
        "n_flank_col",
        "c_flank_col",
        "length_col",
        "tpm_col",
        "bulk_tpm_col",
        "synthesis_col",
        "te_col",
        "pepsickle_col",
        "mf_proc_col",
        "cta_col",
        "ms_col",
        "allele_col",
    ):
        _add(schema.get(key))

    for pinfo in schema.get("predictors", {}).values():
        _add(pinfo.get("rank_col"))
        _add(pinfo.get("allele_col"))
        _add(pinfo.get("score_col"))

    return needed


def _collapse_long_table_to_wide_best_allele(
    df: pd.DataFrame,
    *,
    schema: Mapping[str, Any],
    exclude_alleles: Sequence[str] = (),
) -> pd.DataFrame:
    """Collapse a long ``(peptide, allele)`` table to one best-allele-per-predictor row per peptide."""
    pep_col = schema["peptide_col"]
    if (
        "allele" not in df.columns
        or df.empty
        or pep_col not in df.columns
        or not df[pep_col].duplicated().any()
    ):
        return df

    work = df
    if exclude_alleles:
        excl_set = set(normalize_excluded_alleles(exclude_alleles))
        al_norm = work["allele"].fillna("").astype(str).map(
            lambda a: canonical_allele_name(a) if a.strip() else ""
        )
        filtered = work.loc[~al_norm.isin(excl_set)]
        if not filtered.empty:
            work = filtered

    # Deduplicate peptide-level metadata once (preserving first seen peptide order)
    meta_keep = [
        c
        for c in (
            pep_col,
            schema.get("gene_col"),
            schema.get("gene_id_col"),
            schema.get("n_flank_col"),
            schema.get("c_flank_col"),
            schema.get("length_col"),
            schema.get("tpm_col"),
            schema.get("bulk_tpm_col"),
            schema.get("synthesis_col"),
            schema.get("te_col"),
            schema.get("pepsickle_col"),
            schema.get("mf_proc_col"),
            schema.get("cta_col"),
            schema.get("ms_col"),
        )
        if c and c in work.columns
    ]
    meta_keep = list(dict.fromkeys(meta_keep))
    base = work[meta_keep].drop_duplicates(subset=[pep_col], keep="first").reset_index(drop=True)
    pep_index = pd.Index(base[pep_col])

    # Map canonical predictor id -> first recognized best_allele column in KNOWN_PREDICTOR_SPECS
    canonical_allele_col_by_pid = {
        spec[0]: spec[3][0] for spec in KNOWN_PREDICTOR_SPECS
    }

    # For each predictor, pick the minimum-rank allele per peptide
    for pid, pinfo in schema["predictors"].items():
        rcol = pinfo["rank_col"]
        scol = pinfo["score_col"]
        if rcol not in work.columns:
            continue
        ranks = pd.to_numeric(work[rcol], errors="coerce").fillna(float("inf"))
        tmp = work.assign(__rep_rank__=ranks)
        best_idx = tmp.groupby(pep_col, sort=False)["__rep_rank__"].idxmin()
        best = work.loc[best_idx]
        pos = pep_index.get_indexer(pd.Index(best[pep_col]))
        valid = pos >= 0

        r_arr = np.full(len(base), 100.0, dtype=np.float64)
        r_vals = pd.to_numeric(best[rcol], errors="coerce").to_numpy(dtype=np.float64)
        r_arr[pos[valid]] = r_vals[valid]
        base[rcol] = r_arr

        if scol and scol in best.columns:
            fill_sc = 50000.0 if pinfo["is_ba"] else 0.0
            s_arr = np.full(len(base), fill_sc, dtype=np.float64)
            s_vals = pd.to_numeric(best[scol], errors="coerce").to_numpy(dtype=np.float64)
            s_arr[pos[valid]] = s_vals[valid]
            base[scol] = s_arr

        out_acol = canonical_allele_col_by_pid.get(pid, f"{pid}_best_allele")
        al_arr = np.full(len(base), "", dtype=object)
        al_arr[pos[valid]] = best["allele"].fillna("").astype(str).to_numpy(dtype=object)[valid]
        base[out_acol] = al_arr

    return base


def _load_archive_as_best_allele_wide(
    archive_dir: Path,
    *,
    ms_col: str | None = None,
    exclude_alleles: Sequence[str] = (),
) -> tuple[pd.DataFrame, str]:
    """Stream a normalized :class:`ProteomeArchive` directory into a compact best-allele wide table.

    Reads only required columns from ``contexts.parquet`` and streams one
    ``pmhc/<predictor>/<ALLELE>.parquet`` file at a time so memory scales
    strictly as ``O(N_contexts)`` regardless of allele count.
    """
    archive = ProteomeArchive(archive_dir)
    ctx_path = archive.root / "contexts.parquet"
    pq = importlib.import_module("pyarrow.parquet")
    avail_ctx_cols = pq.read_schema(ctx_path).names
    want_ctx_cols = [
        c
        for c in (
            "context_id",
            "peptide",
            "n_flank",
            "c_flank",
            "primary_seq_id",
            "primary_start_pos",
            "peptide_length",
            "primary_gene_symbol",
            "gene_symbol",
            "primary_gene_id",
            "gene_id",
            "peptide_tpm",
            "gene_tpm",
            "alt_tpm",
            "ln_translation_efficiency_residual",
            "relative_protein_synthesis_rate",
            "protein_synthesis_rate",
            "is_cta",
            "hitlist_ms_observed",
            "hitlist_dia_observed",
            ms_col,
        )
        if c and c in avail_ctx_cols
    ]
    want_ctx_cols = list(dict.fromkeys(want_ctx_cols))
    base = pd.read_parquet(ctx_path, columns=want_ctx_cols)
    if base.empty:
        return base, archive.root.name

    if contexts_need_flank_reconstruction(base) and (archive.root / "proteins.parquet").is_file():
        m_data = archive._manifest_or_none()
        f_len = int(m_data.get("flank_length", 15)) if isinstance(m_data, Mapping) else 15
        base = reconstruct_context_flanks(base, archive.proteins(), flank_length=f_len)

    # Optionally join allele-independent Pepsickle cleavage score
    if "pepsickle" in archive.processing_predictors():
        proc_df = archive.processing("pepsickle")
        pep_col = next(
            (
                c
                for c in ("pepsickle_human_nterm_cterm", "pepsickle_human_cterm", "pepsickle_cterm")
                if c in proc_df.columns
            ),
            None,
        )
        if pep_col is not None and not proc_df.empty:
            if "context_id" in proc_df.columns and "context_id" in base.columns:
                p_sub = proc_df[["context_id", pep_col]].drop_duplicates(subset=["context_id"], keep="last")
                base = base.merge(p_sub, on="context_id", how="left")
            elif "peptide" in proc_df.columns:
                p_sub = proc_df[["peptide", pep_col]].drop_duplicates(subset=["peptide"], keep="last")
                base = base.merge(p_sub, on="peptide", how="left")

    excluded_set = set(normalize_excluded_alleles(exclude_alleles))
    n = len(base)
    has_ctx_id = "context_id" in base.columns and base["context_id"].is_unique
    ctx_index = pd.Index(base["context_id"]) if has_ctx_id else None
    pep_index = pd.Index(base["peptide"])
    pep_is_unique = bool(pep_index.is_unique)
    pep_to_positions: dict[str, list[int]] | None = None
    if not pep_is_unique:
        pep_to_positions = {}
        for pos_i, pep_val in enumerate(base["peptide"].tolist()):
            pep_to_positions.setdefault(str(pep_val), []).append(pos_i)

    manifest_for_radii = archive._manifest_or_none()
    manifest_preds_map = (
        manifest_for_radii.get("predictors", {})
        if isinstance(manifest_for_radii, Mapping)
        and isinstance(manifest_for_radii.get("predictors"), Mapping)
        else {}
    )
    _pan_archive_pr_re = re.compile(
        r"^(netmhcpan|netmhciipan)(_[0-9]+_[0-9]+[a-z0-9_]*)?_(el|ba)(_no_flank|_flank\d+)?_pr$"
    )
    has_base_flanks = "n_flank" in base.columns and "c_flank" in base.columns

    for pred_name in archive.pmhc_predictors():
        norm_pred = str(pred_name).strip().lower()
        alleles = archive.pmhc_alleles(pred_name)
        if excluded_set:
            alleles = [a for a in alleles if canonical_allele_name(a) not in excluded_set]
        if not alleles:
            continue

        # Match every archive predictor mapping whose prefix fits (e.g. netmhcpan42-el -> netmhcpan)
        matched_specs: list[tuple[str, tuple[str, str], str, str, str, str]] = [
            (spec[0], (spec[1][0], spec[1][1]), spec[2], spec[3], spec[4], spec[5])
            for spec in _ARCHIVE_PREDICTOR_MAPPINGS
            if norm_pred == spec[0]
            or (spec[0] == "netmhcpan" and norm_pred.startswith("netmhcpan"))
            or (spec[0] == "bigmhc-el" and norm_pred in ("bigmhc", "bigmhc-el", "bigmhc_el"))
            or (spec[0] == "caphla-el" and norm_pred in ("caphla", "caphla-el", "caphla_el"))
        ]
        # Also inspect schema of the first allele file to pick up versioned,
        # -no-flank, or -flank<N> predictor columns dynamically (#1007).
        sample_part = archive.pmhc(pred_name, alleles=[alleles[0]], restore_peptides=False)
        seen_in_rcols = {spec[1][0] for spec in matched_specs}
        for col in sample_part.columns:
            if col in seen_in_rcols or not col.endswith("_pr"):
                continue
            m = _pan_archive_pr_re.match(col)
            if m:
                _, _, mode_tag, _ = m.groups("")
                base_col = col[: -len("_pr")]
                matched_specs.append((
                    norm_pred,
                    (col, base_col),
                    col,
                    base_col,
                    f"{base_col}_best_allele",
                    mode_tag,
                ))
                seen_in_rcols.add(col)
            elif not matched_specs or "_flank" in col or "_no_flank" in col:
                base_col = col[: -len("_pr")]
                kind_tag = "ba" if base_col.endswith("_ba") else "el"
                sc_col = base_col
                if sc_col not in sample_part.columns:
                    # e.g. hlapollo_flank5_per_allele_pr -> hlapollo_flank5_logit
                    for cand_sc in (
                        re.sub(r"_(per_allele|global)$", "_logit", base_col),
                        f"{base_col}_score",
                    ):
                        if cand_sc in sample_part.columns:
                            sc_col = cand_sc
                            break
                matched_specs.append((
                    norm_pred,
                    (col, sc_col),
                    col,
                    sc_col,
                    f"{base_col}_best_allele",
                    kind_tag,
                ))
                seen_in_rcols.add(col)

        if not matched_specs:
            continue

        # Stream one allele at a time, updating running min-rank arrays in O(N_contexts) RAM
        trackers: dict[str, dict[str, Any]] = {}
        for _, (in_rcol, in_scol), out_rcol, out_scol, out_acol, kind_tag in matched_specs:
            trackers[out_rcol] = {
                "in_rcol": in_rcol,
                "in_scol": in_scol,
                "out_rcol": out_rcol,
                "out_scol": out_scol,
                "out_acol": out_acol,
                "is_ba": kind_tag == "ba",
                "best_rank": np.full(n, np.inf, dtype=np.float64),
                "best_score": np.full(n, 50000.0 if kind_tag == "ba" else 0.0, dtype=np.float64),
                "best_allele": np.full(n, "", dtype=object),
                "seen_any": False,
            }

        pred_meta_entry = manifest_preds_map.get(pred_name)
        meta_rn = (
            int(pred_meta_entry["flank_radius_n"])
            if isinstance(pred_meta_entry, Mapping) and pred_meta_entry.get("flank_radius_n") is not None
            else None
        )
        meta_rc = (
            int(pred_meta_entry["flank_radius_c"])
            if isinstance(pred_meta_entry, Mapping) and pred_meta_entry.get("flank_radius_c") is not None
            else None
        )

        for al in alleles:
            part = archive.pmhc(pred_name, alleles=[al], restore_peptides=not has_ctx_id)
            if part.empty:
                continue
            canon_al = canonical_allele_name(al)
            row_idx: np.ndarray
            target_pos: np.ndarray
            if has_ctx_id and "context_id" in part.columns and ctx_index is not None:
                pos = ctx_index.get_indexer(pd.Index(part["context_id"]))
                valid = pos >= 0
                row_idx = np.flatnonzero(valid)
                target_pos = pos[valid]
            elif (
                not pep_is_unique
                and has_base_flanks
                and "n_flank" in part.columns
                and "c_flank" in part.columns
            ):
                obs_rn = int(part["n_flank"].fillna("").astype(str).str.len().max() or 0)
                obs_rc = int(part["c_flank"].fillna("").astype(str).str.len().max() or 0)
                rn = max(meta_rn, obs_rn) if meta_rn is not None else obs_rn
                rc = max(meta_rc, obs_rc) if meta_rc is not None else obs_rc
                base_n = base["n_flank"].fillna("").astype(str).str[-rn:] if rn > 0 else pd.Series("", index=base.index)
                base_c = base["c_flank"].fillna("").astype(str).str[:rc] if rc > 0 else pd.Series("", index=base.index)
                ctx_to_positions: dict[tuple[str, str, str], list[int]] = {}
                for pos_i, key_t in enumerate(zip(base["peptide"].tolist(), base_n.tolist(), base_c.tolist(), strict=True)):
                    ctx_to_positions.setdefault((str(key_t[0]), str(key_t[1]), str(key_t[2])), []).append(pos_i)
                src_list = []
                dst_list = []
                for ri, (p_val, nf_val, cf_val) in enumerate(
                    zip(
                        part["peptide"].tolist(),
                        part["n_flank"].fillna("").astype(str).tolist(),
                        part["c_flank"].fillna("").astype(str).tolist(),
                        strict=True,
                    )
                ):
                    hits = ctx_to_positions.get((str(p_val), nf_val, cf_val))
                    if hits:
                        for dst_i in hits:
                            src_list.append(ri)
                            dst_list.append(dst_i)
                row_idx = np.asarray(src_list, dtype=np.int64)
                target_pos = np.asarray(dst_list, dtype=np.int64)
            elif pep_is_unique:
                pos = pep_index.get_indexer(pd.Index(part["peptide"]))
                valid = pos >= 0
                row_idx = np.flatnonzero(valid)
                target_pos = pos[valid]
            else:
                assert pep_to_positions is not None
                src_list = []
                dst_list = []
                for ri, pep_val in enumerate(part["peptide"].tolist()):
                    hits = pep_to_positions.get(str(pep_val))
                    if hits:
                        for dst_i in hits:
                            src_list.append(ri)
                            dst_list.append(dst_i)
                row_idx = np.asarray(src_list, dtype=np.int64)
                target_pos = np.asarray(dst_list, dtype=np.int64)
            if len(row_idx) == 0:
                continue

            for tr in trackers.values():
                in_rcol = tr["in_rcol"]
                if in_rcol not in part.columns:
                    continue
                tr["seen_any"] = True
                r_vals = pd.to_numeric(part[in_rcol], errors="coerce").to_numpy(dtype=np.float64)[row_idx]
                s_vals = (
                    pd.to_numeric(part[tr["in_scol"]], errors="coerce").to_numpy(dtype=np.float64)[row_idx]
                    if tr["in_scol"] in part.columns
                    else np.full(len(row_idx), 50000.0 if tr["is_ba"] else 0.0, dtype=np.float64)
                )
                finite = np.isfinite(r_vals)
                if not finite.any():
                    continue
                fp = target_pos[finite]
                fr = r_vals[finite]
                fs = s_vals[finite]
                if len(fp) != len(np.unique(fp)):
                    ord_i = np.argsort(fr, kind="mergesort")
                    fp = fp[ord_i]
                    fr = fr[ord_i]
                    fs = fs[ord_i]
                    _, first_u = np.unique(fp, return_index=True)
                    fp = fp[first_u]
                    fr = fr[first_u]
                    fs = fs[first_u]
                better = fr < tr["best_rank"][fp]
                if better.any():
                    up_p = fp[better]
                    tr["best_rank"][up_p] = fr[better]
                    tr["best_score"][up_p] = fs[better]
                    tr["best_allele"][up_p] = canon_al

        for tr in trackers.values():
            if not tr["seen_any"]:
                continue
            r_out = np.where(np.isfinite(tr["best_rank"]), tr["best_rank"], 100.0)
            base[tr["out_rcol"]] = r_out
            base[tr["out_scol"]] = tr["best_score"]
            base[tr["out_acol"]] = tr["best_allele"]

    # Derive readable sample label from manifest when available
    manifest = archive._manifest_or_none()
    inferred_label = archive.root.name
    if isinstance(manifest, Mapping):
        cl = manifest.get("cell_lines")
        if isinstance(cl, Sequence) and not isinstance(cl, str) and len(cl) == 1:
            inferred_label = str(cl[0])
    return base, inferred_label


# ---------------------------------------------------------------------------
# Score vectors, chemistry bias audit, and predictor evaluation
# ---------------------------------------------------------------------------


def compute_abundance_factor(df: pd.DataFrame, *, schema: Mapping[str, Any]) -> np.ndarray:
    """Compute canonical concave abundance factor ``log2(1 + synthesis_rate)``."""
    synth_col = schema.get("synthesis_col")
    if synth_col and synth_col in df.columns:
        synth = pd.to_numeric(df[synth_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        return np.log2(1.0 + np.maximum(synth, 0.0))

    tpm_col = schema.get("tpm_col")
    if not tpm_col or tpm_col not in df.columns:
        return np.ones(len(df), dtype=np.float64)
    tpm = pd.to_numeric(df[tpm_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    te_col = schema.get("te_col")
    if te_col and te_col in df.columns:
        te = pd.to_numeric(df[te_col], errors="coerce").to_numpy(dtype=np.float64)
        te_mult = np.where(np.isfinite(te), np.exp(0.5 * np.clip(te, -4.0, 4.0)), 1.0)
    else:
        te_mult = 1.0
    return np.log2(1.0 + np.maximum(tpm * te_mult, 0.0))


def _locus_weight_array(df: pd.DataFrame, allele_col: str | None) -> np.ndarray:
    """Return ``0.50`` for human HLA-C alleles and ``1.0`` elsewhere via ``mhcgnomes``."""
    if not allele_col or allele_col not in df.columns:
        return np.ones(len(df), dtype=np.float64)
    series = df[allele_col].fillna("").astype(str)
    sp = derive_mhc_species(series)
    gene = derive_mhc_gene(series)
    is_hla_c = ((sp == "HLA") & (gene == "C")).fillna(False).to_numpy(dtype=bool)
    return np.where(is_hla_c, 0.50, 1.0)


def _inv_rank_array(df: pd.DataFrame, rank_col: str, floor: float = 0.01) -> np.ndarray:
    r = pd.to_numeric(df[rank_col], errors="coerce").to_numpy(dtype=np.float64)
    return np.where(np.isfinite(r), 1.0 / (np.maximum(r, 0.0) + floor), 0.0)


def build_standard_score_vectors(
    df: pd.DataFrame,
    *,
    schema: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Build single-predictor and v2 LOH-aware ensemble ranking score vectors."""
    abund = compute_abundance_factor(df, schema=schema)
    preds = schema["predictors"]
    pep_col = schema["peptide_col"]
    has_cys = df[pep_col].fillna("").astype(str).str.contains("C", regex=False).to_numpy(dtype=bool)
    pepsickle_col = schema.get("pepsickle_col")
    if pepsickle_col and pepsickle_col in df.columns:
        pep_raw = pd.to_numeric(df[pepsickle_col], errors="coerce").to_numpy(dtype=np.float64)
        pep_mult = np.where(
            np.isfinite(pep_raw),
            np.clip(pep_raw, 0.05, 1.0) ** 0.15,
            0.50 ** 0.15,
        )
    else:
        pep_mult = np.ones(len(df), dtype=np.float64)

    vectors: dict[str, np.ndarray] = {}
    ir_cache: dict[str, np.ndarray] = {}
    lw_cache: dict[str, np.ndarray] = {}
    for pid, pinfo in preds.items():
        ir = _inv_rank_array(df, pinfo["rank_col"])
        lw = _locus_weight_array(df, pinfo["allele_col"])
        ir_cache[pid] = ir
        lw_cache[pid] = lw
        vectors[pinfo["label"]] = lw * ir * abund

    # Open-Source Default (50/50 MHCflurry x MHCPrime x Pepsickle^0.15 x Abundance)
    if "mhcflurry_pres" in ir_cache and "mhcprime" in ir_cache:
        core_os = (
            (0.5 * lw_cache["mhcflurry_pres"] + 0.5 * lw_cache["mhcprime"])
            * np.sqrt(ir_cache["mhcflurry_pres"] * ir_cache["mhcprime"])
            * pep_mult
        )
        vectors["Open-Source Default (MHCflurry x MHCPrime)"] = core_os * abund
        if "bigmhc_el" in ir_cache:
            core_os3 = (
                (
                    0.43 * lw_cache["mhcflurry_pres"]
                    + 0.43 * lw_cache["mhcprime"]
                    + 0.14 * lw_cache["bigmhc_el"]
                )
                * (np.maximum(ir_cache["mhcflurry_pres"], 1e-6) ** 0.43)
                * (np.maximum(ir_cache["mhcprime"], 1e-6) ** 0.43)
                * (np.maximum(ir_cache["bigmhc_el"], 1e-6) ** 0.14)
                * pep_mult
            )
            vectors["Open-Source 3-Model (43/43/14 + BigMHC EL)"] = core_os3 * abund
        if "netmhcpan_ba" in ir_cache:
            ba_nmp = lw_cache["netmhcpan_ba"] * ir_cache["netmhcpan_ba"]
            vectors["Explicit Cysteine Rescue (50/50 NetMHCpan BA)"] = (
                np.where(has_cys, 0.50 * core_os + 0.50 * ba_nmp, core_os) * abund
            )
        if "hlapollo" in ir_cache:
            core_3 = (
                ((lw_cache["mhcflurry_pres"] + lw_cache["mhcprime"] + lw_cache["hlapollo"]) / 3.0)
                * (
                    (ir_cache["mhcflurry_pres"] * ir_cache["mhcprime"] * ir_cache["hlapollo"])
                    ** (1.0 / 3.0)
                )
                * pep_mult
            )
            vectors["Three-Model Equal (MHCflurry x MHCPrime x HLApollo)"] = core_3 * abund
    elif "mhcflurry_pres" in ir_cache and "netmhcpan_el" in ir_cache:
        core_pan = (
            (0.5 * lw_cache["mhcflurry_pres"] + 0.5 * lw_cache["netmhcpan_el"])
            * np.sqrt(ir_cache["mhcflurry_pres"] * ir_cache["netmhcpan_el"])
            * pep_mult
        )
        vectors["Pan-Mammalian (MHCflurry x NetMHCpan EL)"] = core_pan * abund

    return vectors


def _noncta_mask(df: pd.DataFrame, cta_col: str | None) -> np.ndarray:
    if not cta_col or cta_col not in df.columns:
        return np.ones(len(df), dtype=bool)
    vals = df[cta_col].fillna(False)
    if pd.api.types.is_bool_dtype(vals.dtype):
        return (~vals).to_numpy(dtype=bool)
    return (pd.to_numeric(vals, errors="coerce").fillna(0) == 0).to_numpy(dtype=bool)


def audit_chemistry_bias(
    df: pd.DataFrame,
    *,
    peptide_col: str,
    ba_rank_col: str | None,
    ms_col: str | None = None,
    cta_col: str | None = None,
    score_vectors: Mapping[str, np.ndarray] | None = None,
) -> list[ChemistryBiasRecord]:
    """Audit Cysteine, Methionine, hydrophilicity, and P1 Arg/Lys selection ratios."""
    noncta = _noncta_mask(df, cta_col)
    sub = df.loc[noncta]
    if sub.empty:
        return []

    if ba_rank_col and ba_rank_col in sub.columns:
        cond = (pd.to_numeric(sub[ba_rank_col], errors="coerce") <= 0.50).fillna(False).to_numpy(dtype=bool)
    else:
        cond = np.ones(len(sub), dtype=bool)
    if int(cond.sum()) < 50:
        cond = np.ones(len(sub), dtype=bool)

    peps = sub.loc[cond, peptide_col].fillna("").astype(str)
    has_c = peps.str.contains("C", regex=False).to_numpy(dtype=bool)
    has_m = peps.str.contains("M", regex=False).to_numpy(dtype=bool)
    p1_rk = peps.str[:1].isin(["R", "K"]).to_numpy(dtype=bool)
    gravy = np.array(
        [sum(KYTE_DOOLITTLE.get(ch, 0.0) for ch in p) / max(len(p), 1) for p in peps.tolist()],
        dtype=np.float64,
    )
    hydro = gravy < -1.5

    def _ratio(mask: np.ndarray, flag: np.ndarray) -> float:
        base = float(flag.mean())
        if base <= 1e-9 or not mask.any():
            return 1.0
        return round(float(flag[mask].mean() / base), 3)

    records: list[ChemistryBiasRecord] = []
    if ms_col and ms_col in sub.columns:
        y = sub.loc[cond, ms_col].fillna(0).astype(int).to_numpy() == 1
        if y.any():
            records.append(
                ChemistryBiasRecord(
                    label="Observed Mass Spectrometry Hits",
                    cys_top1_ratio=_ratio(y, has_c),
                    cys_top5_ratio=_ratio(y, has_c),
                    met_top5_ratio=_ratio(y, has_m),
                    hydrophilic_top5_ratio=_ratio(y, hydro),
                    p1_basic_top5_ratio=_ratio(y, p1_rk),
                )
            )

    if score_vectors:
        for label, full_sc in score_vectors.items():
            sc = np.nan_to_num(np.asarray(full_sc, dtype=np.float64)[noncta][cond], nan=-1e12)
            n = len(sc)
            if n == 0:
                continue
            k1 = max(1, int(round(0.01 * n)))
            k5 = max(1, int(round(0.05 * n)))
            m1 = np.zeros(n, dtype=bool)
            m5 = np.zeros(n, dtype=bool)
            m1[np.argpartition(-sc, k1 - 1)[:k1]] = True
            m5[np.argpartition(-sc, k5 - 1)[:k5]] = True
            records.append(
                ChemistryBiasRecord(
                    label=label,
                    cys_top1_ratio=_ratio(m1, has_c),
                    cys_top5_ratio=_ratio(m5, has_c),
                    met_top5_ratio=_ratio(m5, has_m),
                    hydrophilic_top5_ratio=_ratio(m5, hydro),
                    p1_basic_top5_ratio=_ratio(m5, p1_rk),
                )
            )
    return records


def evaluate_proteome_predictors(
    df: pd.DataFrame,
    *,
    schema: Mapping[str, Any],
    ms_col: str,
    target_prevalence: float = 0.0025,
    top_k: int = 500,
) -> tuple[list[PredictorMetricRecord], dict[str, np.ndarray]]:
    """Evaluate all available single predictors and v2 ensembles against binary MS detections."""
    score_vectors = build_standard_score_vectors(df, schema=schema)
    cta_col = schema.get("cta_col")
    noncta = _noncta_mask(df, cta_col)
    cta_mask = ~noncta if (cta_col and cta_col in df.columns and int((~noncta).sum()) > 0) else None
    y_all = df[ms_col].fillna(0).astype(int).to_numpy()
    y_nc = y_all[noncta]

    ba_col = (
        schema["predictors"]["netmhcpan_ba"]["rank_col"]
        if "netmhcpan_ba" in schema["predictors"]
        else (
            schema["predictors"]["mhcflurry_ba"]["rank_col"]
            if "mhcflurry_ba" in schema["predictors"]
            else None
        )
    )
    chem_by_label = {
        r.label: r
        for r in audit_chemistry_bias(
            df,
            peptide_col=schema["peptide_col"],
            ba_rank_col=ba_col,
            ms_col=None,
            cta_col=cta_col,
            score_vectors=score_vectors,
        )
    }

    records: list[PredictorMetricRecord] = []
    n_nc = len(y_nc)
    n_pos_nc = int(y_nc.sum())
    n_neg_nc = n_nc - n_pos_nc
    prev_nc = float(n_pos_nc) / float(max(n_nc, 1))
    w_neg_nc = (
        (prev_nc / (1.0 - prev_nc)) / (float(target_prevalence) / (1.0 - float(target_prevalence)))
        if (0.0 < prev_nc < 1.0)
        else 1.0
    )
    k_eff = max(1, min(int(top_k), n_nc))

    for name, sc in score_vectors.items():
        sc_nc = np.nan_to_num(
            np.asarray(sc[noncta], dtype=np.float64),
            nan=-1e12,
            posinf=1e12,
            neginf=-1e12,
        )
        if n_nc == 0 or n_pos_nc == 0:
            ap_raw, ap_pm, auc_val, p_raw, p_pm = 0.0, 0.0, 0.5, 0.0, 0.0
        elif n_pos_nc == n_nc:
            ap_raw, ap_pm, auc_val, p_raw, p_pm = 1.0, 1.0, 0.5, 100.0, 100.0
        else:
            order = np.argsort(-sc_nc, kind="mergesort")
            s_ord = sc_nc[order]
            y_ord = y_nc[order]
            distinct = np.where(np.diff(s_ord) != 0)[0]
            t_idx = np.concatenate([distinct, np.array([n_nc - 1])])
            tps = np.cumsum(y_ord, dtype=np.float64)[t_idx]
            tots = (t_idx + 1).astype(np.float64)
            rec = tps / float(n_pos_nc)
            prev_rec = np.empty_like(rec)
            prev_rec[0] = 0.0
            prev_rec[1:] = rec[:-1]
            drec = rec - prev_rec
            ap_raw = float(np.sum(drec * (tps / tots)))
            w_tot = tps + w_neg_nc * (tots - tps)
            ap_pm = float(np.sum(drec * (tps / np.maximum(w_tot, 1e-12))))
            p_raw = float(100.0 * y_ord[:k_eff].mean())
            w_ord = np.where(y_ord == 1, 1.0, w_neg_nc)
            target_w = k_eff * (float(w_ord.sum()) / float(n_nc))
            csum = np.cumsum(w_ord)
            cut = max(1, min(int(np.searchsorted(csum, target_w, side="right")), n_nc))
            p_pm = float(100.0 * y_ord[:cut].sum() / max(float(csum[cut - 1]), 1e-12))
            blk_pos = np.empty_like(tps)
            blk_pos[0] = tps[0]
            blk_pos[1:] = tps[1:] - tps[:-1]
            blk_tot = np.empty_like(tots)
            blk_tot[0] = tots[0]
            blk_tot[1:] = tots[1:] - tots[:-1]
            blk_neg = blk_tot - blk_pos
            neg_after = float(n_neg_nc) - np.cumsum(blk_neg)
            auc_val = float(np.sum(blk_pos * (neg_after + 0.5 * blk_neg))) / (
                float(n_pos_nc) * float(n_neg_nc)
            )

        cta_ap = None
        if cta_mask is not None and int(y_all[cta_mask].sum()) > 0:
            cta_ap = round(compute_average_precision(y_all[cta_mask], sc[cta_mask]), 4)
        ch = chem_by_label.get(name)
        records.append(
            PredictorMetricRecord(
                name=name,
                auprc=round(ap_raw, 4),
                auprc_prev_matched=round(ap_pm, 4),
                auroc=round(auc_val, 4),
                precision_at_k=round(p_raw, 1),
                precision_at_k_prev_matched=round(p_pm, 1),
                cta_auprc=cta_ap,
                cys_top1_ratio=ch.cys_top1_ratio if ch is not None else None,
                cys_top5_ratio=ch.cys_top5_ratio if ch is not None else None,
            )
        )
    records.sort(key=lambda r: r.auprc, reverse=True)
    return records, score_vectors


# ---------------------------------------------------------------------------
# Single-panel 300-DPI PNG figure builders
# ---------------------------------------------------------------------------


def _apply_clean_axes(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.28, color="#64748b")
    ax.set_axisbelow(True)


def _allele_bar_color(record: AlleleDepletionRecord) -> str:
    if record.flagged_loh:
        return "#dc2626"
    sp = allele_species_prefix(record.allele)
    gene = allele_gene_name(record.allele)
    if sp == "HLA" and gene == "A":
        return "#0284c7"
    if sp == "HLA" and gene == "B":
        return "#0f766e"
    if sp == "HLA" and gene == "C":
        return "#64748b"
    return "#2563eb"


def render_proteome_figures(
    df_eval: pd.DataFrame,
    *,
    schema: Mapping[str, Any],
    sample_id: str,
    fig_dir: Path,
    allele_audit: Sequence[AlleleDepletionRecord],
    tryptic_qc: TrypticQcSummary | None,
    predictor_metrics: Sequence[PredictorMetricRecord],
    germline_metrics: Sequence[PredictorMetricRecord],
    chemistry_bias: Sequence[ChemistryBiasRecord],
    score_vectors: Mapping[str, np.ndarray],
    target_prevalence: float,
    dpi: int = 300,
) -> dict[str, Path]:
    """Generate independent single-panel 300-DPI PNG figures for a proteome run."""
    plt, _plat = load_report_dependencies()
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
    })

    out_figs: dict[str, Path] = {}
    ms_col = schema.get("ms_col")
    cta_col = schema.get("cta_col")
    noncta = _noncta_mask(df_eval, cta_col)

    # Figure 1: Allele LOH Audit (MS mode) OR Per-Allele Strong-Binder Load (prediction-only mode)
    if allele_audit:
        fig, ax = plt.subplots(figsize=(8.2, max(3.6, 0.55 * len(allele_audit) + 1.4)))
        recs = list(reversed(allele_audit))
        labels = [f"{r.allele} ({r.total_hits:,} hits)" for r in recs]
        vals = [r.recovery_top01_pct for r in recs]
        colors = [_allele_bar_color(r) for r in recs]
        bars = ax.barh(range(len(recs)), vals, color=colors, height=0.64, edgecolor="#1e293b", linewidth=0.4)
        ax.set_yticks(range(len(recs)))
        ax.set_yticklabels(labels)
        ax.set_xlabel("Mass Spectrometry Recovery Among Top-0.1% Strong Binders (TPM >= 10, %)")
        ax.set_title(
            f"{sample_id}: Per-Allele Recovery and Functional MHC LOH Audit",
            fontweight="bold",
            pad=10,
            loc="left",
            fontsize=11.0,
        )
        _apply_clean_axes(ax)
        max_v = max(vals) if vals else 1.0
        for bar, r in zip(bars, recs):
            tag = "  [FLAGGED LOH]" if r.flagged_loh else ""
            ax.text(
                bar.get_width() + 0.02 * max(max_v, 0.5),
                bar.get_y() + bar.get_height() / 2,
                f"{r.recovery_top01_pct:.2f}% ({r.vs_same_locus_ratio:.2f}x locus){tag}",
                va="center",
                fontsize=8.8,
                color="#991b1b" if r.flagged_loh else "#1e293b",
                fontweight="bold" if r.flagged_loh else "normal",
            )
        ax.set_xlim(0, max(max_v * 1.48, 0.5))
        p1 = fig_dir / "fig01_allele_loh_audit.png"
        fig.tight_layout()
        fig.savefig(p1, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
        plt.close(fig)
        out_figs["allele_audit"] = p1
    else:
        primary_pred = next(iter(schema["predictors"].values()), None)
        if primary_pred and primary_pred["allele_col"] and primary_pred["allele_col"] in df_eval.columns:
            sb = df_eval.loc[pd.to_numeric(df_eval[primary_pred["rank_col"]], errors="coerce") <= 0.50]
            al_vals = sb[primary_pred["allele_col"]].fillna("").astype(str)
            al_vals = al_vals.loc[al_vals.str.strip() != ""]
            vc = al_vals.value_counts().sort_index()
            if len(vc) > 0:
                fig, ax = plt.subplots(figsize=(8.0, max(3.5, 0.55 * len(vc) + 1.3)))
                ax.barh(range(len(vc)), vc.to_numpy(), color="#0284c7", height=0.62)
                ax.set_yticks(range(len(vc)))
                ax.set_yticklabels(list(vc.index))
                ax.set_xlabel("Predicted Strong Binders (Percentile Rank <= 0.50)")
                ax.set_title(
                    f"{sample_id}: Predicted Strong-Binder Load ({primary_pred['label']})",
                    fontweight="bold",
                    pad=10,
                    loc="left",
                    fontsize=11.0,
                )
                _apply_clean_axes(ax)
                p1 = fig_dir / "fig01_allele_binder_load.png"
                fig.tight_layout()
                fig.savefig(p1, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
                plt.close(fig)
                out_figs["allele_audit"] = p1

    # Figure 2: Non-Binder & Full-Tryptic QC (MS mode) OR Peptide Length Distribution
    if tryptic_qc is not None and tryptic_qc.total_hits > 0:
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        metrics_labels = [
            f"Non-Binders (> {tryptic_qc.nonbinder_rank_cutoff:.0f}% Rank)",
            "C-Terminal Lys/Arg (in Non-Binders)",
            "Preceding Residue Lys/Arg (in Non-Binders)",
            "Full-Tryptic (Preceding and C-Terminal Lys/Arg)",
        ]
        metrics_vals = [
            tryptic_qc.nonbinder_pct,
            tryptic_qc.c_term_kr_pct,
            tryptic_qc.prev_aa_kr_pct,
            tryptic_qc.full_tryptic_pct,
        ]
        bar_cols = [
            "#b91c1c" if tryptic_qc.flagged_tryptic_carryover else "#0f766e",
            "#d97706",
            "#d97706",
            "#991b1b" if tryptic_qc.full_tryptic_pct >= 35.0 else "#475569",
        ]
        bars = ax.barh(range(len(metrics_labels))[::-1], metrics_vals, color=bar_cols, height=0.58)
        ax.set_yticks(range(len(metrics_labels))[::-1])
        ax.set_yticklabels(metrics_labels)
        ax.set_xlabel("Percentage (%)")
        status = "CARRYOVER FLAGGED" if tryptic_qc.flagged_tryptic_carryover else "CLEAN"
        ax.set_title(
            f"{sample_id}: Non-Binder Tail and Tryptic Carryover QC ({status})",
            fontweight="bold",
            pad=10,
            loc="left",
            fontsize=11.0,
        )
        _apply_clean_axes(ax)
        for b, v in zip(bars, metrics_vals):
            ax.text(
                b.get_width() + 1.2,
                b.get_y() + b.get_height() / 2,
                f"{v:.1f}%",
                va="center",
                fontsize=9.5,
                fontweight="bold",
            )
        ax.set_xlim(0, max(max(metrics_vals) * 1.22, 15.0))
        p2 = fig_dir / "fig02_tryptic_and_nonbinder_qc.png"
        fig.tight_layout()
        fig.savefig(p2, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
        plt.close(fig)
        out_figs["tryptic_qc"] = p2
    elif not df_eval.empty:
        lens = df_eval[schema["peptide_col"]].fillna("").astype(str).str.len().value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        ax.bar([str(x) for x in lens.index], lens.to_numpy(), color="#0284c7", width=0.6)
        ax.set_xlabel("Peptide Length (amino acids)")
        ax.set_ylabel("Candidate Count")
        ax.set_title(
            f"{sample_id}: Candidate Peptide Length Distribution",
            fontweight="bold",
            pad=10,
            loc="left",
            fontsize=11.0,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        p2 = fig_dir / "fig02_peptide_length_distribution.png"
        fig.tight_layout()
        fig.savefig(p2, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
        plt.close(fig)
        out_figs["length_dist"] = p2

    # Figure 3: Predictor Ranking Benchmark (Raw & Prevalence-Matched AUPRC + Pre-LOH markers)
    if predictor_metrics:
        fig, ax = plt.subplots(figsize=(9.0, max(4.2, 0.48 * len(predictor_metrics) + 1.5)))
        recs = list(reversed(predictor_metrics))
        y_pos = np.arange(len(recs))
        raw_vals = [r.auprc for r in recs]
        pm_vals = [r.auprc_prev_matched for r in recs]
        h = 0.36
        ax.barh(y_pos + h / 2, raw_vals, height=h, color="#1d4ed8", label="Raw AUPRC")
        ax.barh(
            y_pos - h / 2,
            pm_vals,
            height=h,
            color="#0d9488",
            label=f"Prevalence-Matched (@{100 * target_prevalence:.2f}%)",
        )
        if germline_metrics:
            germ_map = {r.name: r.auprc for r in germline_metrics}
            g_vals = [germ_map.get(r.name, np.nan) for r in recs]
            ax.scatter(
                g_vals,
                y_pos + h / 2,
                color="#dc2626",
                marker="D",
                s=34,
                zorder=5,
                label="Germline All-Alleles (Pre-LOH)",
            )
        ax.set_yticks(y_pos)
        ax.set_yticklabels([r.name for r in recs])
        ax.set_xlabel("Whole-Proteome Area Under Precision-Recall Curve (AUPRC)")
        ax.set_title(
            f"{sample_id}: Predictor Benchmark (Raw vs. @{100 * target_prevalence:.2f}% Prevalence)",
            fontweight="bold",
            pad=10,
            loc="left",
            fontsize=11.0,
        )
        _apply_clean_axes(ax)
        ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)
        p3 = fig_dir / "fig03_predictor_benchmark.png"
        fig.tight_layout()
        fig.savefig(p3, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
        plt.close(fig)
        out_figs["predictor_benchmark"] = p3

    # Figure 4: Pairwise Predictor Top-1% Concordance Heatmap
    solo_names = [p["label"] for p in schema["predictors"].values() if p["label"] in score_vectors]
    if len(solo_names) >= 2 and len(df_eval) > 0:
        k_top = max(1, min(len(df_eval), max(50, int(round(0.01 * len(df_eval))))))
        top_sets: list[set[int]] = []
        for sname in solo_names:
            sc = np.nan_to_num(np.asarray(score_vectors[sname], dtype=np.float64), nan=-1e12)
            idx = np.argpartition(-sc, k_top - 1)[:k_top]
            top_sets.append(set(idx.tolist()))
        n_m = len(solo_names)
        jacc = np.ones((n_m, n_m), dtype=np.float64)
        for i in range(n_m):
            for j in range(i + 1, n_m):
                inter = len(top_sets[i] & top_sets[j])
                union = max(len(top_sets[i] | top_sets[j]), 1)
                jacc[i, j] = jacc[j, i] = inter / union
        fig, ax = plt.subplots(figsize=(max(6.2, 0.78 * n_m + 1.8), max(5.2, 0.68 * n_m + 1.5)))
        im = ax.imshow(jacc, vmin=0.0, vmax=1.0, cmap="YlGnBu")
        ax.set_xticks(range(n_m))
        ax.set_yticks(range(n_m))
        ax.set_xticklabels(solo_names, rotation=32, ha="right")
        ax.set_yticklabels(solo_names)
        for i in range(n_m):
            for j in range(n_m):
                ax.text(
                    j,
                    i,
                    f"{jacc[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="white" if jacc[i, j] > 0.58 else "#0f172a",
                )
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Top-1% Jaccard Overlap")
        ax.set_title(
            f"{sample_id}: Pairwise Predictor Top-1% Concordance",
            fontweight="bold",
            pad=10,
            fontsize=11.0,
        )
        p4 = fig_dir / "fig04_predictor_concordance.png"
        fig.tight_layout()
        fig.savefig(p4, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
        plt.close(fig)
        out_figs["predictor_concordance"] = p4

    # Figure 5: Cysteine & Physicochemical Bias Audit
    if chemistry_bias:
        fig, ax = plt.subplots(figsize=(8.8, max(3.8, 0.48 * len(chemistry_bias) + 1.4)))
        recs = list(reversed(chemistry_bias))
        y_pos = np.arange(len(recs))
        c1 = [r.cys_top1_ratio for r in recs]
        c5 = [r.cys_top5_ratio for r in recs]
        h = 0.36
        ax.barh(y_pos + h / 2, c1, height=h, color="#dc2626", label="Top-1% Cysteine Ratio")
        ax.barh(y_pos - h / 2, c5, height=h, color="#f59e0b", label="Top-5% Cysteine Ratio")
        ax.axvline(1.0, color="#0f172a", linestyle="--", linewidth=1.1, label="Unbiased Parity (1.0x)")
        ax.set_yticks(y_pos)
        ax.set_yticklabels([r.label for r in recs])
        ax.set_xlabel("Relative Cysteine Selection Ratio (Conditioned on Binding Affinity <= 0.50%)")
        ax.set_title(
            f"{sample_id}: Cysteine Representation Audit",
            fontweight="bold",
            pad=10,
            loc="left",
            fontsize=11.0,
        )
        _apply_clean_axes(ax)
        ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)
        p5 = fig_dir / "fig05_cysteine_bias_audit.png"
        fig.tight_layout()
        fig.savefig(p5, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
        plt.close(fig)
        out_figs["chemistry_bias"] = p5

    # Figure 6: Expression Stratification (MS recovery vs TPM bins, OR log2 TPM histogram)
    tpm_col = schema.get("tpm_col")
    if tpm_col and tpm_col in df_eval.columns and len(df_eval) > 0:
        tpm_vals = pd.to_numeric(df_eval[tpm_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)[noncta]
        if ms_col and ms_col in df_eval.columns and int(df_eval[ms_col].fillna(0).astype(int).sum()) > 0:
            y_nc = df_eval[ms_col].fillna(0).astype(int).to_numpy()[noncta]
            bins = [-1.0, 0.1, 1.0, 5.0, 15.0, 50.0, 150.0, 1e9]
            bin_labels = ["<0.1", "0.1-1", "1-5", "5-15", "15-50", "50-150", ">=150"]
            rates = []
            for lo, hi in zip(bins[:-1], bins[1:]):
                m = (tpm_vals > lo) & (tpm_vals <= hi)
                rates.append(float(100.0 * y_nc[m].mean()) if m.any() else 0.0)
            fig, ax = plt.subplots(figsize=(7.6, 4.1))
            ax.bar(bin_labels, rates, color="#0f766e", width=0.62)
            ax.set_xlabel("Peptide Expression Stratum (Transcripts Per Million)")
            ax.set_ylabel("Mass Spectrometry Detection Rate (%)")
            ax.set_title(
                f"{sample_id}: Mass Spectrometry Ligand Recovery Across Expression Strata",
                fontweight="bold",
                pad=10,
                loc="left",
                fontsize=11.0,
            )
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.grid(axis="y", linestyle="--", alpha=0.28, color="#64748b")
            ax.set_axisbelow(True)
            p6 = fig_dir / "fig06_expression_stratification.png"
            fig.tight_layout()
            fig.savefig(p6, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
            plt.close(fig)
            out_figs["expression_strat"] = p6
        else:
            fig, ax = plt.subplots(figsize=(7.4, 4.0))
            ax.hist(
                np.log2(1.0 + np.maximum(tpm_vals, 0.0)),
                bins=30,
                color="#0f766e",
                alpha=0.85,
                edgecolor="white",
            )
            ax.set_xlabel("log2(1 + Peptide Expression TPM)")
            ax.set_ylabel("Candidate Count")
            ax.set_title(
                f"{sample_id}: Candidate Peptide Expression Distribution",
                fontweight="bold",
                pad=10,
                loc="left",
                fontsize=11.0,
            )
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            p6 = fig_dir / "fig06_expression_distribution.png"
            fig.tight_layout()
            fig.savefig(p6, dpi=dpi, bbox_inches="tight", pad_inches=0.14)
            plt.close(fig)
            out_figs["expression_strat"] = p6

    return out_figs


# ---------------------------------------------------------------------------
# Multi-page ReportLab PDF builder
# ---------------------------------------------------------------------------


def build_proteome_pdf(
    pdf_path: Path,
    *,
    result: ProteomeReportResult,
    top_candidates: Sequence[Mapping[str, Any]],
    target_prevalence: float,
    top_k: int,
) -> Path:
    """Assemble a publication-clean multi-page PDF embedding all figures and summary tables."""
    _plt, platypus = load_report_dependencies()
    colors = importlib.import_module("reportlab.lib.colors")
    pagesizes = importlib.import_module("reportlab.lib.pagesizes")
    styles_mod = importlib.import_module("reportlab.lib.styles")
    units = importlib.import_module("reportlab.lib.units")

    doc = platypus.SimpleDocTemplate(
        str(pdf_path),
        pagesize=pagesizes.letter,
        leftMargin=0.65 * units.inch,
        rightMargin=0.65 * units.inch,
        topMargin=0.65 * units.inch,
        bottomMargin=0.65 * units.inch,
        title=f"{result.sample_id} Proteome Presentation Report",
    )
    ss = styles_mod.getSampleStyleSheet()
    h1 = styles_mod.ParagraphStyle(
        "H1",
        parent=ss["Heading1"],
        fontSize=16,
        leading=20,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=6,
    )
    h2 = styles_mod.ParagraphStyle(
        "H2",
        parent=ss["Heading2"],
        fontSize=12.5,
        leading=16,
        textColor=colors.HexColor("#1e3a8a"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body = styles_mod.ParagraphStyle(
        "Body",
        parent=ss["BodyText"],
        fontSize=9.3,
        leading=13,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=5,
    )
    small = styles_mod.ParagraphStyle(
        "Small",
        parent=ss["BodyText"],
        fontSize=8.0,
        leading=10.5,
        textColor=colors.HexColor("#475569"),
    )

    story: list[Any] = []
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    story.append(
        platypus.Paragraph(
            f"<b>Proteome-Wide Epitope Presentation Report: {escape(result.sample_id)}</b>",
            h1,
        )
    )
    story.append(
        platypus.Paragraph(
            f"Mode: <b>{escape(result.mode)}</b> &nbsp;|&nbsp; Generated {stamp} by <code>topiary proteome-report</code>",
            small,
        )
    )
    story.append(platypus.Spacer(1, 0.1 * units.inch))

    summary_rows = [
        ["Metric", "Value"],
        ["Sample Identifier", result.sample_id],
        ["Total Candidate Peptides", f"{result.n_rows:,}"],
        ["Unique Genes", f"{result.n_genes:,}"],
        [
            "Mass Spectrometry Detected Ligands (Prevalence)",
            f"{result.n_ms_hits:,} ({result.prevalence_pct:.3f}%)"
            if result.mode == "ms_validated"
            else "Prediction-only (no mass spectrometry labels)",
        ],
        [
            "Flagged Functional MHC LOH Alleles",
            ", ".join(result.flagged_loh_alleles) if result.flagged_loh_alleles else "None detected",
        ],
    ]
    if result.tryptic_qc is not None:
        tqc = result.tryptic_qc
        status = "FLAGGED TRYPTIC CARRYOVER" if tqc.flagged_tryptic_carryover else "Clean"
        summary_rows.append([
            "Non-Binder and Tryptic Carryover QC",
            f"{status} ({tqc.nonbinder_pct:.1f}% >{tqc.nonbinder_rank_cutoff:.0f}% rank; "
            f"{tqc.full_tryptic_pct:.1f}% full-tryptic)",
        ])

    tbl = platypus.Table(summary_rows, colWidths=[2.7 * units.inch, 4.4 * units.inch])
    tbl.setStyle(
        platypus.TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.8),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f8fafc"), colors.white]),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
            ("PADDING", (0, 0), (-1, -1), 5),
        ])
    )
    story.append(tbl)
    story.append(platypus.Spacer(1, 0.12 * units.inch))

    if result.allele_audit:
        story.append(
            platypus.Paragraph("1. Per-Allele Strong-Binder Recovery and Functional MHC LOH Audit", h2)
        )
        arows = [
            ["Allele", "Locus", "Top-0.1% Rec.", "vs. Best Ref.", "vs. Locus", "Hits (%)", "9-mer P2 / P9", "Status"]
        ]
        for r in result.allele_audit:
            arows.append([
                r.allele,
                r.locus,
                f"{r.recovery_top01_pct:.2f}%",
                f"{r.vs_best_ab_ratio:.2f}x",
                f"{r.vs_same_locus_ratio:.2f}x",
                f"{r.total_hits:,} ({r.hit_share_pct:.1f}%)",
                f"{r.motif_p2} | {r.motif_p9}",
                "LOH" if r.flagged_loh else "Active",
            ])
        atbl = platypus.Table(
            arows,
            colWidths=[
                0.98 * units.inch,
                0.58 * units.inch,
                0.78 * units.inch,
                0.72 * units.inch,
                0.65 * units.inch,
                0.95 * units.inch,
                1.82 * units.inch,
                0.62 * units.inch,
            ],
        )
        atbl.setStyle(
            platypus.TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.6),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f8fafc"), colors.white]),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
                ("PADDING", (0, 0), (-1, -1), 3.5),
            ])
        )
        story.append(atbl)
        story.append(platypus.Spacer(1, 0.1 * units.inch))

    if result.predictor_metrics:
        story.append(
            platypus.Paragraph(
                f"2. Predictor Scoreboard (Raw AUPRC, Prevalence-Matched @{100 * target_prevalence:.2f}%, "
                f"AUROC, Top-{top_k} Precision)",
                h2,
            )
        )
        prows = [
            ["Predictor / Recipe", "Raw AUPRC", f"@{100 * target_prevalence:.2f}%", "AUROC", f"P@{top_k}", "CTA", "Cys@5%"]
        ]
        for r in result.predictor_metrics:
            prows.append([
                r.name,
                f"{r.auprc:.4f}",
                f"{r.auprc_prev_matched:.4f}",
                f"{r.auroc:.4f}",
                f"{r.precision_at_k:.1f}%",
                f"{r.cta_auprc:.3f}" if r.cta_auprc is not None else "-",
                f"{r.cys_top5_ratio:.2f}x" if r.cys_top5_ratio is not None else "-",
            ])
        ptbl = platypus.Table(
            prows,
            colWidths=[
                2.78 * units.inch,
                0.80 * units.inch,
                0.72 * units.inch,
                0.65 * units.inch,
                0.65 * units.inch,
                0.65 * units.inch,
                0.85 * units.inch,
            ],
            repeatRows=1,
        )
        ptbl.setStyle(
            platypus.TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f8fafc"), colors.white]),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
                ("PADDING", (0, 0), (-1, -1), 3.8),
            ])
        )
        story.append(ptbl)
        story.append(platypus.Spacer(1, 0.1 * units.inch))

    if result.figure_paths:
        story.append(
            platypus.Paragraph("3. Diagnostic Figures (Independent 300-DPI PNGs in figures/)", h2)
        )
        for fkey, fpath in result.figure_paths.items():
            if not fpath.exists():
                continue
            img = platypus.Image(str(fpath))
            max_w = 7.25 * units.inch
            max_h = 6.2 * units.inch
            ratio = min(max_w / max(img.imageWidth, 1), max_h / max(img.imageHeight, 1))
            img.drawWidth = img.imageWidth * ratio
            img.drawHeight = img.imageHeight * ratio
            story.append(
                platypus.KeepTogether([
                    img,
                    platypus.Paragraph(f"<i>Figure ({escape(fkey)}): {escape(fpath.name)}</i>", small),
                    platypus.Spacer(1, 0.14 * units.inch),
                ])
            )

    if top_candidates:
        crows = [["Rank", "Peptide", "Gene", "Best Allele", "TPM", "Score", "MS Hit"]]
        for idx, rec in enumerate(top_candidates[:20], 1):
            crows.append([
                str(idx),
                str(rec.get("peptide", "")),
                str(rec.get("gene", "-")),
                str(rec.get("allele", "-")),
                f"{float(rec.get('tpm', 0.0)):.1f}",
                f"{float(rec.get('score', 0.0)):.1f}",
                str(rec.get("ms_hit", "-")),
            ])
        ctbl = platypus.Table(
            crows,
            colWidths=[
                0.48 * units.inch,
                1.55 * units.inch,
                1.1 * units.inch,
                1.15 * units.inch,
                0.8 * units.inch,
                1.0 * units.inch,
                0.72 * units.inch,
            ],
            repeatRows=1,
        )
        ctbl.setStyle(
            platypus.TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f8fafc"), colors.white]),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cbd5e1")),
                ("PADDING", (0, 0), (-1, -1), 3.5),
            ])
        )
        story.append(
            platypus.KeepTogether([
                platypus.Paragraph("4. Top-Ranked Candidate Peptides Preview", h2),
                ctbl,
            ])
        )

    story.append(platypus.Spacer(1, 0.1 * units.inch))
    story.append(
        platypus.Paragraph(
            "Generated automatically by topiary proteome-report. All component figures are written "
            "individually as 300-DPI PNGs alongside proteome_report_summary.json.",
            body,
        )
    )
    doc.build(story)
    return pdf_path


# ---------------------------------------------------------------------------
# Public orchestrator
# ---------------------------------------------------------------------------


def generate_proteome_report(
    input_path: str | Path | ProteomeArchive,
    output_dir: str | Path,
    *,
    sample_id: str | None = None,
    ms_col: str | None = None,
    exclude_alleles: str | Sequence[str] | None = None,
    auto_loh: bool = True,
    target_prevalence: float = 0.0025,
    top_k: int = 500,
    dpi: int = 300,
) -> ProteomeReportResult:
    """Run full diagnostic analysis on a proteome archive or table and write PDF, PNGs, and JSON.

    Supports:
    - A :class:`~topiary.proteome.ProteomeArchive` directory (streamed per
      allele in ``O(N_contexts)`` memory).
    - Any flat Parquet, TSV, or CSV proteome table (using PyArrow column
      projection on Parquet inputs so peak RAM stays well below 500 MB on
      multi-million-row tables, and automatically collapsing long
      ``(peptide, allele)`` materialized tables to per-predictor best-allele
      views).

    Parameters
    ----------
    input_path : str, Path, or ProteomeArchive
        Path to a ``ProteomeArchive`` directory or a Parquet/TSV/CSV table.
    output_dir : str or Path
        Destination directory where ``proteome_report.pdf``, ``figures/*.png``,
        and ``proteome_report_summary.json`` are written.
    sample_id : str, optional
        Display identifier for the sample or cohort (inferred from manifest or
        filename stem when omitted).
    ms_col : str, optional
        Explicit binary mass-spectrometry detection column name. Auto-detected
        when omitted.
    exclude_alleles : str or sequence of str, optional
        Additional MHC alleles to mask/exclude as LOH or unexpressed before
        ranking evaluation (canonicalized via ``mhcgnomes``).
    auto_loh : bool, default True
        When ``True`` and MS detections are present, automatically detects and
        masks severely depleted / functionally lost MHC alleles.
    target_prevalence : float, default 0.0025
        Reference prevalence (0.25%) for analytical prevalence-matched AUPRC
        and Top-k precision.
    top_k : int, default 500
        Top-k cutoff for precision@k evaluation.
    dpi : int, default 300
        Output resolution in dots per inch for component PNG figures.

    Returns
    -------
    ProteomeReportResult
    """
    load_report_dependencies()
    if not (0.0 < float(target_prevalence) < 1.0):
        raise ValueError(
            f"target_prevalence must be strictly between 0 and 1, got {target_prevalence!r}."
        )
    if int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k!r}.")
    if int(dpi) < 36:
        raise ValueError(f"dpi must be >= 36, got {dpi!r}.")

    in_path = input_path.root if isinstance(input_path, ProteomeArchive) else Path(input_path).expanduser()
    if not in_path.exists():
        raise FileNotFoundError(f"Proteome input path not found: {in_path}")

    out_dir = Path(output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"

    is_archive_dir = in_path.is_dir()
    if is_archive_dir:
        df_work, inferred_label = _load_archive_as_best_allele_wide(in_path, ms_col=ms_col)
    else:
        inferred_label = in_path.stem.replace("_full_proteome", "")
        if in_path.suffix.lower() in (".parquet", ".pq"):
            pq = importlib.import_module("pyarrow.parquet")
            avail_cols = pq.read_schema(in_path).names
            pre_schema = detect_proteome_columns(avail_cols, ms_col=ms_col)
            needed_cols = required_proteome_columns(pre_schema, available_columns=avail_cols)
            df_work = pd.read_parquet(in_path, columns=needed_cols) if needed_cols else pd.read_parquet(in_path)
        elif in_path.suffix.lower() == ".csv":
            df_work = pd.read_csv(in_path)
        else:
            df_work = pd.read_csv(in_path, sep="\t")
        pre_flat_schema = detect_proteome_columns(df_work, ms_col=ms_col)
        if pre_flat_schema.get("allele_col") == "allele":
            df_work = _collapse_long_table_to_wide_best_allele(df_work, schema=pre_flat_schema)

    label = sample_id or inferred_label
    schema = detect_proteome_columns(df_work, ms_col=ms_col)
    resolved_ms = schema["ms_col"]
    mode = (
        "ms_validated"
        if (resolved_ms is not None and not df_work.empty and int(df_work[resolved_ms].fillna(0).astype(int).sum()) > 0)
        else "prediction_only"
    )

    primary_el = None
    for pid in ("netmhcpan_el", "mhcflurry_pres", "mhcprime", "hlapollo", "bigmhc_el"):
        if pid in schema["predictors"]:
            primary_el = schema["predictors"][pid]
            break
    if primary_el is None and schema["predictors"]:
        primary_el = next(iter(schema["predictors"].values()))

    allele_audit: list[AlleleDepletionRecord] = []
    tryptic_qc: TrypticQcSummary | None = None
    flagged_loh: list[str] = []

    if mode == "ms_validated" and primary_el is not None and primary_el["allele_col"]:
        allele_audit = audit_allele_depletion(
            df_work,
            allele_col=primary_el["allele_col"],
            rank_col=primary_el["rank_col"],
            ms_col=resolved_ms,
            tpm_col=schema.get("tpm_col"),
            cta_col=schema.get("cta_col"),
            peptide_col=schema["peptide_col"],
        )
        if auto_loh:
            flagged_loh.extend(r.allele for r in allele_audit if r.flagged_loh)
        tryptic_qc = audit_tryptic_contamination(
            df_work,
            peptide_col=schema["peptide_col"],
            n_flank_col=schema.get("n_flank_col"),
            rank_col=primary_el["rank_col"],
            ms_col=resolved_ms,
            gene_col=schema.get("gene_col"),
            cta_col=schema.get("cta_col"),
        )

    for norm_al in normalize_excluded_alleles(exclude_alleles):
        if norm_al not in flagged_loh:
            flagged_loh.append(norm_al)

    # Evaluate germline baseline BEFORE LOH masking so we never duplicate multi-million-row tables
    predictor_metrics: list[PredictorMetricRecord] = []
    germline_metrics: list[PredictorMetricRecord] = []
    if mode == "ms_validated" and flagged_loh:
        germline_metrics, _ = evaluate_proteome_predictors(
            df_work,
            schema=schema,
            ms_col=resolved_ms,
            target_prevalence=target_prevalence,
            top_k=top_k,
        )

    if flagged_loh:
        if is_archive_dir:
            # Re-stream active alleles on ProteomeArchive so peptides whose germline best
            # allele was LOH properly fall back to their best remaining active allele;
            # mask any predictor with zero remaining active alleles to non-binder values.
            df_eval, _ = _load_archive_as_best_allele_wide(
                in_path,
                ms_col=ms_col,
                exclude_alleles=flagged_loh,
            )
            schema = detect_proteome_columns(df_eval, ms_col=ms_col)
            # If every allele of a predictor was excluded, keep row count intact via masking on df_work
            if not schema["predictors"] and detect_proteome_columns(df_work, ms_col=ms_col)["predictors"]:
                df_eval = mask_loh_alleles(
                    df_work,
                    flagged_loh,
                    predictor_specs=list(detect_proteome_columns(df_work, ms_col=ms_col)["predictors"].values()),
                    inplace=True,
                )
                schema = detect_proteome_columns(df_eval, ms_col=ms_col)
        else:
            df_eval = mask_loh_alleles(
                df_work,
                flagged_loh,
                predictor_specs=list(schema["predictors"].values()),
                inplace=True,
            )
    else:
        df_eval = df_work

    if mode == "ms_validated":
        predictor_metrics, score_vectors = evaluate_proteome_predictors(
            df_eval,
            schema=schema,
            ms_col=resolved_ms,
            target_prevalence=target_prevalence,
            top_k=top_k,
        )
    else:
        score_vectors = build_standard_score_vectors(df_eval, schema=schema)

    ba_rank_col = (
        schema["predictors"]["netmhcpan_ba"]["rank_col"]
        if "netmhcpan_ba" in schema["predictors"]
        else (
            schema["predictors"]["mhcflurry_ba"]["rank_col"]
            if "mhcflurry_ba" in schema["predictors"]
            else None
        )
    )
    chemistry_bias = audit_chemistry_bias(
        df_eval,
        peptide_col=schema["peptide_col"],
        ba_rank_col=ba_rank_col,
        ms_col=resolved_ms if mode == "ms_validated" else None,
        cta_col=schema.get("cta_col"),
        score_vectors=score_vectors,
    )

    figure_paths = render_proteome_figures(
        df_eval,
        schema=schema,
        sample_id=label,
        fig_dir=fig_dir,
        allele_audit=allele_audit,
        tryptic_qc=tryptic_qc,
        predictor_metrics=predictor_metrics,
        germline_metrics=germline_metrics,
        chemistry_bias=chemistry_bias,
        score_vectors=score_vectors,
        target_prevalence=target_prevalence,
        dpi=dpi,
    )

    # Extract top-20 ranked candidates from best available score vector
    top_candidates: list[dict[str, Any]] = []
    primary_score_name = (
        predictor_metrics[0].name
        if predictor_metrics
        else (
            "Open-Source Default (MHCflurry x MHCPrime)"
            if "Open-Source Default (MHCflurry x MHCPrime)" in score_vectors
            else next(iter(score_vectors), None)
        )
    )
    if primary_score_name is not None and not df_eval.empty:
        sc = np.nan_to_num(np.asarray(score_vectors[primary_score_name], dtype=np.float64), nan=-1e12)
        top_idx = np.argsort(-sc, kind="mergesort")[:20]
        gcol = schema.get("gene_col")
        tcol = schema.get("tpm_col")
        active_primary = None
        for pid in ("netmhcpan_el", "mhcflurry_pres", "mhcprime", "hlapollo", "bigmhc_el"):
            if pid in schema["predictors"]:
                active_primary = schema["predictors"][pid]
                break
        if active_primary is None and schema["predictors"]:
            active_primary = next(iter(schema["predictors"].values()))
        acol = active_primary["allele_col"] if active_primary is not None else None
        for i in top_idx:
            row = df_eval.iloc[int(i)]
            tpm_raw = row[tcol] if (tcol and tcol in df_eval.columns) else 0.0
            tpm_num = float(tpm_raw) if pd.notna(tpm_raw) and np.isfinite(float(tpm_raw)) else 0.0
            top_candidates.append({
                "peptide": str(row[schema["peptide_col"]]),
                "gene": str(row[gcol]) if (gcol and gcol in df_eval.columns and pd.notna(row[gcol])) else "-",
                "allele": str(row[acol]) if (acol and acol in df_eval.columns and pd.notna(row[acol]) and str(row[acol])) else "-",
                "tpm": tpm_num,
                "score": float(sc[int(i)]),
                "ms_hit": (
                    "Yes"
                    if (mode == "ms_validated" and int(row[resolved_ms]) == 1)
                    else ("No" if mode == "ms_validated" else "-")
                ),
            })

    cta_col = schema.get("cta_col")
    noncta = _noncta_mask(df_eval, cta_col)
    nc_df = df_eval.loc[noncta]
    n_ms_hits = int(nc_df[resolved_ms].fillna(0).astype(int).sum()) if mode == "ms_validated" else 0
    prev_pct = round(100.0 * n_ms_hits / max(len(nc_df), 1), 4) if mode == "ms_validated" else 0.0
    gcol_cnt = schema.get("gene_id_col") or schema.get("gene_col")
    n_genes = int(df_eval[gcol_cnt].nunique()) if (gcol_cnt and gcol_cnt in df_eval.columns) else 0

    pdf_path = out_dir / "proteome_report.pdf"
    json_path = out_dir / "proteome_report_summary.json"
    result = ProteomeReportResult(
        sample_id=label,
        mode=mode,
        output_dir=out_dir,
        pdf_path=pdf_path,
        summary_json_path=json_path,
        figure_paths=figure_paths,
        n_rows=int(len(df_eval)),
        n_genes=n_genes,
        n_ms_hits=n_ms_hits,
        prevalence_pct=prev_pct,
        flagged_loh_alleles=tuple(flagged_loh),
        allele_audit=tuple(allele_audit),
        tryptic_qc=tryptic_qc,
        predictor_metrics=tuple(predictor_metrics),
        germline_predictor_metrics=tuple(germline_metrics),
        chemistry_bias=tuple(chemistry_bias),
    )
    build_proteome_pdf(
        pdf_path,
        result=result,
        top_candidates=top_candidates,
        target_prevalence=target_prevalence,
        top_k=top_k,
    )
    write_json_atomic(result.to_dict(), json_path)
    logger.info("Generated proteome report (%s) -> %s", mode, pdf_path)
    return result
