"""Stage 3: Local (mhctools.hardware) and cloud (runplz) multi-wave scoring, prefiltering, and calibration (#956).

Executes pMHC and antigen-processing predictor waves with:

- Exact per-predictor capability envelopes and flank deduplication.
- Single-pass multi-mode cleavage scoring (``predict_multi_mode`` in
  ``mhctools>=4.52.23``) for Pepsickle.
- Overhang precursor capping (``<= 17`` aa) for DeepTAP.
- On-the-fly 10,000-peptide reference-proteome ``%Rank`` calibration via
  ``mhctools.rank_calibration`` for probability/logit models and arbitrary or
  non-human alleles.
- Class I prefilter union (``min(pres_pr, ba_pr) <= threshold`` across all
  distinct contexts + ``always_include`` forced retention) and label-blind
  candidate-allele masks for slow flanked models.
- Incremental per-wave atomic Parquet persistence and ``runplz`` multi-wave
  cloud dispatch.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import importlib
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .archive import (
    calibration_parquet_path,
    compute_missing_keys,
    existing_key_frame,
    merge_parquet_incremental,
    pmhc_parquet_path,
    processing_parquet_path,
    write_parquet_atomic,
)
from .corpus import sample_reference_peptides
from .planning import (
    CONTAINER_WAVES,
    PredictorCapability,
    filter_contexts_for_capability,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WaveExecutionSpec:
    """Declarative ``runplz`` container wave specification for one predictor group."""

    wave_name: str
    predictors: tuple[str, ...]
    base_image: str
    gpu: str | None
    memory_gb: int
    cpu: int
    pip_packages: tuple[str, ...]
    env: dict[str, str]
    cwd: str | None = None
    n_shards: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "wave_name": self.wave_name,
            "predictors": list(self.predictors),
            "base_image": self.base_image,
            "gpu": self.gpu,
            "memory_gb": self.memory_gb,
            "cpu": self.cpu,
            "pip_packages": list(self.pip_packages),
            "env": dict(self.env),
            "cwd": self.cwd,
            "n_shards": self.n_shards,
        }


def build_runplz_wave_specs(
    waves: Mapping[str, tuple[str, ...]],
    *,
    n_inputs: int,
    shard_size: int = 100_000,
) -> list[WaveExecutionSpec]:
    """Build conflict-free ``runplz`` wave container specs for *waves*."""
    if shard_size < 1:
        raise ValueError(f"shard_size must be >= 1, got {shard_size!r}.")
    n_shards = max(1, math.ceil(max(1, n_inputs) / shard_size))
    specs: list[WaveExecutionSpec] = []
    for wave_name, pred_names in waves.items():
        cfg = CONTAINER_WAVES.get(wave_name, CONTAINER_WAVES["proc_cpu"])
        specs.append(
            WaveExecutionSpec(
                wave_name=wave_name,
                predictors=tuple(pred_names),
                base_image=str(cfg["base_image"]),
                gpu=cfg.get("gpu"),
                memory_gb=int(cfg["memory_gb"]),
                cpu=int(cfg["cpu"]),
                pip_packages=tuple(cfg.get("pip_packages", ())),
                env=dict(cfg.get("env", {})),
                cwd=cfg.get("cwd"),
                n_shards=n_shards,
            )
        )
    return specs


def instantiate_mhctools_predictor(
    capability: PredictorCapability,
    alleles: Sequence[str],
    *,
    live_predictor: Any | None = None,
    dtu_cache: str | Path | None = None,
    netmhcpan_tarball: str | Path | None = None,
) -> Any:
    """Return *live_predictor* or instantiate the matching ``mhctools`` predictor."""
    if live_predictor is not None:
        return live_predictor

    from mhctools.cli import args as mhctools_cli_args

    name = capability.mhctools_name
    if capability.name == "mhcflurry-no-flank":
        from mhctools import MHCflurry

        # Flank suppression is enforced at call time via capability.use_flanks=False.
        return MHCflurry(alleles=list(alleles))

    if name == "pepsickle":
        from mhctools import Pepsickle

        try:
            return Pepsickle(human_only=True)
        except TypeError:
            return Pepsickle()

    if name == "deeptap":
        from mhctools import DeepTAP

        return DeepTAP()

    if name == "eramer":
        from mhctools import ERAMER

        return ERAMER()

    if name == "human-tapsmm":
        from mhctools import HumanTAPSMM

        return HumanTAPSMM()

    if name == "mouse-tapsmm":
        from mhctools import MouseTAPSMM

        return MouseTAPSMM()

    if name == "netcleave-i":
        from mhctools import NetCleave_I

        return NetCleave_I()

    if name == "merops":
        from mhctools import MeropsCtslPWM

        return MeropsCtslPWM()

    predictor_registry = getattr(mhctools_cli_args, "_PREDICTORS", None) or getattr(
        mhctools_cli_args, "mhc_predictors", {}
    )
    ctor = predictor_registry.get(name)
    if ctor is None:
        raise ValueError(
            f"Cannot instantiate mhctools predictor {name!r} (not registered in installed mhctools)."
        )
    if capability.is_allele_dependent:
        return ctor(alleles=list(alleles))
    return ctor()


def _column_prefix_for(capability: PredictorCapability) -> str:
    name = capability.name
    if name == "mhcflurry":
        return "mhcflurry"
    if name == "mhcflurry-no-flank":
        return "mhcflurry_no_flank"
    if name.startswith("netmhcpan"):
        return "netmhcpan"
    if name.startswith("netmhciipan"):
        return "netmhciipan"
    return name.replace("-", "_")


def _predict_pepsickle_multi_mode(
    predictor: Any,
    input_df: pd.DataFrame,
) -> pd.DataFrame:
    """Run single-pass 4-mode Pepsickle scoring when ``predict_multi_mode`` is available."""
    modes = ("cterm", "nterm_cterm", "internal_survival", "cterm_max_internal")
    peptides = input_df["peptide"].tolist()
    n_flanks = input_df["n_flank"].tolist()
    c_flanks = input_df["c_flank"].tolist()

    out = input_df[["peptide", "n_flank", "c_flank"]].copy()
    multi_fn = getattr(predictor, "predict_multi_mode", None)
    if callable(multi_fn):
        mode_results = multi_fn(peptides, modes=modes, n_flanks=n_flanks, c_flanks=c_flanks)
        for mode in modes:
            results = mode_results.get(mode, [])
            scores = _extract_first_scores(results, len(peptides))
            out[f"pepsickle_human_{mode}"] = scores
        return out

    # Fallback for older mhctools or stub predictors without predict_multi_mode
    results = _call_predictor_batch(predictor, peptides, n_flanks=n_flanks, c_flanks=c_flanks)
    out["pepsickle_human_cterm"] = _extract_first_scores(results, len(peptides))
    return out


def _predict_precursor_overhangs(
    predictor: Any,
    input_df: pd.DataFrame,
    capability: PredictorCapability,
) -> pd.DataFrame:
    """Run precursor-overhang scoring (DeepTAP / ERAMER / TAPSMM) with ``max_precursor_length`` capping."""
    peptides = input_df["peptide"].tolist()
    n_flanks = input_df["n_flank"].tolist() if "n_flank" in input_df.columns else [""] * len(peptides)

    out = input_df[["peptide", "n_flank", "c_flank"]].copy() if capability.uses_flanking_sequences else input_df[["peptide"]].copy()
    prefix = _column_prefix_for(capability)
    max_prec = capability.max_precursor_length

    # Compute k=0 score (mature peptide) and max over k=0..flank_radius_n within max_precursor_length
    k0_scores = np.full(len(peptides), np.nan, dtype="float64")
    k0_indices = [
        i for i, p in enumerate(peptides)
        if (max_prec is None or len(p) <= max_prec)
        and (capability.name != "eramer" or len(p) >= 9)
    ]
    if k0_indices:
        k0_peps = [peptides[i] for i in k0_indices]
        k0_res = _call_predictor_batch(predictor, k0_peps)
        vals = _extract_first_scores(k0_res, len(k0_peps))
        for idx, val in zip(k0_indices, vals, strict=True):
            k0_scores[idx] = val

    # Overhang expansion capped cleanly at max_precursor_length (e.g. DeepTAP <= 17, ERAMER <= 16)
    max_scores = k0_scores.copy()
    if capability.flank_radius_n > 0:
        overhang_peps: list[str] = []
        overhang_row_idx: list[int] = []
        for i, (pep, nf) in enumerate(zip(peptides, n_flanks, strict=True)):
            max_k = min(capability.flank_radius_n, len(nf))
            for k in range(1, max_k + 1):
                prec = nf[-k:] + pep
                if max_prec is not None and len(prec) > max_prec:
                    continue
                overhang_peps.append(prec)
                overhang_row_idx.append(i)
        if overhang_peps:
            ov_res = _call_predictor_batch(predictor, overhang_peps)
            ov_vals = _extract_first_scores(ov_res, len(overhang_peps))
            for idx, val in zip(overhang_row_idx, ov_vals, strict=True):
                if np.isfinite(val):
                    if np.isnan(max_scores[idx]) or val > max_scores[idx]:
                        max_scores[idx] = val

    if capability.name == "eramer":
        out["eramer_internal"] = k0_scores
        out["eramer_prec"] = max_scores
    elif capability.name in ("human-tapsmm", "mouse-tapsmm"):
        out["tapsmm_k0"] = k0_scores
        out["tapsmm_max_k0_4"] = max_scores
    elif capability.name == "deeptap":
        out["deeptap_k0"] = k0_scores
        out["deeptap_max_k0_4"] = max_scores
    else:
        out[f"{prefix}_k0"] = k0_scores
        out[f"{prefix}_max_overhang"] = max_scores
    return out


def _call_predictor_batch(
    predictor: Any,
    peptides: Sequence[str],
    *,
    n_flanks: Sequence[str] | None = None,
    c_flanks: Sequence[str] | None = None,
    alleles: Sequence[str] | None = None,
) -> Any:
    """Invoke a predictor's ``predict`` / ``predict_peptides`` method with flank context when supported."""
    predict_fn = getattr(predictor, "predict", None) or getattr(predictor, "predict_peptides", None)
    if not callable(predict_fn):
        raise TypeError(f"Predictor {predictor!r} does not implement predict() or predict_peptides().")

    kwargs: dict[str, Any] = {}
    if n_flanks is not None and c_flanks is not None:
        kwargs["n_flanks"] = list(n_flanks)
        kwargs["c_flanks"] = list(c_flanks)
    if alleles is not None:
        # Some predictors take alleles at construction time, others accept alleles= at call time.
        try:
            return predict_fn(list(peptides), alleles=list(alleles), **kwargs)
        except TypeError:
            pass
    if kwargs:
        try:
            return predict_fn(list(peptides), **kwargs)
        except TypeError:
            pass
    return predict_fn(list(peptides))


def _extract_first_scores(results: Any, n_expected: int) -> np.ndarray:
    """Extract float64 scores aligned with *n_expected* inputs from PeptideResult list or DataFrame."""
    scores = np.full(n_expected, np.nan, dtype="float64")
    if isinstance(results, pd.DataFrame):
        col = "score" if "score" in results.columns else ("value" if "value" in results.columns else None)
        if col is not None:
            vals = pd.to_numeric(results[col], errors="coerce").to_numpy(dtype="float64")
            n = min(n_expected, len(vals))
            scores[:n] = vals[:n]
        return scores

    for idx, item in enumerate(results):
        if idx >= n_expected:
            break
        if isinstance(item, (int, float, np.floating)):
            scores[idx] = float(item)
            continue
        preds = getattr(item, "preds", None)
        if preds:
            for p in preds:
                val = getattr(p, "score", None)
                if val is None:
                    val = getattr(p, "value", None)
                if val is not None and np.isfinite(float(val)):
                    scores[idx] = float(val)
                    break
        else:
            val = getattr(item, "score", None)
            if val is None:
                val = getattr(item, "value", None)
            if val is not None and np.isfinite(float(val)):
                scores[idx] = float(val)
    return scores


def _results_to_pmhc_dataframe(
    results: Any,
    input_df: pd.DataFrame,
    capability: PredictorCapability,
    alleles: Sequence[str],
    calibrator: Any | None = None,
) -> pd.DataFrame:
    """Normalize predictor outputs into the canonical wide per-(peptide[, flanks], allele) DataFrame."""
    use_flanks = capability.uses_flanking_sequences
    key_cols = ["peptide", "n_flank", "c_flank", "allele"] if use_flanks else ["peptide", "allele"]

    # Fast path when a stub or predictor directly returns a DataFrame
    if isinstance(results, pd.DataFrame):
        df = results.copy().reset_index(drop=True)
        for col in key_cols:
            if col not in df.columns and col in input_df.columns:
                df[col] = input_df[col]
        return _apply_calibrator_to_frame(df, capability, calibrator)

    # Convert PeptideResult / Prediction sequence into canonical columns
    by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    peptides = input_df["peptide"].tolist()
    n_flanks = input_df["n_flank"].tolist() if use_flanks else [""] * len(peptides)
    c_flanks = input_df["c_flank"].tolist() if use_flanks else [""] * len(peptides)

    for idx, item in enumerate(results):
        preds = getattr(item, "preds", None)
        if preds is None:
            preds = [item]
        pep_default = peptides[idx] if idx < len(peptides) else getattr(item, "peptide", "")
        nf_default = n_flanks[idx] if idx < len(n_flanks) else ""
        cf_default = c_flanks[idx] if idx < len(c_flanks) else ""
        for pred in preds:
            pep = str(getattr(pred, "peptide", None) or pep_default)
            allele = str(getattr(pred, "allele", None) or (alleles[0] if len(alleles) == 1 else ""))
            key = (pep, nf_default, cf_default, allele) if use_flanks else (pep, allele)
            row = by_key.get(key)
            if row is None:
                row = (
                    {"peptide": pep, "n_flank": nf_default, "c_flank": cf_default, "allele": allele}
                    if use_flanks
                    else {"peptide": pep, "allele": allele}
                )
                by_key[key] = row
            kind_str = str(getattr(pred, "kind", "") or "")
            score = getattr(pred, "score", None)
            val = getattr(pred, "value", None)
            pr = getattr(pred, "percentile_rank", None)
            _assign_canonical_prediction_fields(row, capability, kind_str, score, val, pr)

    out = pd.DataFrame(list(by_key.values())) if by_key else pd.DataFrame(columns=key_cols)
    return _apply_calibrator_to_frame(out, capability, calibrator)


def _assign_canonical_prediction_fields(
    row: dict[str, Any],
    capability: PredictorCapability,
    kind_str: str,
    score: Any,
    value: Any,
    percentile_rank: Any,
) -> None:
    """Map one mhctools ``Prediction`` onto canonical proteome archive columns."""
    name = capability.name
    kind_lower = kind_str.lower()

    def _f(x: Any) -> float:
        if x is None:
            return float("nan")
        try:
            v = float(x)
            return v if math.isfinite(v) else float("nan")
        except (TypeError, ValueError):
            return float("nan")

    if name == "mhcflurry":
        if "affinity" in kind_lower:
            row["mhcflurry_ba"] = _f(value if value is not None else score)
            row["mhcflurry_ba_pr"] = _f(percentile_rank)
        elif "processing" in kind_lower:
            row["mhcflurry_proc"] = _f(score if score is not None else value)
        else:
            row["mhcflurry_pres"] = _f(score if score is not None else value)
            row["mhcflurry_pres_pr"] = _f(percentile_rank)
    elif name == "mhcflurry-no-flank":
        if "affinity" in kind_lower:
            row["mhcflurry_ba_no_flank"] = _f(value if value is not None else score)
            row["mhcflurry_ba_no_flank_pr"] = _f(percentile_rank)
        elif "processing" in kind_lower:
            row["mhcflurry_proc_no_flank"] = _f(score if score is not None else value)
        else:
            row["mhcflurry_pres_no_flank"] = _f(score if score is not None else value)
            row["mhcflurry_pres_no_flank_pr"] = _f(percentile_rank)
    elif name.startswith("netmhcpan"):
        if "affinity" in kind_lower or name.endswith("-ba"):
            row["netmhcpan_ba"] = _f(value if value is not None else score)
            row["netmhcpan_ba_pr"] = _f(percentile_rank)
        else:
            row["netmhcpan_el"] = _f(score if score is not None else value)
            row["netmhcpan_el_pr"] = _f(percentile_rank)
    elif name == "mhcprime":
        row["mhcprime_score"] = _f(score if score is not None else value)
        row["mhcprime_pr"] = _f(percentile_rank)
    elif name == "bigmhc-el":
        row["bigmhc_el"] = _f(score if score is not None else value)
        if percentile_rank is not None:
            row["bigmhc_el_pr"] = _f(percentile_rank)
    elif name == "bigmhc-im":
        row["bigmhc_im"] = _f(score if score is not None else value)
    elif name == "caphla-el":
        row["caphla_el"] = _f(score if score is not None else value)
        if percentile_rank is not None:
            row["caphla_el_pr"] = _f(percentile_rank)
    elif name == "caphla-ba":
        row["caphla_ba"] = _f(value if value is not None else score)
    elif name == "hlapollo":
        row["hlapollo_logit"] = _f(score if score is not None else value)
        if percentile_rank is not None:
            row["hlapollo_global_pr"] = _f(percentile_rank)
    else:
        prefix = _column_prefix_for(capability)
        if "affinity" in kind_lower:
            row[f"{prefix}_ba"] = _f(value if value is not None else score)
            if percentile_rank is not None:
                row[f"{prefix}_ba_pr"] = _f(percentile_rank)
        else:
            row[f"{prefix}_score"] = _f(score if score is not None else value)
            if percentile_rank is not None:
                row[f"{prefix}_pr"] = _f(percentile_rank)


def _primary_score_and_rank_columns(capability: PredictorCapability, df: pd.DataFrame) -> tuple[str | None, str | None]:
    name = capability.name
    if name == "bigmhc-el":
        return ("bigmhc_el" if "bigmhc_el" in df.columns else None), "bigmhc_el_pr"
    if name == "caphla-el":
        return ("caphla_el" if "caphla_el" in df.columns else None), "caphla_el_pr"
    if name == "hlapollo":
        return ("hlapollo_logit" if "hlapollo_logit" in df.columns else None), "hlapollo_per_allele_pr"
    prefix = _column_prefix_for(capability)
    score_col = next(
        (c for c in (f"{prefix}_score", f"{prefix}_el", f"{prefix}_pres") if c in df.columns),
        None,
    )
    pr_col = f"{prefix}_pr" if score_col else None
    return score_col, pr_col


def _apply_calibrator_to_frame(
    df: pd.DataFrame,
    capability: PredictorCapability,
    calibrator: Any | None,
) -> pd.DataFrame:
    if calibrator is None or df.empty:
        return df
    score_col, pr_col = _primary_score_and_rank_columns(capability, df)
    if score_col is None or pr_col is None:
        return df
    out = df.copy()
    ranks = [
        calibrator.percentile_rank(
            None if pd.isna(sc) else float(sc),
            allele=str(al),
        )
        for sc, al in zip(
            out[score_col].tolist(),
            out["allele"].tolist() if "allele" in out.columns else [""] * len(out),
            strict=True,
        )
    ]
    out[pr_col] = pd.to_numeric(ranks, errors="coerce").astype("float64")
    return out


def calibrate_predictor_on_proteome(
    predictor: Any,
    capability: PredictorCapability,
    contexts_df: pd.DataFrame,
    alleles: Sequence[str],
    *,
    archive_dir: str | Path | None = None,
    n_peptides: int = 10_000,
    seed: int = 42,
) -> tuple[Any | None, pd.DataFrame | None]:
    """Fit an on-the-fly per-allele ``RankCalibrator`` on *n_peptides* sampled from the target proteome.

    Persists ``calibration/<predictor>_ref10k.parquet`` when *archive_dir* is
    supplied so per-allele ``%Rank`` calibration is reproducible across
    unlisted human alleles and non-human alleles (DLA, H-2, Mamu, BoLA).
    """
    if not capability.is_allele_dependent or not alleles or contexts_df.empty:
        return None, None

    eligible_df, _ = filter_contexts_for_capability(contexts_df, capability)
    if eligible_df.empty:
        return None, None
    ref_input = eligible_df.copy()
    if "n_flank" not in ref_input.columns:
        ref_input["n_flank"] = ""
    if "c_flank" not in ref_input.columns:
        ref_input["c_flank"] = ""
    sample_df = sample_reference_peptides(ref_input, n_peptides=n_peptides, seed=seed)
    if sample_df.empty:
        return None, None

    raw_res = _call_predictor_batch(
        predictor,
        sample_df["peptide"].tolist(),
        n_flanks=sample_df["n_flank"].tolist() if capability.uses_flanking_sequences else None,
        c_flanks=sample_df["c_flank"].tolist() if capability.uses_flanking_sequences else None,
        alleles=alleles,
    )
    ref_scored = _results_to_pmhc_dataframe(raw_res, sample_df, capability, alleles, calibrator=None)
    score_col, _ = _primary_score_and_rank_columns(capability, ref_scored)
    if score_col is None or ref_scored.empty or "allele" not in ref_scored.columns:
        return None, None

    scores_by_allele: dict[str, np.ndarray] = {}
    for allele_val, grp in ref_scored.groupby("allele", sort=False):
        vals = pd.to_numeric(grp[score_col], errors="coerce").dropna().to_numpy(dtype="float64")
        vals = vals[np.isfinite(vals)]
        if vals.size > 0:
            scores_by_allele[str(allele_val)] = vals
    if not scores_by_allele:
        return None, None

    calibrator = _fit_rank_calibrator_from_scores(
        scores_by_allele,
        model_name=capability.name,
        n_peptides=len(sample_df),
        seed=seed,
    )
    if archive_dir is not None:
        write_parquet_atomic(ref_scored, calibration_parquet_path(archive_dir, capability.name))
    return calibrator, ref_scored


class _EmpiricalRankCalibrator:
    """Fallback empirical quantile ``%Rank`` calibrator when ``mhctools.rank_calibration`` is absent."""

    def __init__(
        self,
        scores_by_allele: Mapping[str, np.ndarray],
        *,
        model_name: str,
    ) -> None:
        self.model_name = model_name
        self._sorted_by_allele: dict[str, np.ndarray] = {
            str(al): np.sort(np.asarray(vals, dtype="float64"))
            for al, vals in scores_by_allele.items()
            if len(vals) > 0
        }
        pooled = np.concatenate(list(self._sorted_by_allele.values()))
        self._pooled = np.sort(pooled)

    def percentile_rank(self, score: float | None, allele: str = "") -> float | None:
        if score is None or not math.isfinite(float(score)):
            return None
        arr = self._sorted_by_allele.get(str(allele), self._pooled)
        if arr.size == 0:
            return None
        val = float(score)
        right = int(np.searchsorted(arr, val, side="right"))
        left = int(np.searchsorted(arr, val, side="left"))
        n_greater = int(arr.size) - right
        n_equal = right - left
        return min(100.0, max(0.0, 100.0 * (n_greater + 0.5 * n_equal) / float(arr.size)))


def _fit_rank_calibrator_from_scores(
    scores_by_allele: Mapping[str, np.ndarray],
    *,
    model_name: str,
    n_peptides: int,
    seed: int,
) -> Any:
    """Delegate to ``mhctools.rank_calibration.RankCalibrator`` when available, else empirical quantiles."""
    try:
        rc = importlib.import_module("mhctools.rank_calibration")
        DEFAULT_RANK_GRID = rc.DEFAULT_RANK_GRID
        RankCalibrator = rc.RankCalibrator
        build_allele_rank_table = rc.build_allele_rank_table
    except ImportError:
        return _EmpiricalRankCalibrator(scores_by_allele, model_name=model_name)

    fit_fn = getattr(RankCalibrator, "fit_from_scores", None)
    if callable(fit_fn):
        return fit_fn(
            scores_by_allele,
            model_name=model_name,
            source=f"topiary proteome ref{n_peptides} (seed={seed})",
            seed=seed,
        )
    tables = {
        allele: build_allele_rank_table(vals, rank_grid=DEFAULT_RANK_GRID)
        for allele, vals in scores_by_allele.items()
    }
    pooled = np.concatenate(list(scores_by_allele.values()))
    return RankCalibrator(
        model_name=model_name,
        rank_grid=DEFAULT_RANK_GRID,
        alleles=tables,
        pooled_fallback=build_allele_rank_table(pooled, rank_grid=DEFAULT_RANK_GRID),
        source=f"topiary proteome ref{n_peptides} (seed={seed})",
        n_peptides_per_allele=n_peptides,
        seed=seed,
    )


def apply_prefilter(
    contexts_df: pd.DataFrame,
    prefilter_pmhc_df: pd.DataFrame,
    *,
    max_rank: float,
    always_include_peptides: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter contexts using the Class I presentation+affinity rank union across all flanking contexts.

    Retains a context if ANY allele passes
    ``min(pres_pr, ba_pr) <= max_rank`` (preventing un-alkylated MS Cysteine
    bias from dropping genuine binders) OR if the peptide is marked
    ``always_include``. Screens across all distinct flanking contexts so
    peptides passing in an alternate isoform context are never dropped.
    """
    if max_rank <= 0.0:
        raise ValueError(f"prefilter max_rank must be > 0, got {max_rank!r}.")
    if contexts_df.empty:
        return contexts_df.copy(), {"n_before": 0, "n_after": 0, "n_always_included": 0}

    always_set = (
        {str(p).strip().upper() for p in always_include_peptides if str(p).strip()}
        if always_include_peptides is not None
        else set()
    )
    if "always_include" in contexts_df.columns:
        always_mask = contexts_df["always_include"].fillna(False).astype(bool) | contexts_df["peptide"].isin(always_set)
    else:
        always_mask = contexts_df["peptide"].isin(always_set)

    rank_cols = [
        c for c in prefilter_pmhc_df.columns
        if c.endswith("_pr") or c == "percentile_rank"
    ]
    passing_peptides: set[str] = set()
    if rank_cols and not prefilter_pmhc_df.empty:
        rank_mat = prefilter_pmhc_df[rank_cols].apply(pd.to_numeric, errors="coerce")
        min_rank = rank_mat.min(axis=1, skipna=True)
        passing_rows = prefilter_pmhc_df.loc[min_rank <= float(max_rank)]
        passing_peptides = set(passing_rows["peptide"].tolist())

    keep_mask = contexts_df["peptide"].isin(passing_peptides) | always_mask
    filtered = contexts_df.loc[keep_mask].reset_index(drop=True)
    stats = {
        "max_rank": float(max_rank),
        "rank_columns_checked": rank_cols,
        "n_before": int(len(contexts_df)),
        "n_after": int(len(filtered)),
        "n_passing_peptides": len(passing_peptides),
        "n_always_included": int(always_mask.sum()),
    }
    return filtered, stats


def build_candidate_allele_mask(
    prefilter_pmhc_df: pd.DataFrame,
    *,
    max_rank: float = 5.0,
    top_k: int = 2,
) -> pd.DataFrame:
    """Build a label-blind ``(peptide, allele)`` candidate mask for slow flanked models.

    Selects every ``(peptide, allele)`` pair where ``min(pres_pr, ba_pr) <= max_rank``
    OR the allele is among the peptide's ``top_k`` best-ranked alleles.
    """
    if prefilter_pmhc_df.empty or "allele" not in prefilter_pmhc_df.columns:
        return pd.DataFrame(columns=["peptide", "allele"])
    rank_cols = [c for c in prefilter_pmhc_df.columns if c.endswith("_pr") or c == "percentile_rank"]
    if not rank_cols:
        return prefilter_pmhc_df[["peptide", "allele"]].drop_duplicates().reset_index(drop=True)

    work = prefilter_pmhc_df[["peptide", "allele"]].copy()
    work["_best_pr"] = prefilter_pmhc_df[rank_cols].apply(pd.to_numeric, errors="coerce").min(axis=1, skipna=True)
    per_pair = (
        work.groupby(["peptide", "allele"], as_index=False, sort=False)["_best_pr"].min()
    )
    per_pair["_ord"] = per_pair.groupby("peptide")["_best_pr"].rank(method="first", ascending=True)
    mask = (per_pair["_best_pr"] <= float(max_rank)) | (per_pair["_ord"] <= int(top_k))
    selected = pd.DataFrame(per_pair.loc[mask, ["peptide", "allele"]])
    return selected.drop_duplicates().reset_index(drop=True)


def run_predictor_local(
    capability: PredictorCapability,
    contexts_df: pd.DataFrame,
    alleles: Sequence[str],
    *,
    archive_dir: str | Path,
    live_predictor: Any | None = None,
    resume: bool = True,
    candidate_allele_mask: pd.DataFrame | None = None,
    calibrate_ranks: bool = True,
    calibration_n_peptides: int = 10_000,
    calibration_seed: int = 42,
    dtu_cache: str | Path | None = None,
    netmhcpan_tarball: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute one predictor locally with incremental delta checkpointing and atomic Parquet persistence."""
    eligible_inputs, cap_stats = filter_contexts_for_capability(contexts_df, capability)

    if not capability.is_allele_dependent:
        out_path = processing_parquet_path(archive_dir, capability.name)
        key_cols = ["peptide", "n_flank", "c_flank"] if capability.uses_flanking_sequences else ["peptide"]
        existing = existing_key_frame(out_path, key_cols) if resume else None
        delta_inputs = compute_missing_keys(eligible_inputs, existing, key_cols)
        n_reused = int(len(eligible_inputs) - len(delta_inputs))

        if delta_inputs.empty:
            existing_full = pd.read_parquet(out_path) if out_path.is_file() else pd.DataFrame(columns=key_cols)
            return existing_full, {
                **cap_stats,
                "n_scored": 0,
                "n_reused": n_reused,
                "output_path": str(out_path),
            }

        predictor = instantiate_mhctools_predictor(
            capability,
            alleles=(),
            live_predictor=live_predictor,
            dtu_cache=dtu_cache,
            netmhcpan_tarball=netmhcpan_tarball,
        )
        if capability.name == "pepsickle":
            new_df = _predict_pepsickle_multi_mode(predictor, delta_inputs)
        elif capability.max_precursor_length is not None:
            new_df = _predict_precursor_overhangs(predictor, delta_inputs, capability)
        else:
            raw_res = _call_predictor_batch(
                predictor,
                delta_inputs["peptide"].tolist(),
                n_flanks=delta_inputs["n_flank"].tolist() if capability.uses_flanking_sequences else None,
                c_flanks=delta_inputs["c_flank"].tolist() if capability.uses_flanking_sequences else None,
            )
            prefix = _column_prefix_for(capability)
            new_df = delta_inputs[key_cols].copy()
            new_df[prefix] = _extract_first_scores(raw_res, len(delta_inputs))

        if resume:
            merged = merge_parquet_incremental(new_df, out_path, key_cols)
        else:
            write_parquet_atomic(new_df, out_path)
            merged = new_df
        return merged, {
            **cap_stats,
            "n_scored": int(len(delta_inputs)),
            "n_reused": n_reused,
            "output_path": str(out_path),
        }

    # Allele-dependent pMHC predictor
    out_path = pmhc_parquet_path(archive_dir, capability.name)
    base_key_cols = ["peptide", "n_flank", "c_flank"] if capability.uses_flanking_sequences else ["peptide"]
    key_cols = [*base_key_cols, "allele"]

    if not alleles or eligible_inputs.empty:
        empty = pd.DataFrame(columns=key_cols)
        if not resume or not out_path.is_file():
            write_parquet_atomic(empty, out_path)
        return empty, {
            **cap_stats,
            "n_alleles": len(alleles),
            "n_scored": 0,
            "n_reused": 0,
            "output_path": str(out_path),
        }

    allele_df = pd.DataFrame({"allele": list(alleles)})
    requested_grid = eligible_inputs.merge(allele_df, how="cross")
    if candidate_allele_mask is not None and not candidate_allele_mask.empty:
        requested_grid = requested_grid.merge(
            candidate_allele_mask[["peptide", "allele"]].drop_duplicates(),
            on=["peptide", "allele"],
            how="inner",
        )

    existing = existing_key_frame(out_path, key_cols) if resume else None
    delta_grid = compute_missing_keys(requested_grid, existing, key_cols)
    n_reused = int(len(requested_grid) - len(delta_grid))

    if delta_grid.empty:
        existing_full = pd.read_parquet(out_path) if out_path.is_file() else pd.DataFrame(columns=key_cols)
        return existing_full, {
            **cap_stats,
            "n_alleles": len(alleles),
            "n_scored": 0,
            "n_reused": n_reused,
            "output_path": str(out_path),
        }

    predictor = instantiate_mhctools_predictor(
        capability,
        alleles=alleles,
        live_predictor=live_predictor,
        dtu_cache=dtu_cache,
        netmhcpan_tarball=netmhcpan_tarball,
    )

    calibrator = None
    calibrated_n = 0
    if calibrate_ranks and capability.requires_calibration:
        calibrator, ref_df = calibrate_predictor_on_proteome(
            predictor,
            capability,
            contexts_df,
            alleles,
            archive_dir=archive_dir,
            n_peptides=calibration_n_peptides,
            seed=calibration_seed,
        )
        if ref_df is not None:
            calibrated_n = int(len(ref_df))

    # Score allele-by-allele when candidate_allele_mask creates per-allele subsets,
    # otherwise batch all alleles together over unique input contexts.
    scored_chunks: list[pd.DataFrame] = []
    if candidate_allele_mask is not None and not candidate_allele_mask.empty:
        for allele_val, grp in delta_grid.groupby("allele", sort=False):
            sub_inputs = grp[base_key_cols].drop_duplicates().reset_index(drop=True)
            raw_res = _call_predictor_batch(
                predictor,
                sub_inputs["peptide"].tolist(),
                n_flanks=sub_inputs["n_flank"].tolist() if capability.uses_flanking_sequences else None,
                c_flanks=sub_inputs["c_flank"].tolist() if capability.uses_flanking_sequences else None,
                alleles=[str(allele_val)],
            )
            chunk_df = _results_to_pmhc_dataframe(
                raw_res, sub_inputs, capability, [str(allele_val)], calibrator=calibrator
            )
            scored_chunks.append(chunk_df)
    else:
        delta_alleles = list(dict.fromkeys(delta_grid["allele"].tolist()))
        unique_delta_inputs = delta_grid[base_key_cols].drop_duplicates().reset_index(drop=True)
        raw_res = _call_predictor_batch(
            predictor,
            unique_delta_inputs["peptide"].tolist(),
            n_flanks=unique_delta_inputs["n_flank"].tolist() if capability.uses_flanking_sequences else None,
            c_flanks=unique_delta_inputs["c_flank"].tolist() if capability.uses_flanking_sequences else None,
            alleles=delta_alleles,
        )
        chunk_df = _results_to_pmhc_dataframe(
            raw_res, unique_delta_inputs, capability, delta_alleles, calibrator=calibrator
        )
        if not chunk_df.empty and "allele" in chunk_df.columns:
            chunk_df = chunk_df.merge(delta_grid[key_cols], on=key_cols, how="inner")
        scored_chunks.append(chunk_df)

    new_df = (
        pd.concat([c for c in scored_chunks if not c.empty], ignore_index=True)
        if any(not c.empty for c in scored_chunks)
        else pd.DataFrame(columns=key_cols)
    )
    if resume:
        merged = merge_parquet_incremental(new_df, out_path, key_cols)
    else:
        write_parquet_atomic(new_df, out_path)
        merged = new_df
    return merged, {
        **cap_stats,
        "n_alleles": len(alleles),
        "n_scored": int(len(delta_grid)),
        "n_reused": n_reused,
        "calibrated_reference_rows": calibrated_n,
        "output_path": str(out_path),
    }


def dispatch_runplz_waves(
    wave_specs: Sequence[WaveExecutionSpec],
    *,
    runplz_backend: str,
    archive_dir: str | Path,
    alleles: Sequence[str],
    resume: bool = True,
    backend_options: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Dispatch heterogeneous container waves via ``runplz.App`` and persist each wave immediately.

    Each wave builds its isolated ``runplz.Image``, binds ``runplz_backend``,
    invokes ``topiary.proteome.execution._run_remote_wave_worker`` across
    shards, and collects Parquet outputs into *archive_dir*.
    """
    runplz = importlib.import_module("runplz")

    app = runplz.App(name="topiary-predict-proteome")
    bind_kwargs: dict[str, Any] = {
        "outputs_dir": str(Path(archive_dir).expanduser().resolve()),
    }
    if backend_options:
        bind_kwargs.update(backend_options)
    app.bind(runplz_backend, **bind_kwargs)

    wave_receipts: dict[str, Any] = {}
    for spec in wave_specs:
        image = runplz.Image.from_registry(spec.base_image)
        if spec.pip_packages:
            image = image.pip_install(*spec.pip_packages)
        if spec.env:
            image = image.env(spec.env)

        @app.function(
            image=image,
            gpu=spec.gpu,
            cpu=spec.cpu,
            memory=spec.memory_gb,
        )
        def _wave_runner(payload: dict[str, Any]) -> dict[str, Any]:
            return _run_remote_wave_worker(payload)

        payload = {
            "wave_name": spec.wave_name,
            "predictors": list(spec.predictors),
            "archive_dir": str(Path(archive_dir).expanduser().resolve()),
            "alleles": list(alleles),
            "resume": bool(resume),
        }
        receipt = _wave_runner.remote(payload)
        wave_receipts[spec.wave_name] = receipt

    return wave_receipts


def _run_remote_wave_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Worker entrypoint executed inside a ``runplz`` container for one wave."""
    archive_dir = Path(payload["archive_dir"])
    contexts_df = pd.read_parquet(archive_dir / "contexts.parquet")
    alleles = tuple(payload.get("alleles", ()))
    resume = bool(payload.get("resume", True))
    from .planning import resolve_predictor_capability

    stats: dict[str, Any] = {}
    for pred_name in payload["predictors"]:
        cap = resolve_predictor_capability(pred_name)
        _, pred_stats = run_predictor_local(
            cap,
            contexts_df,
            alleles,
            archive_dir=archive_dir,
            resume=resume,
        )
        stats[pred_name] = pred_stats
    return {"wave_name": payload["wave_name"], "predictors": stats}
