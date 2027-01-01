"""Local in-process proteome scoring, calibration, prefiltering, and haplotype execution (#1013).

Contains the hardware-local execution primitives split out of
:mod:`topiary.proteome.execution`: predictor instantiation, multi-mode
Pepsickle and overhang precursor scoring, on-the-fly 10k reference ``%Rank``
calibration, adaptive prefiltering, incremental Parquet key reuse, and local
per-allele / processing / haplotype scoring loops.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import gc
import importlib
import inspect
import logging
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pyensembl import normalize_species_name

from ..alleles import canonical_allele_name
from ..ranking import format_allele_set
from .archive import (
    ProteomeArchive,
    _archive_flank_length,
    calibration_parquet_path,
    compute_missing_keys,
    existing_key_frame,
    haplotype_predictor_dir,
    haplotype_sample_parquet_path,
    merge_parquet_incremental,
    pmhc_allele_parquet_path,
    pmhc_parquet_path,
    pmhc_predictor_dir,
    flank_exclusions_path,
    processing_parquet_path,
    write_parquet_atomic,
)
from .corpus import (
    contexts_need_flank_reconstruction,
    reconstruct_context_flanks,
    sample_reference_peptides,
)
from .planning import (
    PredictorCapability,
    _mhctools_filter_supported_alleles,
    filter_contexts_for_capability,
    parse_flank_variant_spec,
    prepare_predictor_inputs,
    predictor_inputs_by_allele,
    resolve_predictor_capability,
)

logger = logging.getLogger(__name__)


def _resolve_proteins_for_contexts(
    archive_dir: str | Path | None,
    contexts_df: pd.DataFrame,
    proteins_df: pd.DataFrame | None = None,
) -> pd.DataFrame | None:
    """Load ``proteins.parquet`` lazily only when *contexts_df* omits stored flanking sequences."""
    if proteins_df is not None:
        return proteins_df
    if archive_dir is not None and contexts_need_flank_reconstruction(contexts_df):
        p = Path(archive_dir).expanduser().resolve() / "proteins.parquet"
        if p.is_file():
            return pd.read_parquet(p)
    return None


def _resolve_archive_flank_length(archive_dir: str | Path | None, flank_length: int | None = None) -> int:
    if flank_length is not None:
        return int(flank_length)
    if archive_dir is not None:
        return _archive_flank_length(Path(archive_dir).expanduser().resolve())
    return 15



def _flank_column_suffix(capability: PredictorCapability) -> str:
    """Return canonical column suffix for explicit flank overrides (``""``, ``"_no_flank"``, or ``"_flank<N>"``)."""
    _, override = parse_flank_variant_spec(capability.name)
    if override is None:
        return ""
    if override == 0:
        return "_no_flank"
    return f"_flank{override}"


def _base_predictor_name(capability: PredictorCapability) -> str:
    base, _ = parse_flank_variant_spec(capability.name)
    return base.lower()


def _unwrap_predictor_ctor(ctor: Any) -> Any:
    """Resolve ``mhctools`` lazy predictor factories to their underlying class or function (#1034)."""
    resolve_fn = getattr(ctor, "_resolve", None)
    if callable(resolve_fn):
        return resolve_fn()
    return ctor


def _ctor_accepts_kwarg(ctor: Any, kwarg_name: str) -> bool:
    """Return True only when *ctor* explicitly declares *kwarg_name* (walking MRO, ignoring ``**kwargs`` proxies)."""
    resolved = _unwrap_predictor_ctor(ctor)
    if isinstance(resolved, type):
        for cls in resolved.__mro__:
            if cls is object:
                continue
            init_fn = cls.__dict__.get("__init__")
            if init_fn is None:
                continue
            try:
                sig = inspect.signature(init_fn)
            except (TypeError, ValueError):
                continue
            if kwarg_name in sig.parameters:
                return True
        return False
    try:
        sig = inspect.signature(resolved)
    except (TypeError, ValueError):
        return False
    return kwarg_name in sig.parameters


def instantiate_mhctools_predictor(
    capability: PredictorCapability,
    alleles: Sequence[str],
    *,
    species: str = "human",
    presentation_allele_mode: str = "per_allele",
    live_predictor: Any | None = None,
    dtu_cache: str | Path | None = None,
    netmhcpan_tarball: str | Path | None = None,
) -> Any:
    """Return *live_predictor* or instantiate the matching ``mhctools`` predictor.

    Respects target *species* cleanly (for example passing
    ``human_only=(species == "homo_sapiens")`` to :class:`mhctools.Pepsickle`
    instead of hard-coding human-only models on mouse or dog proteomes),
    honors flank-blind variants (``use_flanks=False`` / ``use_context=False``)
    when the underlying adapter supports them, and explicitly sets
    ``presentation_allele_mode`` (``"per_allele"`` for reusable single-allele
    archives vs. ``"haplotype"`` for joint sample allele sets) on
    haplotype-aware predictors such as :class:`mhctools.MHCflurry`.
    """
    if live_predictor is not None:
        return live_predictor

    from mhctools.cli import args as mhctools_cli_args

    norm_species = normalize_species_name(species)
    name = capability.mhctools_name
    base_name = _base_predictor_name(capability)
    if base_name == "mhcflurry" or name == "mhcflurry":
        from mhctools import MHCflurry

        try:
            return MHCflurry(
                alleles=list(alleles),
                presentation_allele_mode=presentation_allele_mode,
            )
        except TypeError:
            return MHCflurry(alleles=list(alleles))

    if name == "class1-presentation":
        from mhctools import Class1Presentation

        try:
            return Class1Presentation(
                alleles=list(alleles),
                presentation_allele_mode=presentation_allele_mode,
            )
        except TypeError:
            return Class1Presentation(alleles=list(alleles))

    if name == "pepsickle":
        from mhctools import Pepsickle

        human_only = norm_species == "homo_sapiens"
        try:
            return Pepsickle(human_only=human_only)
        except TypeError:
            return Pepsickle()

    if name == "deeptap":
        from mhctools import DeepTAP

        return DeepTAP()

    if name == "eramer":
        from mhctools import ERAMER

        return ERAMER()

    if name in ("human-tapsmm", "tap-smm-human"):
        from mhctools import HumanTAPSMM

        return HumanTAPSMM()

    if name in ("mouse-tapsmm", "tap-smm-mouse"):
        from mhctools import MouseTAPSMM

        return MouseTAPSMM()

    if name == "netcleave-i":
        from mhctools import NetCleave_I

        return NetCleave_I()

    if name == "netcleave-ii":
        from mhctools import NetCleave_II

        return NetCleave_II()

    if name == "merops":
        from mhctools import MEROPSCleavage

        return MEROPSCleavage().as_peptide_predictor()

    resolve_predictor_fn = getattr(mhctools_cli_args, "resolve_predictor", None)
    ctor = None
    if callable(resolve_predictor_fn):
        try:
            ctor = resolve_predictor_fn(name)
        except KeyError:
            ctor = None
    if ctor is None:
        predictor_registry = getattr(mhctools_cli_args, "_PREDICTORS", None) or getattr(
            mhctools_cli_args, "mhc_predictors", {}
        )
        ctor = predictor_registry.get(name)
    if ctor is None:
        raise ValueError(
            f"Cannot instantiate mhctools predictor {name!r} (not registered in installed mhctools)."
        )
    ctor = _unwrap_predictor_ctor(ctor)
    extra_kwargs: dict[str, Any] = {}
    if capability.program_name is not None and _ctor_accepts_kwarg(ctor, "program_name"):
        extra_kwargs["program_name"] = capability.program_name
    if not capability.use_flanks:
        if _ctor_accepts_kwarg(ctor, "use_flanks"):
            extra_kwargs["use_flanks"] = False
        elif _ctor_accepts_kwarg(ctor, "use_context"):
            extra_kwargs["use_context"] = False
    if name == "spearmint" and _ctor_accepts_kwarg(ctor, "precision"):
        env_prec = os.environ.get("MHCTOOLS_PRECISION", "").strip().lower()
        if not env_prec or env_prec == "auto":
            # SPEARMINT runs an 815M-param ESM2-650M backbone over ~380-token
            # full-MHC sequences; use native CUDA bf16 autocast on Ampere/Ada/Hopper
            # (sm_80+) and hardware fp16 Tensor Cores on Turing/Volta (T4 sm_75)
            # instead of PyTorch 2.x emulated bf16 (#1044, #1046).
            try:
                import torch

                if torch.cuda.is_available():
                    bf16_ok = getattr(torch.cuda, "is_bf16_supported", None)
                    native_bf16 = False
                    if callable(bf16_ok):
                        try:
                            native_bf16 = bool(bf16_ok(including_emulation=False))
                        except TypeError:
                            cap_fn = getattr(torch.cuda, "get_device_capability", None)
                            if callable(cap_fn):
                                try:
                                    major = cap_fn()[0]
                                    native_bf16 = bool(bf16_ok()) and int(major) >= 8
                                except Exception:
                                    native_bf16 = bool(bf16_ok())
                            else:
                                native_bf16 = bool(bf16_ok())
                    extra_kwargs["precision"] = "bf16" if native_bf16 else "fp16"
            except ImportError:
                pass
    if capability.is_allele_dependent:
        return ctor(alleles=list(alleles), **extra_kwargs)
    return ctor(**extra_kwargs)


def _column_prefix_for(capability: PredictorCapability) -> str:
    name = capability.name
    base_name = _base_predictor_name(capability)
    if name == "mhcflurry":
        return "mhcflurry"
    if name == "mhcflurry-no-flank":
        return "mhcflurry_no_flank"
    if base_name.startswith("netmhcpan") or base_name.startswith("netmhciipan"):
        if capability.program_name:
            return re.sub(r"[^a-z0-9]+", "_", capability.program_name.lower()).strip("_")
        return "netmhciipan" if base_name.startswith("netmhciipan") else "netmhcpan"
    return name.replace("-", "_")


def _predict_pepsickle_multi_mode(
    predictor: Any,
    input_df: pd.DataFrame,
    capability: PredictorCapability | None = None,
) -> pd.DataFrame:
    """Run single-pass 4-mode Pepsickle scoring when ``predict_multi_mode`` is available."""
    modes = ("cterm", "nterm_cterm", "internal_survival", "cterm_max_internal")
    peptides = input_df["peptide"].tolist()
    n_flanks = input_df["n_flank"].tolist()
    c_flanks = input_df["c_flank"].tolist()
    suffix = _flank_column_suffix(capability) if capability is not None else ""
    col_prefix = f"pepsickle{suffix}_human"

    out = input_df[["peptide", "n_flank", "c_flank"]].copy()
    multi_fn = getattr(predictor, "predict_multi_mode", None)
    if callable(multi_fn):
        mode_results = multi_fn(peptides, modes=modes, n_flanks=n_flanks, c_flanks=c_flanks)
        for mode in modes:
            results = mode_results.get(mode, [])
            scores = _extract_first_scores(results, len(peptides))
            out[f"{col_prefix}_{mode}"] = scores
        return out

    # Fallback for older mhctools or stub predictors without predict_multi_mode
    results = _call_predictor_batch(predictor, peptides, n_flanks=n_flanks, c_flanks=c_flanks)
    out[f"{col_prefix}_cterm"] = _extract_first_scores(results, len(peptides))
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
    base_name = _base_predictor_name(capability)
    suffix = _flank_column_suffix(capability)
    max_prec = capability.max_precursor_length

    # Compute k=0 score (mature peptide) and max over k=0..flank_radius_n within max_precursor_length
    k0_scores = np.full(len(peptides), np.nan, dtype="float64")
    k0_indices = [
        i for i, p in enumerate(peptides)
        if (max_prec is None or len(p) <= max_prec)
        and (base_name != "eramer" or len(p) >= 9)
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

    if base_name == "eramer":
        out[f"eramer{suffix}_internal"] = k0_scores
        out[f"eramer{suffix}_prec"] = max_scores
    elif base_name in ("human-tapsmm", "mouse-tapsmm"):
        out[f"tapsmm{suffix}_k0"] = k0_scores
        out[f"tapsmm{suffix}_max_k0_{capability.flank_radius_n}"] = max_scores
    elif base_name == "deeptap":
        out[f"deeptap{suffix}_k0"] = k0_scores
        out[f"deeptap{suffix}_max_k0_{capability.flank_radius_n}"] = max_scores
    else:
        out[f"{prefix}_k0"] = k0_scores
        out[f"{prefix}_max_overhang"] = max_scores
    return out


def _predict_fn_accepts_kwarg(predictor: Any, kwarg_name: str) -> bool:
    predict_fn = getattr(predictor, "predict", None) or getattr(predictor, "predict_peptides", None)
    if not callable(predict_fn):
        return False
    try:
        params = inspect.signature(predict_fn).parameters
    except (TypeError, ValueError):
        return False
    return kwarg_name in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _view_for_allele_subset(
    predictor: Any,
    alleles: Sequence[str],
    *,
    presentation_allele_mode: str,
) -> tuple[Any, bool]:
    """Return ``(predictor_view, pass_alleles_kwarg)`` avoiding redundant multi-allele sweeps.

    Uses ``predictor.for_genotype(alleles)`` (zero-weight-reload shallow view in
    ``mhctools.MHCflurry``) whenever exposed, explicitly setting
    ``presentation_allele_mode`` so per-allele archive scoring never silently
    switches to haplotype mode (and haplotype scoring always evaluates the
    exact joint allele set).
    """
    for_genotype = getattr(predictor, "for_genotype", None)
    if callable(for_genotype):
        view = for_genotype(list(alleles))
        if hasattr(view, "presentation_allele_mode"):
            try:
                view.presentation_allele_mode = presentation_allele_mode
            except Exception:
                pass
        return view, False
    if _predict_fn_accepts_kwarg(predictor, "alleles"):
        return predictor, True
    return predictor, False


def _call_predictor_batch(
    predictor: Any,
    peptides: Sequence[str],
    *,
    n_flanks: Sequence[str] | None = None,
    c_flanks: Sequence[str] | None = None,
    alleles: Sequence[str] | None = None,
    presentation_allele_mode: str | None = None,
) -> Any:
    """Invoke a predictor's ``predict`` / ``predict_peptides`` method with flank context when supported."""
    predict_fn = getattr(predictor, "predict", None) or getattr(predictor, "predict_peptides", None)
    if not callable(predict_fn):
        raise TypeError(f"Predictor {predictor!r} does not implement predict() or predict_peptides().")

    kwargs: dict[str, Any] = {}
    if n_flanks is not None and c_flanks is not None:
        kwargs["n_flanks"] = list(n_flanks)
        kwargs["c_flanks"] = list(c_flanks)
    if presentation_allele_mode is not None and _predict_fn_accepts_kwarg(
        predictor, "presentation_allele_mode"
    ):
        kwargs["presentation_allele_mode"] = presentation_allele_mode
    if alleles is not None and _predict_fn_accepts_kwarg(predictor, "alleles"):
        return predict_fn(list(peptides), alleles=list(alleles), **kwargs)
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

    n_peptides = len(peptides)
    n_alleles = max(1, len(alleles))

    def _resolve_flanks_for_pred(pred_obj: Any, pep_str: str, item_idx: int) -> tuple[str, str]:
        if not use_flanks:
            return "", ""
        pred_nf = getattr(pred_obj, "n_flank", None)
        pred_cf = getattr(pred_obj, "c_flank", None)
        if pred_nf is not None and pred_cf is not None:
            return str(pred_nf), str(pred_cf)
        if item_idx < n_peptides and peptides[item_idx] == pep_str:
            return n_flanks[item_idx], c_flanks[item_idx]
        if n_peptides > 0:
            # Flat multi-allele prediction lists can be allele-outer (idx % n_peptides)
            # or peptide-outer (idx // n_alleles) (#1050).
            mod_idx = item_idx % n_peptides
            if peptides[mod_idx] == pep_str:
                return n_flanks[mod_idx], c_flanks[mod_idx]
            div_idx = item_idx // n_alleles
            if div_idx < n_peptides and peptides[div_idx] == pep_str:
                return n_flanks[div_idx], c_flanks[div_idx]
        return (
            n_flanks[item_idx] if item_idx < n_peptides else "",
            c_flanks[item_idx] if item_idx < n_peptides else "",
        )

    for idx, item in enumerate(results):
        preds = getattr(item, "preds", None)
        if preds is None:
            preds = [item]
        pep_default = peptides[idx] if idx < n_peptides else getattr(item, "peptide", "")
        item_allele_keys: list[tuple[Any, ...]] = []
        alleleless_preds: list[tuple[str, Any, Any, Any]] = []
        for pred in preds:
            pep = str(getattr(pred, "peptide", None) or pep_default)
            nf_val, cf_val = _resolve_flanks_for_pred(pred, pep, idx)
            raw_allele = str(getattr(pred, "allele", None) or "")
            kind_str = str(getattr(pred, "kind", "") or "")
            score = getattr(pred, "score", None)
            val = getattr(pred, "value", None)
            pr = getattr(pred, "percentile_rank", None)
            if not raw_allele and len(alleles) > 1:
                # Allele-independent per-peptide predictions (e.g. MHCflurry
                # Kind.antigen_processing emitted once with allele="") are
                # broadcast across every allele row for this context (#1050).
                alleleless_preds.append((kind_str, score, val, pr))
                continue
            allele = raw_allele or (str(alleles[0]) if len(alleles) == 1 else "")
            key = (pep, nf_val, cf_val, allele) if use_flanks else (pep, allele)
            row = by_key.get(key)
            if row is None:
                row = (
                    {"peptide": pep, "n_flank": nf_val, "c_flank": cf_val, "allele": allele}
                    if use_flanks
                    else {"peptide": pep, "allele": allele}
                )
                by_key[key] = row
            if key not in item_allele_keys:
                item_allele_keys.append(key)
            _assign_canonical_prediction_fields(row, capability, kind_str, score, val, pr)
        if alleleless_preds:
            target_keys = item_allele_keys
            if not target_keys:
                nf_def, cf_def = _resolve_flanks_for_pred(item, str(pep_default), idx)
                target_keys = [
                    (str(pep_default), nf_def, cf_def, str(al)) if use_flanks else (str(pep_default), str(al))
                    for al in alleles
                ]
                for key, al in zip(target_keys, alleles, strict=True):
                    if key not in by_key:
                        by_key[key] = (
                            {"peptide": str(pep_default), "n_flank": nf_def, "c_flank": cf_def, "allele": str(al)}
                            if use_flanks
                            else {"peptide": str(pep_default), "allele": str(al)}
                        )
            for key in target_keys:
                row = by_key[key]
                for kind_str, score, val, pr in alleleless_preds:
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
    base_name = _base_predictor_name(capability)
    flank_suffix = _flank_column_suffix(capability)
    kind_lower = kind_str.lower()

    def _f(x: Any) -> float:
        if x is None:
            return float("nan")
        try:
            v = float(x)
            return v if math.isfinite(v) else float("nan")
        except (TypeError, ValueError):
            return float("nan")

    if base_name == "mhcflurry":
        if flank_suffix == "":
            if "affinity" in kind_lower:
                row["mhcflurry_ba"] = _f(value if value is not None else score)
                row["mhcflurry_ba_pr"] = _f(percentile_rank)
            elif "processing" in kind_lower:
                row["mhcflurry_proc"] = _f(score if score is not None else value)
            else:
                row["mhcflurry_pres"] = _f(score if score is not None else value)
                row["mhcflurry_pres_pr"] = _f(percentile_rank)
        elif flank_suffix == "_no_flank":
            if "affinity" in kind_lower:
                row["mhcflurry_ba_no_flank"] = _f(value if value is not None else score)
                row["mhcflurry_ba_no_flank_pr"] = _f(percentile_rank)
            elif "processing" in kind_lower:
                row["mhcflurry_proc_no_flank"] = _f(score if score is not None else value)
            else:
                row["mhcflurry_pres_no_flank"] = _f(score if score is not None else value)
                row["mhcflurry_pres_no_flank_pr"] = _f(percentile_rank)
        else:
            # Explicit custom flank radius (e.g. mhcflurry-flank5 -> mhcflurry_flank5_pres, ...)
            p = f"mhcflurry{flank_suffix}"
            if "affinity" in kind_lower:
                row[f"{p}_ba"] = _f(value if value is not None else score)
                row[f"{p}_ba_pr"] = _f(percentile_rank)
            elif "processing" in kind_lower:
                row[f"{p}_proc"] = _f(score if score is not None else value)
            else:
                row[f"{p}_pres"] = _f(score if score is not None else value)
                row[f"{p}_pres_pr"] = _f(percentile_rank)
    elif base_name.startswith("netmhcpan") or base_name.startswith("netmhciipan"):
        prefix = _column_prefix_for(capability)
        requested_ba_only = base_name.endswith("-ba")
        requested_el_only = base_name.endswith("-el")
        if "affinity" in kind_lower or (not kind_lower and requested_ba_only):
            if not requested_el_only:
                row[f"{prefix}_ba{flank_suffix}"] = _f(value if value is not None else score)
                row[f"{prefix}_ba{flank_suffix}_pr"] = _f(percentile_rank)
        else:
            if not requested_ba_only:
                row[f"{prefix}_el{flank_suffix}"] = _f(score if score is not None else value)
                row[f"{prefix}_el{flank_suffix}_pr"] = _f(percentile_rank)
    elif base_name == "deepmhciipro-el":
        row[f"deepmhciipro{flank_suffix}_el"] = _f(score if score is not None else value)
        if percentile_rank is not None:
            row[f"deepmhciipro{flank_suffix}_el_pr"] = _f(percentile_rank)
    elif base_name == "deepmhciipro-ba":
        row[f"deepmhciipro{flank_suffix}_ba"] = _f(value if value is not None else score)
    elif name == "mhcprime":
        row["mhcprime_score"] = _f(score if score is not None else value)
        row["mhcprime_pr"] = _f(percentile_rank)
    elif name == "spearmint":
        row["spearmint_score"] = _f(score if score is not None else value)
        if percentile_rank is not None:
            row["spearmint_pr"] = _f(percentile_rank)
    elif name == "netmhcstabpan":
        row["netmhcstabpan_score"] = _f(score if score is not None else value)
        if percentile_rank is not None:
            row["netmhcstabpan_pr"] = _f(percentile_rank)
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
    elif base_name == "hlapollo":
        p = f"hlapollo{flank_suffix}"
        row[f"{p}_logit"] = _f(score if score is not None else value)
        if percentile_rank is not None:
            row[f"{p}_global_pr"] = _f(percentile_rank)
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
    base_name = _base_predictor_name(capability)
    flank_suffix = _flank_column_suffix(capability)
    if name == "bigmhc-el":
        return ("bigmhc_el" if "bigmhc_el" in df.columns else None), "bigmhc_el_pr"
    if name == "caphla-el":
        return ("caphla_el" if "caphla_el" in df.columns else None), "caphla_el_pr"
    if base_name == "hlapollo":
        p = f"hlapollo{flank_suffix}"
        return (f"{p}_logit" if f"{p}_logit" in df.columns else None), f"{p}_per_allele_pr"
    prefix = _column_prefix_for(capability)
    score_col = next(
        (
            c
            for c in (
                f"{prefix}_score{flank_suffix}",
                f"{prefix}_el{flank_suffix}",
                f"{prefix}_pres{flank_suffix}",
                f"{prefix}_score",
                f"{prefix}_el",
                f"{prefix}_pres",
            )
            if c in df.columns
        ),
        None,
    )
    pr_col = f"{score_col}_pr" if score_col else None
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
    proteins_df: pd.DataFrame | None = None,
    allowed_lengths: Sequence[int] | None = None,
    class_lengths: Mapping[str, Sequence[int]] | None = None,
) -> tuple[Any | None, pd.DataFrame | None]:
    """Fit an on-the-fly per-allele ``RankCalibrator`` on *n_peptides* sampled from the target proteome.

    Persists ``calibration/<predictor>_ref10k.parquet`` when *archive_dir* is
    supplied so per-allele ``%Rank`` calibration is reproducible across
    unlisted human alleles and non-human alleles (DLA, H-2, Mamu, BoLA).
    """
    if not capability.is_allele_dependent or not alleles or contexts_df.empty:
        return None, None

    prots = _resolve_proteins_for_contexts(archive_dir, contexts_df, proteins_df)
    eligible_df, _ = filter_contexts_for_capability(
        contexts_df,
        capability,
        allowed_lengths=allowed_lengths,
        proteins_df=prots,
    )
    if eligible_df.empty:
        return None, None
    ref_input = eligible_df.copy()
    if "n_flank" not in ref_input.columns:
        ref_input["n_flank"] = ""
    if "c_flank" not in ref_input.columns:
        ref_input["c_flank"] = ""
    # Sample each distinct length range independently. A mixed reference
    # distribution would also change ranks for correctly routed peptides.
    routed = predictor_inputs_by_allele(ref_input, capability, alleles, class_lengths=class_lengths)
    groups: dict[int, list[str]] = {}
    for allele, frame in routed.items():
        groups.setdefault(id(frame), []).append(allele)
    parts = []
    for group in groups.values():
        sample_df = sample_reference_peptides(routed[group[0]], n_peptides=n_peptides, seed=seed)
        if sample_df.empty:
            continue
        view, pass_alleles = predictor, True
        if len(groups) > 1:
            view, pass_alleles = _view_for_allele_subset(
                predictor, group, presentation_allele_mode="per_allele"
            )
        raw_res = _call_predictor_batch(
            view,
            sample_df["peptide"].tolist(),
            n_flanks=sample_df["n_flank"].tolist() if capability.uses_flanking_sequences else None,
            c_flanks=sample_df["c_flank"].tolist() if capability.uses_flanking_sequences else None,
            alleles=group if pass_alleles else None,
        )
        frame = _results_to_pmhc_dataframe(raw_res, sample_df, capability, group, calibrator=None)
        if len(groups) > 1 and "allele" in frame:
            frame = frame.loc[frame.allele.isin(group)]
        parts.append(frame)
    if not parts:
        return None, None
    ref_scored = pd.concat(parts, ignore_index=True)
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
        n_peptides=max(len(values) for values in scores_by_allele.values()),
        seed=seed,
    )
    if archive_dir is not None:
        write_parquet_atomic(ref_scored, calibration_parquet_path(archive_dir, capability.name))
    return calibrator, ref_scored


def _calibration_candidate_paths(
    predictor_name: str,
    *,
    archive_dir: str | Path | None = None,
    calibration_dirs: Sequence[str | Path] | None = None,
) -> list[Path]:
    """Return ordered candidate Parquet paths for a predictor's persisted 10k reference table."""
    safe = predictor_name.replace("/", "_")
    fname = f"{safe}_ref10k.parquet"
    candidates: list[Path] = []
    seen: set[Path] = set()
    for raw_dir in calibration_dirs or ():
        base = Path(raw_dir)
        for cand in (base / fname, calibration_parquet_path(base, predictor_name)):
            if cand not in seen:
                seen.add(cand)
                candidates.append(cand)
    if archive_dir is not None:
        cand = calibration_parquet_path(archive_dir, predictor_name)
        if cand not in seen:
            seen.add(cand)
            candidates.append(cand)
    return candidates


def load_calibrator_from_archive(
    archive_dir: str | Path | None,
    capability: PredictorCapability,
    alleles: Sequence[str],
    *,
    calibration_dirs: Sequence[str | Path] | None = None,
    seed: int = 42,
) -> tuple[Any | None, pd.DataFrame | None]:
    """Load a persisted ``calibration/<predictor>_ref10k.parquet`` calibrator when it covers *alleles*.

    Enables Stage 2 cloud shards and resumed local runs to apply the exact
    Stage 1a reference ``%Rank`` calibration table without re-scoring 10,000
    reference peptides on every shard (#1031).
    """
    if not capability.is_allele_dependent or not alleles:
        return None, None

    cal_path = next(
        (
            cand
            for cand in _calibration_candidate_paths(
                capability.name,
                archive_dir=archive_dir,
                calibration_dirs=calibration_dirs,
            )
            if cand.is_file()
        ),
        None,
    )
    if cal_path is None:
        return None, None

    ref_df = pd.read_parquet(cal_path)
    score_col, _ = _primary_score_and_rank_columns(capability, ref_df)
    if score_col is None or ref_df.empty or "allele" not in ref_df.columns:
        return None, None

    scores_by_allele: dict[str, np.ndarray] = {}
    canonical_map: dict[str, np.ndarray] = {}
    for allele_val, grp in ref_df.groupby("allele", sort=False):
        vals = pd.to_numeric(grp[score_col], errors="coerce").dropna().to_numpy(dtype="float64")
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        raw_al = str(allele_val)
        scores_by_allele[raw_al] = vals
        canon_al = canonical_allele_name(raw_al) or raw_al
        canonical_map[canon_al] = vals

    if not scores_by_allele:
        return None, None

    # Require coverage for every requested allele; otherwise caller calibrates fresh.
    for req_al in alleles:
        req_str = str(req_al)
        if req_str in scores_by_allele:
            continue
        req_canon = canonical_allele_name(req_str) or req_str
        if req_canon in canonical_map:
            scores_by_allele[req_str] = canonical_map[req_canon]
            continue
        return None, None

    calibrator = _fit_rank_calibrator_from_scores(
        scores_by_allele,
        model_name=capability.name,
        n_peptides=len(ref_df),
        seed=seed,
    )
    return calibrator, ref_df


def apply_calibration_to_archive_predictor(
    archive_dir: str | Path,
    capability: PredictorCapability,
    *,
    calibration_dirs: Sequence[str | Path] | None = None,
    float_precision: str = "float32",
    seed: int = 42,
) -> int:
    """Populate missing calibrated ``%Rank`` columns on compacted ``pmhc/<predictor>/*.parquet`` files.

    Returns the number of per-allele Parquet files updated.
    """
    if not capability.is_allele_dependent or not capability.requires_calibration:
        return 0
    pred_dir = pmhc_predictor_dir(archive_dir, capability.name)
    if not pred_dir.is_dir():
        return 0

    pq_files = sorted(pred_dir.glob("*.parquet"))
    if not pq_files:
        return 0

    updated = 0
    for pq_path in pq_files:
        df = pd.read_parquet(pq_path)
        if df.empty or "allele" not in df.columns:
            continue
        score_col, pr_col = _primary_score_and_rank_columns(capability, df)
        if score_col is None or pr_col is None:
            continue
        if pr_col in df.columns and pd.to_numeric(df[pr_col], errors="coerce").notna().any():
            continue
        file_alleles = [str(a) for a in df["allele"].dropna().unique().tolist() if str(a).strip()]
        if not file_alleles:
            continue
        calibrator, _ = load_calibrator_from_archive(
            archive_dir,
            capability,
            file_alleles,
            calibration_dirs=calibration_dirs,
            seed=seed,
        )
        if calibrator is None:
            continue
        calibrated_df = _apply_calibrator_to_frame(df, capability, calibrator)
        write_parquet_atomic(calibrated_df, pq_path, float_precision=float_precision)
        updated += 1
    return updated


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


def build_adaptive_prefilter(
    archive_dir: str | Path,
    screen_predictors: Sequence[str],
    contexts_df: pd.DataFrame,
    alleles: Sequence[str],
    *,
    max_rank: float = 5.0,
    scope: str = "per-allele",
    always_include_peptides: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, set[str]] | None, dict[str, Any]]:
    """Build a multi-model adaptive union screen streaming one allele file at a time.

    Reads ONLY ``peptide`` and rank columns (``*_pr`` / ``percentile_rank``)
    from each screen predictor's per-allele Parquet files so memory stays
    strictly bounded to a single allele slice even on 100+ allele sweeps.

    Parameters
    ----------
    archive_dir : str or Path
        Proteome archive containing completed screen predictor outputs.
    screen_predictors : sequence of str
        One or more fast screen predictors (e.g. ``("mhcflurry", "bigmhc-el")``).
    contexts_df : pandas.DataFrame
        Full extracted contexts table.
    alleles : sequence of str
        Alleles in the current run.
    max_rank : float, default 5.0
        Maximum percentile rank threshold; a peptide passes for an allele if
        ANY screen predictor and ANY rank metric (presentation or affinity)
        achieves ``<= max_rank``.
    scope : {"per-allele", "per-peptide"}, default "per-allele"
        - ``"per-allele"``: each screened allele retains only peptides passing
          for THAT allele (plus ``always_include`` / ``is_mutant``), keeping
          downstream slow models around ~5–9% per allele even at 100+ alleles.
        - ``"per-peptide"``: retains the union of peptides passing ANY allele
          for all downstream predictors.
    always_include_peptides : iterable of str, optional
        Extra peptide sequences forced to pass unconditionally (in addition to
        ``contexts_df["always_include"]`` and ``contexts_df["is_mutant"]``).

    Returns
    -------
    filtered_contexts : pandas.DataFrame
        Contexts passing the union screen (used for processing models and
        ``scope="per-peptide"`` downstream pMHC models).
    per_allele_passing : dict[str, set[str]] or None
        When ``scope == "per-allele"``, maps each screened allele to its exact
        passing peptide set (unscreened alleles, e.g. Class II alleles under a
        Class I screen, are omitted so they remain scored exhaustively).
        ``None`` when ``scope == "per-peptide"``.
    stats : dict
        Audit metrics including per-allele pass counts and mean pass fraction.
    """
    if max_rank <= 0.0:
        raise ValueError(f"prefilter max_rank must be > 0, got {max_rank!r}.")
    norm_scope = str(scope).strip().lower()
    if norm_scope not in ("per-allele", "per-peptide"):
        raise ValueError(
            f"prefilter scope must be 'per-allele' or 'per-peptide', got {scope!r}."
        )
    if contexts_df.empty:
        return contexts_df.copy(), ({} if norm_scope == "per-allele" else None), {
            "predictors": list(screen_predictors),
            "max_rank": float(max_rank),
            "scope": norm_scope,
            "n_before": 0,
            "n_after_union": 0,
            "n_always_included": 0,
            "n_mutants_protected": 0,
            "per_allele_passing_counts": {},
        }

    always_set = (
        {str(p).strip().upper() for p in always_include_peptides if str(p).strip()}
        if always_include_peptides is not None
        else set()
    )
    always_mask = contexts_df["peptide"].isin(always_set)
    if "always_include" in contexts_df.columns:
        always_mask = always_mask | contexts_df["always_include"].fillna(False).astype(bool)
    mutant_mask = (
        contexts_df["is_mutant"].fillna(False).astype(bool)
        if "is_mutant" in contexts_df.columns
        else pd.Series(False, index=contexts_df.index)
    )
    protected_mask = always_mask | mutant_mask
    protected_peptides = set(contexts_df.loc[protected_mask, "peptide"].tolist())

    archive = ProteomeArchive(archive_dir)
    per_allele_passing: dict[str, set[str]] = {}
    rank_cols_checked: set[str] = set()
    union_passing: set[str] = set(protected_peptides)

    for allele in alleles:
        allele_scored = False
        allele_hits: set[str] = set()
        for pred_name in screen_predictors:
            try:
                p_df = archive.pmhc(pred_name, alleles=[allele])
            except FileNotFoundError:
                continue
            if p_df.empty or "peptide" not in p_df.columns:
                continue
            rank_cols = [
                c for c in p_df.columns
                if c.endswith("_pr") or c == "percentile_rank"
            ]
            if not rank_cols:
                continue
            allele_scored = True
            rank_cols_checked.update(rank_cols)
            rank_mat = p_df[rank_cols].apply(pd.to_numeric, errors="coerce")
            min_rank = rank_mat.min(axis=1, skipna=True)
            passing_peps = p_df.loc[min_rank <= float(max_rank), "peptide"].tolist()
            allele_hits.update(passing_peps)

        if allele_scored:
            allele_hits.update(protected_peptides)
            per_allele_passing[allele] = allele_hits
            union_passing.update(allele_hits)

    keep_mask = contexts_df["peptide"].isin(union_passing) | protected_mask
    filtered = contexts_df.loc[keep_mask].reset_index(drop=True)
    n_unique_peps = max(1, int(contexts_df["peptide"].nunique()))
    per_al_counts = {al: len(peps) for al, peps in per_allele_passing.items()}
    mean_pass_frac = (
        sum(per_al_counts.values()) / float(len(per_al_counts) * n_unique_peps)
        if per_al_counts
        else 1.0
    )
    stats = {
        "predictors": list(screen_predictors),
        "max_rank": float(max_rank),
        "scope": norm_scope,
        "rank_columns_checked": sorted(rank_cols_checked),
        "n_before": int(len(contexts_df)),
        "n_after": int(len(filtered)),
        "n_after_union": int(len(filtered)),
        "n_passing_peptides_union": len(union_passing),
        "n_screened_alleles": len(per_allele_passing),
        "mean_per_allele_pass_fraction": round(mean_pass_frac, 4),
        "per_allele_passing_counts": per_al_counts,
        "n_always_included": int(protected_mask.sum()),
        "n_mutants_protected": int(mutant_mask.sum()),
    }
    return filtered, (per_allele_passing if norm_scope == "per-allele" else None), stats


def _can_store_compact_context_id(
    capability: PredictorCapability,
    contexts_df: pd.DataFrame,
    *,
    flank_length: int | None = None,
) -> bool:
    """Return True when replacing string keys with ``context_id: uint32`` is 100% lossless."""
    if "context_id" not in contexts_df.columns or contexts_df.empty:
        return False
    if not capability.uses_flanking_sequences:
        return True
    if contexts_need_flank_reconstruction(contexts_df):
        req = int(flank_length) if flank_length is not None else 15
        return capability.flank_radius_n >= req and capability.flank_radius_c >= req
    # Only lossless for flanked models if predictor flank radii do not trim contexts narrower
    # than contexts_df's stored flanks (otherwise distinct 15-aa contexts share one 10-aa row).
    max_n = int(contexts_df["n_flank"].fillna("").astype(str).str.len().max() or 0) if "n_flank" in contexts_df.columns else 0
    max_c = int(contexts_df["c_flank"].fillna("").astype(str).str.len().max() or 0) if "c_flank" in contexts_df.columns else 0
    return capability.flank_radius_n >= max_n and capability.flank_radius_c >= max_c


def _compact_table_to_context_ids(
    df: pd.DataFrame,
    contexts_df: pd.DataFrame,
    capability: PredictorCapability,
    *,
    proteins_df: pd.DataFrame | None = None,
    flank_length: int | None = None,
) -> pd.DataFrame:
    """Replace ``peptide``/flank string columns with ``context_id: uint32`` when lossless."""
    if df.empty or not _can_store_compact_context_id(capability, contexts_df, flank_length=flank_length):
        return df
    if capability.uses_flanking_sequences:
        key_cols = ["peptide", "n_flank", "c_flank"]
        if contexts_need_flank_reconstruction(contexts_df):
            if proteins_df is None:
                return df
            sub_ctx = contexts_df.loc[contexts_df["peptide"].isin(set(df["peptide"].tolist()))]
            sub_ctx = reconstruct_context_flanks(
                sub_ctx,
                proteins_df,
                flank_length=int(flank_length) if flank_length is not None else 15,
            )
            lookup = sub_ctx[["context_id", *key_cols]].drop_duplicates(subset=key_cols, keep="first")
        else:
            lookup = contexts_df[["context_id", *key_cols]].drop_duplicates(subset=key_cols, keep="first")
    else:
        key_cols = ["peptide"]
        lookup = contexts_df[["context_id", "peptide"]].drop_duplicates(subset=["peptide"], keep="first")
    merged = df.merge(lookup, on=key_cols, how="left")
    if merged["context_id"].isna().any():
        return df
    merged["context_id"] = merged["context_id"].astype("uint32")
    drop_cols = [c for c in ("peptide", "n_flank", "c_flank") if c in merged.columns]
    keep_cols = ["context_id"] + [c for c in merged.columns if c not in drop_cols and c != "context_id"]
    return merged[keep_cols]


def _existing_allele_keys(
    path: Path,
    base_key_cols: list[str],
    contexts_df: pd.DataFrame,
    *,
    proteins_df: pd.DataFrame | None = None,
    flank_length: int | None = None,
) -> pd.DataFrame | None:
    """Read only key columns from one per-allele Parquet file (supporting compact ``context_id``)."""
    if not path.is_file():
        return None
    schema_cols = set(pq.read_schema(path).names)
    if all(c in schema_cols for c in base_key_cols):
        return pd.read_parquet(path, columns=base_key_cols).drop_duplicates().reset_index(drop=True)
    if "context_id" in schema_cols and "context_id" in contexts_df.columns:
        ids_df = pd.read_parquet(path, columns=["context_id"]).drop_duplicates()
        need_flank_restore = (
            ("n_flank" in base_key_cols or "c_flank" in base_key_cols)
            and contexts_need_flank_reconstruction(contexts_df)
        )
        if need_flank_restore:
            if proteins_df is None:
                return None
            matched_ctx = contexts_df.loc[contexts_df["context_id"].isin(set(ids_df["context_id"].tolist()))]
            matched_ctx = reconstruct_context_flanks(
                matched_ctx,
                proteins_df,
                flank_length=int(flank_length) if flank_length is not None else 15,
            )
            lookup = matched_ctx[["context_id", *base_key_cols]].drop_duplicates(subset=["context_id"])
        else:
            lookup = contexts_df[["context_id", *base_key_cols]].drop_duplicates(subset=["context_id"])
        restored = ids_df.merge(lookup, on="context_id", how="inner")[base_key_cols]
        return restored.drop_duplicates().reset_index(drop=True)
    return None


def _existing_legacy_v1_allele_keys(
    v1_path: Path,
    allele: str,
    base_key_cols: list[str],
) -> pd.DataFrame | None:
    if not v1_path.is_file():
        return None
    schema_cols = set(pq.read_schema(v1_path).names)
    if "allele" not in schema_cols or not all(c in schema_cols for c in base_key_cols):
        return None
    df = pd.read_parquet(
        v1_path,
        columns=[*base_key_cols, "allele"],
        filters=[("allele", "==", allele)],
    )
    if df.empty:
        return None
    return df[base_key_cols].drop_duplicates().reset_index(drop=True)


def _find_reusable_processing_rows(
    reuse_archives: Sequence[Path],
    predictor_name: str,
    requested_keys: pd.DataFrame,
    key_cols: list[str],
) -> tuple[pd.DataFrame | None, list[str]]:
    """Reuse already-scored allele-independent processing rows across *reuse_archives*."""
    remaining = requested_keys[key_cols].drop_duplicates().reset_index(drop=True)
    found_parts: list[pd.DataFrame] = []
    sources: list[str] = []
    for src_root in reuse_archives:
        if remaining.empty:
            break
        src_path = processing_parquet_path(src_root, predictor_name)
        if not src_path.is_file():
            continue
        try:
            src_df = ProteomeArchive(src_root).processing(predictor_name)
        except Exception:
            continue
        if src_df.empty or not all(c in src_df.columns for c in key_cols):
            continue
        matched = src_df.merge(remaining, on=key_cols, how="inner")
        if not matched.empty:
            deduped = matched.drop_duplicates(subset=key_cols, keep="last").reset_index(drop=True)
            found_parts.append(deduped)
            sources.append(str(src_root))
            remaining = compute_missing_keys(remaining, deduped[key_cols], key_cols)
    if not found_parts:
        return None, []
    combined = (
        found_parts[0]
        if len(found_parts) == 1
        else pd.concat(found_parts, ignore_index=True).drop_duplicates(subset=key_cols, keep="first").reset_index(drop=True)
    )
    return combined, sources


def _find_reusable_allele_rows(
    reuse_archives: Sequence[Path],
    predictor_name: str,
    allele: str,
    requested_keys: pd.DataFrame,
    base_key_cols: list[str],
) -> tuple[pd.DataFrame | None, list[str]]:
    """Reuse already-scored per-allele pMHC rows across *reuse_archives* without recomputing."""
    remaining = requested_keys[base_key_cols].drop_duplicates().reset_index(drop=True)
    found_parts: list[pd.DataFrame] = []
    sources: list[str] = []
    for src_root in reuse_archives:
        if remaining.empty:
            break
        try:
            src_df = ProteomeArchive(src_root).pmhc(predictor_name, alleles=[allele])
        except Exception:
            continue
        if src_df.empty or not all(c in src_df.columns for c in base_key_cols):
            continue
        matched = src_df.merge(remaining, on=base_key_cols, how="inner")
        if not matched.empty:
            dedup_cols = [*base_key_cols, "allele"] if "allele" in matched.columns else base_key_cols
            deduped = matched.drop_duplicates(subset=dedup_cols, keep="last").reset_index(drop=True)
            found_parts.append(deduped)
            sources.append(str(src_root))
            remaining = compute_missing_keys(remaining, deduped[base_key_cols], base_key_cols)
    if not found_parts:
        return None, []
    dedup_all = [*base_key_cols, "allele"] if "allele" in found_parts[0].columns else base_key_cols
    combined = (
        found_parts[0]
        if len(found_parts) == 1
        else pd.concat(found_parts, ignore_index=True).drop_duplicates(subset=dedup_all, keep="first").reset_index(drop=True)
    )
    return combined, sources


def _find_reusable_haplotype_rows(
    search_archives: Sequence[Path],
    predictor_name: str,
    allele_set_str: str,
    requested_keys: pd.DataFrame,
    base_key_cols: list[str],
    *,
    exclude_path: Path | None = None,
) -> tuple[pd.DataFrame | None, dict[str, Any] | None]:
    """Reuse already-computed joint haplotype predictions matching the exact canonical ``allele_set``.

    Scans existing ``haplotype/<predictor>/*.parquet`` files in the current
    archive and any ``reuse_archives`` so two samples or cell lines with the
    exact same Class I genotype never pay to recompute identical haplotype
    scores.
    """
    remaining = requested_keys[base_key_cols].drop_duplicates().reset_index(drop=True)
    found_parts: list[pd.DataFrame] = []
    reuse_entries: list[dict[str, str]] = []
    for src_root in search_archives:
        if remaining.empty:
            break
        pred_dir = haplotype_predictor_dir(src_root, predictor_name)
        if not pred_dir.is_dir():
            continue
        for cand_path in sorted(pred_dir.glob("*.parquet")):
            if remaining.empty:
                break
            if cand_path.name.startswith("."):
                continue
            if exclude_path is not None and cand_path.resolve() == exclude_path.resolve():
                continue
            try:
                schema_cols = set(pq.read_schema(cand_path).names)
                if "allele_set" not in schema_cols:
                    continue
                al_sets = pd.read_parquet(cand_path, columns=["allele_set"])["allele_set"].dropna().unique().tolist()
                if allele_set_str not in al_sets:
                    continue
                cand_df = pd.read_parquet(cand_path)
            except Exception:
                continue
            cand_df = cand_df.loc[cand_df["allele_set"] == allele_set_str].reset_index(drop=True)
            if cand_df.empty or not all(c in cand_df.columns for c in base_key_cols):
                continue
            matched = cand_df.merge(remaining, on=base_key_cols, how="inner")
            if not matched.empty:
                deduped = matched.drop_duplicates(subset=base_key_cols, keep="last").reset_index(drop=True)
                found_parts.append(deduped)
                source_sample = (
                    str(cand_df["sample_name"].iloc[0])
                    if "sample_name" in cand_df.columns and not cand_df.empty
                    else cand_path.stem
                )
                reuse_entries.append({
                    "reused_from_archive": str(src_root),
                    "reused_from_sample": source_sample,
                    "reused_from_file": str(cand_path),
                })
                remaining = compute_missing_keys(remaining, deduped[base_key_cols], base_key_cols)
    if not found_parts:
        return None, None
    combined = (
        found_parts[0]
        if len(found_parts) == 1
        else pd.concat(found_parts, ignore_index=True).drop_duplicates(subset=base_key_cols, keep="first").reset_index(drop=True)
    )
    meta: dict[str, Any] = dict(reuse_entries[0])
    if len(reuse_entries) > 1:
        meta["additional_sources"] = reuse_entries[1:]
    return combined, meta


def release_predictor_gpu_memory() -> dict[str, int]:
    """Close warm ``mhctools`` sidecar workers, clear cached GPU models, and release CUDA VRAM (#1038).

    Delegates to ``mhctools.release_model_memory()`` when available
    (``mhctools>=4.56.0``), and falls back to explicit warm-worker shutdown,
    module cache clearing, and ``torch.cuda.empty_cache()`` on older releases.
    Safe to call between sequential predictors in multi-model local or cloud
    workers without triggering unnecessary imports of optional dependencies.

    Returns
    -------
    dict[str, int]
        Counts of cleared module model caches and whether warm worker shutdown
        and CUDA cache release ran.
    """
    closed_workers = 0
    cleared_caches = 0
    cuda_emptied = 0
    used_public_release = False

    mhctools_mod = sys.modules.get("mhctools")
    public_release = getattr(mhctools_mod, "release_model_memory", None) if mhctools_mod is not None else None
    if callable(public_release):
        try:
            released = public_release()
            used_public_release = True
            if isinstance(released, Mapping):
                closed_workers = int(released.get("warm_workers", 0))
                cleared_caches = sum(int(v) for k, v in released.items() if k != "warm_workers")
            else:
                closed_workers = 1
            torch_mod = sys.modules.get("torch")
            cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
            is_avail = getattr(cuda_mod, "is_available", None)
            if callable(is_avail) and is_avail():
                cuda_emptied = 1
        except Exception as exc:
            logger.debug("mhctools.release_model_memory() failed: %s", exc)

    if not used_public_release:
        ww_mod = sys.modules.get("mhctools.warm_worker")
        if ww_mod is not None:
            close_fn = getattr(ww_mod, "close_warm_workers", None)
            if callable(close_fn):
                try:
                    closed_ret = close_fn()
                    closed_workers = int(closed_ret) if isinstance(closed_ret, int) else 1
                except Exception as exc:
                    logger.debug("mhctools.warm_worker.close_warm_workers() failed: %s", exc)

    extra_cleared = 0
    for mod_name in (
        "mhctools.bigmhc",
        "mhctools.caphla",
        "mhctools.spearmint",
        "mhctools.deeptap",
        "mhctools.tlstab",
    ):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        lock = getattr(mod, "_CACHE_LOCK", None)
        for attr in ("_MODEL_CACHE", "_FOLD_MODEL_CACHE"):
            cache = getattr(mod, attr, None)
            if not isinstance(cache, dict) or not cache:
                continue
            try:
                if lock is not None:
                    with lock:
                        extra_cleared += len(cache)
                        cache.clear()
                else:
                    extra_cleared += len(cache)
                    cache.clear()
            except Exception as exc:
                logger.debug("Failed clearing %s.%s: %s", mod_name, attr, exc)
    cleared_caches += extra_cleared

    if not used_public_release or extra_cleared > 0:
        gc.collect()
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            cuda_mod = getattr(torch_mod, "cuda", None)
            is_avail = getattr(cuda_mod, "is_available", None)
            empty_fn = getattr(cuda_mod, "empty_cache", None)
            if callable(is_avail) and callable(empty_fn):
                try:
                    if is_avail():
                        empty_fn()
                        cuda_emptied = 1
                except Exception as exc:
                    logger.debug("torch.cuda.empty_cache() failed: %s", exc)

    return {
        "closed_warm_workers": closed_workers,
        "cleared_model_caches": cleared_caches,
        "cuda_cache_emptied": cuda_emptied,
    }


def is_predictor_complete_in_archive(
    archive_dir: str | Path,
    capability: PredictorCapability,
    contexts_df: pd.DataFrame,
    alleles: Sequence[str],
    *,
    allowed_lengths: Sequence[int] | None = None,
    class_lengths: Mapping[str, Sequence[int]] | None = None,
    proteins_df: pd.DataFrame | None = None,
    flank_length: int | None = None,
    require_calibrated_ranks: bool = True,
) -> tuple[bool, int]:
    """Return ``(is_complete, n_covered_rows)`` if *archive_dir* already contains full outputs for *capability*.

    Allows resumed cloud runs to skip re-provisioning waves whose predictors
    are already 100% present and calibrated on disk (#1038).
    """
    archive_root = Path(archive_dir).expanduser().resolve()
    prots = _resolve_proteins_for_contexts(archive_root, contexts_df, proteins_df)
    resolved_flank_len = _resolve_archive_flank_length(archive_root, flank_length)
    eligible_inputs, _, excluded = prepare_predictor_inputs(
        contexts_df,
        capability,
        allowed_lengths=allowed_lengths,
        proteins_df=prots,
    )
    if not capability.is_allele_dependent:
        path = flank_exclusions_path(archive_root, capability.name)
        if path.is_file():
            saved = pd.read_parquet(path)
            if not (saved.empty and excluded.empty) and not saved.sort_values(
                "context_id", ignore_index=True
            ).equals(excluded.sort_values("context_id", ignore_index=True)):
                return False, 0
        elif not excluded.empty:
            return False, 0
        if not excluded.empty and not processing_parquet_path(archive_root, capability.name).is_file():
            return False, 0
    if eligible_inputs.empty:
        return True, 0

    if not capability.is_allele_dependent:
        out_path = processing_parquet_path(archive_root, capability.name)
        if not out_path.is_file():
            return False, 0
        key_cols = ["peptide", "n_flank", "c_flank"] if capability.uses_flanking_sequences else ["peptide"]
        existing = existing_key_frame(out_path, key_cols)
        missing = compute_missing_keys(eligible_inputs, existing, key_cols)
        return missing.empty, int(len(eligible_inputs) - len(missing))

    if not alleles:
        return True, 0

    base_key_cols = ["peptide", "n_flank", "c_flank"] if capability.uses_flanking_sequences else ["peptide"]
    routed = predictor_inputs_by_allele(eligible_inputs, capability, alleles, class_lengths=class_lengths)
    covered = 0
    for allele in alleles:
        al_str = str(allele)
        al_path = pmhc_allele_parquet_path(archive_root, capability.name, al_str)
        if not al_path.is_file():
            return False, covered
        existing_al = _existing_allele_keys(
            al_path,
            base_key_cols,
            contexts_df,
            proteins_df=prots,
            flank_length=resolved_flank_len,
        )
        missing_al = compute_missing_keys(routed[al_str], existing_al, base_key_cols)
        if not missing_al.empty:
            return False, covered
        if require_calibrated_ranks and capability.requires_calibration:
            df_al = pd.read_parquet(al_path)
            _, pr_col = _primary_score_and_rank_columns(capability, df_al)
            if pr_col is not None and (
                pr_col not in df_al.columns or not pd.to_numeric(df_al[pr_col], errors="coerce").notna().any()
            ):
                return False, covered
        covered += len(routed[al_str])
    return True, covered


def _group_pending_alleles_by_delta(
    pending_by_allele: Sequence[tuple[str, Path, pd.DataFrame]],
    base_key_cols: Sequence[str],
    *,
    max_alleles_per_batch: int = 32,
) -> list[tuple[pd.DataFrame, list[tuple[str, Path]]]]:
    """Group pending alleles sharing identical missing input contexts into bounded multi-allele batches (#1036).

    Allows predictors that lack ``.for_genotype()`` and ``predict(..., alleles=...)``
    (e.g. ``MHCPrime``, ``BigMHC_*``, ``CapHLA_*``, ``SPEARMINT``, ``NetMHCpan*``,
    ``NetMHCIIpan*``, ``HLApollo``) to load model weights once per allele batch
    instead of reloading once per individual allele.
    """
    key_list = list(base_key_cols)
    groups: list[tuple[pd.DataFrame, list[tuple[str, Path]]]] = []
    by_len: dict[int, list[int]] = {}
    for al_str, al_path, delta_al in pending_by_allele:
        n = len(delta_al)
        cand_keys = delta_al[key_list].reset_index(drop=True)
        matched_idx: int | None = None
        for g_idx in by_len.get(n, ()):
            rep_df = groups[g_idx][0]
            if cand_keys.equals(rep_df[key_list].reset_index(drop=True)):
                matched_idx = g_idx
                break
        if matched_idx is not None:
            groups[matched_idx][1].append((al_str, al_path))
        else:
            g_idx = len(groups)
            groups.append((delta_al, [(al_str, al_path)]))
            by_len.setdefault(n, []).append(g_idx)

    cap = max(1, int(max_alleles_per_batch))
    batches: list[tuple[pd.DataFrame, list[tuple[str, Path]]]] = []
    for delta_df, entries in groups:
        for start in range(0, len(entries), cap):
            batches.append((delta_df, entries[start : start + cap]))
    return batches


def _write_scored_allele_parquet(
    al_str: str,
    al_path: Path,
    new_al_df: pd.DataFrame,
    *,
    archive_dir: str | Path,
    capability: PredictorCapability,
    contexts_df: pd.DataFrame,
    prots: pd.DataFrame | None,
    resolved_flank_len: int,
    key_cols: list[str],
    compact_ids: bool,
    resume: bool,
    float_precision: str,
) -> None:
    """Persist one allele's scored rows atomically, merging incrementally on partial resume."""
    to_write = (
        _compact_table_to_context_ids(
            new_al_df,
            contexts_df,
            capability,
            proteins_df=prots,
            flank_length=resolved_flank_len,
        )
        if compact_ids
        else new_al_df
    )
    dedup_cols = (
        ["context_id", "allele"]
        if ("context_id" in to_write.columns and "peptide" not in to_write.columns)
        else key_cols
    )
    if resume and al_path.is_file():
        # Existing allele had partial rows (e.g. newly added overlay peptides): merge only THIS allele
        old_al = pd.read_parquet(al_path)
        if not old_al.empty and not to_write.empty:
            # Reconcile schema if compact_ids setting changed between runs
            if ("context_id" in old_al.columns) != ("context_id" in to_write.columns):
                old_al = ProteomeArchive(archive_dir).pmhc(capability.name, alleles=[al_str])
                to_write = new_al_df
                dedup_cols = key_cols
            combined_al = (
                pd.concat([old_al, to_write], ignore_index=True)
                .drop_duplicates(subset=dedup_cols, keep="last")
                .reset_index(drop=True)
            )
        elif not old_al.empty:
            combined_al = old_al
        else:
            combined_al = to_write
        write_parquet_atomic(combined_al, al_path, float_precision=float_precision)
    else:
        write_parquet_atomic(to_write, al_path, float_precision=float_precision)


def run_predictor_local(
    capability: PredictorCapability,
    contexts_df: pd.DataFrame,
    alleles: Sequence[str],
    *,
    archive_dir: str | Path,
    species: str = "human",
    live_predictor: Any | None = None,
    resume: bool = True,
    reuse_archives: Sequence[str | Path] | None = None,
    allowed_lengths: Sequence[int] | None = None,
    class_lengths: Mapping[str, Sequence[int]] | None = None,
    per_allele_peptides: Mapping[str, set[str]] | None = None,
    candidate_allele_mask: pd.DataFrame | None = None,
    calibrate_ranks: bool = True,
    calibration_n_peptides: int = 10_000,
    calibration_seed: int = 42,
    calibration_dirs: Sequence[str | Path] | None = None,
    float_precision: str = "float32",
    compact_ids: bool = False,
    chunk_size: int = 250_000,
    return_frame: bool = True,
    dtu_cache: str | Path | None = None,
    netmhcpan_tarball: str | Path | None = None,
    proteins_df: pd.DataFrame | None = None,
    flank_length: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute one predictor locally with per-allele streaming Parquet writes and O(1) allele reuse.

    Never materializes an ``N_contexts x N_alleles`` cross-join in memory and
    never rewrites untouched existing allele files when new alleles are
    appended with ``resume=True`` (#962). When *reuse_archives* is provided,
    reuses existing per-allele and processing predictions from prior archive
    directories and computes only missing rows.
    """
    archive_root = Path(archive_dir).expanduser().resolve()
    reuse_roots: list[Path] = []
    if resume and reuse_archives:
        for raw_src in reuse_archives:
            p = Path(raw_src).expanduser().resolve()
            if p != archive_root and p.is_dir() and p not in reuse_roots:
                reuse_roots.append(p)

    prots = _resolve_proteins_for_contexts(archive_root, contexts_df, proteins_df)
    resolved_flank_len = _resolve_archive_flank_length(archive_root, flank_length)

    eligible_inputs, cap_stats, excluded = prepare_predictor_inputs(
        contexts_df,
        capability,
        allowed_lengths=allowed_lengths,
        proteins_df=prots,
    )

    if not capability.is_allele_dependent:
        audit = flank_exclusions_path(archive_root, capability.name)
        if excluded.empty:
            audit.unlink(missing_ok=True)
        else:
            write_parquet_atomic(excluded, audit)
        out_path = processing_parquet_path(archive_dir, capability.name)
        key_cols = ["peptide", "n_flank", "c_flank"] if capability.uses_flanking_sequences else ["peptide"]
        existing = existing_key_frame(out_path, key_cols) if resume else None
        delta_inputs = compute_missing_keys(eligible_inputs, existing, key_cols)
        n_reused = int(len(eligible_inputs) - len(delta_inputs))
        reused_sources: list[str] = []

        # Pull already-scored rows from any external reuse_archives before computing
        if reuse_roots and not delta_inputs.empty:
            reused_df, src_archives = _find_reusable_processing_rows(
                reuse_roots, capability.name, delta_inputs, key_cols
            )
            if reused_df is not None and not reused_df.empty:
                merge_parquet_incremental(
                    reused_df, out_path, key_cols, float_precision=float_precision
                )
                for src_archive in src_archives:
                    if src_archive not in reused_sources:
                        reused_sources.append(src_archive)
                existing = existing_key_frame(out_path, key_cols)
                delta_inputs = compute_missing_keys(eligible_inputs, existing, key_cols)
                n_reused = int(len(eligible_inputs) - len(delta_inputs))

        if delta_inputs.empty:
            if eligible_inputs.empty and not excluded.empty and (not resume or not out_path.is_file()):
                write_parquet_atomic(eligible_inputs, out_path)
            existing_full = (
                pd.read_parquet(out_path)
                if (return_frame and out_path.is_file())
                else pd.DataFrame(columns=key_cols)
            )
            return existing_full, {
                **cap_stats,
                "n_scored": 0,
                "n_reused": n_reused,
                "reused_from_archives": reused_sources,
                "float_precision": float_precision,
                "output_path": str(out_path),
            }

        predictor = instantiate_mhctools_predictor(
            capability,
            alleles=(),
            species=species,
            live_predictor=live_predictor,
            dtu_cache=dtu_cache,
            netmhcpan_tarball=netmhcpan_tarball,
        )
        scored_parts: list[pd.DataFrame] = []
        step = max(1, int(chunk_size))
        for start in range(0, len(delta_inputs), step):
            batch_df = delta_inputs.iloc[start : start + step].reset_index(drop=True)
            if _base_predictor_name(capability) == "pepsickle":
                part_df = _predict_pepsickle_multi_mode(predictor, batch_df, capability)
            elif capability.max_precursor_length is not None:
                part_df = _predict_precursor_overhangs(predictor, batch_df, capability)
            else:
                raw_res = _call_predictor_batch(
                    predictor,
                    batch_df["peptide"].tolist(),
                    n_flanks=batch_df["n_flank"].tolist() if capability.uses_flanking_sequences else None,
                    c_flanks=batch_df["c_flank"].tolist() if capability.uses_flanking_sequences else None,
                )
                prefix = _column_prefix_for(capability)
                part_df = batch_df[key_cols].copy()
                part_df[prefix] = _extract_first_scores(raw_res, len(batch_df))
            scored_parts.append(part_df)

        new_df = (
            scored_parts[0]
            if len(scored_parts) == 1
            else pd.concat(scored_parts, ignore_index=True)
        )
        if resume:
            merged = merge_parquet_incremental(
                new_df, out_path, key_cols, float_precision=float_precision
            )
        else:
            write_parquet_atomic(new_df, out_path, float_precision=float_precision)
            merged = new_df
        return (merged if return_frame else pd.DataFrame(columns=key_cols)), {
            **cap_stats,
            "n_scored": int(len(delta_inputs)),
            "n_reused": n_reused,
            "reused_from_archives": reused_sources,
            "float_precision": float_precision,
            "output_path": str(out_path),
        }

    # Allele-dependent pMHC predictor -> schema v2 per-allele immutable files:
    # pmhc/<predictor>/<SAFE_ALLELE>.parquet
    pred_dir = pmhc_predictor_dir(archive_dir, capability.name)
    legacy_v1_path = pmhc_parquet_path(archive_dir, capability.name)
    base_key_cols = ["peptide", "n_flank", "c_flank"] if capability.uses_flanking_sequences else ["peptide"]
    key_cols = [*base_key_cols, "allele"]

    # Worker-side per-model allele check against locally installed catalogs (#1003)
    skipped_unsupported_alleles: list[dict[str, str]] = []
    if live_predictor is None and alleles:
        _, definitive_rej, _ = _mhctools_filter_supported_alleles(capability, alleles)
        if definitive_rej:
            rej_set = {a for a, _ in definitive_rej}
            for rej_al, rej_reason in definitive_rej:
                logger.warning(
                    "Skipping unsupported allele %s for %s on worker: %s",
                    rej_al,
                    capability.name,
                    rej_reason,
                )
                skipped_unsupported_alleles.append({"allele": rej_al, "reason": rej_reason})
            alleles = [a for a in alleles if a not in rej_set]

    if not alleles or eligible_inputs.empty:
        return pd.DataFrame(columns=key_cols), {
            **cap_stats,
            "n_alleles": len(alleles),
            "alleles_scored": 0,
            "alleles_reused": 0,
            "n_scored": 0,
            "n_reused": 0,
            "skipped_unsupported_alleles": skipped_unsupported_alleles,
            "float_precision": float_precision,
            "compact_ids": bool(compact_ids),
            "schema_layout": "per_allele_v2",
            "output_dir": str(pred_dir),
        }

    # Precompute candidate_allele_mask peptide lookup by allele (O(N_mask), no cross-join)
    mask_by_allele: dict[str, set[str]] | None = None
    if candidate_allele_mask is not None and not candidate_allele_mask.empty:
        mask_by_allele = {
            str(al): set(grp["peptide"].tolist())
            for al, grp in candidate_allele_mask.groupby("allele", sort=False)
        }

    # Stage A: Plan per-allele deltas WITHOUT instantiating model weights or cross-joining
    pending_by_allele: list[tuple[str, Path, pd.DataFrame]] = []
    total_reused = 0
    alleles_reused = 0
    alleles_scored = 0
    reused_alleles_from_archives: dict[str, list[str]] = {}

    routed = predictor_inputs_by_allele(eligible_inputs, capability, alleles, class_lengths=class_lengths)
    for allele in alleles:
        al_str = str(allele)
        al_inputs = routed[al_str]
        if per_allele_peptides is not None and al_str in per_allele_peptides:
            al_inputs = al_inputs.loc[al_inputs["peptide"].isin(per_allele_peptides[al_str])].reset_index(drop=True)
        if mask_by_allele is not None:
            allowed_peps = mask_by_allele.get(al_str, set())
            al_inputs = al_inputs.loc[al_inputs["peptide"].isin(allowed_peps)].reset_index(drop=True)

        al_path = pmhc_allele_parquet_path(archive_dir, capability.name, al_str)
        if al_inputs.empty:
            if not resume or not al_path.is_file():
                write_parquet_atomic(
                    pd.DataFrame(columns=key_cols),
                    al_path,
                    float_precision=float_precision,
                )
            continue

        existing_al: pd.DataFrame | None = None
        if resume:
            existing_al = _existing_allele_keys(
                al_path,
                base_key_cols,
                contexts_df,
                proteins_df=prots,
                flank_length=resolved_flank_len,
            )
            if existing_al is None and legacy_v1_path.is_file():
                existing_al = _existing_legacy_v1_allele_keys(legacy_v1_path, al_str, base_key_cols)

        delta_al = compute_missing_keys(al_inputs, existing_al, base_key_cols)

        # Pull matching per-allele rows from reuse_archives before computing anything new
        if reuse_roots and not delta_al.empty:
            reused_al_df, src_archives = _find_reusable_allele_rows(
                reuse_roots, capability.name, al_str, delta_al, base_key_cols
            )
            if reused_al_df is not None and not reused_al_df.empty:
                to_save = (
                    _compact_table_to_context_ids(
                        reused_al_df,
                        contexts_df,
                        capability,
                        proteins_df=prots,
                        flank_length=resolved_flank_len,
                    )
                    if compact_ids
                    else reused_al_df
                )
                if al_path.is_file():
                    old_al = pd.read_parquet(al_path)
                    dedup_cols = (
                        ["context_id", "allele"]
                        if ("context_id" in to_save.columns and "peptide" not in to_save.columns)
                        else key_cols
                    )
                    combined_reused = (
                        pd.concat([old_al, to_save], ignore_index=True)
                        .drop_duplicates(subset=dedup_cols, keep="last")
                        .reset_index(drop=True)
                    )
                    write_parquet_atomic(combined_reused, al_path, float_precision=float_precision)
                else:
                    write_parquet_atomic(to_save, al_path, float_precision=float_precision)
                if src_archives:
                    reused_alleles_from_archives[al_str] = src_archives
                existing_al = _existing_allele_keys(
                    al_path,
                    base_key_cols,
                    contexts_df,
                    proteins_df=prots,
                    flank_length=resolved_flank_len,
                )
                delta_al = compute_missing_keys(al_inputs, existing_al, base_key_cols)

        reused_here = int(len(al_inputs) - len(delta_al))
        total_reused += reused_here
        if delta_al.empty:
            # 100% covered on disk: never touch or rewrite this allele's Parquet file!
            alleles_reused += 1
            continue
        pending_by_allele.append((al_str, al_path, delta_al))

    # Fast return when every requested allele is already complete on disk
    if not pending_by_allele:
        combined_out = (
            ProteomeArchive(archive_dir).pmhc(capability.name, alleles=alleles)
            if return_frame
            else pd.DataFrame(columns=key_cols)
        )
        return combined_out, {
            **cap_stats,
            "n_alleles": len(alleles),
            "alleles_scored": 0,
            "alleles_reused": alleles_reused,
            "reused_alleles_from_archives": reused_alleles_from_archives,
            "n_scored": 0,
            "n_reused": total_reused,
            "skipped_unsupported_alleles": skipped_unsupported_alleles,
            "calibrated_reference_rows": 0,
            "float_precision": float_precision,
            "compact_ids": bool(compact_ids),
            "schema_layout": "per_allele_v2",
            "output_dir": str(pred_dir),
        }

    # Stage B: Group pending alleles with identical missing contexts into
    # bounded batches (<= 32 alleles) and instantiate model weights once per
    # reusable instance / batch instead of reloading weights per allele (#1036).
    pending_alleles = [al for al, _, _ in pending_by_allele]
    allele_batches = _group_pending_alleles_by_delta(
        pending_by_allele,
        base_key_cols,
        max_alleles_per_batch=32,
    )

    calibrator = None
    calibrated_n = 0
    if calibrate_ranks and capability.requires_calibration:
        calibrator, ref_df = load_calibrator_from_archive(
            archive_root,
            capability,
            pending_alleles,
            calibration_dirs=calibration_dirs,
            seed=calibration_seed,
        )
        if ref_df is not None:
            calibrated_n = int(len(ref_df))

    shared_predictor: Any | None = None
    initial_predictor: Any | None = None
    initial_alleles: tuple[str, ...] = ()
    if live_predictor is not None:
        shared_predictor = live_predictor
    else:
        first_batch_alleles = [al for al, _ in allele_batches[0][1]]
        initial_predictor = instantiate_mhctools_predictor(
            capability,
            alleles=first_batch_alleles,
            species=species,
            presentation_allele_mode="per_allele",
            dtu_cache=dtu_cache,
            netmhcpan_tarball=netmhcpan_tarball,
        )
        initial_alleles = tuple(first_batch_alleles)
        if callable(getattr(initial_predictor, "for_genotype", None)):
            # Share loaded weights across all pending alleles via zero-reload views;
            # MHCflurry.for_genotype requires all requested alleles to be configured.
            if set(pending_alleles).issubset(set(initial_alleles)):
                shared_predictor = initial_predictor
            else:
                shared_predictor = instantiate_mhctools_predictor(
                    capability,
                    alleles=pending_alleles,
                    species=species,
                    presentation_allele_mode="per_allele",
                    dtu_cache=dtu_cache,
                    netmhcpan_tarball=netmhcpan_tarball,
                )
        elif _predict_fn_accepts_kwarg(initial_predictor, "alleles"):
            shared_predictor = initial_predictor

    if calibrate_ranks and capability.requires_calibration and calibrator is None:
        if shared_predictor is not None:
            cal_predictor = shared_predictor
        elif initial_predictor is not None and set(pending_alleles).issubset(set(initial_alleles)):
            cal_predictor = initial_predictor
        else:
            cal_predictor = instantiate_mhctools_predictor(
                capability,
                alleles=pending_alleles,
                species=species,
                presentation_allele_mode="per_allele",
                dtu_cache=dtu_cache,
                netmhcpan_tarball=netmhcpan_tarball,
            )
        calibrator, ref_df = calibrate_predictor_on_proteome(
            cal_predictor,
            capability,
            contexts_df,
            pending_alleles,
            archive_dir=archive_dir,
            n_peptides=calibration_n_peptides,
            seed=calibration_seed,
            proteins_df=prots,
            allowed_lengths=allowed_lengths,
            class_lengths=class_lengths,
        )
        if ref_df is not None:
            calibrated_n = int(len(ref_df))

    # Stage C: Stream bounded multi-allele chunks -> atomic per-allele Parquet.
    # Batch alleles sharing identical missing contexts on BOTH shared_predictor
    # (e.g. MHCflurry via .for_genotype(batch_alleles) in per_allele mode so
    # the 15-aa processing convnet runs once per batch instead of N_alleles
    # times, #1050) and non-shared predictors (#1036).
    total_scored = 0
    step = max(1, int(chunk_size))
    for batch_idx, (batch_delta, batch_entries) in enumerate(allele_batches):
        batch_alleles = [al for al, _ in batch_entries]
        owns_batch_predictor = False
        if shared_predictor is not None:
            batch_predictor, batch_pass_al_kwarg = _view_for_allele_subset(
                shared_predictor,
                batch_alleles,
                presentation_allele_mode="per_allele",
            )
        else:
            if batch_idx == 0 and initial_predictor is not None:
                batch_predictor = initial_predictor
                initial_predictor = None
            else:
                batch_predictor = instantiate_mhctools_predictor(
                    capability,
                    alleles=batch_alleles,
                    species=species,
                    presentation_allele_mode="per_allele",
                    dtu_cache=dtu_cache,
                    netmhcpan_tarball=netmhcpan_tarball,
                )
            owns_batch_predictor = True
            batch_pass_al_kwarg = _predict_fn_accepts_kwarg(batch_predictor, "alleles")

        batch_step = max(1, step // max(1, len(batch_alleles)))
        frames_by_allele: dict[str, list[pd.DataFrame]] = {al: [] for al in batch_alleles}
        exact_lookup = {al: al for al in batch_alleles}
        canon_lookup = {(canonical_allele_name(al) or al): al for al in batch_alleles}

        for start in range(0, len(batch_delta), batch_step):
            sub_inputs = batch_delta.iloc[start : start + batch_step].reset_index(drop=True)
            raw_res = _call_predictor_batch(
                batch_predictor,
                sub_inputs["peptide"].tolist(),
                n_flanks=sub_inputs["n_flank"].tolist() if capability.uses_flanking_sequences else None,
                c_flanks=sub_inputs["c_flank"].tolist() if capability.uses_flanking_sequences else None,
                alleles=batch_alleles if batch_pass_al_kwarg else None,
                presentation_allele_mode="per_allele",
            )
            chunk_df = _results_to_pmhc_dataframe(
                raw_res, sub_inputs, capability, batch_alleles, calibrator=calibrator
            )
            if chunk_df.empty:
                continue
            if "allele" in chunk_df.columns:
                for raw_al_val, grp_df in chunk_df.groupby("allele", sort=False):
                    raw_al_str = str(raw_al_val)
                    target_al = exact_lookup.get(raw_al_str) or canon_lookup.get(
                        canonical_allele_name(raw_al_str) or raw_al_str
                    )
                    if target_al is None:
                        continue
                    part = grp_df.reset_index(drop=True)
                    if raw_al_str != target_al:
                        part = part.copy()
                        part["allele"] = target_al
                    frames_by_allele[target_al].append(part)
            elif len(batch_alleles) == 1:
                frames_by_allele[batch_alleles[0]].append(chunk_df)

        if owns_batch_predictor:
            del batch_predictor
        for al_str, al_path in batch_entries:
            al_frames = frames_by_allele[al_str]
            new_al_df = (
                pd.concat(al_frames, ignore_index=True)
                if al_frames
                else pd.DataFrame(columns=key_cols)
            )
            _write_scored_allele_parquet(
                al_str,
                al_path,
                new_al_df,
                archive_dir=archive_dir,
                capability=capability,
                contexts_df=contexts_df,
                prots=prots,
                resolved_flank_len=resolved_flank_len,
                key_cols=key_cols,
                compact_ids=compact_ids,
                resume=resume,
                float_precision=float_precision,
            )
            alleles_scored += 1
            total_scored += int(len(batch_delta))

    combined_out = (
        ProteomeArchive(archive_dir).pmhc(capability.name, alleles=alleles)
        if return_frame
        else pd.DataFrame(columns=key_cols)
    )
    return combined_out, {
        **cap_stats,
        "n_alleles": len(alleles),
        "alleles_scored": alleles_scored,
        "alleles_reused": alleles_reused,
        "reused_alleles_from_archives": reused_alleles_from_archives,
        "n_scored": total_scored,
        "n_reused": total_reused,
        "skipped_unsupported_alleles": skipped_unsupported_alleles,
        "calibrated_reference_rows": calibrated_n,
        "float_precision": float_precision,
        "compact_ids": bool(compact_ids),
        "schema_layout": "per_allele_v2",
        "output_dir": str(pred_dir),
    }


def _results_to_haplotype_dataframe(
    results: Any,
    input_df: pd.DataFrame,
    capability: PredictorCapability,
    *,
    sample_name: str,
    allele_set_str: str,
) -> pd.DataFrame:
    """Normalize joint allele-set (haplotype) predictions into one row per peptide context."""
    use_flanks = capability.uses_flanking_sequences
    prefix = _column_prefix_for(capability)
    pres_col = f"{prefix}_haplotype_pres"
    pr_col = f"{prefix}_haplotype_pres_pr"
    base_cols = ["peptide", "n_flank", "c_flank"] if use_flanks else ["peptide"]

    peptides = input_df["peptide"].tolist()
    n_flanks = input_df["n_flank"].tolist() if use_flanks else [""] * len(peptides)
    c_flanks = input_df["c_flank"].tolist() if use_flanks else [""] * len(peptides)

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(results):
        preds = getattr(item, "preds", None)
        if preds is None:
            preds = [item]
        pep = peptides[idx] if idx < len(peptides) else str(getattr(item, "peptide", ""))
        nf = n_flanks[idx] if idx < len(n_flanks) else ""
        cf = c_flanks[idx] if idx < len(c_flanks) else ""

        best_allele = ""
        best_score = float("nan")
        best_pr = float("nan")
        for pred in preds:
            kind_lower = str(getattr(pred, "kind", "") or "").lower()
            if "presentation" not in kind_lower and kind_lower != "":
                continue
            sc = getattr(pred, "score", None)
            if sc is None:
                sc = getattr(pred, "value", None)
            pr = getattr(pred, "percentile_rank", None)
            al = str(getattr(pred, "allele", "") or "")
            if sc is not None and math.isfinite(float(sc)):
                if math.isnan(best_score) or float(sc) > best_score:
                    best_score = float(sc)
                    best_pr = float(pr) if pr is not None and math.isfinite(float(pr)) else float("nan")
                    best_allele = al

        row: dict[str, Any] = {"peptide": pep}
        if use_flanks:
            row["n_flank"] = nf
            row["c_flank"] = cf
        row["sample_name"] = sample_name
        row["allele_set"] = allele_set_str
        row["best_allele"] = best_allele
        row[pres_col] = best_score
        row[pr_col] = best_pr
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=[*base_cols, "sample_name", "allele_set", "best_allele", pres_col, pr_col])
    return pd.DataFrame(rows)


_DECOMPOSABLE_HAPLOTYPE_BASE_PREDICTORS: frozenset[str] = frozenset({"mhcflurry"})


def is_decomposable_haplotype_predictor(capability: PredictorCapability | str) -> bool:
    """Return ``True`` when a predictor's default haplotype score is an exact per-allele max.

    For default ``MHCflurry`` (``mhcflurry``, ``mhcflurry-no-flank``, and
    ``mhcflurry-flank<N>`` under default min-IC50 affinity pooling),
    ``Class1PresentationPredictor.predict()`` takes ``argmin_a affinity(p, a)``
    with allele-independent processing and a single global presentation
    percentile table, making haplotype presentation mathematically equal to
    ``argmax_a presentation_score(p, a)`` with genotype-order tie-breaking
    (#1050).

    Parameters
    ----------
    capability : PredictorCapability or str
        Predictor capability or name.

    Returns
    -------
    bool
    """
    cap = capability if isinstance(capability, PredictorCapability) else resolve_predictor_capability(capability)
    return cap.supports_haplotype_mode and _base_predictor_name(cap) in _DECOMPOSABLE_HAPLOTYPE_BASE_PREDICTORS


def _pmhc_presentation_columns(capability: PredictorCapability) -> tuple[str, str]:
    """Return ``(pres_col, pres_pr_col)`` in per-allele ``pmhc/`` Parquet files for *capability*."""
    base_name = _base_predictor_name(capability)
    flank_suffix = _flank_column_suffix(capability)
    if base_name == "mhcflurry":
        if flank_suffix == "":
            return "mhcflurry_pres", "mhcflurry_pres_pr"
        if flank_suffix == "_no_flank":
            return "mhcflurry_pres_no_flank", "mhcflurry_pres_no_flank_pr"
        p = f"mhcflurry{flank_suffix}"
        return f"{p}_pres", f"{p}_pres_pr"
    prefix = _column_prefix_for(capability)
    return f"{prefix}_pres", f"{prefix}_pres_pr"


def derive_haplotype_from_per_allele(
    archive_dir: str | Path,
    capability: PredictorCapability | str,
    sample_allele_sets: Mapping[str, Sequence[str]],
    *,
    contexts_df: pd.DataFrame | None = None,
    allowed_lengths: Sequence[int] | None = None,
    float_precision: str = "float32",
    resume: bool = True,
    reuse_archives: Sequence[str | Path] | None = None,
    proteins_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Derive ``haplotype/<predictor>/<SAMPLE>.parquet`` directly from per-allele ``pmhc/`` outputs (#1050).

    Avoids launching a redundant neural/GPU pass for decomposable predictors
    such as default ``MHCflurry`` (``mhcflurry``, ``mhcflurry-flank<N>``,
    ``mhcflurry-no-flank``) when per-allele ``pmhc/<predictor>/<ALLELE>.parquet``
    files already cover every allele in a sample's genotype. Ties break in the
    exact genotype allele order. Samples missing any per-allele coverage are
    reported in ``missing_samples`` without writing partial files so callers
    can fall back to model inference.

    Parameters
    ----------
    archive_dir : str or Path
        Target proteome archive directory.
    capability : PredictorCapability or str
        Haplotype-capable predictor (must satisfy
        :func:`is_decomposable_haplotype_predictor`).
    sample_allele_sets : mapping of str -> sequence of str
        Mapping from sample name to MHC allele list.
    contexts_df : pandas.DataFrame, optional
        Optional target contexts DataFrame. When supplied, checks that every
        eligible context is covered by each allele in the sample's genotype
        before deriving the sample.
    allowed_lengths : sequence of int, optional
        Optional peptide length restriction for *contexts_df*.
    float_precision : str, default "float32"
        Output float precision for Parquet serialization.
    resume : bool, default True
        When ``True``, skips samples already complete on disk and searches
        *reuse_archives* for per-allele Parquet files.
    reuse_archives : sequence of str or Path, optional
        Additional archive directories searched for per-allele ``pmhc/`` files.
    proteins_df : pandas.DataFrame, optional
        Optional ``proteins.parquet`` frame for flank reconstruction.

    Returns
    -------
    dict[str, Any]
        Summary containing ``samples_derived``, ``samples_reused``,
        ``samples_skipped``, ``missing_samples``, ``n_derived``,
        ``derived_from_per_allele``, and ``output_dir``.
    """
    cap = capability if isinstance(capability, PredictorCapability) else resolve_predictor_capability(capability)
    pred_dir = haplotype_predictor_dir(archive_dir, cap.name)
    if not is_decomposable_haplotype_predictor(cap) or not sample_allele_sets:
        return {
            "samples_derived": 0,
            "samples_reused": 0,
            "samples_skipped": {},
            "missing_samples": list(sample_allele_sets.keys()),
            "n_derived": 0,
            "derived_from_per_allele": False,
            "output_dir": str(pred_dir),
        }

    archive_root = Path(archive_dir).expanduser().resolve()
    search_archives: list[Path] = [archive_root]
    if resume and reuse_archives:
        for raw_src in reuse_archives:
            p = Path(raw_src).expanduser().resolve()
            if p.is_dir() and p not in search_archives:
                search_archives.append(p)

    base_key_cols = ["peptide", "n_flank", "c_flank"] if cap.uses_flanking_sequences else ["peptide"]
    prefix = _column_prefix_for(cap)
    hap_pres_col = f"{prefix}_haplotype_pres"
    hap_pr_col = f"{prefix}_haplotype_pres_pr"
    pmhc_pres_col, pmhc_pr_col = _pmhc_presentation_columns(cap)
    max_hap = cap.max_haplotype_alleles or 6

    eligible_inputs: pd.DataFrame | None = None
    if contexts_df is not None:
        prots = _resolve_proteins_for_contexts(archive_root, contexts_df, proteins_df)
        eligible_inputs, _ = filter_contexts_for_capability(
            contexts_df,
            cap,
            allowed_lengths=allowed_lengths,
            proteins_df=prots,
        )

    from .alleles import split_alleles_by_mhc_class

    # Cache loaded per-allele frames within this call so shared alleles across samples load once
    allele_frame_cache: dict[str, pd.DataFrame | None] = {}

    def _load_allele_pmhc(al_str: str) -> pd.DataFrame | None:
        if al_str in allele_frame_cache:
            return allele_frame_cache[al_str]
        for src_root in search_archives:
            al_pq = pmhc_allele_parquet_path(src_root, cap.name, al_str)
            if not al_pq.is_file():
                continue
            try:
                df = ProteomeArchive(src_root).pmhc(cap.name, alleles=[al_str])
            except (OSError, ValueError) as exc:
                logger.warning("Could not read %s for haplotype derivation: %s", al_pq, exc)
                continue
            if df.empty or pmhc_pres_col not in df.columns or not all(c in df.columns for c in base_key_cols):
                continue
            keep_cols = [*base_key_cols, pmhc_pres_col]
            if pmhc_pr_col in df.columns:
                keep_cols.append(pmhc_pr_col)
            sub = df[keep_cols].drop_duplicates(subset=base_key_cols, keep="last").reset_index(drop=True)
            if pmhc_pr_col not in sub.columns:
                sub[pmhc_pr_col] = float("nan")
            allele_frame_cache[al_str] = sub
            return sub
        allele_frame_cache[al_str] = None
        return None

    samples_derived = 0
    samples_reused = 0
    n_derived = 0
    samples_skipped: dict[str, str] = {}
    missing_samples: list[str] = []
    derived_by_genotype: dict[tuple[str, ...], Path] = {}

    for sname_raw, raw_als in sample_allele_sets.items():
        sname = str(sname_raw)
        c1, c2, other = split_alleles_by_mhc_class(raw_als)
        if cap.mhc_class == "I":
            sample_als = c1 + other
        elif cap.mhc_class == "II":
            sample_als = c2
        else:
            sample_als = c1 + c2 + other

        if not sample_als:
            samples_skipped[sname] = f"no MHC Class {cap.mhc_class} alleles in genotype"
            continue
        if len(sample_als) > max_hap:
            samples_skipped[sname] = (
                f"genotype has {len(sample_als)} Class {cap.mhc_class} alleles "
                f"(exceeds {cap.name} haplotype limit of {max_hap})"
            )
            continue

        allele_set_str = format_allele_set(sample_als)
        out_path = haplotype_sample_parquet_path(archive_root, cap.name, sname)

        # Already complete on disk?
        if resume and out_path.is_file() and eligible_inputs is not None:
            existing = existing_key_frame(out_path, [*base_key_cols, "allele_set"])
            req = eligible_inputs.copy()
            req["allele_set"] = allele_set_str
            if compute_missing_keys(req, existing, [*base_key_cols, "allele_set"]).empty:
                samples_reused += 1
                continue

        if eligible_inputs is not None and eligible_inputs.empty:
            samples_skipped[sname] = "no eligible contexts"
            continue

        # The canonical allele_set is sorted, but ties depend on input order.
        if sample_als in derived_by_genotype:
            src_path = derived_by_genotype[sample_als]
            cloned = pd.read_parquet(src_path)
            cloned["sample_name"] = sname
            write_parquet_atomic(cloned, out_path, float_precision=float_precision)
            samples_derived += 1
            n_derived += int(len(cloned))
            continue

        # Align by context. Without an explicit target, every allele must
        # cover exactly the same keys. Keep the first allele on score ties.
        target = eligible_inputs
        hap_df = None
        for al_str in sample_als:
            al_df = _load_allele_pmhc(al_str)
            if al_df is None or al_df.empty:
                break
            if target is None:
                target = al_df[base_key_cols]
            if eligible_inputs is None and len(al_df) != len(target):
                break
            aligned = target[base_key_cols].merge(al_df, on=base_key_cols, how="left", validate="one_to_one")
            scores = pd.to_numeric(aligned[pmhc_pres_col], errors="coerce")
            if not np.isfinite(scores.to_numpy(dtype=float)).all():
                break
            ranks = pd.to_numeric(aligned[pmhc_pr_col], errors="coerce")
            if hap_df is None:
                hap_df = aligned[base_key_cols].copy()
                hap_df["sample_name"] = sname
                hap_df["allele_set"] = allele_set_str
                hap_df["best_allele"] = al_str
                hap_df[hap_pres_col] = scores.astype(float)
                hap_df[hap_pr_col] = ranks.astype(float)
            else:
                improved = scores > hap_df[hap_pres_col]
                hap_df.loc[improved, "best_allele"] = al_str
                hap_df.loc[improved, hap_pres_col] = scores[improved]
                hap_df.loc[improved, hap_pr_col] = ranks[improved]
        else:
            if hap_df is not None:
                write_parquet_atomic(hap_df, out_path, float_precision=float_precision)
                derived_by_genotype[sample_als] = out_path
                samples_derived += 1
                n_derived += int(len(hap_df))
                continue
        missing_samples.append(sname)

    return {
        "samples_derived": samples_derived,
        "samples_reused": samples_reused,
        "samples_skipped": samples_skipped,
        "missing_samples": missing_samples,
        "n_derived": n_derived,
        "derived_from_per_allele": bool(samples_derived > 0 and not missing_samples),
        "output_dir": str(pred_dir),
    }


def run_haplotype_predictor_local(
    capability: PredictorCapability,
    contexts_df: pd.DataFrame,
    sample_allele_sets: Mapping[str, Sequence[str]],
    *,
    archive_dir: str | Path,
    species: str = "human",
    live_predictor: Any | None = None,
    resume: bool = True,
    reuse_archives: Sequence[str | Path] | None = None,
    allowed_lengths: Sequence[int] | None = None,
    float_precision: str = "float32",
    chunk_size: int = 250_000,
    dtu_cache: str | Path | None = None,
    netmhcpan_tarball: str | Path | None = None,
    proteins_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run one haplotype-capable predictor over each sample's joint allele set.

    Persists immutable per-sample Parquet files under
    ``haplotype/<predictor>/<SAFE_SAMPLE>.parquet`` carrying ``sample_name``,
    canonical ``allele_set``, ``best_allele``, and joint haplotype presentation
    scores / percentile ranks without polluting per-allele ``pmhc/`` tables.
    Reuses existing matching-genotype haplotype tables both across samples
    within the same archive and across any *reuse_archives* before computing
    only missing contexts or unseen genotypes.
    """
    if not capability.supports_haplotype_mode or not sample_allele_sets:
        return {"samples_scored": 0, "samples_reused": 0, "samples_skipped": {}, "haplotype_reuse": {}}

    archive_root = Path(archive_dir).expanduser().resolve()
    search_archives: list[Path] = [archive_root]
    if resume and reuse_archives:
        for raw_src in reuse_archives:
            p = Path(raw_src).expanduser().resolve()
            if p.is_dir() and p not in search_archives:
                search_archives.append(p)

    prots = _resolve_proteins_for_contexts(archive_root, contexts_df, proteins_df)
    eligible_inputs, cap_stats = filter_contexts_for_capability(
        contexts_df,
        capability,
        allowed_lengths=allowed_lengths,
        proteins_df=prots,
    )
    pred_dir = haplotype_predictor_dir(archive_dir, capability.name)
    base_key_cols = ["peptide", "n_flank", "c_flank"] if capability.uses_flanking_sequences else ["peptide"]
    max_hap = capability.max_haplotype_alleles or 6

    samples_skipped: dict[str, str] = {}
    haplotype_reuse: dict[str, dict[str, Any]] = {}
    pending_samples: list[tuple[str, tuple[str, ...], str, Path, pd.DataFrame]] = []
    # Deduplicate identical unseen genotypes within the same invocation so two
    # samples with the exact same allele_set only invoke the predictor ONCE!
    can_derive = live_predictor is None and is_decomposable_haplotype_predictor(capability)
    seen_pending_genotypes: dict[str | tuple[str, ...], tuple[str, Path]] = {}
    duplicate_genotype_targets: list[tuple[str, str, Path, Path]] = []
    samples_reused = 0
    total_reused = 0
    all_needed_alleles: list[str] = []

    from .alleles import split_alleles_by_mhc_class

    for sname, raw_als in sample_allele_sets.items():
        c1, c2, other = split_alleles_by_mhc_class(raw_als)
        if capability.mhc_class == "I":
            sample_als = c1 + other
        elif capability.mhc_class == "II":
            sample_als = c2
        else:
            sample_als = c1 + c2 + other

        if not sample_als:
            samples_skipped[str(sname)] = f"no MHC Class {capability.mhc_class} alleles in genotype"
            continue
        if len(sample_als) > max_hap:
            samples_skipped[str(sname)] = (
                f"genotype has {len(sample_als)} Class {capability.mhc_class} alleles "
                f"(exceeds {capability.name} haplotype limit of {max_hap})"
            )
            continue

        allele_set_str = format_allele_set(sample_als)
        out_path = haplotype_sample_parquet_path(archive_dir, capability.name, str(sname))
        existing = existing_key_frame(out_path, [*base_key_cols, "allele_set"]) if resume else None
        req = eligible_inputs.copy()
        req["allele_set"] = allele_set_str
        delta = compute_missing_keys(req, existing, [*base_key_cols, "allele_set"])

        # Check matching-genotype haplotype reuse across this archive & reuse_archives
        if resume and not delta.empty:
            reused_df, reuse_meta = _find_reusable_haplotype_rows(
                search_archives,
                capability.name,
                allele_set_str,
                delta[base_key_cols],
                base_key_cols,
                exclude_path=out_path if out_path.is_file() else None,
            )
            if reused_df is not None and not reused_df.empty:
                reused_copy = reused_df.copy()
                reused_copy["sample_name"] = str(sname)
                merge_parquet_incremental(
                    reused_copy,
                    out_path,
                    [*base_key_cols, "allele_set"],
                    float_precision=float_precision,
                )
                if reuse_meta is not None:
                    haplotype_reuse[str(sname)] = reuse_meta
                existing = existing_key_frame(out_path, [*base_key_cols, "allele_set"])
                delta = compute_missing_keys(req, existing, [*base_key_cols, "allele_set"])

        total_reused += int(len(req) - len(delta))
        if delta.empty:
            samples_reused += 1
            continue

        # If an earlier pending sample in THIS same call already computes the exact same genotype
        # over the exact same full context set, reuse its freshly computed file instead of scoring twice!
        genotype_key = sample_als if can_derive else allele_set_str
        if genotype_key in seen_pending_genotypes and len(delta) == len(req):
            src_sname, src_path = seen_pending_genotypes[genotype_key]
            duplicate_genotype_targets.append((str(sname), src_sname, src_path, out_path))
            continue

        pending_samples.append((str(sname), sample_als, allele_set_str, out_path, delta[base_key_cols].reset_index(drop=True)))
        if len(delta) == len(req):
            seen_pending_genotypes[genotype_key] = (str(sname), out_path)
        for al in sample_als:
            if al not in all_needed_alleles:
                all_needed_alleles.append(al)

    if not pending_samples:
        return {
            **cap_stats,
            "samples_scored": 0,
            "samples_reused": samples_reused,
            "samples_skipped": samples_skipped,
            "haplotype_reuse": haplotype_reuse,
            "n_scored": 0,
            "n_reused": total_reused,
            "output_dir": str(pred_dir),
        }

    # Fast exact CPU derivation from Stage 2 pmhc/<predictor>/*.parquet for
    # decomposable default MHCflurry variants (no live custom predictor) (#1050).
    samples_derived = 0
    n_derived = 0
    if can_derive:
        pending_map = {sname: list(sample_als) for sname, sample_als, _, _, _ in pending_samples}
        derived_res = derive_haplotype_from_per_allele(
            archive_root,
            capability,
            pending_map,
            contexts_df=contexts_df,
            allowed_lengths=allowed_lengths,
            float_precision=float_precision,
            resume=resume,
            reuse_archives=reuse_archives,
            proteins_df=prots,
        )
        samples_derived = int(derived_res.get("samples_derived", 0))
        n_derived = int(derived_res.get("n_derived", 0))
        missing_set = set(derived_res.get("missing_samples") or ())
        if samples_derived > 0:
            pending_samples = [entry for entry in pending_samples if entry[0] in missing_set]
            all_needed_alleles = []
            for _, sample_als, _, _, _ in pending_samples:
                for al in sample_als:
                    if al not in all_needed_alleles:
                        all_needed_alleles.append(al)

    if not pending_samples:
        # Clone freshly derived haplotype files onto any same-run duplicate genotypes
        for target_sname, src_sname, src_path, dst_path in duplicate_genotype_targets:
            if src_path.is_file():
                cloned = pd.read_parquet(src_path)
                cloned["sample_name"] = target_sname
                write_parquet_atomic(cloned, dst_path, float_precision=float_precision)
                haplotype_reuse[target_sname] = {
                    "reused_from_archive": str(archive_root),
                    "reused_from_sample": src_sname,
                    "reused_from_file": str(src_path),
                }
                samples_reused += 1
                total_reused += int(len(cloned))
        return {
            **cap_stats,
            "samples_scored": samples_derived,
            "samples_reused": samples_reused,
            "samples_skipped": samples_skipped,
            "haplotype_reuse": haplotype_reuse,
            "n_scored": n_derived,
            "n_reused": total_reused,
            "derived_from_per_allele": True,
            "output_dir": str(pred_dir),
        }

    # Share weights across samples via .for_genotype() without double-instantiating (#1050)
    shared_predictor: Any | None = None
    if live_predictor is not None:
        shared_predictor = live_predictor
    elif all_needed_alleles:
        if len(pending_samples) == 1:
            shared_predictor = instantiate_mhctools_predictor(
                capability,
                alleles=pending_samples[0][1],
                species=species,
                presentation_allele_mode="haplotype",
                dtu_cache=dtu_cache,
                netmhcpan_tarball=netmhcpan_tarball,
            )
        else:
            probe = instantiate_mhctools_predictor(
                capability,
                alleles=all_needed_alleles,
                species=species,
                presentation_allele_mode="per_allele",
                dtu_cache=dtu_cache,
                netmhcpan_tarball=netmhcpan_tarball,
            )
            if callable(getattr(probe, "for_genotype", None)) or _predict_fn_accepts_kwarg(probe, "alleles"):
                shared_predictor = probe

    samples_scored = samples_derived
    total_scored = n_derived
    step = max(1, int(chunk_size))
    for sname, sample_als, allele_set_str, out_path, delta_df in pending_samples:
        if shared_predictor is not None:
            s_predictor, pass_al_kwarg = _view_for_allele_subset(
                shared_predictor,
                sample_als,
                presentation_allele_mode="haplotype",
            )
        else:
            s_predictor = instantiate_mhctools_predictor(
                capability,
                alleles=sample_als,
                species=species,
                presentation_allele_mode="haplotype",
                dtu_cache=dtu_cache,
                netmhcpan_tarball=netmhcpan_tarball,
            )
            pass_al_kwarg = _predict_fn_accepts_kwarg(s_predictor, "alleles")

        chunks: list[pd.DataFrame] = []
        for start in range(0, len(delta_df), step):
            sub_in = delta_df.iloc[start : start + step].reset_index(drop=True)
            raw_res = _call_predictor_batch(
                s_predictor,
                sub_in["peptide"].tolist(),
                n_flanks=sub_in["n_flank"].tolist() if capability.uses_flanking_sequences else None,
                c_flanks=sub_in["c_flank"].tolist() if capability.uses_flanking_sequences else None,
                alleles=sample_als if pass_al_kwarg else None,
                presentation_allele_mode="haplotype",
            )
            chunks.append(
                _results_to_haplotype_dataframe(
                    raw_res,
                    sub_in,
                    capability,
                    sample_name=sname,
                    allele_set_str=allele_set_str,
                )
            )
        new_df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
        if resume and out_path.is_file():
            merge_parquet_incremental(
                new_df,
                out_path,
                [*base_key_cols, "allele_set"],
                float_precision=float_precision,
            )
        else:
            write_parquet_atomic(new_df, out_path, float_precision=float_precision)
        samples_scored += 1
        total_scored += int(len(delta_df))

    # Clone freshly computed haplotype files for any same-run duplicate genotypes
    for target_sname, src_sname, src_path, dst_path in duplicate_genotype_targets:
        if src_path.is_file():
            cloned = pd.read_parquet(src_path)
            cloned["sample_name"] = target_sname
            write_parquet_atomic(cloned, dst_path, float_precision=float_precision)
            haplotype_reuse[target_sname] = {
                "reused_from_archive": str(archive_root),
                "reused_from_sample": src_sname,
                "reused_from_file": str(src_path),
            }
            samples_reused += 1
            total_reused += int(len(cloned))

    return {
        **cap_stats,
        "samples_scored": samples_scored,
        "samples_reused": samples_reused,
        "samples_skipped": samples_skipped,
        "haplotype_reuse": haplotype_reuse,
        "n_scored": total_scored,
        "n_reused": total_reused,
        "output_dir": str(pred_dir),
    }


