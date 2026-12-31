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
import concurrent.futures
from contextlib import nullcontext
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import importlib
import inspect
import json
import logging
import math
import os
from pathlib import Path
import re
import shutil
import stat
import tarfile
import tempfile
import time
from typing import Any
import zipfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pyensembl import normalize_species_name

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
    processing_parquet_path,
    read_manifest,
    work_dir_path,
    write_json_atomic,
    write_parquet_atomic,
)
from .corpus import (
    contexts_need_flank_reconstruction,
    reconstruct_context_flanks,
    sample_reference_peptides,
)
from .dashboard import ProteomeProgressTracker, load_proteome_ledger, load_proteome_progress
from .scheduling import build_runplz_workload
from .planning import (
    PredictorCapability,
    _mhctools_filter_supported_alleles,
    build_wave_container_spec,
    build_wave_image_install_commands,
    filter_contexts_for_capability,
    parse_flank_variant_spec,
)
from .storage import (
    ProteomeStorageTarget,
    build_runplz_storage_spec,
    is_cloud_storage_uri,
    parse_storage_target,
    pull_file_from_cloud,
    sync_file_to_cloud,
)

logger = logging.getLogger(__name__)


#: Baseline throughput (pairs or contexts per second per worker) used for
#: target-duration shard sizing when ``shard_size=None`` (#964).
_WAVE_SHARD_DEFAULTS: dict[str, dict[str, Any]] = {
    "mhcflurry_gpu": {
        "throughput_per_sec": 120_000.0,
        "min_shard_items": 250_000,
        "max_shard_items": 1_000_000,
        "default_max_concurrency": 24,
        "shard_unit": "context_or_allele_batch",
    },
    "torch_pmhc_gpu": {
        "throughput_per_sec": 45_000.0,
        "min_shard_items": 250_000,
        "max_shard_items": 1_000_000,
        "default_max_concurrency": 24,
        "shard_unit": "context_or_allele_batch",
    },
    "proc_cpu": {
        "throughput_per_sec": 2_500.0,
        "min_shard_items": 50_000,
        "max_shard_items": 250_000,
        "default_max_concurrency": 32,
        "shard_unit": "context",
    },
    "hlapollo_cpu": {
        "throughput_per_sec": 2_000.0,
        "min_shard_items": 25_000,
        "max_shard_items": 50_000,
        "default_max_concurrency": 400,
        "shard_unit": "allele_length_chunk",
    },
    "dtu_cpu": {
        "throughput_per_sec": 3_500.0,
        "min_shard_items": 25_000,
        "max_shard_items": 50_000,
        "default_max_concurrency": 200,
        "shard_unit": "allele_length_chunk",
    },
}

_VM_POOL_BACKENDS: frozenset[str] = frozenset({"gcp", "aws", "brev"})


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
    system_packages: tuple[str, ...] = ()
    setup_commands: tuple[str, ...] = ()
    manual_assets: tuple[str, ...] = ()
    cwd: str | None = None
    torch_wheel_index: str | None = None
    package_installer: str = "uv"
    prebuilt_image: str | None = None
    n_shards: int = 1
    max_concurrency: int = 32
    target_shard_seconds: float = 300.0
    timeout_seconds: int = 3600
    retries_max: int = 3
    retry_memory_multiplier: float = 2.0
    retry_timeout_multiplier: float = 1.5
    shard_unit: str = "context"
    shard_items: int = 100_000

    def to_dict(self) -> dict[str, Any]:
        return {
            "wave_name": self.wave_name,
            "predictors": list(self.predictors),
            "base_image": self.base_image,
            "gpu": self.gpu,
            "memory_gb": self.memory_gb,
            "cpu": self.cpu,
            "system_packages": list(self.system_packages),
            "pip_packages": list(self.pip_packages),
            "setup_commands": list(self.setup_commands),
            "manual_assets": list(self.manual_assets),
            "env": dict(self.env),
            "cwd": self.cwd,
            "torch_wheel_index": self.torch_wheel_index,
            "package_installer": self.package_installer,
            "prebuilt_image": self.prebuilt_image,
            "n_shards": self.n_shards,
            "max_concurrency": self.max_concurrency,
            "target_shard_seconds": self.target_shard_seconds,
            "timeout_seconds": self.timeout_seconds,
            "retries_max": self.retries_max,
            "retry_memory_multiplier": self.retry_memory_multiplier,
            "retry_timeout_multiplier": self.retry_timeout_multiplier,
            "shard_unit": self.shard_unit,
            "shard_items": self.shard_items,
        }


def build_runplz_wave_specs(
    waves: Mapping[str, tuple[str, ...]],
    *,
    n_inputs: int,
    n_alleles: int = 1,
    shard_size: int | None = None,
    target_shard_seconds: float = 300.0,
    max_concurrency: int | None = None,
    retries_max: int = 3,
    retry_memory_multiplier: float = 2.0,
    retry_timeout_multiplier: float = 1.5,
    runplz_backend: str | None = None,
    accept_noncommercial: bool = False,
    topiary_spec: str | None = None,
) -> list[WaveExecutionSpec]:
    """Build conflict-free ``runplz`` wave specs with target-duration sharding and VM packing (#964, #1003).

    Derives ``system_packages``, ``pip_packages``, ``setup_commands``, and
    isolated worker virtualenvs from :func:`build_wave_container_spec` (which
    consults ``mhctools.metadata.runtime_requirements()``).

    When *runplz_backend* is a VM backend (``"gcp"``, ``"aws"``, ``"brev"``),
    packs CPU waves onto multi-core VMs (16 vCPU / 32 GB RAM, up to 4 VMs)
    instead of spawning 200–400 tiny VMs that exceed cloud quotas and waste
    VM boot time. Serverless backends (``"modal"``, ``"cloudflare"``) retain
    high single-container fan-out.
    """
    if shard_size is not None and shard_size < 1:
        raise ValueError(f"shard_size must be >= 1, got {shard_size!r}.")
    if target_shard_seconds <= 0:
        raise ValueError(f"target_shard_seconds must be > 0, got {target_shard_seconds!r}.")
    if max_concurrency is not None and max_concurrency < 1:
        raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency!r}.")

    eff_inputs = max(1, int(n_inputs))
    eff_alleles = max(1, int(n_alleles))
    is_vm_backend = str(runplz_backend or "").strip().lower() in _VM_POOL_BACKENDS
    specs: list[WaveExecutionSpec] = []
    for wave_name, pred_names in waves.items():
        cfg = build_wave_container_spec(
            wave_name,
            pred_names,
            accept_noncommercial=accept_noncommercial,
            topiary_spec=topiary_spec,
        )
        sdef = _WAVE_SHARD_DEFAULTS.get(wave_name, _WAVE_SHARD_DEFAULTS["proc_cpu"])
        is_proc_only = wave_name == "proc_cpu"
        total_work = eff_inputs if is_proc_only else eff_inputs * eff_alleles

        cpu = int(cfg["cpu"])
        memory_gb = int(cfg["memory_gb"])
        gpu = cfg.get("gpu")
        default_conc = int(sdef["default_max_concurrency"])
        min_items = int(sdef["min_shard_items"])
        max_items = int(sdef["max_shard_items"])
        throughput = float(sdef["throughput_per_sec"])

        # Pack multi-core VMs on GCP/AWS/Brev instead of 200-400 tiny VMs (#1003)
        if is_vm_backend:
            if gpu is None:
                if wave_name in ("dtu_cpu", "hlapollo_cpu"):
                    cpu = max(cpu, 16)
                    memory_gb = max(memory_gb, 32)
                    throughput = throughput * max(1.0, cpu / float(max(1, int(cfg["cpu"]))))
                    min_items = max(min_items, 100_000)
                    max_items = max(max_items, 500_000)
                else:
                    cpu = max(cpu, 8)
                    memory_gb = max(memory_gb, 32)
                default_conc = min(default_conc, 4)
            else:
                default_conc = min(default_conc, 4)

        if shard_size is not None:
            chosen_shard_items = int(shard_size)
            n_shards = max(1, math.ceil(eff_inputs / chosen_shard_items))
        else:
            raw_target_items = int(round(throughput * float(target_shard_seconds)))
            chosen_shard_items = max(min_items, min(max_items, raw_target_items))
            n_shards = max(1, math.ceil(total_work / max(1, chosen_shard_items)))

        wave_conc = (
            min(int(max_concurrency), n_shards)
            if max_concurrency is not None
            else min(default_conc, n_shards)
        )
        wave_conc = max(1, wave_conc)
        timeout_sec = max(1800, int(round(float(target_shard_seconds) * 6.0)))

        specs.append(
            WaveExecutionSpec(
                wave_name=wave_name,
                predictors=tuple(pred_names),
                base_image=str(cfg["base_image"]),
                gpu=gpu,
                memory_gb=memory_gb,
                cpu=cpu,
                system_packages=tuple(cfg.get("system_packages", ())),
                pip_packages=tuple(cfg.get("pip_packages", ())),
                setup_commands=tuple(cfg.get("setup_commands", ())),
                manual_assets=tuple(cfg.get("manual_assets", ())),
                env=dict(cfg.get("env", {})),
                cwd=cfg.get("cwd"),
                torch_wheel_index=cfg.get("torch_wheel_index"),
                package_installer=str(cfg.get("package_installer") or "uv"),
                n_shards=n_shards,
                max_concurrency=wave_conc,
                target_shard_seconds=float(target_shard_seconds),
                timeout_seconds=timeout_sec,
                retries_max=int(retries_max),
                retry_memory_multiplier=float(retry_memory_multiplier),
                retry_timeout_multiplier=float(retry_timeout_multiplier),
                shard_unit=str(sdef["shard_unit"]),
                shard_items=chosen_shard_items,
            )
        )
    return specs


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


def write_context_shards(
    contexts_df: pd.DataFrame,
    archive_dir: str | Path,
    *,
    shard_size: int = 250_000,
    partition_by_length: bool = False,
) -> list[dict[str, Any]]:
    """Persist deterministic input context shards under hidden ``.work/contexts/`` (Stage 0, #964).

    Returns a list of JSON-serializable shard descriptors (``shard_index``,
    ``path``, ``n_rows``, ``peptide_length``).
    """
    ctx_work_dir = work_dir_path(archive_dir) / "contexts"
    ctx_work_dir.mkdir(parents=True, exist_ok=True)
    # When contexts omit flanks (store_flanks=False), stage proteins.parquet alongside
    # shards so remote containers can reconstruct predictor flanks on demand.
    if contexts_need_flank_reconstruction(contexts_df):
        src_prots = Path(archive_dir) / "proteins.parquet"
        dst_prots = ctx_work_dir / "proteins.parquet"
        if src_prots.is_file() and not dst_prots.is_file():
            shutil.copy2(src_prots, dst_prots)
    if contexts_df.empty:
        out_path = ctx_work_dir / "shard=0000.parquet"
        write_parquet_atomic(contexts_df, out_path)
        return [{"shard_index": 0, "path": str(out_path), "n_rows": 0, "peptide_length": None}]

    step = max(1, int(shard_size))
    descriptors: list[dict[str, Any]] = []
    idx = 0
    if partition_by_length and "peptide" in contexts_df.columns:
        lens = contexts_df["peptide"].astype(str).str.len()
        for pep_len in sorted(int(x) for x in lens.unique().tolist()):
            sub = contexts_df.loc[lens == pep_len].reset_index(drop=True)
            for start in range(0, len(sub), step):
                chunk = sub.iloc[start : start + step].reset_index(drop=True)
                out_path = ctx_work_dir / f"len={pep_len}_shard={idx:04d}.parquet"
                write_parquet_atomic(chunk, out_path)
                descriptors.append({
                    "shard_index": idx,
                    "path": str(out_path),
                    "n_rows": int(len(chunk)),
                    "peptide_length": pep_len,
                })
                idx += 1
    else:
        for start in range(0, len(contexts_df), step):
            chunk = contexts_df.iloc[start : start + step].reset_index(drop=True)
            out_path = ctx_work_dir / f"shard={idx:04d}.parquet"
            write_parquet_atomic(chunk, out_path)
            descriptors.append({
                "shard_index": idx,
                "path": str(out_path),
                "n_rows": int(len(chunk)),
                "peptide_length": None,
            })
            idx += 1
    return descriptors


def make_runplz_group_id(
    species: str,
    ensembl_release: int | None,
    fingerprint: str,
) -> str:
    """Build a deterministic, ``runplz.monitor``-safe ``group_id`` label."""
    sp_clean = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in str(species).strip().lower())
    rel_clean = f"r{ensembl_release}" if ensembl_release is not None else "custom"
    hash8 = hashlib.sha256(str(fingerprint).encode("utf-8")).hexdigest()[:8]
    raw = f"proteome-{sp_clean}-{rel_clean}-{hash8}"
    return raw[:95]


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


def _ctor_accepts_kwarg(ctor: Any, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(ctor)
    except (TypeError, ValueError):
        return False
    return kwarg_name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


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

    if name == "human-tapsmm":
        from mhctools import HumanTAPSMM

        return HumanTAPSMM()

    if name == "mouse-tapsmm":
        from mhctools import MouseTAPSMM

        return MouseTAPSMM()

    if name == "netcleave-i":
        from mhctools import NetCleave_I

        return NetCleave_I()

    if name == "netcleave-ii":
        from mhctools import NetCleave_II

        return NetCleave_II()

    if name == "merops":
        from mhctools import MeropsCtslPWM

        return MeropsCtslPWM()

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
    extra_kwargs: dict[str, Any] = {}
    if capability.program_name is not None:
        extra_kwargs["program_name"] = capability.program_name
    if not capability.use_flanks:
        if _ctor_accepts_kwarg(ctor, "use_flanks"):
            extra_kwargs["use_flanks"] = False
        elif _ctor_accepts_kwarg(ctor, "use_context"):
            extra_kwargs["use_context"] = False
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
) -> tuple[Any | None, pd.DataFrame | None]:
    """Fit an on-the-fly per-allele ``RankCalibrator`` on *n_peptides* sampled from the target proteome.

    Persists ``calibration/<predictor>_ref10k.parquet`` when *archive_dir* is
    supplied so per-allele ``%Rank`` calibration is reproducible across
    unlisted human alleles and non-human alleles (DLA, H-2, Mamu, BoLA).
    """
    if not capability.is_allele_dependent or not alleles or contexts_df.empty:
        return None, None

    prots = _resolve_proteins_for_contexts(archive_dir, contexts_df, proteins_df)
    eligible_df, _ = filter_contexts_for_capability(contexts_df, capability, proteins_df=prots)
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
    per_allele_peptides: Mapping[str, set[str]] | None = None,
    candidate_allele_mask: pd.DataFrame | None = None,
    calibrate_ranks: bool = True,
    calibration_n_peptides: int = 10_000,
    calibration_seed: int = 42,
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

    eligible_inputs, cap_stats = filter_contexts_for_capability(
        contexts_df,
        capability,
        allowed_lengths=allowed_lengths,
        proteins_df=prots,
    )

    if not capability.is_allele_dependent:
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

    for allele in alleles:
        al_str = str(allele)
        al_inputs = eligible_inputs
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
            "calibrated_reference_rows": 0,
            "float_precision": float_precision,
            "compact_ids": bool(compact_ids),
            "schema_layout": "per_allele_v2",
            "output_dir": str(pred_dir),
        }

    # Stage B: Instantiate predictor once when reusable across alleles (via
    # .for_genotype() or alleles= kwarg), otherwise instantiate cleanly per
    # allele so single-allele scoring never re-evaluates all N alleles N times.
    pending_alleles = [al for al, _, _ in pending_by_allele]
    shared_predictor: Any | None = None
    if live_predictor is not None:
        shared_predictor = live_predictor
    else:
        probe = instantiate_mhctools_predictor(
            capability,
            alleles=pending_alleles[:1],
            species=species,
            presentation_allele_mode="per_allele",
            dtu_cache=dtu_cache,
            netmhcpan_tarball=netmhcpan_tarball,
        )
        if callable(getattr(probe, "for_genotype", None)):
            # Share loaded weights across all pending alleles via zero-reload views
            shared_predictor = instantiate_mhctools_predictor(
                capability,
                alleles=pending_alleles,
                species=species,
                presentation_allele_mode="per_allele",
                dtu_cache=dtu_cache,
                netmhcpan_tarball=netmhcpan_tarball,
            )
        elif len(pending_alleles) == 1 or _predict_fn_accepts_kwarg(probe, "alleles"):
            shared_predictor = probe

    calibrator = None
    calibrated_n = 0
    if calibrate_ranks and capability.requires_calibration:
        cal_predictor = (
            shared_predictor
            if shared_predictor is not None
            else instantiate_mhctools_predictor(
                capability,
                alleles=pending_alleles,
                species=species,
                presentation_allele_mode="per_allele",
                dtu_cache=dtu_cache,
                netmhcpan_tarball=netmhcpan_tarball,
            )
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
        )
        if ref_df is not None:
            calibrated_n = int(len(ref_df))

    # Stage C: Stream one allele at a time in bounded context chunks -> atomic per-allele Parquet
    total_scored = 0
    step = max(1, int(chunk_size))
    for al_str, al_path, delta_al in pending_by_allele:
        if shared_predictor is not None:
            al_predictor, pass_al_kwarg = _view_for_allele_subset(
                shared_predictor,
                [al_str],
                presentation_allele_mode="per_allele",
            )
        else:
            al_predictor = instantiate_mhctools_predictor(
                capability,
                alleles=[al_str],
                species=species,
                presentation_allele_mode="per_allele",
                dtu_cache=dtu_cache,
                netmhcpan_tarball=netmhcpan_tarball,
            )
            pass_al_kwarg = _predict_fn_accepts_kwarg(al_predictor, "alleles")

        chunk_frames: list[pd.DataFrame] = []
        for start in range(0, len(delta_al), step):
            sub_inputs = delta_al.iloc[start : start + step].reset_index(drop=True)
            raw_res = _call_predictor_batch(
                al_predictor,
                sub_inputs["peptide"].tolist(),
                n_flanks=sub_inputs["n_flank"].tolist() if capability.uses_flanking_sequences else None,
                c_flanks=sub_inputs["c_flank"].tolist() if capability.uses_flanking_sequences else None,
                alleles=[al_str] if pass_al_kwarg else None,
                presentation_allele_mode="per_allele",
            )
            chunk_df = _results_to_pmhc_dataframe(
                raw_res, sub_inputs, capability, [al_str], calibrator=calibrator
            )
            if not chunk_df.empty and "allele" in chunk_df.columns:
                chunk_df = chunk_df.loc[chunk_df["allele"] == al_str].reset_index(drop=True)
            if not chunk_df.empty:
                chunk_frames.append(chunk_df)

        new_al_df = (
            pd.concat(chunk_frames, ignore_index=True)
            if chunk_frames
            else pd.DataFrame(columns=key_cols)
        )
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

        alleles_scored += 1
        total_scored += int(len(delta_al))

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
    seen_pending_genotypes: dict[str, tuple[str, Path]] = {}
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
        if allele_set_str in seen_pending_genotypes and len(delta) == len(req):
            src_sname, src_path = seen_pending_genotypes[allele_set_str]
            duplicate_genotype_targets.append((str(sname), src_sname, src_path, out_path))
            continue

        pending_samples.append((str(sname), sample_als, allele_set_str, out_path, delta[base_key_cols].reset_index(drop=True)))
        if len(delta) == len(req):
            seen_pending_genotypes[allele_set_str] = (str(sname), out_path)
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

    # Share weights across samples via .for_genotype() when available
    shared_predictor: Any | None = None
    if live_predictor is not None:
        shared_predictor = live_predictor
    elif all_needed_alleles:
        probe = instantiate_mhctools_predictor(
            capability,
            alleles=pending_samples[0][1],
            species=species,
            presentation_allele_mode="haplotype",
            dtu_cache=dtu_cache,
            netmhcpan_tarball=netmhcpan_tarball,
        )
        if callable(getattr(probe, "for_genotype", None)):
            shared_predictor = instantiate_mhctools_predictor(
                capability,
                alleles=all_needed_alleles,
                species=species,
                presentation_allele_mode="per_allele",
                dtu_cache=dtu_cache,
                netmhcpan_tarball=netmhcpan_tarball,
            )
        elif len(pending_samples) == 1 or _predict_fn_accepts_kwarg(probe, "alleles"):
            shared_predictor = probe

    samples_scored = 0
    total_scored = 0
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


def _filter_callable_kwargs(fn: Any, candidate_kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Pass only kwargs accepted by *fn* (or all kwargs if *fn* takes ``**kwargs``)."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(candidate_kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(candidate_kwargs)
    return {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}


def _build_runplz_retries(runplz_mod: Any, spec: WaveExecutionSpec) -> Any:
    retries_cls = getattr(runplz_mod, "Retries", None)
    if retries_cls is None:
        return spec.retries_max
    try:
        return retries_cls(
            max_retries=spec.retries_max,
            memory_multiplier=spec.retry_memory_multiplier,
            timeout_multiplier=spec.retry_timeout_multiplier,
        )
    except TypeError:
        return spec.retries_max


def _build_wave_shard_payloads(
    spec: WaveExecutionSpec,
    *,
    archive_root: Path,
    storage_uri: str,
    alleles_by_predictor: Mapping[str, Sequence[str]],
    default_alleles: Sequence[str],
    context_shards: Sequence[Mapping[str, Any]],
    species: str,
    resume: bool,
    float_precision: str,
    compact_ids: bool,
    calibrate_ranks: bool,
    allowed_lengths_by_predictor: Mapping[str, Sequence[int]] | None = None,
    shard_output_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Expand one :class:`WaveExecutionSpec` into independent, immutable shard payloads."""
    # Gather union of alleles needed by predictors in this wave
    wave_alleles: list[str] = []
    for pname in spec.predictors:
        for al in alleles_by_predictor.get(pname, default_alleles):
            if al not in wave_alleles:
                wave_alleles.append(str(al))

    is_high_fanout_cpu = spec.shard_unit == "allele_length_chunk" and bool(wave_alleles)
    is_gpu_allele_batch = (
        spec.shard_unit == "context_or_allele_batch"
        and len(wave_alleles) > 1
        and spec.n_shards > len(context_shards)
    )

    payloads: list[dict[str, Any]] = []
    shard_idx = 0
    out_dir_base = shard_output_root if shard_output_root is not None else archive_root

    if is_high_fanout_cpu:
        # Partition by (allele_group, length-homogeneous context shard) so slow CPU
        # waves (HLApollo, NetMHCpan, NetMHCIIpan, NetMHCstabpan) fan out cleanly
        n_ctx = max(1, len(context_shards))
        n_allele_groups = max(1, min(len(wave_alleles), math.ceil(spec.n_shards / n_ctx)))
        group_size = max(1, math.ceil(len(wave_alleles) / n_allele_groups))
        allele_groups = [
            wave_alleles[i : i + group_size]
            for i in range(0, len(wave_alleles), group_size)
        ]
        for al_group in allele_groups:
            for ctx_shard in context_shards:
                per_pred_als = {
                    p: [a for a in alleles_by_predictor.get(p, default_alleles) if a in al_group]
                    for p in spec.predictors
                }
                payloads.append({
                    "wave_name": spec.wave_name,
                    "shard_index": shard_idx,
                    "predictors": list(spec.predictors),
                    "archive_dir": str(archive_root),
                    "shard_output_dir": str(out_dir_base / f"shard={shard_idx:04d}"),
                    "storage_uri": storage_uri,
                    "shard_contexts_path": str(ctx_shard["path"]),
                    "peptide_length": ctx_shard.get("peptide_length"),
                    "alleles": list(al_group),
                    "alleles_by_predictor": per_pred_als,
                    "allowed_lengths_by_predictor": {
                        p: list(allowed_lengths_by_predictor[p])
                        for p in spec.predictors
                        if allowed_lengths_by_predictor and p in allowed_lengths_by_predictor
                    },
                    "species": species,
                    "resume": bool(resume),
                    "float_precision": float_precision,
                    "compact_ids": bool(compact_ids),
                    "calibrate_ranks": bool(calibrate_ranks),
                })
                shard_idx += 1
    elif is_gpu_allele_batch:
        # Pack groups of 5-20 alleles per GPU shard to amortize CUDA weight loading
        n_ctx = max(1, len(context_shards))
        target_groups = max(1, min(len(wave_alleles), math.ceil(spec.n_shards / n_ctx)))
        group_size = max(1, math.ceil(len(wave_alleles) / target_groups))
        allele_groups = [
            wave_alleles[i : i + group_size]
            for i in range(0, len(wave_alleles), group_size)
        ]
        for al_group in allele_groups:
            for ctx_shard in context_shards:
                per_pred_als = {
                    p: [a for a in alleles_by_predictor.get(p, default_alleles) if a in al_group]
                    for p in spec.predictors
                }
                payloads.append({
                    "wave_name": spec.wave_name,
                    "shard_index": shard_idx,
                    "predictors": list(spec.predictors),
                    "archive_dir": str(archive_root),
                    "shard_output_dir": str(out_dir_base / f"shard={shard_idx:04d}"),
                    "storage_uri": storage_uri,
                    "shard_contexts_path": str(ctx_shard["path"]),
                    "peptide_length": ctx_shard.get("peptide_length"),
                    "alleles": list(al_group),
                    "alleles_by_predictor": per_pred_als,
                    "allowed_lengths_by_predictor": {
                        p: list(allowed_lengths_by_predictor[p])
                        for p in spec.predictors
                        if allowed_lengths_by_predictor and p in allowed_lengths_by_predictor
                    },
                    "species": species,
                    "resume": bool(resume),
                    "float_precision": float_precision,
                    "compact_ids": bool(compact_ids),
                    "calibrate_ranks": bool(calibrate_ranks),
                })
                shard_idx += 1
    else:
        for ctx_shard in context_shards:
            per_pred_als = {
                p: list(alleles_by_predictor.get(p, default_alleles))
                for p in spec.predictors
            }
            payloads.append({
                "wave_name": spec.wave_name,
                "shard_index": shard_idx,
                "predictors": list(spec.predictors),
                "archive_dir": str(archive_root),
                "shard_output_dir": str(out_dir_base / f"shard={shard_idx:04d}"),
                "storage_uri": storage_uri,
                "shard_contexts_path": str(ctx_shard["path"]),
                "peptide_length": ctx_shard.get("peptide_length"),
                "alleles": list(wave_alleles),
                "alleles_by_predictor": per_pred_als,
                "allowed_lengths_by_predictor": {
                    p: list(allowed_lengths_by_predictor[p])
                    for p in spec.predictors
                    if allowed_lengths_by_predictor and p in allowed_lengths_by_predictor
                },
                "species": species,
                "resume": bool(resume),
                "float_precision": float_precision,
                "compact_ids": bool(compact_ids),
                "calibrate_ranks": bool(calibrate_ranks),
            })
            shard_idx += 1

    return payloads


def _compact_work_shards_into_archive(
    archive_root: Path,
    shard_dirs: Sequence[Path],
    *,
    float_precision: str = "float32",
) -> dict[str, int]:
    """Consolidate immutable per-shard Parquet outputs under ``.work/`` into flat per-allele files."""
    merged_files = 0
    for sdir in shard_dirs:
        if not sdir.is_dir():
            continue
        # Allele-independent processing outputs
        proc_dir = sdir / "processing"
        if proc_dir.is_dir():
            for pq_file in sorted(proc_dir.glob("*.parquet")):
                df = pd.read_parquet(pq_file)
                if df.empty:
                    continue
                key_cols = (
                    ["peptide", "n_flank", "c_flank"]
                    if {"peptide", "n_flank", "c_flank"}.issubset(df.columns)
                    else ["peptide"]
                )
                merge_parquet_incremental(
                    df,
                    processing_parquet_path(archive_root, pq_file.stem),
                    key_cols,
                    float_precision=float_precision,
                )
                merged_files += 1
        # Per-allele pMHC outputs
        pmhc_dir = sdir / "pmhc"
        if pmhc_dir.is_dir():
            for pred_dir in sorted(p for p in pmhc_dir.iterdir() if p.is_dir()):
                for pq_file in sorted(pred_dir.glob("*.parquet")):
                    df = pd.read_parquet(pq_file)
                    if df.empty:
                        continue
                    dst_path = pmhc_predictor_dir(archive_root, pred_dir.name) / pq_file.name
                    if "context_id" in df.columns and "peptide" not in df.columns:
                        key_cols = ["context_id", "allele"] if "allele" in df.columns else ["context_id"]
                    elif {"peptide", "n_flank", "c_flank"}.issubset(df.columns):
                        key_cols = ["peptide", "n_flank", "c_flank", "allele"] if "allele" in df.columns else ["peptide", "n_flank", "c_flank"]
                    else:
                        key_cols = ["peptide", "allele"] if "allele" in df.columns else ["peptide"]
                    merge_parquet_incremental(
                        df,
                        dst_path,
                        key_cols,
                        float_precision=float_precision,
                    )
                    merged_files += 1
        # Per-sample joint haplotype outputs
        hap_dir = sdir / "haplotype"
        if hap_dir.is_dir():
            for pred_dir in sorted(p for p in hap_dir.iterdir() if p.is_dir()):
                for pq_file in sorted(pred_dir.glob("*.parquet")):
                    df = pd.read_parquet(pq_file)
                    if df.empty:
                        continue
                    dst_path = haplotype_predictor_dir(archive_root, pred_dir.name) / pq_file.name
                    if {"peptide", "n_flank", "c_flank"}.issubset(df.columns):
                        key_cols = ["peptide", "n_flank", "c_flank", "allele_set"] if "allele_set" in df.columns else ["peptide", "n_flank", "c_flank"]
                    else:
                        key_cols = ["peptide", "allele_set"] if "allele_set" in df.columns else ["peptide"]
                    merge_parquet_incremental(
                        df,
                        dst_path,
                        key_cols,
                        float_precision=float_precision,
                    )
                    merged_files += 1
        # Calibration outputs
        cal_dir = sdir / "calibration"
        if cal_dir.is_dir():
            dst_cal_dir = archive_root / "calibration"
            dst_cal_dir.mkdir(parents=True, exist_ok=True)
            for pq_file in sorted(cal_dir.glob("*.parquet")):
                shutil.copy2(pq_file, dst_cal_dir / pq_file.name)
                merged_files += 1
    return {"compacted_files": merged_files}


def _collect_published_shard_dir(
    shard_dir: Path,
    work_root: Path,
) -> Path:
    """Download Parquet files referenced by ``.runplz/publication.json`` when present (#1001)."""
    receipt_path = shard_dir / ".runplz" / "publication.json"
    if not receipt_path.is_file():
        return shard_dir
    # If files were already collected locally alongside metadata, use them directly
    if any(
        (shard_dir / sub).is_dir() and any((shard_dir / sub).rglob("*.parquet"))
        for sub in ("pmhc", "processing", "haplotype", "calibration")
    ):
        return shard_dir
    try:
        pub_mod = importlib.import_module("runplz.storage.publication")
        receipt = pub_mod.read_publication_receipt(receipt_path)
    except Exception as exc:
        logger.warning("Could not read runplz publication receipt at %s: %s", receipt_path, exc)
        return shard_dir

    collect_dir = work_root / "collected" / f"{shard_dir.parent.name}_{shard_dir.name}"
    collect_dir.mkdir(parents=True, exist_ok=True)
    for dest in getattr(receipt, "destinations", ()) or ():
        if getattr(dest, "status", None) != "published":
            continue
        dest_name = getattr(dest, "name", "")
        if not dest_name:
            continue
        try:
            pub_mod.collect_from_receipt(receipt, dest_name, collect_dir)
        except Exception as exc:
            logger.warning(
                "collect_from_receipt failed for destination %s (%s): %s",
                dest_name,
                receipt_path,
                exc,
            )
    return collect_dir


def parse_backend_options(
    raw_options: Sequence[str] | Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Parse repeatable ``KEY=VAL`` backend option strings or a mapping into typed values (#1003).

    Coerces ``true``/``false`` to ``bool``, integer strings to ``int``,
    ``none``/``null`` to ``None``, and comma-separated tuple fields
    (``fallback_zones``, ``exclude_gpus``, ``exclude``, ``exclude_providers``)
    to ``tuple[str, ...]``.
    """
    if not raw_options:
        return {}
    tuple_keys = frozenset({
        "fallback_zones",
        "exclude_gpus",
        "exclude",
        "exclude_providers",
        "dns_fallback_nameservers",
        "sync_outputs_patterns",
    })
    out: dict[str, Any] = {}
    if isinstance(raw_options, Mapping):
        items = list(raw_options.items())
    else:
        items = []
        for entry in raw_options:
            text = str(entry).strip()
            if not text:
                continue
            if "=" not in text:
                raise ValueError(
                    f"Invalid --backend-option {entry!r}; expected KEY=VALUE format."
                )
            k, v = text.split("=", 1)
            items.append((k.strip(), v.strip()))

    for raw_k, raw_v in items:
        key = str(raw_k).strip().replace("-", "_")
        if not key:
            raise ValueError(f"Backend option key cannot be empty in {raw_k!r}.")
        if isinstance(raw_v, str):
            low = raw_v.strip().lower()
            if key in tuple_keys:
                val: Any = tuple(tok.strip() for tok in raw_v.split(",") if tok.strip())
            elif low in ("true", "yes", "1") and key not in ("project", "zone", "region", "host", "instance"):
                val = True
            elif low in ("false", "no", "0") and key not in ("project", "zone", "region", "host", "instance"):
                val = False
            elif low in ("none", "null"):
                val = None
            elif re.fullmatch(r"-?\d+", raw_v.strip()) and key not in ("project", "zone", "region", "host", "instance", "account_id"):
                val = int(raw_v.strip())
            else:
                val = raw_v.strip()
        else:
            val = tuple(raw_v) if (key in tuple_keys and isinstance(raw_v, list)) else raw_v
        out[key] = val
    return out


def _extract_wave_image_overrides(
    backend_options: Mapping[str, Any] | None,
) -> tuple[dict[str, str], str | None]:
    """Extract Topiary container-image overrides from *backend_options* (#1023).

    Supports ``wave_images={"torch_pmhc_gpu": "us-east1-docker.pkg.dev/..."}``,
    ``wave_image_<wave_name>=<image_ref>`` (via ``--backend-option``), and
    ``package_installer="uv"|"pip"``.
    """
    opts = parse_backend_options(backend_options)
    wave_images: dict[str, str] = {}
    raw_map = opts.get("wave_images")
    if isinstance(raw_map, Mapping):
        for k, v in raw_map.items():
            if str(k).strip() and str(v or "").strip():
                wave_images[str(k).strip()] = str(v).strip()
    for k, v in opts.items():
        if k.startswith("wave_image_") and str(v or "").strip():
            wave_key = k[len("wave_image_") :].strip()
            if wave_key:
                wave_images[wave_key] = str(v).strip()
    raw_inst = opts.get("package_installer")
    installer = str(raw_inst).strip().lower() if raw_inst is not None and str(raw_inst).strip() else None
    if installer is not None and installer not in ("uv", "pip"):
        raise ValueError(
            f"Unsupported package_installer={raw_inst!r}; expected 'uv' or 'pip'."
        )
    return wave_images, installer


def _build_runplz_app_and_bind_kwargs(
    runplz_mod: Any,
    runplz_backend: str,
    *,
    backend_options: Mapping[str, Any] | None,
    archive_root: Path,
    effective_group_id: str,
    repo_root: Path,
    detach: bool,
    uses_gcs: bool,
) -> tuple[Any, dict[str, Any], dict[str, Any], Any | None]:
    """Construct a ``runplz.App`` with typed backend config (e.g. ``GcpConfig``) and bind kwargs (#1001, #1003)."""
    opts = parse_backend_options(backend_options)
    bind_only_keys = frozenset({"instance", "host", "outputs_dir", "build", "detach", "worker_lifetime_seconds", "repo_root", "group_id", "stage"})
    pool_keys = frozenset({"worker_lifetime_seconds", "worker_idle_seconds", "worker_max_concurrency"})
    image_override_keys = frozenset({"wave_images", "package_installer"})

    pool_opts = {k: opts[k] for k in pool_keys if k in opts and opts[k] is not None}
    cfg_opts = {
        k: v
        for k, v in opts.items()
        if k not in bind_only_keys
        and k not in pool_keys
        and k not in image_override_keys
        and not k.startswith("wave_image_")
    }

    app_kwargs: dict[str, Any] = {"name": "topiary-predict-proteome"}
    active_cfg: Any | None = None

    config_cls_map = {
        "gcp": ("GcpConfig", "gcp_config"),
        "aws": ("AwsConfig", "aws_config"),
        "brev": ("BrevConfig", "brev_config"),
        "modal": ("ModalConfig", "modal_config"),
        "ssh": ("SshConfig", "ssh_config"),
        "slurm": ("SlurmConfig", "slurm_config"),
        "colab": ("ColabConfig", "colab_config"),
        "cloudflare": ("CloudflareConfig", "cloudflare_config"),
    }
    entry = config_cls_map.get(runplz_backend)
    app_accepts_cfg = (
        entry is not None
        and entry[1] in _filter_callable_kwargs(runplz_mod.App, {entry[1]: None})
    )
    if entry is not None and app_accepts_cfg:
        cls_name, attr_name = entry
        cfg_cls = getattr(runplz_mod, cls_name, None)
        if cfg_cls is None and hasattr(runplz_mod, "__file__"):
            try:
                cfg_mod = importlib.import_module("runplz.config")
                cfg_cls = getattr(cfg_mod, cls_name, None)
            except Exception:
                cfg_cls = None
        if cfg_cls is not None:
            if runplz_backend == "gcp":
                gcp_opts = dict(cfg_opts)
                if not gcp_opts.get("project"):
                    env_proj = (
                        os.environ.get("GOOGLE_CLOUD_PROJECT")
                        or os.environ.get("GCLOUD_PROJECT")
                        or os.environ.get("CLOUDSDK_CORE_PROJECT")
                        or ""
                    ).strip()
                    if env_proj:
                        gcp_opts["project"] = env_proj
                if not gcp_opts.get("zone"):
                    env_zone = (
                        os.environ.get("CLOUDSDK_COMPUTE_ZONE")
                        or os.environ.get("GCP_ZONE")
                        or ""
                    ).strip()
                    if env_zone:
                        gcp_opts["zone"] = env_zone
                if uses_gcs and not gcp_opts.get("scopes"):
                    # GCE default VM scope is read-only storage; GCS staging/publication needs cloud-platform.
                    gcp_opts["scopes"] = "cloud-platform"
                if gcp_opts.get("boot_disk_gb") is None:
                    # GCE stock Ubuntu CPU images default to a 10 GB boot disk, which
                    # hits ENOSPC when building Docker images with PyTorch/TF deps (#1019).
                    gcp_opts["boot_disk_gb"] = 100
                if detach and "detach" not in gcp_opts:
                    gcp_opts["detach"] = True
                if not gcp_opts.get("project") or not gcp_opts.get("zone"):
                    raise ValueError(
                        "GCP backend requires project and zone: pass --gcp-project PROJECT "
                        "--gcp-zone ZONE (or backend_options={'project': ..., 'zone': ...}, "
                        "or set GOOGLE_CLOUD_PROJECT and CLOUDSDK_COMPUTE_ZONE)."
                    )
                active_cfg = cfg_cls(**gcp_opts)
                app_kwargs[attr_name] = active_cfg
            elif runplz_backend == "aws":
                aws_opts = dict(cfg_opts)
                if not aws_opts.get("region"):
                    env_reg = (os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "").strip()
                    if env_reg:
                        aws_opts["region"] = env_reg
                active_cfg = cfg_cls(**aws_opts)
                app_kwargs[attr_name] = active_cfg
            elif cfg_opts:
                active_cfg = cfg_cls(**cfg_opts)
                app_kwargs[attr_name] = active_cfg

    filtered_app_kwargs = _filter_callable_kwargs(runplz_mod.App, app_kwargs)
    app = runplz_mod.App(**filtered_app_kwargs)

    bind_candidates: dict[str, Any] = {
        "outputs_dir": str(archive_root / ".work" / "runplz_out"),
        "group_id": effective_group_id,
        "repo_root": repo_root,
    }
    if detach:
        bind_candidates["detach"] = True
    for k in bind_only_keys:
        if k in opts and opts[k] is not None:
            bind_candidates[k] = opts[k]
    bind_kwargs = _filter_callable_kwargs(app.bind, bind_candidates)
    return app, bind_kwargs, pool_opts, active_cfg


def _register_runplz_function(
    app: Any,
    runplz_mod: Any,
    worker_fn: Any,
    *,
    spec: WaveExecutionSpec,
    volumes: dict[str, Any] | None,
    outputs: Sequence[Any] | None,
    stage_name: str,
    runplz_backend: str | None = None,
) -> Any:
    """Decorate a module-level worker function with exact ``runplz`` image, env, retry, workload, and storage kwargs."""
    if spec.prebuilt_image:
        # Pre-built wave image (e.g. Artifact Registry / Docker Hub) skips cold apt/pip/fetch builds (#1023).
        image = runplz_mod.Image.from_registry(spec.prebuilt_image)
    else:
        image = runplz_mod.Image.from_registry(spec.base_image)
        if spec.system_packages and hasattr(image, "apt_install"):
            image = image.apt_install(*spec.system_packages)
        if spec.pip_packages:
            if spec.package_installer == "uv" and hasattr(image, "run_commands"):
                if hasattr(image, "pip_install"):
                    image = image.pip_install("uv")
                install_cmds = build_wave_image_install_commands(
                    spec.pip_packages,
                    torch_wheel_index=spec.torch_wheel_index,
                )
                if install_cmds:
                    image = image.run_commands(*install_cmds)
            elif hasattr(image, "pip_install"):
                if spec.torch_wheel_index:
                    pip_kw = _filter_callable_kwargs(
                        image.pip_install,
                        {"index_url": spec.torch_wheel_index},
                    )
                    if pip_kw:
                        image = image.pip_install("torch>=2", **pip_kw)
                image = image.pip_install(*spec.pip_packages)
        if spec.setup_commands and hasattr(image, "run_commands"):
            image = image.run_commands(*spec.setup_commands)

    retries_obj = _build_runplz_retries(runplz_mod, spec)
    pred_tag = spec.predictors[0] if len(spec.predictors) == 1 else spec.wave_name
    workload_obj = build_runplz_workload(
        pred_tag,
        max(1, int(spec.shard_items)),
        unit="pair",
    )
    gpu_target: Any = spec.gpu
    if runplz_backend == "gcp" and spec.gpu == "L4":
        # Fall back cleanly across compatible CUDA GPUs when L4 zones stock out on GCE.
        gpu_target = ("L4", "T4", "A100")
    raw_kwargs: dict[str, Any] = {
        "image": image,
        "gpu": gpu_target,
        "min_cpu": spec.cpu,
        "min_memory": spec.memory_gb,
        "timeout": spec.timeout_seconds,
        "retries": retries_obj,
        "stage": stage_name,
    }
    if spec.env:
        raw_kwargs["env"] = dict(spec.env)
    if workload_obj is not None:
        raw_kwargs["workload"] = workload_obj
    if volumes:
        raw_kwargs["volumes"] = dict(volumes)
    if outputs:
        raw_kwargs["outputs"] = list(outputs)
    # Compatibility with minimal test stubs that declare cpu/memory instead of min_cpu/min_memory
    fn_kwargs = _filter_callable_kwargs(app.function, raw_kwargs)
    if "min_cpu" not in fn_kwargs and "cpu" in _filter_callable_kwargs(app.function, {"cpu": spec.cpu}):
        fn_kwargs["cpu"] = spec.cpu
    if "min_memory" not in fn_kwargs and "memory" in _filter_callable_kwargs(app.function, {"memory": spec.memory_gb}):
        fn_kwargs["memory"] = spec.memory_gb
    return app.function(**fn_kwargs)(worker_fn)


def _execute_decorated_wave(
    decorated_fn: Any,
    payloads: Sequence[dict[str, Any]],
    *,
    max_concurrency: int,
    detach: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Execute one wave via ``fn.map(..., return_exceptions=True)`` (or ``fn.spawn()`` when detached)."""
    if not payloads:
        return [], []

    if detach:
        handles: list[dict[str, Any]] = []
        for payload in payloads:
            if hasattr(decorated_fn, "spawn"):
                fut = decorated_fn.spawn(payload)
                handles.append({
                    "shard_index": payload.get("shard_index", 0),
                    "wave_name": payload.get("wave_name", ""),
                    "status": "submitted",
                    "handle": repr(fut),
                })
            else:
                res = decorated_fn.remote(payload)
                handles.append({
                    "shard_index": payload.get("shard_index", 0),
                    "wave_name": payload.get("wave_name", ""),
                    "status": "submitted",
                    "result": res if isinstance(res, dict) else repr(res),
                })
        return handles, []

    # Multi-shard parallel fan-out via fn.map(..., max_concurrency=..., return_exceptions=True)
    if hasattr(decorated_fn, "map"):
        map_kwargs = _filter_callable_kwargs(
            decorated_fn.map,
            {
                "max_concurrency": max(1, int(max_concurrency)),
                "return_exceptions": True,
            },
        )
        raw_results = decorated_fn.map(list(payloads), **map_kwargs)
        succeeded: list[dict[str, Any]] = []
        failed: list[dict[str, Any]] = []
        for idx, item in enumerate(raw_results):
            payload = payloads[idx] if idx < len(payloads) else {}
            # Handle both runplz.ShardResult and direct dict returns from test stubs
            if hasattr(item, "ok"):
                if item.ok:
                    val = item.value if isinstance(item.value, dict) else {"value": item.value}
                    out_dir_attr = getattr(item, "outputs_dir", None)
                    val = {
                        **val,
                        "shard_index": payload.get("shard_index", idx),
                        "attempts": int(getattr(item, "attempts", 1) or 1),
                        **(
                            {"runplz_outputs_dir": str(out_dir_attr)}
                            if out_dir_attr is not None
                            else {}
                        ),
                    }
                    succeeded.append(val)
                else:
                    err = getattr(item, "error", None)
                    failed.append({
                        "wave_name": payload.get("wave_name", ""),
                        "shard_index": payload.get("shard_index", idx),
                        "predictors": payload.get("predictors", []),
                        "alleles": payload.get("alleles", []),
                        "attempts": int(getattr(item, "attempts", 1) or 1),
                        "error_type": type(err).__name__ if err is not None else "ShardError",
                        "error": str(err) if err is not None else "Unknown shard failure",
                    })
            elif isinstance(item, BaseException):
                failed.append({
                    "wave_name": payload.get("wave_name", ""),
                    "shard_index": payload.get("shard_index", idx),
                    "predictors": payload.get("predictors", []),
                    "alleles": payload.get("alleles", []),
                    "attempts": 1,
                    "error_type": type(item).__name__,
                    "error": str(item),
                })
            else:
                val = item if isinstance(item, dict) else {"value": item}
                succeeded.append({**val, "shard_index": payload.get("shard_index", idx), "attempts": 1})
        return succeeded, failed

    # Fallback when stub only implements .remote()
    succeeded = []
    failed = []
    for idx, payload in enumerate(payloads):
        try:
            res = decorated_fn.remote(payload)
            val = res if isinstance(res, dict) else {"value": res}
            succeeded.append({**val, "shard_index": payload.get("shard_index", idx), "attempts": 1})
        except Exception as exc:
            failed.append({
                "wave_name": payload.get("wave_name", ""),
                "shard_index": payload.get("shard_index", idx),
                "predictors": payload.get("predictors", []),
                "alleles": payload.get("alleles", []),
                "attempts": 1,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
    return succeeded, failed


def dispatch_runplz_dag(
    wave_specs: Sequence[WaveExecutionSpec],
    *,
    runplz_backend: str,
    archive_dir: str | Path,
    contexts_df: pd.DataFrame | None = None,
    alleles: Sequence[str] = (),
    alleles_by_predictor: Mapping[str, Sequence[str]] | None = None,
    allowed_lengths_by_predictor: Mapping[str, Sequence[int]] | None = None,
    calibration_predictors: Sequence[str] = (),
    prefilter_predictors: Sequence[str] = (),
    prefilter_max_rank: float = 5.0,
    prefilter_scope: str = "per-allele",
    always_include_peptides: Iterable[str] | None = None,
    keep_prefilter_scores: bool = False,
    sample_allele_sets: Mapping[str, Sequence[str]] | None = None,
    haplotype_predictors: Sequence[str] = (),
    storage_target: ProteomeStorageTarget | None = None,
    dtu_tarball: str | Path | None = None,
    dtu_tarballs: Sequence[str | Path] | None = None,
    tools_dir: str | Path | None = None,
    accept_noncommercial: bool = False,
    species: str = "human",
    float_precision: str = "float32",
    compact_ids: bool = False,
    calibrate_ranks: bool = True,
    calibration_n_peptides: int = 10_000,
    calibration_seed: int = 42,
    resume: bool = True,
    detach: bool = False,
    group_id: str | None = None,
    backend_options: Mapping[str, Any] | None = None,
    progress_tracker: ProteomeProgressTracker | None = None,
) -> dict[str, Any]:
    """Execute the 4-stage concurrent ``runplz`` cloud DAG (#964, #1001, #1003).

    - **Stage 0 (Context Sharding & Storage Volumes)**: writes deterministic
      context shards under ``.work/contexts/`` (length-bucketed when CPU waves
      are active), uploads shards (and ``proteins.parquet`` when flanks are
      unstored) to cloud storage when *storage_target* is remote, and attaches
      read-only ``runplz.storage.volume`` mounts (``kind="prefix"`` for cloud
      directories) + direct ``runplz.storage.output(..., retention="retain")``
      publication descriptors.
    - **Stage 1 (Remote Calibration + Optional Prefilter)**: spawns 10k
      reference calibration concurrently via ``fn.spawn()`` + ``runplz.gather()``
      and fans out prefilter shards via ``fn.map()``, persisting and forwarding
      Stage 1b ``per_allele_passing`` masks into Stage 2 when
      ``prefilter_scope="per-allele"``.
    - **Stage 2 (Concurrent Heterogeneous Predictor Waves)**: runs independent
      container waves in parallel using standalone zero-relative-import
      :mod:`topiary.proteome.cloud_worker` entrypoints, wrapping VM backends
      (``gcp``/``aws``/``brev``) in ``app.reuse_workers(lifetime_seconds=...,
      idle_seconds=..., max_concurrency=...)`` with ``runplz.Retries`` OOM /
      timeout escalation and ``return_exceptions=True``.
    - **Stage 3 (Collection, Compaction & Failure Accounting)**: collects
      remote shard outputs from ``$RUNPLZ_OUT`` (via ``ShardResult.outputs_dir``
      and ``.runplz/publication.json`` receipts), merges into flat
      ``pmhc/<predictor>/<SAFE_ALLELE>.parquet`` and
      ``processing/<predictor>.parquet`` files, and records failed shards to
      ``.work/failed_shards.json`` for delta ``--resume``.
    """
    from . import cloud_worker

    runplz = importlib.import_module("runplz")
    archive_root = Path(archive_dir).expanduser().resolve()
    archive_root.mkdir(parents=True, exist_ok=True)
    target = storage_target or parse_storage_target(archive_root)
    work_root = work_dir_path(archive_root)
    work_root.mkdir(parents=True, exist_ok=True)

    # Stage 0: Persist context shards (partitioned by length when high-fanout CPU waves exist)
    if contexts_df is None and (archive_root / "contexts.parquet").is_file():
        contexts_df = pd.read_parquet(archive_root / "contexts.parquet")
    ctx_frame = contexts_df if contexts_df is not None else pd.DataFrame(columns=["peptide", "n_flank", "c_flank"])
    has_cpu_fanout = any(s.shard_unit == "allele_length_chunk" for s in wave_specs)
    default_ctx_chunk = min((s.shard_items for s in wave_specs), default=250_000)
    context_shards = write_context_shards(
        ctx_frame,
        archive_root,
        shard_size=max(1, default_ctx_chunk),
        partition_by_length=has_cpu_fanout,
    )
    if target.is_cloud:
        for desc in context_shards:
            sync_file_to_cloud(Path(desc["path"]), target)
        staged_prots = work_root / "contexts" / "proteins.parquet"
        if staged_prots.is_file():
            sync_file_to_cloud(staged_prots, target)

    storage_spec = build_runplz_storage_spec(
        target,
        contexts_dir=work_root / "contexts",
        dtu_tarball=dtu_tarball,
        dtu_tarballs=dtu_tarballs,
        tools_dir=tools_dir,
        keep_prefilter_scores=keep_prefilter_scores,
    )
    volumes = storage_spec.get("volumes") or None
    outputs = storage_spec.get("outputs") or None
    pf_outputs = storage_spec.get("prefilter_outputs") or outputs

    uses_gcs = target.scheme == "gs" or any(
        is_cloud_storage_uri(item) and str(item).strip().lower().startswith("gs://")
        for item in (tools_dir, dtu_tarball, *(dtu_tarballs or ()))
        if item is not None
    )
    effective_group_id = group_id or make_runplz_group_id(species, None, str(archive_root))
    worker_repo_root = Path(cloud_worker.__file__).resolve().parent
    app, bind_kwargs, pool_opts, active_cfg = _build_runplz_app_and_bind_kwargs(
        runplz,
        runplz_backend,
        backend_options=backend_options,
        archive_root=archive_root,
        effective_group_id=effective_group_id,
        repo_root=worker_repo_root,
        detach=detach,
        uses_gcs=uses_gcs,
    )

    # Module-level plain entrypoints from cloud_worker.py expose .local for
    # runplz.bootstrap without import-time runplz side effects (#1001).
    cal_worker_fn = cloud_worker.run_calibration_shard
    pf_worker_fn = cloud_worker.run_prefilter_shard

    # Helper: reuse a matching Stage 2 wave's container spec so Stage 1a calibration
    # and Stage 3b haplotypes share the same Docker image and warm VM pool (#1017).
    def _matching_stage2_wave_spec(target_predictors: Sequence[str], default_wave: str) -> WaveExecutionSpec | None:
        target_set = {str(p) for p in target_predictors if str(p).strip()}
        if not target_set:
            return None
        for ws in wave_specs:
            if target_set.issubset({str(p) for p in ws.predictors}):
                return ws
        for ws in wave_specs:
            if ws.wave_name == default_wave:
                return ws
        return None

    wave_image_overrides, installer_override = _extract_wave_image_overrides(backend_options)

    def _apply_image_overrides(ws: WaveExecutionSpec, source_wave_name: str | None = None) -> WaveExecutionSpec:
        lookup_keys = (ws.wave_name, source_wave_name) if source_wave_name else (ws.wave_name,)
        prebuilt = ws.prebuilt_image
        for key in lookup_keys:
            if key and key in wave_image_overrides:
                prebuilt = wave_image_overrides[key]
                break
        pkg_inst = installer_override if installer_override is not None else ws.package_installer
        if prebuilt == ws.prebuilt_image and pkg_inst == ws.package_installer:
            return ws
        return replace(ws, prebuilt_image=prebuilt, package_installer=pkg_inst)

    # Pre-register module-level workers before App.bind()
    cal_fn: Any | None = None
    if calibrate_ranks and calibration_predictors:
        shared_cal_wave = _matching_stage2_wave_spec(calibration_predictors, "torch_pmhc_gpu")
        if shared_cal_wave is not None:
            cal_spec = _apply_image_overrides(
                WaveExecutionSpec(
                    wave_name="calibration",
                    predictors=tuple(calibration_predictors),
                    base_image=shared_cal_wave.base_image,
                    gpu=shared_cal_wave.gpu,
                    memory_gb=shared_cal_wave.memory_gb,
                    cpu=shared_cal_wave.cpu,
                    system_packages=shared_cal_wave.system_packages,
                    pip_packages=shared_cal_wave.pip_packages,
                    setup_commands=shared_cal_wave.setup_commands,
                    manual_assets=shared_cal_wave.manual_assets,
                    env=dict(shared_cal_wave.env),
                    torch_wheel_index=shared_cal_wave.torch_wheel_index,
                    package_installer=shared_cal_wave.package_installer,
                    prebuilt_image=shared_cal_wave.prebuilt_image,
                    n_shards=len(calibration_predictors),
                    max_concurrency=min(8, len(calibration_predictors)),
                ),
                source_wave_name=shared_cal_wave.wave_name,
            )
        else:
            cal_cfg = build_wave_container_spec(
                "torch_pmhc_gpu",
                calibration_predictors,
                accept_noncommercial=accept_noncommercial,
            )
            cal_spec = _apply_image_overrides(
                WaveExecutionSpec(
                    wave_name="calibration",
                    predictors=tuple(calibration_predictors),
                    base_image=str(cal_cfg["base_image"]),
                    gpu=cal_cfg.get("gpu"),
                    memory_gb=int(cal_cfg["memory_gb"]),
                    cpu=int(cal_cfg["cpu"]),
                    system_packages=tuple(cal_cfg.get("system_packages", ())),
                    pip_packages=tuple(cal_cfg.get("pip_packages", ())),
                    setup_commands=tuple(cal_cfg.get("setup_commands", ())),
                    manual_assets=tuple(cal_cfg.get("manual_assets", ())),
                    env=dict(cal_cfg.get("env", {})),
                    torch_wheel_index=cal_cfg.get("torch_wheel_index"),
                    package_installer=str(cal_cfg.get("package_installer") or "uv"),
                    n_shards=len(calibration_predictors),
                    max_concurrency=min(8, len(calibration_predictors)),
                ),
                source_wave_name="torch_pmhc_gpu",
            )
        cal_fn = _register_runplz_function(
            app,
            runplz,
            cal_worker_fn,
            spec=cal_spec,
            volumes=volumes,
            outputs=outputs,
            stage_name="stage1_calibration",
            runplz_backend=runplz_backend,
        )

    pf_fn: Any | None = None
    if prefilter_predictors:
        pf_cfg = build_wave_container_spec(
            "mhcflurry_gpu",
            prefilter_predictors,
            accept_noncommercial=accept_noncommercial,
        )
        pf_spec = _apply_image_overrides(
            WaveExecutionSpec(
                wave_name="prefilter",
                predictors=tuple(prefilter_predictors),
                base_image=str(pf_cfg["base_image"]),
                gpu=pf_cfg.get("gpu"),
                memory_gb=int(pf_cfg["memory_gb"]),
                cpu=int(pf_cfg["cpu"]),
                system_packages=tuple(pf_cfg.get("system_packages", ())),
                pip_packages=tuple(pf_cfg.get("pip_packages", ())),
                setup_commands=tuple(pf_cfg.get("setup_commands", ())),
                manual_assets=tuple(pf_cfg.get("manual_assets", ())),
                env=dict(pf_cfg.get("env", {})),
                torch_wheel_index=pf_cfg.get("torch_wheel_index"),
                package_installer=str(pf_cfg.get("package_installer") or "uv"),
                n_shards=max(1, len(context_shards)),
                max_concurrency=min(24, max(1, len(context_shards))),
            ),
            source_wave_name="mhcflurry_gpu",
        )
        pf_fn = _register_runplz_function(
            app,
            runplz,
            pf_worker_fn,
            spec=pf_spec,
            volumes=volumes,
            outputs=pf_outputs,
            stage_name="stage1_prefilter",
            runplz_backend=runplz_backend,
        )

    wave_fns: dict[str, Any] = {}
    for spec in wave_specs:
        effective_spec = _apply_image_overrides(spec)
        this_wave_fn = getattr(cloud_worker, f"run_{effective_spec.wave_name}_shard", cloud_worker.run_wave_shard)
        wave_fns[effective_spec.wave_name] = _register_runplz_function(
            app,
            runplz,
            this_wave_fn,
            spec=effective_spec,
            volumes=volumes,
            outputs=outputs,
            stage_name=f"stage2_{effective_spec.wave_name}",
            runplz_backend=runplz_backend,
        )

    hap_fn: Any | None = None
    active_hap_preds = tuple(dict.fromkeys(str(p) for p in haplotype_predictors if str(p).strip()))
    if active_hap_preds and sample_allele_sets:
        shared_hap_wave = _matching_stage2_wave_spec(active_hap_preds, "mhcflurry_gpu")
        if shared_hap_wave is not None:
            hap_spec = _apply_image_overrides(
                WaveExecutionSpec(
                    wave_name="haplotype",
                    predictors=active_hap_preds,
                    base_image=shared_hap_wave.base_image,
                    gpu=shared_hap_wave.gpu,
                    memory_gb=shared_hap_wave.memory_gb,
                    cpu=shared_hap_wave.cpu,
                    system_packages=shared_hap_wave.system_packages,
                    pip_packages=shared_hap_wave.pip_packages,
                    setup_commands=shared_hap_wave.setup_commands,
                    manual_assets=shared_hap_wave.manual_assets,
                    env=dict(shared_hap_wave.env),
                    torch_wheel_index=shared_hap_wave.torch_wheel_index,
                    package_installer=shared_hap_wave.package_installer,
                    prebuilt_image=shared_hap_wave.prebuilt_image,
                    n_shards=max(1, len(context_shards)),
                    max_concurrency=min(4 if runplz_backend in _VM_POOL_BACKENDS else 24, max(1, len(context_shards))),
                ),
                source_wave_name=shared_hap_wave.wave_name,
            )
        else:
            hap_cfg = build_wave_container_spec(
                "mhcflurry_gpu",
                active_hap_preds,
                accept_noncommercial=accept_noncommercial,
            )
            hap_spec = _apply_image_overrides(
                WaveExecutionSpec(
                    wave_name="haplotype",
                    predictors=active_hap_preds,
                    base_image=str(hap_cfg["base_image"]),
                    gpu=hap_cfg.get("gpu"),
                    memory_gb=int(hap_cfg["memory_gb"]),
                    cpu=int(hap_cfg["cpu"]),
                    system_packages=tuple(hap_cfg.get("system_packages", ())),
                    pip_packages=tuple(hap_cfg.get("pip_packages", ())),
                    setup_commands=tuple(hap_cfg.get("setup_commands", ())),
                    manual_assets=tuple(hap_cfg.get("manual_assets", ())),
                    env=dict(hap_cfg.get("env", {})),
                    torch_wheel_index=hap_cfg.get("torch_wheel_index"),
                    package_installer=str(hap_cfg.get("package_installer") or "uv"),
                    n_shards=max(1, len(context_shards)),
                    max_concurrency=min(4 if runplz_backend in _VM_POOL_BACKENDS else 24, max(1, len(context_shards))),
                ),
                source_wave_name="mhcflurry_gpu",
            )
        hap_fn = _register_runplz_function(
            app,
            runplz,
            cloud_worker.run_haplotype_shard,
            spec=hap_spec,
            volumes=volumes,
            outputs=outputs,
            stage_name="stage3b_haplotype",
            runplz_backend=runplz_backend,
        )

    app.bind(runplz_backend, **bind_kwargs)

    al_by_pred = alleles_by_predictor or {}
    all_failed_shards: list[dict[str, Any]] = []
    stage1_calibration_receipts: dict[str, Any] = {}
    stage1_prefilter_receipt: dict[str, Any] | None = None
    stage3b_haplotype_receipts: dict[str, Any] = {}
    duplicate_haplotype_clones: list[tuple[str, str]] = []
    shard_dirs_to_compact: list[Path] = []
    per_allele_passing_path: str | None = None

    # Optional VM worker pool context for gcp / aws / brev backends (#1001)
    cfg_blocks_pool = active_cfg is not None and (
        bool(getattr(active_cfg, "dry_run", False))
        or str(getattr(active_cfg, "on_finish", "delete")) == "leave"
        or (not bool(getattr(active_cfg, "use_docker", True)) and getattr(active_cfg, "native_environment", None) is None)
    )
    use_vm_pool = (
        not detach
        and not cfg_blocks_pool
        and runplz_backend in _VM_POOL_BACKENDS
        and callable(getattr(app, "reuse_workers", None))
    )
    if use_vm_pool:
        default_lifetime = max(
            7200,
            max((int(s.timeout_seconds) for s in wave_specs), default=3600) * 2,
        )
        lifetime_s = int(pool_opts.get("worker_lifetime_seconds") or default_lifetime)
        idle_s = min(lifetime_s, int(pool_opts.get("worker_idle_seconds") or 600))
        max_pool_conc = max(
            1,
            int(
                pool_opts.get("worker_max_concurrency")
                or max((int(s.max_concurrency) for s in wave_specs), default=1)
            ),
        )
        reuse_kwargs = _filter_callable_kwargs(
            app.reuse_workers,
            {
                "lifetime_seconds": lifetime_s,
                "idle_seconds": idle_s,
                "max_concurrency": max_pool_conc,
            },
        )
        pool_ctx = app.reuse_workers(**reuse_kwargs)
    else:
        pool_ctx = nullcontext()

    def _collect_shard_dir(candidate_dir: Path) -> Path:
        return _collect_published_shard_dir(candidate_dir, work_root)

    with pool_ctx:
        # Stage 1a: Concurrent remote 10k reference calibration via fn.spawn() + gather()
        if cal_fn is not None and not detach:
            cal_payloads: list[dict[str, Any]] = [
                {
                    "predictor": pname,
                    "archive_dir": str(archive_root),
                    "shard_output_dir": str(work_root / "stage1_cal" / pname),
                    "storage_uri": target.raw_uri,
                    "alleles": list(al_by_pred.get(pname, alleles)),
                    "species": species,
                    "n_peptides": int(calibration_n_peptides),
                    "seed": int(calibration_seed),
                }
                for pname in calibration_predictors
            ]
            if hasattr(cal_fn, "spawn") and callable(getattr(runplz, "gather", None)):
                futs = [cal_fn.spawn(p) for p in cal_payloads]
                gather_kw = _filter_callable_kwargs(runplz.gather, {"return_exceptions": True})
                cal_results = runplz.gather(futs, **gather_kw)
                for p, fut, res in zip(cal_payloads, futs, cal_results, strict=True):
                    if isinstance(res, BaseException):
                        all_failed_shards.append({
                            "wave_name": "calibration",
                            "shard_index": 0,
                            "predictors": [p["predictor"]],
                            "error_type": type(res).__name__,
                            "error": str(res),
                        })
                    else:
                        stage1_calibration_receipts[str(p["predictor"])] = res
                        fut_out = getattr(fut, "outputs_dir", None)
                        if fut_out is not None and Path(fut_out).is_dir():
                            shard_dirs_to_compact.append(_collect_shard_dir(Path(fut_out)))
                        shard_dirs_to_compact.append(Path(str(p["shard_output_dir"])))
            else:
                succ, fail = _execute_decorated_wave(
                    cal_fn, cal_payloads, max_concurrency=len(cal_payloads), detach=False
                )
                for item in succ:
                    stage1_calibration_receipts[str(item.get("predictor", "cal"))] = item
                    if item.get("runplz_outputs_dir"):
                        shard_dirs_to_compact.append(_collect_shard_dir(Path(str(item["runplz_outputs_dir"]))))
                for p in cal_payloads:
                    shard_dirs_to_compact.append(Path(str(p["shard_output_dir"])))
                all_failed_shards.extend(fail)

        # Stage 1b: Remote adaptive prefilter wave (fn.map) before Stage 2
        if pf_fn is not None and not detach:
            pf_out_root = work_root / "prefilter"
            pf_payloads: list[dict[str, Any]] = [
                {
                    "wave_name": "prefilter",
                    "shard_index": idx,
                    "predictors": list(prefilter_predictors),
                    "archive_dir": str(archive_root),
                    "shard_output_dir": str(pf_out_root / f"shard={idx:04d}"),
                    "storage_uri": target.raw_uri,
                    "shard_contexts_path": str(cshard["path"]),
                    "alleles": list(alleles),
                    "alleles_by_predictor": {
                        p: list(al_by_pred.get(p, alleles)) for p in prefilter_predictors
                    },
                    "species": species,
                    "resume": bool(resume),
                    "float_precision": float_precision,
                    "compact_ids": bool(compact_ids),
                    "retention": "retain" if keep_prefilter_scores else "ephemeral",
                }
                for idx, cshard in enumerate(context_shards)
            ]
            pf_succ, pf_fail = _execute_decorated_wave(
                pf_fn,
                pf_payloads,
                max_concurrency=min(24, max(1, len(pf_payloads))),
                detach=False,
            )
            all_failed_shards.extend(pf_fail)
            pf_dirs: list[Path] = []
            for item in pf_succ:
                if item.get("runplz_outputs_dir"):
                    pf_dirs.append(_collect_shard_dir(Path(str(item["runplz_outputs_dir"]))))
            pf_dirs.extend(Path(str(p["shard_output_dir"])) for p in pf_payloads)
            _compact_work_shards_into_archive(archive_root, pf_dirs, float_precision=float_precision)

            # Re-shard passing contexts AND preserve per-allele mask for Stage 2 (#1001)
            filtered_ctx, per_allele_passing, pf_stats = build_adaptive_prefilter(
                archive_root,
                prefilter_predictors,
                ctx_frame,
                alleles,
                max_rank=prefilter_max_rank,
                scope=prefilter_scope,
                always_include_peptides=always_include_peptides,
            )
            stage1_prefilter_receipt = {
                "shards_succeeded": len(pf_succ),
                "shards_failed": len(pf_fail),
                "retention": "retain" if keep_prefilter_scores else "ephemeral",
                "stats": pf_stats,
            }
            if per_allele_passing is not None:
                mask_file = work_root / "contexts" / "per_allele_passing.json"
                write_json_atomic(
                    {al: sorted(peps) for al, peps in per_allele_passing.items()},
                    mask_file,
                )
                per_allele_passing_path = str(mask_file)
                if target.is_cloud:
                    sync_file_to_cloud(mask_file, target)
            if not filtered_ctx.empty and len(filtered_ctx) < len(ctx_frame):
                context_shards = write_context_shards(
                    filtered_ctx,
                    archive_root,
                    shard_size=max(1, default_ctx_chunk),
                    partition_by_length=has_cpu_fanout,
                )
                if target.is_cloud:
                    for desc in context_shards:
                        sync_file_to_cloud(Path(desc["path"]), target)
            if not keep_prefilter_scores and pf_out_root.is_dir():
                shutil.rmtree(pf_out_root, ignore_errors=True)

        # Stage 2: Launch independent heterogeneous container waves concurrently!
        wave_receipts: dict[str, Any] = {}
        wave_payload_map: dict[str, list[dict[str, Any]]] = {}
        for spec in wave_specs:
            w_out_root = work_root / "waves" / spec.wave_name
            w_payloads = _build_wave_shard_payloads(
                spec,
                archive_root=archive_root,
                storage_uri=target.raw_uri,
                alleles_by_predictor=al_by_pred,
                default_alleles=alleles,
                context_shards=context_shards,
                species=species,
                resume=resume,
                float_precision=float_precision,
                compact_ids=compact_ids,
                calibrate_ranks=calibrate_ranks and not bool(stage1_calibration_receipts),
                allowed_lengths_by_predictor=allowed_lengths_by_predictor,
                shard_output_root=w_out_root,
            )
            if per_allele_passing_path is not None:
                for p in w_payloads:
                    p["per_allele_passing_path"] = per_allele_passing_path
            wave_payload_map[spec.wave_name] = w_payloads

        def _run_one_wave(spec: WaveExecutionSpec) -> tuple[str, dict[str, Any], list[dict[str, Any]], list[Path]]:
            t0 = time.monotonic()
            payloads = wave_payload_map[spec.wave_name]
            if progress_tracker is not None:
                for pname in spec.predictors:
                    progress_tracker.start_predictor(
                        pname, wave=spec.wave_name, shards_total=len(payloads)
                    )
            succ, fail = _execute_decorated_wave(
                wave_fns[spec.wave_name],
                payloads,
                max_concurrency=spec.max_concurrency,
                detach=detach,
            )
            elapsed = round(time.monotonic() - t0, 3)
            hw_label = f"{spec.gpu}/{spec.cpu}cpu" if spec.gpu else f"{spec.cpu}cpu/{spec.memory_gb}GB"
            pred_merged: dict[str, Any] = {}
            collected_dirs: list[Path] = []
            for item in succ:
                if item.get("runplz_outputs_dir"):
                    collected_dirs.append(_collect_shard_dir(Path(str(item["runplz_outputs_dir"]))))
                shard_idx = int(item.get("shard_index", 0))
                shard_sec = float(item.get("elapsed_seconds") or 0.0)
                if isinstance(item.get("predictors"), Mapping):
                    for pname, pstats in item["predictors"].items():
                        n_sc = int(pstats.get("n_scored", 0))
                        n_re = int(pstats.get("n_reused", 0))
                        prev = pred_merged.get(pname, {"n_scored": 0, "n_reused": 0, "shards": 0})
                        pred_merged[pname] = {
                            **dict(pstats),
                            "n_scored": int(prev.get("n_scored", 0)) + n_sc,
                            "n_reused": int(prev.get("n_reused", 0)) + n_re,
                            "shards": int(prev.get("shards", 0)) + 1,
                        }
                        if progress_tracker is not None and not detach:
                            out_p = pstats.get("output_path")
                            progress_tracker.record_shard_receipt(
                                wave=spec.wave_name,
                                predictor=pname,
                                allele=None,
                                shard=shard_idx,
                                n_rows=n_sc,
                                wall_seconds=shard_sec,
                                hw=hw_label,
                                output_path=out_p,
                            )
            if progress_tracker is not None and not detach:
                for pname in spec.predictors:
                    p_agg = pred_merged.get(pname, {})
                    err_msg = (
                        f"{len(fail)} shard(s) failed"
                        if fail
                        else None
                    )
                    progress_tracker.complete_predictor(
                        pname,
                        n_scored=int(p_agg.get("n_scored", 0)),
                        n_reused=int(p_agg.get("n_reused", 0)),
                        shards_completed=int(p_agg.get("shards", len(succ))),
                        error=err_msg,
                        wave=spec.wave_name,
                    )
            dirs = [*collected_dirs, *(Path(p["shard_output_dir"]) for p in payloads)]
            rec = {
                "wave_name": spec.wave_name,
                "status": "detached" if detach else ("partial_failure" if fail else "succeeded"),
                "n_shards": len(payloads),
                "shards_succeeded": len(succ),
                "shards_failed": len(fail),
                "max_concurrency": spec.max_concurrency,
                "elapsed_seconds": elapsed,
                "predictors": pred_merged,
                "shard_receipts": succ,
                "failed_shards": fail,
            }
            return spec.wave_name, rec, fail, dirs

        if len(wave_specs) <= 1 or detach:
            for spec in wave_specs:
                wname, rec, fail, dirs = _run_one_wave(spec)
                wave_receipts[wname] = rec
                all_failed_shards.extend(fail)
                shard_dirs_to_compact.extend(dirs)
        else:
            # Run independent heterogeneous container waves concurrently!
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(wave_specs)) as wave_pool:
                fut_map = {wave_pool.submit(_run_one_wave, spec): spec.wave_name for spec in wave_specs}
                for fut in concurrent.futures.as_completed(fut_map):
                    wname, rec, fail, dirs = fut.result()
                    wave_receipts[wname] = rec
                    all_failed_shards.extend(fail)
                    shard_dirs_to_compact.extend(dirs)

        # Stage 3b: Cloud joint allele-set (haplotype) wave deduplicated by canonical allele_set (#1002)
        if hap_fn is not None and sample_allele_sets:
            unique_sample_sets: dict[str, list[str]] = {}
            seen_genotypes: dict[str, str] = {}
            for sname, raw_als in sample_allele_sets.items():
                als_list = [str(a) for a in raw_als if str(a).strip()]
                if not als_list:
                    continue
                g_key = format_allele_set(als_list)
                if g_key in seen_genotypes:
                    duplicate_haplotype_clones.append((str(sname), seen_genotypes[g_key]))
                else:
                    seen_genotypes[g_key] = str(sname)
                    unique_sample_sets[str(sname)] = als_list

            if unique_sample_sets:
                hap_out_root = work_root / "waves" / "haplotype"
                hap_payloads: list[dict[str, Any]] = [
                    {
                        "wave_name": "haplotype",
                        "shard_index": idx,
                        "predictors": list(active_hap_preds),
                        "archive_dir": str(archive_root),
                        "shard_output_dir": str(hap_out_root / f"shard={idx:04d}"),
                        "storage_uri": target.raw_uri,
                        "shard_contexts_path": str(cshard["path"]),
                        "sample_allele_sets": dict(unique_sample_sets),
                        "allowed_lengths_by_predictor": {
                            p: list(allowed_lengths_by_predictor[p])
                            for p in active_hap_preds
                            if allowed_lengths_by_predictor and p in allowed_lengths_by_predictor
                        },
                        "species": species,
                        "resume": bool(resume),
                        "float_precision": float_precision,
                    }
                    for idx, cshard in enumerate(context_shards)
                ]
                hap_conc = min(
                    4 if runplz_backend in _VM_POOL_BACKENDS else 24,
                    max(1, len(hap_payloads)),
                )
                hap_succ, hap_fail = _execute_decorated_wave(
                    hap_fn,
                    hap_payloads,
                    max_concurrency=hap_conc,
                    detach=detach,
                )
                all_failed_shards.extend(hap_fail)
                for item in hap_succ:
                    if item.get("runplz_outputs_dir"):
                        shard_dirs_to_compact.append(_collect_shard_dir(Path(str(item["runplz_outputs_dir"]))))
                    if isinstance(item.get("predictors"), Mapping):
                        for pname, hst in item["predictors"].items():
                            prev = stage3b_haplotype_receipts.get(
                                str(pname), {"samples_scored": 0, "n_scored": 0, "shards": 0}
                            )
                            stage3b_haplotype_receipts[str(pname)] = {
                                **dict(hst),
                                "samples_scored": max(
                                    int(prev.get("samples_scored", 0)),
                                    int(hst.get("samples_scored", 0)),
                                ),
                                "n_scored": int(prev.get("n_scored", 0)) + int(hst.get("n_scored", 0)),
                                "shards": int(prev.get("shards", 0)) + 1,
                                "unique_genotypes": len(unique_sample_sets),
                                "deduplicated_samples": len(duplicate_haplotype_clones),
                            }
                shard_dirs_to_compact.extend(Path(str(p["shard_output_dir"])) for p in hap_payloads)
                if detach:
                    wave_receipts["haplotype"] = {
                        "wave_name": "haplotype",
                        "status": "detached",
                        "n_shards": len(hap_payloads),
                        "shards_succeeded": len(hap_succ),
                        "shards_failed": len(hap_fail),
                        "shard_receipts": hap_succ,
                        "failed_shards": hap_fail,
                    }

    # Stage 3: Detached handoff OR shard compaction & failure ledger persistence
    detached_meta: dict[str, Any] | None = None
    if detach:
        detached_meta = {
            "group_id": effective_group_id,
            "runplz_backend": runplz_backend,
            "storage_uri": target.raw_uri,
            "submitted_at_utc": datetime.now(timezone.utc).isoformat(),
            "waves": {k: {"n_shards": v["n_shards"], "handles": v["shard_receipts"]} for k, v in wave_receipts.items()},
        }
        detached_file = work_root / "detached_run.json"
        write_json_atomic(detached_meta, detached_file)
        if target.is_cloud:
            sync_file_to_cloud(detached_file, target)
    else:
        _compact_work_shards_into_archive(
            archive_root,
            shard_dirs_to_compact,
            float_precision=float_precision,
        )
        # Clone compacted haplotype files onto any sibling samples sharing the identical allele_set
        for target_sname, src_sname in duplicate_haplotype_clones:
            for pname in active_hap_preds:
                src_p = haplotype_sample_parquet_path(archive_root, pname, src_sname)
                dst_p = haplotype_sample_parquet_path(archive_root, pname, target_sname)
                if src_p.is_file():
                    cloned = pd.read_parquet(src_p)
                    cloned["sample_name"] = target_sname
                    write_parquet_atomic(cloned, dst_p, float_precision=float_precision)
        failed_path = work_root / "failed_shards.json"
        if all_failed_shards:
            write_json_atomic({"failed_shards": all_failed_shards}, failed_path)
            if target.is_cloud:
                sync_file_to_cloud(failed_path, target)
        else:
            failed_path.unlink(missing_ok=True)
            # Clean hidden ephemeral shard staging once all shards succeeded cleanly
            if not keep_prefilter_scores and work_root.is_dir():
                shutil.rmtree(work_root, ignore_errors=True)

    return {
        "group_id": effective_group_id,
        "runplz_backend": runplz_backend,
        "storage_mode": storage_spec.get("mode"),
        "storage_uri": target.raw_uri,
        "vm_worker_pool_used": bool(use_vm_pool),
        "detached": detached_meta,
        "stage1_calibration": stage1_calibration_receipts,
        "stage1_prefilter": stage1_prefilter_receipt,
        "stage3b_haplotype": stage3b_haplotype_receipts,
        "waves": wave_receipts,
        "failed_shards": all_failed_shards,
    }


def dispatch_runplz_waves(
    wave_specs: Sequence[WaveExecutionSpec],
    *,
    runplz_backend: str,
    archive_dir: str | Path,
    alleles: Sequence[str],
    resume: bool = True,
    backend_options: Mapping[str, Any] | None = None,
    **dag_kwargs: Any,
) -> dict[str, Any]:
    """Dispatch heterogeneous container waves via ``runplz`` 4-stage concurrent DAG (#964).

    Thin public wrapper around :func:`dispatch_runplz_dag` returning the per-wave
    receipts dictionary (with ``_dag_summary`` metadata attached for callers).
    """
    dag_result = dispatch_runplz_dag(
        wave_specs,
        runplz_backend=runplz_backend,
        archive_dir=archive_dir,
        alleles=alleles,
        resume=resume,
        backend_options=backend_options,
        **dag_kwargs,
    )
    out = dict(dag_result["waves"])
    out["_dag"] = {
        "group_id": dag_result["group_id"],
        "storage_mode": dag_result["storage_mode"],
        "storage_uri": dag_result["storage_uri"],
        "vm_worker_pool_used": dag_result["vm_worker_pool_used"],
        "detached": dag_result["detached"],
        "stage1_calibration": dag_result["stage1_calibration"],
        "stage1_prefilter": dag_result["stage1_prefilter"],
        "failed_shards": dag_result["failed_shards"],
    }
    return out


def _resolve_worker_contexts_df(payload: Mapping[str, Any]) -> pd.DataFrame:
    """Locate the shard's input contexts from mounted ``/inputs/contexts`` or local staging."""
    shard_path_str = payload.get("shard_contexts_path")
    if shard_path_str:
        shard_path = Path(str(shard_path_str))
        if shard_path.is_file():
            return pd.read_parquet(shard_path)
        mounted_cand = Path("/inputs/contexts") / shard_path.name
        if mounted_cand.is_file():
            return pd.read_parquet(mounted_cand)
    archive_dir = Path(str(payload["archive_dir"]))
    ctx_path = archive_dir / "contexts.parquet"
    if ctx_path.is_file():
        return pd.read_parquet(ctx_path)
    mounted_default = Path("/inputs/contexts/contexts.parquet")
    if mounted_default.is_file():
        return pd.read_parquet(mounted_default)
    raise FileNotFoundError(
        f"Worker could not locate contexts Parquet from shard_contexts_path={shard_path_str!r} "
        f"or {ctx_path}."
    )


def _resolve_worker_proteins_df(payload: Mapping[str, Any]) -> pd.DataFrame | None:
    """Locate ``proteins.parquet`` inside mounted ``/inputs/contexts`` or archive staging when flanks are unstored."""
    shard_path_str = payload.get("shard_contexts_path")
    candidates: list[Path] = []
    if shard_path_str:
        candidates.append(Path(str(shard_path_str)).parent / "proteins.parquet")
    candidates.append(Path("/inputs/contexts/proteins.parquet"))
    archive_dir = payload.get("archive_dir")
    if archive_dir:
        candidates.append(Path(str(archive_dir)) / "proteins.parquet")
    for cand in candidates:
        if cand.is_file():
            return pd.read_parquet(cand)
    return None


def _resolve_worker_output_dir(payload: Mapping[str, Any]) -> Path:
    """Resolve the writable worker output directory, preferring ``$RUNPLZ_OUT`` inside containers (#1001)."""
    env_out = os.environ.get("RUNPLZ_OUT", "").strip()
    if env_out:
        out_dir = Path(env_out)
    else:
        out_dir = Path(str(payload.get("shard_output_dir") or payload["archive_dir"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _resolve_worker_per_allele_passing(payload: Mapping[str, Any]) -> dict[str, set[str]] | None:
    """Load persisted Stage 1b per-allele prefilter mask inside a remote worker (#1001)."""
    candidates: list[Path] = []
    mask_path = payload.get("per_allele_passing_path")
    if mask_path:
        p = Path(str(mask_path))
        candidates.append(p)
        candidates.append(Path("/inputs/contexts") / p.name)
    candidates.append(Path("/inputs/contexts/per_allele_passing.json"))
    for cand in candidates:
        if cand.is_file():
            raw = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(raw, Mapping):
                return {str(al): set(str(x) for x in peps) for al, peps in raw.items()}
    return None


def _prepare_worker_tools_env(
    payload: Mapping[str, Any],
    *,
    dtu_mount: Path = Path("/inputs/dtu"),
) -> dict[str, Any]:
    """Unpack staged DTU/academic archives under ``/inputs/dtu`` and wire ``PATH`` + cache env vars (#1003)."""
    roots_to_scan: list[Path] = []
    if dtu_mount.exists():
        roots_to_scan.append(dtu_mount)
    if not roots_to_scan:
        return {"extracted_dirs": [], "path_entries": []}

    extract_base = Path(tempfile.gettempdir()) / "topiary_worker_tools"
    extract_base.mkdir(parents=True, exist_ok=True)
    extracted_dirs: list[Path] = []
    search_roots: list[Path] = []

    def _safe_extract_archive(archive_path: Path, dest_dir: Path) -> None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        marker = dest_dir / ".extracted_ok"
        if marker.is_file():
            return
        name_low = archive_path.name.lower()
        if tarfile.is_tarfile(archive_path):
            with tarfile.open(archive_path, "r:*") as tf:
                try:
                    tf.extractall(dest_dir, filter="data")
                except TypeError:
                    tf.extractall(dest_dir)
            marker.write_text("ok\n", encoding="utf-8")
        elif name_low.endswith(".zip") or zipfile.is_zipfile(archive_path):
            with zipfile.ZipFile(archive_path, "r") as zf:
                zf.extractall(dest_dir)
            marker.write_text("ok\n", encoding="utf-8")

    for mount_root in roots_to_scan:
        if mount_root.is_file():
            slug = hashlib.sha256(str(mount_root).encode("utf-8")).hexdigest()[:10]
            dest = extract_base / f"tool_{slug}"
            _safe_extract_archive(mount_root, dest)
            extracted_dirs.append(dest)
            search_roots.append(dest)
        elif mount_root.is_dir():
            search_roots.append(mount_root)
            for item in sorted(mount_root.rglob("*")):
                if not item.is_file():
                    continue
                low = item.name.lower()
                if low.endswith((".tar.gz", ".tgz", ".tar", ".tar.bz2", ".tar.xz", ".zip")):
                    slug = hashlib.sha256(str(item).encode("utf-8")).hexdigest()[:10]
                    dest = extract_base / f"{item.stem}_{slug}"
                    _safe_extract_archive(item, dest)
                    extracted_dirs.append(dest)
                    search_roots.append(dest)

    # Discover executable directories (bin/, netMHCpan*, netMHCIIpan*, netMHCstabpan*, MixMHC*, HLApollo*)
    exec_prefixes = (
        "netmhcpan",
        "netmhciipan",
        "netmhcstabpan",
        "netmhc",
        "netchop",
        "mixmhcpred",
        "mixmhc2pred",
        "prime",
        "hlapollo",
    )
    path_entries: list[str] = []

    def _add_path_dir(d: Path) -> None:
        s = str(d)
        if s not in path_entries:
            path_entries.append(s)

    for sroot in search_roots:
        if (sroot / "bin").is_dir():
            _add_path_dir(sroot / "bin")
            if any((sroot / "bin").glob("netMHC*")) and not os.environ.get("NETMHC_BUNDLE_HOME"):
                os.environ["NETMHC_BUNDLE_HOME"] = str(sroot)
        for cand in sorted(sroot.rglob("*")):
            if cand.is_dir():
                if cand.name == "bin":
                    _add_path_dir(cand)
                    if any(cand.glob("netMHC*")) and not os.environ.get("NETMHC_BUNDLE_HOME"):
                        os.environ["NETMHC_BUNDLE_HOME"] = str(cand.parent)
                continue
            low_name = cand.name.lower()
            if any(low_name.startswith(pref) for pref in exec_prefixes) and not low_name.endswith(
                (".tar.gz", ".tgz", ".tar", ".zip", ".txt", ".md", ".pdf", ".dat", ".csv", ".tsv", ".py")
            ):
                try:
                    cur_mode = cand.stat().st_mode
                    if not (cur_mode & stat.S_IXUSR):
                        cand.chmod(cur_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
                except OSError:
                    pass
                _add_path_dir(cand.parent)
                if low_name.startswith("hlapollo") and not os.environ.get("HLAPOLLO_HOME"):
                    os.environ["HLAPOLLO_HOME"] = str(cand.parent)

    if path_entries:
        existing_path = os.environ.get("PATH", "")
        new_entries = [p for p in path_entries if p not in existing_path.split(os.pathsep)]
        if new_entries:
            os.environ["PATH"] = os.pathsep.join([*new_entries, existing_path]) if existing_path else os.pathsep.join(new_entries)
        if not os.environ.get("MHCTOOLS_DTU_CACHE"):
            os.environ["MHCTOOLS_DTU_CACHE"] = str(search_roots[0])

    return {
        "extracted_dirs": [str(p) for p in extracted_dirs],
        "path_entries": path_entries,
    }


def _run_remote_calibration_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Module-level Stage 1a worker executing 10k reference calibration inside a ``runplz`` container."""
    from .planning import resolve_predictor_capability

    t0 = time.monotonic()
    _prepare_worker_tools_env(payload)
    out_dir = _resolve_worker_output_dir(payload)
    contexts_df = _resolve_worker_contexts_df(payload)
    proteins_df = (
        _resolve_worker_proteins_df(payload)
        if contexts_need_flank_reconstruction(contexts_df)
        else None
    )
    pred_name = str(payload["predictor"])
    alleles = tuple(payload.get("alleles", ()))
    species = str(payload.get("species", "human"))
    cap = resolve_predictor_capability(pred_name)
    predictor = instantiate_mhctools_predictor(
        cap,
        alleles=alleles,
        species=species,
        presentation_allele_mode="per_allele",
    )
    _, ref_df = calibrate_predictor_on_proteome(
        predictor,
        cap,
        contexts_df,
        alleles,
        archive_dir=out_dir,
        n_peptides=int(payload.get("n_peptides", 10_000)),
        seed=int(payload.get("seed", 42)),
        proteins_df=proteins_df,
    )
    return {
        "predictor": pred_name,
        "calibrated_rows": int(len(ref_df)) if ref_df is not None else 0,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
    }


def _run_remote_prefilter_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Module-level Stage 1b worker scoring one prefilter shard inside a ``runplz`` container."""
    return _run_remote_wave_worker(payload)


def _run_remote_haplotype_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Module-level Stage 3b worker executing joint allele-set (haplotype) scoring inside ``runplz`` (#1002)."""
    from .planning import resolve_predictor_capability

    t0 = time.monotonic()
    _prepare_worker_tools_env(payload)
    out_dir = _resolve_worker_output_dir(payload)
    contexts_df = _resolve_worker_contexts_df(payload)
    proteins_df = (
        _resolve_worker_proteins_df(payload)
        if contexts_need_flank_reconstruction(contexts_df)
        else None
    )
    sample_sets = {
        str(k): tuple(str(a) for a in v)
        for k, v in (payload.get("sample_allele_sets") or {}).items()
    }
    lens_by_pred = payload.get("allowed_lengths_by_predictor") or {}
    species = str(payload.get("species", "human"))
    resume = bool(payload.get("resume", True))
    float_precision = str(payload.get("float_precision", "float32"))

    stats: dict[str, Any] = {}
    for pred_name in payload["predictors"]:
        cap = resolve_predictor_capability(pred_name)
        allowed_lens = lens_by_pred.get(pred_name)
        hstats = run_haplotype_predictor_local(
            cap,
            contexts_df,
            sample_sets,
            archive_dir=out_dir,
            species=species,
            resume=resume,
            allowed_lengths=allowed_lens,
            float_precision=float_precision,
            proteins_df=proteins_df,
        )
        stats[pred_name] = hstats
    return {
        "wave_name": "haplotype",
        "shard_index": int(payload.get("shard_index", 0)),
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "predictors": stats,
    }


def _run_remote_wave_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Module-level Stage 2 worker executed inside a ``runplz`` container for one shard (#1001, #1003)."""
    from .planning import resolve_predictor_capability

    t0 = time.monotonic()
    _prepare_worker_tools_env(payload)
    out_dir = _resolve_worker_output_dir(payload)
    contexts_df = _resolve_worker_contexts_df(payload)
    proteins_df = (
        _resolve_worker_proteins_df(payload)
        if contexts_need_flank_reconstruction(contexts_df)
        else None
    )
    per_allele_passing = _resolve_worker_per_allele_passing(payload)
    default_alleles = tuple(payload.get("alleles", ()))
    al_by_pred = payload.get("alleles_by_predictor") or {}
    lens_by_pred = payload.get("allowed_lengths_by_predictor") or {}
    species = str(payload.get("species", "human"))
    resume = bool(payload.get("resume", True))
    float_precision = str(payload.get("float_precision", "float32"))
    compact_ids = bool(payload.get("compact_ids", False))
    calibrate_ranks = bool(payload.get("calibrate_ranks", True))

    stats: dict[str, Any] = {}
    for pred_name in payload["predictors"]:
        cap = resolve_predictor_capability(pred_name)
        pred_alleles = tuple(al_by_pred.get(pred_name, default_alleles)) if cap.is_allele_dependent else ()
        allowed_lens = lens_by_pred.get(pred_name)
        if allowed_lens is None and payload.get("peptide_length") is not None:
            allowed_lens = (int(payload["peptide_length"]),)
        _, pred_stats = run_predictor_local(
            cap,
            contexts_df,
            pred_alleles,
            archive_dir=out_dir,
            species=species,
            resume=resume,
            allowed_lengths=allowed_lens,
            per_allele_peptides=per_allele_passing if cap.is_allele_dependent else None,
            calibrate_ranks=calibrate_ranks,
            float_precision=float_precision,
            compact_ids=compact_ids,
            return_frame=False,
            proteins_df=proteins_df,
        )
        stats[pred_name] = pred_stats
    return {
        "wave_name": payload["wave_name"],
        "shard_index": int(payload.get("shard_index", 0)),
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "predictors": stats,
    }


def inspect_proteome_status(
    archive_uri: str | Path,
    *,
    reattach: bool = False,
    storage_profile: str | None = None,
    endpoint_url: str | None = None,
    local_staging_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Inspect progress, detached cloud runs, and failed shards for a local or cloud archive (#964).

    Reads ``manifest.json``, ``.work/detached_run.json``, and
    ``.work/failed_shards.json`` (downloading them from cloud storage when
    *archive_uri* is an ``s3://``, ``r2://``, ``gs://``, ``b2://``, or
    ``shared://`` URI), queries ``runplz.monitor.group_status(group_id)`` when
    ``runplz`` is installed, and optionally invokes ``runplz.reattach()``.
    """
    target = parse_storage_target(
        archive_uri,
        local_staging_dir=local_staging_dir,
        endpoint_url=endpoint_url,
        storage_profile=storage_profile,
    )
    root = target.local_root
    if target.is_cloud:
        root.mkdir(parents=True, exist_ok=True)
        for rel in (
            "manifest.json",
            "progress.json",
            "progress.jsonl",
            "dashboard.html",
            ".work/detached_run.json",
            ".work/failed_shards.json",
        ):
            pull_file_from_cloud(target, rel, root / rel)

    manifest: dict[str, Any] = {}
    if (root / "manifest.json").is_file():
        manifest = read_manifest(root)
    progress_snapshot: dict[str, Any] | None = None
    if (root / "progress.json").is_file():
        try:
            progress_snapshot = load_proteome_progress(root)
        except Exception:
            progress_snapshot = None
    ledger_entries = load_proteome_ledger(root)
    shard_receipts = [e for e in ledger_entries if e.get("event") == "shard_receipt"]
    detached_info: dict[str, Any] | None = None
    det_path = work_dir_path(root) / "detached_run.json"
    if det_path.is_file():
        detached_info = json.loads(det_path.read_text(encoding="utf-8"))
    failed_shards: list[dict[str, Any]] = []
    fail_path = work_dir_path(root) / "failed_shards.json"
    if fail_path.is_file():
        failed_shards = list(json.loads(fail_path.read_text(encoding="utf-8")).get("failed_shards", []))

    group_id = (
        (detached_info or {}).get("group_id")
        or (progress_snapshot or {}).get("runplz_group_id")
        or manifest.get("group_id")
        or (manifest.get("dag") or {}).get("group_id")
    )

    monitor_status: dict[str, Any] | None = None
    reattach_info: dict[str, Any] | None = None
    try:
        runplz_mod = importlib.import_module("runplz")
        if group_id:
            mon_mod = importlib.import_module("runplz.monitor")
            gs_fn = getattr(mon_mod, "group_status", None)
            if callable(gs_fn):
                try:
                    monitor_status = gs_fn(str(group_id))
                except Exception as exc:
                    monitor_status = {"error": str(exc)}
        if reattach:
            reattach_fn = getattr(runplz_mod, "reattach", None)
            if callable(reattach_fn):
                try:
                    handle = reattach_fn(root)
                    status_fn = getattr(handle, "status", None)
                    reattach_info = {
                        "reattached": True,
                        "status": status_fn() if callable(status_fn) else repr(handle),
                    }
                except Exception as exc:
                    reattach_info = {"reattached": False, "error": str(exc)}
    except ImportError:
        if reattach:
            reattach_info = {"reattached": False, "error": "runplz is not installed"}

    archive = ProteomeArchive(root) if (root / "manifest.json").is_file() else None
    completed_pmhc = {
        p: len(archive.pmhc_alleles(p)) for p in archive.pmhc_predictors()
    } if archive is not None else {}
    completed_processing = archive.processing_predictors() if archive is not None else []

    if failed_shards:
        overall_state = "partial_failure"
    elif detached_info is not None:
        overall_state = "detached"
    elif progress_snapshot and progress_snapshot.get("status") in ("running", "budget_halted", "pilot_completed", "failed"):
        overall_state = str(progress_snapshot["status"])
    elif manifest:
        overall_state = "completed"
    elif progress_snapshot:
        overall_state = str(progress_snapshot.get("status", "unknown"))
    else:
        overall_state = "not_found"

    dashboard_path = root / "dashboard.html"
    return {
        "archive_uri": target.raw_uri,
        "local_root": str(root),
        "status": overall_state,
        "group_id": group_id,
        "species": manifest.get("species") or (progress_snapshot or {}).get("species"),
        "n_alleles": len(manifest.get("alleles", ())),
        "completed_pmhc_alleles": completed_pmhc,
        "completed_processing": completed_processing,
        "failed_shards": failed_shards,
        "detached": detached_info,
        "progress": progress_snapshot,
        "shard_receipts_count": len(shard_receipts),
        "observed_cost_usd": float((progress_snapshot or {}).get("observed_cost_usd") or 0.0),
        "estimated_cost_usd": float((progress_snapshot or {}).get("estimated_cost_usd") or 0.0),
        "dashboard_html": str(dashboard_path) if dashboard_path.is_file() else None,
        "runplz_monitor": monitor_status,
        "reattach": reattach_info,
    }


def format_proteome_status(status: Mapping[str, Any]) -> str:
    """Format :func:`inspect_proteome_status` output into a concise human-readable summary."""
    lines = [
        f"Proteome Archive Status: {status.get('status', 'unknown').upper()}",
        f"  Archive URI: {status.get('archive_uri')}",
    ]
    if status.get("group_id"):
        lines.append(f"  Run group ID: {status['group_id']}")
    if status.get("species"):
        lines.append(f"  Species: {status['species']} | Target alleles: {status.get('n_alleles', 0)}")
    if status.get("progress"):
        prog = status["progress"]
        obs_usd = float(prog.get("observed_cost_usd") or 0.0)
        est_usd = float(prog.get("estimated_cost_usd") or 0.0)
        elapsed_s = float(prog.get("elapsed_seconds") or 0.0)
        n_rec = int(status.get("shard_receipts_count") or prog.get("shard_receipts_logged") or 0)
        lines.append(
            f"  Progress: elapsed {elapsed_s:.1f}s | spend ${obs_usd:.2f} / ${est_usd:.2f} USD | "
            f"shard receipts: {n_rec}"
        )
    if status.get("dashboard_html"):
        lines.append(f"  Dashboard: {status['dashboard_html']}")
    pmhc_map = status.get("completed_pmhc_alleles") or {}
    if pmhc_map:
        lines.append(
            "  Completed pMHC alleles: "
            + ", ".join(f"{p} ({n})" for p, n in sorted(pmhc_map.items()))
        )
    proc_list = status.get("completed_processing") or []
    if proc_list:
        lines.append(f"  Completed processing predictors: {', '.join(proc_list)}")
    failed = status.get("failed_shards") or []
    if failed:
        lines.append(
            f"  Failed shards ({len(failed)} — re-run with --resume to finish only these):"
        )
        for item in failed[:5]:
            lines.append(
                f"    - {item.get('wave_name')} shard {item.get('shard_index')}: "
                f"{item.get('error_type')}: {item.get('error')}"
            )
    if status.get("detached"):
        det = status["detached"]
        lines.append(
            f"  Detached run submitted {det.get('submitted_at_utc')} on backend {det.get('runplz_backend')}"
        )
    if status.get("runplz_monitor") and isinstance(status["runplz_monitor"], Mapping):
        mon = status["runplz_monitor"]
        if "jobs" in mon:
            lines.append(f"  runplz monitor jobs tracked: {len(mon['jobs'])}")
    if status.get("reattach"):
        lines.append(f"  Reattach: {status['reattach']}")
    return "\n".join(lines)
