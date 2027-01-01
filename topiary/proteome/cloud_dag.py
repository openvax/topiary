"""Cloud ``runplz`` DAG dispatch, container wave specs, remote workers, and status inspection (#1013).

Contains the cloud orchestration layer split out of
:mod:`topiary.proteome.execution`: :class:`WaveExecutionSpec`, shard
partitioning, ``runplz`` App/storage/retry registration, 4-stage DAG dispatch,
remote worker entrypoints, shard compaction, and archive status reporting.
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
import platform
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

from ..ranking import format_allele_set
from .archive import (
    ProteomeArchive,
    calibration_parquet_path,
    haplotype_predictor_dir,
    haplotype_sample_parquet_path,
    merge_parquet_incremental,
    pmhc_predictor_dir,
    flank_exclusions_path,
    processing_parquet_path,
    read_manifest,
    work_dir_path,
    write_json_atomic,
    write_parquet_atomic,
)
from .corpus import contexts_need_flank_reconstruction
from .dashboard import ProteomeProgressTracker, load_proteome_ledger, load_proteome_progress
from .local_execution import (
    apply_calibration_to_archive_predictor,
    build_adaptive_prefilter,
    calibrate_predictor_on_proteome,
    derive_haplotype_from_per_allele,
    instantiate_mhctools_predictor,
    is_decomposable_haplotype_predictor,
    release_predictor_gpu_memory,
    run_haplotype_predictor_local,
    run_predictor_local,
)
from .planning import (
    PredictorCapability,
    build_wave_container_spec,
    build_wave_image_install_commands,
    resolve_predictor_capability,
)
from .scheduling import build_runplz_workload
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
#: target-duration shard sizing when ``shard_size=None`` (#964, #1050).
_WAVE_SHARD_DEFAULTS: dict[str, dict[str, Any]] = {
    "mhcflurry_gpu": {
        "throughput_per_sec": 75_000.0,
        "min_shard_items": 250_000,
        "max_shard_items": 1_000_000,
        "default_max_concurrency": 24,
        "shard_unit": "context_or_allele_batch",
    },
    "torch_pmhc_gpu": {
        "throughput_per_sec": 3_000.0,
        "min_shard_items": 150_000,
        "max_shard_items": 900_000,
        "default_max_concurrency": 24,
        "shard_unit": "context_or_allele_batch",
    },
    "esm_pmhc_gpu": {
        # Measured live on GCP: L4 native bf16 = 17.8 pairs/s, T4 hardware fp16 = 12.7 pairs/s.
        "throughput_per_sec": 18.0,
        "min_shard_items": 10_000,
        "max_shard_items": 25_000,
        "default_max_concurrency": 16,
        "shard_unit": "context_or_allele_batch",
    },
    "proc_cpu": {
        "throughput_per_sec": 1_000.0,
        "min_shard_items": 50_000,
        "max_shard_items": 250_000,
        "default_max_concurrency": 32,
        "shard_unit": "context",
    },
    "hlapollo_cpu": {
        # Measured live: ~16.6 pairs/s per 1-vCPU ONNX worker (~5,000 pairs / 5 min) (#1050).
        "throughput_per_sec": 20.0,
        "min_shard_items": 5_000,
        "max_shard_items": 25_000,
        "default_max_concurrency": 400,
        "shard_unit": "allele_length_chunk",
    },
    "dtu_cpu": {
        # Measured live: ~1,018 pairs/s per 2-vCPU NetMHCpan 4.2 worker (#1050).
        "throughput_per_sec": 1_000.0,
        "min_shard_items": 25_000,
        "max_shard_items": 100_000,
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



def write_context_shards(
    contexts_df: pd.DataFrame,
    archive_dir: str | Path,
    *,
    shard_size: int = 250_000,
    partition_by_length: bool = False,
    filename_prefix: str = "",
) -> list[dict[str, Any]]:
    """Persist deterministic input context shards under hidden ``.work/contexts/`` (Stage 0, #964).

    Returns a list of JSON-serializable shard descriptors (``shard_index``,
    ``path``, ``n_rows``, ``peptide_length``). Pass a distinct
    *filename_prefix* (for example ``"postfilter_"`` after Stage 1b) so
    re-sharded outputs never collide with cached Stage 0 files on warm cloud
    worker volumes (#1050).
    """
    ctx_work_dir = work_dir_path(archive_dir) / "contexts"
    ctx_work_dir.mkdir(parents=True, exist_ok=True)
    prefix = str(filename_prefix or "")
    # When contexts omit flanks (store_flanks=False), stage proteins.parquet alongside
    # shards so remote containers can reconstruct predictor flanks on demand.
    if contexts_need_flank_reconstruction(contexts_df):
        src_prots = Path(archive_dir) / "proteins.parquet"
        dst_prots = ctx_work_dir / "proteins.parquet"
        if src_prots.is_file() and not dst_prots.is_file():
            shutil.copy2(src_prots, dst_prots)
    if contexts_df.empty:
        out_path = ctx_work_dir / f"{prefix}shard=0000.parquet"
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
                out_path = ctx_work_dir / f"{prefix}len={pep_len}_shard={idx:04d}.parquet"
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
            out_path = ctx_work_dir / f"{prefix}shard={idx:04d}.parquet"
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
    *,
    output_uri: str | Path | None = None,
) -> str:
    """Build a deterministic, ``runplz.monitor``-safe ``group_id`` label.

    When *output_uri* is provided, folds it into the hash so separate runs
    against distinct archive directories or cloud prefixes using the same FASTA
    receive distinct ``runplz`` monitor groups while ``--resume`` on the same
    archive stays in the original group (#1050).
    """
    sp_clean = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in str(species).strip().lower())
    rel_clean = f"r{ensembl_release}" if ensembl_release is not None else "custom"
    hash_input = f"{fingerprint}|{output_uri}" if output_uri is not None and str(output_uri).strip() else str(fingerprint)
    hash8 = hashlib.sha256(hash_input.encode("utf-8")).hexdigest()[:8]
    raw = f"proteome-{sp_clean}-{rel_clean}-{hash8}"
    return raw[:95]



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


def _coalesce_context_shards(
    context_shards: Sequence[Mapping[str, Any]],
    *,
    target_rows: int,
    preserve_length: bool = False,
) -> list[list[Mapping[str, Any]]]:
    """Group consecutive small context shards up to *target_rows* for fast waves (#1050).

    Prevents slower waves (e.g. ``dtu_cpu`` or ``hlapollo_cpu``) from forcing
    fast GPU or allele-independent processing waves (``mhcflurry_gpu``,
    ``torch_pmhc_gpu``, ``proc_cpu``) to spawn 10x–100x tiny shards without
    duplicating Parquet files on disk or cloud object storage.
    """
    if len(context_shards) <= 1 or target_rows <= 0:
        return [[cs] for cs in context_shards]
    # Keep 1-to-1 when synthetic test descriptors omit n_rows
    if any(int(cs.get("n_rows") or 0) <= 0 for cs in context_shards):
        return [[cs] for cs in context_shards]

    groups: list[list[Mapping[str, Any]]] = []
    cur_group: list[Mapping[str, Any]] = []
    cur_rows = 0
    cur_len: Any = None
    for cs in context_shards:
        rows = int(cs.get("n_rows") or 0)
        cs_len = cs.get("peptide_length")
        len_mismatch = preserve_length and cur_group and cs_len != cur_len
        would_exceed = cur_group and (cur_rows + rows > target_rows)
        if len_mismatch or would_exceed:
            groups.append(cur_group)
            cur_group = [cs]
            cur_rows = rows
            cur_len = cs_len
        else:
            if not cur_group:
                cur_len = cs_len
            cur_group.append(cs)
            cur_rows += rows
    if cur_group:
        groups.append(cur_group)
    return groups


def _context_group_payload_fields(ctx_group: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Emit ``shard_contexts_path`` (single) or ``shard_contexts_paths`` (coalesced) fields."""
    if len(ctx_group) == 1:
        return {
            "shard_contexts_path": str(ctx_group[0]["path"]),
            "peptide_length": ctx_group[0].get("peptide_length"),
        }
    lens = {cs.get("peptide_length") for cs in ctx_group}
    same_len = next(iter(lens)) if len(lens) == 1 else None
    return {
        "shard_contexts_paths": [str(cs["path"]) for cs in ctx_group],
        "peptide_length": same_len,
    }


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
    # Gather union of alleles needed by allele-dependent predictors in this wave
    wave_alleles: list[str] = []
    pred_is_allele_dep: dict[str, bool] = {}
    for pname in spec.predictors:
        try:
            is_dep = bool(resolve_predictor_capability(pname).is_allele_dependent)
        except (KeyError, ValueError, TypeError, AttributeError):
            is_dep = spec.shard_unit != "context"
        pred_is_allele_dep[pname] = is_dep
        if is_dep:
            for al in alleles_by_predictor.get(pname, default_alleles):
                if al not in wave_alleles:
                    wave_alleles.append(str(al))

    # Coalesce small Stage 0 context shards up to this wave's own target context
    # budget so fast GPU and proc_cpu waves never pay for slow waves' small chunks (#1050).
    if spec.shard_unit == "context":
        wave_target_ctx = max(1, int(spec.shard_items))
    else:
        wave_target_ctx = max(1, int(spec.shard_items) // max(1, len(wave_alleles)))
    ctx_groups = _coalesce_context_shards(
        context_shards,
        target_rows=wave_target_ctx,
        preserve_length=(spec.shard_unit == "allele_length_chunk"),
    )

    is_high_fanout_cpu = spec.shard_unit == "allele_length_chunk" and bool(wave_alleles)
    is_gpu_allele_batch = (
        spec.shard_unit == "context_or_allele_batch"
        and len(wave_alleles) > 1
        and spec.n_shards > len(ctx_groups)
    )

    payloads: list[dict[str, Any]] = []
    shard_idx = 0
    out_dir_base = shard_output_root if shard_output_root is not None else archive_root

    if is_high_fanout_cpu or is_gpu_allele_batch:
        n_ctx = max(1, len(ctx_groups))
        n_allele_groups = max(1, min(len(wave_alleles), math.ceil(spec.n_shards / n_ctx)))
        group_size = max(1, math.ceil(len(wave_alleles) / n_allele_groups))
        allele_groups = [
            wave_alleles[i : i + group_size]
            for i in range(0, len(wave_alleles), group_size)
        ]
        for al_group_idx, al_group in enumerate(allele_groups):
            # Allele-independent predictors colocated in a GPU wave (e.g. pepsickle
            # inside torch_pmhc_gpu) MUST run only in allele group 0 so they score
            # contexts 1x rather than N_allele_groups times (#1050).
            group_preds = [
                p for p in spec.predictors if (pred_is_allele_dep.get(p, True) or al_group_idx == 0)
            ]
            if not group_preds:
                continue
            for ctx_group in ctx_groups:
                per_pred_als = {
                    p: (
                        [a for a in alleles_by_predictor.get(p, default_alleles) if a in al_group]
                        if pred_is_allele_dep.get(p, True)
                        else []
                    )
                    for p in group_preds
                }
                payloads.append({
                    "wave_name": spec.wave_name,
                    "shard_index": shard_idx,
                    "predictors": group_preds,
                    "archive_dir": str(archive_root),
                    "shard_output_dir": str(out_dir_base / f"shard={shard_idx:04d}"),
                    "storage_uri": storage_uri,
                    **_context_group_payload_fields(ctx_group),
                    "alleles": list(al_group),
                    "alleles_by_predictor": per_pred_als,
                    "allowed_lengths_by_predictor": {
                        p: list(allowed_lengths_by_predictor[p])
                        for p in group_preds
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
        for ctx_group in ctx_groups:
            per_pred_als = {
                p: (list(alleles_by_predictor.get(p, default_alleles)) if pred_is_allele_dep.get(p, True) else [])
                for p in spec.predictors
            }
            payloads.append({
                "wave_name": spec.wave_name,
                "shard_index": shard_idx,
                "predictors": list(spec.predictors),
                "archive_dir": str(archive_root),
                "shard_output_dir": str(out_dir_base / f"shard={shard_idx:04d}"),
                "storage_uri": storage_uri,
                **_context_group_payload_fields(ctx_group),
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
    exclusions: dict[str, list[pd.DataFrame]] = {}
    for sdir in dict.fromkeys(shard_dirs):
        if not sdir.is_dir():
            continue
        for audit in (sdir / "exclusions").glob("*.parquet"):
            exclusions.setdefault(audit.stem, []).append(pd.read_parquet(audit))
        # Allele-independent processing outputs
        proc_dir = sdir / "processing"
        if proc_dir.is_dir():
            for pq_file in sorted(proc_dir.glob("*.parquet")):
                df = pd.read_parquet(pq_file)
                exclusions.setdefault(pq_file.stem, [])
                if df.empty and not (sdir / "exclusions" / pq_file.name).is_file():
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
    for name, frames in exclusions.items():
        path = flank_exclusions_path(archive_root, name)
        if not frames:
            path.unlink(missing_ok=True)
            continue
        combined = pd.concat(frames, ignore_index=True).drop_duplicates(ignore_index=True)
        write_parquet_atomic(combined, path)
        merged_files += 1
    return {"compacted_files": merged_files}


def _fallback_collect_published_files(
    dest: Any,
    collect_dir: Path,
) -> int:
    """Download published artifact files via ``pull_file_from_cloud`` when ``collect_from_receipt`` fails (#1036)."""
    files = getattr(dest, "files", ()) or ()
    if not files:
        return 0
    out_root = collect_dir.resolve()
    downloaded = 0
    for pf in files:
        rel_raw = str(getattr(pf, "path", "") or "").strip()
        uri = str(getattr(pf, "uri", "") or "").strip()
        if not rel_raw or not uri or rel_raw.startswith("/") or ".." in Path(rel_raw).parts:
            continue
        out_path = (out_root / rel_raw).resolve()
        if not out_path.is_relative_to(out_root):
            continue
        if not is_cloud_storage_uri(uri):
            src_local = Path(uri)
            if src_local.is_file():
                out_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_local, out_path)
                downloaded += 1
            continue
        if "/" not in uri.split("://", 1)[1]:
            continue
        parent_uri, fname = uri.rsplit("/", 1)
        if not fname:
            continue
        parent_target = parse_storage_target(parent_uri)
        pulled = pull_file_from_cloud(parent_target, fname, out_path)
        if pulled is None or not out_path.is_file():
            continue
        expected_sha = (
            str(getattr(pf, "sha256", "") or "")
            .strip()
            .lower()
            .removeprefix("sha256:")
        )
        if expected_sha:
            actual_sha = hashlib.sha256(out_path.read_bytes()).hexdigest().lower()
            if actual_sha != expected_sha:
                out_path.unlink(missing_ok=True)
                logger.warning(
                    "SHA-256 mismatch on fallback download of %s (expected %s, got %s); skipped.",
                    uri,
                    expected_sha,
                    actual_sha,
                )
                continue
        downloaded += 1
    return downloaded


def _collect_published_shard_dir(
    shard_dir: Path,
    work_root: Path,
) -> Path:
    """Download Parquet files referenced by ``.runplz/publication.json`` when present (#1001, #1036)."""
    receipt_path = shard_dir / ".runplz" / "publication.json"
    if not receipt_path.is_file():
        return shard_dir
    # If files were already collected locally alongside metadata, use them directly
    if any(
        (shard_dir / sub).is_dir() and any((shard_dir / sub).rglob("*.parquet"))
        for sub in ("pmhc", "processing", "haplotype", "calibration", "exclusions")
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
                "collect_from_receipt failed for destination %s (%s): %s; trying direct cloud fallback.",
                dest_name,
                receipt_path,
                exc,
            )
            try:
                n_fb = _fallback_collect_published_files(dest, collect_dir)
                if n_fb > 0:
                    logger.info(
                        "Collected %d published file(s) via direct cloud fallback for destination %s.",
                        n_fb,
                        dest_name,
                    )
            except Exception as fb_exc:
                logger.warning(
                    "Direct cloud fallback also failed for destination %s (%s): %s",
                    dest_name,
                    receipt_path,
                    fb_exc,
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
    class_lengths: Mapping[str, Sequence[int]] | None = None,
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

    # Keep input files small enough for the slowest wave. Fast waves combine
    # files in their payloads. Only a CPU wave needs length partitioning.
    if contexts_df is None and (archive_root / "contexts.parquet").is_file():
        contexts_df = pd.read_parquet(archive_root / "contexts.parquet")
    ctx_frame = contexts_df if contexts_df is not None else pd.DataFrame(columns=["peptide", "n_flank", "c_flank"])
    default_ctx_chunk = min((s.shard_items for s in wave_specs), default=250_000)
    length_split_threshold = min(
        (s.shard_items for s in wave_specs if s.shard_unit == "allele_length_chunk"),
        default=math.inf,
    )
    partition_by_length = len(ctx_frame) > length_split_threshold
    context_shards = write_context_shards(
        ctx_frame,
        archive_root,
        shard_size=max(1, default_ctx_chunk),
        partition_by_length=partition_by_length,
    )
    if target.is_cloud:
        for desc in context_shards:
            sync_file_to_cloud(Path(desc["path"]), target)
        staged_prots = work_root / "contexts" / "proteins.parquet"
        if staged_prots.is_file():
            sync_file_to_cloud(staged_prots, target)

    # Stage any pre-existing calibration tables under .work/contexts/calibration/ so
    # resumed Stage 2 cloud shards apply them even when Stage 1a is skipped (#1038).
    if calibrate_ranks and (archive_root / "calibration").is_dir():
        existing_cal_files = sorted((archive_root / "calibration").glob("*.parquet"))
        if existing_cal_files:
            staged_cal_dir = work_root / "contexts" / "calibration"
            staged_cal_dir.mkdir(parents=True, exist_ok=True)
            for cal_pq in existing_cal_files:
                dst_staged = staged_cal_dir / cal_pq.name
                shutil.copy2(cal_pq, dst_staged)
                if target.is_cloud:
                    sync_file_to_cloud(dst_staged, target)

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
    effective_group_id = group_id or make_runplz_group_id(
        species, None, str(archive_root), output_uri=target.raw_uri
    )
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

    # Helper: reuse a matching Stage 2 wave's container spec ONLY when Stage 2
    # covers every target predictor so prefilter-only predictors (e.g. caphla-el
    # in class2-full) never inherit a Stage 2 Dockerfile missing their model
    # assets (#1017, #1042).
    def _matching_stage2_wave_spec(target_predictors: Sequence[str]) -> WaveExecutionSpec | None:
        target_set = {str(p) for p in target_predictors if str(p).strip()}
        if not target_set:
            return None
        for ws in wave_specs:
            if target_set.issubset({str(p) for p in ws.predictors}):
                return ws
        return None

    def _default_wave_profile_for(predictor_name: str, fallback: str = "torch_pmhc_gpu") -> str:
        try:
            wave_profile = resolve_predictor_capability(predictor_name).wave_profile
            if wave_profile:
                return str(wave_profile)
        except (KeyError, ValueError, TypeError, AttributeError):
            pass
        return fallback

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
    cal_groups: list[tuple[str, Any, list[str]]] = []
    if calibrate_ranks and calibration_predictors:
        grouped_cal_preds: dict[str, tuple[WaveExecutionSpec | None, list[str]]] = {}
        for pname in calibration_predictors:
            matched_ws = _matching_stage2_wave_spec([pname])
            wkey = (
                matched_ws.wave_name
                if matched_ws is not None
                else _default_wave_profile_for(str(pname), fallback="torch_pmhc_gpu")
            )
            if wkey not in grouped_cal_preds:
                grouped_cal_preds[wkey] = (matched_ws, [])
            else:
                existing_ws, existing_preds = grouped_cal_preds[wkey]
                if existing_ws is not None and (
                    matched_ws is None or matched_ws.wave_name != existing_ws.wave_name
                ):
                    # At least one predictor in this calibration group is absent
                    # from Stage 2 (e.g. prefilter-only), so build a fresh spec
                    # covering every predictor in the group (#1042).
                    grouped_cal_preds[wkey] = (None, existing_preds)
            grouped_cal_preds[wkey][1].append(str(pname))

        multi_cal_groups = len(grouped_cal_preds) > 1
        for g_idx, (wkey, (shared_cal_wave, group_preds)) in enumerate(grouped_cal_preds.items()):
            if shared_cal_wave is not None:
                cal_spec = _apply_image_overrides(
                    WaveExecutionSpec(
                        wave_name="calibration" if g_idx == 0 else f"calibration_{wkey}",
                        predictors=tuple(group_preds),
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
                        n_shards=len(group_preds),
                        max_concurrency=min(8, len(group_preds)),
                    ),
                    source_wave_name=shared_cal_wave.wave_name,
                )
            else:
                cal_cfg = build_wave_container_spec(
                    wkey,
                    group_preds,
                    accept_noncommercial=accept_noncommercial,
                )
                cal_spec = _apply_image_overrides(
                    WaveExecutionSpec(
                        wave_name="calibration" if g_idx == 0 else f"calibration_{wkey}",
                        predictors=tuple(group_preds),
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
                        n_shards=len(group_preds),
                        max_concurrency=min(8, len(group_preds)),
                    ),
                    source_wave_name=wkey,
                )
            group_worker_fn = (
                cloud_worker.run_hlapollo_calibration_shard
                if (multi_cal_groups and wkey == "hlapollo_cpu")
                else cal_worker_fn
            )
            stage_label = "stage1_calibration" if g_idx == 0 else f"stage1_calibration_{wkey}"
            group_fn = _register_runplz_function(
                app,
                runplz,
                group_worker_fn,
                spec=cal_spec,
                volumes=volumes,
                outputs=outputs,
                stage_name=stage_label,
                runplz_backend=runplz_backend,
            )
            cal_groups.append((wkey, group_fn, group_preds))

    pf_fn: Any | None = None
    if prefilter_predictors:
        pf_profiles = [
            _default_wave_profile_for(str(p), fallback="mhcflurry_gpu")
            for p in prefilter_predictors
        ]
        pf_wave_key = (
            "mhcflurry_gpu"
            if "mhcflurry_gpu" in pf_profiles
            else (pf_profiles[0] if pf_profiles else "mhcflurry_gpu")
        )
        pf_cfg = build_wave_container_spec(
            pf_wave_key,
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
            source_wave_name=pf_wave_key,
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
        shared_hap_wave = _matching_stage2_wave_spec(active_hap_preds)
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

    if not cal_groups and pf_fn is None and not wave_fns and hap_fn is None:
        return {
            "group_id": effective_group_id,
            "runplz_backend": runplz_backend,
            "storage_mode": storage_spec.get("mode"),
            "storage_uri": target.raw_uri,
            "vm_worker_pool_used": False,
            "detached": None,
            "stage1_calibration": {},
            "stage1_prefilter": None,
            "stage3b_haplotype": {},
            "waves": {},
            "failed_shards": [],
        }

    app.bind(runplz_backend, **bind_kwargs)

    al_by_pred = alleles_by_predictor or {}
    all_failed_shards: list[dict[str, Any]] = []
    stage1_calibration_receipts: dict[str, Any] = {}
    stage1_prefilter_receipt: dict[str, Any] | None = None
    stage3b_haplotype_receipts: dict[str, Any] = {}
    duplicate_haplotype_clones: list[tuple[str, str]] = []
    remaining_hap_preds = list(active_hap_preds)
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
        total_wave_conc = sum(max(1, int(s.max_concurrency)) for s in wave_specs)
        max_pool_conc = max(
            1,
            int(
                pool_opts.get("worker_max_concurrency")
                or total_wave_conc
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
        if cal_groups and not detach:
            cal_shard_paths = [str(cshard["path"]) for cshard in context_shards]
            cal_dirs_to_compact: list[Path] = []
            spawn_entries: list[tuple[dict[str, Any], Any]] = []
            fallback_groups: list[tuple[Any, list[dict[str, Any]]]] = []
            for _wkey, group_fn, group_preds in cal_groups:
                group_payloads: list[dict[str, Any]] = [
                    {
                        "predictor": pname,
                        "archive_dir": str(archive_root),
                        "shard_output_dir": str(work_root / "stage1_cal" / pname),
                        "storage_uri": target.raw_uri,
                        "shard_contexts_paths": list(cal_shard_paths),
                        "class_lengths": class_lengths,
                        "alleles": list(al_by_pred.get(pname, alleles)),
                        **(
                            {"allowed_lengths": list(allowed_lengths_by_predictor[pname])}
                            if allowed_lengths_by_predictor and pname in allowed_lengths_by_predictor
                            else {}
                        ),
                        "species": species,
                        "n_peptides": int(calibration_n_peptides),
                        "seed": int(calibration_seed),
                    }
                    for pname in group_preds
                ]
                if hasattr(group_fn, "spawn") and callable(getattr(runplz, "gather", None)):
                    for p in group_payloads:
                        spawn_entries.append((p, group_fn.spawn(p)))
                else:
                    fallback_groups.append((group_fn, group_payloads))

            if spawn_entries:
                futs = [fut for _, fut in spawn_entries]
                gather_kw = _filter_callable_kwargs(runplz.gather, {"return_exceptions": True})
                cal_results = runplz.gather(futs, **gather_kw)
                for (p, fut), res in zip(spawn_entries, cal_results, strict=True):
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
                            cal_dirs_to_compact.append(_collect_shard_dir(Path(fut_out)))
                        cal_dirs_to_compact.append(Path(str(p["shard_output_dir"])))

            for group_fn, group_payloads in fallback_groups:
                succ, fail = _execute_decorated_wave(
                    group_fn, group_payloads, max_concurrency=len(group_payloads), detach=False
                )
                for item in succ:
                    stage1_calibration_receipts[str(item.get("predictor", "cal"))] = item
                    if item.get("runplz_outputs_dir"):
                        cal_dirs_to_compact.append(_collect_shard_dir(Path(str(item["runplz_outputs_dir"]))))
                for p in group_payloads:
                    cal_dirs_to_compact.append(Path(str(p["shard_output_dir"])))
                all_failed_shards.extend(fail)

            # Immediately compact Stage 1a calibration tables into archive_root/calibration/
            # and stage them under .work/contexts/calibration/ so Stage 1b/2 remote workers
            # apply the exact Stage 1a %Rank calibrator without re-scoring 10k peptides (#1031).
            if cal_dirs_to_compact:
                _compact_work_shards_into_archive(
                    archive_root,
                    cal_dirs_to_compact,
                    float_precision=float_precision,
                )
                cal_src_dir = archive_root / "calibration"
                if cal_src_dir.is_dir():
                    staged_cal_dir = work_root / "contexts" / "calibration"
                    staged_cal_dir.mkdir(parents=True, exist_ok=True)
                    for cal_pq in sorted(cal_src_dir.glob("*.parquet")):
                        dst_staged = staged_cal_dir / cal_pq.name
                        shutil.copy2(cal_pq, dst_staged)
                        if target.is_cloud:
                            sync_file_to_cloud(dst_staged, target)

        exhaustive_shards = context_shards
        exhaustive_count = len(ctx_frame)
        unscreened: set[str] = set()
        # Stage 1b: Remote adaptive prefilter wave (fn.map) before Stage 2
        if pf_fn is not None and not detach:
            pf_out_root = work_root / "prefilter"
            pf_payloads: list[dict[str, Any]] = [
                {
                    "wave_name": "prefilter",
                    "shard_index": idx,
                    "predictors": list(prefilter_predictors),
                    "allowed_lengths_by_predictor": dict(allowed_lengths_by_predictor or {}),
                    "class_lengths": class_lengths,
                    "calibrate_ranks": calibrate_ranks,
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
                unscreened = set(alleles).difference(per_allele_passing)
                mask_file = work_root / "contexts" / "per_allele_passing.json"
                write_json_atomic(
                    {al: sorted(peps) for al, peps in per_allele_passing.items()},
                    mask_file,
                )
                per_allele_passing_path = str(mask_file)
                if target.is_cloud:
                    sync_file_to_cloud(mask_file, target)
            if len(filtered_ctx) < len(ctx_frame):
                # Honor the same chunk-size guard as Stage 0 so small post-prefilter
                # corpora never explode into 5-10 tiny per-length shards, and write
                # with a distinct prefix to avoid stale volume cache collisions (#1050).
                ctx_frame = filtered_ctx
                context_shards = write_context_shards(
                    filtered_ctx,
                    archive_root,
                    shard_size=max(1, default_ctx_chunk),
                    partition_by_length=len(filtered_ctx) > length_split_threshold,
                    filename_prefix="postfilter_",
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
            # The prefilter may have removed most of the work the planner
            # used to size the allele fan-out.
            payload_spec = spec
            # An allele absent from the screen must still see all contexts.
            # Covered alleles in the same wave retain their per-allele mask.
            needs_all = bool(unscreened) and any(
                unscreened.intersection(al_by_pred.get(p, alleles)) for p in spec.predictors
            )
            if stage1_prefilter_receipt is not None:
                pairs = (exhaustive_count if needs_all else len(ctx_frame)) * max(1, len(alleles))
                needed = max(1, math.ceil(pairs / max(1, spec.shard_items)))
                payload_spec = replace(spec, n_shards=min(needed, spec.n_shards))
            w_payloads = _build_wave_shard_payloads(
                payload_spec,
                archive_root=archive_root,
                storage_uri=target.raw_uri,
                alleles_by_predictor=al_by_pred,
                default_alleles=alleles,
                context_shards=exhaustive_shards if needs_all else context_shards,
                species=species,
                resume=resume,
                float_precision=float_precision,
                compact_ids=compact_ids,
                calibrate_ranks=calibrate_ranks,
                allowed_lengths_by_predictor=allowed_lengths_by_predictor,
                shard_output_root=w_out_root,
            )
            for payload in w_payloads:
                payload["class_lengths"] = class_lengths
                if per_allele_passing_path is not None:
                    payload["per_allele_passing_path"] = per_allele_passing_path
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
            pred_seen_alleles: dict[str, set[str]] = {}
            payload_by_shard = {int(p.get("shard_index", idx)): p for idx, p in enumerate(payloads)}
            collected_dirs: list[Path] = []
            for item in succ:
                if item.get("runplz_outputs_dir"):
                    collected_dirs.append(_collect_shard_dir(Path(str(item["runplz_outputs_dir"]))))
                shard_idx = int(item.get("shard_index", 0))
                shard_sec = float(item.get("elapsed_seconds") or 0.0)
                shard_payload = payload_by_shard.get(shard_idx, {})
                raw_als_by_pred = shard_payload.get("alleles_by_predictor")
                shard_als_by_pred: Mapping[str, Any] = (
                    raw_als_by_pred if isinstance(raw_als_by_pred, Mapping) else {}
                )
                if isinstance(item.get("predictors"), Mapping):
                    for pname, pstats in item["predictors"].items():
                        n_sc = int(pstats.get("n_scored", 0))
                        n_re = int(pstats.get("n_reused", 0))
                        prev = pred_merged.get(pname, {})
                        merged_entry = {
                            **dict(pstats),
                            "n_scored": int(prev.get("n_scored", 0)) + n_sc,
                            "n_reused": int(prev.get("n_reused", 0)) + n_re,
                            "shards": int(prev.get("shards", 0)) + 1,
                        }
                        if "calibrated_reference_rows" in pstats or "calibrated_reference_rows" in prev:
                            merged_entry["calibrated_reference_rows"] = (
                                int(prev.get("calibrated_reference_rows", 0))
                                + int(pstats.get("calibrated_reference_rows", 0))
                            )
                        shard_pred_als = shard_als_by_pred.get(pname)
                        if isinstance(shard_pred_als, Sequence) and not isinstance(shard_pred_als, (str, bytes)):
                            seen = pred_seen_alleles.setdefault(pname, set())
                            seen.update(str(a) for a in shard_pred_als if str(a).strip())
                            total_als = len(seen)
                            merged_entry["n_alleles"] = total_als
                            if "alleles_scored" in pstats or "alleles_scored" in prev:
                                merged_entry["alleles_scored"] = min(
                                    total_als,
                                    int(prev.get("alleles_scored", 0)) + int(pstats.get("alleles_scored", 0)),
                                )
                            if "alleles_reused" in pstats or "alleles_reused" in prev:
                                merged_entry["alleles_reused"] = min(
                                    total_als,
                                    int(prev.get("alleles_reused", 0)) + int(pstats.get("alleles_reused", 0)),
                                )
                        pred_merged[pname] = merged_entry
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

        # Stage 3b: Cloud joint allele-set (haplotype) wave deduplicated by canonical allele_set (#1002).
        # For decomposable default MHCflurry variants (affinity_pooling="min"),
        # compact Stage 2 per-allele pmhc/ outputs and derive haplotype Parquet
        # tables locally when every required per-allele score is present (#1050).
        if hap_fn is not None and sample_allele_sets:
            if not detach and any(is_decomposable_haplotype_predictor(p) for p in remaining_hap_preds):
                if shard_dirs_to_compact:
                    _compact_work_shards_into_archive(
                        archive_root,
                        shard_dirs_to_compact,
                        float_precision=float_precision,
                    )
                    shard_dirs_to_compact = []
                still_needed_hap: list[str] = []
                for pname in remaining_hap_preds:
                    if not is_decomposable_haplotype_predictor(pname):
                        still_needed_hap.append(pname)
                        continue
                    derived = derive_haplotype_from_per_allele(
                        archive_root,
                        pname,
                        sample_allele_sets,
                        contexts_df=ctx_frame,
                        allowed_lengths=(
                            allowed_lengths_by_predictor.get(pname)
                            if allowed_lengths_by_predictor
                            else None
                        ),
                        float_precision=float_precision,
                        resume=resume,
                    )
                    if derived.get("missing_samples"):
                        still_needed_hap.append(pname)
                    else:
                        stage3b_haplotype_receipts[pname] = {
                            "samples_scored": int(derived.get("samples_derived", 0)),
                            "samples_reused": int(derived.get("samples_reused", 0)),
                            "samples_skipped": dict(derived.get("samples_skipped", {})),
                            "n_scored": int(derived.get("n_derived", 0)),
                            "shards": 0,
                            "derived_from_per_allele": True,
                            "output_dir": str(derived.get("output_dir", "")),
                        }
                remaining_hap_preds = still_needed_hap

            if remaining_hap_preds:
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
                    hap_ctx_groups = _coalesce_context_shards(
                        context_shards,
                        target_rows=250_000,
                        preserve_length=False,
                    )
                    hap_payloads: list[dict[str, Any]] = [
                        {
                            "wave_name": "haplotype",
                            "shard_index": idx,
                            "predictors": list(remaining_hap_preds),
                            "archive_dir": str(archive_root),
                            "shard_output_dir": str(hap_out_root / f"shard={idx:04d}"),
                            "storage_uri": target.raw_uri,
                            **_context_group_payload_fields(cgrp),
                            "sample_allele_sets": dict(unique_sample_sets),
                            "allowed_lengths_by_predictor": {
                                p: list(allowed_lengths_by_predictor[p])
                                for p in remaining_hap_preds
                                if allowed_lengths_by_predictor and p in allowed_lengths_by_predictor
                            },
                            "species": species,
                            "resume": bool(resume),
                            "float_precision": float_precision,
                        }
                        for idx, cgrp in enumerate(hap_ctx_groups)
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
        # Ensure Stage 1a calibration tables are applied to any compacted pmhc outputs
        # that are still missing calibrated %Rank columns (safety net for detached/resumed shards).
        if calibrate_ranks and (archive_root / "calibration").is_dir():
            cal_candidates = list(
                dict.fromkeys(
                    [
                        *(str(p) for p in calibration_predictors),
                        *(str(p) for spec in wave_specs for p in spec.predictors),
                    ]
                )
            )
            for pname in cal_candidates:
                if calibration_parquet_path(archive_root, pname).is_file():
                    cap = resolve_predictor_capability(pname)
                    if cap.requires_calibration:
                        apply_calibration_to_archive_predictor(
                            archive_root,
                            cap,
                            float_precision=float_precision,
                            seed=calibration_seed,
                        )
        # Clone compacted haplotype files onto any sibling samples sharing the identical allele_set
        for target_sname, src_sname in duplicate_haplotype_clones:
            for pname in remaining_hap_preds:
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


_NON_CONTEXT_PARQUET_NAMES = frozenset(
    {
        "proteins.parquet",
        "transcripts.parquet",
        "sample_expression.parquet",
        "peptide_occurrences.parquet",
        "rankings.parquet",
        "hitlist_ligands.parquet",
    }
)
_LENGTH_SHARD_FILENAME_RE = re.compile(r"^(?:[a-zA-Z0-9_-]+_)?len=(\d+)_shard=\d+\.parquet$")
_CALIBRATION_CONTEXT_COLUMNS = ("peptide", "n_flank", "c_flank", "seq_id", "offset", "length")


def _list_context_shard_parquets(search_dir: Path) -> list[Path]:
    """Return sorted sharded context Parquet files in *search_dir*, excluding metadata tables."""
    if not search_dir.is_dir():
        return []
    return sorted(
        p
        for p in search_dir.glob("*.parquet")
        if p.is_file() and p.name not in _NON_CONTEXT_PARQUET_NAMES
    )


def _resolve_worker_context_shard_paths(
    payload: Mapping[str, Any],
    *,
    contexts_mount: Path = Path("/inputs/contexts"),
) -> list[Path]:
    """Resolve one or more input context Parquet paths from mounted ``/inputs/contexts`` or local staging (#1031)."""
    shard_path_str = payload.get("shard_contexts_path")
    if shard_path_str:
        shard_path = Path(str(shard_path_str))
        if shard_path.is_file():
            return [shard_path]
        mounted_cand = contexts_mount / shard_path.name
        if mounted_cand.is_file():
            return [mounted_cand]

    raw_paths = payload.get("shard_contexts_paths")
    if isinstance(raw_paths, Sequence) and not isinstance(raw_paths, (str, bytes)):
        resolved_multi: list[Path] = []
        for item in raw_paths:
            if not item:
                continue
            cand = Path(str(item))
            if cand.is_file():
                resolved_multi.append(cand)
                continue
            mounted_cand = contexts_mount / cand.name
            if not mounted_cand.is_file():
                raise FileNotFoundError(f"Missing context shard {cand} (also checked {mounted_cand})")
            resolved_multi.append(mounted_cand)
        if resolved_multi:
            return resolved_multi

    archive_dir = Path(str(payload["archive_dir"]))
    ctx_path = archive_dir / "contexts.parquet"
    if ctx_path.is_file():
        return [ctx_path]
    mounted_default = contexts_mount / "contexts.parquet"
    if mounted_default.is_file():
        return [mounted_default]

    # Stage 0 mounts sharded context files (e.g. len=8_shard=0000.parquet) at /inputs/contexts (#1031)
    mounted_shards = _list_context_shard_parquets(contexts_mount)
    if mounted_shards:
        return mounted_shards

    local_work_shards = _list_context_shard_parquets(work_dir_path(archive_dir) / "contexts")
    if local_work_shards:
        return local_work_shards

    raise FileNotFoundError(
        f"Worker could not locate contexts Parquet from shard_contexts_path={shard_path_str!r}, "
        f"{ctx_path}, or sharded Parquets under {contexts_mount}."
    )


def _resolve_worker_contexts_df(
    payload: Mapping[str, Any],
    *,
    contexts_mount: Path = Path("/inputs/contexts"),
) -> pd.DataFrame:
    """Locate and load input contexts from mounted ``/inputs/contexts`` (single file or sharded) or local staging."""
    paths = _resolve_worker_context_shard_paths(payload, contexts_mount=contexts_mount)
    if len(paths) == 1:
        return pd.read_parquet(paths[0])
    parts = [pd.read_parquet(p) for p in paths]
    non_empty = [df for df in parts if not df.empty]
    if not non_empty:
        return parts[0]
    return pd.concat(non_empty, ignore_index=True)


def _resolve_worker_calibration_contexts_df(
    payload: Mapping[str, Any],
    capability: PredictorCapability,
    *,
    n_peptides: int = 10_000,
    seed: int = 42,
    contexts_mount: Path = Path("/inputs/contexts"),
    max_full_load_rows: int = 500_000,
) -> pd.DataFrame:
    """Load calibration contexts for Stage 1a with length filtering and bounded memory on full proteomes (#1031).

    For small/medium corpora (total rows <= *max_full_load_rows*), loads all
    length-compatible context shards directly for exact equivalence with local
    calibration. For whole-proteome corpora (e.g. 50M peptides across hundreds
    of shards), reads only Parquet footer row counts first and deterministically
    subsamples proportionally across shards so GPU calibration workers stay
    bounded in memory.
    """
    paths = _resolve_worker_context_shard_paths(payload, contexts_mount=contexts_mount)

    raw_allowed = payload.get("allowed_lengths")
    allowed_set: set[int] | None = (
        {int(x) for x in raw_allowed}
        if isinstance(raw_allowed, Sequence) and not isinstance(raw_allowed, (str, bytes)) and raw_allowed
        else None
    )

    compatible_paths: list[Path] = []
    for p in paths:
        m = _LENGTH_SHARD_FILENAME_RE.match(p.name)
        if m is not None:
            shard_len = int(m.group(1))
            if capability.min_peptide_length is not None and shard_len < capability.min_peptide_length:
                continue
            if capability.max_peptide_length is not None and shard_len > capability.max_peptide_length:
                continue
            if allowed_set is not None and shard_len not in allowed_set:
                continue
        compatible_paths.append(p)
    if not compatible_paths:
        compatible_paths = paths

    shard_counts: list[tuple[Path, int]] = []
    total_rows = 0
    for p in compatible_paths:
        pf = pq.ParquetFile(p)
        nrows = int(pf.metadata.num_rows) if pf.metadata is not None else 0
        shard_counts.append((p, nrows))
        total_rows += nrows

    if total_rows <= max(1, int(max_full_load_rows)):
        if len(compatible_paths) == 1:
            return pd.read_parquet(compatible_paths[0])
        parts = [pd.read_parquet(p) for p in compatible_paths]
        non_empty = [df for df in parts if not df.empty]
        return pd.concat(non_empty, ignore_index=True) if non_empty else parts[0]

    # Large multi-shard proteome: deterministically subsample across compatible shards
    # (~4x n_peptides pool before sample_reference_peptides deduplicates & selects n_peptides).
    pool_target = max(4 * max(1, int(n_peptides)), 50_000)
    rng = np.random.default_rng(int(seed))
    sampled_parts: list[pd.DataFrame] = []
    for p, nrows in shard_counts:
        if nrows <= 0:
            continue
        k = max(1, int(math.ceil(pool_target * (nrows / float(total_rows)))))
        pf = pq.ParquetFile(p)
        avail_cols = set(pf.schema_arrow.names)
        read_cols = [c for c in _CALIBRATION_CONTEXT_COLUMNS if c in avail_cols]
        df = pd.read_parquet(p, columns=read_cols or None)
        if len(df) > k:
            idx = np.sort(rng.choice(len(df), size=k, replace=False))
            df = df.iloc[idx].reset_index(drop=True)
        if not df.empty:
            sampled_parts.append(df)

    if not sampled_parts:
        return pd.read_parquet(compatible_paths[0])
    return pd.concat(sampled_parts, ignore_index=True)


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
    mask_path = payload.get("per_allele_passing_path")
    if not mask_path:
        # A resumed Stage 1b can mount a previous run's mask.
        return None
    path = Path(str(mask_path))
    for candidate in (path, Path("/inputs/contexts") / path.name):
        if candidate.is_file():
            raw = json.loads(candidate.read_text(encoding="utf-8"))
            if not isinstance(raw, Mapping) or not all(isinstance(v, list) for v in raw.values()):
                raise ValueError(f"Invalid per-allele prefilter mask at {candidate}")
            return {str(al): set(map(str, peps)) for al, peps in raw.items()}
    raise FileNotFoundError(f"Missing Stage 1b per-allele prefilter mask: {path}")


_DTU_ARCHIVE_PREFIXES: tuple[tuple[str, str], ...] = (
    ("netmhciipan", "netmhciipan"),
    ("netmhcstabpan", "netmhcstabpan"),
    ("netmhccons", "netmhccons"),
    ("netmhcpan", "netmhcpan"),
    ("netchop", "netchop"),
    ("netmhc", "netmhc"),
)
_DTU_HOME_SETENV_RE = re.compile(r"(?m)^([ \t]*setenv[ \t]+(?:NMHOME|NCHOME)[ \t]+)(.+)$")


def _detect_dtu_tool_from_archive(archive_path: Path) -> str | None:
    """Identify a DTU tool name from an archive's filename or top-level tar members (#1034)."""
    candidates: list[str] = [archive_path.name.lower()]
    if tarfile.is_tarfile(archive_path):
        try:
            with tarfile.open(archive_path, "r:*") as tf:
                for idx, member in enumerate(tf):
                    if idx >= 8:
                        break
                    top = member.name.removeprefix("./").split("/")[0].lower()
                    if top:
                        candidates.append(top)
        except (tarfile.TarError, OSError):
            pass
    for text in candidates:
        for prefix, tool_name in _DTU_ARCHIVE_PREFIXES:
            if prefix in text:
                return tool_name
    return None


def _relocate_dtu_launcher_script(script_path: Path) -> None:
    """Rewrite hardcoded DTU ``setenv NMHOME`` / ``NCHOME`` paths inside extracted wrapper scripts (#1034)."""
    try:
        if not script_path.is_file() or script_path.stat().st_size > 1024 * 1024:
            return
        raw = script_path.read_text(encoding="latin-1")
    except OSError:
        return
    if not raw.startswith("#!") or not _DTU_HOME_SETENV_RE.search(raw):
        return
    relocated_home = str(script_path.parent)
    updated = _DTU_HOME_SETENV_RE.sub(lambda m: f'{m.group(1)}"{relocated_home}"', raw)
    if updated != raw:
        try:
            script_path.write_text(updated, encoding="latin-1")
        except OSError:
            pass


_DTU_PLATFORM_DIR_PREFIXES: tuple[str, ...] = ("Linux_", "Darwin_")


def _host_dtu_platform() -> str:
    """Return the DTU platform directory name matching the current host (e.g. ``Linux_x86_64``)."""
    machine_raw = platform.machine().lower()
    machine = {"aarch64": "arm64", "amd64": "x86_64"}.get(machine_raw, platform.machine())
    return f"{platform.system()}_{machine}"


def _detect_dtu_tool_from_dir(root_dir: Path, plat_dirs: Sequence[Path]) -> str | None:
    """Identify which DTU tool lives in *root_dir* from ``data/version``, ``<plat>/bin``, or dir name (#1036)."""
    version_file = root_dir / "data" / "version"
    candidates: list[str] = []
    if version_file.is_file():
        try:
            candidates.append(version_file.read_text(encoding="latin-1", errors="replace").lower())
        except OSError:
            pass
    for pdir in plat_dirs:
        bdir = pdir / "bin"
        if bdir.is_dir():
            for child in sorted(bdir.iterdir()):
                candidates.append(child.name.lower())
    candidates.append(root_dir.name.lower())
    for text in candidates:
        for prefix, tool_name in _DTU_ARCHIVE_PREFIXES:
            if prefix in text:
                return tool_name
    return None


def _ensure_executable(path: Path) -> None:
    try:
        cur_mode = path.stat().st_mode
        if not (cur_mode & stat.S_IXUSR):
            path.chmod(cur_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        pass


def _set_env_if_missing_or_stale(var_name: str, value: str) -> None:
    cur = os.environ.get(var_name, "").strip()
    if not cur or not Path(cur).exists():
        os.environ[var_name] = value


_DTU_CANONICAL_BINARY_PREFIXES: tuple[tuple[str, str], ...] = (
    ("netmhciipan", "netMHCIIpan"),
    ("netmhcstabpan", "netMHCstabpan"),
    ("netmhcpan", "netMHCpan"),
    ("netmhc", "netMHC"),
    ("netchop", "netChop"),
)


def _create_dtu_binary_aliases(bin_dir: Path) -> None:
    """Create canonical lowercase-leading & unversioned symlinks in ``<plat>/bin`` (#1049).

    Repacked DTU tarballs on case-sensitive Linux can contain capitalized
    binaries such as ``Linux_x86_64/bin/NetMHCIIpan-4.3`` without a sibling
    ``netMHCIIpan-4.3`` or ``netMHCIIpan`` wrapper. Adding relative symlinks
    (e.g. ``netMHCIIpan-4.3 -> NetMHCIIpan-4.3`` and
    ``netMHCIIpan -> NetMHCIIpan-4.3``) lets ``mhctools`` discover them via
    ``PATH`` without breaking case-insensitive filesystems (macOS APFS).
    """
    if not bin_dir.is_dir():
        return
    children = sorted(bin_dir.iterdir())
    existing_exact = {c.name for c in children}
    for child in children:
        if not child.is_file():
            continue
        low = child.name.lower()
        if low.endswith((".tar.gz", ".tgz", ".tar", ".zip", ".txt", ".md", ".pdf", ".dat", ".csv", ".tsv", ".py", ".sh", ".so", ".dylib")):
            continue
        for lower_pref, canon_pref in _DTU_CANONICAL_BINARY_PREFIXES:
            if not low.startswith(lower_pref):
                continue
            rest = child.name[len(lower_pref) :]
            if rest and rest[0] not in ("-", "_", ".") and not rest[0].isdigit():
                continue
            aliases = [f"{canon_pref}{rest}", canon_pref]
            for alias in aliases:
                if alias == child.name or alias in existing_exact:
                    continue
                alias_path = bin_dir / alias
                try:
                    alias_path.symlink_to(child.name)
                    existing_exact.add(alias)
                except OSError:
                    pass
            break


def _configure_extracted_dtu_tree(sroot: Path) -> None:
    """Repair ``<plat>/data -> ../data`` symlinks, chmod helper binaries, create case-normalized aliases, and wire DTU env vars (#1036, #1049).

    Handles pre-unpacked or repacked DTU tarballs (such as ``netmhcpan42f_linux.tar.gz``
    or repacked ``NetMHCIIpan-4.3`` archives containing ``Linux_x86_64/bin/NetMHCIIpan-4.3``
    + ``data/version`` without a top-level wrapper) so raw ELF binaries find
    ``$NETMHCpan/data/version``, ``$NETMHCpan/bin/nnalign_gaps_*``, and ``$TMPDIR``.
    """
    if not sroot.is_dir():
        return
    host_plat = _host_dtu_platform()
    dir_candidates = [sroot, *(d for d in sorted(sroot.rglob("*")) if d.is_dir())]
    for root_dir in dir_candidates:
        data_dir = root_dir / "data"
        if not data_dir.is_dir():
            continue
        plat_dirs = [
            d
            for d in sorted(root_dir.iterdir())
            if d.is_dir() and d.name.startswith(_DTU_PLATFORM_DIR_PREFIXES) and (d / "bin").is_dir()
        ]
        if not plat_dirs:
            continue
        for pdir in plat_dirs:
            # Ensure <plat_dir>/data resolves to root_dir/data
            link_path = pdir / "data"
            if link_path.is_symlink() and not link_path.exists():
                try:
                    link_path.unlink()
                except OSError:
                    pass
            if not link_path.exists() and not link_path.is_symlink():
                try:
                    link_path.symlink_to("../data", target_is_directory=True)
                except OSError:
                    pass
            # Ensure raw binaries & helper binaries (nnalign_gaps_*, mhcfsa2psseq, estimate_PCC) are +x
            for child in sorted((pdir / "bin").iterdir()):
                if child.is_file():
                    _ensure_executable(child)
            _create_dtu_binary_aliases(pdir / "bin")

        active_plat = next((d for d in plat_dirs if d.name == host_plat), plat_dirs[0])
        tool = _detect_dtu_tool_from_dir(root_dir, plat_dirs)
        _set_env_if_missing_or_stale("TMPDIR", tempfile.gettempdir())
        _set_env_if_missing_or_stale("NMHOME", str(root_dir))
        if tool == "netmhcpan":
            _set_env_if_missing_or_stale("NETMHCpan", str(active_plat))
        elif tool == "netmhciipan":
            _set_env_if_missing_or_stale("NETMHCIIpan", str(active_plat))
            _set_env_if_missing_or_stale("NetMHCIIpanPLAT", str(active_plat))
        elif tool == "netmhcstabpan":
            _set_env_if_missing_or_stale("NETMHCstabpan", str(active_plat))
        elif tool == "netmhc":
            _set_env_if_missing_or_stale("NETMHC", str(active_plat))
        elif tool == "netchop":
            _set_env_if_missing_or_stale("NETCHOP", str(root_dir))
            _set_env_if_missing_or_stale("NCHOME", str(root_dir))


_ELF_MAGIC = b"\x7fELF"
_MACHO_MAGICS: tuple[bytes, ...] = (
    b"\xcf\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xce",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
)


def _is_compatible_host_executable(path: Path, *, host_system: str | None = None) -> bool:
    """Return ``False`` if *path* is a native binary compiled for a different OS (#1050).

    Shell scripts (``#!``) and unknown files return ``True``; Mach-O binaries
    return ``False`` on Linux and ELF binaries return ``False`` on Darwin.
    """
    sys_name = (host_system or platform.system()).strip().lower()
    try:
        with path.open("rb") as fh:
            head = fh.read(4)
    except OSError:
        return False
    if len(head) < 4:
        return True
    if sys_name == "linux" and head in _MACHO_MAGICS:
        return False
    if sys_name == "darwin" and head == _ELF_MAGIC:
        return False
    return True


def _prepare_worker_tools_env(
    payload: Mapping[str, Any],
    *,
    dtu_mount: Path = Path("/inputs/dtu"),
    host_system: str | None = None,
) -> dict[str, Any]:
    """Unpack/install staged DTU/academic archives under ``/inputs/dtu`` and wire ``PATH`` + cache env vars (#1003, #1034, #1036, #1050)."""
    roots_to_scan: list[Path] = []
    if dtu_mount.exists():
        roots_to_scan.append(dtu_mount)
    if not roots_to_scan:
        return {"extracted_dirs": [], "path_entries": [], "mixmhc2pred_executable": os.environ.get("MIXMHC2PRED_EXECUTABLE")}

    extract_base = Path(tempfile.gettempdir()) / "topiary_worker_tools"
    extract_base.mkdir(parents=True, exist_ok=True)
    extracted_dirs: list[Path] = []
    search_roots: list[Path] = []
    dtu_bin_dirs: list[Path] = []

    def _try_mhctools_dtu_install(archive_path: Path) -> Path | None:
        tool_name = _detect_dtu_tool_from_archive(archive_path)
        if tool_name is None or not tarfile.is_tarfile(archive_path):
            return None
        try:
            dtu_mod = importlib.import_module("mhctools.dtu")
            install_fn = getattr(dtu_mod, "install", None)
            if not callable(install_fn):
                return None
            inst = install_fn(tool_name, archive_path)
            launcher_path = getattr(inst, "path", None)
            if launcher_path:
                bin_dir = Path(str(launcher_path)).parent
                if bin_dir.is_dir():
                    return bin_dir
            inst_path = getattr(inst, "install_path", None)
            if inst_path:
                bin_dir = Path(str(inst_path)) / "bin"
                if bin_dir.is_dir():
                    return bin_dir
        except Exception as exc:
            logger.debug("mhctools.dtu.install(%r, %s) fell back to direct extraction: %s", tool_name, archive_path, exc)
        return None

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

    def _stage_archive(archive_path: Path, label: str) -> None:
        installed_bin = _try_mhctools_dtu_install(archive_path)
        if installed_bin is not None:
            dtu_bin_dirs.append(installed_bin)
            extracted_dirs.append(installed_bin.parent)
            # Do NOT walk installed_bin.parent in search_roots so internal raw
            # Linux_x86_64/bin/* binaries never shadow mhctools' managed launcher (#1036).
            return
        slug = hashlib.sha256(str(archive_path).encode("utf-8")).hexdigest()[:10]
        dest = extract_base / f"{label}_{slug}"
        _safe_extract_archive(archive_path, dest)
        extracted_dirs.append(dest)
        search_roots.append(dest)

    for mount_root in roots_to_scan:
        if mount_root.is_file():
            _stage_archive(mount_root, "tool")
        elif mount_root.is_dir():
            search_roots.append(mount_root)
            for item in sorted(mount_root.rglob("*")):
                if not item.is_file():
                    continue
                low = item.name.lower()
                if low.endswith((".tar.gz", ".tgz", ".tar", ".tar.bz2", ".tar.xz", ".zip")):
                    _stage_archive(item, item.stem)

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

    for bdir in dtu_bin_dirs:
        _add_path_dir(bdir)

    effective_host_sys = (host_system or platform.system()).strip().lower()
    mixmhc2pred_candidates: list[Path] = []

    for sroot in search_roots:
        _configure_extracted_dtu_tree(sroot)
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
                if not _is_compatible_host_executable(cand, host_system=effective_host_sys):
                    continue
                _relocate_dtu_launcher_script(cand)
                _ensure_executable(cand)
                _add_path_dir(cand.parent)
                if low_name in ("mixmhc2pred", "mixmhc2pred_unix"):
                    mixmhc2pred_candidates.append(cand)
                if low_name.startswith("hlapollo") and not os.environ.get("HLAPOLLO_HOME"):
                    os.environ["HLAPOLLO_HOME"] = str(cand.parent)

    # Explicitly select the OS-appropriate MixMHC2pred binary (MixMHC2pred_unix
    # on Linux vs MixMHC2pred on macOS) so mhctools never resolves the macOS
    # Mach-O binary bundled alongside MixMHC2pred_unix in Linux tarballs (#1050).
    if mixmhc2pred_candidates:
        existing_m2 = os.environ.get("MIXMHC2PRED_EXECUTABLE", "").strip()
        if not existing_m2 or not Path(existing_m2).is_file():
            preferred_name = "mixmhc2pred_unix" if effective_host_sys == "linux" else "mixmhc2pred"
            chosen_m2 = next(
                (p for p in mixmhc2pred_candidates if p.name.lower() == preferred_name),
                mixmhc2pred_candidates[0],
            )
            os.environ["MIXMHC2PRED_EXECUTABLE"] = str(chosen_m2)

    if path_entries:
        existing_path = os.environ.get("PATH", "")
        new_entries = [p for p in path_entries if p not in existing_path.split(os.pathsep)]
        if new_entries:
            os.environ["PATH"] = os.pathsep.join([*new_entries, existing_path]) if existing_path else os.pathsep.join(new_entries)
        if not os.environ.get("MHCTOOLS_DTU_CACHE") and search_roots:
            os.environ["MHCTOOLS_DTU_CACHE"] = str(search_roots[0])

    return {
        "extracted_dirs": [str(p) for p in extracted_dirs],
        "path_entries": path_entries,
        "mixmhc2pred_executable": os.environ.get("MIXMHC2PRED_EXECUTABLE"),
    }


def _run_remote_calibration_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Module-level Stage 1a worker executing 10k reference calibration inside a ``runplz`` container."""
    from .planning import _mhctools_filter_supported_alleles

    t0 = time.monotonic()
    _prepare_worker_tools_env(payload)
    out_dir = _resolve_worker_output_dir(payload)
    pred_name = str(payload["predictor"])
    alleles = tuple(payload.get("alleles", ()))
    species = str(payload.get("species", "human"))
    n_peptides = int(payload.get("n_peptides", 10_000))
    seed = int(payload.get("seed", 42))
    raw_allowed = payload.get("allowed_lengths")
    allowed_lengths = (
        tuple(int(x) for x in raw_allowed)
        if isinstance(raw_allowed, Sequence) and not isinstance(raw_allowed, (str, bytes)) and raw_allowed
        else None
    )
    cap = resolve_predictor_capability(pred_name)
    skipped_unsupported_alleles: list[dict[str, str]] = []
    if alleles:
        _, definitive_rej, _ = _mhctools_filter_supported_alleles(cap, alleles)
        if definitive_rej:
            rej_set = {a for a, _ in definitive_rej}
            for rej_al, rej_reason in definitive_rej:
                logger.warning(
                    "Skipping unsupported allele %s for %s during Stage 1a calibration: %s",
                    rej_al,
                    cap.name,
                    rej_reason,
                )
                skipped_unsupported_alleles.append({"allele": rej_al, "reason": rej_reason})
            alleles = tuple(a for a in alleles if a not in rej_set)
    if not alleles:
        return {
            "predictor": pred_name,
            "calibrated_rows": 0,
            "skipped_unsupported_alleles": skipped_unsupported_alleles,
            "elapsed_seconds": round(time.monotonic() - t0, 3),
        }
    contexts_df = _resolve_worker_calibration_contexts_df(
        payload,
        cap,
        n_peptides=n_peptides,
        seed=seed,
    )
    proteins_df = (
        _resolve_worker_proteins_df(payload)
        if contexts_need_flank_reconstruction(contexts_df)
        else None
    )
    try:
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
            n_peptides=n_peptides,
            seed=seed,
            proteins_df=proteins_df,
            allowed_lengths=allowed_lengths,
            class_lengths=payload.get("class_lengths"),
        )
    finally:
        release_predictor_gpu_memory()
    return {
        "predictor": pred_name,
        "calibrated_rows": int(len(ref_df)) if ref_df is not None else 0,
        "skipped_unsupported_alleles": skipped_unsupported_alleles,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
    }


def _run_remote_prefilter_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Module-level Stage 1b worker scoring one prefilter shard inside a ``runplz`` container."""
    return _run_remote_wave_worker(payload)


def _run_remote_haplotype_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Module-level Stage 3b worker executing joint allele-set (haplotype) scoring inside ``runplz`` (#1002)."""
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
        try:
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
        finally:
            release_predictor_gpu_memory()
    return {
        "wave_name": "haplotype",
        "shard_index": int(payload.get("shard_index", 0)),
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "predictors": stats,
    }


def _run_remote_wave_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Module-level Stage 2 worker executed inside a ``runplz`` container for one shard (#1001, #1003)."""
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

    calibration_dirs = (
        Path("/inputs/contexts/calibration"),
        Path(str(payload["archive_dir"])) / "calibration",
    )
    stats: dict[str, Any] = {}
    for pred_name in payload["predictors"]:
        cap = resolve_predictor_capability(pred_name)
        pred_alleles = tuple(al_by_pred.get(pred_name, default_alleles)) if cap.is_allele_dependent else ()
        allowed_lens = lens_by_pred.get(pred_name)
        if allowed_lens is None and payload.get("peptide_length") is not None:
            allowed_lens = (int(payload["peptide_length"]),)
        try:
            _, pred_stats = run_predictor_local(
                cap,
                contexts_df,
                pred_alleles,
                archive_dir=out_dir,
                species=species,
                resume=resume,
                allowed_lengths=allowed_lens,
                class_lengths=payload.get("class_lengths"),
                per_allele_peptides=per_allele_passing if cap.is_allele_dependent else None,
                calibrate_ranks=calibrate_ranks,
                calibration_dirs=calibration_dirs,
                float_precision=float_precision,
                compact_ids=compact_ids,
                return_frame=False,
                proteins_df=proteins_df,
            )
            stats[pred_name] = pred_stats
        finally:
            # Release warm mhctools sidecars (e.g. MHCPrime) and cached GPU weights
            # between sequential predictors so multi-model GPU waves fit on 15 GiB T4s (#1038).
            release_predictor_gpu_memory()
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
