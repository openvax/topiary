"""Standalone, zero-relative-import ``runplz`` remote worker entrypoint (#1001, #1003).

``runplz.bootstrap`` loads ``RUNPLZ_SCRIPT`` via
``importlib.util.spec_from_file_location("_runplz_user_job", script_path)`` and
invokes ``getattr(module, function_name).local(*args, **kwargs)``. Keeping one
plain module-level worker function per wave profile in this self-contained file
(each exposing ``.local`` pointing at itself without constructing any
import-time ``runplz.App``) avoids:

1. ``ImportError: attempted relative import with no known parent package`` when
   executed outside the ``topiary.proteome`` package namespace by ``runplz``.
2. Collisions in ``runplz.App.functions[fn.__name__]`` when multiple
   heterogeneous container waves (GPU, CPU, HLApollo, DTU) run on one ``App``.
3. Staging unrelated repository files when ``runplz`` sets ``repo_root`` to
   this module's directory.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

_Fn = TypeVar("_Fn", bound=Callable[..., Any])


def _runplz_entrypoint(fn: _Fn) -> _Fn:
    """Expose ``fn.local`` for ``runplz.bootstrap`` without import-time ``runplz`` side effects."""
    setattr(fn, "local", fn)
    return fn


def _calibration_impl(payload: dict[str, Any]) -> dict[str, Any]:
    from topiary.proteome.cloud_dag import _run_remote_calibration_worker

    return _run_remote_calibration_worker(payload)


def _prefilter_impl(payload: dict[str, Any]) -> dict[str, Any]:
    from topiary.proteome.cloud_dag import _run_remote_prefilter_worker

    return _run_remote_prefilter_worker(payload)


def _wave_impl(payload: dict[str, Any]) -> dict[str, Any]:
    from topiary.proteome.cloud_dag import _run_remote_wave_worker

    return _run_remote_wave_worker(payload)


@_runplz_entrypoint
def run_calibration_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one Stage 1a 10k-peptide calibration shard inside a ``runplz`` worker."""
    return _calibration_impl(payload)


@_runplz_entrypoint
def run_hlapollo_calibration_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one Stage 1a HLApollo CPU/ONNX calibration shard inside a ``runplz`` worker."""
    return _calibration_impl(payload)


@_runplz_entrypoint
def run_prefilter_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one Stage 1b prefilter shard inside a ``runplz`` worker."""
    return _prefilter_impl(payload)


@_runplz_entrypoint
def run_mhcflurry_gpu_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one Stage 2 ``mhcflurry_gpu`` shard inside a ``runplz`` worker."""
    return _wave_impl(payload)


@_runplz_entrypoint
def run_torch_pmhc_gpu_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one Stage 2 ``torch_pmhc_gpu`` shard inside a ``runplz`` worker."""
    return _wave_impl(payload)


@_runplz_entrypoint
def run_esm_pmhc_gpu_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one Stage 2 ``esm_pmhc_gpu`` (heavy ESM2/LLM) shard inside a ``runplz`` worker."""
    return _wave_impl(payload)


@_runplz_entrypoint
def run_proc_cpu_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one Stage 2 ``proc_cpu`` shard inside a ``runplz`` worker."""
    return _wave_impl(payload)


@_runplz_entrypoint
def run_hlapollo_cpu_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one Stage 2 ``hlapollo_cpu`` shard inside a ``runplz`` worker."""
    return _wave_impl(payload)


@_runplz_entrypoint
def run_dtu_cpu_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one Stage 2 ``dtu_cpu`` shard inside a ``runplz`` worker."""
    return _wave_impl(payload)


def _haplotype_impl(payload: dict[str, Any]) -> dict[str, Any]:
    from topiary.proteome.cloud_dag import _run_remote_haplotype_worker

    return _run_remote_haplotype_worker(payload)


@_runplz_entrypoint
def run_haplotype_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one Stage 3b joint allele-set (haplotype) shard inside a ``runplz`` worker."""
    return _haplotype_impl(payload)


@_runplz_entrypoint
def run_wave_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one Stage 2 predictor shard for any custom wave profile."""
    return _wave_impl(payload)
