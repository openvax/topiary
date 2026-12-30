"""Standalone, zero-relative-import ``runplz`` remote worker entrypoint (#1001, #1003).

``runplz.bootstrap`` loads ``RUNPLZ_SCRIPT`` via
``importlib.util.spec_from_file_location("_runplz_user_job", script_path)`` and
invokes ``getattr(module, function_name).local(*args, **kwargs)``. Keeping one
distinct module-level worker function per wave profile in this self-contained
file avoids:

1. ``ImportError: attempted relative import with no known parent package`` when
   executed outside the ``topiary.proteome`` package namespace by ``runplz``.
2. Collisions in ``runplz.App.functions[fn.__name__]`` when multiple
   heterogeneous container waves (GPU, CPU, HLApollo, DTU) run on one ``App``.
3. Staging gigabytes of unrelated repository or ``site-packages`` files when
   ``runplz`` sets ``repo_root`` to this module's directory.
"""

from __future__ import annotations

import importlib
from typing import Any


def _calibration_impl(payload: dict[str, Any]) -> dict[str, Any]:
    from topiary.proteome.execution import _run_remote_calibration_worker

    return _run_remote_calibration_worker(payload)


def _prefilter_impl(payload: dict[str, Any]) -> dict[str, Any]:
    from topiary.proteome.execution import _run_remote_prefilter_worker

    return _run_remote_prefilter_worker(payload)


def _wave_impl(payload: dict[str, Any]) -> dict[str, Any]:
    from topiary.proteome.execution import _run_remote_wave_worker

    return _run_remote_wave_worker(payload)


def run_calibration_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one Stage 1a 10k-peptide calibration shard inside a ``runplz`` worker."""
    return _calibration_impl(payload)


def run_prefilter_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one Stage 1b prefilter shard inside a ``runplz`` worker."""
    return _prefilter_impl(payload)


def run_mhcflurry_gpu_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one Stage 2 ``mhcflurry_gpu`` shard inside a ``runplz`` worker."""
    return _wave_impl(payload)


def run_torch_pmhc_gpu_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one Stage 2 ``torch_pmhc_gpu`` shard inside a ``runplz`` worker."""
    return _wave_impl(payload)


def run_proc_cpu_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one Stage 2 ``proc_cpu`` shard inside a ``runplz`` worker."""
    return _wave_impl(payload)


def run_hlapollo_cpu_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one Stage 2 ``hlapollo_cpu`` shard inside a ``runplz`` worker."""
    return _wave_impl(payload)


def run_dtu_cpu_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one Stage 2 ``dtu_cpu`` shard inside a ``runplz`` worker."""
    return _wave_impl(payload)


def run_wave_shard(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one Stage 2 predictor shard for any custom wave profile."""
    return _wave_impl(payload)


if __name__ != "topiary.proteome.cloud_worker":
    try:
        _runplz = importlib.import_module("runplz")

        _default_app = _runplz.App(name="topiary-predict-proteome")
        _default_image = _runplz.Image.from_registry("python:3.12-slim")

        run_calibration_shard = _default_app.function(image=_default_image)(run_calibration_shard)
        run_prefilter_shard = _default_app.function(image=_default_image)(run_prefilter_shard)
        run_mhcflurry_gpu_shard = _default_app.function(image=_default_image)(run_mhcflurry_gpu_shard)
        run_torch_pmhc_gpu_shard = _default_app.function(image=_default_image)(run_torch_pmhc_gpu_shard)
        run_proc_cpu_shard = _default_app.function(image=_default_image)(run_proc_cpu_shard)
        run_hlapollo_cpu_shard = _default_app.function(image=_default_image)(run_hlapollo_cpu_shard)
        run_dtu_cpu_shard = _default_app.function(image=_default_image)(run_dtu_cpu_shard)
        run_wave_shard = _default_app.function(image=_default_image)(run_wave_shard)
    except ImportError:
        # Keep plain callables available when topiary[cloud] / runplz is not installed.
        pass
