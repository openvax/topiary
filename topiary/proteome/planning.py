"""Declarative predictor capabilities, presets, license gates, and runplz/hardware planning (#956).

Delegates per-predictor flanking radii, peptide/precursor length bounds,
minimum C-flank lengths, allele dependence, and license tiers to
:func:`mhctools.metadata.predictor_metadata` whenever available
(``mhctools>=4.52.23``), falling back cleanly to identical static records on
older ``mhctools`` installs. Enforces license and DTU binary checks at planning
time so cloud jobs never fail mid-wave.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
import importlib
import logging
import os
from pathlib import Path
import re
import shlex
from typing import Any

import numpy as np
import pandas as pd
from pyensembl import normalize_species_name

from .. import __version__ as TOPIARY_VERSION
from ..alleles import canonical_allele_name
from ..defaults import MODEL_PRESETS, VALID_BACKENDS
from .alleles import AlleleClassification, classify_alleles_for_planning
from .corpus import (
    CANONICAL_AMINO_ACID_SET,
    ProteomeCorpus,
    contexts_need_flank_reconstruction,
    extract_peptide_contexts,
    reconstruct_context_flanks,
)

DEFAULT_CLASS1_LENGTHS: tuple[int, ...] = (8, 9, 10, 11, 12)
logger = logging.getLogger(__name__)
DEFAULT_CLASS2_LENGTHS: tuple[int, ...] = (12, 13, 14, 15, 16, 17, 18, 19, 20, 21)

NONCOMMERCIAL_LICENSE_TIERS: frozenset[str] = frozenset({"academic", "dtu", "unlicensed"})

#: Single-class model presets intended strictly for MHC Class I / processing sweeps (#1027).
CLASS1_ONLY_MODEL_PRESETS: frozenset[str] = frozenset(
    {"fast", "class1-core", "class1-open", "class1-full", "processing-full"}
)

#: Single-class model presets intended strictly for MHC Class II sweeps (#1027).
CLASS2_ONLY_MODEL_PRESETS: frozenset[str] = frozenset(
    {"class2-core", "class2-open", "class2-full"}
)

#: PyTorch CPU-only wheel index used on CPU-only cloud container waves so
#: ``mhctools``'s ``torch>=2`` runtime dependency does not download ~2.5 GB
#: of CUDA/NVIDIA libraries onto CPU VMs (#1023).
PYTORCH_CPU_INDEX_URL: str = "https://download.pytorch.org/whl/cpu"

#: Conflict-free container wave profiles for heterogeneous runplz cloud execution.
#: Runtime packages, Debian dependencies, model download commands, and isolated
#: worker venvs are refined dynamically from ``mhctools.metadata.runtime_requirements()``
#: via :func:`build_wave_container_spec`.
CONTAINER_WAVES: dict[str, dict[str, Any]] = {
    "mhcflurry_gpu": {
        "description": "MHCflurry presentation, affinity, and processing (flanked + no-flank)",
        "base_image": "python:3.12-slim",
        "gpu": "L4",
        "memory_gb": 24,
        "cpu": 4,
        "system_packages": [],
        "pip_packages": ["topiary", "mhctools>=4.55.0", "runplz", "mhcflurry"],
        "setup_commands": ["mhcflurry-downloads fetch models_class1_presentation"],
        "env": {},
    },
    "torch_pmhc_gpu": {
        "description": "PyTorch pMHC/TAP models (MHCPrime, BigMHC, CapHLA, DeepTAP, DeepMHCIIpro, AEGIS, HLAIIPred, Graph-pMHC)",
        "base_image": "python:3.12-slim",
        "gpu": "L4",
        "memory_gb": 24,
        "cpu": 4,
        "system_packages": ["git"],
        "pip_packages": ["topiary", "mhctools>=4.55.0", "runplz", "torch>=2"],
        "setup_commands": [],
        "env": {},
    },
    "esm_pmhc_gpu": {
        "description": "Large protein-language-model / ESM2 pMHC predictors (SPEARMINT)",
        "base_image": "python:3.12-slim",
        "gpu": "L4",
        "memory_gb": 24,
        "cpu": 4,
        "system_packages": ["git"],
        "pip_packages": ["topiary", "mhctools>=4.55.0", "runplz", "torch>=2"],
        "setup_commands": [],
        "env": {"MHCTOOLS_PRECISION": "auto"},
    },
    "proc_cpu": {
        "description": "CPU antigen processing models (Pepsickle, NetCleave, ERAMER, TAPSMM, MEROPS)",
        "base_image": "python:3.12-slim",
        "gpu": None,
        "memory_gb": 16,
        "cpu": 4,
        "system_packages": ["git"],
        "pip_packages": ["topiary", "mhctools>=4.55.0", "runplz"],
        "setup_commands": [],
        "env": {},
    },
    "hlapollo_cpu": {
        "description": "HLApollo single-thread ONNX containers (Python 3.12 host + ONNX runtime libs)",
        "base_image": "python:3.12-slim",
        "gpu": None,
        "memory_gb": 4,
        "cpu": 1,
        "system_packages": ["libatlas-base-dev", "libgomp1"],
        "pip_packages": ["topiary", "mhctools>=4.55.0", "runplz"],
        "setup_commands": [],
        "env": {
            "OMP_NUM_THREADS": "1",
            "ORT_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
        "cwd": None,
    },
    "dtu_cpu": {
        "description": "Licensed DTU / MixMHC binaries (NetMHCpan, NetMHCIIpan, NetMHC, NetMHCstabpan, MixMHCpred, MixMHC2pred)",
        "base_image": "python:3.12-slim",
        "gpu": None,
        "memory_gb": 8,
        "cpu": 2,
        "system_packages": ["tcsh", "gawk", "libgomp1"],
        "pip_packages": ["topiary", "mhctools>=4.55.0", "runplz"],
        "setup_commands": [],
        "env": {},
    },
}


def build_wave_image_install_commands(
    pip_packages: Sequence[str],
    *,
    torch_wheel_index: str | None = None,
) -> tuple[str, ...]:
    """Build fast parallel ``uv`` installation shell commands for one cloud wave (#1023).

    When *torch_wheel_index* is supplied (e.g. :data:`PYTORCH_CPU_INDEX_URL` on
    CPU-only waves), installs CPU-only ``torch>=2`` from that index first and
    passes ``--extra-index-url <torch_wheel_index> --index-strategy unsafe-best-match``
    for the remaining packages in a single container layer so ``mhctools``'s
    ``torch>=2`` dependency resolves to ``torch==2.x+cpu`` (~180 MB) instead of
    downloading ~2.5 GB of CUDA/NVIDIA libraries.

    Parameters
    ----------
    pip_packages : sequence of str
        PEP 508 package requirement strings to install into the container's
        system Python environment.
    torch_wheel_index : str, optional
        Optional PyTorch wheel index URL (such as :data:`PYTORCH_CPU_INDEX_URL`)
        for CPU-only waves. ``None`` uses standard PyPI wheels (CUDA on Linux).

    Returns
    -------
    tuple of str
        Shell command(s) intended for ``runplz.Image.run_commands(...)`` after
        ``uv`` is installed in the image.
    """
    cleaned = [str(p).strip() for p in pip_packages if str(p).strip()]
    if not cleaned:
        return ()
    quoted_pkgs = " ".join(shlex.quote(p) for p in cleaned)
    if torch_wheel_index:
        idx_q = shlex.quote(str(torch_wheel_index).strip())
        # Step 1 pins CPU torch in site-packages; Step 2 installs remaining wave
        # deps from PyPI without upgrading installed torch+cpu (and keeping
        # unsafe-best-match + extra-index-url so PEP 440 +cpu stays preferred).
        return (
            f"uv pip install --system --no-cache --index-url {idx_q} 'torch>=2' "
            f"&& uv pip install --system --no-cache --extra-index-url {idx_q} "
            f"--index-strategy unsafe-best-match {quoted_pkgs}",
        )
    return (f"uv pip install --system --no-cache {quoted_pkgs}",)


def build_wave_container_spec(
    wave_name: str,
    predictors: Sequence[str],
    *,
    accept_noncommercial: bool = False,
    topiary_spec: str | None = None,
) -> dict[str, Any]:
    """Build a runnable ``runplz`` container image specification for one predictor wave (#1003).

    Queries :func:`mhctools.metadata.runtime_requirements` (available in
    ``mhctools>=4.53.1``) for every predictor assigned to *wave_name*, taking
    the union of Debian/Ubuntu ``system_packages``, host ``pip_packages``,
    ``model_download_commands`` (respecting *accept_noncommercial* for
    ``--accept-license`` fetches), ``manual_assets``, and isolated worker
    virtualenvs (for example ``PEPSICKLE_PYTHON``, ``NETCLEAVE_PYTHON``, and
    ``MIXMHCPRED_PYTHON``). Falls back cleanly to :data:`CONTAINER_WAVES` when
    ``mhctools.metadata.runtime_requirements`` is unavailable.

    Parameters
    ----------
    wave_name : str
        Wave profile key in :data:`CONTAINER_WAVES` (e.g. ``"mhcflurry_gpu"``,
        ``"torch_pmhc_gpu"``, ``"proc_cpu"``, ``"hlapollo_cpu"``, ``"dtu_cpu"``).
    predictors : sequence of str
        Predictor names scheduled onto this wave.
    accept_noncommercial : bool, default False
        Whether non-commercial / academic ``--accept-license`` model download
        commands are permitted in container setup.
    topiary_spec : str, optional
        Optional pip requirement string for ``topiary`` (defaults to ``"topiary"``).

    Returns
    -------
    dict
        Keys: ``wave_name``, ``base_image``, ``gpu``, ``memory_gb``, ``cpu``,
        ``system_packages``, ``pip_packages``, ``setup_commands``,
        ``manual_assets``, ``env``, ``cwd``.
    """
    base_cfg = CONTAINER_WAVES.get(wave_name, CONTAINER_WAVES["proc_cpu"])
    sys_pkgs: list[str] = list(base_cfg.get("system_packages", ()))
    pip_pkgs: list[str] = []
    setup_cmds: list[str] = []
    manual_assets: list[str] = []
    env_map: dict[str, str] = dict(base_cfg.get("env", {}))

    def _add_unique(target_list: list[str], items: Iterable[str]) -> None:
        for item in items:
            tok = str(item).strip()
            if tok and tok not in target_list:
                target_list.append(tok)

    _add_unique(pip_pkgs, [topiary_spec or f"topiary>={TOPIARY_VERSION}", "mhctools>=4.55.0", "runplz"])

    rt_fn = None
    try:
        meta_mod = importlib.import_module("mhctools.metadata")
        candidate = getattr(meta_mod, "runtime_requirements", None)
        if callable(candidate):
            rt_fn = candidate
    except (ImportError, AttributeError) as exc:
        logger.debug("mhctools.metadata.runtime_requirements unavailable: %s", exc)
        rt_fn = None

    worker_venvs: dict[str, list[str]] = {}
    resolved_any_rt = False
    for raw_pred in predictors:
        try:
            cap = resolve_predictor_capability(raw_pred)
            lookup_name = cap.program_name or cap.mhctools_name
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            logger.debug("Falling back to raw predictor name %r for runtime lookup: %s", raw_pred, exc)
            lookup_name = str(raw_pred).strip()
        if rt_fn is None:
            continue
        rt = None
        for cand_name in (lookup_name, str(raw_pred).strip()):
            try:
                rt = rt_fn(cand_name)
                break
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                logger.debug("runtime_requirements(%r) lookup missed: %s", cand_name, exc)
                continue
        if rt is None:
            continue
        resolved_any_rt = True
        _add_unique(sys_pkgs, getattr(rt, "system_packages", ()) or ())
        for pkg in getattr(rt, "pip_packages", ()) or ():
            if pkg == "mhctools":
                continue
            _add_unique(pip_pkgs, [pkg])
        for cmd in getattr(rt, "model_download_commands", ()) or ():
            cmd_str = str(cmd).strip()
            if not cmd_str:
                continue
            if "--accept-license" in cmd_str and not accept_noncommercial:
                continue
            _add_unique(setup_cmds, [cmd_str])
        _add_unique(manual_assets, getattr(rt, "manual_assets", ()) or ())

        w_env = str(getattr(rt, "worker_python_env", "") or "").strip()
        w_pkgs = tuple(getattr(rt, "worker_pip_packages", ()) or ())
        if w_env and w_pkgs:
            bucket = worker_venvs.setdefault(w_env, [])
            _add_unique(bucket, w_pkgs)

    if not resolved_any_rt:
        _add_unique(pip_pkgs, base_cfg.get("pip_packages", ()))
        _add_unique(setup_cmds, base_cfg.get("setup_commands", ()))

    # On Debian/Ubuntu slim images, apt-get --no-install-recommends git does not
    # always install root CAs needed by HTTPS git clones (mhctools fetch ...).
    if "git" in sys_pkgs:
        _add_unique(sys_pkgs, ["ca-certificates"])

    wave_gpu = base_cfg.get("gpu")

    # Materialize isolated worker virtualenvs inside the container image so
    # pandas<3 / TensorFlow / legacy Pepsickle packages never conflict with
    # Topiary's numpy>=2 / pandas>=3 host environment. Prefer uv when available
    # on PATH for parallel wheel downloads and fast venv creation (#1023).
    # On CPU-only waves, route PyTorch inside PEPSICKLE_PYTHON to the CPU wheel
    # index so pepsickle does not download ~2.5 GB of CUDA libraries (#1050).
    for w_env, w_pkgs in sorted(worker_venvs.items()):
        venv_slug = re.sub(r"[^a-z0-9]+", "_", w_env.lower()).strip("_")
        venv_dir = f"/opt/topiary-venvs/{venv_slug}"
        quoted_pkgs = " ".join(shlex.quote(p) for p in w_pkgs)
        if wave_gpu is None and w_env == "PEPSICKLE_PYTHON":
            cpu_idx_q = shlex.quote(PYTORCH_CPU_INDEX_URL)
            _add_unique(
                setup_cmds,
                [
                    f"if command -v uv >/dev/null 2>&1; then "
                    f"uv venv {venv_dir} "
                    f"&& uv pip install --python {venv_dir}/bin/python --no-cache --index-url {cpu_idx_q} 'torch>=2' "
                    f"&& uv pip install --python {venv_dir}/bin/python --no-cache --extra-index-url {cpu_idx_q} --index-strategy unsafe-best-match {quoted_pkgs}; "
                    f"else python3 -m venv {venv_dir} "
                    f"&& {venv_dir}/bin/pip install --no-cache-dir --index-url {cpu_idx_q} 'torch>=2' "
                    f"&& {venv_dir}/bin/pip install --no-cache-dir --extra-index-url {cpu_idx_q} {quoted_pkgs}; fi"
                ],
            )
        else:
            _add_unique(
                setup_cmds,
                [
                    f"if command -v uv >/dev/null 2>&1; then "
                    f"uv venv {venv_dir} && uv pip install --python {venv_dir}/bin/python --no-cache {quoted_pkgs}; "
                    f"else python3 -m venv {venv_dir} && {venv_dir}/bin/pip install --no-cache-dir {quoted_pkgs}; fi"
                ],
            )
        env_map[w_env] = f"{venv_dir}/bin/python"

    return {
        "wave_name": wave_name,
        "base_image": str(base_cfg["base_image"]),
        "gpu": wave_gpu,
        "memory_gb": int(base_cfg["memory_gb"]),
        "cpu": int(base_cfg["cpu"]),
        "system_packages": tuple(sys_pkgs),
        "pip_packages": tuple(pip_pkgs),
        "setup_commands": tuple(setup_cmds),
        "manual_assets": tuple(manual_assets),
        "env": env_map,
        "cwd": base_cfg.get("cwd"),
        "torch_wheel_index": PYTORCH_CPU_INDEX_URL if wave_gpu is None else None,
        "package_installer": "uv",
    }

#: Canonical emitted column mapping per predictor across OpenVax archives.
CANONICAL_PREDICTOR_COLUMNS: dict[str, tuple[str, ...]] = {
    "mhcflurry": (
        "mhcflurry_pres",
        "mhcflurry_pres_pr",
        "mhcflurry_ba",
        "mhcflurry_ba_pr",
        "mhcflurry_proc",
    ),
    "mhcflurry-no-flank": (
        "mhcflurry_pres_no_flank",
        "mhcflurry_pres_no_flank_pr",
        "mhcflurry_ba_no_flank",
        "mhcflurry_ba_no_flank_pr",
        "mhcflurry_proc_no_flank",
    ),
    "netmhcpan": ("netmhcpan_el", "netmhcpan_el_pr", "netmhcpan_ba", "netmhcpan_ba_pr"),
    "netmhcpan42": ("netmhcpan_el", "netmhcpan_el_pr", "netmhcpan_ba", "netmhcpan_ba_pr"),
    "netmhcpan42-el": ("netmhcpan_el", "netmhcpan_el_pr"),
    "netmhcpan42-ba": ("netmhcpan_ba", "netmhcpan_ba_pr"),
    "netmhcpan42-no-flank": (
        "netmhcpan_el_no_flank",
        "netmhcpan_el_no_flank_pr",
        "netmhcpan_ba_no_flank",
        "netmhcpan_ba_no_flank_pr",
    ),
    "netmhcpan42-el-no-flank": ("netmhcpan_el_no_flank", "netmhcpan_el_no_flank_pr"),
    "netmhcpan42-ba-no-flank": ("netmhcpan_ba_no_flank", "netmhcpan_ba_no_flank_pr"),
    "netmhcpan41-el": ("netmhcpan_el", "netmhcpan_el_pr"),
    "netmhcpan41-ba": ("netmhcpan_ba", "netmhcpan_ba_pr"),
    "mhcprime": ("mhcprime_score", "mhcprime_pr"),
    "bigmhc-el": ("bigmhc_el", "bigmhc_el_pr"),
    "bigmhc-im": ("bigmhc_im",),
    "caphla-el": ("caphla_el", "caphla_el_pr"),
    "caphla-ba": ("caphla_ba",),
    "hlapollo": ("hlapollo_global_pr", "hlapollo_per_allele_pr", "hlapollo_logit"),
    "pepsickle": (
        "pepsickle_human_cterm",
        "pepsickle_human_nterm_cterm",
        "pepsickle_human_internal_survival",
        "pepsickle_human_cterm_max_internal",
    ),
    "netcleave-i": ("netcleave_i",),
    "deeptap": ("deeptap_k0", "deeptap_max_k0_4"),
    "eramer": ("eramer_prec", "eramer_internal"),
    "human-tapsmm": ("tapsmm_k0", "tapsmm_max_k0_4"),
    "mouse-tapsmm": ("tapsmm_k0", "tapsmm_max_k0_4"),
    "merops": ("merops_ctsl",),
    "netmhciipan43": ("netmhciipan_el", "netmhciipan_el_pr"),
    "netmhciipan43-el": ("netmhciipan_el", "netmhciipan_el_pr"),
    "netmhciipan43-ba": ("netmhciipan_ba", "netmhciipan_ba_pr"),
    "netmhciipan43-no-flank": ("netmhciipan_el_no_flank", "netmhciipan_el_no_flank_pr"),
    "netmhciipan43-el-no-flank": ("netmhciipan_el_no_flank", "netmhciipan_el_no_flank_pr"),
    "netmhciipan43-ba-no-flank": ("netmhciipan_ba_no_flank", "netmhciipan_ba_no_flank_pr"),
    "deepmhciipro-el": ("deepmhciipro_el", "deepmhciipro_el_pr"),
    "deepmhciipro-ba": ("deepmhciipro_ba",),
    "spearmint": ("spearmint_score", "spearmint_pr"),
    "netmhcstabpan": ("netmhcstabpan_score", "netmhcstabpan_pr"),
    "mixmhcpred": ("mixmhcpred_score", "mixmhcpred_pr"),
    "mhcflurry-processing": ("mhcflurry_proc",),
    "netcleave-ii": ("netcleave_ii",),
    "aegis": ("aegis_score", "aegis_pr"),
    "hlaiipred": ("hlaiipred_score", "hlaiipred_pr"),
    "mixmhc2pred": ("mixmhc2pred_score", "mixmhc2pred_pr"),
    "prepibind-ms": ("prepibind_ms_score",),
    "graph-pmhc": ("graph_pmhc_score", "graph_pmhc_pr"),
}

#: Human-readable biological role labels shown in plans, CLI tables, and dashboards.
_BIOLOGICAL_ROLES: dict[str, str] = {
    "mhcflurry": "MHC-I presentation + affinity + processing (15-aa flanks)",
    "mhcflurry-no-flank": "MHC-I presentation + affinity (flank-blind)",
    "mhcflurry-affinity": "MHC-I binding affinity (flank-blind)",
    "mhcflurry-processing": "Antigen processing (15-aa flanks)",
    "mhcprime": "MHC-I presentation (conformer)",
    "bigmhc-el": "MHC-I eluted ligand presentation",
    "bigmhc-im": "MHC-I immunogenicity",
    "caphla-el": "MHC-I & II eluted ligand presentation",
    "caphla-ba": "MHC-I & II binding affinity",
    "hlapollo": "MHC-I presentation (10-aa flanks)",
    "mixmhcpred": "MHC-I presentation",
    "spearmint": "MHC-I complex stability",
    "netmhcpan": "MHC-I presentation & binding affinity",
    "netmhcpan42": "MHC-I presentation & binding affinity (3-aa flanks)",
    "netmhcpan42-el": "MHC-I eluted ligand presentation (3-aa flanks)",
    "netmhcpan42-ba": "MHC-I binding affinity (3-aa flanks)",
    "netmhcpan42-no-flank": "MHC-I presentation & binding affinity (flank-blind)",
    "netmhcpan42-el-no-flank": "MHC-I eluted ligand presentation (flank-blind)",
    "netmhcpan42-ba-no-flank": "MHC-I binding affinity (flank-blind)",
    "netmhcpan41-el": "MHC-I eluted ligand presentation",
    "netmhcpan41-ba": "MHC-I binding affinity",
    "netmhcstabpan": "MHC-I complex stability",
    "netmhciipan": "MHC-II presentation & binding affinity",
    "netmhciipan43": "MHC-II eluted ligand presentation (3-aa flanks)",
    "netmhciipan43-el": "MHC-II eluted ligand presentation (3-aa flanks)",
    "netmhciipan43-ba": "MHC-II binding affinity (3-aa flanks)",
    "netmhciipan43-no-flank": "MHC-II eluted ligand presentation (flank-blind)",
    "netmhciipan43-el-no-flank": "MHC-II eluted ligand presentation (flank-blind)",
    "netmhciipan43-ba-no-flank": "MHC-II binding affinity (flank-blind)",
    "deepmhciipro-el": "MHC-II eluted ligand presentation (3-aa flanks)",
    "deepmhciipro-ba": "MHC-II binding affinity (3-aa flanks)",
    "aegis": "MHC-II eluted ligand presentation",
    "hlaiipred": "MHC-II presentation",
    "mixmhc2pred": "MHC-II presentation (3-aa flanks)",
    "prepibind-ms": "MHC-II presentation (15-mer)",
    "graph-pmhc": "MHC-II presentation (5-aa flanks)",
    "pepsickle": "Proteasome cleavage (4 modes, 8-aa flanks)",
    "netcleave-i": "Proteasome C-terminal cleavage (3-aa C-flank)",
    "netcleave-ii": "Endolysosomal cleavage (3-aa C-flank)",
    "deeptap": "TAP transport (precursors <= 17 aa)",
    "eramer": "ERAP1 N-terminal trimming (precursors <= 16 aa)",
    "human-tapsmm": "TAP transport matrix (human, precursors <= 16 aa)",
    "mouse-tapsmm": "TAP transport matrix (mouse, precursors <= 16 aa)",
    "merops": "Cathepsin L endolysosomal cleavage (4-aa flanks)",
    "random": "Synthetic test predictor",
}

#: Species scope per predictor ("human" = human HLA alleles only; "all" = multi-species).
_SUPPORTED_SPECIES: dict[str, str] = {
    "mhcprime": "human",
    "bigmhc-el": "human",
    "bigmhc-im": "human",
    "hlapollo": "human",
    "mixmhcpred": "human",
    "spearmint": "human",
    "aegis": "human",
    "hlaiipred": "human",
    "mixmhc2pred": "human",
    "prepibind-ms": "human",
    "graph-pmhc": "human",
}

_WARNS_ON_HLA_C: frozenset[str] = frozenset({"netmhcstabpan"})

#: Predictors that support joint sample allele-set (haplotype) presentation scoring
#: in addition to independent per-allele scoring, mapped to max alleles per genotype.
_HAPLOTYPE_MAX_ALLELES: dict[str, int] = {
    "mhcflurry": 6,
    "mhcflurry-no-flank": 6,
    "class1-presentation": 6,
}


@dataclass(frozen=True)
class PanReleaseSpec:
    """Parsed NetMHCpan / NetMHCIIpan versioned release and flank specification.

    Delegates versioned launcher parsing to :func:`mhctools.metadata.pan_release`
    so spellings like ``netMHCpan-4.2c``, ``netmhcpan42f``,
    ``netmhcpan-4.2f-el``, ``netmhcpan_4_2f-ba``, ``NetMHCIIpan43h``, and
    ``netmhciipan43k-static-el`` (plus optional ``-no-flank`` overrides) map
    cleanly onto exact DTU launcher executables and 3-aa flanking rules.
    """

    canonical_name: str
    mhctools_name: str
    program_name: str | None
    family: str
    mode: str | None
    release_version: str | None
    supports_flanks: bool
    no_flank_requested: bool

    @property
    def uses_flanking_sequences(self) -> bool:
        return self.supports_flanks and not self.no_flank_requested


_VALID_PAN_MHCTOOLS_KEYS: frozenset[str] = frozenset({
    "netmhcpan",
    "netmhcpan28",
    "netmhcpan3",
    "netmhcpan4",
    "netmhcpan4-ba",
    "netmhcpan4-el",
    "netmhcpan41",
    "netmhcpan41-ba",
    "netmhcpan41-el",
    "netmhcpan42",
    "netmhcpan42-ba",
    "netmhcpan42-el",
    "netmhcpan-iedb",
    "netmhciipan",
    "netmhciipan3",
    "netmhciipan4",
    "netmhciipan4-ba",
    "netmhciipan4-el",
    "netmhciipan43",
    "netmhciipan43-ba",
    "netmhciipan43-el",
    "netmhciipan-iedb",
})

_NO_FLANK_SUFFIX_RE = re.compile(r"[-_]?no[-_]?flank$", re.IGNORECASE)
_FLANK_N_SUFFIX_RE = re.compile(r"[-_]flank[-_]?(\d+)$", re.IGNORECASE)
_PAN_UNSUPPORTED_42_PATCH_RE = re.compile(r"^4\.2[ab](?:-.*)?$", re.IGNORECASE)
_PAN_42_CONTEXT_RE = re.compile(r"^4\.2(?:[c-z](?:-.*)?)?$", re.IGNORECASE)
_PAN_43_CONTEXT_RE = re.compile(r"^4\.3(?:[a-z](?:-.*)?)?$", re.IGNORECASE)


def parse_flank_variant_spec(name: str) -> tuple[str, int | None]:
    """Parse an optional trailing ``-no-flank`` or ``-flank<N>`` suffix from a predictor name (#1007).

    Returns ``(base_name, flank_override)`` where ``flank_override`` is:

    - ``None`` when no explicit flank suffix is present,
    - ``0`` for ``-no-flank``, ``_no_flank``, ``-noflank``, or ``-flank0``,
    - a positive ``int`` ``N`` for ``-flank<N>`` or ``_flank<N>`` (e.g.
      ``"mhcflurry-flank5"`` -> ``("mhcflurry", 5)``).
    """
    raw = str(name).strip()
    if not raw:
        return raw, None
    nf_match = _NO_FLANK_SUFFIX_RE.search(raw)
    if nf_match is not None:
        base = raw[: nf_match.start()].rstrip("-_")
        if base:
            return base, 0
    fn_match = _FLANK_N_SUFFIX_RE.search(raw)
    if fn_match is not None:
        base = raw[: fn_match.start()].rstrip("-_")
        if base:
            return base, int(fn_match.group(1))
    return raw, None


def _mhctools_pan_release(name: str) -> tuple[str, str | None]:
    """Call ``mhctools.metadata.pan_release`` with a local regex fallback."""
    try:
        meta_mod = importlib.import_module("mhctools.metadata")
        fn = getattr(meta_mod, "pan_release", None)
        if callable(fn):
            key, launcher = fn(name)
            return str(key), (str(launcher) if launcher is not None else None)
    except (ImportError, AttributeError, ValueError, TypeError) as exc:
        logger.debug("mhctools pan_spec lookup fell back to regex parser for %r: %s", name, exc)
    token = re.sub(
        r"^(netmhcpan|netmhciipan)_?4_?([0-9])(?=[a-z])",
        r"\1-4.\2",
        name.lower(),
    )
    match = re.fullmatch(
        r"(netmhcpan|netmhciipan)-([0-9])\.([0-9])([a-z](?:-static)?)?(-ba|-el)?",
        token,
    )
    if not match:
        return name, None
    family, major, minor, build, mode = match.groups("")
    if build and major != "4":
        return name, None
    suffix = major if minor == "0" else major + minor
    if family == "netmhciipan" and suffix in ("31", "32"):
        suffix = "3"
    tool = "netMHCpan" if family == "netmhcpan" else "netMHCIIpan"
    return family + suffix + mode, f"{tool}-{major}.{minor}{build}"


def parse_pan_release_spec(name: str) -> PanReleaseSpec | None:
    """Parse a NetMHCpan or NetMHCIIpan predictor name into a :class:`PanReleaseSpec`.

    Returns ``None`` for non-NetMHCpan/NetMHCIIpan predictors or invalid
    release strings. Preserves exact minor/patch/build launchers (e.g.
    ``netMHCpan-4.2f``, ``netMHCIIpan-4.3k-static``), enforces 3-aa flanking
    support strictly on context-capable releases (NetMHCpan 4.2c+ and
    NetMHCIIpan 4.3a+, excluding 4.2a/4.2b and older versions), and supports
    explicit ``-no-flank`` overrides on flank-capable releases.

    Parameters
    ----------
    name : str
        Predictor name or launcher spelling (e.g. ``"netmhcpan42-el"``,
        ``"netMHCpan-4.2c"``, ``"netmhcpan42f-el"``, ``"netmhcpan_4_2f-ba"``,
        ``"netmhcpan-4.2f-el-no-flank"``, ``"NetMHCIIpan43h"``,
        ``"netmhciipan43k-static-el"``, ``"netmhciipan-3.2"``).

    Returns
    -------
    PanReleaseSpec or None
    """
    raw = str(name).strip()
    if not raw:
        return None
    lower = raw.lower()
    if not (lower.startswith("netmhcpan") or lower.startswith("netmhciipan")):
        return None

    no_flank = False
    base_raw = raw
    nf_match = _NO_FLANK_SUFFIX_RE.search(base_raw)
    if nf_match is not None:
        no_flank = True
        base_raw = base_raw[: nf_match.start()]
        if not base_raw:
            return None

    # Normalize compact/underscore 4.x patch spellings (e.g. netmhcpan42f,
    # netmhcpan_4_2f, NetMHCIIpan43h, netmhciipan43k-static-el) into the
    # hyphenated dotted launcher form accepted by mhctools>=4.52.36 pan_release().
    norm_for_pan = re.sub(r"_iedb$", "-iedb", base_raw, flags=re.IGNORECASE)
    norm_for_pan = re.sub(
        r"_static(?=(?:[-_](?:el|ba))?$)",
        "-static",
        norm_for_pan,
        flags=re.IGNORECASE,
    )
    norm_for_pan = re.sub(r"_(el|ba)$", r"-\1", norm_for_pan, flags=re.IGNORECASE)
    norm_for_pan = re.sub(
        r"^(netmhcpan|netmhciipan)_?4_?([0-9])(?=[a-z])",
        r"\1-4.\2",
        norm_for_pan,
        flags=re.IGNORECASE,
    )

    mhctools_key, launcher = _mhctools_pan_release(norm_for_pan)
    mhctools_key_lower = mhctools_key.lower()
    if mhctools_key_lower not in _VALID_PAN_MHCTOOLS_KEYS:
        return None

    family = "netmhciipan" if mhctools_key_lower.startswith("netmhciipan") else "netmhcpan"
    mode: str | None = None
    if mhctools_key_lower.endswith("-el"):
        mode = "el"
    elif mhctools_key_lower.endswith("-ba"):
        mode = "ba"

    release_version: str | None = None
    if launcher is not None and "-" in launcher:
        release_version = launcher.split("-", 1)[1]
    elif mhctools_key_lower.startswith("netmhcpan42"):
        release_version = "4.2"
    elif mhctools_key_lower.startswith("netmhciipan43"):
        release_version = "4.3"

    is_flank_series = (
        mhctools_key_lower.startswith("netmhcpan42")
        or mhctools_key_lower.startswith("netmhciipan43")
    )
    if no_flank and not is_flank_series:
        return None

    supports_flanks = False
    if family == "netmhcpan" and mhctools_key_lower.startswith("netmhcpan42"):
        if release_version is None or (
            not _PAN_UNSUPPORTED_42_PATCH_RE.match(release_version)
            and bool(_PAN_42_CONTEXT_RE.match(release_version))
        ):
            supports_flanks = True
    elif family == "netmhciipan" and mhctools_key_lower.startswith("netmhciipan43"):
        if release_version is None or bool(_PAN_43_CONTEXT_RE.match(release_version)):
            supports_flanks = True

    if launcher is not None:
        base_canon = launcher.lower() + (f"-{mode}" if mode else "")
    else:
        base_canon = mhctools_key_lower
    canonical_name = f"{base_canon}-no-flank" if no_flank else base_canon

    return PanReleaseSpec(
        canonical_name=canonical_name,
        mhctools_name=mhctools_key_lower,
        program_name=launcher,
        family=family,
        mode=mode,
        release_version=release_version,
        supports_flanks=supports_flanks,
        no_flank_requested=no_flank,
    )


@dataclass(frozen=True)
class PredictorCapability:
    """Declarative capability envelope and wave assignment for one proteome predictor."""

    name: str
    mhctools_name: str
    program_name: str | None = None
    flank_radius_n: int = 0
    flank_radius_c: int = 0
    min_peptide_length: int | None = None
    max_peptide_length: int | None = None
    max_precursor_length: int | None = None
    min_c_flank_length: int = 0
    is_allele_dependent: bool = True
    mhc_class: str = "I"
    license_tier: str = "open"
    wave_profile: str = "proc_cpu"
    requires_calibration: bool = False
    use_flanks: bool = True
    biological_role: str = ""
    supported_species: str = "all"
    warns_on_hla_c: bool = False
    supports_haplotype_mode: bool = False
    max_haplotype_alleles: int | None = None
    throughput_pairs_per_sec_gpu: float | None = None
    throughput_pairs_per_sec_cpu: float = 4_000.0
    cold_start_seconds: float = 30.0
    bytes_per_row_zstd: float = 14.0
    min_vram_gb: float = 0.0

    @property
    def uses_flanking_sequences(self) -> bool:
        return self.use_flanks and (self.flank_radius_n > 0 or self.flank_radius_c > 0)

    @property
    def is_open_source(self) -> bool:
        return self.license_tier in ("builtin", "open")

    @property
    def scales_with_alleles(self) -> bool:
        """Whether runtime scales with number of alleles (False for HLA-independent processing)."""
        return self.is_allele_dependent

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["uses_flanking_sequences"] = self.uses_flanking_sequences
        data["is_open_source"] = self.is_open_source
        data["scales_with_alleles"] = self.scales_with_alleles
        return data


# Fallback static registry aligned 1:1 with mhctools/metadata.py (used when
# mhctools < 4.52.23 or for topiary-specific variant aliases like mhcflurry-no-flank).
_STATIC_CAPABILITIES: dict[str, PredictorCapability] = {
    "mhcflurry": PredictorCapability(
        name="mhcflurry",
        mhctools_name="mhcflurry",
        flank_radius_n=15,
        flank_radius_c=15,
        min_peptide_length=8,
        max_peptide_length=15,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="open",
        wave_profile="mhcflurry_gpu",
    ),
    "mhcflurry-no-flank": PredictorCapability(
        name="mhcflurry-no-flank",
        mhctools_name="mhcflurry",
        flank_radius_n=0,
        flank_radius_c=0,
        min_peptide_length=8,
        max_peptide_length=15,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="open",
        wave_profile="mhcflurry_gpu",
        use_flanks=False,
    ),
    "mhcflurry-affinity": PredictorCapability(
        name="mhcflurry-affinity",
        mhctools_name="mhcflurry-affinity",
        min_peptide_length=8,
        max_peptide_length=15,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="open",
        wave_profile="mhcflurry_gpu",
        use_flanks=False,
    ),
    "mhcprime": PredictorCapability(
        name="mhcprime",
        mhctools_name="mhcprime",
        min_peptide_length=8,
        max_peptide_length=14,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="open",
        wave_profile="torch_pmhc_gpu",
        use_flanks=False,
    ),
    "bigmhc-el": PredictorCapability(
        name="bigmhc-el",
        mhctools_name="bigmhc-el",
        min_peptide_length=8,
        max_peptide_length=15,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="academic",
        wave_profile="torch_pmhc_gpu",
        requires_calibration=True,
        use_flanks=False,
    ),
    "bigmhc-im": PredictorCapability(
        name="bigmhc-im",
        mhctools_name="bigmhc-im",
        min_peptide_length=8,
        max_peptide_length=15,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="academic",
        wave_profile="torch_pmhc_gpu",
        use_flanks=False,
    ),
    "caphla-el": PredictorCapability(
        name="caphla-el",
        mhctools_name="caphla-el",
        min_peptide_length=7,
        max_peptide_length=25,
        is_allele_dependent=True,
        mhc_class="both",
        license_tier="open",
        wave_profile="torch_pmhc_gpu",
        requires_calibration=True,
        use_flanks=False,
    ),
    "caphla-ba": PredictorCapability(
        name="caphla-ba",
        mhctools_name="caphla-ba",
        min_peptide_length=7,
        max_peptide_length=25,
        is_allele_dependent=True,
        mhc_class="both",
        license_tier="open",
        wave_profile="torch_pmhc_gpu",
        use_flanks=False,
    ),
    "hlapollo": PredictorCapability(
        name="hlapollo",
        mhctools_name="hlapollo",
        flank_radius_n=10,
        flank_radius_c=10,
        min_peptide_length=8,
        max_peptide_length=12,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="academic",
        wave_profile="hlapollo_cpu",
        requires_calibration=True,
    ),
    "mixmhcpred": PredictorCapability(
        name="mixmhcpred",
        mhctools_name="mixmhcpred",
        min_peptide_length=8,
        max_peptide_length=14,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="academic",
        wave_profile="dtu_cpu",
        use_flanks=False,
    ),
    "netmhcpan": PredictorCapability(
        name="netmhcpan",
        mhctools_name="netmhcpan",
        min_peptide_length=8,
        max_peptide_length=15,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="dtu",
        wave_profile="dtu_cpu",
        use_flanks=False,
    ),
    "netmhcpan42": PredictorCapability(
        name="netmhcpan42",
        mhctools_name="netmhcpan42",
        flank_radius_n=3,
        flank_radius_c=3,
        min_peptide_length=8,
        max_peptide_length=15,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="dtu",
        wave_profile="dtu_cpu",
        use_flanks=True,
    ),
    "netmhcpan42-el": PredictorCapability(
        name="netmhcpan42-el",
        mhctools_name="netmhcpan42-el",
        flank_radius_n=3,
        flank_radius_c=3,
        min_peptide_length=8,
        max_peptide_length=15,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="dtu",
        wave_profile="dtu_cpu",
        use_flanks=True,
    ),
    "netmhcpan42-ba": PredictorCapability(
        name="netmhcpan42-ba",
        mhctools_name="netmhcpan42-ba",
        flank_radius_n=3,
        flank_radius_c=3,
        min_peptide_length=8,
        max_peptide_length=15,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="dtu",
        wave_profile="dtu_cpu",
        use_flanks=True,
    ),
    "netmhcpan42-no-flank": PredictorCapability(
        name="netmhcpan42-no-flank",
        mhctools_name="netmhcpan42",
        flank_radius_n=0,
        flank_radius_c=0,
        min_peptide_length=8,
        max_peptide_length=15,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="dtu",
        wave_profile="dtu_cpu",
        use_flanks=False,
    ),
    "netmhcpan42-el-no-flank": PredictorCapability(
        name="netmhcpan42-el-no-flank",
        mhctools_name="netmhcpan42-el",
        flank_radius_n=0,
        flank_radius_c=0,
        min_peptide_length=8,
        max_peptide_length=15,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="dtu",
        wave_profile="dtu_cpu",
        use_flanks=False,
    ),
    "netmhcpan42-ba-no-flank": PredictorCapability(
        name="netmhcpan42-ba-no-flank",
        mhctools_name="netmhcpan42-ba",
        flank_radius_n=0,
        flank_radius_c=0,
        min_peptide_length=8,
        max_peptide_length=15,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="dtu",
        wave_profile="dtu_cpu",
        use_flanks=False,
    ),
    "netmhcpan41-el": PredictorCapability(
        name="netmhcpan41-el",
        mhctools_name="netmhcpan41-el",
        min_peptide_length=8,
        max_peptide_length=15,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="dtu",
        wave_profile="dtu_cpu",
        use_flanks=False,
    ),
    "netmhcpan41-ba": PredictorCapability(
        name="netmhcpan41-ba",
        mhctools_name="netmhcpan41-ba",
        min_peptide_length=8,
        max_peptide_length=15,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="dtu",
        wave_profile="dtu_cpu",
        use_flanks=False,
    ),
    "netmhcstabpan": PredictorCapability(
        name="netmhcstabpan",
        mhctools_name="netmhcstabpan",
        min_peptide_length=8,
        max_peptide_length=14,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="dtu",
        wave_profile="dtu_cpu",
        use_flanks=False,
    ),
    "netmhciipan": PredictorCapability(
        name="netmhciipan",
        mhctools_name="netmhciipan",
        min_peptide_length=9,
        max_peptide_length=None,
        is_allele_dependent=True,
        mhc_class="II",
        license_tier="dtu",
        wave_profile="dtu_cpu",
        use_flanks=False,
    ),
    "netmhciipan43": PredictorCapability(
        name="netmhciipan43",
        mhctools_name="netmhciipan43",
        flank_radius_n=3,
        flank_radius_c=3,
        min_peptide_length=9,
        max_peptide_length=None,
        is_allele_dependent=True,
        mhc_class="II",
        license_tier="dtu",
        wave_profile="dtu_cpu",
        use_flanks=True,
    ),
    "netmhciipan43-el": PredictorCapability(
        name="netmhciipan43-el",
        mhctools_name="netmhciipan43-el",
        flank_radius_n=3,
        flank_radius_c=3,
        min_peptide_length=9,
        max_peptide_length=None,
        is_allele_dependent=True,
        mhc_class="II",
        license_tier="dtu",
        wave_profile="dtu_cpu",
        use_flanks=True,
    ),
    "netmhciipan43-ba": PredictorCapability(
        name="netmhciipan43-ba",
        mhctools_name="netmhciipan43-ba",
        flank_radius_n=3,
        flank_radius_c=3,
        min_peptide_length=9,
        max_peptide_length=None,
        is_allele_dependent=True,
        mhc_class="II",
        license_tier="dtu",
        wave_profile="dtu_cpu",
        use_flanks=True,
    ),
    "netmhciipan43-no-flank": PredictorCapability(
        name="netmhciipan43-no-flank",
        mhctools_name="netmhciipan43",
        flank_radius_n=0,
        flank_radius_c=0,
        min_peptide_length=9,
        max_peptide_length=None,
        is_allele_dependent=True,
        mhc_class="II",
        license_tier="dtu",
        wave_profile="dtu_cpu",
        use_flanks=False,
    ),
    "netmhciipan43-el-no-flank": PredictorCapability(
        name="netmhciipan43-el-no-flank",
        mhctools_name="netmhciipan43-el",
        flank_radius_n=0,
        flank_radius_c=0,
        min_peptide_length=9,
        max_peptide_length=None,
        is_allele_dependent=True,
        mhc_class="II",
        license_tier="dtu",
        wave_profile="dtu_cpu",
        use_flanks=False,
    ),
    "netmhciipan43-ba-no-flank": PredictorCapability(
        name="netmhciipan43-ba-no-flank",
        mhctools_name="netmhciipan43-ba",
        flank_radius_n=0,
        flank_radius_c=0,
        min_peptide_length=9,
        max_peptide_length=None,
        is_allele_dependent=True,
        mhc_class="II",
        license_tier="dtu",
        wave_profile="dtu_cpu",
        use_flanks=False,
    ),
    "deepmhciipro-el": PredictorCapability(
        name="deepmhciipro-el",
        mhctools_name="deepmhciipro-el",
        flank_radius_n=3,
        flank_radius_c=3,
        min_peptide_length=9,
        max_peptide_length=21,
        is_allele_dependent=True,
        mhc_class="II",
        license_tier="open",
        wave_profile="torch_pmhc_gpu",
    ),
    "deepmhciipro-ba": PredictorCapability(
        name="deepmhciipro-ba",
        mhctools_name="deepmhciipro-ba",
        flank_radius_n=3,
        flank_radius_c=3,
        min_peptide_length=9,
        max_peptide_length=21,
        is_allele_dependent=True,
        mhc_class="II",
        license_tier="open",
        wave_profile="torch_pmhc_gpu",
    ),
    "spearmint": PredictorCapability(
        name="spearmint",
        mhctools_name="spearmint",
        min_peptide_length=8,
        max_peptide_length=15,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="open",
        wave_profile="esm_pmhc_gpu",
        use_flanks=False,
    ),
    "aegis": PredictorCapability(
        name="aegis",
        mhctools_name="aegis",
        min_peptide_length=9,
        max_peptide_length=33,
        is_allele_dependent=True,
        mhc_class="II",
        license_tier="open",
        wave_profile="torch_pmhc_gpu",
        use_flanks=False,
    ),
    "hlaiipred": PredictorCapability(
        name="hlaiipred",
        mhctools_name="hlaiipred",
        min_peptide_length=8,
        max_peptide_length=30,
        is_allele_dependent=True,
        mhc_class="II",
        license_tier="open",
        wave_profile="torch_pmhc_gpu",
        use_flanks=False,
    ),
    "mixmhc2pred": PredictorCapability(
        name="mixmhc2pred",
        mhctools_name="mixmhc2pred",
        flank_radius_n=3,
        flank_radius_c=3,
        min_peptide_length=12,
        max_peptide_length=21,
        is_allele_dependent=True,
        mhc_class="II",
        license_tier="academic",
        wave_profile="dtu_cpu",
    ),
    "prepibind-ms": PredictorCapability(
        name="prepibind-ms",
        mhctools_name="prepibind-ms",
        min_peptide_length=15,
        max_peptide_length=15,
        is_allele_dependent=True,
        mhc_class="II",
        license_tier="open",
        wave_profile="torch_pmhc_gpu",
        use_flanks=False,
    ),
    "graph-pmhc": PredictorCapability(
        name="graph-pmhc",
        mhctools_name="graph-pmhc",
        flank_radius_n=5,
        flank_radius_c=5,
        min_peptide_length=9,
        max_peptide_length=30,
        is_allele_dependent=True,
        mhc_class="II",
        license_tier="academic",
        wave_profile="torch_pmhc_gpu",
    ),
    "mhcflurry-processing": PredictorCapability(
        name="mhcflurry-processing",
        mhctools_name="mhcflurry-processing",
        flank_radius_n=15,
        flank_radius_c=15,
        min_peptide_length=8,
        max_peptide_length=15,
        is_allele_dependent=False,
        mhc_class="I",
        license_tier="open",
        wave_profile="mhcflurry_gpu",
    ),
    "netcleave-ii": PredictorCapability(
        name="netcleave-ii",
        mhctools_name="netcleave-ii",
        flank_radius_n=0,
        flank_radius_c=3,
        min_peptide_length=8,
        max_peptide_length=None,
        min_c_flank_length=3,
        is_allele_dependent=False,
        mhc_class="II",
        license_tier="unlicensed",
        wave_profile="proc_cpu",
    ),
    "pepsickle": PredictorCapability(
        name="pepsickle",
        mhctools_name="pepsickle",
        flank_radius_n=8,
        flank_radius_c=8,
        min_peptide_length=8,
        max_peptide_length=None,
        min_c_flank_length=3,
        is_allele_dependent=False,
        mhc_class="I",
        license_tier="open",
        wave_profile="proc_cpu",
    ),
    "netcleave-i": PredictorCapability(
        name="netcleave-i",
        mhctools_name="netcleave-i",
        flank_radius_n=0,
        flank_radius_c=3,
        min_peptide_length=8,
        max_peptide_length=None,
        min_c_flank_length=3,
        is_allele_dependent=False,
        mhc_class="I",
        license_tier="unlicensed",
        wave_profile="proc_cpu",
    ),
    "deeptap": PredictorCapability(
        name="deeptap",
        mhctools_name="deeptap",
        flank_radius_n=4,
        flank_radius_c=0,
        min_peptide_length=8,
        max_peptide_length=15,
        max_precursor_length=17,
        is_allele_dependent=False,
        mhc_class="I",
        license_tier="open",
        wave_profile="torch_pmhc_gpu",
    ),
    "eramer": PredictorCapability(
        name="eramer",
        mhctools_name="eramer",
        flank_radius_n=4,
        flank_radius_c=0,
        min_peptide_length=8,
        max_peptide_length=16,
        max_precursor_length=16,
        is_allele_dependent=False,
        mhc_class="I",
        license_tier="open",
        wave_profile="proc_cpu",
    ),
    "human-tapsmm": PredictorCapability(
        name="human-tapsmm",
        mhctools_name="tap-smm-human",
        flank_radius_n=4,
        flank_radius_c=0,
        min_peptide_length=4,
        max_peptide_length=16,
        max_precursor_length=16,
        is_allele_dependent=False,
        mhc_class="I",
        license_tier="builtin",
        wave_profile="proc_cpu",
    ),
    "mouse-tapsmm": PredictorCapability(
        name="mouse-tapsmm",
        mhctools_name="tap-smm-mouse",
        flank_radius_n=4,
        flank_radius_c=0,
        min_peptide_length=4,
        max_peptide_length=16,
        max_precursor_length=16,
        is_allele_dependent=False,
        mhc_class="I",
        license_tier="builtin",
        wave_profile="proc_cpu",
    ),
    "merops": PredictorCapability(
        name="merops",
        mhctools_name="merops",
        flank_radius_n=4,
        flank_radius_c=4,
        min_peptide_length=8,
        max_peptide_length=None,
        min_c_flank_length=4,
        is_allele_dependent=False,
        mhc_class="none",
        license_tier="builtin",
        wave_profile="proc_cpu",
    ),
    "random": PredictorCapability(
        name="random",
        mhctools_name="random",
        min_peptide_length=1,
        max_peptide_length=None,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="builtin",
        wave_profile="proc_cpu",
        use_flanks=False,
    ),
}

_WAVE_BY_NAME_PREFIX: tuple[tuple[str, str], ...] = (
    ("mhcflurry", "mhcflurry_gpu"),
    ("hlapollo", "hlapollo_cpu"),
    ("netmhc", "dtu_cpu"),
    ("mixmhc", "dtu_cpu"),
    ("bigmhc", "torch_pmhc_gpu"),
    ("caphla", "torch_pmhc_gpu"),
    ("mhcprime", "torch_pmhc_gpu"),
    ("spearmint", "esm_pmhc_gpu"),
    ("deeptap", "torch_pmhc_gpu"),
    ("deepmhcii", "torch_pmhc_gpu"),
    ("aegis", "torch_pmhc_gpu"),
    ("hlaiipred", "torch_pmhc_gpu"),
    ("prepibind", "torch_pmhc_gpu"),
    ("graph-pmhc", "torch_pmhc_gpu"),
)

_CALIBRATED_PREDICTORS: frozenset[str] = frozenset({
    "bigmhc-el",
    "bigmhc",
    "caphla-el",
    "caphla",
    "hlapollo",
})


def _decorate_capability(cap: PredictorCapability) -> PredictorCapability:
    from .scheduling import get_throughput_profile

    role = cap.biological_role or _BIOLOGICAL_ROLES.get(
        cap.name,
        _BIOLOGICAL_ROLES.get(
            cap.mhctools_name,
            "Antigen processing (HLA-independent)"
            if not cap.is_allele_dependent
            else f"MHC Class {cap.mhc_class} prediction",
        ),
    )
    sp = (
        cap.supported_species
        if cap.supported_species != "all"
        else _SUPPORTED_SPECIES.get(cap.name, _SUPPORTED_SPECIES.get(cap.mhctools_name, "all"))
    )
    warn_c = cap.warns_on_hla_c or (cap.name in _WARNS_ON_HLA_C or cap.mhctools_name in _WARNS_ON_HLA_C)
    max_hap = cap.max_haplotype_alleles
    if max_hap is None:
        max_hap = _HAPLOTYPE_MAX_ALLELES.get(cap.name, _HAPLOTYPE_MAX_ALLELES.get(cap.mhctools_name))
    supports_hap = cap.supports_haplotype_mode or (max_hap is not None)
    prof = get_throughput_profile(cap.name)
    return replace(
        cap,
        biological_role=role,
        supported_species=sp,
        warns_on_hla_c=warn_c,
        supports_haplotype_mode=supports_hap,
        max_haplotype_alleles=max_hap,
        throughput_pairs_per_sec_gpu=(
            cap.throughput_pairs_per_sec_gpu
            if cap.throughput_pairs_per_sec_gpu is not None
            else prof.throughput_pairs_per_sec_gpu
        ),
        throughput_pairs_per_sec_cpu=prof.throughput_pairs_per_sec_cpu,
        cold_start_seconds=prof.cold_start_seconds,
        bytes_per_row_zstd=prof.bytes_per_row_zstd,
        min_vram_gb=prof.min_vram_gb,
    )


def _wave_for_name(name: str, license_tier: str) -> str:
    lower = name.lower()
    for prefix, wave in _WAVE_BY_NAME_PREFIX:
        if lower.startswith(prefix):
            return wave
    if license_tier == "dtu":
        return "dtu_cpu"
    return "proc_cpu"


def _normalize_predictor_alias(name: str) -> str:
    pan_spec = parse_pan_release_spec(name)
    if pan_spec is not None:
        return pan_spec.canonical_name
    base_raw, flank_override = parse_flank_variant_spec(name)
    if flank_override is not None:
        pan_base = parse_pan_release_spec(base_raw)
        if pan_base is not None:
            if flank_override == 0:
                return f"{pan_base.canonical_name}-no-flank"
            return f"{pan_base.canonical_name}-flank{flank_override}"
    cleaned_base = base_raw.strip().lower().replace("_", "-")
    aliases = {
        "mhcflurry-noflank": "mhcflurry-no-flank",
        "mhcflurry-pres": "mhcflurry",
        "netcleave": "netcleave-i",
        "tapsmm": "human-tapsmm",
        "tap-smm": "human-tapsmm",
        "tap-smm-human": "human-tapsmm",
        "tap-smm-mouse": "mouse-tapsmm",
        "merops-ctsl": "merops",
    }
    norm_base = aliases.get(cleaned_base, cleaned_base)
    if flank_override is None:
        return norm_base
    if flank_override == 0:
        return f"{norm_base}-no-flank"
    return f"{norm_base}-flank{flank_override}"


def _apply_flank_override_to_capability(
    base_cap: PredictorCapability,
    flank_override: int,
    *,
    requested_name: str,
) -> PredictorCapability:
    """Validate and apply an explicit ``-no-flank`` (0) or ``-flank<N>`` override to *base_cap* (#1007)."""
    native_max = max(base_cap.flank_radius_n, base_cap.flank_radius_c)
    if not base_cap.uses_flanking_sequences or native_max <= 0:
        raise ValueError(
            f"Unknown proteome predictor {requested_name!r}: base predictor "
            f"{base_cap.name!r} is flank-blind and does not accept -no-flank or -flank<N> overrides."
        )
    if flank_override == 0:
        if base_cap.min_c_flank_length > 0:
            raise ValueError(
                f"Predictor {requested_name!r} cannot disable flanks: {base_cap.name!r} requires "
                f"at least {base_cap.min_c_flank_length} C-terminal flanking residue(s)."
            )
        role_base = re.sub(r"\s*\([^)]*flank[^)]*\)", "", base_cap.biological_role, flags=re.IGNORECASE).strip()
        new_role = f"{role_base} (flank-blind)" if role_base else f"{base_cap.name} (flank-blind)"
        return _decorate_capability(
            replace(
                base_cap,
                name=f"{base_cap.name}-no-flank",
                flank_radius_n=0,
                flank_radius_c=0,
                use_flanks=False,
                biological_role=new_role,
            )
        )
    if flank_override > native_max:
        raise ValueError(
            f"Requested flank radius {flank_override} for {requested_name!r} exceeds "
            f"{base_cap.name!r}'s native maximum flank radius ({native_max} aa)."
        )
    new_rn = min(base_cap.flank_radius_n, flank_override)
    new_rc = min(base_cap.flank_radius_c, flank_override)
    if base_cap.min_c_flank_length > 0 and new_rc < base_cap.min_c_flank_length:
        raise ValueError(
            f"Requested flank radius {flank_override} for {requested_name!r} is below "
            f"{base_cap.name!r}'s minimum C-terminal flank length ({base_cap.min_c_flank_length} aa)."
        )
    if new_rn == base_cap.flank_radius_n and new_rc == base_cap.flank_radius_c:
        return _decorate_capability(base_cap)
    role_base = re.sub(r"\s*\([^)]*flank[^)]*\)", "", base_cap.biological_role, flags=re.IGNORECASE).strip()
    new_role = (
        f"{role_base} ({flank_override}-aa flanks)"
        if role_base
        else f"{base_cap.name} ({flank_override}-aa flanks)"
    )
    return _decorate_capability(
        replace(
            base_cap,
            name=f"{base_cap.name}-flank{flank_override}",
            flank_radius_n=new_rn,
            flank_radius_c=new_rc,
            use_flanks=True,
            biological_role=new_role,
        )
    )


def _pan_biological_role(spec: PanReleaseSpec) -> str:
    mhc_label = "MHC-II" if spec.family == "netmhciipan" else "MHC-I"
    if spec.mode == "el":
        mode_desc = "eluted ligand presentation"
    elif spec.mode == "ba":
        mode_desc = "binding affinity"
    elif spec.family == "netmhciipan" and spec.mhctools_name in ("netmhciipan4", "netmhciipan43"):
        mode_desc = "eluted ligand presentation"
    elif spec.mhctools_name in ("netmhcpan3", "netmhcpan28", "netmhciipan3"):
        mode_desc = "binding affinity"
    else:
        mode_desc = "presentation & binding affinity"

    qualifiers: list[str] = []
    if spec.program_name:
        qualifiers.append(spec.program_name)
    if spec.uses_flanking_sequences:
        qualifiers.append("3-aa flanks")
    elif spec.no_flank_requested:
        qualifiers.append("flank-blind")
    suffix = f" ({', '.join(qualifiers)})" if qualifiers else ""
    return f"{mhc_label} {mode_desc}{suffix}"


def _capability_from_pan_spec(spec: PanReleaseSpec) -> PredictorCapability:
    min_len: int | None = 9 if spec.family == "netmhciipan" else 8
    max_len: int | None = None if spec.family == "netmhciipan" else 15
    mhc_class = "II" if spec.family == "netmhciipan" else "I"
    license_tier = "dtu"
    flank_n = 0
    flank_c = 0
    try:
        meta_mod = importlib.import_module("mhctools.metadata")
        meta = meta_mod.predictor_metadata(spec.mhctools_name)
        min_len = meta.min_peptide_length
        max_len = meta.max_peptide_length
        mhc_class = meta.mhc_class
        license_tier = meta.license_tier
        flank_n = int(meta.flank_radius_n or 0)
        flank_c = int(meta.flank_radius_c or 0)
    except (ImportError, AttributeError, KeyError, ValueError, TypeError) as exc:
        logger.debug("mhctools metadata lookup missed for %r; using static defaults: %s", spec.mhctools_name, exc)
        static_base = _STATIC_CAPABILITIES.get(spec.mhctools_name)
        if static_base is not None:
            min_len = static_base.min_peptide_length
            max_len = static_base.max_peptide_length
            mhc_class = static_base.mhc_class
            license_tier = static_base.license_tier

    # mhctools 4.52.34+ NetMHCpan42 (4.2c+) and NetMHCIIpan43 (4.3a+) use
    # 3-aa N/C flanking context (mhctools/metadata.py tracked in openvax/mhctools#970).
    if spec.uses_flanking_sequences:
        flank_n = max(3, flank_n)
        flank_c = max(3, flank_c)
        use_flanks = True
    else:
        flank_n = 0
        flank_c = 0
        use_flanks = False

    return _decorate_capability(
        PredictorCapability(
            name=spec.canonical_name,
            mhctools_name=spec.mhctools_name,
            program_name=spec.program_name,
            flank_radius_n=flank_n,
            flank_radius_c=flank_c,
            min_peptide_length=min_len,
            max_peptide_length=max_len,
            is_allele_dependent=True,
            mhc_class=mhc_class,
            license_tier=license_tier,
            wave_profile="dtu_cpu",
            requires_calibration=False,
            use_flanks=use_flanks,
            biological_role=_pan_biological_role(spec),
        )
    )


#: Topiary proteome predictor names whose canonical MHCTools registry key differs (#1004).
_MHCTOOLS_METADATA_KEY_BY_NAME: dict[str, str] = {
    "human-tapsmm": "tap-smm-human",
    "mouse-tapsmm": "tap-smm-mouse",
}


def _resolve_base_string_capability(key: str, *, original_name: str) -> PredictorCapability:
    pan_spec = parse_pan_release_spec(key)
    if pan_spec is not None:
        return _capability_from_pan_spec(pan_spec)

    norm_key = _normalize_predictor_alias(key)
    if norm_key == "mhcflurry-no-flank":
        return _decorate_capability(_STATIC_CAPABILITIES["mhcflurry-no-flank"])
    meta_key = _MHCTOOLS_METADATA_KEY_BY_NAME.get(norm_key, norm_key)
    try:
        meta_mod = importlib.import_module("mhctools.metadata")
        meta = meta_mod.predictor_metadata(meta_key)
        return _decorate_capability(
            PredictorCapability(
                name=norm_key,
                mhctools_name=meta.name,
                flank_radius_n=meta.flank_radius_n,
                flank_radius_c=meta.flank_radius_c,
                min_peptide_length=meta.min_peptide_length,
                max_peptide_length=meta.max_peptide_length,
                max_precursor_length=meta.max_precursor_length,
                min_c_flank_length=meta.min_c_flank_length,
                is_allele_dependent=meta.is_allele_dependent,
                mhc_class=meta.mhc_class,
                license_tier=meta.license_tier,
                wave_profile=_wave_for_name(meta.name, meta.license_tier),
                requires_calibration=meta.name in _CALIBRATED_PREDICTORS,
                use_flanks=meta.uses_flanking_sequences,
            )
        )
    except (ImportError, AttributeError, KeyError, ValueError, TypeError) as exc:
        logger.debug("mhctools.metadata.predictor_metadata(%r) missed; checking static table: %s", meta_key, exc)
    if norm_key in _STATIC_CAPABILITIES:
        return _decorate_capability(_STATIC_CAPABILITIES[norm_key])
    raise ValueError(
        f"Unknown proteome predictor {original_name!r}; "
        f"known predictors: {sorted(_STATIC_CAPABILITIES)}, "
        f"presets: {sorted(MODEL_PRESETS)}."
    )


def resolve_predictor_capability(predictor_or_name: Any) -> PredictorCapability:
    """Resolve declarative :class:`PredictorCapability` for a name, class, or live instance.

    Consults :func:`mhctools.metadata.predictor_metadata`,
    :func:`parse_pan_release_spec`, and :func:`parse_flank_variant_spec` so
    versioned NetMHCpan/NetMHCIIpan releases and generic ``<model>-flank<N>`` /
    ``<model>-no-flank`` variants (for example ``mhcflurry-flank5``,
    ``mhcflurry-no-flank``, ``hlapollo-no-flank``, ``hlapollo-flank5``,
    ``pepsickle-flank4``) resolve to distinct, non-colliding entries (#1007).
    Live predictor instances configured with ``use_flanks=False`` /
    ``use_context=False`` or a narrower flank radius are automatically suffixed
    so they never overwrite the default flanked entry.
    """
    if isinstance(predictor_or_name, PredictorCapability):
        return _decorate_capability(predictor_or_name)

    if isinstance(predictor_or_name, str):
        pan_spec = parse_pan_release_spec(predictor_or_name)
        if pan_spec is not None:
            return _capability_from_pan_spec(pan_spec)

        base_raw, flank_override = parse_flank_variant_spec(predictor_or_name)
        if flank_override is not None:
            if flank_override == 0 and _normalize_predictor_alias(base_raw) == "mhcflurry":
                return _decorate_capability(_STATIC_CAPABILITIES["mhcflurry-no-flank"])
            base_cap = _resolve_base_string_capability(base_raw, original_name=predictor_or_name)
            return _apply_flank_override_to_capability(
                base_cap,
                flank_override,
                requested_name=predictor_or_name,
            )

        return _resolve_base_string_capability(predictor_or_name, original_name=predictor_or_name)

    # Live predictor instance or class
    explicit_cap = getattr(predictor_or_name, "proteome_capability", None)
    if isinstance(explicit_cap, PredictorCapability):
        return _decorate_capability(explicit_cap)

    def _detect_live_haplotype(obj: Any) -> tuple[bool, int | None]:
        if getattr(obj, "supports_haplotype_mode", False):
            return True, getattr(obj, "max_haplotype_alleles", 6)
        ks_fn = getattr(obj, "kind_support", None) or getattr(obj, "class_kind_support", None)
        if callable(ks_fn):
            try:
                ks = ks_fn()
                if isinstance(ks, dict) and any(
                    isinstance(v, dict) and v.get("mhc_dependence") == "haplotype"
                    for v in ks.values()
                ):
                    return True, getattr(obj, "max_haplotype_alleles", 6)
            except (ImportError, AttributeError, ValueError, TypeError) as exc:
                logger.debug("Haplotype-mode detection skipped for %r: %s", obj, exc)
        return False, None

    live_hap, live_max_hap = _detect_live_haplotype(predictor_or_name)

    try:
        meta_mod = importlib.import_module("mhctools.metadata")
        meta = meta_mod.predictor_metadata(predictor_or_name)
        # Retrieve class-level default flank radii so live use_flanks=False or custom
        # flank_length overrides auto-suffix cleanly without colliding with defaults (#1007).
        default_meta = None
        try:
            default_meta = meta_mod.predictor_metadata(meta.name)
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            logger.debug("Default metadata lookup missed for %r: %s", meta.name, exc)
            default_meta = None

        cap_name = _normalize_predictor_alias(meta.name)
        cap_mhctools_name = meta.name
        cap_program_name: str | None = None
        flank_n = int(meta.flank_radius_n or 0)
        flank_c = int(meta.flank_radius_c or 0)
        use_flanks = bool(meta.uses_flanking_sequences)
        bio_role = ""

        # Preserve pinned DTU release launchers (e.g. NetMHCpan42(program_name="netMHCpan-4.2f"))
        # and 3-aa protein flanking context on live NetMHCpan42 / NetMHCIIpan43 instances.
        live_prog = getattr(predictor_or_name, "program_name", None)
        live_pan_spec: PanReleaseSpec | None = None
        if isinstance(live_prog, str) and live_prog.strip():
            prog_base = os.path.basename(live_prog.strip())
            mode_suffix = (
                "-el"
                if meta.name.endswith("-el")
                else ("-ba" if meta.name.endswith("-ba") else "")
            )
            live_pan_spec = parse_pan_release_spec(prog_base + mode_suffix)
            if live_pan_spec is not None and live_pan_spec.program_name is not None:
                default_prog = {
                    "netmhcpan42": "netMHCpan-4.2",
                    "netmhcpan42-el": "netMHCpan-4.2",
                    "netmhcpan42-ba": "netMHCpan-4.2",
                    "netmhcpan41": "netMHCpan-4.1",
                    "netmhcpan41-el": "netMHCpan-4.1",
                    "netmhcpan41-ba": "netMHCpan-4.1",
                    "netmhcpan4": "netMHCpan-4.0",
                    "netmhcpan4-el": "netMHCpan-4.0",
                    "netmhcpan4-ba": "netMHCpan-4.0",
                    "netmhciipan43": "netMHCIIpan-4.3",
                    "netmhciipan43-el": "netMHCIIpan-4.3",
                    "netmhciipan43-ba": "netMHCIIpan-4.3",
                    "netmhciipan4": "netMHCIIpan-4.0",
                    "netmhciipan4-el": "netMHCIIpan-4.0",
                    "netmhciipan4-ba": "netMHCIIpan-4.0",
                    "netmhciipan3": "netMHCIIpan-3.0",
                }.get(meta.name)
                if live_pan_spec.program_name != default_prog:
                    cap_name = live_pan_spec.canonical_name
                    cap_program_name = live_pan_spec.program_name
                    bio_role = _pan_biological_role(live_pan_spec)

        # Reflect live NetMHCpan42 / NetMHCIIpan43 / MHCflurry / DeepMHCIIpro flank settings
        # while honoring explicit use_flanks=False / use_context=False and 4.2a/4.2b patches.
        explicit_no_flank = (
            getattr(predictor_or_name, "use_flanks", None) is False
            or getattr(predictor_or_name, "use_context", None) is False
        )
        if explicit_no_flank:
            flank_n = 0
            flank_c = 0
            use_flanks = False
        elif live_pan_spec is not None and not live_pan_spec.uses_flanking_sequences:
            flank_n = 0
            flank_c = 0
            use_flanks = False
        else:
            live_flank_attr = getattr(predictor_or_name, "flank_length", None)
            if isinstance(live_flank_attr, int) and not isinstance(live_flank_attr, bool) and live_flank_attr > 0:
                if flank_n == 0 and flank_c == 0 and getattr(predictor_or_name, "uses_flanking_sequences", False):
                    flank_n = live_flank_attr
                    flank_c = live_flank_attr
                    use_flanks = True
                elif use_flanks and live_flank_attr < max(flank_n, flank_c):
                    flank_n = min(flank_n, live_flank_attr)
                    flank_c = min(flank_c, live_flank_attr)

        # Auto-suffix live instances whose flanking mode differs from the class default (#1007).
        default_supports_flanks = bool(
            (live_pan_spec.supports_flanks if live_pan_spec is not None else None)
            if live_pan_spec is not None
            else (default_meta.uses_flanking_sequences if default_meta is not None else False)
        )
        default_max_flank = (
            max(int(default_meta.flank_radius_n or 0), int(default_meta.flank_radius_c or 0))
            if default_meta is not None
            else (3 if (live_pan_spec is not None and live_pan_spec.supports_flanks) else 0)
        )
        if default_supports_flanks and (explicit_no_flank or not use_flanks) and not cap_name.endswith("-no-flank"):
            cap_name = f"{cap_name}-no-flank"
        elif (
            default_supports_flanks
            and use_flanks
            and default_max_flank > 0
            and 0 < max(flank_n, flank_c) < default_max_flank
            and not _FLANK_N_SUFFIX_RE.search(cap_name)
        ):
            cap_name = f"{cap_name}-flank{max(flank_n, flank_c)}"

        return _decorate_capability(
            PredictorCapability(
                name=cap_name,
                mhctools_name=cap_mhctools_name,
                program_name=cap_program_name,
                flank_radius_n=flank_n,
                flank_radius_c=flank_c,
                min_peptide_length=meta.min_peptide_length,
                max_peptide_length=meta.max_peptide_length,
                max_precursor_length=meta.max_precursor_length,
                min_c_flank_length=meta.min_c_flank_length,
                is_allele_dependent=meta.is_allele_dependent,
                mhc_class=meta.mhc_class,
                license_tier=meta.license_tier,
                wave_profile=_wave_for_name(meta.name, meta.license_tier),
                requires_calibration=meta.name in _CALIBRATED_PREDICTORS,
                use_flanks=use_flanks,
                biological_role=bio_role,
                supports_haplotype_mode=live_hap,
                max_haplotype_alleles=live_max_hap,
            )
        )
    except (ImportError, AttributeError, KeyError, ValueError, TypeError) as exc:
        logger.debug("Live predictor metadata resolution fell back to class inspection: %s", exc)

    cls = predictor_or_name if isinstance(predictor_or_name, type) else type(predictor_or_name)
    raw_name = str(
        getattr(predictor_or_name, "name", None) or getattr(cls, "__name__", "custom")
    ).strip()
    norm_name = _normalize_predictor_alias(raw_name)
    if norm_name in _STATIC_CAPABILITIES:
        base = _STATIC_CAPABILITIES[norm_name]
        if (
            getattr(predictor_or_name, "use_flanks", True) is False
            or getattr(predictor_or_name, "use_context", True) is False
        ):
            new_name = base.name
            if base.uses_flanking_sequences and not new_name.endswith("-no-flank"):
                new_name = f"{new_name}-no-flank"
            base = replace(
                base,
                name=new_name,
                flank_radius_n=0,
                flank_radius_c=0,
                use_flanks=False,
            )
        else:
            live_flank = getattr(predictor_or_name, "flank_length", None)
            native_max = max(base.flank_radius_n, base.flank_radius_c)
            if (
                isinstance(live_flank, int)
                and not isinstance(live_flank, bool)
                and base.uses_flanking_sequences
                and 0 < live_flank < native_max
            ):
                base = _apply_flank_override_to_capability(base, live_flank, requested_name=raw_name)
        explicit_sp = getattr(predictor_or_name, "supported_species", None)
        if explicit_sp is not None:
            base = replace(base, supported_species=str(explicit_sp))
        if live_hap:
            base = replace(base, supports_haplotype_mode=True, max_haplotype_alleles=live_max_hap)
        return _decorate_capability(base)

    # Custom/stub predictor object
    flank_n = int(getattr(predictor_or_name, "flank_radius_n", 0) or 0)
    flank_c = int(getattr(predictor_or_name, "flank_radius_c", 0) or 0)
    min_len = getattr(predictor_or_name, "min_peptide_length", None)
    max_len = getattr(predictor_or_name, "max_peptide_length", None)
    max_prec = getattr(predictor_or_name, "max_precursor_length", None)
    min_c = int(getattr(predictor_or_name, "min_c_flank_length", 0) or 0)
    is_allele_dep = bool(getattr(predictor_or_name, "is_allele_dependent", True))
    mhc_class = str(getattr(predictor_or_name, "mhc_class", "I"))
    license_tier = str(getattr(predictor_or_name, "license_tier", "open"))
    requires_cal = bool(getattr(predictor_or_name, "requires_calibration", False))
    supported_sp = str(getattr(predictor_or_name, "supported_species", "all") or "all")
    bio_role = str(getattr(predictor_or_name, "biological_role", "") or "")
    return _decorate_capability(
        PredictorCapability(
            name=norm_name,
            mhctools_name=norm_name,
            flank_radius_n=flank_n,
            flank_radius_c=flank_c,
            min_peptide_length=min_len,
            max_peptide_length=max_len,
            max_precursor_length=max_prec,
            min_c_flank_length=min_c,
            is_allele_dependent=is_allele_dep,
            mhc_class=mhc_class,
            license_tier=license_tier,
            wave_profile=_wave_for_name(norm_name, license_tier),
            requires_calibration=requires_cal,
            use_flanks=(flank_n > 0 or flank_c > 0),
            biological_role=bio_role,
            supported_species=supported_sp,
            supports_haplotype_mode=live_hap,
            max_haplotype_alleles=live_max_hap,
        )
    )


def resolve_predictor_list(
    predictors: str | Sequence[Any],
    *,
    species: str = "human",
    accept_noncommercial: bool = False,
    netmhcpan_tarball: str | Path | None = None,
    dtu_tarballs: Sequence[str | Path] | None = None,
    tools_dir: str | Path | None = None,
    dtu_cache: str | Path | None = None,
    require_dtu_staging: bool = False,
    add_predictors: Sequence[Any] | None = None,
    exclude_predictors: Sequence[str] | None = None,
    has_class1_alleles: bool | None = None,
    has_class2_alleles: bool | None = None,
) -> list[tuple[PredictorCapability, Any | None]]:
    """Expand presets/lists, apply add/exclude overrides, adapt species defaults, and check license/DTU gates.

    When a combined preset (``"proteome-open"`` or ``"proteome-full"``) is used
    and allele-class presence is known, predictors whose MHC class has zero
    requested alleles are automatically pruned so e.g. Class II models are not
    run on a Class I-only sweep. Explicit ``add_predictors`` and explicit
    predictor lists are never silently pruned.
    """
    norm_sp = normalize_species_name(species)
    preset_key = predictors.strip().lower() if isinstance(predictors, str) else ""
    is_combined_preset = preset_key in (
        "proteome-open",
        "proteome-full",
    )
    single_class_preset_mhc: str | None = (
        "I"
        if preset_key in CLASS1_ONLY_MODEL_PRESETS
        else ("II" if preset_key in CLASS2_ONLY_MODEL_PRESETS else None)
    )
    items: list[Any] = []
    if isinstance(predictors, str):
        key = predictors.strip().lower()
        if key == "all-installed":
            candidates = list(MODEL_PRESETS["proteome-full"])
            for name in candidates:
                cap = resolve_predictor_capability(name)
                if not accept_noncommercial and not cap.is_open_source:
                    continue
                items.append(name)
        elif key in MODEL_PRESETS:
            items.extend(MODEL_PRESETS[key])
        else:
            for part in predictors.split(","):
                cleaned = part.strip()
                if cleaned:
                    items.append(cleaned)
    else:
        for item in predictors:
            if isinstance(item, str) and item.strip().lower() in MODEL_PRESETS:
                items.extend(MODEL_PRESETS[item.strip().lower()])
            else:
                items.append(item)

    explicit_add_names: set[str] = set()
    if add_predictors:
        for item in add_predictors:
            if isinstance(item, str):
                for part in item.split(","):
                    cleaned = part.strip()
                    if cleaned:
                        items.append(cleaned)
                        explicit_add_names.add(_normalize_predictor_alias(cleaned))
            else:
                items.append(item)
                explicit_add_names.add(resolve_predictor_capability(item).name)

    exclude_set: set[str] = set()
    if exclude_predictors:
        for raw_ex in exclude_predictors:
            for part in str(raw_ex).split(","):
                cleaned = part.strip()
                if cleaned:
                    exclude_set.add(_normalize_predictor_alias(cleaned))

    if not items:
        raise ValueError("predictors cannot be empty.")

    resolved: list[tuple[PredictorCapability, Any | None]] = []
    seen_names: set[str] = set()
    blocked_noncommercial: list[str] = []
    dtu_names: list[str] = []

    for item in items:
        if isinstance(item, str):
            norm_item = _normalize_predictor_alias(item)
            if norm_item == "human-tapsmm" and norm_sp == "mus_musculus":
                norm_item = "mouse-tapsmm"
            if norm_item in exclude_set:
                continue
            cap = resolve_predictor_capability(norm_item)
            live_obj = None
        else:
            cap = resolve_predictor_capability(item)
            if cap.name in exclude_set:
                continue
            live_obj = item

        # Scope dual-class predictors (e.g. CapHLA) expanded from a single-class preset
        # so e.g. --model-preset class1-full on a cell line with Class II alleles does not
        # schedule Class II alleles on 8-12mers (#1027).
        if (
            single_class_preset_mhc is not None
            and cap.name not in explicit_add_names
            and cap.is_allele_dependent
            and cap.mhc_class == "both"
        ):
            cap = replace(cap, mhc_class=single_class_preset_mhc)

        # Auto-prune unused MHC class models only for combined broad presets
        if is_combined_preset and cap.name not in explicit_add_names and cap.is_allele_dependent:
            if cap.mhc_class == "II" and has_class2_alleles is False:
                continue
            if cap.mhc_class == "I" and has_class1_alleles is False:
                continue

        if cap.name in seen_names:
            continue
        seen_names.add(cap.name)
        if not cap.is_open_source and not accept_noncommercial:
            blocked_noncommercial.append(f"{cap.name} ({cap.license_tier})")
        if cap.license_tier == "dtu":
            dtu_names.append(cap.name)
        resolved.append((cap, live_obj))

    if not resolved:
        raise ValueError(
            "No predictors remain after applying exclude_predictors and MHC-class filtering."
        )

    if blocked_noncommercial:
        raise ValueError(
            "Non-commercial / licensed predictor(s) requested without "
            "accept_noncommercial=True (--accept-noncommercial): "
            f"{', '.join(blocked_noncommercial)}. "
            "Use an open-source preset (e.g. 'fast', 'class1-core', 'class1-open') "
            "or explicitly opt in with accept_noncommercial=True."
        )

    if dtu_names and require_dtu_staging:
        from .storage import is_cloud_storage_uri

        def _asset_available(candidate: str | Path | None) -> bool:
            if candidate is None or not str(candidate).strip():
                return False
            if is_cloud_storage_uri(candidate):
                return True
            return Path(candidate).expanduser().exists()

        env_cache = os.environ.get("MHCTOOLS_DTU_CACHE", "").strip()
        staged_candidates: list[str | Path | None] = [
            netmhcpan_tarball,
            tools_dir,
            dtu_cache,
            env_cache or None,
        ]
        if dtu_tarballs:
            staged_candidates.extend(dtu_tarballs)
        if not any(_asset_available(item) for item in staged_candidates):
            raise ValueError(
                f"DTU predictor(s) {dtu_names} require staged Linux binaries for remote "
                "execution: supply tools_dir=... (--tools-dir), dtu_tarballs=... "
                "(--dtu-tarballs), netmhcpan_tarball=... (--netmhcpan-tarball), or set "
                "MHCTOOLS_DTU_CACHE (local paths or gs:// / s3:// / r2:// URIs)."
            )

    return resolved


def detect_local_hardware_summary() -> dict[str, Any]:
    """Read local hardware summary via ``mhctools.hardware.detect_hardware()`` when available."""
    try:
        hw_mod = importlib.import_module("mhctools.hardware")
        return hw_mod.detect_hardware().to_dict()
    except (ImportError, AttributeError, OSError, RuntimeError, ValueError) as exc:
        logger.debug("mhctools.hardware.detect_hardware() unavailable; using CPU fallback: %s", exc)
        return {
            "cpu_count": os.cpu_count() or 1,
            "cuda_devices": [],
            "mps_available": False,
        }


def resolve_execution_backend(
    backend: str = "auto",
    *,
    prefer: Sequence[str] | None = None,
    verify_network: bool = False,
) -> dict[str, Any]:
    """Resolve execution backend via ``runplz`` with local ``mhctools.hardware`` fallback.

    Parameters
    ----------
    backend : str, default "auto"
        Requested backend: ``"auto"``, ``"local"`` (in-process using
        ``mhctools.hardware``), ``"docker"`` (``runplz`` local Docker), or any
        ``runplz`` cloud backend (``"modal"``, ``"brev"``, ``"ssh"``, ``"gcp"``,
        ``"aws"``, ``"slurm"``, ``"colab"``, ``"cloudflare"``).
    prefer : sequence of str, optional
        Ordered backend preference forwarded to ``runplz.resolve_backend()``
        when ``backend="auto"``. Defaults to
        ``("modal", "slurm", "brev", "gcp", "aws", "local")``.
    verify_network : bool, default False
        Whether to ask ``runplz`` to verify cloud provider network reachability.

    Returns
    -------
    dict
        Keys: ``requested_backend``, ``resolved_backend``, ``execution_mode``
        (``"in_process"`` or ``"runplz"``), ``runplz_backend`` (str or None),
        ``runplz_available`` (bool), ``reason`` (str), and ``hardware`` (dict).
    """
    cleaned = str(backend).strip().lower()
    if cleaned not in VALID_BACKENDS:
        raise ValueError(
            f"Unsupported backend {backend!r}; expected one of {VALID_BACKENDS}."
        )
    hardware = detect_local_hardware_summary()

    if cleaned == "local":
        return {
            "requested_backend": "local",
            "resolved_backend": "local",
            "execution_mode": "in_process",
            "runplz_backend": None,
            "runplz_available": _is_runplz_installed(),
            "reason": "Explicit local in-process execution via mhctools.hardware",
            "hardware": hardware,
        }

    runplz_mod = _try_import_runplz()
    if cleaned == "auto":
        if runplz_mod is not None:
            try:
                pref_tuple = tuple(prefer) if prefer is not None else (
                    "modal",
                    "slurm",
                    "brev",
                    "gcp",
                    "aws",
                    "local",
                )
                chosen = runplz_mod.resolve_backend(
                    "auto",
                    prefer=pref_tuple,
                    verify_network=verify_network,
                )
                # Map runplz's "local" (docker) cleanly to "docker" so it stays distinct
                # from in-process local execution.
                resolved_name = "docker" if chosen == "local" else str(chosen)
                return {
                    "requested_backend": "auto",
                    "resolved_backend": resolved_name,
                    "execution_mode": "runplz",
                    "runplz_backend": str(chosen),
                    "runplz_available": True,
                    "reason": f"Selected via runplz.resolve_backend('auto') -> {chosen!r}",
                    "hardware": hardware,
                }
            except RuntimeError as exc:
                return {
                    "requested_backend": "auto",
                    "resolved_backend": "local",
                    "execution_mode": "in_process",
                    "runplz_backend": None,
                    "runplz_available": True,
                    "reason": f"No configured cloud/docker runplz backend ({exc}); falling back to local mhctools.hardware",
                    "hardware": hardware,
                }
        return {
            "requested_backend": "auto",
            "resolved_backend": "local",
            "execution_mode": "in_process",
            "runplz_backend": None,
            "runplz_available": False,
            "reason": "runplz not installed; using local in-process mhctools.hardware execution",
            "hardware": hardware,
        }

    # Explicit remote or docker backend requires runplz
    runplz_name = "local" if cleaned == "docker" else cleaned
    if runplz_mod is None:
        raise ImportError(
            f"Backend {cleaned!r} requires 'runplz' (pip install 'topiary[cloud]' or pip install runplz)."
        )
    validated = runplz_mod.resolve_backend(runplz_name)
    return {
        "requested_backend": cleaned,
        "resolved_backend": cleaned,
        "execution_mode": "runplz",
        "runplz_backend": str(validated),
        "runplz_available": True,
        "reason": f"Explicit runplz backend {validated!r}",
        "hardware": hardware,
    }


def _try_import_runplz() -> Any | None:
    try:
        return importlib.import_module("runplz")
    except ImportError:
        return None


def _is_runplz_installed() -> bool:
    return _try_import_runplz() is not None


def filter_contexts_for_capability(
    contexts_df: pd.DataFrame,
    capability: PredictorCapability,
    *,
    allowed_lengths: Sequence[int] | None = None,
    proteins_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Restrict and deduplicate contexts to one predictor's exact capability envelope.

    Enforces ``min_peptide_length``, ``max_peptide_length``, optional
    class-specific ``allowed_lengths``, and ``min_c_flank_length`` cleanly
    before predictor execution, then deduplicates on ``(peptide,)`` for
    flank-blind models or ``(peptide, n_flank_trimmed, c_flank_trimmed)`` at
    the predictor's exact flank radii so models never run redundant calls or
    crash on out-of-range lengths.

    When *contexts_df* was generated with ``store_flanks=False`` (omitting
    30-aa flank strings) and *capability* requires flanking sequences or a
    minimum C-flank length, pass *proteins_df* so flanks are reconstructed on
    demand at the predictor's exact radii ONLY for length-eligible rows.
    """
    inputs, stats, _ = prepare_predictor_inputs(
        contexts_df, capability, allowed_lengths=allowed_lengths, proteins_df=proteins_df
    )
    return inputs, stats


PROCESSING_FLANK_ALPHABETS = {
    name: "".join(sorted(CANONICAL_AMINO_ACID_SET))
    for name in ("human-tapsmm", "mouse-tapsmm", "eramer", "merops", "netcleave-i", "netcleave-ii")
}
PROCESSING_FLANK_ALPHABETS["deeptap"] = "".join(sorted(CANONICAL_AMINO_ACID_SET)) + "X"
PROCESSING_FLANK_ALPHABETS["pepsickle"] = "ABCDEFGHIJKLMNPQRSTUVWXYZ"


def prepare_predictor_inputs(
    contexts_df: pd.DataFrame,
    capability: PredictorCapability,
    *,
    allowed_lengths: Sequence[int] | None = None,
    proteins_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, int], pd.DataFrame]:
    """Select unique predictor inputs and trace unsupported flanks to their source contexts.

    Parameters
    ----------
    contexts_df : pandas.DataFrame
        Peptides with stored flanks or coordinates. Supply context_id for
        persistent identifiers. Otherwise the input row index identifies a row.
    capability : PredictorCapability
        Model input lengths, flank radii and precursor length ceiling.
    allowed_lengths : sequence of int, optional
        Additional peptide length restriction for this MHC class.
    proteins_df : pandas.DataFrame, optional
        Sequence table for reconstructing omitted flanks.

    Returns
    -------
    inputs, counts, exclusions : tuple
        Deduplicated scoring keys, counts before and after filtering, and one
        record per rejected source context with its ID and affected side.
        Empty inputs return empty tables. Residues outside the model's window
        never cause a rejection. Original sequence keys remain unchanged.
    """
    flanked = capability.uses_flanking_sequences
    keys = ["peptide", "n_flank", "c_flank"] if flanked else ["peptide"]
    stats = {
        "n_input_contexts": len(contexts_df),
        "n_eligible_contexts": 0,
        "n_unique_inputs": 0,
        "n_skipped_length": 0,
        "n_skipped_c_flank": 0,
        "n_skipped_unsupported_flank": 0,
    }
    exclusions = pd.DataFrame(columns=["context_id", "reason"])
    if contexts_df.empty:
        return pd.DataFrame(columns=keys), stats, exclusions
    lengths = (
        contexts_df["peptide_length"]
        if "peptide_length" in contexts_df.columns
        else contexts_df["peptide"].str.len()
    )
    len_mask = pd.Series(True, index=contexts_df.index)
    if allowed_lengths is not None:
        len_mask &= lengths.isin([int(x) for x in allowed_lengths])
    if capability.min_peptide_length is not None:
        len_mask &= lengths >= capability.min_peptide_length
    if capability.max_peptide_length is not None:
        len_mask &= lengths <= capability.max_peptide_length
    stats["n_skipped_length"] = int((~len_mask).sum())
    len_eligible = contexts_df.loc[len_mask]
    if len_eligible.empty:
        return pd.DataFrame(columns=keys), stats, exclusions

    needs_flanks = capability.uses_flanking_sequences or capability.min_c_flank_length > 0
    if needs_flanks and contexts_need_flank_reconstruction(len_eligible):
        if proteins_df is None:
            raise ValueError(
                f"contexts_df omits stored flanking sequences required by {capability.name!r}; "
                "pass proteins_df (from proteins.parquet) so flanks can be reconstructed on demand."
            )
        need_rn = capability.flank_radius_n if capability.uses_flanking_sequences else 0
        need_rc = max(
            capability.flank_radius_c if capability.uses_flanking_sequences else 0,
            capability.min_c_flank_length,
        )
        len_eligible = reconstruct_context_flanks(
            len_eligible,
            proteins_df,
            flank_radius_n=need_rn,
            flank_radius_c=need_rc,
        )

    c_mask = pd.Series(True, index=len_eligible.index)
    if capability.min_c_flank_length > 0:
        c_lens = len_eligible["c_flank"].fillna("").astype(str).str.len()
        c_mask = c_lens >= capability.min_c_flank_length
    stats["n_skipped_c_flank"] = int((~c_mask).sum())
    eligible = len_eligible.loc[c_mask]
    trimmed = eligible[keys].copy()
    if flanked:
        rn, rc = capability.flank_radius_n, capability.flank_radius_c
        trimmed["n_flank"] = trimmed.n_flank.fillna("").str[-rn:] if rn else ""
        trimmed["c_flank"] = trimmed.c_flank.fillna("").str[:rc] if rc else ""

        # mhctools validates the strings passed to each processing model.
        # DeepTAP encodes X. Pepsickle has features for every letter except O.
        model, _ = parse_flank_variant_spec(capability.name)
        alphabet = PROCESSING_FLANK_ALPHABETS.get(model)
        if alphabet is not None:
            pattern = f"[^{alphabet}]"
            bad_n = trimmed.n_flank.str.contains(pattern).to_numpy(dtype=bool, copy=True)
            bad_c = trimmed.c_flank.str.contains(pattern).to_numpy(dtype=bool)
            if capability.max_precursor_length is not None and bad_n.any():
                # Only recheck rare suspect rows. Excess upstream residues
                # are never part of a length-capped TAP or ERAMER precursor.
                limit = capability.max_precursor_length
                suspects = trimmed.loc[bad_n]
                bad_n[bad_n] = [
                    bool(re.search(pattern, flank[-room:])) if room > 0 else False
                    for flank, room in zip(suspects.n_flank, limit - suspects.peptide.str.len(), strict=True)
                ]
            invalid = bad_n | bad_c
            if invalid.any():
                rejected = eligible.loc[invalid]
                ids = rejected["context_id"] if "context_id" in rejected else rejected.index
                exclusions = pd.DataFrame({
                    "context_id": ids.to_numpy(),
                    "reason": np.where(
                        bad_n[invalid] & bad_c[invalid],
                        "unsupported_both_flanks",
                        np.where(bad_n[invalid], "unsupported_n_flank", "unsupported_c_flank"),
                    ),
                })
                stats["n_skipped_unsupported_flank"] = len(exclusions)
                trimmed = trimmed.loc[~invalid]

    dedup = trimmed.drop_duplicates().sort_values(keys, kind="mergesort", ignore_index=True)
    stats["n_eligible_contexts"] = len(trimmed)
    stats["n_unique_inputs"] = len(dedup)
    return dedup, stats, exclusions


def predictor_inputs_by_allele(
    inputs: pd.DataFrame,
    capability: PredictorCapability,
    alleles: Sequence[str],
    *,
    class_lengths: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Route the length union to each allele of a dual-class predictor.

    Parameters
    ----------
    inputs : pandas.DataFrame
        Unique scoring keys returned by :func:`prepare_predictor_inputs`.
    capability : PredictorCapability
        Single-class inputs already have the relevant length restriction.
    alleles : sequence of str
        Compatible allele names in the run.
    class_lengths : mapping, optional
        Peptide lengths keyed by MHC class ("I" and "II"). If omitted,
        every allele receives all supplied inputs.

    Returns
    -------
    dict of str to pandas.DataFrame
        Read-only by convention. Alleles in the same class share one frame,
        so the input table is split at most once per class.
    """
    if capability.mhc_class != "both" or not class_lengths:
        return dict.fromkeys(alleles, inputs)
    lengths = inputs["peptide"].str.len()
    by_class = {}
    routed = {}
    classes = {a.allele: a.mhc_class for a in classify_alleles_for_planning(alleles)}
    for allele in alleles:
        cls = classes[canonical_allele_name(allele)]
        if cls is None or cls not in class_lengths:
            raise ValueError(f"Missing MHC class lengths for {allele!r}")
        if cls not in by_class:
            mask = lengths.isin(class_lengths[cls])
            by_class[cls] = inputs if mask.all() else inputs.loc[mask].reset_index(drop=True)
        routed[allele] = by_class[cls]
    return routed


def estimate_proteome_context_counts(
    corpus: ProteomeCorpus,
    capabilities: Sequence[PredictorCapability],
    *,
    lengths: Sequence[int],
    class1_lengths: Sequence[int],
    class2_lengths: Sequence[int],
    flank_length: int = 15,
    always_include_peptides: Iterable[str] | None = None,
    sample_genes: int = 80,
) -> tuple[dict[str, Any], dict[str, dict[str, int]], int, int]:
    """Estimate proteome peptide, context, and per-predictor input counts without full extraction (#1020).

    Computes exact total raw peptide window counts and exact minimum-C-flank
    truncation counts across every deduplicated protein length in ``O(N_seqs)``
    NumPy arithmetic, then draws a deterministic gene-stratified midpoint sample
    (keeping all splice isoforms of each sampled gene so within-gene alternative
    splicing redundancy is preserved accurately) and measures exact unique
    peptide and per-flank-geometry deduplication ratios on up to three anchor
    lengths (interpolating smoothly across intermediate lengths). Runs in ~0.5 s
    and <20 MB RAM on full human Ensembl proteomes (~222k proteins, 14–24
    predictors), avoiding multi-minute full extraction during ``--dry-run`` and
    ``--max-cost-usd`` checks.

    Parameters
    ----------
    corpus : ProteomeCorpus
        Resolved proteome corpus.
    capabilities : sequence of PredictorCapability
        Active predictors in the execution plan.
    lengths : sequence of int
        All requested peptide lengths across MHC classes.
    class1_lengths, class2_lengths : sequence of int
        Class I and Class II length subsets.
    flank_length : int, default 15
        Resolved maximum N/C flank radius.
    always_include_peptides : iterable of str, optional
        Extra peptides forced to survive prefiltering.
    sample_genes : int, default 80
        Number of genes (all isoforms retained per gene) sampled at midpoint
        quantiles of total gene amino-acid length. Falls back to length-stratified
        sequence sampling when ``gene_id`` is absent.

    Returns
    -------
    extraction_stats : dict
        Summary matching :func:`extract_peptide_contexts` with
        ``estimated=True`` and ``estimation_sample_sequences``.
    per_pred_counts : dict[str, dict[str, int]]
        Per-predictor ``n_input_contexts``, ``n_eligible_contexts``,
        ``n_unique_inputs``, ``n_skipped_length``, and ``n_skipped_c_flank``.
    n_c1_contexts : int
        Estimated distinct contexts in *class1_lengths*.
    n_c2_contexts : int
        Estimated distinct contexts in *class2_lengths*.
    """

    all_lens = tuple(sorted({int(x) for x in lengths}))
    c1_set = {int(x) for x in class1_lengths}
    c2_set = {int(x) for x in class2_lengths}
    unique_seqs = corpus.unique_sequences

    if unique_seqs.empty:
        _, overlay_ctx, overlay_stats = extract_peptide_contexts(
            corpus,
            lengths=all_lens,
            flank_length=flank_length,
            always_include_peptides=always_include_peptides,
            include_occurrences=False,
            include_flanks=False,
        )
        per_pred_empty: dict[str, dict[str, int]] = {}
        for cap in capabilities:
            cap_lens = allowed_lengths_for_capability(
                cap,
                class1_lengths=class1_lengths,
                class2_lengths=class2_lengths,
                all_lengths=all_lens,
            )
            _, pstats = filter_contexts_for_capability(
                overlay_ctx,
                cap,
                allowed_lengths=cap_lens,
                proteins_df=corpus.proteins_df,
            )
            per_pred_empty[cap.name] = pstats
        len_s = (
            overlay_ctx["peptide_length"]
            if (not overlay_ctx.empty and "peptide_length" in overlay_ctx.columns)
            else pd.Series(dtype="int64")
        )
        n_c1 = int(len_s.isin(c1_set).sum()) if (not len_s.empty and c1_set) else int(len(overlay_ctx))
        n_c2 = int(len_s.isin(c2_set).sum()) if (not len_s.empty and c2_set) else 0
        overlay_stats["estimated"] = False
        return overlay_stats, per_pred_empty, n_c1, n_c2

    # 1. Exact O(N_seqs) raw window counts per length across all unique sequences
    seq_lens = unique_seqs["protein_length"].to_numpy(dtype="int64")
    full_windows_by_len: dict[int, int] = {
        L: int(np.maximum(seq_lens - L + 1, 0).sum()) for L in all_lens
    }
    full_total_windows = sum(full_windows_by_len.values())

    # 2. Deterministic gene-stratified midpoint sample (captures all splice
    # isoforms per sampled gene while avoiding single-gene endpoint outliers like TTN).
    prots = corpus.proteins_df
    gene_ids_clean = (
        prots["gene_id"].fillna("").astype(str).str.strip()
        if "gene_id" in prots.columns
        else pd.Series("", index=prots.index)
    )
    has_genes = bool((gene_ids_clean != "").any())
    if has_genes:
        gene_frame = (
            pd.DataFrame({
                "gene_id": gene_ids_clean,
                "seq_id": prots["seq_id"],
                "protein_length": prots["protein_length"],
            })
            .loc[lambda d: d["gene_id"] != ""]
            .drop_duplicates(subset=["gene_id", "seq_id"])
            .groupby("gene_id", sort=False)["protein_length"]
            .sum()
            .reset_index()
            .sort_values(["protein_length", "gene_id"], kind="mergesort")
            .reset_index(drop=True)
        )
        n_genes = len(gene_frame)
        k_genes = max(1, min(int(sample_genes), n_genes))
        q_idx = np.unique(((np.arange(k_genes) + 0.5) * n_genes / k_genes).astype("int64"))
        chosen_genes = set(gene_frame.iloc[q_idx]["gene_id"].tolist())
        sample_seq_ids = set(
            prots.loc[gene_ids_clean.isin(chosen_genes), "seq_id"].drop_duplicates().tolist()
        )
        sample_u = unique_seqs.loc[unique_seqs["seq_id"].isin(sample_seq_ids)]
    else:
        n_seqs = len(unique_seqs)
        k_seqs = max(1, min(200, n_seqs))
        sorted_u = unique_seqs.sort_values(["protein_length", "seq_id"], kind="mergesort")
        q_idx = np.unique(((np.arange(k_seqs) + 0.5) * n_seqs / k_seqs).astype("int64"))
        sample_u = sorted_u.iloc[q_idx]

    sample_seq_list: list[str] = sample_u["sequence"].tolist()
    sample_seq_lens = sample_u["protein_length"].to_numpy(dtype="int64")
    n_sample_seqs = len(sample_seq_list)

    # Measure ratios on up to 3 anchor lengths (min, mid, max) and interpolate smoothly
    if len(all_lens) <= 3:
        anchor_lens = all_lens
    else:
        anchor_lens = tuple(dict.fromkeys((all_lens[0], all_lens[len(all_lens) // 2], all_lens[-1])))

    # Deduplicate distinct flank geometries across all active predictors (~3-5 total)
    flank_geoms: set[tuple[int, int]] = {(0, 0), (int(flank_length), int(flank_length))}
    for cap in capabilities:
        if cap.uses_flanking_sequences:
            flank_geoms.add((int(cap.flank_radius_n), int(cap.flank_radius_c)))
    geom_list = sorted(flank_geoms)

    # Single-pass fast set-based ratio measurement over the ~500 sampled sequences
    nonstd_frac_anchor: dict[int, float] = {}
    geom_ratio_anchor: dict[tuple[int, int], dict[int, float]] = {g: {} for g in geom_list}

    for L in anchor_lens:
        sw = int(np.maximum(sample_seq_lens - L + 1, 0).sum())
        if sw <= 0:
            nonstd_frac_anchor[L] = 0.0
            for g in geom_list:
                geom_ratio_anchor[g][L] = 0.0
            continue
        seen_by_geom: dict[tuple[int, int], set[Any]] = {g: set() for g in geom_list}
        n_nonstd = 0
        for seq in sample_seq_list:
            slen = len(seq)
            if slen < L:
                continue
            # Precompute non-canonical mask once per sequence if any non-standard char exists
            noncanon_idx = (
                None
                if set(seq).issubset(CANONICAL_AMINO_ACID_SET)
                else [i for i, ch in enumerate(seq) if ch not in CANONICAL_AMINO_ACID_SET]
            )
            bad_ptr = 0
            n_bad = len(noncanon_idx) if noncanon_idx is not None else 0
            for start in range(slen - L + 1):
                end = start + L
                if noncanon_idx is not None:
                    while bad_ptr < n_bad and noncanon_idx[bad_ptr] < start:
                        bad_ptr += 1
                    if bad_ptr < n_bad and noncanon_idx[bad_ptr] < end:
                        n_nonstd += 1
                        continue
                pep = seq[start:end]
                for rn, rc in geom_list:
                    if rn == 0 and rc == 0:
                        seen_by_geom[(0, 0)].add(pep)
                    else:
                        nf = seq[max(0, start - rn) : start] if rn > 0 else ""
                        cf = seq[end : min(slen, end + rc)] if rc > 0 else ""
                        seen_by_geom[(rn, rc)].add((pep, nf, cf))
        nonstd_frac_anchor[L] = n_nonstd / float(sw)
        for g in geom_list:
            geom_ratio_anchor[g][L] = len(seen_by_geom[g]) / float(sw)

    def _interp_anchor(anchor_map: Mapping[int, float], L: int) -> float:
        if L in anchor_map:
            return float(anchor_map[L])
        xs = np.array(anchor_lens, dtype="float64")
        ys = np.array([anchor_map[a] for a in anchor_lens], dtype="float64")
        return float(np.interp(float(L), xs, ys))

    full_flank_geom = (int(flank_length), int(flank_length))
    est_ctx_by_len: dict[int, int] = {}
    est_pep_by_len: dict[int, int] = {}
    est_nonstd_total = 0
    for L in all_lens:
        fw = full_windows_by_len[L]
        if fw <= 0:
            est_ctx_by_len[L] = 0
            est_pep_by_len[L] = 0
            continue
        est_pep_by_len[L] = int(round(fw * _interp_anchor(geom_ratio_anchor[(0, 0)], L)))
        est_ctx_by_len[L] = int(round(fw * _interp_anchor(geom_ratio_anchor[full_flank_geom], L)))
        est_nonstd_total += int(round(fw * _interp_anchor(nonstd_frac_anchor, L)))

    # Additive somatic / custom overlays are typically small -> extract exact counts
    overlay_ctx_by_len: dict[int, int] = {L: 0 for L in all_lens}
    overlay_pep_by_len: dict[int, int] = {L: 0 for L in all_lens}
    n_overlay_occ = 0
    n_overlay_mut = 0
    n_overlay_nonstd = 0
    n_overlay_always = 0
    if corpus.extra_peptides_df is not None or corpus.extra_fragments:
        overlay_only = ProteomeCorpus(
            proteins_df=corpus.proteins_df.iloc[0:0].copy(),
            extra_peptides_df=corpus.extra_peptides_df,
            extra_fragments=corpus.extra_fragments,
            provenance=dict(corpus.provenance),
        )
        _, overlay_ctx, ostats = extract_peptide_contexts(
            overlay_only,
            lengths=all_lens,
            flank_length=flank_length,
            always_include_peptides=always_include_peptides,
            include_occurrences=False,
            include_flanks=False,
        )
        n_overlay_occ = int(ostats.get("n_occurrences", 0))
        n_overlay_mut = int(ostats.get("n_mutant_contexts", 0))
        n_overlay_nonstd = int(ostats.get("n_nonstandard_skipped", 0))
        n_overlay_always = int(ostats.get("n_always_include_matched", 0))
        if not overlay_ctx.empty:
            vc_o = overlay_ctx["peptide_length"].value_counts()
            vp_o = overlay_ctx.groupby("peptide_length", sort=False)["peptide"].nunique()
            for L in all_lens:
                overlay_ctx_by_len[L] = int(vc_o.get(L, 0))
                overlay_pep_by_len[L] = int(vp_o.get(L, 0))

    total_est_ctx = sum(est_ctx_by_len.values()) + sum(overlay_ctx_by_len.values())
    total_est_pep = sum(est_pep_by_len.values()) + sum(overlay_pep_by_len.values())
    est_occ = max(0, full_total_windows - est_nonstd_total) + n_overlay_occ

    # Scale per-predictor stats directly from cached flank-geometry ratios + exact C-flank truncation
    per_pred_counts: dict[str, dict[str, int]] = {}
    for cap in capabilities:
        cap_allowed = allowed_lengths_for_capability(
            cap,
            class1_lengths=class1_lengths,
            class2_lengths=class2_lengths,
            all_lengths=all_lens,
        )
        cap_len_set = {int(x) for x in cap_allowed}
        if cap.min_peptide_length is not None:
            cap_len_set = {L for L in cap_len_set if L >= cap.min_peptide_length}
        if cap.max_peptide_length is not None:
            cap_len_set = {L for L in cap_len_set if L <= cap.max_peptide_length}

        len_elig_full = sum(est_ctx_by_len[L] + overlay_ctx_by_len[L] for L in cap_len_set)
        n_skipped_len = max(0, total_est_ctx - len_elig_full)

        if cap.min_c_flank_length > 0 and len_elig_full > 0:
            c_req = int(cap.min_c_flank_length)
            raw_elig_win = sum(full_windows_by_len[L] for L in cap_len_set)
            raw_trunc_win = sum(
                int(np.minimum(np.maximum(seq_lens - L + 1, 0), c_req).sum())
                for L in cap_len_set
            )
            trunc_frac = raw_trunc_win / float(raw_elig_win) if raw_elig_win > 0 else 0.0
            n_skipped_c = min(len_elig_full, int(round(len_elig_full * trunc_frac)))
        else:
            trunc_frac = 0.0
            n_skipped_c = 0

        n_elig_full = max(0, len_elig_full - n_skipped_c)
        cap_geom = (
            (int(cap.flank_radius_n), int(cap.flank_radius_c))
            if cap.uses_flanking_sequences
            else (0, 0)
        )
        n_uniq_full = sum(
            int(round(full_windows_by_len[L] * _interp_anchor(geom_ratio_anchor[cap_geom], L)))
            + overlay_ctx_by_len[L]
            for L in cap_len_set
        )
        if trunc_frac > 0.0:
            n_uniq_full = int(round(n_uniq_full * (1.0 - trunc_frac)))
        n_uniq_full = min(n_elig_full, max(0, n_uniq_full))

        per_pred_counts[cap.name] = {
            "n_input_contexts": total_est_ctx,
            "n_eligible_contexts": n_elig_full,
            "n_unique_inputs": n_uniq_full,
            "n_skipped_length": n_skipped_len,
            "n_skipped_c_flank": n_skipped_c,
        }

    n_c1_ctx = (
        sum(est_ctx_by_len.get(L, 0) + overlay_ctx_by_len.get(L, 0) for L in c1_set)
        if c1_set
        else total_est_ctx
    )
    n_c2_ctx = (
        sum(est_ctx_by_len.get(L, 0) + overlay_ctx_by_len.get(L, 0) for L in c2_set)
        if c2_set
        else 0
    )

    extraction_stats = {
        "lengths": list(all_lens),
        "flank_length": int(flank_length),
        "n_occurrences": est_occ,
        "n_unique_contexts": total_est_ctx,
        "n_unique_peptides": total_est_pep,
        "n_mutant_contexts": n_overlay_mut,
        "n_nonstandard_skipped": est_nonstd_total + n_overlay_nonstd,
        "n_always_include_matched": n_overlay_always,
        "estimated": True,
        "estimation_sample_sequences": int(n_sample_seqs),
    }
    return extraction_stats, per_pred_counts, n_c1_ctx, n_c2_ctx


def _estimate_per_predictor_stats_from_large_contexts(
    contexts_df: pd.DataFrame,
    capabilities: Sequence[PredictorCapability],
    *,
    class1_lengths: Sequence[int],
    class2_lengths: Sequence[int],
    all_lengths: Sequence[int],
    proteins_df: pd.DataFrame | None = None,
    sample_rows: int = 50_000,
) -> dict[str, dict[str, int]]:
    """Compute per-predictor planning counts on large materialized context frames without 24 full-table scans."""
    n_total = int(len(contexts_df))
    len_series = (
        contexts_df["peptide_length"]
        if "peptide_length" in contexts_df.columns
        else contexts_df["peptide"].str.len()
    )
    vc = len_series.value_counts()
    len_counts: dict[int, int] = {
        int(k): int(v)
        for k, v in zip(
            vc.index.to_numpy(dtype="int64"),
            vc.to_numpy(dtype="int64"),
            strict=True,
        )
    }

    k = min(int(sample_rows), n_total)
    sample_idx = np.linspace(0, n_total - 1, k, dtype="int64")
    sample_df = contexts_df.iloc[sample_idx].reset_index(drop=True)

    out: dict[str, dict[str, int]] = {}
    for cap in capabilities:
        cap_allowed = allowed_lengths_for_capability(
            cap,
            class1_lengths=class1_lengths,
            class2_lengths=class2_lengths,
            all_lengths=all_lengths,
        )
        cap_len_set = {int(x) for x in cap_allowed}
        if cap.min_peptide_length is not None:
            cap_len_set = {L for L in cap_len_set if L >= cap.min_peptide_length}
        if cap.max_peptide_length is not None:
            cap_len_set = {L for L in cap_len_set if L <= cap.max_peptide_length}
        n_len_elig = sum(int(cnt) for L, cnt in len_counts.items() if int(L) in cap_len_set)
        n_skipped_len = max(0, n_total - n_len_elig)

        _, sstats = filter_contexts_for_capability(
            sample_df,
            cap,
            allowed_lengths=cap_allowed,
            proteins_df=proteins_df,
        )
        s_len_elig = int(sstats["n_input_contexts"]) - int(sstats["n_skipped_length"])
        if s_len_elig > 0 and n_len_elig > 0:
            c_skip_frac = int(sstats["n_skipped_c_flank"]) / float(s_len_elig)
            n_skipped_c = min(n_len_elig, int(round(n_len_elig * c_skip_frac)))
        else:
            n_skipped_c = 0
        rejected = int(sstats["n_skipped_unsupported_flank"])
        n_bad = round(n_len_elig * rejected / s_len_elig) if s_len_elig else 0
        n_bad = min(n_bad, n_len_elig - n_skipped_c)
        n_elig = n_len_elig - n_skipped_c - n_bad
        if int(sstats["n_eligible_contexts"]) > 0 and n_elig > 0:
            uniq_ratio = min(1.0, int(sstats["n_unique_inputs"]) / float(sstats["n_eligible_contexts"]))
            n_uniq = min(n_elig, max(int(sstats["n_unique_inputs"]), int(round(n_elig * uniq_ratio))))
        else:
            n_uniq = 0
        out[cap.name] = {
            "n_input_contexts": n_total,
            "n_eligible_contexts": n_elig,
            "n_unique_inputs": n_uniq,
            "n_skipped_length": n_skipped_len,
            "n_skipped_c_flank": n_skipped_c,
            "n_skipped_unsupported_flank": n_bad,
        }
    return out


def normalize_alleles(alleles: Iterable[str] | None, *, species: str | None = None) -> tuple[str, ...]:
    """Validate and canonicalize MHC alleles via ``mhcgnomes`` / ``canonical_allele_name``."""
    if alleles is None:
        return ()
    out: list[str] = []
    seen: set[str] = set()
    for raw in alleles:
        text = str(raw).strip()
        if not text:
            continue
        canonical = canonical_allele_name(text, species=species)
        if canonical not in seen:
            seen.add(canonical)
            out.append(canonical)
    return tuple(out)


@dataclass(frozen=True)
class AlleleCompatibilityReport:
    """Planning-time ``Predictor x Allele`` routing table and plain-English audit summary (#962)."""

    allele_classifications: tuple[AlleleClassification, ...]
    compatible_alleles_by_predictor: dict[str, tuple[str, ...]]
    skipped_pairs: tuple[dict[str, str], ...]
    zero_compatible_predictors: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "alleles": [a.to_dict() for a in self.allele_classifications],
            "compatible_alleles_by_predictor": {
                k: list(v) for k, v in self.compatible_alleles_by_predictor.items()
            },
            "skipped_pairs": [dict(x) for x in self.skipped_pairs],
            "zero_compatible_predictors": list(self.zero_compatible_predictors),
            "warnings": list(self.warnings),
        }


def _mhctools_filter_supported_alleles(
    cap: PredictorCapability,
    alleles: Sequence[str],
) -> tuple[list[str], list[tuple[str, str]], list[tuple[str, str]]]:
    """Delegate per-model allele eligibility to ``mhctools.metadata.filter_supported_alleles`` (#1003).

    Returns ``(supported, definitively_rejected, unverified)``. Alleles marked
    ``"unverified: ..."`` (when a remote model's local catalog is absent on the
    planning laptop) are separated from definitive rejections so cloud jobs are
    not stripped at plan time while invalid alleles (e.g. ``HLA-E*01:03`` on
    classical-HLA-only models) are caught before launch.
    """
    if not alleles:
        return [], [], []
    try:
        meta_mod = importlib.import_module("mhctools.metadata")
        filter_fn = getattr(meta_mod, "filter_supported_alleles", None)
        if not callable(filter_fn):
            return list(alleles), [], []
    except (ImportError, AttributeError) as exc:
        logger.debug("mhctools.metadata.filter_supported_alleles unavailable: %s", exc)
        return list(alleles), [], []

    lookup_name = cap.program_name or cap.mhctools_name
    try:
        supported, rejected = filter_fn(lookup_name, list(alleles))
    except (KeyError, ValueError, TypeError, OSError, RuntimeError) as exc:
        logger.debug("filter_supported_alleles(%r) failed; deferring check to worker: %s", lookup_name, exc)
        return list(alleles), [], []

    definitive: list[tuple[str, str]] = []
    unverified: list[tuple[str, str]] = []
    for raw_al, reason in rejected:
        reason_str = str(reason or "").strip()
        if reason_str.lower().startswith("unverified:"):
            unverified.append((str(raw_al), reason_str))
        else:
            definitive.append((str(raw_al), reason_str))
    return [str(a) for a in supported], definitive, unverified


def build_allele_compatibility_matrix(
    capabilities: Sequence[PredictorCapability],
    alleles: Sequence[str],
    *,
    strict_alleles: bool = False,
) -> AlleleCompatibilityReport:
    """Route each predictor strictly to the MHC class, species, and model-catalog alleles it supports (#962, #1003).

    Classifies all requested alleles through ``mhcgnomes`` via
    :func:`classify_alleles_for_planning`, then consults
    :func:`mhctools.metadata.filter_supported_alleles` (when ``mhctools>=4.53.1``
    is installed) so definitively unsupported alleles (e.g. non-classical
    ``HLA-E*01:03`` / ``HLA-G*01:01`` or alleles outside an installed catalog)
    are skipped cleanly at planning time before launching workers. Alleles
    whose catalog is unavailable on the local planning host (``unverified:``)
    remain scheduled with an explicit warning and are re-checked on the worker.

    Raises
    ------
    ValueError
        If ``strict_alleles=True`` and any ``(predictor, allele)`` pair is
        unsupported, or if every allele-dependent predictor has zero compatible
        alleles.
    """
    classified = classify_alleles_for_planning(alleles)
    compatible_map: dict[str, tuple[str, ...]] = {}
    skipped: list[dict[str, str]] = []
    zero_compat: list[str] = []
    warnings_list: list[str] = []

    allele_dep_caps = [c for c in capabilities if c.is_allele_dependent]
    for cap in capabilities:
        if not cap.is_allele_dependent:
            compatible_map[cap.name] = ()
            continue

        matched: list[str] = []
        hla_c_warned: list[str] = []
        for al in classified:
            reason: str | None = None
            if cap.mhc_class in ("I", "II"):
                if al.mhc_class is None:
                    reason = (
                        f"{cap.name} models MHC Class {cap.mhc_class} alleles "
                        f"(could not determine MHC class for {al.allele})"
                    )
                elif al.mhc_class != cap.mhc_class:
                    reason = (
                        f"{cap.name} models MHC Class {cap.mhc_class} only "
                        f"(skipped Class {al.mhc_class} allele {al.allele})"
                    )
            if reason is None and al.is_human and al.mhc_gene in {"DPA1", "DPB1", "DQA1", "DQB1"}:
                reason = (
                    f"{al.allele} is an unpaired chain. Provide an explicit HLA-DP or HLA-DQ "
                    "alpha/beta pair, for example HLA-DQA1*01:02/DQB1*06:02."
                )
            if reason is None and cap.supported_species == "human" and not al.is_human:
                sp_label = al.species_latin or "non-human"
                reason = (
                    f"{cap.name} only supports human HLA alleles "
                    f"(skipped {sp_label} allele {al.allele})"
                )

            if reason is not None:
                skipped.append({
                    "predictor": cap.name,
                    "allele": al.allele,
                    "reason": reason,
                })
            else:
                matched.append(al.allele)
                if cap.warns_on_hla_c and al.mhc_gene == "C":
                    hla_c_warned.append(al.allele)

        # Refine with mhctools per-model allele rules & local catalogs (#1003)
        if matched:
            mhctools_supported, definitive_rej, unverified_rej = _mhctools_filter_supported_alleles(
                cap, matched
            )
            if definitive_rej:
                rej_set = {a for a, _ in definitive_rej}
                for rej_al, rej_reason in definitive_rej:
                    skipped.append({
                        "predictor": cap.name,
                        "allele": rej_al,
                        "reason": f"{cap.name} rejected {rej_al}: {rej_reason}",
                    })
                matched = [a for a in matched if a not in rej_set]
                hla_c_warned = [a for a in hla_c_warned if a not in rej_set]
            if unverified_rej:
                sample_reason = unverified_rej[0][1]
                warnings_list.append(
                    f"{cap.name}: {len(unverified_rej)} allele(s) could not be verified locally "
                    f"({sample_reason}); will be checked on the executing worker."
                )

        compatible_map[cap.name] = tuple(matched)
        if not matched:
            zero_compat.append(cap.name)
        if hla_c_warned:
            warnings_list.append(
                f"{cap.name} has limited training coverage for HLA-C "
                f"({len(hla_c_warned)} allele(s), e.g. {', '.join(hla_c_warned[:3])}); "
                "interpret HLA-C stability scores with caution."
            )

    if strict_alleles and skipped:
        preview = "; ".join(f"{s['predictor']} x {s['allele']}: {s['reason']}" for s in skipped[:5])
        suffix = f" (+{len(skipped) - 5} more)" if len(skipped) > 5 else ""
        raise ValueError(
            f"strict_alleles=True rejected {len(skipped)} incompatible (predictor, allele) pair(s): "
            f"{preview}{suffix}"
        )

    if allele_dep_caps and len(zero_compat) == len(allele_dep_caps):
        details = "; ".join(
            f"{s['predictor']} x {s['allele']}: {s['reason']}" for s in skipped[:5]
        )
        raise ValueError(
            f"None of the requested allele-dependent predictor(s) "
            f"({[c.name for c in allele_dep_caps]}) support any of the requested alleles "
            f"({list(alleles[:5])}{'...' if len(alleles) > 5 else ''}): {details}"
        )

    return AlleleCompatibilityReport(
        allele_classifications=classified,
        compatible_alleles_by_predictor=compatible_map,
        skipped_pairs=tuple(skipped),
        zero_compatible_predictors=tuple(zero_compat),
        warnings=tuple(warnings_list),
    )


def resolve_required_flank_length(
    capabilities: Sequence[PredictorCapability],
    flank_length: int | None,
) -> int:
    """Resolve extraction flank length, auto-promoting to the max required radius when ``None``."""
    if flank_length is not None:
        if isinstance(flank_length, bool) or not isinstance(flank_length, int) or flank_length < 0:
            raise ValueError(f"flank_length must be an int >= 0 or None, got {flank_length!r}.")
        return int(flank_length)
    max_needed = max(
        (max(c.flank_radius_n, c.flank_radius_c) for c in capabilities),
        default=0,
    )
    return int(max_needed)


def allowed_lengths_for_capability(
    capability: PredictorCapability,
    *,
    class1_lengths: Sequence[int],
    class2_lengths: Sequence[int],
    all_lengths: Sequence[int],
) -> tuple[int, ...]:
    """Return the requested peptide lengths applicable to *capability*'s MHC class."""
    if capability.mhc_class == "I":
        return tuple(int(x) for x in class1_lengths) if class1_lengths else tuple(int(x) for x in all_lengths)
    if capability.mhc_class == "II":
        return tuple(int(x) for x in class2_lengths) if class2_lengths else tuple(int(x) for x in all_lengths)
    return tuple(int(x) for x in all_lengths)


SMALL_JOB_CLOUD_PAIR_THRESHOLD: int = 50_000
SMALL_JOB_LOCAL_SECONDS_THRESHOLD: float = 90.0


def should_use_local_fast_path(
    n_contexts: int,
    n_alleles: int,
    capabilities: Sequence[PredictorCapability],
    *,
    backend_resolution: Mapping[str, Any],
    min_cloud_pairs: int = SMALL_JOB_CLOUD_PAIR_THRESHOLD,
    min_cloud_local_seconds: float = SMALL_JOB_LOCAL_SECONDS_THRESHOLD,
) -> tuple[bool, str]:
    """Decide whether a small ``backend='auto'`` run should stay in-process via ``mhctools.hardware`` (#964).

    Never overrides an explicit cloud backend (``backend='modal'``, ``'gcp'``,
    ``'aws'``, etc.). Under ``backend='auto'``, avoids paying 30–60 s cloud
    container cold-start latency for small jobs (e.g., somatic neoantigen runs)
    whose total work falls below *min_cloud_pairs* and *min_cloud_local_seconds*.
    """
    if backend_resolution.get("requested_backend") != "auto":
        return False, "explicit backend requested"
    if backend_resolution.get("execution_mode") != "runplz":
        return False, "already local"

    eff_alleles = max(1, int(n_alleles))
    total_units = 0
    for cap in capabilities:
        total_units += int(n_contexts) * eff_alleles if cap.is_allele_dependent else int(n_contexts)

    if total_units >= int(min_cloud_pairs):
        return False, f"workload ({total_units:,} units) >= cloud threshold ({min_cloud_pairs:,})"

    local_hw = backend_resolution.get("local_hardware") or detect_local_hardware_summary()
    if local_hw.get("has_cuda"):
        est_rate = 40_000.0
        hw_label = "local CUDA"
    elif local_hw.get("has_mps"):
        est_rate = 12_000.0
        hw_label = "local MPS"
    else:
        est_rate = 2_000.0 * max(1, min(4, int(local_hw.get("cpu_count", 1) or 1)))
        hw_label = f"local CPU ({local_hw.get('cpu_count', 1)} cores)"

    est_local_seconds = total_units / max(1.0, est_rate)
    if est_local_seconds <= float(min_cloud_local_seconds):
        return True, (
            f"small-job local fast-path: {total_units:,} units (~{est_local_seconds:.1f}s on {hw_label}) "
            f"< {min_cloud_pairs:,} pairs / {min_cloud_local_seconds:.0f}s cloud break-even"
        )
    return False, f"estimated local runtime ({est_local_seconds:.1f}s) exceeds {min_cloud_local_seconds:.0f}s fast-path cutoff"


@dataclass(frozen=True)
class ProteomeExecutionPlan:
    """Declarative dry-run execution plan for :func:`predict_proteome`."""

    species: str
    ensembl_release: int | None
    assembly: str | None
    alleles: tuple[str, ...]
    lengths: tuple[int, ...]
    flank_length: int
    translation_model: str
    translation_weight_alpha: float
    backend_resolution: dict[str, Any]
    capabilities: tuple[PredictorCapability, ...]
    waves: dict[str, tuple[str, ...]]
    corpus_provenance: dict[str, Any] = field(default_factory=dict)
    extraction_stats: dict[str, Any] = field(default_factory=dict)
    per_predictor_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    prefilter: dict[str, Any] | None = None
    output_dir: str | None = None
    allele_panels: tuple[str, ...] = ()
    class1_lengths: tuple[int, ...] = ()
    class2_lengths: tuple[int, ...] = ()
    allele_compatibility: dict[str, Any] = field(default_factory=dict)
    float_precision: str = "float32"
    compact_ids: bool = False
    sample_allele_sets: dict[str, tuple[str, ...]] = field(default_factory=dict)
    cell_lines: tuple[str, ...] = ()
    haplotype_predictors: tuple[str, ...] = ()
    storage_target: dict[str, Any] = field(default_factory=dict)
    transfer_warnings: tuple[str, ...] = ()
    local_fast_path_applied: bool = False
    detach: bool = False
    keep_prefilter_scores: bool = False
    max_concurrency: int | None = None
    target_shard_minutes: float = 5.0
    cost_and_schedule: dict[str, Any] | None = None
    max_cost_usd: float | None = None
    pilot: bool = False
    pilot_shards: int = 1
    spec_source: str | None = None
    excluded_alleles: tuple[str, ...] = ()
    allele_weights: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "species": self.species,
            "ensembl_release": self.ensembl_release,
            "assembly": self.assembly,
            "alleles": list(self.alleles),
            "excluded_alleles": list(self.excluded_alleles),
            "allele_weights": dict(self.allele_weights),
            "allele_panels": list(self.allele_panels),
            "cell_lines": list(self.cell_lines),
            "sample_allele_sets": {k: list(v) for k, v in self.sample_allele_sets.items()},
            "haplotype_predictors": list(self.haplotype_predictors),
            "lengths": list(self.lengths),
            "class1_lengths": list(self.class1_lengths),
            "class2_lengths": list(self.class2_lengths),
            "flank_length": self.flank_length,
            "translation_model": self.translation_model,
            "translation_weight_alpha": self.translation_weight_alpha,
            "backend": self.backend_resolution,
            "local_fast_path_applied": self.local_fast_path_applied,
            "detach": self.detach,
            "keep_prefilter_scores": self.keep_prefilter_scores,
            "max_concurrency": self.max_concurrency,
            "target_shard_minutes": self.target_shard_minutes,
            "max_cost_usd": self.max_cost_usd,
            "pilot": self.pilot,
            "pilot_shards": self.pilot_shards,
            "spec_source": self.spec_source,
            "cost_and_schedule": self.cost_and_schedule,
            "predictors": [c.to_dict() for c in self.capabilities],
            "allele_compatibility": self.allele_compatibility,
            "waves": {k: list(v) for k, v in self.waves.items()},
            "corpus": self.corpus_provenance,
            "extraction": self.extraction_stats,
            "per_predictor": self.per_predictor_stats,
            "prefilter": self.prefilter,
            "storage": {
                "compression": "zstd",
                "float_precision": self.float_precision,
                "compact_ids": self.compact_ids,
                "target": self.storage_target,
                "transfer_warnings": list(self.transfer_warnings),
            },
            "output_dir": self.output_dir,
        }

    def format_summary(self) -> str:
        compat_map = self.allele_compatibility.get("compatible_alleles_by_predictor", {})
        skipped_pairs = self.allele_compatibility.get("skipped_pairs", [])
        compat_warnings = self.allele_compatibility.get("warnings", [])

        allele_desc = "(none; HLA-independent processing only)"
        if self.alleles:
            preview = ", ".join(self.alleles[:6])
            suffix = f" ... (+{len(self.alleles) - 6} more)" if len(self.alleles) > 6 else ""
            panel_note = f" [panels: {', '.join(self.allele_panels)}]" if self.allele_panels else ""
            allele_desc = f"{len(self.alleles)} total{panel_note}: {preview}{suffix}"

        length_desc = f"{list(self.lengths)}"
        if self.class1_lengths and self.class2_lengths:
            length_desc = (
                f"MHC-I {min(self.class1_lengths)}-{max(self.class1_lengths)} aa, "
                f"MHC-II {min(self.class2_lengths)}-{max(self.class2_lengths)} aa"
            )

        if self.prefilter:
            pf_preds = self.prefilter.get("predictors") or (
                [self.prefilter["predictor"]] if self.prefilter.get("predictor") else []
            )
            pf_scope = self.prefilter.get("scope", "per-allele")
            pf_desc = (
                f"Adaptive {pf_scope} union screen via {', '.join(pf_preds)} "
                f"(percentile rank <= {self.prefilter.get('max_rank')}%)"
            )
        else:
            pf_desc = "Exhaustive (all eligible peptides scored for every model)"

        lines = [
            f"Topiary Proteome Scan Plan ({self.species}, release={self.ensembl_release}, assembly={self.assembly})",
            f"  Compute backend: {self.backend_resolution['resolved_backend']} ({self.backend_resolution['execution_mode']}) — {self.backend_resolution['reason']}",
            f"  MHC alleles: {allele_desc}",
        ]
        if self.excluded_alleles:
            lines.append(
                f"  Excluded alleles (LOH / masked): {', '.join(self.excluded_alleles)}"
            )
        if self.allele_weights:
            w_desc = ", ".join(f"{al}={w:g}" for al, w in sorted(self.allele_weights.items()))
            lines.append(f"  Allele weights: {w_desc}")
        lines.extend([
            f"  Peptide lengths: {length_desc} | Flanking context: {self.flank_length} aa N/C",
            f"  Screening mode: {pf_desc}",
            f"  Translation efficiency: {self.translation_model} (weight_alpha={self.translation_weight_alpha})",
            f"  Storage format: ZSTD Parquet ({self.float_precision}, per-allele files"
            f"{', compact context_id' if self.compact_ids else ''})",
            f"  Proteome corpus: {self.corpus_provenance.get('protein_count', 0):,} proteins, "
            f"{self.corpus_provenance.get('unique_sequence_count', 0):,} unique sequences, "
            f"{'~' if self.extraction_stats.get('estimated') else ''}{self.extraction_stats.get('n_unique_peptides', 0):,} unique peptides, "
            f"{'~' if self.extraction_stats.get('estimated') else ''}{self.extraction_stats.get('n_unique_contexts', 0):,} distinct flanking contexts"
            + (
                f" (estimated from {self.extraction_stats.get('estimation_sample_sequences', 0):,} sampled sequences)"
                if self.extraction_stats.get("estimated")
                else ""
            )
            + (
                f" ({self.extraction_stats.get('n_mutant_contexts', 0):,} mutant/overlay)"
                if self.extraction_stats.get("n_mutant_contexts", 0) > 0
                else ""
            ),
            "  Models & biological scope:",
        ])
        for cap in self.capabilities:
            pstats = self.per_predictor_stats.get(cap.name, {})
            n_in = int(pstats.get("n_unique_inputs", 0))
            if not cap.is_allele_dependent:
                scope_label = "HLA-independent (scored 1x)"
            else:
                n_al = len(compat_map.get(cap.name, self.alleles))
                scope_label = f"MHC-{cap.mhc_class}, {n_al} compatible allele(s)"
            context_parts: list[str] = []
            if cap.uses_flanking_sequences:
                context_parts.append(f"{cap.flank_radius_n}N/{cap.flank_radius_c}C flanks")
            if cap.max_precursor_length is not None:
                context_parts.append(f"precursors <= {cap.max_precursor_length} aa")
            ctx_note = f" [{', '.join(context_parts)}]" if context_parts else ""
            lines.append(
                f"    - {cap.name}: {cap.biological_role} | {scope_label}{ctx_note} | {n_in:,} unique inputs"
            )
        if skipped_pairs:
            by_pred: dict[str, int] = {}
            for row in skipped_pairs:
                by_pred[row["predictor"]] = by_pred.get(row["predictor"], 0) + 1
            summary = ", ".join(f"{p} ({n} skipped)" for p, n in sorted(by_pred.items()))
            lines.append(f"  Allele compatibility exclusions: {summary}")
        if self.sample_allele_sets:
            sample_preview = ", ".join(
                f"{sname} ({len(sals)} alleles)"
                for sname, sals in list(self.sample_allele_sets.items())[:5]
            )
            if len(self.sample_allele_sets) > 5:
                sample_preview += f" ... (+{len(self.sample_allele_sets) - 5} more)"
            hap_models = ", ".join(self.haplotype_predictors) if self.haplotype_predictors else "(none)"
            lines.append(
                f"  Sample / cell-line genotypes ({len(self.sample_allele_sets)}): {sample_preview} "
                f"| Joint haplotype models: {hap_models}"
            )
        for warn in compat_warnings:
            lines.append(f"  Note: {warn}")
        for twarn in self.transfer_warnings:
            lines.append(f"  Storage transfer warning: {twarn}")
        if self.cost_and_schedule:
            cs = self.cost_and_schedule
            cost_rng = cs.get("cost_usd_range") or [0.0, 0.0]
            wall_rng = cs.get("wall_minutes_range") or [0.0, 0.0]
            xfer = float(cs.get("estimated_transfer_usd") or 0.0)
            exp_total = float(cs.get("estimated_cost_usd") or 0.0) + xfer
            hi_total = float(cs.get("estimated_total_usd_high") or (float(cost_rng[1]) + xfer))
            budget_str = ""
            if cs.get("max_cost_usd_budget") is not None:
                bstat = "OK" if cs.get("within_budget", True) else "EXCEEDS BUDGET"
                budget_str = f" | Budget cap: ${float(cs['max_cost_usd_budget']):,.2f} ({bstat})"
            lines.append("")
            lines.append(
                f"  Pre-Flight Cost, Time & Storage Estimate ({cs.get('pricing_source', 'empirical')}){budget_str}:"
            )
            lines.append(
                f"    Est. Wall Time: {float(cs.get('critical_path_wall_minutes') or 0.0):.1f} min "
                f"(range {float(wall_rng[0]):.1f}-{float(wall_rng[1]):.1f} min) | "
                f"Compute: {float(cs.get('total_compute_hours') or 0.0):.2f} worker-hr | "
                f"Peak: {int(cs.get('peak_parallel_gpus') or 0)} GPUs, {int(cs.get('peak_parallel_cpus') or 0)} vCPUs"
            )
            lines.append(
                f"    Est. Total Cost: ${exp_total:,.2f} USD (upper bound ${hi_total:,.2f}, "
                f"transfer ${xfer:,.2f}) | Est. Parquet Storage: {float(cs.get('estimated_archive_gb') or 0.0):.3f} GiB"
            )
            pred_rows = cs.get("predictors") or []
            if pred_rows:
                lines.append(
                    f"    {'Wave':<15} {'Predictor':<20} {'Units':>11} {'Hardware':<13} "
                    f"{'Shards(Conc)':>12} {'Wall(m)':>8} {'Compute($)':>10} {'GiB':>7} {'Xfer($)':>8}"
                )
                lines.append("    " + "-" * 111)
                for row in pred_rows:
                    hw_s = f"{row['gpu']}/{row['cpu']}c" if row.get("gpu") else f"{row['cpu']}cpu/{row['memory_gb']}G"
                    sh_s = f"{row['n_shards']}({row['parallel_workers']})"
                    gib = float(row.get("estimated_output_mb") or 0.0) / 1024.0
                    lines.append(
                        f"    {str(row['wave_name']):<15} {str(row['predictor']):<20} "
                        f"{int(row['n_items']):>11,} {hw_s:<13} {sh_s:>12} "
                        f"{float(row['estimated_wall_minutes']):>8.1f} "
                        f"{float(row['estimated_cost_usd']):>10.2f} "
                        f"{gib:>7.3f} {float(row.get('estimated_transfer_usd') or 0.0):>8.2f}"
                    )
            for cwarn in cs.get("warnings") or ():
                lines.append(f"  WARNING: {cwarn}")
        if self.output_dir:
            lines.append(f"  Output archive: {self.output_dir}")
        return "\n".join(lines)


def build_wave_schedule(
    capabilities: Sequence[PredictorCapability],
    *,
    colocate_pepsickle_on_gpu: bool = False,
) -> dict[str, tuple[str, ...]]:
    """Group predictors into conflict-free container waves in deterministic order.

    When *colocate_pepsickle_on_gpu* is ``True`` and a ``torch_pmhc_gpu`` wave
    is already active, routes ``pepsickle`` onto the warm PyTorch GPU wave
    instead of spawning a separate CPU pool (#964).
    """
    wave_order = ("mhcflurry_gpu", "torch_pmhc_gpu", "esm_pmhc_gpu", "proc_cpu", "hlapollo_cpu", "dtu_cpu")
    has_torch_gpu = any(c.wave_profile == "torch_pmhc_gpu" for c in capabilities)
    grouped: dict[str, list[str]] = {}
    for cap in capabilities:
        wave = cap.wave_profile
        if colocate_pepsickle_on_gpu and has_torch_gpu and cap.name == "pepsickle":
            wave = "torch_pmhc_gpu"
        grouped.setdefault(wave, []).append(cap.name)
    ordered: dict[str, tuple[str, ...]] = {}
    for wave in wave_order:
        if wave in grouped:
            ordered[wave] = tuple(grouped.pop(wave))
    for wave, names in sorted(grouped.items()):
        ordered[wave] = tuple(names)
    return ordered
