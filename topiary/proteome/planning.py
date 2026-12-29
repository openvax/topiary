"""Declarative predictor capabilities, presets, license gates, and runplz/hardware planning (#956).

Delegates per-predictor flanking radii, peptide/precursor length bounds,
minimum C-flank lengths, allele dependence, and license tiers to
:func:`mhctools.metadata.predictor_metadata` whenever available
(``mhctools>=4.52.23``), falling back cleanly to identical static records on
older ``mhctools`` installs. Enforces license and DTU binary checks at planning
time so cloud jobs never fail mid-wave.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace
import importlib
import os
from pathlib import Path
from typing import Any

import pandas as pd
from pyensembl import normalize_species_name

from ..alleles import canonical_allele_name

VALID_BACKENDS: tuple[str, ...] = (
    "auto",
    "local",
    "docker",
    "modal",
    "brev",
    "ssh",
    "gcp",
    "aws",
    "slurm",
    "colab",
    "cloudflare",
)

NONCOMMERCIAL_LICENSE_TIERS: frozenset[str] = frozenset({"academic", "dtu", "unlicensed"})

#: Multi-model presets covering Class I, Class II, and antigen processing sweeps.
MODEL_PRESETS: dict[str, tuple[str, ...]] = {
    "fast": ("mhcflurry",),
    "class1-core": ("mhcflurry", "mhcprime", "pepsickle"),
    "class1-open": (
        "mhcflurry",
        "mhcflurry-no-flank",
        "mhcprime",
        "caphla-el",
        "caphla-ba",
        "pepsickle",
        "deeptap",
        "eramer",
        "human-tapsmm",
    ),
    "class1-full": (
        "mhcflurry",
        "mhcflurry-no-flank",
        "mhcprime",
        "netmhcpan42-el",
        "netmhcpan42-ba",
        "bigmhc-el",
        "bigmhc-im",
        "caphla-el",
        "caphla-ba",
        "hlapollo",
        "pepsickle",
        "netcleave-i",
        "deeptap",
        "eramer",
        "human-tapsmm",
        "merops",
    ),
    "class2-core": ("netmhciipan43-el", "netmhciipan43-ba"),
    "class2-full": (
        "netmhciipan43-el",
        "netmhciipan43-ba",
        "deepmhciipro-el",
        "deepmhciipro-ba",
        "caphla-el",
    ),
    "processing-full": (
        "pepsickle",
        "netcleave-i",
        "deeptap",
        "eramer",
        "human-tapsmm",
        "merops",
    ),
}

#: Conflict-free container wave profiles for heterogeneous runplz cloud execution.
CONTAINER_WAVES: dict[str, dict[str, Any]] = {
    "mhcflurry_gpu": {
        "description": "MHCflurry presentation, affinity, and processing (flanked + no-flank)",
        "base_image": "python:3.12-slim",
        "gpu": "L4",
        "memory_gb": 24,
        "cpu": 4,
        "pip_packages": ["topiary", "mhctools", "mhcflurry"],
        "env": {},
    },
    "torch_pmhc_gpu": {
        "description": "PyTorch pMHC/TAP models (MHCPrime, BigMHC, CapHLA, DeepTAP, optional RiboNN)",
        "base_image": "pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime",
        "gpu": "L4",
        "memory_gb": 24,
        "cpu": 4,
        "pip_packages": ["topiary", "mhctools"],
        "env": {},
    },
    "proc_cpu": {
        "description": "CPU antigen processing models (Pepsickle, NetCleave, ERAMER, TAPSMM, MEROPS)",
        "base_image": "python:3.12-slim",
        "gpu": None,
        "memory_gb": 16,
        "cpu": 4,
        "pip_packages": ["topiary", "mhctools", "pepsickle==0.1.3"],
        "env": {},
    },
    "hlapollo_cpu": {
        "description": "HLApollo single-thread ONNX high-fanout containers",
        "base_image": "ubuntu:20.04",
        "gpu": None,
        "memory_gb": 3,
        "cpu": 1,
        "pip_packages": ["topiary", "mhctools"],
        "env": {
            "OMP_NUM_THREADS": "1",
            "ORT_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
        "cwd": "/opt/HLApollo",
    },
    "dtu_cpu": {
        "description": "Licensed DTU binaries (NetMHCpan, NetMHCIIpan, NetMHC, NetMHCstabpan)",
        "base_image": "python:3.12-slim",
        "gpu": None,
        "memory_gb": 8,
        "cpu": 2,
        "pip_packages": ["topiary", "mhctools"],
        "env": {},
    },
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
    "netmhcpan42-el": ("netmhcpan_el", "netmhcpan_el_pr"),
    "netmhcpan42-ba": ("netmhcpan_ba", "netmhcpan_ba_pr"),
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
    "netmhciipan43-el": ("netmhciipan_el", "netmhciipan_el_pr"),
    "netmhciipan43-ba": ("netmhciipan_ba", "netmhciipan_ba_pr"),
    "deepmhciipro-el": ("deepmhciipro_el", "deepmhciipro_el_pr"),
    "deepmhciipro-ba": ("deepmhciipro_ba",),
}


@dataclass(frozen=True)
class PredictorCapability:
    """Declarative capability envelope and wave assignment for one proteome predictor."""

    name: str
    mhctools_name: str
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

    @property
    def uses_flanking_sequences(self) -> bool:
        return self.use_flanks and (self.flank_radius_n > 0 or self.flank_radius_c > 0)

    @property
    def is_open_source(self) -> bool:
        return self.license_tier in ("builtin", "open")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["uses_flanking_sequences"] = self.uses_flanking_sequences
        data["is_open_source"] = self.is_open_source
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
    "netmhcpan42-el": PredictorCapability(
        name="netmhcpan42-el",
        mhctools_name="netmhcpan42-el",
        min_peptide_length=8,
        max_peptide_length=15,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="dtu",
        wave_profile="dtu_cpu",
        use_flanks=False,
    ),
    "netmhcpan42-ba": PredictorCapability(
        name="netmhcpan42-ba",
        mhctools_name="netmhcpan42-ba",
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
    "netmhciipan43-el": PredictorCapability(
        name="netmhciipan43-el",
        mhctools_name="netmhciipan43-el",
        min_peptide_length=9,
        max_peptide_length=None,
        is_allele_dependent=True,
        mhc_class="II",
        license_tier="dtu",
        wave_profile="dtu_cpu",
        use_flanks=False,
    ),
    "netmhciipan43-ba": PredictorCapability(
        name="netmhciipan43-ba",
        mhctools_name="netmhciipan43-ba",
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
        license_tier="open",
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
        mhctools_name="human-tapsmm",
        flank_radius_n=4,
        flank_radius_c=0,
        min_peptide_length=8,
        max_peptide_length=16,
        max_precursor_length=16,
        is_allele_dependent=False,
        mhc_class="I",
        license_tier="builtin",
        wave_profile="proc_cpu",
    ),
    "mouse-tapsmm": PredictorCapability(
        name="mouse-tapsmm",
        mhctools_name="mouse-tapsmm",
        flank_radius_n=4,
        flank_radius_c=0,
        min_peptide_length=8,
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
    ("deeptap", "torch_pmhc_gpu"),
    ("deepmhcii", "torch_pmhc_gpu"),
    ("graph-pmhc", "torch_pmhc_gpu"),
)

_CALIBRATED_PREDICTORS: frozenset[str] = frozenset({
    "bigmhc-el",
    "bigmhc",
    "caphla-el",
    "caphla",
    "hlapollo",
})


def _wave_for_name(name: str, license_tier: str) -> str:
    lower = name.lower()
    for prefix, wave in _WAVE_BY_NAME_PREFIX:
        if lower.startswith(prefix):
            return wave
    if license_tier == "dtu":
        return "dtu_cpu"
    return "proc_cpu"


def _normalize_predictor_alias(name: str) -> str:
    cleaned = name.strip().lower().replace("_", "-")
    aliases = {
        "mhcflurry-noflank": "mhcflurry-no-flank",
        "mhcflurry-pres": "mhcflurry",
        "netcleave": "netcleave-i",
        "tapsmm": "human-tapsmm",
        "merops-ctsl": "merops",
    }
    return aliases.get(cleaned, cleaned)


def resolve_predictor_capability(predictor_or_name: Any) -> PredictorCapability:
    """Resolve declarative :class:`PredictorCapability` for a name, class, or live instance.

    Consults :func:`mhctools.metadata.predictor_metadata` when available
    (``mhctools>=4.52.23``), refining live instances and falling back cleanly
    for Topiary's ``mhcflurry-no-flank`` variant and custom test predictors.
    """
    if isinstance(predictor_or_name, PredictorCapability):
        return predictor_or_name

    if isinstance(predictor_or_name, str):
        key = _normalize_predictor_alias(predictor_or_name)
        if key == "mhcflurry-no-flank":
            return _STATIC_CAPABILITIES["mhcflurry-no-flank"]
        try:
            meta_mod = importlib.import_module("mhctools.metadata")
            meta = meta_mod.predictor_metadata(key)
            return PredictorCapability(
                name=key,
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
        except Exception:
            pass
        if key in _STATIC_CAPABILITIES:
            return _STATIC_CAPABILITIES[key]
        raise ValueError(
            f"Unknown proteome predictor {predictor_or_name!r}; "
            f"known predictors: {sorted(_STATIC_CAPABILITIES)}, "
            f"presets: {sorted(MODEL_PRESETS)}."
        )

    # Live predictor instance or class
    explicit_cap = getattr(predictor_or_name, "proteome_capability", None)
    if isinstance(explicit_cap, PredictorCapability):
        return explicit_cap

    try:
        meta_mod = importlib.import_module("mhctools.metadata")
        meta = meta_mod.predictor_metadata(predictor_or_name)
        return PredictorCapability(
            name=meta.name,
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
    except Exception:
        pass

    cls = predictor_or_name if isinstance(predictor_or_name, type) else type(predictor_or_name)
    raw_name = str(
        getattr(predictor_or_name, "name", None) or getattr(cls, "__name__", "custom")
    ).strip()
    norm_name = _normalize_predictor_alias(raw_name)
    if norm_name in _STATIC_CAPABILITIES:
        base = _STATIC_CAPABILITIES[norm_name]
        if getattr(predictor_or_name, "use_flanks", True) is False:
            return replace(
                base,
                flank_radius_n=0,
                flank_radius_c=0,
                use_flanks=False,
            )
        return base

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
    return PredictorCapability(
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
    )


def resolve_predictor_list(
    predictors: str | Sequence[Any],
    *,
    species: str = "human",
    accept_noncommercial: bool = False,
    netmhcpan_tarball: str | Path | None = None,
    dtu_cache: str | Path | None = None,
    require_dtu_staging: bool = False,
) -> list[tuple[PredictorCapability, Any | None]]:
    """Expand presets/lists, adapt species-specific defaults, and check license/DTU gates.

    Returns a deduplicated list of ``(PredictorCapability, live_instance_or_None)``.
    Raises ``ValueError`` early at planning time if any non-commercial model is
    requested without ``accept_noncommercial=True`` or if DTU staging is missing
    when required for remote execution.
    """
    norm_sp = normalize_species_name(species)
    items: list[Any] = []
    if isinstance(predictors, str):
        key = predictors.strip().lower()
        if key == "all-installed":
            candidates = list(MODEL_PRESETS["class1-full"])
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
            cap = resolve_predictor_capability(norm_item)
            live_obj = None
        else:
            cap = resolve_predictor_capability(item)
            live_obj = item
        if cap.name in seen_names:
            continue
        seen_names.add(cap.name)
        if not cap.is_open_source and not accept_noncommercial:
            blocked_noncommercial.append(f"{cap.name} ({cap.license_tier})")
        if cap.license_tier == "dtu":
            dtu_names.append(cap.name)
        resolved.append((cap, live_obj))

    if blocked_noncommercial:
        raise ValueError(
            "Non-commercial / licensed predictor(s) requested without "
            "accept_noncommercial=True (--accept-noncommercial): "
            f"{', '.join(blocked_noncommercial)}. "
            "Use an open-source preset (e.g. 'fast', 'class1-core', 'class1-open') "
            "or explicitly opt in with accept_noncommercial=True."
        )

    if dtu_names and require_dtu_staging:
        env_cache = os.environ.get("MHCTOOLS_DTU_CACHE", "").strip()
        staged_tarball = Path(netmhcpan_tarball).expanduser() if netmhcpan_tarball else None
        staged_cache = Path(dtu_cache).expanduser() if dtu_cache else (Path(env_cache).expanduser() if env_cache else None)
        has_tarball = staged_tarball is not None and staged_tarball.is_file()
        has_cache = staged_cache is not None and staged_cache.exists()
        if not (has_tarball or has_cache):
            raise ValueError(
                f"DTU predictor(s) {dtu_names} require staged Linux binaries for remote "
                "execution: supply netmhcpan_tarball=... (--netmhcpan-tarball) or set "
                "MHCTOOLS_DTU_CACHE."
            )

    return resolved


def detect_local_hardware_summary() -> dict[str, Any]:
    """Read local hardware summary via ``mhctools.hardware.detect_hardware()`` when available."""
    try:
        hw_mod = importlib.import_module("mhctools.hardware")
        return hw_mod.detect_hardware().to_dict()
    except Exception:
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
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Restrict and deduplicate contexts to one predictor's exact capability envelope.

    Enforces ``min_peptide_length``, ``max_peptide_length``, and
    ``min_c_flank_length`` cleanly before predictor execution, then deduplicates
    on ``(peptide,)`` for flank-blind models or
    ``(peptide, n_flank_trimmed, c_flank_trimmed)`` at the predictor's exact
    flank radii so models never run redundant calls or crash on out-of-range
    lengths.
    """
    if contexts_df.empty:
        cols = ["peptide", "n_flank", "c_flank"] if capability.uses_flanking_sequences else ["peptide"]
        return pd.DataFrame(columns=cols), {
            "n_input_contexts": 0,
            "n_eligible_contexts": 0,
            "n_unique_inputs": 0,
            "n_skipped_length": 0,
            "n_skipped_c_flank": 0,
        }

    lengths = (
        contexts_df["peptide_length"]
        if "peptide_length" in contexts_df.columns
        else contexts_df["peptide"].str.len()
    )
    len_mask = pd.Series(True, index=contexts_df.index)
    if capability.min_peptide_length is not None:
        len_mask &= lengths >= capability.min_peptide_length
    if capability.max_peptide_length is not None:
        len_mask &= lengths <= capability.max_peptide_length
    n_skipped_length = int((~len_mask).sum())

    c_mask = pd.Series(True, index=contexts_df.index)
    if capability.min_c_flank_length > 0:
        c_lens = contexts_df["c_flank"].fillna("").astype(str).str.len()
        c_mask = c_lens >= capability.min_c_flank_length
    n_skipped_c_flank = int((len_mask & (~c_mask)).sum())

    eligible = contexts_df.loc[len_mask & c_mask]
    if eligible.empty:
        cols = ["peptide", "n_flank", "c_flank"] if capability.uses_flanking_sequences else ["peptide"]
        return pd.DataFrame(columns=cols), {
            "n_input_contexts": int(len(contexts_df)),
            "n_eligible_contexts": 0,
            "n_unique_inputs": 0,
            "n_skipped_length": n_skipped_length,
            "n_skipped_c_flank": n_skipped_c_flank,
        }

    if capability.uses_flanking_sequences:
        rn = capability.flank_radius_n
        rc = capability.flank_radius_c
        nf_series = (
            eligible["n_flank"].fillna("").astype(str).str[-rn:]
            if rn > 0
            else pd.Series("", index=eligible.index)
        )
        cf_series = (
            eligible["c_flank"].fillna("").astype(str).str[:rc]
            if rc > 0
            else pd.Series("", index=eligible.index)
        )
        trimmed = pd.DataFrame({
            "peptide": eligible["peptide"].to_numpy(),
            "n_flank": nf_series.to_numpy(),
            "c_flank": cf_series.to_numpy(),
        })
        dedup = (
            trimmed.drop_duplicates(subset=["peptide", "n_flank", "c_flank"])
            .sort_values(["peptide", "n_flank", "c_flank"], kind="mergesort")
            .reset_index(drop=True)
        )
    else:
        dedup = (
            pd.DataFrame({"peptide": eligible["peptide"].drop_duplicates().to_numpy()})
            .sort_values("peptide", kind="mergesort")
            .reset_index(drop=True)
        )

    stats = {
        "n_input_contexts": int(len(contexts_df)),
        "n_eligible_contexts": int(len(eligible)),
        "n_unique_inputs": int(len(dedup)),
        "n_skipped_length": n_skipped_length,
        "n_skipped_c_flank": n_skipped_c_flank,
    }
    return dedup, stats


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "species": self.species,
            "ensembl_release": self.ensembl_release,
            "assembly": self.assembly,
            "alleles": list(self.alleles),
            "lengths": list(self.lengths),
            "flank_length": self.flank_length,
            "translation_model": self.translation_model,
            "translation_weight_alpha": self.translation_weight_alpha,
            "backend": self.backend_resolution,
            "predictors": [c.to_dict() for c in self.capabilities],
            "waves": {k: list(v) for k, v in self.waves.items()},
            "corpus": self.corpus_provenance,
            "extraction": self.extraction_stats,
            "per_predictor": self.per_predictor_stats,
            "prefilter": self.prefilter,
            "output_dir": self.output_dir,
        }

    def format_summary(self) -> str:
        lines = [
            f"Topiary Proteome Plan ({self.species}, release={self.ensembl_release}, assembly={self.assembly})",
            f"  Backend: {self.backend_resolution['resolved_backend']} ({self.backend_resolution['execution_mode']}) -- {self.backend_resolution['reason']}",
            f"  Alleles ({len(self.alleles)}): {', '.join(self.alleles) if self.alleles else '(none; processing-only)'}",
            f"  Lengths: {list(self.lengths)}, flank_length={self.flank_length}",
            f"  Translation model: {self.translation_model} (weight_alpha={self.translation_weight_alpha})",
            f"  Corpus: {self.corpus_provenance.get('protein_count', 0)} proteins, "
            f"{self.corpus_provenance.get('unique_sequence_count', 0)} unique sequences, "
            f"{self.extraction_stats.get('n_unique_peptides', 0)} unique peptides, "
            f"{self.extraction_stats.get('n_unique_contexts', 0)} distinct contexts",
            "  Waves:",
        ]
        for wave_name, pred_names in self.waves.items():
            wave_cfg = CONTAINER_WAVES.get(wave_name, {})
            hw = f"GPU={wave_cfg.get('gpu')}" if wave_cfg.get("gpu") else f"CPU={wave_cfg.get('cpu', 1)}"
            lines.append(f"    - {wave_name} ({hw}): {', '.join(pred_names)}")
        if self.output_dir:
            lines.append(f"  Output dir: {self.output_dir}")
        return "\n".join(lines)


def build_wave_schedule(
    capabilities: Sequence[PredictorCapability],
) -> dict[str, tuple[str, ...]]:
    """Group predictors into conflict-free container waves in deterministic order."""
    wave_order = ("mhcflurry_gpu", "torch_pmhc_gpu", "proc_cpu", "hlapollo_cpu", "dtu_cpu")
    grouped: dict[str, list[str]] = {}
    for cap in capabilities:
        grouped.setdefault(cap.wave_profile, []).append(cap.name)
    ordered: dict[str, tuple[str, ...]] = {}
    for wave in wave_order:
        if wave in grouped:
            ordered[wave] = tuple(grouped.pop(wave))
    for wave, names in sorted(grouped.items()):
        ordered[wave] = tuple(names)
    return ordered
