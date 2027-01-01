"""Two-layer pre-flight time, storage, and cost estimator + ``--pilot`` calibration (#963).

Combines two complementary layers before launching cloud or local proteome sweeps:

1. **Layer 1 — Empirical Per-Predictor Priors** (:data:`PREDICTOR_THROUGHPUT_PROFILES`):
   Calibrated per-worker throughput (GPU and CPU pairs/s), cold-start latency,
   ZSTD-compressed Parquet bytes/row, and minimum VRAM seeded from real Modal
   and GCP Ensembl 115 proteome benchmarks. Allele-independent processing models
   are strictly accounted as 1x contexts (never multiplied by allele count).
2. **Layer 2 — Live ``runplz`` Pricing, History & Transfer Planning**:
   Queries :func:`runplz.prices.list_prices` (bundled Modal per-second GPU/CPU/RAM
   rates and GCP VM rates), tags wave functions with versioned
   :class:`runplz.performance.Workload` descriptors so ``performance.sqlite``
   tightens estimates automatically after 3 shards, and invokes
   :func:`runplz.planning.plan_call` + :func:`runplz.planning.summarize_plans`
   when ``runplz`` is available on cloud backends (falling back cleanly to
   dated reference rates when ``runplz`` is absent or unconfigured).

Also implements :func:`calibrate_estimate_from_pilot` to rescale pre-flight
time, cost, and Parquet storage projections from observed ``--pilot`` shard runs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import importlib
import logging
import math
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .planning import PredictorCapability
    from .storage import ProteomeStorageTarget

logger = logging.getLogger(__name__)

PRICING_AS_OF = "2026-12-29"

#: Warn loudly when an unfiltered sweep exceeds this many total scored pairs (#963).
UNFILTERED_LARGE_SWEEP_PAIR_THRESHOLD: int = 10_000_000

#: Reference hourly USD rates per backend/machine profile used when live
#: ``runplz.prices`` rates for the selected backend are unavailable.
REFERENCE_HOURLY_USD: dict[str, dict[str, float]] = {
    "modal": {
        "T4": 0.54,
        "L4": 0.7416,
        "A10G": 0.99,
        "L40S": 1.9908,
        "A100": 2.1888,
        "A100-40GB": 2.1888,
        "A100-80GB": 2.6892,
        "H100": 4.2912,
        "cpu_per_vcpu": 0.02358,
        "ram_per_gb": 0.007992,
    },
    "gcp": {
        "L4": 0.8536,
        "A10G": 1.15,
        "A100": 3.6734,
        "H100": 11.06,
        "cpu_per_vcpu": 0.04856,
        "ram_per_gb": 0.006,
    },
    "aws": {
        "L4": 0.81,
        "A10G": 1.006,
        "A100": 4.10,
        "H100": 12.29,
        "cpu_per_vcpu": 0.048,
        "ram_per_gb": 0.006,
    },
    "brev": {
        "L4": 0.78,
        "A10G": 0.95,
        "A100": 2.20,
        "H100": 3.60,
        "cpu_per_vcpu": 0.045,
        "ram_per_gb": 0.006,
    },
    "local": {
        "L4": 0.0,
        "A10G": 0.0,
        "A100": 0.0,
        "H100": 0.0,
        "cpu_per_vcpu": 0.0,
        "ram_per_gb": 0.0,
    },
    "docker": {
        "L4": 0.0,
        "A10G": 0.0,
        "A100": 0.0,
        "H100": 0.0,
        "cpu_per_vcpu": 0.0,
        "ram_per_gb": 0.0,
    },
    "slurm": {
        "L4": 0.0,
        "A10G": 0.0,
        "A100": 0.0,
        "H100": 0.0,
        "cpu_per_vcpu": 0.0,
        "ram_per_gb": 0.0,
    },
    "ssh": {
        "L4": 0.0,
        "A10G": 0.0,
        "A100": 0.0,
        "H100": 0.0,
        "cpu_per_vcpu": 0.0,
        "ram_per_gb": 0.0,
    },
}


@dataclass(frozen=True)
class PredictorThroughputProfile:
    """Calibrated Layer-1 empirical throughput and storage prior for one predictor (#963)."""

    throughput_pairs_per_sec_gpu: float | None
    throughput_pairs_per_sec_cpu: float
    cold_start_seconds: float = 40.0
    ideal_shard_seconds: float = 300.0
    max_workers: int = 32
    bytes_per_row_zstd: float = 14.0
    min_vram_gb: float = 0.0
    notes: str = ""

    def pairs_per_sec(self, *, use_gpu: bool) -> float:
        """Return effective pairs/sec per worker for GPU or CPU execution."""
        if use_gpu and self.throughput_pairs_per_sec_gpu is not None:
            return float(self.throughput_pairs_per_sec_gpu)
        return float(self.throughput_pairs_per_sec_cpu)

    @property
    def items_per_sec_per_worker(self) -> float:
        """Primary per-worker throughput on the predictor's default target hardware."""
        if self.throughput_pairs_per_sec_gpu is not None:
            return float(self.throughput_pairs_per_sec_gpu)
        return float(self.throughput_pairs_per_sec_cpu)

    @property
    def startup_seconds(self) -> float:
        return float(self.cold_start_seconds)


#: Empirical per-worker throughput profiles seeded from Modal L4 / CPU proteome sweeps (#963).
#: For allele-dependent models, units = (context, allele) pairs; for allele-independent
#: processing models, units = unique peptide contexts (always scored 1x).
PREDICTOR_THROUGHPUT_PROFILES: dict[str, PredictorThroughputProfile] = {
    # Class I GPU presentation / affinity / stability (calibrated against L4/T4/CPU benchmarks, #1050)
    "mhcflurry": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=75_000.0,
        throughput_pairs_per_sec_cpu=4_000.0,
        cold_start_seconds=40.0,
        ideal_shard_seconds=240.0,
        max_workers=24,
        bytes_per_row_zstd=22.0,
        min_vram_gb=8.0,
        notes="MHCflurry flanked presentation+affinity+processing (~73.5k pairs/s measured on L4 GPU)",
    ),
    "mhcflurry-no-flank": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=90_000.0,
        throughput_pairs_per_sec_cpu=5_000.0,
        cold_start_seconds=40.0,
        ideal_shard_seconds=240.0,
        max_workers=24,
        bytes_per_row_zstd=18.0,
        min_vram_gb=8.0,
        notes="MHCflurry flank-blind presentation+affinity on L4 GPU",
    ),
    "mhcprime": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=2_500.0,
        throughput_pairs_per_sec_cpu=400.0,
        cold_start_seconds=45.0,
        ideal_shard_seconds=240.0,
        max_workers=20,
        bytes_per_row_zstd=12.0,
        min_vram_gb=12.0,
        notes="MHCPrime conformer batched (~2,454 pairs/s measured on L4 GPU)",
    ),
    "bigmhc-el": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=3_800.0,
        throughput_pairs_per_sec_cpu=600.0,
        cold_start_seconds=45.0,
        ideal_shard_seconds=240.0,
        max_workers=20,
        bytes_per_row_zstd=12.0,
        min_vram_gb=10.0,
        notes="BigMHC_EL (~3,779 pairs/s measured on L4 GPU)",
    ),
    "bigmhc-im": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=3_800.0,
        throughput_pairs_per_sec_cpu=600.0,
        cold_start_seconds=45.0,
        ideal_shard_seconds=240.0,
        max_workers=20,
        bytes_per_row_zstd=10.0,
        min_vram_gb=10.0,
    ),
    "caphla-el": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=2_000.0,
        throughput_pairs_per_sec_cpu=300.0,
        cold_start_seconds=45.0,
        ideal_shard_seconds=240.0,
        max_workers=20,
        bytes_per_row_zstd=12.0,
        min_vram_gb=12.0,
        notes="CapHLA EL (~1,730 pairs/s Class I L4; ~2,178 pairs/s Class II T4)",
    ),
    "caphla-ba": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=2_000.0,
        throughput_pairs_per_sec_cpu=300.0,
        cold_start_seconds=45.0,
        ideal_shard_seconds=240.0,
        max_workers=20,
        bytes_per_row_zstd=10.0,
        min_vram_gb=12.0,
    ),
    "spearmint": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=18.0,
        throughput_pairs_per_sec_cpu=2.0,
        cold_start_seconds=45.0,
        ideal_shard_seconds=300.0,
        max_workers=16,
        bytes_per_row_zstd=12.0,
        min_vram_gb=12.0,
        notes="Pure-PyTorch SPEARMINT (815M-param ESM2-650M); measured GCP L4 bf16 ~18 pairs/s, T4 fp16 ~13 pairs/s",
    ),
    # High-fanout single-CPU ONNX / DTU binaries
    "hlapollo": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=None,
        throughput_pairs_per_sec_cpu=20.0,
        cold_start_seconds=25.0,
        ideal_shard_seconds=360.0,
        max_workers=250,
        bytes_per_row_zstd=14.0,
        min_vram_gb=0.0,
        notes="Single-thread ONNX fan-out (~16.6 pairs/s measured per 1 vCPU / 4 GB RAM container)",
    ),
    "netmhcpan42-el": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=None,
        throughput_pairs_per_sec_cpu=1_000.0,
        cold_start_seconds=20.0,
        ideal_shard_seconds=300.0,
        max_workers=128,
        bytes_per_row_zstd=12.0,
        min_vram_gb=0.0,
        notes="NetMHCpan 4.2 EL binary (~1,018 pairs/s measured per 2-vCPU dtu_cpu worker)",
    ),
    "netmhcpan42-ba": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=None,
        throughput_pairs_per_sec_cpu=1_000.0,
        cold_start_seconds=20.0,
        ideal_shard_seconds=300.0,
        max_workers=128,
        bytes_per_row_zstd=12.0,
        min_vram_gb=0.0,
    ),
    "netmhcstabpan": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=None,
        throughput_pairs_per_sec_cpu=600.0,
        cold_start_seconds=20.0,
        ideal_shard_seconds=300.0,
        max_workers=128,
        bytes_per_row_zstd=12.0,
        min_vram_gb=0.0,
    ),
    "mixmhcpred": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=None,
        throughput_pairs_per_sec_cpu=18_000.0,
        cold_start_seconds=20.0,
        ideal_shard_seconds=240.0,
        max_workers=32,
        bytes_per_row_zstd=12.0,
        min_vram_gb=0.0,
    ),
    # Class II predictors
    "netmhciipan43-el": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=None,
        throughput_pairs_per_sec_cpu=500.0,
        cold_start_seconds=20.0,
        ideal_shard_seconds=300.0,
        max_workers=128,
        bytes_per_row_zstd=14.0,
        min_vram_gb=0.0,
    ),
    "netmhciipan43-ba": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=None,
        throughput_pairs_per_sec_cpu=500.0,
        cold_start_seconds=20.0,
        ideal_shard_seconds=300.0,
        max_workers=128,
        bytes_per_row_zstd=14.0,
        min_vram_gb=0.0,
    ),
    "deepmhciipro-el": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=3_000.0,
        throughput_pairs_per_sec_cpu=400.0,
        cold_start_seconds=45.0,
        ideal_shard_seconds=240.0,
        max_workers=20,
        bytes_per_row_zstd=14.0,
        min_vram_gb=12.0,
    ),
    "deepmhciipro-ba": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=3_000.0,
        throughput_pairs_per_sec_cpu=400.0,
        cold_start_seconds=45.0,
        ideal_shard_seconds=240.0,
        max_workers=20,
        bytes_per_row_zstd=14.0,
        min_vram_gb=12.0,
    ),
    "aegis": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=3_000.0,
        throughput_pairs_per_sec_cpu=400.0,
        cold_start_seconds=45.0,
        ideal_shard_seconds=240.0,
        max_workers=20,
        bytes_per_row_zstd=12.0,
        min_vram_gb=12.0,
    ),
    "hlaiipred": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=2_500.0,
        throughput_pairs_per_sec_cpu=350.0,
        cold_start_seconds=45.0,
        ideal_shard_seconds=240.0,
        max_workers=20,
        bytes_per_row_zstd=12.0,
        min_vram_gb=12.0,
    ),
    "mixmhc2pred": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=None,
        throughput_pairs_per_sec_cpu=6_000.0,
        cold_start_seconds=20.0,
        ideal_shard_seconds=240.0,
        max_workers=48,
        bytes_per_row_zstd=12.0,
        min_vram_gb=0.0,
    ),
    "prepibind-ms": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=3_000.0,
        throughput_pairs_per_sec_cpu=400.0,
        cold_start_seconds=45.0,
        ideal_shard_seconds=240.0,
        max_workers=16,
        bytes_per_row_zstd=10.0,
        min_vram_gb=8.0,
    ),
    "graph-pmhc": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=1_500.0,
        throughput_pairs_per_sec_cpu=200.0,
        cold_start_seconds=45.0,
        ideal_shard_seconds=240.0,
        max_workers=20,
        bytes_per_row_zstd=14.0,
        min_vram_gb=16.0,
    ),
    # Allele-independent antigen processing (run ONCE per unique context)
    "pepsickle": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=100_000.0,
        throughput_pairs_per_sec_cpu=650.0,
        cold_start_seconds=25.0,
        ideal_shard_seconds=240.0,
        max_workers=32,
        bytes_per_row_zstd=20.0,
        min_vram_gb=4.0,
        notes="Single-pass 4-mode Pepsickle cleavage (~100k ctx/s on L4 GPU vs ~620 ctx/s on 4-vCPU CPU)",
    ),
    "deeptap": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=35_000.0,
        throughput_pairs_per_sec_cpu=1_800.0,
        cold_start_seconds=40.0,
        ideal_shard_seconds=240.0,
        max_workers=16,
        bytes_per_row_zstd=14.0,
        min_vram_gb=8.0,
        notes="DeepTAP k=0..4 precursor overhangs capped <= 17 aa on L4 GPU",
    ),
    "eramer": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=None,
        throughput_pairs_per_sec_cpu=8_000.0,
        cold_start_seconds=25.0,
        ideal_shard_seconds=240.0,
        max_workers=32,
        bytes_per_row_zstd=18.0,
        min_vram_gb=0.0,
        notes="ERAMER k=0,3,4 ERAP1 trimming (4-vCPU CPU)",
    ),
    "human-tapsmm": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=None,
        throughput_pairs_per_sec_cpu=60_000.0,
        cold_start_seconds=15.0,
        ideal_shard_seconds=180.0,
        max_workers=16,
        bytes_per_row_zstd=12.0,
        min_vram_gb=0.0,
    ),
    "mouse-tapsmm": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=None,
        throughput_pairs_per_sec_cpu=60_000.0,
        cold_start_seconds=15.0,
        ideal_shard_seconds=180.0,
        max_workers=16,
        bytes_per_row_zstd=12.0,
        min_vram_gb=0.0,
    ),
    "netcleave-i": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=None,
        throughput_pairs_per_sec_cpu=10_000.0,
        cold_start_seconds=30.0,
        ideal_shard_seconds=240.0,
        max_workers=24,
        bytes_per_row_zstd=10.0,
        min_vram_gb=0.0,
    ),
    "netcleave-ii": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=None,
        throughput_pairs_per_sec_cpu=10_000.0,
        cold_start_seconds=30.0,
        ideal_shard_seconds=240.0,
        max_workers=24,
        bytes_per_row_zstd=10.0,
        min_vram_gb=0.0,
    ),
    "merops": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=None,
        throughput_pairs_per_sec_cpu=80_000.0,
        cold_start_seconds=15.0,
        ideal_shard_seconds=180.0,
        max_workers=16,
        bytes_per_row_zstd=14.0,
        min_vram_gb=0.0,
    ),
    "mhcflurry-processing": PredictorThroughputProfile(
        throughput_pairs_per_sec_gpu=120_000.0,
        throughput_pairs_per_sec_cpu=4_000.0,
        cold_start_seconds=40.0,
        ideal_shard_seconds=240.0,
        max_workers=16,
        bytes_per_row_zstd=12.0,
        min_vram_gb=6.0,
    ),
}

DEFAULT_THROUGHPUT_PROFILE = PredictorThroughputProfile(
    throughput_pairs_per_sec_gpu=20_000.0,
    throughput_pairs_per_sec_cpu=4_000.0,
    cold_start_seconds=30.0,
    ideal_shard_seconds=240.0,
    max_workers=16,
    bytes_per_row_zstd=14.0,
    min_vram_gb=0.0,
)


def get_throughput_profile(predictor_name: str) -> PredictorThroughputProfile:
    """Return the calibrated Layer-1 throughput profile for *predictor_name*.

    Resolves versioned NetMHCpan and NetMHCIIpan release names (for example
    ``netmhcpan-4.2f-el``, ``netMHCpan-4.2c``, ``netmhciipan43k-static-el``,
    or ``netmhcpan42-el-no-flank``) and generic ``<model>-flank<N>`` /
    ``<model>-no-flank`` variants onto their matching base predictor profile
    rather than falling back to the generic default.
    """
    key = str(predictor_name).strip().lower()
    if key in PREDICTOR_THROUGHPUT_PROFILES:
        return PREDICTOR_THROUGHPUT_PROFILES[key]

    from .planning import parse_flank_variant_spec, parse_pan_release_spec

    base_name, _ = parse_flank_variant_spec(key)
    if base_name != key and base_name in PREDICTOR_THROUGHPUT_PROFILES:
        return PREDICTOR_THROUGHPUT_PROFILES[base_name]

    pan_spec = parse_pan_release_spec(key) or parse_pan_release_spec(base_name)
    if pan_spec is not None:
        if pan_spec.family == "netmhciipan":
            fallback_key = "netmhciipan43-ba" if pan_spec.mode == "ba" else "netmhciipan43-el"
        else:
            fallback_key = (
                "netmhcpan42-ba"
                if (pan_spec.mode == "ba" or pan_spec.mode is None)
                else "netmhcpan42-el"
            )
        return PREDICTOR_THROUGHPUT_PROFILES[fallback_key]
    return DEFAULT_THROUGHPUT_PROFILE


def _sanitize_runplz_label(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "-", str(raw).strip()).strip(".-")
    if not cleaned:
        cleaned = "workload"
    if not re.match(r"^[a-zA-Z0-9_]", cleaned):
        cleaned = "w" + cleaned
    return cleaned[:95]


def make_runplz_workload_key(predictor_name: str, version: str | None = None) -> str:
    """Build a versioned ``runplz.performance.Workload`` key (``topiary-<pred>-v<ver>``)."""
    ver = version
    if not ver:
        from .. import __version__ as topiary_version

        ver = topiary_version
    return _sanitize_runplz_label(f"topiary-{predictor_name}-v{ver}")


def build_runplz_workload(
    predictor_name: str,
    n_units: int,
    *,
    version: str | None = None,
    unit: str = "pair",
) -> Any | None:
    """Construct a versioned :class:`runplz.performance.Workload` when ``runplz`` is installed."""
    key = make_runplz_workload_key(predictor_name, version=version)
    safe_units = max(1, int(n_units))
    safe_unit = _sanitize_runplz_label(unit)
    try:
        perf_mod = importlib.import_module("runplz.performance")
        workload_cls = getattr(perf_mod, "Workload", None)
        if workload_cls is not None:
            return workload_cls(key=key, units=safe_units, unit=safe_unit)
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        logger.debug("runplz.performance.Workload unavailable: %s", exc)
    try:
        runplz_mod = importlib.import_module("runplz")
        workload_cls = getattr(runplz_mod, "Workload", None)
        if workload_cls is not None:
            return workload_cls(key=key, units=safe_units, unit=safe_unit)
    except (ImportError, AttributeError, TypeError, ValueError) as exc:
        logger.debug("runplz.Workload unavailable: %s", exc)
    return None


@dataclass(frozen=True)
class PredictorScheduleEstimate:
    """Workload, hardware allocation, time, compute/transfer cost, and storage estimate for one predictor."""

    predictor: str
    wave_name: str
    stage_group: str
    mhc_class: str
    is_allele_dependent: bool
    flank_radius_n: int
    flank_radius_c: int
    max_precursor_length: int | None
    n_contexts: int
    n_alleles: int
    n_items: int
    gpu: str | None
    cpu: int
    memory_gb: int
    n_shards: int
    parallel_workers: int
    hourly_rate_usd_per_worker: float
    estimated_compute_hours: float
    estimated_wall_minutes: float
    wall_minutes_low: float
    wall_minutes_high: float
    estimated_cost_usd: float
    cost_usd_low: float
    cost_usd_high: float
    estimated_output_mb: float
    estimated_transfer_usd: float = 0.0
    workload_key: str = ""
    duration_source: str = "empirical_prior"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProteomeCostAndScheduleEstimate:
    """Aggregate pre-launch cost, time, parallel machine plan, storage, and transfer estimate."""

    backend: str
    pricing_source: str
    pricing_as_of: str
    total_items: int
    total_compute_hours: float
    critical_path_wall_minutes: float
    wall_minutes_low: float
    wall_minutes_high: float
    estimated_cost_usd: float
    cost_usd_low: float
    cost_usd_high: float
    estimated_archive_gb: float
    peak_parallel_gpus: int
    peak_parallel_cpus: int
    estimated_transfer_usd: float = 0.0
    max_cost_usd_budget: float | None = None
    within_budget: bool = True
    warnings: tuple[str, ...] = field(default_factory=tuple)
    predictor_estimates: tuple[PredictorScheduleEstimate, ...] = field(default_factory=tuple)
    wave_stages: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    runplz_plan_summary: dict[str, Any] | None = None

    @property
    def total_cost_usd_high(self) -> float:
        """Upper-bound total USD including compute and estimated cross-region transfer."""
        return float(self.cost_usd_high) + float(self.estimated_transfer_usd)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "pricing_source": self.pricing_source,
            "pricing_as_of": self.pricing_as_of,
            "total_items": self.total_items,
            "total_compute_hours": round(self.total_compute_hours, 3),
            "critical_path_wall_minutes": round(self.critical_path_wall_minutes, 2),
            "wall_minutes_range": [round(self.wall_minutes_low, 2), round(self.wall_minutes_high, 2)],
            "estimated_cost_usd": round(self.estimated_cost_usd, 4),
            "cost_usd_range": [round(self.cost_usd_low, 4), round(self.cost_usd_high, 4)],
            "estimated_transfer_usd": round(self.estimated_transfer_usd, 4),
            "estimated_total_usd_high": round(self.total_cost_usd_high, 4),
            "estimated_archive_gb": round(self.estimated_archive_gb, 4),
            "peak_parallel_gpus": self.peak_parallel_gpus,
            "peak_parallel_cpus": self.peak_parallel_cpus,
            "max_cost_usd_budget": self.max_cost_usd_budget,
            "within_budget": self.within_budget,
            "warnings": list(self.warnings),
            "wave_stages": list(self.wave_stages),
            "runplz_plan_summary": self.runplz_plan_summary,
            "predictors": [p.to_dict() for p in self.predictor_estimates],
        }


def resolve_worker_hourly_rate_usd(
    backend: str,
    *,
    gpu: str | None,
    cpu: int,
    memory_gb: int,
) -> tuple[float, str]:
    """Return ``(hourly_usd_per_worker, pricing_source)`` using ``runplz.prices`` when available.

    Supports both Modal per-second GPU/CPU/memory rates (``modal/default/on_demand``)
    and GCP on-demand machine rates from :func:`runplz.prices.list_prices`, falling
    back cleanly to :data:`REFERENCE_HOURLY_USD` when ``runplz`` is uninstalled or
    lacks a rate card for the requested backend.
    """
    norm_backend = str(backend).strip().lower()
    if norm_backend in ("local", "docker", "slurm", "ssh"):
        return 0.0, f"local/institutional ({norm_backend})"

    # Query runplz.prices for live bundled Modal & GCP rate cards when installed
    if norm_backend in ("modal", "gcp"):
        try:
            prices_mod = importlib.import_module("runplz.prices")
            table = prices_mod.list_prices()
            all_rates = table.get("rates", {})
            if norm_backend == "modal":
                m_rates = all_rates.get("modal/default/on_demand", {})
                if m_rates:
                    vcpu_s = float(m_rates.get("vcpu_second", 0.0))
                    mem_s = float(m_rates.get("memory_gib_second", 0.0))
                    # runplz Modal cpu= is physical cores (2 vCPUs each); keep billing consistent
                    total_per_sec = (float(cpu) * 2.0 * vcpu_s) + (float(memory_gb) * mem_s)
                    if gpu:
                        gpu_map = m_rates.get("gpu_second", {})
                        gpu_key = str(gpu).upper()
                        if gpu_key == "A100":
                            gpu_key = "A100-40GB"
                        gpu_s = gpu_map.get(gpu_key)
                        if gpu_s is not None:
                            total_per_sec += float(gpu_s)
                    as_of = str(m_rates.get("as_of", table.get("as_of", PRICING_AS_OF)))
                    return total_per_sec * 3600.0, f"runplz.prices:modal ({as_of})"
            elif norm_backend == "gcp":
                g_rates = all_rates.get("gcp/us-east1/on_demand", {}).get("machines", {})
                as_of = str(table.get("as_of", PRICING_AS_OF))
                if gpu == "L4":
                    shape = "g2-standard-8" if cpu >= 8 else "g2-standard-4"
                    if shape in g_rates:
                        return float(g_rates[shape]), f"runplz.prices:gcp ({as_of})"
                elif gpu == "A100" and "a2-highgpu-1g" in g_rates:
                    return float(g_rates["a2-highgpu-1g"]), f"runplz.prices:gcp ({as_of})"
                elif gpu is None:
                    v = min((2, 4, 8, 16, 32, 64), key=lambda x: (x < cpu, abs(x - cpu)))
                    shape = f"n2-standard-{v}"
                    if shape in g_rates:
                        return float(g_rates[shape]), f"runplz.prices:gcp ({as_of})"
        except (ImportError, AttributeError, KeyError, TypeError, ValueError, OSError) as exc:
            logger.debug("runplz.prices lookup fell back to reference rates: %s", exc)

    rates_map = REFERENCE_HOURLY_USD.get(norm_backend, REFERENCE_HOURLY_USD["modal"])
    if gpu:
        gpu_key = str(gpu).upper()
        gpu_rate = float(rates_map.get(gpu_key, rates_map["L4"]))
        if norm_backend == "modal":
            total = (
                gpu_rate
                + float(cpu) * 2.0 * rates_map["cpu_per_vcpu"]
                + float(memory_gb) * rates_map["ram_per_gb"]
            )
            return total, f"reference:{norm_backend} ({PRICING_AS_OF})"
        return gpu_rate, f"reference:{norm_backend} ({PRICING_AS_OF})"

    cpu_mult = 2.0 if norm_backend == "modal" else 1.0
    cpu_rate = (
        float(cpu) * cpu_mult * rates_map["cpu_per_vcpu"]
        + float(memory_gb) * rates_map["ram_per_gb"]
    )
    return cpu_rate, f"reference:{norm_backend} ({PRICING_AS_OF})"


def _try_runplz_plan_refinement(
    estimates: list[PredictorScheduleEstimate],
    *,
    backend: str,
    storage_target: ProteomeStorageTarget | None = None,
    preflight: bool = False,
) -> tuple[list[PredictorScheduleEstimate], dict[str, Any] | None, str | None]:
    """Layer 2: refine per-wave cost/transfer/duration bounds using ``runplz.planning.plan_call()``.

    Returns updated estimates, ``summarize_plans()`` output (if available), and
    an updated pricing source label. Never raises on missing ``runplz`` or
    unconfigured provider credentials.
    """
    norm_backend = str(backend).strip().lower()
    if norm_backend in ("local", "docker", "ssh", "auto") or not estimates:
        return estimates, None, None
    try:
        runplz_mod = importlib.import_module("runplz")
        plan_mod = importlib.import_module("runplz.planning")
        plan_call = getattr(plan_mod, "plan_call", None)
        summarize_plans = getattr(plan_mod, "summarize_plans", None)
        if not callable(plan_call) or not callable(getattr(runplz_mod, "App", None)):
            return estimates, None, None
    except (ImportError, AttributeError) as exc:
        logger.debug("runplz.planning.plan_call unavailable: %s", exc)
        return estimates, None, None

    volumes = None
    outputs = None
    if storage_target is not None:
        try:
            from .storage import build_runplz_storage_spec

            spec = build_runplz_storage_spec(storage_target)
            volumes = spec.get("volumes") or None
            outputs = spec.get("outputs") or None
        except (ImportError, AttributeError, ValueError, TypeError, RuntimeError) as exc:
            logger.debug("Could not attach cloud storage spec to runplz plan_call: %s", exc)

    app = runplz_mod.App(name="topiary-proteome-plan")

    def _plan_noop(_payload: dict[str, Any]) -> None:
        return None

    updated: list[PredictorScheduleEstimate] = []
    stage_plans: dict[str, list[dict[str, Any]]] = {}
    pricing_src: str | None = None

    for est in estimates:
        if est.n_items <= 0 or est.n_shards <= 0:
            updated.append(est)
            continue
        per_shard_units = max(1, int(math.ceil(est.n_items / max(1, est.n_shards))))
        workload = build_runplz_workload(est.predictor, per_shard_units, unit="pair")
        per_shard_lo = max(1.0, (est.wall_minutes_low * 60.0) / max(1, math.ceil(est.n_shards / max(1, est.parallel_workers))))
        per_shard_hi = max(per_shard_lo, (est.wall_minutes_high * 60.0) / max(1, math.ceil(est.n_shards / max(1, est.parallel_workers))))
        fn_kwargs: dict[str, Any] = {
            "gpu": est.gpu,
            "min_cpu": est.cpu,
            "min_memory": est.memory_gb,
            "stage": est.wave_name,
        }
        if workload is not None:
            fn_kwargs["workload"] = workload
        if volumes:
            fn_kwargs["volumes"] = volumes
        if outputs:
            fn_kwargs["outputs"] = outputs
        try:
            decorated = app.function(**fn_kwargs)(_plan_noop)
            plan_res = plan_call(
                decorated,
                norm_backend,
                duration_seconds=(per_shard_lo, per_shard_hi),
                n_shards=max(1, int(est.n_shards)),
                max_concurrency=max(1, int(est.parallel_workers)),
                preflight=preflight,
            )
        except (ImportError, RuntimeError, ValueError, TypeError, OSError, AttributeError, KeyError) as exc:
            logger.debug("runplz.planning.plan_call skipped for %s: %s", est.predictor, exc)
            updated.append(est)
            continue

        if not isinstance(plan_res, Mapping):
            updated.append(est)
            continue

        summary = plan_res.get("summary") or {}
        alloc_bounds = summary.get("allocation_usd")
        transfer_bounds = summary.get("transfer_usd")
        wall_bounds = summary.get("wall_seconds")
        cands = plan_res.get("candidates") or []
        first_est = cands[0].get("estimate", {}) if cands and isinstance(cands[0], Mapping) else {}
        dur_source = str(first_est.get("duration_source") or "runplz.plan_call")

        # Pull observed performance.sqlite duration if available (>= 3 historical shards)
        perf_info = cands[0].get("performance", {}) if cands and isinstance(cands[0], Mapping) else {}
        if isinstance(perf_info, Mapping) and perf_info.get("status") == "estimated":
            dur_source = f"runplz.performance ({perf_info.get('samples', 3)} shards)"

        new_cost_lo = est.cost_usd_low
        new_cost_hi = est.cost_usd_high
        new_cost_mid = est.estimated_cost_usd
        if isinstance(alloc_bounds, (list, tuple)) and len(alloc_bounds) == 2:
            new_cost_lo = float(alloc_bounds[0])
            new_cost_hi = float(alloc_bounds[1])
            new_cost_mid = 0.5 * (new_cost_lo + new_cost_hi)
            as_of = first_est.get("as_of", PRICING_AS_OF)
            pricing_src = f"runplz.plan_call:{norm_backend} ({as_of})"

        new_transfer = est.estimated_transfer_usd
        if isinstance(transfer_bounds, (list, tuple)) and len(transfer_bounds) == 2:
            new_transfer = float(transfer_bounds[1])

        new_wall_lo = est.wall_minutes_low
        new_wall_hi = est.wall_minutes_high
        new_wall_mid = est.estimated_wall_minutes
        if isinstance(wall_bounds, (list, tuple)) and len(wall_bounds) == 2:
            new_wall_lo = float(wall_bounds[0]) / 60.0
            new_wall_hi = float(wall_bounds[1]) / 60.0
            new_wall_mid = 0.5 * (new_wall_lo + new_wall_hi)

        updated.append(
            PredictorScheduleEstimate(
                predictor=est.predictor,
                wave_name=est.wave_name,
                stage_group=est.stage_group,
                mhc_class=est.mhc_class,
                is_allele_dependent=est.is_allele_dependent,
                flank_radius_n=est.flank_radius_n,
                flank_radius_c=est.flank_radius_c,
                max_precursor_length=est.max_precursor_length,
                n_contexts=est.n_contexts,
                n_alleles=est.n_alleles,
                n_items=est.n_items,
                gpu=est.gpu,
                cpu=est.cpu,
                memory_gb=est.memory_gb,
                n_shards=est.n_shards,
                parallel_workers=est.parallel_workers,
                hourly_rate_usd_per_worker=est.hourly_rate_usd_per_worker,
                estimated_compute_hours=est.estimated_compute_hours,
                estimated_wall_minutes=new_wall_mid,
                wall_minutes_low=new_wall_lo,
                wall_minutes_high=new_wall_hi,
                estimated_cost_usd=new_cost_mid,
                cost_usd_low=new_cost_lo,
                cost_usd_high=new_cost_hi,
                estimated_output_mb=est.estimated_output_mb,
                estimated_transfer_usd=new_transfer,
                workload_key=est.workload_key,
                duration_source=dur_source,
            )
        )
        stage_plans.setdefault(est.stage_group, []).append(dict(plan_res))

    plan_summary: dict[str, Any] | None = None
    if stage_plans and callable(summarize_plans):
        ordered_waves = [
            stage_plans[k]
            for k in ("wave_0_prefilter", "wave_1_parallel")
            if k in stage_plans and stage_plans[k]
        ]
        if ordered_waves:
            try:
                plan_summary = dict(summarize_plans(ordered_waves))
            except (ImportError, RuntimeError, ValueError, TypeError, AttributeError, KeyError) as exc:
                logger.debug("runplz.planning.summarize_plans skipped: %s", exc)
                plan_summary = None

    return updated, plan_summary, pricing_src


def estimate_proteome_cost_and_schedule(
    capabilities: Sequence[PredictorCapability],
    *,
    backend: str,
    n_class1_contexts: int,
    n_class2_contexts: int = 0,
    n_class1_alleles: int = 0,
    n_class2_alleles: int = 0,
    n_other_alleles: int = 0,
    per_predictor_contexts: Mapping[str, int] | None = None,
    compatible_alleles_by_predictor: Mapping[str, Sequence[str]] | None = None,
    prefilter_predictors: Sequence[str] | None = None,
    prefilter_predictor: str | None = None,
    prefilter_retention_fraction: float = 0.08,
    candidate_allele_mask_avg_alleles: float | None = None,
    colocate_pepsickle_on_gpu: bool = False,
    max_workers: int | None = None,
    target_wall_minutes: float = 30.0,
    target_shard_minutes: float = 5.0,
    max_cost_usd: float | None = None,
    storage_target: ProteomeStorageTarget | None = None,
    use_runplz_plan_call: bool = True,
    preflight: bool = False,
) -> ProteomeCostAndScheduleEstimate:
    """Two-layer pre-flight time, storage, and cost estimator for :func:`predict_proteome` (#963).

    Combines Layer-1 calibrated throughput priors (:data:`PREDICTOR_THROUGHPUT_PROFILES`)
    with Layer-2 :func:`runplz.prices.list_prices` and :func:`runplz.planning.plan_call`
    when ``runplz`` is available on cloud backends. Checks ``max_cost_usd`` against
    high estimate for compute and transfer under the stated retention assumption.

    Parameters
    ----------
    capabilities : sequence of PredictorCapability
        Requested outputs. A prefilter-only predictor is charged separately.
    prefilter_retention_fraction : float
        Estimated fraction of screened inputs retained, from 0 to 1. The
        percentile rank cutoff controls execution independently.
    compatible_alleles_by_predictor : mapping, optional
        Actual targets per predictor. Without a mapping, assume coverage
        of the entire supported class. Overlapping screens count once.

    Returns
    -------
    ProteomeCostAndScheduleEstimate
        Per-model work and the resulting time, storage and budget estimates.
    """
    from .alleles import split_alleles_by_mhc_class
    from .planning import CONTAINER_WAVES, resolve_predictor_capability

    if not 0 <= prefilter_retention_fraction <= 1:
        raise ValueError("prefilter_retention_fraction must be between 0 and 1.")
    pf_set: set[str] = set()
    if prefilter_predictors:
        pf_set.update(str(p).strip().lower() for p in prefilter_predictors if str(p).strip())
    if prefilter_predictor:
        pf_set.add(str(prefilter_predictor).strip().lower())

    # A screen can be absent from the requested output predictors. Charge it
    # once, at full cost, and union its coverage with that of other screens.
    by_name = {c.name.lower(): c for c in capabilities}
    screens = [
        by_name[name] if name in by_name else resolve_predictor_capability(name)
        for name in sorted(pf_set)
    ]
    pf_set = {c.name.lower() for c in screens}
    for screen in screens:
        by_name.setdefault(screen.name.lower(), screen)
    capabilities = tuple(by_name.values())
    compatible = compatible_alleles_by_predictor or {}
    populations = {"I": n_class1_alleles + n_other_alleles, "II": n_class2_alleles}
    targets = {}
    for name, alleles in compatible.items():
        c1, c2, other = split_alleles_by_mhc_class(alleles)
        targets[name] = {"I": set(c1 + other), "II": set(c2)}
    screened: dict[str, set[str]] = {"I": set(), "II": set()}
    full_classes: set[str] = set()
    for screen in screens:
        if not screen.is_allele_dependent:
            raise ValueError(f"Prefilter {screen.name!r} must score alleles.")
        for cls in populations:
            if screen.mhc_class not in (cls, "both"):
                continue
            if screen.name in targets:
                screened[cls].update(targets[screen.name][cls])
            else:
                full_classes.add(cls)

    has_torch_gpu = any(c.wave_profile == "torch_pmhc_gpu" for c in capabilities)
    estimates: list[PredictorScheduleEstimate] = []
    pricing_source = f"reference:{backend} ({PRICING_AS_OF})"
    local_mode = str(backend).strip().lower() in ("local", "docker")

    for cap in capabilities:
        wave_name = cap.wave_profile
        if colocate_pepsickle_on_gpu and has_torch_gpu and cap.name == "pepsickle":
            wave_name = "torch_pmhc_gpu"
        wave_cfg = CONTAINER_WAVES.get(wave_name, CONTAINER_WAVES["proc_cpu"])
        prof = get_throughput_profile(cap.name)

        is_prefilter = cap.name.lower() in pf_set
        stage_group = "wave_0_prefilter" if is_prefilter else "wave_1_parallel"

        # Count screened and unscreened pairs separately, even when two
        # predictors support different subsets of the same MHC class.
        counts = {"I": n_class1_contexts, "II": n_class2_contexts}
        exact = (per_predictor_contexts or {}).get(cap.name)
        classes = [cap.mhc_class] if cap.mhc_class in counts else list(counts)
        n_al = n_ctx = n_items = 0
        if not cap.is_allele_dependent:
            # Processing runs once on the peptide union. Do not assume a
            # per-allele reduction for a partially covered population.
            n_ctx = int(exact) if exact is not None else sum(counts[cls] for cls in classes)
            active = [cls for cls in classes if counts[cls] and populations[cls]]
            if active and all(
                cls in full_classes or len(screened[cls]) >= populations[cls] for cls in active
            ):
                n_ctx = round(n_ctx * prefilter_retention_fraction)
            n_items = n_ctx
        else:
            for cls in classes:
                named = targets.get(cap.name, {}).get(cls)
                total = len(named) if named is not None else populations[cls]
                if not total:
                    continue
                n_al += total
                contexts = counts[cls]
                if exact is not None:
                    contexts = min(contexts, exact) if len(classes) > 1 else exact
                covered = 0
                if not is_prefilter:
                    if cls in full_classes:
                        covered = total
                    elif named is not None:
                        covered = len(named.intersection(screened[cls]))
                    else:
                        covered = min(total, len(screened[cls]))
                kept = round(contexts * prefilter_retention_fraction)
                if contexts and prefilter_retention_fraction > 0:
                    kept = max(1, kept)
                # n_contexts is the input envelope if even one allele needs
                # the whole class. n_items is the actual pair count estimate.
                n_ctx += kept if covered == total else contexts
                n_items += covered * kept + (total - covered) * contexts
            if cap.name == "hlapollo" and candidate_allele_mask_avg_alleles is not None:
                n_items = min(n_items, round(n_ctx * candidate_allele_mask_avg_alleles))

        gpu = wave_cfg.get("gpu")
        cpu = int(wave_cfg.get("cpu", 4))
        mem_gb = int(wave_cfg.get("memory_gb", 16))
        hourly_rate, src = resolve_worker_hourly_rate_usd(
            backend, gpu=gpu, cpu=cpu, memory_gb=mem_gb
        )
        pricing_source = src
        wk_key = make_runplz_workload_key(cap.name)

        if n_items <= 0:
            estimates.append(
                PredictorScheduleEstimate(
                    predictor=cap.name,
                    wave_name=wave_name,
                    stage_group=stage_group,
                    mhc_class=cap.mhc_class,
                    is_allele_dependent=cap.is_allele_dependent,
                    flank_radius_n=cap.flank_radius_n,
                    flank_radius_c=cap.flank_radius_c,
                    max_precursor_length=cap.max_precursor_length,
                    n_contexts=n_ctx,
                    n_alleles=n_al,
                    n_items=0,
                    gpu=gpu,
                    cpu=cpu,
                    memory_gb=mem_gb,
                    n_shards=0,
                    parallel_workers=0,
                    hourly_rate_usd_per_worker=hourly_rate,
                    estimated_compute_hours=0.0,
                    estimated_wall_minutes=0.0,
                    wall_minutes_low=0.0,
                    wall_minutes_high=0.0,
                    estimated_cost_usd=0.0,
                    cost_usd_low=0.0,
                    cost_usd_high=0.0,
                    estimated_output_mb=0.0,
                    estimated_transfer_usd=0.0,
                    workload_key=wk_key,
                )
            )
            continue

        use_gpu = (gpu is not None) and (not local_mode)
        rate_per_worker = prof.pairs_per_sec(use_gpu=use_gpu)
        raw_compute_sec = float(n_items) / max(1.0, rate_per_worker)

        worker_cap = prof.max_workers
        if max_workers is not None:
            worker_cap = max(1, min(worker_cap, int(max_workers)))
        if local_mode:
            worker_cap = 1

        shard_sec = max(60.0, float(target_shard_minutes) * 60.0)
        target_sec = max(60.0, float(target_wall_minutes) * 60.0)
        ideal_shards = max(1, int(math.ceil(raw_compute_sec / shard_sec)))
        needed_for_wall = max(1, int(math.ceil(raw_compute_sec / target_sec)))
        n_shards = max(ideal_shards, needed_for_wall)
        if local_mode:
            n_shards = 1
            parallel_workers = 1
        else:
            parallel_workers = max(1, min(worker_cap, n_shards))
            n_shards = min(n_shards, parallel_workers * 4)

        startup_total_sec = 0.0 if local_mode else float(parallel_workers) * prof.cold_start_seconds
        total_billed_sec = raw_compute_sec + startup_total_sec
        compute_hours = total_billed_sec / 3600.0
        wall_sec = (0.0 if local_mode else prof.cold_start_seconds) + (
            raw_compute_sec / float(parallel_workers)
        )
        wall_min = wall_sec / 60.0
        cost_usd = compute_hours * hourly_rate
        out_mb = (float(n_items) * prof.bytes_per_row_zstd) / (1024.0 * 1024.0)

        estimates.append(
            PredictorScheduleEstimate(
                predictor=cap.name,
                wave_name=wave_name,
                stage_group=stage_group,
                mhc_class=cap.mhc_class,
                is_allele_dependent=cap.is_allele_dependent,
                flank_radius_n=cap.flank_radius_n,
                flank_radius_c=cap.flank_radius_c,
                max_precursor_length=cap.max_precursor_length,
                n_contexts=n_ctx,
                n_alleles=n_al,
                n_items=n_items,
                gpu=gpu,
                cpu=cpu,
                memory_gb=mem_gb,
                n_shards=n_shards,
                parallel_workers=parallel_workers,
                hourly_rate_usd_per_worker=hourly_rate,
                estimated_compute_hours=compute_hours,
                estimated_wall_minutes=wall_min,
                wall_minutes_low=wall_min * 0.75,
                wall_minutes_high=wall_min * 1.45,
                estimated_cost_usd=cost_usd,
                cost_usd_low=cost_usd * 0.80,
                cost_usd_high=cost_usd * 1.40,
                estimated_output_mb=out_mb,
                estimated_transfer_usd=0.0,
                workload_key=wk_key,
                duration_source="empirical_prior",
            )
        )

    # Layer 2 refinement via runplz.planning.plan_call() + summarize_plans()
    runplz_plan_summary: dict[str, Any] | None = None
    if use_runplz_plan_call and not local_mode:
        estimates, runplz_plan_summary, plan_pricing_src = _try_runplz_plan_refinement(
            estimates,
            backend=backend,
            storage_target=storage_target,
            preflight=preflight,
        )
        if plan_pricing_src:
            pricing_source = plan_pricing_src

    return _aggregate_schedule_estimates(
        estimates,
        backend=backend,
        pricing_source=pricing_source,
        n_class1_contexts=n_class1_contexts,
        n_class2_contexts=n_class2_contexts,
        has_prefilter=bool(pf_set),
        max_cost_usd=max_cost_usd,
        runplz_plan_summary=runplz_plan_summary,
    )


def _aggregate_schedule_estimates(
    estimates: Sequence[PredictorScheduleEstimate],
    *,
    backend: str,
    pricing_source: str,
    n_class1_contexts: int,
    n_class2_contexts: int,
    has_prefilter: bool,
    max_cost_usd: float | None,
    runplz_plan_summary: dict[str, Any] | None = None,
) -> ProteomeCostAndScheduleEstimate:
    local_mode = str(backend).strip().lower() in ("local", "docker")
    stages_out: list[dict[str, Any]] = []
    critical_wall_min = 0.0
    critical_wall_lo = 0.0
    critical_wall_hi = 0.0
    peak_gpus = 0
    peak_cpus = 0

    for stage_key in ("wave_0_prefilter", "wave_1_parallel"):
        stage_preds = [e for e in estimates if e.stage_group == stage_key and e.n_items > 0]
        if not stage_preds:
            continue
        by_wave: dict[str, list[PredictorScheduleEstimate]] = {}
        for e in stage_preds:
            by_wave.setdefault(e.wave_name, []).append(e)

        wave_walls: list[float] = []
        wave_walls_lo: list[float] = []
        wave_walls_hi: list[float] = []
        stage_gpus = 0
        stage_cpus = 0
        for items in by_wave.values():
            wave_walls.append(sum(i.estimated_wall_minutes for i in items))
            wave_walls_lo.append(sum(i.wall_minutes_low for i in items))
            wave_walls_hi.append(sum(i.wall_minutes_high for i in items))
            max_w = max(i.parallel_workers for i in items)
            has_gpu = any(i.gpu is not None for i in items)
            w_cpu = max(i.cpu for i in items)
            if has_gpu:
                stage_gpus += max_w
            stage_cpus += max_w * w_cpu

        agg = sum if local_mode else max
        stage_wall = agg(wave_walls)
        critical_wall_min += stage_wall
        critical_wall_lo += agg(wave_walls_lo)
        critical_wall_hi += agg(wave_walls_hi)
        peak_gpus = max(peak_gpus, stage_gpus)
        peak_cpus = max(peak_cpus, stage_cpus)
        stages_out.append({
            "stage": stage_key,
            "parallel_wave_profiles": sorted(by_wave.keys()),
            "estimated_wall_minutes": round(stage_wall, 2),
            "estimated_cost_usd": round(sum(e.estimated_cost_usd for e in stage_preds), 4),
            "estimated_transfer_usd": round(sum(e.estimated_transfer_usd for e in stage_preds), 4),
            "stage_gpus": stage_gpus,
            "stage_cpus": stage_cpus,
        })

    total_items = sum(e.n_items for e in estimates)
    total_hours = sum(e.estimated_compute_hours for e in estimates)
    total_cost = sum(e.estimated_cost_usd for e in estimates)
    total_cost_lo = sum(e.cost_usd_low for e in estimates)
    total_cost_hi = sum(e.cost_usd_high for e in estimates)
    total_transfer = sum(e.estimated_transfer_usd for e in estimates)

    corpus_overhead_mb = max(
        0.5, float(n_class1_contexts + n_class2_contexts) * 35.0 / (1024.0 * 1024.0)
    )
    total_archive_gb = (sum(e.estimated_output_mb for e in estimates) + corpus_overhead_mb) / 1024.0

    warnings: list[str] = []
    if not has_prefilter and total_items > UNFILTERED_LARGE_SWEEP_PAIR_THRESHOLD:
        slow_names = [
            e.predictor
            for e in estimates
            if e.gpu is None and e.is_allele_dependent and e.n_items > 0
        ]
        slow_hint = f" (including CPU-bound models: {', '.join(slow_names)})" if slow_names else ""
        warnings.append(
            f"Unfiltered large sweep: {total_items:,} total pairs scheduled with no --prefilter"
            f"{slow_hint}. Consider adding --prefilter-predictors mhcflurry --prefilter-max-rank 5 "
            "or running --pilot first to calibrate exact cost and runtime."
        )

    upper_total_usd = total_cost_hi + total_transfer
    within_budget = True if max_cost_usd is None else (upper_total_usd <= float(max_cost_usd))
    if not within_budget and max_cost_usd is not None:
        warnings.append(
            f"Upper-bound estimated total cost (${upper_total_usd:,.2f} USD; expected "
            f"${total_cost + total_transfer:,.2f}) exceeds --max-cost-usd=${float(max_cost_usd):,.2f}."
        )

    return ProteomeCostAndScheduleEstimate(
        backend=backend,
        pricing_source=pricing_source,
        pricing_as_of=PRICING_AS_OF,
        total_items=total_items,
        total_compute_hours=total_hours,
        critical_path_wall_minutes=critical_wall_min,
        wall_minutes_low=critical_wall_lo,
        wall_minutes_high=critical_wall_hi,
        estimated_cost_usd=total_cost,
        cost_usd_low=total_cost_lo,
        cost_usd_high=total_cost_hi,
        estimated_archive_gb=total_archive_gb,
        peak_parallel_gpus=peak_gpus,
        peak_parallel_cpus=peak_cpus,
        estimated_transfer_usd=total_transfer,
        max_cost_usd_budget=max_cost_usd,
        within_budget=within_budget,
        warnings=tuple(warnings),
        predictor_estimates=tuple(estimates),
        wave_stages=tuple(stages_out),
        runplz_plan_summary=runplz_plan_summary,
    )


def format_schedule_table(estimate: ProteomeCostAndScheduleEstimate) -> str:
    """Render a wave-by-wave pre-flight wall-time, compute USD, storage GiB, and transfer USD table (#963)."""
    total_exp = estimate.estimated_cost_usd + estimate.estimated_transfer_usd
    total_lo = estimate.cost_usd_low + estimate.estimated_transfer_usd
    total_hi = estimate.total_cost_usd_high
    budget_note = ""
    if estimate.max_cost_usd_budget is not None:
        status_tok = "OK" if estimate.within_budget else "EXCEEDS BUDGET"
        budget_note = f"  |  Budget Cap: ${estimate.max_cost_usd_budget:,.2f} ({status_tok})"

    lines = [
        f"  Pricing: {estimate.pricing_source}  |  Backend: {estimate.backend}{budget_note}",
        (
            f"  Est. Wall Time: {estimate.critical_path_wall_minutes:.1f} min "
            f"(range {estimate.wall_minutes_low:.1f}-{estimate.wall_minutes_high:.1f} min)  |  "
            f"Compute: {estimate.total_compute_hours:.2f} worker-hr  |  "
            f"Peak: {estimate.peak_parallel_gpus} GPUs, {estimate.peak_parallel_cpus} vCPUs"
        ),
        (
            f"  Est. Total Cost: ${total_exp:,.2f} USD "
            f"(range ${total_lo:,.2f}-${total_hi:,.2f}, transfer ${estimate.estimated_transfer_usd:,.2f})  |  "
            f"Est. Parquet Storage: {estimate.estimated_archive_gb:.3f} GiB"
        ),
        "",
        (
            f"  {'Wave':<15} {'Predictor':<20} {'Units':>11} {'Hardware':<14} "
            f"{'Shards(Conc)':>12} {'Wall(m)':>8} {'Compute($)':>10} {'GiB':>7} {'Xfer($)':>8}"
        ),
        "  " + "-" * 112,
    ]
    for e in estimate.predictor_estimates:
        hw_str = f"{e.gpu}/{e.cpu}c" if e.gpu else f"{e.cpu}cpu/{e.memory_gb}G"
        shard_str = f"{e.n_shards}({e.parallel_workers})"
        gib = e.estimated_output_mb / 1024.0
        lines.append(
            f"  {e.wave_name:<15} {e.predictor:<20} {e.n_items:>11,} {hw_str:<14} "
            f"{shard_str:>12} {e.estimated_wall_minutes:>8.1f} "
            f"{e.estimated_cost_usd:>10.2f} {gib:>7.3f} {e.estimated_transfer_usd:>8.2f}"
        )
    for warn in estimate.warnings:
        lines.append(f"  WARNING: {warn}")
    return "\n".join(lines)


@dataclass(frozen=True)
class PilotWaveMeasurement:
    """Measured throughput, memory, and compressed Parquet bytes/row from a ``--pilot`` shard."""

    predictor: str
    wave_name: str
    n_pilot_shards: int
    n_pilot_rows: int
    wall_seconds: float
    observed_pairs_per_sec: float
    parquet_bytes: int
    bytes_per_row_zstd: float
    peak_rss_mb: float | None = None
    peak_vram_mb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PilotCalibrationReport:
    """Revised full-run ETA, cost, and storage projection calibrated from ``--pilot`` measurements (#963)."""

    pilot_shards: int
    measurements: tuple[PilotWaveMeasurement, ...]
    initial_estimate: ProteomeCostAndScheduleEstimate
    calibrated_estimate: ProteomeCostAndScheduleEstimate
    approved_for_full_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "pilot_shards": self.pilot_shards,
            "approved_for_full_run": self.approved_for_full_run,
            "measurements": [m.to_dict() for m in self.measurements],
            "initial_estimate": self.initial_estimate.to_dict(),
            "calibrated_estimate": self.calibrated_estimate.to_dict(),
        }


def calibrate_estimate_from_pilot(
    initial_estimate: ProteomeCostAndScheduleEstimate,
    measurements: Sequence[PilotWaveMeasurement],
    *,
    n_class1_contexts: int = 0,
    n_class2_contexts: int = 0,
    has_prefilter: bool = False,
    max_cost_usd: float | None = None,
) -> PilotCalibrationReport:
    """Rescale pre-flight time, cost, and storage projections using observed ``--pilot`` shards (#963)."""
    by_pred = {m.predictor: m for m in measurements}
    local_mode = str(initial_estimate.backend).strip().lower() in ("local", "docker")
    calibrated_preds: list[PredictorScheduleEstimate] = []

    for est in initial_estimate.predictor_estimates:
        meas = by_pred.get(est.predictor)
        if meas is None or est.n_items <= 0 or meas.observed_pairs_per_sec <= 0:
            calibrated_preds.append(est)
            continue

        prof = get_throughput_profile(est.predictor)
        raw_compute_sec = float(est.n_items) / float(meas.observed_pairs_per_sec)
        workers = max(1, int(est.parallel_workers))
        startup_total_sec = 0.0 if local_mode else float(workers) * prof.cold_start_seconds
        total_billed_sec = raw_compute_sec + startup_total_sec
        compute_hours = total_billed_sec / 3600.0
        wall_sec = (0.0 if local_mode else prof.cold_start_seconds) + (raw_compute_sec / float(workers))
        wall_min = wall_sec / 60.0
        cost_usd = compute_hours * est.hourly_rate_usd_per_worker
        bpr = meas.bytes_per_row_zstd if meas.bytes_per_row_zstd > 0 else prof.bytes_per_row_zstd
        out_mb = (float(est.n_items) * bpr) / (1024.0 * 1024.0)

        calibrated_preds.append(
            PredictorScheduleEstimate(
                predictor=est.predictor,
                wave_name=est.wave_name,
                stage_group=est.stage_group,
                mhc_class=est.mhc_class,
                is_allele_dependent=est.is_allele_dependent,
                flank_radius_n=est.flank_radius_n,
                flank_radius_c=est.flank_radius_c,
                max_precursor_length=est.max_precursor_length,
                n_contexts=est.n_contexts,
                n_alleles=est.n_alleles,
                n_items=est.n_items,
                gpu=est.gpu,
                cpu=est.cpu,
                memory_gb=est.memory_gb,
                n_shards=est.n_shards,
                parallel_workers=est.parallel_workers,
                hourly_rate_usd_per_worker=est.hourly_rate_usd_per_worker,
                estimated_compute_hours=compute_hours,
                estimated_wall_minutes=wall_min,
                # Tighter uncertainty band after measuring a real shard
                wall_minutes_low=wall_min * 0.85,
                wall_minutes_high=wall_min * 1.25,
                estimated_cost_usd=cost_usd,
                cost_usd_low=cost_usd * 0.85,
                cost_usd_high=cost_usd * 1.25,
                estimated_output_mb=out_mb,
                estimated_transfer_usd=est.estimated_transfer_usd,
                workload_key=est.workload_key,
                duration_source=f"pilot_calibrated ({meas.n_pilot_shards} shard)",
            )
        )

    eff_budget = max_cost_usd if max_cost_usd is not None else initial_estimate.max_cost_usd_budget
    calibrated_est = _aggregate_schedule_estimates(
        calibrated_preds,
        backend=initial_estimate.backend,
        pricing_source=f"pilot_calibrated + {initial_estimate.pricing_source}",
        n_class1_contexts=n_class1_contexts,
        n_class2_contexts=n_class2_contexts,
        has_prefilter=has_prefilter,
        max_cost_usd=eff_budget,
        runplz_plan_summary=initial_estimate.runplz_plan_summary,
    )
    pilot_shards = max((m.n_pilot_shards for m in measurements), default=1)
    return PilotCalibrationReport(
        pilot_shards=pilot_shards,
        measurements=tuple(measurements),
        initial_estimate=initial_estimate,
        calibrated_estimate=calibrated_est,
    )


def format_pilot_report(report: PilotCalibrationReport) -> str:
    """Format observed ``--pilot`` measurements alongside the revised full-run ETA & USD table."""
    lines = [
        f"Pilot Calibration Report ({report.pilot_shards} calibration shard(s) per wave):",
        f"  {'Predictor':<20} {'Pilot Rows':>10} {'Wall(s)':>8} {'Obs pairs/s':>12} {'B/row':>7} {'Peak RSS':>10}",
        "  " + "-" * 74,
    ]
    for m in report.measurements:
        rss = f"{m.peak_rss_mb:.1f} MB" if m.peak_rss_mb is not None else "n/a"
        lines.append(
            f"  {m.predictor:<20} {m.n_pilot_rows:>10,} {m.wall_seconds:>8.2f} "
            f"{m.observed_pairs_per_sec:>12,.1f} {m.bytes_per_row_zstd:>7.1f} {rss:>10}"
        )
    lines.append("")
    lines.append("Revised Full-Run Projection:")
    lines.append(format_schedule_table(report.calibrated_estimate))
    return "\n".join(lines)
