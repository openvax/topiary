"""Compatibility re-export layer for proteome local and cloud execution (#956, #1013).

Implementation lives in two focused domain modules:

- :mod:`topiary.proteome.local_execution` — predictor instantiation, local
  per-allele / processing / haplotype scoring, on-the-fly 10k reference
  calibration, adaptive prefiltering, and incremental archive reuse.
- :mod:`topiary.proteome.cloud_dag` — ``runplz`` wave specs, context sharding,
  4-stage cloud DAG dispatch, remote worker entrypoints, shard compaction, and
  archive status inspection.
"""

from __future__ import annotations

from .cloud_dag import (
    WaveExecutionSpec,
    build_runplz_wave_specs,
    dispatch_runplz_dag,
    dispatch_runplz_waves,
    format_proteome_status,
    inspect_proteome_status,
    make_runplz_group_id,
    parse_backend_options,
    write_context_shards,
)
from .local_execution import (
    apply_calibration_to_archive_predictor,
    apply_prefilter,
    build_adaptive_prefilter,
    build_candidate_allele_mask,
    calibrate_predictor_on_proteome,
    derive_haplotype_from_per_allele,
    instantiate_mhctools_predictor,
    is_decomposable_haplotype_predictor,
    is_predictor_complete_in_archive,
    load_calibrator_from_archive,
    release_predictor_gpu_memory,
    run_haplotype_predictor_local,
    run_predictor_local,
)

__all__ = [
    "WaveExecutionSpec",
    "apply_calibration_to_archive_predictor",
    "apply_prefilter",
    "build_adaptive_prefilter",
    "build_candidate_allele_mask",
    "build_runplz_wave_specs",
    "calibrate_predictor_on_proteome",
    "derive_haplotype_from_per_allele",
    "dispatch_runplz_dag",
    "dispatch_runplz_waves",
    "format_proteome_status",
    "inspect_proteome_status",
    "instantiate_mhctools_predictor",
    "is_decomposable_haplotype_predictor",
    "is_predictor_complete_in_archive",
    "load_calibrator_from_archive",
    "make_runplz_group_id",
    "parse_backend_options",
    "release_predictor_gpu_memory",
    "run_haplotype_predictor_local",
    "run_predictor_local",
    "write_context_shards",
]
