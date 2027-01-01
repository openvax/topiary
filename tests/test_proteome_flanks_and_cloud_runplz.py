"""Tests for generic flank variants (#1007) and real runplz/GCP cloud wiring (#1001, #1003)."""

from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import stat
import tarfile
from types import SimpleNamespace
import zipfile

import numpy as np
import pandas as pd
import pytest

import topiary
from topiary.cli.script import main as topiary_cli_main
from topiary.proteome import (
    build_allele_compatibility_matrix,
    build_runplz_storage_spec,
    build_runplz_wave_specs,
    build_wave_container_spec,
    detect_proteome_columns,
    materialize_sample_table,
    parse_backend_options,
    parse_flank_variant_spec,
    parse_storage_target,
    predict_proteome,
    resolve_predictor_capability,
    resolve_predictor_list,
)
from topiary.proteome.cloud_dag import (
    _build_runplz_app_and_bind_kwargs,
    _collect_published_shard_dir,
    _prepare_worker_tools_env,
    _register_runplz_function,
    _run_remote_wave_worker,
)


def _fake_mhc_pred(peptide: str, allele: str, kind: str, score: float, pr: float, value: float | None = None):
    return SimpleNamespace(
        peptide=peptide,
        allele=allele,
        kind=kind,
        score=score,
        value=value if value is not None else score,
        percentile_rank=pr,
    )


class _RecordingFlankPredictor:
    """Fake flank-aware MHCflurry-style predictor recording exact received flanks."""

    name = "mhcflurry"
    uses_flanking_sequences = True
    is_allele_dependent = True

    def __init__(self, *, use_flanks: bool = True, flank_length: int = 15):
        self.use_flanks = use_flanks
        self.flank_length = flank_length
        self.calls: list[dict[str, object]] = []

    def predict_peptides(
        self,
        peptides,
        *,
        alleles=None,
        n_flanks=None,
        c_flanks=None,
        presentation_allele_mode=None,
    ):
        self.calls.append({
            "peptides": list(peptides),
            "alleles": list(alleles or ()),
            "n_flanks": list(n_flanks) if n_flanks is not None else None,
            "c_flanks": list(c_flanks) if c_flanks is not None else None,
        })
        out = []
        for idx, pep in enumerate(peptides):
            nf = (n_flanks[idx] if n_flanks is not None else "") or ""
            cf = (c_flanks[idx] if c_flanks is not None else "") or ""
            # Score depends deterministically on received flank length so flanked,
            # flank5, and no-flank variants produce measurably distinct numbers.
            flank_bonus = 0.01 * (len(nf) + len(cf))
            for al in alleles or ("HLA-A*02:01",):
                pres = min(0.99, 0.50 + flank_bonus)
                pres_pr = max(0.05, 2.0 - 0.05 * (len(nf) + len(cf)))
                ba = max(5.0, 200.0 - 5.0 * (len(nf) + len(cf)))
                ba_pr = max(0.10, 3.0 - 0.05 * (len(nf) + len(cf)))
                out.append(
                    SimpleNamespace(
                        peptide=pep,
                        preds=[
                            _fake_mhc_pred(pep, al, "pMHC_presentation", pres, pres_pr),
                            _fake_mhc_pred(pep, al, "pMHC_affinity", ba, ba_pr, value=ba),
                        ],
                    )
                )
        return out


class _RecordingProcessingPredictor:
    """Fake flank-aware processing predictor (Pepsickle / DeepTAP style)."""

    is_allele_dependent = False
    uses_flanking_sequences = True

    def __init__(self, *, name: str = "deeptap", flank_length: int = 4):
        self.name = name
        self.flank_length = flank_length
        self.calls: list[dict[str, object]] = []

    def predict_peptides(self, peptides, *, n_flanks=None, c_flanks=None):
        self.calls.append({
            "peptides": list(peptides),
            "n_flanks": list(n_flanks) if n_flanks is not None else None,
            "c_flanks": list(c_flanks) if c_flanks is not None else None,
        })
        return [
            SimpleNamespace(peptide=pep, score=0.40 + 0.02 * len(pep))
            for pep in peptides
        ]


def test_parse_flank_variant_spec_and_capability_validation():
    """Generic <model>-flank<N> and <model>-no-flank parsing and strict validation (#1007)."""
    assert parse_flank_variant_spec("mhcflurry") == ("mhcflurry", None)
    assert parse_flank_variant_spec("mhcflurry-flank5") == ("mhcflurry", 5)
    assert parse_flank_variant_spec("mhcflurry_flank_5") == ("mhcflurry", 5)
    assert parse_flank_variant_spec("mhcflurry-no-flank") == ("mhcflurry", 0)
    assert parse_flank_variant_spec("hlapollo-no-flank") == ("hlapollo", 0)
    assert parse_flank_variant_spec("hlapollo-flank5") == ("hlapollo", 5)
    assert parse_flank_variant_spec("pepsickle-flank4") == ("pepsickle", 4)
    assert parse_flank_variant_spec("deeptap-flank2") == ("deeptap", 2)

    cap_default = resolve_predictor_capability("mhcflurry")
    cap_f5 = resolve_predictor_capability("mhcflurry-flank5")
    cap_nf = resolve_predictor_capability("mhcflurry-no-flank")
    assert (cap_default.name, cap_default.flank_radius_n, cap_default.flank_radius_c, cap_default.use_flanks) == (
        "mhcflurry", 15, 15, True
    )
    assert (cap_f5.name, cap_f5.flank_radius_n, cap_f5.flank_radius_c, cap_f5.use_flanks) == (
        "mhcflurry-flank5", 5, 5, True
    )
    assert (cap_nf.name, cap_nf.flank_radius_n, cap_nf.flank_radius_c, cap_nf.use_flanks) == (
        "mhcflurry-no-flank", 0, 0, False
    )
    # Requesting the default radius explicitly canonicalizes cleanly onto the base name
    assert resolve_predictor_capability("mhcflurry-flank15").name == "mhcflurry"

    # Non-MHCflurry flank-aware models: HLApollo, Pepsickle, DeepTAP
    cap_hl_nf = resolve_predictor_capability("hlapollo-no-flank")
    assert cap_hl_nf.name == "hlapollo-no-flank"
    assert cap_hl_nf.flank_radius_n == 0 and cap_hl_nf.flank_radius_c == 0 and not cap_hl_nf.use_flanks
    cap_hl_5 = resolve_predictor_capability("hlapollo-flank5")
    assert cap_hl_5.name == "hlapollo-flank5" and cap_hl_5.flank_radius_n == 5 and cap_hl_5.flank_radius_c == 5

    cap_pep_4 = resolve_predictor_capability("pepsickle-flank4")
    assert cap_pep_4.name == "pepsickle-flank4" and cap_pep_4.flank_radius_n == 4 and cap_pep_4.flank_radius_c == 4

    cap_dt_2 = resolve_predictor_capability("deeptap-flank2")
    assert cap_dt_2.name == "deeptap-flank2"
    assert cap_dt_2.flank_radius_n == 2 and cap_dt_2.flank_radius_c == 0

    # -flank0 canonicalizes onto -no-flank; invalid flank overrides fail loudly
    assert parse_flank_variant_spec("mhcflurry-flank0") == ("mhcflurry", 0)
    assert resolve_predictor_capability("mhcflurry-flank0").name == "mhcflurry-no-flank"
    with pytest.raises(ValueError, match="flank-blind"):
        resolve_predictor_capability("mhcprime-no-flank")
    with pytest.raises(ValueError, match="flank-blind"):
        resolve_predictor_capability("bigmhc-el-flank5")
    with pytest.raises(ValueError, match="exceeds"):
        resolve_predictor_capability("mhcflurry-flank20")
    with pytest.raises(ValueError, match="exceeds"):
        resolve_predictor_capability("hlapollo-flank15")
    with pytest.raises(ValueError, match="exceeds"):
        resolve_predictor_capability("deeptap-flank8")


def test_live_instance_flank_auto_suffix_and_non_colliding_archive(tmp_path):
    """mhcflurry, mhcflurry-flank5, and mhcflurry-no-flank coexist with distinct columns (#1007)."""
    seq = "ABCDEFGHIJKLMNO" + "SIINFEKLA" + "PQRSTUVWYACDEFG"  # 15aa N + 9mer + 15aa C
    p_full = _RecordingFlankPredictor(use_flanks=True, flank_length=15)
    p_f5 = _RecordingFlankPredictor(use_flanks=True, flank_length=5)
    p_nf = _RecordingFlankPredictor(use_flanks=False, flank_length=0)

    # Set distinct capabilities cleanly via resolve_predictor_capability on live objects
    # (simulating MHCflurry(flank_length=5) / MHCflurry(use_flanks=False) auto-suffixing)
    p_full.proteome_capability = resolve_predictor_capability("mhcflurry")
    p_f5.proteome_capability = resolve_predictor_capability("mhcflurry-flank5")
    p_nf.proteome_capability = resolve_predictor_capability("mhcflurry-no-flank")

    out_dir = tmp_path / "flank_variants_archive"
    archive = predict_proteome(
        output_dir=out_dir,
        species="human",
        sequences={"PRAME_MINI": seq},
        alleles=["HLA-A*02:01"],
        predictors=[p_full, p_f5, p_nf],
        lengths=(9,),
        flank_length=None,  # auto-promotes to 15 aa
        translation_model="none",
        rank_expr="0.5 * presentation['mhcflurry'].score + 0.5 * presentation['mhcflurry_flank5'].score",
        backend="local",
    )

    assert sorted(archive.pmhc_predictors()) == ["mhcflurry", "mhcflurry-flank5", "mhcflurry-no-flank"]
    assert (out_dir / "pmhc" / "mhcflurry" / "HLA-A_02_01.parquet").is_file()
    assert (out_dir / "pmhc" / "mhcflurry-flank5" / "HLA-A_02_01.parquet").is_file()
    assert (out_dir / "pmhc" / "mhcflurry-no-flank" / "HLA-A_02_01.parquet").is_file()

    # Check exact flanks delivered to each model for SIINFEKLA
    idx_full = p_full.calls[0]["peptides"].index("SIINFEKLA")
    assert p_full.calls[0]["n_flanks"][idx_full] == "ABCDEFGHIJKLMNO"
    assert p_full.calls[0]["c_flanks"][idx_full] == "PQRSTUVWYACDEFG"

    idx_f5 = p_f5.calls[0]["peptides"].index("SIINFEKLA")
    assert p_f5.calls[0]["n_flanks"][idx_f5] == "KLMNO"
    assert p_f5.calls[0]["c_flanks"][idx_f5] == "PQRST"

    assert p_nf.calls[0]["n_flanks"] is None
    assert p_nf.calls[0]["c_flanks"] is None

    # Materialized table has non-colliding columns and measurably different scores
    flat = materialize_sample_table(out_dir, alleles=["HLA-A*02:01"])
    row = flat.loc[flat["peptide"] == "SIINFEKLA"].iloc[0]
    for col in (
        "mhcflurry_pres",
        "mhcflurry_pres_pr",
        "mhcflurry_flank5_pres",
        "mhcflurry_flank5_pres_pr",
        "mhcflurry_pres_no_flank",
        "mhcflurry_pres_no_flank_pr",
    ):
        assert col in flat.columns
    assert float(row["mhcflurry_pres"]) > float(row["mhcflurry_flank5_pres"]) > float(row["mhcflurry_pres_no_flank"])

    # Report column detector discovers all three flank variants dynamically
    detected = detect_proteome_columns(flat)
    assert "mhcflurry_pres" in detected["predictors"]
    assert "mhcflurry_flank5_pres" in detected["predictors"]
    assert "mhcflurry_pres_no_flank" in detected["predictors"]


def test_real_runplz_storage_volumes_outputs_and_gcp_config(tmp_path, monkeypatch):
    """Real runplz.storage, runplz.GcpConfig, WorkerReuse, and App.bind contracts (#1001, #1003)."""
    runplz = pytest.importorskip("runplz")
    from runplz.storage.runtime import validate_outputs
    from runplz.storage.volumes import resolve_volumes
    from runplz.workers import WorkerReuse

    # 1. Cloud GCS target produces valid kind='prefix' volumes & retention='retain'/'ephemeral' outputs
    gcs_target = parse_storage_target("gs://tsamerge-experiments-us-east1/trials/test-run")
    ctx_dir = tmp_path / "contexts"
    ctx_dir.mkdir()
    spec_eph = build_runplz_storage_spec(
        gcs_target,
        contexts_dir=ctx_dir,
        tools_dir="gs://tsamerge-experiments-us-east1/shared/dtu",
        keep_prefilter_scores=False,
    )
    assert spec_eph["retention"] == "retain"
    assert spec_eph["prefilter_retention"] == "ephemeral"
    resolved_vols = resolve_volumes("gcp", spec_eph["volumes"], fn_name="run_mhcflurry_gpu_shard")
    assert {v.target for v in resolved_vols} == {"/inputs/contexts", "/inputs/dtu"}
    assert all(v.source.kind == "prefix" for v in resolved_vols)
    assert validate_outputs(spec_eph["outputs"], fn_name="run_mhcflurry_gpu_shard") is None
    assert validate_outputs(spec_eph["prefilter_outputs"], fn_name="run_prefilter_shard") is None

    spec_retain = build_runplz_storage_spec(gcs_target, keep_prefilter_scores=True)
    assert spec_retain["prefilter_retention"] == "retain"
    assert validate_outputs(spec_retain["prefilter_outputs"], fn_name="run_prefilter_shard") is None

    # 2. Local target leaves outputs=[] so rsync_down collects $RUNPLZ_OUT
    local_target = parse_storage_target(tmp_path / "local_arch")
    dtu_tar = tmp_path / "netmhcpan.tar.gz"
    dtu_tar.write_bytes(b"tar")
    spec_local = build_runplz_storage_spec(local_target, contexts_dir=ctx_dir, dtu_tarball=dtu_tar)
    assert spec_local["outputs"] == []
    assert len(resolve_volumes("gcp", spec_local["volumes"], fn_name="run_dtu_cpu_shard")) == 2

    # 3. parse_backend_options + _build_runplz_app_and_bind_kwargs constructs real runplz.GcpConfig
    parsed = parse_backend_options([
        "project=my-gcp-proj",
        "zone=us-east1-b",
        "spot=true",
        "no-address=false",
        "boot_disk_gb=120",
        "fallback_zones=us-east1-c,us-east1-d",
    ])
    assert parsed == {
        "project": "my-gcp-proj",
        "zone": "us-east1-b",
        "spot": True,
        "no_address": False,
        "boot_disk_gb": 120,
        "fallback_zones": ("us-east1-c", "us-east1-d"),
    }

    from topiary.proteome import cloud_worker

    app, bind_kwargs, _, active_cfg = _build_runplz_app_and_bind_kwargs(
        runplz,
        "gcp",
        backend_options=parsed,
        archive_root=tmp_path / "arch",
        effective_group_id="proteome-human-test1234",
        repo_root=Path(cloud_worker.__file__).resolve().parent,
        detach=False,
        uses_gcs=True,
    )
    assert isinstance(active_cfg, runplz.GcpConfig)
    assert active_cfg.project == "my-gcp-proj"
    assert active_cfg.zone == "us-east1-b"
    assert active_cfg.scopes == "cloud-platform"  # auto-set for GCS read/write
    assert active_cfg.spot is True
    assert active_cfg.boot_disk_gb == 120

    # Default GCP boot_disk_gb is >= 100 GB to avoid 10 GB Ubuntu ENOSPC on CPU waves (#1019)
    _, _, _, default_disk_cfg = _build_runplz_app_and_bind_kwargs(
        runplz,
        "gcp",
        backend_options={"project": "my-gcp-proj", "zone": "us-east1-b"},
        archive_root=tmp_path / "arch_default_disk",
        effective_group_id="proteome-human-disk1019",
        repo_root=Path(cloud_worker.__file__).resolve().parent,
        detach=False,
        uses_gcs=True,
    )
    assert isinstance(default_disk_cfg, runplz.GcpConfig)
    assert default_disk_cfg.boot_disk_gb >= 100

    # Stage 1a calibration reuses Stage 2 torch_pmhc_gpu container spec (#1017)
    from topiary.proteome.execution import dispatch_runplz_dag

    captured_specs: dict[str, object] = {}
    orig_reg = _register_runplz_function

    def _capture_reg(app_obj, runplz_mod, worker_fn, *, spec, volumes, outputs, stage_name, runplz_backend=None):
        captured_specs[stage_name] = spec
        return orig_reg(
            app_obj,
            runplz_mod,
            worker_fn,
            spec=spec,
            volumes=volumes,
            outputs=outputs,
            stage_name=stage_name,
            runplz_backend=runplz_backend,
        )

    monkeypatch.setattr("topiary.proteome.cloud_dag._register_runplz_function", _capture_reg)
    monkeypatch.setattr(
        "topiary.proteome.cloud_dag._execute_decorated_wave",
        lambda fn, payloads, **kw: ([{"wave_name": "ok", "shard_index": 0, "predictors": {}} for _ in payloads], []),
    )
    torch_wave_specs = build_runplz_wave_specs(
        {"torch_pmhc_gpu": ("mhcprime", "bigmhc-el", "caphla-el", "deeptap")},
        n_inputs=2,
        n_alleles=1,
        runplz_backend="gcp",
        accept_noncommercial=True,
    )
    mini_ctx = pd.DataFrame({
        "context_id": [0, 1],
        "peptide": ["SIINFEKLA", "GILGFVFTL"],
        "peptide_length": [9, 9],
        "n_flank": ["AAAAA", "BBBBB"],
        "c_flank": ["CCCCC", "DDDDD"],
    })
    cal_arch = tmp_path / "cal_shared_arch"
    cal_arch.mkdir()
    mini_ctx.to_parquet(cal_arch / "contexts.parquet", index=False)
    dispatch_runplz_dag(
        torch_wave_specs,
        runplz_backend="gcp",
        archive_dir=cal_arch,
        contexts_df=mini_ctx,
        alleles=["HLA-A*02:01"],
        calibration_predictors=["bigmhc-el", "caphla-el"],
        calibrate_ranks=True,
        detach=True,
        accept_noncommercial=True,
        backend_options={"project": "my-gcp-proj", "zone": "us-east1-b", "dry_run": True},
    )
    assert "stage1_calibration" in captured_specs
    assert "stage2_torch_pmhc_gpu" in captured_specs
    assert captured_specs["stage1_calibration"].pip_packages == captured_specs["stage2_torch_pmhc_gpu"].pip_packages
    assert captured_specs["stage1_calibration"].setup_commands == captured_specs["stage2_torch_pmhc_gpu"].setup_commands

    # Register two distinct waves on the real runplz.App and call app.bind("gcp", ...)
    wave_specs = build_runplz_wave_specs(
        {"mhcflurry_gpu": ("mhcflurry",), "dtu_cpu": ("netmhcpan42-el",)},
        n_inputs=500_000,
        n_alleles=10,
        runplz_backend="gcp",
        accept_noncommercial=True,
    )
    by_wave = {s.wave_name: s for s in wave_specs}
    # GCP VM packing puts dtu_cpu on fat multi-core VMs (16 vCPU / 32 GB, <= 4 VMs)
    assert by_wave["dtu_cpu"].cpu >= 16
    assert by_wave["dtu_cpu"].memory_gb >= 32
    assert by_wave["dtu_cpu"].max_concurrency <= 4
    assert "tcsh" in by_wave["dtu_cpu"].system_packages
    assert "gawk" in by_wave["dtu_cpu"].system_packages

    # Compare against Modal high-fanout serverless sizing
    modal_specs = {
        s.wave_name: s
        for s in build_runplz_wave_specs(
            {"dtu_cpu": ("netmhcpan42-el",)},
            n_inputs=500_000,
            n_alleles=10,
            runplz_backend="modal",
            accept_noncommercial=True,
        )
    }
    assert modal_specs["dtu_cpu"].cpu < by_wave["dtu_cpu"].cpu
    assert modal_specs["dtu_cpu"].max_concurrency > by_wave["dtu_cpu"].max_concurrency

    for spec in wave_specs:
        raw_fn = getattr(cloud_worker, f"run_{spec.wave_name}_shard")
        _register_runplz_function(
            app,
            runplz,
            getattr(raw_fn, "fn", raw_fn),
            spec=spec,
            volumes=spec_eph["volumes"],
            outputs=spec_eph["outputs"],
            stage_name=f"stage2_{spec.wave_name}",
        )
    # Distinct module-level entrypoints prevent App.functions collisions
    assert set(app.functions.keys()) == {"run_mhcflurry_gpu_shard", "run_dtu_cpu_shard"}
    app.bind("gcp", **bind_kwargs)

    # WorkerReuse accepts explicit lifetime_seconds + idle_seconds + max_concurrency
    reuse = WorkerReuse(lifetime_seconds=7200, idle_seconds=600, max_concurrency=4)
    assert reuse.lifetime_seconds == 7200 and reuse.idle_seconds == 600

    # Missing GCP project/zone fails loudly
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GCLOUD_PROJECT", raising=False)
    monkeypatch.delenv("CLOUDSDK_CORE_PROJECT", raising=False)
    monkeypatch.delenv("CLOUDSDK_COMPUTE_ZONE", raising=False)
    monkeypatch.delenv("GCP_ZONE", raising=False)
    with pytest.raises(ValueError, match="GCP backend requires project and zone"):
        _build_runplz_app_and_bind_kwargs(
            runplz,
            "gcp",
            backend_options={},
            archive_root=tmp_path / "arch2",
            effective_group_id="proteome-human-test5678",
            repo_root=Path(cloud_worker.__file__).resolve().parent,
            detach=False,
            uses_gcs=False,
        )


def test_cloud_worker_standalone_bootstrap_and_runplz_out_with_per_allele_mask(tmp_path, monkeypatch):
    """cloud_worker.py loads standalone via spec_from_file_location, writes to $RUNPLZ_OUT, and honors per_allele_passing (#1001)."""
    from topiary.proteome import cloud_worker

    worker_path = Path(cloud_worker.__file__).resolve()
    spec = importlib.util.spec_from_file_location("_runplz_user_job", worker_path)
    assert spec is not None and spec.loader is not None
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)

    for fn_name in (
        "run_calibration_shard",
        "run_prefilter_shard",
        "run_mhcflurry_gpu_shard",
        "run_torch_pmhc_gpu_shard",
        "run_esm_pmhc_gpu_shard",
        "run_proc_cpu_shard",
        "run_hlapollo_cpu_shard",
        "run_dtu_cpu_shard",
        "run_wave_shard",
    ):
        obj = getattr(loaded, fn_name)
        assert hasattr(obj, "local") or callable(obj)

    # Execute _run_remote_wave_worker with RUNPLZ_OUT and per_allele_passing.json
    ctx_dir = tmp_path / "contexts"
    ctx_dir.mkdir()
    ctx_path = ctx_dir / "shard=0000.parquet"
    ctx_df = pd.DataFrame({
        "context_id": np.array([0, 1], dtype="uint32"),
        "peptide": ["SIINFEKLA", "GILGFVFTL"],
        "peptide_length": np.array([9, 9], dtype="int16"),
        "n_flank": ["AAAAA", "BBBBB"],
        "c_flank": ["CCCCC", "DDDDD"],
    })
    ctx_df.to_parquet(ctx_path, index=False)

    mask_path = ctx_dir / "per_allele_passing.json"
    mask_path.write_text(json.dumps({"HLA-A*02:01": ["GILGFVFTL"]}), encoding="utf-8")

    runplz_out = tmp_path / "worker_runplz_out"
    shard_out = tmp_path / "unused_local_shard_out"
    monkeypatch.setenv("RUNPLZ_OUT", str(runplz_out))

    fake_pred = _RecordingFlankPredictor(use_flanks=True, flank_length=15)
    monkeypatch.setattr(
        "topiary.proteome.local_execution.instantiate_mhctools_predictor",
        lambda cap, **kw: fake_pred,
    )
    monkeypatch.setattr(
        "topiary.proteome.local_execution._mhctools_filter_supported_alleles",
        lambda cap, als: (tuple(als), (), ()),
    )

    receipt = _run_remote_wave_worker({
        "wave_name": "mhcflurry_gpu",
        "shard_index": 0,
        "predictors": ["mhcflurry"],
        "archive_dir": str(tmp_path / "archive_never_written"),
        "shard_output_dir": str(shard_out),
        "shard_contexts_path": str(ctx_path),
        "per_allele_passing_path": str(mask_path),
        "alleles": ["HLA-A*02:01"],
        "alleles_by_predictor": {"mhcflurry": ["HLA-A*02:01"]},
        "species": "human",
        "resume": False,
        "calibrate_ranks": False,
    })
    assert receipt["wave_name"] == "mhcflurry_gpu"
    # Output landed strictly in $RUNPLZ_OUT, NOT shard_output_dir or archive_dir
    out_pq = runplz_out / "pmhc" / "mhcflurry" / "HLA-A_02_01.parquet"
    assert out_pq.is_file()
    assert not shard_out.exists()
    scored = pd.read_parquet(out_pq)
    # Stage 1b per_allele_passing filtered HLA-A*02:01 down to GILGFVFTL only
    assert scored["peptide"].tolist() == ["GILGFVFTL"]


def test_prepare_worker_tools_env_unpacks_tar_and_zip_and_wires_path(tmp_path, monkeypatch):
    """_prepare_worker_tools_env unpacks staged DTU archives, chmods binaries, and wires PATH/env (#1003)."""
    dtu_mount = tmp_path / "inputs_dtu"
    dtu_mount.mkdir()

    # Build a synthetic netMHCpan .tar.gz with non-executable binary inside bin/
    tar_path = dtu_mount / "netMHCpan-4.2f.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        data = b"#!/bin/sh\necho ok\n"
        info = tarfile.TarInfo(name="netMHCpan-4.2/bin/netMHCpan-4.2f")
        info.size = len(data)
        info.mode = 0o644
        tf.addfile(info, io.BytesIO(data))

    # Build a synthetic HLApollo .zip
    zip_path = dtu_mount / "HLApollo.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("HLApollo/hlapollo", "#!/bin/sh\necho hlapollo\n")

    saved_env = {k: os.environ.get(k) for k in ("NETMHC_BUNDLE_HOME", "MHCTOOLS_DTU_CACHE", "HLAPOLLO_HOME", "PATH")}
    for k in ("NETMHC_BUNDLE_HOME", "MHCTOOLS_DTU_CACHE", "HLAPOLLO_HOME"):
        os.environ.pop(k, None)
    try:
        info = _prepare_worker_tools_env({}, dtu_mount=dtu_mount)
        assert len(info["extracted_dirs"]) == 2
        assert len(info["path_entries"]) >= 2
        assert any("netMHCpan-4.2" in p for p in info["path_entries"])
        assert os.environ.get("NETMHC_BUNDLE_HOME")
        assert os.environ.get("MHCTOOLS_DTU_CACHE")
        assert os.environ.get("HLAPOLLO_HOME")
        assert os.environ["PATH"].startswith(info["path_entries"][0])
        # Verify chmod +x applied on extracted binary
        bin_file = Path(os.environ["NETMHC_BUNDLE_HOME"]) / "bin" / "netMHCpan-4.2f"
        assert bin_file.is_file()
        assert bool(bin_file.stat().st_mode & stat.S_IXUSR)
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_build_wave_container_spec_and_per_model_allele_compatibility():
    """Wave container specs pull mhctools.metadata.runtime_requirements and allele compatibility checks per-model support (#1003)."""
    dtu_spec = build_wave_container_spec(
        "dtu_cpu",
        ["netmhcpan42-el", "netmhciipan43-el"],
        accept_noncommercial=True,
    )
    assert "tcsh" in dtu_spec["system_packages"]
    assert "gawk" in dtu_spec["system_packages"]
    assert any(pkg.startswith("topiary") for pkg in dtu_spec["pip_packages"])

    hla_spec = build_wave_container_spec("hlapollo_cpu", ["hlapollo"], accept_noncommercial=True)
    assert hla_spec["base_image"] == "python:3.12-slim"
    assert hla_spec["env"]["OMP_NUM_THREADS"] == "1"

    # Noncommercial --accept-license downloads are gated on accept_noncommercial=True
    big_closed = build_wave_container_spec("torch_pmhc_gpu", ["bigmhc-el"], accept_noncommercial=False)
    assert not any("--accept-license" in cmd for cmd in big_closed["setup_commands"])

    # Real mhctools.metadata.filter_supported_alleles integration
    caps = [
        resolve_predictor_capability("mhcflurry"),
        resolve_predictor_capability("hlapollo"),
    ]
    report = build_allele_compatibility_matrix(
        caps,
        ["HLA-A*02:01", "HLA-E*01:03", "H2-Kb"],
    )
    assert "HLA-A*02:01" in report.compatible_alleles_by_predictor["mhcflurry"]
    assert "HLA-A*02:01" in report.compatible_alleles_by_predictor["hlapollo"]
    assert "H2-Kb" not in report.compatible_alleles_by_predictor["hlapollo"]


def test_tools_dir_cloud_uri_resolution_and_local_dry_run_cli(tmp_path, capsys):
    """--tools-dir gs://... satisfies DTU staging and --dry-run-json handles flank variants cleanly (#1003, #1007)."""
    resolved = resolve_predictor_list(
        ["netmhcpan42-el"],
        species="human",
        accept_noncommercial=True,
        tools_dir="gs://tsamerge-experiments-us-east1/shared/dtu",
        require_dtu_staging=True,
    )
    assert [c.name for c, _ in resolved] == ["netmhcpan42-el"]

    fasta = tmp_path / "prame.fa"
    fasta.write_text(">PRAME\nMERRRLWGSIQSRYISMSVWTSPRRLVELAGQSLLKDEALAIAALELLPRELFPPLFMAAFDGRHSQTLKAMVQAWPFTCLPLGVLMKGQHLHLETFKAVLDGLDVLLAQEVRPRRWKLQVLDLRKNSHQDFWTVWSGNRASLYSFPEPEAAQPMTKKRKVDGLSTEAEQPFIPVEVLVDLFLKEGACDELFSYLIEKVKRKKNVLRLCCKKLKIFAMPMQDIKMILKMVQLDSIEDLEVTCTWKLPTLAKFSPYLGQMINLRRLLLSHIHASSYISPEKEEQYIAQFTSQFLSLQCLQALYVDSLFFLRGRLDQLLRHVMNPLETLSITNCRLSEGDVMHLSQSPSVSQLSVLSLSGVMLTDVSPEPLQALLERASATLQDLVFDECGITDDQLLALLPSLSHCSQLTTLSFYGNSISISALQSLLQHLIGLSNLTHVLYPVPLESYEDIHGTLHLERLAYLHARLRELLCELGRPSMVWLSANPCPHCGDRTFYDPEPILCPCFMPN\n", encoding="utf-8")

    rc = topiary_cli_main([
        "predict-proteome",
        "--proteome-fasta", str(fasta),
        "--alleles", "HLA-A*02:01",
        "--predictors", "mhcflurry", "mhcflurry-flank5", "mhcflurry-no-flank",
        "--lengths", "9",
        "--flank-length", "auto",
        "--translation-model", "none",
        "--backend", "local",
        "--tools-dir", "gs://tsamerge-experiments-us-east1/shared/dtu",
        "--dry-run-json",
        "--output-dir", "gs://tsamerge-experiments-us-east1/trials/prame-dry",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    pred_names = [p["name"] for p in payload["predictors"]]
    assert pred_names == ["mhcflurry", "mhcflurry-flank5", "mhcflurry-no-flank"]
    assert payload["flank_length"] == 15
    assert payload["storage"]["target"]["scheme"] == "gs"


def test_real_runplz_gcp_cli_dry_run_and_bootstrap_execution(tmp_path, capsys, monkeypatch):
    """Real runplz GCP CLI --dry-run-json and real runplz.bootstrap.main() execution against cloud_worker.py (#1001, #1003)."""
    pytest.importorskip("runplz")
    from runplz import bootstrap as runplz_bootstrap
    from topiary.proteome import cloud_worker

    # 1. Real --backend gcp --dry-run-json with GCP flags and --backend-option (zero stubs)
    fasta = tmp_path / "prame.fa"
    fasta.write_text(">PRAME\nMERRRLWGSIQSRYISMSVWTSPRRLVELAGQSLLKDEALAIAALELLPRELFPPLFMAAFDGRHSQTLKAMVQAWPFTCLPLGVLMKGQHLHLETFKAVLDGLDVLLAQEVRPRRWKLQVLDLRKNSHQDFWTVWSGNRASLYSFPEPEAAQPMTKKRKVDGLSTEAEQPFIPVEVLVDLFLKEGACDELFSYLIEKVKRKKNVLRLCCKKLKIFAMPMQDIKMILKMVQLDSIEDLEVTCTWKLPTLAKFSPYLGQMINLRRLLLSHIHASSYISPEKEEQYIAQFTSQFLSLQCLQALYVDSLFFLRGRLDQLLRHVMNPLETLSITNCRLSEGDVMHLSQSPSVSQLSVLSLSGVMLTDVSPEPLQALLERASATLQDLVFDECGITDDQLLALLPSLSHCSQLTTLSFYGNSISISALQSLLQHLIGLSNLTHVLYPVPLESYEDIHGTLHLERLAYLHARLRELLCELGRPSMVWLSANPCPHCGDRTFYDPEPILCPCFMPN\n", encoding="utf-8")

    rc = topiary_cli_main([
        "predict-proteome",
        "--proteome-fasta", str(fasta),
        "--alleles", "HLA-A*02:01",
        "--predictors", "mhcflurry", "mhcflurry-flank5", "mhcflurry-no-flank",
        "--lengths", "9",
        "--flank-length", "auto",
        "--translation-model", "none",
        "--backend", "gcp",
        "--gcp-project", "demo-proj",
        "--gcp-zone", "us-east1-b",
        "--gcp-spot",
        "--gcp-machine-type", "g2-standard-4",
        "--backend-option", "boot_disk_gb=100",
        "--tools-dir", "gs://tsamerge-experiments-us-east1/shared/dtu",
        "--dry-run-json",
        "--output-dir", "gs://tsamerge-experiments-us-east1/trials/prame-dry",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["backend"]["resolved_backend"] == "gcp"
    assert [p["name"] for p in payload["predictors"]] == ["mhcflurry", "mhcflurry-flank5", "mhcflurry-no-flank"]
    assert payload["storage"]["target"]["scheme"] == "gs"

    # 2. Real runplz.bootstrap.main() loading cloud_worker.py via RUNPLZ_SCRIPT / RUNPLZ_FUNCTION
    ctx_dir = tmp_path / "boot_ctx"
    ctx_dir.mkdir()
    ctx_path = ctx_dir / "shard=0000.parquet"
    pd.DataFrame({
        "context_id": np.array([0], dtype="uint32"),
        "peptide": ["SIINFEKLA"],
        "peptide_length": np.array([9], dtype="int16"),
        "n_flank": ["AAAAA"],
        "c_flank": ["CCCCC"],
    }).to_parquet(ctx_path, index=False)

    runplz_out = tmp_path / "boot_out"
    runplz_out.mkdir()
    fake_pred = _RecordingFlankPredictor(use_flanks=True, flank_length=15)
    monkeypatch.setattr(
        "topiary.proteome.local_execution.instantiate_mhctools_predictor",
        lambda cap, **kw: fake_pred,
    )
    monkeypatch.setattr(
        "topiary.proteome.local_execution._mhctools_filter_supported_alleles",
        lambda cap, als: (tuple(als), (), ()),
    )

    worker_payload = {
        "wave_name": "mhcflurry_gpu",
        "shard_index": 0,
        "predictors": ["mhcflurry"],
        "archive_dir": str(tmp_path / "unused_archive"),
        "shard_output_dir": str(tmp_path / "unused_shard_out"),
        "shard_contexts_path": str(ctx_path),
        "alleles": ["HLA-A*02:01"],
        "alleles_by_predictor": {"mhcflurry": ["HLA-A*02:01"]},
        "species": "human",
        "resume": False,
        "calibrate_ranks": False,
    }
    monkeypatch.setenv("RUNPLZ_SCRIPT", str(Path(cloud_worker.__file__).resolve()))
    monkeypatch.setenv("RUNPLZ_FUNCTION", "run_mhcflurry_gpu_shard")
    monkeypatch.setenv("RUNPLZ_OUT", str(runplz_out))
    monkeypatch.setenv("RUNPLZ_ARGS", json.dumps([worker_payload]))
    monkeypatch.setenv("RUNPLZ_KWARGS", "{}")
    monkeypatch.delenv("RUNPLZ_VOLUMES", raising=False)
    monkeypatch.delenv("RUNPLZ_OUTPUTS", raising=False)
    monkeypatch.delenv("RUNPLZ_ACCELERATOR_RUNTIME", raising=False)

    runplz_bootstrap.main()
    assert (runplz_out / "pmhc" / "mhcflurry" / "HLA-A_02_01.parquet").is_file()
    assert (runplz_out / ".runplz" / "result.json").is_file()


def test_collect_published_shard_dir_with_real_publication_receipt(tmp_path):
    """_collect_published_shard_dir reads .runplz/publication.json via runplz.storage.publication (#1001)."""
    pytest.importorskip("runplz")
    from runplz.storage.publication import (
        DestinationStatus,
        PublicationReceipt,
        PublishedFile,
        compute_sha256_bytes,
        write_publication_receipt,
    )

    # Create a local "remote" store directory with a published parquet file
    remote_store = tmp_path / "remote_store"
    src_pq = remote_store / "pmhc" / "mhcflurry" / "HLA-A_02_01.parquet"
    src_pq.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"peptide": ["SIINFEKLA"], "allele": ["HLA-A*02:01"], "mhcflurry_pres": [0.9]}).to_parquet(
        src_pq, index=False
    )
    pq_bytes = src_pq.read_bytes()
    pq_sha = compute_sha256_bytes(pq_bytes)

    shard_dir = tmp_path / "runplz_out" / "shard_0000"
    shard_dir.mkdir(parents=True)
    receipt = PublicationReceipt(
        run_id="run-test-1",
        attempt_id="attempt-1",
        compute_status="succeeded",
        compute_exit_code=0,
        backend="gcp",
        destinations=(
            DestinationStatus(
                name="proteome_archive",
                status="published",
                required=True,
                retention="retain",
                target_uri=remote_store.as_uri(),
                target_profile=None,
                files=(
                    PublishedFile(
                        path="pmhc/mhcflurry/HLA-A_02_01.parquet",
                        size=len(pq_bytes),
                        sha256=pq_sha,
                        uri=src_pq.as_uri(),
                    ),
                ),
            ),
        ),
    )
    write_publication_receipt(shard_dir / ".runplz" / "publication.json", receipt)

    collected = _collect_published_shard_dir(shard_dir, tmp_path / "work")
    assert (collected / "pmhc" / "mhcflurry" / "HLA-A_02_01.parquet").is_file()


def test_processing_flank_variants_and_live_instance_auto_suffix(tmp_path):
    """Processing models get distinct flank-variant Parquet files and live instances auto-suffix cleanly (#1007)."""
    # Live instance without proteome_capability auto-suffixes via use_flanks / flank_length
    live_nf = SimpleNamespace(
        name="mhcflurry",
        use_flanks=False,
        uses_flanking_sequences=False,
        is_allele_dependent=True,
    )
    cap_live_nf = resolve_predictor_capability(live_nf)
    assert cap_live_nf.name == "mhcflurry-no-flank"
    assert not cap_live_nf.uses_flanking_sequences

    # Also test a real mhctools class-backed live instance if mhctools is installed
    from mhctools import MHCflurry

    fake_f5 = object.__new__(MHCflurry)
    fake_f5.use_flanks = True
    fake_f5.flank_length = 5
    cap_f5 = resolve_predictor_capability(fake_f5)
    assert cap_f5.name == "mhcflurry-flank5"
    assert cap_f5.flank_radius_n == 5 and cap_f5.flank_radius_c == 5

    fake_no_flank = object.__new__(MHCflurry)
    fake_no_flank.use_flanks = False
    cap_nf = resolve_predictor_capability(fake_no_flank)
    assert cap_nf.name == "mhcflurry-no-flank"
    assert cap_nf.flank_radius_n == 0 and cap_nf.flank_radius_c == 0 and not cap_nf.uses_flanking_sequences

    # Processing flank variants (deeptap vs deeptap-flank2) write separate Parquet files & columns
    seq = "ABCDEFGHIJKLMNO" + "SIINFEKLA" + "PQRSTUVWYACDEFG"
    dt_full = _RecordingProcessingPredictor(name="deeptap", flank_length=4)
    dt_full.proteome_capability = resolve_predictor_capability("deeptap")
    dt_2 = _RecordingProcessingPredictor(name="deeptap", flank_length=2)
    dt_2.proteome_capability = resolve_predictor_capability("deeptap-flank2")

    out_dir = tmp_path / "proc_flank_arch"
    archive = predict_proteome(
        output_dir=out_dir,
        species="human",
        sequences={"PRAME_MINI": seq},
        alleles=[],
        predictors=[dt_full, dt_2],
        lengths=(9,),
        flank_length=None,
        translation_model="none",
        backend="local",
    )
    assert sorted(archive.processing_predictors()) == ["deeptap", "deeptap-flank2"]
    assert (out_dir / "processing" / "deeptap.parquet").is_file()
    assert (out_dir / "processing" / "deeptap-flank2.parquet").is_file()
    flat = materialize_sample_table(out_dir, include_pmhc=False, include_processing=True)
    assert "deeptap_k0" in flat.columns
    assert "deeptap_max_k0_4" in flat.columns
    assert "deeptap_flank2_k0" in flat.columns
    assert "deeptap_flank2_max_k0_2" in flat.columns


def test_public_exports_for_666():
    """New 6.66.0 public helpers are exported from topiary and topiary.proteome."""
    assert callable(topiary.parse_flank_variant_spec)
    assert callable(topiary.build_wave_container_spec)
    assert callable(topiary.parse_backend_options)
    assert topiary.parse_flank_variant_spec("mhcflurry-flank5") == ("mhcflurry", 5)


def test_wave_container_spec_uses_uv_and_cpu_pytorch_index_on_cpu_waves(tmp_path):
    """CPU waves use PyTorch CPU index + uv, GPU waves use uv CUDA PyPI, and wave_image_* overrides skip cold builds (#1023)."""
    runplz = pytest.importorskip("runplz")
    from topiary.proteome import (
        PYTORCH_CPU_INDEX_URL,
        build_wave_image_install_commands,
        cloud_worker,
    )

    # 1. CPU waves set torch_wheel_index to PyTorch CPU wheel index; GPU waves leave it None
    dtu_spec = build_wave_container_spec("dtu_cpu", ["netmhcpan42-el"], accept_noncommercial=True)
    proc_spec = build_wave_container_spec("proc_cpu", ["pepsickle", "eramer"], accept_noncommercial=True)
    hla_spec = build_wave_container_spec("hlapollo_cpu", ["hlapollo"], accept_noncommercial=True)
    gpu_spec = build_wave_container_spec("torch_pmhc_gpu", ["mhcprime", "bigmhc-el"], accept_noncommercial=True)
    flurry_spec = build_wave_container_spec("mhcflurry_gpu", ["mhcflurry"], accept_noncommercial=True)

    for cpu_spec in (dtu_spec, proc_spec, hla_spec):
        assert cpu_spec["torch_wheel_index"] == PYTORCH_CPU_INDEX_URL
        assert cpu_spec["package_installer"] == "uv"
    for gspec in (gpu_spec, flurry_spec):
        assert gspec["torch_wheel_index"] is None
        assert gspec["package_installer"] == "uv"

    # Isolated worker venv setup commands prefer uv when on PATH with venv/pip fallback
    assert any("uv venv" in cmd and "pepsickle_python" in cmd for cmd in proc_spec["setup_commands"])

    # 2. Direct install command helper formats CPU vs GPU uv commands cleanly
    cpu_cmds = build_wave_image_install_commands(
        ["topiary>=6.71.0", "mhctools>=4.55.0", "runplz"],
        torch_wheel_index=PYTORCH_CPU_INDEX_URL,
    )
    assert len(cpu_cmds) == 1
    assert "--index-url https://download.pytorch.org/whl/cpu" in cpu_cmds[0]
    assert "--extra-index-url https://download.pytorch.org/whl/cpu" in cpu_cmds[0]
    assert "--index-strategy unsafe-best-match" in cpu_cmds[0]

    gpu_cmds = build_wave_image_install_commands(
        ["topiary>=6.71.0", "mhctools>=4.55.0", "runplz", "torch>=2"],
        torch_wheel_index=None,
    )
    assert len(gpu_cmds) == 1
    assert gpu_cmds[0].startswith("uv pip install --system --no-cache ")
    assert "whl/cpu" not in gpu_cmds[0]

    # 3. Render real runplz.Image Dockerfiles for CPU, GPU, pip-fallback, and prebuilt image overrides
    wave_specs = build_runplz_wave_specs(
        {"dtu_cpu": ("netmhcpan42-el",), "torch_pmhc_gpu": ("mhcprime",)},
        n_inputs=100,
        n_alleles=2,
        runplz_backend="gcp",
        accept_noncommercial=True,
    )
    by_wave = {s.wave_name: s for s in wave_specs}
    app = runplz.App(name="topiary-test-1023")

    fn_cpu = _register_runplz_function(
        app,
        runplz,
        cloud_worker.run_dtu_cpu_shard,
        spec=by_wave["dtu_cpu"],
        volumes=None,
        outputs=None,
        stage_name="stage2_dtu_cpu",
        runplz_backend="gcp",
    )
    df_cpu = fn_cpu.image.render_dockerfile()
    assert 'RUN ["pip", "install", "--no-cache-dir", "uv"]' in df_cpu
    assert "https://download.pytorch.org/whl/cpu" in df_cpu
    assert "uv pip install --system --no-cache" in df_cpu

    fn_gpu = _register_runplz_function(
        app,
        runplz,
        cloud_worker.run_torch_pmhc_gpu_shard,
        spec=by_wave["torch_pmhc_gpu"],
        volumes=None,
        outputs=None,
        stage_name="stage2_torch_pmhc_gpu",
        runplz_backend="gcp",
    )
    df_gpu = fn_gpu.image.render_dockerfile()
    assert 'RUN ["pip", "install", "--no-cache-dir", "uv"]' in df_gpu
    assert "whl/cpu" not in df_gpu
    assert "uv pip install --system --no-cache" in df_gpu

    # Pre-built wave image skips cold apt/pip/fetch layers cleanly and does not break GcpConfig
    prebuilt_opts = {
        "project": "my-gcp-proj",
        "zone": "us-east1-b",
        "wave_image_torch_pmhc_gpu": "us-east1-docker.pkg.dev/demo/topiary/torch-gpu:6.71.0",
        "package_installer": "uv",
    }
    _, _, _, gcp_cfg = _build_runplz_app_and_bind_kwargs(
        runplz,
        "gcp",
        backend_options=prebuilt_opts,
        archive_root=tmp_path / "arch_prebuilt",
        effective_group_id="proteome-prebuilt-1023",
        repo_root=Path(cloud_worker.__file__).resolve().parent,
        detach=False,
        uses_gcs=False,
    )
    assert isinstance(gcp_cfg, runplz.GcpConfig)

    from dataclasses import replace as dc_replace

    prebuilt_spec = dc_replace(
        by_wave["torch_pmhc_gpu"],
        prebuilt_image="us-east1-docker.pkg.dev/demo/topiary/torch-gpu:6.71.0",
    )
    app_pre = runplz.App(name="topiary-test-prebuilt")
    fn_pre = _register_runplz_function(
        app_pre,
        runplz,
        cloud_worker.run_torch_pmhc_gpu_shard,
        spec=prebuilt_spec,
        volumes=None,
        outputs=None,
        stage_name="stage2_torch_pmhc_gpu",
        runplz_backend="gcp",
    )
    df_pre = fn_pre.image.render_dockerfile()
    assert df_pre.startswith("FROM us-east1-docker.pkg.dev/demo/topiary/torch-gpu:6.71.0\n")
    assert "pip" not in df_pre
    assert "apt-get" not in df_pre

    # Public exports present on topiary and topiary.proteome
    assert topiary.build_wave_image_install_commands is build_wave_image_install_commands
    assert callable(topiary.estimate_proteome_context_counts)


def test_all_proteome_capabilities_and_proteome_full_resolve_mhctools_metadata_and_runtime_requirements():
    """Every static capability and every proteome-full predictor resolves canonical MHCTools metadata & runtime_requirements (#1004)."""
    import mhctools
    import mhctools.metadata as mhctools_meta
    from topiary.proteome.planning import (
        CANONICAL_PREDICTOR_COLUMNS,
        MODEL_PRESETS,
        _STATIC_CAPABILITIES,
    )

    # 1. TAP-SMM capabilities keep Topiary scheduling/output names while using canonical MHCTools keys
    for topiary_name, canonical_key, live_cls, default_live_name, default_live_flank_n in (
        ("human-tapsmm", "tap-smm-human", mhctools.HumanTAPSMM, "human-tapsmm-flank1", 1),
        ("mouse-tapsmm", "tap-smm-mouse", mhctools.MouseTAPSMM, "mouse-tapsmm-no-flank", 0),
    ):
        static_cap = _STATIC_CAPABILITIES[topiary_name]
        assert static_cap.name == topiary_name
        assert static_cap.mhctools_name == canonical_key
        assert CANONICAL_PREDICTOR_COLUMNS[topiary_name] == ("tapsmm_k0", "tapsmm_max_k0_4")

        for query in (topiary_name, canonical_key, live_cls(precursor_overhangs=(0, 1, 2, 3, 4))):
            resolved = resolve_predictor_capability(query)
            assert resolved.name == topiary_name
            assert resolved.mhctools_name == canonical_key
            assert resolved.flank_radius_n == 4
            assert resolved.wave_profile == "proc_cpu"
            assert mhctools_meta.predictor_metadata(resolved.mhctools_name).name == canonical_key
            rt = mhctools_meta.runtime_requirements(resolved.mhctools_name)
            assert rt.compatibility_group == "builtin"

        # Default live instances use Peters (2003) overhangs=(0, 1) for human and Burgevin (2008) (0,)
        # for mouse, so #1007 auto-suffixing isolates them from the 0..4 proteome sweep capability.
        default_live = resolve_predictor_capability(live_cls())
        assert default_live.name == default_live_name
        assert default_live.mhctools_name == canonical_key
        assert default_live.flank_radius_n == default_live_flank_n
        assert default_live.wave_profile == "proc_cpu"

    # 2. Every static capability (except synthetic test-only 'random') resolves cleanly in MHCTools
    for name, cap in sorted(_STATIC_CAPABILITIES.items()):
        if name == "random":
            continue
        meta = mhctools_meta.predictor_metadata(cap.mhctools_name)
        assert meta.name == cap.mhctools_name, f"{name!r} mhctools_name={cap.mhctools_name!r} != {meta.name!r}"
        rt = mhctools_meta.runtime_requirements(cap.mhctools_name)
        assert rt is not None

    # 3. Entire proteome-full panel resolves metadata + runtime_requirements + wave container specs
    full_names = list(MODEL_PRESETS["proteome-full"]) + ["mouse-tapsmm"]
    for pname in full_names:
        cap = resolve_predictor_capability(pname)
        meta = mhctools_meta.predictor_metadata(cap.mhctools_name)
        assert meta.name == cap.mhctools_name
        rt = mhctools_meta.runtime_requirements(cap.mhctools_name)
        assert rt is not None
        spec = build_wave_container_spec(cap.wave_profile, [pname], accept_noncommercial=True)
        assert spec["wave_name"] == cap.wave_profile


def test_resolve_worker_contexts_and_calibration_from_sharded_mount_1031(tmp_path):
    """Stage 1a calibration locates sharded /inputs/contexts/*.parquet files without monolithic contexts.parquet (#1031)."""
    from topiary.proteome.cloud_dag import (
        _resolve_worker_calibration_contexts_df,
        _resolve_worker_contexts_df,
    )

    mount_dir = tmp_path / "mounted_contexts"
    mount_dir.mkdir(parents=True)

    # Simulate Stage 0 length-partitioned shards + proteins.parquet + calibration subdirectory
    df_len8 = pd.DataFrame({"peptide": ["SIINFEKL", "GILGFVFT"], "n_flank": ["AAA", "CCC"], "c_flank": ["DDD", "EEE"]})
    df_len9 = pd.DataFrame({"peptide": ["SLLQHLIGL", "ELAGIGILTV"[:9]], "n_flank": ["GGG", "HHH"], "c_flank": ["III", "JJJ"]})
    df_len15 = pd.DataFrame({"peptide": ["ACDEFGHIKLMNPQR"], "n_flank": ["KKK"], "c_flank": ["LLL"]})
    df_len8.to_parquet(mount_dir / "len=8_shard=0000.parquet", index=False)
    df_len9.to_parquet(mount_dir / "len=9_shard=0001.parquet", index=False)
    df_len15.to_parquet(mount_dir / "len=15_shard=0002.parquet", index=False)
    # Non-context metadata table in the same mount must be excluded!
    pd.DataFrame({"seq_id": [0], "sequence": ["MERRRLWGSIQSRYISMSVW"]}).to_parquet(
        mount_dir / "proteins.parquet", index=False
    )
    # Calibration subdirectory must not be scanned by non-recursive shard glob!
    cal_sub = mount_dir / "calibration"
    cal_sub.mkdir()
    pd.DataFrame({"peptide": ["ZZZZZZZZZ"], "allele": ["HLA-A*02:01"], "bigmhc_el": [0.5]}).to_parquet(
        cal_sub / "bigmhc-el_ref10k.parquet", index=False
    )

    # Payload has shard_contexts_path=None and an unavailable local driver path (exact cloud container condition)
    payload = {
        "archive_dir": str(tmp_path / "nonexistent_driver_dir"),
        "predictor": "bigmhc-el",
    }

    # 1. Generic worker resolver concatenates all context shards, ignoring proteins.parquet and calibration/
    resolved_all = _resolve_worker_contexts_df(payload, contexts_mount=mount_dir)
    assert set(resolved_all["peptide"]) == {"SIINFEKL", "GILGFVFT", "SLLQHLIGL", "ELAGIGILT", "ACDEFGHIKLMNPQR"}
    assert "ZZZZZZZZZ" not in set(resolved_all["peptide"])

    # 2. Calibration resolver filters length-bucketed shards by allowed_lengths=(8, 9)
    cap_bigmhc = resolve_predictor_capability("bigmhc-el")
    cal_filtered = _resolve_worker_calibration_contexts_df(
        {**payload, "allowed_lengths": [8, 9]},
        cap_bigmhc,
        n_peptides=10,
        seed=42,
        contexts_mount=mount_dir,
    )
    assert set(cal_filtered["peptide"]) == {"SIINFEKL", "GILGFVFT", "SLLQHLIGL", "ELAGIGILT"}

    # 3. Bounded-memory sampling path triggers when total_rows > max_full_load_rows and stays deterministic
    big_mount = tmp_path / "big_mount"
    big_mount.mkdir()
    for shard_i in range(3):
        peps = [f"A{shard_i:01d}{k:07d}" for k in range(200)]
        pd.DataFrame({"peptide": peps, "n_flank": ["AAA"] * 200, "c_flank": ["BBB"] * 200}).to_parquet(
            big_mount / f"len=9_shard={shard_i:04d}.parquet", index=False
        )
    sample_a = _resolve_worker_calibration_contexts_df(
        payload,
        cap_bigmhc,
        n_peptides=20,
        seed=123,
        contexts_mount=big_mount,
        max_full_load_rows=100,
    )
    sample_b = _resolve_worker_calibration_contexts_df(
        payload,
        cap_bigmhc,
        n_peptides=20,
        seed=123,
        contexts_mount=big_mount,
        max_full_load_rows=100,
    )
    assert sample_a["peptide"].tolist() == sample_b["peptide"].tolist()
    assert len(sample_a) > 0


def test_cloud_dag_stage1a_calibration_reused_by_stage2_and_populates_rank_1031(tmp_path, monkeypatch):
    """Stage 1a calibration runs on sharded contexts, stages ref10k into .work/contexts/calibration/, and Stage 2 applies it without re-calibrating (#1031)."""
    import sys
    from topiary.proteome import cloud_dag, local_execution
    from topiary.proteome.cloud_dag import dispatch_runplz_dag

    archive_dir = tmp_path / "cloud_cal_archive"
    archive_dir.mkdir(parents=True)
    contexts_df = pd.DataFrame({
        "peptide": [f"SIINFEK{chr(65 + i)}{chr(65 + (i % 5))}" for i in range(12)],
        "n_flank": ["AAAAA"] * 12,
        "c_flank": ["CCCCC"] * 12,
    })

    class _FakeBigMHCPredictor:
        def predict_peptides(self, peptides, alleles=None, **_kw):
            rows = []
            for idx, pep in enumerate(peptides):
                for al in alleles or ["HLA-A*02:01"]:
                    rows.append(
                        SimpleNamespace(
                            peptide=pep,
                            allele=al,
                            score=round(0.1 + 0.07 * (idx % 12), 4),
                            value=round(0.1 + 0.07 * (idx % 12), 4),
                            percentile_rank=None,
                            kind="pMHC_presentation",
                        )
                    )
            return rows

    cal_calls: list[str] = []
    orig_calibrate = local_execution.calibrate_predictor_on_proteome

    def _spy_calibrate(*args, **kwargs):
        cal_calls.append(args[1].name)
        return orig_calibrate(*args, **kwargs)

    monkeypatch.setattr(local_execution, "instantiate_mhctools_predictor", lambda *a, **kw: _FakeBigMHCPredictor())
    monkeypatch.setattr(cloud_dag, "instantiate_mhctools_predictor", lambda *a, **kw: _FakeBigMHCPredictor())
    monkeypatch.setattr(local_execution, "calibrate_predictor_on_proteome", _spy_calibrate)
    monkeypatch.setattr(cloud_dag, "calibrate_predictor_on_proteome", _spy_calibrate)

    # Simulate container isolation: worker sees ONLY .work/contexts mounted at contexts_mount,
    # never archive_dir/contexts.parquet!
    work_ctx_dir = archive_dir / ".work" / "contexts"
    orig_cal_resolve = cloud_dag._resolve_worker_calibration_contexts_df
    orig_ctx_resolve = cloud_dag._resolve_worker_contexts_df

    monkeypatch.setattr(
        cloud_dag,
        "_resolve_worker_calibration_contexts_df",
        lambda payload, cap, **kw: orig_cal_resolve(
            {**payload, "archive_dir": str(tmp_path / "container_missing_driver")},
            cap,
            contexts_mount=work_ctx_dir,
            **kw,
        ),
    )
    monkeypatch.setattr(
        cloud_dag,
        "_resolve_worker_contexts_df",
        lambda payload, **kw: orig_ctx_resolve(
            {**payload, "archive_dir": str(tmp_path / "container_missing_driver")},
            contexts_mount=work_ctx_dir,
            **kw,
        ),
    )

    class _FakeFuture:
        def __init__(self, value, outputs_dir):
            self._value = value
            self.outputs_dir = Path(outputs_dir)

    class _FakeDecoratedFn:
        def __init__(self, fn):
            self.fn = fn

        def spawn(self, payload):
            out = Path(payload["shard_output_dir"])
            out.mkdir(parents=True, exist_ok=True)
            val = self.fn(payload)
            return _FakeFuture(val, out)

        def map(self, payloads, **_kw):
            out = []
            for p in payloads:
                # Stage 2 remote worker runs with /inputs/contexts/calibration mounted from work_ctx_dir/calibration
                p_out = Path(p["shard_output_dir"])
                p_out.mkdir(parents=True, exist_ok=True)
                # Ensure worker checks staged work_ctx_dir/calibration
                res = self.fn(p)
                out.append(SimpleNamespace(ok=True, value=res, outputs_dir=p_out, attempts=1, error=None))
            return out

    class _FakeImage:
        @classmethod
        def from_registry(cls, _img):
            return cls()

        def apt_install(self, *_a):
            return self

        def pip_install(self, *_a, **_kw):
            return self

        def run_commands(self, *_a):
            return self

    class _FakeApp:
        def __init__(self, **_kw):
            self.registered = {}

        def function(self, **kw):
            def _dec(fn):
                self.registered[kw.get("stage", fn.__name__)] = fn
                return _FakeDecoratedFn(fn)
            return _dec

        def bind(self, *_a, **_kw):
            return self

    fake_runplz = SimpleNamespace(
        App=_FakeApp,
        Image=_FakeImage,
        Retries=lambda **kw: kw,
        gather=lambda futs, **_kw: [f._value for f in futs],
    )
    monkeypatch.setitem(sys.modules, "runplz", fake_runplz)

    wave_specs = build_runplz_wave_specs(
        {"torch_pmhc_gpu": ("bigmhc-el",)},
        n_inputs=len(contexts_df),
        n_alleles=1,
        runplz_backend="modal",
        accept_noncommercial=True,
    )
    dag = dispatch_runplz_dag(
        wave_specs,
        runplz_backend="modal",
        archive_dir=archive_dir,
        contexts_df=contexts_df,
        alleles=["HLA-A*02:01"],
        calibration_predictors=["bigmhc-el"],
        calibrate_ranks=True,
        calibration_n_peptides=12,
        calibration_seed=7,
    )

    assert dag["failed_shards"] == []
    assert "bigmhc-el" in dag["stage1_calibration"]
    # Stage 1a ran calibrate_predictor_on_proteome ONCE; Stage 2 reused archive calibration without re-scoring!
    assert cal_calls == ["bigmhc-el"]
    assert (archive_dir / "calibration" / "bigmhc-el_ref10k.parquet").is_file()
    pmhc_file = archive_dir / "pmhc" / "bigmhc-el" / "HLA-A_02_01.parquet"
    assert pmhc_file.is_file()
    scored_df = pd.read_parquet(pmhc_file)
    assert "bigmhc_el" in scored_df.columns
    assert "bigmhc_el_pr" in scored_df.columns
    assert scored_df["bigmhc_el_pr"].notna().all()
    assert ((scored_df["bigmhc_el_pr"] >= 0.0) & (scored_df["bigmhc_el_pr"] <= 100.0)).all()


def test_cloud_dag_groups_cross_wave_calibration_by_matching_stage2_wave_1031(tmp_path, monkeypatch):
    """Cross-wave calibration (bigmhc-el on torch_pmhc_gpu + hlapollo on hlapollo_cpu) registers distinct worker entrypoints sharing each Stage 2 image."""
    import sys
    from typing import Any
    from topiary.proteome import cloud_dag
    from topiary.proteome.cloud_dag import dispatch_runplz_dag

    captured: dict[str, tuple[str, Any]] = {}

    def _capture_register(_app, _runplz, worker_fn, *, spec, stage_name, **_kw):
        captured[stage_name] = (worker_fn.__name__, spec)
        return SimpleNamespace(
            spawn=lambda p: SimpleNamespace(outputs_dir=Path(p["shard_output_dir"]), _value={"predictor": p["predictor"]}),
            map=lambda payloads, **_k: [
                SimpleNamespace(ok=True, value={"wave_name": p["wave_name"], "predictors": {}}, outputs_dir=Path(p["shard_output_dir"]), attempts=1, error=None)
                for p in payloads
            ],
        )

    class _FakeApp:
        def __init__(self, **_kw):
            pass

        def bind(self, *_a, **_kw):
            return self

    fake_runplz = SimpleNamespace(
        App=_FakeApp,
        gather=lambda futs, **_kw: [f._value for f in futs],
    )
    monkeypatch.setitem(sys.modules, "runplz", fake_runplz)
    monkeypatch.setattr(cloud_dag, "_register_runplz_function", _capture_register)

    wave_specs = build_runplz_wave_specs(
        {"torch_pmhc_gpu": ("bigmhc-el",), "hlapollo_cpu": ("hlapollo",)},
        n_inputs=10,
        n_alleles=1,
        runplz_backend="gcp",
        accept_noncommercial=True,
    )
    ctx_df = pd.DataFrame({"peptide": ["SIINFEKLA"], "n_flank": ["AAAAA"], "c_flank": ["CCCCC"]})
    dispatch_runplz_dag(
        wave_specs,
        runplz_backend="gcp",
        archive_dir=tmp_path / "cross_wave_cal",
        contexts_df=ctx_df,
        alleles=["HLA-A*02:01"],
        calibration_predictors=["bigmhc-el", "hlapollo"],
        calibrate_ranks=True,
    )

    assert "stage1_calibration" in captured
    assert "stage1_calibration_hlapollo_cpu" in captured
    fn_gpu, spec_gpu = captured["stage1_calibration"]
    fn_hla, spec_hla = captured["stage1_calibration_hlapollo_cpu"]
    assert fn_gpu == "run_calibration_shard"
    assert fn_hla == "run_hlapollo_calibration_shard"
    assert spec_gpu.gpu == captured["stage2_torch_pmhc_gpu"][1].gpu
    assert spec_hla.gpu is None
    assert spec_hla.pip_packages == captured["stage2_hlapollo_cpu"][1].pip_packages


def test_ctor_accepts_kwarg_unwraps_lazy_predictors_and_merops_tapsmm_instantiate_1034(tmp_path):
    """_ctor_accepts_kwarg unwraps _LazyPredictor / MRO __init__, and merops + tap-smm instantiate & score cleanly (#1034)."""
    from mhctools.cli import args as mhctools_cli_args
    from topiary.proteome.local_execution import (
        _ctor_accepts_kwarg,
        instantiate_mhctools_predictor,
        run_predictor_local,
    )
    from topiary.proteome.planning import _STATIC_CAPABILITIES

    # Flank-blind lazy predictors must NOT look like they accept use_flanks or use_context
    for pname in ("bigmhc-el", "bigmhc-im", "caphla-el", "caphla-ba", "spearmint", "aegis", "mhcflurry-affinity"):
        cap = resolve_predictor_capability(pname)
        ctor = mhctools_cli_args.resolve_predictor(cap.mhctools_name)
        assert not _ctor_accepts_kwarg(ctor, "use_flanks"), f"{pname} falsely reported use_flanks"
        assert not _ctor_accepts_kwarg(ctor, "use_context"), f"{pname} falsely reported use_context"

    # DeepMHCIIpro_* delegates **kwargs to DeepMHCIIpro.__init__(..., use_context=None)
    for pname in ("deepmhciipro-el", "deepmhciipro-ba"):
        ctor = mhctools_cli_args.resolve_predictor(pname)
        assert not _ctor_accepts_kwarg(ctor, "use_flanks")
        assert _ctor_accepts_kwarg(ctor, "use_context")

    # Flank-configurable constructors explicitly declare use_flanks
    for pname in ("mhcflurry-processing", "netmhcpan42-el", "netmhciipan43-el"):
        ctor = mhctools_cli_args.resolve_predictor(pname)
        assert _ctor_accepts_kwarg(ctor, "use_flanks")

    # Every static capability's resolved constructor produces valid extra_kwargs
    for pname in sorted(_STATIC_CAPABILITIES):
        if pname in ("random", "merops"):
            continue
        cap = resolve_predictor_capability(pname)
        ctor = mhctools_cli_args.resolve_predictor(cap.mhctools_name)
        if not cap.use_flanks:
            if _ctor_accepts_kwarg(ctor, "use_flanks"):
                assert pname.startswith(("netmhcpan", "netmhciipan", "mhcflurry-processing"))

    # merops and canonical human-tapsmm / mouse-tapsmm instantiate and score real peptides end-to-end
    ctx_df = pd.DataFrame({
        "peptide": ["SLLQHLIGL", "SIINFEKLA"],
        "n_flank": ["AAAAA", "CCCCC"],
        "c_flank": ["DDDDD", "EEEEE"],
    })
    for pname in ("merops", "human-tapsmm", "mouse-tapsmm"):
        cap = resolve_predictor_capability(pname)
        pred = instantiate_mhctools_predictor(cap, alleles=())
        assert pred is not None
        out_df, stats = run_predictor_local(
            cap,
            ctx_df,
            (),
            archive_dir=tmp_path / f"arch_{pname}",
            resume=False,
        )
        assert stats["n_scored"] == 2
        assert len(out_df) == 2


def test_run_predictor_local_preserves_skipped_unsupported_alleles_on_mixed_and_resumed_panels_1033(tmp_path, monkeypatch):
    """run_predictor_local preserves skipped_unsupported_alleles on both initial scoring and resumed runs (#1033)."""
    from topiary.proteome import local_execution

    cap = resolve_predictor_capability("hlaiipred")
    supported_allele = "HLA-DRB1*01:01"
    unsupported = [
        ("HLA-DRB1*01:07", "not in HLAIIPred pseudosequence catalog"),
        ("HLA-DRB1*16:16", "not in HLAIIPred pseudosequence catalog"),
        ("HLA-DRB4*01:04", "not in HLAIIPred pseudosequence catalog"),
    ]
    mixed_alleles = [supported_allele, *(a for a, _ in unsupported)]

    def _fake_filter(_cap, alleles):
        rej = [(a, r) for a, r in unsupported if a in alleles]
        kept = [a for a in alleles if a == supported_allele]
        return kept, rej, []

    class _FakeHLAIIPred:
        def __init__(self, alleles=()):
            self.alleles = list(alleles)

        def predict(self, peptides):
            return [
                SimpleNamespace(
                    peptide=p,
                    allele=al,
                    score=0.42,
                    value=0.42,
                    percentile_rank=1.5,
                    kind="pMHC_presentation",
                )
                for p in peptides
                for al in self.alleles
            ]

    monkeypatch.setattr(local_execution, "_mhctools_filter_supported_alleles", _fake_filter)
    monkeypatch.setattr(
        local_execution,
        "instantiate_mhctools_predictor",
        lambda _cap, alleles, **_kw: _FakeHLAIIPred(alleles),
    )

    archive_dir = tmp_path / "hlaiipred_mixed"
    ctx_df = pd.DataFrame({
        "peptide": ["AAAAAAAAAAAAAAA", "CCCCCCCCCCCCCCC"],
        "n_flank": ["GGG", "HHH"],
        "c_flank": ["III", "JJJ"],
    })
    expected_skips = [{"allele": a, "reason": r} for a, r in unsupported]

    # 1. Initial scoring run on mixed panel
    df1, stats1 = local_execution.run_predictor_local(
        cap,
        ctx_df,
        mixed_alleles,
        archive_dir=archive_dir,
        resume=True,
        calibrate_ranks=False,
    )
    assert len(df1) == 2
    assert stats1["n_alleles"] == 1
    assert stats1["alleles_scored"] == 1
    assert stats1["skipped_unsupported_alleles"] == expected_skips

    # 2. Resumed run against the completed archive scores 0 new rows and preserves skips
    df2, stats2 = local_execution.run_predictor_local(
        cap,
        ctx_df,
        mixed_alleles,
        archive_dir=archive_dir,
        resume=True,
        calibrate_ranks=False,
    )
    assert len(df2) == 2
    assert stats2["n_alleles"] == 1
    assert stats2["alleles_scored"] == 0
    assert stats2["alleles_reused"] == 1
    assert stats2["n_scored"] == 0
    assert stats2["skipped_unsupported_alleles"] == expected_skips


def test_run_remote_calibration_worker_filters_unsupported_alleles_1034(tmp_path, monkeypatch):
    """Stage 1a remote calibration skips unsupported alleles cleanly via _mhctools_filter_supported_alleles (#1034)."""
    from topiary.proteome import cloud_dag, planning

    mount_dir = tmp_path / "ctx_mount"
    mount_dir.mkdir()
    pd.DataFrame({"peptide": ["SLLQHLIGL", "SIINFEKLA"], "n_flank": ["AAA", "CCC"], "c_flank": ["DDD", "EEE"]}).to_parquet(
        mount_dir / "len=9_shard=0000.parquet", index=False
    )

    seen_alleles: list[tuple[str, ...]] = []

    class _FakeBigMHC:
        def predict(self, peptides):
            return [
                SimpleNamespace(peptide=p, allele="HLA-A*02:01", score=0.75, value=0.75, percentile_rank=None, kind="pMHC_presentation")
                for p in peptides
            ]

    monkeypatch.setattr(
        planning,
        "_mhctools_filter_supported_alleles",
        lambda _cap, als: (["HLA-A*02:01"], [("HLA-B*99:99", "unsupported in BigMHC")], []),
    )
    monkeypatch.setattr(
        cloud_dag,
        "instantiate_mhctools_predictor",
        lambda _cap, alleles, **_kw: (seen_alleles.append(tuple(alleles)), _FakeBigMHC())[1],
    )
    orig_res = cloud_dag._resolve_worker_calibration_contexts_df
    monkeypatch.setattr(
        cloud_dag,
        "_resolve_worker_calibration_contexts_df",
        lambda payload, cap, **kw: orig_res(payload, cap, contexts_mount=mount_dir, **kw),
    )

    out_dir = tmp_path / "cal_out"
    res = cloud_dag._run_remote_calibration_worker({
        "predictor": "bigmhc-el",
        "archive_dir": str(tmp_path / "missing_driver"),
        "shard_output_dir": str(out_dir),
        "alleles": ["HLA-A*02:01", "HLA-B*99:99"],
        "species": "human",
        "n_peptides": 10,
        "seed": 42,
    })
    assert seen_alleles == [("HLA-A*02:01",)]
    assert res["calibrated_rows"] == 2
    assert res["skipped_unsupported_alleles"] == [{"allele": "HLA-B*99:99", "reason": "unsupported in BigMHC"}]


def test_prepare_worker_tools_env_relocates_dtu_nmhome_from_mounted_archive_1034(tmp_path, monkeypatch):
    """_prepare_worker_tools_env detects DTU archives mounted at /inputs/dtu and relocates hardcoded NMHOME paths (#1034)."""
    import io
    import tarfile
    from topiary.proteome.cloud_dag import _detect_dtu_tool_from_archive, _prepare_worker_tools_env

    # Build a synthetic netMHCpan-4.2 tarball staged at a filename with NO .tar.gz suffix (like /inputs/dtu)
    staged_file = tmp_path / "dtu"
    launcher_body = (
        "#!/bin/tcsh -f\n"
        "setenv NMHOME /usr/cbs/bio/src/netMHCpan-4.2\n"
        "echo $NMHOME\n"
    ).encode("latin-1")
    with tarfile.open(staged_file, "w:gz") as tf:
        info = tarfile.TarInfo("netMHCpan-4.2/netMHCpan")
        info.size = len(launcher_body)
        info.mode = 0o755
        tf.addfile(info, io.BytesIO(launcher_body))

    assert _detect_dtu_tool_from_archive(staged_file) == "netmhcpan"

    saved_env = {k: os.environ.get(k) for k in ("NETMHC_BUNDLE_HOME", "MHCTOOLS_DTU_CACHE", "HLAPOLLO_HOME", "PATH")}
    for k in ("NETMHC_BUNDLE_HOME", "MHCTOOLS_DTU_CACHE", "HLAPOLLO_HOME"):
        os.environ.pop(k, None)
    try:
        info_res = _prepare_worker_tools_env({}, dtu_mount=staged_file)
        assert info_res["path_entries"]
        extracted_launchers = [
            p
            for d in info_res["extracted_dirs"]
            for p in Path(d).rglob("netMHCpan")
            if p.is_file()
        ]
        assert extracted_launchers
        launcher_text = extracted_launchers[0].read_text(encoding="latin-1")
        assert "/usr/cbs/bio/src/netMHCpan-4.2" not in launcher_text
        assert str(extracted_launchers[0].parent) in launcher_text
        assert str(extracted_launchers[0].parent) in info_res["path_entries"]
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_run_predictor_local_batches_multi_allele_without_weight_reload_1036(tmp_path, monkeypatch):
    """run_predictor_local loads model weights once per identical-delta allele batch for non-for_genotype models (#1036)."""
    from topiary.proteome import local_execution
    from topiary.proteome.archive import ProteomeArchive
    from topiary.proteome.planning import resolve_predictor_capability

    cap = resolve_predictor_capability("bigmhc-el")
    ctx_df = pd.DataFrame({
        "peptide": ["SLLQHLIGL", "SIINFEKLA", "GILGFVFTL", "NLVPMVATV"],
        "n_flank": ["AAA", "CCC", "DDD", "EEE"],
        "c_flank": ["FFF", "GGG", "HHH", "III"],
    })
    alleles = [
        "HLA-A*02:01",
        "HLA-A*01:01",
        "HLA-B*07:02",
        "HLA-B*08:01",
        "HLA-C*07:01",
        "HLA-C*07:02",
    ]
    inst_calls: list[tuple[str, ...]] = []

    class _NoForGenotypePredictor:
        def __init__(self, configured_alleles):
            self._alleles = tuple(configured_alleles)

        def predict(self, peptides):
            rows = []
            for p_idx, pep in enumerate(peptides):
                for a_idx, al in enumerate(self._alleles):
                    sc = round(0.1 + 0.15 * p_idx + 0.02 * a_idx, 4)
                    rows.append(
                        SimpleNamespace(
                            peptide=pep,
                            allele=al,
                            score=sc,
                            value=sc,
                            percentile_rank=None,
                            kind="pMHC_presentation",
                        )
                    )
            return rows

    monkeypatch.setattr(
        local_execution,
        "_mhctools_filter_supported_alleles",
        lambda _cap, als: (tuple(als), (), ()),
    )
    monkeypatch.setattr(
        local_execution,
        "instantiate_mhctools_predictor",
        lambda _cap, alleles, **_kw: (inst_calls.append(tuple(alleles)), _NoForGenotypePredictor(alleles))[1],
    )

    # Case A: Uniform 6-allele run WITH calibration -> single model load reused for both calibration and scoring
    arch_a = tmp_path / "batch_uniform"
    df_a, stats_a = local_execution.run_predictor_local(
        cap,
        ctx_df,
        alleles,
        archive_dir=arch_a,
        resume=False,
        calibrate_ranks=True,
        calibration_n_peptides=10,
        chunk_size=12,  # forces multiple chunks (batch_step = max(1, 12 // 6) = 2)
    )
    assert inst_calls == [tuple(alleles)]
    assert stats_a["alleles_scored"] == 6
    assert stats_a["n_scored"] == 24
    assert len(df_a) == 24
    assert "bigmhc_el_pr" in df_a.columns
    assert df_a["bigmhc_el_pr"].notna().all()
    for al in alleles:
        al_df = ProteomeArchive(arch_a).pmhc("bigmhc-el", alleles=[al])
        assert sorted(al_df["peptide"].tolist()) == sorted(ctx_df["peptide"].tolist())
        assert set(al_df["allele"].tolist()) == {al}

    # Case B: Heterogeneous per_allele_peptides -> grouped into 2 batches (2 shared alleles + 1 distinct allele)
    inst_calls.clear()
    arch_b = tmp_path / "batch_hetero"
    per_al = {
        "HLA-A*02:01": {"SLLQHLIGL", "GILGFVFTL"},
        "HLA-B*07:02": {"SLLQHLIGL", "GILGFVFTL"},
        "HLA-C*07:01": {"SIINFEKLA"},
    }
    df_b, stats_b = local_execution.run_predictor_local(
        cap,
        ctx_df,
        ["HLA-A*02:01", "HLA-B*07:02", "HLA-C*07:01"],
        archive_dir=arch_b,
        resume=False,
        per_allele_peptides=per_al,
        calibrate_ranks=False,
    )
    assert inst_calls == [("HLA-A*02:01", "HLA-B*07:02"), ("HLA-C*07:01",)]
    assert stats_b["alleles_scored"] == 3
    assert stats_b["n_scored"] == 5
    assert sorted(ProteomeArchive(arch_b).pmhc("bigmhc-el", alleles=["HLA-A*02:01"])["peptide"].tolist()) == [
        "GILGFVFTL",
        "SLLQHLIGL",
    ]
    assert ProteomeArchive(arch_b).pmhc("bigmhc-el", alleles=["HLA-C*07:01"])["peptide"].tolist() == ["SIINFEKLA"]


def test_prepare_worker_tools_env_configures_repacked_dtu_tree_1036(tmp_path):
    """_prepare_worker_tools_env wires NETMHCpan, <plat>/data symlink, TMPDIR, and helper +x bits on repacked DTU tarballs (#1036)."""
    import io
    import stat
    import tarfile
    from topiary.proteome.cloud_dag import _prepare_worker_tools_env

    # Repacked tarball layout (like netmhcpan42f_linux.tar.gz): no top-level netMHCpan-4.2/ dir, no tcsh wrapper
    staged_file = tmp_path / "dtu"
    bin_bytes = b"#!/bin/sh\necho ok\n"
    helper_bytes = b"#!/bin/sh\necho helper\n"
    version_bytes = b"NetMHCpan version 4.2f\n"
    with tarfile.open(staged_file, "w:gz") as tf:
        for rel, body, mode in (
            ("Linux_x86_64/bin/netMHCpan-4.2", bin_bytes, 0o644),
            ("Linux_x86_64/bin/nnalign_gaps_helper", helper_bytes, 0o644),
            ("data/version", version_bytes, 0o644),
        ):
            info = tarfile.TarInfo(rel)
            info.size = len(body)
            info.mode = mode
            tf.addfile(info, io.BytesIO(body))

    env_keys = ("NETMHCpan", "NMHOME", "TMPDIR", "NETMHC_BUNDLE_HOME", "MHCTOOLS_DTU_CACHE", "PATH")
    saved_env = {k: os.environ.get(k) for k in env_keys}
    for k in ("NETMHCpan", "NMHOME", "TMPDIR", "NETMHC_BUNDLE_HOME", "MHCTOOLS_DTU_CACHE"):
        os.environ.pop(k, None)
    try:
        info_res = _prepare_worker_tools_env({}, dtu_mount=staged_file)
        netmhcpan_env = os.environ.get("NETMHCpan")
        assert netmhcpan_env is not None
        plat_dir = Path(netmhcpan_env)
        assert plat_dir.name == "Linux_x86_64"
        assert (plat_dir / "data" / "version").is_file()
        assert "4.2f" in (plat_dir / "data" / "version").read_text(encoding="utf-8")
        assert os.environ.get("TMPDIR") and Path(os.environ["TMPDIR"]).is_dir()
        assert os.environ.get("NMHOME") == str(plat_dir.parent)
        assert str(plat_dir / "bin") in info_res["path_entries"]
        helper_path = plat_dir / "bin" / "nnalign_gaps_helper"
        assert bool(helper_path.stat().st_mode & stat.S_IXUSR)
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_dispatch_runplz_dag_parallel_pool_concurrency_and_small_corpus_single_shard_1036(tmp_path, monkeypatch):
    """dispatch_runplz_dag uses sum(max_concurrency) for VM pools and skips length sharding on small corpora (#1036)."""
    from contextlib import contextmanager
    import sys
    import types
    from topiary.proteome import cloud_dag
    from topiary.proteome.cloud_dag import WaveExecutionSpec, dispatch_runplz_dag

    archive_dir = tmp_path / "small_gcp_archive"
    archive_dir.mkdir(parents=True)
    ctx_df = pd.DataFrame({
        "peptide": ["SLLQHLIG", "SLLQHLIGL", "SLLQHLIGLS", "SIINFEKLA"],
        "n_flank": ["AAA", "BBB", "CCC", "DDD"],
        "c_flank": ["EEE", "FFF", "GGG", "HHH"],
    })

    recorded: dict[str, object] = {"reuse_kwargs": None, "shard_counts": {}}

    class _FakeDecoratedFn:
        def __init__(self, wave_name):
            self.wave_name = wave_name

        def map(self, payloads, **_kw):
            recorded["shard_counts"][self.wave_name] = len(payloads)
            return [{"wave_name": self.wave_name, "shard_index": i, "predictors": {}} for i in range(len(payloads))]

    class _FakeApp:
        def __init__(self, name, **_kw):
            self.name = name

        def function(self, **_kw):
            def _dec(fn):
                return _FakeDecoratedFn(fn.__name__)
            return _dec

        def bind(self, *_a, **_kw):
            return self

        @contextmanager
        def reuse_workers(self, *, lifetime_seconds=None, idle_seconds=None, max_concurrency=None):
            recorded["reuse_kwargs"] = {
                "lifetime_seconds": lifetime_seconds,
                "idle_seconds": idle_seconds,
                "max_concurrency": max_concurrency,
            }
            yield self

    fake_runplz = types.ModuleType("runplz")
    fake_runplz.App = _FakeApp  # type: ignore[attr-defined]
    fake_runplz.Image = SimpleNamespace(from_registry=lambda *a, **kw: SimpleNamespace(apt_install=lambda *x: None, pip_install=lambda *x: None, run_commands=lambda *x: None, env=lambda *x: None))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "runplz", fake_runplz)
    monkeypatch.setattr(cloud_dag, "_register_runplz_function", lambda app, rp, fn, *, spec, **_kw: _FakeDecoratedFn(spec.wave_name))
    monkeypatch.setattr(cloud_dag, "_build_runplz_app_and_bind_kwargs", lambda rp, backend, **_kw: (_FakeApp("t"), {}, {}, None))

    waves = [
        WaveExecutionSpec(
            wave_name="torch_pmhc_gpu",
            predictors=("mhcprime",),
            base_image="python:3.12-slim",
            gpu="L4",
            memory_gb=16,
            cpu=4,
            pip_packages=(),
            env={},
            n_shards=1,
            max_concurrency=2,
            shard_unit="context_or_allele_batch",
            shard_items=250_000,
        ),
        WaveExecutionSpec(
            wave_name="dtu_cpu",
            predictors=("netmhcpan42-el",),
            base_image="python:3.12-slim",
            gpu=None,
            memory_gb=32,
            cpu=16,
            pip_packages=(),
            env={},
            n_shards=1,
            max_concurrency=3,
            shard_unit="allele_length_chunk",
            shard_items=100_000,
        ),
    ]

    dispatch_runplz_dag(
        waves,
        runplz_backend="gcp",
        archive_dir=archive_dir,
        alleles=["HLA-A*02:01"],
        contexts_df=ctx_df,
        calibrate_ranks=False,
    )
    assert recorded["reuse_kwargs"] is not None
    assert recorded["reuse_kwargs"]["max_concurrency"] == 5
    # 4 peptides across 3 lengths (8, 9, 10) <= 100k shard_items -> single shard, not 3 per-length shards
    assert recorded["shard_counts"] == {"torch_pmhc_gpu": 1, "dtu_cpu": 1}


def test_collect_published_shard_dir_falls_back_to_pull_file_from_cloud_1036(tmp_path, monkeypatch):
    """_collect_published_shard_dir falls back to pull_file_from_cloud with SHA-256 and path-safety checks (#1036)."""
    import hashlib
    pytest.importorskip("runplz")
    from runplz.storage.publication import (
        DestinationStatus,
        PublicationReceipt,
        PublishedFile,
        write_publication_receipt,
    )
    from topiary.proteome import cloud_dag
    import runplz.storage.publication as pub_mod

    src_pq = tmp_path / "remote_source.parquet"
    pd.DataFrame({"peptide": ["SLLQHLIGL"], "allele": ["HLA-A*02:01"], "mhcflurry_pres": [0.91]}).to_parquet(
        src_pq, index=False
    )
    pq_bytes = src_pq.read_bytes()
    pq_sha = hashlib.sha256(pq_bytes).hexdigest()

    shard_dir = tmp_path / "shard_0000"
    (shard_dir / ".runplz").mkdir(parents=True)
    receipt = PublicationReceipt(
        run_id="run-1036",
        attempt_id="attempt-1",
        compute_status="succeeded",
        compute_exit_code=0,
        backend="gcp",
        local_collection_status="skipped",
        destinations=(
            DestinationStatus(
                name="proteome_archive",
                status="published",
                required=True,
                retention="retain",
                target_uri="gs://demo-bucket/trial/.work/published/run-1036",
                target_profile=None,
                files=(
                    PublishedFile(
                        path="pmhc/mhcflurry/HLA-A_02_01.parquet",
                        uri="gs://demo-bucket/trial/.work/published/run-1036/pmhc/mhcflurry/HLA-A_02_01.parquet",
                        size=len(pq_bytes),
                        sha256=f"sha256:{pq_sha}",
                    ),
                    PublishedFile(
                        path="../escape.parquet",
                        uri="gs://demo-bucket/trial/.work/published/run-1036/escape.parquet",
                        size=len(pq_bytes),
                        sha256=f"sha256:{pq_sha}",
                    ),
                ),
                bytes_uploaded=len(pq_bytes),
            ),
        ),
    )
    write_publication_receipt(shard_dir / ".runplz" / "publication.json", receipt)

    def _fail_collect(*_a, **_kw):
        raise RuntimeError("No bearer token found for private GCS gs://demo-bucket")

    def _fake_pull(target, rel, dest):
        assert target.scheme == "gs"
        assert target.bucket_or_volume == "demo-bucket"
        assert str(rel) == "HLA-A_02_01.parquet"
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_bytes(pq_bytes)
        return Path(dest)

    monkeypatch.setattr(pub_mod, "collect_from_receipt", _fail_collect)
    monkeypatch.setattr(cloud_dag, "pull_file_from_cloud", _fake_pull)

    work_root = tmp_path / ".work"
    collected = cloud_dag._collect_published_shard_dir(shard_dir, work_root)
    out_pq = collected / "pmhc" / "mhcflurry" / "HLA-A_02_01.parquet"
    assert out_pq.is_file()
    assert pd.read_parquet(out_pq)["peptide"].tolist() == ["SLLQHLIGL"]
    assert not (collected.parent / "escape.parquet").exists()


def test_release_predictor_gpu_memory_closes_warm_workers_and_clears_caches_1038(tmp_path, monkeypatch):
    """release_predictor_gpu_memory delegates to mhctools.release_model_memory and falls back on older mhctools (#1038)."""
    import sys
    import threading
    import types
    from topiary.proteome import cloud_dag, local_execution

    events: list[str] = []
    fake_mhctools_legacy = types.ModuleType("mhctools")
    fake_ww = types.ModuleType("mhctools.warm_worker")
    fake_ww.close_warm_workers = lambda: (events.append("close_warm_workers"), 1)[1]  # type: ignore[attr-defined]

    fake_bigmhc = types.ModuleType("mhctools.bigmhc")
    fake_bigmhc._CACHE_LOCK = threading.Lock()  # type: ignore[attr-defined]
    fake_bigmhc._MODEL_CACHE = {("el", "cuda", "fp32"): ["heavy_weights"]}  # type: ignore[attr-defined]

    fake_spearmint = types.ModuleType("mhctools.spearmint")
    fake_spearmint._MODEL_CACHE = {("k",): "3gb_model", ("k2",): "extra"}  # type: ignore[attr-defined]

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        empty_cache=lambda: events.append("cuda_empty_cache"),
    )

    # 1. Legacy mhctools (<4.56.0) fallback path without release_model_memory
    monkeypatch.setitem(sys.modules, "mhctools", fake_mhctools_legacy)
    monkeypatch.setitem(sys.modules, "mhctools.warm_worker", fake_ww)
    monkeypatch.setitem(sys.modules, "mhctools.bigmhc", fake_bigmhc)
    monkeypatch.setitem(sys.modules, "mhctools.spearmint", fake_spearmint)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    summary = local_execution.release_predictor_gpu_memory()
    assert summary == {
        "closed_warm_workers": 1,
        "cleared_model_caches": 3,
        "cuda_cache_emptied": 1,
    }
    assert events == ["close_warm_workers", "cuda_empty_cache"]
    assert fake_bigmhc._MODEL_CACHE == {}
    assert fake_spearmint._MODEL_CACHE == {}

    # 2. Modern mhctools (>=4.56.0) path delegates once to mhctools.release_model_memory without double-calling
    events.clear()
    fake_mhctools_modern = types.ModuleType("mhctools")
    fake_mhctools_modern.release_model_memory = lambda: (  # type: ignore[attr-defined]
        events.append("public_release"),
        {"warm_workers": 1, "bigmhc": 2},
    )[1]
    monkeypatch.setitem(sys.modules, "mhctools", fake_mhctools_modern)
    summary_modern = local_execution.release_predictor_gpu_memory()
    assert summary_modern == {
        "closed_warm_workers": 1,
        "cleared_model_caches": 2,
        "cuda_cache_emptied": 1,
    }
    assert events == ["public_release"]

    # Verify _run_remote_wave_worker invokes release_predictor_gpu_memory after every predictor even on error
    release_calls: list[int] = []
    monkeypatch.setattr(cloud_dag, "release_predictor_gpu_memory", lambda: (release_calls.append(1), {})[1])
    ctx_path = tmp_path / "shard=0000.parquet"
    pd.DataFrame({"peptide": ["SLLQHLIGL"], "n_flank": ["AAA"], "c_flank": ["CCC"]}).to_parquet(ctx_path, index=False)

    call_n = {"n": 0}

    def _fake_run_pred(*_a, **_kw):
        call_n["n"] += 1
        if call_n["n"] == 2:
            raise RuntimeError("boom on second model")
        return pd.DataFrame(), {"n_scored": 1}

    monkeypatch.setattr(cloud_dag, "run_predictor_local", _fake_run_pred)
    with pytest.raises(RuntimeError, match="boom on second model"):
        cloud_dag._run_remote_wave_worker({
            "wave_name": "torch_pmhc_gpu",
            "shard_index": 0,
            "predictors": ["mhcprime", "bigmhc-el"],
            "archive_dir": str(tmp_path),
            "shard_output_dir": str(tmp_path / "out"),
            "shard_contexts_path": str(ctx_path),
            "alleles": ["HLA-A*02:01"],
            "alleles_by_predictor": {"mhcprime": ["HLA-A*02:01"], "bigmhc-el": ["HLA-A*02:01"]},
            "species": "human",
        })
    assert len(release_calls) == 2


def test_is_predictor_complete_in_archive_and_stage0_stages_existing_calibration_1038(tmp_path, monkeypatch):
    """is_predictor_complete_in_archive detects complete vs missing/uncalibrated outputs and Stage 0 stages prior calibration (#1038)."""
    import sys
    import types
    from topiary.proteome import cloud_dag
    from topiary.proteome.archive import pmhc_allele_parquet_path, processing_parquet_path, write_parquet_atomic
    from topiary.proteome.local_execution import is_predictor_complete_in_archive
    from topiary.proteome.planning import resolve_predictor_capability

    arch = tmp_path / "resume_arch"
    arch.mkdir()
    ctx_df = pd.DataFrame({
        "peptide": ["SLLQHLIGL", "SIINFEKLA"],
        "n_flank": ["SALQ", "AAAA"],
        "c_flank": ["SNLT", "CCCC"],
    })

    # Processing model incomplete -> complete
    eramer_cap = resolve_predictor_capability("eramer")
    assert is_predictor_complete_in_archive(arch, eramer_cap, ctx_df, ()) == (False, 0)
    write_parquet_atomic(
        pd.DataFrame({
            "peptide": ["SLLQHLIGL", "SIINFEKLA"],
            "n_flank": ["SALQ", "AAAA"],
            "c_flank": ["", ""],
            "eramer_internal": [0.1, 0.2],
        }),
        processing_parquet_path(arch, "eramer"),
    )
    assert is_predictor_complete_in_archive(arch, eramer_cap, ctx_df, ()) == (True, 2)

    # Calibrated pMHC model incomplete when bigmhc_el_pr is missing, complete once populated
    big_cap = resolve_predictor_capability("bigmhc-el")
    al_path = pmhc_allele_parquet_path(arch, "bigmhc-el", "HLA-A*02:01")
    write_parquet_atomic(
        pd.DataFrame({
            "peptide": ["SLLQHLIGL", "SIINFEKLA"],
            "allele": ["HLA-A*02:01", "HLA-A*02:01"],
            "bigmhc_el": [0.95, 0.2],
        }),
        al_path,
    )
    assert is_predictor_complete_in_archive(arch, big_cap, ctx_df, ["HLA-A*02:01"], require_calibrated_ranks=True) == (False, 0)
    write_parquet_atomic(
        pd.DataFrame({
            "peptide": ["SLLQHLIGL", "SIINFEKLA"],
            "allele": ["HLA-A*02:01", "HLA-A*02:01"],
            "bigmhc_el": [0.95, 0.2],
            "bigmhc_el_pr": [0.05, 50.0],
        }),
        al_path,
    )
    assert is_predictor_complete_in_archive(arch, big_cap, ctx_df, ["HLA-A*02:01"], require_calibrated_ranks=True) == (True, 2)

    # Stage 0 stages pre-existing calibration/*.parquet even when calibration_predictors=()
    cal_dir = arch / "calibration"
    cal_dir.mkdir(parents=True)
    pd.DataFrame({"peptide": ["SLLQHLIGL"], "allele": ["HLA-A*02:01"], "bigmhc_el": [0.95]}).to_parquet(
        cal_dir / "bigmhc-el_ref10k.parquet", index=False
    )
    fake_runplz = types.ModuleType("runplz")
    monkeypatch.setitem(sys.modules, "runplz", fake_runplz)
    monkeypatch.setattr(cloud_dag, "_build_runplz_app_and_bind_kwargs", lambda *_a, **_kw: (SimpleNamespace(), {}, {}, None))
    res = cloud_dag.dispatch_runplz_dag(
        [],
        runplz_backend="gcp",
        archive_dir=arch,
        alleles=["HLA-A*02:01"],
        contexts_df=ctx_df,
        calibration_predictors=(),
        calibrate_ranks=True,
    )
    assert res["failed_shards"] == []
    assert (arch / ".work" / "contexts" / "calibration" / "bigmhc-el_ref10k.parquet").is_file()


def test_predict_proteome_cli_exits_3_on_partial_failure_1038(tmp_path, monkeypatch, capsys):
    """Real predict_proteome() stamps manifest['status'] and CLI exits 3 on partial cloud failures (#1038, #1040)."""
    import json
    from topiary.cli import proteome as proteome_cli
    from topiary.proteome import pipeline as pipeline_mod
    from topiary.proteome import planning as planning_mod

    fasta = tmp_path / "prame.fasta"
    fasta.write_text(">PRAME\nMERRRLWGSIQSRYISMSVWTSPRRLVELAGQSLLKDEALAIAALELLPRELFPPLFMAAFDGRHSQTLKAMVQAWPFTCLPLGVLMKGQHLHLETFKAVLDGLDVLLAQEVRPRRWKLQVLDLRKNSHQDFWTVWSGNRASLYSFPEPEAAQPMTKKRKVDGLSTEAEQPFIPVEVLVDLFLKEGACDELFSYLIEKVKRKKNVLRLCCKKLKIFAMPMQDIKMILKMVQLDSIEDLEVTCTWKLPTLAKFSPYLGQMINLRRLLLSHIHASSYISPEKEEQYIAQFTSQFLSLQCLQALYVDSLFFLRGRLDQLLRHVMNPLETLSITNCRLSEGDVMHLSQSPSVSQLSVLSLSGVMLTDVSPEPLQALLERASATLQDLVFDECGITDDQLLALLPSLSHCSQLTTLSFYGNSISISALQSLLQHLIGLSNLTHVLYPVPLESYEDIHGTLHLERLAYLHARLRELLCELGRPSMVWLSANPCPHCGDRTFYDPEPILCPCFMPN\n")

    # Force cloud DAG dispatch without requiring optional runplz in base CI environments
    monkeypatch.setattr(planning_mod, "_try_import_runplz", lambda: SimpleNamespace(resolve_backend=lambda name: name))
    monkeypatch.setattr(pipeline_mod, "should_use_local_fast_path", lambda *_a, **_kw: (False, "test"))

    def _fake_failed_dag(*_a, **_kw):
        return {
            "group_id": "test-partial",
            "storage_mode": "local",
            "vm_worker_pool_used": False,
            "stage1_calibration": {},
            "stage1_prefilter": None,
            "wave_receipts": {},
            "failed_shards": [
                {"wave_name": "mhcflurry_gpu", "predictors": ["mhcflurry"], "error": "ProvisioningError"},
                {"wave_name": "torch_pmhc_gpu", "predictors": ["mhcprime"], "error": "OOM"},
            ],
            "detached": False,
        }

    monkeypatch.setattr(pipeline_mod, "dispatch_runplz_dag", _fake_failed_dag)
    partial_dir = tmp_path / "partial_arch"
    rc_fail = proteome_cli.main([
        "--proteome-fasta", str(fasta),
        "--alleles", "HLA-A*02:01",
        "--predictors", "mhcflurry",
        "--peptide-lengths", "9",
        "--translation-model", "none",
        "--backend", "gcp",
        "--no-live-progress",
        "--output-dir", str(partial_dir),
    ])
    err_fail = capsys.readouterr().err
    manifest_fail = json.loads((partial_dir / "manifest.json").read_text())
    assert manifest_fail["status"] == "partial_failure"
    assert manifest_fail["dag"]["status"] == "partial_failure"
    assert len(manifest_fail["dag"]["failed_shards"]) == 2
    assert rc_fail == 3
    assert "partial failures" in err_fail
    assert "mhcflurry_gpu" in err_fail
    assert "torch_pmhc_gpu" in err_fail
    assert "--resume" in err_fail

    # Contrast with a clean succeeded cloud DAG: manifest['status'] == 'succeeded' and CLI exits 0
    monkeypatch.setattr(
        pipeline_mod,
        "dispatch_runplz_dag",
        lambda *_a, **_kw: {
            "group_id": "test-ok",
            "storage_mode": "local",
            "vm_worker_pool_used": False,
            "stage1_calibration": {},
            "stage1_prefilter": None,
            "wave_receipts": {},
            "failed_shards": [],
            "detached": False,
        },
    )
    ok_dir = tmp_path / "ok_arch"
    rc_ok = proteome_cli.main([
        "--proteome-fasta", str(fasta),
        "--alleles", "HLA-A*02:01",
        "--predictors", "mhcflurry",
        "--peptide-lengths", "9",
        "--translation-model", "none",
        "--backend", "gcp",
        "--no-live-progress",
        "--output-dir", str(ok_dir),
    ])
    err_ok = capsys.readouterr().err
    manifest_ok = json.loads((ok_dir / "manifest.json").read_text())
    assert manifest_ok["status"] == "succeeded"
    assert manifest_ok["dag"]["status"] == "succeeded"
    assert rc_ok == 0
    assert "Wrote proteome archive" in err_ok


def test_spearmint_routed_to_esm_pmhc_gpu_wave_with_calibrated_sharding_and_cuda_precision_1044(
    tmp_path, monkeypatch,
):
    """SPEARMINT uses dedicated esm_pmhc_gpu wave, calibrated throughput/sharding, and CUDA mixed precision (#1044)."""
    import sys
    import types
    from topiary.proteome import (
        CONTAINER_WAVES,
        build_runplz_wave_specs,
        build_wave_schedule,
        get_throughput_profile,
        resolve_predictor_capability,
    )
    from topiary.proteome import cloud_dag
    from topiary.proteome.local_execution import instantiate_mhctools_predictor

    # 1. Wave routing & GPU container env
    caps = [
        resolve_predictor_capability(p)
        for p in ("mhcprime", "bigmhc-el", "spearmint", "deeptap")
    ]
    waves = build_wave_schedule(caps)
    assert waves["torch_pmhc_gpu"] == ("mhcprime", "bigmhc-el", "deeptap")
    assert waves["esm_pmhc_gpu"] == ("spearmint",)
    # torch_pmhc_gpu stays FP32 to avoid cuDNN bfloat16 GRU failures in DeepTAP (#1046)
    assert "MHCTOOLS_PRECISION" not in CONTAINER_WAVES["torch_pmhc_gpu"]["env"]
    assert CONTAINER_WAVES["esm_pmhc_gpu"]["env"]["MHCTOOLS_PRECISION"] == "auto"

    # 2. Calibrated ESM2-650M throughput & multi-GPU allele-batch sharding for 57,500 pairs
    prof = get_throughput_profile("spearmint")
    assert prof.throughput_pairs_per_sec_gpu is not None and prof.throughput_pairs_per_sec_gpu <= 25.0
    assert prof.min_vram_gb >= 12.0

    wave_specs = build_runplz_wave_specs(
        waves,
        n_inputs=2500,
        n_alleles=23,
        runplz_backend="gcp",
        accept_noncommercial=True,
    )
    by_wave = {ws.wave_name: ws for ws in wave_specs}
    assert by_wave["torch_pmhc_gpu"].n_shards == 1
    assert by_wave["esm_pmhc_gpu"].n_shards == 6
    assert by_wave["esm_pmhc_gpu"].env["MHCTOOLS_PRECISION"] == "auto"

    alleles_23 = [f"HLA-A*02:{i:02d}" for i in range(1, 24)]
    ctx_shards = [{"path": str(tmp_path / "shard=0000.parquet"), "peptide_length": None}]
    payloads = cloud_dag._build_wave_shard_payloads(
        by_wave["esm_pmhc_gpu"],
        archive_root=tmp_path,
        context_shards=ctx_shards,
        alleles_by_predictor={"spearmint": alleles_23},
        default_alleles=alleles_23,
        species="homo_sapiens",
        resume=True,
        storage_uri=None,
        float_precision="float32",
        compact_ids=False,
        calibrate_ranks=True,
    )
    assert len(payloads) == 6
    assert sorted(a for p in payloads for a in p["alleles"]) == sorted(alleles_23)

    # 3. SPEARMINT CUDA precision selection (fp16 on T4, bf16 on L4/A100, respects explicit MHCTOOLS_PRECISION)
    captured_kwargs: list[dict[str, object]] = []

    class _FakeSpearmint:
        def __init__(self, alleles, precision=None):
            captured_kwargs.append({"alleles": list(alleles), "precision": precision})

    import mhctools.cli.args as mhctools_cli_args

    monkeypatch.setattr(mhctools_cli_args, "resolve_predictor", lambda name: _FakeSpearmint if name == "spearmint" else None)
    spear_cap = resolve_predictor_capability("spearmint")

    # PyTorch 2.16 on Tesla T4 (sm_75): is_bf16_supported() defaults to including_emulation=True
    # and returns True, while including_emulation=False returns False -> MUST pick hardware fp16 (#1046).
    fake_torch_t4 = types.ModuleType("torch")
    fake_torch_t4.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        is_bf16_supported=lambda including_emulation=True: bool(including_emulation),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_t4)
    monkeypatch.delenv("MHCTOOLS_PRECISION", raising=False)
    instantiate_mhctools_predictor(spear_cap, ["HLA-A*02:01"])
    assert captured_kwargs[-1]["precision"] == "fp16"

    fake_torch_l4 = types.ModuleType("torch")
    fake_torch_l4.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        is_bf16_supported=lambda including_emulation=True: True,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_l4)
    monkeypatch.setenv("MHCTOOLS_PRECISION", "auto")
    instantiate_mhctools_predictor(spear_cap, ["HLA-A*02:01"])
    assert captured_kwargs[-1]["precision"] == "bf16"

    # Explicit user override (e.g. MHCTOOLS_PRECISION=fp32) is left untouched
    monkeypatch.setenv("MHCTOOLS_PRECISION", "fp32")
    instantiate_mhctools_predictor(spear_cap, ["HLA-A*02:01"])
    assert captured_kwargs[-1]["precision"] is None


def test_stage1a_calibration_includes_prefilter_only_predictor_assets_1042(tmp_path, monkeypatch):
    """Stage 1a calibration builds predictor assets when a prefilter-only predictor is absent from Stage 2 (#1042)."""
    import sys
    from typing import Any
    from topiary.proteome import cloud_dag
    from topiary.proteome.cloud_dag import dispatch_runplz_dag

    def _run_and_capture(stage2_waves, cal_preds, prefilter_preds, hap_preds=(), sample_sets=None):
        captured: dict[str, tuple[str, Any]] = {}

        def _capture_register(_app, _runplz, worker_fn, *, spec, stage_name, **_kw):
            captured[stage_name] = (worker_fn.__name__, spec)
            return SimpleNamespace(
                spawn=lambda p: SimpleNamespace(
                    outputs_dir=Path(p["shard_output_dir"]),
                    _value={"predictor": p["predictor"]},
                ),
                map=lambda payloads, **_k: [
                    SimpleNamespace(
                        ok=True,
                        value={
                            "wave_name": p["wave_name"],
                            "shard_index": p.get("shard_index", 0),
                            "predictors": {},
                        },
                        outputs_dir=Path(p["shard_output_dir"]),
                        attempts=1,
                        error=None,
                    )
                    for p in payloads
                ],
            )

        class _FakeApp:
            def __init__(self, **_kw):
                pass

            def bind(self, *_a, **_kw):
                return self

        fake_runplz = SimpleNamespace(
            App=_FakeApp,
            gather=lambda futs, **_kw: [f._value for f in futs],
        )
        monkeypatch.setitem(sys.modules, "runplz", fake_runplz)
        monkeypatch.setattr(cloud_dag, "_register_runplz_function", _capture_register)

        wave_specs = build_runplz_wave_specs(
            stage2_waves,
            n_inputs=10,
            n_alleles=1,
            runplz_backend="gcp",
            accept_noncommercial=True,
        )
        ctx_df = pd.DataFrame(
            {"peptide": ["SLLQHLIGLAAA"], "n_flank": ["AAAAA"], "c_flank": ["CCCCC"]}
        )
        dispatch_runplz_dag(
            wave_specs,
            runplz_backend="gcp",
            archive_dir=tmp_path / f"cal_{'_'.join(cal_preds)}_{len(hap_preds)}",
            contexts_df=ctx_df,
            alleles=["HLA-DRB1*01:01"],
            calibration_predictors=list(cal_preds),
            prefilter_predictors=list(prefilter_preds),
            haplotype_predictors=list(hap_preds),
            sample_allele_sets=sample_sets,
            calibrate_ranks=True,
            accept_noncommercial=True,
        )
        return captured

    # Case 1: class2-full with prefilter-only caphla-el (absent from Stage 2 torch_pmhc_gpu)
    cap_c2 = _run_and_capture(
        {"torch_pmhc_gpu": ("deepmhciipro-el", "deepmhciipro-ba", "aegis", "hlaiipred", "graph-pmhc")},
        cal_preds=["caphla-el"],
        prefilter_preds=["caphla-el"],
    )
    stage2_cmds = cap_c2["stage2_torch_pmhc_gpu"][1].setup_commands
    cal_cmds = cap_c2["stage1_calibration"][1].setup_commands
    pf_cmds = cap_c2["stage1_prefilter"][1].setup_commands
    assert not any("mhctools fetch caphla" in c for c in stage2_cmds)
    assert any("mhctools fetch caphla" in c for c in cal_cmds), f"Missing caphla fetch in Stage 1a: {cal_cmds}"
    assert any("mhctools fetch caphla" in c for c in pf_cmds), f"Missing caphla fetch in Stage 1b: {pf_cmds}"
    assert cap_c2["stage1_calibration"][1].gpu == "L4"

    # Case 2: mixed group — bigmhc-el IS in Stage 2 torch_pmhc_gpu, caphla-el is prefilter-only
    cap_mixed = _run_and_capture(
        {"torch_pmhc_gpu": ("bigmhc-el", "mhcprime")},
        cal_preds=["bigmhc-el", "caphla-el"],
        prefilter_preds=["caphla-el"],
    )
    mixed_cal_cmds = cap_mixed["stage1_calibration"][1].setup_commands
    assert any("mhctools fetch bigmhc" in c for c in mixed_cal_cmds)
    assert any("mhctools fetch caphla" in c for c in mixed_cal_cmds)

    # Case 3: Stage 3b haplotype predictor absent from Stage 2 must not inherit wrong wave
    cap_hap = _run_and_capture(
        {"torch_pmhc_gpu": ("mhcprime",)},
        cal_preds=[],
        prefilter_preds=[],
        hap_preds=["mhcflurry"],
        sample_sets={"TC-797": ["HLA-A*02:01"]},
    )
    hap_spec = cap_hap["stage3b_haplotype"][1]
    assert "mhcflurry" in hap_spec.pip_packages
    assert any("mhcflurry-downloads" in c for c in hap_spec.setup_commands)


def test_fallback_collect_published_files_strips_sha256_prefix_1043(tmp_path, monkeypatch):
    """_fallback_collect_published_files accepts 'sha256:'-prefixed digests from runplz publication.json and rejects bad hashes (#1043)."""
    import hashlib
    from topiary.proteome import cloud_dag

    payload_bytes = b"PAR1-fake-parquet-payload"
    digest = hashlib.sha256(payload_bytes).hexdigest()

    def _fake_pull(target, fname, out_path):
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(payload_bytes)
        return Path(out_path)

    monkeypatch.setattr(cloud_dag, "pull_file_from_cloud", _fake_pull)

    dest = SimpleNamespace(
        files=(
            SimpleNamespace(
                path="calibration/bigmhc-el_ref10k.parquet",
                uri="gs://demo-bucket/run/calibration/bigmhc-el_ref10k.parquet",
                sha256=f"sha256:{digest}",
            ),
            SimpleNamespace(
                path="calibration/caphla-el_ref10k.parquet",
                uri="gs://demo-bucket/run/calibration/caphla-el_ref10k.parquet",
                sha256=f"SHA256:{digest.upper()}",
            ),
            SimpleNamespace(
                path="pmhc/mhcflurry/HLA-A_02_01.parquet",
                uri="gs://demo-bucket/run/pmhc/mhcflurry/HLA-A_02_01.parquet",
                sha256=digest,
            ),
            SimpleNamespace(
                path="pmhc/mhcflurry/corrupt.parquet",
                uri="gs://demo-bucket/run/pmhc/mhcflurry/corrupt.parquet",
                sha256="sha256:" + ("0" * 64),
            ),
        )
    )
    out_dir = tmp_path / "collected"
    n_ok = cloud_dag._fallback_collect_published_files(dest, out_dir)
    assert n_ok == 3
    assert (out_dir / "calibration" / "bigmhc-el_ref10k.parquet").read_bytes() == payload_bytes
    assert (out_dir / "calibration" / "caphla-el_ref10k.parquet").read_bytes() == payload_bytes
    assert (out_dir / "pmhc" / "mhcflurry" / "HLA-A_02_01.parquet").read_bytes() == payload_bytes
    assert not (out_dir / "pmhc" / "mhcflurry" / "corrupt.parquet").exists()


def test_multi_shard_wave_receipt_aggregates_allele_counts_accurately(tmp_path, monkeypatch):
    """Multi-shard allele-split waves aggregate n_alleles, alleles_scored, and calibrated_reference_rows across shards."""
    import sys
    from topiary.proteome import cloud_dag
    from topiary.proteome.cloud_dag import dispatch_runplz_dag

    def _fake_register(_app, _runplz, _worker_fn, *, spec, stage_name, **_kw):
        def _fake_map(payloads, **_k):
            outcomes = []
            for p in payloads:
                pred_stats = {}
                for pname in p["predictors"]:
                    als = p["alleles_by_predictor"][pname]
                    pred_stats[pname] = {
                        "n_alleles": len(als),
                        "alleles_scored": len(als),
                        "alleles_reused": 0,
                        "n_scored": len(als) * 100,
                        "n_reused": 0,
                        "calibrated_reference_rows": len(als) * 100,
                    }
                outcomes.append(
                    SimpleNamespace(
                        ok=True,
                        value={
                            "wave_name": p["wave_name"],
                            "shard_index": p["shard_index"],
                            "elapsed_seconds": 10.0,
                            "predictors": pred_stats,
                        },
                        outputs_dir=Path(p["shard_output_dir"]),
                        attempts=1,
                        error=None,
                    )
                )
            return outcomes

        return SimpleNamespace(map=_fake_map)

    class _FakeApp:
        def __init__(self, **_kw):
            pass

        def bind(self, *_a, **_kw):
            return self

    monkeypatch.setitem(sys.modules, "runplz", SimpleNamespace(App=_FakeApp))
    monkeypatch.setattr(cloud_dag, "_register_runplz_function", _fake_register)

    alleles_23 = [f"HLA-A*02:{i:02d}" for i in range(1, 24)]
    wave_specs = build_runplz_wave_specs(
        {"esm_pmhc_gpu": ("spearmint",)},
        n_inputs=2500,
        n_alleles=len(alleles_23),
        runplz_backend="gcp",
        accept_noncommercial=True,
    )
    ctx_df = pd.DataFrame({"peptide": ["SLLQHLIGL"], "n_flank": ["AAAAA"], "c_flank": ["CCCCC"]})
    dag = dispatch_runplz_dag(
        wave_specs,
        runplz_backend="gcp",
        archive_dir=tmp_path / "agg_alleles",
        contexts_df=ctx_df,
        alleles=alleles_23,
        alleles_by_predictor={"spearmint": alleles_23},
        calibrate_ranks=False,
    )
    sp = dag["waves"]["esm_pmhc_gpu"]["predictors"]["spearmint"]
    assert sp["shards"] == 6
    assert sp["n_alleles"] == 23
    assert sp["alleles_scored"] == 23
    assert sp["n_scored"] == 2300
    assert sp["calibrated_reference_rows"] == 2300


def test_prepare_worker_tools_env_mixmhc2pred_os_selection_and_dtu_case_aliases_1049_1050(tmp_path, monkeypatch):
    """_prepare_worker_tools_env selects OS-matching MixMHC2pred binary (#1050) and symlinks capitalized DTU binaries (#1049)."""
    import tempfile
    from topiary.proteome.cloud_dag import _create_dtu_binary_aliases, _prepare_worker_tools_env

    # The worker mutates both PATH and previously absent cache variables.
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

    # 1. MixMHC2pred tarball containing BOTH macOS Mach-O MixMHC2pred and Linux ELF MixMHC2pred_unix (#1050)
    dtu_mount = tmp_path / "inputs_dtu_m2"
    dtu_mount.mkdir()
    m2_tar = dtu_mount / "mixmhc2pred_linux.tar.gz"
    with tarfile.open(m2_tar, "w:gz") as tf:
        macho_bytes = b"\xcf\xfa\xed\xfe" + b"\x00" * 16
        info_mac = tarfile.TarInfo(name="MixMHC2pred-release/MixMHC2pred")
        info_mac.size = len(macho_bytes)
        info_mac.mode = 0o644
        tf.addfile(info_mac, io.BytesIO(macho_bytes))

        elf_bytes = b"\x7fELF" + b"\x00" * 16
        info_lin = tarfile.TarInfo(name="MixMHC2pred-release/MixMHC2pred_unix")
        info_lin.size = len(elf_bytes)
        info_lin.mode = 0o644
        tf.addfile(info_lin, io.BytesIO(elf_bytes))

    # 2. Repacked NetMHCIIpan 4.3 tarball with capitalized Linux_x86_64/bin/NetMHCIIpan-4.3 (#1049)
    n2_tar = dtu_mount / "netmhciipan43k_repacked.tar.gz"
    with tarfile.open(n2_tar, "w:gz") as tf:
        elf_bin = b"\x7fELF" + b"\x00" * 24
        info_bin = tarfile.TarInfo(name="Linux_x86_64/bin/NetMHCIIpan-4.3")
        info_bin.size = len(elf_bin)
        info_bin.mode = 0o644
        tf.addfile(info_bin, io.BytesIO(elf_bin))

        ver_bytes = b"4.3k\n"
        info_ver = tarfile.TarInfo(name="data/version")
        info_ver.size = len(ver_bytes)
        info_ver.mode = 0o644
        tf.addfile(info_ver, io.BytesIO(ver_bytes))

    monkeypatch.delenv("MIXMHC2PRED_EXECUTABLE", raising=False)
    monkeypatch.delenv("NETMHCIIpan", raising=False)
    monkeypatch.delenv("NetMHCIIpanPLAT", raising=False)
    monkeypatch.delenv("NMHOME", raising=False)
    monkeypatch.delenv("MHCTOOLS_DTU_CACHE", raising=False)

    res_linux = _prepare_worker_tools_env({}, dtu_mount=dtu_mount, host_system="Linux")
    chosen_lin = Path(res_linux["mixmhc2pred_executable"])
    assert chosen_lin.name == "MixMHC2pred_unix"
    assert bool(chosen_lin.stat().st_mode & stat.S_IXUSR)
    # macOS Mach-O sibling was NOT marked executable on Linux
    macho_sibling = chosen_lin.parent / "MixMHC2pred"
    assert macho_sibling.is_file()
    assert not bool(macho_sibling.stat().st_mode & stat.S_IXUSR)

    # Capitalized NetMHCIIpan-4.3 received lowercase unversioned symlink and platform data link (#1049)
    n2_plat = Path(os.environ["NETMHCIIpan"])
    assert (n2_plat / "data" / "version").is_file()
    assert (n2_plat / "bin" / "netMHCIIpan").is_symlink()
    assert os.readlink(n2_plat / "bin" / "netMHCIIpan") == "NetMHCIIpan-4.3"
    assert (n2_plat / "bin" / "netMHCIIpan-4.3").is_file()

    # On Darwin, MIXMHC2PRED_EXECUTABLE selects the Mach-O MixMHC2pred binary instead of ELF
    monkeypatch.delenv("MIXMHC2PRED_EXECUTABLE", raising=False)
    res_mac = _prepare_worker_tools_env({}, dtu_mount=dtu_mount, host_system="Darwin")
    assert Path(res_mac["mixmhc2pred_executable"]).name == "MixMHC2pred"

    # Direct alias helper covers NetMHCpan & NetMHCstabpan too
    syn_bin = tmp_path / "syn_bin"
    syn_bin.mkdir()
    (syn_bin / "NetMHCpan-4.2").write_bytes(b"\x7fELF\x00\x00")
    (syn_bin / "NetMHCstabpan-1.0").write_bytes(b"\x7fELF\x00\x00")
    _create_dtu_binary_aliases(syn_bin)
    assert (syn_bin / "netMHCpan").is_symlink()
    assert (syn_bin / "netMHCstabpan").is_symlink()


def test_stage1b_prefilter_avoids_length_shard_explosion_and_group_id_distinguishes_outputs_1050(
    tmp_path, monkeypatch
):
    """Stage 1b honors chunk-size guard (no 5-10x length shard explosion) and make_runplz_group_id hashes output_uri (#1050)."""
    import sys
    from topiary.proteome import cloud_dag, make_runplz_group_id
    from topiary.proteome.archive import pmhc_allele_parquet_path, write_parquet_atomic
    from topiary.proteome.cloud_dag import dispatch_runplz_dag

    # 1. make_runplz_group_id separates distinct archives using the same FASTA fingerprint
    g1 = make_runplz_group_id("homo_sapiens", None, "same-fasta-fp", output_uri="gs://bucket/run-class1")
    g2 = make_runplz_group_id("homo_sapiens", None, "same-fasta-fp", output_uri="gs://bucket/run-class2")
    g1_resume = make_runplz_group_id("homo_sapiens", None, "same-fasta-fp", output_uri="gs://bucket/run-class1")
    assert g1 != g2
    assert g1 == g1_resume

    # 2. Stage 1b small post-prefilter corpus (across 5 peptide lengths) stays 1 shard, not 5!
    rows = []
    for idx, plen in enumerate((8, 9, 10, 11, 12)):
        for k in range(4):
            pep = ("A" * (plen - 1)) + chr(ord("C") + k)
            rows.append({
                "context_id": idx * 4 + k,
                "peptide": pep,
                "peptide_length": plen,
                "n_flank": "AAAAA",
                "c_flank": "CCCCC",
            })
    ctx_df = pd.DataFrame(rows)

    recorded_shards: dict[str, list[dict[str, object]]] = {}
    received = {}

    def _fake_register(_app, _runplz, _worker_fn, *, spec, stage_name, **_kw):
        def _fake_map(payloads, **_k):
            recorded_shards[stage_name] = list(payloads)
            received[stage_name] = pd.read_parquet(payloads[0]["shard_contexts_path"]).context_id.tolist()
            outcomes = []
            for p in payloads:
                if stage_name == "stage1_prefilter":
                    shard_out = Path(p["shard_output_dir"])
                    # Keep 2 peptides per length (10 total across 5 lengths < 25k chunk)
                    pf_df = pd.DataFrame({
                        "peptide": [r["peptide"] for r in rows],
                        "n_flank": ["AAAAA"] * len(rows),
                        "c_flank": ["CCCCC"] * len(rows),
                        "allele": ["HLA-A*02:01"] * len(rows),
                        "mhcflurry_pres": [0.95 if i % 2 == 0 else 0.01 for i in range(len(rows))],
                        "mhcflurry_pres_pr": [0.5 if i % 2 == 0 else 50.0 for i in range(len(rows))],
                    })
                    write_parquet_atomic(pf_df, pmhc_allele_parquet_path(shard_out, "mhcflurry", "HLA-A*02:01"))
                outcomes.append(
                    SimpleNamespace(
                        ok=True,
                        value={
                            "wave_name": p["wave_name"],
                            "shard_index": p.get("shard_index", 0),
                            "predictors": {},
                        },
                        outputs_dir=Path(p["shard_output_dir"]),
                        attempts=1,
                        error=None,
                    )
                )
            return outcomes

        return SimpleNamespace(map=_fake_map)

    class _FakeApp:
        def __init__(self, **_kw):
            pass

        def bind(self, *_a, **_kw):
            return self

    monkeypatch.setitem(sys.modules, "runplz", SimpleNamespace(App=_FakeApp))
    monkeypatch.setattr(cloud_dag, "_register_runplz_function", _fake_register)

    wave_specs = build_runplz_wave_specs(
        {"torch_pmhc_gpu": ("mhcprime",), "dtu_cpu": ("netmhcpan42-el",)},
        n_inputs=len(ctx_df),
        n_alleles=1,
        runplz_backend="gcp",
        accept_noncommercial=True,
    )
    dispatch_runplz_dag(
        wave_specs,
        runplz_backend="gcp",
        archive_dir=tmp_path / "stage1b_guard",
        contexts_df=ctx_df,
        alleles=["HLA-A*02:01"],
        prefilter_predictors=["mhcflurry"],
        prefilter_max_rank=5.0,
        calibrate_ranks=False,
        accept_noncommercial=True,
    )
    # Must stay 1 shard (not 5 length shards) and use postfilter_ prefix
    assert len(recorded_shards["stage2_torch_pmhc_gpu"]) == 1
    assert len(recorded_shards["stage2_dtu_cpu"]) == 1
    assert Path(str(recorded_shards["stage2_torch_pmhc_gpu"][0]["shard_contexts_path"])).name == "postfilter_shard=0000.parquet"

    # A screen on Class I cannot remove Class II inputs (#1059).
    a, dr = "HLA-A*02:01", "HLA-DRB1*01:01"
    mixed = build_runplz_wave_specs(
        {"torch_pmhc_gpu": ("mhcprime",), "dtu_cpu": ("netmhciipan43-el",)},
        n_inputs=len(ctx_df), n_alleles=2, runplz_backend="gcp", accept_noncommercial=True,
    )
    dispatch_runplz_dag(
        mixed, runplz_backend="gcp", archive_dir=tmp_path / "mixed", contexts_df=ctx_df,
        alleles=[a, dr], alleles_by_predictor={"mhcflurry": [a], "mhcprime": [a], "netmhciipan43-el": [dr]},
        allowed_lengths_by_predictor={"mhcflurry": [8, 9, 10, 11, 12]},
        prefilter_predictors=["mhcflurry"], prefilter_scope="per-allele",
        calibrate_ranks=False, accept_noncommercial=True,
    )
    assert received["stage2_dtu_cpu"] == list(range(20))
    assert received["stage2_torch_pmhc_gpu"] == list(range(0, 20, 2))
    screen = recorded_shards["stage1_prefilter"][0]
    assert screen["allowed_lengths_by_predictor"]["mhcflurry"] == [8, 9, 10, 11, 12]
    assert screen["alleles_by_predictor"] == {"mhcflurry": [a]}


def test_cross_wave_shard_coalescing_pepsickle_gpu_default_and_non_duplication_1050(tmp_path, monkeypatch):
    """Fast waves coalesce small Stage 0 shards, colocated pepsickle is never duplicated across allele groups, and cloud runs colocate pepsickle on GPU by default (#1050)."""
    from topiary.proteome import cloud_dag, plan_proteome_run
    from topiary.proteome.planning import PYTORCH_CPU_INDEX_URL

    # 1. 20 context shards x 25k rows = 500k rows across 5 lengths
    ctx_shards = []
    for i in range(20):
        p = tmp_path / f"len={8 + (i // 4)}_shard={i:04d}.parquet"
        pd.DataFrame({"peptide": [f"PEPTIDE{i:02d}"], "n_flank": ["AAA"], "c_flank": ["CCC"]}).to_parquet(p, index=False)
        ctx_shards.append({"shard_index": i, "path": str(p), "n_rows": 25_000, "peptide_length": 8 + (i // 4)})

    alleles_10 = [f"HLA-A*02:{i:02d}" for i in range(1, 11)]
    specs = {
        s.wave_name: s
        for s in build_runplz_wave_specs(
            {
                "mhcflurry_gpu": ("mhcflurry",),
                "torch_pmhc_gpu": ("mhcprime", "pepsickle"),
                "proc_cpu": ("eramer",),
                "dtu_cpu": ("netmhcpan42-el",),
            },
            n_inputs=500_000,
            n_alleles=10,
            runplz_backend="modal",
            accept_noncommercial=True,
        )
    }

    # proc_cpu (shard_items=250k contexts) coalesces 20 x 25k shards into 2 payloads!
    proc_payloads = cloud_dag._build_wave_shard_payloads(
        specs["proc_cpu"],
        archive_root=tmp_path,
        storage_uri=str(tmp_path),
        alleles_by_predictor={"eramer": ()},
        default_alleles=(),
        context_shards=ctx_shards,
        species="human",
        resume=True,
        float_precision="float32",
        compact_ids=False,
        calibrate_ranks=False,
    )
    assert len(proc_payloads) == 2
    assert len(proc_payloads[0]["shard_contexts_paths"]) == 10
    # Verify worker loader reads coalesced shard_contexts_paths seamlessly
    loaded_df = cloud_dag._resolve_worker_contexts_df(proc_payloads[0])
    assert len(loaded_df) == 10
    incomplete = {**proc_payloads[0], "shard_contexts_paths": [
        ctx_shards[0]["path"], str(tmp_path / "absent.parquet"),
    ]}
    with pytest.raises(FileNotFoundError, match="absent.parquet"):
        cloud_dag._resolve_worker_contexts_df(incomplete, contexts_mount=tmp_path)

    # mhcflurry_gpu (shard_items=1M pairs, 10 alleles -> 100k ctx/shard) coalesces 20 -> 5 payloads!
    flurry_payloads = cloud_dag._build_wave_shard_payloads(
        specs["mhcflurry_gpu"],
        archive_root=tmp_path,
        storage_uri=str(tmp_path),
        alleles_by_predictor={"mhcflurry": alleles_10},
        default_alleles=alleles_10,
        context_shards=ctx_shards,
        species="human",
        resume=True,
        float_precision="float32",
        compact_ids=False,
        calibrate_ranks=False,
    )
    assert len(flurry_payloads) == 5

    # torch_pmhc_gpu with colocated pepsickle split across allele groups only runs pepsickle in allele group 0!
    torch_spec = cloud_dag.WaveExecutionSpec(
        wave_name="torch_pmhc_gpu",
        predictors=("mhcprime", "pepsickle"),
        base_image="python:3.12-slim",
        gpu="L4",
        memory_gb=24,
        cpu=4,
        pip_packages=(),
        env={},
        n_shards=4,
        max_concurrency=4,
        shard_unit="context_or_allele_batch",
        shard_items=500_000,
    )
    torch_payloads = cloud_dag._build_wave_shard_payloads(
        torch_spec,
        archive_root=tmp_path,
        storage_uri=str(tmp_path),
        alleles_by_predictor={"mhcprime": alleles_10},
        default_alleles=alleles_10,
        context_shards=ctx_shards[:2],  # 1 coalesced ctx group of 50k rows
        species="human",
        resume=True,
        float_precision="float32",
        compact_ids=False,
        calibrate_ranks=False,
    )
    assert len(torch_payloads) == 4
    pepsickle_shards = [p for p in torch_payloads if "pepsickle" in p["predictors"]]
    assert len(pepsickle_shards) == 1

    # CPU proc_cpu Pepsickle venv uses PyTorch CPU index; GPU torch_pmhc_gpu Pepsickle venv uses CUDA PyPI
    proc_pep = build_wave_container_spec("proc_cpu", ["pepsickle"], accept_noncommercial=True)
    gpu_pep = build_wave_container_spec("torch_pmhc_gpu", ["mhcprime", "pepsickle"], accept_noncommercial=True)
    assert any(PYTORCH_CPU_INDEX_URL in cmd and "pepsickle_python" in cmd for cmd in proc_pep["setup_commands"])
    assert not any(PYTORCH_CPU_INDEX_URL in cmd for cmd in gpu_pep["setup_commands"])

    # Cloud plan colocates pepsickle on GPU by default; local and explicit False keep proc_cpu
    local_plan = plan_proteome_run(
        sequences={"P1": "AAAAASIINFEKLACCCCC"},
        alleles=["HLA-A*02:01"],
        predictors=["mhcprime", "pepsickle"],
        lengths=(9,),
        translation_model="none",
        backend="local",
    )
    assert "proc_cpu" in local_plan.waves and "pepsickle" in local_plan.waves["proc_cpu"]

    # Exercise the real planner without requiring cloud credentials or the cloud extra.
    monkeypatch.setattr(
        "topiary.proteome.planning._try_import_runplz",
        lambda: SimpleNamespace(resolve_backend=lambda name: name),
    )
    cloud_plan = plan_proteome_run(
        sequences={"P1": "AAAAASIINFEKLACCCCC"},
        alleles=["HLA-A*02:01"],
        predictors=["mhcprime", "pepsickle"],
        lengths=(9,),
        translation_model="none",
        backend="modal",
    )
    assert "proc_cpu" not in cloud_plan.waves
    assert "pepsickle" in cloud_plan.waves["torch_pmhc_gpu"]

    cloud_opt_out = plan_proteome_run(
        sequences={"P1": "AAAAASIINFEKLACCCCC"},
        alleles=["HLA-A*02:01"],
        predictors=["mhcprime", "pepsickle"],
        lengths=(9,),
        translation_model="none",
        backend="modal",
        colocate_pepsickle_on_gpu=False,
    )
    assert "proc_cpu" in cloud_opt_out.waves and "pepsickle" in cloud_opt_out.waves["proc_cpu"]


def test_batched_mhcflurry_preserves_processing_and_derives_haplotypes_without_gpu_1050(tmp_path, monkeypatch):
    """Batched MHCflurry broadcasts allele-less antigen_processing to all alleles and derives haplotypes from pmhc/ with 0 GPU waves (#1050)."""
    import sys
    from topiary.proteome import (
        ProteomeArchive,
        cloud_dag,
        derive_haplotype_from_per_allele,
        is_decomposable_haplotype_predictor,
        run_haplotype_predictor_local,
        run_predictor_local,
    )
    from topiary.proteome.archive import pmhc_allele_parquet_path, write_parquet_atomic

    assert is_decomposable_haplotype_predictor("mhcflurry") is True
    assert is_decomposable_haplotype_predictor("mhcflurry-no-flank") is True
    assert is_decomposable_haplotype_predictor("mhcflurry-flank5") is True
    assert is_decomposable_haplotype_predictor("class1-presentation") is False

    # 1. Batched shared_predictor emits allele="" antigen_processing once per peptide -> preserved on ALL 3 alleles
    class _BatchedMHCflurryStub:
        def __init__(self, alleles):
            self.alleles = list(alleles)
            self.presentation_allele_mode = "per_allele"
            self.calls: list[tuple[str, ...]] = []

        def for_genotype(self, alleles):
            view = _BatchedMHCflurryStub(alleles)
            view.calls = self.calls
            return view

        def predict(self, peptides, n_flanks=None, c_flanks=None):
            self.calls.append(tuple(self.alleles))
            out = []
            for pep in peptides:
                preds = []
                for al in self.alleles:
                    # Tied presentation score between A*02:01 and B*07:02 for GILGFVFTL to test genotype tie-breaking!
                    if pep == "SIINFEKLA":
                        sc = {"HLA-A*01:01": 0.20, "HLA-A*02:01": 0.90, "HLA-B*07:02": 0.50}[al]
                    else:
                        sc = {"HLA-A*01:01": 0.10, "HLA-A*02:01": 0.80, "HLA-B*07:02": 0.80}[al]
                    pr = round((1.0 - sc) * 10.0, 3)
                    preds.append(_fake_mhc_pred(pep, al, "pMHC_presentation", sc, pr))
                    preds.append(_fake_mhc_pred(pep, al, "pMHC_affinity", 100.0, 1.0, value=100.0))
                # Matches real mhctools.MHCflurry: allele-less Kind.antigen_processing emitted ONCE per peptide
                preds.append(_fake_mhc_pred(pep, "", "antigen_processing", 0.77, float("nan")))
                out.append(SimpleNamespace(peptide=pep, preds=preds))
            return out

    ctx_df = pd.DataFrame({
        "peptide": ["SIINFEKLA", "GILGFVFTL"],
        "n_flank": ["AAAAA", "BBBBB"],
        "c_flank": ["CCCCC", "DDDDD"],
    })
    alleles = ["HLA-A*01:01", "HLA-A*02:01", "HLA-B*07:02"]
    stub = _BatchedMHCflurryStub(alleles)
    arch_dir = tmp_path / "batched_arch"
    arch_dir.mkdir()
    cap = resolve_predictor_capability("mhcflurry")

    _, stats = run_predictor_local(
        cap,
        ctx_df,
        alleles,
        archive_dir=arch_dir,
        live_predictor=stub,
        calibrate_ranks=False,
        return_frame=False,
    )
    # 1 batched call for all 3 alleles (NOT 3 single-allele calls!)
    assert len(stub.calls) == 1
    assert set(stub.calls[0]) == set(alleles)
    assert stats["alleles_scored"] == 3

    arch = ProteomeArchive(arch_dir)
    for al in alleles:
        df_al = arch.pmhc("mhcflurry", alleles=[al])
        assert len(df_al) == 2
        assert np.allclose(df_al["mhcflurry_proc"].to_numpy(), 0.77, atol=1e-5)

    # 2. derive_haplotype_from_per_allele & run_haplotype_predictor_local derive exact max + tie-breaking with 0 model loads
    inst_calls: list[tuple[str, ...]] = []

    def _forbid_instantiate(*_a, **_kw):
        inst_calls.append(("called",))
        raise AssertionError("Should not instantiate MHCflurry when pmhc/ covers all alleles")

    monkeypatch.setattr("topiary.proteome.local_execution.instantiate_mhctools_predictor", _forbid_instantiate)
    hstats = run_haplotype_predictor_local(
        cap,
        ctx_df,
        {
            "S_A02_first": ["HLA-A*02:01", "HLA-B*07:02"],
            "S_B07_first": ["HLA-B*07:02", "HLA-A*02:01"],  # same genotype reversed -> tie breaks by genotype order
        },
        archive_dir=arch_dir,
        resume=False,
    )
    assert inst_calls == []
    assert hstats["derived_from_per_allele"] is True

    hap_a = arch.haplotype("mhcflurry", samples=["S_A02_first"]).set_index("peptide")
    assert hap_a.loc["SIINFEKLA", "best_allele"] == "HLA-A*02:01"
    assert float(hap_a.loc["SIINFEKLA", "mhcflurry_haplotype_pres"]) == pytest.approx(0.90, abs=1e-4)
    assert hap_a.loc["GILGFVFTL", "best_allele"] == "HLA-A*02:01"

    hap_reversed = arch.haplotype("mhcflurry", samples=["S_B07_first"]).set_index("peptide")
    assert hap_reversed.loc["GILGFVFTL", "best_allele"] == "HLA-B*07:02"

    # Cross-archive derivation should make the same choice.
    direct_dir = tmp_path / "direct_tie"
    direct_dir.mkdir()
    res_direct = derive_haplotype_from_per_allele(
        direct_dir,
        "mhcflurry",
        {"S_B07_first": ["HLA-B*07:02", "HLA-A*02:01"]},
        contexts_df=ctx_df,
        reuse_archives=[arch_dir],
    )
    assert res_direct["derived_from_per_allele"] is True
    hap_b = ProteomeArchive(direct_dir).haplotype("mhcflurry", samples=["S_B07_first"]).set_index("peptide")
    assert hap_b.loc["SIINFEKLA", "best_allele"] == "HLA-A*02:01"
    assert hap_b.loc["GILGFVFTL", "best_allele"] == "HLA-B*07:02"  # tie won by first genotype allele!

    partial_dir = tmp_path / "partial"
    partial_path = pmhc_allele_parquet_path(partial_dir, "mhcflurry", alleles[1])
    write_parquet_atomic(arch.pmhc("mhcflurry", alleles=[alleles[1]]).iloc[:1], partial_path)
    result = derive_haplotype_from_per_allele(
        partial_dir, "mhcflurry", {"incomplete": alleles}, reuse_archives=[arch_dir],
    )
    assert result["missing_samples"] == ["incomplete"]
    assert not (partial_dir / "haplotype" / "mhcflurry" / "incomplete.parquet").exists()

    # 3. Cloud dispatch_runplz_dag skips remote Stage 3b GPU wave when Stage 2 wrote complete pmhc/mhcflurry/
    hap_wave_invoked = {"count": 0}

    def _fake_register(_app, _runplz, _worker_fn, *, spec, stage_name, **_kw):
        def _fake_map(payloads, **_k):
            if stage_name == "stage3b_haplotype":
                hap_wave_invoked["count"] += 1
            outcomes = []
            for p in payloads:
                shard_out = Path(p["shard_output_dir"])
                if stage_name == "stage2_mhcflurry_gpu":
                    for al, sc in (("HLA-A*02:01", 0.90), ("HLA-B*07:02", 0.50)):
                        write_parquet_atomic(
                            pd.DataFrame({
                                "peptide": ["SIINFEKLA", "GILGFVFTL"],
                                "n_flank": ["AAAAA", "BBBBB"],
                                "c_flank": ["CCCCC", "DDDDD"],
                                "allele": [al, al],
                                "mhcflurry_pres": [sc, 0.70],
                                "mhcflurry_pres_pr": [1.0, 2.0],
                            }),
                            pmhc_allele_parquet_path(shard_out, "mhcflurry", al),
                        )
                outcomes.append(
                    SimpleNamespace(
                        ok=True,
                        value={"wave_name": p["wave_name"], "shard_index": 0, "predictors": {}},
                        outputs_dir=shard_out,
                        attempts=1,
                        error=None,
                    )
                )
            return outcomes

        return SimpleNamespace(map=_fake_map)

    class _FakeApp:
        def __init__(self, **_kw):
            pass

        def bind(self, *_a, **_kw):
            return self

    monkeypatch.setitem(sys.modules, "runplz", SimpleNamespace(App=_FakeApp))
    monkeypatch.setattr(cloud_dag, "_register_runplz_function", _fake_register)

    cloud_dir = tmp_path / "cloud_derived_hap"
    wave_specs = build_runplz_wave_specs({"mhcflurry_gpu": ("mhcflurry",)}, n_inputs=2, n_alleles=2, runplz_backend="gcp")
    dag_res = cloud_dag.dispatch_runplz_dag(
        wave_specs,
        runplz_backend="gcp",
        archive_dir=cloud_dir,
        contexts_df=ctx_df,
        alleles=["HLA-A*02:01", "HLA-B*07:02"],
        sample_allele_sets={"TC-797": ["HLA-A*02:01", "HLA-B*07:02"]},
        haplotype_predictors=["mhcflurry"],
        calibrate_ranks=False,
    )
    assert hap_wave_invoked["count"] == 0
    assert dag_res["stage3b_haplotype"]["mhcflurry"]["derived_from_per_allele"] is True
    assert dag_res["stage3b_haplotype"]["mhcflurry"]["shards"] == 0
    derived_hap = ProteomeArchive(cloud_dir).haplotype("mhcflurry", samples=["TC-797"])
    assert len(derived_hap) == 2
    assert derived_hap.loc[derived_hap["peptide"] == "SIINFEKLA", "best_allele"].iloc[0] == "HLA-A*02:01"

    # 4. Non-derived haplotype inference with 2 samples instantiates model ONCE (no double probe instantiation!)
    missing_dir = tmp_path / "missing_pmhc_hap"
    missing_dir.mkdir()
    probe_count = {"n": 0}

    def _counting_instantiate(cap_arg, alleles, **kw):
        probe_count["n"] += 1
        inst = _BatchedMHCflurryStub(alleles)
        inst.presentation_allele_mode = kw.get("presentation_allele_mode", "per_allele")
        return inst

    monkeypatch.setattr("topiary.proteome.local_execution.instantiate_mhctools_predictor", _counting_instantiate)
    run_haplotype_predictor_local(
        cap,
        ctx_df,
        {"S1": ["HLA-A*02:01"], "S2": ["HLA-B*07:02"]},
        archive_dir=missing_dir,
        resume=False,
    )
    assert probe_count["n"] == 1


@pytest.mark.parametrize("name", ["human-tapsmm", "merops"])
def test_ensembl115_flank_audit_survives_remote_compaction_and_resume(tmp_path, name):
    from topiary.proteome.archive import ProteomeArchive, flank_exclusions_path
    from topiary.proteome.cloud_dag import _compact_work_shards_into_archive
    from topiary.proteome.local_execution import is_predictor_complete_in_archive, run_predictor_local

    # Consecutive contexts from the human Ensembl 115 checkpoint in #1058.
    contexts = pd.read_csv(Path(__file__).parent / "data" / "ensembl115_flanks.tsv", sep="\t")
    cap = resolve_predictor_capability(name)
    scored, stats = run_predictor_local(cap, contexts, [], archive_dir=tmp_path / "local")
    assert stats["n_skipped_unsupported_flank"] == 4
    assert set(scored.n_flank) == {"HLAS", "AAAA"}
    assert scored.notna().all().all()

    parts = []
    for i, group in enumerate((contexts.iloc[1:5], contexts.iloc[[0, 5, 6]])):
        source = tmp_path / f"shard-{i}.parquet"
        group.to_parquet(source, index=False)
        parts.append(tmp_path / f"out-{i}")
        _run_remote_wave_worker(dict(
            wave_name="proc_cpu", shard_index=i, predictors=[name], archive_dir=str(tmp_path),
            shard_contexts_path=str(source), shard_output_dir=str(parts[-1]), alleles=[],
        ))
    assert ProteomeArchive(parts[0]).processing(name).empty
    _compact_work_shards_into_archive(tmp_path, [*parts, parts[0]])
    archive = ProteomeArchive(tmp_path)
    pd.testing.assert_frame_equal(archive.processing(name), ProteomeArchive(tmp_path / "local").processing(name))
    excluded = archive.flank_exclusions(name)
    assert excluded.context_id.tolist() == [854, 855, 856, 857]
    assert set(excluded.reason) == {"unsupported_n_flank"}
    assert is_predictor_complete_in_archive(tmp_path, cap, contexts, []) == (True, len(scored))
    flank_exclusions_path(tmp_path, name).unlink()
    assert not is_predictor_complete_in_archive(tmp_path, cap, contexts, [])[0]
    _, resumed = run_predictor_local(cap, contexts, [], archive_dir=tmp_path)
    assert resumed["n_scored"] == 0 and resumed["n_reused"] == len(scored)
    pd.testing.assert_frame_equal(archive.flank_exclusions(name), excluded)


def test_requested_screen_mask_must_be_available(tmp_path):
    from topiary.proteome.cloud_dag import _resolve_worker_per_allele_passing

    path = tmp_path / "mask.json"
    payload = {"per_allele_passing_path": str(path)}
    assert _resolve_worker_per_allele_passing({}) is None
    with pytest.raises(FileNotFoundError, match="mask"):
        _resolve_worker_per_allele_passing(payload)
    path.write_text('{"HLA-A*02:01": "SLLQHLIGL"}')
    with pytest.raises(ValueError, match="mask"):
        _resolve_worker_per_allele_passing(payload)
