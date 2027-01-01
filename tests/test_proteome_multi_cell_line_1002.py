"""Tests for #1002: multi-cell-line expression, bulk proteomics, cloud haplotype waves, and engineered lines."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import topiary
from topiary.proteome import (
    ProteomeArchive,
    build_runplz_wave_specs,
    describe_cell_line,
    dispatch_runplz_dag,
    load_cell_line_bulk_proteomics,
    load_cell_line_expression,
    load_cell_line_multi_omic_expression,
    materialize_sample_table,
    predict_proteome,
    resolve_cell_line_profile,
    resolve_predictor_capability,
    sample_expression_parquet_path,
)
from topiary.proteome.archive import haplotype_sample_parquet_path, write_parquet_atomic


def _fake_mhc_pred(peptide: str, allele: str, kind: str, score: float, pr: float):
    return SimpleNamespace(
        peptide=peptide,
        allele=allele,
        kind=kind,
        score=score,
        value=score,
        percentile_rank=pr,
    )


class _FakeHaplotypePredictor:
    """Fake haplotype-capable MHCflurry-style predictor recording per-allele & haplotype calls."""

    name = "mhcflurry"
    uses_flanking_sequences = True
    is_allele_dependent = True
    supports_haplotype_mode = True
    max_haplotype_alleles = 6

    def __init__(self):
        self.haplotype_calls: list[tuple[str, ...]] = []

    def predict_peptides(
        self,
        peptides,
        *,
        alleles=None,
        n_flanks=None,
        c_flanks=None,
        presentation_allele_mode=None,
    ):
        als = tuple(alleles or ("HLA-A*02:01",))
        if presentation_allele_mode == "haplotype":
            self.haplotype_calls.append(als)
            return [
                SimpleNamespace(
                    peptide=pep,
                    preds=[
                        _fake_mhc_pred(pep, als[0], "pMHC_presentation", 0.91, 0.25),
                    ],
                )
                for pep in peptides
            ]
        return [
            SimpleNamespace(
                peptide=pep,
                preds=[
                    _fake_mhc_pred(pep, al, "pMHC_presentation", 0.85, 0.5)
                    for al in als
                ],
            )
            for pep in peptides
        ]


def test_resolve_low_endogenous_null_and_engineered_cell_lines():
    """C1R, K562, 721.221, Expi293F, and <host>.<allele> constructs resolve cleanly via hitlist (#1002)."""
    pytest.importorskip("hitlist")

    # C1R resolves with low_endogenous_class_i=True by default, and rejects when opted out
    c1r = resolve_cell_line_profile("C1R")
    assert c1r.name == "C1R"
    assert c1r.low_endogenous_class_i is True
    assert "HLA-B*35:03" in c1r.class1_alleles
    assert len(c1r.class2_alleles) >= 3
    with pytest.raises(ValueError, match="Unknown public cell line"):
        resolve_cell_line_profile("C1R", allow_low_endogenous=False)

    # K562 (MHC Class I & II null host) and 721.221 (Class I null, endogenous Class II)
    k562 = resolve_cell_line_profile("K562")
    assert k562.name == "K562"
    assert k562.mhc_null_class_i is True
    assert k562.alleles == ()
    assert resolve_cell_line_profile("K-562").name == "K562"

    b721 = resolve_cell_line_profile("721.221")
    assert b721.name == "721.221"
    assert b721.mhc_null_class_i is True
    assert b721.class1_alleles == ()
    assert len(b721.class2_alleles) >= 1

    # Expi293F resolves cleanly (its own entry in hitlist>=2.250 or aliased to HEK293T earlier)
    expi = resolve_cell_line_profile("Expi293F")
    assert expi.name in ("Expi293F", "HEK293T")
    assert "HLA-A*03:01" in expi.class1_alleles

    # Engineered mono-allelic <host>.<allele> constructs (including dotted 721.221)
    c1r_a02 = resolve_cell_line_profile("C1R.A*02:01")
    assert c1r_a02.alleles == ("HLA-A*02:01",)
    assert c1r_a02.engineered_host == "C1R"
    assert c1r_a02.transfected_alleles == ("HLA-A*02:01",)
    assert c1r_a02.kind == "engineered_cell_line"
    assert c1r_a02.low_endogenous_class_i is True

    k562_b07 = resolve_cell_line_profile("K562.B*07:02")
    assert k562_b07.alleles == ("HLA-B*07:02",)
    assert k562_b07.engineered_host == "K562"
    assert k562_b07.mhc_null_class_i is True

    b721_a02 = resolve_cell_line_profile("721.221.A*02:01")
    assert b721_a02.alleles == ("HLA-A*02:01",)
    assert b721_a02.engineered_host == "721.221"
    assert b721_a02.mhc_null_class_i is True

    # describe_cell_line preserves engineered metadata
    desc = describe_cell_line("C1R.A*02:01")
    assert desc.engineered_host == "C1R"
    assert desc.alleles == ("HLA-A*02:01",)


def test_load_cell_line_expression_strict_granularity_and_bulk_proteomics(monkeypatch):
    """load_cell_line_expression strictly separates gene vs transcript rows and bulk proteomics stays NaN-safe (#1002)."""
    mixed_df = pd.DataFrame([
        {"gene_id": "ENSG000001", "transcript_id": "", "granularity": "gene", "tpm": 100.0},
        {"gene_id": "ENSG000001", "transcript_id": "ENST000001", "granularity": "transcript", "tpm": 10.0},
        {"gene_id": "ENSG000001", "transcript_id": "ENST000002", "granularity": "transcript", "tpm": 20.0},
        {"gene_id": "ENSG000001", "transcript_id": "ENST000003", "granularity": "transcript", "tpm": 70.0},
    ])
    recorded_granularities: list[str | None] = []

    class _FakeLineExpr:
        @staticmethod
        def resolve_sample_expression_anchor(name: str):
            return SimpleNamespace(
                expression_match_tier=1,
                expression_key=name,
                expression_backend="depmap",
            )

        @staticmethod
        def load_line_expression(*, line_key, granularity=None, columns=None):
            recorded_granularities.append(granularity)
            # Intentionally return mixed rows even if granularity is passed to verify double defense
            return mixed_df.assign(line_key=line_key[0])

    monkeypatch.setattr("topiary.proteome.alleles._try_import_hitlist_line_expression", lambda: _FakeLineExpr)

    # Gene granularity MUST return 100.0 (NOT median([100, 10, 20, 70]) == 45.0!)
    gene_map, gene_meta = load_cell_line_expression("HeLa", granularity="gene")
    assert gene_map == {"ENSG000001": 100.0}
    assert gene_meta["granularity"] == "gene"
    assert recorded_granularities[-1] == "gene"

    # Transcript granularity returns exact isoform TPMs
    tx_map, tx_meta = load_cell_line_expression("HeLa", granularity="transcript")
    assert tx_map == {"ENST000001": 10.0, "ENST000002": 20.0, "ENST000003": 70.0}
    assert tx_meta["granularity"] == "transcript"
    assert recorded_granularities[-1] == "transcript"

    # Engineered construct C1R.A*02:01 inherits C1R host expression
    c1r_gene, c1r_meta = load_cell_line_expression("C1R.A*02:01", granularity="gene")
    assert c1r_gene == {"ENSG000001": 100.0}
    assert c1r_meta["expression_host"] == "C1R"

    with pytest.raises(ValueError, match="granularity"):
        load_cell_line_expression("HeLa", granularity="invalid")  # type: ignore[arg-type]

    # Bulk proteomics loader aggregates cross-source abundance_percentile cleanly
    class _FakeBulkProt:
        @staticmethod
        def is_bulk_proteomics_built() -> bool:
            return True

        @staticmethod
        def load_bulk_proteomics(*, cell_line: str, source=None):
            return pd.DataFrame([
                {"gene_symbol": "PRAME", "abundance_percentile": 0.92, "source": "CCLE_Nusinow_2020"},
                {"gene_symbol": "PRAME", "abundance_percentile": 0.88, "source": "Bekker-Jensen_2017"},
                {"gene_symbol": "ACTB", "abundance_percentile": 0.99, "source": "CCLE_Nusinow_2020"},
            ])

    monkeypatch.setattr("topiary.proteome.alleles._try_import_hitlist_bulk_proteomics", lambda: _FakeBulkProt)
    prot_df, prot_meta = load_cell_line_bulk_proteomics("HeLa")
    assert prot_df is not None
    assert prot_meta["source"] == "hitlist.bulk_proteomics"
    by_sym = dict(zip(prot_df["gene_symbol"], prot_df["protein_abundance"], strict=True))
    assert np.isclose(by_sym["PRAME"], 0.90, atol=1e-5)
    assert np.isclose(by_sym["ACTB"], 0.99, atol=1e-5)

    bundle = load_cell_line_multi_omic_expression("HeLa")
    assert bundle["gene_tpm"] == {"ENSG000001": 100.0}
    assert bundle["transcript_tpm"] == {"ENST000001": 10.0, "ENST000002": 20.0, "ENST000003": 70.0}
    assert bundle["bulk_proteomics"] is not None


def test_multi_cell_line_sample_expression_parquet_and_per_sample_materialization(tmp_path, monkeypatch):
    """Multi-cell-line runs persist sample_expression.parquet and materialize per-sample gene/peptide_tpm/synthesis/proteomics (#1002)."""
    pytest.importorskip("hitlist")

    def _fake_multi_omic(line_name: str):
        if line_name == "HeLa":
            return {
                "cell_line": "HeLa",
                "gene_tpm": {"ENSG_PRAME": 80.0, "ENSG_CTRL": 5.0},
                "gene_meta": {"source": "hitlist.line_expression", "granularity": "gene", "n_genes": 2, "provenance": "cell_line_reference"},
                "transcript_tpm": {"ENST_PRAME_1": 50.0, "ENST_PRAME_2": 30.0, "ENST_CTRL_1": 5.0},
                "transcript_meta": {"source": "hitlist.line_expression", "granularity": "transcript", "n_transcripts": 3, "provenance": "cell_line_reference"},
                "bulk_proteomics": pd.DataFrame([
                    {"gene_id": "ENSG_PRAME", "gene_symbol": "PRAME", "protein_abundance": np.float32(0.95), "protein_abundance_percentile": np.float32(0.95), "source": "CCLE_Nusinow_2020"},
                ]),
                "bulk_proteomics_meta": {"source": "hitlist.bulk_proteomics", "n_proteins": 1, "provenance": "cell_line_bulk_proteomics"},
            }
        return {
            "cell_line": line_name,
            "gene_tpm": {"ENSG_PRAME": 2.0, "ENSG_CTRL": 40.0},
            "gene_meta": {"source": "hitlist.line_expression", "granularity": "gene", "n_genes": 2, "provenance": "cell_line_reference"},
            "transcript_tpm": {"ENST_PRAME_1": 2.0, "ENST_PRAME_2": 0.0, "ENST_CTRL_1": 40.0},
            "transcript_meta": {"source": "hitlist.line_expression", "granularity": "transcript", "n_transcripts": 3, "provenance": "cell_line_reference"},
            "bulk_proteomics": pd.DataFrame([
                {"gene_id": "ENSG_CTRL", "gene_symbol": "CTRL", "protein_abundance": np.float32(0.80), "protein_abundance_percentile": np.float32(0.80), "source": "Bekker-Jensen_2017"},
            ]),
            "bulk_proteomics_meta": {"source": "hitlist.bulk_proteomics", "n_proteins": 1, "provenance": "cell_line_bulk_proteomics"},
        }

    monkeypatch.setattr(
        "topiary.proteome.pipeline.load_cell_line_multi_omic_expression_batch",
        lambda names: {name: _fake_multi_omic(name) for name in names},
    )

    # Two isoforms of PRAME share SIINFEKLA -> HeLa peptide_tpm = 50 + 30 = 80, JY peptide_tpm = 2 + 0 = 2
    tx_meta = pd.DataFrame([
        {"protein_id": "P_PRAME_1", "transcript_id": "ENST_PRAME_1", "gene_id": "ENSG_PRAME", "gene_symbol": "PRAME", "biotype": "protein_coding"},
        {"protein_id": "P_PRAME_2", "transcript_id": "ENST_PRAME_2", "gene_id": "ENSG_PRAME", "gene_symbol": "PRAME", "biotype": "protein_coding"},
        {"protein_id": "P_CTRL_1", "transcript_id": "ENST_CTRL_1", "gene_id": "ENSG_CTRL", "gene_symbol": "CTRL", "biotype": "protein_coding"},
    ])
    sequences = {
        "P_PRAME_1": "AAAAASIINFEKLACCCCC",
        "P_PRAME_2": "AAAAASIINFEKLACCCCC",
        "P_CTRL_1": "DDDDDGILGFVFTLEEEEE",
    }
    tx_translation = pd.DataFrame([
        {"transcript_id": "ENST_PRAME_1", "ln_translation_efficiency_residual": float(np.log(2.0))},
        {"transcript_id": "ENST_PRAME_2", "ln_translation_efficiency_residual": float(np.log(1.0))},
        {"transcript_id": "ENST_CTRL_1", "ln_translation_efficiency_residual": float(np.log(0.5))},
    ])

    pred = _FakeHaplotypePredictor()
    pred.proteome_capability = resolve_predictor_capability("mhcflurry")

    out_dir = tmp_path / "multi_cell_archive"
    archive = predict_proteome(
        output_dir=out_dir,
        species="human",
        sequences=sequences,
        transcript_metadata=tx_meta,
        cell_lines=["HeLa", "JY"],
        predictors=[pred],
        lengths=(9,),
        translation_model="table",
        transcript_translation=tx_translation,
        translation_units="ln_compositional_regression_residual",
        backend="local",
    )

    se_path = sample_expression_parquet_path(out_dir)
    assert se_path.is_file()
    se_df = archive.sample_expression()
    assert se_df is not None
    assert set(se_df["sample_name"].unique()) == {"HeLa", "JY"}
    assert set(se_df["granularity"].unique()) == {"gene", "transcript", "protein"}

    # Materialize HeLa vs JY views without re-running predictors
    hela_df = archive.cell_line("HeLa")
    jy_df = archive.cell_line("JY")

    hela_prame = hela_df.loc[hela_df["peptide"] == "SIINFEKLA"].iloc[0]
    jy_prame = jy_df.loc[jy_df["peptide"] == "SIINFEKLA"].iloc[0]
    hela_ctrl = hela_df.loc[hela_df["peptide"] == "GILGFVFTL"].iloc[0]
    jy_ctrl = jy_df.loc[jy_df["peptide"] == "GILGFVFTL"].iloc[0]

    assert np.isclose(hela_prame["gene_tpm"], 80.0)
    assert np.isclose(hela_prame["peptide_tpm"], 80.0)
    # 50 * 2.0 + 30 * 1.0 = 130.0
    assert np.isclose(hela_prame["relative_protein_synthesis_rate"], 130.0, rtol=1e-4)
    assert np.isclose(hela_prame["protein_abundance"], 0.95, atol=1e-4)
    # Unmeasured bulk proteomics protein MUST stay NaN (never 0.0!)
    assert pd.isna(hela_ctrl["protein_abundance"])

    assert np.isclose(jy_prame["gene_tpm"], 2.0)
    assert np.isclose(jy_prame["peptide_tpm"], 2.0)
    assert np.isclose(jy_prame["relative_protein_synthesis_rate"], 4.0, rtol=1e-4)
    assert pd.isna(jy_prame["protein_abundance"])
    assert np.isclose(jy_ctrl["protein_abundance"], 0.80, atol=1e-4)
    assert np.isclose(jy_ctrl["relative_protein_synthesis_rate"], 20.0, rtol=1e-4)


def test_cloud_stage3b_haplotype_wave_deduplicates_genotypes_and_runs_via_bootstrap(tmp_path, monkeypatch):
    """Cloud Stage 3b dispatches haplotype waves over unique canonical allele_sets and clones duplicate genotypes (#1002)."""
    pytest.importorskip("runplz")
    from runplz import bootstrap as runplz_bootstrap
    from topiary.proteome import cloud_worker

    # 1. End-to-end real runplz.bootstrap.main() invocation of run_haplotype_shard
    ctx_dir = tmp_path / "hap_ctx"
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

    fake_pred = _FakeHaplotypePredictor()
    monkeypatch.setattr(
        "topiary.proteome.local_execution.instantiate_mhctools_predictor",
        lambda cap, **kw: fake_pred,
    )
    runplz_out = tmp_path / "hap_boot_out"
    runplz_out.mkdir()
    hap_payload = {
        "wave_name": "haplotype",
        "shard_index": 0,
        "predictors": ["mhcflurry"],
        "archive_dir": str(tmp_path / "unused_arch"),
        "shard_output_dir": str(tmp_path / "unused_shard"),
        "shard_contexts_path": str(ctx_path),
        "sample_allele_sets": {"SampleA": ["HLA-A*02:01", "HLA-B*07:02"]},
        "species": "human",
        "resume": False,
        "float_precision": "float32",
    }
    monkeypatch.setenv("RUNPLZ_SCRIPT", str(Path(cloud_worker.__file__).resolve()))
    monkeypatch.setenv("RUNPLZ_FUNCTION", "run_haplotype_shard")
    monkeypatch.setenv("RUNPLZ_OUT", str(runplz_out))
    monkeypatch.setenv("RUNPLZ_ARGS", json.dumps([hap_payload]))
    monkeypatch.setenv("RUNPLZ_KWARGS", "{}")
    monkeypatch.delenv("RUNPLZ_VOLUMES", raising=False)
    monkeypatch.delenv("RUNPLZ_OUTPUTS", raising=False)
    monkeypatch.delenv("RUNPLZ_ACCELERATOR_RUNTIME", raising=False)

    runplz_bootstrap.main()
    out_hap_pq = runplz_out / "haplotype" / "mhcflurry" / "SampleA.parquet"
    assert out_hap_pq.is_file()
    hap_df = pd.read_parquet(out_hap_pq)
    assert set(hap_df["peptide"]) == {"SIINFEKLA", "GILGFVFTL"}
    assert set(hap_df["sample_name"]) == {"SampleA"}

    # 2. Verify canonical allele_set deduplication in dispatch_runplz_dag Stage 3b
    recorded_hap_payloads: list[dict[str, object]] = []

    def _local_exec_wave(decorated_fn, payloads, *, max_concurrency, detach=False):
        succ = []
        for p in payloads:
            if p.get("wave_name") == "haplotype":
                recorded_hap_payloads.append(p)
                shard_out = Path(str(p["shard_output_dir"]))
                shard_out.mkdir(parents=True, exist_ok=True)
                for sname, als in p["sample_allele_sets"].items():
                    df = pd.DataFrame({
                        "peptide": ["SIINFEKLA"],
                        "n_flank": ["AAAAA"],
                        "c_flank": ["CCCCC"],
                        "sample_name": [sname],
                        "allele_set": [",".join(sorted(als))],
                        "best_allele": [als[0]],
                        "mhcflurry_haplotype_pres": [0.92],
                        "mhcflurry_haplotype_pres_pr": [0.2],
                    })
                    write_parquet_atomic(df, haplotype_sample_parquet_path(shard_out, "mhcflurry", sname))
                succ.append({
                    "wave_name": "haplotype",
                    "shard_index": p["shard_index"],
                    "predictors": {"mhcflurry": {"samples_scored": len(p["sample_allele_sets"]), "n_scored": len(p["sample_allele_sets"])}},
                })
            else:
                succ.append({"wave_name": p["wave_name"], "shard_index": p["shard_index"], "predictors": {}})
        return succ, []

    monkeypatch.setattr("topiary.proteome.cloud_dag._execute_decorated_wave", _local_exec_wave)

    arch_dir = tmp_path / "cloud_hap_arch"
    arch_dir.mkdir()
    write_parquet_atomic(ctx_df, arch_dir / "contexts.parquet")
    wave_specs = build_runplz_wave_specs({"mhcflurry_gpu": ("mhcflurry",)}, n_inputs=2, n_alleles=2, runplz_backend="gcp")
    res = dispatch_runplz_dag(
        wave_specs,
        runplz_backend="gcp",
        archive_dir=arch_dir,
        contexts_df=ctx_df,
        alleles=["HLA-A*02:01", "HLA-B*07:02", "HLA-A*01:01"],
        sample_allele_sets={
            "S1": ["HLA-A*02:01", "HLA-B*07:02"],
            "S2": ["HLA-B*07:02", "HLA-A*02:01"],  # identical genotype in different order!
            "S3": ["HLA-A*01:01"],
        },
        haplotype_predictors=["mhcflurry"],
        backend_options={"project": "demo-proj", "zone": "us-east1-b", "dry_run": True},
        calibrate_ranks=False,
    )
    assert len(recorded_hap_payloads) == 1
    # S2 was deduplicated before cloud dispatch, leaving strictly 2 unique genotypes
    assert set(recorded_hap_payloads[0]["sample_allele_sets"].keys()) == {"S1", "S3"}
    assert res["stage3b_haplotype"]["mhcflurry"]["unique_genotypes"] == 2
    assert res["stage3b_haplotype"]["mhcflurry"]["deduplicated_samples"] == 1
    # After Stage 3 compaction, S2's haplotype file exists with sample_name='S2'
    arch = ProteomeArchive(arch_dir)
    s2_df = arch.haplotype("mhcflurry", samples=["S2"])
    assert not s2_df.empty
    assert s2_df["sample_name"].tolist() == ["S2"]
    assert not arch.haplotype("mhcflurry", samples=["S1"]).empty
    assert not arch.haplotype("mhcflurry", samples=["S3"]).empty


def test_public_exports_for_667():
    """New 6.67.0 public helpers are exported from topiary and topiary.proteome."""
    assert callable(topiary.load_cell_line_bulk_proteomics)
    assert callable(topiary.load_cell_line_multi_omic_expression)
    assert callable(topiary.sample_expression_parquet_path)
    assert materialize_sample_table is topiary.materialize_sample_table

    # Container waves requiring git also include ca-certificates for slim Debian images
    spec = topiary.build_wave_container_spec(
        "torch_pmhc_gpu",
        ["bigmhc-el", "caphla-el"],
        accept_noncommercial=True,
    )
    if "git" in spec["system_packages"]:
        assert "ca-certificates" in spec["system_packages"]


def test_predict_proteome_cli_accepts_comma_separated_predictors(tmp_path, capsys):
    """CLI --predictors splits comma-separated predictor names cleanly."""
    from topiary.cli.script import main as topiary_cli_main

    fasta = tmp_path / "mini.fa"
    fasta.write_text(">P1\nAAAAASIINFEKLACCCCC\n")
    rc = topiary_cli_main([
        "predict-proteome",
        "--proteome-fasta",
        str(fasta),
        "--alleles",
        "HLA-A*02:01",
        "--predictors",
        "mhcflurry,mhcflurry-flank5,mhcflurry-no-flank",
        "--lengths",
        "9",
        "--translation-model",
        "none",
        "--output-dir",
        str(tmp_path / "out"),
        "--dry-run-json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    names = [c["name"] for c in payload["predictors"]]
    assert names == ["mhcflurry", "mhcflurry-flank5", "mhcflurry-no-flank"]
