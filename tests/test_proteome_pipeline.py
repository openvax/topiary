"""Offline end-to-end tests for topiary.proteome and topiary predict-proteome (#956)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from topiary import (
    GLOBAL100_CLASS1_ALLELES,
    IEDB27_CLASS2_ALLELES,
    LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
    LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN,
    MODEL_PRESETS,
    PEPTIDE_TPM_COLUMN,
    RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN,
    RELATIVE_TRANSLATION_WEIGHT_COLUMN,
    ProteinFragment,
    ProteomeArchive,
    ProteomeExecutionPlan,
    build_allele_compatibility_matrix,
    extract_peptide_contexts,
    list_allele_panels,
    load_proteome_corpus,
    materialize_sample_table,
    plan_proteome_run,
    predict_proteome,
    resolve_allele_panels,
    resolve_execution_backend,
    resolve_predictor_capability,
    safe_allele_filename,
)
from topiary.cli.proteome import parse_lengths_spec
from topiary.cli.script import main as topiary_cli_main
from topiary.proteome import (
    PredictorCapability,
    apply_prefilter,
    build_candidate_allele_mask,
    build_runplz_wave_specs,
    filter_contexts_for_capability,
    resolve_predictor_list,
)


def _pred_row(
    peptide: str,
    allele: str,
    *,
    kind: str = "pMHC_presentation",
    score: float | None = None,
    value: float | None = None,
    percentile_rank: float | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        peptide=peptide,
        allele=allele,
        kind=kind,
        score=score,
        value=value,
        percentile_rank=percentile_rank,
    )


class _StubMHCflurryPredictor:
    """Flank-sensitive Class I predictor emitting presentation + affinity + processing."""

    name = "mhcflurry"
    flank_radius_n = 15
    flank_radius_c = 15
    min_peptide_length = 8
    max_peptide_length = 15
    is_allele_dependent = True
    mhc_class = "I"
    license_tier = "open"

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], list[str] | None, list[str] | None, list[str] | None]] = []

    def predict(self, peptides, *, alleles=None, n_flanks=None, c_flanks=None):
        self.calls.append((list(peptides), alleles, n_flanks, c_flanks))
        allele_list = list(alleles or ["HLA-A*02:01"])
        results = []
        for idx, pep in enumerate(peptides):
            nf = n_flanks[idx] if n_flanks else ""
            preds = []
            for al in allele_list:
                # Cysteine peptide gets poor presentation (MS bias) but elite affinity!
                if "C" in pep:
                    pres_score, pres_pr = 0.05, 8.0
                    ba_val, ba_pr = 25.0, 0.20
                elif pep == "SIINFEKLA":
                    # Strongest when flanked by "MMM" context vs weak in "GGG" context
                    if nf.endswith("MMM"):
                        pres_score, pres_pr = 0.99, 0.05
                    else:
                        pres_score, pres_pr = 0.40, 2.0
                    ba_val, ba_pr = 40.0, 0.30
                elif pep == "YLQPRTFLL":
                    if "A*02:01" in al:
                        pres_score, pres_pr = 0.95, 0.10
                        ba_val, ba_pr = 50.0, 0.40
                    else:
                        pres_score, pres_pr = 0.15, 6.0
                        ba_val, ba_pr = 2500.0, 8.0
                else:
                    pres_score, pres_pr = 0.02, 25.0
                    ba_val, ba_pr = 5000.0, 30.0
                preds.append(_pred_row(pep, al, kind="pMHC_presentation", score=pres_score, percentile_rank=pres_pr))
                preds.append(_pred_row(pep, al, kind="pMHC_affinity", value=ba_val, percentile_rank=ba_pr))
                preds.append(_pred_row(pep, al, kind="antigen_processing", score=0.80))
            results.append(SimpleNamespace(peptide=pep, preds=preds))
        return results


class _StubPepsicklePredictor:
    """Allele-agnostic cleavage predictor implementing mhctools>=4.52.23 predict_multi_mode."""

    name = "pepsickle"
    flank_radius_n = 8
    flank_radius_c = 8
    min_peptide_length = 8
    max_peptide_length = None
    min_c_flank_length = 3
    is_allele_dependent = False
    mhc_class = "I"
    license_tier = "open"

    def __init__(self) -> None:
        self.calls: int = 0

    def predict_multi_mode(self, peptides, modes=("cterm", "nterm_cterm", "internal_survival", "cterm_max_internal"), *, n_flanks=None, c_flanks=None):
        self.calls += 1
        assert c_flanks is not None
        assert all(len(cf) >= 3 for cf in c_flanks)
        out = {}
        for mode_idx, mode in enumerate(modes):
            out[mode] = [
                SimpleNamespace(
                    peptide=pep,
                    preds=[_pred_row(pep, "", kind="proteasome_cleavage", score=0.5 + 0.1 * mode_idx)],
                )
                for pep in peptides
            ]
        return out


class _StubDeepTAPPredictor:
    """TAP predictor enforcing <= 17 aa precursor bound."""

    name = "deeptap"
    flank_radius_n = 4
    flank_radius_c = 0
    min_peptide_length = 8
    max_peptide_length = 15
    max_precursor_length = 17
    is_allele_dependent = False
    mhc_class = "I"
    license_tier = "open"

    def __init__(self) -> None:
        self.seen_lengths: list[int] = []

    def predict(self, peptides):
        for p in peptides:
            if len(p) > 17:
                raise ValueError(f"Precursor length {len(p)} exceeds DeepTAP max 17")
            self.seen_lengths.append(len(p))
        return [
            SimpleNamespace(peptide=p, preds=[_pred_row(p, "", kind="tap_transport", score=0.1 * len(p))])
            for p in peptides
        ]


class _StubCalibratedPredictor:
    """Probability-only pan-species pMHC predictor needing on-the-fly reference %Rank calibration."""

    name = "stub-calibrated"
    flank_radius_n = 0
    flank_radius_c = 0
    min_peptide_length = 7
    max_peptide_length = 25
    is_allele_dependent = True
    mhc_class = "both"
    license_tier = "open"
    requires_calibration = True

    def predict(self, peptides, *, alleles=None):
        allele_list = list(alleles or ["DLA-88*508:01"])
        results = []
        for pep in peptides:
            base = 0.99 if pep == "SIINFEKLA" else (0.1 + (sum(ord(c) for c in pep) % 70) / 100.0)
            preds = [
                _pred_row(pep, al, kind="pMHC_presentation", score=base, percentile_rank=None)
                for al in allele_list
            ]
            results.append(SimpleNamespace(peptide=pep, preds=preds))
        return results


def _sample_multi_isoform_fixture():
    """Realistic multi-isoform + paralog + multi-flank + retained-intron + non-standard AA corpus."""
    sequences = {
        # Paralog 1 & Paralog 2 share identical sequence -> deduplicated to ONE seq_id,
        # while both transcripts stay in proteins.parquet for additive peptide_tpm summing!
        "ENSP00000001.1": "AAAAMMM" + "SIINFEKLA" + "VVVVVV",
        "ENSP00000002.1": "AAAAMMM" + "SIINFEKLA" + "VVVVVV",
        # Alternate isoform has SAME peptide SIINFEKLA in a DIFFERENT N-flank context ("GGGGGGG")
        "ENSP00000003.1": "GGGGGGG" + "SIINFEKLA" + "TTTTTT",
        # Retained-intron isoform excluded by default (exclude_noncoding=True)
        "ENSP00000099.1": "AAAAMMM" + "SIINFEKLA" + "VVVVVV",
        # Cysteine-containing strong binder + selenocysteine U peptide (non-standard AA skipped)
        "ENSP00000004.1": "DDD" + "YLQPRTFLL" + "KKK" + "ACDDEFGHI" + "RRR" + "UUUUUUUUU",
    }
    metadata = pd.DataFrame([
        {
            "protein_id": "ENSP00000001.1",
            "transcript_id": "ENST00000001.1",
            "gene_id": "ENSG00000001",
            "gene_symbol": "MAGEA3",
            "biotype": "protein_coding",
            "orf_source": "ensembl",
        },
        {
            "protein_id": "ENSP00000002.1",
            "transcript_id": "ENST00000002.1",
            "gene_id": "ENSG00000002",
            "gene_symbol": "MAGEA6",
            "biotype": "protein_coding",
            "orf_source": "ensembl",
        },
        {
            "protein_id": "ENSP00000003.1",
            "transcript_id": "ENST00000003.1",
            "gene_id": "ENSG00000001",
            "gene_symbol": "MAGEA3",
            "biotype": "protein_coding",
            "orf_source": "ensembl",
        },
        {
            "protein_id": "ENSP00000099.1",
            "transcript_id": "ENST00000099.1",
            "gene_id": "ENSG00000001",
            "gene_symbol": "MAGEA3",
            "biotype": "retained_intron",
            "orf_source": "ensembl",
        },
        {
            "protein_id": "ENSP00000004.1",
            "transcript_id": "ENST00000004.1",
            "gene_id": "ENSG00000004",
            "gene_symbol": "PRAME",
            "biotype": "protein_coding",
            "orf_source": "ensembl",
        },
    ])
    tpm = {
        "ENST00000001.1": 10.0,
        "ENST00000002.1": 20.0,
        "ENST00000003.1": 5.0,
        "ENST00000099.1": 900.0,  # retained intron must NOT inflate peptide_tpm
        "ENST00000004.1": 40.0,
    }
    residuals = pd.DataFrame([
        {
            "transcript_id": "ENST00000001.1",
            LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN: math.log(2.0),
            "units": LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
        },
        {
            "transcript_id": "ENST00000002.1",
            LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN: 0.0,
            "units": LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
        },
        {
            "transcript_id": "ENST00000003.1",
            LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN: 0.0,
            "units": LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
        },
        {
            "transcript_id": "ENST00000004.1",
            LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN: float("nan"),
            "units": LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
        },
    ])
    return sequences, metadata, tpm, residuals


def test_corpus_dedup_multi_context_extraction_and_nonstandard_audit():
    sequences, metadata, _, _ = _sample_multi_isoform_fixture()
    corpus = load_proteome_corpus(
        species="human",
        ensembl_release=115,
        sequences=sequences,
        transcript_metadata=metadata,
        exclude_noncoding=True,
    )
    # Retained-intron row excluded; ENSP00000001.1 & ENSP00000002.1 share one seq_id
    assert len(corpus.proteins_df) == 4
    assert corpus.provenance["unique_sequence_count"] == 3
    sid_1 = corpus.proteins_df.loc[corpus.proteins_df["protein_id"] == "ENSP00000001.1", "seq_id"].iloc[0]
    sid_2 = corpus.proteins_df.loc[corpus.proteins_df["protein_id"] == "ENSP00000002.1", "seq_id"].iloc[0]
    assert sid_1 == sid_2

    occ, ctx, stats = extract_peptide_contexts(corpus, lengths=(9,), flank_length=15)
    assert stats["n_nonstandard_skipped"] > 0
    assert not ctx["peptide"].str.contains("U").any()

    # SIINFEKLA appears in TWO distinct flanking contexts ("AAAAMMM"/"VVVVVV" and "GGGGGGG"/"TTTTTT")
    siin_ctxs = ctx.loc[ctx["peptide"] == "SIINFEKLA"]
    assert len(siin_ctxs) == 2
    assert set(siin_ctxs["n_flank"]) == {"AAAAMMM", "GGGGGGG"}
    assert set(siin_ctxs["c_flank"]) == {"VVVVVV", "TTTTTT"}
    assert len(occ.loc[occ["peptide"] == "SIINFEKLA"]) == 2


def test_predictor_capabilities_license_gates_and_envelope_filtering():
    # License gate blocks non-commercial models early at planning time
    with pytest.raises(ValueError, match="accept_noncommercial=True"):
        resolve_predictor_list("class1-full", accept_noncommercial=False)
    resolved_full = resolve_predictor_list("class1-full", accept_noncommercial=True)
    assert len(resolved_full) == len(MODEL_PRESETS["class1-full"])

    # Mouse auto-switches human-tapsmm -> mouse-tapsmm
    mouse_open = [c.name for c, _ in resolve_predictor_list("class1-open", species="mouse")]
    assert "mouse-tapsmm" in mouse_open
    assert "human-tapsmm" not in mouse_open

    # Capability envelope filtering: HLApollo (8-12, 10-aa flanks) vs Pepsickle (c_flank >= 3)
    df = pd.DataFrame([
        {"peptide": "SIINFEKLA", "n_flank": "AAAAAAAAAAAAAAA", "c_flank": "BBBBBBBBBBBBBBB", "peptide_length": 9},
        {"peptide": "SIINFEKLA", "n_flank": "CCCCCAAAAAAAAAA", "c_flank": "BBBBBBBBBBDDDDD", "peptide_length": 9},
        {"peptide": "AAAAAAAAAAAAAAA", "n_flank": "AAA", "c_flank": "BBB", "peptide_length": 15},
        {"peptide": "YLQPRTFLL", "n_flank": "AAA", "c_flank": "BB", "peptide_length": 9},
    ])
    hlapollo_cap = resolve_predictor_capability("hlapollo")
    hla_in, hla_stats = filter_contexts_for_capability(df, hlapollo_cap)
    assert hla_stats["n_skipped_length"] == 1  # 15-mer dropped for HLApollo 8-12
    # Two 15-aa contexts that share the same inner 10-aa flanks deduplicate to ONE HLApollo input!
    assert len(hla_in.loc[hla_in["peptide"] == "SIINFEKLA"]) == 1

    pep_cap = resolve_predictor_capability("pepsickle")
    pep_in, pep_stats = filter_contexts_for_capability(df, pep_cap)
    assert pep_stats["n_skipped_c_flank"] == 1  # 2-aa c_flank dropped for Pepsickle min_c_flank=3
    assert "YLQPRTFLL" not in set(pep_in["peptide"])

    # DTU remote staging fails fast when require_dtu_staging=True without tarball/cache
    with pytest.raises(ValueError, match="netmhcpan-tarball"):
        resolve_predictor_list(
            ["netmhcpan42-el"],
            accept_noncommercial=True,
            require_dtu_staging=True,
        )


def test_end_to_end_proteome_archive_prefilter_calibration_resume_and_materialize(tmp_path):
    sequences, metadata, tpm, residuals = _sample_multi_isoform_fixture()
    archive_dir = tmp_path / "human_archive"
    flat_out = tmp_path / "sample_flat.parquet"

    mf = _StubMHCflurryPredictor()
    ps = _StubPepsicklePredictor()
    dt = _StubDeepTAPPredictor()

    archive = predict_proteome(
        output_dir=archive_dir,
        species="human",
        ensembl_release=115,
        sequences=sequences,
        transcript_metadata=metadata,
        alleles=["HLA-A*02:01"],
        predictors=[mf, ps, dt],
        lengths=(9,),
        flank_length=15,
        transcript_tpm=tpm,
        transcript_translation=residuals,
        prefilter=("mhcflurry", 0.5),
        always_include_peptides=["YLQPRTFLL"],
        rank_expr="mhcflurry-synthesis",
        backend="local",
        materialize_output=flat_out,
    )
    assert isinstance(archive, ProteomeArchive)
    manifest = archive.manifest
    assert manifest["schema"] == "topiary.proteome_archive.v2"
    assert manifest["species"] == "homo_sapiens"
    assert manifest["ensembl_release"] == 115

    # Paralog + isoform TPM & exp(residual) synthesis rate aggregation:
    # SIINFEKLA is encoded by ENST1 (10 TPM * exp(ln2)=20) + ENST2 (20*1=20) + ENST3 (5*1=5)
    # (retained intron ENST99 excluded!) -> peptide_tpm = 35.0, relative_protein_synthesis_rate = 45.0
    ctx = archive.contexts()
    siin_row = ctx.loc[ctx["peptide"] == "SIINFEKLA"].iloc[0]
    assert siin_row[PEPTIDE_TPM_COLUMN] == pytest.approx(35.0)
    assert siin_row[RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(45.0)

    # PRAME peptide has NaN residual -> neutral 1.0x in synthesis, explicit NaN weight
    prame_row = ctx.loc[ctx["peptide"] == "YLQPRTFLL"].iloc[0]
    assert prame_row[PEPTIDE_TPM_COLUMN] == pytest.approx(40.0)
    assert prame_row[RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(40.0)
    assert math.isnan(prame_row[RELATIVE_TRANSLATION_WEIGHT_COLUMN])

    # Prefilter union rescued Cysteine peptide (pres_pr=8.0 > 0.5, BUT ba_pr=0.20 <= 0.5!)
    # AND screened both flanking contexts of SIINFEKLA so it passed!
    ps_df = archive.processing("pepsickle")
    assert "ACDDEFGHI" in set(ps_df["peptide"])
    assert "SIINFEKLA" in set(ps_df["peptide"])
    assert "pepsickle_human_nterm_cterm" in ps_df.columns
    assert "pepsickle_human_internal_survival" in ps_df.columns

    # DeepTAP respected <= 17 aa precursor bound
    dt_df = archive.processing("deeptap")
    assert "deeptap_k0" in dt_df.columns and "deeptap_max_k0_4" in dt_df.columns
    assert all(L <= 17 for L in dt.seen_lengths)

    # Rankings written & non-empty
    rankings = archive.rankings()
    assert rankings is not None and not rankings.empty
    assert "rank_score" in rankings.columns
    assert rankings["rank_score"].notna().all()
    assert rankings.iloc[0]["peptide"] == "SIINFEKLA"
    assert float(rankings.iloc[0]["rank_score"]) > 0.0

    # Flat materialized sample table preserves unified CTA flag and joined columns
    flat = pd.read_parquet(flat_out)
    assert "mhcflurry_pres_pr" in flat.columns
    assert "pepsickle_human_nterm_cterm" in flat.columns
    assert "rank_score" in flat.columns
    flat_cta = materialize_sample_table(archive_dir, cta_gene_ids={"ENSG00000001", "ENSG00000004"})
    assert flat_cta["is_cta"].all()

    # Incremental append-alleles + resume: reuses Pepsickle (0 new calls!) and scores only new HLA-B*07:02
    ps_calls_before = ps.calls
    archive2 = predict_proteome(
        output_dir=archive_dir,
        species="human",
        ensembl_release=115,
        sequences=sequences,
        transcript_metadata=metadata,
        alleles=["HLA-A*02:01", "HLA-B*07:02"],
        predictors=[mf, ps, dt],
        lengths=(9,),
        flank_length=15,
        prefilter=("mhcflurry", 0.5),
        always_include_peptides=["YLQPRTFLL"],
        transcript_tpm=tpm,
        transcript_translation=residuals,
        backend="local",
        resume=True,
    )
    assert isinstance(archive2, ProteomeArchive)
    assert ps.calls == ps_calls_before  # reused all processing rows!
    assert archive2.manifest["predictors"]["pepsickle"]["n_scored"] == 0
    assert archive2.manifest["predictors"]["pepsickle"]["n_reused"] > 0
    pmhc_after = archive2.pmhc("mhcflurry")
    assert set(pmhc_after["allele"]) == {"HLA-A*02:01", "HLA-B*07:02"}


def test_on_the_fly_canine_rank_calibration_and_deeptap_15mer_capping(tmp_path):
    """Canine allele (DLA-88*508:01) gets on-the-fly ref calibration + DeepTAP caps 15-mer overhangs at <= 17."""
    seqs = {
        "ENSCAFP0001": "AAAAMMM" + "SIINFEKLA" + "VVV" + "QWERTYIPASDFGHK" + "ZZZ",
    }
    cal_pred = _StubCalibratedPredictor()
    dt = _StubDeepTAPPredictor()

    archive = predict_proteome(
        output_dir=tmp_path / "dog_archive",
        species="dog",
        ensembl_release=115,
        sequences=seqs,
        alleles=["DLA-88*508:01"],
        predictors=[cal_pred, dt],
        lengths=(9, 15),
        flank_length=4,
        translation_model="none",
        backend="local",
        calibrate_ranks=True,
        calibration_n_peptides=50,
    )
    assert isinstance(archive, ProteomeArchive)
    cal_df = archive.calibration("stub-calibrated")
    assert cal_df is not None and not cal_df.empty
    pmhc = archive.pmhc("stub-calibrated")
    assert "stub_calibrated_score_pr" in pmhc.columns
    siin_pr = pmhc.loc[pmhc["peptide"] == "SIINFEKLA", "stub_calibrated_score_pr"].iloc[0]
    assert 0.0 <= siin_pr <= 5.0  # strongest binder calibrated near 0% rank
    # DeepTAP scored 15-mers without exceeding 17 aa precursor bound
    assert max(dt.seen_lengths) <= 17


def test_somatic_input_peptides_mode_with_wildtype_translation_inheritance(tmp_path):
    somatic = pd.DataFrame([
        {
            "peptide": "SIINFEKLA",
            "n_flank": "MMM",
            "c_flank": "VVV",
            "transcript_id": "ENST00000001.1",
            "gene_id": "ENSG00000001",
            "alt_tpm": 25.0,
            "antigen_class": "snv",
        },
        {
            "peptide": "YLQPRTFLL",
            "n_flank": "DDD",
            "c_flank": "KKK",
            "transcript_id": "",
            "gene_id": "ENSG00000004",
            "alt_tpm": 10.0,
            "antigen_class": "fusion",
        },
        {
            "peptide": "ALQPRTFLLA",
            "n_flank": "",
            "c_flank": "",
            "transcript_id": "NCORF_001",
            "gene_id": "",
            "alt_tpm": 8.0,
            "antigen_class": "ncorf",
        },
    ])
    tr_table = pd.DataFrame([
        {
            "transcript_id": "ENST00000001.1",
            "gene_id": "ENSG00000001",
            LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN: math.log(4.0),
            "units": LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
        },
        {
            "transcript_id": "ENST00000004.1",
            "gene_id": "ENSG00000004",
            LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN: math.log(9.0),
            "units": LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
        },
    ])
    inp_path = tmp_path / "somatic.parquet"
    somatic.to_parquet(inp_path, index=False)

    archive = predict_proteome(
        output_dir=tmp_path / "somatic_archive",
        species="human",
        input_peptides=inp_path,
        alleles=["HLA-A*02:01"],
        predictors=[_StubMHCflurryPredictor()],
        lengths=(9, 10),
        transcript_translation=tr_table,
        translation_weight_alpha=0.5,
        backend="local",
    )
    assert isinstance(archive, ProteomeArchive)
    ctx = archive.contexts().set_index("peptide")
    # Direct transcript match: exp(0.5 * ln(4)) = 2.0 -> 25 * 2 = 50
    assert ctx.loc["SIINFEKLA", RELATIVE_TRANSLATION_WEIGHT_COLUMN] == pytest.approx(2.0)
    assert ctx.loc["SIINFEKLA", RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(50.0)
    # Gene fallback: exp(0.5 * ln(9)) = 3.0 -> 10 * 3 = 30
    assert ctx.loc["YLQPRTFLL", RELATIVE_TRANSLATION_WEIGHT_COLUMN] == pytest.approx(3.0)
    assert ctx.loc["YLQPRTFLL", RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(30.0)
    # Unmapped ncORF: NaN weight, neutral 1.0x in alt synthesis rate
    assert math.isnan(ctx.loc["ALQPRTFLLA", RELATIVE_TRANSLATION_WEIGHT_COLUMN])
    assert ctx.loc["ALQPRTFLLA", RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(8.0)


def test_runplz_backend_resolution_wave_specs_and_dry_run_cli(monkeypatch, tmp_path, capsys):
    # Fake runplz reporting modal available under auto
    fake_runplz = SimpleNamespace(
        resolve_backend=lambda backend="auto", **kw: "modal" if backend == "auto" else backend,
    )
    monkeypatch.setitem(sys.modules, "runplz", fake_runplz)
    info = resolve_execution_backend("auto")
    assert info["resolved_backend"] == "modal"
    assert info["execution_mode"] == "runplz"

    # When runplz raises RuntimeError (no cloud/docker creds), auto falls back cleanly to local
    def _no_backend(backend="auto", **kw):
        raise RuntimeError("No available backend")

    monkeypatch.setitem(sys.modules, "runplz", SimpleNamespace(resolve_backend=_no_backend))
    fallback = resolve_execution_backend("auto")
    assert fallback["resolved_backend"] == "local"
    assert fallback["execution_mode"] == "in_process"

    # Wave specs isolate HLApollo ONNX threads and GPU profiles cleanly
    wave_specs = build_runplz_wave_specs(
        {"mhcflurry_gpu": ("mhcflurry",), "hlapollo_cpu": ("hlapollo",)},
        n_inputs=250_000,
        shard_size=100_000,
    )
    by_wave = {s.wave_name: s for s in wave_specs}
    assert by_wave["mhcflurry_gpu"].gpu == "L4"
    assert by_wave["mhcflurry_gpu"].n_shards == 3
    assert by_wave["hlapollo_cpu"].env["OMP_NUM_THREADS"] == "1"
    assert by_wave["hlapollo_cpu"].env["ORT_NUM_THREADS"] == "1"
    assert by_wave["hlapollo_cpu"].base_image == "python:3.12-slim"
    assert "libatlas-base-dev" in by_wave["hlapollo_cpu"].system_packages

    # CLI dry-run JSON round-trip via `topiary predict-proteome`
    fasta_path = tmp_path / "mini.fa"
    fasta_path.write_text(">P1\nAAAAMMMSIINFEKLAVVVVVV\n", encoding="utf-8")
    rc = topiary_cli_main([
        "predict-proteome",
        "--proteome-fasta", str(fasta_path),
        "--alleles", "HLA-A*02:01",
        "--model-preset", "class1-core",
        "--peptide-lengths", "8-10",
        "--backend", "local",
        "--dry-run-json",
        "--output-dir", str(tmp_path / "out_plan"),
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["backend"]["resolved_backend"] == "local"
    assert payload["alleles"] == ["HLA-A*02:01"]
    assert payload["lengths"] == [8, 9, 10]
    assert set(payload["waves"].keys()) == {"mhcflurry_gpu", "torch_pmhc_gpu", "proc_cpu"}
    assert parse_lengths_spec("8-10,12") == (8, 9, 10, 12)


def test_prefilter_and_candidate_allele_mask_edge_cases():
    pmhc = pd.DataFrame([
        {"peptide": "PEP1", "allele": "HLA-A*02:01", "mhcflurry_pres_pr": 0.1, "mhcflurry_ba_pr": 0.2},
        {"peptide": "PEP1", "allele": "HLA-B*07:02", "mhcflurry_pres_pr": 4.0, "mhcflurry_ba_pr": 3.0},
        {"peptide": "PEP1", "allele": "HLA-C*07:02", "mhcflurry_pres_pr": 20.0, "mhcflurry_ba_pr": 25.0},
        {"peptide": "PEP2", "allele": "HLA-A*02:01", "mhcflurry_pres_pr": 15.0, "mhcflurry_ba_pr": 0.4},
    ])
    ctx = pd.DataFrame([
        {"peptide": "PEP1", "n_flank": "AAA", "c_flank": "BBB", "always_include": False},
        {"peptide": "PEP2", "n_flank": "AAA", "c_flank": "BBB", "always_include": False},
        {"peptide": "FORCED", "n_flank": "AAA", "c_flank": "BBB", "always_include": True},
        {"peptide": "DROPPED", "n_flank": "AAA", "c_flank": "BBB", "always_include": False},
    ])
    kept, stats = apply_prefilter(ctx, pmhc, max_rank=0.5)
    assert set(kept["peptide"]) == {"PEP1", "PEP2", "FORCED"}
    assert stats["n_after"] == 3

    mask = build_candidate_allele_mask(pmhc, max_rank=5.0, top_k=2)
    pep1_alleles = set(mask.loc[mask["peptide"] == "PEP1", "allele"])
    assert pep1_alleles == {"HLA-A*02:01", "HLA-B*07:02"}
    assert isinstance(plan_proteome_run(
        sequences={"P1": "AAAAMMMSIINFEKLAVVVVVV"},
        alleles=["HLA-A*02:01"],
        predictors="fast",
        backend="local",
    ), ProteomeExecutionPlan)


def test_proteome_cohort_proxy_expression_uses_entry_tpm(monkeypatch, tmp_path):
    """Regression test: --cancer-type reads GeneExpressionLookupEntry.tpm cleanly."""
    from topiary.rna.proxy_expression import GeneExpressionLookupEntry
    import topiary.proteome.pipeline as pipeline_mod

    class _StubProxyLookup:
        def lookup(self, *, gene_id=None, gene_name=None):
            if gene_id == "ENSG00000001" or gene_name == "GENE1":
                return GeneExpressionLookupEntry(
                    tpm=42.5,
                    source="oncoref_cohort_proxy",
                    provenance="approximated",
                    cancer_code="SKCM",
                )
            return None

    monkeypatch.setattr(
        pipeline_mod,
        "load_cohort_proxy_expression",
        lambda cancer_type, species="human": _StubProxyLookup(),
    )

    archive = predict_proteome(
        output_dir=tmp_path / "proxy_archive",
        species="human",
        sequences={"ENST00000001": "AAAAMMMSIINFEKLAVVVVVV"},
        transcript_metadata=pd.DataFrame([
            {
                "protein_id": "ENST00000001",
                "transcript_id": "ENST00000001",
                "gene_id": "ENSG00000001",
                "gene_symbol": "GENE1",
                "biotype": "protein_coding",
                "orf_source": "ensembl_coding",
            }
        ]),
        alleles=["HLA-A*02:01"],
        predictors=[_StubMHCflurryPredictor()],
        lengths=(9,),
        translation_model="none",
        cancer_type="SKCM",
        backend="local",
    )
    assert isinstance(archive, ProteomeArchive)
    ctx = archive.contexts()
    assert np.allclose(ctx["cohort_proxy_gene_tpm"], 42.5)
    assert np.allclose(ctx["gene_tpm"], 42.5)
    assert (ctx["gene_expression_provenance"] == "approximated").all()


def test_materialize_rankings_without_pmhc_preserves_allele_dimension_and_order_independence(tmp_path):
    """Regression test for #959: include_pmhc=False must preserve allele keys and filter cleanly."""
    from topiary.proteome.archive import _left_join_context_table

    pd.DataFrame({"peptide": ["SIINFEKLA"], "n_flank": [""], "c_flank": [""]}).to_parquet(
        tmp_path / "contexts.parquet",
        index=False,
    )
    scores = pd.DataFrame({
        "peptide": ["SIINFEKLA", "SIINFEKLA"],
        "n_flank": ["", ""],
        "c_flank": ["", ""],
        "allele": ["HLA-A*02:01", "HLA-A*01:01"],
        "rank_score": [0.1, 0.9],
    })

    filtered_results = []
    unfiltered_results = []
    for rows in (scores, scores.iloc[::-1].reset_index(drop=True)):
        rows.to_parquet(tmp_path / "rankings.parquet", index=False)
        filtered = materialize_sample_table(
            tmp_path,
            alleles=["HLA-A*02:01"],
            include_pmhc=False,
        )
        filtered_results.append(filtered.to_dict("records"))

        unfiltered = materialize_sample_table(tmp_path, include_pmhc=False)
        unfiltered_results.append(unfiltered.to_dict("records"))

    expected_filtered = [
        {"peptide": "SIINFEKLA", "n_flank": "", "c_flank": "", "allele": "HLA-A*02:01", "rank_score": 0.1}
    ]
    assert filtered_results[0] == expected_filtered
    assert filtered_results[1] == expected_filtered

    expected_unfiltered = [
        {"peptide": "SIINFEKLA", "n_flank": "", "c_flank": "", "allele": "HLA-A*01:01", "rank_score": 0.9},
        {"peptide": "SIINFEKLA", "n_flank": "", "c_flank": "", "allele": "HLA-A*02:01", "rank_score": 0.1},
    ]
    assert unfiltered_results[0] == expected_unfiltered
    assert unfiltered_results[1] == expected_unfiltered

    # Requesting an allele absent from rankings.parquet keeps the requested allele with NaN rank_score
    absent = materialize_sample_table(tmp_path, alleles=["HLA-A*03:01"], include_pmhc=False)
    assert absent["allele"].tolist() == ["HLA-A*03:01"]
    assert absent["rank_score"].isna().all()

    # Guardrail: joining an allele-specific right frame onto an allele-free base fails loudly
    base_no_allele = pd.DataFrame({"peptide": ["SIINFEKLA"], "n_flank": [""], "c_flank": [""]})
    with pytest.raises(ValueError, match="allele-specific"):
        _left_join_context_table(base_no_allele, scores)


def test_archive_readers_and_rerun_prevent_stale_rankings_and_predictors(tmp_path):
    """Regression test for #960: fresh runs, manifest-null rankings, and changed-input resumes never leak stale scores."""
    sequences, metadata, tpm, residuals = _sample_multi_isoform_fixture()
    out_dir = tmp_path / "reuse_archive"
    common_kw = dict(
        output_dir=out_dir,
        species="human",
        ensembl_release=115,
        sequences=sequences,
        transcript_metadata=metadata,
        alleles=["HLA-A*02:01"],
        lengths=(9,),
        transcript_tpm=tpm,
        transcript_translation=residuals,
        backend="local",
    )

    # Run 1: produces rankings + both mhcflurry and pepsickle
    a = predict_proteome(
        **common_kw,
        predictors=[_StubMHCflurryPredictor(), _StubPepsicklePredictor()],
        rank_expr="mhcflurry-synthesis",
    )
    assert isinstance(a, ProteomeArchive)
    a_ranks = a.rankings()
    assert a_ranks is not None and len(a_ranks) > 0
    assert a.manifest["rankings_path"] is not None
    assert "pepsickle" in a.processing_predictors()

    # Run 2 (resume=False, rank_expr=None, fewer predictors): matches a brand-new output directory
    b = predict_proteome(
        **common_kw,
        predictors=[_StubMHCflurryPredictor()],
        rank_expr=None,
        resume=False,
    )
    assert isinstance(b, ProteomeArchive)
    assert b.manifest["rankings_path"] is None
    assert b.rankings() is None
    assert "rank_score" not in b.materialize_sample_table().columns
    assert b.processing_predictors() == []
    assert not (out_dir / "rankings.parquet").exists()

    # Even if an orphan rankings.parquet is dropped on disk while manifest says rankings_path=None,
    # readers and materialization strictly respect the manifest.
    a_ranks.to_parquet(out_dir / "rankings.parquet", index=False)
    assert b.rankings() is None
    assert "rank_score" not in b.materialize_sample_table().columns

    # Run 3 (rank_expr set) followed by Run 4 (resume=True, rank_expr=None, changed TPM):
    # stale rankings from Run 3 must not survive when Run 4 disables ranking.
    c = predict_proteome(
        **common_kw,
        predictors=[_StubMHCflurryPredictor()],
        rank_expr="mhcflurry-synthesis",
        resume=True,
    )
    assert isinstance(c, ProteomeArchive)
    c_ranks = c.rankings()
    assert c_ranks is not None and not c_ranks.empty

    tpm_boosted = {k: v * 100.0 for k, v in tpm.items()}
    d = predict_proteome(
        **{**common_kw, "transcript_tpm": tpm_boosted},
        predictors=[_StubMHCflurryPredictor()],
        rank_expr=None,
        resume=True,
    )
    assert isinstance(d, ProteomeArchive)
    assert d.manifest["rankings_path"] is None
    assert d.rankings() is None
    assert "rank_score" not in d.materialize_sample_table().columns

    # Run 5 (resume=True, rank_expr re-enabled with boosted TPM): rankings recompute using updated TPM
    e = predict_proteome(
        **{**common_kw, "transcript_tpm": tpm_boosted},
        predictors=[_StubMHCflurryPredictor()],
        rank_expr="mhcflurry-synthesis",
        resume=True,
    )
    assert isinstance(e, ProteomeArchive)
    e_ranks = e.rankings()
    assert e_ranks is not None and not e_ranks.empty
    c_siin = c_ranks.loc[c_ranks["peptide"] == "SIINFEKLA", "rank_score"].max()
    e_siin = e_ranks.loc[e_ranks["peptide"] == "SIINFEKLA", "rank_score"].max()
    assert e_siin > c_siin

    # Run 6 (resume=True with changed corpus sequences + calibrated predictor): invalidates stale calibration
    cal_dir = tmp_path / "cal_resume"
    cal_pred1 = _StubCalibratedPredictor()
    arch_cal1 = predict_proteome(
        output_dir=cal_dir,
        species="dog",
        ensembl_release=115,
        sequences={"P1": "AAAAMMMSIINFEKLAVVVVVV"},
        alleles=["DLA-88*508:01"],
        predictors=[cal_pred1],
        lengths=(9,),
        translation_model="none",
        backend="local",
        calibrate_ranks=True,
        calibration_n_peptides=20,
    )
    assert isinstance(arch_cal1, ProteomeArchive)
    fp1 = arch_cal1.manifest["corpus"]["fingerprint"]
    cal_before = arch_cal1.calibration("stub-calibrated")
    assert cal_before is not None

    cal_pred2 = _StubCalibratedPredictor()
    arch_cal2 = predict_proteome(
        output_dir=cal_dir,
        species="dog",
        ensembl_release=115,
        sequences={"P2": "GGGLLLWWWYLMNQPSTVVVVV"},
        alleles=["DLA-88*508:01"],
        predictors=[cal_pred2],
        lengths=(9,),
        translation_model="none",
        backend="local",
        resume=True,
        calibrate_ranks=True,
        calibration_n_peptides=20,
    )
    assert isinstance(arch_cal2, ProteomeArchive)
    assert arch_cal2.manifest["corpus"]["fingerprint"] != fp1
    cal_after = arch_cal2.calibration("stub-calibrated")
    assert cal_after is not None
    assert set(cal_after["peptide"]) != set(cal_before["peptide"])


class _StubHumanOnlyMHCPrimePredictor:
    """Human-only Class I stub used to verify compatibility routing and multi-model screens."""

    name = "mhcprime"
    flank_radius_n = 0
    flank_radius_c = 0
    min_peptide_length = 8
    max_peptide_length = 14
    is_allele_dependent = True
    mhc_class = "I"
    supported_species = "human"
    license_tier = "open"

    def __init__(self, rescue_peptide_by_allele: dict[str, set[str]] | None = None) -> None:
        self.seen_alleles: list[str] = []
        self.seen_lengths: set[int] = set()
        self.rescue_peptide_by_allele = rescue_peptide_by_allele or {}

    def predict(self, peptides, *, alleles=None):
        allele_list = list(alleles or [])
        self.seen_alleles.extend(allele_list)
        results = []
        for pep in peptides:
            self.seen_lengths.add(len(pep))
            preds = []
            for al in allele_list:
                if pep in self.rescue_peptide_by_allele.get(al, set()):
                    score, pr = 0.96, 0.3
                else:
                    score, pr = 0.05, 40.0
                preds.append(_pred_row(pep, al, kind="pMHC_presentation", score=score, percentile_rank=pr))
            results.append(SimpleNamespace(peptide=pep, preds=preds))
        return results


class _StubClass2DeepMHCIIProPredictor:
    """Class II 3-aa flanked stub used to verify Class I vs Class II length/allele separation."""

    name = "deepmhciipro-el"
    flank_radius_n = 3
    flank_radius_c = 3
    min_peptide_length = 9
    max_peptide_length = 21
    is_allele_dependent = True
    mhc_class = "II"
    supported_species = "all"
    license_tier = "open"

    def __init__(self) -> None:
        self.seen_alleles: list[str] = []
        self.seen_lengths: set[int] = set()
        self.seen_flank_lens: set[int] = set()

    def predict(self, peptides, *, alleles=None, n_flanks=None, c_flanks=None):
        allele_list = list(alleles or [])
        self.seen_alleles.extend(allele_list)
        results = []
        for idx, pep in enumerate(peptides):
            self.seen_lengths.add(len(pep))
            if n_flanks:
                self.seen_flank_lens.add(len(n_flanks[idx]))
            preds = [
                _pred_row(pep, al, kind="pMHC_presentation", score=0.82, percentile_rank=1.5)
                for al in allele_list
            ]
            results.append(SimpleNamespace(peptide=pep, preds=preds))
        return results


class _StubSlowDownstreamPredictor:
    """Downstream slow flanked Class I predictor tracking exact (allele -> peptides) scored."""

    name = "hlapollo"
    flank_radius_n = 10
    flank_radius_c = 10
    min_peptide_length = 8
    max_peptide_length = 12
    is_allele_dependent = True
    mhc_class = "I"
    supported_species = "human"
    license_tier = "open"  # open override for offline test without license gate

    def __init__(self) -> None:
        self.scored_by_allele: dict[str, set[str]] = {}

    def predict(self, peptides, *, alleles=None, n_flanks=None, c_flanks=None):
        allele_list = list(alleles or [])
        for al in allele_list:
            self.scored_by_allele.setdefault(al, set()).update(peptides)
        results = []
        for pep in peptides:
            preds = [
                _pred_row(pep, al, kind="pMHC_presentation", score=1.25, percentile_rank=0.8)
                for al in allele_list
            ]
            results.append(SimpleNamespace(peptide=pep, preds=preds))
        return results


def test_per_allele_immutable_parquet_append_compact_ids_and_v1_compat(tmp_path):
    """Schema v2 writes one immutable ZSTD Parquet per allele; appending never rewrites existing files (#962)."""
    import pyarrow.parquet as pq

    sequences, metadata, tpm, residuals = _sample_multi_isoform_fixture()
    archive_dir = tmp_path / "v2_archive"
    mf1 = _StubMHCflurryPredictor()

    arch1 = predict_proteome(
        output_dir=archive_dir,
        species="human",
        ensembl_release=115,
        sequences=sequences,
        transcript_metadata=metadata,
        alleles=["HLA-A*02:01"],
        predictors=[mf1],
        lengths=(9,),
        transcript_tpm=tpm,
        transcript_translation=residuals,
        float_precision="float32",
        backend="local",
    )
    assert isinstance(arch1, ProteomeArchive)
    a02_path = archive_dir / "pmhc" / "mhcflurry" / f"{safe_allele_filename('HLA-A*02:01')}.parquet"
    assert a02_path.is_file()
    assert (archive_dir / "alleles.parquet").is_file()

    # Verify ZSTD compression + float32 score columns on disk
    pf_meta = pq.read_metadata(a02_path)
    assert pf_meta.row_group(0).column(0).compression == "ZSTD"
    disk_df = pd.read_parquet(a02_path)
    assert disk_df["mhcflurry_pres_pr"].dtype == np.dtype("float32")
    assert disk_df["mhcflurry_ba"].dtype == np.dtype("float32")

    stat_before = a02_path.stat()

    # Append HLA-B*07:02 with resume=True: HLA-A*02:01 file MUST remain untouched (same mtime & inode)
    mf2 = _StubMHCflurryPredictor()
    arch2 = predict_proteome(
        output_dir=archive_dir,
        species="human",
        ensembl_release=115,
        sequences=sequences,
        transcript_metadata=metadata,
        alleles=["HLA-A*02:01", "HLA-B*07:02"],
        predictors=[mf2],
        lengths=(9,),
        transcript_tpm=tpm,
        transcript_translation=residuals,
        float_precision="float32",
        backend="local",
        resume=True,
    )
    assert isinstance(arch2, ProteomeArchive)
    stat_after = a02_path.stat()
    assert stat_after.st_mtime_ns == stat_before.st_mtime_ns
    assert stat_after.st_ino == stat_before.st_ino

    b07_path = archive_dir / "pmhc" / "mhcflurry" / f"{safe_allele_filename('HLA-B*07:02')}.parquet"
    assert b07_path.is_file()
    # Stub was ONLY called for the newly appended allele
    called_alleles = {al for _, als, _, _ in mf2.calls for al in (als or ())}
    assert called_alleles == {"HLA-B*07:02"}
    assert arch2.manifest["predictors"]["mhcflurry"]["alleles_reused"] == 1
    assert arch2.manifest["predictors"]["mhcflurry"]["alleles_scored"] == 1

    # Selective allele read returns strictly requested allele
    b07_only = arch2.pmhc("mhcflurry", alleles=["HLA-B*07:02"])
    assert set(b07_only["allele"]) == {"HLA-B*07:02"}
    mat_b07 = arch2.materialize_sample_table(alleles=["HLA-B*07:02"])
    assert set(mat_b07["allele"]) == {"HLA-B*07:02"}

    # float16 + compact_ids stores uint32 context_id on disk (keeping affinity >= float32) and restores cleanly
    compact_dir = tmp_path / "v2_compact"
    arch_compact = predict_proteome(
        output_dir=compact_dir,
        species="human",
        ensembl_release=115,
        sequences=sequences,
        transcript_metadata=metadata,
        alleles=["HLA-A*02:01"],
        predictors=[_StubMHCflurryPredictor()],
        lengths=(9,),
        flank_length=15,
        float_precision="float16",
        compact_ids=True,
        backend="local",
    )
    assert isinstance(arch_compact, ProteomeArchive)
    raw_compact = pd.read_parquet(compact_dir / "pmhc" / "mhcflurry" / "HLA-A_02_01.parquet")
    assert "context_id" in raw_compact.columns
    assert "peptide" not in raw_compact.columns
    assert raw_compact["context_id"].dtype == np.dtype("uint32")
    assert raw_compact["mhcflurry_pres_pr"].dtype == np.dtype("float16")
    assert raw_compact["mhcflurry_ba"].dtype == np.dtype("float32")  # nM affinity never overflows float16!

    restored = arch_compact.pmhc("mhcflurry", alleles=["HLA-A*02:01"])
    assert "peptide" in restored.columns and "n_flank" in restored.columns
    assert set(restored["peptide"]) == set(disk_df["peptide"])
    mat_compact = arch_compact.materialize_sample_table(alleles=["HLA-A*02:01"])
    assert "mhcflurry_pres_pr" in mat_compact.columns
    assert mat_compact["mhcflurry_pres_pr"].notna().all()

    # Legacy v1 monolithic archive remains 100% readable via ProteomeArchive & materialize_sample_table
    v1_dir = tmp_path / "legacy_v1"
    (v1_dir / "pmhc").mkdir(parents=True)
    pd.DataFrame({"peptide": ["SIINFEKLA"], "n_flank": ["AAA"], "c_flank": ["BBB"]}).to_parquet(
        v1_dir / "contexts.parquet", index=False
    )
    pd.DataFrame([
        {"peptide": "SIINFEKLA", "allele": "HLA-A*02:01", "mhcprime_score": 0.91, "mhcprime_pr": 0.2},
        {"peptide": "SIINFEKLA", "allele": "HLA-B*07:02", "mhcprime_score": 0.10, "mhcprime_pr": 15.0},
    ]).to_parquet(v1_dir / "pmhc" / "mhcprime.parquet", index=False)
    (v1_dir / "manifest.json").write_text(
        json.dumps({"schema": "topiary.proteome_archive.v1", "predictors": {"mhcprime": {}}}),
        encoding="utf-8",
    )
    v1_arch = ProteomeArchive(v1_dir)
    assert v1_arch.pmhc_predictors() == ["mhcprime"]
    v1_slice = v1_arch.pmhc("mhcprime", alleles=["HLA-A*02:01"])
    assert v1_slice["allele"].tolist() == ["HLA-A*02:01"]
    v1_flat = v1_arch.materialize_sample_table(alleles=["HLA-A*02:01"])
    assert v1_flat["mhcprime_score"].iloc[0] == pytest.approx(0.91)


def _ensure_public_hitlist_genotypes(monkeypatch) -> bool:
    """Use real ``hitlist.mhc_genotypes`` when installed, else install a clean public mock for CI."""
    try:
        import hitlist.mhc_genotypes  # noqa: F401
        return True
    except ImportError:
        pass

    public_lines = {
        "HeLa": SimpleNamespace(
            name="HeLa",
            alleles=("HLA-A*68:02", "HLA-B*15:03", "HLA-C*12:03", "HLA-DRB1*01:02"),
            host_species="Homo sapiens",
            kind="cell_line",
            mhc_null_class_i=False,
            evidence_reference="PMID:23915007",
        ),
        "JY": SimpleNamespace(
            name="JY",
            alleles=("HLA-A*02:01", "HLA-B*07:02", "HLA-C*07:02", "HLA-DRB1*04:04"),
            host_species="Homo sapiens",
            kind="cell_line",
            mhc_null_class_i=False,
            evidence_reference="PMID:31591242",
        ),
        "B16-F10": SimpleNamespace(
            name="B16-F10",
            alleles=("H2-K*b", "H2-D*b"),
            host_species="Mus musculus",
            kind="cell_line",
            mhc_null_class_i=False,
            evidence_reference="C57BL/6 melanoma line",
        ),
    }
    public_strains = {
        "C57BL/6": SimpleNamespace(
            name="C57BL/6",
            alleles=("H2-K*b", "H2-D*b", "H2-AA*b/AB*b"),
            host_species="Mus musculus",
            kind="strain",
            mhc_null_class_i=False,
            evidence_reference="Inbred mouse strain",
        ),
    }

    def _lookup_line(name: str):
        key = name.strip().lower()
        for k, v in public_lines.items():
            if k.lower() == key:
                return v
        return None

    def _lookup_strain(name: str):
        key = name.strip().lower()
        for k, v in public_strains.items():
            if k.lower() == key:
                return v
        return None

    fake_mg = SimpleNamespace(
        lookup_cell_line_genotype=_lookup_line,
        lookup_strain_genotype=_lookup_strain,
        load_reference_mhc_genotypes=lambda: {"cell_lines": public_lines, "strains": public_strains},
    )
    fake_hitlist_pkg = SimpleNamespace(
        mhc_genotypes=fake_mg,
        generate_ms_samples_table=lambda: pd.DataFrame([
            {
                "sample_label": "JY_DIA",
                "mhc_genotype_cell": "JY",
                "acquisition_mode": "DIA",
                "pmid": "31591242",
                "proteomics_accessions": "PXD014017",
            }
        ]),
    )
    monkeypatch.setitem(sys.modules, "hitlist", fake_hitlist_pkg)
    monkeypatch.setitem(sys.modules, "hitlist.mhc_genotypes", fake_mg)
    return False


def test_allele_panels_cell_lines_multi_species_and_cli_listing(monkeypatch, tmp_path, capsys):
    """Verify general public panels, --samples-file config, and removal of hardcoded benchmark cohorts (#962, #969)."""
    from topiary import load_sample_genotypes_file

    _ensure_public_hitlist_genotypes(monkeypatch)
    assert len(GLOBAL100_CLASS1_ALLELES) == 100
    assert len(IEDB27_CLASS2_ALLELES) == 27

    # General public population panels are completely decoupled from internal benchmark cohorts (#969)
    res_c1 = resolve_allele_panels(allele_panels=["broad-human-class1"])
    assert len(res_c1.class1_alleles) == 100
    res_broad = resolve_allele_panels(allele_panels=["broad-human"])
    assert len(res_broad.class1_alleles) == 100
    assert len(res_broad.class2_alleles) == 27
    assert len(res_broad.alleles) == 127

    # Hardcoded internal benchmark cohorts MUST be rejected (#969)
    for removed_panel in ("seqc2", "colo-hcc", "colo829-hcc1395", "nut-carcinoma", "benchmark-cell-lines"):
        with pytest.raises(ValueError, match="Unknown allele panel"):
            resolve_allele_panels(allele_panels=[removed_panel])

    res_composed = resolve_allele_panels(
        allele_panels=["top25-class1", "cell:HeLa", "strain:C57BL/6", "mouse-c57bl6", "dog-common", "macaque-mamu"],
        alleles=["HLA-DQA1*01:01/DQB1*05:01"],
    )
    assert "HLA-A*68:02" in res_composed.class1_alleles
    assert "H2-K*b" in res_composed.class1_alleles
    assert "H2-AA*b/AB*b" in res_composed.class2_alleles
    assert "DLA-88*508:01" in res_composed.class1_alleles
    assert "Mamu-A1*001:01" in res_composed.class1_alleles
    assert "HLA-DQA1*01:01/DQB1*05:01" in res_composed.class2_alleles

    # Config-driven custom sample/cell-line cohorts load cleanly from JSON, YAML, and TSV (#969)
    json_cfg = tmp_path / "samples.json"
    json_cfg.write_text(
        json.dumps({
            "samples": {
                "line_alpha": ["HLA-A*02:01", "HLA-B*07:02"],
                "line_beta": {"alleles": ["HLA-A*01:01", "HLA-B*08:01"]},
            }
        }),
        encoding="utf-8",
    )
    loaded_json = load_sample_genotypes_file(json_cfg)
    assert loaded_json["line_alpha"] == ("HLA-A*02:01", "HLA-B*07:02")
    assert loaded_json["line_beta"] == ("HLA-A*01:01", "HLA-B*08:01")

    tsv_cfg = tmp_path / "samples.tsv"
    tsv_cfg.write_text(
        "sample_name\talleles\ncustom_1\tHLA-A*02:01,HLA-C*07:02\ncustom_2\tHLA-B*44:02\n",
        encoding="utf-8",
    )
    loaded_tsv = load_sample_genotypes_file(tsv_cfg)
    assert loaded_tsv["custom_1"] == ("HLA-A*02:01", "HLA-C*07:02")
    assert loaded_tsv["custom_2"] == ("HLA-B*44:02",)

    # plan_proteome_run ingests samples_file cleanly
    plan = plan_proteome_run(
        species="human",
        sequences={"P1": "AAAAMMMSIINFEKLAVVVVVV"},
        samples_file=tsv_cfg,
        predictors="fast",
        lengths=(9,),
        translation_model="none",
        backend="local",
    )
    assert set(plan.sample_allele_sets.keys()) == {"custom_1", "custom_2"}
    assert "HLA-B*44:02" in plan.alleles

    panels = list_allele_panels()
    assert "mouse-c57bl6" in panels and "dog-common" in panels and "macaque-mamu" in panels
    assert "benchmark-cell-lines" not in panels and "seqc2" not in panels and "nut-carcinoma" not in panels
    rc = topiary_cli_main(["predict-proteome", "--list-allele-panels"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "broad-human" in out and "mouse-c57bl6" in out
    assert "benchmark-cell-lines" not in out


def test_multi_species_class1_class2_compatibility_lengths_and_species_pepsickle(monkeypatch, tmp_path):
    """Multi-species + mixed Class I/II routing, length separation, 1x processing, and non-human Pepsickle (#962)."""
    from topiary.proteome.execution import instantiate_mhctools_predictor

    # Verify non-human Pepsickle receives human_only=False (never hard-coded True!)
    pepsickle_calls: list[bool] = []

    class _RecordingPepsickle:
        def __init__(self, human_only: bool = True) -> None:
            pepsickle_calls.append(human_only)

    import mhctools

    monkeypatch.setattr(mhctools, "Pepsickle", _RecordingPepsickle, raising=False)
    ps_cap = resolve_predictor_capability("pepsickle")
    instantiate_mhctools_predictor(ps_cap, alleles=(), species="human")
    instantiate_mhctools_predictor(ps_cap, alleles=(), species="mouse")
    instantiate_mhctools_predictor(ps_cap, alleles=(), species="dog")
    assert pepsickle_calls == [True, False, False]

    # Compatibility matrix checks across mixed human I + mouse I + human II + NetMHCstabpan HLA-C warning
    mixed_alleles = [
        "HLA-A*02:01",
        "HLA-C*07:02",
        "H2-K*b",
        "HLA-DRB1*01:01",
        "HLA-DQA1*01:01/DQB1*05:01",
    ]
    caps = [
        resolve_predictor_capability(n)
        for n in ("mhcflurry", "mhcprime", "netmhcstabpan", "deepmhciipro-el", "pepsickle")
    ]
    compat = build_allele_compatibility_matrix(caps, mixed_alleles, strict_alleles=False)
    assert set(compat.compatible_alleles_by_predictor["mhcprime"]) == {"HLA-A*02:01", "HLA-C*07:02"}
    assert set(compat.compatible_alleles_by_predictor["mhcflurry"]) == {"HLA-A*02:01", "HLA-C*07:02", "H2-K*b"}
    assert set(compat.compatible_alleles_by_predictor["deepmhciipro-el"]) == {
        "HLA-DRB1*01:01",
        "HLA-DQA1*01:01/DQB1*05:01",
    }
    assert compat.compatible_alleles_by_predictor["pepsickle"] == ()
    assert any("HLA-C" in w for w in compat.warnings)
    assert len(compat.skipped_pairs) > 0

    # strict_alleles=True fails fast on incompatible pairs
    with pytest.raises(ValueError, match="strict_alleles=True"):
        build_allele_compatibility_matrix(caps, mixed_alleles, strict_alleles=True)

    # All-incompatible single predictor raises clearly even without strict_alleles
    with pytest.raises(ValueError, match="None of the requested allele-dependent"):
        build_allele_compatibility_matrix(
            [resolve_predictor_capability("mhcprime")],
            ["H2-K*b", "H2-D*b"],
            strict_alleles=False,
        )

    # End-to-end mixed Class I + Class II + mouse execution with separate class1/class2 lengths & 1x processing
    mf = _StubMHCflurryPredictor()
    mp = _StubHumanOnlyMHCPrimePredictor()
    c2 = _StubClass2DeepMHCIIProPredictor()
    ps = _StubPepsicklePredictor()

    arch = predict_proteome(
        output_dir=tmp_path / "mixed_archive",
        species="human",
        sequences={"P1": "AAAAMMMSIINFEKLAVVVVVVGGGQWERTYIPASDFGHKZZZ"},
        alleles=mixed_alleles,
        predictors=[mf, mp, c2, ps],
        class1_lengths=(9,),
        class2_lengths=(15,),
        flank_length=None,  # auto-promotes to max required (15 from MHCflurry)
        translation_model="none",
        backend="local",
    )
    assert isinstance(arch, ProteomeArchive)
    assert arch.manifest["flank_length"] == 15
    # Human-only MHCPrime never received H2-K*b or Class II alleles, and only scored 9-mers
    assert set(mp.seen_alleles) == {"HLA-A*02:01", "HLA-C*07:02"}
    assert mp.seen_lengths == {9}
    # Class II DeepMHCIIpro only received Class II alleles, only scored 15-mers, with 3-aa flanks
    assert set(c2.seen_alleles) == {"HLA-DRB1*01:01", "HLA-DQA1*01:01/DQB1*05:01"}
    assert c2.seen_lengths == {15}
    assert max(c2.seen_flank_lens) <= 3
    # Processing model Pepsickle ran STRICTLY ONCE across all 5 alleles
    assert ps.calls == 1
    # Class II heterodimer file uses clean safe filename
    dq_file = tmp_path / "mixed_archive" / "pmhc" / "deepmhciipro-el" / "HLA-DQA1_01_01__DQB1_05_01.parquet"
    assert dq_file.is_file()


def test_multi_model_adaptive_per_allele_prefilter_vs_per_peptide(tmp_path):
    """Multi-model per-allele union screens each allele independently without dropping Class II or mutants (#962)."""
    seqs = {
        "P1": "AAAAMMM" + "SIINFEKLA" + "VVVVVV",
        "P2": "DDD" + "YLQPRTFLL" + "KKK" + "ACDDEFGHI" + "RRR",
        "P3": "TTT" + "GILGFVFTL" + "PPP" + "NLVPMVATV" + "QQQ",
    }
    # Model 1 (mhcflurry): YLQPRTFLL passes ONLY on HLA-A*02:01 (rank 0.10 vs 6.0 on B*07:02)
    # Model 2 (mhcprime): rescues GILGFVFTL ONLY on HLA-B*07:02 (rank 0.3 vs 40.0 on A*02:01)
    # Mutant overlay peptide: MVTPEPTID (20 canonical AAs, poor rank 30% in both models, MUST survive unconditionally!)
    mut_df = pd.DataFrame([{"peptide": "MVTPEPTID", "n_flank": "AAA", "c_flank": "BBB"}])

    # Run A: per-allele adaptive union screen
    slow_per_allele = _StubSlowDownstreamPredictor()
    c2_per_allele = _StubClass2DeepMHCIIProPredictor()
    arch_pa = predict_proteome(
        output_dir=tmp_path / "adaptive_per_allele",
        species="human",
        sequences=seqs,
        extra_peptides=mut_df,
        alleles=["HLA-A*02:01", "HLA-B*07:02", "HLA-DRB1*01:01"],
        predictors=[
            _StubMHCflurryPredictor(),
            _StubHumanOnlyMHCPrimePredictor(rescue_peptide_by_allele={"HLA-B*07:02": {"GILGFVFTL"}}),
            slow_per_allele,
            c2_per_allele,
        ],
        prefilter_predictors=["mhcflurry", "mhcprime"],
        prefilter_max_rank=0.5,
        prefilter_scope="per-allele",
        class1_lengths=(9,),
        class2_lengths=(15,),
        calibrate_ranks=False,
        accept_noncommercial=True,
        translation_model="none",
        backend="local",
    )
    assert isinstance(arch_pa, ProteomeArchive)
    # On HLA-A*02:01: YLQPRTFLL (from mhcflurry) + MVTPEPTID (mutant) pass; GILGFVFTL (B*07:02 only!) is NOT scored on A*02:01
    assert "YLQPRTFLL" in slow_per_allele.scored_by_allele["HLA-A*02:01"]
    assert "MVTPEPTID" in slow_per_allele.scored_by_allele["HLA-A*02:01"]
    assert "GILGFVFTL" not in slow_per_allele.scored_by_allele["HLA-A*02:01"]
    # On HLA-B*07:02: GILGFVFTL (rescued by mhcprime!) + MVTPEPTID pass; YLQPRTFLL (A*02:01 only!) is NOT scored on B*07:02
    assert "GILGFVFTL" in slow_per_allele.scored_by_allele["HLA-B*07:02"]
    assert "MVTPEPTID" in slow_per_allele.scored_by_allele["HLA-B*07:02"]
    assert "YLQPRTFLL" not in slow_per_allele.scored_by_allele["HLA-B*07:02"]
    # Verify persisted per-allele Parquet tables agree identically
    a02_saved = set(arch_pa.pmhc("hlapollo", alleles=["HLA-A*02:01"])["peptide"])
    b07_saved = set(arch_pa.pmhc("hlapollo", alleles=["HLA-B*07:02"])["peptide"])
    assert "YLQPRTFLL" in a02_saved and "GILGFVFTL" not in a02_saved
    assert "GILGFVFTL" in b07_saved and "YLQPRTFLL" not in b07_saved
    # Class II allele was NOT dropped by the Class I screen!
    assert "HLA-DRB1*01:01" in c2_per_allele.seen_alleles
    assert "passed_prefilter" in arch_pa.contexts().columns

    # Run B: per-peptide union screen scores the cross-allele union on BOTH alleles (demonstrates real difference!)
    slow_per_pep = _StubSlowDownstreamPredictor()
    predict_proteome(
        output_dir=tmp_path / "adaptive_per_peptide",
        species="human",
        sequences=seqs,
        extra_peptides=mut_df,
        alleles=["HLA-A*02:01", "HLA-B*07:02"],
        predictors=[
            _StubMHCflurryPredictor(),
            _StubHumanOnlyMHCPrimePredictor(rescue_peptide_by_allele={"HLA-B*07:02": {"GILGFVFTL"}}),
            slow_per_pep,
        ],
        prefilter_predictors=["mhcflurry", "mhcprime"],
        prefilter_max_rank=0.5,
        prefilter_scope="per-peptide",
        lengths=(9,),
        calibrate_ranks=False,
        accept_noncommercial=True,
        translation_model="none",
        backend="local",
    )
    assert "GILGFVFTL" in slow_per_pep.scored_by_allele["HLA-A*02:01"]
    assert "YLQPRTFLL" in slow_per_pep.scored_by_allele["HLA-B*07:02"]


def test_additive_somatic_overlays_with_wt_te_inheritance_and_self_flag(tmp_path):
    """Reference proteome + extra_variants + extra_proteins + extra_peptides compose in one run (#962)."""
    sequences, metadata, tpm, residuals = _sample_multi_isoform_fixture()

    # Somatic SNV ProteinFragment: target_intervals=[(7, 8)] marks the single mutated residue 'W'
    mut_frag = ProteinFragment(
        fragment_id="var:KRAS_G12W",
        source_type="variant:reference_effect",
        sequence="AAAAMMMWKLAVVVVVV",  # length 17; index 7 is 'W'
        target_intervals=[(7, 8)],
        transcript_id="ENST00000001.1",
        gene_id="ENSG00000001",
        gene="MAGEA3",
        variant="chr1:100 G>T",
    )
    extra_peps = pd.DataFrame([
        {
            "peptide": "QWERTYKIP",  # novel mutant peptide (20 canonical AAs, does NOT match reference)
            "n_flank": "AAA",
            "c_flank": "VVV",
            "transcript_id": "ENST00000001.1",
            "gene_id": "ENSG00000001",
            "alt_tpm": 15.0,
        },
        {
            "peptide": "YLQPRTFLL",  # coincides with reference proteome!
            "n_flank": "XXX",
            "c_flank": "YYY",
            "transcript_id": "ENST00000004.1",
            "gene_id": "ENSG00000004",
            "alt_tpm": 5.0,
        },
    ])

    arch = predict_proteome(
        output_dir=tmp_path / "overlay_archive",
        species="human",
        ensembl_release=115,
        sequences=sequences,
        transcript_metadata=metadata,
        extra_variants=[mut_frag],
        extra_proteins={"FUSION_BRD4_NUT": "MMMKKKVVVTTTLLLAAA"},
        extra_peptides=extra_peps,
        alleles=["HLA-A*02:01"],
        predictors=[_StubMHCflurryPredictor(), _StubPepsicklePredictor()],
        lengths=(9,),
        transcript_tpm=tpm,
        transcript_translation=residuals,
        prefilter=("mhcflurry", 0.5),
        backend="local",
    )
    assert isinstance(arch, ProteomeArchive)
    ctx = arch.contexts()
    assert {"reference", "somatic_variant", "extra_protein"}.issubset(set(ctx["context_source"]))

    # Novel somatic peptide QWERTYKIP inherited ENST00000001.1 WT translation weight (exp(ln(2)) = 2.0)
    # -> relative_protein_synthesis_rate = 15.0 * 2.0 = 30.0, is_mutant=True, matches_reference_proteome=False
    mut_row = ctx.loc[ctx["peptide"] == "QWERTYKIP"].iloc[0]
    assert bool(mut_row["is_mutant"]) is True
    assert bool(mut_row["always_include"]) is True
    assert bool(mut_row["matches_reference_proteome"]) is False
    assert mut_row[RELATIVE_TRANSLATION_WEIGHT_COLUMN] == pytest.approx(2.0)
    assert mut_row[RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN] == pytest.approx(30.0)

    # Somatic variant fragment peptides overlapping index 7 ('W') survived prefiltering unconditionally!
    ps_peps = set(arch.processing("pepsickle")["peptide"])
    assert "QWERTYKIP" in ps_peps
    assert any("W" in p for p in ps_peps)

    # Overlay peptide that exists in reference proteome is flagged matches_reference_proteome=True
    self_hit = ctx.loc[(ctx["peptide"] == "YLQPRTFLL") & (ctx["n_flank"] == "XXX")].iloc[0]
    assert bool(self_hit["matches_reference_proteome"]) is True

    # Reference peptide SIINFEKLA kept its exact multi-transcript summed peptide_tpm (35.0)
    ref_siin = ctx.loc[(ctx["peptide"] == "SIINFEKLA") & (~ctx["is_mutant"])].iloc[0]
    assert ref_siin[PEPTIDE_TPM_COLUMN] == pytest.approx(35.0)

    # Out-of-core filter on materialize_sample_table(only_mutants=True) returns ONLY mutants
    mut_only = arch.materialize_sample_table(alleles=["HLA-A*02:01"], only_mutants=True)
    assert not mut_only.empty and mut_only["is_mutant"].all()


def test_preset_add_exclude_and_auto_pruning_for_broad_presets():
    """Broad presets auto-prune unused MHC class and honor add_predictors / exclude_predictors."""
    c1_only = [
        c.name
        for c, _ in resolve_predictor_list(
            "proteome-open",
            has_class1_alleles=True,
            has_class2_alleles=False,
            exclude_predictors=["merops", "mhcflurry-no-flank"],
            add_predictors=["mhcflurry-processing"],
        )
    ]
    assert "mhcflurry" in c1_only
    assert "spearmint" in c1_only
    assert "mhcflurry-processing" in c1_only
    assert "merops" not in c1_only
    assert "mhcflurry-no-flank" not in c1_only
    assert "deepmhciipro-el" not in c1_only  # auto-pruned since no Class II alleles
    assert "aegis" not in c1_only

    # Adding an unlicensed predictor like netcleave-i still enforces accept_noncommercial=True
    with pytest.raises(ValueError, match="accept_noncommercial"):
        resolve_predictor_list(
            "proteome-open",
            has_class1_alleles=True,
            has_class2_alleles=False,
            add_predictors=["netcleave-i"],
        )

    both_classes = [
        c.name
        for c, _ in resolve_predictor_list(
            "proteome-open",
            has_class1_alleles=True,
            has_class2_alleles=True,
        )
    ]
    assert "mhcflurry" in both_classes and "deepmhciipro-el" in both_classes and "aegis" in both_classes


class _StubGenotypeAwareMHCflurry:
    """Faithful mirror of mhctools.MHCflurry: no alleles= kwarg on predict(), has for_genotype() + presentation_allele_mode."""

    name = "mhcflurry"
    flank_radius_n = 15
    flank_radius_c = 15
    min_peptide_length = 8
    max_peptide_length = 15
    is_allele_dependent = True
    mhc_class = "I"
    license_tier = "open"
    supports_haplotype_mode = True
    max_haplotype_alleles = 6

    def __init__(self, alleles=("HLA-A*02:01", "HLA-B*07:02"), presentation_allele_mode="auto") -> None:
        self.alleles = list(alleles)
        self.presentation_allele_mode = presentation_allele_mode
        self.call_log: list[tuple[tuple[str, ...], str]] = []

    def for_genotype(self, alleles):
        view = _StubGenotypeAwareMHCflurry(alleles=list(alleles), presentation_allele_mode=self.presentation_allele_mode)
        view.call_log = self.call_log  # share audit log across views
        return view

    def predict(self, peptides, n_flanks=None, c_flanks=None):
        self.call_log.append((tuple(self.alleles), self.presentation_allele_mode))
        results = []
        for pep in peptides:
            preds = []
            if self.presentation_allele_mode == "haplotype":
                # Joint haplotype presentation boosts score vs single-allele and picks winning allele!
                winner = self.alleles[0]
                joint_score = 0.88 if len(self.alleles) > 1 else 0.55
                joint_pr = 0.15 if len(self.alleles) > 1 else 1.2
                preds.append(_pred_row(pep, winner, kind="pMHC_presentation", score=joint_score, percentile_rank=joint_pr))
            else:
                for al in self.alleles:
                    sc = 0.60 if "A*02:01" in al else 0.30
                    pr = 0.80 if "A*02:01" in al else 4.50
                    preds.append(_pred_row(pep, al, kind="pMHC_presentation", score=sc, percentile_rank=pr))
                    preds.append(_pred_row(pep, al, kind="pMHC_affinity", value=120.0, percentile_rank=0.90))
            results.append(SimpleNamespace(peptide=pep, preds=preds))
        return results


def test_haplotype_allele_set_mode_vs_per_allele_and_for_genotype_views(tmp_path):
    """Haplotype-aware models emit per-allele tables under pmhc/ AND distinct joint genotype tables under haplotype/."""
    stub = _StubGenotypeAwareMHCflurry(
        alleles=("HLA-A*01:01", "HLA-A*02:01", "HLA-B*07:02", "HLA-B*08:01"),
        presentation_allele_mode="auto",
    )
    arch = predict_proteome(
        output_dir=tmp_path / "hap_archive",
        species="human",
        sequences={"P1": "AAAAMMMSIINFEKLAVVVVVV"},
        allele_sets={
            "sample_A": ["HLA-A*02:01", "HLA-B*07:02"],
            "sample_B": ["HLA-A*01:01", "HLA-B*08:01"],
        },
        predictors=[stub],
        lengths=(9,),
        translation_model="none",
        backend="local",
    )
    assert isinstance(arch, ProteomeArchive)

    # Per-allele scoring batches identical-delta alleles in presentation_allele_mode='per_allele'
    # so the processing network runs once per allele batch instead of N_alleles times (#1050)
    per_allele_calls = [(als, mode) for als, mode in stub.call_log if mode == "per_allele"]
    haplotype_calls = [(als, mode) for als, mode in stub.call_log if mode == "haplotype"]
    assert len(per_allele_calls) == 1
    assert set(per_allele_calls[0][0]) == {"HLA-A*01:01", "HLA-A*02:01", "HLA-B*07:02", "HLA-B*08:01"}
    assert len(haplotype_calls) == 2
    assert {len(als) for als, _ in haplotype_calls} == {2}

    # Per-allele files exist for all 4 alleles, and joint haplotype files exist for both samples
    assert set(arch.pmhc_alleles("mhcflurry")) == {"HLA-A*01:01", "HLA-A*02:01", "HLA-B*07:02", "HLA-B*08:01"}
    assert arch.haplotype_predictors() == ["mhcflurry"]

    hap_a = arch.haplotype("mhcflurry", samples=["sample_A"])
    assert not hap_a.empty
    assert hap_a["sample_name"].unique().tolist() == ["sample_A"]
    assert hap_a["allele_set"].unique().tolist() == ["HLA-A*02:01,HLA-B*07:02"]
    # Joint haplotype score (0.88) differs cleanly from single-allele score (0.60 / 0.30)!
    assert hap_a["mhcflurry_haplotype_pres"].iloc[0] == pytest.approx(0.88, rel=1e-4)
    pmhc_a02 = arch.pmhc("mhcflurry", alleles=["HLA-A*02:01"])
    assert pmhc_a02["mhcflurry_pres"].iloc[0] == pytest.approx(0.60, rel=1e-4)

    # samples.parquet recorded both genotypes, and materialize_sample_table(sample_name=...) joins both
    samples_df = arch.samples()
    assert samples_df is not None and set(samples_df["sample_name"]) == {"sample_A", "sample_B"}
    flat_a = arch.materialize_sample_table(sample_name="sample_A")
    assert set(flat_a["allele"]) == {"HLA-A*02:01", "HLA-B*07:02"}
    assert "mhcflurry_haplotype_pres" in flat_a.columns
    assert "mhcflurry_pres" in flat_a.columns
    assert flat_a["mhcflurry_haplotype_pres"].iloc[0] == pytest.approx(0.88, rel=1e-4)


def test_cell_line_genotypes_from_hitlist_and_reference_expression(monkeypatch, tmp_path, capsys):
    """Public cell-line HLA genotypes delegate strictly to hitlist and attach reference RNA TPM with provenance."""
    from topiary import list_cell_lines, resolve_cell_line_profile

    _ensure_public_hitlist_genotypes(monkeypatch)

    hela = resolve_cell_line_profile("HeLa")
    assert hela.genotype_source == "hitlist.mhc_genotypes"
    assert "HLA-A*68:02" in hela.class1_alleles
    assert "HLA-DRB1*01:02" in hela.class2_alleles
    b16 = resolve_cell_line_profile("B16-F10")
    assert "H2-K*b" in b16.class1_alleles
    panel_res = resolve_allele_panels(allele_panels=["cell:HeLa", "strain:C57BL/6"])
    assert "HLA-A*68:02" in panel_res.class1_alleles
    assert "H2-K*b" in panel_res.class1_alleles

    # CLI --list-cell-lines lists public cell lines from hitlist
    assert "HeLa" in list_cell_lines()
    rc = topiary_cli_main(["predict-proteome", "--list-cell-lines"])
    assert rc == 0
    assert "HeLa" in capsys.readouterr().out

    # Single public cell-line run automatically attaches cell-line reference gene TPM + runs joint haplotype scoring
    import topiary.proteome.alleles as alleles_mod

    monkeypatch.setattr(
        alleles_mod,
        "load_cell_line_expression_batch",
        lambda names: {
            name: {
                "gene": ({"ENSG00000001": 88.5}, {"source": "oncoref:hpa_cell_line_rna", "cell_line_matched": "HeLa", "n_genes": 1}),
                "transcript": (None, {"source": None}),
            }
            for name in names
        },
    )
    monkeypatch.setattr(
        alleles_mod,
        "load_cell_line_bulk_proteomics",
        lambda name, *, source=None: (None, {"source": None}),
    )
    stub = _StubGenotypeAwareMHCflurry(alleles=hela.class1_alleles)
    arch = predict_proteome(
        output_dir=tmp_path / "hela_archive",
        species="human",
        sequences={"P1": "AAAAMMMSIINFEKLAVVVVVV"},
        transcript_metadata=pd.DataFrame([
            {
                "protein_id": "P1",
                "transcript_id": "ENST00000001.1",
                "gene_id": "ENSG00000001",
                "gene_symbol": "MAGEA3",
                "biotype": "protein_coding",
                "orf_source": "ensembl",
            }
        ]),
        cell_lines=["HeLa"],
        predictors=[stub],
        lengths=(9,),
        translation_model="none",
        backend="local",
    )
    assert isinstance(arch, ProteomeArchive)
    ctx = arch.contexts()
    assert np.allclose(ctx["gene_tpm"], 88.5)
    assert (ctx["gene_expression_provenance"] == "cell_line_reference").all()
    assert (ctx["cell_line_expression_source"] == "oncoref:hpa_cell_line_rna").all()
    hap_hela = arch.haplotype("mhcflurry", samples=["HeLa"])
    assert not hap_hela.empty
    assert len(hap_hela["allele_set"].iloc[0].split(",")) == len(hela.class1_alleles)


def test_predict_cell_line_reuse_archives_and_matching_haplotype_dedup(monkeypatch, tmp_path):
    """predict_cell_line() + reuse_archives reuses per-allele, processing, and matching-genotype haplotypes (#962)."""
    from topiary import predict_cell_line, resolve_cell_line_profile

    _ensure_public_hitlist_genotypes(monkeypatch)
    import topiary.proteome.alleles as alleles_mod

    monkeypatch.setattr(
        alleles_mod,
        "load_cell_line_expression_batch",
        lambda names: {
            name: {
                "gene": ({"ENSG00000001": 42.0}, {"source": "hitlist.line_expression", "expression_backend": "packaged_csv", "n_genes": 1}),
                "transcript": (None, {"source": None}),
            }
            for name in names
        },
    )
    monkeypatch.setattr(
        alleles_mod,
        "load_cell_line_bulk_proteomics",
        lambda name, *, source=None: (None, {"source": None}),
    )

    seqs = {"P1": "AAAAMMMSIINFEKLAVVVVVV"}
    meta = pd.DataFrame([
        {
            "protein_id": "P1",
            "transcript_id": "ENST00000001.1",
            "gene_id": "ENSG00000001",
            "gene_symbol": "MAGEA3",
            "biotype": "protein_coding",
            "orf_source": "ensembl",
        }
    ])

    # Run 1: build base archive with 2 alleles + processing + duplicate-genotype samples
    stub1 = _StubGenotypeAwareMHCflurry(alleles=("HLA-A*02:01", "HLA-B*07:02"))
    ps1 = _StubPepsicklePredictor()
    base_dir = tmp_path / "base_archive"
    arch1 = predict_proteome(
        output_dir=base_dir,
        species="human",
        sequences=seqs,
        transcript_metadata=meta,
        allele_sets={
            "clone_A": ["HLA-A*02:01", "HLA-B*07:02"],
            "clone_B": ["HLA-B*07:02", "HLA-A*02:01"],  # same genotype in reversed order!
        },
        predictors=[stub1, ps1],
        lengths=(9,),
        translation_model="none",
        backend="local",
    )
    assert isinstance(arch1, ProteomeArchive)
    hap_calls_1 = [als for als, mode in stub1.call_log if mode == "haplotype"]
    assert len(hap_calls_1) == 1
    assert ps1.calls == 1
    assert arch1.haplotype("mhcflurry", samples=["clone_B"])["sample_name"].unique().tolist() == ["clone_B"]
    assert arch1.manifest["haplotype_predictors"]["mhcflurry"]["haplotype_reuse"]["clone_B"]["reused_from_sample"] == "clone_A"

    # Run 2: brand-new output_dir reusing base_dir for a new sample name with the SAME genotype -> 0 model calls!
    stub2 = _StubGenotypeAwareMHCflurry(alleles=("HLA-A*02:01", "HLA-B*07:02"))
    ps2 = _StubPepsicklePredictor()
    reuse_dir = tmp_path / "reuse_exact"
    arch2 = predict_proteome(
        output_dir=reuse_dir,
        species="human",
        sequences=seqs,
        transcript_metadata=meta,
        allele_sets={"patient_clone": ["HLA-A*02:01", "HLA-B*07:02"]},
        predictors=[stub2, ps2],
        lengths=(9,),
        translation_model="none",
        reuse_archives=[base_dir],
        backend="local",
    )
    assert isinstance(arch2, ProteomeArchive)
    assert stub2.call_log == []
    assert ps2.calls == 0
    assert arch2.manifest["predictors"]["mhcflurry"]["alleles_reused"] == 2
    assert arch2.manifest["predictors"]["mhcflurry"]["alleles_scored"] == 0
    assert arch2.manifest["haplotype_predictors"]["mhcflurry"]["samples_reused"] == 1
    assert arch2.manifest["haplotype_predictors"]["mhcflurry"]["samples_scored"] == 0
    assert str(base_dir.resolve()) in arch2.provenance["reuse_archives"]

    # Run 3: multi-archive reuse for public cell line JY (reusing processing + A*02:01 + B*07:02 from base_dir,
    # scoring ONLY JY's remaining Class I allele(s) + new Class I haplotype!)
    jy_profile = resolve_cell_line_profile("JY")
    jy_alleles = jy_profile.class1_alleles
    shared_with_base = [a for a in jy_alleles if a in ("HLA-A*02:01", "HLA-B*07:02")]
    assert len(shared_with_base) == 2

    stub3 = _StubGenotypeAwareMHCflurry(alleles=jy_alleles)
    ps3 = _StubPepsicklePredictor()
    jy_dir = tmp_path / "jy_from_api"
    arch3 = predict_cell_line(
        "JY",
        output_dir=jy_dir,
        reuse_archives=[base_dir],
        sequences=seqs,
        transcript_metadata=meta,
        predictors=[stub3, ps3],
        lengths=(9,),
        translation_model="none",
        backend="local",
    )
    assert isinstance(arch3, ProteomeArchive)
    assert ps3.calls == 0
    per_al_scored = [als[0] for als, mode in stub3.call_log if mode == "per_allele"]
    for shared_al in shared_with_base:
        assert shared_al not in per_al_scored
    assert len(per_al_scored) == len(jy_alleles) - len(shared_with_base)
    assert arch3.manifest["predictors"]["mhcflurry"]["alleles_reused"] == len(shared_with_base)
    assert arch3.manifest["predictors"]["mhcflurry"]["alleles_scored"] == len(jy_alleles) - len(shared_with_base)
    hap_calls_3 = [als for als, mode in stub3.call_log if mode == "haplotype"]
    assert len(hap_calls_3) == 1
    assert len(hap_calls_3[0]) == len(jy_alleles)

    # One-liner archive.cell_line("JY") joins per-allele, haplotype, processing, and expression across JY's alleles
    flat_jy = arch3.cell_line("JY")
    assert set(jy_alleles).issubset(set(flat_jy["allele"]))
    assert set(flat_jy["allele"]) == set(jy_profile.alleles)
    assert "mhcflurry_haplotype_pres" in flat_jy.columns
    assert "pepsickle_human_cterm" in flat_jy.columns
    assert np.allclose(flat_jy["gene_tpm"], 42.0)
    assert arch3.provenance["alleles"]["cell_lines"]["JY"]["genotype_source"] == "hitlist.mhc_genotypes"
    assert arch3.provenance["expression"]["cell_line_reference"]["source"] == "hitlist.line_expression"


def test_hitlist_dia_ligands_provenance_and_describe_cell_line(monkeypatch, tmp_path, capsys):
    """Hitlist DIA/DDA MS study discovery, honest unbuilt-bundle provenance, and ligand attachment (#962)."""
    from topiary import (
        describe_cell_line,
        load_hitlist_cell_line_ligands,
        lookup_hitlist_cell_line_ms_studies,
        predict_cell_line,
    )
    import topiary.proteome.alleles as alleles_mod

    has_real_hitlist = _ensure_public_hitlist_genotypes(monkeypatch)

    # 1. Live curated study inventory via hitlist.generate_ms_samples_table() when installed
    if has_real_hitlist:
        jy_ms = lookup_hitlist_cell_line_ms_studies("JY")
        assert jy_ms["source"] == "hitlist.ms_samples"
        assert jy_ms["n_studies"] > 0
        assert jy_ms["n_dia_studies"] > 0
        assert len(jy_ms["dia_pmids"]) > 0
        jy_desc = describe_cell_line("JY")
        assert jy_desc.hitlist_dia_studies > 0
        assert jy_desc.genotype_source == "hitlist.mhc_genotypes"

    # CLI --describe-cell-line runs cleanly on public cell line JY
    rc = topiary_cli_main(["predict-proteome", "--describe-cell-line", "JY"])
    assert rc == 0
    desc_out = capsys.readouterr().out
    assert "Cell line: JY" in desc_out
    assert "Genotype source: hitlist.mhc_genotypes" in desc_out
    assert "Hitlist MS immunopeptidomics:" in desc_out

    # 2. Honest provenance when no local Hitlist bundle exists (never fabricates False flags!)
    fake_no_bundle = SimpleNamespace(
        latest_bundle=lambda: None,
        generate_ms_samples_table=lambda: pd.DataFrame([
            {
                "sample_label": "JY_DIA",
                "mhc_genotype_cell": "JY",
                "acquisition_mode": "DIA",
                "pmid": "31591242",
                "proteomics_accessions": "PXD014017",
            }
        ]),
    )
    orig_import = alleles_mod.importlib.import_module
    monkeypatch.setattr(
        alleles_mod.importlib,
        "import_module",
        lambda name, *a, **kw: fake_no_bundle if name == "hitlist" else orig_import(name, *a, **kw),
    )

    lig_none, meta_unbuilt = load_hitlist_cell_line_ligands("JY")
    assert lig_none is None
    assert meta_unbuilt["status"] == "bundle_not_built"
    assert meta_unbuilt["curated_ms_studies"]["n_dia_studies"] == 1

    arch_unbuilt = predict_cell_line(
        "JY",
        output_dir=tmp_path / "unbuilt_hitlist",
        sequences={"P1": "AAAAMMMSIINFEKLAVVVVVV"},
        predictors=[_StubGenotypeAwareMHCflurry(alleles=("HLA-A*02:01",))],
        lengths=(9,),
        translation_model="none",
        use_cell_line_expression=False,
        attach_hitlist_ligands=True,
        backend="local",
    )
    assert isinstance(arch_unbuilt, ProteomeArchive)
    assert arch_unbuilt.hitlist_ligands() is None
    assert "hitlist_dia_observed" not in arch_unbuilt.contexts().columns
    assert arch_unbuilt.provenance["hitlist_ligands"]["JY"]["status"] == "bundle_not_built"

    # 3. Local Hitlist bundle with DIA + DDA observed ligands attaches cleanly & supports DIA-only filtering
    bundle_dir = tmp_path / "mock_hitlist_bundle"
    bundle_dir.mkdir()
    mock_ms_rows = pd.DataFrame([
        {
            "peptide": "SIINFEKLA",
            "cell_line_name": "JY",
            "acquisition_mode": "DIA",
            "pmid": "31591242",
        },
        {
            "peptide": "AMMMSSIIN",
            "cell_line_name": "JY",
            "acquisition_mode": "DDA",
            "pmid": "30000001",
        },
        {
            "peptide": "MMMSIINFE",
            "cell_line_name": "JY",
            "acquisition_mode": "DDA",
            "pmid": "30000001",
        },
        {
            "peptide": "OTHERPEPT",
            "cell_line_name": "HeLa",
            "acquisition_mode": "DIA",
            "pmid": "99999999",
        },
    ])
    fake_with_bundle = SimpleNamespace(
        latest_bundle=lambda: bundle_dir,
        generate_ms_samples_table=lambda: pd.DataFrame([
            {
                "sample_label": "JY_DIA",
                "mhc_genotype_cell": "JY",
                "acquisition_mode": "DIA",
                "pmid": "31591242",
                "proteomics_accessions": "PXD014017",
            }
        ]),
        load_ms_dataset=lambda bundle=None, mhc_class=None, with_sample_context=True: mock_ms_rows.copy(),
    )
    monkeypatch.setattr(
        alleles_mod.importlib,
        "import_module",
        lambda name, *a, **kw: fake_with_bundle if name == "hitlist" else orig_import(name, *a, **kw),
    )

    arch_all = predict_cell_line(
        "JY",
        output_dir=tmp_path / "hitlist_all_modes",
        sequences={"P1": "AAAAMMMSIINFEKLAVVVVVV"},
        predictors=[_StubGenotypeAwareMHCflurry(alleles=("HLA-A*02:01",))],
        lengths=(9,),
        translation_model="none",
        use_cell_line_expression=False,
        attach_hitlist_ligands=True,
        hitlist_bundle=bundle_dir,
        backend="local",
    )
    assert isinstance(arch_all, ProteomeArchive)
    ctx_all = arch_all.contexts()
    siin = ctx_all.loc[ctx_all["peptide"] == "SIINFEKLA"].iloc[0]
    mmm = ctx_all.loc[ctx_all["peptide"] == "MMMSIINFE"].iloc[0]
    assert bool(siin["hitlist_ms_observed"]) is True
    assert bool(siin["hitlist_dia_observed"]) is True
    assert bool(siin["hitlist_dda_observed"]) is False
    assert siin["hitlist_pmids"] == "31591242"
    assert bool(mmm["hitlist_ms_observed"]) is True
    assert bool(mmm["hitlist_dia_observed"]) is False
    assert bool(mmm["hitlist_dda_observed"]) is True
    lig_table = arch_all.hitlist_ligands()
    assert lig_table is not None and "OTHERPEPT" not in set(lig_table["peptide"])

    # DIA-only filter drops DDA-only peptide MMMSIINFE (asserting real difference!)
    arch_dia = predict_cell_line(
        "JY",
        output_dir=tmp_path / "hitlist_dia_only",
        sequences={"P1": "AAAAMMMSIINFEKLAVVVVVV"},
        predictors=[_StubGenotypeAwareMHCflurry(alleles=("HLA-A*02:01",))],
        lengths=(9,),
        translation_model="none",
        use_cell_line_expression=False,
        attach_hitlist_ligands=True,
        hitlist_bundle=bundle_dir,
        hitlist_acquisition_modes=["DIA"],
        backend="local",
    )
    assert isinstance(arch_dia, ProteomeArchive)
    ctx_dia = arch_dia.contexts()
    assert bool(ctx_dia.loc[ctx_dia["peptide"] == "SIINFEKLA", "hitlist_dia_observed"].iloc[0]) is True
    assert bool(ctx_dia.loc[ctx_dia["peptide"] == "MMMSIINFE", "hitlist_ms_observed"].iloc[0]) is False
    assert arch_dia.provenance["hitlist_ligands"]["JY"]["n_dia_peptides"] == 1


def test_storage_target_parsing_runplz_descriptors_and_transfer_warnings(monkeypatch, tmp_path):
    """Cloud URI parsing, runplz.storage volume/output descriptors, and egress transfer warnings (#964)."""
    from topiary import is_cloud_storage_uri, parse_storage_target
    from topiary.proteome import build_runplz_storage_spec, check_storage_transfer_warnings

    assert not is_cloud_storage_uri(tmp_path)
    for uri in (
        "s3://my-bucket/proteome",
        "r2://my-bucket/proteome",
        "gs://my-bucket/proteome",
        "b2://my-bucket/proteome",
        "shared://cluster-nfs/proteome",
        "modal://proteome-vol/e115",
    ):
        assert is_cloud_storage_uri(uri)
        parsed = parse_storage_target(uri, endpoint_url="https://ep.example", storage_profile="prod")
        assert parsed.is_cloud is True
        assert parsed.bucket_or_volume is not None
        assert parsed.endpoint_url == "https://ep.example"
        assert parsed.storage_profile == "prod"

    with pytest.raises(ValueError, match="bucket"):
        parse_storage_target("s3:///missing-bucket")

    # Mock runplz.storage + runplz.storage.planning to verify descriptors & egress warnings
    fake_storage = SimpleNamespace(
        ref=lambda uri, **kw: {"kind": "ref", "uri": uri, **kw},
        volume=lambda ref_obj, **kw: {"kind": "volume", "ref": ref_obj, **kw},
        output=lambda uri, **kw: {"kind": "output", "uri": uri, **kw},
    )
    fake_planning = SimpleNamespace(
        plan_transfers=lambda **kw: SimpleNamespace(
            warnings=["Bucket us-west-2 differs from compute us-east-1"],
            transfers=[
                SimpleNamespace(
                    cost_class="cross_region",
                    strategy="publish",
                    blocked=False,
                    destination_uri="s3://my-bucket/proteome",
                    source_uri="",
                )
            ],
        )
    )
    monkeypatch.setitem(sys.modules, "runplz.storage", fake_storage)
    monkeypatch.setitem(sys.modules, "runplz.storage.planning", fake_planning)

    r2_target = parse_storage_target("r2://my-bucket/proteome", endpoint_url="https://acct.r2.example")
    dtu_tar = tmp_path / "netmhcpan.tar.gz"
    dtu_tar.write_bytes(b"tar")
    spec_eph = build_runplz_storage_spec(
        r2_target, contexts_dir=tmp_path, dtu_tarball=dtu_tar, keep_prefilter_scores=False
    )
    assert spec_eph["mode"] == "runplz_object_store"
    assert spec_eph["volumes"]["/inputs/contexts"]["access"] == "ro"
    assert spec_eph["volumes"]["/inputs/contexts"]["mode"] == "stage"
    assert spec_eph["volumes"]["/inputs/dtu"]["access"] == "ro"
    assert spec_eph["prefilter_retention"] == "ephemeral"
    assert spec_eph["prefilter_outputs"][0]["retention"] == "ephemeral"

    spec_perm = build_runplz_storage_spec(r2_target, keep_prefilter_scores=True)
    assert spec_perm["prefilter_retention"] == "retain"
    assert spec_perm["prefilter_outputs"][0]["retention"] == "retain"

    warns = check_storage_transfer_warnings(r2_target, backend="gcp")
    assert any("us-west-2" in w for w in warns)
    assert any("egress" in w.lower() for w in warns)

    # plan_proteome_run surfaces transfer warnings in to_dict() and format_summary()
    monkeypatch.setitem(
        sys.modules,
        "runplz",
        SimpleNamespace(resolve_backend=lambda backend="auto", **kw: "gcp"),
    )
    plan = plan_proteome_run(
        species="human",
        sequences={"P1": "AAAAMMMSIINFEKLAVVVVVV"},
        alleles=["HLA-A*02:01"],
        predictors="fast",
        lengths=(9,),
        translation_model="none",
        backend="gcp",
        output_dir="s3://my-bucket/proteome",
    )
    assert len(plan.transfer_warnings) >= 1
    assert "Storage transfer warning:" in plan.format_summary()


def test_small_job_local_fast_path_auto_vs_explicit_cloud_backend(monkeypatch):
    """backend='auto' keeps tiny jobs in-process, while explicit cloud backends or large jobs dispatch remotely (#964)."""
    from topiary import should_use_local_fast_path

    monkeypatch.setitem(
        sys.modules,
        "runplz",
        SimpleNamespace(resolve_backend=lambda backend="auto", **kw: "modal" if backend == "auto" else backend),
    )

    # Tiny somatic job under backend='auto' triggers local fast-path
    small_plan = plan_proteome_run(
        species="human",
        sequences={"P1": "AAAAMMMSIINFEKLAVVVVVV"},
        alleles=["HLA-A*02:01"],
        predictors="fast",
        lengths=(9,),
        translation_model="none",
        backend="auto",
    )
    assert small_plan.local_fast_path_applied is True
    assert small_plan.backend_resolution["execution_mode"] == "in_process"
    assert small_plan.backend_resolution["resolved_backend"] == "local"

    # Explicit backend='modal' NEVER downgrades to local even on a tiny job!
    explicit_plan = plan_proteome_run(
        species="human",
        sequences={"P1": "AAAAMMMSIINFEKLAVVVVVV"},
        alleles=["HLA-A*02:01"],
        predictors="fast",
        lengths=(9,),
        translation_model="none",
        backend="modal",
    )
    assert explicit_plan.local_fast_path_applied is False
    assert explicit_plan.backend_resolution["execution_mode"] == "runplz"
    assert explicit_plan.backend_resolution["runplz_backend"] == "modal"

    # Large workload under backend='auto' stays on cloud!
    use_local, reason = should_use_local_fast_path(
        n_contexts=500_000,
        n_alleles=100,
        capabilities=[resolve_predictor_capability("mhcflurry")],
        backend_resolution={"requested_backend": "auto", "execution_mode": "runplz", "runplz_backend": "modal"},
    )
    assert use_local is False
    assert "cloud threshold" in reason


def test_colocate_pepsickle_on_gpu_and_target_duration_sharding():
    """Target-duration auto-sharding distinguishes GPU vs high-fanout CPU vs allele-invariant waves (#964)."""
    from topiary.proteome import build_wave_schedule

    caps = [
        resolve_predictor_capability("mhcprime"),
        resolve_predictor_capability("pepsickle"),
        resolve_predictor_capability("hlapollo"),
    ]
    sep_waves = build_wave_schedule(caps, colocate_pepsickle_on_gpu=False)
    assert "proc_cpu" in sep_waves and "pepsickle" in sep_waves["proc_cpu"]

    coloc_waves = build_wave_schedule(caps, colocate_pepsickle_on_gpu=True)
    assert "proc_cpu" not in coloc_waves
    assert "pepsickle" in coloc_waves["torch_pmhc_gpu"]

    # Auto target-duration sharding (shard_size=None)
    specs = {
        s.wave_name: s
        for s in build_runplz_wave_specs(
            {
                "mhcflurry_gpu": ("mhcflurry",),
                "hlapollo_cpu": ("hlapollo",),
                "proc_cpu": ("pepsickle",),
            },
            n_inputs=200_000,
            n_alleles=20,
            target_shard_seconds=300.0,
        )
    }
    assert specs["mhcflurry_gpu"].shard_items >= 250_000
    assert specs["mhcflurry_gpu"].max_concurrency <= 24
    assert 5_000 <= specs["hlapollo_cpu"].shard_items <= 25_000
    assert specs["hlapollo_cpu"].n_shards > specs["mhcflurry_gpu"].n_shards
    assert specs["hlapollo_cpu"].shard_unit == "allele_length_chunk"
    # proc_cpu is allele-invariant: sharded on 200k contexts (1 shard), NOT 200k x 20!
    assert specs["proc_cpu"].n_shards == 1


def test_runplz_4stage_dag_concurrent_map_retries_vm_pool_and_partial_failure(monkeypatch, tmp_path, capsys):
    """4-stage runplz DAG uses fn.spawn/gather + fn.map + Retries + VM reuse_workers + isolated shard failures (#964)."""
    import threading
    import time
    from topiary import dispatch_runplz_dag, inspect_proteome_status
    from topiary.proteome.archive import pmhc_allele_parquet_path, write_parquet_atomic

    recorded: dict[str, Any] = {
        "function_kwargs": [],
        "bind_calls": [],
        "reuse_workers_entered": 0,
        "cal_spawned": 0,
        "gather_called": 0,
        "map_calls": [],
        "active_waves": 0,
        "peak_concurrent_waves": 0,
    }
    lock = threading.Lock()

    class _FakeRetries:
        def __init__(self, *, max_retries=0, memory_multiplier=2.0, timeout_multiplier=1.5):
            self.max_retries = max_retries
            self.memory_multiplier = memory_multiplier
            self.timeout_multiplier = timeout_multiplier

    class _FakeShardResult:
        def __init__(self, index, value=None, error=None, attempts=1):
            self.index = index
            self.value = value
            self.error = error
            self.attempts = attempts
            self.ok = error is None

    class _FakeImage:
        @classmethod
        def from_registry(cls, base):
            return cls()

        def pip_install(self, *pkgs):
            return self

        def env(self, env_map):
            return self

    class _FakeFunction:
        def __init__(self, fn, kwargs):
            self._fn = fn
            self._kwargs = kwargs

        def spawn(self, payload):
            recorded["cal_spawned"] += 1
            return SimpleNamespace(payload=payload, fn=self._fn)

        def map(self, payloads, *, max_concurrency=None, return_exceptions=False):
            stage = self._kwargs.get("stage", "")
            recorded["map_calls"].append((stage, len(payloads), max_concurrency, return_exceptions))
            with lock:
                recorded["active_waves"] += 1
                recorded["peak_concurrent_waves"] = max(
                    recorded["peak_concurrent_waves"], recorded["active_waves"]
                )
            time.sleep(0.05)  # allow sibling wave thread to overlap cleanly!
            results = []
            try:
                for idx, payload in enumerate(payloads):
                    # Inject a single-shard failure on hlapollo shard 0; sibling shard 1 MUST still succeed!
                    if payload.get("wave_name") == "hlapollo_cpu" and idx == 0:
                        results.append(
                            _FakeShardResult(idx, error=RuntimeError("Simulated OOM on shard 0"), attempts=3)
                        )
                        continue
                    out_dir = Path(payload["shard_output_dir"])
                    ctx = pd.read_parquet(payload["shard_contexts_path"])
                    pred_stats = {}
                    for pname in payload["predictors"]:
                        for al in payload["alleles"]:
                            al_df = pd.DataFrame({
                                "peptide": ctx["peptide"].tolist(),
                                "allele": [al] * len(ctx),
                                f"{pname}_score": [0.9] * len(ctx),
                                f"{pname}_pr": [0.4] * len(ctx),
                            })
                            write_parquet_atomic(al_df, pmhc_allele_parquet_path(out_dir, pname, al))
                        pred_stats[pname] = {"n_scored": len(ctx), "n_reused": 0}
                    results.append(
                        _FakeShardResult(
                            idx,
                            value={"wave_name": payload["wave_name"], "predictors": pred_stats},
                            attempts=1,
                        )
                    )
            finally:
                with lock:
                    recorded["active_waves"] -= 1
            return results

    class _FakePoolCtx:
        def __enter__(self):
            recorded["reuse_workers_entered"] += 1
            return self

        def __exit__(self, *exc):
            return False

    class _FakeApp:
        def __init__(self, name="app"):
            self.name = name

        def function(self, **kwargs):
            recorded["function_kwargs"].append(kwargs)
            return lambda fn: _FakeFunction(fn, kwargs)

        def bind(self, backend, **kwargs):
            recorded["bind_calls"].append((backend, kwargs))
            return self

        def reuse_workers(self):
            return _FakePoolCtx()

    def _fake_gather(futs, *, return_exceptions=False):
        recorded["gather_called"] += 1
        return [{"predictor": f.payload["predictor"], "calibrated_rows": 100} for f in futs]

    fake_storage = SimpleNamespace(
        ref=lambda uri, **kw: {"ref": uri, **kw},
        volume=lambda r, **kw: {"vol": r, **kw},
        output=lambda uri, **kw: {"out": uri, **kw},
    )
    fake_monitor = SimpleNamespace(
        group_status=lambda gid: {"group_id": gid, "jobs": [{"state": "succeeded"}]},
    )
    fake_runplz = SimpleNamespace(
        App=_FakeApp,
        Image=_FakeImage,
        Retries=_FakeRetries,
        gather=_fake_gather,
        storage=fake_storage,
        resolve_backend=lambda backend="auto", **kw: backend,
        reattach=lambda path: SimpleNamespace(status=lambda: "running"),
    )
    monkeypatch.setitem(sys.modules, "runplz", fake_runplz)
    monkeypatch.setitem(sys.modules, "runplz.storage", fake_storage)
    monkeypatch.setitem(sys.modules, "runplz.monitor", fake_monitor)

    ctx_df = pd.DataFrame([
        {"context_id": np.uint32(0), "peptide": "SIINFEKLA", "n_flank": "AAA", "c_flank": "BBB"},
        {"context_id": np.uint32(1), "peptide": "YLQPRTFLL", "n_flank": "CCC", "c_flank": "DDD"},
        {"context_id": np.uint32(2), "peptide": "GILGFVFTLA", "n_flank": "EEE", "c_flank": "FFF"},
    ])
    arch_dir = tmp_path / "dag_archive"
    arch_dir.mkdir()
    write_parquet_atomic(ctx_df, arch_dir / "contexts.parquet")

    wave_specs = build_runplz_wave_specs(
        {"mhcflurry_gpu": ("mhcflurry",), "hlapollo_cpu": ("hlapollo",)},
        n_inputs=len(ctx_df),
        n_alleles=2,
        shard_size=2,
    )
    dag_res = dispatch_runplz_dag(
        wave_specs,
        runplz_backend="gcp",
        archive_dir=arch_dir,
        contexts_df=ctx_df,
        alleles=["HLA-A*02:01", "HLA-B*07:02"],
        calibration_predictors=["hlapollo"],
        prefilter_predictors=["mhcprime"],
        prefilter_max_rank=5.0,
        species="human",
    )

    # Verify Stage 1a calibration spawned + gathered, Stage 1b prefilter mapped, VM pool entered on gcp,
    # Stage 2 waves ran concurrently, Retries(max_retries=3, memory_multiplier=2.0, timeout_multiplier=1.5) attached,
    # and sibling shard succeeded despite shard 0 OOM!
    assert recorded["cal_spawned"] == 1
    assert recorded["gather_called"] == 1
    assert recorded["reuse_workers_entered"] == 1
    assert recorded["peak_concurrent_waves"] == 2
    assert any(stage == "stage1_prefilter" for stage, _, _, _ in recorded["map_calls"])
    assert all(ret_ex is True for _, _, _, ret_ex in recorded["map_calls"])
    assert all(
        isinstance(kw.get("retries"), _FakeRetries)
        and kw["retries"].max_retries == 3
        and kw["retries"].memory_multiplier == 2.0
        and kw["retries"].timeout_multiplier == 1.5
        for kw in recorded["function_kwargs"]
    )
    assert all("/inputs/contexts" in (kw.get("volumes") or {}) for kw in recorded["function_kwargs"])
    assert dag_res["vm_worker_pool_used"] is True
    assert len(dag_res["failed_shards"]) == 1
    assert dag_res["failed_shards"][0]["wave_name"] == "hlapollo_cpu"
    # Completed sibling shards compacted cleanly into pmhc/<predictor>/<SAFE_ALLELE>.parquet!
    assert (arch_dir / "pmhc" / "mhcflurry" / "HLA-A_02_01.parquet").is_file()
    assert (arch_dir / "pmhc" / "hlapollo" / "HLA-B_07_02.parquet").is_file()
    assert (arch_dir / ".work" / "failed_shards.json").is_file()

    # inspect_proteome_status + CLI --status report partial_failure & failed shard cleanly
    (arch_dir / "manifest.json").write_text(
        json.dumps({"schema": "topiary.proteome_archive.v2", "species": "human", "alleles": ["HLA-A*02:01", "HLA-B*07:02"], "group_id": dag_res["group_id"]}),
        encoding="utf-8",
    )
    st = inspect_proteome_status(arch_dir, reattach=True)
    assert st["status"] == "partial_failure"
    assert len(st["failed_shards"]) == 1
    assert st["runplz_monitor"]["group_id"] == dag_res["group_id"]
    assert st["reattach"]["reattached"] is True

    rc = topiary_cli_main(["predict-proteome", "--status", str(arch_dir), "--reattach"])
    assert rc == 0
    out_text = capsys.readouterr().out
    assert "PARTIAL_FAILURE" in out_text
    assert "hlapollo_cpu shard 0" in out_text


def test_runplz_detached_submission_and_status(monkeypatch, tmp_path, capsys):
    """--detach submits cloud waves via runplz, persists detached_run.json, and inspects cleanly via --status (#964)."""
    from topiary import inspect_proteome_status

    spawned_payloads: list[dict[str, Any]] = []
    bind_detach_vals: list[bool | None] = []

    class _FakeImage:
        @classmethod
        def from_registry(cls, base):
            return cls()

        def pip_install(self, *pkgs):
            return self

        def env(self, env_map):
            return self

    class _FakeFn:
        def spawn(self, payload):
            spawned_payloads.append(payload)
            return SimpleNamespace(id=f"job-{payload['shard_index']}")

    class _FakeApp:
        def __init__(self, name="app"):
            self.name = name

        def function(self, **kwargs):
            return lambda fn: _FakeFn()

        def bind(self, backend, **kwargs):
            bind_detach_vals.append(kwargs.get("detach"))
            return self

    fake_runplz = SimpleNamespace(
        App=_FakeApp,
        Image=_FakeImage,
        Retries=lambda **kw: kw,
        resolve_backend=lambda backend="auto", **kw: backend,
        reattach=lambda path: SimpleNamespace(status=lambda: "submitted"),
    )
    monkeypatch.setitem(sys.modules, "runplz", fake_runplz)
    monkeypatch.setitem(
        sys.modules,
        "runplz.monitor",
        SimpleNamespace(group_status=lambda gid: {"group_id": gid, "jobs": [{"state": "running"}]}),
    )

    det_dir = tmp_path / "detached_archive"
    arch = predict_proteome(
        output_dir=det_dir,
        species="human",
        sequences={"P1": "AAAAMMMSIINFEKLAVVVVVV"},
        alleles=["HLA-A*02:01"],
        predictors="fast",
        lengths=(9,),
        translation_model="none",
        backend="modal",
        detach=True,
    )
    assert isinstance(arch, ProteomeArchive)
    assert bind_detach_vals == [True]
    assert len(spawned_payloads) >= 1
    assert arch.manifest["detached"] is not None
    assert (det_dir / ".work" / "detached_run.json").is_file()

    st = inspect_proteome_status(det_dir, reattach=True)
    assert st["status"] == "detached"
    assert st["reattach"]["reattached"] is True

    rc = topiary_cli_main(["predict-proteome", "--status", str(det_dir)])
    assert rc == 0
    assert "DETACHED" in capsys.readouterr().out






def test_predictor_capability_priors_and_two_layer_cost_estimation(monkeypatch):
    """Layer-1 empirical priors + Layer-2 runplz.prices / plan_call / Workload produce distinct cloud estimates (#963)."""
    from topiary import (
        build_runplz_workload,
        estimate_proteome_cost_and_schedule,
        format_schedule_table,
        resolve_predictor_capability,
    )

    cap_flurry = resolve_predictor_capability("mhcflurry")
    cap_hlapollo = resolve_predictor_capability("hlapollo")
    cap_pepsickle = resolve_predictor_capability("pepsickle")

    assert cap_flurry.throughput_pairs_per_sec_gpu == 75_000.0
    assert cap_flurry.scales_with_alleles is True
    assert cap_flurry.min_vram_gb >= 8.0
    assert cap_hlapollo.throughput_pairs_per_sec_gpu is None
    assert cap_hlapollo.throughput_pairs_per_sec_cpu == 20.0
    assert cap_pepsickle.scales_with_alleles is False

    # Allele-independent processing stays 1x regardless of 1 vs 100 alleles; pMHC scales 100x
    est_1al = estimate_proteome_cost_and_schedule(
        [cap_flurry, cap_pepsickle],
        backend="modal",
        n_class1_contexts=500_000,
        n_class1_alleles=1,
        use_runplz_plan_call=False,
    )
    est_100al = estimate_proteome_cost_and_schedule(
        [cap_flurry, cap_pepsickle],
        backend="modal",
        n_class1_contexts=500_000,
        n_class1_alleles=100,
        use_runplz_plan_call=False,
    )
    by_pred_1 = {p.predictor: p for p in est_1al.predictor_estimates}
    by_pred_100 = {p.predictor: p for p in est_100al.predictor_estimates}
    assert by_pred_1["pepsickle"].n_items == 500_000
    assert by_pred_100["pepsickle"].n_items == 500_000
    assert by_pred_100["mhcflurry"].n_items == 50_000_000
    assert est_100al.estimated_cost_usd > est_1al.estimated_cost_usd

    # Unfiltered >10M pair sweep triggers an explicit warning; prefiltering clears it
    assert any("Unfiltered large sweep" in w for w in est_100al.warnings)
    est_pf = estimate_proteome_cost_and_schedule(
        [cap_flurry, cap_hlapollo],
        backend="modal",
        n_class1_contexts=500_000,
        n_class1_alleles=100,
        prefilter_predictors=["mhcflurry"],
        use_runplz_plan_call=False,
    )
    assert not any("Unfiltered large sweep" in w for w in est_pf.warnings)
    assert est_pf.estimated_cost_usd < estimate_proteome_cost_and_schedule(
        [cap_flurry, cap_hlapollo],
        backend="modal",
        n_class1_contexts=500_000,
        n_class1_alleles=100,
        use_runplz_plan_call=False,
    ).estimated_cost_usd

    # Local backend is $0.00 whereas GCP and AWS carry distinct positive compute costs
    est_local = estimate_proteome_cost_and_schedule(
        [cap_flurry], backend="local", n_class1_contexts=200_000, n_class1_alleles=5, use_runplz_plan_call=False
    )
    est_gcp = estimate_proteome_cost_and_schedule(
        [cap_flurry], backend="gcp", n_class1_contexts=200_000, n_class1_alleles=5, use_runplz_plan_call=False
    )
    est_aws = estimate_proteome_cost_and_schedule(
        [cap_flurry], backend="aws", n_class1_contexts=200_000, n_class1_alleles=5, use_runplz_plan_call=False
    )
    assert est_local.estimated_cost_usd == 0.0
    assert est_gcp.estimated_cost_usd > 0.0
    assert est_aws.estimated_cost_usd > 0.0
    assert est_gcp.estimated_cost_usd != est_aws.estimated_cost_usd

    # Layer 2: mocked runplz.performance.Workload + runplz.prices + runplz.planning.plan_call
    seen_workloads: list[Any] = []
    seen_plan_calls: list[dict[str, Any]] = []

    class _FakeWorkload:
        def __init__(self, key, units=1, unit="job"):
            self.key = key
            self.units = units
            self.unit = unit

    class _FakeApp:
        def __init__(self, name="app"):
            self.name = name

        def function(self, **kwargs):
            if "workload" in kwargs:
                seen_workloads.append(kwargs["workload"])
            return lambda fn: SimpleNamespace(name=fn.__name__, kwargs=kwargs)

    def _fake_plan_call(fn, backend, *, duration_seconds=None, n_shards=1, max_concurrency=1, preflight=False):
        seen_plan_calls.append(
            {"backend": backend, "n_shards": n_shards, "max_concurrency": max_concurrency, "preflight": preflight}
        )
        return {
            "ok": True,
            "candidates": [
                {
                    "estimate": {"as_of": "2026-12-29", "duration_source": "history"},
                    "performance": {"status": "estimated", "samples": 5},
                }
            ],
            "summary": {
                "n_shards": n_shards,
                "allocation_usd": [10.0, 14.0],
                "transfer_usd": [1.5, 2.5],
                "total_usd": [11.5, 16.5],
                "wall_seconds": [120.0, 180.0],
            },
        }

    def _fake_summarize_plans(waves):
        return {
            "ok": True,
            "n_waves": len(waves),
            "n_shards": sum(p["summary"]["n_shards"] for g in waves for p in g),
            "total_usd": [11.5, 16.5],
        }

    monkeypatch.setitem(sys.modules, "runplz", SimpleNamespace(App=_FakeApp, Workload=_FakeWorkload))
    monkeypatch.setitem(sys.modules, "runplz.performance", SimpleNamespace(Workload=_FakeWorkload))
    monkeypatch.setitem(
        sys.modules,
        "runplz.prices",
        SimpleNamespace(
            list_prices=lambda: {
                "as_of": "2026-12-29",
                "rates": {
                    "modal/default/on_demand": {
                        "as_of": "2026-12-29",
                        "vcpu_second": 0.0000131 / 2,
                        "memory_gib_second": 0.00000222,
                        "gpu_second": {"L4": 0.000206},
                    }
                },
            }
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "runplz.planning",
        SimpleNamespace(plan_call=_fake_plan_call, summarize_plans=_fake_summarize_plans),
    )

    wk = build_runplz_workload("mhcflurry", 250_000)
    assert wk is not None and wk.key.startswith("topiary-mhcflurry-v") and wk.units == 250_000

    est_l2 = estimate_proteome_cost_and_schedule(
        [cap_flurry],
        backend="modal",
        n_class1_contexts=500_000,
        n_class1_alleles=10,
        max_cost_usd=15.0,
        use_runplz_plan_call=True,
    )
    assert len(seen_workloads) == 1
    assert len(seen_plan_calls) == 1
    assert est_l2.pricing_source.startswith("runplz.plan_call:modal")
    assert est_l2.estimated_transfer_usd == pytest.approx(2.5)
    assert est_l2.total_cost_usd_high == pytest.approx(16.5)
    assert est_l2.within_budget is False
    assert est_l2.runplz_plan_summary is not None
    assert est_l2.predictor_estimates[0].duration_source == "runplz.performance (5 shards)"
    table_text = format_schedule_table(est_l2)
    assert "Compute($)" in table_text and "Xfer($)" in table_text and "EXCEEDS BUDGET" in table_text


def test_max_cost_usd_prelaunch_abort_and_dry_run_json(monkeypatch, tmp_path, capsys):
    """--max-cost-usd aborts cleanly before launch when upper-bound USD exceeds cap; --dry-run-json exposes full table (#963)."""
    monkeypatch.setitem(
        sys.modules,
        "runplz",
        SimpleNamespace(resolve_backend=lambda backend="auto", **kw: backend),
    )
    fasta = tmp_path / "mini.fa"
    fasta.write_text(">P1\nAAAAMMMSIINFEKLAVVVVVV\n", encoding="utf-8")
    out_dir = tmp_path / "budget_archive"

    # Dry-run JSON succeeds even when over budget and reports within_budget=False
    rc = topiary_cli_main([
        "predict-proteome",
        "--proteome-fasta", str(fasta),
        "--alleles", "HLA-A*02:01", "HLA-B*07:02",
        "--model-preset", "fast",
        "--lengths", "9",
        "--translation-model", "none",
        "--backend", "modal",
        "--max-cost-usd", "0.0001",
        "--dry-run-json",
        "--output-dir", str(out_dir),
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["cost_and_schedule"]["within_budget"] is False
    assert payload["cost_and_schedule"]["estimated_total_usd_high"] > 0.0001
    assert not out_dir.exists()

    # Live run with the same tight cap aborts before creating the archive or launching workers
    with pytest.raises(ValueError, match="exceeds max_cost_usd"):
        predict_proteome(
            output_dir=out_dir,
            proteome_fasta=fasta,
            alleles=["HLA-A*02:01", "HLA-B*07:02"],
            predictors="fast",
            lengths=(9,),
            translation_model="none",
            backend="modal",
            max_cost_usd=0.0001,
        )
    assert not (out_dir / "manifest.json").exists()


def test_pilot_calibration_gate_and_approved_full_run(tmp_path):
    """--pilot runs 1 calibration shard per wave, gates full sweep without confirmation, and proceeds cleanly with yes=True (#963)."""
    seqs = {"P1": "AAAAMMMSIINFEKLAVVVVVV", "P2": "GGGLLLYLSVILLKYPPPPP"}
    pred = _StubMHCflurryPredictor()

    # 1. Pilot with yes=False and no confirmation stops cleanly after calibration
    pilot_only_dir = tmp_path / "pilot_only"
    arch_pilot = predict_proteome(
        output_dir=pilot_only_dir,
        sequences=seqs,
        alleles=["HLA-A*02:01", "HLA-B*07:02"],
        predictors=[pred],
        lengths=(9,),
        translation_model="none",
        backend="local",
        pilot=True,
        pilot_shards=1,
        yes=False,
    )
    assert isinstance(arch_pilot, ProteomeArchive)
    assert arch_pilot.manifest["status"] == "pilot_completed"
    assert arch_pilot.manifest["pilot_calibration"]["approved_for_full_run"] is False
    assert len(arch_pilot.manifest["pilot_calibration"]["measurements"]) == 1
    assert (pilot_only_dir / "pilot_report.json").is_file()
    assert (pilot_only_dir / "dashboard.html").is_file()
    assert arch_pilot.pmhc_predictors() == []

    # 2. Pilot with confirmation callback returning True runs calibration and then completes full sweep
    seen_reports: list[Any] = []
    full_dir = tmp_path / "pilot_approved"
    arch_full = predict_proteome(
        output_dir=full_dir,
        sequences=seqs,
        alleles=["HLA-A*02:01", "HLA-B*07:02"],
        predictors=[pred],
        lengths=(9,),
        translation_model="none",
        backend="local",
        pilot=True,
        pilot_shards=1,
        pilot_confirm=lambda rep: (seen_reports.append(rep) or True),
    )
    assert isinstance(arch_full, ProteomeArchive)
    assert len(seen_reports) == 1
    assert seen_reports[0].measurements[0].n_pilot_rows > 0
    assert seen_reports[0].measurements[0].observed_pairs_per_sec > 0
    assert arch_full.manifest["pilot_calibration"]["approved_for_full_run"] is True
    assert set(arch_full.pmhc_alleles("mhcflurry")) == {"HLA-A*02:01", "HLA-B*07:02"}
    assert (full_dir / "plan.json").is_file()
    assert (full_dir / "progress.json").is_file()
    assert (full_dir / "progress.jsonl").is_file()
    assert (full_dir / "dashboard.html").is_file()


def test_progress_dashboard_ledger_runplz_timeline_and_status(monkeypatch, tmp_path, capsys):
    """Progress tracker persists progress.json, progress.jsonl shard receipts, dashboard.html, and runplz_timeline.html (#963)."""
    from topiary import (
        ProteomeProgressTracker,
        inspect_proteome_status,
        load_proteome_ledger,
        load_proteome_progress,
    )

    timeline_calls: list[dict[str, Any]] = []
    monkeypatch.setitem(
        sys.modules,
        "runplz",
        SimpleNamespace(),
    )
    monkeypatch.setitem(
        sys.modules,
        "runplz.monitor",
        SimpleNamespace(
            group_status=lambda gid: {
                "group_id": gid,
                "counts": {"succeeded": 2, "running": 1},
                "in_progress": 1,
                "known_allocated_gpus": 1,
                "known_published_bytes": 4096,
                "jobs": [{"stage": "stage2_mhcflurry_gpu", "state": "succeeded"}],
            }
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "runplz.dashboard",
        SimpleNamespace(
            render=lambda report, refresh=None: (
                timeline_calls.append({"group": report["group_id"], "refresh": refresh})
                or f"<html><body>runplz timeline {report['group_id']}</body></html>"
            )
        ),
    )

    arch_dir = tmp_path / "tracked_archive"
    tracker = ProteomeProgressTracker(
        arch_dir,
        run_id="proteome-human-115-deadbeef",
        species="homo_sapiens",
        backend="modal",
        runplz_group_id="proteome-human-115-deadbeef",
    )
    tracker.update_stage("corpus", "succeeded", detail="100 contexts")
    tracker.start_predictor("mhcflurry", wave="mhcflurry_gpu", items_total=200)
    sample_pq = arch_dir / "sample.parquet"
    pd.DataFrame({"peptide": ["SIINFEKL"], "score": [0.9]}).to_parquet(sample_pq)
    receipt = tracker.record_shard_receipt(
        wave="mhcflurry_gpu",
        predictor="mhcflurry",
        allele="HLA-A*02:01",
        shard=0,
        n_rows=100,
        wall_seconds=1.5,
        est_usd=0.02,
        hw="L4/4cpu",
        output_path=sample_pq,
    )
    assert receipt["sha256"] and len(receipt["sha256"]) == 64
    assert receipt["bytes_written"] > 0
    tracker.complete_predictor("mhcflurry", n_scored=200, output_path=sample_pq)
    tracker.finish(status="succeeded")

    prog = load_proteome_progress(arch_dir)
    ledger = load_proteome_ledger(arch_dir)
    assert prog["status"] == "succeeded"
    assert prog["runplz_timeline_html"] == "runplz_timeline.html"
    assert (arch_dir / "dashboard.html").is_file()
    assert (arch_dir / "runplz_timeline.html").is_file()
    assert "Open runplz worker Gantt timeline" in (arch_dir / "dashboard.html").read_text(encoding="utf-8")
    assert len(timeline_calls) >= 1
    shard_events = [e for e in ledger if e.get("event") == "shard_receipt"]
    assert len(shard_events) >= 1
    assert shard_events[0]["wave"] == "mhcflurry_gpu"
    assert shard_events[0]["predictor"] == "mhcflurry"

    st = inspect_proteome_status(arch_dir)
    assert st["status"] == "succeeded"
    assert st["shard_receipts_count"] >= 1
    assert st["dashboard_html"] == str((arch_dir / "dashboard.html").resolve())

    rc = topiary_cli_main(["predict-proteome", "--status", str(arch_dir)])
    assert rc == 0
    out_text = capsys.readouterr().out
    assert "shard receipts:" in out_text
    assert "Dashboard:" in out_text


def test_spec_replay_from_plan_manifest_and_yaml_with_cli_overrides(tmp_path, capsys):
    """--spec and predict_proteome_from_spec replay frozen plan.json, manifest.json, and YAML with overrides (#963)."""
    from topiary import load_proteome_run_spec, predict_proteome_from_spec

    fasta = tmp_path / "replay.fa"
    fasta.write_text(">P1\nAAAAMMMSIINFEKLAVVVVVV\n", encoding="utf-8")
    orig_dir = tmp_path / "orig_archive"

    # 1. Run once and capture frozen plan.json + manifest.json
    arch = predict_proteome(
        output_dir=orig_dir,
        proteome_fasta=fasta,
        alleles=["HLA-A*02:01"],
        predictors=[_StubMHCflurryPredictor()],
        lengths=(9,),
        translation_model="none",
        backend="local",
    )
    assert isinstance(arch, ProteomeArchive)
    assert (orig_dir / "plan.json").is_file()
    assert (orig_dir / "manifest.json").is_file()

    # 2. Load specs from both plan.json and manifest.json
    plan_spec = load_proteome_run_spec(orig_dir / "plan.json")
    manifest_spec = load_proteome_run_spec(orig_dir / "manifest.json")
    assert plan_spec["alleles"] == ["HLA-A*02:01"]
    assert plan_spec["predictors"] == ["mhcflurry"]
    assert plan_spec["lengths"] == [9]
    assert manifest_spec["alleles"] == ["HLA-A*02:01"]
    assert manifest_spec["predictors"] == ["mhcflurry"]

    # 3. Replay via predict_proteome_from_spec with dry_run + output_dir override
    replay_dir = tmp_path / "replay_archive"
    replayed_plan = predict_proteome_from_spec(
        orig_dir / "plan.json",
        output_dir=replay_dir,
        dry_run=True,
    )
    assert isinstance(replayed_plan, ProteomeExecutionPlan)
    assert replayed_plan.alleles == ("HLA-A*02:01",)
    assert [c.name for c in replayed_plan.capabilities] == ["mhcflurry"]
    assert replayed_plan.spec_source == str(orig_dir / "plan.json")

    # 4. Replay via CLI --spec from YAML with explicit --alleles override
    yaml_spec = tmp_path / "run.yaml"
    yaml_spec.write_text(
        f"proteome_fasta: {fasta}\n"
        f"output_dir: {tmp_path / 'yaml_out'}\n"
        "alleles:\n"
        "  - HLA-A*02:01\n"
        "predictors: fast\n"
        "lengths: [9]\n"
        "translation_model: none\n"
        "backend: local\n",
        encoding="utf-8",
    )
    rc = topiary_cli_main([
        "predict-proteome",
        "--spec", str(yaml_spec),
        "--alleles", "HLA-B*07:02",
        "--dry-run-json",
    ])
    assert rc == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["alleles"] == ["HLA-B*07:02"]
    assert cli_payload["spec_source"] == str(yaml_spec)


def test_sync_file_to_cloud_modal_validates_volume_name_975(tmp_path):
    """Modal volume upload validates bucket_or_volume is a non-empty str (#975)."""
    from topiary.proteome.storage import ProteomeStorageTarget, sync_file_to_cloud

    artifact = tmp_path / "manifest.json"
    artifact.write_text("{}", encoding="utf-8")

    for bad_volume in (None, "", "   "):
        target = ProteomeStorageTarget(
            raw_uri="modal:///archive",
            scheme="modal",
            is_cloud=True,
            local_root=tmp_path,
            bucket_or_volume=bad_volume,
            prefix="archive",
        )
        with pytest.raises(ValueError, match="non-empty volume name"):
            sync_file_to_cloud(artifact, target)


def test_atomic_writers_and_progress_tracker_thread_safe_1027(tmp_path):
    """Concurrent threads flushing write_json_atomic and ProteomeProgressTracker never race on temp files (#1027)."""
    from concurrent.futures import ThreadPoolExecutor

    from topiary.proteome.archive import (
        unique_atomic_temp_path,
        write_json_atomic,
        write_parquet_atomic,
    )
    from topiary.proteome.dashboard import (
        ProteomeProgressTracker,
        load_proteome_ledger,
        load_proteome_progress,
    )

    target = tmp_path / "progress.json"
    p1 = unique_atomic_temp_path(target)
    p2 = unique_atomic_temp_path(target)
    assert p1 != p2
    assert p1.parent == target.parent

    # 1. Hammer write_json_atomic & write_parquet_atomic from 8 threads concurrently
    pq_target = tmp_path / "table.parquet"
    sample_df = pd.DataFrame({"peptide": ["SIINFEKL"], "score": [0.9]})

    def _hammer_atomic(worker_id: int) -> None:
        for step in range(30):
            write_json_atomic({"worker": worker_id, "step": step}, target)
            if step % 5 == 0:
                write_parquet_atomic(sample_df, pq_target)

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_hammer_atomic, wid) for wid in range(8)]
        for fut in futures:
            fut.result()

    final_doc = json.loads(target.read_text(encoding="utf-8"))
    assert "worker" in final_doc and "step" in final_doc
    assert not list(tmp_path.glob(".*.tmp"))

    # 2. Hammer ProteomeProgressTracker concurrently across parallel wave threads
    arch_dir = tmp_path / "tracker_arch"
    tracker = ProteomeProgressTracker(
        arch_dir,
        run_id="race-test-1027",
        species="homo_sapiens",
        backend="gcp",
    )

    def _wave_thread(idx: int) -> None:
        pred_name = f"pred_{idx}"
        tracker.start_predictor(pred_name, wave=f"wave_{idx % 3}", items_total=100, shards_total=5)
        for shard in range(5):
            tracker.record_shard_receipt(
                wave=f"wave_{idx % 3}",
                predictor=pred_name,
                allele="HLA-A*02:01",
                shard=shard,
                n_rows=20,
                wall_seconds=0.1,
                est_usd=0.001,
            )
            tracker.flush()
        tracker.complete_predictor(pred_name, n_scored=100, shards_completed=5, wave=f"wave_{idx % 3}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_wave_thread, idx) for idx in range(8)]
        for fut in futures:
            fut.result()

    tracker.finish(status="succeeded")
    progress = load_proteome_progress(arch_dir)
    assert progress["status"] == "succeeded"
    assert len(progress["predictors"]) == 8
    assert all(p["status"] == "succeeded" for p in progress["predictors"].values())
    ledger = load_proteome_ledger(arch_dir)
    assert len(ledger) >= 8 * 5
    assert (arch_dir / "dashboard.html").is_file()
    assert not list(arch_dir.glob(".*.tmp"))


def test_class1_only_predictors_and_presets_do_not_extract_class2_lengths_1027(tmp_path):
    """Class I-only runs never extract Class II 12-21-mers even when cell-line alleles include Class II (#1027)."""
    from topiary.proteome.planning import DEFAULT_CLASS1_LENGTHS, DEFAULT_CLASS2_LENGTHS

    seqs = {"P1": "MASIINFEKLAAAAGILGFVFTLPPPPRRRSTUVWXYZ".replace("U", "A").replace("X", "G").replace("Z", "E")}
    mixed_alleles = ["HLA-A*29:02", "HLA-B*08:01", "HLA-DRB1*04:01", "HLA-DRB1*07:01"]

    # 1. --model-preset class1-full --class1-lengths 8-12 with mixed alleles (exact #1027 repro)
    plan_c1_full = plan_proteome_run(
        species="human",
        sequences=seqs,
        alleles=mixed_alleles,
        predictors="class1-full",
        class1_lengths=(8, 9, 10, 11, 12),
        accept_noncommercial=True,
        translation_model="none",
        backend="local",
    )
    assert plan_c1_full.lengths == (8, 9, 10, 11, 12)
    assert plan_c1_full.class1_lengths == (8, 9, 10, 11, 12)
    assert plan_c1_full.class2_lengths == ()
    assert plan_c1_full.extraction_stats["lengths"] == [8, 9, 10, 11, 12]
    # CapHLA inside class1-full is scoped to Class I alleles (does not score Class II on 8-12mers)
    caphla_alleles = plan_c1_full.allele_compatibility["compatible_alleles_by_predictor"]["caphla-el"]
    assert all("DRB1" not in a for a in caphla_alleles)
    assert "HLA-A*29:02" in caphla_alleles

    # 2. class1-open with default lengths (no explicit --class1-lengths) also omits Class II lengths
    plan_c1_open = plan_proteome_run(
        species="human",
        sequences=seqs,
        alleles=mixed_alleles,
        predictors="class1-open",
        translation_model="none",
        backend="local",
    )
    assert plan_c1_open.lengths == DEFAULT_CLASS1_LENGTHS
    assert plan_c1_open.class2_lengths == ()

    # 3. Explicit Class I-only predictor list also omits Class II lengths
    plan_explicit_c1 = plan_proteome_run(
        species="human",
        sequences=seqs,
        alleles=mixed_alleles,
        predictors=["mhcflurry", "pepsickle"],
        translation_model="none",
        backend="local",
    )
    assert plan_explicit_c1.lengths == DEFAULT_CLASS1_LENGTHS
    assert plan_explicit_c1.class2_lengths == ()

    # 4. Class II-only preset omits Class I lengths and scopes CapHLA to Class II alleles
    plan_c2_open = plan_proteome_run(
        species="human",
        sequences=seqs,
        alleles=mixed_alleles,
        predictors="class2-open",
        translation_model="none",
        backend="local",
    )
    assert plan_c2_open.lengths == DEFAULT_CLASS2_LENGTHS
    assert plan_c2_open.class1_lengths == ()
    assert plan_c2_open.class2_lengths == DEFAULT_CLASS2_LENGTHS
    caphla_c2_alleles = plan_c2_open.allele_compatibility["compatible_alleles_by_predictor"]["caphla-el"]
    assert all("DRB1" in a for a in caphla_c2_alleles)

    # 5. Combined proteome-open preset with mixed alleles still extracts BOTH Class I and Class II
    plan_both = plan_proteome_run(
        species="human",
        sequences=seqs,
        alleles=mixed_alleles,
        predictors="proteome-open",
        translation_model="none",
        backend="local",
    )
    assert plan_both.class1_lengths == DEFAULT_CLASS1_LENGTHS
    assert plan_both.class2_lengths == DEFAULT_CLASS2_LENGTHS
    assert plan_both.lengths == tuple(sorted(set(DEFAULT_CLASS1_LENGTHS) | set(DEFAULT_CLASS2_LENGTHS)))

    # 6. Class I preset + explicit Class II --add-predictors extracts BOTH Class I and Class II
    plan_c1_plus_c2 = plan_proteome_run(
        species="human",
        sequences=seqs,
        alleles=mixed_alleles,
        predictors="class1-open",
        add_predictors=["aegis"],
        class1_lengths=(8, 9, 10, 11, 12),
        translation_model="none",
        backend="local",
    )
    assert plan_c1_plus_c2.class1_lengths == (8, 9, 10, 11, 12)
    assert plan_c1_plus_c2.class2_lengths == DEFAULT_CLASS2_LENGTHS

    # 7. End-to-end predict_proteome with Class I predictor + mixed alleles only extracts Class I lengths
    arch = predict_proteome(
        output_dir=tmp_path / "c1_only_arch",
        species="human",
        sequences=seqs,
        alleles=mixed_alleles,
        predictors=[_StubMHCflurryPredictor()],
        class1_lengths=(9,),
        translation_model="none",
        backend="local",
    )
    assert isinstance(arch, ProteomeArchive)
    ctx = arch.contexts()
    assert set(ctx["peptide"].str.len().unique().tolist()) == {9}




def cohort_hitlist_fixture(tmp_path, monkeypatch):
    """Small projected Parquet reads with duplicate measurements and overlapping labels."""
    from collections import Counter

    calls = Counter()
    pd.DataFrame([
        ("HeLa", "gene", "ENSG1", "", 2.0),
        ("HeLa", "gene", "ENSG1", "", 6.0),
        ("HeLa", "transcript", "ENSG1", "ENST1", 28.0),
        ("JY", "gene", "ENSG1", "", 0.0),
        ("JY", "transcript", "ENSG1", "ENST1", 9.0),
        ("other", "gene", "ENSG1", "", 1000.0),
    ], columns=["line_key", "granularity", "gene_id", "transcript_id", "tpm"]).to_parquet(
        tmp_path / "rna.parquet", index=False
    )
    ms = pd.DataFrame([
        ("HeLa", "HeLa_1", "siinfekla", "DIA", "32"),
        ("HeLa", "HeLa_2", "SIINFEKLA", "DDA", "21"),
        ("HeLa", "HeLa_2", "SIINFEKLA", "dda", "21"),
        ("J-Y", "JY_1", "SIINFEKLA", "DDA", "45"),
        ("", "JY_2", "MMMSIINFE", "DIA", None),
        ("", "JY2", "OTHERPEPT", "DIA", "99"),
    ], columns=["cell_line_name", "sample_label", "peptide", "acquisition_mode", "pmid"])
    ms.to_parquet(tmp_path / "ms.parquet", index=False)

    def read_rna(*, line_key, granularity, columns):
        calls["rna"] += 1
        calls["keys"] = tuple(line_key)
        calls["columns"] = tuple(columns)
        filters = [("line_key", "in", line_key)]
        if granularity:
            filters.append(("granularity", "==", granularity))
        return pd.read_parquet(tmp_path / "rna.parquet", filters=filters, columns=columns)

    def read_ms(*, bundle, mhc_class, with_sample_context):
        calls["ms"] += 1
        assert with_sample_context
        return pd.read_parquet(bundle / "ms.parquet")

    def inventory():
        calls["inventory"] += 1
        return ms.drop_duplicates("sample_label")

    monkeypatch.setitem(sys.modules, "hitlist", SimpleNamespace(
        generate_ms_samples_table=inventory, load_ms_dataset=read_ms, latest_bundle=lambda: tmp_path,
    ))
    monkeypatch.setitem(sys.modules, "hitlist.line_expression", SimpleNamespace(
        resolve_sample_expression_anchor=lambda name: SimpleNamespace(
            expression_match_tier=1, expression_key=name, expression_backend="test"
        ),
        load_line_expression=read_rna,
    ))
    monkeypatch.setattr("topiary.proteome.alleles._try_import_hitlist_bulk_proteomics", lambda: None)
    return calls


def test_predict_proteome_reads_hitlist_once_for_cohort(tmp_path, monkeypatch):
    _ensure_public_hitlist_genotypes(monkeypatch)
    calls = cohort_hitlist_fixture(tmp_path, monkeypatch)
    archive = predict_proteome(
        output_dir=tmp_path / "cohort",
        cell_lines=["HeLa", "JY"],
        sequences={"P1": "AAAAMMMSIINFEKLAVVVVVV"},
        predictors=[_StubGenotypeAwareMHCflurry()],
        lengths=(9,), translation_model="none", backend="local",
        attach_hitlist_ligands=True,
    )
    assert calls["rna"] == calls["ms"] == calls["inventory"] == 1
    assert set(calls["keys"]) == {"HeLa", "JY"}
    assert set(calls["columns"]) == {"line_key", "granularity", "gene_id", "transcript_id", "tpm"}
    rna = archive.sample_expression().set_index(["sample_name", "granularity"])["tpm"]
    assert rna.to_dict() == {
        ("HeLa", "gene"): 4.0, ("HeLa", "transcript"): 28.0,
        ("JY", "gene"): 0.0, ("JY", "transcript"): 9.0,
    }
    ligands = archive.hitlist_ligands().set_index(["cell_line", "peptide"])
    assert len(ligands) == 3
    shared = ligands.loc[("HeLa", "SIINFEKLA")]
    assert shared["hitlist_acquisition_modes"] == "DDA;DIA"
    assert shared["hitlist_pmids"] == "21;32"
    assert shared["hitlist_n_observations"] == 3
    assert ligands.loc[("JY", "SIINFEKLA"), "hitlist_pmids"] == "45"
    assert ligands.loc[("JY", "MMMSIINFE"), "hitlist_pmids"] == ""
    assert "hitlist_ms_observed" not in archive.contexts()
    assert archive.provenance["hitlist_ligands"]["JY"]["n_matched_peptides"] == 2


def test_screen_cost_uses_class_and_actual_allele_coverage():
    from topiary import estimate_proteome_cost_and_schedule

    c1, c2, both = "netmhcpan42-el", "netmhciipan43-el", "caphla-ba"
    caps = [resolve_predictor_capability(name) for name in (c1, c2, both)]

    def estimate(retention, *, screens=("caphla-el",), targets=None, budget=None, n1=2):
        plan = estimate_proteome_cost_and_schedule(
            caps, backend="gcp", n_class1_contexts=1_000_000, n_class2_contexts=1_000_000,
            n_class1_alleles=n1, n_class2_alleles=2, compatible_alleles_by_predictor=targets,
            prefilter_predictors=screens, prefilter_retention_fraction=retention,
            use_runplz_plan_call=False, max_cost_usd=budget,
        )
        return plan, {row.predictor: row for row in plan.predictor_estimates}

    full, base = estimate(1)
    screened, rows = estimate(0.05)
    assert rows["caphla-el"].n_items == base["caphla-el"].n_items == 4_000_000
    assert rows[c1].n_items == rows[c2].n_items == 100_000
    assert rows[both].n_items == 200_000
    assert rows[c2].estimated_output_mb < base[c2].estimated_output_mb
    assert screened.total_compute_hours < full.total_compute_hours
    budget = (full.total_cost_usd_high + screened.total_cost_usd_high) / 2
    assert estimate(0.05, budget=budget)[0].within_budget
    assert not estimate(1, budget=budget)[0].within_budget
    assert estimate(0.05, n1=0)[1][c2].n_items == 100_000
    assert estimate(0.05, screens=["mhcflurry"])[1][c2].n_items == 2_000_000
    assert estimate(0)[1][c2].n_items == 0
    with pytest.raises(ValueError, match="retention_fraction"):
        estimate(1.01)

    a, b, dr, dp = "HLA-A*02:01", "HLA-B*07:02", "HLA-DRB1*01:01", "HLA-DPA1*01:03/DPB1*02:01"
    targets = {c1: [a, b], c2: [dr, dp], both: [a, b, dr, dp], "caphla-el": [dr, a], "mhcflurry": [a]}
    _, partial = estimate(0.05, screens=["caphla-el", "mhcflurry"], targets=targets)
    assert partial[c1].n_items == partial[c2].n_items == 1_050_000
    assert partial[both].n_items == 2_100_000
    assert partial["mhcflurry"].n_items == 1_000_000
    assert partial["caphla-el"].n_items == 2_000_000


def test_screen_only_estimate_replays_separately_from_rank_cutoff(tmp_path, capsys):
    from topiary import load_proteome_run_spec

    fasta = tmp_path / "prame.fa"
    fasta.write_text(">PRAME\nLSFYGNSISISALQSLLQHLIGLSNLTHVLYPVPLESYEDIHGTL\n")
    args = [
        "predict-proteome", "--proteome-fasta", str(fasta), "--alleles", "HLA-DRB1*01:01",
        "--predictors", "hlaiipred", "--class2-lengths", "15", "--translation-model", "none",
        "--backend", "local", "--prefilter-predictors", "caphla-el", "--prefilter-max-rank", "2",
        "--dry-run-json", "--output-dir", str(tmp_path / "out"),
    ]
    rows = []
    for fraction in ("0.25", "1"):
        assert topiary_cli_main([*args, "--prefilter-retention-fraction", fraction]) == 0
        plan = json.loads(capsys.readouterr().out)
        path = tmp_path / "plan.json"
        path.write_text(json.dumps(plan))
        replay = load_proteome_run_spec(path)
        assert replay["prefilter_retention_fraction"] == float(fraction)
        assert replay["prefilter_max_rank"] == 2
        rows.append({p["predictor"]: p["n_items"] for p in plan["cost_and_schedule"]["predictors"]})
    assert rows[0]["caphla-el"] == rows[1]["caphla-el"] > 0
    assert rows[0]["hlaiipred"] == round(rows[1]["hlaiipred"] * 0.25) > 0


def test_class_ii_planning_requires_dp_dq_partners_even_without_model_catalog(monkeypatch):
    import mhctools.metadata

    monkeypatch.delattr(mhctools.metadata, "filter_supported_alleles", raising=False)
    incomplete = ["HLA-DPB1*04:01", "HLA-DQB1*02:01", "HLA-DPA1*01:03", "HLA-DQA1*05:01"]
    valid = ["HLA-DPA1*01:03/DPB1*04:01", "HLA-DQA1*05:01/DQB1*02:01", "HLA-DRB1*01:01"]
    caps = [resolve_predictor_capability("aegis")]
    report = build_allele_compatibility_matrix(caps, incomplete + valid)
    assert list(report.compatible_alleles_by_predictor["aegis"]) == valid
    assert [r["allele"] for r in report.skipped_pairs if "unpaired" in r["reason"]] == incomplete
    with pytest.raises(ValueError, match="unpaired"):
        build_allele_compatibility_matrix(caps, incomplete + valid, strict_alleles=True)


def test_combined_model_scores_and_calibrates_only_its_class_lengths(tmp_path):
    from topiary.proteome.local_execution import is_predictor_complete_in_archive

    class DualClass(_StubSlowDownstreamPredictor):
        name = "caphla-el"
        mhc_class = "both"
        min_peptide_length = 7
        max_peptide_length = 25
        flank_radius_n = flank_radius_c = 0
        requires_calibration = True

    fasta = tmp_path / "prame.fa"
    fasta.write_text(">PRAME\nLSFYGNSISISALQSLLQHLIGLSNLTHVLYPVPLESYEDIHGTL\n")
    a, dr = "HLA-A*02:01", "HLA-DRB1*01:01"
    model = DualClass()
    archive = predict_proteome(
        proteome_fasta=fasta, alleles=[a, dr], predictors=[model],
        class1_lengths=[9], class2_lengths=[15], translation_model="none", backend="local",
        output_dir=tmp_path / "out", live_progress=False,
    )
    contexts = archive.contexts()
    for allele, length in [(a, 9), (dr, 15)]:
        expected = set(contexts.loc[contexts.peptide_length == length, "peptide"])
        assert model.scored_by_allele[allele] == expected
        assert set(archive.pmhc(model.name, alleles=[allele]).peptide) == expected
    assert is_predictor_complete_in_archive(
        archive.root, resolve_predictor_capability(model), contexts, [a, dr],
        class_lengths={"I": [9], "II": [15]}, require_calibrated_ranks=False,
    ) == (True, 68)


def test_stale_colo829_catalog_does_not_override_verified_genotypes(monkeypatch):
    from topiary.proteome import alleles as catalog

    hit = SimpleNamespace(name="COLO 829", alleles=["HLA-C*03:04", "HLA-C*07:06"])
    registry = SimpleNamespace(lookup_cell_line_genotype=lambda name: hit)
    monkeypatch.setattr(catalog, "_try_import_hitlist_genotypes", lambda: registry)
    with pytest.raises(ValueError, match="--samples-file"):
        catalog.resolve_cell_line_profile("COLO829")
    assert resolve_allele_panels(alleles=["HLA-C*07:06"]).alleles == ("HLA-C*07:06",)
    hit.alleles[-1] = "HLA-C*07:01"
    assert catalog.resolve_cell_line_profile("COLO829").class1_alleles == ("HLA-C*03:04", "HLA-C*07:01")


def test_tapsmm_long_precursors_ignore_only_out_of_window_flanks(tmp_path):
    from topiary.proteome.local_execution import run_predictor_local

    inputs = pd.DataFrame({
        "context_id": [1, 2, 3],
        "peptide": ["SLLQHLIGLSNLTHV"] * 3,
        "n_flank": ["XQ", "QX", "QQ"],
        "c_flank": ["X", "", ""],
    })
    scores, counts = run_predictor_local(
        resolve_predictor_capability("human-tapsmm"), inputs, [], archive_dir=tmp_path
    )
    assert counts["n_skipped_unsupported_flank"] == 1
    assert ProteomeArchive(tmp_path).flank_exclusions("human-tapsmm").context_id.tolist() == [2]
    assert set(scores.n_flank) == {"XQ", "QQ"}
    assert scores.tapsmm_max_k0_4.nunique() == 1
