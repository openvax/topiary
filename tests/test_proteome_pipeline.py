"""Offline end-to-end tests for topiary.proteome and topiary predict-proteome (#956)."""

from __future__ import annotations

import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from topiary import (
    LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
    LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN,
    MODEL_PRESETS,
    PEPTIDE_TPM_COLUMN,
    RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN,
    RELATIVE_TRANSLATION_WEIGHT_COLUMN,
    ProteomeArchive,
    ProteomeExecutionPlan,
    extract_peptide_contexts,
    load_proteome_corpus,
    materialize_sample_table,
    plan_proteome_run,
    predict_proteome,
    resolve_execution_backend,
    resolve_predictor_capability,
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
                    pres_score, pres_pr = 0.95 if "A*02:01" in al else 0.15, 0.10 if "A*02:01" in al else 6.0
                    ba_val, ba_pr = 50.0, 0.40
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
    """Probability-only pMHC predictor needing on-the-fly reference %Rank calibration."""

    name = "caphla-el"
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
    assert manifest["schema"] == "topiary.proteome_archive.v1"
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
    cal_df = archive.calibration("caphla-el")
    assert cal_df is not None and not cal_df.empty
    pmhc = archive.pmhc("caphla-el")
    assert "caphla_el_pr" in pmhc.columns
    siin_pr = pmhc.loc[pmhc["peptide"] == "SIINFEKLA", "caphla_el_pr"].iloc[0]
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
    assert by_wave["hlapollo_cpu"].cwd == "/opt/HLApollo"

    # CLI dry-run JSON round-trip via `topiary predict-proteome`
    fasta_path = tmp_path / "mini.fa"
    fasta_path.write_text(">P1\nAAAAMMMSIINFEKLAVVVVVV\n", encoding="utf-8")
    rc = topiary_cli_main([
        "predict-proteome",
        "--proteome-fasta", str(fasta_path),
        "--alleles", "HLA-A*02:01",
        "--model-preset", "class1-core",
        "--lengths", "8-10",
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
    cal_before = arch_cal1.calibration("caphla-el")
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
    cal_after = arch_cal2.calibration("caphla-el")
    assert cal_after is not None
    assert set(cal_after["peptide"]) != set(cal_before["peptide"])
