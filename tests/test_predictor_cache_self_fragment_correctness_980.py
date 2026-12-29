"""Regression tests for predictor, cache, self-proteome, fragment, and synthesis fixes (#980)."""

from __future__ import annotations

import gzip
import math
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from mhctools import Kind, Panel, PeptideInput, PeptideResult, Prediction
from mhctools.base_predictor import BasePredictor

from topiary import (
    CachedPredictor,
    ProteinFragment,
    SelfProteome,
    TopiaryPredictor,
    allele_species,
    alleles_incompatible_with_species,
    derive_mhc_class,
    derive_mhc_gene,
    derive_mhc_species,
    fragments_from_dataframe,
    fragments_from_orf_annotations,
    fragments_from_variants,
    nc_orf_fragments_from_isovar_result,
    predict_orfdata_translation_weights,
    predict_protein_synthesis_rate,
    read_parquet,
    to_parquet,
)
from topiary._predictor_frames import _attach_expression_data, _clip_aligned_window
from topiary._predictor_specs import model_accepts_peptide_length
from topiary.evidence import attach_rna_evidence_columns
from topiary.peptide_occurrences import _validate_occurrence_model, _validate_partition_predictions
from topiary.predictor import _WT_OFFSET_COLUMN
from topiary.properties import add_peptide_properties, peptide_properties
from topiary.protein_inputs import predict_panel_proteins
from topiary.protein_synthesis import (
    LN_TRANSLATION_EFFICIENCY_UNITS,
    LOG2_TRANSLATION_EFFICIENCY_UNITS,
    TRANSLATION_RATE_COLUMN,
    _normalize_orfdata_translation_frame,
)
from topiary.ranking.kinds import format_allele_set
from topiary.self_binding import _measurement


class _MockSingleAllelePredictor(BasePredictor):
    def __init__(self, alleles, *, min_len=8, max_len=11):
        super().__init__(
            alleles=alleles,
            default_peptide_lengths=[9],
            min_peptide_length=min_len,
            max_peptide_length=max_len,
        )

    @property
    def predictor_name(self):
        return "mock_single"

    @property
    def predictor_version(self):
        return "1.0"

    def kind_support(self):
        return {Kind.pMHC_affinity: {"mhc_dependence": "single_allele", "mhc_class": "I"}}

    def predict(self, peptides, n_flanks=None, c_flanks=None):
        return [
            PeptideResult(
                preds=tuple(
                    Prediction(
                        kind=Kind.pMHC_affinity,
                        score=0.8,
                        peptide=pep,
                        allele=allele,
                        value=100.0 + len(pep),
                        percentile_rank=1.0,
                        predictor_name=self.predictor_name,
                        predictor_version=self.predictor_version,
                    )
                    for allele in self.alleles
                ),
            )
            for pep in peptides
        ]


class _MockHaplotypePredictor(BasePredictor):
    def __init__(self, alleles, *, min_len=8, max_len=10):
        super().__init__(
            alleles=alleles,
            default_peptide_lengths=[9],
            min_peptide_length=min_len,
            max_peptide_length=max_len,
        )

    @property
    def predictor_name(self):
        return "mock_hap"

    @property
    def predictor_version(self):
        return "1.0"

    def kind_support(self):
        return {Kind.pMHC_presentation: {"mhc_dependence": "haplotype", "mhc_class": "I"}}

    def predict(self, peptides, n_flanks=None, c_flanks=None):
        allele = self.alleles[0]
        return [
            PeptideResult(
                preds=(
                    Prediction(
                        kind=Kind.pMHC_presentation,
                        score=0.9,
                        peptide=pep,
                        allele=allele,
                        percentile_rank=0.5,
                        predictor_name=self.predictor_name,
                        predictor_version=self.predictor_version,
                    ),
                ),
            )
            for pep in peptides
        ]


def test_mixed_panel_stamps_dependence_preserves_wt_and_enforces_length_bounds():
    alleles = ["HLA-A*02:01", "HLA-B*07:02"]
    panel = Panel(
        [
            _MockHaplotypePredictor(alleles, min_len=8, max_len=10),
            _MockSingleAllelePredictor(alleles, min_len=8, max_len=11),
        ]
    )

    assert model_accepts_peptide_length(panel, 9) is True
    assert model_accepts_peptide_length(panel, 15) is False

    scanned = predict_panel_proteins(panel, {"prot": "AAASIINFEKLAAA"}, peptide_lengths=[9])
    assert "prediction_mhc_dependence" in scanned.columns
    hap_rows = scanned[scanned["kind"] == "pMHC_presentation"]
    sa_rows = scanned[scanned["kind"] == "pMHC_affinity"]
    assert set(hap_rows["prediction_mhc_dependence"]) == {"haplotype"}
    assert set(sa_rows["prediction_mhc_dependence"]) == {"single_allele"}

    attached = TopiaryPredictor._attach_allele_set(scanned.copy(), panel)
    assert set(attached.loc[attached["kind"] == "pMHC_presentation", "allele_set"]) == {
        "HLA-A*02:01,HLA-B*07:02"
    }
    assert attached.loc[attached["kind"] == "pMHC_affinity", "allele_set"].map(
        lambda v: pd.isna(v) or v == ""
    ).all()

    frag = ProteinFragment(
        fragment_id="f1",
        source_type="variant:snv",
        sequence="AAASIINFEKLAAA",
        reference_sequence="AAASIINLEKLAAA",
        target_intervals=[(7, 8)],
    )
    predictor = TopiaryPredictor(models=panel, predict_wt=True)
    res = predictor.predict_from_fragments([frag])
    mut_rows = res[res["peptide"] == "SIINFEKLAA"[:9]]
    assert not mut_rows.empty
    assert mut_rows["wt_score"].notna().all()


def test_filter_wt_rows_to_baseline_context_case_and_internal_empty_flank():
    wt_df = pd.DataFrame(
        [
            {
                "fragment_id": "f1",
                _WT_OFFSET_COLUMN: 3,
                "wt_peptide_length": 8,
                "peptide": "SIINFEKL",
                "n_flank": "aaa",
                "c_flank": "ggg",
                "prediction_flanks_supplied": True,
                "prediction_n_flank_limit": 5,
                "prediction_c_flank_limit": 5,
                "score": 0.9,
            },
            {
                "fragment_id": "f1",
                _WT_OFFSET_COLUMN: 3,
                "wt_peptide_length": 8,
                "peptide": "SIINFEKL",
                "n_flank": "",
                "c_flank": "GGG",
                "prediction_flanks_supplied": True,
                "prediction_n_flank_limit": 5,
                "prediction_c_flank_limit": 5,
                "score": 0.1,
            },
        ]
    )
    wt_df["prediction_flanks_supplied"] = wt_df["prediction_flanks_supplied"].astype("boolean")
    predictor = TopiaryPredictor(models=_MockSingleAllelePredictor(["HLA-A*02:01"]))
    # Baseline has AAA before SIINFEKL (internal start=3) and GGG after.
    matched = predictor._filter_wt_rows_to_baseline_context(wt_df, {"f1": "AAASIINFEKLGGG"})
    assert len(matched) == 1
    assert matched.iloc[0]["score"] == pytest.approx(0.9)


def test_self_proteome_empty_nearest_schema_and_blosum_selenocysteine_tie_break():
    ref = SelfProteome.from_peptides(
        {"mut_like": "SIINFEKL", "seleno": "SIINUEKL"},
        peptide_lengths=[8],
    )
    empty = ref.nearest([], metric="blosum62")
    assert empty.empty
    assert "peptide" in empty.columns
    assert "self_nearest_peptide" in empty.columns
    assert "self_nearest_edit_distance" in empty.columns
    assert "self_nearest_blosum_distance" in empty.columns

    hit = ref.nearest(["SIINUEKL"], metric="blosum62", include_indels=False)
    assert hit.iloc[0]["self_nearest_peptide"] == "SIINUEKL"
    assert hit.iloc[0]["self_nearest_blosum_distance"] == 15


def test_semicolon_class2_pairs_and_format_allele_set_nulls():
    pair = "HLA-DQA1*01:01;DQB1*06:02"
    sp = allele_species(pair)
    assert sp is not None and sp.name == "Homo sapiens"
    s = pd.Series([pair])
    assert derive_mhc_class(s).iloc[0] == "II"
    assert derive_mhc_species(s).iloc[0] == "HLA"
    assert pd.notna(derive_mhc_gene(s).iloc[0])
    assert alleles_incompatible_with_species([pair], "homo_sapiens") == []

    formatted = format_allele_set(["HLA-B*07:02", None, float("nan"), "", "nan", "HLA-A*02:01"])
    assert formatted == "HLA-A*02:01,HLA-B*07:02"


def test_peptide_properties_lowercase_selenocysteine_and_unknown_residue():
    upper_scalar = peptide_properties("SIINFEKL")
    lower_scalar = peptide_properties("siinfekl")
    for k, val in upper_scalar.items():
        assert lower_scalar[k] == pytest.approx(val, nan_ok=True)

    df_out = add_peptide_properties(
        pd.DataFrame({"peptide": ["SIINFEKL", "siinfekl", "SIINUEKL", "SIINXEKL"]})
    )
    assert df_out.loc[1, "molecular_weight"] == pytest.approx(df_out.loc[0, "molecular_weight"])
    assert df_out.loc[2, "molecular_weight"] > 0
    assert math.isfinite(df_out.loc[2, "molecular_weight"])
    assert math.isnan(df_out.loc[3, "molecular_weight"])
    assert math.isnan(peptide_properties("SIINXEKL")["molecular_weight"])
    assert peptide_properties("SIINUEKL")["molecular_weight"] > 0


def test_cached_predictor_parquet_roundtrip_missing_flanks_allele_set_nan_and_tsv_comments(tmp_path):
    pi = PeptideInput("SIINFEKL")
    df = pd.DataFrame(
        [
            {
                "peptide": "SIINFEKL",
                "allele": "HLA-A*02:01",
                "peptide_length": 8,
                "kind": "pMHC_affinity",
                "value": 42.0,
                "affinity": 42.0,
                "percentile_rank": 0.4,
                "score": 0.9,
                "prediction_method_name": "mock",
                "predictor_version": "1.0",
                "peptide_input": pi.to_dict(),
                "measurement_context": {},
                "allele_set": "HLA-B*07:02,HLA-A*02:01",
                "n_flank": "",
                "c_flank": "",
                "prediction_flanks_supplied": True,
            },
            {
                "peptide": "NAN",
                "allele": "HLA-A*02:01",
                "peptide_length": 3,
                "kind": "pMHC_affinity",
                "value": 500.0,
                "affinity": 500.0,
                "percentile_rank": 5.0,
                "score": 0.2,
                "prediction_method_name": "mock",
                "predictor_version": "1.0",
                "peptide_input": None,
                "measurement_context": {},
                "allele_set": "",
                "n_flank": "",
                "c_flank": "",
                "prediction_flanks_supplied": False,
            },
        ]
    )
    cache = CachedPredictor(df)
    assert cache.to_dataframe().loc[0, "allele_set"] == "HLA-A*02:01,HLA-B*07:02"

    pq_path = tmp_path / "cache.parquet"
    cache.save(pq_path)
    reloaded = CachedPredictor.from_topiary_output(pq_path)
    assert len(reloaded.to_dataframe()) == 2
    assert reloaded.to_dataframe().loc[0, "measurement_context"] == {}

    # Missing (None/NaN) flanks when prediction_flanks_supplied=True must raise.
    bad_flanks = df.iloc[:1].copy()
    bad_flanks["n_flank"] = None
    with pytest.raises(ValueError, match="prediction_flanks_supplied=True"):
        CachedPredictor(bad_flanks)

    # Permuted allele_set with conflicting value must be detected as a conflict.
    conflict_df = pd.concat([df.iloc[:1], df.iloc[:1]], ignore_index=True)
    conflict_df.loc[1, "allele_set"] = "HLA-A*02:01,HLA-B*07:02"
    conflict_df.loc[1, "affinity"] = 999.0
    with pytest.raises(ValueError, match="conflict|disagree|Ambiguous"):
        CachedPredictor(conflict_df)

    # from_tsv with columns= skips leading '#' comment lines (plain and gzipped).
    tsv_text = (
        "#topiary_version=6.55.3\n"
        "#model:mock=1.0\n"
        "pep\tmhc\tk\tic50\trank\n"
        "SIINFEKL\tHLA-A*02:01\tpMHC_affinity\t42.0\t0.5\n"
    )
    tsv_path = tmp_path / "commented.tsv.gz"
    with gzip.open(tsv_path, "wt", encoding="utf-8") as fh:
        fh.write(tsv_text)
    loaded_tsv = CachedPredictor.from_tsv(
        tsv_path,
        columns={
            "peptide": "pep",
            "allele": "mhc",
            "kind": "k",
            "affinity": "ic50",
            "percentile_rank": "rank",
        },
        prediction_method_name="mock",
        predictor_version="1.0",
    )
    assert list(loaded_tsv.to_dataframe()["peptide"]) == ["SIINFEKL"]


def test_isovar_ncorf_gene_id_and_mapping_expression_and_no_filter_resurrection(monkeypatch):
    nc_cand = {
        "candidate_id": "nc1",
        "orf_id": "ORF1",
        "protein_sequence": "MSVSLKAAAKL",
        "gene_id": "ENSG000001",
        "gene_name": "TESTGENE",
        "transcript_id": "ENST000001",
        "mutation_interval": (3, 4),
    }
    fake_result = SimpleNamespace(
        variant=SimpleNamespace(short_description="chr1 g.100A>G"),
        protein_sequence=None,
        passes_all_filters=False,
        nc_orf_protein_candidates=[nc_cand],
        gene_id="ENSG000001",
        gene_name="TESTGENE",
    )
    frags = nc_orf_fragments_from_isovar_result(
        fake_result,
        gene_expression=MappingProxyType({"ENSG000001": 12.5}),
        transcript_expression=MappingProxyType({"ENST000001": 8.0}),
    )
    assert len(frags) == 1
    assert frags[0].gene_id == "ENSG000001"
    assert frags[0].gene_expression == pytest.approx(12.5)
    assert frags[0].transcript_expression == pytest.approx(8.0)

    # fragments_from_orf_annotations accepts non-dict MappingProxyType expression.
    outcome = SimpleNamespace(
        unresolved_reason=None,
        hypothesis=None,
        initiation_efficiency_delta=None,
        mutant=SimpleNamespace(
            protein_sequence="MAAAAKLLLL",
            termination="stop",
            start_codon_present=True,
            initiation_efficiency=None,
        ),
        baseline=SimpleNamespace(
            protein_sequence="MAAAARLLLL",
            initiation_efficiency=None,
        ),
        effect=SimpleNamespace(
            short_description="p.R6K",
            modifies_protein_sequence=True,
            aa_mutation_start_offset=5,
            aa_mutation_end_offset=6,
            original_protein_sequence="MAAAARLLLL",
            mutant_protein_sequence="MAAAAKLLLL",
        ),
    )
    ann = SimpleNamespace(
        variants=[SimpleNamespace(short_description="chr1 g.100A>G")],
        orf_id="ORF1",
        reference=None,
        effect=None,
        unresolved_reason=None,
        to_dict=lambda: {"orf_id": "ORF1"},
        record=SimpleNamespace(
            orf_id="ORF1",
            biotype="lncRNA",
            source="test",
            start_codon="ATG",
            gene_name="TESTGENE",
            gene_id="ENSG000001",
            transcript_id="ENST000001",
        ),
        outcomes=[outcome],
    )
    orf_frags = fragments_from_orf_annotations(
        [ann],
        8,
        gene_expression=MappingProxyType({"ENSG000001": 15.0}),
        transcript_expression=MappingProxyType({"ENST000001": 7.5}),
    )
    assert len(orf_frags) == 1
    assert orf_frags[0].gene_expression == pytest.approx(15.0)
    assert orf_frags[0].transcript_expression == pytest.approx(7.5)

    # Ensure reference_fallback="always" does NOT resurrect Isovar-assembled
    # proteins that explicitly failed filter_thresholds.
    import isovar as isovar_mod
    import topiary.io_isovar as io_isovar_mod

    assembled_failed = SimpleNamespace(
        variant="V_FAILED_FILTER",
        varcode_effects=None,
    )
    no_rna_assembly = SimpleNamespace(
        variant="V_NO_ASSEMBLY",
        varcode_effects=None,
    )

    monkeypatch.setattr(
        isovar_mod,
        "run_isovar",
        lambda *args, **kwargs: [assembled_failed, no_rna_assembly],
    )

    def _fake_extract(res):
        if res is assembled_failed:
            return {
                "protein_sequence": "MSVSLKAAAKL",
                "passes_all_filters": False,
                "gene_id": None,
                "normal_rna": None,
                "variant_label": "V_FAILED_FILTER",
            }
        return {
            "protein_sequence": None,
            "passes_all_filters": False,
            "gene_id": None,
            "normal_rna": None,
            "variant_label": "V_NO_ASSEMBLY",
        }

    fallback_seen = []

    monkeypatch.setattr(io_isovar_mod, "_extract_isovar_result", _fake_extract)
    monkeypatch.setattr(io_isovar_mod, "_rna_alt_fallback_fragments", lambda *a, **kw: [])
    monkeypatch.setattr(
        io_isovar_mod,
        "_resolve_effects",
        lambda vs, **kw: (fallback_seen.extend(list(vs)) or []),
    )
    monkeypatch.setattr(io_isovar_mod, "fragments_from_effects", lambda *a, **kw: [])

    fragments_from_variants(
        ["V_FAILED_FILTER", "V_NO_ASSEMBLY"],
        alignment_file="dummy.bam",
        reference_fallback="always",
        require_passing_filters=True,
    )
    assert fallback_seen == ["V_NO_ASSEMBLY"]

    # DNA-only path with nc_orf_catalog must materialize a single-pass iterator
    # so both coding effects and ncORF annotation see all variants (#980).
    ncorf_seen = []
    monkeypatch.setattr(
        io_isovar_mod,
        "fragments_from_ncorf_variants",
        lambda vs, *a, **kw: (ncorf_seen.extend(list(vs)) or []),
    )
    fallback_seen.clear()
    fragments_from_variants(
        iter(["V1", "V2"]),
        nc_orf_catalog=object(),
    )
    assert fallback_seen == ["V1", "V2"]
    assert ncorf_seen == ["V1", "V2"]


def test_protein_synthesis_dna_log2_consistency_bool_transfer_and_bad_sizes():
    peptide_tx = {"PEP": ["ENST000001.1", "ENST000002.1"]}
    log2_scores = {"ENST000001.1": 1.0, "ENST000002.1": 3.0}
    ln_scores = {k: v * math.log(2.0) for k, v in log2_scores.items()}

    dna_log2 = predict_protein_synthesis_rate(
        peptide_tx,
        transcript_tpm=None,
        transcript_translation=log2_scores,
        translation_units=LOG2_TRANSLATION_EFFICIENCY_UNITS,
        alpha=0.5,
    )
    dna_ln = predict_protein_synthesis_rate(
        peptide_tx,
        transcript_tpm=None,
        transcript_translation=ln_scores,
        translation_units=LN_TRANSLATION_EFFICIENCY_UNITS,
        alpha=0.5,
    )
    equal_tpm_log2 = predict_protein_synthesis_rate(
        peptide_tx,
        transcript_tpm={"ENST000001.1": 10.0, "ENST000002.1": 10.0},
        transcript_translation=log2_scores,
        translation_units=LOG2_TRANSLATION_EFFICIENCY_UNITS,
        alpha=0.5,
    )
    assert dna_log2.loc[0, TRANSLATION_RATE_COLUMN] == pytest.approx(
        dna_ln.loc[0, TRANSLATION_RATE_COLUMN]
    )
    assert dna_log2.loc[0, TRANSLATION_RATE_COLUMN] == pytest.approx(
        equal_tpm_log2.loc[0, TRANSLATION_RATE_COLUMN]
    )

    raw_orf = pd.DataFrame(
        [
            {
                "transcript_id": "ENST000001.1",
                "ln_translation_efficiency_residual": 0.25,
                "units": "ln_compositional_regression_residual",
                "transfer": "False",
            }
        ]
    )
    norm = _normalize_orfdata_translation_frame(
        raw_orf,
        species="human",
        assembly=None,
        ensembl_release=None,
        selected_panel="mean",
        alpha=None,
    )
    assert norm.attrs["transfer"] is False

    bad_sizes = pd.DataFrame(
        [
            {"transcript_id": "T1", "tx_sequence": "A" * 60, "utr5_size": "abc", "cds_size": 30},
            {"transcript_id": "T2", "tx_sequence": "A" * 60, "utr5_size": 15.5, "cds_size": 30},
            {"transcript_id": "T3", "tx_sequence": "A" * 60, "utr5_size": float("inf"), "cds_size": 30},
        ]
    )
    out = predict_orfdata_translation_weights(bad_sizes, model=object())
    assert list(out["unavailable_reason"]) == ["incomplete_cds", "incomplete_cds", "incomplete_cds"]


def test_fragments_from_dataframe_nan_sequence_subject_validation_and_window_annotations():
    df = pd.DataFrame(
        [
            {"peptide": "NAN", "n_rna_alt": 5, "rna_evidence_subject": "reads"},
            {"peptide": "NAT", "n_rna_alt": 3, "rna_evidence_subject": "fragments"},
        ]
    )
    frags = fragments_from_dataframe(df)
    assert [f.sequence for f in frags] == ["NAN", "NAT"]
    assert frags[0].n_rna_alt_reads == 5
    assert frags[1].n_rna_alt_fragments == 3

    bad = pd.DataFrame([{"peptide": "SIINFEKL", "n_rna_alt": 5, "rna_evidence_subject": "molecules"}])
    with pytest.raises(ValueError, match="rna_evidence_subject"):
        fragments_from_dataframe(bad)

    frag = ProteinFragment(
        fragment_id="f_win",
        source_type="variant:snv",
        sequence="AAAAASIINFEKLGGGGG",
        target_intervals=[(8, 9)],
        annotations={
            "fusion_junction_position": None,
            "rna_assembled_interval": (4, 15),
        },
    )
    cropped = frag.window_around_targets(padding=3)
    assert cropped is not None
    assert cropped.annotations["fusion_junction_position"] is None
    offset = cropped.annotations["source_sequence_offset"]
    assert offset > 0
    assert cropped.annotations["rna_assembled_interval"] == (
        max(0, 4 - offset),
        min(len(cropped.sequence), 15 - offset),
    )


def test_attach_rna_evidence_columns_preserves_existing_subject_and_detects_conflict():
    df = pd.DataFrame(
        {
            "n_rna_alt_reads": [10, pd.NA],
            "rna_evidence_subject": [pd.NA, "fragments"],
        }
    )
    out = attach_rna_evidence_columns(df)
    assert list(out["rna_evidence_subject"]) == ["reads", "fragments"]

    conflict = pd.DataFrame(
        {
            "n_rna_alt_reads": [10],
            "rna_evidence_subject": ["fragments"],
        }
    )
    with pytest.raises(ValueError, match="contradicting"):
        attach_rna_evidence_columns(conflict)


def test_clip_aligned_window_upstream_stop_and_expression_collision():
    assert _clip_aligned_window("AAA*BBBCCC", 10, 5, 9) is None
    assert _clip_aligned_window("AAABBB*CCC", 10, 3, 9) == "BBB"

    preds = pd.DataFrame({"gene_id": ["G1"], "gene_tpm": [1.0]})
    expr = pd.DataFrame({"gene_id": ["G1"], "tpm": [20.0]})
    with pytest.raises(ValueError, match="collision"):
        _attach_expression_data(preds, {"gene": [("gene", "gene_id", expr)]})


def test_self_binding_measurement_int_float_agreement():
    r1 = {"value": 50, "score": 1, "percentile_rank": 2, "value_unit": "nM", "n_flank": "", "c_flank": ""}
    r2 = {"value": 50.0, "score": 1.0, "percentile_rank": 2.0, "value_unit": "nM", "n_flank": "", "c_flank": ""}
    rec, status = _measurement([r1, r2], "value")
    assert status == "reported"
    assert rec is not None


def test_parquet_roundtrip_mixed_str_and_float_object_column(tmp_path):
    df = pd.DataFrame({"peptide": ["SIINFEKL", "GILGFVFTL"], "mixed_col": ["text", 1.25]})
    path = tmp_path / "mixed.parquet"
    to_parquet(df, path)
    loaded = read_parquet(path).df
    assert list(loaded["mixed_col"]) == ["text", 1.25]


def test_validate_partition_predictions_rejects_blank_flank_when_positive_limit():
    class _AsymmetricFlankModel:
        alleles = ["HLA-A*02:01"]
        uses_flanking_sequences = True

        def predict_dataframe(self, *args, **kwargs):
            return pd.DataFrame()

        def kind_support(self):
            return {Kind.pMHC_presentation: {"mhc_dependence": "single_allele"}}

        def protein_input_flank_lengths(self):
            return (0, 5)

    spec = _validate_occurrence_model(_AsymmetricFlankModel())
    flank_contexts = {"SIINFEKL": ("AAAAA", "GGGGG")}

    # N-flank limit is 0 -> blank n_flank is valid; non-empty c_flank matches.
    ok_pred = pd.DataFrame(
        [
            {
                "peptide": "SIINFEKL",
                "allele": "HLA-A*02:01",
                "kind": "pMHC_presentation",
                "n_flank": "",
                "c_flank": "GGGGG",
            }
        ]
    )
    _validate_partition_predictions(
        ok_pred, peptides=["SIINFEKL"], model_spec=spec, flank_contexts=flank_contexts
    )

    # C-flank limit is 5 > 0 -> blank c_flank when expected is "GGGGG" must fail.
    bad_pred = ok_pred.copy()
    bad_pred["c_flank"] = ""
    with pytest.raises(ValueError, match="flank context"):
        _validate_partition_predictions(
            bad_pred, peptides=["SIINFEKL"], model_spec=spec, flank_contexts=flank_contexts
        )
