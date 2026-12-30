"""Parity and regression tests for PR P4 (#982): predictor, occurrences, evidence, fragments, synthesis."""

import numpy as np
import pandas as pd
import pytest

from mhctools import Kind, Panel, PeptideResult, Prediction
from topiary import (
    ProteinFragment,
    SelfProteome,
    TopiaryPredictor,
    aggregate_evidence_across_samples,
    attach_dna_evidence,
    attach_protein_synthesis_rate,
    attach_rna_evidence,
    fragments_from_dataframe,
    from_predictions,
    predict_peptide_occurrences,
)
from topiary.protein_predictions import validate_protein_predictions
from topiary.protein_synthesis import _split_transcript_id_and_version


class _CountingFlankBlindModel:
    """Flank-blind protein/peptide model recording every scored peptide and stage."""

    alleles = ["HLA-A*02:01"]
    default_peptide_lengths = [8]
    uses_flanking_sequences = False
    predictor_name = "blind"
    predictor_version = "1.0"

    def __init__(self):
        self.protein_calls: list[dict[str, str]] = []
        self.peptide_calls: list[list[str]] = []

    def kind_support(self):
        return {
            Kind.pMHC_affinity: {"mhc_dependence": "single_allele", "mhc_class": "I"},
        }

    def protein_input_flank_lengths(self):
        return (0, 0)

    def _score_peptide(self, pep: str) -> float:
        # Deterministic score: peptides starting with 'A' are strong binders (10 nM), else 900 nM.
        return 10.0 if pep.startswith("A") else 900.0

    def predict_proteins_dataframe(self, named_sequences):
        self.protein_calls.append(dict(named_sequences))
        rows = []
        for name, seq in named_sequences.items():
            for off in range(len(seq) - 7):
                pep = seq[off : off + 8]
                val = self._score_peptide(pep)
                rows.append(
                    {
                        "source_sequence_name": name,
                        "offset": off,
                        "peptide": pep,
                        "allele": "HLA-A*02:01",
                        "kind": "pMHC_affinity",
                        "value": val,
                        "score": 1.0 / val,
                        "percentile_rank": 0.5 if val < 100 else 20.0,
                        "predictor_name": self.predictor_name,
                        "predictor_version": self.predictor_version,
                    }
                )
        return pd.DataFrame(rows)

    def predict(self, peptides, n_flanks=None, c_flanks=None):
        self.peptide_calls.append(list(peptides))
        out = []
        for pep in peptides:
            val = self._score_peptide(pep)
            out.append(
                PeptideResult(
                    preds=(
                        Prediction(
                            peptide=pep,
                            allele="HLA-A*02:01",
                            kind=Kind.pMHC_affinity,
                            value=val,
                            score=1.0 / val,
                            percentile_rank=0.5 if val < 100 else 20.0,
                            predictor_name=self.predictor_name,
                            predictor_version=self.predictor_version,
                        ),
                    )
                )
            )
        return out

    def predict_dataframe(self, peptides, **kwargs):
        self.peptide_calls.append(list(peptides))
        rows = []
        for pep in peptides:
            val = self._score_peptide(pep)
            rows.append(
                {
                    "peptide": pep,
                    "allele": "HLA-A*02:01",
                    "kind": "pMHC_affinity",
                    "value": val,
                    "score": 1.0 / val,
                    "percentile_rank": 0.5 if val < 100 else 20.0,
                    "predictor_name": self.predictor_name,
                    "predictor_version": self.predictor_version,
                }
            )
        return pd.DataFrame(rows)


class _CountingFlankLimitedModel:
    """Flank-aware model with declared (2, 2) flank limits."""

    alleles = ["HLA-A*02:01"]
    default_peptide_lengths = [8]
    uses_flanking_sequences = True
    predictor_name = "flank2"
    predictor_version = "1.0"

    def __init__(self):
        self.calls: list[tuple[list[str], list[str], list[str]]] = []

    def kind_support(self):
        return {
            Kind.pMHC_affinity: {"mhc_dependence": "single_allele", "mhc_class": "I"},
        }

    def protein_input_flank_lengths(self):
        return (2, 2)

    def predict(self, peptides, *, n_flanks=None, c_flanks=None):
        nfs = list(n_flanks) if n_flanks is not None else [""] * len(peptides)
        cfs = list(c_flanks) if c_flanks is not None else [""] * len(peptides)
        self.calls.append((list(peptides), nfs, cfs))
        out = []
        for pep, nf, cf in zip(peptides, nfs, cfs, strict=True):
            val = float(sum(ord(ch) for ch in (nf + pep + cf)))
            out.append(
                PeptideResult(
                    preds=(
                        Prediction(
                            peptide=pep,
                            n_flank=nf,
                            c_flank=cf,
                            allele="HLA-A*02:01",
                            kind=Kind.pMHC_affinity,
                            value=val,
                            score=1.0 / val,
                            percentile_rank=1.0,
                            predictor_name=self.predictor_name,
                            predictor_version=self.predictor_version,
                        ),
                    )
                )
            )
        return out

    def predict_dataframe(self, peptides, *, n_flanks=None, c_flanks=None):
        nfs = list(n_flanks) if n_flanks is not None else [""] * len(peptides)
        cfs = list(c_flanks) if c_flanks is not None else [""] * len(peptides)
        self.calls.append((list(peptides), nfs, cfs))
        rows = []
        for pep, nf, cf in zip(peptides, nfs, cfs, strict=True):
            # Value depends on trimmed flanks so WT vs MT flank differences are observable.
            val = float(sum(ord(ch) for ch in (nf + pep + cf)))
            rows.append(
                {
                    "peptide": pep,
                    "n_flank": nf,
                    "c_flank": cf,
                    "allele": "HLA-A*02:01",
                    "kind": "pMHC_affinity",
                    "value": val,
                    "score": 1.0 / val,
                    "percentile_rank": 1.0,
                    "predictor_name": self.predictor_name,
                    "predictor_version": self.predictor_version,
                    "prediction_flanks_supplied": n_flanks is not None,
                    "prediction_n_flank_limit": 2 if n_flanks is not None else None,
                    "prediction_c_flank_limit": 2 if c_flanks is not None else None,
                }
            )
        return pd.DataFrame(rows)

    def predict_proteins_dataframe(self, named_sequences):
        peps, nfs, cfs, srcs, offs = [], [], [], [], []
        for name, seq in named_sequences.items():
            for off in range(len(seq) - 7):
                peps.append(seq[off : off + 8])
                nfs.append(seq[max(0, off - 2) : off])
                cfs.append(seq[off + 8 : off + 10])
                srcs.append(name)
                offs.append(off)
        df = self.predict_dataframe(peps, n_flanks=nfs, c_flanks=cfs)
        df["source_sequence_name"] = srcs
        df["offset"] = offs
        return df


def test_defer_wt_and_self_nearest_past_filter_by_and_preserve_empty_schema():
    # Two fragments: f_keep produces a strong binder ('AAAAAAAA' -> 10 nM),
    # f_drop produces only weak binders ('GGGGGGGG' -> 900 nM).
    f_keep = ProteinFragment.from_variant(
        sequence="AAAAAAAA",
        reference_sequence="AAAACAAA",
        mutation_start=4,
        mutation_end=5,
        inframe=True,
    )
    f_drop = ProteinFragment.from_variant(
        sequence="GGGGGGGG",
        reference_sequence="GGGGMGGG",
        mutation_start=4,
        mutation_end=5,
        inframe=True,
    )
    proteome = SelfProteome.from_peptides(
        {"ref1": "AAAACAAA", "ref2": "GGGGMGGG"}, peptide_lengths=[8]
    )
    nearest_queries: list[list[str]] = []
    orig_nearest = proteome.nearest

    def tracked_nearest(peptides, *args, **kwargs):
        nearest_queries.append(list(peptides))
        return orig_nearest(peptides, *args, **kwargs)

    proteome.nearest = tracked_nearest  # type: ignore[method-assign]

    # Case 1: filter_by does NOT reference wt_* or self_nearest_* -> both deferred!
    model = _CountingFlankBlindModel()
    predictor = TopiaryPredictor(
        models=model,
        filter_by="affinity.value <= 100",
        predict_wt=True,
        self_proteome=proteome,
        predict_self_nearest=True,
    )
    df = predictor.predict_from_fragments([f_keep, f_drop])
    assert df["peptide"].tolist() == ["AAAAAAAA"]
    assert df["wt_value"].notna().all()
    assert df["self_nearest_peptide"].tolist() == ["AAAACAAA"]
    assert df["self_nearest_value"].notna().all()
    # SelfProteome.nearest only received the surviving peptide 'AAAAAAAA', never 'GGGGGGGG'.
    assert nearest_queries == [["AAAAAAAA"]]
    # WT and self-nearest model calls never scored 'GGGGMGGG'.
    assert all("GGGGMGGG" not in call for call in model.peptide_calls)

    # Case 2: filter_by rejects ALL rows -> empty frame still carries WT and self_nearest schema!
    nearest_queries.clear()
    model_empty = _CountingFlankBlindModel()
    pred_empty = TopiaryPredictor(
        models=model_empty,
        filter_by="affinity.value < 0",
        predict_wt=True,
        self_proteome=proteome,
        predict_self_nearest=True,
    )
    empty_df = pred_empty.predict_from_fragments([f_keep, f_drop])
    assert empty_df.empty
    for col in (
        "wt_value",
        "wt_score",
        "wt_affinity",
        "wt_percentile_rank",
        "self_nearest_peptide",
        "self_nearest_value",
    ):
        assert col in empty_df.columns
    # No wasted nearest() query on filtered-out peptides (only empty schema call).
    assert nearest_queries == [[]]

    # Case 3: filter_by DOES reference wt_* -> WT still runs before filter_by and matches.
    model_wt_filter = _CountingFlankBlindModel()
    pred_wt = TopiaryPredictor(
        models=model_wt_filter,
        filter_by="wt.affinity.value <= 100",
        predict_wt=True,
    )
    wt_df = pred_wt.predict_from_fragments([f_keep, f_drop])
    assert wt_df["peptide"].tolist() == ["AAAAAAAA"]


def test_wt_identical_peptide_and_flanks_reuses_primary_score_but_flank_diff_rescores():
    # Flank-blind: mutation at position 10 (length 11 -> offsets 0,1,2 have identical 8-mer,
    # offset 3 differs). Identical 8-mers reuse primary scores; WT model only sees offset 3.
    frag = ProteinFragment.from_variant(
        sequence="MKLAVGTYRRV",
        reference_sequence="MKLAVGTYRRA",
        mutation_start=10,
        mutation_end=11,
        inframe=True,
    )
    blind = _CountingFlankBlindModel()
    df_blind = TopiaryPredictor(
        models=blind, predict_wt=True, only_novel_epitopes=False
    ).predict_from_fragments([frag])
    assert len(df_blind) == 4
    identical = df_blind[df_blind["peptide"] == df_blind["wt_peptide"]]
    assert len(identical) == 3
    assert (identical["wt_value"] == identical["value"]).all()
    # WT model call only ran on the 1 differing WT peptide 'AVGTYRRA', not the 3 identical ones.
    wt_scored_peps = [p for call in blind.peptide_calls for p in call]
    assert wt_scored_peps == ["AVGTYRRA"]

    # Flank-limited (2, 2): mutation at position 13 (length 14).
    # Offset 0 (0..8) has C-flank positions 8..10 (mutation at 13 is outside (2,2) -> REUSED).
    # Offset 4 (4..12) has wt_peptide == peptide, BUT C-flank is 12..14 which includes pos 13 -> RESCORED!
    frag_flank = ProteinFragment.from_variant(
        sequence="MKLAVGTYRRQWEV",
        reference_sequence="MKLAVGTYRRQWEA",
        mutation_start=13,
        mutation_end=14,
        inframe=True,
    )
    flank_model = _CountingFlankLimitedModel()
    df_flank = TopiaryPredictor(
        models=flank_model, predict_wt=True, only_novel_epitopes=False
    ).predict_from_fragments([frag_flank])
    by_off = df_flank.set_index("peptide_offset")
    # Offset 0: mutation at 13 is outside 2-aa C-flank -> WT equals MT.
    assert by_off.loc[0, "wt_value"] == by_off.loc[0, "value"]
    # Offset 4: peptide 'VGTYRRQW' == wt_peptide, but C-flank 'EV' != 'EA' -> WT != MT!
    assert by_off.loc[4, "peptide"] == by_off.loc[4, "wt_peptide"]
    assert by_off.loc[4, "wt_value"] != by_off.loc[4, "value"]
    assert by_off.loc[4, "wt_value"] == pytest.approx(
        by_off.loc[4, "value"] - ord("V") + ord("A")
    )


def test_from_predictions_skips_iterrows_unless_callable_allele_set(monkeypatch):
    raw = pd.DataFrame(
        [
            {
                "peptide": "SIINFEKL",
                "allele": "HLA-A*02:01",
                "kind": "pMHC_affinity",
                "value": 50.0,
                "score": 0.9,
                "percentile_rank": 0.4,
                "predictor_name": "mhcflurry",
                "predictor_version": "2.1",
            },
            {
                "peptide": "GILGFVFTL",
                "allele": "HLA-A*02:01",
                "kind": "pMHC_affinity",
                "value": 80.0,
                "score": 0.8,
                "percentile_rank": 0.9,
                "predictor_name": "mhcflurry",
                "predictor_version": "2.1",
            },
        ]
    )

    def _forbid_iterrows(self):
        raise AssertionError("from_predictions should not call iterrows() for non-callable allele_set")

    monkeypatch.setattr(pd.DataFrame, "iterrows", _forbid_iterrows)
    out1 = from_predictions(raw)
    assert len(out1) == 2
    out2 = from_predictions(raw, allele_set=["HLA-A*02:01", "HLA-B*07:02"])
    assert out2["allele_set"].eq("HLA-A*02:01,HLA-B*07:02").all()
    out3 = from_predictions(
        raw,
        allele_set={"pMHC_affinity": ["HLA-A*02:01"]},
        extra_columns={"tag": ["x", "y"]},
    )
    assert out3["tag"].tolist() == ["x", "y"]
    assert out3["allele_set"].eq("HLA-A*02:01").all()

    monkeypatch.undo()
    out4 = from_predictions(raw, allele_set=lambda row: [row["allele"]])
    assert out4["allele_set"].eq("HLA-A*02:01").all()


def test_peptide_occurrences_flank_blind_dedup_limit_trimming_and_panel():
    occ = pd.DataFrame(
        [
            {"prediction_id": "p1", "peptide": "SIINFEKL", "n_flank": "XXAA", "c_flank": "GGZZ", "peptide_offset": 4},
            {"prediction_id": "p2", "peptide": "SIINFEKL", "n_flank": "YYAA", "c_flank": "GGWW", "peptide_offset": 4},
            {"prediction_id": "p3", "peptide": "SIINFEKL", "n_flank": "TTCC", "c_flank": "GGWW", "peptide_offset": 4},
        ]
    )
    # Flank-blind model ignores all flanks and deduplicates to ONE call with 1 peptide.
    blind = _CountingFlankBlindModel()
    out_blind = predict_peptide_occurrences(occ, blind)
    assert len(blind.peptide_calls) == 1
    assert blind.peptide_calls[0] == ["SIINFEKL"]
    assert not out_blind["prediction_flanks_supplied"].any()

    # Flank-limited (2, 2) model preserves exact occurrence flanks when passed to
    # predict_peptide_occurrences (deduplicating identical (peptide, n_flank, c_flank)
    # contexts cleanly while honoring explicit exact flanks).
    occ_dup = pd.DataFrame(
        [
            {"prediction_id": "p1", "peptide": "SIINFEKL", "n_flank": "AA", "c_flank": "GG", "peptide_offset": 2},
            {"prediction_id": "p2", "peptide": "SIINFEKL", "n_flank": "AA", "c_flank": "GG", "peptide_offset": 2},
            {"prediction_id": "p3", "peptide": "SIINFEKL", "n_flank": "CC", "c_flank": "GG", "peptide_offset": 2},
        ]
    )
    flank2 = _CountingFlankLimitedModel()
    out_flank2 = predict_peptide_occurrences(occ_dup, flank2)
    assert len(flank2.calls) == 2
    assert out_flank2["value"].iloc[0] == out_flank2["value"].iloc[1]
    assert out_flank2["value"].iloc[0] != out_flank2["value"].iloc[2]
    assert out_flank2["prediction_flanks_supplied"].all()

    # Panel containing both models runs cleanly with single frame validation.
    panel = Panel([_CountingFlankBlindModel(), _CountingFlankLimitedModel()])
    out_panel = predict_peptide_occurrences(occ_dup, panel)
    assert len(out_panel) == 6
    assert set(out_panel["prediction_method_name"]) == {"blind", "flank2"}


def test_validate_protein_predictions_vectorized_parity_and_errors():
    model = _CountingFlankLimitedModel()
    seqs = {"p1": "AASIINFEKLGG"}
    raw = model.predict_proteins_dataframe(seqs)
    validated = validate_protein_predictions(raw, seqs, model, peptide_lengths=[8])
    assert len(validated) == len(raw)

    # Coordinate mismatch raises.
    bad_coord = raw.copy()
    bad_coord.loc[0, "peptide"] = "ZZZZZZZZ"
    with pytest.raises(ValueError, match="source coordinate"):
        validate_protein_predictions(bad_coord, seqs, model, peptide_lengths=[8])

    # Duplicate occurrence raises.
    dup = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate_protein_predictions(dup, seqs, model, peptide_lengths=[8])

    # Missing coverage raises.
    with pytest.raises(ValueError, match="lacks complete"):
        validate_protein_predictions(raw.iloc[:-1], seqs, model, peptide_lengths=[8])


def test_aggregate_evidence_across_samples_vectorized_parity_and_edge_cases():
    df = pd.DataFrame(
        [
            # Candidate 1, S1 (repeated across 2 kinds)
            {
                "source_sequence_name": "p1",
                "peptide": "SIINFEKL",
                "peptide_offset": 0,
                "allele": "HLA-A*02:01",
                "sample_name": "S1",
                "kind": "pMHC_affinity",
                "n_rna_alt": 10,
                "n_rna_overlapping": 40,
                "rna_evidence_subject": "reads",
                "rna_evidence_method": "rna_reads",
            },
            {
                "source_sequence_name": "p1",
                "peptide": "SIINFEKL",
                "peptide_offset": 0,
                "allele": "HLA-A*02:01",
                "sample_name": "S1",
                "kind": "pMHC_presentation",
                "n_rna_alt": 10,
                "n_rna_overlapping": 40,
                "rna_evidence_subject": "reads",
                "rna_evidence_method": "rna_reads",
            },
            # Candidate 1, S2
            {
                "source_sequence_name": "p1",
                "peptide": "SIINFEKL",
                "peptide_offset": 0,
                "allele": "HLA-A*02:01",
                "sample_name": "S2",
                "kind": "pMHC_affinity",
                "n_rna_alt": 20,
                "n_rna_overlapping": 60,
                "rna_evidence_subject": "reads",
                "rna_evidence_method": "rna_reads",
            },
            # Candidate 2, S1 (only 1 sample, overlapping=0 -> no VAF)
            {
                "source_sequence_name": "p2",
                "peptide": "GILGFVFTL",
                "peptide_offset": 1,
                "allele": "HLA-A*02:01",
                "sample_name": "S1",
                "kind": "pMHC_affinity",
                "n_rna_alt": 0,
                "n_rna_overlapping": 0,
                "rna_evidence_subject": "reads",
                "rna_evidence_method": "rna_reads",
            },
        ]
    )
    pooled = aggregate_evidence_across_samples(df)
    assert len(pooled) == 2
    row0 = pooled.iloc[0]
    assert row0["n_samples"] == 2
    assert row0["n_rna_alt"] == 30
    assert row0["n_rna_overlapping"] == 100
    assert row0["rna_vaf"] == pytest.approx(0.30)
    assert row0["rna_evidence_subject"] == "reads"
    assert row0["rna_evidence_method"] == "rna_reads"
    assert pd.isna(pooled.iloc[1]["rna_vaf"])

    # Contradictory intra-sample count raises.
    bad_intra = df.copy()
    bad_intra.loc[1, "n_rna_alt"] = 99
    with pytest.raises(ValueError, match="Contradictory"):
        aggregate_evidence_across_samples(bad_intra)

    # Boolean count raises even when mixed with integers.
    bad_bool = df.copy()
    bad_bool["n_rna_alt"] = bad_bool["n_rna_alt"].astype(object)
    bad_bool.loc[0, "n_rna_alt"] = True
    with pytest.raises(ValueError, match="boolean"):
        aggregate_evidence_across_samples(bad_bool)

    # Mixed evidence subject across samples raises.
    bad_subj = df.copy()
    bad_subj.loc[2, "rna_evidence_subject"] = "fragments"
    with pytest.raises(ValueError, match="different 'rna_evidence_subject'"):
        aggregate_evidence_across_samples(bad_subj)

    # Shallow copies under Pandas 3 CoW never mutate caller frames.
    base = pd.DataFrame({"peptide": ["SIINFEKL", "GILGFVFTL"]})
    before = base.copy(deep=True)
    _ = attach_rna_evidence(base, overlapping=[20, 40], vaf=[0.5, 0.25])
    _ = attach_dna_evidence(base, depth=[50, 100], vaf=[0.2, 0.1])
    pd.testing.assert_frame_equal(base, before)


def test_fragments_from_dataframe_prededup_and_protein_synthesis_single_indexer():
    row = {
        "peptide": "NAN",
        "sequence": "NAN",
        "variant": "chr1:100:A>T",
        "gene": "TP53",
        "n_rna_alt": 12,
        "rna_evidence_subject": "reads",
    }
    duplicated_df = pd.DataFrame([row] * 30)
    frags = fragments_from_dataframe(duplicated_df)
    assert len(frags) == 1
    assert frags[0].sequence == "NAN"
    assert frags[0].n_rna_alt_reads == 12

    # Cached _split_transcript_id_and_version handles versioned IDs, _PAR_Y, and conflicts.
    assert _split_transcript_id_and_version("ENST00000367770.8") == ("ENST00000367770", "8")
    assert _split_transcript_id_and_version("ENST00000381657.7_PAR_Y") == ("ENST00000381657_PAR_Y", "7")
    with pytest.raises(ValueError, match="Conflicting transcript version"):
        _split_transcript_id_and_version("ENST00000367770.8", "9")

    # Single-indexer attach_protein_synthesis_rate matches and leaves unmatched peptides NaN.
    preds = pd.DataFrame({"peptide": ["SIINFEKL", "MISSINGPEP", "SIINFEKL"]})
    pt = pd.DataFrame({"peptide": ["SIINFEKL"], "transcript_id": ["ENST00000367770.8"]})
    tpm = {"ENST00000367770.8": 25.0}
    tr = {"ENST00000367770.8": 0.5}
    attached = attach_protein_synthesis_rate(
        preds,
        pt,
        transcript_tpm=tpm,
        transcript_translation=tr,
        translation_units="ln_compositional_regression_residual",
        include_counts=True,
    )
    assert attached["peptide_tpm"].iloc[0] == pytest.approx(25.0)
    assert attached["peptide_tpm"].iloc[2] == pytest.approx(25.0)
    assert pd.isna(attached["peptide_tpm"].iloc[1])
    assert attached["relative_protein_synthesis_rate"].iloc[0] == pytest.approx(25.0 * np.exp(0.5))
    assert pd.isna(attached["relative_protein_synthesis_rate"].iloc[1])
    assert "peptide_tpm" not in preds.columns
