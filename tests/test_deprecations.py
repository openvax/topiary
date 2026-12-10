"""Verify deprecated duplicate entry points emit DeprecationWarning and stay equivalent (#676)."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from topiary import (
    SelectionPolicy,
    SelfProteome,
    TopiaryResult,
    attach_self_evidence,
    best_protein_transcript,
    binding_aware_self_evidence,
    combine_sources,
    match_self_peptides,
    rank_candidates,
    rank_with_policy,
    representative_transcript,
)
from topiary.filters import apply_filter as legacy_collection_apply_filter
from topiary.rna import load_cufflinks_dict, load_cufflinks_fpkm_dict, load_expression

from .data import data_path


def test_deprecated_self_evidence_wrappers_warn_and_match_methods():
    ref = SelfProteome.from_peptides({"healthy": "SIINFEKL"}, peptide_lengths=[8])
    preds = [
        dict(
            peptide="SIINFEKL",
            allele="HLA-A*02:01",
            kind="pMHC_affinity",
            value=20.0,
            percentile_rank=0.4,
            prediction_method_name="synthetic",
            predictor_version="1",
        )
    ]

    expected_match = ref.match_candidates(["SIINFEKL"], alleles=["HLA-A*02:01"])
    with pytest.warns(DeprecationWarning, match=r"match_candidates.*6\.0"):
        deprecated_match = match_self_peptides(ref, ["SIINFEKL"], alleles=["HLA-A*02:01"])
    pd.testing.assert_frame_equal(deprecated_match.df, expected_match.df)

    expected_binding = ref.binding_evidence(
        ["SIINFEKL"],
        alleles=["HLA-A*02:01"],
        predictions=preds,
        prediction_method_name="synthetic",
        predictor_version="1",
    )
    with pytest.warns(DeprecationWarning, match=r"binding_evidence.*6\.0"):
        deprecated_binding = binding_aware_self_evidence(
            ref,
            ["SIINFEKL"],
            alleles=["HLA-A*02:01"],
            predictions=preds,
            prediction_method_name="synthetic",
            predictor_version="1",
        )
    pd.testing.assert_frame_equal(deprecated_binding.df, expected_binding.df)

    pred_result = TopiaryResult(pd.DataFrame(preds))
    expected_attached = pred_result.attach_self_evidence(expected_match)
    with pytest.warns(DeprecationWarning, match=r"result\.attach_self_evidence.*6\.0"):
        deprecated_attached = attach_self_evidence(pred_result, expected_match)
    pd.testing.assert_frame_equal(deprecated_attached.df, expected_attached.df)


def test_deprecated_best_protein_transcript_warns_and_matches_representative_transcript():
    t1 = SimpleNamespace(id="ENST1", protein_sequence="MAAA", complete=True, biotype="protein_coding")
    t2 = SimpleNamespace(id="ENST2", protein_sequence="MAAAAAA", complete=True, biotype="protein_coding")
    gene = SimpleNamespace(transcripts=[t1, t2])

    expected = representative_transcript(gene.transcripts)
    with pytest.warns(DeprecationWarning, match=r"representative_transcript.*6\.0"):
        actual = best_protein_transcript(gene)
    assert actual is expected is t2


def test_deprecated_rank_with_policy_warns_and_matches_rank_candidates():
    from .test_candidate_tables import source

    combined = combine_sources({"one": source()}, sample_name="patient")
    policy = SelectionPolicy("p1", "affinity.value", ascending=True)
    expected = rank_candidates(combined, policy.score_by, ascending=True)
    with pytest.warns(DeprecationWarning, match=r"evaluate_selection_policy.*6\.0"):
        actual = rank_with_policy(combined, policy)
    pd.testing.assert_frame_equal(actual.df, expected)


def test_deprecated_cufflinks_dict_loaders_warn_and_match_load_expression():
    path = data_path("genes.fpkm_tracking")
    expected = load_expression(path).set_index("tracking_id")["FPKM"].to_dict()

    with pytest.warns(DeprecationWarning, match=r"load_expression.*6\.0"):
        rows = load_cufflinks_dict(path)
    assert {k: row.fpkm for k, row in rows.items()} == expected

    with pytest.warns(DeprecationWarning, match=r"load_expression.*6\.0"):
        fpkms = load_cufflinks_fpkm_dict(path)
    assert fpkms == expected


def test_deprecated_filters_apply_filter_warns_and_filters_collection():
    with pytest.warns(DeprecationWarning, match=r"topiary\.filters\.apply_filter.*6\.0"):
        kept = legacy_collection_apply_filter(lambda x: x % 2 == 0, [1, 2, 3, 4])
    assert kept == [2, 4]
