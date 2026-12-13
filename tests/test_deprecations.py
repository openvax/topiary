"""Verify deprecated 5.x duplicate entry points are removed in 6.0 (#676)."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

import topiary
import topiary.filters
import topiary.rna
import topiary.rna.cufflinks
import topiary.selection_policy
import topiary.self_binding
import topiary.self_evidence
import topiary.sources
from topiary import (
    SelectionPolicy,
    SelfProteome,
    TopiaryResult,
    combine_sources,
    evaluate_selection_policy,
    representative_transcript,
    select_policy_representatives,
)
from topiary.rna import load_cufflinks_dataframe, load_expression

from .data import data_path


@pytest.mark.parametrize(
    ("module", "name"),
    [
        (topiary, "match_self_peptides"),
        (topiary.self_evidence, "match_self_peptides"),
        (topiary, "binding_aware_self_evidence"),
        (topiary.self_binding, "binding_aware_self_evidence"),
        (topiary, "attach_self_evidence"),
        (topiary.self_evidence, "attach_self_evidence"),
        (topiary, "best_protein_transcript"),
        (topiary.sources, "best_protein_transcript"),
        (topiary, "rank_with_policy"),
        (topiary.selection_policy, "rank_with_policy"),
        (topiary.rna, "load_cufflinks_dict"),
        (topiary.rna.cufflinks, "load_cufflinks_dict"),
        (topiary.rna, "load_cufflinks_fpkm_dict"),
        (topiary.rna.cufflinks, "load_cufflinks_fpkm_dict"),
        (topiary.filters, "apply_filter"),
    ],
)
def test_removed_5x_duplicate_entry_points_are_absent_in_6_0(module, name):
    assert not hasattr(module, name)
    assert name not in getattr(module, "__all__", ())


def test_canonical_replacements_work_without_warnings():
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

    matches = ref.match_candidates(["SIINFEKL"], alleles=["HLA-A*02:01"])
    binding = ref.binding_evidence(
        ["SIINFEKL"],
        alleles=["HLA-A*02:01"],
        predictions=preds,
        prediction_method_name="synthetic",
        predictor_version="1",
    )
    attached = TopiaryResult(pd.DataFrame(preds)).attach_self_evidence(matches)
    assert len(matches.df) == 1
    assert len(binding.df) == 1
    assert len(attached.df) == 1

    t1 = SimpleNamespace(id="ENST1", protein_sequence="MAAA", complete=True, biotype="protein_coding")
    t2 = SimpleNamespace(id="ENST2", protein_sequence="MAAAAAA", complete=True, biotype="protein_coding")
    assert representative_transcript([t1, t2]) is t2

    from .test_candidate_tables import source

    combined = combine_sources({"one": source()}, sample_name="patient")
    policy = SelectionPolicy("p1", "affinity.value", ascending=True)
    evaluation = evaluate_selection_policy(combined, policy)
    reps = select_policy_representatives(evaluation)
    assert len(reps) == 2

    path = data_path("genes.fpkm_tracking")
    expr_df = load_expression(path)
    cuff_df = load_cufflinks_dataframe(path)
    assert dict(zip(expr_df["tracking_id"], expr_df["FPKM"])) == dict(
        zip(cuff_df["id"], cuff_df["fpkm"])
    )
