"""Verify every canonical mhctools.Kind has both Python and string DSL support."""

from __future__ import annotations

import pandas as pd
import pytest
from mhctools import Kind

import topiary
import topiary.ranking as ranking
from topiary import (
    Affinity,
    CellularUptake,
    CppClassification,
    DistributionVolume,
    EndolysosomalCleavage,
    ErapTrimming,
    Foreignness,
    Immunogenicity,
    KindAccessor,
    PeptideHalfLife,
    Presentation,
    Processing,
    ProteasomeCleavage,
    Stability,
    SubstrateCleavage,
    SystemicClearance,
    SystemicExposure,
    TapTransport,
    TcrBinding,
    TissueConcentration,
    apply_filter,
    mhc_dependence,
    parse,
    peptide_view,
    self_nearest,
    wt,
)

# Deprecated input-only aliases on mhctools.Kind that canonicalize to peptide_half_life.
_DEPRECATED_KIND_NAMES = frozenset({
    "serum_half_life",
    "plasma_half_life",
    "blood_half_life",
    "systemic_elimination_half_life",
})

CANONICAL_KIND_ACCESSORS = [
    ("pMHC_affinity", "Affinity", Affinity, "affinity"),
    ("pMHC_presentation", "Presentation", Presentation, "presentation"),
    ("pMHC_stability", "Stability", Stability, "stability"),
    ("pMHC_TCR_binding", "TcrBinding", TcrBinding, "tcr_binding"),
    ("immunogenicity", "Immunogenicity", Immunogenicity, "immunogenicity"),
    ("foreignness", "Foreignness", Foreignness, "foreignness"),
    ("antigen_processing", "Processing", Processing, "processing"),
    ("proteasome_cleavage", "ProteasomeCleavage", ProteasomeCleavage, "proteasome_cleavage"),
    ("endolysosomal_cleavage", "EndolysosomalCleavage", EndolysosomalCleavage, "endolysosomal_cleavage"),
    ("substrate_cleavage", "SubstrateCleavage", SubstrateCleavage, "substrate_cleavage"),
    ("tap_transport", "TapTransport", TapTransport, "tap_transport"),
    ("erap_trimming", "ErapTrimming", ErapTrimming, "erap_trimming"),
    ("peptide_half_life", "PeptideHalfLife", PeptideHalfLife, "peptide_half_life"),
    ("systemic_clearance", "SystemicClearance", SystemicClearance, "systemic_clearance"),
    ("distribution_volume", "DistributionVolume", DistributionVolume, "distribution_volume"),
    ("systemic_exposure", "SystemicExposure", SystemicExposure, "systemic_exposure"),
    ("cpp_classification", "CppClassification", CppClassification, "cpp_classification"),
    ("cellular_uptake", "CellularUptake", CellularUptake, "cellular_uptake"),
    ("tissue_concentration", "TissueConcentration", TissueConcentration, "tissue_concentration"),
]


def test_every_non_deprecated_mhctools_kind_has_exported_dsl_accessor():
    """Every non-deprecated mhctools.Kind constant is covered by a top-level KindAccessor."""
    mhc_kinds = {
        val
        for name, val in vars(Kind).items()
        if not name.startswith("_") and isinstance(val, str) and name not in _DEPRECATED_KIND_NAMES
    }
    covered_kinds = {kind_val for kind_val, _, _, _ in CANONICAL_KIND_ACCESSORS}
    assert mhc_kinds <= covered_kinds

    for kind_val, export_name, accessor, _alias in CANONICAL_KIND_ACCESSORS:
        assert isinstance(accessor, KindAccessor)
        assert accessor.kind == kind_val
        assert getattr(topiary, export_name) is accessor
        assert getattr(ranking, export_name) is accessor
        assert export_name in topiary.__all__
        assert export_name in ranking.__all__


@pytest.mark.parametrize(
    "kind_val,export_name,accessor,alias",
    CANONICAL_KIND_ACCESSORS,
)
def test_python_and_string_dsl_agree_for_every_kind(kind_val, export_name, accessor, alias):
    """Two doors, one answer: Python KindAccessor and string DSL agree across score, best_score, and scopes."""
    is_mhc_independent = mhc_dependence(kind_val) == "none"
    allele = "" if is_mhc_independent else "HLA-A*02:01"
    df = pd.DataFrame(
        [
            {
                "source_sequence_name": "P1",
                "peptide_offset": 0,
                "peptide": "SIINFEKL",
                "allele": allele,
                "kind": kind_val,
                "value": 100.0,
                "score": 0.9,
                "percentile_rank": 0.5,
                "wt_score": 0.2,
                "self_nearest_score": 0.1,
                "prediction_method_name": "fixture_model",
                "predictor_version": "1.0",
            },
            {
                "source_sequence_name": "P2",
                "peptide_offset": 0,
                "peptide": "AAAAAAAA",
                "allele": allele,
                "kind": kind_val,
                "value": 5.0,
                "score": 0.1,
                "percentile_rank": 50.0,
                "wt_score": 0.8,
                "self_nearest_score": 0.9,
                "prediction_method_name": "fixture_model",
                "predictor_version": "1.0",
            },
        ]
    )
    group_keys = (
        ["source_sequence_name", "peptide_offset", "peptide"]
        if is_mhc_independent
        else None
    )

    py_filtered = apply_filter(df, accessor.score >= 0.5, group_keys=group_keys)
    str_filtered = apply_filter(df, parse(f"{alias}.score >= 0.5"), group_keys=group_keys)
    assert list(py_filtered["peptide"]) == ["SIINFEKL"]
    pd.testing.assert_frame_equal(py_filtered, str_filtered)

    # Best-allele accessor (or peptide_view for MHC-independent kinds) agrees across Python & string DSL.
    if is_mhc_independent:
        py_view = apply_filter(df, peptide_view(accessor.score) >= 0.5)
        str_view = apply_filter(df, parse(f"peptide_view({alias}.score) >= 0.5"))
        assert list(py_view["peptide"]) == ["SIINFEKL"]
        pd.testing.assert_frame_equal(py_view, str_view)
    else:
        py_best = apply_filter(df, accessor.best_score >= 0.5)
        str_best = apply_filter(df, parse(f"{alias}.best_score >= 0.5"))
        assert list(py_best["peptide"]) == ["SIINFEKL"]
        pd.testing.assert_frame_equal(py_best, str_best)

    # Scopes (wt.<kind>, self_nearest.<kind>) work identically via Python and string DSL.
    py_wt = apply_filter(df, getattr(wt, alias).score < 0.5, group_keys=group_keys)
    str_wt = apply_filter(df, parse(f"wt.{alias}.score < 0.5"), group_keys=group_keys)
    assert list(py_wt["peptide"]) == ["SIINFEKL"]
    pd.testing.assert_frame_equal(py_wt, str_wt)

    py_self = apply_filter(df, getattr(self_nearest, alias).score < 0.5, group_keys=group_keys)
    str_self = apply_filter(df, parse(f"self_nearest.{alias}.score < 0.5"), group_keys=group_keys)
    assert list(py_self["peptide"]) == ["SIINFEKL"]
    pd.testing.assert_frame_equal(py_self, str_self)
