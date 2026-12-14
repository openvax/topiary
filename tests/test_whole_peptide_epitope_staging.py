"""Tests for staging whole-peptide epitope models in protein-window scans (#699)."""

from mhctools import (
    Calis,
    CavacoHalfLife,
    Kind,
    PeptideResult,
    Prediction,
    RandomBindingPredictor,
)
from mhctools.wrapper_base import AlleleFreePredictor, NewModelPredictorMixin
import pandas as pd
import pytest

from topiary import (
    Affinity,
    Immunogenicity,
    ProteinFragment,
    SelfProteome,
    TopiaryPredictor,
    peptide_view,
)


class _StubAlleleEpitopeModel(NewModelPredictorMixin):
    """Minimal whole-peptide MHC epitope wrapper (like BigMHC_EL / BigMHC_IM)."""

    def __init__(
        self,
        alleles,
        *,
        kind=Kind.pMHC_presentation,
        name="stub_bigmhc",
        default_peptide_lengths=None,
        min_peptide_length=None,
        max_peptide_length=None,
    ):
        self.alleles = list(alleles)
        self._kind = kind
        self._name = name
        if default_peptide_lengths is not None:
            self.default_peptide_lengths = list(default_peptide_lengths)
        if min_peptide_length is not None:
            self.min_peptide_length = min_peptide_length
        if max_peptide_length is not None:
            self.max_peptide_length = max_peptide_length
        self.calls: list[list[str]] = []

    def kind_support(self):
        return {self._kind: {"mhc_dependence": "single_allele", "mhc_class": "I"}}

    def predict(self, peptides):
        peptide_list = self._normalize_peptides(peptides)
        self.calls.append(list(peptide_list))
        results = []
        for pep in peptide_list:
            preds = tuple(
                Prediction(
                    kind=self._kind,
                    score=round(0.1 + 0.01 * len(pep), 4),
                    peptide=pep,
                    allele=allele,
                    predictor_name=self._name,
                )
                for allele in self.alleles
            )
            results.append(PeptideResult(preds=preds))
        return results


class _StubEramerLikeModel(AlleleFreePredictor):
    """Minimal whole-peptide ERAP trimming model declaring epitope_length=8."""

    def __init__(self, epitope_length=8):
        self.epitope_length = epitope_length
        self.calls: list[list[str]] = []

    def kind_support(self):
        return {Kind.erap_trimming: {"mhc_dependence": "none", "mhc_class": "I"}}

    def predict(self, peptides):
        peptide_list = self._normalize_peptides(peptides)
        self.calls.append(list(peptide_list))
        for pep in peptide_list:
            if len(pep) <= self.epitope_length:
                raise ValueError(f"Precursor {pep!r} is not longer than epitope_length={self.epitope_length}")
        return [
            PeptideResult(preds=(Prediction(
                kind=Kind.erap_trimming,
                score=0.5,
                peptide=pep,
                predictor_name="stub_eramer",
            ),))
            for pep in peptide_list
        ]


class _StubWholeConstructModel(AlleleFreePredictor):
    """Whole-construct / PK / CPP model that must never run in protein scans."""

    def __init__(self, kind):
        self._kind = kind

    def kind_support(self):
        return {self._kind: {"mhc_dependence": "none", "mhc_class": "none"}}

    def predict(self, peptides):
        raise AssertionError("Whole-construct/PK model must not be called during protein scanning")


def test_mixed_protein_and_real_calis_stages_within_length_bounds_and_deduplicates():
    """MHCflurry/RandomBindingPredictor + real mhctools.Calis() works in predict_from_named_sequences."""
    mhc = RandomBindingPredictor(
        alleles=["HLA-A*02:01", "HLA-B*07:02"],
        default_peptide_lengths=[8, 9, 10, 12],
    )
    calis = Calis(min_peptide_length=8, max_peptide_length=11)
    predictor = TopiaryPredictor(models=[mhc, calis])

    # Include a repeated 9-mer across two proteins to verify deduplication & occurrence expansion.
    seq_a = "MASIINFEKLGGALQ"
    seq_b = "GGSIINFEKLTT"
    df = predictor.predict_from_named_sequences({"prot_a": seq_a, "prot_b": seq_b})

    assert set(df["kind"].unique()) == {"pMHC_affinity", "immunogenicity"}
    calis_rows = df[df["kind"] == "immunogenicity"]
    mhc_rows = df[df["kind"] == "pMHC_affinity"]

    # 12-mers exist in MHC scan, but Calis (max_peptide_length=11) cleanly skips them.
    assert 12 in set(mhc_rows["peptide_length"])
    assert set(calis_rows["peptide_length"]) <= {8, 9, 10}
    assert 12 not in set(calis_rows["peptide_length"])

    # Every (source_sequence_name, peptide_offset, peptide) occurrence within 8..10 is scored once by Calis.
    expected_occ = (
        mhc_rows[mhc_rows["peptide_length"].isin({8, 9, 10})][
            ["source_sequence_name", "peptide_offset", "peptide", "peptide_length"]
        ]
        .drop_duplicates()
        .sort_values(["source_sequence_name", "peptide_offset", "peptide_length"])
        .reset_index(drop=True)
    )
    actual_occ = (
        calis_rows[["source_sequence_name", "peptide_offset", "peptide", "peptide_length"]]
        .sort_values(["source_sequence_name", "peptide_offset", "peptide_length"])
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(actual_occ, expected_occ, check_dtype=False)
    assert calis_rows["allele"].eq("").all()
    assert calis_rows["score"].notna().all()

    # Repeated peptide "SIINFEKL" appears in both prot_a (offset 2) and prot_b (offset 2) with equal score.
    siinfekl = calis_rows[calis_rows["peptide"] == "SIINFEKL"]
    assert set(zip(siinfekl["source_sequence_name"], siinfekl["peptide_offset"])) == {
        ("prot_a", 2),
        ("prot_b", 2),
    }
    assert siinfekl["score"].nunique() == 1


def test_mixed_protein_and_calis_works_through_fragments_dsl_wt_and_self_nearest():
    """Mixed protein-window + whole-peptide epitope model composes with fragments, WT, self_nearest, and DSL."""
    mhc = RandomBindingPredictor(
        alleles=["HLA-A*02:01"],
        default_peptide_lengths=[9],
    )
    calis = Calis(min_peptide_length=8, max_peptide_length=11)
    self_proteome = SelfProteome.from_peptides({"self1": "MAGILGFVFTLGG"}, peptide_lengths=[9])

    fragment = ProteinFragment(
        fragment_id="mut1",
        sequence="MASIINFEKLGG",
        reference_sequence="MASIINFEKAGG",
        target_intervals=[(9, 10)],
        source_type="variant:dna",
    )
    predictor = TopiaryPredictor(
        models=[mhc, calis],
        only_novel_epitopes=True,
        predict_wt=True,
        self_proteome=self_proteome,
        predict_self_nearest=True,
        filter_by=Affinity.value <= 100_000,
        sort_by=peptide_view(Immunogenicity.score),
    )
    df = predictor.predict_from_fragments([fragment])

    assert set(df["kind"].unique()) == {"pMHC_affinity", "immunogenicity"}
    assert df["overlaps_target"].all()
    assert df["wt_score"].notna().all()
    assert df["self_nearest_score"].notna().all()

    calis_rows = df[df["kind"] == "immunogenicity"]
    assert len(calis_rows) > 0
    assert calis_rows["wt_peptide"].notna().all()
    assert calis_rows["wt_score"].notna().all()
    assert calis_rows["self_nearest_score"].notna().all()


def test_eramer_like_precursor_length_bounds_avoid_8mer_crash():
    """ERAP trimming models with epitope_length=8 skip 8-mer windows and score 9..16-mers."""
    mhc = RandomBindingPredictor(
        alleles=["HLA-A*02:01"],
        default_peptide_lengths=[8, 9, 10],
    )
    eramer = _StubEramerLikeModel(epitope_length=8)
    df = TopiaryPredictor(models=[mhc, eramer]).predict_from_named_sequences(
        {"prot": "MASIINFEKLGG"}
    )
    erap_rows = df[df["kind"] == "erap_trimming"]
    assert set(erap_rows["peptide_length"]) == {9, 10}
    assert all(len(p) >= 9 for batch in eramer.calls for p in batch)


def test_all_whole_peptide_epitope_models_slice_windows_directly():
    """All-whole-peptide epitope pipelines (Calis alone, or BigMHC_EL + BigMHC_IM) slice windows directly."""
    # Single Calis() scans its declared 8..11 length range and sets padding_around_mutation=10.
    calis_pred = TopiaryPredictor(models=Calis(min_peptide_length=8, max_peptide_length=10))
    assert calis_pred.padding_around_mutation == 9
    calis_df = calis_pred.predict_from_named_sequences({"p": "MASIINFEKLG"})
    assert set(calis_df["kind"].unique()) == {"immunogenicity"}
    assert set(calis_df["peptide_length"].unique()) == {8, 9, 10}
    assert len(calis_df) == (11 - 8 + 1) + (11 - 9 + 1) + (11 - 10 + 1)

    # BigMHC_EL (with default_peptide_lengths=[9]) + BigMHC_IM (no length attrs) share 9-mers.
    el = _StubAlleleEpitopeModel(
        alleles=["HLA-A*02:01"],
        kind=Kind.pMHC_presentation,
        name="bigmhc_el",
        default_peptide_lengths=[9],
    )
    im = _StubAlleleEpitopeModel(
        alleles=["HLA-A*02:01"],
        kind=Kind.immunogenicity,
        name="bigmhc_im",
    )
    combo = TopiaryPredictor(models=[el, im]).predict_from_named_sequences({"p": "MASIINFEKL"})
    assert set(combo["kind"].unique()) == {"pMHC_presentation", "immunogenicity"}
    assert set(combo["peptide_length"].unique()) == {9}
    assert len(el.calls) == 1 and len(im.calls) == 1
    assert set(el.calls[0]) == set(im.calls[0]) == {"MASIINFEK", "ASIINFEKL"}

    # Whole-peptide epitope model with NO declared lengths anywhere fails clearly.
    unbounded = _StubAlleleEpitopeModel(
        alleles=["HLA-A*02:01"],
        kind=Kind.immunogenicity,
        name="unbounded_im",
    )
    with pytest.raises(ValueError, match="default_peptide_lengths"):
        TopiaryPredictor(models=unbounded).predict_from_named_sequences({"p": "MASIINFEKL"})


def test_protein_x_policy_applies_to_staged_whole_peptide_epitope_models():
    """protein_x_policy='skip' and 'windows' apply consistently to whole-peptide epitope scans."""
    seq_with_x = "MASIINFEKLXGGALQAKKY"
    calis = Calis(min_peptide_length=9, max_peptide_length=9)

    with pytest.warns(UserWarning, match="Skipped 1 protein"):
        skipped = TopiaryPredictor(models=calis, protein_x_policy="skip").predict_from_named_sequences(
            {"x_prot": seq_with_x}
        )
    assert skipped.empty

    windowed = TopiaryPredictor(models=calis, protein_x_policy="windows").predict_from_named_sequences(
        {"x_prot": seq_with_x}
    )
    assert not windowed.empty
    assert not windowed["peptide"].str.contains("X").any()
    assert "MASIINFEK" in set(windowed["peptide"])
    assert "GGALQAKKY" in set(windowed["peptide"])


@pytest.mark.parametrize(
    "pk_model",
    [
        CavacoHalfLife(),
        _StubWholeConstructModel(Kind.serum_half_life),
        _StubWholeConstructModel(Kind.blood_half_life),
        _StubWholeConstructModel(Kind.systemic_clearance),
        _StubWholeConstructModel(Kind.cpp_classification),
        _StubWholeConstructModel(Kind.cellular_uptake),
        _StubWholeConstructModel(Kind.tissue_concentration),
    ],
    ids=[
        "cavaco_half_life",
        "serum_half_life",
        "blood_half_life",
        "systemic_clearance",
        "cpp_classification",
        "cellular_uptake",
        "tissue_concentration",
    ],
)
def test_non_epitope_whole_construct_and_pk_models_still_rejected_upfront(pk_model):
    """Whole-construct, PK, and CPP models remain rejected before any protein-window model runs."""

    class MustNotRun(RandomBindingPredictor):
        def predict_proteins_dataframe(self, sequences):
            pytest.fail("Protein scanning started before whole-construct compatibility check")

    # Alone
    solo = TopiaryPredictor(models=pk_model)
    assert solo.padding_around_mutation == 0
    with pytest.raises(ValueError, match="predict_from_named_peptides"):
        solo.predict_from_named_sequences({"prot": "MASIINFEKLGGALQ"})

    # Mixed with a protein-window model — must fail before MustNotRun runs
    mixed = TopiaryPredictor(models=[
        MustNotRun(alleles=["HLA-A*02:01"], default_peptide_lengths=[9]),
        pk_model,
    ])
    with pytest.raises(ValueError, match="predict_from_named_peptides"):
        mixed.predict_from_named_sequences({"prot": "MASIINFEKLGGALQ"})


@pytest.mark.weirdo
def test_mixed_protein_and_real_weirdo_stages_in_predict_from_named_sequences():
    """Real mhctools.WEIRDO() stages cleanly alongside a protein-window model (#699)."""
    from mhctools import WEIRDO

    mhc = RandomBindingPredictor(
        alleles=["HLA-A*02:01"],
        default_peptide_lengths=[9],
    )
    weirdo = WEIRDO()
    df = TopiaryPredictor(models=[mhc, weirdo]).predict_from_named_sequences(
        {"flu": "MAGILGFVFTLGG"}
    )
    assert set(df["kind"].unique()) == {"pMHC_affinity", "foreignness"}
    foreign_rows = df[df["kind"] == "foreignness"]
    assert "GILGFVFTL" in set(foreign_rows["peptide"])
    assert foreign_rows["allele"].eq("").all()
    assert foreign_rows["score"].notna().all()
