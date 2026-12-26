"""Tests for sample RNA-conditioned antigen-processing blends and enzyme panels (#829)."""

from __future__ import annotations

import pandas as pd
import pytest

from topiary import (
    APM_HUMAN_ENSEMBL_IDS,
    CYTOSOLIC_PEPTIDASE_GENES,
    Class1Processing,
    LGMN_PH_SCOPES,
    PEPSICKLE_CONSTITUTIVE_METHOD,
    PEPSICKLE_IMMUNOPROTEASOME_METHOD,
    PEPSICKLE_PROTEASOME_BLEND_METHOD,
    TopiaryPredictor,
    TopiaryResult,
    build_sample_apm_profile,
    class1_dna_only,
    class1_processing_expression,
    evaluate_selection_policy,
    from_cleavage_results,
    infer_er_trimming_state,
    infer_proteasome_state,
    predict_peptide_occurrences,
    proteasome_blend_expression,
    select_cytosolic_peptidase_panel,
    select_endolysosomal_panel,
)
from topiary.class1_processing import SpeciesMismatchWarning
from topiary.rna.gene_expression import GeneExpressionTable
from topiary.rna.proxy_expression import BulkGeneExpressionLookup


PRAME = "SLLQHLIGL"
PRAME_PROTEIN = "LQCLSLLQHLIGLLL"


class _StubDeepTAP:
    task_type = "cla"
    aggregation = "max"
    precursor_overhangs = (0, 1, 2, 3, 4)
    uses_flanking_sequences = True

    def __init__(self, scores: dict[str, float] | None = None):
        self._scores = scores or {}

    def kind_support(self):
        return {"tap_transport": {"mhc_dependence": "none", "mhc_class": "I"}}

    def predict(self, peptides, n_flanks=None, c_flanks=None):
        from mhctools import Kind, PeptideResult, Prediction

        nf = n_flanks if n_flanks is not None else [""] * len(peptides)
        cf = c_flanks if c_flanks is not None else [""] * len(peptides)
        return [
            PeptideResult(preds=(Prediction(
                kind=Kind.tap_transport,
                score=self._scores.get(pep, 0.5),
                peptide=pep,
                n_flank=n,
                c_flank=c,
                predictor_name="deeptap_cla",
            ),))
            for pep, n, c in zip(peptides, nf, cf, strict=True)
        ]


def test_infer_proteasome_state_resting_ifng_and_thymoproteasome():
    """Resting tumor, IFN-gamma tumor/DC, and cortical TEC (PSMB11) states are classified distinctly."""
    resting = infer_proteasome_state(
        {
            "PSMB5": 80.0, "PSMB6": 75.0, "PSMB7": 85.0,
            "PSMB8": 5.0, "PSMB9": 4.0, "PSMB10": 6.0,
            "PSMB11": 0.0,
        },
        expression_source="deconvolved_tumor",
    )
    assert resting.status == "complete"
    assert resting.regime == "constitutive"
    assert resting.immunoproteasome_weight == pytest.approx(5.0 / 85.0)
    assert resting.constitutive_weight == pytest.approx(80.0 / 85.0)
    assert resting.psmb11_tpm == 0.0
    assert resting.thymoproteasome_detected is False
    assert not any("Bulk tumor RNA" in c for c in resting.caveats)

    ifng_tumor = infer_proteasome_state(
        {
            "PSMB5": 20.0, "PSMB6": 15.0, "PSMB7": 25.0,
            "PSMB8": 180.0, "PSMB9": 150.0, "PSMB10": 120.0,
        },
        expression_source="bulk_tumor",
    )
    assert ifng_tumor.status == "complete"
    assert ifng_tumor.regime == "immunoproteasome"
    assert ifng_tumor.immunoproteasome_weight == pytest.approx(150.0 / 170.0)
    assert any("Bulk tumor RNA" in c for c in ifng_tumor.caveats)
    assert ifng_tumor.psmb11_tpm is None
    assert ifng_tumor.thymoproteasome_detected is None

    # Cortical thymic epithelial cell: PSMB11 stays separate metadata and never changes lambda.
    ctec = infer_proteasome_state(
        {
            "PSMB5": 30.0, "PSMB6": 30.0, "PSMB7": 30.0,
            "PSMB8": 30.0, "PSMB9": 30.0, "PSMB10": 30.0,
            "PSMB11": 250.0,
        },
        expression_source="cell_type_specific",
    )
    assert ctec.immunoproteasome_weight == pytest.approx(0.5)
    assert ctec.regime == "mixed"
    assert ctec.psmb11_tpm == 250.0
    assert ctec.thymoproteasome_detected is True
    assert any("PSMB11" in c and "beta5t" in c for c in ctec.caveats)


def test_proteasome_state_missing_vs_zero_and_explicit_overrides():
    """Missing subunits never coerce to zero or fabricate blend weights."""
    unmeasured = infer_proteasome_state(None)
    assert unmeasured.immunoproteasome_weight is None
    assert unmeasured.constitutive_weight is None
    assert unmeasured.status == "unmeasured"
    assert unmeasured.regime == "unmeasured"

    immuno_missing = infer_proteasome_state({"PSMB5": 50.0, "PSMB6": 50.0})
    assert immuno_missing.immunoproteasome_weight is None
    assert immuno_missing.status == "unmeasured"

    all_zero = infer_proteasome_state({"PSMB5": 0.0, "PSMB8": 0.0})
    assert all_zero.immunoproteasome_weight is None
    assert all_zero.status == "zero_expression"
    assert all_zero.regime == "zero_expression"
    assert all_zero.constitutive_tpm["PSMB5"] == 0.0
    assert all_zero.constitutive_tpm["PSMB6"] is None

    partial = infer_proteasome_state({"PSMB5": 20.0, "PSMB8": 60.0})
    assert partial.status == "partial"
    assert partial.immunoproteasome_weight == pytest.approx(0.75)
    assert any("partial" in c for c in partial.caveats)

    by_regime = infer_proteasome_state(regime="immunoproteasome")
    assert by_regime.immunoproteasome_weight == 1.0
    assert by_regime.status == "explicit"
    assert by_regime.expression_source == "explicit_override"

    by_weight = infer_proteasome_state(immunoproteasome_weight=0.25)
    assert by_weight.immunoproteasome_weight == 0.25
    assert by_weight.regime == "constitutive"

    with pytest.raises(ValueError, match="not both"):
        infer_proteasome_state(immunoproteasome_weight=0.5, regime="mixed")
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        infer_proteasome_state(immunoproteasome_weight=1.5)
    with pytest.raises(ValueError, match="non-negative"):
        infer_proteasome_state({"PSMB5": -1.0, "PSMB8": 10.0})


def test_apm_expression_resolves_ensembl_ids_and_topiary_expression_tables():
    """Plain Ensembl-ID dicts, GeneExpressionTable, and BulkGeneExpressionLookup agree identically."""
    symbol_expr = {
        "PSMB5": 25.0, "PSMB6": 25.0, "PSMB7": 25.0,
        "PSMB8": 75.0, "PSMB9": 75.0, "PSMB10": 75.0,
        "ERAP1": 40.0, "ERAP2": 15.0,
        "CTSS": 50.0, "CTSL": 35.0, "CTSB": 30.0, "CTSH": 0.0, "LGMN": 20.0,
        "TPP2": 45.0, "NPEPPS": 30.0, "IDE": 18.0, "XPNPEP1": 12.0, "THOP1": 0.0,
    }
    ensembl_expr = {
        f"{APM_HUMAN_ENSEMBL_IDS[gene]}.12": tpm
        for gene, tpm in symbol_expr.items()
    }
    table = GeneExpressionTable(
        df=pd.DataFrame({
            "gene_id": [APM_HUMAN_ENSEMBL_IDS[g] for g in symbol_expr],
            "gene_symbol": list(symbol_expr.keys()),
            "value": list(symbol_expr.values()),
        }),
        unit="tpm",
        source_format="tsv",
        id_column="gene_id",
        value_column="value",
        rolled_up_from_transcripts=False,
    )
    lookup = BulkGeneExpressionLookup.from_table(table, source_name="sample.tsv")

    p_sym = build_sample_apm_profile(symbol_expr)
    p_ens = build_sample_apm_profile(ensembl_expr)
    p_tbl = build_sample_apm_profile(table)
    p_lkp = build_sample_apm_profile(lookup)

    for other in (p_ens, p_tbl, p_lkp):
        assert other.proteasome.immunoproteasome_weight == pytest.approx(
            p_sym.proteasome.immunoproteasome_weight
        )
        assert other.er_trimming.recommended_models == p_sym.er_trimming.recommended_models
        assert other.endolysosomal.selected_models == p_sym.endolysosomal.selected_models
        assert dict(other.endolysosomal.gene_status) == dict(p_sym.endolysosomal.gene_status)
        assert p_sym.cytosolic is not None and other.cytosolic is not None
        assert other.cytosolic.selected_models == p_sym.cytosolic.selected_models
        assert dict(other.cytosolic.gene_status) == dict(p_sym.cytosolic.gene_status)


def test_infer_er_trimming_state_erap2_null_and_mouse_biology():
    """ERAP1/ERAP2 conditioning respects ERAP2-null genotype, mouse biology, and distinct model semantics."""
    human_both = infer_er_trimming_state({"ERAP1": 35.0, "ERAP2": 22.0})
    assert human_both.erap1_active is True
    assert human_both.erap2_active is True
    assert human_both.erap2_null is False
    assert human_both.recommended_models == ("eramer", "erap2-basic")
    assert "quantitative_model" in human_both.model_semantics["eramer"]
    assert "motif_rule" in human_both.model_semantics["erap2-basic"]

    # Explicit ERAP2-null genotype overrides RNA TPM.
    human_null_geno = infer_er_trimming_state({"ERAP1": 35.0, "ERAP2": 10.0}, erap2_null=True)
    assert human_null_geno.erap2_null is True
    assert human_null_geno.erap2_null_source == "explicit_genotype"
    assert human_null_geno.erap2_active is False
    assert human_null_geno.recommended_models == ("eramer",)

    # Measured zero ERAP2 drops erap2-basic.
    human_null_rna = infer_er_trimming_state({"ERAP1": 35.0, "ERAP2": 0.0})
    assert human_null_rna.erap2_null is True
    assert human_null_rna.erap2_null_source == "measured_expression"
    assert human_null_rna.recommended_models == ("eramer",)

    # Mice lack ERAP2 and human ERAMER does not apply.
    mouse = infer_er_trimming_state({"ERAP1": 50.0, "ERAP2": 10.0}, species="mouse")
    assert mouse.species == "mus_musculus"
    assert mouse.erap2_absent_in_species is True
    assert mouse.erap2_null is True
    assert mouse.erap2_null_source == "species_biology"
    assert mouse.erap2_tpm is None
    assert mouse.recommended_models == ()
    assert any("lacks an ERAP2 ortholog" in c for c in mouse.caveats)


def test_select_endolysosomal_panel_and_cleavage_table_annotation():
    """APC protease selection wires CTSL/LGMN tracks, enforces activation gating, and annotates site tables (#838)."""
    mbp_85_99 = "ENPVVHFFKNIVTPR"
    dc_expr = {
        "CTSS": 120.0,
        "CTSB": 80.0,
        "CTSH": 40.0,
        "CTSL": 55.0,
        "LGMN": 45.0,
        "LNPEP": 30.0,
        "ELANE": 0.0,
        "CTSG": 0.2,
    }
    plan = select_endolysosomal_panel(
        dc_expr,
        min_expressed_tpm=1.0,
        expression_source="cell_type_specific",
    )
    assert plan.selected_models == (
        "itcell-cats-240",
        "ctsl-p2-aromatic",
        "ctsl-observed",
        "itcell-catb-240",
        "itcell-cath-240",
        "lgmn-ph6-asn",
        "lgmn-ph4-asn-asp",
        "lgmn-observed",
        "lnpep-observed",
    )
    assert plan.activation_required_models == (
        "ctsl-p2-aromatic",
        "lgmn-ph6-asn",
        "lgmn-ph4-asn-asp",
    )
    assert plan.omitted_models["phagescout-elane-pwm-relaxed-aligned"] == "measured_zero"
    assert plan.omitted_models["elane-extended"] == "measured_zero"
    assert plan.omitted_models["phagescout-ctsg-pwm-relaxed-aligned"] == "below_threshold"
    assert plan.omitted_models["ctsg-extended"] == "below_threshold"
    assert dict(plan.unmodeled_expressed_genes) == {}
    assert set(plan.quantitative_gap_genes) == {"CTSL", "LGMN", "LNPEP"}
    assert plan.evidence_types["itcell-cats-240"] == "quantitative_model"
    assert plan.evidence_types["ctsl-p2-aromatic"] == "motif_rule"
    assert plan.evidence_types["lgmn-ph6-asn"] == "motif_rule"
    assert plan.evidence_types["lgmn-ph4-asn-asp"] == "motif_rule"
    assert plan.evidence_types["ctsl-observed"] == "substrate_reference"
    assert plan.evidence_types["lgmn-observed"] == "substrate_reference"
    assert plan.evidence_types["lnpep-observed"] == "substrate_reference"
    assert any("enzyme_states" in c for c in plan.caveats)
    assert not any("Bulk tumor RNA" in c for c in plan.caveats)

    # Instantiation works for all 9 selected models.
    models = plan.build_cleavage_models()
    assert len(models) == 9

    # Without enzyme_states, activation-gated CTSL/LGMN motif rules stay unassessed
    # while quantitative ITCell models and lgmn-observed still evaluate cleanly.
    unactivated_df = from_cleavage_results(plan.predict_cleavage(mbp_85_99))
    for gated_name in plan.activation_required_models:
        sub = unactivated_df.loc[unactivated_df["prediction_method_name"] == gated_name]
        assert len(sub) == 1
        assert sub["status"].iloc[0] == "unsupported"
        assert "requires explicitly active" in str(sub["reason"].iloc[0])
    lgmn_obs_rows = unactivated_df.loc[unactivated_df["prediction_method_name"] == "lgmn-observed"]
    assert list(lgmn_obs_rows["bond"]) == [10]
    assert list(lgmn_obs_rows["status"]) == ["reported"]

    # Explicit enzyme_states activates CTSL and LGMN motif rules cleanly alongside
    # ITCell quantitative scores and reference catalogs.
    activated_df = from_cleavage_results(
        plan.predict_cleavage(mbp_85_99, enzyme_states={"CTSL": "active", "LGMN": "active"})
    )
    annotated = plan.annotate_cleavage_table(activated_df)
    assert {
        "apm_gene",
        "apm_gene_tpm",
        "apm_gene_status",
        "apm_expression_source",
        "apm_evidence_type",
        "apm_requires_activation",
    } <= set(annotated.columns)

    cats_rows = annotated.loc[annotated["prediction_method_name"] == "itcell-cats-240"]
    assert len(cats_rows) == len(mbp_85_99) - 1
    assert (cats_rows["apm_gene"] == "CTSS").all()
    assert (cats_rows["apm_gene_tpm"] == 120.0).all()
    assert (cats_rows["apm_gene_status"] == "expressed").all()
    assert (cats_rows["apm_expression_source"] == "cell_type_specific").all()
    assert (cats_rows["apm_evidence_type"] == "quantitative_model").all()
    assert cats_rows["apm_requires_activation"].eq(False).all()

    ctsl_rows = annotated.loc[annotated["prediction_method_name"] == "ctsl-p2-aromatic"]
    assert len(ctsl_rows) == len(mbp_85_99) - 1
    assert (ctsl_rows["apm_gene"] == "CTSL").all()
    assert (ctsl_rows["apm_gene_tpm"] == 55.0).all()
    assert (ctsl_rows["apm_evidence_type"] == "motif_rule").all()
    assert ctsl_rows["apm_requires_activation"].eq(True).all()
    assert (ctsl_rows["status"] == "matched").any()

    lgmn_obs_ann = annotated.loc[annotated["prediction_method_name"] == "lgmn-observed"]
    assert (lgmn_obs_ann["apm_gene"] == "LGMN").all()
    assert (lgmn_obs_ann["apm_evidence_type"] == "substrate_reference").all()
    assert lgmn_obs_ann["apm_requires_activation"].eq(False).all()

    # Quantitative-only mode omits motif/reference models and surfaces CTSL/LGMN/LNPEP as unmodeled.
    quant_only = select_endolysosomal_panel(
        dc_expr,
        include_motif_and_reference=False,
        expression_source="cell_type_specific",
    )
    assert quant_only.selected_models == (
        "itcell-cats-240",
        "itcell-catb-240",
        "itcell-cath-240",
    )
    assert quant_only.activation_required_models == ()
    assert set(quant_only.unmodeled_expressed_genes) == {"CTSL", "LGMN", "LNPEP"}
    assert set(quant_only.quantitative_gap_genes) == {"CTSL", "LGMN", "LNPEP"}

    # Fine-grained track toggles allow reference catalogs without activation-gated motif rules.
    no_motif = select_endolysosomal_panel(
        dc_expr,
        include_motif_rules=False,
        expression_source="cell_type_specific",
    )
    assert no_motif.activation_required_models == ()
    assert "ctsl-observed" in no_motif.selected_models
    assert "lgmn-observed" in no_motif.selected_models
    assert "ctsl-p2-aromatic" not in no_motif.selected_models
    assert "lgmn-ph6-asn" not in no_motif.selected_models

    # ELANE/CTSG extended motif rules are also surfaced in activation_required_models when expressed.
    neutrophil_plan = select_endolysosomal_panel(
        {"ELANE": 90.0, "CTSG": 75.0},
        expression_source="cell_type_specific",
    )
    assert neutrophil_plan.activation_required_models == ("elane-extended", "ctsg-extended")

    # Conflicting shorthand + explicit track flags fail loudly.
    with pytest.raises(ValueError, match="not both"):
        select_endolysosomal_panel(
            dc_expr,
            include_motif_and_reference=False,
            include_motif_rules=True,
        )

    # Non-human host omits human-curated protease models with explicit reason and caveat.
    mouse_plan = select_endolysosomal_panel(dc_expr, species="mouse")
    assert mouse_plan.selected_models == ()
    assert mouse_plan.activation_required_models == ()
    assert any("non_human_host" in reason for reason in mouse_plan.omitted_models.values())
    assert any("mus_musculus" in c for c in mouse_plan.caveats)


def test_endolysosomal_lgmn_ph_scope_and_ctsl_exact_chemical_form():
    """LGMN pH scope separates endosomal pH ~6.0 (Asn) from lysosomal pH ~4.0 (Asn/Asp), and CTSL reference honors chemical form (#838)."""
    from mhctools import PeptideInput

    prolegumain = "KLMNTNDLEESR"
    assert LGMN_PH_SCOPES == ("both", "endosomal_ph6", "lysosomal_ph4")

    ph6_plan = select_endolysosomal_panel(
        {"LGMN": 40.0},
        lgmn_ph_scope="endosomal_ph6",
        expression_source="cell_type_specific",
    )
    assert ph6_plan.lgmn_ph_scope == "endosomal_ph6"
    assert ph6_plan.selected_models == ("lgmn-ph6-asn", "lgmn-observed")
    assert ph6_plan.activation_required_models == ("lgmn-ph6-asn",)
    assert ph6_plan.omitted_models["lgmn-ph4-asn-asp"] == "excluded_by_lgmn_ph_scope (endosomal_ph6)"

    ph4_plan = select_endolysosomal_panel(
        {"LGMN": 40.0},
        lgmn_ph_scope="lysosomal_ph4",
        expression_source="cell_type_specific",
    )
    assert ph4_plan.lgmn_ph_scope == "lysosomal_ph4"
    assert ph4_plan.selected_models == ("lgmn-ph4-asn-asp", "lgmn-observed")
    assert ph4_plan.activation_required_models == ("lgmn-ph4-asn-asp",)
    assert ph4_plan.omitted_models["lgmn-ph6-asn"] == "excluded_by_lgmn_ph_scope (lysosomal_ph4)"

    df_ph6 = from_cleavage_results(
        ph6_plan.predict_cleavage(prolegumain, enzyme_states={"LGMN": "active"})
    )
    df_ph4 = from_cleavage_results(
        ph4_plan.predict_cleavage(prolegumain, enzyme_states={"LGMN": "active"})
    )
    ph6_matches = list(df_ph6.loc[(df_ph6["prediction_method_name"] == "lgmn-ph6-asn") & (df_ph6["match"] == 1), "bond"])
    ph4_matches = list(df_ph4.loc[(df_ph4["prediction_method_name"] == "lgmn-ph4-asn-asp") & (df_ph4["match"] == 1), "bond"])
    assert ph6_matches == [4, 6]
    assert ph4_matches == [4, 6, 7]

    with pytest.raises(ValueError, match="lgmn_ph_scope"):
        select_endolysosomal_panel({"LGMN": 40.0}, lgmn_ph_scope="neutral_ph7")

    # Supplying enzyme_states for an unselected enzyme fails loudly through mhctools.
    with pytest.raises(ValueError, match="CTSL"):
        ph6_plan.predict_cleavage(prolegumain, enzyme_states={"CTSL": "active"})

    # CTSL exact-substrate catalog distinguishes chemically modified Tusar 2023 substrates
    # from unmodified peptides without extrapolating across chemical forms.
    ctsl_plan = select_endolysosomal_panel(
        {"CTSL": 60.0},
        include_motif_rules=False,
        expression_source="cell_type_specific",
    )
    assert ctsl_plan.selected_models == ("ctsl-observed",)
    unmodified = from_cleavage_results(ctsl_plan.predict_cleavage("KDLLHPSP"))
    assert list(unmodified["status"]) == ["unsupported"]
    modified = from_cleavage_results(
        ctsl_plan.predict_cleavage(
            PeptideInput("KDLLHPSP", n_term="acetylated", c_term="amidated")
        )
    )
    assert list(modified["bond"]) == [3, 4]
    assert list(modified["status"]) == ["reported", "reported"]


def test_select_cytosolic_peptidase_panel_all_twelve_enzymes_and_controls():
    """Cytosolic peptidase panel wires all 12 mhctools>=4.46.0 enzymes with distinct motif/reference semantics (#838)."""
    all_expr = {gene: 25.0 + i for i, gene in enumerate(CYTOSOLIC_PEPTIDASE_GENES)}
    plan = select_cytosolic_peptidase_panel(
        all_expr,
        expression_source="cell_type_specific",
    )
    assert len(CYTOSOLIC_PEPTIDASE_GENES) == 12
    assert plan.selected_models == (
        "tpp2-tripeptidyl",
        "tpp2-observed",
        "npepps-n-terminal",
        "npepps-observed",
        "thop1-observed",
        "nln-observed",
        "nrdc-dibasic",
        "nrdc-observed",
        "ide-observed",
        "lap3-n-terminal",
        "lap3-observed",
        "blmh-n-terminal",
        "dpp8-xp-xa",
        "dpp9-xp-xa",
        "prep-pro",
        "app1-xp",
    )
    assert plan.activation_required_models == ()
    assert dict(plan.unmodeled_expressed_genes) == {}
    assert set(plan.quantitative_gap_genes) == set(CYTOSOLIC_PEPTIDASE_GENES)
    assert "crypt chamber" in plan.quantitative_gap_genes["IDE"]
    assert len(plan.build_cleavage_models()) == 16
    assert not any("Bulk tumor RNA" in c for c in plan.caveats)

    # Turning off reference catalogs drops all 7 *-observed models and surfaces reference-only enzymes.
    motif_only = select_cytosolic_peptidase_panel(
        all_expr,
        include_reference_catalogs=False,
        expression_source="cell_type_specific",
    )
    assert len(motif_only.selected_models) == 9
    assert set(motif_only.unmodeled_expressed_genes) == {"THOP1", "NLN", "IDE"}
    assert all(ev == "motif_rule" for ev in motif_only.evidence_types.values())

    # Turning off motif rules keeps all 7 reference catalogs and surfaces motif-only enzymes.
    ref_only = select_cytosolic_peptidase_panel(
        all_expr,
        include_motif_rules=False,
        expression_source="cell_type_specific",
    )
    assert len(ref_only.selected_models) == 7
    assert set(ref_only.unmodeled_expressed_genes) == {"BLMH", "DPP8", "DPP9", "PREP", "XPNPEP1"}
    assert all(ev == "substrate_reference" for ev in ref_only.evidence_types.values())

    # Real primary-literature cytosolic peptidase substrates evaluate and annotate cleanly.
    glp1_df = plan.annotate_cleavage_table(
        from_cleavage_results(plan.predict_cleavage("HAEGTFTSDVSSYLEGQAAKEFIAWLVKGRG"))
    )
    ide_rows = glp1_df.loc[glp1_df["prediction_method_name"] == "ide-observed"]
    assert list(ide_rows["bond"]) == [12, 19]
    assert (ide_rows["apm_gene"] == "IDE").all()
    assert (ide_rows["apm_evidence_type"] == "substrate_reference").all()
    assert ide_rows["apm_requires_activation"].eq(False).all()

    nrdc_df = plan.annotate_cleavage_table(
        from_cleavage_results(plan.predict_cleavage("AKVTKSLFGRKKKSKNHAQER"))
    )
    nrdc_obs = nrdc_df.loc[nrdc_df["prediction_method_name"] == "nrdc-observed"]
    assert list(nrdc_obs["bond"]) == [9]
    assert (nrdc_obs["apm_gene"] == "NRDC").all()

    tpp2_df = plan.annotate_cleavage_table(
        from_cleavage_results(plan.predict_cleavage("VGAHAGEYGAEALER"))
    )
    tpp2_obs = tpp2_df.loc[tpp2_df["prediction_method_name"] == "tpp2-observed"]
    assert list(tpp2_obs["bond"]) == [3]
    assert (tpp2_obs["apm_gene"] == "TPP2").all()

    lap3_df = plan.annotate_cleavage_table(
        from_cleavage_results(plan.predict_cleavage("QLESIINFEKL"))
    )
    lap3_obs = lap3_df.loc[lap3_df["prediction_method_name"] == "lap3-observed"]
    assert list(lap3_obs["bond"]) == [1]
    assert (lap3_obs["apm_gene"] == "LAP3").all()

    thop1_df = plan.annotate_cleavage_table(
        from_cleavage_results(plan.predict_cleavage("SIINFEKL"))
    )
    thop1_obs = thop1_df.loc[thop1_df["prediction_method_name"] == "thop1-observed"]
    assert list(thop1_obs["substrate_observation"]) == ["cleavage_reported"]
    assert (thop1_obs["apm_gene"] == "THOP1").all()

    # Non-human host omits human-curated cytosolic models with explicit caveat.
    mouse_plan = select_cytosolic_peptidase_panel(all_expr, species="mouse")
    assert mouse_plan.selected_models == ()
    assert len(mouse_plan.omitted_models) == 16
    assert all(r == "non_human_host (mus_musculus)" for r in mouse_plan.omitted_models.values())
    assert any("mus_musculus" in c for c in mouse_plan.caveats)

    # SampleAPMProfile wires cytosolic alongside endolysosomal and annotates combined tables.
    profile = build_sample_apm_profile(
        {"CTSS": 80.0, "LGMN": 45.0, "NRDC": 35.0, "IDE": 20.0},
        lgmn_ph_scope="endosomal_ph6",
        expression_source="deconvolved_tumor",
    )
    assert profile.cytosolic is not None
    assert profile.cytosolic.selected_models == ("nrdc-dibasic", "nrdc-observed", "ide-observed")
    assert profile.to_dict()["cytosolic"]["selected_models"] == [
        "nrdc-dibasic",
        "nrdc-observed",
        "ide-observed",
    ]
    combined = from_cleavage_results(
        profile.endolysosomal.predict_cleavage("ENPVVHFFKNIVTPR")
        + profile.cytosolic.predict_cleavage("HAEGTFTSDVSSYLEGQAAKEFIAWLVKGRG")
    )
    annotated_combined = profile.annotate_cleavage_table(combined)
    assert set(annotated_combined["apm_gene"].dropna()) == {"CTSS", "LGMN", "NRDC", "IDE"}
    assert (annotated_combined["apm_expression_source"] == "deconvolved_tumor").all()


def test_class1_processing_proteasome_blend_live_pepsickle_and_protein_scan():
    """Class1Processing blends real Pepsickle in-vitro-2 C/I scores while keeping both raw components inspectable."""
    tap = _StubDeepTAP({PRAME: 0.80, "SIINFEKLA": 0.40})
    peptides = [PRAME, "SIINFEKLA"]
    n_flanks = ["LQCL", "AAAA"]
    c_flanks = ["LLL", "GGG"]

    m_const = Class1Processing(mode="mechanistic", deeptap_predictor=tap, proteasome_state=0.0)
    m_blend = Class1Processing(mode="mechanistic", deeptap_predictor=tap, proteasome_state=0.70)
    m_immuno = Class1Processing(mode="mechanistic", deeptap_predictor=tap, proteasome_state=1.0)

    df_c = m_const.predict_dataframe(peptides, n_flanks=n_flanks, c_flanks=c_flanks)
    df_b = m_blend.predict_dataframe(peptides, n_flanks=n_flanks, c_flanks=c_flanks)
    df_i = m_immuno.predict_dataframe(peptides, n_flanks=n_flanks, c_flanks=c_flanks)

    methods = set(df_b["predictor_name"])
    assert {
        "class1_processing",
        PEPSICKLE_PROTEASOME_BLEND_METHOD,
        PEPSICKLE_CONSTITUTIVE_METHOD,
        PEPSICKLE_IMMUNOPROTEASOME_METHOD,
        "deeptap_cla",
    } <= methods

    for pep in peptides:
        sub = df_b.loc[df_b["peptide"] == pep].set_index("predictor_name")["score"]
        s_c = float(sub[PEPSICKLE_CONSTITUTIVE_METHOD])
        s_i = float(sub[PEPSICKLE_IMMUNOPROTEASOME_METHOD])
        s_b = float(sub[PEPSICKLE_PROTEASOME_BLEND_METHOD])
        assert s_b == pytest.approx(0.30 * s_c + 0.70 * s_i)

        c_only = float(
            df_c.loc[(df_c["peptide"] == pep) & (df_c["predictor_name"] == PEPSICKLE_PROTEASOME_BLEND_METHOD), "score"].iloc[0]
        )
        i_only = float(
            df_i.loc[(df_i["peptide"] == pep) & (df_i["predictor_name"] == PEPSICKLE_PROTEASOME_BLEND_METHOD), "score"].iloc[0]
        )
        assert c_only == pytest.approx(s_c)
        assert i_only == pytest.approx(s_i)

    # Protein scan and predict_peptide_occurrences work seamlessly with blended Class1Processing.
    prot_res = m_blend.predict_proteins({"PRAME": PRAME_PROTEIN}, peptide_lengths=[9])
    assert len(prot_res["PRAME"]) > 0
    prame_hit = [r for r in prot_res["PRAME"] if r.preds[0].peptide == PRAME][0]
    assert {p.predictor_name for p in prame_hit.preds} >= {
        "class1_processing",
        PEPSICKLE_PROTEASOME_BLEND_METHOD,
        PEPSICKLE_CONSTITUTIVE_METHOD,
        PEPSICKLE_IMMUNOPROTEASOME_METHOD,
    }

    occ_df = predict_peptide_occurrences(
        [
            {"prediction_id": "p1", "peptide": PRAME, "n_flank": "LQCL", "c_flank": "LLL"},
            {"prediction_id": "p2", "peptide": "SIINFEKLA", "n_flank": "AAAA", "c_flank": "GGG"},
        ],
        m_blend,
    )
    assert set(occ_df["prediction_method_name"]) >= {
        "class1_processing",
        PEPSICKLE_PROTEASOME_BLEND_METHOD,
        PEPSICKLE_CONSTITUTIVE_METHOD,
        PEPSICKLE_IMMUNOPROTEASOME_METHOD,
    }

    # Unmeasured ProteasomeState falls back cleanly to unconditioned Pepsickle without fabricating lambda.
    unmeasured = infer_proteasome_state(None)
    m_unmeasured = Class1Processing(mode="mechanistic", deeptap_predictor=tap, proteasome_state=unmeasured)
    assert "pepsickle" in m_unmeasured.components
    assert "pepsickle_constitutive" not in m_unmeasured.components

    # Passing proteasome_state without Pepsickle active fails loudly.
    with pytest.raises(ValueError, match="Pepsickle"):
        Class1Processing(mode="default", deeptap_predictor=tap, proteasome_state=0.5)
    with pytest.raises(ValueError, match="unmeasured"):
        proteasome_blend_expression(unmeasured)

    # Non-human host alleles fail on Class1Processing and warn on proteasome-blended policies.
    with pytest.raises(ValueError, match="Class1Processing"):
        TopiaryPredictor(models=[m_blend], alleles=["H2-Kb"])

    policy = class1_dna_only(anchor="mhcflurry_ba", processing_mode="mechanistic", proteasome_state=0.8)
    mouse_rows = pd.concat([
        pd.DataFrame(dict(
            source_sequence_name="src", peptide_offset=[0, 1], peptide=peptides,
            allele="H2-Kb", kind="pMHC_affinity", prediction_method_name="mhcflurry",
            value=[20.0, 200.0], percentile_rank=[0.2, 2.0], score=[0.9, 0.3],
        )),
        df_b.rename(columns={"predictor_name": "prediction_method_name"}).assign(
            source_sequence_name="src",
            peptide_offset=df_b["peptide"].map({PRAME: 0, "SIINFEKLA": 1}),
            allele="",
        ),
    ], ignore_index=True)
    with pytest.warns(SpeciesMismatchWarning, match="pepsickle-in-vitro-2-human-only"):
        evaluate_selection_policy(TopiaryResult(mouse_rows), policy)
