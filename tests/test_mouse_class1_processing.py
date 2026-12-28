"""Unit, biological sanity, and integration tests for murine class I processing and policies."""

import warnings

import numpy as np
import pandas as pd
import pytest

from mhctools import HumanTAPSMM, MouseTAPSMM, Panel, Pepsickle, RandomBindingPredictor

from topiary import (
    BUILTIN_SELECTION_POLICIES,
    DEFAULT_MOUSE_CLASS1_PROCESSING_WEIGHTS,
    MouseClass1Processing,
    PEPSICKLE_ALL_MAMMAL_CONSTITUTIVE_METHOD,
    PEPSICKLE_ALL_MAMMAL_IMMUNOPROTEASOME_METHOD,
    PEPSICKLE_ALL_MAMMAL_PROTEASOME_BLEND_METHOD,
    ProteinFragment,
    SpeciesMismatchWarning,
    TopiaryPredictor,
    TopiaryResult,
    check_predictor_species,
    evaluate_selection_policy,
    infer_proteasome_state,
    load_mouse_processing_calibration,
    load_selection_policy,
    mouse_class1_dna_only,
    mouse_class1_processing_expression,
    mouse_class1_rna_high_sensitivity,
    mouse_class1_rna_precision,
    mouse_processing_weights,
    predict_peptide_occurrences,
)

OVA_SEQ = "SGLEQLESSIINFEKLTEWTSSNV"
OVA_PEP = "SIINFEKL"
B16_M30_SEQ = "PSKPSFQEFVDWENVSPELNSTDQPFL"
B16_M30_PEP = "VDWENVSPEL"
LCMV_GP33_PEP = "KAVYNFATC"


def test_mouse_processing_calibration_and_weights():
    """GRCm39 calibration loads with valid stats for every murine component."""
    cal = load_mouse_processing_calibration()
    assert cal["species"] == "Mus musculus"
    assert "GRCm39" in cal["source"]
    expected_keys = {
        "tap_smm_mouse_k0",
        "tap_smm_mouse_mean_k0_1",
        "pepsickle_all_mammal_cterm",
        "pepsickle_all_mammal_nterm_cterm",
        "pepsickle_all_mammal_invitro2_constitutive",
        "pepsickle_all_mammal_invitro2_immunoproteasome",
    }
    assert expected_keys <= set(cal["components"])
    for key in expected_keys:
        entry = cal["components"][key]
        assert entry["n"] == 5000
        assert entry["std"] > 0.0
        assert len(entry["quantiles_0_to_100"]) == 101

    assert mouse_processing_weights() == DEFAULT_MOUSE_CLASS1_PROCESSING_WEIGHTS
    assert mouse_processing_weights("pepsickle=3,tap_smm_mouse=7") == pytest.approx(
        {"pepsickle": 0.3, "tap_smm_mouse": 0.7}
    )
    with pytest.raises(ValueError, match="Unsupported mouse processing"):
        mouse_processing_weights({"deeptap": 1.0})
    with pytest.raises(ValueError, match="positive weight"):
        mouse_processing_weights({"pepsickle": 0.0, "tap_smm_mouse": 0.0})


def test_mouse_class1_processing_biological_sanity_and_scans():
    """Canonical mouse epitopes (OVA SIINFEKL, B16 M30, LCMV gp33) score cleanly above basic C-term control."""
    model = MouseClass1Processing()
    peptides = [OVA_PEP, "SIINFEKK", B16_M30_PEP, LCMV_GP33_PEP]
    n_flanks = ["SGLEQLES", "SGLEQLES", "PSKPSFQEF", "DEVINIVIIVLIIITSI"]
    c_flanks = ["TEWTSSNV", "TEWTSSNV", "NSTDQPFL", "GIAGLVLF"]

    df = model.predict_dataframe(peptides, n_flanks=n_flanks, c_flanks=c_flanks)
    assert set(df["predictor_name"]) == {"mouse_class1_processing", "tap_smm_mouse", "pepsickle"}

    proc_scores = df.loc[df["predictor_name"] == "mouse_class1_processing"].set_index("peptide")["score"]
    tap_scores = df.loc[df["predictor_name"] == "tap_smm_mouse"].set_index("peptide")["score"]
    # Burgevin 2008: murine TAP disfavors basic C-termini (K/R); OVA SIINFEKL strongly outperforms SIINFEKK.
    assert float(tap_scores[OVA_PEP]) > float(tap_scores["SIINFEKK"])
    assert float(proc_scores[OVA_PEP]) > float(proc_scores["SIINFEKK"])
    # Canonical murine positive controls score well above the GRCm39 proteome median (0.5).
    assert float(proc_scores[OVA_PEP]) > 0.75
    assert float(proc_scores[B16_M30_PEP]) > 0.75
    assert float(proc_scores[LCMV_GP33_PEP]) > 0.65

    # Native protein scan + TopiaryPredictor + Panel + predict_peptide_occurrences all agree.
    prot_res = model.predict_proteins({"OVA": OVA_SEQ}, peptide_lengths=[8])
    ova_hits = [r for r in prot_res["OVA"] if r.preds[0].peptide == OVA_PEP]
    assert len(ova_hits) == 1
    assert {p.predictor_name for p in ova_hits[0].preds} == {
        "mouse_class1_processing", "tap_smm_mouse", "pepsickle",
    }

    occ_df = predict_peptide_occurrences(
        [
            {"prediction_id": "ova", "peptide": OVA_PEP, "n_flank": "SGLEQLES", "c_flank": "TEWTSSNV"},
            {"prediction_id": "neg", "peptide": "SIINFEKK", "n_flank": "SGLEQLES", "c_flank": "TEWTSSNV"},
        ],
        model,
    )
    assert set(occ_df["prediction_method_name"]) == {
        "mouse_class1_processing", "tap_smm_mouse", "pepsickle",
    }

    mouse_mhc = RandomBindingPredictor(alleles=["H2-Kb"], default_peptide_lengths=[8])
    panel = Panel([("mhc", mouse_mhc), ("proc", model)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pred_df = TopiaryPredictor(models=panel).predict_from_fragments([
            ProteinFragment(
                fragment_id="ova_mut",
                source_type="variant:reference",
                sequence=OVA_SEQ,
                annotations={"species": "mouse"},
            ),
            ProteinFragment(
                fragment_id="lcmv_viral",
                source_type="viral:rna_assembled",
                sequence="DEVINIVIIVLIIITSIKAVYNFATCGIA",
                annotations={"species": "lcmv"},
            ),
        ])
    assert not [w for w in caught if issubclass(w.category, SpeciesMismatchWarning)]
    assert {"random", "mouse_class1_processing", "tap_smm_mouse", "pepsickle"} <= set(
        pred_df["prediction_method_name"]
    )


def test_mouse_class1_processing_proteasome_conditioning_and_guards():
    """All-mammal C/I proteasome blending works with mouse PSMB expression and rejects incompatible components/hosts."""
    mouse_ifng_state = infer_proteasome_state(
        {
            "Psmb5": 15.0, "Psmb6": 15.0, "Psmb7": 15.0,
            "Psmb8": 135.0, "Psmb9": 135.0, "Psmb10": 135.0,
        },
        species="mouse",
        expression_source="cell_type_specific",
    )
    assert mouse_ifng_state.immunoproteasome_weight == pytest.approx(0.9)

    m_blend = MouseClass1Processing(proteasome_state=mouse_ifng_state)
    df = m_blend.predict_dataframe([OVA_PEP, B16_M30_PEP], n_flanks=["SGLEQLES", "PSKPSFQEF"], c_flanks=["TEWTSSNV", "NSTDQPFL"])
    assert {
        "mouse_class1_processing",
        "tap_smm_mouse",
        PEPSICKLE_ALL_MAMMAL_CONSTITUTIVE_METHOD,
        PEPSICKLE_ALL_MAMMAL_IMMUNOPROTEASOME_METHOD,
        PEPSICKLE_ALL_MAMMAL_PROTEASOME_BLEND_METHOD,
    } <= set(df["predictor_name"])

    for pep in (OVA_PEP, B16_M30_PEP):
        sub = df.loc[df["peptide"] == pep].set_index("predictor_name")["score"]
        assert float(sub[PEPSICKLE_ALL_MAMMAL_PROTEASOME_BLEND_METHOD]) == pytest.approx(
            0.1 * float(sub[PEPSICKLE_ALL_MAMMAL_CONSTITUTIVE_METHOD])
            + 0.9 * float(sub[PEPSICKLE_ALL_MAMMAL_IMMUNOPROTEASOME_METHOD])
        )

    # Unmeasured ProteasomeState falls back cleanly to unconditioned all-mammal Pepsickle.
    unmeasured = infer_proteasome_state(None, species="mouse")
    m_unmeasured = MouseClass1Processing(proteasome_state=unmeasured)
    assert "pepsickle" in m_unmeasured.components
    assert "pepsickle_constitutive" not in m_unmeasured.components

    # Component & species guardrails fail early and loudly.
    with pytest.raises(ValueError, match="Mus musculus TAPSMM"):
        MouseClass1Processing(tap_predictor=HumanTAPSMM())
    with pytest.raises(ValueError, match="human_only=False"):
        MouseClass1Processing(pepsickle_predictor=Pepsickle(human_only=True))
    with pytest.raises(ValueError, match="Pepsickle"):
        MouseClass1Processing(weights={"tap_smm_mouse": 1.0}, proteasome_state=0.5)
    with pytest.raises(ValueError, match="pepsickle"):
        mouse_class1_processing_expression(weights={"tap_smm_mouse": 1.0}, proteasome_state=0.5)

    # Host-species mismatch fails loudly on human or canine alleles/hosts.
    with pytest.raises(ValueError, match="MouseClass1Processing.*Homo sapiens"):
        check_predictor_species(m_blend, alleles=["HLA-A*02:01"])
    with pytest.raises(ValueError, match="MouseClass1Processing.*Homo sapiens"):
        check_predictor_species(m_blend, species="human")
    with pytest.raises(ValueError, match="MouseClass1Processing.*Canis"):
        check_predictor_species(m_blend, alleles=["DLA-88*508:01"])
    with pytest.raises(ValueError, match="MouseClass1Processing.*Homo sapiens"):
        TopiaryPredictor(models=[m_blend]).predict_from_fragments([
            ProteinFragment(
                fragment_id="h1",
                source_type="variant:reference",
                sequence="LQCLSLLQHLIGLL",
                annotations={"species": "human"},
            )
        ])


def test_mouse_selection_policies_ranking_gating_and_species_warnings():
    """Mouse selection policies rank cleanly on H2 without warnings and warn on HLA."""
    peptides = [OVA_PEP, "SIINFEKK", "AAALLLVVL", "DDDRRRKKK", "ZZZZERO0"]
    tpm = np.array([12.0, 12.0, 8.0, 2.0, 0.0])
    ranks = np.array([0.15, 0.15, 0.60, 1.50, 0.05])
    tap_scores = np.array([-0.8, -2.4, -1.4, -3.5, -1.0])
    pep_scores = np.array([0.80, 0.58, 0.65, 0.20, 0.50])
    proc_scores = np.array([0.83, 0.59, 0.68, 0.25, 0.60])

    def _frame(allele: str) -> pd.DataFrame:
        return pd.concat([
            pd.DataFrame(dict(
                source_sequence_name="src", peptide_offset=range(len(peptides)), peptide=peptides,
                allele=allele, kind=kind, prediction_method_name=method, alt_tpm=tpm,
                score=score, value=value, percentile_rank=rank,
            ))
            for kind, method, score, value, rank in [
                ("pMHC_presentation", "netmhcpan42", 0.7, None, ranks),
                ("pMHC_affinity", "mhcflurry", 0.7, 30.0, ranks),
                ("antigen_processing", "mouse_class1_processing", proc_scores, None, None),
                ("tap_transport", "tap_smm_mouse", tap_scores, None, None),
                ("proteasome_cleavage", "pepsickle", pep_scores, None, None),
            ]
        ], ignore_index=True)

    mouse_df = _frame("H2-K*b")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dna_ev = evaluate_selection_policy(TopiaryResult(mouse_df), mouse_class1_dna_only())
        inline_ev = evaluate_selection_policy(
            TopiaryResult(mouse_df), load_selection_policy("mouse_class1_dna_only:netmhcpan_el:inline")
        )
        rna_prec_ev = evaluate_selection_policy(TopiaryResult(mouse_df), mouse_class1_rna_precision())
        rna_hs_ev = evaluate_selection_policy(
            TopiaryResult(mouse_df), mouse_class1_rna_high_sensitivity(tap_gate=True, tap_gate_quantile=0.30)
        )
    assert not [w for w in caught if issubclass(w.category, SpeciesMismatchWarning)]

    # Equal MHC rank: OVA SIINFEKL beats basic-C-term SIINFEKK via murine processing!
    for ev in (dna_ev, inline_ev, rna_prec_ev):
        ordered = ev.selected.sort_values("score", ascending=False)["peptide"].tolist()
        assert ordered.index(OVA_PEP) < ordered.index("SIINFEKK")
    # RNA policies exclude alt_tpm=0.0, and tap_gate drops the bottom-30% murine TAP scorer.
    assert "ZZZZERO0" not in set(rna_prec_ev.selected["peptide"])
    assert "DDDRRRKKK" not in set(rna_hs_ev.selected["peptide"])
    assert OVA_PEP in set(rna_hs_ev.selected["peptide"])

    # Built-in presets registered cleanly.
    for key in (
        "mouse_class1_dna_only",
        "mouse_class1_dna_only:netmhcpan_el:inline",
        "mouse_class1_dna_only:mhcflurry_ba",
        "mouse_class1_dna_only:mhcflurry_ba:inline",
        "mouse_class1_rna_precision",
        "mouse_class1_rna_precision:mhcflurry_ba",
        "mouse_class1_rna_high_sensitivity",
        "mouse_class1_rna_high_sensitivity:tap_gate",
        "mouse_class1_rna_high_sensitivity:tap_gate_30",
    ):
        assert key in BUILTIN_SELECTION_POLICIES
        assert load_selection_policy(key) is not None

    # Evaluating murine policies on human HLA emits SpeciesMismatchWarning.
    human_df = _frame("HLA-A*02:01")
    with pytest.warns(SpeciesMismatchWarning, match="mouse_class1_processing.*Homo sapiens"):
        evaluate_selection_policy(TopiaryResult(human_df), mouse_class1_dna_only())
    with pytest.warns(SpeciesMismatchWarning, match="tap_smm_mouse.*Homo sapiens"):
        evaluate_selection_policy(
            TopiaryResult(human_df), mouse_class1_rna_high_sensitivity(tap_gate=True)
        )


def test_mouse_class1_processing_flank_lengths_x_slicing_and_cache_compatibility():
    """MouseClass1Processing declares (15, 15) flanks for Pepsickle, slices X windows, and caches cleanly (#883)."""
    from topiary import CachedPredictor

    model = MouseClass1Processing(default_peptide_lengths=[9])
    assert model.protein_flank_lengths() == (15, 15)
    assert MouseClass1Processing(weights={"tap_smm_mouse": 1.0}).protein_flank_lengths() == (0, 0)
    assert MouseClass1Processing(
        weights={"tap_smm_mouse": 1.0},
        tap_predictor=MouseTAPSMM(precursor_overhangs=(0, 1)),
    ).protein_flank_lengths() == (1, 0)

    # Two proteins sharing 7-aa flanks around SIINFEKLA that differ at the 8th C-flank residue
    # (Pepsickle uses 8-aa context) must keep distinct flanks in CachedPredictor without conflict.
    p_w = "AAAAAAAAAAAAAAASIINFEKLAAAAAAAAWAAAAAAA"
    p_d = "AAAAAAAAAAAAAAASIINFEKLAAAAAAAADAAAAAAA"
    pred_df = TopiaryPredictor(models=[model]).predict_from_named_sequences(
        {"p_w": p_w, "p_d": p_d},
    )
    proc_only = pred_df.loc[
        pred_df["prediction_method_name"] == "mouse_class1_processing"
    ].assign(predictor_version="1.0")
    cached = CachedPredictor(proc_only)
    replayed = cached.predict_proteins_dataframe({"p_w": p_w, "p_d": p_d})
    w_score = float(
        replayed.loc[
            (replayed["source_sequence_name"] == "p_w") & (replayed["peptide"] == "SIINFEKLA"),
            "score",
        ].iloc[0]
    )
    d_score = float(
        replayed.loc[
            (replayed["source_sequence_name"] == "p_d") & (replayed["peptide"] == "SIINFEKLA"),
            "score",
        ].iloc[0]
    )
    assert w_score != d_score
    pep_only = pred_df.loc[pred_df["prediction_method_name"] == "pepsickle"]
    cached_pep = CachedPredictor(pep_only)
    replayed_pep = cached_pep.predict_proteins_dataframe({"p_w": p_w, "p_d": p_d})
    assert len(replayed_pep) == len(pep_only)

    # Under protein_x_policy="windows", X at the 8th C-flank residue must be excluded
    # rather than leaked into Pepsickle, while an X beyond 15 aa must not alter the score.
    p_x8 = "AAAAAAAAAAAAAAASIINFEKLAAAAAAAAXAAAAAAA"
    p_x20 = "AAAAAAAAAAAAAAASIINFEKLAAAAAAAAWAAAAAAAX"
    res_x = TopiaryPredictor(
        models=[model], protein_x_policy="windows",
    ).predict_from_named_sequences({"p_x8": p_x8, "p_x20": p_x20, "p_clean": p_w})
    proc_x = res_x.loc[res_x["prediction_method_name"] == "mouse_class1_processing"]
    assert proc_x.loc[
        (proc_x["source_sequence_name"] == "p_x8") & (proc_x["peptide"] == "SIINFEKLA")
    ].empty
    clean_score = float(
        proc_x.loc[
            (proc_x["source_sequence_name"] == "p_clean") & (proc_x["peptide"] == "SIINFEKLA"),
            "score",
        ].iloc[0]
    )
    x20_score = float(
        proc_x.loc[
            (proc_x["source_sequence_name"] == "p_x20") & (proc_x["peptide"] == "SIINFEKLA"),
            "score",
        ].iloc[0]
    )
    assert x20_score == pytest.approx(clean_score)


def test_mouse_class1_processing_nterm_cterm_calibration_scalar_length_and_mixed_windows():
    """nterm_cterm picks the right calibration (#884), scalar peptide_lengths works (#885), mixed windows validate (#886)."""
    from topiary import (
        predict_protein_windows,
        processing_score_from_z,
        standardize_processing_score,
    )

    # #884: Pepsickle(scoring="nterm_cterm") exposes a callable function, not a string.
    pep_ntct = Pepsickle(model_type="epitope", human_only=False, scoring="nterm_cterm")
    model_ntct = MouseClass1Processing(pepsickle_predictor=pep_ntct)
    df = model_ntct.predict_dataframe([OVA_PEP], n_flanks=["SGLEQLES"], c_flanks=["TEWTSSNV"])
    by_method = df.set_index("predictor_name")["score"]
    cal = load_mouse_processing_calibration()
    expected_z = (
        0.5 * standardize_processing_score(float(by_method["pepsickle"]), "pepsickle_all_mammal_nterm_cterm", cal)
        + 0.5 * standardize_processing_score(float(by_method["tap_smm_mouse"]), "tap_smm_mouse_k0", cal)
    )
    wrong_z = (
        0.5 * standardize_processing_score(float(by_method["pepsickle"]), "pepsickle_all_mammal_cterm", cal)
        + 0.5 * standardize_processing_score(float(by_method["tap_smm_mouse"]), "tap_smm_mouse_k0", cal)
    )
    assert float(by_method["mouse_class1_processing"]) == pytest.approx(
        processing_score_from_z(expected_z)
    )
    assert abs(float(by_method["mouse_class1_processing"]) - processing_score_from_z(wrong_z)) > 1e-3

    # #885: predict_proteins accepts scalar int peptide_lengths.
    model = MouseClass1Processing()
    scalar_res = model.predict_proteins({"OVA": OVA_SEQ}, peptide_lengths=8)
    list_res = model.predict_proteins({"OVA": OVA_SEQ}, peptide_lengths=[8])
    assert [r.preds[0].peptide for r in scalar_res["OVA"]] == [
        r.preds[0].peptide for r in list_res["OVA"]
    ]

    # #886: mixed proteasome mode passes validate_protein_predictions via predict_protein_windows
    # and TopiaryPredictor(only_novel_epitopes=True).
    mixed = MouseClass1Processing(proteasome_state="mixed", default_peptide_lengths=[8])
    win_df = predict_protein_windows(mixed, {"OVA": OVA_SEQ}, [("OVA", 8, 8)])
    assert {
        "mouse_class1_processing",
        "tap_smm_mouse",
        PEPSICKLE_ALL_MAMMAL_CONSTITUTIVE_METHOD,
        PEPSICKLE_ALL_MAMMAL_IMMUNOPROTEASOME_METHOD,
        PEPSICKLE_ALL_MAMMAL_PROTEASOME_BLEND_METHOD,
    } <= set(win_df["prediction_method_name"])

    frag = ProteinFragment(
        fragment_id="ova_mut",
        source_type="variant:reference",
        sequence=OVA_SEQ,
        target_intervals=[(10, 11)],
        annotations={"species": "mouse"},
    )
    novel_df = TopiaryPredictor(models=[mixed], only_novel_epitopes=True).predict_from_fragments([frag])
    assert {
        "mouse_class1_processing",
        PEPSICKLE_ALL_MAMMAL_CONSTITUTIVE_METHOD,
        PEPSICKLE_ALL_MAMMAL_IMMUNOPROTEASOME_METHOD,
        PEPSICKLE_ALL_MAMMAL_PROTEASOME_BLEND_METHOD,
    } <= set(novel_df["prediction_method_name"])
