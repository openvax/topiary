"""Tests for canonical biochemical tables and null/empty safety in topiary.properties (#875-#877)."""

import math

import numpy as np
import pandas as pd
import pytest

from topiary import (
    AMINO_ACIDS,
    Column,
    EvalContext,
    add_peptide_properties,
    peptide_properties,
)
from topiary.properties import (
    _DIWV,
    _MASS,
    _PROPERTIES,
    DifficultNterm,
    InstabilityIndex,
    MolecularWeight,
)


def test_diwv_table_has_all_400_standard_dipeptides_and_matches_guruprasad_protparam():
    """#875: complete 400-entry Guruprasad (1990) Table 2 matches ExPASy ProtParam."""
    expected_pairs = {a + b for a in AMINO_ACIDS for b in AMINO_ACIDS}
    assert set(_DIWV.keys()) == expected_pairs
    assert len(_DIWV) == 400

    # Canonical ProtParam reference values from #875
    assert peptide_properties("SPPPPPPPPS")["instability_index"] == pytest.approx(207.02, abs=1e-6)
    assert peptide_properties("ACDEFGHIK")["instability_index"] == pytest.approx(118.50, abs=1e-6)
    assert peptide_properties("CWCWCWCWC")["instability_index"] == pytest.approx(114.133333, abs=1e-5)
    assert peptide_properties("GGGGGGGGG")["instability_index"] == pytest.approx(118.577778, abs=1e-5)
    assert peptide_properties("SIINFEKL")["instability_index"] == pytest.approx(-20.65, abs=1e-6)

    # Every formerly mis-transcribed or missing pair now yields its Guruprasad weight
    assert _DIWV["CW"] == pytest.approx(24.68)
    assert _DIWV["ED"] == pytest.approx(20.26)
    assert _DIWV["ES"] == pytest.approx(20.26)
    assert _DIWV["DS"] == pytest.approx(20.26)
    assert _DIWV["WL"] == pytest.approx(13.34)
    assert _DIWV["SP"] == pytest.approx(44.94)
    assert _DIWV["PP"] == pytest.approx(20.26)
    assert _DIWV["AC"] == pytest.approx(44.94)

    # Unknown residues (e.g. X) use the neutral 1.0 baseline weight rather than 0.0
    assert peptide_properties("AX")["instability_index"] == pytest.approx(5.0)


def test_diwv_agrees_with_biopython_protparam_when_installed():
    """Cross-check all 400 dipeptide pairs and realistic peptides against Biopython ProtParam."""
    ProtParam = pytest.importorskip("Bio.SeqUtils.ProtParam")
    ProtParamData = pytest.importorskip("Bio.SeqUtils.ProtParamData")

    for first in AMINO_ACIDS:
        for second in AMINO_ACIDS:
            pair = first + second
            assert _DIWV[pair] == pytest.approx(ProtParamData.DIWV[first][second], abs=1e-9), pair

    for seq in ("SPPPPPPPPS", "ACDEFGHIK", "CWCWCWCWC", "GGGGGGGGG", "SIINFEKL", "GILGFVFTL", "ELAGIGILTV"):
        expected = ProtParam.ProteinAnalysis(seq).instability_index()
        assert peptide_properties(seq)["instability_index"] == pytest.approx(expected, abs=1e-6), seq


def test_mass_table_uses_iupac_average_weights_including_glycine():
    """#876: all 20 residues including Glycine (75.07 Da) use IUPAC average molecular weights."""
    assert set(_MASS.keys()) == set(AMINO_ACIDS)
    assert _MASS["G"] == pytest.approx(75.07)

    # Poly-glycine 9-mer: 9 * 75.07 - 8 * 18.015 = 531.51 Da (not 531.15 Da with 75.03)
    assert peptide_properties("GGGGGGGGG")["molecular_weight"] == pytest.approx(531.51, abs=1e-6)

    # Verify every single amino acid matches IUPAC average weight within 0.01 Da
    IUPACData = pytest.importorskip("Bio.Data.IUPACData")
    for aa in AMINO_ACIDS:
        assert _MASS[aa] == pytest.approx(IUPACData.protein_weights[aa], abs=0.01), aa


def test_add_peptide_properties_handles_null_peptides_and_empty_dataframes():
    """#877: null wt_peptide cells yield NaN/pd.NA and empty DataFrames return typed columns."""
    df = pd.DataFrame(
        {
            "peptide": ["SIINFEKL", "QAAAAAC", "GGGGGGGGG"],
            "wt_peptide": ["SIINFEKL", None, np.nan],
        },
        index=[10, 20, 30],
    )
    out = add_peptide_properties(df, peptide_column="wt_peptide", prefix="wt_")

    assert list(out.index) == [10, 20, 30]
    expected_row0 = peptide_properties("SIINFEKL")
    for name in _PROPERTIES:
        col = f"wt_{name}"
        assert col in out.columns
        val0 = out.loc[10, col]
        exp0 = expected_row0[name]
        if isinstance(exp0, float) and math.isnan(exp0):
            assert pd.isna(val0)
        elif isinstance(exp0, bool):
            assert bool(val0) is exp0
        else:
            assert val0 == pytest.approx(exp0)
        assert pd.isna(out.loc[20, col]), col
        assert pd.isna(out.loc[30, col]), col

    # All-null column also succeeds without error
    all_null = pd.DataFrame({"wt_peptide": [None, np.nan, pd.NA]})
    all_null_out = add_peptide_properties(all_null, peptide_column="wt_peptide", prefix="wt_")
    for name in _PROPERTIES:
        assert all_null_out[f"wt_{name}"].isna().all(), name

    # Empty DataFrame (float64 default empty dtype) succeeds with properly typed columns
    empty = pd.DataFrame({"peptide": []})
    empty_out = add_peptide_properties(empty)
    assert len(empty_out) == 0
    for name in _PROPERTIES:
        assert name in empty_out.columns
    assert empty_out["molecular_weight"].dtype == np.dtype("float64")
    assert empty_out["aromaticity"].dtype == np.dtype("int64")
    assert empty_out["difficult_nterm"].dtype == np.dtype("bool")

    # Non-null non-string entries still fail loudly with TypeError
    bad = pd.DataFrame({"peptide": ["SIINFEKL", 12345]})
    with pytest.raises(TypeError, match="Expected string or null peptide values"):
        add_peptide_properties(bad, include=["charge"])
    with pytest.raises(TypeError, match="Expected string or null peptide values"):
        add_peptide_properties(bad, include=["aromaticity"])


def test_properties_dsl_nodes_compose_with_null_and_materialized_columns():
    """DSL PeptideProperty nodes and materialized Column() agree on canonical values and nulls."""
    df = pd.DataFrame({
        "peptide": ["SPPPPPPPPS", "GGGGGGGGG", "QAAAAAC"],
        "wt_peptide": ["SIINFEKL", None, "QAAAAAC"],
        "allele": ["HLA-A*02:01"] * 3,
    })
    enriched = add_peptide_properties(df, peptide_column="wt_peptide", prefix="wt_")
    ctx = EvalContext(enriched, group_keys=["peptide", "allele"])

    assert InstabilityIndex.eval(ctx).tolist() == pytest.approx(
        [peptide_properties(p)["instability_index"] for p in df["peptide"]]
    )
    assert MolecularWeight.eval(ctx).tolist() == pytest.approx(
        [peptide_properties(p)["molecular_weight"] for p in df["peptide"]]
    )
    assert DifficultNterm.eval(ctx).tolist() == pytest.approx([0.0, 0.0, 1.0])

    # Materialized nullable boolean and float wt_* columns evaluate cleanly via Column()
    wt_ii = Column("wt_instability_index").eval(ctx)
    assert wt_ii.iloc[0] == pytest.approx(-20.65)
    assert math.isnan(wt_ii.iloc[1])
    wt_nterm = Column("wt_difficult_nterm").eval(ctx)
    assert wt_nterm.iloc[0] == pytest.approx(0.0)
    assert math.isnan(wt_nterm.iloc[1])
    assert wt_nterm.iloc[2] == pytest.approx(1.0)


def test_core_and_composition_primary_source_formulas():
    """#996: Pace UV280, Shannon entropy, Ikai aliphatic index, and 20-AA fractions match primary formulas."""
    p = peptide_properties("WWYYCCC", groups=["core", "composition"])
    assert p["length"] == 7
    assert p["extinction_coeff_reduced"] == pytest.approx(5500.0 * 2 + 1490.0 * 2)
    assert p["extinction_coeff_oxidized"] == pytest.approx(5500.0 * 2 + 1490.0 * 2 + 125.0 * 1)
    assert p["unique_aa_count"] == 3
    assert p["max_homopolymer_run"] == 3
    assert p["aromaticity"] == 4
    assert p["aromatic_fraction"] == pytest.approx(4 / 7)

    # Shannon entropy: 0 bits for homopolymer, 2 bits for 4 equiprobable residues
    assert peptide_properties("AAAAAA", include=["shannon_entropy"])["shannon_entropy"] == pytest.approx(0.0)
    assert peptide_properties("ACDE", include=["shannon_entropy"])["shannon_entropy"] == pytest.approx(2.0)

    # Ikai (1980): 100 * (f_A + 2.9 * f_V + 3.9 * (f_I + f_L))
    assert peptide_properties("AVIL", include=["aliphatic_index"])["aliphatic_index"] == pytest.approx(
        100.0 * (0.25 + 2.9 * 0.25 + 3.9 * 0.5)
    )

    # 20-AA fractions sum to 1.0 on canonical peptides
    comp = peptide_properties("SIINFEKL", groups=["composition"])
    assert len(comp) == 20
    assert sum(comp.values()) == pytest.approx(1.0)
    assert comp["aa_fraction_I"] == pytest.approx(2 / 8)


def test_electrochemistry_pi_capping_and_das_pappu_kappa():
    """#996: Lehninger Henderson-Hasselbalch charge/pI and Das & Pappu (2013) kappa."""
    from topiary import isoelectric_point, net_charge_at_ph

    # Monotonicity across pH 5.5 -> 7.0 -> 7.4 -> 8.5 for a histidine-rich peptide
    c = peptide_properties("KHDER", groups=["charge"])
    assert c["net_charge_ph55"] > c["net_charge_ph7"] > c["net_charge_ph74"] > c["net_charge_ph85"]
    assert c["net_charge_ph7"] == pytest.approx(net_charge_at_ph("KHDER", ph=7.0), abs=1e-12)
    assert c["net_charge_per_residue"] == pytest.approx(c["net_charge_ph7"] / 5.0, abs=1e-12)
    assert c["abs_net_charge_per_residue"] == pytest.approx(abs(c["net_charge_ph7"]) / 5.0, abs=1e-12)
    assert c["isoelectric_point"] == pytest.approx(isoelectric_point("KHDER"), abs=1e-10)
    assert c["distance_from_neutral_pi"] == pytest.approx(abs(c["isoelectric_point"] - 7.0), abs=1e-12)
    # Net charge at pI is ~0
    assert abs(net_charge_at_ph("KHDER", ph=c["isoelectric_point"])) < 1e-8

    # N-terminal acetylation removes +1 N-term; C-terminal amidation removes -1 C-term
    q_uncapped = net_charge_at_ph("AAAAA", ph=7.0)
    q_ac = net_charge_at_ph("AAAAA", ph=7.0, n_term_acetylated=True)
    q_nh2 = net_charge_at_ph("AAAAA", ph=7.0, c_term_amidated=True)
    assert q_ac < q_uncapped - 0.95
    assert q_nh2 > q_uncapped + 0.95
    assert isoelectric_point("AAAAA", n_term_acetylated=True) < isoelectric_point("AAAAA")
    assert isoelectric_point("AAAAA", c_term_amidated=True) > isoelectric_point("AAAAA")

    # Das & Pappu (2013) exact kappa
    assert peptide_properties("KKKKKEEEEE", include=["charge_patterning_kappa"])["charge_patterning_kappa"] == pytest.approx(1.0, abs=1e-12)
    assert peptide_properties("KEKEKEKEKE", include=["charge_patterning_kappa"])["charge_patterning_kappa"] < 0.05
    assert peptide_properties("AAAAAKKKKK", include=["charge_patterning_kappa"])["charge_patterning_kappa"] == pytest.approx(0.0)
    assert peptide_properties("KEKE", include=["charge_patterning_kappa"])["charge_patterning_kappa"] == pytest.approx(0.0)

    # Max uncharged run and Boman (2003) index
    assert peptide_properties("KAAAAADAA", include=["max_uncharged_run"])["max_uncharged_run"] == 5
    assert peptide_properties("R", include=["boman_index"])["boman_index"] == pytest.approx(14.92)
    assert peptide_properties("L", include=["boman_index"])["boman_index"] == pytest.approx(-4.92)


def test_hydrophobicity_amphipathicity_chothia_and_aggregation_scales():
    """#996: Janin, Wimley-White, Eisenberg moments, Chothia volume, WALTZ, solubility, and AGGRESCAN."""
    # Janin (1979), Wimley-White (1996), Chothia (1984) matching openvax/pepdata, Grantham (1974)
    h_w = peptide_properties("W", groups=["hydrophobicity"])
    assert h_w["janin_index"] == pytest.approx(0.3)
    assert h_w["wimley_white_interface"] == pytest.approx(-1.85)
    assert h_w["wimley_white_octanol"] == pytest.approx(-2.09)
    assert h_w["mean_residue_volume"] == pytest.approx(237.6)
    assert h_w["grantham_polarity"] == pytest.approx(5.4)
    assert peptide_properties("G", include=["mean_residue_volume"])["mean_residue_volume"] == pytest.approx(66.4)

    # Eisenberg (1982) hydrophobic moment distinguishes amphipathic alpha-helix vs beta-strand
    alpha_pep = peptide_properties("LKKLLKLLKKLLKL", include=["hydrophobic_moment_alpha", "hydrophobic_moment_beta"])
    beta_pep = peptide_properties("VSVSVSVSVSVS", include=["hydrophobic_moment_alpha", "hydrophobic_moment_beta"])
    assert alpha_pep["hydrophobic_moment_alpha"] > alpha_pep["hydrophobic_moment_beta"]
    assert beta_pep["hydrophobic_moment_beta"] > beta_pep["hydrophobic_moment_alpha"]

    # Chou-Fasman (1978) matching openvax/pepdata, steric pairs, Pro-Pro bonds
    assert peptide_properties("K", include=["alpha_helix_propensity"])["alpha_helix_propensity"] == pytest.approx(1.14)
    agg = peptide_properties("VVITRPPPRRR", groups=["aggregation"])
    assert agg["max_beta_branched_run"] == 4
    assert agg["beta_branched_pair_count"] == 3
    assert agg["sterically_hindered_pair_count"] == 6  # VV, VI, IT, TR, RR, RR
    assert agg["proline_pair_count"] == 2
    assert agg["max_arginine_run"] == 3
    assert peptide_properties("VSVSVS", include=["max_alternating_hp_run"])["max_alternating_hp_run"] == 6

    # WALTZ 6-mer PSSM separates canonical amyloid hexapeptide STVIIE from Pro-rich negative control
    w_pos = peptide_properties("STVIIE", include=["max_6mer_waltz_score", "amyloid_apr_count"])
    w_neg = peptide_properties("PPKDPG", include=["max_6mer_waltz_score", "amyloid_apr_count"])
    assert w_pos["max_6mer_waltz_score"] > 3.1
    assert w_pos["amyloid_apr_count"] == 1
    assert w_neg["max_6mer_waltz_score"] < -5.0
    assert w_neg["amyloid_apr_count"] == 0
    assert peptide_properties("STVII", include=["max_6mer_waltz_score", "amyloid_apr_count"]) == {
        "max_6mer_waltz_score": 0.0,
        "amyloid_apr_count": 0,
    }

    # Open intrinsic solubility profile & gatekeeper effect
    sol_charged = peptide_properties("DKRDKRDKRD", include=["intrinsic_solubility_score", "min_7mer_intrinsic_solubility"])
    sol_hydro = peptide_properties("IIIIIIIIII", include=["intrinsic_solubility_score", "min_7mer_intrinsic_solubility"])
    assert sol_charged["intrinsic_solubility_score"] > 1.0
    assert sol_hydro["intrinsic_solubility_score"] < -1.0
    # Same-sign gatekeepers (K...K) give higher gatekeeper solubility boost than opposite-sign (K...D)
    assert (
        peptide_properties("KVVVVVVVK", include=["intrinsic_solubility_score"])["intrinsic_solubility_score"]
        > peptide_properties("KVVVVVVVD", include=["intrinsic_solubility_score"])["intrinsic_solubility_score"]
    )

    # AGGRESCAN a4v hotspot broken by Proline insertion
    assert peptide_properties("IIIIIIIII", include=["aggrescan_hotspot_count"])["aggrescan_hotspot_count"] == 1
    assert peptide_properties("IIIIPIIII", include=["aggrescan_hotspot_count"])["aggrescan_hotspot_count"] == 0


def test_spps_chemistry_and_robinson_deamidation_stability():
    """#996: SPPS terminal/DKP/aspartimide flags and exact Robinson & Robinson (2001/2004) t50."""
    # C-terminal His (#174), DKP motifs, N-terminal decomposition
    assert peptide_properties("AAAAAH", include=["c_terminal_histidine", "internal_histidine_count"]) == {
        "c_terminal_histidine": True,
        "internal_histidine_count": 0,
    }
    assert peptide_properties("HAAAAH", include=["histidine_count", "internal_histidine_count"]) == {
        "histidine_count": 2,
        "internal_histidine_count": 1,
    }
    for dkp_seq in ("AAAAP", "AAAPA", "AAAGG"):
        assert peptide_properties(dkp_seq, include=["dkp_prone_cterm"])["dkp_prone_cterm"] is True
    assert peptide_properties("AAAAA", include=["dkp_prone_cterm"])["dkp_prone_cterm"] is False

    # Position-weighted Mergler aspartimide cycle exposure (C-proximal > N-proximal)
    c_prox = peptide_properties("AAAAAAAADG", include=["asp_gly_count", "aspartimide_motif_count", "aspartimide_cycle_exposure"])
    n_prox = peptide_properties("DGAAAAAAAA", include=["asp_gly_count", "aspartimide_motif_count", "aspartimide_cycle_exposure"])
    assert c_prox["asp_gly_count"] == 1 and c_prox["aspartimide_motif_count"] == 1
    assert c_prox["aspartimide_cycle_exposure"] == pytest.approx(8.0)
    assert n_prox["aspartimide_cycle_exposure"] == pytest.approx(0.0)

    # Trp-Arg co-occurrence and pseudoproline sites (excludes P-[ST])
    spps = peptide_properties("WRAAAPSAST", include=["trp_arg_cooccurrence", "pseudoproline_site_count"])
    assert spps["trp_arg_cooccurrence"] is True
    assert spps["pseudoproline_site_count"] == 2  # A-S and S-T (P-S excluded)

    # Exact Robinson & Robinson (Molecular Clocks 2004, Tables 6-2 & 6-3) pentapeptide half-lives
    assert peptide_properties("GSNGG", include=["min_asn_deamidation_t50_days"])["min_asn_deamidation_t50_days"] == pytest.approx(0.96)
    assert peptide_properties("GGNGG", include=["min_asn_deamidation_t50_days"])["min_asn_deamidation_t50_days"] == pytest.approx(1.03)
    assert peptide_properties("GANGG", include=["min_asn_deamidation_t50_days"])["min_asn_deamidation_t50_days"] == pytest.approx(1.05)
    assert peptide_properties("GWNGG", include=["min_asn_deamidation_t50_days"])["min_asn_deamidation_t50_days"] == pytest.approx(1.75)
    assert peptide_properties("GSNHG", include=["min_asn_deamidation_t50_days"])["min_asn_deamidation_t50_days"] == pytest.approx(9.0)
    assert peptide_properties("GPNIG", include=["min_asn_deamidation_t50_days"])["min_asn_deamidation_t50_days"] == pytest.approx(455.0)
    assert peptide_properties("GGNPG", include=["min_asn_deamidation_t50_days"])["min_asn_deamidation_t50_days"] == pytest.approx(7170.0)
    assert peptide_properties("GGQGG", include=["min_gln_deamidation_t50_days"])["min_gln_deamidation_t50_days"] == pytest.approx(650.0)
    assert peptide_properties("GSNGGGSNHG", include=["fast_deamidation_sites"])["fast_deamidation_sites"] == 2
    assert peptide_properties("GPNIGGGNPG", include=["fast_deamidation_sites"])["fast_deamidation_sites"] == 0
    assert peptide_properties("AAAAPP", include=["c_terminal_pro_pro"])["c_terminal_pro_pro"] is True
    assert peptide_properties("AAAAPA", include=["c_terminal_pro_pro"])["c_terminal_pro_pro"] is False
    # C-terminal Asn cannot form cyclic succinimide -> inf half-life, 0 hazard
    c_asn = peptide_properties("AAAAAN", include=["min_deamidation_half_life_days", "deamidation_hazard_sum"])
    assert math.isinf(c_asn["min_deamidation_half_life_days"])
    assert c_asn["deamidation_hazard_sum"] == pytest.approx(0.0)
    # First-order hazard sum across multiple sites
    multi = peptide_properties("GSNGGGQGG", include=["min_deamidation_half_life_days", "deamidation_hazard_sum"])
    assert multi["min_deamidation_half_life_days"] == pytest.approx(0.96)
    assert multi["deamidation_hazard_sum"] == pytest.approx(math.log(2.0) / 0.96 + math.log(2.0) / 650.0, abs=1e-12)

    # Vicinal cysteines (CC + CXC), odd cysteine flag, and DPP4 X-[PA] motif
    stab = peptide_properties("APCCACMW", groups=["stability"])
    assert stab["dpp4_nterm_motif"] is True
    assert stab["odd_cysteine_count"] is True
    assert stab["vicinal_cysteine_count"] == 2  # CC and CAC
    assert stab["methionine_count"] == 1
    assert stab["tryptophan_count"] == 1
    assert stab["oxidation_prone_count"] == 5  # 1 M + 3 C + 1 W + 0 H


def test_immunogenicity_calis_matches_mhctools_and_calibrated_models_and_dsl():
    """#996: Calis matches mhctools.calis; calibrated models separate controls; DSL resolves all names."""
    from mhctools import calis as mhctools_calis
    from topiary import parse, wt
    from topiary.property_tables import CALIS_IMMUNOSCALE, CALIS_IMMUNOWEIGHT

    assert CALIS_IMMUNOSCALE == mhctools_calis.IMMUNOSCALE
    assert list(CALIS_IMMUNOWEIGHT) == list(mhctools_calis.IMMUNOWEIGHT)

    for seq in ("SIINFEKL", "GILGFVFTL", "ELAGIGILTV", "YMLDLQPETTD", "ACDEFGHIKLMNPQR"):
        got = peptide_properties(seq, include=["calis_immunogenicity_score"])["calis_immunogenicity_score"]
        expected = mhctools_calis.immunogenicity_score(seq)
        assert round(got, 5) == pytest.approx(expected, abs=1e-9), seq

    # Non-standard or <3-mer returns NaN for Calis; non-MHC-I lengths return NaN for tcr_*
    assert math.isnan(peptide_properties("SIINXEKL", include=["calis_immunogenicity_score"])["calis_immunogenicity_score"])
    assert math.isnan(peptide_properties("AA", include=["calis_immunogenicity_score"])["calis_immunogenicity_score"])
    assert math.isnan(peptide_properties("AAAAAAA", include=["tcr_bulky_count"])["tcr_bulky_count"])

    # Calibrated sequence-intrinsic probability models produce valid probabilities & expected directionality
    pred_amyloid = peptide_properties("STVIIEII", groups=["predicted"])
    pred_polar = peptide_properties("PKDKPRDE", groups=["predicted"])
    for d in (pred_amyloid, pred_polar):
        for k, v in d.items():
            assert 0.0 <= v <= 1.0, (k, v)
    assert pred_amyloid["solution_aggregation_prob"] > 0.7
    assert pred_polar["solution_aggregation_prob"] < 0.2
    assert math.isnan(peptide_properties("", include=["on_resin_aggregation_prob"])["on_resin_aggregation_prob"])
    assert math.isnan(peptide_properties("", include=["ambient_batch_failure_prob"])["ambient_batch_failure_prob"])

    # Calibrated v0.5.0 pepsynth source-assay models separate canonical hard vs easy peptides
    hard_batch = peptide_properties("VVVVIIIILLLLFFF", include=["ambient_batch_failure_prob"])["ambient_batch_failure_prob"]
    easy_batch = peptide_properties("KDKESRTKDKESRTK", include=["ambient_batch_failure_prob"])["ambient_batch_failure_prob"]
    assert hard_batch > easy_batch + 0.3

    hard_jpt = peptide_properties("CNGVVVVLLLLFFFPP", include=["jpt_spot_unrecovered_prob"])["jpt_spot_unrecovered_prob"]
    easy_jpt = peptide_properties("AKDESRTKAKDESRTK", include=["jpt_spot_unrecovered_prob"])["jpt_spot_unrecovered_prob"]
    assert hard_jpt > easy_jpt + 0.4

    hard_crg = peptide_properties("AMMMMWWWCCCMMMK", include=["crg_filtered_absence_prob"])["crg_filtered_absence_prob"]
    easy_crg = peptide_properties("AKDESRTKAKDESRK", include=["crg_filtered_absence_prob"])["crg_filtered_absence_prob"]
    assert hard_crg > easy_crg + 0.5

    # Retired gmp_purity_risk_prob label must fail loudly and never alias crg_filtered_absence_prob (pepsynth#7)
    import topiary.properties as props_mod

    assert not hasattr(props_mod, "GmpPurityRiskProb")
    assert hasattr(props_mod, "CrgFilteredAbsenceProb")
    assert "gmp_purity_risk_prob" not in props_mod.available_properties()
    assert "crg_filtered_absence_prob" in props_mod.available_properties()
    with pytest.raises(ValueError, match="Unknown properties"):
        peptide_properties("SIINFEKL", include=["gmp_purity_risk_prob"])

    hard_aq = peptide_properties("CLLLFWVVVLLLFWK", include=["aqueous_21d_degradation_prob"])["aqueous_21d_degradation_prob"]
    easy_aq = peptide_properties("AKDESRTKAK", include=["aqueous_21d_degradation_prob"])["aqueous_21d_degradation_prob"]
    assert hard_aq > easy_aq + 0.3

    # Regression test for #1006: verify all 18 canonical Asn and Gln column means & SEMs
    from topiary.property_tables import ROBINSON_ASN_MATRIX, ROBINSON_GLN_MATRIX

    canon_idx = [i for i, aa in enumerate(AMINO_ACIDS) if aa not in ("N", "Q")]
    asn_cols_order = "GHSADTKCMEFRYWLIVP"
    # Verify exact Robinson Table 6-2 column means & SEMs (18 canonical N-flanks)
    expected_asn_means = {
        "G": 1.19, "H": 10.3, "S": 15.9, "A": 25.0, "D": 32.5, "T": 46.3,
        "C": 53.2, "K": 58.4, "M": 60.9, "E": 63.3, "R": 65.0, "F": 68.8,
        "Y": 81.1, "W": 98.0, "L": 126.0, "V": 251.0, "I": 315.0, "P": 8061.67,
    }
    for col_aa in asn_cols_order:
        j = AMINO_ACIDS.index(col_aa)
        col_vals = ROBINSON_ASN_MATRIX[canon_idx, j]
        exp_mean = expected_asn_means[col_aa]
        assert abs(float(col_vals.mean()) - exp_mean) <= max(0.3, 0.02 * exp_mean), col_aa
    # Column P published SEM is 600 days (exact across 18 canonical N-flanks: ~614 d)
    p_vals = ROBINSON_ASN_MATRIX[canon_idx, AMINO_ACIDS.index("P")]
    assert abs(float(p_vals.std(ddof=1) / math.sqrt(len(p_vals))) - 600.0) <= 30.0

    expected_gln_means = {
        "G": 690.0, "C": 1700.0, "M": 4600.0, "T": 4900.0, "S": 5300.0, "A": 5700.0,
        "H": 5400.0, "K": 5400.0, "L": 6000.0, "I": 6000.0, "V": 6400.0, "R": 5900.0,
        "E": 7000.0, "D": 7300.0, "F": 7700.0, "P": 9400.0, "Y": 11200.0, "W": 14300.0,
    }
    for col_aa, exp_mean in expected_gln_means.items():
        j = AMINO_ACIDS.index(col_aa)
        col_vals = ROBINSON_GLN_MATRIX[canon_idx, j]
        assert abs(float(col_vals.mean()) - exp_mean) <= max(30.0, 0.02 * exp_mean), col_aa

    # DSL parser & wt scope resolve new properties including case-insensitive aa_fraction_A
    df = pd.DataFrame({
        "source_sequence_name": ["s1"],
        "peptide": ["GSNGG"],
        "wt_peptide": ["AAAAH"],
        "peptide_offset": [0],
        "allele": ["HLA-A*02:01"],
    })
    assert parse("min_asn_deamidation_t50_days").evaluate(df) == pytest.approx(0.96)
    assert parse("aa_fraction_A").evaluate(df) == pytest.approx(0.0)
    assert parse("aa_fraction_a").evaluate(df) == pytest.approx(0.0)
    assert parse("wt.c_terminal_histidine").evaluate(df) == pytest.approx(1.0)
    assert wt.aa_fraction_A.evaluate(df) == pytest.approx(0.8)
    assert parse("length + 10 * on_resin_aggregation_prob").evaluate(df) == pytest.approx(
        5.0 + 10.0 * peptide_properties("GSNGG", include=["on_resin_aggregation_prob"])["on_resin_aggregation_prob"]
    )

