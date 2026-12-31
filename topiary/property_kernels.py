"""Scalar and Parakeet-accelerated single-pass kernels for :mod:`topiary.properties`.

Computes the complete single-peptide property catalog (157 descriptors across
core composition, electrochemistry, hydrophobicity/burial, aggregation,
SPPS chemistry, chemical stability, MHC-I immunogenicity, and calibrated
sequence-intrinsic probability models) in a single pass per peptide.

For large batches (``len(unique_peptides) >= PARAKEET_PROPERTIES_THRESHOLD``
or explicit ``backend="parakeet"``), peptides are packed once via PyArrow into
a zero-copy ``parakeet.RaggedArray[uint8]`` and evaluated in parallel across
CPU threads using a single fused ``@par.jit`` kernel backed by
``parakeet.Alphabet``. Non-ASCII strings and characters outside
:data:`topiary.amino_acids.ENCODED_AMINO_ACIDS` transparently fall back to the
exact Python scalar path so both backends agree within ``1e-12`` across all
inputs.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
import math
from typing import Any, Literal

import numpy as np

from .amino_acids import (
    AMINO_ACID_INDEX,
    AMINO_ACIDS,
    ENCODED_AMINO_ACIDS,
    UNKNOWN_AMINO_ACID_INDEX,
)
from .property_tables import (
    AGGRESCAN_A3V_LUT,
    AGGRESCAN_HOTSPOT_THRESHOLD,
    AGGRESCAN_MIN_HOTSPOT_LEN,
    ASCII_TO_CODE_LUT,
    ASPARTIMIDE_XAA_LUT,
    BOMAN_LUT,
    CALIS_SCALE_LUT,
    CALIS_WEIGHT_LUT,
    CF_ALPHA_LUT,
    CF_BETA_LUT,
    CF_TURN_LUT,
    CHOTHIA_VOLUME_LUT,
    DIWV_LUT,
    EISENBERG_LUT,
    GATEKEEPER_CHARGE_LUT,
    GATEKEEPER_GAUSS_WEIGHTS,
    GRANTHAM_POLARITY_LUT,
    GUO_HPLC_LUT,
    HOPP_WOODS_LUT,
    HP_HYDROPHOBIC_LUT,
    INTRINSIC_SOLUBILITY_LUT,
    JANIN_LUT,
    KD_LUT,
    LEGACY_CHARGE_LUT,
    LUT_SIZE,
    PKA_C_TERM,
    PKA_N_TERM,
    RESIDUE_MASS_LUT,
    ROBINSON_ASN_LUT,
    ROBINSON_GLN_LUT,
    WALTZ_APR_THRESHOLD,
    WALTZ_PSSM_LUT,
    WATER_MASS_DA,
    WW_INTERFACE_LUT,
    WW_OCTANOL_LUT,
    load_property_models,
)
from .self_kernels import parakeet_available

PropertiesBackend = Literal["auto", "parakeet", "numpy"]

# Below this unique-peptide count on a cold JIT compile, single-pass Python
# avoids the one-time Parakeet compile cost; once the kernel is compiled and
# warm, batches >= PARAKEET_WARM_THRESHOLD use the fused multi-threaded kernel.
PARAKEET_PROPERTIES_THRESHOLD = 2048
PARAKEET_WARM_THRESHOLD = 256

# Canonical integer indices into ENCODED_AMINO_ACIDS (A..Y = 0..19, U = 24)
_A = AMINO_ACID_INDEX["A"]
_C = AMINO_ACID_INDEX["C"]
_D = AMINO_ACID_INDEX["D"]
_E = AMINO_ACID_INDEX["E"]
_F = AMINO_ACID_INDEX["F"]
_G = AMINO_ACID_INDEX["G"]
_H = AMINO_ACID_INDEX["H"]
_I = AMINO_ACID_INDEX["I"]
_K = AMINO_ACID_INDEX["K"]
_L = AMINO_ACID_INDEX["L"]
_M = AMINO_ACID_INDEX["M"]
_N = AMINO_ACID_INDEX["N"]
_P = AMINO_ACID_INDEX["P"]
_Q = AMINO_ACID_INDEX["Q"]
_R = AMINO_ACID_INDEX["R"]
_S = AMINO_ACID_INDEX["S"]
_T = AMINO_ACID_INDEX["T"]
_V = AMINO_ACID_INDEX["V"]
_W = AMINO_ACID_INDEX["W"]
_Y = AMINO_ACID_INDEX["Y"]
_U = AMINO_ACID_INDEX["U"]

_LN2 = math.log(2.0)
_RAD_100 = math.radians(100.0)
_RAD_160 = math.radians(160.0)

# Section bitmask flags — gate optional heavy computations when not requested.
SEC_CORE = 1 << 0
SEC_CHARGE_PI = 1 << 1
SEC_KAPPA = 1 << 2
SEC_HYDRO_EXT = 1 << 3
SEC_MOMENT = 1 << 4
SEC_AGG = 1 << 5
SEC_WALTZ = 1 << 6
SEC_SOLUBILITY = 1 << 7
SEC_SPPS = 1 << 8
SEC_DEAM = 1 << 9
SEC_IMMUNO = 1 << 10
SEC_PREDICTED = 1 << 11

SEC_ALL = (1 << 12) - 1

# Valid named property groups
VALID_PROPERTY_GROUPS = frozenset({
    "core",
    "composition",
    "charge",
    "hydrophobicity",
    "aggregation",
    "spps_chemistry",
    "manufacturability",
    "stability",
    "immunogenicity",
    "predicted",
})

# Canonical property schema: (name, kind, groups, section_mask)
# Ordering keeps legacy properties first within each group while preserving
# deterministic column order for add_peptide_properties(df).
_RAW_SCHEMA: tuple[tuple[str, str, frozenset[str], int], ...] = (
    # --- Legacy / Core biophysical & composition ---
    ("charge", "float", frozenset({"core", "charge", "manufacturability", "immunogenicity"}), SEC_CORE),
    ("hydrophobicity", "float", frozenset({"core", "hydrophobicity", "manufacturability", "immunogenicity"}), SEC_CORE),
    ("aromaticity", "int", frozenset({"core", "manufacturability", "immunogenicity"}), SEC_CORE),
    ("molecular_weight", "float", frozenset({"core", "manufacturability", "immunogenicity"}), SEC_CORE),
    ("length", "int", frozenset({"core"}), SEC_CORE),
    ("extinction_coeff_reduced", "float", frozenset({"core"}), SEC_CORE),
    ("extinction_coeff_oxidized", "float", frozenset({"core"}), SEC_CORE),
    ("shannon_entropy", "float", frozenset({"core"}), SEC_CORE),
    ("unique_aa_count", "int", frozenset({"core"}), SEC_CORE),
    ("max_homopolymer_run", "int", frozenset({"core"}), SEC_CORE),
    ("aliphatic_index", "float", frozenset({"core"}), SEC_CORE),
    ("aromatic_fraction", "float", frozenset({"core"}), SEC_CORE),
    ("hydrophobic_fraction", "float", frozenset({"core"}), SEC_CORE),
    ("polar_uncharged_fraction", "float", frozenset({"core"}), SEC_CORE),
    ("positive_fraction", "float", frozenset({"core"}), SEC_CORE),
    ("negative_fraction", "float", frozenset({"core"}), SEC_CORE),
    ("charged_fraction", "float", frozenset({"core"}), SEC_CORE),
    ("proline_fraction", "float", frozenset({"core"}), SEC_CORE),
    ("glycine_fraction", "float", frozenset({"core"}), SEC_CORE),
    ("proline_glycine_fraction", "float", frozenset({"core"}), SEC_CORE),
    ("beta_branched_fraction", "float", frozenset({"core"}), SEC_CORE),
    ("tiny_fraction", "float", frozenset({"core"}), SEC_CORE),
    ("bulky_fraction", "float", frozenset({"core"}), SEC_CORE),
    # --- 20-element amino acid composition vector ---
    *(
        (f"aa_fraction_{aa}", "float", frozenset({"composition"}), SEC_CORE)
        for aa in AMINO_ACIDS
    ),
    # --- Electrochemistry, pI & charge patterning ---
    ("net_charge_ph7", "float", frozenset({"charge"}), SEC_CHARGE_PI),
    ("net_charge_ph74", "float", frozenset({"charge"}), SEC_CHARGE_PI),
    ("net_charge_ph55", "float", frozenset({"charge"}), SEC_CHARGE_PI),
    ("net_charge_ph85", "float", frozenset({"charge"}), SEC_CHARGE_PI),
    ("net_charge_per_residue", "float", frozenset({"charge"}), SEC_CHARGE_PI),
    ("abs_net_charge_per_residue", "float", frozenset({"charge"}), SEC_CHARGE_PI),
    ("isoelectric_point", "float", frozenset({"charge"}), SEC_CHARGE_PI),
    ("distance_from_neutral_pi", "float", frozenset({"charge"}), SEC_CHARGE_PI),
    ("charge_patterning_kappa", "float", frozenset({"charge"}), SEC_KAPPA),
    ("max_uncharged_run", "int", frozenset({"charge"}), SEC_CHARGE_PI),
    ("boman_index", "float", frozenset({"charge"}), SEC_CHARGE_PI),
    # --- Hydrophobicity, burial, amphipathicity & windows ---
    ("max_7mer_hydrophobicity", "float", frozenset({"hydrophobicity", "manufacturability"}), SEC_HYDRO_EXT),
    ("cterm_7mer_hydrophobicity", "float", frozenset({"hydrophobicity", "manufacturability"}), SEC_HYDRO_EXT),
    ("max_5mer_hydrophobicity", "float", frozenset({"hydrophobicity"}), SEC_HYDRO_EXT),
    ("min_7mer_hydrophobicity", "float", frozenset({"hydrophobicity"}), SEC_HYDRO_EXT),
    ("nterm_7mer_hydrophobicity", "float", frozenset({"hydrophobicity"}), SEC_HYDRO_EXT),
    ("cterm_5mer_hydrophobicity", "float", frozenset({"hydrophobicity"}), SEC_HYDRO_EXT),
    ("cterm_10mer_hydrophobicity", "float", frozenset({"hydrophobicity"}), SEC_HYDRO_EXT),
    ("cterm_15mer_hydrophobicity", "float", frozenset({"hydrophobicity"}), SEC_HYDRO_EXT),
    ("janin_index", "float", frozenset({"hydrophobicity"}), SEC_HYDRO_EXT),
    ("janin_sum", "float", frozenset({"hydrophobicity"}), SEC_HYDRO_EXT),
    ("cterm_15mer_janin", "float", frozenset({"hydrophobicity"}), SEC_HYDRO_EXT),
    ("hopp_woods_mean", "float", frozenset({"hydrophobicity"}), SEC_HYDRO_EXT),
    ("max_6mer_hopp_woods", "float", frozenset({"hydrophobicity"}), SEC_HYDRO_EXT),
    ("wimley_white_interface", "float", frozenset({"hydrophobicity"}), SEC_HYDRO_EXT),
    ("wimley_white_octanol", "float", frozenset({"hydrophobicity"}), SEC_HYDRO_EXT),
    ("eisenberg_hydrophobicity", "float", frozenset({"hydrophobicity"}), SEC_HYDRO_EXT),
    ("hydrophobic_moment_alpha", "float", frozenset({"hydrophobicity"}), SEC_MOMENT),
    ("hydrophobic_moment_beta", "float", frozenset({"hydrophobicity"}), SEC_MOMENT),
    ("hplc_retention_index", "float", frozenset({"hydrophobicity"}), SEC_HYDRO_EXT),
    ("mean_residue_volume", "float", frozenset({"hydrophobicity"}), SEC_HYDRO_EXT),
    ("grantham_polarity", "float", frozenset({"hydrophobicity"}), SEC_HYDRO_EXT),
    # --- Secondary structure, steric hindrance & aggregation ---
    ("alpha_helix_propensity", "float", frozenset({"aggregation"}), SEC_AGG),
    ("beta_sheet_propensity", "float", frozenset({"aggregation"}), SEC_AGG),
    ("beta_turn_propensity", "float", frozenset({"aggregation"}), SEC_AGG),
    ("max_7mer_beta_sheet_propensity", "float", frozenset({"aggregation"}), SEC_AGG),
    ("cterm_15mer_beta_sheet_propensity", "float", frozenset({"aggregation"}), SEC_AGG),
    ("max_alternating_hp_run", "int", frozenset({"aggregation"}), SEC_AGG),
    ("max_beta_branched_run", "int", frozenset({"aggregation"}), SEC_AGG),
    ("beta_branched_pair_count", "int", frozenset({"aggregation"}), SEC_AGG),
    ("sterically_hindered_pair_count", "int", frozenset({"aggregation"}), SEC_AGG),
    ("proline_pair_count", "int", frozenset({"aggregation"}), SEC_AGG),
    ("max_arginine_run", "int", frozenset({"aggregation"}), SEC_AGG),
    ("max_6mer_waltz_score", "float", frozenset({"aggregation"}), SEC_WALTZ),
    ("amyloid_apr_count", "int", frozenset({"aggregation"}), SEC_WALTZ),
    ("intrinsic_solubility_score", "float", frozenset({"aggregation"}), SEC_SOLUBILITY),
    ("min_7mer_intrinsic_solubility", "float", frozenset({"aggregation"}), SEC_SOLUBILITY),
    ("aggrescan_a3v_mean", "float", frozenset({"aggregation"}), SEC_AGG),
    ("aggrescan_max_5mer", "float", frozenset({"aggregation"}), SEC_AGG),
    ("aggrescan_max_7mer", "float", frozenset({"aggregation"}), SEC_AGG),
    ("aggrescan_a4v_mean", "float", frozenset({"aggregation"}), SEC_AGG),
    ("aggrescan_hotspot_count", "int", frozenset({"aggregation"}), SEC_AGG),
    # --- SPPS on-resin chemistry & terminal flags ---
    ("cysteine_count", "int", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("difficult_nterm", "bool", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("difficult_cterm", "bool", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("c_terminal_cysteine", "bool", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("c_terminal_proline", "bool", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("c_terminal_pro_pro", "bool", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("c_terminal_histidine", "bool", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("c_terminal_glycine", "bool", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("c_terminal_beta_branched", "bool", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("c_terminal_acidic", "bool", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("penultimate_proline", "bool", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("c_terminal_gly_gly", "bool", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("dkp_prone_cterm", "bool", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("n_terminal_asparagine", "bool", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("n_terminal_methionine", "bool", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("n_terminal_glutamine", "bool", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("n_terminal_glutamate", "bool", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("n_terminal_cysteine", "bool", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("n_terminal_tryptophan", "bool", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("n_terminal_proline", "bool", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("n_terminal_beta_branched", "bool", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("asp_gly_count", "int", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("asp_ser_count", "int", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("asp_asn_count", "int", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("asp_asp_count", "int", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("asp_ala_count", "int", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("asp_arg_count", "int", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("aspartimide_motif_count", "int", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("aspartimide_cycle_exposure", "float", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("glutarimide_motif_count", "int", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("histidine_count", "int", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("internal_cysteine_count", "int", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("internal_histidine_count", "int", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("arginine_count", "int", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("trp_arg_cooccurrence", "bool", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    ("pseudoproline_site_count", "int", frozenset({"spps_chemistry", "manufacturability"}), SEC_SPPS),
    # --- Chemical, proteolytic & storage stability ---
    ("instability_index", "float", frozenset({"stability", "manufacturability"}), SEC_SPPS),
    ("asp_pro_bonds", "int", frozenset({"stability", "manufacturability"}), SEC_SPPS),
    ("glu_pro_bonds", "int", frozenset({"stability"}), SEC_SPPS),
    ("min_asn_deamidation_t50_days", "float", frozenset({"stability"}), SEC_DEAM),
    ("min_gln_deamidation_t50_days", "float", frozenset({"stability"}), SEC_DEAM),
    ("min_deamidation_half_life_days", "float", frozenset({"stability"}), SEC_DEAM),
    ("deamidation_hazard_sum", "float", frozenset({"stability"}), SEC_DEAM),
    ("fast_deamidation_sites", "int", frozenset({"stability"}), SEC_DEAM),
    ("asn_gly_count", "int", frozenset({"stability"}), SEC_SPPS),
    ("asn_ser_count", "int", frozenset({"stability"}), SEC_SPPS),
    ("asn_thr_count", "int", frozenset({"stability"}), SEC_SPPS),
    ("asn_his_count", "int", frozenset({"stability"}), SEC_SPPS),
    ("methionine_count", "int", frozenset({"stability"}), SEC_SPPS),
    ("tryptophan_count", "int", frozenset({"stability"}), SEC_SPPS),
    ("oxidation_prone_count", "int", frozenset({"stability"}), SEC_SPPS),
    ("odd_cysteine_count", "bool", frozenset({"stability"}), SEC_SPPS),
    ("vicinal_cysteine_count", "int", frozenset({"stability"}), SEC_SPPS),
    ("dpp4_nterm_motif", "bool", frozenset({"stability"}), SEC_SPPS),
    # --- Immunogenicity & MHC-I TCR-facing descriptors ---
    ("tcr_charge", "float", frozenset({"immunogenicity"}), SEC_IMMUNO),
    ("tcr_aromaticity", "float", frozenset({"immunogenicity"}), SEC_IMMUNO),
    ("tcr_hydrophobicity", "float", frozenset({"immunogenicity"}), SEC_IMMUNO),
    ("tcr_janin_index", "float", frozenset({"immunogenicity"}), SEC_IMMUNO),
    ("tcr_wimley_white", "float", frozenset({"immunogenicity"}), SEC_IMMUNO),
    ("tcr_bulky_count", "float", frozenset({"immunogenicity"}), SEC_IMMUNO),
    ("tcr_polar_count", "float", frozenset({"immunogenicity"}), SEC_IMMUNO),
    ("calis_immunogenicity_score", "float", frozenset({"immunogenicity"}), SEC_IMMUNO),
    # --- Calibrated sequence-intrinsic probability models ---
    ("on_resin_aggregation_prob", "float", frozenset({"predicted"}), SEC_PREDICTED),
    ("solution_aggregation_prob", "float", frozenset({"predicted"}), SEC_PREDICTED),
    ("protected_insolubility_prob", "float", frozenset({"predicted"}), SEC_PREDICTED),
    ("ambient_batch_failure_prob", "float", frozenset({"predicted"}), SEC_PREDICTED),
    ("jpt_spot_unrecovered_prob", "float", frozenset({"predicted"}), SEC_PREDICTED),
    ("crg_filtered_absence_prob", "float", frozenset({"predicted"}), SEC_PREDICTED),
    ("aqueous_21d_degradation_prob", "float", frozenset({"predicted"}), SEC_PREDICTED),
)

PROPERTY_ORDER: tuple[str, ...] = tuple(item[0] for item in _RAW_SCHEMA)
PROPERTY_INDEX: dict[str, int] = {name: i for i, name in enumerate(PROPERTY_ORDER)}
PROPERTY_KINDS: dict[str, str] = {name: kind for name, kind, _, _ in _RAW_SCHEMA}
PROPERTY_GROUPS: dict[str, frozenset[str]] = {name: groups for name, _, groups, _ in _RAW_SCHEMA}
PROPERTY_SECTIONS: dict[str, int] = {name: sec for name, _, _, sec in _RAW_SCHEMA}
N_PROPERTIES: int = len(PROPERTY_ORDER)

# Integer slot constants for fast direct indexing in both Python & Parakeet
_IDX = PROPERTY_INDEX
_I_CHARGE = _IDX["charge"]
_I_HYDRO = _IDX["hydrophobicity"]
_I_AROM = _IDX["aromaticity"]
_I_MW = _IDX["molecular_weight"]
_I_LEN = _IDX["length"]
_I_EXT_RED = _IDX["extinction_coeff_reduced"]
_I_EXT_OX = _IDX["extinction_coeff_oxidized"]
_I_ENTROPY = _IDX["shannon_entropy"]
_I_UNIQUE_AA = _IDX["unique_aa_count"]
_I_HOMOPOLY = _IDX["max_homopolymer_run"]
_I_ALIPHATIC = _IDX["aliphatic_index"]
_I_AROM_FRAC = _IDX["aromatic_fraction"]
_I_HYDRO_FRAC = _IDX["hydrophobic_fraction"]
_I_POLAR_FRAC = _IDX["polar_uncharged_fraction"]
_I_POS_FRAC = _IDX["positive_fraction"]
_I_NEG_FRAC = _IDX["negative_fraction"]
_I_CHG_FRAC = _IDX["charged_fraction"]
_I_PRO_FRAC = _IDX["proline_fraction"]
_I_GLY_FRAC = _IDX["glycine_fraction"]
_I_PG_FRAC = _IDX["proline_glycine_fraction"]
_I_BB_FRAC = _IDX["beta_branched_fraction"]
_I_TINY_FRAC = _IDX["tiny_fraction"]
_I_BULKY_FRAC = _IDX["bulky_fraction"]
_I_AA_FRAC_BASE = _IDX["aa_fraction_A"]

_I_Q7 = _IDX["net_charge_ph7"]
_I_Q74 = _IDX["net_charge_ph74"]
_I_Q55 = _IDX["net_charge_ph55"]
_I_Q85 = _IDX["net_charge_ph85"]
_I_NCPR = _IDX["net_charge_per_residue"]
_I_ABS_NCPR = _IDX["abs_net_charge_per_residue"]
_I_PI = _IDX["isoelectric_point"]
_I_DIST_PI = _IDX["distance_from_neutral_pi"]
_I_KAPPA = _IDX["charge_patterning_kappa"]
_I_UNCHG_RUN = _IDX["max_uncharged_run"]
_I_BOMAN = _IDX["boman_index"]

_I_MAX7_KD = _IDX["max_7mer_hydrophobicity"]
_I_CTERM7_KD = _IDX["cterm_7mer_hydrophobicity"]
_I_MAX5_KD = _IDX["max_5mer_hydrophobicity"]
_I_MIN7_KD = _IDX["min_7mer_hydrophobicity"]
_I_NTERM7_KD = _IDX["nterm_7mer_hydrophobicity"]
_I_CTERM5_KD = _IDX["cterm_5mer_hydrophobicity"]
_I_CTERM10_KD = _IDX["cterm_10mer_hydrophobicity"]
_I_CTERM15_KD = _IDX["cterm_15mer_hydrophobicity"]
_I_JANIN = _IDX["janin_index"]
_I_JANIN_SUM = _IDX["janin_sum"]
_I_CTERM15_JANIN = _IDX["cterm_15mer_janin"]
_I_HW_MEAN = _IDX["hopp_woods_mean"]
_I_MAX6_HW = _IDX["max_6mer_hopp_woods"]
_I_WW_IF = _IDX["wimley_white_interface"]
_I_WW_OCT = _IDX["wimley_white_octanol"]
_I_EISENBERG = _IDX["eisenberg_hydrophobicity"]
_I_MU_ALPHA = _IDX["hydrophobic_moment_alpha"]
_I_MU_BETA = _IDX["hydrophobic_moment_beta"]
_I_HPLC = _IDX["hplc_retention_index"]
_I_VOLUME = _IDX["mean_residue_volume"]
_I_GRANTHAM = _IDX["grantham_polarity"]

_I_CF_ALPHA = _IDX["alpha_helix_propensity"]
_I_CF_BETA = _IDX["beta_sheet_propensity"]
_I_CF_TURN = _IDX["beta_turn_propensity"]
_I_MAX7_BETA = _IDX["max_7mer_beta_sheet_propensity"]
_I_CTERM15_BETA = _IDX["cterm_15mer_beta_sheet_propensity"]
_I_ALT_HP = _IDX["max_alternating_hp_run"]
_I_BB_RUN = _IDX["max_beta_branched_run"]
_I_BB_PAIR = _IDX["beta_branched_pair_count"]
_I_STERIC_PAIR = _IDX["sterically_hindered_pair_count"]
_I_PRO_PAIR = _IDX["proline_pair_count"]
_I_ARG_RUN = _IDX["max_arginine_run"]
_I_WALTZ_MAX6 = _IDX["max_6mer_waltz_score"]
_I_WALTZ_APRS = _IDX["amyloid_apr_count"]
_I_SOL_SCORE = _IDX["intrinsic_solubility_score"]
_I_SOL_MIN7 = _IDX["min_7mer_intrinsic_solubility"]
_I_AGG_A3V = _IDX["aggrescan_a3v_mean"]
_I_AGG_MAX5 = _IDX["aggrescan_max_5mer"]
_I_AGG_MAX7 = _IDX["aggrescan_max_7mer"]
_I_AGG_A4V = _IDX["aggrescan_a4v_mean"]
_I_AGG_HS = _IDX["aggrescan_hotspot_count"]

_I_CYS_CNT = _IDX["cysteine_count"]
_I_DIFF_N = _IDX["difficult_nterm"]
_I_DIFF_C = _IDX["difficult_cterm"]
_I_C_CYS = _IDX["c_terminal_cysteine"]
_I_C_PRO = _IDX["c_terminal_proline"]
_I_C_PRO_PRO = _IDX["c_terminal_pro_pro"]
_I_C_HIS = _IDX["c_terminal_histidine"]
_I_C_GLY = _IDX["c_terminal_glycine"]
_I_C_BB = _IDX["c_terminal_beta_branched"]
_I_C_ACID = _IDX["c_terminal_acidic"]
_I_PEN_PRO = _IDX["penultimate_proline"]
_I_C_GG = _IDX["c_terminal_gly_gly"]
_I_DKP = _IDX["dkp_prone_cterm"]
_I_N_ASN = _IDX["n_terminal_asparagine"]
_I_N_MET = _IDX["n_terminal_methionine"]
_I_N_GLN = _IDX["n_terminal_glutamine"]
_I_N_GLU = _IDX["n_terminal_glutamate"]
_I_N_CYS = _IDX["n_terminal_cysteine"]
_I_N_TRP = _IDX["n_terminal_tryptophan"]
_I_N_PRO = _IDX["n_terminal_proline"]
_I_N_BB = _IDX["n_terminal_beta_branched"]
_I_DG = _IDX["asp_gly_count"]
_I_DS = _IDX["asp_ser_count"]
_I_DN = _IDX["asp_asn_count"]
_I_DD = _IDX["asp_asp_count"]
_I_DA = _IDX["asp_ala_count"]
_I_DR = _IDX["asp_arg_count"]
_I_ASPART_CNT = _IDX["aspartimide_motif_count"]
_I_ASPART_EXP = _IDX["aspartimide_cycle_exposure"]
_I_GLUTAR_CNT = _IDX["glutarimide_motif_count"]
_I_HIS_CNT = _IDX["histidine_count"]
_I_INT_CYS = _IDX["internal_cysteine_count"]
_I_INT_HIS = _IDX["internal_histidine_count"]
_I_ARG_CNT = _IDX["arginine_count"]
_I_WR_COOC = _IDX["trp_arg_cooccurrence"]
_I_PSEUDO_PRO = _IDX["pseudoproline_site_count"]

_I_INSTAB = _IDX["instability_index"]
_I_DP = _IDX["asp_pro_bonds"]
_I_EP = _IDX["glu_pro_bonds"]
_I_MIN_ASN_T50 = _IDX["min_asn_deamidation_t50_days"]
_I_MIN_GLN_T50 = _IDX["min_gln_deamidation_t50_days"]
_I_MIN_DEAM_T50 = _IDX["min_deamidation_half_life_days"]
_I_DEAM_HAZ = _IDX["deamidation_hazard_sum"]
_I_FAST_DEAM = _IDX["fast_deamidation_sites"]
_I_NG = _IDX["asn_gly_count"]
_I_NS = _IDX["asn_ser_count"]
_I_NT = _IDX["asn_thr_count"]
_I_NH = _IDX["asn_his_count"]
_I_MET_CNT = _IDX["methionine_count"]
_I_TRP_CNT = _IDX["tryptophan_count"]
_I_OX_CNT = _IDX["oxidation_prone_count"]
_I_ODD_CYS = _IDX["odd_cysteine_count"]
_I_VIC_CYS = _IDX["vicinal_cysteine_count"]
_I_DPP4 = _IDX["dpp4_nterm_motif"]

_I_TCR_CHG = _IDX["tcr_charge"]
_I_TCR_AROM = _IDX["tcr_aromaticity"]
_I_TCR_HYDRO = _IDX["tcr_hydrophobicity"]
_I_TCR_JANIN = _IDX["tcr_janin_index"]
_I_TCR_WW = _IDX["tcr_wimley_white"]
_I_TCR_BULKY = _IDX["tcr_bulky_count"]
_I_TCR_POLAR = _IDX["tcr_polar_count"]
_I_CALIS = _IDX["calis_immunogenicity_score"]

_I_PRED_ON_RESIN = _IDX["on_resin_aggregation_prob"]
_I_PRED_SOLUTION = _IDX["solution_aggregation_prob"]
_I_PRED_PROTECTED = _IDX["protected_insolubility_prob"]
_I_PRED_AMBIENT_BATCH = _IDX["ambient_batch_failure_prob"]
_I_PRED_JPT_SPOT = _IDX["jpt_spot_unrecovered_prob"]
_I_PRED_CRG_ABSENCE = _IDX["crg_filtered_absence_prob"]
_I_PRED_AQUEOUS_21D = _IDX["aqueous_21d_degradation_prob"]

_PREDICTED_MODEL_NAMES = (
    "on_resin_aggregation_prob",
    "solution_aggregation_prob",
    "protected_insolubility_prob",
    "ambient_batch_failure_prob",
    "jpt_spot_unrecovered_prob",
    "crg_filtered_absence_prob",
    "aqueous_21d_degradation_prob",
)
_PREDICTED_OUTPUT_SLOTS = np.array(
    [
        _I_PRED_ON_RESIN,
        _I_PRED_SOLUTION,
        _I_PRED_PROTECTED,
        _I_PRED_AMBIENT_BATCH,
        _I_PRED_JPT_SPOT,
        _I_PRED_CRG_ABSENCE,
        _I_PRED_AQUEOUS_21D,
    ],
    dtype=np.int64,
)


def _pack_calibrated_models() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack the calibrated JSON logistic weights into flat read-only NumPy arrays."""
    raw_models = load_property_models()["models"]
    max_d = max(len(raw_models[name]["features"]) for name in _PREDICTED_MODEL_NAMES)
    n_models = len(_PREDICTED_MODEL_NAMES)
    feat_indices = np.zeros((n_models, max_d), dtype=np.int64)
    weights = np.zeros((n_models, max_d), dtype=np.float64)
    lengths = np.zeros(n_models, dtype=np.int64)
    intercepts = np.zeros(n_models, dtype=np.float64)
    for m, name in enumerate(_PREDICTED_MODEL_NAMES):
        spec = raw_models[name]
        feats = spec["features"]
        w = spec["weights"]
        lengths[m] = len(feats)
        intercepts[m] = float(spec["intercept"])
        for j, (feat_name, w_val) in enumerate(zip(feats, w)):
            feat_indices[m, j] = PROPERTY_INDEX[feat_name]
            weights[m, j] = float(w_val)
    for arr in (feat_indices, weights, lengths, intercepts):
        arr.flags.writeable = False
    return feat_indices, weights, lengths, intercepts


_MODEL_FEAT_IDX, _MODEL_WEIGHTS, _MODEL_LENGTHS, _MODEL_INTERCEPTS = _pack_calibrated_models()

# Precomputed Lehninger ionization fractions at standard reference pHs (5.5, 7.0, 7.4, 8.5)
def _ph_factors(ph: float) -> tuple[float, float, float, float, float, float, float, float, float]:
    return (
        1.0 / (1.0 + 10.0 ** (ph - PKA_N_TERM)),
        1.0 / (1.0 + 10.0 ** (PKA_C_TERM - ph)),
        1.0 / (1.0 + 10.0 ** (ph - 10.53)),   # K
        1.0 / (1.0 + 10.0 ** (ph - 12.48)),   # R
        1.0 / (1.0 + 10.0 ** (ph - 6.00)),    # H
        1.0 / (1.0 + 10.0 ** (3.86 - ph)),    # D
        1.0 / (1.0 + 10.0 ** (4.25 - ph)),    # E
        1.0 / (1.0 + 10.0 ** (8.33 - ph)),    # C
        1.0 / (1.0 + 10.0 ** (10.07 - ph)),   # Y
    )


_PH70 = _ph_factors(7.0)
_PH74 = _ph_factors(7.4)
_PH55 = _ph_factors(5.5)
_PH85 = _ph_factors(8.5)


def sections_for_names(names: Sequence[str]) -> int:
    """Return the section bitmask required to compute *names*."""
    mask = 0
    for name in names:
        mask |= PROPERTY_SECTIONS[name]
    if mask & SEC_PREDICTED:
        mask |= SEC_CORE | SEC_CHARGE_PI | SEC_HYDRO_EXT | SEC_AGG | SEC_WALTZ | SEC_SPPS
    return mask


# ---------------------------------------------------------------------------
# Public standalone Henderson-Hasselbalch electrochemistry helpers
# ---------------------------------------------------------------------------


def _charge_from_counts(
    n_k: int,
    n_r: int,
    n_h: int,
    n_d: int,
    n_e: int,
    n_c: int,
    n_y: int,
    ph: float,
    n_term_acetylated: bool = False,
    c_term_amidated: bool = False,
) -> float:
    q = 0.0
    if not n_term_acetylated:
        q += 1.0 / (1.0 + 10.0 ** (ph - PKA_N_TERM))
    if not c_term_amidated:
        q -= 1.0 / (1.0 + 10.0 ** (PKA_C_TERM - ph))
    if n_k:
        q += n_k / (1.0 + 10.0 ** (ph - 10.53))
    if n_r:
        q += n_r / (1.0 + 10.0 ** (ph - 12.48))
    if n_h:
        q += n_h / (1.0 + 10.0 ** (ph - 6.00))
    if n_d:
        q -= n_d / (1.0 + 10.0 ** (3.86 - ph))
    if n_e:
        q -= n_e / (1.0 + 10.0 ** (4.25 - ph))
    if n_c:
        q -= n_c / (1.0 + 10.0 ** (8.33 - ph))
    if n_y:
        q -= n_y / (1.0 + 10.0 ** (10.07 - ph))
    return q


def net_charge_at_ph(
    peptide: str,
    ph: float = 7.0,
    *,
    n_term_acetylated: bool = False,
    c_term_amidated: bool = False,
) -> float:
    """Compute exact Lehninger Henderson-Hasselbalch net charge at *ph*.

    Consolidates the standard Lehninger pKa model (N-terminus 9.69, C-terminus
    2.34, K 10.53, R 12.48, H 6.00, D 3.86, E 4.25, C 8.33, Y 10.07).

    Parameters
    ----------
    peptide : str
        Peptide amino acid sequence. An empty string returns ``0.0``.
    ph : float, default 7.0
        Solution pH.
    n_term_acetylated : bool, default False
        If True, omit the free N-terminal alpha-amino group (Ac-capped peptide).
    c_term_amidated : bool, default False
        If True, omit the free C-terminal alpha-carboxyl group (NH2-amidated).

    Returns
    -------
    float
        Estimated net electrical charge at *ph*.
    """
    if not isinstance(peptide, str):
        raise TypeError(f"peptide must be a str, got {type(peptide).__name__}.")
    if isinstance(ph, bool) or not isinstance(ph, (int, float)) or not math.isfinite(ph):
        raise ValueError(f"ph must be a finite number, got {ph!r}.")
    if not peptide:
        return 0.0
    up = peptide.upper()
    return _charge_from_counts(
        up.count("K"),
        up.count("R"),
        up.count("H"),
        up.count("D"),
        up.count("E"),
        up.count("C"),
        up.count("Y"),
        float(ph),
        n_term_acetylated=n_term_acetylated,
        c_term_amidated=c_term_amidated,
    )


def isoelectric_point(
    peptide: str,
    *,
    n_term_acetylated: bool = False,
    c_term_amidated: bool = False,
) -> float:
    """Compute exact Lehninger Henderson-Hasselbalch isoelectric point (pI).

    Uses 40-step bisection in ``[0.0, 14.0]`` (precision ``< 2e-11`` pH units).

    Parameters
    ----------
    peptide : str
        Peptide amino acid sequence. An empty string returns ``7.0``.
    n_term_acetylated : bool, default False
        If True, omit the free N-terminal alpha-amino group.
    c_term_amidated : bool, default False
        If True, omit the free C-terminal alpha-carboxyl group.

    Returns
    -------
    float
        Isoelectric point (pH at which net charge is zero) in ``[0.0, 14.0]``.
    """
    if not isinstance(peptide, str):
        raise TypeError(f"peptide must be a str, got {type(peptide).__name__}.")
    if not peptide:
        return 7.0
    up = peptide.upper()
    n_k = up.count("K")
    n_r = up.count("R")
    n_h = up.count("H")
    n_d = up.count("D")
    n_e = up.count("E")
    n_c = up.count("C")
    n_y = up.count("Y")
    lo = 0.0
    hi = 14.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if (
            _charge_from_counts(
                n_k, n_r, n_h, n_d, n_e, n_c, n_y, mid,
                n_term_acetylated=n_term_acetylated,
                c_term_amidated=c_term_amidated,
            )
            > 0.0
        ):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# Pure-Python single-pass scalar kernel (exact reference & tiny-batch engine)
# ---------------------------------------------------------------------------


def _empty_values_array() -> np.ndarray:
    """Canonical float64 property vector for an empty peptide ``""``."""
    vals = np.zeros(N_PROPERTIES, dtype=np.float64)
    vals[_I_PI] = 7.0
    vals[_I_MIN_ASN_T50] = math.inf
    vals[_I_MIN_GLN_T50] = math.inf
    vals[_I_MIN_DEAM_T50] = math.inf
    vals[_I_TCR_CHG] = math.nan
    vals[_I_TCR_AROM] = math.nan
    vals[_I_TCR_HYDRO] = math.nan
    vals[_I_TCR_JANIN] = math.nan
    vals[_I_TCR_WW] = math.nan
    vals[_I_TCR_BULKY] = math.nan
    vals[_I_TCR_POLAR] = math.nan
    vals[_I_CALIS] = math.nan
    vals[_I_PRED_ON_RESIN] = math.nan
    vals[_I_PRED_SOLUTION] = math.nan
    vals[_I_PRED_PROTECTED] = math.nan
    vals[_I_PRED_AMBIENT_BATCH] = math.nan
    vals[_I_PRED_JPT_SPOT] = math.nan
    vals[_I_PRED_CRG_ABSENCE] = math.nan
    vals[_I_PRED_AQUEOUS_21D] = math.nan
    vals.flags.writeable = False
    return vals


EMPTY_PROPERTY_VALUES = _empty_values_array()


def _kappa_delta_block(
    a_len: int,
    a_type: int,
    b_len: int,
    b_type: int,
    c_type: int,
    n: int,
    g: int,
    sigma_global: float,
) -> float:
    nb = n - g + 1
    ab = a_len + b_len
    inv_g = 1.0 / float(g)
    total = 0.0
    for pos in range(nb):
        end = pos + g
        ov_a = (end if end < a_len else a_len) - pos
        if ov_a < 0:
            ov_a = 0
        b_lo = pos if pos > a_len else a_len
        b_hi = end if end < ab else ab
        ov_b = b_hi - b_lo
        if ov_b < 0:
            ov_b = 0
        ov_c = g - ov_a - ov_b
        bp = (ov_a if a_type == 1 else 0) + (ov_b if b_type == 1 else 0) + (ov_c if c_type == 1 else 0)
        bn = (ov_a if a_type == -1 else 0) + (ov_b if b_type == -1 else 0) + (ov_c if c_type == -1 else 0)
        f_sub = (bp + bn) * inv_g
        if f_sub > 0.0:
            diff = (bp - bn) * inv_g
            sigma_b = (diff * diff) / f_sub
        else:
            sigma_b = 0.0
        d = sigma_b - sigma_global
        total += d * d
    return total / float(nb)


def _compute_kappa_py(codes: list[int], n: int, n_pos: int, n_neg: int) -> float:
    if n < 5 or n_pos == 0 or n_neg == 0:
        return 0.0
    inv_n = 1.0 / float(n)
    f_pos = n_pos * inv_n
    f_neg = n_neg * inv_n
    fcr = f_pos + f_neg
    sigma_global = ((f_pos - f_neg) * (f_pos - f_neg)) / fcr
    n_neu = n - n_pos - n_neg

    kappa_sum = 0.0
    n_blobs_used = 0
    for g in (5, 6):
        if n < g:
            continue
        inv_g = 1.0 / float(g)
        bp = 0
        bn = 0
        for k in range(g):
            c = codes[k]
            if c == _K or c == _R:
                bp += 1
            elif c == _D or c == _E:
                bn += 1
        f_sub = (bp + bn) * inv_g
        sigma_b = (((bp - bn) * inv_g) ** 2) / f_sub if f_sub > 0.0 else 0.0
        obs_sum = (sigma_b - sigma_global) ** 2
        for k in range(g, n):
            c_in = codes[k]
            if c_in == _K or c_in == _R:
                bp += 1
            elif c_in == _D or c_in == _E:
                bn += 1
            c_out = codes[k - g]
            if c_out == _K or c_out == _R:
                bp -= 1
            elif c_out == _D or c_out == _E:
                bn -= 1
            f_sub = (bp + bn) * inv_g
            sigma_b = (((bp - bn) * inv_g) ** 2) / f_sub if f_sub > 0.0 else 0.0
            d = sigma_b - sigma_global
            obs_sum += d * d
        delta_obs = obs_sum / float(n - g + 1)

        d1 = _kappa_delta_block(n_pos, 1, n_neg, -1, 0, n, g, sigma_global)
        d2 = _kappa_delta_block(n_pos, 1, n_neu, 0, -1, n, g, sigma_global)
        d3 = _kappa_delta_block(n_neg, -1, n_pos, 1, 0, n, g, sigma_global)
        delta_max = d1 if d1 >= d2 else d2
        if d3 > delta_max:
            delta_max = d3
        if delta_max > 1e-15:
            kg = delta_obs / delta_max
            if kg > 1.0:
                kg = 1.0
        else:
            kg = 0.0
        kappa_sum += kg
        n_blobs_used += 1
    return kappa_sum / float(n_blobs_used)


def compute_properties_scalar_array(
    peptide: str,
    section_mask: int = SEC_ALL,
) -> np.ndarray:
    """Compute requested single-peptide properties into a length-``N_PROPERTIES`` float64 array.

    Parameters
    ----------
    peptide : str
        Amino-acid sequence (case-insensitive).
    section_mask : int, default SEC_ALL
        Bitmask of property sections to populate (other slots remain ``0.0``).

    Returns
    -------
    np.ndarray
        Read-write ``float64`` vector of length :data:`N_PROPERTIES`.
    """
    n = len(peptide)
    if n == 0:
        return EMPTY_PROPERTY_VALUES.copy()

    vals = np.zeros(N_PROPERTIES, dtype=np.float64)
    up = peptide.upper()
    inv_n = 1.0 / float(n)

    # Encode characters into 0..27 once; also track raw upper chars when any
    # character lies outside ENCODED_AMINO_ACIDS so entropy / unique_aa /
    # max_homopolymer remain exact even on arbitrary Unicode/punctuation strings.
    codes: list[int] = [0] * n
    counts = [0] * LUT_SIZE
    has_other = False
    kd_lut = KD_LUT
    chg_lut = LEGACY_CHARGE_LUT
    mass_lut = RESIDUE_MASS_LUT
    aa_idx = AMINO_ACID_INDEX

    kd_sum = 0.0
    chg_sum = 0.0
    mass_sum = 0.0
    mass_valid = True
    best_homo = 1
    cur_homo = 1
    prev_ch = ""

    for k, ch in enumerate(up):
        c = aa_idx.get(ch, UNKNOWN_AMINO_ACID_INDEX)
        codes[k] = c
        counts[c] += 1
        if c == UNKNOWN_AMINO_ACID_INDEX:
            has_other = True
        kd_sum += float(kd_lut[c])
        chg_sum += float(chg_lut[c])
        if mass_valid:
            m = float(mass_lut[c])
            if math.isnan(m):
                mass_valid = False
            else:
                mass_sum += m
        if k > 0:
            if ch == prev_ch:
                cur_homo += 1
                if cur_homo > best_homo:
                    best_homo = cur_homo
            else:
                cur_homo = 1
        prev_ch = ch

    # --- SEC_CORE ---
    n_a = counts[_A]
    n_c = counts[_C]
    n_d = counts[_D]
    n_e = counts[_E]
    n_f = counts[_F]
    n_g = counts[_G]
    n_h = counts[_H]
    n_i = counts[_I]
    n_k = counts[_K]
    n_l = counts[_L]
    n_m = counts[_M]
    n_n = counts[_N]
    n_p = counts[_P]
    n_q = counts[_Q]
    n_r = counts[_R]
    n_s = counts[_S]
    n_t = counts[_T]
    n_v = counts[_V]
    n_w = counts[_W]
    n_y = counts[_Y]

    vals[_I_CHARGE] = chg_sum
    vals[_I_HYDRO] = kd_sum * inv_n
    arom = n_f + n_w + n_y
    vals[_I_AROM] = float(arom)
    vals[_I_MW] = (mass_sum - WATER_MASS_DA * (n - 1)) if mass_valid else math.nan
    vals[_I_LEN] = float(n)
    vals[_I_EXT_RED] = 5500.0 * n_w + 1490.0 * n_y
    vals[_I_EXT_OX] = 5500.0 * n_w + 1490.0 * n_y + 125.0 * (n_c // 2)
    vals[_I_HOMOPOLY] = float(best_homo)

    if section_mask & SEC_CORE:
        if not has_other:
            uniq = 0
            ent = 0.0
            for c_idx in range(UNKNOWN_AMINO_ACID_INDEX):
                cnt = counts[c_idx]
                if cnt > 0:
                    uniq += 1
                    prob = cnt * inv_n
                    ent -= prob * math.log2(prob)
            vals[_I_UNIQUE_AA] = float(uniq)
            vals[_I_ENTROPY] = ent
        else:
            raw_counts: dict[str, int] = {}
            for ch in up:
                raw_counts[ch] = raw_counts.get(ch, 0) + 1
            vals[_I_UNIQUE_AA] = float(len(raw_counts))
            ent = 0.0
            for cnt in raw_counts.values():
                prob = cnt * inv_n
                ent -= prob * math.log2(prob)
            vals[_I_ENTROPY] = ent

        vals[_I_ALIPHATIC] = 100.0 * (n_a + 2.9 * n_v + 3.9 * (n_i + n_l)) * inv_n
        vals[_I_AROM_FRAC] = arom * inv_n
        vals[_I_HYDRO_FRAC] = (n_a + n_v + n_i + n_l + n_m + n_f + n_w + n_p) * inv_n
        vals[_I_POLAR_FRAC] = (n_s + n_t + n_n + n_q) * inv_n
        vals[_I_POS_FRAC] = (n_k + n_r + n_h) * inv_n
        vals[_I_NEG_FRAC] = (n_d + n_e) * inv_n
        vals[_I_CHG_FRAC] = (n_k + n_r + n_d + n_e) * inv_n
        vals[_I_PRO_FRAC] = n_p * inv_n
        vals[_I_GLY_FRAC] = n_g * inv_n
        vals[_I_PG_FRAC] = (n_p + n_g) * inv_n
        vals[_I_BB_FRAC] = (n_v + n_i + n_t) * inv_n
        vals[_I_TINY_FRAC] = (n_a + n_g + n_s + n_c) * inv_n
        vals[_I_BULKY_FRAC] = (n_f + n_w + n_y + n_r + n_k + n_h) * inv_n
        for a_idx in range(20):
            vals[_I_AA_FRAC_BASE + a_idx] = counts[a_idx] * inv_n

    # --- SEC_CHARGE_PI ---
    if section_mask & SEC_CHARGE_PI:
        f = _PH70
        q7 = (
            f[0] - f[1]
            + n_k * f[2] + n_r * f[3] + n_h * f[4]
            - n_d * f[5] - n_e * f[6] - n_c * f[7] - n_y * f[8]
        )
        f = _PH74
        q74 = (
            f[0] - f[1]
            + n_k * f[2] + n_r * f[3] + n_h * f[4]
            - n_d * f[5] - n_e * f[6] - n_c * f[7] - n_y * f[8]
        )
        f = _PH55
        q55 = (
            f[0] - f[1]
            + n_k * f[2] + n_r * f[3] + n_h * f[4]
            - n_d * f[5] - n_e * f[6] - n_c * f[7] - n_y * f[8]
        )
        f = _PH85
        q85 = (
            f[0] - f[1]
            + n_k * f[2] + n_r * f[3] + n_h * f[4]
            - n_d * f[5] - n_e * f[6] - n_c * f[7] - n_y * f[8]
        )
        lo = 0.0
        hi = 14.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if _charge_from_counts(n_k, n_r, n_h, n_d, n_e, n_c, n_y, mid) > 0.0:
                lo = mid
            else:
                hi = mid
        pi = 0.5 * (lo + hi)
        vals[_I_Q7] = q7
        vals[_I_Q74] = q74
        vals[_I_Q55] = q55
        vals[_I_Q85] = q85
        vals[_I_NCPR] = q7 * inv_n
        vals[_I_ABS_NCPR] = abs(q7) * inv_n
        vals[_I_PI] = pi
        vals[_I_DIST_PI] = abs(pi - 7.0)

        best_unchg = 0
        cur_unchg = 0
        boman_sum = 0.0
        boman_lut = BOMAN_LUT
        for c in codes:
            boman_sum += float(boman_lut[c])
            if c == _D or c == _E or c == _K or c == _R:
                cur_unchg = 0
            else:
                cur_unchg += 1
                if cur_unchg > best_unchg:
                    best_unchg = cur_unchg
        vals[_I_UNCHG_RUN] = float(best_unchg)
        vals[_I_BOMAN] = boman_sum * inv_n

    # --- SEC_KAPPA ---
    if section_mask & SEC_KAPPA:
        vals[_I_KAPPA] = _compute_kappa_py(codes, n, n_k + n_r, n_d + n_e)

    # --- SEC_HYDRO_EXT ---
    if section_mask & SEC_HYDRO_EXT:
        janin_lut = JANIN_LUT
        hw_lut = HOPP_WOODS_LUT
        ww_if_lut = WW_INTERFACE_LUT
        ww_oct_lut = WW_OCTANOL_LUT
        eis_lut = EISENBERG_LUT
        hplc_lut = GUO_HPLC_LUT
        vol_lut = CHOTHIA_VOLUME_LUT
        gran_lut = GRANTHAM_POLARITY_LUT

        janin_sum = 0.0
        hw_sum = 0.0
        ww_if_sum = 0.0
        ww_oct_sum = 0.0
        eis_sum = 0.0
        hplc_sum = 0.0
        vol_sum = 0.0
        gran_sum = 0.0
        nterm7_kd = 0.0
        cterm5_kd = 0.0
        cterm7_kd = 0.0
        cterm10_kd = 0.0
        cterm15_kd = 0.0
        cterm15_janin = 0.0

        c5_start = n - 5 if n > 5 else 0
        c7_start = n - 7 if n > 7 else 0
        c10_start = n - 10 if n > 10 else 0
        c15_start = n - 15 if n > 15 else 0

        w5_kd = 0.0
        max5_kd = -1e300
        w7_kd = 0.0
        max7_kd = -1e300
        min7_kd = 1e300
        w6_hw = 0.0
        max6_hw = -1e300

        for k in range(n):
            c = codes[k]
            kv = float(kd_lut[c])
            jv = float(janin_lut[c])
            hwv = float(hw_lut[c])
            janin_sum += jv
            hw_sum += hwv
            ww_if_sum += float(ww_if_lut[c])
            ww_oct_sum += float(ww_oct_lut[c])
            eis_sum += float(eis_lut[c])
            hplc_sum += float(hplc_lut[c])
            vol_sum += float(vol_lut[c])
            gran_sum += float(gran_lut[c])

            if k < 7:
                nterm7_kd += kv
            if k >= c5_start:
                cterm5_kd += kv
            if k >= c7_start:
                cterm7_kd += kv
            if k >= c10_start:
                cterm10_kd += kv
            if k >= c15_start:
                cterm15_kd += kv
                cterm15_janin += jv

            w5_kd += kv
            if k >= 5:
                w5_kd -= float(kd_lut[codes[k - 5]])
            if k >= 4:
                m5 = w5_kd * 0.2
                if m5 > max5_kd:
                    max5_kd = m5

            w7_kd += kv
            if k >= 7:
                w7_kd -= float(kd_lut[codes[k - 7]])
            if k >= 6:
                m7 = w7_kd / 7.0
                if m7 > max7_kd:
                    max7_kd = m7
                if m7 < min7_kd:
                    min7_kd = m7

            w6_hw += hwv
            if k >= 6:
                w6_hw -= float(hw_lut[codes[k - 6]])
            if k >= 5:
                m6 = w6_hw / 6.0
                if m6 > max6_hw:
                    max6_hw = m6

        kd_mean = kd_sum * inv_n
        vals[_I_MAX5_KD] = kd_mean if n <= 5 else max5_kd
        vals[_I_MAX7_KD] = kd_mean if n <= 7 else max7_kd
        vals[_I_MIN7_KD] = kd_mean if n <= 7 else min7_kd
        vals[_I_NTERM7_KD] = nterm7_kd / float(n if n < 7 else 7)
        vals[_I_CTERM5_KD] = cterm5_kd / float(n - c5_start)
        vals[_I_CTERM7_KD] = cterm7_kd / float(n - c7_start)
        vals[_I_CTERM10_KD] = cterm10_kd / float(n - c10_start)
        vals[_I_CTERM15_KD] = cterm15_kd / float(n - c15_start)
        vals[_I_JANIN] = janin_sum * inv_n
        vals[_I_JANIN_SUM] = janin_sum
        vals[_I_CTERM15_JANIN] = cterm15_janin / float(n - c15_start)
        hw_mean = hw_sum * inv_n
        vals[_I_HW_MEAN] = hw_mean
        vals[_I_MAX6_HW] = hw_mean if n <= 6 else max6_hw
        vals[_I_WW_IF] = ww_if_sum * inv_n
        vals[_I_WW_OCT] = ww_oct_sum * inv_n
        vals[_I_EISENBERG] = eis_sum * inv_n
        vals[_I_HPLC] = hplc_sum
        vals[_I_VOLUME] = vol_sum * inv_n
        vals[_I_GRANTHAM] = gran_sum * inv_n

    # --- SEC_MOMENT ---
    if section_mask & SEC_MOMENT:
        eis_lut = EISENBERG_LUT
        sa = 0.0
        ca = 0.0
        sb = 0.0
        cb = 0.0
        for k in range(n):
            hv = float(eis_lut[codes[k]])
            ta = k * _RAD_100
            tb = k * _RAD_160
            sa += hv * math.sin(ta)
            ca += hv * math.cos(ta)
            sb += hv * math.sin(tb)
            cb += hv * math.cos(tb)
        vals[_I_MU_ALPHA] = math.sqrt(sa * sa + ca * ca) * inv_n
        vals[_I_MU_BETA] = math.sqrt(sb * sb + cb * cb) * inv_n

    # --- SEC_AGG ---
    if section_mask & SEC_AGG:
        cfa_lut = CF_ALPHA_LUT
        cfb_lut = CF_BETA_LUT
        cft_lut = CF_TURN_LUT
        a3v_lut = AGGRESCAN_A3V_LUT
        hp_lut = HP_HYDROPHOBIC_LUT

        cfa_sum = 0.0
        cfb_sum = 0.0
        cft_sum = 0.0
        a3v_sum = 0.0
        c15_start = n - 15 if n > 15 else 0
        c15_cfb = 0.0

        w7_cfb = 0.0
        max7_cfb = -1e300
        w5_a3v = 0.0
        max5_a3v = -1e300
        w7_a3v = 0.0
        max7_a3v = -1e300

        best_alt = 1
        cur_alt = 1
        prev_hp = int(hp_lut[codes[0]])
        best_bb = 0
        cur_bb = 0
        bb_pairs = 0
        steric_pairs = 0
        pro_pairs = 0
        best_arg = 0
        cur_arg = 0

        for k in range(n):
            c = codes[k]
            cfa_sum += float(cfa_lut[c])
            bv = float(cfb_lut[c])
            cfb_sum += bv
            cft_sum += float(cft_lut[c])
            av = float(a3v_lut[c])
            a3v_sum += av
            if k >= c15_start:
                c15_cfb += bv

            w7_cfb += bv
            if k >= 7:
                w7_cfb -= float(cfb_lut[codes[k - 7]])
            if k >= 6:
                m7 = w7_cfb / 7.0
                if m7 > max7_cfb:
                    max7_cfb = m7

            w5_a3v += av
            if k >= 5:
                w5_a3v -= float(a3v_lut[codes[k - 5]])
            if k >= 4:
                m5 = w5_a3v * 0.2
                if m5 > max5_a3v:
                    max5_a3v = m5

            w7_a3v += av
            if k >= 7:
                w7_a3v -= float(a3v_lut[codes[k - 7]])
            if k >= 6:
                m7a = w7_a3v / 7.0
                if m7a > max7_a3v:
                    max7_a3v = m7a

            if k > 0:
                hp = int(hp_lut[c])
                if hp != prev_hp:
                    cur_alt += 1
                    if cur_alt > best_alt:
                        best_alt = cur_alt
                else:
                    cur_alt = 1
                prev_hp = hp

                prev_c = codes[k - 1]
                prev_bb = prev_c == _V or prev_c == _I or prev_c == _T
                cur_is_bb = c == _V or c == _I or c == _T
                if prev_bb and cur_is_bb:
                    bb_pairs += 1
                if (prev_bb or prev_c == _R) and (cur_is_bb or c == _R):
                    steric_pairs += 1
                if prev_c == _P and c == _P:
                    pro_pairs += 1

            if c == _V or c == _I or c == _T:
                cur_bb += 1
                if cur_bb > best_bb:
                    best_bb = cur_bb
            else:
                cur_bb = 0

            if c == _R:
                cur_arg += 1
                if cur_arg > best_arg:
                    best_arg = cur_arg
            else:
                cur_arg = 0

        # AGGRESCAN a4v profile + hotspots (>=5 contiguous residues with a4v > -0.02 and no Pro)
        if n <= 75:
            half = 2
        elif n <= 175:
            half = 3
        elif n <= 300:
            half = 4
        else:
            half = 5
        a4v_sum = 0.0
        hotspots = 0
        cur_hs = 0
        for k in range(n):
            lo = k - half if k > half else 0
            hi = k + half + 1 if k + half + 1 < n else n
            s_win = 0.0
            for j in range(lo, hi):
                s_win += float(a3v_lut[codes[j]])
            a4v_k = s_win / float(hi - lo)
            a4v_sum += a4v_k
            if a4v_k > AGGRESCAN_HOTSPOT_THRESHOLD and codes[k] != _P:
                cur_hs += 1
                if cur_hs == AGGRESCAN_MIN_HOTSPOT_LEN:
                    hotspots += 1
            else:
                cur_hs = 0

        cfb_mean = cfb_sum * inv_n
        a3v_mean = a3v_sum * inv_n
        vals[_I_CF_ALPHA] = cfa_sum * inv_n
        vals[_I_CF_BETA] = cfb_mean
        vals[_I_CF_TURN] = cft_sum * inv_n
        vals[_I_MAX7_BETA] = cfb_mean if n <= 7 else max7_cfb
        vals[_I_CTERM15_BETA] = c15_cfb / float(n - c15_start)
        vals[_I_ALT_HP] = float(best_alt)
        vals[_I_BB_RUN] = float(best_bb)
        vals[_I_BB_PAIR] = float(bb_pairs)
        vals[_I_STERIC_PAIR] = float(steric_pairs)
        vals[_I_PRO_PAIR] = float(pro_pairs)
        vals[_I_ARG_RUN] = float(best_arg)
        vals[_I_AGG_A3V] = a3v_mean
        vals[_I_AGG_MAX5] = a3v_mean if n <= 5 else max5_a3v
        vals[_I_AGG_MAX7] = a3v_mean if n <= 7 else max7_a3v
        vals[_I_AGG_A4V] = a4v_sum * inv_n
        vals[_I_AGG_HS] = float(hotspots)

    # --- SEC_WALTZ ---
    if section_mask & SEC_WALTZ:
        if n >= 6:
            pssm = WALTZ_PSSM_LUT
            thr = WALTZ_APR_THRESHOLD
            best_w = -1e300
            aprs = 0
            in_apr = False
            for k in range(n - 5):
                ws = (
                    float(pssm[0, codes[k]])
                    + float(pssm[1, codes[k + 1]])
                    + float(pssm[2, codes[k + 2]])
                    + float(pssm[3, codes[k + 3]])
                    + float(pssm[4, codes[k + 4]])
                    + float(pssm[5, codes[k + 5]])
                )
                if ws > best_w:
                    best_w = ws
                if ws >= thr:
                    if not in_apr:
                        aprs += 1
                        in_apr = True
                else:
                    in_apr = False
            vals[_I_WALTZ_MAX6] = best_w
            vals[_I_WALTZ_APRS] = float(aprs)
        else:
            vals[_I_WALTZ_MAX6] = 0.0
            vals[_I_WALTZ_APRS] = 0.0

    # --- SEC_SOLUBILITY ---
    if section_mask & SEC_SOLUBILITY:
        sol_lut = INTRINSIC_SOLUBILITY_LUT
        hp_lut = HP_HYDROPHOBIC_LUT
        gk_chg = GATEKEEPER_CHARGE_LUT
        gk_w = GATEKEEPER_GAUSS_WEIGHTS
        ring = [0.0] * 7
        s_sum = 0.0
        w7_sum = 0.0
        min_w7 = 1e300
        for k in range(n):
            lo = k - 3 if k > 3 else 0
            hi = k + 4 if k + 4 < n else n
            loc = 0.0
            for j in range(lo, hi):
                loc += float(sol_lut[codes[j]])
            loc /= float(hi - lo)

            hp_pen = 0.0
            if 0 < k < n - 1:
                hp_k = int(hp_lut[codes[k]])
                if hp_k != int(hp_lut[codes[k - 1]]) and hp_k != int(hp_lut[codes[k + 1]]):
                    hp_pen = 0.25

            glo = k - 5 if k > 5 else 0
            ghi = k + 6 if k + 6 < n else n
            gk = 0.0
            for j in range(glo, ghi):
                gk += float(gk_w[j - k + 5]) * float(gk_chg[codes[j]])

            sk = loc - hp_pen + 0.15 * abs(gk)
            s_sum += sk
            slot = k % 7
            if k < 7:
                ring[slot] = sk
                w7_sum += sk
                if k == 6:
                    min_w7 = w7_sum / 7.0
            else:
                w7_sum += sk - ring[slot]
                ring[slot] = sk
                mw7 = w7_sum / 7.0
                if mw7 < min_w7:
                    min_w7 = mw7
        sol_mean = s_sum * inv_n
        vals[_I_SOL_SCORE] = sol_mean
        vals[_I_SOL_MIN7] = sol_mean if n <= 7 else min_w7

    # --- SEC_SPPS (SPPS chemistry + dipeptide stability counters) ---
    if section_mask & SEC_SPPS:
        first = codes[0]
        last = codes[n - 1]
        c_cys = 1.0 if last == _C else 0.0
        c_pro = 1.0 if last == _P else 0.0
        c_his = 1.0 if last == _H else 0.0
        pen_pro = 1.0 if (n >= 2 and codes[n - 2] == _P) else 0.0
        c_gg = 1.0 if (n >= 2 and codes[n - 2] == _G and last == _G) else 0.0

        vals[_I_CYS_CNT] = float(n_c)
        vals[_I_DIFF_N] = 1.0 if (first == _Q or first == _E or first == _C) else 0.0
        vals[_I_C_CYS] = c_cys
        vals[_I_C_PRO] = c_pro
        vals[_I_C_PRO_PRO] = 1.0 if (c_pro > 0.0 and pen_pro > 0.0) else 0.0
        vals[_I_DIFF_C] = 1.0 if (last == _C or last == _P) else 0.0
        vals[_I_C_HIS] = c_his
        vals[_I_C_GLY] = 1.0 if last == _G else 0.0
        vals[_I_C_BB] = 1.0 if (last == _V or last == _I or last == _T) else 0.0
        vals[_I_C_ACID] = 1.0 if (last == _D or last == _E) else 0.0
        vals[_I_PEN_PRO] = pen_pro
        vals[_I_C_GG] = c_gg
        vals[_I_DKP] = 1.0 if (c_pro > 0.0 or pen_pro > 0.0 or c_gg > 0.0) else 0.0

        vals[_I_N_ASN] = 1.0 if first == _N else 0.0
        vals[_I_N_MET] = 1.0 if first == _M else 0.0
        vals[_I_N_GLN] = 1.0 if first == _Q else 0.0
        vals[_I_N_GLU] = 1.0 if first == _E else 0.0
        vals[_I_N_CYS] = 1.0 if first == _C else 0.0
        vals[_I_N_TRP] = 1.0 if first == _W else 0.0
        vals[_I_N_PRO] = 1.0 if first == _P else 0.0
        vals[_I_N_BB] = 1.0 if (first == _V or first == _I or first == _T) else 0.0

        diwv_lut = DIWV_LUT
        asp_lut = ASPARTIMIDE_XAA_LUT
        diwv_sum = 0.0
        dg = 0
        ds = 0
        dn = 0
        dd = 0
        da = 0
        dr = 0
        asp_cnt = 0
        asp_exp = 0.0
        glut_cnt = 0
        dp = 0
        ep = 0
        ng = 0
        ns = 0
        nt = 0
        nh = 0
        vic_cys = 0
        pseudo_pro = 0
        c15_start = n - 15 if n > 15 else 0

        for k in range(n - 1):
            a = codes[k]
            b = codes[k + 1]
            diwv_sum += float(diwv_lut[a, b])
            if a == _D:
                if b == _P:
                    dp += 1
                elif b == _G:
                    dg += 1
                elif b == _S:
                    ds += 1
                elif b == _N:
                    dn += 1
                elif b == _D:
                    dd += 1
                elif b == _A:
                    da += 1
                elif b == _R:
                    dr += 1
                w = float(asp_lut[b])
                if w > 0.0:
                    asp_cnt += 1
                    asp_exp += w * float(k)
            elif a == _E:
                if b == _P:
                    ep += 1
                elif b == _G or b == _S:
                    glut_cnt += 1
            elif a == _N:
                if b == _G:
                    ng += 1
                elif b == _S:
                    ns += 1
                elif b == _T:
                    nt += 1
                elif b == _H:
                    nh += 1
            elif a == _C and b == _C:
                vic_cys += 1
            if k >= c15_start and a != _P and (b == _S or b == _T):
                pseudo_pro += 1
        for k in range(n - 2):
            if codes[k] == _C and codes[k + 2] == _C:
                vic_cys += 1

        vals[_I_DG] = float(dg)
        vals[_I_DS] = float(ds)
        vals[_I_DN] = float(dn)
        vals[_I_DD] = float(dd)
        vals[_I_DA] = float(da)
        vals[_I_DR] = float(dr)
        vals[_I_ASPART_CNT] = float(asp_cnt)
        vals[_I_ASPART_EXP] = asp_exp
        vals[_I_GLUTAR_CNT] = float(glut_cnt)
        vals[_I_HIS_CNT] = float(n_h)
        vals[_I_INT_CYS] = float(n_c - (1 if last == _C else 0))
        vals[_I_INT_HIS] = float(n_h - (1 if last == _H else 0))
        vals[_I_ARG_CNT] = float(n_r)
        vals[_I_WR_COOC] = 1.0 if (n_w > 0 and n_r > 0) else 0.0
        vals[_I_PSEUDO_PRO] = float(pseudo_pro)
        vals[_I_INSTAB] = (10.0 * inv_n * diwv_sum) if n >= 2 else 0.0
        vals[_I_DP] = float(dp)
        vals[_I_EP] = float(ep)
        vals[_I_NG] = float(ng)
        vals[_I_NS] = float(ns)
        vals[_I_NT] = float(nt)
        vals[_I_NH] = float(nh)
        vals[_I_MET_CNT] = float(n_m)
        vals[_I_TRP_CNT] = float(n_w)
        vals[_I_OX_CNT] = float(n_m + n_c + n_w + n_h)
        vals[_I_ODD_CYS] = 1.0 if (n_c % 2 == 1) else 0.0
        vals[_I_VIC_CYS] = float(vic_cys)
        vals[_I_DPP4] = 1.0 if (n >= 2 and (codes[1] == _P or codes[1] == _A)) else 0.0

    # --- SEC_DEAM ---
    if section_mask & SEC_DEAM:
        asn_lut = ROBINSON_ASN_LUT
        gln_lut = ROBINSON_GLN_LUT
        min_asn = math.inf
        min_gln = math.inf
        haz = 0.0
        fast_deam = 0
        for k in range(n - 1):
            c = codes[k]
            if c == _N:
                left = codes[k - 1] if k > 0 else _G
                t50 = float(asn_lut[left, codes[k + 1]])
                if t50 < min_asn:
                    min_asn = t50
                if t50 < 10.0:
                    fast_deam += 1
                haz += _LN2 / t50
            elif c == _Q:
                left = codes[k - 1] if k > 0 else _G
                t50 = float(gln_lut[left, codes[k + 1]])
                if t50 < min_gln:
                    min_gln = t50
                haz += _LN2 / t50
        vals[_I_MIN_ASN_T50] = min_asn
        vals[_I_MIN_GLN_T50] = min_gln
        vals[_I_MIN_DEAM_T50] = min_asn if min_asn < min_gln else min_gln
        vals[_I_DEAM_HAZ] = haz
        vals[_I_FAST_DEAM] = float(fast_deam)

    # --- SEC_IMMUNO ---
    if section_mask & SEC_IMMUNO:
        if 8 <= n <= 11:
            if n == 8:
                tcr_pos = (3, 4, 5, 6)
            elif n == 9:
                tcr_pos = (3, 4, 5, 7)
            elif n == 10:
                tcr_pos = (3, 4, 5, 6, 8)
            else:
                tcr_pos = (3, 4, 5, 6, 7, 9)
            n_tcr = len(tcr_pos)
            t_chg = 0.0
            t_arom = 0
            t_kd = 0.0
            t_jan = 0.0
            t_ww = 0.0
            t_bulky = 0
            t_polar = 0
            for idx in tcr_pos:
                c = codes[idx]
                t_chg += float(chg_lut[c])
                t_kd += float(kd_lut[c])
                t_jan += float(JANIN_LUT[c])
                t_ww += float(WW_INTERFACE_LUT[c])
                if c == _F or c == _W or c == _Y:
                    t_arom += 1
                    t_bulky += 1
                elif c == _R or c == _K or c == _H:
                    t_bulky += 1
                elif c == _S or c == _T or c == _N or c == _Q:
                    t_polar += 1
            inv_tcr = 1.0 / float(n_tcr)
            vals[_I_TCR_CHG] = t_chg
            vals[_I_TCR_AROM] = float(t_arom)
            vals[_I_TCR_HYDRO] = t_kd * inv_tcr
            vals[_I_TCR_JANIN] = t_jan * inv_tcr
            vals[_I_TCR_WW] = t_ww * inv_tcr
            vals[_I_TCR_BULKY] = float(t_bulky)
            vals[_I_TCR_POLAR] = float(t_polar)
        else:
            vals[_I_TCR_CHG] = math.nan
            vals[_I_TCR_AROM] = math.nan
            vals[_I_TCR_HYDRO] = math.nan
            vals[_I_TCR_JANIN] = math.nan
            vals[_I_TCR_WW] = math.nan
            vals[_I_TCR_BULKY] = math.nan
            vals[_I_TCR_POLAR] = math.nan

        if n >= 3:
            calis_valid = True
            for c in codes:
                if c >= 20:
                    calis_valid = False
                    break
            if calis_valid:
                c_score = 0.0
                c_scale = CALIS_SCALE_LUT
                c_w = CALIS_WEIGHT_LUT
                extra = n - 9
                for k in range(2, n - 1):
                    if n <= 9:
                        wk = float(c_w[k])
                    elif k < 5:
                        wk = float(c_w[k])
                    elif k < n - 4:
                        wk = 0.30
                    else:
                        wk = float(c_w[k - extra])
                    c_score += wk * float(c_scale[codes[k]])
                vals[_I_CALIS] = c_score
            else:
                vals[_I_CALIS] = math.nan
        else:
            vals[_I_CALIS] = math.nan

    # --- SEC_PREDICTED ---
    if section_mask & SEC_PREDICTED:
        for m in range(len(_PREDICTED_MODEL_NAMES)):
            z = float(_MODEL_INTERCEPTS[m])
            d = int(_MODEL_LENGTHS[m])
            for j in range(d):
                fv = float(vals[int(_MODEL_FEAT_IDX[m, j])])
                if not math.isnan(fv):
                    z += float(_MODEL_WEIGHTS[m, j]) * fv
            if z > 40.0:
                z = 40.0
            elif z < -40.0:
                z = -40.0
            vals[int(_PREDICTED_OUTPUT_SLOTS[m])] = 1.0 / (1.0 + math.exp(-z))

    return vals


def cast_scalar_value(value: float, kind: str) -> float | int | bool:
    """Cast a float64 kernel slot value to its canonical Python scalar type."""
    if kind == "int":
        return int(value)
    if kind == "bool":
        return bool(value != 0.0)
    return float(value)


# ---------------------------------------------------------------------------
# Lazy-compiled fused Parakeet batch kernel
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _parakeet_properties_kernel() -> Any:
    """Lazily define and cache the single-pass fused ``@par.jit`` batch kernel."""
    import parakeet as par

    aa28 = par.Alphabet(
        ENCODED_AMINO_ACIDS,
        ignore_case=True,
        unknown=UNKNOWN_AMINO_ACID_INDEX,
    )

    ph70_0, ph70_1, ph70_2, ph70_3, ph70_4, ph70_5, ph70_6, ph70_7, ph70_8 = _PH70
    ph74_0, ph74_1, ph74_2, ph74_3, ph74_4, ph74_5, ph74_6, ph74_7, ph74_8 = _PH74
    ph55_0, ph55_1, ph55_2, ph55_3, ph55_4, ph55_5, ph55_6, ph55_7, ph55_8 = _PH55
    ph85_0, ph85_1, ph85_2, ph85_3, ph85_4, ph85_5, ph85_6, ph85_7, ph85_8 = _PH85

    n_props = N_PROPERTIES
    n_models = len(_PREDICTED_MODEL_NAMES)
    empty_vec = EMPTY_PROPERTY_VALUES

    @par.jit(bounds_check=False)
    def compute_properties_par(
        raw_bytes,
        offsets,
        n_real,
        out_indices,
        n_out,
        section_mask,
        kd_lut,
        chg_lut,
        mass_lut,
        janin_lut,
        hw_lut,
        ww_if_lut,
        ww_oct_lut,
        eis_lut,
        cfa_lut,
        cfb_lut,
        cft_lut,
        a3v_lut,
        hplc_lut,
        boman_lut,
        vol_lut,
        gran_lut,
        calis_scale_lut,
        calis_weight_lut,
        sol_lut,
        gk_chg_lut,
        gk_w_lut,
        hp_lut,
        diwv_lut,
        asp_lut,
        asn_lut,
        gln_lut,
        waltz_lut,
        model_feat_idx,
        model_weights,
        model_lengths,
        model_intercepts,
        model_out_slots,
        empty_defaults,
    ):
        n = n_real
        m = n_out
        out = np.empty((n, m), dtype=np.float64)
        needs_fallback = np.zeros(n, dtype=np.int8)

        do_core = (section_mask & SEC_CORE) != 0
        do_charge_pi = (section_mask & SEC_CHARGE_PI) != 0
        do_kappa = (section_mask & SEC_KAPPA) != 0
        do_hydro_ext = (section_mask & SEC_HYDRO_EXT) != 0
        do_moment = (section_mask & SEC_MOMENT) != 0
        do_agg = (section_mask & SEC_AGG) != 0
        do_waltz = (section_mask & SEC_WALTZ) != 0
        do_solubility = (section_mask & SEC_SOLUBILITY) != 0
        do_spps = (section_mask & SEC_SPPS) != 0
        do_deam = (section_mask & SEC_DEAM) != 0
        do_immuno = (section_mask & SEC_IMMUNO) != 0
        do_predicted = (section_mask & SEC_PREDICTED) != 0

        def _one(i):
            s = offsets[i]
            e = offsets[i + 1]
            length = e - s
            if length == 0:
                for col in range(m):
                    out[i, col] = empty_defaults[out_indices[col]]
                return

            vals = np.zeros(n_props, dtype=np.float64)
            counts = np.zeros(LUT_SIZE, dtype=np.int64)
            inv_n = 1.0 / float(length)

            kd_sum = 0.0
            chg_sum = 0.0
            mass_sum = 0.0
            mass_valid = 1
            best_homo = 1
            cur_homo = 1
            prev_code = -1
            has_other = 0

            for k in range(length):
                c = int(aa28[raw_bytes[s + k]])
                counts[c] += 1
                if c == UNKNOWN_AMINO_ACID_INDEX:
                    has_other = 1
                kd_sum += kd_lut[c]
                chg_sum += chg_lut[c]
                if mass_valid == 1:
                    if c < 20 or c == _U:
                        mass_sum += mass_lut[c]
                    else:
                        mass_valid = 0
                if k > 0:
                    if c == prev_code:
                        cur_homo += 1
                        if cur_homo > best_homo:
                            best_homo = cur_homo
                    else:
                        cur_homo = 1
                prev_code = c

            if has_other == 1:
                needs_fallback[i] = np.int8(1)
                return

            n_a = int(counts[_A])
            n_c = int(counts[_C])
            n_d = int(counts[_D])
            n_e = int(counts[_E])
            n_f = int(counts[_F])
            n_g = int(counts[_G])
            n_h = int(counts[_H])
            n_i = int(counts[_I])
            n_k = int(counts[_K])
            n_l = int(counts[_L])
            n_m = int(counts[_M])
            n_n = int(counts[_N])
            n_p = int(counts[_P])
            n_q = int(counts[_Q])
            n_r = int(counts[_R])
            n_s = int(counts[_S])
            n_t = int(counts[_T])
            n_v = int(counts[_V])
            n_w = int(counts[_W])
            n_y = int(counts[_Y])

            vals[_I_CHARGE] = chg_sum
            vals[_I_HYDRO] = kd_sum * inv_n
            arom = n_f + n_w + n_y
            vals[_I_AROM] = float(arom)
            vals[_I_MW] = (mass_sum - WATER_MASS_DA * float(length - 1)) if mass_valid == 1 else np.nan
            vals[_I_LEN] = float(length)
            vals[_I_EXT_RED] = 5500.0 * float(n_w) + 1490.0 * float(n_y)
            vals[_I_EXT_OX] = 5500.0 * float(n_w) + 1490.0 * float(n_y) + 125.0 * float(n_c // 2)
            vals[_I_HOMOPOLY] = float(best_homo)

            if do_core:
                uniq = 0
                ent = 0.0
                for c_idx in range(UNKNOWN_AMINO_ACID_INDEX):
                    cnt = counts[c_idx]
                    if cnt > 0:
                        uniq += 1
                        prob = float(cnt) * inv_n
                        ent -= prob * np.log2(prob)
                vals[_I_UNIQUE_AA] = float(uniq)
                vals[_I_ENTROPY] = ent
                vals[_I_ALIPHATIC] = 100.0 * (float(n_a) + 2.9 * float(n_v) + 3.9 * float(n_i + n_l)) * inv_n
                vals[_I_AROM_FRAC] = float(arom) * inv_n
                vals[_I_HYDRO_FRAC] = float(n_a + n_v + n_i + n_l + n_m + n_f + n_w + n_p) * inv_n
                vals[_I_POLAR_FRAC] = float(n_s + n_t + n_n + n_q) * inv_n
                vals[_I_POS_FRAC] = float(n_k + n_r + n_h) * inv_n
                vals[_I_NEG_FRAC] = float(n_d + n_e) * inv_n
                vals[_I_CHG_FRAC] = float(n_k + n_r + n_d + n_e) * inv_n
                vals[_I_PRO_FRAC] = float(n_p) * inv_n
                vals[_I_GLY_FRAC] = float(n_g) * inv_n
                vals[_I_PG_FRAC] = float(n_p + n_g) * inv_n
                vals[_I_BB_FRAC] = float(n_v + n_i + n_t) * inv_n
                vals[_I_TINY_FRAC] = float(n_a + n_g + n_s + n_c) * inv_n
                vals[_I_BULKY_FRAC] = float(n_f + n_w + n_y + n_r + n_k + n_h) * inv_n
                for a_idx in range(20):
                    vals[_I_AA_FRAC_BASE + a_idx] = float(counts[a_idx]) * inv_n

            if do_charge_pi:
                fk = float(n_k)
                fr = float(n_r)
                fh = float(n_h)
                fd = float(n_d)
                fe = float(n_e)
                fc = float(n_c)
                fy = float(n_y)
                q7 = ph70_0 - ph70_1 + fk * ph70_2 + fr * ph70_3 + fh * ph70_4 - fd * ph70_5 - fe * ph70_6 - fc * ph70_7 - fy * ph70_8
                q74 = ph74_0 - ph74_1 + fk * ph74_2 + fr * ph74_3 + fh * ph74_4 - fd * ph74_5 - fe * ph74_6 - fc * ph74_7 - fy * ph74_8
                q55 = ph55_0 - ph55_1 + fk * ph55_2 + fr * ph55_3 + fh * ph55_4 - fd * ph55_5 - fe * ph55_6 - fc * ph55_7 - fy * ph55_8
                q85 = ph85_0 - ph85_1 + fk * ph85_2 + fr * ph85_3 + fh * ph85_4 - fd * ph85_5 - fe * ph85_6 - fc * ph85_7 - fy * ph85_8
                lo = 0.0
                hi = 14.0
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    qm = (
                        1.0 / (1.0 + 10.0 ** (mid - PKA_N_TERM))
                        - 1.0 / (1.0 + 10.0 ** (PKA_C_TERM - mid))
                    )
                    if n_k > 0:
                        qm += fk / (1.0 + 10.0 ** (mid - 10.53))
                    if n_r > 0:
                        qm += fr / (1.0 + 10.0 ** (mid - 12.48))
                    if n_h > 0:
                        qm += fh / (1.0 + 10.0 ** (mid - 6.00))
                    if n_d > 0:
                        qm -= fd / (1.0 + 10.0 ** (3.86 - mid))
                    if n_e > 0:
                        qm -= fe / (1.0 + 10.0 ** (4.25 - mid))
                    if n_c > 0:
                        qm -= fc / (1.0 + 10.0 ** (8.33 - mid))
                    if n_y > 0:
                        qm -= fy / (1.0 + 10.0 ** (10.07 - mid))
                    if qm > 0.0:
                        lo = mid
                    else:
                        hi = mid
                pi = 0.5 * (lo + hi)
                vals[_I_Q7] = q7
                vals[_I_Q74] = q74
                vals[_I_Q55] = q55
                vals[_I_Q85] = q85
                vals[_I_NCPR] = q7 * inv_n
                vals[_I_ABS_NCPR] = np.abs(q7) * inv_n
                vals[_I_PI] = pi
                vals[_I_DIST_PI] = np.abs(pi - 7.0)

                best_unchg = 0
                cur_unchg = 0
                boman_sum = 0.0
                for k in range(length):
                    c = int(aa28[raw_bytes[s + k]])
                    boman_sum += boman_lut[c]
                    if c == _D or c == _E or c == _K or c == _R:
                        cur_unchg = 0
                    else:
                        cur_unchg += 1
                        if cur_unchg > best_unchg:
                            best_unchg = cur_unchg
                vals[_I_UNCHG_RUN] = float(best_unchg)
                vals[_I_BOMAN] = boman_sum * inv_n

            if do_kappa:
                n_pos = n_k + n_r
                n_neg = n_d + n_e
                if length >= 5 and n_pos > 0 and n_neg > 0:
                    f_pos = float(n_pos) * inv_n
                    f_neg = float(n_neg) * inv_n
                    fcr = f_pos + f_neg
                    sigma_g = ((f_pos - f_neg) * (f_pos - f_neg)) / fcr
                    n_neu = length - n_pos - n_neg
                    kappa_sum = 0.0
                    n_blobs_used = 0
                    for g in range(5, 7):
                        if length >= g:
                            inv_g = 1.0 / float(g)
                            bp = 0
                            bn = 0
                            for k in range(g):
                                c = int(aa28[raw_bytes[s + k]])
                                if c == _K or c == _R:
                                    bp += 1
                                elif c == _D or c == _E:
                                    bn += 1
                            f_sub = float(bp + bn) * inv_g
                            if f_sub > 0.0:
                                df = float(bp - bn) * inv_g
                                sb = (df * df) / f_sub
                            else:
                                sb = 0.0
                            d0 = sb - sigma_g
                            obs_sum = d0 * d0
                            for k in range(g, length):
                                c_in = int(aa28[raw_bytes[s + k]])
                                if c_in == _K or c_in == _R:
                                    bp += 1
                                elif c_in == _D or c_in == _E:
                                    bn += 1
                                c_out = int(aa28[raw_bytes[s + k - g]])
                                if c_out == _K or c_out == _R:
                                    bp -= 1
                                elif c_out == _D or c_out == _E:
                                    bn -= 1
                                f_sub = float(bp + bn) * inv_g
                                if f_sub > 0.0:
                                    df = float(bp - bn) * inv_g
                                    sb = (df * df) / f_sub
                                else:
                                    sb = 0.0
                                d1 = sb - sigma_g
                                obs_sum += d1 * d1
                            nb = length - g + 1
                            delta_obs = obs_sum / float(nb)

                            # Evaluate 3 extremal block layouts: (P,N,U), (P,U,N), (N,P,U)
                            delta_max = 0.0
                            for layout in range(3):
                                if layout == 0:
                                    a_len = n_pos
                                    b_len = n_neg
                                    a_t = 1
                                    b_t = -1
                                    c_t = 0
                                elif layout == 1:
                                    a_len = n_pos
                                    b_len = n_neu
                                    a_t = 1
                                    b_t = 0
                                    c_t = -1
                                else:
                                    a_len = n_neg
                                    b_len = n_pos
                                    a_t = -1
                                    b_t = 1
                                    c_t = 0
                                ab = a_len + b_len
                                bsum = 0.0
                                for pos in range(nb):
                                    end = pos + g
                                    ov_a = (end if end < a_len else a_len) - pos
                                    if ov_a < 0:
                                        ov_a = 0
                                    b_lo = pos if pos > a_len else a_len
                                    b_hi = end if end < ab else ab
                                    ov_b = b_hi - b_lo
                                    if ov_b < 0:
                                        ov_b = 0
                                    ov_c = g - ov_a - ov_b
                                    lbp = (ov_a if a_t == 1 else 0) + (ov_b if b_t == 1 else 0) + (ov_c if c_t == 1 else 0)
                                    lbn = (ov_a if a_t == -1 else 0) + (ov_b if b_t == -1 else 0) + (ov_c if c_t == -1 else 0)
                                    lf = float(lbp + lbn) * inv_g
                                    if lf > 0.0:
                                        ldf = float(lbp - lbn) * inv_g
                                        lsb = (ldf * ldf) / lf
                                    else:
                                        lsb = 0.0
                                    ld = lsb - sigma_g
                                    bsum += ld * ld
                                dl = bsum / float(nb)
                                if dl > delta_max:
                                    delta_max = dl

                            if delta_max > 1e-15:
                                kg = delta_obs / delta_max
                                if kg > 1.0:
                                    kg = 1.0
                            else:
                                kg = 0.0
                            kappa_sum += kg
                            n_blobs_used += 1
                    vals[_I_KAPPA] = kappa_sum / float(n_blobs_used)

            if do_hydro_ext:
                janin_sum = 0.0
                hw_sum = 0.0
                ww_if_sum = 0.0
                ww_oct_sum = 0.0
                eis_sum = 0.0
                hplc_sum = 0.0
                vol_sum = 0.0
                gran_sum = 0.0
                nterm7_kd = 0.0
                cterm5_kd = 0.0
                cterm7_kd = 0.0
                cterm10_kd = 0.0
                cterm15_kd = 0.0
                cterm15_janin = 0.0

                c5_start = length - 5 if length > 5 else 0
                c7_start = length - 7 if length > 7 else 0
                c10_start = length - 10 if length > 10 else 0
                c15_start = length - 15 if length > 15 else 0

                w5_kd = 0.0
                max5_kd = -1e300
                w7_kd = 0.0
                max7_kd = -1e300
                min7_kd = 1e300
                w6_hw = 0.0
                max6_hw = -1e300

                for k in range(length):
                    c = int(aa28[raw_bytes[s + k]])
                    kv = kd_lut[c]
                    jv = janin_lut[c]
                    hwv = hw_lut[c]
                    janin_sum += jv
                    hw_sum += hwv
                    ww_if_sum += ww_if_lut[c]
                    ww_oct_sum += ww_oct_lut[c]
                    eis_sum += eis_lut[c]
                    hplc_sum += hplc_lut[c]
                    vol_sum += vol_lut[c]
                    gran_sum += gran_lut[c]

                    if k < 7:
                        nterm7_kd += kv
                    if k >= c5_start:
                        cterm5_kd += kv
                    if k >= c7_start:
                        cterm7_kd += kv
                    if k >= c10_start:
                        cterm10_kd += kv
                    if k >= c15_start:
                        cterm15_kd += kv
                        cterm15_janin += jv

                    w5_kd += kv
                    if k >= 5:
                        w5_kd -= kd_lut[int(aa28[raw_bytes[s + k - 5]])]
                    if k >= 4:
                        m5 = w5_kd * 0.2
                        if m5 > max5_kd:
                            max5_kd = m5

                    w7_kd += kv
                    if k >= 7:
                        w7_kd -= kd_lut[int(aa28[raw_bytes[s + k - 7]])]
                    if k >= 6:
                        m7 = w7_kd / 7.0
                        if m7 > max7_kd:
                            max7_kd = m7
                        if m7 < min7_kd:
                            min7_kd = m7

                    w6_hw += hwv
                    if k >= 6:
                        w6_hw -= hw_lut[int(aa28[raw_bytes[s + k - 6]])]
                    if k >= 5:
                        m6 = w6_hw / 6.0
                        if m6 > max6_hw:
                            max6_hw = m6

                kd_mean = kd_sum * inv_n
                vals[_I_MAX5_KD] = kd_mean if length <= 5 else max5_kd
                vals[_I_MAX7_KD] = kd_mean if length <= 7 else max7_kd
                vals[_I_MIN7_KD] = kd_mean if length <= 7 else min7_kd
                vals[_I_NTERM7_KD] = nterm7_kd / float(length if length < 7 else 7)
                vals[_I_CTERM5_KD] = cterm5_kd / float(length - c5_start)
                vals[_I_CTERM7_KD] = cterm7_kd / float(length - c7_start)
                vals[_I_CTERM10_KD] = cterm10_kd / float(length - c10_start)
                vals[_I_CTERM15_KD] = cterm15_kd / float(length - c15_start)
                vals[_I_JANIN] = janin_sum * inv_n
                vals[_I_JANIN_SUM] = janin_sum
                vals[_I_CTERM15_JANIN] = cterm15_janin / float(length - c15_start)
                hw_mean = hw_sum * inv_n
                vals[_I_HW_MEAN] = hw_mean
                vals[_I_MAX6_HW] = hw_mean if length <= 6 else max6_hw
                vals[_I_WW_IF] = ww_if_sum * inv_n
                vals[_I_WW_OCT] = ww_oct_sum * inv_n
                vals[_I_EISENBERG] = eis_sum * inv_n
                vals[_I_HPLC] = hplc_sum
                vals[_I_VOLUME] = vol_sum * inv_n
                vals[_I_GRANTHAM] = gran_sum * inv_n

            if do_moment:
                sa = 0.0
                ca = 0.0
                sb = 0.0
                cb = 0.0
                for k in range(length):
                    hv = eis_lut[int(aa28[raw_bytes[s + k]])]
                    ta = float(k) * _RAD_100
                    tb = float(k) * _RAD_160
                    sa += hv * np.sin(ta)
                    ca += hv * np.cos(ta)
                    sb += hv * np.sin(tb)
                    cb += hv * np.cos(tb)
                vals[_I_MU_ALPHA] = np.sqrt(sa * sa + ca * ca) * inv_n
                vals[_I_MU_BETA] = np.sqrt(sb * sb + cb * cb) * inv_n

            if do_agg:
                cfa_sum = 0.0
                cfb_sum = 0.0
                cft_sum = 0.0
                a3v_sum = 0.0
                c15_start = length - 15 if length > 15 else 0
                c15_cfb = 0.0

                w7_cfb = 0.0
                max7_cfb = -1e300
                w5_a3v = 0.0
                max5_a3v = -1e300
                w7_a3v = 0.0
                max7_a3v = -1e300

                best_alt = 1
                cur_alt = 1
                prev_hp = int(hp_lut[int(aa28[raw_bytes[s]])])
                prev_c = int(aa28[raw_bytes[s]])
                best_bb = 0
                cur_bb = 0
                bb_pairs = 0
                steric_pairs = 0
                pro_pairs = 0
                best_arg = 0
                cur_arg = 0

                for k in range(length):
                    c = int(aa28[raw_bytes[s + k]])
                    cfa_sum += cfa_lut[c]
                    bv = cfb_lut[c]
                    cfb_sum += bv
                    cft_sum += cft_lut[c]
                    av = a3v_lut[c]
                    a3v_sum += av
                    if k >= c15_start:
                        c15_cfb += bv

                    w7_cfb += bv
                    if k >= 7:
                        w7_cfb -= cfb_lut[int(aa28[raw_bytes[s + k - 7]])]
                    if k >= 6:
                        m7 = w7_cfb / 7.0
                        if m7 > max7_cfb:
                            max7_cfb = m7

                    w5_a3v += av
                    if k >= 5:
                        w5_a3v -= a3v_lut[int(aa28[raw_bytes[s + k - 5]])]
                    if k >= 4:
                        m5 = w5_a3v * 0.2
                        if m5 > max5_a3v:
                            max5_a3v = m5

                    w7_a3v += av
                    if k >= 7:
                        w7_a3v -= a3v_lut[int(aa28[raw_bytes[s + k - 7]])]
                    if k >= 6:
                        m7a = w7_a3v / 7.0
                        if m7a > max7_a3v:
                            max7_a3v = m7a

                    if k > 0:
                        hp = int(hp_lut[c])
                        if hp != prev_hp:
                            cur_alt += 1
                            if cur_alt > best_alt:
                                best_alt = cur_alt
                        else:
                            cur_alt = 1
                        prev_hp = hp

                        prev_bb = prev_c == _V or prev_c == _I or prev_c == _T
                        cur_is_bb = c == _V or c == _I or c == _T
                        if prev_bb and cur_is_bb:
                            bb_pairs += 1
                        if (prev_bb or prev_c == _R) and (cur_is_bb or c == _R):
                            steric_pairs += 1
                        if prev_c == _P and c == _P:
                            pro_pairs += 1
                    prev_c = c

                    if c == _V or c == _I or c == _T:
                        cur_bb += 1
                        if cur_bb > best_bb:
                            best_bb = cur_bb
                    else:
                        cur_bb = 0

                    if c == _R:
                        cur_arg += 1
                        if cur_arg > best_arg:
                            best_arg = cur_arg
                    else:
                        cur_arg = 0

                if length <= 75:
                    half = 2
                elif length <= 175:
                    half = 3
                elif length <= 300:
                    half = 4
                else:
                    half = 5
                a4v_sum = 0.0
                hotspots = 0
                cur_hs = 0
                for k in range(length):
                    lo = k - half if k > half else 0
                    hi = k + half + 1 if k + half + 1 < length else length
                    s_win = 0.0
                    for j in range(lo, hi):
                        s_win += a3v_lut[int(aa28[raw_bytes[s + j]])]
                    a4v_k = s_win / float(hi - lo)
                    a4v_sum += a4v_k
                    ck = int(aa28[raw_bytes[s + k]])
                    if a4v_k > AGGRESCAN_HOTSPOT_THRESHOLD and ck != _P:
                        cur_hs += 1
                        if cur_hs == AGGRESCAN_MIN_HOTSPOT_LEN:
                            hotspots += 1
                    else:
                        cur_hs = 0

                cfb_mean = cfb_sum * inv_n
                a3v_mean = a3v_sum * inv_n
                vals[_I_CF_ALPHA] = cfa_sum * inv_n
                vals[_I_CF_BETA] = cfb_mean
                vals[_I_CF_TURN] = cft_sum * inv_n
                vals[_I_MAX7_BETA] = cfb_mean if length <= 7 else max7_cfb
                vals[_I_CTERM15_BETA] = c15_cfb / float(length - c15_start)
                vals[_I_ALT_HP] = float(best_alt)
                vals[_I_BB_RUN] = float(best_bb)
                vals[_I_BB_PAIR] = float(bb_pairs)
                vals[_I_STERIC_PAIR] = float(steric_pairs)
                vals[_I_PRO_PAIR] = float(pro_pairs)
                vals[_I_ARG_RUN] = float(best_arg)
                vals[_I_AGG_A3V] = a3v_mean
                vals[_I_AGG_MAX5] = a3v_mean if length <= 5 else max5_a3v
                vals[_I_AGG_MAX7] = a3v_mean if length <= 7 else max7_a3v
                vals[_I_AGG_A4V] = a4v_sum * inv_n
                vals[_I_AGG_HS] = float(hotspots)

            if do_waltz:
                if length >= 6:
                    best_w = -1e300
                    aprs = 0
                    in_apr = 0
                    for k in range(length - 5):
                        ws = (
                            waltz_lut[0, int(aa28[raw_bytes[s + k]])]
                            + waltz_lut[1, int(aa28[raw_bytes[s + k + 1]])]
                            + waltz_lut[2, int(aa28[raw_bytes[s + k + 2]])]
                            + waltz_lut[3, int(aa28[raw_bytes[s + k + 3]])]
                            + waltz_lut[4, int(aa28[raw_bytes[s + k + 4]])]
                            + waltz_lut[5, int(aa28[raw_bytes[s + k + 5]])]
                        )
                        if ws > best_w:
                            best_w = ws
                        if ws >= WALTZ_APR_THRESHOLD:
                            if in_apr == 0:
                                aprs += 1
                                in_apr = 1
                        else:
                            in_apr = 0
                    vals[_I_WALTZ_MAX6] = best_w
                    vals[_I_WALTZ_APRS] = float(aprs)
                else:
                    vals[_I_WALTZ_MAX6] = 0.0
                    vals[_I_WALTZ_APRS] = 0.0

            if do_solubility:
                ring = np.zeros(7, dtype=np.float64)
                s_sum = 0.0
                w7_sum = 0.0
                min_w7 = 1e300
                for k in range(length):
                    lo = k - 3 if k > 3 else 0
                    hi = k + 4 if k + 4 < length else length
                    loc = 0.0
                    for j in range(lo, hi):
                        loc += sol_lut[int(aa28[raw_bytes[s + j]])]
                    loc /= float(hi - lo)

                    hp_pen = 0.0
                    if k > 0 and k < length - 1:
                        hp_k = int(hp_lut[int(aa28[raw_bytes[s + k]])])
                        hp_l = int(hp_lut[int(aa28[raw_bytes[s + k - 1]])])
                        hp_r = int(hp_lut[int(aa28[raw_bytes[s + k + 1]])])
                        if hp_k != hp_l and hp_k != hp_r:
                            hp_pen = 0.25

                    glo = k - 5 if k > 5 else 0
                    ghi = k + 6 if k + 6 < length else length
                    gk = 0.0
                    for j in range(glo, ghi):
                        gk += gk_w_lut[j - k + 5] * gk_chg_lut[int(aa28[raw_bytes[s + j]])]

                    sk = loc - hp_pen + 0.15 * np.abs(gk)
                    s_sum += sk
                    slot = k % 7
                    if k < 7:
                        ring[slot] = sk
                        w7_sum += sk
                        if k == 6:
                            min_w7 = w7_sum / 7.0
                    else:
                        w7_sum += sk - ring[slot]
                        ring[slot] = sk
                        mw7 = w7_sum / 7.0
                        if mw7 < min_w7:
                            min_w7 = mw7
                sol_mean = s_sum * inv_n
                vals[_I_SOL_SCORE] = sol_mean
                vals[_I_SOL_MIN7] = sol_mean if length <= 7 else min_w7

            if do_spps:
                first = int(aa28[raw_bytes[s]])
                last = int(aa28[raw_bytes[e - 1]])
                c_cys = 1.0 if last == _C else 0.0
                c_pro = 1.0 if last == _P else 0.0
                c_his = 1.0 if last == _H else 0.0
                pen_pro = 1.0 if (length >= 2 and int(aa28[raw_bytes[e - 2]]) == _P) else 0.0
                c_gg = 1.0 if (length >= 2 and int(aa28[raw_bytes[e - 2]]) == _G and last == _G) else 0.0

                vals[_I_CYS_CNT] = float(n_c)
                vals[_I_DIFF_N] = 1.0 if (first == _Q or first == _E or first == _C) else 0.0
                vals[_I_C_CYS] = c_cys
                vals[_I_C_PRO] = c_pro
                vals[_I_C_PRO_PRO] = 1.0 if (c_pro > 0.0 and pen_pro > 0.0) else 0.0
                vals[_I_DIFF_C] = 1.0 if (last == _C or last == _P) else 0.0
                vals[_I_C_HIS] = c_his
                vals[_I_C_GLY] = 1.0 if last == _G else 0.0
                vals[_I_C_BB] = 1.0 if (last == _V or last == _I or last == _T) else 0.0
                vals[_I_C_ACID] = 1.0 if (last == _D or last == _E) else 0.0
                vals[_I_PEN_PRO] = pen_pro
                vals[_I_C_GG] = c_gg
                vals[_I_DKP] = 1.0 if (c_pro > 0.0 or pen_pro > 0.0 or c_gg > 0.0) else 0.0

                vals[_I_N_ASN] = 1.0 if first == _N else 0.0
                vals[_I_N_MET] = 1.0 if first == _M else 0.0
                vals[_I_N_GLN] = 1.0 if first == _Q else 0.0
                vals[_I_N_GLU] = 1.0 if first == _E else 0.0
                vals[_I_N_CYS] = 1.0 if first == _C else 0.0
                vals[_I_N_TRP] = 1.0 if first == _W else 0.0
                vals[_I_N_PRO] = 1.0 if first == _P else 0.0
                vals[_I_N_BB] = 1.0 if (first == _V or first == _I or first == _T) else 0.0

                diwv_sum = 0.0
                dg = 0
                ds = 0
                dn = 0
                dd = 0
                da = 0
                dr = 0
                asp_cnt = 0
                asp_exp = 0.0
                glut_cnt = 0
                dp = 0
                ep = 0
                ng = 0
                ns = 0
                nt = 0
                nh = 0
                vic_cys = 0
                pseudo_pro = 0
                c15_start = length - 15 if length > 15 else 0

                for k in range(length - 1):
                    a = int(aa28[raw_bytes[s + k]])
                    b = int(aa28[raw_bytes[s + k + 1]])
                    diwv_sum += diwv_lut[a, b]
                    if a == _D:
                        if b == _P:
                            dp += 1
                        elif b == _G:
                            dg += 1
                        elif b == _S:
                            ds += 1
                        elif b == _N:
                            dn += 1
                        elif b == _D:
                            dd += 1
                        elif b == _A:
                            da += 1
                        elif b == _R:
                            dr += 1
                        w = asp_lut[b]
                        if w > 0.0:
                            asp_cnt += 1
                            asp_exp += w * float(k)
                    elif a == _E:
                        if b == _P:
                            ep += 1
                        elif b == _G or b == _S:
                            glut_cnt += 1
                    elif a == _N:
                        if b == _G:
                            ng += 1
                        elif b == _S:
                            ns += 1
                        elif b == _T:
                            nt += 1
                        elif b == _H:
                            nh += 1
                    elif a == _C and b == _C:
                        vic_cys += 1
                    if k >= c15_start and a != _P and (b == _S or b == _T):
                        pseudo_pro += 1
                for k in range(length - 2):
                    if int(aa28[raw_bytes[s + k]]) == _C and int(aa28[raw_bytes[s + k + 2]]) == _C:
                        vic_cys += 1

                vals[_I_DG] = float(dg)
                vals[_I_DS] = float(ds)
                vals[_I_DN] = float(dn)
                vals[_I_DD] = float(dd)
                vals[_I_DA] = float(da)
                vals[_I_DR] = float(dr)
                vals[_I_ASPART_CNT] = float(asp_cnt)
                vals[_I_ASPART_EXP] = asp_exp
                vals[_I_GLUTAR_CNT] = float(glut_cnt)
                vals[_I_HIS_CNT] = float(n_h)
                vals[_I_INT_CYS] = float(n_c - (1 if last == _C else 0))
                vals[_I_INT_HIS] = float(n_h - (1 if last == _H else 0))
                vals[_I_ARG_CNT] = float(n_r)
                vals[_I_WR_COOC] = 1.0 if (n_w > 0 and n_r > 0) else 0.0
                vals[_I_PSEUDO_PRO] = float(pseudo_pro)
                vals[_I_INSTAB] = (10.0 * inv_n * diwv_sum) if length >= 2 else 0.0
                vals[_I_DP] = float(dp)
                vals[_I_EP] = float(ep)
                vals[_I_NG] = float(ng)
                vals[_I_NS] = float(ns)
                vals[_I_NT] = float(nt)
                vals[_I_NH] = float(nh)
                vals[_I_MET_CNT] = float(n_m)
                vals[_I_TRP_CNT] = float(n_w)
                vals[_I_OX_CNT] = float(n_m + n_c + n_w + n_h)
                vals[_I_ODD_CYS] = 1.0 if (n_c % 2 == 1) else 0.0
                vals[_I_VIC_CYS] = float(vic_cys)
                second = int(aa28[raw_bytes[s + 1]]) if length >= 2 else -1
                vals[_I_DPP4] = 1.0 if (length >= 2 and (second == _P or second == _A)) else 0.0

            if do_deam:
                min_asn = np.inf
                min_gln = np.inf
                haz = 0.0
                fast_deam = 0
                for k in range(length - 1):
                    c = int(aa28[raw_bytes[s + k]])
                    if c == _N:
                        left = int(aa28[raw_bytes[s + k - 1]]) if k > 0 else _G
                        right = int(aa28[raw_bytes[s + k + 1]])
                        t50 = asn_lut[left, right]
                        if t50 < min_asn:
                            min_asn = t50
                        if t50 < 10.0:
                            fast_deam += 1
                        haz += _LN2 / t50
                    elif c == _Q:
                        left = int(aa28[raw_bytes[s + k - 1]]) if k > 0 else _G
                        right = int(aa28[raw_bytes[s + k + 1]])
                        t50 = gln_lut[left, right]
                        if t50 < min_gln:
                            min_gln = t50
                        haz += _LN2 / t50
                vals[_I_MIN_ASN_T50] = min_asn
                vals[_I_MIN_GLN_T50] = min_gln
                vals[_I_MIN_DEAM_T50] = min_asn if min_asn < min_gln else min_gln
                vals[_I_DEAM_HAZ] = haz
                vals[_I_FAST_DEAM] = float(fast_deam)

            if do_immuno:
                if length >= 8 and length <= 11:
                    tcr_idx = np.zeros(6, dtype=np.int64)
                    if length == 8:
                        n_tcr = 4
                        tcr_idx[0] = 3
                        tcr_idx[1] = 4
                        tcr_idx[2] = 5
                        tcr_idx[3] = 6
                    elif length == 9:
                        n_tcr = 4
                        tcr_idx[0] = 3
                        tcr_idx[1] = 4
                        tcr_idx[2] = 5
                        tcr_idx[3] = 7
                    elif length == 10:
                        n_tcr = 5
                        tcr_idx[0] = 3
                        tcr_idx[1] = 4
                        tcr_idx[2] = 5
                        tcr_idx[3] = 6
                        tcr_idx[4] = 8
                    else:
                        n_tcr = 6
                        tcr_idx[0] = 3
                        tcr_idx[1] = 4
                        tcr_idx[2] = 5
                        tcr_idx[3] = 6
                        tcr_idx[4] = 7
                        tcr_idx[5] = 9
                    t_chg = 0.0
                    t_arom = 0
                    t_kd = 0.0
                    t_jan = 0.0
                    t_ww = 0.0
                    t_bulky = 0
                    t_polar = 0
                    for ti in range(n_tcr):
                        c = int(aa28[raw_bytes[s + tcr_idx[ti]]])
                        t_chg += chg_lut[c]
                        t_kd += kd_lut[c]
                        t_jan += janin_lut[c]
                        t_ww += ww_if_lut[c]
                        if c == _F or c == _W or c == _Y:
                            t_arom += 1
                            t_bulky += 1
                        elif c == _R or c == _K or c == _H:
                            t_bulky += 1
                        elif c == _S or c == _T or c == _N or c == _Q:
                            t_polar += 1
                    inv_tcr = 1.0 / float(n_tcr)
                    vals[_I_TCR_CHG] = t_chg
                    vals[_I_TCR_AROM] = float(t_arom)
                    vals[_I_TCR_HYDRO] = t_kd * inv_tcr
                    vals[_I_TCR_JANIN] = t_jan * inv_tcr
                    vals[_I_TCR_WW] = t_ww * inv_tcr
                    vals[_I_TCR_BULKY] = float(t_bulky)
                    vals[_I_TCR_POLAR] = float(t_polar)
                else:
                    vals[_I_TCR_CHG] = np.nan
                    vals[_I_TCR_AROM] = np.nan
                    vals[_I_TCR_HYDRO] = np.nan
                    vals[_I_TCR_JANIN] = np.nan
                    vals[_I_TCR_WW] = np.nan
                    vals[_I_TCR_BULKY] = np.nan
                    vals[_I_TCR_POLAR] = np.nan

                if length >= 3:
                    calis_ok = 1
                    for k in range(length):
                        if int(aa28[raw_bytes[s + k]]) >= 20:
                            calis_ok = 0
                            break
                    if calis_ok == 1:
                        c_score = 0.0
                        extra = length - 9
                        for k in range(2, length - 1):
                            if length <= 9:
                                wk = calis_weight_lut[k]
                            elif k < 5:
                                wk = calis_weight_lut[k]
                            elif k < length - 4:
                                wk = 0.30
                            else:
                                wk = calis_weight_lut[k - extra]
                            c_score += wk * calis_scale_lut[int(aa28[raw_bytes[s + k]])]
                        vals[_I_CALIS] = c_score
                    else:
                        vals[_I_CALIS] = np.nan
                else:
                    vals[_I_CALIS] = np.nan

            if do_predicted:
                for mi in range(n_models):
                    z = model_intercepts[mi]
                    d = model_lengths[mi]
                    for j in range(d):
                        fv = vals[model_feat_idx[mi, j]]
                        if fv == fv:
                            z += model_weights[mi, j] * fv
                    if z > 40.0:
                        z = 40.0
                    elif z < -40.0:
                        z = -40.0
                    vals[model_out_slots[mi]] = 1.0 / (1.0 + np.exp(-z))

            for col in range(m):
                out[i, col] = vals[out_indices[col]]

        par.parfor(_one, n)
        return out, needs_fallback

    return compute_properties_par, empty_vec


def _use_parakeet_properties(backend: PropertiesBackend, n_unique: int) -> bool:
    if backend == "numpy":
        return False
    if backend == "parakeet":
        if not parakeet_available():
            raise RuntimeError(
                "Parakeet backend was explicitly requested, but no native "
                "Parakeet backend (cuda/threads/openmp/gcd/c) is available."
            )
        return True
    if backend != "auto":
        raise ValueError(
            f"backend must be 'auto', 'parakeet', or 'numpy'; got {backend!r}."
        )
    threshold = (
        PARAKEET_WARM_THRESHOLD
        if _parakeet_properties_kernel.cache_info().currsize > 0
        else PARAKEET_PROPERTIES_THRESHOLD
    )
    return n_unique >= threshold and parakeet_available()


def compute_properties_batch(
    peptides: Sequence[str],
    names: Sequence[str],
    *,
    backend: PropertiesBackend = "auto",
) -> np.ndarray:
    """Evaluate *names* over unique peptide strings, returning an ``(N, M)`` ``float64`` matrix.

    Parameters
    ----------
    peptides : Sequence[str]
        Non-null peptide sequences (typically deduplicated unique peptides).
    names : Sequence[str]
        Registered property names to compute (determines output column order).
    backend : {"auto", "parakeet", "numpy"}, default "auto"
        Execution backend selector. ``"auto"`` uses the fused Parakeet kernel
        when ``len(peptides) >= PARAKEET_PROPERTIES_THRESHOLD`` and a native
        Parakeet backend is available, falling back cleanly to single-pass
        Python/NumPy otherwise.

    Returns
    -------
    np.ndarray
        ``(len(peptides), len(names))`` ``float64`` array whose columns match
        *names*.
    """
    n = len(peptides)
    m = len(names)
    out_indices = np.array([PROPERTY_INDEX[name] for name in names], dtype=np.int64)
    if n == 0 or m == 0:
        return np.empty((n, m), dtype=np.float64)

    mask = sections_for_names(names)
    if not _use_parakeet_properties(backend, n):
        out = np.empty((n, m), dtype=np.float64)
        for i, seq in enumerate(peptides):
            vec = compute_properties_scalar_array(seq, section_mask=mask)
            out[i] = vec[out_indices]
        return out

    # Non-ASCII strings cannot be indexed as 1-byte ASCII characters; route only
    # those rare rows through the exact scalar path while keeping ASCII peptides
    # on the zero-copy PyArrow -> par.RaggedArray path.
    non_ascii_rows: list[int] = []
    ascii_seqs: list[str] = []
    for i, seq in enumerate(peptides):
        if seq.isascii():
            ascii_seqs.append(seq)
        else:
            non_ascii_rows.append(i)
            ascii_seqs.append("")

    import parakeet as par
    import pyarrow as pa

    ra = par.RaggedArray.from_arrow(pa.array(ascii_seqs, type=pa.large_string()))
    if ra.values.size == 0:
        out = np.broadcast_to(EMPTY_PROPERTY_VALUES[out_indices], (n, m)).copy()
        for row_idx in non_ascii_rows:
            vec = compute_properties_scalar_array(peptides[row_idx], section_mask=mask)
            out[row_idx] = vec[out_indices]
        return out

    # Ensure variable-length 1D buffers always sit in Parakeet's single
    # unbounded DimInfo(lo=128, hi=None, align=1) bucket (odd length >= 129)
    # so Parakeet compiles only one binary across all (N, M, total_bytes)
    # shapes and CPU vector widths (tracked upstream in iskandr/parakeet#872).
    values_buf = ra.values
    if values_buf.size < 129 or (values_buf.size & 1) == 0:
        target_v = max(129, values_buf.size | 1)
        padded_vals = np.zeros(target_v, dtype=np.uint8)
        padded_vals[: values_buf.size] = values_buf
        values_buf = padded_vals

    offsets_buf = ra.offsets
    if offsets_buf.size < 129 or (offsets_buf.size & 1) == 0:
        target_o = max(129, offsets_buf.size | 1)
        padded_offs = np.full(target_o, int(offsets_buf[-1]), dtype=np.int64)
        padded_offs[: offsets_buf.size] = offsets_buf
        offsets_buf = padded_offs

    kernel_out_indices = np.zeros(N_PROPERTIES, dtype=np.int64)
    kernel_out_indices[:m] = out_indices

    kernel, empty_vec = _parakeet_properties_kernel()
    out, needs_fallback = kernel(
        values_buf,
        offsets_buf,
        int(n),
        kernel_out_indices,
        int(m),
        int(mask),
        KD_LUT,
        LEGACY_CHARGE_LUT,
        RESIDUE_MASS_LUT,
        JANIN_LUT,
        HOPP_WOODS_LUT,
        WW_INTERFACE_LUT,
        WW_OCTANOL_LUT,
        EISENBERG_LUT,
        CF_ALPHA_LUT,
        CF_BETA_LUT,
        CF_TURN_LUT,
        AGGRESCAN_A3V_LUT,
        GUO_HPLC_LUT,
        BOMAN_LUT,
        CHOTHIA_VOLUME_LUT,
        GRANTHAM_POLARITY_LUT,
        CALIS_SCALE_LUT,
        CALIS_WEIGHT_LUT,
        INTRINSIC_SOLUBILITY_LUT,
        GATEKEEPER_CHARGE_LUT,
        GATEKEEPER_GAUSS_WEIGHTS,
        HP_HYDROPHOBIC_LUT,
        DIWV_LUT,
        ASPARTIMIDE_XAA_LUT,
        ROBINSON_ASN_LUT,
        ROBINSON_GLN_LUT,
        WALTZ_PSSM_LUT,
        _MODEL_FEAT_IDX,
        _MODEL_WEIGHTS,
        _MODEL_LENGTHS,
        _MODEL_INTERCEPTS,
        _PREDICTED_OUTPUT_SLOTS,
        empty_vec,
    )
    out = np.asarray(out, dtype=np.float64)

    fallback_rows = set(non_ascii_rows)
    if np.any(needs_fallback):
        for idx in np.flatnonzero(needs_fallback):
            fallback_rows.add(int(idx))
    for row_idx in fallback_rows:
        vec = compute_properties_scalar_array(peptides[row_idx], section_mask=mask)
        out[row_idx] = vec[out_indices]
    return out


__all__ = [
    "EMPTY_PROPERTY_VALUES",
    "N_PROPERTIES",
    "PARAKEET_PROPERTIES_THRESHOLD",
    "PROPERTY_GROUPS",
    "PROPERTY_INDEX",
    "PROPERTY_KINDS",
    "PROPERTY_ORDER",
    "PROPERTY_SECTIONS",
    "SEC_AGG",
    "SEC_ALL",
    "SEC_CHARGE_PI",
    "SEC_CORE",
    "SEC_DEAM",
    "SEC_HYDRO_EXT",
    "SEC_IMMUNO",
    "SEC_KAPPA",
    "SEC_MOMENT",
    "SEC_PREDICTED",
    "SEC_SOLUBILITY",
    "SEC_SPPS",
    "SEC_WALTZ",
    "VALID_PROPERTY_GROUPS",
    "ASCII_TO_CODE_LUT",
    "PropertiesBackend",
    "cast_scalar_value",
    "compute_properties_batch",
    "compute_properties_scalar_array",
    "isoelectric_point",
    "net_charge_at_ph",
    "sections_for_names",
]
