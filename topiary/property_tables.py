"""Canonical amino-acid biophysical scales, dipeptide/tripeptide tables, and calibrated model weights.

Every amino-acid property scale and lookup table cites its primary literature
source and is cross-checked against ``openvax/pepdata`` and ``mhctools.calis``
where shared so OpenVax libraries stay consistent.

All numeric tables are also exposed as read-only contiguous ``float64`` NumPy
lookup arrays aligned with :data:`topiary.amino_acids.ENCODED_AMINO_ACIDS`
(indices ``0..26`` plus catch-all unknown index ``27``) so the scalar and
Parakeet kernels evaluate bit-identical lookup values.
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any

import numpy as np

from .amino_acids import (
    AMINO_ACID_INDEX,
    AMINO_ACIDS,
    ENCODED_AMINO_ACIDS,
    UNKNOWN_AMINO_ACID_INDEX,
)

# Calis et al. (2013), PLoS Comput. Biol. 9(10):e1003266
# Per-amino-acid log-enrichment scale and 9-mer position importance weights
# (matches mhctools.calis.IMMUNOSCALE and IMMUNOWEIGHT; kept pure here so
# importing topiary.properties does not eagerly import mhctools/mhcgnomes).
CALIS_IMMUNOSCALE: dict[str, float] = {
    "A": 0.127, "C": -0.175, "D": 0.072, "E": 0.325, "F": 0.380,
    "G": 0.110, "H": 0.105, "I": 0.432, "K": -0.700, "L": -0.036,
    "M": -0.570, "N": -0.021, "P": -0.036, "Q": -0.376, "R": 0.168,
    "S": -0.537, "T": 0.126, "V": 0.134, "W": 0.719, "Y": -0.012,
}
CALIS_IMMUNOWEIGHT: tuple[float, ...] = (0.00, 0.00, 0.10, 0.31, 0.30, 0.29, 0.26, 0.18, 0.00)

LUT_SIZE = UNKNOWN_AMINO_ACID_INDEX + 1  # 28 (0..19 standard, 20..26 BJZOUX*, 27 other)
WATER_MASS_DA = 18.015

# ---------------------------------------------------------------------------
# Amino-acid 1-mer biophysical scales (primary literature sources)
# ---------------------------------------------------------------------------

# Kyte & Doolittle (1982), J. Mol. Biol. 157:105-132 (hydropathy)
KD_HYDROPATHY: dict[str, float] = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

# Legacy simple net charge at pH 7.4 (K, R = +1; D, E = -1; H = +0.1)
LEGACY_CHARGE: dict[str, float] = {
    "K": 1.0, "R": 1.0, "H": 0.1, "D": -1.0, "E": -1.0,
}

# IUPAC average free amino-acid molecular weights (Da); water (18.015 Da) is
# subtracted per peptide bond. Selenocysteine (U = 168.05 Da) is included in
# RESIDUE_MASS for AA21 proteomes while IUPAC_MASS holds the 20 standard AAs.
IUPAC_MASS: dict[str, float] = {
    "A": 89.09, "R": 174.20, "N": 132.12, "D": 133.10, "C": 121.16,
    "Q": 146.15, "E": 147.13, "G": 75.07, "H": 155.16, "I": 131.17,
    "L": 131.17, "K": 146.19, "M": 149.21, "F": 165.19, "P": 115.13,
    "S": 105.09, "T": 119.12, "W": 204.23, "Y": 181.19, "V": 117.15,
}
RESIDUE_MASS: dict[str, float] = {**IUPAC_MASS, "U": 168.05}

# Janin (1979), Nature 277:491-492 (surface-to-interior burial free energy, kcal/mol;
# top individual predictor in PepSySco, Gutman et al., ACS Omega 2022)
JANIN_BURIAL: dict[str, float] = {
    "A": 0.3, "R": -1.4, "N": -0.5, "D": -0.6, "C": 0.9,
    "Q": -0.7, "E": -0.7, "G": 0.3, "H": -0.1, "I": 0.7,
    "L": 0.5, "K": -1.8, "M": 0.4, "F": 0.5, "P": -0.3,
    "S": -0.1, "T": -0.2, "W": 0.3, "Y": -0.4, "V": 0.6,
}

# Hopp & Woods (1981), PNAS 78:3824-3828 (hydrophilicity; matches openvax/pepdata)
HOPP_WOODS: dict[str, float] = {
    "A": -0.5, "R": 3.0, "N": 0.2, "D": 3.0, "C": -1.0,
    "Q": 0.2, "E": 3.0, "G": 0.0, "H": -0.5, "I": -1.8,
    "L": -1.8, "K": 3.0, "M": -1.3, "F": -2.5, "P": 0.0,
    "S": 0.3, "T": -0.4, "W": -3.4, "Y": -2.3, "V": -1.5,
}

# Wimley & White (1996), Nat. Struct. Biol. 3:842-848
# Whole-residue transfer free energy water -> POPC bilayer interface (kcal/mol)
WIMLEY_WHITE_INTERFACE: dict[str, float] = {
    "W": -1.85, "F": -1.13, "Y": -0.94, "L": -0.56, "I": -0.31,
    "C": -0.24, "M": -0.23, "G": 0.01, "V": 0.07, "S": 0.13,
    "T": 0.14, "A": 0.17, "H": 0.17, "N": 0.42, "P": 0.45,
    "Q": 0.58, "R": 0.81, "K": 0.99, "D": 1.23, "E": 2.02,
}

# Wimley & White (1996), Nat. Struct. Biol. 3:842-848
# Whole-residue transfer free energy water -> n-octanol (kcal/mol)
WIMLEY_WHITE_OCTANOL: dict[str, float] = {
    "W": -2.09, "F": -1.71, "L": -1.25, "I": -1.12, "Y": -0.71,
    "M": -0.67, "V": -0.46, "C": -0.02, "H": 0.11, "P": 0.14,
    "T": 0.25, "S": 0.46, "A": 0.50, "Q": 0.77, "N": 0.85,
    "G": 1.15, "R": 1.81, "K": 2.80, "E": 3.63, "D": 3.64,
}

# Eisenberg, Schwarz, Komaromy & Wall (1984), J. Mol. Biol. 179:125-142
# Normalized consensus hydrophobicity scale (also used for Eisenberg 1982 moment)
EISENBERG_HYDROPHOBICITY: dict[str, float] = {
    "I": 1.38, "F": 1.19, "V": 1.08, "L": 1.06, "W": 0.81,
    "M": 0.64, "A": 0.62, "G": 0.48, "C": 0.29, "Y": 0.26,
    "P": 0.12, "T": -0.05, "S": -0.18, "H": -0.40, "E": -0.74,
    "N": -0.78, "Q": -0.85, "D": -0.90, "K": -1.50, "R": -2.53,
}

# Chou & Fasman (1978), Adv. Enzymol. 47:45-148 conformational propensities
# Matches openvax/pepdata (pepdata/chou_fasman.py divided by 100).
CHOU_FASMAN_ALPHA: dict[str, float] = {
    "E": 1.51, "M": 1.45, "A": 1.42, "L": 1.21, "K": 1.14,
    "F": 1.13, "Q": 1.11, "W": 1.08, "I": 1.08, "V": 1.06,
    "D": 1.01, "H": 1.00, "R": 0.98, "T": 0.83, "S": 0.77,
    "C": 0.70, "Y": 0.69, "N": 0.67, "P": 0.57, "G": 0.57,
}
CHOU_FASMAN_BETA: dict[str, float] = {
    "V": 1.70, "I": 1.60, "Y": 1.47, "F": 1.38, "W": 1.37,
    "L": 1.30, "T": 1.19, "C": 1.19, "Q": 1.10, "M": 1.05,
    "R": 0.93, "N": 0.89, "H": 0.87, "A": 0.83, "S": 0.75,
    "G": 0.75, "K": 0.74, "P": 0.55, "D": 0.54, "E": 0.37,
}
CHOU_FASMAN_TURN: dict[str, float] = {
    "N": 1.56, "G": 1.56, "P": 1.52, "D": 1.46, "S": 1.43,
    "C": 1.19, "Y": 1.14, "K": 1.01, "Q": 0.98, "T": 0.96,
    "W": 0.96, "R": 0.95, "H": 0.95, "E": 0.74, "A": 0.66,
    "M": 0.60, "F": 0.60, "L": 0.59, "V": 0.50, "I": 0.47,
}

# Conchillo-Sole et al. (2007), BMC Bioinformatics 8:65, Table 1
# AGGRESCAN a3v intrinsic amino-acid aggregation propensity scale
AGGRESCAN_A3V: dict[str, float] = {
    "I": 1.822, "F": 1.754, "V": 1.594, "L": 1.380, "Y": 1.159,
    "W": 1.037, "M": 0.910, "C": 0.604, "A": -0.036, "T": -0.159,
    "S": -0.294, "P": -0.334, "G": -0.535, "K": -0.931, "H": -1.033,
    "Q": -1.231, "R": -1.240, "N": -1.302, "E": -1.412, "D": -1.836,
}
AGGRESCAN_HOTSPOT_THRESHOLD = -0.02
AGGRESCAN_MIN_HOTSPOT_LEN = 5

# Guo, Mant, Taneja & Hodges (1986), J. Chromatogr. 359:499-517
# Reversed-phase HPLC retention coefficients in 0.1% aqueous TFA
GUO_HPLC_RETENTION: dict[str, float] = {
    "W": 8.8, "F": 8.1, "L": 8.1, "I": 7.4, "M": 5.5,
    "V": 5.0, "Y": 4.5, "C": 2.6, "P": 2.0, "A": 2.0,
    "E": 1.1, "T": 0.6, "D": 0.2, "Q": 0.0, "S": -0.2,
    "G": -0.2, "R": -0.6, "N": -0.6, "H": -2.1, "K": -2.1,
}

# Boman (2003), J. Intern. Med. 254:197-215 (protein-binding potential, kcal/mol)
BOMAN_SCALE: dict[str, float] = {
    "L": -4.92, "I": -4.92, "V": -4.04, "F": -2.98, "M": -2.35,
    "W": -2.33, "A": -1.81, "C": -1.28, "G": -0.94, "Y": 0.14,
    "T": 2.57, "S": 3.40, "H": 4.66, "Q": 5.54, "K": 5.55,
    "N": 6.64, "E": 6.81, "D": 8.72, "R": 14.92, "P": 0.0,
}

# Chothia (1984), Annu. Rev. Biochem. 53:537-572 average buried residue volume (A^3)
# Matches openvax/pepdata CRASP scale #7 verbatim.
CHOTHIA_VOLUME: dict[str, float] = {
    "A": 91.5, "R": 202.0, "N": 135.2, "D": 124.5, "C": 118.0,
    "Q": 161.1, "E": 155.1, "G": 66.4, "H": 167.3, "I": 168.8,
    "L": 167.9, "K": 171.3, "M": 170.8, "F": 203.4, "P": 129.3,
    "S": 99.1, "T": 122.1, "W": 237.6, "Y": 203.6, "V": 141.7,
}

# Grantham (1974), Science 185:862-864 amino-acid polarity
GRANTHAM_POLARITY: dict[str, float] = {
    "L": 4.9, "I": 5.2, "F": 5.2, "W": 5.4, "C": 5.5,
    "M": 5.7, "V": 5.9, "Y": 6.2, "P": 8.0, "A": 8.1,
    "T": 8.6, "G": 9.0, "S": 9.2, "H": 10.4, "Q": 10.5,
    "R": 10.5, "K": 11.3, "N": 11.6, "E": 12.3, "D": 13.0,
}

# Lehninger Principles of Biochemistry standard pKa values for
# Henderson-Hasselbalch net-charge and isoelectric-point calculation
# (consolidated from vaxrank/peptide_pools.py).
PKA_N_TERM = 9.69
PKA_C_TERM = 2.34
PKA_POSITIVE: dict[str, float] = {"K": 10.53, "R": 12.48, "H": 6.00}
PKA_NEGATIVE: dict[str, float] = {"D": 3.86, "E": 4.25, "C": 8.33, "Y": 10.07}

# Mergler et al. (2003), J. Pept. Sci. 9:36-46 & 9:518-526
# Relative Fmoc-SPPS aspartimide formation severities for Asp-Xaa motifs
ASPARTIMIDE_WEIGHTS: dict[str, float] = {
    "DG": 1.00,
    "DN": 0.60,
    "DS": 0.50,
    "DD": 0.40,
    "DA": 0.30,
    "DR": 0.30,
    "DT": 0.25,
    "DC": 0.20,
}

# Complete 400-entry Dipeptide Instability Weight Values (DIWV) from
# Guruprasad, Reddy & Pandit (1990), Protein Engineering 4(2):155-161,
# Table 2, matching ExPASy ProtParam and Biopython ProtParamData.DIWV.
DIWV: dict[str, float] = {
    "AA": 1.0, "AC": 44.94, "AD": -7.49, "AE": 1.0, "AF": 1.0,
    "AG": 1.0, "AH": -7.49, "AI": 1.0, "AK": 1.0, "AL": 1.0,
    "AM": 1.0, "AN": 1.0, "AP": 20.26, "AQ": 1.0, "AR": 1.0,
    "AS": 1.0, "AT": 1.0, "AV": 1.0, "AW": 1.0, "AY": 1.0,
    "CA": 1.0, "CC": 1.0, "CD": 20.26, "CE": 1.0, "CF": 1.0,
    "CG": 1.0, "CH": 33.6, "CI": 1.0, "CK": 1.0, "CL": 20.26,
    "CM": 33.6, "CN": 1.0, "CP": 20.26, "CQ": -6.54, "CR": 1.0,
    "CS": 1.0, "CT": 33.6, "CV": -6.54, "CW": 24.68, "CY": 1.0,
    "DA": 1.0, "DC": 1.0, "DD": 1.0, "DE": 1.0, "DF": -6.54,
    "DG": 1.0, "DH": 1.0, "DI": 1.0, "DK": -7.49, "DL": 1.0,
    "DM": 1.0, "DN": 1.0, "DP": 1.0, "DQ": 1.0, "DR": -6.54,
    "DS": 20.26, "DT": -14.03, "DV": 1.0, "DW": 1.0, "DY": 1.0,
    "EA": 1.0, "EC": 44.94, "ED": 20.26, "EE": 33.6, "EF": 1.0,
    "EG": 1.0, "EH": -6.54, "EI": 20.26, "EK": 1.0, "EL": 1.0,
    "EM": 1.0, "EN": 1.0, "EP": 20.26, "EQ": 20.26, "ER": 1.0,
    "ES": 20.26, "ET": 1.0, "EV": 1.0, "EW": -14.03, "EY": 1.0,
    "FA": 1.0, "FC": 1.0, "FD": 13.34, "FE": 1.0, "FF": 1.0,
    "FG": 1.0, "FH": 1.0, "FI": 1.0, "FK": -14.03, "FL": 1.0,
    "FM": 1.0, "FN": 1.0, "FP": 20.26, "FQ": 1.0, "FR": 1.0,
    "FS": 1.0, "FT": 1.0, "FV": 1.0, "FW": 1.0, "FY": 33.601,
    "GA": -7.49, "GC": 1.0, "GD": 1.0, "GE": -6.54, "GF": 1.0,
    "GG": 13.34, "GH": 1.0, "GI": -7.49, "GK": -7.49, "GL": 1.0,
    "GM": 1.0, "GN": -7.49, "GP": 1.0, "GQ": 1.0, "GR": 1.0,
    "GS": 1.0, "GT": -7.49, "GV": 1.0, "GW": 13.34, "GY": -7.49,
    "HA": 1.0, "HC": 1.0, "HD": 1.0, "HE": 1.0, "HF": -9.37,
    "HG": -9.37, "HH": 1.0, "HI": 44.94, "HK": 24.68, "HL": 1.0,
    "HM": 1.0, "HN": 24.68, "HP": -1.88, "HQ": 1.0, "HR": 1.0,
    "HS": 1.0, "HT": -6.54, "HV": 1.0, "HW": -1.88, "HY": 44.94,
    "IA": 1.0, "IC": 1.0, "ID": 1.0, "IE": 44.94, "IF": 1.0,
    "IG": 1.0, "IH": 13.34, "II": 1.0, "IK": -7.49, "IL": 20.26,
    "IM": 1.0, "IN": 1.0, "IP": -1.88, "IQ": 1.0, "IR": 1.0,
    "IS": 1.0, "IT": 1.0, "IV": -7.49, "IW": 1.0, "IY": 1.0,
    "KA": 1.0, "KC": 1.0, "KD": 1.0, "KE": 1.0, "KF": 1.0,
    "KG": -7.49, "KH": 1.0, "KI": -7.49, "KK": 1.0, "KL": -7.49,
    "KM": 33.6, "KN": 1.0, "KP": -6.54, "KQ": 24.64, "KR": 33.6,
    "KS": 1.0, "KT": 1.0, "KV": -7.49, "KW": 1.0, "KY": 1.0,
    "LA": 1.0, "LC": 1.0, "LD": 1.0, "LE": 1.0, "LF": 1.0,
    "LG": 1.0, "LH": 1.0, "LI": 1.0, "LK": -7.49, "LL": 1.0,
    "LM": 1.0, "LN": 1.0, "LP": 20.26, "LQ": 33.6, "LR": 20.26,
    "LS": 1.0, "LT": 1.0, "LV": 1.0, "LW": 24.68, "LY": 1.0,
    "MA": 13.34, "MC": 1.0, "MD": 1.0, "ME": 1.0, "MF": 1.0,
    "MG": 1.0, "MH": 58.28, "MI": 1.0, "MK": 1.0, "ML": 1.0,
    "MM": -1.88, "MN": 1.0, "MP": 44.94, "MQ": -6.54, "MR": -6.54,
    "MS": 44.94, "MT": -1.88, "MV": 1.0, "MW": 1.0, "MY": 24.68,
    "NA": 1.0, "NC": -1.88, "ND": 1.0, "NE": 1.0, "NF": -14.03,
    "NG": -14.03, "NH": 1.0, "NI": 44.94, "NK": 24.68, "NL": 1.0,
    "NM": 1.0, "NN": 1.0, "NP": -1.88, "NQ": -6.54, "NR": 1.0,
    "NS": 1.0, "NT": -7.49, "NV": 1.0, "NW": -9.37, "NY": 1.0,
    "PA": 20.26, "PC": -6.54, "PD": -6.54, "PE": 18.38, "PF": 20.26,
    "PG": 1.0, "PH": 1.0, "PI": 1.0, "PK": 1.0, "PL": 1.0,
    "PM": -6.54, "PN": 1.0, "PP": 20.26, "PQ": 20.26, "PR": -6.54,
    "PS": 20.26, "PT": 1.0, "PV": 20.26, "PW": -1.88, "PY": 1.0,
    "QA": 1.0, "QC": -6.54, "QD": 20.26, "QE": 20.26, "QF": -6.54,
    "QG": 1.0, "QH": 1.0, "QI": 1.0, "QK": 1.0, "QL": 1.0,
    "QM": 1.0, "QN": 1.0, "QP": 20.26, "QQ": 20.26, "QR": 1.0,
    "QS": 44.94, "QT": 1.0, "QV": -6.54, "QW": 1.0, "QY": -6.54,
    "RA": 1.0, "RC": 1.0, "RD": 1.0, "RE": 1.0, "RF": 1.0,
    "RG": -7.49, "RH": 20.26, "RI": 1.0, "RK": 1.0, "RL": 1.0,
    "RM": 1.0, "RN": 13.34, "RP": 20.26, "RQ": 20.26, "RR": 58.28,
    "RS": 44.94, "RT": 1.0, "RV": 1.0, "RW": 58.28, "RY": -6.54,
    "SA": 1.0, "SC": 33.6, "SD": 1.0, "SE": 20.26, "SF": 1.0,
    "SG": 1.0, "SH": 1.0, "SI": 1.0, "SK": 1.0, "SL": 1.0,
    "SM": 1.0, "SN": 1.0, "SP": 44.94, "SQ": 20.26, "SR": 20.26,
    "SS": 20.26, "ST": 1.0, "SV": 1.0, "SW": 1.0, "SY": 1.0,
    "TA": 1.0, "TC": 1.0, "TD": 1.0, "TE": 20.26, "TF": 13.34,
    "TG": -7.49, "TH": 1.0, "TI": 1.0, "TK": 1.0, "TL": 1.0,
    "TM": 1.0, "TN": -14.03, "TP": 1.0, "TQ": -6.54, "TR": 1.0,
    "TS": 1.0, "TT": 1.0, "TV": 1.0, "TW": -14.03, "TY": 1.0,
    "VA": 1.0, "VC": 1.0, "VD": -14.03, "VE": 1.0, "VF": 1.0,
    "VG": -7.49, "VH": 1.0, "VI": 1.0, "VK": -1.88, "VL": 1.0,
    "VM": 1.0, "VN": 1.0, "VP": 20.26, "VQ": 1.0, "VR": 1.0,
    "VS": 1.0, "VT": -7.49, "VV": 1.0, "VW": 1.0, "VY": -6.54,
    "WA": -14.03, "WC": 1.0, "WD": 1.0, "WE": 1.0, "WF": 1.0,
    "WG": -9.37, "WH": 24.68, "WI": 1.0, "WK": 1.0, "WL": 13.34,
    "WM": 24.68, "WN": 13.34, "WP": 1.0, "WQ": 1.0, "WR": 1.0,
    "WS": 1.0, "WT": -14.03, "WV": -7.49, "WW": 1.0, "WY": 1.0,
    "YA": 24.68, "YC": 1.0, "YD": 24.68, "YE": -6.54, "YF": 1.0,
    "YG": -7.49, "YH": 13.34, "YI": 1.0, "YK": 1.0, "YL": 1.0,
    "YM": 44.94, "YN": 1.0, "YP": 13.34, "YQ": 1.0, "YR": -15.91,
    "YS": 1.0, "YT": -7.49, "YV": 1.0, "YW": -9.37, "YY": 13.34,
}

# ---------------------------------------------------------------------------
# Robinson & Robinson exact 20x20 pentapeptide deamidation half-lives (days
# at 37 C, pH 7.4, 0.15 M Tris-HCl). Rows = N-flank (i-1), cols = C-flank (i+1),
# indexed in AMINO_ACIDS order (A C D E F G H I K L M N P Q R S T V W Y).
#
# Primary sources:
# - Asn: Robinson & Robinson, Molecular Clocks (2004), Table 6-2 (p. 82;
#   adapted from PNAS 2001, 98:944-949 and J. Pept. Res. 2004, 63:426-436;
#   18x18 canonical grid incl. measured Asn-Pro half-lives 1,550-12,000 d;
#   isosteric substitutions N->D and Q->E). Verified against published column
#   means and SEMs (0/18 errors; fixes openvax/topiary#1006).
# - Gln: Robinson, Robinson & Merrifield (2004), J. Pept. Res. 63(5):426-436
#   and Molecular Clocks (2004), Table 6-3 (p. 83; 18x18 grid; isosteric
#   substitutions N->D and Q->E; 0/18 column mean/SEM errors).
# ---------------------------------------------------------------------------
_ROBINSON_ASN_ROWS: tuple[tuple[float, ...], ...] = (
    (22.5, 63.7, 31.9, 74.1, 65.6, 1.05, 9.3, 300.0, 55.9, 124.0, 59.2, 31.9, 7370.0, 74.1, 62.4, 14.9, 43.5, 254.0, 130.0, 73.9),  # A
    (26.4, 46.0, 30.6, 48.3, 73.9, 1.14, 10.8, 304.0, 46.6, 119.0, 64.5, 30.6, 1550.0, 48.3, 83.1, 19.0, 48.7, 229.0, 111.0, 83.9),  # C
    (24.0, 54.1, 29.4, 46.8, 70.1, 1.53, 9.7, 298.0, 75.9, 111.0, 57.3, 29.4, 11800.0, 46.8, 87.2, 17.0, 52.4, 241.0, 80.3, 70.4),  # D
    (25.8, 44.2, 32.0, 60.3, 70.2, 1.45, 9.0, 279.0, 77.8, 130.0, 59.6, 32.0, 8860.0, 60.3, 80.9, 16.4, 36.8, 268.0, 98.4, 94.5),  # E
    (24.2, 46.5, 27.4, 62.4, 69.5, 1.15, 10.2, 287.0, 58.2, 118.0, 58.6, 27.4, 7990.0, 62.4, 61.2, 18.1, 39.0, 203.0, 102.0, 75.1),  # F
    (21.1, 40.6, 28.0, 73.9, 64.0, 1.03, 9.2, 287.0, 48.2, 104.0, 50.4, 28.0, 7170.0, 73.9, 57.8, 11.8, 39.8, 224.0, 77.1, 63.6),  # G
    (24.6, 43.9, 31.2, 69.4, 72.1, 1.14, 10.7, 327.0, 50.2, 116.0, 63.1, 31.2, 8440.0, 69.4, 48.9, 15.7, 47.2, 247.0, 95.4, 82.3),  # H
    (25.9, 52.7, 33.8, 58.6, 61.5, 1.26, 11.5, 384.0, 64.4, 154.0, 58.8, 33.8, 11600.0, 58.6, 66.4, 14.5, 46.3, 295.0, 86.7, 79.3),  # I
    (23.6, 49.0, 34.0, 72.5, 70.1, 1.02, 10.5, 313.0, 53.5, 119.0, 60.9, 34.0, 4940.0, 72.5, 57.4, 15.6, 58.1, 246.0, 98.1, 96.7),  # K
    (25.1, 53.5, 32.1, 56.7, 72.4, 1.08, 10.7, 391.0, 60.1, 155.0, 62.6, 32.1, 10500.0, 56.7, 62.1, 16.7, 46.1, 294.0, 74.5, 75.7),  # L
    (22.1, 49.6, 26.4, 72.4, 61.9, 1.04, 10.2, 275.0, 60.4, 113.0, 56.9, 26.4, 9300.0, 72.4, 58.8, 15.2, 43.6, 211.0, 92.7, 74.0),  # M
    (24.0, 54.1, 29.4, 46.8, 70.1, 1.53, 9.7, 298.0, 75.9, 111.0, 57.3, 29.4, 11800.0, 46.8, 87.2, 17.0, 52.4, 241.0, 80.3, 70.4),  # N
    (31.8, 60.0, 48.6, 92.0, 100.0, 1.18, 12.8, 455.0, 67.8, 181.0, 78.4, 48.6, 6590.0, 92.0, 72.9, 18.9, 63.1, 364.0, 122.0, 114.0),  # P
    (25.8, 44.2, 32.0, 60.3, 70.2, 1.45, 9.0, 279.0, 77.8, 130.0, 59.6, 32.0, 8860.0, 60.3, 80.9, 16.4, 36.8, 268.0, 98.4, 94.5),  # Q
    (24.4, 50.5, 34.7, 68.3, 68.3, 1.0, 10.0, 311.0, 49.6, 128.0, 74.4, 34.7, 5790.0, 68.3, 67.4, 14.3, 50.7, 247.0, 127.0, 90.0),  # R
    (24.1, 60.2, 30.3, 59.7, 52.2, 0.96, 9.0, 285.0, 55.5, 110.0, 54.9, 30.3, 7060.0, 59.7, 59.7, 15.1, 45.7, 233.0, 76.8, 64.7),  # S
    (24.6, 55.5, 27.9, 60.8, 76.4, 1.04, 9.6, 279.0, 57.6, 110.0, 47.6, 27.9, 6290.0, 60.8, 51.2, 17.1, 50.0, 237.0, 72.5, 80.6),  # T
    (27.5, 63.2, 33.5, 64.8, 66.6, 1.23, 10.2, 366.0, 63.8, 154.0, 65.7, 33.5, 8030.0, 64.8, 67.4, 18.2, 49.9, 291.0, 88.9, 79.2),  # V
    (30.7, 83.1, 43.6, 75.7, 71.1, 1.75, 11.3, 286.0, 59.4, 133.0, 64.2, 43.6, 12000.0, 75.7, 73.9, 15.5, 38.9, 226.0, 135.0, 92.6),  # W
    (24.3, 48.6, 28.4, 41.0, 58.0, 1.49, 10.2, 306.0, 55.1, 118.0, 64.3, 28.4, 9830.0, 41.0, 56.9, 11.9, 38.1, 241.0, 120.0, 70.6),  # Y
)

_ROBINSON_GLN_ROWS: tuple[tuple[float, ...], ...] = (
    (5300.0, 1900.0, 7400.0, 7300.0, 7500.0, 610.0, 5500.0, 6200.0, 5700.0, 6100.0, 4400.0, 7400.0, 9300.0, 7300.0, 7200.0, 5200.0, 5100.0, 6400.0, 14000.0, 10000.0),  # A
    (4100.0, 800.0, 6100.0, 5600.0, 6500.0, 560.0, 4200.0, 4900.0, 4400.0, 4800.0, 3200.0, 6100.0, 7100.0, 5600.0, 5100.0, 3800.0, 3500.0, 5000.0, 9100.0, 7900.0),  # C
    (7100.0, 2100.0, 8400.0, 8200.0, 8500.0, 800.0, 2500.0, 6400.0, 4600.0, 6200.0, 5200.0, 8400.0, 11000.0, 8200.0, 5200.0, 6200.0, 5400.0, 6600.0, 17000.0, 13000.0),  # D
    (7100.0, 2100.0, 8300.0, 8200.0, 8400.0, 750.0, 2500.0, 4200.0, 4600.0, 4300.0, 5200.0, 8300.0, 10000.0, 8200.0, 5200.0, 6100.0, 5400.0, 6400.0, 17000.0, 13000.0),  # E
    (6300.0, 2000.0, 8200.0, 8100.0, 8200.0, 660.0, 6200.0, 6400.0, 6200.0, 6400.0, 5100.0, 8200.0, 10000.0, 8100.0, 7200.0, 5900.0, 5300.0, 7100.0, 16000.0, 12000.0),  # F
    (5900.0, 1900.0, 7600.0, 7300.0, 7600.0, 650.0, 5900.0, 6300.0, 6000.0, 6200.0, 4500.0, 7600.0, 10000.0, 7300.0, 7200.0, 5700.0, 5200.0, 6500.0, 15000.0, 12000.0),  # G
    (7200.0, 2200.0, 5600.0, 5800.0, 8600.0, 850.0, 7200.0, 6700.0, 4000.0, 6600.0, 5200.0, 5600.0, 11000.0, 5800.0, 4500.0, 6300.0, 5500.0, 6800.0, 18000.0, 14000.0),  # H
    (6200.0, 2000.0, 8100.0, 7700.0, 8100.0, 620.0, 6100.0, 6500.0, 6100.0, 6300.0, 5100.0, 8100.0, 10000.0, 7700.0, 7200.0, 5800.0, 5300.0, 7100.0, 16000.0, 12000.0),  # I
    (4300.0, 1000.0, 5900.0, 5400.0, 7000.0, 650.0, 6100.0, 5400.0, 4000.0, 5300.0, 4000.0, 5900.0, 7700.0, 5400.0, 2300.0, 4200.0, 4100.0, 5700.0, 10000.0, 8800.0),  # K
    (6000.0, 2000.0, 7800.0, 7400.0, 8000.0, 670.0, 6100.0, 6500.0, 6100.0, 6300.0, 4800.0, 7800.0, 10000.0, 7400.0, 7200.0, 5800.0, 5300.0, 6800.0, 16000.0, 12000.0),  # L
    (4400.0, 900.0, 6200.0, 5800.0, 6600.0, 600.0, 4400.0, 5000.0, 4600.0, 5000.0, 3500.0, 6200.0, 7300.0, 5800.0, 5100.0, 4100.0, 3800.0, 5000.0, 9400.0, 8200.0),  # M
    (7100.0, 2100.0, 8400.0, 8200.0, 8500.0, 800.0, 2500.0, 6400.0, 4600.0, 6200.0, 5200.0, 8400.0, 11000.0, 8200.0, 5200.0, 6200.0, 5400.0, 6600.0, 17000.0, 13000.0),  # N
    (4700.0, 1600.0, 7200.0, 6800.0, 7300.0, 630.0, 5200.0, 6000.0, 5500.0, 5800.0, 4500.0, 7200.0, 8900.0, 6800.0, 6400.0, 4600.0, 4600.0, 6200.0, 13000.0, 10000.0),  # P
    (7100.0, 2100.0, 8300.0, 8200.0, 8400.0, 750.0, 2500.0, 4200.0, 4600.0, 4300.0, 5200.0, 8300.0, 10000.0, 8200.0, 5200.0, 6100.0, 5400.0, 6400.0, 17000.0, 13000.0),  # Q
    (4400.0, 1000.0, 5900.0, 5400.0, 7100.0, 660.0, 4900.0, 5500.0, 4000.0, 5400.0, 4100.0, 5900.0, 8100.0, 5400.0, 2300.0, 4300.0, 4200.0, 5800.0, 11000.0, 9200.0),  # R
    (6400.0, 2100.0, 8200.0, 8100.0, 8300.0, 700.0, 6500.0, 5900.0, 6300.0, 6100.0, 5100.0, 8200.0, 10000.0, 8100.0, 7200.0, 6000.0, 5400.0, 6800.0, 17000.0, 13000.0),  # S
    (4300.0, 1000.0, 6300.0, 5900.0, 6800.0, 670.0, 4500.0, 5300.0, 4800.0, 5200.0, 3700.0, 6300.0, 7500.0, 5900.0, 5100.0, 4200.0, 4000.0, 5100.0, 9700.0, 8400.0),  # T
    (4500.0, 1300.0, 7000.0, 6500.0, 7200.0, 640.0, 5000.0, 5600.0, 5200.0, 5500.0, 4200.0, 7000.0, 8500.0, 6500.0, 6100.0, 4400.0, 4300.0, 5900.0, 12000.0, 9700.0),  # V
    (7400.0, 2300.0, 8800.0, 8500.0, 8600.0, 850.0, 7500.0, 8000.0, 7600.0, 7900.0, 5300.0, 8800.0, 11000.0, 8500.0, 8300.0, 6500.0, 5600.0, 8200.0, 19000.0, 14000.0),  # W
    (7300.0, 2200.0, 8600.0, 8300.0, 8700.0, 850.0, 7400.0, 7900.0, 7500.0, 7800.0, 5300.0, 8600.0, 11000.0, 8300.0, 8100.0, 6400.0, 5600.0, 8000.0, 18000.0, 14000.0),  # Y
)


# ---------------------------------------------------------------------------
# Open CamSol/Zyggregator-inspired intrinsic solubility residue propensity
# (unit-standardized from open Wimley-White octanol, neutral charge magnitude,
# and Chou-Fasman alpha/beta scales; does not use proprietary CamSol Table S3
# coefficients).
# ---------------------------------------------------------------------------
def _build_intrinsic_solubility_scale() -> dict[str, float]:
    def _z(table: dict[str, float]) -> dict[str, float]:
        vals = np.array([table[aa] for aa in AMINO_ACIDS], dtype=np.float64)
        mu = float(vals.mean())
        sd = float(vals.std())
        return {aa: (table[aa] - mu) / sd for aa in AMINO_ACIDS}

    z_oct = _z(WIMLEY_WHITE_OCTANOL)
    z_alpha = _z(CHOU_FASMAN_ALPHA)
    z_beta = _z(CHOU_FASMAN_BETA)
    raw = {
        aa: (
            z_oct[aa]
            + (0.5 if aa in "DEKR" else 0.0)
            + 0.5 * z_alpha[aa]
            - 0.5 * z_beta[aa]
        )
        for aa in AMINO_ACIDS
    }
    vals = np.array([raw[aa] for aa in AMINO_ACIDS], dtype=np.float64)
    mu = float(vals.mean())
    sd = float(vals.std())
    return {aa: (raw[aa] - mu) / sd for aa in AMINO_ACIDS}


INTRINSIC_SOLUBILITY_RESIDUE: dict[str, float] = _build_intrinsic_solubility_scale()
# Gaussian gatekeeper kernel exp(-d^2 / 200) for d in [-5..5] (Sormanni et al. 2015 Eq. 2)
GATEKEEPER_GAUSS_WEIGHTS = np.array(
    [np.exp(-(d * d) / 200.0) for d in range(-5, 6)],
    dtype=np.float64,
)
GATEKEEPER_GAUSS_WEIGHTS.flags.writeable = False


# ---------------------------------------------------------------------------
# Contiguous read-only NumPy LUTs aligned to ENCODED_AMINO_ACIDS (len 28)
# ---------------------------------------------------------------------------


def _make_lut(table: dict[str, float], default: float = 0.0) -> np.ndarray:
    arr = np.full(LUT_SIZE, default, dtype=np.float64)
    for aa, val in table.items():
        idx = AMINO_ACID_INDEX.get(aa)
        if idx is not None:
            arr[idx] = float(val)
    arr.flags.writeable = False
    return arr


KD_LUT = _make_lut(KD_HYDROPATHY)
LEGACY_CHARGE_LUT = _make_lut(LEGACY_CHARGE)
RESIDUE_MASS_LUT = _make_lut(RESIDUE_MASS, default=np.nan)
JANIN_LUT = _make_lut(JANIN_BURIAL)
HOPP_WOODS_LUT = _make_lut(HOPP_WOODS)
WW_INTERFACE_LUT = _make_lut(WIMLEY_WHITE_INTERFACE)
WW_OCTANOL_LUT = _make_lut(WIMLEY_WHITE_OCTANOL)
EISENBERG_LUT = _make_lut(EISENBERG_HYDROPHOBICITY)
CF_ALPHA_LUT = _make_lut(CHOU_FASMAN_ALPHA)
CF_BETA_LUT = _make_lut(CHOU_FASMAN_BETA)
CF_TURN_LUT = _make_lut(CHOU_FASMAN_TURN)
AGGRESCAN_A3V_LUT = _make_lut(AGGRESCAN_A3V)
GUO_HPLC_LUT = _make_lut(GUO_HPLC_RETENTION)
BOMAN_LUT = _make_lut(BOMAN_SCALE)
CHOTHIA_VOLUME_LUT = _make_lut(CHOTHIA_VOLUME)
GRANTHAM_POLARITY_LUT = _make_lut(GRANTHAM_POLARITY)
CALIS_SCALE_LUT = _make_lut(CALIS_IMMUNOSCALE, default=np.nan)
CALIS_WEIGHT_LUT = np.asarray(CALIS_IMMUNOWEIGHT, dtype=np.float64)
CALIS_WEIGHT_LUT.flags.writeable = False
INTRINSIC_SOLUBILITY_LUT = _make_lut(INTRINSIC_SOLUBILITY_RESIDUE)

# Gatekeeper sign charge: +1 for K/R, -1 for D/E, 0 otherwise
GATEKEEPER_CHARGE_LUT = _make_lut({"K": 1.0, "R": 1.0, "D": -1.0, "E": -1.0})

# Alternating H/P hydrophobic membership: {A, V, I, L, M, F, W, Y} -> 1, else 0
HP_HYDROPHOBIC_LUT = np.zeros(LUT_SIZE, dtype=np.int8)
for _aa in "AVILMFWY":
    HP_HYDROPHOBIC_LUT[AMINO_ACID_INDEX[_aa]] = 1
HP_HYDROPHOBIC_LUT.flags.writeable = False

# DIWV 28x28 lookup (non-standard pairs default to 1.0 matching ExPASy ProtParam)
DIWV_LUT = np.ones((LUT_SIZE, LUT_SIZE), dtype=np.float64)
for _pair, _val in DIWV.items():
    DIWV_LUT[AMINO_ACID_INDEX[_pair[0]], AMINO_ACID_INDEX[_pair[1]]] = float(_val)
DIWV_LUT.flags.writeable = False

# Mergler Asp-Xaa aspartimide weight LUT indexed by the C-terminal partner Xaa (len 28)
ASPARTIMIDE_XAA_LUT = np.zeros(LUT_SIZE, dtype=np.float64)
for _pair, _weight in ASPARTIMIDE_WEIGHTS.items():
    ASPARTIMIDE_XAA_LUT[AMINO_ACID_INDEX[_pair[1]]] = float(_weight)
ASPARTIMIDE_XAA_LUT.flags.writeable = False

# Robinson & Robinson 20x20 matrices (also padded to 28x28 mapping non-standard
# flanks to glycine G = index 5 so unknown flanks never crash or silently drop)
ROBINSON_ASN_MATRIX = np.asarray(_ROBINSON_ASN_ROWS, dtype=np.float64)
ROBINSON_ASN_MATRIX.flags.writeable = False
ROBINSON_GLN_MATRIX = np.asarray(_ROBINSON_GLN_ROWS, dtype=np.float64)
ROBINSON_GLN_MATRIX.flags.writeable = False

_G_IDX = AMINO_ACID_INDEX["G"]
ROBINSON_ASN_LUT = np.empty((LUT_SIZE, LUT_SIZE), dtype=np.float64)
ROBINSON_GLN_LUT = np.empty((LUT_SIZE, LUT_SIZE), dtype=np.float64)
for _r in range(LUT_SIZE):
    _rr = _r if _r < 20 else _G_IDX
    for _c in range(LUT_SIZE):
        _cc = _c if _c < 20 else _G_IDX
        ROBINSON_ASN_LUT[_r, _c] = ROBINSON_ASN_MATRIX[_rr, _cc]
        ROBINSON_GLN_LUT[_r, _c] = ROBINSON_GLN_MATRIX[_rr, _cc]
ROBINSON_ASN_LUT.flags.writeable = False
ROBINSON_GLN_LUT.flags.writeable = False

# ASCII 256-byte LUT mapping raw bytes -> 0..27 (case-insensitive)
ASCII_TO_CODE_LUT = np.full(256, UNKNOWN_AMINO_ACID_INDEX, dtype=np.int8)
for _ch, _idx in AMINO_ACID_INDEX.items():
    ASCII_TO_CODE_LUT[ord(_ch.upper())] = _idx
    ASCII_TO_CODE_LUT[ord(_ch.lower())] = _idx
ASCII_TO_CODE_LUT.flags.writeable = False

# ---------------------------------------------------------------------------
# Calibrated sequence-intrinsic models & WALTZ 6x20 PSSM (JSON package data)
# ---------------------------------------------------------------------------

_MODELS_JSON_PATH = Path(__file__).resolve().parent / "peptide_property_models.json"


@lru_cache(maxsize=1)
def load_property_models() -> dict[str, Any]:
    """Load the checksummed JSON artifact containing WALTZ PSSM and calibrated logistic models."""
    return json.loads(_MODELS_JSON_PATH.read_text(encoding="utf-8"))


def property_model_metadata() -> dict[str, Any]:
    """Return provenance, source events, conditioning populations, and CV metrics for calibrated property models.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``schema_version``, ``source_release``,
        ``generator``, ``consumer``, ``retired_models``, ``waltz_6mer_pssm``
        summary metrics, and per-model training/calibration events,
        conditioning populations, DOIs, feature lists, cross-validation
        metrics, and explicit ``target_calibration`` status.
    """
    raw = load_property_models()
    waltz = raw["waltz_6mer_pssm"]

    def _model_entry(spec: dict[str, Any]) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "description": spec["description"],
            "doi": spec["doi"],
            "n_train": spec["n_train"],
            "n_positive": spec["n_positive"],
            "regularization_l2": spec["regularization_l2"],
            "cv_auroc": spec["cv_auroc"],
            "cv_pr_auc": spec["cv_pr_auc"],
            "cv_brier": spec["cv_brier"],
            "features": list(spec["features"]),
        }
        optional_fields = (
            "positive_rate",
            "inverse_regularization_C",
            "cv_average_precision",
            "cv_ece",
            "training_event",
            "calibration_event",
            "population",
            "conditioning_population",
            "source_id",
            "transfer_proxy",
            "target_calibration",
            "transfer",
            "row_exclusions",
            "feature_policy",
            "missing_values",
            "training",
            "model_schema",
        )
        for key in optional_fields:
            if key in spec:
                val = spec[key]
                entry[key] = dict(val) if isinstance(val, dict) else val
        return entry

    result: dict[str, Any] = {
        "schema_version": raw["schema_version"],
        "source_release": dict(raw["source_release"]),
        "waltz_6mer_pssm": {
            "description": waltz["description"],
            "doi": waltz["doi"],
            "n_train": waltz["n_train"],
            "n_positive": waltz["n_positive"],
            "cv_auroc": waltz["cv_auroc"],
            "cv_pr_auc": waltz["cv_pr_auc"],
            "apr_threshold": waltz["apr_threshold"],
        },
        "models": {
            name: _model_entry(spec)
            for name, spec in raw["models"].items()
        },
    }
    for top_key in ("generator", "consumer", "retired_models"):
        if top_key in raw:
            result[top_key] = dict(raw[top_key])
    return result


def _build_waltz_lut() -> tuple[np.ndarray, float]:
    raw = load_property_models()["waltz_6mer_pssm"]
    alphabet = raw["alphabet"]
    matrix = raw["matrix"]
    lut = np.zeros((6, LUT_SIZE), dtype=np.float64)
    for pos in range(6):
        for col_idx, aa in enumerate(alphabet):
            lut[pos, AMINO_ACID_INDEX[aa]] = float(matrix[pos][col_idx])
    lut.flags.writeable = False
    return lut, float(raw["apr_threshold"])


WALTZ_PSSM_LUT, WALTZ_APR_THRESHOLD = _build_waltz_lut()


__all__ = [
    "AGGRESCAN_A3V",
    "AGGRESCAN_A3V_LUT",
    "AGGRESCAN_HOTSPOT_THRESHOLD",
    "AGGRESCAN_MIN_HOTSPOT_LEN",
    "ASCII_TO_CODE_LUT",
    "ASPARTIMIDE_WEIGHTS",
    "ASPARTIMIDE_XAA_LUT",
    "BOMAN_LUT",
    "BOMAN_SCALE",
    "CALIS_IMMUNOSCALE",
    "CALIS_IMMUNOWEIGHT",
    "CALIS_SCALE_LUT",
    "CALIS_WEIGHT_LUT",
    "CF_ALPHA_LUT",
    "CF_BETA_LUT",
    "CF_TURN_LUT",
    "CHOTHIA_VOLUME",
    "CHOTHIA_VOLUME_LUT",
    "CHOU_FASMAN_ALPHA",
    "CHOU_FASMAN_BETA",
    "CHOU_FASMAN_TURN",
    "DIWV",
    "DIWV_LUT",
    "EISENBERG_HYDROPHOBICITY",
    "EISENBERG_LUT",
    "ENCODED_AMINO_ACIDS",
    "GATEKEEPER_CHARGE_LUT",
    "GATEKEEPER_GAUSS_WEIGHTS",
    "GRANTHAM_POLARITY",
    "GRANTHAM_POLARITY_LUT",
    "GUO_HPLC_LUT",
    "GUO_HPLC_RETENTION",
    "HOPP_WOODS",
    "HOPP_WOODS_LUT",
    "HP_HYDROPHOBIC_LUT",
    "INTRINSIC_SOLUBILITY_LUT",
    "INTRINSIC_SOLUBILITY_RESIDUE",
    "IUPAC_MASS",
    "JANIN_BURIAL",
    "JANIN_LUT",
    "KD_HYDROPATHY",
    "KD_LUT",
    "LEGACY_CHARGE",
    "LEGACY_CHARGE_LUT",
    "LUT_SIZE",
    "PKA_C_TERM",
    "PKA_NEGATIVE",
    "PKA_N_TERM",
    "PKA_POSITIVE",
    "RESIDUE_MASS",
    "RESIDUE_MASS_LUT",
    "ROBINSON_ASN_LUT",
    "ROBINSON_ASN_MATRIX",
    "ROBINSON_GLN_LUT",
    "ROBINSON_GLN_MATRIX",
    "WALTZ_APR_THRESHOLD",
    "WALTZ_PSSM_LUT",
    "WATER_MASS_DA",
    "WIMLEY_WHITE_INTERFACE",
    "WIMLEY_WHITE_OCTANOL",
    "WW_INTERFACE_LUT",
    "WW_OCTANOL_LUT",
    "load_property_models",
    "property_model_metadata",
]
