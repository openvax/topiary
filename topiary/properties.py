"""Peptide-intrinsic amino-acid properties — charge, hydrophobicity,
aromaticity, mass, and a handful of manufacturability /
immunogenicity heuristics. Every property is a pure function of the
peptide string, with no external dependencies.

Three entry points:

* :func:`peptide_properties` computes property values for a single
  peptide string and returns a dict (no DataFrame allocation overhead).
* :func:`add_peptide_properties` writes property values as new
  columns on a predictions DataFrame.
* The module-level :class:`~topiary.ranking.PeptideProperty`
  singletons (``Charge``, ``Aromaticity``, ``Hydrophobicity``,
  ``MolecularWeight``, …) are DSL nodes — drop them into ranking
  expressions alongside :class:`~topiary.Affinity` /
  :class:`~topiary.Presentation` fields::

      from topiary import Affinity, Presentation
      from topiary.properties import Aromaticity, Charge

      score = (
          0.5 * (1 - Affinity.value.norm(mean=500, std=200))
          + 0.3 * Presentation.score.norm(mean=0.5, std=0.3)
          + 0.1 * Aromaticity.clip(lo=0, hi=3)
          - 0.1 * abs(Charge)
      )

The DSL nodes always recompute from the ``peptide`` column. They do
not read columns previously written by
:func:`add_peptide_properties` — if performance matters and you've
already materialized them, reference the columns directly through
:class:`~topiary.Column`.
"""

# ---------------------------------------------------------------------------
# Amino acid property tables
# ---------------------------------------------------------------------------

# Kyte-Doolittle hydrophobicity scale
_KD_HYDRO = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

# Net charge at pH 7.4 (simple model: K,R = +1; D,E = -1; H ≈ +0.1)
_CHARGE = {
    "K": 1.0, "R": 1.0, "H": 0.1, "D": -1.0, "E": -1.0,
}

# IUPAC average amino acid molecular weights (Da; free amino acids, with
# H2O = 18.015 Da subtracted per peptide bond in _scalar_molecular_weight).
_MASS = {
    "A": 89.09, "R": 174.20, "N": 132.12, "D": 133.10, "C": 121.16,
    "Q": 146.15, "E": 147.13, "G": 75.07, "H": 155.16, "I": 131.17,
    "L": 131.17, "K": 146.19, "M": 149.21, "F": 165.19, "P": 115.13,
    "S": 105.09, "T": 119.12, "W": 204.23, "Y": 181.19, "V": 117.15,
}
# Extended residue weights including selenocysteine (U = 168.05 Da) for AA21
# proteomes while keeping _MASS strictly aligned with the 20 IUPAC residues (#980).
_RESIDUE_MASS = {**_MASS, "U": 168.05}

# Complete 400-entry Dipeptide Instability Weight Values (DIWV) from
# Guruprasad, Reddy & Pandit (1990), Protein Engineering 4(2):155-161,
# Table 2, matching ExPASy ProtParam and Biopython ProtParamData.DIWV.
# Non-standard dipeptides (e.g. containing X) default to the neutral 1.0 weight.
_DIWV = {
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

# TCR-facing positions for MHC-I peptides (0-indexed)
_TCR_POSITIONS = {
    8: [3, 4, 5, 6],       # 8-mer: p4-p7
    9: [3, 4, 5, 7],       # 9-mer: p4,p5,p6,p8
    10: [3, 4, 5, 6, 8],   # 10-mer: p4-p7,p9
    11: [3, 4, 5, 6, 7, 9],  # 11-mer: p4-p8,p10
}

_DIFFICULT_NTERM = {"Q", "E", "C"}


# ---------------------------------------------------------------------------
# Per-peptide computation functions (operate on a single string)
# ---------------------------------------------------------------------------


def _sum_lookup(peptide, table):
    peptide = peptide.upper()
    return sum((table.get(c, 0.0) for c in peptide), 0.0)


def _mean_lookup(peptide, table):
    if not peptide:
        return 0.0
    return _sum_lookup(peptide, table) / len(peptide)


def _max_window_mean(peptide, table, window=7):
    """Max mean of a sliding window across the peptide."""
    peptide = peptide.upper()
    if len(peptide) <= window:
        return _mean_lookup(peptide, table)
    values = [table.get(c, 0.0) for c in peptide]
    window_sum = sum(values[:window])
    best = window_sum / window
    for i in range(1, len(values) - window + 1):
        window_sum += values[i + window - 1] - values[i - 1]
        best = max(best, window_sum / window)
    return best


def _instability_index(peptide):
    """Guruprasad instability index (>40 = unstable)."""
    peptide = peptide.upper()
    if len(peptide) < 2:
        return 0.0
    total = sum(_DIWV.get(peptide[i:i+2], 1.0) for i in range(len(peptide) - 1))
    return (10.0 / len(peptide)) * total


def _tcr_residues(peptide):
    """Extract TCR-facing residues for MHC-I peptides."""
    peptide = peptide.upper()
    positions = _TCR_POSITIONS.get(len(peptide))
    if positions is None:
        return None
    return "".join(peptide[i] for i in positions if i < len(peptide))


def _scalar_charge(peptide):
    return _sum_lookup(peptide, _CHARGE)


def _scalar_hydrophobicity(peptide):
    return _mean_lookup(peptide, _KD_HYDRO)


def _scalar_aromaticity(peptide):
    up = peptide.upper()
    return up.count("F") + up.count("W") + up.count("Y")


def _scalar_molecular_weight(peptide):
    if not peptide:
        return 0.0
    up = peptide.upper()
    total = 0.0
    for aa in up:
        mass = _RESIDUE_MASS.get(aa)
        if mass is None:
            return float("nan")
        total += mass
    # Sum of residue masses minus (n-1) water molecules lost in peptide bonds
    return total - 18.015 * (len(up) - 1)


def _scalar_cysteine_count(peptide):
    return peptide.upper().count("C")


def _scalar_max_7mer_hydrophobicity(peptide):
    return _max_window_mean(peptide, _KD_HYDRO, 7)


def _scalar_cterm_7mer_hydrophobicity(peptide):
    return _mean_lookup(peptide[-7:], _KD_HYDRO)


def _scalar_difficult_nterm(peptide):
    return bool(peptide) and peptide[0].upper() in _DIFFICULT_NTERM


def _scalar_c_terminal_cysteine(peptide):
    return peptide.upper().endswith("C")


def _scalar_c_terminal_proline(peptide):
    return peptide.upper().endswith("P")


def _scalar_difficult_cterm(peptide):
    return _scalar_c_terminal_cysteine(peptide) or _scalar_c_terminal_proline(peptide)


def _scalar_n_terminal_asparagine(peptide):
    return peptide.upper().startswith("N")


def _scalar_n_terminal_methionine(peptide):
    return peptide.upper().startswith("M")


def _scalar_asp_pro_bonds(peptide):
    return peptide.upper().count("DP")


def _scalar_tcr_charge(peptide):
    residues = _tcr_residues(peptide)
    return _sum_lookup(residues, _CHARGE) if residues else float("nan")


def _scalar_tcr_aromaticity(peptide):
    residues = _tcr_residues(peptide)
    if not residues:
        return float("nan")
    return residues.count("F") + residues.count("W") + residues.count("Y")


def _scalar_tcr_hydrophobicity(peptide):
    residues = _tcr_residues(peptide)
    return _mean_lookup(residues, _KD_HYDRO) if residues else float("nan")


# ---------------------------------------------------------------------------
# Unified null- and empty-safe Series dispatch (#877)
# ---------------------------------------------------------------------------


def _factorize_peptides(peptides):
    """Factorize a peptide Series once and validate unique non-null strings (#983)."""
    import pandas as pd

    codes, uniques = pd.factorize(peptides, sort=False)
    unique_list = uniques.tolist()
    if not isinstance(peptides.dtype, pd.StringDtype):
        for item in unique_list:
            if not isinstance(item, str):
                raise TypeError(
                    f"Expected string or null peptide values, got {type(item).__name__}."
                )
    has_nulls = bool((codes < 0).any())
    all_null = len(unique_list) == 0
    return codes, unique_list, has_nulls, all_null


def _eval_property_on_factorized(
    codes,
    unique_list,
    index,
    scalar_fn,
    *,
    kind: str,
    vectorized_fn=None,
    has_nulls: bool,
    all_null: bool,
    upper_series=None,
):
    """Evaluate a property once per unique peptide and scatter back via *codes* (#983)."""
    import numpy as np
    import pandas as pd

    n = len(codes)
    if n == 0:
        empty_dtype = {"float": "float64", "int": "int64", "bool": "bool"}[kind]
        return pd.Series([], index=index, dtype=empty_dtype)
    if all_null:
        if kind == "bool":
            return pd.Series([pd.NA] * n, index=index, dtype="boolean")
        return pd.Series(np.nan, index=index, dtype="float64")

    if vectorized_fn is not None:
        if upper_series is None:
            upper_series = pd.Series(unique_list, dtype="str").str.upper()
        unique_computed = vectorized_fn(upper_series).to_numpy()
    else:
        unique_computed = [scalar_fn(p) for p in unique_list]

    if not has_nulls:
        target_dtype = {"float": "float64", "int": "int64", "bool": "bool"}[kind]
        unique_arr = np.asarray(unique_computed, dtype=target_dtype)
        return pd.Series(unique_arr[codes], index=index, dtype=target_dtype)

    valid_mask = codes >= 0
    if kind == "bool":
        unique_arr = np.asarray([bool(v) for v in unique_computed], dtype=object)
        raw_bool = np.full(n, pd.NA, dtype=object)
        raw_bool[valid_mask] = unique_arr[codes[valid_mask]]
        return pd.Series(raw_bool, index=index, dtype="boolean")

    unique_arr = np.asarray(unique_computed, dtype=float)
    raw_float = np.full(n, np.nan, dtype=float)
    raw_float[valid_mask] = unique_arr[codes[valid_mask]]
    return pd.Series(raw_float, index=index, dtype="float64")


def _series_property(
    peptides,
    scalar_fn,
    *,
    kind: str,
    vectorized_fn=None,
):
    """Evaluate a peptide property over a Series with uniform null/empty handling.

    - Empty Series return a properly typed empty Series (``float64`` / ``int64`` /
      ``bool``) regardless of the input Series' dtype.
    - Series with no nulls return exact ``float64`` / ``int64`` / ``bool`` values
      matching :func:`peptide_properties`.
    - Series containing nulls (``None``, ``NaN``, ``pd.NA``) evaluate only non-null
      strings and return ``NaN`` (``float64``) for numeric/count properties and
      ``pd.NA`` (nullable ``boolean``) for boolean properties.
    """
    import pandas as pd

    if len(peptides) == 0:
        empty_dtype = {"float": "float64", "int": "int64", "bool": "bool"}[kind]
        return pd.Series([], index=peptides.index, dtype=empty_dtype)
    codes, unique_list, has_nulls, all_null = _factorize_peptides(peptides)
    return _eval_property_on_factorized(
        codes,
        unique_list,
        peptides.index,
        scalar_fn,
        kind=kind,
        vectorized_fn=vectorized_fn,
        has_nulls=has_nulls,
        all_null=all_null,
    )


# ---------------------------------------------------------------------------
# Property registry
# ---------------------------------------------------------------------------


def _compute_charge(peptides):
    return _series_property(peptides, _scalar_charge, kind="float")


def _compute_hydrophobicity(peptides):
    return _series_property(peptides, _scalar_hydrophobicity, kind="float")


def _compute_aromaticity(peptides):
    return _series_property(
        peptides,
        _scalar_aromaticity,
        kind="int",
        vectorized_fn=lambda s: s.str.count("[FWY]"),
    )


def _compute_molecular_weight(peptides):
    return _series_property(peptides, _scalar_molecular_weight, kind="float")


def _compute_cysteine_count(peptides):
    return _series_property(
        peptides,
        _scalar_cysteine_count,
        kind="int",
        vectorized_fn=lambda s: s.str.count("C"),
    )


def _compute_instability_index(peptides):
    return _series_property(peptides, _instability_index, kind="float")


def _compute_max_7mer_hydrophobicity(peptides):
    return _series_property(peptides, _scalar_max_7mer_hydrophobicity, kind="float")


def _compute_cterm_7mer_hydrophobicity(peptides):
    return _series_property(peptides, _scalar_cterm_7mer_hydrophobicity, kind="float")


def _compute_difficult_nterm(peptides):
    return _series_property(
        peptides,
        _scalar_difficult_nterm,
        kind="bool",
        vectorized_fn=lambda s: s.str[0].isin(_DIFFICULT_NTERM),
    )


def _compute_c_terminal_cysteine(peptides):
    return _series_property(
        peptides,
        _scalar_c_terminal_cysteine,
        kind="bool",
        vectorized_fn=lambda s: s.str[-1].eq("C"),
    )


def _compute_c_terminal_proline(peptides):
    return _series_property(
        peptides,
        _scalar_c_terminal_proline,
        kind="bool",
        vectorized_fn=lambda s: s.str[-1].eq("P"),
    )


def _compute_difficult_cterm(peptides):
    return _series_property(
        peptides,
        _scalar_difficult_cterm,
        kind="bool",
        vectorized_fn=lambda s: s.str[-1].isin({"C", "P"}),
    )


def _compute_n_terminal_asparagine(peptides):
    return _series_property(
        peptides,
        _scalar_n_terminal_asparagine,
        kind="bool",
        vectorized_fn=lambda s: s.str[0].eq("N"),
    )


def _compute_n_terminal_methionine(peptides):
    return _series_property(
        peptides,
        _scalar_n_terminal_methionine,
        kind="bool",
        vectorized_fn=lambda s: s.str[0].eq("M"),
    )


def _compute_asp_pro_bonds(peptides):
    return _series_property(
        peptides,
        _scalar_asp_pro_bonds,
        kind="int",
        vectorized_fn=lambda s: s.str.count("DP"),
    )


def _compute_tcr_charge(peptides):
    return _series_property(peptides, _scalar_tcr_charge, kind="float")


def _compute_tcr_aromaticity(peptides):
    return _series_property(peptides, _scalar_tcr_aromaticity, kind="float")


def _compute_tcr_hydrophobicity(peptides):
    return _series_property(peptides, _scalar_tcr_hydrophobicity, kind="float")


_VALID_GROUPS = frozenset({"core", "manufacturability", "immunogenicity"})

# Property name -> (compute function, groups it belongs to)
_PROPERTIES = {
    "charge":                    (_compute_charge, {"core", "manufacturability", "immunogenicity"}),
    "hydrophobicity":            (_compute_hydrophobicity, {"core", "manufacturability", "immunogenicity"}),
    "aromaticity":               (_compute_aromaticity, {"core", "manufacturability", "immunogenicity"}),
    "molecular_weight":          (_compute_molecular_weight, {"core", "manufacturability", "immunogenicity"}),
    "cysteine_count":            (_compute_cysteine_count, {"manufacturability"}),
    "instability_index":         (_compute_instability_index, {"manufacturability"}),
    "max_7mer_hydrophobicity":   (_compute_max_7mer_hydrophobicity, {"manufacturability"}),
    "cterm_7mer_hydrophobicity": (_compute_cterm_7mer_hydrophobicity, {"manufacturability"}),
    "difficult_nterm":           (_compute_difficult_nterm, {"manufacturability"}),
    "difficult_cterm":           (_compute_difficult_cterm, {"manufacturability"}),
    "c_terminal_cysteine":       (_compute_c_terminal_cysteine, {"manufacturability"}),
    "c_terminal_proline":        (_compute_c_terminal_proline, {"manufacturability"}),
    "n_terminal_asparagine":     (_compute_n_terminal_asparagine, {"manufacturability"}),
    "n_terminal_methionine":     (_compute_n_terminal_methionine, {"manufacturability"}),
    "asp_pro_bonds":             (_compute_asp_pro_bonds, {"manufacturability"}),
    "tcr_charge":                (_compute_tcr_charge, {"immunogenicity"}),
    "tcr_aromaticity":           (_compute_tcr_aromaticity, {"immunogenicity"}),
    "tcr_hydrophobicity":        (_compute_tcr_hydrophobicity, {"immunogenicity"}),
}

_SCALAR_PROPERTIES = {
    "charge":                    _scalar_charge,
    "hydrophobicity":            _scalar_hydrophobicity,
    "aromaticity":               _scalar_aromaticity,
    "molecular_weight":          _scalar_molecular_weight,
    "cysteine_count":            _scalar_cysteine_count,
    "instability_index":         _instability_index,
    "max_7mer_hydrophobicity":   _scalar_max_7mer_hydrophobicity,
    "cterm_7mer_hydrophobicity": _scalar_cterm_7mer_hydrophobicity,
    "difficult_nterm":           _scalar_difficult_nterm,
    "difficult_cterm":           _scalar_difficult_cterm,
    "c_terminal_cysteine":       _scalar_c_terminal_cysteine,
    "c_terminal_proline":        _scalar_c_terminal_proline,
    "n_terminal_asparagine":     _scalar_n_terminal_asparagine,
    "n_terminal_methionine":     _scalar_n_terminal_methionine,
    "asp_pro_bonds":             _scalar_asp_pro_bonds,
    "tcr_charge":                _scalar_tcr_charge,
    "tcr_aromaticity":           _scalar_tcr_aromaticity,
    "tcr_hydrophobicity":        _scalar_tcr_hydrophobicity,
}


def _resolve_property_names(groups=None, include=None):
    """Validate and expand property selection shared by scalar and DataFrame doors."""
    if include is not None:
        names = list(include)
        bad = [n for n in names if n not in _PROPERTIES]
        if bad:
            raise ValueError(
                f"Unknown properties: {bad}. "
                f"Available: {sorted(_PROPERTIES.keys())}"
            )
        return names
    if groups is not None:
        group_set = set(groups)
        bad_groups = sorted(group_set - _VALID_GROUPS)
        if bad_groups:
            raise ValueError(
                f"Unknown groups: {bad_groups}. "
                f"Available: core, manufacturability, immunogenicity"
            )
        return [
            name for name, (_, prop_groups) in _PROPERTIES.items()
            if prop_groups & group_set
        ]
    return list(_PROPERTIES.keys())


def available_properties():
    """Return dict of property_name -> set of groups it belongs to."""
    return {name: groups for name, (_, groups) in _PROPERTIES.items()}


def peptide_properties(
    peptide,
    groups=None,
    include=None,
    prefix="",
):
    """Compute amino acid properties for a single peptide sequence.

    Scalar counterpart to :func:`add_peptide_properties` for per-peptide
    call sites (for example, vaccine-peptide manufacturability scoring)
    that need the same property definitions without allocating a
    single-row DataFrame.

    Parameters
    ----------
    peptide : str
        Peptide amino acid sequence. An empty string returns ``0.0`` /
        ``0`` / ``False`` for biophysical and manufacturability
        properties and ``NaN`` for MHC-I TCR-facing properties, matching
        :func:`add_peptide_properties`.
    groups : iterable of str, optional
        Named property groups: ``"core"``, ``"manufacturability"``,
        ``"immunogenicity"``. If ``None`` and ``include`` is ``None``,
        computes all registered properties.
    include : iterable of str, optional
        Specific property names to compute. Overrides ``groups``.
    prefix : str, optional
        Prefix for output dictionary keys (e.g. ``"wt_"`` for WT
        peptides).

    Returns
    -------
    dict[str, float | int | bool]
        Mapping from ``prefix + property_name`` to its scalar value.

    Raises
    ------
    TypeError
        If ``peptide`` is not a ``str``.
    ValueError
        If ``include`` names an unknown property or ``groups`` names an
        unknown group.
    """
    if not isinstance(peptide, str):
        raise TypeError(
            f"peptide must be a str, got {type(peptide).__name__}. "
            "For a DataFrame of peptides, use add_peptide_properties()."
        )
    names = _resolve_property_names(groups=groups, include=include)
    if prefix:
        return {prefix + name: _SCALAR_PROPERTIES[name](peptide) for name in names}
    return {name: _SCALAR_PROPERTIES[name](peptide) for name in names}


_PROPERTY_SPECS = {
    "charge":                    (_scalar_charge, "float", None),
    "hydrophobicity":            (_scalar_hydrophobicity, "float", None),
    "aromaticity":               (_scalar_aromaticity, "int", lambda s: s.str.count("[FWY]")),
    "molecular_weight":          (_scalar_molecular_weight, "float", None),
    "cysteine_count":            (_scalar_cysteine_count, "int", lambda s: s.str.count("C")),
    "instability_index":         (_instability_index, "float", None),
    "max_7mer_hydrophobicity":   (_scalar_max_7mer_hydrophobicity, "float", None),
    "cterm_7mer_hydrophobicity": (_scalar_cterm_7mer_hydrophobicity, "float", None),
    "difficult_nterm":           (_scalar_difficult_nterm, "bool", lambda s: s.str[0].isin(_DIFFICULT_NTERM)),
    "difficult_cterm":           (_scalar_difficult_cterm, "bool", lambda s: s.str[-1].isin({"C", "P"})),
    "c_terminal_cysteine":       (_scalar_c_terminal_cysteine, "bool", lambda s: s.str[-1].eq("C")),
    "c_terminal_proline":        (_scalar_c_terminal_proline, "bool", lambda s: s.str[-1].eq("P")),
    "n_terminal_asparagine":     (_scalar_n_terminal_asparagine, "bool", lambda s: s.str[0].eq("N")),
    "n_terminal_methionine":     (_scalar_n_terminal_methionine, "bool", lambda s: s.str[0].eq("M")),
    "asp_pro_bonds":             (_scalar_asp_pro_bonds, "int", lambda s: s.str.count("DP")),
    "tcr_charge":                (_scalar_tcr_charge, "float", None),
    "tcr_aromaticity":           (_scalar_tcr_aromaticity, "float", None),
    "tcr_hydrophobicity":        (_scalar_tcr_hydrophobicity, "float", None),
}


def add_peptide_properties(
    df,
    groups=None,
    include=None,
    peptide_column="peptide",
    prefix="",
):
    """Add amino acid property columns to a predictions DataFrame.

    Null cells in ``peptide_column`` (for example missing ``wt_peptide`` on
    frameshift or fusion rows) yield ``NaN`` for numeric/count properties
    and ``pd.NA`` (nullable ``boolean``) for boolean flags. Empty
    DataFrames return properly typed empty columns.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a column with peptide sequences.

    groups : list of str, optional
        Named property groups: ``"core"``, ``"manufacturability"``,
        ``"immunogenicity"``. If None and include is None, computes all.

    include : list of str, optional
        Specific property names to compute. Overrides groups.

    peptide_column : str
        Column containing peptide sequences (default ``"peptide"``).

    prefix : str
        Prefix for output column names (e.g. ``"wt_"`` for WT peptides).

    Returns
    -------
    pd.DataFrame
        Copy with new property columns added.
    """
    import pandas as pd

    if peptide_column not in df.columns:
        raise ValueError(
            f"Column {peptide_column!r} not found. "
            f"Available: {sorted(df.columns)}"
        )

    names = _resolve_property_names(groups=groups, include=include)

    df = df.copy()
    peptides = df[peptide_column]
    if len(peptides) == 0:
        for name in names:
            _, kind, _ = _PROPERTY_SPECS[name]
            empty_dtype = {"float": "float64", "int": "int64", "bool": "bool"}[kind]
            df[prefix + name] = pd.Series([], index=peptides.index, dtype=empty_dtype)
        return df

    # Factorize and validate unique peptides once across all requested properties (#983).
    codes, unique_list, has_nulls, all_null = _factorize_peptides(peptides)
    upper_series = (
        pd.Series(unique_list, dtype="str").str.upper()
        if not all_null
        and any(_PROPERTY_SPECS[name][2] is not None for name in names)
        else None
    )
    for name in names:
        scalar_fn, kind, vec_fn = _PROPERTY_SPECS[name]
        df[prefix + name] = _eval_property_on_factorized(
            codes,
            unique_list,
            peptides.index,
            scalar_fn,
            kind=kind,
            vectorized_fn=vec_fn,
            has_nulls=has_nulls,
            all_null=all_null,
            upper_series=upper_series,
        )

    return df


# ---------------------------------------------------------------------------
# DSL singletons — one per registered property. Pulling the compute fn
# from _PROPERTIES (rather than passing it explicitly) keeps singletons
# in lockstep with the registry: rename a key here and the singleton
# fails loudly at import time instead of silently using a stale fn.
# ---------------------------------------------------------------------------


def _singleton(name):
    # Imported after _PROPERTIES is defined so cold-importing topiary.properties
    # before topiary.ranking does not trigger a circular import (#671).
    from .ranking.nodes import PeptideProperty

    return PeptideProperty(name, _PROPERTIES[name][0])


Charge = _singleton("charge")
Hydrophobicity = _singleton("hydrophobicity")
Aromaticity = _singleton("aromaticity")
MolecularWeight = _singleton("molecular_weight")
CysteineCount = _singleton("cysteine_count")
InstabilityIndex = _singleton("instability_index")
Max7merHydrophobicity = _singleton("max_7mer_hydrophobicity")
Cterm7merHydrophobicity = _singleton("cterm_7mer_hydrophobicity")
DifficultNterm = _singleton("difficult_nterm")
DifficultCterm = _singleton("difficult_cterm")
CTerminalCysteine = _singleton("c_terminal_cysteine")
CTerminalProline = _singleton("c_terminal_proline")
NTerminalAsparagine = _singleton("n_terminal_asparagine")
NTerminalMethionine = _singleton("n_terminal_methionine")
AspProBonds = _singleton("asp_pro_bonds")
TcrCharge = _singleton("tcr_charge")
TcrAromaticity = _singleton("tcr_aromaticity")
TcrHydrophobicity = _singleton("tcr_hydrophobicity")
