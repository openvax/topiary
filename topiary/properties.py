"""Peptide-intrinsic, process-agnostic amino-acid properties.

Every property in this module is a pure function of a single amino-acid string
(``peptide: str -> float | int | bool``) covering 164 descriptors across ten
named groups:

* ``"core"`` — length, mass, optical UV280 extinction, entropy/complexity,
  aliphatic index, residue-class fractions, plus legacy charge/hydrophobicity/
  aromaticity.
* ``"composition"`` — full 20-element amino acid fraction vector
  (``aa_fraction_A`` .. ``aa_fraction_Y``).
* ``"charge"`` — exact Lehninger Henderson-Hasselbalch net charge at pH
  5.5/7.0/7.4/8.5, isoelectric point (``isoelectric_point``), Das & Pappu
  (2013) charge patterning ``charge_patterning_kappa``, ``max_uncharged_run``,
  ``boman_index``, and legacy ``charge``.
* ``"hydrophobicity"`` — Kyte-Doolittle window profiles (5/7/10/15-mer),
  Janin (1979) burial free energy, Hopp-Woods (1981), Wimley-White (1996)
  interface and octanol transfer free energies, Eisenberg (1982/1984)
  hydrophobicity and alpha/beta hydrophobic moments, Guo (1986) RP-HPLC
  retention index, Chothia (1984) residue volume, and Grantham (1974) polarity.
* ``"aggregation"`` — Chou-Fasman (1978) conformational propensities,
  alternating H-P / beta-branched / steric / Pro-Pro / poly-Arg motifs,
  WALTZ-DB 2.0 / CPAD 2.0 6-mer PSSM & APR count, open intrinsic solubility
  profile, and Conchillo-Sole (2007) AGGRESCAN ``a3v`` / ``a4v`` hotspots.
* ``"spps_chemistry"`` — process-agnostic SPPS on-resin terminal flags,
  DKP motifs, Mergler (2003) aspartimide counts and cycle exposure,
  glutarimide, chiral-sensitive Cys/His counts, Trp-Arg co-occurrence, and
  pseudoproline sites.
* ``"manufacturability"`` — backward-compatible synthesis-screening group
  combining ``"spps_chemistry"``, legacy core/hydrophobicity/stability fields
  (``charge``, ``hydrophobicity``, ``aromaticity``, ``molecular_weight``,
  ``instability_index``, ``max_7mer_hydrophobicity``,
  ``cterm_7mer_hydrophobicity``, ``asp_pro_bonds``).
* ``"stability"`` — Guruprasad (1990) 400-entry ``DIWV`` instability index,
  acid-labile ``DP``/``EP`` bonds, exact Robinson & Robinson (2001/2004)
  400-Asn and 400-Gln deamidation half-lives and total hazard, oxidation-prone
  counts, unpaired/vicinal cysteines, and N-terminal DPP4 motif.
* ``"immunogenicity"`` — MHC-I TCR-facing biophysical descriptors and
  Calis et al. (2013) position-weighted immunogenicity score (plus legacy
  core fields).
* ``"predicted"`` — lightweight L2-regularized sequence probability models
  calibrated on open ``pepsynth`` v0.5.0 (model schema 2.0) source assays
  (``on_resin_aggregation_prob``, ``solution_aggregation_prob``,
  ``protected_insolubility_prob``, ``ambient_batch_failure_prob``,
  ``jpt_spot_unrecovered_prob``, ``crg_filtered_absence_prob``,
  ``aqueous_21d_degradation_prob``). Every score is conditioned on its source
  assay event and population; clinical/GMP target calibration is unestablished.

Three entry points:

* :func:`peptide_properties` computes property values for a single peptide
  string and returns a dict (single-pass, zero DataFrame allocation overhead).
* :func:`add_peptide_properties` writes property values as new columns on a
  predictions DataFrame, automatically accelerating large batches via a single
  fused Parakeet kernel when ``len(unique_peptides) >= 256``.
* Module-level :class:`~topiary.ranking.PeptideProperty` singletons
  (``Charge``, ``Hydrophobicity``, ``IsoelectricPoint``, ``JaninIndex``, …)
  drop directly into Topiary ranking expressions.
"""

from __future__ import annotations

from typing import Any

from .property_kernels import (
    PARAKEET_PROPERTIES_THRESHOLD,
    PROPERTY_GROUPS,
    PROPERTY_INDEX,
    PROPERTY_KINDS,
    PROPERTY_ORDER,
    PROPERTY_SECTIONS,
    VALID_PROPERTY_GROUPS,
    PropertiesBackend,
    cast_scalar_value,
    compute_properties_batch,
    compute_properties_scalar_array,
    isoelectric_point,
    net_charge_at_ph,
    sections_for_names,
)
from . import property_tables as _property_tables
from .property_tables import property_model_metadata

# Backward-compatible module constants used by existing tests and callers.
_DIWV = _property_tables.DIWV
_MASS = _property_tables.IUPAC_MASS
_KD_HYDRO = _property_tables.KD_HYDROPATHY
_CHARGE = _property_tables.LEGACY_CHARGE
_RESIDUE_MASS = _property_tables.RESIDUE_MASS
_TCR_POSITIONS = {
    8: [3, 4, 5, 6],
    9: [3, 4, 5, 7],
    10: [3, 4, 5, 6, 8],
    11: [3, 4, 5, 6, 7, 9],
}
_DIFFICULT_NTERM = {"Q", "E", "C"}
_VALID_GROUPS = VALID_PROPERTY_GROUPS


# ---------------------------------------------------------------------------
# Unified null- and empty-safe Series dispatch (#877, #983, #996)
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


def _scatter_column(unique_col, codes, index, *, kind: str, has_nulls: bool, all_null: bool):
    """Scatter one evaluated unique-peptide column back onto the original Series index."""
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

    if not has_nulls:
        if kind == "bool":
            arr = unique_col != 0.0
            return pd.Series(arr[codes], index=index, dtype="bool")
        if kind == "int":
            arr = unique_col.astype(np.int64)
            return pd.Series(arr[codes], index=index, dtype="int64")
        arr = np.asarray(unique_col, dtype=np.float64)
        return pd.Series(arr[codes], index=index, dtype="float64")

    valid_mask = codes >= 0
    if kind == "bool":
        unique_arr = np.asarray([bool(v != 0.0) for v in unique_col], dtype=object)
        raw_bool = np.full(n, pd.NA, dtype=object)
        raw_bool[valid_mask] = unique_arr[codes[valid_mask]]
        return pd.Series(raw_bool, index=index, dtype="boolean")

    unique_arr = np.asarray(unique_col, dtype=np.float64)
    raw_float = np.full(n, np.nan, dtype=np.float64)
    raw_float[valid_mask] = unique_arr[codes[valid_mask]]
    return pd.Series(raw_float, index=index, dtype="float64")


def _make_scalar_fn(name: str):
    slot = PROPERTY_INDEX[name]
    kind = PROPERTY_KINDS[name]
    mask = sections_for_names((name,))

    def _scalar(peptide: str):
        vec = compute_properties_scalar_array(peptide, section_mask=mask)
        return cast_scalar_value(float(vec[slot]), kind)

    _scalar.__name__ = f"_scalar_{name}"
    return _scalar


def _make_series_fn(name: str):
    kind = PROPERTY_KINDS[name]

    def _compute(peptides, *, backend: PropertiesBackend = "auto"):
        import pandas as pd

        if len(peptides) == 0:
            empty_dtype = {"float": "float64", "int": "int64", "bool": "bool"}[kind]
            return pd.Series([], index=peptides.index, dtype=empty_dtype)
        codes, unique_list, has_nulls, all_null = _factorize_peptides(peptides)
        if all_null:
            return _scatter_column(
                None, codes, peptides.index, kind=kind, has_nulls=has_nulls, all_null=True
            )
        mat = compute_properties_batch(unique_list, (name,), backend=backend)
        return _scatter_column(
            mat[:, 0], codes, peptides.index, kind=kind, has_nulls=has_nulls, all_null=False
        )

    _compute.__name__ = f"_compute_{name}"
    return _compute


# Property registries (single source of truth derived from PROPERTY_ORDER)
_PROPERTIES: dict[str, tuple[Any, set[str]]] = {
    name: (_make_series_fn(name), set(PROPERTY_GROUPS[name]))
    for name in PROPERTY_ORDER
}
_SCALAR_PROPERTIES: dict[str, Any] = {
    name: _make_scalar_fn(name)
    for name in PROPERTY_ORDER
}
_PROPERTIES_BY_LOWER: dict[str, str] = {
    name.lower(): name for name in PROPERTY_ORDER
}


def resolve_property(name: str) -> tuple[str, Any] | None:
    """Resolve a case-insensitive property name to ``(canonical_name, compute_fn)``.

    Returns ``None`` if *name* is not a registered peptide property.
    """
    canonical = _PROPERTIES_BY_LOWER.get(name.lower())
    if canonical is None:
        return None
    return canonical, _PROPERTIES[canonical][0]


def _resolve_property_names(groups=None, include=None) -> list[str]:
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
                f"Available: {', '.join(sorted(_VALID_GROUPS))}"
            )
        return [
            name for name, (_, prop_groups) in _PROPERTIES.items()
            if prop_groups & group_set
        ]
    return list(_PROPERTIES.keys())


def available_properties() -> dict[str, set[str]]:
    """Return dict mapping each registered property name to the set of groups it belongs to."""
    return {name: set(groups) for name, (_, groups) in _PROPERTIES.items()}


def peptide_properties(
    peptide: str,
    groups=None,
    include=None,
    prefix: str = "",
) -> dict[str, float | int | bool]:
    """Compute amino acid properties for a single peptide sequence.

    Single-pass scalar counterpart to :func:`add_peptide_properties` with zero
    DataFrame allocation overhead.

    Parameters
    ----------
    peptide : str
        Peptide amino acid sequence. An empty string returns ``0.0`` / ``0`` /
        ``False`` for biophysical and SPPS counters, ``7.0`` for
        ``isoelectric_point``, ``inf`` for deamidation half-lives, and ``NaN``
        for MHC-I TCR/Calis and calibrated probability models — matching
        :func:`add_peptide_properties`.
    groups : iterable of str, optional
        Named property groups (``"core"``, ``"composition"``, ``"charge"``,
        ``"hydrophobicity"``, ``"aggregation"``, ``"spps_chemistry"``,
        ``"manufacturability"``, ``"stability"``, ``"immunogenicity"``,
        ``"predicted"``). If ``None`` and ``include`` is ``None``, computes
        all registered properties.
    include : iterable of str, optional
        Specific property names to compute. Overrides ``groups``.
    prefix : str, optional
        Prefix for output dictionary keys (e.g. ``"wt_"`` for WT peptides).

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
    if not names:
        return {}
    mask = sections_for_names(names)
    vec = compute_properties_scalar_array(peptide, section_mask=mask)
    if prefix:
        return {
            prefix + name: cast_scalar_value(float(vec[PROPERTY_INDEX[name]]), PROPERTY_KINDS[name])
            for name in names
        }
    return {
        name: cast_scalar_value(float(vec[PROPERTY_INDEX[name]]), PROPERTY_KINDS[name])
        for name in names
    }


def add_peptide_properties(
    df,
    groups=None,
    include=None,
    peptide_column: str = "peptide",
    prefix: str = "",
    *,
    backend: PropertiesBackend = "auto",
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
    groups : iterable of str, optional
        Named property groups (``"core"``, ``"composition"``, ``"charge"``,
        ``"hydrophobicity"``, ``"aggregation"``, ``"spps_chemistry"``,
        ``"manufacturability"``, ``"stability"``, ``"immunogenicity"``,
        ``"predicted"``). If None and include is None, computes all.
    include : iterable of str, optional
        Specific property names to compute. Overrides groups.
    peptide_column : str, default ``"peptide"``
        Column containing peptide sequences.
    prefix : str, default ``""``
        Prefix for output column names (e.g. ``"wt_"`` for WT peptides).
    backend : {"auto", "parakeet", "numpy"}, default ``"auto"``
        Batch computation backend. ``"auto"`` uses the fused multi-threaded
        Parakeet kernel when ``len(unique_peptides) >= 256`` and a native
        Parakeet backend is available, falling back transparently to the
        single-pass Python/NumPy engine otherwise.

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
    if backend not in ("auto", "parakeet", "numpy"):
        raise ValueError(
            f"backend must be 'auto', 'parakeet', or 'numpy'; got {backend!r}."
        )

    df = df.copy()
    peptides = df[peptide_column]
    if len(peptides) == 0:
        new_cols = {
            prefix + name: pd.Series(
                [],
                index=peptides.index,
                dtype={"float": "float64", "int": "int64", "bool": "bool"}[PROPERTY_KINDS[name]],
            )
            for name in names
        }
        return _attach_columns(df, new_cols)

    codes, unique_list, has_nulls, all_null = _factorize_peptides(peptides)
    if all_null:
        new_cols = {
            prefix + name: _scatter_column(
                None,
                codes,
                peptides.index,
                kind=PROPERTY_KINDS[name],
                has_nulls=has_nulls,
                all_null=True,
            )
            for name in names
        }
        return _attach_columns(df, new_cols)

    mat = compute_properties_batch(unique_list, names, backend=backend)
    new_cols = {
        prefix + name: _scatter_column(
            mat[:, col_idx],
            codes,
            peptides.index,
            kind=PROPERTY_KINDS[name],
            has_nulls=has_nulls,
            all_null=False,
        )
        for col_idx, name in enumerate(names)
    }
    return _attach_columns(df, new_cols)


def _attach_columns(df, new_cols: dict[str, Any]):
    """Attach *new_cols* to *df* in a single block-consolidated step without fragmentation."""
    import pandas as pd

    if not new_cols:
        return df
    existing = set(df.columns)
    added = {}
    for col_name, series in new_cols.items():
        if col_name in existing:
            df[col_name] = series
        else:
            added[col_name] = series
    if not added:
        return df
    out = pd.concat([df, pd.DataFrame(added, index=df.index)], axis=1)
    if df.attrs:
        out.attrs = dict(df.attrs)
    return out


# ---------------------------------------------------------------------------
# DSL singletons — one per registered property, built directly from _PROPERTIES.
# ---------------------------------------------------------------------------


def _singleton(name: str):
    # Imported after _PROPERTIES is defined so cold-importing topiary.properties
    # before topiary.ranking does not trigger a circular import (#671).
    from .ranking.nodes import PeptideProperty

    return PeptideProperty(name, _PROPERTIES[name][0])


# Core & composition
Charge = _singleton("charge")
Hydrophobicity = _singleton("hydrophobicity")
Aromaticity = _singleton("aromaticity")
MolecularWeight = _singleton("molecular_weight")
Length = _singleton("length")
ExtinctionCoeffReduced = _singleton("extinction_coeff_reduced")
ExtinctionCoeffOxidized = _singleton("extinction_coeff_oxidized")
ShannonEntropy = _singleton("shannon_entropy")
UniqueAaCount = _singleton("unique_aa_count")
MaxHomopolymerRun = _singleton("max_homopolymer_run")
AliphaticIndex = _singleton("aliphatic_index")
AromaticFraction = _singleton("aromatic_fraction")
HydrophobicFraction = _singleton("hydrophobic_fraction")
PolarUnchargedFraction = _singleton("polar_uncharged_fraction")
PositiveFraction = _singleton("positive_fraction")
NegativeFraction = _singleton("negative_fraction")
ChargedFraction = _singleton("charged_fraction")
ProlineFraction = _singleton("proline_fraction")
GlycineFraction = _singleton("glycine_fraction")
ProlineGlycineFraction = _singleton("proline_glycine_fraction")
BetaBranchedFraction = _singleton("beta_branched_fraction")
TinyFraction = _singleton("tiny_fraction")
BulkyFraction = _singleton("bulky_fraction")

AaFractionA = _singleton("aa_fraction_A")
AaFractionC = _singleton("aa_fraction_C")
AaFractionD = _singleton("aa_fraction_D")
AaFractionE = _singleton("aa_fraction_E")
AaFractionF = _singleton("aa_fraction_F")
AaFractionG = _singleton("aa_fraction_G")
AaFractionH = _singleton("aa_fraction_H")
AaFractionI = _singleton("aa_fraction_I")
AaFractionK = _singleton("aa_fraction_K")
AaFractionL = _singleton("aa_fraction_L")
AaFractionM = _singleton("aa_fraction_M")
AaFractionN = _singleton("aa_fraction_N")
AaFractionP = _singleton("aa_fraction_P")
AaFractionQ = _singleton("aa_fraction_Q")
AaFractionR = _singleton("aa_fraction_R")
AaFractionS = _singleton("aa_fraction_S")
AaFractionT = _singleton("aa_fraction_T")
AaFractionV = _singleton("aa_fraction_V")
AaFractionW = _singleton("aa_fraction_W")
AaFractionY = _singleton("aa_fraction_Y")

# Electrochemistry, pI & charge patterning
NetChargePh7 = _singleton("net_charge_ph7")
NetChargePh74 = _singleton("net_charge_ph74")
NetChargePh55 = _singleton("net_charge_ph55")
NetChargePh85 = _singleton("net_charge_ph85")
NetChargePerResidue = _singleton("net_charge_per_residue")
AbsNetChargePerResidue = _singleton("abs_net_charge_per_residue")
IsoelectricPoint = _singleton("isoelectric_point")
DistanceFromNeutralPi = _singleton("distance_from_neutral_pi")
ChargePatterningKappa = _singleton("charge_patterning_kappa")
MaxUnchargedRun = _singleton("max_uncharged_run")
BomanIndex = _singleton("boman_index")

# Hydrophobicity, burial, amphipathicity & windows
Max7merHydrophobicity = _singleton("max_7mer_hydrophobicity")
Cterm7merHydrophobicity = _singleton("cterm_7mer_hydrophobicity")
Max5merHydrophobicity = _singleton("max_5mer_hydrophobicity")
Min7merHydrophobicity = _singleton("min_7mer_hydrophobicity")
Nterm7merHydrophobicity = _singleton("nterm_7mer_hydrophobicity")
Cterm5merHydrophobicity = _singleton("cterm_5mer_hydrophobicity")
Cterm10merHydrophobicity = _singleton("cterm_10mer_hydrophobicity")
Cterm15merHydrophobicity = _singleton("cterm_15mer_hydrophobicity")
JaninIndex = _singleton("janin_index")
JaninSum = _singleton("janin_sum")
Cterm15merJanin = _singleton("cterm_15mer_janin")
HoppWoodsMean = _singleton("hopp_woods_mean")
Max6merHoppWoods = _singleton("max_6mer_hopp_woods")
WimleyWhiteInterface = _singleton("wimley_white_interface")
WimleyWhiteOctanol = _singleton("wimley_white_octanol")
EisenbergHydrophobicity = _singleton("eisenberg_hydrophobicity")
HydrophobicMomentAlpha = _singleton("hydrophobic_moment_alpha")
HydrophobicMomentBeta = _singleton("hydrophobic_moment_beta")
HplcRetentionIndex = _singleton("hplc_retention_index")
MeanResidueVolume = _singleton("mean_residue_volume")
GranthamPolarity = _singleton("grantham_polarity")

# Secondary structure, steric hindrance & aggregation
AlphaHelixPropensity = _singleton("alpha_helix_propensity")
BetaSheetPropensity = _singleton("beta_sheet_propensity")
BetaTurnPropensity = _singleton("beta_turn_propensity")
Max7merBetaSheetPropensity = _singleton("max_7mer_beta_sheet_propensity")
Cterm15merBetaSheetPropensity = _singleton("cterm_15mer_beta_sheet_propensity")
MaxAlternatingHpRun = _singleton("max_alternating_hp_run")
MaxBetaBranchedRun = _singleton("max_beta_branched_run")
BetaBranchedPairCount = _singleton("beta_branched_pair_count")
StericallyHinderedPairCount = _singleton("sterically_hindered_pair_count")
ProlinePairCount = _singleton("proline_pair_count")
MaxArginineRun = _singleton("max_arginine_run")
Max6merWaltzScore = _singleton("max_6mer_waltz_score")
AmyloidAprCount = _singleton("amyloid_apr_count")
IntrinsicSolubilityScore = _singleton("intrinsic_solubility_score")
Min7merIntrinsicSolubility = _singleton("min_7mer_intrinsic_solubility")
AggrescanA3vMean = _singleton("aggrescan_a3v_mean")
AggrescanMax5mer = _singleton("aggrescan_max_5mer")
AggrescanMax7mer = _singleton("aggrescan_max_7mer")
AggrescanA4vMean = _singleton("aggrescan_a4v_mean")
AggrescanHotspotCount = _singleton("aggrescan_hotspot_count")

# SPPS chemistry & terminal flags
CysteineCount = _singleton("cysteine_count")
DifficultNterm = _singleton("difficult_nterm")
DifficultCterm = _singleton("difficult_cterm")
CTerminalCysteine = _singleton("c_terminal_cysteine")
CTerminalProline = _singleton("c_terminal_proline")
CTerminalProPro = _singleton("c_terminal_pro_pro")
CTerminalHistidine = _singleton("c_terminal_histidine")
CTerminalGlycine = _singleton("c_terminal_glycine")
CTerminalBetaBranched = _singleton("c_terminal_beta_branched")
CTerminalAcidic = _singleton("c_terminal_acidic")
PenultimateProline = _singleton("penultimate_proline")
CTerminalGlyGly = _singleton("c_terminal_gly_gly")
DkpProneCterm = _singleton("dkp_prone_cterm")
NTerminalAsparagine = _singleton("n_terminal_asparagine")
NTerminalMethionine = _singleton("n_terminal_methionine")
NTerminalGlutamine = _singleton("n_terminal_glutamine")
NTerminalGlutamate = _singleton("n_terminal_glutamate")
NTerminalCysteine = _singleton("n_terminal_cysteine")
NTerminalTryptophan = _singleton("n_terminal_tryptophan")
NTerminalProline = _singleton("n_terminal_proline")
NTerminalBetaBranched = _singleton("n_terminal_beta_branched")
AspGlyCount = _singleton("asp_gly_count")
AspSerCount = _singleton("asp_ser_count")
AspAsnCount = _singleton("asp_asn_count")
AspAspCount = _singleton("asp_asp_count")
AspAlaCount = _singleton("asp_ala_count")
AspArgCount = _singleton("asp_arg_count")
AspartimideMotifCount = _singleton("aspartimide_motif_count")
AspartimideCycleExposure = _singleton("aspartimide_cycle_exposure")
GlutarimideMotifCount = _singleton("glutarimide_motif_count")
HistidineCount = _singleton("histidine_count")
InternalCysteineCount = _singleton("internal_cysteine_count")
InternalHistidineCount = _singleton("internal_histidine_count")
ArginineCount = _singleton("arginine_count")
TrpArgCooccurrence = _singleton("trp_arg_cooccurrence")
PseudoprolineSiteCount = _singleton("pseudoproline_site_count")

# Stability
InstabilityIndex = _singleton("instability_index")
AspProBonds = _singleton("asp_pro_bonds")
GluProBonds = _singleton("glu_pro_bonds")
MinAsnDeamidationT50Days = _singleton("min_asn_deamidation_t50_days")
MinGlnDeamidationT50Days = _singleton("min_gln_deamidation_t50_days")
MinDeamidationHalfLifeDays = _singleton("min_deamidation_half_life_days")
DeamidationHazardSum = _singleton("deamidation_hazard_sum")
FastDeamidationSites = _singleton("fast_deamidation_sites")
AsnGlyCount = _singleton("asn_gly_count")
AsnSerCount = _singleton("asn_ser_count")
AsnThrCount = _singleton("asn_thr_count")
AsnHisCount = _singleton("asn_his_count")
MethionineCount = _singleton("methionine_count")
TryptophanCount = _singleton("tryptophan_count")
OxidationProneCount = _singleton("oxidation_prone_count")
OddCysteineCount = _singleton("odd_cysteine_count")
VicinalCysteineCount = _singleton("vicinal_cysteine_count")
Dpp4NtermMotif = _singleton("dpp4_nterm_motif")

# Immunogenicity & MHC-I TCR-facing
TcrCharge = _singleton("tcr_charge")
TcrAromaticity = _singleton("tcr_aromaticity")
TcrHydrophobicity = _singleton("tcr_hydrophobicity")
TcrJaninIndex = _singleton("tcr_janin_index")
TcrWimleyWhite = _singleton("tcr_wimley_white")
TcrBulkyCount = _singleton("tcr_bulky_count")
TcrPolarCount = _singleton("tcr_polar_count")
CalisImmunogenicityScore = _singleton("calis_immunogenicity_score")

# Calibrated sequence-intrinsic source-assay probability models
OnResinAggregationProb = _singleton("on_resin_aggregation_prob")
SolutionAggregationProb = _singleton("solution_aggregation_prob")
ProtectedInsolubilityProb = _singleton("protected_insolubility_prob")
AmbientBatchFailureProb = _singleton("ambient_batch_failure_prob")
JptSpotUnrecoveredProb = _singleton("jpt_spot_unrecovered_prob")
CrgFilteredAbsenceProb = _singleton("crg_filtered_absence_prob")
Aqueous21dDegradationProb = _singleton("aqueous_21d_degradation_prob")

__all__ = [
    "PARAKEET_PROPERTIES_THRESHOLD",
    "PROPERTY_GROUPS",
    "PROPERTY_INDEX",
    "PROPERTY_KINDS",
    "PROPERTY_ORDER",
    "PROPERTY_SECTIONS",
    "VALID_PROPERTY_GROUPS",
    "add_peptide_properties",
    "available_properties",
    "isoelectric_point",
    "net_charge_at_ph",
    "peptide_properties",
    "property_model_metadata",
    "resolve_property",
    # Singletons
    "Charge",
    "Hydrophobicity",
    "Aromaticity",
    "MolecularWeight",
    "Length",
    "ExtinctionCoeffReduced",
    "ExtinctionCoeffOxidized",
    "ShannonEntropy",
    "UniqueAaCount",
    "MaxHomopolymerRun",
    "AliphaticIndex",
    "AromaticFraction",
    "HydrophobicFraction",
    "PolarUnchargedFraction",
    "PositiveFraction",
    "NegativeFraction",
    "ChargedFraction",
    "ProlineFraction",
    "GlycineFraction",
    "ProlineGlycineFraction",
    "BetaBranchedFraction",
    "TinyFraction",
    "BulkyFraction",
    "AaFractionA",
    "AaFractionC",
    "AaFractionD",
    "AaFractionE",
    "AaFractionF",
    "AaFractionG",
    "AaFractionH",
    "AaFractionI",
    "AaFractionK",
    "AaFractionL",
    "AaFractionM",
    "AaFractionN",
    "AaFractionP",
    "AaFractionQ",
    "AaFractionR",
    "AaFractionS",
    "AaFractionT",
    "AaFractionV",
    "AaFractionW",
    "AaFractionY",
    "NetChargePh7",
    "NetChargePh74",
    "NetChargePh55",
    "NetChargePh85",
    "NetChargePerResidue",
    "AbsNetChargePerResidue",
    "IsoelectricPoint",
    "DistanceFromNeutralPi",
    "ChargePatterningKappa",
    "MaxUnchargedRun",
    "BomanIndex",
    "Max7merHydrophobicity",
    "Cterm7merHydrophobicity",
    "Max5merHydrophobicity",
    "Min7merHydrophobicity",
    "Nterm7merHydrophobicity",
    "Cterm5merHydrophobicity",
    "Cterm10merHydrophobicity",
    "Cterm15merHydrophobicity",
    "JaninIndex",
    "JaninSum",
    "Cterm15merJanin",
    "HoppWoodsMean",
    "Max6merHoppWoods",
    "WimleyWhiteInterface",
    "WimleyWhiteOctanol",
    "EisenbergHydrophobicity",
    "HydrophobicMomentAlpha",
    "HydrophobicMomentBeta",
    "HplcRetentionIndex",
    "MeanResidueVolume",
    "GranthamPolarity",
    "AlphaHelixPropensity",
    "BetaSheetPropensity",
    "BetaTurnPropensity",
    "Max7merBetaSheetPropensity",
    "Cterm15merBetaSheetPropensity",
    "MaxAlternatingHpRun",
    "MaxBetaBranchedRun",
    "BetaBranchedPairCount",
    "StericallyHinderedPairCount",
    "ProlinePairCount",
    "MaxArginineRun",
    "Max6merWaltzScore",
    "AmyloidAprCount",
    "IntrinsicSolubilityScore",
    "Min7merIntrinsicSolubility",
    "AggrescanA3vMean",
    "AggrescanMax5mer",
    "AggrescanMax7mer",
    "AggrescanA4vMean",
    "AggrescanHotspotCount",
    "CysteineCount",
    "DifficultNterm",
    "DifficultCterm",
    "CTerminalCysteine",
    "CTerminalProline",
    "CTerminalProPro",
    "CTerminalHistidine",
    "CTerminalGlycine",
    "CTerminalBetaBranched",
    "CTerminalAcidic",
    "PenultimateProline",
    "CTerminalGlyGly",
    "DkpProneCterm",
    "NTerminalAsparagine",
    "NTerminalMethionine",
    "NTerminalGlutamine",
    "NTerminalGlutamate",
    "NTerminalCysteine",
    "NTerminalTryptophan",
    "NTerminalProline",
    "NTerminalBetaBranched",
    "AspGlyCount",
    "AspSerCount",
    "AspAsnCount",
    "AspAspCount",
    "AspAlaCount",
    "AspArgCount",
    "AspartimideMotifCount",
    "AspartimideCycleExposure",
    "GlutarimideMotifCount",
    "HistidineCount",
    "InternalCysteineCount",
    "InternalHistidineCount",
    "ArginineCount",
    "TrpArgCooccurrence",
    "PseudoprolineSiteCount",
    "InstabilityIndex",
    "AspProBonds",
    "GluProBonds",
    "MinAsnDeamidationT50Days",
    "MinGlnDeamidationT50Days",
    "MinDeamidationHalfLifeDays",
    "DeamidationHazardSum",
    "FastDeamidationSites",
    "AsnGlyCount",
    "AsnSerCount",
    "AsnThrCount",
    "AsnHisCount",
    "MethionineCount",
    "TryptophanCount",
    "OxidationProneCount",
    "OddCysteineCount",
    "VicinalCysteineCount",
    "Dpp4NtermMotif",
    "TcrCharge",
    "TcrAromaticity",
    "TcrHydrophobicity",
    "TcrJaninIndex",
    "TcrWimleyWhite",
    "TcrBulkyCount",
    "TcrPolarCount",
    "CalisImmunogenicityScore",
    "OnResinAggregationProb",
    "SolutionAggregationProb",
    "ProtectedInsolubilityProb",
    "AmbientBatchFailureProb",
    "JptSpotUnrecoveredProb",
    "CrgFilteredAbsenceProb",
    "Aqueous21dDegradationProb",
]
