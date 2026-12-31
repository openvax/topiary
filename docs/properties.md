# Peptide Properties

Compute sequence-intrinsic, process-agnostic amino-acid properties on any
peptide string (`peptide: str -> float | int | bool`) and use them directly
in ranking expressions or downstream vaccine-selection pipelines such as
[Vaxrank](https://github.com/openvax/vaxrank).

Topiary covers 164 single-peptide descriptors across ten named groups, backed
by primary-literature lookup tables and a fused multi-threaded
[Parakeet](https://github.com/iskandr/parakeet) batch kernel. Whole-antigen
window selection, SPPS resin/coupling chemistry profiles, and multi-peptide
pooling remain in downstream libraries (`vaxrank`).

## Usage

### On a DataFrame

```python
from topiary import add_peptide_properties

# Add all 164 registered properties
df = add_peptide_properties(df)

# Named groups
df = add_peptide_properties(df, groups=["core", "charge", "spps_chemistry"])
df = add_peptide_properties(df, groups=["manufacturability"])

# Specific properties
df = add_peptide_properties(df, include=["isoelectric_point", "janin_index", "cysteine_count"])

# Properties for a comparison peptide (e.g. wildtype)
df = add_peptide_properties(df, peptide_column="wt_peptide", prefix="wt_")

# Explicit batch backend selection ("auto", "parakeet", or "numpy")
df = add_peptide_properties(df, backend="parakeet")
```

`add_peptide_properties` returns a new DataFrame with preserved `df.attrs` and
does not modify the input. Under `backend="auto"` (default), batches with at
least 2,048 unique peptides (or 256 once the kernel is warm) run through a
single fused Parakeet `@par.jit` pass over `parakeet.RaggedArray[uint8]`,
falling back transparently to the single-pass Python/NumPy engine for smaller
batches or environments without a native C compiler. Both backends agree within
`1e-12` across all 164 descriptors.

### On a single peptide

For per-peptide hot paths (for example vaccine-peptide window screening), call
`peptide_properties` directly without constructing a single-row DataFrame:

```python
from topiary import isoelectric_point, net_charge_at_ph, peptide_properties

props = peptide_properties("QAAAAAC", groups=["spps_chemistry"])
# {'cysteine_count': 1, 'difficult_nterm': True, 'c_terminal_cysteine': True, ...}

wt_props = peptide_properties("AAAAAAA", include=["charge", "hydrophobicity"], prefix="wt_")

# Parameterized Lehninger Henderson-Hasselbalch charge and pI (with optional terminal caps)
q_ac_nh2 = net_charge_at_ph("SIINFEKL", ph=7.4, n_term_acetylated=True, c_term_amidated=True)
pi_ac_nh2 = isoelectric_point("SIINFEKL", n_term_acetylated=True, c_term_amidated=True)
```

## Named groups

### `"core"` — length, mass, optical absorbance, complexity, and residue classes

| Column | Type | Definition / Primary Source |
|--------|------|-----------------------------|
| `charge` | `float` | Legacy simple pH 7.4 model (`K,R = +1`, `H = +0.1`, `D,E = -1`) |
| `hydrophobicity` | `float` | Mean Kyte & Doolittle (1982) hydropathy |
| `aromaticity` | `int` | Count of aromatic residues (`F, W, Y`) |
| `molecular_weight` | `float` | IUPAC average residue mass (including selenocysteine `U = 168.05 Da`) minus `(n - 1) * 18.015 Da` |
| `length` | `int` | Peptide length `len(peptide)` |
| `extinction_coeff_reduced` | `float` | Pace et al. (1995) molar extinction at 280 nm: `5500 * n_W + 1490 * n_Y` |
| `extinction_coeff_oxidized` | `float` | Pace et al. (1995) with disulfides: `5500 * n_W + 1490 * n_Y + 125 * (n_C // 2)` |
| `shannon_entropy` | `float` | Residue Shannon entropy in bits (`-sum(f_a * log2(f_a))`) |
| `unique_aa_count` | `int` | Number of distinct amino acids in the sequence |
| `max_homopolymer_run` | `int` | Longest contiguous run of identical residues |
| `aliphatic_index` | `float` | Ikai (1980): `100 * (f_A + 2.9 * f_V + 3.9 * (f_I + f_L))` |
| `aromatic_fraction` | `float` | Fraction of `{F, W, Y}` |
| `hydrophobic_fraction` | `float` | Fraction of `{A, V, I, L, M, F, W, P}` |
| `polar_uncharged_fraction` | `float` | Fraction of `{S, T, N, Q}` |
| `positive_fraction`, `negative_fraction` | `float` | Fractions of `{K, R, H}` and `{D, E}` |
| `charged_fraction` | `float` | Fraction of `{K, R, D, E}` (Das & Pappu 2013 `FCR`) |
| `proline_fraction`, `glycine_fraction`, `proline_glycine_fraction` | `float` | Secondary-structure breaker fractions (`P`, `G`, `P + G`) |
| `beta_branched_fraction` | `float` | Fraction of `{V, I, T}` |
| `tiny_fraction`, `bulky_fraction` | `float` | Fractions of `{A, G, S, C}` and `{F, W, Y, R, K, H}` |

### `"composition"` — 20-element amino acid fraction vector

Contains `aa_fraction_A`, `aa_fraction_C`, …, `aa_fraction_Y` (`float`, length-normalized frequencies across the 20 canonical amino acids).

### `"charge"` — electrochemistry, pI, and charge patterning

| Column | Type | Definition / Primary Source |
|--------|------|-----------------------------|
| `charge` | `float` | Legacy simple pH 7.4 model (retained for parity) |
| `net_charge_ph7`, `net_charge_ph74`, `net_charge_ph55`, `net_charge_ph85` | `float` | Exact Lehninger Henderson-Hasselbalch net charge (`N-term 9.69`, `C-term 2.34`, `K 10.53`, `R 12.48`, `H 6.00`, `D 3.86`, `E 4.25`, `C 8.33`, `Y 10.07`) |
| `net_charge_per_residue`, `abs_net_charge_per_residue` | `float` | `net_charge_ph7 / length` and `abs(net_charge_ph7) / length` |
| `isoelectric_point` | `float` | Exact Henderson-Hasselbalch `pI` via 40-step bisection in `[0, 14]` (`7.0` on empty) |
| `distance_from_neutral_pi` | `float` | `abs(isoelectric_point - 7.0)` |
| `charge_patterning_kappa` | `float` | Exact Das & Pappu (*PNAS* 2013) charge-segregation parameter in `[0, 1]` over 5- and 6-residue blobs |
| `max_uncharged_run` | `int` | Longest contiguous stretch lacking `{D, E, K, R}` |
| `boman_index` | `float` | Boman (2003) mean protein-binding / solvation potential (kcal/mol) |

### `"hydrophobicity"` — hydropathy windows, burial, amphipathicity, and retention

| Column | Type | Definition / Primary Source |
|--------|------|-----------------------------|
| `hydrophobicity`, `max_5mer_hydrophobicity`, `max_7mer_hydrophobicity`, `min_7mer_hydrophobicity` | `float` | Kyte & Doolittle (1982) whole-peptide mean and sliding 5-/7-mer extrema |
| `nterm_7mer_hydrophobicity`, `cterm_5mer_hydrophobicity`, `cterm_7mer_hydrophobicity`, `cterm_10mer_hydrophobicity`, `cterm_15mer_hydrophobicity` | `float` | N-terminal and C-terminal resin-proximal Kyte-Doolittle means |
| `janin_index`, `janin_sum`, `cterm_15mer_janin` | `float` | Janin (1979) surface-to-interior transfer free energy (kcal/mol) |
| `hopp_woods_mean`, `max_6mer_hopp_woods` | `float` | Hopp & Woods (1981) hydrophilicity mean and 6-mer peak |
| `wimley_white_interface`, `wimley_white_octanol` | `float` | Wimley & White (1996) water-to-interface and water-to-octanol transfer free energies (kcal/mol) |
| `eisenberg_hydrophobicity` | `float` | Eisenberg et al. (1984) normalized consensus hydrophobicity |
| `hydrophobic_moment_alpha`, `hydrophobic_moment_beta` | `float` | Eisenberg (1982) hydrophobic moment at 100° (alpha-helix) and 160° (beta-strand) |
| `hplc_retention_index` | `float` | Guo et al. (1986) 0.1% TFA RP-HPLC retention coefficient sum |
| `mean_residue_volume`, `grantham_polarity` | `float` | Chothia (1984) residue volume (Å³, matching `pepdata`) and Grantham (1974) polarity |

### `"aggregation"` — conformational propensity, steric motifs, WALTZ, solubility, and AGGRESCAN

| Column | Type | Definition / Primary Source |
|--------|------|-----------------------------|
| `alpha_helix_propensity`, `beta_sheet_propensity`, `beta_turn_propensity` | `float` | Chou & Fasman (1978) mean conformational propensities (matching `pepdata`) |
| `max_7mer_beta_sheet_propensity`, `cterm_15mer_beta_sheet_propensity` | `float` | Sliding 7-mer peak and C-terminal 15-mer beta-sheet propensity |
| `max_alternating_hp_run` | `int` | Longest alternating hydrophobic (`A,V,I,L,M,F,W,Y`) / polar stretch |
| `max_beta_branched_run`, `beta_branched_pair_count` | `int` | Contiguous run and adjacent pair count for `{V, I, T}` |
| `sterically_hindered_pair_count` | `int` | Adjacent pair count for `{V, I, T, R}` |
| `proline_pair_count`, `max_arginine_run` | `int` | Adjacent `PP` bond count and longest contiguous `R` run |
| `max_6mer_waltz_score`, `amyloid_apr_count` | `float` / `int` | Peak 6-mer score and distinct contiguous amyloid-prone region count from a 6x20 log2-odds PSSM calibrated on CPAD 2.0 / WALTZ-DB 2.0 |
| `intrinsic_solubility_score`, `min_7mer_intrinsic_solubility` | `float` | Open CamSol/Zyggregator-inspired intrinsic solubility profile (standardized Wimley-White octanol, neutral charge, Chou-Fasman alpha/beta, alternating H-P penalty, and Gaussian gatekeeper term; uses open standardized scales rather than proprietary CamSol Table S3 weights) |
| `aggrescan_a3v_mean`, `aggrescan_max_5mer`, `aggrescan_max_7mer`, `aggrescan_a4v_mean`, `aggrescan_hotspot_count` | `float` / `int` | Conchillo-Solé et al. (2007) AGGRESCAN `a3v`, sliding-window `a4v`, and Pro-broken hotspot count (`>= 5` contiguous residues with `a4v > -0.02`) |

### `"spps_chemistry"` and `"manufacturability"` — SPPS side-reaction and terminal counters

`"spps_chemistry"` contains pure SPPS terminal flags, DKP cleavage indicators, aspartimide/glutarimide counters, chiral-sensitive counts, and pseudoproline rescue sites:

| Column | Type | Definition / Primary Source |
|--------|------|-----------------------------|
| `c_terminal_cysteine`, `c_terminal_proline`, `c_terminal_pro_pro`, `difficult_cterm` | `bool` | C-terminal `C`, `P`, `PP` (60.3% JPT ester DKP loss), or `{C, P}` |
| `c_terminal_histidine`, `c_terminal_glycine`, `c_terminal_beta_branched`, `c_terminal_acidic` | `bool` | C-terminal `H` (epimerization), `G`, `{V, I, T}`, or `{D, E}` |
| `penultimate_proline`, `c_terminal_gly_gly`, `dkp_prone_cterm` | `bool` | Diketopiperazine cleavage motifs (`*P`, `P*`, `GG`; Behrendt et al. 2016) |
| `difficult_nterm`, `n_terminal_asparagine`, `n_terminal_methionine`, `n_terminal_glutamine`, `n_terminal_glutamate`, `n_terminal_cysteine`, `n_terminal_tryptophan`, `n_terminal_proline`, `n_terminal_beta_branched` | `bool` | N-terminal pyroglutamate (`Q, E`), oxidation (`C, M, W`), and slow-coupling (`P, V, I, T`) flags |
| `asp_gly_count`, `asp_ser_count`, `asp_asn_count`, `asp_asp_count`, `asp_ala_count`, `asp_arg_count`, `aspartimide_motif_count` | `int` | Aspartimide-prone `Asp-Xaa` dipeptide counts (Mergler et al. 2003) |
| `aspartimide_cycle_exposure` | `float` | Position-weighted exposure `sum(w(Xaa) * i)` over `Asp-Xaa` motifs (cycles of subsequent Fmoc piperidine deprotection) |
| `glutarimide_motif_count` | `int` | Adjacent `EG` and `ES` count |
| `cysteine_count`, `histidine_count`, `internal_cysteine_count`, `internal_histidine_count` | `int` | Total and non-C-terminal `C` / `H` counts |
| `arginine_count`, `trp_arg_cooccurrence` | `int` / `bool` | `R` count (`Pbf` cleavage burden) and `W + R` co-occurrence |
| `pseudoproline_site_count` | `int` | Count of `X-[ST]` (`X != P`) sites in the C-terminal 15-residue zone |

`"manufacturability"` preserves backward compatibility by combining `"spps_chemistry"` with the legacy core, hydrophobicity, and stability descriptors (`charge`, `hydrophobicity`, `aromaticity`, `molecular_weight`, `instability_index`, `max_7mer_hydrophobicity`, `cterm_7mer_hydrophobicity`, `asp_pro_bonds`).

### `"stability"` — chemical, proteolytic, and storage stability

| Column | Type | Definition / Primary Source |
|--------|------|-----------------------------|
| `instability_index` | `float` | Guruprasad et al. (1990) 400-entry `DIWV` instability index (`> 40` = unstable) |
| `asp_pro_bonds`, `glu_pro_bonds` | `int` | Acid-labile `DP` (Landon 1977) and `EP` dipeptide counts |
| `min_asn_deamidation_t50_days`, `min_gln_deamidation_t50_days`, `min_deamidation_half_life_days` | `float` | Exact Robinson & Robinson (*PNAS* 2001 / *J. Pept. Res.* 2004) 20x20 Asn and 20x20 Gln pentapeptide deamidation half-lives in days (37 °C, pH 7.4; `inf` when no internal sites exist) |
| `deamidation_hazard_sum`, `fast_deamidation_sites` | `float` / `int` | First-order total deamidation hazard `sum(ln(2) / t50)` (`day^-1`) and count of internal Asn sites with `t50 < 10 days` |
| `asn_gly_count`, `asn_ser_count`, `asn_thr_count`, `asn_his_count` | `int` | Fast-deamidating `Asn-Xaa` dipeptide counts |
| `methionine_count`, `tryptophan_count`, `oxidation_prone_count` | `int` | `M`, `W`, and combined `M + C + W + H` oxidation burden |
| `odd_cysteine_count`, `vicinal_cysteine_count` | `bool` / `int` | Unpaired thiol flag (`n_C % 2 == 1`) and `CC` + `CXC` vicinal cysteine pair count |
| `dpp4_nterm_motif` | `bool` | N-terminal `X-[PA]` serum DPP4 exopeptidase cleavage motif |

### `"immunogenicity"` — MHC-I TCR-facing signals and Calis (2013)

Includes the four legacy core fields plus:

| Column | Type | Definition / Primary Source |
|--------|------|-----------------------------|
| `tcr_charge`, `tcr_aromaticity`, `tcr_hydrophobicity` | `float` | Legacy MHC-I TCR-facing descriptors |
| `tcr_janin_index`, `tcr_wimley_white`, `tcr_bulky_count`, `tcr_polar_count` | `float` | Mean Janin burial, mean Wimley-White interface energy, bulky (`F,W,Y,R,K,H`) count, and polar uncharged (`S,T,N,Q`) count over MHC-I TCR-facing positions (`NaN` outside 8–11-mers) |
| `calis_immunogenicity_score` | `float` | Calis et al. (*PLoS Comput. Biol.* 2013) position-weighted MHC-I immunogenicity score matching `mhctools.calis` (`NaN` for length `< 3` or non-standard residues) |

### `"predicted"` — calibrated source-assay sequence probability models

Shipped as static pure-NumPy/Parakeet L2-regularized logistic weights in `topiary/peptide_property_models.json` (model schema `2.0`, calibrated on `pepsynth v0.5.0` open datasets; inspect full provenance, training/calibration events, conditioning populations, DOIs, SHA-256 digests, and nested-CV metrics with `property_model_metadata()`):

| Column | Training and calibration event (source population) | CV AUROC | Target calibration |
|--------|----------------------------------------------------|----------|--------------------|
| `on_resin_aggregation_prob` | On-resin SPPS aggregation (`AF > 0.20`; AI4Aggregation UZH + MIT Peptimizer, `N = 561`) | `0.7361` | Source assay only |
| `solution_aggregation_prob` | Amyloid / beta-aggregation positive (CPAD 2.0 / WALTZ-DB 2.0 / AmyLoad, `N = 2,031`) | `0.8702` | Source assay only |
| `protected_insolubility_prob` | Protected intermediate insoluble in >=50% tested organic solvents (PeptSol, `N = 66` parents) | `0.6821` | Source assay only |
| `ambient_batch_failure_prob` | PepSySco MS1 abundance ratio did not pass (`N = 1,771`; Truex commercial failure ranking proxy AUROC `0.7549`) | `0.7797` | Unestablished |
| `jpt_spot_unrecovered_prob` | Wilhelm 2021 HLA Class II sequence missing from identifications, excluding terminal His (`N = 10,000` modeled of `70,970` eligible) | `0.7859` | Unestablished |
| `crg_filtered_absence_prob` | Eligible CRG ProteomeTools order absent from the filtered stability table (`N = 10,000` modeled of `122,131` eligible; Truex failure/sub-95% ranking proxy AUROC `0.8211`) | `0.7576` | Unestablished |
| `aqueous_21d_degradation_prob` | CRG ProteomeTools Cluster 2 vs. 3 monotonic aqueous degradation/adsorption over 21 days at 4 C in 0.1% formic acid (`N = 10,000` modeled of `93,208` eligible) | `0.6689` | Unestablished |

Every score is conditioned on its eligible source population; Brier score and ECE measure calibration on the training source event only. External Truex transfer metrics measure ranking discrimination and do not establish clinical or GMP target probability calibration. The earlier `gmp_purity_risk_prob` label was retired in favor of `crg_filtered_absence_prob` (`openvax/pepsynth#7`) and is intentionally not aliased.

## Using properties in ranking expressions

Every registered property is available both as a module-level `PeptideProperty`
singleton in `topiary.properties` and as a bare (or `wt.`-scoped) identifier in
`parse()` expressions:

```python
from topiary import Affinity, parse
from topiary.properties import CysteineCount, IsoelectricPoint, OnResinAggregationProb

score = (
    0.6 * Affinity.logistic(350, 150)
    - 0.2 * OnResinAggregationProb
    - 0.1 * CysteineCount
    + 0.05 * abs(IsoelectricPoint - 7.0).clip(0, 3)
)

# Equivalent string DSL
expr = parse("affinity <= 500 & min_deamidation_half_life_days >= 10 & !c_terminal_histidine")
```

Null cells in `peptide_column` (such as missing `wt_peptide` on frameshift or
fusion rows) produce `NaN` for numeric and count properties and `pd.NA`
(nullable `boolean`) for boolean flags; empty DataFrames return empty columns
with matching dtypes.

## Inspecting available properties and model metadata

```python
from topiary import available_properties, property_model_metadata

print(len(available_properties()))  # 164
print(property_model_metadata()["models"]["solution_aggregation_prob"]["cv_auroc"])
```
