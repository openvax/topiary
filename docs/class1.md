# Class I processing and presentation

Use a combined predictor for a score with a fixed reference scale. Use a
[selection policy](combined-sources.md#named-selection-policies) to filter
and rank an existing table within one sample. The two approaches answer
different questions and use different coefficients.

## Predict from protein sequence

Install the individual predictors and weights through
[MHCTools](https://github.com/openvax/mhctools). The following example
requires [MHCflurry](https://pubmed.ncbi.nlm.nih.gov/32711842/) and
[DeepTAP](https://pubmed.ncbi.nlm.nih.gov/37454505/). It scans a fragment
containing the PRAME epitope `SLLQHLIGL`.

```python
from topiary import Class1Processing, TopiaryPredictor

model = Class1Processing(default_peptide_lengths=[9])
table = TopiaryPredictor(models=[model]).predict_from_named_sequences(
    {"PRAME": "LQCLSLLQHLIGLL"}
)
print(table.loc[table.peptide == "SLLQHLIGL", ["prediction_method_name", "score"]])
```

```bash
printf '>PRAME\nLQCLSLLQHLIGLL\n' > prame.fasta
topiary --fasta prame.fasta --predictor class1-processing --mhc-peptide-lengths 9

# Mechanistic mode (human Pepsickle C-terminal cleavage + DeepTAP) or custom weights
topiary --fasta prame.fasta --predictor class1-processing \
  --class1-processing-mode mechanistic --class1-include-eramer --mhc-peptide-lengths 9
topiary --fasta prame.fasta --predictor class1-processing \
  --class1-processing-weights mhcflurry_processing=0.7,deeptap=0.3 --mhc-peptide-lengths 9
```

`Class1Processing` returns the combined `class1_processing` score alongside
the component rows. Select `Processing["class1_processing"].score` explicitly.
MHCflurry processing shares its prediction kind. The default weights are
0.60 for processing and 0.40 for maximum DeepTAP classifier score over
extensions of zero through four residues. With `mode="mechanistic"`, human
[pepsickle](https://pubmed.ncbi.nlm.nih.gov/34478497/) C-terminal cleavage
and DeepTAP each receive 0.50. Pair these with an unflanked anchor.

If component predictions (`mhcflurry` or `mhcflurry_processing`,
`deeptap_cla`, `pepsickle`) are already present in a table,
`class1_processing_expression()` builds the same fixed-scale
GRCh38-standardized combination directly as a composable Topiary DSL
expression without rerunning predictors. By default `mhcflurry_method="mhcflurry"`
matches both full `MHCflurry` output (`prediction_method_name="mhcflurry"`)
and standalone `MHCflurry_Processing` (`"mhcflurry_processing"`) without
matching `"class1_processing"`; pass `mhcflurry_method="mhcflurry_processing"`
to pick standalone rows explicitly when both are present:

```python
from topiary import apply_sort, class1_processing_expression

expr = class1_processing_expression(mode="mechanistic", weights={"pepsickle": 0.4, "deeptap": 0.6})
ranked = apply_sort(report, expr, sort_direction="desc")
```

Protein windows use the model's declared context. A known terminus has
an empty flank. With no possible extension, [ERAMER](https://pubmed.ncbi.nlm.nih.gov/38925438/)
trimming and precursor-only DeepTAP scores are missing. Topiary keeps
the occurrence. Missing output for an available precursor raises an error.
The same peptide at different positions can have different scores.

For complete protein scans that include Pepsickle, Topiary uses the
original protein cleavage profile even when you select just a few windows.
The protein C terminus needs no cut. Peptide inputs with fewer than three
downstream residues lack sufficient context for Pepsickle C-terminal
scoring and keep a missing measurement.

## Inspect a presentation score

`Class1Presentation` also requires [NetMHCpan 4.2](https://services.healthtech.dtu.dk/services/NetMHCpan-4.2/)
with binding and eluted-ligand ranks. To run the corresponding protein scan
use `--predictor class1-presentation --mhc-alleles A0201`.

```python
from topiary import Class1Presentation

model = Class1Presentation(["HLA-A*02:01"])
for row, explanations in model.predict_with_contributions(
    ["SLLQHLIGL"], n_flanks=["LQCL"], c_flanks=["L"], alt_tpm=[3.0]
):
    print(row.presentation.score, explanations[0]["contributions"])
```

Each explanation names the alleles supporting the two ranks and the
MHCflurry prediction. They can differ for one genotype. The combined
score carries no single allele in that case. Use
`presentation_allele_mode="per_allele"` to evaluate alleles individually.
The score has no calibrated percentile or probability interpretation.

Supply variant-supporting RNA abundance in transcripts per million as
a scalar, a list aligned with peptides, or a mapping keyed by source name
for `model.predict_proteins`. The occurrence API reads an `alt_tpm` column.
A measured zero contributes to ranking. An omitted or unknown value
selects the RNA-free recipe. No RNA gate applies to this predictor.

## Share precursor scores between models

The default processing recipe takes the maximum over available DeepTAP
extensions of zero to four residues. Presentation uses the mean over
extensions of three and four. Use the same batch of individual scores
for both reductions. The example also reports ERAMER trimming for matching
substrates. Trimming carries no weight in either recipe.

```python
from topiary import Class1Processing, Class1Presentation

peptides = ["SLLQHLIGL", "SLLQHLIGL"]
n, c = ["LQCL", ""], ["L", "L"]
processing = Class1Processing(include_eramer=True)
presentation = Class1Presentation(["HLA-A*02:01"])
evidence = processing.predict_precursors(peptides, n)
processed = processing.predict(peptides, n, c, precursor_evidence=evidence)
presented = presentation.predict(
    peptides, n, c, alt_tpm=[3.0, None], precursor_evidence=evidence
)

for row in evidence:
    for k, tap in row.deeptap.items():
        trim = row.eramer.get(k)
        print(row.peptide, k, tap.peptide, tap.score, trim.score if trim else None)
```

An omitted component is `None`. An empty mapping means no requested
substrate exists for that occurrence. At the protein start, processing
can use the mature TAP score. Presentation has no extended substrate
and assigns zero standardized TAP contribution. Keep the peptides and
upstream flanks in the same order when reusing the records. Downstream
context and RNA can vary independently. Only the precursor scores are
reused. MHCflurry, NetMHCpan and any cleavage model run as usual.

The scores describe separate models. Even for the same substrate, they
do not estimate a joint probability of transport, trimming and binding.

## Choose a policy for an existing report

These exploratory recipes come from [the COLO829 and HCC1395 comparison](https://github.com/openvax/topiary/issues/820).
The same 12 observed ligands informed model selection. The names describe
ranking goals and provide no guarantee of precision or sensitivity on a new sample.

| Policy | Required evidence and weights |
|---|---|
| `class1_rna_precision()` | 0.55 presentation, 0.35 RNA, 0.05 maximum TAP, 0.05 stability |
| `class1_rna_high_sensitivity()` | 0.65 presentation, 0.35 RNA |
| `class1_dna_only()` | 0.80 presentation, 0.10 maximum TAP, 0.10 stability |
| `class1_dna_only(anchor="netmhcpan_el")` or `anchor="mhcflurry_ba"` | 0.80 unflanked eluted-ligand or binding rank, 0.20 combined processing |

For both RNA policies, keep `alt_tpm >= 0.25`. The optional
`class1_rna_high_sensitivity(tap_gate=True)` also requires at least the
first quartile (`tap_gate_quantile=0.25`, configurable such as `0.30` for a
bottom-30% gate) of mean TAP score among RNA-eligible groups. Ties pass.
Use `DeepTAP(precursor_overhangs=(3, 4), aggregation="mean")` for this
gate and `DeepTAP()` for the maximum. Both configurations report
`deeptap_cla`. Keep them in separate reports and record the configuration.

For unflanked anchors (`netmhcpan_el`, `mhcflurry_ba`), `class1_dna_only()`
defaults to `Processing["class1_processing"].score`. Pass
`processing_mode="default"` or `processing_mode="mechanistic"` (with optional
`processing_weights`) to combine standalone component columns inline via
`class1_processing_expression()`.

You can apply built-in presets or saved `SelectionPolicy` JSON files directly
from the CLI with `--selection-policy`:

```bash
topiary --fasta prame.fasta --predictor mhcflurry,deeptap,netmhcstabpan \
  --mhc-alleles HLA-A*02:01 --selection-policy class1_dna_only
```

Use `load_selection_policy()` in Python to resolve the same built-in preset
names (`BUILTIN_SELECTION_POLICIES`) or JSON paths.

## Species scope and assumptions

These class I processing and presentation recipes are **human-specific**:

- **DeepTAP** is trained on human TAP1/TAP2 binding. Non-human TAP transporters
  differ markedly in specificity (for example, mouse Tap1/Tap2 strongly selects
  against the basic C-termini transported by human TAP).
- **ERAMER** models human ERAP1 trimming; mice express ERAAP, lack ERAP2, and
  have distinct N-terminal trimming preferences.
- **MHCflurry processing** is trained on human HLA-I mass-spectrometry ligands,
  and `Class1Processing(mode="mechanistic")` uses `Pepsickle(human_only=True)`.
- The fixed standardization constants in `class1_processing_calibration.json`
  and `Class1Presentation` come from human proteomes (GRCh38) and human tumor
  cell lines (COLO829, HCC1395).

Topiary classifies MHC alleles through [mhcgnomes](https://github.com/openvax/mhcgnomes)
(`allele_species()`, `alleles_incompatible_with_species()`, `non_human_alleles()`)
rather than name prefixes:

- `mhctools.TAPSMM` (`HumanTAPSMM` / Peters 2003 and `MouseTAPSMM` / Burgevin 2008)
  carries an explicit `species` (`"Homo sapiens"` or `"Mus musculus"`) and raises
  `ValueError` in `check_predictor_species()`, `TopiaryPredictor`, and the CLI when
  paired with incompatible MHC alleles or host species (for example `HumanTAPSMM`
  with `H2-Kb` / `Mus musculus`, `MouseTAPSMM` with `HLA-A*02:01` / `Homo sapiens`,
  or either with canine/primate hosts). `HumanTAPSMM` on human hosts and
  `MouseTAPSMM` on murine hosts pass without warning.
- `Class1Presentation` and `Class1Processing` raise `ValueError` when paired
  with non-human host alleles (such as mouse `H2-Kb` or canine `DLA-88*508:01`)
  or a non-human host species/genome.
- Standalone `DeepTAP`, `ERAMER`, `MHCflurry_Processing`,
  `Pepsickle(human_only=True)`, and `SelectionPolicy` evaluations referencing
  species-restricted methods (`deeptap_cla`, `tap_smm_human`, `tap_smm_mouse`,
  `eramer`, etc.) emit `SpeciesMismatchWarning` when paired with incompatible
  host alleles or species. `Pepsickle(human_only=False)` (`pepsickle-in-vivo-all-mammal`)
  does not warn for non-human mammals. Viral proteins presented on human HLA
  or murine H2 alleles are evaluated against the host machinery and do not
  trigger a host mismatch.

The default anchor is the best flanked MHCflurry presentation percentile.
The policies standardize negative log10 percentile (floor 0.01, preventing
rounded-zero ranks from producing extreme outlier z-scores), raw TAP or
combined processing scores and
log(1 + [NetMHCstabpan](https://pubmed.ncbi.nlm.nih.gov/27402703/) half-life in hours)
over retained occurrence groups. For RNA policies, `log2(1 + alt_tpm)` uses
fixed reference scaling (`DEFAULT_RNA_EXPRESSION_REFERENCE`, override with
`rna_reference=(mean, std)` or `rna_reference=None` for cohort z-scoring) so
filtering out zero-expression calls (`alt_tpm >= 0.25`) does not shift
low-expression true binders downward. The flanked anchor already includes
processing. The unflanked alternative assigns the full 0.20 supplementary
weight to combined processing. That allocation is a policy choice. For
DNA-only cohorts where top-1% rank resolution matters, `class1_dna_only()`
uses `-log10(rank)` rather than `Class1Presentation`'s linear `[0, 1]`
MHCflurry presentation score. `Class1Presentation` and
`presentation_contributions()` also accept an optional `calibration=` mapping
to override the default `REFERENCE` constants.

```python
from topiary import TopiaryResult, class1_rna_precision, evaluate_selection_policy

# report is a long-form prediction table for one sample with alt_tpm.
evaluation = evaluate_selection_policy(TopiaryResult(report), class1_rna_precision())
ranked = evaluation.selected.sort_values("score", ascending=False)
```

A missing term leaves the score missing. Use one sample per evaluation,
and keep consistent allele coverage because the unit of standardization is
the evaluated group. See [within-allele normalization](report-wide-ranking.md#standardize-within-an-allele)
and the [technical report](technical-report.md#class-i-scoring).

## Condition processing on sample RNA expression

Upstream antigen-processing predictors in [mhctools](https://github.com/openvax/mhctools)
are stateless across tissues and cytokine states. Topiary provides explicit,
provenance-preserving conditioning over sample RNA expression without changing
any unconditioned default weights:

1. **Constitutive vs. immunoproteasome cleavage blend (`infer_proteasome_state`, `ProteasomeState`)**:
   computes an immunoproteasome blend weight `lambda` in `[0, 1]` from
   `PSMB8`/`PSMB9`/`PSMB10` relative to constitutive `PSMB5`/`PSMB6`/`PSMB7`
   (or accepts an explicit `immunoproteasome_weight` or named `regime` in
   `{"constitutive", "mixed", "immunoproteasome"}`). `PSMB11` (thymoproteasome
   beta5t) is recorded separately and never folded into `lambda`. Passing
   `proteasome_state` to `Class1Processing(mode="mechanistic", ...)` or
   `class1_processing_expression(mode="mechanistic", ...)` blends human
   `Pepsickle(model_type="in-vitro-2", human_only=True, proteasome_type="C")`
   and `proteasome_type="I"` while keeping both underlying component cleavage
   scores separately inspectable. At the CLI, pass `--proteasome-regime`
   (`constitutive`, `mixed`, `immunoproteasome`, or a numeric weight in `[0, 1]`),
   or `--apm-expression PATH` (with optional
   `--apm-expression-source deconvolved_tumor|cell_type_specific`).
2. **ER trimming context (`infer_er_trimming_state`, `ERTrimmingState`)**:
   uses `ERAP1`/`ERAP2` expression, optional explicit `erap2_null` genotype
   status (homozygous loss-of-function occurs in ~25% of humans), optional
   `erap1_allotypes` coding variant annotations (such as `K528R`, `Q730E`,
   `R725Q`, or `Hap10`), and host species biology (mice lack `ERAP2`) to gate
   `ERAMER` and `erap2-basic` while keeping quantitative canonical ERAP1 PWM
   scores semantically distinct from binary `erap2-basic` motif indicators.
3. **Endolysosomal and inflammatory protease panel (`select_endolysosomal_panel`, `EndolysosomalPanelPlan`)**:
   filters and annotates `mhctools>=4.48.1` cleavage models across `CTSS`,
   `CTSL`, `CTSB`, `CTSH`, `LGMN`, `ELANE`, `PRTN3`, `CTSG`, and `LNPEP`,
   while tracking endogenous cystatin (`CST3`, `CSTB`, `CSTA`, `CST7`) and
   serpin (`SERPINB1`, `SERPINB6`, `SERPINB9`, `SERPINA1`) inhibitor
   co-expression in `plan.inhibitor_tpm` and `plan.inhibitor_status`:
   - Quantitative models: `ITCellCleavage` CatS/B/H, EMBL-EBI MEROPS P4-P4'
     PWMs (`merops-ctsl-pwm` for `CTSL`, `merops-lgmn-pwm` for `LGMN`), and
     `PhageScout` ELANE/CTSG. Because `merops-lgmn-pwm` pools acidic MEROPS
     conditions (~65% P1-Asn, ~30% P1-Asp), use `lgmn-ph6-asn` or
     `lgmn-ph4-asn-asp` when compartment-specific pH gating is required.
   - Activation-gated motif rules: `ctsl-p2-aromatic`, `lgmn-ph6-asn` (endosomal
     pH ~6.0, Asn-selective), `lgmn-ph4-asn-asp` (lysosomal pH ~4.0, Asn/Asp),
     `elane-extended`, `prtn3-extended`, and `ctsg-extended`. Pass
     `lgmn_ph_scope` in `{"both", "endosomal_ph6", "lysosomal_ph4"}` to select
     compartment-appropriate legumain tracks. Every selected activation-gated
     model is listed in `plan.activation_required_models` (via
     `mhctools.cleavage_model_requires_activation()`) and stays unassessed in
     `plan.predict_cleavage()` until the caller explicitly supplies
     `enzyme_states` (for example `{"CTSL": "active", "LGMN": "active"}`).
   - Exact-substrate reference catalogs: `ctsl-observed`, `lgmn-observed`,
     `lnpep-observed`, `elane-observed`, `prtn3-observed`, and `ctsg-observed`.
   - Expressed genes lacking quantitative predictors (`PRTN3`, `LNPEP`) are
     surfaced in `plan.quantitative_gap_genes` (and in
     `plan.unmodeled_expressed_genes` when `include_motif_and_reference=False`).
4. **Cytosolic peptidase panel (`select_cytosolic_peptidase_panel`, `CytosolicPeptidasePanelPlan`)**:
   filters and annotates the 12 curated human cytosolic peptidases from
   `mhctools>=4.46.0` (`TPP2`, `NPEPPS`, `THOP1`, `NLN`, `NRDC`, `IDE`, `LAP3`,
   `BLMH`, `DPP8`, `DPP9`, `PREP`, `XPNPEP1`) across binary motif rules and
   exact-substrate reference catalogs (`include_motif_rules`,
   `include_reference_catalogs`), preserving structural-recognition gaps such as
   reference-only `IDE` (`ide-observed`), `THOP1` (`thop1-observed`), and `NLN`
   (`nln-observed`). Both `plan.annotate_cleavage_table()` and
   `profile.annotate_cleavage_table()` attach `apm_gene`, `apm_gene_tpm`,
   `apm_gene_status`, `apm_expression_source`, `apm_evidence_type`,
   `apm_requires_activation`, and `apm_rna_activity_reliability` onto
   `from_cleavage_results()` tables without altering cleavage scores or bond
   coordinates.

```python
from topiary import Class1Processing, build_sample_apm_profile, from_cleavage_results

profile = build_sample_apm_profile(
    {"PSMB5": 20.0, "PSMB6": 18.0, "PSMB7": 22.0,
     "PSMB8": 140.0, "PSMB9": 120.0, "PSMB10": 100.0,
     "ERAP1": 45.0, "ERAP2": 0.0,
     "CTSS": 80.0, "CTSL": 35.0, "LGMN": 40.0, "CST3": 120.0,
     "TPP2": 30.0, "NRDC": 25.0, "IDE": 18.0},
    erap1_allotypes=("K528R", "Q730E"),
    lgmn_ph_scope="endosomal_ph6",
    expression_source="deconvolved_tumor",
)
model = Class1Processing(mode="mechanistic", proteasome_state=profile.proteasome)
sites = profile.annotate_cleavage_table(
    from_cleavage_results(
        profile.endolysosomal.predict_cleavage(
            "ENPVVHFFKNIVTPR",
            enzyme_states={"CTSL": "active", "LGMN": "active"},
        )
        + profile.cytosolic.predict_cleavage("AKVTKSLFGRKKKSKNHAQER")
    )
)
```

Every conditioned enzyme carries an explicit RNA-to-activity reliability tier
(`APM_RNA_ACTIVITY_RELIABILITY`, `rna_activity_reliability()`) reflecting how
weakly mRNA abundance scales with catalytic activity across enzyme classes:

| Tier | Enzymes | Biological caveat |
|---|---|---|
| `transcriptional_switch` | `PSMB5`–`PSMB11` | IFN-gamma switches subunit incorporation, though bulk RNA mixes tumor and infiltrate |
| `expression_plus_genotype` | `ERAP1`, `ERAP2` | `ERAP2` has a common NMD-null haplotype; `ERAP1` coding allotypes alter trimming kinetics |
| `weak_moderate_constitutive` | Cytosolic peptidases, `LNPEP` | No zymogen gate, but localization, metal cofactors, and redundancy decouple rates |
| `zymogen_inhibitor_gated` | `CTSS`, `CTSL`, `CTSB`, `CTSH`, `LGMN` | Inactive zymogens neutralized by cystatins (`CST3`/`CSTB`/`CSTA`/`CST7`) and gated by pH |
| `granule_or_systemic_zymogen` | `ELANE`, `PRTN3`, `CTSG` | Pre-packaged in bone-marrow granules and inhibited by serpins; low mature-cell mRNA does not exclude active enzyme |

Guardrails applied across all APM helpers:

- **Missing vs. measured zero**: unmeasured genes remain `None` and never
  fabricate a blend weight or active call; an unmeasured `ProteasomeState`
  (`immunoproteasome_weight=None`) falls back to the unconditioned Pepsickle
  recipe rather than inventing `0.5`.
- **Bulk tumor admixture**: bulk tumor RNA mixes malignant cells with
  immune infiltrates that strongly express `PSMB8/9/10`, `CTSS`, `ELANE`,
  `PRTN3`, and `CTSG`. Bulk-derived states carry an explicit admixture caveat
  unless the caller provides `expression_source="deconvolved_tumor"` or
  `"cell_type_specific"`.
- **mRNA is provenance, not activation**: mRNA abundance never establishes
  proenzyme cleavage, active-site availability, inhibitor balance, ERAP1
  allotype kinetics, or compartment pH; low or zero `ELANE`/`PRTN3`/`CTSG`
  mRNA emits an explicit bone-marrow-packaged granule caveat.

## Murine (H2) class I processing and policies

Human `Class1Processing` and `class1_*` policies depend on human-only models
(`DeepTAP`, `MHCflurry_Processing`, `ERAMER`, `Pepsickle(human_only=True)`)
and GRCh38 calibration. For murine models (such as B16-F10, MC38, and CT26 on
`H2-Kb` / `H2-Db` / `H2-Kd`), Topiary provides a dedicated murine stack with
zero human-only components:

- **`MouseClass1Processing`** (`--predictor mouse-class1-processing`): combines
  all-mammal [Pepsickle](https://github.com/pirl-unc/pepsickle) cleavage
  (`Pepsickle(human_only=False)`) and Burgevin et al. (2008) murine TAP SMM
  transport (`mhctools.MouseTAPSMM`), standardized against Ensembl GRCm39
  canonical mouse proteins (`mouse_class1_processing_calibration.json`,
  5,000 random 8–12mers with 15-aa flanks). Optional `proteasome_state`
  blends all-mammal `in-vitro-2` constitutive and immunoproteasome cleavage
  z-scores so the reference scale stays invariant across `lambda` in `[0, 1]`.
- **`mouse_class1_processing_expression()`**: builds the exact same
  GRCm39-calibrated processing transform inline in the Topiary ranking DSL from
  standalone `pepsickle` and `tap_smm_mouse` rows.
- **Murine `SelectionPolicy` presets**:
  - `mouse_class1_dna_only(anchor="netmhcpan_el" | "netmhcpan_ba" | "mhcflurry_ba")`
    (0.80 standardized `-log10` rank + 0.20 murine processing)
  - `mouse_class1_rna_precision()` (`alt_tpm >= 0.25`; 0.55 anchor rank +
    0.35 fixed-reference RNA + 0.10 murine processing)
  - `mouse_class1_rna_high_sensitivity(tap_gate=True/False, tap_gate_quantile=0.25)`
    (`alt_tpm >= 0.25` + optional `tap_smm_mouse` quantile gate; 0.65 anchor
    rank + 0.35 fixed-reference RNA)

```python
from mhctools import NetMHCpan
from topiary import MouseClass1Processing, TopiaryPredictor, mouse_class1_dna_only

predictor = TopiaryPredictor(
    models=[NetMHCpan(alleles=["H2-Kb", "H2-Db"]), MouseClass1Processing()],
)
policy = mouse_class1_dna_only(anchor="netmhcpan_el")
```

`MouseClass1Processing` raises `ValueError` in `check_predictor_species()`,
`TopiaryPredictor`, and the CLI when paired with human (`HLA-*`) or other
non-mouse hosts, and murine policies emit `SpeciesMismatchWarning` on non-mouse
alleles.
