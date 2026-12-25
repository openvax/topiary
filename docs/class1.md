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
```

`Class1Processing` returns the combined `class1_processing` score alongside
the component rows. Select `Processing["class1_processing"].score` explicitly.
MHCflurry processing shares its prediction kind. The default weights are
0.60 for processing and 0.40 for maximum DeepTAP classifier score over
extensions of zero through four residues. With `mode="mechanistic"`, human
[pepsickle](https://pubmed.ncbi.nlm.nih.gov/34478497/) C-terminal cleavage
and DeepTAP each receive 0.50. Pair these with an unflanked anchor.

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
first quartile of mean TAP score among RNA-eligible groups. Ties pass.
Use `DeepTAP(precursor_overhangs=(3, 4), aggregation="mean")` for this
gate and `DeepTAP()` for the maximum. Both configurations report
`deeptap_cla`. Keep them in separate reports and record the configuration.

The default anchor is the best flanked MHCflurry presentation percentile.
The policies standardize negative log10 percentile (floor 0.000001),
log2(1 + alternate TPM), raw TAP or combined processing scores and
log(1 + [NetMHCstabpan](https://pubmed.ncbi.nlm.nih.gov/27402703/) half-life in hours)
over retained occurrence groups. The flanked anchor already includes
processing. The unflanked alternative assigns the full 0.20 supplementary
weight to combined processing. That allocation is a policy choice.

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
