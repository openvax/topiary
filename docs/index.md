# Topiary

Topiary predicts which peptides from an antigen source are presented by a
patient's MHC molecules, then filters and ranks them. Give it peptides, protein
sequences, somatic variants, or another pipeline's report plus a list of MHC
alleles; Topiary runs one or more [MHCTools](https://github.com/openvax/mhctools)
predictors and returns a pandas DataFrame with one row per peptide, allele, and
prediction kind.

In the OpenVax stack, Topiary translates variants with
[Varcode](https://github.com/openvax/varcode) and
[PyEnsembl](https://github.com/openvax/pyensembl), reads RNA evidence from
[Isovar](https://github.com/openvax/isovar), and supplies the predictions and
ranking expressions that [Vaxrank](https://github.com/openvax/vaxrank) uses.

## Install

Topiary requires Python 3.11 or newer. Install Topiary and a predictor such as
[MHCflurry](https://github.com/openvax/mhcflurry):

```bash
pip install topiary
pip install mhcflurry && mhcflurry-downloads fetch
```

MHC predictors are installed separately and called through MHCTools; NetMHCpan
and the other DTU tools require a license from
[DTU Health Tech](https://services.healthtech.dtu.dk/). Variant annotation,
gene lookups, and `SelfProteome` also require a local Ensembl annotation
database:

```bash
pyensembl install --release 115 --species human
```

The standard installation includes Isovar for RNA-derived protein fragments,
PirlyGenes and OncoRef for cancer-testis antigens and tissue expression, and
WEIRDO for peptide foreignness. See
[installation details](cli.md#installation-details) for other Ensembl releases
and compatible package versions.

## Quick start

Score two viral peptides against two HLA alleles with MHCflurry:

```python
from mhctools import MHCflurry
from topiary import TopiaryPredictor

peptides = {"influenza_M1": "GILGFVFTL", "CMV_pp65": "TPRVTGGGAM"}
columns = ["peptide", "allele", "kind", "value", "score", "percentile_rank"]

predictor = TopiaryPredictor(
    models=[MHCflurry],
    alleles=["HLA-A*02:01", "HLA-B*07:02"],
)
df = predictor.predict_from_named_peptides(peptides)
print(df[columns].to_string(index=False))
```

```text
   peptide      allele               kind        value    score  percentile_rank
 GILGFVFTL HLA-A*02:01      pMHC_affinity    25.841361 0.699441         0.130863
 GILGFVFTL HLA-B*07:02      pMHC_affinity 14185.201956 0.116437         8.844587
 GILGFVFTL HLA-A*02:01  pMHC_presentation          NaN 0.850049         0.193547
 GILGFVFTL             antigen_processing          NaN 0.175628              NaN
TPRVTGGGAM HLA-A*02:01      pMHC_affinity   556.503394 0.415730         1.541447
TPRVTGGGAM HLA-B*07:02      pMHC_affinity    14.428557 0.753303         0.003906
TPRVTGGGAM HLA-B*07:02  pMHC_presentation          NaN 0.941776         0.062445
TPRVTGGGAM             antigen_processing          NaN 0.300611              NaN
```

Each row is one peptide, allele, and prediction kind:

- `value` is the raw physical prediction (IC50 in nM for `pMHC_affinity`;
  missing where a model has no physical scale).
- `score` is higher-is-better (not necessarily a probability).
- `percentile_rank` is lower-is-better relative to a background peptide panel.
- MHCflurry reports affinity per allele, presentation for the genotype under
  its best allele, and antigen processing with no allele. Predictions reflect
  model scores, not measured T-cell immunogenicity.

Pass `filter_by` to keep only predictions matching an expression, and `sort_by`
to rank them:

```python
from topiary import Affinity

predictor = TopiaryPredictor(
    models=[MHCflurry],
    alleles=["HLA-A*02:01", "HLA-B*07:02"],
    filter_by=Affinity <= 500,
)
df = predictor.predict_from_named_peptides(peptides)
print(df[columns].to_string(index=False))
```

```text
   peptide      allele               kind     value    score  percentile_rank
 GILGFVFTL HLA-A*02:01      pMHC_affinity 25.841361 0.699441         0.130863
 GILGFVFTL HLA-A*02:01  pMHC_presentation       NaN 0.850049         0.193547
 GILGFVFTL             antigen_processing       NaN 0.175628              NaN
TPRVTGGGAM HLA-B*07:02      pMHC_affinity 14.428557 0.753303         0.003906
TPRVTGGGAM HLA-B*07:02  pMHC_presentation       NaN 0.941776         0.062445
TPRVTGGGAM             antigen_processing       NaN 0.300611              NaN
```

<a id="where-to-go-next"></a>

## Choose a guide

| Task | Guide |
|---|---|
| Read the architecture, 19-kind DSL spec, and live benchmarks | [Living Technical Report](technical-report.md) ([PDF](assets/technical-report/topiary-technical-report.pdf)) and [bioRxiv Snapshot Preprint](https://github.com/openvax/topiary/blob/master/preprint/topiary-preprint-combined.pdf) |
| Scan proteins, read FASTA/CSV/VCF, or run multiple models | [Quickstart](quickstart.md) |
| Run the `topiary` command from files or gene names | [Command-line interface](cli.md) |
| Build filter and sort expressions in Python or strings | [Ranking DSL](ranking.md) and [Report-wide ranking terms](report-wide-ranking.md) |
| Represent variants, fusions, ERVs, CTAs, and viral antigens | [Protein fragments](fragments.md) |
| Replay saved predictions without re-calling predictors | [Cached predictions](cached.md) |
| Attach RNA expression, peptide properties, or cleavage maps | [RNA Expression](expression.md), [Peptide Properties](properties.md), and [Cleavage Evidence](cleavage.md) |
| Filter or score cross-reactivity against self proteomes | [Cross-reactivity](self_proteome.md) |
| Read pVACseq, LENS, or Exacto outputs and combine sources | [Reading pVACseq](pvacseq.md), [Reading Exacto](exacto.md), and [Combining Sources](combined-sources.md) |
| Inspect structural-variant evidence reports | [SV Evidence Reports](sv-interest.md) |

## Start here

Use the [API Reference](api.md) for class signatures and complete column lists,
and the [Consumer Guide](consumer-guide.md) when integrating Topiary into
downstream tools. Multiple predictors—including NetMHCpan, MHCflurry, and
[NetMHCIIpan](https://services.healthtech.dtu.dk/services/NetMHCIIpan-4.3/)—can
run in one pass and combine with [pVACseq](https://pvactools.readthedocs.io/),
[LENS](https://uselens.io/), or [Exacto](exacto.md) reports in one ranking.

Dataset-specific Osteosarc regression audit notes are kept alongside the test
fixtures under
[`tests/data/osteosarc_audits/`](https://github.com/openvax/topiary/tree/master/tests/data/osteosarc_audits).
