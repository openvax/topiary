# RNA expression annotation

Gene-, transcript- and variant-level quantification can be joined onto variant
predictions. The loaded values become DataFrame columns, so they are available
to [filter and ranking expressions](ranking.md) like any other column.

```bash
topiary \
  --vcf somatic.vcf \
  --mhc-predictor netmhcpan \
  --mhc-alleles 'HLA-A*02:01' \
  --gene-expression salmon_quant.sf \
  --filter-by "ba <= 500 & gene_tpm >= 5" \
  --only-novel-epitopes \
  --output-csv results.csv
```

Expression flags only work with the mutation pipeline (`--vcf`, `--maf`,
`--variant`, `--json-variants`, or `--protein-change`). They are rejected for
direct sequence inputs (`--fasta`, `--peptide-csv`) because that output has no
`gene_id`, `transcript_id` or `variant` column to join on.

In a run mixing genomic variants and protein changes, gene and transcript files
can annotate both input forms. Variant files annotate only rows whose
`mutation_input` is `genomic_variant`; protein-change rows have a null `variant`
and null variant-expression values. This is absence of a coordinate, not zero
support. Use `mutation_input` when a filter must give the two input forms
different admission rules.

## How a file becomes columns

Each `--gene-expression`, `--transcript-expression` and `--variant-expression`
flag takes a spec string, `[name:]file[:id_col[:val_col]]`, and is handled in
three steps:

1. The file's format is auto-detected from its name and header (see below), or
   it is read as generic TSV/CSV.
2. Its columns are joined onto the prediction DataFrame by `gene_id`,
   `transcript_id` or `variant`, according to which flag named it. Those columns
   are present in variant-pipeline output.
3. Value columns are prefixed with the name (default: `gene`, `transcript` or
   `variant`) and lowercased.

### Auto-detected formats

| Extension / pattern | Format | Default ID column | Default value column |
|---------------------|--------|-------------------|---------------------|
| `.sf` | Salmon | `Name` | `TPM` |
| `abundance*.tsv` (with `target_id` + `tpm` header) | Kallisto | `target_id` | `tpm` |
| `.genes.results` | RSEM (gene) | `gene_id` | `TPM` |
| `.isoforms.results` | RSEM (transcript) | `transcript_id` | `TPM` |
| `.gtf` | StringTie | `reference_id` | `TPM` (or `FPKM`) |
| `.fpkm_tracking` | Cufflinks | `tracking_id` | `FPKM` |
| anything else | generic | first column | all numeric columns |

Override any of these with the full spec, `name:file:id_col:val_col`.
Cufflinks `.fpkm_tracking` files are loaded through `load_cufflinks_dataframe`,
which drops `FAIL` and `HIDATA` `FPKM_status` rows by default while keeping `OK`
and `LOWDATA` rows. StringTie `.gtf` files are loaded through
`load_gtf_expression` (filtering to `transcript` features). Use `--filter-by`
(for example `--filter-by "gene_fpkm >= 5"` or `--filter-by "transcript_tpm >= 1"`)
to threshold expression values.

### Column naming

The name prefix and the original column name are joined as `{prefix}_{column}`,
both lowercased:

| Flag | File | Original column | Result column |
|------|------|----------------|---------------|
| `--gene-expression quant.sf` | Salmon | `TPM` | `gene_tpm` |
| `--gene-expression quant.sf` | Salmon | `NumReads` | `gene_numreads` |
| `--transcript-expression abundance.tsv` | Kallisto | `tpm` | `transcript_tpm` |
| `--variant-expression isovar.tsv` | generic | `num_alt_reads` | `variant_num_alt_reads` |
| `--gene-expression mygene:quant.sf` | Salmon | `TPM` | `mygene_tpm` |
| `--gene-expression gene:quant.sf:Name:TPM` | Salmon | `TPM` | `gene_tpm` |
| `--gene-expression gene_tpm:quant.sf:Name:TPM` | Salmon | `TPM` | `gene_tpm_tpm` |

The name is a prefix, not the finished column name: to filter on `gene_tpm`,
name the source `gene` (or leave the name out), not `gene_tpm`. A column that
already starts with the name is not prefixed again, and repeating an option
numbers the default names (`gene_1`, `gene_2`).

### Transcript selection

When transcript-level expression is supplied, topiary uses it to pick the
highest-expressed transcript per variant instead of its default priority-based
selection.

## More CLI examples

```bash
# Transcript-level from Kallisto, used in the ranking
topiary \
  --vcf somatic.vcf \
  --mhc-predictor netmhcpan \
  --mhc-alleles 'HLA-A*02:01' \
  --transcript-expression kallisto/abundance.tsv \
  --filter-by "ba <= 500" \
  --sort-by "affinity.descending_cdf(500, 200) + 0.1 * transcript_tpm.log1p()" \
  --output-csv results.csv

# Variant-level read support from isovar
topiary \
  --vcf somatic.vcf \
  --mhc-predictor netmhcpan \
  --mhc-alleles 'HLA-A*02:01' \
  --variant-expression isovar_output.tsv \
  --filter-by "ba <= 500 & variant_num_alt_reads >= 3" \
  --output-csv results.csv

# All three levels at once
topiary \
  --vcf somatic.vcf \
  --mhc-predictor netmhcpan \
  --mhc-alleles 'HLA-A*02:01' \
  --gene-expression salmon_quant.sf \
  --transcript-expression kallisto/abundance.tsv \
  --variant-expression isovar_output.tsv \
  --filter-by "ba <= 500 & gene_tpm >= 5 & variant_num_alt_reads >= 3" \
  --output-csv results.csv

# Genomic variants plus a coordinate-free hotspot. The evidence threshold
# applies to genomic rows; the explicit first clause retains the hotspot.
topiary \
  --variant 7 55259515 T G \
  --protein-change EGFR T790M \
  --genome grch37 \
  --mhc-predictor netmhcpan \
  --mhc-alleles 'HLA-A*02:01' \
  --variant-expression isovar.tsv \
  --filter-by "mutation_input == 'protein_change' | variant_num_alt_reads >= 3" \
  --output-csv results.csv

# Explicit spec instead of auto-detection
topiary \
  --vcf somatic.vcf \
  --mhc-predictor netmhcpan \
  --mhc-alleles 'HLA-A*02:01' \
  --gene-expression mygene:custom_quant.tsv:ensembl_id:tpm_value \
  --output-csv results.csv
```

## From Python

`load_expression_from_spec` applies the same detection, and
`predict_from_variants` takes the loaded tables keyed by level:

```python
import pandas as pd
from topiary import TopiaryPredictor, Affinity, Column
from topiary.rna import load_expression_from_spec
from mhctools import NetMHCpan
from varcode import load_vcf

gene_name, gene_id_col, gene_df = load_expression_from_spec(
    "salmon_quant.sf", default_name="gene"
)
# gene_df has columns ["Name", "TPM"]; gene_name = "gene", gene_id_col = "Name"

expression_data = {
    "gene": [(gene_name, gene_id_col, gene_df)],
    "transcript": [],
    "variant": [],
}

predictor = TopiaryPredictor(
    models=[NetMHCpan(alleles=["HLA-A*02:01"])],
    alleles=["HLA-A*02:01"],
    filter_by=(Affinity <= 500) & (Column("gene_tpm") >= 5.0),
)

variants = load_vcf("somatic.vcf")
df = predictor.predict_from_variants(variants, expression_data=expression_data)
# df now has a "gene_tpm" column from the Salmon file
```

Readers that import another pipeline's report bring their own expression and
read-support columns under canonical names; see the
[consumer guide](consumer-guide.md#rna-and-dna-evidence) for that vocabulary.

## Standardized 4-quantity abundance vocabulary and protein synthesis rate

Steady-state proteomics combines nascent protein synthesis rate with protein
half-life and turnover, whereas HLA class I presentation supply is driven
primarily by nascent protein production per unit time. Topiary aligns its
columns and
[ranking expressions](ranking.md#protein-synthesis-odds-space-and-multi-rank-scoring)
around four distinct abundance quantities shared across
[ORFdata](https://github.com/openvax/orfdata),
[Isovar](https://github.com/openvax/isovar), `tsamerge`, Topiary,
[Vaxrank](https://github.com/openvax/vaxrank), `oncoref`, `tsarun`, and
`hitlist`, using explicit `ln_` / `log2_` / `linear_` scale prefixes so the
inverse transform is never ambiguous:

| Canonical columns | Biophysical quantity | Scale and notes |
|---|---|---|
| `tpm`, `gene_tpm`, `transcript_tpm`, `peptide_tpm`, `alt_tpm` | mRNA abundance in linear TPM | `gene_tpm` is gene-level, `transcript_tpm` is single-transcript, `alt_tpm` is mutant allele-specific, and `peptide_tpm = sum_{t: p in ORF(t)} TPM(t)` sums across coding isoforms and paralogs (excluding retained-intron, NMD, and non-coding biotypes). |
| `ln_translation_efficiency_residual` and `relative_translation_weight` | Relative translation ranking weight from ORFdata RiboNN / CPU translation model (`units="ln_compositional_regression_residual"`) | RiboNN (Zheng et al., *Nature Biotechnology* 2026) and `CenikLab/TE_model` define translation efficiency as a compositional linear regression residual in natural-log centered log-ratio (CLR) coordinates (`orfdata 0.85.x` stamps `"compositional_regression_residual"`, which Topiary accepts on read). Topiary computes `relative_translation_weight(t) = exp(ln_translation_efficiency_residual(t))` per transcript before aggregation and keeps it distinct from calibrated `translation_rate`. |
| `ln_translation_efficiency`, `log2_translation_efficiency`, and `translation_rate` (linear) | Proteins translated per mRNA (turnover-free) | Models trained on natural-log ratios `ln(RPF / mRNA)` (UTR-LM translation efficiency heads, Cao-RF, MTtrans Ribo-seq tasks; `units="ln_translation_efficiency"`) transform via `exp(alpha * score)`. Classical paired Ribo-seq `log2(RPF / mRNA)` (`units="log2_translation_efficiency"`) transforms via `2^(alpha * score)`. Direct linear Ribo-seq `RPF / mRNA` or pulse-SILAC uses `units="linear_translation_rate"`. Linear Mean Ribosome Load (`units="linear_mean_ribosome_load"` / `"mean_ribosome_load"`) is rejected from log exponentiation. Missing values stay `NaN` in tables and opt into neutrality with `.fillna(1.0)` in expressions. |
| `protein_synthesis_rate`, `alt_protein_synthesis_rate`, `relative_protein_synthesis_rate` | Nascent protein synthesis rate (turnover-free) vs. weighted TPM | `protein_synthesis_rate(p) = sum_{t: p in ORF(t)} TPM(t) * translation_rate(t)` for calibrated/log-ratio inputs; `relative_protein_synthesis_rate(p) = sum_{t: p in ORF(t)} TPM(t) * exp(ln_translation_efficiency_residual(t))` (weighted TPM, not absolute copies per cell per hour) for ORFdata compositional regression residuals. Both stay `NaN` in DNA-only tables without mRNA TPM. |
| `protein_abundance` | Steady-state protein mass or copies per cell (includes turnover) | Direct mass-spectrometry proteomics (`protein_synthesis_rate * protein_half_life`). Missing non-detections remain `NaN` and are distinct from `0.0`. |

Gene-level TPM and single-transcript maximum TPM miss two common sources of
peptide abundance error: retained-intron and nonsense-mediated-decay (NMD)
transcripts inflate gene TPM without producing protein, while peptides shared
across multiple expressed isoforms or paralogs (such as `MAGEA1/2/3/4/6`) have
their peptide supply under-counted by single-transcript `max`.

`predict_protein_synthesis_rate()` and `attach_protein_synthesis_rate()` sum
transcript-level linear TPM across all encoding coding transcripts and take a
single `transcript_translation=` input paired with explicit scale semantics so
base-*e*, base-2, and linear inputs can never be conflated:

- **Self-describing tables (`orfdata` RiboNN / CPU translation model and tagged frames)**:
  load reference tables via `load_orfdata_translation_table()` (backed by
  `orfdata.load_translation_table()` in `orfdata>=0.85.0`) or score spliced
  transcripts via `predict_orfdata_translation_weights()`, then pass
  `transcript_translation=table` directly with no redundant scale argument.
  Topiary reads the table's `units` metadata (`"ln_compositional_regression_residual"`
  or `orfdata 0.85.x` `"compositional_regression_residual"`), computes or reuses
  `exp(ln_translation_efficiency_residual)` per transcript before summing into
  `relative_protein_synthesis_rate` (weighted TPM), and keeps
  `ln_translation_efficiency_residual`, `unavailable_reasons`, and scope
  metadata explicit. Passing conflicting `translation_units=` (for example
  requesting `"log2_translation_efficiency"` or `"linear_translation_rate"` on a
  compositional-residual table) raises `ValueError`.
- **Untagged DataFrames with one canonical column**: DataFrames carrying a
  single canonical column (`ln_translation_efficiency_residual`,
  `ln_translation_efficiency`, `log2_translation_efficiency`,
  `translation_rate`, or `relative_translation_weight`) infer their scale
  automatically; ambiguous multi-column frames fail loudly.
- **Bare `{transcript_id: float}` mappings**: require explicit
  `translation_units=...` (`"ln_compositional_regression_residual"`,
  `"ln_translation_efficiency"`, `"log2_translation_efficiency"`,
  `"linear_translation_rate"`, or `"relative_translation_weight"`). Topiary
  refuses to guess log bases from numerical values alone and rejects
  `"linear_mean_ribosome_load"` / `"mean_ribosome_load"`.

```python
from topiary import (
    attach_protein_synthesis_rate,
    evaluate_scores,
    load_orfdata_translation_table,
    odds_synthesis_expression,
)

# ORFdata RiboNN reference table (units="ln_compositional_regression_residual"):
# self-describing table passed directly via transcript_translation=.
weights = load_orfdata_translation_table(
    species="human",
    assembly="GRCh38",
    ensembl_release=115,
    panel="HepG2",
)
enriched = attach_protein_synthesis_rate(
    result,
    peptide_transcripts,        # DataFrame or {peptide: [versioned_transcript_ids]}
    transcript_tpm=salmon_df,   # linear TPM (or None for DNA-only mode)
    transcript_translation=weights,
    ensembl_release=115,
)
scores = evaluate_scores(
    enriched.df,
    odds_synthesis_expression(abundance_column="relative_protein_synthesis_rate"),
)
```

Key behaviors:

- Coding-only summing: by default (`exclude_noncoding=True`), transcripts
  annotated with `is_coding=False` or a non-coding, retained-intron, or NMD
  biotype (`NONCODING_TRANSCRIPT_BIOTYPES`) are excluded while GENCODE `_PAR_Y`
  suffixes are preserved via `normalize_transcript_id()`.
- Per-transcript weighting before aggregation: computes
  `peptide_tpm = sum_{t: p in ORF(t)} TPM(t)` and either
  `relative_protein_synthesis_rate = sum_{t: p in ORF(t)} TPM(t) * weight_eff(t)`
  (for `exp(ln_translation_efficiency_residual)`) or
  `protein_synthesis_rate = sum_{t: p in ORF(t)} TPM(t) * rate_eff(t)` (for
  calibrated linear rates, natural-log `exp(alpha * score)`, or base-2
  `2^(alpha * score)`).
- Missing translation weight and DNA-only mode: in RNA mode, a transcript with
  missing or `NaN` translation efficiency, residual, or weight acts neutrally
  (`1.0`) inside the synthesis sum so expressed candidates are not dropped,
  while preserving `unavailable_reasons` and explicit `NaN` on the rate/weight
  summary when no encoding transcript has an estimate. When
  `transcript_tpm=None` (DNA-only mode), `peptide_tpm` and
  `protein_synthesis_rate` / `relative_protein_synthesis_rate` remain `NaN`.
- Scope and transcript-version checks: with `require_release_match=True`
  (default), mismatched `species`, `assembly`, `ensembl_release`, or stated
  transcript versions (for example `ENST00000290219.10` vs
  `ENST00000290219.11`, checked before version stripping), unsupported score
  `units` (including `linear_mean_ribosome_load` / `mean_ribosome_load`), or
  zero transcript-ID overlap raise `ValueError`.
- Zero GPU runtime dependencies: Topiary does not depend on PyTorch, RiboNN,
  or ViennaRNA. Precomputed Ensembl transcript tables from
  [ORFdata](https://github.com/openvax/orfdata) (`openvax/orfdata#282`) can be
  loaded via `load_orfdata_translation_table()` once installed, or supplied
  directly as any DataFrame or mapping.

See [ranking expressions](ranking.md#protein-synthesis-odds-space-and-multi-rank-scoring)
for `mhc_gene`, `where()`, `.odds()`, `.inv_rank()`, weighted `geomean()` and
`mean()`, `inv_rank_geomean()`, and `inv_rank_mean()`.
