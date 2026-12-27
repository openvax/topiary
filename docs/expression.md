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

## Peptide-level coding-transcript TPM and translated flux

Gene-level TPM and single-transcript maximum TPM miss two common sources of
peptide abundance error: retained-intron and nonsense-mediated-decay (NMD)
transcripts inflate gene TPM without producing protein, while peptides shared
across multiple expressed isoforms or paralogs (such as `MAGEA1/2/3/4/6`) have
their peptide supply under-counted by single-transcript `max`.

`compute_peptide_translated_flux()` and `attach_translated_flux()` sum
transcript-level linear TPM across all encoding coding transcripts and
optionally weight each transcript by predicted log2 translation efficiency
(`TE = log2(RPF / mRNA)`):

```python
from topiary import (
    attach_translated_flux,
    odds_flux_expression,
    evaluate_scores,
)

enriched = attach_translated_flux(
    result,
    peptide_transcripts,        # DataFrame or {peptide: [transcript_ids]}
    transcript_tpm=salmon_df,   # linear TPM (or None for DNA-only mode)
    transcript_te=te_df,        # log2 TE per transcript (optional)
    alpha=1.0,
    ensembl_release=115,
)
scores = evaluate_scores(enriched.df, odds_flux_expression())
```

Key behaviors:

- **Coding-only summing:** By default (`exclude_noncoding=True`), transcripts
  annotated with `is_coding=False` or a non-coding / retained-intron / NMD
  biotype (`NONCODING_TRANSCRIPT_BIOTYPES`) are excluded while GENCODE `_PAR_Y`
  suffixes are preserved via `normalize_transcript_id()`.
- **Per-transcript TE weighting:** Computes
  `coding_tx_tpm_sum = sum_{t: p in ORF(t)} TPM(t)` and
  `translated_flux = sum_{t: p in ORF(t)} TPM(t) * 2^(alpha * TE_eff(t))`.
- **Missing TE and DNA-only mode:** In RNA+TE mode, missing or `NaN` TE (such
  as unannotated canine 5' UTRs or novel transcripts) is treated neutrally as
  `0.0` (`2^0 = 1.0`) so expressed candidates are not dropped, while the
  `translation_efficiency` column preserves explicit `NaN`. When
  `transcript_tpm=None` (DNA-only mode), `coding_tx_tpm_sum` remains `NaN` and
  `translated_flux` equals `2^(alpha * TE)`.
- **Ensembl release checks:** With `require_release_match=True` (default),
  mismatched `ensembl_release` metadata or zero transcript-ID overlap between
  `peptide_transcripts` and `transcript_tpm`/`transcript_te` raises
  `ValueError` instead of silently zeroing expression.
- **Zero GPU runtime dependencies:** Topiary does not depend on PyTorch,
  RiboNN, or ViennaRNA. Precomputed Ensembl transcript TE tables from
  [orfdata](https://github.com/openvax/orfdata) (tracked in
  `openvax/orfdata#282`) can be loaded via
  `load_orfdata_translation_efficiency()` once installed, or supplied directly
  as any DataFrame or mapping.

See [ranking expressions](ranking.md#translated-flux-and-odds-space-scoring)
for the matching `TranslatedFlux`, `TranslationEfficiency`, `LocusWeight`,
`.odds()`, and `.inverse_rank()` DSL helpers.
