# Inspect structural variant evidence

Use the same `--vcf` input for structural variants (SVs), substitutions
and short insertions or deletions. With an indexed tumor alignment,
`--bam` requests RNA reconstruction. See the [CLI guide](cli.md)
for prediction settings. Only translated products can produce peptides.
Counting rows in a fragment or prediction file misses unresolved events.

## Follow each genomic input

```bash
topiary --vcf tumor.vcf --output-variants variants.tsv.gz \
  --output-fragments products.tsv
```

Add `--bam tumor.bam` to inspect RNA reconstruction or
`--output-variant-exons exons.tsv.gz` for reference exon annotation.
These tables can also accompany a prediction run. Each row in
`variants.tsv.gz` names a loaded allele. Varcode applies the usual input
filters first. Topiary reads the original VCF and MAF records a second
time for this report to preserve caller IDs and repeated nominations
without repeating translation. For a preloaded Python collection, only
records retained by the caller are available.

Use the same `variants` and indexed `bam` in Python.

```python
from topiary import VariantReport, fragments_from_variants

report = VariantReport()
products = fragments_from_variants(variants, alignment_file=bam, variant_report=report)
rows = list(report.rows())
```

- `sources` retains the input records. Nested TSV cells use JSON.
- `dna_effects` counts effects evaluated on the reference or fallback path
  before protein selection. `dna_reasons` records unresolved annotations.
  Isovar's own predicted effect stays with its RNA result in `rna_outcomes`.
- `rna_status` records whether Isovar assessed the call. A call can specify
  an interval but leave the breakpoint locations or connections unknown.
  If Isovar lacks enough information to start reconstruction, the report
  uses `unresolved_geometry`. This status says nothing about read support.
  Other cases include `not_run`, `unresolved_source` and `missing_result`.
  Multiple outcomes remain separate in `rna_outcomes`.
- `fragment_ids` joins to the fragment export before peptide filtering.
  Phased variants may share a product. A reference fallback can produce
  a fragment even when RNA assembly failed.
- `input_index` joins the optional exon table within a run. Coordinates
  are one-based and inclusive. A reference span, insertion cut or breakend
  can touch many transcripts. Reference flanks alone establish neither a
  splice junction nor a translated product.

## Inspect each RNA result

Given a [Varcode](https://github.com/openvax/varcode) `VariantCollection`
named `variants` and a matching indexed BAM path `bam`, run
[Isovar](https://github.com/openvax/isovar) once and inspect every
returned result, including those without a protein.

```python
from isovar import ProteinSequenceCreator, run_isovar
from topiary import describe_isovar_result, fragments_from_isovar_result

outcomes = []
fragments = []
creator = ProteinSequenceCreator(
    variant_sequence_assembly=True, protein_context_peptide_length=12,
)
for result in run_isovar(
    variants=variants, alignment_file=str(bam), protein_sequence_creator=creator,
):
    outcome = describe_isovar_result(result)
    outcomes.append(outcome)
    if outcome["status"] == "passing":
        fragments.extend(fragments_from_isovar_result(result))
```

Each entry in `outcomes` describes one returned result. To audit an
entire input catalogue, also account for calls that never reached
Isovar. A failed input or missing alignment cannot establish zero support.

## Interpret an empty result

| Status | Interpretation |
|---|---|
| `unassessed` | A scan limit stopped reconstruction. Support counts are missing. |
| `no_usable_reads` | The completed assessment recorded zero usable reads. |
| `no_alt_reads` | Reads were observed but none supported the alternate allele. |
| `filtered` | A reconstructed protein failed one or more recorded filters. |

For a stopped scan, inspect `sv_rna_budget_exceeded` for the reason
and `sv_rna_budget` for work performed and configured limits.
`scanned_records` counts alignment records examined during the search.
It does not measure support for a junction or a translated protein.
See the [API reference](api.md) for other outcomes and coordinate conventions.
