# Inspect structural variant evidence

Use the same `--vcf` input for structural variants (SVs), substitutions
and short insertions or deletions. With an indexed tumor alignment,
`--bam` requests RNA reconstruction. See the [CLI guide](cli.md)
for prediction settings. Only translated products can produce peptides.
Counting rows in a fragment or prediction file misses unresolved events.

## Breakpoint positions and genomic adjacencies

A breakpoint position tells you where a DNA segment ends. A genomic
adjacency tells you which two DNA ends join and in which orientation.
A complex call can report an interval without identifying those joins.
See [Varcode's guide to structural calls](https://github.com/openvax/varcode/blob/main/docs/structural_variants.md#interpret-a-structural-call)
and [VCF 4.5, section 5.4](https://samtools.github.io/hts-specs/VCFv4.5.pdf).

An RNA splice junction describes where splicing joins two segments of a
transcript. For example, exon skipping can join exons 1 and 3 in RNA
while exon 2 remains in the DNA. Report the genomic and RNA observations
separately.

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
- `rna_status` records whether [Isovar](https://github.com/openvax/isovar)
  assessed the call. Multiple outcomes remain separate in `rna_outcomes`.
- `fragment_ids` joins to the fragment export before peptide filtering.
  Phased variants may share a product. A reference fallback can produce
  a fragment even when RNA assembly failed.
- `input_index` joins the optional exon table within a run. Coordinates
  are one-based and inclusive. A reference span, insertion cut or breakend
  can touch many transcripts. Reference flanks alone establish neither a
  splice junction nor a translated product.

## Interpret an empty RNA outcome list

When `rna_outcomes` is empty, check `rna_status`.

- `not_run` means RNA reconstruction was not requested.
- `unresolved_source` means the source record could not be resolved to a variant.
- `no_reconstruction_target` means Isovar could not identify a target to
  assess for this structural variant.
- `missing_result` means RNA reconstruction was requested but no result
  or more specific reason was available.

A single breakend or an insertion site can give Isovar a target even
when the full genomic adjacency is unknown. An empty list says nothing
about read support. A completed assessment with zero usable reads has
an outcome with status `no_usable_reads`.

### Update filters for Topiary 6.26.0

In `VariantReport.rows()` and `--output-variants`, `no_reconstruction_target`
replaces `unresolved_geometry`. Only the label changed. For a table
containing both older and newer reports, select these rows with
`df["rna_status"].isin(["unresolved_geometry", "no_reconstruction_target"])`.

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
