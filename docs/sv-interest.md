# Inspect structural variant evidence

Use the same `--vcf` input for structural variants (SVs), substitutions
and short insertions or deletions. With an indexed tumor alignment,
`--bam` requests RNA reconstruction. See the [CLI guide](cli.md)
for prediction settings. Only translated products can produce peptides.
Counting rows in a fragment or prediction file misses unresolved events.

## Inspect each RNA result

Given a [Varcode](https://github.com/openvax/varcode) `VariantCollection`
named `variants` and a matching indexed BAM path `bam`, run
[Isovar](https://github.com/openvax/isovar) once and inspect every
returned result, including those without a protein.

```python
from isovar import run_isovar
from topiary import describe_isovar_result, fragments_from_isovar_result

outcomes = []
fragments = []
for result in run_isovar(variants=variants, alignment_file=str(bam)):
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
