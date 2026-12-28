# Protein Fragments

`ProteinFragment` is one record for a protein or peptide sequence, with its
source type, target region and comparator sequences. It is how Topiary runs
antigens of any origin through one pipeline: somatic variants, structural
variants, ERVs, CTAs, viral proteins, allergens, autoantigens and synthetic
constructs.

Each fragment's identity is carried onto its prediction rows, so downstream
tools such as vaxrank and vaccine-window selection can group peptides back to
the fragment they came from.

## The fragment record

```python
from topiary import ProteinFragment

f = ProteinFragment.from_variant(
    sequence="MAAVTDVGMAVATGSWDSFLKIWN",
    reference_sequence="MAAVTDVGMAAATGSWDSFLKIWN",   # WT protein
    mutation_start=10, mutation_end=11, inframe=True,
    variant="chr7:140753336",
    effect="p.Val600Glu",
    gene="BRAF",
    annotations={"vaf": 0.42, "ccf": 0.9},
)
```

Every field except `fragment_id` and `sequence` is optional. `target_intervals` carries the half-open regions within `sequence` considered targetable — its meaning depends on source type (see vocabulary below).

## Running predictions

```python
from topiary import TopiaryPredictor

predictor = TopiaryPredictor(models=[...], alleles=[...])
df = predictor.predict_from_fragments(fragments)
```

Output DataFrame columns, beyond the standard prediction fields:

| Column | Meaning |
|---|---|
| `fragment_id` | Source identity — threads back to `ProteinFragment.fragment_id` |
| `source_type`, `variant`, `effect`, `effect_type`, `gene`, `gene_id`, `transcript_id`, `transcript_name` | Propagated from the fragment |
| `mutation_input` | For fragments built from mutation effects, `genomic_variant` when the effect has a coordinate-bearing variant or `protein_change` when it does not. Available to the DSL before filtering. |
| `gene_expression`, `transcript_expression` | Propagated from the fragment |
| `overlaps_target` | `True` / `False` / NaN — whether the peptide overlaps any of the fragment's target intervals |
| `contains_mutant_residues` | Backwards-compat alias — `True` iff `source_type.startswith("variant")` AND `overlaps_target` is True |
| `wt_peptide`, `wt_peptide_length` | The direct, unmutated counterpart, derived by slicing `effective_baseline` at the peptide's offset. Only populated when the producer supplies a same-length baseline with coordinates aligned 1:1 to `sequence`; `None` otherwise or when no baseline exists. |
| `wt_value`, `wt_score`, `wt_affinity`, `wt_percentile_rank`, `wt_prediction_method_name`, `wt_predictor_version` | Populated when `TopiaryPredictor(predict_wt=True)` scores non-null `wt_peptide` values with the configured MHC model(s). Rows without a length-compatible WT peptide keep NaN values. |
| *(each annotation key)* | Flattened from every fragment's `annotations` dict. Underscore-prefixed keys (e.g. `_subsequence_offset`) are reserved for internal plumbing and never surface as columns. |

## Building a fragment from a variant effect

`fragment_from_effect(effect, padding_around_mutation)` is the varcode arm of the multi-source story — the same `ProteinFragment` a LENS or pVACseq reader produces, built from a translated variant effect instead:

```python
from topiary import fragment_from_effect

fragment = fragment_from_effect(effect, padding_around_mutation=8)
```

Two rules worth knowing before you rely on it:

- The window is clipped at the protein's **first stop codon**, so a mutation near the end yields a shorter fragment rather than a padded one. If the stop falls before the reported mutation, there is nothing to present and the function returns `None`.
- `reference_sequence` is populated **only** when the pre- and post-mutation proteins are the same length. An indel or frameshift shifts every downstream residue, so the window sliced at the same offsets would be a different piece of protein presented as a comparator — the same restriction `wt_peptide` applies.
- `annotations["mutation_input"]` records whether the effect has a genomic variant (`genomic_variant`) or is a coordinate-free named protein change (`protein_change`). The annotation becomes an output column before filtering, so variant-only evidence policies can remain explicit in mixed runs.

It returns `None` when the effect has no mutant protein sequence at all (silent, non-coding, untranslatable). That is an absence, not an error.

### Direct WT versus nearest self

`wt_peptide` has one deliberately narrow meaning: the same peptide window in a
same-length, coordinate-aligned unmutated baseline. This is the mutant/WT pairing used by the
[original differential agretopicity study](https://pubmed.ncbi.nlm.nih.gov/25245761/).
For a length-changing insertion, deletion or frameshift, slicing the baseline at
the mutant offset would not identify a homologous peptide. Topiary therefore
leaves `wt_peptide` and its prediction columns empty; it does not guess a
coordinate remapping.

This follows published
[neoantigen-characterization best practices](https://pmc.ncbi.nlm.nih.gov/articles/PMC6714459/),
which treat a same-length, no-substitution counterpart as natural for amino-acid
substitutions but generally report agretopicity as not applicable when a
frameshift, fusion or splice event creates sequence without an obvious WT
counterpart.

`self_nearest_*` answers a different question: which same-length peptide in a
chosen healthy reference proteome is most similar, and does that peptide bind
the same MHC? Use that namespace for cross-reactivity or distance-from-self
analysis. A nearest-self hit is not relabeled as a WT peptide.

## Building fragments from variants, with or without RNA

```python
from topiary import fragments_from_variants

# RNA available (BAM or CRAM): the context around each mutation is assembled from reads
fragments = fragments_from_variants(variants, alignment_file=bam_or_cram)

# Detached CRAM whose reference FASTA is not resolved via REF_PATH / @SQ UR:
fragments = fragments_from_variants(
    variants,
    alignment_file="tumor.rna.cram",
    reference_filename="GRCh38.fa",
)

# No RNA: the same variants translated from the reference
fragments = fragments_from_variants(variants)
```

**The two arms are interchangeable.** Both return `ProteinFragment`s with the
same core, so the rest of a pipeline does not change shape when the RNA does or
does not exist. What changes is what the fragments can tell you: an assembled
sequence carries the patient's other variants and whatever phasing the reads
support, and comes with counted read support; a translated one carries the
reference everywhere except the variant itself, and no read counts at all.
`annotations["sequence_source"]` says which.

Topiary inherits Isovar's RNA reconstruction settings. The default 25-residue
peptide objective requests 49 residues of observed RNA context, independently
of MHC ligand lengths. For the previous ligand-sized objective, set
`protein_context_peptide_length=max(epitope_lengths)` in Python or use
`--protein-context-peptide-length 12` for the default class I panel.
`protein_sequence_length` overrides the target directly. Reference padding
continues to use `padding_around_mutation`.

Models requiring additional processing flanks can raise the CLI's implicit
RNA target. Explicit RNA length options take precedence. A short assembly stays short
unless you explicitly enable extension. Compare the actual `n_flank` and
`c_flank` lengths with `prediction_n_flank_limit` and
`prediction_c_flank_limit` to identify shortened context. On
multi-reading-frame coding loci (such as *CDKN2A* `p16INK4a` / `p14ARF` with
Isovar >= 2.4), `fragments_from_isovar_result()`, `fragments_from_isovar_results()`,
and `fragments_from_variants()` emit one fragment per distinct expressed coding
reading frame rather than dropping the secondary frame. See the
[consumer guide](consumer-guide.md) for selection and support controls.

`reference_fallback` controls what happens when Isovar cannot assemble a protein
sequence: `"never"` (default) drops the variant, `"rna_alt"` translates from
`predicted_effect` only when Isovar measured alt RNA reads (`>= min_rna_alt_reads`,
preserving those measured counts under `sequence_source="predicted_effect_rna_alt_confirmed"`),
and `"always"` falls back for any unsupported variant (keeping measured alt counts
when present, or `sequence_source="varcode_translation"` when 0 alt reads exist).
Setting `min_flank_aa` (for example `14`) extends verified matching flanks of
short RNA-assembled sequences from `predicted_effect` under
`sequence_source="isovar_assembly_with_reference_flank"`.

By default, DNA-only translation (`alignment_file=None`) and reference fallback
emit one fragment per variant (highest transcript expression when
`transcript_expression` is given, else Varcode's top-priority transcript). Pass
`all_isoforms=True` to translate every protein-modifying transcript for each
variant in priority order and emit one fragment per distinct mutant protein
window, collapsing identical windows and recording all supporting transcript IDs
in `annotations["supporting_reference_transcripts"]`. This mirrors Isovar's
multi-reading-frame output on RNA-backed runs and avoids missing alternate
splice isoforms or dual-frame proteins (such as *ADAR* or *CDKN2A*) when RNA
reads are unavailable.

When `library_counts`
(such as `isovar.LibraryCounts.from_flagstat(...)`, Isovar >= 2.7) is passed to
`fragments_from_variants()` or `reconstruct_isovar_fragments()`, or carried in an
`RNACandidateSet`, emitted RNA fragments also carry whole-library RPM/FPM rates
(`rna_reads_per_million`, `rna_fragments_per_million` over `N_total` and
`rna_aligned_reads_per_million`, `rna_aligned_fragments_per_million` over
`N_aligned`) alongside `rna_library_*` denominator provenance annotations.
`fragments_from_effects`
is the reference arm on its own, public because a caller with variants and no
alignment file wants exactly that. Integration tests exercise RNA reconstruction with the minimum supported
and latest Isovar releases.

## Every source reaches a fragment

Four paths, one shape. They differ only in which fields they can fill:

| Source | Builder | Sequence is | Read counts |
|---|---|---|---|
| isovar | `fragment_from_isovar_result(result)` | assembled from RNA reads | **counted** (`measured`) |
| varcode | `fragment_from_effect(effect, padding)` | translated from the reference | none |
| LENS | `fragments_from_dataframe(read_lens(p).df)` | each reported peptide's context | overlapping counted; support is CDS-overlap (`approximated`) |
| pVACseq | `fragments_from_dataframe(read_pvacseq(p).df)` | the peptide itself | depth × VAF (`approximated`) |

```python
def rna_support(fragment):
    subject = fragment.rna_evidence_subject()
    if subject is None:
        return None
    field = f"n_rna_alt_{subject}"
    if not fragment.is_usable_as_biology(field):
        return None
    return fragment.n_rna_alt, fragment.is_approximate(field)
```

That function reads all four without knowing which it has: isovar returns
`(30, False)`, pVACseq returns a count with `True`, varcode returns `None`
because it has no RNA data at all. **No branching on `source_type`** — which is
the whole point of the abstraction, and why `source_type` stays biological.

`SEMANTIC_CORE` names the fields every source is expected to speak to, whether
or not it can populate them.

### RNA assembly with Isovar

Topiary uses Isovar’s argument definitions to build its CLI. The RNA engine
loads when reconstruction starts. `fragment_from_isovar_result` reads a result
that Isovar has already produced.

Isovar is the only source that *counts* the reads supporting an assembled
sequence. Everything else derives them or counts something adjacent, which is
what the derivation names record.

### Save all DNA effects

For both DNA-only and `--bam` RNA runs, `--output-effects-json effects.json`
uses [Varcode](https://github.com/openvax/varcode) to save the complete
input-stage effect graph from the same annotation pass that supplies Topiary.
It includes unselected transcripts, noncoding effects, non-actionable
structural variants (such as `<CPX>`), and retained annotation failures.
`--output-variants` remains the per-input summary.

```bash
topiary --vcf tumor.vcf --output-effects-json effects.json \
  --output-fragments selected.tsv --output-variants variants.tsv

topiary --vcf tumor.vcf --bam tumor.bam --sample-name T \
  --output-effects-json effects.json --output-isovar-dir rna \
  --output-fragments selected.tsv --output-variants variants.tsv
```

Both `fragments_from_variants` and `TopiaryPredictor.predict_from_variants`
accept `output_effects_json`. Read the saved graph without annotating again.

```python
from pathlib import Path
from varcode import DNAAnnotation

annotation = DNAAnnotation.from_json(Path("effects.json").read_text())
all_effects = annotation.effects
coding_view = annotation.select(only_coding=True)
```

The archive covers genomic inputs before transcript selection and merging
phased protein products. It excludes separately supplied protein changes.
On `--bam` RNA runs, Isovar (`isovar>=2.36.2`) writes the input-stage archive
inside the same run (recording DNA/RNA `catalog_comparison` metadata) and
retains the effects for reference fallback without running Varcode a second
time.

### Save a live RNA run

Use a new directory to keep the [Isovar](https://github.com/openvax/isovar)
outputs from the same reconstruction that supplied Topiary’s fragments.

```bash
topiary --vcf tumor.vcf --bam tumor.bam --sample-name T \
  --max-protein-sequences-per-variant 0 --output-isovar-dir rna \
  --output-variants variants.tsv --output-fragments selected.tsv
```

The command runs without an MHC predictor. Add the same output option to
a prediction run to inspect its inputs. In Python, pass
`output_isovar_dir="rna"` to `fragments_from_variants`, or call
`write_isovar_results(results, "rna", sample_id="T", source="tumor.bam")`
on live results. Exporting buffers the results in memory. The destination
must be new and its parent must exist. Use the same sample and alignment
source throughout reconstruction and export. Topiary verifies that Isovar can
read the candidate file before making the directory visible.

| File | What it records |
|---|---|
| `rna/results.tsv` | Isovar’s per-result table, including failed filters, empty results, and whole-library RPM/FPM columns when `library_counts` is given |
| `rna/hypotheses.json`, `rna/hypotheses.tsv` | Events and retained protein hypotheses, with the table for inspection |
| `rna/candidates.json` | Isovar’s candidate set built with `IsovarRunConfig` (`retention_policy`, `run_settings`, `library_ids`, and supported RNA candidate families) |
| `variants.tsv` | Topiary’s assessment for each input, including `rna_outcomes`, `predicted_effect_stage`, and final fragment IDs |
| `selected.tsv` | Fragments selected for prediction |

Zero removes Isovar’s retention limit (`max_protein_sequences_per_variant=0`
in Python or `--max-protein-sequences-per-variant 0` at the CLI). A file can
only contain hypotheses the run kept. To review all retained alternatives, run
`topiary --input-isovar rna/hypotheses.json --output-fragments alternatives.tsv`.
Each loaded fragment records candidate disposition annotations
(`isovar_rank`, `isovar_representative`, `isovar_passes_all_filters`,
`isovar_protein_sequence_limit`, `isovar_protein_hypotheses_complete`, and
`isovar_is_amino_acid_changing` for ncORFs). To recover the live
representative view from saved exports, pass
`fragments_from_isovar(..., require_passing_filters=True, only_representatives=True)`
in Python or `--isovar-passing-only --isovar-representatives-only` at the CLI.

### Read live or archived candidates

Use the same call for an Isovar candidate set, its dictionary, or a JSON or
JSON.gz path. The sample and source come from Isovar. Optional `sample_name`
and `source_label` must match the recorded `sample_id` and `source`.

```python
from topiary import fragments_from_isovar

fragments = fragments_from_isovar("rna/candidates.json", require_passing_filters=True)
```

Use Python booleans for the selection options. A failed filter is visible
in both `isovar_passes_all_filters` and `isovar_reasons`. Measured counts must
be nonnegative integers. Missing counts stay unknown.

Both `fragment_from_rna_candidate` and `fragments_from_isovar` accept
expression mappings keyed by gene or transcript ID. A multi-gene record
retains the complete identifier lists in its annotations. Its gene and
transcript fields stay unset because the lists can have different orders.
A single gene with several transcripts can still receive gene expression.

In each `rna_outcomes` entry, compare `retained_protein_count` and
`representative_protein_count` with `passes_all_filters` and
`selected_fragment_ids`. The latter records selection during RNA processing.
The row’s final `fragment_ids` also includes later DNA fallback products.
`reconstruction` records the effective Isovar settings. For CLI runs,
`rna_context_source` distinguishes the Isovar default, an explicit length
and extra sequence requested for model flanks.

With `--bam`, omitting `--nc-orf-catalog` uses Isovar’s default screen.
Compare `nc_orf_candidate_count` with `nc_orf_emission_requested` and
`nc_orf_fragments` to see how many assessed candidates were emitted.
Use `--nc-orf-catalog bundled` to include candidates or
`--nc-orf-catalog none` to disable the screen.

## One vocabulary across readers

Both readers describe expression the same way, so a filter does not have to
know which produced the frame:

| Column | Meaning |
|---|---|
| `gene_expression` | Gene-level abundance. On LENS also available as `gene_tpm` (its native spelling), with the original string in `gene_tpm_raw` |
| `transcript_expression` | Transcript-level abundance, where the source has it |
| `variant_allele_expression` | Abundance attributed to the variant allele — an estimate; see below |
| `*_method` | How each of those was obtained |

## RNA evidence, and knowing which fields are real

Beyond `gene_expression` / `transcript_expression`, a fragment can carry
read-level evidence:

| Field | Meaning |
|---|---|
| `n_rna_overlapping_reads` / `n_rna_overlapping_fragments` | Reads or fragments spanning the variant position |
| `n_rna_alt_reads` / `n_rna_alt_fragments` | Reads or fragments supporting the variant allele |
| `n_rna_ref_reads` / `n_rna_ref_fragments` | Reads or fragments supporting the reference allele |
| `n_rna_other_reads` / `n_rna_other_fragments` | Reads or fragments supporting neither reference nor alt |
| `n_rna_alt_reads_supporting_protein_sequence` / `n_rna_alt_fragments_supporting_protein_sequence` | Reads or fragments supporting *this assembled protein sequence*, not merely the allele |

These are not derivable from a TPM, which is why they are fields rather than
annotations.

**`None` is unknown; it is not `0`.** A source with no read data leaves them
`None`. A source that looked and found no support sets `0`. A consumer must be
able to tell those apart, so ask
`fragment.is_known("n_rna_alt_reads")` rather than testing truthiness — and the
distinction survives writing to and reading from a TSV.

Different sources populate different subsets, and some of them *estimate*. So a
fragment can also say how real each populated field is:

```python
from topiary import ProteinFragment, APPROXIMATED, SYNTHESIZED

ProteinFragment(
    fragment_id="...",
    sequence="...",
    variant="chr1:100:N>N",       # invented by the loader; not real alleles
    n_rna_alt_reads=12,           # reconstructed as depth x VAF, not counted
    field_provenance={
        "variant": SYNTHESIZED,
        "n_rna_alt_reads": APPROXIMATED,
    },
)
```

| Provenance | Meaning |
|---|---|
| `"measured"` | Observed directly from data |
| `"approximated"` | Derived or estimated — e.g. read counts as depth × VAF |
| `"synthesized"` | A placeholder the loader invented because the source supplied none |

A field not named in the mapping is unqualified: it means what it says.

Read it through the accessors rather than the dict:

| Call | Answers |
|---|---|
| `is_known(name)` | Does the field carry a value at all? |
| `provenance_of(name)` | How real is it, or `None` if unqualified |
| `is_approximate(name)` | Was it estimated rather than observed? |
| `is_usable_as_biology(name)` | May it be interpreted as a fact about the sample? |

`is_usable_as_biology` is the one that matters for correctness: it is `False`
for an absent field *and* for a synthesized one. Anything that annotates variant
effects, reannotates transcripts, or otherwise treats a value as biology must
check it and refuse rather than compute on a placeholder.

Together with the provenance mapping, this is what lets a consumer read every
source without branching on `source_type`, as in the
[`rna_support` example above](#every-source-reaches-a-fragment): every source
produces the same shape, and they differ only in which fields are populated and
how real those fields are.

## source_type vocabulary (recommended, not enforced)

Free-form string. Topiary never interprets it; used for display and DSL filtering. Colon subtyping is convention.

| Category | Values |
|---|---|
| Variant, small | `variant:snv`, `variant:indel`, `variant:frameshift`, `variant:stop_gain`, `variant:stop_loss`, `variant:start_loss`, `variant:exon_loss`, `variant:alternate_start` |
| Structural variant | `sv:fusion`, `sv:tandem_duplication`, `sv:inversion`, `sv:translocation`, `sv:cryptic_exon`, `sv:large_insertion`, `sv:large_deletion` |
| Aberrant expression | `erv`, `cta`, `tumor_overexpressed`, `intron_retention`, `utr`, `novel_orf` |
| Pathogen | `viral`, `viral:hpv16`, `viral:hiv`, `bacterial`, `parasitic` |
| Environmental | `allergen`, `allergen:plant`, `allergen:food`, `allergen:mold`, `allergen:dander` |
| Self / autoimmunity | `self`, `autoantigen`, `autoantigen:myelin` |
| Synthetic | `synthetic`, `designed` |

Producers are free to invent new subtypes.

## target_intervals — geometry per source type

Reader frames preserve recoverable target geometry through
`fragments_from_dataframe` (and public helpers
`mutation_intervals_from_positions` / `map_peptide_intervals`):

- **pVACseq**: `Pos` / `Mutation Position` normalizes into JSON zero-based
  half-open `mutation_intervals_in_peptide` (disjoint positions stay disjoint;
  legacy start/end columns populate only for contiguous intervals; missing
  positions stay unknown). When shifted onto a longer context, only an exact,
  unique peptide match is mapped (`annotations["target_interval_status"]`).
- **LENS**: `mut_aa_pos` is preserved raw as `reported_mut_aa_pos` rather than
  guessed into whole-sequence targets, with pipeline `source` and biological
  `antigen_source` / `source_type` kept separate.
- **Filtering & comparators**: `only_novel_epitopes=True` keeps windows
  overlapping known target intervals (including junctions) and excludes unknown
  geometry; `overlaps_target` is source-independent while
  `contains_mutant_residues` is a variant-only alias. Reported WT peptides fill
  `reference_sequence` only when the fragment is that exact peptide (otherwise
  kept as `reported_wt_peptide`), and explicit `reference_sequence` /
  `germline_sequence` columns are preserved.

[Varcode](https://github.com/openvax/varcode) predicts protein consequences
for a transcript path. [Isovar](https://github.com/openvax/isovar) reports which
parts of a path have RNA support. Topiary uses the supplied locations to test
peptide overlap. [Vaxrank](https://github.com/openvax/vaxrank) applies the
evidence requirements for antigen selection. Overlap alone cannot establish
tumor specificity.

For a clean boundary at `k`, a peptide must satisfy `start < k < end` in
zero-based coordinates. The same rule applies to a deletion, skipped exon or
fusion joining intact codons. A split codon occupies one residue. Keep
separated changes as separate intervals so the intervening residues remain
outside the target.

| source_type | `target_intervals` |
|---|---|
| `variant:snv` at position k | `[(k, k+1)]` |
| `variant:indel` (in-frame insertion) at k, length L | `[(k, k+L)]` |
| `variant:indel` (in-frame deletion) at k | `[(k, k)]` — the junction where formerly-distant residues now sit together |
| `variant:frameshift` at k | `[(k, len(sequence))]` — everything downstream is novel (sequence should be truncated at the new stop) |
| `sv:fusion` (in-frame, coding-coding) with junction at k | `[(k, k)]` for a clean join, `[(k, k+1)]` for a split codon |
| `sv:fusion` onto non-coding partner with junction at k | `[(k, len(sequence))]` — readthrough translation is all novel |
| `sv:tandem_duplication` with breakpoints at k1, k2 | `[(k1, k1+1), (k2, k2+1)]` — breakpoints only; duplicated bulk is self |
| `sv:inversion` within coding region [a, b] | `[(a, b)]` — reversed translation is entirely novel |
| `sv:cryptic_exon` (in-frame inclusion) at [a, b] | `[(a, b)]` |
| `sv:cryptic_exon` (frameshift inclusion) at [a, b] | `[(a, len(sequence))]` |
| `erv`, `cta` | Producer-computed non-self regions (based on the producer's definition of "self" — healthy-tissue expression, homology to non-CTA proteins). `None` when the producer can't decide. |
| `viral`, `allergen` | Immunodominant / IgE-reactive hotspots if known; `None` otherwise |

`None` means unspecified — downstream tools decide whether to treat as "whole sequence." Empty list `[]` explicitly means "nothing targetable."

### Read and crop fusion translations

`fragments_from_fusions` accepts a caller file, DataFrame, single mapping,
iterable of mappings or Isovar candidate set. For
[STAR-Fusion](https://github.com/STAR-Fusion/STAR-Fusion/wiki), use the
coding-effect table with `FUSION_TRANSL` and a valid `CDS_LEFT_RANGE` or
junction marker. For [Arriba](https://github.com/suhrig/arriba/wiki/05-Output-files),
a single pipe marks the join. Each `?` occupies one amino-acid position
and becomes `X`. Multiple delimiters and unsupported characters raise an
error. A translation without a location cannot establish a junction.
A valid header with no calls returns an empty list. The reader logs the
number of untranslated rows skipped.

```python
from topiary import fragments_from_fusions

fragment, = fragments_from_fusions(
    dict(gene1="EIF3K", gene2="CYP39A1", peptide_sequence="KLAEMLGDLS|aGLKTRVFL"),
    padding_around_junction=2,
)
assert fragment.sequence == "LSAGL"
assert fragment.target_intervals == [(2, 3)]
assert fragment.annotations["source_sequence_offset"] == 8
```

`ProteinFragment.window_around_targets(padding)` shifts the intervals and
slices aligned comparators with the sequence. When it crops, the annotations
retain the source fragment ID, source sequence length and zero-based offset.
The input itself can be partial. With zero padding a clean join alone has
no residues, so the reader omits the empty window.

`min_supporting_reads` and `--min-fusion-reads` use the reported fragment
count when available, including zero. Otherwise they use reads. Missing
support fails a requested threshold. Table counts measure support for the
fusion call (`rna_support_scope="fusion_call"`). Using those counts for a
particular translation is an approximation, marked in `field_provenance`.
Isovar supplies its own evidence scope. Caller confidence and frame filters
require the corresponding classifications. The table reader keeps a row's
`sample_name` or `sample_id`. Distinct callers, breakpoints
and transcript pairs retain separate IDs. Identical observations coalesce
and conflicting measurements for the same observation raise an error.

## Reference vs germline

```python
reference_sequence: str | None      # canonical (Ensembl, RefSeq, reference strain)
germline_sequence: str | None       # patient / strain-specific baseline
```

The DSL's `wt.*` scope reads `effective_baseline`:

```python
@property
def effective_baseline(self) -> str | None:
    return self.germline_sequence if self.germline_sequence is not None else self.reference_sequence
```

Germline takes precedence when populated; reference is the fallback. Both `None` → `wt.*` returns NaN.

| source_type | typical `reference_sequence` | typical `germline_sequence` |
|---|---|---|
| `variant:*` | Canonical WT from varcode/Ensembl | Patient's non-tumor protein if available |
| `sv:*` | Usually `None` | `None` |
| `viral[:strain]` | Reference-strain protein | `None` (patient has no germline virus) |
| `erv` | `None` | `None` |
| `cta` | Canonical protein (equals `sequence`) | Same as reference (CTAs are non-neoantigens) |
| `autoantigen` | Canonical (UniProt MBP etc.) | Patient-specific with SNPs — can matter for TCR specificity |
| `allergen` | Canonical isoform | `None` (patient doesn't have it) |
| `synthetic` | Natural parent if any, else `None` | `None` |

## Reserved DSL scope: `self_nearest`

For cross-reactivity filtering — "what's the closest peptide in essential healthy tissues, and does it also bind this MHC?"

Topiary computes these when you give it a reference proteome: `TopiaryPredictor(self_proteome=..., predict_self_nearest=True)` fills the similarity columns from `SelfProteome.nearest()` and then scores each `self_nearest_peptide` at its row's own allele, filling `self_nearest_value` / `_score` / `_percentile_rank`. That second half is the one a cross-reactivity judgement turns on — a near-identical self peptide the patient's MHC never presents is not the same risk as one it does.

The self peptide is scored **without flanking context**: it comes from the reference proteome, and `nearest()` reports its gene, transcript and offset but not the residues either side. Kinds that read flanks — antigen processing, and presentation where its model uses them — are therefore scored on the peptide alone; affinity and stability are unaffected.

Without `predict_self_nearest`, producers may populate the columns externally
(via BLAST or edit distance against a healthy-tissue proteome with their own
definition of "self"). The DSL scope just reads `self_nearest_*` columns. When
columns are absent, `self_nearest.*` returns NaN.

Reserved column namespace:

| Column | Meaning |
|---|---|
| `self_nearest_peptide` | Closest healthy-tissue peptide at the same length |
| `self_nearest_peptide_length` | (Trivially same as the mutant) |
| `self_nearest_edit_distance` | Producer-chosen distance metric (Hamming / Levenshtein / BLAST score) |
| `self_nearest_gene` | Source gene of the nearest-self hit |
| `self_nearest_gene_id`, `self_nearest_transcript_id` | Provenance |
| `self_nearest_tissues` | Which healthy tissues the source gene is expressed in |
| `self_nearest_value`, `self_nearest_score`, `self_nearest_percentile_rank` | MHC binding of the nearest-self peptide, paired to the same allele |

```python
from topiary import Affinity, Column, apply_filter, self_nearest

# Drop neoepitopes too similar to healthy-tissue self
df = apply_filter(
    df,
    (Affinity.score >= 0.5) & (Column("self_nearest_edit_distance") >= 3),
)

# Ranking that penalizes cross-reactivity
ranking = Affinity.score - 0.5 * self_nearest.Affinity.score
```

## IO

```python
from topiary import read_fragments, write_fragments

write_fragments(fragments, "fragments.tsv")
loaded = read_fragments("fragments.tsv")
```

TSV format: one row per fragment. Scalar fields map to same-named columns.
`target_intervals`, `field_provenance`, and `annotations` are JSON-encoded in
their own columns. Missing columns on read fall back to field defaults; unknown
columns raise. Evidence names from 5.47 and earlier are migrated through
`RENAMED_COLUMNS`, including direct constructor keywords, compatibility
attribute reads, and keys inside `field_provenance`. New dictionaries and TSVs
always emit only the assay-scoped names.

For single-fragment / API use: `fragment.to_dict()`, `fragment.to_json()`, and
the `from_dict` / `from_json` classmethods.

Construction and JSON/TSV serialization normalize NumPy scalars (`bool_`,
integers, floats) to native Python equivalents, unwrap string-backed enums to
their underlying text, and serialize nested dataclasses as dicts without
mutating inputs (exposed via `topiary.normalize_python_types(value, dataclasses_as_dict=True)`).
Strings like `"False"` stay strings; unsupported types (dates, decimals, arrays,
complex numbers) are left intact so precision/units are never silently dropped —
pass `fragment.to_json(default=your_encoder)` for custom encoding.

## Identity

`fragment_id` names the candidate; `(sample_name, fragment_id)` names the record. Two fragments with the same pair are equal and hash-equal, regardless of other content (see [Identity and RNA outcomes](#identity-and-rna-outcomes)). Use `make_fragment_id(prefix, sequence, variant=..., qualifiers=...)` for a deterministic content-derived id with a readable prefix:

```
BRAF_p.Val600Glu__a1b2c3d4
EWSR1-FLI1_fusion__3c8e4b91
erv_Hsap38.chr7.64991215__7f2e89a1
HPV16_E6__5f6a1c23
__4f9c2a8e                  # no metadata → hash-only fallback
```

Prefix is sanitized to `[A-Za-z0-9._:-]`; runs of other characters collapse to `_`. Hash is 8 hex chars of SHA-1 over `sequence`, the optional `variant` and any `qualifiers` — the other values a producer groups records by, such as a reported peptide. Without qualifiers the id is unchanged from earlier releases.

Starting in 6.43, `ProteinFragment.from_variant` includes the source type,
gene ID, reference and germline sequences, and sorted unique target intervals
in generated IDs. If several transcripts produce the same window, changing
the representative transcript leaves the ID unchanged. Junction IDs still
include the transcript ID and junction interval.
Both factories accept the usual observation fields, including `sample_name`,
RNA counts and `field_provenance`. Reading an archive preserves its stored
IDs. Regenerate dependent tables together before joining on newly computed IDs.

## Identity and RNA outcomes

A record is one observation of a candidate: the pair `(sample_name,
fragment_id)`. `fragment_id` names the candidate, and `sample_name` names
which sample (or library, or analysis policy) observed it. The same candidate
seen in two samples is two records sharing one ID. They may differ in evidence,
but not in the candidate itself (`CANDIDATE_FIELDS`: sequence, target
intervals, reference and germline sequences).

- `fragments_from_dataframe` derives the ID from everything it groups rows by:
  source, variant, transcript (`transcript_id` or pVACseq's `transcript`),
  reported peptide and sequence. Each row can use either transcript column.
  If both are populated they must agree. A frame's `sample_name` column fills the
  field. A LENS context reported for several peptides becomes one fragment
  per peptide, each with that peptide's evidence and
  `annotations["reported_peptide"]`. Rows describing the same fragment that
  disagree about its evidence raise.
- `fragments_from_variants(..., sample_name="T1")` and
  `fragments_for_sample(fragments, "T1")` label observations from any source.
  The label is kept exactly and is checked before any alignment is read.
- Prediction scans each candidate once and writes one row per observation.
  `sample_name` comes from the fragment, never from a model or cache (blank
  when unlabelled), so `aggregate_evidence_across_samples` pools a candidate
  across samples with its default keys.

`unique_fragments(records)` keeps the first record per `(sample_name,
fragment_id)` and coalesces repeats that hold the same content. It raises,
naming the fields that differ, on conflicting content or on one ID naming
different candidates. Content is compared by passing it through fragment IO
itself, so a record and its own `write_fragments` round trip always agree
(`5` and `5.0`, NaN, blank or `"None"` text and `None`, tuples and lists,
numbers in text fields). A value IO cannot store cannot be compared, and
fails explicitly. Prediction runs this check before any model, preventing
silent last-record overwrites.

`describe_isovar_result(result)` returns a JSON-compatible diagnostic record for
every completed upstream result (including empty/filtered reconstructions),
preserving read/template counts, transcript IDs, failed filter names, and both
coordinate systems separately: `protein_sequence_mutation_*` (RNA-assembled
interval, aliased by `mutation_start` / `mutation_end`) vs
`predicted_effect_aa_mutation_*` (DNA-only effect offset, null when splice
alternatives or start-loss are ambiguous). `passing` reflects recorded upstream
filters only, not clinical eligibility; acquisition errors must be reported
separately rather than as biological negatives.

## What's not in this release

- **Binding-aware cross-reactivity axes** (`self_mimic_*`, `self_strongest_nearby_*`, `self_nearest_candidates`) — the sequence-level `self_nearest_*` columns are computed by `SelfProteome` / `predict_self_nearest`; the axes that also require MHC prediction on each candidate are not implemented ([#412](https://github.com/openvax/topiary/issues/412)).
- **Dedicated Isovar fragment-file loader** (`read_isovar_fragments`) — separate
  work. Existing in-memory results compose through `fragment_from_isovar_result`.
  [Native Exacto](exacto.md) now has `read_exacto_fragments`; pVACseq composes
  through `fragments_from_dataframe(read_pvacseq(...).df)`.
