# Consumer guide

The prediction, evidence and ranking interfaces a downstream consumer such as
Vaxrank reads, and the rules that keep its numbers attributable. For release
history and migrations, see the
[changelog](https://github.com/openvax/topiary/blob/master/CHANGELOG.md); for
table-only combination, ORF/RNA evidence, additive re-scoring and the Vaxrank
handoff, see [combining sources](combined-sources.md) (5.68.0 and newer).

## The shortest useful version

```python
from topiary import read_lens, evaluate_scores, resolve_default_methods
from topiary.ranking import parse

df = read_lens(path).to_long().df

scores = evaluate_scores(
    df,
    parse("affinity.value.logistic_normalized(350, 150) * (n_rna_alt > 5)"),
    default_methods=resolve_default_methods(df),
)
```

Every reader produces the same column vocabulary, so that expression runs
unchanged against LENS, pVACseq, or a predictor's own output.

## RNA and DNA evidence

Columns come in three layers, and a portable filter reads layer 1.

1. Canonical cross-source — same meaning from every reader.
2. Canonical unit-specific — `n_rna_alt_reads` / `n_rna_alt_fragments`, present
   only where a source reports both units and they differ.
3. Source-prefixed originals — `lens_vaf`, `pvacseq_tumor_dna_vaf`: exactly the
   number the tool printed, never reinterpreted. Find them with
   `source_columns(df)`, or `source_columns(df, "lens")` for one tool.

Readers share the vocabulary, not the column set: a reader emits a column only
where its source can answer it.

| Column | Meaning |
|---|---|
| `n_rna_alt` | Evidence supporting the variant allele |
| `n_rna_ref` | Evidence supporting the reference allele |
| `n_rna_other` | Evidence supporting neither — a third allele, error, or nearby indel |
| `n_rna_overlapping` | Evidence covering the position (total coverage) |
| `rna_vaf` | Variant allele fraction |
| `rna_evidence_subject` | `"reads"` or `"fragments"` — what those counts count |
| `rna_evidence_method` | How they were obtained |
| `rna_alt_expression` | Abundance attributed to the variant allele |
| `rna_alt_expression_method` | How that was obtained |
| `gene_expression` | Gene-level abundance |
| `transcript_expression` | Transcript-level abundance, where separately stated |
| `sequence_source` | How the protein sequence came to exist |

DNA support has the same shape, so a filter written against RNA depth
becomes the DNA one by changing three letters: `n_dna_alt`, `n_dna_ref`,
`n_dna_other`, `n_dna_overlapping`, `dna_vaf`, `dna_evidence_subject`,
`dna_evidence_method`. There is no DNA expression pair — abundance is a
transcript property.

`n_rna_other` / `n_dna_other` are absent unless the source counted the
reference independently. Where topiary derived `ref` as `depth - alt`, that
figure already absorbs the other alleles, so reporting a difference of zero
would assert a clean locus nobody checked.

A column is omitted, not nulled, where the source cannot answer it. A
pVACseq aggregated report states a DNA VAF but no DNA depth, so it gets
`dna_vaf` and no `n_dna_*` at all — a column full of nulls would make
`available_evidence_columns()` report a capability the source lacks.

This holds on every path. LENS emits no `rna_alt_expression`
(it has no DNA VAF to scale abundance by, and its `vaf` never names its
assay), and a prediction run where nobody supplied expression emits no
`gene_expression`. That changes filter behaviour: `gene_expression > 1` against
such a frame raises instead of evaluating to NaN and silently emptying your
candidate list.

So check which columns are present before naming one in a config that has to run
against more than one source:

```python
from topiary import available_evidence_columns, EVIDENCE_COLUMNS

missing = set(EVIDENCE_COLUMNS) - set(available_evidence_columns(df))
```

Naming an absent column in an expression raises rather than evaluating to
NaN:

```
transcript_expression > 1  on a pVACseq aggregated frame
  ValueError: Column 'transcript_expression' not found in DataFrame.
              Did you mean: ['gene_expression', 'rna_alt_expression', ...]
```

That is the intended behaviour — a silent NaN would drop every row in a filter
and say nothing. The alternative, emitting all-null columns everywhere, is
worse: a column that is present and empty asserts the question was asked and
answered as nothing. Absent beats substituted here as everywhere else.

Concretely, a pVACseq *aggregated* report has gene-level `RNA Expr` but no
separately stated transcript-level abundance, so it has no
`transcript_expression`; a LENS file without a `tpm` column has no
`gene_expression` either.

`n_rna_alt`, `rna_evidence_subject` and `rna_evidence_method` are present
wherever a source can determine variant support, which is what makes a
threshold written against `n_rna_alt` portable — whatever unit that source
counts in. Coverage without a usable fraction can still populate
`n_rna_overlapping` and its subject while correctly omitting the unavailable
alt count and derivation.

Read `rna_evidence_subject` before a number leaves the run. Within one run
the unit is consistent and rankings are unaffected. It matters for things that
travel — a documented threshold, a config copied between projects, a number in
a paper. Five fragments and five reads are different bars.

### Where each number came from

`rna_evidence_method` is one of:

| Method | Meaning | Provenance |
|---|---|---|
| `rna_alignment` | Counted from an RNA alignment | `measured` |
| `rna_depth_x_vaf` | RNA depth × RNA VAF, rounded | `approximated` |
| `rna_depth_x_source_vaf` | RNA depth × a VAF whose assay the source did not state | `approximated` |
| `cds_overlap_reads` | Counted, but of reads overlapping the peptide's CDS | `approximated` |
| `tpm_x_dna_vaf` | Transcript abundance × DNA VAF | `approximated` |
| `source_reported` | The source supplied the number without saying how | `approximated` |

`topiary.provenance_for_method(method)` maps a method to its provenance using
the definitions above; derived estimates remain approximated.

`describe_read_evidence(df)` summarises a whole frame without walking rows.

### Per source

| | `n_rna_alt` | subject | method | DNA columns |
|---|---|---|---|---|
| isovar | 30 | `fragments` | `rna_alignment` | none — isovar reads RNA |
| pVACseq (all_epitopes) | 429 | `reads` | `rna_depth_x_vaf` | yes, from DNA depth × DNA VAF |
| pVACseq (aggregated) | from `RNA VAF` | `reads` | `rna_depth_x_vaf` | `dna_vaf` only — no DNA depth stated |
| LENS | from `lens_vaf` | `reads` | `rna_depth_x_source_vaf` | none — see below |

LENS's `vaf` carries no assay qualifier, and lands as `lens_vaf`. LENS names
its read columns `rna_*` explicitly and leaves `vaf` bare, so topiary cannot tell
whether the fraction is from RNA or DNA. It is used to split the RNA depth —
under a method that says so — and *not* to scale expression or to populate any
`n_dna_*` column, either of which would assert an assay nobody stated.

### Multiple samples

Evidence is per row, and `sample_name` is a first-class column and a DSL group
key, so a stacked multi-sample frame already carries each sample's own counts
and each stays attributable:

```python
merged = stack_results([per_sample_result(name) for name in samples])
merged.df[["sample_name", "n_rna_alt", "n_rna_overlapping", "rna_vaf"]]
```

Build a separate pooled view with the same canonical count names:

```python
pooled = aggregate_evidence_across_samples(merged.df)
pooled[["n_samples", "n_rna_alt", "n_rna_overlapping", "rna_vaf"]]
```

The original frame is unchanged, so both the per-sample and pooled answers stay
available. Repeated prediction rows within one sample count once. Counts are
summed only when every represented sample states them; an unmeasured sample is
not silently converted to zero. VAF is recomputed as pooled alternate count /
pooled overlapping count, never averaged across samples.

Pooling also requires the samples to agree on evidence subject. Allele-support
counts must agree on method as well: a read count cannot be added to a fragment
count, and a measured count cannot be flattened together with a derived
estimate. Coverage-only depths need no invented allele-derivation method.
Expression remains per-sample because it has no generally valid cross-sample
sum. `n_samples` records how many samples actually contain rows for each
candidate; a candidate absent from a sample is not treated as a zero row.

## Fragments

Four sources, one shape:

```python
fragments_from_variants(variants, alignment_file=bam)   # assembled from RNA
fragments_from_variants(variants)                        # translated from reference
fragments_from_effects(effects, padding_around_mutation) # reference arm alone
fragments_from_dataframe(read_lens(path).df)             # from a reader frame
fragment_from_isovar_result(result)                      # an IsovarResult you hold
```

`SEMANTIC_CORE` names the fields every source speaks to. They differ only in
which they can fill, so one consumer function reads all of them:

```python
def support(fragment):
    return fragment.n_rna_alt          # None where the source has no RNA
```

Isovar is installed with Topiary. `fragments_from_variants` imports it when
given an `alignment_file`; other inputs retain lazy startup.

Topiary requires `isovar>=2.34.3,<3` and `osteosarc>=0.15.18,<0.16`.
Osteosarc uses the SAMtools library bundled with pysam for indexed BAM and
CRAM extraction. No separate SAMtools installation is required.
Isovar supplies [structural variant RNA path evidence](sv-interest.md#interpret-rna-paths)
and retains [paired initiation predictions](api.md#inspect-predicted-initiation)
and [matched-normal RNA observations](api.md#matched-normal-rna)
when it converts results to portable RNA candidates. For example,
`fragments_from_variants(variants, alignment_file=bam, normal_bam=control)`
keeps the control counts separate from `fragment.n_rna_alt_reads`.
Historical shared bundles keep their original producer versions.

Use [competing start assessments](api.md#compare-competing-starts) to
inspect alternative initiation sites while retaining one protein per
distinct expressed reading frame. Topiary requires `orfdata>=0.77.0,<1`
to keep identical TITER windows tied. Keep `initiation_assessments` with
the fragment for replay. The original `initiation_efficiency` describes
the local AUG context and can differ from `initiation_leading_noderer`.

Topiary supports `varcode>=15.15.0,<16`. Its default `"dna"` annotator
retains alternative comparisons on ordinary effects as flat `EffectCandidate`
records backed by `MutantTranscript` junction/template metadata: a preferred
intronic result can still have a protein-changing exon-skip alternative.
Topiary uses Varcode's shared traversal, selects the transcript by expression
when supplied or consequence priority otherwise, and selects its
highest-priority usable protein-changing comparison. `fragments_from_effects`
and `predict_from_mutation_effects` use this same selection. Unavailable
protein sequences or offsets do not produce a predicted peptide.

Fragments retain the selection and alternative paths in
`annotations["varcode_candidate_selection"]`, including candidate mechanisms,
phase, uncertainty, baseline/mutant sequences, and `MutantTranscript`
junction/template metadata (or realized hypothesis outcomes when callers
use `varcode.predict_transcript_model_effect` / `annotate_transcript_with_context`).
`varcode_candidate_provenance(candidate)` exposes the same JSON-compatible
evidence conversion for consumers that select their own windows. Ordinal
preference and consequence severity are ordering rules, not calibrated
probabilities. A candidate's comparator is its own recorded baseline, which
may include inherited alleles; it is not necessarily the canonical annotated
protein. Topiary uses the selected upstream annotator without silently
switching to a legacy implementation.

[Extra ORF effects](api.md#import-transcript-and-extra-orf-effects) retain
Varcode's public `ORFAnnotation.to_dict()` export in
`annotations["varcode_orf_annotation"]`. The bound ORF model contributes to
the fragment ID hash as of 6.28.2. Regenerate related tables together
when joining by fragment ID across that version boundary. Existing
fragment files keep their saved IDs on replay.

The CLI omits verbose provenance from CSV and HTML rows by default.
Use `--include-provenance` to include it or `--output-provenance PATH`
to write it separately. When the results include ORF annotations, the
JSON keys are fragment IDs because one DNA call can have several coding
frames. Ordinary variant runs retain their variant keys.

Reading an existing versioned Isovar comparison export does not run RNA
assembly. `read_isovar_hypotheses` imports all protein hypotheses, while
`read_isovar_patient_background_pairs` imports the corresponding bounded
mutant/patient-background windows. Join the two on `event_id`, `hypothesis_id`
and `translation_id`; `pair_id` and `transcript_id` preserve each distinct
comparison. These readers retain provenance and unavailable outcomes but do not
construct candidates or select a ranking policy. A protein-hypothesis limit of
`0` means unlimited; `null` means the producer settings were not recorded.
Identical repeated pair observations are coalesced without summing shared RNA
support, while the complete original export remains in result metadata.
Conflicting records with the same pair identity are rejected. See
[Isovar hypotheses and patient-background pairs](combined-sources.md#isovar-hypotheses-for-comparison)
for the full contract.

### RNA context for ligands versus vaccine peptides

Topiary uses Isovar's RNA context by default. Changing the prediction panel
leaves this objective unchanged. To control the RNA peptide size separately,
pass `protein_context_peptide_length` to `fragments_from_variants`.

`topiary.DEFAULT_REFERENCE_FALLBACK`, `topiary.DEFAULT_MIN_RNA_ALT_READS`
and `topiary.DEFAULT_CLASS1_EPITOPE_LENGTHS` expose the downstream defaults.
Use `topiary.cli.add_reference_fallback_args` when composing a CLI.
The parser keeps omitted options unset until the input mode is known.

```python
fragments = fragments_from_variants(
    variants,
    alignment_file=bam,
    protein_context_peptide_length=25,       # vaccine peptide size
    protein_sequence_preference="balanced",
    min_protein_sequence_support_fraction=0.85,
    min_variant_sequence_coverage=2,
)
```

Isovar derives a context target of `2*K - 1` residues: 29 for a 15mer, 49 for
a 25mer, 59 for a 30mer. This covers all placements around a centered
single-residue substitution, not a guarantee for every wider mutation or
deletion junction. Available RNA and stop codons can shorten the result.
`protein_sequence_length=35` explicitly overrides the target, not the peptide
size used to evaluate it. `protein_sequence_creator=my_creator` remains
supported unchanged; combining a custom creator with explicit creator options
raises an error instead of silently choosing one.

`balanced` favors useful context while retaining the specified fraction of
the best mutant candidate's **compatible read-name support**. `support`
prioritizes support; `context` prioritizes context without that relative
budget. All three obey the separate **per-base RNA read-object floor**.
Neither fraction nor floor is a confidence probability, total-alt VAF or a
claim that every supporting name spans the whole peptide. No RNA sequence is
padded from reference and no floor is lowered to reach the requested length.

The new RNA controls require `alignment_file`. Reference translation and
explicit fallback retain their separate `padding_around_mutation` rule;
requesting a longer RNA peptide objective does not change reference padding.
Fallback fragments remain reference-derived and carry no invented RNA counts.

RNA fragments record resolved settings in `isovar_*` annotations, including
`isovar_version`, `isovar_protein_context_peptide_length`,
`isovar_protein_sequence_length`, the preference and both support controls.
These survive fragment TSV/JSON save/reload and become prediction columns.
Custom-creator settings are recorded only where the creator exposes them;
Topiary does not fabricate missing values. These settings describe the run,
not a validation of historical vaccine selection or clinical efficacy.

### Reads and fragments

isovar reports both units. Both are carried, each under a name that says what it
holds:

```python
fragment.n_rna_alt_reads        # 58
fragment.n_rna_alt_fragments    # 30
fragment.n_rna_alt          # 30 — fragments preferred
fragment.rna_evidence_subject()      # "fragments"
```

Fragments are preferred where a source has them: a paired-end fragment is one
molecule read twice, so it is one piece of evidence and two reads. Reads are
used where that is all there is. There is no conversion between them — that
needs library information no source carries.

### Knowing which fields are real

```python
fragment.is_known("n_rna_alt_reads")             # populated at all?
fragment.provenance_of("n_rna_alt_reads")        # measured | approximated | synthesized
fragment.is_approximate("n_rna_alt_reads")
fragment.is_usable_as_biology("n_rna_alt_reads") # False for absent *and* synthesized
```

`None` means the source could not answer. It is not zero, and the distinction
survives a TSV round trip. `is_usable_as_biology` is the one that matters for
correctness: a placeholder the loader invented has a value that means nothing,
and anything doing variant-effect annotation on it must refuse rather than
compute.

## The ranking DSL

### Resolving ambiguity

A frame with two models producing one kind, or one model at two versions, raises
rather than guessing. Both have a configured answer:

```python
evaluate_scores(df, node,
                default_methods=resolve_default_methods(df),
                default_versions=resolve_default_versions(df))
```

`describe_default_versions(df)` returns the candidates each choice was made
between, so a run can report "netMHCpan at 4.1b and 4.2, scoring with 4.2"
without re-deriving anything. `validate_default_*` catches an entry naming a
model or version that never ran.

Version ordering is PEP 440 — `4.10` beats `4.9` — and a version that is not
PEP 440 sorts before everything that parses, so "newest" means a real release.

### Alleles

`alleles=` takes a sequence, a mapping, or a callable:

```python
EvalContext(df, alleles=["HLA-A*02:01", "HLA-B*07:02"])   # every peptide
EvalContext(df, alleles={"SIINFEKLA": ["HLA-A*02:01"]})    # per peptide
EvalContext(df, alleles=lambda keys: genotype_for(keys["peptide"]))
```

Use a per-peptide form when peptides were not each reported against the whole
genotype — a reader emitting one row per (peptide, allele) passing its own
threshold produces exactly that. Declaring the union invents a group for every
pairing that was never scored, and an expression reading only peptide-level
evidence gives each invented group a real number.

### Peptide-level evidence

A row whose kind is MHC-independent broadcasts across a peptide's allele groups
— unless the row names an allele, in which case it lands there and nowhere
else. That is the mechanism for allele attribution: writing a row onto chosen
alleles is how a policy says "credit this evidence here".

`KIND_MHC_DEPENDENCE` and `mhc_dependence()` say which kinds are peptide-level.
There are five, not one.

### Sharing a context

```python
ctx = EvalContext(df, group_keys=gk)
a = evaluate_scores(df, node_a, context=ctx)
b = evaluate_scores(df, node_b, context=ctx)
```

`apply_filter` and `apply_sort` return *new* frames, so a context cannot be
threaded down a pipeline — reuse applies to several operations on one unchanged
frame. Passing a stale one raises.

## Shared helpers

```python
is_stated(value)        # did the source say anything here?
stated_values(series)   # the same rule over a column
is_named_version(value) # the same rule, named for predictor_version
```

`None`, `NaN`, blank, and the literal strings `"nan"` / `"None"` / `"<NA>"` all
mean *not stated*. The obvious version of this test — `if str(v).strip()` —
excludes only the blank spellings, since `str(None)` is `"None"` and
`str(float("nan"))` is `"nan"`, both truthy. That mistake shipped in topiary and
independently in a consumer that had reimplemented it.

Also public rather than reimplemented: `fragment_from_effect`,
`resolve_default_methods`, `CANONICAL_METHOD_PREFERENCE`, `KIND_MHC_DEPENDENCE`,
`derive_mhc_class`.

## Migrating renamed columns

Every column renamed since 5.46.0 is in `RENAMED_COLUMNS`, and
`renamed_column(name)` looks one up:

```python
from topiary import RENAMED_COLUMNS, renamed_column

renamed_column("vaf")              # 'lens_vaf'
renamed_column("tumor_rna_depth")  # 'pvacseq_tumor_rna_depth'
renamed_column("gene_expression")  # None — not renamed
```

The DSL consults it before fuzzy matching, so a stale expression says what
to do:

```
Column 'vaf' not found in DataFrame. It was renamed to 'lens_vaf'.
```

Do not fuzzy-match these yourself. `vaf` is the trap: the closest
surviving name is `rna_vaf`, and that is the wrong answer — `rna_vaf` is the
canonical cross-source fraction, while `vaf` became `lens_vaf`, LENS's own
fraction whose assay the file never states.

Reading reader-frame columns with `row.get(...)` or `df[...]` rather than
through the DSL gets no warning from topiary — a missed `.get()` returns `None`
and becomes a silent zero. Check your column names against `RENAMED_COLUMNS`
once at startup. Serialized `ProteinFragment` JSON and TSV are the exception:
their old unit-specific evidence names are migrated on load, including
`field_provenance` keys.

Reader frames have no compatibility aliases. Two output columns for one
quantity is the ambiguity the renames existed to remove. `ProteinFragment`
accepts its old unit-specific names when loading, constructing, and reading
attributes so the 5.x API remains compatible, but serialization emits only the
new names.

## Reader escape hatches

Topiary automatically recognizes common prediction vocabulary in new pVACtools
and LENS columns: `EL` means presentation, `BA` / `Aff` / `Affinity` mean
affinity, `IM` means immunogenicity, and explicit quantity words such as
`Processing` take precedence over a model suffix. MT/WT score and percentile
modifiers are recognized for affinity, processing, presentation, and
immunogenicity. Consumers that inspect external headers directly can call
`parse_prediction_metric(model_name, metric_name)` to apply the same rule.
For an otherwise unknown pVACtools predictor, an unqualified percentile can
inherit the kind of its sole explicit companion, such as an IC50 column.
Columns that remain ambiguous are warned about and preserved under their
original names rather than discarded.

`binding_metrics` remains the escape hatch for a LENS column whose meaning
cannot be inferred safely:

```python
read_lens(
    path,
    binding_metrics={("newtool", "opaque_metric"): ("affinity", "value")},
)
```

Merged over the built-in table, keyed on `(tool, metric)` — the pair the
unmapped-column warning prints, and version-free so one entry covers a tool
however a file spells its release. `None` as a value declares a column a
non-prediction, silencing the warning without remapping it.

LENS splits `<tool>_<version>.<metric>` at the final underscore before the
version, so tool names such as `foo_2` remain intact in
`foo_2_1.0.MT_Presentation_Score` and may be used directly in an override key.
Inferred WT metrics normalize to the corresponding `_wt_value`, `_wt_score`,
or `_wt_rank` wide column rather than being relabeled as MT. Wide-form
round-trips also preserve distinct WT predictor metadata in `_wt_method` and
`_wt_version` columns; older frames without those columns continue to infer
that metadata from the MT model.

## Cache compatibility

`CachedPredictor` normalizes older stores on load. Identical repeated keys
coalesce, including rows that differ only in source/sample labels. Conflicting
values for one prediction key raise on construction and concatenation;
`conflicting_predictions(df)` returns the offending rows. The key includes
flanks and `allele_set`, so context-dependent predictions and distinct genotypes
remain separate. See [Cached predictions](cached.md) for the complete contract.
