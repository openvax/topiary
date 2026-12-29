# API Reference

## Native Exacto input

`read_exacto(path, *, sample_name, schema=None, primary_structures=None,
reference_name=None, tag=None, transcript_read_support=None, library_id=None,
read_set_id=None)` reads native sequence/evidence tables without prediction.
`read_exacto_fragments(path, **kwargs)` uses the same validation and returns
optional fragments for explicit new-window scanning. `EXACTO_SCHEMAS` and
`EXACTO_SCHEMA_COMMIT` describe the tested producer contract. See [Reading
Exacto](exacto.md) for supported files, evidence scope and composition examples.

## Fragment identity and RNA outcomes

A fragment record is identified by `(sample_name, fragment_id)`: the ID
names the candidate, `ProteinFragment.sample_name` names the observation.
`unique_fragments(fragments)` returns records in first-occurrence order,
coalescing a repeated pair only when its content agrees once passed through
fragment IO (a record and its saved copy agree). Conflicting or uncomparable
repeats, and one ID naming different candidates (`CANDIDATE_FIELDS`) in
different samples, raise `ValueError` naming the differing fields. Prediction
uses the same validation before model execution.

`fragments_for_sample(fragments, sample_name)` labels fragments from any
source; `fragments_from_variants(..., sample_name=)` and a frame's
`sample_name` column do the same. Prediction writes the label to the
`sample_name` column, so the default `aggregate_evidence_across_samples`
keys pool one candidate across samples. `make_fragment_id(...,
qualifiers=[...])` hashes any further values a producer groups records by.

`describe_isovar_result(result)` returns a JSON-compatible outcome dictionary
for a completed Isovar result: variant, separate native read/template counts,
protein, transcript IDs, filter values and failed-filter names. Its coordinate
names distinguish two answers: `protein_sequence_mutation_start_idx` /
`protein_sequence_mutation_end_idx` locate the edit in Isovar's RNA-assembled
`protein_sequence`, while `predicted_effect_aa_mutation_start_offset` /
`predicted_effect_aa_mutation_end_offset` describe the separately predicted
DNA effect. An ambiguous splice or start-loss effect therefore keeps null DNA
offsets even when RNA assembly resolved a local interval. The shorter
`mutation_start` / `mutation_end` names remain compatibility aliases for the
RNA-local interval. Missing counts stay null. Status is `passing`, `filtered`,
`filter_status_unavailable`, `no_usable_reads`, `no_alt_reads`,
`no_predicted_coding_change`, `no_protein_sequence` or `unassessed`.
For [structural variants](sv-interest.md), `sv_rna_budget_exceeded` gives
the stop reason and `sv_rna_budget` records scan work and limits. An
interrupted scan leaves RNA counts null. This reports recorded
filters, not clinical suitability. Acquisition failures are not biological
results. See [the all-variant audit](https://github.com/openvax/topiary/blob/master/tests/data/osteosarc_audits/osteosarc-variant-outcomes.md)
in `tests/data/osteosarc_audits/`.

### Variant outcomes

Pass a fresh `VariantReport()` as `variant_report=` to
`fragments_from_variants` or `TopiaryPredictor.predict_from_variants`.
Iterate `report.rows()` for call-level outcomes and `report.exon_rows()`
for reference annotation. `report.write(path, exon_path=None)` streams
the requested tables as TSV, optionally gzip compressed. If comparison,
exon annotation or writing fails, existing tables remain unchanged.
Topiary closes all tables before replacing each destination separately. See the
[variant reporting guide](sv-interest.md). `variant_call_record(variant, collection)`
returns the original and trimmed coordinates and available source metadata.

In Topiary 6.26.0, `rna_status="no_reconstruction_target"` replaces
`"unresolved_geometry"`. This call-level status has an empty `rna_outcomes`
list. See [how to update filters for existing reports](sv-interest.md#update-filters-for-topiary-6260).

### Matched-normal DNA

`compare_normal_dna(variant, germline, *, sequence_provider=None, flank=100,
max_bases=10000, max_candidates=64, tumor_neighbors=(), phase_resolver=None)`
compares one tumor allele with local calls in a Varcode `GermlineContext`.
A custom reference provider takes a contig and one-based inclusive bounds.
For example, this comparison of two deletions uses a short reference in memory.

```python
from varcode import GermlineContext, Variant
from topiary import compare_normal_dna

tumor = Variant("1", 1, "CA", "C", genome=81)
normal = GermlineContext.from_variants([Variant("1", 4, "AA", "A", genome=81)])
comparison = compare_normal_dna(
    tumor, normal,
    sequence_provider=lambda contig, start, end: "CAAAAG"[start - 1:end],
)
assert comparison["status"] == "equivalent"
assert not comparison["comparisons"][0]["exact_overlap"]
```

Use `load_normal_dna_calls(paths, near_variants=tumor_variants, sample=None,
window_bp=100, only_passing=True)` to index original normal VCF records for
`compare_normal_dna`. Each input retains repeated observations, reference calls
and no-calls. Select a sample by name for a multi-sample input. Use Varcode's
`GermlineContext.from_germline_vcf` separately for the annotation baseline.
In a compound match, `normal_indices` refers to
all contributing records, including repeats. Topiary applies an identical
edit once per phased copy. Varcode retains calls with different read
depths across files and raises `GenotypeConflictError` for conflicting
genotypes of the same sample and allele. For repeated tumor calls, load the VCF with
`distinct=False` and build the phase resolver from that same collection
to preserve each record's genotype.

For a whole run, pass `VariantReport(normal_dna=normal)` to the variant
workflow. The normal calls for annotation are independent of the
`germline` argument used for translation. Supply a context retaining the
original alleles if you excluded exact matches from that baseline.
The [CLI guide](cli.md#compare-alternate-dna-sequences) explains the
scope, evidence fields and outcomes.

### Compare transcript products

Pass `VariantReport(compare_transcript_products=True)` to add
`transcript_products` to each row. The [CLI guide](cli.md#compare-transcript-products)
explains which products are compared. Two Python functions also accept
explicit normal products, including phased copies from the same locus.

- `compare_normal_products(product, *, normals=(), peptide_lengths=(9,))`
  accepts a [Varcode](https://github.com/openvax/varcode)
  `RealizedTranscriptProduct` or `ClassifiedOutcome`. Supply at least one
  normal product for a standalone prediction. A classified outcome adds
  its paired baseline after the supplied products.
- `compare_effect_products(effect, *, normals=None, germline=None,
  patient_germline=None, peptide_lengths=(9,),
  phase_resolver=None, cryptic_splice_policy=None, annotate_noncanonical_coding=False)`
  returns one entry per modeled hypothesis. Omit `normals` to include the
  annotated isoforms of the gene. Pass `normals=[]` for paired baselines
  alone. Existing enumerated outcomes keep their own context.
  Supply the original calls as `patient_germline` for a separate comparison
  to the patient's copies of this transcript. Use `germline` to model the
  translation baseline, which may exclude calls that overlap the tumor.

With Ensembl release 75 installed, this example compares a synonymous
CFTR substitution with the reference transcript.

```python
from pyensembl import EnsemblRelease
from varcode import Variant, transcript_product
from topiary import compare_normal_products

genome = EnsemblRelease(75)
tx = genome.transcript_by_id("ENST00000003084")
change = Variant("7", 117171154, "T", "C", genome)
candidate = transcript_product(tx, variants=[change])
result = compare_normal_products(candidate, normals=[transcript_product(tx)])
assert result["cdna"]["status"] == "different"
assert result["protein"]["status"] == "equivalent"
```

Each molecule reports whether the prediction is complete, the zero-based
indices of exact matches in `normals` and the indices of incomplete controls.
The `novel_*` and `ambiguous_*` fields describe differences in mapped bases,
junctions and residues relative to that panel. Intervals are zero-based
and half-open. Junctions are cDNA cut positions. A missing
`absent_intervals` entry means the corresponding normal sequence could
not be fully compared.

For patient comparisons, `normal_product_record(product, *, paired_baseline=False)`
preserves the sample, source, edits, phase assignment, number of assignments
and germline coverage. Check `ambiguity_reasons` before interpreting a match.
A match in just one of two possible assignments is `unresolved`.

Each entry in `peptides` gives a protein offset (`start`), sequence, cDNA
interval, crossed junctions and a status of `shared`, `novel` or `ambiguous`.
Residue intervals are relative to that peptide. `normal_matches` indexes
the enclosing panel. A `possible_encodings` pair gives a normal index and
a cDNA offset where an incomplete normal product could encode the peptide.
An empty list of windows does not establish equivalence of the entire cDNA.
Pass `peptide_lengths=()` to omit windows. A `VariantReport` uses the
workflow's peptide lengths unless you supply an override. Its patient panel
defaults to the workflow's `germline` and then to the report's `normal_dna`.
Supply `patient_germline` explicitly if either input omits calls.

### Import transcript and extra ORF effects

A [Varcode](https://github.com/openvax/varcode) effect collection can
contain ordinary transcript effects and additional open reading frames
(ORFs) on the same transcript. Keep both with `fragments_from_effects`.
The same call works after reloading an effect archive with
`EffectCollection.from_json` or `EffectCollection.from_csv`.

```python
from topiary import VariantReport, fragments_from_effects

effects = variant.effects(extra_orfs=[reference_orf])
report = VariantReport()
fragments = fragments_from_effects(effects, 11, variant_report=report)

for fragment in fragments:
    fields = fragment.annotations
    if "varcode_orf_annotation" in fields:
        archive = fields["varcode_orf_annotation"]
        outcome = archive["outcomes"][fields["orf_outcome_index"]]
        baseline = outcome["baseline"]
        mutant = outcome["mutant"]
```

The ordinary transcript follows the usual priority or expression rules.
`all_isoforms=True` expands that selection. Each extra ORF contributes
one fragment per protein-changing outcome in either mode. For annotations
alone, call `fragments_from_orf_annotations(annotations, 11)` with the
output of `varcode.predict_orf_effects` or
`effects.collapse_cis_haplotypes().orf_annotations`. A joint consequence
links back to each contributing call. Silent and unresolved outcomes
remain in the report even when there is no fragment to score.

### Inspect predicted initiation

For a DNA catalog run with `fragments_from_variants`, read `orf_outcomes`
in each report row. Use the ORF source, ORF ID, transcript ID and
zero-based outcome index to locate the comparison. A change near a start codon can affect the
estimate even if the protein sequence stays the same. Only protein-changing
outcomes with a usable sequence produce catalog fragments.

Pass `germline` and, when available, `phase_resolver` to
`fragments_from_variants` or `fragments_from_ncorf_variants` to use
patient baselines. The `phase` entries in each report outcome also
appear as `orf_phase` on the fragment. Two different baselines can
give the same protein sequence. Those hypotheses retain separate
fragment IDs and separate predicted changes.

`initiation_annotations(prediction)` accepts a Varcode ORF product or an
[Isovar](https://github.com/openvax/isovar) initiation prediction.
`orf_initiation_annotations(outcome)` includes the paired DNA baseline.
The same fields appear in fragment annotations and prediction rows.

For small variants, `rna_initiation_annotations(record)` takes an
[Isovar protein comparison](https://github.com/openvax/isovar/pull/895),
a candidate's `origin` or an RNA ORF candidate. It reports the observed
context and a comparison that restores only the focal allele. Other
changes on the observed RNA remain in both contexts. If the contributing
translations disagree, there is no shared protein-level estimate.
`describe_isovar_result` reports the top protein's comparison. Each
assembled fragment carries the comparison for its own protein.

| Field | Meaning |
|---|---|
| `initiation_context` | Eleven transcript-oriented bases from −6 to +5, with the A of AUG at +1. |
| `initiation_model` | [ORFdata](https://github.com/openvax/orfdata) model identifier. |
| `initiation_efficiency` | Relative reporter estimate. Values can exceed 100. |
| `initiation_lower_bound`, `initiation_upper_bound` | Published 95% bounds in the same units. |
| `baseline_initiation_*` | Corresponding values for the paired DNA baseline. |
| `reference_initiation_*` | Values for the focal reference allele on the same RNA background. |
| `initiation_efficiency_delta` | Signed change from the corresponding baseline. Zero means equal estimates. Missing estimates leave the difference unknown. |

The [Noderer model](https://doi.org/10.15252/msb.20145136) describes
reporter activity. It does not establish that translation occurred in the
sample. Missing context or a lost start can leave the score absent.
See [RNA paths](sv-interest.md#interpret-rna-paths) for exploratory starts.

### Compare competing starts

Pass a fresh `VariantReport` to assess initiation while keeping the same
protein fragments. This adds work for each transcript or observed RNA
path, including paths that yield no peptide.

```python
from topiary import VariantReport, fragments_from_variants

report = VariantReport(assess_initiation=True)
fragments = fragments_from_variants(variants, variant_report=report)
report.write("variants.tsv.gz")
```

Each `initiation_assessments` entry retains its source, the reasons for
each conclusion and model scores in their original units. DNA records
include the candidate index, phase and comparisons with the paired baseline.
The `sites` list describes the selected starts, alternatives and annotated
anchor. `paired_sites` also covers a lost annotated start. For every site
in a DNA prediction, use [Varcode](https://github.com/openvax/varcode)'s
`initiation_sites(effect)`.

| Fragment and prediction column | Interpretation |
|---|---|
| `initiation_selection_status` | Whether the model identified a leading site or left alternatives unresolved. |
| `initiation_leading_start` | Leading site, if resolved. |
| `initiation_frame_start` | Best candidate retaining the reference frame. |
| `initiation_canonical_output` | Predicted direction of canonical protein output. |
| `initiation_access_uncertain` | Uncertainty about whether the ribosome reaches the site. |
| `initiation_model_conflict` | Disagreement between models about site order. |
| `initiation_leading_noderer` | Relative reporter estimate at the leading site. |
| `initiation_leading_titer` | Optional [TITER](https://doi.org/10.1093/bioinformatics/btx247) context score at that site. |

Offsets count from zero on the oriented cDNA of each path. They can
change across transcript releases. An unresolved leader has no leading
score, even if the model identifies a frame-preserving start. Use
`Column("initiation_model_conflict").eq(True)` to review disagreements.
`initiation_summary(assessments)` keeps a scalar only when the contributing
paths agree. The full records survive fragment export and replay.

Use `dna_initiation_assessments(effect)` or `rna_initiation_assessments(result)`
for a Varcode effect or a live Isovar result. The RNA analysis uses the
assembled sequence before reference extension. A clipped coding region
does not establish a complete transcript leader. For a single path,
`rna_initiation_assessment(path, transcript=tx, reference=normal)` delegates
to [Isovar](https://github.com/openvax/isovar). Only a complete, unambiguously
mapped path can support a paired conclusion. Exact RNA support counts
distinct fragments covering the start, an 11- or 203-base window, or the
sequence through the stop. Missing matches and incomplete windows leave
support unknown. Read coverage alone cannot establish initiation.

`initiation_record(selection)` accepts an [ORFdata](https://github.com/openvax/orfdata)
assessment or paired comparison. To add a model across a run, pass
`initiation_scorers=(titer_site_scorer(),)` to `VariantReport`. Import
`titer_site_scorer` from `orfdata.models` and install `topiary[titer]`.
The standalone assessment functions accept the same tuple as `extra_scorers`.

### Matched-normal RNA

`fragments_from_variants(variants, alignment_file=tumor, normal_bam=control)`
accepts a separate, indexed control alignment. Pass `normal_cram_reference`
for a detached control CRAM. Use `germline` independently for a Varcode
patient DNA baseline.

`normal_rna_annotations(evidence)` accepts an [Isovar](https://github.com/openvax/isovar)
`NormalRNAEvidence` or its `to_record()` mapping. It returns an empty dictionary
when the control is absent. Otherwise, `describe_isovar_result`, fragment
annotations and prediction rows carry the following values.

| Field | Meaning |
|---|---|
| `normal_rna_source` | Control alignment filename |
| `normal_rna_status` | Isovar's locus assessment |
| `num_normal_alt_reads` | Reads supporting the alternate allele |
| `num_normal_ref_reads` | Reads supporting the reference allele |
| `num_normal_other_reads` | Reads supporting neither allele |

`no_coverage` has three measured zeros. Unassessed loci such as
`unresolved_contig` and `unsupported_variant` have null counts. These fields
describe a locus and do not count reads supporting a particular protein.
When reference fallback combines phased calls, `normal_rna_by_variant`
maps each original variant label to its own record. Reads spanning both
calls can contribute to both observations.

For offline replay, save the fragments with `write_fragments`, reload them
with `read_fragments` and pass them to `predict_from_fragments` with the
cached predictor. This keeps sample observations with the fragments.

## Amino-acid data

Topiary exposes one encoding shared by sequence consumers:

```python
from topiary import (
    AMINO_ACIDS,
    AMINO_ACID_INDEX,
    BLOSUM62_AMINO_ACIDS,
    ENCODED_AMINO_ACIDS,
    UNKNOWN_AMINO_ACID_INDEX,
    blosum62_distance_matrix,
    blosum62_matrix,
    encode_amino_acids,
)

encoded = encode_amino_acids(["SIINFEKL", "AXX"], length=8)
scores = blosum62_matrix()
distances = blosum62_distance_matrix()
```

`AMINO_ACIDS` gives the canonical order, `BLOSUM62_AMINO_ACIDS` adds NCBI's
B/J/Z ambiguity rows, and `ENCODED_AMINO_ACIDS` adds O/U/X/*. The immutable
`AMINO_ACID_INDEX` mapping follows that order; any other character uses
`UNKNOWN_AMINO_ACID_INDEX`.

`blosum62_matrix()` returns substitution scores. `blosum62_distance_matrix()`
returns the distances used by `SelfProteome`: canonical pairs retain Topiary's
established behavior, B/J/Z comparisons use their published scores with a
symmetric conservative transformation, and O/U/X/* or unrecognized characters
receive the symmetric worst-case canonical distance (15). Both functions
return fresh read-only int8 arrays, so callers never share mutable matrix state.

## Self-match evidence

`SelfProteome.from_oncoref_bundle(bundle=None, *, peptide_lengths=(8, 9, 10, 11),
include="all", expected_id=None, require_current=True)` loads a verified offline
`oncoref.sequence_bundle.SequenceBundle` (or directory path) without network
access, preserving valid segment offsets and per-origin `exclude` / `review` /
`allow` roles.

`reference.match_candidates(peptides, *, max_mismatches=0, alleles=None,
excluded_gene_ids=(), in_scope_roles=None, observations=None, predictions=None)`
returns every same-length Hamming match within the radius, with all source
origins, optional `oncoref` origin/record roles (`self_origin_role`,
`self_record_role`), and supplied presentation/prediction records.
`reference.binding_evidence(...)` adds binding-conditioned `self_mimic_*` and
`self_strongest_nearby_*` axes, and `self_matches_in_windows(windows,
reference, *, peptide_lengths, ...)` searches exact peptides at every requested
window position. `TopiaryResult.attach_self_evidence(self_evidence)` joins
per-`(peptide, allele)` summaries — including independent MS presentation-tier
flags, `oncoref` role flags, structured `self_nearest_candidates`, and any
binding-conditioned `self_mimic_*` / `self_strongest_nearby_*` columns — onto a
prediction `TopiaryResult` for DSL filtering and ranking. Results use
ordinary typed CSV/TSV, with explicit coverage and evidence identity.
See [self evidence](self_proteome.md#all-match-evidence) for the input schemas,
policy composition and interpretation of missing results.

## TopiaryPredictor

| Parameter | Type | Description |
|-----------|------|-------------|
| `models` | class, instance, or list | Predictor model(s). Classes require `alleles`. |
| `alleles` | list of str | HLA alleles. Used to construct model classes. |
| `filter_by` | DSLNode or str | Boolean filter expression (e.g. `Affinity <= 500` or `"affinity <= 500 \| el.rank <= 2"`). |
| `sort_by` | DSLNode or list of DSLNode | Sort expression(s). Lexicographic tiebreakers; NaN falls through. |
| `sort_direction` | "auto", "asc", or "desc" | Direction for sort keys (auto infers per-key: percentile ranks and raw affinity ascending, everything else descending). |
| `padding_around_mutation` | int | Residues retained on each side of a mutation. Automatic padding includes the model's flanks. A positive value sets the total explicitly. |
| `only_novel_epitopes` | bool | Keep peptides with a known mutation, target or junction overlap. Exclude peptides with unknown overlap. Does not establish tumor specificity. |
| `raise_on_error` | bool | Raise on variant-effect errors vs. skip. |
| `protein_x_policy` | "skip", "windows", "allow" | Default `skip`: exclude whole X-containing scan inputs with a warning. `windows`: score only X-free peptides and required context. `allow`: pass through unchanged with strict errors. Applies to fragment and WT scans. |

`filter_protein_sequences(named_sequences, allow_x=False)` exposes the same input
selection used by `TopiaryPredictor`. It returns a new mapping, preserving the
names, sequences and order of retained inputs. `ProteinInputWarning` reports
exclusions. An all-excluded prediction batch returns an empty table without
calling the producer. The policy does not alter exact peptide/occurrence inputs
or reference exclusion sets; see the [CLI policy](cli.md#input-modes).

`protein_scan_flank_lengths(model)` reads declared N/C context limits, returning
`None` when they are unknown. For caches, `protein_window_flank_limits()` combines
stored/fallback bounds conservatively without declaring a single producer
configuration to model inventory. `x_free_protein_windows(sequences, peptide_lengths,
flank_lengths=(0, 0))` returns `(source_name, offset, length)` triples whose peptide
and required context contain no X. It never shifts coordinates or joins regions.

`predict_protein_batch(model, named_sequences)` returns the raw prediction
table for one model. Pass a mapping of all fragment names to sequences in
one call. [MHCTools](https://github.com/openvax/mhctools) scores each distinct
input once, including both flanks for models that use them. The table retains
every source name and offset. Custom DataFrame producers keep their own schema.
Use `TopiaryPredictor.predict_from_fragments(fragments)` to retain variant
annotations and apply filtering or ranking.

On a configured predictor, `epitope_lengths` lists the scan lengths and
`candidate_padding` gives the size of the candidate region on each side of
a mutation. `padding_around_mutation` includes any extra scoring context.
`predictor.fragment_windows(fragments)` lists the eligible fragment IDs,
relative offsets and peptide lengths before the unknown-residue policy and
model-specific length selection.

For a [MHCTools](https://github.com/openvax/mhctools) panel,
`Panel.resolve_peptide_lengths()` applies the panel default or finds the first
configured step, including nested steps. `Panel.protein_input_flank_lengths()`
reports the maximum required context on each side. When it returns `None`,
automatic padding retains the full reference translation. The CLI requests only finite lengths from
[Isovar](https://github.com/openvax/isovar) and uses the sequence recovered
from reads unless you explicitly enable reference fallback.

`predict_panel_proteins(panel, named_sequences, *, windows=None, peptide_lengths=None, x_free=False)` uses the
panel's shared peptide lengths. Set `x_free=True` to check each peptide and
only the flanks used by that step. A peptide can therefore pass one step and
fail another. A step that needs the entire protein skips inputs containing X
and emits a warning. For a selected scan, these steps score intact proteins
before Topiary selects rows. Native window predictors score only the requested
occurrences. Each row keeps the producing step's inference settings for replay.
Build a separate `CachedPredictor` per prediction method and version.

`predict_protein_windows(model, sequences, windows)` scores selected occurrences
with original context. Native mhctools inputs are deduplicated and batched;
DataFrame producers use the exact-occurrence API. `CachedPredictor` accepts the
same triples through `predict_proteins_dataframe(sequences, windows=...)`,
retaining its sparse-kind semantics and strict coverage for selected windows.
`validate_protein_predictions(..., windows=...)` validates that subset.

`predict_x_free_proteins(model, sequences)` composes these steps for the `windows`
policy: all retained windows share one batch so identical inputs reuse one
prediction across proteins. Clean-only inputs retain the native scan. Unknown
context excludes affected X inputs with a warning and scans clean inputs normally. Model/configuration errors
are not suppressed. WT windows that cannot be scored leave missing WT values
without removing candidate predictions.

### Prediction methods

| Method | Input | Behavior |
|--------|-------|----------|
| `predict_from_named_sequences(dict)` | `{name: sequence}` | Sliding-window scan; automatically stages whole-peptide epitope models (`Calis`, `WEIRDO`, `BigMHC_IM`, `DeepTAP`, `ERAMER`, etc.) over scanned candidate windows within each model's supported length bounds while still rejecting whole-construct/PK/CPP models |
| `predict_from_named_peptides(dict)` | `{name: peptide}` | Score as-is |
| `predict_from_peptide_occurrences(table)` | `prediction_id`, peptide, optional source sequence/flanks/coordinates/annotations; unique by ID, peptide, offset and sample | Score exact occurrences with their context; no scanning. |
| `predict_from_sequences(list)` | `[sequence, ...]` | Sliding-window scan |
| `predict_from_fragments(fragments)` | `[ProteinFragment]` | Universal path — any origin; fragment-level metadata and `target_intervals` threaded through. |
| `predict_from_variants(variants)` | VariantCollection | Variant pipeline (builds `ProteinFragment`s internally and delegates). |
| `predict_from_mutation_effects(effects)` | EffectCollection | Same as `predict_from_variants` but starting from pre-computed effects. |

`predict_peptide_occurrences(table, model, use_flanks=True, predict_wt=False)`
exposes the same occurrence prediction for one configured mhctools model.
It is exported from `topiary` and is also used by `rescore_candidates`.
`peptide_occurrence_flanks(source_sequence, peptide, peptide_offset)` returns
the complete N/C context for one exact occurrence; it validates rather than
searching for the peptide. The prediction doors use this rule to derive missing
primary or comparator flanks from their own source windows.
See [exact occurrence prediction](combined-sources.md#predict-exact-peptide-occurrences)
for input identity, unknown flanks, comparator and coverage rules.

`prediction_mhc_scope(allele, dependence=..., allele_set=...)` returns a canonical
MHC identity tuple: one allele, the full genotype, or an allele-free scope.
Missing required identity returns `None`, which must remain unmatchable.
Comparator joins use this public rule in both fragment and occurrence prediction;
a haplotype's selected presenter is not its genotype identity.

`model_from_spec(spec, alleles=None)` builds one configured model from a
`models=` entry: an mhctools name, a predictor class, a factory such as
mhctools' `NetMHCpan` (a function that runs the installed tool to learn its
version and returns the class for it), or an already-configured instance,
which is used as given. A class or factory is constructed here, and receives
`alleles` only when its signature takes them, so allele-free models are built
without them — the rule mhctools' own command line applies, so a model named
in Python is built the same way as one named on the command line.
`TopiaryPredictor` calls this for every `models=` entry.

`describe_prediction_models(predictor)` returns one JSON-compatible record per
configured model. It gives duplicate model instances distinct `model_key` values
and reports the configured class, stated method/version, alleles, peptide-length
domain, flank use and every declared kind's MHC dependence/class. Predictors that
name their method only in returned rows keep `prediction_method_name=None` until
there is observed evidence; the class is never relabelled as an observed method.
Other unknown optional facts also remain `None`, and no model is run. This is a
reviewable inventory, not replay configuration or observed result coverage:
constructor settings, cache contents, stage status, endpoint choice, thresholds
and selection policy remain explicit elsewhere.

## TopiaryResult

`TopiaryResult` is the semantic result object for Topiary prediction tables.
It can ingest either long or wide prediction tables, keeps the active `df`
view for pandas-style access, and materializes cached `long_df` and `wide_df`
views on demand. The public `form` value describes the active `df` view; it is
derived from the stored views rather than acting as separate result state. Use
`result.to_long()` / `result.to_wide()` when you want a new `TopiaryResult`
whose active `df` is that form.

Wide prediction columns use `{model}_{kind}_{value|score|rank}`. Wildtype
companions use `{model}_{kind}_wt_{value|score|rank}` and round-trip with their
MT prediction row; WT method and version fields do not create additional wide
rows.

Topiary has two result-merging operations:

| Operation | Meaning | Use when |
| --- | --- | --- |
| `topiary.stack_results([a, b])` / `a.stack_with(b)` | More result sets | Inputs are separate files, samples, cohorts, or independent result sets. |
| `topiary.combine_predictions([a, b])` / `a.combine_predictions(b)` | More predictions for the same logical identity grid | Inputs are separate predictors or predictor shards that should behave like one run. |

`stack_results` is a row-union operation. The inputs do not need to describe
the same peptides, alleles, samples, sources, predictors, or score kinds; they
are just more Topiary result rows with merged provenance.

`combine_predictions` is a prediction-union operation. The inputs are pieces
of one logical prediction table: separate predictors over the same candidates,
or one predictor split into disjoint allele/peptide-length shards. It rejects
duplicate `(prediction_method_name, kind, identity)` rows and, by default,
requires every emitted `(prediction_method_name, kind)` group to cover the
same identity grid. Use `coverage="partial"` only for intentionally sparse
prediction unions.

Both operations accept mixed long/wide `TopiaryResult` inputs and normalize
internally. Fresh `TopiaryPredictor` DataFrame outputs may also be passed to
`combine_predictions`; they are first wrapped as `TopiaryResult` objects and
then validated with the same rules.

### Cross-sample evidence

`topiary.aggregate_evidence_across_samples(df, group_keys=None)` returns one
pooled row per prediction identity while leaving the input's per-sample rows
unchanged. It collapses repeated prediction rows within a sample before
summing canonical RNA and DNA counts, recomputes VAF from pooled alternate and
overlapping counts, and reports the number of represented samples as
`n_samples`.

A count is omitted unless every represented sample states it. Poolable counts
must share an evidence subject across samples; allele-support counts must also
share a derivation method. Coverage-only depths need no invented method.
Incompatible units or methods raise rather than being mixed. Expression is not
aggregated. By default the standard Topiary candidate identity is inferred, or
callers can supply explicit `group_keys`. These exclude `sample_name` and the
canonical counts/VAFs, which are aggregation values rather than candidate
identity.

## CachedPredictor

Drop-in replacement for a live predictor that serves scores from a
pre-computed table. Pass as `models=cache` to `TopiaryPredictor`. See
[Cached Predictions](cached.md) for full detail.

`prediction_model_identity(*frames)` checks prediction batches from one
predictor and returns a dictionary of known software and weight identifiers.
It raises `ValueError` on conflicting values. `MODEL_IDENTITY_COLUMNS` lists
the four optional fields. Missing identifiers stay missing on replay.

| Loader | Source |
|--------|--------|
| `CachedPredictor.from_topiary_output(path)` | Parquet / TSV / CSV previously written from a topiary run. |
| `CachedPredictor.from_mhcflurry(path)` | mhcflurry-predict CSV output. `predictor_version` auto-composed from the installed mhcflurry when omitted. |
| `CachedPredictor.from_netmhcpan_stdout(path)` | NetMHCpan stdout capture (auto-detects 2.8 / 3 / 4 / 4.1).  Returns every kind present in the output — `-BA` runs surface both `pMHC_affinity` and `pMHC_presentation` rows per (peptide, allele). |
| `CachedPredictor.from_netmhc_stdout(path, version=...)` | Classic NetMHC stdout (3 / 4 / 4.1). |
| `CachedPredictor.from_netmhcpan_cons_stdout(path)` | NetMHCcons stdout. |
| `CachedPredictor.from_netmhciipan_stdout(path, version=...)` | NetMHCIIpan stdout (legacy / 4 / 4.3). |
| `CachedPredictor.from_netmhcstabpan_stdout(path)` | NetMHCstabpan stdout (pMHC stability). |
| `CachedPredictor.concat([caches], on_overlap=...)` | Merge shards (all must share name+version). `on_overlap`: `"raise"` / `"last"` / `"first"` / callable. |
| `CachedPredictor.from_directory(path, pattern="*", on_overlap=...)` | Glob a dir and concat every matching file. |
| `CachedPredictor.from_tsv(path, columns=..., prediction_method_name=..., predictor_version=...)` | Generic tab- or comma-delimited. |
| `CachedPredictor.from_dataframe(df, ...)` | In-memory DataFrame. |
| `CachedPredictor(fallback=live_predictor)` | Empty cache, lazy identity discovery — pure read-through over a live model. |

`CachedPredictor.predict_contextual_peptides_dataframe(peptides, n_flanks=..., c_flanks=...)`
queries exact inference contexts and validates complete kind/MHC coverage.
`predict_peptide_occurrences` selects this method automatically. Assign
`cache.alleles` to select a genotype for both exact-context queries and protein
scans. `prediction_flanks_match(row, n_flank=...,
c_flank=...)` exposes the context rule; missing context never matches known termini.
The legacy flat lookup methods still return all stored contexts.

Constructor-level knobs:

| Parameter | Description |
|-----------|-------------|
| `fallback` | Live predictor to route misses through. Result is merged back into the cache. |
| `also_accept_versions` | Set of version strings treated as interchangeable with the cache's own version (opt-in equivalence for rc → final, etc.). |

Helper: `topiary.mhcflurry_composite_version()` returns
`"<package_version>+release-<model_release>"` for the locally-installed
mhcflurry. Automatically used by `from_mhcflurry` when no explicit
`predictor_version` is passed.

## Kind accessors

| Accessor | Kind | Default field |
|----------|------|---------------|
| `Affinity` | `pMHC_affinity` | `.value` (IC50 nM) |
| `Presentation` | `pMHC_presentation` | `.value` |
| `Stability` | `pMHC_stability` | `.value` |
| `Processing` | `antigen_processing` | `.value` |

### Fields

| Field | Column read | Description |
|-------|-------------|-------------|
| `.value` | `value` | Raw prediction value |
| `.rank` | `percentile_rank` | Percentile rank (lower = better) |
| `.score` | `score` | Normalized score (higher = better) |

### Multi-model bracket syntax

```python
Affinity["netmhcpan"].value       # filter to netmhcpan rows
Affinity["mhcflurry"].score       # filter to mhcflurry rows
```

Method matching is case-insensitive and substring-based. Errors with "Did you mean" on typos.

## Column

Reference any DataFrame column in expressions:

```python
Column("charge")                  # reads 'charge' column
Column("cysteine_count") <= 2     # returns a Comparison (boolean DSL node)
```

Errors with close-match suggestions when column doesn't exist. Raises `TypeError` for non-numeric columns in arithmetic / ordered comparisons.

### Categorical equality and membership

For string / boolean / mixed-dtype columns, `Column.eq` / `Column.ne` / `Column.isin` produce an `IsIn` node that reads the column raw (no float cast):

| Form | Behavior |
|------|----------|
| `Column("mhc_class").eq("I")` | True for rows whose `mhc_class` equals `"I"` |
| `Column("mhc_class").ne("II")` | True for `mhc_class != "II"` (NaN survives, pandas-style) |
| `Column("mhc_class").isin(["I", "II"])` | True for either value |
| `~Column("mhc_class").isin([...])` | Negate via `~` |

`Column("x") == "y"` is Python equality, not one of these: `DSLNode` keeps
ordinary `==`, so it evaluates to a plain `bool`. Every expression argument
refuses a `bool` with a `TypeError` that names `.eq()`, rather than
filtering or sorting on a constant.

In the string DSL, string literals are legal on the RHS of `==` / `!=` only:

```python
parse('mhc_class == "I"')
parse('affinity.value <= 500 & mhc_class != "II"')
```

### Pre-built shortcuts

| Symbol | Definition |
|--------|-----------|
| `class_i` | `IsIn("mhc_class", ["I"])` |
| `class_ii` | `IsIn("mhc_class", ["II"])` |

Both require a `mhc_class` column. `read_pvacseq()` produces one; for fresh `TopiaryPredictor` results, derive it first:

```python
from topiary import derive_mhc_class
df["mhc_class"] = derive_mhc_class(df["allele"])
```

## DSL tree

Every DSL expression is a `DSLNode`. The tree is composed of:

| Leaf | Produces |
|------|----------|
| `Const(v)` | Constant scalar |
| `Column(name)` | Per-group first-row of that column |
| `IsIn(target, values, negate=False)` | Per-group boolean membership test against scalar values (no float cast) over a column name or categorical `AlleleMetadata` node (`mhc_gene`, `mhc_species`, `mhc_class`); reachable via `.eq` / `.ne` / `.isin` |
| `AlleleGene` / `mhc_gene`, `AlleleSpecies` / `mhc_species`, `AlleleClass` / `mhc_class` | `mhcgnomes`-backed allele gene, species prefix, and class accessors |
| `WhereExpr(cond, true_expr, false_expr)` / `where(...)` | Vectorized conditional over scalar or `DSLNode` branches (`NaN` condition selects `false_expr`) |
| `OddsExpr(inner, max_p=0.9999)` / `.odds()` / `odds(...)` | Uncompressed odds `p / (1 - p)` with `p = inner.clip(0.0, max_p)` |
| `InvRankExpr(inner, floor=0.01)` / `.inv_rank()` / `inv_rank(...)` | Uncompressed inverse percentile rank `1 / (max(rank, 0) + floor)` |
| `InvRankAgg` / `inv_rank_geomean(...)` / `inv_rank_mean(...)` | Multi-rank Soft-AND (`geomean`) and Soft-OR (`mean`) inverse-rank consensus with NaN-skipping weight renormalization |
| `Field(kind, field, method=None, version=None, scope="")` | Per-group first-row of `{scope}{field}` for rows matching `kind` (and `method` / `version` if given) |
| `Len(scope="")` | Peptide length |
| `Count(chars, scope="")` | Amino-acid character count |

| Composite | Purpose |
|-----------|---------|
| `BinOp(left, right, op)` | Elementwise `+`, `-`, `*`, `/`, `**` |
| `UnaryOp(inner, fn)` | `abs`, `log`, `log2`, `log10`, `log1p`, `exp`, `sqrt` |
| `NormExpr`, `SurvivalExpr`, `LogisticExpr`, `ClipExpr`, `AggExpr` | Gaussian CDF / survival, logistic, clip, aggregate |
| `Comparison(left, op, right)` | `<=`, `>=`, `<`, `>`, `==`, `!=` → boolean Series |
| `BoolOp(op, children)` | `&`, `\|`, `~` over boolean children |

Boolean and numeric nodes compose freely — `(Affinity <= 500) * Affinity.score` is valid.

## wt (scope prefix)

Wildtype scope prefix. Reads `wt_*` columns for ranking expressions. For `predict_from_fragments()` and variant-derived predictions, `TopiaryPredictor(predict_wt=True)` populates WT prediction columns by scoring `wt_peptide` with the configured MHC model(s):

```python
# Python API (capitalized kind names)
wt.Affinity.value                 # reads wt_value
wt.Affinity.score                 # reads wt_score
wt.Affinity["netmhcpan"].score    # qualified WT

# String DSL (lowercase kind names)
# wt.affinity.value
# wt.affinity.score
# wt.affinity["netmhcpan"].score
```

For ranking expressions only (not filters). Returns NaN when WT columns are absent or the row has no length-compatible WT peptide.

## shuffled and self (reserved scope prefixes)

Two more column-prefix scopes, reserved for values a producer computes
elsewhere. `shuffled.affinity` reads `shuffled_value`, `self.affinity.score`
reads `self_score`, and so on, exactly as `wt.` reads `wt_*`:

```python
from topiary import Column, apply_filter, parse

# Keep peptides that bind better than their shuffled decoy.
parse("affinity.value < shuffled.affinity.value")
```

Topiary never populates these columns. Supply them on the frame and the scope
reads them; leave them out and every expression under the scope evaluates to
`NaN`, which filters to `False` and sorts as a missing key. That is the
difference from `wt.` (populated by `predict_wt=True`) and from
`self_nearest.` (populated by `SelfProteome` / `predict_self_nearest`).

`self.` is *not* nearest-self: it is a whole separate prefix kept for a
producer's own definition of a self-match. Use `self_nearest.` for the
columns Topiary computes.

## len and count()

Peptide-level expressions that compose with scope prefixes:

```python
# String DSL
len                           # peptide length (reads peptide_length column)
count('C')                    # cysteine count (reads from peptide column)
wt.len                        # wildtype peptide length (reads wt_peptide_length)
wt.count('C')                 # wildtype cysteine count (reads from wt_peptide)
```

## Expr transforms

| Method | Description |
|--------|-------------|
| `.ascending_cdf(mean, std)` | Gaussian CDF: higher input → higher output. Alias: `.norm()` |
| `.descending_cdf(mean, std)` | 1-CDF: lower input → higher output (for IC50, rank) |
| `.logistic(midpoint, width)` | Logistic sigmoid: `1 / (1 + exp((x - midpoint) / width))` |
| `.clip(lo, hi)` | Clamp to range |
| `.hinge()` | `max(0, x)` — zeroes out negative values |
| `.log()` / `.log2()` / `.log10()` | Logarithm |
| `.log1p()` | `log(1 + x)`, accurate for small x |
| `.exp()` | Exponential |
| `.sqrt()` | Square root |
| `.odds(max_p=0.9999)` | Uncompressed probability odds `p / (1 - p)` with `p = clip(0, max_p)` |
| `.inv_rank(floor=0.01)` | Stabilized inverse percentile rank `1 / (max(rank, 0) + floor)` |
| `.fillna(value)` | Replace missing (`NaN`) values with a scalar fallback |
| `abs(expr)` | Absolute value |
| `expr ** n` | Power |
| `+`, `-`, `*`, `/` | Arithmetic between expressions and scalars |

## Aggregation functions

Combine multiple expressions, skipping NaN values (with optional per-row weight renormalization via `weights=[...]`):

| Function | Description |
|----------|-------------|
| `mean(a, b, ..., weights=None)` | Arithmetic mean (optional NaN-skipping `weights`) |
| `geomean(a, b, ..., weights=None)` | Geometric mean (skips non-positive; optional NaN-skipping `weights`) |
| `odds(expr, max_p=0.9999)` | Standalone probability odds transform `p / (1 - p)` |
| `inv_rank(expr, floor=0.01)` | Standalone stabilized inverse percentile rank `1 / (max(rank, 0) + floor)` |
| `inv_rank_geomean(*ranks, floor=0.01, weights=None)` | Soft-AND multi-rank consensus `geomean(1 / (r_i + floor))` |
| `inv_rank_mean(*ranks, floor=0.01, weights=None)` | Soft-OR multi-rank rescue `mean(1 / (r_i + floor))` |
| `where(cond, true_expr, false_expr)` | Vectorized conditional over scalar or `DSLNode` branches (pairs with `mhc_gene`, `mhc_species`, `mhc_class`) |
| `minimum(a, b, ...)` | Minimum value |
| `maximum(a, b, ...)` | Maximum value |
| `median(a, b, ...)` | Median (mean of middle two for even count) |

```python
from topiary import mean, geomean, minimum

# Average binding across models
mean(Affinity["netmhcpan"].logistic(350, 150),
     Affinity["mhcflurry"].logistic(350, 150))

# Best binding across models
minimum(Affinity["netmhcpan"].value, Affinity["mhcflurry"].value)
```

## Building the long form

Callers holding `mhctools.Prediction` objects — a report reader, a cache, anything that didn't run a `TopiaryPredictor` end to end — should build the frame with `from_predictions` rather than by hand:

```python
from topiary import from_predictions

df = from_predictions(predictions)                       # Prediction objects
df = from_predictions(model.predict_dataframe(peptides)) # or mhctools' own rows

df = from_predictions(
    predictions,
    allele_set={"pMHC_presentation": patient_alleles},   # genotype-level kinds
)
```

Rows come back **in input order**, one per prediction, which is what lets positional data line up:

```python
df = from_predictions(
    predictions,
    extra_columns={"prediction_id": ids, "peptide_offset": offsets},
    allele_set=lambda prediction: attribution_for(prediction),
)
```

`extra_columns` carries identity a prediction doesn't itself have — a provenance key the consumer groups by, or an offset belonging to the candidate a peptide came from rather than to the prediction. A scalar fills the column; a sequence is positional and must match the input's length. `allele_set` also takes a callable, for attribution decided per peptide, where two peptides in one frame legitimately get different sets for the same kind.

It renames to topiary's column vocabulary, fills the context columns a producer may not have set, derives `peptide_length`, and backfills `affinity` for affinity rows — the same normalization `TopiaryPredictor` applies to its own output, so both paths produce one long form. A hand-written builder is a copy of that schema topiary can't see and can't migrate: a column added here never reaches it.

`value` remains absent for score-only outputs such as presentation and processing. Read their `score` or percentile rank (`presentation.score`, `presentation.rank` in the DSL); Topiary does not copy a score into a quantitative value or invent a measurement unit. Supplied values and their measurement context are preserved. This applies equally to live predictions, `from_predictions`, cached tool-output imports and replay. Missing values remain missing through the typed CSV/TSV codec; they are not zero.


## Filter expressions

| Expression | Creates |
|------------|---------|
| `Affinity <= 500` | `Comparison(Field(pMHC_affinity, "value"), <=, 500)` |
| `Affinity.rank <= 2` | `Comparison(Field(pMHC_affinity, "percentile_rank"), <=, 2)` |
| `Affinity.score >= 0.5` | `Comparison(Field(pMHC_affinity, "score"), >=, 0.5)` |
| `Column("x") <= 2` | `Comparison(Column("x"), <=, 2)` |
| `(A) \| (B)` | `BoolOp(\|, [A, B])` |
| `(A) & (B)` | `BoolOp(&, [A, B])` |

Apply with `apply_filter(df, node)` and `apply_sort(df, [nodes])`.

Every argument that takes an expression -- `apply_filter`, `apply_sort`,
`evaluate_scores`, `rank_candidates`, `TopiaryResult.filter_by` / `sort_by`
and `TopiaryPredictor(filter_by=..., sort_by=...)` -- accepts the same three
forms: a DSL string, a node, or a kind accessor such as `Affinity`, which
stands for its `.value`. Sort arguments also take a list, primary key first.
They all route through `as_dsl_node` / `as_dsl_nodes`, which you can call
directly to validate an expression before using it. Anything else raises
`TypeError`; a `bool` gets a message pointing at `.eq()`, since it is almost
always `Column("x") == "y"` (see below).

### Context options

For portable policy definitions, `SelectionPolicy` stores explicit filter/score
strings and model/version selections. `resolve_selection_policy(mapping)` fills
authoring defaults after a consumer has composed its overrides;
`SelectionPolicy.from_dict(mapping)` strictly reloads a complete definition.
`to_dict()` and `sha256` expose the effective settings and content identity.
`read_selection_policy(path)` / `write_selection_policy(policy, path)` provide
JSON IO; writes refuse existing files. `evaluate_selection_policy(result,
policy, provenance=None)` (followed by `select_policy_representatives`) and
`rank_candidates` evaluate a `SelectionPolicy` and return a `TopiaryResult`
carrying the effective definition and separate provenance/execution metadata.
See the [policy workflow and consumer boundary](combined-sources.md#named-selection-policies).

`apply_filter`, `apply_sort` and `evaluate_scores` share five keyword-only
options, all forwarded to `EvalContext`:

| Option | Meaning |
|--------|---------|
| `group_keys` | Explicit group identity columns; default infers them from the DataFrame |
| `default_methods` | Per-kind default `prediction_method_name` for unqualified references |
| `default_versions` | Per-`(kind, model)` default `predictor_version`, when one model has several |
| `kind_support` | Per-(model, kind) metadata from `TopiaryPredictor.kind_support` |
| `alleles` | Alleles peptides are evaluated against, so allele-free evidence reaches a genotype. Sequence (all peptides), mapping, or callable (per peptide) |

See [Group identity](ranking.md#group-identity) for when to pass `group_keys`.

All three also accept `context=`, a prebuilt `EvalContext` used in place
of the five options above — see [Sharing a
context](ranking.md#sharing-a-context).

### EvalContext attributes

What a node reads off the `ctx` handed to its `eval()` — see [Writing your
own node](ranking.md#writing-your-own-node):

| Attribute | Meaning |
|-----------|---------|
| `ctx.df` | The prediction rows to group. Identity keys are normalized, so a `groupby(ctx.group_keys)` over it cannot produce a key `group_index` lacks |
| `ctx.group_keys` | The identity columns, in order |
| `ctx.group_index` | Unique group keys — a flat `Index` for one key, a `MultiIndex` for several. Every `eval()` returns a Series indexed by this |
| `ctx.key_frame` | Just the group-key columns of `ctx.df` |
| `ctx.row_group_codes()` | Each row's position in `group_index`, for mapping a per-group result back onto rows |
| `ctx.row_group_tuples()` | Each row's group key, aligned to `ctx.df.index` |
| `ctx.empty_series(fill)` | A `group_index`-shaped Series, for a node with nothing to say |
| `ctx.is_built_on(df)` | Whether this context was built on `df` itself — the identity check `apply_*` make before accepting a `context=` |
| `ctx.derive(**opts)` | A context on the same frame with options changed, reusing the grouping |

## String parsing

### Kind aliases

| Alias | Kind |
|-------|------|
| `affinity`, `ba`, `aff`, `ic50` | `pMHC_affinity` |
| `presentation`, `el` | `pMHC_presentation` |
| `stability` | `pMHC_stability` |
| `processing`, `antigen_processing` | `antigen_processing` |

### Tool-qualified kinds

Prefer colon syntax: `netmhcpan:affinity`, `mhcflurry:el`,
`netmhcpan:ba`. The older underscore aliases also work:
`netmhcpan_affinity`, `mhcflurry_el`, `netmhcpan_ba`.

### parse

The unified DSL parser. Returns a `DSLNode`.

| String | Result |
|--------|--------|
| `"affinity <= 500"` | `Comparison(Field(pMHC_affinity, "value"), <=, 500)` |
| `"netmhcpan_ba <= 500"` | `Comparison(Field(pMHC_affinity, "value", method="netmhcpan"), <=, 500)` |
| `"netmhcpan:affinity <= 500"` | `Comparison(Field(pMHC_affinity, "value", method="netmhcpan"), <=, 500)` |
| `"affinity:netmhcpan <= 500"` | `Comparison(Field(pMHC_affinity, "value", method="netmhcpan"), <=, 500)` |
| `"netmhcpan.affinity <= 500"` | `Comparison(Field(pMHC_affinity, "value", method="netmhcpan"), <=, 500)` |
| `"netmhcpan[4.1b]:affinity.score"` | `Field(pMHC_affinity, "score", method="netmhcpan", version="4.1b")` |
| `"netmhcpan-4.1b:affinity.score"` | `Field(pMHC_affinity, "score", method="netmhcpan", version="4.1b")` |
| `"netmhcpan[release-2.2.0]:affinity.score"` | `Field(pMHC_affinity, "score", method="netmhcpan", version="release-2.2.0")` |
| `"affinity['netmhcpan', '4.1b'].value <= 500"` | `Comparison(Field(..., method="netmhcpan", version="4.1b"), <=, 500)` |
| `"column(cysteine_count) <= 2"` | `Comparison(Column("cysteine_count"), <=, 2)` |
| `"a <= 500 \| b <= 2"` | `BoolOp(\|, [Comparison(a), Comparison(b)])` |
| `"a <= 500 & b <= 2"` | `BoolOp(&, [Comparison(a), Comparison(b)])` |

Mixing `|` and `&` follows standard precedence (`&` binds tighter than `|`); use parentheses for the other grouping.

## Input functions

| Function | Input | Returns |
|----------|-------|---------|
| `read_fasta(path)` | FASTA file | `{name: sequence}` |
| `read_peptide_fasta(path)` | FASTA of peptides | `{name: peptide}` |
| `read_peptide_csv(path)` | CSV with `peptide` col | `{name: peptide}` |
| `read_sequence_csv(path)` | CSV with `sequence` col | `{name: sequence}` |
| `read_tsv(path)` / `read_csv(path)` | Topiary-format table with comment-block metadata | `TopiaryResult` |
| `read_lens(path, binding_metrics=None)` | LENS report (v1.4 / v1.5.1 / v1.9) | `TopiaryResult` (wide form) |
| `read_pvacseq(path)` | pVACseq aggregated or `all_epitopes` TSV (MHC-I or MHC-II) | `TopiaryResult` (long form) |
| `read_isovar_hypotheses(data, tag=None)` | Isovar hypothesis JSON/JSON.gz export or mapping | `TopiaryResult` of comparison observations; no generated candidates |
| `read_isovar_patient_background_pairs(data, tag=None)` | Isovar patient-background JSON/JSON.gz export or mapping | `TopiaryResult` of typed comparison observations, including an explicit `identical` / `amino_acid_divergent` / `unavailable` bounded-protein state; no generated candidates or policy |
| `normalize_isovar_rna_support(support, evidence_sets=None, evidence_scope=None)` | Legacy or current Isovar RNA support mapping | Validated copy with canonical read fields, optional label counts/completeness, and preserved provenance |
| `melt_pvacseq_algorithms(result)` | Loaded pVACseq `all_epitopes` result | `TopiaryResult` with one row per (peptide, allele, algorithm) |
| `parse_prediction_metric(model_name, metric_name)` | External predictor and metric labels | `PredictionMetric(method, kind, field, sequence)` or `None` when ambiguous |
| `derive_mhc_class(allele_series)` | Allele Series (mhcgnomes-normalized or raw) | Series of `"I"` / `"II"` / `pd.NA` |
| `derive_mhc_gene(allele_series)` / `allele_gene_name(value)` | Allele Series or scalar allele string | Parsed MHC gene name (`"A"`, `"C"`, `"K"`, `"88"`, `"DQA1/DQB1"`) or `pd.NA` / `None` |
| `derive_mhc_species(allele_series)` / `allele_species_prefix(value)` | Allele Series or scalar allele string | Parsed MHC species prefix (`"HLA"`, `"H2"`, `"DLA"`, `"Mamu"`) or `pd.NA` / `None` |
| `parse_allele(allele, species=None)` | One allele in any mhcgnomes spelling | The mhcgnomes `Allele`, class II `Pair` or `AlleleWithoutGene`; raises `AlleleError` for a missing value, a non-string, an unparseable string, a serotype, gene, haplotype or other non-allele, an allele group (`HLA-A*02`, as mhcgnomes' `is_allele_group` marks it), a G/P typing group, a null allele (`N`) or a pair without concrete alpha/beta alleles of the same species |
| `canonical_allele_name(allele, species=None)` | One allele in any mhcgnomes spelling | Canonical name of `parse_allele(allele)`; raises `AlleleError` (a `ValueError`) on the same inputs |
| `canonical_allele_names_or_raw(values, species=None)` | Iterable of allele values | List of canonical names; values that are not one allele are kept as given with one logged warning per distinct value; missing and non-string values pass through silently |
| `allele_rejection_reason(parsed)` | Any `mhcgnomes.parse` result | `None` for a usable allele, else the reason `parse_allele` gives |
| `allele_expression_caveats(parsed)` | Any `mhcgnomes.parse` result | Tuple naming each allele or chain whose mhcgnomes `cell_surface_expression` is low, uncertain or absent (secreted, cytoplasmic, pseudogene), with mhcgnomes' meaning of its annotations; `parse_allele` logs these once per process and accepts the allele |
| `resolve_old_allele_name(allele, species=None)` | One allele name as given | The allele mhcgnomes resolves an old, group-looking name to (`Mamu-A01` → `Mamu-A1*001:01`, via `use_allele_aliases=True`), else `None`; `parse_allele` names it when it refuses the group |
| `allele_chains(parsed)` | Any `mhcgnomes.parse` result | `(alpha, beta)` for a `Pair`, `(allele,)` for an `Allele`, else `()` |
| `slice_regions(seqs, regions)` | Sequences + intervals | `{name:start-end: subseq}` |
| `exclude_by(df, ref, mode)` | DataFrame + ref sequences | Filtered DataFrame |

### Custom metadata in TSV and CSV

`TopiaryResult.extra` stores custom metadata (nest dataset fields under a custom
key, e.g. `extra={"dataset": {"source": "sha256", "form": "reads"}}`). Dicts,
lists, and strings with line breaks, surrounding whitespace, or a `json:` prefix
are JSON-encoded in header comments (`kind_support` strings are always quoted).
Writers validate keys before opening files and reject empty/whitespace/`=` keys
and reserved built-in keys (`topiary_version`, `form`, `source`, `filter_by`,
`sort_by`, `topiary_flank_encoding`, `topiary_text_encoding`,
`topiary_json_encoding`, or `model:*`).

Flank and structured-column headers (`topiary_flank_encoding`,
`topiary_json_encoding`) are derived automatically; see
[saving and reloading flanking context](combined-sources.md#save-and-reload-flanking-context).

### Correcting a LENS binding-column mapping

`read_lens` first applies the same prediction vocabulary as `read_pvacseq` to
new predictor-shaped columns. `EL` means presentation, `BA` / `Aff` /
`Affinity` mean affinity, and `IM` means immunogenicity; explicit quantity
words take precedence. It warns when the remaining tool/metric pair is still
ambiguous. Pass `binding_metrics` to close that gap without waiting for a
topiary release:

```python
read_lens(path, binding_metrics={
    ("newtool", "opaque_metric"): ("affinity", "value"),
    ("sometool", "noisy_metric"): None,   # not a prediction
})
```

Overrides merge over the built-in table, so one column can be patched
without restating the rest, and a built-in mapping can be corrected as
well as a missing one added.

Two columns of one tool cannot share a `(kind, field)` — that would put
a duplicate column in the frame, making one set of values unreachable
and `to_long()` fail. A mapping that would do it is refused, naming both
source columns; map one to a different field, or to `None`.

Keys are `(tool, metric)` — the pair the warning itself names — and
carry no version, so one entry covers a tool however a file spells its
release. Values are `(kind, field)` with `field` one of
`value` / `score` / `rank`, validated up front; `None` declares the
column a non-prediction, silencing the warning while leaving the column
in place as an annotation column.

LENS's normalized wide schema describes the mutant peptide and has no
WT-scoped prediction fields. A newly inferred WT-specific column is therefore
left under its original name with a warning; Topiary does not relabel it as an
MT value.

## Source functions

| Function | Returns |
|----------|---------|
| `sequences_from_gene_names(names)` | `{GENE\|TRANSCRIPT: seq}` |
| `sequences_from_gene_ids(ids)` | `{GENE\|TRANSCRIPT: seq}` |
| `sequences_from_transcript_ids(ids)` | `{GENE\|TRANSCRIPT: seq}` |
| `sequences_from_transcript_names(names)` | `{GENE\|TRANSCRIPT: seq}` |
| `tissue_expressed_sequences(tissues)` | `{GENE\|TRANSCRIPT: seq}` |
| `tissue_expressed_gene_ids(tissues)` | `set` of Ensembl gene IDs |
| `cta_gene_ids(group="CTA", *, species="human", ...)` | `set` of Ensembl gene IDs for an OncoRef candidate antigen group (human, dog, or mouse) |
| `cta_sequences(release=None, *, species="human", group="CTA", ..., expression=None, min_expression=None, allow_cohort_proxy=False)` | Antigen protein sequences from OncoRef, optionally gated by bulk or cohort-proxy expression |
| `cta_fragments(release=None, *, species="human", group="CTA", ..., expression=None, min_expression=None, allow_cohort_proxy=False, sample_name=None)` | `list[ProteinFragment]` (`source_type="cta"`) with optional OncoRef filters, expression attachment, and gating |
| `fragments_from_oncoref_bundle(bundle=None, *, target_policy="direct_cta", include_roles=("allow",), expression=None, min_expression=None, allow_cohort_proxy=False, sample_name=None)` | `list[ProteinFragment]` from a verified OncoRef `SequenceBundle` across human, mouse, or canine |
| `fragments_from_ncorf_variants(variants, catalog, *, padding_around_mutation=None, epitope_lengths=(8, 9, 10, 11), gene_expression=None, transcript_expression=None, sample_name=None)` | DNA-only `variant:ncorf_reference` `ProteinFragment`s via `varcode.predict_orf_effects` without a BAM |
| `fragments_from_named_sequences(sequences, *, source_type="synthetic", sequence_source="direct_sequence", species=None, sample_name=None, annotations=None)` | Provenance-bearing `ProteinFragment`s from named sequences (viral panels, synthetic targets, etc.) |
| `fragments_from_fasta(path, *, source_type="synthetic", sequence_source="fasta", species=None, sample_name=None, annotations=None)` | Provenance-bearing `ProteinFragment`s loaded from plain or gzipped protein FASTA |
| `ensembl_genome(release=None, species="human")` | Shared genome resolver, also exported from `topiary` |
| `non_cta_sequences(release=None, *, species="human", group="CTA", ...)` | Non-CTA protein sequences (complement of the selected OncoRef antigen group for human, dog, or mouse) |
| `ensembl_proteome()` | All Ensembl proteins |
| `available_tissues()` | List of tissue names |
| `representative_transcript(transcripts)` | Selected representative protein transcript, or `None` if no protein is available |

Gene-name, gene-ID, CTA (`cta_gene_ids` via OncoRef), and tissue sources pick
one representative protein per gene via `representative_transcript(gene.transcripts)`
(and over candidate subsets for `--protein-change`): complete coding translations
first, then standard amino acids only, then length, then transcript-ID order
(genes without a protein return `None` / are omitted). Explicit transcript
requests return the requested sequences, while `ensembl_proteome()` and
`non_cta_sequences()` enumerate all proteins.

### Which genes count as cancer-testis antigens

`cta_gene_ids()` (also exported at top level from `topiary`) is the single
implementation used by `cta_sequences()`, `cta_fragments()`,
`non_cta_sequences()`, and `SelfProteome`'s `include="non_cta"` scope, so they
cannot disagree about which genes leave a self proteome.

[OncoRef](https://github.com/pirl-unc/oncoref) is the authority for packaged
antigen membership across human, dog, and mouse (including Ensembl and Latin
aliases such as `homo_sapiens`, `canis_familiaris`, and `mus_musculus`). All
antigen group names and filter options forward directly to `oncoref.antigens`
without reimplementing OncoRef predicates in Topiary.

| Parameter | Values | Meaning |
|-----------|--------|---------|
| `group` | `"CTA"` (default), `"CA"`, `"RA"`, `"CA\|RA"` | Core OncoRef candidate antigen sets (cancer-testis, cancer, reproductive, or union) |
| `group` (sex-restricted) | `"CTA-M"`, `"CTA-F"`, `"CTA-E"`, `"CTA-MF"`, `"CTA-P"`, `"RA-*"` | Sex- or reproductive-compartment-restricted CTA and RA sets |
| `group` (origin codes) | `"CTA-G"`, `"CTA-Dev"`, `"CTA-Pl"`, `"CTA-O"`, composites like `"CTA-G+Dev"`, `"RA-*"` | Exact single or composite biological-origin codes |
| `origin`, `exclude_origin` | `"germline"` / `"G"`, `"embryo_fetal"` / `"Dev"`, `"placenta"` / `"Pl"`, `"sex_organ"` / `"O"`, or exact origin code | Non-disjoint component check or exact origin-code match/exclusion |
| `sex`, `pregnant`, `lactating`, `protect`, `accept_loss`, `absent`, `allow_incomplete_scope` | Host-context overrides | Exclude antigens expressed in protected host compartments |
| `ectopic_only`, `replicated_only`, `min_fold`, `min_patients`, `mode`, `criteria` | Activation and stringency filters | Filter by ectopic tumor activation, patient replication, enrichment fold, preset `mode` (`"all"`, `"loose"`, `"standard"`, `"strict"`), or custom `AntigenCriteria` |

OncoRef background and exclusion categories (`"all"`, `"Unsafe"`, `"Other"`,
`"Unsafe|Other"`) are refused because passing one where a candidate antigen set
is expected would remove healthy self from a non-CTA reference proteome. For
`shared_sequence` role filtering (`"exclude"`, `"exclude_and_review"`, `"all"`),
use `SelfProteome.from_oncoref_bundle()`. Exact gene counts move with the
installed OncoRef catalog; the OncoRef group and filter semantics are the
contract.

## Peptide properties

```python
from topiary import add_peptide_properties, available_properties, peptide_properties

# Compute properties for a single peptide string (returns dict, no DataFrame allocation)
props = peptide_properties("SIINFEKL", groups=["manufacturability"])

# Add properties to predictions DataFrame
df = add_peptide_properties(df)                              # all
df = add_peptide_properties(df, groups=["core"])             # named group
df = add_peptide_properties(df, include=["charge"])          # specific
df = add_peptide_properties(df, peptide_column="wt_peptide", prefix="wt_")

# List available properties and their groups
available_properties()
```

Groups: `"core"`, `"manufacturability"`, `"immunogenicity"`. See [Peptide Properties](properties.md) for details.

### Occurrence policy and criterion evaluation

- `evaluate_selection_policy(result, policy, group_keys=..., alleles=...,
  source_contexts=...)` returns `PolicyEvaluation` with complete `evidence`,
  `occurrences`, `selected` and criterion `audit` views.
- `replay_selection_policy(evidence)` repeats evaluation from the embedded
  definition and materialized runtime context without prediction.
- `select_policy_representatives(evaluation, candidate_keys=..., strata=...)`
  selects actual occurrences and links alternatives without adding support.
- `describe_evaluation_context(context)` materializes grouping, model choices
  and per-occurrence genotype declarations for replay.
- `candidate_identifier(sample, peptide, allele)` shares combined/projected
  pMHC identity, using mhcgnomes for allele canonicalization.
- `SelectionCriterion`, `RankingTerm`, and `resolve_selection_expression`
  define and expand named DSL criteria with role/cycle validation.
- `evaluate_selection_criteria(policy, context, references=...)` exposes named
  measurements and reasons; `evaluate_filter(frame, expression, context=...)`
  exposes group decisions without discarding rows.

See [the complete source-policy workflow](combined-sources.md#named-criteria-and-audit-decisions)
for schema compatibility, source-local defaults, unknown handling and persistence.

## RNA expression loaders (`topiary.rna`)

| Function / Class | Returns |
|------------------|---------|
| `load_gene_expression(path, *, require_unit="tpm", id_column=None, value_column=None, genome=None, allow_unmapped=False, require_transcript_rollup=False)` | `GeneExpressionTable` (`df` with `gene_id`, `gene_symbol`, `value`, plus `unit`, `source_format`, `rolled_up_from_transcripts`, `unmapped_transcript_count`, `unmapped_tpm_mass`, `id_column`, `value_column`) |
| `load_bulk_gene_expression(path, *, id_column=None, value_column=None, genome=None, require_unit=("tpm", "ntpm"), require_transcript_rollup=False, allow_unmapped=False)` | `BulkGeneExpressionLookup` with `.lookup(gene_id=..., gene_name=...)` returning `measured` `GeneExpressionLookupEntry` |
| `load_cohort_proxy_expression(cancer_type, *, species="human", host_taxon_id=None)` | `CohortProxyExpressionLookup` backed by OncoRef cancer cohorts; `.lookup(...)` returns `approximated` `GeneExpressionLookupEntry` |
| `attach_expression_to_fragments(fragments, expression, *, overwrite=False)` | New `list[ProteinFragment]` with `gene_expression`, `field_provenance["gene_expression"]`, and `gene_expression_*` provenance annotations attached (never fabricates variant RNA reads) |
| `rollup_transcript_tpm_to_gene(input_path, output_path, *, genome=None, id_column=None, value_column=None, allow_unmapped=False)` | Writes a rolled-up `gene_id`, `gene_symbol`, `tpm` TSV from transcript-level quantifiers |
| `classify_expression_unit(column_name)` | `"tpm"`, `"ntpm"`, `"fpkm"`, `"rpkm"`, `"cpm"`, `"counts"`, `"log_expression"`, `"zscore"`, or `None` |
| `resolve_column(columns, requested, *, candidates=(), role="column", path="")` | Exact-first column match; raises `ValueError` on duplicate or case-colliding headers |
| `detect_expression_format(filepath, columns)` | `"salmon"`, `"kallisto"`, `"piscem"`, `"oarfish"`, `"rsem_gene"`, `"rsem_transcript"`, `"stringtie_gtf"`, `"cufflinks"`, or `"generic"` |
| `load_expression(filepath, id_col=None, val_cols=None)` | Raw `DataFrame` with original ID and value columns |

`load_gene_expression()` reads plain and compressed (`.gz`, `.bz2`, `.xz`) bulk RNA expression tables
(Salmon, Kallisto, piscem, oarfish, RSEM, StringTie GTF, Cufflinks, and generic TSV/CSV),
enforces linear TPM by default (`require_unit="tpm"` or a collection such as `("tpm", "ntpm")`),
drops negative values under non-negative units, normalizes literal NA tokens in ID/symbol columns,
preserves GENCODE `_PAR_Y` suffixes and verbatim numeric-looking IDs, and sums transcript-level
isoforms additively per gene.

For DNA-only or hybrid target workflows, `attach_expression_to_fragments()` joins either a patient bulk
table (`BulkGeneExpressionLookup` / `GeneExpressionTable` -> `field_provenance["gene_expression"] = "measured"`)
or an OncoRef human cancer-type cohort prior (`load_cohort_proxy_expression("SKCM")` ->
`field_provenance["gene_expression"] = "approximated"`) onto `ProteinFragment`s. `predict_from_fragments()`
surfaces `gene_expression_provenance` and `gene_expression_source` alongside `gene_expression`, so DSL
filters and rankings can keep observed patient RNA distinct from cohort proxy priors.

## Protein synthesis rate and abundance vocabulary

Zero-GPU helpers implementing the cross-repo 4-quantity abundance vocabulary
(mRNA `peptide_tpm`, turnover-free per-mRNA translation efficiency / linear
`translation_rate` / `relative_translation_weight`, nascent
`protein_synthesis_rate` / `relative_protein_synthesis_rate`, and steady-state
MS proteomics `protein_abundance`; see
[RNA expression annotation](expression.md#standardized-4-quantity-abundance-vocabulary-and-protein-synthesis-rate)):

| Function / Constant | Purpose |
|---------------------|---------|
| `predict_protein_synthesis_rate(peptide_transcripts, transcript_tpm=None, *, transcript_translation=None, translation_units=None, translation_column=None, alpha=None, ...)` | Sums coding-transcript TPM and applies explicit `ln_` / `log2_` / `linear_` translation scaling per transcript before peptide aggregation, with Ensembl release and transcript-version checks. |
| `attach_protein_synthesis_rate(predictions, peptide_transcripts, transcript_tpm=None, *, transcript_translation=None, translation_units=None, ...)` | Non-mutating attachment of peptide-level synthesis rate columns onto a `DataFrame` or `TopiaryResult`. |
| `load_orfdata_translation_table(species="human", *, assembly=None, ensembl_release=None, panel=None, ...)` | Loads precomputed Ensembl reference translation tables via `orfdata.load_translation_table()` with scope/units validation (`exp(score)` for `ln_compositional_regression_residual`). |
| `predict_orfdata_translation_weights(transcripts, *, species="human", panel=None, ...)` | Scores spliced transcripts with `orfdata`'s CPU translation model into `ln_translation_efficiency_residual` and `relative_translation_weight = exp(score)`. |
| `normalize_transcript_id(value)` | Strips Ensembl version suffixes while preserving GENCODE `_PAR_Y` suffixes. |
| `hla_c_locus_weight(c_weight=0.35)` | Builds `where(mhc_gene.eq("C"), c_weight, 1.0)`. |
| `odds_synthesis_expression(...)` / `inv_rank_synthesis_expression(...)` | Composable odds-space and inverse-rank consensus DSL builders defaulting to `protein_synthesis_rate` in RNA mode and `translation_rate.fillna(1.0)` in DNA-only mode. |
| `ABUNDANCE_VOCABULARY_COLUMNS`, `SUPPORTED_TRANSLATION_UNITS`, `LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS`, `LN_TRANSLATION_EFFICIENCY_UNITS`, `LOG2_TRANSLATION_EFFICIENCY_UNITS`, `LINEAR_TRANSLATION_RATE_UNITS`, `RELATIVE_TRANSLATION_WEIGHT_UNITS`, `LINEAR_MEAN_RIBOSOME_LOAD_UNITS` | Canonical column and unit constants shared across OpenVax / PIRL-UNC consumers. |

## Whole-proteome pipeline (`topiary.proteome`)

Species-general full-proteome and pre-extracted somatic multi-model pMHC,
antigen processing, translation efficiency, and expression orchestration (see
[Whole-Proteome Pipeline](proteome.md)):

| Function / Class | Purpose |
|------------------|---------|
| `predict_proteome(*, output_dir, species="human", ensembl_release=None, alleles=None, allele_panels=None, cell_lines=None, reuse_archives=None, attach_hitlist_ligands=False, predictors="fast", backend="auto", dry_run=False, ...)` | Runs all five stages (corpus + additive overlays, translation efficiency & RNA expression, optional Hitlist DIA/DDA MS ligands, streaming per-allele & joint haplotype waves with cross-archive reuse, optional adaptive screening & 10k reference calibration, optional DSL ranking, and atomic v2 `manifest.json`), returning `ProteomeArchive` (or `ProteomeExecutionPlan` on `dry_run=True`). |
| `predict_cell_line(cell_line, *, output_dir, reuse_archives=None, predictors="fast", use_cell_line_expression=True, attach_hitlist_ligands=False, hitlist_bundle=None, hitlist_acquisition_modes=None, haplotype_mode=True, ...)` | One-call entry point for any curated cell line or inbred strain: auto-resolves HLA Class I/II genotype and species, reuses existing per-allele/processing/matching-genotype haplotype predictions from `reuse_archives`, attaches reference cell-line RNA TPM and optional Hitlist DIA/DDA ligands, and records full provenance. |
| `plan_proteome_run(...)` | Builds a declarative `ProteomeExecutionPlan` (resolving allele panels, `Predictor x Allele` compatibility matrix, Class I/II lengths, auto flank promotion, license/DTU gates, and backend resolution) without running models. |
| `resolve_allele_panels(...)` / `list_allele_panels()` / `resolve_cell_line_profile(name)` / `describe_cell_line(name)` / `list_cell_lines()` / `load_sample_genotypes_file(path)` / `load_cell_line_expression(cell_line)` / `lookup_hitlist_cell_line_ms_studies(cell_line)` / `load_hitlist_cell_line_ligands(cell_line, ...)` / `classify_alleles_for_planning(alleles)` / `build_allele_compatibility_matrix(...)` | Composes public global, Class II, cell-line (`hitlist.mhc_genotypes`), Tsarina, and non-human MHC panels, loads custom YAML/JSON/TSV sample genotype configs, inspects/loads public cell-line reference RNA TPM (`hitlist.line_expression` / `oncoref` HPA+CCLE) and Hitlist DIA/DDA MHC ligands, and builds the planning-time species/class compatibility matrix. |
| `load_proteome_corpus(...)` / `extract_peptide_contexts(...)` | Resolves Ensembl, `orfdata` ncORF/viral, custom FASTA, or `--input-peptides` corpora plus additive somatic overlays (`extra_variants`, `extra_proteins`, `extra_peptides`) with deterministic `seq_id` / `context_id` assignment and lossless `(peptide, n_flank, c_flank)` extraction. |
| `build_adaptive_prefilter(archive_dir, screen_predictors, contexts_df, alleles, *, max_rank=5.0, scope="per-allele", ...)` | Streams per-allele screen predictor Parquet files to construct a multi-model adaptive union screen protecting mutants and unscreened MHC classes. |
| `materialize_sample_table(archive_dir, *, alleles=None, output_path=None, gene_ids=None, context_sources=None, only_mutants=False, ...)` | Streams requested per-allele ZSTD Parquet tables (`pmhc/<pred>/<SAFE_ALLELE>.parquet`, backward-compatible with v1 flat files) into one flat sample table without an unfiltered `contexts x all_alleles` cross-join. |
| `resolve_predictor_capability(name_or_predictor)` / `resolve_execution_backend(backend="auto")` / `should_use_local_fast_path(...)` / `safe_allele_filename(allele)` | Resolves declarative predictor flanking/length/species/license envelopes (delegating to `mhctools.metadata.predictor_metadata`), execution backends, small-job local fast-path decisions, and clean per-allele filenames. |
| `parse_storage_target(target, ...)` / `is_cloud_storage_uri(target)` / `dispatch_runplz_dag(...)` / `inspect_proteome_status(archive_uri, *, reattach=False, ...)` / `format_proteome_status(status)` | Parses local and cloud/shared URIs (`s3://`, `r2://`, `gs://`, `b2://`, `shared://`, `modal://`), runs the 4-stage concurrent `runplz` DAG with retries and `runplz.storage` volumes/outputs, and inspects or reattaches detached cloud archives. |
| `estimate_proteome_cost_and_schedule(...)` / `format_schedule_table(estimate)` / `calibrate_estimate_from_pilot(...)` / `format_pilot_report(report)` / `build_runplz_workload(...)` | Two-layer pre-flight wall-time, compute USD, ZSTD storage GiB, and transfer USD estimator combining calibrated per-predictor priors with `runplz.prices`, `runplz.performance.Workload`, and `runplz.planning.plan_call()`, plus `--pilot` 1-shard calibration rescaling. |
| `ProteomeProgressTracker` / `render_proteome_dashboard(progress)` / `load_proteome_progress(archive_dir)` / `load_proteome_ledger(archive_dir)` / `load_proteome_run_spec(path)` / `predict_proteome_from_spec(path, **overrides)` | Persists live `progress.json`, append-only `progress.jsonl` shard receipt ledgers, self-contained `dashboard.html` (plus `runplz.dashboard.render()` timelines), and replays any prior run from `plan.json`, `manifest.json`, or YAML. |
| `ProteomeArchive`, `ProteomeCorpus`, `ProteomeExecutionPlan`, `ProteomeStorageTarget`, `PredictorCapability`, `AllelePanelResolution`, `AlleleCompatibilityReport`, `MODEL_PRESETS`, `RANKING_PRESETS`, `GLOBAL100_CLASS1_ALLELES`, `IEDB27_CLASS2_ALLELES` | Public archive handle, dataclasses, population allele catalogs, and multi-model / ranking presets. |

## External reports (`LENS`, `pVACseq`, `Exacto`)

| Function / Class | Returns |
|------------------|---------|
| `fragments_from_isovar(source, *, kinds=None, allow_partial=True, allow_ambiguous=True, sample_name=None, source_label=None, gene_expression=None, transcript_expression=None)` | `list[ProteinFragment]` from an `isovar.RNACandidateSet`, serialized `RNACandidateSet` JSON/JSON.gz, or live Isovar result across all 6 families (`variant`, `ncorf`, `sv`, `fusion`, `viral`, `antigen_isoform`) |
| `fragments_from_fusions(source, *, format=None, sample_name=None, min_supporting_reads=None, padding_around_junction=None, include_frameshifts=True, include_out_of_frame=True, min_confidence=None, gene_expression=None)` | `list[ProteinFragment]` from Arriba, STAR-Fusion, generic/pVACfuse/INTEGRATE fusion tables, or Isovar fusion JSON with junction-spanning `target_intervals` |
| `junction_interval(position, sequence_length, *, split_codon=False, novel_downstream=False)` | Zero-based pair for a clean boundary, split codon or altered tail |
| `target_window(sequence_length, target_intervals, padding)` | Source start, exclusive end and rebased intervals |
| `ProteinFragment.window_around_targets(padding)` | [Cropped fragment](fragments.md#read-and-crop-fusion-translations) with aligned comparators, or `None` for an empty window |
| `detect_fusion_format(source)` | `"arriba"`, `"star_fusion"`, `"generic"`, or `"isovar"` |
| `parse_junction_protein(raw_sequence, *, junction_index=None, split_codon=False, is_frameshift=False)` | `(sequence, target_intervals, junction_pos)` handling `|` delimiters, mixed-case split codons, and stop-codon clipping |
| `reconstruct_isovar_fragments(*, sample_name, source="isovar", ...)` | Runs `isovar.reconstruct_candidates(...)` and returns unified `ProteinFragment`s across any combination of RNA target families |
| `fragment_from_rna_candidate(candidate, ...)` | Converts one `isovar.RNACandidate` into a `ProteinFragment` |
| `load_external_source(path, *, format=None, sample_name=None, tag=None, melt_algorithms=False, binding_metrics=None, sequence_mode="peptide")` | `ExternalSource` (`format`, `fragments`, normalized long-form `predictions` or `None`, `source_label`) |
| `evaluate_external_source(source, predictor=None, *, policy="keep", use_flanks=True)` | Long-form `TopiaryResult` under `"keep"`, `"augment"`, or `"rescore"` on the exact reported peptide universe |
| `fragments_from_lens(source, *, tag=None, sample_name=None, binding_metrics=None, sequence_mode="peptide")` | `list[ProteinFragment]` deduplicated across alleles with honest LENS RNA/expression provenance |
| `fragments_from_pvacseq(source, *, tag=None, sample_name=None)` | `list[ProteinFragment]` carrying reported peptides, `wt_peptide`, `target_intervals`, and DNA/RNA provenance |
| `detect_external_source_format(path)` | `"lens"`, `"pvacseq"`, `"exacto"`, or `"topiary"` |
| `read_lens(path, tag=None, *, form="wide", binding_metrics=None)` | `TopiaryResult` (`"wide"` default, or `"long"` to match `read_pvacseq()`) |
