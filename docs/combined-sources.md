# Combine source tables and re-score on demand

`combine_sources` puts candidates reported by several pipelines into one table,
keeping each source's original values and labels, and `rank_candidates` filters
and ranks them with the ordinary [ranking DSL](ranking.md). Neither runs a
prediction model: raw reads, protein reconstruction and fresh predictions are
separate, explicit steps.

```python
from topiary import (
    combine_sources, read_lens, read_pvacseq, melt_pvacseq_algorithms,
    rank_candidates,
)

combined = combine_sources({
    "lens": read_lens("lens.tsv"),
    "pvacseq": melt_pvacseq_algorithms(read_pvacseq("all_epitopes.tsv")),
}, sample_name="patient-01")
ranked = rank_candidates(
    combined, "affinity['netmhcpan'].value", ascending=True,
    duplicates="best",
)
per_source = rank_candidates(
    combined, "affinity['netmhcpan'].value", ascending=True,
    duplicates="best", strata=["source_label", "candidate_mhc_class"],
)
combined.to_tsv("all-evidence.tsv")
ranked.to_csv("ranked-candidates.tsv", sep="\t", index=False)
```

Inputs may be `TopiaryResult` objects or normalized DataFrames. Existing readers
normalize LENS and pVACseq, [native Exacto tables](exacto.md) use `read_exacto`,
and already normalized ORF/RNA DataFrames are accepted as they are. An
aggregated report contributes only the candidates it actually reports.

A single input needs no model name, version or per-row source metadata. For
example, this table can be ranked directly after combination:

```python
import pandas as pd
from topiary import combine_sources, rank_candidates

simple = combine_sources({"input": pd.DataFrame({
    "peptide": ["SIINFEKL"], "allele": ["HLA-A*02:01"],
    "kind": ["pMHC_affinity"], "value": [50.0],
})}, sample_name="patient-01")
ranked = rank_candidates(simple, "affinity.value", ascending=True)
```

Unknown predictor names and versions remain unknown. The ordinary expression
`affinity.value` continues to work; adding provenance does not require a
version-qualified expression for this simple case.

## Named selection policies

A `SelectionPolicy` saves one named, reusable configuration: filter, score
expression, model/version selections, ranking direction, duplicate policy, and
strata. Policies carry no implicit biological recipe; changing a policy requires
a new name. (The published `builtin:openvax-v1` bundle lives in Vaxrank; Topiary
evaluates its policy subtree rather than duplicating it.)

```python
from topiary import (
    SelectionPolicy, read_selection_policy, write_selection_policy,
    evaluate_selection_policy, select_policy_representatives, read_tsv,
)

# Illustrative settings, not a calibrated biological model.
policy = SelectionPolicy(
    name="example-v1", score_by="1 / affinity.value",
    filter_by="n_rna_alt >= 5", duplicates="best",
)
write_selection_policy(policy, "example-v1.json")  # refuses to overwrite
combined.to_tsv("all-evidence.tsv")
ranked = select_policy_representatives(
    evaluate_selection_policy(combined, policy),
)
ranked.to_tsv("ranked.tsv")

replayed = select_policy_representatives(
    evaluate_selection_policy(
        read_tsv("all-evidence.tsv"), read_selection_policy("example-v1.json"),
    ),
)
```

Key invariants:

- **Immutable & content-addressed**: `to_dict()` / `from_dict()` serialize
  complete, schema-versioned mappings with all defaults explicit; `sha256`
  digests the canonical definition including `name`.
- **Separate execution & provenance metadata**: runtime versions and input facts
  live in `ranked.extra['selection_policy']['execution']`; optional authoring
  history (`provenance=`, e.g. base digests and config hashes) is stored outside
  the digest.
- **No implicit prediction or defaults**: `evaluate_selection_policy` (followed
  by `select_policy_representatives`) and `rank_candidates` are the canonical
  entry points. Unknown filter results exclude groups; missing scores remain unranked;
  zeros remain zero. For input-dependent defaults, call
  `resolve_default_methods` / `resolve_default_versions` yourself before
  saving; source-local selections require separate policies or
  `source_contexts=`.
- **Exact round-trip**: CSV/TSV exports preserve definitions, digests, execution
  records, and binary-exact floats in long and wide form. Keep the full evidence
  table (not just the filtered ranking) and recorded Topiary version for exact
  replay.
- **Explicit processing/half-life terms**: `peptide_view(proteasome_cleavage.score)`
  and `peptide_view(serum_half_life.value)` can be named explicitly without
  altering defaults or enabling predictors.

### Composed consumer configuration

Consumers such as Vaxrank own YAML file merging and vaccine-window/construct
settings; Topiary's boundary is the **already-composed policy subtree**:

```python
from topiary import resolve_selection_policy

# `merged` comes from the consumer's config loader, after all overrides.
policy = resolve_selection_policy(merged["selection_policy"])
saved_settings = {
    "selection_policy": policy.to_dict(),
    "selection_policy_sha256": policy.sha256,
    "selection_policy_provenance": config_provenance,
    "vaccine_settings": effective_vaccine_settings,
}
# Reload complete definitions strictly; never apply newer authoring defaults.
policy = SelectionPolicy.from_dict(saved_settings["selection_policy"])
```

`resolve_selection_policy` requires `name` and `score_by` and fills omitted
optional settings only after override merging (`filter_by: null` clears an
inherited filter; replacing `filter_by` replaces rather than ANDing; model
selections are mappings and version selections are `{kind, method, version}`
lists replaced as a whole).

For workflows that need every occurrence retained before representative collapse
or window construction, use `evaluate_selection_policy`:

```python
from topiary import (
    SelectionPolicy, evaluate_selection_policy, replay_selection_policy,
    select_policy_representatives, read_tsv,
)

policy = SelectionPolicy(
    "example-baseline", "(affinity.value < 5000) * affinity.value.logistic_normalized(350, 150)",
    score_fill=0.0, min_score=1e-5, duplicates="best",
)
evaluated = evaluate_selection_policy(combined, policy)
occurrences = evaluated.occurrences  # includes excluded and unscorable alternatives
eligible = evaluated.selected      # no candidate collapse
representatives = select_policy_representatives(evaluated)
evaluated.evidence.to_tsv("complete-evaluation.tsv")
replayed = replay_selection_policy(read_tsv("complete-evaluation.tsv"))
```

- **Gates & fill**: `raw_score` preserves missingness even when `score_fill=0`
  sets an effective zero, and `min_score` is an inclusive post-score gate.
  Pre-filtered groups are never scored or restored by filling; without
  `min_score`, missing scores stay eligible but unranked.
- **Occurrence identity & links**: pass `group_keys` (e.g.
  `["prediction_id", "peptide", "peptide_offset", "allele"]`) and per-occurrence
  `alleles` (mapping or callback, materialized once as concrete declarations)
  for direct consumer frames. `supporting_rows` and `evidence_rows` index into
  `evaluated.evidence.long_df` without duplicating RNA counts; retain that full
  long-form table when saving.
- **Per-source defaults**: pass `source_contexts={label: {...}}` (naming every
  source label) to override `default_methods`, `default_versions`,
  `kind_support`, or `alleles` per source. Policy definitions, digests, and
  runtime contexts are stored in `extra["policy_evaluation"]` and reused by
  `replay_selection_policy` without invoking predictors.
- **Representatives**: `select_policy_representatives` picks one actual eligible
  occurrence (never summing support), records all alternative occurrence IDs
  (including excluded ones) and runtime keys in evidence metadata, and sorts
  missing values last with stable input-order tiebreaks. Pass explicit
  `candidate_keys` and `strata` when combined-source columns are absent.

### Named criteria and audit decisions

`SelectionCriterion` defines named eligibility predicates or numeric score terms
referenced explicitly as `criterion("name")`:

```python
from topiary import SelectionCriterion, RankingTerm

binding = SelectionCriterion("binding", "affinity.value < 500", "eligibility")
processing = SelectionCriterion(
    "processing", "peptide_view(proteasome_cleavage.score)", "score",
)
policy = SelectionPolicy(
    "example-processing", 'criterion("processing")',
    filter_by='criterion("binding")', criteria=(binding, processing),
    ranking_by=(RankingTerm("n_rna_alt", ascending=False),),
    unknown="exclude", duplicates="best",
)
evaluated = evaluate_selection_policy(combined, policy)
audit = evaluated.audit
```

Eligibility criteria compose with `&`, `|`, `~`; score terms compose with
arithmetic; `ranking_by` adds ordered tiebreak expressions after the primary
score. Bare column names stay columns (`binding` vs `criterion("binding")`), and
unknown/cyclic references, duplicate names, wrong roles, or non-boolean
eligibility results raise. Optional `applies_to` marks false rows
`not_applicable` (leaving the referenced value unknown rather than failed).

Audit rows record occurrence identity, raw row links, criterion name/role,
value, status, and reason:

| Status | Meaning |
| --- | --- |
| `pass` / `fail` | An applicable predicate evaluated true / false |
| `unknown` | Missing column/input, missing/ambiguous/conflicting model evidence, unknown applicability, or an out-of-domain calculation |
| `value` | An observed numeric term, including zero |
| `not_applicable` | The applicability predicate was observed false |
| `not_evaluated` | Unreferenced, or scoring skipped after a pre-filter |

Named predicates use three-valued boolean logic: `unknown` (`"exclude"`,
`"include"`, or `"error"`) controls the eligibility decision while audit values
stay unknown; policies without criteria keep historical DSL behavior. Schema 2
persists criteria, expansions, `ranking_by`, fill/gate settings, and `unknown`
handling in the policy digest while keeping schema-1 digests unchanged. Export
`evaluated.evidence` to preserve rejected alternatives for replay.

### Coverage and policy comparisons

Inspect assessment coverage and compare policies directly on retained
evaluations (independent of `score_fill`, `unknown`, or rejection):

```python
from topiary import policy_coverage, summarize_policy_coverage, compare_policy_evaluations

coverage = policy_coverage(evaluated)
summary = summarize_policy_coverage(coverage)
reasons = summarize_policy_coverage(coverage, by=["level", "criterion", "reason"])
comparison = compare_policy_evaluations(evaluated, another_evaluation)
shared = comparison.df.query("assessment_set == 'both'")
coverage.to_tsv("coverage.tsv")
comparison.to_tsv("policy-comparison.tsv")
```

- **Assessment states**: `policy_coverage` emits one score row and each named
  criterion per occurrence. `pass`, `fail`, and numeric `value` (including
  measured `0`) are assessed; `unknown` and `score_fill` values remain missing
  at raw level; `not_applicable` and `not_evaluated` stay distinct.
- **Denominator & keys**: defaults to evaluated groups; pass `universe` (a
  DataFrame of unique identity keys covering every evaluated group) to retain
  unevaluated expected inputs. Explicit `keys` must uniquely identify
  occurrences without merging distinct flanks, offsets, samples, or sources.
- **Model availability (`prediction_requests`)**: pass one row per expected
  occurrence/model/field assessment (identity keys + canonical `kind`,
  `prediction_method_name`, `predictor_version`, numeric `field`, plus
  `allele_set` for joint-genotype evidence, and optional diagnostic `status` /
  `reason` / `detail`). Null versions match only unstated versions; diagnostics
  never override observed rows, and model records report availability rather
  than expression lineage.
- **Summary counts**: `summarize_policy_coverage` separates requested
  assessments, unique occurrences, unique candidates, and referenced raw rows
  (`n_observed_prediction_rows` counts finite raw fields even when conflicts
  yield `unknown`). `assessed_fraction` uses **all assessments** (including
  inapplicable/unevaluated) as its denominator.
- **Policy comparison**: `compare_policy_evaluations` partitions occurrences
  into `assessment_set` (`both`, `left_only`, `right_only`, `neither`),
  requiring a finite raw score and no unknown referenced criterion.
  `raw_score_delta` (right minus left) is computed only on `both` without
  rescaling.
- **Persistence**: reports store definitions, digests, contexts, provenance, and
  explicit reporting inputs in `extra["policy_coverage"]` /
  `extra["policy_comparison"]`; save `evaluated.evidence` alongside them to
  replay and regenerate coverage offline.

## Identities and source evidence

| Column | Meaning |
| --- | --- |
| `source_label`, `source_row` | Source label and zero-based row in its normalized long table |
| `source_observation_id` | One source's sequence/context/annotation observation; differing abundance stays distinct |
| `candidate_id` | Same sample, peptide and canonical HLA allele across sources |
| `candidate_sample`, `candidate_allele` | Resolved identity, without replacing original sample/allele cells |
| `protein_sequence_id` | Exact full amino-acid sequence explicitly supplied in `protein_sequence` |
| `source_prediction_kind`, `source_prediction_method`, `source_predictor_version`, `source_prediction_run_name` | Original prediction identity, including for sparse wide-file round trips |
| `source_prediction_mhc_dependence` | Original allele-free, per-allele or joint-genotype scope |

- Rows without sample identity require `sample_name=`; existing sample labels
  are preserved, and original source metadata lives under
  `extra['combined_sources']`.
- Observations are never silently summed, averaged, or deduplicated. The DSL
  groups combined frames by source observation, peptide, and allele (preserving
  sample/genotype context); contradictory predictions within one
  source/observation/model/version slot require distinct `source_label` or
  `prediction_run_name` values. Incompatible allele scopes must be filtered
  before scoring together.
- `rank_candidates` picks one representative observation per candidate per
  stratum (MHC classes separate by default). `duplicates="error"` (default)
  requires scores and missingness to agree; `"best"` / `"worst"` choose one
  observation while recording all contributing observations in
  `candidate_observations`. Missing scores get `ranking_status="missing_score"`
  and no rank.
- Combining tables does not calibrate incompatible scores, establish tumor
  specificity, or equate RNA units across pipelines (e.g.
  [LENS](https://pmc.ncbi.nlm.nih.gov/articles/PMC10246587/) mixes transcript
  TPM, fusion FPM, splice expression, and viral read counts;
  [pVACseq](https://pvactools.readthedocs.io/en/stable/pvacseq/output_files.html)
  separates transcript expression from tumor RNA depth/VAF and per-algorithm
  scores).

## Isovar hypotheses for comparison

`read_isovar_hypotheses` loads `isovar.protein_hypotheses.v2` JSON or
JSON.gz exports (or `export_protein_hypotheses` dicts) without importing Isovar.
Use JSON rather than the companion TSV, which omits evidence sets and full
provenance. For unified target-ORF prediction across all 6 Isovar candidate
families (via `isovar.RNACandidateSet`), use `fragments_from_isovar`.

```python
from topiary import read_isovar_hypotheses, combine_sources, rank_candidates

hypotheses = read_isovar_hypotheses("tumor-1.hypotheses.json")
combined = combine_sources({"reported": reported_candidates, "isovar": hypotheses})
alternatives = combined.filter_by("isovar_rank > 1")
ranked = rank_candidates(combined, "affinity.value", ascending=True)
```

- **Comparison-only rows**: each row is one translation (including synonymous
  nucleotide sequences, lower-ranked alternatives, or protein-only hypotheses)
  with no generated peptides, alleles, scores, or `candidate_id`. Adding them
  leaves reported candidates and rankings unchanged; `isovar_rank`,
  `representative`, `passes_all_filters`, `protein_hypotheses_complete`, and
  `protein_sequence_limit` stay visible for comparison without establishing
  eligibility or tumor specificity.
- **Full vs partial sequences**: `protein_hypothesis_sequence` may be a partial
  window; `protein_sequence` is populated only for full start-to-stop
  translations (the only rows entering `protein_evidence_view`). The upstream ID
  is kept as `isovar_protein_sequence_id`, separate from combined-table
  `protein_sequence_id`.
- **Preserved metadata & literals**: the full export stays in
  `hypotheses.extra['isovar_hypotheses']` (and under
  `combined.extra['combined_sources']['isovar']['extra']['isovar_hypotheses']`),
  round-tripping through Topiary CSV/TSV with literal strings like `"001"` and
  `"NA"` preserved.
- **Read & label counts**: `protein_reads` / `translation_reads` and optional
  `*_umis` / `*_cells` carry separate `*_umis_complete` / `*_cells_complete`
  flags (`None` = unassessed, `False` = incomplete, `True` = complete) plus
  `*_unlabeled_reads` / `*_unknown_library_reads`. Detailed `label_statuses`
  stay in metadata.

Filter to complete UMI measurements with
`combined.filter_by("protein_umis_complete & protein_umis >= 2")`, or union
shared read support explicitly with Isovar 1.37+:

```python
from isovar import union_rna_support
from topiary import normalize_isovar_rna_support

export = hypotheses.extra["isovar_hypotheses"]
keys = hypotheses.df.loc[hypotheses.df.isovar_rank <= 2, "protein_evidence_set_id"]
support = union_rna_support([
    normalize_isovar_rna_support(export["evidence_sets"][key]) for key in keys])
```

`normalize_isovar_rna_support` translates legacy `segments`/`segment_ids` into
`reads`/`read_ids` and validates counts without mutating the export. Unions
deduplicate shared reads across synonymous translations, refuse incompatible
evidence scopes, and do not union UMI/cell counts (label identities are absent).

### Patient-background pairs

`read_isovar_patient_background_pairs` loads
`isovar.patient_background_pairs.v1` JSON/JSON.gz or dicts without importing
Isovar:

```python
from topiary import read_isovar_hypotheses, read_isovar_patient_background_pairs

hypotheses = read_isovar_hypotheses("tumor-1.hypotheses.json.gz")
pairs = read_isovar_patient_background_pairs("tumor-1.patient-background.json.gz")
comparison = pairs.df.merge(
    hypotheses.df,
    on=["event_id", "hypothesis_id", "translation_id"],
    suffixes=("_pair", "_hypothesis"),
    validate="many_to_one",
)
```

- Each row pairs a mutant bounded coding window (`nucleotide_sequence`,
  `protein_hypothesis_sequence`) with its separately constructed baseline
  (`patient_background_nucleotide_sequence`, `patient_background_sequence`);
  lengths may differ and no generic `protein_sequence`, candidate, peptide, or
  ranking policy is inferred.
- `pair_state` is `paired`, `zero_length_baseline` (`""`, distinct from null),
  or `unavailable` (null with `pair_reason`). `patient_background_protein_comparison`
  reports `identical`, `amino_acid_divergent`, or `unavailable` on the bounded
  strings only (not whole-protein identity or normal-tissue safety).
- `patient_background_construction` records cDNA somatic reversion;
  `patient_background_observation="computed_only"` is counterfactual, while
  `reference_allele_rna_span` records spanning RNA with phase tier in
  `patient_background_reference_allele_phase`.
- Overlapping mutant/reference support counts are non-additive; edit lists
  (`removed_edits`, `retained_edits`), phased variant IDs, and the full export
  remain in `pairs.extra['isovar_patient_background_pairs']`.

## Full ORFs and RNA-only tables

```python
import pandas as pd
from topiary import protein_evidence_view

orf_table = pd.DataFrame({
    "event_id": ["GRCh38:event-123", "GRCh38:event-123"],
    "protein_sequence": ["MAAASIINFEKL", "MQQQSIINFEKL"],
    "transcript_expression": [11.0, 22.0],
    "expression_unit": ["TPM", "TPM"],
})
combined_orfs = combine_sources({"exacto_normalized": orf_table}, sample_name="patient-01")
proteins = protein_evidence_view(combined_orfs)
```

No peptide, HLA, or prediction columns are required. `protein_evidence_view`
groups equal full `protein_sequence` values within a shared sample and
explicitly harmonized `event_id` while keeping alternative ORFs and per-tool RNA
observations separate (local `pep_context`/`sequence` is never promoted to a
full ORF, and equal proteins do not imply equal nucleotide ORFs).

To join another source's RNA measurement onto a reconciled ORF, use
`reconcile_evidence` and `join_annotations` (which refuses ambiguous keys):

```python
from topiary import join_annotations, reconcile_evidence

combined = reconcile_evidence(combined)
# Require an explicit ORF match; equal proteins alone are insufficient.
keys = ["candidate_sample", "orf_hypothesis_id"]
rna = combined.df.loc[
    combined.df.source_label.eq("exacto_normalized"),
    [*keys, "transcript_expression"],
]
enriched = join_annotations(
    combined, rna, on=keys, prefix="exacto",
    provenance={"source": "exacto_normalized", "unit": "TPM",
                "policy": "same sample and reconciled ORF; retain transcript-level unit"},
)
ranked = rank_candidates(
    enriched, "exacto_transcript_expression / affinity['netmhcpan'].value",
    duplicates="best",
)
```

## Reconcile ORFs and RNA observations (5.87.0+)

`reconcile_evidence(combined)` adds stable biological entity links without
choosing a caller or altering the candidate set. `evidence_views(combined)`
returns DataFrames for `events`, `orfs`, `proteins`, `occurrences`,
`candidates`, `rna_observations`, `links`, and `candidate_occurrences` (pass
`source_labels=["lens"]` for a source-stratified view).

| Input assertion | Identity rule |
| --- | --- |
| `event_id` or list-valued `event_ids` | Same sample, explicit `reference_name` and normalized event name; absent reference remains source-local |
| `orf_id` | Caller-local ID; contradictory descriptors raise, absent descriptors can be supplied by another row with the same local ID |
| `coding_sequence` and `transcript_path`, or `transcript_id` plus `orf_start`/`orf_end` | Cross-caller ORF agreement requires the same sample, reference and all supplied descriptors |
| `reading_frame`, `orf_completeness`, start/stop flags, `linked_variants` | Retained in ORF identity; differing assertions remain alternative hypotheses |
| `protein_sequence` | Exact full product, separate from nucleotide ORF identity |
| `protein_hypothesis_sequence` | May be partial; never promoted to a full protein |
| `peptide_start`/`peptide_end` | Zero-based half-open occurrence in the supplied protein; validated against its sequence |
| Missing peptide coordinates | Source-local occurrence; no guessed equivalence from a shared peptide |

ORF bounds are zero-based half-open, and `transcript_path` is an ordered JSON
path in the caller's reference convention (following
[NCBI's feature model](https://www.ncbi.nlm.nih.gov/genbank/genomes_gff/));
Topiary never lifts over assemblies or infers paths from gene names.
`rank_candidates` retains the selected row's `orf_hypothesis_id` and
`peptide_occurrence_id`, while `candidate_observations`, `links`, and
`candidate_occurrences` (with `reported_candidate`) preserve alternative support
without transferring scores, expression, or eligibility.

Structured RNA observations can be supplied in `rna_observations`:

```python
measurement = {
    "sample_name": "patient-01", "entity_type": "transcript",
    "entity_id": "ENST-example", "quantity": "count", "unit": "reads",
    "value": 2, "library_id": "rna-library-1", "read_set_id": "alignment-1",
    "evidence_unit_ids": ["read-a", "read-b"], "method": "caller", "version": "1",
}
```

`normalize_rna_observation` validates this schema (`entity_type` in `gene`,
`transcript`, `orf`, `variant`; TPM uses `quantity="abundance"`, `unit="TPM"`,
no evidence-unit list). `union_rna_observations([...])` deduplicates shared
read/fragment/UMI/cell IDs within one sample, library, read-set namespace,
entity, and unit; missing membership, mismatched namespaces, and TPM quantities
raise. Empty membership is measured `0`; absent membership is unknown; scalar
columns remain untouched. All identity columns and metadata survive Topiary
CSV/TSV round-trips so reconciliation can be repeated after reload.

## Predict exact peptide occurrences

`predict_peptide_occurrences` and
`TopiaryPredictor.predict_from_peptide_occurrences` score a pre-selected peptide
universe without protein scanning. Supply one row per
`(prediction_id, peptide, peptide_offset)` within each sample (`sample_name` or
`candidate_sample`); distinct occurrences of the same peptide stay separate.

```python
import pandas as pd
from topiary import (
    TopiaryPredictor, TopiaryResult, SelectionPolicy, evaluate_selection_policy,
)

# model is an explicitly configured mhctools predictor with patient alleles.
occurrences = pd.DataFrame([
    dict(prediction_id="gene-a:12", peptide="SIINFEKL", peptide_offset=12,
         source_sequence="M" * 12 + "SIINFEKL" + "GGG", gene="gene-a"),
    dict(prediction_id="gene-b:20", peptide="SIINFEKL", peptide_offset=20,
         source_sequence="T" * 20 + "SIINFEKL" + "CCC", gene="gene-b"),
])
predictor = TopiaryPredictor(models=model)
predictions = predictor.predict_from_peptide_occurrences(occurrences)
evaluation = evaluate_selection_policy(
    TopiaryResult(predictions), SelectionPolicy("binding", "1 / affinity.value"),
    group_keys=["prediction_id", "peptide", "peptide_offset", "allele"],
    kind_support=predictor.kind_support,
)
evaluation.evidence.to_tsv("occurrence-evidence.tsv")
```

When multiple consumer stages share a configured predictor, serialize its model
inventory with `describe_prediction_models`:

```python
from topiary import describe_prediction_models

models = describe_prediction_models(predictor)
effective_summary = {
    "candidate": {
        "models": models,
        "selection_policy": evaluation.policy.to_dict(),
    },
    "junction": {
        "models": models,
        "endpoint_policy": {
            "endpoint": "pMHC_affinity.percentile_rank",
            "fallback": None,
        },
    },
}
```

Key behavior:

- **Batching & coverage**: identical `(sample, flank, genotype)` inference
  inputs are batched and scored once, then linked back to each occurrence with
  annotations copied (never summed). `prediction_mhc_dependence` and haplotype
  `allele_set` are validated; missing coverage or ambiguous outputs raise.
- **Flank geometry**: flank-dependent models require `n_flank` / `c_flank` or
  nonempty `source_sequence` + local `peptide_offset` (also exposed via
  `peptide_occurrence_flanks`). `""` means a known terminus and conflicts with
  residues in `source_sequence`; `None`/`NaN` is unknown. Pass
  `use_flanks=False` for peptide-only inference while keeping occurrence context
  validated; `prediction_flanks_supplied` records whether flanks were sent.
  Never overwrite historical flank metadata with source-derived flanks.
- **WT comparators & cache misses**: `predict_wt=True` scores `wt_peptide` using
  its own `wt_n_flank`/`wt_c_flank` or `wt_source_sequence`/`wt_peptide_offset`
  (never borrowing primary flanks; absent comparators keep missing scores).
  `only_novel_epitopes` does not alter an occurrence table; `cache_miss_handler`
  / `on_miss` preserves the partial-batch contract with occurrence IDs.
- **Live models only**: inputs carry context/annotations rather than historical
  measurements; sparse historical tables use `HistoricalPredictor` below.

## Reuse reported historical predictions

`HistoricalPredictor` is a read-only replay source for sparse LENS, pVACseq, or
Topiary tables. It preserves aggregate method names (e.g. `pvacseq`), unknown
versions, comparators, and metadata without inferring installed software
versions or filling unreported pairs.

```python
from topiary import HistoricalPredictor, combine_sources, rescore_candidates

history = HistoricalPredictor.from_pvacseq("report.tsv", missing="omit")
# from_lens("report.tsv") and from_table("topiary.tsv") are also available.
combined = combine_sources({"reported": history.to_result()}, sample_name="patient")
replayed = rescore_candidates(combined, history, prefix="reported")
history.to_tsv("historical.tsv.gz")
restored = HistoricalPredictor.from_table("historical.tsv.gz", missing="omit")
```

- **Identity & conflicts**: file imports get a SHA-256 `historical_source_id`
  (in-memory sources get an opaque ID unless `source_id=` is passed; saved IDs
  cannot be relabeled). Exact duplicates collapse, differing observations stay
  distinct, and contradictory measurements raise — inspect with
  `historical_prediction_key_columns(frame)` and
  `conflicting_historical_predictions(frame)`.
- **Direct lookup**: `history.lookup_occurrences(queries)` returns matched
  original rows plus `historical_query_index`, matching all recorded occurrence
  IDs, genotype scope, flanks (exact by default; `use_flanks=False` selects
  peptide-only rows), and extra query annotations. `missing="raise"` (default)
  refuses unmatched occurrences; `missing="omit"` leaves them missing.
  `predict_peptides_dataframe(peptides)` returns all reported contexts;
  `to_dataframe(selected=True)` exports the `alleles` / `default_peptide_lengths`
  selection while `to_result()` and writers preserve the full backing table.
- **Rescoring boundary**: pair historical tables with `lookup_occurrences`,
  `rescore_candidates`, or `to_result` (use separate instances/prefixes when a
  source mixes model versions or units; unknown method names cannot become named
  rescoring features). `TopiaryPredictor` and `predict_peptide_occurrences`
  reject `HistoricalPredictor`.

## Add prediction features on demand

```python
from mhctools import MHCflurry
from topiary import rescore_candidates

model = MHCflurry(
    alleles=["HLA-A*02:01"], presentation_allele_mode="per_allele",
)
enriched = rescore_candidates(
    combined, model, prefix="fresh",
    select="candidate_allele == 'HLA-A*02:01'",
    use_flanks=False,  # explicitly request peptide-only predictions
)
original_policy = rank_candidates(
    enriched, "affinity['netmhcpan'].value", ascending=True, duplicates="best",
)
new_policy = rank_candidates(
    enriched, "fresh__mhcflurry__pMHC_presentation__score", duplicates="best",
)
```

`rescore_candidates` appends prefixed feature columns (e.g.
`fresh__mhcflurry__pMHC_affinity__value`) without altering original scores,
comparators, or ranking policy, and records producer provenance in
`extra['candidate_rescoring']`. Internally it reuses
`predict_peptide_occurrences`: current flanks are derived from
`source_sequence` + `peptide_offset` when present (leaving historical
`n_flank`/`c_flank` untouched), or forwarded when supplied (requiring both
flanks or `use_flanks=False` for flank-dependent models). Haplotype models
require a matching `allele_set`; ORF-only rows stay unscored; every declared
allele-dependent kind must cover the selected candidates (allele-free processing
never substitutes for missing affinity/presentation).

### Save and reload flanking context

An empty `n_flank` / `c_flank` (`""`) means a known protein terminus, while
missing (`None`/`NaN`) means unknown context. Use Topiary's `to_tsv`/`to_csv`
and `read_tsv`/`read_csv` together to preserve this distinction in long and wide
tables:

- `#topiary_flank_encoding=escaped-v1` and `#topiary_text_encoding`: write
  missing values as `<NA>`, keep known-empty strings blank, preserve literal
  `"NA"`, and backslash-escape literal `<NA>` or leading backslashes.
- `#topiary_json_encoding`: writes dict/list columns (such as
  `measurement_context`) as one JSON document per cell with `<NA>` for missing
  (`json-v1` for homogeneous structured columns; `json-v2` when mixed with
  scalars, nullable ints/bools, or typed object scalars so types like `[[7, 8]]`
  vs `"[[7, 8]]"` survive reload). Tuples deserialize as lists, non-string keys
  as strings, and unserializable values raise `TypeError` before opening the
  file. Ordinary numeric measurement columns keep normal numeric inference.
- Legacy files without these headers cannot distinguish empty termini from
  unknown context (and plain `pandas.read_csv` does not decode the format);
  recover termini from the original source rather than filling all missing
  flanks with `""`.

## Vaxrank

Pass the full enriched frame to Vaxrank's
`attach_per_allele_scores(..., topiary_df=...)` so annotation features are
preserved. Map `source_observation_id` to `prediction_id` in a separate consumer
view (keeping original IDs in the combined evidence), and select representative
candidates explicitly before construct generation so repeated discovery does not
multiply vaccine targets.
