# Cached predictions

Running an MHC predictor twice on the same peptide is wasted work.
`CachedPredictor` serves predictions from a pre-computed table — an
external predictor's output, a previous topiary run, or shards from
parallel jobs — and plugs into `TopiaryPredictor(models=…)` the same
way a live predictor does.

Use it to iterate on filters, ranking and the DSL without re-running a slow
predictor; to pin scores for reproducibility in a paper or benchmark; to predict
per allele or per sample in parallel jobs, persist each shard and merge them
later; or to ingest predictions from a tool topiary does not run itself.

## Basic usage

Load a cache and pass it as the model:

```python
from topiary import CachedPredictor, TopiaryPredictor

cache = CachedPredictor.from_topiary_output("run.parquet")
predictor = TopiaryPredictor(models=cache)
df = predictor.predict_from_variants(variants)
```

The cache answers `predict_proteins_dataframe` and
`predict_peptides_dataframe` calls from the table, so every
`predict_from_*` method on `TopiaryPredictor` works unchanged.

For whole-peptide half-life tables, use `predict_from_named_peptides` (or
`predict_peptide_occurrences`) to replay the complete peptides originally
scored. Known allele-independent kinds retain `mhc_dependence="none"` without
a live fallback; caching a measurement does not make it allele-specific. A
fallback's explicit kind metadata takes precedence. Measurement contexts
survive loading, queries and saving. Rows sharing a cache key must agree on
those semantics as well as their numerical measurements; contradictory contexts
are rejected.

When predictions carry an `mhctools.PeptideInput` (`peptide_input` column),
the cache keys on its canonical `peptide_inference_identity`
(`PeptideInput.inference_identity_sha256` — sequence, N-/C-terminal chemistry,
attachments, and `PeptideContext`, excluding source occurrence coordinates).
Chemically distinct forms (such as free versus acetylated termini, attachments,
or different assay matrices) stay separate in prediction, cache lookup, wide
tables, and round-trip serialization, while tumor-source protein-scan contexts
(`n_flank` / `c_flank`) and administered chemical forms never substitute for
each other. Plain sequence strings retain backwards compatibility with legacy
caches and natural unmodified peptides; missing or unsupported contexts stay
missing (`None` / `NaN`) rather than being coerced to an unfavourable score.

`save()` writes structured contexts using Topiary's typed CSV/TSV codec,
including metadata comments, or Parquet. Both delimited formats accept a `.gz`
suffix. Reload with `from_topiary_output`; the CLI recognizes these saved files
automatically. Generic pandas readers can skip metadata using `comment="#"`,
but use Topiary's readers when dictionaries and literal identifiers must retain
their types.

## Incomplete cache coverage

By default, any coverage gap (missing peptides or incompatible flank, kind, or
genotype context) raises `CachedPredictorCoverageError`. (`raise_on_error=False`
only affects variant annotation errors.) To retain successful model/input pairs
instead, pass a report handler:

```python
misses = []
predictor = TopiaryPredictor(models=cache, cache_miss_handler=misses.append)
df = predictor.predict_from_named_sequences(proteins)
# Persist misses alongside df. An empty list means no cache misses were skipped.
```

A failing sequence drops **all rows for that model**, while other sequences and
models continue (batches split only as needed, keeping full sequences for flank
context). Whole-peptide, fragment, occurrence, WT, and self-nearest paths share
this rule; comparator failures leave comparator scores missing without dropping
primary predictions. Each record carries `source_sequence_name`, `model_key`,
method/version, `stage` (`protein`, `peptide`, `occurrence`, `wildtype`, or
`self_nearest`), error type, and message, accompanied by
`PartialPredictionWarning`. Lower-level callers can invoke
`predict_with_cache_miss_report` directly.

In the CLI, opt in with a mandatory JSON sidecar (distinct from inputs/outputs,
written before predictions):

```bash
topiary --fasta proteins.fasta --mhc-cache-file predictions.csv \
    --cache-miss-report missing-predictions.json --output-csv results.csv
```

The sidecar records `complete` (cache coverage only), `prediction_rows`, and
`failures`. Exit status is **3** on partial runs (even with zero rows), **0**
with no misses, **2** on CLI syntax errors, and **1** on fatal errors.

## Selecting lengths and retrieving different values

A cache replays stored measurements without recomputing them. Setting
`default_peptide_lengths` restricts the protein windows generated before lookup
(leaving other lengths in the table intact; explicit peptide inputs query
peptides as-is; reapply after reload):

```python
cache = CachedPredictor.from_topiary_output("predictions.csv")
print(cache.available_peptide_lengths)  # lengths in the table or its fallback
cache.default_peptide_lengths = [9]
predictor = TopiaryPredictor(models=cache)
df = predictor.predict_from_named_sequences({"protein": "SIINFEKLA"})
cache.default_peptide_lengths = None   # restore all available lengths
```

Requesting an unavailable length raises an error. Individual misses still
raise or use the configured fallback. Omit the length option to scan all
available lengths. Use `--mhc-peptide-lengths` once for a single length or a
comma-separated list. The CLI rejects combining it with the deprecated
`--mhc-epitope-lengths` spelling.

```bash
topiary --fasta proteins.fasta --mhc-cache-file predictions.csv \
    --mhc-peptide-lengths 9 --mhc-alleles 'HLA-A*02:01' \
    --subset-output-columns peptide allele kind value score percentile_rank \
    --output-csv -
```

Select columns (`value`, `score`, `percentile_rank`) and filter/rank on the
stored rows; to get new predictions, run the live predictor and save a new
table (`--mhc-cache-predictor-version` is provenance only, and cache flags are
mutually exclusive with `--mhc-predictor`).

## Loaders

### From topiary's own prediction output

Round-trip a prior `TopiaryPredictor` run through Parquet (preferred)
or TSV:

```python
# Save
first_run_df.to_parquet("run.parquet", index=False)

# Reload on subsequent iterations
cache = CachedPredictor.from_topiary_output("run.parquet")
```

Live MHCflurry output now records its package and official model release when
the weights are loaded (mhctools 3.44.26+, required by Topiary). That identity
survives replay without consulting the MHCflurry installation on the machine
reading the cache. Custom or injected weights need an explicit
`predictor_version` when constructing the MHCflurry wrapper; they are not labeled
as the default release.

For older output missing provenance, supply the identity of the **original
run**, not whichever model is installed now:

```bash
topiary --peptide-csv peptides.csv --mhc-cache-file old-run.csv \
    --mhc-cache-format topiary_output \
    --mhc-cache-predictor-version '2.2.1+release-2.2.0' \
    --output-csv replay.csv
```

The version above is an example: use it only if it describes the generating
run. `--mhc-cache-predictor-name` likewise fills missing method names. These
arguments fill absent columns and unstated cells; conflicting recorded values
raise an error, never silently relabel the predictions. The library loaders
accept the same `prediction_method_name` and `predictor_version` arguments,
including `from_directory`. Numeric-looking versions stay text: `2.10` is not
changed into `2.1`.

Schema: every column `_predict_raw*` produces is preserved. Topiary
overlay columns (`fragment_id`, `wt_peptide`, etc.) are kept in the
file but ignored on lookup — the cache is the predictor output, not
the full pipeline output.

### From NetMHC-family stdout captures

The DTU NetMHC suite (NetMHCpan, NetMHC, NetMHCcons, NetMHCIIpan,
NetMHCstabpan) prints binding predictions to stdout when run from
the command line. If you've captured that output to a file, load
it directly — topiary reuses the parsers shipped by
[mhctools](https://github.com/openvax/mhctools) so every NetMHC
version they support is covered here too.

```python
cache = CachedPredictor.from_netmhcpan_stdout("netmhcpan_run.out")
cache = CachedPredictor.from_netmhc_stdout("netmhc_run.out", version="4")
cache = CachedPredictor.from_netmhcpan_cons_stdout("cons_run.out")
cache = CachedPredictor.from_netmhciipan_stdout("ii_run.out", version="4.3")
cache = CachedPredictor.from_netmhcstabpan_stdout("stab_run.out")
```

Each loader parses the version out of the stdout preamble (e.g.
`NetMHCpan version 4.1b`) and stamps it on `predictor_version`.
Pass `predictor_version="..."` if you want a different label, or
if your capture stripped the preamble.

NetMHCpan run with `-BA` (which produces
both eluted-ligand and binding-affinity scores per peptide) is
loaded as **both** kinds in the cache — `pMHC_affinity` and
`pMHC_presentation` rows for each `(peptide, allele)`. The new
6-tuple index key distinguishes them, and downstream topiary DSL
scopes (`Affinity.*` vs `Presentation.*`) read the right rows.

The loaders parse the *stdout text* format. NetMHC's `-xlsfile`
tab-delimited output is a different format and isn't supported
today — open an issue if you need it.

### From mhcflurry output

```python
cache = CachedPredictor.from_mhcflurry("mhcflurry_predictions.csv")
```

The loader maps mhcflurry's `mhcflurry_affinity` /
`mhcflurry_affinity_percentile` / `mhcflurry_presentation_score`
columns onto topiary's canonical `affinity` / `percentile_rank` /
`score`. `predictor_version` is auto-composed from the installed
mhcflurry — see [mhcflurry version composition](#mhcflurry-version-composition)
below. Automatic composition is appropriate only when that installation and
bundle generated the file; otherwise pass its original `predictor_version`.

### Generic TSV / CSV with column mapping

For any tab- or comma-delimited file that doesn't match a format
topiary ships a dedicated loader for:

```python
cache = CachedPredictor.from_tsv(
    "third_party.tsv",
    columns={
        "peptide": "Peptide",
        "allele": "HLA",
        "affinity": "IC50_nM",
        "percentile_rank": "Rank%",
    },
    prediction_method_name="netchop",
    predictor_version="3.1",
)
```

`columns` maps canonical cache columns to the column names in your
file. `prediction_method_name` and `predictor_version` are required
when the file doesn't embed that identity. They also fill unstated cells and
reject conflicts with recorded values.

Every row must carry `kind`, such as `pMHC_affinity`, either under that name
or mapped from another column (`columns={"kind": "Assay"}`). The loader does
not guess the kind from a score column or predictor label.

Pass `sep=","` for CSV files.

### Sharding: merge multiple caches

Predict per-allele or per-sample in parallel, persist each shard
separately, then merge them:

```python
cache = CachedPredictor.concat([shard_a, shard_b, shard_c])

# Or: load every matching file from a directory
cache = CachedPredictor.from_directory(
    "caches/",
    pattern="*.parquet",
)
```

Every shard must share the same
`(prediction_method_name, predictor_version)` — the core invariant
applies across shards the same way it applies inside one.
Malformed shards report their filename and the required `topiary_output`
format. Missing or unreadable files report the underlying file-access error.

`on_overlap=` decides what happens when shards are not disjoint:

- `"raise"` (default) — fail if any `(peptide, allele, peptide_length)`
  appears in more than one shard. A sample of conflicting keys is
  included in the error. Use this if shards should be disjoint.
- `"last"` — later shard in the input list wins. Useful when the
  sort order represents "newer overwrites older."
- `"first"` — earlier shard wins.
- `callable(row_a, row_b) -> row` — custom resolver. Called pairwise
  per duplicate group. Pattern for "keep stronger binder":

  ```python
  def keep_lower_affinity(a, b):
      return a if a["affinity"] <= b["affinity"] else b

  cache = CachedPredictor.concat(shards, on_overlap=keep_lower_affinity)
  ```

`from_directory` passes `on_overlap` through to `concat`; file order
is sorted lexicographically, so `shard_a.tsv` is always earlier than
`shard_b.tsv`.

### From an in-memory DataFrame

```python
cache = CachedPredictor.from_dataframe(
    df,
    prediction_method_name="custom",
    predictor_version="v7",
)
```

For programmatic construction — tests, scripts that built predictions
some other way, or intermediates in a larger pipeline.

## Version invariant

Each cache requires a single `prediction_method_name` and `predictor_version`
when loaded. Both must be present on every row. Topiary checks them again
when combining shards or adding a batch from a live predictor.

[MHCTools](https://github.com/openvax/mhctools) 4.32 and later can also
report `software_version`, `model_name`, `weights_version` and
`weights_sha256`. Topiary preserves these fields on replay and keeps them
with each model's scores in wide output. Known values must agree throughout
the cache, even on disjoint peptides. For example, if two batches report
different weight digests for the same predictor version, the merge fails
before any duplicate rows are removed.

Older tables can lack these fields. Topiary leaves missing identifiers
unknown, even if the currently installed predictor supplies them for new
rows. Use `topiary.prediction_model_identity(*frames)` to check the known
identifiers across batches from one predictor before merging.

### Explicit opt-in equivalence

Sometimes two similar versions do produce identical predictions —
release candidate → final, or a timestamp-only model-data reflash.
Opt in explicitly:

```python
cache = CachedPredictor.from_mhcflurry(
    "path.csv",
    predictor_version="2.2.0rc2",
    also_accept_versions={"2.2.0rc1", "2.2.0"},
)
```

The option applies to the fallback's `predictor_version` only. The method
name and all known software and weight identifiers must still agree.

## mhcflurry version composition

Unlike NetMHCpan (which bakes models into the binary), mhcflurry
fetches model weights separately via `mhcflurry-downloads fetch`.
Two systems on the same mhcflurry *package* version can produce
different predictions if they have different model bundles installed.
`predictor_version` must capture both.

`topiary.mhcflurry_composite_version()` introspects the installed
mhcflurry and returns a composite string like
`"2.2.1+release-2.2.0"`. `CachedPredictor.from_mhcflurry(path)`
calls it automatically when you omit `predictor_version`, so model bundles
never have to be enumerated by hand:

```python
# Auto-composed from the local install
cache = CachedPredictor.from_mhcflurry("predictions.csv")

# Explicit override if you want a custom label
cache = CachedPredictor.from_mhcflurry(
    "predictions.csv",
    predictor_version="my-project-20260414",
)
```

The helper raises with a clear message if mhcflurry isn't installed
or no model release is configured.

Other tools (NetMHCpan, NetMHCIIpan, etc.) don't need this — their
binary version is their full identity.

## Exact peptide occurrences and context

`predict_peptide_occurrences` uses `predict_contextual_peptides_dataframe` to
select exact peptide, flank, kind, and MHC-scope matches:

```python
from topiary import CachedPredictor, predict_peptide_occurrences

cache = CachedPredictor.from_topiary_output("predictions.tsv", fallback=live)
cache.alleles = ["HLA-A*02:01", "HLA-B*07:02"]
predictions = predict_peptide_occurrences([
    dict(prediction_id="first", peptide="SIINFEKL",
         source_sequence="AASIINFEKLKK", peptide_offset=2),
    dict(prediction_id="second", peptide="SIINFEKL",
         source_sequence="CCSIINFEKLKK", peptide_offset=2),
], cache)
cache.save("filled.parquet")
```

- **Fallback & scope**: only uncovered exact contexts go to `fallback` (which
  must declare `kind_support` and match the cache's model identity); valid
  earlier batches stay cached if a later batch fails. Every declared kind must
  cover every occurrence (and every selected allele for per-allele kinds). Set
  `cache.alleles` to select one genotype (default: union of stored and fallback
  alleles; haplotype queries match the whole genotype regardless of reported
  best presenter).
- **Flank matching (`prediction_flanks_match`)**: missing request flanks can be
  derived from `source_sequence` + `peptide_offset` without altering stored
  metadata. Two strings specify known flanks (`""` = known terminus); missing
  legacy flanks never match a known-context request without
  `prediction_flanks_supplied=True`. Peptide-only queries (`use_flanks=False`)
  accept peptide-only and legacy context-free rows. Legacy
  `predict_peptides_dataframe` / `predict_dataframe` keep flat lookup behavior.

## Fallback: delegate misses to a live predictor

Route cache misses to a live predictor and merge new results back into the
cache automatically:

```python
from mhctools import MHCflurry
live = MHCflurry(alleles=[...])

cache = CachedPredictor.from_mhcflurry(
    "partial.csv",
    fallback=live,
)

predictor = TopiaryPredictor(models=cache)
df = predictor.predict_from_variants(variants)   # misses delegate
```

The version invariant applies to every fallback batch (`also_accept_versions`
allowed). `CachedPredictor(fallback=live)` works as an empty read-through cache
whose identity is learned from the first batch; without a fallback, misses raise
`KeyError`.

### Protein-scan fallback and flank limits

- **Protein-level delegation**: when `fallback.predict_proteins_dataframe` is
  available, protein scans send each affected full protein once (respecting
  `cache.default_peptide_lengths` and `cache.alleles`; `cache.alleles = None`
  restores the full union). Topiary validates `kind_support()`, coordinates,
  bounded flanks, genotype, model/version, and complete window coverage before
  inserting only missing measurements (a failed batch leaves the cache
  unchanged). A peptide-only fallback fills peptide misses but cannot repair
  mismatched inference flanks.
- **Window limits (`PROTEIN_SCAN_METADATA_COLUMNS`)**:
  `prediction_flanks_supplied`, `prediction_n_flank_limit`, and
  `prediction_c_flank_limit` (obtained via mhctools' `protein_flank_lengths()`)
  record whether flanks were inference inputs and the scanner's maximum flank
  windows (`0` = no residues; `None` = unknown). A short observed flank near a
  terminus never implies the window limit — e.g. a 5-aa N window seeing `MA` at
  a protein start must re-predict if extended to `WWMA...`, whereas a full 5-aa
  window matches anywhere those 5 neighbours match.
- **Persistence & helpers**: limits persist in long/Parquet/CSV/TSV and under
  per-(model, kind) wide prefixes (e.g. `mhcflurry_affinity_n_flank_limit`,
  `*_flanks_supplied`, `*_present`). Legacy files with unknown limits require
  exact match against all available side context. Public helpers:
  `prediction_matches_protein_context`, `prediction_flank_limits`,
  `annotate_protein_prediction_context`, and `validate_protein_predictions`.

## Persisting a cache

```python
cache.save("cache.parquet")   # or .tsv / .tsv.gz / .csv
```

Writes the cache's internal table using the same schema the loaders
expect. Round-trips cleanly through `from_topiary_output`.

## From the CLI

Every loader is exposed through `topiary`'s command-line interface via
`--mhc-cache-*` flags. The CLI runs the entire prediction pipeline
(variant effects, filtering, ranking, output formatting) against the
cached predictions — the live predictor is never invoked.

`--mhc-cache-format` is optional for NetMHC-family stdout captures,
mhcflurry CSVs, and topiary's own output — topiary sniffs the format
from file content. Only the generic `tsv` path needs an explicit
`--mhc-cache-format tsv` (generic tables don't carry identifying
signatures).

NetMHCpan stdout capture (format sniffed from preamble):

```bash
topiary --peptide-csv peptides.csv \
    --mhc-cache-file netmhcpan_run.out \
    --output-csv results.csv
```

mhcflurry CSV (format sniffed from column names; `predictor_version`
auto-composed from the local install):

```bash
topiary --peptide-csv peptides.csv \
    --mhc-cache-file mhcflurry_predictions.csv \
    --output-csv results.csv
```

Topiary's own saved output (Parquet or TSV round-trip — sniffed):

```bash
topiary --peptide-csv peptides.csv \
    --mhc-cache-file prior_run.parquet \
    --output-csv results.csv
```

Generic TSV with column mapping (`--mhc-cache-format tsv` is required
here since generic tables can't be auto-detected). This example requires an
`Assay` column containing the kind of each measurement, e.g. `pMHC_affinity`:

```bash
topiary --peptide-csv peptides.csv \
    --mhc-cache-file third_party.tsv \
    --mhc-cache-format tsv \
    --mhc-cache-predictor-name my-affinity-model \
    --mhc-cache-predictor-version 3.1 \
    --mhc-cache-tsv-column affinity=IC50_nM \
    --mhc-cache-tsv-column percentile_rank=Rank \
    --mhc-cache-tsv-column kind=Assay \
    --output-csv results.csv
```

Sharded — merge every matching file in a directory:

```bash
topiary --peptide-csv peptides.csv \
    --mhc-cache-directory ./caches \
    --mhc-cache-directory-pattern '*.parquet' \
    --output-csv results.csv
```

Full flag reference:

| Flag | Purpose |
|---|---|
| `--mhc-cache-file PATH` | Single cache file. Format is auto-detected; `--mhc-cache-format` only needed for generic TSVs. |
| `--mhc-cache-directory PATH` | Directory of shards; each file loaded via `from_topiary_output` and concatenated. Alternative to `--mhc-cache-file`. |
| `--mhc-cache-directory-pattern GLOB` | Pattern for `--mhc-cache-directory`. Default `*`. |
| `--mhc-cache-format FORMAT` | Optional — sniffed from file content when omitted (see above). One of `topiary_output`, `mhcflurry`, `tsv`, `netmhcpan`, `netmhc`, `netmhccons`, `netmhciipan`, `netmhcstabpan`. Only `tsv` strictly requires the explicit flag. |
| `--mhc-cache-predictor-name NAME` | Fill missing `prediction_method_name` in generic TSV, topiary output or directory shards; recorded values must agree. Other formats already identify their predictor. |
| `--mhc-cache-predictor-version V` | Supply version provenance. For generic TSV, topiary output and shards, fills missing values and rejects conflicts. NetMHC stdout defaults to its preamble; raw MHCflurry defaults to the configured official local bundle. |
| `--mhc-cache-tsv-column CANONICAL=FILE_COL` | Repeatable. Column-name mapping for `tsv` format. |
| `--mhc-cache-tsv-sep SEP` | Separator for `tsv`. Default tab. |
| `--mhc-cache-netmhc-version V` | `3` or `4` for classic NetMHC output. Default `4`. NetMHCpan 4.1 output uses `--mhc-cache-format netmhcpan`. |
| `--mhc-cache-netmhciipan-version V` | `legacy`, `4`, or `4.3` for NetMHCIIpan. Default `4.3`. |
| `--mhc-cache-netmhciipan-mode MODE` | `binding_affinity` or `elution_score` (default) for NetMHCIIpan 4+. |

`--mhc-predictor` is mutually exclusive with cache flags. `--mhc-alleles`
is optional: omit it to use the cache's allele set, or supply a covered subset.

## When not to use a cache

- You've never run the predictor on these peptides — just use the
  live predictor directly; there's nothing to cache yet.
- You want to mix predictions from multiple model versions in one
  pipeline. Don't. If you think you need this, revisit whether the
  versions are actually interchangeable; if they are, use
  `also_accept_versions`.
