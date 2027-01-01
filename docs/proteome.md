# Whole-proteome prediction pipeline (`topiary predict-proteome`)

`topiary predict-proteome` (backed by `topiary.proteome`) runs an
end-to-end, species-general multi-model sweep across an entire reference
proteome, custom FASTA proteoform set, or additive somatic mutation overlays,
writing a flat, biologist-readable ZSTD Parquet archive ready for
[Vaxrank](https://github.com/openvax/vaxrank), `tsamerge`, DuckDB, or Polars.

## Archive layout (schema `topiary.proteome_archive.v2`)

Every archive keeps corpus metadata, allele metadata, and predictions in plain
Parquet files with one immutable file per allele (`pmhc/<model>/<ALLELE>.parquet`):

```text
<output_dir>/
  manifest.json                            # versions, species/release, allele compatibility, audit counts
  proteins.parquet                         # protein -> transcript -> gene provenance (deduped by seq_id)
  transcripts.parquet                      # transcript TPM + translation efficiency
  peptide_occurrences.parquet              # compact (context_id, seq_id, start_pos) coordinates (~2 B/row ZSTD; auto-restored by archive.occurrences())
  contexts.parquet                         # distinct (peptide, [n_flank, c_flank], primary_seq_id, primary_start_pos) + context_id + abundance + context_source / is_mutant
  alleles.parquet                          # canonical alleles, species, MHC class, gene, global frequency, panel source
  samples.parquet                          # optional sample / cell-line genotypes & expression provenance
  sample_expression.parquet                # optional multi-cell-line gene TPM, transcript TPM, and bulk proteomics abundance
  processing/<predictor>.parquet           # HLA-independent processing: scored ONCE regardless of allele count
  pmhc/<predictor>/<SAFE_ALLELE>.parquet   # ONE immutable ZSTD + BYTE_STREAM_SPLIT float32 (or float16) file per allele
  haplotype/<predictor>/<SAFE_SAMPLE>.parquet  # joint allele-set (haplotype) predictions per cell line / sample
  hitlist_ligands.parquet                  # optional observed MS MHC ligands (DIA/DDA) from a local Hitlist bundle
  calibration/<predictor>_ref10k.parquet   # on-the-fly 10,000-peptide reference %Rank calibration
  rankings.parquet                         # optional Topiary DSL ranking output
```

Schema v1 archives (monolithic `pmhc/<predictor>.parquet`) remain readable
through `ProteomeArchive` and `materialize_sample_table()`.

- **Zero cross-join OOM and O(1) allele append:** Scoring and materialization
  stream one allele at a time. Adding new alleles with `--resume` (the default)
  writes only the new `<SAFE_ALLELE>.parquet` files and leaves every existing
  allele file untouched on disk.
- **Streaming extraction & bounded memory:** Corpus extraction packs unique
  protein sequences into a single null-padded `uint8` buffer (~35 MB for the
  human proteome) and streams one `(length, first_aa)` bucket at a time directly
  to ZSTD Parquet (`stream_peptide_contexts_to_parquet()`), enriching per-bucket
  mRNA TPM and protein synthesis rates in place (`prepare_transcript_abundance()`).
  By default, `peptide_occurrences.parquet` stores coordinate-only
  `(context_id, seq_id, start_pos)` rows (`--occurrences-storage compact | full
  | none`), which `ProteomeArchive.occurrences()` transparently restores to full
  `(peptide, seq_id, start_pos, n_flank, c_flank)` columns on read. Adding
  `--no-store-flanks` (`store_flanks=False`) also omits 30-aa flanking strings
  from `contexts.parquet` (~3x smaller disk and RAM); flank-aware predictors
  and `ProteomeArchive` methods reconstruct exact flanks of any radius on demand
  from `proteins.parquet` via `reconstruct_context_flanks()`.
- **Compact ZSTD storage:** Score and rank tables default to ZSTD compression
  with `BYTE_STREAM_SPLIT` encoding and `float32` precision (`--float-precision
  float32 | float16 | float64`). With `--float-precision float16`, bounded
  probabilities and percentile ranks drop to `float16` while unbounded nM
  affinities (`*_ba`) and logits (`*_logit`) stay in `float32`. Passing
  `--compact-ids` stores `uint32` `context_id` keys instead of repeating
  peptide strings across allele files while `ProteomeArchive.pmhc()` and
  `materialize_sample_table()` restore `peptide`, `n_flank`, and `c_flank`
  automatically on read.

## Curated MHC allele panels (`--allele-panels`)

Combine named global, Class II, cell-line, or non-human panels with explicit
`--alleles` or `--alleles-file` (run `topiary predict-proteome --list-allele-panels`
to list all presets):

| Panel | Scope | Alleles |
|---|---|---|
| `global100-class1` (`human-class1-top100`) | Human Class I (CIWD 3.0 / Tsarina) | 100 |
| `tsarina-all` | Permissive union of all Tsarina regional panels | 64 |
| `tsarina:global54_abc` / `human-class1-iedb27` | Tsarina Global-54 / IEDB-27 Class I | 54 / 27 |
| `iedb27-class2` (`human-class2-iedb27`) | Greenbaum 2011 global Class II (DR/DQ/DP) | 27 |
| `global50-class2` | Extended global Class II | 50 |
| `broad-human-class1` / `broad-human` | `global100-class1` (+ `iedb27-class2`) | 100 / 127 |
| `cell:<PUBLIC_LINE>` / `strain:<PUBLIC_STRAIN>` | Any public cell line or strain in `hitlist.mhc_genotypes` (e.g. `cell:HeLa`, `cell:A549`, `cell:JY`, `strain:C57BL/6`) | per line |
| `mouse-c57bl6` / `mouse-balbc` | Murine H2 Class I + II | 3 / 5 |
| `dog-common` / `macaque-mamu` | Canine DLA Class I / rhesus macaque Mamu Class I | 8 / 10 |
| `top<N>-class1` / `top<N>-class2` | Dynamic global frequency slice | N |

## Cell lines, reference expression, and joint haplotype mode

Some MHC presentation models (notably [MHCflurry](https://github.com/openvax/mhcflurry)
and Class1Presentation) distinguish independent single-allele scoring
(`presentation_allele_mode="per_allele"`) from joint allele-set (haplotype)
scoring (`presentation_allele_mode="haplotype"`, up to 6 Class I alleles per
sample). Topiary keeps the two strictly separate:

- Reusable per-allele archives (`pmhc/<predictor>/<SAFE_ALLELE>.parquet`) are
  always scored in `per_allele` mode (sharing loaded weights via
  `for_genotype([allele])`) so an allele's scores never depend on what other
  alleles sit in the same archive.
- When targeting one or more public cell lines (`--cell-lines HeLa A549 JY`),
  a custom genotype file (`--samples-file samples.yaml` / `samples_file=`),
  explicit `allele_sets={...}`, or `--haplotype-mode`, haplotype-aware models
  run both locally and on cloud `runplz` backends (Stage 3b, deduplicated by
  canonical `allele_set`). Outputs write to
  `haplotype/<predictor>/<SAFE_SAMPLE>.parquet` carrying `sample_name`,
  `allele_set`, `best_allele`, and joint haplotype presentation scores.
- Public cell lines, engineered constructs, and multi-omic expression:
  `--cell-lines` and `cell:<NAME>` resolve genotypes through
  [Hitlist](https://github.com/pirl-unc/hitlist) (`hitlist.mhc_genotypes`),
  covering curated human and murine lines (`HeLa`, `A549`, `A-375`, `JY`,
  `MCF-7`, `THP-1`, `HAP1`, `HCT 116`, `Expi293F`, `B16-F10`, `EL-4`),
  low-endogenous or MHC-null hosts (`C1R`, `K562`, `721.221`), and mono-allelic
  engineered constructs in `<host>.<allele>` form (such as `C1R.A*02:01`,
  `K562.B*07:02`, and `721.221.A*02:01`, which inherit host expression). Run
  `topiary predict-proteome --list-cell-lines` to inspect available lines, or
  pass custom cohorts via `--samples-file <YAML|JSON|TSV|CSV>`.
  Record the catalog revision alongside the sample file. For COLO 829, use the
  [corrected Hitlist record](https://github.com/pirl-unc/hitlist/pull/1872)
  or a verified sample file. Topiary rejects the superseded `HLA-C*07:06`
  call for this line in older catalogs. The corrected call is `HLA-C*07:01`.
  For single-line and multi-cell-line runs without explicit `--transcript-tpm`
  or `--gene-tpm`, Topiary queries `hitlist.line_expression` strictly separated
  by `granularity="gene"` and `granularity="transcript"`, cached
  [OncoRef](https://github.com/pirl-unc/oncoref) HPA v23 + CCLE RNA-seq, and
  optional `hitlist.bulk_proteomics` (`abundance_percentile`), writing
  `sample_expression.parquet`. Slicing any sample via `archive.cell_line(name)`
  or `materialize_sample_table(..., sample_name=name)` attaches that sample's
  `gene_tpm`, transcript-summed `peptide_tpm` and synthesis rate, and
  `protein_abundance` (`NaN` when unmeasured, never zero) without recomputing
  pMHC scores. Pass `--no-cell-line-expression` to disable automatic lookup.
- Cross-archive reuse and Hitlist DIA MHC ligands: Use
  `predict_cell_line("JY", output_dir=..., reuse_archives=[...], attach_hitlist_ligands=True)`
  and `archive.cell_line("JY")`. Passing `reuse_archives=[...]` (or
  `--reuse-archives`) copies matching per-allele `pmhc/`, allele-independent
  `processing/`, and matching-genotype `haplotype/` rows from existing archives
  before computing only missing alleles, genotypes, or overlay peptides. With
  `--attach-hitlist-ligands` and a local Hitlist dataset bundle
  (`--hitlist-bundle`, optionally filtered with `--hitlist-acquisition-modes DIA`),
  observed MS ligands join onto `contexts.parquet` (`hitlist_ms_observed`,
  `hitlist_dia_observed`, `hitlist_pmids`) and write to `hitlist_ligands.parquet`;
  when no local bundle is built, Topiary records `status="bundle_not_built"`
  provenance and curated DIA PMIDs without fabricating negative labels.

## Multi-species compatibility, lengths, flanks, and overlays

1. **Planning-time `Predictor x Allele` compatibility matrix:** Every allele is
   classified via [mhcgnomes](https://github.com/openvax/mhcgnomes) by species,
   MHC class, and gene before execution. Human-only predictors (`MHCPrime`,
   `HLApollo`, `BigMHC`, `MixMHCpred`, `SPEARMINT`, `AEGIS`, `HLAIIPred`) only
   receive human alleles, Class I and Class II predictors only receive matching
   MHC classes, `Pepsickle` receives `human_only=(species == "homo_sapiens")`,
   and `NetMHCstabpan` flags HLA-C alleles with a coverage note. Skipped pairs
   are recorded with plain-English reasons in `manifest.json` (pass
   `--strict-alleles` to fail early on any unsupported pair). Give both
   chains for human HLA-DP and HLA-DQ, for example
   `HLA-DQA1*01:02/DQB1*06:02`. A lone beta chain leaves the alpha
   partner unknown. Topiary records it as unpaired and skips it.
2. **Class I / Class II length separation & precursor/flank routing:** Specify
   `--class1-lengths 8-15` and `--class2-lengths 11-25` (defaulting to `8-12`
   and `12-21` when Class II alleles are present). Models that support both
   classes score and calibrate each allele at its own class lengths. Use a
   fresh archive when correcting older mixed runs, since resume preserves
   previous rows. With `--flank-length auto`
   (the CLI default), extraction automatically promotes flanks to the largest
   radius needed by the selected models (e.g., 15 aa for MHCflurry, 10 aa for
   HLApollo, 8 aa for Pepsickle, 4 aa N-flank capped at `<= 17 aa` precursors
   for DeepTAP, and 3 aa N/C context for NetMHCpan 4.2c+, NetMHCIIpan 4.3a+,
   and DeepMHCIIpro). Allele-independent processing models run strictly once
   regardless of allele count. If a processing model cannot read a residue
   within its input window, Topiary omits that context for that model and
   preserves the original sequence in `contexts.parquet`. Inspect
   `archive.flank_exclusions("human-tapsmm")` for the affected `context_id`
   and reason. The manifest records the count and the path under
   `exclusions/`. Models with different radii or alphabets can still score
   those contexts. A missing score does not imply a score of zero.
3. **Versioned NetMHCpan / NetMHCIIpan releases & generic `<model>-flank<N>` / `<model>-no-flank` variants (`mhctools>=4.52.36`):**
   Pin exact DTU patch or static builds directly in `--predictors` / `predictors=`
   using either launcher spellings (`netMHCpan-4.2c`, `netmhcpan-4.2f-el`,
   `netmhcpan-4.2f-ba`, `netMHCpan-4.1b-el`, `netMHCIIpan-4.3h`,
   `netmhciipan-4.3k-static-el`, `netmhciipan-3.2`) or compact shorthands
   (`netmhcpan42f`, `netmhcpan_4_2f`, `NetMHCIIpan43h`,
   `netmhciipan43k-static-el`). NetMHCpan `4.2c+` and NetMHCIIpan `4.3a+` pass
   3-aa N/C protein flanks automatically (`-context`), while `4.2a`/`4.2b`,
   older releases (`4.1*`, `4.0*`, `3.x`), and explicit `-no-flank` variants
   run peptide-only. Any flank-aware model also supports generic
   `<model>-flank<N>` and `<model>-no-flank` suffixes (e.g., `mhcflurry` 15 aa,
   `mhcflurry-flank5` 5 aa, `mhcflurry-no-flank` 0 aa, `hlapollo-flank5`,
   `hlapollo-no-flank`, `pepsickle-flank4`, `deeptap-flank2`), and live
   predictor instances with overridden `use_flanks=False`, `use_context=False`,
   or custom `flank_length` auto-suffix automatically. Every release and flank
   variant writes to its own `pmhc/<variant>/` or `processing/<variant>.parquet`
   path with non-colliding columns (`mhcflurry_flank5_pres`,
   `mhcflurry_no_flank_pres`, `netmhcpan_4_2f_el_no_flank`,
   `hlapollo_no_flank_logit`) so multiple builds and flanked vs. unflanked
   conditions compare side-by-side in one archive and in `topiary proteome-report`.
4. **Exhaustive scoring by default + optional multi-model adaptive screen:**
   By default every eligible peptide is scored exhaustively across all
   predictors. For large multi-allele sweeps with slow CPU/ONNX models, supply
   `--prefilter-predictors mhcflurry bigmhc-el --prefilter-max-rank 5.0
   --prefilter-scope per-allele` to score downstream models on each allele's
   union of passing peptides. Unscreened alleles retain every eligible
   peptide. Mutants and `--always-include-peptides` pass unconditionally.
   Set `--prefilter-retention-fraction 0.05` to estimate costs assuming
   5% of screened pairs survive. The default estimate is 8%. Both MHC
   classes use this assumption. Each screen runs at full cost, including
   screens absent from `--predictors`. Only `--prefilter-max-rank` changes
   the rank cutoff. Actual retention can exceed the estimate. Use a
   fraction of `1` to budget for full coverage.
5. **Additive somatic overlays alongside the reference proteome:** Compose a
   reference Ensembl proteome with `--extra-variants` (VCF/MAF via
   [Varcode](https://github.com/openvax/varcode)), `--extra-proteins` (custom
   FASTA proteoforms/fusions), and `--extra-peptides` (mutant peptide table) in
   one run. Every context carries `context_source` (`reference`, `ncorf`,
   `viral`, `extra_protein`, `somatic_variant`), `is_mutant`,
   `matches_reference_proteome`, and automatic `always_include=True` on mutants
   with wildtype-transcript translation weight inheritance.

## Cloud DAG execution, storage URIs, and detached runs (`runplz`)

`topiary predict-proteome` runs locally on detected CUDA/MPS/CPU hardware or
scales across cloud backends (`modal`, `gcp`, `aws`, `brev`, `ssh`, `slurm`,
`docker`) via [runplz](https://github.com/pirl-unc/runplz):

- **Native cloud & shared storage URIs, tool staging & typed backend config:** Pass an `s3://`, `r2://`, `gs://`,
  `b2://`, `shared://`, or `modal://` URI directly to `--output-dir` (with
  optional `--storage-profile` and `--endpoint-url`). Stage academic/DTU
  archives or directories (local or cloud URIs) via `--tools-dir` or
  `--dtu-tarballs`; workers mount staged read-only inputs (`kind="prefix"` for
  cloud directories) via `runplz.storage.volume(..., access="ro", mode="stage")`,
  unpack `/inputs/dtu` onto `PATH`, write shards into `$RUNPLZ_OUT`, and publish
  outputs directly via `runplz.storage.output(..., retention="retain",
  isolate_runs=True)`. Configure GCP/AWS/Brev/Modal options directly via
  `--gcp-project`, `--gcp-zone`, `--gcp-machine-type`, `--gcp-spot`,
  `--gcp-scopes` (auto-defaulting to `cloud-platform` when GCS is used), or
  repeatable `--backend-option KEY=VAL`. Container image layers (`apt_install`,
  parallel `uv` installs, model download commands, and isolated worker
  virtualenvs) are derived per wave from `mhctools.metadata.runtime_requirements()`;
  CPU-only waves (`dtu_cpu`, `proc_cpu`, `hlapollo_cpu`) automatically resolve
  CPU-only PyTorch (`https://download.pytorch.org/whl/cpu`) so they never
  download ~2.5 GB of CUDA libraries, and pre-built registry images can be
  supplied per wave via `--backend-option wave_image_<wave>=<image_ref>` to
  skip cold builds entirely. CPU waves pack onto fat multi-core VMs (16 vCPU /
  32 GB RAM) on VM backends (`gcp`, `aws`, `brev`). Planning runs
  `runplz.storage.planning.plan_transfers()` offline to flag potential
  cross-region egress charges before launch.
- **Small-job local fast-path:** Under `--backend auto`, small jobs
  (`< 50,000` units and `< 90s` estimated local runtime) stay in-process via
  `mhctools.hardware` instead of paying cloud container cold-start latency.
  Passing an explicit cloud backend (`--backend modal`, `--backend gcp`, etc.)
  always dispatches remotely.
- **4-stage concurrent DAG & target-duration sharding:** Stage 0 writes
  deterministic context shards under hidden `.work/contexts/` (length-bucketed
  for high-fanout CPU waves); Stage 1 dispatches 10k reference calibration
  (`fn.spawn()` + `runplz.gather()`) and optional remote adaptive prefiltering
  (`fn.map()`, marked `retention="ephemeral"` unless `--keep-prefilter-scores`
  is set); Stage 2 launches independent GPU and CPU container waves
  concurrently via `fn.map(..., max_concurrency=..., return_exceptions=True)`
  with `runplz.Retries(max_retries=3, memory_multiplier=2.0, timeout_multiplier=1.5)`
  and `app.reuse_workers()` on VM backends (`gcp`, `aws`, `brev`); Stage 3
  compacts completed shards into flat per-allele Parquets and records any
  failed shards in `.work/failed_shards.json` for delta `--resume`.
- **Detached sweeps & status:** Add `--detach` to submit multi-hour cloud runs
  and return immediately; run `topiary predict-proteome --status <archive_uri>`
  (optionally with `--reattach`) from any machine to check completed alleles,
  failed shards, and live `runplz.monitor` status.

## CLI examples

```bash
# List all built-in MHC allele panels and cell-line genotypes
topiary predict-proteome --list-allele-panels

# Dry-run plan across Top-100 HLA-I + 6 cell lines + IEDB-27 Class II
topiary predict-proteome \
  --species human --ensembl-release 115 \
  --allele-panels broad-human \
  --model-preset proteome-open \
  --class1-lengths 8-15 --class2-lengths 11-25 \
  --backend auto \
  --dry-run \
  --output-dir ./human_broad_archive

# Reference proteome + additive somatic VCF + multi-model adaptive per-allele screen
topiary predict-proteome \
  --species human --ensembl-release 115 \
  --extra-variants patient_somatic.vcf \
  --allele-panels broad-human \
  --model-preset class1-full --accept-noncommercial \
  --prefilter-predictors mhcflurry mhcprime --prefilter-max-rank 5.0 --prefilter-scope per-allele \
  --transcript-tpm salmon_quant.sf \
  --rank-expr open-source-default \
  --float-precision float32 \
  --output-dir ./patient_proteome_archive

# Canine multi-species run (species-aware Pepsickle + on-the-fly 10k reference calibration)
topiary predict-proteome \
  --species dog --ensembl-release 115 \
  --allele-panels dog-common \
  --model-preset class1-open \
  --output-dir ./dog_archive
```

## Python API

```python
from topiary import (
    describe_cell_line,
    materialize_sample_table,
    plan_proteome_run,
    predict_cell_line,
    predict_proteome,
)

# Inspect a cell line's curated HLA genotype, expression availability, and Hitlist DIA studies
print(describe_cell_line("JY"))

# One-call cell-line prediction reusing per-allele, processing, and matching-genotype haplotypes
jy_archive = predict_cell_line(
    "JY",
    output_dir="./jy_archive",
    reuse_archives=["./human_broad_archive"],
    ensembl_release=115,
    predictors="class1-open",
    attach_hitlist_ligands=True,
    hitlist_acquisition_modes=["DIA"],
)
jy_df = jy_archive.cell_line("JY")
print(jy_archive.provenance)

# Inspect plan, allele compatibility, and length/flank routing without running models
plan = plan_proteome_run(
    species="human",
    ensembl_release=115,
    allele_panels=["broad-human"],
    predictors="proteome-open",
    exclude_predictors=["merops"],
    class1_lengths=range(8, 16),
    class2_lengths=range(11, 26),
    flank_length=None,  # auto-promote to max required flank radius
    backend="auto",
    output_dir="./human_broad_archive",
)
print(plan.format_summary())

# Execute and slice a 6-allele patient table out of a 127-allele archive without loading other alleles
archive = predict_proteome(
    species="human",
    ensembl_release=115,
    extra_variants="patient_somatic.vcf",
    allele_panels=["broad-human"],
    predictors="proteome-open",
    transcript_tpm="salmon_quant.sf",
    rank_expr="open-source-default",
    backend="auto",
    output_dir="./human_broad_archive",
)
patient_df = materialize_sample_table(
    archive.root,
    alleles=["HLA-A*02:01", "HLA-B*07:02"],
    only_mutants=False,
    output_path="./patient_slice.parquet",
)
```

## Pre-flight cost estimation, budget caps, `--pilot`, dashboards, and `--spec` replay

Every `--dry-run` / `--dry-run-json` plan runs Topiary's two-layer pre-flight
estimator (`estimate_proteome_cost_and_schedule`):

- **Layer 1 (Empirical priors):** per-predictor GPU/CPU `pairs/s`, cold-start
  latency, minimum VRAM, and ZSTD compressed bytes/row (allele-independent
  processing models always scale 1x, never times alleles).
- **Layer 2 (`runplz`):** queries `runplz.prices.list_prices()` (Modal and GCP
  rate cards), attaches versioned `runplz.performance.Workload` keys so
  `performance.sqlite` refines estimates automatically after 3 shards, and calls
  `runplz.planning.plan_call()` + `summarize_plans()` for compute and transfer
  cost bounds on cloud backends.
- Sweeps exceeding 10M pairs with no prefilter emit an explicit warning.

Guardrails, live calibration, dashboards, and replay:

```bash
# Hard pre-launch budget cap + 1-shard live calibration before committing to a full sweep
topiary predict-proteome \
  --species human --ensembl-release 115 \
  --allele-panels broad-human-class1 \
  --model-preset class1-open \
  --backend modal \
  --max-cost-usd 25.0 \
  --pilot --pilot-shards 1 \
  --output-dir r2://my-bucket/human-class1

# Inspect live progress, observed spend, shard receipts, and dashboard path from any machine
topiary predict-proteome --status r2://my-bucket/human-class1

# Replay an identical run from its frozen plan.json, manifest.json, or a YAML spec
topiary predict-proteome --spec ./archive/plan.json --output-dir ./replay_archive
```

Every run writes biologist-readable top-level tracking files alongside the
Parquet archive (and syncs them to cloud storage when `--output-dir` is a cloud
URI):

- `plan.json`: frozen pre-run plan and estimates (directly replayable via `--spec`)
- `progress.json`: live machine-readable progress, throughput, ETA, and spend snapshot
- `progress.jsonl`: append-only shard receipt and stage ledger (`wave`, `predictor`, `shard`, `n_rows`, `wall_seconds`, `est_usd`, `hw`, `bytes_written`, `sha256`)
- `dashboard.html`: self-contained zero-CDN HTML progress report (plus `runplz_timeline.html` via `runplz.dashboard.render()` when `runplz.monitor` tracks cloud jobs)
- `pilot_report.json`: measured pilot throughput, peak RSS/VRAM, bytes/row, and calibrated full-run projection (when `--pilot` is used)

## Model presets

Use `--add-predictors` and `--exclude-predictors` (or `add_predictors=` /
`exclude_predictors=`) to customize any preset. Combined presets
(`proteome-open`, `proteome-full`) automatically omit Class II models when only
Class I alleles are requested (and vice versa).

| Preset | Predictors | License tier |
|---|---|---|
| `fast` | `mhcflurry` | Open-source |
| `class1-core` | `mhcflurry`, `mhcprime`, `pepsickle` | Open-source |
| `class1-open` | `mhcflurry`, `mhcflurry-no-flank`, `mhcprime`, `caphla-el`, `caphla-ba`, `pepsickle`, `deeptap`, `eramer`, `human-tapsmm` (auto-switches to `mouse-tapsmm` for mouse) | Open-source |
| `class1-full` | `class1-open` + `netmhcpan42-el`, `netmhcpan42-ba`, `bigmhc-el`, `bigmhc-im`, `hlapollo`, `netcleave-i`, `merops` | Requires `--accept-noncommercial` |
| `class2-core` | `netmhciipan43-el`, `netmhciipan43-ba` | Requires `--accept-noncommercial` |
| `class2-open` | `deepmhciipro-el`, `deepmhciipro-ba`, `caphla-el`, `aegis`, `hlaiipred`, `merops` | Open-source |
| `class2-full` | `class2-core` + `deepmhciipro-el`, `deepmhciipro-ba`, `caphla-el`, `aegis`, `hlaiipred`, `mixmhc2pred`, `graph-pmhc`, `merops` | Requires `--accept-noncommercial` |
| `proteome-open` | Broad open-source Class I + Class II + stability + processing (`mhcflurry`, `mhcflurry-no-flank`, `mhcprime`, `spearmint`, `caphla-el`, `caphla-ba`, `deepmhciipro-el`, `deepmhciipro-ba`, `aegis`, `pepsickle`, `deeptap`, `eramer`, `human-tapsmm`, `merops`) | Open-source |
| `proteome-full` | `proteome-open` + `netmhcpan42-el`, `netmhcpan42-ba`, `netmhcstabpan`, `bigmhc-el`, `bigmhc-im`, `hlapollo`, `netmhciipan43-el`, `netmhciipan43-ba`, `mixmhc2pred`, `netcleave-i` | Requires `--accept-noncommercial` |
| `processing-full` | `pepsickle`, `netcleave-i`, `deeptap`, `eramer`, `human-tapsmm`, `merops` | Requires `--accept-noncommercial` (`netcleave-i`) |
| `all-installed` | All open-source predictors from `proteome-full` (plus licensed models with `--accept-noncommercial`) | Controlled by `--accept-noncommercial` |

## Functional HLA LOH QC, tryptic carryover QC, and v2 ranking presets

Tumor samples frequently lose expression of individual MHC alleles (functional
HLA loss of heterozygosity or locus silencing), and legacy immunopeptidomics
datasets can contain full-tryptic serum or housekeeping background. Topiary
provides `mhcgnomes`-backed QC audits, allele masking/weighting, and LOH-aware
ranking presets across both Python and CLI workflows:

- `audit_allele_depletion()`: compares Top-0.1% strong-binder MS recovery at
  expressed loci (`TPM >= 10`) for every allele against both the sample's best
  classical HLA-A/B allele (or best active allele on non-human species) and its
  same-locus sister allele, flagging alleles below `8%` of best HLA-A/B and
  `<= 32%` of the sister allele alongside 9-mer P2/P9 anchor motif summaries.
- `audit_tryptic_contamination()`: quantifies MS non-binders
  (`%Rank > 5%`) and full-tryptic signatures (preceding `K`/`R` and C-terminal
  `K`/`R`), flagging carryover when non-binders reach `>= 5%` and full-tryptic
  peptides reach `>= 35%` (or `>= 50%` C-terminal `K`/`R` without flanks).
- `--exclude-alleles` / `--allele-weights` (and `mask_loh_alleles()`):
  exclude functionally lost alleles or assign per-allele presentation weights
  (`ALLELE=WEIGHT`, attached as `allele_weight` and applied to ranking scores)
  in `predict_proteome()`, `materialize_sample_table()`, and
  `topiary predict-proteome`. When Hitlist MS ligands are attached on a run,
  Topiary automatically records allele depletion and tryptic QC summaries in
  `manifest.json["qc"]`.

Built-in v2 `RANKING_PRESETS` (selected with `--rank-expr <preset>`):

| Preset | Formula summary |
|---|---|
| `open-source-default` | `where(mhc_gene == 'C', 0.50, 1.0)` * 50/50 `inv_rank_geomean` (`mhcflurry`, `mhcprime`) * `pepsickle` (`clip(0.05, 1.0) ** 0.15`) * `log2(1 + relative_protein_synthesis_rate)` |
| `open-source-3model` | Same locus, cleavage, and synthesis terms with 43/43/14 `inv_rank_geomean` (`mhcflurry`, `mhcprime`, `bigmhc` EL) |
| `explicit-cysteine-rescue` | Applies `0.50 * core + 0.50 * locus_weight * inv_rank(netmhcpan BA, 0.01)` strictly to cysteine-containing peptides (`count('C') > 0`) |
| `three-model-equal` | Equal 1/3 `inv_rank_geomean` (`mhcflurry`, `mhcprime`, `hlapollo`) + `pepsickle` + synthesis |
| `pan-mammalian` | 50/50 `inv_rank_geomean` (`mhcflurry`, `netmhcpan` EL) + `pepsickle` + synthesis |
| `mhcflurry-synthesis` | Single-model `mhcflurry` inverse rank + HLA-C `0.50` weight + synthesis |

`NetMHCstabpan` stability predictions remain intentionally excluded from all
default ranking presets.

## Scientific diagnostic reports (`topiary proteome-report` and `--report`)

Alongside the operational run dashboard (`dashboard.html`), Topiary generates
publication-clean scientific diagnostic reports from either a completed
`ProteomeArchive` directory or any flat Parquet/TSV/CSV prediction table
(requires `pip install 'topiary[report]'` for `matplotlib` and `reportlab`):

```bash
# Generate a report from a completed archive into <archive>/report/
topiary proteome-report ./human_archive --output-dir ./human_archive/report

# Or run automatically at the end of a proteome sweep
topiary predict-proteome \
  --cell-lines JY \
  --model-preset class1-core \
  --attach-hitlist-ligands \
  --report \
  --output-dir ./jy_archive
```

In Python, call `generate_proteome_report(input_path, output_dir, ...)` (or pass
`report=True` to `predict_proteome()` / `predict_cell_line()`). Every run writes:

- `proteome_report.pdf`: multi-page summary PDF with executive metrics, allele
  LOH audit table, predictor scoreboard, embedded figures, and top-20 ranked
  candidates.
- `figures/*.png`: up to six independent 300-DPI single-panel PNGs (allele
  recovery / LOH audit or strong-binder load, non-binder and tryptic carryover
  QC or length distribution, raw vs. prevalence-matched AUPRC benchmark with
  pre-LOH markers, pairwise predictor Top-1% Jaccard concordance heatmap,
  Cysteine representation audit, and expression stratification).
- `proteome_report_summary.json`: machine-readable JSON summary of all audits,
  metrics, and figure paths.
