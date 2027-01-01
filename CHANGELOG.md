# Changelog

## 6.74.1

- Honor separate Class I and II length ranges for dual-class predictors in scoring and rank calibration (#1060).
- Reject the superseded COLO 829 call in older Hitlist catalogs and explain how to use an explicit genotype (pirl-unc/hitlist#1872).
- Apply cost estimates to the alleles covered by each screen in both MHC classes. Keep unscreened alleles exhaustive in cloud per-allele runs and separate the expected retention fraction from the rank threshold (#1053, #1059).
- Record context IDs and affected sides when a processing model cannot read a flank. Keep valid inputs, including residues outside the model's window, and preserve the audit on resume (#1058).
- Identify missing human DP and DQ partners before dispatch, including when the worker holds the only copy of the model catalog (#1059).

## 6.74.0

- Find exact peptide matches of any length with `ProteinSequenceIndex`. Preserve input order, duplicate sources and read-only mapped data across queries (#1055).
- Derive the technical report PDF header from its cover date (#1056).

## 6.73.9

- Check the configured Parakeet backend without loading unused OpenMP runtimes that can abort macOS processes after PyTorch imports (#1054).
- Select the Linux MixMHC2pred executable and create the names that NetMHCIIpan launchers expect in repacked archives (#1049, #1050).
- Group small context shards by worker capacity, keep separate run histories for distinct output archives and adjust throughput estimates. Cloud runs can share a GPU wave with Pepsickle (#1050).
- Batch per-allele predictions and derive default MHCflurry haplotype tables when the archive covers every required allele and context. Custom predictors still run their own joint inference (#1050).
- Read Hitlist RNA, the study inventory and the requested MS bundle once each per cohort. Keep separate expression levels and observation counts for every cell line (#1051).

## 6.73.7

- Fix Turing T4 emulated `bf16` selection in `SPEARMINT` and avoid `DeepTAP` cuDNN `bfloat16` GRU failures on `torch_pmhc_gpu` (#1046):
  - Check `torch.cuda.is_bf16_supported(including_emulation=False)` (with `get_device_capability()[0] >= 8` fallback) in `instantiate_mhctools_predictor()` (`topiary/proteome/local_execution.py`) so Tesla T4 (`sm_75`) selects hardware `fp16` Tensor Cores instead of PyTorch 2.x emulated `bf16`.
  - Remove `MHCTOOLS_PRECISION=auto` from `CONTAINER_WAVES["torch_pmhc_gpu"]` (keeping it on `esm_pmhc_gpu`) so `DeepTAP`'s cuDNN `nn.GRU` stays in FP32 and does not hit `CUDNN_STATUS_NOT_SUPPORTED` (`openvax/mhctools#1000`).

## 6.73.6

- Calibrate `spearmint` GPU throughput priors, route heavy ESM2 models to a dedicated `esm_pmhc_gpu` wave, and enable CUDA mixed precision on GPU waves (#1044):
  - Added `esm_pmhc_gpu` to `CONTAINER_WAVES` (`topiary/proteome/planning.py`), `_WAVE_SHARD_DEFAULTS` (`topiary/proteome/cloud_dag.py`), `build_wave_schedule()`, and `run_esm_pmhc_gpu_shard()` (`topiary/proteome/cloud_worker.py`), routing `spearmint` (815M-parameter ESM2-650M) out of the fast `torch_pmhc_gpu` wave so fast models (`mhcprime`, `bigmhc-*`, `caphla-*`, `deeptap`) finish and publish independently while `spearmint` shards cleanly across parallel GPUs.
  - Updated `spearmint` in `PREDICTOR_THROUGHPUT_PROFILES` (`topiary/proteome/scheduling.py`) from `60,000` to `150.0` pairs/s GPU (`2.0` pairs/s CPU, `min_vram_gb=12.0`).
  - Set `MHCTOOLS_PRECISION=auto` on `torch_pmhc_gpu` and `esm_pmhc_gpu` container waves, and selected CUDA `bf16` (Ampere/Ada/Hopper) or `fp16` (Turing T4) autocast in `instantiate_mhctools_predictor()` for `spearmint` when `MHCTOOLS_PRECISION` is unset or `"auto"` (respecting explicit user overrides).

## 6.73.5

- Stamp top-level `manifest["status"]` (and `manifest["dag"]["status"]`) in `predict_proteome()` (`topiary/proteome/pipeline.py`) and check both `manifest["status"]` and `manifest["dag"]["failed_shards"]` in `topiary predict-proteome` CLI (`topiary/cli/proteome.py`) so partial cloud failures reliably return exit code `3` instead of `0` (#1040).

## 6.73.4

- Release GPU VRAM / warm `mhctools` sidecars between predictors, skip already-complete waves on cloud `--resume`, and exit non-zero (`3`) on partial cloud shard failures (#1038):
  - Added and exported `release_predictor_gpu_memory()` in `topiary/proteome/local_execution.py` (closing `mhctools.warm_worker.close_warm_workers()`, clearing `_MODEL_CACHE` / `_FOLD_MODEL_CACHE` on already-imported GPU predictor modules, running `gc.collect()`, and calling `torch.cuda.empty_cache()` when CUDA is active) and invoked it in `finally:` blocks after every predictor in `_run_remote_wave_worker()`, `_run_remote_calibration_worker()`, `_run_remote_haplotype_worker()`, and multi-predictor local `predict_proteome()` runs so sequential GPU models (e.g. `mhcprime` -> `bigmhc-el` -> `caphla-el` -> `spearmint`) never accumulate VRAM to CUDA OOM on 15 GiB T4 GPUs.
  - Added `is_predictor_complete_in_archive()` in `topiary/proteome/local_execution.py`, skipped already-calibrated Stage 1a predictors and already-complete Stage 2 predictors during cloud `--resume` in `topiary/proteome/pipeline.py`, and staged pre-existing `calibration/*.parquet` files into `.work/contexts/calibration/` during Stage 0 of `dispatch_runplz_dag()` so resumed Stage 2 cloud shards reuse prior calibration tables without re-provisioning completed waves.
  - Updated `topiary predict-proteome` CLI (`topiary/cli/proteome.py`) to report failed waves/shards to stderr and return exit code `3` when `manifest["status"] == "partial_failure"` instead of exiting `0`.
  - Excluded broken `isovar 2.43.0` (`isovar>=2.36.2,!=2.43.0,<3`; see `openvax/isovar#1155`) so users do not pick up false-positive `<50 bp` indel `sv_rna` proteins while upstream prepares a fix.

## 6.73.3

- Fix `predict-proteome` GPU/CPU multi-allele weight reloading, extracted DTU runtime environment setup, Stage 2 VM pool concurrency, small-corpus length sharding, and GCS receipt collection fallback (#1036):
  - Grouped pending alleles sharing identical missing input contexts into bounded multi-allele batches (up to 32 alleles) inside `run_predictor_local()` (`topiary/proteome/local_execution.py`) so predictors without `.for_genotype()` or `.predict(..., alleles=)` (`MHCPrime`, `BigMHC_*`, `CapHLA_*`, `SPEARMINT`, `NetMHCpan*`, `NetMHCIIpan*`, `HLApollo`) load model weights once per allele batch (and reuse that instance for calibration when needed) instead of reloading weights once per individual allele.
  - Added `_configure_extracted_dtu_tree()` in `_prepare_worker_tools_env()` (`topiary/proteome/cloud_dag.py`) to repair `<plat_dir>/data -> ../data` symlinks, ensure helper binaries under `<plat_dir>/bin` are executable, and wire `NETMHCpan` / `NETMHCIIpan` / `NetMHCIIpanPLAT` / `NETMHCstabpan` / `NETMHC` / `NMHOME` / `TMPDIR` for pre-unpacked or repacked DTU archives (e.g. `Linux_x86_64/bin/netMHCpan-4.2` + `data/version`), and fixed `_try_mhctools_dtu_install()` to resolve the managed launcher directory (`inst.path.parent`) without exposing internal raw binaries on `PATH`.
  - Set `max_pool_conc` in `dispatch_runplz_dag()` to `sum(max(1, s.max_concurrency) for s in wave_specs)` (instead of `max(...)`) so independent Stage 2 VM waves execute concurrently, and gated `partition_by_length` on `len(ctx_frame) > default_ctx_chunk` so small/targeted corpora avoid unnecessary per-length container fan-out.
  - Added `_fallback_collect_published_files()` in `_collect_published_shard_dir()` so cloud publication receipts fall back to `pull_file_from_cloud()` (with path-safety and SHA-256 verification) when `runplz.storage.publication.collect_from_receipt()` fails on private cloud storage auth errors.

## 6.73.2

- Fix `predict-proteome` predictor instantiation, Stage 1a allele filtering, DTU launcher relocation, and unsupported-allele reporting (#1033, #1034):
  - Unwrapped `mhctools.cli.args._LazyPredictor` factories via `_resolve()` and inspected explicit MRO `__init__` parameter names in `_ctor_accepts_kwarg()` so `instantiate_mhctools_predictor()` no longer passes `use_flanks=False` to flank-blind lazy predictors (`BigMHC_EL`, `BigMHC_IM`, `CapHLA_EL`, `CapHLA_BA`, `SPEARMINT`, `AEGIS`, `MHCflurry_Affinity`) and passes `use_context=False` (not `use_flanks=False`) for `DeepMHCIIpro_*` (#1034).
  - Fixed `merops` instantiation in `instantiate_mhctools_predictor()` to return `mhctools.MEROPSCleavage().as_peptide_predictor()` instead of non-existent `MeropsCtslPWM`, and accepted canonical `tap-smm-human` / `tap-smm-mouse` names alongside `human-tapsmm` / `mouse-tapsmm` (#1034).
  - Filtered unsupported alleles in `_run_remote_calibration_worker()` via `_mhctools_filter_supported_alleles()` so Stage 1a calibration skips catalog-unsupported alleles consistently with Stage 2 (#1034).
  - Installed staged DTU tarballs in `_prepare_worker_tools_env()` via `mhctools.dtu.install()` (detecting the DTU tool from archive members even when mounted at `/inputs/dtu`) with a `setenv NMHOME` / `NCHOME` relocation fallback (#1034).
  - Preserved `skipped_unsupported_alleles` in both normal-scoring and fully-reused return statistics from `run_predictor_local()` so partial-panel allele rejections stay visible across fresh and resumed runs (#1033).

## 6.73.1

- Fix cloud Stage 1a calibration context resolution and Stage 1a -> Stage 2 calibrator handoff (#1031):
  - Updated `_resolve_worker_contexts_df()` and added `_resolve_worker_calibration_contexts_df()` in `topiary/proteome/cloud_dag.py` to locate sharded context Parquets (`len=<L>_shard=NNNN.parquet`, `shard=NNNN.parquet`) under `/inputs/contexts` (and explicit `shard_contexts_paths`) while excluding `proteins.parquet` and other metadata tables, filtering length-bucketed shards to the predictor's peptide length bounds, and deterministically subsampling via Parquet footer metadata on multi-million-peptide proteomes.
  - Added `load_calibrator_from_archive()` and `apply_calibration_to_archive_predictor()` in `topiary/proteome/local_execution.py` and wired Stage 1a calibration outputs into `.work/contexts/calibration/` (mounted at `/inputs/contexts/calibration/` in Stage 1b/2 containers) so Stage 2 cloud shards and resumed local runs apply the exact Stage 1a 10k reference `%Rank` calibrator (`bigmhc_el_pr`, `caphla_el_pr`, `hlapollo_per_allele_pr`) without redundant 10k re-scoring or missing rank columns.
  - Grouped Stage 1a calibration predictors by their matching Stage 2 wave profile (with a dedicated `run_hlapollo_calibration_shard` entrypoint in `topiary/proteome/cloud_worker.py`) so cross-wave calibration (`bigmhc-el` / `caphla-el` + `hlapollo`) shares each wave's baked image and runtime dependencies without function-name collisions.

## 6.73.0

- Consolidate root private sidecar modules and decompose oversized root modules (#1012):
  - Replaced root private sidecars `topiary/_cached_{coverage,identity,parsers}.py` and `topiary/cached.py` with the `topiary/cached/` subpackage (`predictor.py`, `identity.py`, `coverage.py`, `parsers.py`, `__init__.py`), preserving all `topiary.cached` public imports identically.
  - Replaced root private sidecars `topiary/_predictor_{frames,specs}.py` and `topiary/predictor.py` with the `topiary/predictor/` subpackage (`core.py`, `frames.py`, `specs.py`, `__init__.py`), preserving all `topiary.predictor` public imports identically.
  - Extracted ORFdata translation table loading and RiboNN/SimpleTE prediction out of `topiary/protein_synthesis.py` into `topiary/orfdata_translation.py` (re-exported identically from `topiary.protein_synthesis` and `topiary`).
  - Extracted Isovar SV/RNA initiation evidence helpers (`topiary/isovar_evidence.py`) and `RNACandidate` / persisted table conversion (`topiary/isovar_candidates.py`) out of `topiary/io_isovar.py` (re-exported identically from `topiary.io_isovar` and `topiary`).

## 6.72.0

- Refactor `topiary/proteome/` monoliths and narrow remaining silent exception catches (#1013):
  - Split `topiary/proteome/execution.py` (4,396 lines) into focused domain modules `topiary/proteome/local_execution.py` (predictor instantiation, local per-allele / processing / haplotype scoring, calibration, prefiltering, reuse) and `topiary/proteome/cloud_dag.py` (`WaveExecutionSpec`, context sharding, `runplz` 4-stage cloud DAG dispatch, remote worker entrypoints, shard compaction, status inspection), keeping `topiary/proteome/execution.py` as a thin compatibility re-export layer.
  - Decomposed `predict_proteome()` in `topiary/proteome/pipeline.py` into four focused stage helpers (`_hydrate_cell_line_expression_and_catalogs`, `_extract_and_enrich_proteome_contexts`, `_execute_proteome_waves`, and `_finalize_proteome_archive`).
  - Audited and narrowed remaining silent `except Exception: pass` catches across `topiary/proteome/{dashboard,scheduling,planning,corpus,pipeline}.py` to explicit exception types with `logger.debug(...)` diagnostics.

## 6.71.2

- Fix two `topiary predict-proteome` bugs hit during concurrent multi-wave sweeps (#1027):
  - Use process- and thread-unique temporary filenames (`pid + thread_ident + uuid`) via `unique_atomic_temp_path()` across all atomic JSON, text, and Parquet writers in `topiary/proteome/{archive,dashboard,corpus}.py`, and guard `ProteomeProgressTracker` state updates and `flush()` with a re-entrant lock (`threading.RLock`) so parallel wave/shard threads never race on `.progress.json.<pid>.tmp`.
  - Gate `_resolve_length_configuration()` in both `plan_proteome_run()` and `predict_proteome()` on the MHC classes of the requested predictors / single-class model presets, and scope dual-class predictors (`caphla-el`, `caphla-ba`) inside single-class presets (`class1-*` -> `"I"`, `class2-*` -> `"II"`), so Class I-only sweeps (e.g. `--cell-lines HCC1395 --model-preset class1-full --class1-lengths 8-12`) never extract Class II 12–21-mers or score Class II alleles on Class I lengths.

## 6.71.1

- Fix CPython `id()` memory-reuse flake in `tests/test_varcode_evidence.py::test_dna_initiation_assessments_handles_regenerated_candidates_on_sv_and_haplotype` by keeping both `sv.candidates` lists alive simultaneously before asserting distinct wrapper identities.

## 6.71.0

- Accelerate whole-proteome Ensembl loading, `--dry-run`, and `--max-cost-usd` preflight planning (#1020):
  - Skipped transcript cDNA/UTR loading when `dry_run=True` and replaced the ~800k per-transcript PyEnsembl SQLite loop in `_load_ensembl_protein_rows(..., include_transcript_sequences=True)` with bulk SQLite `start_codon`/`stop_codon`/`exon` table scans plus cDNA-only FASTA loading (verified 0 mismatches against PyEnsembl `Transcript` offsets).
  - Added a direct Ensembl `pep.all.fa.gz` header+sequence fast-path (with automatic SQLite `gene` symbol backfill for older releases and fallback to bulk SQLite `CDS` for non-Ensembl FASTAs), fixed missing `transcript_biotype` column lookup on modern Ensembl releases (properly excluding NMD/retained-intron biotypes under `exclude_noncoding=True`), and sped up `_assign_seq_ids()` via `pd.factorize()`.
  - Added public `estimate_proteome_context_counts()` (gene-stratified midpoint sampling preserving splice-isoform redundancy + exact O(N_seqs) raw-window and C-flank truncation math) and wired it into `plan_proteome_run()` so full-proteome `--dry-run` and `--max-cost-usd` planning avoids multi-minute, multi-GB full extraction.
- Speed up cold cloud `runplz` container builds (#1023):
  - Added `PYTORCH_CPU_INDEX_URL`, `build_wave_image_install_commands()`, `torch_wheel_index`, and `package_installer="uv"` on `build_wave_container_spec()` / `WaveExecutionSpec` so CPU-only waves (`dtu_cpu`, `proc_cpu`, `hlapollo_cpu`) resolve CPU-only `torch==2.x+cpu` (~180 MB) instead of ~2.5 GB CUDA wheels and all waves install Python dependencies in parallel via `uv` (including isolated worker virtualenvs).
  - Added pre-built wave image overrides (`--backend-option wave_image_<wave>=<ref>` or `backend_options={"wave_images": {...}}`) to skip cold image builds when using pre-pushed registry images.
- Use canonical MHCTools registry keys (`tap-smm-human`, `tap-smm-mouse`) when consuming planning metadata and runtime requirements for `human-tapsmm` / `mouse-tapsmm` while preserving Topiary scheduling and column names (#1004).
- Fix Python 3.13/3.14 test compatibility in `--output-sep` help assertions and deterministic SQLite connection closure via `contextlib.closing` (#1024).

## 6.70.0

- Migrate calibrated peptide property models to `pepsynth v0.5.0` (model schema `2.0`, `openvax/pepsynth#7`):
  - Retired the misleading `gmp_purity_risk_prob` property and `GmpPurityRiskProb` singleton (without aliasing the old clinical label) and replaced it with `crg_filtered_absence_prob` / `CrgFilteredAbsenceProb` modeling absence from the filtered CRG ProteomeTools stability table.
  - Updated `topiary/peptide_property_models.json` with all four `pepsynth v0.5.0` schema `2.0` models (`ambient_batch_failure_prob`, `jpt_spot_unrecovered_prob`, `crg_filtered_absence_prob`, `aqueous_21d_degradation_prob`) plus explicit `training_event`, `calibration_event`, `conditioning_population`, `transfer_proxy`, `target_calibration` (`"unestablished"`), and `retired_models` provenance exposed via `property_model_metadata()`.
  - Zero-filled missing (`NaN`) numeric descriptors before the logistic dot product in both scalar Python and fused Parakeet kernels to match `pepsynth` schema `2.0`.
- Harden GCP `runplz` whole-proteome execution (#1017, #1019):
  - Defaulted `GcpConfig.boot_disk_gb` to `100` when unspecified so Ubuntu CPU worker VMs do not hit 10 GB boot-disk `ENOSPC` during container builds (#1019).
  - Reused matching Stage 2 container image specs for Stage 1a calibration (`torch_pmhc_gpu`) and Stage 3b haplotype waves (`mhcflurry_gpu`) and passed `("L4", "T4", "A100")` GPU fallback on GCE so regional L4 stockouts fall back cleanly (#1017).

## 6.69.0

- `topiary list-predictors` shows the shared MHCTools catalog and Topiary composites offline.
- Use `--predictor`, `--alleles`, `--alleles-file` and `--peptide-lengths`. The `--mhc-` spellings still work. Replace `--mhc-epitope-lengths` with `--peptide-lengths`.
- `predict-proteome` accepts `--peptide-lengths` and `--lengths`. Set `MIXMHCPRED_PYTHON` for MixMHCpred and PRIME.

## 6.68.0

- Keep the Topiary CLI command index, help output, dispatch, and `argcomplete` tab completion in sync from a single registry (`topiary/cli/commands.py`, #1015):
  - Centralized `predict-proteome`, `proteome-report`, `list-predictors`, and `list-columns` in `CLI_COMMANDS` so `proteome-report` is advertised in `topiary --help` alongside all other commands and cannot drift from dispatch.
  - Wired import-light subcommand completion (`build_completion_parser()`), completing command names (`topiary li`, `topiary pred`, `topiary prot`), root flags (`topiary --mhc-`), and subcommand-specific options (`topiary proteome-report --`, `topiary predict-proteome --`) without leaking root options or importing heavy libraries (`pandas`/`numpy`/`pyarrow`).
  - Made bare `topiary` invocation print a concise command index to stdout and exit `0` (while keeping `topiary --help` full option help and nonzero exits for incomplete or invalid arguments).
  - Moved pure-Python proteome CLI choice constants into `topiary/defaults.py` so `topiary/cli/proteome.py` stays import-light during tab completion.

## 6.67.0

- Ship generic `<model>-flank<N>` / `<model>-no-flank` proteome predictor variants, runnable cloud `runplz` execution for GCP/AWS/Modal/Brev (#1001, #1003, #1007, #1008), and multi-cell-line expression, cloud haplotype waves, and engineered cell-line support (#1002):
  - **Multi-cell-line expression, strict granularity filtering, and bulk proteomics (`topiary/proteome/alleles.py`, `archive.py`, `pipeline.py`)**:
    - Fixed `load_cell_line_expression()` to filter `hitlist.line_expression` strictly by `granularity="gene"` or `"transcript"` so gene-level and isoform-level TPM are never averaged together, and added public `load_cell_line_bulk_proteomics()` and `load_cell_line_multi_omic_expression()` (using cross-source comparable `abundance_percentile` with missing genes preserved as `NaN`).
    - Populated `sample_expression.parquet` (`sample_expression_parquet_path()`, `ProteomeArchive.sample_expression()`) for all targeted cell lines in both single-line and multi-cell-line runs, rolling up per-sample `gene_tpm`, transcript-level `peptide_tpm` + `relative_protein_synthesis_rate` / `protein_synthesis_rate`, and `protein_abundance` in `materialize_sample_table(..., sample_name=...)` without recomputing pMHC scores.
  - **Cloud Stage 3b haplotype waves (`topiary/proteome/cloud_worker.py`, `execution.py`, `pipeline.py`)**:
    - Added `run_haplotype_shard` and `_run_remote_haplotype_worker()` so haplotype-aware predictors run on cloud `runplz` backends, deduplicated by canonical `allele_set` and cloned onto sibling samples sharing the same genotype during compaction.
  - **Engineered & low-endogenous cell-line resolution (`topiary/proteome/alleles.py`)**:
    - Updated `resolve_cell_line_profile()` to handle low-endogenous and MHC-null hosts (`C1R`, `K562`, `721.221`, `Expi293F`) with explicit `low_endogenous_class_i` / `endogenous_mhc_ko` / `mhc_null_class_i` provenance and parse mono-allelic `<host>.<allele>` constructs (`C1R.A*02:01`, `K562.B*07:02`, `721.221.A*02:01`) via `mhcgnomes` while inheriting host RNA/proteomics expression.
  - **Generic flank-radius variants, runnable cloud `runplz` DAG, and proteome/docs hygiene (merged in #1010 + cleanup)**:
    - Added public `parse_flank_variant_spec()`, `build_wave_container_spec()`, `parse_backend_options()`, standalone `topiary/proteome/cloud_worker.py` entrypoints, `$RUNPLZ_OUT` worker publication, `retention="retain"` + `kind="prefix"` cloud volumes, Stage 1b `per_allele_passing` forwarding, `--tools-dir` / `--dtu-tarballs` staging, GCP VM packing + `--gcp-*` CLI options, and `mhctools.metadata.filter_supported_alleles()` compatibility checks.
    - Removed dead `if ...: pass` branches in `storage.py` and `planning.py`, deduplicated `_archive_flank_length`, replaced silent `except Exception: pass` handlers with debug logging, and tightened `docs/proteome.md` and `docs/technical-report.md` to match `docs/dev/documentation-style.md`.

## 6.66.0

- Fix Robinson Asn deamidation matrix and add `pepsynth v0.4.0` calibrated models and descriptors in `topiary.properties` (#1006, #1009).

## 6.65.0

- Replace Python-loop proteome extraction, k-mer exclusion, synthesis aggregation, and AUROC tie handling with bounded-memory pure-NumPy and PyArrow streaming implementations (no Parakeet dependency required):
  - **Streaming pure-NumPy + PyArrow proteome extraction & on-demand flank reconstruction (`topiary/proteome/corpus.py`)**:
    - Added public `PackedProteinBuffer`, `pack_protein_sequences()`, `iter_peptide_context_batches()`, `stream_peptide_contexts_to_parquet()`, `reconstruct_context_flanks()`, and `contexts_need_flank_reconstruction()` (exported from `topiary` and `topiary.proteome`).
    - Packs unique protein sequences once into a single null-padded `uint8` buffer (~35 MB for the human proteome), screens non-canonical amino acids via a 1D prefix sum, streams one `(length, first_aa)` bucket at a time with two-stage `uint64` -> `V{L+2F}` exact deduplication, and materializes strings in C++ via `pyarrow.FixedSizeBinaryArray` + `pc.utf8_ltrim`/`pc.utf8_rtrim`. Peak extraction memory drops from tens of gigabytes to < 350 MB while keeping all occurrences of each peptide in the same bucket for exact streaming abundance rollup.
    - Added `include_occurrences` and `include_flanks` options to `extract_peptide_contexts()` and recorded `primary_start_pos` on every context row.
  - **Compact coordinate-only occurrences & optional flank-free archives (`topiary/proteome/archive.py`, `planning.py`, `execution.py`, `pipeline.py`, `report.py`, `topiary/cli/proteome.py`)**:
    - Added `occurrences_storage="compact" | "full" | "none"` (`--occurrences-storage`, defaulting to `"compact"`) and `store_flanks=True | False` (`--no-store-flanks`) to `predict_proteome()`, `plan_proteome_run()`, `load_proteome_run_spec()`, and `topiary predict-proteome`.
    - `predict_proteome()` now streams extracted contexts, per-bucket abundance enrichment, and optional compact `(context_id, seq_id, start_pos)` occurrences directly to ZSTD Parquet without holding all lengths' occurrence strings in RAM, and `plan_proteome_run()` skips materializing occurrences and flank strings altogether.
    - `filter_contexts_for_capability()`, `run_predictor_local()`, `run_haplotype_predictor_local()`, `calibrate_predictor_on_proteome()`, `write_context_shards()`, `ProteomeArchive.contexts()`, `ProteomeArchive.occurrences()`, `ProteomeArchive.pmhc()`/`.processing()`/`.haplotype()`, `materialize_sample_table()`, and `generate_proteome_report()` all reconstruct flanks on demand from `proteins.parquet` and transparently restore sequence columns from compact occurrences.
    - Deduplicated unique `(gene_id, gene_symbol)` pairs in `_prepare_abundance_enricher()` so OncoRef `cancer_type` proxy lookups run once per unique gene instead of once per peptide context row.
  - **Vectorized reference k-mer exclusion (`topiary/inputs.py`)**:
    - Replaced the Python string-slicing generator in `exclude_by()` with chunked pure-NumPy `uint8` / `uint64` / `V{k}` scanning over a null-separated flat reference buffer (`_match_kmers_against_reference_numpy()`), preserving exact boundary safety and non-ASCII fallback behavior.
  - **Vectorized CSR peptide-to-transcript synthesis aggregation & AUROC tie runs (`topiary/protein_synthesis.py`, `topiary/proteome/report.py`)**:
    - Added public `PreparedTranscriptAbundance` and `prepare_transcript_abundance()` (exported from `topiary`) so 200k-transcript mRNA TPM and translation tables are parsed and validated once across streaming batches, and replaced per-peptide/per-transcript Python dict loops in `predict_protein_synthesis_rate()` with factorized CSR edge indexing and `np.bincount` reductions.
    - Replaced the Python tie-run loop in `compute_auroc()` with vectorized `np.repeat()`.

## 6.64.0

- Expand `topiary.properties` into a 158-descriptor, single-peptide, process-agnostic biophysical, SPPS chemistry, stability, immunogenicity, and calibrated sequence-probability library backed by a single-pass Parakeet batch kernel (#996):
  - **Primary-source biophysical tables (`topiary/property_tables.py`, `topiary/peptide_property_models.json`)**:
    - Added verified scales citing primary literature and cross-checked against `openvax/pepdata` and `mhctools.calis`: Pace (1995) UV280 extinction, Ikai (1980) aliphatic index, Lehninger Henderson-Hasselbalch pKa (consolidating `vaxrank/peptide_pools.py`), Das & Pappu (2013) charge patterning `kappa`, Boman (2003), Janin (1979), Hopp & Woods (1981), Wimley & White (1996) interface & octanol, Eisenberg (1982/1984) hydrophobicity & alpha/beta hydrophobic moments, Guo (1986) RP-HPLC retention, Chothia (1984) residue volume, Grantham (1974) polarity, Chou & Fasman (1978) conformational propensities, Conchillo-Solé (2007) AGGRESCAN `a3v`/`a4v`, Mergler (2003) `Asp-Xaa` aspartimide severities, exact 20x20 Robinson & Robinson (*PNAS* 2001 / *J. Pept. Res.* 2004) Asn and Gln deamidation half-lives, Calis (2013) MHC-I immunogenicity, and an open CamSol/Zyggregator-inspired intrinsic solubility profile (`intrinsic_solubility_score`, `min_7mer_intrinsic_solubility`, explicitly using open standardized scales rather than proprietary CamSol Table S3 coefficients).
    - Shipped pure-NumPy/Parakeet calibrated weights in `topiary/peptide_property_models.json` trained on open `pepsynth v0.2.0` datasets with SHA-256 checksums, DOIs, and 5-fold CV metrics: a 6x20 CPAD 2.0 / WALTZ-DB 2.0 amyloid PSSM (`max_6mer_waltz_score`, `amyloid_apr_count`; CV AUROC `0.8309`), `on_resin_aggregation_prob` (AI4Aggregation UZH + MIT Peptimizer, `N=561`, CV AUROC `0.7361`), `solution_aggregation_prob` (CPAD 2.0, `N=2,031`, strictly leak-free in-fold PSSM CV AUROC `0.8702`), and `protected_insolubility_prob` (PeptSol, `N=66` parents, CV AUROC `0.6821`).
  - **Single-pass scalar & fused Parakeet batch engine (`topiary/property_kernels.py`, `topiary/properties.py`)**:
    - Exposed ten named groups (`core`, `composition`, `charge`, `hydrophobicity`, `aggregation`, `spps_chemistry`, `manufacturability`, `stability`, `immunogenicity`, `predicted`), 158 DSL `PeptideProperty` singletons, case-insensitive DSL/scope resolution (`resolve_property()`, supporting `aa_fraction_A` / `aa_fraction_a` and `wt.*`), and public `net_charge_at_ph()`, `isoelectric_point()`, and `property_model_metadata()` helpers exported from `topiary`.
    - Added `backend="auto" | "parakeet" | "numpy"` to `add_peptide_properties()` using a single fused `@par.jit` pass over zero-copy PyArrow `parakeet.RaggedArray[uint8]` + `parakeet.Alphabet` (canonicalized into a single specialization across all shapes/vector widths; tracked upstream in `iskandr/parakeet#872`), keeping `parakeet` lazily imported and achieving **>200x** speedup at `N = 10,000` peptides (`~7.3 ms` warm for 10,000 x 158 properties) with `<= 1e-12` parity against the scalar/NumPy engine across empty strings, lengths 1–100, non-canonical `U`/`X`/`B`/`J`/`Z`/`O`/`*`, non-ASCII strings, and nulls.
    - Consolidated multi-column DataFrame attachment in `add_peptide_properties()` via single-shot `pd.concat` (eliminating pandas `PerformanceWarning` fragmentation across 158 columns while preserving `df.attrs`).

## 6.63.1

- Fix multi-FASTA `--nearest-self-fasta` CLI crash (#997): extend `SelfProteome.from_fasta()` to accept an iterable of FASTA paths in order (retaining repeated record identifiers across files via `iter_fasta_records()` and rejecting an empty path list), and route `_build_self_proteome()` in `topiary/cli/args.py` through `SelfProteome.from_fasta()` instead of the nonexistent `SelfProteome.from_sequences()`.

## 6.63.0

- Simplify and accelerate `SelfProteome` index construction, `nearest()`, and `self_evidence` bounded searches with [Parakeet](https://github.com/iskandr/parakeet) (`parakeet>=2.1.0`):
  - **New `topiary/self_kernels.py`**:
    - `encode_kmer_keys()`, `decode_kmer_keys()`, and `extract_byte_windows()` for parallel flat-array k-mer extraction (lossless 5-bit `uint64` packing for lengths 1–12 over all 27 encoded symbols; raw ASCII byte windows for lengths > 12 or non-alphabet symbols).
    - `nearest_blosum62()` and `nearest_hamming()` using fused `par.allpairs` + `par.fold` with strictly associative `(composite, index)` tie-breaking, eliminating 3D `(Q, R, L)` temporary tensors while preserving exact AA21 selenocysteine (`U`) and first-occurrence tie-breaking.
    - `hamming_within_radius()` (early-exit `par.parfor` with inline AA21 residue filtering) and `levenshtein_within_radius()` (Myers' 64-bit bit-parallel edit distance for queries up to 64 aa, zero per-peptide DP allocations, with 2-row DP fallback for > 64 aa).
    - `packed_1sub_neighbors()`, `packed_1del_neighbors()`, `packed_1ins_neighbors()`, and `pack_single_peptide()` for O(log M) exact and single-edit lookups over sorted `uint64` keys.
    - Lazy `parakeet` import (`parakeet_available()`, auto-enabled above 4,096 work units) so `import topiary` incurs zero JIT-compiler startup overhead, with identical pure-NumPy fallbacks when inputs are tiny or no native compiler is available.
  - **Simplified `topiary/self_proteome.py` and `topiary/self_evidence.py`**:
    - Replaced per-peptide Python string/provenance dictionaries in `_build_index()` with compact flat CSR buckets (`_LengthBucket`, lazy `_PeptideSequence` and `_ProvenanceView`) and added public `SelfProteome.provenance(peptide)` and `peptide in ref` membership lookup.
    - Removed `_reference_set`, `_reference_index_map`, `_hamming_seed_index`, `_kmer_seed_index`, all four lazy dict caches, the 3D chunking loop in `_resolve_length()`, and the nested Python `_levenshtein_chunk()` loop.
    - Benchmark on 2,000 proteins x 300 aa (584k unique 9-mers / 1.75M 8–10-mers, CPU): index build 626 ms -> 161 ms (**3.9x** faster, 26.8 MiB resident), `nearest(blosum62)` 2,720 ms -> 127 ms (**21.3x**), `nearest(hamming)` 475 ms -> 40 ms (**11.9x**), `match_candidates(max_mismatches=2)` 1,661 ms -> 10 ms (**166x**), and `match_candidates(max_edits=2)` 2,077 ms -> 65 ms (**32x**).
  - Added `parakeet>=2.1.0` to `pyproject.toml` and `tests/check_distributions.py`, plus comprehensive Parakeet-vs-NumPy twin-conformance and end-to-end tests in `tests/test_self_kernels.py`.

## 6.62.0

- Support latest `mhctools>=4.52.36` versioned NetMHCpan / NetMHCIIpan launcher releases and 3-aa protein flanking context across `topiary.proteome` and `topiary predict-proteome`:
  - **Versioned NetMHCpan / NetMHCIIpan release parsing (`topiary/proteome/planning.py`, `scheduling.py`)**:
    - Added public `PanReleaseSpec` and `parse_pan_release_spec()` (exported from `topiary.proteome`), delegating to `mhctools.metadata.pan_release()` and supporting both hyphenated launchers (`netMHCpan-4.2c`, `netmhcpan-4.2f-el`, `netmhcpan-4.2f-ba`, `netMHCpan-4.1b-el`, `netMHCIIpan-4.3h`, `netmhciipan-4.3k-static-el`, `netmhciipan-3.2`) and compact/underscore shorthands (`netmhcpan42f`, `netmhcpan_4_2f`, `NetMHCIIpan43h`, `netmhciipan43k-static-el`), as well as explicit `-no-flank` overrides (`netmhcpan42-el-no-flank`, `netmhcpan-4.2f-el-no-flank`, `netmhciipan43-el-no-flank`).
    - Added `program_name` on `PredictorCapability`, preserved pinned launchers and flanking radii on live `NetMHCpan42` / `NetMHCIIpan43` instances, and routed versioned NetMHCpan/NetMHCIIpan names onto their CPU-only DTU throughput profiles in `get_throughput_profile()`.
  - **3-aa flanking context & collision-free multi-release archives (`topiary/proteome/execution.py`, `archive.py`, `pipeline.py`, `report.py`)**:
    - Enabled 3-aa N/C flanking context (`flank_radius_n=3, flank_radius_c=3`) by default for context-capable `NetMHCpan42` (`4.2` / `4.2c+`) and `NetMHCIIpan43` (`4.3` / `4.3a+`), auto-promoting `--flank-length auto` (`flank_length=None`) to `>= 3` aa while strictly omitting flanks for `4.2a`/`4.2b`, `4.1*`, `4.0*`, `3.x`, and explicit `*-no-flank` variants (tracked upstream for `mhctools.metadata` in `openvax/mhctools#970`).
    - Instantiated pinned releases with exact `program_name` via `mhctools.cli.args.resolve_predictor`, isolated per-release output directories (`pmhc/netmhcpan-4.2c/`, `pmhc/netmhcpan-4.2f-el/`, `pmhc/netmhciipan-4.3k-static-el/`) and release-prefixed columns (`netmhcpan_4_2c_*`, `netmhcpan_4_2f_*`, `netmhcpan_4_2f_el_no_flank*`, `netmhciipan_4_3k_static_*`) so multiple releases and flanked vs. unflanked runs compare side-by-side without colliding, and kept `_ba_no_flank` at `float32` under `--float-precision float16`.
    - Fixed a bug in `_assign_canonical_prediction_fields()` where piggybacked `pMHC_presentation` rows from `-BA` runs could overwrite `*_ba` / `*_ba_pr` on `netmhcpan*-ba` and `netmhciipan*-ba`, and propagated manifest flank radii into `_left_join_context_table()` and `report.py` context matching.
    - Extended `_evaluate_archive_rankings()` and `topiary/proteome/report.py` (`detect_proteome_columns()`, `_load_archive_as_best_allele_wide()`) to recognize release-specific and `-no-flank` NetMHCpan/NetMHCIIpan columns and alias a single unambiguous pinned release to `netmhcpan` for built-in ranking presets.
  - Bumped `mhctools>=4.52.36` in `pyproject.toml` and `tests/check_distributions.py`.

## 6.61.0

- Add scientific proteome diagnostic report mode (`topiary proteome-report` and `predict-proteome --report`, #979):
  - **New `topiary/proteome/report.py` (`mhcgnomes`-backed, optional `topiary[report]` extra)**:
    - `generate_proteome_report()` returning `ProteomeReportResult` with paths to a multi-page `proteome_report.pdf`, independent 300-DPI single-panel `figures/*.png` (never multi-panel grids), and `proteome_report_summary.json`.
    - Supports both normalized `ProteomeArchive` directories (streamed one allele file at a time in `O(N_contexts)` RAM, falling back to remaining active alleles after LOH exclusion) and flat Parquet/TSV/CSV prediction tables (with PyArrow schema column projection for low-memory reading and automatic best-allele collapse on long materialized tables).
    - Operates in both **MS-validated mode** (functional MHC LOH allele-depletion audit, non-binder and full-tryptic carryover QC, germline vs. LOH-aware raw and prevalence-matched AUPRC / AUROC / Top-k precision / CTA AUPRC scoreboard, pairwise predictor Top-1% Jaccard concordance heatmap, Cysteine/Methionine/hydrophilicity/P1 basic bias audit, expression stratum recovery, and top-20 ranked candidates) and **prediction-only mode** (per-allele strong-binder load, peptide length distribution, predictor concordance, chemistry bias, expression distribution, and top-20 candidates).
    - Pure NumPy exact metrics (`compute_average_precision()`, `compute_auroc()`, `compute_precision_at_k()`) with no `scikit-learn` dependency.
  - **CLI & pipeline integration (`topiary/cli/proteome.py`, `topiary/cli/script.py`, `topiary/proteome/pipeline.py`)**:
    - Added `topiary proteome-report <archive_or_table> --output-dir <dir>` CLI subcommand (`--sample-id`, `--ms-col`, `--exclude-alleles`, `--auto-loh` / `--no-auto-loh`, `--target-prevalence`, `--top-k`, `--dpi`).
    - Added `--report` / `--report-dir` to `topiary predict-proteome` and `report=` / `report_dir=` to `predict_proteome()` and `predict_cell_line()` (auto-writing into `<archive>/report/` and recording report artifact paths in `manifest.json["report"]`).
  - Added `report = ["matplotlib>=3.8", "reportlab>=4.0"]` optional extra in `pyproject.toml`.

## 6.60.0

- Add functional MHC LOH auditing, tryptic carryover QC, allele exclusion/weighting, and v2 LOH-aware proteome ranking presets (#978):
  - **New `topiary.proteome.qc` module (exported from `topiary` and `topiary.proteome`)**:
    - `audit_allele_depletion()` and `AlleleDepletionRecord`: `mhcgnomes`-backed per-allele Top-0.1% strong-binder MS recovery audit across human HLA and non-human MHC loci (mouse H2, canine DLA, etc.) on both wide and materialized long tables, flagging severely depleted alleles (`< 8%` best HLA-A/B and `<= 32%` same-locus sister allele at `TPM >= 10`) with 9-mer P2/P9 anchor motif summaries.
    - `audit_tryptic_contamination()` and `TrypticQcSummary`: quantifies non-binder (`%Rank > 5%`) and full-tryptic (preceding `K`/`R` + C-terminal `K`/`R`) MS carryover with top non-binder source gene counts.
    - `mask_loh_alleles()`, `allele_locus()`, `normalize_excluded_alleles()`, and `parse_allele_weights()`: canonicalize excluded alleles and per-allele weights via `mhcgnomes` and mask LOH alleles to non-binder values while keeping the full candidate denominator intact.
  - **`--exclude-alleles` and `--allele-weights` across Python & CLI**: supported in `materialize_sample_table()`, `ProteomeArchive.materialize_sample_table()` / `.sample()` / `.cell_line()`, `plan_proteome_run()`, `predict_proteome()`, `load_proteome_run_spec()`, and `topiary predict-proteome`. Automatically runs MS allele depletion and tryptic carryover QC into `manifest.json["qc"]` when Hitlist MS ligands are attached.
  - **v2 LOH-aware `RANKING_PRESETS` (`topiary/proteome/pipeline.py`)**: updated `open-source-default` to symmetric 50/50 `MHCflurry` x `MHCPrime` + `Pepsickle` (`clip(0.05, 1.0) ** 0.15`) + synthesis; added `open-source-3model` (43/43/14 + `BigMHC EL`), `explicit-cysteine-rescue` (cysteine-gated 50/50 `NetMHCpan BA`), `three-model-equal` (equal 1/3 `MHCflurry`/`MHCPrime`/`HLApollo` + `Pepsickle`), and `pan-mammalian` (50/50 `MHCflurry`/`NetMHCpan EL` + `Pepsickle`), keeping `NetMHCstabpan` excluded from defaults; updated `_evaluate_archive_rankings()` to emit allele-free `pepsickle` `antigen_processing` rows cleanly for `peptide_view(processing['pepsickle'].score)`.

## 6.59.0

- Optimize predictor pipeline, `peptide_occurrences`, `evidence`, fragments, and `protein_synthesis` (#982):
  - **Deferred WT & self-nearest scoring + identical-WT score reuse (`topiary/predictor.py`)**: defer `_maybe_predict_wt_peptides`, `_maybe_attach_self_nearest`, and `_maybe_predict_self_nearest` past `filter_by` (and apply `only_novel_epitopes` up front when no population transform is present) whenever `filter_by` does not reference `wt_*` or `self_nearest_*`, while preserving empty-frame schemas; reuse primary scores directly when WT peptide and model-relevant flanking context match the mutant identically; pass exact `windows` to window-capable models during WT scoring; vectorize `_filter_wt_rows_to_baseline_context`; and skip redundant normalization in `_predict_raw_for_model` after `predict_protein_windows()`.
  - **Eliminated `iterrows()` & vectorized protein validation (`topiary/_predictor_frames.py`, `topiary/protein_predictions.py`)**: remove unconditional `predictions.iterrows()` in `from_predictions()` when `allele_set` is not callable; replace double `to_dict("records")` loops in `validate_protein_predictions()` with deduplicated coordinate/flank checks and vectorized kind/allele/scope validation.
  - **Optimized `predict_peptide_occurrences()` (`topiary/peptide_occurrences.py`)**: ignore flanks for flank-blind models, vectorize `_validate_partition_predictions()` per kind instead of O(N_peptides) groupby, replace `frame.iterrows()` in `_prepare_occurrence_context()`, and validate/prepare the occurrence frame once across `Panel` leaf steps.
  - **Vectorized cross-sample evidence pooling, shallow copies, fragment pre-dedup, and cached synthesis lookup (`topiary/evidence.py`, `topiary/protein_fragment.py`, `topiary/protein_synthesis.py`)**: vectorize `_single_sample_evidence_rows()` and `aggregate_evidence_across_samples()` with integer group codes (`ngroup()`, `np.minimum.at`/`np.maximum.at`, `np.bincount`, `np.add.at`) and shallow Pandas 3 CoW copies; deduplicate repeated multi-allele/multi-kind raw rows before `stated_values()` in `fragments_from_dataframe()`; memoize `_split_transcript_id_and_version()`; and compute a single peptide indexer across all attached columns in `attach_protein_synthesis_rate()`.

## 6.58.0

- Vectorize policy evaluation, wide conversion, DataFrame fingerprinting, and ranking DSL evaluation (#985):
  - **Vectorized `select_policy_representatives()` & lean policy metadata (`topiary/policy_evaluation.py`)**: replace per-group Python `groupby`/`sort_values` loops and JSON `_key()` hashing with a single `ngroup()` pass, vectorized `duplicates="error"` conflict check, single stable sort, and exact first-seen group-order tie-break preservation; read criterion decisions column-wise in `_partition_decisions()`; stop duplicating every occurrence row as JSON dicts inside `evidence.extra["policy_evaluation"]` (eliminating multi-GB RAM and header bloat while preserving exact `replay_selection_policy()` behavior).
  - **Vectorized `evaluate_selection_criteria()` (`topiary/criterion_evaluation.py`)**: compute criterion `status` and `reason` arrays via NumPy masks (`np.select`) and build per-criterion chunks instead of per-row `.iloc[i]` Python loops and repeated `index.to_frame().to_dict("records")` allocations.
  - **Grouped native-dtype scatter `to_wide()` & empty-slice `concat_frames()` (`topiary/wide.py`)**: replace object-dtype `melt` + `pivot_table` with `(model_key, kind_short)` slot factorization and direct native `float64`/`boolean`/`object` column scatter; deduplicate `(method, version)` pairs before checking collisions; run metadata conflict checks only on duplicated slots; and determine `concat_frames()` common dtypes on 0-row slices.
  - **Per-column `_dataframe_fingerprint()` & fast `combine_predictions()` (`topiary/result.py`)**: hash each column independently into an order-sensitive `blake2b` digest so a single list/dict column no longer triggers full-frame `df.astype(str)`; skip redundant `.to_long()` copies on already-long inputs; and fast-path duplicate and complete-coverage checks before formatting error diffs.
  - **Integer-code DSL fast paths & deduplicated `combine_sources()` hashing (`topiary/ranking/context.py`, `fields.py`, `base.py`, `population.py`, `topiary/candidates.py`)**: add `_prediction_field_values_by_codes()` (`np.bincount` single-row scatter + `np.minimum.at`/`np.maximum.at` conflict check), `(kind, method, version)` subset caching with single-method/single-version short-circuits, `ctx.first_row_positions()` / `row_group_codes()` across `Field`/`Column`/`Includes`/`IsIn`/`Len`/`Count`/`OrdinalRank`, cached unique-value `_one_sample()`, and deduplicated SHA-256 / tuple-based conflict checks in `combine_sources()`.

## 6.57.0

- Accelerate `SelfProteome`, `self_evidence` / `self_binding`, amino-acid encoding, and peptide properties (#983):
  - **Vectorized ASCII-LUT `encode_amino_acids()` (`topiary/amino_acids.py`)**: encode uniform-length ASCII peptide sequences through a read-only 256-entry `int8` lookup table via `np.frombuffer`, preserving exact mixed-length/non-ASCII fallback semantics (>100x faster on large peptide arrays).
  - **Deduplicated & exact-match-short-circuited `SelfProteome.nearest()` (`topiary/self_proteome.py`)**: deduplicate queries by uppercase sequence across both same-length and 1-aa indel passes, resolve exact self matches in O(1) (preserving AA21 selenocysteine `U` distance `15` and Hamming tie-breaking), skip empty indel hash-set loops, cache per-length `n_unsupported` counts, batch Ensembl protein-to-gene/transcript resolution into one SQLite query in `_iter_ensembl_proteins()`, and intern repeated gene/transcript IDs in `_build_index()`.
  - **Exact 1-edit neighborhood & pigeonhole seed indexing (`topiary/self_evidence.py`, `topiary/self_binding.py`)**: replace O(Q x N) full-proteome scans in `match_candidates()` with exact O(L x 21) 1-edit neighborhood lookup (`max_mismatches=1` / `max_edits=1`) and exact `(radius + 1)` pigeonhole block / k-mer seed indexing (`max_mismatches>=2` / `max_edits>=2`), preserving exact candidate sets and reference insertion order while eliminating double `_evidence_records()` validation in `binding_evidence()`.
  - **Factorized peptide property evaluation (`topiary/properties.py`)**: deduplicate unique peptides via `pd.factorize` with single-pass string validation in `_series_property()` and share one factorization across all requested columns in `add_peptide_properties()`.

## 6.56.0

- Optimize allele canonicalization, MHC scope resolution, `CachedPredictor`, and table serialization (#984):
  - **Memoized allele parsing & MHC scope (`topiary/alleles.py`, `topiary/ranking/context.py`)**: add bounded `@lru_cache` fast paths for `parse_allele`, `canonical_allele_name`, species validation, and `prediction_mhc_scope` while preserving exact error messages and once-per-process expression-caveat logging (`log_allele_caveat_once`).
  - **Public scalar `row_mhc_dependence()` (`topiary/ranking/kinds.py`, `topiary/__init__.py`)**: resolve per-row MHC dependence without allocating a 1-row `pd.DataFrame([row])`, replacing all four hot-loop DataFrame allocations across `CachedPredictor._row_mhc_scope`, `_cached_coverage._prediction_dependence`, `TopiaryPredictor._mhc_scope_series` (with per-call scope deduplication), and `self_evidence._evidence_records`.
  - **Columnar `CachedPredictor` lookups, single-pass protein scans, incremental fallback indexing, and vectorized MHCflurry explosion (`topiary/cached.py`, `_cached_parsers.py`)**: replace full-cache `self._df.to_dict("records")` materialization in `_lookup_by_prefix` with zero-copy column-array indexing; remove redundant full scans in `predict_proteins_dataframe` when `fallback=None` or all peptides are already covered; eliminate the DataFrame round-trip in `_scan_cached_occurrences`; incrementally insert novel keys into `_index`/`_prefix_index` in `_fallback_resolve`; avoid redundant re-normalization and throwaway per-shard indices in `concat` and `from_directory`; and vectorize `_explode_mhcflurry_kinds`.
  - **Zero-copy model metadata scanning & flat-list JSON memoization (`topiary/io.py`)**: project only `prediction_method_name`/`predictor_version` in `_models_from_long_rows` (eliminating double full-DataFrame `dropna()` deep copies in `_prepare_write_frame_and_metadata`) and memoize small flat/1-level nested lists (such as `target_intervals`) in `_encode_json_column`.

## 6.55.3

- Fix correctness bugs across predictors, `SelfProteome`, alleles, peptide properties, `CachedPredictor`, Isovar/fragments, evidence, `protein_synthesis`, and I/O (#980):
  - **Mixed-`mhc_dependence` `Panel` & baseline WT context (`topiary/predictor.py`, `_predictor_specs.py`, `protein_inputs.py`)**: stamp `prediction_mhc_dependence` per leaf step in `predict_panel_proteins`, attach `allele_set` only to `haplotype` rows in `_attach_allele_set`, prefer row-level `prediction_mhc_dependence` in `_mhc_scope_series`, handle `mhctools.Panel` peptide-length bounds in `model_accepts_peptide_length`, compare WT baseline flanks case-insensitively, and reject empty `n_flank`/`c_flank` on internal baseline sites when a positive flank limit is declared.
  - **`SelfProteome`, alleles, and peptide properties (`topiary/self_proteome.py`, `alleles.py`, `ranking/kinds.py`, `properties.py`)**: return the documented empty schema from `SelfProteome.nearest([])`, tie-break equal BLOSUM62 distances by lower Hamming distance so exact selenocysteine (`U`) self matches beat 1-mismatch neighbors while preserving `self_nearest_blosum_distance == 15`, normalize semicolon-separated Class II pairs (`HLA-DQA1*01:01;DQB1*06:02`) across allele metadata helpers, strip unstated entries in `format_allele_set`, uppercase inputs in `properties.py`, add selenocysteine (`U`) mass, and return `NaN` (never negative) molecular weight on unknown residues (`X`).
  - **`CachedPredictor` & Parquet/TSV I/O (`topiary/cached.py`, `_cached_identity.py`, `io.py`)**: route `CachedPredictor.save` / `from_topiary_output` `.parquet` paths through `topiary.io.{to,read}_parquet` so `peptide_input` and empty `{}` `measurement_context` round-trip cleanly; reject absent flank columns when `prediction_flanks_supplied=True`; canonicalize `allele_set` token order in `_allele_set_key`; preserve valid `"NAN"` / `"NAT"` peptide sequences; deduplicate and conflict-check fallback merges; skip leading `#` metadata comment lines in `from_tsv(..., columns=...)`; and JSON-encode mixed `str`/`float` object columns in `to_parquet`.
  - **Isovar, fragments, evidence, `protein_synthesis`, and occurrence validation (`topiary/io_isovar.py`, `protein_fragment.py`, `evidence.py`, `_predictor_frames.py`, `protein_synthesis.py`, `self_binding.py`, `peptide_occurrences.py`)**: propagate `gene_id` in `nc_orf_fragments_from_isovar_result`, accept generic `Mapping` expression tables in `fragments_from_orf_annotations`, materialize single-pass `variants` iterators when `nc_orf_catalog` is set, unify DNA-only `log2_translation_efficiency` averaging with equal-TPM and `ln` scales, parse string booleans and non-integral UTR/CDS sizes safely in `protein_synthesis.py`, exempt sequence columns from `NULL_TEXT` (`"NAN"`/`"NAT"`) stripping and validate `rna_evidence_subject` in `fragments_from_dataframe`, shift `rna_assembled_interval` and guard `fusion_junction_position=None` in `window_around_targets`, preserve non-conflicting pre-existing `rna_evidence_subject` in `attach_rna_evidence_columns`, detect upstream stop codons in `_clip_aligned_window`, reject expression column collisions in `_attach_expression_data`, normalize `int`/`float` equality in `self_binding._measurement`, and reject blank returned flanks on rows claiming `prediction_flanks_supplied=True` when positive flank limits are declared in `_validate_partition_predictions`.

## 6.55.2

- Fix ranking DSL, policy evaluation, and wide-table correctness bugs (#981):
  - **`default_versions` per-method filtering (`topiary/ranking/fields.py`)**: apply configured default versions per `(kind, method)` so unrelated methods in the same frame are preserved and multi-method maps returned by `resolve_default_versions(df)` resolve cleanly without raising `Ambiguous`, and strip whitespace in version-ambiguity comparisons.
  - **`BinOp.eval` boolean arithmetic (`topiary/ranking/ops.py`)**: coerce NumPy `bool` and pandas nullable `boolean` operands to `float` on binary arithmetic so `(cond1) + (cond2)` counts hits (`2.0` instead of `True`), `(cond1) - (cond2)` succeeds, and nullable booleans under `preserve_unknown=True` convert cleanly (`pd.NA` -> `NaN`).
  - **`Comparison._auto_aggregate` per-method evaluation (`topiary/ranking/ops.py`)**: evaluate directional multi-method filter comparisons per method before OR-reducing so LHS values from method A are never compared against RHS values from method B (preserving exact 3-valued semantics under `preserve_unknown=True`).
  - **`evaluate_selection_policy` `score_ctx` scope (`topiary/policy_evaluation.py`)**: restrict declared `alleles=` in `score_ctx` to retained groups so filtered-out allele groups are never re-injected into `raw_score` or population transforms (`zscore`, `population_quantile`).
  - **`PeptideView._overlay_named` NaN-safe indexing (`topiary/ranking/fields.py`)**: use `ctx.group_index.get_indexer(...)` instead of Python dict lookups so allele-restricted values are preserved when group keys contain `NaN` (e.g. `peptide_offset=NaN`).
  - **`~Column(...).includes(...)` De Morgan negation (`topiary/ranking/base.py`)**: negate after `.groupby(...).any()` (not per row) and mark unstated values unknown via `stated_values()` under `preserve_unknown=True`.
  - **`select_policy_representatives` final tie-breaking (`topiary/policy_evaluation.py`)**: retain `policy.ranking_by` tie-breakers in the final candidate sort and invert tie-break directions under `duplicates="worst"`.
  - **Projected allele groups (`topiary/ranking/base.py`, `population.py`)**: read group-key levels directly from `ctx.group_index` in `IsIn`, `Len`, `Count`, `PeptideProperty`, and `ZScore(by=Column(...))` so projected allele groups without backing rows evaluate accurately.
  - **`to_wide` blank-version collision & duplicate row stitching (`topiary/wide.py`)**: ignore unstated blank/null versions when detecting version collisions and deduplicate `(group, model, kind)` rows before pivoting so fields are never stitched across duplicate rows.
  - **Validation hardening**: reject invalid `sort_direction` strings in `_resolve_sort_direction()`, use `sd == 0` and `_missing_column_error` in `ZScore`, reject `bool` constants in `FillMissing`, and redetect `form` when slicing columns in `TopiaryResult.__getitem__`.

## 6.55.1

- Fix `ty check --error-on-warning` failure at `topiary/proteome/storage.py:424` when optional `topiary[cloud]` (`modal`) is installed by validating `target.bucket_or_volume` is a non-empty `str` before calling `modal.Volume.from_name()` (#975).
- Fix stale cached `TopiaryResult.wide_df` / `TopiaryResult.long_df` row ordering after in-place sorting of the active DataFrame by replacing the commutative `.sum()` in `_dataframe_fingerprint()` with an order-sensitive `blake2b` digest over the contiguous `uint64` row-hash buffer (#966).
- Preserve CSV/TSV headers unambiguously when the first header field would otherwise start with `#` (for example `#id`, `  #id`, `#topiary_version=...`, or a TSV with `index=True` whose first data column begins with `#`) by quoting field 0 on write in `_write_delimited()` and CLI `write_outputs()`, preventing `_read_delimited()` from mistaking the header for a metadata comment and dropping the first data row (#965).
- Add `--ci-verified` support to `./deploy.sh` via `scripts/check_ci_verified.py` to verify that `HEAD` (or an exact `HEAD^{tree}` squash-merged PR commit) already passed GitHub Actions `Tests`, avoiding redundant local full-suite re-runs during release deploys.

## 6.55.0

- Reorganize and streamline the `topiary` CLI for readability, consistent biological terminology, and reduced flag clutter (#973):
  - **Automatic matched-normal DNA comparison**: remove `--compare-normal-dna`; passing both `--germline-vcf` and `--output-variants` on genomic variant runs now always includes `normal_dna_status` and `normal_dna` automatically.
  - **Model-agnostic translation initiation flag**: replace `--assess-initiation`, `--titer`, and `--titer-weights-dir` with a single `--translation-initiation [{noderer,titer}]` option (defaulting to fast Noderer 2014 + Kozak + scanning-flux competition; pass `--translation-initiation titer` for optional experimental TITER scoring using `ORFDATA_TITER_WEIGHTS_DIR` or the local `orfdata` cache), aligned with Varcode's `translation_start_sites()` and `openvax/orfdata#270`/`#273`.
  - **Unified proteasome regime/weight control**: merge `--immunoproteasome-weight` into `--proteasome-regime`, which now accepts either a named regime (`constitutive`, `mixed`, `immunoproteasome`) or an explicit numeric blend weight in `[0, 1]`.
  - **Discovery subcommands and output aliases**: add import-light `topiary list-predictors` (categorized by MHC Class I, MHC Class II, Antigen Processing & Composites, Immunogenicity/Foreignness/PK, and Legacy/Version Aliases) and `topiary list-columns` subcommands, surface `predict-proteome`, `list-predictors`, and `list-columns` at the top of `topiary --help`, condense `--predictor`'s 60+-model inline help wall into a concise summary, and add `--output` / `--output-sep` canonical aliases alongside `--output-csv` / `--output-csv-sep`.
  - **Pipeline-ordered `topiary --help` groups**: reorganize 18 scattered sections into clean workflow-ordered groups (eliminating 1-flag orphan groups and 28-flag catch-alls, unifying Expression with `--cancer-type`, Self-Proteome Exclusion with Nearest-Self, Variant Audit with Translation Initiation, and collapsing Isovar's three reconstruction groups into a single `RNA Assembly (Isovar, --bam only)` section) while suppressing deprecated/duplicate upstream aliases (`--mhc-epitope-lengths`, `--mixmhcpred-python`, `--skip-errors`) from `--help` without breaking scripts that pass them.

## 6.54.0

- Add pre-flight time/cost/storage estimation, `--max-cost-usd` budget caps, `--pilot` 1-shard live calibration, persistent progress/HTML dashboards, and `--spec` replay to `topiary.proteome` / `topiary predict-proteome` (#963):
  - **Two-layer pre-flight estimator (`topiary/proteome/scheduling.py`, `planning.py`)**: attaches calibrated Layer-1 empirical priors (`throughput_pairs_per_sec_gpu`, `throughput_pairs_per_sec_cpu`, `cold_start_seconds`, `bytes_per_row_zstd`, `min_vram_gb`, `scales_with_alleles`) to `PredictorCapability` and combines them with Layer-2 `runplz.prices.list_prices()` (bundled Modal + GCP rates), versioned `runplz.performance.Workload` descriptors (`topiary-<predictor>-v<ver>`), and `runplz.planning.plan_call()` + `summarize_plans()` on cloud backends. `--dry-run` and `--dry-run-json` render a wave-by-wave table (`Wave | Predictor | Units | Hardware | Shards(Conc) | Wall(m) | Compute($) | GiB | Xfer($)`) plus totals and an explicit warning when no `--prefilter` is configured on sweeps exceeding 10M pairs.
  - **Budget guardrails (`--max-cost-usd`) and live calibration (`--pilot`, `--pilot-shards`, `--yes`)**: aborts cleanly before launch when the conservative upper-bound total USD exceeds `max_cost_usd` (and halts between waves if accrued spend exceeds the cap); `--pilot` runs calibration shard(s) per wave, measures actual wall seconds, `pairs/s`, peak RSS/VRAM, and compressed ZSTD bytes/row, prints the calibrated full-run ETA/USD projection (`PilotCalibrationReport`), writes `pilot_report.json`, and requires confirmation (or `--yes`) before launching the full sweep.
  - **Live progress tracking, shared receipt ledger, HTML dashboards, and `--spec` replay (`topiary/proteome/dashboard.py`, `execution.py`, `pipeline.py`)**: writes top-level `plan.json`, `progress.json`, append-only `progress.jsonl` (recording `wave`, `predictor`, `allele`, `shard`, `n_rows`, `wall_seconds`, `est_usd`, `hw`, `bytes_written`, `sha256`), self-contained `dashboard.html`, and optional `runplz_timeline.html` (via `runplz.dashboard.render()` when `runplz.monitor.group_status(group_id)` tracks active jobs), syncing them to cloud URIs for cross-machine `--status <archive_uri>` inspection; adds `load_proteome_run_spec()`, `predict_proteome_from_spec()`, and CLI `--spec <plan.json|manifest.json|run.yaml>` replay with CLI flag overrides.

## 6.52.0

- Upgrade `topiary.proteome` / `topiary predict-proteome` cloud execution onto a concurrent 4-stage `runplz` DAG with native cloud storage URIs, target-duration sharding, retries, small-job local fast-path, and detached run tracking (#964):
  - **Native cloud & shared storage URIs (`topiary/proteome/storage.py`)**: accept `s3://`, `r2://`, `gs://`, `b2://`, `shared://`, and `modal://` URIs alongside local directories for `--output-dir` / `output_dir`, with `--storage-profile`, `--endpoint-url`, and `--local-staging-dir`. Stages read-only input context shards and DTU tarballs via `runplz.storage.volume(runplz.storage.ref(...), access="ro", mode="stage")`, publishes shard outputs directly from workers via `runplz.storage.output(...)` (marking raw prefilter shards `retention="ephemeral"` unless `--keep-prefilter-scores` is set), and surfaces `runplz.storage.planning.plan_transfers()` cross-region egress warnings during planning.
  - **Small-job local fast-path (`should_use_local_fast_path`)**: when `backend="auto"`, small somatic/test runs (`< 50,000` units and `< 90s` estimated local runtime on detected CUDA/MPS/CPU) stay in-process via `mhctools.hardware` to avoid cloud cold-start latency, while explicit cloud backends (`--backend modal|gcp|aws|brev|...`) always dispatch remotely.
  - **Concurrent 4-stage `runplz` DAG (`dispatch_runplz_dag`, `build_runplz_wave_specs`, `write_context_shards`)**: writes deterministic Stage 0 context shards under hidden `.work/contexts/` (length-bucketed for high-fanout CPU waves), dispatches Stage 1a 10k reference calibration concurrently via `fn.spawn()` + `runplz.gather()` and Stage 1b remote adaptive prefiltering via `fn.map()`, runs Stage 2 independent heterogeneous GPU and CPU waves concurrently via `fn.map(..., max_concurrency=..., return_exceptions=True)` with `runplz.Retries(max_retries=3, memory_multiplier=2.0, timeout_multiplier=1.5)` OOM/timeout escalation, target-duration sharding (`--target-shard-minutes`, 250k–1M items/shard on GPU waves vs. 25k–50k `(allele_group, length_bucket, chunk)` on high-fanout CPU waves), optional `--colocate-pepsickle-on-gpu`, VM worker-pool reuse (`app.reuse_workers()`) on `gcp`/`aws`/`brev`, and Stage 3 per-allele compaction + `.work/failed_shards.json` accounting so `--resume` finishes only missing/failed shards.
  - **Detached execution & status inspection (`--detach`, `--status <archive_uri>`, `--reattach`, `inspect_proteome_status`, `format_proteome_status`)**: submit long cloud sweeps without blocking a laptop session, inspect completed alleles/predictors, failed shards, and `runplz.monitor.group_status(group_id)` from any machine, and reattach via `runplz.reattach()`.
- Remove hardcoded internal benchmark cell-line cohorts and aliases (`CELL_LINE_ALLELES`, `seqc2`, `colo-hcc`, `colo829-hcc1395`, `nut-carcinoma`, `benchmark-cell-lines`) from `topiary/proteome/alleles.py` and decouple general population panels (`broad-human-class1` = 100 global Class I alleles; `broad-human` = 127 global Class I + II alleles) from internal experiments (#969). Public cell lines and strains resolve strictly from `hitlist.mhc_genotypes` (with public reference RNA expression from `hitlist.line_expression` / `oncoref` HPA+CCLE), and custom sample/cell-line cohorts load cleanly from declarative YAML/JSON/TSV/CSV configs via `load_sample_genotypes_file()` / `--samples-file`.

## 6.51.0

- Scale `topiary.proteome` / `topiary predict-proteome` to broad multi-species, multi-class, and 100+ allele whole-proteome sweeps with immutable per-allele ZSTD Parquet storage, curated allele panels, planning-time compatibility routing, multi-model adaptive per-allele screening, and additive somatic overlays (#962):
  - **Immutable per-allele ZSTD Parquet archive (schema `topiary.proteome_archive.v2`)**: replace monolithic read-modify-write `pmhc/<predictor>.parquet` files and in-RAM `contexts x alleles` cross-joins with streaming per-allele writes to `pmhc/<predictor>/<SAFE_ALLELE>.parquet` using ZSTD compression, `BYTE_STREAM_SPLIT` float encoding, dictionary-encoded categorical columns, configurable `--float-precision float32 | float16 | float64` (keeping nM affinities and logits `>= float32`), optional `--compact-ids` (`uint32` `context_id` transparently restored by `ProteomeArchive.pmhc()` and `materialize_sample_table()`), O(1) allele-level resume that never touches existing allele files, per-allele streaming `materialize_sample_table()` with early `gene_ids` / `context_sources` / `only_mutants` pushdown, and full backward read compatibility for v1 monolithic archives.
  - **Curated MHC allele panels, general cell-line HLA + RNA expression, Hitlist DIA MHC ligands, cross-archive reuse, and joint haplotype mode (`topiary/proteome/alleles.py`, `execution.py`, `archive.py`, `pipeline.py`)**: add `predict_cell_line()`, `describe_cell_line()`, `resolve_allele_panels()`, `list_allele_panels()`, `resolve_cell_line_profile()`, `list_cell_lines()`, `load_cell_line_expression()`, `lookup_hitlist_cell_line_ms_studies()`, `load_hitlist_cell_line_ligands()`, `ProteomeArchive.cell_line()` / `.sample()` / `.hitlist_ligands()` / `.provenance`, `alleles.parquet`, `samples.parquet`, `hitlist_ligands.parquet`, and CLI flags `--allele-panels`, `--list-allele-panels`, `--cell-lines`, `--list-cell-lines`, `--describe-cell-line`, `--haplotype-mode`, `--no-cell-line-expression`, `--reuse-archives`, `--attach-hitlist-ligands`, `--hitlist-bundle`, and `--hitlist-acquisition-modes`. Delegates cell-line and strain HLA typing to `hitlist.mhc_genotypes` (39 curated human/mouse cell lines + 17 inbred/transgenic strains) plus Topiary's 6 verified benchmark lines (`COLO829`, `HCC1395`, `TC-797`, `PER403`, `10-15`, `14169`), resolves reference cell-line linear gene TPM via `hitlist.line_expression` and `oncoref` HPA/CCLE (`hpa_cell_line_rna`, 1,206 lines), attaches observed Hitlist DIA/DDA MS MHC ligands (or records honest `bundle_not_built` provenance + curated DIA study PMIDs), reuses existing per-allele `pmhc/`, `processing/`, and matching-genotype `haplotype/` Parquets across archives and duplicate-genotype samples before computing only missing rows, and enforces `presentation_allele_mode="per_allele"` on `pmhc/` while storing joint haplotype predictions in `haplotype/<predictor>/<SAFE_SAMPLE>.parquet`.
  - **Planning-time `Predictor x Allele` compatibility, multi-length Class I/II routing, and broad customizable presets (`topiary/proteome/planning.py`)**: add `build_allele_compatibility_matrix()`, `--strict-alleles`, species-aware `Pepsickle(human_only=(species == "homo_sapiens"))`, HLA-C coverage warnings for `NetMHCstabpan`, separate `--class1-lengths` / `--class2-lengths` routing, `--flank-length auto` promotion to the max required model flank radius, biological role labels in dry-run plans, broad `proteome-open`, `proteome-full`, and `class2-open` presets (auto-pruning unused MHC classes), and `--add-predictors` / `--exclude-predictors` overrides.
  - **Multi-model adaptive per-allele union screening (`build_adaptive_prefilter`)**: keep exhaustive scoring as default (`prefilter=None`) while adding opt-in `--prefilter-predictors ... --prefilter-max-rank 5.0 --prefilter-scope per-allele | per-peptide` so slow downstream models score only each allele's union of passing candidates (plus protected mutants and `--always-include-peptides`) while unscreened MHC classes remain exhaustive and allele-independent processing models run strictly once.
  - **Additive somatic mutation & custom proteoform overlays (`topiary/proteome/corpus.py`)**: compose `--extra-variants` (VCF/MAF/`VariantCollection`/`ProteinFragment`), `--extra-proteins` (FASTA/dict), and `--extra-peptides` on top of any reference proteome in one invocation with `context_source`, `is_mutant`, `matches_reference_proteome` self-proteome check, unconditional `always_include=True` prefilter protection, and automatic wildtype-transcript translation efficiency inheritance.

## 6.50.1

- Preserve the allele dimension in `materialize_sample_table()` whenever allele-specific `rankings.parquet` rows are joined — including when `include_pmhc=False` or no pMHC tables exist — filtering cleanly by `alleles=` and sorting observed alleles deterministically so output never depends on Parquet row order, and raising `ValueError` in `_left_join_context_table()` instead of silently collapsing multiple alleles (#959).
- Make `ProteomeArchive` readers (`rankings()`, `processing_predictors()`, `pmhc_predictors()`) respect `manifest.json` when present, clear prior archive artifacts cleanly on `resume=False` (and overwrite rather than merge predictor Parquets in `run_predictor_local(..., resume=False)`), unlink stale `rankings.parquet` when `rank_expr=None` under both `resume=False` and `resume=True`, and record a corpus SHA-256 fingerprint in `manifest.json` so changed-corpus `resume=True` runs invalidate stale `calibration/*.parquet` files and refit calibrated predictors cleanly (#960).
- Fix row-index alignment in `_evaluate_archive_rankings()` so `evaluate_scores()` values map directly onto `eval_df` / `flat` rows before deduplicating by group keys instead of looking up group tuples in a `RangeIndex` (which previously yielded all-`NaN` `rank_score` values).

## 6.50.0

- Add the whole-proteome multi-model presentation, antigen processing, translation efficiency, and RNA expression pipeline (`topiary.proteome` and `topiary predict-proteome`, #956):
  - **Stage 1 (`topiary/proteome/corpus.py`)**: species-general corpus resolution (`load_proteome_corpus`) across Ensembl releases (`pyensembl` bulk SQLite CDS queries stripping FASTA `.version` suffixes for complete protein-to-transcript provenance), optional `orfdata` ncORFs/viral catalogs, custom FASTA/GTF proteomes, sequence mappings, and pre-extracted somatic `--input-peptides` tables; deterministic `seq_id` deduplication; and memory-bounded per-length lossless multi-context flank extraction (`extract_peptide_contexts`) with non-standard amino-acid audit counts and deterministic 10,000-peptide reference sampling (`sample_reference_peptides`).
  - **Stage 2 & `protein_synthesis` cross-species transfer**: extend `predict_orfdata_translation_weights()` with `model_mode="auto"|"simple"|"joint"` (defaulting to single-species `simple` on human/mouse and `joint` human+mouse transfer with `transfer=True` on dog and other mammals), `weight_alpha` damping, and `orfdata 0.86.0` `orfdata.translation` submodule resolution; wire wildtype-transcript translation efficiency inheritance for `--input-peptides` somatic mode and paralog/isoform summing via `predict_protein_synthesis_rate()`.
  - **Stage 3 (`topiary/proteome/planning.py`, `topiary/proteome/execution.py`)**: declarative per-predictor capability envelopes (`resolve_predictor_capability` delegating to `mhctools.metadata.predictor_metadata`), multi-model presets (`MODEL_PRESETS`), planning-time `--accept-noncommercial` and DTU staging gates, single-pass multi-mode Pepsickle scoring, DeepTAP `<= 17` precursor overhang capping, Class I `min(pres_pr, ba_pr) <= max_rank` prefilter union across all distinct contexts + `--always-include-peptides`, label-blind candidate-allele masks, on-the-fly 10,000-peptide reference `%Rank` calibration (`calibration/*_ref10k.parquet`), and `runplz` conflict-free multi-wave cloud execution (`--backend auto | modal | brev | ssh | gcp | aws | slurm | docker | local`) falling back automatically to local `mhctools.hardware`.
  - **Stages 4–5 & CLI (`topiary/proteome/archive.py`, `topiary/proteome/pipeline.py`, `topiary/cli/proteome.py`)**: incremental atomic Parquet archive (`proteins`, `transcripts`, `peptide_occurrences`, `contexts`, `processing/*`, `pmhc/*`, `calibration/*`, `rankings`, `manifest.json`) with default `--resume` / incremental allele extension, `materialize_sample_table()` flat Parquet/TSV/CSV export, optional Topiary DSL ranking presets (`RANKING_PRESETS`), `cloud` optional extra (`runplz>=5.26.0`), `topiary predict-proteome` CLI with `--dry-run` / `--dry-run-json` and path-collision protection, and documentation in `docs/proteome.md`, `docs/cli.md`, `docs/api.md`, and `docs/technical-report.md`.

## 6.49.0

- Standardize the cross-repo abundance and protein synthesis rate API and vocabulary across `topiary.protein_synthesis` and `topiary.__init__` with explicit `ln_` / `log2_` / `linear_` scale prefixes, zero abbreviated `te` identifiers, and `_rate` on nascent synthesis flux distinct from steady-state MS `protein_abundance` (aligned with `openvax/orfdata#292`, `openvax/isovar#1044`, `openvax/isovar#1047`, `openvax/vaxrank#1376`, `pirl-unc/tsamerge#37`, `pirl-unc/oncoref#974`, `pirl-unc/tsarun#17`, and `pirl-unc/hitlist#1802`):
  - Rename `compute_protein_synthesis()` -> `predict_protein_synthesis_rate()`, `attach_protein_synthesis()` -> `attach_protein_synthesis_rate()`, `load_orfdata_translation_rate()` -> `load_orfdata_translation_table()`, and `n_translation_rate_{matched,missing}_transcripts` -> `n_translation_{matched,missing}_transcripts`, collapsing the separate per-scale translation kwargs into a single `transcript_translation=` input paired with optional `translation_units=` and `translation_column=` (auto-reading `units` from self-describing `orfdata` tables, auto-inferring from single-column canonical DataFrames, and refusing to guess on bare mappings).
  - Standardize emitted column and unit constants onto explicit scale prefixes and `_rate` flux naming: `LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN` (`"ln_translation_efficiency_residual"`), `LN_TRANSLATION_EFFICIENCY_COLUMN` (`"ln_translation_efficiency"`), `LOG2_TRANSLATION_EFFICIENCY_COLUMN` (`"log2_translation_efficiency"`), `PROTEIN_SYNTHESIS_RATE_COLUMN` (`"protein_synthesis_rate"`), `ALT_PROTEIN_SYNTHESIS_RATE_COLUMN` (`"alt_protein_synthesis_rate"`), `RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN` (`"relative_protein_synthesis_rate"`), `LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS` (`"ln_compositional_regression_residual"`, also accepting `orfdata 0.85.x` `"compositional_regression_residual"` on read), `LN_TRANSLATION_EFFICIENCY_UNITS` (`"ln_translation_efficiency"`), `LOG2_TRANSLATION_EFFICIENCY_UNITS` (`"log2_translation_efficiency"`), `LINEAR_TRANSLATION_RATE_UNITS` (`"linear_translation_rate"`, also accepting `"linear_rate"`), `RELATIVE_TRANSLATION_WEIGHT_UNITS` (`"relative_translation_weight"`), `LINEAR_MEAN_RIBOSOME_LOAD_UNITS` (`"linear_mean_ribosome_load"`, rejecting both `"linear_mean_ribosome_load"` and `"mean_ribosome_load"`), `DEFAULT_TRANSLATION_EFFICIENCY_ALPHA`, and `attrs["topiary_translation_efficiency_alpha"]`.
  - Add primary-source-verified base-*e* vs. base-2 transform dispatch: `ln_compositional_regression_residual` (`exp(score)` -> `relative_translation_weight` / `relative_protein_synthesis_rate` for RiboNN / SimpleTE), `ln_translation_efficiency` (`exp(alpha * score)` -> `translation_rate` / `protein_synthesis_rate` for UTR-LM TE heads, Cao-RF, and MTtrans Ribo-seq tasks), `log2_translation_efficiency` (`2^(alpha * score)` for classical Ribo-seq), and `linear_translation_rate` (direct linear `RPF / mRNA` or pulse-SILAC).
  - Default `odds_synthesis_expression()` and `inv_rank_synthesis_expression()` to `"protein_synthesis_rate"` in RNA mode.
- Raise minimum Isovar floor to `isovar>=2.36.2,<3` (incorporating `openvax/isovar#1043` shared homopolymer tail scanner and `openvax/isovar#1044` cross-library abundance handoff vocabulary).

## 6.48.4

- Harmonize Topiary with `isovar>=2.36.0,<3` (and `varcode>=15.21.9,<16`): migrate `scripts/osteosarc_rna_overlay.py`'s `POLICY` and the pinned historical `isovar 1.21.0` replay test in `tests/test_consumer_workflows.py` from removed `use_soft_clipped_bases=False` to Isovar 2.36.0's orthogonal `soft_clips="none"` (removing the obsolete `ISOVAR_1_122_0_DELTAS` splice-clip workaround now that strictly-aligned mode matches all 174 pinned osteosarc loci verbatim), subclass `isovar.ReadCollector` in the stub collector fixture, and update dependency floors, CI floor pins, distribution metadata checks, and docs (`openvax/isovar#1039`).
- Fix `ty` type-checking compatibility under NumPy 2.6.0 stubs in `topiary/evidence.py` (`np.isfinite` on float64 NumPy array) and `topiary/io.py` (plain `int` indexing into categorical `Index`).

## 6.48.3

- Add `"prediction_mhc_dependence"` to `_MEASUREMENT_FIELDS` in `combine_sources()` so multi-kind occurrences (e.g., per-allele `pMHC_affinity` + allele-free `antigen_processing`) keep a shared `source_observation_id` for `rank_candidates()` / `peptide_view()` (#913).
- Normalize reference protein sequences to uppercase in `SelfProteome._build_index()` and uppercase query peptides in `_check_indel_neighbors()` so soft-masked / lowercase FASTAs and indel queries agree with `encode_amino_acids()` without silent false negatives (#914).
- Normalize `species` via `pyensembl.normalize_species_name()` in `SelfProteome.from_ensembl(..., include="protected_tissues")` so `"homo_sapiens"` is accepted consistently with `"human"` (#915).
- Share `_mhc_scope_series()` across `_maybe_predict_self_nearest()` and `_maybe_predict_wt_peptides()` so haplotype `self_nearest_*` predictions join by declared genotype scope rather than raw deconvolved `allele` (#916).
- Drop `"peptide_input"` and `"peptide_inference_identity"` from comparator requests in `_attach_comparators()` so primary PTM metadata never crashes or corrupts unmodified `wt_peptide` scoring (#917).
- Derive `mutation_start_in_peptide` / `mutation_end_in_peptide` in `_add_legacy_mutation_columns()` from each fragment's actual `target_intervals` so pure-WT peptides between disjoint phased mutations stay null and overlapping peptides report only overlapping mutation bounds (#918).
- Normalize occurrence context and `peptide_input` on `checked` before reordering `Panel` outputs in `predict_peptide_occurrences()`, preventing multi-PTM `InvalidIndexError` crashes and restoring occurrence order when `peptide_offset` is omitted (#919).
- Add shared `iter_panel_leaf_steps()` / `model_alleles_for_kind()` and canonical `allele_set` comparison across `rescore_candidates()` and `TopiaryPredictor._attach_allele_set()` so `Panel` models and non-canonical `allele_set` strings work seamlessly for haplotype and single-allele predictors (#920).
- Filter `X`-containing `wt_peptide`s when `protein_x_policy="windows"` before calling whole-peptide epitope models in `_maybe_predict_wt_peptides()` (#921).
- Forward `windows=` to `_slice_candidate_occurrences()` in `_predict_raw()` when all models are whole-peptide epitope models so `only_novel_epitopes=True` skips non-novel windows before inference (#922).
- Compare peptides case-insensitively in `predict_protein_windows()`, `validate_protein_predictions()`, and `prediction_matches_protein_context()` so lowercase / soft-masked protein inputs do not crash uppercasing predictors (#923).

## 6.48.2

- Share `_component_protein_flank_lengths()`, `_predict_pepsickle_cleavage_windows()`, and `_is_pepsickle_nterm_cterm()` between `Class1Processing` and `MouseClass1Processing`: `MouseClass1Processing` now declares `(15, 15)` flanks when Pepsickle is active (matching `Class1Processing` and its 15-aa GRCm39 calibration), slices `X`-containing proteins to clean windows under `protein_x_policy="windows"`, detects real `Pepsickle(..., scoring="nterm_cterm")` functions cleanly, and accepts scalar `int` `peptide_lengths` in `predict_proteins()` (#883, #884, #885).
- Share `MULTI_METHOD_OCCURRENCE_KINDS = frozenset({"antigen_processing", "proteasome_cleavage"})` between `validate_protein_predictions()` and `predict_peptide_occurrences()` so mixed-proteasome `Class1Processing` / `MouseClass1Processing` protein window scans keep constitutive, immunoproteasome, and blended cleavage rows distinct (#886).
- Enforce finite non-boolean numeric inputs at entry in `processing_score_from_z()`, `processing_percentile_rank()`, and `standardize_processing_score()` instead of clamping `NaN` / `±inf` to `1.0` / `100.0` / `0.0` (#887).
- Short-circuit `proteasome_blend_expression()` (and runtime blended cleavage in `Class1Processing` / `MouseClass1Processing`) at `lambda == 0.0` and `lambda == 1.0` so single-proteasome tables succeed without missing-method errors or `0.0 * NaN` propagation (#888).
- Treat NumPy scalar `NaN` values (`np.float32("nan")`, etc.) as unmeasured (`None`) in `_extract_gene_tpm_map()` (#889).
- Join `n_assessed` via left `merge()` in `cleavage_interval_coverage()` so models with `NaN` metadata columns (such as blank `predictor_version` after CSV/TSV round-trip) report accurate coverage instead of `0` (#890).

## 6.48.1

- Resolve fusion partner genes (`fusion_gene_id1`/`fusion_gene1` then `fusion_gene_id2`/`fusion_gene2`) uniformly in `attach_expression_to_fragments()` and route all `fragments_from_fusions(..., gene_expression=...)` inputs through it so `BulkGeneExpressionLookup`, `CohortProxyExpressionLookup`, `GeneExpressionTable`, and plain mappings match partner genes identically and stamp `field_provenance["gene_expression"]` consistently (#909).
- Forward `transcript_expression` consistently through `fragments_from_variants()` into RNA-assembled fragments, dual-reading-frame fragments, single-isoform RNA-alt fallback fragments (`all_isoforms=False`), and ncORF candidates, attaching transcript expression whenever a fragment's supporting transcript ID is unambiguous (#910).
- Guard `fragment_from_effect()` returning `None` (e.g., stop codon at residue 0) in `_fragment_from_extracted()` under `reference_fallback="always"` by sharing `_build_fallback_base_fragments()` instead of mutating `None.annotations` (#911).
- Sort `removed_edits` by `(observed_interval, cdna_interval)` (rejecting overlapping `observed_interval`s) before reverting indels in `_validate_patient_background_edits()`, and canonicalize duplicate pair records with `json.dumps(..., sort_keys=True, allow_nan=False)` in `_parse_patient_background_pair()` so `True` stays distinct from `1` (#912).

## 6.48.0

- Connect `load_orfdata_translation_rate()` to `orfdata>=0.85.0`'s released `load_translation_table()` API with explicit species, assembly, Ensembl release, and tissue panel selection (`panel=` / `cell_type=`), preserving `transcript_version`, `versioned_transcript_id`, `unavailable_reason`, `missing_5utr`, and cross-species `transfer` metadata while keeping compatibility with older `orfdata` installs (#936).
- Add `predict_orfdata_translation_weights()` wrapping `orfdata.load_simple_te()` / `SimpleTE.predict()` for spliced mRNA batches with pre-batch exclusion checks so unscored transcripts retain explicit `NaN` scores and `unavailable_reason` (#936, #946).
- Use `exp(score)` per transcript before peptide aggregation for `orfdata` `units="compositional_regression_residual"` predictions via explicit `transcript_te_residual=` and `transcript_relative_weight=` inputs on `compute_protein_synthesis()` and `attach_protein_synthesis()`, emitting `te_residual`, `relative_translation_weight`, and `relative_protein_synthesis` (weighted TPM) distinct from calibrated linear `translation_rate` / `protein_synthesis` and log2 `transcript_te` (`2^(alpha * TE)`), rejecting unknown score units and mismatched transcript versions / assemblies / species before stripping versions (#936, #946).
- Add `rate_column=` to `odds_synthesis_expression()` and `inv_rank_synthesis_expression()` for DNA-only `relative_translation_weight` expressions, and document the distinction between relative ranking weights and calibrated protein production rates in `docs/expression.md` and `docs/ranking.md` (#946).

## 6.47.8

- Derive `candidate_index` inside a single traversal of `iter_transcript_outcomes()` in `dna_initiation_assessments()` instead of matching transient wrapper `id()`s across two traversals, fixing `KeyError` on `HaplotypeEffect` and `StructuralVariantEffect` (#928).
- Guard `compare_effect_products()` against genomic-variantless effects (`variant=None`, such as `--protein-change` `Substitution`s), returning an explicit `unassessed` record (`reason="no_genomic_variant"`) instead of crashing with `AttributeError` (#929).
- Filter `tumor_neighbors` to enclosing normal-allele intervals before checking `max_candidates` in `compare_normal_dna()`, and bisect `VariantReport.rows()` over the exact span of enclosing normal calls instead of `variant.start ± DEFAULT_COMPARISON_FLANK` capped before interval filtering (#930).
- Handle `ref`-only and partial `alt`/`ref` inputs cleanly in `attach_dna_evidence()`: omit all-NA `n_dna_alt` / `n_dna_ref` columns, preserve `ref`-only counts, and stamp `dna_evidence_method` on every row carrying either `alt` or `ref` (#931).
- Fall back per row in `_vaf_from()` from stated VAF to `alt / depth` so missing VAF cells on partially populated frames still compute from counts (#932).
- Deduplicate canonical coerced integer counts from `_validated_stated_counts()` in `_single_sample_evidence_rows()` (`aggregate_evidence_across_samples()`) so equal mixed-type counts (`5`, `"5"`, `5.0`) within one sample agree instead of raising a false contradiction (#933).
- Guard non-finite floats (`±inf`) and booleans across `_counts()` / `_fractions()` in `topiary/evidence.py`, coordinate checks in `reconcile_evidence()`, and prediction metrics in `_evidence_records()` / `SelfProteome.binding_evidence()` (#934).
- Stop misattributing `rna_alt_expression_method` onto `field_provenance["transcript_expression"]` in `fragments_from_dataframe()` (keeping `rna_alt_expression` and `rna_alt_expression_method` in `annotations`) (#935).

## 6.47.7

- Stop passing global `na_values=["X"]` in `read_pvacseq()` so `Chromosome == "X"` variants retain their chromosome and coordinate variant ID (`X-<start>-<ref>-<alt>`), while numeric score, expression, evidence, and unmapped prediction columns still coerce pVACseq's `"X"` sentinel to `NaN` (#901).
- Add optional `prediction_method_name` and `predictor_version` parameters to `ExternalSource.to_cached_predictor()` so multi-model LENS and unversioned pVACseq reports can select one model or stamp an explicit historical version, while raising clear errors pointing to `HistoricalPredictor` when ambiguous or unversioned (#902).
- Resolve each reported peptide's actual offset inside `fragment.sequence` in `_occurrences_from_fragments()` (and record `peptide_offset` in `fragments_from_lens(..., sequence_mode="context")`) so `evaluate_external_source()` computes `overlaps_target` and `contains_mutant_residues` in the right coordinate system for LENS context-mode fragments and Exacto fragments (#903).
- Assign unique per-peptide `fragment_id` values in `_fragments_from_topiary_result()` whenever multiple distinct peptides share a parent `fragment_id`, keeping the original ID in `annotations["source_fragment_id"]` so `unique_fragments()` and `predict_from_fragments()` never collide (#904).
- Derive Exacto format detection in `detect_external_source_format()` directly from `EXACTO_SCHEMAS` (excluding companion `transcript_read_support`) so `primary_structures` and `translations` TSVs auto-detect cleanly (#905).
- Expose `reported_peptide`, `peptide_offset`, `n_flank`, and `c_flank` in `read_exacto_fragments()` and read `exacto_observation` in `_occurrences_from_fragments()` so `evaluate_external_source(..., policy="rescore")` scores Exacto `peptide_variants` + `primary_structures` k-mers with flanks instead of the full parent ORF, and rejects ORF-only Exacto tables with a clear error pointing to `TopiaryPredictor.predict_from_fragments()` (#906).
- Unify pVACseq fragment keying on full normalized `target_intervals` (`_pvacseq_fragment_key_for_row` / `_pvacseq_target_intervals_key`) across `fragments_from_pvacseq()` and `_attach_fragment_ids_to_predictions()` so disjoint mutation intervals (`"2,7"` vs `"3,8"`) never mismatch or collapse (#907).
- Forward `tag=tag` to `read_tsv()` / `read_csv()` in `load_external_source(..., format="topiary", tag=...)` (#908).

## 6.47.6

- Preserve valid amino-acid flank `"NAN"` (Asn-Ala-Asn) in `_flank_key()` instead of collapsing literal `"NAN"` strings to `""` (#891).
- Clear `allele` on allele-free `antigen_processing` rows in `_explode_mhcflurry_kinds()` (`CachedPredictor.from_mhcflurry`) and on `mhc_dependence="none"` rows in `CachedPredictor.predict_contextual_peptides_dataframe()` so cached MHCflurry processing rows agree with live `mhctools.MHCflurry` and pass occurrence/protein validation (#892).
- Normalize flank case/whitespace via `_flank_key()` when building `existing` keys in `CachedPredictor.predict_contextual_peptides_dataframe()` and stage fallback cache insertions transactionally on a detached copy so failed lookups never mutate `self._df` (#893).
- Enforce `CachedPredictor._unique_version_pair()` before `_resolve_overlaps()` in `CachedPredictor.concat()` so `on_overlap="last"` / `"first"` / callable cannot silently discard shards from a different `(prediction_method_name, predictor_version)` (#894).
- Harden `group_token()` / `_normalized_container()` in `topiary/wide.py` to normalize missing scalars (`NaN`, `None`, `pd.NA`) inside containers, route tuples/frozensets through container normalization before hashing (keeping `(True,)` distinct from `(1,)`), and sort mixed-type dict keys safely without `TypeError` (#895).
- Deep-merge `extra["kind_support"]` (merging `mhc_class` `"I"` + `"II"` to `"both"` and rejecting conflicting `mhc_dependence`) and merge `topiary_model_keys` from both `extra` and `df.attrs` onto stacked `df.attrs` in `stack_results()` (#896).
- Resolve version-qualified wide column prefixes through `df.attrs["topiary_model_keys"]` in `_observed_model_names()` so `TopiaryResult(wide)` and `to_tsv(wide, path)` retain model metadata (#897).
- Combine persisted `filter_by_str` with new filters in `TopiaryResult.filter_by()` even when `filter_by_ast` is `None` (e.g. after `read_tsv()` / `read_csv()`) (#898).
- Clone caller-supplied `Metadata` (including `models`, `sources`, and `extra`) at entry to `_write_delimited()` so writing never mutates caller metadata in place (#899).
- Encode only referenced `Categorical` categories in `_encode_text_column()` so unused non-string categories do not crash delimited serialization (#900).

## 6.47.5

- Reject ambiguous multi-sample tables in `load_gene_expression()` (and `BulkGeneExpressionLookup` / `load_bulk_gene_expression()` / `rollup_transcript_tpm_to_gene()`) across both transcript-level and gene-level inputs, including disjoint genes across samples, and add explicit `sample=` / `sample_column=` selection before any gene reduction while continuing to sum distinct transcripts within a single sample (#864).
- Validate rectangular row field widths against header column counts via quote-aware streaming (`csv.reader` / whitespace splitting over plain and `.gz`/`.bz2`/`.xz` inputs) before column interpretation in `load_gene_expression()`, preventing first-row or later-row extra/short fields from silently shifting gene IDs and values; also make `infer_delimiter()` quote-aware (#865).
- Route Cufflinks `.fpkm_tracking` loading in `load_gene_expression()` through `filter_cufflinks_status()` (dropping `FAIL`/`HIDATA` rows consistently with `load_cufflinks_dataframe()` and `load_expression()`), recognize `gene_short_name` (treating `"-"` as missing), and detect isoform-level `tracking_id` tables (`isoforms.fpkm_tracking`) for additive gene-level roll-up (#924).
- Fix `load_gtf_expression(..., val_cols="*")` (and `load_expression(gtf_path, val_cols="*")`) to exclude fixed structural GTF columns (`seqname`, `source`, `feature`, `start`, `end`, `score`, `strand`, `frame`) and select numeric-convertible expression attribute columns (`TPM`, `FPKM`, `cov`) (#925).
- Fix `_attach_expression_data()` in `topiary/_predictor_frames.py` to exclude `join_col` from `numeric_cols` (avoiding crashes on numeric join keys) and sum duplicate rows with `min_count=1` so duplicate all-`NaN` rows stay `NaN` consistently with `_transcript_expression_dict_from_data()` (#926).
- Normalize `occ.get("transcript_id")` in `fragments_from_oncoref_bundle()` (and `_normalize_gene_id()` in `topiary/sources.py`) with `pyensembl.normalize_ensembl_id(..., preserve_par_y=True)` while leaving non-Ensembl dotted `record_id` fallbacks intact (#927).

## 6.47.4

- Replace the incomplete/corrupted `_DIWV` table in `topiary/properties.py` with the complete 400-entry Guruprasad et al. (1990) Table 2 (matching ExPASy ProtParam and Biopython `ProtParamData.DIWV`) and default non-standard dipeptides to the neutral `1.0` weight instead of `0.0` (#875).
- Fix `_MASS["G"]` in `topiary/properties.py` from monoisotopic `75.03` Da to IUPAC average `75.07` Da so all 20 amino-acid residue masses use a consistent IUPAC average scale (#876).
- Centralize null- and empty-Series handling in `topiary/properties.py` (`_series_property`) so `add_peptide_properties()` handles missing cells (such as `wt_peptide=None` on frameshift/fusion rows) with `NaN` / nullable `boolean` `pd.NA` and returns properly typed empty columns on empty DataFrames instead of crashing (#877), and cast numeric output to `float` in `PeptideProperty.eval()` so boolean property DSL singletons (`DifficultNterm`, `DifficultCterm`, etc.) evaluate cleanly under pandas 3.
- Close temporary local PyEnsembl SQLite handles via pytest fixtures in `tests/test_isovar_library_counts.py`, `tests/test_cram_alignments.py`, and `tests/test_all_isoforms.py` so Python 3.13/3.14 teardown `gc.collect()` never trips `ResourceWarning`.
- Preserve `mhctools` model provenance (`predictor_version`, `software_version`, `model_name`, `weights_version`, `weights_sha256`) in `Class1PrecursorEvidence.aggregate()` and empty-precursor fallbacks so reused precursor evidence matches direct `DeepTAP`/`ERAMER` predictions under `mhctools>=4.52.8`.

## 6.47.3

- Validate `--cancer-type` host-species compatibility against `--species` / `--genome` during `validate_target_space_args()` preflight before variant loading so non-human genomes (e.g. `GRCm39`) reject immediately without downloading or indexing a genome (#879, #939).
- Reduce PyEnsembl memory growth and query overhead in `topiary/sources.py`: use a single bulk `CDS` table query in `ensembl_proteome()` and `non_cta_sequences()` (with fallback for custom genomes), short-circuit single-isoform genes in `representative_transcript()`, and periodically evict per-gene/transcript/exon and SQLite query caches during large gene scans in `_sequences_for_genes()` and `cta_fragments()` (#939).
- Add module-boundary PyEnsembl cache reclamation and Linux `malloc_trim(0)` in `tests/conftest.py` (without touching unloaded genomes), reuse the module vital-organ proteome fixture in `tests/test_integration.py`, and enable 4 parallel CI pytest workers (`TEST_SH_MAX=4`) with `--max-worker-restart=0` (#939).
- Consolidate pull-request CI in `.github/workflows/tests.yml` to 4 parallel jobs with no cross-job wait (`test-and-package`, `compatibility-floors`, `isovar-integration`, and `vaxrank-candidate-workflow`) while running the broader Python 3.11/3.13/3.14 wheel and full-suite matrix (`python-matrix`) and empty-Ensembl floor check (`isovar-floor-integration`) on `master` pushes, weekly schedules, and manual dispatches (#940).

## 6.47.2

- Reduce peak memory in `exclude_by` by streaming reference windows through the set of queried peptides or substrings. Preserve protein boundaries, order and duplicate predictions.
- Reuse real tissue and CFTR references within test modules, release sequence caches after use, and bound concurrent cold imports (#939).
- Build and validate one distribution per CI run. Test that wheel on Python 3.11–3.14, run the offline installed-wheel checks on the Python 3.12 runner that prepares the references, and keep both Isovar versions and the Vaxrank consumer workflow (#940).

## 6.47.1

- Add shared preflight output-vs-input and output-vs-output path-collision validator (`validate_output_paths` / `PlannedOutput` in `topiary/path_safety.py`) wired into both the CLI (`topiary/cli/script.py`, protecting `--output-csv`, `--output-html`, `--output-provenance`, `--output-fragments`, `--output-variants`, `--output-variant-exons`, `--output-effects-json`, `--output-isovar-dir`, and `--cache-miss-report`, plus `spec:path` expression inputs and BAM/CRAM index sidecars) and `fragments_from_variants()` (`topiary/io_isovar.py`, protecting `alignment_file`, `normal_bam`, CRAM references, germline/phase inputs, and catalogs against `output_effects_json` / `output_varcode_effects` / `output_phase_refined_effects` / `output_isovar_dir`) so no planned write can overwrite an input BAM or other input file (#937).
- Unify explicit CLI ranking checks (`has_explicit_ranking(args)`) across `_ordered_rows`, `_with_output_row`, and `default_output_columns` so `--selection-policy` output preserves policy rank order and includes `output_row` (#878).
- Resolve CLI host species (`resolve_cli_host_species`) from loaded variants, protein changes, fragments, and `--genome` before `--cancer-type` cohort proxy expression lookup so human TCGA expression is never attached to mouse or canine variants (#879).
- Unify CLI target-pipeline input loading and wire `--transcript-expression` / `--variant-expression` into `run_unified_target_pipeline()` and `TopiaryPredictor.predict_from_fragments()`, keeping `--protein-change` active alongside `--fusions` and rejecting `--variant-expression` in fragments-only mode (#880).
- Use `regex.fullmatch()` and require 1-based position `>= 1` for `--protein-change` so frameshift, nonsense, and compound strings are not silently parsed as missense substitutions (#881).
- Fix `args.input_external` typo to `args.external_input` in `topiary/cli/script.py` (#882).

## 6.47.0

- Add standalone `odds(expr, max_p=0.9999)` DSL function exported from `topiary` and `topiary.ranking` and supported by `topiary.ranking.parse()` (positional or `max_p=` keyword) for parity with `inv_rank()` (#866).
- Unify `EvalContext._declared_key_frame()` so allele-only (`group_keys=["allele"]` / `["allele", "allele_set"]`) projections union observed keys with declared alleles rather than dropping observed groups (#867).
- Preserve three-valued `pd.NA` in `WhereExpr.eval()` boolean branches under `preserve_unknown=True` (#868).
- Unify `AlleleClass` with `AlleleMetadata`'s intra-group conflict validation and projected-allele fallback when an explicit `mhc_class` column is present (#869).
- Support `nan` and `inf` numeric literals in `topiary.ranking.parse()` so `Const(float("nan"))` / `Const(float("inf"))` round-trip through `parse(repr(expr))` (#870).
- Preserve `±inf` in `mean()` / `geomean()` (`~np.isnan` masking) and compute `inv_rank_geomean` directly via `1 / geomean(max(r, 0) + floor)` so infinite ranks yield `0.0` rather than being dropped (#871).
- Harden `topiary/protein_synthesis.py`: preserve explicit `NaN` transcript TPM as unmeasured (`NaN`) rather than `0.0` (#872), resolve linear/TE columns case-insensitively and honor non-default `alpha` in `load_orfdata_translation_rate()` (#873), and route `normalize_transcript_id()` through `is_stated()` and `_extract_ensembl_release()` through strict non-bool integer validation (#874).

## 6.46.0

- Add `mhcgnomes`-backed allele metadata accessors (`AlleleGene` / `mhc_gene`, `AlleleSpecies` / `mhc_species`, `AlleleClass` / `mhc_class`, plus public `allele_gene_name()`, `allele_species_prefix()`, `derive_mhc_gene()`, and `derive_mhc_species()` in `topiary/alleles.py`) and vectorized `WhereExpr` / `where(cond, true_expr, false_expr)` conditional to `topiary.ranking`, supporting human (`HLA`), mouse (`H2`), dog (`DLA`), class II pairs, and `NaN`/unparseable alleles safely with `.eq()` / `.ne()` / `.isin()` in Python and `==` / `!=` in `parse()`, plus `zscore(by=mhc_gene)` support (#860).
- Add `.inv_rank(floor=0.01)` / standalone `inv_rank(r, floor=0.01)`, aligned `.odds(max_p=0.9999)` (`p / (1 - p)` with `p = expr.clip(0.0, max_p)`), weighted per-row NaN-safe `geomean(..., weights=...)` and `mean(..., weights=...)` (with weight renormalization over finite/positive entries and keyword/list parsing in `topiary.ranking.parse`), and multi-rank consensus shorthands `inv_rank_geomean(*ranks, floor=0.01, weights=None)` (Soft-AND) and `inv_rank_mean(*ranks, floor=0.01, weights=None)` (Soft-OR), delegating `.odds()` and `.inv_rank()` on `KindAccessor` as well (#861).
- Standardize onto the cross-repo 4-quantity abundance vocabulary (`peptide_tpm`, `translation_rate` + `predicted_te`, `protein_synthesis` / `alt_protein_synthesis`, `protein_abundance`) in `topiary/protein_synthesis.py` (`compute_protein_synthesis()`, `attach_protein_synthesis()`, `load_orfdata_translation_rate()`, `hla_c_locus_weight()`, `odds_synthesis_expression()`, `inv_rank_synthesis_expression()`), replacing the `6.45.0` draft `coding_tx_tpm_sum` / `translated_flux` / `.inverse_rank()` / `LocusWeight` / `TranslatedFlux` / `TranslationEfficiency` names, adding direct linear `transcript_translation_rate` input support, and keeping `protein_synthesis` explicitly `NaN` in DNA-only mode (#862).

## 6.45.0

- Add lightweight, zero-GPU peptide-level coding-transcript summed TPM (`coding_tx_tpm_sum`) and translation-efficiency flux (`translated_flux = sum_{t: p in ORF(t)} TPM(t) * 2^(alpha * TE(t))`) helpers in `topiary/translation_flux.py`: `normalize_transcript_id()`, `compute_peptide_translated_flux()`, `attach_translated_flux()`, and `load_orfdata_translation_efficiency()` (adapter for `openvax/orfdata#282`), with coding-only biotype filtering (`NONCODING_TRANSCRIPT_BIOTYPES`), GENCODE `_PAR_Y` preservation, Ensembl release / transcript-ID overlap provenance checks, neutral handling of missing/`NaN` TE in RNA+TE mode (e.g., unannotated canine 5' UTRs), and explicit `NaN` preservation in DNA-only mode (#855).
- Add ranking DSL nodes, transforms, and zero-fitting scoring-geometry builders in `topiary/ranking/translation.py` and `topiary/translation_flux.py`: `OddsExpr` (`.odds(max_prob=0.9999)`), `InverseRankExpr` (`.inverse_rank(eps=0.01)`), `LocusWeight` (`locus_weight(c_weight=0.35)`, classifying human `HLA-C` via `mhcgnomes`), `TranslationEfficiency` (`translation_efficiency()`), `TranslatedFlux` (`translated_flux(...)`), `odds_flux_expression()`, and `inverse_rank_flux_expression()`, with full `parse(repr(expr))` and `SelectionPolicy` serialization parity while preserving bare `translated_flux` and `translation_efficiency` as ordinary `Column` references (#855).

## 6.44.0

- Adopt `serializable>=2.0.0,<3.0.0` alongside `pyensembl>=2.48.2,<3.0.0`, `mhctools>=4.50.1`, `varcode>=15.21.4,<16`, and `orfdata>=0.81.1,<1` so Topiary co-installs cleanly across the migrated OpenVax stack, and unwrap `serializable 2.0.0` `frozenset` and escaped `dict`/`OrderedDict` wrappers in `topiary/varcode_evidence.py` (#854).
- Eliminate O(N) per-cell Python overhead in `topiary/io.py` (`_write_delimited`, `_read_delimited`, `_json_columns`): classify columns in a single dtype-aware pass, vectorize nullable text/flank encoding and decoding, memoize repeated JSON cells with mutation-safe shallow copies on read, stream comment headers without double-buffering the file body or boxing every cell through Python `converters`, and use `compresslevel=1` for `.gz` outputs while keeping the wire format and round-trip semantics identical (#854).
- Vectorize `TopiaryPredictor._build_fragment_rows()` fragment-attribute gathering, `overlaps_target`, `contains_mutant_residues`, `wt_peptide`, and `wt_peptide_length` without per-row `df.apply(..., axis=1)` or repeated `records.map(lambda ...)` passes (#854).

## 6.43.0

- Preserve sample, RNA counts and field provenance in both fragment factories. Newly generated variant fragment IDs include the target mask, source type, gene ID and comparison sequences. Changing the representative transcript for an identical window preserves the ID. Archived IDs stay unchanged (#845, #846).
- Apply Isovar sample and source checks to live and saved candidates alike. Validate counts and flags, keep filter failure reasons consistent with the recorded outcome, and resolve expression only for unambiguous identifiers (#848, #849, #851, #852).
- Resolve transcript aliases per row when combining reader tables (#850).
- Keep peptide and allele evidence separate across search batches. Bound temporary storage in nearest-reference searches and preserve first-hit tie breaking (#844, #847).

## 6.42.0

- Wire `mhctools>=4.48.1` continuous EMBL-EBI MEROPS P4-P4' subsite PWMs (`merops-ctsl-pwm` for `CTSL`, `merops-lgmn-pwm` for `LGMN`) and neutrophil proteinase 3 (`PRTN3`, `ENSG00000196415`, `prtn3-extended` and `prtn3-observed`) into `select_endolysosomal_panel()` / `EndolysosomalPanelPlan`, emitting an explicit caveat noting that `merops-lgmn-pwm` pools acidic Vidmar et al. 2017 DIPPS conditions rather than separating endosomal pH ~6.0 vs. lysosomal pH ~4.0 gating (#841).
- Add enzyme-class RNA-to-activity reliability metadata (`RNA_ACTIVITY_RELIABILITY_TIERS`, `APM_RNA_ACTIVITY_RELIABILITY`, `rna_activity_reliability()`, `apm_rna_activity_reliability` cleavage-table column), endogenous cystatin (`CST3`, `CSTB`, `CSTA`, `CST7`) and serpin (`SERPINB1`, `SERPINB6`, `SERPINB9`, `SERPINA1`) inhibitor co-expression tracking (`CYSTATIN_INHIBITOR_GENES`, `SERPIN_INHIBITOR_GENES`, `APM_INHIBITOR_GENES`, `inhibitor_tpm`, `inhibitor_status`, verified GRCh38 Ensembl IDs in `APM_HUMAN_ENSEMBL_IDS`), optional `ERAP1` coding allotype annotations (`erap1_allotypes`) on `ERTrimmingState`, and explicit bone-marrow-packaged neutrophil granule caveats for low or zero `ELANE`/`PRTN3`/`CTSG` mRNA (#841).
- Raise minimum upstream `mhctools` floor to `mhctools>=4.48.1` in `pyproject.toml` and `tests/check_distributions.py`.

## 6.41.0

- Wire `mhctools>=4.44.0` human **CTSL** (`ctsl-p2-aromatic`, `ctsl-observed`) and **LGMN/AEP** (`lgmn-ph6-asn`, `lgmn-ph4-asn-asp`, `lgmn-observed`) cleavage tracks into `select_endolysosomal_panel()` / `EndolysosomalPanelPlan` (`topiary/apm_conditioning.py`, #838), keeping quantitative models, activation-gated motif rules, and exact-substrate reference catalogs semantically distinct, adding compartment pH scoping (`lgmn_ph_scope` in `LGMN_PH_SCOPES = ("both", "endosomal_ph6", "lysosomal_ph4")`), tracking `activation_required_models` via `mhctools.cleavage_model_requires_activation()` and `quantitative_gap_genes`, and exposing `plan.predict_cleavage()` without fabricating `enzyme_states` from mRNA abundance.
- Wire `mhctools>=4.46.0`'s 12 curated human cytosolic peptidases (`TPP2`, `NPEPPS`, `THOP1`, `NLN`, `NRDC`, `IDE`, `LAP3`, `BLMH`, `DPP8`, `DPP9`, `PREP`, `XPNPEP1`) into `select_cytosolic_peptidase_panel()` / `CytosolicPeptidasePanelPlan` (`CYTOSOLIC_PEPTIDASE_GENES`, `CYTOSOLIC_PEPTIDASE_MODEL_SPECS`), verified GRCh38 Ensembl IDs in `APM_HUMAN_ENSEMBL_IDS`, `SampleAPMProfile.cytosolic`, and unified `SampleAPMProfile.annotate_cleavage_table()` attaching `apm_evidence_type` and `apm_requires_activation` alongside RNA provenance.
- Raise minimum upstream `mhctools` floor to `mhctools>=4.46.0` in `pyproject.toml` and `tests/check_distributions.py`.

## 6.40.0

- Refresh the living Technical Report live benchmark snapshot (`examples/technical-report/benchmark_results.json`), six single-panel SVG figures (`docs/assets/technical-report/figures/`), `docs/technical-report.md`, and `docs/assets/technical-report/topiary-technical-report.pdf` on Topiary 6.40.0, `mhctools 4.43.0`, `mhcflurry 2.5.45`, `NetMHCpan 4.2c`, `WEIRDO 2.9.7`, `varcode 15.21.1`, `isovar 2.34.3`, `pyensembl 2.48.0`, and the 12,107,483-unique-9-mer human AA21 OncoRef proteome bundle (`oncoref 1.67.38`).
- Fix live `WEIRDO` foreignness scoring in `examples/technical-report/run_benchmarks.py` (`mhctools.WEIRDO` instead of the nonexistent `weirdo.ForeignnessPredictor`) and reconcile all Technical Report tables and captions with `benchmark_results.json`.
- Raise minimum upstream floors to `oncoref>=1.67.38` (so installed wheels verify externalized `translation-qualification.csv.gz` when loading the pinned AA21 sequence bundle in `SelfProteome.from_oncoref_bundle()`, pirl-unc/oncoref#972) and `varcode>=15.21.2,<16` (adopting `orfdata.TranscriptORF` under `orfdata>=0.81`, openvax/varcode#994/#996).

## 6.39.0

- Add murine (`Mus musculus`) class I antigen-processing predictor and DSL recipes (`topiary/mouse_class1_processing.py`, calibrated on 5,000 random 8–12mers from 21,534 canonical Ensembl GRCm39 Release 115 mouse proteins in `mouse_class1_processing_calibration.json`): `MouseClass1Processing`, `mouse_class1_processing_expression()`, `mouse_processing_weights()`, and `load_mouse_processing_calibration()`, combining all-mammal `Pepsickle(human_only=False)` cleavage (with optional constitutive/immunoproteasome `proteasome_state` z-score blending) and Burgevin 2008 `mhctools.MouseTAPSMM` transport with zero human-only components.
- Add murine `SelectionPolicy` presets (`mouse_class1_dna_only()`, `mouse_class1_rna_precision()`, and `mouse_class1_rna_high_sensitivity()` with optional `tap_smm_mouse` quantile gate) registered in `BUILTIN_SELECTION_POLICIES`, CLI `--predictor mouse-class1-processing` support (with `--class1-processing-weights`, `--proteasome-regime`, `--immunoproteasome-weight`, and `--apm-expression`), and strict host-species guards rejecting non-mouse alleles/hosts in `check_predictor_species()`, `TopiaryPredictor`, and CLI validation.

## 6.38.0

- Raise minimum upstream floors to `isovar>=2.34.3,<3`, `varcode>=15.21.1,<16`, and `pyensembl>=2.48.0,<3.0.0` (aligning with Isovar 2.34.x's O(N^2) `alignment_score` fix and locus-level `allele_support` forwarding from `openvax/isovar#967`, Varcode 15.21.1's VCF 4.5 / multi-gene RNA reconciliation, and PyEnsembl 2.48.0's chunked `gtf_stream`).
- Verify full locus-level RNA read and fragment count parity (`n_rna_alt_reads`, `n_rna_ref_reads`, `n_rna_other_reads`, `n_rna_overlapping_reads`, and `*_fragments`) between live `fragments_from_variants()` and saved `fragments_from_isovar(candidates.json / hypotheses.json)` in `tests/test_twin_conformance.py`, and remove the legacy `varcode <15.19` conflict-message compatibility branch.

## 6.37.0

- Validate `mhctools.TAPSMM` (`HumanTAPSMM` / Peters 2003 and `MouseTAPSMM` / Burgevin 2008) species compatibility in `check_predictor_species()`, `TopiaryPredictor` (including `mhctools.Panel`, `CachedPredictor`, and human/murine fragment and variant host species), and CLI `--predictor tap-smm` / `tap-smm-human` / `tap-smm-mouse`, raising `ValueError` on conflicting alleles or host species while allowing matched human and murine hosts without warning (#835).
- Export `alleles_incompatible_with_species()` (backing `non_human_alleles()` via `mhcgnomes` species compatibility), unwrap `TopiaryPredictor` directly in `check_predictor_species()`, extend `SelectionPolicy` species mismatch warnings to `tap_smm_human` and `tap_smm_mouse`, and raise the minimum `mhctools` dependency to `mhctools>=4.43.0` (#835).

## 6.36.0

- Add sample RNA-conditioned antigen-processing machinery (APM) profiling and enzyme panel selection (`topiary/apm_conditioning.py`, #829): `infer_proteasome_state()` / `ProteasomeState` (`PSMB8/9/10` vs `PSMB5/6/7`, keeping `PSMB11` thymoproteasome metadata strictly separate), `infer_er_trimming_state()` / `ERTrimmingState` (`ERAP1`/`ERAP2`, optional `erap2_null`, and mouse `ERAP2` absence keeping `ERAMER` quantitative PWM scores distinct from `erap2-basic` motif indicators), `select_endolysosomal_panel()` / `EndolysosomalPanelPlan` (`CTSS`/`CTSB`/`CTSH`/`ELANE`/`CTSG`/`LNPEP` with explicit tracking of unmodeled `CTSL`/`LGMN` and `annotate_cleavage_table()`), and `build_sample_apm_profile()` / `SampleAPMProfile`.
- Support constitutive (`"C"`) vs. immunoproteasome (`"I"`) `Pepsickle(model_type="in-vitro-2", human_only=True)` blending in `Class1Processing(..., proteasome_state=...)`, `proteasome_blend_expression()`, `class1_processing_expression(..., proteasome_state=...)`, `class1_dna_only(..., proteasome_state=...)`, and CLI `--proteasome-regime`, `--immunoproteasome-weight`, `--apm-expression`, and `--apm-expression-source`, preserving unconditioned defaults and keeping both raw C and I cleavage predictions separately inspectable (#829).
- Allow distinct `prediction_method_name` cleavage models under `Kind.proteasome_cleavage` in `predict_peptide_occurrences()` so proteasome-blended `Class1Processing` runs cleanly through occurrence and protein-scan workflows.

## 6.35.1

- Allow `class1_processing_expression()` and `class1_dna_only(..., processing_mode="default")` (including `class1_dna_only:mhcflurry_ba:default` and `class1_dna_only:netmhcpan_el:default`) to match `antigen_processing` rows emitted by both full `MHCflurry` (`prediction_method_name="mhcflurry"`) and standalone `MHCflurry_Processing` (`prediction_method_name="mhcflurry_processing"`), with optional `mhcflurry_method` override (#831).

## 6.35.0

- Support `--output-effects-json` / `fragments_from_variants(..., output_effects_json=...)` on both DNA-only and `--bam` RNA runs via Isovar 2.31+'s single-pass `output_varcode_effects` and `DNAAnnotationOptions`, preserving non-actionable structural variants (such as `<CPX>`), zero-ALT loci, retained failures, and DNA/RNA `catalog_comparison` provenance while reusing retained Varcode effects during reference fallback without running Varcode twice (#806).
- Upgrade `write_isovar_results()` and `--output-isovar-dir` to build live candidate exports via `isovar.build_live_candidate_set()` with `IsovarRunConfig` (`retention_policy`, `run_settings`, `library_ids`, and `library_counts` on both `candidates.json` and `results.tsv`), expose `max_protein_sequences_per_variant` directly on `fragments_from_variants()`, and record RNA phasing provenance (`predicted_effect_stage`, `dna_predicted_effect_class`, `dna_predicted_effect`) on refined outcomes (#806).
- Promote Isovar candidate disposition annotations (`isovar_rank`, `isovar_representative`, `isovar_passes_all_filters`, `isovar_protein_sequence_limit`, `isovar_protein_hypotheses_complete`, `isovar_is_amino_acid_changing`) in `fragment_from_rna_candidate()` and add `require_passing_filters` / `only_representatives` filtering to `fragments_from_isovar()` (and CLI `--isovar-passing-only` / `--isovar-representatives-only`) so saved candidate/hypothesis exports align with live representative selection (#806).
- Raise minimum Isovar dependency to `isovar>=2.31.0,<3`.

## 6.34.0

- Fix `predict_peptide_occurrences()` and `TopiaryPredictor.predict_from_peptide_occurrences()` on `mhctools.Panel` (dispatching validated leaf steps instead of failing on missing top-level `.alleles`) and batch distinct `(n_flank, c_flank, alt_tpm)` peptide occurrences into conflict-free rounds instead of spawning one subprocess per occurrence, including `CachedPredictor` contextual fallback (#826).
- Vectorize `_partition_decisions()` in `evaluate_selection_policy()` to eliminate per-occurrence DataFrame `.loc` slicing and repeated JSON key formatting while preserving bit-for-bit `occurrence_id` digests and replay parity (#827).
- Tighten the percentile-rank floor in `class1_*` `SelectionPolicy` presets from `1e-6` to `0.01`, switch `class1_rna_*` expression scaling to fixed reference standardization (`DEFAULT_RNA_EXPRESSION_REFERENCE`, overridable via `rna_reference=`) to avoid post-filter truncation bias against low-TPM binders, and add optional `calibration=` override to `Class1Presentation` and `presentation_contributions()` (#828).
- Add `class1_processing_expression()` to build adjustable fixed-scale GRCh38-calibrated class I processing expressions directly in the Topiary DSL (supporting `default` MHCflurry processing + DeepTAP, `mechanistic` Pepsickle + DeepTAP, and custom weights).
- Make `Class1Processing` and `SelectionPolicy` configurable from the CLI via `--class1-processing-mode`, `--class1-processing-weights`, `--class1-include-eramer`, `--class1-include-pepsickle`, and `--selection-policy` (accepting built-in presets via `load_selection_policy()` or saved `SelectionPolicy` JSON files). Add configurable `tap_gate_quantile` to `class1_rna_high_sensitivity()` and inline DSL `processing_mode`/`processing_weights` to `class1_dna_only()`.
- Enforce human species assumptions using `mhcgnomes` (`allele_species()`, `non_human_alleles()`, `check_predictor_species()`, `SpeciesMismatchWarning`): reject non-human host alleles/species for human-calibrated `Class1Presentation` and `Class1Processing`, and warn when standalone human-trained processing models (`DeepTAP`, `ERAMER`, `MHCflurry_Processing`, `Pepsickle(human_only=True)`) or policies referencing them score non-human hosts.

## 6.33.0

- Share one DeepTAP batch between class I processing and presentation. Inspect individual TAP and optional ERAMER measurements by occurrence and extension length.
- Read scan lengths and precursor eligibility from the adapters in MHCTools 4.42.0. Preserve the existing class I recipes, including optional RNA.
- Preserve Pepsickle cleavage at protein ends in full scans, selected windows and panels (#824).

## 6.32.0

- Add class I processing and presentation predictors to Topiary, with fixed reference scales and optional RNA evidence.
- Forward protein context to MHCTools 4.41 processing models. Retain missing precursor measurements at termini across occurrence, panel and protein scans (#820, #821).
- Add three class I selection policies, grouped z-scores and population quantiles for report-wide ranking (#820).
- Use scoped RNA evidence in the six-family replay tests with Isovar 2.32 (#822).

## 6.31.1

- Pass the sample name to Isovar before reconstructing RNA and verify nested evidence when saving candidate files (#818).

## 6.31.0

- Save unfiltered DNA annotations with Varcode 15.16.0 and `--output-effects-json` on DNA-only runs (#806).
- Save the actual Isovar results and retained alternatives before fragment selection with `--output-isovar-dir` (#806).
- Report the number of conflicting ranking groups with examples that pair distinct scores and their source observations for each candidate and allele (#796).

## 6.30.0

- Inherit Isovar’s default RNA reconstruction context independently of MHC peptide lengths. Expose shared DNA fallback settings for downstream callers.
- Honor the same Varcode error policy with or without fragment and variant exports, including RNA fallback to reference isoforms (#807).
- Require mhctools 4.38.8 so the CLI consistently rejects combining the current and deprecated peptide length options (#815).

## 6.29.3

- Require Varcode 15.14.3 for carrier selection, with ORFdata 0.77.0 and PyEnsembl 2.47.0. Audit original matched-normal VCF calls with `load_normal_dna_calls`. Keep the annotation baseline separate when comparing patient transcript products (#809, openvax/varcode#950).
- Require strict crossing for clean junctions in `ProteinFragment.from_junction` (#804). Use `junction_interval`, `target_window` and `ProteinFragment.window_around_targets` for protein coordinates and aligned crops (#808).
- Validate fusion tables across files, DataFrames and mappings. Reject missing translation columns, unlocalized translations and corrupt coordinates. Preserve unknown residue positions (#800–#803).
- Apply support thresholds and padding to Isovar fusions. Preserve zero counts and distinguish reads from fragments (#797, #799).
- Keep distinct fusion origins and Isovar candidate identities through prediction and replay (#798, #805). Regenerate fragment IDs for junctions, fusion tables and Isovar candidate records before joining new predictions to old exports.

## 6.29.1

- Require Osteosarc 0.15.18 for indexed read extraction with pysam. The Python
  matrix and Isovar integration tests now run without installing standalone
  SAMtools.

## 6.29.0

- Add `VariantReport(assess_initiation=True)` and `--assess-initiation`. Report competing starts on DNA transcript products and observed RNA paths. Keep the leading start, frame-preserving start and predicted direction of canonical protein output separate. Protein selection is unchanged.
- Preserve path-specific reasons and model conflicts in fragment exports. Use shared values in ranking expressions. `--titer` uses verified local weights and requires `topiary[titer]`.
- Require Varcode 15.13.0 and Isovar 2.25.2 for paired initiation comparisons and RNA path assessment. Require ORFdata 0.76.1 to keep TITER scores for identical windows tied across batches.

## 6.28.2

- Require Isovar 2.21.0. A completed deletion scan can now report non-supporting local reads even when no junction is reconstructed. Distinguish zero alternate reads from zero total reads (#792).
- Import mixed transcript and extra open reading frame (ORF) effects from Varcode 15.9.0 and later, including JSON and CSV archives (#789). Preserve each protein-changing ORF outcome alongside the ordinary transcript selection.
- `fragments_from_orf_annotations` also accepts ORF annotations directly. Use `orf_outcome_index` to find each paired comparison in `varcode_orf_annotation`.
- DNA ORF fragment IDs now include the bound coding model in the hash. Regenerate IDs when joining newly computed results with earlier exports. For runs containing ORF annotations, `--output-provenance` keys records by fragment ID.

## 6.28.1

- Retain splice overlaps and exact support from portable Isovar RNA candidate sets, including merged sets and JSON replay. A junction belongs to one oriented event and path (#787).
- Keep both initiation predictions, contexts, bounds and the signed change in RNA reports, fragments and prediction tables. The RNA comparison restores only the focal allele on the observed background (#788).
- Require Isovar 2.20.1. Older exchange files without splice evidence still load and leave the missing observations unknown.

## 6.28.0

- Fix #783. A phase-dependent whole-product match or sparse germline coverage now gives `unresolved`. Matching indices, modeled chromosome copies, coverage and reasons remain available.
- Add peptide windows to transcript comparisons. With `--germline-vcf`, inspect `patient` separately from annotated isoforms and paired baselines. The local DNA comparison still accepts multiple VCFs.
- Expose splice overlap lengths and witness reads through `sv_junction_evidence`. Keep exact window counts separate and link fragments to their own RNA paths.
- Report paired initiation predictions for DNA catalog open reading frames and per-occurrence predictions for exploratory RNA starts. `orf_outcomes` retains catalog effects even when no fragment is emitted. These fields leave selection and ranking unchanged.
- Fix #784. Apply inherited calls to DNA catalog ORFs and keep distinct fragment IDs for alternative outcomes that encode the same protein. Single-outcome IDs are unchanged.
- Require Varcode 15.8.0 and Isovar 2.19.0. They supply the [ORFdata](https://github.com/openvax/orfdata) initiation model.
- Check Vaxrank 3.140 admission rules in downstream CI. A generic source label and score cannot establish tumor-specific expression for an ERV locus or splice junction (#786).

## 6.27.0

- Use `--compare-transcript-products` or `VariantReport(compare_transcript_products=True)` to compare predicted cDNA and protein sequences separately with annotated isoforms and paired baselines. The comparison leaves fragment selection unchanged.
- **RNA status migration (#781).** For structural variants with zero event reads, a retained RNA path can now give `event_linked_candidates`, `splice_ambiguous_candidates` or `regional_candidates_only` in place of `no_usable_reads`. Use the event counts for allele support. Inspect `sv_path_rows` within each RNA outcome for exact window counts, unassessed reasons and splice ambiguity. Requires Isovar 2.17.2.

## 6.26.2

- Preserve existing variant and exon reports when a comparison or table write fails. Failed runs no longer leave a header that looks like a valid empty result (#779).
- Require Varcode 15.6.1 to keep repeated normal calls in the comparison when only read depth differs across VCFs. Both source depths remain available. Conflicting genotypes raise an error (#776).

## 6.26.1

- Matched-normal DNA comparisons apply a repeated edit once per phased chromosome copy and retain each supporting VCF record. Tumor report rows use their own genotypes even when calls repeat (#777).

## 6.26.0

- **Report migration (#774).** In `VariantReport.rows()` and `--output-variants`, replace filters on `rna_status == "unresolved_geometry"` with `rna_status == "no_reconstruction_target"`. Accept both values when reading mixed versions. The label means Isovar had no target for RNA reconstruction. Read counts and assessment rules are unchanged.

## 6.25.3

- Use Varcode's source-aware phasing for translation and matched-normal DNA comparisons. Independent VCFs can reuse a phase-set number without establishing which edits share a chromosome copy (#770).
- Clarify when unknown breakpoint locations or connections prevent RNA reconstruction. The exported status code stays unchanged.

## 6.25.2

- Preserve predictor software and weight identifiers during cache replay. Reject conflicting identifiers when loading, merging or extending a cache (#769).
- Store these identifiers alongside each model’s scores in wide tables (#771).

## 6.25.1

- Keep `normal_dna_status` and `normal_dna` in the `--compare-normal-dna` report header when the tumor VCF is empty or all records are filtered out (#767).

## 6.25.0

- Add optional matched-normal sequence comparisons to variant reports with `compare_normal_dna` and `--compare-normal-dna`. Retain original calls and distinguish equivalent, different, unresolved and unassessed comparisons. Exact germline overlap policy, RNA evidence and peptide selection are unchanged.

## 6.24.0

- Add `VariantReport` and `--output-variants` for small and structural variants. Retain untranslated calls and link actual products to their inputs. Request detailed reference geometry separately with `--output-variant-exons` (Varcode 15.4.0).
- Read structural variants when a VCF path is passed to Python reference translation, matching collection and CLI inputs (#763).
- Install Pepsickle for Panel integration tests now that MHCTools 4.31.0 makes the runtime optional (#765).

## 6.23.1

- Preserve Isovar's `unassessed` status, stopping reason and scan budget for interrupted structural variant searches. Keep placeholder counts missing and report measured zeros for completed scans (#760).
- Replace the retired structural variant report commands with a tested example using the shared variant workflow (#761).

## 6.23.0

- Pass somatic calls to Varcode for germline VCF scope and exact overlap handling in reference and RNA workflows. The default now uses Varcode's 10,000 bp window. Use `--germline-window-bp all` for the previous whole-file scope (#752).
- Add `--normal-bam` and `--normal-cram-reference`. Keep Isovar's separate control status and read counts in fragments, prediction tables and replay. Tumor evidence and selection stay unchanged (#756).
- Require Isovar 2.10.0 and Varcode 15.2.1 so the RNA candidate conversion path retains control observations (openvax/isovar#866).

## 6.22.2

- Keep valid X-free windows in nested and mixed MHCTools panels. Each step checks its own flanks and records its inference settings for cache replay (#753, #755).
- Batch only target-overlapping mutant and wild-type windows for eligible panel steps. Specialized scanners still receive intact proteins (#757).

## 6.22.1

- Use MHCTools 4.30.0 to resolve scan lengths and input context for nested panels. Whole-protein steps retain the reference translation while RNA assembly stays bounded (openvax/mhctools#749).
- Verify the OncoRef files once during CI setup and check them again offline in the installed-wheel job (#749).
- Stop local tests if the shared test lock cannot be acquired (#750).
- Record the NVIDIA T4 benchmark for the MHCflurry affinity reuse change (openvax/mhctools#748).

## 6.22.0

- Use the configured peptide lengths for mutation windows and Isovar reconstruction when exporting fragments. This restores all overlapping 15-mers and keeps 9-mer scans consistent with the ordinary CLI (#745).
- Retain the model's flanking sequence when translating variants with automatic padding. Keep candidate positions separate from scoring context and restrict native and cached target-only scans to overlapping windows, including wild-type comparisons (#746).
- Require MHCTools 4.29.0 for batch table construction in full and selected protein scans (#747).

## 6.21.0

- Infer tabs for `--output-csv` paths ending in `.tsv` or `.tsv.gz`. An explicit `--output-csv-sep` still takes precedence. Both CSV and TSV support gzip (#743).
- Build one table per native MHCTools protein scan with `predict_protein_batch`. MHCflurry keeps its existing cross-variant batching, flank-aware scoring and 8–12-mer defaults (#743).

## 5.126.3

- Sniff the 2-byte gzip magic header (`\x1f\x8b`) in `read_tsv`, `read_csv`, `read_lens`, and `read_pvacseq` so gzip-compressed tabular files load cleanly regardless of filename suffix (#641).

## 5.126.2

- Migrate package-wide static type checking from `mypy` to `ty` (`[tool.ty]` in `pyproject.toml`, `lint.sh`, `docs/typing.md`, and `[project.optional-dependencies].dev`).
- Resolve package-wide `ty` diagnostics across `topiary/` (explicit kwargs in `alleles.py` `mhcgnomes.parse` calls plus `None` guard in `derive_mhc_class`, `Sequence[str | None]` flank lists and `df.to_dict("records")` in `cached.py` / `_cached_parsers.py`, explicit `dict[str, Any]` annotations in `candidates.py`, `selection_policy.py`, and `self_binding.py`, captured `cache_miss_handler` in `predictor.py`, `Iterable` check in `ranking/kinds.py`, and `pd.Series` return narrowing in `ranking/ops.py`).

## 5.126.1

- Raise minimum floors to `varcode>=14.2.3,<15` and `isovar>=1.106.0,<2`, removing the downstream `HaplotypeEffect` (`varcode#821`) and legacy `RealizedEffectCandidate` workarounds.

## 5.126.0

- Expose Isovar 1.106+ bundled ORFdata ncORF screening via `nc_orf_fragments_from_isovar_result`, opt-in `fragments_from_variants(..., include_nc_orf_candidates=True)`, and `nc_orf_status` / `nc_orf_candidate_count` provenance.

## 5.125.1

- Support Varcode 14 and its unified effect candidates, allowing Topiary to install alongside Isovar 1.106.

## 5.123.1

- Remove six tests whose assertions are repeated by existing pVACseq reader, ranking, expression-column and wide-format tests.

## 5.122.5

- **Decompose `topiary/predictor.py` and `topiary/cached.py`, flatten helpers, and polish documentation**:
  - Split model-spec resolution and frame normalization out of `topiary/predictor.py` into `topiary/_predictor_specs.py` and `topiary/_predictor_frames.py`, and split cache identity, coverage checks, and external output parsers out of `topiary/cached.py` into `topiary/_cached_identity.py`, `topiary/_cached_coverage.py`, and `topiary/_cached_parsers.py` while keeping explicit `__all__` public exports and compatible internal re-exports.
  - Hardened TSV header sniffing in `topiary/rna/expression_loader.py` (single header read, narrowed exception handling including corrupt compressed payloads), and flattened deeply nested helpers in `topiary/io_isovar_hypotheses.py`, `topiary/peptide_occurrences.py`, `topiary/cli/args.py`, and `topiary/ranking/parser.py`.
  - Documented `TopiaryPredictor` entry points (including accurate `predict_wt` scope), added remaining module docstrings, and polished `README.md` badges.

## 5.122.4

- **Decompose `topiary/ranking/nodes.py` into focused ranking submodules**:
  - Split the 4,363-line `topiary/ranking/nodes.py` monolith into seven
    cohesive modules under `topiary/ranking/`: `kinds.py`, `defaults.py`,
    `context.py`, `base.py`, `fields.py`, `ops.py`, and `accessors.py`.
  - Retained `topiary/ranking/nodes.py` as a 100%-compatible facade
    re-exporting all public and internal symbols with zero breaking changes.

## 5.122.3

- **Adopt the mhctools documentation style (`#452`)**:
  - Updated `mkdocs.yml` to the quiet Material white/blue palette with system
    fonts (`font: false`), added `docs/stylesheets/docs.css`, enabled MkDocs
    nav and link/anchor validation alongside `strict: true`, added `edit_uri`
    and `search.suggest`, and aligned `.github/workflows/docs.yml` with
    `workflow_dispatch` and non-PR Pages artifact upload.
  - Streamlined `docs/index.md` into the mhctools entry-page layout with a
    compact guide comparison table while preserving the named-peptide
    quickstart, `filter_by` example, and anchors.
  - Added `docs/dev/documentation-style.md`, linked contributor conventions
    from `AGENTS.md` and `README.md`, and included `docs/**/*.css` in
    `MANIFEST.in` and `tests/check_distributions.py`.

## 5.122.2

- **Inline dependencies into `pyproject.toml` and remove legacy requirements files**:
  - Moved runtime dependencies into static `[project].dependencies` and dev
    tooling dependencies into `[project.optional-dependencies].dev` in
    `pyproject.toml`, and removed `requirements.txt` and `requirements-dev.txt`.
  - Updated `scripts/check_release_environment.py`, CI workflows, packaging
    checks, and documentation to read dependencies from `pyproject.toml` and
    install dev tools via `pip install -e ".[dev]"`.
  - Tightened repetitive prose in the largest documentation guides
    (`docs/combined-sources.md`, `docs/cached.md`, `docs/ranking.md`,
    `docs/fragments.md`, and `docs/api.md`) while preserving all API coverage,
    examples, and internal anchors.

## 5.122.1

- **Raise `mhctools` dependency floor to `>=4.10.0` (`#639`)**:
  - Updated `requirements.txt` from `mhctools>=4.5.0` to `mhctools>=4.10.0`,
    which introduced `mhctools.unsupported_residue` (`UnsupportedResidueError`)
    imported by `topiary.cached` and `topiary.ranking.nodes`, and asserted
    `mhctools>=4.10.0` in `tests/check_distributions.py`.

## 5.122.0

- **Adopt Varcode 13.0's 3-noun DNA API (`#635`)**:
  - Updated `requirements.txt` from `varcode>=11.1.0,<13` to `varcode>=13.0.0,<14`.
  - Simplified `topiary.varcode_evidence.varcode_candidate_provenance()` to remove
    the temporary Varcode 12.4 `DNAHypothesis` branch and directly serialize
    Varcode 13 `EffectCandidate` provenance (`source`, `mechanisms`, `phase`,
    `uncertainty`, optional `ordinal_key` / `probability`, `baseline` and
    `mutant` sequences, `MutantTranscript` junction/template metadata including
    `is_complete`, `novel_junctions`, `back_junctions`, `wildtype_junctions`,
    `mate_region`, `exit_frame`, and compacted evidence, plus candidate
    `evidence`) while omitting `.effect` to avoid back-reference cycles and
    keeping `RealizedEffectCandidate` support intact for explicit
    `annotator="transcript_model"`.
  - Updated Varcode provenance tests and `docs/consumer-guide.md`, adding
    regression coverage for both default `"dna"` (`EffectCandidate` +
    `MutantTranscript`) and explicit `annotator="transcript_model"`
    (`RealizedEffectCandidate`).

## 5.120.0

- Deduplicate `topiary/cli/help.py` onto the shared `datacache.cli_help` module
  (requiring `datacache>=1.38.0,<2.0.0`) and enable `strict: true` in `mkdocs.yml`.

## 5.119.0

- **Remove deprecated `--rna-*` expression path and unify Cufflinks + StringTie GTF reading (`#611`)**:
  - Routed `.fpkm_tracking` reads in `topiary.rna.expression_loader.load_expression` through `load_cufflinks_dataframe` (sharing the `drop_failed=True, drop_hidata=True` status policy) and added `load_expression` to `CUFFLINKS_FPKM_TWINS` in `tests/test_twin_conformance.py` verified against `tests/data/genes.fpkm_tracking` and `tests/data/isoforms.fpkm_tracking`.
  - Unified StringTie GTF loading on `load_gtf_expression(..., feature_col="feature")` so `load_transcript_fpkm_dict_from_gtf` always delegates to it and only one `gtfparse.read_gtf` reader remains.
  - Deleted the deprecated `--rna-*` CLI flags and legacy expression helpers: `add_rna_args`, `rna_gene_expression_dict_from_args`, `rna_transcript_expression_dict_from_args`, `apply_variant_expression_filters`, `apply_effect_expression_filters`, `create_arg_parser(rna=...)`, and `TopiaryPredictor`'s legacy `min_gene_expression`, `min_transcript_expression`, `gene_expression_dict`, and `transcript_expression_dict` arguments. Use `--gene-expression` / `--transcript-expression` / `expression_data=` with `--filter-by` / `filter_by=`.
  - Updated `docs/api.md` and `docs/expression.md`.
- **Authentic licensed NetMHCcons cache fixtures and end-to-end CLI regression (`#333`)**:
  - Removed the broken error-dump fixture `tests/data/netmhc_fixtures/netmhccons_SLLQHLIGL.out`.
  - Added byte-faithful licensed `netMHCcons-1.1` stdout captures (`netmhccons-a0101.stdout` and `netmhccons-b0801.stdout`) copied verbatim from `openvax/mhctools/tests/data/osteosarc/outputs/` with documented provenance in `tests/data/netmhc_fixtures/README.md`.
  - Added end-to-end file-to-CLI `--mhc-cache-format netmhccons`, auto-sniff, and `CachedPredictor.from_netmhcpan_cons_stdout` regression tests asserting actual affinity, score, percentile_rank measurements, alleles, peptides, and provenance.

## 5.118.0

- **CPU PyTorch CI wheels and pip-cache reduction (`#564`)**:
  - Updated `.github/workflows/tests.yml` to disable pip's disk cache (`PIP_NO_CACHE_DIR=1`), remove `actions/setup-python` `cache: 'pip'` entries from `build` and `isovar-integration` (eliminating multi-GB pip caches that evicted the Ensembl reference cache under GitHub's 10 GB repo limit), and install PyTorch from the official CPU wheel index (`https://download.pytorch.org/whl/cpu`) via `--no-deps --index-url` + `PIP_EXTRA_INDEX_URL` across all CPU CI jobs while keeping normal Topiary dependencies, `pip check`, all model/inference tests, Ensembl caching, idempotent `pyensembl install`, and `scripts/check_default_ensembl.py` intact.
  - Added `scripts/check_cpu_torch.py` and workflow/script regression tests in `tests/test_ci_coverage.py` to fail CI setup if CUDA `torch`, `nvidia-*`, or `triton` wheels are ever pulled into CPU jobs.
- **Package-wide checked mypy typing and PEP 561 `py.typed` (`#532`)**:
  - Resolved all 114 package-wide mypy errors across 34 modules in `topiary/` (including `no_implicit_optional`, container annotations, `numbers.Real`/`Integral` narrowing, `ProteinFragment` deduplication and default factories, LENS/pVACseq/Exacto loaders, evidence/reconciliation/policy helpers, and CLI cache/error handling) without global ignores or per-line `type: ignore` suppressions in `topiary/`.
  - Expanded `[tool.mypy]` in `pyproject.toml` from 6 files with `follow_imports = "silent"` to the entire package (`files = ["topiary", "tests/typing"]` with normal import following) while narrowly listing only the 4 untyped upstream packages (`gtfparse`, `mhcgnomes`, `mhctools`, `osteosarc`) in `[[tool.mypy.overrides]]`.
  - Added `topiary/py.typed`, configured `pyproject.toml` (`[tool.setuptools.package-data]`) and `MANIFEST.in` to ship it in both wheels and sdists, verified it in `tests/check_distributions.py` and CI's `installed-wheel` job, expanded static consumer tests in `tests/typing/public_api.py`, and updated `docs/typing.md`.

## 5.117.0

- **CLI tab completion, shared subtle help styling, and import-light startup (`#588`)**:
  - Raised the runtime dependency floor from `argcomplete>=1.10` to `argcomplete>=3` in `requirements.txt` and added the `# PYTHON_ARGCOMPLETE_OK` global-activation marker at the top of `topiary/cli/script.py`.
  - Added `topiary/cli/help.py` (`color_enabled`, `style_help`, `style_table_header`, `classify_status`, `style_status`, `HelpFormatter`, and `HelpArgumentParser` with `color=False` on Python 3.14+ and plain `format_help()`) using the shared OpenVax single-hue cyan theme (`\033[36m` flags, bold cyan headings and table headers, bold `usage:`), honoring TTY detection, `NO_COLOR`, and `TERM=dumb`, and wired `HelpArgumentParser` into `topiary/cli/args.py` and `style_table_header` into preview tables in `topiary/cli/outputs.py`.
  - Converted `topiary/__init__.py` to PEP 562 lazy `__getattr__` / `__dir__` (preserving all 272 top-level exports in `__all__` and static `TYPE_CHECKING` aliases) and deferred heavy runtime imports across `topiary/cli/{script,args,cached_predictor,outputs,rna,references}.py`, cutting CLI startup / tab-completion import cost from ~1.7 s to ~60 ms with zero heavy modules (`pandas`, `numpy`, `pyarrow`, `torch`, `mhcflurry`, `pyensembl`, `pysam`) loaded.
  - Documented `activate-global-python-argcomplete` and `eval "$(register-python-argcomplete topiary)"` in `README.md` and `docs/cli.md`, and added subprocess tab-completion, lazy-import, and help-styling tests in `tests/test_cli_completion_and_help.py`.

## 5.116.0

- **Chemistry-aware peptide cache identity (`#569`)**: added public
  `coerce_peptide_input()`, `peptide_chemical_identity()`,
  `peptide_inference_identity()`, `peptide_record_identity()`, and
  `prediction_peptide_input_matches()` aligned with `mhctools.PeptideInput`'s
  canonical `chemical_identity_sha256` / `inference_identity_sha256` /
  `record_identity_sha256` contract.
  - Added `peptide_inference_identity` to `PREDICTION_KEY_COLUMNS` and
    `peptide_input` to `PREDICTION_CONTEXT_COLUMNS` so chemically distinct
    forms (`n_term`, `c_term`, `attachments`, `PeptideContext`) never collide
    or substitute for each other in `CachedPredictor`, `TopiaryPredictor`,
    `predict_peptide_occurrences`, DSL ranking, wide/long tables, or
    TSV/CSV/Parquet round-trips.
  - Tumor-source protein-scan contexts (`n_flank` / `c_flank`) and administered
    terminal chemistry stay strictly separate, repeated epitopes at distinct
    source coordinates retain distinct occurrence/record provenance, plain
    sequence strings retain full backwards compatibility with legacy caches,
    and missing or unsupported contexts stay missing (`None` / `NaN`).
- **Release environment preflight (`#565`)**: added
  `scripts/check_release_environment.py` (wired into `deploy.sh` before
  `./lint.sh` and `./test.sh` and documented in `RELEASING.md`) to detect stale
  build-generated `topiary.egg-info` shadowing refreshed editable `.dist-info`
  metadata and validate the selected distribution version, editable import
  location, and complete `requirements.txt` dependency contract before
  expensive test gates.
- **Nested offline Isovar test robustness & diagnostics (`#568`)**: pinned
  single-threaded BLAS/OpenMP/Accelerate execution and calibrated per-mode
  timeouts in `tests/test_collection.py`, adding a JSONL progress recorder and
  timeout diagnostic formatter that preserves child stdout/stderr, the active
  test nodeid, and the slowest completed tests on timeout without weakening
  offline or unselected-reference assertions.
- **Strengthened tissue workflow integration test (`#603`)**: replaced random
  scores and column-only checks in
  `tests/test_integration.py::test_first_principles_workflow` with
  deterministic predictions and explicit before/after assertions proving
  `filter_by`, `sort_by`, and `exclude_by(..., mode="substring")` behavior
  alongside real reproductive/vital-organ tissue sequences and X-policy checks.
- **Docs cleanup (`#584`)**: folded surviving user-facing cache-miss reporting
  prose from `docs/cache-miss-reporting.md` into `docs/cached.md` and deleted
  the obsolete spec page; moved the four dataset-specific `osteosarc-*.md`
  audit records out of the published MkDocs nav to
  `tests/data/osteosarc_audits/` with a pointer in `docs/index.md`.

## 5.115.0

- **NetMHC legacy macaque allele resolution (`#582`)**: added public
  `canonical_native_allele_name()` and wired NetMHC stdout cache loaders
  (`CachedPredictor.from_netmhc_stdout`, `from_netmhcpan_stdout`,
  `from_netmhcpan_cons_stdout`, `from_netmhciipan_stdout`,
  `from_netmhcstabpan_stdout`) to pass a native `allele_normalizer`. Short
  historical macaque names (`Mamu-A01`, `Mamu-A02`, `Mamu-A07`, `Mamu-A11`,
  `Mamu-A26`, `Mamu-B01`, `Mamu-B03`, `Mamu-B08`, plus classic NetMHC's
  `Mamu-B17` -> `Mamu-B*017:01`) now resolve to canonical IPD-MHC identities at
  stdout load time without renaming already-accepted specific alleles
  (`Mamu-A2201`, `HLA-C*04:22`) or fabricating alleles for polymorphic genes
  (`H-2-Qa1`, `H-2-Qa2`).
- **Compact CLI CSV/HTML output (`#570`)**: omitted verbose per-variant
  `varcode_candidate_selection` JSON from CLI CSV/HTML rows by default (while
  preserving it on Python DataFrames and `ProteinFragment` annotations). Added
  `--include-provenance` to opt back in on row-level outputs and
  `--output-provenance PATH` to write deduplicated per-variant provenance once
  per variant as a sidecar JSON file.
- **CLI discoverability and fast-fail validation (`#574`)**:
  - `topiary --print-columns` now works standalone without requiring an input
    or MHC predictor.
  - Passing class II alleles to class-I-only MHCflurry predictors
    (`mhcflurry`, `mhcflurry-affinity`) now fails immediately before loading
    model weights, states that the predictor predicts class I only, and echoes
    each allele as the user typed it.
  - `--subset-output-columns` and `--rename-output-column` typos now fail
    before building predictors or running predictions.
  - Varcode's `--skip-errors` flag is now honored alongside Topiary's canonical
    `--skip-variant-errors`.
- **Public ranking & cross-module helper API (`#585`)**: promoted the six
  cross-module `topiary.ranking` helpers (`kind_name`, `kind_value`,
  `kind_short_name`, `kind_matches`, `known_kinds`, `resolve_qualified_kind`)
  and cross-module helpers (`model_version_str`, `concat_frames`,
  `group_token`, `known_kind_short_names`) to documented public functions
  exported in `topiary.__all__` (and `topiary.ranking.__all__`). Dropped all 20
  underscore-private re-exports from `topiary/ranking/__init__.py`.

## 5.114.2

- Compact `evidence["genomic_positions"]` arrays inside
  `varcode_candidate_provenance()` into deterministic `genomic_positions_count`
  and `genomic_positions_sha256` fields while retaining `exon_runs`, avoiding
  multi-megabyte per-variant provenance payloads on long genes (#624).
- Forward `--ensembl-release` (and `--species`) into variant loading when
  `--genome` is not explicitly set, so `--vcf`/`--maf`/`--variant` runs do not
  silently ignore `--ensembl-release` (#610).

## 5.114.1

- Make the mypy gate less brittle. `mypy` and `pandas-stubs` are pinned to
  compatible ranges (`>=2.4,<3`, `>=3,<4`) instead of exact versions, so the
  stubs track the pandas range CI tests. The untyped `mhcgnomes` and `mhctools`
  imports are declared once in a `[[tool.mypy.overrides]]` table instead of
  inline `# type: ignore[import-untyped]` comments. No runtime change.

## 5.114.0

- `topiary --version` prints the installed version and exits (part of #574).

- `--sort-by percentile_rank` now puts the strongest binder first under the
  default `--sort-direction auto` (#572). `auto` already sorted the DSL keys
  `affinity` and `affinity.rank` ascending, as its help says, but a bare
  reference to a lower-is-better output column fell through to "everything
  else" and sorted worst-first. That now covers `percentile_rank` in every
  peptide scope (`wt_percentile_rank`, `self_nearest_percentile_rank`,
  `self_mimic_percentile_rank`, ...) and the IC50 columns reached as
  `column(affinity)` / `column(wt_affinity)`. The set is public as
  `topiary.LOWER_IS_BETTER_COLUMNS`. `apply_sort(..., sort_direction="auto")`
  and `TopiaryResult.sort_by` with `Column("percentile_rank")` change the
  same way; an explicit `asc` or `desc` is unaffected, and `value` still
  sorts descending because its direction depends on the prediction kind.

- The `--gene-expression` help example now yields the `gene_tpm` column that
  the `--filter-by` examples use (#571). The leading name is a column prefix,
  so the old example `gene_tpm:quant.sf:Name:TPM` produced `gene_tpm_tpm`;
  the help, the expression guide and `parse_expression_spec` now show
  `gene:quant.sf:Name:TPM` and state the name-is-a-prefix rule. Column
  naming itself is unchanged.

## 5.113.6

Fixes #622.

- Lift the `varcode<12` cap to `varcode>=11.1.0,<13`, allowing `topiary` to run
  on Varcode 12.x alongside `isovar>=1.91.2` while preserving backwards
  compatibility with Varcode 11.x consumers.

## 5.113.4

- Remove the ignored `--wildtype-ligandome-directory` option (#613).
  Passing it now fails with an argument error before predictor setup.
  Use `--exclude-fasta`, `--exclude-ensembl`, `--exclude-non-cta`, or
  `--exclude-tissues` for supported self-sequence exclusion.

## 5.113.3

- Make the development installer directly executable, select its interpreter
  with `PYTHON` (default `python`), and forward pip arguments.

## 5.113.2

- Replace the obsolete Vaxrank migration-source pin with the published 3.56.1
  consumer. Its integration fixture now supplies explicit target intervals
  and synthetic antigen admission through the current table contract.

- Document cutoff OR/AND behavior, explicit-filter precedence, protein CSV
  input, variant padding, allele files and inherited tool options. Use the
  current peptide-length flag in the CLI guide (#609).

## 5.113.1

- The tests and the `scripts/osteosarc_rna_overlay.py` and
  `scripts/osteosarc_variant_audit.py` scripts pass Varcode's `genome=`
  instead of its deprecated `ensembl=` (#599). Varcode 11.13.0 warns on
  `ensembl=`, and Topiary's suite makes warnings errors; Varcode 12.0 removes
  it (openvax/varcode#693). Topiary's library code didn't use it, and
  `genome=` works with every Varcode since 6.0, so the supported range is
  unchanged.

## 5.113.0

- `--protein-change` now chooses its transcript with the same rule as every
  other antigen source. It took the longest protein, breaking ties on
  nucleotide length and then transcript name, while the gene sources preferred
  a complete protein-coding translation; the two doors could score peptides
  from different transcripts of one gene in one release.
- New public `topiary.representative_transcript(transcripts)` holds that one
  ranking — complete protein-coding first, then standard amino acids, then
  length, ties by transcript ID. `best_protein_transcript(gene)` is now that
  function over a gene's transcripts, with an unchanged signature and result,
  and `--protein-change` applies it to the transcripts carrying its reference
  residue. `transcript_sort_key` and `best_transcript` are gone from
  `topiary.cli.protein_changes`.
- Few changes follow in practice: of eight common substitutions read from both
  GRCh37.75 and GRCh38.115, one moves — IDH1 R132 on GRCh37, where two complete
  414 aa translations tie and the choice becomes IDH1-001 (ENST00000345146)
  rather than IDH1-006 (ENST00000415913).
- `tests/test_twin_conformance.py` now drives all five doors — gene names, gene
  IDs, CTA, tissue and `--protein-change` — to one transcript, so a future
  second rule fails a test rather than diverging quietly.

## 5.112.1

- Re-pin three osteosarc effect expectations for Varcode 11.11.1, which
  restored `top_priority_effect`'s transcript-name tie-breakers
  (openvax/varcode#727). ADCY10, IFT122 and PDZRN4 are now reported on another
  of their gene's equally ranked transcripts: `p.L1236M` becomes `p.L1328M`,
  `p.R849H` becomes `p.R648H` and `p.E417V` becomes `p.E677V`. The substituted
  residue and every RNA observation behind it are unchanged, and the pins for
  earlier Varcode releases still apply, as a new test asserts from both sides
  of the release.

## 5.112.0

- Add `--species` for antigen sequence sources and independent
  `--exclude-species` / `--exclude-ensembl-release` settings for built-in
  backgrounds. Human defaults remain available; mouse inputs, HLA-transgenic
  mice and human xenografts keep their explicitly requested MHC alleles (#586).
- Built-in exclusions inherit the actual single input annotation species and
  release, including MAF/JSON references. Explicit source options must agree with
  loaded annotations; ambiguous references require an explicit background.
  Human-only CTA and tissue membership is validated in its own source context.
- Preserve every exclusion sequence when independent FASTA files or reference
  sources reuse a record name (#604).

## 5.111.9

- Make real-tissue workflow tests deterministic and explicitly check both clean
  samples and expected X exclusions. This release includes the protein X policy
  merged under the unpublished 5.111.8 version.
- Skip whole protein scan inputs containing X by default, with a count and
  example source names in one warning. Clean inputs continue and all-excluded
  batches return an empty prediction table instead of aborting (#573).
- Apply one shared policy across antigen categories, named proteins, variant
  fragments and WT baseline scans. Excluding a WT baseline leaves WT scores
  missing while retaining the candidate's predictions.
- Add `protein_x_policy="windows"` / `--protein-x-policy windows` to score
  only X-free peptide windows and required model flanks. Original source names,
  offsets and true termini are preserved; internal gaps are never joined.
  `allow` explicitly retains the unfiltered contract for supporting models.
- Selected-window cache scans fill and replay only requested occurrences while
  preserving stored context, sparse kinds and strict coverage. Unknown scanner
  context skips X inputs with a warning. Unrelated model errors remain strict.
- Export shared protein filtering, context declaration, X-free window selection
  and selected-window prediction APIs for downstream consumers.

Each 5.x section names a published PyPI release (except the current release
while its PR is open). Changes merged under unpublished version numbers are
included in the release that shipped them. Links show the complete changes
between published tags; older pre-5.0 notes are retained below.

For current interfaces, see the [consumer guide](docs/consumer-guide.md).

## 5.111.7

- CTA and tissue sources delegate to the public gene-ID loader, sharing the
  representative-transcript selector introduced in 5.111.6 (#594).
- Export the same `best_protein_transcript` function from `topiary` for consumers;
  source API documentation and CLI help refer to that common selection policy.
- Exercise equivalent CTA, gene-list and FASTA inputs through the shared
  prediction, filtering, ranking and tissue-exclusion pipeline. Preserve exact
  transcript requests and the behavior of empty derived gene sets.

## 5.111.6

- Gene lookups select a representative transcript using its annotation,
  alphabet and length (#573). `topiary --cta` failed after about 18 seconds and
  produced nothing, because the longest translation of IZUMO2, C16orf90
  and LLCFC1 is one Ensembl marks as having no annotated start codon, so
  it begins with `X` — the residue Ensembl writes where it does not know
  which one it is — and MHCflurry refuses a window covering one, in a
  message that printed a pandas `<ArrowStringArray>` repr.
- New public `topiary.sources.best_protein_transcript(gene)` states the
  choice once: a complete protein-coding translation, then a sequence
  using standard amino acids, then the longest, with ties broken by
  transcript ID so a release always gives the same answer. `--cta`,
  `--gene-names` and the tissue sources all use it. Across the 624 CTA
  proteins of Ensembl 115 this replaces 7 proteins — 5 incomplete
  translations and 2 nonsense-mediated decay transcripts, which are
  translated in the database but not expected to make protein — and
  settles the transcript of 50 more whose protein is unchanged.
- Preserve original protein inputs for every configured predictor and cache
  (#596). Remove the proposed universal alphabet filter and its unreleased
  helpers: it discarded supported predictions, bypassed strict cache coverage,
  and lost whole proteins when only one residue was nonstandard. Predictor
  validation errors still propagate; partial-window recovery is not added.

## 5.111.5

- Preserve configured predictor instances even when they implement `__call__`
  (#597); callable predictors are not invoked again as factories, and their
  existing allele configuration is retained.
- Preserve allele-free predictor classes with forwarding `**kwargs`
  constructors (#598); these classes are built without global alleles,
  as they were before factory support.

- `TopiaryPredictor(models=NetMHCpan)` and `models=["netmhcpan"]` run
  (#580). mhctools' `NetMHCpan`, `NetMHC` and `NetMHCIIpan` are factory
  functions that run the installed tool to learn its version and return
  a configured instance of the matching class; the function object was stored as a
  configured model and the run failed later with `'function' object has
  no attribute predict_peptides_dataframe`, while the name raised "is not
  a peptide predictor".
- New public `model_from_spec(spec, alleles=None)` builds one model from a
  `models=` entry — name, class, factory or configured instance — and
  `TopiaryPredictor` uses it for every entry. Declared `AlleleFreePredictor`
  classes are built without alleles; other classes and factories receive
  `alleles` when their signature accepts them, following mhctools'
  command-line construction rule. Classes that take no alleles without
  declaring that base, `NetChop`, `NetCleave` and `Pepsickle`, build in
  Python for the first time.

## 5.111.4

- `SelfProteome.from_ensembl(species="human")` builds again instead of
  raising `ValueError: Invalid Ensembl release: None` (#581). It passed
  `release=None` straight to pyensembl, which refuses it, so the
  zero-configuration human call the docs describe could not run. Release
  selection now lives in one documented public function,
  `topiary.sources.ensembl_genome(release=None, species="human")`, which
  both `from_ensembl` and the `topiary.sources` readers call: `None` means
  the release pyensembl exposes as `ensembl_grch38` for human, and is
  refused with "Must specify release for non-human species" otherwise,
  which non-human `from_ensembl` callers now get in place of pyensembl's
  message. It replaces the private `_get_genome`, whose rule was already
  the one every other `release=` argument followed.

## 5.111.3

- Declare `pyarrow>=18` (gtfparse's floor) and read and write Parquet with
  `engine="pyarrow"` in `CachedPredictor` and `HistoricalPredictor` (#587).
  pyarrow used to arrive only through gtfparse, and pandas chose the engine
  itself. Historical Parquet tables keep their JSON-column envelope in
  `DataFrame.attrs`, which pandas keeps only with pyarrow; through another
  engine they would load with undecoded JSON strings.
- Python classifiers for 3.11 to 3.14 and ruff `target-version = "py311"`,
  matching `requires-python` and the CI matrix. Remove the Python 2
  `__future__` imports from `topiary/rna/common.py` and a test.

## 5.111.2

- Documentation only. Rewrite the README as purpose, install, quick start,
  command line, documentation index, development; the first Python and CLI
  examples now show the output they really produce. The home page follows the
  same path, so README and docs agree.
- Correct examples that could not run: every `TopiaryPredictor(models=NetMHCpan)`
  becomes `models=[NetMHCpan(alleles=...)]`, since mhctools' `NetMHCpan` is a
  version-selecting factory function rather than a class; the quickstart's
  multi-model ranking reads presentation through `peptide_view(...)` and names
  the model, which is what the predictor asks for; the command-line guide's
  `--variant-expression isovar.tsv` example filters on `variant_num_alt_reads`,
  the column Isovar's `num_alt_reads` becomes (`variant_n_alt` exists only when
  the input file has an `n_alt` column); `SelfProteome.from_ensembl` examples
  pass the required `release=`; allele arguments containing `*` are quoted so
  the commands survive a shell that globs.
- Install Ensembl data with a plain `pyensembl install --release 115 --species human`
  instead of a nested `python -c` lookup of PyEnsembl's default release.

## 5.111.1

- Build the CLI parser with mhctools' `add_mhc_args(predictor_required=False)`
  instead of flipping `required` on argparse's private `_actions` list
  afterwards. Same flags, same behavior.
- Drop ruff ignores that no longer suppress anything (`F821`, `E722`) or
  that hid only a handful of fixable sites (`F841`, `E731`, `E741`): unused
  test locals, lambda assignments, and an ambiguous `l`. `E501` and `E721`
  remain ignored.

## 5.111.0

- Allele canonicalization now checks what mhcgnomes parsed rather than
  taking the canonical spelling of any successful parse. New
  `parse_allele(value, species=None)` returns the mhcgnomes `Allele`,
  class II `Pair` or `AlleleWithoutGene`, and raises `AlleleError` (a
  `ValueError`) with a message naming the input, what it parsed as and
  why it was refused. `canonical_allele_name` is `parse_allele(...)`'s
  canonical name. Also exported: `AlleleError`, `allele_rejection_reason`,
  `allele_expression_caveats`, `allele_chains` and
  `resolve_old_allele_name`. The rules are in the `topiary.alleles` module
  docstring. Requires mhcgnomes 3.68.1 (`is_allele_group`,
  `cell_surface_expression`, published annotation meanings).
- Behavior changes in every strict caller (the `CachedPredictor.alleles`
  setter, `HistoricalPredictor`, `predict_peptide_occurrences`,
  `validate_protein_predictions`, `prediction_mhc_scope`,
  `candidate_identifier` / `combine_sources` / `rescore_candidates`,
  `match_self_peptides`,
  `self_matches_in_windows` and self-proteome evidence records):
  - A serotype (`A2`, `Cw7`), supertype (`A02`), haplotype (`H2-b`),
    ambiguous set, gene (`HLA-A`), class II locus (`HLA-DR`), MHC class or
    species now raises `AlleleError`; it used to become a name such as
    `HLA-A2`. The message lists some of a serotype's member alleles.
  - A null allele (`HLA-A*02:01N`, or a pair with a null chain) now raises.
  - An allele group (`HLA-A*02`, `HLA-DRB1*04`, `SLA-1*15XX`, or a pair
    with a group chain) now raises. Topiary asks mhcgnomes
    (`Allele.is_allele_group`, pirl-unc/mhcgnomes#215) rather than counting
    fields, so one-field registry alleles such as `HLA-MICA*001` are still
    accepted.
  - NetMHC's short macaque names (`Mamu-A01`, `Mamu-B08` and the others
    NetMHC 4.0 and NetMHCcons 1.1 list, and NetMHCpan's `Mamu-AG:01`) now
    raise, including when they come from a predictor's output or cache:
    with mhcgnomes' default parsing, which Topiary uses, they are the allele
    groups `Mamu-A*01`, `Mamu-B*008`, ... mhcgnomes resolves them to current
    names only with `use_allele_aliases=True` (pirl-unc/mhcgnomes#216).
    Topiary does not turn that on, because it would rename alleles that are
    accepted today; the error names the current allele where mhcgnomes
    resolves one (`Mamu-A01` to `Mamu-A1*001:01`). See openvax/topiary#582.
  - `H-2-Qa1` and `H-2-Qa2`, which NetMHCpan 4.1 and 4.2 list, are genes to
    mhcgnomes (`H2-T23`, `H2-Q7`) and now raise, including when they come
    from a NetMHCpan cache; so does `Mamu-B17`. Topiary follows mhcgnomes
    here rather than special-casing them (pirl-unc/mhcgnomes#190, #216).
  - A `Pair` that is not a class II alpha/beta heterodimer
    (`HLA-A*02:01/HLA-A*02:02`, or a beta chain written first) now raises.
  - Alleles whose names mhcgnomes says bear on cell-surface expression
    (`cell_surface_expression` low, uncertain or absent: `L`, `Q`, `A`,
    `S`, `C`, or a pseudogene by `Ps` annotation or because mhcgnomes
    curates the gene as one, such as `HLA-H`) are still accepted, with one
    logged warning per allele per process that uses mhcgnomes' published
    meaning of each annotation (pirl-unc/mhcgnomes#217). Splice variants
    without an expression caveat are accepted silently. G/P typing groups are rejected;
    they do not identify one full allele.
  - A missing value (None, NaN, `pd.NA`, blank, `"nan"`) or a non-string
    now raises `AlleleError` instead of being stringified and failing as
    `Could not parse 'nan'`. Unparseable strings raise `AlleleError`
    chained from mhcgnomes' `ParseError` instead of the bare `ParseError`;
    without `species`, the message says that unprefixed names are read as
    human.
- `canonical_allele_names_or_raw` (the pVACseq and LENS readers) keeps
  passing values that are not one allele through unchanged, now including
  serotypes, genes, allele groups and null alleles (which used to be rewritten,
  e.g. `A2` to `HLA-A2`), and logs one warning per distinct such value
  with the reason. It catches only `AlleleError`.
- `canonical_allele_name`, `parse_allele` and
  `canonical_allele_names_or_raw` take `species=`, passed to
  `mhcgnomes.parse(species=...)`, so `canonical_allele_name("Kb",
  species="H2")` is `H2-K*b`.

## 5.110.2

- Fix `CachedPredictor.from_netmhc_stdout` (and `--mhc-cache-format netmhc`)
  with mhctools 4.5.4 and later, which removed `parse_netmhc41_stdout`.
  Looking that parser up failed every classic NetMHC load, versions 3 and
  4 included. The parser read NetMHCpan 4.1 output (and topiary called it
  without the `mode` it required, so version `"4.1"` never worked), so
  `version="4.1"` now raises a `ValueError` that points to
  `from_netmhcpan_stdout`, and `--mhc-cache-netmhc-version` accepts `3`
  and `4`.

## 5.110.0

- Add `select_cleavage_sites` and `cleavage_interval_coverage` for the table
  from `from_cleavage_results` (#288). The first applies one boundary rule
  (`start < source_bond < end`) so consumers stop re-deriving it; the second
  reports how many internal bonds of a candidate interval each model assessed,
  keeping missing scored context distinct from a measured score. Both refuse a
  table holding several source occurrences unless one is chosen, so a cut in
  one copy of a repeated epitope is never pooled with another.

## 5.109.1

- Route Topiary's mhcgnomes allele-name canonicalization through one
  module, `topiary.alleles`. `canonical_allele_name` (strict: raises on an
  unparseable allele) replaces fifteen inline
  `mhcgnomes.parse(...).to_string()` calls, and
  `canonical_allele_names_or_raw` (lenient: passes unparseable values
  through) replaces the identical `_normalize_alleles` copies in the
  pVACseq and LENS readers. Both are exported from `topiary`. The CLI's
  cached-predictor allele lookup still uses mhctools'
  `normalize_allele_name_or_raw`, to match the live predictors. No
  behavior change.

## 5.109.0

- Adopt Varcode 11.1 candidate traversal with Isovar 1.78. Ordinary intronic or
  silent annotations can retain coding alternatives; both mutation-effect
  prediction entry points now use the same candidate-aware fragment selection
  (#559).
- Preserve patient baseline and mutant products, alternative hypotheses and
  candidate paths. Export `varcode_candidate_provenance` for downstream users;
  producer preference, consequence priority and probability remain distinct.
- Keep transcript-expression selection and RNA support semantics intact, and
  verify real splice alternatives, unavailable outcomes and native replay with
  the coordinated Vaxrank 3.49 consumer.

## 5.108.4

- Accept Isovar's unlimited protein-hypothesis limit (`0`) in patient-background
  exports, preserving its distinction from unknown settings (`null`). Dictionary,
  JSON and JSON.gz readers retain the producer's completeness evidence (#561).
- Coalesce identical repeated pair observations from Isovar without summing
  shared RNA support; retain the original export and reject conflicts (#562).

## 5.108.3

- Declare Topiary's own `varcode<11` bound while candidate traversal is
  coordinated with Isovar and Vaxrank (#559). An upstream dependency update
  can no longer widen this compatibility boundary implicitly.
- Check the bound in wheel and source metadata and document the migration.

## 5.108.2

- Require Isovar 1.54.3 or newer so every supported installation includes its
  output-preserving high-depth MT-ND5 support-reconciliation improvement (#556).
- Align the Osteosarc runtime floor with Isovar and test the new minimum and
  latest compatible release. Historical evidence producer pins remain intact.

## 5.108.1

- Use one public `iter_fasta_records` parser for FASTA mapping readers and
  `SelfProteome.from_fasta`. Reject empty headers and sequence-before-header
  consistently, with actionable errors (#549).
- Retain all self-reference records and document mapping readers' existing
  last-record-wins duplicate-ID policy; add paired and composed regressions.

## 5.108.0

- Add `from_cleavage_results` to carry native MHCTools site evidence into
  pandas tables and typed TSV/CSV files, with bond coordinates, exact peptide
  chemistry, occurrence identity, assay/model provenance and unavailable states.
- Preserve native quantitative scores, motif decisions and whole-substrate
  observations separately. Verify real DPP4 output, changed termini and repeated
  occurrences through conversion and reload (#288); no ranking defaults change.

## 5.107.1

- Add a reproducible mypy gate for result tables, cache interfaces, native
  TSV/CSV readers and Isovar comparison readers (#532).
- Correct nullable metadata and cache-container annotations, and annotate
  public return values directly on existing APIs. Check a composed static
  consumer with both accepted and rejected inputs; retain runtime validation.
- Keep the remaining typing scope explicit and defer `py.typed` until the
  installed package has a checked package-wide contract.
- Prepare selected read fixtures before network-isolated tests so empty CI
  caches do not make their outcome depend on test order (#555).

## 5.107.0

- Install Isovar, PirlyGenes, OncoRef and WEIRDO as core dependencies (#520).
  RNA assembly, CTA/expression sources and foreignness no longer require
  installation extras; model selection remains explicit.
- Remove optional-integration skipping and test normal installed-wheel
  workflows. Keep lazy input imports and actionable diagnostics for stale or
  broken installations, using the core dependency version requirements.
- Document the upstream PirlyGenes pin that currently selects OncoRef 1.19.2.

## 5.106.0

- Add `peptide_occurrence_flanks` as the exact, case-sensitive source-window
  geometry rule shared by occurrence consumers (#545).
- Derive missing primary or comparator flanks during occurrence inference when
  their own source sequence and offset are known; reject false termini and
  other explicit context contradictions before prediction.
- Keep occurrence context separate from historical prediction metadata, and
  preserve compatible caller-supplied shorter flanks unchanged. Additive
  rescoring now prefers an exact source window for the new request without
  relabelling an imported score's recorded flank metadata.

## 5.105.0

- Classify each bounded Isovar patient-background protein pair as `identical`,
  `amino_acid_divergent` or `unavailable`, so missing baselines cannot be
  mistaken for observed differences (#540).
- Keep the comparison scoped to the exact exported coding windows, without
  implying whole-protein identity, a unique reference isoform, expression or
  safety evidence.

## 5.104.0

- Add `binding_aware_self_evidence` / `SelfProteome.binding_evidence` with
  explicit model/version/endpoint/context/metric selection and separate
  nearest equally-or-stronger (`self_mimic`) and strongest nearby axes (#412).
- Preserve every tied candidate and origin, supplied observations, missing or
  conflicting measurements and bounded search/prediction completeness through
  the DSL and typed CSV/TSV; do not infer tissue presentation or TCR recognition.
- Extend the all-origin search with an opt-in bounded Levenshtein radius,
  recording missing reference lengths and unsupported sequences explicitly.
- Accept explicitly unknown model lengths when constructing a predictor for
  the public model inventory, retaining None versus empty distinctions (#541).

## 5.103.0

- Add `describe_prediction_models` as one JSON-compatible inventory of the
  configured class, stated method/version, alleles, peptide domain, flank
  limits and per-kind MHC scope already owned by `TopiaryPredictor` (#538).
- Keep duplicate logical models distinct and unknown metadata explicit across
  live and cached predictors, without treating the inventory as replay
  configuration, endpoint policy or observed coverage.
- Demonstrate candidate and junction stages sharing model facts while retaining
  separate, explicit selection and endpoint policies (openvax/vaxrank#718).

## 5.102.0

- Add `read_isovar_patient_background_pairs` for Isovar's versioned
  patient-background comparison export, preserving exact event, hypothesis,
  translation, transcript and pair identities (#536).
- Keep bounded mutant and counterfactual coding windows separate from full
  proteins and prediction candidates, with explicit paired, zero-length and
  unavailable states and no automatic ranking policy.
- Validate construction, observation, phase, edit, interval and RNA evidence
  provenance consistently across mapping, JSON and JSON.gz input doors.

## 5.101.0

- Accept direct `--protein-change` mutations alongside VCF, MAF, inline or
  JSON genomic variants in one prediction/filter/sort pass (#421).
- Add the DSL-visible `mutation_input` column so mixed rows state whether
  genomic evidence can attach, and document explicit evidence policies.
- Preserve every independent variantless mutation effect instead of collapsing
  multiple direct protein changes into one `variant=None` group (#534).
- Register genomic-variant and mutation-effect prediction as conformance twins.

## 5.100.3

- Remove Topiary's last undeclared `typechecks` import and validate mutation
  padding directly at the public API boundary (#488).
- Reject falsy non-integer padding instead of treating it as absent, and add an
  annotated NumPy-style contract for automatic and explicit padding. Track
  package-wide checked typing separately in #532.

## 5.100.2

- Verify exact release-tag push access before any PyPI request, lint, test,
  build, or upload, and refuse pre-existing local or remote release tags (#434).
- Push only the intended release tag after upload, leaving unrelated local tags
  untouched, and document conservative recovery from a post-upload tag failure.

## 5.100.1

- Define `logistic_normalized` as value-at-zero normalization for nonnegative,
  lower-is-better inputs, correcting inaccurate range, asymptote and midpoint
  documentation without changing Vaxrank-compatible scoring behavior (#474).
- Verify the same mathematical contract through the Python API and parsed
  string DSL.

## 5.100.0

- Distinguish Isovar's resolved RNA-protein mutation interval from its
  separately predicted DNA-effect offsets in outcome reports; ambiguous splice
  and start-loss effects keep null DNA offsets instead of borrowing the RNA
  coordinates (#528, [openvax/isovar#81](https://github.com/openvax/isovar/issues/81)).
- Retain `mutation_start` / `mutation_end` as documented compatibility aliases
  for the RNA-local interval, and verify that interval drives fragment
  prediction end to end.

## 5.99.1

- Define `wt_peptide` as a direct same-length unmutated counterpart and keep it
  empty for length-changing indels and frameshifts instead of inventing a
  coordinate-remapped comparator (#411).
- Direct distance-from-self and cross-reactivity workflows to the separate
  `self_nearest_*` contract, with an end-to-end regression test covering both
  comparison paths.
- Track Isovar 1.62.2's occurrence-level SV RNA-support provenance through the
  exact producer, report API and CLI compatibility workflow (#527).

## 5.99.0

- Expose separate C-terminal cysteine/proline and N-terminal
  asparagine/methionine manufacturability properties so Vaxrank can reuse
  Topiary's peptide-property computation without losing scoring-policy detail.
- Derive the existing combined `difficult_cterm` property from its two
  fine-grained terminal flags and verify the shared consumer workflow.

## 5.98.1

- Preserve score-only presentation and processing measurements without
  inventing a raw value during prediction-table normalization, cached import,
  TSV replay or typed reconstruction (#521).
- Record a complete current-dependency replay for four renamed deletion
  effects while preserving the checked historical RNA evidence and outcomes
  (#523).

## 5.98.0

- Preserve declared protein-scan flank window limits in cache identity and
  persistence. Boundary-shortened nonempty flanks no longer reuse scores when
  the protein gains additional context (#517).
- Resolve windows through mhctools 4.5.0's public `protein_flank_lengths()` API.
  Honor zero-sided windows and retain unknown limits in legacy files; ambiguous
  legacy matches require re-prediction or documented original limits.
- Expose `prediction_flank_limits` and `annotate_protein_prediction_context`;
  keep exact peptide input matching independent of scan-window generation.
- Preserve scanner declarations per model/kind in wide output and record
  measurement presence, preventing invented rows with another model's limits.
  Keep mixed-model source filtering consistent through replay (#519).
- Verify downstream workflows with Vaxrank 3.46.15.

## 5.97.0

- Fill cached protein-scan context misses through a compatible fallback's
  protein scanner, batching affected original proteins and preserving existing
  measurements (#307).
- Validate occurrence geometry, kinds, MHC scopes, model versions and complete
  scanner coverage before atomic cache insertion. Persist fresh context keys
  for subsequent offline replay.
- Honor inference flags and known termini during protein scans; expose
  `prediction_matches_protein_context` and `validate_protein_predictions` (#514).
- Normalize matching model-name aliases once and reject contradictory aliases
  in shared prediction-frame conversion (#515).

## 5.96.0

- Add `HistoricalPredictor` to support sparse historical table predictions with
  unknown model versions as a reusable prediction source (#368).
- Preserve genuinely missing or unknown predictor versions without inferring
  them from installed packages or relabeling aggregate prediction methods.
- Support sparse peptide/allele coverage without requiring or fabricating a
  complete Cartesian genotype cross-product.
- Preserve all prediction values, kinds, flanks, genotype scopes, comparators
  (`wt_*`), and source artifact provenance; detect and reject conflicting
  predictions deterministically.
- Add exact occurrence lookup and sparse `rescore_candidates` features with
  explicit source IDs. Fresh predictions use separate calls and prefixes;
  historical sources never fill gaps by silently running a live model (#512).
- Support typed CSV/TSV (including gzip) and Parquet persistence, result
  metadata, and composition through `combine_sources`. Keep the complete
  live-model coverage contract of `TopiaryPredictor` and `CachedPredictor`.
- Verify downstream candidate workflows with Vaxrank 3.46.13.
- Keep boolean and numeric provenance distinct during historical lookup,
  duplicate detection, rescoring and wide-table grouping (#513).

## 5.95.3

- Require pandas 3.x (`pandas>=3,<4`) alongside Python 3.11+ (#496).
- Test current pandas 3.x across Python 3.11–3.14 and the pandas 3.0.0 minimum
  on Python 3.11. Remove obsolete pandas 2 string-inference and Copy-on-Write
  test modes.
- Verify downstream candidate workflows with Vaxrank 3.46.11.
- Pass verified Ensembl references to PirlyGenes CI as a workflow artifact,
  so cache eviction cannot break the required handoff between jobs (#510).

## 5.95.1

- Preserve typed JSON cells and unnamed model labels during CSV/TSV and wide
  replay with pandas 3.1 (#507).

## 5.95.0

- Add optional WEIRDO scoring through mhctools 4.3.0 and the explicit
  `foreignness[weirdo].score` DSL. Preserve existing bare `foreignness`
  annotation expressions and keep the experimental score opt-in (#491, #503).
- Preserve structured measurement context through cache construction, replay,
  concatenation, and CSV/TSV (including gzip) or Parquet persistence. Reject
  contradictory contexts for the same cache key (#501).
- Fix writing tables with all-missing nullable string columns (#502).
- Keep nested mappings distinct from sequences when comparing annotations
  and measurement contexts, preventing silent row collapse (#505).
- Exercise the released model on Python 3.11–3.14 and downstream candidate
  workflows with Vaxrank 3.46.8.

## 5.94.8

- Preserve the human species identity of Osteosarc reference subsets so current
  Varcode selects the correct mitochondrial genetic code. Retain the checked
  MT-ND5 RNA/protein outcome and repeated-translation round trips (#497).
- Verify downstream candidate workflows with Vaxrank 3.46.6.
- Install canonical GRCh37 and GRCh38 references in CI and verify both before
  testing, including when a restored cache is incomplete (#499).

## 5.94.6

- Require Python 3.11+ and test through Python 3.14, retaining pandas 2 and 3
  coverage on Python 3.11 (#492).
- Run public tests and produce coverage when fork PRs cannot access the private
  NetMHC bundle.
- Re-audit the compact Osteosarc fixture against current dependencies, record
  matching run provenance, and reject fixture exports from different inputs.
  RNA evidence is unchanged; five predicted splice summaries are refreshed
  (#494, #495).

## 5.94.4

- Round-trip categorical equality, inequality and membership through both DSL
  renderers and the parser, including negation, escaped strings, quoted column
  names, exact integers and missing-value literals (#472).
- Preserve categorical filters and arithmetic scores through saved selection
  policies and evidence replay without coercing text columns to numbers.

## 5.94.2

- Require gtfparse 3.0.2+ and PyEnsembl 2.24.1+, allowing the current pandas 3
  annotation stack alongside Varcode (#484). Retain pandas 2.2.2+ for Python
  3.10 and explicitly test both pandas 2 and 3 on Python 3.11.
- Select pandas output in both GTF expression readers and verify their
  transcript FPKM values against the same StringTie fixture.

## 5.94.1

- Apply explicit Cufflinks HIDATA expression replacements under pandas
  Copy-on-Write, including an explicitly requested zero. All public Cufflinks
  readers retain the corrected values; the default HIDATA drop policy is
  unchanged (#476, #482).

## 5.94.0

- Add contextual exact-peptide cache queries through the occurrence API, with
  explicit unknown-context handling, per-kind/allele/genotype coverage,
  primary/comparator replay, and version-checked fallback (#468).
- Preserve exact floating-point scores when loading text caches (#477) and
  verify model identity on every fallback batch (#478).

## 5.93.6

- Preserve case-insensitive `none` clip limits and boolean transform parameters,
  including Vaxrank's default percentile-scoring formula (#480).
- Includes the signed-parameter correction from unpublished 5.93.5:

- Decode signed scalar transform arguments and explicit unbounded clip limits
  in the DSL. Reject data-dependent parameters instead of passing expression
  nodes into numerical transforms; preserve negative bounds in saved policies
  (#471).

## 5.93.4

- Preserve arithmetic associativity, complete transform receivers, nested
  comparisons and boolean negation when rendering DSL expressions (#448).
  Saving and reparsing a rendered expression retains its scores and selections.

## 5.93.0

- Report policy coverage separately from score filling and acceptance, with
  explicit occurrence and model-request denominators, missing/failure reasons,
  and distinct raw-row counts that do not multiply allele-free projections (#457).
- Compare complete policy membership and raw scores on the shared assessable
  set; retain unknown criteria, effective scores, definitions and provenance.
  Typed CSV/TSV preserves reports and their replay inputs.
- Exercise the released Vaxrank `openvax-v1` bundle with a synthetic context
  overlay: missing short-flank evidence changes the chosen vaccine window while
  shared assessable scores remain unchanged. No default recipe changes.

## 5.92.0

- Add all-candidate self matching within an explicit same-length Hamming radius
  and exact matching across complete vaccine windows. Retain every origin,
  including shared CTA/non-CTA sequences, with caller-resolved exclusions (#455).
- Preserve supplied presentation observations, allele attribution, conflicting
  predictions and same-allele coverage separately from search completeness.
  Typed CSV/TSV retains evidence and search identity; missing evidence remains
  unknown. Neither presentation nor similarity establishes TCR recognition.
- Test against Vaxrank 3.36.0's published `builtin:openvax-v1` bundle. A synthetic
  consumer workflow changes the selected window using self evidence while
  retaining both intended epitopes and alleles; Topiary adds no selection rule.

## 5.91.0

- Score explicitly identified peptide occurrences with their original flanks,
  coordinates and source evidence, without scanning additional windows. Share
  identical inference inputs while preserving every observation; retain model,
  allele-free/per-allele/haplotype scope and explicit comparator context (#367).
- Reuse occurrence prediction in additive table rescoring, batching compatible
  peptides while retaining original measurements and selection behavior.
- Preserve the canonical prediction schema for empty named-peptide output,
  including explicitly reported all-missing cache batches (#450).
- Match fragment and explicit-occurrence WT scores by declared MHC scope, so
  a different haplotype presenter does not erase the comparator score. Export
  `prediction_mhc_scope` for consumers sharing that identity rule (#453).

## 5.90.0

- Evaluate saved policies at explicit occurrence/allele identity before selecting
  representatives. Retain all evidence, concrete genotype declarations,
  source-local model choices, score fill/gates and exact replay context (#444).
- Add reusable named DSL criteria, explicit composition and ordered tie-breaks,
  with pass/fail/unknown/not-applicable/not-evaluated audit records. Schema 2
  preserves expanded definitions; schema-1 definitions keep their digests (#445).
- Fix context derivation with genotype callbacks and changed mappings (#447).
- Verify released Vaxrank 3.35.0 scoring, window selection, peptide/mRNA
  construction and native dataset reload against the shared policy evaluator.

## 5.89.0

- Save and replay named `SelectionPolicy` definitions with complete DSL expressions,
  method/version selections, ranking settings, and a content digest. Ranked
  exports retain the policy, derivation and separate execution provenance.
  Public mapping IO accepts composed consumer configuration and freezes defaults
  without running predictors or changing scientific defaults (#442, #443).
- Preserve binary floating-point measurements and annotations through typed
  CSV/TSV reload, keeping threshold decisions and scores reproducible (#441).

## 5.88.1

- Prefer the current predictor DataFrame API for cache fallbacks, retaining
  compatibility with predictors that only implement the legacy API (#432).
- Require GTFParse's released Polars deprecation fix and mhctools' predictor
  output handle cleanup. Close a test fixture's input file explicitly.
- Assert expected scientific diagnostics in tests and fail the suite on any
  unexpected warning.

## 5.88.0

- Import native Exacto peptide variants, primary structures and translations,
  retaining original records, DNA/RNA links, alternative ORFs and unknown
  specificity. Validate recovered sequence/novelty geometry against a pinned
  public corpus; preserve transcript-scoped read membership when supplied (#365).
- Combine native observations with reported LENS/pVACseq candidates without
  prediction, preserving evidence through CSV/TSV and explicit rescoring.
  Add optional `read_exacto_fragments` for separate new-window scanning.

## 5.87.0

- Link normalized events, nucleotide ORF hypotheses, full protein products and
  peptide occurrences without collapsing alternative translations or conflicting
  source measurements. Add relational evidence views and explicit RNA count union
  that requires known membership and measurement scope (#370).
- Preserve those identities through long/wide CSV and TSV, original/additive
  ranking and supporting-hypothesis selection. Distinguish known terminal flanks
  from missing flanks in source observation IDs (#435).
- Keep empty-source validation, genotype-aware filtering and output-warning
  tests compatible with pandas 3 (#437).

## 5.86.2

- Make dtype inference explicit when stacking sparse prediction frames and
  grouping null keys, removing pandas FutureWarnings without dropping missing
  measurements or provenance. Clean up warning-producing test fixtures and TSV
  round-trip comparisons.

## 5.86.1

- Reconcile published 5.x release notes, remove completed planning documents and
  duplicate history, and correct installation/consumer documentation.

- Test released Vaxrank 3.32.0, align the Isovar minimum with Osteosarc 0.14, and
  document a repository-local development/release environment. Avoid duplicate CI
  matrices for feature-branch pushes and PR updates.

## 5.86.0

- Centralize CTA membership in `cta_gene_ids(source, tier)` and support explicit
  oncoref/tsarina sources and CTA tiers.

- Record the oncoref authority and selected tier in non-CTA reference identities; add
  the `oncoref` extra. The downloadable proteome artifact remains deferred.

[Changes](https://github.com/openvax/topiary/compare/v5.85.1...v5.86.0)

## 5.85.1

- Isolate each pytest run's temporary root and retry CI dependency installs without
  relaxing requirements.

[Changes](https://github.com/openvax/topiary/compare/v5.85.0...v5.85.1)

## 5.85.0

- Remove `topiary.pypi_release_exists` and the release CLI module from the public
  package; release preflight now lives under `scripts/`.

- Remove tests tied to incidental CI/deployment script text.

[Changes](https://github.com/openvax/topiary/compare/v5.84.3...v5.85.0)

## 5.84.3

- Replace duplicate and vacuous tests with behavioral assertions; no library behavior
  change.

[Changes](https://github.com/openvax/topiary/compare/v5.84.2...v5.84.3)

## 5.84.2

- Remove the obsolete expression specification and document producer-supplied
  `self`/`shuffled` scopes; correct release instructions.

[Changes](https://github.com/openvax/topiary/compare/v5.84.1...v5.84.2)

## 5.84.1

- Document the actual PyEnsembl default-release rule and Topiary's nearest-self
  computation.

[Changes](https://github.com/openvax/topiary/compare/v5.84.0...v5.84.1)

## 5.84.0

- Execute `--protein-change GENE CHANGE`; reject mixing it with genomic inputs until a
  combined contract is supported.

- Correct WT DSL help and display deprecated expression-flag notices.

[Changes](https://github.com/openvax/topiary/compare/v5.83.0...v5.84.0)

## 5.83.0

- Write CLI CSV without a pandas index and with six significant digits; emit complete
  HTML pages and nullable integer WT lengths.

- Preserve source-window order by default and add `output_row` for explicitly sorted
  output. Exact-text/cache replay consumers will see rounded floats.

[Changes](https://github.com/openvax/topiary/compare/v5.82.0...v5.83.0)

## 5.82.0

- Require Osteosarc 0.14 and test its compatible Isovar 1.39.5 and Vaxrank integrations.

[Changes](https://github.com/openvax/topiary/compare/v5.81.0...v5.82.0)

## 5.81.0

- Return exit 1 with concise messages for actionable runtime CLI errors; malformed
  arguments retain exit 2.

- Validate output paths, predictor paths and output-column names before
  prediction/writing.

[Changes](https://github.com/openvax/topiary/compare/v5.80.0...v5.81.0)

## 5.80.0

- Include content and indexed-length digests in `SelfProteome.reference_version`; expose
  `source` and `content_digest` and make reference identities reproducible.

[Changes](https://github.com/openvax/topiary/compare/v5.79.0...v5.80.0)

## 5.79.0

- Route DSL arguments through `as_dsl_node`/`as_dsl_nodes`; accept strings/accessors
  consistently and reject accidental Python booleans.

[Changes](https://github.com/openvax/topiary/compare/v5.78.0...v5.79.0)

## 5.78.0

- Round-trip dict/list cells as declared JSON in CSV/TSV; write structured CLI output
  cells as JSON.

[Changes](https://github.com/openvax/topiary/compare/v5.77.0...v5.78.0)

## 5.77.0

- Require Osteosarc 0.13 and update compatible integration checks.

[Changes](https://github.com/openvax/topiary/compare/v5.76.0...v5.77.0)

## 5.76.0

- Require Osteosarc 0.12 and reuse individual bundle files instead of repeatedly
  exporting the whole corpus.

[Changes](https://github.com/openvax/topiary/compare/v5.75.0...v5.76.0)

## 5.75.0

- Read Sid test records from the shared `openvax-v1` bundle; replace duplicate read
  files and local fixture-generation recipes with shared bundle members.

[Changes](https://github.com/openvax/topiary/compare/v5.74.0...v5.75.0)

## 5.74.0

- Require Osteosarc 0.11.1 and update shared-data and integration APIs.

[Changes](https://github.com/openvax/topiary/compare/v5.73.0...v5.74.0)

## 5.73.0

- Require Osteosarc 0.9 and adopt its `File` API; update integration dependency checks.

[Changes](https://github.com/openvax/topiary/compare/v5.72.0...v5.73.0)

## 5.72.0

- Require Osteosarc 0.7 and use its shared fixture generation API; test compatible
  Isovar and Vaxrank integrations.

[Changes](https://github.com/openvax/topiary/compare/v5.71.3...v5.72.0)

## 5.71.3

- Coalesce identical repeated Isovar translations without multiplying support and
  refresh the Sid regression corpus with Osteosarc 0.7.

[Changes](https://github.com/openvax/topiary/compare/v5.71.2...v5.71.3)

## 5.71.2

- Accept current Isovar protein/SV exports with read, fragment, UMI and junction support
  preserved.

[Changes](https://github.com/openvax/topiary/compare/v5.71.1...v5.71.2)

## 5.71.1

- Import Isovar protein hypotheses without changing default candidate selection; retain
  nucleotide/ORF identities and reject malformed records.

- Preserve literal text, missingness and hypothesis identities through serialization.

[Changes](https://github.com/openvax/topiary/compare/v5.70.2...v5.71.1)

## 5.70.2

- Preserve known-empty terminal flanks separately from missing context through CSV/TSV;
  support Isovar's updated rearrangement provenance.

[Changes](https://github.com/openvax/topiary/compare/v5.70.1...v5.70.2)

## 5.70.1

- Reject conflicting numeric column values within a DSL observation.

[Changes](https://github.com/openvax/topiary/compare/v5.70.0...v5.70.1)

## 5.70.0

- Add SV nomination reports with explicit protein/RNA evidence tiers, candidate-local
  sequence-change ranking and reference-conflict validation.

[Changes](https://github.com/openvax/topiary/compare/v5.69.0...v5.70.0)

## 5.69.0

- Add opt-in partial results with explicit cache-miss reports; accept compatible
  Osteosarc 0.2.3 patch releases.

[Changes](https://github.com/openvax/topiary/compare/v5.68.4...v5.69.0)

## 5.68.4

- Delegate shared Sid fixture generation and verification to Osteosarc's public API.

[Changes](https://github.com/openvax/topiary/compare/v5.68.3...v5.68.4)

## 5.68.3

- Preserve imported mutation geometry and comparator scope; provision and verify the
  dependency-selected Ensembl reference in CI.

[Changes](https://github.com/openvax/topiary/compare/v5.68.2...v5.68.3)

## 5.68.2

- Reject conflicting measurements during DSL evaluation; prefer exact model names and
  reject ambiguous partial matches.

[Changes](https://github.com/openvax/topiary/compare/v5.68.1...v5.68.2)

## 5.68.1

- Refresh installation and consumer documentation; document isolated release
  environments.

[Changes](https://github.com/openvax/topiary/compare/v5.68.0...v5.68.1)

## 5.68.0

- Combine labelled source tables without prediction, preserve original observations, and
  add explicit additive rescoring and duplicate-selection policies.

- Preserve model/version mappings in wide files and verify combined evidence through
  Vaxrank scoring/construction.

[Changes](https://github.com/openvax/topiary/compare/v5.67.1...v5.68.0)

## 5.67.1

- Require Osteosarc 0.1.2 without changing pinned scientific fixtures.

[Changes](https://github.com/openvax/topiary/compare/v5.67.0...v5.67.1)

## 5.67.0

- Require Osteosarc 0.1.1 and delegate catalogue parsing and Sid fixture
  acquisition/generation to its public API.

[Changes](https://github.com/openvax/topiary/compare/v5.66.0...v5.67.0)

## 5.66.0

- Require Python 3.10+ and install Osteosarc, including read-extraction support, as a
  base dependency.

[Changes](https://github.com/openvax/topiary/compare/v5.65.2...v5.66.0)

## 5.65.2

- Quote ambiguous extra-metadata text so line breaks, whitespace and JSON-like strings
  survive CSV/TSV round-trips.

[Changes](https://github.com/openvax/topiary/compare/v5.65.1...v5.65.2)

## 5.65.1

- Reject reserved or malformed top-level extra-metadata keys before opening output
  files; preserve valid structured extras.

[Changes](https://github.com/openvax/topiary/compare/v5.65.0...v5.65.1)

## 5.65.0

- Keep explicit unannotated-region outcomes in RNA audits; delegate data acquisition to
  Osteosarc and include workflow scripts in sdists.

[Changes](https://github.com/openvax/topiary/compare/v5.64.0...v5.65.0)

## 5.64.0

- Separate candidate `fragment_id` from `sample_name`; use the pair for observation
  identity and carry sample labels from fragments into predictions.

- Normalize duplicate content through fragment IO, retain transcript identity, and
  validate Isovar filter outcomes and malformed audit rows.

[Changes](https://github.com/openvax/topiary/compare/v5.63.0...v5.64.0)

## 5.63.0

- Derive fragment identities from producer grouping, add sample labelling, and share
  Isovar result/filter handling.

- Validate optional-dependency floors at runtime and preserve per-entry audit errors.
  Sample identity handling is revised in 5.64.0.

[Changes](https://github.com/openvax/topiary/compare/v5.62.0...v5.63.0)

## 5.62.0

- Add explicit outcomes for all 184 audited Osteosarc entries and
  `describe_isovar_result` for empty/filtered results.

- Reject contradictory fragment IDs before prediction and require Isovar 1.18.1 for
  corrected insertion-boundary evidence.

[Changes](https://github.com/openvax/topiary/compare/v5.61.0...v5.62.0)

## 5.61.0

- Add `join_annotations` for namespaced evidence joins with provenance and a
  reproducible RNA overlay for the archived Osteosarc reports.

[Changes](https://github.com/openvax/topiary/compare/v5.60.3...v5.61.0)

## 5.60.3

- Add source-pinned rearrangement RNA fixtures for GABBR1–SLC29A1 and OTUD7A–FMN1.

[Changes](https://github.com/openvax/topiary/compare/v5.60.2...v5.60.3)

## 5.60.2

- Add original-read GLIS3/KTN1 fixtures with exact reference context and separate
  diagnostic reconstruction from default acceptance.

[Changes](https://github.com/openvax/topiary/compare/v5.60.1...v5.60.2)

## 5.60.1

- Add original-source fixtures for all 21 Osteosarc pVACseq reports while retaining
  missing RNA annotations as missing.

[Changes](https://github.com/openvax/topiary/compare/v5.60.0...v5.60.1)

## 5.60.0

- Require Isovar 1.17.0 for RNA integration and preserve sequenced support under its
  corrected assembly rules.

[Changes](https://github.com/openvax/topiary/compare/v5.59.2...v5.60.0)

## 5.59.2

- Require mhctools 3.44.26 for model provenance; honor missing-provenance options across
  cache loaders and explain generic TSV kind requirements.

[Changes](https://github.com/openvax/topiary/compare/v5.59.1...v5.59.2)

## 5.59.1

- Honor requested peptide lengths in cached protein scans; expose available lengths
  separately from selected scan lengths.

[Changes](https://github.com/openvax/topiary/compare/v5.59.0...v5.59.1)

## 5.59.0

- Show a bounded prediction preview when no output file is requested; add complete CSV
  output through `--output-csv -` and explicit result counts.

[Changes](https://github.com/openvax/topiary/compare/v5.58.0...v5.59.0)

## 5.58.0

- Require Isovar 1.11.0 and update the H1-2 deletion regression to check its supported
  reconstruction.

- Honor requested alleles and lengths in CLI cache mode, reject simultaneous live/cache
  sources, and classify whole-peptide half-life evidence.

[Changes](https://github.com/openvax/topiary/compare/v5.57.0...v5.58.0)

## 5.57.0

- Align declared dependencies with imports, repair GTF expression loading with gtfparse
  2, and remove unused private CLI/filter plumbing.

- Add `PredictorSetupError`, make cache-coverage messages readable to library callers,
  and classify the added pharmacokinetic prediction kinds.

[Changes](https://github.com/openvax/topiary/compare/v5.56.1...v5.57.0)

## 5.56.1

- Expose `CachedPredictorCoverageError` for intentional cache gaps; preserve useful
  file-error messages and let unrelated programming errors propagate.

[Changes](https://github.com/openvax/topiary/compare/v5.55.1...v5.56.1)

## 5.55.1

- Rebind cached protein scans to the requested occurrence's coordinates/flanks and
  reject missing kind/genotype coverage instead of silently dropping it.

- Support structured annotations in wide conversion, report cache coverage errors
  cleanly in the CLI, and fail closed when PyPI release status cannot be verified.

[Changes](https://github.com/openvax/topiary/compare/v5.53.0...v5.55.1)

## 5.53.0

- Expose peptide-aware RNA reconstruction options and integrate whole-peptide half-life
  predictions from mhctools.

[Changes](https://github.com/openvax/topiary/compare/v5.52.10...v5.53.0)

## 5.52.10

- Make CI coverage retries reliable and keep test collection offline.

[Changes](https://github.com/openvax/topiary/compare/v5.52.9...v5.52.10)

## 5.52.9

- Require Isovar 1.7.10 for corrected RNA assembly; test minimum and latest
  supported releases.

[Changes](https://github.com/openvax/topiary/compare/v5.52.8...v5.52.9)

## 5.52.8

- Restrict wheels to runtime packages, preserve source/test resources in sdists, and
  validate packaging metadata.

[Changes](https://github.com/openvax/topiary/compare/v5.52.7...v5.52.8)

## 5.52.7

- Test PirlyGenes both absent and installed in CI.

[Changes](https://github.com/openvax/topiary/compare/v5.52.6...v5.52.7)

## 5.52.6

- Make nearest-self distances symmetric for ambiguous amino acids.

[Changes](https://github.com/openvax/topiary/compare/v5.52.5...v5.52.6)

## 5.52.5

- Use the same Python interpreter for lint, tests and deployment.

[Changes](https://github.com/openvax/topiary/compare/v5.52.4...v5.52.5)

## 5.52.4

- Use a normal, introspectable `ProteinFragment` constructor.

[Changes](https://github.com/openvax/topiary/compare/v5.52.3...v5.52.4)

## 5.52.3

- Cache model-name resolution without mutable function-default state.

[Changes](https://github.com/openvax/topiary/compare/v5.52.2...v5.52.3)

## 5.52.2

- Centralize amino-acid data in a public API.

[Changes](https://github.com/openvax/topiary/compare/v5.52.1...v5.52.2)

## 5.52.1

- Read optional-dependency requirements from package metadata.

[Changes](https://github.com/openvax/topiary/compare/v5.52.0...v5.52.1)

## 5.52.0

- Preserve pVACtools presentation, processing and immunogenicity measurements as native
  prediction rows; share external metric parsing with LENS.

[Changes](https://github.com/openvax/topiary/compare/v5.51.0...v5.52.0)

## 5.51.0

- Use `EvalContext.df` for the frame DSL nodes evaluate; remove the redundant
  `evaluation_df` attribute and document custom-node grouping.

[Changes](https://github.com/openvax/topiary/compare/v5.49.1...v5.51.0)

## 5.49.1

- Harden cross-sample aggregation against equivalent identities and inconsistent
  observations.

[Changes](https://github.com/openvax/topiary/compare/v5.49.0...v5.49.1)

## 5.49.0

- Add strict cross-sample evidence aggregation with explicit units and sample handling.

[Changes](https://github.com/openvax/topiary/compare/v5.48.1...v5.49.0)

## 5.48.1

- Fix lazy discovery of mhctools model names.

[Changes](https://github.com/openvax/topiary/compare/v5.48.0...v5.48.1)

## 5.48.0

- Make evidence units assay-specific and omit unavailable all-null evidence columns
  consistently.

- Coalesce identical cache rows and reject conflicting measurements in both constructors
  and concatenation; correct aggregated pVACseq expression semantics.

[Changes](https://github.com/openvax/topiary/compare/v5.47.0...v5.48.0)

## 5.47.0

- Add symmetric DNA/RNA evidence, canonical VAFs and third-allele counts; preserve
  source-prefixed originals and export `PREDICTION_KEY_COLUMNS`.

[Changes](https://github.com/openvax/topiary/compare/v5.46.0...v5.47.0)

## 5.46.0

- Document source-dependent evidence availability; add `available_evidence_columns` and
  `EVIDENCE_COLUMNS`, and include docs in source distributions.

[Changes](https://github.com/openvax/topiary/compare/v5.45.1...v5.46.0)

## 5.45.1

- Add the downstream consumer guide.

[Changes](https://github.com/openvax/topiary/compare/v5.45.0...v5.45.1)

## 5.45.0

- Replace the earlier count-unit API with canonical `n_rna_*` quantities, explicit
  read/fragment counts, evidence subjects and derivation methods. Remove `count_in`,
  `read_count_subject`, `count_column_for_subject` and `subject_for_method`.

- Keep LENS's unstated-assay VAF distinct from RNA/DNA fractions and stop labelling CDS-
  overlap counts as assembled-protein support. Rename estimated expression to
  `rna_alt_expression`.

[Changes](https://github.com/openvax/topiary/compare/v5.44.0...v5.45.0)

## 5.44.0

- Carry read-count units through fragment prediction and enforce unit-aware access. This
  API is superseded by 5.45.0.

[Changes](https://github.com/openvax/topiary/compare/v5.43.0...v5.44.0)

## 5.43.0

- Record whether read evidence counts reads or fragments. This API is superseded by
  5.45.0.

[Changes](https://github.com/openvax/topiary/compare/v5.42.0...v5.43.0)

## 5.42.0

- Use consistent RNA evidence names for aggregated and all-epitopes pVACseq reports;
  record source-reported estimates.

[Changes](https://github.com/openvax/topiary/compare/v5.41.0...v5.42.0)

## 5.41.0

- Standardize gene-level expression under `gene_expression`.

[Changes](https://github.com/openvax/topiary/compare/v5.40.0...v5.41.0)

## 5.40.0

- Add `fragments_from_variants` for RNA-backed reconstruction through Isovar alongside
  the existing reference-translation path.

[Changes](https://github.com/openvax/topiary/compare/v5.39.1...v5.40.0)

## 5.39.1

- Add composed consumer-workflow regression coverage.

[Changes](https://github.com/openvax/topiary/compare/v5.39.0...v5.39.1)

## 5.39.0

- Keep named-allele peptide-level predictions scoped to their stated allele; preserve
  distinct allele observations.

[Changes](https://github.com/openvax/topiary/compare/v5.38.0...v5.39.0)

## 5.38.0

- Add Isovar-result-to-fragment conversion with lazy optional imports, shared semantic
  fields and recorded evidence derivations.

[Changes](https://github.com/openvax/topiary/compare/v5.37.0...v5.38.0)

## 5.37.0

- Import RNA evidence from LENS and pVACseq with derivation provenance; add estimated
  allele expression and `sequence_source`.

[Changes](https://github.com/openvax/topiary/compare/v5.36.0...v5.37.0)

## 5.36.0

- Include genotype (`allele_set`) in cache identity so different haplotype predictions
  cannot collide.

[Changes](https://github.com/openvax/topiary/compare/v5.35.1...v5.36.0)

## 5.35.1

- Keep missing cache alleles missing instead of creating an allele named `None`.

[Changes](https://github.com/openvax/topiary/compare/v5.35.0...v5.35.1)

## 5.35.0

- Export `fragment_from_effect`, `is_named_version`, `known_versions` and shared
  missing-value helpers.

- Validate fragment padding and clamp sequence/comparator intervals at stop codons.

[Changes](https://github.com/openvax/topiary/compare/v5.34.0...v5.35.0)

## 5.34.0

- Reject selecting missing versions as the string `nan`; avoid fabricating pVACseq
  variant IDs from missing coordinates.

[Changes](https://github.com/openvax/topiary/compare/v5.33.0...v5.34.0)

## 5.33.0

- Support per-peptide allele sets in `EvalContext` and add `describe_default_versions`.

[Changes](https://github.com/openvax/topiary/compare/v5.32.0...v5.33.0)

## 5.32.0

- Add read evidence and per-field knownness to `ProteinFragment`; preserve unknown
  versus zero through IO and accept all dataclass fields during loading.

[Changes](https://github.com/openvax/topiary/compare/v5.31.1...v5.32.0)

## 5.31.1

- Return no nearest-self match for empty length buckets and reject
  annotation/prediction-name collisions during wide conversion.

[Changes](https://github.com/openvax/topiary/compare/v5.31.0...v5.31.1)

## 5.31.0

- Add `default_versions` and `resolve_default_versions`; treat unstated versions as
  missing rather than as selectable model versions.

[Changes](https://github.com/openvax/topiary/compare/v5.30.0...v5.31.0)

## 5.30.0

- Add `read_lens(binding_metrics=...)` overrides with recorded provenance and actionable
  unmapped-column warnings.

[Changes](https://github.com/openvax/topiary/compare/v5.29.0...v5.30.0)

## 5.29.0

- Allow reuse of an `EvalContext` on the same unchanged frame and expose
  `default_methods` on predictors and result filtering/sorting.

[Changes](https://github.com/openvax/topiary/compare/v5.28.2...v5.29.0)

## 5.28.2

- Preserve multiple predictor versions in LENS and wide/long conversion; reject
  ambiguous unqualified version selection.

- Derive MHC class through mhcgnomes rather than allele-name prefixes.

[Changes](https://github.com/openvax/topiary/compare/v5.28.0...v5.28.2)

## 5.28.0

- Recognize additional predictor-version spellings in LENS; warn about unrecognized
  prediction columns while retaining their values.

[Changes](https://github.com/openvax/topiary/compare/v5.27.0...v5.28.0)

## 5.27.0

- Allow custom columns and per-prediction genotype sets in `from_predictions`. Canonical
  method selection remains opt-in and can change a consumer's scores.

[Changes](https://github.com/openvax/topiary/compare/v5.26.0...v5.27.0)

## 5.26.0

- Add `predict_self_nearest` for paired predictions against the nearest self peptide.
  Comparator prediction uses peptide sequence without reference flanks.

- Allow scoped fields in filters, warning when comparator columns are absent. Add
  `from_predictions` and opt-in canonical method resolution.

[Changes](https://github.com/openvax/topiary/compare/v5.22.0...v5.26.0)

## 5.22.0

- Expose `KIND_MHC_DEPENDENCE` and `mhc_dependence`; reject malformed allele-scoped rows
  instead of treating them as allele-free.

[Changes](https://github.com/openvax/topiary/compare/v5.21.1...v5.22.0)

## 5.21.1

- Make sorting with missing values deterministic and independent of input row order.

[Changes](https://github.com/openvax/topiary/compare/v5.21.0...v5.21.1)

## 5.21.0

- Store genotype context in `allele_set`, include it in grouping, and add
  `Column.includes` for set membership.

[Changes](https://github.com/openvax/topiary/compare/v5.20.1...v5.21.0)

## 5.20.1

- Apply the same haplotype projection warnings to labelled and unlabelled kinds.

[Changes](https://github.com/openvax/topiary/compare/v5.20.0...v5.20.1)

## 5.20.0

- Automatically project unqualified allele-free fields, with a warning; continue
  rejecting inconsistent values for one peptide.

[Changes](https://github.com/openvax/topiary/compare/v5.19.0...v5.20.0)

## 5.19.0

- Project allele-free predictions onto explicit patient alleles and preserve that
  evidence through allele-scoped filters.

[Changes](https://github.com/openvax/topiary/compare/v5.18.1...v5.19.0)

## 5.18.1

- Resolve peptide-level projection from the selected model's metadata, reject
  contradictory values and unknown dependence modes, and pass kind support through
  object APIs.

- Apply scoped-field filter restrictions to best-allele fields; these restrictions are
  lifted in 5.26.0.

[Changes](https://github.com/openvax/topiary/compare/v5.18.0...v5.18.1)

## 5.18.0

- Add `peptide_view` with MHC-dependence-aware projection; fix automatic sort direction
  for best-allele fields.

[Changes](https://github.com/openvax/topiary/compare/v5.17.1...v5.18.0)

## 5.17.1

- Expose explicit group keys across DSL operations; preserve null identities and support
  single-column grouping. Context options are keyword-only and empty group-key lists
  raise.

- Fix tissue-expression lookups against current PirlyGenes.

[Changes](https://github.com/openvax/topiary/compare/v5.16.2...v5.17.1)

## 5.16.2

- Add `combine_predictions` for separate predictor runs, with strict coverage
  checks and explicit sparse unions.

[Changes](https://github.com/openvax/topiary/compare/v5.16.1...v5.16.2)

## 5.16.1

- Add `read_pvacseq`, MHC-class filters, mutation-overlap annotations, and categorical
  DSL comparisons.

- Update tissue-expression integration for PirlyGenes 5.1.0.

[Changes](https://github.com/openvax/topiary/compare/v5.15.0...v5.16.1)

## 5.15.0

- Populate raw values from scores for prediction kinds whose values are defined on the
  same [0, 1] scale.

[Changes](https://github.com/openvax/topiary/compare/v5.14.1...v5.15.0)

## 5.14.1

- Require Varcode 4.18.0, which removes PyVCF3 from the runtime import path and
  avoids embedded-R import noise.

[Changes](https://github.com/openvax/topiary/compare/v5.14.0...v5.14.1)

## 5.14.0

- Expose peptide properties as DSL nodes.

[Changes](https://github.com/openvax/topiary/compare/v5.13.0...v5.14.0)

## 5.13.0

- Add best-allele aggregation for haplotype-mode presentation.

[Changes](https://github.com/openvax/topiary/compare/v5.12.0...v5.13.0)

## 5.12.0

- Export `KIND_ALIASES` as a public constant.

[Changes](https://github.com/openvax/topiary/compare/v5.11.0...v5.12.0)

## 5.11.0

- Carry mhctools `kind_support` metadata through Topiary predictors.

[Changes](https://github.com/openvax/topiary/compare/v5.10.8...v5.11.0)

## 5.10.8

- Restore Varcode's CLI argument parser while retaining lazy non-CLI imports.

[Changes](https://github.com/openvax/topiary/compare/v5.10.7...v5.10.8)

## 5.10.7

- Delay Varcode imports until variant-dependent operations run.

[Changes](https://github.com/openvax/topiary/compare/v5.10.6...v5.10.7)

## 5.10.6

- Reduce cache index memory use and speed up peptide/allele/length lookups.

[Changes](https://github.com/openvax/topiary/compare/v5.10.5...v5.10.6)

## 5.10.5

- Use one configurable Python interpreter for deployment and remove stale build outputs
  before packaging.

[Changes](https://github.com/openvax/topiary/compare/v5.10.4...v5.10.5)

## 5.10.4

- Remove experimental colon-separated version syntax; use
  `mhcflurry[release-2.2.0]:ba.score`.

[Changes](https://github.com/openvax/topiary/compare/v5.10.3...v5.10.4)

## 5.10.3

- Accept quote-free model-qualified DSL forms such as `mhcflurry:affinity` and bracketed
  model versions.

[Changes](https://github.com/openvax/topiary/compare/v5.10.2...v5.10.3)

## 5.10.2

- Add `predict_wt=True` and `--predict-wt`; join wildtype scores by model, version,
  kind, allele and peptide length. Rows without a compatible WT peptide retain missing
  scores.

[Changes](https://github.com/openvax/topiary/compare/v5.10.1...v5.10.2)

## 5.10.1

- Report missing CLI inputs and prediction sources as argument errors.

[Changes](https://github.com/openvax/topiary/compare/v5.10.0...v5.10.1)

## 5.10.0

- Add row-aligned `evaluate_scores`, `default_methods` for multi-model DSL evaluation,
  and bare model identifiers in kind brackets.

- Unqualified directional filter comparisons accept a candidate when any model passes.

[Changes](https://github.com/openvax/topiary/compare/v5.9.1...v5.10.0)

## 5.9.1

- Clarify newcomer documentation and add repository contribution/release instructions.

[Changes](https://github.com/openvax/topiary/compare/v5.9.0...v5.9.1)

## 5.9.0

- Rename the self-proteome `scope` argument to `include`; add protected-tissue
  selection, BLOSUM62 distances and one-residue indel candidates.

[Changes](https://github.com/openvax/topiary/compare/v5.8.0...v5.9.0)

## 5.8.0

- Add `SelfProteome` for nearest-self sequence lookup from Ensembl, FASTA or explicit
  peptides, with optional CTA exclusion.

[Changes](https://github.com/openvax/topiary/compare/v5.7.0...v5.8.0)

## 5.7.0

- Preserve separate prediction kinds in cached outputs, parse multi-allele NetMHC output
  correctly, and include flanks in cache keys. Generic TSV caches now require `kind`.

[Changes](https://github.com/openvax/topiary/compare/v5.6.0...v5.7.0)

## 5.6.0

- Add NetMHC-family cache loaders and cache sharding with `concat`/`from_directory`,
  including explicit overlap policies.

- Validate fallback identities and reject saving an unidentified empty cache.

[Changes](https://github.com/openvax/topiary/compare/v5.5.0...v5.6.0)

## 5.5.0

- Add `CachedPredictor` with dataframe, TSV, Topiary and MHCflurry loaders, strict
  model/version identity, and live fallback.

- Add `mhcflurry_composite_version` to identify both package and model-data versions.

[Changes](https://github.com/openvax/topiary/compare/v5.4.0...v5.5.0)

## 5.4.0

- Rename `AntigenFragment` to `ProteinFragment`, `predict_from_antigens` to
  `predict_from_fragments`, and antigen IO helpers to fragment IO helpers. Old Python
  names are removed; existing TSV files remain readable.

- Route variant prediction through fragments while preserving absolute offsets and
  variant metadata. Add `transcript_name`.

[Changes](https://github.com/openvax/topiary/compare/v5.2.0...v5.4.0)

## 5.2.0

- Add the universal `AntigenFragment` record, fragment IO and prediction, and the
  reserved `self_nearest` DSL scope.

[Changes](https://github.com/openvax/topiary/compare/v5.1.0...v5.2.0)

## 5.1.0

- Add `read_lens` and `logistic_normalized`; normalize alleles through mhcgnomes.

[Changes](https://github.com/openvax/topiary/compare/v5.0.1...v5.1.0)

## 5.0.1

- Add `DSLNode.child_nodes()` for custom nodes and preserve row alignment when
  filtering.

[Changes](https://github.com/openvax/topiary/compare/v5.0.0...v5.0.1)

## 5.0.0

- Replace filter/ranker classes with one DSL node tree. Use `parse`, `apply_filter`,
  `apply_sort`, and predictor `filter_by`/`sort_by` arguments; old parser and strategy
  names are removed.

- Add version-qualified fields, expression serialization, and explicit errors for
  ambiguous models and non-boolean filters.

[Changes](https://github.com/openvax/topiary/releases/tag/v5.0.0)

## 4.12.0

**Breaking changes:**

- `topiary.read_tsv` and `topiary.read_csv` now return a `TopiaryResult`
  instead of an `(DataFrame, Metadata)` tuple. Callers using tuple
  unpacking must migrate: `df, meta = read_tsv(path)` →
  `result = read_tsv(path); df, meta = result.df, result.metadata`.

**New features:**

- `TopiaryResult` class bundling a predictions DataFrame with provenance
  (model versions, source files, form, filter/sort history).  Delegates
  common DataFrame operations (`len`, `iter`, `columns`, `shape`, `head`,
  `iterrows`, etc.) so most existing DataFrame-style code continues to
  work.  Provides `to_wide()`, `to_long()`, `to_tsv()`, `to_csv()`,
  `filter_by()`, `sort_by()`.
- `topiary.stack_results([r1, r2, ...])` merges `TopiaryResult`s, unioning
  models (warns on version conflicts), concatenating sources, and
  preserving filter/sort history only if all inputs agree.
- `read_tsv` / `read_csv` accept a `tag=` kwarg to label the source of
  the loaded rows; defaults to the filename.  Auto-populates a `source`
  column on the DataFrame.
- `Metadata` gains a `sources: list[str]` field; the comment block
  supports multiple `#source=...` lines.

**Deprecations (removed in 5.0 alongside the DSL refactor,
[#111](https://github.com/openvax/topiary/issues/111)):**

- `EpitopeFilter`, `ColumnFilter`, `ExprFilter`, `RankingStrategy`
  replaced by a unified `Comparison` / `BoolOp` DSL tree. See the 5.0.0
  entry above for migration details.

## 4.9.0

- Require `mhctools>=3.7.0`.
- Rename CLI sorting flags to `--sort-by` and `--sort-direction`.
- Add Python API `sort_by=` and `.sort_by(...)`, while keeping `rank_by` as a compatibility alias.
- Treat comma-separated `--sort-by` keys as lexicographic tie breakers, with fallthrough on missing values.
- Document upstream `mhctools 3.7.0+` support for multi-predictor CLI invocations, the simplified `Kind` API, and the updated NetChop/Pepsickle behavior.
