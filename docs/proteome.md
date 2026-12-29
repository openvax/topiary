# Whole-proteome prediction pipeline (`topiary predict-proteome`)

`topiary predict-proteome` (backed by :mod:`topiary.proteome`) runs an
end-to-end, species-general multi-model sweep across an entire reference
proteome, custom FASTA/GTF proteoform set, or pre-extracted somatic peptide
table, producing a normalized Parquet archive ready for
[Vaxrank](https://github.com/openvax/vaxrank) and `tsamerge`.

## Architecture and stages

1. **Corpus & lossless multi-context extraction (`load_proteome_corpus`,
   `extract_peptide_contexts`):**
   - Resolves arbitrary species and Ensembl releases via
     [PyEnsembl](https://github.com/openvax/pyensembl) (`--species`,
     `--ensembl-release`), optional noncanonical ORFs and viral catalogs via
     [ORFdata](https://github.com/openvax/orfdata) (`--orfdata-nc-orfs`,
     `--include-viral`, `--collections`), custom protein FASTAs
     (`--proteome-fasta`), or pre-extracted somatic candidate peptide tables
     (`--input-peptides`).
   - Deduplicates identical protein sequences via deterministic integer
     `seq_id` while retaining 100% of `(protein_id, transcript_id, gene_id,
     gene_symbol, biotype, orf_source)` provenance for downstream paralog and
     isoform summing.
   - Extracts candidate k-mers one peptide length `L` at a time, preserving
     every distinct `(peptide, n_flank, c_flank)` flanking context and
     recording skipped non-standard amino acids in `manifest.json`.
2. **Transcript translation efficiency & RNA expression:**
   - Scores or loads transcript-level translation efficiency using
     [ORFdata](https://github.com/openvax/orfdata) (`--translation-model auto |
     simple | joint | table | ribonn | none`), defaulting to the zero-GPU CPU
     model (`simple` on human/mouse, `joint` cross-species transfer on dog and
     other mammals) with configurable damping (`--translation-weight-alpha`).
   - Joins sample linear TPM (`--transcript-tpm`, `--gene-tpm`) or
     [OncoRef](https://github.com/pirl-unc/oncoref) cancer-type proxy
     expression (`--cancer-type`) via `predict_protein_synthesis_rate()`,
     preserving Topiary's explicit `ln_` / `log2_` / `linear_` and `*_rate`
     [abundance vocabulary](expression.md#standardized-4-quantity-abundance-vocabulary-and-protein-synthesis-rate).
   - In `--input-peptides` somatic mode, inherits wildtype-transcript
     translation weights by `transcript_id` (falling back to `gene_id` /
     `gene_symbol`) and computes `alt_protein_synthesis_rate` /
     `relative_protein_synthesis_rate` while leaving unmapped ncORFs as `NaN`.
3. **Multi-model pMHC & antigen processing waves:**
   - Resolves each predictor's flanking radius, length bounds, precursor limit,
     minimum C-flank length, allele dependence, and license tier via
     `mhctools.metadata.predictor_metadata()`, routing each predictor only to
     rows inside its capability envelope.
   - Fails fast at planning time when academic or DTU licensed predictors
     (`HLApollo`, `BigMHC`, `NetMHCpan`, `NetMHCIIpan`, `MixMHCpred`) are
     requested without `--accept-noncommercial` (or when remote DTU runs lack
     `--netmhcpan-tarball` / `MHCTOOLS_DTU_CACHE`).
   - Supports Class I prefiltering (`--prefilter-predictor`,
     `--prefilter-max-rank`) using the `min(pres_pr, ba_pr) <= threshold` union
     across all distinct flanking contexts (preventing un-alkylated MS Cysteine
     bias from dropping binders) plus `--always-include-peptides`, label-blind
     candidate-allele masks (`--candidate-alleles-max-rank`), and on-the-fly
     10,000-peptide reference `%Rank` calibration (`calibration/*_ref10k.parquet`).
   - Dispatches via [runplz](https://github.com/pirl-unc/runplz)
     (`--backend auto | modal | brev | ssh | gcp | aws | slurm | docker | local`)
     into conflict-free container waves (`mhcflurry_gpu`, `torch_pmhc_gpu`,
     `proc_cpu`, `hlapollo_cpu`, `dtu_cpu`), falling back automatically to
     local in-process execution via `mhctools.hardware`.
4. **Incremental Parquet archive & flat materializer:**
   - Persists each wave atomically (`proteins.parquet`, `transcripts.parquet`,
     `peptide_occurrences.parquet`, `contexts.parquet`,
     `processing/<predictor>.parquet`, `pmhc/<predictor>.parquet`,
     `calibration/<predictor>_ref10k.parquet`, optional `rankings.parquet`, and
     `manifest.json`).
   - Resumes by default (`--no-resume` to force recomputation): adding new
     alleles or predictors scores only the missing delta rows while reusing
     allele-agnostic processing scores and already-scored alleles.
   - `materialize_sample_table()` (or `--materialize`) joins the normalized
     archive into a single flat Parquet/TSV/CSV table while keeping canonical
     proteins, CTAs (`is_cta`), and ncORFs (`orf_source`) unified.

## CLI examples

```bash
# Dry-run execution plan (resolves corpus, capabilities, waves, and backend)
topiary predict-proteome \
  --species human --ensembl-release 115 \
  --alleles HLA-A*02:01 HLA-B*07:02 HLA-C*07:02 \
  --model-preset class1-open \
  --lengths 8-12 --flank-length 15 \
  --backend auto \
  --dry-run \
  --output-dir ./human_e115_archive

# Full run with sample transcript TPM, prefilter, and Topiary ranking preset
topiary predict-proteome \
  --species human --ensembl-release 115 --orfdata-nc-orfs ms \
  --alleles HLA-A*02:01 HLA-B*07:02 \
  --model-preset class1-core \
  --transcript-tpm salmon_quant.sf \
  --prefilter-predictor mhcflurry --prefilter-max-rank 0.5 \
  --rank-expr open-source-default \
  --materialize ./sample_full_proteome.parquet \
  --output-dir ./human_e115_archive

# Pre-extracted somatic mutant table (8-15mers) with wildtype translation inheritance
topiary predict-proteome \
  --input-peptides somatic_candidates.parquet \
  --alleles HLA-A*02:01 HLA-B*07:02 \
  --model-preset class1-open \
  --lengths 8-15 \
  --transcript-translation human_e115_translation.parquet \
  --translation-weight-alpha 0.5 \
  --output-dir ./somatic_archive
```

## Python API

```python
from topiary import materialize_sample_table, plan_proteome_run, predict_proteome

# Inspect the execution plan without running models
plan = plan_proteome_run(
    species="dog",
    ensembl_release=115,
    alleles=["DLA-88*508:01"],
    predictors="class1-core",
    backend="auto",
    output_dir="./canine_archive",
)
print(plan.format_summary())

# Execute and materialize a flat sample table
archive = predict_proteome(
    species="human",
    ensembl_release=115,
    alleles=["HLA-A*02:01", "HLA-B*07:02"],
    predictors="class1-core",
    transcript_tpm="salmon_quant.sf",
    rank_expr="open-source-default",
    backend="auto",
    output_dir="./human_e115_archive",
)
flat_df = materialize_sample_table(
    archive.root,
    alleles=["HLA-A*02:01"],
    output_path="./a0201_full_proteome.parquet",
)
```

## Model presets

| Preset | Predictors | License tier |
|---|---|---|
| `fast` | `mhcflurry` | Open-source |
| `class1-core` | `mhcflurry`, `mhcprime`, `pepsickle` | Open-source |
| `class1-open` | `mhcflurry`, `mhcflurry-no-flank`, `mhcprime`, `caphla-el`, `caphla-ba`, `pepsickle`, `deeptap`, `eramer`, `human-tapsmm` (auto-switches to `mouse-tapsmm` for mouse) | Open-source |
| `class1-full` | `class1-open` + `netmhcpan42-el`, `netmhcpan42-ba`, `bigmhc-el`, `bigmhc-im`, `hlapollo`, `netcleave-i`, `merops` | Requires `--accept-noncommercial` |
| `class2-core` | `netmhciipan43-el`, `netmhciipan43-ba` | Requires `--accept-noncommercial` |
| `class2-full` | `class2-core` + `deepmhciipro-el`, `deepmhciipro-ba`, `caphla-el` | Requires `--accept-noncommercial` |
| `processing-full` | `pepsickle`, `netcleave-i`, `deeptap`, `eramer`, `human-tapsmm`, `merops` | Open-source |
| `all-installed` | All open-source Class I/processing predictors (plus licensed models with `--accept-noncommercial`) | Controlled by `--accept-noncommercial` |
