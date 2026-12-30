# Topiary Technical Report

<p class="report-subtitle">Architecture, ranking expressions, self-proteome annotation, and benchmarks</p>

<div class="report-meta">
<span><strong>Software:</strong> Topiary v6.66.0 (Python 3.11+, pandas 3.x), 2026-12-30</span>
<span><strong>Source:</strong> <a href="https://github.com/openvax/topiary">github.com/openvax/topiary</a></span>
<span><strong>Technical Report PDF:</strong> <a href="assets/technical-report/topiary-technical-report.pdf">topiary-technical-report.pdf</a></span>
<span><strong>Preprint Draft (WIP):</strong> <a href="https://github.com/openvax/topiary/blob/master/preprint/topiary-preprint-main.pdf">main.pdf</a> &middot; <a href="https://github.com/openvax/topiary/blob/master/preprint/topiary-preprint-combined.pdf">combined.pdf</a></span>
<span><strong>Benchmarks:</strong> <a href="https://github.com/openvax/topiary/blob/master/examples/technical-report/benchmark_results.json">benchmark_results.json</a></span>
</div>

### Abstract

Topiary is the Python library and command-line tool in the OpenVax stack for predicting, filtering, and ranking MHC-presented epitopes. It accepts somatic DNA variants (including structural variants partitioned automatically from `--vcf`), tumor RNA assemblies (`isovar 2.x`), RNA fusion caller tables (Arriba, STAR-Fusion, generic/pVACfuse/INTEGRATE, Isovar JSON), DNA/RNA noncanonical ORFs (`orfdata`), protein sequences, and reports from external pipelines (pVACseq, LENS, Exacto, and Topiary TSV), normalizes MHC alleles across species with `mhcgnomes`, runs one or more predictors or `mhctools.Panel` compositions through `mhctools` (defaulting to 8–12-mer Class I coverage), and returns a single long or wide pandas DataFrame. Ranking and filtering rules share a single Python and string expression syntax across 19 prediction kinds with explicit MHC-dependence tracking (`single_allele`, `haplotype`, `none`), and can be saved in TSV/CSV file headers so rankings can be replayed later without re-running predictors. This living technical report documents Topiary's v6.66.0 architecture, unified `ProteinFragment` target space, hybrid measured/cohort-proxy expression, standardized 4-quantity protein synthesis rate vocabulary and multi-rank/odds-space ranking DSL, streaming pure-NumPy/PyArrow whole-proteome `topiary predict-proteome` pipeline, Parakeet-accelerated `SelfProteome` indexing and 158-descriptor `topiary.properties` biophysical/SPPS/stability/immunogenicity catalog, human and murine Class I processing and RNA-conditioned APM profiling, ranking expressions, multi-species OncoRef self-proteome and antigen annotation, and related-work comparisons, alongside a five-module live benchmark snapshot spanning human (HLA), mouse (H2), and dog (DLA) epitopes with NetMHCpan 4.2c, MHCflurry 2.5.45, WEIRDO 2.9.7, Varcode 15.21.1, and the 12,107,483-unique-9-mer human AA21 OncoRef proteome bundle (`oncoref 1.67.38`).

---

### Introduction

Choosing candidate epitopes for cancer vaccines, TCR-based therapies, or viral immunology requires linking five stages that are often handled by separate tools:

1. **Antigen sequence generation** from somatic DNA variants (SNVs, indels, frameshifts, splice disruptions, and phased *cis* multi-nucleotide variants whose unphased annotation misclassifies coding consequences [Wang et al., 2020]), tumor RNA assemblies, structural variants, viral open reading frames, or cancer-testis antigen (CTA) catalogs.
2. **Multi-predictor scoring**: the TESLA consortium benchmark (Wells et al., 2020) showed that T-cell immunogenicity depends jointly on pMHC binding affinity, complex stability (Rasmussen et al., 2016), transcript expression, mutant-versus-wild-type binding contrast (agretopicity / DAI; Duan et al., 2014), and pathogen similarity (Łuksza et al., 2017), while also showing substantial disagreement across individual models such as NetMHCpan (Reynisson et al., 2020), MHCflurry (O'Donnell et al., 2020), MixMHCpred (Gfeller et al., 2018), PRIME (Schmidt et al., 2021), BigMHC (Albert et al., 2023), and proteasomal cleavage models such as pepsickle (Weeder et al., 2021).
3. **Ingesting external pipelines**, because translational cohorts routinely combine OpenVax outputs with tables from pVACtools/pVACseq (Hundal et al., 2020), LENS (Vensko et al., 2023), or Exacto.
4. **Self-proteome annotation**, where removing every peptide in the reference human proteome discards actionable CTAs (`PRAME`, `MAGEA4`, `CTAG1B`), whereas whitelisting CTA gene names without checking shared peptides risks cross-reactivity against normal tissues or paralogs, as seen in fatal MAGE-A3 TCR trials involving cardiac *TTN* (Linette et al., 2013; Cameron et al., 2013) and brain *MAGE-A12* (Morgan et al., 2013).
5. **Reproducible ranking**, so filtering thresholds, scoring formulas, and predictor versions are saved alongside results rather than buried in one-off notebooks.

Topiary started in 2015 as a thin wrapper connecting Varcode variant effects to MHCTools binding predictors. It now serves as the central prediction and ranking layer of the OpenVax stack, bridging upstream sequence and reference libraries (`pyensembl`, `varcode`, `isovar`, `mhctools`, `mhcgnomes`, `oncoref`, `pirlygenes`, `weirdo`) to downstream vaccine design in Vaxrank (Rubinsteyn et al., 2017) and multi-pipeline merging (`tsamerge`). A shorter bioRxiv-style snapshot manuscript is maintained separately in `preprint/manuscript.md`.

---

*Architecture*

## Software Architecture

Topiary splits epitope prediction into four stages: input normalization (`ProteinFragment`), predictor execution and caching (`TopiaryPredictor`, `CachedPredictor`), annotation and ranking (`SelfProteome`, ranking expressions, `SelectionPolicy`), and tabular output (`TopiaryResult`).

![Figure 1](assets/technical-report/figures/fig1_workflow.svg)

<p class="figure-caption"><strong>Figure 1. Overview of the Topiary workflow.</strong> Somatic variants, tumor RNA assemblies, protein sequences, and external reports (pVACseq, LENS, Exacto) are translated into candidate peptides, scored across MHC predictors, annotated against the reference proteome and with sequence properties, and filtered or ranked into TSV, CSV, or HTML tables.</p>

### Core Design Choices

- **Cross-species allele normalization (`mhcgnomes`):** Topiary parses all MHC alleles through `mhcgnomes` (`parse_allele`, `canonical_allele_name`, `derive_mhc_class`, `derive_mhc_gene`, `derive_mhc_species`, and DSL accessors `mhc_gene`, `mhc_species`, `mhc_class`) rather than assuming `"HLA-"` prefixes, supporting human (HLA), mouse (H2), dog (DLA), and non-human primate alleles with the same code path.
- **Explicit MHC dependence per prediction kind:** `pMHC_affinity` and `pMHC_stability` are per-allele (`single_allele`), `pMHC_presentation` can be `single_allele` (NetMHCpan EL) or genotype-level (`haplotype` with an `allele_set`, as in MHCflurry), and `antigen_processing`, `foreignness`, cleavage, and pharmacokinetic readouts are allele-free (`none`). Topiary centralizes this mapping in `KIND_MHC_DEPENDENCE` and `mhc_dependence()`, consulting model `kind_support()`, row `allele_set`, and the default table in order so allele-scoped rows with missing alleles are never silently broadcast across other alleles.
- **Consistent missing-value handling:** Missing cells turn into `"nan"`, `"None"`, or `"<NA>"` after CSV export or string conversion. Topiary checks statedness through one helper (`is_stated()` / `stated_values()`) so blank metadata is never treated as a named predictor version.
- **Long and wide table forms:** `TopiaryResult` stores one row per `(peptide, allele, kind, prediction_method_name, predictor_version)`, pivots cleanly between long and wide layouts (`to_wide()`, `to_long()`), and preserves list/dict annotations and policy metadata in `#` header lines of TSV and CSV files.
- **Unified `ProteinFragment` target space across DNA, RNA, fusions, ncORFs, and SVs:** Every antigen producer emits the same `ProteinFragment` record with 0-based half-open `target_intervals`, canonical genomic coordinates, and field-level provenance (`measured` vs. `approximated`). `fragments_from_variants()` routes both DNA-only translation (`varcode>=15.21.9,<16`, including automatic structural-variant partitioning via `VariantCollection.partition_structural_variants()` and DNA-only `orfdata` ncORFs) and RNA-backed assembly (`isovar>=2.36.2,<3`, including `RNACandidateSet` ingestion across all six families: variants, ncORFs, SVs including retained-intron SVs, fusions, viral ORFs, and antigen isoforms). On multi-reading-frame coding loci (such as *CDKN2A* `p16INK4a` / `p14ARF`), `fragments_from_isovar_result()`, `fragments_from_isovar_results()`, and `fragments_from_variants()` emit one fragment per distinct expressed coding reading frame. Standalone or combined RNA fusion caller tables load via `fragments_from_fusions()` (auto-detecting Arriba, STAR-Fusion, generic/pVACfuse/INTEGRATE, and Isovar JSON).
- **Fragment identity and evidence.** Variant and junction factories include target coordinates in candidate identity. The sample distinguishes observations. [Isovar imports](fragments.md#read-live-or-archived-candidates) check the same source and sample for live objects and saved records. Independently sorted identifiers cannot establish a gene and transcript pairing.
- **Reference searches.** Nearest-reference lookup compares blocks on both axes with a 32 MiB budget for the comparison array and distance reduction. The first reference wins ties. Evidence attachment groups by peptide and normalized allele within each query index so independently numbered batches can be combined.
- **Matched-normal DNA.** The DNA comparison indexes original VCF records within the query window, including reference genotypes, no-calls and repeated observations. The patient transcript comparison uses a separate Varcode baseline. The two [reports](api.md#matched-normal-dna) can run together.
- **Protein targets.** A clean junction between intact codons is a zero-width interval. Only peptides crossing that position overlap it. A split codon occupies one residue. Cropping preserves disjoint targets and records the offset within the source sequence. The [fragment guide](fragments.md#read-and-crop-fusion-translations) describes the caller formats and support units.
- **Variant outcomes.** The optional variant table links each genomic input to zero or more fragment IDs. It retains the original source alleles, DNA effects and RNA assessments independently of scoring. Exon annotation uses Varcode on demand. The separate exon table gives reference context for breakpoint positions and uncertain spans. It cannot establish which DNA ends join (genomic adjacencies) or which RNA segments join through splicing (splice junctions).
- **Structural variant RNA assessment.** When RNA reconstruction is requested but Isovar cannot identify a target, the call has `rna_status=no_reconstruction_target` and no RNA outcomes. For each returned result, `describe_isovar_result()` retains the Isovar stop reason, scan counters and limits. An interrupted scan has status `unassessed` and missing counts. A completed scan with no usable reads records zero. Isovar path records distinguish junction-crossing fragments from exact support spanning both anchors. Splice-ambiguous and regional paths remain visible even if zero reads qualify as event evidence. Two overlapping reads can link a junction to a splice site even when no fragment spans the full window. Topiary retains the overlap length, read names and compatible transcript IDs separately from exact window counts. Counts on overlapping paths are never summed.
- **Transcript product comparison.** An optional Varcode analysis compares complete cDNA and protein sequences separately with annotated isoforms and each hypothesis’s own paired baseline. Missing or partial normal products can prevent a definitive negative. A synonymous CFTR substitution at GRCh37 chr7:117171154 T>C changes the cDNA of ENST00000003084 while retaining the reference protein. For each changed or uncertain peptide window the report gives the cDNA interval, junctions, shifted or changed residues, exact normal matches and possible encodings. A separate comparison uses the patient’s modeled copies of the same transcript. A phase-dependent match or sparse germline coverage leaves the whole-product comparison unresolved. This analysis leaves fragment selection unchanged.
- **Initiation predictions.** [ORFdata](https://github.com/openvax/orfdata) supplies relative reporter efficiencies and 95% bounds from [Noderer et al., Table S2](https://doi.org/10.15252/msb.20145136). Varcode compares each catalog open reading frame with its paired DNA baseline. For small variants, Isovar restores the focal reference allele on the same RNA background. A protein gets a shared estimate only when the contributing contexts agree. Exploratory RNA starts retain their individual predictions. These values provide no direct evidence of translation in a sample.
- **Matched-normal sequence comparison.** The comparison columns remain in the report header even when no tumor alleles pass input filters. For eligible alleles, Topiary queries Varcode's interval index for nearby normal calls. It replays both alleles on a shared reference interval with `compare_variant_sequences`. Varcode checks whether multiple edits occur on a common chromosome copy. Shared phase-set numbers in separate VCFs cannot establish this. For repeated VCF records, the report uses each observation’s genotype before replaying identical edits once per chromosome copy. The report retains the indices of every contributing normal record. Differences in read depth across files preserve concordant genotypes. Conflicting genotypes halt comparison. Topiary writes and closes the requested variant and exon tables before replacing either destination. The default search allows 100 flanking bases, 64 records per side, 64 comparisons and 10,000 bases per reference interval or inserted sequence. Original calls, exact allele overlap and unresolved or unassessed outcomes remain separate. A local DNA match does not establish germline origin or expression.
- **Matched-normal evidence.** With somatic variants, the CLI applies Varcode's default 10,000-base flanks around somatic spans and breakend mates when loading normal DNA. Scope and exact allele overlap policy are configurable. Reference translation and RNA phasing share the resulting baseline. Isovar records matched-normal RNA source, status, and alternate, reference and other read counts separately. Unassessed counts remain null through fragment export and replay. Control observations leave tumor support and selection unchanged.
- **Explicit RNA recovery policies and 8–12-mer Class I defaults:** When local short-read RNA assembly fails or truncates flanks, `reference_fallback` (`"never"`, `"rna_alt"`, `"always"`) and `min_flank_aa` provide explicit opt-in recovery with distinct provenance (`predicted_effect_rna_alt_confirmed`, `isovar_assembly_with_reference_flank`) rather than silent fallback. Class I defaults span `(8, 9, 10, 11, 12)` (`DEFAULT_CLASS1_EPITOPE_LENGTHS`, aligned with `mhctools>=4.30.0`) so 12-mer neoantigens are scored without manual length overrides. `TopiaryPredictor` supports protein-window predictors, whole-peptide epitope models, and `mhctools.Panel` compositions in one call.
- **Candidate windows and scoring context.** The longest requested peptide sets the candidate span, including during fragment export. Automatic padding also retains the flanks declared by the scanner. For a 12-mer and five residues of context per side, this requires 16 residues on each side of a substitution. Nested panels share scan lengths. Each step checks for unknown residues in its own input and records its inference limits for cache replay. An unbounded step retains the full reference translation without expanding the candidate region. RNA assembly can supply less context and reference extension remains opt-in.
- **Batching across variants.** [MHCTools](https://github.com/openvax/mhctools) formats full and selected scans in batches. For [MHCflurry](https://github.com/openvax/mhcflurry), distinct inputs include both flanks. Target-only scans pass eligible windows to native and cached predictors at their original coordinates, including native steps in panels. Whole-protein scanners score intact inputs before row selection. Wild-type predictions use a separate batch. The CLI writes gzip-compressed tables for paths ending in `.tsv.gz` or `.csv.gz`.
- **Unit-typed and hybrid gene expression:** `load_gene_expression()` validates linear TPM units (rejecting raw counts or FPKM), rolls up transcript quantifications (`salmon`, `kallisto`, `piscem`, `oarfish`) to genes while preserving GENCODE `_PAR_Y` suffixes, and attaches `"measured"` TPM onto fragments. `load_cohort_proxy_expression()` (`--cancer-type`) supplies `"approximated"` OncoRef cohort medians only for genes still missing measured patient expression (`overwrite=False`), letting downstream filters separate patient RNA from cohort priors.
- **Standardized 4-quantity protein synthesis rate and uncompressed odds/multi-rank scoring:** `predict_protein_synthesis_rate()` and `attach_protein_synthesis_rate()` take a single `transcript_translation=` input with explicit `ln_` / `log2_` / `linear_` scale prefixes (auto-reading self-describing `orfdata` tables and refusing to guess on bare mappings) to separate mRNA abundance (`peptide_tpm = sum_{t: p in ORF(t)} TPM(t)` over coding isoforms and paralogs, excluding retained-intron/NMD/non-coding biotypes with Ensembl release provenance checks), turnover-free per-mRNA translation scales (`ln_translation_efficiency_residual` / `units="ln_compositional_regression_residual"` via `exp(score)` -> `relative_translation_weight`, `ln_translation_efficiency` via `exp(alpha * score)`, `log2_translation_efficiency` via `2^(alpha * score)`, and direct `linear_translation_rate` -> `translation_rate`, preserving explicit `NaN` for unannotated 5' UTRs and rejecting `linear_mean_ribosome_load` from log exponentiation), nascent protein production rate (`protein_synthesis_rate` and `relative_protein_synthesis_rate`, kept `NaN` in DNA-only mode), and steady-state MS proteomics (`protein_abundance`), without GPU runtime dependencies. In `topiary.ranking`, `mhc_gene`, `mhc_species`, `mhc_class`, vectorized `where()`, `.odds(max_p=0.9999)`, `.inv_rank(floor=0.01)` / `inv_rank()`, weighted NaN-safe `geomean()` / `mean()`, `inv_rank_geomean()` (Soft-AND), `inv_rank_mean()` (Soft-OR), `odds_synthesis_expression()`, and `inv_rank_synthesis_expression()` compose species-general, batch-invariant ranking policies directly in Python and string DSL.
- **Whole-proteome multi-model orchestration (`topiary.proteome`, `topiary predict-proteome`):** `predict_proteome()`, `predict_cell_line()`, `plan_proteome_run()`, `describe_cell_line()`, `load_proteome_corpus()`, `extract_peptide_contexts()`, `resolve_allele_panels()`, `load_sample_genotypes_file()`, `build_allele_compatibility_matrix()`, `build_adaptive_prefilter()`, `load_hitlist_cell_line_ligands()`, `dispatch_runplz_dag()`, `inspect_proteome_status()`, `estimate_proteome_cost_and_schedule()`, `calibrate_estimate_from_pilot()`, `ProteomeProgressTracker`, `load_proteome_run_spec()`, `predict_proteome_from_spec()`, and `materialize_sample_table()` execute species-general Ensembl/`orfdata` ncORF/custom-FASTA proteomes plus additive somatic overlays (`--extra-variants`, `--extra-proteins`, `--extra-peptides`) across public human population, public cell-line (`hitlist.mhc_genotypes` with public `hitlist.line_expression` / `oncoref` HPA+CCLE RNA TPM and optional Hitlist DIA/DDA MS MHC ligand attachment), Class II, and non-human MHC allele panels (`global100-class1`, `iedb27-class2`, `broad-human`, `tsarina-all`, `mouse-c57bl6`, `mouse-balbc`, `dog-common`, `macaque-mamu`) plus user-supplied `--samples-file` configs and customizable multi-model presets (`proteome-open`, `proteome-full`, `class1-open`, `class2-open`, plus `--add-predictors`/`--exclude-predictors`). Runs stream one allele at a time into immutable ZSTD + `BYTE_STREAM_SPLIT` `float32`/`float16` per-allele Parquet files (`pmhc/<predictor>/<SAFE_ALLELE>.parquet`, schema v2 with v1 read compatibility) and per-sample joint haplotype files (`haplotype/<predictor>/<SAFE_SAMPLE>.parquet`), supporting cross-archive per-allele/processing/matching-genotype haplotype reuse (`reuse_archives=`), optional `uint32` `context_id` compaction, planning-time `Predictor x Allele` species/class routing, species-aware `Pepsickle`, exhaustive default scoring with optional multi-model adaptive per-allele union screening, on-the-fly 10,000-peptide reference `%Rank` calibration, 4-stage concurrent `runplz` cloud DAG execution with native `s3://`/`r2://`/`gs://`/`b2://`/`shared://`/`modal://` storage URIs, small-job local fast-path, retries, `--detach`/`--status`, two-layer pre-flight wall-time/compute/storage/transfer cost estimation (`runplz.prices`, `runplz.performance.Workload`, `runplz.planning.plan_call`), `--max-cost-usd` guardrails, `--pilot` 1-shard calibration, live `progress.json`/`progress.jsonl`/`dashboard.html` tracking (`runplz.monitor` + `runplz.dashboard.render`), `--spec` replay, and `orfdata` CPU translation scoring with automatic wildtype-transcript inheritance for somatic overlays.
- **External report cohabitation:** `load_external_source()` and `evaluate_external_source()` auto-detect LENS, pVACseq, Exacto, and Topiary TSV reports into aligned `ProteinFragment`s plus normalized long-form carried predictions, evaluating exact reported occurrences under `"keep"`, `"augment"`, or `"rescore"` policies without re-slicing extra windows.
- **Multi-species OncoRef antigens, AA21 bundles, and fail-closed I/O:** Antigen/CTA membership and role-based filtering query `oncoref.antigens` (`oncoref>=1.67.38`) across human, mouse, and dog with AA21 sequence-bundle support and GENCODE `_PAR_Y` preservation. Fragment TSV, provenance sidecar, and expression-join paths fail closed on literal `NAN`/`NAT` sequences, colliding JSON/expression keys, and conflicting provenance or metadata rows, while `serializable>=2.0.0` and vectorized `topiary/io.py` serialization keep 100k-row TSV/TSV.GZ exports sub-second to ~1.6 s.

**Table 1. Software versions recorded in the live benchmark snapshot (`examples/technical-report/benchmark_results.json`; Topiary v6.66.0 targets `serializable>=2.0.0,<3.0.0`, `varcode>=15.21.9,<16`, `isovar>=2.36.2,<3`, `mhctools>=4.52.36`, `pyensembl>=2.48.2,<3.0.0`, `orfdata>=0.81.1,<1`, `oncoref>=1.67.38`).**

| Package | Version | Role |
|---|---|---|
| `topiary` | 6.40.0 | Orchestration, ranking expressions, `SelectionPolicy`, `SelfProteome`, `CachedPredictor`, CLI |
| `mhctools` | 4.43.0 | Predictor interface (`NetMHCpan`, `MHCflurry`, `WEIRDO`, `TAPSMM`, `Kind`, `PeptideInput`, `MeasurementContext`) |
| `mhcgnomes` | 3.106.0 | Cross-species MHC allele parsing and normalization (HLA, H2, DLA, Mamu) |
| `mhcflurry` | 2.5.45 | Open-source Class I affinity, processing, and presentation predictor (`release-2.3.0` models) |
| `NetMHCpan` | 4.2c | Pan-allele Class I binding (`BA`) and eluted-ligand (`EL`) predictor |
| `varcode` | 15.21.1 | Variant effects, `collapse_cis=True` haplotypes, complete-CDS NMD, SpliceAI, VCF 4.5, ORF annotations |
| `pyensembl` | 2.48.0 | Local Ensembl genome and proteome database (GRCh38 Ensembl 93 in Module 2) |
| `isovar` | 2.34.3 | Tumor RNA-seq mutant protein assembly, six-family candidate export, and read/fragment support |
| `oncoref` | 1.67.38 | Verified offline human/mouse/canine AA21 proteome bundles and safety roles |
| `weirdo` | 2.9.7 | Peptide foreignness scoring |
| `orfdata` | 0.77.0 | Noncanonical ORF catalogs and translation initiation scoring |
| `pirlygenes` | 6.4.11 | Tissue and tumor gene expression tables |
| `pandas` / `numpy` | 3.1.2 / 2.5.5 | Tabular execution and numerical arrays |

---

*Results*

## Scoring Across Predictors and Species

Module 1 evaluated 15 viral, somatic, and CTA epitopes across human (HLA), mouse (H2), and dog (DLA) alleles with live NetMHCpan 4.2c (`-BA` and `EL`), MHCflurry 2.5.45, and WEIRDO 2.9.7 foreignness.

![Figure 2](assets/technical-report/figures/fig2_species_affinity.svg)

<p class="figure-caption"><strong>Figure 2. Predicted MHC binding affinity by species and antigen source (Module 1).</strong> NetMHCpan 4.2c IC<sub>50</sub> (nM, log scale; lower indicates tighter binding; reference lines at 50 nM and 500 nM) across 15 epitopes grouped vertically by species (Human HLA, Mouse H2, Dog DLA) and colored strictly by antigen source (viral/model antigen, somatic mutation, or cancer-testis antigen).</p>

![Figure 3](assets/technical-report/figures/fig3_mutant_vs_wt.svg)

<p class="figure-caption"><strong>Figure 3. Mutant versus wild-type MHC binding affinity across somatic epitopes (Module 1).</strong> Paired NetMHCpan 4.2c IC<sub>50</sub> values for wild-type (open circles) and mutant (filled circles) peptides across human, mouse, and canine epitopes. Pairs where the mutant binds at least 1.5&times; tighter than wild-type (<code>ARHGAP5 T437I</code>, 10.45&times;; <code>KRAS G12D</code>/<code>HLA-C*08:02</code>, 5.89&times;) are highlighted in teal.</p>

### Findings

- **Concordance and divergence between predictors:** NetMHCpan and MHCflurry agreed closely on canonical strong binders such as Influenza M1 `GILGFVFTL` (10.68 vs. 25.84 nM), CMV pp65 `TPRVTGGGAM` (4.74 vs. 14.43 nM), `PRAME 435` `NLTHVLYPV` (6.66 vs. 13.04 nM), and `MAGEA4 230` `KVLEHVVRV` (13.34 vs. 14.43 nM). They diverged sharply on two well-known non-canonical binders: *KRAS* G12D / `HLA-C*08:02` (`GADGVGKSA`; Tran et al., 2016) scored 108.83 nM under MHCflurry (33.7× tighter than wild-type `GAGGVGKSA` at 3,672.09 nM) versus 5,398.34 nM under NetMHCpan (still a 5.89× mutant-over-WT gain vs. 31,771.16 nM WT), and NY-ESO-1 (`CTAG1B 157`, `SLLMWITQC`) scored 375.32 nM under MHCflurry versus 4,321.97 nM under NetMHCpan. On `ARHGAP5 T437I` (`EMKEKFKKI`, `HLA-B*08:01`), NetMHCpan predicted a 10.45× mutant-over-WT gain (82.47 vs. 861.80 nM), while MHCflurry predicted 24.05 vs. 100.73 nM (4.19×). Live WEIRDO 2.9.7 foreignness scored all 10 human peptides through `mhctools.WEIRDO` (0.8574–0.9626).
- **Cross-species alleles:** Murine (`H2-K*b`, `H2-D*b`) and canine (`DLA-88*501:01`, `DLA-88*034:01`) panels ran through the same `TopiaryPredictor` call, scoring OVA `SIINFEKL` (26.80 nM, EL 0.9187), B16 `Phip T441N` (470.34 nM, EL 0.4871), and canine osteosarcoma *TP53* `KTYQGNYGF` (129.26 nM, 0.018% rank, EL 0.6581).
- **Python and string expression parity:** Topiary exposes all 19 `mhctools.Kind` accessors in both Python (`Affinity <= 500`, `wt.Affinity.value > Affinity.value`) and string (`parse("affinity <= 500")`, `parse("wt.affinity.value > affinity.value")`) forms, producing identical filtered DataFrames.

**Table 2. Multi-predictor, multi-species benchmark panel (Module 1, NetMHCpan 4.2c, MHCflurry 2.5.45, and WEIRDO 2.9.7).**

| Species | Epitope | Category | Allele | Peptide (WT) | NetMHCpan IC<sub>50</sub> (nM) | NetMHCpan EL | MHCflurry IC<sub>50</sub> (nM) | MHCflurry Pres | WEIRDO | WT/Mut IC<sub>50</sub> Ratio |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Human | Flu M1 | Viral | `HLA-A*02:01` | `GILGFVFTL` | 10.68 | 0.7110 | 25.84 | 0.8500 | 0.9170 | — |
| Human | CMV pp65 | Viral | `HLA-B*07:02` | `TPRVTGGGAM` | 4.74 | 0.9377 | 14.43 | 0.9418 | 0.9346 | — |
| Human | HPV16 E7 | Viral | `HLA-C*03:04` | `RAHYNIVTF` | 38.55 | 0.6847 | 35.53 | 0.9659 | 0.8870 | — |
| Human | KRAS G12D | Somatic | `HLA-A*11:01` | `VVGADGVGK` (`VVGAGGVGK`) | 426.56 | 0.4965 | 126.93 | 0.6651 | 0.9626 | 0.60× |
| Human | KRAS G12D (C08) | Somatic | `HLA-C*08:02` | `GADGVGKSA` (`GAGGVGKSA`) | 5,398.34 | 0.1114 | 108.83 | 0.5018 | 0.9466 | 5.89× (33.7× MF) |
| Human | BRAF V600E | Somatic | `HLA-A*03:01` | `KIGDFGLATEK` (`KIGDFGLATVK`) | 133.99 | 0.8822 | 47.31 | 0.8828 | 0.9421 | 0.79× |
| Human | ARHGAP5 T437I | Somatic | `HLA-B*08:01` | `EMKEKFKKI` (`EMKEKFKKT`) | 82.47 | 0.8804 | 24.05 | 0.9153 | 0.9399 | 10.45× |
| Human | PRAME 435 | CTA | `HLA-A*02:01` | `NLTHVLYPV` | 6.66 | 0.3716 | 13.04 | 0.8888 | 0.8710 | — |
| Human | MAGEA4 230 | CTA | `HLA-A*02:01` | `KVLEHVVRV` | 13.34 | 0.9884 | 14.43 | 0.9890 | 0.9328 | — |
| Human | CTAG1B 157 | CTA | `HLA-A*02:01` | `SLLMWITQC` | 4,321.97 | 0.0204 | 375.32 | 0.2207 | 0.8574 | — |
| Mouse | OVA 257 | Model | `H2-K*b` | `SIINFEKL` | 26.80 | 0.9187 | — | — | — | — |
| Mouse | B16 Phip T441N | Somatic | `H2-K*b` | `VIHAVNNM` (`VIHAVTNM`) | 470.34 | 0.4871 | — | — | — | 0.52× |
| Mouse | B16 Wdr13 S460I | Somatic | `H2-D*b` | `SAPVLDVIV` (`SAPVLDVSV`) | 1,233.88 | 0.5371 | — | — | — | 0.62× |
| Dog | WLOS TP53 mut1 | Somatic | `DLA-88*501:01` | `NSFEVCVCA` (`NSFEVRVCA`) | 8,572.35 | 0.0010 | — | — | — | 1.10× |
| Dog | WLOS TP53 mut2 | Somatic | `DLA-88*034:01` | `KTYQGNYGF` (`KTYQGSYGF`) | 129.26 | 0.6581 | — | — | — | 0.72× |

### MHCflurry scoring on an NVIDIA T4

On 18 December 2026 we compared two releases of [MHCTools](https://github.com/openvax/mhctools/pull/748) on one Google Cloud NVIDIA T4. Version 4.29.1 reuses the affinities calculated for [MHCflurry](https://github.com/openvax/mhcflurry) presentation when reporting per-allele predictions. We kept Topiary 6.22.0, MHCflurry 2.5.45 (models 2.3.0), PyTorch 2.9.1 and CUDA 12.8 fixed.

| Median time for 480 fragments | MHCTools 4.29.0 | MHCTools 4.29.1 | Speedup |
|---|---:|---:|---:|
| Topiary fragment scoring | 35.634 s | 18.102 s | 1.97× |
| MHCflurry call within scoring | 24.437 s | 6.813 s | 3.59× |

Each of six fresh processes warmed up on two fragments before timing `TopiaryPredictor.predict_from_fragments`. We synchronized CUDA at both boundaries and confirmed that linear and convolution layers ran on the GPU. The times exclude model loading, fragment generation and file output. The [run data](https://github.com/openvax/topiary/blob/master/examples/technical-report/mhcflurry_t4.json) give the interleaved order, inputs and individual timings.

We scanned 480 deterministic 23-residue fragments, including ten repeated inputs, across five HLA alleles and peptide lengths 8–12. Each run sent 32,900 distinct peptide and flank combinations to the model in one call and returned 235,200 rows.

Separately, we used [Vaxrank’s eight public COLO829 variants](https://github.com/openvax/vaxrank/tree/12b6d88de7a07de4a9bf55c719cd08ae361108c7/tests/data/hcc1395_colo829_original) to check target-overlapping predictions. Varcode 15.2.1 translated the GRCh38 reference with 16 residues of padding per side. Isovar 2.8.5 requested 33 residues from RNA reads (SRR8615617). Both paths retained all eight variants, with 2,800 DNA rows and 2,478 RNA rows per run.

Relative to the first 4.29.0 run, fragment IDs, offsets, peptides, prediction kinds, alleles and flanks matched on all three inputs. Maximum absolute score difference was below 1.8 × 10⁻⁷ and maximum relative affinity difference was below 1.9 × 10⁻⁶. These measurements cover one GPU and workload. They do not establish cohort sensitivity or performance on other devices.

---

*Results*

### Class I scoring

[Topiary's class I predictors](class1.md) combine outputs of individual
[MHCTools](https://github.com/openvax/mhctools) models. Processing uses
component reference moments from 5,000 human 8–12mers sampled from
Ensembl GRCh38 release 110 canonical proteins (seed 2026). The processing
score is the sigmoid of the weighted standardized features. Its approximate
percentile uses the Gaussian upper tail. Empirical component quantiles
are recorded separately in `class1_processing_calibration.json`.

[Per-occurrence evidence](class1.md#share-precursor-scores-between-models)
retains individual DeepTAP and optional ERAMER predictions by extension
length. Both recipes can reuse one DeepTAP batch. Processing takes the
maximum over eligible zero- to four-residue extensions by default.
Presentation selects a different subset of the same substrates. Missing
eligible measurements raise an error. At a known protein start there
is no N-terminal extension and the mature TAP score remains available.
ERAMER reports trimming evidence separately. For recipes that include
Pepsickle, complete and selected protein windows retain the original
cleavage profile. This preserves the C-terminal no-cut rule without
treating a short peptide fragment as a complete protein.

The [fixed presentation recipe](https://github.com/openvax/mhctools/blob/f8f7164/docs/technical-report.md#class-i-presentation-ranking)
uses the raw MHCflurry score (40%), negative log10 NetMHCpan binding and
eluted-ligand percentiles (20% each, rounded zeros replaced by 0.0005),
and mean DeepTAP score for available three- and four-residue extensions
(20%, zero standardized contribution if neither exists). With measured
alternate TPM, scale these terms by 0.65 and add 0.35 times standardized
log2(1 + alternate TPM). Reference moments use 86,358 COLO829 and HCC1395
candidates (overridable via `calibration=`), with TAP moments taken from
the 11,607 screened candidates with available precursors. The sigmoid gives
a ranking score. The separate
[selection policies](class1.md#choose-a-policy-for-an-existing-report)
(`class1_dna_only`, `class1_rna_precision`, `class1_rna_high_sensitivity`)
floor percentile ranks at 0.01 and standardize `log2(1 + alt_tpm)` against
fixed reference moments (`DEFAULT_RNA_EXPRESSION_REFERENCE`) so post-filter
`alt_tpm >= 0.25` truncation does not penalize low-expression true binders;
standalone component columns can also be combined inline via
`class1_processing_expression()`. Both designs are exploratory. The 12
observed ligands used for model selection cannot establish performance in
independent samples.

For sample-specific processing context, `topiary.apm_conditioning` derives
provenance-preserving states from RNA expression (`infer_proteasome_state()`
blending constitutive vs. immunoproteasome `Pepsickle` cleavage via
`PSMB8/9/10` vs. `PSMB5/6/7` while keeping `PSMB11` separate,
`infer_er_trimming_state()` for `ERAP1`/`ERAP2` with optional `erap1_allotypes`
and `erap2_null` genotype context, `select_endolysosomal_panel()` across
endolysosomal and inflammatory proteases including `mhctools>=4.48.1`
quantitative EMBL-EBI MEROPS P4-P4' PWMs `merops-ctsl-pwm` and
`merops-lgmn-pwm`, activation-gated `CTSL`/`LGMN`/`ELANE`/`PRTN3`/`CTSG` motif
tracks, pH-scoped legumain selection, exact-substrate reference catalogs,
endogenous cystatin (`CST3`/`CSTB`/`CSTA`/`CST7`) and serpin
(`SERPINB1`/`SERPINB6`/`SERPINB9`/`SERPINA1`) inhibitor co-expression tracking,
and bone-marrow-packaged neutrophil granule caveats, and
`select_cytosolic_peptidase_panel()` across the 12 curated human cytosolic
peptidases `TPP2`, `NPEPPS`, `THOP1`, `NLN`, `NRDC`, `IDE`, `LAP3`, `BLMH`,
`DPP8`, `DPP9`, `PREP`, and `XPNPEP1`) with explicit enzyme-class
RNA-to-activity reliability tiers (`APM_RNA_ACTIVITY_RELIABILITY`,
`apm_rna_activity_reliability`) without changing unconditioned defaults,
fabricating enzyme activation states from mRNA, or inventing values for
unmeasured genes.
For murine (`Mus musculus` / H2) studies, `MouseClass1Processing`,
`mouse_class1_processing_expression()`, and `mouse_class1_*` selection
policies combine all-mammal `Pepsickle(human_only=False)` cleavage with
Burgevin 2008 `mhctools.MouseTAPSMM` transport calibrated against 5,000
random 8–12mers from 21,534 canonical Ensembl GRCm39 Release 115 mouse
proteins (`mouse_class1_processing_calibration.json`). Host-species guards
(`check_predictor_species()`, `alleles_incompatible_with_species()` via
`mhcgnomes`) reject mismatched human/murine predictors (`Class1Processing`,
`Class1Presentation`, `MouseClass1Processing`, `HumanTAPSMM`,
`MouseTAPSMM`) and warn when standalone human-trained models score
non-human hosts.

## Phased Variants and Noncanonical Transcripts

Topiary applies [Varcode](https://github.com/openvax/varcode)'s cis collapse before separating transcript effects and additional open reading frames (ORFs). Transcript selection runs independently of the extra ORFs. Catalog and effect imports share one conversion from each ORF outcome to its paired protein windows. In a GRCh38 *PRAME* regression example, two possible inherited backgrounds produce the same altered protein with different predicted initiation changes (+17 and +19 reporter units). Both comparisons survive Varcode JSON and CSV export, Topiary fragment replay and peptide scoring.

For DNA-only runs, the optional [Varcode archive](fragments.md#save-all-dna-effects) preserves the original effect graph and annotation settings before transcript selection. During a live RNA run, the optional [Isovar export](fragments.md#save-a-live-rna-run) saves the native result table, retained protein hypotheses and candidate set before fragment selection. Isovar receives the sample identity before reconstruction. Topiary loads the saved candidate file to verify the evidence scope before making the export directory visible. The variant report records which reading frames produced fragments, which filters failed and how the CLI chose the sequence length. The report links these decisions to emitted fragment identifiers. The export cannot recover hypotheses discarded during reconstruction.

Optional initiation assessment compares each DNA product with its own baseline through Varcode and evaluates observed RNA paths through [Isovar](https://github.com/openvax/isovar). [ORFdata](https://github.com/openvax/orfdata) reports a leading start, a frame-preserving start and a qualitative prediction of canonical output separately. In the *MLH1* c.1A>G example (ENST00000231790, Ensembl 115), [Noderer](https://doi.org/10.15252/msb.20145136) favors cDNA offset 132 and [TITER](https://doi.org/10.1093/bioinformatics/btx247) favors 118. With both models the leader remains unresolved while 132 remains the frame-preserving choice. These zero-based offsets refer to the spliced sequence. The assessment leaves protein selection unchanged.

Module 2 tested variant translation with Varcode 15.21.1 on GRCh38 (Ensembl 93) across five somatic hotspots (*KRAS* G12D/G12V, *BRAF* V600E, *TP53* R175H, *PIK3CA* H1047R), two COLO829 melanoma *cis* CC>TT dinucleotide loci (*PTBP3* and *KATNA1*), and a synthetic complete-CDS nonsense-mediated decay (NMD) transcript.

![Figure 4](assets/technical-report/figures/fig4_cis_mnv_phasing.svg)

<p class="figure-caption"><strong>Figure 4. Eliminating ghost peptides by phasing cis dinucleotide variants in COLO829 (Module 2).</strong> Unique mutant 9-mers generated at <em>PTBP3</em> and <em>KATNA1</em> without phasing versus with <code>collapse_cis=True</code>, showing removal of 18/18 single-SNV ghost 9-mers in <em>PTBP3</em> (<code>p.P43L + p.P43S</code> &rarr; <code>p.P43F</code>) and 9/18 in <em>KATNA1</em> (<code>p.P241L + p.P241S</code> &rarr; <code>p.P241L</code>).</p>

### Findings

- **Phased *cis*-MNV collapse removes ghost peptides:**
  - **COLO829 *PTBP3* (`chr9:112297849 G>A` + `chr9:112297850 G>A`):** Unphased translation produced 2 fragments (`p.P43L`, `p.P43S`) and 18 unique mutant 9-mers, none of which exist in the actual tumor sequence. Passing a `phase_resolver` with `collapse_cis=True` produced 1 joint fragment (`p.P43F`, 9 unique 9-mers), eliminating 18/18 ghost 9-mers.
  - **COLO829 *KATNA1* (`chr6:149603275 G>A` + `chr6:149603276 G>A`):** Unphased translation produced 2 fragments (`p.P241L`, `p.P241S`, 18 unique 9-mers); phasing collapsed them to 1 fragment (`p.P241L`, 9 unique 9-mers), eliminating 9 ghost 9-mers.
  - If a joint haplotype resolves to `Unresolved` or `Failure`, Topiary suppresses the superseded single-variant fragments rather than letting ghost peptides leak through.
- **Opt-in noncanonical coding and splice policies:** Passing `annotate_noncanonical_coding=True` (CLI: `--annotate-noncanonical-coding`) recovered 1 coding fragment (`p.A6V`, 6 predictions) from a complete-CDS NMD transcript that yields 0 fragments by default. Topiary also forwards `cryptic_splice_policy` (`--cryptic-splice` / `--cryptic-splice-min-delta`) for SpliceAI-annotated variants.

**Table 3. Variant phasing and NMD coding checks (Module 2, Varcode 15.21.1, GRCh38 Ensembl 93).**

| Locus / Test | Setting | Fragments | Protein Effect(s) | Unique Mutant 9-mers | Ghost 9-mers Removed |
|---|---|---:|---|---:|---:|
| COLO829 *PTBP3* CC>TT | Unphased | 2 | `p.P43L`, `p.P43S` | 18 | — |
| COLO829 *PTBP3* CC>TT | Phased (`collapse_cis=True`) | 1 | `p.P43F` | 9 | 18 (100% of unphased) |
| COLO829 *KATNA1* CC>TT | Unphased | 2 | `p.P241L`, `p.P241S` | 18 | — |
| COLO829 *KATNA1* CC>TT | Phased (`collapse_cis=True`) | 1 | `p.P241L` | 9 | 9 (50% of unphased) |
| Synthetic NMD complete-CDS | Default (`annotate_noncanonical_coding=False`) | 0 | *(skipped)* | 0 | — |
| Synthetic NMD complete-CDS | Opt-in (`annotate_noncanonical_coding=True`) | 1 | `p.A6V` | 6 predictions | — |

---

*Results*

## Reading External Pipelines and Replaying Ranking Rules

Module 3 tested Topiary's readers on committed third-party fixtures alongside `SelectionPolicy` evaluation, comparison, and predictor-free replay.

### External Readers

- **pVACseq (`read_pvacseq`):** Normalized both `all_epitopes` (8 rows) and `aggregated` (10 rows) TSVs through one shared helper so alleles, kinds, and evidence columns stay consistent across modes.
- **LENS (`read_lens` / `detect_lens_version`):** Detected schema `v1.9` from header columns and normalized 29 rows across somatic, CTA, ERV, and viral antigen classes.
- **Exacto (`read_exacto` / `fragments_from_exacto`):** Parsed 228 prediction rows and 228 `ProteinFragment` records with variant and RNA metadata.

### Saved Ranking Policies

A `SelectionPolicy` bundles filter expressions, a scoring formula, sort direction, optional strata, named `SelectionCriterion` rules (`eligibility` or `flag`), and pinned predictor versions, together with a SHA-256 digest of the normalized specification. On a seven-peptide RNA-passing test table (after filtering out `LOWRNAPEP`, `n_rna_alt=1`) that included a synthetic high-cysteine, poorly presented peptide ending in proline (`CYCWEAKCP`, IC<sub>50</sub> 18.0 nM, presentation 0.20):

- **`affinity-only`:** Ranked `NLTHVLYPV` #1 (6.7 nM) and `CYCWEAKCP` #2 (18.0 nM) ahead of Influenza M1 (`GILGFVFTL`, #4) and `ARHGAP5 T437I` (`EMKEKFKKI`, #6).
- **`presentation-weighted`:** Scored `0.6 * presentation.score + 0.4 * affinity.logistic(250, 150)`, moving `GILGFVFTL` to #1 (0.8367), `EMKEKFKKI` to #2 (0.8293), and `CYCWEAKCP` to #7 (0.4498).
- **`multi-modal-clean`:** Combined presentation, `peptide_view(foreignness.score)`, `peptide_view(processing.score)`, a `-0.15 * column(cysteine_count)` penalty, and a C-terminal eligibility rule (`column(difficult_cterm) == 0`). Top ranks were `#1 GILGFVFTL (0.7605)`, `#2 EMKEKFKKI (0.7555)`, and `#3 RAHYNIVTF (0.6885)`, while `CYCWEAKCP` dropped to `#7 (-0.3250)` and was marked ineligible. Comparing `affinity-only` against `multi-modal-clean` via `compare_policy_evaluations()` recorded 16 occurrence-level rank or score changes.
- **Disk round-trip and replay:** Writing evaluated tables via `to_tsv()` and `to_csv()` and reloading via `replay_selection_policy()` reproduced every score and rank exactly without calling any predictor. Pivoting `to_wide().to_long()` also preserved list and dict annotation columns.

![Figure 5](assets/technical-report/figures/fig5_ranking_policies.svg)

<p class="figure-caption"><strong>Figure 5. Candidate rank changes under three scoring policies evaluated on the same prediction table (Module 3).</strong> Adding eluted-ligand presentation, foreignness, antigen processing, and synthesis-feasibility checks moves <code>GILGFVFTL</code> (Flu M1) and <code>EMKEKFKKI</code> (ARHGAP5 T437I) to ranks #1 and #2 while dropping the high-cysteine, C-terminal proline decoy (<code>CYCWEAKCP</code>) from #2 to #7 and marking it ineligible.</p>

---

*Results*

## Self-Proteome Annotation and Cross-Reactivity

Binary proteome subtraction removes clinically useful CTAs (`PRAME`, `MAGEA4`, `CTAG1B`), while whitelisting CTA gene symbols ignores shared peptides encoded by paralogs or normal-tissue proteins. `SelfProteome.from_oncoref_bundle()` instead indexes a verified offline OncoRef sequence bundle and retains every matching protein origin together with its safety role (`exclude`, `review`, or `allow`). As of v6.63.0, `SelfProteome` stores flat CSR provenance buckets with 5-bit `uint64` k-mer packing (lengths 1–12) and dispatches index packing, fused `par.allpairs` + `par.fold` nearest-neighbor scans (`blosum62` and `hamming`), early-exit bounded Hamming scans, and Myers' 64-bit bit-parallel Levenshtein scans through [Parakeet](https://github.com/iskandr/parakeet) (`topiary.self_kernels`), eliminating multi-gigabyte upfront string/provenance dictionaries and pigeonhole seed caches while retaining an identical pure-NumPy fallback.

![Figure 6](assets/technical-report/figures/fig6_oncoref_self_proteome.svg)

<p class="figure-caption"><strong>Figure 6. Exact 9-mer matches across the 12,107,483-peptide human AA21 OncoRef bundle by safety role (Module 4).</strong> Viral and somatic neoantigens have zero matches; unsafe normal-tissue epitopes (<em>TTN</em>, <em>ERBB2</em>, <em>ALB</em>) match under all scopes; safe CTAs (<code>MAGEA4</code>, <code>CTAG1B</code>) have zero precautionary hits; and <code>PRAME 435</code> (<code>NLTHVLYPV</code>) exposes four <code>review</code> origins from a paralogous locus (<code>ENSG00000275013</code>) alongside five <code>allow</code> origins from <em>PRAME</em>.</p>

### Findings on the 12.1M-Peptide Human OncoRef Bundle

Loading the current human AA21 OncoRef bundle (`oncoref 1.67.38`, 12,107,483 unique 9-mers; 131.2 s single-core cold index build) and querying 10 epitopes across three role scopes (`exclude` only, `exclude + review` precautionary default, and all human proteins) showed:

1. **Viral (`GILGFVFTL`, `RAHYNIVTF`) and somatic (`VVGADGVGK`, `EMKEKFKKI`) epitopes:** Zero genomic matches under all three scopes.
2. **Unsafe normal-tissue epitopes:** Cardiac *TTN* (`ESDPIVAQY`, 12 `exclude` origins, `ENSG00000155657`), *ERBB2* E75 (`KIFGSLAFL`, 21 origins, `ENSG00000141736`), and liver *ALB* (`LVNEVTEFA`, 48 origins, `ENSG00000163631`) were flagged under every scope.
3. **Clean CTAs (`MAGEA4 230`, `CTAG1B 157`):** `KVLEHVVRV` (29 `allow` origins across 2 genes) and `SLLMWITQC` (3 `allow` origins across 3 genes) carried zero hits under both unsafe-only and precautionary scopes while remaining visible when querying all human proteins for central-tolerance checks.
4. **Paralog match on `PRAME 435` (`NLTHVLYPV`):** `NLTHVLYPV` matched 9 origins across 2 genes: 5 `allow` origins in *PRAME* (`ENSG00000185686`) and 4 `review` origins in a paralogous locus (`ENSG00000275013`). Under the precautionary default, Topiary flagged the 4 `review` origins (`self_has_review_match == True`, `self_has_unsafe_match == False`) without dropping the peptide.
5. **External MS presentation evidence:** `TopiaryResult.attach_self_evidence()` attaches external immunopeptidomics observations (modeled on HLA Ligand Atlas; Marcu et al., 2021) while keeping confirmed same-allele MS detections (`KIFGSLAFL`, `ESDPIVAQY`) distinct from predicted same-allele assignments (`NLTHVLYPV`). All attached columns round-tripped cleanly through TSV and string filters.

**Table 4. Exact 9-mer origin counts across 10 benchmark epitopes in the 12,107,483-peptide human AA21 OncoRef bundle (Module 4, `oncoref 1.67.38`).**

| Epitope | Category | Peptide | Total Origins (Genes) | Roles | Unsafe only (`exclude`) | Precautionary (`exclude`+`review`) | All human |
|---|---|---|---:|---|---:|---:|---:|
| Flu M1 | Viral | `GILGFVFTL` | 0 (0) | — | 0 | 0 | 0 |
| HPV16 E7 | Viral | `RAHYNIVTF` | 0 (0) | — | 0 | 0 | 0 |
| KRAS G12D | Somatic | `VVGADGVGK` | 0 (0) | — | 0 | 0 | 0 |
| ARHGAP5 T437I | Somatic | `EMKEKFKKI` | 0 (0) | — | 0 | 0 | 0 |
| **PRAME 435** | **CTA** | **`NLTHVLYPV`** | **9 (2)** | **`allow`, `review`** | **0** | **4** | **9** |
| MAGEA4 230 | CTA | `KVLEHVVRV` | 29 (2) | `allow` | 0 | 0 | 29 |
| CTAG1B 157 | CTA | `SLLMWITQC` | 3 (3) | `allow` | 0 | 0 | 3 |
| TTN (cardiac) | Unsafe self | `ESDPIVAQY` | 12 (1) | `exclude` | 12 | 12 | 12 |
| ERBB2 (E75) | Unsafe self | `KIFGSLAFL` | 21 (1) | `exclude` | 21 | 21 | 21 |
| ALB (liver) | Unsafe self | `LVNEVTEFA` | 48 (1) | `exclude` | 48 | 48 | 48 |

---

*Results*

## Caching and Peptide Properties

A cache checks the software release, model name, weight release and weight digest when supplied. Shards and fallback batches must agree on every stated identifier. A historical prediction retains its own provenance on replay. Wide tables store these fields separately for each model and prediction kind.

Module 5 measured two runtime paths used heavily during iterative ranking and downstream vaccine scoring: replaying stored predictions via `CachedPredictor` and computing sequence-derived peptide properties via `peptide_properties()` (Table 5).

### Findings

- **Cached prediction replay:** `CachedPredictor` keys entries on peptide, allele, kind, flanking residues, `PeptideInput` chemical identity, and a single `(prediction_method_name, predictor_version)` pair, rejecting conflicting scores (`conflicting_predictions()` caught 2/2 injected discordant rows). On 20 random 30-aa protein windows across `HLA-A*02:01` and `HLA-B*07:02` (1,760 rows), `CachedPredictor` completed in 122.6 ms versus 410.9 ms for already-warmed live MHCflurry 2.5.45 / `mhctools 4.43.0` (3.35× faster; live MHCflurry itself accelerated 2.7× from 1,107.8 ms after `mhctools>=4.29.1` presentation-affinity reuse).
- **Scalar and batched peptide properties:** `peptide_properties()` shares the exact scalar functions used by `add_peptide_properties()`. Across 1,000 random 8–25 aa peptides (15 manufacturability properties), scalar calls ran in 10.25 µs/peptide (9.66 µs/peptide for all 18 properties), matching batched DataFrame speed (11.04 µs/peptide) and avoiding the 2,570.3 µs/peptide overhead of building a single-row DataFrame inside per-candidate scoring loops (251× faster). Scalar and DataFrame outputs matched exactly across all 18 properties on 50 test peptides.

**Table 5. Runtime and parity summary for `CachedPredictor` and `peptide_properties()` (Module 5).**

| Benchmark | Workload | Time | Relative Speed | Check |
|---|---|---:|---:|---|
| Live MHCflurry 2.5.45 (warmed) | 20 × 30-aa proteins (1,760 rows) | 410.9 ms | 1.0× | Baseline output |
| `CachedPredictor` | 20 × 30-aa proteins (1,760 rows) | 122.6 ms | 3.35× | Exact rows; 2/2 conflicts caught |
| Single-row `add_peptide_properties()` | 1,000 peptides (15 metrics) | 2,570.3 µs/pep | 1.0× | Per-peptide DataFrame baseline |
| Scalar `peptide_properties()` | 1,000 peptides (15 metrics) | 10.25 µs/pep | 251× | Exact match on 50/50 peptides (18 metrics) |
| Batched `add_peptide_properties()` | 1,000 peptides (15 metrics) | 11.04 µs/pep | 233× | Shared scalar kernels |

---

*Related Work*

## Related Work

Computational epitope tools fall into four main groups: end-to-end sequencing pipelines, post-prediction feature annotators, individual pMHC/immunogenicity models, and web analysis servers. Topiary is designed as a Python library and CLI that sits between raw variant/RNA pipelines and downstream vaccine or TCR selection, and can ingest outputs from external workflows.

### End-to-End Pipelines

- **pVACtools / pVACseq (Hundal et al., 2020):** Pairs VEP-annotated VCFs with multiple Class I/II MHC predictors, supports proximal phased variants from phased VCFs, filters on expression and allele frequency, and writes tiered reports (`Pass`, `Relaxed`, `Low`) in `all_epitopes` and `aggregated` TSV formats. pVACtools is well suited as a turnkey human VEP workflow; its ranking relies on fixed threshold tiers rather than general ranking expressions or saved policy replay. Topiary reads pVACseq tables directly via `read_pvacseq()`.
- **LENS (Vensko et al., 2023) and NextNEOpi (Rieder et al., 2022):** Nextflow workflows covering raw sequencing through HLA typing, variant calling, and epitope prediction. LENS covers a broad set of tumor antigen sources beyond SNVs and indels, including CTAs, endogenous retroviruses (ERVs), fusions, splice variants, and viral sequences. Topiary does not replace Nextflow read-level processing; instead, `read_lens()` (with automatic version detection) imports LENS reports so they can be combined with other sources, annotated with OncoRef, and ranked under one policy.
- **MuPeXI (Bjerregaard et al., 2017) and Neopepsee (Kim et al., 2018):** Early integrated pipelines combining mutant/WT binding, expression, and self-similarity into a single priority score (MuPeXI around NetMHCpan) or fixed machine-learning classifier (Neopepsee for SNVs). Topiary separates sequence extraction, predictor execution, self-proteome annotation, and ranking rules so users can swap predictors or policies without rewriting the pipeline.

### Feature Annotators and Web Resources

- **NeoFox (Lang et al., 2021):** The closest Python library to Topiary's annotation layer. NeoFox annotates candidate neoantigens with ~16 literature features (NetMHCpan/MixMHCpred binding, DAI [Duan et al., 2014], self-dissimilarity, pathogen recognition potential [Łuksza et al., 2017], expression, and clonality). Whereas NeoFox focuses on a fixed feature set for pre-extracted human neoantigens, Topiary adds cross-species MHC normalization (`mhcgnomes`), 19 prediction kinds with explicit MHC-dependence tracking, phased *cis*-MNV and opt-in NMD variant translation (`varcode`), scalar biophysical properties, and saved `SelectionPolicy` replay.
- **antigen.garnish (Richman et al., 2019):** An R package combining multiple MHC predictors, self-dissimilarity, and IEDB BLAST foreignness scoring. Topiary brings multi-predictor scoring and foreignness (`WEIRDO`) to Python along with version- and flank-checked caching and role-based OncoRef self-proteome annotation.
- **IEDB Analysis Resource (IEDB-AR; Dhanda et al., 2019):** Authoritative web and REST server for MHC binding, elution, processing, and immunogenicity tools (including Calis et al., 2013). IEDB-AR excels at interactive web queries, while Topiary targets local and HPC Python/CLI pipelines over patient VCFs, RNA-seq BAMs, and offline proteome bundles.

### Underlying Predictors and Cross-Reactivity References

Topiary calls existing predictors through `mhctools` rather than training new models: NetMHCpan-4.1 / NetMHCIIpan-4.0 (Reynisson et al., 2020), MHCflurry 2.0 (O'Donnell et al., 2020), MixMHCpred (Gfeller et al., 2018), BigMHC (Albert et al., 2023), NetMHCstabpan (Rasmussen et al., 2016), PRIME (Schmidt et al., 2021), and pepsickle (Weeder et al., 2021). Its self-proteome design draws on clinical off-target toxicity cases involving cardiac *TTN* (Linette et al., 2013; Cameron et al., 2013) and brain *MAGE-A12* (Morgan et al., 2013), as well as benign-tissue immunopeptidome atlases such as HLA Ligand Atlas (Marcu et al., 2021).

**Table 6. Comparison of Topiary with related epitope prediction and annotation tools.**

| Feature | **Topiary** | **pVACtools** [4] | **LENS** [5] | **NeoFox** [14] | **antigen.garnish** [15] | **MuPeXI** [16] | **NextNEOpi** [17] |
|---|---|---|---|---|---|---|---|
| Primary role | Python library & CLI | Clinical VEP suite | Multi-antigen Nextflow pipeline | Python feature annotator | Multi-predictor R package | VCF-to-priority wrapper | End-to-end Nextflow pipeline |
| Antigen sources | SNV, indel, *cis*-MNV, SV, fusion, dual-frame RNA (Isovar 2.x), ncORF, NMD/splice, CTA, viral, external | SNV, indel, fusion, splice (VEP) | SNV, indel, fusion, splice, CTA, ERV, viral | Pre-extracted neoantigens | VCF variants & peptides | SNV & indel | SNV, indel, fusion |
| Phased *cis*-MNVs | Fail-closed `collapse_cis=True` (Varcode) | Proximal variants via phased VCF | Upstream caller-dependent | Pre-translated input | Upstream caller-dependent | Single-variant | Upstream caller-dependent |
| Cross-species MHC | Native via `mhcgnomes` (HLA, H2, DLA, Mamu) | Human-focused | Human HLA | Human HLA | Human & mouse | Human HLA | Human HLA |
| Ranking & replay | Python/string expressions (19 kinds); saved policy replay | Fixed tiers (`Pass`/`Relaxed`) | Workflow tables | ~16 fixed features | Ensemble + foreignness | Fixed priority score | Workflow tables |
| External pipeline import | Native cohabitation (`pVACseq`, `LENS`, `Exacto`, `Topiary TSV`; `keep`/`augment`/`rescore`) | pVACtools outputs | LENS workflow | Generic tables | Generic / VCF | VCF only | FASTQ / BAM |
| Self-proteome handling | Multi-species OncoRef roles (`exclude`/`review`/`allow`) + AA21 + MS tiers | Reference match flag | Reference filtering | Dissimilarity & foreignness | Dissimilarity & IEDB BLAST | Normal-peptide similarity | Reference filtering |
| Prediction cache | Version-, flank- & chemistry-checked `CachedPredictor` | No cache API | Nextflow cache | No | No | No | Nextflow cache |

---

*Discussion*

## Discussion

Separating antigen representation, predictor execution, self-proteome annotation, and ranking rules avoids several recurring failure modes in neoantigen analysis. Keeping genomic origins and OncoRef safety roles on every match preserves clean CTA targets (`MAGEA4`, `CTAG1B`) while surfacing paralog matches such as `PRAME 435` / `ENSG00000275013` for review. Centralizing MHC-dependence tracking, missing-value handling, and composite cache keys prevents silent score corruption across predictor versions.

### Limitations

- **Cold build time for full-proteome 9-mer indices:** Indexing all 12.1M human AA21 OncoRef 9-mers into memory took 131.2 s on one CPU core. A pre-built disk-backed or memory-mapped index remains desirable for repeated batch runs.
- **Computational predictions are not direct immunogenicity assays:** Binding affinity, eluted-ligand presentation, and sequence heuristics prioritize candidates for experimental testing; they do not directly measure T-cell repertoire availability or tumor microenvironment suppression.
- **External predictor licensing:** Topiary calls third-party models through `mhctools` without bundling proprietary binaries. DTU Health Tech tools (`NetMHCpan`, `NetMHCIIpan`, `NetMHCstabpan`) require separate licenses, whereas `MHCflurry` is open-source.
- **Non-human CTA and cohort-proxy coverage:** `SelfProteome.from_oncoref_bundle()` and `oncoref.antigens` support human, mouse, and canine proteome bundles and antigen screening (`oncoref>=1.67.38`), while cohort-level surrogate tumor expression (`--cancer-type`) currently covers human OncoRef cancer cohorts.

---

*Methods*

## Methods

### Reproducible Benchmark Script

Measurements and SVG figures for the five benchmark modules are produced by [`examples/technical-report/run_benchmarks.py`](https://github.com/openvax/topiary/blob/master/examples/technical-report/run_benchmarks.py), writing JSON results to [`examples/technical-report/benchmark_results.json`](https://github.com/openvax/topiary/blob/master/examples/technical-report/benchmark_results.json) and six single-panel vector SVGs to `docs/assets/technical-report/figures/fig{1..6}_*.svg`. An `--offline-smoke` flag runs all five modules and figure generators with `RandomBindingPredictor` and a compact verified synthetic OncoRef bundle for CI (`tests/test_technical_report_benchmarks.py`).

### Benchmark Modules

- **Module 1 (Predictors & species):** 10 human epitopes (3 viral, 4 somatic with WT pairs, 3 CTAs), 3 mouse epitopes (OVA + 2 B16 somatic pairs on `H2-K*b` / `H2-D*b`), and 2 dog osteosarcoma *TP53* somatic pairs (`DLA-88*501:01`, `DLA-88*034:01`) scored with NetMHCpan 4.2c and (for human) MHCflurry 2.5.45 and WEIRDO 2.9.7. Python and string expression equivalence was verified with `DataFrame.equals()`.
- **Module 2 (Variants & phasing):** GRCh38 (Ensembl 93, `pyensembl 2.48.0`) variants translated with `varcode 15.21.1` and `TopiaryPredictor.predict_from_variants()` (`padding_around_mutation=11`). COLO829 *PTBP3* (`chr9:112297849 G>A`, `chr9:112297850 G>A`) and *KATNA1* (`chr6:149603275 G>A`, `chr6:149603276 G>A`) were run unphased and phased (`collapse_cis=True`). Noncanonical coding was tested on a synthetic complete-CDS NMD transcript.
- **Module 3 (External readers & policy replay):** Committed fixtures in `tests/data/` read via `read_pvacseq()`, `read_lens()`, and `read_exacto()`. Three `SelectionPolicy` configurations were evaluated, compared via `compare_policy_evaluations()`, written with `to_tsv()` / `to_csv()`, and replayed via `replay_selection_policy()` with `pd.testing.assert_series_equal(..., check_exact=True)`.
- **Module 4 (OncoRef self-proteome):** Current verified human AA21 OncoRef bundle (`oncoref 1.67.38`, `fe124bbb6d56`, 12,107,483 unique 9-mers) loaded via `SelfProteome.from_oncoref_bundle(peptide_lengths=(9,))`. Ten 9-mers were queried under `exclude`, `exclude + review`, and all-role scopes, and external MS observations were attached via `TopiaryResult.attach_self_evidence()` and round-tripped through TSV.
- **Module 5 (Caching & peptide properties):** Twenty random 30-aa proteins (`np.random.default_rng(42)`) scored against `HLA-A*02:01` and `HLA-B*07:02` (9-mers, 1,760 rows) with warmed MHCflurry 2.5.45 versus `CachedPredictor`, plus conflict detection (`conflicting_predictions()`). Peptide property timing ran over 1,000 random 8–25 aa peptides across scalar, single-row DataFrame, and batched DataFrame entry points, with parity verified across all 18 properties on 50 peptides.

---

*References*

## References

1. Rubinsteyn, A., Hodes, I., Kodysh, J., & Hammerbacher, J. (2017). Vaxrank: a computational tool for designing personalized cancer vaccines. *Frontiers in Immunology*, 8, 1807.
2. O'Donnell, T. J., Rubinsteyn, A., & Laserson, U. (2020). MHCflurry 2.0: improved pan-allele prediction of MHC class I-presented peptides by incorporating antigen processing. *Cell Systems*, 11(1), 42–48.
3. Reynisson, B., Alvarez, B., Paul, S., Peters, B., & Nielsen, M. (2020). NetMHCpan-4.1 and NetMHCIIpan-4.0: improved predictions of MHC antigen presentation by concurrent motif deconvolution and integration of MS MHC eluted ligand data. *Nucleic Acids Research*, 48(W1), W449–W454.
4. Hundal, J., Kiwala, S., McMichael, J., Miller, C. A., Xia, H., Wollam, A. T., et al. (2020). pVACtools: a computational toolkit to identify and visualize cancer neoantigens. *Cancer Immunology Research*, 8(3), 409–420.
5. Vensko, S. P., Olsen, K., Bortone, D., Smith, C. C., Chai, S., Beckabir, W., et al. (2023). LENS: Landscape of Effective Neoantigens Software. *Bioinformatics*, 39(6), btad322.
6. Tran, E., Robbins, P. F., Lu, Y. C., Prickett, T. D., Gartner, J. J., Jia, L., et al. (2016). T-cell transfer therapy targeting mutant KRAS in cancer. *New England Journal of Medicine*, 375(23), 2255–2262.
7. Linette, G. P., Stadtmauer, E. A., Maus, M. V., Rapoport, A. P., Levine, B. L., Emery, L., et al. (2013). Cardiovascular toxicity and titin cross-reactivity of affinity-enhanced T cells in myeloma and melanoma. *Blood*, 122(6), 863–871.
8. Marcu, A., Bichmann, L., Kuchenbecker, L., Kowalewski, D. J., Freudenmann, L. K., Backert, L., et al. (2021). HLA Ligand Atlas: a benign reference of HLA-presented peptides to improve T-cell-based cancer immunotherapy. *Journal for ImmunoTherapy of Cancer*, 9(4), e002071.
9. Guruprasad, K., Reddy, B. V. B., & Pandit, M. W. (1990). Correlation between stability of a protein and its dipeptide composition: a novel approach for predicting in vivo stability of a protein from its primary sequence. *Protein Engineering*, 4(2), 155–161.
10. Kyte, J., & Doolittle, R. F. (1982). A simple method for displaying the hydropathic character of a protein. *Journal of Molecular Biology*, 157(1), 105–132.
11. Calis, J. J. A., Maybeno, M., Greenbaum, J. A., Weiskopf, D., De Silva, A. D., Sette, A., et al. (2013). Properties of MHC class I presented peptides that enhance immunogenicity. *PLoS Computational Biology*, 9(10), e1003266.
12. Wells, D. K., van Buuren, M. M., Dang, K. K., Hubbard-Lucey, V. M., Sheehan, K. C. F., Campbell, K. M., et al. (2020). Key parameters of tumor epitope immunogenicity revealed through a consortium approach improve neoantigen prediction. *Cell*, 183(3), 818–834.e13.
13. Wang, Q., Pierce-Hoffman, E., Cummings, B. B., Alföldi, J., Francioli, L. C., Gauthier, L. D., et al. (2020). Landscape of multi-nucleotide variants in 125,748 human exomes and 15,708 genomes. *Nature Communications*, 11, 2539.
14. Lang, F., Riesgo-Ferreiro, P., Löwer, M., Sahin, U., & Schrörs, B. (2021). NeoFox: annotating neoantigen candidates with neoantigen features. *Bioinformatics*, 37(22), 4246–4247.
15. Richman, L. P., Vonderheide, R. H., & Rech, A. J. (2019). Neoantigen dissimilarity to the self-proteome predicts immunogenicity and response to immune checkpoint blockade. *Cell Systems*, 9(4), 375–382.e4.
16. Bjerregaard, A.-M., Nielsen, M., Hadrup, S. R., Szallasi, Z., & Eklund, A. C. (2017). MuPeXI: prediction of neo-epitopes from tumor sequencing data. *Cancer Immunology, Immunotherapy*, 66(9), 1123–1130.
17. Rieder, D., Fotakis, G., Ausserhofer, M., René, G., Paster, W., Trajanoski, Z., & Finotello, F. (2022). nextNEOpi: a comprehensive pipeline for computational neoantigen prediction. *Bioinformatics*, 38(4), 1131–1132.
18. Kim, S., Kim, H. S., Kim, E., Lee, M. G., Shin, E.-C., Paik, S., & Kim, S. (2018). Neopepsee: accurate genome-level prediction of neoantigens by harnessing sequence and amino acid immunogenicity information. *Annals of Oncology*, 29(4), 1030–1036.
19. Dhanda, S. K., Mahajan, S., Paul, S., Yan, Z., Kim, H., Jespersen, M. C., et al. (2019). IEDB-AR: immune epitope database—analysis resource in 2019. *Nucleic Acids Research*, 47(W1), W502–W506.
20. Duan, F., Duitama, J., Al Seesi, S., Ayres, C. M., Corcelli, S. A., Pawashe, A. P., et al. (2014). Genomic and bioinformatic profiling of mutational neoepitopes reveals new rules to predict anticancer immunogenicity. *Journal of Experimental Medicine*, 211(11), 2231–2248.
21. Łuksza, M., Riaz, N., Makarov, V., Balachandran, V. P., Hellmann, M. D., Solovyov, A., et al. (2017). A neoantigen fitness model predicts tumour response to checkpoint blockade immunotherapy. *Nature*, 551(7681), 517–520.
22. Cameron, B. J., Gerry, A. B., Dukes, J., Harper, J. V., Kannan, V., Bianchi, F. C., et al. (2013). Identification of a Titin-derived HLA-A1-presented peptide as a cross-reactive target for engineered MAGE A3-directed T cells. *Science Translational Medicine*, 5(197), 197ra103.
23. Morgan, R. A., Chinnasamy, N., Abate-Daga, D., Gros, A., Robbins, P. F., Zheng, Z., et al. (2013). Cancer regression and neurological toxicity following anti-MAGE-A3 TCR gene therapy. *Journal of Immunotherapy*, 36(2), 133–151.
24. Rasmussen, M., Fenoy, E., Harndahl, M., Kristensen, A. B., Nielsen, I. K., Nielsen, M., & Buus, S. (2016). Pan-specific prediction of peptide–MHC class I complex stability, a correlate of T cell immunogenicity. *The Journal of Immunology*, 197(4), 1517–1524.
25. Gfeller, D., Guillaume, P., Michaux, J., Pak, H.-S., Daniel, R. T., Racle, J., et al. (2018). The length distribution and multiple specificity of naturally presented HLA-I ligands. *The Journal of Immunology*, 201(12), 3705–3716.
26. Schmidt, J., Smith, A. R., Magnin, M., Racle, J., Devlin, J. R., Bobisse, S., et al. (2021). Prediction of neo-epitope immunogenicity reveals TCR recognition determinants and provides insight into immunoediting. *Cell Reports Medicine*, 2(2), 100194.
27. Albert, B. A., Yang, Y., Shao, X. M., Singh, D., Smith, K. N., Anagnostou, V., & Karchin, R. (2023). Deep neural networks predict class I major histocompatibility complex epitope presentation and transfer learn neoepitope immunogenicity. *Nature Machine Intelligence*, 5(8), 861–872.
28. Weeder, B. R., Wood, M. A., Li, E., Nellore, A., & Thompson, R. F. (2021). pepsickle rapidly and accurately predicts proteasomal cleavage sites for improved neoantigen identification. *Bioinformatics*, 37(21), 3723–3733.

<!-- PART: SUPPLEMENT -->

*Supplementary Information*

## Supplementary Tables

### Supplementary Note 1: Saving and Replaying `SelectionPolicy` Objects

Writing an evaluated `TopiaryResult` with `to_tsv()` or `to_csv()` stores the normalized `SelectionPolicy` JSON and its SHA-256 digest in `#` header lines (`#topiary_policy=...`), including `filter_by`, `score_by`, sort order, `criteria`, and pinned `default_methods` / `default_versions`. Calling `replay_selection_policy()` reconstructs the policy from disk and re-evaluates scores and ranks without running any predictor.

### Supplementary Table S1: `SelectionPolicy` Comparison (Module 3)

| Policy | SHA-256 Prefix | Scoring Expression | Rank #1 | Rank #2 | Rank #3 | Rank #7 | TSV & CSV Replay |
|---|---|---|---|---|---|---|---|
| `affinity-only` | `f764c3715217` | `affinity.value` (asc) | `NLTHVLYPV` (6.70) | `CYCWEAKCP` (18.00) | `SLLMWITQC` (19.20) | `VVGADGVGK` (126.90) | Exact |
| `presentation-weighted` | `429122713369` | `0.6 * presentation.score + 0.4 * affinity.logistic(250, 150)` | `GILGFVFTL` (0.8367) | `EMKEKFKKI` (0.8293) | `NLTHVLYPV` (0.7660) | `CYCWEAKCP` (0.4498) | Exact |
| `multi-modal-clean` | `5e48110bd902` | `0.45 * presentation.score + 0.30 * peptide_view(foreignness.score) + 0.25 * peptide_view(processing.score) - 0.15 * column(cysteine_count)` + `no_difficult_cterm` | `GILGFVFTL` (0.7605) | `EMKEKFKKI` (0.7555) | `RAHYNIVTF` (0.6885) | `CYCWEAKCP` (-0.3250, ineligible) | Exact |

### Supplementary Table S2: Oncogenic Hotspot 9-mer Predictions (Module 2, Varcode 15.21.1, GRCh38 Ensembl 93, NetMHCpan 4.2c)

| Variant | GRCh38 Coordinate | Transcript Effect | Target Allele | Best Mutant 9-mer | Best NetMHCpan IC<sub>50</sub> (nM) |
|---|---|---|---|---|---:|
| *KRAS* G12D | `chr12:25245350 C>T` | `p.G12D` | `HLA-A*11:01` | `VVGADGVGK` | 426.56 |
| *KRAS* G12V | `chr12:25245350 C>A` | `p.G12V` | `HLA-A*11:01` | `VVGAVGVGK` | 112.33 |
| *BRAF* V600E | `chr7:140753336 A>T` | `p.V600E` | `HLA-A*03:01` | `GDFGLATEK` *(11-mer `KIGDFGLATEK` is 133.99 nM in Module 1)* | 15,811.50 |
| *TP53* R175H | `chr17:7675088 C>T` | `p.R175H` | `HLA-A*02:01` | `HMTEVVRHC` | 11,352.73 |
| *PIK3CA* H1047R | `chr3:179234297 A>G` | `p.H1047R` | `HLA-A*03:01` | `FMKQMNDAR` | 12,364.49 |

### Supplementary Table S3: External Pipeline Readers (Module 3)

| Pipeline | Entry Point | Fixture Format | Rows | Notes |
|---|---|---|---:|---|
| pVACseq | `read_pvacseq()` | `all_epitopes` TSV | 8 | Shared normalization helper |
| pVACseq | `read_pvacseq()` | `aggregated` TSV | 10 | Canonical gene/variant/epitope columns |
| LENS | `read_lens()` / `detect_lens_version()` | Auto-detected `v1.9` TSV | 29 | Somatic, CTA, ERV, and viral rows |
| Exacto | `read_exacto()` / `fragments_from_exacto()` | Exacto TSV | 228 (228 fragments) | Variant and RNA fragment metadata |

### Supplementary Table S4: Attached Self-Proteome and MS Presentation Flags (Module 4)

| Peptide | Allele | OncoRef Roles | Confirmed Same-Allele MS | Predicted Same-Allele MS | `self_has_unsafe_match` | `self_has_review_match` | Precautionary Matches |
|---|---|---|---|---|---|---|---|
| `GILGFVFTL` | `HLA-A*02:01` | *(none)* | False | False | False | False | 0 |
| `VVGADGVGK` | `HLA-A*11:01` | *(none)* | False | False | False | False | 0 |
| `KVLEHVVRV` | `HLA-A*02:01` | `allow` | False | False | False | False | 0 |
| `NLTHVLYPV` | `HLA-A*02:01` | `allow`, `review` | False | **True** | False | **True** | 4 |
| `KIFGSLAFL` | `HLA-A*02:01` | `exclude` | **True** | False | **True** | False | 21 |
| `ESDPIVAQY` | `HLA-A*01:01` | `exclude` | **True** | False | **True** | False | 12 |

<!-- PART: APPENDICES -->

*Appendix A*

## Prediction Kinds and MHC Dependence

Topiary exports 19 `KindAccessor` singletons and maintains default MHC dependence for 23 kinds in `KIND_MHC_DEPENDENCE`. Individual models can override these defaults via `kind_support()` (for instance, MHCflurry reports `haplotype` for `pMHC_presentation`).

| # | Python Accessor | Canonical `Kind` | String Aliases | Default `mhc_dependence` | Description |
|---:|---|---|---|---|---|
| 1 | `Affinity` | `pMHC_affinity` | `affinity`, `aff`, `ba`, `ic50` | `single_allele` | Peptide–MHC binding (IC<sub>50</sub> nM) |
| 2 | `Presentation` | `pMHC_presentation` | `presentation`, `el` | `single_allele` / `haplotype` | Eluted-ligand / MS presentation |
| 3 | `Stability` | `pMHC_stability` | `stability` | `single_allele` | pMHC complex half-life |
| 4 | `TcrBinding` | `pMHC_TCR_binding` | `tcr_binding`, `pmhc_tcr_binding` | `single_allele` | TCR–pMHC recognition |
| 5 | `Immunogenicity` | `immunogenicity` | `immunogenicity` | `single_allele` | T-cell immunogenicity score |
| 6 | `Processing` | `antigen_processing` | `processing`, `antigen_processing` | `none` | Intracellular antigen processing |
| 7 | `Foreignness` | `foreignness` | `foreignness` | `none` | Pathogen similarity (WEIRDO) |
| 8 | `ProteasomeCleavage` | `proteasome_cleavage` | `proteasome_cleavage` | `none` | Proteasomal cleavage |
| 9 | `EndolysosomalCleavage` | `endolysosomal_cleavage` | `endolysosomal_cleavage` | `none` | Endolysosomal cleavage |
| 10 | `SubstrateCleavage` | `substrate_cleavage` | `substrate_cleavage` | `none` | Whole-substrate cleavage |
| 11 | `TapTransport` | `tap_transport` | `tap_transport` | `none` | TAP transporter affinity |
| 12 | `ErapTrimming` | `erap_trimming` | `erap_trimming` | `none` | ERAP1/ERAP2 N-terminal trimming |
| 13 | `PeptideHalfLife` | `peptide_half_life` | `peptide_half_life` | `none` | Free peptide half-life |
| 14 | `SystemicClearance` | `systemic_clearance` | `systemic_clearance` | `none` | In-vivo systemic clearance |
| 15 | `DistributionVolume` | `distribution_volume` | `distribution_volume` | `none` | Distribution volume |
| 16 | `SystemicExposure` | `systemic_exposure` | `systemic_exposure` | `none` | In-vivo systemic exposure (AUC) |
| 17 | `CppClassification` | `cpp_classification` | `cpp_classification` | `none` | Cell-penetrating peptide class |
| 18 | `CellularUptake` | `cellular_uptake` | `cellular_uptake` | `none` | Cellular uptake |
| 19 | `TissueConcentration` | `tissue_concentration` | `tissue_concentration` | `none` | Tissue concentration |
| — | *(in `KIND_MHC_DEPENDENCE`)* | `serum_half_life`, `blood_half_life`, `plasma_half_life`, `systemic_elimination_half_life` | exact name | `none` | Matrix-specific & systemic half-lives |

---

*Appendix B*

## Peptide Properties

All 18 sequence properties are pure functions of the peptide string, available via `peptide_properties(seq)`, `add_peptide_properties(df)`, and `topiary.properties.*` expression nodes.

| # | Property | Group(s) | Definition |
|---:|---|---|---|
| 1 | `charge` | `core`, `manufacturability`, `immunogenicity` | Net charge at pH 7.4 (`K`,`R` = +1; `H` = +0.1; `D`,`E` = -1) |
| 2 | `hydrophobicity` | `core`, `manufacturability`, `immunogenicity` | Mean Kyte–Doolittle hydropathy |
| 3 | `aromaticity` | `core`, `manufacturability`, `immunogenicity` | Count of `F`, `W`, `Y` residues |
| 4 | `molecular_weight` | `core`, `manufacturability`, `immunogenicity` | Average residue mass minus `(n - 1) * 18.015` Da water loss |
| 5 | `cysteine_count` | `manufacturability` | Count of `C` residues |
| 6 | `instability_index` | `manufacturability` | Guruprasad dipeptide instability index (`> 40` unstable) |
| 7 | `max_7mer_hydrophobicity` | `manufacturability` | Maximum mean hydropathy over any 7-aa window |
| 8 | `cterm_7mer_hydrophobicity` | `manufacturability` | Mean hydropathy of C-terminal 7 residues |
| 9 | `difficult_nterm` | `manufacturability` | True if N-terminus is `Q`, `E`, or `C` |
| 10 | `difficult_cterm` | `manufacturability` | True if C-terminus is `C` or `P` |
| 11 | `c_terminal_cysteine` | `manufacturability` | True if peptide ends in `C` |
| 12 | `c_terminal_proline` | `manufacturability` | True if peptide ends in `P` |
| 13 | `n_terminal_asparagine` | `manufacturability` | True if peptide starts with `N` |
| 14 | `n_terminal_methionine` | `manufacturability` | True if peptide starts with `M` |
| 15 | `asp_pro_bonds` | `manufacturability` | Count of acid-labile `DP` bonds |
| 16 | `tcr_charge` | `immunogenicity` | Net charge at MHC-I TCR-facing positions (8–11-mers) |
| 17 | `tcr_aromaticity` | `immunogenicity` | Aromatic residue count at MHC-I TCR-facing positions |
| 18 | `tcr_hydrophobicity` | `immunogenicity` | Mean hydropathy at MHC-I TCR-facing positions |

---

*Appendix C*

## CLI Flags and Build Commands

| Area | CLI Flags |
|---|---|
| Subcommands | `topiary predict-proteome`, `topiary list-predictors`, `topiary list-columns` |
| Genomic & RNA inputs | `--vcf` (repeatable; auto-partitions SVs), `--maf`, `--variant`, `--genome`, `--bam`, `--input-isovar` (repeatable), `--isovar-kinds`, `--isovar-passing-only`, `--isovar-representatives-only`, `--nc-orf-catalog` |
| Fusions & RNA recovery | `--fusions` (repeatable, auto-detected), `--min-fusion-reads`, `--fusion-padding`, `--reference-fallback {never,rna_alt,always}`, `--min-rna-alt-reads`, `--min-flank-aa` |
| External reports | `--external-input` (repeatable, auto-detected: LENS, pVACseq, Exacto, Topiary TSV), `--external-policy {keep,augment,rescore}` |
| Expression & context | `--gene-expression`, `--transcript-expression`, `--variant-expression`, `--cancer-type`, `--sample-name` |
| Phasing, germline & Varcode | `--germline-vcf` (repeatable, inherited from `varcode`), `--phase-sample`, `--phase-vcf`, `--annotate-noncanonical-coding`, `--cryptic-splice`, `--cryptic-splice-min-delta` |
| Variant audit & TIS | `--output-variants`, `--output-variant-exons`, `--output-effects-json`, `--output-fragments`, `--output-isovar-dir`, `--compare-transcript-products`, `--translation-initiation [{noderer,titer}]` |
| Predictors, Class I & APM | `--predictor` / `--mhc-predictor`, `--mhc-alleles`, `--mhc-alleles-file`, `--mhc-peptide-lengths`, `--mhc-cache-file`, `--mhc-cache-directory`, `--mhc-cache-format`, `--class1-processing-mode`, `--class1-processing-weights`, `--class1-include-eramer`, `--class1-include-pepsickle`, `--proteasome-regime`, `--apm-expression`, `--apm-expression-source` |
| Filtering, sorting & policies | `--filter-by`, `--sort-by`, `--sort-direction`, `--selection-policy`, `--only-novel-epitopes` |
| Self-proteome & antigens | `--cta`, `--exclude-ensembl`, `--exclude-non-cta`, `--exclude-tissues`, `--exclude-fasta`, `--nearest-self-oncoref`, `--nearest-self-ensembl`, `--nearest-self-fasta`, `--predict-self-nearest` |
| Outputs | `--output` / `--output-csv`, `--output-sep` / `--output-csv-sep`, `--output-html`, `--output-provenance` |

```bash
# Run full live benchmark suite (regenerates benchmark_results.json + 6 SVGs)
python examples/technical-report/run_benchmarks.py

# Fast offline smoke test for CI
python examples/technical-report/run_benchmarks.py --offline-smoke --output-dir /tmp/topiary-smoke

# Build Technical Report PDF (WeasyPrint)
python scripts/build_technical_report.py

# Build Preprint PDFs (XeLaTeX + rsvg-convert)
python preprint/build_preprint.py --sync-figures

# Build MkDocs site
mkdocs build --strict
```
