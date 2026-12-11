# Topiary: Declarative Multi-Modal Epitope Prediction, Self-Proteome Evidence, and Reproducible Policy Replay

Unified variant-to-epitope scoring, a 19-kind ranking DSL, and offline OncoRef cross-reactivity auditing across human, murine, and canine cohorts

Alex Rubinsteyn*, Tavi Nathanson, Julia Kodysh, B. Arman Aksoy, Tim O'Donnell, Jeff Hammerbacher

OpenVax; Personalized Immunotherapy Research Lab (PIRL), Lineberger Comprehensive Cancer Center, University of North Carolina at Chapel Hill, Chapel Hill, NC, USA

### Abstract

Computational selection of peptide epitopes for cancer vaccines, T-cell receptor therapies, and viral immunology requires combining variant translation, multi-modal peptide-MHC prediction, external pipeline ingestion, self-proteome safety evaluation, and peptide manufacturability scoring. In practice, ad-hoc analysis scripts frequently fail on unphased cis multi-nucleotide variants, silent allele-scope collisions between allele-dependent and peptide-level predictors, destructive binary self-proteome filtering that eliminates actionable cancer-testis antigens (CTAs), and non-reproducible ranking thresholds. Here we present Topiary, a Python library and command-line tool that provides the composable epitope prediction, ranking, and cross-reactivity annotation layer of the OpenVax stack. Topiary normalizes DNA variants, RNA-assembled translations, reference proteins, and third-party pipeline tables (pVACseq, LENS, Exacto) into a unified typed `ProteinFragment` and long/wide `TopiaryResult` model. A declarative ranking DSL spanning all 19 canonical `mhctools.Kind` accessors with explicit MHC-dependence semantics (`single_allele`, `haplotype`, `none`) powers SHA-256-fingerprinted `SelectionPolicy` specifications that replay bit-identically from saved TSV and CSV files without re-invoking predictors. On a reproducible live benchmark across human (HLA), mouse (H2), and dog (DLA) cohorts using NetMHCpan 4.2c, MHCflurry 2.5.38, Varcode 14.7.0, and the 12,107,129-unique-9-mer offline OncoRef human proteome bundle, Topiary eliminates 100% of single-SNV ghost 9-mers on COLO829 melanoma cis-dinucleotide loci (18/18 in *PTBP3*; 9/9 in *KATNA1*), preserves safe CTAs (`MAGEA4`, `CTAG1B`) while surfacing a 4-occurrence paralog review flag (`ENSG00000275013`) on `PRAME 435` (`NLTHVLYPV`) alongside distinct confirmed versus predicted MS presentation tiers, accelerates warm context-aware cached scans 6.98× over live MHCflurry, and computes all 18 scalar biophysical and manufacturability properties in 9.65 µs/peptide (291.4× faster than per-peptide DataFrame construction).

### Introduction

Personalized cancer immunotherapy, off-the-shelf tumor-associated antigen vaccines, and comparative veterinary oncology depend on prioritizing short peptides presented by major histocompatibility complex (MHC) molecules [1-3]. Consortium benchmarking by TESLA [12] demonstrated that T-cell immunogenicity is jointly governed by pMHC binding affinity, complex stability [24], tumor expression, differential mutant-versus-wild-type binding (agretopicity / DAI) [20], and pathogen similarity (foreignness) [21]—while simultaneously revealing wide discordance across predictors such as NetMHCpan [3], MHCflurry [2], MixMHCpred [25], PRIME [26], BigMHC [27], and proteasomal cleavage models [28]. Although end-to-end pipelines and feature annotators including pVACtools [4], LENS [5], NeoFox [14], antigen.garnish [15], MuPeXI [16], NextNEOpi [17], Neopepsee [18], and IEDB-AR [19] address parts of this workflow, composing heterogeneous tools into an auditable, multi-species prioritization pass remains brittle.

Four recurring failure modes motivate Topiary's architecture. First, somatic variant callers emit adjacent cis multi-nucleotide variants (MNVs) such as UV-induced CC>TT dinucleotide substitutions as separate VCF records; translating each SNV independently misclassifies coding consequences [13], emitting nonexistent "ghost" mutant peptides while omitting the true joint translation. Second, multi-modal prediction tables mix per-allele affinity (`pMHC_affinity`), genotype-level presentation (`pMHC_presentation`), and allele-free readouts (`antigen_processing`, `foreignness`, cleavage, pharmacokinetics); naive table joins either drop allele-free scores or erroneously broadcast missing-allele rows across every allele. Third, binary subtraction of the reference human proteome discards clinically actionable cancer-testis antigens (`PRAME`, `MAGEA4`, `CTAG1B`), whereas uncritical CTA whitelisting can overlook peptide sharing with somatic paralogs or vital-organ proteins associated with fatal clinical cross-reactivity—notably MAGE-A3 TCR cross-reactivity against cardiac *TTN* [7, 22] and brain-expressed *MAGE-A12* [23]. Fourth, ranking formulas and threshold scripts drift silently across predictor versions unless scoring policies and provenance are serialized alongside predictions.

Topiary addresses these challenges as the central typed epitope-prediction and ranking engine of the OpenVax stack, bridging upstream sequence, variant, and reference-proteome packages (`pyensembl`, `varcode`, `isovar`, `mhctools`, `mhcgnomes`, `oncoref`, `weirdo`) with downstream vaccine design (`vaxrank`) [1]. Here we describe Topiary's design, contrast it with related epitope prioritization frameworks, and evaluate five core capabilities on a reproducible benchmark suite (`examples/technical-report/run_benchmarks.py`).

## Results

*Results*

### Typed Architecture and Cross-Species Multi-Predictor Integration

Topiary separates antigen representation (`ProteinFragment`), multi-predictor execution and version-locked caching (`TopiaryPredictor`, `CachedPredictor`), typed tabular outputs (`TopiaryResult`), declarative policy evaluation (`SelectionPolicy`), and non-destructive cross-reactivity annotation (`SelfProteome`) (Fig. 1). Allele strings across vertebrate species are canonicalized through `mhcgnomes` rather than species-specific prefixes, and every prediction kind carries explicit MHC-dependence semantics (`single_allele`, `haplotype`, or `none`) centralized in `KIND_MHC_DEPENDENCE` and `mhc_dependence()`.

![Figure 1](figures/fig1_topiary_architecture.pdf)

*Figure 1. Architecture of Topiary across the OpenVax immunogenomics stack. DNA variants (Varcode/PyEnsembl), tumor RNA assemblies (Isovar), protein/CTA sequences, and external pipeline outputs (pVACseq, LENS, Exacto) normalize into typed `ProteinFragment` records and `mhcgnomes`-canonicalized alleles, feeding multi-predictor inference or a context-aware `CachedPredictor`, the 19-kind ranking DSL, offline OncoRef `SelfProteome` annotation, and SHA-256-digested `SelectionPolicy` replay.*

To test cross-species normalization, multi-predictor complementarity, and exact equivalence between Topiary's Python AST DSL and its string parser, we scored 15 curated viral, somatic, and CTA epitopes across *Homo sapiens* (HLA), *Mus musculus* (H2), and *Canis lupus familiaris* (DLA) using live NetMHCpan 4.2c (`-BA` and `EL`) and MHCflurry 2.5.38 (Fig. 2, Table 1). Both predictors agreed closely on canonical strong binders including Influenza M1 `GILGFVFTL` (10.68 nM NetMHCpan vs. 25.84 nM MHCflurry on `HLA-A*02:01`), CMV pp65 `TPRVTGGGAM` (4.74 vs. 14.43 nM on `HLA-B*07:02`), and `PRAME 435` `NLTHVLYPV` (6.66 vs. 13.73 nM). At the same time, clinically validated non-canonical binders showed marked predictor divergence: the *KRAS* G12D / `HLA-C*08:02` epitope `GADGVGKSA` [6] scored 108.83 nM under MHCflurry (33.74× tighter than wild-type `GAGGVGKSA` at 3,672.09 nM) versus 5,398.34 nM under NetMHCpan (still a 5.89× mutant-over-WT improvement), while `ARHGAP5 T437I` (`EMKEKFKKI`, `HLA-B*08:01`) exhibited a 10.45× NetMHCpan binding gain over wild-type (82.47 vs. 861.80 nM). Across murine (`H2-K*b`, `H2-D*b`) and canine (`DLA-88*501:01`, `DLA-88*034:01`) cohorts, the identical pipeline recovered OVA `SIINFEKL` (26.80 nM), B16 `Phip T441N` (470.34 nM), and canine osteosarcoma *TP53* `KTYQGNYGF` (129.26 nM, 0.018% rank, EL 0.6579). Filtering with Python DSL nodes (`Affinity <= 500` and `wt.Affinity.value > Affinity.value`) and parsed strings (`parse(...)`) produced bit-identical DataFrames (`dsl_exact_parity: true`, `wt_dsl_exact_parity: true`) across all 19 canonical `mhctools.Kind` accessors.

![Figure 2](figures/fig2_multipredictor_multispecies.pdf)

*Figure 2. Multi-predictor, multi-species epitope scoring and mutant-versus-wild-type contrast. (A) Predicted MHC IC50 (nM, log scale; lower = stronger; 50 nM and 500 nM thresholds marked) across 15 curated viral, somatic, and CTA epitopes spanning human (HLA), mouse (H2), and canine (DLA) alleles canonicalized via `mhcgnomes`. (B) Paired mutant (`affinity.value`) versus wild-type (`wt.affinity.value`) binding contrast evaluated via Topiary's `wt.*` DSL scope.*

**Table 1.** Summary of multi-predictor, multi-species epitope scoring (NetMHCpan 4.2c and MHCflurry 2.5.38).

| Species | Epitope | Allele | Peptide | NetMHCpan IC50 (nM) | MHCflurry IC50 (nM) | WT/Mut Ratio |
|---|---|---|---|---:|---:|---:|
| Human | Flu M1 (Viral) | `HLA-A*02:01` | `GILGFVFTL` | 10.68 | 25.84 | — |
| Human | CMV pp65 (Viral) | `HLA-B*07:02` | `TPRVTGGGAM` | 4.74 | 14.43 | — |
| Human | KRAS G12D | `HLA-A*11:01` | `VVGADGVGK` | 426.56 | 126.93 | 0.63× |
| Human | KRAS G12D (C08) | `HLA-C*08:02` | `GADGVGKSA` | 5,398.34 | 108.83 | 5.89× (33.7× MF) |
| Human | ARHGAP5 T437I | `HLA-B*08:01` | `EMKEKFKKI` | 82.47 | 54.04 | 10.45× |
| Human | PRAME 435 (CTA) | `HLA-A*02:01` | `NLTHVLYPV` | 6.66 | 13.73 | — |
| Human | CTAG1B 157 (CTA) | `HLA-A*02:01` | `SLLMWITQC` | 4,321.97 | 375.32 | — |
| Mouse | OVA 257 | `H2-K*b` | `SIINFEKL` | 26.80 | — | — |
| Mouse | B16 Phip T441N | `H2-K*b` | `VIHAVNNM` | 470.34 | — | 0.94× |
| Dog | WLOS TP53 mut2 | `DLA-88*034:01` | `KTYQGNYGF` | 129.26 | — | 1.19× |

*Complete 15-epitope table including BRAF V600E, HPV16 E7, MAGEA4 230, B16 Wdr13 S460I, and WLOS TP53 mut1 is provided in the accompanying benchmark archive.*

### Phased Cis-MNV Collapse, External Readers, and Bit-Exact Policy Replay

We next benchmarked variant consequence modeling with Varcode 14.7.0 on GRCh38 (Ensembl 93) across five oncogenic hotspots (*KRAS* G12D/G12V, *BRAF* V600E, *TP53* R175H, *PIK3CA* H1047R), two real COLO829 melanoma cis CC>TT dinucleotide loci (*PTBP3* and *KATNA1*), and a synthetic complete-CDS nonsense-mediated decay (NMD) transcript (Fig. 3a). Unphased translation of COLO829 *PTBP3* (`chr9:112292241 G>A` + `chr9:112292242 G>A`) produced two single-SNV fragments (`p.P43L`, `p.P43S`) and 18 unique mutant 9-mers, all of which are nonexistent ghost peptides; enabling `collapse_cis=True` collapsed them into the single true joint haplotype (`p.P43F`, 9 unique 9-mers), eliminating 18/18 (100%) ghost 9-mers. Similarly, COLO829 *KATNA1* (`chr6:147463684 G>A` + `chr6:147463685 G>A`) collapsed from 2 fragments (`p.P241L`, `p.P241S`, 18 unique 9-mers) to 1 fragment (`p.P241L`, 9 unique 9-mers), eliminating 9 ghost 9-mers. Topiary also fails closed on `Unresolved` or `Failure` joint haplotypes rather than leaking superseded single-variant fragments, and surfaces Varcode 14.7's opt-in `annotate_noncanonical_coding=True` flag (recovering 1 coding fragment `p.A6V` / 6 predictions from a complete-CDS NMD transcript skipped under default settings).

To evaluate cross-pipeline unification and reproducible ranking, we normalized committed pVACseq (8 all-epitopes and 10 aggregated rows), LENS (auto-detected `v1.9`, 29 rows), and Exacto (228 rows / 228 fragments) fixtures and compared three SHA-256-digested `SelectionPolicy` configurations on a seven-candidate multi-modal cohort (Fig. 3b, Supplementary Table S1). Ranking by `affinity-only` (`f764c3715217`) elevated a high-cysteine, poor-presenting decoy (`CYCWEAKCP`, IC50 22 nM, presentation 0.12, C-terminal proline) to rank #2 ahead of Influenza M1 (`GILGFVFTL`, #4). Switching to `presentation-weighted` (`429122713369`) or `multi-modal-clean` (`5e48110bd902`, combining presentation, `peptide_view(foreignness.score)`, `peptide_view(processing.score)`, cysteine penalty, and a `no_difficult_cterm` eligibility criterion) promoted `GILGFVFTL` (#1, score 0.7605) and `EMKEKFKKI` (#2, 0.7555) while demoting `CYCWEAKCP` to rank #7 (-0.3250, ineligible), yielding 16 occurrence-level rank/score changes relative to `affinity-only`. All three policies replayed bit-identically (`check_exact=True`) from saved TSV and CSV files via `replay_selection_policy()` without calling any predictor, and structured list/dict annotations survived `to_wide().to_long()` round-trips losslessly.

![Figure 3](figures/fig3_phasing_and_policies.pdf)

*Figure 3. Phased cis-MNV ghost elimination and multi-objective SelectionPolicy rank trajectories. (a) Unphased versus phased (`collapse_cis=True`) mutant 9-mer counts on COLO829 melanoma dinucleotide loci (*PTBP3* and *KATNA1*), showing elimination of 18/18 and 9/18 ghost peptides respectively. (b) Candidate rank trajectories across `affinity-only`, `presentation-weighted`, and `multi-modal-clean` policies, all verified for bit-exact TSV and CSV replay.*

### Offline OncoRef Self-Proteome Role Policies and MS Presentation Tiers

To replace destructive binary proteome subtraction with auditable safety metadata, `SelfProteome.from_oncoref_bundle()` indexes SHA-256-verified offline OncoRef sequence bundles while preserving per-occurrence antigen safety roles (`exclude`, `review`, `allow`). Loading the full current human OncoRef bundle (`oncoref 1.65.0`, 12,107,129 unique 9-mers; 539.39 s cold build) and querying 10 benchmark epitopes across three role policies demonstrated clean separation of therapeutic CTAs, ambiguous paralogs, and unsafe normal-tissue epitopes (Fig. 4, Table 2).

![Figure 4](figures/fig4_oncoref_self_proteome.pdf)

*Figure 4. Offline OncoRef self-proteome role policies and external MS presentation tiers across 12,107,129 unique human 9-mers. (a) In-scope self-match counts under `precautionary_default` (`exclude` + `review`), `strict_unsafe_only` (`exclude`), and `central_tolerance_all` (all roles), highlighting preservation of clean CTAs (`MAGEA4`, `CTAG1B`) and discovery of 4 paralog `review` occurrences on `PRAME 435` (`NLTHVLYPV`). (b) Separation of confirmed versus predicted same-allele MS observations attached via `attach_self_evidence()`.*

Viral (`GILGFVFTL`, `RAHYNIVTF`) and somatic neoantigen (`VVGADGVGK`, `EMKEKFKKI`) epitopes had zero genomic matches across all 12.1M human 9-mers. Unsafe normal-tissue peptides—cardiac *TTN* `ESDPIVAQY` (12 origins) [7], *ERBB2* E75 `KIFGSLAFL` (21 origins), and hepatic *ALB* `LVNEVTEFA` (48 origins)—were flagged under every policy. Clean CTAs `MAGEA4 230` (`KVLEHVVRV`, 29 `allow` origins across 2 genes) and `CTAG1B 157` (`SLLMWITQC`, 3 `allow` origins across 3 genes) carried 0 in-scope hits under `precautionary_default` and `strict_unsafe_only`, while remaining visible under `central_tolerance_all` for thymic-tolerance modeling. Crucially, `PRAME 435` (`NLTHVLYPV`) mapped to 9 total origins across 2 genes: 5 `allow` origins in *PRAME* (`ENSG00000185686`) and 4 `review` origins in a paralogous locus (`ENSG00000275013`). Under `precautionary_default`, Topiary flagged these 4 `review` origins (`self_has_review_match=True`, `self_has_unsafe_match=False`) without deleting the candidate. Attaching external immunopeptidomics observations (modeled on HLA Ligand Atlas [8]) via `attach_self_evidence()` cleanly separated confirmed same-allele MS detections (`KIFGSLAFL`, `ESDPIVAQY`) from predicted same-allele MS (`NLTHVLYPV`) and persisted identically through TSV round-trip and string DSL queries.

**Table 2.** OncoRef role-policy match counts across 12,107,129 unique human 9-mers.

| Epitope | Category | Peptide | Origins (Genes) | Roles | Precautionary | Strict Unsafe | All Self |
|---|---|---|---:|---|---:|---:|---:|
| Flu M1 / KRAS G12D | Viral / Somatic | `GILGFVFTL` / `VVGADGVGK` | 0 (0) | — | 0 | 0 | 0 |
| PRAME 435 | CTA | `NLTHVLYPV` | 9 (2) | `allow`, `review` | 4 | 0 | 9 |
| MAGEA4 230 | CTA | `KVLEHVVRV` | 29 (2) | `allow` | 0 | 0 | 29 |
| CTAG1B 157 | CTA | `SLLMWITQC` | 3 (3) | `allow` | 0 | 0 | 3 |
| TTN (cardiac) | Unsafe self | `ESDPIVAQY` | 12 (1) | `exclude` | 12 | 12 | 12 |
| ERBB2 (E75) | Unsafe self | `KIFGSLAFL` | 21 (1) | `exclude` | 21 | 21 | 21 |
| ALB (liver) | Unsafe self | `LVNEVTEFA` | 48 (1) | `exclude` | 48 | 48 | 48 |

*Precautionary includes `exclude` and `review`; Strict Unsafe includes `exclude` only; All Self includes `exclude`, `review`, and `allow`.*

### Context-Aware Caching and Zero-DataFrame Scalar Peptide Properties

Iterative policy refinement and vaccine-window scoring depend on fast, safe prediction reuse and low-overhead biophysical descriptors. On 20 distinct 30-aa protein windows scored against `HLA-A*02:01` and `HLA-B*07:02` (1,760 multi-kind rows), a warm `CachedPredictor` completed in 0.1587 s versus 1.1078 s for already-warmed MHCflurry 2.5.38 (**6.98× speedup**) while enforcing single-version identity, flanking-context agreement, and explicit conflict detection (`conflicting_predictions()` caught 2/2 injected discordant rows) (Fig. 5a, Table 3). Notably, executing this benchmark on pandas 3.1.2 uncovered a 45.7×–135× lookup regression (`openvax/topiary#679`) caused by per-lookup `iloc[...].to_dict("records")` slicing on Arrow string columns; lazily caching materialized record dicts and allele lists (`v5.129.1`) restored sub-200 ms throughput.

For biophysical and solid-phase synthesis manufacturability descriptors [9-11], Topiary's scalar `peptide_properties()` shares exact kernels with DataFrame-level `add_peptide_properties()` while eliminating per-call DataFrame overhead. Across 1,000 random 8–25 aa peptides (15 manufacturability properties), scalar `peptide_properties()` ran in 15.32 ms total (15.32 µs/peptide) versus 4,463.61 ms (4,463.61 µs/peptide) for single-row `add_peptide_properties()`—a **291.4× speedup** matching batched DataFrame speed (11.10 µs/peptide) with 100% element-wise parity across all 18 properties (9.65 µs/peptide for all 18 scalar properties) (Fig. 5b, Table 3).

![Figure 5](figures/fig5_cache_and_scalar_perf.pdf)

*Figure 5. Throughput of context-aware `CachedPredictor` and scalar `peptide_properties()`. (a) Latency for scoring 20 x 30-aa protein windows across 2 alleles (1,760 multi-kind rows) with warmed live MHCflurry 2.5.38 (1.108 s) versus warm `CachedPredictor` (0.159 s, 6.98x speedup). (b) Per-peptide latency (log scale) across 1,000 peptides (15 manufacturability properties): scalar `peptide_properties()` (15.32 us/peptide) achieves a 291.4x speedup over single-row `add_peptide_properties()` while matching batched DataFrame throughput.*

**Table 3.** Throughput and invariant verification for `CachedPredictor` and `peptide_properties()`.

| Benchmark | Workload | Latency | Speedup | Verified Invariant |
|---|---|---:|---:|---|
| Live MHCflurry 2.5.38 (warmed) | 20 × 30-aa windows (1,760 rows) | 1,107.8 ms | 1.00× | Baseline multi-kind predictions |
| Warm `CachedPredictor` (`v5.129.1`) | 20 × 30-aa windows (1,760 rows) | 158.7 ms | 6.98× | Exact output + 2/2 conflicts caught |
| Single-row `add_peptide_properties()` | 1,000 peptides (15 mfg props) | 4,463.6 µs/pep | 1.00× | Per-peptide DataFrame baseline |
| Scalar `peptide_properties()` | 1,000 peptides (15 mfg props) | 15.32 µs/pep | 291.4× | 100% parity on 50/50 peptides (18 props) |
| Batched `add_peptide_properties()` | 1,000 peptides (15 mfg props) | 11.10 µs/pep | 402.1× | Shared implementation with scalar API |

## Discussion

*Discussion*

Topiary demonstrates that turning epitope prioritization from ad-hoc glue code into a typed, declarative system improves both scientific accuracy and operational reproducibility. Preserving full genomic origins and OncoRef safety roles rather than performing binary proteome subtraction directly resolves the tension between retaining therapeutic CTAs and catching shared paralog or vital-organ liabilities such as `PRAME 435` / `ENSG00000275013`, cardiac *TTN* [7, 22], or *MAGE-A12* [23]. Similarly, fail-closed *cis*-MNV collapse eliminates whole classes of nonexistent ghost peptides in UV-mutated tumors, while SHA-256-fingerprinted `SelectionPolicy` replay guarantees that archived clinical or cohort rankings remain reproducible even as underlying MHC predictors evolve.

### Comparison with Related Frameworks

Existing neoantigen tools span complementary architectural layers (Table 4). Nextflow orchestrators such as LENS [5] and NextNEOpi [17] excel at automating raw sequencing through HLA typing, variant calling, and multi-antigen discovery (including ERVs, fusions, and viral antigens in LENS), while pVACtools [4] provides a mature VEP-based clinical suite with proximal variant phasing and tiered reporting (`Pass`, `Relaxed`, `Low`), and IEDB-AR [19] offers interactive web/REST access to reference predictors. In the post-prediction annotation space, NeoFox [14] standardizes ~16 literature features (binding, DAI [20], self-dissimilarity, pathogen recognition potential [21]) in Python, antigen.garnish [15] brings multi-predictor ensembles and IEDB foreignness to R, and MuPeXI [16] and Neopepsee [18] couple single-SNV sequence extraction to fixed priority or machine-learning scores.

Topiary complements rather than replaces upstream workflow orchestrators and individual pMHC models [2, 3, 24-28]. Its distinct contribution is a composable Python library and CLI combining: (i) cross-pipeline ingestion (`read_pvacseq`, `read_lens`, `read_exacto`) into one typed long/wide table; (ii) native cross-species MHC normalization via `mhcgnomes` (HLA, H2, DLA); (iii) a 19-kind Python/string ranking DSL with explicit `single_allele` / `haplotype` / `none` projection and bit-exact SHA-256 `SelectionPolicy` replay; (iv) fail-closed `varcode 14.7` *cis*-MNV collapse and opt-in noncanonical coding; and (v) non-destructive OncoRef role-aware self-proteome and MS presentation-tier auditing [8] paired with a version- and flank-locked `CachedPredictor`.

**Table 4.** Architectural comparison of Topiary with related neoantigen prioritization frameworks.

| Framework | Primary Scope | Ranking & Replay | Cross-Pipeline Input | Self-Proteome Safety | Species / Cache |
|---|---|---|---|---|---|
| **Topiary** | Python library, DSL & CLI | 19-kind AST/string DSL; SHA-256 bit-exact replay | Native (`pVACseq`, `LENS`, `Exacto`) | Non-destructive OncoRef roles + MS tiers | HLA/H2/DLA; version- & flank-locked cache |
| **pVACtools** [4] | Clinical VEP-to-epitope suite | Fixed threshold tiers (`Pass`/`Relaxed`) | pVACtools outputs | Reference match flag | Human-centered; no unified cache API |
| **LENS** [5] | Multi-antigen Nextflow pipeline | Workflow tables & annotations | LENS workflow | Reference filtering | Human HLA; Nextflow task cache |
| **NeoFox** [14] | Python feature annotator | Fixed ~16 literature features | Tabular neoantigens | Self-dissimilarity & foreignness | Human HLA; no cache API |
| **antigen.garnish** [15] | Multi-predictor R package | Ensemble + foreignness composite | VCF / peptide tables | Dissimilarity & IEDB BLAST | Human & mouse; no cache API |
| **MuPeXI** [16] | VCF-to-priority wrapper | Fixed priority score (NetMHCpan) | VCF only | Normal-peptide similarity | Human HLA; no cache API |

*Expanded comparison including NextNEOpi [17], Neopepsee [18], and IEDB-AR [19] is provided in the Living Technical Report (`docs/technical-report.md`).*

### Limitations

Key limitations remain. Building an in-memory 12.1M-9-mer human `SelfProteome` from raw OncoRef bundle sequences takes ~9 minutes on a single core; pre-indexed memory-mapped k-mer stores are a priority for future releases. Computational MHC binding and presentation scores remain surrogates rather than direct measurements of T-cell immunogenicity, and proprietary predictors (such as DTU Health Tech's NetMHCpan suite) require external licensing outside Topiary's Apache-2.0 distribution.

## Methods

*Methods*

### Implementation and Software Stack

Topiary (`v5.129.3`) is implemented in Python 3.11+ with `pandas 3.x` and distributed under the Apache-2.0 license at `https://github.com/openvax/topiary`. Live benchmarks were executed with `mhctools 4.15.1`, `mhcgnomes 3.103.6`, `mhcflurry 2.5.38`, `NetMHCpan 4.2c`, `varcode 14.7.0`, `pyensembl 2.44.7` (GRCh38 Ensembl 93), `isovar 1.107.9`, `oncoref 1.65.0`, `weirdo 2.9.5`, `pandas 3.1.2`, and `numpy 2.5.5`.

### Reproducible Benchmark Execution

All five benchmark modules and vector figures are generated directly by `examples/technical-report/run_benchmarks.py` and persisted in `examples/technical-report/benchmark_results.json`. Continuous integration executes `--offline-smoke` (`tests/test_technical_report_benchmarks.py`) using `RandomBindingPredictor` and a compact SHA-256-verified synthetic OncoRef bundle to verify pipeline integrity without external predictor binaries or large reference downloads. Detailed protocol parameters, CLI mappings, and complete 19-kind and 18-property registries are maintained in the Living Technical Report (`docs/technical-report.md`).

## References

*References*

1. Rubinsteyn, A., Hodes, I., Kodysh, J., & Hammerbacher, J. (2017). Vaxrank: a computational tool for designing personalized cancer vaccines. *Frontiers in Immunology*, 8, 1807.
2. O'Donnell, T. J., Rubinsteyn, A., & Laserson, U. (2020). MHCflurry 2.0: improved pan-allele prediction of MHC class I-presented peptides by incorporating antigen processing. *Cell Systems*, 11(1), 42-48.
3. Reynisson, B., Alvarez, B., Paul, S., Peters, B., & Nielsen, M. (2020). NetMHCpan-4.1 and NetMHCIIpan-4.0: improved predictions of MHC antigen presentation by concurrent motif deconvolution and integration of MS MHC eluted ligand data. *Nucleic Acids Research*, 48(W1), W449-W454.
4. Hundal, J., Kiwala, S., McMichael, J., Miller, C. A., Xia, H., Wollam, A. T., et al. (2020). pVACtools: a computational toolkit to identify and visualize cancer neoantigens. *Cancer Immunology Research*, 8(3), 409-420.
5. Vensko, S. P., Olsen, K., Bortone, D., Smith, C. C., Chai, S., Beckabir, W., et al. (2023). LENS: Landscape of Effective Neoantigens Software. *Bioinformatics*, 39(6), btad322.
6. Tran, E., Robbins, P. F., Lu, Y. C., Prickett, T. D., Gartner, J. J., Jia, L., et al. (2016). T-cell transfer therapy targeting mutant KRAS in cancer. *New England Journal of Medicine*, 375(23), 2255-2262.
7. Linette, G. P., Stadtmauer, E. A., Maus, M. V., Rapoport, A. P., Levine, B. L., Emery, L., et al. (2013). Cardiovascular toxicity and titin cross-reactivity of affinity-enhanced T cells in myeloma and melanoma. *Blood*, 122(6), 863-871.
8. Marcu, A., Bichmann, L., Kuchenbecker, L., Kowalewski, D. J., Freudenmann, L. K., Backert, L., et al. (2021). HLA Ligand Atlas: a benign reference of HLA-presented peptides to improve T-cell-based cancer immunotherapy. *Journal for ImmunoTherapy of Cancer*, 9(4), e002071.
9. Guruprasad, K., Reddy, B. V. B., & Pandit, M. W. (1990). Correlation between stability of a protein and its dipeptide composition. *Protein Engineering*, 4(2), 155-161.
10. Kyte, J., & Doolittle, R. F. (1982). A simple method for displaying the hydropathic character of a protein. *Journal of Molecular Biology*, 157(1), 105-132.
11. Calis, J. J. A., Maybeno, M., Greenbaum, J. A., Weiskopf, D., De Silva, A. D., Sette, A., et al. (2013). Properties of MHC class I presented peptides that enhance immunogenicity. *PLoS Computational Biology*, 9(10), e1003266.
12. Wells, D. K., van Buuren, M. M., Dang, K. K., Hubbard-Lucey, V. M., Sheehan, K. C. F., Campbell, K. M., et al. (2020). Key parameters of tumor epitope immunogenicity revealed through a consortium approach improve neoantigen prediction. *Cell*, 183(3), 818-834.e13.
13. Wang, Q., Pierce-Hoffman, E., Cummings, B. B., Alföldi, J., Francioli, L. C., Gauthier, L. D., et al. (2020). Landscape of multi-nucleotide variants in 125,748 human exomes and 15,708 genomes. *Nature Communications*, 11, 2539.
14. Lang, F., Riesgo-Ferreiro, P., Löwer, M., Sahin, U., & Schrörs, B. (2021). NeoFox: annotating neoantigen candidates with neoantigen features. *Bioinformatics*, 37(22), 4246-4247.
15. Richman, L. P., Vonderheide, R. H., & Rech, A. J. (2019). Neoantigen dissimilarity to the self-proteome predicts immunogenicity and response to immune checkpoint blockade. *Cell Systems*, 9(4), 375-382.e4.
16. Bjerregaard, A.-M., Nielsen, M., Hadrup, S. R., Szallasi, Z., & Eklund, A. C. (2017). MuPeXI: prediction of neo-epitopes from tumor sequencing data. *Cancer Immunology, Immunotherapy*, 66(9), 1123-1130.
17. Rieder, D., Fotakis, G., Ausserhofer, M., René, G., Paster, W., Trajanoski, Z., & Finotello, F. (2022). nextNEOpi: a comprehensive pipeline for computational neoantigen prediction. *Bioinformatics*, 38(4), 1131-1132.
18. Kim, S., Kim, H. S., Kim, E., Lee, M. G., Shin, E.-C., Paik, S., & Kim, S. (2018). Neopepsee: accurate genome-level prediction of neoantigens by harnessing sequence and amino acid immunogenicity information. *Annals of Oncology*, 29(4), 1030-1036.
19. Dhanda, S. K., Mahajan, S., Paul, S., Yan, Z., Kim, H., Jespersen, M. C., et al. (2019). IEDB-AR: immune epitope database-analysis resource in 2019. *Nucleic Acids Research*, 47(W1), W502-W506.
20. Duan, F., Duitama, J., Al Seesi, S., Ayres, C. M., Corcelli, S. A., Pawashe, A. P., et al. (2014). Genomic and bioinformatic profiling of mutational neoepitopes reveals new rules to predict anticancer immunogenicity. *Journal of Experimental Medicine*, 211(11), 2231-2248.
21. Łuksza, M., Riaz, N., Makarov, V., Balachandran, V. P., Hellmann, M. D., Solovyov, A., et al. (2017). A neoantigen fitness model predicts tumour response to checkpoint blockade immunotherapy. *Nature*, 551(7681), 517-520.
22. Cameron, B. J., Gerry, A. B., Dukes, J., Harper, J. V., Kannan, V., Bianchi, F. C., et al. (2013). Identification of a Titin-derived HLA-A1-presented peptide as a cross-reactive target for engineered MAGE A3-directed T cells. *Science Translational Medicine*, 5(197), 197ra103.
23. Morgan, R. A., Chinnasamy, N., Abate-Daga, D., Gros, A., Robbins, P. F., Zheng, Z., et al. (2013). Cancer regression and neurological toxicity following anti-MAGE-A3 TCR gene therapy. *Journal of Immunotherapy*, 36(2), 133-151.
24. Rasmussen, M., Fenoy, E., Harndahl, M., Kristensen, A. B., Nielsen, I. K., Nielsen, M., & Buus, S. (2016). Pan-specific prediction of peptide-MHC class I complex stability, a correlate of T cell immunogenicity. *The Journal of Immunology*, 197(4), 1517-1524.
25. Gfeller, D., Guillaume, P., Michaux, J., Pak, H.-S., Daniel, R. T., Racle, J., et al. (2018). The length distribution and multiple specificity of naturally presented HLA-I ligands. *The Journal of Immunology*, 201(12), 3705-3716.
26. Schmidt, J., Smith, A. R., Magnin, M., Racle, J., Devlin, J. R., Bobisse, S., et al. (2021). Prediction of neo-epitope immunogenicity reveals TCR recognition determinants and provides insight into immunoediting. *Cell Reports Medicine*, 2(2), 100194.
27. Albert, B. A., Yang, Y., Shao, X. M., Singh, D., Smith, K. N., Anagnostou, V., & Karchin, R. (2023). Deep neural networks predict class I major histocompatibility complex epitope presentation and transfer learn neoepitope immunogenicity. *Nature Machine Intelligence*, 5(8), 861-872.
28. Weeder, B. R., Wood, M. A., Li, E., Nellore, A., & Thompson, R. F. (2021). pepsickle rapidly and accurately predicts proteasomal cleavage sites for improved neoantigen identification. *Bioinformatics*, 37(21), 3723-3733.

<!-- PART: SUPPLEMENT -->

## Supplementary Information

*Supplementary Information*

### Supplementary Note S1: SelectionPolicy Digest and Predictor-Free Replay

Each `SelectionPolicy` encodes its name, `filter_by` and `score_by` expressions, sort direction, optional strata, ordered `SelectionCriterion` rules (`eligibility` or `flag`), and pinned `default_methods` / `default_versions`. Writing an evaluated `TopiaryResult` with `to_tsv()` or `to_csv()` embeds the normalized policy JSON and its SHA-256 digest in `#` header lines. Calling `replay_selection_policy()` reconstructs the exact policy from disk and re-evaluates all occurrence scores, ranks, and eligibility decisions without instantiating any MHC predictor (`pd.testing.assert_series_equal(..., check_exact=True)` across both TSV and CSV in Module 3).

### Supplementary Note S2: MHC-Dependence Resolution Priority

Topiary resolves MHC dependence for every prediction kind through a single public function (`mhc_dependence`) consulting four sources in strict order: (1) per-model `kind_support()` metadata, (2) presence of a genotype `allele_set` column in the rows, (3) the centralized 23-kind `KIND_MHC_DEPENDENCE` table (covering all 19 canonical DSL `KindAccessor` singletons plus matrix-specific pharmacokinetic half-lives), and (4) row inspection solely for unknown third-party kinds. Blank alleles on allele-scoped kinds emit explicit warnings rather than silently broadcasting values across unrelated alleles.

**Table S1.** Multi-modal `SelectionPolicy` configurations evaluated in Module 3.

| Policy | SHA-256 Prefix | Top-Ranked Peptide (Score) | Lowest-Ranked Peptide (Score) | Replay |
|---|---|---|---|---|
| `affinity-only` | `f764c3715217` | `NLTHVLYPV` (13.73 nM) | `VVGADGVGK` (126.93 nM) | Bit-exact |
| `presentation-weighted` | `429122713369` | `GILGFVFTL` (0.8588) | `CYCWEAKCP` (0.3714) | Bit-exact |
| `multi-modal-clean` | `5e48110bd902` | `GILGFVFTL` (0.7605) | `CYCWEAKCP` (-0.3250, ineligible) | Bit-exact |

*`CYCWEAKCP` ranks #2 under `affinity-only` (22.00 nM) and drops to #7 under `presentation-weighted` and `multi-modal-clean`, where it is also marked ineligible by `no_difficult_cterm`.*

**Table S2.** Variant consequence, cis-MNV collapse, and external reader benchmarks (Modules 2 and 3).

| Experiment / Reader | Configuration | Fragments / Rows | Key Outcome |
|---|---|---:|---|
| COLO829 *PTBP3* CC>TT | Unphased vs. `collapse_cis=True` | 2 -> 1 fragment | 18 -> 9 unique 9-mers; 18/18 ghost 9-mers eliminated (`p.P43F`) |
| COLO829 *KATNA1* CC>TT | Unphased vs. `collapse_cis=True` | 2 -> 1 fragment | 18 -> 9 unique 9-mers; 9 ghost 9-mers eliminated (`p.P241L`) |
| NMD complete-CDS | `annotate_noncanonical_coding` False vs. True | 0 -> 1 fragment | 0 -> 6 predictions recovered (`p.A6V`) |
| `read_pvacseq()` | `all_epitopes` / `aggregated` fixtures | 8 / 10 rows | Shared normalization helper; canonical alleles and kinds |
| `read_lens()` | Auto-detected `v1.9` fixture | 29 rows | Multi-source somatic, CTA, ERV, and viral rows preserved |
| `read_exacto()` | Exacto TSV fixture | 228 rows (228 frags) | Typed `ProteinFragment` provenance preserved |

**Table S3.** Attached self-presentation evidence tiers (`attach_self_evidence`, Module 4).

| Peptide | Allele | OncoRef Roles | Confirmed Same-Allele MS | Predicted Same-Allele MS | In-Scope Matches |
|---|---|---|---|---|---:|
| `GILGFVFTL` | `HLA-A*02:01` | — | False | False | 0 |
| `VVGADGVGK` | `HLA-A*11:01` | — | False | False | 0 |
| `KVLEHVVRV` | `HLA-A*02:01` | `allow` | False | False | 0 |
| `NLTHVLYPV` | `HLA-A*02:01` | `allow`, `review` | False | True | 4 |
| `KIFGSLAFL` | `HLA-A*02:01` | `exclude` | True | False | 21 |
| `ESDPIVAQY` | `HLA-A*01:01` | `exclude` | True | False | 12 |

*All attached boolean and count columns round-tripped losslessly through TSV and filtered identically with string DSL expressions.*
