# Topiary: Composable Multi-Modal Epitope Prediction, Ranking, and Self-Proteome Safety Annotation Across the OpenVax Stack

<p class="report-subtitle">Living Technical Report — Architecture, Ranking DSL, Phased Variant Consequence Modeling, Offline OncoRef Self-Proteome Indexing, and Reproducible Benchmarks</p>

<p class="report-authors">Alex Rubinsteyn<sup>1,*</sup>, Tavi Nathanson<sup>2</sup>, Julia Kodysh<sup>2</sup>, B. Arman Aksoy<sup>1</sup>, Tim O'Donnell<sup>2</sup>, and Jeff Hammerbacher<sup>2</sup></p>

<p class="report-affiliations"><sup>1</sup>University of North Carolina at Chapel Hill &amp; OpenVax &nbsp;&middot;&nbsp; <sup>2</sup>Icahn School of Medicine at Mount Sinai &amp; OpenVax &nbsp;&middot;&nbsp; <sup>*</sup>Correspondence: <a href="mailto:alex@openvax.org">alex@openvax.org</a></p>

<div class="report-meta">
<span><strong>Software:</strong> Topiary v5.129.3 (Python 3.11+, pandas 3.x)</span>
<span><strong>Source:</strong> <a href="https://github.com/openvax/topiary">github.com/openvax/topiary</a></span>
<span><strong>Technical Report PDF:</strong> <a href="assets/technical-report/topiary-technical-report.pdf">topiary-technical-report.pdf</a></span>
<span><strong>bioRxiv Snapshot Preprint:</strong> <a href="https://github.com/openvax/topiary/blob/master/preprint/topiary-preprint-main.pdf">main.pdf</a> &middot; <a href="https://github.com/openvax/topiary/blob/master/preprint/topiary-preprint-combined.pdf">combined.pdf</a></span>
<span><strong>Benchmarks:</strong> <a href="https://github.com/openvax/topiary/blob/master/examples/technical-report/benchmark_results.json">benchmark_results.json</a></span>
</div>

### Abstract

Computational antigen selection for cancer vaccines, T-cell receptor therapies, and viral epitope mapping spans a fragmented landscape of variant annotators, multi-modal peptide–MHC predictors, external neoantigen pipelines, self-proteome safety filters, and peptide manufacturability heuristics. Ad-hoc glue scripts routinely break on multi-predictor schema drift, unphased *cis* multi-nucleotide variants, silent allele-scope collisions between single-allele and peptide-level predictions, destructive binary self-filtering that drops therapeutic cancer-testis antigens (CTAs), and non-reproducible ranking thresholds. Here we present **Topiary**, the composable epitope prediction, filtering, ranking, and cross-reactivity annotation layer of the OpenVax immunogenomics stack. Topiary unifies diverse antigen sources—somatic DNA variants, RNA-assembled protein fragments, reference proteins, and third-party pipeline tables (pVACseq, LENS, Exacto)—into a single typed `ProteinFragment` and long/wide `TopiaryResult` representation. A shared expression DSL (with exact Python-to-string parity across all 19 canonical `mhctools.Kind` accessors and explicit `single_allele`, `haplotype`, and `none` MHC-dependence projection) powers declarative `SelectionPolicy` specifications that replay identically from saved TSV and CSV artifacts without re-invoking predictors. Against a live multi-species benchmark spanning *Homo sapiens* (HLA), *Mus musculus* (H2), and *Canis lupus familiaris* (DLA) with NetMHCpan 4.2c, MHCflurry 2.5.38, Varcode 14.7.0, and the 12,107,129-unique-9-mer offline OncoRef human sequence bundle, we demonstrate: (i) exact Python/string DSL parity including mutant-versus-wild-type (`wt.*`) contrast (e.g., 10.45× NetMHCpan and 33.7× MHCflurry binding gains on somatic neoantigens); (ii) elimination of 100% of single-SNV ghost 9-mers (18/18 in COLO829 *PTBP3*; 9/9 in *KATNA1*) via `collapse_cis=True` plus opt-in complete-CDS NMD coding recovery; (iii) non-destructive OncoRef role-aware nearest-self annotation that preserves safe CTAs (`MAGEA4`, `CTAG1B`), surfaces an ambiguous `PRAME` paralog (`ENSG00000275013`) under precautionary policy while distinguishing confirmed from predicted MS presentation tiers; and (iv) 6.98× faster warm `CachedPredictor` protein scans over already-warmed MHCflurry (with strict version and conflict checks) alongside a 291.4× speedup from zero-DataFrame scalar `peptide_properties()` evaluation (9.65 µs/peptide across all 18 properties).

---

### Introduction

Selecting peptide epitopes for personalized cancer immunotherapy, off-the-shelf tumor-associated antigen (TAA) vaccines, or comparative veterinary oncology requires composing at least five distinct computational stages—each backed by an active primary literature and each prone to subtle failure modes when assembled with ad-hoc scripts:

1. **Antigen sequence generation** from somatic DNA variants (SNVs, indels, frameshifts, splice disruptions, phased *cis* multi-nucleotide variants whose unphased annotation systematically misclassifies coding consequences [Wang et al., 2020]), tumor RNA-seq assembled translations, structural variants, viral open reading frames, or curated cancer-testis antigen (CTA) catalogs.
2. **Multi-modal peptide–MHC (pMHC) and peptide-level inference**: the global TESLA consortium benchmark (Wells et al., 2020) demonstrated that T-cell immunogenicity is jointly governed by pMHC binding affinity, complex stability (Rasmussen et al., 2016), tumor expression, differential mutant-versus-wild-type binding (agretopicity / DAI; Duan et al., 2014), and pathogen similarity or foreignness (Łuksza et al., 2017)—while simultaneously exposing wide inter-pipeline discordance across predictors such as NetMHCpan (Reynisson et al., 2020), MHCflurry (O'Donnell et al., 2020), MixMHCpred (Gfeller et al., 2018), PRIME (Schmidt et al., 2021), BigMHC (Albert et al., 2023), and proteasomal cleavage models such as pepsickle (Weeder et al., 2021).
3. **Cross-pipeline evidence ingestion and normalization**, because clinical and translational cohorts frequently combine OpenVax outputs with pVACtools/pVACseq (Hundal et al., 2020), LENS (Vensko et al., 2023), or Exacto tables carrying divergent column schemas, versioned formats, and allele naming conventions.
4. **Cross-reactivity and self-proteome safety annotation**, where naive exclusion of every reference human 9-mer indiscriminately removes therapeutically actionable CTAs (`PRAME`, `MAGEA4`, `CTAG1B`), whereas ignoring tissue-restricted unsafe self proteins or paralogous loci risks fatal on-target/off-tumor toxicity—as demonstrated clinically by MAGE-A3 TCR cross-reactivity against cardiac *TTN* (Linette et al., 2013; Cameron et al., 2013) and brain-expressed *MAGE-A12* (Morgan et al., 2013).
5. **Auditable candidate ranking and downstream handoff**, ensuring that filtering rules, multi-objective weighting formulas, manufacturability penalties, and eligibility criteria can be versioned by cryptographic digest and replayed deterministically on saved tables—without silently changing semantics when a new predictor version is installed.

Topiary was originally created in 2015 as a lightweight wrapper pairing Varcode variant effects with MHCTools binding predictors. Over the past decade it has evolved into the central typed data model and ranking engine of the OpenVax stack, bridging upstream sequence/annotation libraries (`pyensembl`, `varcode`, `isovar`, `mhctools`, `mhcgnomes`, `oncoref`, `pirlygenes`, `weirdo`) and downstream vaccine design engines (`vaxrank`; Rubinsteyn et al., 2017) as well as cross-pipeline integrators (`tsamerge`).

This living technical report documents Topiary's current architecture (v5.129.3), formalizes its typed contracts and 19-kind ranking DSL, situates Topiary relative to existing neoantigen pipelines and annotation libraries, and evaluates every major subsystem on a reproducible five-module benchmark suite (`examples/technical-report/run_benchmarks.py`) executed against real predictors, real genomic annotations, real third-party pipeline fixtures, and the full 12.1M-peptide offline OncoRef human proteome bundle. A briefer, frozen bioRxiv-style snapshot manuscript covering the core methodology and empirical findings is maintained separately in `preprint/manuscript.md`.

---

*Architecture*

## Architecture & Typed OpenVax Interfaces

Topiary enforces a strict separation between **antigen representation** (`ProteinFragment`), **predictor execution and caching** (`TopiaryPredictor`, `CachedPredictor`), **tabular results with typed provenance** (`TopiaryResult`), **declarative filtering/ranking** (the ranking DSL and `SelectionPolicy`), and **non-destructive self-proteome safety annotation** (`SelfProteome`). Rather than passing loosely typed pandas DataFrames across stages and guessing what blank cells mean, each boundary carries an explicit contract.

![Figure 1](assets/technical-report/figures/fig1_topiary_architecture.svg)

<p class="figure-caption"><strong>Figure 1. End-to-end architecture of Topiary across the OpenVax immunogenomics stack.</strong> Heterogeneous antigen inputs—DNA variants translated through Varcode/PyEnsembl with optional <em>cis</em>-haplotype phasing and noncanonical coding recovery, RNA-assembled protein fragments from Isovar, raw peptide/FASTA/CTA catalogs, and external pipeline reports (pVACseq, LENS, Exacto)—normalize into typed <code>ProteinFragment</code> records and canonical <code>mhcgnomes</code> alleles. Multi-predictor inference runs through MHCTools or a version-locked, context-aware <code>CachedPredictor</code>, feeding a unified long/wide <code>TopiaryResult</code> table that composes the 19-kind ranking DSL, 18 scalar/vector peptide properties, offline OncoRef <code>SelfProteome</code> role and MS presentation-tier annotation, and SHA-256-fingerprinted <code>SelectionPolicy</code> replay.</p>

### Key Architectural Invariants

- **Canonical allele parsing via `mhcgnomes`:** Topiary never relies on `startswith("HLA-")` string heuristics. All alleles across human (HLA), mouse (H2), dog (DLA), non-human primates (Mamu), and other vertebrates are normalized through `mhcgnomes` (`parse_allele`, `canonical_allele_name`, `derive_mhc_class`), preventing silent drops or misclassifications in preclinical and comparative oncology workflows.
- **Explicit MHC-dependence projection:** Prediction kinds do not all share the same index granularity. `pMHC_affinity` and `pMHC_stability` are `single_allele`; `pMHC_presentation` can be `single_allele` (e.g., NetMHCpan EL) or `haplotype` (e.g., MHCflurry genotype presentation carrying an `allele_set`); `antigen_processing`, `foreignness`, proteolytic cleavage, and pharmacokinetic kinds are allele-free (`none`). Topiary centralizes this classification in `KIND_MHC_DEPENDENCE` and `mhc_dependence()`, consulting model `kind_support()`, row `allele_set`, and the canonical table in strict priority order. Explicit `peptide_view(...)` projections prevent allele-scoped rows with missing alleles from ever being silently broadcast across unrelated alleles.
- **One definition of statedness:** Missing values serialized through CSV or `astype(str)` turn into `"nan"`, `"None"`, or `"<NA>"`. Topiary centralizes statedness checks in `is_stated()` / `stated_values()` across alleles, predictor versions, kinds, and fragment fields so missing metadata is never misinterpreted as a named predictor version.
- **Long-form canonical table with lossless wide round-trip:** `TopiaryResult` stores one row per `(peptide, allele, kind, prediction_method_name, predictor_version)` in long form, supports pivoting to wide form (`to_wide()`) and back (`to_long()`), and serializes structured list/dict annotations (such as review tags or evidence metadata) losslessly through typed `#` metadata headers in TSV and CSV files.

**Table 1. Software stack and versions recorded during the live benchmark run (`examples/technical-report/benchmark_results.json`).**

| Component | Version | Role in Topiary Architecture |
|---|---|---|
| `topiary` | 5.129.1 | Core prediction orchestration, 19-kind DSL, `SelectionPolicy`, `SelfProteome`, `CachedPredictor`, CLI |
| `mhctools` | 4.15.1 | Unified predictor interface (`NetMHCpan`, `MHCflurry`, `Kind`, `PeptideInput`, `MeasurementContext`) |
| `mhcgnomes` | 3.103.6 | Cross-species MHC allele parsing and canonicalization (HLA, H2, DLA, Mamu, ...) |
| `mhcflurry` | 2.5.38 | Open-source neural Class I affinity, processing, and genotype presentation predictor |
| `NetMHCpan` | 4.2c | Pan-allele Class I binding affinity (`BA`) and eluted-ligand (`EL`) predictor (HLA, H2, DLA) |
| `varcode` | 14.7.0 | Variant consequence modeling, `collapse_cis=True` haplotypes, complete-CDS NMD & SpliceAI support |
| `pyensembl` | 2.44.7 | Local Ensembl genome/transcript/proteome database (GRCh38 Ensembl 93 in Module 2) |
| `isovar` | 1.107.9 | Tumor RNA-seq assembled mutant protein sequences and supporting read evidence |
| `oncoref` | 1.65.0 | Verified offline human/mouse/canine reference proteome bundles and antigen safety roles |
| `weirdo` | 2.9.5 | Peptide foreignness scoring against reference pathogen/self k-mer databases |
| `pirlygenes` | 6.4.5 | Tissue/tumor gene expression reference tables |
| `pandas` / `numpy` | 3.1.2 / 2.5.5 | Arrow-backed tabular execution and vectorized numerical evaluation |

---

*Results*

## Multi-Predictor, Multi-Species Scoring & the 19-Kind Ranking DSL

To verify multi-predictor integration, cross-species allele normalization, mutant-versus-wild-type (`wt.*`) contrast, and exact equivalence between Topiary's Python AST DSL and its string parser, Module 1 scored 15 curated epitopes across three vertebrate species (*Homo sapiens* HLA, *Mus musculus* H2, and *Canis lupus familiaris* DLA) using live `NetMHCpan 4.2c` (`-BA` + `EL`) and `MHCflurry 2.5.38` (`pMHC_affinity`, `pMHC_presentation`, `antigen_processing`).

![Figure 2](assets/technical-report/figures/fig2_multipredictor_multispecies.svg)

<p class="figure-caption"><strong>Figure 2. Multi-predictor, multi-species epitope scoring and mutant-versus-wild-type differential binding (Module 1).</strong> <strong>A</strong>, Predicted MHC binding IC<sub>50</sub> (nM, log scale; lower indicates tighter binding; dashed reference lines at 50 nM and 500 nM) across 15 curated epitopes spanning <em>Homo sapiens</em> (HLA viral, somatic, and CTA), <em>Mus musculus</em> (H2), and <em>Canis lupus familiaris</em> (DLA) alleles canonicalized via <code>mhcgnomes</code>. <strong>B</strong>, Paired mutant (<code>affinity.value</code>) versus wild-type (<code>wt.affinity.value</code>) IC<sub>50</sub> contrast evaluated through Topiary's <code>wt.*</code> DSL scope, highlighting anchor-creating somatic neoantigens including <code>ARHGAP5 T437I</code> (10.45&times; NetMHCpan gain) and <code>KRAS G12D</code>/<code>HLA-C*08:02</code> (5.89&times; NetMHCpan; 33.7&times; MHCflurry).</p>

### Quantitative Highlights (Module 1)

- **Exact DSL parity across all 19 canonical kinds:** Topiary exposes all 19 canonical `mhctools.Kind` accessors (`Affinity`, `Presentation`, `Stability`, `TcrBinding`, `Immunogenicity`, `Processing`, `Foreignness`, `ProteasomeCleavage`, `EndolysosomalCleavage`, `SubstrateCleavage`, `TapTransport`, `ErapTrimming`, `PeptideHalfLife`, `SystemicClearance`, `DistributionVolume`, `SystemicExposure`, `CppClassification`, `CellularUptake`, `TissueConcentration`). On the live multi-predictor human frame, `apply_filter(df, Affinity <= 500)` and `apply_filter(df, parse("affinity <= 500"))` produced bit-identical outputs (`dsl_exact_parity: true`), as did differential mutant-vs-WT filtering with `wt.Affinity.value > Affinity.value` versus `parse("wt.affinity.value > affinity.value")` (`wt_dsl_exact_parity: true`).
- **Predictor complementarity justifies multi-model ensembles:** On the clinically validated *KRAS* G12D / `HLA-C*08:02` epitope `GADGVGKSA` (targeted in adoptive TCR-T therapy), MHCflurry predicts tight binding (108.83 nM, presentation score 0.5347, 33.74× tighter than wild-type `GAGGVGKSA` at 3,672.09 nM), whereas NetMHCpan 4.2c assigns a weaker absolute IC<sub>50</sub> (5,398.34 nM) yet still captures a 5.89× mutant-over-WT gain (vs. 31,771.16 nM WT). Similarly, NY-ESO-1 (`CTAG1B 157`, `SLLMWITQC`, `HLA-A*02:01`) scores 375.32 nM under MHCflurry vs. 4,321.97 nM under NetMHCpan due to its C-terminal cysteine. Combining predictors in Topiary's DSL (e.g., `Affinity["mhcflurry"]` alongside `Presentation["netmhcpan"]`) preserves sensitivity to both regimes without ad-hoc table merges.
- **Cross-species fidelity without allele hacks:** Murine (`H2-K*b`, `H2-D*b`) and canine (`DLA-88*501:01`, `DLA-88*034:01`) panels scored seamlessly through the identical `TopiaryPredictor` code path, identifying canonical OVA `SIINFEKL` (26.80 nM, EL 0.9036 on `H2-K*b`), murine B16 neoepitope `Phip T441N` (`VIHAVNNM`, 470.34 nM on `H2-K*b`), and canine osteosarcoma *TP53* neoepitope `KTYQGNYGF` (129.26 nM, 0.018% rank, EL 0.6579 on `DLA-88*034:01`).

**Table 2. Live multi-predictor, multi-species benchmark panel (Module 1, `NetMHCpan 4.2c` and `MHCflurry 2.5.38`).**

| Species | Epitope | Category | Allele | Peptide (WT) | NetMHCpan IC<sub>50</sub> (nM) | NetMHCpan EL | MHCflurry IC<sub>50</sub> (nM) | MHCflurry Pres | WT/Mut IC<sub>50</sub> Ratio |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| Human | Flu M1 | Viral | `HLA-A*02:01` | `GILGFVFTL` | 10.68 | 0.9225 | 25.84 | 0.8500 | — |
| Human | CMV pp65 | Viral | `HLA-B*07:02` | `TPRVTGGGAM` | 4.74 | 0.9614 | 14.43 | 0.9418 | — |
| Human | HPV16 E7 | Viral | `HLA-C*03:04` | `RAHYNIVTF` | 38.55 | 0.8705 | 35.53 | 0.9658 | — |
| Human | KRAS G12D | Somatic | `HLA-A*11:01` | `VVGADGVGK` (`VVGAGGVGK`) | 426.56 | 0.2588 | 126.93 | 0.7272 | 0.63× |
| Human | KRAS G12D (C08) | Somatic | `HLA-C*08:02` | `GADGVGKSA` (`GAGGVGKSA`) | 5,398.34 | 0.0853 | 108.83 | 0.5347 | 5.89× (33.7× MF) |
| Human | BRAF V600E | Somatic | `HLA-A*03:01` | `KIGDFGLATEK` (`KIGDFGLATVK`) | 133.99 | 0.3082 | 47.31 | 0.2330 | 0.96× |
| Human | ARHGAP5 T437I | Somatic | `HLA-B*08:01` | `EMKEKFKKI` (`EMKEKFKKT`) | 82.47 | 0.8797 | 54.04 | 0.8054 | 10.45× |
| Human | PRAME 435 | CTA | `HLA-A*02:01` | `NLTHVLYPV` | 6.66 | 0.9482 | 13.73 | 0.9301 | — |
| Human | MAGEA4 230 | CTA | `HLA-A*02:01` | `KVLEHVVRV` | 13.34 | 0.9875 | 46.84 | 0.7131 | — |
| Human | CTAG1B 157 | CTA | `HLA-A*02:01` | `SLLMWITQC` | 4,321.97 | 0.2248 | 375.32 | 0.1388 | — |
| Mouse | OVA 257 | Viral/Model | `H2-K*b` | `SIINFEKL` | 26.80 | 0.9036 | — | — | — |
| Mouse | B16 Phip T441N | Somatic | `H2-K*b` | `VIHAVNNM` (`VIHAVTNM`) | 470.34 | 0.2370 | — | — | 0.94× |
| Mouse | B16 Wdr13 S460I | Somatic | `H2-D*b` | `SAPVLDVIV` (`SAPVLDVSV`) | 1,233.88 | 0.5373 | — | — | 0.95× |
| Dog | WLOS TP53 mut1 | Somatic | `DLA-88*501:01` | `NSFEVCVCA` (`NSFEVRVCA`) | 8,572.35 | 0.0017 | — | — | 0.89× |
| Dog | WLOS TP53 mut2 | Somatic | `DLA-88*034:01` | `KTYQGNYGF` (`KTYQGSYGF`) | 129.26 | 0.6579 | — | — | 1.19× |

---

*Results*

## Variant Consequence Modeling, Cis-MNV Collapse & Varcode 14.7 Integration

Somatic variant annotation is a frequent source of false-positive ("ghost") neoantigens and false-negative missed targets. Two failure modes are particularly consequential in solid tumors:

1. **Unphased *cis* multi-nucleotide variants (MNVs):** UV-induced CC>TT dinucleotide substitutions in melanoma and clustered somatic mutations frequently appear as two adjacent single-nucleotide records in standard VCFs. Translating each SNV independently yields two mutant protein sequences—and up to 18 mutant 9-mers—that **do not exist in the patient's tumor**, while omitting the true joint dinucleotide translation.
2. **Noncanonical complete-CDS coding transcripts:** By default, Ensembl transcripts annotated with `nonsense_mediated_decay` (NMD) or immunoglobulin/T-cell receptor biotypes are skipped during variant translation, even when a complete open reading frame can yield presented peptides upon NMD inhibition or stress.

Module 2 evaluated Topiary's integration with `Varcode 14.7.0` on Ensembl 93 (`GRCh38`) across five canonical oncogenic hotspots (*KRAS* G12D, *KRAS* G12V, *BRAF* V600E, *TP53* R175H, *PIK3CA* H1047R), two real COLO829 melanoma *cis* CC>TT dinucleotide loci (*PTBP3* and *KATNA1*), and a synthetic complete-CDS NMD transcript.

![Figure 3](assets/technical-report/figures/fig3_phasing_and_policies.svg)

<p class="figure-caption"><strong>Figure 3. Phased <em>cis</em>-MNV ghost elimination and multi-objective <code>SelectionPolicy</code> ranking shifts (Modules 2 &amp; 3).</strong> <strong>a</strong>, Impact of <code>collapse_cis=True</code> on real COLO829 melanoma dinucleotide variants (<em>PTBP3</em> and <em>KATNA1</em>, GRCh38 Ensembl 93): unphased single-SNV translation emits 18 ghost 9-mers in <em>PTBP3</em> (100% nonexistent) and 9 ghost 9-mers in <em>KATNA1</em>; phased collapse eliminates every ghost peptide while emitting the true joint haplotype sequence (<code>p.P43F</code> and <code>p.P241L</code>). <strong>b</strong>, Rank trajectories of seven benchmark epitopes under three SHA-256-digested <code>SelectionPolicy</code> configurations (<code>affinity-only</code>, <code>presentation-weighted</code>, and <code>multi-modal-clean</code>), showing how incorporating eluted-ligand presentation, foreignness, antigen processing, cysteine penalties, and C-terminal eligibility demotes a high-cysteine weak presenter (<code>CYCWEAKCP</code>) from rank #2 to rank #7 while promoting <code>GILGFVFTL</code> and <code>EMKEKFKKI</code> to ranks #1 and #2.</p>

### Quantitative Highlights (Module 2)

- **100% elimination of ghost single-SNV peptides on COLO829 dinucleotide loci:** When Topiary invokes `varcode` with a `phase_resolver` and `collapse_cis=True` (and suppresses superseded single-variant members even when a joint haplotype resolves to `Unresolved` or `Failure`, failing closed):
  - **COLO829 *PTBP3* (`chr9:112292241 G>A` + `chr9:112292242 G>A`):** Unphased translation produces 2 fragments (`p.P43L`, `p.P43S`) yielding 18 unique mutant 9-mers—every single one of which is a ghost peptide absent from the tumor protein. Phased collapse produces 1 joint fragment (`p.P43F`, 9 unique 9-mers), eliminating **18/18 (100%) ghost 9-mers**.
  - **COLO829 *KATNA1* (`chr6:147463684 G>A` + `chr6:147463685 G>A`):** Unphased translation produces 2 fragments (`p.P241L`, `p.P241S`, 18 unique 9-mers); phased collapse produces 1 fragment (`p.P241L`, 9 unique 9-mers), eliminating **9 ghost 9-mers**.
- **Canonical hotspot translation:** All five GRCh38 hotspots translated cleanly through `fragments_from_variants()` and `predict_from_variants()`, recovering `KRAS G12D` `VVGADGVGK` (426.56 nM on `HLA-A*11:01`), `KRAS G12V` `VVGAVGVGK` (112.33 nM on `HLA-A*11:01`), `BRAF` `p.V640E` (canonical longest GRCh38 isoform), `TP53 R175H`, and `PIK3CA H1047R`.
- **Opt-in Varcode 14.7 noncanonical coding recovery:** Passing `annotate_noncanonical_coding=True` through Topiary's Python API or CLI (`--annotate-noncanonical-coding`) recovered 1 coding fragment (`p.A6V`, 6 predictions) from a complete-CDS NMD transcript that yields 0 fragments / 0 predictions under the default conservative setting. Topiary also forwards `cryptic_splice_policy` (`--cryptic-splice-policy`) for SpliceAI-annotated variants composed with *cis* phasing.

**Table 3. Variant consequence and *cis*-MNV phasing benchmarks (Module 2, `Varcode 14.7.0`, Ensembl 93 GRCh38).**

| Locus / Experiment | Mode | Fragments | Protein Effect(s) | Unique Mutant 9-mers | Ghost 9-mers Eliminated |
|---|---|---:|---|---:|---:|
| COLO829 *PTBP3* CC>TT | Unphased | 2 | `p.P43L`, `p.P43S` | 18 | — |
| COLO829 *PTBP3* CC>TT | Phased (`collapse_cis=True`) | 1 | `p.P43F` | 9 | **18 (100% of unphased)** |
| COLO829 *KATNA1* CC>TT | Unphased | 2 | `p.P241L`, `p.P241S` | 18 | — |
| COLO829 *KATNA1* CC>TT | Phased (`collapse_cis=True`) | 1 | `p.P241L` | 9 | **9 (50% of unphased)** |
| Synthetic NMD complete-CDS | Default (`annotate_noncanonical_coding=False`) | 0 | *(skipped)* | 0 | — |
| Synthetic NMD complete-CDS | Opt-in (`annotate_noncanonical_coding=True`) | 1 | `p.A6V` | 6 predictions | — |

---

*Results*

## Cross-Pipeline Unification, Declarative SelectionPolicy Replay & Typed IO

Real-world neoantigen consortia and clinical trials rarely run a single pipeline in isolation. Module 3 tested Topiary's external readers against real committed fixtures alongside multi-objective `SelectionPolicy` evaluation, policy comparison, and predictor-free round-trip replay.

### Cross-Pipeline Readers Verified

- **pVACseq (`read_pvacseq`):** Normalized both `all_epitopes` (8 rows) and `aggregated` (10 rows) formats into canonical `TopiaryResult` frames via a shared helper so column names, allele forms, and kinds remain strictly consistent across both modes.
- **LENS (`read_lens` + `detect_lens_version`):** Automatically sniffed schema version `v1.9` from header columns and normalized 29 multi-source rows (somatic, CTA, ERV, viral) into canonical `TopiaryResult` rows.
- **Exacto (`read_exacto` + `fragments_from_exacto`):** Parsed 228 prediction rows and 228 typed `ProteinFragment` objects with canonical coordinate and variant metadata.

### Declarative `SelectionPolicy`, SHA-256 Fingerprinting & Bit-Exact Replay

Topiary represents ranking configurations as immutable, serializable `SelectionPolicy` objects carrying a deterministic SHA-256 digest (`policy.sha256`), a filter expression, a scoring expression, optional stratification, and named `SelectionCriterion` eligibility rules. On a combined multi-modal benchmark cohort of seven candidates (spanning viral, somatic, CTA, and a synthetic high-cysteine poor-presenter decoy `CYCWEAKCP` with strong raw affinity 22 nM but poor presentation 0.12 and a C-terminal proline):

- **`affinity-only` (SHA-256 prefix `f764c3715217`):** Ranks by `affinity.value` ascending (`filter_by="affinity <= 500 & n_rna_alt >= 5"`). Places `NLTHVLYPV` #1 and elevates the problematic synthetic decoy **`CYCWEAKCP` to #2** ahead of Influenza M1 (`GILGFVFTL`, #4) and `ARHGAP5 T437I` (`EMKEKFKKI`, #6).
- **`presentation-weighted` (SHA-256 prefix `429122713369`):** Scores `0.6 * presentation.score + 0.4 * affinity.logistic(250, 150)`. Immediately promotes **`GILGFVFTL` to #1** and **`EMKEKFKKI` to #2**, demoting `CYCWEAKCP` to **#7** (last place).
- **`multi-modal-clean` (SHA-256 prefix `5e48110bd902`):** Combines presentation, `peptide_view(foreignness.score)`, `peptide_view(processing.score)`, a `-0.15 * column(cysteine_count)` manufacturability penalty, and an explicit eligibility criterion `SelectionCriterion("no_difficult_cterm", "column(difficult_cterm) == 0", "eligibility")`. Produces a score of `0.7605` for `#1 GILGFVFTL`, `0.7555` for `#2 EMKEKFKKI`, `0.6885` for `#3 RAHYNIVTF`, `0.6500` for `#4 VVGADGVGK`, `0.4075` for `#5 NLTHVLYPV`, `0.2485` for `#6 SLLMWITQC`, and `-0.3250` for `#7 CYCWEAKCP` (also flagged ineligible on C-terminal proline). Comparing `affinity-only` versus `multi-modal-clean` via `compare_policy_evaluations()` detected **16 occurrence-level rank/score changes**.
- **Predictor-free bit-exact replay & structured metadata round-trip:** Every evaluated policy was written to both TSV (`to_tsv`) and CSV (`to_csv`) with typed `#` headers, reloaded from disk (`read_tsv` / `read_csv`), and replayed via `replay_selection_policy()` without calling any predictor. All three policies passed `pd.testing.assert_series_equal(..., check_exact=True)` across both TSV and CSV (`tsv_replay_exact: true`, `csv_replay_exact: true`). Round-tripping through `to_wide().to_long()` preserved structured Python list (`["tier_1", "demo"]`) and dict (`{"cohort": "benchmark", "index": 0}`) annotation columns losslessly (`wide_structured_roundtrip_verified: true`).

---

*Results*

## Offline OncoRef Self-Proteome Indexing, Role Policies & Presentation Tiers

A central conceptual flaw in conventional neoantigen pipelines is treating "self" as a flat binary set of reference human k-mers. Under naive exact-match exclusion, every tumor-associated CTA (e.g., `PRAME`, `MAGEA4`, `CTAG1B`/NY-ESO-1) is deleted because its sequence is encoded in the human genome—even though its normal expression is restricted to immune-privileged germline tissues. Conversely, blindly whitelisting all CTA gene symbols misses shared peptides that also occur in somatic paralogs expressed in vital organs.

Topiary solves this through `SelfProteome.from_oncoref_bundle()`, which consumes **verified, content-addressed offline OncoRef sequence bundles** (SHA-256 verified against the bundle manifest) and preserves the exact `shared_sequence` antigen safety role (`exclude`, `review`, `allow`) on **every** protein occurrence of every indexed k-mer—without silently discarding matches.

![Figure 4](assets/technical-report/figures/fig4_oncoref_self_proteome.svg)

<p class="figure-caption"><strong>Figure 4. Offline OncoRef self-proteome role policies and MS presentation-tier separation (Module 4, 12,107,129 unique human 9-mers).</strong> <strong>a</strong>, In-scope self-match counts across 10 viral, somatic, CTA, and unsafe-self epitopes under three explicit role policies on the full human OncoRef bundle (<code>oncoref 1.65.0</code>): <code>precautionary_default</code> (<code>exclude</code> + <code>review</code> in scope), <code>strict_unsafe_only</code> (<code>exclude</code> only), and <code>central_tolerance_all</code> (<code>exclude</code> + <code>review</code> + <code>allow</code>). Safe CTAs (<code>MAGEA4 230</code>, <code>CTAG1B 157</code>) carry 0 in-scope hits under <code>precautionary_default</code> despite 29 and 3 total genomic occurrences, whereas <code>PRAME 435</code> (<code>NLTHVLYPV</code>) exposes 4 in-scope <code>review</code> occurrences from a paralogous locus (<code>ENSG00000275013</code>) alongside 5 <code>allow</code> occurrences from <em>PRAME</em> (<code>ENSG00000185686</code>). Unsafe normal-tissue epitopes (<em>TTN</em>, <em>ERBB2</em>, <em>ALB</em>) are flagged under all three policies. <strong>b</strong>, Non-destructive attachment of external immunopeptidomics observations via <code>attach_self_evidence()</code> cleanly separates confirmed same-allele MS detections (<em>ERBB2</em>, <em>TTN</em>) from predicted same-allele detections (<em>PRAME</em> paralog) and clean candidates, round-tripping losslessly through TSV.</p>

### Empirical Finding on the Full 12.1M-Peptide Human OncoRef Bundle (Module 4)

Loading the live current human OncoRef sequence bundle (`oncoref_bundle-human-openvax:reference:v1:...`, **12,107,129 unique 9-mers**, 539.39 s cold build from full protein FASTA/JSONL) and querying 10 benchmark epitopes across three explicit role policies revealed a striking, biologically realistic distinction:

1. **Viral (`GILGFVFTL`, `RAHYNIVTF`) and somatic neoantigen (`VVGADGVGK`, `EMKEKFKKI`) epitopes:** 0 genomic origins across all 12.1M human 9-mers under all three policies.
2. **Unsafe normal-tissue epitopes:** Cardiac *TTN* (`ESDPIVAQY`, 12 `exclude` origins, `ENSG00000155657`), *ERBB2* E75 (`KIFGSLAFL`, 21 `exclude` origins, `ENSG00000141736`), and hepatic *ALB* (`LVNEVTEFA`, 48 `exclude` origins, `ENSG00000163631`) are flagged as in-scope `exclude` hits under every policy.
3. **Clean CTAs (`MAGEA4 230`, `CTAG1B 157`):** `KVLEHVVRV` has 29 genomic origins across 2 genes (`ENSG00000147381`, `ENSG00000156009`) and `SLLMWITQC` has 3 origins across 3 genes (`ENSG00000126890`, `ENSG00000184033`, `ENSG00000268651`), all labeled `allow`. Under both `precautionary_default` and `strict_unsafe_only`, both carry **0 in-scope safety hits**, while `central_tolerance_all` still surfaces all 29 and 3 origins for thymic-tolerance modeling.
4. **Real paralog discovery on `PRAME 435` (`NLTHVLYPV`):** The canonical HLA-A\*02:01 PRAME epitope has **9 total human genomic origins across 2 genes**—5 `allow` origins from *PRAME* (`ENSG00000185686`) plus **4 `review` origins from a paralogous locus (`ENSG00000275013`)**. Under `strict_unsafe_only` (`exclude` only), `NLTHVLYPV` has 0 in-scope hits; under `precautionary_default` (`exclude` + `review`), Topiary automatically flags the 4 `review` origins (`self_has_review_match == True`, `self_has_unsafe_match == False`) without silently deleting the candidate!
5. **External MS presentation-tier evidence without owning the database:** Topiary's `ref.match_candidates(..., observations=obs)` and `result.attach_self_evidence(self_ev)` attach external immunopeptidomics evidence (e.g., HLA Ligand Atlas) while strictly separating **confirmed same-allele MS** (`self_has_observed_confirmed_same_allele`: `KIFGSLAFL`, `ESDPIVAQY`) from **predicted/deconvolved same-allele MS** (`self_has_observed_predicted_same_allele`: `NLTHVLYPV`). All attached boolean and count columns round-tripped through TSV and filtered identically via Topiary's string DSL (`tsv_roundtrip_verified: true`).

**Table 4. Role-policy comparison across 10 benchmark 9-mers indexed against the live 12,107,129-peptide human OncoRef bundle (Module 4).**

| Epitope | Category | Peptide | Total Origins (Genes) | Roles Present | In-Scope (`precautionary_default`) | In-Scope (`strict_unsafe_only`) | In-Scope (`central_tolerance_all`) |
|---|---|---|---:|---|---:|---:|---:|
| Flu M1 | Viral | `GILGFVFTL` | 0 (0) | — | 0 | 0 | 0 |
| HPV16 E7 | Viral | `RAHYNIVTF` | 0 (0) | — | 0 | 0 | 0 |
| KRAS G12D | Somatic | `VVGADGVGK` | 0 (0) | — | 0 | 0 | 0 |
| ARHGAP5 T437I | Somatic | `EMKEKFKKI` | 0 (0) | — | 0 | 0 | 0 |
| **PRAME 435** | **CTA** | **`NLTHVLYPV`** | **9 (2)** | **`allow`, `review`** | **4** | **0** | **9** |
| MAGEA4 230 | CTA | `KVLEHVVRV` | 29 (2) | `allow` | 0 | 0 | 29 |
| CTAG1B 157 | CTA | `SLLMWITQC` | 3 (3) | `allow` | 0 | 0 | 3 |
| TTN (cardiac) | Unsafe self | `ESDPIVAQY` | 12 (1) | `exclude` | 12 | 12 | 12 |
| ERBB2 (E75) | Unsafe self | `KIFGSLAFL` | 21 (1) | `exclude` | 21 | 21 | 21 |
| ALB (liver) | Unsafe self | `LVNEVTEFA` | 48 (1) | `exclude` | 48 | 48 | 48 |

---

*Results*

## Context-Aware Caching & Zero-DataFrame Scalar Peptide Properties

Iterative policy tuning and downstream vaccine scoring (e.g., Vaxrank evaluating thousands of candidate long-peptide vaccine windows per patient) place heavy performance demands on two hot paths: (1) replaying MHC predictions across shared or overlapping protein windows without mixing model versions or flanking contexts, and (2) computing biophysical and solid-phase peptide synthesis (SPPS) manufacturability metrics on single candidate strings without pandas DataFrame construction overhead.

![Figure 5](assets/technical-report/figures/fig5_cache_and_scalar_perf.svg)

<p class="figure-caption"><strong>Figure 5. Context-aware <code>CachedPredictor</code> throughput and scalar <code>peptide_properties()</code> speedup (Module 5).</strong> <strong>a</strong>, End-to-end latency for scoring 20 &times; 30-aa protein windows across 2 alleles (1,760 multi-kind prediction rows) using already-warmed live <code>MHCflurry 2.5.38</code> (1.108 s) versus a warm <code>CachedPredictor</code> (0.159 s; <strong>6.98&times; speedup</strong>) with strict provenance, flanking-context, and conflict validation (2 conflicting rows caught). <strong>b</strong>, Per-peptide latency (log scale, &mu;s/peptide) across 1,000 random 8&ndash;25 aa peptides for the 15 manufacturability properties: scalar <code>peptide_properties()</code> (15.32 &mu;s/peptide) achieves a <strong>291.4&times; speedup</strong> over per-peptide single-row <code>add_peptide_properties()</code> (4,463.61 &mu;s/peptide) while matching batched DataFrame throughput (11.10 &mu;s/peptide) and maintaining 100% numerical parity across all 18 properties (9.65 &mu;s/peptide for all 18 scalar properties).</p>

### Quantitative Highlights & Benchmark-Driven Optimization (Module 5)

- **Context-aware `CachedPredictor` speedup and safety invariants:** On 20 distinct 30-aa protein windows scored against `HLA-A*02:01` and `HLA-B*07:02` (1,760 multi-kind rows: affinity, presentation, and antigen processing), warm `CachedPredictor` lookup completed in **0.1587 s** versus **1.1078 s** for already-warmed live MHCflurry inference (**6.98× faster**), while enforcing single-`(prediction_method_name, predictor_version)` identity, N/C-terminal flanking-context agreement, chemical `PeptideInput` identity, and explicit conflict detection (`conflicting_predictions()` caught **2/2** injected discordant rows).
- **Real bug discovered and fixed by this benchmark (`openvax/topiary#679`):** Initial profiling of Module 5 on pandas 3.1.2 revealed that `CachedPredictor._lookup_by_prefix()` was executing `self._df.iloc[row_positions].to_dict("records")` inside the per-`(peptide, allele)` lookup loop, causing Arrow-backed string slicing to take 7.26 s (~10× *slower* than live MHCflurry). Lazily caching the materialized record list (`self._records`) and allele list (`self._alleles_cache`) with automatic invalidation on fallback merges (shipped in `v5.129.1`, PR #680) cut warm lookup time by **45.7×** on MHCflurry scans (7.26 s → 0.159 s) and **135×** on single-kind scans (9.05 s → 0.067 s).
- **291.4× speedup for scalar `peptide_properties()`:** Downstream vaccine designers such as Vaxrank frequently evaluate manufacturability properties one candidate peptide at a time inside inner scoring loops. Topiary's public scalar entry point `peptide_properties(peptide, groups=["manufacturability"])` shares the exact underlying scalar implementations as the DataFrame API `add_peptide_properties()`. Across 1,000 random 8–25 aa peptides:
  - Scalar `peptide_properties()` (15 manufacturability properties): **15.32 ms total (15.32 µs/peptide)**
  - Single-row DataFrame `add_peptide_properties()` (15 properties): **4,463.61 ms total (4,463.61 µs/peptide)** — **291.4× slower**
  - Batched DataFrame `add_peptide_properties()` (1,000 rows, 15 properties): **11.10 ms total (11.10 µs/peptide)**
  - Scalar `peptide_properties()` (all 18 properties including TCR-facing descriptors): **9.65 µs/peptide**
  - 100% exact numerical and boolean parity verified across all 18 properties on 50 peptides (`parity_verified_peptides: 50`).

**Table 5. Performance and correctness summary for `CachedPredictor` and `peptide_properties()` (Module 5).**

| Benchmark | Workload | Latency | Speedup | Invariant Verified |
|---|---|---:|---:|---|
| Live `MHCflurry 2.5.38` (warmed weights) | 20 × 30-aa windows, 2 alleles (1,760 rows) | 1,107.8 ms | 1.00× | Baseline multi-kind output |
| Warm `CachedPredictor` (`v5.129.1`) | Same 20 × 30-aa windows (1,760 rows) | 158.7 ms | **6.98×** | Exact row match + 2/2 conflicts caught |
| Single-row `add_peptide_properties()` | 1,000 × 8–25 aa peptides (15 mfg props) | 4,463.6 ms (4,463.6 µs/pep) | 1.00× | Per-peptide DataFrame baseline |
| Scalar `peptide_properties()` | 1,000 × 8–25 aa peptides (15 mfg props) | 15.32 ms (15.32 µs/pep) | **291.4×** | 100% parity on 50/50 peptides (all 18 props) |
| Batched `add_peptide_properties()` | 1,000 × 8–25 aa peptides (15 mfg props) | 11.10 ms (11.10 µs/pep) | 402.1× | Shared implementation with scalar API |

---

*Related Work*

## Related Work & Landscape Comparison

Computational epitope prioritization tools fall into four overlapping architectural categories: end-to-end sequencing workflows, post-prediction feature annotators, single-purpose pMHC or immunogenicity models, and web analysis portals. Topiary occupies a distinct role as a **composable Python library, typed tabular data model, and declarative policy engine** designed both to orchestrate predictors directly and to unify outputs from external pipelines.

### End-to-End Neoantigen Workflow Orchestrators

- **pVACtools / pVACseq (Hundal et al., 2020):** A widely adopted clinical and translational suite that pairs Ensembl VEP-annotated VCFs with multiple MHC Class I/II predictors (NetMHCpan, MHCflurry, SMM, etc.), proximal phased variant translation via phased VCFs, expression/VAF filtering, and structured tiering (`Pass`, `Relaxed`, `Low`) in `all_epitopes` and `aggregated` TSV formats. pVACtools excels as a turnkey clinical VEP-to-report pipeline for human cohorts, whereas its ranking logic is centered on fixed threshold tiers and human VEP annotations rather than a general multi-species expression DSL, version-locked context-aware prediction caching, or predictor-free cryptographic policy replay. Topiary complements pVACtools directly via `read_pvacseq()`, allowing pVACseq outputs to be ingested, audited against OncoRef, and re-ranked under declarative `SelectionPolicy` rules.
- **LENS (Vensko et al., 2023) and NextNEOpi (Rieder et al., 2022):** Both are Nextflow workflow orchestrators automating raw DNA/RNA sequencing through alignment, HLA typing, variant calling, and epitope prediction. LENS is particularly notable for unifying broad tumor antigen classes beyond somatic SNVs/indels—including CTAs, endogenous retroviruses (ERVs), fusion transcripts, splice variants, and viral antigens—into standardized cohort reports. Topiary does not replace Nextflow read-level orchestration; instead, `read_lens()` (with automatic schema-version sniffing) and `ProteinFragment` provide the downstream Python API for combining LENS, pVACseq, Exacto, and native OpenVax predictions into one typed ranking and safety-auditing pass.
- **MuPeXI (Bjerregaard et al., 2017) and Neopepsee (Kim et al., 2018):** Early integrated tools that pioneered combining mutant-versus-wild-type binding, expression, and self-similarity into a single prioritization score (MuPeXI's heuristic priority score around NetMHCpan; Neopepsee's machine-learning immunogenicity classifier for SNVs). Both couple sequence extraction tightly to a fixed scoring model and single-SNV human workflows, whereas Topiary decouples antigen generation, multi-model inference, safety auditing, and user-defined scoring policies.

### Post-Prediction Feature Annotators and Web Resources

- **NeoFox (Lang et al., 2021):** The closest Python library peer to Topiary's annotation layer. NeoFox takes candidate neoantigens and annotates ~16 literature-derived features—including NetMHCpan/MixMHCpred binding, Differential Agretopicity Index (DAI; Duan et al., 2014), self-dissimilarity, pathogen recognition potential (Łuksza et al., 2017), expression, and clonality—in a clean, standardized schema. Where NeoFox focuses on pre-defined neoantigen feature extraction for somatic human candidates, Topiary generalizes upstream and downstream: it spans arbitrary vertebrate species via `mhcgnomes` (HLA, H2, DLA, Mamu), supports all 19 `mhctools.Kind` prediction modalities with explicit `single_allele` / `haplotype` / `none` MHC-dependence projection, provides fail-closed *cis*-MNV and complete-CDS NMD variant translation via `varcode 14.7`, exposes zero-overhead scalar biophysical/manufacturability properties (`peptide_properties()`), and compiles arbitrary multi-objective ranking formulas into SHA-256-digested `SelectionPolicy` artifacts.
- **antigen.garnish (Richman et al., 2019):** An R package bringing multi-predictor ensemble scoring, dissimilarity-to-self, and IEDB microbial foreignness BLAST scoring into a single R workflow. Topiary provides analogous multi-predictor and foreignness composition (`WEIRDO`) in Python while adding strict predictor-version and flanking-context cache identity (`CachedPredictor`), typed TSV/CSV metadata round-trips, and non-destructive OncoRef role-aware self-proteome indexing.
- **IEDB Analysis Resource (IEDB-AR; Dhanda et al., 2019):** Provides authoritative web and REST interfaces to MHC binding, elution, processing, and immunogenicity predictors (including Calis et al., 2013). IEDB-AR is ideal for interactive queries and web-accessible benchmarking, whereas Topiary targets reproducible local/HPC pipelines operating over patient VCFs, RNA-seq BAMs, offline OncoRef bundles, and version-pinned local caches.

### Underlying Predictor Ecosystem and Cross-Reactivity Literature

Topiary intentionally does not train new neural pMHC models; instead, through `mhctools`, it orchestrates established predictors spanning affinity and eluted-ligand presentation (**NetMHCpan-4.1 / NetMHCIIpan-4.0**, Reynisson et al., 2020; **MHCflurry 2.0**, O'Donnell et al., 2020; **MixMHCpred**, Gfeller et al., 2018; **BigMHC**, Albert et al., 2023), pMHC stability (**NetMHCstabpan**, Rasmussen et al., 2016), TCR-facing immunogenicity (**PRIME**, Schmidt et al., 2021; Calis et al., 2013), and proteasomal cleavage (**pepsickle**, Weeder et al., 2021). As shown in the TESLA benchmark (Wells et al., 2020) and confirmed in Module 1 (`KRAS G12D` / `HLA-C*08:02`; Tran et al., 2016), individual predictors diverge meaningfully on non-canonical motifs, making unified multi-model composition essential.

On the safety side, fatal clinical cross-reactivity of affinity-enhanced MAGE-A3 TCR-T cells against cardiac *TTN* (`ESDPIVAQY`; Linette et al., 2013; Cameron et al., 2013) and brain-expressed *MAGE-A12* (Morgan et al., 2013) demonstrated that neither binary proteome subtraction (which discards `PRAME`, `MAGEA4`, and `CTAG1B`) nor gene-symbol CTA whitelisting (which overlooks shared peptides in somatic paralogs) is sufficient. By indexing verified offline OncoRef bundles with per-occurrence `exclude` / `review` / `allow` roles and attaching external benign-tissue immunopeptidomics tiers (modeled on HLA Ligand Atlas; Marcu et al., 2021) without deleting candidates, Topiary turns self-proteome screening from a destructive filter into an auditable evidence layer.

**Table 6. Architectural comparison of Topiary against related neoantigen pipelines and epitope annotation libraries.**

| Capability | **Topiary** | **pVACtools** [4] | **LENS** [5] | **NeoFox** [14] | **antigen.garnish** [15] | **MuPeXI** [16] | **NextNEOpi** [17] |
|---|---|---|---|---|---|---|---|
| Primary role | Composable Python library, DSL & CLI | Clinical VEP-to-epitope suite | Multi-antigen Nextflow workflow | Neoantigen feature annotator (Python) | Multi-predictor R package | VCF-to-priority-score wrapper | End-to-end Nextflow pipeline |
| Antigen classes | SNV, indel, *cis*-MNV, RNA (Isovar), NMD/splice, CTA, viral, external | SNV, indel, fusion, splice (VEP) | SNV, indel, fusion, splice, CTA, ERV, viral | Pre-extracted neoantigens | VCF variants & peptides | SNV & indel | SNV, indel, fusion |
| Phased *cis*-MNV handling | Fail-closed `collapse_cis=True` (Varcode 14.7) | Proximal variants via phased VCF | Upstream caller-dependent | Pre-translated input | Upstream caller-dependent | Single-variant | Upstream caller-dependent |
| Cross-species MHC (`mhcgnomes`) | Native (HLA, H2, DLA, Mamu, ...) | Human-centered (MHC-I/II) | Human HLA | Human HLA | Human & mouse | Human HLA | Human HLA |
| Multi-modal ranking & replay | 19-kind AST/string DSL, explicit MHC scope, SHA-256 bit-exact replay | Fixed threshold tiers (`Pass`/`Relaxed`) | Workflow outputs + annotations | Fixed ~16 literature features | Composite ensemble + foreignness | Fixed priority score | Workflow summary tables |
| Cross-pipeline ingestion | Native (`pVACseq`, `LENS`, `Exacto`, `Topiary`) | pVACtools outputs only | LENS workflow only | Generic tabular input | Generic / VCF input | VCF only | FASTQ / BAM only |
| Self-proteome safety model | Non-destructive OncoRef roles (`exclude`/`review`/`allow`) + MS tiers | Reference match flag | Reference filtering | Dissimilarity-to-self & foreignness | Dissimilarity & IEDB BLAST | Normal-peptide similarity | Reference filtering |
| Context-aware prediction cache | Version-, flank- & chemistry-locked `CachedPredictor` + conflict checks | No unified cache API | Nextflow task cache | No | No | No | Nextflow task cache |

---

*Discussion*

## Discussion

Topiary's design reflects hard-won lessons from operating neoantigen pipelines in translational oncology and comparative immunology across a decade of evolving predictors and reference annotations:

1. **Non-destructive safety annotation outperforms hard binary filters.** The `PRAME 435` (`NLTHVLYPV`) result on the real 12.1M-9-mer human OncoRef bundle illustrates why binary "subtract human proteome" rules fail in both directions. Binary subtraction eliminates `MAGEA4`, `CTAG1B`, and `PRAME` indiscriminately; binary CTA whitelisting misses the 4 `review` occurrences of `NLTHVLYPV` on paralog `ENSG00000275013`. Preserving every origin, its OncoRef role, and external MS presentation tiers (`confirmed` vs. `predicted`) lets downstream `SelectionPolicy` rules and clinical review boards make auditable, context-specific decisions.
2. **Typed contracts catch silent errors early.** Centralizing MHC-dependence projection (`KIND_MHC_DEPENDENCE`), statedness (`is_stated`), composite cache identity (version + flanks + `PeptideInput` chemistry), and fail-closed *cis*-haplotype collapse eliminates an entire class of silent data-corruption bugs that only surface when comparing pipelines or replaying archived runs.
3. **One canonical API prevents drift.** Recent consolidation (`v5.128.0`–`v5.129.0`) removed duplicate helper surfaces, added scalar `peptide_properties()` sharing the exact scalar kernels of `add_peptide_properties()`, and enforced cross-entry-point equivalence in `tests/test_api_consistency.py` and `tests/test_consumer_workflows.py`.

### Limitations and Ongoing Work

- **Cold index construction time for full-proteome 9-mer indices:** Building an in-memory 12.1M-9-mer `SelfProteome` from a raw human OncoRef bundle took 539.39 s on a single CPU core. Pre-indexed disk-backed or memory-mapped k-mer indices (and multi-length 8–11-mer streaming builds) are a natural next optimization for high-throughput batch runs.
- **Predictions are computational surrogates, not measured immunogenicity:** Binding affinity (`IC50`), eluted-ligand presentation (`EL`), and biophysical heuristics prioritize candidates for experimental validation; they do not directly measure thymic deletion, T-cell repertoire availability, or tumor microenvironment suppression.
- **Third-party predictor licensing and installation:** Topiary orchestrates predictors through `mhctools` without bundling proprietary binaries. DTU Health Tech predictors (`NetMHCpan`, `NetMHCIIpan`, `NetMHCstabpan`) require separate academic or commercial licenses, whereas `MHCflurry` is fully open-source.
- **Species coverage of CTA role catalogs:** While `SelfProteome.from_oncoref_bundle()` reads species metadata dynamically (supporting human, mouse, and canine OncoRef bundles), Ensembl-based `cta_gene_ids()` screening for non-human species depends on the availability of curated tissue-expression atlases in OncoRef.

---

*Methods*

## Methods

### Benchmark Suite Design and Reproducibility

All quantitative measurements and vector SVG figures in this report are generated by a single self-contained script, [`examples/technical-report/run_benchmarks.py`](https://github.com/openvax/topiary/blob/master/examples/technical-report/run_benchmarks.py), which writes structured JSON output to [`examples/technical-report/benchmark_results.json`](https://github.com/openvax/topiary/blob/master/examples/technical-report/benchmark_results.json) and five vector SVG figures to `docs/assets/technical-report/figures/fig{1..5}_*.svg`. An `--offline-smoke` mode exercises all five modules and figure generators using `RandomBindingPredictor` and a compact SHA-256-verified synthetic OncoRef bundle so continuous integration (`tests/test_technical_report_benchmarks.py`) verifies end-to-end reproducibility without external predictor downloads or large proteome bundles.

### Module-by-Module Experimental Setup

- **Module 1 (Multi-predictor & multi-species scoring):** 10 human epitopes (3 viral, 4 somatic with wild-type pairs, 3 CTAs), 3 murine epitopes (OVA + 2 B16 somatic pairs on `H2-K*b` / `H2-D*b`), and 2 canine osteosarcoma *TP53* somatic pairs (`DLA-88*501:01`, `DLA-88*034:01`) were scored with `NetMHCpan 4.2c` (`-BA` + `EL`) and (for human) `MHCflurry 2.5.38`. Exact equivalence between Python AST DSL nodes and string `parse()` expressions was asserted with `DataFrame.equals()` on both standard (`Affinity <= 500`) and differential (`wt.Affinity.value > Affinity.value`) filters.
- **Module 2 (Variant consequences & *cis* phasing):** Genomic coordinates on `GRCh38` (`Ensembl 93`, `pyensembl 2.44.7`) were translated via `varcode 14.7.0` and `TopiaryPredictor.predict_from_variants()` (`padding_around_mutation=10`). COLO829 *PTBP3* (`chr9:112292241 G>A`, `chr9:112292242 G>A`) and *KATNA1* (`chr6:147463684 G>A`, `chr6:147463685 G>A`) dinucleotide pairs were evaluated unphased versus phased (`collapse_cis=True` with an explicit *cis* `phase_resolver`). Noncanonical coding recovery was tested on a synthetic complete-CDS `nonsense_mediated_decay` transcript with `annotate_noncanonical_coding=False` vs. `True`.
- **Module 3 (External readers, `SelectionPolicy` & typed IO):** Committed fixtures in `tests/data/` were read via `read_pvacseq()` (all-epitopes and aggregated), `read_lens()` + `detect_lens_version()`, and `read_exacto()` + `fragments_from_exacto()`. Three `SelectionPolicy` specifications were evaluated on a 7-candidate multi-modal frame via `evaluate_selection_policy()` and `select_policy_representatives()`, compared via `compare_policy_evaluations()`, serialized via `to_tsv()` / `to_csv()`, and replayed predictor-free via `replay_selection_policy()` with `pd.testing.assert_series_equal(..., check_exact=True)`.
- **Module 4 (Offline OncoRef `SelfProteome` & presentation tiers):** The current verified human OncoRef bundle (`oncoref 1.65.0`, 12,107,129 unique 9-mers) was loaded via `SelfProteome.from_oncoref_bundle(peptide_lengths=(9,))`. Ten benchmark 9-mers were queried under `precautionary_default` (`exclude`, `review`), `strict_unsafe_only` (`exclude`), and `central_tolerance_all` (`exclude`, `review`, `allow`). External MS observations spanning `confirmed` and `predicted` allele assignments were attached via `attach_self_evidence()` and verified across TSV round-trip and string DSL filtering.
- **Module 5 (`CachedPredictor` & scalar `peptide_properties()`):** Twenty deterministic random 30-aa protein windows (`np.random.default_rng(42)`) were scored against `HLA-A*02:01` and `HLA-B*07:02` (9-mers, 1,760 rows) using already-warmed `MHCflurry 2.5.38` versus warm `CachedPredictor`. Conflict detection was verified by injecting a discordant score for an existing key and asserting `len(conflicting_predictions(...)) == 2`. Peptide property latency was timed across 1,000 random 8–25 aa peptides comparing `peptide_properties()`, single-row `add_peptide_properties()`, and batched `add_peptide_properties()`, with element-wise parity verified across all 18 properties on 50 peptides.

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

## Supplementary Methods & Detailed Tables

### Supplementary Note 1: SelectionPolicy Formal Specification & Replay Contract

A `SelectionPolicy` object serializes cleanly into a `#` JSON metadata header (`#topiary_policy=...`) embedded directly in TSV and CSV outputs written by `to_tsv()` / `to_csv()`. The header records:

- `name` and canonical `sha256` digest computed over normalized policy fields;
- `filter_by` and `score_by` expressions in canonical string DSL syntax;
- `ascending`, `strata`, and ordered `criteria` (`SelectionCriterion(name, expr, role)` where `role` is `"eligibility"` or `"flag"`);
- `default_methods` and `default_versions` pinned at evaluation time so replay never drifts if a newer predictor is installed later.

When `replay_selection_policy(read_tsv(path))` executes, it reconstructs the `SelectionPolicy` from the embedded header and re-evaluates it on the persisted evidence rows—verifying bit-exact reproduction of every occurrence score, rank, and eligibility decision without instantiating any MHC predictor.

### Supplementary Table S1: Module 3 Multi-Modal `SelectionPolicy` Comparison

| Policy Name | SHA-256 Prefix | Scoring Expression | Rank #1 | Rank #2 | Rank #3 | Rank #7 (Lowest) | TSV & CSV Replay |
|---|---|---|---|---|---|---|---|
| `affinity-only` | `f764c3715217` | `affinity.value` (asc) | `NLTHVLYPV` (13.73) | `CYCWEAKCP` (22.00) | `SLLMWITQC` (25.00) | `VVGADGVGK` (126.93) | Bit-exact |
| `presentation-weighted` | `429122713369` | `0.6 * presentation.score + 0.4 * affinity.logistic(250, 150)` | `GILGFVFTL` (0.8588) | `EMKEKFKKI` (0.8229) | `NLTHVLYPV` (0.8184) | `CYCWEAKCP` (0.3714) | Bit-exact |
| `multi-modal-clean` | `5e48110bd902` | `0.45 * presentation.score + 0.30 * peptide_view(foreignness.score) + 0.25 * peptide_view(processing.score) - 0.15 * column(cysteine_count)` + `no_difficult_cterm` | `GILGFVFTL` (0.7605) | `EMKEKFKKI` (0.7555) | `RAHYNIVTF` (0.6885) | `CYCWEAKCP` (-0.3250, ineligible) | Bit-exact |

### Supplementary Table S2: Module 2 Oncogenic Hotspot Predictions (`GRCh38` Ensembl 93, `NetMHCpan 4.2c`)

| Hotspot Variant | GRCh38 Coordinate | Transcript Effect | Target Allele | Best Mutant Peptide | Best NetMHCpan IC<sub>50</sub> (nM) |
|---|---|---|---|---|---:|
| *KRAS* G12D | `chr12:25245350 C>T` | `p.G12D` | `HLA-A*11:01` | `VVGADGVGK` | 426.56 |
| *KRAS* G12V | `chr12:25245350 C>A` | `p.G12V` | `HLA-A*11:01` | `VVGAVGVGK` | 112.33 |
| *BRAF* V600E | `chr7:140753336 A>T` | `p.V640E` (canonical longest) | `HLA-A*03:01` | `KIGDFGLATEK` | 133.99 |
| *TP53* R175H | `chr17:7675088 C>T` | `p.R175H` | `HLA-A*02:01` | `HMTEVVRHC` | >5,000 |
| *PIK3CA* H1047R | `chr3:179234297 A>G` | `p.H1047R` | `HLA-A*03:01` | `ALHGGWTTK` | >500 |

### Supplementary Table S3: External Pipeline Reader Coverage (Module 3)

| External Pipeline | Topiary Entry Point | Fixture Format | Rows Normalized | Key Features Preserved |
|---|---|---|---:|---|
| pVACseq | `read_pvacseq()` | `all_epitopes` TSV | 8 | Shared helper with aggregated mode; canonical alleles & kinds |
| pVACseq | `read_pvacseq()` | `aggregated` TSV | 10 | Canonical gene/variant/best-epitope fields |
| LENS | `read_lens()` / `detect_lens_version()` | Auto-detected `v1.9` TSV | 29 | Multi-source antigen classes (somatic, CTA, ERV, viral) |
| Exacto | `read_exacto()` / `fragments_from_exacto()` | Exacto TSV | 228 (228 fragments) | Variant & RNA fragment provenance |

### Supplementary Table S4: Self-Presentation Evidence Tiers Attached via `attach_self_evidence()` (Module 4)

| Peptide | Query Allele | OncoRef Roles | Confirmed Same-Allele MS | Predicted Same-Allele MS | `self_has_unsafe_match` | `self_has_review_match` | In-Scope Matches (`precautionary_default`) |
|---|---|---|---|---|---|---|---|
| `GILGFVFTL` | `HLA-A*02:01` | *(none)* | False | False | False | False | 0 |
| `VVGADGVGK` | `HLA-A*11:01` | *(none)* | False | False | False | False | 0 |
| `KVLEHVVRV` | `HLA-A*02:01` | `allow` | False | False | False | False | 0 |
| `NLTHVLYPV` | `HLA-A*02:01` | `allow`, `review` | False | **True** | False | **True** | 4 |
| `KIFGSLAFL` | `HLA-A*02:01` | `exclude` | **True** | False | **True** | False | 21 |
| `ESDPIVAQY` | `HLA-A*01:01` | `exclude` | **True** | False | **True** | False | 12 |

<!-- PART: APPENDICES -->

*Appendix A*

## Complete `mhctools.Kind` DSL Registry & MHC-Dependence Table

Topiary exports 19 canonical `KindAccessor` singletons and maintains a centralized 23-kind default MHC-dependence table (`KIND_MHC_DEPENDENCE`). Predictors may override the default per model via `kind_support()` (for example, `MHCflurry` reports `haplotype` for `pMHC_presentation` when scoring a patient genotype).

| # | Python DSL Accessor | Canonical `Kind` String | String DSL Aliases | Default `mhc_dependence` | Domain |
|---:|---|---|---|---|---|
| 1 | `Affinity` | `pMHC_affinity` | `affinity`, `aff`, `ba`, `ic50` | `single_allele` | Peptide–MHC binding (IC<sub>50</sub> nM) |
| 2 | `Presentation` | `pMHC_presentation` | `presentation`, `el` | `single_allele` / `haplotype` | Eluted-ligand / MS presentation |
| 3 | `Stability` | `pMHC_stability` | `stability` | `single_allele` | pMHC complex half-life / stability |
| 4 | `TcrBinding` | `pMHC_TCR_binding` | `tcr_binding`, `pmhc_tcr_binding` | `single_allele` | TCR–pMHC recognition |
| 5 | `Immunogenicity` | `immunogenicity` | `immunogenicity` | `single_allele` | T-cell immunogenicity score |
| 6 | `Processing` | `antigen_processing` | `processing`, `antigen_processing` | `none` | Combined intracellular processing |
| 7 | `Foreignness` | `foreignness` | `foreignness` | `none` | Pathogen/non-self similarity (WEIRDO) |
| 8 | `ProteasomeCleavage` | `proteasome_cleavage` | `proteasome_cleavage` | `none` | Proteasomal C/N-terminal cleavage |
| 9 | `EndolysosomalCleavage` | `endolysosomal_cleavage` | `endolysosomal_cleavage` | `none` | Cathepsin / endolysosomal cleavage |
| 10 | `SubstrateCleavage` | `substrate_cleavage` | `substrate_cleavage` | `none` | Whole-substrate cleavage observation |
| 11 | `TapTransport` | `tap_transport` | `tap_transport` | `none` | TAP transporter affinity |
| 12 | `ErapTrimming` | `erap_trimming` | `erap_trimming` | `none` | ERAP1/ERAP2 N-terminal trimming |
| 13 | `PeptideHalfLife` | `peptide_half_life` | `peptide_half_life` | `none` | Free peptide half-life (generic) |
| 14 | `SystemicClearance` | `systemic_clearance` | `systemic_clearance` | `none` | In-vivo systemic clearance |
| 15 | `DistributionVolume` | `distribution_volume` | `distribution_volume` | `none` | Pharmacokinetic distribution volume |
| 16 | `SystemicExposure` | `systemic_exposure` | `systemic_exposure` | `none` | In-vivo systemic exposure (AUC) |
| 17 | `CppClassification` | `cpp_classification` | `cpp_classification` | `none` | Cell-penetrating peptide class |
| 18 | `CellularUptake` | `cellular_uptake` | `cellular_uptake` | `none` | Quantitative cellular uptake |
| 19 | `TissueConcentration` | `tissue_concentration` | `tissue_concentration` | `none` | Tissue-specific concentration |
| — | *(via `KIND_MHC_DEPENDENCE`)* | `serum_half_life`, `blood_half_life`, `plasma_half_life`, `systemic_elimination_half_life` | exact string name | `none` | Matrix-specific & systemic PK half-lives |

---

*Appendix B*

## All 18 Biophysical, Manufacturability & TCR-Facing Peptide Properties

Every property is a pure function of the amino acid sequence with zero external dependencies, exposed identically via `peptide_properties(seq)` (scalar dict), `add_peptide_properties(df)` (DataFrame columns), and `topiary.properties.*` DSL singletons.

| # | Property Name | Group(s) | Definition / Chemical Basis |
|---:|---|---|---|
| 1 | `charge` | `core`, `manufacturability`, `immunogenicity` | Net charge at pH 7.4 (`K`,`R` = +1; `H` = +0.1; `D`,`E` = -1) |
| 2 | `hydrophobicity` | `core`, `manufacturability`, `immunogenicity` | Mean Kyte–Doolittle hydropathy index |
| 3 | `aromaticity` | `core`, `manufacturability`, `immunogenicity` | Count of aromatic residues (`F`, `W`, `Y`) |
| 4 | `molecular_weight` | `core`, `manufacturability`, `immunogenicity` | Average molecular weight (Da) minus `(n - 1) * 18.015` Da water loss |
| 5 | `cysteine_count` | `manufacturability` | Count of `C` residues (disulfide / oxidation risk in SPPS) |
| 6 | `instability_index` | `manufacturability` | Guruprasad dipeptide instability index (`> 40` indicates instability) |
| 7 | `max_7mer_hydrophobicity` | `manufacturability` | Maximum mean Kyte–Doolittle hydropathy across any 7-aa sliding window |
| 8 | `cterm_7mer_hydrophobicity` | `manufacturability` | Mean Kyte–Doolittle hydropathy of the C-terminal 7 residues |
| 9 | `difficult_nterm` | `manufacturability` | True if N-terminal residue is `Q`, `E`, or `C` (pyroglutamate / oxidation risk) |
| 10 | `difficult_cterm` | `manufacturability` | True if C-terminal residue is `C` or `P` (`c_terminal_cysteine` or `c_terminal_proline`) |
| 11 | `c_terminal_cysteine` | `manufacturability` | True if peptide ends in `C` (racemization risk on resin) |
| 12 | `c_terminal_proline` | `manufacturability` | True if peptide ends in `P` (diketopiperazine formation risk) |
| 13 | `n_terminal_asparagine` | `manufacturability` | True if peptide starts with `N` (deamidation risk) |
| 14 | `n_terminal_methionine` | `manufacturability` | True if peptide starts with `M` (oxidation risk) |
| 15 | `asp_pro_bonds` | `manufacturability` | Count of acid-labile `DP` dipeptide bonds |
| 16 | `tcr_charge` | `immunogenicity` | Net charge over MHC-I TCR-facing positions (8–11-mers; NaN outside 8–11) |
| 17 | `tcr_aromaticity` | `immunogenicity` | Aromatic residue count over MHC-I TCR-facing positions (Calis et al.) |
| 18 | `tcr_hydrophobicity` | `immunogenicity` | Mean Kyte–Doolittle hydropathy over MHC-I TCR-facing positions |

---

*Appendix C*

## CLI Flag Map & Reproducibility Commands

Topiary's CLI (`topiary`) exposes the full variant-phasing, Varcode 14.7, OncoRef nearest-self, caching, and ranking DSL surface directly from the shell:

| Capability | CLI Flags |
|---|---|
| Variant & genome inputs | `--vcf`, `--maf`, `--variant`, `--genome`, `--rna-gene-expression-path`, `--isovar-results` |
| Phasing & germline context | `--phase-vcf`, `--sample-name`, `--germline-vcf` |
| Varcode 14.7 opt-ins | `--annotate-noncanonical-coding`, `--cryptic-splice-policy` |
| Predictors & caching | `--mhc-predictor`, `--mhc-alleles`, `--mhc-alleles-file`, `--mhc-peptide-lengths`, `--mhc-cache`, `--mhc-cache-format` |
| Filtering & ranking DSL | `--filter-by`, `--sort-by`, `--only-novel-epitopes`, `--default-method` |
| Self-proteome exclusion & annotation | `--exclude-ensembl`, `--exclude-non-cta`, `--exclude-tissues`, `--exclude-fasta`, `--self-proteome-bundle`, `--self-role-policy`, `--attach-self-evidence` |
| Output formats | `--output-csv`, `--output-tsv`, `--output-html` |

### Reproducing Benchmarks, Living Technical Report PDF, and Preprint PDFs

```bash
# 1. Run full live benchmark suite (regenerates benchmark_results.json + 5 vector SVGs)
python examples/technical-report/run_benchmarks.py

# 2. Fast offline smoke test (no external predictors or large proteome downloads required)
python examples/technical-report/run_benchmarks.py --offline-smoke --output-dir /tmp/topiary-smoke

# 3. Build Living Technical Report print PDF (WeasyPrint)
python scripts/build_technical_report.py

# 4. Build frozen bioRxiv-style snapshot preprint PDFs (XeLaTeX + rsvg-convert)
python preprint/build_preprint.py --sync-figures

# 5. Build and validate MkDocs documentation site
mkdocs build --strict
```
