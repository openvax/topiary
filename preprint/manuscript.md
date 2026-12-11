# Topiary: Predicting, Filtering, and Ranking MHC-Presented Epitopes

A Python library and command-line tool for epitope prediction, multi-predictor ranking, and self-proteome annotation

Alex Rubinsteyn*, Tavi Nathanson, Julia Kodysh, B. Arman Aksoy, Tim O'Donnell, Jeff Hammerbacher

OpenVax; Personalized Immunotherapy Research Lab (PIRL), Lineberger Comprehensive Cancer Center, University of North Carolina at Chapel Hill, Chapel Hill, NC, USA

### Abstract

Selecting candidate T-cell epitopes for cancer vaccines, TCR therapies, and viral immunology requires combining variant translation, peptide-MHC prediction, cross-reactivity checks against the normal proteome, and peptide manufacturability filters. In practice, custom scripts that glue these steps together often break on adjacent cis mutations, mix up per-allele and peptide-level model outputs, delete actionable cancer-testis antigens (CTAs) during naive self-proteome subtraction, or lose track of the exact thresholds used to rank candidates. Here we describe Topiary, an open-source Python library and command-line tool for predicting, filtering, and ranking MHC-presented epitopes across the OpenVax stack. Topiary accepts somatic variants, tumor RNA assemblies, protein sequences, and reports from external pipelines (pVACseq, LENS, Exacto), normalizes MHC alleles across species with `mhcgnomes`, runs one or more predictors through `mhctools`, and returns a single long or wide pandas DataFrame. Filtering and ranking rules are written in a shared Python or string expression syntax covering binding, presentation, stability, processing, cleavage, foreignness, and wild-type contrast, and can be saved alongside predictions so rankings can be re-evaluated later without re-running any predictor. Across human (HLA), mouse (H2), and dog (DLA) benchmarks using NetMHCpan 4.2c, MHCflurry 2.5.38, Varcode 14.7.0, and the 12.1M-9-mer human OncoRef sequence bundle, we show that phased variant collapse removes all single-SNV ghost 9-mers at COLO829 melanoma dinucleotide loci (18/18 in *PTBP3*; 9/9 in *KATNA1*), role-based self-proteome annotation retains safe CTAs (`MAGEA4`, `CTAG1B`) while flagging a 4-occurrence paralog match (`ENSG00000275013`) on `PRAME 435`, cached protein scans run 7.0× faster than live MHCflurry, and scalar peptide property calculation runs in ~10–15 µs per peptide.

### Introduction

Cancer vaccines, engineered T-cell therapies, and infectious-disease studies all rely on prioritizing short peptides presented by major histocompatibility complex (MHC) molecules [1-3]. In the TESLA consortium benchmark [12], immunogenic tumor epitopes were best distinguished by combining MHC binding affinity, complex stability [24], transcript expression, mutant-versus-wild-type binding contrast [20], and similarity to pathogen peptides [21]. At the same time, individual predictors such as NetMHCpan [3], MHCflurry [2], MixMHCpred [25], PRIME [26], BigMHC [27], and proteasomal cleavage models [28] often disagree on individual peptides, so practical workflows combine outputs from several tools.

Several tools address parts of this workflow, including pVACtools [4], LENS [5], NeoFox [14], antigen.garnish [15], MuPeXI [16], NextNEOpi [17], Neopepsee [18], and IEDB-AR [19]. Even with these tools available, four practical problems come up repeatedly when teams move from single-sample prototypes to multi-cohort studies or clinical review:

- **Unphased nearby mutations:** Adjacent cis multi-nucleotide variants (MNVs), such as UV-induced CC>TT substitutions in melanoma, are often emitted as separate VCF records. Translating each SNV on its own misclassifies the protein consequence [13] and produces mutant peptides that do not exist in the tumor.
- **Mixed prediction scopes:** One table often combines per-allele scores (`pMHC_affinity`), genotype-level presentation (`pMHC_presentation`), and allele-independent scores (`antigen_processing`, `foreignness`, cleavage, or peptide half-life). Joining these carelessly either drops allele-free scores or broadcasts missing-allele rows across alleles that were never scored.
- **All-or-nothing self filtering:** Removing every peptide present in the reference human proteome discards clinically targeted cancer-testis antigens (`PRAME`, `MAGEA4`, `CTAG1B`). On the other hand, whitelisting CTA gene names without checking shared peptides can miss paralogs or normal-tissue proteins that cause severe cross-reactivity, as seen in fatal MAGE-A3 TCR trials targeting cardiac *TTN* [7, 22] and brain *MAGE-A12* [23].
- **Reproducibility of rankings:** Thresholds and composite scores written in ad-hoc scripts are difficult to audit or replay once model versions change.

Topiary is the epitope prediction and ranking package in the OpenVax ecosystem. It connects upstream variant, RNA, and reference libraries (`pyensembl`, `varcode`, `isovar`, `mhctools`, `mhcgnomes`, `oncoref`, `weirdo`) to downstream vaccine design in Vaxrank [1]. Below we summarize Topiary's design, evaluate it on a reproducible benchmark suite across human, mouse, and canine epitopes, and compare it with existing tools.

## Results

*Results*

### Overview and multi-species prediction

Topiary organizes epitope analysis into four steps: reading antigen inputs into `ProteinFragment` records, running or replaying MHC predictors, annotating self-proteome matches and peptide properties, and filtering or ranking candidates into a `TopiaryResult` table (Fig. 1). Allele names are parsed with `mhcgnomes` rather than string prefixes, so human (HLA), mouse (H2), dog (DLA), and non-human primate alleles follow the same code path. Every prediction kind carries an explicit MHC scope (`single_allele`, `haplotype`, or `none`) so allele-free scores such as antigen processing or foreignness combine cleanly with per-allele binding scores.

![Figure 1](figures/fig1_workflow.pdf)

*Figure 1. Overview of the Topiary workflow. Variants, tumor RNA assemblies, protein sequences, or external reports (pVACseq, LENS, Exacto) are translated into candidate peptides, scored with MHC predictors, annotated against the reference proteome and with sequence properties, and filtered or ranked into TSV, CSV, or HTML tables.*

To verify multi-predictor scoring, cross-species allele handling, and wild-type contrast, we scored 15 viral, somatic, and CTA epitopes across human (HLA), mouse (H2), and dog (DLA) alleles with NetMHCpan 4.2c and MHCflurry 2.5.38 (Figs. 2 and 3, Table 1). Both predictors agreed on canonical strong binders such as Influenza M1 `GILGFVFTL` (10.68 nM NetMHCpan vs. 25.84 nM MHCflurry on `HLA-A*02:01`), CMV pp65 `TPRVTGGGAM` (4.74 vs. 14.43 nM on `HLA-B*07:02`), and `PRAME 435` `NLTHVLYPV` (6.66 vs. 13.73 nM). They diverged sharply on two clinically relevant non-canonical binders: *KRAS* G12D / `HLA-C*08:02` (`GADGVGKSA`) [6] scored 108.83 nM under MHCflurry (33.7× tighter than wild-type `GAGGVGKSA` at 3,672.09 nM) versus 5,398.34 nM under NetMHCpan (5.89× tighter than wild-type), and NY-ESO-1 (`CTAG1B 157`, `SLLMWITQC`) scored 375.32 nM under MHCflurry versus 4,321.97 nM under NetMHCpan. On `ARHGAP5 T437I` (`EMKEKFKKI`, `HLA-B*08:01`), NetMHCpan predicted a 10.45× mutant-over-wild-type affinity gain (82.47 vs. 861.80 nM). In mouse and dog, the same pipeline scored OVA `SIINFEKL` (26.80 nM on `H2-K*b`), B16 `Phip T441N` (470.34 nM on `H2-K*b`), and canine osteosarcoma *TP53* `KTYQGNYGF` (129.26 nM, 0.018% rank, EL 0.6579 on `DLA-88*034:01`). Filtering with Python expressions (`Affinity <= 500`, `wt.Affinity.value > Affinity.value`) and their string equivalents produced identical tables across all 19 supported prediction kinds.

![Figure 2](figures/fig2_species_affinity.pdf)

*Figure 2. Predicted MHC binding affinity grouped by species and colored by antigen source. NetMHCpan 4.2c IC50 (nM, log scale; 50 nM and 500 nM reference lines) across 15 epitopes in human (HLA), mouse (H2), and dog (DLA), with colors indicating viral/model antigens, somatic mutations, or cancer-testis antigens.*

![Figure 3](figures/fig3_mutant_vs_wt.pdf)

*Figure 3. Paired mutant versus wild-type MHC binding affinity across the eight somatic epitopes. Open circles show wild-type IC50 and filled circles show mutant IC50 (NetMHCpan 4.2c); pairs with at least 1.5x tighter mutant binding (`ARHGAP5 T437I`, 10.45x; `KRAS G12D`/`HLA-C*08:02`, 5.89x) are highlighted in teal.*

**Table 1.** Predicted MHC binding affinity for representative human, mouse, and canine epitopes (NetMHCpan 4.2c and MHCflurry 2.5.38).

| Species | Epitope | Allele | Peptide | NetMHCpan IC50 (nM) | MHCflurry IC50 (nM) | WT/Mut Ratio |
|---|---|---|---|---:|---:|---:|
| Human | Flu M1 (Viral) | `HLA-A*02:01` | `GILGFVFTL` | 10.68 | 25.84 | — |
| Human | CMV pp65 (Viral) | `HLA-B*07:02` | `TPRVTGGGAM` | 4.74 | 14.43 | — |
| Human | KRAS G12D | `HLA-A*11:01` | `VVGADGVGK` | 426.56 | 126.93 | 0.60× |
| Human | KRAS G12D (C08) | `HLA-C*08:02` | `GADGVGKSA` | 5,398.34 | 108.83 | 5.89× (33.7× MF) |
| Human | ARHGAP5 T437I | `HLA-B*08:01` | `EMKEKFKKI` | 82.47 | 54.04 | 10.45× |
| Human | PRAME 435 (CTA) | `HLA-A*02:01` | `NLTHVLYPV` | 6.66 | 13.73 | — |
| Human | CTAG1B 157 (CTA) | `HLA-A*02:01` | `SLLMWITQC` | 4,321.97 | 375.32 | — |
| Mouse | OVA 257 (Model) | `H2-K*b` | `SIINFEKL` | 26.80 | — | — |
| Mouse | B16 Phip T441N | `H2-K*b` | `VIHAVNNM` | 470.34 | — | 0.52× |
| Dog | WLOS TP53 mut2 | `DLA-88*034:01` | `KTYQGNYGF` | 129.26 | — | 0.72× |

*The full 15-epitope table (including BRAF V600E, HPV16 E7, MAGEA4 230, B16 Wdr13 S460I, and WLOS TP53 mut1) is stored in `examples/technical-report/benchmark_results.json`.*

### Phased variants, external reports, and saved ranking rules

To test variant translation, we ran Topiary with Varcode on GRCh38 (Ensembl 93) across five oncogenic hotspots (*KRAS* G12D/G12V, *BRAF* V600E, *TP53* R175H, *PIK3CA* H1047R), two COLO829 melanoma cis CC>TT dinucleotide loci (*PTBP3* and *KATNA1*), and a synthetic complete-CDS nonsense-mediated decay (NMD) transcript (Fig. 4). Without phasing, COLO829 *PTBP3* (`chr9:112292241 G>A` and `chr9:112292242 G>A`) yielded two separate single-SNV proteins (`p.P43L` and `p.P43S`) and 18 mutant 9-mers, none of which exist in the actual tumor sequence. Turning on `collapse_cis=True` produced the single joint effect (`p.P43F`, 9 unique 9-mers), removing all 18 ghost peptides. On COLO829 *KATNA1* (`chr6:147463684 G>A` and `chr6:147463685 G>A`), phasing collapsed two fragments (`p.P241L`, `p.P241S`, 18 9-mers) into one (`p.P241L`, 9 9-mers), removing 9 ghost peptides. When a joint haplotype cannot be resolved, Topiary fails closed rather than falling back to superseded single-variant fragments. For transcripts annotated as NMD with a complete coding sequence, Topiary skips them by default (0 predictions) and recovers coding fragments (`p.A6V`, 6 predictions) when `annotate_noncanonical_coding=True` is set.

![Figure 4](figures/fig4_cis_mnv_phasing.pdf)

*Figure 4. Eliminating ghost peptides by phasing cis dinucleotide variants in COLO829. Unique mutant 9-mers generated at `PTBP3` and `KATNA1` without phasing versus with `collapse_cis=True`, removing 18/18 ghost 9-mers in `PTBP3` and 9/18 in `KATNA1`.*

Topiary also reads tables from external pipelines into the same `TopiaryResult` schema. On committed test fixtures, `read_pvacseq()` normalized both `all_epitopes` (8 rows) and `aggregated` (10 rows) formats, `read_lens()` auto-detected schema `v1.9` (29 rows across somatic, CTA, ERV, and viral sources), and `read_exacto()` imported 228 rows and 228 `ProteinFragment` records.

Ranking configurations can be bundled into a `SelectionPolicy` containing filter rules, a scoring formula, optional eligibility checks, and pinned predictor versions. On a seven-peptide test panel that included a high-cysteine, poorly presented peptide ending in proline (`CYCWEAKCP`, IC50 22 nM, presentation 0.12), ranking by affinity alone placed `CYCWEAKCP` second, ahead of Influenza M1 (`GILGFVFTL`, fourth). Switching to a presentation-weighted score or a combined presentation, foreignness, processing, and synthesis-feasibility policy promoted `GILGFVFTL` (#1) and `EMKEKFKKI` (#2) while dropping `CYCWEAKCP` to last place and marking it ineligible (Fig. 5, Supplementary Table S1). Saving evaluated results to TSV or CSV embeds the policy definition and its SHA-256 digest in file headers; reloading with `replay_selection_policy()` reproduced every score and rank identically without calling any predictor.

![Figure 5](figures/fig5_ranking_policies.pdf)

*Figure 5. Candidate rank changes under three `SelectionPolicy` definitions evaluated on the same prediction table. Incorporating presentation, foreignness, processing, and synthesis checks moves `GILGFVFTL` and `EMKEKFKKI` to the top two ranks while demoting `CYCWEAKCP` to last place and marking it ineligible.*

### Self-proteome annotation

Rather than deleting any peptide that matches a reference human protein, `SelfProteome.from_oncoref_bundle()` indexes a verified offline OncoRef sequence bundle and records every matching protein origin together with its safety role (`exclude`, `review`, or `allow`). We indexed the full human OncoRef bundle (12,107,129 unique 9-mers; 539 s single-core cold build) and queried 10 epitopes under three role scopes: `exclude` only (unsafe normal tissues), `exclude + review` (the precautionary default), and all human proteins (Fig. 6, Table 2).

![Figure 6](figures/fig6_oncoref_self_proteome.pdf)

*Figure 6. Exact 9-mer matches across the 12.1M-peptide human OncoRef bundle under three role scopes. Viral and somatic epitopes have zero matches; unsafe normal-tissue epitopes (*TTN*, *ERBB2*, *ALB*) are flagged under all scopes; safe CTAs (`MAGEA4`, `CTAG1B`) have zero precautionary hits; and `PRAME 435` (`NLTHVLYPV`) surfaces four `review` matches from a paralogous locus (`ENSG00000275013`) alongside five `allow` matches from *PRAME*.*

Viral (`GILGFVFTL`, `RAHYNIVTF`) and somatic (`VVGADGVGK`, `EMKEKFKKI`) epitopes had zero matches. Unsafe normal-tissue epitopes, including cardiac *TTN* (`ESDPIVAQY`, 12 origins) [7], *ERBB2* E75 (`KIFGSLAFL`, 21 origins), and liver *ALB* (`LVNEVTEFA`, 48 origins), were flagged under every scope. Two clean CTAs, `MAGEA4 230` (`KVLEHVVRV`, 29 `allow` origins across 2 genes) and `CTAG1B 157` (`SLLMWITQC`, 3 `allow` origins across 3 genes), had zero precautionary hits while remaining visible when querying the full proteome for central-tolerance analysis.

By contrast, `PRAME 435` (`NLTHVLYPV`) matched 9 origins across 2 genes: 5 `allow` origins in *PRAME* (`ENSG00000185686`) and 4 `review` origins in a paralogous locus (`ENSG00000275013`). Under the precautionary default, Topiary flagged the 4 paralog origins without removing the candidate, illustrating why gene-symbol CTA whitelists alone miss shared paralog peptides. External mass-spectrometry immunopeptidomics observations (modeled on HLA Ligand Atlas [8]) can also be attached via `attach_self_evidence()`, keeping confirmed same-allele detections (`KIFGSLAFL`, `ESDPIVAQY`) separate from predicted same-allele assignments (`NLTHVLYPV`) across TSV export and reload (Supplementary Table S3).

**Table 2.** Exact 9-mer origin counts in the 12,107,129-peptide human OncoRef bundle.

| Epitope | Category | Peptide | Origins (Genes) | Roles | Unsafe only | Precautionary | All human |
|---|---|---|---:|---|---:|---:|---:|
| Flu M1 / KRAS G12D | Viral / Somatic | `GILGFVFTL` / `VVGADGVGK` | 0 (0) | — | 0 | 0 | 0 |
| PRAME 435 | CTA | `NLTHVLYPV` | 9 (2) | `allow`, `review` | 0 | 4 | 9 |
| MAGEA4 230 | CTA | `KVLEHVVRV` | 29 (2) | `allow` | 0 | 0 | 29 |
| CTAG1B 157 | CTA | `SLLMWITQC` | 3 (3) | `allow` | 0 | 0 | 3 |
| TTN (cardiac) | Unsafe self | `ESDPIVAQY` | 12 (1) | `exclude` | 12 | 12 | 12 |
| ERBB2 (E75) | Unsafe self | `KIFGSLAFL` | 21 (1) | `exclude` | 21 | 21 | 21 |
| ALB (liver) | Unsafe self | `LVNEVTEFA` | 48 (1) | `exclude` | 48 | 48 | 48 |

*Unsafe only includes `exclude`; Precautionary includes `exclude` and `review`; All human includes `exclude`, `review`, and `allow`.*

### Prediction caching and peptide properties

Re-running ranking rules or overlapping protein windows should not require re-calling neural MHC predictors, but naive caches easily mix incompatible predictor versions or flanking contexts. Topiary's `CachedPredictor` keys stored predictions on peptide sequence, allele, kind, flanking residues, chemical modifications, and predictor `(name, version)`, and rejects conflicting values for the same key. On 20 random 30-aa protein windows scored across two HLA alleles (1,760 multi-kind rows), `CachedPredictor` returned all rows in 158.7 ms versus 1,107.8 ms for already-warmed live MHCflurry 2.5.38 (7.0× faster), while catching 2/2 injected conflicting rows (Table 3).

Topiary also implements 18 sequence-derived biophysical, synthesis-manufacturability, and TCR-facing descriptors [9-11] with no external dependencies, available as DataFrame columns (`add_peptide_properties()`) or directly on a single string (`peptide_properties()`). Across 1,000 random 8–25 aa peptides (15 manufacturability metrics), `peptide_properties()` ran in 15.3 µs per peptide (9.65 µs across all 18 properties), matching batched DataFrame throughput (11.1 µs/peptide) without DataFrame construction overhead when called inside per-candidate loops such as Vaxrank's vaccine scoring (Table 3). All 18 properties agreed exactly between scalar and DataFrame calls across 50 test peptides.

**Table 3.** Runtime benchmarks for `CachedPredictor` and `peptide_properties()`.

| Benchmark | Workload | Time | Relative Speed | Check |
|---|---|---:|---:|---|
| Live MHCflurry 2.5.38 (warmed) | 20 × 30-aa proteins (1,760 rows) | 1,107.8 ms | 1.0× | Baseline output |
| `CachedPredictor` | 20 × 30-aa proteins (1,760 rows) | 158.7 ms | 7.0× | Exact rows; 2/2 conflicts caught |
| Single-row `add_peptide_properties()` | 1,000 peptides (15 metrics) | 4,463.6 µs/pep | 1.0× | Per-peptide DataFrame baseline |
| Scalar `peptide_properties()` | 1,000 peptides (15 metrics) | 15.3 µs/pep | 291× | Exact match on 50/50 peptides (18 metrics) |
| Batched `add_peptide_properties()` | 1,000 peptides (15 metrics) | 11.1 µs/pep | 402× | Shared scalar kernels |

## Discussion

*Discussion*

Topiary separates epitope analysis into explicit, reusable building blocks: variant and fragment translation, predictor execution and caching, self-proteome annotation, and saved ranking policies. Keeping genomic origins and OncoRef safety roles on every match resolves the trade-off between preserving CTA targets and surfacing paralog or normal-tissue cross-reactivity such as `PRAME 435` / `ENSG00000275013`, cardiac *TTN* [7, 22], or brain *MAGE-A12* [23]. Likewise, fail-closed cis-MNV collapse prevents nonexistent single-SNV peptides from entering candidate lists, and embedding policy definitions in TSV/CSV headers makes saved rankings easy to audit and reproduce.

### Related tools

Existing tools focus on different parts of the neoantigen stack (Table 4). Nextflow pipelines such as LENS [5] and NextNEOpi [17] automate raw sequencing through HLA typing, variant calling, and multi-antigen discovery (including ERVs, fusions, and viral antigens in LENS). pVACtools [4] provides a mature VEP-based clinical workflow with proximal phased variants and fixed pass/relaxed tiers, while IEDB-AR [19] offers web and REST access to reference predictors. For post-prediction annotation, NeoFox [14] computes ~16 literature features (binding, DAI [20], self-dissimilarity, pathogen recognition potential [21]) in Python, antigen.garnish [15] combines multiple predictors with IEDB foreignness in R, and MuPeXI [16] and Neopepsee [18] pair variant extraction with fixed priority or machine-learning scores.

Topiary complements these tools rather than replacing upstream Nextflow pipelines or individual pMHC models [2, 3, 24-28]. Its focus is a Python library and CLI that (i) imports pVACseq, LENS, and Exacto reports alongside native OpenVax runs into one DataFrame schema, (ii) supports human, mouse, and canine MHC alleles natively via `mhcgnomes`, (iii) lets users write and replay arbitrary ranking rules over 19 prediction kinds with explicit MHC-dependence tracking, (iv) handles phased cis-MNVs and opt-in noncanonical coding via Varcode, and (v) annotates OncoRef self-proteome roles and external MS presentation tiers without discarding candidates.

**Table 4.** Comparison of Topiary with related epitope prediction and annotation tools.

| Tool | Primary Scope | Ranking & Replay | External Inputs | Self-Proteome Handling | Species & Cache |
|---|---|---|---|---|---|
| **Topiary** | Python library & CLI | Python/string expressions (19 kinds); saved policy replay | Native (`pVACseq`, `LENS`, `Exacto`) | OncoRef roles (`exclude`/`review`/`allow`) + MS tiers | HLA, H2, DLA; version- & flank-checked cache |
| **pVACtools** [4] | Clinical VEP-to-epitope suite | Fixed tiers (`Pass`/`Relaxed`) | pVACtools tables | Reference match flag | Human-focused; no cache API |
| **LENS** [5] | Multi-antigen Nextflow pipeline | Workflow tables | LENS workflow | Reference filtering | Human HLA; Nextflow cache |
| **NeoFox** [14] | Python feature annotator | ~16 fixed features | Tabular neoantigens | Self-dissimilarity & foreignness | Human HLA; no cache API |
| **antigen.garnish** [15] | Multi-predictor R package | Ensemble + foreignness | VCF / peptide tables | Dissimilarity & IEDB BLAST | Human & mouse; no cache API |
| **MuPeXI** [16] | VCF-to-priority wrapper | Fixed NetMHCpan priority score | VCF only | Normal-peptide similarity | Human HLA; no cache API |

*See `docs/technical-report.md` for an extended comparison including NextNEOpi [17], Neopepsee [18], and IEDB-AR [19].*

### Limitations

Building an in-memory 9-mer index over all 12.1M human OncoRef peptides currently takes ~9 minutes on one CPU core; a pre-built disk-backed index would make repeated runs much faster. MHC binding and presentation scores remain computational surrogates rather than direct measurements of T-cell recognition. Finally, Topiary calls predictors through `mhctools` and does not bundle third-party binaries; DTU Health Tech tools such as NetMHCpan require a separate license, whereas MHCflurry is open-source.

## Methods

*Methods*

### Software versions

Topiary (`v5.129.5`) runs on Python 3.11+ with `pandas 3.x` under the Apache-2.0 license (`https://github.com/openvax/topiary`). Live benchmarks used `mhctools 4.15.1`, `mhcgnomes 3.103.6`, `mhcflurry 2.5.38`, `NetMHCpan 4.2c`, `varcode 14.7.0`, `pyensembl 2.44.7` (GRCh38 Ensembl 93), `isovar 1.107.9`, `oncoref 1.65.0`, `weirdo 2.9.5`, `pandas 3.1.2`, and `numpy 2.5.5`.

### Reproducibility

All benchmarks and figures are generated by `examples/technical-report/run_benchmarks.py` and recorded in `examples/technical-report/benchmark_results.json`. Continuous integration runs the script in `--offline-smoke` mode (`tests/test_technical_report_benchmarks.py`) with `RandomBindingPredictor` and a compact verified synthetic OncoRef bundle. Complete parameter tables, CLI flags, and the full registries of 19 prediction kinds and 18 peptide properties are maintained in `docs/technical-report.md`.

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
9. Guruprasad, K., Reddy, B. V. B., & Pandit, M. W. (1990). Correlation between stability of a protein and its dipeptide composition: a novel approach for predicting in vivo stability of a protein from its primary sequence. *Protein Engineering*, 4(2), 155-161.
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

### Supplementary Note S1: Saving and replaying ranking policies

A `SelectionPolicy` records its name, `filter_by` and `score_by` expressions, sort direction, optional strata, `SelectionCriterion` rules (`eligibility` or `flag`), and pinned predictor versions. Writing an evaluated `TopiaryResult` with `to_tsv()` or `to_csv()` embeds the normalized policy JSON and its SHA-256 digest in `#` header lines. Calling `replay_selection_policy()` reconstructs the policy from disk and re-evaluates scores, ranks, and eligibility without instantiating any predictor (exact match verified on both TSV and CSV in Module 3).

### Supplementary Note S2: MHC-dependence resolution

Topiary resolves MHC dependence (`single_allele`, `haplotype`, or `none`) through `mhc_dependence()` using four sources in order: (1) per-model `kind_support()` metadata, (2) a genotype `allele_set` column in the table, (3) the 23-kind `KIND_MHC_DEPENDENCE` table, and (4) row inspection only for unknown third-party kinds. Missing alleles on allele-scoped kinds trigger a warning rather than broadcasting values across unrelated alleles.

**Table S1.** Three `SelectionPolicy` definitions compared on the same 7-peptide table.

| Policy | Top Peptide (Score) | Lowest Peptide (Score) | TSV & CSV Replay |
|---|---|---|---|
| `affinity-only` | `NLTHVLYPV` (13.73 nM) | `VVGADGVGK` (126.93 nM) | Exact |
| `presentation-weighted` | `GILGFVFTL` (0.8588) | `CYCWEAKCP` (0.3714) | Exact |
| `multi-modal-clean` | `GILGFVFTL` (0.7605) | `CYCWEAKCP` (-0.3250, ineligible) | Exact |

*Under `affinity-only`, `CYCWEAKCP` ranks second (22.00 nM); under both presentation-aware policies it drops to seventh and is flagged ineligible on its C-terminal proline.*

**Table S2.** Variant phasing, NMD coding, and external pipeline reader checks.

| Check / Reader | Input | Fragments / Rows | Outcome |
|---|---|---:|---|
| COLO829 *PTBP3* CC>TT | Unphased vs. `collapse_cis=True` | 2 -> 1 fragment | 18 -> 9 unique 9-mers; 18/18 ghosts removed (`p.P43F`) |
| COLO829 *KATNA1* CC>TT | Unphased vs. `collapse_cis=True` | 2 -> 1 fragment | 18 -> 9 unique 9-mers; 9/18 ghosts removed (`p.P241L`) |
| NMD complete-CDS | `annotate_noncanonical_coding` False vs. True | 0 -> 1 fragment | 0 -> 6 predictions (`p.A6V`) |
| `read_pvacseq()` | `all_epitopes` / `aggregated` fixtures | 8 / 10 rows | Normalized via shared helper |
| `read_lens()` | Auto-detected `v1.9` fixture | 29 rows | Somatic, CTA, ERV, and viral rows preserved |
| `read_exacto()` | Exacto TSV fixture | 228 rows (228 frags) | `ProteinFragment` provenance preserved |

**Table S3.** Attached self-proteome and MS presentation flags (`attach_self_evidence()`).

| Peptide | Allele | OncoRef Roles | Confirmed Same-Allele MS | Predicted Same-Allele MS | Precautionary Matches |
|---|---|---|---|---|---:|
| `GILGFVFTL` | `HLA-A*02:01` | — | False | False | 0 |
| `VVGADGVGK` | `HLA-A*11:01` | — | False | False | 0 |
| `KVLEHVVRV` | `HLA-A*02:01` | `allow` | False | False | 0 |
| `NLTHVLYPV` | `HLA-A*02:01` | `allow`, `review` | False | True | 4 |
| `KIFGSLAFL` | `HLA-A*02:01` | `exclude` | True | False | 21 |
| `ESDPIVAQY` | `HLA-A*01:01` | `exclude` | True | False | 12 |

*All boolean and count columns round-tripped through TSV and filtered identically with string expressions.*
