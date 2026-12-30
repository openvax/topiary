# Command-line interface

The `topiary` command reads an antigen source, runs MHC predictors, filters
and ranks predictions, and writes a table. For prediction, specify a model
or a [cache](cached.md) and any alleles the model requires. You can also
[audit variants](#audit-variant-outcomes) and export protein fragments
without scoring peptides.

Run `topiary list-predictors` to see names and aliases offline, including
`mouse-class1-processing`. Choose models with `--predictor` and pass
`--alleles` or `--alleles-file` and optional `--peptide-lengths`. The older
`--mhc-alleles`, `--mhc-alleles-file` and `--mhc-peptide-lengths` spellings
remain available. Replace `--mhc-epitope-lengths` with `--peptide-lengths`.
`predict-proteome` also accepts `--peptide-lengths` alongside `--lengths`.

```bash
topiary \
  --fasta proteins.fasta \
  --predictor netmhcpan \
  --alleles 'HLA-A*02:01,HLA-B*07:02' \
  --ic50-cutoff 500 \
  --output results.csv
```

Discovery subcommands print reference information without loading heavy ML or
genomic libraries:

```bash
topiary list-predictors       # grouped list of every supported --predictor name
topiary list-columns          # default output columns (same as --print-columns)
topiary predict-proteome -h   # whole-proteome multi-model sweep CLI
topiary proteome-report -h    # scientific PDF + 300-DPI PNG diagnostic report CLI
```

## Predictors and alleles

Name one or more predictors with `--predictor` (or `--predictor`) and alleles with
`--alleles`:

```bash
--predictor netmhcpan mhcflurry --alleles 'HLA-A*02:01,HLA-B*07:02'
```

Run `topiary list-predictors` to list every available predictor grouped by biological role.

All predictors come from [mhctools](https://github.com/openvax/mhctools), which
also handles their installation and licensing. Quote allele lists: `*` is a
glob character, and shells that do not pass unmatched patterns through (zsh,
and bash under `failglob`) reject the command before topiary sees it.

| CLI name | Predicts |
|----------|----------|
| `netmhcpan` | affinity + presentation (auto-detects installed version) |
| `netmhcpan4` / `netmhcpan41` / `netmhcpan42` | specific NetMHCpan 4.x versions |
| `netmhcpan4-ba` / `netmhcpan4-el` | single-mode (binding affinity or eluted ligand) |
| `mhcflurry` | affinity + presentation + processing |
| `mixmhcpred` | presentation |
| `netmhciipan` / `netmhciipan4` / `netmhciipan43` | MHC class II |
| `bigmhc` / `bigmhc-el` / `bigmhc-im` | presentation / immunogenicity |
| `netmhcstabpan` | pMHC stability |
| `pepsickle` / `netchop` | proteasomal cleavage |
| `netmhcpan-iedb` / `netmhccons-iedb` / `smm-iedb` | local compatibility wrappers; require NetMHCpan 4.1 BA, NetMHCcons or SMM, respectively |
| `random` | random predictions (for testing) |

The historical `*-iedb` names run installed tools locally and have no HTTP
fallback. See [MHCTools' compatibility-wrapper requirements](https://openvax.github.io/mhctools/predictors/binding/#compatibility-names-for-the-old-iedb-predictors).

Alternatively, use `--alleles-file alleles.txt` with one allele per line.

Peptide lengths for sliding-window scans come from the predictor.
[MHCflurry](https://github.com/openvax/mhcflurry) scans 8 through 12 residues
by default. Use `--peptide-lengths 8-12` to request that range explicitly
or `--peptide-lengths 8-11` to exclude 12-mers. Choose lengths supported
by the selected models.

## Input modes

### Peptides scored as given

```bash
topiary \
  --peptide-csv peptides.csv \
  --predictor netmhcpan \
  --alleles 'HLA-A*02:01' \
  --output-csv results.csv
```

The CSV needs a `peptide` column and may have a `name` column. No sliding
window is applied.

### Proteins scanned with a sliding window

```bash
topiary \
  --fasta proteins.fasta \
  --predictor netmhcpan \
  --alleles 'HLA-A*02:01,HLA-B*07:02' \
  --output-csv results.csv
```

`--sequence-csv proteins.csv` accepts a `sequence` column and an optional
`name` column, with the same sliding-window behavior as `--fasta`.

Restrict the scan to parts of each sequence with `--regions NAME:START-END`
(0-indexed, half-open):

```bash
--regions spike:319-541 nucleocapsid:0-50
```

### Somatic variants

```bash
topiary \
  --vcf somatic.vcf \
  --predictor netmhcpan \
  --alleles 'HLA-A*02:01,HLA-B*07:02' \
  --filter-by "ba <= 500 | el.rank <= 2" \
  --sort-by "0.6 * affinity.descending_cdf(500, 200) + 0.4 * presentation.score" \
  --only-novel-epitopes \
  --output-csv epitopes.csv
```

`--maf`, `--variant` and `--json-variants` take the same pipeline from other
variant formats. [RNA expression](expression.md) can annotate and filter these
rows. The longest requested peptide sets the candidate span. A 15-mer scan
retains 14 residues on each side of a substitution, including when you use
`--output-fragments`. Topiary also retains any extra flanks required by the
model. These residues supply context without adding background candidates.
Use `--padding-around-mutation N` to fix the total padding on each side.
A value that fits the peptides but cuts off model context can change scores.
Use `--only-novel-epitopes` to keep only windows overlapping a known target.

### A protein change with no genomic coordinate

Hotspots are usually named at the protein level. `--protein-change GENE CHANGE`
takes one directly, picks a protein-coding transcript whose residue at that
position matches the reference amino acid, and tiles peptides over it:

```bash
topiary \
  --protein-change EGFR T790M \
  --genome grch37 \
  --predictor netmhcpan \
  --alleles 'HLA-A*02:01' \
  --output-csv hotspot.csv
```

The `variant` column is empty for these rows: no genomic position was named, so
none is invented. Read-level DNA/RNA and variant-expression evidence therefore
cannot attach to them. Gene- and transcript-expression evidence can attach
because the selected transcript supplies those identities.

Protein changes can be named beside `--vcf`, `--maf`, `--variant` or
`--json-variants` in one run. The output column `mutation_input` is
`genomic_variant` for coordinate-bearing rows and `protein_change` for direct
changes. This column is available to `--filter-by` and `--sort-by`, so a filter
requiring variant-only evidence can state what should happen to protein changes:

```bash
--variant-expression isovar.tsv \
--filter-by "mutation_input == 'protein_change' | variant_num_alt_reads >= 3"
```

Every configured mutation shares one effect-selection, prediction, filter and
sort pass. Distinct `--protein-change` flags remain independent inputs; they are
not treated as transcript alternatives merely because all lack a genomic
variant ([#421](https://github.com/openvax/topiary/issues/421)). Exact duplicate
fragments still follow the pipeline's normal deduplication.

Where several transcripts carry the named reference residue, topiary picks
between them with `representative_transcript`, the same rule the gene sources
use: complete protein-coding translations first, then standard amino-acid
sequences, then length, with transcript-ID tie breaking. A change can therefore
land on a different transcript as the annotation release changes; pass
`--ensembl-release` to pin it. The chosen transcript is named in the
`transcript_id` and `transcript_name` columns.

### Genes, transcripts and proteome-scale sources

```bash
topiary --gene-names BRAF TP53 EGFR --predictor netmhcpan --alleles 'HLA-A*02:01'
topiary --gene-ids ENSG00000157764 --predictor netmhcpan --alleles 'HLA-A*02:01'
topiary --transcript-ids ENST00000288602 --predictor netmhcpan --alleles 'HLA-A*02:01'
topiary --ensembl-proteome --predictor netmhcpan --alleles 'HLA-A*02:01'
topiary --cta --predictor netmhcpan --alleles 'HLA-A*02:01'  # cancer-testis antigens
```

`--cta` uses the [OncoRef](https://github.com/pirl-unc/oncoref) antigen catalog
(`group="CTA"` by default). Narrow or switch the candidate antigen set for
`--cta`, `--exclude-non-cta`, or `--nearest-self-ensembl` with OncoRef's
filtering options:

```bash
topiary --cta --cta-group CTA-G --cta-sex female --cta-ectopic-only \
  --predictor netmhcpan --alleles 'HLA-A*02:01'
```

Available antigen filter flags are `--cta-group` (`CTA`, `CA`, `RA`, `CA|RA`,
sex-restricted sets like `CTA-M`/`CTA-F`, and origin codes like `CTA-G`,
`CTA-Dev`, `CTA-Pl`, `CTA-O`, or composites such as `CTA-G+Dev`),
`--cta-origin`, `--cta-exclude-origin`, `--cta-sex` (`male` or `female`),
`--cta-ectopic-only`, `--cta-replicated-only`, and `--cta-mode` (`all`,
`loose`, `standard`, or `strict`). The same sources and full OncoRef filter set
are available in Python through `topiary.sources` (see the
[API Reference](api.md#which-genes-count-as-cancer-testis-antigens)).

### Source species, reference backgrounds and MHC

`--species` selects the antigen sequence source. Human is the default for direct
inputs; a non-human built-in source requires `--ensembl-release`. Species names
and aliases follow PyEnsembl (`mouse` and `Mus musculus` select the same species).
`--alleles` is independent: using mouse proteins with a human HLA allele is
valid, including HLA-transgenic models ([Pascolo et al., PMID 9182675](https://pubmed.ncbi.nlm.nih.gov/9182675/)).

```bash
# Mouse proteins presented by mouse MHC
topiary --gene-names Trp53 --species mouse --ensembl-release 102 \
  --predictor netmhcpan --alleles 'H2-Kb'

# The same source with human HLA, for an HLA-transgenic model
topiary --gene-names Trp53 --species mouse --ensembl-release 102 \
  --predictor netmhcpan --alleles 'HLA-A*02:01'

# Human antigens with an explicitly selected mouse comparison background
topiary --gene-names TP53 --species human \
  --exclude-ensembl --exclude-species mouse --exclude-ensembl-release 102 \
  --predictor netmhcpan --alleles 'HLA-A*02:01'
```

Built-in exclusions normally inherit the source species and release. For variant
inputs, this comes from the annotations actually loaded, including references in
MAF and JSON files. `--genome` still chooses variant coordinates; it is rejected
for direct sequence inputs, where `--species` / `--ensembl-release` select the
source. For protein changes, either form can select the annotation. If source
species/release flags accompany an annotated input, they must agree with it.

`--exclude-species` starts an independent reference context; its release is
`--exclude-ensembl-release`, never a number borrowed from another species.
Explicit human references may use the current human default; non-human references
require a release. `--exclude-ensembl-release` alone keeps the inferred source
species and overrides its background release. Mixed-species annotations,
multiple annotation releases and custom annotations without a numbered Ensembl
release require an explicit background when using built-in exclusions. They
remain usable without that ambiguous built-in comparison.

FASTA/CSV inputs carry no inferred species metadata: choose `--species` and a
release explicitly when they should determine a non-human built-in background.
Additional `--exclude-fasta` files can supply other backgrounds; all their
sequences are retained even if different files reuse a header. Combining them
excludes matches to the union. Run separate comparisons if you need separate
human and mouse results. Exclusions are sequence matching, not a simulation of
host antigen processing or transplant immunity.

`--cta` (in the **antigen-source** context) and `--exclude-non-cta` (in the
**background** context) use packaged [OncoRef](https://github.com/pirl-unc/oncoref)
CTA catalogs and support human, dog, and mouse (non-human species require an
explicit `--ensembl-release` or `--exclude-ensembl-release`). `--exclude-tissues`
remains human-only in the **background** context. Requesting CTA membership for
an unsupported species or applying the human tissue-expression table to a
non-human species gives an error.

Before 5.112, built-in exclusions defaulted to human even for mouse variants.
They now follow the actual input annotation. To request a different reference
deliberately, use the exclusion-specific options instead of changing source flags.

A gene usually has several Ensembl translations. All gene-derived inputs use
`representative_transcript`: complete protein-coding translations first, then
standard amino-acid sequences, then length, with transcript-ID tie breaking.
`--protein-change` applies that same ranking to the transcripts carrying its
reference residue.

By default, Topiary skips protein scan inputs containing `X` (case-insensitive),
including all their clean windows, and warns with a count and example source
names. Other proteins continue normally; if every input is excluded, the command
succeeds with an empty prediction table. This shared policy covers CTA, gene,
tissue, FASTA, transcript, proteome and variant/fragment scans. An excluded WT
baseline leaves WT prediction values missing without removing the candidate.
It acts on the actual scan input, after region or variant-fragment extraction.

Use `--protein-x-policy windows` (Python: `protein_x_policy="windows"`) to
process the usable parts of these proteins. Only windows whose peptide and
required model flanks contain no `X` are scored. Names and offsets still refer
to the original protein. An internal `X` never becomes a new terminus, and
regions on either side are never concatenated. For example, a 9-residue window
in `XASIINFEKLGGG` can start at offset 3 or 4 with a model requiring two residues
of context on each side; shorter flanks are allowed only at the true boundary.
Models without flanking inputs can use more windows.

The model or cache must declare its required context. Unknown limits cause the
X-containing inputs to be skipped with a warning; clean proteins continue.
Stored predictions retain their original context and values. Missing retained
cache windows still raise unless `--cache-miss-report` requests partial results;
see [cached predictions](cached.md).

`--protein-x-policy allow` explicitly passes original proteins unchanged to a
model that supports X, retaining strict producer errors. Use `windows` for the
X-free override. Other residues, exact peptide/peptide-occurrence inputs and
reference exclusion sets retain their existing validation and semantics.

## Target ORFs, hybrid expression, and external reports

Topiary can build, export, and score unified `ProteinFragment` targets across RNA-backed
Isovar outputs, DNA-only variants/ncORFs, bulk/cohort expression, and external epitope
reports (LENS, pVACseq, Exacto, Topiary TSV):

```bash
# Score precomputed Isovar candidates (variant, ncorf, sv, fusion, viral, antigen_isoform; repeatable)
topiary \
  --input-isovar candidates.rna_candidates.json.gz \
  --isovar-kinds variant sv viral \
  --sample-name PT01 \
  --output-fragments targets.tsv \
  --predictor netmhcpan --alleles 'HLA-A*02:01' \
  --output-csv predictions.csv

# Reconstruct RNA-backed ORFs from somatic + SV VCFs + tumor RNA BAM/CRAM + RNA fusions
# (for offline/detached CRAMs, also pass --cram-reference /path/to/genome.fa)
topiary \
  --vcf somatic.vcf --vcf sv.vcf --bam tumor.rna.cram --cram-reference GRCh38.fa \
  --fusions arriba_fusions.tsv --min-fusion-reads 3 \
  --min-flank-aa 14 --reference-fallback rna_alt \
  --nc-orf-catalog ncorfs.tsv.gz \
  --predictor netmhcpan --alleles 'HLA-A*02:01' \
  --peptide-lengths 8,9,10,11,12 \
  --output-csv rna_predictions.csv

# Score standalone RNA fusions (Arriba, STAR-Fusion, generic/pVACfuse/INTEGRATE, or Isovar JSON; repeatable)
topiary \
  --fusions star-fusion.coding_effect.tsv \
  --output-fragments fusions.tsv \
  --predictor netmhcpan --alleles 'HLA-A*02:01' \
  --output-csv fusion_predictions.csv

# DNA-only variants or CTAs with patient bulk TPM and human OncoRef cohort surrogate fallback
# (pass --all-isoforms to score every distinct coding isoform window per variant)
topiary \
  --vcf somatic.vcf \
  --all-isoforms \
  --gene-expression salmon.quant.sf \
  --cancer-type SKCM \
  --filter-by "gene_expression >= 1.0" \
  --predictor netmhcpan --alleles 'HLA-A*02:01' \
  --output-csv hybrid_predictions.csv
```

Patient bulk tables passed to `--gene-expression` stamp `gene_expression_provenance`
as `"measured"` in unified fragment modes; human cohort medians from `--cancer-type` fill
only genes still missing expression and stamp `"approximated"` so downstream filters can
separate patient RNA from cohort priors.

External reports cohabit with `ProteinFragment` via repeatable `--external-input`
(format is auto-detected from headers across `lens`, `pvacseq`, `exacto`, and `topiary` TSV):

```bash
# Keep carried historical scores in normalized long form (no --predictor needed)
topiary --external-input report.tsv --output-fragments fragments.tsv --output-csv carried.csv

# Augment carried scores with an additional predictor, or rescore reported occurrences freshly
topiary \
  --external-input report.tsv \
  --external-policy augment \
  --predictor mhcflurry --alleles 'HLA-A*02:01' \
  --output-csv augmented.csv
```

Passing `--output-fragments PATH` without `--predictor` runs fragment construction and
writes the TSV cleanly without invoking an MHC predictor.

## Audit variant outcomes

```bash
topiary --vcf tumor.vcf --bam tumor.bam \
  --output-variants variants.tsv.gz --output-fragments products.tsv \
  --output-variant-exons exons.tsv.gz
```

The [variant report](sv-interest.md) includes inputs with no product.
If Isovar cannot identify a target for RNA reconstruction, the structural
call has `rna_status=no_reconstruction_target`. See the
[migration note for older reports](sv-interest.md#update-filters-for-topiary-6260).
Omit `--bam` for DNA translation. Omit `--output-variant-exons` to skip
detailed transcript annotation. These outputs can accompany MHC scoring.

## Variant context and nearest-self annotation

For VCF variant inputs, Topiary forwards cis phasing, patient germline baselines,
and Varcode 14.7+ annotator options directly from the CLI:

```bash
# Cis-phased somatic VCF against a patient germline baseline
topiary \
  --predictor netmhcpan --alleles 'HLA-A*02:01' \
  --vcf somatic.phased.vcf --phase-sample TUMOR \
  --germline-vcf germline.vcf \
  --output-csv phased_predictions.csv

# Enable complete-CDS noncanonical coding annotation and SpliceAI cryptic splicing
topiary \
  --predictor netmhcpan --alleles 'HLA-A*02:01' \
  --vcf somatic.spliceai.vcf \
  --annotate-noncanonical-coding \
  --cryptic-splice --cryptic-splice-min-delta 0.2
```

If two calls come from independent VCFs, matching sample names and phase-set
numbers alone cannot establish whether the edits occur on the same
chromosome copy. To supply that evidence, use `--phase-vcf` with a jointly
phased VCF containing both calls and select the tumor with `--phase-sample`.
This applies to translation and matched-normal sequence comparison.

Repeat `--germline-vcf` to combine normal DNA calls.
[Varcode](https://github.com/openvax/varcode) loads calls within 10,000 bases
of each somatic span and breakend mate by default. Use `--germline-window-bp 0`
for the spans alone or `--germline-window-bp all` for the entire normal VCF,
including distant alleles on long transcripts.

`--germline-overlap keep` retains exact shared alleles in the patient baseline.
`drop` removes those alleles from the normal with a warning and `error` stops
the run. Another ALT at the same position is distinct. These settings apply
to both reference translation and RNA assembly.

### Compare alternate DNA sequences

```bash
topiary --vcf tumor.vcf --germline-vcf normal.vcf \
  --genome-fasta reference.fa \
  --output-variants variants.tsv.gz
```

Whenever both `--germline-vcf` and `--output-variants` are provided on a
genomic variant run, Topiary automatically compares tumor calls against local
matched-normal DNA and includes `normal_dna_status` and `normal_dna` in the
report (even if no tumor alleles pass the input filters, in which case the file
contains only the header). Check the exit status before using a report. If
comparison or exon annotation fails, Topiary exits with status 1 and leaves any
previous variant and exon tables in place.

For eligible tumor alleles, Topiary reads nearby calls from the original normal
VCF, including structural alleles and calls excluded from the translation
baseline by `--germline-overlap drop`. Varcode may warn that it skipped
symbolic alleles while loading the translation baseline. The separate
comparison includes them. The `error` policy still stops on exact overlap. Use the same assembly for the calls and reference FASTA.
The FASTA is optional when [Varcode](https://github.com/openvax/varcode)
can recover the full comparison interval from the loaded reference.

For example, a caller can place a deletion of one A at either end of
the run in `CAAAAG`. Both resulting sequences are `CAAAG`. A comparison
can therefore be `equivalent` with `exact_overlap` false. See
[Tan et al. on variant representation](https://pmc.ncbi.nlm.nih.gov/articles/PMC4481842/).

| `normal_dna_status` | Meaning |
|---|---|
| `equivalent` | At least one comparison produced identical local DNA. |
| `different` | All tested pairs produced different sequences. |
| `unresolved` | Evidence such as phase, placement or reference sequence was insufficient to decide. |
| `unassessed` | No eligible comparison, ambiguous control sample or search limit reached. |

The `normal_dna` JSON cell holds original normal calls and comparisons.
Each `normal_indices` array refers to the zero-based positions in its
`calls` array. Compare a single normal sample at a time. With sample
genotypes, only called alternate alleles participate. A sites-only VCF
supports allele comparison without establishing a genotype. Use
`--phase-sample` to identify cis tumor edits. If a possible compound match
depends on unknown phase, the report records `unresolved` with reason
`phase_unknown`. Multiple edits are combined only with evidence that they
occur on the same copy, following the
[VCF genotype and phase-set conventions](https://samtools.github.io/hts-specs/VCFv4.5.pdf).

Repeated VCF records keep their caller IDs and read depths. Different
depths (`DP`) in two normal files leave a shared genotype intact.
Conflicting genotypes for the same sample and allele across those files
stop the comparison.

A comparison can list `normal_indices=[0, 1, 2]` even if it takes only two edits to
produce the sequence. If records 0 and 1 report the same edit on the
same chromosome copy, Topiary applies that edit once. A record assigned
to the opposite copy stays out of that comparison. On the tumor side,
each record gets its own report row. An explicit `--phase-vcf` remains
the source of tumor phase evidence.

The search includes up to 100 flanking bases on either side, subject to
a narrower `--germline-window-bp`. It limits each nomination to 64 local
candidates per side, 64 comparisons and 10,000 bases per reference interval
or inserted sequence. A shifted equivalent outside that scope may be
missed. No comparison establishes somatic origin, normal expression
or absence from the normal. Topiary keeps the tumor calls and RNA support
unchanged.

### Inspect competing translation initiation sites

Add `--translation-initiation` to score competing translation initiation sites
(TIS) on each predicted transcript or observed RNA path using Noderer 2014 +
Kozak + scanning-flux competition. The [initiation fields](api.md#compare-competing-starts)
are available for filtering and ranking. Protein selection stays the same.

```bash
topiary --vcf tumor.vcf --genome GRCh38 --translation-initiation \
  --output-variants variants.tsv.gz --output-fragments fragments.tsv.gz
```

The variant report includes paths without a protein. Fragment tables
preserve the supporting paths. For peptide output, use `--output-provenance
paths.json` to save details once per fragment or `--include-provenance`
to include them on every row.

For optional experimental [TITER](https://doi.org/10.1093/bioinformatics/btx247)
context scores alongside Noderer/Kozak, install `topiary[titer]` and pass
`--translation-initiation titer`. Topiary loads verified weights once per run
from `ORFDATA_TITER_WEIGHTS_DIR` or the local ORFdata cache without downloading
them.

### Compare transcript products

Add `--compare-transcript-products` to compare predicted cDNA and protein
sequences separately. A synonymous change can alter cDNA while leaving the
protein unchanged. A predicted exon skip can also match a different
annotated isoform of the gene.

```bash
topiary --vcf tumor.vcf --genome GRCh37 \
  --compare-transcript-products --output-variants variants.tsv.gz
```

The `transcript_products` JSON list preserves each [Varcode](https://github.com/openvax/varcode)
transcript-model hypothesis, including its phase assignment. Topiary
compares it with the gene's annotated isoforms and its own paired baseline.
The baseline can include patient variants when you pass `--germline-vcf`.
The `source` field distinguishes a reference effect, a reference fallback
and Isovar's DNA prediction. For the last case, `rna_outcome_index`
identifies the corresponding entry in `rna_outcomes`, starting at zero.
The analysis can add runtime and leaves fragment selection unchanged.

With `--germline-vcf`, each hypothesis also has a `patient` comparison
against the patient's modeled copies of the same transcript. It uses
original calls even when `--germline-overlap drop` excludes them from the
translation baseline. A single genotyped VCF with one selected sample is
required for these copies. Multiple files leave `patient.status` set to
`unassessed` with a reason. Local DNA comparison still accepts multiple files.

The default germline window gives sparse coverage. Use
`--germline-window-bp all` only when the full file can be treated as complete.
Sparse coverage or a match limited to some phase assignments gives
`unresolved`. The `normal_indices` still identify exact matches within
the listed copies. Check `ambiguity_reasons` for the limitation.

The [peptide records](api.md#compare-transcript-products) use the predictor's
scan lengths. For a standalone report, set `--peptide-lengths 8,9,10`
to override the default 8 through 12. Each comparison has its own
`normals` list and peptide matches. These records describe sequences
independently of MHC binding.

Check `cdna.status` and `protein.status` independently. A complete match
is `equivalent`. A complete comparison without a match is `different`.
An incomplete prediction or normal panel can leave the answer
`unresolved`. A record with `status=unassessed` gives a reason, such as
`no_transcript`. An empty list means no DNA effect was available for
comparison. Passing `--germline-vcf` with `--output-variants` also runs
local genomic sequence comparison automatically. Neither analysis measures RNA expression.

DNA catalog runs also include [ORF outcomes](api.md#inspect-predicted-initiation)
in `orf_outcomes`, including silent changes and unavailable predictions.

### Report matched-normal RNA

Supply an indexed normal RNA BAM or CRAM alongside the tumor alignment.
The normal DNA VCF and the normal RNA library are independent inputs.

```bash
topiary --vcf somatic.vcf --germline-vcf normal.vcf \
  --bam tumor.bam --normal-bam normal.cram --normal-cram-reference GRCh38.fa \
  --predictor mhcflurry --alleles 'HLA-A*02:01' \
  --output-fragments fragments.tsv --output-csv predictions.tsv.gz
```

`--cram-reference` decodes the tumor input. `--normal-cram-reference` decodes
the control. [Isovar](https://github.com/openvax/isovar) measures control reads
at each supported locus separately. The control adds [five fields](api.md#matched-normal-rna)
without filtering tumor candidates or adding to tumor support.

For non-destructive nearest-self comparison (attaching `self_nearest_*` columns
instead of dropping matching rows as `--exclude-*` does):

```bash
# Annotate nearest-self against the verified oncoref bundle and score self peptides
topiary \
  --predictor netmhcpan --alleles 'HLA-A*02:01' \
  --vcf somatic.vcf \
  --nearest-self-oncoref --predict-self-nearest \
  --filter-by "self_nearest_edit_distance >= 1" \
  --output-csv nearest_self.csv
```

Alternative nearest-self sources are `--nearest-self-fasta FASTA [FASTA ...]`
and `--nearest-self-ensembl`.

## Filtering and ranking

`--filter-by` and `--sort-by` take [ranking DSL](ranking.md) strings:

```bash
# Keep a peptide if affinity or presentation passes
topiary \
  --fasta proteins.fasta \
  --predictor netmhcpan \
  --alleles 'HLA-A*02:01' \
  --filter-by "ba <= 500 | el.rank <= 2" \
  --output-csv results.csv

# Rank by a composite score from two models
topiary \
  --fasta antigens.fasta \
  --predictor netmhcpan mhcflurry \
  --alleles 'HLA-A*02:01' \
  --filter-by "ba <= 500" \
  --sort-by "mean(netmhcpan:affinity.logistic(350, 150), mhcflurry:affinity.logistic(350, 150))" \
  --output-csv results.csv
```

`--ic50-cutoff`, `--percentile-cutoff` and `--presentation-cutoff` are shorthand
for the common single-threshold filters. Multiple cutoffs combine with OR by
default (`--filter-logic any`): `--ic50-cutoff 500 --percentile-cutoff 2` keeps
a prediction passing either cutoff. Add `--filter-logic all` to require every
cutoff. An explicit `--filter-by` expression replaces the cutoff shorthands;
its own Boolean operators determine the filter.

For variant runs, `--predict-wt` scores
each wildtype peptide too, which is what `wt.*` reads:

```bash
--predict-wt --sort-by "affinity.score - wt.affinity.score"
```

### Exclusion filtering

Remove peptides found in reference proteomes, for tumor-specific or
pathogen-specific selection:

```bash
--exclude-ensembl                    # source annotation's Ensembl proteome
--exclude-non-cta                    # non-CTA proteins (requires oncoref)
--exclude-tissues heart_muscle lung  # genes expressed in these tissues
--exclude-fasta reference.fasta      # custom reference sequences
--exclude-mode substring             # "substring" (default) or "exact"
```

## Output

With no output path, the CLI prints a compact preview of the first 20 prediction
rows after filtering and ranking, and reports how many rows were omitted.
`--subset-output-columns` and `--rename-output-column` also apply to this
preview. The summary on stderr counts prediction rows, unique peptide sequences,
and named alleles in those rows; several prediction kinds can give one peptide
several rows. Empty input and empty results are reported explicitly.

An output path saves all rows that pass the filters and suppresses the preview.
`--output-csv` infers tabs for `.tsv` and `.tsv.gz`, and commas for `.csv`
and `.csv.gz`. The `.gz` suffix enables gzip compression. An explicit
`--output-csv-sep` overrides the delimiter.

For a large scan, pass all sequences in one FASTA file. With
[MHCflurry](https://github.com/openvax/mhcflurry) and its models installed,
the following command batches the scan and writes a compressed table of
candidates that pass the affinity filter.

```bash
topiary --fasta proteins.fasta --predictor mhcflurry \
  --alleles 'HLA-A*01:01' 'HLA-B*40:02' \
  --peptide-lengths 8-12 --ic50-cutoff 500 \
  --output-csv epitopes.tsv.gz
```

Use `--percentile-cutoff` for an affinity percentile threshold. These filters
apply before export and retain the other prediction kinds for passing
candidates. Use `--subset-output-columns` to reduce the table width,
`--rename-output-column` to rename columns, or `--output-html` for an HTML table.

`--output -` (or `--output-csv -`) sends every result row to stdout for a shell
pipeline; progress messages, `topiary list-columns` / `--print-columns` and the
summary then go to stderr (`--output-sep` / `--output-csv-sep` overrides the
delimiter):

```bash
topiary --peptide-csv peptides.csv --predictor netmhcpan42 \
  --alleles 'HLA-A*02:01' --output - > results.csv
```

### Columns

Every prediction has `source_sequence_name`, `peptide`, `peptide_offset`,
`peptide_length`, `allele`, `kind`, `score`, `value`, `affinity`,
`percentile_rank` and `prediction_method_name`.

Fragment-based predictions — `predict_from_fragments` and the variant-based
methods, which build fragments internally — add `fragment_id`, `source_type`,
`overlaps_target`, `wt_peptide`, `wt_peptide_length`, and any fragment-level
annotations flattened to columns. With `--predict-wt` or
`TopiaryPredictor(predict_wt=True)` they also add `wt_value`, `wt_score`,
`wt_affinity` and `wt_percentile_rank`.

Variant predictions add `variant`, `gene`, `gene_id`, `transcript_id`,
`transcript_name`, `effect`, `effect_type`, `contains_mutant_residues`,
`mutation_start_in_peptide` and `mutation_end_in_peptide`.

Expression data adds columns named `{prefix}_{column}`, such as `gene_tpm` — see
[RNA expression](expression.md#column-naming).

Units follow the row's `kind`, which output files do not restate: `value` and
`affinity` are nM for `pMHC_affinity`; `value` and `score` are 0–1 for
`pMHC_presentation` and `antigen_processing`; `percentile_rank` is a percentage.

### Saved files

Saved CSV/TSV and HTML files hold one row per prediction, with no index column,
so `pandas.read_csv(path)` and topiary's own `read_csv` / `read_tsv` read them
back as written. (Through 5.81.0 the row number was saved under the header `#`,
which readers that treat `#` as a comment — including topiary's — took for a
metadata line.)

Floats are written to six significant digits: a predictor reporting `6.296` had
been saved as `6.296000000000002`. The digits past the sixth come from binary
floating point, not from the model. Values keep their decimal point, so a
reloaded measurement column is still a float.

Row order is the ranking when `--sort-by` is given. Otherwise it follows each
source sequence's windows in position order (`peptide_offset` ascending), with
source sequences in the order they first appear; a peptide list keeps its input
order. With `--sort-by`, an `output_row` column numbers the rows from 1 so the
order survives re-sorting in a spreadsheet. It is a row position in this file,
not a per-candidate rank — see `rank_candidates` and `candidate_rank` for that.

HTML output is a complete page, and a missing value is an empty cell whatever
its type.

### Exit status

| Status | Meaning |
|---|---|
| 0 | Success |
| 1 | Something topiary found after reading the command: a missing or unreadable input, an allele a predictor rejects, a broken dependency installation, a predictor that isn't set up, an output that can't be written. One `topiary: error:` line on stderr. |
| 2 | The command line is malformed: an unknown flag, a bad value, required flags missing or in conflict. The error follows the usage text. |
| 3 | Partial result under `--cache-miss-report` (see [cached predictions](cached.md)). |

Output paths, `--predictor-path` and the inputs are checked before any
predictor is loaded, so these fail in the first second rather than after the
run.

## Options supplied by the underlying tools

Topiary also accepts options from
[Varcode](https://openvax.github.io/varcode/) and
[MHCTools](https://openvax.github.io/mhctools/):

- `--genome-fasta PATH` supplies the reference genome FASTA for variant inputs.
- `--include-filtered` includes VCF records marked as filtered.
- `--download-reference-genome-data` permits downloading missing reference data.
- `--predictor-models-path PATH` selects the predictor model directory.
- `--mixmhcpred-python PATH` selects the Python interpreter for MixMHCpred.

Run `topiary --help` for defaults and the complete list of accepted options,
and `topiary --version` to print the installed version.

## Tab completion

`topiary` supports shell tab completion through `argcomplete`. Enable it once
for every OpenVax command-line tool:

```bash
activate-global-python-argcomplete
```

Or register only `topiary` in your shell profile (`~/.bashrc`, `~/.zshrc`, etc.):

```bash
eval "$(register-python-argcomplete topiary)"
```

On interactive color terminals, `topiary --help` styles headings and option
flags using a single cyan hue and respects `NO_COLOR` and `TERM=dumb`.

## Installation details

`pip install topiary` requires Python 3.11 or newer and brings in Osteosarc and
its read-extraction dependency, which supply shared source data and indexed
regional read extraction; see [shared Osteosarc data](https://github.com/openvax/topiary/blob/master/tests/data/osteosarc_audits/osteosarc-shared-data.md)
in `tests/data/osteosarc_audits/`.
Importing topiary does not acquire any data.

MHC predictors are installed separately and called through
[mhctools](https://github.com/openvax/mhctools): MHCflurry with
`pip install mhcflurry && mhcflurry-downloads fetch`, NetMHCpan and the other
DTU tools under a license from [DTU Health Tech](https://services.healthtech.dtu.dk/).

Variant annotation, gene lookups and `SelfProteome` need a local Ensembl
annotation database. Topiary uses PyEnsembl's default GRCh38 release,
which is Ensembl 115 in PyEnsembl 2.32.3:

```bash
pyensembl install --release 115 --species human
```

Installing some other release does not change that default — select it
explicitly with `--ensembl-release` or the API's `release=` argument. GRCh37
inputs need release 75.

The normal install includes cancer-testis and tumor antigen catalogs through
[OncoRef](https://github.com/pirl-unc/oncoref) (`--cta`, `--exclude-non-cta`,
`--nearest-self-ensembl`), tissue-expression exclusions through PirlyGenes
(`--exclude-tissues`), RNA assembly through Isovar, and WEIRDO foreignness.
No Topiary installation extras are needed. See the
[consumer guide](consumer-guide.md#fragments) for the Isovar version rules.
Reference genomes, model assets and licensed executables remain explicit
inputs; installing Topiary does not download them.

## Whole-proteome multi-model sweeps (`topiary predict-proteome`)

For full-proteome or pre-extracted somatic multi-model pMHC, antigen
processing, translation efficiency, and RNA expression archives (with
`runplz` cloud execution or local `mhctools.hardware` auto-detection), use the
`topiary predict-proteome` subcommand:

```bash
topiary predict-proteome \
  --species human --ensembl-release 115 \
  --allele-panels broad-human \
  --model-preset proteome-open \
  --extra-variants patient_somatic.vcf \
  --transcript-tpm salmon_quant.sf \
  --backend auto \
  --dry-run \
  --output-dir ./human_e115_archive
```

Run `topiary predict-proteome --help`, `topiary predict-proteome --list-allele-panels`,
or see the [Whole-Proteome Pipeline guide](proteome.md) for curated MHC panels,
Class I/II length ranges, additive somatic overlays, multi-model adaptive
per-allele screening, ZSTD per-allele Parquet storage, and out-of-core
materialization.
