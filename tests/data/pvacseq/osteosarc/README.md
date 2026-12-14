# Offline osteosarc pVACseq regression corpus

Original, byte-preserved rows from all **21** final pVACseq reports published
under the public osteosarc dataset's `neoantigen_prediction/pvactools/` prefix.
The full archive was acquired and SHA256-verified on 2026-09-16. `manifest.json`
records original URLs, full-file digests and row counts, fixture digests,
one-based source data-row indexes, and individual row digests.

The full reports contain 131,209 rows across overlapping views. This subset
contains **454 rows** and all **20 genomic alleles represented in those reports**,
not every variant on osteosarc.com. All aggregate rows and the seven header-only
filtered reports are retained. All-epitopes selection keeps the aggregate's
exact best candidate, every genomic allele, HLA allele and variant type, and
examples of missing/present/zero metrics. No source value is synthesized.

GTF3C5 `chr9:133057893 GGAGGAGGAGGAA>G` and RNF213 `chr17:80327830 ATAC>A`
are present. GLIS3 `chr9:3856149 CTGATGTGG>C` and KTN1 `chr14:55627965 G>GTT`
are absent. Rearrangements and larger structural-deletion leads require
separate RNA reconstruction audits, not inference from these predictions.

## CI checks

- Identity, RNA/DNA evidence, expression, MT/WT affinity and rank, individual
  MHCflurry/NetMHCpan/NetMHCIIpan measurements, and native presentation,
  processing and immunogenicity values.
- Original-to-import and import-to-save/reload legs, including null masks,
  empty tables, metadata and mhcgnomes allele normalization. Numeric values use
  `rtol=atol=1e-12`: semantic preservation, not decimal-format identity.
- Aggregate versus all-epitopes agreement on each selected candidate, including
  all repeated April 25 NAV2 rows under distinct input indexes.
- A composed workflow where model choice and filtering threshold actually
  change selected peptide/allele groups, unchanged by save/reload.

Tests are offline and run no predictors or RNA reference downloads. They do
not establish predictor accuracy or candidate suitability. Unrecorded predictor
releases stay missing rather than being labeled as current.

## Why historical RNA annotations are missing and filtered reports are empty

The retained April 27 **variant input** (63 rows, also pinned here) already has
literal `NA` for `trna_depth`, `trna_vaf`, `gene_expression` and
`transcript_expression`. All 131,209 rows across the 21 original final reports
share that absence. This is not a Topiary import loss, and does not mean RNA
sequencing is unavailable.

The run's retained `log/inputs.yml` names pVACtools **5.3.0** and a VCF ending in
`.vep.and.expression.vcf.gz`. That release's
[converter](https://github.com/griffithlab/pVACtools/blob/v5.3.0/pvactools/lib/input_file_converter.py)
reads sample FORMAT tags `RDP` and `RAF` (or `RAD`/`RDP`) for RNA coverage/VAF,
and `GX`/`TX` matching gene/transcript identifiers for expression. It does not
calculate these from BAMs. The [official input instructions](https://pvactools.readthedocs.io/en/stable/pvacseq/input_file_prep.html)
describe upstream annotation.

The dataset's own
[`neoantigen_prediction/pvactools/README.md`](https://sid-sijbrandij-osteosarc-dataset.s3.us-west-2.amazonaws.com/neoantigen_prediction/pvactools/README.md)
(published 2026-12-01, audited 2026-10-16 against the 2026-10-01 bucket listing)
resolves the provenance of these archived runs:

- **Input VCFs are unarchived**: Both the April 2025 `.vep.and.expression.vcf.gz`
  and the phased proximal-variants VCF resided in an unarchived EC2 home directory
  and are not in the public bucket (along with operator, curation criteria, and
  VEP/Ensembl release metadata). Because `exclude_NAs` was `false`, no row was
  filtered or ranked on RNA evidence.
- **Why every `*.filtered.tsv` is header-only**: The April 2025 runs kept
  pVACseq's default coverage filter (`tumor DNA VAF >= 0.25`). In this ~16%-purity
  T2 sample (PURPLE estimate), all 20 represented variants have tumor DNA VAFs
  between `0.049` and `0.174`, so the DNA VAF cutoff removed every row (`ZNF674`
  `L182F` also fails normal VAF `0.037 > 0.02`).
- **Superseded by 2026 runs**: `osteosarc.com` variant pages now use separate
  2026 pVACtools **7.1.4** runs (`/variants/predictions/<date>/`, default snapshot
  `2026-10-12`) with complete Class I and Class II allele sets. New T1/T2 RNA
  evidence remains sample-specific (attached via the separate RNA overlay) and is
  never backfilled into these historical 2025 fixture bytes.

## Regeneration

With the complete verified archive available, from the repository root:

```sh
python tests/data/pvacseq/osteosarc/regenerate.py /path/to/osteosarc-pvacseq-2026-09-16
```

The script verifies source hashes and extracts original bytes. It neither
imports Topiary nor uses its output to manufacture expected values.
