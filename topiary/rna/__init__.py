"""RNA expression loaders for Salmon, Kallisto, RSEM, StringTie GTF, Cufflinks, and TSV/CSV.

Distinct mRNA quantification levels in Topiary's abundance vocabulary:

- ``gene_tpm`` / ``tpm``: bulk gene-level mRNA abundance in linear TPM (see
  :func:`load_gene_expression` and :func:`rollup_transcript_tpm_to_gene`).
- ``transcript_tpm``: single-transcript mRNA abundance in linear TPM.
- ``peptide_tpm``: peptide-level coding-transcript sum
  ``sum_{t: p in ORF(t)} TPM(t)`` across expressed encoding coding isoforms and
  paralogs (excluding retained-intron, NMD, and non-coding biotypes; see
  :func:`topiary.predict_protein_synthesis_rate`).
- ``alt_tpm``: mutant allele-specific mRNA abundance in linear TPM.
"""

from .cufflinks import (
    filter_cufflinks_status,
    load_cufflinks_dataframe,
)
from .expression_loader import (
    detect_format,
    load_expression,
    load_expression_from_spec,
    load_gtf_expression,
    parse_expression_spec,
)
from .gene_expression import (
    GeneExpressionTable,
    classify_expression_unit,
    detect_expression_format,
    load_gene_expression,
    resolve_column,
)
from .gtf import load_transcript_fpkm_dict_from_gtf
from .proxy_expression import (
    HUMAN_TAXON_ID,
    ONCOREF_COHORT_PROXY_SOURCE,
    PATIENT_BULK_RNA_SOURCE,
    BulkGeneExpressionLookup,
    CohortProxyExpressionLookup,
    GeneExpressionLookupEntry,
    attach_expression_to_fragments,
    coerce_gene_expression_lookup,
    load_bulk_gene_expression,
    load_cohort_proxy_expression,
    rollup_transcript_tpm_to_gene,
    validate_human_host_for_cohort_expression,
)

__all__ = [
    "BulkGeneExpressionLookup",
    "CohortProxyExpressionLookup",
    "GeneExpressionLookupEntry",
    "GeneExpressionTable",
    "HUMAN_TAXON_ID",
    "ONCOREF_COHORT_PROXY_SOURCE",
    "PATIENT_BULK_RNA_SOURCE",
    "attach_expression_to_fragments",
    "classify_expression_unit",
    "coerce_gene_expression_lookup",
    "detect_expression_format",
    "detect_format",
    "filter_cufflinks_status",
    "load_bulk_gene_expression",
    "load_cohort_proxy_expression",
    "load_cufflinks_dataframe",
    "load_expression",
    "load_expression_from_spec",
    "load_gene_expression",
    "load_gtf_expression",
    "load_transcript_fpkm_dict_from_gtf",
    "parse_expression_spec",
    "resolve_column",
    "rollup_transcript_tpm_to_gene",
    "validate_human_host_for_cohort_expression",
]
