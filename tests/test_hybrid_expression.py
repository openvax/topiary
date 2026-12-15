"""Tests for hybrid bulk patient RNA and OncoRef cohort surrogate expression (#706)."""

import gzip

import pytest
from mhctools import RandomBindingPredictor

import topiary
from topiary import (
    APPROXIMATED,
    MEASURED,
    ONCOREF_COHORT_PROXY_SOURCE,
    PATIENT_BULK_RNA_SOURCE,
    BulkGeneExpressionLookup,
    CohortProxyExpressionLookup,
    Column,
    ProteinFragment,
    TopiaryPredictor,
    apply_filter,
    apply_sort,
    attach_expression_to_fragments,
    cta_fragments,
    load_bulk_gene_expression,
    load_cohort_proxy_expression,
    load_gene_expression,
    parse,
    read_fragments,
    rollup_transcript_tpm_to_gene,
    write_fragments,
)
from topiary.sources import cta_sequences


def test_load_cohort_proxy_expression_resolves_real_oncoref_melanoma():
    lookup = load_cohort_proxy_expression("melanoma")
    assert isinstance(lookup, CohortProxyExpressionLookup)
    assert lookup.cancer_code == "SKCM"
    assert lookup.provenance == APPROXIMATED
    assert lookup.source == ONCOREF_COHORT_PROXY_SOURCE
    assert lookup.n_reference_samples and lookup.n_reference_samples > 0
    assert "OncoRef" in lookup.source_label

    # Look up real melanoma-expressed genes by versioned Ensembl ID and symbol.
    braf_by_id = lookup.lookup(gene_id="ENSG00000157764.14")
    assert braf_by_id is not None
    assert braf_by_id.tpm > 0.0
    assert braf_by_id.provenance == APPROXIMATED
    assert braf_by_id.source == ONCOREF_COHORT_PROXY_SOURCE
    assert braf_by_id.cancer_code == "SKCM"
    assert braf_by_id.matched_by == "ensembl_gene_id"
    assert braf_by_id.n_samples == lookup.n_reference_samples

    mlana_by_sym = lookup.lookup(gene_name="MLANA")
    assert mlana_by_sym is not None
    assert mlana_by_sym.tpm > 10.0
    assert mlana_by_sym.matched_by == "symbol"
    assert mlana_by_sym.q1_tpm is not None
    assert mlana_by_sym.q3_tpm is not None

    table = lookup.to_gene_expression_table()
    assert table.unit == "tpm"
    assert table.source_format == "oncoref:SKCM"
    assert len(table.df) > 10000


def test_cohort_proxy_rejects_non_human_and_invalid_cancer_type():
    with pytest.raises(ValueError, match="non-empty"):
        load_cohort_proxy_expression("   ")

    with pytest.raises(ValueError, match="human OncoRef"):
        load_cohort_proxy_expression("SKCM", species="mouse")

    with pytest.raises(ValueError, match="host taxon 10090"):
        load_cohort_proxy_expression("SKCM", host_taxon_id=10090)


def test_bulk_gene_expression_lookup_preserves_par_y_and_rejects_non_tpm(tmp_path):
    gz_path = tmp_path / "patient_bulk.tsv.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as handle:
        handle.write(
            "gene_id\tgene_symbol\tTPM\n"
            "ENSG00000182378.14\tPLCXD1\t12.5\n"
            "ENSG00000182378.14_PAR_Y\tPLCXD1\t48.0\n"
            "ENSG00000185686.18\tPRAME\t64.2\n"
        )

    lookup = load_bulk_gene_expression(gz_path)
    assert isinstance(lookup, BulkGeneExpressionLookup)
    assert lookup.provenance == MEASURED
    assert lookup.source == PATIENT_BULK_RNA_SOURCE
    assert lookup.unit == "tpm"
    assert lookup.rolled_up_from_transcripts is False

    x_copy = lookup.lookup(gene_id="ENSG00000182378.14")
    y_copy = lookup.lookup(gene_id="ENSG00000182378.14_PAR_Y")
    assert x_copy is not None and y_copy is not None
    assert x_copy.tpm == pytest.approx(12.5)
    assert y_copy.tpm == pytest.approx(48.0)
    assert x_copy.provenance == MEASURED
    assert x_copy.source == PATIENT_BULK_RNA_SOURCE

    prame = lookup.lookup(gene_name="prame")
    assert prame is not None
    assert prame.tpm == pytest.approx(64.2)
    assert prame.matched_by == "symbol"

    # Reject count-only tables rather than treating counts as TPM.
    counts_path = tmp_path / "counts.tsv"
    counts_path.write_text("gene_id\tcounts\nENSG00000185686\t500\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_bulk_gene_expression(counts_path)


def test_rollup_transcript_tpm_to_gene_writes_summed_gene_tsv(tmp_path):
    salmon_path = tmp_path / "quant.sf"
    salmon_path.write_text(
        "Name\tLength\tEffectiveLength\tTPM\tNumReads\n"
        "ENST00000398741.7|ENSG00000185686.18|OTTHUMG|OTTHUMT|PRAME-201|PRAME|2000|protein_coding|\t2000\t1800\t22.5\t400\n"
        "ENST00000402925.5|ENSG00000185686.18|OTTHUMG|OTTHUMT|PRAME-202|PRAME|1900|protein_coding|\t1900\t1700\t17.5\t300\n",
        encoding="utf-8",
    )
    out_path = tmp_path / "gene_tpm.tsv"
    written = rollup_transcript_tpm_to_gene(salmon_path, out_path)
    assert written == out_path

    rolled = load_bulk_gene_expression(out_path)
    entry = rolled.lookup(gene_id="ENSG00000185686")
    assert entry is not None
    assert entry.tpm == pytest.approx(40.0)


def test_attach_expression_to_fragments_provenance_overwrite_and_roundtrip(tmp_path):
    frag_braf = ProteinFragment(
        fragment_id="braf_v600e",
        source_type="variant:reference",
        sequence="GLATEKSRWSGSHQFEQLSGS",
        reference_sequence="GLATEKSRWSGSHQFEQLSGS",
        target_intervals=[(10, 11)],
        gene="BRAF",
        gene_id="ENSG00000157764",
    )
    frag_prame = ProteinFragment(
        fragment_id="prame_cta",
        source_type="cta",
        sequence="MERRRLWGSIQSRYISMSVWTSPRRLVELAGQSLLKDEALAIAALELLPRELFPPLFMAAFDGRHSQTLK",
        gene="PRAME",
        gene_id="ENSG00000185686",
    )

    cohort = load_cohort_proxy_expression("SKCM")
    with_cohort = attach_expression_to_fragments([frag_braf, frag_prame], cohort)

    # Inputs are never mutated.
    assert frag_braf.gene_expression is None
    assert frag_braf.field_provenance == {}

    braf_c = with_cohort[0]
    assert braf_c.gene_expression is not None and braf_c.gene_expression > 0.0
    assert braf_c.provenance_of("gene_expression") == APPROXIMATED
    assert braf_c.annotations["gene_expression_source"] == ONCOREF_COHORT_PROXY_SOURCE
    assert braf_c.annotations["gene_expression_cancer_code"] == "SKCM"
    assert braf_c.annotations["gene_expression_cohort_n_samples"] == cohort.n_reference_samples
    # Cohort proxy must never fabricate variant read/fragment counts.
    assert braf_c.n_rna_alt_reads is None
    assert braf_c.n_rna_alt_fragments is None

    # Default overwrite=False protects already-measured bulk expression from cohort overwrite.
    bulk_path = tmp_path / "bulk.tsv"
    bulk_path.write_text(
        "gene_id\tgene_symbol\tTPM\n"
        "ENSG00000157764\tBRAF\t99.5\n",
        encoding="utf-8",
    )
    bulk_table = load_gene_expression(bulk_path)
    with_bulk = attach_expression_to_fragments([frag_braf, frag_prame], bulk_table)
    assert with_bulk[0].gene_expression == pytest.approx(99.5)
    assert with_bulk[0].provenance_of("gene_expression") == MEASURED
    assert with_bulk[0].annotations["gene_expression_source"] == PATIENT_BULK_RNA_SOURCE
    assert "gene_expression_cancer_code" not in with_bulk[0].annotations
    assert with_bulk[1].gene_expression is None

    # Backfill unmatched fragments from cohort while preserving BRAF's measured bulk TPM.
    hybrid = attach_expression_to_fragments(with_bulk, cohort, overwrite=False)
    assert hybrid[0].gene_expression == pytest.approx(99.5)
    assert hybrid[0].provenance_of("gene_expression") == MEASURED
    assert hybrid[0].annotations["gene_expression_source"] == PATIENT_BULK_RNA_SOURCE
    assert hybrid[1].gene_expression is not None
    assert hybrid[1].provenance_of("gene_expression") == APPROXIMATED
    assert hybrid[1].annotations["gene_expression_source"] == ONCOREF_COHORT_PROXY_SOURCE

    # overwrite=True replaces cohort annotations cleanly with bulk annotations.
    overwritten = attach_expression_to_fragments(with_cohort, bulk_table, overwrite=True)
    assert overwritten[0].gene_expression == pytest.approx(99.5)
    assert overwritten[0].provenance_of("gene_expression") == MEASURED
    assert overwritten[0].annotations["gene_expression_source"] == PATIENT_BULK_RNA_SOURCE
    assert "gene_expression_cancer_code" not in overwritten[0].annotations
    assert "gene_expression_cohort_n_samples" not in overwritten[0].annotations

    # Fragment TSV round-trip preserves gene_expression, field_provenance, and annotations.
    tsv_path = tmp_path / "hybrid_fragments.tsv"
    write_fragments(hybrid, tsv_path)
    reloaded = read_fragments(tsv_path)
    assert len(reloaded) == 2
    assert reloaded[0].gene_expression == pytest.approx(99.5)
    assert reloaded[0].provenance_of("gene_expression") == MEASURED
    assert reloaded[0].annotations["gene_expression_source"] == PATIENT_BULK_RNA_SOURCE
    assert reloaded[1].provenance_of("gene_expression") == APPROXIMATED
    assert reloaded[1].annotations["gene_expression_cancer_code"] == "SKCM"


def test_cta_fragments_and_sequences_expression_gating_on_real_prame(tmp_path):
    bulk_path = tmp_path / "patient_cta_bulk.tsv"
    bulk_path.write_text(
        "gene_id\tgene_symbol\tTPM\n"
        "ENSG00000185686\tPRAME\t52.0\n"
        "ENSG00000198681\tMAGEA1\t0.2\n",
        encoding="utf-8",
    )
    bulk = load_bulk_gene_expression(bulk_path)

    gated_fragments = cta_fragments(expression=bulk, min_expression=1.0, sample_name="S1")
    genes = {f.gene for f in gated_fragments}
    assert "PRAME" in genes
    assert "MAGEA1" not in genes
    prame_frag = next(f for f in gated_fragments if f.gene == "PRAME")
    assert prame_frag.source_type == "cta"
    assert prame_frag.sample_name == "S1"
    assert prame_frag.gene_expression == pytest.approx(52.0)
    assert prame_frag.provenance_of("gene_expression") == MEASURED
    assert prame_frag.annotations["gene_expression_source"] == PATIENT_BULK_RNA_SOURCE
    assert prame_frag.n_rna_alt_reads is None

    gated_seqs = cta_sequences(expression=bulk, min_expression=1.0)
    assert any(key.startswith("PRAME|") for key in gated_seqs)
    assert not any(key.startswith("MAGEA1|") for key in gated_seqs)

    # Cohort proxy gating must be explicitly opted into.
    cohort = load_cohort_proxy_expression("SKCM")
    with pytest.raises(ValueError, match="allow_cohort_proxy=True"):
        cta_fragments(expression=cohort, min_expression=1.0)
    with pytest.raises(ValueError, match="allow_cohort_proxy=True"):
        cta_sequences(expression=cohort, min_expression=1.0)

    cohort_gated = cta_fragments(
        expression=cohort, min_expression=1.0, allow_cohort_proxy=True
    )
    assert any(f.gene == "PRAME" for f in cohort_gated)
    prame_cohort = next(f for f in cohort_gated if f.gene == "PRAME")
    assert prame_cohort.provenance_of("gene_expression") == APPROXIMATED
    assert prame_cohort.annotations["gene_expression_cancer_code"] == "SKCM"

    with pytest.raises(ValueError, match="min_expression requires expression"):
        cta_fragments(min_expression=1.0)
    with pytest.raises(ValueError, match="Pass min_expression"):
        cta_sequences(expression=bulk)


def test_composed_hybrid_expression_prediction_and_dsl_filtering_distinguishes_provenance():
    frag_bulk = ProteinFragment(
        fragment_id="cand_bulk",
        source_type="variant:reference",
        sequence="SIINFEKLAA",
        reference_sequence="SIINFEKAAA",
        target_intervals=[(7, 8)],
        gene="BRAF",
        gene_id="ENSG00000157764",
    )
    frag_proxy = ProteinFragment(
        fragment_id="cand_proxy",
        source_type="variant:reference",
        sequence="ELAGIGILTVAA",
        reference_sequence="EAAGIGILTVAA",
        target_intervals=[(1, 2)],
        gene="MLANA",
        gene_id="ENSG00000120215",
    )
    frag_unexpressed = ProteinFragment(
        fragment_id="cand_none",
        source_type="variant:reference",
        sequence="GILGFVFTLAA",
        reference_sequence="GILGFVFTAAA",
        target_intervals=[(8, 9)],
        gene="NO_EXPR_GENE",
        gene_id="ENSG99999999999",
    )

    # Attach measured bulk RNA to BRAF, and OncoRef SKCM cohort proxy to MLANA.
    step1 = attach_expression_to_fragments(
        [frag_bulk, frag_proxy, frag_unexpressed],
        {"ENSG00000157764": 25.0},
    )
    cohort = load_cohort_proxy_expression("SKCM")
    fragments = attach_expression_to_fragments(step1, cohort)

    predictor = TopiaryPredictor(
        models=RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[9])
    )
    df = predictor.predict_from_fragments(fragments)

    assert "gene_expression" in df.columns
    assert "gene_expression_provenance" in df.columns
    assert "gene_expression_source" in df.columns
    assert "gene_expression_cancer_code" in df.columns
    assert "n_rna_alt_reads" not in df.columns

    # Policy 1: accept any gene_expression >= 1.0 (keeps both measured bulk and cohort proxy).
    any_expr = apply_filter(df, Column("gene_expression") >= 1.0)
    assert set(any_expr["source_sequence_name"]) == {"cand_bulk", "cand_proxy"}

    # Policy 2: require measured patient expression (drops cohort proxy).
    measured_only = apply_filter(
        df,
        (Column("gene_expression") >= 1.0)
        & Column("gene_expression_provenance").eq("measured"),
    )
    assert set(measured_only["source_sequence_name"]) == {"cand_bulk"}

    # Policy 3: string DSL selecting cohort proxy entries explicitly.
    proxy_only = apply_filter(
        df,
        parse(
            "gene_expression >= 1.0 & gene_expression_source == 'oncoref_cohort_proxy'"
        ),
    )
    assert set(proxy_only["source_sequence_name"]) == {"cand_proxy"}

    # Sorting by gene_expression orders the high-expression SKCM cohort gene (MLANA)
    # ahead of the lower-expression bulk gene (BRAF=25 TPM) and unexpressed gene.
    sorted_df = apply_sort(df, [Column("gene_expression")])
    mlana_tpm = cohort.lookup(gene_name="MLANA")
    assert mlana_tpm is not None and mlana_tpm.tpm > 25.0
    assert sorted_df.iloc[0]["source_sequence_name"] == "cand_proxy"


def test_top_level_exports_are_accessible():
    for name in (
        "BulkGeneExpressionLookup",
        "CohortProxyExpressionLookup",
        "GeneExpressionLookupEntry",
        "GeneExpressionTable",
        "attach_expression_to_fragments",
        "cta_fragments",
        "load_bulk_gene_expression",
        "load_cohort_proxy_expression",
        "load_gene_expression",
        "rollup_transcript_tpm_to_gene",
    ):
        assert hasattr(topiary, name)
