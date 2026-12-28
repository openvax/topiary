"""Tests for unit-typed load_gene_expression() and transcript-to-gene TPM roll-up (#693)."""

import bz2
import gzip
import lzma

import pytest
from pyensembl import Genome

from topiary.rna import (
    GeneExpressionTable,
    classify_expression_unit,
    load_gene_expression,
    resolve_column,
)


def test_classify_expression_unit_distinguishes_linear_tpm_from_other_units():
    assert classify_expression_unit("TPM") == "tpm"
    assert classify_expression_unit("tpm_unstranded") == "tpm"
    assert classify_expression_unit("gene_tpm") == "tpm"
    assert classify_expression_unit("nTPM") == "ntpm"
    assert classify_expression_unit("normalized_tpm") == "ntpm"
    assert classify_expression_unit("FPKM") == "fpkm"
    assert classify_expression_unit("fpkm_uq_unstranded") == "fpkm"
    assert classify_expression_unit("RPKM") == "rpkm"
    assert classify_expression_unit("CPM") == "cpm"
    assert classify_expression_unit("NumReads") == "counts"
    assert classify_expression_unit("est_counts") == "counts"
    assert classify_expression_unit("expected_count") == "counts"
    assert classify_expression_unit("log2_tpm") == "log_expression"
    assert classify_expression_unit("log2TPM") == "log_expression"
    assert classify_expression_unit("log1p_tpm") == "log_expression"
    assert classify_expression_unit("z_score") == "zscore"
    assert classify_expression_unit("tpm_zscore") == "zscore"
    assert classify_expression_unit("arbitrary_col") is None


def test_exact_first_and_case_collision_column_resolution(tmp_path):
    p = tmp_path / "case_collision.tsv"
    p.write_text("gene_id\tTPM\ttpm\nENSG00000141510.17\t10\t90\n")

    # Auto-detection must reject case-only collision.
    with pytest.raises(ValueError, match="Ambiguous"):
        load_gene_expression(p)

    # Explicit exact spelling must honor the exact column requested.
    upper = load_gene_expression(p, value_column="TPM")
    lower = load_gene_expression(p, value_column="tpm")
    assert upper.df["value"].tolist() == [10.0]
    assert lower.df["value"].tolist() == [90.0]

    # Case-insensitive mismatch against two colliding columns must reject ambiguity.
    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_column(["gene_id", "TPM", "tpm"], "Tpm")


def test_unit_enforcement_rejects_non_tpm_by_default(tmp_path):
    for header, expected_unit in (
        ("FPKM", "fpkm"),
        ("RPKM", "rpkm"),
        ("CPM", "cpm"),
        ("counts", "counts"),
        ("log2_tpm", "log_expression"),
        ("z_score", "zscore"),
        ("nTPM", "ntpm"),
    ):
        p = tmp_path / f"{header}.tsv"
        p.write_text(f"gene_id\t{header}\nENSG00000141510\t42.5\n")
        with pytest.raises(ValueError, match=expected_unit):
            load_gene_expression(p)

        # Explicitly relaxing or matching require_unit succeeds.
        res = load_gene_expression(p, require_unit=expected_unit)
        assert res.unit == expected_unit
        assert res.df["value"].tolist() == [42.5]


def test_transcript_plus_gene_id_table_sums_isoforms_additively(tmp_path):
    p = tmp_path / "tx_with_gene.tsv"
    p.write_text(
        "target_id\tgene_id\tgene_symbol\ttpm\n"
        "ENST00000123456.1\tENSG00000123456.1\tGENE1\t12\n"
        "ENST00000123457.1\tENSG00000123456.1\tGENE1\t30\n"
    )
    res = load_gene_expression(p)
    assert isinstance(res, GeneExpressionTable)
    assert res.rolled_up_from_transcripts is True
    assert res.unit == "tpm"
    assert res.df.to_dict("records") == [
        {"gene_id": "ENSG00000123456", "gene_symbol": "GENE1", "value": 42.0}
    ]


def test_gencode_pipe_headers_preserve_par_y_loci_and_sum_isoforms(tmp_path):
    p = tmp_path / "salmon_par_y.sf"
    p.write_text(
        "Name\tLength\tEffectiveLength\tTPM\tNumReads\n"
        "ENST00000123456.1|ENSG00000123456.1|-|-|S-201|S|123|protein_coding|\t123\t100\t10\t5\n"
        "ENST00000123458.1|ENSG00000123456.1|-|-|S-202|S|123|protein_coding|\t123\t100\t15\t7\n"
        "ENST00000123457.1_PAR_Y|ENSG00000123456.1_PAR_Y|-|-|Y-201|Y|123|protein_coding|\t123\t100\t90\t40\n"
    )
    res = load_gene_expression(p)
    assert res.source_format == "salmon"
    assert res.rolled_up_from_transcripts is True
    by_id = {row["gene_id"]: (row["gene_symbol"], row["value"]) for row in res.df.to_dict("records")}
    assert by_id == {
        "ENSG00000123456": ("S", 25.0),
        "ENSG00000123456_PAR_Y": ("Y", 90.0),
    }


def test_genome_bulk_rollup_on_real_ensembl_transcripts_and_quantifiers(tmp_path):
    gtf = tmp_path / "mini_tp53.gtf"
    gtf.write_text(
        'chr17\tGENCODE\tgene\t7661779\t7687538\t.\t-\t.\tgene_id "ENSG00000141510.17"; gene_name "TP53";\n'
        'chr17\tGENCODE\ttranscript\t7668402\t7687538\t.\t-\t.\tgene_id "ENSG00000141510.17"; transcript_id "ENST00000269305.9"; gene_name "TP53";\n'
        'chr17\tGENCODE\ttranscript\t7661779\t7676594\t.\t-\t.\tgene_id "ENSG00000141510.17"; transcript_id "ENST00000413465.6"; gene_name "TP53";\n'
    )
    genome = Genome(
        reference_name="GRCh38",
        annotation_name="test_tp53",
        gtf_path_or_url=str(gtf),
        cache_directory_path=str(tmp_path / "pyensembl_cache"),
    )
    genome.index()
    try:
        tx0, tx1 = "ENST00000269305", "ENST00000413465"

        # Kallisto abundance.tsv
        kal = tmp_path / "abundance.tsv"
        kal.write_text(
            "target_id\tlength\teff_length\test_counts\ttpm\n"
            f"{tx0}.9\t2000\t1800\t100\t12.5\n"
            f"{tx1}.6\t1500\t1300\t50\t7.5\n"
        )
        res_kal = load_gene_expression(kal, genome=genome)
        assert res_kal.source_format == "kallisto"
        assert res_kal.rolled_up_from_transcripts is True
        assert res_kal.df.to_dict("records") == [
            {"gene_id": "ENSG00000141510", "gene_symbol": "TP53", "value": 20.0}
        ]

        # piscem-infer table
        piscem = tmp_path / "piscem_quant.tsv"
        piscem.write_text(
            "target_id\tlen\teff_len\tTPM\tNumReads\n"
            f"{tx0}\t2000\t1800\t5.0\t20\n"
            f"{tx1}\t1500\t1300\t15.0\t60\n"
        )
        res_piscem = load_gene_expression(piscem, genome=genome)
        assert res_piscem.source_format == "piscem"
        assert res_piscem.df["value"].tolist() == [20.0]

        # oarfish .quant (counts-only rejected for require_unit="tpm", accepted for require_unit="counts")
        oar = tmp_path / "sample.quant"
        oar.write_text(
            "tname\tlen\tnum_reads\n"
            f"{tx0}\t2000\t30\n"
            f"{tx1}\t1500\t70\n"
        )
        with pytest.raises(ValueError, match="counts"):
            load_gene_expression(oar, genome=genome)
        res_oar = load_gene_expression(oar, genome=genome, require_unit="counts")
        assert res_oar.source_format == "oarfish"
        assert res_oar.rolled_up_from_transcripts is True
        assert res_oar.df["value"].tolist() == [100.0]
    finally:
        genome.close()


def test_unmapped_transcripts_fail_loudly_with_diagnostics_or_record_when_allowed(tmp_path):
    p = tmp_path / "custom_tx.tsv"
    p.write_text(
        "target_id\ttpm\n"
        "ENST00000123456.1|ENSG00000123456.1|-|-|G1-201|G1|100|protein_coding|\t10\n"
        "TX001\t11\n"
        "TX002\t21\n"
    )
    with pytest.raises(ValueError, match=r"Failed to map 2 transcript.*TX001.*mass=32"):
        load_gene_expression(p)

    partial = load_gene_expression(p, allow_unmapped=True)
    assert partial.unmapped_transcript_count == 2
    assert partial.unmapped_tpm_mass == pytest.approx(32.0)
    assert partial.df.to_dict("records") == [
        {"gene_id": "ENSG00000123456", "gene_symbol": "G1", "value": 10.0}
    ]


def test_gene_level_preserves_par_y_leading_zeros_and_blank_companion_ids(tmp_path):
    # Separate _PAR_Y loci stay distinct
    par_y = tmp_path / "par_y.tsv"
    par_y.write_text(
        "gene_id\ttpm\n"
        "ENSG00000123456.1\t2\n"
        "ENSG00000123456.1_PAR_Y\t80\n"
    )
    res_par = load_gene_expression(par_y)
    assert res_par.rolled_up_from_transcripts is False
    assert res_par.df.to_dict("records") == [
        {"gene_id": "ENSG00000123456", "gene_symbol": "", "value": 2.0},
        {"gene_id": "ENSG00000123456_PAR_Y", "gene_symbol": "", "value": 80.0},
    ]

    # Leading zeros and mixed blank gene_id / blank symbol rows are preserved verbatim
    mixed = tmp_path / "mixed.csv"
    mixed.write_text(
        "gene_id,symbol,TPM\n"
        "0012,ONE,4\n"
        "12,TWO,28\n"
        ",THREE,20\n"
        "ENSG00000141510.17,,15\n"
    )
    res_mixed = load_gene_expression(mixed)
    assert res_mixed.df.to_dict("records") == [
        {"gene_id": "0012", "gene_symbol": "ONE", "value": 4.0},
        {"gene_id": "12", "gene_symbol": "TWO", "value": 28.0},
        {"gene_id": "", "gene_symbol": "THREE", "value": 20.0},
        {"gene_id": "ENSG00000141510", "gene_symbol": "", "value": 15.0},
    ]


def test_gzip_compressed_tables_and_magic_header_sniffing(tmp_path):
    # Gzipped CSV (.csv.gz)
    csv_gz = tmp_path / "expr.csv.gz"
    with gzip.open(csv_gz, "wt", encoding="utf-8") as fh:
        fh.write("gene_id,gene_symbol,TPM\nENSG00000141510.17,TP53,45.5\n")
    res_csv = load_gene_expression(csv_gz)
    assert res_csv.unit == "tpm"
    assert res_csv.df.to_dict("records") == [
        {"gene_id": "ENSG00000141510", "gene_symbol": "TP53", "value": 45.5}
    ]

    # Gzipped Salmon (.sf.gz) with GENCODE pipe headers
    sf_gz = tmp_path / "quant.sf.gz"
    with gzip.open(sf_gz, "wt", encoding="utf-8") as fh:
        fh.write(
            "Name\tLength\tEffectiveLength\tTPM\tNumReads\n"
            "ENST00000269305.9|ENSG00000141510.17|-|-|TP53-201|TP53|2500|protein_coding|\t2500\t2200\t12.5\t40\n"
            "ENST00000413465.6|ENSG00000141510.17|-|-|TP53-202|TP53|1800|protein_coding|\t1800\t1500\t7.5\t20\n"
        )
    res_sf = load_gene_expression(sf_gz)
    assert res_sf.source_format == "salmon"
    assert res_sf.rolled_up_from_transcripts is True
    assert res_sf.df.to_dict("records") == [
        {"gene_id": "ENSG00000141510", "gene_symbol": "TP53", "value": 20.0}
    ]

    # Gzipped file without .gz extension (sniffed via magic bytes)
    no_ext_gz = tmp_path / "compressed.tsv"
    with gzip.open(no_ext_gz, "wt", encoding="utf-8") as fh:
        fh.write("gene_id\tTPM\nENSG00000141510.17\t19.0\n")
    res_magic = load_gene_expression(no_ext_gz)
    assert res_magic.df.to_dict("records") == [
        {"gene_id": "ENSG00000141510", "gene_symbol": "", "value": 19.0}
    ]

    # Gzipped oarfish (.quant.gz)
    oar_gz = tmp_path / "sample.quant.gz"
    with gzip.open(oar_gz, "wt", encoding="utf-8") as fh:
        fh.write(
            "tname\tlen\tnum_reads\n"
            "ENST00000269305.9|ENSG00000141510.17|-|-|TP53-201|TP53|2500|protein_coding|\t2500\t35\n"
        )
    res_oar = load_gene_expression(oar_gz, require_unit="counts")
    assert res_oar.source_format == "oarfish"
    assert res_oar.df["value"].tolist() == [35.0]

    # Duplicate exact header detection works on gzipped files too
    dup_gz = tmp_path / "dup.tsv.gz"
    with gzip.open(dup_gz, "wt", encoding="utf-8") as fh:
        fh.write("gene_id\tTPM\tTPM\nENSG00000141510\t10\t20\n")
    with pytest.raises(ValueError, match="Duplicate exact column header"):
        load_gene_expression(dup_gz)


def test_quoted_csv_headers_and_duplicate_detection(tmp_path):
    # A quoted header containing a comma must not be split incorrectly
    quoted = tmp_path / "quoted.csv"
    quoted.write_text(
        'gene_id,"note, comment",TPM\n'
        'ENSG00000141510.17,"has, comma",33.0\n'
    )
    res = load_gene_expression(quoted)
    assert res.df.to_dict("records") == [
        {"gene_id": "ENSG00000141510", "gene_symbol": "", "value": 33.0}
    ]

    # Quoted duplicate exact headers must still be rejected
    dup = tmp_path / "quoted_dup.csv"
    dup.write_text('"gene_id","TPM","TPM"\n"ENSG00000141510",10,20\n')
    with pytest.raises(ValueError, match="Duplicate exact column header"):
        load_gene_expression(dup)


def test_stringtie_gtf_and_gtf_gz_preserve_gene_attrs_and_fpkm_selection(tmp_path):
    gtf_text = (
        'chr17\tStringTie\ttranscript\t7668402\t7687538\t1000\t-\t.\t'
        'gene_id "MSTRG.1"; transcript_id "MSTRG.1.1"; reference_id "ENST00000269305.9"; '
        'ref_gene_id "ENSG00000141510.17"; ref_gene_name "TP53"; FPKM "4.5"; TPM "12.5";\n'
        'chr17\tStringTie\ttranscript\t7661779\t7676594\t1000\t-\t.\t'
        'gene_id "MSTRG.1"; transcript_id "MSTRG.1.2"; reference_id "ENST00000413465.6"; '
        'ref_gene_id "ENSG00000141510.17"; ref_gene_name "TP53"; FPKM "2.5"; TPM "7.5";\n'
    )
    gtf = tmp_path / "stringtie.gtf"
    gtf.write_text(gtf_text)

    # Default TPM roll-up uses ref_gene_id and ref_gene_name without needing genome=
    res_tpm = load_gene_expression(gtf)
    assert res_tpm.source_format == "stringtie_gtf"
    assert res_tpm.unit == "tpm"
    assert res_tpm.rolled_up_from_transcripts is True
    assert res_tpm.df.to_dict("records") == [
        {"gene_id": "ENSG00000141510", "gene_symbol": "TP53", "value": 20.0}
    ]

    # Explicit FPKM selection works even when TPM is also present in the GTF
    res_fpkm = load_gene_expression(gtf, value_column="FPKM", require_unit="fpkm")
    assert res_fpkm.unit == "fpkm"
    assert res_fpkm.df.to_dict("records") == [
        {"gene_id": "ENSG00000141510", "gene_symbol": "TP53", "value": 7.0}
    ]

    # Gzipped StringTie GTF (.gtf.gz) works identically
    gtf_gz = tmp_path / "stringtie.gtf.gz"
    with gzip.open(gtf_gz, "wt", encoding="utf-8") as fh:
        fh.write(gtf_text)
    res_gz = load_gene_expression(gtf_gz)
    assert res_gz.source_format == "stringtie_gtf"
    assert res_gz.df.to_dict("records") == [
        {"gene_id": "ENSG00000141510", "gene_symbol": "TP53", "value": 20.0}
    ]


def test_bz2_and_xz_compressed_tables(tmp_path):
    bz2_path = tmp_path / "expr.tsv.bz2"
    with bz2.open(bz2_path, "wt", encoding="utf-8") as fh:
        fh.write("gene_id\tgene_symbol\tTPM\nENSG00000141510.17\tTP53\t18.5\n")
    res_bz2 = load_gene_expression(bz2_path)
    assert res_bz2.df.to_dict("records") == [
        {"gene_id": "ENSG00000141510", "gene_symbol": "TP53", "value": 18.5}
    ]

    xz_path = tmp_path / "expr.csv.xz"
    with lzma.open(xz_path, "wt", encoding="utf-8") as fh:
        fh.write("gene_id,gene_symbol,TPM\nENSG00000141510.17,TP53,27.0\n")
    res_xz = load_gene_expression(xz_path)
    assert res_xz.df.to_dict("records") == [
        {"gene_id": "ENSG00000141510", "gene_symbol": "TP53", "value": 27.0}
    ]


def test_custom_linear_tpm_headers_ntpm_sets_and_explicit_overrides_697(tmp_path):
    # General linear *_tpm / tpm_* headers classify as "tpm"
    for col in ("patient_rna_tpm", "tumor_rna_tpm", "bulk_tpm", "sample1_tpm", "tpm_tumor"):
        assert classify_expression_unit(col) == "tpm"
    # Derived or non-linear headers must NOT classify as linear "tpm"
    assert classify_expression_unit("patient_log2_tpm") == "log_expression"
    assert classify_expression_unit("tpm_log2fc") == "log_expression"
    assert classify_expression_unit("patient_tpm_zscore") == "zscore"
    assert classify_expression_unit("patient_ntpm") == "ntpm"
    assert classify_expression_unit("tpm_rank") is None
    assert classify_expression_unit("tpm_ratio") is None
    assert classify_expression_unit("tpm_fold_change") is None

    # Auto-detection picks a unique custom linear TPM column alongside non-TPM columns
    multi = tmp_path / "multi_custom.csv"
    multi.write_text(
        "gene_symbol,NumReads,log2_tpm,patient_rna_tpm\n"
        "TP53,5000,5.4,41.0\n"
    )
    res_multi = load_gene_expression(multi)
    assert res_multi.unit == "tpm"
    assert res_multi.id_column == "gene_symbol"
    assert res_multi.value_column == "patient_rna_tpm"
    assert res_multi.df["value"].tolist() == [41.0]

    # Explicit custom unrecognized value_column is allowed under require_unit="tpm"
    custom = tmp_path / "custom.csv"
    custom.write_text("feature,abund\nKRAS,31.0\n")
    res_custom = load_gene_expression(custom, id_column="feature", value_column="abund")
    assert res_custom.unit == "unknown"
    assert res_custom.id_column == "feature"
    assert res_custom.value_column == "abund"
    assert res_custom.df.to_dict("records") == [
        {"gene_id": "KRAS", "gene_symbol": "", "value": 31.0}
    ]

    # Explicit known conflicting value_column is still rejected under require_unit="tpm"
    with pytest.raises(ValueError, match="counts"):
        load_gene_expression(multi, value_column="NumReads")
    with pytest.raises(ValueError, match="log_expression"):
        load_gene_expression(multi, value_column="log2_tpm")

    # require_unit accepts a collection such as ("tpm", "ntpm")
    ntpm_file = tmp_path / "ntpm.tsv"
    ntpm_file.write_text("gene_id\tnTPM\nENSG00000141510.17\t55.0\n")
    with pytest.raises(ValueError, match="ntpm"):
        load_gene_expression(ntpm_file, require_unit="tpm")
    res_ntpm = load_gene_expression(ntpm_file, require_unit=("tpm", "ntpm"))
    assert res_ntpm.unit == "ntpm"
    assert res_ntpm.id_column == "gene_id"
    assert res_ntpm.value_column == "nTPM"
    assert res_ntpm.df["value"].tolist() == [55.0]

    # Both TPM and nTPM in the same table with require_unit=("tpm", "ntpm") is ambiguous
    both = tmp_path / "both.tsv"
    both.write_text("gene_id\tTPM\tnTPM\nENSG00000141510.17\t10\t20\n")
    with pytest.raises(ValueError, match="Ambiguous"):
        load_gene_expression(both, require_unit=("tpm", "ntpm"))
    assert load_gene_expression(both, require_unit="tpm").value_column == "TPM"


def test_negative_values_dropped_for_non_negative_units_and_kept_for_log_zscore_697(tmp_path):
    # Gene-level linear TPM drops negative values
    gene_neg = tmp_path / "gene_neg.tsv"
    gene_neg.write_text(
        "gene_id\tgene_symbol\tTPM\n"
        "ENSG00000141510.17\tTP53\t12.0\n"
        "ENSG00000133703.13\tKRAS\t-5.0\n"
        "ENSG00000157764.14\tBRAF\t0.0\n"
    )
    res_gene = load_gene_expression(gene_neg)
    assert res_gene.df.to_dict("records") == [
        {"gene_id": "ENSG00000141510", "gene_symbol": "TP53", "value": 12.0},
        {"gene_id": "ENSG00000157764", "gene_symbol": "BRAF", "value": 0.0},
    ]

    # Transcript-level roll-up drops negative isoform values rather than subtracting them
    tx_neg = tmp_path / "tx_neg.tsv"
    tx_neg.write_text(
        "target_id\tgene_id\tgene_symbol\ttpm\n"
        "ENST00000269305.9\tENSG00000141510.17\tTP53\t10.0\n"
        "ENST00000413465.6\tENSG00000141510.17\tTP53\t-4.0\n"
    )
    res_tx = load_gene_expression(tx_neg)
    assert res_tx.rolled_up_from_transcripts is True
    assert res_tx.id_column == "target_id"
    assert res_tx.value_column == "tpm"
    assert res_tx.df.to_dict("records") == [
        {"gene_id": "ENSG00000141510", "gene_symbol": "TP53", "value": 10.0}
    ]

    # Log-transformed and z-score tables preserve negative values
    z_file = tmp_path / "zscore.tsv"
    z_file.write_text("gene_id\tz_score\nENSG00000141510\t-2.5\nENSG00000133703\t1.5\n")
    res_z = load_gene_expression(z_file, require_unit="zscore")
    assert res_z.df["value"].tolist() == [-2.5, 1.5]


def test_literal_missing_tokens_normalized_and_require_transcript_rollup_697(tmp_path):
    na_file = tmp_path / "na_tokens.tsv"
    na_file.write_text(
        "gene_id\tgene_symbol\tTPM\n"
        "ENSG00000141510.17\tNA\t15.0\n"
        "N/A\tTP53\t22.0\n"
        "nan\tNone\t99.0\n"
        "null\t<NA>\t88.0\n"
        "0012\t.\t4.0\n"
    )
    res = load_gene_expression(na_file)
    assert res.df.to_dict("records") == [
        {"gene_id": "ENSG00000141510", "gene_symbol": "", "value": 15.0},
        {"gene_id": "", "gene_symbol": "TP53", "value": 22.0},
        {"gene_id": "0012", "gene_symbol": "", "value": 4.0},
    ]

    # require_transcript_rollup=True rejects gene-level tables and accepts transcript tables
    with pytest.raises(ValueError, match="requires a transcript-level"):
        load_gene_expression(na_file, require_transcript_rollup=True)

    tx_file = tmp_path / "tx_ok.tsv"
    tx_file.write_text(
        "target_id\tgene_id\tgene_symbol\ttpm\n"
        "ENST00000269305.9\tENSG00000141510.17\tNA\t10.0\n"
    )
    res_tx = load_gene_expression(tx_file, require_transcript_rollup=True)
    assert res_tx.rolled_up_from_transcripts is True
    assert res_tx.df.to_dict("records") == [
        {"gene_id": "ENSG00000141510", "gene_symbol": "", "value": 10.0}
    ]


def test_multisample_expression_tables_rejected_without_explicit_selection_864(tmp_path):
    from topiary.rna import load_bulk_gene_expression

    # Transcript-level multi-sample table (exact #864 repro).
    tx_multi = tmp_path / "tx_multi.tsv"
    tx_multi.write_text(
        "sample_id\ttranscript_id\tgene_id\tTPM\n"
        "A\tENST00000000001\tENSG00000000001\t2\n"
        "B\tENST00000000001\tENSG00000000001\t98\n"
    )
    with pytest.raises(ValueError, match="Ambiguous multi-sample.*sample_id"):
        load_gene_expression(tx_multi)
    with pytest.raises(ValueError, match="Ambiguous multi-sample.*sample_id"):
        load_bulk_gene_expression(tx_multi)

    # Explicit sample selection works cleanly on both load_gene_expression and bulk lookup.
    res_a = load_gene_expression(tx_multi, sample="A")
    res_b = load_gene_expression(tx_multi, sample="B")
    assert res_a.sample_id == "A"
    assert res_b.sample_id == "B"
    assert res_a.rolled_up_from_transcripts is True
    assert res_a.df.to_dict("records") == [
        {"gene_id": "ENSG00000000001", "gene_symbol": "", "value": 2.0}
    ]
    assert res_b.df.to_dict("records") == [
        {"gene_id": "ENSG00000000001", "gene_symbol": "", "value": 98.0}
    ]
    bulk_a = load_bulk_gene_expression(tx_multi, sample="A")
    entry_a = bulk_a.lookup(gene_id="ENSG00000000001")
    assert entry_a is not None and entry_a.tpm == pytest.approx(2.0)

    # Gene-level multi-sample table (same gene and disjoint genes).
    gene_same = tmp_path / "gene_same.tsv"
    gene_same.write_text(
        "sample_id\tgene_id\tTPM\n"
        "A\tENSG00000000001\t2\n"
        "B\tENSG00000000001\t98\n"
    )
    with pytest.raises(ValueError, match="Ambiguous multi-sample"):
        load_gene_expression(gene_same)
    with pytest.raises(ValueError, match="Ambiguous multi-sample"):
        load_bulk_gene_expression(gene_same)

    gene_disjoint = tmp_path / "gene_disjoint.tsv"
    gene_disjoint.write_text(
        "sample_id\tgene_id\tTPM\n"
        "A\tENSG00000000001\t2\n"
        "B\tENSG00000000002\t98\n"
    )
    with pytest.raises(ValueError, match="Ambiguous multi-sample"):
        load_gene_expression(gene_disjoint)
    disjoint_b = load_gene_expression(gene_disjoint, sample="B")
    assert disjoint_b.df.to_dict("records") == [
        {"gene_id": "ENSG00000000002", "gene_symbol": "", "value": 98.0}
    ]

    # Single-sample transcript table continues summing distinct isoforms additively.
    tx_single = tmp_path / "tx_single.tsv"
    tx_single.write_text(
        "sample_id\ttranscript_id\tgene_id\tTPM\n"
        "A\tENST00000000001\tENSG00000000001\t2\n"
        "A\tENST00000000002\tENSG00000000001\t98\n"
    )
    single_res = load_gene_expression(tx_single)
    assert single_res.sample_id == "A"
    assert single_res.rolled_up_from_transcripts is True
    assert single_res.df.to_dict("records") == [
        {"gene_id": "ENSG00000000001", "gene_symbol": "", "value": 100.0}
    ]

    # Selecting a patient with multiple biopsies/samples still rejects remaining ambiguity.
    nested = tmp_path / "nested_samples.tsv"
    nested.write_text(
        "patient_id\tsample_id\tgene_id\tTPM\n"
        "P1\tS1\tENSG00000000001\t10\n"
        "P1\tS2\tENSG00000000001\t20\n"
    )
    with pytest.raises(ValueError, match="Ambiguous multi-sample.*sample_id"):
        load_gene_expression(nested, sample="P1", sample_column="patient_id")
    assert load_gene_expression(nested, sample="S2").df["value"].tolist() == [20.0]

    # Missing sample ID mixed with a stated sample is rejected, and unknown sample raises.
    mixed_missing = tmp_path / "mixed_missing.tsv"
    mixed_missing.write_text(
        "sample_id\tgene_id\tTPM\n"
        "A\tENSG00000000001\t10\n"
        "\tENSG00000000002\t20\n"
    )
    with pytest.raises(ValueError, match="missing a sample ID"):
        load_gene_expression(mixed_missing)
    with pytest.raises(ValueError, match="not found"):
        load_gene_expression(tx_multi, sample="NO_SUCH_SAMPLE")


def test_unexpected_row_field_widths_rejected_before_column_interpretation_865(tmp_path):
    # First-row extra field in TSV (exact #865 repro).
    first_extra_tsv = tmp_path / "first_extra.tsv"
    first_extra_tsv.write_text(
        "gene_id\tTPM\n"
        "ENSG00000000001\t12\t98\n"
        "ENSG00000000002\t7\t19\n"
    )
    with pytest.raises(ValueError, match=r"line 2: expected 2 column\(s\).*found 3 field\(s\)"):
        load_gene_expression(first_extra_tsv)

    # Later-row extra field with leading comments reports physical line number.
    later_extra = tmp_path / "later_extra.tsv"
    later_extra.write_text(
        "# export metadata\n"
        "gene_id\tTPM\n"
        "ENSG00000000001\t12\n"
        "ENSG00000000002\t7\t19\n"
    )
    with pytest.raises(ValueError, match=r"line 4: expected 2 column\(s\).*found 3 field\(s\)"):
        load_gene_expression(later_extra)

    # Short row (missing field) and trailing delimiter are rejected.
    short_row = tmp_path / "short.tsv"
    short_row.write_text("gene_id\tgene_symbol\tTPM\nENSG00000000001\tTP53\n")
    with pytest.raises(ValueError, match=r"line 2: expected 3 column\(s\).*found 2 field\(s\)"):
        load_gene_expression(short_row)

    trailing_tab = tmp_path / "trailing.tsv"
    trailing_tab.write_text("gene_id\tTPM\nENSG00000000001\t12\t\n")
    with pytest.raises(ValueError, match=r"line 2: expected 2 column\(s\).*found 3 field\(s\)"):
        load_gene_expression(trailing_tab)

    # Quoted delimiters in CSV/TSV parse cleanly when widths match, and reject extra fields.
    quoted_csv_ok = tmp_path / "quoted_ok.csv"
    quoted_csv_ok.write_text(
        'gene_id,"note, info",TPM\n'
        'ENSG00000000001,"has, comma",12.5\n'
        'ENSG00000000002,plain,7.5\n'
    )
    ok_res = load_gene_expression(quoted_csv_ok)
    assert ok_res.df["value"].tolist() == [12.5, 7.5]

    quoted_csv_bad = tmp_path / "quoted_bad.csv"
    quoted_csv_bad.write_text(
        'gene_id,"note, info",TPM\n'
        'ENSG00000000001,"has, comma",12.5,99.0\n'
    )
    with pytest.raises(ValueError, match=r"line 2: expected 3 column\(s\).*found 4 field\(s\)"):
        load_gene_expression(quoted_csv_bad)

    quoted_tsv_ok = tmp_path / "quoted_ok.tsv"
    quoted_tsv_ok.write_text(
        'gene_id\tnote\tTPM\n'
        'ENSG00000000001\t"has\ttab"\t12.5\n'
    )
    assert load_gene_expression(quoted_tsv_ok).df["value"].tolist() == [12.5]

    quoted_tsv_bad = tmp_path / "quoted_bad.tsv"
    quoted_tsv_bad.write_text(
        'gene_id\t"note, info"\tTPM\n'
        'ENSG00000000001\t"a,b"\t12.5\t99.0\n'
    )
    with pytest.raises(ValueError, match=r"line 2: expected 3 column\(s\).*found 4 field\(s\)"):
        load_gene_expression(quoted_tsv_bad)

    # Compressed malformed inputs (.gz, .bz2, .xz) are rejected identically.
    gz_bad = tmp_path / "bad.csv.gz"
    with gzip.open(gz_bad, "wt", encoding="utf-8") as fh:
        fh.write("gene_id,TPM\nENSG00000000001,12,98\n")
    with pytest.raises(ValueError, match=r"line 2: expected 2 column\(s\).*found 3 field\(s\)"):
        load_gene_expression(gz_bad)

    bz2_bad = tmp_path / "bad.tsv.bz2"
    with bz2.open(bz2_bad, "wt", encoding="utf-8") as fh:
        fh.write("gene_id\tTPM\nENSG00000000001\t12\nENSG00000000002\t7\t19\n")
    with pytest.raises(ValueError, match=r"line 3: expected 2 column\(s\).*found 3 field\(s\)"):
        load_gene_expression(bz2_bad)


def test_cufflinks_fpkm_tracking_status_filtering_symbols_and_isoform_rollup_924(tmp_path):
    from topiary.rna import load_cufflinks_dataframe, load_expression
    from .data import data_path

    # Synthetic isoforms.fpkm_tracking covering OK, LOWDATA, FAIL, HIDATA, "-", and multi-isoform sum.
    iso_path = tmp_path / "isoforms.fpkm_tracking"
    iso_path.write_text(
        "tracking_id\tclass_code\tnearest_ref_id\tgene_id\tgene_short_name\ttss_id\t"
        "locus\tlength\tcoverage\tFPKM\tFPKM_conf_lo\tFPKM_conf_hi\tFPKM_status\n"
        "ENST00000000001\t-\t-\tENSG000001\tTP53\t-\tchr17:1-100\t1000\t10\t3.5\t2\t5\tOK\n"
        "ENST00000000002\t-\t-\tENSG000001\tTP53\t-\tchr17:1-100\t800\t5\t6.5\t4\t9\tOK\n"
        "ENST00000000003\t-\t-\tENSG000001\tTP53\t-\tchr17:1-100\t800\t5\t999.0\t0\t0\tFAIL\n"
        "ENST00000000004\t-\t-\tENSG000002\tKRAS\t-\tchr12:1-100\t900\t5\t500.0\t0\t0\tHIDATA\n"
        "ENST00000000005\t-\t-\tENSG000003\t-\t-\tchr1:1-100\t500\t1\t1.25\t0\t2\tLOWDATA\n"
    )
    iso_res = load_gene_expression(iso_path, require_unit="fpkm")
    assert iso_res.source_format == "cufflinks"
    assert iso_res.unit == "fpkm"
    assert iso_res.rolled_up_from_transcripts is True
    assert iso_res.id_column == "tracking_id"
    assert iso_res.df.to_dict("records") == [
        {"gene_id": "ENSG000001", "gene_symbol": "TP53", "value": 10.0},
        {"gene_id": "ENSG000003", "gene_symbol": "", "value": 1.25},
    ]

    # Twin conformance on real genes.fpkm_tracking fixture against load_cufflinks_dataframe & load_expression.
    genes_path = data_path("genes.fpkm_tracking")
    genes_res = load_gene_expression(genes_path, require_unit="fpkm")
    assert genes_res.source_format == "cufflinks"
    assert genes_res.rolled_up_from_transcripts is False
    cuff_df = load_cufflinks_dataframe(genes_path)
    expr_df = load_expression(genes_path)
    assert dict(zip(genes_res.df["gene_id"], genes_res.df["value"])) == pytest.approx(
        dict(zip(cuff_df["id"], cuff_df["fpkm"]))
    )
    assert dict(zip(genes_res.df["gene_id"], genes_res.df["value"])) == pytest.approx(
        dict(zip(expr_df["tracking_id"], expr_df["FPKM"]))
    )
    by_gene_sym = dict(zip(genes_res.df["gene_id"], genes_res.df["gene_symbol"]))
    assert by_gene_sym["ENSG00000240361"] == "OR4G11P"
    assert by_gene_sym["CUFF.5"] == ""  # "-" treated as missing
    assert "CUFF.6" not in by_gene_sym  # FAIL dropped
    assert "CUFF.8" not in by_gene_sym  # HIDATA dropped
    assert "CUFF.7" in by_gene_sym  # LOWDATA retained

    # Real isoforms.fpkm_tracking fixture rolls up isoforms additively and drops FAIL.
    iso_fixture = data_path("isoforms.fpkm_tracking")
    iso_fixture_res = load_gene_expression(iso_fixture, require_unit="fpkm")
    assert iso_fixture_res.source_format == "cufflinks"
    assert iso_fixture_res.rolled_up_from_transcripts is True
    iso_by_gene = {
        r["gene_id"]: (r["gene_symbol"], r["value"])
        for r in iso_fixture_res.df.to_dict("records")
    }
    assert "CUFF.38259" not in iso_by_gene  # FAIL dropped
    assert iso_by_gene["CUFF.1"] == ("FAM138A", pytest.approx(0.0222016))
    assert iso_by_gene["CUFF.7604"] == ("", pytest.approx(0.194033))
