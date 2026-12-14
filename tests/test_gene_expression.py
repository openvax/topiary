"""Tests for unit-typed load_gene_expression() and transcript-to-gene TPM roll-up (#693)."""

import gzip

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
