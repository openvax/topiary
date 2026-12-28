"""Offline tests for Isovar 2.7/2.8 flagstat library_counts RPM/FPM propagation (#740)."""

from __future__ import annotations

from pathlib import Path

from mhctools import RandomBindingPredictor
import pysam
import pytest
from varcode import Variant, VariantCollection

from topiary import (
    TopiaryPredictor,
    describe_isovar_result,
    fragments_from_isovar,
    fragments_from_variants,
    read_fragments,
    reconstruct_isovar_fragments,
    write_fragments,
)


@pytest.fixture
def bam_with_unmapped_reads(tmp_path: Path):
    """Build a synthetic single-gene Genome and BAM with 12 mapped alt reads + 8 unmapped reads.

    Having N_total=20 != N_aligned=12 verifies that Topiary preserves Isovar's
    distinct N_total and N_aligned RPM/FPM denominators without conflating them.
    """
    from pyensembl import Genome

    flank_left = "ACGT" * 25
    codons = [
        "ATG", "GCT", "AGC", "ATC", "CTG", "TTC", "GAG", "AAG", "CGT", "ACC",
        "GTG", "GAC", "CCG", "CAG", "AAC", "TGG", "TAC", "CAT", "TCG", "GAA",
        "ATG", "CGC", "TTC", "ATC", "CTG", "GGA", "ACC", "GTG", "GAC", "CCG",
        "CAG", "AAC", "TGG", "TAC", "CAT", "TCG", "GCT", "AGC", "CTG", "TAA",
    ]
    cdna = "".join(codons)
    contig_seq = flank_left + cdna + ("TGCA" * 25)
    mut_pos = 100 + 19 * 3 + 1  # 158 (GAA -> AAA, p.E20K)
    mut_cdna = cdna[: 19 * 3] + "A" + cdna[19 * 3 + 1 :]
    table = {
        "ATG": "M", "GCT": "A", "AGC": "S", "ATC": "I", "CTG": "L", "TTC": "F",
        "GAG": "E", "AAG": "K", "CGT": "R", "ACC": "T", "GTG": "V", "GAC": "D",
        "CCG": "P", "CAG": "Q", "AAC": "N", "TGG": "W", "TAC": "Y", "CAT": "H",
        "TCG": "S", "GAA": "E", "CGC": "R", "GGA": "G",
    }
    ref_prot = "".join(table[c] for c in codons[:-1])

    ref_dir = tmp_path / "libcounts_ref"
    ref_dir.mkdir()
    gtf_path = ref_dir / "tiny.gtf"
    cdna_path = ref_dir / "tiny.cdna.fa"
    pep_path = ref_dir / "tiny.pep.fa"
    gtf_path.write_text(
        "\n".join([
            '1\ttest\tgene\t101\t220\t.\t+\t.\tgene_id "ENSG00000000001"; gene_name "TINY1"; gene_biotype "protein_coding";',
            '1\ttest\ttranscript\t101\t220\t.\t+\t.\tgene_id "ENSG00000000001"; transcript_id "ENST00000000001"; gene_name "TINY1"; transcript_name "TINY1-201"; gene_biotype "protein_coding"; transcript_biotype "protein_coding";',
            '1\ttest\texon\t101\t220\t.\t+\t.\tgene_id "ENSG00000000001"; transcript_id "ENST00000000001"; exon_number "1"; exon_id "ENSE00000000001";',
            '1\ttest\tCDS\t101\t217\t.\t+\t0\tgene_id "ENSG00000000001"; transcript_id "ENST00000000001"; protein_id "ENSP00000000001";',
            '1\ttest\tstart_codon\t101\t103\t.\t+\t0\tgene_id "ENSG00000000001"; transcript_id "ENST00000000001";',
            '1\ttest\tstop_codon\t218\t220\t.\t+\t0\tgene_id "ENSG00000000001"; transcript_id "ENST00000000001";',
        ])
        + "\n"
    )
    cdna_path.write_text(f">ENST00000000001\n{cdna}\n")
    pep_path.write_text(f">ENSP00000000001 transcript:ENST00000000001\n{ref_prot}\n")

    genome = Genome(
        reference_name="TINY_LIBCOUNTS_TEST",
        annotation_name="tiny",
        gtf_path_or_url=str(gtf_path),
        transcript_fasta_paths_or_urls=[str(cdna_path)],
        protein_fasta_paths_or_urls=[str(pep_path)],
        cache_directory_path=str(ref_dir / "cache"),
    )
    genome.index()

    header = {
        "HD": {"VN": "1.6", "SO": "coordinate"},
        "SQ": [{"SN": "1", "LN": len(contig_seq)}],
    }
    bam_path = tmp_path / "tumor.bam"
    with pysam.AlignmentFile(str(bam_path), "wb", header=header) as bam_out:
        for i in range(12):
            seg = pysam.AlignedSegment(bam_out.header)
            seg.query_name = f"alt_read_{i}"
            seg.query_sequence = mut_cdna
            seg.flag = 0
            seg.reference_id = 0
            seg.reference_start = 100
            seg.mapping_quality = 60
            seg.cigar = [(0, len(mut_cdna))]
            seg.query_qualities = pysam.qualitystring_to_array("I" * len(mut_cdna))
            bam_out.write(seg)
        for i in range(8):
            unmapped = pysam.AlignedSegment(bam_out.header)
            unmapped.query_name = f"unmapped_read_{i}"
            unmapped.query_sequence = "A" * 60
            unmapped.flag = 4  # unmapped single-end primary
            unmapped.reference_id = -1
            unmapped.reference_start = -1
            unmapped.mapping_quality = 0
            unmapped.query_qualities = pysam.qualitystring_to_array("I" * 60)
            bam_out.write(unmapped)
    pysam.index(str(bam_path))

    variant = Variant("1", mut_pos, "G", "A", genome=genome)
    try:
        yield VariantCollection([variant]), bam_path
    finally:
        genome.db.close()


def test_isovar_flagstat_library_counts_propagate_across_all_doors_and_dsl(
    tmp_path, bam_with_unmapped_reads,
):
    """flagstat N_total vs N_aligned RPM/FPM agree across run_isovar, RNACandidateSet, TSV, and DSL."""
    import isovar

    variants, bam_path = bam_with_unmapped_reads
    counts = isovar.LibraryCounts.from_flagstat(bam_path, sample_id="PT01")
    assert counts.total_reads == 20
    assert counts.effective_aligned_reads == 12
    assert counts.unmapped_reads == 8

    # Door 1: fragments_from_variants(..., library_counts=counts)
    frags_direct = fragments_from_variants(
        variants,
        alignment_file=bam_path,
        sample_name="PT01",
        library_counts=counts,
    )
    assert len(frags_direct) == 1

    # Door 2: reconstruct_isovar_fragments(..., library_counts=counts)
    frags_reconstruct = reconstruct_isovar_fragments(
        sample_name="PT01",
        alignment_file=bam_path,
        variants=variants,
        library_counts=counts,
    )
    assert len(frags_reconstruct) == 1

    # Door 3: serialized RNACandidateSet -> fragments_from_isovar()
    cand_set = isovar.reconstruct_candidates(
        sample_id="PT01",
        source="isovar",
        alignment_file=bam_path,
        variants=variants,
        library_counts=counts,
    )
    cand_json = tmp_path / "cands.rna_candidates.json"
    isovar.write_rna_candidates(cand_set, cand_json)
    frags_loaded = fragments_from_isovar(cand_json)
    assert len(frags_loaded) == 1

    # All three doors must agree on N_total vs N_aligned RPM/FPM and denominator provenance.
    expected_total_rpm = 12 / 20 * 1_000_000.0
    expected_aligned_rpm = 12 / 12 * 1_000_000.0
    for frag in (frags_direct[0], frags_reconstruct[0], frags_loaded[0]):
        ann = frag.annotations
        assert ann["rna_reads_per_million"] == pytest.approx(expected_total_rpm)
        assert ann["rna_fragments_per_million"] == pytest.approx(expected_total_rpm)
        assert ann["rna_aligned_reads_per_million"] == pytest.approx(expected_aligned_rpm)
        assert ann["rna_aligned_fragments_per_million"] == pytest.approx(expected_aligned_rpm)
        assert ann["rna_reads_per_million"] != ann["rna_aligned_reads_per_million"]
        assert ann["rna_library_count_method"] == "flagstat"
        assert ann["rna_library_denominator_basis"] == "total"
        assert ann["rna_library_total_reads"] == 20
        assert ann["rna_library_aligned_reads"] == 12
        assert ann["rna_library_unmapped_reads"] == 8
        assert ann["rna_library_mapping_rate"] == pytest.approx(0.6)
        assert ann["rna_library_unmapped_records_unavailable"] is False

    # describe_isovar_result() also reports RPM/FPM when library_counts is attached.
    raw_results = isovar.run_isovar(variants, bam_path, library_counts=counts)
    described = describe_isovar_result(raw_results[0])
    assert described["rna_reads_per_million"] == pytest.approx(expected_total_rpm)
    assert described["rna_aligned_reads_per_million"] == pytest.approx(expected_aligned_rpm)
    assert described["rna_library_denominator_basis"] == "total"

    # Without library_counts, no spurious rna_*_per_million keys are emitted.
    frags_no_lc = fragments_from_variants(variants, alignment_file=bam_path, sample_name="PT01")
    assert "rna_reads_per_million" not in frags_no_lc[0].annotations
    assert "rna_library_denominator_basis" not in frags_no_lc[0].annotations

    # TSV round-trip preserves all normalization annotations.
    tsv_path = tmp_path / "frags.tsv"
    write_fragments(frags_direct, tsv_path)
    reloaded = read_fragments(tsv_path)
    assert reloaded[0].annotations["rna_reads_per_million"] == pytest.approx(expected_total_rpm)
    assert reloaded[0].annotations["rna_aligned_reads_per_million"] == pytest.approx(
        expected_aligned_rpm
    )
    assert reloaded[0].annotations["rna_library_denominator_basis"] == "total"

    # End-to-end prediction + DSL filtering reacts to rna_reads_per_million vs rna_aligned_reads_per_million.
    model = RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[9])
    kept = TopiaryPredictor(
        models=model,
        only_novel_epitopes=False,
        filter_by="rna_reads_per_million >= 500000",
    ).predict_from_fragments(frags_direct)
    dropped = TopiaryPredictor(
        models=model,
        only_novel_epitopes=False,
        filter_by="rna_reads_per_million >= 700000",
    ).predict_from_fragments(frags_direct)
    kept_aligned = TopiaryPredictor(
        models=model,
        only_novel_epitopes=False,
        filter_by="rna_aligned_reads_per_million >= 700000",
    ).predict_from_fragments(frags_direct)
    assert len(kept) > 0
    assert len(dropped) == 0
    assert len(kept_aligned) == len(kept)


def test_library_counts_validation_fails_loudly(bam_with_unmapped_reads):
    """Passing library_counts without alignment_file or with conflicting kwargs raises loudly."""
    import isovar

    _variants, bam_path = bam_with_unmapped_reads
    counts = isovar.LibraryCounts.from_flagstat(bam_path, sample_id="PT01")
    other = isovar.LibraryCounts.from_flagstat(bam_path, sample_id="PT02")

    with pytest.raises(TypeError, match="library_counts"):
        fragments_from_variants([], alignment_file=None, library_counts=counts)

    with pytest.raises(TypeError, match="library_counts requires alignment_file"):
        reconstruct_isovar_fragments(
            sample_name="PT01",
            alignment_file=None,
            library_counts=counts,
        )

    with pytest.raises(ValueError, match="Conflicting library_counts"):
        reconstruct_isovar_fragments(
            sample_name="PT01",
            alignment_file=bam_path,
            library_counts=counts,
            run_isovar_kwargs={"library_counts": other},
        )
