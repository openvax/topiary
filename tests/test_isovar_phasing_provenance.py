"""Offline regression tests for Isovar 1.104/1.105 RNA phasing and completeness provenance (#648)."""

from __future__ import annotations

from pathlib import Path

import pysam
import pytest
from pyensembl import Genome
from pyensembl.species import find_species_by_name
from varcode import GermlineContext, Variant, VariantCollection

from topiary import (
    describe_isovar_result,
    fragment_from_isovar_result,
    fragments_from_variants,
    read_fragments,
    write_fragments,
)


@pytest.fixture
def synthetic_rna_phasing_fixture(tmp_path: Path):
    """Single-exon coding transcript + BAM carrying somatic, co-somatic, and germline SNVs in cis."""
    import isovar

    cds_codons = 15  # ATG + 14*GCC = 45 bp CDS; stop TAA at 45..48
    ref_seq = "C" * 12 + "ATG" + "GCC" * (cds_codons - 1) + "TAA" + "G" * 12
    attrs = (
        'gene_id "G1"; gene_name "GENE1"; transcript_id "T1"; protein_id "P1"; '
        'gene_biotype "protein_coding"; transcript_biotype "protein_coding";'
    )
    gtf = tmp_path / "ref.gtf"
    gtf.write_text(
        f'1\ttest\tgene\t100\t{99 + len(ref_seq)}\t.\t+\t.\t{attrs}\n'
        f'1\ttest\ttranscript\t100\t{99 + len(ref_seq)}\t.\t+\t.\t{attrs}\n'
        f'1\ttest\texon\t100\t{99 + len(ref_seq)}\t.\t+\t.\t{attrs} exon_id "E1"; exon_number "1";\n'
        f'1\ttest\tCDS\t112\t{112 + cds_codons * 3 - 1}\t.\t+\t0\t{attrs} exon_number "1";\n'
        f'1\ttest\tstart_codon\t112\t114\t.\t+\t0\t{attrs} exon_number "1";\n'
        f'1\ttest\tstop_codon\t{112 + cds_codons * 3}\t{112 + cds_codons * 3 + 2}\t.\t+\t0\t{attrs} exon_number "1";\n'
    )
    tx_fa = tmp_path / "tx.fa"
    tx_fa.write_text(">T1\n" + ref_seq + "\n")
    pep_fa = tmp_path / "pep.fa"
    pep_fa.write_text(">P1\n" + "M" + "A" * (cds_codons - 1) + "\n")
    genome = Genome(
        "test_asm",
        "test_ann",
        "1",
        gtf_path_or_url=str(gtf),
        transcript_fasta_paths_or_urls=[str(tx_fa)],
        protein_fasta_paths_or_urls=[str(pep_fa)],
        cache_directory_path=str(tmp_path),
    )
    genome.species = find_species_by_name("homo_sapiens")
    genome.index()

    # Codons (1-based genomic start = 112):
    # - AA 3 (codon 4, genomic 121..123 = GCC): germline 1:122 C>T (GTC = Val)
    # - AA 6 (codon 7, genomic 130..132 = GCC): somatic1 1:131 C>T (GTC = Val)
    # - AA 9 (codon 10, genomic 139..141 = GCC): somatic2 1:140 C>T (GTC = Val)
    chars = list(ref_seq)
    for pos in (122, 131, 140):
        idx = pos - 100
        assert chars[idx] == "C"
        chars[idx] = "T"
    alt_read_seq = "".join(chars)

    bam_path = tmp_path / "reads.bam"
    with pysam.AlignmentFile(bam_path, "wb", header={"SQ": [{"SN": "1", "LN": 1000}]}) as bam:
        for i in range(4):
            read = pysam.AlignedSegment(bam.header)
            read.query_name = f"frag{i}"
            read.query_sequence = alt_read_seq
            read.reference_id = 0
            read.reference_start = 99
            read.cigarstring = f"{len(alt_read_seq)}M"
            read.mapping_quality = 60
            read.query_qualities = [30] * len(alt_read_seq)
            bam.write(read)
    pysam.index(str(bam_path))

    v_germline = Variant("1", 122, "C", "T", genome)
    v_somatic1 = Variant("1", 131, "C", "T", genome)
    v_somatic2 = Variant("1", 140, "C", "T", genome)
    creator = isovar.ProteinSequenceCreator(
        protein_sequence_length=25,
        variant_sequence_assembly=True,
        min_variant_sequence_coverage=2,
        max_transcript_mismatches=4,
    )
    try:
        yield dict(
            genome=genome,
            bam_path=bam_path,
            v_germline=v_germline,
            v_somatic1=v_somatic1,
            v_somatic2=v_somatic2,
            creator=creator,
        )
    finally:
        genome.close()


def test_isovar_rna_fragments_carry_completeness_germline_and_phasing_provenance(
    synthetic_rna_phasing_fixture, tmp_path: Path,
):
    import isovar

    fx = synthetic_rna_phasing_fixture
    somatic_pair = VariantCollection([fx["v_somatic1"], fx["v_somatic2"]])
    germline_ctx = GermlineContext.from_variants(VariantCollection([fx["v_germline"]]))

    with pysam.AlignmentFile(fx["bam_path"], "rb") as bam:
        results = isovar.run_isovar(
            somatic_pair,
            bam,
            protein_sequence_creator=fx["creator"],
            germline_variants=germline_ctx.variants,
        )
    assert len(results) == 2

    for res in results:
        desc = describe_isovar_result(res)
        frag = fragment_from_isovar_result(res)
        assert frag is not None
        assert desc["protein_completeness"] == "start_to_stop"
        assert frag.annotations["protein_completeness"] == "start_to_stop"
        assert desc["phased_germline_variants"] == [fx["v_germline"].short_description]
        assert frag.annotations["phased_germline_variants"] == [fx["v_germline"].short_description]
        assert len(desc["phased_co_somatic_variants"]) == 1
        assert frag.annotations["phased_co_somatic_variants"] == desc["phased_co_somatic_variants"]
        assert desc["unexplained_edit_count"] == 0
        assert frag.annotations["unexplained_edit_count"] == 0
        assert frag.germline_sequence is not None
        assert len(frag.germline_sequence) == len(frag.sequence)
        assert desc["germline_sequence"] == frag.germline_sequence
        assert frag.effective_baseline == frag.germline_sequence
        # Germline baseline carries germline V4 (1 V), whereas mutant carries V4 + somatic V7 + V10 (3 Vs).
        assert frag.sequence.count("V") == 3
        assert frag.germline_sequence.count("V") == 1

        # Round-trip through JSON and TSV fragment IO preserves germline_sequence and provenance.
        for ext in ("json", "tsv"):
            out_path = tmp_path / f"roundtrip_{res.variant.start}.{ext}"
            write_fragments([frag], out_path)
            restored, = read_fragments(out_path)
            assert restored.germline_sequence == frag.germline_sequence
            assert restored.annotations["protein_completeness"] == "start_to_stop"
            assert restored.annotations["phased_germline_variants"] == frag.annotations["phased_germline_variants"]
            assert restored.annotations["phased_co_somatic_variants"] == frag.annotations["phased_co_somatic_variants"]
            assert restored.annotations["unexplained_edit_count"] == 0


def test_fragments_from_variants_forwards_germline_on_rna_arm_and_rejects_duplicate(
    synthetic_rna_phasing_fixture,
):
    fx = synthetic_rna_phasing_fixture
    somatic_pair = VariantCollection([fx["v_somatic1"], fx["v_somatic2"]])
    germline_ctx = GermlineContext.from_variants(VariantCollection([fx["v_germline"]]))

    with pysam.AlignmentFile(fx["bam_path"], "rb") as bam:
        without_germline = fragments_from_variants(
            somatic_pair,
            bam,
            protein_sequence_creator=fx["creator"],
        )
    with pysam.AlignmentFile(fx["bam_path"], "rb") as bam:
        with_germline = fragments_from_variants(
            somatic_pair,
            bam,
            protein_sequence_creator=fx["creator"],
            germline=germline_ctx,
        )

    assert len(without_germline) == 2 and len(with_germline) == 2
    assert all(f.annotations["unexplained_edit_count"] == 1 for f in without_germline)
    assert all(f.annotations["phased_germline_variants"] == [] for f in without_germline)
    assert all(f.annotations["unexplained_edit_count"] == 0 for f in with_germline)
    assert all(
        f.annotations["phased_germline_variants"] == [fx["v_germline"].short_description]
        for f in with_germline
    )
    assert all(f.germline_sequence is not None for f in with_germline)

    with pysam.AlignmentFile(fx["bam_path"], "rb") as bam:
        with pytest.raises(ValueError, match="either germline or germline_variants"):
            fragments_from_variants(
                somatic_pair,
                bam,
                protein_sequence_creator=fx["creator"],
                germline=germline_ctx,
                germline_variants=germline_ctx.variants,
            )
