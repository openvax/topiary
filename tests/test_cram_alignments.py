"""Offline CRAM RNA alignment tests for Topiary's Python API and CLI (#735)."""

from pathlib import Path
import shutil

from mhctools import RandomBindingPredictor
from pyensembl import Genome
import pysam
import pytest
from varcode import Variant, VariantCollection

from topiary import fragments_from_variants, reconstruct_isovar_fragments
from topiary.cli.args import CommandLineError, _validate_input_modes, create_arg_parser
from topiary.cli.targets import run_unified_target_pipeline, validate_target_space_args


def _build_detached_cram_fixture(tmp_path: Path):
    """Build a self-contained synthetic 1-gene Genome plus matching indexed BAM and detached CRAM.

    The CRAM is written against a temporary FASTA that is immediately deleted and
    moved to ``detached_ref.fa`` so ``@SQ UR:`` no longer resolves on disk; callers
    must pass ``reference_filename`` / ``--cram-reference`` to decode the CRAM.
    """
    # 120-bp single-exon CDS on chr1 (positions 101..220, 40 aa), plus 100 bp flanking sequence.
    flank_left = ("ACGT" * 25)  # 100 bp (1-based 1..100)
    # Codon 1 (ATG=M), codons 2..19 (GCT=A, ...), codon 20 (GAA=E -> AAA=K at pos 158),
    # codons 21..39, codon 40 (TAA=*).
    codons = [
        "ATG", "GCT", "AGC", "ATC", "CTG", "TTC", "GAG", "AAG", "CGT", "ACC",
        "GTG", "GAC", "CCG", "CAG", "AAC", "TGG", "TAC", "CAT", "TCG", "GAA",
        "ATG", "CGC", "TTC", "ATC", "CTG", "GGA", "ACC", "GTG", "GAC", "CCG",
        "CAG", "AAC", "TGG", "TAC", "CAT", "TCG", "GCT", "AGC", "CTG", "TAA",
    ]
    cdna = "".join(codons)
    assert len(cdna) == 120
    flank_right = ("TGCA" * 25)  # 100 bp (1-based 221..320)
    contig_seq = flank_left + cdna + flank_right

    # Mutation at 1-based genomic pos 158 (first base of 0-based codon 19: GAA -> AAA, p.E20K).
    mut_pos = 100 + 19 * 3 + 1  # 158
    assert contig_seq[mut_pos - 1] == "G"
    mut_cdna = cdna[: 19 * 3] + "A" + cdna[19 * 3 + 1 :]

    # Translate reference protein (39 aa before stop codon).
    table = {
        "ATG": "M", "GCT": "A", "AGC": "S", "ATC": "I", "CTG": "L", "TTC": "F",
        "GAG": "E", "AAG": "K", "CGT": "R", "ACC": "T", "GTG": "V", "GAC": "D",
        "CCG": "P", "CAG": "Q", "AAC": "N", "TGG": "W", "TAC": "Y", "CAT": "H",
        "TCG": "S", "GAA": "E", "CGC": "R", "GGA": "G",
    }
    ref_prot = "".join(table[c] for c in codons[:-1])

    ref_dir = tmp_path / "genome_ref"
    ref_dir.mkdir()
    gtf_path = ref_dir / "tiny.gtf"
    cdna_path = ref_dir / "tiny.cdna.fa"
    pep_path = ref_dir / "tiny.pep.fa"
    gtf_lines = [
        '1\ttest\tgene\t101\t220\t.\t+\t.\tgene_id "ENSG00000000001"; gene_name "TINY1"; gene_biotype "protein_coding";',
        '1\ttest\ttranscript\t101\t220\t.\t+\t.\tgene_id "ENSG00000000001"; transcript_id "ENST00000000001"; gene_name "TINY1"; transcript_name "TINY1-201"; gene_biotype "protein_coding"; transcript_biotype "protein_coding";',
        '1\ttest\texon\t101\t220\t.\t+\t.\tgene_id "ENSG00000000001"; transcript_id "ENST00000000001"; exon_number "1"; exon_id "ENSE00000000001";',
        '1\ttest\tCDS\t101\t217\t.\t+\t0\tgene_id "ENSG00000000001"; transcript_id "ENST00000000001"; protein_id "ENSP00000000001";',
        '1\ttest\tstart_codon\t101\t103\t.\t+\t0\tgene_id "ENSG00000000001"; transcript_id "ENST00000000001";',
        '1\ttest\tstop_codon\t218\t220\t.\t+\t0\tgene_id "ENSG00000000001"; transcript_id "ENST00000000001";',
    ]
    gtf_path.write_text("\n".join(gtf_lines) + "\n")
    cdna_path.write_text(f">ENST00000000001\n{cdna}\n")
    pep_path.write_text(f">ENSP00000000001 transcript:ENST00000000001\n{ref_prot}\n")

    genome = Genome(
        reference_name="TINY_CRAM_TEST",
        annotation_name="tiny",
        gtf_path_or_url=str(gtf_path),
        transcript_fasta_paths_or_urls=[str(cdna_path)],
        protein_fasta_paths_or_urls=[str(pep_path)],
        cache_directory_path=str(ref_dir / "cache"),
    )
    genome.index()

    # Write temporary FASTA for CRAM creation, then relocate it to break @SQ UR:.
    orig_fasta = tmp_path / "original_location.fa"
    orig_fasta.write_text(f">1\n{contig_seq}\n>2\nACGTACGT\n")
    pysam.faidx(str(orig_fasta))

    header = {"HD": {"VN": "1.6", "SO": "coordinate"},
              "SQ": [{"SN": "1", "LN": len(contig_seq)}, {"SN": "2", "LN": 8}]}
    bam_path = tmp_path / "tumor.bam"
    cram_path = tmp_path / "tumor.cram"

    def _write_reads(handle):
        for i in range(12):
            seg = pysam.AlignedSegment(handle.header)
            seg.query_name = f"alt_read_{i}"
            seg.query_sequence = mut_cdna
            seg.flag = 0
            seg.reference_id = 0
            seg.reference_start = 100  # 0-based start of exon (1-based 101)
            seg.mapping_quality = 60
            seg.cigar = [(0, len(mut_cdna))]
            seg.query_qualities = pysam.qualitystring_to_array("I" * len(mut_cdna))
            handle.write(seg)

    with pysam.AlignmentFile(str(bam_path), "wb", header=header) as bam_out:
        _write_reads(bam_out)
    pysam.index(str(bam_path))

    with pysam.AlignmentFile(
        str(cram_path), "wc", header=header, reference_filename=str(orig_fasta),
    ) as cram_out:
        _write_reads(cram_out)
    pysam.index(str(cram_path))

    detached_fasta = tmp_path / "detached_ref.fa"
    shutil.move(str(orig_fasta), str(detached_fasta))
    shutil.move(str(orig_fasta) + ".fai", str(detached_fasta) + ".fai")
    assert not orig_fasta.exists()

    from .conftest import register_temp_genome

    register_temp_genome(genome)
    variant = Variant("1", mut_pos, "G", "A", genome=genome)
    variants = VariantCollection([variant])
    return variants, bam_path, cram_path, detached_fasta


@pytest.fixture
def detached_cram_fixture(tmp_path: Path):
    variants, bam_path, cram_path, detached_fasta = _build_detached_cram_fixture(tmp_path)
    try:
        yield variants, bam_path, cram_path, detached_fasta
    finally:
        variants[0].genome.db.close()


def test_cram_alignments_work_across_python_api_and_cli(
    tmp_path, monkeypatch, detached_cram_fixture,
):
    """Detached CRAM + reference FASTA matches BAM across API, workers=2, reconstruct, and CLI."""
    monkeypatch.setenv("REF_PATH", "")
    monkeypatch.setenv("REF_CACHE", "")

    variants, bam_path, cram_path, ref_fasta = detached_cram_fixture

    # Confirm the old "rb" open without reference_filename cannot decode the detached CRAM
    # (htslib either raises or yields zero reads on the broken @SQ UR: path).
    try:
        with pysam.AlignmentFile(str(cram_path), "rb") as bad:
            decoded_without_ref = list(bad.fetch())
    except (OSError, ValueError):
        decoded_without_ref = []
    assert decoded_without_ref == []

    # Baseline from BAM.
    bam_frags = fragments_from_variants(
        variants, alignment_file=bam_path, sample_name="PT01",
    )
    assert len(bam_frags) == 1
    assert "K" in bam_frags[0].sequence
    assert bam_frags[0].n_rna_alt_reads == 12

    # 1. fragments_from_variants with CRAM path + reference_filename (serial).
    cram_frags = fragments_from_variants(
        variants,
        alignment_file=cram_path,
        reference_filename=ref_fasta,
        sample_name="PT01",
    )
    assert len(cram_frags) == 1
    assert cram_frags[0].sequence == bam_frags[0].sequence
    assert cram_frags[0].n_rna_alt_reads == bam_frags[0].n_rna_alt_reads
    assert cram_frags[0].target_intervals == bam_frags[0].target_intervals

    # 2. fragments_from_variants with CRAM path + reference_filename + num_workers=2.
    cram_mp_frags = fragments_from_variants(
        variants,
        alignment_file=cram_path,
        reference_filename=ref_fasta,
        sample_name="PT01",
        num_workers=2,
    )
    assert len(cram_mp_frags) == 1
    assert cram_mp_frags[0].sequence == bam_frags[0].sequence
    assert cram_mp_frags[0].n_rna_alt_reads == 12

    # 3. fragments_from_variants with an already-open CRAM AlignmentFile.
    with pysam.AlignmentFile(str(cram_path), "rc", reference_filename=str(ref_fasta)) as cram_handle:
        cram_open_frags = fragments_from_variants(
            variants, alignment_file=cram_handle, sample_name="PT01",
        )
    assert len(cram_open_frags) == 1
    assert cram_open_frags[0].sequence == bam_frags[0].sequence

    # 4. reconstruct_isovar_fragments with CRAM path + reference_filename matches BAM.
    recon_bam_frags = reconstruct_isovar_fragments(
        sample_name="PT01",
        alignment_file=bam_path,
        variants=variants,
    )
    recon_frags = reconstruct_isovar_fragments(
        sample_name="PT01",
        alignment_file=cram_path,
        reference_filename=ref_fasta,
        variants=variants,
    )
    assert len(recon_frags) == len(recon_bam_frags) == 1
    assert recon_frags[0].sequence == recon_bam_frags[0].sequence
    assert bam_frags[0].sequence in recon_frags[0].sequence
    assert (
        recon_frags[0].n_rna_alt_reads_supporting_protein_sequence
        == recon_bam_frags[0].n_rna_alt_reads_supporting_protein_sequence
        == 12
    )

    # 5. CLI --bam <cram> --cram-reference <ref.fa> matches --bam <bam>.
    from topiary import TopiaryPredictor

    predictor = TopiaryPredictor(
        models=RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[9]),
        only_novel_epitopes=False,
    )
    cram_out_frags = tmp_path / "cram-frags.tsv"
    bam_out_frags = tmp_path / "bam-frags.tsv"
    parser = create_arg_parser()
    cram_args = parser.parse_args([
        "--bam", str(cram_path),
        "--cram-reference", str(ref_fasta),
        "--sample-name", "PT01",
        "--output-fragments", str(cram_out_frags),
    ])
    bam_args = parser.parse_args([
        "--bam", str(bam_path),
        "--cram-reference", str(ref_fasta),  # tolerated harmlessly on BAM too
        "--sample-name", "PT01",
        "--output-fragments", str(bam_out_frags),
    ])
    cram_df = run_unified_target_pipeline(
        cram_args,
        predictor=predictor,
        filter_by=None,
        sort_by=None,
        sort_direction="auto",
        variants=variants,
    )
    bam_df = run_unified_target_pipeline(
        bam_args,
        predictor=predictor,
        filter_by=None,
        sort_by=None,
        sort_direction="auto",
        variants=variants,
    )
    assert len(cram_df) == len(bam_df) > 0
    assert cram_df["peptide"].tolist() == bam_df["peptide"].tolist()
    assert cram_out_frags.exists()

    # 6. reconstruct_isovar_fragments with path-based CRAM + isoform_targets opens via
    # isovar.alignment_open (since reconstruct_antigen_isoforms requires an open handle).
    from isovar.antigen_isoforms import IsoformTarget
    from isovar.fusion import FusionReference

    tx = variants[0].genome.transcript_by_id("ENST00000000001")
    isoform_target = IsoformTarget(
        gene_id="ENSG00000000001",
        gene_name="TINY1",
        reference=FusionReference(
            transcript_id="ENST00000000001",
            reference_name="TINY_CRAM_TEST",
            annotation="tiny",
            contig="1",
            strand="+",
            exons=((100, 220),),
            sequence=tx.sequence,
            cds_start=0,
            cds_end=len(tx.sequence),
        ),
    )
    iso_bam_frags = reconstruct_isovar_fragments(
        sample_name="PT01",
        alignment_file=bam_path,
        isoform_targets=[isoform_target],
    )
    iso_cram_frags = reconstruct_isovar_fragments(
        sample_name="PT01",
        alignment_file=cram_path,
        reference_filename=ref_fasta,
        isoform_targets=[isoform_target],
    )
    assert len(iso_cram_frags) == len(iso_bam_frags) >= 1
    assert [f.sequence for f in iso_cram_frags] == [f.sequence for f in iso_bam_frags]

    # 7. Auto-resolution via installed genome.genome_fasta_path works without --cram-reference.
    monkeypatch.setattr(
        type(variants[0].genome),
        "genome_fasta_path",
        property(lambda self: str(ref_fasta)),
    )
    auto_frags = fragments_from_variants(
        variants, alignment_file=cram_path, sample_name="PT01",
    )
    assert len(auto_frags) == 1
    assert auto_frags[0].sequence == bam_frags[0].sequence
    auto_args = parser.parse_args(["--bam", str(cram_path), "--sample-name", "PT01"])
    auto_df = run_unified_target_pipeline(
        auto_args,
        predictor=predictor,
        filter_by=None,
        sort_by=None,
        sort_direction="auto",
        variants=variants,
    )
    assert auto_df["peptide"].tolist() == bam_df["peptide"].tolist()


def test_cli_normal_cram_uses_its_own_reference_and_preserves_tumor(
    tmp_path, monkeypatch, detached_cram_fixture,
):
    import topiary.cli.args as cli
    from topiary.cli.script import main
    from topiary import read_fragments, read_tsv

    monkeypatch.setenv("REF_PATH", "")
    monkeypatch.setenv("REF_CACHE", "")
    variants, tumor, control, reference = detached_cram_fixture
    monkeypatch.setattr(cli, "variant_collection_from_args", lambda args: variants)
    table, fragments = tmp_path / "rows.tsv.gz", tmp_path / "fragments.tsv"
    assert main([
        "--variant", "1", "158", "G", "A", "--bam", str(tumor),
        "--normal-bam", str(control), "--normal-cram-reference", str(reference),
        "--mhc-predictor", "random", "--mhc-alleles", "HLA-A*02:01", "--mhc-epitope-lengths", "9",
        "--output-csv", str(table), "--output-fragments", str(fragments),
    ]) == 0
    fragment, = read_fragments(fragments)
    frame = read_tsv(table).df
    # The observed sequence spans 39 residues. Nine of its 31 windows cover E20K.
    assert sorted(frame.peptide_offset) == list(range(31))
    assert sorted(frame.loc[frame.contains_mutant_residues, "peptide_offset"]) == list(range(11, 20))
    assert frame.n_rna_alt_reads.eq(12).all()
    for name, value in dict(normal_rna_source=control.name, normal_rna_status="alt_observed",
                            num_normal_alt_reads=12, num_normal_ref_reads=0, num_normal_other_reads=0).items():
        assert fragment.annotations[name] == value
        assert frame[name].eq(value).all()


def test_normal_bam_requires_tumor_and_control_reference_requires_control():
    parser = create_arg_parser()
    for flag in ("--normal-bam", "--normal-cram-reference"):
        with pytest.raises(SystemExit):
            parser.parse_args([flag, "first", flag, "second"])
    for flags, message in [
        (["--normal-bam", "control.bam"], "--normal-bam requires --bam"),
        (["--bam", "tumor.bam", "--normal-bam", "control.bam"], "--normal-bam requires genomic variants"),
        (["--normal-cram-reference", "ref.fa"], "--normal-cram-reference requires --normal-bam"),
    ]:
        with pytest.raises(ValueError, match=message):
            validate_target_space_args(parser.parse_args(flags))
    with pytest.raises(ValueError, match="normal_cram_reference requires normal_bam"):
        fragments_from_variants([], alignment_file="tumor.bam", normal_cram_reference="ref.fa")
    with pytest.raises(TypeError, match="normal_bam"):
        fragments_from_variants([], normal_bam="control.bam")


def test_cram_reference_validation_fails_loudly(tmp_path):
    """Misplaced --cram-reference / reference_filename raises clear errors."""
    ref_fa = tmp_path / "ref.fa"
    ref_fa.write_text(">1\nACGT\n")

    parser = create_arg_parser()

    # CLI: --cram-reference without --bam fails validation.
    args = parser.parse_args(["--cram-reference", str(ref_fa)])
    with pytest.raises(ValueError, match="--cram-reference requires --bam"):
        validate_target_space_args(args)

    # CLI: --cram-reference combined with --input-isovar fails validation.
    args_iso = parser.parse_args([
        "--input-isovar", "cand.json",
        "--bam", "tumor.cram",
        "--cram-reference", str(ref_fa),
    ])
    with pytest.raises(ValueError, match="--cram-reference"):
        validate_target_space_args(args_iso)

    # CLI: --cram-reference combined with direct sequence input fails validation.
    fasta = tmp_path / "pep.fa"
    fasta.write_text(">p1\nSIINFEKLAA\n")
    args_seq = parser.parse_args(["--fasta", str(fasta), "--cram-reference", str(ref_fa)])
    with pytest.raises(CommandLineError, match="--cram-reference"):
        _validate_input_modes(args_seq)

    # Python API: reference_filename without alignment_file fails loudly.
    with pytest.raises(TypeError, match="reference_filename"):
        fragments_from_variants([], reference_filename=ref_fa)

    with pytest.raises(TypeError, match="reference_filename requires alignment_file"):
        reconstruct_isovar_fragments(sample_name="PT01", reference_filename=ref_fa)

    # Conflicting reference_filename between top-level arg and run_isovar_kwargs fails loudly.
    with pytest.raises(ValueError, match="Conflicting reference_filename"):
        reconstruct_isovar_fragments(
            sample_name="PT01",
            alignment_file=tmp_path / "tumor.cram",
            reference_filename=ref_fa,
            run_isovar_kwargs={"reference_filename": tmp_path / "other.fa"},
        )


@pytest.mark.parametrize("start,end,total,status", [
    (140, 180, 12, "no_alt_reads"),
    (240, 280, 0, "no_usable_reads"),
])
def test_sv_scan_limit_and_completed_scan(detached_cram_fixture, start, end, total, status):
    from isovar import run_isovar
    from varcode import StructuralVariant

    from topiary import describe_isovar_result, fragments_from_isovar_result

    variants, bam, _, _ = detached_cram_fixture
    deletion = StructuralVariant("1", start, "DEL", end, genome=variants[0].genome)
    outcomes = []
    for cap in (1, 100_000):
        result, = run_isovar(
            variants=VariantCollection([deletion]), alignment_file=str(bam),
            sv_options={"max_scanned_records": cap},
        )
        assert not fragments_from_isovar_result(result)
        outcomes.append(describe_isovar_result(result))
    stopped, complete = outcomes
    assert stopped["status"] == "unassessed"
    assert stopped["sv_rna_budget_exceeded"] == "scanned_record_limit"
    assert stopped["sv_rna_budget"]["scanned_records"] == 1
    assert stopped["sv_path_rows"] == []
    assert "sv_rna_within_budget" in stopped["failed_filters"]
    assert complete["status"] == status
    assert complete["sv_rna_budget_exceeded"] is None
    assert complete["sv_rna_budget"]["scanned_records"] > 1
    assert complete["sv_path_rows"]
    assert all(row["row_type"] == "status" for row in complete["sv_path_rows"])
    for unit in ("reads", "fragments"):
        for category in ("total", "alt", "ref", "other"):
            key = f"num_{category}_{unit}"
            assert stopped[key] is None
            # The reads span 101..220 with another change at position 158.
            # They support neither the deletion nor its intact reference.
            assert complete[key] == (total if category in ("total", "other") else 0)


def test_sv_evidence_guide_mixed_variants(detached_cram_fixture):
    from varcode import StructuralVariant

    variants, bam, _, _ = detached_cram_fixture
    deletion = StructuralVariant("1", 140, "DEL", 180, genome=variants[0].genome)
    example = (Path(__file__).parents[1] / "docs/sv-interest.md").read_text()
    snippets = [block.split("```", 1)[0] for block in example.split("```python\n")[1:]]
    scope = {"variants": VariantCollection([variants[0], deletion]), "bam": bam}
    for snippet in snippets:
        exec(snippet, scope)
    assert sorted(row["rna_status"] for row in scope["rows"]) == ["no_alt_reads", "passing"]
    assert [f.sequence for f in scope["products"]] == [f.sequence for f in scope["fragments"]]
    assert sorted(row["status"] for row in scope["outcomes"]) == ["no_alt_reads", "passing"]
    assert len(scope["fragments"]) == 1
