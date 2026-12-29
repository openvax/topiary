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


@pytest.mark.parametrize("rna", [False, True])
def test_cli_germline_scopes_and_exact_overlaps(synthetic_rna_phasing_fixture, tmp_path, monkeypatch, rna):
    import json
    import topiary.cli.args as cli
    from varcode import load_vcf
    from varcode.cli import germline_context_from_args
    from topiary.cli.script import main
    from topiary import read_tsv
    from .test_cli_variant_context_and_nearest_self import _write_vcf

    fx = synthetic_rna_phasing_fixture
    genome = fx["genome"]
    tumor = _write_vcf(tmp_path / "tumor.vcf", [
        "1\t131\t.\tC\tT\t.\tPASS\t.\tGT\t0/1", "1\t140\t.\tC\tT\t.\tPASS\t.\tGT\t0/1",
    ])
    normal = _write_vcf(tmp_path / "normal.vcf", ["1\t122\t.\tC\tT\t.\tPASS\t.\tGT\t1/1"], sample="N")
    calls = load_vcf(str(tumor), genome=genome)
    monkeypatch.setattr(cli, "variant_collection_from_args", lambda args: calls)
    output, fragments = tmp_path / "pred.tsv.gz", tmp_path / "fragments.tsv"
    base = ["--vcf", str(tumor), "--germline-vcf", str(normal), "--mhc-predictor", "random",
            "--mhc-alleles", "HLA-A*02:01", "--mhc-epitope-lengths", "9", "--output-csv", str(output)]
    if rna:
        base += ["--bam", str(fx["bam_path"])]

    def scan(*options):
        argv = base + list(options)
        args = cli.arg_parser.parse_args(argv)
        expected = germline_context_from_args(args, genome=genome, somatic_variants=calls)
        observed = cli._build_variant_context(args, calls)["germline"]
        assert set(observed.variants) == set(expected.variants)
        # The ordinary reference path and fragment export must agree.
        rows = cli.predict_epitopes_from_args(args)
        assert main(argv + ["--output-fragments", str(fragments)]) == 0
        saved = read_tsv(output).df
        assert sorted(rows.peptide) == sorted(saved.peptide)
        return saved, read_fragments(fragments)

    with pytest.warns(UserWarning, match="10000 bp"):
        default, _ = scan()
    with pytest.warns(UserWarning, match="with 0 bp"):
        zero, excluded = scan("--germline-window-bp", "0")
    full, included = scan("--germline-window-bp", "all")
    assessed, products = scan("--germline-window-bp", "all", "--translation-initiation")
    assert sorted(full.peptide) == sorted(assessed.peptide)
    assert [f.fragment_id for f in included] == [f.fragment_id for f in products]
    assert "initiation_assessments" not in assessed
    assert set(assessed.initiation_selection_status) == {
        f.annotations["initiation_selection_status"] for f in products
    }
    assert {p["source"] for f in products for p in f.annotations["initiation_assessments"]} == {
        "rna" if rna else "reference"
    }
    assert default.wt_peptide.tolist() == full.wt_peptide.tolist() != zero.wt_peptide.tolist()
    assert all(f.germline_sequence is None for f in excluded)
    assert all("V" in f.germline_sequence for f in included)
    if rna:
        assert full.peptide.tolist() == zero.peptide.tolist()
        assert all(json.loads(v) == [fx["v_germline"].short_description] for v in full.phased_germline_variants)
        assert all(json.loads(v) == [] for v in zero.phased_germline_variants)
    else:
        assert sorted(full.peptide) != sorted(zero.peptide)

    extra = tmp_path / "second.vcf"
    options = ["--germline-vcf", str(extra), "--germline-window-bp", "all", "--germline-overlap"]
    _write_vcf(extra, ["1\t131\t.\tC\tT\t.\tPASS\t.\tGT\t0/1"], sample="N")
    kept, _ = scan(*options, "keep")
    with pytest.warns(UserWarning, match="Dropping 1 exact"):
        dropped, _ = scan(*options, "drop")
    if rna:
        # Both phased calls share 15 residues. Only the first window for
        # the second call ends before its changed residue.
        assert len(kept) == 14
        flank, = kept.loc[~kept.contains_mutant_residues].itertuples()
        assert (flank.variant_start, flank.peptide_offset) == (140, 0)
    else:
        assert len(kept) == 6
    assert dropped.wt_peptide.tolist() == full.wt_peptide.tolist() != kept.wt_peptide.tolist()
    with pytest.raises(ValueError, match="1 exact somatic/germline overlap"):
        cli.predict_epitopes_from_args(cli.arg_parser.parse_args(base + options + ["error"]))
    _write_vcf(extra, ["1\t131\t.\tC\tA\t.\tPASS\t.\tGT\t0/1"], sample="N")
    distinct, _ = scan(*options, "error")
    assert set(distinct.variant) == set(full.variant)


def test_normal_rna_keeps_per_locus_counts_when_fallback_merges_cis_snvs(synthetic_rna_phasing_fixture, tmp_path):
    from varcode import load_vcf, VCFPhaseResolver
    from topiary import TopiaryPredictor, TopiaryResult, read_tsv
    from .test_cli_variant_context_and_nearest_self import _write_vcf
    from .test_protein_fallback import ProteinModel

    fx = synthetic_rna_phasing_fixture
    vcf = _write_vcf(tmp_path / "phased.vcf", [
        "1\t130\t.\tG\tA\t.\tPASS\t.\tGT:PS\t0|1:130",
        "1\t131\t.\tC\tT\t.\tPASS\t.\tGT:PS\t0|1:130",
    ])
    calls = load_vcf(str(vcf), genome=fx["genome"])
    empty = tmp_path / "tumor.bam"
    with pysam.AlignmentFile(fx["bam_path"], "rb") as source:
        with pysam.AlignmentFile(empty, "wb", template=source):
            pass
    pysam.index(str(empty))
    from topiary import VariantReport

    report = VariantReport()
    fragment, = fragments_from_variants(
        calls, alignment_file=empty, normal_bam=fx["bam_path"], variant_report=report,
        phase_resolver=VCFPhaseResolver(calls, sample="TUMOR"), reference_fallback="always",
    )
    assert fragment.effect == "p.A7I"
    first, second = report.rows()
    assert first["fragment_ids"] == second["fragment_ids"] == [fragment.fragment_id]
    assert first["rna_outcomes"][0]["num_normal_ref_reads"] == 4
    assert second["rna_outcomes"][0]["num_normal_alt_reads"] == 4
    assert "num_normal_alt_reads" not in fragment.annotations
    controls = fragment.annotations["normal_rna_by_variant"]
    assert controls[calls[0].short_description]["num_normal_ref_reads"] == 4
    assert controls[calls[1].short_description]["num_normal_alt_reads"] == 4
    path = tmp_path / "phased.tsv"
    write_fragments([fragment], path)
    rows = TopiaryPredictor(models=ProteinModel()).predict_from_fragments(read_fragments(path))
    table = tmp_path / "predicted.tsv"
    TopiaryResult(rows).to_tsv(table)
    assert read_tsv(table).df.normal_rna_by_variant.tolist() == [controls] * 7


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
        assert frag.effect is not None
        assert frag.effect == desc["predicted_effect"]
        assert frag.effect_type == desc["predicted_effect_class"] == type(res.predicted_effect).__name__
        assert frag.gene_id == "G1"
        assert desc["protein_completeness"] == "start_to_stop"
        assert frag.annotations["protein_completeness"] == "start_to_stop"
        # Both focal variants are outside the AUG model window.
        assert desc["initiation_efficiency_delta"] == frag.annotations["initiation_efficiency_delta"] == 0
        assert desc["initiation_context"] == desc["reference_initiation_context"]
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

        # Round-trip through JSON and TSV fragment IO preserves effect metadata, germline_sequence and provenance.
        for ext in ("json", "tsv"):
            out_path = tmp_path / f"roundtrip_{res.variant.start}.{ext}"
            write_fragments([frag], out_path)
            restored, = read_fragments(out_path)
            assert restored.effect == frag.effect
            assert restored.effect_type == frag.effect_type
            assert restored.gene_id == frag.gene_id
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


def test_nc_orf_fragments_and_describe_from_isovar_result(monkeypatch):
    """Isovar 1.106+ ncORF candidates become variant:ncorf_rna_assembled fragments."""
    from types import SimpleNamespace
    from isovar.orf_start import initiation_prediction
    import topiary
    from topiary import (
        describe_isovar_result,
        fragments_from_variants,
        nc_orf_fragments_from_isovar_result,
    )

    cand = {
        "candidate_id": "orf_candidate:abc123",
        "initiation_efficiency": initiation_prediction("CCCCCCATGGC", 6),
        "reference_initiation_efficiency": None,
        "initiation_efficiency_delta": None,
        "model_id": "model:uorf1",
        "orf_id": "uORF:ENST000001:10-70",
        "transcript_id": "ENST000001",
        "gene_name": "TESTGENE",
        "protein_sequence": "MKLVAQRTPW",
        "mutation_interval": [3, 4],
        "frameshift": False,
        "starts_at_reference_start": True,
        "ends_with_stop_codon": True,
        "sequence_extent": "complete_coding_candidate",
        "reference_allele_counterfactual_protein": "MKLAAQRTPW",
        "focal_amino_acid_change": True,
        "phased_germline_variants": [
            {"contig": "1", "start": 100, "ref": "A", "alt": "G"}
        ],
        "phased_co_somatic_variants": [],
        "unexplained_edit_count": 0,
        "coding_support": {"reads": 7, "fragments": 5},
        "evidence_state": "reference_orf_frame_on_mutation_supporting_rna",
    }
    nc_orf_result = {
        "status": "assessed",
        "overlapping_models": 1,
        "bound_models": 1,
        "unresolved_models": [],
        "result": {
            "models": [
                {
                    "model_id": "model:uorf1",
                    "orf_class": "uORF",
                    "source_ids": ["ribo_orf_v1"],
                }
            ],
            "protein_candidates": [cand],
        },
    }
    fake_result = SimpleNamespace(
        variant="chr1 g.110C>T",
        top_protein_sequence=None,
        predicted_effect=None,
        passes_all_filters=False,
        filter_values={"has_protein_changing_predicted_effect": False},
        has_protein_changing_predicted_effect=False,
        num_total_reads=12,
        num_alt_reads=7,
        num_ref_reads=5,
        num_other_reads=0,
        num_total_fragments=9,
        num_alt_fragments=5,
        num_ref_fragments=4,
        num_other_fragments=0,
        nc_orf_result=nc_orf_result,
        nc_orf_protein_candidates=(cand,),
    )

    described = describe_isovar_result(fake_result)
    assert described["nc_orf_status"] == "assessed"
    assert described["nc_orf_candidate_count"] == 1

    nc_frags = nc_orf_fragments_from_isovar_result(fake_result)
    assert nc_frags[0].annotations["initiation_context"] == "CCCCCCATGGC"
    assert nc_frags[0].annotations["initiation_efficiency_delta"] is None
    assert "reference_initiation_efficiency" not in nc_frags[0].annotations
    assert len(nc_frags) == 1
    frag = nc_frags[0]
    assert frag.source_type == "variant:ncorf_rna_assembled"
    assert frag.sequence == "MKLVAQRTPW"
    assert frag.germline_sequence == "MKLAAQRTPW"
    assert frag.target_intervals == [(3, 4)]
    assert frag.gene == "TESTGENE"
    assert frag.transcript_id == "ENST000001"
    assert frag.n_rna_alt_reads == 7
    assert frag.n_rna_alt_reads_supporting_protein_sequence == 7
    assert frag.n_rna_alt_fragments_supporting_protein_sequence == 5
    assert frag.annotations["orf_id"] == "uORF:ENST000001:10-70"
    assert frag.annotations["orf_class"] == "uORF"
    assert frag.annotations["orf_source_ids"] == ["ribo_orf_v1"]
    assert frag.annotations["protein_completeness"] == "start_to_stop"
    assert frag.annotations["phased_germline_variants"] == ["chr1 g.100A>G"]
    assert frag.annotations["unexplained_edit_count"] == 0

    captured = {}

    class FakeCreator:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    fake_isovar = SimpleNamespace(
        __version__="1.106.0",
        ProteinSequenceCreator=FakeCreator,
        run_isovar=lambda **kwargs: (captured.update(kwargs) or [fake_result]),
    )
    monkeypatch.setattr(topiary.io_isovar, "_check_isovar", lambda: fake_isovar)

    # Default (include_nc_orf_candidates=False) preserves canonical-only behavior.
    assert fragments_from_variants(["v"], alignment_file=object()) == []

    # Opt-in emits ncORF fragments even for canonical non-coding (e.g. 5' UTR uORF)
    # variants and forwards nc_orf_catalog through to isovar.run_isovar.
    emitted = fragments_from_variants(
        ["v"],
        alignment_file=object(),
        include_nc_orf_candidates=True,
        nc_orf_catalog="bundled",
    )
    assert len(emitted) == 1
    assert emitted[0].source_type == "variant:ncorf_rna_assembled"
    assert emitted[0].annotations["isovar_version"] == "1.106.0"
    assert captured["nc_orf_catalog"] == "bundled"

    with pytest.raises(TypeError, match="include_nc_orf_candidates"):
        fragments_from_variants(["v"], alignment_file=None, include_nc_orf_candidates=True)


def test_sv_rna_isovar_result_preserves_provenance_and_predicts(monkeypatch, tmp_path):
    """Isovar 1.108+ SV-RNA results produce variant:sv_rna_assembled fragments."""
    from dataclasses import dataclass
    from types import SimpleNamespace

    from isovar.isovar_result import IsovarResult
    from isovar.protein_sequence import ProteinSequence
    from isovar.read_evidence import ReadEvidence
    from isovar.sv_integration import SVReferenceContext, SVTranslation
    from mhctools import RandomBindingPredictor
    from varcode.structural_variant import StructuralVariant

    import topiary.io_isovar
    from topiary import TopiaryPredictor, read_fragments, write_fragments

    @dataclass(frozen=True)
    class _Gene:
        id: str
        name: str

    @dataclass(frozen=True)
    class _Transcript:
        id: str
        name: str
        gene: _Gene
        gene_name: str
        gene_id: str

    sv = StructuralVariant(
        contig="9",
        start=130854000,
        sv_type="BND",
        mate_contig="22",
        mate_start=23290400,
        mate_orientation="+-",
    )
    read_ev = ReadEvidence(
        trimmed_base1_start=130854000,
        trimmed_ref="N",
        trimmed_alt="<BND>",
        ref_reads=(),
        alt_reads=(),
        other_reads=(),
    )

    # 1. Annotated fusion SV translation carrying transcript context.
    gene = _Gene("ENSG00000186716", "BCR")
    tx = _Transcript("ENST00000305877", "BCR-201", gene, "BCR", "ENSG00000186716")
    annotated_tr = SVTranslation(
        amino_acids="MKTVRQERLKSIVRILEDAAWQ",
        contains_mutation=True,
        mutation_start_idx=8,
        mutation_end_idx=14,
        ends_with_stop_codon=False,
        frameshift=False,
        cdna_sequence="ATG" * 22,
        reads=(),
        reference_context=SVReferenceContext(transcripts=(tx,)),
        event_id="sv-bcr-abl1",
        view_id="fusion_view_0",
        path_id="path_0",
        departure_relations=("chimeric_junction",),
        source_kind="sv_rna_annotated",
    )
    annotated_ps = ProteinSequence.from_translations([annotated_tr])
    # Two orientations reuse the same local path ID. Only the first
    # supports this protein. Overlap witnesses cannot fill an exact window.
    views = []
    for orientation in ("fusion_view_0", "fusion_view_1"):
        views.append(dict(
            event_id="sv-bcr-abl1:" + orientation, status="event_linked_candidates", limitations=[],
            event_provenance=dict(record_id="sv-bcr-abl1", view_id=orientation),
            observations={"a": {"identity": ["sample", "splice"]},
                          "b": {"identity": ["sample", "junction"]}},
            paths=[dict(
                path_id="path_0", sequence=annotated_tr.cdna_sequence,
                frame_status="translated", event_linkage={"status": "linked"}, blocks=[], translations=[],
                junctions=[dict(query_interval=[30, 30], relation="chimeric_junction", unplaced_bases=0,
                                direct_support={"fragments": 1},
                                path_support={"windows": {"upstream": {"fragments": 0}}})],
                sequence_evidence={"splice_overlaps": [
                    dict(junction_interval=[30, 30], side="upstream", overlap_interval=[5, 25],
                         splice_observation="a", junction_observation="b", transcript_ids=[tx.id]),
                ]},
            )],
        ))
    sv_summary = {
        "event_id": "sv-bcr-abl1",
        "sv_type": "BND",
        "gene_names": ["BCR", "ABL1"],
        "limitations": ["short_flank"],
        "views": views,
        "exploratory_orfs": None,
    }
    annotated_result = IsovarResult(
        variant=sv,
        read_evidence=read_ev,
        predicted_effect=None,
        sorted_protein_sequences=[annotated_ps],
        filter_values={"min_alt_rna_reads": True},
        sv_rna_result=sv_summary,
    )

    described = describe_isovar_result(annotated_result)
    assert described["is_sv_rna"] is True
    assert described["sv_event_id"] == "sv-bcr-abl1"
    assert described["sv_type"] == "BND"
    assert described["sv_source_kind"] == "sv_rna_annotated"
    assert described["sv_departure_relations"] == ["chimeric_junction"]
    assert described["sv_gene_names"] == ["BCR", "ABL1"]
    assert described["sv_limitations"] == ["short_flank"]

    frag = fragment_from_isovar_result(annotated_result)
    assert frag is not None
    assert frag.source_type == "variant:sv_rna_assembled"
    assert frag.variant == "BND(9:130854000 -> 22:23290400)"
    assert frag.gene == "BCR"
    assert frag.transcript_id == "ENST00000305877"
    assert frag.target_intervals == [(8, 14)]
    assert frag.annotations["sv_event_id"] == "sv-bcr-abl1"
    assert frag.annotations["sv_type"] == "BND"
    assert frag.annotations["sv_source_kind"] == "sv_rna_annotated"
    assert frag.annotations["sv_departure_relations"] == ["chimeric_junction"]
    assert frag.annotations["sv_gene_names"] == ["BCR", "ABL1"]
    assert frag.annotations["sv_limitations"] == ["short_flank"]
    assert len(topiary.sv_junction_evidence(described)) == 2
    join, = frag.annotations["sv_junctions"]
    assert join["event_id"] == views[0]["event_id"]
    assert join["upstream_fragments"] == 0 and join["upstream_overlap_bases"] == 20
    assert join["upstream_splice_read"] == "splice" and join["upstream_junction_read"] == "junction"
    assert join["upstream_splice_transcripts"] == tx.id
    from isovar.json_files import write_json

    view = dict(views[0], schema="isovar.sv_rna_candidates.v5", reference_name="GRCh38",
                sample_id="sample", source="rna", donor={}, acceptor={}, reference_models=[], parameters={})
    path = dict(view["paths"][0], exploratory_orfs={"candidates": []}, translations=[dict(
        amino_acids="M" * 22, translation_start=0, translation_end=66,
        complete_5prime=True, translation_observed=False, ends_with_stop_codon=False,
        transcript_ids=[tx.id], frame_evidence=[],
    )])
    view["paths"] = [path]
    native = tmp_path / "view.json.gz"
    write_json(native, view)
    from isovar import candidates_from_result, write_rna_candidates

    candidates = candidates_from_result(view)
    exchange = tmp_path / "candidates.json.gz"
    write_rna_candidates(candidates, exchange, write_tsv=False)
    assert topiary.sv_junction_evidence(candidates) == topiary.sv_junction_evidence(view) == [join]
    for source in (view, native, candidates, candidates.to_dict(), exchange):
        converted, = topiary.fragments_from_isovar(source)
        assert converted.annotations["sv_junctions"] == [join]

    # Merging two views must not pool witnesses from reciprocal orientations.
    # One path has two junctions, one of them unassessed.
    from dataclasses import replace

    opposite = candidates_from_result(dict(view, event_id=views[1]["event_id"],
                                           event_provenance=views[1]["event_provenance"]))
    other, = opposite.sv_path_rows
    second = dict(other, query_start=45, query_end=45, junction_fragments=None,
                  junction_unassessed="short_flank")
    merged = candidates.merge(replace(opposite, sv_path_rows=(dict(other, upstream_fragments=2), second)))
    write_rna_candidates(merged, exchange, write_tsv=False)
    forward, reverse = topiary.fragments_from_isovar(exchange)
    assert forward.annotations["sv_junctions"] == [join]
    right, short = reverse.annotations["sv_junctions"]
    assert right["upstream_fragments"] == 2 and right["event_id"] == views[1]["event_id"]
    assert short["junction_fragments"] is None and short["junction_unassessed"] == "short_flank"
    old = candidates.to_dict()
    del old["sv_path_rows"]
    legacy, = topiary.fragments_from_isovar(old)
    assert "sv_junctions" not in legacy.annotations

    # 2. Exploratory SV ORF (empty reference_context -> falls back to BCR::ABL1).
    exploratory_tr = SVTranslation(
        amino_acids="SIINFEKLAACDEFGHIKLM",
        contains_mutation=True,
        mutation_start_idx=0,
        mutation_end_idx=20,
        ends_with_stop_codon=False,
        frameshift=True,
        cdna_sequence="ATG" * 20,
        reads=(),
        reference_context=SVReferenceContext(transcripts=()),
        event_id="sv-bcr-abl1",
        view_id="fusion_view_1",
        path_id="",
        departure_relations=("exploratory_orf",),
        source_kind="sv_rna_exploratory_orf",
    )
    from isovar.orf_start import initiation_prediction
    prediction = initiation_prediction("TCTTTGATGAT", 6)
    candidate = dict(
        candidate_id="exploratory-1", nucleotide_sequence=exploratory_tr.cdna_sequence,
        amino_acids=exploratory_tr.amino_acids, ends_with_stop_codon=False,
        initiation_observed=False, translation_observed=False, uncertainty_flags=[],
        initiation_efficiency=prediction,
        occurrences=[dict(path_id="path_0", query_interval=[6, 66],
                          start_evidence={"initiation_efficiency": prediction})],
    )
    export = dict(event_id=views[1]["event_id"], event_provenance=views[1]["event_provenance"],
                  candidates=[candidate])
    exploratory_result = IsovarResult(
        variant=sv,
        read_evidence=read_ev,
        predicted_effect=None,
        sorted_protein_sequences=[ProteinSequence.from_translations([exploratory_tr])],
        filter_values={"min_alt_rna_reads": True},
        sv_rna_result=dict(sv_summary, exploratory_orfs=[export]),
    )
    exp_frag = fragment_from_isovar_result(exploratory_result)
    assert exp_frag is not None
    assert exp_frag.source_type == "variant:sv_rna_assembled"
    assert exp_frag.gene == "BCR::ABL1"
    assert exp_frag.annotations["sv_source_kind"] == "sv_rna_exploratory_orf"
    assert exp_frag.annotations["sv_departure_relations"] == ["exploratory_orf"]
    assert exp_frag.annotations["initiation_efficiency"] == prediction["efficiency"]
    assert exp_frag.annotations["sv_junctions"][0]["event_id"] == views[1]["event_id"]
    candidate["occurrences"].append(dict(path_id="path_1", query_interval=[0, 60],
                                         start_evidence={"initiation_efficiency": None}))
    candidate["initiation_efficiency"] = None
    # An ORF with conflicting or incomplete contexts keeps occurrence evidence only.
    record, = describe_isovar_result(exploratory_result)["sv_orfs"]
    assert record["initiation_observed"] is False and record["translation_observed"] is False
    assert "initiation_efficiency" not in record
    assert record["occurrences"][0]["initiation_efficiency"] == prediction["efficiency"]
    assert "initiation_efficiency" not in record["occurrences"][1]
    assert "initiation_efficiency" not in fragment_from_isovar_result(exploratory_result).annotations

    # 3. Forwarding through fragments_from_variants, TSV round-trip, and prediction.
    captured = {}

    class FakeCreator:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    fake_isovar = SimpleNamespace(
        __version__="1.108.0",
        ProteinSequenceCreator=FakeCreator,
        run_isovar=lambda **kwargs: (captured.update(kwargs) or [annotated_result]),
    )
    monkeypatch.setattr(topiary.io_isovar, "_check_isovar", lambda: fake_isovar)

    report = topiary.VariantReport(assess_initiation=True)
    emitted = fragments_from_variants(
        [], variant_report=report,
        alignment_file=object(),
        sv_variants=[sv],
        sv_source_profile="fusion",
        sv_genome="GRCh38",
        sv_options={"include_exploratory_orfs": True},
    )
    assert len(emitted) == 1
    assert emitted[0].source_type == "variant:sv_rna_assembled"
    assert emitted[0].annotations["isovar_version"] == "1.108.0"
    assert list(captured["sv_variants"]) == [sv]
    assert captured["sv_source_profile"] == "fusion"
    assert captured["sv_genome"] == "GRCh38"
    assert captured["sv_options"] == {"include_exploratory_orfs": True}
    row, = report.rows()
    first, second = row["initiation_assessments"]
    assert first["view_id"] == "fusion_view_0" and second["view_id"] == "fusion_view_1"
    assert first["support_unavailable"] == "missing_exact_matches"
    assert first["leading_initiation"]["uncertain_access"]
    assert emitted[0].annotations["initiation_assessments"] == [first]

    tsv_path = tmp_path / "sv_fragments.tsv"
    write_fragments(emitted, tsv_path)
    reloaded = read_fragments(tsv_path)
    assert len(reloaded) == 1
    assert reloaded[0].source_type == "variant:sv_rna_assembled"
    assert reloaded[0].annotations["sv_junctions"] == [join]
    assert reloaded[0].annotations["sv_event_id"] == "sv-bcr-abl1"
    assert reloaded[0].annotations["sv_departure_relations"] == ["chimeric_junction"]

    predictor = TopiaryPredictor(
        models=RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[9])
    )
    df = predictor.predict_from_fragments(reloaded)
    assert len(df) > 0
    assert set(df["source_type"]) == {"variant:sv_rna_assembled"}
    assert set(df["variant"]) == {"BND(9:130854000 -> 22:23290400)"}

    # 4. Fail closed when SV options are misplaced.
    with pytest.raises(TypeError, match="sv_variants"):
        fragments_from_variants([], alignment_file=None, sv_variants=[sv])
    with pytest.raises(ValueError, match="require sv_variants"):
        fragments_from_variants([], alignment_file=object(), sv_source_profile="fusion")
    with pytest.raises(ValueError, match="require sv_variants"):
        fragments_from_variants([], alignment_file=object(), sv_options={"max_paths": 4})


def test_fragments_from_variants_auto_partitions_structural_variants(monkeypatch):
    """Mixed VariantCollections automatically partition SVs for isovar.run_isovar (#722)."""
    from types import SimpleNamespace

    from varcode import StructuralVariant, Variant, VariantCollection

    import topiary.io_isovar

    small = Variant("7", 140753336, "A", "T", genome=None)
    sv = StructuralVariant(
        contig="9",
        start=130854000,
        end=130854000,
        sv_type="BND",
        mate_contig="22",
        mate_start=23290400,
        genome=None,
    )
    mixed = VariantCollection([small, sv])

    captured = {}

    class FakeCreator:
        def __init__(self, **kwargs):
            self.variant_sequence_assembly = True

    fake_isovar = SimpleNamespace(
        __version__="2.31.0",
        ProteinSequenceCreator=FakeCreator,
        run_isovar=lambda **kwargs: (captured.update(kwargs) or []),
    )
    monkeypatch.setattr(topiary.io_isovar, "_check_isovar", lambda: fake_isovar)

    emitted = fragments_from_variants(mixed, alignment_file=object())
    assert emitted == []
    # Isovar >=2.31 accepts mixed VariantCollection directly so non-actionable
    # SVs (such as <CPX>) stay intact in complete DNA exports (#806).
    assert list(captured["variants"]) == [small, sv]
    assert "sv_variants" not in captured

    with pytest.raises(ValueError, match="either inside variants or as a separate sv_variants path"):
        fragments_from_variants(mixed, alignment_file=object(), sv_variants="extra_sv.vcf")


def test_fragments_from_variants_partitions_varcode_14_9_oriented_tra_and_seq_ins(monkeypatch):
    """Varcode 14.9+ CT/STRANDS-oriented TRA and sequence-resolved INS pass cleanly to Isovar >=2.31."""
    from types import SimpleNamespace

    from isovar.main import nominate_variants
    from varcode import StructuralVariant, Variant, VariantCollection

    import topiary.io_isovar

    small = Variant("7", 140753336, "A", "T", genome=None)
    tra = StructuralVariant(
        contig="3",
        start=75643343,
        end=75643343,
        sv_type="BND",
        alt="<TRA>",
        mate_contig="8",
        mate_start=98590122,
        info={"connection_type": "3to5", "strands": "+-"},
        genome=None,
    )
    ins = StructuralVariant(
        contig="1",
        start=100000,
        end=100000,
        sv_type="INS",
        alt_assembly="GCTAGCTAGCTAGCTAGCTA",
        genome=None,
    )
    mixed = VariantCollection([small, tra, ins])

    captured = {}
    fake_isovar = SimpleNamespace(
        __version__="2.31.0",
        ProteinSequenceCreator=lambda **kw: SimpleNamespace(**kw),
        run_isovar=lambda **kw: (captured.update(kw) or []),
    )
    monkeypatch.setattr(topiary.io_isovar, "_check_isovar", lambda: fake_isovar)

    assert fragments_from_variants(mixed, alignment_file=object()) == []
    assert list(captured["variants"]) == [ins, tra, small]
    nominations, _ = nominate_variants(captured["variants"])
    assert [n.variant for n in nominations if n.from_literal] == [small]
    assert [n.variant for n in nominations if not n.from_literal] == [ins, tra]
