"""Tests for multi-isoform DNA-only and --reference-fallback translation (#739)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from mhctools import RandomBindingPredictor
from pyensembl import Genome
import pytest
from varcode import Variant, VariantCollection

from topiary import (
    TopiaryPredictor,
    fragments_from_effects,
    fragments_from_isovar_result,
    fragments_from_isovar_results,
    fragments_from_variants,
    unique_fragments,
)
from topiary.cli.args import CommandLineError, _validate_input_modes, create_arg_parser
from topiary.cli.targets import run_unified_target_pipeline, validate_target_space_args


_CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


def _translate_cds(dna: str) -> str:
    assert len(dna) % 3 == 0
    aas = [_CODON_TABLE[dna[i : i + 3]] for i in range(0, len(dna), 3)]
    assert aas[0] == "M" and aas[-1] == "*"
    assert "*" not in aas[:-1], f"Internal stop in {dna}: {''.join(aas)}"
    return "".join(aas[:-1])


@pytest.fixture
def multi_isoform_genome(tmp_path: Path):
    """Build a synthetic 1-gene Genome with 4 overlapping coding transcripts:

    - T1 (longest CDS, top priority): Exon1 + Exon2A -> distinct window A (downstream poly-L)
    - T2 (isoform B): Exon1 + Exon2B -> distinct window B (downstream poly-V)
    - T3 (identical coding window to T2 + extra 3' UTR exon): collapses into T2
    - T4 (alternate reading frame overlapping the same SNV): distinct window C (p.M15I)
    """
    # Shared Exon 1: genomic 101..160 (60 bp, 20 codons in frame 0).
    # Index 48 (genomic 149) is G -> A:
    # - In T1/T2/T3 (frame 0): codon 17 GAA (E) -> AAA (K), p.E17K.
    # - In T4 (frame +1 starting at genomic 105 / index 4): codon 15 ATG (M) -> ATA (I), p.M15I.
    exon1_codons = [
        "ATG", "CAT", "GCT", "ATC", "CTG", "TTC", "CAG", "AAG", "CGT", "ACC",
        "GTG", "GAC", "CCG", "CAG", "AAC", "CAT", "GAA", "CGC", "TTC", "ATC",
    ]
    exon1 = "".join(exon1_codons)
    assert len(exon1) == 60
    assert exon1[4:7] == "ATG"
    assert exon1[46:49] == "ATG"  # T4 codon 15 (G at index 48 == genomic 149)

    # Exon 2A (T1, 60 bp = 19 Leu + stop): genomic 201..260 -> total CDS 120 bp.
    exon2a = "CTG" * 19 + "TAA"
    # Exon 2B (T2 & T3, 54 bp = 17 Val + stop): genomic 301..354 -> total CDS 114 bp.
    exon2b = "GTG" * 17 + "TAA"
    # Extra 3' UTR exon for T3 only (does not alter CDS): genomic 401..430.
    utr3 = "CCC" * 10
    # T4 single exon: starts at genomic 105 (exon1[4:]) + 22 bp suffix (ending at 182 = 78 bp CDS).
    t4_suffix = "C" + "GCT" * 6 + "TAA"  # len 22; len(exon1[4:]) = 56 -> 56 + 22 = 78 bp (26 codons)
    t4_cdna = exon1[4:] + t4_suffix

    t1_cdna = exon1 + exon2a
    t2_cdna = exon1 + exon2b
    t3_cdna = exon1 + exon2b + utr3

    t1_prot = _translate_cds(t1_cdna)
    t2_prot = _translate_cds(t2_cdna)
    t3_prot = _translate_cds(t2_cdna)
    t4_prot = _translate_cds(t4_cdna)

    ref_dir = tmp_path / "multi_isoform_ref"
    ref_dir.mkdir()
    gtf_path = ref_dir / "multi.gtf"
    cdna_path = ref_dir / "multi.cdna.fa"
    pep_path = ref_dir / "multi.pep.fa"

    gtf_lines = [
        '1\ttest\tgene\t101\t430\t.\t+\t.\tgene_id "ENSG_MULTI"; gene_name "MULTI1"; gene_biotype "protein_coding";',
        # T1 (longest CDS, top priority)
        '1\ttest\ttranscript\t101\t260\t.\t+\t.\tgene_id "ENSG_MULTI"; transcript_id "ENST_T1"; gene_name "MULTI1"; transcript_name "MULTI1-201"; gene_biotype "protein_coding"; transcript_biotype "protein_coding";',
        '1\ttest\texon\t101\t160\t.\t+\t.\tgene_id "ENSG_MULTI"; transcript_id "ENST_T1"; exon_number "1"; exon_id "E1_T1";',
        '1\ttest\texon\t201\t260\t.\t+\t.\tgene_id "ENSG_MULTI"; transcript_id "ENST_T1"; exon_number "2"; exon_id "E2_T1";',
        '1\ttest\tCDS\t101\t160\t.\t+\t0\tgene_id "ENSG_MULTI"; transcript_id "ENST_T1"; protein_id "ENSP_T1";',
        '1\ttest\tCDS\t201\t257\t.\t+\t0\tgene_id "ENSG_MULTI"; transcript_id "ENST_T1"; protein_id "ENSP_T1";',
        '1\ttest\tstart_codon\t101\t103\t.\t+\t0\tgene_id "ENSG_MULTI"; transcript_id "ENST_T1";',
        '1\ttest\tstop_codon\t258\t260\t.\t+\t0\tgene_id "ENSG_MULTI"; transcript_id "ENST_T1";',
        # T2 (alternate downstream splice exon2b)
        '1\ttest\ttranscript\t101\t354\t.\t+\t.\tgene_id "ENSG_MULTI"; transcript_id "ENST_T2"; gene_name "MULTI1"; transcript_name "MULTI1-202"; gene_biotype "protein_coding"; transcript_biotype "protein_coding";',
        '1\ttest\texon\t101\t160\t.\t+\t.\tgene_id "ENSG_MULTI"; transcript_id "ENST_T2"; exon_number "1"; exon_id "E1_T2";',
        '1\ttest\texon\t301\t354\t.\t+\t.\tgene_id "ENSG_MULTI"; transcript_id "ENST_T2"; exon_number "2"; exon_id "E2_T2";',
        '1\ttest\tCDS\t101\t160\t.\t+\t0\tgene_id "ENSG_MULTI"; transcript_id "ENST_T2"; protein_id "ENSP_T2";',
        '1\ttest\tCDS\t301\t351\t.\t+\t0\tgene_id "ENSG_MULTI"; transcript_id "ENST_T2"; protein_id "ENSP_T2";',
        '1\ttest\tstart_codon\t101\t103\t.\t+\t0\tgene_id "ENSG_MULTI"; transcript_id "ENST_T2";',
        '1\ttest\tstop_codon\t352\t354\t.\t+\t0\tgene_id "ENSG_MULTI"; transcript_id "ENST_T2";',
        # T3 (same CDS as T2 + extra 3' UTR exon -> identical protein window to T2)
        '1\ttest\ttranscript\t101\t430\t.\t+\t.\tgene_id "ENSG_MULTI"; transcript_id "ENST_T3"; gene_name "MULTI1"; transcript_name "MULTI1-203"; gene_biotype "protein_coding"; transcript_biotype "protein_coding";',
        '1\ttest\texon\t101\t160\t.\t+\t.\tgene_id "ENSG_MULTI"; transcript_id "ENST_T3"; exon_number "1"; exon_id "E1_T3";',
        '1\ttest\texon\t301\t354\t.\t+\t.\tgene_id "ENSG_MULTI"; transcript_id "ENST_T3"; exon_number "2"; exon_id "E2_T3";',
        '1\ttest\texon\t401\t430\t.\t+\t.\tgene_id "ENSG_MULTI"; transcript_id "ENST_T3"; exon_number "3"; exon_id "E3_T3";',
        '1\ttest\tCDS\t101\t160\t.\t+\t0\tgene_id "ENSG_MULTI"; transcript_id "ENST_T3"; protein_id "ENSP_T3";',
        '1\ttest\tCDS\t301\t351\t.\t+\t0\tgene_id "ENSG_MULTI"; transcript_id "ENST_T3"; protein_id "ENSP_T3";',
        '1\ttest\tstart_codon\t101\t103\t.\t+\t0\tgene_id "ENSG_MULTI"; transcript_id "ENST_T3";',
        '1\ttest\tstop_codon\t352\t354\t.\t+\t0\tgene_id "ENSG_MULTI"; transcript_id "ENST_T3";',
        # T4 (alternate reading frame overlapping pos 149)
        '1\ttest\ttranscript\t105\t182\t.\t+\t.\tgene_id "ENSG_MULTI"; transcript_id "ENST_T4"; gene_name "MULTI1"; transcript_name "MULTI1-204"; gene_biotype "protein_coding"; transcript_biotype "protein_coding";',
        '1\ttest\texon\t105\t182\t.\t+\t.\tgene_id "ENSG_MULTI"; transcript_id "ENST_T4"; exon_number "1"; exon_id "E1_T4";',
        '1\ttest\tCDS\t105\t179\t.\t+\t0\tgene_id "ENSG_MULTI"; transcript_id "ENST_T4"; protein_id "ENSP_T4";',
        '1\ttest\tstart_codon\t105\t107\t.\t+\t0\tgene_id "ENSG_MULTI"; transcript_id "ENST_T4";',
        '1\ttest\tstop_codon\t180\t182\t.\t+\t0\tgene_id "ENSG_MULTI"; transcript_id "ENST_T4";',
    ]
    gtf_path.write_text("\n".join(gtf_lines) + "\n")
    cdna_path.write_text(
        f">ENST_T1\n{t1_cdna}\n>ENST_T2\n{t2_cdna}\n>ENST_T3\n{t3_cdna}\n>ENST_T4\n{t4_cdna}\n"
    )
    pep_path.write_text(
        f">ENSP_T1 transcript:ENST_T1\n{t1_prot}\n"
        f">ENSP_T2 transcript:ENST_T2\n{t2_prot}\n"
        f">ENSP_T3 transcript:ENST_T3\n{t3_prot}\n"
        f">ENSP_T4 transcript:ENST_T4\n{t4_prot}\n"
    )
    genome = Genome(
        reference_name="MULTI_ISOFORM_TEST",
        annotation_name="multi",
        gtf_path_or_url=str(gtf_path),
        transcript_fasta_paths_or_urls=[str(cdna_path)],
        protein_fasta_paths_or_urls=[str(pep_path)],
        cache_directory_path=str(ref_dir / "cache"),
    )
    genome.index()
    variant = Variant("1", 149, "G", "A", genome=genome)
    try:
        yield genome, VariantCollection([variant])
    finally:
        genome.db.close()


def test_all_isoforms_deduplicates_windows_and_preserves_top_first(multi_isoform_genome):
    """all_isoforms=True emits distinct windows, collapses duplicates, and keeps index 0 identical."""
    _genome, variants = multi_isoform_genome
    effects = variants.effects()

    top_only = fragments_from_effects(effects, padding_around_mutation=11)
    assert len(top_only) == 1
    assert top_only[0].transcript_id == "ENST_T1"
    assert "LLLL" in top_only[0].sequence
    assert "supporting_reference_transcripts" not in top_only[0].annotations

    all_frags = fragments_from_effects(effects, padding_around_mutation=11, all_isoforms=True)
    assert len(all_frags) == 3  # T1, (T2+T3 collapsed), T4
    assert len(unique_fragments(all_frags)) == 3

    # Index 0 matches single-isoform selection identically.
    assert all_frags[0].transcript_id == top_only[0].transcript_id
    assert all_frags[0].sequence == top_only[0].sequence
    assert all_frags[0].reference_sequence == top_only[0].reference_sequence

    # T2 and T3 share the identical exon2b protein window -> collapsed with both recorded.
    by_tx = {f.transcript_id: f for f in all_frags}
    assert "ENST_T4" in by_tx
    assert by_tx["ENST_T4"].effect == "p.M15I"
    exon2b_frag = next(f for f in all_frags if "VVVV" in f.sequence)
    assert set(exon2b_frag.annotations["supporting_reference_transcripts"]) == {
        "ENST_T2",
        "ENST_T3",
    }

    # Transcript expression reorders both top isoform and collapsed representative.
    expr_frags = fragments_from_effects(
        effects,
        padding_around_mutation=11,
        transcript_expression={"ENST_T3": 25.0, "ENST_T2": 2.0, "ENST_T1": 5.0},
        all_isoforms=True,
    )
    assert len(expr_frags) == 3
    assert expr_frags[0].transcript_id == "ENST_T3"
    assert expr_frags[0].transcript_expression == 25.0
    assert expr_frags[0].fragment_id == exon2b_frag.fragment_id
    assert expr_frags[0].annotations["supporting_reference_transcripts"] == [
        "ENST_T3",
        "ENST_T2",
    ]
    assert expr_frags[1].transcript_id == "ENST_T1"
    assert expr_frags[1].transcript_expression == 5.0


def test_all_isoforms_composes_across_variants_predictor_and_cli(tmp_path, multi_isoform_genome):
    """fragments_from_variants, TopiaryPredictor, and CLI --all-isoforms recover all isoforms."""
    _genome, variants = multi_isoform_genome

    dna_top = fragments_from_variants(variants, padding_around_mutation=11)
    dna_all = fragments_from_variants(variants, padding_around_mutation=11, all_isoforms=True)
    assert len(dna_top) == 1
    assert len(dna_all) == 3

    predictor = TopiaryPredictor(
        models=RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[9]),
        padding_around_mutation=11,
        only_novel_epitopes=False,
    )
    df_top = predictor.predict_from_variants(variants)
    df_all = predictor.predict_from_variants(variants, all_isoforms=True)
    assert set(df_top["peptide"]).issubset(set(df_all["peptide"]))
    assert len(set(df_all["peptide"])) > len(set(df_top["peptide"]))
    assert any("VVV" in pep for pep in df_all["peptide"])
    assert not any("VVV" in pep for pep in df_top["peptide"])

    # CLI unified target pipeline path (--all-isoforms + --output-fragments).
    out_frags = tmp_path / "all-isoforms.tsv"
    parser = create_arg_parser()
    args = parser.parse_args([
        "--all-isoforms",
        "--padding-around-mutation", "11",
        "--output-fragments", str(out_frags),
    ])
    cli_df = run_unified_target_pipeline(
        args,
        predictor=predictor,
        filter_by=None,
        sort_by=None,
        sort_direction="auto",
        variants=variants,
    )
    assert set(cli_df["peptide"]) == set(df_all["peptide"])
    assert out_frags.exists()


def test_all_isoforms_applies_to_rna_alt_and_always_fallbacks(monkeypatch, multi_isoform_genome):
    """Both reference_fallback='rna_alt' and 'always' emit all distinct isoforms when assembly fails."""
    from isovar import NormalRNAEvidence

    normal = NormalRNAEvidence("control.bam", "ref_observed", 0, 6, 1)
    _genome, variants = multi_isoform_genome
    variant = variants[0]
    top_effect = variant.effects().top_priority_effect()

    # Unassembled IsovarResult with 4 measured alt reads (rna_alt fallback).
    rna_alt_result = SimpleNamespace(
        normal_rna=normal,
        variant=variant,
        predicted_effect=top_effect,
        top_protein_sequence=None,
        distinct_reading_frame_protein_sequences=[],
        passes_all_filters=False,
        num_alt_reads=4,
        num_alt_fragments=4,
        num_ref_reads=10,
        num_ref_fragments=10,
        num_other_reads=0,
        num_other_fragments=0,
        num_total_reads=14,
        num_total_fragments=14,
    )
    # Unassembled IsovarResult with 0 alt reads (always fallback only).
    zero_alt_result = SimpleNamespace(
        normal_rna=normal,
        variant=variant,
        predicted_effect=top_effect,
        top_protein_sequence=None,
        distinct_reading_frame_protein_sequences=[],
        passes_all_filters=False,
        num_alt_reads=0,
        num_alt_fragments=0,
        num_ref_reads=10,
        num_ref_fragments=10,
        num_other_reads=0,
        num_other_fragments=0,
        num_total_reads=10,
        num_total_fragments=10,
    )

    # Direct fragments_from_isovar_result / fragments_from_isovar_results path.
    single_rna_alt = fragments_from_isovar_result(
        rna_alt_result,
        reference_fallback="rna_alt",
        fallback_padding_around_mutation=11,
    )
    multi_rna_alt = fragments_from_isovar_result(
        rna_alt_result,
        reference_fallback="rna_alt",
        fallback_padding_around_mutation=11,
        all_isoforms=True,
    )
    assert len(single_rna_alt) == 1
    assert len(multi_rna_alt) == 3
    for frag in multi_rna_alt:
        assert frag.source_type == "variant:rna_alt_confirmed"
        assert frag.n_rna_alt_reads == 4
        assert frag.field_provenance["n_rna_alt_reads"] == "measured"
        assert frag.annotations["sequence_source"] == "predicted_effect_rna_alt_confirmed"
        assert frag.annotations["rna_assembly_failed"] is True

    multi_always = fragments_from_isovar_results(
        [zero_alt_result],
        reference_fallback="always",
        fallback_padding_around_mutation=11,
        all_isoforms=True,
    )
    assert len(multi_always) == 3
    assert all(f.annotations["sequence_source"] == "varcode_translation" for f in multi_always)

    # Through fragments_from_variants(..., alignment_file=..., reference_fallback=..., all_isoforms=True).
    import topiary.io_isovar as io_isovar

    fake_isovar = SimpleNamespace(
        __version__="2.6.0",
        ProteinSequenceCreator=lambda **kw: SimpleNamespace(**kw),
        run_isovar=lambda **kw: [rna_alt_result],
    )
    monkeypatch.setattr(io_isovar, "_check_isovar", lambda: fake_isovar)
    via_variants_rna_alt = fragments_from_variants(
        variants,
        alignment_file=object(),
        padding_around_mutation=11,
        reference_fallback="rna_alt",
        all_isoforms=True,
    )
    assert len(via_variants_rna_alt) == 3
    assert all(f.source_type == "variant:rna_alt_confirmed" for f in via_variants_rna_alt)
    assert all(f.n_rna_alt_reads == 4 for f in via_variants_rna_alt)

    fake_isovar.run_isovar = lambda **kw: [zero_alt_result]
    via_variants_always = fragments_from_variants(
        variants,
        alignment_file=object(),
        padding_around_mutation=11,
        reference_fallback="always",
        all_isoforms=True,
    )
    assert len(via_variants_always) == 3
    assert all(f.annotations["sequence_source"] == "varcode_translation" for f in via_variants_always)
    for group in (single_rna_alt, multi_rna_alt, multi_always, via_variants_rna_alt, via_variants_always):
        for fragment in group:
            assert normal.to_record().items() <= fragment.annotations.items()


def test_all_isoforms_validation_fails_loudly(tmp_path):
    """Invalid all_isoforms types or incompatible flag combinations raise clear errors."""
    with pytest.raises(TypeError, match="all_isoforms must be a bool"):
        fragments_from_effects([], 11, all_isoforms="yes")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="all_isoforms must be a bool"):
        fragments_from_variants([], all_isoforms=1)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="requires reference_fallback='rna_alt' or 'always'"):
        fragments_from_variants([], alignment_file=object(), all_isoforms=True)

    with pytest.raises(ValueError, match="requires reference_fallback='rna_alt' or 'always'"):
        fragments_from_isovar_result(SimpleNamespace(), all_isoforms=True)

    with pytest.raises(ValueError, match="requires reference_fallback='rna_alt' or 'always'"):
        fragments_from_isovar_results([], all_isoforms=True)

    parser = create_arg_parser()
    # CLI: --bam with --all-isoforms requires --reference-fallback.
    with pytest.raises(ValueError, match="--all-isoforms with --bam requires --reference-fallback"):
        validate_target_space_args(parser.parse_args(["--bam", "tumor.bam", "--all-isoforms"]))

    # CLI: --bam with --reference-fallback always --all-isoforms passes validation.
    validate_target_space_args(
        parser.parse_args([
            "--bam", "tumor.bam", "--reference-fallback", "always", "--all-isoforms",
        ])
    )

    # CLI: --input-isovar conflicts with --all-isoforms.
    with pytest.raises(ValueError, match="--all-isoforms"):
        validate_target_space_args(
            parser.parse_args(["--input-isovar", "cand.json", "--all-isoforms"])
        )

    # CLI: --fasta conflicts with --all-isoforms.
    fasta = tmp_path / "pep.fa"
    fasta.write_text(">p1\nSIINFEKLAA\n")
    with pytest.raises(CommandLineError, match="--all-isoforms"):
        _validate_input_modes(parser.parse_args(["--fasta", str(fasta), "--all-isoforms"]))


def test_all_isoforms_recovers_real_grch38_adar_and_cdkn2a_isoforms():
    """Biological sanity check on HCC1395 ADAR (vaxrank#1112) and COLO829 CDKN2A (vaxrank#1107)."""
    from pyensembl import ensembl_grch38

    adar = Variant("1", 154590263, "T", "A", ensembl_grch38)
    adar_all = fragments_from_variants([adar], padding_around_mutation=11, all_isoforms=True)
    # 25 GRCh38 coding transcripts collapse cleanly into distinct protein windows.
    assert 2 <= len(adar_all) <= 4
    assert any("AERMGFTVVT" in f.sequence for f in adar_all)
    canonical_window = next(f for f in adar_all if "AERMGFTVVT" in f.sequence)
    assert len(canonical_window.annotations["supporting_reference_transcripts"]) >= 10

    cdkn2a = Variant("9", 21971155, "CG", "", ensembl_grch38)
    cdkn2a_top = fragments_from_variants([cdkn2a], padding_around_mutation=11, all_isoforms=False)
    cdkn2a_all = fragments_from_variants([cdkn2a], padding_around_mutation=11, all_isoforms=True)
    assert len(cdkn2a_top) == 1
    assert len(cdkn2a_all) >= 2
    # Both p16INK4a (p.A68fs -> ARVAELLLLHGG...) and p14ARF (p.G83fs -> PSGGAAAAPRRS...)
    # reading frames are recovered in DNA-only mode.
    assert any("ARVAELLLLHGG" in f.sequence for f in cdkn2a_all)
    assert any("PSGGAAAAPRRS" in f.sequence for f in cdkn2a_all)
