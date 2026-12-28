"""Regression tests for DNA cis-MNV phasing, HaplotypeEffect, and germline context (#647)."""

from __future__ import annotations

from pathlib import Path

import pytest
from mhctools import RandomBindingPredictor
from pyensembl import Genome
from pyensembl.species import find_species_by_name
from varcode import GermlineContext, Variant, VariantCollection
from varcode.effects.effect_classes import HaplotypeEffect
from varcode.mutant_transcript import apply_variants_to_transcript

from topiary import (
    TopiaryPredictor,
    fragment_from_effect,
    fragments_from_effects,
    fragments_from_variants,
)


class _AllCisResolver:
    """Minimal Varcode PhaseResolver declaring distinct supplied variants in cis."""

    phase_source = "test_cis"

    def in_cis(self, v1, v2, transcript=None) -> bool:
        return v1 != v2


@pytest.fixture
def synthetic_coding_genome(tmp_path: Path):
    """Single-exon coding transcript with 30 codons (M + 28*A + *)."""
    cds_codons = 29  # ATG + 28 * GCC = 87 bp CDS; stop TAA at 87..90
    seq = "C" * 9 + "ATG" + "GCC" * (cds_codons - 1) + "TAA" + "G" * 9
    attrs = (
        'gene_id "G1"; gene_name "GENE1"; transcript_id "T1"; protein_id "P1"; '
        'gene_biotype "protein_coding"; transcript_biotype "protein_coding";'
    )
    gtf = tmp_path / "ref.gtf"
    gtf.write_text(
        f'1\ttest\tgene\t100\t{99 + len(seq)}\t.\t+\t.\t{attrs}\n'
        f'1\ttest\ttranscript\t100\t{99 + len(seq)}\t.\t+\t.\t{attrs}\n'
        f'1\ttest\texon\t100\t{99 + len(seq)}\t.\t+\t.\t{attrs} exon_id "E1"; exon_number "1";\n'
        f'1\ttest\tCDS\t109\t{109 + cds_codons * 3 - 1}\t.\t+\t0\t{attrs} exon_number "1";\n'
        f'1\ttest\tstart_codon\t109\t111\t.\t+\t0\t{attrs} exon_number "1";\n'
        f'1\ttest\tstop_codon\t{109 + cds_codons * 3}\t{109 + cds_codons * 3 + 2}\t.\t+\t0\t{attrs} exon_number "1";\n'
    )
    tx_fa = tmp_path / "tx.fa"
    tx_fa.write_text(">T1\n" + seq + "\n")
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
    try:
        yield genome
    finally:
        genome.close()


def _predictor() -> TopiaryPredictor:
    model = RandomBindingPredictor(
        alleles=["HLA-A*02:01"],
        default_peptide_lengths=[9],
    )
    return TopiaryPredictor(
        models=model,
        padding_around_mutation=8,
        only_novel_epitopes=False,
    )


def test_split_cis_mnv_collapses_consistently(synthetic_coding_genome):
    # Codon 6 (0-based AA 5): genomic 124..126 = GCC (Ala).
    # 124 G>A alone -> ACC (Thr); 125 C>T alone -> GTC (Val);
    # combined cis MNV 124 GC>AT -> ATC (Ile).
    v1 = Variant("1", 124, "G", "A", synthetic_coding_genome)
    v2 = Variant("1", 125, "C", "T", synthetic_coding_genome)
    vc = VariantCollection([v1, v2])

    unphased = fragments_from_variants(vc, padding_around_mutation=8, epitope_lengths=(9,))
    assert len(unphased) == 2
    assert {f.effect for f in unphased} == {"p.A6T", "p.A6V"}

    phased = fragments_from_variants(
        vc,
        padding_around_mutation=8,
        epitope_lengths=(9,),
        phase_resolver=_AllCisResolver(),
    )
    assert len(phased) == 1
    frag = phased[0]
    assert frag.effect == "p.A6I"
    assert "I" in frag.sequence and "T" not in frag.sequence and "V" not in frag.sequence
    assert len(frag.annotations["source_variants"]) == 2

    # Consistency check: TopiaryPredictor.predict_from_variants matches fragments_from_variants.
    pred = _predictor()
    df_variants = pred.predict_from_variants(vc, phase_resolver=_AllCisResolver())
    df_fragments = pred.predict_from_fragments(phased)
    assert set(df_variants["peptide"]) == set(df_fragments["peptide"])
    assert any("I" in p for p in df_variants["peptide"])
    assert not any("T" in p or "V" in p for p in df_variants["peptide"])


def test_distant_cis_haplotype_deduplicates_members_and_preserves_disjoint_targets(
    synthetic_coding_genome,
):
    # AA 5 (genomic 125 C>T -> V) and AA 20 (genomic 170 C>T -> V): 14 unchanged A's in between.
    v1 = Variant("1", 125, "C", "T", synthetic_coding_genome)
    v2 = Variant("1", 170, "C", "T", synthetic_coding_genome)
    vc = VariantCollection([v1, v2])

    phased = fragments_from_variants(
        vc,
        padding_around_mutation=4,
        epitope_lengths=(5,),
        phase_resolver=_AllCisResolver(),
    )
    # Single joint haplotype fragment, not duplicate unphased single-variant fragments.
    assert len(phased) == 1
    frag = phased[0]
    assert len(frag.target_intervals) == 2
    assert len(frag.annotations["phased_variants"]) == 2
    assert frag.annotations["phase_source"] == "test_cis"

    # A 9-mer lying purely in the unchanged stretch ("AAAAAAAAA") must NOT be marked mutant.
    pred = _predictor()
    df = pred.predict_from_variants(vc, phase_resolver=_AllCisResolver())
    wt_gap_rows = df.loc[df["peptide"] == "AAAAAAAAA"]
    assert not wt_gap_rows.empty
    assert not wt_gap_rows["contains_mutant_residues"].any()
    mut_rows = df.loc[df["peptide"].str.contains("V")]
    assert not mut_rows.empty
    assert mut_rows["contains_mutant_residues"].all()


def test_direct_haplotype_effect_builds_fragment_via_altered_protein_interval(
    synthetic_coding_genome,
):
    tx = synthetic_coding_genome.transcript_by_id("T1")
    v1 = Variant("1", 125, "C", "T", synthetic_coding_genome)  # AA 5 A>V
    v2 = Variant("1", 155, "C", "T", synthetic_coding_genome)  # AA 15 A>V
    mutant_tx = apply_variants_to_transcript([v1, v2], tx)
    hap = HaplotypeEffect([v1, v2], tx, mutant_tx, phase_source="vcf_ps")

    assert hap.aa_mutation_start_offset is None
    assert hap.modifies_protein_sequence is True
    assert hap.altered_protein_interval == (5, 16)
    assert hap.mutant_protein_sequence != hap.original_protein_sequence

    frag = fragment_from_effect(hap, padding_around_mutation=4)
    assert frag is not None
    assert frag.source_type == "variant:haplotype"
    assert frag.target_intervals == [(4, 5), (14, 15)]
    assert frag.annotations["phase_source"] == "vcf_ps"
    assert len(frag.annotations["phased_variants"]) == 2

    from_collection = fragments_from_effects([hap], padding_around_mutation=4)
    assert len(from_collection) == 1
    assert from_collection[0].sequence == frag.sequence
    assert from_collection[0].target_intervals == frag.target_intervals


def test_germline_context_populates_germline_sequence_and_wt_comparator(
    synthetic_coding_genome,
):
    # Germline SNP at AA 3 (genomic 119 C>T: A4V); somatic SNV at AA 8 (genomic 134 C>T: A9V).
    v_germline = Variant("1", 119, "C", "T", synthetic_coding_genome)
    v_somatic = Variant("1", 134, "C", "T", synthetic_coding_genome)
    germline_ctx = GermlineContext.from_variants(VariantCollection([v_germline]))
    vc = VariantCollection([v_somatic])

    without_germline = fragments_from_variants(
        vc, padding_around_mutation=8, epitope_lengths=(9,),
    )
    with_germline = fragments_from_variants(
        vc,
        padding_around_mutation=8,
        epitope_lengths=(9,),
        germline=germline_ctx,
        phase_resolver=_AllCisResolver(),
    )
    assert len(without_germline) == 1 and len(with_germline) == 1
    f_ref = without_germline[0]
    f_germ = with_germline[0]

    assert f_ref.germline_sequence is None
    assert f_germ.germline_sequence is not None
    assert f_germ.effective_baseline == f_germ.germline_sequence
    # Mutant carries both germline V4 and somatic V9; germline baseline carries V4 + ref A9,
    # whereas unphased reference-only fragment carries no germline V4.
    assert f_germ.sequence.count("V") == 2
    assert f_germ.germline_sequence.count("V") == 1
    assert f_ref.reference_sequence is not None
    assert f_ref.reference_sequence.count("V") == 0

    # End-to-end predictor uses germline_sequence as effective_baseline for wt_peptide.
    pred = _predictor()
    df = pred.predict_from_variants(
        vc, germline=germline_ctx, phase_resolver=_AllCisResolver(),
    )
    double_v = df.loc[df["peptide"].str.count("V") == 2]
    assert not double_v.empty
    assert (double_v["wt_peptide"].str.count("V") == 1).all()


def test_unresolved_joint_cis_haplotype_fails_closed_without_ghost_fragments(
    synthetic_coding_genome,
):
    """Unresolved cis-haplotype effects suppress absorbed single-variant ghost fragments (varcode>=14.5)."""
    from varcode import EffectCollection
    from varcode.effects import Unresolved

    tx = synthetic_coding_genome.transcript_by_id("T1")
    v1 = Variant("1", 125, "C", "T", synthetic_coding_genome)
    v2 = Variant("1", 155, "C", "T", synthetic_coding_genome)
    e1 = v1.effect_on_transcript(tx)
    e2 = v2.effect_on_transcript(tx)

    # Simulate an Unresolved joint haplotype covering both v1 and v2 on T1 alongside
    # their uncollapsed single-variant effects.
    unresolved_joint = Unresolved(
        v1, tx, mechanism="germline_composition", reason="overlapping cis germline conflict",
    )
    unresolved_joint.variants = (v1, v2)

    combined = EffectCollection([e1, e2, unresolved_joint])
    # fragments_from_effects must collapse cis haplotypes and emit NO ghost fragments for v1 or v2.
    assert fragments_from_effects(combined, padding_around_mutation=4) == []

    # An uninvolved variant on the same transcript still emits normally.
    v3 = Variant("1", 170, "C", "T", synthetic_coding_genome)
    e3 = v3.effect_on_transcript(tx)
    with_uninvolved = EffectCollection([e1, e2, unresolved_joint, e3])
    frags = fragments_from_effects(with_uninvolved, padding_around_mutation=4)
    assert len(frags) == 1
    assert frags[0].variant == v3.short_description


def test_overlapping_mnv_and_constituent_snv_reconcile_under_collapse_cis(
    synthetic_coding_genome,
):
    """Allele-consistent MNV + overlapping constituent SNV reconcile under collapse_cis (varcode>=14.6.2)."""
    mnv = Variant("1", 124, "GC", "AT", synthetic_coding_genome)
    v1 = Variant("1", 124, "G", "A", synthetic_coding_genome)

    solo = fragments_from_variants(
        VariantCollection([mnv]),
        padding_around_mutation=8,
        epitope_lengths=(9,),
    )
    assert len(solo) == 1

    # Single constituent SNV + covering MNV cannot be merged by combine_cis_snvs, so
    # this exercises varcode>=14.6.2 reconcile_consistent_substitutions() under collapse_cis=True.
    phased = fragments_from_variants(
        VariantCollection([mnv, v1]),
        padding_around_mutation=8,
        epitope_lengths=(9,),
        phase_resolver=_AllCisResolver(),
    )
    assert len(phased) == 1
    assert phased[0].effect == solo[0].effect == "p.A6I"
    assert phased[0].sequence == solo[0].sequence
    assert phased[0].reference_sequence == solo[0].reference_sequence
    assert set(phased[0].annotations["phased_variants"]) == {
        mnv.short_description,
        v1.short_description,
    }
    assert phased[0].annotations["phase_source"] == "test_cis"

    pred = _predictor()
    df_variants = pred.predict_from_variants(
        VariantCollection([mnv, v1]),
        phase_resolver=_AllCisResolver(),
    )
    df_solo = pred.predict_from_variants(VariantCollection([mnv]))
    assert list(df_variants["peptide"]) == list(df_solo["peptide"])
    assert list(df_variants["wt_peptide"]) == list(df_solo["wt_peptide"])


def test_distant_cis_missense_plus_indel_excludes_unchanged_interior(
    synthetic_coding_genome,
):
    """Upstream missense + downstream in-frame insertion uses varcode>=14.7 altered_protein_intervals."""
    # Codon 4 (0-based AA 3, genomic 118..120 = GCC -> GTC = Val)
    # After codon 17 (genomic 157..159 = GCC): in-frame 3bp insertion of AAA (Lys) at 159
    # 13 unchanged Ala residues separate AA 3 and AA 17, wide enough for 9-mer wild-type interior peptides.
    v_missense = Variant("1", 119, "C", "T", synthetic_coding_genome)
    v_ins = Variant("1", 159, "", "AAA", synthetic_coding_genome)
    vc = VariantCollection([v_missense, v_ins])

    phased = fragments_from_variants(
        vc,
        padding_around_mutation=8,
        epitope_lengths=(9,),
        phase_resolver=_AllCisResolver(),
    )
    assert len(phased) == 1
    frag = phased[0]
    # Length changed (+1 AA), so 1:1 reference alignment is unavailable — disjoint targets must
    # come from varcode's native MutationEffect.altered_protein_intervals.
    assert frag.reference_sequence is None
    assert len(frag.target_intervals) == 2
    first_interval, second_interval = frag.target_intervals
    assert second_interval[0] - first_interval[1] >= 10

    # End-to-end predictor with only_novel_epitopes=True excludes pure wild-type "AAAAAAAAA"
    # interior peptides while keeping peptides overlapping the missense ("V") or insertion ("K").
    novel_pred = TopiaryPredictor(
        models=RandomBindingPredictor(
            alleles=["HLA-A*02:01"],
            default_peptide_lengths=[9],
        ),
        padding_around_mutation=8,
        only_novel_epitopes=True,
    )
    df = novel_pred.predict_from_variants(vc, phase_resolver=_AllCisResolver())
    peptides = set(df["peptide"])
    assert "AAAAAAAAA" not in peptides
    assert any("V" in pep for pep in peptides)
    assert any("K" in pep for pep in peptides)


def test_annotate_noncanonical_coding_and_cryptic_splice_policy_consistently(tmp_path):
    """varcode>=14.7 annotate_noncanonical_coding and cryptic_splice_policy work through both doors."""
    from varcode import CrypticSplicePolicy

    cds_codons = 20
    seq = "C" * 9 + "ATG" + "GCC" * (cds_codons - 1) + "TAA" + "G" * 9
    attrs = (
        'gene_id "G_NMD"; gene_name "NMDGENE"; transcript_id "T_NMD"; protein_id "P_NMD"; '
        'gene_biotype "protein_coding"; transcript_biotype "nonsense_mediated_decay";'
    )
    gtf = tmp_path / "nmd.gtf"
    gtf.write_text(
        f'1\ttest\tgene\t100\t{99 + len(seq)}\t.\t+\t.\t{attrs}\n'
        f'1\ttest\ttranscript\t100\t{99 + len(seq)}\t.\t+\t.\t{attrs}\n'
        f'1\ttest\texon\t100\t{99 + len(seq)}\t.\t+\t.\t{attrs} exon_id "E1"; exon_number "1";\n'
        f'1\ttest\tCDS\t109\t{109 + cds_codons * 3 - 1}\t.\t+\t0\t{attrs} exon_number "1";\n'
        f'1\ttest\tstart_codon\t109\t111\t.\t+\t0\t{attrs} exon_number "1";\n'
        f'1\ttest\tstop_codon\t{109 + cds_codons * 3}\t{109 + cds_codons * 3 + 2}\t.\t+\t0\t{attrs} exon_number "1";\n'
    )
    tx_fa = tmp_path / "tx.fa"
    tx_fa.write_text(">T_NMD\n" + seq + "\n")
    pep_fa = tmp_path / "pep.fa"
    pep_fa.write_text(">P_NMD\n" + "M" + "A" * (cds_codons - 1) + "\n")
    genome = Genome(
        "test_nmd_asm",
        "test_nmd_ann",
        "1",
        gtf_path_or_url=str(gtf),
        transcript_fasta_paths_or_urls=[str(tx_fa)],
        protein_fasta_paths_or_urls=[str(pep_fa)],
        cache_directory_path=str(tmp_path),
    )
    genome.species = find_species_by_name("homo_sapiens")
    genome.index()
    try:
        vc = VariantCollection([Variant("1", 125, "C", "T", genome)])
        pred = _predictor()

        # Default: NMD transcript is not annotated as coding -> empty through both doors.
        assert fragments_from_variants(vc, padding_around_mutation=8, epitope_lengths=(9,)) == []
        assert pred.predict_from_variants(vc).empty

        # Opt-in annotate_noncanonical_coding=True + CrypticSplicePolicy: both doors emit p.A6V.
        policy = CrypticSplicePolicy(min_splice_delta=0.2)
        frags = fragments_from_variants(
            vc,
            padding_around_mutation=8,
            epitope_lengths=(9,),
            annotate_noncanonical_coding=True,
            cryptic_splice_policy=policy,
        )
        assert len(frags) == 1
        assert frags[0].effect == "p.A6V"

        df = pred.predict_from_variants(
            vc,
            annotate_noncanonical_coding=True,
            cryptic_splice_policy=policy,
        )
        assert not df.empty
        assert (df["effect"] == "p.A6V").all()
        assert any("V" in pep for pep in df["peptide"])
    finally:
        genome.close()


def test_legacy_mutation_columns_use_disjoint_target_intervals_not_bounding_span():
    """Pure-WT peptides between disjoint phased mutations must not get legacy mutation bounds (#918)."""
    import pandas as pd
    from topiary import ProteinFragment
    from topiary._predictor_frames import (
        _MUTATION_END_KEY,
        _MUTATION_START_KEY,
        _SUBSEQ_OFFSET_KEY,
        _add_legacy_mutation_columns,
    )

    # Disjoint mutations at protein positions [5, 6) and [20, 21), bounding span [5, 21).
    seq = "AAAAAVAAAAAAAAAAAAAAWAAAAA"  # len 26
    frag = ProteinFragment(
        fragment_id="hap1",
        source_type="variant:haplotype",
        sequence=seq,
        target_intervals=[(5, 6), (20, 21)],
        annotations={
            _SUBSEQ_OFFSET_KEY: 0,
            _MUTATION_START_KEY: 5,
            _MUTATION_END_KEY: 21,
        },
    )
    rows = pd.DataFrame([
        {"fragment_id": "hap1", "peptide_offset": off, "peptide_length": 9, "peptide": seq[off : off + 9]}
        for off in range(len(seq) - 8)
    ])
    out = _add_legacy_mutation_columns(rows, [frag]).set_index("peptide_offset")

    # Offset 0 (0..9) overlaps ONLY [5, 6) -> (5, 6), not (5, 9).
    assert (out.at[0, "mutation_start_in_peptide"], out.at[0, "mutation_end_in_peptide"]) == (5, 6)
    # Offsets 6..11 (spanning 6..15 through 11..20) are strictly between [5, 6) and [20, 21) -> pure WT.
    for wt_off in range(6, 12):
        assert pd.isna(out.at[wt_off, "mutation_start_in_peptide"])
        assert pd.isna(out.at[wt_off, "mutation_end_in_peptide"])
    # Offset 16 (16..25) overlaps ONLY [20, 21) -> (4, 5).
    assert (out.at[16, "mutation_start_in_peptide"], out.at[16, "mutation_end_in_peptide"]) == (4, 5)
