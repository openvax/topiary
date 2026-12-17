"""Regression tests for dual-reading-frame Isovar results (e.g. CDKN2A p16INK4a / p14ARF)."""

from types import SimpleNamespace

from pyensembl import cached_release
from varcode import Variant

import topiary
from topiary import (
    fragment_from_isovar_result,
    fragments_from_isovar_result,
    fragments_from_isovar_results,
)
from topiary.io_isovar import fragments_from_variants


def _make_cdkn2a_p14arf_reads(genome, n_reads=12):
    from isovar.allele_read import AlleleRead

    tx = genome.transcript_by_id("ENST00000579755")
    exons = sorted(tx.exons, key=lambda exon: exon.start)
    del_start, del_end = 21971154, 21971156
    comp = str.maketrans("ACGT", "TGCA")
    genomic_seq = tx.sequence.translate(comp)[::-1]
    blocks = [(exon.start - 1, exon.end) for exon in exons]
    offset = 0
    del_idx = None
    for block_start, block_end in blocks:
        if block_start <= del_start < block_end:
            del_idx = offset + (del_start - block_start)
            break
        offset += block_end - block_start
    assert del_idx is not None and genomic_seq[del_idx : del_idx + 2] == "CG"
    prefix = genomic_seq[:del_idx]
    suffix = genomic_seq[del_idx + 2 :]
    junctions = tuple((blocks[i][1], blocks[i + 1][0]) for i in range(len(blocks) - 1))
    ref_blocks = []
    qpos = 0
    for block_start, block_end in blocks:
        if block_start <= del_start < block_end:
            left_len = del_start - block_start
            ref_blocks.append((qpos, qpos + left_len, block_start, del_start))
            qpos += left_len
            right_len = block_end - del_end
            ref_blocks.append((qpos, qpos + right_len, del_end, block_end))
            qpos += right_len
        else:
            block_len = block_end - block_start
            ref_blocks.append((qpos, qpos + block_len, block_start, block_end))
            qpos += block_len
    return [
        AlleleRead(
            prefix=prefix,
            allele="",
            suffix=suffix,
            name=f"arf_{i}",
            reference_blocks=tuple(ref_blocks),
            splice_junctions=junctions,
        )
        for i in range(n_reads)
    ]


def test_fragments_from_isovar_result_emits_both_cdkn2a_reading_frames():
    """CDKN2A p.A68fs emits both p16INK4a (AELLLLHGGAQL/AELLLLHGGA) and p14ARF fragments."""
    from isovar import IsovarResult, ProteinSequenceCreator
    from isovar.read_evidence import ReadEvidence

    genome = cached_release(87)
    variant = Variant("9", 21971155, "CG", "", genome)
    reads = _make_cdkn2a_p14arf_reads(genome, n_reads=12)
    evidence = ReadEvidence(
        alt_reads=reads,
        ref_reads=[],
        other_reads=[],
        trimmed_base1_start=21971155,
        trimmed_ref="CG",
        trimmed_alt="",
    )
    proteins = ProteinSequenceCreator(protein_context_peptide_length=25).sorted_protein_sequences_for_variant(
        variant, evidence
    )
    assert len(proteins) == 2
    effect = variant.effects().top_priority_effect()
    result = IsovarResult(
        variant=variant,
        read_evidence=evidence,
        predicted_effect=effect,
        sorted_protein_sequences=proteins,
    )

    frags = fragments_from_isovar_result(result)
    assert len(frags) == 2
    seqs = [f.sequence for f in frags]
    assert any("AELLLLHGGAQL" in s and "AELLLLHGGA" in s for s in seqs)
    assert any("QPLPRRPG" in s for s in seqs)
    # Each reading frame gets its own frame-consistent effect annotation.
    effects_by_hit = {
        ("p16" if "AELLLLHGGAQL" in f.sequence else "p14arf"): f.effect
        for f in frags
    }
    assert effects_by_hit["p16"] == "p.A68fs"
    assert effects_by_hit["p14arf"] == "p.G83fs"
    # Distinct fragment IDs so downstream tables never collide.
    assert len({f.fragment_id for f in frags}) == 2
    # Plural batch helper returns the exact same fragments.
    assert fragments_from_isovar_results([result]) == frags
    # Singular helper remains backwards compatible and returns the top fragment.
    top_frag = fragment_from_isovar_result(result)
    assert top_frag is not None and top_frag.sequence == frags[0].sequence


def test_fragments_from_variants_emits_both_reading_frames_from_isovar(monkeypatch):
    """fragments_from_variants(..., alignment_file=...) emits all distinct reading frames."""
    p14 = SimpleNamespace(
        amino_acids="QPLPRRPGHDDGQRPSGGAAAAPRRSPTAPTPPLSPDPCTTLPGRASWT",
        mutation_start_idx=24,
        mutation_end_idx=49,
        transcript_ids=["ENST00000579755"],
        transcript_names=["CDKN2A-004"],
        gene_name="CDKN2A",
        num_supporting_reads=440,
        num_supporting_fragments=440,
        translations=(),
        known_germline_transcript_edits=(),
        known_somatic_transcript_edits=(),
        unexplained_transcript_edits=(),
    )
    p16 = SimpleNamespace(
        amino_acids="VMMMGSARVAELLLLHGGAQLRRPRHSHPTRARRCPGGLPGH",
        mutation_start_idx=17,
        mutation_end_idx=42,
        transcript_ids=["ENST00000304494"],
        transcript_names=["CDKN2A-001"],
        gene_name="CDKN2A",
        num_supporting_reads=440,
        num_supporting_fragments=440,
        translations=(),
        known_germline_transcript_edits=(),
        known_somatic_transcript_edits=(),
        unexplained_transcript_edits=(),
    )
    fake_variant = SimpleNamespace(
        contig="9",
        start=21971155,
        ref="CG",
        alt="",
        short_description="chr9 g.21971155_21971156delCG",
        reference_name="GRCh38",
    )
    fake_result = SimpleNamespace(
        variant=fake_variant,
        predicted_effect=SimpleNamespace(
            short_description="p.A68fs",
            gene_id="ENSG00000147889",
            aa_mutation_start_offset=67,
            aa_mutation_end_offset=117,
        ),
        top_protein_sequence=p14,
        sorted_protein_sequences=[p14, p16],
        distinct_reading_frame_protein_sequences=[p14, p16],
        passes_all_filters=True,
        filter_values={},
        num_total_reads=500,
        num_ref_reads=60,
        num_alt_reads=440,
        num_other_reads=0,
        num_total_fragments=500,
        num_ref_fragments=60,
        num_alt_fragments=440,
        num_other_fragments=0,
    )
    fake_isovar = SimpleNamespace(
        __version__="2.4.0",
        ProteinSequenceCreator=lambda **kwargs: SimpleNamespace(
            max_protein_sequences_per_variant=1, **kwargs
        ),
        run_isovar=lambda **kwargs: [fake_result],
    )
    monkeypatch.setattr(topiary.io_isovar, "_check_isovar", lambda: fake_isovar)

    frags = fragments_from_variants(
        [fake_variant],
        alignment_file="fake.bam",
        epitope_lengths=(8, 9, 10, 11, 12),
    )
    assert len(frags) == 2
    assert {f.sequence for f in frags} == {p14.amino_acids, p16.amino_acids}
    assert all(f.annotations["isovar_version"] == "2.4.0" for f in frags)
