"""Biological regression tests for COLO829/HCC1395 Biognosys MS misses (#719)."""

from __future__ import annotations

from types import SimpleNamespace

import isovar
from mhctools import RandomBindingPredictor
import pandas as pd
import pytest

from topiary import (
    DEFAULT_CLASS1_EPITOPE_LENGTHS,
    DEFAULT_PROTEIN_SEQUENCE_LENGTH,
    FUSION_CALLER,
    ISOVAR_ASSEMBLY_WITH_REFERENCE_FLANK,
    PREDICTED_EFFECT_RNA_ALT_CONFIRMED,
    TopiaryPredictor,
    detect_fusion_format,
    fragment_from_isovar_result,
    fragments_from_fusions,
    fragments_from_isovar_results,
    fragments_from_variants,
    parse_junction_protein,
    read_fragments,
)
from topiary.cli.script import main


def _fake_effect(
    *,
    variant: str,
    gene: str,
    gene_id: str,
    transcript_id: str,
    transcript_name: str,
    original_protein: str,
    mutant_protein: str,
    mut_start: int,
    mut_end: int,
    short_description: str,
):
    transcript = SimpleNamespace(
        id=transcript_id,
        name=transcript_name,
        protein_sequence=original_protein,
    )
    return SimpleNamespace(
        variant=variant,
        gene_name=gene,
        gene_id=gene_id,
        transcript=transcript,
        transcript_id=transcript_id,
        transcript_name=transcript_name,
        original_protein_sequence=original_protein,
        mutant_protein_sequence=mutant_protein,
        aa_mutation_start_offset=mut_start,
        aa_mutation_end_offset=mut_end,
        short_description=short_description,
    )


# ---------------------------------------------------------------------------
# 1. Fusion ingestion: HCC1395 EIF3K--CYP39A1 (AEMLGDLSA, codon 167 aemlgdls|a)
# ---------------------------------------------------------------------------


def test_fusion_arriba_eif3k_cyp39a1_recovers_ms_peptide(tmp_path):
    # Real HCC1395 EIF3K--CYP39A1 junction within codon 167 (aemlgdls|a -> AEMLGDLSA).
    arriba_tsv = tmp_path / "arriba_fusions.tsv"
    arriba_tsv.write_text(
        "#gene1\tgene2\tbreakpoint1\tbreakpoint2\ttranscript_id1\ttranscript_id2\t"
        "reading_frame\tconfidence\tsplit_reads1\tsplit_reads2\tdiscordant_mates\tpeptide_sequence\n"
        "EIF3K\tCYP39A1\tchr19:38629972\tchr6:46639812\tENST00000248342\tENST00000275016\t"
        "in-frame\thigh\t62\t55\t32\t"
        "KLAEMLGDLS|aGLKTRVFL*\n"
        "LOWGENE\tPARTNER\tchr1:100\tchr2:200\tENST1\tENST2\t"
        "in-frame\tlow\t1\t0\t0\t"
        "MAAAA|BBBBB*\n"
        "STOPPED\tPARTNER\tchr1:100\tchr2:200\tENST3\tENST4\t"
        "in-frame\thigh\t20\t20\t5\t"
        "MAAA*AA|BBBBB*\n",
        encoding="utf-8",
    )
    assert detect_fusion_format(arriba_tsv) == "arriba"

    frags = fragments_from_fusions(
        arriba_tsv,
        sample_name="HCC1395",
        min_confidence="medium",
        min_supporting_reads=10,
    )
    assert len(frags) == 1
    frag = frags[0]
    assert frag.source_type == "fusion"
    assert frag.gene == "EIF3K--CYP39A1"
    assert frag.sample_name == "HCC1395"
    assert frag.annotations["sequence_source"] == FUSION_CALLER
    assert frag.annotations["fusion_caller"] == "arriba"
    assert frag.n_rna_alt_reads == 117
    assert frag.n_rna_alt_fragments == 149
    assert frag.provenance_of("n_rna_alt_reads") == "measured"
    # Mixed-case split-codon 'a' at index 10 -> target_intervals=[(10, 11)].
    assert frag.sequence == "KLAEMLGDLSAGLKTRVFL"
    assert frag.target_intervals == [(10, 11)]

    # End-to-end MHC prediction over the fusion fragment produces AEMLGDLSA with overlaps_target=True.
    predictor = TopiaryPredictor(
        models=RandomBindingPredictor(alleles=["HLA-B*40:01"], default_peptide_lengths=[9]),
    )
    df = predictor.predict_from_fragments(frags)
    ms_rows = df[df["peptide"] == "AEMLGDLSA"]
    assert len(ms_rows) == 1
    assert bool(ms_rows.iloc[0]["overlaps_target"]) is True
    # Purely 5' peptide KLAEMLGDL (offset 0..9, ending before index 10) must NOT overlap target.
    wt5_rows = df[df["peptide"] == "KLAEMLGDL"]
    assert len(wt5_rows) == 1
    assert bool(wt5_rows.iloc[0]["overlaps_target"]) is False


def test_fusion_star_fusion_cds_left_range_and_frameshift(tmp_path):
    sf_tsv = tmp_path / "star-fusion.fusion_predictions.abridged.coding_effect.tsv"
    # 5' CDS 1-32 (32 nt -> 10 full codons + 2 nt split codon -> aa index 10, split_codon=True).
    sf_tsv.write_text(
        "#FusionName\tJunctionReadCount\tSpanningFragCount\tLeftGene\tLeftBreakpoint\t"
        "RightGene\tRightBreakpoint\tCDS_LEFT_ID\tCDS_LEFT_RANGE\tCDS_RIGHT_ID\t"
        "PROT_FUSION_TYPE\tFUSION_TRANSL\n"
        "EIF3K--CYP39A1\t100\t49\tEIF3K^ENSG00000178982.12\tchr19:38629972:+\t"
        "CYP39A1^ENSG00000146233.10\tchr6:46639812:-\tENST00000248342\t1-32\tENST00000275016\t"
        "INFRAME\tKLAEMLGDLSAGLKTRVFL*\n"
        "FS_A--FS_B\t20\t10\tFS_A^ENSG1\tchr1:100:+\tFS_B^ENSG2\tchr2:200:+\t"
        "ENST1\t1-30\tENST2\tFRAMESHIFT\tMAAAAAAAAANOVELTAIL*\n",
        encoding="utf-8",
    )
    assert detect_fusion_format(sf_tsv) == "star_fusion"

    frags = fragments_from_fusions(sf_tsv, padding_around_junction=12)
    by_gene = {f.gene: f for f in frags}
    assert set(by_gene) == {"EIF3K--CYP39A1", "FS_A--FS_B"}

    inframe = by_gene["EIF3K--CYP39A1"]
    assert inframe.target_intervals == [(10, 11)]
    assert "AEMLGDLSA" in inframe.sequence
    assert inframe.n_rna_alt_reads == 100
    assert inframe.n_rna_alt_fragments == 149

    fs = by_gene["FS_A--FS_B"]
    assert fs.effect_type == "FrameshiftFusion"
    assert fs.target_intervals == [(10, len(fs.sequence))]
    assert fs.sequence.endswith("NOVELTAIL")


def test_parse_junction_protein_clean_boundary_only_marks_crossing_peptides():
    # All-lowercase 'aemlgdls|a' has uniform case -> clean boundary at index 8: [(8, 8)].
    seq, intervals, j_pos = parse_junction_protein("KKLAEMLGDLS|AGLKTRVFL".lower())
    assert seq == "KKLAEMLGDLSAGLKTRVFL"
    assert j_pos == 11
    assert intervals == [(11, 11)]

    # Verify strict junction crossing: peptides ending at 11 or starting at 11 do NOT overlap!
    frag = fragments_from_fusions(
        [{"gene1": "EIF3K", "gene2": "CYP39A1", "peptide_sequence": "KKLAEMLGDLS|AGLKTRVFL"}],
        format="generic",
    )[0]
    assert frag.peptide_overlaps_target(3, 9) is True   # AEMLGDLSA (3..12 crosses 11)
    assert frag.peptide_overlaps_target(2, 9) is False  # KLAEMLGDL (2..11 ends at 11)
    assert frag.peptide_overlaps_target(11, 9) is False  # AGLKTRVFL (11..20 starts at 11)


def test_fusion_isovar_candidate_set_delegation(tmp_path):
    cset = isovar.RNACandidateSet(
        sample_id="HCC1395",
        source="isovar",
        candidates=(
            isovar.RNACandidate(
                candidate_id="fus_1",
                kind="fusion",
                amino_acids="KLAEMLGDLSAGLKTRVFL",
                nucleotide_sequence="AAACTGGCCGAAATGCTGGGCGATCTGAGCGCCGGCCTGAAAACCCGCGTGTTTCTGTAA",
                target_intervals=((10, 11),),
                ends_with_stop_codon=True,
                starts_at_reference_start=False,
                completeness="partial",
                partial=False,
                ambiguous=False,
                rna_support=isovar.RNASupport(reads=149, fragments=149),
                gene_ids=("ENSG00000178982", "ENSG00000146233"),
                gene_names=("EIF3K", "CYP39A1"),
                species="human",
                origin={"fusion_id": "EIF3K--CYP39A1"},
            ),
        ),
    )
    iso_path = tmp_path / "fusions.json.gz"
    isovar.write_rna_candidates(cset, iso_path)
    assert detect_fusion_format(iso_path) == "isovar"
    frags = fragments_from_fusions(iso_path)
    assert len(frags) == 1
    assert frags[0].source_type == "sv:fusion_rna_assembled"
    assert "AEMLGDLSA" in frags[0].sequence


# ---------------------------------------------------------------------------
# 2. Truncated short-read Isovar flanks: COLO829 EPHB4 & HCC1395 GALK2
# ---------------------------------------------------------------------------


def test_extend_from_predicted_effect_rescues_colo829_ephb4_12mer():
    # Real COLO829 EPHB4 p.P346L: RNA assembled only 3 aa right flank ('LES'),
    # amputating GGREDLTY of MS-confirmed 12-mer LLESGGREDLTY.
    assembled_seq = "PPSAPRSVVSRLNGSSLHLEWSALLES"
    full_wt = "MMMMMPPSAPRSVVSRLNGSSLHLEWSAPLESGGREDLTYAVRCRECRPGGSCAPC"
    full_mut = "MMMMMPPSAPRSVVSRLNGSSLHLEWSALLESGGREDLTYAVRCRECRPGGSCAPC"
    mut_idx = full_mut.index("WSALLES") + 3  # position of P->L

    effect = _fake_effect(
        variant="chr7:100819817:G>A",
        gene="EPHB4",
        gene_id="ENSG00000196411",
        transcript_id="ENST00000358173",
        transcript_name="EPHB4-201",
        original_protein=full_wt,
        mutant_protein=full_mut,
        mut_start=mut_idx,
        mut_end=mut_idx + 1,
        short_description="p.P346L",
    )
    result = SimpleNamespace(
        variant="chr7:100819817:G>A",
        predicted_effect=effect,
        passes_all_filters=True,
        num_total_reads=80,
        num_total_fragments=60,
        num_alt_reads=25,
        num_alt_fragments=20,
        num_ref_reads=55,
        num_ref_fragments=40,
        top_protein_sequence=SimpleNamespace(
            amino_acids=assembled_seq,
            mutation_start_idx=23,
            mutation_end_idx=24,
            gene_name="EPHB4",
            transcript_ids=["ENST00000358173"],
            transcript_names=["EPHB4-201"],
            num_supporting_reads=22,
            num_supporting_fragments=18,
        ),
    )

    # Default (opt-out) preserves exact historical truncated sequence.
    default_frag = fragment_from_isovar_result(result)
    assert default_frag is not None
    assert default_frag.sequence == assembled_seq
    assert "LLESGGREDLTY" not in default_frag.sequence
    assert default_frag.annotations["sequence_source"] == "isovar_assembly"

    # Opt-in flank extension recovers full 12-mer LLESGGREDLTY with honest provenance.
    ext_frag = fragment_from_isovar_result(result, min_flank_aa=14)
    assert ext_frag is not None
    assert "LLESGGREDLTY" in ext_frag.sequence
    assert ext_frag.target_intervals == [(23, 24)]
    assert ext_frag.annotations["sequence_source"] == ISOVAR_ASSEMBLY_WITH_REFERENCE_FLANK
    assert ext_frag.annotations["rna_assembled_interval"] == [0, len(assembled_seq)]
    assert ext_frag.annotations["rna_assembled_sequence"] == assembled_seq
    assert ext_frag.n_rna_alt_reads == 25

    # Live 12-mer MHC prediction recovers LLESGGREDLTY with overlaps_target=True.
    predictor = TopiaryPredictor(
        models=RandomBindingPredictor(
            alleles=["HLA-A*01:01"],
            default_peptide_lengths=list(DEFAULT_CLASS1_EPITOPE_LENGTHS),
        )
    )
    df = predictor.predict_from_fragments([ext_frag])
    hit = df[df["peptide"] == "LLESGGREDLTY"]
    assert len(hit) == 1
    assert bool(hit.iloc[0]["overlaps_target"]) is True


def test_extend_from_predicted_effect_rescues_hcc1395_galk2_11mer_and_refuses_divergent_flank():
    # Real HCC1395 GALK2 p.A186S: Illumina assembled 29 aa (4-aa right flank EEGT),
    # amputating AKLIEF of MS-confirmed 11-mer SEEGTAKLIEF.
    assembled_seq = "EICAKSERYIGTEGGGMDQSISFLSEEGT"
    full_mut = "MMMMMEICAKSERYIGTEGGGMDQSISFLSEEGTAKLIEFSPLRATDVKLPSGA"
    full_wt = "MMMMMEICAKSERYIGTEGGGMDQSISFLAEEGTAKLIEFSPLRATDVKLPSGA"
    mut_idx = full_mut.index("FLSEEGT") + 2

    effect = _fake_effect(
        variant="chr15:49282071:G>T",
        gene="GALK2",
        gene_id="ENSG00000166123",
        transcript_id="ENST00000299155",
        transcript_name="GALK2-201",
        original_protein=full_wt,
        mutant_protein=full_mut,
        mut_start=mut_idx,
        mut_end=mut_idx + 1,
        short_description="p.A186S",
    )
    # Also include a phased germline residue on the unextended LEFT flank (position 0: E->K)
    # to verify per-side verification preserves phased RNA variants while extending the matching right flank!
    phased_assembled = "KICAKSERYIGTEGGGMDQSISFLSEEGT"
    result = SimpleNamespace(
        variant="chr15:49282071:G>T",
        predicted_effect=effect,
        passes_all_filters=True,
        num_alt_reads=12,
        num_alt_fragments=10,
        top_protein_sequence=SimpleNamespace(
            amino_acids=phased_assembled,
            mutation_start_idx=24,
            mutation_end_idx=25,
            gene_name="GALK2",
            transcript_ids=["ENST00000299155"],
            transcript_names=["GALK2-201"],
            num_supporting_reads=12,
            num_supporting_fragments=10,
        ),
    )
    ext = fragment_from_isovar_result(result, min_flank_aa=14)
    assert ext is not None
    assert ext.sequence.startswith("KICAKSERY")  # phased left flank preserved
    assert "SEEGTAKLIEF" in ext.sequence        # truncated right flank extended
    assert ext.annotations["sequence_source"] == ISOVAR_ASSEMBLY_WITH_REFERENCE_FLANK

    # Divergent right flank (e.g. frameshift/splice difference) must NOT be extended!
    divergent_result = SimpleNamespace(
        variant="chr15:49282071:G>T",
        predicted_effect=effect,
        passes_all_filters=True,
        top_protein_sequence=SimpleNamespace(
            amino_acids=assembled_seq[:-2] + "QQ",
            mutation_start_idx=24,
            mutation_end_idx=25,
            gene_name="GALK2",
            transcript_ids=["ENST00000299155"],
            transcript_names=["GALK2-201"],
        ),
    )
    untouched = fragment_from_isovar_result(divergent_result, min_flank_aa=14)
    assert untouched is not None
    assert untouched.sequence == assembled_seq[:-2] + "QQ"
    assert untouched.annotations["sequence_source"] == "isovar_assembly"


# ---------------------------------------------------------------------------
# 3. RNA-ALT-confirmed fallback: COLO829 NOMO2 p.S687F (FIDSEPALV)
# ---------------------------------------------------------------------------


def test_rna_alt_fallback_rescues_colo829_nomo2_and_skips_zero_alt_reads(monkeypatch):
    full_wt = "GGGGGGGGGGGGGGSDSEPALVLGPLKSVQELRRGGGG"
    full_mut = "GGGGGGGGGGGGGGFIDSEPALVLGPLKSVQELRRGGGG"
    # NOMO2 p.S687F at index 14 ('F' of FIDSEPALV, wait keep 1:1 length).
    full_wt = "GGGGGGGGGGGGGGSIDSEPALVLGPLKSVQELRRGGGG"
    mut_idx = 14

    effect = _fake_effect(
        variant="chr16:18520978:G>A",
        gene="NOMO2",
        gene_id="ENSG00000183161",
        transcript_id="ENST00000381474",
        transcript_name="NOMO2-201",
        original_protein=full_wt,
        mutant_protein=full_mut,
        mut_start=mut_idx,
        mut_end=mut_idx + 1,
        short_description="p.S687F",
    )
    # 46 alt reads / 40 alt fragments, but 0 assembled proteins (passes_all_filters=False).
    nomo2_result = SimpleNamespace(
        variant="chr16:18520978:G>A",
        predicted_effect=effect,
        passes_all_filters=False,
        num_total_reads=143,
        num_total_fragments=120,
        num_alt_reads=46,
        num_alt_fragments=40,
        num_ref_reads=95,
        num_ref_fragments=78,
        num_other_reads=2,
        num_other_fragments=2,
        top_protein_sequence=None,
    )
    zero_alt_result = SimpleNamespace(
        variant="chr16:18520978:G>A",
        predicted_effect=effect,
        passes_all_filters=False,
        num_total_reads=95,
        num_total_fragments=78,
        num_alt_reads=0,
        num_alt_fragments=0,
        num_ref_reads=95,
        num_ref_fragments=78,
        top_protein_sequence=None,
    )

    # Default ("never") returns None.
    assert fragment_from_isovar_result(nomo2_result) is None

    # reference_fallback="rna_alt" rescues NOMO2 with honest provenance and measured alt counts.
    rescued = fragment_from_isovar_result(
        nomo2_result,
        reference_fallback="rna_alt",
        min_rna_alt_reads=3,
    )
    assert rescued is not None
    assert rescued.source_type == "variant:rna_alt_confirmed"
    assert rescued.annotations["sequence_source"] == PREDICTED_EFFECT_RNA_ALT_CONFIRMED
    assert rescued.annotations["rna_assembly_failed"] is True
    assert rescued.n_rna_alt_reads == 46
    assert rescued.n_rna_alt_fragments == 40
    assert rescued.n_rna_ref_reads == 95
    assert rescued.n_rna_alt_reads_supporting_protein_sequence is None
    assert rescued.provenance_of("n_rna_alt_reads") == "measured"
    assert "FIDSEPALV" in rescued.sequence

    # Zero RNA alt reads must NEVER trigger reference_fallback="rna_alt".
    assert (
        fragment_from_isovar_result(zero_alt_result, reference_fallback="rna_alt")
        is None
    )
    assert len(
        fragments_from_isovar_results(
            [nomo2_result, zero_alt_result],
            reference_fallback="rna_alt",
        )
    ) == 1

    # reference_fallback="always" keeps measured RNA-ALT provenance when alt reads exist
    # and emits plain varcode_translation when 0 alt reads exist.
    both = fragments_from_isovar_results(
        [nomo2_result, zero_alt_result],
        reference_fallback="always",
    )
    assert len(both) == 2
    assert both[0].annotations["sequence_source"] == PREDICTED_EFFECT_RNA_ALT_CONFIRMED
    assert both[0].n_rna_alt_reads == 46
    assert both[1].annotations["sequence_source"] == "varcode_translation"
    assert both[1].n_rna_alt_reads is None

    # Invalid reference_fallback values fail loudly (including legacy booleans).
    with pytest.raises(ValueError, match="reference_fallback"):
        fragment_from_isovar_result(nomo2_result, reference_fallback="typo")
    with pytest.raises(ValueError, match="reference_fallback"):
        fragment_from_isovar_result(nomo2_result, reference_fallback=True)  # type: ignore[arg-type]

    # Verify fragments_from_variants also wires reference_fallback="rna_alt" cleanly
    # even with require_passing_filters=True.
    from .test_isovar_run import _fake

    _fake(monkeypatch, [nomo2_result, zero_alt_result])
    frags = fragments_from_variants(
        ["v1", "v2"],
        alignment_file=object(),
        require_passing_filters=True,
        reference_fallback="rna_alt",
        min_rna_alt_reads=3,
    )
    assert len(frags) == 1
    assert frags[0].source_type == "variant:rna_alt_confirmed"
    assert "FIDSEPALV" in frags[0].sequence


# ---------------------------------------------------------------------------
# 4. Class I 12-mer coverage + CLI --fusions end-to-end
# ---------------------------------------------------------------------------


def test_default_class1_epitope_lengths_include_12mers():
    assert DEFAULT_CLASS1_EPITOPE_LENGTHS == (8, 9, 10, 11, 12)
    assert DEFAULT_PROTEIN_SEQUENCE_LENGTH == 23


def test_detect_fusion_format_sniffs_extensionless_json(tmp_path):
    import gzip
    import json

    payload = {"candidates": []}
    plain = tmp_path / "isovar_fusions_no_ext"
    plain.write_text(json.dumps(payload), encoding="utf-8")
    assert detect_fusion_format(plain) == "isovar"

    gz = tmp_path / "isovar_fusions_gzipped_no_ext"
    with gzip.open(gz, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)
    assert detect_fusion_format(gz) == "isovar"


def test_isovar_sv_retained_intron_candidate_recovers_stk3_epitope():
    """Isovar 1.123+/2.x SV-proximal retained-intron candidate (HCC1395 STK3) preserves provenance."""
    from isovar import RNACandidate, RNASupport
    from topiary import fragment_from_rna_candidate

    # Modeled on HCC1395 STK3 p.D317VfsTer64 (isovar#826) carrying MS hit YLSVILLKY.
    codons = {
        "A": "GCT", "C": "TGT", "D": "GAT", "E": "GAA", "F": "TTT",
        "G": "GGT", "H": "CAT", "I": "ATT", "K": "AAA", "L": "CTG",
        "M": "ATG", "N": "AAT", "P": "CCT", "Q": "CAA", "R": "CGT",
        "S": "TCT", "T": "ACT", "V": "GTT", "W": "TGG", "Y": "TAT",
    }
    novel_tail = "VCNYLQKVDFFLLSYLSVILLKYIKSTYCFTIQVRYVFSLNLKIYLVCLICLLSFSDVLRISD"
    prefix = "MKKKLLVLLVAAAGG"
    seq = prefix + novel_tail
    candidate = RNACandidate(
        candidate_id="sv_stk3_irt",
        kind="sv",
        amino_acids=seq,
        nucleotide_sequence="".join(codons[aa] for aa in seq) + "TAA",
        target_intervals=((len(prefix), len(seq)),),
        ends_with_stop_codon=True,
        starts_at_reference_start=False,
        completeness="partial",
        partial=True,
        ambiguous=False,
        rna_support=RNASupport(reads=42, fragments=42),
        gene_ids=("ENSG00000104375",),
        gene_names=("STK3",),
        transcript_ids=("ENST00000436522",),
        species="human",
        origin={
            "event_id": "t(3;8)_stk3",
            "sv_type": "BND",
            "source_kind": "sv_rna_retained_intron",
            "linkage_status": "regional_retained_intron",
            "somatic_causation_proven": False,
        },
    )
    fragment = fragment_from_rna_candidate(candidate, sample_name="HCC1395")
    assert fragment.source_type == "variant:sv_rna_assembled"
    assert fragment.n_rna_alt_fragments_supporting_protein_sequence == 42
    assert fragment.annotations["isovar_origin"]["source_kind"] == "sv_rna_retained_intron"
    assert fragment.annotations["isovar_origin"]["linkage_status"] == "regional_retained_intron"
    assert fragment.annotations["isovar_origin"]["somatic_causation_proven"] is False

    predictor = TopiaryPredictor(
        models=RandomBindingPredictor(
            alleles=["HLA-A*02:01"],
            default_peptide_lengths=[9],
        ),
        only_novel_epitopes=True,
    )
    df = predictor.predict_from_fragments([fragment])
    assert "YLSVILLKY" in set(df["peptide"])
    assert df.loc[df["peptide"] == "YLSVILLKY", "overlaps_target"].all()


def test_cli_fusions_end_to_end_and_validation(tmp_path, capsys):
    arriba_tsv = tmp_path / "fusions.tsv"
    arriba_tsv.write_text(
        "#gene1\tgene2\tbreakpoint1\tbreakpoint2\ttranscript_id1\ttranscript_id2\t"
        "reading_frame\tconfidence\tsplit_reads1\tsplit_reads2\tdiscordant_mates\tpeptide_sequence\n"
        "EIF3K\tCYP39A1\tchr19:38629972\tchr6:46639812\tENST00000248342\tENST00000275016\t"
        "in-frame\thigh\t62\t55\t32\tKLAEMLGDLS|aGLKTRVFL*\n",
        encoding="utf-8",
    )
    out_frags = tmp_path / "fusions_frags.tsv"
    out_csv = tmp_path / "fusions_preds.csv"

    rc = main(
        [
            "--fusions", str(arriba_tsv),
            "--min-fusion-reads", "10",
            "--sample-name", "HCC1395",
            "--output-fragments", str(out_frags),
            "--mhc-predictor", "random",
            "--mhc-alleles", "HLA-B*40:01",
            "--mhc-epitope-lengths", "8,9,10,11,12",
            "--output-csv", str(out_csv),
        ]
    )
    assert rc == 0
    frags = read_fragments(out_frags)
    assert len(frags) == 1
    assert frags[0].gene == "EIF3K--CYP39A1"

    df = pd.read_csv(out_csv)
    assert "AEMLGDLSA" in set(df["peptide"])
    assert 12 in set(df["peptide_length"])

    # Invalid flag combinations fail loudly.
    for bad_argv, expected in (
        (["--min-flank-aa", "14", "--fasta", "x.fa", "--mhc-predictor", "random", "--mhc-alleles", "HLA-A*02:01"], "--min-flank-aa requires --bam"),
        (["--reference-fallback", "rna_alt", "--fasta", "x.fa", "--mhc-predictor", "random", "--mhc-alleles", "HLA-A*02:01"], "--reference-fallback requires --bam"),
        (["--min-rna-alt-reads", "3", "--fasta", "x.fa", "--mhc-predictor", "random", "--mhc-alleles", "HLA-A*02:01"], "--min-rna-alt-reads requires --reference-fallback"),
        (["--min-fusion-reads", "3", "--fasta", "x.fa", "--mhc-predictor", "random", "--mhc-alleles", "HLA-A*02:01"], "--min-fusion-reads requires --fusions"),
        (["--fusion-padding", "12", "--fasta", "x.fa", "--mhc-predictor", "random", "--mhc-alleles", "HLA-A*02:01"], "--fusion-padding requires --fusions"),
    ):
        with pytest.raises(SystemExit) as exc:
            main(bad_argv)
        assert exc.value.code in (1, 2)
        assert expected in capsys.readouterr().err
