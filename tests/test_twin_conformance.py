"""Conformance of public fragment producers on the same protein coordinates."""

from types import SimpleNamespace

import isovar
import pandas as pd
import pytest

from topiary import (
    ProteinFragment,
    detect_fusion_format,
    fragment_from_effect,
    fragments_from_fusions,
    fragments_from_isovar,
    parse_junction_protein,
    read_fragments,
    write_fragments,
    write_isovar_results,
)

from topiary.proteome import (
    filter_contexts_for_capability,
    prepare_predictor_inputs,
    resolve_predictor_capability,
)

# EIF3K--CYP39A1 protein context from the HCC1395 recall fixture.
SEQUENCE = "KLAEMLGDLSAGLKTRVFL"
ROW = dict(gene1="EIF3K", gene2="CYP39A1", peptide_sequence="KLAEMLGDLS|AGLKTRVFL")
STAR = dict(
    FusionName="EIF3K--CYP39A1", LeftGene="EIF3K", RightGene="CYP39A1",
    FUSION_TRANSL=SEQUENCE, CDS_LEFT_RANGE="1-30", JunctionReadCount=8, SpanningFragCount=4,
)


def fusion_set(intervals):
    candidate = isovar.RNACandidate(
        candidate_id="fusion1", kind="fusion", amino_acids=SEQUENCE,
        nucleotide_sequence="AAACTGGCCGAAATGCTGGGCGATCTGAGCGCCGGCCTGAAAACCCGCGTGTTTCTGTAA",
        target_intervals=intervals, ends_with_stop_codon=True,
        starts_at_reference_start=False, completeness="partial", partial=True, ambiguous=False,
        rna_support=isovar.RNASupport(reads=2, fragments=1, scope="junction"),
        gene_names=("EIF3K", "CYP39A1"), origin={"fusion_id": "EIF3K--CYP39A1"},
        reference_protein=SEQUENCE, counterfactual_protein=SEQUENCE,
    )
    return isovar.RNACandidateSet(sample_id="HCC1395", source="isovar", candidates=(candidate,))


def effect_fragment(interval):
    a, b = interval
    return fragment_from_effect(SimpleNamespace(
        mutant_protein_sequence=SEQUENCE, original_protein_sequence=SEQUENCE,
        aa_mutation_start_offset=a, aa_mutation_end_offset=b,
        gene_name="EIF3K", gene_id=None, transcript_id=None, transcript_name=None,
        short_description="fusion", variant=None,
    ), padding_around_mutation=20)


TWINS = (
    effect_fragment,
    lambda iv: ProteinFragment.from_junction(
        sequence=SEQUENCE, junction_position=iv[0], split_codon=iv == (10, 11),
        novel_downstream=iv[1] == len(SEQUENCE),
    ),
    lambda iv: fragments_from_isovar(fusion_set((iv,)))[0],
    lambda iv: fragments_from_fusions(dict(
        STAR, CDS_LEFT_RANGE="1-32" if iv == (10, 11) else "1-30",
        PROT_FUSION_TYPE="FRAMESHIFT" if iv[1] == len(SEQUENCE) else "INFRAME",
    ))[0],
    lambda iv: fragments_from_fusions(dict(
        ROW, split_codon=iv == (10, 11), reading_frame="out-of-frame" if iv[1] == len(SEQUENCE) else "in-frame",
    ), format="generic")[0],
)


@pytest.mark.parametrize("interval,expected", [
    ((10, 10), range(3, 10)),
    ((10, 11), range(3, 11)),
    ((10, 19), range(3, 12)),
])
def test_identical_target_windows_across_producers(interval, expected):
    for produce in TWINS:
        f = produce(interval)
        assert f.sequence == SEQUENCE
        assert f.target_intervals == [interval]
        assert [i for i in range(12) if f.peptide_overlaps_target(i, 8)] == list(expected)


def representations(row, tmp_path):
    df = pd.DataFrame([row])
    table = tmp_path / "fusions.tsv.gz"
    df.to_csv(table, sep="\t", index=False)
    return table, df, row, [row], iter([row])


@pytest.mark.parametrize("row,fmt", [
    (STAR, "star_fusion"),
    (dict(ROW, supporting_reads=2, breakpoint1="chr1:2"), "generic"),
    (dict(ROW, split_reads1=6, split_reads2=2, discordant_mates=4), "arriba"),
])
def test_table_representation_keeps_identity_geometry_and_support(row, fmt, tmp_path):
    for override in (None, fmt):
        for source in representations(row, tmp_path):
            f, = fragments_from_fusions(source, format=override)
            assert f.target_intervals == [(10, 10)]
            assert f.n_rna_alt_reads == (2 if fmt == "generic" else 8)
            assert f.annotations["rna_support_scope"] == "fusion_call"
            assert f.provenance_of("n_rna_alt_reads_supporting_protein_sequence") == "approximated"
            if fmt == "star_fusion":
                assert f.annotations["fusion_spanning_fragments"] == 4
            if fmt == "arriba":
                assert f.annotations["fusion_discordant_mates"] == 4
            assert f.n_rna_alt_fragments == (None if fmt == "generic" else 12)
            assert f.to_dict() == fragments_from_fusions(row, format=fmt)[0].to_dict()
    for source in representations(row, tmp_path):
        assert detect_fusion_format(source) == fmt


def test_missing_translation_column_is_distinct_from_no_calls(tmp_path, caplog):
    untranslated = {k: v for k, v in STAR.items() if k != "FUSION_TRANSL"}
    for fmt in (None, "star_fusion"):
        for source in representations(untranslated, tmp_path):
            with pytest.raises(ValueError, match="FUSION_TRANSL.*coding-effect"):
                fragments_from_fusions(source, format=fmt, min_supporting_reads=100)
    empty = pd.DataFrame(columns=list(STAR))
    path = tmp_path / "header.tsv"
    empty.to_csv(path, sep="\t", index=False)
    assert fragments_from_fusions(path) == fragments_from_fusions(empty) == []
    assert len(fragments_from_fusions([STAR, dict(STAR, FUSION_TRANSL=".")])) == 1
    assert "1 untranslated" in caplog.text


@pytest.mark.parametrize("value", [0, "0", 0.0])
def test_measured_zero_is_never_replaced_by_reads(value, tmp_path):
    row = dict(ROW, supporting_reads=2, spanning_fragments=value)
    for source in representations(row, tmp_path):
        f, = fragments_from_fusions(source)
        assert (f.n_rna_alt_reads, f.n_rna_alt_fragments) == (2, 0)
        assert f.provenance_of("n_rna_alt_fragments") == "measured"
    for source in representations(row, tmp_path):
        assert fragments_from_fusions(source, min_supporting_reads=1) == []
    f, = fragments_from_fusions(dict(row, spanning_fragments=pd.NA), min_supporting_reads=2)
    assert f.rna_evidence_subject() == "reads"
    assert f.n_rna_alt_fragments is None
    assert "n_rna_alt_fragments" not in f.field_provenance


@pytest.mark.parametrize("invalid", [-1, "-1", 0.5, "2.1", "inf", True, "many"])
def test_invalid_support_names_its_row(invalid):
    with pytest.raises(ValueError, match="generic row 2.*supporting_reads"):
        fragments_from_fusions([ROW, dict(ROW, supporting_reads=invalid)])


@pytest.mark.parametrize("row", [
    dict(ROW, peptide_sequence=SEQUENCE), dict(STAR, CDS_LEFT_RANGE=None),
    dict(STAR, CDS_LEFT_RANGE="three"), dict(STAR, CDS_LEFT_RANGE="1-900"),
    dict(ROW, peptide_sequence="KL!AEMLGDLS|AGLKTRVFL"), dict(ROW, peptide_sequence="KL|A!"),
    dict(ROW, peptide_sequence="K||L"), dict(ROW, junction_position=9),
])
def test_unlocalized_or_corrupt_fusion_cannot_become_a_target(row):
    with pytest.raises(ValueError, match="row 1"):
        fragments_from_fusions(row)


def test_supported_caller_formatting_preserves_residue_positions():
    assert parse_junction_protein("K?A|GL*") == ("KXAGL", [(3, 3)], 3)
    assert parse_junction_protein("KLa|GL") == parse_junction_protein("KL|aGL")
    assert parse_junction_protein("KL*A|GL") is None
    assert parse_junction_protein("KLA|*") is None
    with pytest.raises(ValueError, match="junction position"):
        parse_junction_protein("KLAGL*", junction_index=42)
    f, = fragments_from_fusions(dict(STAR, FUSION_TRANSL=ROW["peptide_sequence"].replace("|", "^")))
    assert f.target_intervals == [(10, 10)]


def test_unlocalized_isovar_fusion_fails_at_both_entry_points():
    source = fusion_set(())
    for load in (fragments_from_fusions, fragments_from_isovar):
        with pytest.raises(ValueError, match="junction target.*fusion1"):
            load(source)


def test_isovar_support_and_padding_survive_all_routes(tmp_path):
    source = fusion_set(((10, 11),))
    path = tmp_path / "candidate.json.gz"
    isovar.write_rna_candidates(source, path, write_tsv=False)
    for data in (source, source.to_dict(), path):
        assert detect_fusion_format(data) == "isovar"
        assert fragments_from_fusions(data, min_supporting_reads=2, padding_around_junction=2) == []
        full, = fragments_from_fusions(data)
        f, = fragments_from_fusions(data, min_supporting_reads=1, padding_around_junction=2)
        assert f.sequence == f.germline_sequence == f.reference_sequence == SEQUENCE[8:13]
        assert f.target_intervals == [(2, 3)]
        assert f.sample_name == "HCC1395"
        assert f.annotations["source_sequence_offset"] == 8
        assert f.annotations["source_sequence_length"] == len(SEQUENCE)
        assert f.annotations["source_fragment_id"] == full.fragment_id
        assert f.annotations["isovar_partial"]
        assert f.annotations["rna_support_scope"] == "junction"
        assert f.provenance_of("n_rna_alt_reads_supporting_protein_sequence") == "measured"
        assert f.annotations["isovar_origin"] == full.annotations["isovar_origin"]
        assert f.field_provenance == full.field_provenance
        for options in (dict(min_confidence="high"), dict(include_frameshifts=False)):
            with pytest.raises(ValueError, match="Isovar"):
                fragments_from_fusions(data, **options)


def test_same_sequence_keeps_each_origin_and_rejects_conflicting_counts(tmp_path):
    a = dict(ROW, transcript_id1="T1", transcript_id2="T2", breakpoint1="chr1:2", supporting_reads=2)
    rows = [a, dict(a, breakpoint1="chr1:30", supporting_reads=30),
            dict(a, transcript_id2="T3"), dict(a, caller="other")]
    expected = fragments_from_fusions(rows)
    assert len(expected) == len({f.fragment_id for f in expected}) == 4
    assert [f.n_rna_alt_reads for f in expected] == [2, 30, 2, 2]
    path = tmp_path / "frags.tsv"
    write_fragments(fragments_from_fusions([*reversed(rows), a]), path)
    assert [f.to_dict() for f in read_fragments(path)] == [f.to_dict() for f in reversed(expected)]
    with pytest.raises(ValueError, match="Conflicting records"):
        fragments_from_fusions([a, dict(a, supporting_reads=4)], min_supporting_reads=3)


def test_frame_and_confidence_filters_require_a_classification():
    for options in (dict(include_frameshifts=False), dict(include_out_of_frame=False)):
        for frame in (None, "unknown"):
            with pytest.raises(ValueError, match="reading frame"):
                fragments_from_fusions(dict(ROW, reading_frame=frame), **options)
        assert fragments_from_fusions(dict(ROW, reading_frame="out-of-frame"), **options) == []
        assert len(fragments_from_fusions(dict(ROW, reading_frame="in-frame"), **options)) == 1
    with pytest.raises(ValueError, match="confidence tier"):
        fragments_from_fusions(ROW, min_confidence="high")


def test_padding_is_relative_to_the_original_translation():
    full, = fragments_from_fusions(ROW)
    smaller = full.window_around_targets(5).window_around_targets(2)
    direct, = fragments_from_fusions(ROW, padding_around_junction=2)
    assert direct.to_dict() == smaller.to_dict()
    assert direct.annotations["fusion_junction_position"] == 2
    assert direct.annotations["source_sequence_offset"] == 8
    assert direct.sequence == SEQUENCE[8:12]
    assert direct.target_intervals == [(2, 2)]
    assert fragments_from_fusions(ROW, padding_around_junction=0) == []
    assert not full.window_around_targets(0)


def test_fusion_support_stays_with_each_sample_and_breakpoint(tmp_path):
    from mhctools import RandomBindingPredictor
    from topiary import TopiaryPredictor

    row = dict(ROW, sample_name="A", breakpoint1="chr1:2", supporting_reads=2)
    rows = [row, dict(row, sample_name="B", supporting_reads=7),
            dict(row, breakpoint1="chr1:3", supporting_reads=4)]
    fragments = fragments_from_fusions(rows, padding_around_junction=7)
    path = tmp_path / "origins.tsv"
    write_fragments(fragments, path)
    predictor = TopiaryPredictor(
        models=RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[8]),
        only_novel_epitopes=True,
    )
    predictions = predictor.predict_from_fragments(read_fragments(path))
    assert len(predictions) == 21
    assert set(predictions.peptide_offset) == set(range(7))
    assert set(zip(predictions.sample_name, predictions.fragment_id, predictions.n_rna_alt_reads)) == {
        ("A", fragments[0].fragment_id, 2), ("B", fragments[0].fragment_id, 7),
        ("A", fragments[2].fragment_id, 4),
    }


def test_fusion_gene_expression_matches_partners_uniformly_across_doors(tmp_path):
    from topiary.rna import (
        PATIENT_BULK_RNA_SOURCE,
        attach_expression_to_fragments,
        load_bulk_gene_expression,
        load_gene_expression,
    )

    # Arriba / generic row with no gene_id: only symbols EIF3K (5') and CYP39A1 (3').
    symbol_tsv = tmp_path / "symbol_tpm.tsv"
    symbol_tsv.write_text("gene_symbol\ttpm\nEIF3K\t42.0\nCYP39A1\t18.0\n", encoding="utf-8")
    symbol_lookup = load_bulk_gene_expression(symbol_tsv)
    symbol_table = load_gene_expression(symbol_tsv)
    symbol_dict = {"EIF3K": 42.0, "CYP39A1": 18.0}

    for source in (symbol_dict, symbol_lookup, symbol_table):
        direct, = fragments_from_fusions(ROW, gene_expression=source)
        attached, = attach_expression_to_fragments(fragments_from_fusions(ROW), source)
        for frag in (direct, attached):
            assert frag.gene_expression == pytest.approx(42.0)
            assert frag.provenance_of("gene_expression") == "measured"
            assert frag.annotations["gene_expression_source"] == PATIENT_BULK_RNA_SOURCE

    # STAR-Fusion row where only the 3' partner Ensembl ID is present in the lookup.
    star_with_ids = dict(
        STAR,
        LeftGene="EIF3K^ENSG00000178982.12",
        RightGene="CYP39A1^ENSG00000146233.10",
    )
    partner2_tsv = tmp_path / "partner2_tpm.tsv"
    partner2_tsv.write_text(
        "gene_id\ttpm\nENSG00000146233\t18.5\n", encoding="utf-8",
    )
    partner2_lookup = load_bulk_gene_expression(partner2_tsv)
    partner2_dict = {"ENSG00000146233": 18.5}

    for source in (partner2_dict, partner2_lookup):
        direct, = fragments_from_fusions(star_with_ids, gene_expression=source)
        attached, = attach_expression_to_fragments(fragments_from_fusions(star_with_ids), source)
        for frag in (direct, attached):
            assert frag.gene_expression == pytest.approx(18.5)
            assert frag.provenance_of("gene_expression") == "measured"
            assert frag.annotations["gene_expression_source"] == PATIENT_BULK_RNA_SOURCE


RNA_REPLAY_TWINS = (
    lambda results, path, bam: fragments_from_isovar(results, sample_name="T", source_label=str(bam)),
    lambda results, path, bam: fragments_from_isovar(path / "hypotheses.json"),
    lambda results, path, bam: fragments_from_isovar(path / "candidates.json"),
)


def test_live_and_saved_rna_alternatives_preserve_order_identity_and_support(tmp_path):
    from tests.test_cram_alignments import _build_detached_cram_fixture

    variants, bam, _, _ = _build_detached_cram_fixture(tmp_path)
    results = list(isovar.run_isovar(
        variants=variants, alignment_file=str(bam),
        protein_sequence_creator=isovar.ProteinSequenceCreator(max_protein_sequences_per_variant=0),
    ))
    path = write_isovar_results(iter(results), tmp_path / "run", sample_id="T", source=str(bam))
    outputs = [convert(results, path, bam) for convert in RNA_REPLAY_TWINS]
    live, *saved = outputs
    assert len(live) == len({f.fragment_id for f in live}) == results[0].num_protein_sequences > 1
    assert len(results[0].distinct_reading_frame_protein_sequences) == 1
    for replayed in saved:
        assert [f.to_dict() for f in replayed] == [f.to_dict() for f in live]


# Same PRAME epitope at a known boundary and in the native upstream context.
PRAME = "SLLQHLIGL"
PROTEINS = {"start": PRAME + "L", "internal": "LQCL" + PRAME + "L"}
WINDOWS = [("start", 0, 9), ("internal", 4, 9)]


def processing_models(tmp_path):
    from mhctools import DeepTAP, ERAMER, MHCflurry_Processing
    from topiary import Class1Processing

    # The real constructors validate local asset paths before the numerical
    # backends below take over. CI should need no installed model snapshots.
    (tmp_path / "deeptap.py").touch()
    (tmp_path / "model").mkdir()
    (tmp_path / "data").mkdir()
    pwm = tmp_path / "PWM.xlsx"
    pwm.touch()

    class Tap(DeepTAP):
        def __init__(self, **kwargs):
            super().__init__(deeptap_home=tmp_path, **kwargs)
            self.calls = []

        def _run_deeptap_batch(self, peptides):
            from mhctools import Kind, Prediction
            self.calls.append(list(peptides))
            return {p: [Prediction(kind=Kind.tap_transport, score=len(p)/20, peptide=p,
                                   predictor_name="deeptap_cla")] for p in peptides}

    class Trimming(ERAMER):
        def _ensure_loaded(self):
            return {n: {aa: [n/20] * n for aa in "ACDEFGHIKLMNPQRSTVWY"} for n in range(9, 17)}

    def processing(peptides, n_flanks, c_flanks):
        return [(len(n) + len(c)) / 40 for n, c in zip(n_flanks, c_flanks)]

    mf = MHCflurry_Processing(predictor=SimpleNamespace(predict=processing))
    tap = Tap()
    return (tap, Trimming(pwm_path=pwm), mf, Class1Processing(mhcflurry_predictor=mf, deeptap_predictor=tap))


def processing_occurrences(model):
    from topiary import predict_peptide_occurrences

    return predict_peptide_occurrences([
        dict(prediction_id=name, source_sequence_name=name, source_sequence=PROTEINS[name],
             peptide_offset=start, peptide=PRAME)
        for name, start, _ in WINDOWS
    ], model)


def processing_windows(model):
    from topiary import predict_protein_windows
    return predict_protein_windows(model, PROTEINS, WINDOWS)


def processing_scan(model):
    from topiary import TopiaryPredictor
    return TopiaryPredictor(models=[model]).predict_from_named_sequences(PROTEINS)


def processing_panel(model):
    from mhctools import Panel
    return processing_scan(Panel([model], default_peptide_lengths=[9]))


PROCESSING_TWINS = (processing_occurrences, processing_windows, processing_scan, processing_panel)


@pytest.mark.parametrize("index", range(4))
def test_processing_paths_retain_boundaries_and_method_identity(index, tmp_path):
    from mhctools import Panel
    from topiary import protein_scan_flank_lengths

    model = processing_models(tmp_path)[index]
    expected = (4, 0) if index < 2 else (15, 15)
    assert protein_scan_flank_lengths(model) == protein_scan_flank_lengths(Panel([model])) == expected
    scores = []
    for predict in PROCESSING_TWINS:
        frame = predict(model)
        hits = frame[frame.peptide == PRAME]
        if predict is not processing_occurrences:
            assert set(hits.prediction_n_flank_limit) == {expected[0]}
            assert set(hits.prediction_c_flank_limit) == {expected[1]}
        assert set(hits.peptide_offset) == {0, 4}
        scores.append(hits.pivot(index="peptide_offset", columns="prediction_method_name", values="score"))
    for other in scores[1:]:
        pd.testing.assert_frame_equal(scores[0], other, check_dtype=False)
    assert scores[0].loc[4].notna().all()
    if index == 1:
        assert scores[0].loc[0].isna().all()
    else:
        assert (scores[0].loc[4] > scores[0].loc[0]).all()
    if index == 3:
        assert set(scores[0]) == {"mhcflurry_processing", "deeptap_cla", "class1_processing"}


def test_missing_feasible_precursor_remains_an_error(tmp_path):
    from mhctools import ERAMER, PeptideResult

    class Broken(ERAMER):
        def predict(self, peptides, **kwargs):
            return [PeptideResult(preds=()) for _ in peptides]

    pwm = tmp_path / "PWM.xlsx"
    pwm.touch()
    for predict in PROCESSING_TWINS:
        with pytest.raises(ValueError, match="valid precursor"):
            predict(Broken(pwm_path=pwm))


def test_processing_is_independent_of_batch_and_panel_order(tmp_path):
    from math import exp
    from mhctools import Panel
    from topiary import standardize_processing_score

    model = processing_models(tmp_path)[-1]
    expected = []
    for peptide, n in [(PRAME, "LQCL"), (PRAME, "")]:
        mf = (len(n) + 1) / 40
        tap = (9 + len(n)) / 20
        z = .6 * standardize_processing_score(mf, "mhcflurry_processing_with_flanks")
        z += .4 * standardize_processing_score(tap, "deeptap_cla_max_k0_4" if n else "deeptap_cla_k0")
        expected.append(1 / (1 + exp(-z)))
    for predictor in (model, Panel([model])):
        for order in ([0], [1], [0, 1], [1, 0, 1]):
            results = predictor.predict(
                [PRAME] * len(order), n_flanks=["" if i else "LQCL" for i in order], c_flanks=["L"] * len(order))
            scores = [next(p.score for p in row.preds if p.predictor_name == "class1_processing")
                      for row in results]
            assert scores == pytest.approx([expected[i] for i in order])


def test_mechanistic_processing_uses_c_terminal_cleavage_and_reports_eramer(tmp_path):
    from mhctools import Kind, PeptideResult, Prediction
    from topiary import Class1Processing

    def cleavage(peptides, n_flanks, c_flanks):
        return [PeptideResult(preds=(Prediction(peptide=pep, kind=Kind.proteasome_cleavage,
                                               score=.9 if c else .1, predictor_name="pepsickle"),))
                for pep, c in zip(peptides, c_flanks)]

    tap, eramer, _, _ = processing_models(tmp_path)
    model = Class1Processing(mode="mechanistic", pepsickle_predictor=SimpleNamespace(predict=cleavage),
                             deeptap_predictor=tap, eramer_predictor=eramer)
    frame = model.predict_dataframe([PRAME, PRAME, PRAME], n_flanks=["LQCL", "LQCL", ""],
                                    c_flanks=["L", "", ""])
    assert set(frame.predictor_name) == {"class1_processing", "deeptap_cla", "pepsickle", "eramer"}
    assert frame.loc[frame.predictor_name.eq("eramer"), "score"].isna().tolist() == [False, False, True]
    scores = frame.loc[frame.predictor_name.eq("class1_processing"), "score"]
    assert scores.iloc[0] > scores.iloc[1]
    assert pd.notna(scores.iloc[2])


def test_class1_precursor_reuse_matches_fresh_and_legacy_scores(tmp_path):
    import mhctools
    from topiary import Class1Processing

    tap, eramer, mf, _ = processing_models(tmp_path)
    model = Class1Processing(mhcflurry_predictor=mf, deeptap_predictor=tap, eramer_predictor=eramer)
    peptides, n, c = [PRAME] * 4, ["LQCL", "", "QCL", "LQCL"], ["L", "", "L", ""]
    evidence = model.predict_precursors(iter(peptides), iter(n))
    assert len(tap.calls) == 1
    assert len(tap.calls[0]) == 5
    assert [sorted(row.deeptap) for row in evidence] == [[0, 1, 2, 3, 4], [0], [0, 1, 2, 3], [0, 1, 2, 3, 4]]
    assert [sorted(row.eramer) for row in evidence] == [[3, 4], [], [3], [3, 4]]
    assert evidence[0].eramer[3].peptide == evidence[0].deeptap[3].peptide == "QCL" + PRAME
    reused = model.predict(peptides, n, c, precursor_evidence=iter(evidence))
    assert reused[1].filter(predictor_name="eramer")[0].score is None
    assert reused[0].processing.score != reused[3].processing.score
    assert len(tap.calls) == 1
    assert reused == model.predict(peptides, n, c)
    assert len(tap.calls) == 2
    legacy = mhctools.Class1Processing(mhcflurry_predictor=mf, deeptap_predictor=tap)
    assert [r.processing.score for r in reused] == pytest.approx(
        [r.processing.score for r in legacy.predict(peptides, n, c)])
    pd.testing.assert_frame_equal(
        model.predict_dataframe(peptides, n_flanks=n, c_flanks=c, precursor_evidence=evidence),
        model.predict_dataframe(peptides, n_flanks=n, c_flanks=c))


def test_class1_rejects_misaligned_or_incomplete_precursors(tmp_path):
    from dataclasses import replace
    from topiary import Class1PrecursorEvidence, Class1Processing

    tap, eramer, mf, model = processing_models(tmp_path)
    peptides, n = [PRAME, PRAME], ["LQCL", ""]
    rows = model.predict_precursors(peptides, n)
    assert rows[0].eramer is None
    with pytest.raises(ValueError, match="Mismatched precursor evidence"):
        model.predict(peptides, n, precursor_evidence=rows[::-1])
    with pytest.raises(ValueError, match="explicit n_flanks"):
        model.predict(peptides, precursor_evidence=rows)
    with pytest.raises(ValueError, match="one precursor evidence"):
        model.predict(peptides, n, precursor_evidence=rows[:1])
    with pytest.raises(ValueError, match="valid precursor"):
        model.predict(peptides, n, precursor_evidence=[replace(rows[0], deeptap={}), rows[1]])
    with pytest.raises(ValueError, match="Invalid deeptap"):
        replace(rows[0], deeptap={3: rows[0].deeptap[4]})
    with pytest.raises(ValueError, match="Invalid deeptap"):
        replace(rows[0], deeptap={3: replace(rows[0].deeptap[3], predictor_name="deeptap_reg")})
    with pytest.raises(ValueError, match="non-empty"):
        Class1PrecursorEvidence("", "LQCL", deeptap={})
    with pytest.raises(TypeError, match="mapping"):
        Class1PrecursorEvidence(PRAME, "LQCL", deeptap=[(0, rows[0].deeptap[0])])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Invalid deeptap"):
        Class1PrecursorEvidence(PRAME, "LQCL", deeptap={0: 0.5})  # type: ignore[dict-item]
    normalized = Class1PrecursorEvidence(" " + PRAME.lower() + " ", " lqcl ", deeptap={0: rows[0].deeptap[0]})
    assert (normalized.peptide, normalized.n_flank) == (PRAME, "LQCL")
    extra = Class1Processing(mhcflurry_predictor=mf, deeptap_predictor=tap, eramer_predictor=eramer)
    with pytest.raises(ValueError, match="No eramer evidence"):
        extra.predict(peptides, n, precursor_evidence=rows)
    assert len(tap.calls) == 1


def test_class1_processing_uses_adapter_length_limits_and_normalizes_inputs(tmp_path):
    from topiary import Class1Processing, combine_processing_scores

    tap, eramer, mf, _ = processing_models(tmp_path)
    capped_tap = type(tap)(max_peptide_length=12)
    capped = Class1Processing(mhcflurry_predictor=mf, deeptap_predictor=capped_tap)
    pep12 = "ACDEFGHIKLMN"
    ev12 = capped.predict_precursors([pep12], ["LQCL"])
    assert sorted(ev12[0].deeptap) == [0]
    fresh12 = capped.predict([pep12], ["LQCL"], ["L"])
    reused12 = capped.predict([pep12], ["LQCL"], ["L"], precursor_evidence=ev12)
    assert fresh12 == reused12
    mf_score = fresh12[0].filter(predictor_name="mhcflurry_processing")[0].score
    tap_score = fresh12[0].filter(predictor_name="deeptap_cla")[0].score
    expected_k0, _, _ = combine_processing_scores(
        {"mhcflurry_processing": mf_score, "deeptap": tap_score},
        capped.weights,
        {"mhcflurry_processing": "mhcflurry_processing_with_flanks", "deeptap": "deeptap_cla_k0"},
    )
    assert fresh12[0].processing.score == pytest.approx(expected_k0)

    model = Class1Processing(mhcflurry_predictor=mf, deeptap_predictor=tap, eramer_predictor=eramer)
    ev = model.predict_precursors([" " + PRAME.lower() + " "], [" lqcl "])
    fresh = model.predict([" " + PRAME.lower() + " "], [" lqcl "], [" l "])
    reused = model.predict([" " + PRAME.lower() + " "], [" lqcl "], [" l "], precursor_evidence=ev)
    assert fresh == reused
    assert {p.peptide for p in reused[0].preds} == {PRAME}
    assert {p.n_flank for p in reused[0].preds} == {"LQCL"}
    assert {p.c_flank for p in reused[0].preds} == {"L"}
    with pytest.raises(ValueError, match="pepsickle"):
        model.predict_components([PRAME], ["LQCL"], ["L"], cleavage=[])


def test_class1_precursor_aggregate_preserves_model_provenance(monkeypatch):
    from mhctools import DeepTAP, ERAMER, Kind, Prediction
    from topiary import Class1PrecursorEvidence

    tap_pred = Prediction(
        kind=Kind.tap_transport,
        score=0.7,
        peptide="QCL" + PRAME,
        predictor_name="deeptap_cla",
        predictor_version="rev-tap",
        software_version="rev-tap",
        model_name="deeptap_cla",
        weights_version="w1",
        weights_sha256="abc",
    )
    ev = Class1PrecursorEvidence(PRAME, "LQCL", deeptap={3: tap_pred}, eramer={})
    agg_tap = ev.aggregate(Kind.tap_transport, ["QCL" + PRAME], "max", c_flank="L")
    assert agg_tap.predictor_version == "rev-tap"
    assert agg_tap.software_version == "rev-tap"
    assert agg_tap.model_name == "deeptap_cla"
    assert agg_tap.weights_version == "w1"
    assert agg_tap.weights_sha256 == "abc"

    # When precursor predictions are empty (e.g. N-terminal peptide for ERAMER)
    # or carry bare subclass predictions, fall back to the installed mhctools
    # adapter class predictor_version (populated in mhctools>=4.52.8).
    monkeypatch.setattr(ERAMER, "predictor_version", "rev-eramer", raising=False)
    monkeypatch.setattr(DeepTAP, "predictor_version", "rev-deeptap", raising=False)
    empty_eramer = ev.aggregate(Kind.erap_trimming, [], "max", c_flank="L")
    assert empty_eramer.score is None
    assert empty_eramer.predictor_version == "rev-eramer"
    assert empty_eramer.software_version == "rev-eramer"
    assert empty_eramer.model_name == "eramer"

    bare_tap = Prediction(
        kind=Kind.tap_transport,
        score=0.5,
        peptide=PRAME,
        predictor_name="deeptap_cla",
    )
    ev_bare = Class1PrecursorEvidence(PRAME, "", deeptap={0: bare_tap})
    agg_bare = ev_bare.aggregate(Kind.tap_transport, [PRAME], "max")
    assert agg_bare.predictor_version == "rev-deeptap"
    assert agg_bare.software_version == "rev-deeptap"
    assert agg_bare.model_name == "deeptap_cla"


def test_class1_protein_scans_use_native_pepsickle_termini(tmp_path):
    from mhctools import Panel, Pepsickle
    from topiary import Class1Processing, predict_protein_windows

    class Cleavage(Pepsickle):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.batches = []

        def cleavage_batch(self, sequences):
            unique = list(dict.fromkeys(sequences))
            self.batches.append(unique)
            assert all("X" not in seq for seq in unique)
            return {seq: [0.3] * (len(seq) - 1) + [0.] for seq in unique}, {}

    proteins = {"ova": "SGLEQLKSIINFEKL"}
    pepsickle = Cleavage(scoring="cterm")
    tap, _, _, _ = processing_models(tmp_path)
    proc = Class1Processing(mode="mechanistic", pepsickle_predictor=pepsickle, deeptap_predictor=tap,
                            default_peptide_lengths=[8])
    native = pepsickle.predict_proteins(proteins, [8])["ova"]
    expected = [row.cleavage.score for row in native]
    assert expected[-3:] == [.3, .3, 1.]
    combined = proc.predict_proteins(proteins)["ova"]
    assert [row.cleavage.score for row in combined] == expected
    assert [row.processing.offset for row in combined] == list(range(8))
    # Short isolated flanks do not establish a protein terminus.
    fragment = proc.predict(["SIINFEKL"], ["SGLEQLK"], [""])[0]
    assert fragment.filter(predictor_name="pepsickle")[0].score is None

    # Precomputed cleavage with recorded sub-flanks is accepted; mismatched flanks raise.
    with_flanks = pepsickle.predict_protein_windows(proteins, [("ova", 7, 8)], flank_length=3)
    accepted = proc.predict_components(["SIINFEKL"], ["SGLEQLK"], [""], cleavage=with_flanks)
    assert accepted[0].cleavage.score == 1.0
    with pytest.raises(ValueError, match="Cleavage n_flank"):
        proc.predict_components(["SIINFEKL"], ["AAAAAAA"], [""], cleavage=with_flanks)

    windows = [("ova", 7, 8), ("ova", 5, 8)]
    for model in (proc, Panel([proc], default_peptide_lengths=[8])):
        selected = predict_protein_windows(model, proteins, windows)
        scores = selected.loc[selected.prediction_method_name == "pepsickle"].set_index("peptide_offset").score
        assert scores.to_dict() == {7: 1., 5: .3}

    from topiary.protein_inputs import predict_x_free_proteins
    sequence = "X" + "A" * 15 + "SIINFEKL"
    clean_long = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKL"
    pepsickle.batches.clear()
    frame = predict_x_free_proteins(proc, {"clean": clean_long, "extended": sequence})
    # Clean proteins stay intact in a single sequence; only X-containing sources slice per window.
    assert pepsickle.batches[-1] == [clean_long, "A" * 15 + "SIINFEKL"]
    terminal = frame[(frame.source_sequence_name == "extended") & (frame.prediction_method_name == "pepsickle")]
    assert terminal.peptide_offset.tolist() == [16]
    assert terminal.score.tolist() == [1.]
    clean_terminal = frame[(frame.source_sequence_name == "clean") & (frame.prediction_method_name == "pepsickle")]
    assert clean_terminal.sort_values("peptide_offset").score.iloc[-1] == 1.0


def test_class1_processing_predictor_and_dsl_expression_agree(tmp_path):
    """Class1Processing composite scores match class1_processing_expression() across modes and weights."""
    from mhctools import Kind, PeptideResult, Prediction
    from topiary import (
        Class1Processing,
        class1_processing_expression,
        evaluate_scores,
        parse,
    )

    tap, _, mf, _ = processing_models(tmp_path)

    def cleavage(peptides, n_flanks, c_flanks):
        return [
            PeptideResult(
                preds=(
                    Prediction(
                        peptide=pep,
                        n_flank=n,
                        c_flank=c,
                        kind=Kind.proteasome_cleavage,
                        score=0.85 if len(c) > 0 else 0.15,
                        predictor_name="pepsickle",
                    ),
                )
            )
            for pep, n, c in zip(peptides, n_flanks, c_flanks, strict=True)
        ]

    pepsickle = SimpleNamespace(predict=cleavage)
    peptides = [PRAME, "SIINFEKLA"]
    n_flanks = ["LQCL", "QCL"]
    c_flanks = ["L", ""]

    cases = [
        ("default", None, "default"),
        ("default", {"mhcflurry_processing": 0.75, "deeptap": 0.25}, "custom_default"),
        ("mechanistic", None, "mechanistic"),
        ("mechanistic", "pepsickle=0.3,deeptap=0.7", "custom_mech"),
    ]
    for mode, weights, label in cases:
        model = Class1Processing(
            mode=mode,
            weights=None if isinstance(weights, str) else weights,
            mhcflurry_predictor=mf if mode == "default" else None,
            pepsickle_predictor=pepsickle if mode == "mechanistic" else None,
            deeptap_predictor=tap,
        )
        if isinstance(weights, str):
            from topiary import parse_processing_weights

            model = Class1Processing(
                mode=mode,
                weights=parse_processing_weights(weights),
                pepsickle_predictor=pepsickle,
                deeptap_predictor=tap,
            )
        raw = model.predict_dataframe(peptides, n_flanks=n_flanks, c_flanks=c_flanks)
        df = raw.rename(columns={"predictor_name": "prediction_method_name"})
        df["source_sequence_name"] = "src"
        df["peptide_offset"] = df["peptide"].map({PRAME: 0, "SIINFEKLA": 1})
        df["allele"] = ""

        expr = class1_processing_expression(mode=mode, weights=weights)
        parsed = parse(repr(expr))
        direct_scores = evaluate_scores(df, expr)
        parsed_scores = evaluate_scores(df, parsed)
        pd.testing.assert_series_equal(direct_scores, parsed_scores)

        expected = (
            df.loc[df["prediction_method_name"] == "class1_processing"]
            .set_index("peptide")["score"]
        )
        for pep in peptides:
            got = direct_scores[df["peptide"] == pep].iloc[0]
            assert got == pytest.approx(expected[pep]), f"mismatch for {label} on {pep}"

        # Regression for #831: full MHCflurry emits antigen_processing rows under
        # prediction_method_name="mhcflurry" (not "mhcflurry_processing"). Verify
        # default mode matches identically on full MHCflurry output and when both
        # full MHCflurry and standalone MHCflurry_Processing coexist in one table.
        if mode == "default":
            full_mf_df = df.copy()
            full_mf_df.loc[
                full_mf_df["prediction_method_name"] == "mhcflurry_processing",
                "prediction_method_name",
            ] = "mhcflurry"
            full_mf_scores = evaluate_scores(full_mf_df, expr)
            for pep in peptides:
                got = full_mf_scores[full_mf_df["peptide"] == pep].iloc[0]
                assert got == pytest.approx(expected[pep]), f"full MHCflurry mismatch for {label} on {pep}"

            both_df = pd.concat(
                [
                    df,
                    full_mf_df.loc[full_mf_df["prediction_method_name"] == "mhcflurry"],
                ],
                ignore_index=True,
            )
            both_scores = evaluate_scores(both_df, expr)
            explicit_standalone_scores = evaluate_scores(
                both_df,
                class1_processing_expression(
                    mode=mode,
                    weights=weights,
                    mhcflurry_method="mhcflurry_processing",
                ),
            )
            for pep in peptides:
                assert both_scores[both_df["peptide"] == pep].iloc[0] == pytest.approx(expected[pep])
                assert explicit_standalone_scores[both_df["peptide"] == pep].iloc[0] == pytest.approx(expected[pep])


def test_live_isovar_and_saved_exports_agree_under_matched_policy(tmp_path):
    """Direct live fragments_from_variants and saved candidates/hypotheses exports must agree (#806)."""
    from topiary import fragments_from_isovar, fragments_from_variants
    from tests.test_cram_alignments import _build_detached_cram_fixture

    variants, bam, _, _ = _build_detached_cram_fixture(tmp_path)
    out_dir = tmp_path / "isovar_export"
    live = fragments_from_variants(
        variants,
        alignment_file=str(bam),
        sample_name="tumor",
        max_protein_sequences_per_variant=0,
        output_isovar_dir=out_dir,
    )
    assert len(live) == 1

    # Unfiltered exports retain all assembled protein hypotheses (>1 here).
    all_from_candidates = fragments_from_isovar(out_dir / "candidates.json")
    all_from_hypotheses = fragments_from_isovar(out_dir / "hypotheses.json")
    assert len(all_from_candidates) == len(all_from_hypotheses) > len(live)

    # Under the matched representative + passing policy, both saved doors match live fragments.
    rep_from_candidates = fragments_from_isovar(
        out_dir / "candidates.json",
        require_passing_filters=True,
        only_representatives=True,
    )
    rep_from_hypotheses = fragments_from_isovar(
        out_dir / "hypotheses.json",
        require_passing_filters=True,
        only_representatives=True,
    )
    assert len(rep_from_candidates) == len(rep_from_hypotheses) == len(live)
    import json

    hyp_payload = json.loads((out_dir / "hypotheses.json").read_text())
    allele_support = hyp_payload["events"][0]["allele_support"]
    assert allele_support["alt"]["reads"] == live[0].n_rna_alt_reads
    assert allele_support["alt"]["fragments"] == live[0].n_rna_alt_fragments
    assert allele_support["total"]["reads"] == live[0].n_rna_overlapping_reads
    assert allele_support["total"]["fragments"] == live[0].n_rna_overlapping_fragments

    for door_name, frags in (
        ("candidates.json", rep_from_candidates),
        ("hypotheses.json", rep_from_hypotheses),
    ):
        got, exp = frags[0], live[0]
        assert got.sequence == exp.sequence, door_name
        assert got.target_intervals == exp.target_intervals, door_name
        assert got.sample_name == exp.sample_name == "tumor", door_name
        # Both protein-supporting and locus-level allele_support counts match live
        # IsovarResult directly (isovar>=2.34.3 / openvax/isovar#967).
        assert got.n_rna_alt_reads == exp.n_rna_alt_reads, door_name
        assert got.n_rna_alt_fragments == exp.n_rna_alt_fragments, door_name
        assert got.n_rna_ref_reads == exp.n_rna_ref_reads, door_name
        assert got.n_rna_ref_fragments == exp.n_rna_ref_fragments, door_name
        assert got.n_rna_other_reads == exp.n_rna_other_reads, door_name
        assert got.n_rna_other_fragments == exp.n_rna_other_fragments, door_name
        assert got.n_rna_overlapping_reads == exp.n_rna_overlapping_reads, door_name
        assert got.n_rna_overlapping_fragments == exp.n_rna_overlapping_fragments, door_name
        assert (
            got.n_rna_alt_reads_supporting_protein_sequence
            == exp.n_rna_alt_reads_supporting_protein_sequence
        ), door_name
        assert (
            got.n_rna_alt_fragments_supporting_protein_sequence
            == exp.n_rna_alt_fragments_supporting_protein_sequence
        ), door_name
        assert got.annotations["isovar_representative"] is True, door_name
        assert got.annotations["isovar_passes_all_filters"] is True, door_name
        assert got.annotations["isovar_rank"] == 1, door_name
        assert got.annotations["isovar_protein_sequence_limit"] == 0, door_name
        assert got.annotations["isovar_protein_hypotheses_complete"] is True, door_name


def test_proteasome_blended_processing_predictor_and_dsl_expression_agree():
    """Class1Processing(mode='mechanistic', proteasome_state=...) and class1_processing_expression() agree (#829)."""
    from topiary import (
        Class1Processing,
        class1_processing_expression,
        evaluate_scores,
        infer_proteasome_state,
        parse,
    )
    from tests.test_apm_conditioning import PRAME, _StubDeepTAP

    tap = _StubDeepTAP({PRAME: 0.85, "SIINFEKLA": 0.35})
    peptides = [PRAME, "SIINFEKLA"]
    n_flanks = ["LQCL", "AAAA"]
    c_flanks = ["LLL", "GGG"]

    for lam in (0.0, 0.35, 0.75, 1.0):
        state = infer_proteasome_state(immunoproteasome_weight=lam)
        model = Class1Processing(
            mode="mechanistic",
            deeptap_predictor=tap,
            proteasome_state=state,
        )
        raw = model.predict_dataframe(peptides, n_flanks=n_flanks, c_flanks=c_flanks)
        df = raw.rename(columns={"predictor_name": "prediction_method_name"})
        df["source_sequence_name"] = "src"
        df["peptide_offset"] = df["peptide"].map({PRAME: 0, "SIINFEKLA": 1})
        df["allele"] = ""

        expr = class1_processing_expression(mode="mechanistic", proteasome_state=state)
        parsed = parse(repr(expr))
        direct_scores = evaluate_scores(df, expr)
        parsed_scores = evaluate_scores(df, parsed)
        pd.testing.assert_series_equal(direct_scores, parsed_scores)

        expected = (
            df.loc[df["prediction_method_name"] == "class1_processing"]
            .set_index("peptide")["score"]
        )
        for pep in peptides:
            got = direct_scores[df["peptide"] == pep].iloc[0]
            assert got == pytest.approx(expected[pep]), f"mismatch for lambda={lam} on {pep}"


def test_tapsmm_species_doors_agree():
    """check_predictor_species, TopiaryPredictor, Panel, and CLI agree on every TAPSMM / MouseClass1Processing pair (#835)."""
    from mhctools import HumanTAPSMM, MouseTAPSMM, Panel, RandomBindingPredictor
    from topiary import MouseClass1Processing, TopiaryPredictor, check_predictor_species
    from topiary.cli.args import _validate_predictor_alleles, create_arg_parser

    parser = create_arg_parser()
    cases = [
        ("tap-smm-human", HumanTAPSMM, "HLA-A*02:01", False),
        ("tap-smm-human", HumanTAPSMM, "H2-Kb", True),
        ("tap-smm-human", HumanTAPSMM, "DLA-88*508:01", True),
        ("tap-smm-mouse", MouseTAPSMM, "H2-Kb", False),
        ("tap-smm-mouse", MouseTAPSMM, "HLA-A*02:01", True),
        ("tap-smm-mouse", MouseTAPSMM, "DLA-88*508:01", True),
        ("mouse-class1-processing", MouseClass1Processing, "H2-Kb", False),
        ("mouse-class1-processing", MouseClass1Processing, "HLA-A*02:01", True),
        ("mouse-class1-processing", MouseClass1Processing, "DLA-88*508:01", True),
    ]
    for cli_name, cls, allele, should_fail in cases:
        model = cls()
        binding = RandomBindingPredictor(alleles=[allele], default_peptide_lengths=[9])
        panel = Panel([("binding", binding), ("proc", model)])
        args = parser.parse_args(["--predictor", cli_name, "--mhc-alleles", allele])

        doors = [
            ("check_predictor_species(list)", lambda: check_predictor_species([binding, model])),
            ("check_predictor_species(alleles)", lambda: check_predictor_species(model, alleles=[allele])),
            ("check_predictor_species(Panel)", lambda: check_predictor_species(panel)),
            ("TopiaryPredictor(list)", lambda: TopiaryPredictor(models=[binding, model])),
            ("TopiaryPredictor(alleles)", lambda: TopiaryPredictor(models=[model], alleles=[allele])),
            ("CLI _validate_predictor_alleles", lambda: _validate_predictor_alleles(args)),
        ]
        for label, fn in doors:
            if should_fail:
                with pytest.raises(ValueError):
                    fn()
            else:
                fn()


def test_mouse_class1_processing_predictor_and_dsl_expression_agree():
    """MouseClass1Processing and mouse_class1_processing_expression() agree across unconditioned, weighted, and blended modes."""
    from topiary import (
        MouseClass1Processing,
        evaluate_scores,
        infer_proteasome_state,
        mouse_class1_processing_expression,
        parse,
    )

    peptides = ["SIINFEKL", "SIINFEKK", "VDWENVSPEL"]
    n_flanks = ["SGLEQLES", "SGLEQLES", "PSKPSFQEF"]
    c_flanks = ["TEWTSSNV", "TEWTSSNV", "NSTDQPFL"]

    cases = [
        (None, None, "default"),
        ("pepsickle=0.3,tap_smm_mouse=0.7", None, "weighted"),
        (None, 0.0, "lambda=0.0"),
        (None, 0.35, "lambda=0.35"),
        (None, 0.75, "lambda=0.75"),
        (None, 1.0, "lambda=1.0"),
    ]
    for weights, lam, label in cases:
        state = None if lam is None else infer_proteasome_state(immunoproteasome_weight=lam, species="mouse")
        model = MouseClass1Processing(weights=weights, proteasome_state=state)
        raw = model.predict_dataframe(peptides, n_flanks=n_flanks, c_flanks=c_flanks)
        df = raw.rename(columns={"predictor_name": "prediction_method_name"})
        df["source_sequence_name"] = "src"
        df["peptide_offset"] = df["peptide"].map({p: i for i, p in enumerate(peptides)})
        df["allele"] = ""

        expr = mouse_class1_processing_expression(weights=weights, proteasome_state=state)
        parsed = parse(repr(expr))
        direct_scores = evaluate_scores(df, expr)
        parsed_scores = evaluate_scores(df, parsed)
        pd.testing.assert_series_equal(direct_scores, parsed_scores)

        expected = (
            df.loc[df["prediction_method_name"] == "mouse_class1_processing"]
            .set_index("peptide")["score"]
        )
        for pep in peptides:
            got = direct_scores[df["peptide"] == pep].iloc[0]
            assert got == pytest.approx(expected[pep]), f"mismatch for {label} on {pep}"


def test_endolysosomal_and_cytosolic_panel_doors_agree():
    """select_endolysosomal_panel and select_cytosolic_peptidase_panel enforce identical provenance, missing/zero, species, and annotation contracts (#838)."""
    import mhctools
    from topiary import (
        APM_HUMAN_ENSEMBL_IDS,
        APM_RNA_ACTIVITY_RELIABILITY,
        CYTOSOLIC_PEPTIDASE_GENES,
        ENDOLYSOSOMAL_ENZYME_GENES,
        select_cytosolic_peptidase_panel,
        select_endolysosomal_panel,
    )

    known_upstream = {m.name for m in mhctools.cleavage_models(include_optional=True)}
    doors = [
        ("endolysosomal", select_endolysosomal_panel, ENDOLYSOSOMAL_ENZYME_GENES),
        ("cytosolic", select_cytosolic_peptidase_panel, CYTOSOLIC_PEPTIDASE_GENES),
    ]

    for label, selector, genes in doors:
        # 1. expression=None: include_unmeasured=False selects nothing; True selects every candidate.
        none_strict = selector(None)
        none_all = selector(None, include_unmeasured=True)
        assert none_strict.selected_models == (), label
        assert all(status == "unmeasured" for status in none_strict.gene_status.values()), label
        assert len(none_all.selected_models) > 0, label
        assert set(none_all.selected_models) <= known_upstream, label
        expected_act = tuple(
            m for m in none_all.selected_models if mhctools.cleavage_model_requires_activation(m)
        )
        assert none_all.activation_required_models == expected_act, label
        assert len(none_all.build_cleavage_models()) == len(none_all.selected_models), label

        # 2. Missing vs. measured zero vs. below threshold vs. expressed + Ensembl ID parity.
        expr_sym = {
            genes[0]: 25.0,
            genes[1]: 0.0,
            genes[2]: 0.5,
        }
        expr_ens = {f"{APM_HUMAN_ENSEMBL_IDS[g]}.9": v for g, v in expr_sym.items()}
        p_sym = selector(expr_sym, min_expressed_tpm=1.0, expression_source="bulk_tumor")
        p_ens = selector(expr_ens, min_expressed_tpm=1.0, expression_source="bulk_tumor")
        assert p_sym.selected_models == p_ens.selected_models, label
        assert dict(p_sym.gene_status) == dict(p_ens.gene_status), label
        assert p_sym.gene_status[genes[0]] == "expressed", label
        assert p_sym.gene_status[genes[1]] == "measured_zero", label
        assert p_sym.gene_status[genes[2]] == "below_threshold", label
        assert p_sym.gene_status[genes[3]] == "unmeasured", label
        assert p_sym.gene_tpm[genes[1]] == 0.0, label
        assert p_sym.gene_tpm[genes[3]] is None, label

        # 3. Bulk admixture caveat emitted for bulk_tumor, omitted for deconvolved_tumor.
        p_deconv = selector(expr_sym, expression_source="deconvolved_tumor")
        assert any("Bulk tumor RNA" in c for c in p_sym.caveats), label
        assert not any("Bulk tumor RNA" in c for c in p_deconv.caveats), label

        # 4. Non-human host omits every human-curated model consistently.
        p_mouse = selector(expr_sym, species="mouse")
        assert p_mouse.selected_models == (), label
        assert p_mouse.activation_required_models == (), label
        assert all(
            reason == "non_human_host (mus_musculus)"
            for reason in p_mouse.omitted_models.values()
        ), label

        # 5. annotate_cleavage_table contract on empty, known, unknown, and malformed inputs.
        with pytest.raises(ValueError, match="prediction_method_name"):
            p_sym.annotate_cleavage_table(pd.DataFrame({"bond": [1]}))

        empty_ann = p_sym.annotate_cleavage_table(
            pd.DataFrame(columns=["prediction_method_name", "bond", "score"])
        )
        expected_cols = {
            "apm_gene",
            "apm_gene_tpm",
            "apm_gene_status",
            "apm_expression_source",
            "apm_evidence_type",
            "apm_requires_activation",
            "apm_rna_activity_reliability",
        }
        assert expected_cols <= set(empty_ann.columns), label
        assert empty_ann.empty, label

        probe = pd.DataFrame({
            "prediction_method_name": [p_sym.selected_models[0], "unknown-foreign-model"],
            "bond": [3, 4],
            "score": [0.42, None],
        })
        probe_ann = p_sym.annotate_cleavage_table(probe)
        assert probe_ann["apm_gene"].iloc[0] == genes[0], label
        assert probe_ann["apm_gene_tpm"].iloc[0] == 25.0, label
        assert (
            probe_ann["apm_rna_activity_reliability"].iloc[0]
            == APM_RNA_ACTIVITY_RELIABILITY[genes[0]]
        ), label
        assert pd.isna(probe_ann["apm_gene"].iloc[1]), label
        assert pd.isna(probe_ann["apm_requires_activation"].iloc[1]), label
        assert pd.isna(probe_ann["apm_rna_activity_reliability"].iloc[1]), label
        assert probe_ann["score"].iloc[0] == pytest.approx(0.42), label


@pytest.mark.parametrize("factory, geometry", [
    (ProteinFragment.from_variant, dict(mutation_start=10, mutation_end=10, inframe=True)),
    (ProteinFragment.from_junction, dict(junction_position=10, novel_downstream=False)),
])
def test_fragment_factories_preserve_observations_and_reject_typos(factory, geometry):
    fields = dict(sequence=SEQUENCE, n_rna_alt_reads=0,
                  n_rna_alt_fragments_supporting_protein_sequence=4,
                  field_provenance={"n_rna_alt_reads": "measured"}, annotations={"run": "A"})
    a, b = [factory(**fields, **geometry, sample_name=sample) for sample in ("T1", "T2")]
    assert a.fragment_id == b.fragment_id and len({a, b}) == 2
    direct = ProteinFragment(fragment_id=a.fragment_id, source_type=a.source_type,
                             target_intervals=[(10, 10)], sample_name="T1", **fields)
    assert a.to_dict() == direct.to_dict() == ProteinFragment.from_dict(a.to_dict()).to_dict()
    assert a.n_rna_ref_reads is None
    assert factory(**(fields | {"annotations": None}), **geometry).annotations == {}
    with pytest.raises(TypeError, match="sample_nmae"):
        factory(**fields, **geometry, sample_nmae="typo")


def test_protein_synthesis_dsl_twin_and_policy_roundtrip_conformance():
    """Python DSL, parse(repr(expr)), algebraic twins, and SelectionPolicy agree (#860/#861/#862)."""
    from topiary import (
        Affinity,
        Column,
        Presentation,
        SelectionPolicy,
        TopiaryResult,
        allele_gene_name,
        allele_species_prefix,
        derive_mhc_class,
        derive_mhc_gene,
        derive_mhc_species,
        evaluate_scores,
        evaluate_selection_policy,
        geomean,
        hla_c_locus_weight,
        inv_rank,
        inv_rank_geomean,
        inv_rank_mean,
        inv_rank_synthesis_expression,
        mean,
        mhc_class,
        mhc_gene,
        mhc_species,
        odds,
        odds_synthesis_expression,
        where,
    )
    from topiary.ranking import parse

    frame = pd.DataFrame([
        # Elite HLA-A with two EL + two BA predictors
        {
            "source_sequence_name": "S1", "peptide_offset": 0,
            "peptide": "ELITE_A", "allele": "HLA-A*02:01", "kind": "pMHC_presentation",
            "prediction_method_name": "mhcflurry", "predictor_version": "2.5.0",
            "score": 0.99, "percentile_rank": 0.05,
            "peptide_tpm": 15.0, "translation_rate": 2.8, "log2_translation_efficiency": 1.5,
            "protein_synthesis_rate": 42.0, "alt_tpm": 12.0, "protein_abundance": 100.0,
        },
        {
            "source_sequence_name": "S1", "peptide_offset": 0,
            "peptide": "ELITE_A", "allele": "HLA-A*02:01", "kind": "pMHC_presentation",
            "prediction_method_name": "mhcprime", "predictor_version": "1.0",
            "score": 0.96, "percentile_rank": 0.15,
            "peptide_tpm": 15.0, "translation_rate": 2.8, "log2_translation_efficiency": 1.5,
            "protein_synthesis_rate": 42.0, "alt_tpm": 12.0, "protein_abundance": 100.0,
        },
        {
            "source_sequence_name": "S1", "peptide_offset": 0,
            "peptide": "ELITE_A", "allele": "HLA-A*02:01", "kind": "pMHC_affinity",
            "prediction_method_name": "mhcflurry", "predictor_version": "2.5.0",
            "score": 0.97, "percentile_rank": 0.10,
            "peptide_tpm": 15.0, "translation_rate": 2.8, "log2_translation_efficiency": 1.5,
            "protein_synthesis_rate": 42.0, "alt_tpm": 12.0, "protein_abundance": 100.0,
        },
        # Elite HLA-C (down-weighted 0.35x)
        {
            "source_sequence_name": "S2", "peptide_offset": 0,
            "peptide": "ELITE_C", "allele": "HLA-C*03:04", "kind": "pMHC_presentation",
            "prediction_method_name": "mhcflurry", "predictor_version": "2.5.0",
            "score": 0.99, "percentile_rank": 0.05,
            "peptide_tpm": 15.0, "translation_rate": 2.8, "log2_translation_efficiency": 1.5,
            "protein_synthesis_rate": 42.0, "alt_tpm": 12.0, "protein_abundance": 100.0,
        },
        {
            "source_sequence_name": "S2", "peptide_offset": 0,
            "peptide": "ELITE_C", "allele": "HLA-C*03:04", "kind": "pMHC_presentation",
            "prediction_method_name": "mhcprime", "predictor_version": "1.0",
            "score": 0.96, "percentile_rank": 0.15,
            "peptide_tpm": 15.0, "translation_rate": 2.8, "log2_translation_efficiency": 1.5,
            "protein_synthesis_rate": 42.0, "alt_tpm": 12.0, "protein_abundance": 100.0,
        },
        # Canine 15-mer with missing mhcprime AND missing translation_rate (NaN)
        {
            "source_sequence_name": "S3", "peptide_offset": 0,
            "peptide": "CANINE_NA_TE_15", "allele": "DLA-88*508:01", "kind": "pMHC_presentation",
            "prediction_method_name": "mhcflurry", "predictor_version": "2.5.0",
            "score": 0.92, "percentile_rank": 0.4,
            "peptide_tpm": 25.0, "translation_rate": float("nan"), "log2_translation_efficiency": float("nan"),
            "protein_synthesis_rate": 25.0, "alt_tpm": 25.0, "protein_abundance": float("nan"),
        },
        # Mouse H2-Kb
        {
            "source_sequence_name": "S4", "peptide_offset": 0,
            "peptide": "MOUSE_LOW", "allele": "H2-Kb", "kind": "pMHC_presentation",
            "prediction_method_name": "mhcflurry", "predictor_version": "2.5.0",
            "score": 0.60, "percentile_rank": 1.8,
            "peptide_tpm": 0.0, "translation_rate": 0.5, "log2_translation_efficiency": -1.0,
            "protein_synthesis_rate": 0.0, "alt_tpm": 0.0, "protein_abundance": 0.0,
        },
    ])
    no_rate_frame = frame.drop(columns=["translation_rate", "log2_translation_efficiency"]).copy()

    # Twin door 1: scalar allele helpers vs Series derive_* vs DSL accessors
    alleles = frame["allele"].drop_duplicates().reset_index(drop=True)
    assert [allele_gene_name(a) for a in alleles] == derive_mhc_gene(alleles).tolist()
    assert [allele_species_prefix(a) for a in alleles] == derive_mhc_species(alleles).tolist()
    assert derive_mhc_class(alleles).tolist() == ["I", "I", "I", "I"]
    assert evaluate_scores(frame, where(mhc_class.eq("I"), 1.0, 0.0)).eq(1.0).all()

    # Twin door 2: inv_rank(r) == r.inv_rank(), inv_rank_geomean == geomean(r.inv_rank) == 1 / geomean(r + floor)
    r1 = Presentation["mhcflurry"].rank
    r2 = Presentation["mhcprime"].rank
    r3 = Affinity["mhcflurry"].rank
    pd.testing.assert_series_equal(
        evaluate_scores(frame, inv_rank(r1, 0.02)),
        evaluate_scores(frame, r1.inv_rank(0.02)),
        check_names=False,
    )
    s1 = Presentation["mhcflurry"].score
    pd.testing.assert_series_equal(
        evaluate_scores(frame, odds(s1, 0.995)),
        evaluate_scores(frame, s1.odds(0.995)),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        evaluate_scores(frame, parse("odds(presentation['mhcflurry'].score, max_p=0.995)")),
        evaluate_scores(frame, odds(s1, max_p=0.995)),
        check_names=False,
    )
    for w in (None, [0.5, 0.35, 0.15]):
        pd.testing.assert_series_equal(
            evaluate_scores(frame, inv_rank_geomean(r1, r2, r3, floor=0.01, weights=w)),
            evaluate_scores(
                frame,
                geomean(r1.inv_rank(0.01), r2.inv_rank(0.01), r3.inv_rank(0.01), weights=w),
            ),
            check_names=False,
        )
        pd.testing.assert_series_equal(
            evaluate_scores(frame, inv_rank_geomean(r1, r2, r3, floor=0.01, weights=w)),
            evaluate_scores(
                frame,
                1.0 / geomean(
                    r1.clip(0.0, None) + 0.01,
                    r2.clip(0.0, None) + 0.01,
                    r3.clip(0.0, None) + 0.01,
                    weights=w,
                ),
            ),
            check_names=False,
        )
        pd.testing.assert_series_equal(
            evaluate_scores(frame, inv_rank_mean(r1, r2, r3, floor=0.01, weights=w)),
            evaluate_scores(
                frame,
                mean(r1.inv_rank(0.01), r2.inv_rank(0.01), r3.inv_rank(0.01), weights=w),
            ),
            check_names=False,
        )

    # Twin door 3: Python DSL vs parse(repr(expr)) vs SelectionPolicy round-trip
    expressions = [
        ("odds_synthesis_default", odds_synthesis_expression(), frame),
        ("odds_synthesis_dna", odds_synthesis_expression(dna_only=True), frame),
        ("odds_synthesis_dna_absent_col", odds_synthesis_expression(dna_only=True), no_rate_frame),
        ("inv_rank_single", inv_rank_synthesis_expression(presentation_methods="mhcflurry"), frame),
        (
            "inv_rank_consensus_geo",
            inv_rank_synthesis_expression(
                presentation_methods=("mhcflurry", "mhcprime"),
                weights=[0.6, 0.4],
                consensus="geomean",
            ),
            frame,
        ),
        (
            "inv_rank_consensus_mean",
            inv_rank_synthesis_expression(
                presentation_methods=("mhcflurry", "mhcprime"),
                consensus="mean",
                dna_only=True,
            ),
            frame,
        ),
        ("hla_c_locus", hla_c_locus_weight(0.35), frame),
        ("species_locus", where(mhc_species.eq("HLA") & mhc_gene.eq("C"), 0.35, 1.0), frame),
        (
            "inline_alt_tpm",
            where(mhc_gene.eq("C"), 0.35, 1.0)
            * inv_rank_geomean(r1, r2, r3, weights=[0.5, 0.4, 0.1])
            * (1.0 + Column("alt_tpm") * Column("translation_rate").fillna(1.0)).log2(),
            frame,
        ),
        ("odds_direct", Presentation["mhcflurry"].score.odds(0.999), frame),
        ("odds_standalone", odds(Presentation["mhcflurry"].score, max_p=0.995), frame),
        (
            "odds_inv_rank_geomean",
            geomean(
                odds(Presentation["mhcflurry"].score),
                inv_rank(Presentation["mhcprime"].rank),
                weights=[0.5, 0.5],
            ),
            frame,
        ),
        ("inv_rank_direct", Presentation["mhcflurry"].rank.inv_rank(0.05), frame),
    ]

    for label, expr, df_in in expressions:
        reparsed = parse(repr(expr))
        assert repr(reparsed) == repr(expr), label
        s_py = evaluate_scores(df_in, expr)
        s_parsed = evaluate_scores(df_in, reparsed)
        pd.testing.assert_series_equal(s_py, s_parsed, check_names=False)

        policy = SelectionPolicy(name=f"twin-{label}", score_by=repr(expr))
        restored = SelectionPolicy.from_dict(policy.to_dict())
        assert restored.sha256 == policy.sha256, label
        ev_orig = evaluate_selection_policy(TopiaryResult(df_in), policy).occurrences
        ev_rest = evaluate_selection_policy(TopiaryResult(df_in), restored).occurrences
        pd.testing.assert_series_equal(
            ev_orig["score"],
            ev_rest["score"],
            check_names=False,
        )


def test_hitlist_cohort_and_single_line_readers_agree(tmp_path, monkeypatch):
    import topiary
    from tests.test_proteome_pipeline import cohort_hitlist_fixture

    cohort_hitlist_fixture(tmp_path, monkeypatch)
    names = ["HeLa", "JY"]
    cohort_twins = (
        (topiary.load_cell_line_multi_omic_expression, topiary.load_cell_line_multi_omic_expression_batch),
        (topiary.lookup_hitlist_cell_line_ms_studies, topiary.lookup_hitlist_cell_line_ms_studies_batch),
    )
    for single, batch in cohort_twins:
        assert batch([]) == {}
        assert batch(names) == {name: single(name) for name in names}

    rna = topiary.load_cell_line_expression_batch(names)
    for name in names:
        for level in ("gene", "transcript"):
            assert rna[name][level] == topiary.load_cell_line_expression(name, granularity=level)

    for modes in (None, ["dia"], ["missing"]):
        cohort = topiary.load_hitlist_cell_line_ligands_batch(names, acquisition_modes=modes)
        for name in names:
            frame, meta = topiary.load_hitlist_cell_line_ligands(name, acquisition_modes=modes)
            pd.testing.assert_frame_equal(cohort[name][0], frame)
            assert cohort[name][1] == meta
            if modes == ["dia"]:
                assert len(frame) == 1 and frame["hitlist_dia_observed"].all()
                assert not frame["hitlist_dda_observed"].any()
            if modes == ["missing"]:
                assert frame.empty and meta["status"] == "loaded"


def test_exact_sequence_index_matches_self_proteome_origins():
    from topiary import ProteinSequenceIndex, SelfProteome

    proteins = ["MASIINFEKLSIINFEKL", "MASIINFEKL", "MASIINFEKL", "SIINFEKM", "AAAACCCC"]
    queries = ["SIINFEKL", "SIINFEKM", "AAAA", "FEKLSIIN", "FEKMAAAA", "MASIINFEKLSIINFEKL"]
    reference = SelfProteome.from_peptides(
        {str(i): seq for i, seq in enumerate(proteins)},
        peptide_lengths=sorted({len(p) for p in queries}),
    )
    index = ProteinSequenceIndex.from_sequences(proteins)
    for query in queries:
        assert (query in reference) == (query in index)
        assert index.matching_entry_indices(query) == {
            int(gene) for gene, _, _ in reference.provenance(query)
        }


PREDICTOR_INPUT_TWINS = (filter_contexts_for_capability, prepare_predictor_inputs)


@pytest.mark.parametrize("name, rejected", [
    ("human-tapsmm", [11, 13]),
    ("merops", [11, 12, 13]),
    ("deeptap", []),
    ("pepsickle", []),
    ("netcleave-i", [12, 13]),
])
def test_stored_and_reconstructed_predictor_inputs_agree(name, rejected):
    contexts = pd.DataFrame({
        "context_id": [10, 11, 12, 13],
        "peptide": ["SLLQHLIGL"] * 4,
        "n_flank": ["XEGGP", "EGGX", "EGGP", "EGGX"],
        "c_flank": ["SSNPX", "SSNP", "XSNP", "XSNP"],
        "primary_seq_id": range(4),
        "primary_start_pos": [5, 4, 4, 4],
    }, index=[4, 8, 9, 12])
    proteins = pd.DataFrame({
        "seq_id": contexts.primary_seq_id,
        "sequence": contexts.n_flank + contexts.peptide + contexts.c_flank,
    })
    cap = resolve_predictor_capability(name)
    baseline = None
    for source in (contexts, contexts.drop(columns=["n_flank", "c_flank"])):
        for prepare in PREDICTOR_INPUT_TWINS:
            keys, stats, *audit = prepare(source, cap, proteins_df=proteins)
            if baseline is None:
                baseline = keys, stats
            pd.testing.assert_frame_equal(keys, baseline[0])
            assert stats == baseline[1]
            assert stats["n_eligible_contexts"] == 4 - len(rejected)
            if audit:
                assert audit[0].context_id.tolist() == rejected
                if name == "merops":
                    assert audit[0].reason.tolist() == [
                        "unsupported_n_flank", "unsupported_c_flank", "unsupported_both_flanks"
                    ]
