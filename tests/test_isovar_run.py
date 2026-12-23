"""Running isovar for real, interchangeably with reference translation.

Give `fragments_from_variants` an alignment file and the protein context
around each mutation is assembled from RNA reads; leave it out and the same
variants are translated from the reference. Both arms return
`ProteinFragment`s with the same core.

The RNA arm here uses a fake to isolate argument and evidence contracts.
Real RNA assembly is exercised in test_consumer_workflows.py.
"""

import pytest
from isovar import ProteinSequenceCreator
from varcode import NonsilentCodingMutation

from topiary import (
    DEFAULT_PROTEIN_SEQUENCE_LENGTH,
    ProteinFragment,
    fragments_from_effects,
    fragments_from_variants,
)


class _ProteinSequence:
    amino_acids = "MKTVRQERLKSIVRILEDAAWQ"
    mutation_start_idx = 10
    mutation_end_idx = 12
    gene_name = "BRAF"
    transcript_ids = ["ENST1"]
    transcript_names = ["BRAF-204"]
    num_supporting_fragments = 27
    num_supporting_reads = 52


class _Result:
    def __init__(self, supported=True, passes=True, variant="v"):
        self.top_protein_sequence = _ProteinSequence() if supported else None
        self.variant = variant
        self.passes_all_filters = passes
        self.num_total_fragments = 61
        self.num_total_reads = 118
        self.num_alt_fragments = 30
        self.num_alt_reads = 58
        self.num_ref_fragments = 31
        self.num_ref_reads = 60


class _FakeIsovar:
    """Stands in for the isovar module, recording how it was called."""

    __version__ = "test-version"
    ProteinSequenceCreator = ProteinSequenceCreator

    def __init__(self, results):
        self._results = results
        self.calls = []

    def run_isovar(self, **kwargs):
        self.calls.append(kwargs)
        return self._results


def _fake(monkeypatch, results):
    module = _FakeIsovar(results)
    monkeypatch.setattr("topiary.io_isovar._check_isovar", lambda: module)
    return module


@pytest.fixture
def isovar(monkeypatch):
    return _fake(monkeypatch, [_Result()])


# ---------------------------------------------------------------------------
# The RNA arm
# ---------------------------------------------------------------------------


def test_an_alignment_file_assembles_from_rna(isovar):
    fragments = fragments_from_variants(["v"], alignment_file=object())

    assert len(fragments) == 1
    assert fragments[0].annotations["sequence_source"] == "isovar_assembly"


def test_assembly_is_turned_on(isovar):
    fragments_from_variants(["v"], alignment_file=object())
    assert isovar.calls[0]["protein_sequence_creator"].variant_sequence_assembly is True


def test_default_rna_objective_is_independent_of_dna_padding(isovar):
    fragments_from_variants(["v"], alignment_file=object())
    creator = isovar.calls[0]["protein_sequence_creator"]
    assert DEFAULT_PROTEIN_SEQUENCE_LENGTH == 23
    assert creator.settings() == ProteinSequenceCreator().settings()


@pytest.mark.parametrize("lengths", [(9,), (9, 15)])
def test_cli_reconstructs_requested_length_and_observed_context(isovar, tmp_path, lengths):
    from topiary import TopiaryPredictor, read_fragments
    from topiary.cli.args import create_arg_parser
    from topiary.cli.targets import run_unified_target_pipeline
    from .test_protein_fallback import ProteinModel

    path = tmp_path / "fragments.tsv"
    args = create_arg_parser().parse_args(["--bam", "test.bam", "--output-fragments", str(path)])
    model = ProteinModel(lengths=lengths)
    rows = run_unified_target_pipeline(
        args, predictor=TopiaryPredictor(models=model), variants=["v"],
        filter_by=None, sort_by=None, sort_direction="auto",
    )
    creator = isovar.calls[0]["protein_sequence_creator"]
    assert creator.protein_context_peptide_length == ProteinSequenceCreator().protein_context_peptide_length
    assert creator.protein_sequence_length == max(
        ProteinSequenceCreator().protein_sequence_length, 2 * (max(lengths) - 1 + model.flank_length) + 1,
    )
    fragment, = read_fragments(path)
    assert fragment.sequence == _ProteinSequence.amino_acids
    assert fragment.annotations["sequence_source"] == "isovar_assembly"
    assert set(rows.peptide_length) == set(lengths)
    if lengths == (9,):
        assert set(rows.peptide_offset) == set(range(2, 12))
        assert rows.n_flank.str.len().min() == rows.c_flank.str.len().min() == 2
    else:
        assert rows.n_flank.str.len().min() == 0
    assert rows.prediction_n_flank_limit.eq(model.flank_length).all()


def test_whole_protein_panel_scores_only_observed_rna(isovar, tmp_path):
    from mhctools import ITCellCleavage, Panel
    from topiary import TopiaryPredictor, read_fragments
    from topiary.cli.args import create_arg_parser
    from topiary.cli.targets import run_unified_target_pipeline

    path = tmp_path / "fragments.tsv"
    args = create_arg_parser().parse_args(["--bam", "test.bam", "--output-fragments", str(path)])
    model = ITCellCleavage("S").as_peptide_predictor(scoring="cterm_minus_max_internal")
    predictor = TopiaryPredictor(models=Panel([model], default_peptide_lengths=[9]))
    rows = run_unified_target_pipeline(
        args, predictor=predictor, variants=["v"],
        filter_by=None, sort_by=None, sort_direction="auto",
    )
    creator = isovar.calls[0]["protein_sequence_creator"]
    assert creator.settings() == ProteinSequenceCreator().settings()
    fragment, = read_fragments(path)
    assert fragment.sequence == _ProteinSequence.amino_acids
    assert set(rows.peptide_offset) == set(range(2, 12))


@pytest.mark.parametrize("peptide", [15, 25, 30])
def test_peptide_size_drives_creator_not_run_isovar(isovar, peptide):
    fragment, = fragments_from_variants(
        ["v"], alignment_file=object(), protein_context_peptide_length=peptide,
        protein_sequence_preference="support",
        min_protein_sequence_support_fraction=0.9,
        min_variant_sequence_coverage=5,
    )
    call = isovar.calls[0]
    creator = call["protein_sequence_creator"]
    expected = {
        "protein_sequence_length": 2 * peptide - 1,
        "protein_context_peptide_length": peptide,
        "protein_sequence_preference": "support",
        "min_protein_sequence_support_fraction": 0.9,
        "min_variant_sequence_coverage": 5,
    }
    for name, value in expected.items():
        assert getattr(creator, name) == value
        assert name not in call
        assert fragment.annotations[f"isovar_{name}"] == value
    assert fragment.annotations["isovar_version"] == "test-version"


def test_ligand_lengths_do_not_change_the_rna_objective(isovar):
    fragments_from_variants(["v"], alignment_file=object(), epitope_lengths=(15,))
    fragments_from_variants(
        ["v"], alignment_file=object(), epitope_lengths=(15,),
        protein_context_peptide_length=25, protein_sequence_length=35,
    )
    implicit, explicit = (call["protein_sequence_creator"] for call in isovar.calls)
    assert implicit.settings() == ProteinSequenceCreator().settings()
    assert (explicit.protein_context_peptide_length, explicit.protein_sequence_length) == (25, 35)


def test_numeric_creator_settings_are_json_serializable(isovar):
    import numpy as np

    fragment, = fragments_from_variants(
        ["v"], alignment_file=object(), protein_context_peptide_length=np.int64(25),
        min_variant_sequence_coverage=np.int64(5),
    )
    restored = ProteinFragment.from_json(fragment.to_json())
    assert restored.annotations == fragment.annotations
    assert restored.annotations["isovar_variant_sequence_assembly"] is True


def test_isovar_knobs_are_passed_through(isovar):
    fragments_from_variants(
        ["v"], alignment_file=object(),
        transcript_id_whitelist={"ENST1"},
        filter_thresholds={"min_num_alt_reads": 3},
        min_shared_fragments_for_phasing=4,
    )

    call = isovar.calls[0]
    assert call["transcript_id_whitelist"] == {"ENST1"}
    assert call["filter_thresholds"] == {"min_num_alt_reads": 3}
    assert call["min_shared_fragments_for_phasing"] == 4


def test_the_read_counts_come_through_as_measured(isovar):
    fragment = fragments_from_variants(["v"], alignment_file=object())[0]

    assert fragment.n_rna_alt == 30            # fragments preferred
    assert fragment.n_rna_alt_reads == 58          # reads also carried
    assert not fragment.is_approximate("n_rna_alt_reads")


# ---------------------------------------------------------------------------
# Filters have to filter
# ---------------------------------------------------------------------------


def test_a_result_failing_its_filters_is_dropped(monkeypatch):
    """isovar records filter outcomes and never drops anything, so without
    this a caller's thresholds — and isovar's own defaults — annotate
    results that then flow on as RNA-backed evidence."""
    _fake(monkeypatch, [_Result(passes=False)])

    assert fragments_from_variants(["v"], alignment_file=object()) == []


def test_filtering_can_be_turned_off(monkeypatch):
    _fake(monkeypatch, [_Result(passes=False)])

    fragments = fragments_from_variants(
        ["v"], alignment_file=object(), require_passing_filters=False,
    )

    assert len(fragments) == 1


def test_a_filtered_out_result_can_fall_back_to_reference(monkeypatch):
    _fake(monkeypatch, [_Result(passes=False, variant="v")])
    monkeypatch.setattr(
        "topiary.io_isovar.fragments_from_effects",
        lambda effects, padding, **kw: [
            ProteinFragment(fragment_id="ref", sequence="MKTV"),
        ],
    )
    monkeypatch.setattr("topiary.io_isovar._effects_for", lambda variants: [])

    fragments = fragments_from_variants(
        ["v"], alignment_file=object(), reference_fallback="always",
    )

    assert [f.fragment_id for f in fragments] == ["ref"]


_ABSENT = object()


@pytest.mark.parametrize("passes", [True, False, float("nan"), None, _ABSENT],
                         ids=["passes", "fails", "nan", "none", "unstated"])
@pytest.mark.parametrize("filters", [
    {}, {"min_ratio_alt_to_other_fragments": True},
    {"min_ratio_alt_to_other_fragments": False},
    {"min_ratio_alt_to_other_fragments": float("nan")}, None, _ABSENT,
], ids=["no-filters", "passed-filter", "failed-filter", "unknown-filter", "none-record",
        "no-filter-record"])
def test_the_outcome_report_and_the_fragment_door_agree_on_filters(monkeypatch, passes, filters):
    """One filter disposition, whichever door reads it.

    A result with no stated disposition is not shown to pass: the report
    says ``filter_status_unavailable`` and the default door drops it.
    """
    from topiary import describe_isovar_result

    result = _Result()
    del result.passes_all_filters
    if passes is not _ABSENT:
        result.passes_all_filters = passes
    if filters is not _ABSENT:
        result.filter_values = filters
    _fake(monkeypatch, [result])

    status = describe_isovar_result(result)["status"]
    accepted = fragments_from_variants(["v"], alignment_file=object())

    assert status in {"passing", "filtered", "filter_status_unavailable"}
    assert bool(accepted) == (status == "passing")
    # Only a stated pass, or a recorded set of filters that all passed, passes.
    stated = passes if passes in (True, False) else None
    recorded = None if filters in (None, _ABSENT) or any(
        value != value for value in filters.values()) else all(filters.values())
    assert (status == "passing") == (stated if stated is not None else recorded is True)


@pytest.mark.parametrize("attribute,value", [
    ("passes_all_filters", "False"), ("passes_all_filters", 2),
    ("filter_values", {"min_ratio_alt_to_other_fragments": "no"}),
])
def test_a_filter_outcome_that_is_not_boolean_is_refused(monkeypatch, attribute, value):
    """``bool("False")`` is True; an outcome is read as a boolean or not at all."""
    from topiary import describe_isovar_result

    result = _Result()
    if attribute == "filter_values":
        del result.passes_all_filters
    setattr(result, attribute, value)
    _fake(monkeypatch, [result])

    with pytest.raises(ValueError, match="must be boolean"):
        describe_isovar_result(result)
    with pytest.raises(ValueError, match="must be boolean"):
        fragments_from_variants(["v"], alignment_file=object())


@pytest.mark.parametrize("sample_name", ["", "  ", "nan", 3])
def test_a_bad_sample_label_is_refused_before_reading_alignments(isovar, sample_name):
    with pytest.raises(ValueError, match="sample_name"):
        fragments_from_variants(["v"], alignment_file=object(), sample_name=sample_name)

    assert isovar.calls == []


def test_two_alignments_of_one_variant_stay_two_observations(monkeypatch):
    """Same variant and sequence, different RNA: a sample label keeps both."""
    from mhctools import RandomBindingPredictor
    from topiary import TopiaryPredictor

    other = _Result()
    other.num_alt_reads = 7
    predictor = TopiaryPredictor(models=RandomBindingPredictor(
        alleles=["HLA-A*02:01"], default_peptide_lengths=[9]), only_novel_epitopes=False)

    def observed(sample_name=None):
        fragments = []
        for label, result in (("T1", _Result()), ("T2", other)):
            _fake(monkeypatch, [result])
            fragments += fragments_from_variants(
                ["v"], alignment_file=object(),
                sample_name=None if sample_name is None else label)
        return fragments

    with pytest.raises(ValueError, match="differ in n_rna_alt_reads.*fragments_for_sample"):
        predictor.predict_from_fragments(observed())
    frame = predictor.predict_from_fragments(observed(sample_name=True))
    assert frame.groupby("sample_name")["n_rna_alt_reads"].unique().map(list).to_dict() == {
        "T1": [58], "T2": [7]}


def test_a_sample_label_reaches_reference_fallback_fragments(monkeypatch):
    _fake(monkeypatch, [_Result(passes=False, variant="v")])
    monkeypatch.setattr(
        "topiary.io_isovar.fragments_from_effects",
        lambda effects, padding, **kw: [ProteinFragment(fragment_id="ref", sequence="MKTV")],
    )
    monkeypatch.setattr("topiary.io_isovar._effects_for", lambda variants: [])

    fragment, = fragments_from_variants(
        ["v"], alignment_file=object(), reference_fallback="always", sample_name="T1")

    assert (fragment.fragment_id, fragment.sample_name) == ("ref", "T1")


# ---------------------------------------------------------------------------
# Conflicting requests are refused rather than silently resolved
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("option", [
    {"protein_sequence_length": 21},
    {"protein_sequence_length": 31},
    {"protein_context_peptide_length": 11},
    {"protein_sequence_preference": "balanced"},
    {"min_protein_sequence_support_fraction": 0.85},
    {"min_variant_sequence_coverage": 2},
])
def test_a_creator_and_explicit_options_together_are_refused(isovar, option):
    with pytest.raises(ValueError, match="pass one"):
        fragments_from_variants(
            ["v"], alignment_file=object(),
            protein_sequence_creator=ProteinSequenceCreator(protein_sequence_length=15),
            **option,
        )


def test_a_caller_supplied_creator_is_used(isovar):
    mine = ProteinSequenceCreator(protein_sequence_length=31)

    fragments_from_variants(
        ["v"], alignment_file=object(), protein_sequence_creator=mine,
    )

    assert isovar.calls[0]["protein_sequence_creator"] is mine


def test_a_custom_creator_without_public_settings_does_not_invent_provenance(isovar):
    mine = object()
    fragment, = fragments_from_variants(
        ["v"], alignment_file=object(), protein_sequence_creator=mine,
    )
    assert isovar.calls[0]["protein_sequence_creator"] is mine
    assert "isovar_protein_sequence_length" not in fragment.annotations


@pytest.mark.parametrize("option", [
    {"protein_context_peptide_length": 25},
    {"protein_sequence_preference": "balanced"},
    {"min_protein_sequence_support_fraction": 0.85},
    {"min_variant_sequence_coverage": 2},
    {"protein_sequence_creator": object()},
])
def test_creator_options_require_rna(option):
    with pytest.raises(TypeError, match="only apply when an alignment_file"):
        fragments_from_variants(["v"], **option)


@pytest.mark.parametrize("length", [0, -1, 1.5, True])
def test_context_lengths_are_positive_integers(length):
    with pytest.raises(ValueError, match="must be positive"):
        fragments_from_variants(["v"], protein_sequence_length=length)


def test_rna_objective_does_not_change_reference_fallback_padding(monkeypatch):
    _fake(monkeypatch, [_Result(supported=False)])
    paddings = []
    monkeypatch.setattr("topiary.io_isovar._effects_for", lambda variants: [])

    def reference(effects, padding, **kwargs):
        paddings.append(padding)
        return []

    monkeypatch.setattr("topiary.io_isovar.fragments_from_effects", reference)
    for options in ({}, {"protein_context_peptide_length": 30},
                    {"protein_sequence_creator": ProteinSequenceCreator(protein_sequence_length=59)},
                    {"protein_sequence_length": 49},
                    {"protein_context_peptide_length": 30, "padding_around_mutation": 14}):
        fragments_from_variants(
            ["v"], alignment_file=object(), reference_fallback="always", **options,
        )
    assert paddings == [11, 11, 11, 24, 14]


def test_isovar_only_kwargs_are_refused_without_an_alignment_file():
    """They were silently swallowed, so a caller who forgot the BAM got a
    full result set built with none of their configuration."""
    with pytest.raises(TypeError, match="only apply when an alignment_file"):
        fragments_from_variants(["v"], transcript_id_whitelist={"E"})


def test_a_nonsense_protein_sequence_length_is_refused():
    with pytest.raises(ValueError, match="must be positive"):
        fragments_from_variants(["v"], protein_sequence_length=0)


def test_a_padding_too_small_for_an_epitope_is_refused():
    """check_padding_around_mutation exists for exactly this; the earlier
    ad-hoc derivation bypassed it and produced fragments no 9-mer fits."""
    with pytest.raises(ValueError):
        fragments_from_variants(
            ["v"], padding_around_mutation=2, epitope_lengths=(9,),
        )


# ---------------------------------------------------------------------------
# The reference arm, exercised rather than stubbed
# ---------------------------------------------------------------------------


class _Effect(NonsilentCodingMutation):
    """A real NonsilentCodingMutation, because the arm filters on the type.

    The earlier version of this test used a duck-typed stand-in, which
    `filter_silent_and_noncoding_effects` correctly discarded — so the
    test exercised nothing. A fake that the code under test rejects is
    not a fake, it is a hole.
    """

    # Several of these are read-only properties on the real class.
    mutant_protein_sequence = "MKTVRQERLKSIVRILEDAAWQ"
    original_protein_sequence = "MKTVRQERLKAIVRILEDAAWQ"
    aa_mutation_start_offset = 10
    aa_mutation_end_offset = 11
    gene_name = "BRAF"
    gene_id = "ENSG1"
    transcript_id = "ENST1"
    transcript_name = "BRAF-204"
    short_description = "p.A11R"
    modifies_protein_sequence = True

    def __init__(self, variant="v", gene="BRAF", transcript="ENST1"):
        self.gene_name = gene
        self.transcript_id = transcript
        self.variant = type("V", (), {"short_description": variant})()

    def __hash__(self):
        return hash((self.transcript_id, self.short_description))

    def __eq__(self, other):
        return self is other


def test_the_reference_arm_translates_an_effect():
    """Real translation, not a stub — the arm the docs sell as half the
    feature had no coverage at all before."""
    fragments = fragments_from_effects(
        [_Effect()], padding_around_mutation=8,
    )

    assert len(fragments) == 1
    assert fragments[0].sequence
    assert fragments[0].gene == "BRAF"


def test_a_reference_fragment_says_where_its_sequence_came_from():
    fragment = fragments_from_effects([_Effect()], padding_around_mutation=8)[0]

    assert fragment.annotations["sequence_source"] == "varcode_translation"


def test_a_reference_fragment_has_no_read_counts():
    """No RNA was consulted, and it says so rather than saying zero."""
    fragment = fragments_from_effects([_Effect()], padding_around_mutation=8)[0]

    assert not fragment.is_known("n_rna_alt_reads")
    assert not fragment.is_usable_as_biology("n_rna_alt_reads")


def test_expression_is_attached_when_given():
    fragment = fragments_from_effects(
        [_Effect()], padding_around_mutation=8,
        gene_expression={"ENSG1": 12.5},
    )[0]

    assert fragment.gene_expression == 12.5


def test_no_effects_yields_no_fragments():
    assert fragments_from_effects([], padding_around_mutation=8) == []


def test_the_two_arms_are_read_the_same_way(isovar):
    """Interchangeable means the caller's next line does not change."""
    def support(fragment):
        """What a consumer should write: ask for the evidence, not a unit."""
        return fragment.n_rna_alt

    rna = fragments_from_variants(["v"], alignment_file=object())[0]
    reference = fragments_from_effects([_Effect()], padding_around_mutation=8)[0]

    assert isinstance(rna, ProteinFragment)
    assert isinstance(reference, ProteinFragment)
    assert support(rna) == 30                      # fragments, preferred
    assert rna.rna_evidence_subject() == "fragments"
    assert support(reference) is None


def test_rna_arm_forwards_predicted_effect_metadata_and_gene_expression(monkeypatch):
    """RNA-assembled fragments carry predicted_effect metadata and resolve gene_expression by gene_id (#659)."""
    class FrameShift:
        short_description = "p.A5fs"
        gene_id = "ENSG00000157764"

    class _ResultWithPredictedEffect(_Result):
        predicted_effect = FrameShift()

    _fake(monkeypatch, [_ResultWithPredictedEffect()])
    fragment, = fragments_from_variants(
        ["v"],
        alignment_file=object(),
        gene_expression={"ENSG00000157764": 42.5},
    )

    assert fragment.effect == "p.A5fs"
    assert fragment.effect_type == "FrameShift"
    assert fragment.gene_id == "ENSG00000157764"
    assert fragment.gene_expression == 42.5


def test_cli_reuses_isovar_options_with_explicit_zero_and_false(isovar):
    from isovar.cli import make_isovar_arg_parser, protein_sequence_creator_from_args
    from topiary.cli.args import create_arg_parser
    from topiary.cli.targets import run_unified_target_pipeline, validate_target_space_args

    flags = [
        "--protein-context-peptide-length", "12", "--min-variant-sequence-coverage", "0",
        "--max-protein-sequences-per-variant", "0", "--disable-variant-sequence-assembly",
    ]
    parser = create_arg_parser()
    with pytest.raises(ValueError, match="require --bam"):
        validate_target_space_args(parser.parse_args(flags))
    flags += ["--bam", "test.bam", "--nc-orf-catalog", "none"]
    standalone = make_isovar_arg_parser().parse_args(flags)
    run_unified_target_pipeline(
        parser.parse_args(flags), predictor=None, variants=["v"],
        filter_by=None, sort_by=None, sort_direction="auto",
    )
    call, = isovar.calls
    assert call["protein_sequence_creator"].settings() == protein_sequence_creator_from_args(standalone).settings()
    assert call["nc_orf_catalog"] is False


@pytest.mark.parametrize("skip", [False, True])
def test_fragment_export_preserves_varcode_error_policy(monkeypatch, tmp_path, skip):
    import varcode
    from topiary.cli.args import create_arg_parser, predict_epitopes_from_args

    calls = []

    def record(variants, **kwargs):
        calls.append(kwargs.get("raise_on_error", varcode.DEFAULT_RAISE_ON_ERROR))
        return []

    monkeypatch.setattr("topiary.io_isovar._effects_for", record)
    variants = varcode.VariantCollection([varcode.Variant("1", 10, "A", "G", normalize_contig_names=False)])
    monkeypatch.setattr("topiary.cli.args.variant_collection_from_args", lambda *a, **kw: variants)
    args = create_arg_parser().parse_args([
        "--vcf", "unused.vcf", "--output-fragments", str(tmp_path / "fragments.tsv"),
        *(["--skip-errors"] if skip else []),
    ])
    predict_epitopes_from_args(args)
    assert calls == [False if skip else varcode.DEFAULT_RAISE_ON_ERROR]
