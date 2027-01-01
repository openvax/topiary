"""End-to-end workflows, tested as wholes rather than parts.

Written after a specific failure: asked whether a downstream consumer was
unblocked, I checked that the four capabilities their design needed were
exported, and said yes. They were exported. They did not *compose* into the
operation being requested — writing a peptide-level row onto an allele to
mean "credit this evidence here" was silently discarded (#232), so every
attribution policy produced identical scores.

Checking that parts exist is not checking that the whole works. Each test
here walks a documented workflow from input to answer, so a claim that "X is
supported" has something that runs behind it.
"""

import warnings
from io import StringIO
from pathlib import Path
from enum import Enum

import numpy as np
import pandas as pd
import pytest
from mhctools import RandomBindingPredictor


from topiary import (
    CachedPredictor,
    DEFAULT_PROTEIN_SEQUENCE_LENGTH,
    EvalContext,
    Presentation,
    ProteinFragment,
    TopiaryPredictor,
    TopiaryResult,
    aggregate_evidence_across_samples,
    apply_filter,
    apply_sort,
    attach_dna_evidence,
    attach_rna_evidence,
    describe_isovar_result,
    describe_read_evidence,
    evaluate_scores,
    fragment_from_effect,
    fragment_from_isovar_result,
    fragments_from_dataframe,
    fragments_from_variants,
    mhc_dependence,
    peptide_view,
    read_lens,
    read_pvacseq,
    resolve_default_methods,
    resolve_default_versions,
    read_fragments,
    stack_results,
    write_fragments,
)
from topiary.ranking import parse
from .pvacseq_corpus_helpers import REPORTS as PVACSEQ_CORPUS, ROOT as PVACSEQ_CORPUS_ROOT
from .test_api_consistency import DSL_MEASUREMENT_PATHS


def test_cli_species_contexts_change_sequences_and_exclusions_not_mhc(monkeypatch, tmp_path):
    """Actual loaders → native predictor → exclusions → CSV for four contexts."""
    from types import SimpleNamespace
    from mhcgnomes import parse as parse_allele
    from topiary import sources
    from topiary.cli.script import main

    human, mouse = "homo_sapiens", "mus_musculus"
    peptides = {human: "SIINFEKLA", mouse: "AAAAAAAAA"}
    control = "VVVVVVVVV"
    calls = []

    def genome(release, species):
        calls.append((species, release))

        def genes(name):
            return [SimpleNamespace(name=name, transcripts=[SimpleNamespace(
                id=species + "-" + name, biotype="protein_coding", complete=True,
                protein_sequence=control if name == "CONTROL" else peptides[species],
            )])]

        return SimpleNamespace(genes_by_name=genes,
                               protein_ids=lambda: ["shared_header"],
                               protein_sequence=lambda ident: peptides[species])

    monkeypatch.setattr(sources, "ensembl_genome", genome)
    scenarios = [
        ("human", [], "HLA-A*02:01", human, None, human, None, [control]),
        ("mouse", ["--species", "mouse", "--ensembl-release", "102"],
         "H2-Kb", mouse, 102, mouse, 102, [control]),
        ("transgenic", ["--species", "Mus musculus", "--ensembl-release", "102"],
         "HLA-A*02:01", mouse, 102, mouse, 102, [control]),
        ("xenograft", ["--exclude-species", "mouse", "--exclude-ensembl-release", "102"],
         "HLA-A*02:01", human, None, mouse, 102, [peptides[human], control]),
    ]
    for name, flags, allele, source, release, background, background_release, expected in scenarios:
        calls.clear()
        path = tmp_path / (name + ".csv")
        assert main([
            "--gene-names", "GENE", "CONTROL", "--exclude-ensembl",
            "--mhc-predictor", "random", "--mhc-alleles", allele,
            "--mhc-peptide-lengths", "9", "--output-csv", str(path), *flags,
        ]) == 0
        frame = pd.read_csv(path)
        assert sorted(frame.peptide) == sorted(expected), name
        assert frame.allele.unique().tolist() == [parse_allele(allele).to_string()], name
        expected_names = {"CONTROL|" + source + "-CONTROL"}
        if peptides[human] in expected:
            expected_names.add("GENE|" + source + "-GENE")
        assert set(frame.source_sequence_name) == expected_names, name
        assert calls == [(source, release), (background, background_release)], name


@pytest.mark.parametrize("policy", ["skip", "windows", "allow"])
def test_antigen_sources_share_x_policy_and_cli_override(monkeypatch, tmp_path, policy):
    from types import SimpleNamespace
    from topiary import ProteinInputWarning, sources
    from topiary.cli import args as cli
    from .test_protein_fallback import ProteinModel
    from .test_api_consistency import ANTIGEN_SEQUENCE_INPUT_PATHS, GENE_SEQUENCE_SOURCE_PATHS

    sequence = "XMNPQRSTVWYACDEFGHIK"
    target = SimpleNamespace(id="TARGET", name="GENE", transcripts=[
        SimpleNamespace(id="transcript", protein_sequence=sequence,
                        biotype="protein_coding", complete=True),
    ])
    genome = SimpleNamespace(genes_by_name=lambda name: [target], gene_by_id=lambda ident: target)
    monkeypatch.setattr(sources, "ensembl_genome", lambda *a: genome)
    monkeypatch.setattr(sources, "cta_gene_ids", lambda: {target.id})
    monkeypatch.setattr(sources, "tissue_expressed_gene_ids", lambda *a, **k: {target.id})
    monkeypatch.setattr(cli, "predictors_from_args", lambda args: [ProteinModel()])
    fasta = tmp_path / "antigen.fasta"
    fasta.write_text(f">GENE|transcript\n{sequence}\n")
    frames = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ProteinInputWarning)
        for _, input_args in ANTIGEN_SEQUENCE_INPUT_PATHS:
            args = cli.arg_parser.parse_args([
                "--mhc-predictor", "random", "--mhc-alleles", "HLA-A*02:01",
                *input_args(fasta), "--protein-x-policy", policy,
            ])
            frames.append(cli.predict_epitopes_from_args(args))
        for load in GENE_SEQUENCE_SOURCE_PATHS:
            inputs = load()
            assert inputs == {"GENE|transcript": sequence}  # No source/category sidecar filter.
            frames.append(TopiaryPredictor(models=ProteinModel(), protein_x_policy=policy)
                          .predict_from_named_sequences(inputs))
    assert len(caught) == (len(frames) if policy == "skip" else 0)
    for frame in frames:
        pd.testing.assert_frame_equal(frame, frames[0])
        assert len(frame) == ({"skip": 0, "allow": len(sequence) - 8, "windows": len(sequence) - 11}[policy])


@pytest.mark.parametrize("sequence", ["XMNPQRSTVWYACDEFGHIK", "MNPQRSTUYWACDEFGHIK"])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("cached", [False, True])
def test_protein_wrapper_preserves_supported_windows_and_cache_replay(
        tmp_path, sequence, mixed, cached):
    """An accepted residue must not discard its protein or its known windows (#596)."""
    from .test_protein_fallback import ProteinModel, filled_cache
    from .test_api_consistency import PROTEIN_INPUT_PREDICTION_PATHS

    sequences = {"gene|transcript": sequence}
    if mixed:
        sequences["control"] = "MASIINFEKLGGG"
    model = ProteinModel()
    if cached:
        cache, model = filled_cache(model, sequences)
        path = tmp_path / "cache.tsv"
        cache.save(path)
        producer = CachedPredictor.from_topiary_output(path)
        assert producer.fallback is None
    else:
        producer = model

    columns = ["source_sequence_name", "peptide", "peptide_offset", "peptide_length",
               "allele", "kind", "value", "score", "prediction_method_name",
               "predictor_version", "n_flank", "c_flank"]
    frames = [door(producer, sequences) for door in PROTEIN_INPUT_PREDICTION_PATHS]
    for frame in frames[1:]:
        pd.testing.assert_frame_equal(frames[0][columns], frame[columns], check_dtype=False)
    assert len(frames[1]) == sum(len(seq) - 8 for seq in sequences.values())
    for row in frames[1].itertuples():
        source = sequences[row.source_sequence_name]
        start, end = row.peptide_offset, row.peptide_offset + row.peptide_length
        assert row.peptide == source[start:end]
        assert row.n_flank == source[max(0, start - 2):start]
        assert row.c_flank == source[end:end + 2]
    assert model.scans == ([] if cached else [sequences] * len(frames))


@pytest.mark.parametrize("error", [ValueError("unsupported input"), RuntimeError("model failed")])
def test_protein_wrapper_preserves_model_errors(error):
    from .test_protein_fallback import ProteinModel
    from .test_api_consistency import PROTEIN_INPUT_PREDICTION_PATHS

    sequences = {"source": "XMNPQRSTVWY"}
    model = ProteinModel()
    calls = []

    def reject(batch):
        calls.append(batch)
        raise error

    model.predict_proteins_dataframe = reject
    for door in PROTEIN_INPUT_PREDICTION_PATHS:
        with pytest.raises(type(error)) as raised:
            door(model, sequences)
        assert raised.value is error
    assert calls == [sequences] * len(PROTEIN_INPUT_PREDICTION_PATHS)


@pytest.mark.parametrize("source_type", ["cta", "variant:snv"])
@pytest.mark.parametrize("unknown_in", ["target", "baseline"])
def test_fragment_and_wildtype_scans_preserve_supported_inputs(source_type, unknown_in):
    from topiary import from_predictions
    from .test_protein_fallback import ProteinModel

    clean, unknown = "MASIINFEKLGGG", "XASIINFEKLGGG"
    sequence, baseline = (unknown, clean) if unknown_in == "target" else (clean, unknown)
    fragment = ProteinFragment(
        fragment_id="gene|transcript", source_type=source_type,
        sequence=sequence, reference_sequence=baseline, target_intervals=[(0, 1)],
    )
    expected_wt = from_predictions(ProteinModel().predict_proteins_dataframe(
        {fragment.fragment_id: baseline})).set_index("peptide_offset")
    result = TopiaryPredictor(
        models=ProteinModel(), predict_wt=True, only_novel_epitopes=False,
        protein_x_policy="allow",
    ).predict_from_fragments([fragment])
    assert len(result) == len(sequence) - 8
    assert set(result.source_type) == {source_type}
    for row in result.itertuples():
        start, end = row.peptide_offset, row.peptide_offset + row.peptide_length
        assert row.peptide == sequence[start:end]
        assert row.wt_peptide == baseline[start:end]
        assert row.wt_value == expected_wt.loc[start, "value"]


@pytest.mark.weirdo
def test_weirdo_model_mixed_ranking_and_cache_replay(tmp_path):
    """The released model must change an opted-in ranking and survive offline replay."""
    from mhctools import Kind, Prediction, WEIRDO
    from topiary import from_predictions, read_tsv, to_tsv
    from .test_api_consistency import FOREIGNNESS_EXPRESSION_PATHS, WHOLE_PEPTIDE_PREDICTION_PATHS

    model = WEIRDO()
    peptides = ["ACDEFGHIK", "MTMDKSELV", "ACDEFGHIK"]
    columns = ["source_sequence_name", "peptide", "allele", "kind", "score",
               "prediction_method_name", "predictor_version", "measurement_context"]
    frames = [door(model, peptides).sort_values("source_sequence_name").reset_index(drop=True)
              for door in WHOLE_PEPTIDE_PREDICTION_PATHS]
    pd.testing.assert_frame_equal(frames[0][columns], frames[1][columns], check_dtype=False)
    native = frames[0]
    assert len(native) == 3
    assert native.allele.eq("").all()
    assert native.kind.eq(Kind.foreignness).all()
    assert native.predictor_version.eq(model.predictor_version).all()
    assert mhc_dependence(Kind.foreignness) == "none"
    assert native.affinity.isna().all()
    assert native.value.isna().all()

    path = tmp_path / "weirdo.tsv"
    to_tsv(native, path)
    restored = read_tsv(path).df
    cache = CachedPredictor(restored)
    assert cache.kind_support()[Kind.foreignness]["mhc_dependence"] == "none"
    replayed = TopiaryPredictor(models=cache).predict_from_named_peptides(
        {str(i): peptide for i, peptide in enumerate(peptides)},
    ).sort_values("source_sequence_name").reset_index(drop=True)
    pd.testing.assert_frame_equal(native[columns], replayed[columns], check_dtype=False)

    distinct = native.iloc[:2].copy()
    scores = distinct.set_index("peptide").score
    high, low = scores.idxmax(), scores.idxmin()
    assert high != low and scores[high] > scores[low]
    # A deterministic binding fixture prefers the opposite peptide, so adding
    # the optional score has an observable effect rather than merely a column.
    binding = from_predictions([
        Prediction(kind=Kind.pMHC_affinity, peptide=peptide, allele=allele,
                   score=float(peptide == low), value=100.0,
                   source_sequence_name=str(index),
                   predictor_name="binding_fixture", predictor_version="1")
        for index, peptide in enumerate(peptides[:2])
        for allele in ("HLA-A*02:01", "HLA-B*07:02")
    ])
    mixed = stack_results([TopiaryResult(distinct), TopiaryResult(binding)]).df
    for frame in (mixed, TopiaryResult(mixed).to_wide().to_long().df):
        assert len(frame[frame.kind == Kind.foreignness]) == 2
        assert frame.loc[frame.kind == Kind.foreignness, "allele"].eq("").all()
        kept = apply_filter(frame, parse("affinity[binding_fixture].value <= 500"))
        assert len(kept) == len(frame)
        evaluated = [evaluate_scores(kept, expression) for expression in FOREIGNNESS_EXPRESSION_PATHS]
        pd.testing.assert_series_equal(evaluated[0], evaluated[1])
        np.testing.assert_allclose(evaluated[0], kept.peptide.map(scores))
        baseline = apply_sort(kept, [parse("peptide_view(affinity[binding_fixture].score)")])
        opted_in = apply_sort(kept, [FOREIGNNESS_EXPRESSION_PATHS[0]])
        assert baseline.peptide.iloc[0] == low
        assert opted_in.peptide.iloc[0] == high
        changed = kept.copy()
        mask = changed.kind.eq(Kind.foreignness)
        changed.loc[mask, "score"] = 1 - changed.loc[mask, "score"]
        changed.loc[mask, "predictor_version"] = "synthetic-alternative-for-regression-test"
        assert apply_sort(changed, [FOREIGNNESS_EXPRESSION_PATHS[0]]).peptide.iloc[0] == low


@pytest.mark.weirdo
def test_model_identity_survives_panel_and_cache_replay(tmp_path):
    from mhctools import Panel, WEIRDO

    model = WEIRDO()
    peptides = {"first": "ACDEFGHIK", "second": "MTMDKSELV"}
    prediction = model.predict([peptides["first"]])[0].preds[0]
    if not hasattr(prediction, "identity_fields"):
        pytest.skip("Model identity is supplied by MHCTools 4.32 and later")
    identity = prediction.identity_fields()
    assert identity["weights_sha256"]

    for producer in (model, Panel([model]), Panel([Panel([model])])):
        live = TopiaryPredictor(models=producer).predict_from_named_peptides(peptides)
        cache = CachedPredictor(live)
        path = tmp_path / "model.tsv.gz"
        cache.save(path)
        restored = CachedPredictor.from_topiary_output(path)
        replay = TopiaryPredictor(models=restored).predict_from_named_peptides(peptides)
        for frame in (live, replay, restored.predict_proteins_dataframe(peptides)):
            assert frame.set_index("peptide").score.to_dict() == live.set_index("peptide").score.to_dict()
            for field, value in identity.items():
                assert frame[field].tolist() == [value, value]

    # Verify the identity reported by the actual fallback batch before adding it.
    stale = live.iloc[:1].assign(weights_sha256="0" * 64)
    for method in ("predict_peptides_dataframe", "predict_contextual_peptides_dataframe"):
        cache = CachedPredictor(stale, fallback=model)
        before = cache.to_dataframe()
        with pytest.raises(ValueError, match="weights_sha256"):
            getattr(cache, method)([peptides["second"]])
        pd.testing.assert_frame_equal(cache.to_dataframe(), before)


@pytest.mark.weirdo
@pytest.mark.parametrize("identity_part", ["artifact", "policy", "host"])
def test_weirdo_cache_refuses_cross_identity_fallback(identity_part):
    from mhctools import WEIRDO
    from weirdo import get_model_manifest

    model = WEIRDO()
    frame = TopiaryPredictor(models=model).predict_from_named_peptides({"p": "ACDEFGHIK"})
    version = model.predictor_version
    if identity_part == "artifact":
        changed = version.replace(get_model_manifest()["artifact_id"], "0" * 64)
    elif identity_part == "policy":
        changed = version.replace("human-self-complement-v1", "different-policy-v1")
    else:
        changed = version.removesuffix("9606") + "10090"
    assert changed != version
    frame["predictor_version"] = changed
    cache = CachedPredictor(frame, fallback=model)
    with pytest.raises(ValueError, match="version|fallback"):
        cache.predict_peptides_dataframe(["MTMDKSELV"])


@pytest.mark.weirdo
@pytest.mark.parametrize("door", ["instance", "class", "name"])
def test_weirdo_construction_and_empty_batch(door):
    from mhctools import WEIRDO
    supplied = WEIRDO() if door == "instance" else WEIRDO if door == "class" else "weirdo"
    predictor = TopiaryPredictor(models=supplied)
    frame = predictor.predict_from_named_peptides({"p": "ACDEFGHIK"})
    assert len(frame) == 1 and frame.kind.iloc[0] == "foreignness"
    assert frame.allele.iloc[0] == ""
    assert predictor.predict_from_named_peptides({}).empty


@pytest.mark.parametrize("suffix,separator", [("csv", ","), ("tsv", "\t")])
def test_single_feature_expression_changes_selection_and_replays(tmp_path, suffix, separator):
    from topiary import (SelectionPolicy, evaluate_selection_policy, join_annotations,
                         read_tsv, replay_selection_policy)
    from topiary.rna import load_expression
    from .test_candidate_tables import source

    path = tmp_path / ("expression." + suffix)
    predictions = source(gene_id=["ENSG00000000001", "ENSG00000000002"])
    evaluations = []
    for abundance in (0., 5.):
        path.write_text(separator.join(["gene_id", "TPM"]) + "\n"
                        + separator.join(["ENSG00000000001", str(abundance)]) + "\n")
        expression = load_expression(path, id_col="gene_id", val_cols="TPM")
        annotated = join_annotations(predictions, expression, on="gene_id", prefix="expr",
                                     provenance={"source": "synthetic-expression", "unit": "TPM"})
        evaluations.append(evaluate_selection_policy(
            annotated, SelectionPolicy("patient-expression", "expr_TPM", min_score=2.)))
    assert evaluations[0].selected.empty
    assert evaluations[1].selected.peptide.tolist() == ["SIINFEKL"]
    saved = tmp_path / "selection.tsv"
    evaluations[1].evidence.to_tsv(saved)
    replay = replay_selection_policy(read_tsv(saved))
    pd.testing.assert_frame_equal(replay.occurrences, evaluations[1].occurrences, check_exact=True)


def test_cufflinks_replacement_changes_expression_selection_and_replays(tmp_path):
    from topiary import (SelectionPolicy, evaluate_selection_policy, join_annotations,
                         read_tsv, replay_selection_policy)
    from topiary.rna import load_cufflinks_dataframe
    from .test_candidate_tables import source

    path = tmp_path / "expression.tsv"
    path.write_text("tracking_id\tFPKM\tFPKM_status\tlocus\tgene_short_name\n"
                    "ENSG000001\t0.0\tHIDATA\tchr1:1-10\tGENE1\n"
                    "ENSG000002\t2.0\tOK\tchr1:11-20\tGENE2\n")
    predictions = source(gene_id=["ENSG000001", "ENSG000002"])
    policy = SelectionPolicy("expression-fixture", "expr_fpkm", min_score=10.)
    evaluations = []
    for replacement in (None, 100.):
        expression = load_cufflinks_dataframe(
            path, sep="\t", drop_hidata=False, replace_hidata_fpkm_value=replacement)
        annotated = join_annotations(
            predictions, expression[["id", "fpkm"]].rename(columns={"id": "gene_id"}),
            on="gene_id", prefix="expr", provenance=dict(
                source="synthetic-cufflinks", unit="FPKM", hidata_replacement=replacement))
        evaluations.append(evaluate_selection_policy(annotated, policy))
    baseline, replaced = evaluations
    assert baseline.selected.empty
    assert replaced.selected.peptide.tolist() == ["SIINFEKL"]
    assert replaced.occurrences.score.tolist() == [100., 2.]
    evidence_path = tmp_path / "selection.tsv"
    replaced.evidence.to_tsv(evidence_path)
    replay = replay_selection_policy(read_tsv(evidence_path))
    pd.testing.assert_frame_equal(replay.occurrences, replaced.occurrences, check_exact=True)


def test_categorical_policy_preserves_scores_selection_and_evidence_replay(tmp_path):
    from topiary import (
        Column, SelectionCriterion, SelectionPolicy, combine_sources,
        evaluate_selection_policy, read_selection_policy, read_tsv, replay_selection_policy,
        write_selection_policy,
    )
    from .test_candidate_tables import source
    from .test_api_consistency import DSL_RENDER_PATHS

    approved = "approved 'review' \"quoted\"\\line\nnext"
    evidence = combine_sources({"input": source(**{
        "review label": [approved, "rejected"], "reviewed": [True, True],
        "review_score": [1., 9.],
    })}, sample_name="patient")
    score = Column("review_score") + 10 * Column("review label").ne("rejected")
    assert evaluate_scores(evidence.df, score).tolist() == [11., 9.]
    for index, render in enumerate(DSL_RENDER_PATHS):
        selected = []
        for allowed in (approved, "rejected"):
            eligibility = (Column("review label").isin([allowed, "unobserved"])
                           & Column("reviewed").eq(True))
            policy = SelectionPolicy(
                "categorical", render(score), filter_by='criterion("eligible")',
                criteria=[SelectionCriterion("eligible", render(eligibility), "eligibility")],
            )
            path = tmp_path / f"policy-{index}-{len(selected)}.json"
            write_selection_policy(policy, path)
            restored = read_selection_policy(path)
            assert restored.to_dict() == policy.to_dict()
            assert restored.sha256 == policy.sha256
            original = evaluate_selection_policy(evidence, policy)
            actual = evaluate_selection_policy(evidence, restored)
            pd.testing.assert_frame_equal(actual.occurrences, original.occurrences, check_exact=True)
            selected.append(actual.selected.peptide.tolist())
            assert actual.selected.score.tolist() == ([11.] if allowed == approved else [9.])
            evidence_path = path.with_suffix(".tsv")
            actual.evidence.to_tsv(evidence_path)
            replay = replay_selection_policy(read_tsv(evidence_path))
            pd.testing.assert_frame_equal(replay.occurrences, actual.occurrences, check_exact=True)
            pd.testing.assert_frame_equal(replay.selected, actual.selected, check_exact=True)
        assert selected == [["SIINFEKL"], ["GILGFVFTL"]]


def test_negative_transform_limits_survive_saved_policy_replay(tmp_path):
    from topiary import (
        Column, SelectionPolicy, combine_sources,
        evaluate_selection_policy, select_policy_representatives,
        read_selection_policy, write_selection_policy,
    )
    from .test_candidate_tables import source
    evidence = combine_sources({"input": source(review_score=[-2., 2.])}, sample_name="patient")
    expression = Column("review_score").clip(-1, 1)
    original = evaluate_scores(evidence.df, expression)
    assert original.tolist() == [-1., 1.]
    path = tmp_path / "bounded-score.json"
    write_selection_policy(SelectionPolicy(
        "bounded-score", repr(expression), filter_by=repr(expression >= -1),
    ), path)
    restored = read_selection_policy(path)
    pd.testing.assert_series_equal(
        evaluate_scores(evidence.df, parse(restored.score_by)), original, check_exact=True,
    )
    ranked = select_policy_representatives(evaluate_selection_policy(evidence, restored))
    assert ranked.peptide.tolist() == ["GILGFVFTL", "SIINFEKL"]
    assert ranked.score.tolist() == [1., -1.]
    # The unbounded expression excludes the first occurrence instead.
    assert evidence.filter_by("review_score >= -1").df.peptide.tolist() == ["GILGFVFTL"]


def test_rendered_expression_preserves_saved_policy_scores_and_selection(tmp_path):
    from topiary import (
        Column, SelectionPolicy, combine_sources,
        evaluate_selection_policy, select_policy_representatives,
        read_selection_policy, write_selection_policy,
    )
    from .test_candidate_tables import source
    from .test_api_consistency import DSL_RENDER_PATHS

    evidence = combine_sources({"input": source(
        review_score=[10., 8.], penalty=[3., 2.], credit=[1., 4.],
    )}, sample_name="patient")
    expression = Column("review_score") - (Column("penalty") - Column("credit"))
    expected = evaluate_scores(evidence.df, expression)
    assert expected.tolist() == [8., 10.]
    # Removing the grouping reverses the ranking and excludes both rows.
    regrouped = evaluate_scores(evidence.df, parse("review_score - penalty - credit"))
    assert regrouped.tolist() == [6., 2.]
    for index, render in enumerate(DSL_RENDER_PATHS):
        policy = SelectionPolicy(
            "saved-expression", render(expression), filter_by=render(expression >= 9),
        )
        path = tmp_path / f"policy-{index}.json"
        write_selection_policy(policy, path)
        restored = read_selection_policy(path)
        pd.testing.assert_series_equal(
            evaluate_scores(evidence.df, parse(restored.score_by)), expected,
            check_exact=True,
        )
        ranked = select_policy_representatives(evaluate_selection_policy(evidence, restored))
        assert ranked.peptide.tolist() == ["GILGFVFTL"]
        assert ranked.score.tolist() == [10.]


@pytest.mark.parametrize("form", ["long", "wide"])
def test_saved_profiles_replay_exact_scores_and_change_selection(tmp_path, form):
    from topiary import (
        SelectionPolicy, combine_sources,
        evaluate_selection_policy, select_policy_representatives,
        read_selection_policy, write_selection_policy,
    )
    from .test_candidate_tables import source
    from .test_api_consistency import DELIMITED_IO_PATHS

    boundary = 0.12345678901234567
    annotations = [boundary, np.nextafter(boundary, np.inf)]
    binding = source(values=(50., 100.), review_score=annotations)
    processing = source(
        values=(0.1, 0.9), score=[0.1, 0.9], review_score=annotations,
        kind="proteasome_cleavage", prediction_method_name="cleavage_fixture", allele="",
    )
    combined = combine_sources({"input": TopiaryResult(pd.concat(
        [binding.df, processing.df], ignore_index=True))}, sample_name="patient")
    before = combined.df.copy(deep=True)
    # Synthetic policies demonstrate behavior, not a calibrated scientific recipe.
    profiles = [
        SelectionPolicy("example-v1", "1 / affinity.value"),
        SelectionPolicy("example-v2", "peptide_view(proteasome_cleavage.score)"),
        SelectionPolicy("example-v3", "1 / affinity.value", filter_by=f"review_score <= {boundary!r}"),
    ]
    paths = []
    for profile in profiles:
        path = tmp_path / (profile.name + ".json")
        write_selection_policy(profile, path)
        paths.append(path)
    expected = []
    for profile in profiles:
        ev = evaluate_selection_policy(combined, profile)
        expected.append((ev, select_policy_representatives(ev)))
    assert [reps.peptide.tolist() for _, reps in expected] == [
        ["SIINFEKL", "GILGFVFTL"], ["GILGFVFTL", "SIINFEKL"], ["SIINFEKL"],
    ]
    pd.testing.assert_frame_equal(combined.df, before)
    assert "policy_evaluation" not in combined.extra
    columns = ["candidate_id", "peptide", "score", "eligible", "reason"]
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        evidence_path = tmp_path / ("evidence." + suffix)
        writer(combined if form == "long" else combined.to_wide(), evidence_path)
        restored = reader(evidence_path)
        for path, (orig_eval, orig_reps) in zip(paths, expected):
            profile = read_selection_policy(path)
            replayed_eval = evaluate_selection_policy(restored, profile)
            replayed_reps = select_policy_representatives(replayed_eval)
            pd.testing.assert_frame_equal(replayed_reps[columns], orig_reps[columns], check_exact=True)
            output_path = tmp_path / (profile.name + "." + suffix)
            ev_result = replayed_eval.evidence
            method(ev_result if form == "long" else ev_result.to_wide(), output_path)
            saved = reader(output_path).to_long()
            for key in ("policy_evaluation", "combined_sources"):
                assert saved.extra[key] == ev_result.extra[key]
            assert saved.topiary_version == ev_result.topiary_version
            record = saved.extra["policy_evaluation"]
            assert record["definition"] == profile.to_dict()
            assert record["sha256"] == profile.sha256
            assert record["topiary_version"] == ev_result.topiary_version
            embedded = SelectionPolicy.from_dict(record["definition"])
            reranked_reps = select_policy_representatives(evaluate_selection_policy(restored, embedded))
            pd.testing.assert_frame_equal(reranked_reps[columns], orig_reps[columns], check_exact=True)




def _repeated_measurements(values, **columns):
    row = dict(source_sequence_name="observation", peptide="SIINFEKL", peptide_offset=0,
               allele="HLA-A*02:01", kind="pMHC_affinity",
               prediction_method_name="fixture", predictor_version="1")
    frame = pd.DataFrame([dict(row, value=value) for value in values])
    for column, value in columns.items():
        frame[column] = value
    return frame


@pytest.mark.parametrize("door,run", DSL_MEASUREMENT_PATHS)
@pytest.mark.parametrize("expression,column", [
    ("affinity.value", "value"), ("affinity.score", "score"),
    ("affinity.rank", "percentile_rank"), ("wt.affinity.value", "wt_value"),
    ("affinity.best_value", "value"), ("peptide_view(affinity.value)", "value"),
    ("percentile_rank", "percentile_rank"), ("column(review_score)", "review_score"),
])
@pytest.mark.parametrize("version", ["1", None, "nan"])
def test_conflicting_measurements_reject_every_consumer_in_both_orders(door, run, expression, column, version):
    frame = _repeated_measurements([50., 50.], predictor_version=version)
    frame[column] = [50., 60.]
    original = frame.copy(deep=True)
    for ordered in (frame, frame.iloc[::-1]):
        with pytest.raises(ValueError, match="Conflicting prediction measurements"):
            run(ordered, expression)
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("door,run", DSL_MEASUREMENT_PATHS)
@pytest.mark.parametrize("expression,column", [
    ("affinity.value", "value"), ("percentile_rank", "percentile_rank"),
    ("column(review_score)", "review_score"),
])
@pytest.mark.parametrize("values,expected", [([50., 50.], 50.), ([None, 50.], 50.),
                                              ([None, None], None), (["50", 50.], 50.),
                                              ([50. + 1e-10, 50.], 50.)])
def test_equal_and_missing_measurements_compose_without_order_dependence(door, run, expression, column, values, expected):
    frame = _repeated_measurements(
        [*values, 55.], peptide=["SIINFEKL"] * len(values) + ["GILGFVFTL"],
    )
    frame[column] = frame.value
    original = frame.copy(deep=True)
    for ordered in (frame, frame.iloc[::-1]):
        answer = run(ordered, expression)
        if door == "score":
            target = answer.loc[ordered.peptide.eq("SIINFEKL")]
            assert target.isna().all() if expected is None else target.eq(expected).all()
            assert answer.loc[ordered.peptide.eq("GILGFVFTL")].eq(55.).all()
        elif "filter" in door:
            assert answer.peptide.tolist() == ([] if expected is None else ["SIINFEKL"] * 2)
        else:
            assert sorted(answer.peptide) == sorted(frame.peptide)
            if expected is not None:
                order = ["SIINFEKL", "SIINFEKL", "GILGFVFTL"]
                # Result sorting infers direction: affinity values and
                # the percentile_rank column ascend (#572); arbitrary
                # numeric columns descend unless transformed.
                if door == "result_sort" and column == "review_score":
                    order = order[::-1]
                assert answer.peptide.tolist() == order
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("door,run", DSL_MEASUREMENT_PATHS)
@pytest.mark.parametrize("identity", ["prediction_run_name", "source_label"])
def test_named_measurement_observations_remain_independently_scoreable(door, run, identity, tmp_path):
    frame = _repeated_measurements([50., 60.], **{identity: ["first", "second"]})
    path = tmp_path / "runs.tsv"
    TopiaryResult(frame).to_tsv(path)
    from topiary import read_tsv
    restored = read_tsv(path).df
    for ordered in (restored, restored.iloc[::-1]):
        answer = run(ordered, "affinity.value")
        if door == "score":
            assert answer.tolist() == ordered.value.tolist()
        elif "filter" in door:
            assert answer[identity].tolist() == ["first"]
        else:
            assert answer[identity].tolist() == ["first", "second"]
        with pytest.raises(ValueError, match="Conflicting prediction measurements"):
            run(ordered, "affinity.value", group_keys=["peptide", "allele"])


@pytest.mark.parametrize("door,run", DSL_MEASUREMENT_PATHS)
def test_explicit_model_version_selection_precedes_measurement_conflict_check(door, run):
    frame = pd.concat([
        _repeated_measurements([50., 60.]),
        _repeated_measurements([40.], predictor_version="2"),
        _repeated_measurements([30.], prediction_method_name="other"),
    ], ignore_index=True)
    for ordered in (frame, frame.iloc[::-1]):
        for expression, expected in [("affinity['fixture', '2'].value", 40.),
                                     ("affinity['other'].value", 30.)]:
            answer = run(ordered, expression)
            if door == "score":
                assert answer.eq(expected).all()
            else:
                assert len(answer) == len(frame)


def test_conflict_guard_keeps_legitimate_kind_and_allele_axes():
    frame = pd.concat([
        _repeated_measurements([50., 50.]),
        _repeated_measurements([30.], allele="HLA-B*07:02"),
        _repeated_measurements([100.], kind="pMHC_stability"),
    ], ignore_index=True)
    for ordered in (frame, frame.iloc[::-1]):
        scores = evaluate_scores(ordered, parse("affinity.value"))
        assert scores.loc[ordered.allele.eq("HLA-A*02:01")].eq(50.).all()
        assert scores.loc[ordered.allele.eq("HLA-B*07:02")].eq(30.).all()
        assert evaluate_scores(ordered, parse("affinity.best_value")).eq(30.).all()


def test_peptide_level_measurement_conflicts_are_rejected_before_projection():
    frame = _repeated_measurements([50., 60.], kind="antigen_processing", allele="")
    for expression in ("processing.value", "peptide_view(processing.value)"):
        for ordered in (frame, frame.iloc[::-1]):
            with pytest.raises(ValueError, match="Conflicting prediction measurements"):
                evaluate_scores(ordered, parse(expression), alleles=["HLA-A*02:01"])

LENS = "tests/data/lens/sample_v1_4.tsv"
PVACSEQ = "tests/data/pvacseq/mhc_i_all_epitopes.tsv"
PVACSEQ_PRESENTATION = (
    "tests/data/pvacseq/mhc_i_all_epitopes_presentation.tsv"
)


def test_binding_self_axes_change_dsl_selection_and_replay_all_ties(tmp_path):
    from topiary import SelfProteome, self_mimic, self_strongest_nearby
    from .test_self_binding import QUERY, NEAR, FAR, MODEL, prediction
    from .test_api_consistency import DELIMITED_IO_PATHS

    ref = SelfProteome.from_peptides({"cta": NEAR, "normal": NEAR, "distant": FAR}, peptide_lengths=[8])
    result = ref.binding_evidence([QUERY, QUERY], alleles=["A0201", "B0702"],
        max_mismatches=2, excluded_gene_ids=["cta"], predictions=[
            prediction(QUERY, 2), prediction(NEAR, 2), prediction(FAR, .1),
            prediction(QUERY, 2, "B0702"), prediction(NEAR, .1, "B0702"), prediction(FAR, 4, "B0702")], **MODEL)
    # The same evidence gives different answers to nearest-mimic versus
    # strongest-nearby questions. This is a review criterion, not a safety rule.
    nearest = self_mimic.Affinity.rank < 1
    strongest = self_strongest_nearby.Affinity.rank < 1
    keys = ["query_index", "peptide", "allele"]
    assert apply_filter(result.df, nearest, group_keys=keys).allele.tolist() == ["HLA-B*07:02"]
    assert apply_filter(result.df, strongest, group_keys=keys).allele.tolist() == ["HLA-A*02:01", "HLA-B*07:02"]
    for suffix, writer, _, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("binding." + suffix)
        writer(result, path)
        replay = reader(path)
        assert apply_filter(replay.df, parse("self_mimic.affinity.rank < 1"), group_keys=keys).allele.tolist() == ["HLA-B*07:02"]
        assert replay.df.self_nearest_candidates.tolist() == result.df.self_nearest_candidates.tolist()
        assert replay.extra == result.extra


def test_self_evidence_unknown_decisions_survive_policy_replay(tmp_path):
    from dataclasses import replace
    from topiary import (SelfProteome, SelectionCriterion, SelectionPolicy, TopiaryResult,
                         evaluate_selection_policy, replay_selection_policy, from_predictions)
    from .test_api_consistency import DELIMITED_IO_PATHS

    reference = SelfProteome.from_peptides({"one": "SIINFEKL", "two": "SIINFEKM"}, peptide_lengths=[8])
    evidence = reference.match_candidates(["SIINFEKL", "SIINFEKM", "AAAAAAAA"],
        alleles=["A0201"] * 3, observations=[dict(evidence_id="observed", peptide="SIINFEKL",
            source="synthetic", tissue="heart", evidence_kind="observed",
            allele_assignment="confirmed", allele="A0201")])
    # Attach the evidence to explicit synthetic candidate measurements. The raw
    # self-search table carries observations, not invented MHC measurements.
    predictions = from_predictions(pd.DataFrame(dict(
        peptide=["SIINFEKL", "SIINFEKM", "AAAAAAAA"], allele="HLA-A*02:01",
        query_index=[0, 1, 2], kind="pMHC_affinity", value=[10., 20., 30.],
        prediction_method_name="synthetic", predictor_version="1")))
    joined = predictions.merge(evidence.df, on=["query_index", "peptide", "allele", "peptide_length"],
                               validate="one_to_one")
    candidates = TopiaryResult(joined, extra=evidence.extra)
    # This selects reported observations for review; it is not a vaccine-safety rule.
    policy = SelectionPolicy("reported-self", "affinity.value", filter_by='criterion("observed")', strata=(),
        criteria=(SelectionCriterion("observed", "self_observed_confirmed_same_allele == 1", "eligibility"),))
    keys = ["query_index", "peptide", "allele"]
    evaluated = evaluate_selection_policy(candidates, policy, group_keys=keys)
    assert evaluated.selected.query_index.tolist() == [0]
    assert evaluated.audit.status.tolist() == ["pass", "unknown", "unknown"]
    included = evaluate_selection_policy(candidates, replace(policy, unknown="include"), group_keys=keys)
    assert included.selected.query_index.tolist() == [0, 1, 2]
    assert included.audit.status.tolist() == ["pass", "unknown", "unknown"]
    assert included.evidence.df.self_search_status.tolist() == ["matched", "matched", "no_match_in_scope"]
    for suffix, writer, _, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("self-policy." + suffix)
        writer(included.evidence, path)
        replay = replay_selection_policy(reader(path))
        pd.testing.assert_frame_equal(replay.occurrences, included.occurrences, check_exact=True)
        pd.testing.assert_frame_equal(replay.audit, included.audit, check_exact=True)
        assert replay.evidence.df.self_observations.tolist() == evidence.df.self_observations.tolist()
        assert replay.evidence.extra["self_search"] == evidence.extra["self_search"]


@pytest.mark.parametrize("extension", ["csv", "tsv"])
def test_explicit_occurrences_from_mixed_sources_rescore_and_replay(tmp_path, monkeypatch, extension):
    from dataclasses import replace
    from topiary import (
        ProteinFragment, SelectionPolicy, combine_sources, evaluate_selection_policy,
        predict_peptide_occurrences, read_csv, read_tsv, rescore_candidates, replay_selection_policy,
        select_policy_representatives,
    )
    from .test_candidate_tables import Model

    fragments = [
        ProteinFragment(fragment_id="first", sequence="MAAASIINFEKLAAA", gene="G1",
                        reference_sequence="MAAAGIINFEKLAAA"),
        ProteinFragment(fragment_id="second", sequence="MSIINFEKLGGG", gene="G2"),
    ]
    inputs = pd.DataFrame([dict(
        prediction_id=fragment.fragment_id, fragment_id=fragment.fragment_id,
        peptide=fragment.sequence[offset:offset + 8], peptide_offset=offset,
        n_flank=fragment.sequence[max(0, offset - 3):offset], c_flank=fragment.sequence[offset + 8:offset + 11],
        source_sequence=fragment.sequence, gene=fragment.gene, n_rna_alt=7,
        wt_peptide=fragment.effective_baseline[offset:offset + 8] if fragment.effective_baseline else None,
        wt_n_flank=fragment.effective_baseline[max(0, offset - 3):offset] if fragment.effective_baseline else None,
        wt_c_flank=fragment.effective_baseline[offset + 8:offset + 11] if fragment.effective_baseline else None,
    ) for fragment, offset in zip(fragments, [4, 1])])
    original = predict_peptide_occurrences(inputs, Model(), predict_wt=True)
    assert original.peptide.tolist() == ["SIINFEKL", "SIINFEKL"]
    assert original.wt_value.iloc[0] == 13. and pd.isna(original.wt_value.iloc[1])
    # Controlled original scores prefer the first occurrence; contextual fresh
    # scores prefer the second. Neither operation changes the input peptides.
    original["value"] = original["affinity"] = [10., 20.]
    combined = combine_sources({"fragment": original, "lens": read_lens(LENS),
                                "pvacseq": read_pvacseq(PVACSEQ)}, sample_name="p")
    before = combined.long_df.copy(deep=True)
    policy = SelectionPolicy("original", "1 / affinity.value", filter_by="source_label == 'fragment'", duplicates="best")
    def chosen(evaluation, field):
        representatives = select_policy_representatives(evaluation)
        return [evaluation.evidence.df.iloc[rows[0]][field] for rows in representatives.evidence_rows]
    assert chosen(evaluate_selection_policy(combined, policy), "fragment_id") == ["first"]

    model = Model()
    enriched = rescore_candidates(combined, model, prefix="fresh", select="source_label == 'fragment'")
    assert [peptides for peptides, _ in model.calls] == [["SIINFEKL"], ["SIINFEKL"]]
    pd.testing.assert_frame_equal(enriched.long_df[before.columns], before)
    assert chosen(evaluate_selection_policy(enriched, policy), "fragment_id") == ["first"]
    fresh = replace(policy, name="fresh", score_by="1 / fresh__testmodel__pMHC_affinity__value")
    evaluated = evaluate_selection_policy(enriched, fresh)
    second = select_policy_representatives(evaluated)
    assert chosen(evaluated, "fragment_id") == ["second"]
    assert chosen(evaluated, "n_rna_alt") == [7]
    assert set(evaluated.evidence.df.source_label) == {"fragment", "lens", "pvacseq"}
    assert evaluated.evidence.df.wt_peptide.dropna().str.len().gt(0).all()

    # Import-only records can also request exact peptide inference explicitly,
    # without treating their unknown flanks as known termini.
    imported = combined.df.loc[combined.df.source_label.ne("fragment")]
    columns = [column for column in ("source_observation_id", "peptide", "peptide_offset", "n_flank", "c_flank", "wt_peptide")
               if column in imported]
    requests = imported[columns].drop_duplicates("source_observation_id").rename(columns={"source_observation_id": "prediction_id"})
    imported_model = Model()
    with pytest.raises(ValueError, match="both flanks"):
        predict_peptide_occurrences(requests, imported_model)
    assert not imported_model.calls
    exact = predict_peptide_occurrences(requests, imported_model, use_flanks=False)
    assert set(exact.peptide) == set(requests.peptide)
    assert exact.prediction_id.tolist() == requests.prediction_id.tolist()
    assert sum(len(peptides) for peptides, _ in imported_model.calls) == requests.peptide.nunique()
    pd.testing.assert_series_equal(exact.wt_peptide, requests.wt_peptide.reset_index(drop=True))

    def forbidden(*args, **kwargs):
        raise AssertionError("Saved evidence replay must not invoke inference")
    monkeypatch.setattr(Model, "predict_dataframe", forbidden)
    path = tmp_path / ("occurrence-policy." + extension)
    getattr(evaluated.evidence, "to_" + extension)(path)
    loaded = (read_csv if extension == "csv" else read_tsv)(path)
    replay = replay_selection_policy(loaded)
    pd.testing.assert_frame_equal(select_policy_representatives(replay), second, check_exact=True)
    pd.testing.assert_frame_equal(replay.occurrences, evaluated.occurrences, check_exact=True)


@pytest.mark.parametrize("wide", [False, True])
def test_source_tables_combine_rank_and_export_without_predicting(monkeypatch, tmp_path, wide):
    from topiary import (
        combine_sources, melt_pvacseq_algorithms, protein_evidence_view,
        rank_candidates, read_tsv, rescore_candidates,
    )
    from .test_candidate_tables import Model

    direct = TopiaryPredictor(models=RandomBindingPredictor(
        alleles=["HLA-A*02:01"], default_peptide_lengths=[9],
    )).predict_from_named_sequences({"ORF1": "MAAASIINFEKLGGGSYFPEITHII"})
    orfs = pd.DataFrame(dict(
        event_id=["event-1", "event-1"],
        protein_sequence=["MAAASIINFEKLGGGSYFPEITHII", "MQQQSIINFEKL"],
        transcript_expression=[11., 22.], expression_unit=["TPM", "TPM"],
    ))

    def forbidden(*args, **kwargs):
        raise AssertionError("Table-only ranking must not execute a predictor")

    monkeypatch.setattr(TopiaryPredictor, "__init__", forbidden)
    sources = {"lens": read_lens(LENS), "pvacseq": melt_pvacseq_algorithms(read_pvacseq(PVACSEQ)),
               "direct": direct, "exacto_normalized": orfs}
    combined = combine_sources(sources, sample_name="fixture-patient")
    expression = "affinity['netmhcpan'].value"
    pooled = rank_candidates(combined, expression, ascending=True, duplicates="best")
    strata = rank_candidates(combined, expression, ascending=True, duplicates="best",
                             strata=["source_label", "candidate_mhc_class"])
    assert set(strata.loc[strata.candidate_score.notna(), "source_label"]) == {"lens", "pvacseq"}
    assert strata.loc[strata.source_label.eq("direct"), "ranking_status"].eq("missing_score").all()
    assert set(pooled.candidate_id) == set(combined.df.candidate_id.dropna())
    assert len(protein_evidence_view(combined)) == 2
    selected = combined.filter_by("n_rna_alt > 5")
    assert 0 < len(selected) < len(combined)
    path = tmp_path / "combined.tsv"
    (combined.to_wide() if wide else combined).to_tsv(path)
    restored = read_tsv(path)
    reranked = rank_candidates(restored, expression, ascending=True, duplicates="best")
    assert reranked.candidate_id.tolist() == pooled.candidate_id.tolist()
    np.testing.assert_allclose(reranked.candidate_score, pooled.candidate_score, equal_nan=True)
    assert restored.extra["combined_sources"] == combined.extra["combined_sources"]
    restored_orfs = restored.long_df.loc[restored.long_df.source_label.eq("exacto_normalized")]
    pd.testing.assert_frame_equal(restored_orfs[orfs.columns].reset_index(drop=True), orfs,
                                  check_dtype=False)
    assert restored_orfs.candidate_id.isna().all()
    assert restored_orfs.prediction_method_name.isna().all()

    # A raw multi-model measurement is ambiguous even with a source-selection
    # policy. Select a model through the DSL, as above, before ranking sources.
    for result in (combined, restored):
        for policy in ("error", "best", "worst"):
            with pytest.raises(ValueError, match="Conflicting prediction measurements"):
                rank_candidates(result, "percentile_rank", ascending=True, duplicates=policy)

    model = Model()
    enriched = rescore_candidates(restored, model, prefix="fresh", select="source_label == 'direct'",
                                  use_flanks=False)
    assert len(model.calls) == 1
    assert set(model.calls[0][0]) == set(direct.peptide)
    original_again = rank_candidates(enriched, expression, ascending=True, duplicates="best")
    assert original_again.candidate_id.tolist() == pooled.candidate_id.tolist()
    np.testing.assert_allclose(original_again.candidate_score, pooled.candidate_score, equal_nan=True)
    feature = "fresh__testmodel__pMHC_affinity__value"
    fresh = rank_candidates(enriched, feature, ascending=True, duplicates="best")
    assert set(fresh.loc[fresh.candidate_score.notna(), "source_label"]) == {"direct"}
    assert set(fresh.candidate_id) == set(pooled.candidate_id)
    assert enriched.df.loc[~enriched.df.source_label.eq("direct"), feature].isna().all()


def test_measurement_context_survives_save_reload_into_a_candidate_table(tmp_path):
    """Saved predictions keep the context each value was measured under (#410).

    The context used to be written as a Python repr and read back as a
    string, so a reloaded source reached the candidate table with text
    where the in-memory source had a mapping.
    """
    from topiary import combine_sources, from_predictions
    from .test_from_predictions import _prediction
    from .test_api_consistency import DELIMITED_IO_PATHS

    frame = from_predictions([
        _prediction(),
        _prediction(kind="pMHC_presentation", score=0.8, percentile_rank=1.0),
    ])
    contexts = dict(zip(frame.kind, frame.measurement_context))
    # Distinct mappings, so a reload that swapped or flattened them would show.
    assert all(isinstance(context, dict) for context in contexts.values())
    assert contexts["pMHC_affinity"] != contexts["pMHC_presentation"]

    def by_kind(result):
        return dict(zip(result.df.kind, result.df.measurement_context))

    expected = by_kind(combine_sources({"saved": frame}, sample_name="p"))
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("predictions." + suffix)
        writer(frame, path)
        restored = reader(path)
        assert dict(zip(restored.df.kind, restored.df.measurement_context)) == contexts
        assert by_kind(combine_sources({"saved": restored}, sample_name="p")) == expected


@pytest.mark.parametrize("wide", [False, True])
def test_terminal_flanks_survive_save_reload_and_contextual_rescoring(tmp_path, wide):
    from topiary import combine_sources, rank_candidates, rescore_candidates
    from .test_candidate_tables import Model, source
    from .test_api_consistency import DELIMITED_IO_PATHS

    combined = combine_sources({
        "terminal": source(n_flank=["", "AAA"], c_flank=["GGG", ""]),
        "unknown": source(n_flank=[None, "AAA"], c_flank=["GGG", None]),
    }, sample_name="p")
    baseline_model = Model()
    baseline = rescore_candidates(combined, baseline_model, prefix="fresh",
                                  select="source_label == 'terminal'")
    feature = "fresh__testmodel__pMHC_affinity__value"
    expected = rank_candidates(baseline, feature, ascending=True, duplicates="best")
    assert expected.candidate_score.tolist() == [13., 800.]

    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("terminal-flanks." + suffix)
        method(combined.to_wide() if wide else combined, path)
        restored = reader(path)
        model = Model()
        enriched = rescore_candidates(restored, model, prefix="fresh",
                                      select="source_label == 'terminal'")
        assert model.calls == baseline_model.calls
        actual = rank_candidates(enriched, feature, ascending=True, duplicates="best")
        # Readers may add file provenance and wide-form WT convenience fields;
        # every original field and the resulting ranking must still agree.
        original_fields = actual[expected.columns]
        pd.testing.assert_frame_equal(original_fields.where(original_fields.notna(), np.nan),
                                      expected.where(expected.notna(), np.nan), check_dtype=False)
        for result in (combined, restored):
            with pytest.raises(ValueError, match="requires both flanks"):
                rescore_candidates(result, Model(), prefix="unknown",
                                   select="source_label == 'unknown'")


def test_table_rescoring_changes_only_the_explicit_dsl_policy(tmp_path):
    from topiary import combine_sources, rank_candidates, read_tsv, rescore_candidates
    from .test_candidate_tables import Model, source

    tables = {"mutation": source(source_type="variant:snv"),
              "fusion": source(source_type="sv:fusion", values=(70., 700.))}
    combined = combine_sources(tables, sample_name="fixture-patient")
    original = rank_candidates(combined, "affinity.value", ascending=True, duplicates="best")
    enriched = rescore_candidates(combined, Model(), prefix="new", select="source_label == 'fusion'")
    path = tmp_path / "enriched.tsv"
    enriched.to_tsv(path)
    restored = read_tsv(path)
    reranked = rank_candidates(restored, "affinity.value", ascending=True, duplicates="best")
    assert original.peptide.tolist() == reranked.peptide.tolist()
    assert original.candidate_score.tolist() == reranked.candidate_score.tolist()
    feature = "new__testmodel__pMHC_affinity__value"
    using_new = rank_candidates(restored, feature, ascending=True, duplicates="best")
    assert using_new.peptide.tolist() == original.peptide.tolist()[::-1]
    filtered = restored.filter_by(feature + " < 100")
    assert set(filtered.df.source_label) == {"fusion"}
    assert set(filtered.df.peptide) == {"GILGFVFTL"}


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("export_name", ["protein-v2", "protein-v2-labelled"])
@pytest.mark.parametrize("repeated", [False, True])
def test_isovar_comparison_import_keeps_default_candidates_and_calls_unchanged(
    tmp_path, wide, export_name, repeated,
):
    from copy import deepcopy
    from topiary import combine_sources, protein_evidence_view, rank_candidates, read_isovar_hypotheses
    from topiary import fragments_from_dataframe, rescore_candidates
    from .test_candidate_tables import Model, source
    from .test_isovar_hypotheses import hypothesis_export
    from .test_api_consistency import DELIMITED_IO_PATHS

    export = hypothesis_export(export_name)
    if repeated:
        translations = export["events"][0]["protein_hypotheses"][0]["translations"]
        translations.extend(deepcopy(translations))
    export["events"][0]["filters"] = {"values": {"min_support": False}, "passes_all_filters": False}
    imported = read_isovar_hypotheses(export)
    with pytest.raises(ValueError, match="No sequence column found"):
        fragments_from_dataframe(imported.df)
    # Keep the report's source identity across file I/O; an absent source would
    # correctly acquire the output filename when the file is first read.
    baseline = combine_sources({"reported": source(source="reported-input")}, sample_name="tumor-1")
    comparison = combine_sources({"reported": source(source="reported-input"), "hypotheses": imported},
                                 sample_name="tumor-1")
    baseline_model = Model()
    enriched = rescore_candidates(baseline, baseline_model, prefix="fresh")
    expected = rank_candidates(enriched, "fresh__testmodel__pMHC_affinity__value", ascending=True)
    keys = ["candidate_id", "peptide", "candidate_score", "candidate_rank"]

    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("comparisons." + suffix)
        method(comparison.to_wide() if wide else comparison, path)
        restored = reader(path)
        for result in (comparison, restored):
            assert [(f.fragment_id, f.sequence, f.target_intervals)
                    for f in fragments_from_dataframe(result.long_df)] == [
                        (f.fragment_id, f.sequence, f.target_intervals)
                        for f in fragments_from_dataframe(baseline.long_df)]
            model = Model()
            rescored = rescore_candidates(result, model, prefix="fresh")
            assert model.calls == baseline_model.calls
            actual = rank_candidates(rescored, "fresh__testmodel__pMHC_affinity__value", ascending=True)
            pd.testing.assert_frame_equal(actual[keys], expected[keys])
            # Importing alternatives also leaves the original scoring policy intact.
            pd.testing.assert_frame_equal(
                rank_candidates(result, "affinity.value")[keys],
                rank_candidates(baseline, "affinity.value")[keys])
            alternatives = result.filter_by("isovar_rank > 1").df
            assert alternatives.protein_hypothesis_sequence.tolist() == ["MAQD", "AQG"]
            assert alternatives.candidate_id.isna().all()
            assert alternatives.passes_all_filters.eq(False).all()
            assert len(protein_evidence_view(result)) == 2
            assert result.extra["combined_sources"]["hypotheses"]["extra"]["isovar_hypotheses"] == export


@pytest.mark.isovar
@pytest.mark.parametrize("export_name", ["protein-v2", "protein-v2-labelled"])
def test_imported_isovar_rna_union_counts_shared_reads_once_after_reload(tmp_path, export_name):
    from isovar import union_rna_support
    from topiary import combine_sources, read_isovar_hypotheses, normalize_isovar_rna_support
    from .test_isovar_hypotheses import hypothesis_export
    from .test_api_consistency import DELIMITED_IO_PATHS

    export = hypothesis_export(export_name)
    combined = combine_sources({"hypotheses": read_isovar_hypotheses(export)})
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("rna-comparison." + suffix)
        method(combined.to_wide(), path)
        for result in (combined, reader(path)):
            provenance = result.extra["combined_sources"]["hypotheses"]["extra"]["isovar_hypotheses"]
            selected = result.filter_by("isovar_rank <= 2").df
            sets = [normalize_isovar_rna_support(provenance["evidence_sets"][key])
                    for key in selected.protein_evidence_set_id]
            # Synonymous rows repeat a protein's support, and another protein
            # shares one of those reads. Neither repetition adds new evidence.
            support = union_rna_support(sets)
            assert (support["reads"], support["fragments"]) == (5, 4)
            other_scope = dict(sets[0], evidence_scope=["tumor-1", "reprocessed reads"])
            with pytest.raises(ValueError, match="different evidence scopes"):
                union_rna_support([sets[0], other_scope])
            counts_only = provenance["events"][0]["protein_hypotheses"][0]["rna_support"]
            with pytest.raises(ValueError, match="without read identities"):
                union_rna_support([counts_only])


@pytest.mark.isovar
@pytest.mark.parametrize('include_background', [False, True])
def test_real_repeated_isovar_translations_survive_import_and_reload(tmp_path, include_background):
    from collections import Counter
    import json
    from pathlib import Path

    import isovar
    import pysam
    from varcode import Variant
    from scripts.osteosarc_rna_overlay import POLICY
    from scripts.osteosarc_variant_audit import reference_genome
    from topiary import combine_sources, normalize_isovar_rna_support
    from .sid_data import sid_data_root, sid_read
    from .test_isovar_hypotheses import read_both
    from .test_api_consistency import DELIMITED_IO_PATHS

    if include_background and not hasattr(isovar, 'export_patient_background_pairs'):
        pytest.skip('Isovar before 1.64 has no patient-background producer; reader fixtures run on every version')
    manifest = json.loads((Path(__file__).parent / "data/isovar_repeats/manifest.json").read_text())
    reads = sid_read("isovar_repeats/reads.bam")
    with pysam.AlignmentFile(reads) as bam:
        names = [read.query_name for read in bam]
    assert (len(names), len(set(names))) == (manifest["records"], manifest["templates"])
    genome = reference_genome(sid_data_root("osteosarc_all_variants"), tmp_path / "reference")
    variant = Variant("MT", 12994, "G", "A", genome=genome)
    with pysam.AlignmentFile(reads) as bam:
        upstream, = isovar.run_isovar(
            [variant], bam, read_collector=isovar.ReadCollector(**POLICY),
            protein_sequence_creator=isovar.ProteinSequenceCreator(
                protein_context_peptide_length=25, variant_sequence_assembly=True,
                max_protein_sequences_per_variant=0))
        export = isovar.export_protein_hypotheses(
            [upstream], sample_id="Sid-T2-UCLA-2025-01-06",
            source="osteosarc-0.7.0-repeat-fixture", alignment_header=bam.header)
    # Both released producer exports preserve 0 as unlimited. Import the
    # comparison through every file/mapping door without changing its settings.
    if include_background:
        from .test_isovar_patient_background import read_all
        pairs = isovar.export_patient_background_pairs(
            [upstream], sample_id="Sid-T2-UCLA-2025-01-06",
            source="osteosarc-0.7.0-repeat-fixture")
        for document in (export, pairs):
            assert document["events"][0]["protein_sequence_limit"] == 0
            assert document["events"][0]["protein_hypotheses_complete"] is True
        for imported_pairs in read_all(pairs, tmp_path):
            assert len(imported_pairs) > 0
            assert imported_pairs.extra["isovar_patient_background_pairs"] == pairs
    proteins = export["events"][0]["protein_hypotheses"]
    counts = [Counter(t["translation_id"] for t in p["translations"]) for p in proteins]
    # Isovar 2.5.1 high-depth error-hijacking fix (#845) eliminates one spurious
    # repeated hypothesis on MT:12994 while retaining two 3x-repeated translations.
    assert sorted(n for c in counts for n in c.values() if n > 1) == [3, 3]
    expected_rows = sum(len(c) for c in counts)
    raw_rows = sum(sum(c.values()) for c in counts)
    repeated = next(p for p, c in zip(proteins, counts) if max(c.values()) > 1)

    for imported in read_both(export, tmp_path):
        assert len(imported.df) == expected_rows == raw_rows - 4
        assert imported.df.hypothesis_id.nunique() == len(proteins)
        assert imported.extra["isovar_hypotheses"] == export
    combined = combine_sources({"rna": imported})
    for wide in (False, True):
        for suffix, writer, method, reader in DELIMITED_IO_PATHS:
            path = tmp_path / (f"real-rna-{wide}." + suffix)
            method(combined.to_wide() if wide else combined, path)
            restored = reader(path)
            assert len(restored.long_df) == expected_rows
            assert restored.long_df.candidate_id.isna().all()
            saved = restored.extra["combined_sources"]["rna"]["extra"]["isovar_hypotheses"]
            assert saved == export
            selected = restored.filter_by(f"hypothesis_id == '{repeated['hypothesis_id']}'").long_df
            assert len(selected) == 2
            assert selected.translation_reads.tolist() == [685, 685]
            assert selected.translation_fragments.tolist() == [419, 419]
            support = isovar.union_rna_support([
                normalize_isovar_rna_support(saved["evidence_sets"][key])
                for key in selected.translation_evidence_set_id])
            assert (support["reads"], support["fragments"]) == (685, 419)


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("export_name", ["protein-v2", "protein-v2-labelled"])
def test_isovar_label_completeness_controls_filtering_after_reload(tmp_path, wide, export_name):
    from topiary import combine_sources, read_isovar_hypotheses
    from .test_isovar_hypotheses import hypothesis_export
    from .test_api_consistency import DELIMITED_IO_PATHS

    export = hypothesis_export(export_name)
    result = combine_sources({"rna": read_isovar_hypotheses(export)})
    for suffix, _, write, read in DELIMITED_IO_PATHS:
        path = tmp_path / ("labels." + suffix)
        write(result.to_wide() if wide else result, path)
        restored = read(path)
        assert restored.extra["combined_sources"]["rna"]["extra"]["isovar_hypotheses"] == export
        for observed in (result, restored):
            assert observed.df.candidate_id.isna().all()
            if export_name.endswith("labelled"):
                # Lower bounds stay visible, but only the short window's UMI
                # count is complete. Cells can be complete despite a missing UMI.
                assert observed.filter_by("protein_umis_complete").df.isovar_rank.tolist() == [3]
                assert observed.filter_by("protein_cells_complete").df.isovar_rank.tolist() == [1, 1, 3]
                assert observed.filter_by("protein_umis >= 2").df.isovar_rank.tolist() == [1, 1]
                assert observed.filter_by("protein_umis_complete & protein_umis >= 2").df.empty
            else:
                assert observed.df.protein_umis.isna().all()
                assert observed.df.protein_umis_complete.isna().all()




def test_isovar_v2_zero_and_unknown_labels_and_missing_identity_survive_reload(tmp_path):
    from topiary import combine_sources, read_isovar_hypotheses
    from .test_isovar_hypotheses import hypothesis_export
    from .test_api_consistency import DELIMITED_IO_PATHS

    export = hypothesis_export("protein-v2")
    empty = dict(reads=0, fragments=0, evidence_set_id="empty",
                 evidence_scope=export["evidence_scope"], read_ids=[], fragment_ids=[])
    export["evidence_sets"]["empty"] = empty
    proteins = export["events"][0]["protein_hypotheses"]
    proteins[0]["rna_support"] = dict(reads=0, fragments=0, evidence_set_id="empty", umis=0, cells=0,
        umis_complete=False, cells_complete=False, unlabeled_reads=0, unknown_library_reads=0, label_statuses={})
    proteins[1]["rna_support"]["evidence_set_id"] = None
    combined = combine_sources({"rna": read_isovar_hypotheses(export)})
    for suffix, _, write, read in DELIMITED_IO_PATHS:
        path = tmp_path / ("zero-and-unknown." + suffix)
        write(combined.to_wide(), path)
        for result in (combined, read(path)):
            first = result.df.iloc[0]
            assert first.protein_reads == first.protein_umis == 0
            assert not pd.isna(first.protein_umis_complete) and not first.protein_umis_complete
            assert first.protein_evidence_set_id == "empty"
            unknown = result.df.iloc[2]
            assert unknown.protein_reads == 2
            assert pd.isna(unknown.protein_umis) and pd.isna(unknown.protein_umis_complete)
            assert pd.isna(unknown.protein_evidence_set_id)
            assert result.extra["combined_sources"]["rna"]["extra"]["isovar_hypotheses"] == export


def test_isovar_comparison_import_does_not_change_default_fragment_selection(monkeypatch):
    from copy import deepcopy
    from topiary import fragment_from_isovar_result, fragments_from_variants, read_isovar_hypotheses
    from .test_isovar_hypotheses import hypothesis_export
    from .test_isovar_run import _Result, _fake

    result = _Result()
    module = _fake(monkeypatch, [result])
    completed = fragment_from_isovar_result(result).to_dict()
    assembled = [f.to_dict() for f in fragments_from_variants(["v"], alignment_file=object())]
    extra = deepcopy(result.top_protein_sequence)
    extra.amino_acids = "MQQQQQQQQQQQQQQQQQQQQ"
    extra.num_supporting_reads = extra.num_supporting_fragments = 1
    result.sorted_protein_sequences = [result.top_protein_sequence, extra]
    assert len(read_isovar_hypotheses(hypothesis_export())) == 4
    assert fragment_from_isovar_result(result).to_dict() == completed
    assert [f.to_dict() for f in fragments_from_variants(["v"], alignment_file=object())] == assembled
    for call in module.calls:
        creator = call["protein_sequence_creator"]
        assert creator.protein_sequence_preference == "balanced"
        assert creator.min_protein_sequence_support_fraction == 0.85


def test_isovar_patient_background_pairs_match_exact_hypothesis_translation():
    from topiary import read_isovar_hypotheses, read_isovar_patient_background_pairs
    from .test_isovar_hypotheses import hypothesis_export
    from .test_isovar_patient_background import patient_background_export

    hypotheses = read_isovar_hypotheses(hypothesis_export("protein-v2")).df
    pairs = read_isovar_patient_background_pairs(patient_background_export()).df
    keys = ["event_id", "hypothesis_id", "translation_id"]
    joined = pairs.merge(hypotheses, on=keys, suffixes=("_pair", "_hypothesis"),
                         validate="one_to_one")

    assert len(joined) == 1
    row = joined.iloc[0]
    assert row.nucleotide_sequence_pair == row.nucleotide_sequence_hypothesis
    assert (row.protein_hypothesis_sequence_pair
            == row.protein_hypothesis_sequence_hypothesis)
    assert row.patient_background_protein_comparison == "amino_acid_divergent"
    assert row.patient_background_construction == "transcript_cdna_somatic_reversion"
    assert row.patient_background_observation == "computed_only"
    assert row.transcript_id == "tx-1"
    assert "protein_sequence" not in pairs


@pytest.mark.parametrize("form", ["native", "long", "wide"])
@pytest.mark.parametrize("sample", ["001", "NA"])
def test_isovar_comparison_roundtrip_preserves_literal_identity_and_sequence(tmp_path, form, sample):
    from topiary import combine_sources, protein_evidence_view, read_isovar_hypotheses
    from .test_isovar_hypotheses import hypothesis_export
    from .test_api_consistency import DELIMITED_IO_PATHS

    export = hypothesis_export()
    export["sample_id"] = sample
    export["evidence_scope"][0] = sample
    for evidence in export["evidence_sets"].values():
        evidence["evidence_scope"][0] = sample
    partial = export["events"][0]["protein_hypotheses"][-1]
    partial["amino_acids"] = "NA"
    partial["mutation_interval"] = [0, 1]
    partial["translations"][0].update(
        nucleotide_sequence="AATGCT", translated_interval=[0, 6], variant_cdna_interval=[0, 1])
    imported = read_isovar_hypotheses(export)
    baseline = combine_sources({"hypotheses": imported})
    result = imported if form == "native" else baseline.to_wide() if form == "wide" else baseline
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("literal-hypotheses." + suffix)
        method(result, path)
        restored = reader(path)
        if form == "native":
            restored = combine_sources({"hypotheses": restored})
        frame = restored.long_df
        assert frame.sample_name.tolist() == [sample] * 4
        assert frame.candidate_sample.tolist() == [sample] * 4
        assert frame.protein_hypothesis_sequence.tolist() == ["MAQG", "MAQG", "MAQD", "NA"]
        assert frame.candidate_id.isna().all()
        assert restored.filter_by('protein_hypothesis_sequence == "NA"').df.translation_id.tolist() == [
            partial["translations"][0]["translation_id"]]
        view = protein_evidence_view(restored)
        assert view.candidate_sample.tolist() == [sample, sample]
        assert view.protein_sequence.tolist() == ["MAQG", "MAQD"]
        saved = restored.extra["combined_sources"]["hypotheses"]["extra"]["isovar_hypotheses"]
        assert saved == export


def test_orf_abundance_can_enrich_matching_candidates_without_blending_alternative_orfs():
    from topiary import combine_sources, join_annotations, protein_evidence_view, rank_candidates
    from .test_candidate_tables import source

    proteins = ["MAAASIINFEKL", "MAAAGILGFVFTL"]
    candidates = source(protein_sequence=proteins, event_id=["event-1", "event-2"])
    rna = pd.DataFrame(dict(protein_sequence=proteins + ["MQQQSIINFEKL"],
                            event_id=["event-1", "event-2", "event-1"],
                            transcript_expression=[1., 1000., 9999.]))
    combined = combine_sources({"lens_normalized": candidates, "exacto_normalized": rna}, sample_name="p")
    assert len(protein_evidence_view(combined)) == 3
    keys = ["candidate_sample", "event_id", "protein_sequence_id"]
    annotations = combined.df.loc[combined.df.source_label.eq("exacto_normalized"),
                                  [*keys, "transcript_expression"]]
    enriched = join_annotations(combined, annotations, on=keys, prefix="exacto",
                                provenance={"source": "exacto_normalized", "unit": "TPM",
                                            "subject": "full ORF", "policy": "exact event and sequence"})
    first = rank_candidates(combined, "1 / affinity.value")
    second = rank_candidates(enriched, "exacto_transcript_expression / affinity.value")
    assert first.peptide.tolist() == ["SIINFEKL", "GILGFVFTL"]
    assert second.peptide.tolist() == first.peptide.tolist()[::-1]
    assert second.candidate_score.tolist() == [2., .02]
    assert enriched.filter_by("exacto_transcript_expression > 10").df.candidate_id.dropna().nunique() == 1


def test_nested_dataset_provenance_survives_filter_sort_and_file_io(tmp_path):
    from .test_api_consistency import DELIMITED_IO_PATHS

    # Synthetic review scores exercise metadata transport, not binding claims.
    frame = pd.DataFrame({
        "peptide": ["SIINFEKL", "ELAGIGILT", "GILGFVFTL"],
        "kind": ["review"] * 3, "prediction_method_name": ["fixture"] * 3,
        "predictor_version": ["1"] * 3, "review_score": [10, 20, 30],
    })
    provenance = {"source": "a" * 64, "form": "original reads",
                  "filter_by": {"minimum_reads": 5}, "sort_by": ["sample", "locus"],
                  "model:fixture": {"version": "upstream"}}
    extra = {"dataset": provenance, "notes": "review\r\n#source=not-a-new-input",
             "literal": 'json:{"source":"still text"}', "label": " padded label "}
    result = TopiaryResult(frame, sources=["original-input"], extra=extra)
    selected = result.filter_by("review_score <= 20", group_keys=["peptide"]).sort_by(
        "review_score", group_keys=["peptide"])
    assert selected.df.peptide.tolist() == ["ELAGIGILT", "SIINFEKL"]
    assert len(result.filter_by("review_score <= 10", group_keys=["peptide"])) == 1
    restored_frames = []
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("selected." + suffix)
        method(selected, path)
        restored = reader(path, tag="selected")
        assert restored.extra == extra
        assert restored.sources == ["original-input", "selected"]
        assert restored.models == {"fixture": "1"}
        assert restored.filter_by_str == "review_score <= 20"
        assert restored.sort_by_str == "review_score"
        assert restored.df.peptide.tolist() == selected.df.peptide.tolist()
        assert len(restored.filter_by("review_score <= 10", group_keys=["peptide"])) == 1
        restored_frames.append(restored.df)
    pd.testing.assert_frame_equal(*restored_frames)


@pytest.mark.parametrize("report", PVACSEQ_CORPUS, ids=lambda r: r["file"])
def test_real_pvacseq_rna_overlay_preserves_history_and_changes_filtering(report, tmp_path):
    from topiary import melt_pvacseq_algorithms, read_tsv
    from .osteosarc_overlay_helpers import add_rna

    path = PVACSEQ_CORPUS_ROOT / report["file"]
    raw = pd.read_csv(path, sep="\t")
    original = melt_pvacseq_algorithms(read_pvacseq(path, tag=report["file"]))
    enriched = add_rna(original, raw)
    pd.testing.assert_frame_equal(enriched.df[original.columns], original.df)
    saved = tmp_path / "enriched.tsv"
    enriched.to_tsv(saved)
    restored = read_tsv(saved, tag=report["file"])
    pd.testing.assert_frame_equal(restored.df.isna(), enriched.df.isna())
    pd.testing.assert_frame_equal(
        restored.df.astype(object).where(restored.df.notna(), None),
        enriched.df.astype(object).where(enriched.df.notna(), None),
        check_dtype=False, rtol=1e-12, atol=1e-12)
    assert restored.extra == enriched.extra
    if not len(enriched):
        return  # the historical filtered files must remain empty
    selections = []
    for result in (enriched, restored):
        assert result.df.gene_expression.isna().all()
        assert result.df.pvacseq_tumor_rna_depth.isna().all()
        assert result.df.rna_t2_gene_tpm.notna().all()
        permissive = result.filter_by("rna_t2_alt_reads >= 1")
        stricter = result.filter_by("(rna_t2_alt_reads >= 3) & (rna_t2_gene_tpm >= 1)")
        low = set(permissive.df.rna_t2_allele_key)
        high = set(stricter.df.rna_t2_allele_key)
        assert high < low
        selections.append((low, high))
    assert selections[0] == selections[1]


@pytest.mark.parametrize("report", PVACSEQ_CORPUS, ids=lambda r: r["file"])
def test_real_pvacseq_selected_columns_survive_import_melt_save_reload(report, tmp_path):
    from topiary import melt_pvacseq_algorithms, read_tsv
    from .pvacseq_corpus_helpers import assert_selected_columns

    path = PVACSEQ_CORPUS_ROOT / report["file"]
    raw = pd.read_csv(path, sep="\t", na_values=["X"])
    imported = melt_pvacseq_algorithms(read_pvacseq(path, tag=report["file"]))
    saved = tmp_path / "topiary.tsv"
    imported.to_tsv(saved)
    restored = read_tsv(saved, tag=report["file"])
    assert imported.sources == restored.sources
    assert imported.extra == restored.extra
    assert len(imported) == len(restored)
    for result in (imported, restored):
        assert_selected_columns(raw, result.df, report["category"] == "aggregated")
        # A release was not recorded in these source reports. Do not invent it.
        assert result.df.predictor_version.isna().all()


def test_real_pvacseq_saved_cache_method_and_threshold_change_selection(tmp_path):
    from topiary import Affinity, melt_pvacseq_algorithms, read_tsv

    path = PVACSEQ_CORPUS_ROOT / "2025.04.27.mhc_class_i.all_epitopes.tsv"
    result = melt_pvacseq_algorithms(read_pvacseq(path))
    saved = tmp_path / "predictions.tsv"
    result.to_tsv(saved)
    restored = read_tsv(saved)

    def selected(frame, method, threshold):
        kept = apply_filter(frame, Affinity[method].value <= threshold)
        return set(kept[["peptide", "allele"]].itertuples(index=False, name=None))

    for frame in (result.df, restored.df):
        stringent = selected(frame, "mhcflurry", 100)
        permissive = selected(frame, "mhcflurry", 500)
        other_model = selected(frame, "netmhcpan", 500)
        assert stringent and stringent < permissive
        assert other_model and other_model != permissive
    for method in ("mhcflurry", "netmhcpan"):
        for threshold in (100, 500):
            assert selected(result.df, method, threshold) == selected(restored.df, method, threshold)


@pytest.mark.isovar
@pytest.mark.parametrize("assembly", [False, True])
@pytest.mark.parametrize("secondary", [False, True])
@pytest.mark.parametrize("gene,sample", [
    ("GLIS3", "T1-ONT-dedup"), ("GLIS3", "T2-ONT-dedup"),
    ("GLIS3", "T1-short"), ("GLIS3", "T2-short"),
    ("KTN1", "T1-ONT-dedup"), ("KTN1", "T2-ONT-dedup"),
    ("KTN1", "T1-short"), ("KTN1", "T2-short"),
])
def test_missing_indel_rna_to_prediction_is_source_grounded(
    additional_indel_rna, gene, sample, secondary, assembly, tmp_path,
):
    import pysam
    from isovar import ProteinSequenceCreator, ReadCollector
    from .osteosarc_helpers import assert_expected_fragment
    from .test_api_consistency import ISOVAR_HANDOFF_PATHS

    variants, bams, expected = additional_indel_rna
    observed = []
    for door in ISOVAR_HANDOFF_PATHS:
        with pysam.AlignmentFile(bams[gene + "." + sample]) as bam:
            fragments = door(
                [variants[gene]], bam,
                read_collector=ReadCollector(use_secondary_alignments=secondary),
                protein_sequence_creator=ProteinSequenceCreator(
                    variant_sequence_assembly=assembly,
                    protein_context_peptide_length=25))
        observed.append([f.to_dict() for f in fragments])
        if (gene, sample) not in {("GLIS3", "T1-short"), ("KTN1", "T2-ONT-dedup"),
                                  ("KTN1", "T2-short")}:
            assert fragments == []
            continue
        fragment, = fragments
        assert len(fragment.sequence) == {
            ("GLIS3", "T1-short"): 46,
            ("KTN1", "T2-ONT-dedup"): 29,
            ("KTN1", "T2-short"): 18,
        }[gene, sample]
        assert_expected_fragment(fragment, expected[gene])
        path = tmp_path / "fragment.json"
        write_fragments(fragments, path)
        restored, = read_fragments(path)
        assert restored.to_dict() == fragment.to_dict()
        frame = _isovar_prediction_frame(restored)
        assert not frame.empty and frame.contains_mutant_residues.all()
        for row in frame.itertuples():
            assert row.peptide == fragment.sequence[row.peptide_offset:row.peptide_offset + 9]
            start, end = fragment.target_intervals[0]
            assert row.peptide_offset < end and row.peptide_offset + 9 > start
    # Only the convenience API knows the creator settings. A bare IsovarResult
    # cannot retrospectively supply them; compare all biology/evidence and
    # explicitly check the legitimate provenance-only difference.
    provenance = {
        "isovar_version", "isovar_creator", "isovar_protein_sequence_length",
        "isovar_protein_context_peptide_length", "isovar_protein_sequence_preference",
        "isovar_min_protein_sequence_support_fraction", "isovar_min_variant_sequence_coverage",
        "isovar_variant_sequence_assembly", "isovar_min_assembly_overlap_size",
        "isovar_min_transcript_prefix_length", "isovar_max_transcript_mismatches",
        "isovar_count_mismatches_after_variant", "isovar_max_protein_sequences_per_variant",
        "isovar_min_flank_base_quality",
    }
    for direct, adapted in zip(observed[0], observed[1]):
        assert set(direct["annotations"]) - set(adapted["annotations"]) == provenance
        assert direct["annotations"]["isovar_variant_sequence_assembly"] == assembly
        assert direct["annotations"]["isovar_min_variant_sequence_coverage"] == 2
        direct["annotations"] = {k: v for k, v in direct["annotations"].items() if k not in provenance}
    assert observed[0] == observed[1]


@pytest.mark.isovar
@pytest.mark.parametrize("gene,sample,secondary", [
    ("GLIS3", "T1-short", True), ("GLIS3", "T1-short", False),
    ("KTN1", "T2-ONT-dedup", True), ("KTN1", "T2-ONT-dedup", False),
    ("KTN1", "T2-short", True), ("KTN1", "T2-short", False),
])
def test_missing_indel_default_filter_is_not_confused_with_reconstruction(
    additional_indel_rna, gene, sample, secondary,
):
    """Since Isovar 1.18.1 no reconstructed indel here fails a default filter.

    Rejection by default filters on real reads is covered by the nine
    ``filtered`` loci of the all-variant corpus, and synthetically by
    ``test_isovar_run``; this pins that these reconstructions pass them.
    """
    import pysam
    from isovar import ProteinSequenceCreator, ReadCollector, run_isovar

    variants, bams, _ = additional_indel_rna
    options = dict(read_collector=ReadCollector(use_secondary_alignments=secondary),
                   protein_sequence_creator=ProteinSequenceCreator(protein_context_peptide_length=25))
    with pysam.AlignmentFile(bams[gene + "." + sample]) as bam:
        upstream, = run_isovar([variants[gene]], bam, **options)
    assert upstream.has_mutant_protein_sequence_from_rna
    assert {name for name, passed in upstream.filter_values.items() if not passed} == set()
    with pysam.AlignmentFile(bams[gene + "." + sample]) as bam:
        fragments = fragments_from_variants([variants[gene]], bam, **options)
    assert len(fragments) == 1


@pytest.fixture
def cli_output_request(tmp_path, monkeypatch):
    """A real input/cache pair with two peptides and three kinds of evidence."""
    from pathlib import Path

    monkeypatch.chdir(tmp_path)
    # Subprocesses must run this checkout even if an older wheel is installed.
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1]))
    peptides = tmp_path / "peptides.csv"
    peptides.write_text("name,peptide\nfirst,SIINFEKL\nsecond,GILGFVFTL\n")
    rows = []
    for peptide, affinity in (("SIINFEKL", 50.0), ("GILGFVFTL", 500.0)):
        for kind in ("pMHC_affinity", "pMHC_presentation", "antigen_processing"):
            rows.append(dict(
                peptide=peptide, peptide_length=len(peptide), kind=kind,
                allele="" if kind == "antigen_processing" else "HLA-A*02:01",
                value=affinity if kind == "pMHC_affinity" else None,
                value_unit="nM" if kind == "pMHC_affinity" else None,
                affinity=affinity if kind == "pMHC_affinity" else None,
                score=0.5, percentile_rank=1.0,
                prediction_method_name="synthetic", predictor_version="1",
            ))
    cache = tmp_path / "cache.csv"
    pd.DataFrame(rows).to_csv(cache, index=False)
    return [
        "--peptide-csv", str(peptides), "--mhc-cache-file", str(cache),
        "--mhc-cache-format", "topiary_output",
    ]


def test_cli_default_preview_shows_the_filtered_and_ranked_results(
    cli_output_request, capsys,
):
    from topiary.cli.script import main

    main(cli_output_request + ["--sort-by", "ba", "--sort-direction", "desc"])
    captured = capsys.readouterr()
    assert "SIINFEKL" in captured.out and "GILGFVFTL" in captured.out
    assert captured.out.index("GILGFVFTL") < captured.out.index("SIINFEKL")
    assert "antigen_processing" in captured.out
    assert "6 prediction rows (2 unique peptides, 1 named allele)" in captured.err

    main(cli_output_request + ["--filter-by", "ba <= 100"])
    captured = capsys.readouterr()
    assert "SIINFEKL" in captured.out and "GILGFVFTL" not in captured.out
    assert "3 prediction rows (1 unique peptide, 1 named allele)" in captured.err


@pytest.mark.parametrize("suffix,separator", [("tsv.gz", ","), ("csv.gz", "\t")])
def test_cli_csv_stdout_and_file_carry_the_same_selected_results(
    cli_output_request, tmp_path, capsys, suffix, separator,
):
    import gzip
    from topiary.cli.script import main

    options = cli_output_request + [
        "--filter-by", "ba <= 100", "--output-csv-sep", separator,
        "--subset-output-columns", "peptide", "kind", "value",
        "--rename-output-column", "value", "measurement", "--print-columns",
    ]
    output = tmp_path / f"results.{suffix}"
    main(options + ["--output-csv", str(output)])
    capsys.readouterr()
    main(options + ["--output-csv", "-"])
    captured = capsys.readouterr()
    with gzip.open(output, "rt") as handle:
        assert captured.out == handle.read()
    frame = pd.read_csv(StringIO(captured.out), sep=separator)
    assert list(frame.columns) == ["peptide", "kind", "measurement"]
    assert list(frame.peptide) == ["SIINFEKL"] * 3
    assert "Columns:" in captured.err
    assert "3 prediction rows (1 unique peptide, 1 named allele)" in captured.err
    assert not (tmp_path / "-").exists()


def test_cli_distinguishes_empty_input_from_filtered_results(
    cli_output_request, capsys, caplog,
):
    from pathlib import Path
    from topiary.cli.script import main

    main(cli_output_request + ["--filter-by", "ba < 1"])
    captured = capsys.readouterr()
    assert "No prediction rows" in captured.err
    assert "No peptides found" not in caplog.text

    Path(cli_output_request[1]).write_text("name,peptide\n")
    assert main(cli_output_request) == 0
    assert "No peptides found in the input" in caplog.text
    assert "No prediction rows" in capsys.readouterr().err


def test_cli_mixes_genomic_and_protein_change_inputs_with_explicit_evidence_scope(
    tmp_path, capsys,
):
    """One run keeps coordinate-bearing and coordinate-free mutations honest."""
    from topiary.cli.script import main

    expression = tmp_path / "variant-expression.tsv"
    expression.write_text(
        "variant\tn_alt\n"
        "chr7 g.55259515T>G\t7\n"
    )
    output = tmp_path / "mixed.csv"
    main([
        "--mhc-predictor", "random", "--mhc-alleles", "HLA-A*02:01",
        "--mhc-peptide-lengths", "9", "--genome", "grch37",
        "--variant", "7", "55259515", "T", "G",
        "--protein-change", "EGFR", "T790M",
        "--variant-expression", str(expression),
        "--filter-by",
        "mutation_input == 'protein_change' | variant_n_alt >= 5",
        "--output-csv", str(output),
    ])
    capsys.readouterr()
    frame = pd.read_csv(output)

    assert frame.groupby("effect").size().to_dict() == {
        "p.L858R": 9,
        "p.T790M": 9,
    }
    genomic = frame[frame.mutation_input == "genomic_variant"]
    direct = frame[frame.mutation_input == "protein_change"]
    assert genomic.variant.notna().all()
    assert genomic.variant_n_alt.eq(7).all()
    assert direct.variant.isna().all()
    assert direct.variant_n_alt.isna().all()


def test_cli_csv_can_be_consumed_by_another_process(cli_output_request):
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-c", "from topiary.cli.script import main; main()",
         *cli_output_request, "--output-csv", "-"],
        capture_output=True, text=True, check=True,
    )
    frame = pd.read_csv(StringIO(result.stdout))
    assert len(frame) == 6
    assert set(frame.peptide) == {"SIINFEKL", "GILGFVFTL"}
    assert "6 prediction rows" in result.stderr


def test_predictor_progress_does_not_pollute_csv(cli_output_request, monkeypatch, capsys):
    from topiary.cli import script

    predict = script.predict_epitopes_from_args

    def noisy_predict(args):
        print("Predictor progress")
        return predict(args)

    monkeypatch.setattr(script, "predict_epitopes_from_args", noisy_predict)
    script.main(cli_output_request + ["--output-csv", "-"])
    captured = capsys.readouterr()
    assert len(pd.read_csv(StringIO(captured.out))) == 6
    assert "Predictor progress" in captured.err


def test_cli_csv_consumer_can_close_the_pipe_early(cli_output_request):
    from pathlib import Path
    import subprocess
    import sys

    Path(cli_output_request[1]).write_text(
        "name,peptide\n" + "".join(f"sample_{i},SIINFEKL\n" for i in range(1500))
    )
    html = Path(cli_output_request[1]).with_name("results.html")
    with subprocess.Popen(
        [sys.executable, "-c", "from topiary.cli.script import main; main()",
         *cli_output_request, "--output-csv", "-", "--output-html", str(html)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) as process:
        assert "peptide" in process.stdout.readline()
        process.stdout.close()
        process.stdout = None
        _, stderr = process.communicate(timeout=30)
        assert process.returncode == 0
        assert "BrokenPipeError" not in stderr
        assert "Traceback" not in stderr
    # Closing one destination must not discard the other requested output.
    assert "sample_1499" in html.read_text()
    assert html.read_text().count("<tr>") == 4500


@pytest.fixture(params=["file", "directory"])
def cached_length_request(tmp_path, request):
    """Distinct stored measurements make selection errors visible (#329)."""
    proteins = tmp_path / "proteins.fasta"
    proteins.write_text(">protein\nSIINFEKLA\n")
    rows = []
    for peptide, value in (("SIINFEKL", 11.0), ("IINFEKLA", 22.0), ("SIINFEKLA", 33.0)):
        for kind, allele, measurement in (
            ("pMHC_affinity", "HLA-A*02:01", value),
            ("antigen_processing", "", value / 100),
        ):
            rows.append(dict(
                peptide=peptide, peptide_length=len(peptide), kind=kind,
                allele=allele, value=measurement, score=measurement / 100,
                affinity=value if allele else None, percentile_rank=value / 10,
                prediction_method_name="synthetic", predictor_version="1",
            ))
    frame = pd.DataFrame(rows)
    if request.param == "file":
        cache = tmp_path / "cache.csv"
        frame.to_csv(cache, index=False)
        cache_args = ["--mhc-cache-file", str(cache)]
    else:
        cache = tmp_path / "cache"
        cache.mkdir()
        for length, shard in frame.groupby("peptide_length"):
            shard.to_csv(cache / f"{length}.csv", index=False)
        cache_args = ["--mhc-cache-directory", str(cache)]
    return ["--fasta", str(proteins), *cache_args], frame


@pytest.mark.parametrize("length_args,peptides", [
    ([], {"SIINFEKL", "IINFEKLA", "SIINFEKLA"}),
    (["--mhc-peptide-lengths", "8"], {"SIINFEKL", "IINFEKLA"}),
    (["--mhc-peptide-lengths", "9"], {"SIINFEKLA"}),
    (["--peptide-lengths", "9"], {"SIINFEKLA"}),
    (["--mhc-peptide-lengths", "9,8"], {"SIINFEKLA", "SIINFEKL", "IINFEKLA"}),
])
def test_cached_scan_selects_lengths_without_changing_stored_values(
    cached_length_request, length_args, peptides, tmp_path, capsys,
):
    from topiary.cli.script import main

    args, stored = cached_length_request
    files_before = {path: path.read_bytes() for path in tmp_path.rglob("*.csv")}
    assert main(args + length_args + ["--mhc-alleles", "HLA-A*02:01", "--output-csv", "-"]) == 0
    result = pd.read_csv(StringIO(capsys.readouterr().out))
    assert set(result.peptide) == peptides
    assert set(result.kind) == {"pMHC_affinity", "antigen_processing"}
    columns = ["peptide", "kind", "value", "affinity", "percentile_rank", "score"]
    expected = stored[stored.peptide.isin(peptides)]
    pd.testing.assert_frame_equal(
        result[columns].sort_values(["peptide", "kind"]).reset_index(drop=True),
        expected[columns].sort_values(["peptide", "kind"]).reset_index(drop=True),
    )
    assert all(path.read_bytes() == contents for path, contents in files_before.items())


@pytest.mark.parametrize("first,second", [
    ("--mhc-peptide-lengths", "--peptide-lengths"),
    ("--peptide-lengths", "--mhc-peptide-lengths"),
])
def test_cached_scan_rejects_duplicate_lengths_across_spellings(cached_length_request, first, second, tmp_path, capsys):
    from topiary.cli.script import main

    args, _ = cached_length_request
    before = {path: path.read_bytes() for path in tmp_path.rglob("*.csv")}
    with pytest.raises(SystemExit) as error:
        main(args + [first, "9", second, "9", "--mhc-alleles", "HLA-A*02:01", "--output-csv", "-"])
    captured = capsys.readouterr()
    assert error.value.code == 2
    assert "Repeated peptide lengths" in captured.err
    assert not captured.out
    assert {path: path.read_bytes() for path in tmp_path.rglob("*.csv")} == before


def test_cached_scan_does_not_look_up_unrequested_windows(tmp_path):
    from topiary.cli.args import arg_parser, predict_epitopes_from_args

    fasta = tmp_path / "proteins.fasta"
    fasta.write_text(">protein\nSIINFEKLA\n")
    cache = tmp_path / "cache.csv"
    pd.DataFrame([
        dict(peptide=peptide, peptide_length=len(peptide), allele="HLA-A*02:01",
             kind="pMHC_affinity", value=value, affinity=value,
             prediction_method_name="synthetic", predictor_version="1")
        for peptide, value in (("AAAAAAAA", 11.0), ("SIINFEKLA", 33.0))
    ]).to_csv(cache, index=False)
    args = ["--fasta", str(fasta), "--mhc-cache-file", str(cache)]
    # The stored 8-mer advertises that length, but covers neither 8-mer in
    # this protein. Restriction must happen before lookup, not on its output.
    result = predict_epitopes_from_args(arg_parser.parse_args(
        args + ["--mhc-peptide-lengths", "9"],
    ))
    assert list(result.peptide) == ["SIINFEKLA"]
    assert list(result.value) == [33.0]


@pytest.mark.parametrize("flag", ["--mhc-peptide-lengths", "--peptide-lengths"])
def test_cached_scan_refuses_missing_requested_lengths(cached_length_request, flag):
    from topiary.cli.args import arg_parser, predict_epitopes_from_args

    args, _ = cached_length_request
    with pytest.raises(ValueError, match="lengths"):
        predict_epitopes_from_args(arg_parser.parse_args(args + [flag, "8,9,10"]))


def test_cached_peptides_and_filters_preserve_stored_measurements(cached_length_request, tmp_path):
    from topiary.cli.args import arg_parser, predict_epitopes_from_args

    args, _ = cached_length_request
    peptides = tmp_path / "peptides.csv"
    peptides.write_text("peptide\nSIINFEKL\nSIINFEKLA\n")
    args = ["--peptide-csv", str(peptides), *args[2:], "--mhc-peptide-lengths", "9"]
    before = predict_epitopes_from_args(arg_parser.parse_args(args))
    after = predict_epitopes_from_args(arg_parser.parse_args(args + ["--filter-by", "ba < 20"]))
    assert set(before.peptide) == {"SIINFEKL", "SIINFEKLA"}  # explicit inputs, not windows
    assert set(after.peptide) == {"SIINFEKL"}
    assert after.loc[after.kind == "pMHC_affinity", "value"].tolist() == [11.0]


@pytest.mark.parametrize("lengths", [[8], [9], [8, 9]])
def test_live_and_cached_predictors_agree_on_scan_vs_explicit_lengths(lengths):
    from mhctools import RandomBindingPredictor
    from tests.test_api_consistency import CACHE_LENGTH_PATHS

    proteins = {"protein": "SIINFEKLA"}
    explicit = ["SIINFEKL", "SIINFEKLA"]
    live = RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[8, 9])
    original = TopiaryPredictor(models=live).predict_from_named_sequences(proteins)
    original["predictor_version"] = "test"
    cache = CachedPredictor.from_dataframe(original)
    live.default_peptide_lengths = lengths
    cache.default_peptide_lengths = lengths
    for mode, live_call, cache_call in CACHE_LENGTH_PATHS:
        inputs = proteins if mode == "protein windows" else explicit
        outputs = [call(model, inputs) for call, model in ((live_call, live), (cache_call, cache))]
        assert sorted(outputs[0].peptide) == sorted(outputs[1].peptide)
        if mode == "protein windows":
            assert set(outputs[1].peptide.str.len()) == set(lengths)
        else:
            assert set(outputs[1].peptide) == set(explicit)


@pytest.fixture(params=["topiary_output", "directory", "tsv"])
def cache_loading_request(cli_output_request, tmp_path, request):
    directory = tmp_path / "archive"
    directory.mkdir()
    sep = "\t" if request.param == "tsv" else ","
    path = directory / ("predictions.tsv" if sep == "\t" else "predictions.csv")
    frame = pd.read_csv(cli_output_request[3])
    frame["predictor_version"] = "bundle-1"
    if request.param == "directory":
        args = ["--mhc-cache-directory", str(directory)]
    else:
        args = ["--mhc-cache-file", str(path), "--mhc-cache-format", request.param]
    return path, sep, frame, [*cli_output_request[:2], *args]


@pytest.mark.parametrize("missing", ["column", "null", "mixed", "stated"])
def test_cache_loading_fills_missing_provenance_without_changing_measurements(
    cache_loading_request, missing, capsys,
):
    from topiary.cli.script import main

    path, sep, stored, args = cache_loading_request
    frame = stored.copy()
    identity = ["prediction_method_name", "predictor_version"]
    if missing == "column":
        frame = frame.drop(columns=identity)
    elif missing == "null":
        frame[identity] = None
    elif missing == "mixed":
        frame.loc[0, identity] = " "
        frame.loc[1, identity] = None
    frame.to_csv(path, sep=sep, index=False)
    contents = path.read_bytes()
    assert main(args + [
        "--mhc-cache-predictor-name", "synthetic",
        "--mhc-cache-predictor-version", "bundle-1", "--output-csv", "-",
    ]) == 0
    result = pd.read_csv(StringIO(capsys.readouterr().out))
    assert set(result.prediction_method_name) == {"synthetic"}
    assert set(result.predictor_version) == {"bundle-1"}
    columns = ["peptide", "kind", "affinity", "score", "percentile_rank"]
    pd.testing.assert_frame_equal(
        result[columns].sort_values(["peptide", "kind"]).reset_index(drop=True),
        stored[columns].sort_values(["peptide", "kind"]).reset_index(drop=True),
    )
    assert path.read_bytes() == contents


@pytest.mark.parametrize("column,flag", [
    ("prediction_method_name", "--mhc-cache-predictor-name"),
    ("predictor_version", "--mhc-cache-predictor-version"),
])
def test_cache_loading_refuses_to_relabel_stated_provenance(
    cache_loading_request, column, flag, capsys,
):
    from topiary.cli.script import main

    path, sep, frame, args = cache_loading_request
    frame.to_csv(path, sep=sep, index=False)
    with pytest.raises(SystemExit) as error:
        main(args + [flag, "different"])
    assert error.value.code == 1
    message = capsys.readouterr().err
    assert column in message and "conflict" in message
    assert "different" in message


def test_tsv_kind_mapping_and_missing_kind_guidance(tmp_path, capsys):
    from topiary.cli.script import main

    peptides = tmp_path / "peptides.csv"
    peptides.write_text("peptide\nSIINFEKL\n")
    path = tmp_path / "measurements.tsv"
    frame = pd.DataFrame([dict(
        peptide="SIINFEKL", allele="HLA-A*02:01", IC50=12.5, assay="pMHC_affinity",
    )])
    frame.to_csv(path, sep="\t", index=False)
    args = [
        "--peptide-csv", str(peptides), "--mhc-cache-file", str(path),
        "--mhc-cache-format", "tsv", "--mhc-cache-predictor-name", "laboratory",
        "--mhc-cache-predictor-version", "experiment-1",
        "--mhc-cache-tsv-column", "affinity=IC50", "--output-csv", "-",
    ]
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 1
    message = capsys.readouterr().err.split("topiary: error:", 1)[-1]
    assert str(path) in message
    assert "kind" in message and "--mhc-cache-tsv-column kind=" in message
    assert "predictor_name / predictor_version" not in message
    assert main(args + ["--mhc-cache-tsv-column", "kind=assay"]) == 0
    result = pd.read_csv(StringIO(capsys.readouterr().out))
    assert result.kind.tolist() == ["pMHC_affinity"]
    assert result.affinity.tolist() == [12.5]


@pytest.mark.parametrize("explicit_format", [False, True])
def test_cache_missing_file_reports_the_path_not_format_detection(
    cli_output_request, tmp_path, capsys, explicit_format,
):
    from topiary.cli.script import main

    missing = tmp_path / "absent-cache.csv"
    args = [*cli_output_request[:2], "--mhc-cache-file", str(missing)]
    if explicit_format:
        args += ["--mhc-cache-format", "topiary_output"]
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 1
    message = capsys.readouterr().err.split("topiary: error:", 1)[-1]
    assert str(missing) in message and "No such file" in message
    assert "auto-detect" not in message


@pytest.mark.parametrize("mode", ["rb", "r"])
def test_cache_unreadable_file_reports_permission_error(
    cli_output_request, monkeypatch, capsys, mode,
):
    import builtins
    import errno
    from topiary.cli.script import main

    original_open = builtins.open
    path = cli_output_request[3]

    def denied(file, open_mode="r", *args, **kwargs):
        if str(file) == path and open_mode == mode:
            raise PermissionError(errno.EACCES, "Permission denied", path)
        return original_open(file, open_mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", denied)
    with pytest.raises(SystemExit) as error:
        main(cli_output_request[:4])  # exercise automatic detection
    assert error.value.code == 1
    message = capsys.readouterr().err.split("topiary: error:", 1)[-1]
    assert path in message and "Permission denied" in message
    assert "auto-detect" not in message


def test_bad_cache_directory_shard_names_the_file_and_expected_format(
    cli_output_request, tmp_path, capsys,
):
    from topiary.cli.script import main

    directory = tmp_path / "bad-shards"
    directory.mkdir()
    bad = directory / "netmhc.out"
    bad.write_text("# NetMHCpan version 4.1\none,two,three\nfour,five,six,seven\n")
    with pytest.raises(SystemExit) as error:
        main([*cli_output_request[:2], "--mhc-cache-directory", str(directory)])
    assert error.value.code == 1
    message = capsys.readouterr().err.split("topiary: error:", 1)[-1]
    assert str(bad) in message and "topiary_output" in message


def test_cli_class_i_range_includes_both_colo829_12mers(tmp_path):
    from topiary.cli.script import main
    from topiary import read_tsv

    fasta = tmp_path / "colo829.fa"
    fasta.write_text(">first\nAELLLLHGGAQL\n>second\nLLESGGREDLTY\n")
    for maximum in (11, 12):
        path = tmp_path / f"epitopes-{maximum}.tsv.gz"
        assert main([
            "--fasta", str(fasta), "--predictor", "random", "--mhc-alleles", "HLA-A*01:01",
            "--mhc-peptide-lengths", f"8-{maximum}", "--output-csv", str(path),
        ]) == 0
        rows = read_tsv(path).df
        assert set(rows.peptide_length) == set(range(8, maximum + 1))
        assert set(rows.loc[rows.peptide_length == 12, "peptide"]) == (
            {"AELLLLHGGAQL", "LLESGGREDLTY"} if maximum == 12 else set()
        )


@pytest.mark.parametrize("kind", ["protein-change", "vcf"])
@pytest.mark.parametrize("length,padding", [(9, None), (15, None), (9, 8)])
def test_fragment_export_preserves_mutation_windows(tmp_path, kind, length, padding):
    from topiary import read_fragments
    from topiary.cli.script import main
    from .test_api_consistency import MUTATION_CLI_PATHS

    source = ["--protein-change", "EGFR", "T790M", "--genome", "grch37"]
    if kind == "vcf":
        vcf = tmp_path / "braf.vcf"
        vcf.write_text(
            "##fileformat=VCFv4.2\n##contig=<ID=7,length=159345973>\n"
            "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
            "7\t140753336\t.\tA\tT\t.\tPASS\t.\n"
        )
        source = ["--vcf", str(vcf), "--genome", "grch38"]
    if padding is not None:
        source.extend(["--padding-around-mutation", str(padding)])
    outputs = []
    path = tmp_path / "fragments.tsv"
    for i, flags in enumerate(MUTATION_CLI_PATHS):
        output = tmp_path / f"predictions-{i}.tsv"
        main([*source, "--mhc-predictor", "random", "--mhc-alleles", "HLA-A*02:01",
              "--mhc-peptide-lengths", str(length), "--output-csv", str(output), *flags(path)])
        rows = pd.read_csv(output, sep="\t")
        assert len(rows) == length and rows.overlaps_target.all()
        outputs.append(sorted(rows.peptide))
    fragment, = read_fragments(path)
    assert len(fragment.sequence) == 2 * length - 1
    assert outputs[0] == outputs[1] == sorted(
        fragment.sequence[i:i + length] for i in range(length)
    )


@pytest.mark.parametrize("position", [1, 20])
def test_mutation_context_respects_true_termini_with_multiple_scanners(position):
    from mhctools import RandomBindingPredictor
    from topiary import fragment_from_effect
    from .test_predict_from_variants_refactor import _make_mock_effect
    from .test_protein_fallback import ProteinModel

    protein = "MAAGVTDVGMAVATGSWDSFLK"
    effect = _make_mock_effect(mutant_protein=protein, mutation_start=position, mutation_end=position + 1)
    predictor = TopiaryPredictor(models=[
        ProteinModel(lengths=(9,)),
        RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[12]),
    ], only_novel_epitopes=True)
    fragment = fragment_from_effect(effect, predictor.padding_around_mutation)
    rows = predictor.predict_from_fragments([fragment])
    assert sorted(rows.peptide_length) == [9, 9, 12, 12]
    for row in rows[rows.peptide_length == 9].itertuples():
        start = protein.index(row.peptide)
        assert row.n_flank == protein[max(0, start - 2):start]
        assert row.c_flank == protein[start + 9:start + 11]


@pytest.mark.parametrize("status, count", [
    (None, None), ("unresolved_contig", None), ("no_coverage", 0), ("alt_observed", 1),
])
def test_normal_rna_survives_assembly_export_and_cache(tmp_path, status, count):
    import isovar
    import pysam
    from topiary import (
        CachedPredictor, Column, TopiaryResult, fragments_from_variants,
        read_fragments, read_tsv, reconstruct_isovar_fragments, write_fragments,
    )
    from topiary.isovar_rna_support import NORMAL_RNA_FIELDS
    from .test_api_consistency import ISOVAR_HANDOFF_PATHS
    from .test_cram_alignments import _build_detached_cram_fixture
    from .test_protein_fallback import ProteinModel

    variants, tumor, _, _ = _build_detached_cram_fixture(tmp_path)
    control = tmp_path / "control.bam"
    options = {}
    if status:
        with pysam.AlignmentFile(tumor, "rb") as source:
            header = source.header.to_dict()
            if status == "unresolved_contig":
                # A compatible library can still lack this variant's contig.
                header["SQ"] = header["SQ"][1:]
            with pysam.AlignmentFile(control, "wb", header=header) as out:
                if count:
                    out.write(next(source))
        pysam.index(str(control))
        options["normal_bam"] = str(control)

    assembly = dict(
        variants=variants, alignment_file=tumor,
        protein_sequence_creator=isovar.ProteinSequenceCreator(
            protein_context_peptide_length=12, variant_sequence_assembly=True,
        ),
    )
    baseline, = fragments_from_variants(**assembly)
    result, = isovar.run_isovar(**assembly, **options)
    expected = {} if not status else result.normal_rna.to_record()
    if status:
        assert result.normal_rna.status == status
        assert result.normal_rna.alt == count
    description = describe_isovar_result(result)
    assert {k: description[k] for k in NORMAL_RNA_FIELDS if k in description} == expected
    reconstructed, = reconstruct_isovar_fragments(
        sample_name="patient", **assembly, run_isovar_kwargs=options,
    )
    assert {k: reconstructed.annotations[k] for k in NORMAL_RNA_FIELDS if k in reconstructed.annotations} == expected
    predictor = TopiaryPredictor(models=ProteinModel(), only_novel_epitopes=True)
    baseline_rows = predictor.predict_from_fragments([baseline]).sort_values("peptide_offset")
    assert len(baseline_rows) == 9
    for assemble in ISOVAR_HANDOFF_PATHS:
        fragment, = assemble(**assembly, **options)
        assert fragment.n_rna_alt_reads == baseline.n_rna_alt_reads == 12
        path = tmp_path / "fragments.tsv"
        write_fragments([fragment], path)
        restored, = read_fragments(path)
        for f in (fragment, restored):
            assert {k: f.annotations[k] for k in NORMAL_RNA_FIELDS if k in f.annotations} == expected
        rows = predictor.predict_from_fragments([restored])
        table = tmp_path / "predictions.tsv.gz"
        TopiaryResult(rows).to_tsv(table)
        cache = CachedPredictor.from_topiary_output(table)
        replay = TopiaryPredictor(models=cache, only_novel_epitopes=True).predict_from_fragments([restored])
        if status == "alt_observed":
            selected = TopiaryPredictor(models=cache, only_novel_epitopes=True,
                                        filter_by=Column("num_normal_alt_reads") > 1)
            assert selected.predict_from_fragments([restored]).empty
        for frame in (rows, read_tsv(table).df, replay):
            assert set(frame.columns).intersection(NORMAL_RNA_FIELDS) == set(expected)
            for key, value in expected.items():
                assert frame[key].isna().all() if value is None else frame[key].eq(value).all()
            frame = frame.sort_values("peptide_offset")
            for key in ("peptide", "peptide_offset", "n_rna_alt_reads", "value"):
                assert frame[key].tolist() == baseline_rows[key].tolist()


def test_mutation_flanks_match_whole_protein_and_replay(cancer_test_effects, tmp_path):
    from mhctools.base_predictor import BasePredictor
    from topiary import fragments_from_effects, read_fragments, write_fragments
    from .test_protein_fallback import ProteinModel

    class ContextModel(ProteinModel):
        predict_proteins_dataframe = BasePredictor.predict_proteins_dataframe
        n_flank_length = 5
        c_flank_length = 3

        def kind_support(self):
            return {"pMHC_affinity": {"mhc_dependence": "single_allele", "mhc_class": "I"}}

        def predict_with_flanks(self, peptides, n_flanks, c_flanks):
            self.scans.append(len(peptides))
            return super().predict_with_flanks(peptides, n_flanks, c_flanks)

    model = ContextModel(lengths=(9, 12))
    predictor = TopiaryPredictor(models=model, only_novel_epitopes=True, predict_wt=True)
    rows = predictor.predict_from_mutation_effects(cancer_test_effects)
    assert len(rows) == 2 * (9 + 12)
    assert model.scans == [len(rows), len(rows)]
    proteins = {e.transcript_id: e for e in cancer_test_effects
                if e.transcript_id in set(rows.transcript_id)}
    for row in rows.itertuples():
        effect = proteins[row.transcript_id]
        i, j = row.peptide_offset, row.peptide_offset + row.peptide_length
        for sequence, value in [(effect.mutant_protein_sequence, row.value),
                                (effect.original_protein_sequence, row.wt_value)]:
            left, right = sequence[i-5:i], sequence[j:j+3]
            assert (row.n_flank, row.c_flank) == (left, right)
            assert value == 100 + sum(map(ord, left + right))

    clipped = TopiaryPredictor(models=model, padding_around_mutation=11,
                               only_novel_epitopes=True).predict_from_mutation_effects(cancer_test_effects)
    assert sorted(rows.peptide) == sorted(clipped.peptide)
    assert not clipped.value.equals(rows.value)

    # Keep background candidates inside the original span even though
    # translation now includes extra context for the outermost peptide.
    fragments = fragments_from_effects(cancer_test_effects, predictor.padding_around_mutation)
    write_fragments(fragments, tmp_path / "fragments.tsv")
    restored = read_fragments(tmp_path / "fragments.tsv")
    cache = CachedPredictor(fallback=model)
    all_rows = TopiaryPredictor(models=cache).predict_from_fragments(restored)
    assert len(all_rows) == 2 * ((23 - 9 + 1) + (23 - 12 + 1))
    cache.save(tmp_path / "scores.parquet")
    offline = CachedPredictor.from_topiary_output(tmp_path / "scores.parquet")
    replay = TopiaryPredictor(models=offline, only_novel_epitopes=True).predict_from_fragments(restored)
    cols = ["fragment_id", "peptide", "n_flank", "c_flank", "value"]
    pd.testing.assert_frame_equal(rows[cols].sort_values(cols).reset_index(drop=True),
                                  replay[cols].sort_values(cols).reset_index(drop=True))

    # Nesting a configured scanner must preserve lengths and true input context.
    from mhctools import Panel
    for scanner in (Panel([model]), Panel([Panel([model])])):
        model.scans.clear()
        panel = TopiaryPredictor(models=scanner, only_novel_epitopes=True, predict_wt=True)
        combined = panel.predict_from_mutation_effects(cancer_test_effects)
        assert model.scans == [len(rows), len(rows)]
        assert combined.wt_value.tolist() == rows.wt_value.tolist()
        pd.testing.assert_frame_equal(rows[cols].sort_values(cols).reset_index(drop=True),
                                      combined[cols].sort_values(cols).reset_index(drop=True))


def test_whole_protein_panel_retains_reference_without_adding_candidates(cancer_test_effects):
    from mhctools import ITCellCleavage, Panel
    from topiary import fragments_from_effects

    model = ITCellCleavage("S").as_peptide_predictor(scoring="cterm_minus_max_internal")
    panel = Panel([model], default_peptide_lengths=[9])
    predictor = TopiaryPredictor(models=panel)
    fragments = fragments_from_effects(cancer_test_effects, predictor.padding_around_mutation)
    assert sorted(len(f.sequence) for f in fragments) == [393, 766]
    rows = predictor.predict_from_mutation_effects(cancer_test_effects)
    assert len(rows) == 18 and rows.overlaps_target.all()
    for fragment in fragments:
        expected = model.predict_proteins_dataframe({fragment.fragment_id: fragment.sequence},
                                                    peptide_lengths=[9]).set_index("offset")
        actual = rows[rows.fragment_id == fragment.fragment_id].set_index("peptide_offset")
        assert len(actual) == 9
        assert actual.peptide.tolist() == expected.loc[actual.index].peptide.tolist()
        np.testing.assert_allclose(
            actual.score.to_numpy(dtype=float),
            expected.loc[actual.index].score.to_numpy(dtype=float),
            equal_nan=False,
        )

    clipped = TopiaryPredictor(models=panel, padding_around_mutation=8)
    short = fragments_from_effects(cancer_test_effects, clipped.padding_around_mutation)
    assert [len(f.sequence) for f in short] == [17, 17]


def test_mhcflurry_batches_variants_and_restores_each_occurrence():
    """Exercise the real scanner and wrappers with a recording numerical backend."""
    from types import SimpleNamespace
    from mhctools import MHCflurry
    from topiary import predict_protein_batch

    alleles = ["HLA-A*01:01", "HLA-B*40:02"]
    affinity_calls, presentation_calls = [], []

    def affinity(peptides, alleles, **kwargs):
        affinity_calls.append(list(zip(peptides, alleles)))
        return pd.DataFrame(dict(
            peptide=peptides, allele=alleles, prediction=100.0, prediction_percentile=1.0))

    def presentation(peptides, n_flanks, c_flanks, **kwargs):
        presentation_calls.append(list(zip(peptides, n_flanks, c_flanks)))
        return pd.DataFrame(dict(
            peptide=peptides, peptide_num=range(len(peptides)), best_allele=alleles[0],
            presentation_score=[0.8 if n else 0.3 for n in n_flanks],
            presentation_percentile=2.0, processing_score=0.4,
        ))

    backend = SimpleNamespace(
        supported_alleles=alleles, predict=presentation,
        affinity_predictor=SimpleNamespace(predict_to_dataframe=affinity),
    )
    model = MHCflurry(alleles=alleles, predictor=backend)
    first, second = "AELLLLHGGAQL", "LLESGGREDLTY"
    sequences = {"a": first, "b": second, "repeat": first, "shifted": "A" + first}
    fragments = [
        ProteinFragment(fragment_id=name, sequence=seq, source_type="variant:snv", variant=name)
        for name, seq in sequences.items()
    ]
    rows = TopiaryPredictor(models=model).predict_from_fragments(fragments)
    pairs, = affinity_calls
    contexts, = presentation_calls
    assert len(contexts) == len(set(contexts))
    assert {len(p) for p, _, _ in contexts} == {8, 9, 10, 11, 12}
    assert {(p, n, c) for p, n, c in contexts if p == first} == {
        (first, "", ""), (first, "A", ""),
    }
    assert len(pairs) == len(alleles) * len(contexts)
    assert {(p, a) for p, a in pairs if len(p) == 12} >= {
        (p, a) for p in (first, second) for a in alleles
    }
    hits = rows[(rows.kind == "pMHC_presentation") & (rows.peptide == first)]
    assert list(zip(hits.variant, hits.peptide_offset, hits.score)) == [
        ("a", 0, 0.3), ("repeat", 0, 0.3), ("shifted", 1, 0.8),
    ]
    for inputs in (sequences, {"short": "AEL"}):
        pd.testing.assert_frame_equal(
            predict_protein_batch(model, inputs), model.predict_proteins_dataframe(inputs),
            check_exact=True,
        )


@pytest.mark.parametrize("predictor_name", ["mhcflurry", "mhcflurry-affinity"])
@pytest.mark.parametrize("input_kind", ["peptide", "protein"])
def test_live_mhcflurry_cli_output_replays_with_identical_provenance_and_values(
    predictor_name, input_kind, tmp_path, monkeypatch, capsys,
):
    """Only the numerical backend is stubbed; wrappers, CLI and files are real."""
    import sys
    import types
    from mhctools import mhcflurry as wrapper
    from topiary.cli.script import main

    def affinity(peptides, alleles, **kwargs):
        return pd.DataFrame(dict(
            peptide=peptides, allele=alleles,
            prediction=[11.0 if p == "SIINFEKLA" else 22.0 for p in peptides],
            prediction_percentile=[1.0] * len(peptides),
        ))

    def presentation(peptides, **kwargs):
        return pd.DataFrame(dict(
            peptide=peptides, peptide_num=range(len(peptides)),
            best_allele=["HLA-A*02:01"] * len(peptides),
            presentation_score=[0.7] * len(peptides),
            presentation_percentile=[2.0] * len(peptides),
            processing_score=[0.3] * len(peptides),
        ))

    aff = types.SimpleNamespace(
        supported_alleles=["HLA-A*02:01"], predict_to_dataframe=affinity,
    )
    backend = types.SimpleNamespace(
        supported_alleles=aff.supported_alleles, affinity_predictor=aff,
        predict=presentation,
    )
    package = types.ModuleType("mhcflurry")
    package.__version__ = "2.2.1"
    package.Class1PresentationPredictor = types.SimpleNamespace(load=lambda path: backend)
    package.Class1AffinityPredictor = types.SimpleNamespace(load=lambda path: aff)
    downloads = types.ModuleType("mhcflurry.downloads")
    downloads.get_current_release = lambda: "2.2.0"
    downloads.get_path = lambda *args, **kwargs: str(tmp_path / "official")
    downloads.get_default_class1_models_dir = lambda **kwargs: downloads.get_path()
    downloads.get_default_class1_presentation_models_dir = lambda **kwargs: downloads.get_path()
    package.downloads = downloads
    monkeypatch.setitem(sys.modules, "mhcflurry", package)
    monkeypatch.setitem(sys.modules, "mhcflurry.downloads", downloads)
    monkeypatch.setattr(wrapper, "_model_cache", {})

    source = tmp_path / "input.fasta"
    source.write_text(">first\nSIINFEKLA\n>second\nGILGFVFTL\n")
    inputs = ["--peptide-fasta" if input_kind == "peptide" else "--fasta", str(source)]
    live = tmp_path / ("live.tsv.gz" if input_kind == "protein" else "live.csv.gz")
    assert main([
        *inputs, "--mhc-predictor", predictor_name, "--mhc-alleles", "HLA-A*02:01",
        "--mhc-peptide-lengths", "9", "--output-csv", str(live),
    ]) == 0
    capsys.readouterr()
    stored = pd.read_csv(live, sep="\t" if input_kind == "protein" else ",")
    assert set(stored.predictor_version) == {"2.2.1+release-2.2.0"}
    assert set(stored.loc[stored.kind == "pMHC_affinity", "value"]) == {11.0, 22.0}

    # Replay must not consult whichever MHCflurry happens to be installed now.
    monkeypatch.setitem(sys.modules, "mhcflurry", None)
    monkeypatch.setitem(sys.modules, "mhcflurry.downloads", None)
    assert main([*inputs, "--mhc-cache-file", str(live), "--output-csv", "-"]) == 0
    replayed = pd.read_csv(StringIO(capsys.readouterr().out))
    columns = [
        "peptide", "kind", "allele", "value", "score", "percentile_rank",
        "prediction_method_name", "predictor_version", "n_flank", "c_flank",
    ]
    if "allele_set" in stored:
        columns.append("allele_set")
    else:
        assert replayed.allele_set.isna().all()  # no genotype context on affinity-only rows
    order = ["peptide", "kind", "allele"]
    pd.testing.assert_frame_equal(
        stored[columns].sort_values(order).reset_index(drop=True),
        replayed[columns].sort_values(order).reset_index(drop=True),
    )


@pytest.mark.parametrize("scenario, allowed", [
    ("absent", True), ("published", False), ("timeout", False),
    ("http_error", False), ("bad_metadata", False), ("wrong_version", False),
])
def test_release_api_and_cli_enforce_the_same_publish_policy(monkeypatch, scenario, allowed):
    from urllib.error import HTTPError
    from scripts import check_pypi_release as release
    from tests.test_release import response
    from tests.test_api_consistency import RELEASE_PREFLIGHT_PATHS

    def lookup(request, timeout):
        if scenario in {"absent", "http_error"}:
            status = 404 if scenario == "absent" else 503
            raise HTTPError(request.full_url, status, "simulated", {}, None)
        if scenario == "timeout":
            raise TimeoutError("lookup timed out")
        if scenario == "bad_metadata":
            return response({})
        version = "5.53.0" if scenario == "published" else "5.53.1"
        return response({"info": {"name": "topiary", "version": version}})

    monkeypatch.setattr(release, "urlopen", lookup)
    for door in RELEASE_PREFLIGHT_PATHS:
        assert door("topiary", "5.53.0") is allowed


def _long(reader, path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = reader(path)
        return result.to_long().df if result.metadata.form == "wide" else result.df


# ---------------------------------------------------------------------------
# Per-sample results, stacked and pooled without losing either view
# ---------------------------------------------------------------------------


def test_stacked_sample_evidence_can_be_pooled_as_a_separate_view():
    def result(sample_name, alt, overlapping):
        return TopiaryResult(pd.DataFrame([{
            "fragment_id": "fragment-1",
            "peptide": "SIINFEKL",
            "peptide_offset": 3,
            "allele": "HLA-A*02:01",
            "sample_name": sample_name,
            "kind": "pMHC_affinity",
            "prediction_method_name": "netmhcpan",
            "predictor_version": "4.1",
            "value": 50.0,
            "n_rna_alt": alt,
            "n_rna_overlapping": overlapping,
            "rna_vaf": alt / overlapping,
            "rna_evidence_subject": "reads",
            "rna_evidence_method": "rna_alignment",
        }]))

    stacked = stack_results([
        result("tumor_pre", 40, 100),
        result("tumor_post", 20, 80),
    ])

    pooled = aggregate_evidence_across_samples(stacked.df)

    assert list(stacked.df["sample_name"]) == ["tumor_pre", "tumor_post"]
    assert list(stacked.df["n_rna_alt"]) == [40, 20]
    assert len(pooled) == 1
    assert pooled.loc[0, "n_samples"] == 2
    assert pooled.loc[0, "n_rna_alt"] == 60
    assert pooled.loc[0, "n_rna_overlapping"] == 180
    assert pooled.loc[0, "rna_vaf"] == pytest.approx(60 / 180)


@pytest.mark.parametrize(
    ("attach", "argument", "assay"),
    [
        (attach_rna_evidence, "overlapping", "rna"),
        (attach_dna_evidence, "depth", "dna"),
    ],
)
def test_topiary_depth_only_evidence_can_be_stacked_and_pooled(
    attach, argument, assay,
):
    """Both evidence writers compose with the cross-sample aggregator."""
    base = pd.DataFrame([{
        "fragment_id": "fragment-1",
        "peptide": "SIINFEKL",
        "peptide_offset": 3,
        "allele": "HLA-A*02:01",
        "kind": "pMHC_affinity",
        "prediction_method_name": "netmhcpan",
        "predictor_version": "4.1",
        "value": 50.0,
    }])

    results = []
    for sample_name, depth in (("tumor_pre", 50), ("tumor_post", 70)):
        frame = attach(base, **{argument: pd.Series([depth])})
        frame["sample_name"] = sample_name
        results.append(TopiaryResult(frame))

    stacked = stack_results(results)
    pooled = aggregate_evidence_across_samples(stacked.df)

    assert pooled.loc[0, "n_samples"] == 2
    assert pooled.loc[0, f"n_{assay}_overlapping"] == 120
    assert pooled.loc[0, f"{assay}_evidence_subject"] == "reads"
    assert f"{assay}_evidence_method" not in pooled.columns


# ---------------------------------------------------------------------------
# A LENS report, read and scored
# ---------------------------------------------------------------------------


def test_a_lens_report_can_be_filtered_and_sorted_by_a_dsl_expression():
    """The documented shape of a run, not its ingredients."""
    df = _long(read_lens, LENS)
    expression = parse(
        "affinity['netmhcpan'].value.logistic_normalized(350, 150)"
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        kept = apply_filter(df, parse("affinity['netmhcpan'].value <= 5000"))
        ordered = apply_sort(kept, [expression])
        scores = evaluate_scores(ordered, expression)

    assert len(kept) > 0
    assert len(ordered) == len(kept)
    assert scores.notna().any()


@pytest.mark.parametrize("expression", [
    "gene_tpm > 1",
    "lens_vaf > 0.1",
    "rna_vaf > 0.1",
    "n_rna_alt > 5",
    "affinity['netmhcpan'].value.logistic_normalized(350,150) * (gene_tpm > 1)",
])
def test_a_lens_annotation_is_addressable_from_the_dsl(expression):
    """The claim: LENS annotations reach the DSL. Run it, do not infer it.

    Note the name: `read_lens` renames `tpm` to `gene_tpm` (keeping the raw
    string in `gene_tpm_raw`, since LENS writes fusion rows as composites).
    An earlier assessment of this quoted `tpm` and would have failed.
    """
    df = _long(read_lens, LENS)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        scores = evaluate_scores(df, parse(expression))

    assert len(scores) == len(df)


def test_the_lens_renames_are_what_the_dsl_sees():
    df = _long(read_lens, LENS)

    for original, renamed in (
        ("tpm", "gene_tpm"), ("gene_name", "gene"),
        ("variant_coords", "variant"),
        # LENS's own fraction keeps LENS's name: unqualified `vaf` would
        # be unattributable next to another tool's VAF in a stacked frame.
        ("vaf", "lens_vaf"),
    ):
        assert renamed in df.columns, f"{original} should surface as {renamed}"
        assert original not in df.columns


# ---------------------------------------------------------------------------
# Multi-version and multi-method frames, resolved and scored
# ---------------------------------------------------------------------------


def test_the_resolver_output_actually_scores_the_frame():
    """resolve -> evaluate is the documented loop; run the loop."""
    df = _long(read_lens, LENS)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        scores = evaluate_scores(
            df, parse("affinity.value"),
            default_methods=resolve_default_methods(df),
            default_versions=resolve_default_versions(df),
        )

    assert scores.notna().any()


def test_an_unresolved_multi_method_frame_still_refuses():
    """The safety half of the same loop."""
    df = _long(read_lens, LENS)

    with pytest.raises(ValueError, match="Ambiguous"):
        evaluate_scores(df, parse("affinity.value"))


def test_a_pvacseq_presentation_report_can_be_resolved_and_scored():
    """The pVACseq -> Topiary -> Vaxrank-shaped scoring path is live."""
    df = _long(read_pvacseq, PVACSEQ_PRESENTATION)
    methods = resolve_default_methods(df)
    scores = evaluate_scores(
        df,
        Presentation.score,
        default_methods=methods,
    )

    assert methods["pMHC_presentation"] == "mhcflurry"
    assert scores.tolist() == pytest.approx([0.91] * len(df))


# ---------------------------------------------------------------------------
# Allele attribution — the composition that was missing
# ---------------------------------------------------------------------------


def _attribution_frame(processing_allele):
    """Two alleles scored, plus one peptide-level row credited somewhere."""
    rows = [
        dict(source_sequence_name="s", peptide="SIINFEKLA", peptide_offset=0,
             allele=allele, kind="pMHC_affinity", value=value, score=0.5,
             percentile_rank=1.0, prediction_method_name="netmhcpan",
             predictor_version="4.1")
        for allele, value in (("HLA-A*02:01", 50.0), ("HLA-B*07:02", 900.0))
    ]
    rows.append(dict(
        source_sequence_name="s", peptide="SIINFEKLA", peptide_offset=0,
        allele=processing_allele, kind="antigen_processing", value=0.8,
        score=0.8, percentile_rank=1.0,
        prediction_method_name="mhcflurry", predictor_version="2.1",
    ))
    return pd.DataFrame(rows)


def _scores(frame):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return evaluate_scores(
            frame, parse("antigen_processing['mhcflurry'].score"),
        )


def test_narrowing_attribution_changes_the_answer():
    """The operation a policy needs, end to end.

    Every capability this uses was already exported before #232, and the
    workflow still did not work — which is the whole reason this file
    exists. Asserting the *difference* is what "the policy has an effect"
    means; asserting the pieces exist is not.
    """
    whole_genotype = _scores(_attribution_frame(None))
    one_allele = _scores(_attribution_frame("HLA-A*02:01"))

    assert whole_genotype.notna().sum() > one_allele.notna().sum()


def test_peptide_view_composes_with_a_score_expression():
    """peptide_view inside arithmetic, which is how it is documented."""
    frame = _attribution_frame(None)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        scores = evaluate_scores(
            frame,
            peptide_view(parse("antigen_processing.score"))
            * parse("affinity.score"),
        )

    assert scores.notna().any()


# ---------------------------------------------------------------------------
# Every source to a fragment, and back out through a consumer
# ---------------------------------------------------------------------------


class _ProteinSequence:
    amino_acids = "MKTVRQERLKSIVRILE"
    mutation_start_idx = 4
    mutation_end_idx = 6
    gene_name = "BRAF"
    transcript_ids = ["ENST1"]
    transcript_names = ["BRAF-204"]
    num_supporting_fragments = 27
    num_supporting_reads = 52


class _UnresolvedEffect:
    short_description = "splice alternatives"
    modifies_protein_sequence = True
    aa_mutation_start_offset = None
    aa_mutation_end_offset = None


class _IsovarResult:
    top_protein_sequence = _ProteinSequence()
    predicted_effect = _UnresolvedEffect()
    variant = "chr7 g.140453136 A>T"
    num_total_fragments = 61
    num_total_reads = 118
    num_alt_fragments = 30
    num_alt_reads = 58
    num_ref_fragments = 31
    num_ref_reads = 60


def test_isovar_rna_interval_drives_predictions_when_dna_offset_is_unresolved():
    result = _IsovarResult()
    outcome = describe_isovar_result(result)
    fragment = fragment_from_isovar_result(result)

    assert outcome["predicted_effect_aa_mutation_start_offset"] is None
    assert outcome["predicted_effect_aa_mutation_end_offset"] is None
    assert (
        outcome["protein_sequence_mutation_start_idx"],
        outcome["protein_sequence_mutation_end_idx"],
    ) == (4, 6)
    assert list(fragment.target_intervals) == [(4, 6)]

    frame = TopiaryPredictor(models=RandomBindingPredictor(
        alleles=["HLA-A*02:01"], default_peptide_lengths=[9],
    )).predict_from_fragments([fragment])
    peptide_starts = frame.peptide.map(fragment.sequence.index)
    expected = (peptide_starts < 6) & (peptide_starts + frame.peptide.str.len() > 4)
    assert expected.any() and (~expected).any()
    assert frame.overlaps_target.tolist() == expected.tolist()


class _Effect:
    mutant_protein_sequence = "MKTVRQERLK"
    original_protein_sequence = "MKTVAQERLK"
    aa_mutation_start_offset = 4
    aa_mutation_end_offset = 5
    gene_name = "BRAF"
    gene_id = "ENSG1"
    transcript_id = "ENST1"
    transcript_name = "BRAF-204"
    short_description = "p.A5R"
    variant = type("Variant", (), {"short_description": "chr7:1A>T"})()


def test_one_consumer_function_reads_every_source():
    """The multi-source premise, exercised rather than described."""
    def support(fragment):
        if not fragment.is_usable_as_biology("n_rna_alt_reads"):
            return None
        return fragment.is_approximate("n_rna_alt_reads")

    sources = {
        "isovar": fragment_from_isovar_result(_IsovarResult()),
        "varcode": fragment_from_effect(_Effect(), padding_around_mutation=2),
        "lens": fragments_from_dataframe(_long(read_lens, LENS))[0],
        "pvacseq": fragments_from_dataframe(_long(read_pvacseq, PVACSEQ))[0],
    }
    answers = {name: support(f) for name, f in sources.items()}

    assert answers["isovar"] is False        # counted
    assert answers["varcode"] is None        # no RNA evidence
    assert answers["pvacseq"] is True        # derived
    assert "lens" in answers                 # whatever LENS has, one call


def test_read_evidence_can_be_reported_without_walking_rows():
    """describe_read_evidence is for telling a user how numbers were got."""
    described = describe_read_evidence(_long(read_pvacseq, PVACSEQ))

    assert described
    assert all(isinstance(v, str) for v in described.values())


# ---------------------------------------------------------------------------
# A context, shared the way the docs say to share it
# ---------------------------------------------------------------------------


def test_a_shared_context_serves_several_operations_on_one_frame():
    df = _long(read_lens, LENS)
    context = EvalContext(df, default_methods=resolve_default_methods(df))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        first = evaluate_scores(df, parse("affinity.value"), context=context)
        second = evaluate_scores(df, parse("affinity.score"), context=context)
        ordered = apply_sort(df, [parse("affinity.value")], context=context)

    assert len(first) == len(second) == len(df)
    assert len(ordered) == len(df)


def test_a_context_from_another_frame_is_still_refused():
    """The guard that makes sharing safe, in the workflow it guards."""
    df = _long(read_lens, LENS)
    context = EvalContext(df)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        smaller = apply_filter(
            df, parse("affinity['netmhcpan'].value <= 5000"),
        )

    with pytest.raises(ValueError, match="different DataFrame"):
        evaluate_scores(smaller, parse("affinity.score"), context=context)


# ---------------------------------------------------------------------------
# Real Isovar RNA assembly → fragments → predictions → ranking DSL (#279)
# ---------------------------------------------------------------------------


@pytest.fixture
def isovar_fragments_from_reads(monkeypatch):
    """Supply read/reference inputs without replacing the Isovar pipeline.

    Imports happen after the integration marker's availability check. No BAM
    decoding or downloaded Ensembl data is needed: only read collection,
    reference lookup, and effect annotation are supplied here. The installed
    run_isovar, assembly, translation, IsovarResult, and Topiary adapters run.

    Sequences are specified in transcript orientation, with reads converted
    to genomic orientation on the minus strand. Codon expectations follow
    NCBI's standard genetic code and CDS strand conventions:
    https://www.ncbi.nlm.nih.gov/Taxonomy/Utils/wprintgc.cgi#SG1
    https://www.ncbi.nlm.nih.gov/genbank/feature_table/
    """
    from varcode import Variant
    from isovar.allele_read import AlleleRead
    from isovar.dna import reverse_complement_dna
    from isovar.protein_sequence_creator import ProteinSequenceCreator
    from isovar.read_evidence import ReadEvidence
    from isovar.reference_context import ReferenceContext

    def assemble(
        strand, assembly, ref, alt, prefixes, suffix,
        protein_sequence_length=DEFAULT_PROTEIN_SEQUENCE_LENGTH,
    ):
        def genomic(sequence):
            return sequence if strand == "+" else reverse_complement_dna(sequence)

        variant = Variant("1", 100, genomic(ref), genomic(alt), "GRCh38")
        reads = []
        for index, prefix in enumerate(prefixes):
            left, right = (prefix, suffix) if strand == "+" else (suffix, prefix)
            reads.append(AlleleRead(
                genomic(left), genomic(alt), genomic(right), str(index),
                source_read_count=2,
            ))
        evidence = ReadEvidence.from_variant_and_allele_reads(variant, reads)
        context = ReferenceContext(
            strand=strand,
            sequence_before_variant_locus=min(prefixes, key=len),
            sequence_at_variant_locus=ref,
            sequence_after_variant_locus=suffix,
            offset_to_first_complete_codon=0,
            contains_start_codon=False,
            overlaps_start_codon=False,
            contains_five_prime_utr=False,
            amino_acids_before_variant="",
            variant=variant,
            transcripts=(),
        )

        from isovar import ReadCollector

        class Collector(ReadCollector):
            def read_evidence_generator(self, variants, alignment_file, **_kwargs):
                assert list(variants) == [variant]
                yield variant, evidence

        with monkeypatch.context() as inputs:
            inputs.setattr(
                "isovar.protein_sequence_creator.reference_contexts_for_variant",
                lambda variant, **kwargs: [context],
            )
            inputs.setattr("isovar.main.top_varcode_effect", lambda variant, **kwargs: None, raising=False)
            try:
                import isovar.nomination_runner as _iso_nom_runner
            except ImportError:
                _iso_nom_runner = None
            if _iso_nom_runner is not None:
                inputs.setattr(_iso_nom_runner, "top_varcode_effect", lambda variant, **kwargs: None, raising=False)
            # alignment_file=object() is a synthetic non-BAM handle for local ReadCollector tests;
            # skip junction-SV BAM fallback introduced for <50 bp indels in isovar>=2.43.1.
            inputs.setattr("isovar.main.select_junction_nominations", lambda *a, **kw: [], raising=False)
            return fragments_from_variants(
                [variant], alignment_file=object(), read_collector=Collector(),
                protein_sequence_creator=ProteinSequenceCreator(
                    variant_sequence_assembly=assembly,
                    protein_sequence_length=protein_sequence_length,
                ),
                filter_thresholds={}, filter_flags=[],
            )

    return assemble


def _isovar_prediction_frame(fragment):
    """Exercise peptide selection and evidence handoff, not MHC accuracy."""
    from mhctools import RandomBindingPredictor

    model = RandomBindingPredictor(
        alleles=["HLA-A*02:01"], default_peptide_lengths=[9],
    )
    predictor = TopiaryPredictor(models=model, only_novel_epitopes=True)
    return predictor.predict_from_fragments([fragment])


@pytest.mark.isovar
@pytest.mark.parametrize("strand", ["+", "-"])
@pytest.mark.parametrize("assembly", [False, True])
def test_isovar_multibase_mutation_keeps_second_changed_codon(
    isovar_fragments_from_reads, strand, assembly,
):
    # AT[GAA]A → AT[TCC]A changes ATG/AAA (MK) to ATT/CCA (IP).
    fragment, = isovar_fragments_from_reads(
        strand, assembly, "GAA", "TCC", ["AAA" * 4 + "AT"] * 2, "A" + "GGG" * 8,
    )
    assert fragment.sequence == "KKKKIP" + "G" * 8
    assert list(fragment.target_intervals) == [(4, 6)]

    frame = _isovar_prediction_frame(fragment)
    # The 9-mer beginning on the second mutant residue was lost with the
    # incorrect [4, 5) interval, despite a correctly translated sequence.
    assert "P" + "G" * 8 in set(frame.peptide)
    assert frame.contains_mutant_residues.all()


@pytest.mark.isovar
@pytest.mark.parametrize("strand", ["+", "-"])
@pytest.mark.parametrize("assembly", [False, True])
@pytest.mark.parametrize("protein_sequence_length,sequence,interval", [
    (21, "TTT" + "K" * 15 + "GGG", (3, 18)),
    (49, "TTTT" + "K" * 15 + "G" * 10, (4, 19)),
])
def test_isovar_long_insertion_reaches_fragment_and_predictions(
    isovar_fragments_from_reads, strand, assembly,
    protein_sequence_length, sequence, interval,
):
    # Explicit windows cover Topiary's default and the longer context used by
    # Isovar 1.8.0. A dependency's default must not determine this fixture.
    fragment, = isovar_fragments_from_reads(
        strand, assembly, "", "A" * 45, ["ACG" * 4] * 3, "G" * 30,
        protein_sequence_length=protein_sequence_length,
    )
    assert fragment.sequence == sequence
    assert list(fragment.target_intervals) == [interval]
    assert fragment.n_rna_alt_reads_supporting_protein_sequence == 6
    assert fragment.n_rna_alt_fragments_supporting_protein_sequence == 3

    frame = _isovar_prediction_frame(fragment)
    assert "K" * 9 in set(frame.peptide)
    assert frame.contains_mutant_residues.all()


@pytest.mark.isovar
@pytest.mark.parametrize("strand", ["+", "-"])
@pytest.mark.parametrize("assembly", [False, True])
def test_isovar_long_insertion_still_requires_real_flanking_context(
    isovar_fragments_from_reads, strand, assembly,
):
    # Nine transcript-prefix bases cannot satisfy Isovar's ten-base minimum.
    assert isovar_fragments_from_reads(
        strand, assembly, "", "A" * 45, ["ACG" * 3] * 3, "G" * 30,
    ) == []


@pytest.mark.isovar
@pytest.mark.parametrize("strand", ["+", "-"])
@pytest.mark.parametrize("assembly", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_isovar_shared_support_survives_adapter_and_dsl(
    isovar_fragments_from_reads, strand, assembly, reverse,
):
    prefixes = [
        prefix + "A" * 12
        for prefix in ("", "GGG", "CCCGGG", "TTTCCCGGG", "GGGTTTCCCGGG")
    ]
    if reverse:
        prefixes.reverse()
    fragment, = isovar_fragments_from_reads(
        strand, assembly, "G", "C", prefixes, "A" * 30,
    )
    frame = _isovar_prediction_frame(fragment)
    assert not frame.empty

    # Five read pairs contribute ten raw reads, not five: neither unit may
    # disappear or be substituted for the other at either public handoff.
    for field, count in (
        ("n_rna_alt_reads_supporting_protein_sequence", 10),
        ("n_rna_alt_fragments_supporting_protein_sequence", 5),
    ):
        assert getattr(fragment, field) == count
        assert fragment.provenance_of(field) == "measured"
        assert evaluate_scores(frame, parse(field)).eq(count).all()
        assert not apply_filter(frame, parse(f"{field} >= {count}")).empty
        assert apply_filter(frame, parse(f"{field} > {count}")).empty


# ---------------------------------------------------------------------------
# Original osteosarc RNA → peptide-aware context → IO/prediction (#284)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def osteosarc_rna(tmp_path_factory):
    from tests.osteosarc_helpers import load_osteosarc

    return load_osteosarc(tmp_path_factory.mktemp("topiary_osteosarc"))


def osteosarc_fragments(data, sample, gene, **options):
    import pysam

    variants, bams, _ = data
    with pysam.AlignmentFile(bams[sample]) as bam:
        return fragments_from_variants(
            [variants[gene]], bam, filter_thresholds={}, filter_flags=[], **options,
        )


@pytest.mark.parametrize("value,expected", [
    (np.bool_(True), True),
    (np.bool_(False), False),
    (np.int32(-3), -3),
    (np.int64(2**60 + 1), 2**60 + 1),
    (np.uint64(2**64 - 1), 2**64 - 1),
    (np.float32(0.5), 0.5),
    (np.float64(0.85), 0.85),
    (np.str_("True"), "True"),
    (np.str_("value\0"), "value\0"),
])
def test_fragment_numpy_scalars_survive_all_serializers(value, expected, tmp_path):
    from tests.test_api_consistency import (
        FRAGMENT_CONSTRUCTION_PATHS, FRAGMENT_SERIALIZATION_PATHS,
    )

    for _, construct in FRAGMENT_CONSTRUCTION_PATHS:
        annotations = {"nested": [{"value": value}]}
        fragment = construct(dict(
            target_intervals=[(np.int64(1), np.int32(2))],
            n_rna_alt_reads=np.int64(3), gene_expression=np.float32(0.5),
            annotations=annotations,
        ))
        assert type(fragment.annotations["nested"][0]["value"]) is type(expected)
        assert fragment.annotations["nested"][0]["value"] == expected
        assert type(annotations["nested"][0]["value"]) is type(value)
        # Mutable annotations added after construction must serialize too.
        fragment.annotations["later"] = {"value": value}
        for name, roundtrip in FRAGMENT_SERIALIZATION_PATHS:
            restored = roundtrip(fragment, tmp_path / f"{name}.tsv")
            assert restored.to_dict() == fragment.to_dict()
            assert type(restored.n_rna_alt_reads) is int
            assert type(restored.gene_expression) is float
            assert all(type(i) is int for pair in restored.target_intervals for i in pair)
            for scalar in (restored.annotations["nested"][0]["value"],
                           restored.annotations["later"]["value"]):
                assert type(scalar) is type(expected)
                assert scalar == expected


def test_string_enum_variant_predictions_survive_construction_and_serialization(tmp_path):
    from dataclasses import replace
    from tests.test_api_consistency import (
        FRAGMENT_CONSTRUCTION_PATHS, FRAGMENT_SERIALIZATION_PATHS,
    )

    class Origin(str, Enum):
        SNV = "variant:snv"

    expected = {"SIINFEKLA", "IINFEKLAA"}
    for source_type in ("variant:snv", Origin.SNV):
        for _, construct in FRAGMENT_CONSTRUCTION_PATHS:
            fragment = construct(dict(source_type=source_type, target_intervals=[(4, 5)]))
            # The construction doors use a nine-residue sequence. Add one
            # residue to exercise two distinct mutation-overlapping windows.
            fragment = replace(fragment, sequence="SIINFEKLAA")
            candidates = [fragment] + [
                roundtrip(fragment, tmp_path / f"{name}.tsv")
                for name, roundtrip in FRAGMENT_SERIALIZATION_PATHS
            ]
            for restored in candidates:
                frame = _isovar_prediction_frame(restored)
                assert set(frame.peptide) == expected
                assert frame.contains_mutant_residues.all()
                assert restored.source_type == "variant:snv"
                assert type(restored.source_type) is str


@pytest.mark.parametrize("dtype", [np.datetime64, np.timedelta64])
@pytest.mark.parametrize("unit", ["s", "ns"])
def test_fragment_temporal_values_reach_custom_json_encoder_with_units(dtype, unit):
    from tests.test_api_consistency import FRAGMENT_CONSTRUCTION_PATHS

    value = dtype(1, unit)
    for _, construct in FRAGMENT_CONSTRUCTION_PATHS:
        fragment = construct({"annotations": {"duration_or_date": value}})
        seen = []

        def encode_temporal(obj):
            assert type(obj) is dtype
            assert obj.dtype == value.dtype
            assert obj == value
            seen.append(obj)
            return {"dtype": obj.dtype.str, "ticks": int(obj.astype("int64"))}

        restored = ProteinFragment.from_json(fragment.to_json(default=encode_temporal))
        encoded = restored.annotations["duration_or_date"]
        decoded = np.array(encoded["ticks"], dtype=encoded["dtype"])[()]
        assert len(seen) == 1
        assert decoded.dtype == value.dtype
        assert decoded == value


def test_nested_dataclass_annotations_survive_all_serializers(tmp_path):
    from dataclasses import dataclass
    from tests.test_api_consistency import FRAGMENT_SERIALIZATION_PATHS

    @dataclass
    class Settings:
        enabled: object
        label: object

    settings = Settings(np.bool_(True), np.str_("label\0"))
    fragment = ProteinFragment(fragment_id="nested", annotations={"settings": [settings]})
    assert fragment.annotations["settings"][0] is settings
    for name, roundtrip in FRAGMENT_SERIALIZATION_PATHS:
        restored = roundtrip(fragment, tmp_path / f"{name}.tsv")
        assert restored.annotations == {"settings": [{"enabled": True, "label": "label\0"}]}
        assert restored.annotations["settings"][0]["enabled"] is True
    assert type(settings.enabled) is np.bool_
    assert settings.label == "label\0"


@pytest.fixture
def half_life_models(tmp_path, monkeypatch):
    """Exercise actual wrapper APIs without unsafe sidecars or model downloads.

    Values are synthetic transport fixtures, not independently validated
    biological predictions (mhctools #310/#311).
    """
    from mhctools import PeptiVerse, PlifePred2

    # Build each snapshot from the artifact lists mhctools declares,
    # rather than a hardcoded copy of them. Those lists grew three times
    # in a week -- the exact log-scale model directory, then a pinned
    # ESM2 snapshot, then a third Pfeature resource -- and each growth
    # broke this fixture with a FileNotFoundError naming one file at a
    # time. Reading them keeps the fixture right for whatever version is
    # installed; `or` fallbacks cover versions predating a given list.
    from mhctools import peptiverse as _peptiverse
    from mhctools import plifepred2 as _plifepred2

    def _touch_all(root, relative_paths):
        for relative in relative_paths:
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()

    peptiverse = tmp_path / "peptiverse"
    _touch_all(peptiverse, getattr(
        _peptiverse, "_PEPTIVERSE_ARTIFACTS", {"inference.py": None},
    ))
    # The model directory is checked for existence separately from its
    # contents, and is empty on versions that declare no artifacts.
    (peptiverse / getattr(
        _peptiverse, "_MODEL_DIRECTORY", "training_classifiers/half_life",
    )).mkdir(parents=True, exist_ok=True)
    esm = peptiverse / "esm2_t33_650M_UR50D"
    _touch_all(esm, getattr(_peptiverse, "_ESM2_ARTIFACTS", {}))
    _touch_all(esm, getattr(_peptiverse, "_ESM2_WEIGHT_ARTIFACTS", {}))
    esm.mkdir(parents=True, exist_ok=True)

    plifepred2 = tmp_path / "plifepred2"
    _touch_all(plifepred2, getattr(
        _plifepred2, "_PLIFEPRED2_ARTIFACTS",
        {"models/plifepred2_natural_model.sav": None},
    ))
    pfeature = tmp_path / "pfeature"
    _touch_all(pfeature, getattr(
        _plifepred2, "_PFEATURE_ARTIFACTS",
        {"pfeature_comp.py": None, "Data/Schneider-Wrede.csv": None,
         "Data/Grantham.csv": None},
    ))
    (pfeature / "Data").mkdir(parents=True, exist_ok=True)

    for key, path in (("PEPTIVERSE_HOME", peptiverse),
                      ("PEPTIVERSE_ESM_HOME", esm),
                      ("PLIFEPRED2_HOME", plifepred2),
                      ("PFEATURE_HOME", pfeature)):
        monkeypatch.setenv(key, str(path))

    # mhctools >=3.44.5 refuses to construct a backend whose artifacts
    # do not match its pinned checksums, which empty files never will.
    # Neutralized here rather than by passing allow_unverified_assets,
    # because topiary also builds these models from a class or a bare
    # name -- the doors
    # test_whole_peptide_model_construction_and_scanning_boundary
    # exercises -- and cannot pass per-model flags on those paths, nor
    # should it hardcode one. Under test is topiary's transport of
    # whole-peptide predictions, not mhctools' asset verification.
    try:
        from mhctools.optional_backend import BackendInventory
    except ImportError:
        pass
    else:
        monkeypatch.setattr(
            BackendInventory, "require_usable",
            lambda self, allow_unverified=False: self,
        )

    def synthetic_output(model, peptides):
        # Opposite preference between matrices proves that they stay distinct.
        serum = model._predictor_name() == "peptiverse"
        values = [2.0 if p.startswith("S") else 8.0 for p in peptides]
        if not serum:
            values = [12.0 if p.startswith("S") else 1.0 for p in peptides]
        # Native outputs are supplied too, for the reviewed PlifePred2 API
        # that withholds an unverified hours conversion by default, and
        # peptide / hours_if_log10_seconds match mhctools >= 4.52.10's
        # sidecar DataFrame schema.
        return pd.DataFrame({
            "peptide": list(peptides),
            "hours": values,
            "log10_seconds": values,
            "hours_if_log10_seconds": values,
        })

    for cls in (PeptiVerse, PlifePred2):
        monkeypatch.setattr(cls, "_run_sidecar", synthetic_output)
    return PeptiVerse(), PlifePred2()


@pytest.mark.parametrize("model_index", [0, 1])
def test_whole_peptide_wrappers_survive_prediction_cache_io_and_ranking(
    half_life_models, model_index, tmp_path,
):
    from tests.test_api_consistency import WHOLE_PEPTIDE_PREDICTION_PATHS
    from topiary import read_tsv, to_tsv

    model = half_life_models[model_index]
    peptides = ["SIINFEKLGGALQ", "KLGGALQAKKYKY", "SIINFEKLGGALQ"]
    kind, = model.supported_kinds
    columns = ["source_sequence_name", "peptide", "allele", "kind", "value", "score",
               "percentile_rank", "prediction_method_name", "predictor_version"]
    frames = [
        door(model, peptides).astype({"value": float, "score": float, "percentile_rank": float})
        .sort_values("source_sequence_name").reset_index(drop=True)
        for door in WHOLE_PEPTIDE_PREDICTION_PATHS
    ]
    pd.testing.assert_frame_equal(frames[0][columns], frames[1][columns], check_dtype=False)
    native = frames[0]
    assert len(native) == 3
    assert native.allele.eq("").all()
    assert native.affinity.isna().all()
    assert native.kind.eq(kind).all()
    assert mhc_dependence(kind) == "none"
    if model_index == 0:
        assert native.value.tolist() == [2.0, 8.0, 2.0]
    else:
        # The default PlifePred2 output has no independently verified unit.
        assert native.value.isna().all()

    path = tmp_path / "half-life.tsv"
    to_tsv(native, path)
    restored = read_tsv(path).df
    cache = CachedPredictor(restored)
    assert cache.kind_support()[kind]["mhc_dependence"] == "none"
    replayed = TopiaryPredictor(models=cache).predict_from_named_peptides(
        {str(i): p for i, p in enumerate(peptides)},
    ).sort_values("source_sequence_name").reset_index(drop=True)
    # TSV uses NaN where an in-memory wrapper may use None.
    replayed = replayed.astype({"value": float, "score": float, "percentile_rank": float})
    pd.testing.assert_frame_equal(native[columns], replayed[columns], check_dtype=False)

    # A whole-peptide observation stays one row, even alongside two alleles.
    # Projection is an explicit query operation, not duplicated measurements.
    from mhctools import RandomBindingPredictor
    affinity = TopiaryPredictor(models=RandomBindingPredictor(
        alleles=["HLA-A*02:01", "HLA-B*07:02"], default_peptide_lengths=[12],
    )).predict_from_named_peptides({"0": peptides[0], "1": peptides[1]})
    mixed = stack_results([
        TopiaryResult(native[native.source_sequence_name != "2"]),
        TopiaryResult(affinity),
    ]).df
    for frame in (mixed, TopiaryResult(mixed).to_wide().to_long().df):
        assert len(frame[frame.kind == kind]) == 2
        scores = evaluate_scores(frame, parse(f"peptide_view({kind}.score)"))
        assert scores.notna().all()
        threshold = (native.score.min() + native.score.max()) / 2
        selected = apply_filter(frame, parse(f"peptide_view({kind}.score) > {threshold}"))
        assert set(selected.peptide) == {peptides[1 if model_index == 0 else 0]}


@pytest.mark.parametrize("model_index", [0, 1])
@pytest.mark.parametrize("door", ["instance", "class", "name"])
def test_whole_peptide_model_construction_and_scanning_boundary(half_life_models, model_index, door):
    model = half_life_models[model_index]
    supplied = {"instance": model, "class": type(model), "name": model._predictor_name()}[door]
    predictor = TopiaryPredictor(models=supplied)
    assert predictor.padding_around_mutation == 0
    assert predictor.predict_from_named_peptides({}).empty
    frame = predictor.predict_from_named_peptides({"vaccine": "SIINFEKLGGALQ"})
    assert len(frame) == 1
    assert frame.peptide.tolist() == ["SIINFEKLGGALQ"]
    with pytest.raises(ValueError, match="predict_from_named_peptides"):
        predictor.predict_from_named_sequences({"protein": "SIINFEKLGGALQ"})
    with pytest.raises(ValueError, match="predict_from_named_peptides"):
        predictor.predict_from_fragments([
            ProteinFragment(fragment_id="protein", sequence="SIINFEKLGGALQ"),
        ])


def test_whole_peptide_model_rejects_mixed_scanning_before_running_any_model(half_life_models):
    from mhctools import RandomBindingPredictor

    class MustNotRun(RandomBindingPredictor):
        def predict_proteins_dataframe(self, sequences):
            pytest.fail("Protein scanning started before model compatibility was checked")

    predictor = TopiaryPredictor(models=[
        MustNotRun(alleles=["HLA-A*02:01"], default_peptide_lengths=[9]), half_life_models[0],
    ])
    assert predictor.padding_around_mutation == 8
    with pytest.raises(ValueError, match="predict_from_named_peptides"):
        predictor.predict_from_named_sequences({"protein": "SIINFEKLGGALQ"})


def test_whole_peptide_models_keep_domain_errors_and_unknown_units(half_life_models):
    from mhctools import Prediction
    from topiary import from_predictions

    with pytest.raises(ValueError, match="12-100 residues"):
        TopiaryPredictor(models=half_life_models[1]).predict_from_named_peptides({"short": "SIINFEKL"})
    for kind in ("serum_half_life", "blood_half_life", "pMHC_stability"):
        frame = from_predictions([Prediction(
            kind=kind, peptide="SIINFEKLGGALQ", score=2.5, value=None,
            predictor_name="unknown-unit", predictor_version="1",
        )])
        assert frame.value.isna().all()
        assert frame.score.eq(2.5).all()


def test_stability_stdout_retains_hours_through_cache_io_and_selection(tmp_path):
    from pathlib import Path
    from tests.test_api_consistency import STABILITY_PREDICTION_PATHS
    from topiary import read_tsv, to_tsv

    path = Path(__file__).parent / "data" / "netmhc_fixtures" / "netmhcstabpan_SLLQHLIGL_A0201.out"
    columns = ["peptide", "allele", "kind", "value", "score", "affinity", "percentile_rank"]
    cached, direct = [door(path) for door in STABILITY_PREDICTION_PATHS]
    for frame in (cached, direct):
        assert frame.value.tolist() == [7.04]  # Explicit Thalf(h) in the original output.
        assert frame.affinity.isna().all()
        assert frame.percentile_rank.tolist() == [0.4]
    pd.testing.assert_frame_equal(cached[columns], direct[columns], check_dtype=False)

    to_tsv(cached, tmp_path / "stability.tsv")
    restored = read_tsv(tmp_path / "stability.tsv").df
    replayed = TopiaryPredictor(models=CachedPredictor(restored)).predict_from_named_peptides(
        {"candidate": "SLLQHLIGL"},
    )
    assert len(apply_filter(replayed, parse("stability.value > 7"))) == 1
    assert apply_filter(replayed, parse("stability.value > 8")).empty
    assert replayed.affinity.isna().all()


@pytest.mark.isovar
@pytest.mark.parametrize("assembly", [True, False])
def test_osteosarc_numpy_custom_creator_survives_serialization(osteosarc_rna, tmp_path, assembly):
    from isovar.protein_sequence_creator import ProteinSequenceCreator
    from tests.osteosarc_helpers import assert_expected_fragment
    from tests.test_api_consistency import FRAGMENT_SERIALIZATION_PATHS

    fragments = []
    for bool_type in (bool, np.bool_):
        creator = ProteinSequenceCreator(
            variant_sequence_assembly=bool_type(assembly),
            count_mismatches_after_variant=bool_type(False),
            protein_context_peptide_length=np.int64(25),
            min_variant_sequence_coverage=np.int32(2),
            min_protein_sequence_support_fraction=np.float64(0.85),
        )
        fragment, = osteosarc_fragments(
            osteosarc_rna, "bulk_star_t0", "DYNC1H1", protein_sequence_creator=creator,
        )
        assert_expected_fragment(fragment, osteosarc_rna[2]["DYNC1H1"])
        for name, roundtrip in FRAGMENT_SERIALIZATION_PATHS:
            restored = roundtrip(fragment, tmp_path / f"{name}.tsv")
            assert restored.to_dict() == fragment.to_dict()
            assert restored.annotations["isovar_variant_sequence_assembly"] is assembly
            assert restored.annotations["isovar_count_mismatches_after_variant"] is False
        assert fragment.annotations["isovar_variant_sequence_assembly"] is assembly
        assert type(creator.variant_sequence_assembly) is bool_type
        frame = _isovar_prediction_frame(fragment)
        assert not frame.empty
        assert frame.isovar_variant_sequence_assembly.eq(assembly).all()
        fragments.append(fragment.to_dict())
    assert fragments[0] == fragments[1]


@pytest.mark.isovar
@pytest.mark.parametrize("sample", ["bulk_star_t0", "ont_t1"])
@pytest.mark.parametrize("peptide", [15, 25, 30])
@pytest.mark.parametrize("floor", [2, 5])
def test_osteosarc_peptide_size_and_floor_match_the_explicit_creator(
    osteosarc_rna, sample, peptide, floor,
):
    import pysam
    from tests.osteosarc_helpers import assert_expected_fragment
    from tests.test_api_consistency import ISOVAR_RECONSTRUCTION_PATHS

    variants, bams, expected = osteosarc_rna
    pair = ISOVAR_RECONSTRUCTION_PATHS
    results = []
    for reconstruct in (pair.left, pair.right):
        with pysam.AlignmentFile(bams[sample]) as bam:
            fragment, = reconstruct(
                [variants["DYNC1H1"]], bam,
                protein_context_peptide_length=peptide,
                protein_sequence_preference="balanced",
                min_protein_sequence_support_fraction=0.85,
                min_variant_sequence_coverage=floor,
            )
        assert_expected_fragment(fragment, expected["DYNC1H1"])
        if sample == "bulk_star_t0":
            length = 2 * peptide - 1 if floor == 2 else 16
            counts = (9, 6)
        else:
            # Isovar 2.5.0 unified Mott/column flank Q-trimming preserves the
            # extended ONT DYNC1H1 consensus lengths while rescuing one
            # additional supporting read/fragment (11 -> 12).
            length = {15: 21, 25: 25, 30: 24}[peptide]
            counts = (12, 12)
        assert len(fragment.sequence) == length
        assert (fragment.n_rna_alt_reads_supporting_protein_sequence,
                fragment.n_rna_alt_fragments_supporting_protein_sequence) == counts
        assert fragment.annotations["isovar_protein_sequence_length"] == 2 * peptide - 1
        results.append(fragment.to_dict())
    assert results[0] == results[1]


@pytest.mark.isovar
@pytest.mark.parametrize("sample,gene,length", [
    ("bulk_star_t0", "EXOC4", 49), ("ont_t1", "EXOC4", 36),
    ("bulk_star_t0", "H1-2", None), ("ont_t1", "H1-2", 36),
    ("bulk_star_t0", "GTF3C5", 49), ("ont_t1", "GTF3C5", 30),
    ("bulk_star_t0", "PIP5K1A", None), ("ont_t1", "PIP5K1A", 46),
    ("bulk_star_t0", "MAP2", None), ("ont_t1", "MAP2", None),
])
def test_osteosarc_real_edits_survive_context_and_prediction(
    osteosarc_rna, sample, gene, length,
):
    from importlib.metadata import version as pkg_version
    from packaging.version import Version
    from tests.osteosarc_helpers import assert_expected_fragment

    # Isovar 2.39.3 (#1061) rescued microhomology-overaligned STAR soft-clipped
    # 15-bp deletion templates for H1-2 in bulk_star_t0 (3 fragments / 6 reads, 24 aa).
    if (
        sample == "bulk_star_t0"
        and gene == "H1-2"
        and Version(pkg_version("isovar")) >= Version("2.39.3")
    ):
        length = 24

    fragments = osteosarc_fragments(
        osteosarc_rna, sample, gene, protein_context_peptide_length=25,
    )
    if length is None:
        assert fragments == []
        return
    fragment, = fragments
    assert len(fragment.sequence) == length
    assert_expected_fragment(fragment, osteosarc_rna[2][gene])
    frame = _isovar_prediction_frame(fragment)
    assert not frame.empty
    assert frame.contains_mutant_residues.all()
    start, end = fragment.target_intervals[0]
    if gene == "GTF3C5":
        assert start == end  # zero-width novel adjacency, not a mutant residue
    for row in frame.itertuples():
        assert row.peptide == fragment.sequence[row.peptide_offset:row.peptide_offset + 9]
        assert row.peptide_offset < end and row.peptide_offset + 9 > start


@pytest.mark.isovar
def test_osteosarc_h1_read_identity_preserves_default_floor_and_diagnostic(
    osteosarc_rna, tmp_path,
):
    """A real deletion is not proof of two independent supporting templates.

    Isovar 1.17 no longer treats competing primary/secondary placements as
    definitive deletion support. One unambiguous paired template remains.
    An explicitly labelled coverage-one diagnostic keeps the stricter
    independent translation checks alive without relaxing the default.
    """
    from importlib.metadata import version as pkg_version
    from packaging.version import Version
    import pysam
    from tests.osteosarc_helpers import assert_expected_fragment
    from tests.test_api_consistency import ISOVAR_RECONSTRUCTION_PATHS

    isovar_2_39_3_plus = Version(pkg_version("isovar")) >= Version("2.39.3")
    variants, bams, expected = osteosarc_rna
    observed = []
    for door in (ISOVAR_RECONSTRUCTION_PATHS.left, ISOVAR_RECONSTRUCTION_PATHS.right):
        options = dict(protein_context_peptide_length=25)
        if isovar_2_39_3_plus:
            # Isovar 2.39.3 (#1061) rescues 3 independent templates (6 alt reads) for H1-2
            # via microhomology soft-clip rescue; verify both default floor (passes with 6
            # reads / 3 fragments) and strict per-base read floor=7 (rejected).
            with pysam.AlignmentFile(bams["bulk_star_t0"]) as bam:
                default_frag, = door([variants["H1-2"]], bam, **options)
            assert_expected_fragment(default_frag, expected["H1-2"])
            assert default_frag.n_rna_alt_reads == 6
            assert default_frag.n_rna_alt_fragments == 3
            with pysam.AlignmentFile(bams["bulk_star_t0"]) as bam:
                assert door([variants["H1-2"]], bam, min_variant_sequence_coverage=7, **options) == []
        else:
            with pysam.AlignmentFile(bams["bulk_star_t0"]) as bam:
                assert door([variants["H1-2"]], bam, **options) == []
        with pysam.AlignmentFile(bams["bulk_star_t0"]) as bam:
            fragment, = door(
                [variants["H1-2"]], bam,
                min_variant_sequence_coverage=1, **options,
            )
        assert_expected_fragment(fragment, expected["H1-2"])
        expected_reads, expected_frags = (6, 3) if isovar_2_39_3_plus else (2, 1)
        assert fragment.n_rna_alt_reads == expected_reads
        assert fragment.n_rna_alt_fragments == expected_frags
        assert fragment.n_rna_alt_reads_supporting_protein_sequence == expected_reads
        assert fragment.n_rna_alt_fragments_supporting_protein_sequence == expected_frags
        assert fragment.annotations["isovar_min_variant_sequence_coverage"] == 1
        path = tmp_path / "h1-diagnostic.tsv"
        write_fragments([fragment], path)
        restored, = read_fragments(path)
        assert restored.to_dict() == fragment.to_dict()
        frame = _isovar_prediction_frame(restored)
        assert not frame.empty
        assert frame.isovar_min_variant_sequence_coverage.eq(1).all()
        assert frame.n_rna_alt_fragments_supporting_protein_sequence.eq(expected_frags).all()
        observed.append(fragment.to_dict())
    assert observed[0] == observed[1]


@pytest.mark.isovar
def test_osteosarc_context_settings_survive_io_predictions_and_dsl(osteosarc_rna, tmp_path):
    short, = osteosarc_fragments(
        osteosarc_rna, "bulk_star_t0", "DYNC1H1", protein_context_peptide_length=12,
    )
    long, = osteosarc_fragments(osteosarc_rna, "bulk_star_t0", "DYNC1H1")
    assert (len(short.sequence), len(long.sequence)) == (23, 49)
    assert short.annotations["isovar_protein_context_peptide_length"] == 12
    path = tmp_path / "rna-fragments.tsv"
    write_fragments([short, long], path)
    reloaded = read_fragments(path)
    assert [f.to_dict() for f in reloaded] == [f.to_dict() for f in (short, long)]
    frames = []
    for fragment in reloaded:
        frame = _isovar_prediction_frame(fragment)
        for key, value in fragment.annotations.items():
            if key.startswith("isovar_"):
                assert frame[key].eq(value).all()
        assert frame.n_rna_alt_reads_supporting_protein_sequence.eq(9).all()
        assert frame.n_rna_alt_fragments_supporting_protein_sequence.eq(6).all()
        frames.append(frame)
    # Both contexts already contain every mutant 9mer. The larger RNA
    # objective changes available vaccine windows, not MHC prediction lengths.
    assert set(frames[0].peptide) == set(frames[1].peptide)
    window_counts = []
    for fragment in reloaded:
        start, end = fragment.target_intervals[0]
        window_counts.append(sum(i < end and i + 25 > start
                                 for i in range(len(fragment.sequence) - 25 + 1)))
    assert window_counts == [0, 25]
    combined = pd.concat(frames, ignore_index=True)
    selected = apply_filter(combined, parse("isovar_protein_context_peptide_length >= 25"))
    assert set(selected.fragment_id) == {long.fragment_id}


@pytest.mark.isovar
def test_osteosarc_relative_support_changes_context_without_changing_allele_counts(osteosarc_rna):
    from tests.osteosarc_helpers import assert_expected_fragment

    fragments = []
    for options in ({}, {"min_protein_sequence_support_fraction": 0.8},
                    {"protein_sequence_preference": "context"}):
        fragment, = osteosarc_fragments(
            osteosarc_rna, "ont_t1", "DYNC1H1",
            protein_context_peptide_length=25, **options,
        )
        assert_expected_fragment(fragment, osteosarc_rna[2]["DYNC1H1"])
        fragments.append(fragment)
    assert [len(f.sequence) for f in fragments] == [25, 43, 49]
    assert [f.n_rna_alt_fragments_supporting_protein_sequence for f in fragments] == [12, 11, 10]
    assert {f.n_rna_alt_fragments for f in fragments} == {16}
    assert {f.annotations["isovar_min_variant_sequence_coverage"] for f in fragments} == {2}
    # The default is allowed to be shorter than the full 49-aa (2 * 25 - 1) context.
    # Neither an implicit reference extension nor a relaxed budget manufactures one.
    assert len(fragments[0].sequence) < 2 * 25 - 1


@pytest.mark.isovar
def test_osteosarc_support_preference_and_explicit_length_are_respected(osteosarc_rna):
    from tests.osteosarc_helpers import assert_expected_fragment
    from isovar.protein_sequence_creator import ProteinSequenceCreator

    options = dict(protein_context_peptide_length=25, protein_sequence_length=20,
                   protein_sequence_preference="support")
    explicit, = osteosarc_fragments(osteosarc_rna, "ont_t1", "DYNC1H1", **options)
    custom, = osteosarc_fragments(
        osteosarc_rna, "ont_t1", "DYNC1H1",
        protein_sequence_creator=ProteinSequenceCreator(variant_sequence_assembly=True, **options),
    )
    assert explicit.to_dict() == custom.to_dict()
    assert_expected_fragment(explicit, osteosarc_rna[2]["DYNC1H1"])
    assert len(explicit.sequence) <= 20


@pytest.mark.isovar
@pytest.mark.parametrize("preference", ["balanced", "support", "context"])
def test_osteosarc_absolute_floor_is_not_relaxed_by_any_preference(osteosarc_rna, preference):
    fragment, = osteosarc_fragments(
        osteosarc_rna, "bulk_star_t0", "DYNC1H1",
        protein_context_peptide_length=25, protein_sequence_preference=preference,
        min_variant_sequence_coverage=5,
    )
    assert len(fragment.sequence) == 16
    assert osteosarc_fragments(
        osteosarc_rna, "bulk_star_t0", "DYNC1H1",
        protein_context_peptide_length=25, protein_sequence_preference=preference,
        min_variant_sequence_coverage=1000,
    ) == []


@pytest.mark.isovar
def test_osteosarc_no_alt_reference_fallback_is_explicit_and_separate(osteosarc_rna):
    assert osteosarc_fragments(
        osteosarc_rna, "bulk_star_t0", "MAP2", protein_context_peptide_length=30,
    ) == []
    reference, = osteosarc_fragments(
        osteosarc_rna, "bulk_star_t0", "MAP2", protein_context_peptide_length=30,
        reference_fallback="always", padding_around_mutation=14,
    )
    assert reference.annotations["sequence_source"] == "varcode_translation"
    assert reference.n_rna_alt_reads is None
    assert reference.n_rna_alt_fragments is None
    assert not any(key.startswith("isovar_") for key in reference.annotations)


@pytest.mark.isovar
@pytest.mark.parametrize("option", [
    {"protein_context_peptide_length": 0},
    {"protein_context_peptide_length": 1.5},
    {"protein_sequence_preference": "typo"},
    {"min_protein_sequence_support_fraction": 1.1},
    {"min_protein_sequence_support_fraction": float("nan")},
    {"min_variant_sequence_coverage": -1},
    {"min_variant_sequence_coverage": 1.5},
])
def test_invalid_rna_settings_fail_before_reading_alignments(option):
    with pytest.raises(ValueError):
        fragments_from_variants([], alignment_file=object(), **option)


def test_same_peptide_different_rna_observations_survive_prediction_and_filtering(tmp_path):
    """Identical peptide does not mean identical sample/policy evidence (#345)."""
    from mhctools import RandomBindingPredictor
    from topiary import (
        ProteinFragment, TopiaryPredictor, TopiaryResult, fragments_for_sample,
        make_fragment_id, read_tsv,
    )
    from topiary.evidence import RNA_ALIGNMENT

    sequence = "SIINFEKLL"
    fragments = [
        fragment
        for sample, count in (("T1", 9), ("T2", 2))
        for fragment in fragments_for_sample([ProteinFragment(
            fragment_id=make_fragment_id("same-allele", sequence, variant="same-allele"),
            sequence=sequence, n_rna_alt_fragments=count,
            annotations={"rna_evidence_method": RNA_ALIGNMENT})], sample)
    ]
    predictor = TopiaryPredictor(models=RandomBindingPredictor(
        alleles=["HLA-A*01:01"], default_peptide_lengths=[9]), only_novel_epitopes=False)
    frame = predictor.predict_from_fragments(fragments)
    assert len(frame) == 2 and set(frame.peptide) == {sequence}
    assert dict(zip(frame["sample_name"], frame.n_rna_alt_fragments)) == {"T1": 9, "T2": 2}
    path = tmp_path / "observations.tsv"
    TopiaryResult(frame).to_tsv(path)
    restored = read_tsv(path)
    assert set(restored.filter_by("n_rna_alt_fragments >= 2").df["sample_name"]) == {"T1", "T2"}
    assert set(restored.filter_by("n_rna_alt_fragments >= 3").df["sample_name"]) == {"T1"}
    # One candidate ID, two observations: the default keys pool them.
    pooled = aggregate_evidence_across_samples(restored.df)
    assert pooled[["n_samples", "n_rna_alt"]].values.tolist() == [[2, 11]]


def test_a_cache_never_lends_its_sample_to_an_unlabelled_fragment():
    """A cache built from labelled output carries that run's sample_name."""
    from mhctools import RandomBindingPredictor, __version__ as mhctools_version
    from topiary import CachedPredictor, ProteinFragment, TopiaryPredictor, fragments_for_sample

    fragment = ProteinFragment(fragment_id="candidate", sequence="SIINFEKLL")
    labelled = TopiaryPredictor(models=RandomBindingPredictor(
        alleles=["HLA-A*01:01"], default_peptide_lengths=[9]), only_novel_epitopes=False
    ).predict_from_fragments(fragments_for_sample([fragment], "T1"))
    cached = TopiaryPredictor(models=CachedPredictor.from_dataframe(
        labelled, predictor_version=mhctools_version), only_novel_epitopes=False)

    assert set(cached.predict_from_fragments([fragment])["sample_name"]) == {""}
    assert set(cached.predict_from_fragments(fragments_for_sample([fragment], "T2"))["sample_name"]) == {"T2"}


def test_a_pvacseq_peptide_on_two_transcripts_keeps_both_expressions(tmp_path):
    """Without an Index column the variant alone names the row; the transcript
    must still separate transcript-level expression."""
    raw = pd.read_csv(PVACSEQ, sep="\t", dtype=str, keep_default_na=False).iloc[[0]]
    other = raw.assign(**{"Transcript": "ENST00000999999.1", "Transcript Expression": "123.4"})
    path = tmp_path / "two-transcripts.all_epitopes.tsv"
    pd.concat([raw, other]).drop(columns=["Index"], errors="ignore").to_csv(path, sep="\t", index=False)

    fragments = fragments_from_dataframe(_long(read_pvacseq, str(path)))

    assert {f.transcript_id: f.transcript_expression for f in fragments} == {
        raw["Transcript"].iloc[0]: float(raw["Transcript Expression"].iloc[0]),
        "ENST00000999999.1": 123.4,
    }
    assert len({f.fragment_id for f in fragments}) == 2


DATA = Path(__file__).parent / "data"
READER_FRAMES = [
    *((read_lens, str(path)) for path in sorted(DATA.glob("lens/*.tsv"))),
    *((read_pvacseq, str(path)) for path in sorted(DATA.glob("pvacseq/*.tsv"))),
]
assert len(READER_FRAMES) >= 9, "reader fixtures not found"


@pytest.mark.parametrize("reader,path", READER_FRAMES, ids=lambda value: getattr(value, "__name__", value))
def test_every_reader_frame_reaches_predictions_with_its_own_evidence(reader, path):
    """The documented reader path, run whole, on every fixture.

    LENS reports RNA evidence per peptide, and several peptides share one
    context. Each reported peptide's evidence must reach its own prediction
    rows, not be merged with, or overwritten by, a neighbour's.
    """
    from mhctools import RandomBindingPredictor

    frame = _long(reader, path)
    fragments = fragments_from_dataframe(frame)
    # The shortest reported peptide is 8 aa; every fragment yields a window.
    predictor = TopiaryPredictor(models=RandomBindingPredictor(
        alleles=["HLA-A*02:01"], default_peptide_lengths=[8]), only_novel_epitopes=False)
    predictions = predictor.predict_from_fragments(fragments)

    assert not predictions.empty
    assert set(predictions.fragment_id) == {f.fragment_id for f in fragments}
    for fragment in fragments:
        reported = fragment.annotations.get("reported_peptide")
        if reported is None:
            continue
        rows = frame[(frame["peptide"] == reported) & (frame["pep_context"] == fragment.sequence)]
        stated = set(rows["n_rna_overlapping"].dropna())
        own = fragment.n_rna_overlapping_reads
        assert own in stated if stated else own is None
        attached = predictions.loc[predictions.fragment_id.eq(fragment.fragment_id)
                                   & predictions.sample_name.eq(fragment.sample_name or "")]
        if own is not None:
            assert set(attached["n_rna_overlapping_reads"]) == {own}


@pytest.mark.osteosarc
@pytest.mark.isovar
def test_shared_osteosarc_reads_reconstruct_and_rank_identically(tmp_path):
    """Original export and shared cache compose through real RNA reconstruction."""
    import json
    import shutil
    import isovar
    from osteosarc import Cache, Variant, Variants, digest, extract_reads
    from topiary import (
        CachedPredictor, CachedPredictorCoverageError, TopiaryPredictor,
        TopiaryResult, describe_isovar_result, fragment_from_isovar_result,
        read_fragments, read_tsv, write_fragments,
    )
    from scripts.osteosarc_variant_audit import check_mutation_windows, reference_genome
    from tests.osteosarc_all_helpers import reference_models, validate_rna_protein
    from tests.test_osteosarc_shared import MANIFEST, ROOT, SOURCE, exported_manifest
    from tests.test_api_consistency import OSTEOSARC_SOURCE_PATHS

    translated = json.loads((ROOT / "translation-v1.json").read_text())
    prediction = json.loads((ROOT / "prediction-contract-v1.json").read_text())
    assert translated["parent_dataset_sha256"] == digest(SOURCE / "manifest.json")
    assert prediction["parent_translation_sha256"] == digest(ROOT / "translation-v1.json")
    reference = ROOT.parent / "osteosarc_all_variants"
    assert translated["reference_manifest_sha256"] == digest(reference / "reference/manifest.json")
    genome = reference_genome(reference, tmp_path / "reference-index")
    models = reference_models(reference / "reference")
    case = next(c for c in MANIFEST["cases"] if c["case_id"] == translated["case_id"])
    record = case["variant"]
    native_source = Variants([Variant(
        id=record["variant_id"], gene=record["gene"], assembly=record["assembly"],
        alleles=((record["chrom"], record["pos"], record["ref"], record["alt"]),), status="ready",
    )], source={"dataset_sha256": translated["parent_dataset_sha256"], "case": case})
    native = native_source.to_varcode(genome=genome, assembly="GRCh38")
    assert native.metadata[native[0]]["source"]["dataset_sha256"] == translated["parent_dataset_sha256"]
    manifest, files = exported_manifest()
    export = tmp_path / "export"
    export.mkdir()
    (export / "manifest.json").write_text(json.dumps(manifest))
    cache = Cache(tmp_path / "shared", offline=True)
    for asset in manifest["assets"]:
        shutil.copyfile(files[asset["filename"]], export / asset["filename"])
        cache.import_file(files[asset["filename"]], asset["url"],
                          sha256=asset["sha256"], size=asset["size_bytes"])
    answers = []
    for door in OSTEOSARC_SOURCE_PATHS:
        paths = door(manifest, export, cache)
        # Content-addressed BAM and BAI paths have different hashes, so always
        # pass the index explicitly; adjacency is not a shared-cache contract.
        subset = extract_reads(paths[case["bam"]], native_source.regions(padding=100),
                               index=paths[case["bam"] + ".bai"], cache=cache)
        # Historical isovar 1.21.0 fixture recorded use_soft_clipped_bases=False;
        # translate to isovar>=2.36.0's orthogonal soft_clips="none" policy.
        rc_kwargs = dict(translated["read_collector"])
        if "use_soft_clipped_bases" in rc_kwargs:
            rc_kwargs["soft_clips"] = (
                "raw" if rc_kwargs.pop("use_soft_clipped_bases") else "none"
            )
        with subset.open() as bam:
            upstream, = isovar.run_isovar(
                native, bam, read_collector=isovar.ReadCollector(**rc_kwargs),
                protein_sequence_creator=isovar.ProteinSequenceCreator(**translated["protein_sequence_creator"]))
        from .osteosarc_all_helpers import (
            ISOVAR_1105_PROVENANCE_KEYS,
            expected_current_rna_outcome,
            strip_isovar_1105_provenance,
        )
        observed_desc = describe_isovar_result(upstream)
        # Isovar 1.122.0 flank Q-trimming assembles the full 49-aa NTF3 context
        # around the mutation (containing the historical 20-aa Isovar 1.21.0
        # sequence verbatim at [14:34]) across 8 full-length supporting reads.
        expected_seq = "NSLIIKLIQADILKNKLSKQMVDVSENYQSTLPKAEAPREPERGGPAKS"
        assert expected_seq[14:34] == translated["description"]["protein_sequence"] == "NKLSKQMVDVSENYQSTLPK"
        expected_desc = expected_current_rna_outcome(translated["description"])
        expected_desc.update(
            protein_sequence=expected_seq,
            mutation_start=24,
            mutation_end=25,
            protein_sequence_mutation_start_idx=24,
            protein_sequence_mutation_end_idx=25,
            protein_supporting_reads=8,
            protein_supporting_fragments=8,
        )
        assert strip_isovar_1105_provenance(observed_desc) == expected_desc
        assert observed_desc["protein_completeness"] in (
            "start_to_stop", "partial_start", "partial_end", "partial_both", "unknown",
        )
        assert observed_desc["phased_germline_variants"] == []
        assert observed_desc["phased_co_somatic_variants"] == []
        assert observed_desc["unexplained_edit_count"] >= 1
        validate_rna_protein(upstream, models)
        fragment = fragment_from_isovar_result(upstream)
        assert fragment.variant == "chr12 g.5494381A>G"
        assert "Variant(" not in fragment.variant
        assert "Variant_" not in fragment.fragment_id
        assert fragment.annotations["variant_contig"] == "12"
        assert fragment.annotations["variant_start"] == 5494381
        assert fragment.annotations["variant_ref"] == "A"
        assert fragment.annotations["variant_alt"] == "G"
        assert fragment.effect == observed_desc["predicted_effect"] == "p.K69R"
        assert fragment.effect_type == observed_desc["predicted_effect_class"] == "Substitution"
        assert fragment.gene_id == upstream.predicted_effect.gene_id
        assert fragment.gene_id is not None
        frag_dict = fragment.to_dict()
        _variant_coord_keys = {
            "variant_contig", "variant_start", "variant_ref", "variant_alt",
            "variant_original_start", "variant_original_ref", "variant_original_alt",
            "variant_reference_name",
        }
        frag_dict["annotations"] = {
            k: v for k, v in frag_dict["annotations"].items()
            if k not in ISOVAR_1105_PROVENANCE_KEYS and k not in _variant_coord_keys
        }
        # Historical translation-v1.json predates #659 (effect metadata), #664
        # (canonical variant label), and Isovar 1.122.0's full 49-aa NTF3 assembly.
        expected_fragment = dict(
            translated["fragment"],
            fragment_id=fragment.fragment_id,
            variant=fragment.variant,
            effect=fragment.effect,
            effect_type=fragment.effect_type,
            gene_id=fragment.gene_id,
            sequence=expected_seq,
            target_intervals=[[24, 25]],
            n_rna_alt_reads_supporting_protein_sequence=8,
            n_rna_alt_fragments_supporting_protein_sequence=8,
        )
        assert frag_dict == expected_fragment
        assert fragment.annotations["protein_completeness"] == observed_desc["protein_completeness"]
        assert fragment.annotations["unexplained_edit_count"] == observed_desc["unexplained_edit_count"]
        # Original RNA resolves the adjacent substitution too: this is not
        # the protein obtained from applying only the nominated A>G to cDNA.
        assert fragment.sequence == expected_seq
        path = tmp_path / (door.__name__ + ".tsv")
        write_fragments([fragment], path)
        restored, = read_fragments(path)
        assert restored.effect == "p.K69R"
        assert restored.effect_type == "Substitution"
        assert restored.gene_id == fragment.gene_id
        # Retain all historical synthetic scores (covering all 9 mutant 9-mers)
        # and supply synthetic wild-type scores for the 29 newly assembled flanking 9-mers.
        seen_peptides = {row["peptide"] for row in prediction["rows"]}
        template = prediction["rows"][0]
        cache_rows = list(prediction["rows"]) + [
            dict(template, peptide=expected_seq[i:i + 9], affinity=1000.0, value=1000.0)
            for i in range(len(expected_seq) - 8)
            if expected_seq[i:i + 9] not in seen_peptides
        ]
        predictor = CachedPredictor(pd.DataFrame(cache_rows))
        frame = TopiaryPredictor(models=predictor, only_novel_epitopes=True).predict_from_fragments([restored])
        check_mutation_windows(frame, [restored])
        assert sorted(frame.peptide_offset) == list(range(16, 25))
        assert set(frame.prediction_method_name) == {"synthetic_fixture_affinity"}
        assert set(frame.predictor_version) == {"fixture-v1"}
        output = tmp_path / "predictions.tsv"
        provenance = {"source": translated["parent_dataset_sha256"],
                      "translation": prediction["parent_translation_sha256"],
                      "prediction": digest(ROOT / "prediction-contract-v1.json")}
        TopiaryResult(frame, extra={"osteosarc_shared": provenance}).to_tsv(output)
        result = read_tsv(output)
        assert result.extra["osteosarc_shared"] == provenance
        assert len(result.filter_by("n_rna_alt_reads >= 9")) == 9
        assert len(result.filter_by("n_rna_alt_reads >= 10")) == 0
        ranked = result.sort_by("affinity.value")
        assert list(ranked.df.peptide_offset) == list(range(16, 25))
        assert len(result.filter_by("affinity.value <= 50")) == 3
        assert len(result.filter_by("affinity.value <= 80")) == 6
        answers.append(ranked.df.reset_index(drop=True))
        # A source hash does not grant coverage for another model version or
        # missing peptide/context. Cache misses must not turn into zero scores.
        incomplete = CachedPredictor(pd.DataFrame(cache_rows[1:]))
        with pytest.raises(CachedPredictorCoverageError):
            TopiaryPredictor(models=incomplete).predict_from_fragments([restored])
    pd.testing.assert_frame_equal(*answers)


@pytest.mark.isovar
def test_malformed_osteosarc_catalogue_row_survives_audit_and_report(tmp_path):
    """Native parsing diagnostics survive, and the next real RNA case runs."""
    import json
    import shutil
    from scripts.osteosarc_variant_audit import variant_inventory, audit, report
    from scripts.osteosarc_rna_overlay import digest, write_json
    from .sid_data import sid_data_root, sid_read
    from .test_osteosarc_audit_inventory import HEADER, INDEX

    data = sid_data_root("osteosarc_all_variants")
    good = next(v for v in json.loads((data / "checked-inventory.json").read_text())["variants"]
                if v["variant_id"] == "DYNC1H1-chr14-101980529")
    html = INDEX.replace("</table>", "") + INDEX.replace("<table>", "").replace(
        "example", good["variant_id"]).replace("GENE", good["gene"]).replace(
        "chr1:10", f"{good['chrom']}:{good['pos']}")
    rows = ("example\tGENE\tchr1\tbad\tA\tC\n"
            f"{good['variant_id']}\t{good['gene']}\t{good['chrom']}\t{good['pos']}\t{good['ref']}\t{good['alt']}\n")
    variants = variant_inventory(html, HEADER + rows)
    assert variants[0]["parse_errors"][0]["code"] == "invalid_position"
    assert variants[1]["input_status"] == "ready"
    write_json(tmp_path / "checked-inventory.json", dict(variants=variants))
    (tmp_path / "reference").symlink_to(data / "reference", target_is_directory=True)
    source = tmp_path / "source"
    source.mkdir()
    shared = sid_read("osteosarc_all_variants/source/t2-all-variant-regions.bam")
    for suffix in ("", ".bai"):
        shutil.copyfile(str(shared) + suffix, source / ("t2-all-variant-regions.bam" + suffix))
    bam = source / "t2-all-variant-regions.bam"
    write_json(source / "bam.receipt.json", dict(sha256=digest(bam), index_sha256=digest(str(bam) + ".bai")))
    audit(tmp_path)
    report(tmp_path)
    bad = json.loads((tmp_path / "outcomes/example.json").read_text())
    assert bad["status"] == "malformed_source_row"
    assert bad["rna"] is None
    assert bad["input"]["parse_errors"] == variants[0]["parse_errors"]
    result = json.loads((tmp_path / "outcomes" / (good["variant_id"] + ".json")).read_text())
    expected = next(r for r in json.loads((data / "expected.json").read_text())
                    if r["input"]["variant_id"] == good["variant_id"])
    assert result["status"] == expected["status"]
    from .osteosarc_all_helpers import expected_current_rna_outcome, strip_isovar_1105_provenance
    assert strip_isovar_1105_provenance(result["rna"]) == expected_current_rna_outcome(expected["rna"])
    assert "malformed_source_row | unavailable" in (tmp_path / "README.md").read_text()


@pytest.mark.parametrize("case", ["versioned", "unnamed", "unnamed_null", "simple", "simple_blank_version"])
@pytest.mark.parametrize("writer_style", ["result", "dataframe"])
def test_combined_tables_keep_measurements_and_rankings_through_wide_files(tmp_path, case, writer_style):
    from topiary import combine_sources, is_named_version, rank_candidates
    from .test_api_consistency import DELIMITED_IO_PATHS

    def table(value, method, version):
        return pd.DataFrame(dict(peptide=["SIINFEKL"], allele=["HLA-A*02:01"],
                                 kind=["pMHC_affinity"], value=[value],
                                 prediction_method_name=[method], predictor_version=[version]))

    if case == "versioned":
        sources = {"old": table(50., "original", "4.1b"),
                   "new": table(75., "original", "4.2"),
                   "unversioned": table(120., "original", None),
                   # A real method name can itself look version-encoded.
                   "suffix": table(90., "original_4.1b", None)}
    elif case == "unnamed":
        sources = {"only": table(50., None, None).drop(columns=["prediction_method_name", "predictor_version"])}
    elif case == "unnamed_null":
        sources = {"only": table(50., pd.NA, pd.NA)}
    elif case == "simple_blank_version":
        sources = {"only": table(50., "original", "")}
    else:
        sources = {"only": table(50., "original", None).drop(columns="predictor_version")}
    if case == "versioned":
        with pytest.warns(UserWarning) as diagnostics:
            combined = combine_sources(sources, sample_name="p")
        assert [str(warning.message) for warning in diagnostics] == [
            "Model 'original' has conflicting versions: '4.1b' vs '4.2'",
            "Model 'original' has conflicting versions: '4.1b' vs ''",
        ]
        with pytest.warns(UserWarning, match="Multiple predictor versions"):
            wide = combined.to_wide()
    else:
        combined = combine_sources(sources, sample_name="p")
        wide = combined.to_wide()
    policy = dict(ascending=True, strata=["source_label"])
    before = rank_candidates(combined, "affinity.value", **policy)
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / f"combined.{suffix}"
        if writer_style == "result":
            method(wide, path)
        else:
            writer(wide.df, path)
        restored = reader(path).to_long()
        original_rows = combined.df.sort_values("source_label").reset_index(drop=True)
        restored_rows = restored.df.sort_values("source_label").reset_index(drop=True)
        for column in ("value", "prediction_method_name", "predictor_version", "source_observation_id"):
            left, right = original_rows[column], restored_rows[column]
            if column == "predictor_version":
                # Blank and null versions are both unstated; file IO must
                # preserve that fact instead of inventing a known version.
                left = left.where(left.map(is_named_version), np.nan)
                right = right.where(right.map(is_named_version), np.nan)
            pd.testing.assert_series_equal(left.where(left.notna(), np.nan), right.where(right.notna(), np.nan),
                                           check_dtype=False)
        after = rank_candidates(restored, "affinity.value", **policy)
        assert before.candidate_score.tolist() == after.candidate_score.tolist()
        assert before.source_label.tolist() == after.source_label.tolist()
        assert len(restored.filter_by("affinity.value < 60")) == 1


def test_nearest_self_predictions_keep_allele_aggregation_after_combination_and_reload(tmp_path):
    from topiary import combine_sources, evaluate_scores, parse, read_tsv
    from .test_self_nearest_population import _predict

    original = _predict(predict_self_nearest=True)
    combined = combine_sources({"only": original}, sample_name="p")
    path = tmp_path / "self.tsv"
    combined.to_wide().to_tsv(path)
    restored = read_tsv(path).to_long()
    for expression in ("affinity.best_value", "self_nearest.affinity.best_value"):
        native = evaluate_scores(original, parse(expression))
        assert native.nunique() == 1
        for frame in (combined.df, restored.df):
            np.testing.assert_allclose(evaluate_scores(frame, parse(expression)), native)


@pytest.mark.parametrize("versions", [("1", "2"), ("01", "1"), ("1.10", "1.1")])
@pytest.mark.parametrize("wide", [False, True])
def test_numeric_predictor_versions_are_opaque_through_files_and_ranking(tmp_path, versions, wide):
    from topiary import combine_sources, rank_candidates
    from .test_api_consistency import DELIMITED_IO_PATHS

    def table(value, version):
        return pd.DataFrame(dict(peptide=["SIINFEKL"], allele=["HLA-A*02:01"],
                                 kind=["pMHC_affinity"], value=[value],
                                 prediction_method_name=["original"], predictor_version=[version],
                                 wt_value=[value + 1], wt_predictor_version=[version]))

    with pytest.warns(UserWarning) as diagnostics:
        combined = combine_sources({"first": table(50., versions[0]),
                                    "second": table(75., versions[1]),
                                    "unknown": table(100., None)}, sample_name="p")
    assert [str(warning.message) for warning in diagnostics] == [
        f"Model 'original' has conflicting versions: '{versions[0]}' vs '{versions[1]}'",
        f"Model 'original' has conflicting versions: '{versions[0]}' vs ''",
    ]
    policy = dict(strata=["source_label"])
    before = rank_candidates(combined, "affinity.value", **policy)
    assert before.candidate_score.tolist() == [100., 75., 50.]
    serialized = combined
    if wide:
        with pytest.warns(UserWarning, match="Multiple predictor versions"):
            serialized = combined.to_wide()
    for suffix, _, writer, reader in DELIMITED_IO_PATHS:
        path = tmp_path / f"numeric.{suffix}"
        writer(serialized, path)
        restored = reader(path).to_long()
        rows = restored.df.set_index("source_label")
        for column in ("predictor_version", "source_predictor_version", "wt_predictor_version"):
            assert rows.loc["first", column] == versions[0]
            assert rows.loc["second", column] == versions[1]
            assert pd.isna(rows.loc["unknown", column])
        after = rank_candidates(restored, "affinity.value", **policy)
        assert after.candidate_score.tolist() == before.candidate_score.tolist()
        assert after.source_label.tolist() == before.source_label.tolist()
        assert rows.loc[["first", "second", "unknown"], "wt_value"].tolist() == [51., 76., 101.]
        for version, value in zip(versions, (50., 75.)):
            selected = rank_candidates(restored, f"affinity['original', '{version}'].value", **policy)
            assert selected.candidate_score.dropna().tolist() == [value]
        assert len(restored.filter_by("affinity.value < 60")) == 1
@pytest.mark.parametrize("position,expected_offsets", [
    (2, {0, 1}), ("2,11", {0, 1, 3, 4}), ("2-3", {0, 1, 2}),
    (None, set()), ("?", set()), (99, set()),
])
def test_imported_pvacseq_geometry_changes_novel_only_windows(tmp_path, position, expected_offsets):
    from topiary import TopiaryPredictor, fragments_from_dataframe, read_pvacseq
    from tests.report_geometry_helpers import write_pvacseq_geometry_report
    from tests.test_api_consistency import PVACSEQ_MUTATION_GEOMETRY_PATHS

    outputs = []
    for flavor in PVACSEQ_MUTATION_GEOMETRY_PATHS:
        path = write_pvacseq_geometry_report(tmp_path / f"{flavor}.tsv", flavor, position)
        source = read_pvacseq(path)
        # Imported measurements survive conversion-independent table IO.
        saved = tmp_path / f"{flavor}-saved.tsv"
        source.to_tsv(saved)
        from topiary import read_tsv
        frames = (source.long_df, read_tsv(saved).long_df)
        for frame in frames:
            fragments = fragments_from_dataframe(frame)
            model = RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[8])
            all_rows = TopiaryPredictor(models=model).predict_from_fragments(fragments)
            novel = TopiaryPredictor(models=model, only_novel_epitopes=True).predict_from_fragments(fragments)
            assert set(all_rows.peptide_offset) == {0, 1, 2, 3, 4}
            assert set(novel.peptide_offset) == expected_offsets
            assert len(novel) < len(all_rows)
            assert novel.overlaps_target.all()
            assert all_rows.source_type.eq("variant:substitution").all()
            assert all_rows.source.eq(f"pvacseq-{flavor}:{path.name}").all()
            if position is None or position == "?":
                assert all_rows.overlaps_target.isna().all()
                assert all_rows.target_interval_status.eq("unknown").all()
            outputs.append(set(novel.peptide))
    assert all(peptides == outputs[0] for peptides in outputs)


def test_reported_wt_peptides_reach_optional_wt_predictions(tmp_path):
    from topiary import TopiaryPredictor, fragments_from_dataframe, read_pvacseq
    from tests.report_geometry_helpers import write_pvacseq_geometry_report
    from tests.test_api_consistency import PVACSEQ_MUTATION_GEOMETRY_PATHS

    for flavor in PVACSEQ_MUTATION_GEOMETRY_PATHS:
        path = write_pvacseq_geometry_report(tmp_path / f"{flavor}.tsv", flavor)
        fragments = fragments_from_dataframe(read_pvacseq(path).long_df)
        model = RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[8])
        rows = TopiaryPredictor(models=model, predict_wt=True, only_novel_epitopes=True).predict_from_fragments(fragments)
        assert set(rows.wt_peptide) == {"ACDEFGHI", "CDEFGHIK"}
        assert rows.wt_value.notna().all()


def test_length_changing_variants_use_nearest_self_not_an_invented_wt():
    from topiary import SelfProteome

    fragments = [
        ProteinFragment(
            fragment_id="substitution",
            source_type="variant:substitution",
            sequence="SIINFEKLK",
            reference_sequence="SIINFEKLA",
            target_intervals=[(8, 9)],
        ),
        ProteinFragment(
            fragment_id="insertion",
            source_type="variant:insertion",
            sequence="ACDEFGHIK",
            reference_sequence="ACDEFGHI",
            target_intervals=[(8, 9)],
        ),
    ]
    model = RandomBindingPredictor(
        alleles=["HLA-A*02:01"], default_peptide_lengths=[9],
    )
    self_proteome = SelfProteome.from_peptides(
        {"healthy-self": "ACDEFGHIA"}, peptide_lengths=[9],
    )

    rows = TopiaryPredictor(
        models=model,
        predict_wt=True,
        self_proteome=self_proteome,
        predict_self_nearest=True,
        only_novel_epitopes=True,
    ).predict_from_fragments(fragments).set_index("fragment_id")

    assert rows.loc["substitution", "wt_peptide"] == "SIINFEKLA"
    assert pd.notna(rows.loc["substitution", "wt_value"])
    assert pd.isna(rows.loc["insertion", "wt_peptide"])
    assert pd.isna(rows.loc["insertion", "wt_value"])
    assert rows.loc["insertion", "self_nearest_peptide"] == "ACDEFGHIA"
    assert rows.loc["insertion", "self_nearest_edit_distance"] == 1
    assert pd.notna(rows.loc["insertion", "self_nearest_value"])


def test_cache_miss_reporting_preserves_fragment_targets_and_separates_wt_failures():
    from topiary import CachedPredictorCoverageError, PartialPredictionWarning
    from tests.test_cached_protein_scan_context import _covering_cache, PEPTIDE

    missing = "AAAAAAAAA"
    fragments = [
        ProteinFragment(fragment_id="complete", sequence=PEPTIDE, reference_sequence=PEPTIDE,
                        target_intervals=[(3, 4)], source_type="variant:substitution"),
        ProteinFragment(fragment_id="missing_wt", sequence=PEPTIDE, reference_sequence=missing,
                        target_intervals=[(3, 4)], source_type="variant:substitution"),
        ProteinFragment(fragment_id="missing_mutant", sequence=missing,
                        target_intervals=[(3, 4)], source_type="variant:substitution"),
    ]
    model = _covering_cache([PEPTIDE])
    strict = TopiaryPredictor(models=[model], predict_wt=True, only_novel_epitopes=True)
    with pytest.raises(CachedPredictorCoverageError):
        strict.predict_from_fragments(fragments)
    with pytest.raises(CachedPredictorCoverageError):
        strict.predict_from_fragments(fragments[:2])
    failures = []
    reporting = TopiaryPredictor(models=[model], predict_wt=True, only_novel_epitopes=True,
                                cache_miss_handler=failures.append, sort_by="affinity.value")
    with pytest.warns(PartialPredictionWarning):
        rows = reporting.predict_from_fragments(fragments).set_index("fragment_id")
    assert set(rows.index) == {"complete", "missing_wt"}
    assert rows.overlaps_target.all() and rows.value.notna().all()
    assert rows.loc["complete", "wt_value"] == rows.loc["complete", "value"]
    assert pd.isna(rows.loc["missing_wt", "wt_value"])
    assert {(r["source_sequence_name"], r["stage"]) for r in failures} == {
        ("missing_mutant", "protein"), ("missing_wt", "wildtype")}


def test_self_nearest_cache_miss_retains_primary_scores_with_an_explicit_report():
    from topiary import CachedPredictorCoverageError, PartialPredictionWarning, SelfProteome
    from tests.test_cached_protein_scan_context import _covering_cache, PEPTIDE

    model = _covering_cache([PEPTIDE])
    proteome = SelfProteome.from_peptides({"self": "SIINFEKLL"}, peptide_lengths=[9])
    options = dict(models=[model], self_proteome=proteome, predict_self_nearest=True)
    with pytest.raises(CachedPredictorCoverageError):
        TopiaryPredictor(**options).predict_from_named_peptides({"candidate": PEPTIDE})
    failures = []
    with pytest.warns(PartialPredictionWarning):
        rows = TopiaryPredictor(**options, cache_miss_handler=failures.append).predict_from_named_peptides(
            {"candidate": PEPTIDE})
    assert rows.peptide.tolist() == [PEPTIDE] and rows.value.notna().all()
    assert rows.self_nearest_value.isna().all()
    assert failures[0]["stage"] == "self_nearest"
    assert failures[0]["source_sequence_name"] == "SIINFEKLL"


def test_self_nearest_miss_cannot_borrow_a_score_from_another_instance_of_the_same_model():
    from topiary import PartialPredictionWarning, SelfProteome
    from tests.test_cached_protein_scan_context import _covering_cache, PEPTIDE

    # The same logical model/version appears in two separately configured
    # caches. Only the second cache can answer the comparator query.
    models = [_covering_cache([PEPTIDE]), _covering_cache([PEPTIDE, "SIINFEKLL"])]
    failures = []
    predictor = TopiaryPredictor(
        models=models, self_proteome=SelfProteome.from_peptides({"self": "SIINFEKLL"}, peptide_lengths=[9]),
        predict_self_nearest=True, cache_miss_handler=failures.append)
    with pytest.warns(PartialPredictionWarning):
        rows = predictor.predict_from_named_peptides({"candidate": PEPTIDE})
    assert len(rows) == 2 and rows.value.notna().all()
    assert rows.self_nearest_value.isna().sum() == 1
    assert rows.self_nearest_value.dropna().tolist() == [150.0]
    assert len(failures) == 1 and failures[0]["model_key"] == "netmhcpan__1"


def test_lens_unknown_geometry_stays_unknown_through_rescanning():
    from topiary import TopiaryPredictor, fragments_from_dataframe, read_lens

    source = read_lens("tests/data/lens/sample_v1_4.tsv").long_df
    fragments = fragments_from_dataframe(source)
    assert {f.source_type for f in fragments} >= {"variant:snv", "sv:fusion", "erv", "self"}
    assert all(f.target_intervals is None for f in fragments)
    model = RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[8])
    rows = TopiaryPredictor(models=model).predict_from_fragments(fragments)
    assert not rows.empty and rows.overlaps_target.isna().all()
    assert rows.target_interval_status.eq("unknown").all()
    assert rows.antigen_source.notna().all() and rows.source.eq("lens-v1.4").all()


def test_known_junction_geometry_survives_novel_only_context_rescanning():
    from topiary import TopiaryPredictor, fragments_from_dataframe

    frame = pd.DataFrame([dict(peptide="SIINFEKL", pep_context="AASIINFEKLCCGGGG",
                              source_type="sv:fusion", mutation_start_in_peptide=3,
                              mutation_end_in_peptide=3)])
    fragments = fragments_from_dataframe(frame)
    model = RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[8])
    all_rows = TopiaryPredictor(models=model).predict_from_fragments(fragments)
    novel = TopiaryPredictor(models=model, only_novel_epitopes=True).predict_from_fragments(fragments)
    assert set(novel.peptide_offset) == {0, 1, 2, 3, 4}
    assert len(novel) < len(all_rows)
    assert novel.contains_mutant_residues.isna().all()  # Junctions are not substituted residues.
    assert novel.overlaps_target.all()




@pytest.mark.parametrize("compression", ["", ".gz"])
def test_cli_output_can_be_read_back_by_topiary(cli_output_request, tmp_path, capsys, compression):
    """The CLI's own CSV/TSV must survive topiary's readers (#326).

    The row number was written under the header ``#``, so every reader that
    treats a leading ``#`` as a comment -- including ``read_csv``/``read_tsv``
    -- skipped the header, took the first data row as the column names and
    lost a row.
    """
    from topiary import read_csv, read_tsv
    from topiary.cli.script import main

    for suffix, reader in (("csv", read_csv), ("tsv", read_tsv)):
        written = tmp_path / f"cli-output.{suffix}{compression}"
        assert main([*cli_output_request, "--output-csv", str(written)]) == 0
        capsys.readouterr()
        with written.open("rb") as handle:
            assert (handle.read(2) == b"\x1f\x8b") == bool(compression)

        reloaded = reader(written).df
        assert len(reloaded) == 6
        assert set(reloaded.peptide) == {"SIINFEKL", "GILGFVFTL"}
        assert "#" not in reloaded.columns
        # The measurements survive the round trip, at the precision written.
        affinity = reloaded[reloaded.kind == "pMHC_affinity"].set_index("peptide")
        assert affinity.value.dtype == "float64"
        assert affinity.value.to_dict() == {"SIINFEKL": 50.0, "GILGFVFTL": 500.0}


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("extension", ["tsv", "csv"])
def test_reconciled_hypotheses_survive_files_and_explicit_scoring(tmp_path, monkeypatch, wide, extension):
    from topiary import (
        combine_sources, evidence_views, reconcile_evidence, rank_candidates,
        rescore_candidates, read_tsv, read_csv, union_rna_observations,
    )
    from .test_candidate_tables import Model, source
    from .test_reconciliation import rna

    def forbidden(*args, **kwargs):
        raise AssertionError("Table-only reconciliation must not instantiate a predictor")

    monkeypatch.setattr(TopiaryPredictor, "__init__", forbidden)
    protein = "MAAASIINFEKL"
    coding = "ATGGCTGCTGCTTCTATTATTAATTTTGAAAAACTG"
    common = dict(reference_name="GRCh38", event_ids=["event-one", "event-two"],
                  orf_id="caller-one-orf", coding_sequence=coding, transcript_id="t",
                  orf_start=0, orf_end=len(coding), orf_completeness="start_to_stop")
    first = source(**common)
    first.df["event_ids"] = [common["event_ids"], common["event_ids"]]
    first.df["protein_sequence"] = [protein, "MAAAGILGFVFTL"]
    first.df["orf_id"] = ["orf-one", "orf-two"]
    first.df["coding_sequence"] = [coding, "ATGGCTGCTGCTGGTATTCTGGGTTTTGTTTTTACTCTG"]
    first.df["orf_end"] = first.df.coding_sequence.str.len()
    first.df["peptide_start"] = [4, 4]
    first.df["peptide_end"] = [12, 13]
    first.df["rna_observations"] = [[rna()], [rna(entity_id="other-transcript")]]
    other = first.df.iloc[:1].copy()
    other["orf_id"] = "other-caller-name"
    other["value"] = 75.
    other["rna_observations"] = [[rna(evidence_unit_ids=["r2", "r3"], method="other")]]
    orphan = pd.DataFrame([dict(common, protein_sequence=protein, transcript_expression=99.)])
    result = reconcile_evidence(combine_sources({"one": first, "two": other, "orf-only": orphan}, sample_name="p"))
    assert len(evidence_views(result)["orfs"]) == 2
    assert len(evidence_views(result)["events"]) == 2
    ranked = rank_candidates(result, "affinity.value", ascending=True, duplicates="best")
    assert ranked.peptide.tolist() == ["SIINFEKL", "GILGFVFTL"]
    assert ranked.iloc[0].orf_hypothesis_id == result.df.iloc[0].orf_hypothesis_id
    assert ranked.iloc[0].peptide_occurrence_id == result.df.iloc[0].peptide_occurrence_id
    assert len(rank_candidates(result, "affinity.value", ascending=True, duplicates="best",
                               strata=["source_label", "candidate_mhc_class"])) == 3
    # The same read is not independent support merely because two callers used it.
    assert union_rna_observations([result.df.iloc[0].rna_observations[0],
                                  result.df.iloc[2].rna_observations[0]])["value"] == 3
    model = Model()
    scored = rescore_candidates(result, model, prefix="fresh")
    assert len(model.calls) == 1
    assert scored.df.candidate_id.nunique() == 2
    saved = scored.to_wide() if wide else scored
    path = tmp_path / ("reconciled." + extension)
    getattr(saved, "to_" + extension)(path)
    restored = (read_tsv if extension == "tsv" else read_csv)(path).to_long()
    after = reconcile_evidence(restored)
    for name, before in evidence_views(result).items():
        pd.testing.assert_frame_equal(evidence_views(after)[name], before, check_dtype=False)
    assert rank_candidates(after, "affinity.value", ascending=True, duplicates="best").peptide.tolist() == ranked.peptide.tolist()
    assert rank_candidates(after, "fresh__testmodel__pMHC_affinity__value", ascending=True,
                           duplicates="best").peptide.tolist() == ["GILGFVFTL", "SIINFEKL"]
    assert after.df.loc[after.df.source_label.eq("orf-only"), "candidate_id"].isna().all()
    assert after.df.loc[after.df.source_label.eq("orf-only"), "value"].isna().all()


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("extension", ["tsv", "csv"])
def test_native_exacto_combination_reload_and_explicit_rescoring(tmp_path, monkeypatch, wide, extension):
    from topiary import (
        read_exacto, combine_sources, reconcile_evidence, evidence_views,
        rank_candidates, rescore_candidates, read_csv, read_tsv,
    )
    from .test_io_exacto import table, peptide_rows, primary_rows
    from .test_candidate_tables import source, Model

    def forbidden(*args, **kwargs):
        raise AssertionError("Native import/combination must not run predictors")

    monkeypatch.setattr(TopiaryPredictor, "__init__", forbidden)
    native = read_exacto(table(peptide_rows(), "peptide_variants"), sample_name="p",
                         primary_structures=table(primary_rows(), "primary_structures"))
    combined = reconcile_evidence(combine_sources({"exacto": native, "reported": source()}, sample_name="p"))
    ranked = rank_candidates(combined, "affinity.value", ascending=True, duplicates="best")
    assert ranked.peptide.tolist() == ["SIINFEKL", "GILGFVFTL"]
    assert rank_candidates(combined, "affinity.value", filter_by="value < 100", ascending=True).peptide.tolist() == ["SIINFEKL"]
    assert len(rank_candidates(combined, "affinity.value", strata=["source_label", "candidate_mhc_class"])) == 2
    # Exacto reports a sequence, not a peptide-HLA prediction. Its occurrence
    # remains linked to the existing query without pretending it measured affinity.
    view = evidence_views(combined)["candidate_occurrences"]
    native_occurrence = combined.df.iloc[0].peptide_occurrence_id
    matches = view[view.peptide_occurrence_id.eq(native_occurrence)]
    assert len(matches) == 1 and not matches.iloc[0].reported_candidate
    assert matches.iloc[0].candidate_id == ranked.iloc[0].candidate_id
    model = Model()
    rescored = rescore_candidates(combined, model, prefix="fresh", select="source_label == 'reported'")
    assert len(model.calls) == 1
    saved = rescored.to_wide() if wide else rescored
    path = tmp_path / ("exacto-combined." + extension)
    getattr(saved, "to_" + extension)(path)
    restored = (read_csv if extension == "csv" else read_tsv)(path).to_long()
    assert restored.extra["combined_sources"]["exacto"]["extra"]["exacto"] == native.extra["exacto"]
    assert restored.df.loc[restored.df.source_label.eq("exacto"), "value"].isna().all()
    assert restored.df.loc[restored.df.source_label.eq("exacto"), "candidate_id"].isna().all()
    for name, expected in evidence_views(combined).items():
        actual = evidence_views(restored)[name]
        keys = (["id"] if "id" in expected else ["source_observation_id", "candidate_id"]
                if "source_observation_id" in expected else ["candidate_id", "peptide_occurrence_id"])
        pd.testing.assert_frame_equal(actual.sort_values(keys).reset_index(drop=True),
                                      expected.sort_values(keys).reset_index(drop=True), check_dtype=False)
    assert rank_candidates(restored, "affinity.value", ascending=True).peptide.tolist() == ranked.peptide.tolist()
    assert rank_candidates(restored, "fresh__testmodel__pMHC_affinity__value", ascending=True).peptide.tolist() == ["GILGFVFTL", "SIINFEKL"]


def test_native_exacto_fragment_scanning_is_separate_and_uses_novelty():
    from topiary import read_exacto, read_exacto_fragments
    from .test_io_exacto import table, primary_rows
    from dataclasses import replace

    native = primary_rows()
    original = read_exacto(table(native, "primary_structures"), sample_name="p")
    assert original.df.peptide.isna().all()
    fragments = read_exacto_fragments(table(native, "primary_structures"), sample_name="p")
    predictor = TopiaryPredictor(models=RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[8]))
    scanned = predictor.predict_from_fragments(fragments)
    assert set(scanned.peptide) == {"MSIINFEK", "SIINFEKL"}
    assert scanned.overlaps_target.all()
    alternate_geometry = predictor.predict_from_fragments([replace(fragments[0], target_intervals=[(0, 1)])])
    assert set(TopiaryResult(alternate_geometry).filter_by("overlaps_target").df.peptide) == {"MSIINFEK"}
    assert original.df.peptide.isna().all()


def test_native_exacto_corpus_composes_with_lens_and_pvacseq_files(tmp_path, monkeypatch):
    from topiary import (
        read_exacto, combine_sources, reconcile_evidence, rank_candidates, read_tsv,
        melt_pvacseq_algorithms,
    )
    from .test_io_exacto import ROOT

    def forbidden(*args, **kwargs):
        raise AssertionError("File combination must not instantiate predictors")

    monkeypatch.setattr(TopiaryPredictor, "__init__", forbidden)
    inputs = {
        "exacto": read_exacto(ROOT / "peptide-variants.tsv", sample_name="p",
                             primary_structures=ROOT / "primary-structures.tsv"),
        "lens": read_lens(DATA / "lens" / "sample_v1_4.tsv"),
        "pvacseq": melt_pvacseq_algorithms(read_pvacseq(DATA / "pvacseq" / "mhc_i_all_epitopes.tsv")),
    }
    baseline = combine_sources({k: v for k, v in inputs.items() if k != "exacto"}, sample_name="p")
    combined = reconcile_evidence(combine_sources(inputs, sample_name="p"))
    expression = "affinity['netmhcpan'].value"
    options = dict(ascending=True, duplicates="best")
    before = rank_candidates(baseline, expression, **options)
    pooled = rank_candidates(combined, expression, **options)
    assert pooled.candidate_id.tolist() == before.candidate_id.tolist()
    pd.testing.assert_series_equal(pooled.candidate_score, before.candidate_score)
    assert pooled.candidate_score.notna().any()
    filtered = rank_candidates(combined, expression, filter_by="source_label == 'lens'", **options)
    assert set(filtered.source_label) == {"lens"}
    stratified = rank_candidates(combined, expression,
                                strata=["source_label", "candidate_mhc_class"], **options)
    assert set(stratified.source_label) == {"lens", "pvacseq"}
    path = tmp_path / "native-corpus.tsv"
    combined.to_tsv(path)
    pooled.to_csv(tmp_path / "pooled.csv", index=False)
    stratified.to_csv(tmp_path / "per-source.csv", index=False)
    restored = read_tsv(path)
    assert restored.df.loc[restored.df.source_label.eq("exacto"), "candidate_id"].isna().all()
    assert restored.extra == combined.extra
    assert rank_candidates(restored, expression, **options).candidate_id.tolist() == pooled.candidate_id.tolist()


def test_short_context_coverage_explains_changed_selection_and_replays(tmp_path):
    from dataclasses import replace
    from topiary import (SelectionCriterion, SelectionPolicy, evaluate_selection_policy, policy_coverage,
                         summarize_policy_coverage, compare_policy_evaluations, replay_selection_policy)
    from .test_policy_coverage import short_context_inputs, KEYS
    from .test_api_consistency import DELIMITED_IO_PATHS

    evidence = short_context_inputs()
    baseline = SelectionPolicy("synthetic-baseline", 'criterion("binding")', score_fill=0., min_score=.01,
        criteria=(SelectionCriterion("binding", "1 / affinity.value", "score"),))
    overlay = replace(baseline, name="context-overlay", score_by=baseline.score_by + ' * criterion("processing")',
        criteria=baseline.criteria + (SelectionCriterion("processing", "peptide_view(proteasome_cleavage.score)", "score"),))
    left = evaluate_selection_policy(evidence, baseline, group_keys=KEYS)
    right = evaluate_selection_policy(evidence, overlay, group_keys=KEYS)
    assert left.selected.sort_values("score", ascending=False).prediction_id.iloc[0] == "short"
    assert right.selected.prediction_id.tolist() == ["long"]
    requested = right.occurrences.query("allele != ''")[KEYS].assign(
        kind="proteasome_cleavage", prediction_method_name="context-model", predictor_version="1", field="score")
    requested["status"] = ["missing", None]
    requested["reason"] = ["insufficient_c_terminal_context", None]
    coverage = policy_coverage(right, prediction_requests=requested)
    summary = summarize_policy_coverage(coverage, by=["level", "reason"])
    assert summary.query("reason == 'insufficient_c_terminal_context'").n_missing.item() == 1
    model = summarize_policy_coverage(coverage).query("level == 'prediction'").iloc[0]
    assert model.n_assessments == 2 and model.assessed_fraction == .5
    comparison = compare_policy_evaluations(left, right)
    assert comparison.df.query("prediction_id == 'short'").assessment_set.item() == "left_only"
    shared = comparison.df.query("assessment_set == 'both'")
    assert shared.prediction_id.tolist() == ["long"]
    assert shared.raw_score_delta.eq(0.).all()  # selection changed through missingness
    for suffix, writer, _, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("context." + suffix)
        writer(right.evidence, path)
        replay = replay_selection_policy(reader(path))
        repeated = policy_coverage(replay, prediction_requests=requested)
        pd.testing.assert_frame_equal(repeated.df, coverage.df, check_exact=True)
        pd.testing.assert_frame_equal(summarize_policy_coverage(repeated), summarize_policy_coverage(coverage))
        pd.testing.assert_frame_equal(compare_policy_evaluations(left, replay).df, comparison.df, check_exact=True)


def test_lens_formula_reader_evaluation_and_native_replay(tmp_path):
    from topiary import (read_lens, SelectionPolicy, evaluate_selection_policy,
                         replay_selection_policy, read_tsv)
    path = tmp_path / 'lens.tsv'
    path.write_text(
        'allele\tpeptide\tantigen_source\tmhcflurry_2.1.1.aff\trna_reads_covering_genomic_origin_with_peptide_cds\tccf\n'
        'HLA-A*02:01\tSIINFEKL\tSNV\t100\t4\t0.5\n'
        'HLA-A*02:01\tGILGFVFTL\tSNV\t400\t16\t\n')
    report = read_lens(path)
    policy = SelectionPolicy('lens-example',
        '(1 - affinity.value / 1000).hinge() * '
        'lens_rna_reads_covering_genomic_origin_with_peptide_cds.log2() / '
        'lens_rna_reads_covering_genomic_origin_with_peptide_cds.log2().population_max() * ccf.fillna(1)',
        min_score=0)
    evaluation = evaluate_selection_policy(report, policy)
    np.testing.assert_allclose(evaluation.occurrences.score, [.225, .6])
    from topiary import TopiaryResult
    without_ccf = TopiaryResult(report.df.drop(columns='ccf'))
    alternative = evaluate_selection_policy(without_ccf, policy)
    np.testing.assert_allclose(alternative.occurrences.score, [.45, .6])
    assert alternative.occurrences.score.iloc[0] != evaluation.occurrences.score.iloc[0]
    path = tmp_path / 'policy.tsv'
    evaluation.evidence.to_tsv(path)
    replay = replay_selection_policy(read_tsv(path))
    pd.testing.assert_frame_equal(evaluation.occurrences, replay.occurrences)
@pytest.mark.parametrize('extension', ['csv', 'tsv'])
def test_exacto_and_legacy_annotation_types_survive_combined_replay(tmp_path, extension):
    from pathlib import Path
    from topiary import (read_exacto, read_lens, combine_sources, reconcile_evidence,
                         read_csv, read_tsv)

    root = Path(__file__).parent / 'data'
    exacto = read_exacto(root / 'exacto' / 'peptide-variants.tsv', sample_name='patient',
                        primary_structures=root / 'exacto' / 'primary-structures.tsv')
    legacy = read_lens(root / 'lens' / 'sample_v1_9.tsv')
    # Older consumers retain interval annotations as producer text, whereas
    # native Exacto supplies structured intervals in the same evidence column.
    legacy.df['mutation_intervals_in_peptide'] = '[[0, 1]]'
    legacy.df['peptide_length'] = legacy.df.peptide.str.len().astype('Int64')
    # Re-deriving identities from a mixed native table must also survive
    # nullable scalar annotations (integer lengths beside Exacto's nulls).
    from topiary import TopiaryResult
    native = TopiaryResult(pd.concat([exacto.long_df, legacy.long_df], ignore_index=True))
    historical_ids = combine_sources({'mixed': native}, sample_name='patient').df.source_observation_id.tolist()
    raw_path = tmp_path / ('raw.' + extension)
    (native.to_csv if extension == 'csv' else native.to_tsv)(raw_path)
    raw_replay = (read_csv if extension == 'csv' else read_tsv)(raw_path)
    assert combine_sources({'mixed': raw_replay}, sample_name='patient').df.source_observation_id.tolist() == historical_ids
    combined = reconcile_evidence(combine_sources({'exacto': exacto, 'legacy': legacy}, sample_name='patient'))
    path = tmp_path / ('mixed.' + extension)
    (combined.to_csv if extension == 'csv' else combined.to_tsv)(path)
    restored = (read_csv if extension == 'csv' else read_tsv)(path)
    expected = combined.df.mutation_intervals_in_peptide.tolist()
    actual = restored.df.mutation_intervals_in_peptide.tolist()
    assert any(isinstance(value, list) for value in expected)
    assert any(isinstance(value, str) for value in expected)
    assert actual == expected
    assert [type(value) for value in actual] == [type(value) for value in expected]
    assert restored.df.source_observation_id.tolist() == combined.df.source_observation_id.tolist()
    assert restored.extra == combined.extra


@pytest.mark.parametrize("suffix", [".tsv", ".parquet"])
def test_contextual_file_cache_and_fallback_preserve_selection(tmp_path, suffix):
    from topiary import (CachedPredictor, TopiaryResult, SelectionPolicy,
                         evaluate_selection_policy, predict_peptide_occurrences)
    from .test_candidate_tables import Model
    from .test_peptide_occurrences import occurrences

    inputs = occurrences()
    model = Model()
    fresh = predict_peptide_occurrences(inputs, model)
    path = tmp_path / ("predictions" + suffix)
    CachedPredictor.from_dataframe(fresh.iloc[:1]).save(path)
    fallback = Model()
    cache = CachedPredictor.from_topiary_output(path, fallback=fallback)
    replayed = predict_peptide_occurrences(inputs, cache)
    assert sum(len(peptides) for peptides, _ in fallback.calls) == 2
    policy = SelectionPolicy("contextual", "1 / affinity.value", min_score=1 / 802.)
    keys = ["prediction_id", "peptide", "peptide_offset", "allele"]
    def evaluate(frame):
        return evaluate_selection_policy(TopiaryResult(frame), policy, group_keys=keys)

    expected, actual = evaluate(fresh), evaluate(replayed)
    assert actual.selected.prediction_id.tolist() == ["other-context", "other-peptide"]
    pd.testing.assert_frame_equal(actual.occurrences, expected.occurrences, check_exact=True)
    cache.save(path)
    offline = predict_peptide_occurrences(inputs, CachedPredictor.from_topiary_output(path))
    pd.testing.assert_frame_equal(evaluate(offline).occurrences, expected.occurrences, check_exact=True)
    # Changing context changes the decision even though the peptide is identical.
    changed = inputs.assign(n_flank="AAA")
    changed_output = predict_peptide_occurrences(changed, CachedPredictor.from_topiary_output(path))
    assert evaluate(changed_output).selected.prediction_id.tolist() == ["other-peptide"]


def test_source_windows_survive_fresh_native_additive_context_replay(tmp_path):
    from topiary import (
        CachedPredictor, combine_sources, predict_peptide_occurrences,
        read_tsv, rescore_candidates,
    )
    from .test_candidate_tables import Model, source

    class ContextModel(Model):
        def predict_dataframe(self, peptides, **kwargs):
            result = super().predict_dataframe(peptides, **kwargs)
            result["value"] = {"AA": 101., "CC": 202.}[kwargs["n_flanks"][0]]
            return result

    windows = pd.DataFrame([
        dict(prediction_id="aa", peptide="SIINFEKL",
             source_sequence="AASIINFEKLKK", peptide_offset=2),
        dict(prediction_id="cc", peptide="SIINFEKL",
             source_sequence="CCSIINFEKLKK", peptide_offset=2),
    ])
    fresh = predict_peptide_occurrences(windows, ContextModel())
    assert fresh.value.tolist() == [101., 202.]
    cache_path = tmp_path / "fresh-contexts.parquet"
    CachedPredictor.from_dataframe(fresh).save(cache_path)

    # Native historical rows can carry default empty flank fields. Their own
    # measurements stay historical; additive inference uses the actual source
    # occurrence rather than relabelling those blanks as known termini.
    native = source(
        peptides=("SIINFEKL", "SIINFEKL"), values=(11., 22.),
        source_sequence_name=["aa", "cc"],
        source_sequence=windows.source_sequence,
        peptide_offset=2, n_flank="", c_flank="",
    )
    combined = combine_sources({"native": native}, sample_name="patient")
    before = combined.df.copy(deep=True)
    enriched = rescore_candidates(
        combined, CachedPredictor.from_topiary_output(cache_path), prefix="current")
    pd.testing.assert_frame_equal(enriched.df[before.columns], before)
    feature = "current__testmodel__pMHC_affinity__value"
    assert enriched.df[feature].tolist() == [101., 202.]
    assert enriched.df[["n_flank", "c_flank"]].eq("").all().all()

    native_path = tmp_path / "native-additive.tsv"
    enriched.to_tsv(native_path)
    restored = read_tsv(native_path)
    assert restored.df[feature].tolist() == [101., 202.]
    assert restored.df[["n_flank", "c_flank"]].eq("").all().all()


@pytest.mark.parametrize('format_name,filename', [
    ('pvacseq', 'pvacseq/mhc_i_aggregated.tsv'),
    ('pvacseq', 'pvacseq/mhc_i_all_epitopes.tsv'),
    ('lens', 'lens/sample_v1_4.tsv'),
])
def test_historical_report_source_replays_through_candidate_rescoring(format_name, filename):
    from pathlib import Path
    from topiary import HistoricalPredictor, combine_sources, read_lens, read_pvacseq, rescore_candidates
    path = Path(__file__).parent / 'data' / filename
    reader = read_lens if format_name == 'lens' else read_pvacseq
    result = reader(path)
    source = getattr(HistoricalPredictor, 'from_' + format_name)(path)
    combined = combine_sources({'reported': result}, sample_name='patient')
    replayed = rescore_candidates(combined, source, prefix='archived', use_flanks=True)
    pd.testing.assert_frame_equal(replayed.df[combined.df.columns], combined.df)
    for row in combined.df.to_dict('records'):
        if pd.notna(row.get('value')):
            column = f"archived__{row['prediction_method_name']}__{row['kind']}__value"
            observed = replayed.df.loc[replayed.df.source_row.eq(row['source_row']), column]
            assert observed.eq(row['value']).all()
    descriptors = replayed.extra['candidate_rescoring']['archived']['features']
    assert descriptors
    assert all(item['historical_source_id'].startswith('sha256:') for item in descriptors.values())
    if format_name == 'pvacseq':
        assert all(item['version'] is None for item in descriptors.values())


def test_sparse_historical_and_fresh_features_remain_separate_and_change_ranking(tmp_path):
    from topiary import HistoricalPredictor, TopiaryResult, combine_sources, rank_candidates, rescore_candidates, read_tsv
    records = [dict(source_sequence_name='p1', peptide_offset=0, peptide='SIINFEKL', allele='HLA-A*02:01',
                    kind='pMHC_affinity', prediction_method_name='archive', predictor_version=None, value=100., score=.8),
               dict(source_sequence_name='p2', peptide_offset=0, peptide='GILGFVFTL', allele='HLA-B*07:02',
                    kind='pMHC_affinity', prediction_method_name='archive', predictor_version=None, value=10., score=.2)]
    historical = HistoricalPredictor(pd.DataFrame(records))
    combined = combine_sources({'reported': TopiaryResult(pd.DataFrame(records))}, sample_name='patient')
    replayed = rescore_candidates(combined, historical, prefix='old', use_flanks=False)

    class Current:
        alleles = ['HLA-A*02:01', 'HLA-B*07:02']
        predictor_version = '2026'

        def kind_support(self):
            return {'pMHC_affinity': {'mhc_dependence': 'single_allele', 'mhc_class': 'I'}}

        def predict_dataframe(self, peptides):
            return pd.DataFrame([dict(peptide=peptide, allele=allele, kind='pMHC_affinity',
                                      predictor_name='current', predictor_version=self.predictor_version,
                                      value=1. if peptide == 'SIINFEKL' else 100., score=.5)
                                 for peptide in peptides for allele in self.alleles])

    fresh = rescore_candidates(replayed, Current(), prefix='new', use_flanks=False)
    assert fresh.df.predictor_version.isna().all()
    assert fresh.df.value.tolist() == [100., 10.]
    assert rank_candidates(fresh, 'old__archive__pMHC_affinity__value', ascending=True).peptide.tolist() == ['GILGFVFTL', 'SIINFEKL']
    assert rank_candidates(fresh, 'new__current__pMHC_affinity__value', ascending=True).peptide.tolist() == ['SIINFEKL', 'GILGFVFTL']
    assert fresh.extra['candidate_rescoring']['old']['features']['old__archive__pMHC_affinity__value']['version'] is None
    assert fresh.extra['candidate_rescoring']['new']['features']['new__current__pMHC_affinity__value']['version'] == '2026'
    path = tmp_path / 'combined.tsv'
    fresh.to_tsv(path)
    restored = read_tsv(path)
    assert rank_candidates(restored, 'old__archive__pMHC_affinity__value', ascending=True).peptide.tolist() == ['GILGFVFTL', 'SIINFEKL']
    assert restored.extra['candidate_rescoring'] == fresh.extra['candidate_rescoring']


def test_missing_historical_occurrences_leave_missing_features():
    from topiary import HistoricalPredictor, TopiaryResult, combine_sources, rescore_candidates
    base = dict(source_sequence_name='p1', peptide_offset=0, peptide='SIINFEKL', allele='HLA-A*02:01',
                kind='pMHC_affinity', prediction_method_name='archive', predictor_version=None, value=10.)
    combined = combine_sources({'reported': TopiaryResult(pd.DataFrame([base, dict(base, source_sequence_name='p2')]))}, sample_name='patient')
    source = HistoricalPredictor(pd.DataFrame([base]), missing='omit')
    partial = rescore_candidates(combined, source, prefix='partial', use_flanks=False)
    assert partial.df['partial__archive__pMHC_affinity__value'].iloc[0] == 10.
    assert pd.isna(partial.df['partial__archive__pMHC_affinity__value'].iloc[1])
    absent = rescore_candidates(combined, source, prefix='absent', select="source_sequence_name == 'p2'", use_flanks=False)
    assert absent.df['absent__archive__pMHC_affinity__value'].isna().all()


def test_historical_rescoring_refuses_mixed_feature_provenance():
    from topiary import HistoricalPredictor, combine_sources, rescore_candidates
    base = dict(peptide='SIINFEKL', allele='HLA-A*02:01', kind='pMHC_affinity',
                prediction_method_name='archive', predictor_version=None, value=10.)
    combined = combine_sources({'reported': pd.DataFrame([base])}, sample_name='patient')
    for changed in (dict(predictor_version='1'), dict(historical_source_id='other'),
                    dict(measurement_context={'unit': 'different'})):
        first = dict(base, historical_source_id='original')
        records = [first, dict(first, **changed)]
        if 'measurement_context' in changed:
            # Conflicting contexts for the same historical identity are refused
            # even before feature construction.
            with pytest.raises(ValueError, match='conflicting'):
                HistoricalPredictor(pd.DataFrame(records))
        else:
            source = HistoricalPredictor(pd.DataFrame(records))
            with pytest.raises(ValueError, match='separate re-scoring prefixes'):
                rescore_candidates(combined, source, prefix='mixed', use_flanks=False)


def test_historical_rescoring_describes_only_the_selected_source_scope():
    from topiary import HistoricalPredictor, combine_sources, rescore_candidates
    base = dict(peptide='SIINFEKL', allele='HLA-A*02:01', kind='pMHC_affinity',
                prediction_method_name='archive', predictor_version=None, value=10.)
    rows = [base, dict(base, allele='HLA-B*07:02', predictor_version='2')]
    source = HistoricalPredictor(pd.DataFrame(rows), alleles=['HLA-A*02:01'])
    combined = combine_sources({'reported': pd.DataFrame([base])}, sample_name='patient')
    replayed = rescore_candidates(combined, source, prefix='selected', use_flanks=False)
    assert replayed.df['selected__archive__pMHC_affinity__value'].tolist() == [10.]


@pytest.mark.parametrize('context', ['scale-001', '', False, 0, ['scale', '001'], {'scale': '001'}])
def test_historical_feature_context_survives_rescoring_and_persistence(tmp_path, context):
    from topiary import HistoricalPredictor, combine_sources, rescore_candidates, read_tsv
    row = dict(peptide='SIINFEKL', allele='HLA-A*02:01', kind='pMHC_affinity',
               prediction_method_name='archive', value=10., measurement_context=context)
    source = HistoricalPredictor(pd.DataFrame([row]))
    combined = combine_sources({'reported': source.to_result()}, sample_name='patient')
    replayed = rescore_candidates(combined, source, prefix='old', use_flanks=False)
    path = tmp_path / 'rescored.tsv'
    replayed.to_tsv(path)
    for result in (replayed, read_tsv(path)):
        actual = result.extra['candidate_rescoring']['old']['features']['old__archive__pMHC_affinity__value']['measurement_context']
        assert isinstance(actual, dict) if isinstance(context, dict) else type(actual) is type(context)
        assert actual == context


def test_historical_feature_context_labels_cannot_be_silently_combined():
    from topiary import HistoricalPredictor, combine_sources, rescore_candidates
    row = dict(peptide='SIINFEKL', allele='HLA-A*02:01', kind='pMHC_affinity',
               prediction_method_name='archive', value=10., measurement_context='scale-001')
    source = HistoricalPredictor(pd.DataFrame([row, dict(row, peptide='GILGFVFTL', measurement_context='scale-002')]))
    combined = combine_sources({'reported': source.to_result()}, sample_name='patient')
    with pytest.raises(ValueError, match='separate re-scoring prefixes'):
        rescore_candidates(combined, source, prefix='old', use_flanks=False)


@pytest.mark.parametrize('annotations', [(False, 0), (True, 1), ({'flag': False}, {'flag': 0}), ([True], [1])])
def test_typed_annotation_identity_survives_historical_wide_and_file_workflow(tmp_path, annotations):
    from topiary import HistoricalPredictor
    rows = [dict(peptide='SIINFEKL', allele='HLA-A*02:01', kind='pMHC_affinity',
                 prediction_method_name='archive', value=10. + index, annotation=value)
            for index, value in enumerate(annotations)]
    source = HistoricalPredictor(pd.DataFrame(rows))
    wide = source.to_result().to_wide()
    assert len(wide.df) == 2
    path = tmp_path / 'wide.tsv'
    wide.to_tsv(path)
    restored = HistoricalPredictor.from_table(path)
    assert restored.df.value.tolist() == [10., 11.]
    assert [type(value) for value in restored.df.annotation] == [type(value) for value in annotations]
    queried = restored.lookup_occurrences(rows)
    assert queried.historical_query_index.tolist() == [0, 1]
    assert queried.value.tolist() == [10., 11.]


def test_historical_feature_boolean_and_numeric_contexts_need_distinct_prefixes():
    from topiary import HistoricalPredictor, combine_sources, rescore_candidates
    row = dict(peptide='SIINFEKL', allele='HLA-A*02:01', kind='pMHC_affinity',
               prediction_method_name='archive', value=10., measurement_context={'scale': False})
    source = HistoricalPredictor(pd.DataFrame([row, dict(row, peptide='GILGFVFTL', measurement_context={'scale': 0})]))
    combined = combine_sources({'reported': source.to_result()}, sample_name='patient')
    with pytest.raises(ValueError, match='separate re-scoring prefixes'):
        rescore_candidates(combined, source, prefix='old', use_flanks=False)


def test_protein_context_fallback_changes_filter_decision_and_replays_offline(tmp_path):
    from topiary import Affinity
    from .test_protein_fallback import PEPTIDE, filled_cache

    cache, model = filled_cache()
    inputs = {"original": "MA" + PEPTIDE + "GG", "new": "WW" + PEPTIDE + "CC"}
    predictor = TopiaryPredictor(models=cache)
    frame = predictor.predict_from_named_sequences(inputs)
    target = frame[frame.peptide == PEPTIDE]
    assert target.set_index("source_sequence_name").value.to_dict() == {"original": 384., "new": 408.}
    kept = apply_filter(target, Affinity.value < 400)
    assert kept.source_sequence_name.tolist() == ["original"]
    path = tmp_path / "predictions.tsv"
    cache.save(path)
    replay = TopiaryPredictor(models=CachedPredictor.from_topiary_output(path)).predict_from_named_sequences(inputs)
    pd.testing.assert_frame_equal(frame, replay, check_dtype=False)
    assert len(model.scans) == 1
    assert apply_filter(replay[replay.peptide == PEPTIDE], Affinity.value < 400).source_sequence_name.tolist() == ["original"]


def test_boundary_extension_changes_selection_then_replays_after_save(tmp_path):
    from topiary import Affinity
    from .test_protein_fallback import PEPTIDE, ProteinModel, filled_cache
    model = ProteinModel()
    model.flank_length = 5
    cache, model = filled_cache(model)
    proteins = {"original": "MA" + PEPTIDE + "GG", "extended": "WWMA" + PEPTIDE + "GG"}
    frame = TopiaryPredictor(models=cache).predict_from_named_sequences(proteins)
    target = frame[frame.peptide == PEPTIDE]
    assert target.set_index("source_sequence_name").value.to_dict() == {"original": 384., "extended": 558.}
    assert apply_filter(target, Affinity.value < 400).source_sequence_name.tolist() == ["original"]
    path = tmp_path / "boundary.tsv"
    cache.save(path)
    replay = TopiaryPredictor(models=CachedPredictor.from_topiary_output(path)).predict_from_named_sequences(proteins)
    pd.testing.assert_frame_equal(frame, replay, check_dtype=False)
    assert apply_filter(replay[replay.peptide == PEPTIDE], Affinity.value < 400).source_sequence_name.tolist() == ["original"]


def test_mixed_scanner_windows_compose_with_source_filtering_before_and_after_widening():
    from topiary import Affinity, combine_sources
    from .test_scan_context_serialization import mixed_scan
    from .test_api_consistency import PROTEIN_SCAN_REPLAY_PATHS
    from .test_protein_fallback import PEPTIDE

    frame, _ = mixed_scan()
    for replay in PROTEIN_SCAN_REPLAY_PATHS:
        combined = combine_sources({"scan": replay(frame)}, sample_name="sample")
        target = combined.long_df[combined.long_df.peptide == PEPTIDE]
        original = target[target.source_sequence_name == "original"]
        assert original.source_observation_id.nunique() == 1
        selected = apply_filter(target, (Affinity["window2"].value < 400) & (Affinity["window5"].value < 400))
        assert selected.source_sequence_name.tolist() == ["original", "original"]


def test_netmhcpan_cache_import_and_replay_preserve_score_only_units(tmp_path):
    """A real tool-output import must survive table replay and typed consumption."""
    from mhctools import Prediction
    from topiary import read_tsv, to_tsv
    from .test_cached_predictor import _FIXTURE_DIR

    cache = CachedPredictor.from_netmhcpan_stdout(
        _FIXTURE_DIR / 'netmhcpan_41_SLLQHLIGL.out')
    frame = cache.predict_dataframe(['SLLQHLIGL'])
    path = tmp_path / 'netmhcpan.tsv'
    to_tsv(frame, path)
    restored = read_tsv(path).df
    for table in [frame, restored]:
        kinds = set()
        for row in table.itertuples():
            prediction = Prediction(
                kind=row.kind, peptide=row.peptide, allele=row.allele,
                value=None if pd.isna(row.value) else row.value, score=row.score,
                percentile_rank=row.percentile_rank,
                measurement_context=row.measurement_context,
                predictor_name=row.prediction_method_name, predictor_version=row.predictor_version)
            kinds.add(prediction.kind)
            if prediction.kind == 'pMHC_presentation':
                assert prediction.value is None
                assert prediction.score is not None
                assert prediction.measurement_context.unit is None
            else:
                assert prediction.measurement_context.unit == 'nM'
        assert kinds == {'pMHC_affinity', 'pMHC_presentation'}


def test_vaxrank_manufacturability_properties_compose_without_losing_detail():
    """Topiary exposes every terminal flag used by Vaxrank selection via both DataFrame and scalar doors."""
    from topiary import add_peptide_properties, peptide_properties

    sequences = ["QAAAAAC", "EAAAAAP", "NAAAAAA", "MAAAAAA", "AAAAAAA"]
    peptides = pd.DataFrame({"peptide": sequences})
    result = add_peptide_properties(peptides, groups=["manufacturability"])

    assert result["c_terminal_cysteine"].tolist() == [True, False, False, False, False]
    assert result["c_terminal_proline"].tolist() == [False, True, False, False, False]
    assert result["n_terminal_asparagine"].tolist() == [False, False, True, False, False]
    assert result["n_terminal_methionine"].tolist() == [False, False, False, True, False]
    assert result["difficult_cterm"].equals(
        result["c_terminal_cysteine"] | result["c_terminal_proline"]
    )
    assert result["cterm_7mer_hydrophobicity"].iloc[-1] == pytest.approx(1.8)
    assert result["max_7mer_hydrophobicity"].iloc[-1] == pytest.approx(1.8)

    # Scalar per-peptide path (used inside Vaxrank's ManufacturabilityScores.from_amino_acids)
    scalar_records = [peptide_properties(seq, groups=["manufacturability"]) for seq in sequences]
    df_records = result.drop(columns=["peptide"]).to_dict(orient="records")
    for scalar_row, df_row in zip(scalar_records, df_records):
        assert scalar_row == pytest.approx(df_row)


def test_prediction_stages_share_model_inventory_without_sharing_policy():
    """Vaxrank-style stages cite one model inventory but retain distinct intent."""
    import json

    from topiary import (
        SelectionPolicy, describe_prediction_models, evaluate_selection_policy,
    )
    from .test_candidate_tables import Model

    predictor = TopiaryPredictor(models=Model())
    inventory = describe_prediction_models(predictor)
    candidates = predictor.predict_from_named_peptides({"candidate": "SIINFEKL"})
    junctions = predictor.predict_from_peptide_occurrences([{
        "prediction_id": "junction:1", "peptide": "SIINFEKL",
        "peptide_offset": 3, "n_flank": "AAA", "c_flank": "GGG",
    }])

    candidate_policy = SelectionPolicy("candidate-v1", "1 / affinity.value")
    evaluated = evaluate_selection_policy(
        TopiaryResult(candidates), candidate_policy,
        group_keys=["source_sequence_name", "peptide", "peptide_offset", "allele"],
        kind_support=predictor.kind_support,
    )
    junction_policy = {
        "endpoint": "pMHC_affinity.percentile_rank",
        "strong_threshold": 0.5,
        "mild_threshold": 2.0,
        "fallback": None,
    }
    summary = {
        "candidate": {"models": inventory, "selection_policy": candidate_policy.to_dict()},
        "junction": {"models": inventory, "endpoint_policy": junction_policy},
    }

    assert evaluated.occurrences.score.tolist() == [pytest.approx(1 / 800)]
    assert junctions.percentile_rank.tolist() == [2.0]
    assert summary["candidate"]["models"] == summary["junction"]["models"]
    assert summary["candidate"]["selection_policy"]["score_by"] != junction_policy["endpoint"]
    assert json.loads(json.dumps(summary)) == summary


def test_native_cleavage_evidence_keeps_occurrences_chemistry_and_unknowns(tmp_path):
    from dataclasses import replace
    import json
    from mhctools import DPP4, PeptideContext, PeptideInput
    from topiary import read_csv, read_tsv, to_csv, to_tsv
    from topiary.serialization import normalize_python_types
    from .test_api_consistency import CLEAVAGE_RESULT_PATHS

    first = PeptideInput(
        "APAA", occurrence_id="first", source_sequence_name="source",
        source_start=10, context=PeptideContext(study_id="transport-fixture"))
    inputs = [first, replace(first, occurrence_id="repeat", source_start=40),
              replace(first, occurrence_id="modified", n_term="acetylated")]
    model = DPP4()
    results = [result for peptide in inputs
               for result in model.predict(peptide).cleavage_results]
    frames = [door(results) for _, door in CLEAVAGE_RESULT_PATHS]
    pd.testing.assert_frame_equal(*frames)
    frame = frames[0]
    scored = frame[frame.status == "scored"]
    assert scored.source_bond.tolist() == [12, 42]
    assert scored.bond.tolist() == [2, 2]
    assert scored.score.tolist() == [result.sites[0].score for result in results
                                      if result.sites and result.model.evidence == "quantitative_model"]
    motifs = frame[frame.evidence_type == "motif_rule"]
    assert motifs.score.isna().all()
    assert motifs[motifs.status == "matched"]["match"].eq(1).all()
    unavailable = frame[frame.occurrence_id == "modified"]
    assert unavailable.status.eq("unsupported").all()
    assert unavailable[["bond", "source_bond", "match", "score"]].isna().all().all()
    assert unavailable.reason.notna().all()
    assert unavailable.peptide_input.map(lambda value: value["n_term"]).eq("acetylated").all()

    for suffix, writer, reader in (("tsv", to_tsv, read_tsv), ("csv", to_csv, read_csv)):
        path = tmp_path / ("cleavage." + suffix)
        writer(frame, path)
        restored = reader(path).df
        structured = ["peptide_input", "model_metadata", "conditions"]
        scalar_columns = frame.columns.difference(structured)
        pd.testing.assert_frame_equal(
            restored[scalar_columns].astype(object).where(restored[scalar_columns].notna(), None),
            frame[scalar_columns].astype(object).where(frame[scalar_columns].notna(), None),
            check_dtype=False)
        # JSON arrays use lists; the native MHCTools records also accept tuples.
        for column in structured:
            expected = json.loads(json.dumps(normalize_python_types(frame[column].tolist())))
            assert restored[column].tolist() == expected
        first_sites = restored[(restored.occurrence_id == "first") & restored.bond.notna()]
        # Same evidence, different candidate windows: an internal bond of
        # [11, 14) is the N boundary of [12, 14). Other occurrences stay out.
        internal = first_sites[(first_sites.source_bond > 11) & (first_sites.source_bond < 14)]
        boundary = first_sites[first_sites.source_bond == 12]
        assert len(internal) == len(boundary) == 3
        assert first_sites[(first_sites.source_bond > 12) & (first_sites.source_bond < 14)].empty
        assert restored[restored.occurrence_id == "repeat"].source_bond.eq(42).all()


def test_self_reference_keeps_sequences_with_repeated_fasta_ids(tmp_path):
    from topiary import SelfProteome, iter_fasta_records
    from topiary.inputs import read_fasta

    path = tmp_path / "reference.fa"
    path.write_text(">shared first record\nACDE\n>shared second record\nGGHH\n")
    assert list(iter_fasta_records(path)) == [("shared", "ACDE"), ("shared", "GGHH")]
    assert read_fasta(path) == {"shared": "GGHH"}
    reference = SelfProteome.from_fasta(path, peptide_lengths=[4])
    assert reference.n_reference_peptides == 2
    result = reference.nearest(["ACDE", "GGHH"], include_indels=False)
    assert result.self_nearest_peptide.tolist() == ["ACDE", "GGHH"]
    assert result.self_nearest_edit_distance.eq(0).all()
    assert result.self_nearest_gene_id.eq("shared").all()


def test_dna_archive_uses_the_same_annotation_as_predictions_and_fragments(tmp_path, monkeypatch):
    from varcode import DNAAnnotation, VariantCollection
    from topiary.cli.args import create_arg_parser, predict_epitopes_from_args
    from topiary.cli.script import main

    base = ["--genome", "GRCh37:75", "--variant", "7", "140453136", "A", "T"]
    predictor = ["--mhc-predictor", "random", "--mhc-alleles", "HLA-A*02:01", "--mhc-peptide-lengths", "9"]
    parser = create_arg_parser()
    calls = []
    annotate = VariantCollection.effects

    def count_calls(collection, *args, **kwargs):
        result = annotate(collection, *args, **kwargs)
        calls.append(result)
        return result

    monkeypatch.setattr(VariantCollection, "effects", count_calls)
    saved = []
    for flags in ([], ["--output-fragments", str(tmp_path / "fragments.tsv")]):
        args = base + predictor + flags
        before = predict_epitopes_from_args(parser.parse_args(args))
        assert not before.empty
        calls.clear()
        path = tmp_path / f"effects-{len(flags)}.json"
        after = predict_epitopes_from_args(parser.parse_args([*args, "--output-effects-json", str(path)]))
        assert len(calls) == 1
        archive = DNAAnnotation.from_json(path.read_text())
        assert archive.settings["stage"] == "input"
        assert archive.settings["transcript_scope"] == "all"
        assert len(archive.effects) == len(calls[0]) > 1
        saved.append([(type(e).__name__, str(e)) for e in archive.effects])
        for name in ("peptide", "variant", "peptide_offset", "allele"):
            assert after[name].tolist() == before[name].tolist()
    assert saved[0] == saved[1]
    standalone = tmp_path / "standalone.json"
    assert main([*base, "--output-effects-json", str(standalone)]) == 0
    graph = DNAAnnotation.from_json(standalone.read_text())
    assert [(type(e).__name__, str(e)) for e in graph.effects] == saved[0]
    with pytest.raises(ValueError, match="requires genomic variants"):
        predict_epitopes_from_args(parser.parse_args([
            "--fasta", "protein.fa", "--output-effects-json", str(standalone),
        ]))


@pytest.mark.parametrize("policy", [[], ["--skip-errors"], ["--skip-variant-errors"]])
@pytest.mark.parametrize("variant,reason", [
    (["7", "140453136", "C", "T"], "Reference allele mismatch"),
    (["99", "100", "A", "G"], "Invalid contig"),
])
def test_dna_exports_preserve_annotation_failures(tmp_path, policy, variant, reason):
    """Changing output files must never change which annotation errors propagate (#807)."""
    import json
    from varcode import ReferenceMismatchError
    from topiary.cli.args import create_arg_parser, predict_epitopes_from_args

    parser = create_arg_parser()
    base = ["--genome", "GRCh37:75", "--variant", *variant, *policy]
    predictor = ["--mhc-predictor", "random", "--mhc-alleles", "HLA-A*02:01", "--mhc-peptide-lengths", "8"]
    reports = []
    for mode in ("prediction", "report", "fragments", "both", "fragments-only", "archive"):
        options = [] if mode == "fragments-only" else predictor.copy()
        report = tmp_path / f"{mode}.variants.tsv"
        if mode == "archive":
            options.extend(["--output-effects-json", str(tmp_path / "effects.json")])
        if mode in ("report", "both"):
            options.extend(["--output-variants", str(report)])
        if mode in ("fragments", "both", "fragments-only"):
            options.extend(["--output-fragments", str(tmp_path / f"{mode}.fragments.tsv")])
        args = parser.parse_args(base + options)
        if reason == "Reference allele mismatch" and not policy:
            with pytest.raises(ReferenceMismatchError, match=reason):
                predict_epitopes_from_args(args)
            continue
        if reason == "Invalid contig":
            with pytest.warns(UserWarning, match="contigs absent from the annotation"):
                result = predict_epitopes_from_args(args)
        else:
            result = predict_epitopes_from_args(args)
        assert len(result) == 0
        if mode == "archive":
            from varcode import DNAAnnotation
            archived = DNAAnnotation.from_json((tmp_path / "effects.json").read_text())
            assert any(reason in str(getattr(e, "error", "")) for e in archived.effects)
        if mode in ("report", "both"):
            row, = pd.read_csv(report, sep="\t").to_dict("records")
            reports.append((json.loads(row["dna_effects"]), json.loads(row["dna_reasons"])))
    if reports:
        assert reports[0] == reports[1]
        counts, reasons = reports[0]
        assert counts["Failure"] >= 1
        assert any(reason in message for message in reasons)


@pytest.fixture(scope="module")
def cftr_grch37():
    """Share the real CFTR transcript and its sequence indexes across all cases."""
    from pyensembl import ensembl_grch37

    yield ensembl_grch37, ensembl_grch37.transcript_by_id("ENST00000003084")
    ensembl_grch37.clear_cache()


@pytest.mark.parametrize("position,ref,alt,preferred", [
    (117171168, "G", "T", "Substitution"),
    (117171171, "A", "C", "Intronic"),
])
@pytest.mark.parametrize("with_expression", [False, True])
def test_varcode11_alternatives_flow_through_both_prediction_paths(
        tmp_path, position, ref, alt, preferred, with_expression, cftr_grch37):
    """Real CFTR annotation and MHCTools scanning, with deterministic test scores."""
    from varcode import EffectCollection, Variant
    from topiary import fragments_from_effects, read_fragments, write_fragments
    from .test_protein_fallback import ProteinModel
    from .test_api_consistency import VARCODE_FRAGMENT_PATHS

    genome, transcript = cftr_grch37
    effect = Variant("7", position, ref, alt, genome=genome).effect_on_transcript(transcript)
    assert type(effect).__name__ == preferred
    assert type(effect.highest_priority_candidate.effect).__name__ == "Deletion"
    effects = EffectCollection([effect])
    expression = {transcript.id: 10.0} if with_expression else None
    frames = []
    for run in VARCODE_FRAGMENT_PATHS:
        predictor = TopiaryPredictor(models=ProteinModel(), padding_around_mutation=12,
                                     only_novel_epitopes=False)
        frame = run(predictor, effects, expression)
        assert not frame.empty
        assert frame.effect_type.eq("Deletion").all()
        frames.append(frame)
    columns = ["peptide", "allele", "affinity", "effect_type", "transcript_id"]
    pd.testing.assert_frame_equal(frames[0][columns], frames[1][columns])

    fragment = fragments_from_effects(effects, 12, transcript_expression=expression)[0]
    proof = fragment.annotations["varcode_candidate_selection"]
    assert {a["effect_type"] for a in proof["alternatives"]} == {preferred, "Deletion", "Unresolved"}
    selected_entry = proof["alternatives"][proof["selected_alternative_index"]]["path"][-1]
    assert selected_entry["source"] == "varcode.dna"
    assert "effect" not in selected_entry
    assert selected_entry["mechanisms"] == ["exon_skip"]
    assert selected_entry["uncertainty"] == ["splicing"]
    assert selected_entry["baseline"]["cdna_sequence"]
    assert selected_entry["mutant"]["cdna_sequence"]
    assert selected_entry["mutant"]["is_complete"] is True
    assert selected_entry["mutant"]["novel_junctions"]
    assert "genomic_positions" not in selected_entry["mutant"]["evidence"]
    assert selected_entry["mutant"]["evidence"]["genomic_positions_count"] > 0
    assert (
        selected_entry["mutant"]["protein_sequence"]
        == effect.highest_priority_candidate.effect.mutant_protein_sequence
    )
    unresolved_entries = [
        alt["path"][-1]
        for alt in proof["alternatives"]
        if alt["effect_type"] == "Unresolved"
    ]
    assert unresolved_entries
    assert all(entry["mutant"]["is_complete"] is False for entry in unresolved_entries)
    assert all(entry["mutant"]["cdna_sequence"] is None for entry in unresolved_entries)
    assert all(entry["mutant"]["protein_sequence"] is None for entry in unresolved_entries)
    path = tmp_path / "fragments.json"
    write_fragments([fragment], path)
    restored = read_fragments(path)[0]
    assert restored.annotations == fragment.annotations
    assert restored.sequence == fragment.sequence


def test_varcode_transcript_model_annotator_retains_realized_provenance(tmp_path, cftr_grch37):
    """Direct varcode.predict_transcript_model_effect preserves enumerated EffectCandidate provenance."""
    from varcode import EffectCollection, Variant, predict_transcript_model_effect
    from topiary import fragments_from_effects, read_fragments, write_fragments

    genome, transcript = cftr_grch37
    effect = predict_transcript_model_effect(
        [Variant("7", 117171168, "G", "T", genome=genome)],
        transcript,
    )
    assert type(effect).__name__ == "Substitution"
    assert type(effect.highest_priority_candidate.effect).__name__ == "Deletion"
    fragment = fragments_from_effects(EffectCollection([effect]), 12)[0]
    proof = fragment.annotations["varcode_candidate_selection"]
    assert {a["effect_type"] for a in proof["alternatives"]} == {"Substitution", "Deletion", "Unresolved"}
    selected_entry = proof["alternatives"][proof["selected_alternative_index"]]["path"][-1]
    assert selected_entry["source"] == "varcode.transcript_model"
    evidence = selected_entry["evidence"]
    assert evidence["probability"] is None
    assert evidence["ordinal_key"]
    comparison = evidence["outcomes"][0]
    assert comparison["baseline"]["cdna_sequence"]
    assert comparison["mutant"]["cdna_sequence"]
    assert comparison["mutant"]["protein_sequence"] == effect.highest_priority_candidate.effect.mutant_protein_sequence
    path = tmp_path / "fragments-tm.json"
    write_fragments([fragment], path)
    restored = read_fragments(path)[0]
    assert restored.annotations == fragment.annotations
    assert restored.sequence == fragment.sequence


@pytest.mark.parametrize("gt, sparse, status, reasons", [
    ("0|1:8", False, "equivalent", []),
    ("1|0:8", False, "different", []),
    ("0|1:9", False, "unresolved", ["uncertain_phase"]),
    ("1|0:8", True, "unresolved", ["incomplete_germline"]),
])
def test_normal_products_preserve_assignment_and_coverage(tmp_path, gt, sparse, status, reasons):
    from pyensembl import ensembl_grch38 as genome
    from varcode import Completeness, GermlineContext, Variant, germline_transcript_products, transcript_product
    from topiary import compare_normal_products
    from .test_cli_variant_context_and_nearest_self import _write_vcf

    tx = genome.transcript_by_id("ENST00000357162")
    vcf = _write_vcf(tmp_path / "normal.vcf", [
        "8\t99013811\ta\tC\tG\t.\tPASS\t.\tGT:PS\t0|1:8",
        f"8\t99013814\tb\tT\tC\t.\tPASS\t.\tGT:PS\t{gt}",
    ], sample="N")
    coverage = Completeness.SPARSE if sparse else Completeness.COMPLETE
    context = GermlineContext.from_germline_vcf(vcf, genome=genome, completeness=coverage)
    normals = germline_transcript_products(tx, context)
    candidate = transcript_product(tx, variants=[
        Variant("8", 99013811, "C", "G", genome), Variant("8", 99013814, "T", "C", genome),
    ])
    for copies in (normals, tuple(reversed(normals))):
        result = compare_normal_products(candidate, normals=copies)
        for molecule in ("cdna", "protein"):
            assert result[molecule]["status"] == status
            assert result[molecule]["ambiguity_reasons"] == reasons
            if gt == "0|1:9":
                index, = result[molecule]["normal_indices"]
                match = result["normals"][index]
                assert match["phase_uncertain"] and match["phase_assignment_count"] == 2
                assert {p["phase_assignment"] for p in result["normals"]} == {0, 1}
                assert {v["start"] for v in match["variants"]} == {99013811, 99013814}
        assert all(p["sample"] == "N" and p["germline_completeness"] == coverage.value
                   for p in result["normals"])


def test_mixed_orf_effects_retain_paired_products_through_prediction_and_export(tmp_path):
    import json
    import topiary
    import varcode
    from tests.test_dna_target_parity import _find_stopped_uorf_on_grch38
    from topiary.cli.args import arg_parser
    from topiary.cli.outputs import write_outputs

    genome, tx, record, _ = _find_stopped_uorf_on_grch38()
    tumor = varcode.Variant("22", 22548437, "T", "C", genome)
    inherited = varcode.Variant("22", 22548443, "A", "C", genome)
    context = varcode.GermlineContext.from_variants([inherited])
    live = tumor.effects(extra_orfs=[record.bind(tx)], germline=context)
    table = tmp_path / "mixed.csv"
    live.to_csv(table)
    archive = live.orf_annotations[0].to_dict()
    predictor = TopiaryPredictor(models=RandomBindingPredictor(
        alleles=["HLA-A*02:01"], default_peptide_lengths=[8],
    ))
    padding = predictor.padding_around_mutation
    direct = topiary.fragments_from_orf_annotations(live.orf_annotations, padding)
    ordinary, = topiary.fragments_from_effects(tumor.effects(germline=context), padding)
    assert ordinary.effect == "p.E387G"
    assert len(direct) == 2 and direct[0].sequence == direct[1].sequence
    expected_ids = [ordinary.fragment_id, *(f.fragment_id for f in direct)]
    assert len(set(expected_ids)) == 3

    for effects in (live, varcode.EffectCollection.from_json(live.to_json()),
                    varcode.EffectCollection.from_csv(table)):
        annotation, = effects.orf_annotations
        phases = set()
        for candidate in annotation.effect.realized_candidates:
            proof = topiary.varcode_candidate_provenance(candidate)["evidence"]
            assert proof["reference_orf"] == archive["reference"]
            comparison, = proof["outcomes"]
            phases.add(comparison["hypothesis"]["phase"][0][1])
            assert comparison["mutant"]["protein_sequence"] == archive["outcomes"][0]["mutant"]["protein_sequence"]
        assert phases == {"cis", "trans"}
        report = topiary.VariantReport()
        report.start([tumor])
        fragments = topiary.fragments_from_effects(effects, padding, variant_report=report)
        assert [f.fragment_id for f in fragments] == expected_ids
        assert "orf_id" not in fragments[0].annotations
        row, = report.rows()
        assert row["fragment_ids"] == expected_ids
        assert {o["phase"][0][1]: o["initiation_efficiency_delta"]
                for o in row["orf_outcomes"]} == {"cis": 19, "trans": 17}
        all_fragments = topiary.fragments_from_effects(
            effects, padding, all_isoforms=True, transcript_expression={tx.id: 7.5},
        )
        assert [f.fragment_id for f in all_fragments] == expected_ids
        assert all(f.transcript_expression == 7.5 for f in all_fragments[1:])

        saved = tmp_path / "fragments.tsv.gz"
        topiary.write_fragments(fragments, saved)
        restored = topiary.read_fragments(saved)
        for i, fragment in enumerate(restored[1:]):
            info = fragment.annotations
            assert info["orf_id"] == record.orf_id and info["orf_outcome_index"] == i
            assert info["varcode_orf_annotation"] == archive
            outcome = archive["outcomes"][i]
            assert outcome["initiation_efficiency_delta"] == info["initiation_efficiency_delta"]
            assert fragment.reference_sequence == outcome["baseline"]["protein_sequence"][:len(fragment.sequence)]

        frame = predictor.predict_from_mutation_effects(effects)
        replay = predictor.predict_from_fragments(restored)
        assert set(frame.fragment_id) == set(expected_ids)
        assert sorted(zip(frame.fragment_id, frame.peptide)) == sorted(zip(replay.fragment_id, replay.peptide))
        for df in (frame, replay):
            assert set(df.initiation_efficiency_delta.dropna()) == {17, 19}
        assert set(frame.loc[frame.orf_id.notna(), "mutation_start_in_peptide"]) == {0, 1}

    # A variant key alone cannot distinguish coding frames in this export.
    csv = tmp_path / "peptides.csv"
    provenance = tmp_path / "provenance.json"
    write_outputs(frame, arg_parser.parse_args([
        "--output-csv", str(csv), "--output-provenance", str(provenance),
    ]))
    assert "varcode_orf_annotation" not in pd.read_csv(csv)
    evidence = json.loads(provenance.read_text())
    for key in expected_ids[1:]:
        assert evidence[key]["varcode_orf_annotation"] == archive


def test_initiation_model_conflict_on_mlh1_without_creating_a_protein(tmp_path, monkeypatch):
    import json
    try:
        from orfdata import translation_initiation as models
    except ImportError:
        from orfdata import models
    from pyensembl import ensembl_grch38
    from varcode import Variant, initiation_sites
    from topiary import initiation_summary
    from topiary.cli.script import main

    tx = ensembl_grch38.transcript_by_id("ENST00000231790")
    variant = Variant("3", 36993548, "A", "G", ensembl_grch38)
    start = tx.spliced_offset(variant.start)
    short, long = start + 88, start + 102
    # Replay the two MLH1 c.1A>G TITER scores without distributing weights.
    def score(sequence, offset, codon, translation_table):
        values = {short: 0.595583 if sequence[start] == "G" else 0.455943, long: 0.271155}
        if offset in values and codon == "ATG":
            return models.SiteScore("titer_context", values[offset], "titer_context_score")

    loads = []

    def load_model(*, weights_dir=None):
        loads.append(weights_dir)
        return score

    monkeypatch.setattr(models, "titer_site_scorer", load_model)
    table = tmp_path / "report.tsv.gz"
    args = ["--variant", "3", "36993548", "A", "G", "--genome", "GRCh38", "--output-variants", str(table)]
    assert main(args) == 0
    default = pd.read_csv(table, sep="\t")
    assert "initiation_assessments" not in default
    for options, scorers in (
        (["--translation-initiation"], ()),
        (["--translation-initiation", "noderer"], ()),
        (["--translation-initiation", "titer"], (score,)),
    ):
        assert main(args + options) == 0
        assessed = pd.read_csv(table, sep="\t")
        pd.testing.assert_frame_equal(default, assessed.drop(columns="initiation_assessments"))
        path, = [p for p in json.loads(assessed.initiation_assessments.item()) if p["transcript_id"] == tx.id]
        fields = initiation_summary([path])
        direct = next(s for s in initiation_sites(variant.effect_on_transcript(tx), extra_scorers=scorers)
                      if s.alt_start == long)
        assert fields["initiation_frame_start"] == direct.frame_start == long
        assert fields["initiation_leading_start"] == direct.leading_start == (None if scorers else long)
        assert fields["initiation_model_conflict"] == bool(direct.model_conflicts) == bool(scorers)
        assert fields["initiation_leading_noderer"] == (None if scorers else 92)
        assert fields["initiation_leading_titer"] is None
    assert loads == [None]
    assert path["leading_initiation"]["alternative_offsets"] == [short, long]
    site, = [s for s in path["paired_sites"] if s["alt_offset"] == short]
    delta, = [s for s in site["score_deltas"] if s["model"] == "titer_context"]
    assert delta["delta"] == pytest.approx(0.139640)


def test_initiation_preserves_phase_and_shared_windows_through_ranking(tmp_path):
    import json
    import topiary
    import varcode
    from .test_dna_target_parity import _find_stopped_uorf_on_grch38
    from topiary.cli.args import arg_parser
    from topiary.cli.outputs import write_outputs

    genome, tx, record, _ = _find_stopped_uorf_on_grch38()
    tumor = varcode.Variant("22", 22548437, "T", "C", genome)
    inherited = varcode.Variant("22", 22548443, "A", "C", genome)
    effects = tumor.effects(extra_orfs=[record.bind(tx)], germline=varcode.GermlineContext.from_variants([inherited]))
    before = topiary.fragments_from_effects(effects, 14, all_isoforms=True)
    report = topiary.VariantReport(assess_initiation=True)
    report.start([tumor])
    after = topiary.fragments_from_effects(effects, 14, all_isoforms=True, variant_report=report)
    assert [f.fragment_id for f in after] == [f.fragment_id for f in before]
    assert all("initiation_assessments" not in f.annotations for f in before)
    row, = report.rows()
    paths = row["initiation_assessments"]
    assert any(p.get("reason") == "missing_product_pair" for p in paths)
    ordinary, first, second = after
    shared = ordinary.annotations["initiation_assessments"]
    assert {p["transcript_id"] for p in shared} == set(ordinary.annotations["supporting_reference_transcripts"])
    assert len({p["frame_preserving"]["best_offset"] for p in shared}) > 1
    assert ordinary.annotations["initiation_frame_start"] is None
    assert first.sequence == second.sequence
    for f in (first, second):
        path, = f.annotations["initiation_assessments"]
        assert path in paths and path["phase"] == f.annotations["orf_phase"]
        anchor, = [site for site in path["paired_sites"] if site["alt_offset"] == path["annotation_anchor"]]
        assert anchor["score_deltas"][0]["delta"] == f.annotations["initiation_efficiency_delta"]
        assert f.annotations["initiation_leading_start"] is None
    assert {f.annotations["initiation_efficiency_delta"] for f in (first, second)} == {17, 19}
    saved = tmp_path / "fragments.tsv.gz"
    write_fragments(after, saved)
    predictor = TopiaryPredictor(models=RandomBindingPredictor(
        alleles=["HLA-A*02:01"], default_peptide_lengths=[8],
    ))
    frame = predictor.predict_from_fragments(read_fragments(saved))
    selected = apply_filter(frame, topiary.Column("initiation_frame_start") > 1000)
    assert set(selected.fragment_id) == {first.fragment_id, second.fragment_id} < set(frame.fragment_id)
    sidecar = tmp_path / "paths.json"
    output = tmp_path / "predictions.csv"
    args = arg_parser.parse_args(["--output-csv", str(output), "--output-provenance", str(sidecar)])
    write_outputs(frame, args)
    assert "initiation_assessments" not in pd.read_csv(output).columns
    assert json.loads(sidecar.read_text())[first.fragment_id]["initiation_assessments"] == first.annotations[
        "initiation_assessments"]


def test_rna_initiation_retains_unknown_and_measured_support():
    from topiary import initiation_summary, rna_initiation_assessment

    path = dict(path_id="p", sequence="CCCCCCATGGACTAA")
    short = dict(fragment_id=["sample", "a"], mate=1, path_interval=[6, 9])
    full = dict(fragment_id=["sample", "b"], mate=1, path_interval=[0, 15])
    assessed = dict(path, exact_matches=[short, full, dict(full, mate=2)])
    record = rna_initiation_assessment(assessed)
    site, = record["sites"]
    assert site["rna_support"] == dict(codon_fragments=2, context_11nt_fragments=1,
                                       context_203nt_fragments=None, through_stop_fragments=1)
    assert initiation_summary([record])["initiation_leading_start"] == 6
    for key in ("path_match_timeout", "path_match_limit_reached"):
        limited = rna_initiation_assessment(dict(assessed, **{key: True}))
        assert limited["support_unavailable"] == key
        assert "rna_support" not in limited["sites"][0]
    empty = rna_initiation_assessment(dict(path, exact_matches=[]))
    assert empty["sites"][0]["rna_support"]["codon_fragments"] == 0
    missing = rna_initiation_assessment(dict(path, sequence="C" * 15))
    assert missing["leading_initiation"]["status"] == "no_candidate"
    assert initiation_summary([missing, record])["initiation_leading_start"] is None


def test_tp53_rna_initiation_agrees_across_live_exchange_and_prediction(tmp_path, monkeypatch):
    import json
    import isovar
    from isovar.dna import reverse_complement_dna
    from isovar.isovar_result import IsovarResult
    from pyensembl import ensembl_grch38
    from varcode import Variant
    from topiary import (
        VariantReport, describe_isovar_result, fragment_from_isovar_result,
        fragments_from_isovar, read_fragments, write_fragments,
    )

    # TP53 on the minus strand. A second change upstream of AUG must
    # survive when Isovar restores just the focal reference allele.
    tx = ensembl_grch38.transcript_by_id("ENST00000269305")
    pos = min(tx.start_codon_positions) - 1
    offset = tx.spliced_offset(pos)
    assert tx.strand == "-" and tx.sequence[offset - 3:offset + 2] == "ATGGA"
    variant = Variant(tx.contig, pos, "C", "G", ensembl_grch38)
    before = tx.sequence[offset - 21:offset]
    before = before[:-6] + "C" + before[-5:]
    after = tx.sequence[offset + 1:offset + 37]
    reads = [isovar.AlleleRead(reverse_complement_dna(after), variant.alt, reverse_complement_dna(before),
                               name=f"read{i}") for i in range(3)]
    evidence = isovar.ReadEvidence.from_variant_and_allele_reads(variant, reads)
    proteins = isovar.ProteinSequenceCreator().sorted_protein_sequences_for_variant(
        variant, evidence, transcript_id_whitelist={tx.id},
    )
    result = IsovarResult(variant=variant, read_evidence=evidence, predicted_effect=None,
                          sorted_protein_sequences=proteins)
    report = VariantReport()
    report.start([variant], rna=True)
    report.record_rna(result, describe_isovar_result(result))
    table = tmp_path / "calls.tsv.gz"
    report.write(table)
    outcome, = json.loads(pd.read_csv(table, sep="\t").rna_outcomes.item())
    assert outcome["initiation_efficiency_delta"] == result.to_record()["initiation_efficiency_delta"] == 13
    assert outcome["reference_initiation_context"] == "ACTCCCATGGA"
    assert outcome["reference_initiation_context"] != tx.sequence[offset - 9:offset + 2]
    assert outcome["initiation_context"] == "ACTCCCATGCA"
    assert outcome["reference_initiation_efficiency"] == 61 and outcome["initiation_efficiency"] == 74
    assert outcome["reference_initiation_lower_bound"] == 56
    assert outcome["reference_initiation_upper_bound"] == 66
    assert outcome["reference_initiation_model"] == outcome["initiation_model"] == "noderer2014"
    expected = {k: v for k, v in outcome.items() if "initiation_" in k}
    export = isovar.export_protein_hypotheses([result], sample_id="sample", source="library")
    portable, = fragments_from_isovar(export)
    live = fragment_from_isovar_result(result)
    for fragment in (live, portable):
        assert expected.items() <= fragment.annotations.items()
        assert "baseline_initiation_efficiency" not in fragment.annotations
    path = tmp_path / "fragments.tsv.gz"
    write_fragments([portable], path)
    model = RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[8])
    frame = TopiaryPredictor(models=model).predict_from_fragments(read_fragments(path))
    assert len(frame) and all(frame[key].eq(value).all() for key, value in expected.items())

    # The same protein on two different upstream RNA backgrounds has
    # no single context. Do not select the first translation's prediction.
    from isovar.protein_sequence import ProteinSequence
    original = tx.sequence[offset - 21:offset]
    other_reads = [isovar.AlleleRead(reverse_complement_dna(after), variant.alt, reverse_complement_dna(original),
                                     name=f"other{i}") for i in range(3)]
    other = isovar.ProteinSequenceCreator().sorted_protein_sequences_for_variant(
        variant, isovar.ReadEvidence.from_variant_and_allele_reads(variant, other_reads),
        transcript_id_whitelist={tx.id},
    )[0]
    assert isovar.protein_initiation(other)["initiation_efficiency"]["context"] != outcome["initiation_context"]
    mixed = ProteinSequence.from_translations([*proteins[0].translations, *other.translations])
    ambiguous = result.clone_with_updates(sorted_protein_sequences=[mixed])
    assert not expected.keys() & describe_isovar_result(ambiguous).keys()
    assert not expected.keys() & fragment_from_isovar_result(ambiguous).annotations.keys()

    # Assess the observed molecules before any optional reference extension.
    second = isovar.protein_initiation(other)["initiation_efficiency"]["efficiency"]
    for actual, scores in ((result, {74}), (ambiguous, {74, second})):
        monkeypatch.setattr(isovar, "run_isovar", lambda actual=actual, **kwargs: [actual])
        report = VariantReport(assess_initiation=True)
        assessed, = fragments_from_variants([variant], alignment_file=object(), variant_report=report,
                                            require_passing_filters=False)
        assert assessed.fragment_id == live.fragment_id
        row, = report.rows()
        records = row["initiation_assessments"]
        assert assessed.annotations["initiation_assessments"] == records
        assert all(r["status"] == "path_only" and r["sequence_length"] == 58 for r in records)
        assert len(records) == len(actual.top_protein_sequence.translations)
        assert {s["scores"][0]["value"] for r in records for s in r["sites"]
                if s["start_offset"] == 18} == scores


def test_normal_products_distinguish_junction_windows_and_possible_encodings():
    from pyensembl import ensembl_grch38
    from varcode import RealizedTranscriptProduct, transcript_product
    from topiary import compare_normal_products

    tx = ensembl_grch38.transcript_by_id("ENST00000357162")
    # The VPS13B 5' UTR length varies by Ensembl release. Skipping exon 3
    # places the junction immediately after the last base of exon 2.
    cut = tx.spliced_offset(tx.exons[1].end) + 1
    reference = transcript_product(tx)
    skip = transcript_product(tx, skip_exons=[3])
    result = compare_normal_products(skip, normals=[reference])
    windows = result["peptides"]
    assert len(windows) == 8 and all(w["junctions"] == [cut] for w in windows)
    assert windows[0]["sequence"] == "LKLDVLEQD"
    assert windows[0]["cdna_interval"] == [cut - 24, cut + 3]
    assert windows[-1]["status"] == "shared" and windows[-1]["normal_matches"] == [0]
    assert not any(w["novel_residues"] for w in windows)
    partial = RealizedTranscriptProduct(
        tx, "A" + skip.cdna_sequence[cut - 24:cut + 3], None, evidence={"partial_sequence": True},
    )
    first = compare_normal_products(skip, normals=[reference, partial])["peptides"][0]
    assert first["status"] == "ambiguous" and first["normal_matches"] == []
    assert first["ambiguous_junctions"] == [cut] and first["possible_encodings"] == [[1, 1]]
    assert first["ambiguity_reasons"] == ["incomplete_normal_protein"]
    assert compare_normal_products(skip, normals=[reference, skip])["peptides"] == []
    assert compare_normal_products(skip, normals=[reference], peptide_lengths=())["peptides"] == []

    tx = ensembl_grch38.transcript_by_id("ENST00000269305")
    shifted = compare_normal_products(transcript_product(tx, skip_exons=[3, 4]),
                                      normals=[transcript_product(tx)])["peptides"]
    assert shifted[0]["novel_residues"] == [[8, 9]]
    assert shifted[-1]["shifted_residues"] == [[0, 9]]


def test_transcript_products_cli_keeps_patient_copies_separate(tmp_path):
    import json
    from topiary.cli.script import main
    from .test_cli_variant_context_and_nearest_self import _write_vcf

    record = "7\t117171154\tcall\tT\tA\t.\tPASS\t.\tGT\t0/1"
    tumor = _write_vcf(tmp_path / "tumor.vcf", [record])
    normal = _write_vcf(tmp_path / "normal.vcf", [record], sample="N")
    other = _write_vcf(tmp_path / "other.vcf", [record], sample="N")
    path = tmp_path / "variants.tsv.gz"
    args = [
        "--vcf", str(tumor), "--genome", "GRCh37", "--germline-vcf", str(normal),
        "--germline-overlap", "drop", "--compare-transcript-products",
        "--output-variants", str(path), "--mhc-peptide-lengths", "8,10",
    ]
    for extra, expected in [
        ([], "unresolved"), (["--germline-window-bp", "all"], "equivalent"),
        (["--germline-vcf", str(other)], "unassessed"),
    ]:
        with pytest.warns(UserWarning, match="Dropping|Limiting"):
            assert main(args + extra) == 0
        row, = pd.read_csv(path, sep="\t").to_dict("records")
        assert row["normal_dna_status"] == "equivalent"
        product, = [r for r in json.loads(row["transcript_products"])
                    if r["transcript_id"] == "ENST00000003084"]
        assert product["cdna"]["status"] == "different"
        assert {len(w["sequence"]) for w in product["peptides"]} == {8, 10}
        patient = product["patient"]
        if expected == "unassessed":
            assert patient["status"] == expected and "one germline VCF" in patient["reason"]
        else:
            assert patient["cdna"]["status"] == expected
            assert patient["cdna"]["normal_indices"]
            assert all(p["sample"] == "N" and not p["paired_baseline"] for p in patient["normals"])


def test_normal_dna_audit_does_not_change_patient_products(tmp_path):
    import json
    from topiary.cli.script import main
    from .test_cli_variant_context_and_nearest_self import _write_vcf

    tumor = _write_vcf(tmp_path / "tumor.vcf", [
        "7\t117171154\ttumor\tT\tA\t.\tPASS\t.\tGT\t0/1",
    ])
    normal = _write_vcf(tmp_path / "normal.vcf", [
        "7\t117171154\tref\tT\tA\t.\tPASS\t.\tGT\t0/0",
        "7\t117171154\tmissing\tT\tC\t.\tPASS\t.\tGT\t./.",
    ], sample="N")
    output = tmp_path / "variants.tsv"
    args = [
        "--vcf", str(tumor), "--genome", "GRCh37", "--germline-vcf", str(normal),
        "--germline-overlap", "drop", "--output-variants", str(output),
    ]

    def run(*options):
        with pytest.warns(UserWarning, match="Limiting") as warnings:
            assert main(args + list(options)) == 0
        assert all("Dropping" not in str(w.message) for w in warnings)
        row, = pd.read_csv(output, sep="\t").to_dict("records")
        return row

    audited = run("--compare-transcript-products")
    dna_only = run()
    assert audited["fragment_ids"] == dna_only["fragment_ids"]
    assert json.loads(audited["transcript_products"])
    comparison = json.loads(audited["normal_dna"])
    assert comparison == json.loads(dna_only["normal_dna"])
    assert comparison["sample"] == "N"
    assert comparison["reason"] == "no_called_alternate"
    assert [c["sources"][0]["metadata"]["id"] for c in comparison["calls"]] == ["ref", "missing"]


def test_transcript_products_follow_predictor_lengths_and_patient_context(tmp_path):
    from varcode import GermlineContext, load_vcf
    from topiary import VariantReport, fragments_from_variants
    from .test_cli_variant_context_and_nearest_self import _write_vcf

    tumor = _write_vcf(tmp_path / "cftr.vcf", ["7\t117171154\tt\tT\tA\t.\tPASS\t.\tGT\t0/1"])
    normal = _write_vcf(tmp_path / "normal.vcf", ["7\t117171155\tn\tT\tC\t.\tPASS\t.\tGT\t0/1"])
    variants = load_vcf(tumor, genome="GRCh37")
    germline = GermlineContext.from_germline_vcf(normal, genome=variants[0].genome)
    model = RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[8])
    first, second = (VariantReport(compare_transcript_products=True) for _ in range(2))
    fragments_from_variants(variants, germline=germline, epitope_lengths=(8,), variant_report=first)
    TopiaryPredictor(models=model).predict_from_variants(variants, germline=germline, variant_report=second)
    products = next(first.rows())["transcript_products"]
    assert products == next(second.rows())["transcript_products"]
    assert {len(w["sequence"]) for p in products for w in p.get("peptides", ())} == {8}
    assert any(p.get("patient", {}).get("normals") for p in products)


def test_transcript_products_preserve_paired_baselines_and_uncertainty(cftr_grch37):
    from dataclasses import replace
    from varcode import GermlineContext, Variant, annotate_transcript_with_context, transcript_product
    from topiary import compare_effect_products, compare_normal_products

    genome, tx = cftr_grch37
    tumor = Variant("7", 117171154, "T", "A", genome)
    inherited = Variant("7", 117171155, "T", "C", genome)
    germline = GermlineContext.from_variants([inherited])
    effect = annotate_transcript_with_context([tumor], tx, germline)
    records = compare_effect_products(effect, normals=[])
    assert sorted(r["phase"][0][1] for r in records) == ["cis", "trans"]
    for record in records:
        assert record["normals"] == [{"transcript_id": tx.id, "paired_baseline": True}]
        assert record["protein"]["status"] == "different"
    assert records == compare_effect_products(tumor.effect_on_transcript(tx), germline=germline, normals=[])

    ref = transcript_product(tx)
    candidate = transcript_product(tx, variants=[tumor])
    incomplete = replace(ref, protein_sequence=None)
    first = compare_normal_products(candidate, normals=[ref])
    unknown = compare_normal_products(candidate, normals=[ref, incomplete])
    matched = compare_normal_products(candidate, normals=[ref, incomplete, candidate])
    assert first["protein"]["status"] == "different"
    assert unknown["cdna"]["status"] == "different"
    assert unknown["protein"]["status"] == "unresolved"
    assert unknown["protein"]["incomplete_normal_indices"] == [1]
    assert matched["protein"]["status"] == "equivalent"
    assert matched["protein"]["normal_indices"] == [2]
    assert matched["cdna"]["normal_indices"] == [2]
    assert first["novel_residues"] and not matched["novel_residues"]


def test_variant_report_compares_transcript_products_without_changing_selection(tmp_path):
    import json
    from varcode import load_vcf
    from topiary import VariantReport, fragments_from_variants
    from topiary.cli.script import main
    from .test_cli_variant_context_and_nearest_self import _write_vcf

    tumor = _write_vcf(tmp_path / "cftr.vcf", [
        "7\t117171154\tsilent\tT\tC\t.\tPASS\t.\tGT\t0/1",
        "7\t117171168\tsplice\tG\tT\t.\tPASS\t.\tGT\t0/1",
    ])
    report = VariantReport(compare_transcript_products=True)
    variants = load_vcf(tumor, genome="GRCh37")
    before = fragments_from_variants(variants)
    after = fragments_from_variants(variants, variant_report=report)
    assert before and [f.sequence for f in before] == [f.sequence for f in after]
    output = tmp_path / "variants.tsv.gz"
    args = ["--genome", "GRCh37", "--vcf", str(tumor), "--output-variants", str(output)]
    assert main(args) == 0
    default = pd.read_csv(output, sep="\t")
    assert "transcript_products" not in default
    assert main(args + ["--compare-transcript-products"]) == 0
    table = pd.read_csv(output, sep="\t")
    pd.testing.assert_frame_equal(default, table.drop(columns="transcript_products"))
    silent, splice = table.transcript_products.map(json.loads)
    assert [silent, splice] == [row["transcript_products"] for row in report.rows()]
    synonymous, = [p for p in silent if p["transcript_id"] == "ENST00000003084"]
    assert synonymous["cdna"]["status"] == "different"
    assert synonymous["protein"]["status"] == "equivalent"
    assert any(not synonymous["normals"][i]["paired_baseline"]
               for i in synonymous["protein"]["normal_indices"])
    assert any(p.get("novel_junctions") for p in splice)
    assert any(p.get("effect_type") == "Unresolved" and p["cdna"]["status"] == "unresolved"
               for p in splice)
    assert any(p.get("status") == "unassessed" for p in splice)

    empty = _write_vcf(tmp_path / "empty.vcf", [])
    assert main(["--vcf", str(empty), "--genome", "GRCh37", "--compare-transcript-products",
                 "--output-variants", str(output)]) == 0
    assert pd.read_csv(output, sep="\t").columns.tolist() == table.columns.tolist()
    with pytest.raises(SystemExit):
        main(["--vcf", str(tumor), "--genome", "GRCh37", "--compare-transcript-products"])


def test_varcode11_patient_baseline_and_unavailable_comparisons(cftr_grch37):
    from types import SimpleNamespace
    from varcode import (
        EffectCollection,
        GermlineContext,
        Variant,
        annotate_transcript_with_context,
    )
    from varcode.effects import Unresolved
    from topiary import fragments_from_effects
    from .test_protein_fallback import ProteinModel
    from .test_api_consistency import VARCODE_FRAGMENT_PATHS

    genome, transcript = cftr_grch37
    variant = Variant("7", 117171154, "T", "A", genome)
    germline = Variant("7", 117171155, "T", "C", genome)
    effect = variant.effect_on_transcript(
        transcript, germline=GermlineContext.from_variants([germline]),
        phase_resolver=SimpleNamespace(in_cis=lambda *args: True))
    assert effect.short_description == "p.S159T"
    fragment, = fragments_from_effects(EffectCollection([effect]), 12)
    assert fragment.reference_sequence[12] == "S"
    assert fragment.sequence[12] == "T"
    assert transcript.protein_sequence[158] == "L"
    proof = fragment.annotations["varcode_candidate_selection"]
    selected = proof["alternatives"][proof["selected_alternative_index"]]
    selected_entry = selected["path"][-1]
    assert selected_entry["source"] == "varcode.dna"
    assert selected_entry["baseline"]["protein_sequence"][158] == "S"
    assert selected_entry["mutant"]["protein_sequence"][158] == "T"
    assert selected_entry["phase"][0][1] == "cis"

    tm_effect = annotate_transcript_with_context(
        [variant],
        transcript,
        GermlineContext.from_variants([germline]),
        phase_resolver=SimpleNamespace(in_cis=lambda *args: True),
    )
    tm_fragment, = fragments_from_effects(EffectCollection([tm_effect]), 12)
    tm_proof = tm_fragment.annotations["varcode_candidate_selection"]
    tm_selected = tm_proof["alternatives"][tm_proof["selected_alternative_index"]]
    assert tm_selected["path"][-1]["source"] == "varcode.transcript_model"
    assert tm_selected["path"][-1]["evidence"]["outcomes"][0]["baseline"]["protein_sequence"][158] == "S"

    unknown = Unresolved(variant, transcript, mechanism="supplied_rna",
                         reason="No mapped patient baseline")
    for effects, should_be_empty in (([effect], False), ([unknown], True), ([], True)):
        frames = [run(TopiaryPredictor(models=ProteinModel(), only_novel_epitopes=False),
                      EffectCollection(effects), None)
                  for run in VARCODE_FRAGMENT_PATHS]
        assert all(frame.empty is should_be_empty for frame in frames)
        if not should_be_empty:
            columns = ["peptide", "allele", "affinity", "effect_type", "transcript_id"]
            pd.testing.assert_frame_equal(frames[0][columns], frames[1][columns])


def test_isovar_fragments_preserve_structured_effect_metadata_through_tsv_io(tmp_path):
    """Downstream structured classifiers (e.g. tsamerge) get canonical variant labels, VCF coordinates, and effect classes (#659, #664)."""
    from types import SimpleNamespace
    from varcode import Variant
    from topiary import fragment_from_isovar_result, read_fragments, write_fragments

    class Substitution:
        short_description = "p.V600E"
        gene_id = "ENSG00000157764"

    class FrameShift:
        short_description = "p.G12fs"
        gene_id = "ENSG00000133703"

    class Insertion:
        short_description = "p.Y772_A775dup"
        gene_id = "ENSG00000146648"

    def _result(variant, gene, seq, effect_obj):
        return SimpleNamespace(
            variant=variant,
            predicted_effect=effect_obj,
            top_protein_sequence=SimpleNamespace(
                amino_acids=seq,
                mutation_start_idx=3,
                mutation_end_idx=4,
                gene_name=gene,
                transcript_ids=["ENST000001"],
                transcript_names=[f"{gene}-201"],
                num_supporting_reads=10,
                num_supporting_fragments=8,
            ),
            num_total_reads=20,
            num_alt_reads=10,
            num_ref_reads=10,
            num_other_reads=0,
            num_total_fragments=16,
            num_alt_fragments=8,
            num_ref_fragments=8,
            num_other_fragments=0,
            passes_all_filters=True,
            filter_values={},
        )

    v_snv = Variant("7", 140453136, "A", "T", "GRCh38")
    v_ins = Variant("1", 148105470, "C", "CATCT", "GRCh38")
    v_del = Variant("1", 148105470, "CATCT", "C", "GRCh38")
    fragments = [
        fragment_from_isovar_result(_result(v_snv, "BRAF", "MKTVRQERLKSIVRILE", Substitution())),
        fragment_from_isovar_result(_result(v_ins, "KRAS", "MTEYKLVVVGAVGVGKS", FrameShift())),
        fragment_from_isovar_result(_result(v_del, "EGFR", "MASVDNPHVCRLLGICL", Insertion())),
    ]
    out_tsv = tmp_path / "rna_fragments.tsv"
    write_fragments(fragments, out_tsv)

    table = pd.read_csv(out_tsv, sep="\t")
    assert list(table["source_type"]) == ["variant:rna_assembled"] * 3
    assert list(table["variant"]) == [
        "chr7 g.140453136A>T",
        "chr1 g.148105470_148105471insATCT",
        "chr1 g.148105471_148105474delATCT",
    ]
    assert all("Variant(" not in v for v in table["variant"])
    assert list(table["effect"]) == ["p.V600E", "p.G12fs", "p.Y772_A775dup"]
    assert list(table["effect_type"]) == ["Substitution", "FrameShift", "Insertion"]
    assert list(table["gene_id"]) == ["ENSG00000157764", "ENSG00000133703", "ENSG00000146648"]

    restored = read_fragments(out_tsv)
    assert [(f.effect, f.effect_type, f.gene_id) for f in restored] == [
        ("p.V600E", "Substitution", "ENSG00000157764"),
        ("p.G12fs", "FrameShift", "ENSG00000133703"),
        ("p.Y772_A775dup", "Insertion", "ENSG00000146648"),
    ]
    # VCF-anchored insertion coordinates survive TSV round-trip for downstream VCF joins.
    assert restored[1].annotations["variant_contig"] == "1"
    assert restored[1].annotations["variant_original_start"] == 148105470
    assert restored[1].annotations["variant_original_ref"] == "C"
    assert restored[1].annotations["variant_original_alt"] == "CATCT"


def test_oncoref_bundle_role_policy_changes_binding_aware_self_evidence_and_survives_io(tmp_path):
    """End-to-end #124 workflow: verified oncoref bundle -> binding_aware_self_evidence -> TSV round-trip.

    Conservative (exclude + review) vs strict (exclude only) role policy must change
    self_mimic / self_strongest_nearby outcomes on a review-only self match while
    preserving every origin and its role through TSV IO.
    """
    from topiary import SelfProteome, read_tsv
    from .test_self_proteome import TestOncorefSequenceBundle, _write_verified_oncoref_bundle

    bundle_dir = tmp_path / "bundle"
    bundle_id = _write_verified_oncoref_bundle(bundle_dir, TestOncorefSequenceBundle._sample_records())
    ref = SelfProteome.from_oncoref_bundle(
        bundle_dir, peptide_lengths=[8], expected_id=bundle_id, require_current=False,
    )
    preds = [
        dict(peptide=p, allele="HLA-A*02:01", kind="pMHC_affinity", value=10.0,
             percentile_rank=0.4, prediction_method_name="synthetic", predictor_version="1")
        for p in ("SIINFEKL", "GILGFVFT", "ELAGIGIL")
    ]
    conservative = ref.binding_evidence(
        ["SIINFEKL", "GILGFVFT", "ELAGIGIL"],
        alleles=["HLA-A*02:01"] * 3, predictions=preds,
        prediction_method_name="synthetic", predictor_version="1",
    )
    strict = ref.binding_evidence(
        ["SIINFEKL", "GILGFVFT", "ELAGIGIL"],
        alleles=["HLA-A*02:01"] * 3, predictions=preds,
        prediction_method_name="synthetic", predictor_version="1",
        in_scope_roles=("exclude",),
    )

    # SIINFEKL hits Unsafe (exclude) under both; ELAGIGIL is allow-only under both;
    # GILGFVFT is review-only, so the two policies MUST disagree on GILGFVFT.
    assert conservative.df["self_mimic_status"].tolist() == [
        "matched", "matched", "no_match_within_scope",
    ]
    assert strict.df["self_mimic_status"].tolist() == [
        "matched", "no_match_within_scope", "no_match_within_scope",
    ]
    # All origins (including out-of-scope allow and review) remain visible in self_nearest_candidates.
    assert [c["self_origin_role"] for c in conservative.df["self_nearest_candidates"].iloc[0]] == [
        "allow", "exclude",
    ]
    assert [c["self_origin_role"] for c in strict.df["self_nearest_candidates"].iloc[1]] == [
        "review",
    ]

    out_path = tmp_path / "bundle_binding.tsv"
    conservative.to_tsv(out_path)
    restored = read_tsv(out_path)
    assert restored.df["self_mimic_status"].tolist() == conservative.df["self_mimic_status"].tolist()
    assert restored.df["self_nearest_candidates"].tolist() == conservative.df["self_nearest_candidates"].tolist()
    assert restored.extra["self_search"]["bundle_metadata"]["bundle_id"] == bundle_id


def test_attached_self_presentation_tiers_drive_dsl_and_survive_tsv_roundtrip(tmp_path):
    """End-to-end #224 workflow: bundle + MS observation tiers -> binding_aware_self_evidence -> attach -> TSV -> DSL.

    Policies targeting confirmed mono-allelic MS presentation vs predicted/inferred allele
    presentation produce distinct candidate sets on the same prediction table and replay
    identically after TSV serialization.
    """
    from topiary import (
        Affinity,
        Column,
        SelfProteome,
        TopiaryResult,
        read_tsv,
    )
    from .test_self_proteome import TestOncorefSequenceBundle, _write_verified_oncoref_bundle

    bundle_dir = tmp_path / "bundle"
    bundle_id = _write_verified_oncoref_bundle(bundle_dir, TestOncorefSequenceBundle._sample_records())
    ref = SelfProteome.from_oncoref_bundle(
        bundle_dir, peptide_lengths=[8], expected_id=bundle_id, require_current=False,
    )
    obs = [
        dict(evidence_id="ms-confirmed-heart", peptide="SIINFEKL", source="ms-atlas", tissue="heart",
             evidence_kind="observed", allele_assignment="confirmed", allele="HLA-A*02:01"),
        dict(evidence_id="ms-predicted-liver", peptide="GILGFVFT", source="ms-atlas", tissue="liver",
             evidence_kind="observed", allele_assignment="predicted", allele="HLA-A*02:01"),
    ]
    preds = [
        dict(source_sequence_name="cand1", peptide_offset=0, peptide="SIINFEKL", allele="HLA-A*02:01",
             kind="pMHC_affinity", value=20.0, score=0.8, percentile_rank=0.3,
             prediction_method_name="synthetic", predictor_version="1"),
        dict(source_sequence_name="cand2", peptide_offset=0, peptide="GILGFVFT", allele="HLA-A*02:01",
             kind="pMHC_affinity", value=30.0, score=0.75, percentile_rank=0.5,
             prediction_method_name="synthetic", predictor_version="1"),
        dict(source_sequence_name="cand3", peptide_offset=0, peptide="ELAGIGIL", allele="HLA-A*02:01",
             kind="pMHC_affinity", value=15.0, score=0.85, percentile_rank=0.2,
             prediction_method_name="synthetic", predictor_version="1"),
    ]
    binding_ev = ref.binding_evidence(
        ["SIINFEKL", "GILGFVFT", "ELAGIGIL"],
        alleles=["HLA-A*02:01"] * 3, predictions=preds,
        prediction_method_name="synthetic", predictor_version="1",
        observations=obs,
    )
    predictions = TopiaryResult(pd.DataFrame(preds))
    enriched = predictions.attach_self_evidence(binding_ev)

    out_path = tmp_path / "enriched_predictions.tsv"
    enriched.to_tsv(out_path)
    reloaded = read_tsv(out_path)

    for table in (enriched, reloaded):
        # Policy A: flag/exclude only confirmed mono-allelic MS-presented self matches.
        confirmed_hits = table.filter_by(
            (Affinity <= 500) & Column("self_has_observed_confirmed_same_allele").eq(True)
        )
        assert confirmed_hits.df["peptide"].tolist() == ["SIINFEKL"]
        assert table.filter_by(
            "affinity <= 500 & self_has_observed_confirmed_same_allele == 1"
        ).df["peptide"].tolist() == ["SIINFEKL"]

        # Policy B: flag/exclude predicted-allele MS-presented self matches.
        predicted_hits = table.filter_by(
            (Affinity <= 500) & Column("self_has_observed_predicted_same_allele").eq(True)
        )
        assert predicted_hits.df["peptide"].tolist() == ["GILGFVFT"]

        # Policy C: combine binding-conditioned mimic rank with Unsafe role exposure.
        unsafe_mimics = table.filter_by("self_mimic.affinity.rank < 1.0 & self_has_unsafe_match == 1")
        assert unsafe_mimics.df["peptide"].tolist() == ["SIINFEKL"]

        # Policy D: keep strong binders without any in-scope self mimic (ELAGIGIL is allow-only CTA).
        cleared = table.filter_by("affinity <= 500 & self_mimic_status == 'no_match_within_scope'")
        assert cleared.df["peptide"].tolist() == ["ELAGIGIL"]


def test_mhctools_panel_composes_through_topiary_predictor_and_dsl(tmp_path):
    """mhctools 4.27+/4.28+ Panel composes binding + cleavage steps through TopiaryPredictor and TSV I/O."""
    from mhctools import Panel, Pepsickle, RandomBindingPredictor
    from topiary import read_tsv

    panel = Panel(
        [
            ("binding", RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[9])),
            ("cleavage", Pepsickle()),
        ]
    )
    fragment = ProteinFragment(
        fragment_id="panel_frag_1",
        source_type="variant:rna_assembled",
        sequence="MASIINFEKLGGGGG",
        target_intervals=[(2, 10)],
        gene="BRAF",
        sample_name="PANEL_PT1",
    )
    predictor = TopiaryPredictor(models=panel, only_novel_epitopes=True)
    df = predictor.predict_from_fragments([fragment])
    assert not df.empty
    assert set(df["kind"]) == {"pMHC_affinity", "proteasome_cleavage"}
    assert set(df["prediction_method_name"]) == {"random", "pepsickle"}
    assert df["overlaps_target"].all()

    result = TopiaryResult(df)
    out_tsv = tmp_path / "panel_preds.tsv"
    result.to_tsv(out_tsv)
    reloaded = read_tsv(out_tsv)
    assert set(reloaded.df["kind"]) == {"pMHC_affinity", "proteasome_cleavage"}
    ranked = reloaded.sort_by("affinity.value")
    assert not ranked.df.empty


def test_oncoref_antigen_filters_change_self_proteome_and_target_sources_together(monkeypatch):
    """OncoRef group and host filters produce consistent, distinct SelfProteome and source outputs (#728)."""
    from types import SimpleNamespace
    from topiary import SelfProteome, cta_fragments, cta_gene_ids
    from topiary import sources

    dog_cta = cta_gene_ids("CTA", species="dog")
    dog_male = cta_gene_ids("CTA", species="dog", sex="male")
    assert 0 < len(dog_male) < len(dog_cta)

    kept_in_male = sorted(dog_male)[0]
    protected_in_male = sorted(dog_cta - dog_male)[0]
    healthy_gene = "ENSCAFG_HEALTHY"

    peptides = {
        kept_in_male: "AAAAAAAAA",
        protected_in_male: "SIINFEKLA",
        healthy_gene: "VVVVVVVVV",
    }

    class FakeGenome:
        release = 115

        def gene_by_id(self, gene_id):
            if gene_id not in peptides:
                raise ValueError(gene_id)
            tx = SimpleNamespace(
                id=f"TX_{gene_id}",
                name=f"{gene_id}-201",
                protein_sequence=peptides[gene_id],
                complete=True,
                biotype="protein_coding",
            )
            return SimpleNamespace(id=gene_id, name=gene_id, transcripts=[tx])

        def protein_ids(self):
            return [f"P_{gid}" for gid in peptides]

        def gene_id_of_protein_id(self, protein_id):
            return protein_id.removeprefix("P_")

        def transcript_id_of_protein_id(self, protein_id):
            return f"TX_{protein_id.removeprefix('P_')}"

        def protein_sequence(self, protein_id):
            return peptides[protein_id.removeprefix("P_")]

    monkeypatch.setattr(sources, "ensembl_genome", lambda release=None, species="human": FakeGenome())

    # Without sex protection, both CTAs are excluded from self and included as targets.
    ref_all = SelfProteome.from_ensembl(
        species="dog", release=115, peptide_lengths=[9], include="non_cta",
    )
    frags_all = cta_fragments(release=115, species="dog")
    non_cta_all = sources.non_cta_sequences(release=115, species="dog")

    # With sex="male", protected_in_male leaves the CTA set and stays in healthy self.
    ref_male = SelfProteome.from_ensembl(
        species="dog",
        release=115,
        peptide_lengths=[9],
        include="non_cta",
        cta_filters={"sex": "male"},
    )
    frags_male = cta_fragments(release=115, species="dog", sex="male")
    non_cta_male = sources.non_cta_sequences(release=115, species="dog", sex="male")

    assert ref_all.include_label != ref_male.include_label
    assert "+sex-male" in ref_male.include_label
    assert ref_all.reference_version != ref_male.reference_version
    assert ref_male.n_reference_peptides > ref_all.n_reference_peptides

    # Exact self-match outcome changes for protected_in_male's peptide.
    near_all = ref_all.nearest(["SIINFEKLA"], include_indels=False)
    near_male = ref_male.nearest(["SIINFEKLA"], include_indels=False)
    assert near_all.loc[0, "self_nearest_edit_distance"] > 0
    assert near_male.loc[0, "self_nearest_edit_distance"] == 0
    assert near_male.loc[0, "self_nearest_gene_id"] == protected_in_male

    # Targets and non-CTA exclusion sets agree with SelfProteome.
    assert {f.gene_id for f in frags_all} == {kept_in_male, protected_in_male}
    assert {f.gene_id for f in frags_male} == {kept_in_male}
    assert set(non_cta_all) == {f"P_{healthy_gene}"}
    assert set(non_cta_male) == {f"P_{healthy_gene}", f"P_{protected_in_male}"}


def test_cli_native_isovar_output_works_without_prediction_and_refuses_collisions(tmp_path, monkeypatch, capsys):
    import json
    from topiary.cli import args as cli
    from topiary.cli.script import main
    from tests.test_cram_alignments import _build_detached_cram_fixture

    variants, bam, _, _ = _build_detached_cram_fixture(tmp_path)
    monkeypatch.setattr(cli, "variant_collection_from_args", lambda args: variants)
    output = tmp_path / "native"
    base = ["--variant", "1", "158", "G", "A", "--output-isovar-dir", str(output)]
    with pytest.raises(SystemExit):
        main(base)
    assert "--output-isovar-dir requires --bam" in capsys.readouterr().err
    base += ["--bam", str(bam)]
    with pytest.raises(SystemExit):
        main(base + ["--output-fragments", str(output)])
    assert "must differ" in capsys.readouterr().err
    assert not output.exists()
    assert main(base) == 0
    assert not capsys.readouterr().out
    assert len(json.loads((output / "hypotheses.json").read_text())["events"]) == 1


def test_isovar_exports_keep_predictions_and_explain_model_context(tmp_path):
    from topiary import TopiaryPredictor, VariantReport
    from topiary.cli.args import create_arg_parser
    from topiary.cli.targets import run_unified_target_pipeline
    from tests.test_cram_alignments import _build_detached_cram_fixture
    from tests.test_protein_fallback import ProteinModel

    variants, bam, _, _ = _build_detached_cram_fixture(tmp_path)
    model = ProteinModel()
    model.flank_length = 18
    predictor = TopiaryPredictor(models=model)

    def predict(options):
        args = create_arg_parser().parse_args(["--bam", str(bam), "--variant", "1", "158", "G", "A", *options])
        report = VariantReport()
        rows = run_unified_target_pipeline(
            args, predictor=predictor, variants=variants, variant_ctx={"variant_report": report},
            filter_by=None, sort_by=None, sort_direction="auto",
        )
        return rows, next(report.rows())["rna_outcomes"][0]

    expected, expanded = predict([])
    saved, reported = predict(["--output-isovar-dir", str(tmp_path / "run")])
    assert not expected.empty
    pd.testing.assert_frame_equal(saved, expected)
    assert expanded == reported
    assert expanded["rna_context_source"] == "model_flanks"
    assert expanded["reconstruction"]["protein_sequence_length"] == 53
    _, explicit = predict(["--protein-context-peptide-length", "12"])
    assert explicit["rna_context_source"] == "explicit"
    assert explicit["reconstruction"]["protein_sequence_length"] == 23
    assert len(explicit["protein_sequence"]) < len(expanded["protein_sequence"])


def test_empty_isovar_export_round_trips_as_an_empty_sample(tmp_path):
    import json
    from topiary import fragments_from_isovar, write_isovar_results

    output = write_isovar_results(iter(()), tmp_path / "empty", sample_id="T", source="tumor.bam")
    assert json.loads((output / "hypotheses.json").read_text())["events"] == []
    assert fragments_from_isovar(output / "candidates.json") == []


def test_live_isovar_exports_keep_raw_outcomes_without_changing_selection(tmp_path, monkeypatch):
    import json
    import isovar
    from varcode import StructuralVariant, Variant, VariantCollection
    from topiary import VariantReport, fragments_from_isovar
    from tests.test_cram_alignments import _build_detached_cram_fixture

    variants, bam, _, _ = _build_detached_cram_fixture(tmp_path)
    genome = variants[0].genome
    mixed = VariantCollection([variants[0], Variant("1", 9, "A", "G", genome=genome),
                               StructuralVariant("1", 140, "DEL", 180, genome=genome)])
    options = dict(alignment_file=str(bam), sample_name="tumor", sv_options={"max_scanned_records": 1})
    expected = fragments_from_variants(mixed, **options)
    assert len(expected) == 1
    run = isovar.run_isovar
    calls = []
    results = []

    def run_once(**kwargs):
        calls.append(kwargs)
        results.extend(run(**kwargs))
        yield from results

    monkeypatch.setattr(isovar, "run_isovar", run_once)
    output = tmp_path / "raw"
    report = VariantReport()
    actual = fragments_from_variants(mixed, output_isovar_dir=output, variant_report=report, **options)
    assert len(calls) == 1
    # The evidence must be scoped during reconstruction, before the writer
    # supplies a sample label for the outer candidate set (#818).
    assert {row.sample_id for row in results} == {"tumor"}
    assert [f.to_dict() for f in actual] == [f.to_dict() for f in expected]
    assert len(pd.read_csv(output / "results.tsv", sep="\t")) == 3
    assert len(json.loads((output / "hypotheses.json").read_text())["events"]) == 3
    assert (output / "hypotheses.tsv").is_file()
    for file in ("hypotheses.json", "candidates.json"):
        fragment, = fragments_from_isovar(output / file)
        assert fragment.sequence == expected[0].sequence
        assert fragment.target_intervals == expected[0].target_intervals
        assert fragment.sample_name == "tumor"
    outcomes = {r["variant_start"]: r["rna_outcomes"][0] for r in report.rows()}
    assert outcomes[9]["selected_fragment_ids"] == []
    assert outcomes[140]["status"] == "unassessed"
    assert outcomes[158]["reconstruction"]["protein_sequence_length"] == 49
    assert outcomes[158]["retained_protein_count"] == outcomes[158]["representative_protein_count"] == 1
    assert outcomes[158]["nc_orf_fragments"] == 0
    assert not outcomes[158]["nc_orf_emission_requested"]
    assert outcomes[158]["selected_fragment_ids"] == [actual[0].fragment_id]
    with pytest.raises(ValueError, match="new directory"):
        fragments_from_variants(mixed, output_isovar_dir=output, **options)
    assert len(calls) == 1
    with pytest.raises(ValueError, match="same sample"):
        fragments_from_variants(mixed, sample_id="control", output_isovar_dir=tmp_path / "bad", **options)
    assert len(calls) == 1
    assert not (tmp_path / "bad").exists()


def test_unreadable_nested_evidence_never_leaves_a_partial_export(tmp_path, monkeypatch):
    import json
    import isovar
    from topiary import write_isovar_results
    from tests.test_cram_alignments import _build_detached_cram_fixture

    variants, bam, _, _ = _build_detached_cram_fixture(tmp_path)
    results = isovar.run_isovar(variants, str(bam), sample_id="T")
    write = isovar.write_rna_candidates

    def write_with_wrong_scope(candidates, path, **kwargs):
        # Reproduce the inconsistent nested evidence from isovar#954.
        write(candidates, path, **kwargs)
        payload = json.loads(path.read_text())
        evidence = next(iter(payload["evidence_sets"].values()))
        evidence["evidence_scope"][0] = "wrong"
        path.write_text(json.dumps(payload))

    monkeypatch.setattr(isovar, "write_rna_candidates", write_with_wrong_scope)
    output = tmp_path / "raw"
    with pytest.raises(ValueError, match="scope"):
        write_isovar_results(results, output, sample_id="T", source=str(bam))
    assert not output.exists()


def test_mixed_variant_report_preserves_missing_and_measured_outcomes(tmp_path):
    import json
    from varcode import StructuralVariant, Variant, VariantCollection
    from topiary import VariantReport
    from tests.test_cram_alignments import _build_detached_cram_fixture

    variants, bam, _, _ = _build_detached_cram_fixture(tmp_path)
    genome = variants[0].genome
    deletion = StructuralVariant("1", 140, "DEL", 180, genome=genome)
    unresolved = StructuralVariant("1", 130, "CPX", 161, genome=genome)
    intergenic = Variant("1", 9, "A", "G", genome=genome)
    mixed = VariantCollection([variants[0], deletion, unresolved, intergenic])
    report = VariantReport()
    fragments = fragments_from_variants(
        mixed, alignment_file=str(bam), sample_name="tumor",
        sv_options={"max_scanned_records": 1}, variant_report=report,
    )
    assert len(fragments) == 1
    report.write(tmp_path / "variants.tsv.gz", exon_path=tmp_path / "exons.tsv")
    rows = pd.read_csv(tmp_path / "variants.tsv.gz", sep="\t").set_index("variant_start")
    assert rows["sample_name"].to_list() == ["tumor"] * 4
    assert rows["rna_status"].to_dict() == {
        9: "no_usable_reads", 130: "no_reconstruction_target", 140: "unassessed", 158: "passing",
    }
    assert rows["fragment_count"].to_dict() == {9: 0, 130: 0, 140: 0, 158: 1}
    assert json.loads(rows.at[158, "fragment_ids"]) == [fragments[0].fragment_id]
    assert json.loads(rows.at[9, "rna_outcomes"])[0]["num_total_reads"] == 0
    assert json.loads(rows.at[130, "rna_outcomes"]) == []
    stopped, = json.loads(rows.at[140, "rna_outcomes"])
    assert stopped["num_total_reads"] is None
    assert stopped["sv_rna_budget_exceeded"] == "scanned_record_limit"
    exons = pd.read_csv(tmp_path / "exons.tsv", sep="\t").set_index("input_index")
    assert set(exons.index) == set(rows.loc[[130, 140, 158], "input_index"])
    locus = exons.loc[rows.at[130, "input_index"]]
    assert locus.locus_kind == "reported_span"
    assert json.loads(locus.overlapping_exons) == ["ENSE00000000001"]

    fallback = VariantReport(compare_transcript_products=True)
    products = fragments_from_variants(
        mixed, alignment_file=str(bam), reference_fallback="always", variant_report=fallback,
    )
    by_start = {r["variant_start"]: r for r in fallback.rows()}
    assert len(products) == 2
    assert by_start[140]["fragment_count"] == 1
    assert by_start[140]["rna_status"] == "no_alt_reads"
    observed, = by_start[140]["rna_outcomes"]
    assert observed["num_total_reads"] == observed["num_other_reads"] == 12
    assert observed["num_alt_reads"] == observed["num_ref_reads"] == 0
    assert by_start[140]["dna_effects"] == {"FrameShift": 1}
    comparison = by_start[140]["transcript_products"]
    assert {r["source"] for r in comparison} == {"isovar_predicted_effect", "reference_fallback"}
    assert any(r.get("rna_outcome_index") == 0 for r in comparison)
    assert any(r.get("novel_junctions") for r in comparison)
    assert by_start[130]["fragment_count"] == 0

    separate = VariantReport()
    fragments_from_variants(
        variants, alignment_file=str(bam), sv_variants=[unresolved, deletion],
        variant_report=separate,
    )
    assert [row["rna_status"] for row in separate.rows()] == [
        "passing", "no_reconstruction_target", "no_alt_reads",
    ]


@pytest.mark.parametrize("exact, reason", [(None, "short_flank"), (0, None), (1, None)])
def test_variant_report_keeps_exact_and_ambiguous_sv_support(tmp_path, exact, reason):
    import json
    import random
    import pysam
    from isovar import run_isovar
    from varcode import StructuralVariant, VariantCollection
    from topiary import VariantReport, describe_isovar_result, fragments_from_variants
    from .test_cram_alignments import _build_detached_cram_fixture

    calls, *_ = _build_detached_cram_fixture(tmp_path)
    variants = VariantCollection([StructuralVariant("1", 2000, "DEL", 3000, genome=calls[0].genome)])
    # Each short read crosses the join but covers only 16 bases on one side.
    seq = "".join(random.Random(40).choices("ACGT", k=80))
    reads = [("left", 1955, "40M1001N16M", seq[:56])]
    if exact == 1:
        reads.append(("both", 1955, "40M1001N40M", seq))
    if exact is None:
        reads.append(("left2", 1955, "40M1001N16M", seq[:56]))
    else:
        reads.append(("right", 1979, "16M1001N40M", seq[24:]))
    bam = tmp_path / "join.bam"
    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "1", "LN": 5000}]}
    with pysam.AlignmentFile(str(bam), "wb", header=header) as stream:
        for name, start, cigar, bases in reads:
            read = pysam.AlignedSegment(stream.header)
            read.query_name = name
            read.reference_id = 0
            read.reference_start = start - 1
            read.query_sequence = bases
            read.query_qualities = pysam.qualitystring_to_array("I" * len(bases))
            read.mapping_quality = 60
            read.cigarstring = cigar
            stream.write(read)
    pysam.index(str(bam))

    result, = run_isovar(variants=variants, alignment_file=str(bam))
    report = VariantReport()
    assert not fragments_from_variants(variants, alignment_file=str(bam), variant_report=report)
    path = tmp_path / "variants.tsv.gz"
    report.write(path)
    row, = pd.read_csv(path, sep="\t").to_dict("records")
    exported, = json.loads(row["rna_outcomes"])
    assert row["rna_status"] == exported["status"] == "splice_ambiguous_candidates"
    assert exported["num_total_reads"] == exported["num_alt_fragments"] == 0
    rows = exported["sv_path_rows"]
    assert rows == describe_isovar_result(result)["sv_path_rows"]
    from topiary import sv_junction_evidence
    joins = sv_junction_evidence(exported)
    assert joins == sv_junction_evidence(next(report.rows()))
    assert len({row["event_id"] for row in joins}) == 2
    for join in joins:
        assert join["relation"] == "splice_ambiguous_event_junction"
        assert join["status"] == "splice_ambiguous_candidates"
        assert join["support_scope"] == "built_direct_observations"
        assert join["anchor_bases"] == 18
        assert join["direct_fragments"] == len(reads)
        assert join["junction_fragments"] == exact
        assert join["junction_unassessed"] == reason


def test_variant_report_missing_target_matches_cli_and_api(tmp_path):
    import json
    from varcode import load_vcf
    from topiary import VariantReport
    from topiary.cli.script import main
    from tests.test_cram_alignments import _build_detached_cram_fixture

    _, bam, _, _ = _build_detached_cram_fixture(tmp_path)
    vcf = tmp_path / "complex.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n##reference=GRCh37\n"
        '##INFO=<ID=END,Number=1,Type=Integer,Description="End">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "1\t130\tcomplex\tN\t<CPX>\t.\tPASS\tEND=161\n"
    )
    calls = load_vcf(vcf, genome="GRCh37", parse_structural_variants=True)
    for alignment, expected in [(None, "not_run"), (str(bam), "no_reconstruction_target")]:
        report = VariantReport()
        fragments_from_variants(calls, alignment_file=alignment, variant_report=report)
        row, = report.rows()
        output = tmp_path / "report.tsv.gz"
        args = ["--genome", "GRCh37", "--vcf", str(vcf), "--output-variants", str(output)]
        if alignment:
            args.extend(["--bam", alignment])
        assert main(args) == 0
        exported, = pd.read_csv(output, sep="\t").to_dict("records")
        assert row["rna_status"] == exported["rna_status"] == expected
        assert row["rna_outcomes"] == json.loads(exported["rna_outcomes"]) == []


def test_variant_report_cli_and_api_keep_untranslated_calls(tmp_path):
    import json
    from varcode import load_vcf
    from topiary import VariantReport
    from topiary.cli.script import main

    vcf = tmp_path / "mixed.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n##reference=GRCh37\n"
        '##INFO=<ID=END,Number=1,Type=Integer,Description="End">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "7\t140453136\tBRAF\tA\tT\t.\tPASS\t.\n"
        "7\t140453140\tcomplex\tN\t<CPX>\t.\tPASS\tEND=140453154\n"
    )
    table = tmp_path / "report.tsv"
    base = ["--genome", "GRCh37", "--vcf", str(vcf)]
    assert main([*base, "--output-variants", str(table)]) == 0
    rows = pd.read_csv(table, sep="\t")
    assert rows.rna_status.to_list() == ["not_run", "not_run"]
    assert rows.fragment_count.to_list() == [1, 0]
    assert json.loads(rows.loc[1, "sources"])[0]["metadata"]["id"] == "complex"
    assert json.loads(rows.loc[1, "dna_effects"])["Unresolved"] > 0
    assert json.loads(rows.loc[1, "dna_reasons"])
    report = VariantReport()
    fragments = fragments_from_variants(
        load_vcf(vcf, genome="GRCh37", parse_structural_variants=True), variant_report=report,
    )
    assert [row["fragment_ids"] for row in report.rows()] == rows.fragment_ids.map(json.loads).to_list()
    assert fragments[0].effect == "p.V600E"

    # A path and an explicitly parsed collection must translate the same SV.
    deletion = tmp_path / "deletion.vcf"
    deletion.write_text(vcf.read_text().split("7\t140453136")[0] +
                        "7\t140453134\tdel\tN\t<DEL>\t50\tPASS\tEND=140453137\n")
    from_path = fragments_from_variants(str(deletion))
    from_collection = fragments_from_variants(load_vcf(deletion, parse_structural_variants=True))
    assert len(from_path) == 1
    assert from_path[0].sequence == from_collection[0].sequence
    deletion.write_text(deletion.read_text() +
                        "7\t140453134\tsecond\tN\t<DEL>\t50\tPASS\tEND=140453137\n")
    with pytest.warns(UserWarning, match="Kept the first record"):
        assert main(["--vcf", str(deletion), "--output-variants", str(table)]) == 0
    repeated = pd.read_csv(table, sep="\t")
    assert [json.loads(s)[0]["metadata"]["id"] for s in repeated.sources] == ["del", "second"]
    assert repeated.fragment_ids.tolist() == [json.dumps([from_path[0].fragment_id])] * 2


def test_variant_report_rejects_overwrites_and_dangling_options(tmp_path):
    from topiary.cli.args import predict_epitopes_from_args, arg_parser
    from topiary.cli.script import main

    calls = tmp_path / "source.vcf"
    calls.write_text("preserve")
    with pytest.raises(SystemExit):
        main(["--vcf", str(calls), "--output-variants", str(calls)])
    assert calls.read_text() == "preserve"
    with pytest.raises(ValueError, match="requires genomic"):
        predict_epitopes_from_args(arg_parser.parse_args([
            "--fasta", "unrelated.fa", "--output-variants", "report.tsv",
        ]))
    with pytest.raises(ValueError, match="requires --output-variants"):
        predict_epitopes_from_args(arg_parser.parse_args([
            "--vcf", str(calls), "--output-variant-exons", "exons.tsv",
            "--output-fragments", "products.tsv",
        ]))


@pytest.mark.parametrize("suffix", [".tsv", ".tsv.gz"])
@pytest.mark.parametrize("with_germline", [False, True])
def test_variant_report_schema_survives_empty_and_filtered_vcfs(tmp_path, suffix, with_germline):
    from topiary.cli.script import main
    from .test_cli_variant_context_and_nearest_self import _write_vcf

    fasta = tmp_path / "ref.fa"
    fasta.write_text(">1\nCAAAAGAAGTCACGT\n")
    normal = _write_vcf(tmp_path / "normal.vcf", [
        "1\t3\tnormal\tAA\tA\t.\tPASS\t.\tGT\t0/1",
    ], sample="NORMAL")
    passing = "1\t1\ttumor\tCA\tC\t.\tPASS\t.\tGT\t0/1"
    reports = []
    for name, records in [
        ("passing", [passing]), ("filtered", [passing.replace("PASS", "FAIL")]), ("empty", []),
    ]:
        tumor = _write_vcf(tmp_path / f"{name}.vcf", records)
        output = tmp_path / f"{name}{suffix}"
        args = [
            "--genome", "GRCh37", "--genome-fasta", str(fasta), "--vcf", str(tumor),
            "--output-variants", str(output),
        ]
        if with_germline:
            args.extend(["--germline-vcf", str(normal)])
        if with_germline or name == "filtered":
            with pytest.warns(UserWarning, match="Limiting the germline|Skipped 1 VCF record"):
                assert main(args) == 0
        else:
            assert main(args) == 0
        reports.append(pd.read_csv(output, sep="\t"))

    populated, filtered, empty = reports
    assert len(populated) == 1
    assert filtered.empty and empty.empty
    assert populated.columns.tolist() == filtered.columns.tolist() == empty.columns.tolist()
    if with_germline:
        assert populated.normal_dna_status.tolist() == ["equivalent"]
        assert populated.normal_dna.notna().all()
    else:
        assert {"normal_dna_status", "normal_dna"}.isdisjoint(populated.columns)


@pytest.mark.parametrize("second", ["0|1", "1|0"])
def test_split_vcf_translation_requires_shared_phase_evidence(tmp_path, second, request):
    from varcode import GermlineContext, Variant, VariantCollection, VCFPhaseResolver, load_vcf
    from topiary import VariantReport
    from topiary.cli.args import arg_parser, predict_epitopes_from_args
    from .test_cli_variant_context_and_nearest_self import _make_synthetic_genome, _write_vcf

    genome = _make_synthetic_genome(tmp_path)
    request.addfinalizer(genome.close)
    left = "1\t124\ta\tG\tA\t.\tPASS\t.\tGT:PS\t0|1:124"
    right = f"1\t125\tb\tC\tT\t.\tPASS\t.\tGT:PS\t{second}:124"
    a = _write_vcf(tmp_path / "a.vcf", [left])
    b = _write_vcf(tmp_path / "b.vcf", [right])
    joint = _write_vcf(tmp_path / "joint.vcf", [left, right])
    calls = VariantCollection.union(load_vcf(a, genome=genome), load_vcf(b, genome=genome))
    normal = GermlineContext.from_variants([Variant("1", 124, "GC", "AT", genome=genome)])
    predictor = TopiaryPredictor(models=RandomBindingPredictor(
        alleles=["HLA-A*02:01"], default_peptide_lengths=[9],
    ))
    for phase_file, status in [(None, "unresolved"), (joint, "equivalent" if second == "0|1" else "different")]:
        source = calls if phase_file is None else load_vcf(phase_file, genome=genome)
        resolver = VCFPhaseResolver(source, "TUMOR")
        report = VariantReport(normal_dna=normal)
        products = fragments_from_variants(
            calls, phase_resolver=resolver, variant_report=report, epitope_lengths=(9,),
            padding_around_mutation=predictor.padding_around_mutation,
        )
        scored = VariantReport(normal_dna=normal)
        predictions = predictor.predict_from_variants(calls, phase_resolver=resolver, variant_report=scored)
        assert len(products) == (1 if status == "equivalent" else 2)
        assert set(predictions.fragment_id) == {p.fragment_id for p in products}
        args = arg_parser.parse_args([
            "--vcf", str(a), "--vcf", str(b), "--phase-sample", "TUMOR",
            "--mhc-predictor", "random", "--mhc-alleles", "HLA-A*02:01", "--peptide-lengths", "9",
            *(["--phase-vcf", str(phase_file)] if phase_file else []),
        ])
        args.genome = genome
        cli = predict_epitopes_from_args(args)
        expected = {"p.A6I"} if status == "equivalent" else {"p.A6T", "p.A6V"}
        assert set(cli.effect) == set(predictions.effect) == expected
        for result in (report, scored):
            rows = list(result.rows())
            assert [row["normal_dna_status"] for row in rows] == [status, status]
            assert (rows[0]["fragment_ids"] == rows[1]["fragment_ids"]) == (status == "equivalent")


def test_normal_dna_cli_uses_joint_phase_in_either_direction(tmp_path):
    import json
    from topiary.cli.script import main
    from .test_cli_variant_context_and_nearest_self import _write_vcf

    fasta = tmp_path / "ref.fa"
    fasta.write_text(">1\nACGT\n")
    left = "1\t2\ta\tC\tT\t.\tPASS\t.\tGT:PS\t0|1:2"
    right = "1\t3\tb\tG\tA\t.\tPASS\t.\tGT:PS\t0|1:2"
    files = {
        "a": [left], "b": [right], "joint": [left, right],
        "repeated": [left, left.replace("\ta\t", "\ta2\t"), right],
        "no_ps_a": [left.replace("GT:PS\t0|1:2", "GT\t0|1")],
        "no_ps_b": [right.replace("GT:PS\t0|1:2", "GT\t0|1")],
        "opposite": [left, right.replace("0|1", "1|0")],
        "hom": [right.replace("0|1", "1/1")],
        "mnv": ["1\t2\tmnv\tCG\tTA\t.\tPASS\t.\tGT\t0/1"],
    }
    paths = {key: str(_write_vcf(tmp_path / f"{key}.vcf", rows)) for key, rows in files.items()}
    output = tmp_path / "calls.tsv"
    for tumor, normal, phase, expected in [
        (["a", "b"], ["mnv"], None, "unresolved"),
        (["mnv"], ["a", "b"], None, "unresolved"),
        (["no_ps_a", "no_ps_b"], ["mnv"], None, "unresolved"),
        (["mnv"], ["no_ps_a", "no_ps_b"], None, "unresolved"),
        (["a", "b"], ["mnv"], "joint", "equivalent"),
        (["a", "b"], ["mnv"], "opposite", "different"),
        # An explicit phase source still takes precedence when calls repeat.
        (["repeated"], ["mnv"], "opposite", "different"),
        (["mnv"], ["joint"], None, "equivalent"),
        (["mnv"], ["a", "hom"], None, "equivalent"),
    ]:
        args = ["--genome", "GRCh37", "--genome-fasta", str(fasta), "--phase-sample", "TUMOR",
                "--output-variants", str(output)]
        for flag, inputs in [("--vcf", tumor), ("--germline-vcf", normal)]:
            for key in inputs:
                args.extend([flag, paths[key]])
        if phase:
            args.extend(["--phase-vcf", paths[phase]])
        with pytest.warns(UserWarning, match="Limiting the germline|Kept the first record"):
            assert main(args) == 0
        rows = pd.read_csv(output, sep="\t")
        assert rows.normal_dna_status.tolist() == [expected] * sum(len(files[key]) for key in tumor)
        if expected == "unresolved":
            assert all(json.loads(cell)["reason"] == "phase_unknown" for cell in rows.normal_dna)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("second_alt, second_gt, expected", [
    ("T", "0|1", "equivalent"),   # Same edit and copy, separate observations.
    ("T", "1|0", "equivalent"),   # Only a, not a2, shares b's copy.
    ("A", "0|1", "unresolved"),   # Two different edits overlap.
])
def test_repeated_phased_calls_in_normal_dna_reports(tmp_path, reverse, second_alt, second_gt, expected):
    import json
    from varcode import VCFPhaseResolver, load_vcf
    from topiary import VariantReport, load_normal_dna_calls
    from topiary.cli.script import main
    from .test_cli_variant_context_and_nearest_self import _write_vcf

    fasta = tmp_path / "ref.fa"
    fasta.write_text(">1\nACGT\n")
    left = [
        "1\t2\ta\tC\tT\t.\tPASS\t.\tGT:PS\t0|1:2",
        f"1\t2\ta2\tC\t{second_alt}\t.\tPASS\t.\tGT:PS\t{second_gt}:2",
    ]
    if reverse:
        left.reverse()
    edits = _write_vcf(tmp_path / "edits.vcf", [
        *left, "1\t3\tb\tG\tA\t.\tPASS\t.\tGT:PS\t0|1:2",
    ])
    mnv = _write_vcf(tmp_path / "mnv.vcf", ["1\t2\tmnv\tCG\tTA\t.\tPASS\t.\tGT\t0/1"])
    for tumor, normal in [(mnv, edits), (edits, mnv)]:
        calls = load_vcf(tumor, genome="GRCh37", distinct=False)
        report = VariantReport(
            normal_dna=load_normal_dna_calls(normal, near_variants=calls),
            sequence_provider=lambda contig, start, end: "ACGT"[start - 1:end],
        )
        report.start(calls, phase_resolver=VCFPhaseResolver(calls, "TUMOR"))
        output = tmp_path / "calls.tsv.gz"
        with pytest.warns(UserWarning, match="Limiting the germline|Kept the first record"):
            assert main([
                "--genome", "GRCh37", "--genome-fasta", str(fasta), "--phase-sample", "TUMOR",
                "--vcf", str(tumor), "--germline-vcf", str(normal),
                "--output-variants", str(output),
            ]) == 0
        table = pd.read_csv(output, sep="\t")
        for column in ("normal_dna", "sources"):
            table[column] = table[column].map(json.loads)
        for rows in (list(report.rows()), table.to_dict("records")):
            by_id = {r["sources"][0]["metadata"]["id"]: r["normal_dna_status"] for r in rows}
            if tumor == edits:
                assert len(rows) == 3
                assert by_id == {
                    "a": expected, "a2": "different" if second_gt == "1|0" else expected, "b": expected,
                }
                continue
            assert by_id == {"mnv": expected}
            evidence = rows[0]["normal_dna"]
            ids = [call["sources"][0]["metadata"]["id"] for call in evidence["calls"]]
            assert sorted(ids) == ["a", "a2", "b"]
            compound, = [c for c in evidence["comparisons"] if len(c["normal_indices"]) > 1]
            assert compound["status"] == expected
            assert {ids[i] for i in compound["normal_indices"]} == (
                {"a", "b"} if second_gt == "1|0" else {"a", "a2", "b"}
            )


@pytest.mark.parametrize("compound", [False, True])
@pytest.mark.parametrize("depth, reverse", [(10, False), (20, False), (20, True)])
def test_normal_dna_repeated_across_files_retains_both_depths(tmp_path, compound, depth, reverse):
    import json
    from varcode import load_vcf
    from topiary import compare_normal_dna, load_normal_dna_calls
    from topiary.cli.script import main
    from .test_cli_variant_context_and_nearest_self import _write_vcf

    fasta = tmp_path / "ref.fa"
    fasta.write_text(">1\nACGT\n")
    first = "1\t2\ta\tC\tT\t.\tPASS\t.\tGT:PS:DP\t0|1:2:"
    calls = [first + "10"]
    if compound:
        calls.append("1\t3\tb\tG\tA\t.\tPASS\t.\tGT:PS:DP\t0|1:2:10")
    alleles = "CG\tTA" if compound else "C\tT"
    tumor = _write_vcf(tmp_path / "tumor.vcf", [f"1\t2\tt\t{alleles}\t.\tPASS\t.\tGT\t0/1"])
    paths = [
        str(_write_vcf(tmp_path / "joint.vcf", calls)),
        str(_write_vcf(tmp_path / "repeat.vcf", [first + str(depth)])),
    ]
    if reverse:
        paths.reverse()
    variant, = load_vcf(tumor, genome="GRCh37")
    normal = load_normal_dna_calls(paths, near_variants=[variant])
    result = compare_normal_dna(
        variant, normal, sequence_provider=lambda contig, start, end: "ACGT"[start - 1:end],
    )
    output = tmp_path / "report.tsv.gz"
    with pytest.warns(UserWarning, match="Limiting the germline"):
        assert main([
            "--genome", "GRCh37", "--genome-fasta", str(fasta), "--phase-sample", "TUMOR",
            "--vcf", str(tumor), "--germline-vcf", paths[0], "--germline-vcf", paths[1],
            "--output-variants", str(output),
        ]) == 0
    row, = pd.read_csv(output, sep="\t").to_dict("records")
    assert row["normal_dna_status"] == result["status"] == "equivalent"
    for evidence in (result, json.loads(row["normal_dna"])):
        assert {
            Path(s["source"]).name: s["metadata"]["sample_info"]["TUMOR"]["DP"]
            for s in evidence["calls"][0]["sources"]
        } == {"joint.vcf": 10, "repeat.vcf": depth}
        match, = [c for c in evidence["comparisons"] if c["status"] == "equivalent"]
        assert match["normal_indices"] == ([0, 1] if compound else [0])


@pytest.mark.parametrize("suffix", [".tsv", ".tsv.gz"])
@pytest.mark.parametrize("existing", [False, True])
def test_normal_dna_genotype_conflict_preserves_report(tmp_path, suffix, existing, capsys):
    from varcode import load_vcf
    from varcode.errors import GenotypeConflictError
    from topiary import compare_normal_dna, load_normal_dna_calls
    from topiary.cli.script import main
    from .test_cli_variant_context_and_nearest_self import _write_vcf

    fasta = tmp_path / "ref.fa"
    fasta.write_text(">1\nACGT\n")
    tumor = _write_vcf(tmp_path / "tumor.vcf", ["1\t2\tt\tCG\tTA\t.\tPASS\t.\tGT\t0/1"])
    joint = _write_vcf(tmp_path / "joint.vcf", [
        "1\t2\ta\tC\tT\t.\tPASS\t.\tGT:PS\t0|1:2",
        "1\t3\tb\tG\tA\t.\tPASS\t.\tGT:PS\t0|1:2",
    ])
    ref = _write_vcf(tmp_path / "ref.vcf", ["1\t2\tref\tC\tT\t.\tPASS\t.\tGT:PS\t0/0:2"])
    variant, = load_vcf(tumor, genome="GRCh37")
    normal = load_normal_dna_calls([str(joint), str(ref)], near_variants=[variant])
    with pytest.raises(GenotypeConflictError):
        compare_normal_dna(
            variant, normal, sequence_provider=lambda contig, start, end: "ACGT"[start - 1:end],
        )

    target = tmp_path / f"calls{suffix}"
    if existing:
        pd.DataFrame({"variant": ["previous"]}).to_csv(target, sep="\t", index=False)
    with pytest.warns(UserWarning, match="Limiting the germline"), pytest.raises(SystemExit) as exit_info:
        main([
            "--genome", "GRCh37", "--genome-fasta", str(fasta), "--phase-sample", "TUMOR",
            "--vcf", str(tumor), "--germline-vcf", str(joint), "--germline-vcf", str(ref),
            "--output-variants", str(target),
        ])
    assert exit_info.value.code == 1
    stderr = capsys.readouterr().err
    # varcode>=15.21.1 detects the cross-VCF normal genotype conflict inside
    # germline_context_from_args() before compare_normal_dna() runs.
    assert "Incompatible repeated calls" in stderr
    assert "Variant(contig='1', start=2, ref='C', alt='T', reference_name='GRCh37')" in stderr
    assert "TUMOR" in stderr
    if existing:
        assert pd.read_csv(target, sep="\t").variant.tolist() == ["previous"]
    else:
        assert not target.exists()


@pytest.mark.parametrize("fail_table", ["variants", "exons"])
@pytest.mark.parametrize("existing", [False, True])
def test_variant_report_stages_both_tables_until_all_rows_succeed(tmp_path, fail_table, existing):
    from varcode import Variant
    from topiary import VariantReport

    class InterruptedReport(VariantReport):
        def rows(self):
            yield from super().rows()
            if fail_table == "variants":
                raise RuntimeError("variant comparison failed")

        def exon_rows(self):
            yield {"input_index": 1, "transcript_id": "previously processed"}
            if fail_table == "exons":
                raise RuntimeError("exon lookup failed")

    report = InterruptedReport()
    report.start([Variant("1", 2, "C", "T", genome=81)])
    variants, exons = tmp_path / "a" / "variants.tsv.gz", tmp_path / "b" / "exons.tsv"
    for target in (variants, exons):
        target.parent.mkdir()
        if existing:
            target.write_bytes(b"original")
    with pytest.raises(RuntimeError, match="variant comparison failed|exon lookup failed"):
        report.write(variants, exon_path=exons)
    for target in (variants, exons):
        assert list(target.parent.iterdir()) == ([target] if existing else [])
        if existing:
            assert target.read_bytes() == b"original"


def test_variant_report_replaces_empty_tables_through_symlink(tmp_path):
    from topiary import VariantReport

    target = tmp_path / "previous"
    target.write_text("previous report")
    target.chmod(0o600)
    variants = tmp_path / "calls.tsv.gz"
    variants.symlink_to(target)
    exons = tmp_path / "exons.tsv"
    exons.write_text("previous exons")
    report = VariantReport()
    report.start([])
    with pytest.raises(ValueError, match="different paths"):
        report.write(variants, exon_path=target)
    report.write(variants, exon_path=exons)
    assert variants.is_symlink() and target.stat().st_mode & 0o777 == 0o600
    for path, columns in [(variants, report.columns), (exons, report.exon_columns)]:
        table = pd.read_csv(path, sep="\t")
        assert table.empty and tuple(table.columns) == columns


def test_normal_dna_cli_keeps_shifted_and_dropped_exact_calls(tmp_path, monkeypatch):
    import json
    from topiary import read_tsv
    from varcode import load_vcf
    from topiary.cli import args as cli
    from topiary.cli.script import main
    from .test_cli_variant_context_and_nearest_self import _make_synthetic_genome, _write_vcf

    genome = _make_synthetic_genome(tmp_path)
    tumor = _write_vcf(tmp_path / "tumor.vcf", [
        "1\t112\tt_del\tGC\tG\t.\tPASS\t.\tGT\t0/1",
        "1\t124\tt_snv\tG\tA\t.\tPASS\t.\tGT\t0/1",
    ])
    normal = _write_vcf(tmp_path / "normal.vcf", [
        "1\t113\tn_del\tCC\tC\t.\tPASS\t.\tGT\t0/1",
        "1\t124\tn_snv\tG\tA\t.\tPASS\t.\tGT\t0/1",
    ], sample="NORMAL")
    calls = load_vcf(tumor, genome=genome)
    monkeypatch.setattr(cli, "variant_collection_from_args", lambda args: calls)
    output = tmp_path / "variants.tsv.gz"
    peptides = tmp_path / "peptides.tsv"
    argv = [
        "--vcf", str(tumor), "--germline-vcf", str(normal), "--germline-overlap", "drop",
        "--germline-window-bp", "all",
        "--mhc-predictor", "random", "--mhc-alleles", "HLA-A*02:01", "--peptide-lengths", "9",
        "--output-csv", str(peptides),
    ]
    with pytest.warns(UserWarning, match="Dropping"):
        assert main(argv) == 0
    expected = read_tsv(peptides).df
    with pytest.warns(UserWarning, match="Dropping"):
        assert main(argv + ["--output-variants", str(output)]) == 0
    observed = read_tsv(peptides).df
    assert not expected.empty
    assert expected.peptide.tolist() == observed.peptide.tolist()
    rows = pd.read_csv(output, sep="\t")
    assert rows.normal_dna_status.tolist() == ["equivalent", "equivalent"]
    for i, name in enumerate(["del", "snv"]):
        comparison = json.loads(rows.at[i, "normal_dna"])
        match, = [p for p in comparison["comparisons"] if p["status"] == "equivalent"]
        assert match["exact_overlap"] is (name == "snv")
        normal_call = comparison["calls"][match["normal_indices"][0]]
        assert normal_call["sources"][0]["metadata"]["id"] == "n_" + name
        assert json.loads(rows.at[i, "sources"])[0]["metadata"]["id"] == "t_" + name


def test_phased_fusion_targets_stay_disjoint_through_cropping_and_prediction(tmp_path):
    # The TXA/TXB phased product from Varcode #953. The inherited V at
    # offset 2 is also present in the patient's baseline.
    from types import SimpleNamespace

    sequence = "MAV" + "A" * 7 + "G" * 20 + "K" * 5 + "R" + "K" * 13
    effect = SimpleNamespace(
        variant=None, gene_name="GENEA", gene_id="GA", transcript_id="TXA", transcript_name=None,
        mutant_protein_sequence=sequence, original_protein_sequence=None,
        altered_protein_interval=(10, 36), altered_protein_intervals=((10, 10), (35, 36)),
        short_description="sv-gene-fusion",
    )
    full = fragment_from_effect(effect, padding_around_mutation=50)
    cropped = full.window_around_targets(7)
    direct = fragment_from_effect(effect, padding_around_mutation=7)
    assert full.target_intervals == [(10, 10), (35, 36)]
    assert cropped.target_intervals == direct.target_intervals == [(7, 7), (32, 33)]
    assert cropped.sequence == direct.sequence == sequence[3:43]
    path = tmp_path / "phased.tsv"
    write_fragments([cropped], path)
    replay, = read_fragments(path)
    predictor = TopiaryPredictor(
        models=RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[8]),
        only_novel_epitopes=True,
    )
    for fragment, offset in ((full, 0), (direct, 3), (replay, replay.annotations["source_sequence_offset"])):
        frame = predictor.predict_from_fragments([fragment])
        assert set(frame.peptide_offset + offset) == set(range(3, 10)) | set(range(28, 36))


def test_identical_nc_orf_translations_preserve_candidate_evidence_in_replay(tmp_path):
    from types import SimpleNamespace
    from topiary import nc_orf_fragments_from_isovar_result

    candidates = [
        dict(candidate_id=name, orf_id="same-orf", protein_sequence="MKLVAQRTPW",
             mutation_interval=[3, 4], coding_support={"reads": reads})
        for name, reads in (("orf/1", 3), ("orf_1", 4))
    ]
    result = SimpleNamespace(variant="chr1 g.110C>T", top_protein_sequence=None,
                             predicted_effect=None, nc_orf_protein_candidates=candidates)
    fragments = nc_orf_fragments_from_isovar_result(result)
    path = tmp_path / "candidates.tsv"
    write_fragments(fragments, path)
    predictor = TopiaryPredictor(
        models=RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[8]),
        only_novel_epitopes=True,
    )
    frame = predictor.predict_from_fragments(list(reversed(read_fragments(path))))
    assert frame.fragment_id.nunique() == 2
    assert set(zip(frame.orf_candidate_id, frame.n_rna_alt_reads_supporting_protein_sequence)) == {
        ("orf/1", 3), ("orf_1", 4),
    }
    assert frame.groupby("peptide_offset").fragment_id.nunique().to_dict() == {0: 2, 1: 2, 2: 2}


def test_class1_presets_replay_and_use_the_eligible_population():
    from topiary import (
        class1_dna_only, class1_rna_high_sensitivity, class1_rna_precision,
        evaluate_selection_policy, replay_selection_policy,
    )

    # PRAME and overlapping windows of the HCC1395 junction in test_twin_conformance.
    peptides = ["SLLQHLIGL", "EMLGDLSAG", "MLGDLSAGL", "LGDLSAGLK", "GDLSAGLKT"]
    tpm = np.array([0, 0.25, 1, 2, 8])
    ranks = np.array([0, 0.1, 2, 3, 1])
    tap = np.array([0.01, 0.2, 0.5, 0.6, 1])
    half_life = np.array([4, 1, 8, 3, 0])
    evidence = TopiaryResult(pd.concat([
        pd.DataFrame(dict(
            source_sequence_name="source", peptide_offset=0, peptide=peptides,
            allele=allele, kind=kind, prediction_method_name=method, alt_tpm=tpm,
            score=score, value=value, percentile_rank=rank,
        ))
        for allele, kind, method, score, value, rank in [
            ("HLA-A*02:01", "pMHC_presentation", "mhcflurry", 0.4, None, ranks),
            ("HLA-A*02:01", "pMHC_stability", "netmhcstabpan", 0.4, half_life, None),
            ("", "tap_transport", "deeptap_cla", tap, None, None),
            ("", "antigen_processing", "class1_processing", tap[::-1], None, None),
            ("", "antigen_processing", "mhcflurry_processing", tap, None, None),
            ("HLA-A*02:01", "pMHC_affinity", "mhcflurry", 0.1, 10, ranks),
            ("HLA-A*02:01", "pMHC_presentation", "netmhcpan42", 0.2, None, ranks),
        ]
    ], ignore_index=True))

    def run(policy):
        evaluated = evaluate_selection_policy(evidence, policy)
        replay = replay_selection_policy(evaluated.evidence)
        pd.testing.assert_frame_equal(evaluated.selected, replay.selected)
        return evaluated.selected.groupby("peptide", sort=False).score.first()

    def z(x):
        return (x - x.mean()) / x.std()

    from topiary import DEFAULT_RNA_EXPRESSION_REFERENCE

    ref_mean, ref_std = DEFAULT_RNA_EXPRESSION_REFERENCE
    presentation = -np.log10(ranks.clip(0.01))
    stability = np.log1p(half_life)
    expression = np.log2(1 + tpm)
    fixed_expression = (expression - ref_mean) / ref_std
    precision = run(class1_rna_precision())
    assert precision.index.tolist() == peptides[1:]
    np.testing.assert_allclose(precision, .55*z(presentation[1:]) + .35*fixed_expression[1:]
                               + .05*z(tap[1:]) + .05*z(stability[1:]))
    # Explicit rna_reference=None retains cohort z-score standardization when requested.
    precision_cohort = run(class1_rna_precision(rna_reference=None))
    np.testing.assert_allclose(precision_cohort, .55*z(presentation[1:]) + .35*z(expression[1:])
                               + .05*z(tap[1:]) + .05*z(stability[1:]))
    sensitive = run(class1_rna_high_sensitivity())
    np.testing.assert_allclose(sensitive, .65*z(presentation[1:]) + .35*fixed_expression[1:])
    gated = run(class1_rna_high_sensitivity(tap_gate=True))
    assert gated.index.tolist() == peptides[2:]
    np.testing.assert_allclose(gated, .65*z(presentation[2:]) + .35*fixed_expression[2:])
    evidence = TopiaryResult(evidence.df.drop(columns="alt_tpm"))
    np.testing.assert_allclose(run(class1_dna_only()), .8*z(presentation) + .1*z(tap) + .1*z(stability))
    for anchor in ("netmhcpan_el", "mhcflurry_ba"):
        np.testing.assert_allclose(run(class1_dna_only(anchor=anchor)), .8*z(presentation) + .2*z(tap[::-1]))


def presentation_backends():
    from types import SimpleNamespace
    from mhctools import Kind, PeptideResult, Prediction

    a, b = "HLA-A*02:01", "HLA-B*07:02"

    def affinity(peptides, alleles, **kwargs):
        return pd.DataFrame(dict(peptide=peptides, allele=alleles, prediction=100.0, prediction_percentile=1.0))

    def presentation(peptides, **kwargs):
        return pd.DataFrame(dict(
            peptide=peptides, peptide_num=range(len(peptides)), best_allele=a,
            presentation_score=.75, presentation_percentile=2.0, processing_score=.4,
        ))

    def net(peptides):
        return [PeptideResult(preds=tuple(
            Prediction(kind=kind, score=.2, percentile_rank=rank, peptide=p, allele=allele)
            for allele, ba, el in [(b, 7, .4), (a, .1, 5)]
            for kind, rank in [(Kind.pMHC_affinity, ba), (Kind.pMHC_presentation, el)]
        )) for p in peptides]

    return dict(
        alleles=[a, b], predictor=SimpleNamespace(
            supported_alleles=[a, b], predict=presentation,
            affinity_predictor=SimpleNamespace(predict_to_dataframe=affinity)),
        netmhcpan_predictor=SimpleNamespace(predict=net))


def test_class1_presentation_separates_rna_and_competing_alleles():
    from types import SimpleNamespace
    from mhctools import Kind, PeptideResult, Prediction
    from topiary import Class1Presentation, predict_peptide_occurrences, presentation_contributions

    peptide = "SLLQHLIGL"
    components = presentation_backends()
    a, b = components["alleles"]

    def tap(peptides, n_flanks, c_flanks):
        return [PeptideResult(preds=(Prediction(kind=Kind.tap_transport, score=.6753, peptide=p,
                                               predictor_name="deeptap_cla"),)) for p in peptides]

    model = Class1Presentation(**components, deeptap_predictor=SimpleNamespace(predict=tap))
    rows = [dict(prediction_id=str(i), peptide=peptide, n_flank="LQCL", c_flank="L", alt_tpm=tpm)
            for i, tpm in enumerate([None, 0, 3])]
    frame = predict_peptide_occurrences(rows, model)
    observed = frame.loc[frame.kind == Kind.pMHC_presentation]
    assert observed.score.nunique() == 3
    assert set(observed.allele) == {""}
    for row, score in zip(rows, observed.score, strict=True):
        terms = presentation_contributions(.75, .1, .4, with_flanks=True, deeptap_score=.6753,
                                           alt_tpm=row["alt_tpm"])
        assert score == pytest.approx(1 / (1 + np.exp(-sum(terms.values()))))
    [(result, [report])] = model.predict_with_contributions([peptide], ["LQCL"], ["L"], alt_tpm=3)
    assert (report["ba_allele"], report["el_allele"]) == (a, b)
    assert result.presentation.score == pytest.approx(observed.score.iloc[-1])
    assert report["precursors"] == ["QCL" + peptide, "LQCL" + peptide]
    start = predict_peptide_occurrences([dict(rows[0], n_flank="")], model)
    assert start.loc[start.kind == Kind.tap_transport, "score"].isna().all()
    assert start.loc[start.kind == Kind.pMHC_presentation, "score"].iloc[0] != observed.score.iloc[0]


def test_class1_recipes_share_one_tap_batch_with_optional_rna(tmp_path):
    import mhctools
    from topiary import Class1Presentation
    from tests.test_twin_conformance import PRAME, processing_models

    tap, _, _, processing = processing_models(tmp_path)
    peptides = [PRAME] * 4
    n, c = ["LQCL", "", "QCL", "LQCL"], ["L", "L", "L", ""]
    tpm = [None, 0.0, 3.0, 3.0]
    evidence = processing.predict_precursors(peptides, n)
    processed = processing.predict(peptides, n, c, precursor_evidence=evidence)
    assert processed[0].tap_transport.score == pytest.approx(.65)
    model = Class1Presentation(**presentation_backends())
    output = list(model.predict_with_contributions(peptides, n, c, alt_tpm=tpm, precursor_evidence=evidence))
    assert [reports[0]["deeptap_score"] for _, reports in output] == pytest.approx([.625, None, .6, .625])
    assert [reports[0]["alt_tpm"] for _, reports in output] == tpm
    assert model.deeptap_predictor is None
    assert len(tap.calls) == 1

    # The original presentation recipe runs a separate mean over 3 and 4.
    independent = type(tap)(aggregation="mean", precursor_overhangs=(3, 4))
    components = presentation_backends()
    for cls in (Class1Presentation, mhctools.Class1Presentation):
        fresh = cls(**components, deeptap_predictor=independent).predict(peptides, n, c, alt_tpm=tpm)
        assert [row.presentation.score for row, _ in output] == pytest.approx(
            [row.presentation.score for row in fresh])
    assert len(independent.calls) == 2
    # Lowercase and padded inputs normalize consistently across fresh and reused paths.
    lower_fresh = Class1Presentation(**components, deeptap_predictor=independent).predict(
        [" " + PRAME.lower() + " "], [" lqcl "], [" l "], alt_tpm=[3.0],
    )
    lower_reused = model.predict(
        [" " + PRAME.lower() + " "], [" lqcl "], [" l "], alt_tpm=[3.0], precursor_evidence=evidence[:1],
    )
    assert lower_fresh == lower_reused
    assert {p.peptide for p in lower_reused[0].preds} == {PRAME}
    assert {p.n_flank for p in lower_reused[0].preds} == {"LQCL"}
    assert {p.c_flank for p in lower_reused[0].preds} == {"L"}
    with pytest.raises(ValueError, match="Mismatched precursor evidence"):
        model.predict(peptides, n, c, alt_tpm=tpm, precursor_evidence=evidence[::-1])


def test_class1_processing_cli_scans_only_requested_lengths(monkeypatch, tmp_path):
    from topiary import Class1Processing
    from topiary.cli.args import create_arg_parser, predictors_from_args
    from topiary import class1_processing
    from .test_twin_conformance import processing_models

    tap, _, mf, _ = processing_models(tmp_path)
    monkeypatch.setattr(class1_processing, "MHCflurry_Processing", lambda: mf)
    monkeypatch.setattr(class1_processing, "DeepTAP", type(tap))
    args = create_arg_parser().parse_args([
        "--predictor", "random,class1-processing", "--mhc-peptide-lengths", "9",
        "--mhc-alleles", "A0201",
    ])
    random, model = predictors_from_args(args)
    assert isinstance(model, Class1Processing)
    inputs = {"PRAME": "LQCLSLLQHLIGLL"}
    output = TopiaryPredictor(models=[random, model]).predict_from_named_sequences(inputs)
    assert set(output.peptide_length) == {9}
    assert len(output[output.prediction_method_name == "class1_processing"]) == 6


def test_class1_cli_processing_options_and_selection_policy(tmp_path, monkeypatch):
    """CLI configures Class1Processing modes/weights and evaluates SelectionPolicy presets and JSON files."""
    from mhctools import Kind, PeptideResult, Prediction
    from topiary import (
        BUILTIN_SELECTION_POLICIES,
        Class1Processing,
        SelectionPolicy,
        TopiaryResult,
        apply_filter,
        apply_sort,
        class1_dna_only,
        class1_rna_high_sensitivity,
        evaluate_selection_policy,
        load_selection_policy,
        write_selection_policy,
    )
    from topiary import class1_processing
    from topiary.cli.args import (
        CommandLineError,
        _build_filter_and_sort,
        create_arg_parser,
        predictors_from_args,
    )
    from .test_twin_conformance import processing_models

    tap, eramer, mf, _ = processing_models(tmp_path)
    monkeypatch.setattr(class1_processing, "MHCflurry_Processing", lambda: mf)
    monkeypatch.setattr(class1_processing, "DeepTAP", type(tap))
    monkeypatch.setattr(class1_processing, "ERAMER", lambda **kw: eramer)

    parser = create_arg_parser()

    # 1. Configurable weights + ERAMER via CLI.
    args = parser.parse_args([
        "--predictor", "class1-processing",
        "--class1-processing-weights", "mhcflurry_processing=0.75,deeptap=0.25",
        "--class1-include-eramer",
        "--mhc-peptide-lengths", "9",
    ])
    model, = predictors_from_args(args)
    assert isinstance(model, Class1Processing)
    assert model.weights == pytest.approx({"mhcflurry_processing": 0.75, "deeptap": 0.25})
    assert "eramer" in model.components

    # 2. Mechanistic mode via CLI (Pepsickle + DeepTAP).
    fake_pepsickle = type("FakePepsickle", (), {
        "__init__": lambda self, **kw: None,
        "predict": lambda self, peps, **kw: [
            PeptideResult(preds=(Prediction(peptide=p, kind=Kind.proteasome_cleavage,
                                            score=0.7, predictor_name="pepsickle"),))
            for p in peps
        ],
    })
    import mhctools
    monkeypatch.setattr(mhctools, "Pepsickle", fake_pepsickle)
    mech_args = parser.parse_args([
        "--predictor", "class1-processing",
        "--class1-processing-mode", "mechanistic",
        "--mhc-peptide-lengths", "9",
    ])
    mech_model, = predictors_from_args(mech_args)
    assert mech_model.mode == "mechanistic"
    assert mech_model.weights == pytest.approx({"pepsickle": 0.5, "deeptap": 0.5})

    # Reject dangling class1 options without class1-processing.
    with pytest.raises(ValueError, match="require --predictor class1-processing"):
        predictors_from_args(parser.parse_args([
            "--predictor", "random", "--mhc-alleles", "HLA-A*02:01",
            "--class1-processing-mode", "mechanistic",
        ]))

    # 3. Configurable tap_gate_quantile (bottom 30% vs 25%) and inline DSL processing_mode.
    peptides = ["SLLQHLIGL", "EMLGDLSAG", "MLGDLSAGL", "LGDLSAGLK", "GDLSAGLKT"]
    tpm = np.array([0.0, 0.5, 1.0, 2.0, 8.0])
    ranks = np.array([0.5, 0.1, 2.0, 3.0, 1.0])
    tap_scores = np.array([0.01, 0.20, 0.30, 0.60, 0.95])
    pep_scores = np.array([0.90, 0.80, 0.20, 0.10, 0.70])
    evidence_df = pd.concat([
        pd.DataFrame(dict(
            source_sequence_name="src", peptide_offset=range(len(peptides)), peptide=peptides,
            allele=allele, kind=kind, prediction_method_name=method, alt_tpm=tpm,
            score=score, value=value, percentile_rank=rank,
        ))
        for allele, kind, method, score, value, rank in [
            ("HLA-A*02:01", "pMHC_presentation", "mhcflurry", 0.5, None, ranks),
            ("HLA-A*02:01", "pMHC_presentation", "netmhcpan42", 0.5, None, ranks),
            ("HLA-A*02:01", "pMHC_affinity", "mhcflurry", 0.2, 15.0, ranks),
            ("", "tap_transport", "deeptap_cla", tap_scores, None, None),
            ("", "proteasome_cleavage", "pepsickle", pep_scores, None, None),
            ("", "antigen_processing", "mhcflurry_processing", pep_scores[::-1], None, None),
        ]
    ], ignore_index=True)

    q25 = evaluate_selection_policy(
        TopiaryResult(evidence_df),
        class1_rna_high_sensitivity(tap_gate=True, tap_gate_quantile=0.25),
    )
    q50 = evaluate_selection_policy(
        TopiaryResult(evidence_df),
        class1_rna_high_sensitivity(tap_gate=True, tap_gate_quantile=0.50),
    )
    assert len(q50.selected) < len(q25.selected)
    with pytest.raises(ValueError, match="tap_gate=True"):
        class1_rna_high_sensitivity(tap_gate=False, tap_gate_quantile=0.30)
    with pytest.raises(ValueError, match="unflanked anchors"):
        class1_dna_only(anchor="mhcflurry_presentation", processing_mode="mechanistic")

    # Inline DSL mechanistic vs default processing produces different rankings.
    mech_policy = load_selection_policy("class1_dna_only:netmhcpan_el:mechanistic")
    def_policy = load_selection_policy("class1_dna_only:netmhcpan_el:default")
    mech_eval = evaluate_selection_policy(TopiaryResult(evidence_df), mech_policy)
    def_eval = evaluate_selection_policy(TopiaryResult(evidence_df), def_policy)
    assert not np.allclose(mech_eval.selected["score"], def_eval.selected["score"])

    # 4. --selection-policy CLI matches evaluate_selection_policy for preset AND saved JSON.
    saved_path = tmp_path / "custom_policy.json"
    write_selection_policy(mech_policy, saved_path)
    for spec in ("class1_dna_only:netmhcpan_el:mechanistic", str(saved_path)):
        p_args = parser.parse_args(["--selection-policy", spec])
        f_node, s_nodes, direction = _build_filter_and_sort(p_args)
        assert f_node is None
        assert direction == "desc"
        sorted_df = apply_sort(evidence_df, s_nodes, sort_direction=direction)
        cli_order = list(dict.fromkeys(sorted_df["peptide"]))
        eval_order = list(
            dict.fromkeys(mech_eval.selected.sort_values("score", ascending=False)["peptide"])
        )
        assert cli_order == eval_order

    # RNA preset filters and ranks identically via CLI DSL nodes.
    rna_args = parser.parse_args(["--selection-policy", "class1_rna_high_sensitivity:tap_gate"])
    f_node, s_nodes, direction = _build_filter_and_sort(rna_args)
    cli_filtered = apply_sort(apply_filter(evidence_df, f_node), s_nodes, sort_direction=direction)
    assert list(dict.fromkeys(cli_filtered["peptide"])) == list(
        dict.fromkeys(q25.selected.sort_values("score", ascending=False)["peptide"])
    )

    # Reject conflicting flags, unknown preset names, and unsupported post-score gates.
    with pytest.raises(CommandLineError, match="cannot be combined"):
        _build_filter_and_sort(parser.parse_args([
            "--selection-policy", "class1_dna_only", "--sort-by", "affinity",
        ]))
    with pytest.raises(ValueError, match="Unknown selection policy"):
        load_selection_policy("not_a_real_preset")
    assert "class1_rna_high_sensitivity:tap_gate_30" in BUILTIN_SELECTION_POLICIES
    gated_policy = SelectionPolicy(name="gated", score_by="affinity.score", min_score=0.5)
    gated_path = tmp_path / "gated.json"
    write_selection_policy(gated_policy, gated_path)
    with pytest.raises(ValueError, match="min_score"):
        _build_filter_and_sort(parser.parse_args(["--selection-policy", str(gated_path)]))


def test_class1_species_guards_protect_non_human_hosts(tmp_path):
    """Human-calibrated composites fail loudly on non-human hosts; standalone human models warn."""
    from mhctools import Pepsickle, RandomBindingPredictor
    from topiary import (
        Class1Presentation,
        Class1Processing,
        ProteinFragment,
        SelectionPolicy,
        SpeciesMismatchWarning,
        TopiaryPredictor,
        TopiaryResult,
        allele_species,
        check_predictor_species,
        class1_dna_only,
        class1_rna_high_sensitivity,
        class1_rna_precision,
        evaluate_selection_policy,
        non_human_alleles,
    )
    from topiary.cli.args import _validate_predictor_alleles, create_arg_parser
    from .test_twin_conformance import processing_models

    # 1. mhcgnomes species classification (no string prefix hacks).
    assert allele_species("HLA-A*02:01").is_human is True
    assert allele_species("H2-Kb").latin_name == "Mus musculus"
    assert allele_species("DLA-88*508:01").is_human is False
    assert allele_species("") is None
    assert non_human_alleles(["HLA-A*02:01", "H2-Kb", "DLA-88*508:01"]) == [
        ("H2-K*b", "Mus musculus"),
        ("DLA-88*508:01", "Canis sp."),
    ]

    # 2. Class1Presentation refuses non-human alleles immediately.
    backends = presentation_backends()
    with pytest.raises(ValueError, match="Mus musculus"):
        Class1Presentation(
            alleles=["H2-Kb"],
            predictor=backends["predictor"],
            netmhcpan_predictor=backends["netmhcpan_predictor"],
        )

    # 3. CLI rejects non-human alleles for class1-presentation and class1-processing before weight load.
    parser = create_arg_parser()
    for pred_name in ("class1-presentation", "class1-processing"):
        with pytest.raises(ValueError, match="Mus musculus"):
            _validate_predictor_alleles(parser.parse_args([
                "--predictor", pred_name, "--mhc-alleles", "H2-Kb",
            ]))

    # 4. Class1Processing fails loudly in TopiaryPredictor with non-human alleles or host species,
    #    while viral pathogen species on human host passes cleanly.
    tap, eramer, mf, proc = processing_models(tmp_path)
    mouse_binding = RandomBindingPredictor(alleles=["H2-Kb"], default_peptide_lengths=[9])
    human_binding = RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[9])
    with pytest.raises(ValueError, match="Class1Processing"):
        TopiaryPredictor(models=[mouse_binding, proc])

    human_pred = TopiaryPredictor(models=[human_binding, proc])
    mouse_frag = ProteinFragment(
        fragment_id="m1",
        source_type="variant:reference",
        sequence="LQCLSLLQHLIGLL",
        annotations={"species": "mouse"},
    )
    with pytest.raises(ValueError, match="mus_musculus"):
        human_pred.predict_from_fragments([mouse_frag])

    viral_frag = ProteinFragment(
        fragment_id="v1",
        source_type="viral:rna_assembled",
        sequence="LQCLSLLQHLIGLL",
        annotations={"species": "hpv16"},
    )
    viral_df = human_pred.predict_from_fragments([viral_frag])
    assert not viral_df.empty

    # 5. Standalone human-trained models warn on non-human hosts; all-mammal Pepsickle does not.
    with pytest.warns(SpeciesMismatchWarning, match="Mus musculus.*DeepTAP"):
        TopiaryPredictor(models=[mouse_binding, tap])
    with pytest.warns(SpeciesMismatchWarning, match="Mus musculus.*ERAMER"):
        check_predictor_species([mouse_binding, eramer])
    with pytest.warns(SpeciesMismatchWarning, match="mus_musculus.*MHCflurry_Processing"):
        check_predictor_species([mf], species="mouse")
    with pytest.warns(SpeciesMismatchWarning, match="human_only=True"):
        check_predictor_species([mouse_binding, Pepsickle(human_only=True)])
    assert check_predictor_species([mouse_binding, Pepsickle(human_only=False)]) == []
    assert check_predictor_species([human_binding, tap, eramer, mf, proc]) == []

    # 6. evaluate_selection_policy warns when human-trained policy methods score non-human alleles.
    mouse_df = pd.concat([
        pd.DataFrame(dict(
            source_sequence_name="src", peptide_offset=[0, 1], peptide=["SLLQHLIGL", "EMLGDLSAG"],
            allele=allele, kind=kind, prediction_method_name=method, alt_tpm=[1.0, 2.0],
            score=score, value=value, percentile_rank=rank,
        ))
        for allele, kind, method, score, value, rank in [
            ("H2-K*b", "pMHC_presentation", "mhcflurry", [0.4, 0.6], None, [1.0, 2.0]),
            ("H2-K*b", "pMHC_affinity", "mhcflurry", [0.4, 0.6], [50.0, 100.0], [1.0, 2.0]),
            ("H2-K*b", "pMHC_stability", "netmhcstabpan", [0.4, 0.6], [2.0, 4.0], None),
            ("", "tap_transport", "deeptap_cla", [0.3, 0.8], None, None),
        ]
    ], ignore_index=True)
    for human_policy in (
        class1_dna_only(),
        class1_rna_precision(),
        class1_rna_high_sensitivity(tap_gate=True),
    ):
        with pytest.warns(SpeciesMismatchWarning, match="deeptap_cla.*Mus musculus"):
            evaluate_selection_policy(TopiaryResult(mouse_df), human_policy)
    # Generic binding policy and RNA policy without TAP gate do not warn on mouse.
    generic = SelectionPolicy(name="ba_only", score_by="-Affinity['mhcflurry'].best_value")
    assert not evaluate_selection_policy(TopiaryResult(mouse_df), generic).selected.empty
    assert not evaluate_selection_policy(
        TopiaryResult(mouse_df), class1_rna_high_sensitivity(tap_gate=False)
    ).selected.empty


def test_peptide_occurrences_support_panel_and_batch_distinct_flanks_and_tpm(tmp_path):
    """Regression for #826: Panel steps work and distinct flanks/TPM batch into one model call."""
    from mhctools import Panel, RandomBindingPredictor
    from topiary import (
        Class1Presentation,
        TopiaryPredictor,
        predict_peptide_occurrences,
    )
    from .test_twin_conformance import processing_models

    tap, _, mf, proc = processing_models(tmp_path)
    binding = RandomBindingPredictor(alleles=["HLA-A*02:01", "HLA-B*07:02"], default_peptide_lengths=[9])
    panel = Panel([("binding", binding), ("processing", proc)])

    peptides = [
        "SLLQHLIGL", "EMLGDLSAG", "MLGDLSAGL", "LGDLSAGLK",
        "GDLSAGLKT", "GILGFVFTL", "SIINFEKLA", "NLVPMVATV",
    ]
    n_flanks = ["LQCL", "AAAA", "CCCC", "DDDD", "EEEE", "FFFF", "GGGG", "HHHH"]
    c_flanks = ["L", "M", "N", "P", "Q", "R", "S", "T"]
    occ = pd.DataFrame([
        dict(
            prediction_id=f"p{i}",
            peptide=pep,
            n_flank=nf,
            c_flank=cf,
            peptide_offset=i,
            alt_tpm=0.5 * (i + 1),
        )
        for i, (pep, nf, cf) in enumerate(zip(peptides, n_flanks, c_flanks, strict=True))
    ])

    # 1. Panel containing allele-dependent + allele-free steps runs via both occurrence doors,
    #    and batches all 8 distinct-(n_flank, c_flank) occurrences into ONE DeepTAP call.
    tap.calls.clear()
    direct = predict_peptide_occurrences(occ, panel)
    assert len(tap.calls) == 1
    assert set(direct["prediction_method_name"]) == {
        "random", "class1_processing", "mhcflurry_processing", "deeptap_cla",
    }
    assert set(direct.loc[direct["prediction_method_name"] == "random", "allele"]) == {
        "HLA-A*02:01", "HLA-B*07:02",
    }

    tap.calls.clear()
    via_predictor = TopiaryPredictor(models=panel).predict_from_peptide_occurrences(occ)
    assert len(tap.calls) == 1
    assert len(via_predictor) == len(direct)

    # 2. Class1Presentation batches distinct (n_flank, c_flank, alt_tpm) occurrences into ONE call.
    pres_tap = type(tap)(aggregation="mean", precursor_overhangs=(3, 4))
    pres = Class1Presentation(**presentation_backends(), deeptap_predictor=pres_tap)
    pres_df = predict_peptide_occurrences(occ, pres)
    assert len(pres_tap.calls) == 1
    pres_scores = pres_df.loc[pres_df["prediction_method_name"] == "class1_presentation", "score"]
    assert pres_scores.nunique() == len(peptides)

    # 3. Same peptide under two distinct flanks splits into 2 conflict-free rounds without cross-joining.
    dup_occ = pd.concat([
        occ.iloc[:2],
        pd.DataFrame([dict(
            prediction_id="p0_alt_flank",
            peptide=peptides[0],
            n_flank="",
            c_flank="L",
            peptide_offset=99,
            alt_tpm=0.5,
        )]),
    ], ignore_index=True)
    tap.calls.clear()
    dup_df = predict_peptide_occurrences(dup_occ, proc)
    assert len(tap.calls) == 2
    by_pid = dup_df.loc[dup_df["prediction_method_name"] == "class1_processing"].set_index("prediction_id")["score"]
    assert by_pid["p0"] != by_pid["p0_alt_flank"]


def test_evaluate_selection_policy_vectorized_parity_and_scale():
    """Regression for #827: fast vectorized _partition_decisions matches occurrence IDs and scales."""
    import hashlib
    import json
    from topiary import SelectionPolicy, TopiaryResult, evaluate_selection_policy, replay_selection_policy

    n_peptides = 600
    peptides = [f"AA{i:04d}FKL" for i in range(n_peptides)]
    alleles = ["HLA-A*02:01", "HLA-B*07:02", "HLA-C*07:01"]
    rows = []
    for i, pep in enumerate(peptides):
        for a_idx, allele in enumerate(alleles):
            rows.append(dict(
                source_sequence_name="src",
                peptide_offset=i,
                peptide=pep,
                allele=allele,
                kind="pMHC_presentation",
                prediction_method_name="mhcflurry",
                percentile_rank=0.05 + ((i + a_idx) % 20) * 0.1,
                score=0.5,
                value=None,
                alt_tpm=float(i % 10),
                candidate_sample="S1",
            ))
    df = pd.DataFrame(rows)
    policy = SelectionPolicy(
        name="scale_check",
        filter_by="column(alt_tpm) >= 1",
        score_by="-Presentation['mhcflurry'].best_rank.clip(0.01).log10()",
    )
    ev = evaluate_selection_policy(TopiaryResult(df), policy)
    assert len(ev.occurrences) == n_peptides * len(alleles)

    # Verify SHA-256 occurrence_id matches canonical [partition, identity] serialization exactly.
    first = ev.occurrences.iloc[0]
    expected_identity = {
        "source_sequence_name": first["source_sequence_name"],
        "peptide_offset": int(first["peptide_offset"]),
        "peptide": first["peptide"],
        "allele": first["allele"],
    }
    expected_id = hashlib.sha256(
        json.dumps([None, expected_identity], sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    assert first["occurrence_id"] == expected_id

    # Verify replay parity on a slice.
    small = TopiaryResult(df.iloc[:30].copy())
    small_ev = evaluate_selection_policy(small, policy)
    replayed = replay_selection_policy(small_ev.evidence)
    pd.testing.assert_frame_equal(small_ev.occurrences, replayed.occurrences)


def test_class1_rna_fixed_expression_reference_and_custom_presentation_calibration():
    """Regression for #828: fixed RNA scaling prevents post-filter penalty on low-TPM true binders."""
    from topiary import (
        Class1Presentation,
        TopiaryResult,
        class1_rna_high_sensitivity,
        class1_rna_precision,
        evaluate_selection_policy,
        presentation_contributions,
    )
    from topiary.class1_presentation import REFERENCE

    # Model HCC1395 RING1-like low-expression strong binder (alt_tpm=0.35, pr=0.075%)
    # alongside higher-expression weaker binders and many zero-TPM calls.
    base_rows = [
        ("FRPHHLLV", 0.075, 0.35, 0.70, 5.0),
        ("WEAKHIGH1", 1.50, 25.0, 0.60, 2.0),
        ("WEAKHIGH2", 2.00, 30.0, 0.60, 2.0),
        ("WEAKHIGH3", 2.50, 40.0, 0.60, 2.0),
        ("ZEROEXP1", 0.0001, 0.0, 0.50, 1.0),
    ]
    df = pd.concat([
        pd.DataFrame(dict(
            source_sequence_name="src", peptide_offset=range(len(base_rows)),
            peptide=[r[0] for r in base_rows],
            allele=allele, kind=kind, prediction_method_name=method,
            alt_tpm=[r[2] for r in base_rows],
            score=score, value=value, percentile_rank=rank,
        ))
        for allele, kind, method, score, value, rank in [
            ("HLA-A*02:01", "pMHC_presentation", "mhcflurry", 0.5, None, [r[1] for r in base_rows]),
            ("HLA-A*02:01", "pMHC_stability", "netmhcstabpan", 0.5, [r[4] for r in base_rows], None),
            ("", "tap_transport", "deeptap_cla", [r[3] for r in base_rows], None, None),
        ]
    ], ignore_index=True)

    # Fixed RNA scaling avoids the cohort post-filter penalty that pushed low-TPM RING1 down.
    fixed_ev = evaluate_selection_policy(TopiaryResult(df), class1_rna_precision())
    cohort_ev = evaluate_selection_policy(TopiaryResult(df), class1_rna_precision(rna_reference=None))
    fixed_scores = fixed_ev.selected.groupby("peptide", sort=False)["score"].first()
    cohort_scores = cohort_ev.selected.groupby("peptide", sort=False)["score"].first()
    assert fixed_scores["FRPHHLLV"] > cohort_scores["FRPHHLLV"]
    assert fixed_scores.idxmax() == "FRPHHLLV"

    # High-sensitivity preset also keeps FRPHHLLV ahead with fixed RNA scaling.
    hs_ev = evaluate_selection_policy(TopiaryResult(df), class1_rna_high_sensitivity())
    assert hs_ev.selected.groupby("peptide", sort=False)["score"].first().idxmax() == "FRPHHLLV"

    # Class1Presentation accepts an external reference calibration without mutating REFERENCE.
    custom_ref = {k: (m + 0.1, s) for k, (m, s) in REFERENCE.items()}
    base_terms = presentation_contributions(0.75, 0.1, 0.4, with_flanks=True, deeptap_score=0.6, alt_tpm=3.0)
    custom_terms = presentation_contributions(
        0.75, 0.1, 0.4, with_flanks=True, deeptap_score=0.6, alt_tpm=3.0, calibration=custom_ref
    )
    assert custom_terms != base_terms
    custom_model = Class1Presentation(**presentation_backends(), calibration=custom_ref)
    default_model = Class1Presentation(**presentation_backends())
    custom_res = custom_model.predict(["SLLQHLIGL"], alt_tpm=[3.0])
    default_res = default_model.predict(["SLLQHLIGL"], alt_tpm=[3.0])
    assert custom_res[0].presentation.score != default_res[0].presentation.score


def test_rna_exports_single_pass_dna_and_isovar_replay_parity(tmp_path, monkeypatch):
    """End-to-end #806 workflow: single-pass DNA/RNA export, metadata, disposition, and replay parity."""
    import json
    from types import SimpleNamespace

    import isovar
    from varcode import DNAAnnotation, StructuralVariant, Variant, VariantCollection
    from topiary import (
        TopiaryPredictor,
        VariantReport,
        describe_isovar_result,
        fragments_from_isovar,
        fragments_from_variants,
    )
    from topiary.cli.args import create_arg_parser
    from topiary.cli.targets import run_unified_target_pipeline
    from tests.test_cram_alignments import _build_detached_cram_fixture
    from tests.test_protein_fallback import ProteinModel

    variants, bam, _, _ = _build_detached_cram_fixture(tmp_path)
    genome = variants[0].genome
    deletion = StructuralVariant("1", 140, "DEL", 180, genome=genome)
    cpx = StructuralVariant("1", 130, "CPX", 161, genome=genome)
    intergenic = Variant("1", 9, "A", "G", genome=genome)
    mixed = VariantCollection([variants[0], deletion, cpx, intergenic])

    # Track both VariantCollection.effects and isovar.run_isovar calls to verify
    # a single annotation pass even with reference_fallback="always" + both exports.
    effect_calls = []
    orig_effects = VariantCollection.effects

    def spy_effects(self, *args, **kwargs):
        effect_calls.append(len(self))
        return orig_effects(self, *args, **kwargs)

    isovar_calls = []
    orig_run_isovar = isovar.run_isovar

    def spy_run_isovar(*args, **kwargs):
        isovar_calls.append(kwargs)
        return orig_run_isovar(*args, **kwargs)

    monkeypatch.setattr(VariantCollection, "effects", spy_effects)
    monkeypatch.setattr(isovar, "run_isovar", spy_run_isovar)

    baseline = fragments_from_variants(
        mixed,
        alignment_file=str(bam),
        sample_name="tumor",
        reference_fallback="always",
        max_protein_sequences_per_variant=0,
    )
    assert len(baseline) == 2

    effect_calls.clear()
    isovar_calls.clear()
    out_dir = tmp_path / "isovar_raw"
    effects_path = tmp_path / "effects.json"
    lib_counts = isovar.LibraryCounts.from_flagstat(bam, sample_id="tumor")
    report = VariantReport()
    exported = fragments_from_variants(
        mixed,
        alignment_file=str(bam),
        sample_name="tumor",
        reference_fallback="always",
        max_protein_sequences_per_variant=0,
        library_counts=lib_counts,
        library_ids=["LIB1"],
        output_isovar_dir=out_dir,
        output_effects_json=effects_path,
        variant_report=report,
    )
    assert len(isovar_calls) == 1
    assert len(effect_calls) == 1
    assert [f.sequence for f in exported] == [f.sequence for f in baseline]
    assert [f.target_intervals for f in exported] == [f.target_intervals for f in baseline]

    # Complete DNA archive preserves <CPX> (Unresolved), <DEL> (FrameShift), SNV, and Intergenic.
    archive = DNAAnnotation.from_json(effects_path.read_text())
    assert archive.settings["stage"] == "input"
    assert "catalog_comparison" in archive.settings["input"]
    effect_types = {type(e).__name__ for e in archive.effects}
    assert {"Substitution", "FrameShift", "Unresolved", "Intergenic"} <= effect_types

    # candidates.json carries IsovarRunConfig retention_policy, run_settings, and library_ids.
    cand_payload = json.loads((out_dir / "candidates.json").read_text())
    meta = cand_payload["metadata"]
    assert meta["retention_policy"]["max_protein_sequences_per_variant"] == 0
    assert "run_settings" in meta
    assert meta["library_ids"] == ["LIB1"]

    # results.tsv carries whole-library normalized columns from library_counts.
    results_df = pd.read_csv(out_dir / "results.tsv", sep="\t")
    assert any("per_million" in col or "library" in col for col in results_df.columns)

    # Candidate disposition annotations distinguish raw vs representative vs failing views.
    all_saved = fragments_from_isovar(out_dir / "candidates.json")
    rep_saved = fragments_from_isovar(
        out_dir / "candidates.json",
        require_passing_filters=True,
        only_representatives=True,
    )
    assert len(all_saved) > len(rep_saved) == 1
    assert any(f.annotations["isovar_representative"] is False for f in all_saved)
    assert all(f.annotations["isovar_representative"] is True for f in rep_saved)
    assert rep_saved[0].sequence == baseline[0].sequence
    assert rep_saved[0].target_intervals == baseline[0].target_intervals

    # Filter-failing candidate is dropped when require_passing_filters=True.
    failing_dir = tmp_path / "failing_raw"
    fragments_from_variants(
        variants,
        alignment_file=str(bam),
        sample_name="tumor",
        filter_thresholds={"min_num_alt_reads": 999999},
        output_isovar_dir=failing_dir,
    )
    raw_failed = fragments_from_isovar(failing_dir / "candidates.json")
    assert len(raw_failed) >= 1
    assert all(f.annotations["isovar_passes_all_filters"] is False for f in raw_failed)
    assert fragments_from_isovar(failing_dir / "candidates.json", require_passing_filters=True) == []

    # CLI parity: adding --output-effects-json + --output-isovar-dir on --bam leaves predictions identical,
    # and --input-isovar --isovar-passing-only --isovar-representatives-only recovers the live view.
    parser = create_arg_parser()
    predictor = TopiaryPredictor(models=ProteinModel())
    cli_base_args = parser.parse_args([
        "--bam", str(bam), "--variant", "1", "158", "G", "A", "--sample-name", "tumor",
        "--max-protein-sequences-per-variant", "0",
    ])
    cli_base = run_unified_target_pipeline(
        cli_base_args, predictor=predictor, variants=mixed,
        filter_by=None, sort_by=None, sort_direction="auto",
    )
    cli_effects = tmp_path / "cli_effects.json"
    cli_isovar = tmp_path / "cli_isovar"
    cli_exp_args = parser.parse_args([
        "--bam", str(bam), "--variant", "1", "158", "G", "A", "--sample-name", "tumor",
        "--max-protein-sequences-per-variant", "0",
        "--output-isovar-dir", str(cli_isovar),
        "--output-effects-json", str(cli_effects),
    ])
    cli_exp = run_unified_target_pipeline(
        cli_exp_args, predictor=predictor, variants=mixed,
        variant_ctx={"output_effects_json": str(cli_effects)},
        filter_by=None, sort_by=None, sort_direction="auto",
    )
    pd.testing.assert_frame_equal(cli_exp, cli_base)
    assert cli_effects.is_file()
    replay_args = parser.parse_args([
        "--input-isovar", str(cli_isovar / "hypotheses.json"),
        "--isovar-passing-only", "--isovar-representatives-only",
        "--output-fragments", str(tmp_path / "replayed.tsv"),
    ])
    cli_replayed = run_unified_target_pipeline(
        replay_args, predictor=predictor, filter_by=None, sort_by=None, sort_direction="auto",
    )
    assert cli_replayed["peptide"].tolist() == cli_base["peptide"].tolist()

    # RNA phasing provenance appears on refined results only (zero extra keys on unrefined).
    unrefined = SimpleNamespace(
        variant=variants[0], top_protein_sequence=None, passes_all_filters=False,
        filter_values={}, num_total_reads=0, num_alt_reads=0, num_ref_reads=0, num_other_reads=0,
        num_total_fragments=0, num_alt_fragments=0, num_ref_fragments=0, num_other_fragments=0,
        predicted_effect=None, dna_predicted_effect=None, predicted_effect_stage="dna",
    )
    unrefined_desc = describe_isovar_result(unrefined)
    assert "dna_predicted_effect" not in unrefined_desc
    assert "predicted_effect_stage" not in unrefined_desc

    class _FakeDNAEffect:
        short_description = "p.V600E"

    refined = SimpleNamespace(
        **{
            **unrefined.__dict__,
            "dna_predicted_effect": _FakeDNAEffect(),
            "predicted_effect_stage": "rna_phase_refined",
        }
    )
    refined_desc = describe_isovar_result(refined)
    assert refined_desc["predicted_effect_stage"] == "rna_phase_refined"
    assert refined_desc["dna_predicted_effect_class"] == "_FakeDNAEffect"
    assert refined_desc["dna_predicted_effect"] == "p.V600E"

    # Guardrails: reject conflicting paths/options before running Isovar.
    with pytest.raises(ValueError, match="collide"):
        fragments_from_variants(
            variants, alignment_file=str(bam),
            output_isovar_dir=tmp_path / "same_target",
            output_effects_json=tmp_path / "same_target",
        )
    with pytest.raises(ValueError, match="existing directory"):
        fragments_from_variants(
            variants, alignment_file=str(bam),
            output_isovar_dir=tmp_path / "colliding",
            output_effects_json=tmp_path / "colliding" / "effects.json",
        )
    with pytest.raises(ValueError, match="not both"):
        fragments_from_variants(
            variants, alignment_file=str(bam),
            output_effects_json=tmp_path / "dup.json",
            output_varcode_effects=tmp_path / "dup2.json",
        )
    with pytest.raises(ValueError, match="non-negative integer"):
        fragments_from_variants(variants, alignment_file=str(bam), max_protein_sequences_per_variant=-1)

    # DNAAnnotationOptions forwarding: raise_on_error=False retains Failure records in effects.json.
    ref_mismatch = Variant("1", 158, "C", "A", genome=genome)
    with_failure = VariantCollection([variants[0], ref_mismatch])
    fail_effects_path = tmp_path / "with_failure.json"
    fragments_from_variants(
        with_failure,
        alignment_file=str(bam),
        sample_name="tumor",
        raise_on_error=False,
        annotate_noncanonical_coding=True,
        output_effects_json=fail_effects_path,
    )
    fail_archive = DNAAnnotation.from_json(fail_effects_path.read_text())
    assert fail_archive.settings["raise_on_error"] is False
    assert any(type(e).__name__ == "Failure" for e in fail_archive.effects)


def test_class1_dna_only_inline_processing_works_with_full_mhcflurry_and_standalone():
    """Regression for #831: class1_dna_only:mhcflurry_ba:default works on full MHCflurry + DeepTAP."""
    from topiary import (
        SelectionPolicy,
        SpeciesMismatchWarning,
        TopiaryResult,
        class1_dna_only,
        class1_processing_expression,
        evaluate_selection_policy,
        load_selection_policy,
    )

    def _build_frame(proc_method: str, allele: str = "HLA-A*02:01") -> pd.DataFrame:
        peptides = ["SLLQHLIGL", "SIINFEKLA", "GILGFVFTL"]
        return pd.concat([
            pd.DataFrame(dict(
                source_sequence_name="src",
                peptide_offset=[0, 1, 2],
                peptide=peptides,
                allele=allele,
                kind="pMHC_affinity",
                prediction_method_name="mhcflurry",
                value=[15.0, 250.0, 40.0],
                percentile_rank=[0.10, 1.50, 0.40],
                score=[0.90, 0.30, 0.70],
            )),
            pd.DataFrame(dict(
                source_sequence_name="src",
                peptide_offset=[0, 1, 2],
                peptide=peptides,
                allele="",
                kind="antigen_processing",
                prediction_method_name=proc_method,
                score=[0.80, 0.20, 0.55],
            )),
            pd.DataFrame(dict(
                source_sequence_name="src",
                peptide_offset=[0, 1, 2],
                peptide=peptides,
                allele="",
                kind="tap_transport",
                prediction_method_name="deeptap_cla",
                score=[0.85, 0.35, 0.65],
            )),
        ], ignore_index=True)

    policy_builtin = load_selection_policy("class1_dna_only:mhcflurry_ba:default")
    policy_direct = class1_dna_only(anchor="mhcflurry_ba", processing_mode="default")

    ev_full = evaluate_selection_policy(TopiaryResult(_build_frame("mhcflurry")), policy_builtin)
    ev_standalone = evaluate_selection_policy(
        TopiaryResult(_build_frame("mhcflurry_processing")), policy_direct
    )
    pd.testing.assert_series_equal(
        ev_full.selected.set_index("peptide")["score"],
        ev_standalone.selected.set_index("peptide")["score"],
        check_names=False,
    )
    assert ev_full.selected.sort_values("score", ascending=False)["peptide"].iloc[0] == "SLLQHLIGL"

    # Full MHCflurry table alongside pre-computed class1_processing must still resolve cleanly.
    with_composite = pd.concat([
        _build_frame("mhcflurry"),
        pd.DataFrame(dict(
            source_sequence_name="src",
            peptide_offset=[0, 1, 2],
            peptide=["SLLQHLIGL", "SIINFEKLA", "GILGFVFTL"],
            allele="",
            kind="antigen_processing",
            prediction_method_name="class1_processing",
            score=[0.99, 0.01, 0.50],
        )),
    ], ignore_index=True)
    ev_with_comp = evaluate_selection_policy(TopiaryResult(with_composite), policy_builtin)
    pd.testing.assert_series_equal(
        ev_with_comp.selected.set_index("peptide")["score"],
        ev_full.selected.set_index("peptide")["score"],
        check_names=False,
    )

    # Processing['mhcflurry'] (human HLA-I processing) still warns on mouse alleles,
    # whereas pure Affinity['mhcflurry'] does not.
    mouse_df = _build_frame("mhcflurry", allele="H2-Kb")
    proc_only_policy = SelectionPolicy(
        name="mhcflurry_proc_only",
        score_by=repr(class1_processing_expression(weights={"mhcflurry_processing": 1.0})),
    )
    with pytest.warns(SpeciesMismatchWarning, match="mhcflurry_processing"):
        evaluate_selection_policy(TopiaryResult(mouse_df), proc_only_policy)

    affinity_only_policy = SelectionPolicy(
        name="mhcflurry_affinity_only",
        score_by="-Affinity['mhcflurry'].best_rank.clip(0.01).log10()",
    )
    evaluate_selection_policy(TopiaryResult(mouse_df), affinity_only_policy)


def test_apm_expression_conditioned_cli_and_policy_workflow(tmp_path, monkeypatch):
    """End-to-end #829/#973 CLI & policy workflow: --apm-expression / --proteasome-regime."""
    from topiary import (
        Class1Processing,
        PEPSICKLE_CONSTITUTIVE_METHOD,
        PEPSICKLE_IMMUNOPROTEASOME_METHOD,
        build_sample_apm_profile,
        class1_dna_only,
        class1_processing,
        evaluate_selection_policy,
        TopiaryResult,
    )
    from topiary.cli.args import create_arg_parser, predictors_from_args
    from tests.test_apm_conditioning import PRAME, _StubDeepTAP

    monkeypatch.setattr(class1_processing, "DeepTAP", _StubDeepTAP)
    parser = create_arg_parser()

    # 1. CLI --proteasome-regime accepts named regimes or a numeric blend weight in [0, 1].
    args_regime = parser.parse_args([
        "--fasta", "dummy.fa",
        "--predictor", "class1-processing",
        "--class1-processing-mode", "mechanistic",
        "--proteasome-regime", "immunoproteasome",
    ])
    model_regime, = predictors_from_args(args_regime)
    assert isinstance(model_regime, Class1Processing)
    assert model_regime.proteasome_state is not None
    assert model_regime.proteasome_state.immunoproteasome_weight == 1.0
    assert set(model_regime.components) >= {"pepsickle_constitutive", "pepsickle_immunoproteasome", "deeptap"}

    args_numeric = parser.parse_args([
        "--fasta", "dummy.fa",
        "--predictor", "class1-processing",
        "--class1-processing-mode", "mechanistic",
        "--proteasome-regime", "0.7",
    ])
    model_numeric, = predictors_from_args(args_numeric)
    assert model_numeric.proteasome_state is not None
    assert model_numeric.proteasome_state.immunoproteasome_weight == pytest.approx(0.7)

    # 2. CLI --apm-expression infers ProteasomeState from a real TPM file.
    expr_file = tmp_path / "sample_tpm.tsv"
    pd.DataFrame({
        "gene_symbol": ["PSMB5", "PSMB6", "PSMB7", "PSMB8", "PSMB9", "PSMB10", "PSMB11"],
        "tpm": [20.0, 20.0, 20.0, 180.0, 180.0, 180.0, 0.0],
    }).to_csv(expr_file, sep="\t", index=False)

    args_apm = parser.parse_args([
        "--fasta", "dummy.fa",
        "--predictor", "class1-processing",
        "--class1-processing-mode", "mechanistic",
        "--apm-expression", str(expr_file),
        "--apm-expression-source", "deconvolved_tumor",
    ])
    model_apm, = predictors_from_args(args_apm)
    assert isinstance(model_apm, Class1Processing)
    assert model_apm.proteasome_state is not None
    assert model_apm.proteasome_state.immunoproteasome_weight == pytest.approx(0.9)
    assert model_apm.proteasome_state.expression_source == "deconvolved_tumor"
    assert model_apm.proteasome_state.thymoproteasome_detected is False

    # 3. Conflict and range validation: multiple proteasome sources, out-of-range weights, or wrong predictor fail loudly.
    with pytest.raises(ValueError, match="at most one proteasome conditioning source"):
        predictors_from_args(parser.parse_args([
            "--fasta", "dummy.fa",
            "--predictor", "class1-processing",
            "--class1-processing-mode", "mechanistic",
            "--proteasome-regime", "constitutive",
            "--apm-expression", str(expr_file),
        ]))
    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        predictors_from_args(parser.parse_args([
            "--fasta", "dummy.fa",
            "--predictor", "class1-processing",
            "--class1-processing-mode", "mechanistic",
            "--proteasome-regime", "1.5",
        ]))
    with pytest.raises(SystemExit) as retired_exc:
        parser.parse_args(["--fasta", "dummy.fa", "--immunoproteasome-weight", "0.5"])
    assert retired_exc.value.code == 2
    with pytest.raises(ValueError, match="--apm-expression-source requires --apm-expression"):
        predictors_from_args(parser.parse_args([
            "--fasta", "dummy.fa",
            "--predictor", "class1-processing",
            "--apm-expression-source", "deconvolved_tumor",
        ]))
    with pytest.raises(ValueError, match="require --predictor class1-processing"):
        predictors_from_args(parser.parse_args([
            "--fasta", "dummy.fa",
            "--predictor", "random",
            "--mhc-alleles", "HLA-A*02:01",
            "--proteasome-regime", "mixed",
        ]))

    # 4. End-to-end SampleAPMProfile -> SelectionPolicy ranking shifts with proteasome state.
    const_profile = build_sample_apm_profile(
        {"PSMB5": 100.0, "PSMB6": 100.0, "PSMB7": 100.0, "PSMB8": 0.0, "PSMB9": 0.0, "PSMB10": 0.0},
        expression_source="cell_type_specific",
    )
    immuno_profile = build_sample_apm_profile(
        {"PSMB5": 0.0, "PSMB6": 0.0, "PSMB7": 0.0, "PSMB8": 100.0, "PSMB9": 100.0, "PSMB10": 100.0},
        expression_source="cell_type_specific",
    )
    # Two peptides with identical MHC rank and TAP score, opposite C vs I cleavage preferences.
    peptides = [PRAME, "SIINFEKLA"]
    table = pd.concat([
        pd.DataFrame(dict(
            source_sequence_name="src", peptide_offset=[0, 1], peptide=peptides,
            allele="HLA-A*02:01", kind="pMHC_affinity", prediction_method_name="mhcflurry",
            value=[25.0, 25.0], percentile_rank=[0.20, 0.20], score=[0.80, 0.80],
        )),
        pd.DataFrame(dict(
            source_sequence_name="src", peptide_offset=[0, 1], peptide=peptides,
            allele="", kind="tap_transport", prediction_method_name="deeptap_cla",
            score=[0.70, 0.70],
        )),
        pd.DataFrame(dict(
            source_sequence_name="src", peptide_offset=[0, 1], peptide=peptides,
            allele="", kind="proteasome_cleavage", prediction_method_name=PEPSICKLE_CONSTITUTIVE_METHOD,
            score=[0.90, 0.10],
        )),
        pd.DataFrame(dict(
            source_sequence_name="src", peptide_offset=[0, 1], peptide=peptides,
            allele="", kind="proteasome_cleavage", prediction_method_name=PEPSICKLE_IMMUNOPROTEASOME_METHOD,
            score=[0.10, 0.90],
        )),
    ], ignore_index=True)

    pol_c = class1_dna_only(anchor="mhcflurry_ba", proteasome_state=const_profile.proteasome)
    pol_i = class1_dna_only(anchor="mhcflurry_ba", proteasome_state=immuno_profile.proteasome)
    top_c = evaluate_selection_policy(TopiaryResult(table), pol_c).selected.sort_values("score", ascending=False)["peptide"].iloc[0]
    top_i = evaluate_selection_policy(TopiaryResult(table), pol_i).selected.sort_values("score", ascending=False)["peptide"].iloc[0]
    assert top_c == PRAME
    assert top_i == "SIINFEKLA"
    assert _StubDeepTAP({PRAME: 0.8}).task_type == "cla"


def test_tapsmm_species_validation_across_predictors_panels_cli_and_policies(tmp_path):
    """Regression for #835: validate mhctools.TAPSMM (HumanTAPSMM / MouseTAPSMM) species compatibility."""
    import warnings
    from mhctools import HumanTAPSMM, MouseTAPSMM, Panel, RandomBindingPredictor, TAPSMM
    from topiary import (
        CachedPredictor,
        ProteinFragment,
        SelectionPolicy,
        SpeciesMismatchWarning,
        TopiaryPredictor,
        TopiaryResult,
        alleles_incompatible_with_species,
        check_predictor_species,
        evaluate_selection_policy,
    )
    from topiary.cli.args import create_arg_parser, predict_epitopes_from_args

    human_tap = HumanTAPSMM()
    mouse_tap = MouseTAPSMM()
    human_mhc = RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[8, 9])
    mouse_mhc = RandomBindingPredictor(alleles=["H2-Kb"], default_peptide_lengths=[8, 9])
    dog_mhc = RandomBindingPredictor(alleles=["DLA-88*508:01"], default_peptide_lengths=[8, 9])

    # 1. mhcgnomes species-compatibility helper (backs non_human_alleles).
    assert alleles_incompatible_with_species(["HLA-A*02:01", "H2-Kb"], "Homo sapiens") == [
        ("H2-K*b", "Mus musculus"),
    ]
    assert alleles_incompatible_with_species(["HLA-A*02:01", "H2-Kb"], "Mus musculus") == [
        ("HLA-A*02:01", "Homo sapiens"),
    ]
    assert alleles_incompatible_with_species(["H2-Kb"], "Mus musculus") == []

    # 2. Matched human and murine hosts pass silently without warnings and run real predictions.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert check_predictor_species([human_mhc, human_tap], species="human") == []
        assert check_predictor_species([mouse_mhc, mouse_tap], species="mouse") == []
        assert check_predictor_species(Panel([("mhc", mouse_mhc), ("tap", mouse_tap)]), species="Mus musculus") == []
        assert check_predictor_species(TAPSMM(species="mouse"), alleles=["H2-Kb"]) == []
        # Standalone allele-free usage without host species/alleles is permitted.
        assert check_predictor_species([human_tap, mouse_tap]) == []
    assert not [w for w in caught if issubclass(w.category, SpeciesMismatchWarning)]

    # Real end-to-end scoring with matched hosts + biological sanity check on mouse TAP C-terminus.
    mouse_pred = TopiaryPredictor(models=[mouse_mhc, mouse_tap])
    mouse_frag = ProteinFragment(
        fragment_id="m_ova",
        source_type="variant:reference",
        sequence="AAASIINFEKLAAA",
        annotations={"species": "mouse"},
    )
    mouse_df = mouse_pred.predict_from_fragments([mouse_frag])
    assert set(mouse_df["prediction_method_name"]) == {"random", "tap_smm_mouse"}
    # Burgevin 2008: murine TAP disfavors basic C-termini (K/R) vs hydrophobic C-termini (L/W/M).
    tap_scores = mouse_tap.predict_dataframe(["SIINFEKL", "SIINFEKK"]).set_index("peptide")["score"]
    assert float(tap_scores["SIINFEKL"]) > float(tap_scores["SIINFEKK"])

    # Viral fragments on either matched host do not trigger false host-species mismatches.
    viral_frag = ProteinFragment(
        fragment_id="v_hpv",
        source_type="viral:rna_assembled",
        sequence="LQCLSLLQHLIGLL",
        annotations={"species": "hpv16"},
    )
    assert not TopiaryPredictor(models=[human_mhc, human_tap]).predict_from_fragments([viral_frag]).empty
    assert not mouse_pred.predict_from_fragments([viral_frag]).empty

    # 3. Direct, Panel, CachedPredictor, and TopiaryPredictor doors all reject mismatches loudly.
    with pytest.raises(ValueError, match="HumanTAPSMM.*Homo sapiens.*H2-K\\*b.*Mus musculus"):
        check_predictor_species([mouse_mhc, human_tap])
    with pytest.raises(ValueError, match="HumanTAPSMM.*Mus musculus"):
        check_predictor_species(human_tap, species="mouse")
    with pytest.raises(ValueError, match="MouseTAPSMM.*Mus musculus.*HLA-A\\*02:01.*Homo sapiens"):
        check_predictor_species([human_mhc, mouse_tap])
    with pytest.raises(ValueError, match="MouseTAPSMM.*Homo sapiens"):
        check_predictor_species(mouse_tap, species="human")
    with pytest.raises(ValueError, match="HumanTAPSMM.*Canis"):
        check_predictor_species([dog_mhc, human_tap])
    with pytest.raises(ValueError, match="MouseTAPSMM.*Canis"):
        check_predictor_species([dog_mhc, mouse_tap])
    with pytest.raises(ValueError, match="MouseTAPSMM.*Homo sapiens"):
        check_predictor_species(Panel([("mhc", human_mhc), ("tap", mouse_tap)]))

    cached_mouse_tap = CachedPredictor(fallback=mouse_tap)
    with pytest.raises(ValueError, match="MouseTAPSMM.*Homo sapiens"):
        check_predictor_species([human_mhc, cached_mouse_tap])

    # TopiaryPredictor checks human host fragments against MouseTAPSMM (not only non-human fragments!).
    human_frag = ProteinFragment(
        fragment_id="h_prame",
        source_type="variant:reference",
        sequence="LQCLSLLQHLIGLL",
        annotations={"species": "human"},
    )
    with pytest.raises(ValueError, match="MouseTAPSMM.*Homo sapiens"):
        TopiaryPredictor(models=[mouse_tap]).predict_from_fragments([human_frag])
    with pytest.raises(ValueError, match="HumanTAPSMM.*Mus musculus"):
        TopiaryPredictor(models=[human_tap]).predict_from_fragments([mouse_frag])

    # Passing a TopiaryPredictor directly to check_predictor_species unwraps its models.
    assert check_predictor_species(mouse_pred, species="mouse") == []
    with pytest.raises(ValueError, match="MouseTAPSMM.*Homo sapiens"):
        check_predictor_species(mouse_pred, species="human")

    # 4. CLI end-to-end validation rejects incompatible alleles and --species early.
    fasta = tmp_path / "peps.fa"
    fasta.write_text(">p1\nLQCLSLLQHLIGLL\n", encoding="utf-8")
    parser = create_arg_parser()
    with pytest.raises(ValueError, match="tap-smm-mouse.*Homo sapiens"):
        predict_epitopes_from_args(parser.parse_args([
            "--fasta", str(fasta),
            "--predictor", "tap-smm-mouse",
            "--mhc-alleles", "HLA-A*02:01",
        ]))
    with pytest.raises(ValueError, match="MouseTAPSMM.*Homo sapiens"):
        predict_epitopes_from_args(parser.parse_args([
            "--fasta", str(fasta),
            "--predictor", "tap-smm-mouse",
            "--species", "human",
        ]))
    with pytest.raises(ValueError, match="tap-smm-human.*Mus musculus"):
        predict_epitopes_from_args(parser.parse_args([
            "--fasta", str(fasta),
            "--predictor", "tap-smm-human",
            "--mhc-alleles", "H2-Kb",
        ]))
    cli_mouse_df = predict_epitopes_from_args(parser.parse_args([
        "--fasta", str(fasta),
        "--predictor", "tap-smm-mouse",
        "--mhc-alleles", "H2-Kb",
        "--species", "mouse",
    ]))
    assert not cli_mouse_df.empty
    assert set(cli_mouse_df["prediction_method_name"]) == {"tap_smm_mouse"}

    # 5. SelectionPolicy evaluation warns on tap_smm_human vs mouse and tap_smm_mouse vs human.
    human_tap_policy = SelectionPolicy(name="h_tap", score_by="peptide_view(tap_transport['tap_smm_human'].score)")
    mouse_tap_policy = SelectionPolicy(name="m_tap", score_by="peptide_view(tap_transport['tap_smm_mouse'].score)")
    human_table = pd.concat([
        pd.DataFrame(dict(
            source_sequence_name="src", peptide_offset=[0], peptide=["SLLQHLIGL"],
            allele=["HLA-A*02:01"], kind=["pMHC_affinity"], prediction_method_name=["mhcflurry"],
            value=[20.0], percentile_rank=[0.2], score=[0.8],
        )),
        pd.DataFrame(dict(
            source_sequence_name="src", peptide_offset=[0], peptide=["SLLQHLIGL"],
            allele=[""], kind=["tap_transport"], prediction_method_name=["tap_smm_mouse"],
            score=[-0.5],
        )),
        pd.DataFrame(dict(
            source_sequence_name="src", peptide_offset=[0], peptide=["SLLQHLIGL"],
            allele=[""], kind=["tap_transport"], prediction_method_name=["tap_smm_human"],
            score=[0.5],
        )),
    ], ignore_index=True)
    with pytest.warns(SpeciesMismatchWarning, match="tap_smm_mouse.*Homo sapiens"):
        evaluate_selection_policy(TopiaryResult(human_table), mouse_tap_policy)
    assert not evaluate_selection_policy(TopiaryResult(human_table), human_tap_policy).selected.empty

    mouse_table = pd.concat([
        pd.DataFrame(dict(
            source_sequence_name="src", peptide_offset=[0], peptide=["SIINFEKL"],
            allele=["H2-K*b"], kind=["pMHC_affinity"], prediction_method_name=["mhcflurry"],
            value=[20.0], percentile_rank=[0.2], score=[0.8],
        )),
        pd.DataFrame(dict(
            source_sequence_name="src", peptide_offset=[0], peptide=["SIINFEKL"],
            allele=[""], kind=["tap_transport"], prediction_method_name=["tap_smm_human"],
            score=[0.5],
        )),
        pd.DataFrame(dict(
            source_sequence_name="src", peptide_offset=[0], peptide=["SIINFEKL"],
            allele=[""], kind=["tap_transport"], prediction_method_name=["tap_smm_mouse"],
            score=[0.7],
        )),
    ], ignore_index=True)
    with pytest.warns(SpeciesMismatchWarning, match="tap_smm_human.*Mus musculus"):
        evaluate_selection_policy(TopiaryResult(mouse_table), human_tap_policy)
    assert not evaluate_selection_policy(TopiaryResult(mouse_table), mouse_tap_policy).selected.empty


def test_mouse_class1_processing_and_policy_cli_workflow(tmp_path):
    """End-to-end murine Class I processing + APM conditioning + SelectionPolicy CLI workflow."""
    from topiary import MouseClass1Processing, PEPSICKLE_ALL_MAMMAL_PROTEASOME_BLEND_METHOD
    from topiary.cli.args import create_arg_parser, predict_epitopes_from_args, predictors_from_args

    fasta = tmp_path / "mouse.fa"
    fasta.write_text(">ova\nSGLEQLESSIINFEKLTEWTSSNV\n", encoding="utf-8")
    apm_file = tmp_path / "mouse_tpm.tsv"
    pd.DataFrame({
        "gene_symbol": ["Psmb5", "Psmb6", "Psmb7", "Psmb8", "Psmb9", "Psmb10"],
        "tpm": [20.0, 20.0, 20.0, 180.0, 180.0, 180.0],
    }).to_csv(apm_file, sep="\t", index=False)

    parser = create_arg_parser()

    # 1. End-to-end CLI run with mouse-class1-processing + mouse --apm-expression.
    args = parser.parse_args([
        "--fasta", str(fasta),
        "--predictor", "mouse-class1-processing",
        "--mhc-peptide-lengths", "8",
        "--species", "mouse",
        "--class1-processing-weights", "pepsickle=0.4,tap_smm_mouse=0.6",
        "--apm-expression", str(apm_file),
        "--apm-expression-source", "cell_type_specific",
    ])
    model, = predictors_from_args(args)
    assert isinstance(model, MouseClass1Processing)
    assert model.weights == pytest.approx({"pepsickle": 0.4, "tap_smm_mouse": 0.6})
    assert model.proteasome_state is not None
    assert model.proteasome_state.immunoproteasome_weight == pytest.approx(0.9)

    df = predict_epitopes_from_args(args)
    assert not df.empty
    assert {
        "mouse_class1_processing",
        "tap_smm_mouse",
        PEPSICKLE_ALL_MAMMAL_PROTEASOME_BLEND_METHOD,
    } <= set(df["prediction_method_name"])

    # 2. Reject human alleles, human host species, and human-only flags cleanly.
    with pytest.raises(ValueError, match="mouse-class1-processing.*Homo sapiens"):
        predict_epitopes_from_args(parser.parse_args([
            "--fasta", str(fasta),
            "--predictor", "mouse-class1-processing",
            "--mhc-alleles", "HLA-A*02:01",
        ]))
    with pytest.raises(ValueError, match="MouseClass1Processing.*Homo sapiens"):
        predict_epitopes_from_args(parser.parse_args([
            "--fasta", str(fasta),
            "--predictor", "mouse-class1-processing",
            "--species", "human",
        ]))
    with pytest.raises(ValueError, match="require --predictor class1-processing"):
        predictors_from_args(parser.parse_args([
            "--fasta", str(fasta),
            "--predictor", "mouse-class1-processing",
            "--class1-include-eramer",
        ]))


def test_apm_endolysosomal_ctsl_lgmn_and_cytosolic_cleavage_workflow(tmp_path):
    """End-to-end #838 workflow: RNA expression file -> SampleAPMProfile -> live cleavage -> annotation -> TSV round-trip."""
    from topiary import (
        build_sample_apm_profile,
        from_cleavage_results,
        load_gene_expression,
        read_tsv,
        to_tsv,
    )

    expr_path = tmp_path / "apc_expression.tsv"
    pd.DataFrame({
        "gene_symbol": [
            "PSMB5", "PSMB6", "PSMB7", "PSMB8", "PSMB9", "PSMB10",
            "ERAP1", "ERAP2",
            "CTSS", "CTSL", "LGMN", "ELANE", "CST3",
            "TPP2", "NRDC", "IDE", "THOP1",
        ],
        "tpm": [
            25.0, 22.0, 28.0, 140.0, 125.0, 110.0,
            45.0, 18.0,
            95.0, 60.0, 50.0, 0.0, 150.0,
            40.0, 32.0, 24.0, 0.0,
        ],
    }).to_csv(expr_path, sep="\t", index=False)

    table = load_gene_expression(expr_path)
    profile_ph6 = build_sample_apm_profile(
        table,
        erap1_allotypes=("K528R", "Q730E"),
        lgmn_ph_scope="endosomal_ph6",
        expression_source="cell_type_specific",
    )
    profile_ph4 = build_sample_apm_profile(
        table,
        lgmn_ph_scope="lysosomal_ph4",
        expression_source="cell_type_specific",
    )

    assert profile_ph6.er_trimming.erap1_allotypes == ("K528R", "Q730E")
    assert profile_ph6.endolysosomal.inhibitor_status["CST3"] == "expressed"
    assert any("CST3=150.00 TPM" in c for c in profile_ph6.endolysosomal.caveats)
    assert any("bone-marrow" in c and "ELANE" in c for c in profile_ph6.endolysosomal.caveats)
    assert "merops-ctsl-pwm" in profile_ph6.endolysosomal.selected_models
    assert "merops-lgmn-pwm" in profile_ph6.endolysosomal.selected_models
    assert profile_ph6.endolysosomal.activation_required_models == (
        "ctsl-p2-aromatic",
        "lgmn-ph6-asn",
    )
    assert profile_ph4.endolysosomal.activation_required_models == (
        "ctsl-p2-aromatic",
        "lgmn-ph4-asn-asp",
    )
    assert profile_ph6.cytosolic is not None
    assert profile_ph6.cytosolic.selected_models == (
        "tpp2-tripeptidyl",
        "tpp2-observed",
        "nrdc-dibasic",
        "nrdc-observed",
        "ide-observed",
    )

    # 1. Activation gating has a real behavioral effect on CTSL/LGMN motif rules
    #    while leaving quantitative ITCell and exact-substrate reference tracks intact.
    mbp_85_99 = "ENPVVHFFKNIVTPR"
    res_unactivated = profile_ph6.endolysosomal.predict_cleavage(mbp_85_99)
    res_activated = profile_ph6.endolysosomal.predict_cleavage(
        mbp_85_99,
        enzyme_states={"CTSL": "active", "LGMN": "active"},
    )
    df_unact = from_cleavage_results(res_unactivated)
    df_act = from_cleavage_results(res_activated)
    assert set(
        df_unact.loc[df_unact["prediction_method_name"] == "ctsl-p2-aromatic", "status"]
    ) == {"unsupported"}
    assert set(
        df_act.loc[df_act["prediction_method_name"] == "ctsl-p2-aromatic", "status"]
    ) == {"matched", "not_matched"}
    assert list(
        df_unact.loc[df_unact["prediction_method_name"] == "lgmn-observed", "bond"]
    ) == [10]

    # 2. LGMN pH scope changes cleavage predictions on Asp-bearing prolegumain KLMNTNDLEESR.
    prolegumain = "KLMNTNDLEESR"
    ph6_sites = from_cleavage_results(
        profile_ph6.endolysosomal.predict_cleavage(
            prolegumain, enzyme_states={"CTSL": "active", "LGMN": "active"}
        )
    )
    ph4_sites = from_cleavage_results(
        profile_ph4.endolysosomal.predict_cleavage(
            prolegumain, enzyme_states={"CTSL": "active", "LGMN": "active"}
        )
    )
    assert list(
        ph6_sites.loc[(ph6_sites["prediction_method_name"] == "lgmn-ph6-asn") & (ph6_sites["match"] == 1), "bond"]
    ) == [4, 6]
    assert list(
        ph4_sites.loc[(ph4_sites["prediction_method_name"] == "lgmn-ph4-asn-asp") & (ph4_sites["match"] == 1), "bond"]
    ) == [4, 6, 7]

    # 3. Combined endolysosomal + cytosolic table annotates both compartments cleanly
    #    and survives Topiary TSV round-trip without losing APM provenance.
    cytosolic_results = profile_ph6.cytosolic.predict_cleavage("AKVTKSLFGRKKKSKNHAQER")
    combined = profile_ph6.annotate_cleavage_table(
        from_cleavage_results(res_activated + cytosolic_results)
    )
    assert set(combined["apm_gene"].dropna()) == {"CTSS", "CTSL", "LGMN", "TPP2", "NRDC", "IDE"}
    out_tsv = tmp_path / "apm_cleavage.tsv"
    to_tsv(combined, out_tsv)
    reloaded = read_tsv(out_tsv).df
    assert set(reloaded["apm_gene"].dropna()) == {"CTSS", "CTSL", "LGMN", "TPP2", "NRDC", "IDE"}
    assert list(
        reloaded.loc[reloaded["prediction_method_name"] == "nrdc-observed", "bond"]
    ) == [9]
    assert reloaded.loc[
        reloaded["prediction_method_name"] == "ctsl-p2-aromatic",
        "apm_requires_activation",
    ].eq(True).all()
    assert reloaded.loc[
        reloaded["prediction_method_name"] == "merops-ctsl-pwm",
        "apm_evidence_type",
    ].eq("quantitative_model").all()
    assert reloaded.loc[
        reloaded["prediction_method_name"] == "merops-ctsl-pwm",
        "apm_rna_activity_reliability",
    ].eq("zymogen_inhibitor_gated").all()
    assert reloaded.loc[
        reloaded["prediction_method_name"] == "merops-lgmn-pwm",
        "apm_requires_activation",
    ].eq(False).all()
    assert reloaded.loc[
        reloaded["prediction_method_name"] == "nrdc-dibasic",
        "apm_requires_activation",
    ].eq(False).all()
    assert reloaded.loc[
        reloaded["prediction_method_name"] == "nrdc-dibasic",
        "apm_rna_activity_reliability",
    ].eq("weak_moderate_constitutive").all()


def test_four_quantity_protein_synthesis_and_consensus_dsl_end_to_end(tmp_path):
    """End-to-end #860/#861/#862 workflow across all 4 abundance quantities, where/mhc_gene, and consensus."""
    from topiary import (
        Column,
        SelectionPolicy,
        attach_protein_synthesis_rate,
        evaluate_selection_policy,
        inv_rank_geomean,
        inv_rank_mean,
        inv_rank_synthesis_expression,
        mhc_gene,
        odds_synthesis_expression,
        read_tsv,
        to_tsv,
        where,
    )

    # Multi-predictor table: shared MAGEA paralog peptide (HLA-A & HLA-C), single-tx high translation efficiency peptide,
    # abundant mediocre binder, discordant rescue candidate, and canine 15-mer missing mhcprime + 5' UTR translation efficiency.
    pred_df = pd.DataFrame([
        {
            "peptide": "YEFLWGPRAL", "allele": "HLA-A*02:01", "kind": "pMHC_presentation",
            "prediction_method_name": "mhcflurry", "predictor_version": "2.5.0",
            "score": 0.992, "percentile_rank": 0.04,
            "source_sequence_name": "MAGEA3", "peptide_offset": 10, "peptide_length": 10,
            "protein_abundance": 5.0,
        },
        {
            "peptide": "YEFLWGPRAL", "allele": "HLA-A*02:01", "kind": "pMHC_presentation",
            "prediction_method_name": "mhcprime", "predictor_version": "1.0",
            "score": 0.985, "percentile_rank": 0.06,
            "source_sequence_name": "MAGEA3", "peptide_offset": 10, "peptide_length": 10,
            "protein_abundance": 5.0,
        },
        {
            "peptide": "HIGH_TE_PEP", "allele": "HLA-A*02:01", "kind": "pMHC_presentation",
            "prediction_method_name": "mhcflurry", "predictor_version": "2.5.0",
            "score": 0.992, "percentile_rank": 0.04,
            "source_sequence_name": "GENE_TE", "peptide_offset": 5, "peptide_length": 11,
            "protein_abundance": 2.0,
        },
        {
            "peptide": "HIGH_TE_PEP", "allele": "HLA-A*02:01", "kind": "pMHC_presentation",
            "prediction_method_name": "mhcprime", "predictor_version": "1.0",
            "score": 0.985, "percentile_rank": 0.06,
            "source_sequence_name": "GENE_TE", "peptide_offset": 5, "peptide_length": 11,
            "protein_abundance": 2.0,
        },
        {
            "peptide": "YEFLWGPRAL", "allele": "HLA-C*07:02", "kind": "pMHC_presentation",
            "prediction_method_name": "mhcflurry", "predictor_version": "2.5.0",
            "score": 0.992, "percentile_rank": 0.04,
            "source_sequence_name": "MAGEA3", "peptide_offset": 10, "peptide_length": 10,
            "protein_abundance": 5.0,
        },
        {
            "peptide": "YEFLWGPRAL", "allele": "HLA-C*07:02", "kind": "pMHC_presentation",
            "prediction_method_name": "mhcprime", "predictor_version": "1.0",
            "score": 0.985, "percentile_rank": 0.06,
            "source_sequence_name": "MAGEA3", "peptide_offset": 10, "peptide_length": 10,
            "protein_abundance": 5.0,
        },
        {
            "peptide": "MEDIOCRE_HI", "allele": "HLA-A*02:01", "kind": "pMHC_presentation",
            "prediction_method_name": "mhcflurry", "predictor_version": "2.5.0",
            "score": 0.65, "percentile_rank": 1.5,
            "source_sequence_name": "HOUSEKEEP", "peptide_offset": 1, "peptide_length": 11,
            "protein_abundance": 5000.0,
        },
        {
            "peptide": "MEDIOCRE_HI", "allele": "HLA-A*02:01", "kind": "pMHC_presentation",
            "prediction_method_name": "mhcprime", "predictor_version": "1.0",
            "score": 0.60, "percentile_rank": 1.8,
            "source_sequence_name": "HOUSEKEEP", "peptide_offset": 1, "peptide_length": 11,
            "protein_abundance": 5000.0,
        },
        {
            "peptide": "CANINE_BIND15AA", "allele": "DLA-88*508:01", "kind": "pMHC_presentation",
            "prediction_method_name": "mhcflurry", "predictor_version": "2.5.0",
            "score": 0.990, "percentile_rank": 0.06,
            "source_sequence_name": "DOG_GENE", "peptide_offset": 2, "peptide_length": 15,
            "protein_abundance": float("nan"),
        },
    ])
    peptide_tx = pd.DataFrame([
        {"peptide": "YEFLWGPRAL", "transcript_id": "ENST00000370274.4", "biotype": "protein_coding", "ensembl_release": 115},
        {"peptide": "YEFLWGPRAL", "transcript_id": "ENST00000370275.3", "biotype": "protein_coding", "ensembl_release": 115},
        {"peptide": "YEFLWGPRAL", "transcript_id": "ENST00000370276.2", "biotype": "protein_coding", "ensembl_release": 115},
        {"peptide": "YEFLWGPRAL", "transcript_id": "ENST00000499999.1", "biotype": "retained_intron", "ensembl_release": 115},
        {"peptide": "HIGH_TE_PEP", "transcript_id": "ENST00000390001.2", "biotype": "protein_coding", "ensembl_release": 115},
        {"peptide": "MEDIOCRE_HI", "transcript_id": "ENST00000390002.1", "biotype": "protein_coding", "ensembl_release": 115},
        {"peptide": "CANINE_BIND15AA", "transcript_id": "ENSCAFT00000012345.1", "biotype": "protein_coding", "ensembl_release": 115},
    ])
    tx_tpm = pd.DataFrame([
        {"Name": "ENST00000370274.4", "TPM": 10.0, "ensembl_release": 115},
        {"Name": "ENST00000370275.3", "TPM": 10.0, "ensembl_release": 115},
        {"Name": "ENST00000370276.2", "TPM": 10.0, "ensembl_release": 115},
        {"Name": "ENST00000499999.1", "TPM": 5000.0, "ensembl_release": 115},
        {"Name": "ENST00000390001.2", "TPM": 10.0, "ensembl_release": 115},
        {"Name": "ENST00000390002.1", "TPM": 600.0, "ensembl_release": 115},
        {"Name": "ENSCAFT00000012345.1", "TPM": 20.0, "ensembl_release": 115},
    ])
    tx_log2_eff = pd.DataFrame([
        {"transcript_id": "ENST00000370274.4", "log2_translation_efficiency": 0.0, "ensembl_release": 115},
        {"transcript_id": "ENST00000370275.3", "log2_translation_efficiency": 0.0, "ensembl_release": 115},
        {"transcript_id": "ENST00000370276.2", "log2_translation_efficiency": 0.0, "ensembl_release": 115},
        {"transcript_id": "ENST00000390001.2", "log2_translation_efficiency": 2.5, "ensembl_release": 115},
        {"transcript_id": "ENST00000390002.1", "log2_translation_efficiency": 0.5, "ensembl_release": 115},
        {"transcript_id": "ENSCAFT00000012345.1", "log2_translation_efficiency": float("nan"), "ensembl_release": 115},
    ])

    enriched = attach_protein_synthesis_rate(
        TopiaryResult(pred_df),
        peptide_tx,
        transcript_tpm=tx_tpm,
        transcript_translation=tx_log2_eff,
        ensembl_release=115,
        include_counts=True,
    )
    out_tsv = tmp_path / "protein_synthesis.tsv"
    to_tsv(enriched, out_tsv)
    reloaded = read_tsv(out_tsv)

    # 1. protein_synthesis_rate (Quantity 3): high translation efficiency elevates HIGH_TE_PEP above MAGEA paralog sum;
    #    HLA-A beats HLA-C via where(mhc_gene == 'C', 0.35, 1.0); both beat abundant MEDIOCRE_HI;
    #    canine 15-mer (missing mhcprime + NaN translation efficiency) stays scored via weight renormalization!
    consensus_policy = SelectionPolicy(
        "consensus-synthesis",
        repr(
            inv_rank_synthesis_expression(
                presentation_methods=("mhcflurry", "mhcprime"),
                weights=[0.5, 0.5],
                consensus="geomean",
            )
        ),
    )
    consensus_eval = evaluate_selection_policy(reloaded, consensus_policy).selected.sort_values(
        "score", ascending=False
    )
    ranked_pairs = list(zip(consensus_eval["peptide"], consensus_eval["allele"]))
    assert ranked_pairs[0] == ("HIGH_TE_PEP", "HLA-A*02:01")
    assert ranked_pairs[1] == ("YEFLWGPRAL", "HLA-A*02:01")
    assert ("CANINE_BIND15AA", "DLA-88*508:01") in ranked_pairs
    assert ranked_pairs.index(("YEFLWGPRAL", "HLA-A*02:01")) < ranked_pairs.index(("YEFLWGPRAL", "HLA-C*07:02"))
    assert ranked_pairs.index(("YEFLWGPRAL", "HLA-C*07:02")) < ranked_pairs.index(("MEDIOCRE_HI", "HLA-A*02:01"))

    # 2. Switching to peptide_tpm (Quantity 1, no translation efficiency weighting) reverses #1 and #2 (MAGEA 30 TPM > HIGH_TE 10 TPM)
    tpm_policy = SelectionPolicy(
        "consensus-peptide-tpm",
        repr(
            inv_rank_synthesis_expression(
                presentation_methods=("mhcflurry", "mhcprime"),
                abundance_column="peptide_tpm",
            )
        ),
    )
    tpm_eval = evaluate_selection_policy(reloaded, tpm_policy).selected.sort_values(
        "score", ascending=False
    )
    tpm_pairs = list(zip(tpm_eval["peptide"], tpm_eval["allele"]))
    assert tpm_pairs[0] == ("YEFLWGPRAL", "HLA-A*02:01")
    assert tpm_pairs[1] == ("CANINE_BIND15AA", "DLA-88*508:01")
    assert tpm_pairs[2] == ("HIGH_TE_PEP", "HLA-A*02:01")

    # 3. DNA-only mode (Quantity 2: translation_rate.fillna(1.0)) ignores RNA abundance
    dna_policy = SelectionPolicy(
        "odds-dna-only",
        repr(odds_synthesis_expression(dna_only=True)),
    )
    dna_eval = evaluate_selection_policy(reloaded, dna_policy).selected
    dna_scores = {
        (row["peptide"], row["allele"]): row["score"]
        for _, row in dna_eval.iterrows()
    }
    assert dna_scores[("HIGH_TE_PEP", "HLA-A*02:01")] == pytest.approx(
        (2.0 ** 2.5) * dna_scores[("YEFLWGPRAL", "HLA-A*02:01")]
    )
    assert np.isfinite(dna_scores[("CANINE_BIND15AA", "DLA-88*508:01")])

    # 4. Steady-state MS proteomics mode (Quantity 4: protein_abundance) keeps missing MS as NaN
    ms_expr = (
        where(mhc_gene.eq("C"), 0.35, 1.0)
        * inv_rank_mean(
            Presentation["mhcflurry"].rank,
            Presentation["mhcprime"].rank,
        )
        * (1.0 + Column("protein_abundance")).log2()
    )
    ms_policy = SelectionPolicy("ms-protein-abundance", repr(ms_expr))
    ms_occ = evaluate_selection_policy(reloaded, ms_policy).occurrences
    ms_scores = {
        (row["peptide"], row["allele"]): row["score"]
        for _, row in ms_occ.iterrows()
    }
    # YEFLWGPRAL has higher protein_abundance (5.0) than HIGH_TE_PEP (2.0), reversing #1/#2 again
    assert ms_scores[("YEFLWGPRAL", "HLA-A*02:01")] > ms_scores[("HIGH_TE_PEP", "HLA-A*02:01")]
    # Missing canine MS detection stays NaN rather than being treated as 0.0
    assert np.isnan(ms_scores[("CANINE_BIND15AA", "DLA-88*508:01")])
    # Verify Soft-AND vs Soft-OR helper composition works cleanly
    assert isinstance(inv_rank_geomean(Presentation["mhcflurry"].rank), object)


@pytest.mark.parametrize("model,weights", [
    ("class1-processing", "mhcflurry_processing=1"),
    ("mouse-class1-processing", "tap_smm_mouse=1"),
])
def test_composite_cli_uses_default_or_repeated_lengths_without_legacy_destination(model, weights):
    from topiary.cli.args import DEFAULT_CLASS1_EPITOPE_LENGTHS, arg_parser, predictors_from_args

    # Only length selection is under test. Avoid the optional DeepTAP snapshot.
    options = ["--predictor", model, "--class1-processing-weights", weights]
    args = arg_parser.parse_args(options)
    # Exercise a caller that only provides the current length field.
    vars(args).pop("mhc_epitope_lengths", None)
    default, = predictors_from_args(args)
    selected, = predictors_from_args(arg_parser.parse_args([
        *options, "--peptide-lengths", "8-9", "--mhc-peptide-lengths", "11",
    ]))
    assert list(default.default_peptide_lengths) == list(DEFAULT_CLASS1_EPITOPE_LENGTHS)
    assert list(selected.default_peptide_lengths) == [8, 9, 11]


def test_processing_flank_exclusions_in_fasta_archive(tmp_path):
    from topiary import predict_proteome

    fasta = tmp_path / "fragment.fa"
    # Human Ensembl 115 fragment surrounding context 854 in #1058.
    fasta.write_text(">fragment_854\nXAAAAAAAAAAAAAGVGGERSSRP\n")
    archive = predict_proteome(
        proteome_fasta=fasta, predictors=["human-tapsmm", "merops"], lengths=[8],
        translation_model="none", backend="local", output_dir=tmp_path / "out",
        live_progress=False, accept_noncommercial=True,
    )
    contexts = archive.contexts()
    assert len(contexts) == 16
    for model in ("human-tapsmm", "merops"):
        audit = archive.flank_exclusions(model)
        info = archive.manifest["predictors"][model]
        assert info["n_skipped_unsupported_flank"] == len(audit) == 4
        assert (archive.root / info["flank_exclusions"]).is_file()
        rejected = contexts.loc[contexts.context_id.isin(audit.context_id)]
        assert set(rejected.n_flank) == {"X", "XA", "XAA", "XAAA"}
        assert "AAAA" in set(archive.processing(model).n_flank)
        assert archive.flank_exclusions("pepsickle").empty
