"""Saved policy definitions replay the public candidate ranker unchanged."""

from dataclasses import FrozenInstanceError, replace
from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from topiary import (
    SelectionPolicy, combine_sources, read_selection_policy, write_selection_policy,
    resolve_selection_policy, evaluate_selection_policy, select_policy_representatives,
)
from .test_candidate_tables import source
from .test_api_consistency import SELECTION_POLICY_PATHS, POLICY_MAPPING_PATHS


def test_definition_is_immutable_and_file_preserves_every_setting(tmp_path):
    methods = {"affinity": "original"}
    versions = {("affinity", "original"): "1"}
    strata = ["source_label", "candidate_mhc_class"]
    profile = SelectionPolicy(
        "openvax-v1", "1 / affinity.value", filter_by="n_rna_alt >= 5",
        ascending=True, duplicates="worst", strata=strata,
        default_methods=methods, default_versions=versions,
    )
    before = profile.to_dict()
    methods.clear()
    versions.clear()
    strata.clear()
    assert profile.to_dict() == before
    with pytest.raises(FrozenInstanceError):
        profile.score_by = "0"
    with pytest.raises(TypeError):
        profile.default_methods["affinity"] = "other"
    path = tmp_path / "openvax-v1.json"
    write_selection_policy(profile, path)
    restored = read_selection_policy(path)
    assert restored == profile
    assert restored.sha256 == profile.sha256
    assert json.loads(path.read_text()) == before
    with pytest.raises(FileExistsError):
        write_selection_policy(replace(profile, score_by="affinity.value"), path)
    assert read_selection_policy(path) == profile
    assert replace(profile, score_by="affinity.value").sha256 != profile.sha256


@pytest.mark.parametrize("settings", [
    {"name": ""}, {"score_by": ""}, {"score_by": 1}, {"score_by": "(??"},
    {"filter_by": False}, {"ascending": "false"}, {"duplicates": []},
    {"strata": "source_label"}, {"strata": ["x", "x"]}, {"strata": [None]},
    {"default_methods": []}, {"default_methods": {"affinity": ""}},
    {"default_versions": {"affinity": "1"}},
])
def test_invalid_definition_rejected(settings):
    with pytest.raises((ValueError, SyntaxError)):
        SelectionPolicy(**dict({"name": "test-v1", "score_by": "affinity.value"}, **settings))


@pytest.mark.parametrize("change", [
    {"schema_version": 3}, {"schema_version": True}, {"unexpected": "setting"},
    {"default_versions": {}},
    {"default_versions": [{"kind": "affinity", "method": "original"}]},
    {"default_versions": [{"kind": "affinity", "method": "original", "version": "1"}] * 2},
])
def test_unknown_or_ambiguous_schema_rejected(change):
    definition = SelectionPolicy("test-v1", "affinity.value").to_dict()
    with pytest.raises(ValueError):
        SelectionPolicy.from_dict(dict(definition, **change))
    del definition["duplicates"]
    with pytest.raises(ValueError):
        SelectionPolicy.from_dict(definition)


def test_duplicate_json_keys_rejected(tmp_path):
    path = tmp_path / "ambiguous.json"
    path.write_text('{"name": "first", "name": "second"}')
    with pytest.raises(ValueError, match="Duplicate"):
        read_selection_policy(path)


def test_yaml_composition_resolves_once_and_preserves_null_vs_inheritance(tmp_path):
    base = yaml.safe_load('''
name: openvax-v1
score_by: 1 / affinity.value
filter_by: n_rna_alt >= 10
strata: [source_label, candidate_mhc_class]
default_methods:
  affinity: original
  proteasome_cleavage: cleavage_fixture
default_versions:
  - {kind: affinity, method: original, version: '1'}
''')
    override = yaml.safe_load('''
score_by: affinity.value
ascending: true
strata: []
default_methods:
  affinity: alternative
default_versions: []
''')
    # Match Vaxrank's authoring rule, which belongs to the consumer. Topiary
    # receives the composed subtree, never its YAML files or merge algorithm.
    composed = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(composed.get(key), dict):
            composed[key].update(value)
        else:
            composed[key] = value
    policy = resolve_selection_policy(composed)
    assert policy.name == "openvax-v1"
    assert policy.filter_by == base["filter_by"]  # omitted override inherits
    assert policy.strata == ()  # lists replace, never concatenate
    assert policy.default_versions == {}
    assert dict(policy.default_methods) == {"affinity": "alternative", "proteasome_cleavage": "cleavage_fixture"}
    assert policy.sha256 != resolve_selection_policy(base).sha256
    changed_filter = resolve_selection_policy(dict(composed, filter_by="n_rna_alt >= 1"))
    assert changed_filter.filter_by == "n_rna_alt >= 1"  # replace, never AND
    no_filter = resolve_selection_policy(dict(composed, filter_by=None))
    assert no_filter.filter_by is None
    evidence = combine_sources({"one": source()}, sample_name="patient")
    assert len(select_policy_representatives(evaluate_selection_policy(evidence, policy))) == 1
    assert len(select_policy_representatives(evaluate_selection_policy(evidence, no_filter))) == 2
    path = tmp_path / "policy.json"
    write_selection_policy(policy, path)
    for decode in (json.loads, yaml.safe_load):
        definition = decode(path.read_text())
        for resolve in POLICY_MAPPING_PATHS:
            restored = resolve(definition)
            assert restored.to_dict() == policy.to_dict()
            assert restored.sha256 == read_selection_policy(path).sha256
            left = select_policy_representatives(evaluate_selection_policy(evidence, restored))
            right = select_policy_representatives(evaluate_selection_policy(evidence, policy))
            pd.testing.assert_frame_equal(left, right)


def test_saved_complete_defaults_survive_changed_constructor_defaults(monkeypatch):
    saved = SelectionPolicy("frozen-v1", "affinity.value").to_dict()
    monkeypatch.setattr(SelectionPolicy.__init__, "__defaults__", (None, True, "best", (), None, None, None, None, (), (), "exclude"))
    assert SelectionPolicy("new-defaults", "affinity.value").ascending is True
    for resolve in POLICY_MAPPING_PATHS:
        assert resolve(saved).to_dict() == saved


def test_derivation_and_execution_provenance_are_distinct_and_detached(tmp_path):
    from topiary import __version__
    from .test_api_consistency import DELIMITED_IO_PATHS

    original = source(predictor_version=None)
    original.topiary_version = "historical"
    evidence = combine_sources({"one": original}, sample_name="patient")
    policy = SelectionPolicy("openvax-v1", "affinity.value")
    provenance = {"base_sha256": "base-digest", "overrides": [{"file": "overrides.yaml", "sha256": "file-digest"}]}
    evaluation = evaluate_selection_policy(evidence, policy, provenance=provenance)
    ranked = evaluation.evidence
    record = deepcopy(ranked.extra["policy_evaluation"])
    provenance["overrides"].clear()
    assert record["provenance"]["overrides"]
    assert record["sha256"] == policy.sha256
    assert record["definition"] == policy.to_dict()
    assert record["topiary_version"] == __version__
    assert record["input_topiary_version"] == "historical"
    assert "execution" not in policy.to_dict()
    for suffix, writer, method, reader in DELIMITED_IO_PATHS:
        path = tmp_path / ("ranked." + suffix)
        writer(ranked, path)
        assert reader(path).extra["policy_evaluation"] == record
    assert "policy_evaluation" not in evidence.extra


@pytest.mark.parametrize("configuration,field", [
    ({"score_by": "1"}, "name"), ({"name": "test"}, "score_by"),
    ({"name": "test", "score_by": "1", "typo": 1}, "typo"),
    ({"name": "test", "score_by": "??"}, "score_by"),
    ({"name": "test", "score_by": "1", "filter_by": "??"}, "filter_by"),
])
def test_authoring_errors_identify_the_field(configuration, field):
    with pytest.raises(ValueError, match=field):
        resolve_selection_policy(configuration)


@pytest.mark.parametrize("settings", [
    {}, {"ascending": True}, {"filter_by": "n_rna_alt >= 10"},
    {"filter_by": "n_rna_alt > 100"}, {"duplicates": "best"},
    {"duplicates": "worst"}, {"strata": ()},
    {"strata": ("source_label", "candidate_mhc_class")},
    {"default_methods": {"affinity": "original"},
     "default_versions": {("affinity", "original"): "1"}},
])
@pytest.mark.parametrize("case", ["ordinary", "missing", "conflicting", "empty"])
def test_profile_and_direct_ranker_agree(case, settings):
    inputs = {"one": source(values=(50., np.nan) if case == "missing" else (50., 500.))}
    if case == "conflicting":
        inputs["two"] = source(values=(60., 600.))
    if case == "empty":
        inputs = {}
    evidence = combine_sources(inputs, sample_name="patient")
    original = evidence.df.copy(deep=True)
    profile = SelectionPolicy("test-v1", "affinity.value", **settings)
    direct, replay = SELECTION_POLICY_PATHS
    calls = (lambda: direct(evidence, profile.score_by, **settings),
             lambda: replay(evidence, profile))
    outputs, errors = [], []
    for call in calls:
        try:
            outputs.append(call())
            errors.append(None)
        except ValueError as error:
            errors.append((type(error), str(error)))
    assert (errors[0] is None) == (errors[1] is None), errors
    if len(outputs) == 2:
        direct_df, replay_df = outputs
        assert direct_df["candidate_id"].tolist() == replay_df["candidate_id"].tolist()
        assert direct_df["peptide"].tolist() == replay_df["peptide"].tolist()
        np.testing.assert_allclose(
            direct_df["candidate_score"].to_numpy(dtype=float),
            replay_df["score"].to_numpy(dtype=float),
            equal_nan=True,
        )
    pd.testing.assert_frame_equal(evidence.df, original)


def test_profile_model_and_version_selections_change_results():
    from topiary import TopiaryResult

    rows = pd.concat([
        source(values=(50., 500.)).df,
        source(values=(900., 10.), predictor_version="2").df,
        source(values=(800., 20.), prediction_method_name="alternative").df,
    ], ignore_index=True)
    evidence = combine_sources({"one": TopiaryResult(rows)}, sample_name="patient")
    direct, replay = SELECTION_POLICY_PATHS
    orders = []
    for method, version in (("original", "1"), ("original", "2"), ("alternative", "1")):
        settings = dict(ascending=True, default_methods={"affinity": method},
                        default_versions={("affinity", method): version})
        profile = SelectionPolicy("selection", "affinity.value", **settings)
        replayed = replay(evidence, profile)
        direct_df = direct(evidence, profile.score_by, **settings)
        assert replayed["candidate_id"].tolist() == direct_df["candidate_id"].tolist()
        assert replayed["peptide"].tolist() == direct_df["peptide"].tolist()
        np.testing.assert_allclose(
            replayed["score"].to_numpy(dtype=float),
            direct_df["candidate_score"].to_numpy(dtype=float),
            equal_nan=True,
        )
        orders.append(replayed.peptide.tolist())
    assert orders == [["SIINFEKL", "GILGFVFTL"], ["GILGFVFTL", "SIINFEKL"], ["GILGFVFTL", "SIINFEKL"]]
