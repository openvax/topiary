"""Consistency tests for entry points that must behave identically.

Historically, several divergence bugs passed per-function unit tests because
each entry point was tested in isolation:

- ``attach_rna_evidence`` let pandas align a misaligned Series (all-null
  column), whereas ``attach_dna_evidence`` assigned positionally (misaligned
  column).
- pVACseq's aggregated and all-epitopes branches attached read evidence
  under different vocabularies.
- ``CachedPredictor.concat`` raised on any duplicate key while the
  constructor accepted contradictory rows silently (topiary#231).

Where multiple entry points must coexist because their input/output shape or
format genuinely differs (e.g., RNA vs DNA evidence, TSV vs CSV, Python DSL
vs string DSL, scalar vs DataFrame), test them together here over the same
inputs and edge cases.
"""

import dataclasses
from dataclasses import dataclass, field
import gzip
from importlib.metadata import requires
import json
from types import SimpleNamespace
from typing import Callable, Dict, Tuple

import numpy as np
import pandas as pd
from osteosarc import parse_variants
from scripts.osteosarc_variant_audit import reference_genome, variant_inventory
import pytest
from packaging.requirements import Requirement
from mhctools import RandomBindingPredictor

from topiary.evidence import (
    RENAMED_COLUMNS,
    attach_dna_evidence,
    attach_rna_evidence,
)
from topiary.rna import load_cufflinks_dataframe
from topiary.rna import load_transcript_fpkm_dict_from_gtf
from topiary.rna.expression_loader import load_expression, load_expression_from_spec
from topiary import (
    prediction_flanks_match, prediction_matches_protein_context,
    APPROXIMATED, MEASURED, CachedPredictor, HistoricalPredictor, ProteinFragment, TopiaryPredictor, from_predictions, fragments_from_variants,
    read_fragments, read_pvacseq, write_fragments, unique_fragments, fragments_from_effects,
    read_exacto, read_exacto_fragments,
    describe_isovar_result, fragment_from_isovar_result, TopiaryResult,
    to_tsv, to_csv, read_tsv, read_csv,
    read_isovar_hypotheses,
    read_isovar_patient_background_pairs,
    combine_sources, rank_candidates, evaluate_scores,
    SelectionPolicy, resolve_selection_policy, evaluate_selection_policy,
    select_policy_representatives,
    EvalContext, evaluate_filter, policy_coverage, compare_policy_evaluations,
    predict_peptide_occurrences, predict_protein_batch,
    self_matches_in_windows,
    Affinity, Column, apply_filter, apply_sort,
    Foreignness, peptide_view,
    parse as parse_dsl,
    add_peptide_properties,
    peptide_properties,
)
from topiary import from_cleavage_results
from topiary import model_from_spec
from topiary.io_isovar import _check_isovar
from topiary import SelfProteome, iter_fasta_records
from topiary.inputs import read_fasta, read_peptide_fasta
from topiary.sources import _check_pirlygenes
from topiary import sources
import topiary.dependencies as dependencies
from .pvacseq_corpus_helpers import REPORTS as PVACSEQ_REPORTS, ROOT as PVACSEQ_ROOT
from .osteosarc_helpers import load_osteosarc
from .sid_data import sid_data_root


MODEL_SPEC_PATHS = (
    model_from_spec,
    lambda spec, alleles=None: TopiaryPredictor(models=spec, alleles=alleles).models[0],
    lambda spec, alleles=None: TopiaryPredictor(models=[spec], alleles=alleles).models[0],
)


SELF_MATCH_PATHS = (
    lambda reference, peptides, **options: reference.match_candidates(peptides, **options),
)
SELF_BINDING_PATHS = (
    lambda reference, peptides, **options: reference.binding_evidence(peptides, **options),
)
ATTACH_SELF_EVIDENCE_PATHS = (
    lambda result, self_evidence: result.attach_self_evidence(self_evidence),
)
SELF_WINDOW_PATHS = (
    lambda reference, peptides, **options: reference.match_candidates(peptides, **options),
    lambda reference, peptides, **options: self_matches_in_windows(
        {str(index): peptide for index, peptide in enumerate(peptides)}, reference,
        peptide_lengths=[len(peptides[0])], **options),
)
PEPTIDE_PROPERTIES_PATHS = (
    lambda peptides, **options: [peptide_properties(p, **options) for p in peptides],
    lambda peptides, **options: add_peptide_properties(
        pd.DataFrame({"peptide": list(peptides)}), **options
    ).drop(columns=["peptide"]).to_dict(orient="records"),
)


@dataclass(frozen=True)
class EquivalentPair:
    """Two callables that must behave identically on the args they share.

    Parameters
    ----------
    name : str
        Shown in test ids.
    left, right : callable
        Both take a DataFrame first and the shared arguments by keyword.
    shared : dict
        Left's argument name -> right's name for the same quantity. Names
        differ legitimately (``overlapping`` vs ``depth``); what must not
        differ is what they do with the value.
    """

    name: str
    left: Callable
    right: Callable
    shared: Dict[str, str] = field(default_factory=dict)

    def calls(self, arg, value):
        """``((fn, kwargs), (fn, kwargs))`` passing *value* as *arg*."""
        return (
            (self.left, {arg: value}),
            (self.right, {self.shared[arg]: value}),
        )


EQUIVALENT_PAIRS = (
    EquivalentPair(
        name="rna/dna evidence",
        left=attach_rna_evidence,
        right=attach_dna_evidence,
        # RNA calls the coverage argument `overlapping`, DNA calls it
        # `depth`; they are the same quantity per assay.
        shared={"overlapping": "depth", "vaf": "vaf"},
    ),
)


GENE_SEQUENCE_SOURCE_PATHS = (
    lambda: sources.sequences_from_gene_names(["GENE"]),
    lambda: sources.sequences_from_gene_ids(["GENE_ID"]),
    sources.cta_sequences,
    lambda: sources.tissue_expressed_sequences(["testis"]),
)


def _protein_change_reference(species, release):
    from topiary.cli.protein_changes import genome_from_args
    return genome_from_args(SimpleNamespace(
        genome=None, species=species, ensembl_release=release))


SEQUENCE_REFERENCE_PATHS = (sources.ensembl_genome, _protein_change_reference)


@pytest.mark.parametrize("species,release,expected_species,expected_release", [
    ("human", None, "homo_sapiens", None),
    ("Homo sapiens", 75, "homo_sapiens", 75),
    ("Mus musculus", 102, "mus_musculus", 102),
    ("mouse", None, "mus_musculus", None),
])
def test_sequence_and_protein_change_sources_share_reference_defaults(
    species, release, expected_species, expected_release
):
    import pyensembl
    genomes = []
    for resolve in SEQUENCE_REFERENCE_PATHS:
        if species == "mouse" and release is None:
            with pytest.raises(ValueError, match="specify release"):
                resolve(species=species, release=release)
        else:
            genomes.append(resolve(species=species, release=release))
    if genomes:
        assert genomes[0] == genomes[1]
        assert genomes[0].species.latin_name == expected_species
        assert genomes[0].release == (
            pyensembl.ensembl_grch38.release if expected_release is None else expected_release)


ANTIGEN_SEQUENCE_INPUT_PATHS = (
    ("cta", lambda fasta: ["--cta"]),
    ("gene-name", lambda fasta: ["--gene-names", "GENE"]),
    ("gene-id", lambda fasta: ["--gene-ids", "TARGET"]),
    ("fasta", lambda fasta: ["--fasta", str(fasta)]),
)


@pytest.mark.parametrize("exclusion_mode,excluded_peptides", [
    ("exact", {"MNPQRSTVW"}),
    ("substring", {"MNPQRSTVW", "NPQRSTVWY"}),
])
def test_antigen_sources_share_prediction_filter_rank_and_exclusion(
        monkeypatch, tmp_path, exclusion_mode, excluded_peptides):
    """The same protein must undergo the same decisions regardless of its source."""
    from topiary.cli import args as cli
    from .test_protein_fallback import ProteinModel

    sequence = "MNPQRSTVWYACDEFGHIK"
    excluded_peptide = sequence[:9]
    target = SimpleNamespace(id="TARGET", name="GENE", transcripts=[
        SimpleNamespace(id="partial", protein_sequence="X" + "A" * 40,
                        biotype="protein_coding", complete=False),
        SimpleNamespace(id="complete", protein_sequence=sequence, biotype="protein_coding", complete=True),
    ])
    tissue = SimpleNamespace(id="TISSUE", name="NORMAL", transcripts=[
        SimpleNamespace(id="partial-normal", protein_sequence="X" + "A" * 40,
                        biotype="protein_coding", complete=False),
        SimpleNamespace(id="complete-normal", protein_sequence=excluded_peptide,
                        biotype="protein_coding", complete=True),
    ])
    genome = SimpleNamespace(
        genes_by_name=lambda name: [target],
        gene_by_id=lambda ident: {"TARGET": target, "TISSUE": tissue}[ident],
    )
    monkeypatch.setattr(sources, "ensembl_genome", lambda *a: genome)
    monkeypatch.setattr(sources, "cta_gene_ids", lambda: {target.id})
    monkeypatch.setattr(sources, "tissue_expressed_gene_ids", lambda *a, **k: {tissue.id})
    # Use mhctools' real protein scanner with deterministic flank-dependent
    # measurements. Source loading, Topiary prediction, DSL and exclusions run.
    monkeypatch.setattr(cli, "predictors_from_args", lambda args: [ProteinModel()])
    fasta = tmp_path / "antigen.fasta"
    fasta.write_text(f">GENE|complete\n{sequence}\n")
    filtered = ["--filter-by", "affinity.value <= 350"]
    ranked = filtered + ["--sort-by", "affinity.value", "--sort-direction", "asc"]
    settings = {
        "all": [], "filtered": filtered, "ranked": ranked,
        "excluded": ranked + ["--exclude-tissues", "testis", "--exclude-mode", exclusion_mode],
    }
    results = {}
    for setting, options in settings.items():
        frames = []
        for name, input_args in ANTIGEN_SEQUENCE_INPUT_PATHS:
            args = cli.arg_parser.parse_args([
                "--mhc-predictor", "random", "--mhc-alleles", "HLA-A*02:01",
                *input_args(fasta), *options,
            ])
            frame = cli.predict_epitopes_from_args(args).reset_index(drop=True)
            assert set(frame.source_sequence_name) == {"GENE|complete"}, name
            for row in frame.itertuples():
                assert row.peptide == sequence[row.peptide_offset:row.peptide_offset + len(row.peptide)]
            frames.append(frame)
        for other in frames[1:]:
            pd.testing.assert_frame_equal(frames[0], other)
        results[setting] = frames[0]

    assert len(results["all"]) == len(sequence) - 9 + 1
    assert 0 < len(results["filtered"]) < len(results["all"])
    assert set(results["filtered"].peptide) == set(results["ranked"].peptide)
    assert results["ranked"].value.tolist() == sorted(results["ranked"].value)
    assert results["filtered"].value.tolist() != results["ranked"].value.tolist()
    assert excluded_peptide in set(results["ranked"].peptide)
    assert set(results["excluded"].peptide) == set(results["ranked"].peptide) - excluded_peptides


@pytest.mark.parametrize("complete_start", [False, True])
def test_gene_sequence_sources_agree_on_transcript_preference(monkeypatch, complete_start):
    short = SimpleNamespace(id="short", protein_sequence="MACDEFGHIK",
                            biotype="protein_coding", complete=complete_start)
    long = SimpleNamespace(id="long", protein_sequence="MMNPQRSTVWYACDEFGHIK",
                           biotype="protein_coding", complete=False)
    gene = SimpleNamespace(id="GENE_ID", name="GENE", transcripts=[long, short])
    genome = SimpleNamespace(genes_by_name=lambda name: [gene], gene_by_id=lambda ident: gene)
    monkeypatch.setattr(sources, "ensembl_genome", lambda *args: genome)
    monkeypatch.setattr(sources, "cta_gene_ids", lambda: {gene.id})
    monkeypatch.setattr(sources, "tissue_expressed_gene_ids", lambda *a, **k: {gene.id})
    chosen = short if complete_start else long
    expected = {f"GENE|{chosen.id}": chosen.protein_sequence}
    assert [load() for load in GENE_SEQUENCE_SOURCE_PATHS] == [expected] * 4


def gene_source_transcript_id(load):
    """The transcript a gene sequence source chose, out of its "GENE|ID" key."""
    (key,) = load()
    return key.split("|")[1]


def protein_change_transcript_id():
    """The transcript --protein-change chose for the same gene."""
    from topiary.cli.protein_changes import protein_change_effects_from_args

    effects = protein_change_effects_from_args(SimpleNamespace(
        genome=None, species="human", ensembl_release=None,
        protein_change=[("GENE", "M5K")]))
    (effect,) = effects
    return effect.transcript.id


TRANSCRIPT_CHOICE_PATHS = tuple(
    (name, lambda load=load: gene_source_transcript_id(load))
    for name, load in zip(("gene-name", "gene-id", "cta", "tissue"),
                          GENE_SEQUENCE_SOURCE_PATHS)
) + (("protein-change", protein_change_transcript_id),)


@pytest.mark.parametrize("complete_start", [False, True])
def test_antigen_and_protein_change_doors_choose_the_same_transcript(
        monkeypatch, complete_start):
    """Naming a gene and naming a change in it must reach one transcript.

    Both translations carry the M that `M5K` names, so both are candidates
    for the protein change and the choice is the only thing under test.
    """
    short = SimpleNamespace(id="ENST01", name="GENE-001", protein_sequence="ACDEMGHIK",
                            biotype="protein_coding", complete=complete_start,
                            is_protein_coding=True, sequence="A" * 27)
    long = SimpleNamespace(id="ENST02", name="GENE-002",
                           protein_sequence="ACDEMGHIK" + "G" * 20,
                           biotype="protein_coding", complete=False,
                           is_protein_coding=True, sequence="A" * 87)
    gene = SimpleNamespace(id="GENE_ID", gene_id="GENE_ID", name="GENE",
                           gene_name="GENE", transcripts=[long, short])
    for transcript in gene.transcripts:
        transcript.gene = gene
    genome = SimpleNamespace(genes_by_name=lambda name: [gene],
                             gene_by_id=lambda ident: gene,
                             gene_names=lambda: {"GENE"})
    monkeypatch.setattr(sources, "ensembl_genome", lambda *args, **kwargs: genome)
    monkeypatch.setattr(sources, "cta_gene_ids", lambda: {gene.id})
    monkeypatch.setattr(sources, "tissue_expressed_gene_ids", lambda *a, **k: {gene.id})

    chosen = short if complete_start else long
    assert [door() for _, door in TRANSCRIPT_CHOICE_PATHS] == [chosen.id] * 5


def protein_inputs_through_model(model, sequences):
    return from_predictions(model.predict_proteins_dataframe(sequences))


def protein_inputs_through_topiary(model, sequences):
    return TopiaryPredictor(models=model, protein_x_policy="allow").predict_from_named_sequences(sequences)


# Opting in to X must preserve the configured model/cache's accepted inputs.
PROTEIN_INPUT_PREDICTION_PATHS = (
    protein_inputs_through_model,
    protein_inputs_through_topiary,
    lambda model, sequences: from_predictions(predict_protein_batch(model, sequences)),
)


@pytest.mark.parametrize("sequence", ["MAAGVTDVGMXVATGSWDSFLK", "MAAGVTDVGMAVATGSWDSFLK"])
def test_panel_step_windows_match_standalone_and_cache(sequence, tmp_path):
    from mhctools import Panel
    from topiary import protein_scan_flank_lengths, predict_x_free_proteins
    from .test_protein_fallback import ProteinModel

    left, right = ProteinModel(lengths=(9,)), ProteinModel(lengths=(9,))
    left.method, left.n_flank_length, left.c_flank_length = "left", 3, 1
    right.method, right.n_flank_length, right.c_flank_length = "right", 1, 2
    panel = Panel([left, Panel([right])])
    assert protein_scan_flank_lengths(panel) == (3, 2)
    inputs = {"a": sequence, "b": "MAAGVTDVGMAV"}
    cols = ["source_sequence_name", "peptide_offset", "peptide", "n_flank", "c_flank",
            "value", "score", "prediction_n_flank_limit", "prediction_c_flank_limit"]

    def scan(model):
        return TopiaryPredictor(models=model, protein_x_policy="windows").predict_from_named_sequences(inputs)

    mixed = scan(panel)
    for step in (left, right):
        expected = scan(step)[cols].set_index(cols[:2]).sort_index()
        part = mixed.loc[mixed.prediction_method_name == step.method]
        cache = CachedPredictor.from_dataframe(part)
        path = tmp_path / f"{step.method}.parquet"
        cache.save(path)
        replay = CachedPredictor.from_topiary_output(path)
        assert replay.protein_window_flank_limits() == step.protein_flank_lengths()
        for frame in (part, scan(replay), predict_x_free_proteins(Panel([step]), inputs)):
            observed = frame[cols].set_index(cols[:2]).sort_index()
            pd.testing.assert_frame_equal(observed, expected, check_dtype=False)


def test_panel_peptide_only_windows_use_outer_lengths_and_original_offsets():
    from mhctools import Calis, Panel
    from topiary import predict_protein_windows

    step = RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[8])
    panel = Panel([Panel([step]), Calis], default_peptide_lengths=9)
    inputs = {"p": "MAAGVTDVGMXVATGSWDSFLK"}
    df = TopiaryPredictor(models=panel, protein_x_policy="windows").predict_from_named_sequences(inputs)
    assert df.peptide_offset.tolist() == [0, 0, 1, 1, 11, 11, 12, 12, 13, 13]
    assert df.peptide_length.eq(9).all()
    assert df.prediction_flanks_supplied.eq(False).all()
    assert not df.peptide.str.contains("X").any()
    assert step.default_peptide_lengths == [8]
    assert predict_protein_windows(panel, inputs, []).empty


HUMAN_REFERENCE_PATHS = (
    ("audit", lambda cache: reference_genome(sid_data_root("osteosarc_all_variants"), cache)),
    ("six-locus", lambda cache: next(iter(load_osteosarc(cache)[0].values())).genome),
    ("indels", lambda cache: next(iter(load_osteosarc(cache, "osteosarc_indels")[0].values())).genome),
)


@pytest.mark.isovar
@pytest.mark.parametrize("name,load", HUMAN_REFERENCE_PATHS, ids=[p[0] for p in HUMAN_REFERENCE_PATHS])
def test_human_reference_subsets_select_compartment_specific_genetic_codes(name, load, tmp_path):
    """Every human subset must retain the nuclear/mitochondrial distinction.

    NCBI tables 1 and 2 translate ATA/TGA as I/stop and M/W respectively:
    https://www.ncbi.nlm.nih.gov/Taxonomy/Utils/wprintgc.cgi#SG2
    Real MT-ND5 reconstruction and repeated-hypothesis replay are also checked
    in the all-variant audit and consumer workflows (#497).
    """
    from varcode.effects.codon_tables import codon_table_for_transcript, translate_sequence

    genome = load(tmp_path)
    for contig, expected in (("1", "I*"), ("MT", "MW")):
        table = codon_table_for_transcript(SimpleNamespace(genome=genome, contig=contig))
        assert translate_sequence("ATATGA", table, to_stop=False) == expected


# Both public Cufflinks readers must expose the same expression values.
CUFFLINKS_FPKM_PATHS = (
    ("dataframe", lambda *a, **kw: load_cufflinks_dataframe(*a, **kw).set_index("id").fpkm.to_dict()),
    ("expression", lambda path: load_expression(path).set_index("tracking_id")["FPKM"].to_dict()),
)


@pytest.mark.parametrize("fixture", ["genes.fpkm_tracking", "isoforms.fpkm_tracking"])
def test_cufflinks_fpkm_loaders_agree_on_fixtures(fixture):
    from .data import data_path

    path = data_path(fixture)
    results = {name: reader(path) for name, reader in CUFFLINKS_FPKM_PATHS}
    expected = results["dataframe"]
    assert expected
    for name, actual in results.items():
        assert actual == expected, name


# Both public StringTie readers must retain the same transcript FPKM values.
GTF_FPKM_PATHS = (
    ("values", load_transcript_fpkm_dict_from_gtf),
    ("dataframe", lambda path: load_expression(
        path, val_cols="FPKM").set_index("reference_id")["FPKM"].to_dict()),
)


# File and CLI-spec expression readers must expose identical measurements.
EXPRESSION_INPUT_PATHS = (
    ("file", lambda path, **columns: load_expression(path, **columns)),
    ("spec", lambda path, **columns: load_expression_from_spec(
        str(path) + (":" + columns["id_col"] + ":" + columns["val_cols"]
                     if columns else ""))[2]),
)


@pytest.mark.parametrize("suffix,separator", [("csv", ","), ("tsv", "\t")])
@pytest.mark.parametrize("n_rows", [0, 1, 4])
@pytest.mark.parametrize("explicit", [False, True])
def test_short_expression_input_doors_agree(tmp_path, suffix, separator, n_rows, explicit):
    path = tmp_path / ("expression." + suffix)
    ids = [f"ENSG{index:011d}" for index in range(n_rows)]
    # Comments and blank lines are not expression observations.
    path.write_text("# expression fixture\n\n" + separator.join(["gene_id", "TPM"]) + "\n"
                    + "".join(separator.join([identity, str(index * 2.5)]) + "\n"
                              for index, identity in enumerate(ids)) + "\n")
    columns = {"id_col": "gene_id", "val_cols": "TPM"} if explicit else {}
    results = []
    for _, door in EXPRESSION_INPUT_PATHS:
        if not explicit and not n_rows:
            # A header has no numeric measurements from which to infer a
            # value column. Both doors must ask for that declaration.
            with pytest.raises(ValueError, match="No numeric columns"):
                door(path, **columns)
        else:
            result = door(path, **columns)
            assert result.gene_id.tolist() == ids
            assert result.TPM.tolist() == [index * 2.5 for index in range(n_rows)]
            results.append(result)
    if results:
        pd.testing.assert_frame_equal(*results)


# Drive mapping, JSON and gzip-compressed JSON through the same hypothesis
# validation battery.
def _read_isovar_hypotheses_gzip(export, path):
    gzip_path = path.with_suffix(path.suffix + ".gz")
    with gzip.open(gzip_path, "wt", encoding="utf-8") as handle:
        json.dump(export, handle)
    return read_isovar_hypotheses(gzip_path, tag="hypotheses")


ISOVAR_HYPOTHESIS_INPUT_PATHS = (
    ("mapping", lambda export, path: read_isovar_hypotheses(export, tag="hypotheses")),
    ("json", lambda export, path: read_isovar_hypotheses(path, tag="hypotheses")),
    ("gzip", _read_isovar_hypotheses_gzip),
)

# Mapping, JSON and the producer CLI's default JSON.gz output must retain the
# same patient-background identities, unavailable states and evidence records.
ISOVAR_PATIENT_BACKGROUND_INPUT_PATHS = (
    ("mapping", lambda export, path, gzip_path: read_isovar_patient_background_pairs(
        export, tag="pairs")),
    ("json", lambda export, path, gzip_path: read_isovar_patient_background_pairs(path)),
    ("gzip", lambda export, path, gzip_path: read_isovar_patient_background_pairs(gzip_path)),
)


def _protein_support_record(support):
    from .test_isovar_hypotheses import hypothesis_export
    export = hypothesis_export("protein-v2")
    export["events"][0]["protein_hypotheses"][0]["rna_support"] = support
    return read_isovar_hypotheses(export)


ISOVAR_RNA_SUPPORT_PATHS = (_protein_support_record,)


# Both file formats expose a function and a result method. Drive all four
# through the same metadata validation and write/read battery in test_io.py.
DELIMITED_IO_PATHS = (
    ("tsv", to_tsv, TopiaryResult.to_tsv, read_tsv),
    ("csv", to_csv, TopiaryResult.to_csv, read_csv),
)


# Candidate ranking must use the same feature/prediction semantics as the
# lower-level DSL scorer that downstream consumers already call.
CANDIDATE_SCORE_PATHS = (rank_candidates, evaluate_scores)

# Named policy replay must preserve the existing candidate ranker's decisions.
# Both receive the same settings in test_selection_policy.py.
SELECTION_POLICY_PATHS = (
    rank_candidates,
    lambda evidence, policy, **kw: select_policy_representatives(
        evaluate_selection_policy(evidence, policy, **kw)
    ),
)

# Complete definitions resolve identically whether decoded from a saved file
# or encountered in an already-composed authoring configuration.
POLICY_MAPPING_PATHS = (SelectionPolicy.from_dict, resolve_selection_policy)

# Full occurrence decisions must match the public context/filter path, including
# sparse genotype projection. Driven by test_policy_evaluation.py.
OCCURRENCE_POLICY_PATHS = (evaluate_selection_policy, EvalContext)
FILTER_DECISION_PATHS = (evaluate_filter, apply_filter)

# Both public expression renderers must preserve evaluation. The shared
# original-versus-reparsed battery lives in test_dsl_roundtrip.py.
# Categorical literals and saved-policy replay use this same pair, including
# negation and escaped strings (test_categorical_roundtrip.py).
DSL_RENDER_PATHS = (repr, lambda node: node.to_expr_string())

# Coverage summaries and common-set comparisons must agree on assessability.
POLICY_COVERAGE_PATHS = (policy_coverage, compare_policy_evaluations)

# Explicit occurrence and named-peptide calls agree when context is the same.
# Driven by test_peptide_occurrences.py; source coordinates differ legitimately.
PEPTIDE_OCCURRENCE_PATHS = (
    predict_peptide_occurrences,
    lambda occurrences, model, predict_wt=False, **kwargs: TopiaryPredictor(
        models=model, predict_wt=predict_wt).predict_from_peptide_occurrences(occurrences, **kwargs),
)
NAMED_OCCURRENCE_PATHS = (
    lambda names, model: TopiaryPredictor(models=model).predict_from_named_peptides(names),
    lambda names, model: predict_peptide_occurrences(
        pd.DataFrame([dict(prediction_id=name, peptide=peptide, peptide_offset=0)
                      for name, peptide in names.items()]), model, use_flanks=False),
)

# Genomic variants and already-resolved mutation effects must make the same
# prediction/filtering decisions for the same biological change. Identity and
# input provenance legitimately differ; their measurements must not.
MUTATION_PREDICTION_PATHS = (
    (
        "variant",
        lambda predictor, variants, effects, **kwargs: (
            predictor.predict_from_variants(variants, **kwargs)
        ),
    ),
    (
        "effect",
        lambda predictor, variants, effects, **kwargs: (
            predictor.predict_from_mutation_effects(effects, **kwargs)
        ),
    ),
)

# Exporting the translated fragment must preserve the scanned peptide set.
# The unified CLI uses fragment-relative offsets, the ordinary one uses
# absolute protein offsets. Compare sequences and target overlap.
MUTATION_CLI_PATHS = (
    lambda path: [],
    lambda path: ["--output-fragments", str(path)],
)


def _transcript_expression_data(expression):
    if not expression:
        return None
    df = pd.DataFrame(
        list(expression.items()), columns=["transcript_id", "FPKM"]
    )
    return {
        "gene": [],
        "transcript": [("transcript", "transcript_id", df)],
        "variant": [],
    }


# Reference translation and the mutation predictor must select the same
# concrete Varcode comparison, including candidate-bearing ordinary effects.
# Driven by the real Varcode 11 regressions in test_consumer_workflows.py.
VARCODE_FRAGMENT_PATHS = (
    lambda predictor, effects, expression: predictor.predict_from_mutation_effects(
        effects, expression_data=_transcript_expression_data(expression)),
    lambda predictor, effects, expression: predictor.predict_from_fragments(
        fragments_from_effects(effects, predictor.padding_around_mutation,
                               transcript_expression=expression)),
)


def test_orf_imports_agree_on_scored_and_silent_outcomes():
    import orfdata
    import topiary
    import varcode
    from tests.test_dna_target_parity import _find_stopped_uorf_on_grch38

    genome, tx, record, missense = _find_stopped_uorf_on_grch38()
    catalog = orfdata.ORFCatalog(records=(record,), metadata={
        "genome_build": genome.reference_name, "species": "human",
        "taxon_id": 9606, "source": record.source,
    })
    ref = record.bind(tx)
    silent = varcode.Variant("22", 22548443, "A", "C", genome)
    for variant, expected_delta, count in [(missense, 0, 1), (silent, 32, 0)]:
        only = variant.effects(extra_orfs=[ref]).filter(lambda e: e.orf_annotation is not None)
        reports = [topiary.VariantReport() for _ in range(3)]
        reports[1].start([variant])
        catalog_fragments = topiary.fragments_from_ncorf_variants(
            [variant], catalog, padding_around_mutation=11, variant_report=reports[0],
        )
        annotations = topiary.fragments_from_orf_annotations(only.orf_annotations, 11, variant_report=reports[1])
        restored = varcode.EffectCollection.from_json(only.to_json())
        imported = topiary.fragments_from_effects(restored, 11, variant_report=reports[2])
        assert len(catalog_fragments) == len(annotations) == len(imported) == count
        for report, fragments in zip(reports, (catalog_fragments, annotations, imported)):
            row, = report.rows()
            outcome, = row["orf_outcomes"]
            assert outcome["initiation_efficiency_delta"] == expected_delta
            assert row["fragment_ids"] == [f.fragment_id for f in catalog_fragments]
            for fragment in fragments:
                assert fragment.annotations["initiation_efficiency_delta"] == expected_delta
                assert fragment.fragment_id == catalog_fragments[0].fragment_id
                assert fragment.reference_sequence == catalog_fragments[0].reference_sequence


def test_variant_and_effect_prediction_doors_agree_on_shared_mutation():
    from pyensembl import ensembl_grch37
    from varcode import Variant, VariantCollection

    from topiary.cli.args import arg_parser
    from topiary.cli.protein_changes import protein_change_effects_from_args
    from .test_protein_fallback import ProteinModel

    effects = protein_change_effects_from_args(arg_parser.parse_args([
        "--protein-change", "EGFR", "T790M", "--genome", "grch37",
    ]))
    variants = VariantCollection([
        Variant("7", 55249071, "C", "T", ensembl_grch37),
    ])
    expression_data = _transcript_expression_data({effects[0].transcript_id: 2.0})
    frames = []
    for _, door in MUTATION_PREDICTION_PATHS:
        predictor = TopiaryPredictor(
            models=ProteinModel(),
            filter_by="transcript_fpkm >= 1.0",
        )
        frame = door(
            predictor,
            variants,
            effects,
            expression_data=expression_data,
        ).sort_values(["peptide", "allele"]).reset_index(drop=True)
        frames.append(frame)

    genomic_coord_columns = {
        "variant_contig", "variant_start", "variant_ref", "variant_alt",
        "variant_original_start", "variant_original_ref", "variant_original_alt",
        "variant_reference_name",
    }
    legitimate_differences = {
        "fragment_id", "source_sequence_name", "variant", "mutation_input",
        "varcode_candidate_selection",
    } | genomic_coord_columns
    # A named protein edit has no genomic annotation/coordinates/hypotheses to preserve.
    assert frames[0].varcode_candidate_selection.map(bool).all()
    assert "varcode_candidate_selection" not in frames[1]
    assert genomic_coord_columns <= set(frames[0].columns)
    assert genomic_coord_columns.isdisjoint(set(frames[1].columns))
    assert {
        column for column in set(frames[0]) | set(frames[1])
        if column not in frames[0] or column not in frames[1]
        or not frames[0][column].equals(frames[1][column])
    } == legitimate_differences
    pd.testing.assert_frame_equal(
        frames[0].drop(columns=legitimate_differences, errors="ignore"),
        frames[1].drop(columns=legitimate_differences, errors="ignore"),
    )


# Both comparator paths must match measurements by their declared MHC scope,
# including haplotypes whose MT/WT deconvolved presenter differs (#453).
WILDTYPE_SCOPE_PATHS = (
    lambda fragment, model: TopiaryPredictor(models=model, predict_wt=True, only_novel_epitopes=False).predict_from_fragments([fragment]),
    lambda fragment, model: TopiaryPredictor(models=model, predict_wt=True).predict_from_peptide_occurrences([
        dict(prediction_id=fragment.fragment_id, peptide=fragment.sequence, peptide_offset=0,
             n_flank="", c_flank="", wt_peptide=fragment.effective_baseline, wt_n_flank="", wt_c_flank="")]),
)

def _measurement_scores(frame, expression, **options):
    from topiary import parse
    return evaluate_scores(frame, parse(expression), **options)


def _measurement_filter(frame, expression, **options):
    from topiary import apply_filter, parse
    return apply_filter(frame, parse(f"({expression}) < 55"), **options)


def _measurement_sort(frame, expression, **options):
    from topiary import apply_sort, parse
    return apply_sort(frame, [parse(expression)], sort_direction="asc", **options)


def _result_measurement_filter(frame, expression, **options):
    return TopiaryResult(frame).filter_by(f"({expression}) < 55", **options).df


def _result_measurement_sort(frame, expression, **options):
    return TopiaryResult(frame).sort_by(expression, **options).df


# These doors must agree on conflicting, equal and missing measurements.
# The composed battery lives in test_consumer_workflows.py.
DSL_MEASUREMENT_PATHS = (
    ("score", _measurement_scores),
    ("filter", _measurement_filter),
    ("sort", _measurement_sort),
    ("result_filter", _result_measurement_filter),
    ("result_sort", _result_measurement_sort),
)

# Python node construction and parsed display must agree on report populations.
POPULATION_PATHS = (lambda expression, ctx: expression.eval(ctx),
                   lambda expression, ctx: parse_dsl(repr(expression)).eval(ctx))


@pytest.mark.parametrize("expression", ["affinity.value", "n_rna_alt / affinity.value", "n_rna_alt"])
@pytest.mark.parametrize("missing", [False, True])
def test_candidate_ranking_and_dsl_scoring_agree(expression, missing):
    from topiary import parse
    from .test_candidate_tables import source

    frame = source(n_rna_alt=[5, None] if missing else [5, 15])
    combined = combine_sources({"original": frame}, sample_name="p")
    rank, score = CANDIDATE_SCORE_PATHS
    ranked = rank(combined, expression)
    expected = dict(zip(combined.df.candidate_id, score(combined.df, parse(expression))))
    pd.testing.assert_series_equal(
        ranked.candidate_score,
        ranked.candidate_id.map(expected), check_names=False, check_dtype=False,
    )


@pytest.mark.parametrize("axis,labels", [
    ("prediction_method_name", ["first", "second"]),
    ("predictor_version", ["1", "2"]),
    ("kind", ["pMHC_affinity", "pMHC_presentation"]),
])
@pytest.mark.parametrize("values", [[9., 1.], [None, 1.], [1., 1.], [None, None]])
def test_candidate_ranking_and_dsl_reject_ambiguous_columns(axis, labels, values):
    from topiary import Column, parse
    from .test_candidate_tables import source

    original = source(peptides=("SIINFEKL", "SIINFEKL"), values=(50., 50.),
                      percentile_rank=values, original_rank=1, n_rna_alt=5,
                      **{axis: labels}).df
    rank, score = CANDIDATE_SCORE_PATHS
    for ordered in (original, original.iloc[::-1]):
        combined = combine_sources({"original": ordered}, sample_name="p")
        assert combined.df.source_observation_id.nunique() == 1
        for expression in (parse("percentile_rank"), Column("percentile_rank")):
            if ordered.percentile_rank.nunique() > 1:
                with pytest.raises(ValueError, match="Conflicting prediction measurements"):
                    score(combined.df, expression)
                for policy in ("error", "best", "worst"):
                    with pytest.raises(ValueError, match="Conflicting prediction measurements"):
                        rank(combined, expression, duplicates=policy)
            else:
                expected = ordered.percentile_rank.min()
                scored = score(combined.df, expression)
                ranked = rank(combined, expression)
                if pd.isna(expected):
                    assert scored.isna().all()
                    assert ranked.candidate_score.isna().all()
                    assert ranked.ranking_status.eq("missing_score").all()
                else:
                    assert scored.eq(expected).all()
                    assert ranked.candidate_score.eq(expected).all()
                    assert ranked.candidate_rank.tolist() == [1]


def _predictor(**options):
    return TopiaryPredictor(models=RandomBindingPredictor(alleles=["HLA-A*02:01"]), **options)


# Every door that takes one DSL expression argument. All route through
# as_dsl_node, so they accept and refuse the same things (#414): before,
# rank_candidates refused a kind accessor the predictor accepted, and the
# apply_* functions crashed on strings and on the bool `Column(...) == x`.
DSL_FILTER_PATHS = (
    ("apply_filter", lambda combined, x: apply_filter(combined.df, x)),
    ("rank_candidates filter_by",
     lambda combined, x: rank_candidates(combined, "affinity.value", filter_by=x)),
    ("TopiaryResult.filter_by", lambda combined, x: combined.filter_by(x)),
    ("TopiaryPredictor filter_by", lambda combined, x: _predictor(filter_by=x)),
)
DSL_SCORE_PATHS = (
    ("evaluate_scores", lambda combined, x: evaluate_scores(combined.df, x)),
    ("rank_candidates score_by", lambda combined, x: rank_candidates(combined, x)),
)
# Doors taking sort keys route through as_dsl_nodes: one expression or a list.
DSL_SORT_PATHS = (
    ("apply_sort", lambda combined, x: apply_sort(combined.df, x)),
    ("TopiaryResult.sort_by", lambda combined, x: combined.sort_by(x)),
    ("TopiaryPredictor sort_by", lambda combined, x: _predictor(sort_by=x)),
)
DSL_EXPRESSION_PATHS = (
    *DSL_FILTER_PATHS, *DSL_SCORE_PATHS, *DSL_SORT_PATHS,
    *((f"{name} [list]", lambda combined, x, door=door: door(combined, [x]))
      for name, door in DSL_SORT_PATHS),
)


def _door_outcome(value):
    """What a door produced, in a form two calls can be compared by."""
    if isinstance(value, TopiaryPredictor):
        nodes = [value.filter_by] if value.filter_by is not None else value.sort_by
        return [node.to_expr_string() for node in nodes]
    return value.df if isinstance(value, TopiaryResult) else value


def _assert_same_outcome(left, right):
    if isinstance(left, pd.DataFrame):
        pd.testing.assert_frame_equal(left, right)
    elif isinstance(left, pd.Series):
        pd.testing.assert_series_equal(left, right)
    else:
        assert left == right


@pytest.mark.parametrize("value,is_bool", [
    # Python equality, not a DSL comparison: this is False, not a node.
    pytest.param(Column("gene") == "TP53", True, id="column-eq-string"),
    pytest.param(True, True, id="true"),
    pytest.param(np.bool_(False), True, id="numpy-bool"),
    pytest.param(5, False, id="int"),
    pytest.param(object(), False, id="object"),
])
def test_dsl_expression_doors_refuse_the_same_non_expressions(value, is_bool):
    from .test_candidate_tables import source

    combined = combine_sources({"original": source()}, sample_name="p")
    for name, door in DSL_EXPRESSION_PATHS:
        with pytest.raises(TypeError) as raised:
            door(combined, value)
        # Only a bool points at .eq(): it is almost always `Column(...) == x`.
        assert (".eq(" in str(raised.value)) == is_bool, name


@pytest.mark.parametrize("doors,forms", [
    (DSL_FILTER_PATHS, ("affinity.value < 55", Affinity.value < 55)),
    (DSL_SCORE_PATHS + DSL_SORT_PATHS, ("affinity.value", Affinity.value, Affinity)),
], ids=["filter", "score-and-sort"])
def test_dsl_expression_doors_treat_a_string_node_and_accessor_alike(doors, forms):
    from .test_candidate_tables import source

    combined = combine_sources({"original": source()}, sample_name="p")
    for name, door in doors:
        first, *rest = (_door_outcome(door(combined, form)) for form in forms)
        for other in rest:
            _assert_same_outcome(first, other)


# Real aggregated/all-epitopes doors, paired by original run and MHC view.
PVACSEQ_CORPUS_PATHS = tuple(
    (aggregate, next(report for report in PVACSEQ_REPORTS
                     if report["pair"] == aggregate["pair"] and
                     report["category"] == "all_epitopes"))
    for aggregate in PVACSEQ_REPORTS if aggregate["category"] == "aggregated"
)


# Both source-flavor doors receive the same new RNA evidence; neither can
# reinterpret counts/TPM or attach a different transcript's annotation.
PVACSEQ_RNA_OVERLAY_PATHS = PVACSEQ_CORPUS_PATHS

# Both report-reader doors must preserve identical position semantics through
# fragment conversion and the predictor. The composed battery lives in
# test_consumer_workflows.py; fixtures are built by report_geometry_helpers.
PVACSEQ_MUTATION_GEOMETRY_PATHS = ("aggregated", "all_epitopes")


@pytest.mark.parametrize("aggregate,all_epitopes", PVACSEQ_RNA_OVERLAY_PATHS,
                         ids=[a["pair"] for a, _ in PVACSEQ_RNA_OVERLAY_PATHS])
def test_pvacseq_flavors_agree_on_new_rna_overlay(aggregate, all_epitopes):
    import pandas as pd
    from .osteosarc_overlay_helpers import add_rna

    frames = []
    for report in (aggregate, all_epitopes):
        path = PVACSEQ_ROOT / report["file"]
        result = add_rna(read_pvacseq(path), pd.read_csv(path, sep="\t"))
        frames.append(result.df)
    keys = ["rna_t2_allele_key", "transcript"]
    columns = [c for c in frames[0] if c.startswith("rna_t2_") and c not in keys]
    left, right = [df[keys + columns].drop_duplicates().set_index(keys).sort_index()
                   for df in frames]
    pd.testing.assert_frame_equal(left, right.loc[left.index], check_dtype=False)


@pytest.mark.parametrize("aggregate,all_epitopes", PVACSEQ_CORPUS_PATHS,
                         ids=[a["pair"] for a, _ in PVACSEQ_CORPUS_PATHS])
def test_real_pvacseq_flavors_agree_on_selected_candidate(aggregate, all_epitopes):
    import numpy as np

    left = read_pvacseq(PVACSEQ_ROOT / aggregate["file"]).df
    right = read_pvacseq(PVACSEQ_ROOT / all_epitopes["file"]).df
    left = left[left.kind.eq("pMHC_affinity") & left.prediction_method_name.eq("pvacseq")]
    right = right[right.kind.eq("pMHC_affinity") & right.prediction_method_name.eq("pvacseq")]
    keys = ["peptide", "allele", "transcript", "gene"]
    # April 25 has repeated NAV2 candidates under distinct pVAC input indexes.
    # Check every matching row, rather than silently dropping duplicates.
    matched = left.merge(right, on=keys, how="left", indicator=True,
                         suffixes=("_agg", "_all"), validate="one_to_many")
    assert len(left) > 0 and matched["_merge"].eq("both").all()
    for column in ("value", "wt_value", "percentile_rank", "wt_percentile_rank",
                  "pvacseq_tumor_rna_depth", "pvacseq_tumor_rna_vaf",
                  "pvacseq_tumor_dna_vaf", "gene_expression"):
        np.testing.assert_allclose(matched[column + "_agg"].astype(float),
                                   matched[column + "_all"].astype(float),
                                   rtol=1e-12, atol=1e-12, equal_nan=True, err_msg=column)


# Protein windows obey the selected lengths; explicit peptide lists do not.
# The consumer workflow drives each registered live/cache pair identically.
CACHE_LENGTH_PATHS = (
    ("protein windows", RandomBindingPredictor.predict_proteins_dataframe,
     CachedPredictor.predict_proteins_dataframe),
    ("explicit peptides", RandomBindingPredictor.predict_dataframe,
     CachedPredictor.predict_dataframe),
)


# Equal-length, unflanked peptides must have the same coverage policy and
# prediction metadata through the protein scanner and whole-peptide API.
# Batteries live in test_prediction_batch.py and test_predictor_internals.py.
CACHE_MISS_PREDICTION_PATHS = (
    TopiaryPredictor.predict_from_named_sequences,
    TopiaryPredictor.predict_from_named_peptides,
)


CACHE_PROVENANCE_PATHS = (
    ("dataframe", CachedPredictor.from_dataframe),
    ("topiary_output", CachedPredictor.from_topiary_output),
    ("tsv", CachedPredictor.from_tsv),
    ("directory", CachedPredictor.from_directory),
)

# Every cache entry point must verify every fallback response, not just the
# first one. Driven by test_contextual_cache.py.
CACHE_FALLBACK_IDENTITY_PATHS = (
    CachedPredictor.predict_peptides_dataframe,
    CachedPredictor.predict_contextual_peptides_dataframe,
)


CACHE_MEASUREMENT_REPLAY_PATHS = (
    lambda cache, peptide: cache.predict_peptides_dataframe([peptide]),
    lambda cache, peptide: cache.predict_contextual_peptides_dataframe([peptide]),
    lambda cache, peptide: cache.predict_proteins_dataframe({"query": peptide}),
)

# Both prediction table sources agree on single-model replay, duplicate
# conflict rejection, and identical record deduplication.
PREDICTOR_SOURCE_PATHS = (
    ("CachedPredictor", CachedPredictor),
    ("HistoricalPredictor", HistoricalPredictor),
)

HISTORICAL_CONSTRUCTION_PATHS = (
    HistoricalPredictor, HistoricalPredictor.from_dataframe,
    HistoricalPredictor.from_table, HistoricalPredictor.from_topiary_output,
)

# Both paths replay reported rows; typed source annotations must identify the
# same distinct observations in historical storage and in wide-table grouping.
ANNOTATION_REPLAY_PATHS = (
    lambda frame: HistoricalPredictor(frame).to_dataframe(),
    lambda frame: TopiaryResult(frame).to_wide().to_long().df,
)


def osteosarc_export_paths(manifest, directory, cache):
    from topiary import osteosarc_fixture_paths
    return osteosarc_fixture_paths(manifest, directory=directory)


def osteosarc_cache_paths(manifest, directory, cache):
    from topiary import osteosarc_fixture_paths
    return osteosarc_fixture_paths(manifest, cache=cache)


# One set of bytes must give identical scientific answers through both an
# offline export directory and another consumer's shared cache.
OSTEOSARC_SOURCE_PATHS = (osteosarc_export_paths, osteosarc_cache_paths)


def mhcflurry_version_paths():
    """Both public entry points must apply the same installed-model rule."""
    from mhctools import mhcflurry_composite_version as upstream
    from topiary import mhcflurry_composite_version as downstream

    return (("mhctools", upstream), ("topiary", downstream))


def fragments_with_creator_options(variants, alignment_file, **options):
    """Public convenience options, with result filters disabled for the test."""
    return fragments_from_variants(
        variants, alignment_file, filter_thresholds={}, filter_flags=[], **options,
    )


def fragments_with_explicit_creator(variants, alignment_file, **options):
    """The existing custom-creator door must produce exactly the same result."""
    from isovar.protein_sequence_creator import ProteinSequenceCreator

    return fragments_from_variants(
        variants, alignment_file, filter_thresholds={}, filter_flags=[],
        protein_sequence_creator=ProteinSequenceCreator(
            variant_sequence_assembly=True, **options,
        ),
    )


# These callables consume variants and a BAM, not a DataFrame. The original
# RNA battery in test_consumer_workflows.py drives this registered pair.
ISOVAR_RECONSTRUCTION_PATHS = EquivalentPair(
    name="RNA creator options/custom creator",
    left=fragments_with_creator_options,
    right=fragments_with_explicit_creator,
    shared={name: name for name in (
        "protein_sequence_length", "protein_context_peptide_length",
        "protein_sequence_preference", "min_protein_sequence_support_fraction",
        "min_variant_sequence_coverage",
    )},
)


def fragments_from_original_rna(variants, alignment_file, **kwargs):
    """Diagnostic reconstruction with the public Topiary convenience API."""
    return fragments_from_variants(
        variants, alignment_file, filter_thresholds={}, filter_flags=[], **kwargs)


def fragments_from_upstream_rna(variants, alignment_file, **kwargs):
    """The upstream Isovar result and public adapter must agree."""
    from isovar import run_isovar
    from topiary import fragments_from_isovar_results

    return fragments_from_isovar_results(run_isovar(
        variants, alignment_file, filter_thresholds={}, filter_flags=[], **kwargs))


ISOVAR_HANDOFF_PATHS = (fragments_from_original_rna, fragments_from_upstream_rna)

# Diagnostic adapter and outcome report must agree on the sequence/evidence,
# including filtered reconstructions. Driven by every original-BAM corpus case.
ISOVAR_RESULT_PATHS = (describe_isovar_result, fragment_from_isovar_result)


def predict_fragment_records(fragments):
    return TopiaryPredictor(models=RandomBindingPredictor(
        alleles=["HLA-A*01:01"], default_peptide_lengths=[9]),
        only_novel_epitopes=False).predict_from_fragments(fragments)


FRAGMENT_IDENTITY_PATHS = (unique_fragments, predict_fragment_records)


@pytest.mark.parametrize("changes", [
    {"sequence": "GILGFVFTL"}, {"n_rna_alt_reads": 9},
    {"annotations": {"sample": "T2"}}, {"target_intervals": [(1, 2)]},
    {"field_provenance": {"sequence": "measured"}},
])
def test_fragment_identity_doors_reject_the_same_conflicts(changes):
    first = ProteinFragment(fragment_id="same", sequence="SIINFEKLL")
    second = dataclasses.replace(first, **changes)
    for door in FRAGMENT_IDENTITY_PATHS:
        for records in ([first, second], [second, first]):
            with pytest.raises(ValueError, match="Conflicting.*same"):
                door(iter(records))


def test_fragment_identity_doors_coalesce_identical_records():
    import numpy as np

    first = ProteinFragment(fragment_id="same", sequence="SIINFEKLL",
                            annotations={"a": np.int64(3), "b": [float("nan")]})
    second = dataclasses.replace(first, annotations={"b": [float("nan")], "a": 3})
    for door in FRAGMENT_IDENTITY_PATHS:
        assert len(door(iter([first, second, first]))) == 1
        assert len(door([])) == 0


def test_fragment_identity_doors_accept_one_object_but_not_unstorable_copies():
    first = ProteinFragment(fragment_id="same", sequence="SIINFEKLL", annotations={"custom": object()})
    copy = dataclasses.replace(first)
    for door in FRAGMENT_IDENTITY_PATHS:
        assert len(door([first, first])) == 1
        with pytest.raises(ValueError, match="same.*cannot store"):
            door([first, copy])


@pytest.mark.parametrize("fields", [
    {"annotations": {"count": 5}}, {"annotations": {"nested": {"pair": (1, 2)}}},
    {"annotations": {"missing": float("nan")}}, {"annotations": {1: "a", None: "n", "b": 2}},
    {"gene": ""}, {"effect": "None"}, {"gene": "nan"}, {"transcript_name": 7},
    {"sample_name": "T1"},
])
def test_fragment_identity_doors_coalesce_a_record_with_its_saved_copy(fields, tmp_path):
    """A record and its own fragment-IO round trip are the same observation.

    Saving turns expression ``5`` into ``5.0``, NaN and blank text into
    ``None``, tuples into lists, numbers in text fields into text and mapping
    keys into strings. None of those is a conflict, so a cached fragment file
    can be merged with freshly built fragments.
    """
    fresh = ProteinFragment(
        fragment_id="same", sequence="SIINFEKLL", gene_expression=5,
        transcript_expression=float("nan"), n_rna_alt_reads=3,
        target_intervals=[(1, 2)], **fields)
    path = tmp_path / "fragments.tsv"
    write_fragments([fresh], path)
    restored, = read_fragments(path)
    for door in FRAGMENT_IDENTITY_PATHS:
        assert len(door([fresh, restored])) == len(door([restored, fresh])) == 1


def test_fragment_identity_doors_compare_mapping_keys_as_stored():
    first = ProteinFragment(fragment_id="same", sequence="SIINFEKLL", annotations={1: "a", "b": 2})
    for door in FRAGMENT_IDENTITY_PATHS:
        assert len(door([first, dataclasses.replace(first)])) == 1
        assert len(door([first, dataclasses.replace(first, annotations={"1": "a", "b": 2})])) == 1


def test_fragment_identity_doors_compare_a_subclass_in_either_order():
    @dataclass(frozen=True, eq=False)
    class Scored(ProteinFragment):
        score: float = 0.0

    base = ProteinFragment(fragment_id="same", sequence="SIINFEKLL")
    scored = Scored(fragment_id="same", sequence="SIINFEKLL", score=1.0)
    for door in FRAGMENT_IDENTITY_PATHS:
        for records in ([base, scored], [scored, base],
                        [scored, dataclasses.replace(scored, score=2.0)]):
            with pytest.raises(ValueError, match="differ in (class|score)"):
                door(records)
        assert len(door([scored, dataclasses.replace(scored)])) == 1


def test_fragment_identity_doors_keep_one_candidate_across_samples():
    """One ID is one candidate: samples may differ in evidence, not peptides."""
    first = ProteinFragment(fragment_id="same", sequence="SIINFEKLL", n_rna_alt_reads=3)
    for door in FRAGMENT_IDENTITY_PATHS:
        assert len(door([
            dataclasses.replace(first, sample_name="T1"),
            dataclasses.replace(first, sample_name="T2", n_rna_alt_reads=9),
        ])) == 2
        with pytest.raises(ValueError, match="different candidates.*differ in sequence"):
            door([dataclasses.replace(first, sample_name="T1"),
                  dataclasses.replace(first, sample_name="T2", sequence="GILGFVFTL")])


def test_fragment_identity_conflicts_name_every_differing_field():
    first = ProteinFragment(fragment_id="same", sequence="SIINFEKLL", n_rna_alt_reads=3)
    second = dataclasses.replace(first, n_rna_alt_reads=4, gene="GLIS3")
    for door in FRAGMENT_IDENTITY_PATHS:
        with pytest.raises(ValueError, match="differ in gene, n_rna_alt_reads"):
            door([first, second])

FRAME = pd.DataFrame({"x": [1, 2]}, index=[10, 11])


# ---------------------------------------------------------------------------
# pVACseq's two report flavors
#
# Their schemas differ too much for the generic keyword-argument battery
# above. Register the pair here and drive both public reader branches through
# the same semantic assertion instead.
# ---------------------------------------------------------------------------

PVACSEQ_PRESENTATION_PATHS = (
    (
        "aggregated/all_epitopes presentation",
        "tests/data/pvacseq/mhc_i_aggregated_presentation.tsv",
        "tests/data/pvacseq/mhc_i_all_epitopes_presentation.tsv",
    ),
)


@pytest.fixture
def without_installed_metadata(monkeypatch):
    """Isolate import/API checks from whatever release this machine has."""
    from importlib.metadata import PackageNotFoundError

    def absent(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr(dependencies, "version", absent)


# ---------------------------------------------------------------------------
# Core integrations
#
# Isovar and PirlyGenes are independent doors, but both must distinguish an
# absent package from a broken installed package in the same way.
# ---------------------------------------------------------------------------

DEPENDENCY_PATHS = (
    (
        "isovar",
        ("run_isovar", "ProteinSequenceCreator"),
        _check_isovar,
        "assembling protein fragments from RNA alignments",
        "!=2.43.0,<3,>=2.36.2",
    ),
    (
        "pirlygenes",
        ("pan_cancer_expression",),
        lambda: _check_pirlygenes("pan_cancer_expression"),
        "tissue-expression gene lists",
        ">=6.4.10",
    ),
)


# ---------------------------------------------------------------------------
# ProteinFragment construction
#
# Direct construction and serialized input share the same field migration
# contract. Drive every applicable rename through both so old files and old
# Python calls stay consistent.
# ---------------------------------------------------------------------------

_FRAGMENT_FIELD_NAMES = {
    fragment_field.name for fragment_field in dataclasses.fields(ProteinFragment)
}
FRAGMENT_FIELD_RENAMES = tuple(sorted(
    (old, new) for old, new in RENAMED_COLUMNS.items()
    if new in _FRAGMENT_FIELD_NAMES
))


def _construct_fragment_directly(values):
    return ProteinFragment(fragment_id="direct", sequence="SIINFEKLA", **values)


def _construct_fragment_from_dict(values):
    return ProteinFragment.from_dict({
        "fragment_id": "direct",
        "sequence": "SIINFEKLA",
        **values,
    })


FRAGMENT_CONSTRUCTION_PATHS = (
    ("direct", _construct_fragment_directly),
    ("from_dict", _construct_fragment_from_dict),
)


def fragment_dict_roundtrip(fragment, path):
    return ProteinFragment.from_dict(fragment.to_dict())


def fragment_json_roundtrip(fragment, path):
    return ProteinFragment.from_json(fragment.to_json())


def fragment_tsv_roundtrip(fragment, path):
    write_fragments([fragment], path)
    restored, = read_fragments(path)
    return restored


# The same scalar/type battery and real custom-creator workflow drive all
# three serialization doors in test_consumer_workflows.py.
FRAGMENT_SERIALIZATION_PATHS = (
    ("dict", fragment_dict_roundtrip),
    ("json", fragment_json_roundtrip),
    ("tsv", fragment_tsv_roundtrip),
)


def release_allowed_through_api(project, version):
    # Release tooling lives in scripts/, not the package (#316); the Python
    # function and the CLI command deploy.sh runs still must agree.
    from scripts.check_pypi_release import pypi_release_exists

    try:
        return not pypi_release_exists(project, version)
    except (ValueError, RuntimeError):
        return False


def release_allowed_through_cli(project, version):
    from scripts.check_pypi_release import main

    return main([project, version]) == 0


RELEASE_PREFLIGHT_PATHS = (release_allowed_through_api, release_allowed_through_cli)


def whole_peptides_through_predictor(model, peptides):
    return TopiaryPredictor(models=model).predict_from_named_peptides(
        {str(i): peptide for i, peptide in enumerate(peptides)},
    )


def whole_peptides_through_predictions(model, peptides):
    predictions = [prediction for result in model.predict(peptides) for prediction in result.preds]
    return from_predictions(
        predictions, extra_columns={"source_sequence_name": [str(i) for i in range(len(peptides))]},
    )


# Real mhctools wrappers, with only their external sidecars stubbed, drive
# this pair in test_consumer_workflows.py. It tests integration, not model accuracy.
WHOLE_PEPTIDE_PREDICTION_PATHS = (whole_peptides_through_predictor, whole_peptides_through_predictions)


# The public Python accessor and its DSL spelling must select the same model
# and preserve the explicit peptide-level projection, including after replay.
FOREIGNNESS_EXPRESSION_PATHS = (
    peptide_view(Foreignness["weirdo"].score),
    parse_dsl("peptide_view(foreignness[weirdo].score)"),
)


def stability_through_stdout_cache(path):
    from topiary import CachedPredictor

    return CachedPredictor.from_netmhcstabpan_stdout(path).predict_peptides_dataframe(["SLLQHLIGL"])


def stability_through_native_conversion(path):
    from mhctools.parsing import parse_netmhcstabpan

    return from_predictions([
        prediction.to_pred(kind="pMHC_stability")
        for prediction in parse_netmhcstabpan(path.read_text())
    ])


STABILITY_PREDICTION_PATHS = (
    stability_through_stdout_cache,
    stability_through_native_conversion,
)


@pytest.mark.parametrize(("old", "new"), FRAGMENT_FIELD_RENAMES)
@pytest.mark.parametrize(
    "style", ("legacy", "current", "matching", "empty-current"),
)
def test_fragment_construction_doors_agree_on_renames(old, new, style):
    if style == "legacy":
        values = {old: 12, "field_provenance": {old: APPROXIMATED}}
    elif style == "current":
        values = {new: 12, "field_provenance": {new: APPROXIMATED}}
    elif style == "matching":
        values = {
            old: 12,
            new: 12,
            "field_provenance": {old: APPROXIMATED, new: APPROXIMATED},
        }
    else:
        values = {
            old: 12,
            new: None,
            "field_provenance": {old: APPROXIMATED},
        }

    fragments = [door(values) for _, door in FRAGMENT_CONSTRUCTION_PATHS]
    assert fragments[0].to_dict() == fragments[1].to_dict()
    for fragment in fragments:
        assert getattr(fragment, old) == getattr(fragment, new) == 12
        assert fragment.provenance_of(old) == APPROXIMATED
        assert old not in fragment.to_dict()


@pytest.mark.parametrize(("old", "new"), FRAGMENT_FIELD_RENAMES)
@pytest.mark.parametrize("conflict", ("value", "provenance"))
def test_fragment_construction_doors_agree_on_conflicts(old, new, conflict):
    values = {old: 12, new: 13}
    if conflict == "provenance":
        values = {
            old: 12,
            "field_provenance": {old: MEASURED, new: APPROXIMATED},
        }

    errors = []
    for _, door in FRAGMENT_CONSTRUCTION_PATHS:
        with pytest.raises(ValueError) as raised:
            door(values)
        errors.append(str(raised.value))

    assert errors[0] == errors[1]
    assert "Conflicting ProteinFragment fields" in errors[0]


@pytest.mark.parametrize(
    ("dependency", "required_api", "check", "feature", "specifier"),
    DEPENDENCY_PATHS,
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_dependency_metadata_has_one_floor(
    dependency, required_api, check, feature, specifier,
):
    del required_api, check, feature
    declared = [
        Requirement(text) for text in (requires("topiary") or ())
        if Requirement(text).name == dependency
    ]

    assert len(declared) == 1
    assert str(declared[0].specifier) == specifier
    assert declared[0].marker is None


@pytest.mark.parametrize(
    ("dependency", "required_api", "check", "feature", "specifier"),
    DEPENDENCY_PATHS,
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_dependency_missing_errors_match(
    monkeypatch, dependency, required_api, check, feature, specifier,
):
    del required_api, specifier
    original = ModuleNotFoundError(
        f"No module named '{dependency}'", name=dependency,
    )

    def missing(module_name):
        del module_name
        raise original

    monkeypatch.setattr(dependencies, "import_module", missing)

    with pytest.raises(ImportError) as raised:
        check()

    message = str(raised.value)
    assert feature in message
    assert "pip install topiary" in message
    assert "installed but" not in message
    assert raised.value.__cause__ is original


@pytest.mark.parametrize(
    ("dependency", "required_api", "check", "feature", "specifier"),
    DEPENDENCY_PATHS,
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_dependency_broken_import_errors_match(
    monkeypatch, dependency, required_api, check, feature, specifier,
):
    del required_api, specifier
    original = ModuleNotFoundError(
        "No module named 'broken_transitive_dependency'",
        name="broken_transitive_dependency",
    )

    def broken(module_name):
        del module_name
        raise original

    monkeypatch.setattr(dependencies, "import_module", broken)

    with pytest.raises(ImportError) as raised:
        check()

    message = str(raised.value)
    assert feature in message
    assert "installed but could not be imported" in message
    assert "broken_transitive_dependency" in message
    assert "pip install --upgrade topiary" in message
    assert raised.value.__cause__ is original


@pytest.mark.parametrize(
    ("dependency", "required_api", "check", "feature", "specifier"),
    DEPENDENCY_PATHS,
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_dependency_capability_errors_match(
    monkeypatch, without_installed_metadata, dependency, required_api, check, feature, specifier,
):
    del feature, specifier
    monkeypatch.setattr(
        dependencies,
        "import_module",
        lambda module_name: SimpleNamespace(__name__=module_name),
    )

    with pytest.raises(ImportError) as raised:
        check()

    message = str(raised.value)
    assert "installed but does not provide the API" in message
    assert all(name in message for name in required_api)
    assert "pip install --upgrade topiary" in message


@pytest.mark.parametrize(
    ("dependency", "required_api", "check", "feature", "specifier"),
    DEPENDENCY_PATHS,
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_dependency_capabilities_load_consistently(
    monkeypatch, without_installed_metadata, dependency, required_api, check, feature, specifier,
):
    del dependency, feature, specifier
    module = SimpleNamespace(**{name: lambda: None for name in required_api})
    monkeypatch.setattr(
        dependencies, "import_module", lambda module_name: module,
    )

    assert check() is module


@pytest.mark.parametrize(
    ("dependency", "required_api", "check", "feature", "specifier"),
    DEPENDENCY_PATHS,
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_dependency_floors_refuse_older_releases_consistently(
    monkeypatch, dependency, required_api, check, feature, specifier,
):
    """An older release imports fine and answers wrongly; both doors refuse it.

    The floor is read from Topiary's own metadata, the one place it is
    declared, so the runtime check cannot drift from the installer's.
    """
    import topiary

    module = SimpleNamespace(**{name: lambda: None for name in required_api})
    monkeypatch.setattr(dependencies, "import_module", lambda module_name: module)
    # Independent of whatever this machine has installed.
    monkeypatch.setattr(dependencies, "requires", lambda name: [
        f"{dependency}{specifier}"])
    installed = {"topiary": topiary.__version__}
    monkeypatch.setattr(dependencies, "version", lambda name: installed[name])

    installed[dependency] = "0.0.1"
    with pytest.raises(ImportError) as raised:
        check()
    message = str(raised.value)
    assert f"{dependency} 0.0.1 is installed" in message
    assert feature in message and specifier in message
    assert "pip install --upgrade topiary" in message

    installed[dependency] = next(s.version for s in Requirement(dependency + specifier).specifier
                                 if s.operator == ">=")
    assert check() is module

    # Metadata from another copy of Topiary may carry another floor.
    installed.update({"topiary": "0.0.0", dependency: "0.0.1"})
    assert check() is module


@pytest.mark.parametrize(
    ("name", "aggregated_path", "all_epitopes_path"),
    PVACSEQ_PRESENTATION_PATHS,
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_pvacseq_flavors_agree_on_aggregate_presentation(
    name, aggregated_path, all_epitopes_path,
):
    """Both reader doors preserve pVACtools' aggregate presentation rank."""
    del name
    rows = []
    for path in (aggregated_path, all_epitopes_path):
        df = read_pvacseq(path).df
        rows.append(df[
            (df["kind"] == "pMHC_presentation")
            & (df["prediction_method_name"] == "pvacseq")
        ].iloc[0])

    for column in (
        "peptide", "allele", "kind", "prediction_method_name",
        "percentile_rank", "wt_percentile_rank",
    ):
        assert rows[0][column] == rows[1][column]


# ---------------------------------------------------------------------------
# Cache construction vs concat (topiary#231)
#
# Not expressible as an EquivalentPair: they take different arguments (a frame
# vs a list of caches) and one is a classmethod, so they get their own parity
# tests over the same inputs.
# ---------------------------------------------------------------------------


def _cache_row(**overrides):
    row = dict(
        peptide="SIINFEKLA", allele="HLA-A*02:01", peptide_length=9,
        kind="pMHC_affinity", score=0.5, affinity=100.0,
        percentile_rank=1.0, value=100.0,
        prediction_method_name="netmhcpan", predictor_version="4.1",
    )
    row.update(overrides)
    return row


@pytest.mark.parametrize("recorded, supplied, accepted", [
    (None, "2.10", True),
    ("", "2.10", True),
    ("<NA>", "2.10", True),
    ("2.10", "2.10", True),
    ("2.10", None, True),
    ("2.10", "2.11", False),
    (None, None, False),
    (None, " ", False),
])
def test_cache_loader_doors_agree_on_provenance(recorded, supplied, accepted, tmp_path):
    frame = pd.DataFrame([_cache_row(predictor_version=recorded)])
    original = frame.copy(deep=True)
    path = tmp_path / "cache.tsv"
    frame.to_csv(path, sep="\t", index=False)
    outcomes = {}
    versions = {}
    for name, loader in CACHE_PROVENANCE_PATHS:
        source = frame if name == "dataframe" else tmp_path if name == "directory" else path
        try:
            cache = loader(source, predictor_version=supplied)
            outcomes[name] = True
            versions[name] = cache.predictor_version
        except ValueError:
            outcomes[name] = False
    assert set(outcomes.values()) == {accepted}, outcomes
    if accepted:
        assert set(versions.values()) == {"2.10"}, versions
    pd.testing.assert_frame_equal(frame, original)


STRUCTURED_CONTEXT_CASES = (
    ("nested mapping versus pairs", {"extension": {"a": "b"}},
     {"extension": [["a", "b"]]}),
    ("empty mapping versus sequence", {"extension": {}}, {"extension": []}),
)


CACHE_CASES = {
    "conflicting weights for one key": (
        [_cache_row(weights_sha256="a" * 64)], [_cache_row(weights_sha256="b" * 64)], "raise",
    ),
    "conflicting weights across disjoint peptides": (
        [_cache_row(weights_sha256="a" * 64)],
        [_cache_row(peptide="ACDEFGHIK", weights_sha256="b" * 64)], "raise",
    ),
    "archived and identified rows retain individual provenance": (
        [_cache_row()], [_cache_row(peptide="ACDEFGHIK", software_version="2.10")], "accept",
    ),
    **{
        name: ([_cache_row(measurement_context=left)],
               [_cache_row(measurement_context=right)], "raise")
        for name, left, right in STRUCTURED_CONTEXT_CASES
    },
    "same measurement context in different key order": (
        [_cache_row(measurement_context={"estimate_type": "ml_predicted", "score_semantics": "policy-v1"})],
        [_cache_row(measurement_context={"score_semantics": "policy-v1", "estimate_type": "ml_predicted"})],
        "accept",
    ),
    "contradictory measurement context": (
        [_cache_row(measurement_context={"estimate_type": "ml_predicted", "score_semantics": "policy-v1"})],
        [_cache_row(measurement_context={"estimate_type": "ml_predicted", "score_semantics": "policy-v2"})],
        "raise",
    ),
    "one measurement context is absent": (
        [_cache_row(measurement_context=None)],
        [_cache_row(measurement_context={"estimate_type": "ml_predicted"})],
        "raise",
    ),
    "identical rows": ([_cache_row()], [_cache_row()], "accept"),
    "differ only in context": (
        [_cache_row(sample_name="a")], [_cache_row(sample_name="b")], "accept",
    ),
    "both leave affinity unstated": (
        [_cache_row(affinity=None)], [_cache_row(affinity=None)], "accept",
    ),
    "disagree on affinity": (
        [_cache_row(affinity=100.0)], [_cache_row(affinity=250.0)], "raise",
    ),
    "disagree on score": (
        [_cache_row(score=0.5)], [_cache_row(score=0.9)], "raise",
    ),
    "one states affinity, one does not": (
        [_cache_row(affinity=None)], [_cache_row(affinity=250.0)], "raise",
    ),
}


@pytest.mark.parametrize("case", sorted(CACHE_CASES), ids=lambda c: c)
def test_the_cache_doors_agree_about_a_repeated_key(case):
    """topiary#231: concat raised on any repeat, the constructor on none.

    `concat` rejecting two shards that share one identical row broke
    `from_directory` on a perfectly consistent cache; the constructor
    accepting a key with two different scores meant a lookup returned
    whichever row came last. Neither is defensible, and they were
    opposite.
    """
    from topiary import CachedPredictor

    left, right, expected = CACHE_CASES[case]

    def through_constructor():
        return CachedPredictor(pd.DataFrame(left + right))

    def through_concat():
        return CachedPredictor.concat([
            CachedPredictor(pd.DataFrame(left)),
            CachedPredictor(pd.DataFrame(right)),
        ])

    outcomes = {}
    caches = {}
    for label, call in (("constructor", through_constructor),
                        ("concat", through_concat)):
        try:
            caches[label] = call()
            outcomes[label] = "accept"
        except ValueError:
            outcomes[label] = "raise"

    assert outcomes["constructor"] == outcomes["concat"], (
        f"{case}: constructor {outcomes['constructor']}s, "
        f"concat {outcomes['concat']}s"
    )
    assert outcomes["constructor"] == expected
    if expected == "accept":
        pd.testing.assert_frame_equal(
            caches["constructor"]._df,
            caches["concat"]._df,
            check_like=True,
        )


def test_wide_replay_preserves_per_model_weight_identity(tmp_path):
    from topiary import TopiaryResult, read_tsv, MODEL_IDENTITY_COLUMNS, prediction_model_identity

    models = {"one": "1" * 64, "two": "2" * 64}
    rows = pd.DataFrame([
        _cache_row(prediction_method_name=method, model_name=method, software_version="2.10",
                   weights_version="0007", weights_sha256=digest)
        for method, digest in models.items()
    ])
    wide = TopiaryResult(rows).to_wide()
    assert len(wide.df) == 1
    path = tmp_path / "models.tsv.gz"
    wide.to_tsv(path)
    restored = read_tsv(path).to_long().df
    assert len(restored) == len(rows)
    for method, group in restored.groupby("prediction_method_name"):
        assert prediction_model_identity(group) == {
            "software_version": "2.10", "model_name": method,
            "weights_version": "0007", "weights_sha256": models[method],
        }
    assert prediction_model_identity(rows.drop(columns=list(MODEL_IDENTITY_COLUMNS))) == {}
    with pytest.raises(ValueError, match="identity"):
        TopiaryResult(rows.assign(prediction_method_name="one")).to_wide()


def test_every_cache_column_is_classified_as_key_value_or_context():
    """The gap that sank the first attempt at #231.

    It compared a hand-listed subset of value columns, left `affinity`
    out, and merged caches that disagreed about affinity in silence. A
    partition assertion turns adding a cache column into a decision
    about which group it belongs to.
    """
    from topiary.cached import (
        _CACHE_COLUMNS,
        PREDICTION_CONTEXT_COLUMNS,
        PREDICTION_KEY_COLUMNS,
        PREDICTION_VALUE_COLUMNS,
    )

    groups = (
        set(PREDICTION_KEY_COLUMNS)
        | set(PREDICTION_VALUE_COLUMNS)
        | set(PREDICTION_CONTEXT_COLUMNS)
    )
    assert not set(_CACHE_COLUMNS) - groups, "unclassified cache column(s)"
    assert not groups - set(_CACHE_COLUMNS), "classified non-cache column(s)"


@pytest.mark.parametrize("name,left,right", STRUCTURED_CONTEXT_CASES,
                         ids=[case[0] for case in STRUCTURED_CONTEXT_CASES])
def test_wide_and_cache_keep_distinct_container_shapes(name, left, right):
    """The cache conflict battery also protects annotation identity in wide tables."""
    from topiary import TopiaryResult

    frame = pd.DataFrame([
        _cache_row(annotation=context, source_sequence_name="p", peptide_offset=0)
        for context in (left, right)
    ])
    wide = TopiaryResult(frame).to_wide()
    assert len(wide.df) == 2
    assert wide.to_long().df.annotation.tolist() == [left, right]


@pytest.mark.parametrize("context", [None, {
    "estimate_type": "ml_predicted", "score_semantics": "policy-v1",
    "extension": {"categories": ["human", "rodent"]},
}])
@pytest.mark.parametrize("suffix", ["tsv", "tsv.gz", "csv", "csv.gz", "parquet"])
def test_cache_replay_doors_preserve_measurement_context(context, suffix, tmp_path):
    """#501: semantic dictionaries survive every cache query and serialization."""
    cache = CachedPredictor(pd.DataFrame([_cache_row(measurement_context=context)]))
    path = tmp_path / ("context." + suffix)
    cache.save(path)
    restored = CachedPredictor.from_topiary_output(path)
    caches = [cache, restored]
    if suffix != "parquet":
        caches.append(CachedPredictor.from_tsv(path, sep="," if suffix.startswith("csv") else "\t"))
    for current in caches:
        for query in CACHE_MEASUREMENT_REPLAY_PATHS:
            frame = query(current, "SIINFEKLA")
            assert len(frame) == 1
            value = frame.measurement_context.iloc[0]
            if context is None:
                assert pd.isna(value)
            else:
                np.testing.assert_equal(value, context)


@pytest.mark.parametrize("name,constructor", PREDICTOR_SOURCE_PATHS)
def test_cache_and_historical_agree_on_single_model_replay(name, constructor):
    row = _cache_row()
    df = pd.DataFrame([row])
    predictor = constructor(df)
    res = predictor.predict_peptides_dataframe(["SIINFEKLA"])
    assert len(res) == 1
    assert res.peptide.iloc[0] == "SIINFEKLA"
    assert res.allele.iloc[0] == "HLA-A*02:01"
    assert res.value.iloc[0] == 100.0
    assert res.score.iloc[0] == 0.5
    assert res.kind.iloc[0] == "pMHC_affinity"
    assert res.prediction_method_name.iloc[0] == "netmhcpan"
    assert res.predictor_version.iloc[0] == "4.1"


@pytest.mark.parametrize("name,constructor", PREDICTOR_SOURCE_PATHS)
def test_cache_and_historical_agree_on_duplicate_rejection(name, constructor):
    row1 = _cache_row(value=100.0)
    row2 = _cache_row(value=200.0)
    df = pd.DataFrame([row1, row2])
    with pytest.raises(ValueError, match="more than one answer"):
        constructor(df)


@pytest.mark.parametrize("name,constructor", PREDICTOR_SOURCE_PATHS)
def test_cache_and_historical_agree_on_identical_deduplication(name, constructor):
    row1 = _cache_row(value=100.0)
    row2 = _cache_row(value=100.0)
    df = pd.DataFrame([row1, row2])
    predictor = constructor(df)
    res = predictor.predict_peptides_dataframe(["SIINFEKLA"])
    assert len(res) == 1


def _ids(pair):
    return [f"{pair.name}:{arg}" for arg in pair.shared]


@pytest.mark.parametrize("pair", EQUIVALENT_PAIRS, ids=lambda p: p.name)
def test_a_misaligned_series_is_refused_by_both_or_neither(pair):
    """Aligning on one side while assigning positionally on the other silently loses data."""
    misaligned = pd.Series([100, 200])  # RangeIndex, frame is [10, 11]

    for arg in pair.shared:
        outcomes = []
        for fn, kwargs in pair.calls(arg, misaligned):
            try:
                fn(FRAME, **kwargs)
                outcomes.append("accepted")
            except Exception as exc:
                outcomes.append(type(exc).__name__)
        assert outcomes[0] == outcomes[1], (
            f"{pair.name}: {arg!r} -> {outcomes[0]}, "
            f"{pair.shared[arg]!r} -> {outcomes[1]}"
        )


@pytest.mark.parametrize("pair", EQUIVALENT_PAIRS, ids=lambda p: p.name)
def test_a_wrong_length_sequence_is_refused_by_both_or_neither(pair):
    for arg in pair.shared:
        outcomes = []
        for fn, kwargs in pair.calls(arg, [1, 2, 3]):
            try:
                fn(FRAME, **kwargs)
                outcomes.append("accepted")
            except Exception as exc:
                outcomes.append(type(exc).__name__)
        assert outcomes[0] == outcomes[1], (
            f"{pair.name}: wrong-length {arg!r} -> {outcomes[0]}, "
            f"{pair.shared[arg]!r} -> {outcomes[1]}"
        )


@pytest.mark.parametrize("pair", EQUIVALENT_PAIRS, ids=lambda p: p.name)
def test_an_aligned_series_and_a_bare_sequence_agree(pair):
    """A bare sequence has no index to honour, so both sides treat it positionally."""
    values = [100, 200]
    aligned = pd.Series(values, index=FRAME.index)

    for left_arg, right_arg in ((a, pair.shared[a]) for a in pair.shared):
        for fn, arg in ((pair.left, left_arg), (pair.right, right_arg)):
            from_series = fn(FRAME, **{arg: aligned})
            from_list = fn(FRAME, **{arg: values})
            added = [c for c in from_series.columns if c != "x"]
            for column in added:
                pd.testing.assert_series_equal(
                    from_series[column], from_list[column],
                    check_names=False,
                )


@pytest.mark.parametrize("pair", EQUIVALENT_PAIRS, ids=lambda p: p.name)
def test_absent_input_writes_no_column_on_either_side(pair):
    """Omit-not-null, checked across both sides of the pair."""
    bare_left = pair.left(FRAME)
    bare_right = pair.right(FRAME)
    for out, label in ((bare_left, "left"), (bare_right, "right")):
        nulled = [
            c for c in out.columns
            if c != "x" and not out[c].notna().any()
        ]
        assert not nulled, (
            f"{pair.name} ({label}): wrote all-null columns for absent "
            f"inputs: {nulled}"
        )


@pytest.mark.parametrize("pair", EQUIVALENT_PAIRS, ids=lambda p: p.name)
def test_all_null_input_writes_no_column_on_either_side(pair):
    """An all-null Series is the column-level form of absent input."""
    values = pd.Series([None, None], index=FRAME.index)

    for arg in pair.shared:
        for fn, kwargs in pair.calls(arg, values):
            out = fn(FRAME, **kwargs)
            assert list(out.columns) == ["x"]


@pytest.mark.parametrize("pair", EQUIVALENT_PAIRS, ids=lambda p: p.name)
def test_coverage_without_a_fraction_has_the_same_subject(pair):
    left = pair.left(FRAME, overlapping=[10, 20])
    right = pair.right(FRAME, depth=[10, 20])

    assert set(left["rna_evidence_subject"]) == {"reads"}
    assert set(right["dna_evidence_subject"]) == {"reads"}


# Native catalogue and historical audit adapter: statuses and diagnostics must
# stay identical even when bad rows precede, follow, or accompany valid ones.
OSTEOSARC_INVENTORY_PATHS = (parse_variants, variant_inventory)


@pytest.mark.parametrize("position", ["10", "010", "", "NA", "1.5", "-1"])
@pytest.mark.parametrize("placement", ["first", "last", "alongside-valid"])
def test_osteosarc_inventory_doors_keep_status_and_diagnostics(position, placement):
    from .test_osteosarc_audit_inventory import HEADER, INDEX, OTHER

    html = INDEX.replace("</table>", "") + OTHER.replace("<table>", "")
    row = f"example\tGENE\tchr1\t{position}\tA\tC\n"
    other = "other\tOTHER\tchr2\t20\tG\tT\n"
    rows = row + other if placement == "first" else other + row
    if placement == "alongside-valid":
        rows += "example\tGENE\tchr1\t10\tA\tC\n"
    native, adapter = OSTEOSARC_INVENTORY_PATHS
    variants = list(native(html, HEADER + rows).select(on_site=True))
    records = adapter(html, HEADER + rows)
    assert [v.id for v in variants] == [r["variant_id"] for r in records]
    for variant, record in zip(variants, records):
        assert record["input_status"] == variant.status
        assert record["candidate_alleles"] == [list(a) for a in variant.alleles]
        assert record.get("parse_errors") == variant.annotations.get("parse_errors")
    assert records[1]["input_status"] == "ready"
    assert records[0]["input_status"] == ("ready" if position in ("10", "010") else "malformed_source_row")


@pytest.mark.parametrize("header", ["variant_id\tgene\tchrom\tref\talt\n", "variant_id\tvariant_id\n"])
def test_osteosarc_inventory_doors_reject_invalid_headers(header):
    from osteosarc import SchemaError
    from .test_osteosarc_audit_inventory import INDEX

    for parse in OSTEOSARC_INVENTORY_PATHS:
        with pytest.raises(SchemaError):
            parse(INDEX, header)


@pytest.mark.parametrize("bad_row", ["example\tGENE\tchr1\t10", "example\tGENE\tchr1\t10\tA\tC\textra"])
@pytest.mark.parametrize("bad_first", [True, False])
def test_osteosarc_inventory_doors_preserve_ragged_row_diagnostics(bad_row, bad_first):
    from .test_osteosarc_audit_inventory import HEADER, INDEX, OTHER

    html = INDEX.replace("</table>", "") + OTHER.replace("<table>", "")
    good = "other\tOTHER\tchr2\t20\tG\tT"
    rows = [bad_row, good] if bad_first else [good, bad_row]
    table = HEADER + "\n".join(rows) + "\n"
    native, adapter = OSTEOSARC_INVENTORY_PATHS
    variants = list(native(html, table).select(on_site=True))
    records = adapter(html, table)
    assert [v.status for v in variants] == [r["input_status"] for r in records] == [
        "malformed_source_row", "ready"]
    assert variants[0].annotations["parse_errors"] == records[0]["parse_errors"]


# The same single input must score identically with and without source tracking.
SOURCE_VIEW_PATHS = (
    TopiaryResult,
    lambda frame: combine_sources({"only": frame}, sample_name="p"),
)


@pytest.mark.parametrize("scope", ["wt", "self", "self_nearest", "shuffled"])
@pytest.mark.parametrize("expression", ["affinity.best_value", "affinity.value / presentation.score"])
def test_source_tracking_preserves_scoped_prediction_aggregation(scope, expression):
    from topiary import parse

    frame = pd.DataFrame(dict(
        peptide=["SIINFEKL"] * 4, source_sequence_name=["orf"] * 4,
        peptide_offset=[0] * 4,
        allele=["HLA-A*02:01", "HLA-B*07:02"] * 2,
        kind=["pMHC_affinity"] * 2 + ["pMHC_presentation"] * 2,
        value=[20., 200., .1, .8], score=[.9, .2, .1, .8],
        prediction_method_name=["model"] * 4,
    ))
    frame[f"{scope}_value"] = [30., 300., .2, .9]
    frame[f"{scope}_score"] = [.8, .1, .2, .9]
    frame[f"{scope}_percentile_rank"] = [1., 10., 2., 20.]
    frame[f"{scope}_peptide"] = "SIINFEKLK"
    plain, combined = (constructor(frame) for constructor in SOURCE_VIEW_PATHS)
    for expr in (expression, expression.replace("affinity.", f"{scope}.affinity.")):
        expected = evaluate_scores(plain.df, parse(expr))
        assert expected.notna().all()
        pd.testing.assert_series_equal(evaluate_scores(combined.df, parse(expr)), expected)


# Normalization must agree at the explicit API and relational-view entry point.
def _reconciled_links(result):
    from topiary import evidence_views, reconcile_evidence
    return evidence_views(reconcile_evidence(result))


def _direct_links(result):
    from topiary import evidence_views
    return evidence_views(result)


RECONCILIATION_PATHS = (_reconciled_links, _direct_links)


@pytest.mark.parametrize("conflict", [False, True])
def test_reconciliation_entry_points_agree(conflict):
    from .test_reconciliation import biological_rows
    rows = biological_rows()
    if conflict:
        rows["orf_id"] = "conflicting"
    result = combine_sources({"source": rows})
    outcomes = []
    for door in RECONCILIATION_PATHS:
        try:
            outcomes.append(door(result))
        except ValueError:
            outcomes.append(None)
    if conflict:
        assert outcomes == [None, None]
    else:
        for name in outcomes[0]:
            pd.testing.assert_frame_equal(outcomes[0][name], outcomes[1][name])


# Reader and optional fragment conversion must interpret native geometry alike.
EXACTO_INPUT_PATHS = (read_exacto, read_exacto_fragments)


@pytest.mark.parametrize("malformed", [False, True])
def test_exacto_table_and_fragment_doors_agree(malformed):
    from .test_io_exacto import primary_rows, table
    rows = primary_rows()
    if malformed:
        rows[0]["type"] = "unsupported"
    outputs = []
    for door in EXACTO_INPUT_PATHS:
        try:
            outputs.append(door(table(rows, "primary_structures"), sample_name="p"))
        except ValueError:
            outputs.append(None)
    if malformed:
        assert outputs == [None, None]
    else:
        result, fragments = outputs
        assert result.df.sequence.tolist() == [f.sequence for f in fragments]
        assert result.df.target_intervals.iloc[0] == [list(i) for i in fragments[0].target_intervals]
        assert result.df.sample_name.tolist() == [f.sample_name for f in fragments]


def test_foreignness_annotation_and_model_metric_remain_distinct():
    """A new score-only kind cannot reinterpret existing saved column policies."""
    from topiary import Column, Foreignness, evaluate_scores

    frame = pd.DataFrame({
        'peptide': ['ACDEFGHIK', 'MTMDKSELV'], 'allele': ['', ''],
        'source_sequence_name': ['first', 'second'], 'peptide_offset': [0, 0],
        'kind': ['foreignness', 'foreignness'], 'score': [0.9, 0.1],
        'prediction_method_name': ['weirdo', 'weirdo'],
        'predictor_version': ['test-v1', 'test-v1'],
        'foreignness': [0.1, 0.9],
    })
    pairs = (
        (Column('foreignness'), parse_dsl('foreignness')),
        (Column('foreignness').clip(0, 1), parse_dsl('foreignness.clip(0, 1)')),
        (Foreignness.score, parse_dsl('foreignness.score')),
        (Foreignness['weirdo'].score, parse_dsl('foreignness[weirdo].score')),
    )
    for native, parsed in pairs:
        pd.testing.assert_series_equal(
            evaluate_scores(frame, native, group_keys=['peptide']),
            evaluate_scores(frame, parsed, group_keys=['peptide']))
    assert evaluate_scores(frame, parse_dsl('foreignness'), group_keys=['peptide']).tolist() == [0.1, 0.9]
    assert evaluate_scores(frame, parse_dsl('foreignness.score'), group_keys=['peptide']).tolist() == [0.9, 0.1]


@pytest.mark.parametrize('construct', HISTORICAL_CONSTRUCTION_PATHS)
def test_historical_constructors_preserve_unknown_provenance_and_reject_conflicts(construct):
    row = _cache_row(predictor_version=None, wt_value=30.)
    source = construct(pd.DataFrame([row, row]), source_id='report')
    assert len(source.df) == 1
    assert source.predictor_version is None
    assert source.df.iloc[0].historical_source_id == 'report'
    with pytest.raises(ValueError, match='conflicting'):
        construct(pd.DataFrame([row, dict(row, wt_value=31.)]), source_id='report')


@pytest.mark.parametrize('replay', ANNOTATION_REPLAY_PATHS)
@pytest.mark.parametrize('annotations', [(False, 0), (True, 1), ({'flag': False}, {'flag': 0}), ([True], [1])])
def test_annotation_replay_doors_preserve_boolean_numeric_identity(replay, annotations):
    rows = pd.DataFrame([_cache_row(annotation=value) for value in annotations])
    output = replay(rows)
    assert len(output) == 2
    assert output.annotation.tolist() == list(annotations)
    assert [type(value) for value in output.annotation] == [type(value) for value in annotations]


# Exact occurrence queries and scans both preserve known inference inputs.
# Unknown legacy context has intentionally different inventory semantics.
PROTEIN_CONTEXT_PATHS = (
    lambda row, n, c: prediction_flanks_match(
        row, n_flank=None if row["prediction_flanks_supplied"] is False else n,
        c_flank=None if row["prediction_flanks_supplied"] is False else c),
    lambda row, n, c: prediction_matches_protein_context(
        row, n + row["peptide"] + c, len(n)),
)

CONTEXTUAL_FALLBACK_PATHS = (
    lambda cache, peptide: cache.predict_contextual_peptides_dataframe(
        [peptide], n_flanks=["MA"], c_flanks=["GG"]),
    lambda cache, peptide: cache.predict_proteins_dataframe({"p": "MA" + peptide + "GG"}),
)

# Selecting a patient genotype means the same thing for exact occurrences and
# protein scans. A reusable cache must not leak another patient's alleles
# through one door while the other correctly filters them (topiary#547).
CACHE_SELECTED_ALLELE_PATHS = (
    lambda cache, peptide: cache.predict_contextual_peptides_dataframe(
        [peptide], n_flanks=[""], c_flanks=[""]),
    lambda cache, peptide: cache.predict_proteins_dataframe({"p": peptide}),
)


def test_contextual_cache_doors_share_selected_alleles_and_restore_union():
    peptide = "SIINFEKLA"
    rows = pd.DataFrame([dict(
        peptide=peptide, peptide_length=len(peptide), allele=allele,
        kind="pMHC_affinity", value=value, score=1 / value,
        affinity=value, percentile_rank=1., prediction_method_name="test",
        predictor_version="1", n_flank="", c_flank="",
        prediction_flanks_supplied=True,
        prediction_n_flank_limit=2, prediction_c_flank_limit=2,
        prediction_mhc_dependence="single_allele",
    ) for allele, value in (("HLA-A*02:01", 20.), ("HLA-A*03:01", 30.))])
    for door in CACHE_SELECTED_ALLELE_PATHS:
        cache = CachedPredictor(rows)
        cache.alleles = ["HLA-A*02:01"]
        assert door(cache, peptide).allele.tolist() == ["HLA-A*02:01"]
        cache.alleles = None
        assert set(door(cache, peptide).allele) == {
            "HLA-A*02:01", "HLA-A*03:01"}

def _prediction_frame_through_scan(frame):
    model = RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[9])
    model.predict_proteins_dataframe = lambda sequences: frame
    return TopiaryPredictor(models=model).predict_from_named_sequences({"query": "SIINFEKLA"})


PREDICTION_SCHEMA_PATHS = (from_predictions, _prediction_frame_through_scan)


@pytest.mark.parametrize("flag,n,c,requested_n,requested_c,expected", [
    (True, "MA", "GG", "MA", "GG", True),
    (True, "MA", "GG", "WW", "GG", False),
    (True, "", "", "", "", True),
    (True, "", "", "MA", "GG", False),
    (True, "", "GG", "MA", "GG", False),
    (True, "MA", "", "MA", "GG", False),
    (False, "MA", "GG", "WW", "CC", True),
    (False, "", "", "MA", "GG", True),
])
def test_protein_and_exact_context_agree_on_explicit_inference(flag, n, c, requested_n, requested_c, expected):
    row = dict(peptide="SIINFEKLA", n_flank=n, c_flank=c, prediction_flanks_supplied=flag)
    assert [door(row, requested_n, requested_c) for door in PROTEIN_CONTEXT_PATHS] == [expected, expected]


@pytest.mark.parametrize("matching", [True, False])
def test_prediction_schema_doors_validate_model_name_aliases(matching):
    frame = pd.DataFrame([dict(peptide="SIINFEKLA", kind="pMHC_affinity", value=10.,
                               predictor_name="test", prediction_method_name="test" if matching else "other",
                               allele="HLA-A*02:01", predictor_version="1", source_sequence_name="query", offset=0)])
    for door in PREDICTION_SCHEMA_PATHS:
        if matching:
            result = door(frame)
            assert result.columns.is_unique
            assert result.prediction_method_name.tolist() == ["test"]
        else:
            with pytest.raises(ValueError, match="model-name aliases"):
                door(frame)


# The direct producer and a cache miss must retain the same scan-window policy.
PROTEIN_SCAN_PRODUCER_PATHS = (
    lambda model, proteins: TopiaryPredictor(models=model).predict_from_named_sequences(proteins),
    lambda model, proteins: CachedPredictor(fallback=model).predict_proteins_dataframe(proteins),
)


# Serialization must preserve each producer's inference inputs and row presence.
PROTEIN_SCAN_REPLAY_PATHS = (
    lambda frame: frame.copy(),
    lambda frame: TopiaryResult(frame).to_wide().long_df,
)


@pytest.mark.parametrize('kind,allele,value,score', [
    ('pMHC_presentation', 'HLA-A*02:01', None, 0.42),
    ('antigen_processing', '', None, 0.63),
    ('pMHC_affinity', 'HLA-A*02:01', 120.0, 0.8),
])
def test_prediction_schema_doors_preserve_typed_measurements(kind, allele, value, score):
    """A score-only output must remain reconstructible as the producer's type."""
    from mhctools import Prediction

    original = Prediction(kind=kind, peptide='SIINFEKLA', allele=allele,
                          value=value, score=score, percentile_rank=2.0,
                          predictor_name='test', predictor_version='1',
                          source_sequence_name='query', offset=0)
    raw = pd.DataFrame([original.to_row()])
    for door in PREDICTION_SCHEMA_PATHS:
        frame = door(raw)
        row = frame.iloc[0]
        restored = Prediction(
            kind=row.kind, peptide=row.peptide, allele=row.allele,
            value=None if pd.isna(row.value) else row.value, score=row.score,
            percentile_rank=row.percentile_rank,
            measurement_context=row.measurement_context,
            predictor_name=row.prediction_method_name, predictor_version=row.predictor_version,
            source_sequence_name=row.source_sequence_name, offset=int(row.peptide_offset))
        assert restored == original
        assert pd.isna(row.value) if value is None else row.value == value


CLEAVAGE_RESULT_PATHS = (
    ("native", from_cleavage_results),
    ("serialized", lambda results: from_cleavage_results(
        result.to_dict() for result in results)),
)

FASTA_INPUT_PATHS = (
    ("records", lambda path: list(iter_fasta_records(path))),
    ("proteins", read_fasta),
    ("peptides", read_peptide_fasta),
    ("self_proteome", SelfProteome.from_fasta),
)


def selected_windows_through_native(model, sequences, windows):
    frame = from_predictions(model.predict_proteins_dataframe(sequences))
    selected = set(windows)
    return frame.loc[[
        (row.source_sequence_name, row.peptide_offset, row.peptide_length) in selected
        for row in frame.itertuples()]].reset_index(drop=True)


def selected_windows_through_helper(model, sequences, windows):
    from topiary import predict_protein_windows
    return from_predictions(predict_protein_windows(model, sequences, windows))


PROTEIN_WINDOW_PREDICTION_PATHS = (
    selected_windows_through_native, selected_windows_through_helper,
)


@pytest.mark.parametrize("flanked", [False, True])
@pytest.mark.parametrize("cached", [False, True])
def test_selected_windows_match_native_scanner(flanked, cached):
    from .test_protein_fallback import ProteinModel, filled_cache

    model = ProteinModel(lengths=(8, 9))
    model.uses_flanking_sequences = flanked
    # Exact native comparison includes X and U; this API selects geometry,
    # while x_free_protein_windows independently applies the X policy.
    sequences = {"first": "XMNPQRSTUYWACDEFGHIK", "second": "XMNPQRSTUYWACDEFGHIK"}
    windows = [("first", 3, 8), ("first", 5, 9), ("second", 5, 9)]
    producer = filled_cache(model, sequences)[0] if cached else model
    columns = ["source_sequence_name", "peptide_offset", "peptide", "allele", "kind", "value", "score", "n_flank", "c_flank"]
    frames = [door(producer, sequences, windows).sort_values(columns[:2])[columns].reset_index(drop=True)
              for door in PROTEIN_WINDOW_PREDICTION_PATHS]
    pd.testing.assert_frame_equal(frames[0], frames[1], check_dtype=False)


def test_isovar_result_and_effect_agree_on_effect_metadata():
    """describe_isovar_result, fragment_from_isovar_result, and fragment_from_effect agree on metadata (#659, #664)."""
    from varcode import Variant
    from topiary import fragment_from_effect

    real_variant = Variant("1", 148105470, "C", "CATCT", "GRCh38")

    class Substitution:
        mutant_protein_sequence = "MKTVRQERLKSIVRILE"
        original_protein_sequence = "MKTVAQERLKSIVRILE"
        aa_mutation_start_offset = 4
        aa_mutation_end_offset = 5
        gene_name = "BRAF"
        gene_id = "ENSG00000157764"
        transcript_id = "ENST00000288602"
        transcript_name = "BRAF-204"
        short_description = "p.A5R"
        variant = real_variant

    effect = Substitution()
    protein = SimpleNamespace(
        amino_acids="MKTVRQERLKSIVRILE",
        mutation_start_idx=4,
        mutation_end_idx=5,
        gene_name="BRAF",
        transcript_ids=["ENST00000288602"],
        transcript_names=["BRAF-204"],
        num_supporting_reads=10,
        num_supporting_fragments=8,
    )
    result = SimpleNamespace(
        variant=real_variant,
        top_protein_sequence=protein,
        predicted_effect=effect,
        passes_all_filters=True,
        filter_values={"has_mutant_protein_sequence_from_rna": True},
    )

    desc, rna_frag = (door(result) for door in ISOVAR_RESULT_PATHS)
    ref_frag = fragment_from_effect(effect, padding_around_mutation=4)

    assert rna_frag is not None and ref_frag is not None
    assert rna_frag.variant == ref_frag.variant == "chr1 g.148105470_148105471insATCT"
    assert rna_frag.effect == desc["predicted_effect"] == ref_frag.effect == "p.A5R"
    assert rna_frag.effect_type == desc["predicted_effect_class"] == ref_frag.effect_type == "Substitution"
    assert rna_frag.gene_id == ref_frag.gene_id == "ENSG00000157764"
    for key in (
        "variant_contig", "variant_start", "variant_ref", "variant_alt",
        "variant_original_start", "variant_original_ref", "variant_original_alt",
        "variant_reference_name",
    ):
        assert rna_frag.annotations[key] == ref_frag.annotations[key]


@pytest.mark.parametrize("in_scope_roles", [None, ("exclude",), ("exclude", "review", "allow")])
def test_oncoref_bundle_roles_agree_across_self_evidence_apis(tmp_path, in_scope_roles):
    """match_candidates, self_matches_in_windows, and binding_evidence agree on roles (#124)."""
    from .test_self_proteome import TestOncorefSequenceBundle, _write_verified_oncoref_bundle

    bundle_dir = tmp_path / "bundle"
    bundle_id = _write_verified_oncoref_bundle(bundle_dir, TestOncorefSequenceBundle._sample_records())
    ref = SelfProteome.from_oncoref_bundle(
        bundle_dir, peptide_lengths=[8], expected_id=bundle_id, require_current=False,
    )
    peptides = ["SIINFEKL", "GILGFVFT", "ELAGIGIL"]
    match_result = SELF_MATCH_PATHS[0](ref, peptides, in_scope_roles=in_scope_roles)

    window_results = [
        door(ref, peptides, in_scope_roles=in_scope_roles)
        for door in SELF_WINDOW_PATHS
    ]
    shared_cols = list(match_result.df.columns)
    pd.testing.assert_frame_equal(window_results[0].df[shared_cols], window_results[1].df[shared_cols])

    preds = [
        dict(peptide=p, allele="HLA-A*02:01", kind="pMHC_affinity", value=25.0,
             percentile_rank=0.5, prediction_method_name="synthetic", predictor_version="1")
        for p in peptides
    ]
    binding_result = SELF_BINDING_PATHS[0](
        ref, peptides, alleles=["HLA-A*02:01"] * 3, predictions=preds,
        prediction_method_name="synthetic", predictor_version="1",
        in_scope_roles=in_scope_roles,
    )
    assert binding_result.extra["self_search"]["in_scope_roles"] == match_result.extra["self_search"]["in_scope_roles"]

    pred_result = TopiaryResult(pd.DataFrame(preds))
    attached_match = ATTACH_SELF_EVIDENCE_PATHS[0](pred_result, match_result)
    attached_binding = ATTACH_SELF_EVIDENCE_PATHS[0](pred_result, binding_result)
    shared_role_cols = [
        "peptide", "self_has_unsafe_match", "self_has_review_match",
    ]
    pd.testing.assert_frame_equal(
        attached_match.df[shared_role_cols],
        attached_binding.df[shared_role_cols],
    )


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"groups": ["core"]},
        {"groups": ["manufacturability"]},
        {"groups": ["immunogenicity"]},
        {"groups": ["core", "manufacturability"]},
        {"include": ["charge", "c_terminal_cysteine", "max_7mer_hydrophobicity", "tcr_aromaticity"]},
        {"groups": ["manufacturability"], "prefix": "wt_"},
    ],
)
def test_peptide_properties_and_add_peptide_properties_agree(options):
    """Scalar peptide_properties and DataFrame add_peptide_properties agree on every value and error."""
    import math
    from topiary.properties import _PROPERTIES, _SCALAR_PROPERTIES

    assert list(_SCALAR_PROPERTIES.keys()) == list(_PROPERTIES.keys())

    peptides = [
        "",
        "C",
        "P",
        "N",
        "M",
        "Q",
        "E",
        "A",
        "AAAAAA",
        "QAAAAAC",
        "SIINFEKL",
        "GILGFVFTL",
        "ELAGIGILTV",
        "NDPDPFWYKRH",
        "MAAAADPDPCFWYKKRRDDPP",
        "SIINXEKL",
    ]
    scalar_rows, df_rows = (door(peptides, **options) for door in PEPTIDE_PROPERTIES_PATHS)
    assert len(scalar_rows) == len(df_rows) == len(peptides)
    for peptide, left, right in zip(peptides, scalar_rows, df_rows):
        assert list(left.keys()) == list(right.keys()), f"key mismatch on {peptide!r}"
        for key in left:
            lv, rv = left[key], right[key]
            if isinstance(lv, float) and math.isnan(lv):
                assert isinstance(rv, float) and math.isnan(rv), f"{peptide!r}.{key}: {lv!r} vs {rv!r}"
            elif isinstance(lv, bool):
                assert isinstance(rv, bool) and lv is rv, f"{peptide!r}.{key}: {lv!r} vs {rv!r}"
            else:
                assert lv == pytest.approx(rv), f"{peptide!r}.{key}: {lv!r} vs {rv!r}"


def test_peptide_properties_paths_refuse_invalid_options_identically():
    """Both doors raise the same ValueError on unknown properties/groups and accept generator include."""
    for bad_options, pattern in (
        ({"include": ["nonexistent"]}, "Unknown properties"),
        ({"groups": ["bogus"]}, "Unknown groups"),
    ):
        for door in PEPTIDE_PROPERTIES_PATHS:
            with pytest.raises(ValueError, match=pattern):
                door(["SIINFEKL"], **bad_options)

    gen_result = peptide_properties("SIINFEKL", include=(k for k in ("charge", "cysteine_count")))
    assert gen_result == {"charge": pytest.approx(0.0), "cysteine_count": 0}

    for bad_peptide in (None, 123, ["SIINFEKL"], pd.DataFrame({"peptide": ["SIINFEKL"]})):
        with pytest.raises(TypeError, match="peptide must be a str"):
            peptide_properties(bad_peptide)


def test_variant_report_preserves_prediction_and_fragment_selection(cancer_test_variants):
    from mhctools import RandomBindingPredictor
    from topiary import TopiaryPredictor, VariantReport, fragments_from_variants

    predictor = TopiaryPredictor(
        models=[RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[9])],
    )
    expected = predictor.predict_from_variants(cancer_test_variants)
    predicted = VariantReport()
    observed = predictor.predict_from_variants(cancer_test_variants, variant_report=predicted)
    for column in ("fragment_id", "peptide", "peptide_offset", "mutation_start_in_peptide"):
        assert expected[column].tolist() == observed[column].tolist()
    translated = VariantReport()
    fragments_from_variants(
        cancer_test_variants, variant_report=translated,
        padding_around_mutation=predictor.padding_around_mutation, epitope_lengths=[9],
    )
    assert list(predicted.rows()) == list(translated.rows())
    assert {fid for row in predicted.rows() for fid in row["fragment_ids"]} == set(observed.fragment_id)
