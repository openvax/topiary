"""Species chooses source/reference data without rewriting presenting alleles."""

from argparse import Namespace
from types import SimpleNamespace

import pandas as pd
import pytest
from pyensembl import EnsemblRelease

from topiary.cli import args as cli
from topiary.cli.protein_changes import genome_from_args
from topiary.cli.references import exclusion_options, validate_source_options


HUMAN = "homo_sapiens"
MOUSE = "mus_musculus"
PEPTIDES = {HUMAN: "SIINFEKLA", MOUSE: "AAAAAAAAA"}
CONTROL = "VVVVVVVVV"


def prediction_args(*extra, alleles="HLA-A*02:01"):
    return cli.arg_parser.parse_args(
        [
            "--mhc-predictor",
            "random",
            "--mhc-alleles",
            alleles,
            "--mhc-peptide-lengths",
            "9",
            *extra,
        ]
    )


def install_species_sources(monkeypatch):
    calls = []

    def genes(names, *, species, release):
        calls.append(("source", species, release))
        return {"target": PEPTIDES[species], "control": CONTROL}

    def background(*, species, release):
        calls.append(("background", species, release))
        return {"shared_header": PEPTIDES[species]}

    monkeypatch.setattr(cli, "sequences_from_gene_names", genes)
    monkeypatch.setattr(cli, "ensembl_proteome", background)
    return calls


@pytest.mark.parametrize(
    "flag,loader",
    [
        ("--gene-names", "sequences_from_gene_names"),
        ("--gene-ids", "sequences_from_gene_ids"),
        ("--transcript-ids", "sequences_from_transcript_ids"),
        ("--ensembl-proteome", "ensembl_proteome"),
    ],
)
def test_all_ensembl_direct_sources_receive_species_and_release(
    monkeypatch, flag, loader
):
    calls = []

    def load(*args, **kwargs):
        calls.append(kwargs)
        return {"mouse": PEPTIDES[MOUSE]}

    monkeypatch.setattr(cli, loader, load)
    flags = [flag] if flag == "--ensembl-proteome" else [flag, "identifier"]
    args = prediction_args(*flags, "--species", "mouse", "--ensembl-release", "102")
    assert cli.predict_epitopes_from_args(args).peptide.tolist() == [PEPTIDES[MOUSE]]
    assert calls == [{"species": MOUSE, "release": 102}]


def test_cta_can_be_human_with_a_mouse_background(monkeypatch):
    calls = install_species_sources(monkeypatch)
    monkeypatch.setattr(cli, "cta_sequences", lambda release: {"cta": PEPTIDES[HUMAN]})
    args = prediction_args(
        "--cta",
        "--species",
        "Homo sapiens",
        "--exclude-ensembl",
        "--exclude-species",
        "mouse",
        "--exclude-ensembl-release",
        "102",
    )
    result = cli.predict_epitopes_from_args(args)
    assert result.peptide.tolist() == [PEPTIDES[HUMAN]]
    assert result.allele.tolist() == ["HLA-A*02:01"]
    assert calls == [("background", MOUSE, 102)]


@pytest.mark.parametrize(
    "extra,message",
    [
        (["--gene-names", "Trp53", "--species", "mouse"], "--ensembl-release"),
        (["--cta", "--species", "mouse"], "--ensembl-release"),
        (
            ["--cta", "--species", "rat", "--ensembl-release", "115"],
            "--cta.*OncoRef CTA membership",
        ),
        (["--gene-names", "TP53", "--genome", "GRCm38:102"], "Direct sequence inputs"),
        (["--gene-names", "TP53", "--exclude-species", "mouse"], "require a built-in"),
    ],
)
def test_invalid_species_requests_fail_before_loading_a_model(
    monkeypatch, extra, message
):
    monkeypatch.setattr(
        cli, "sequences_from_gene_names", lambda *a, **k: {"p": CONTROL}
    )

    def forbidden(*args, **kwargs):
        pytest.fail("A model must not be constructed for invalid source options")

    monkeypatch.setattr(cli, "predictors_from_args", forbidden)
    monkeypatch.setattr(cli, "cta_sequences", forbidden)
    with pytest.raises(ValueError, match=message):
        cli.predict_epitopes_from_args(prediction_args(*extra))


@pytest.mark.parametrize("species_flag,expected_species", [("mouse", MOUSE), ("dog", "canis_familiaris")])
def test_cta_and_exclude_non_cta_accept_mouse_and_dog_with_release(
    monkeypatch, species_flag, expected_species
):
    cta_calls = []
    non_cta_calls = []

    def fake_cta(*, release, species="homo_sapiens"):
        cta_calls.append((species, release))
        return {"cta": PEPTIDES[MOUSE], "control": CONTROL}

    def fake_non_cta(*, release, species="homo_sapiens"):
        non_cta_calls.append((species, release))
        return {"normal": PEPTIDES[MOUSE]}

    monkeypatch.setattr(cli, "cta_sequences", fake_cta)
    monkeypatch.setattr(cli, "non_cta_sequences", fake_non_cta)
    args = prediction_args(
        "--cta",
        "--species",
        species_flag,
        "--ensembl-release",
        "115",
        "--exclude-non-cta",
    )
    result = cli.predict_epitopes_from_args(args)
    assert result.peptide.tolist() == [CONTROL]
    assert cta_calls == [(expected_species, 115)]
    assert non_cta_calls == [(expected_species, 115)]


def test_exclude_non_cta_rejects_unsupported_species_before_loading(monkeypatch):
    install_species_sources(monkeypatch)
    monkeypatch.setattr(
        cli, "non_cta_sequences", lambda *a, **k: pytest.fail("must not run for rat")
    )
    args = prediction_args(
        "--gene-names",
        "Trp53",
        "--species",
        "mouse",
        "--ensembl-release",
        "102",
        "--exclude-non-cta",
        "--exclude-species",
        "rat",
        "--exclude-ensembl-release",
        "115",
    )
    with pytest.raises(ValueError, match="OncoRef CTA membership"):
        cli.predict_epitopes_from_args(args)


def test_human_only_tissue_background_checks_reference_not_antigen_species(monkeypatch):
    calls = install_species_sources(monkeypatch)
    reference_calls = []

    def human_reference(*args, **kwargs):
        reference_calls.append(kwargs)
        return {"normal": PEPTIDES[HUMAN]}

    monkeypatch.setattr(cli, "tissue_expressed_sequences", human_reference)
    args = prediction_args(
        "--gene-names",
        "Trp53",
        "--species",
        "mouse",
        "--ensembl-release",
        "102",
        "--exclude-tissues",
        "lung",
    )
    with pytest.raises(ValueError, match="human-only"):
        cli.predict_epitopes_from_args(args)
    assert reference_calls == []
    args.exclude_species = "human"
    result = cli.predict_epitopes_from_args(args)
    assert sorted(result.peptide) == sorted([PEPTIDES[MOUSE], CONTROL])
    assert reference_calls == [{"release": None}]
    assert calls == [("source", MOUSE, 102), ("source", MOUSE, 102)]


def test_variant_background_uses_actual_annotation_not_ignored_genome_flag(monkeypatch):
    calls = install_species_sources(monkeypatch)
    variants = [SimpleNamespace(genome=EnsemblRelease(102, "mouse"))]
    monkeypatch.setattr(cli, "variant_collection_from_args", lambda args: variants)

    def predict(self, variants, **kwargs):
        assert variants[0].genome.species.latin_name == MOUSE
        return self.predict_from_named_sequences(
            {"target": PEPTIDES[MOUSE], "control": CONTROL}
        )

    monkeypatch.setattr(cli.TopiaryPredictor, "predict_from_variants", predict)
    args = prediction_args(
        "--maf", "mouse.maf", "--genome", "GRCh38:115", "--exclude-ensembl"
    )
    result = cli.predict_epitopes_from_args(args)
    assert result.peptide.tolist() == [CONTROL]
    assert result.allele.tolist() == ["HLA-A*02:01"]
    assert calls == [("background", MOUSE, 102)]
    args.species = "human"
    with pytest.raises(ValueError, match="conflicts with input annotation species"):
        cli.predict_epitopes_from_args(args)
    args.species = "mouse"
    args.ensembl_release = 115
    with pytest.raises(ValueError, match="conflicts with input annotation release"):
        cli.predict_epitopes_from_args(args)


def test_explicit_background_does_not_borrow_the_sources_release():
    args = Namespace(
        species="human",
        ensembl_release=115,
        exclude_species="mouse",
        exclude_ensembl=True,
    )
    with pytest.raises(ValueError, match="--exclude-ensembl-release"):
        exclusion_options(args)
    args.exclude_ensembl_release = 102
    assert exclusion_options(args) == {"species": MOUSE, "release": 102}


def test_ambiguous_or_custom_annotations_need_an_explicit_background():
    human, mouse = EnsemblRelease(75, "human"), EnsemblRelease(102, "mouse")
    args = Namespace(exclude_ensembl=True)
    with pytest.raises(ValueError, match="multiple species"):
        exclusion_options(args, [human, mouse])
    with pytest.raises(ValueError, match="one numbered Ensembl release"):
        exclusion_options(args, [human, EnsemblRelease(115, "human")])
    args.exclude_ensembl_release = 75
    assert exclusion_options(args, [human, EnsemblRelease(115, "human")]) == {
        "species": HUMAN,
        "release": 75,
    }
    args.exclude_ensembl_release = None
    custom = SimpleNamespace(species=mouse.species, release=None)
    with pytest.raises(ValueError, match="one numbered Ensembl release"):
        exclusion_options(args, [custom])
    custom.release = "2026_04"
    with pytest.raises(ValueError, match="one numbered Ensembl release"):
        exclusion_options(args, [custom])
    args.exclude_species = "human"
    assert exclusion_options(args, [human, mouse]) == {
        "species": HUMAN,
        "release": None,
    }
    args.exclude_ensembl = False
    args.exclude_species = None
    assert exclusion_options(args, [human, mouse]) is None
    validate_source_options(args, [human, mouse])


def test_protein_change_source_checks_species_and_release():
    args = Namespace(genome="GRCm38:102", species="mouse", ensembl_release=102)
    genome = genome_from_args(args)
    assert genome.species.latin_name == MOUSE and genome.release == 102
    args.genome = None
    assert genome_from_args(args) == genome
    args.genome = "GRCh38:115"
    with pytest.raises(ValueError, match="conflicts with input annotation species"):
        genome_from_args(args)


def test_multiple_background_fastas_keep_colliding_headers(tmp_path):
    paths = []
    for species, peptide in PEPTIDES.items():
        path = tmp_path / (species + ".fasta")
        path.write_text(">shared_header\n" + peptide + "\n")
        paths.append(str(path))
    frame = pd.DataFrame({"peptide": [*PEPTIDES.values(), CONTROL]})
    args = Namespace(exclude_fasta=paths, exclude_mode="exact")
    result = cli._apply_exclusion(frame, args)
    assert result.peptide.tolist() == [CONTROL]


def test_cta_cli_filter_flags_forward_to_sources_and_self_proteome(monkeypatch, tmp_path):
    cta_calls = []
    cta_frag_calls = []
    non_cta_calls = []
    self_proteome_calls = []

    def fake_cta(**kwargs):
        cta_calls.append(kwargs)
        return {"cta": PEPTIDES[HUMAN], "control": CONTROL}

    def fake_cta_fragments(**kwargs):
        from topiary import ProteinFragment

        cta_frag_calls.append(kwargs)
        return [
            ProteinFragment(
                fragment_id="cta:G1:T1",
                source_type="cta",
                sequence=CONTROL,
                gene="G1",
                gene_id="ENSG1",
                transcript_id="T1",
            )
        ]

    def fake_non_cta(**kwargs):
        non_cta_calls.append(kwargs)
        return {"normal": PEPTIDES[HUMAN]}

    class FakeSelfProteome:
        @classmethod
        def from_ensembl(cls, **kwargs):
            self_proteome_calls.append(kwargs)
            return None

    monkeypatch.setattr(cli, "cta_sequences", fake_cta)
    monkeypatch.setattr(cli, "non_cta_sequences", fake_non_cta)
    monkeypatch.setattr(cli, "SelfProteome", FakeSelfProteome)
    monkeypatch.setattr("topiary.sources.cta_fragments", fake_cta_fragments)

    args = prediction_args(
        "--cta",
        "--exclude-non-cta",
        "--nearest-self-ensembl",
        "--cta-group",
        "CTA-G",
        "--cta-origin",
        "germline",
        "--cta-exclude-origin",
        "CTA-O",
        "--cta-sex",
        "female",
        "--cta-ectopic-only",
        "--cta-replicated-only",
        "--cta-mode",
        "standard",
    )
    result = cli.predict_epitopes_from_args(args)
    assert result.peptide.tolist() == [CONTROL]
    expected_source_kwargs = {
        "release": None,
        "group": "CTA-G",
        "origin": "germline",
        "exclude_origin": "CTA-O",
        "sex": "female",
        "ectopic_only": True,
        "replicated_only": True,
        "mode": "standard",
    }
    assert cta_calls == [expected_source_kwargs]
    assert non_cta_calls == [expected_source_kwargs]
    assert self_proteome_calls == [{
        "species": HUMAN,
        "release": None,
        "peptide_lengths": (9,),
        "cta_group": "CTA-G",
        "cta_filters": {
            "origin": "germline",
            "exclude_origin": "CTA-O",
            "sex": "female",
            "ectopic_only": True,
            "replicated_only": True,
            "mode": "standard",
        },
    }]

    # Unified fragment pipeline (--output-fragments) forwards the same CTA filter flags.
    frag_out = tmp_path / "cta_frags.tsv"
    unified_args = prediction_args(
        "--cta",
        "--cta-group",
        "CTA-G",
        "--cta-sex",
        "female",
        "--cta-ectopic-only",
        "--output-fragments",
        str(frag_out),
    )
    unified_result = cli.predict_epitopes_from_args(unified_args)
    assert unified_result.peptide.tolist() == [CONTROL]
    assert cta_frag_calls == [{
        "release": None,
        "sample_name": None,
        "group": "CTA-G",
        "sex": "female",
        "ectopic_only": True,
    }]


@pytest.mark.parametrize(
    "extra,message",
    [
        (["--gene-names", "TP53", "--cta-group", "CTA-G"], "require --cta"),
        (["--gene-names", "TP53", "--cta-sex", "female"], "require --cta"),
        (["--cta", "--cta-group", "Unsafe"], "background and exclusion"),
        (["--cta", "--cta-group", "all"], "background and exclusion"),
    ],
)
def test_invalid_cta_cli_filter_flags_fail_before_loading_model(monkeypatch, extra, message):
    monkeypatch.setattr(cli, "sequences_from_gene_names", lambda *a, **k: {"p": CONTROL})

    def forbidden(*args, **kwargs):
        pytest.fail("A model must not be constructed for invalid CTA flags")

    monkeypatch.setattr(cli, "predictors_from_args", forbidden)
    monkeypatch.setattr(cli, "cta_sequences", forbidden)
    with pytest.raises(ValueError, match=message):
        cli.predict_epitopes_from_args(prediction_args(*extra))
