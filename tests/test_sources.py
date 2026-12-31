"""Tests for topiary.sources — Ensembl and PirlyGenes sequence sources."""

import pytest

from topiary import AMINO_ACIDS
from topiary.sources import (
    available_tissues,
    cta_sequences,
    ensembl_proteome,
    non_cta_sequences,
    representative_transcript,
    sequences_from_gene_names,
    sequences_from_gene_ids,
    sequences_from_transcript_ids,
    tissue_expressed_gene_ids,
)


def test_wheel_preflight_rejects_missing_and_corrupt_references(tmp_path, monkeypatch):
    from oncoref import reference_data
    from .check_oncoref_references import check_references

    monkeypatch.delenv("CANCERDATA_DATA_DIR", raising=False)
    monkeypatch.setenv("ONCOREF_CACHE_DIR", str(tmp_path))
    name = "dog-target-selection"
    with pytest.raises(reference_data.ReferenceDataError, match=name):
        check_references()

    # A restored artifact can be the right length with the wrong content.
    path = reference_data.local_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.truncate(reference_data.preflight(name)["bytes"])
    with pytest.raises(RuntimeError, match=name):
        check_references()


def test_sequences_from_gene_names():
    seqs = sequences_from_gene_names(["BRAF", "TP53"])
    assert len(seqs) == 2
    keys = list(seqs.keys())
    assert any("BRAF" in k for k in keys)
    assert any("TP53" in k for k in keys)
    # BRAF protein should be ~766 aa
    braf_seq = [v for k, v in seqs.items() if "BRAF" in k][0]
    assert len(braf_seq) > 700


def test_sequences_from_gene_names_unknown():
    seqs = sequences_from_gene_names(["BRAF", "NOTAREALGENE_XYZ"])
    assert len(seqs) == 1


def test_sequences_from_gene_ids():
    # BRAF = ENSG00000157764
    seqs = sequences_from_gene_ids(["ENSG00000157764"])
    assert len(seqs) == 1
    assert any("BRAF" in k for k in seqs.keys())


def test_sequences_from_transcript_ids():
    # BRAF-001 = ENST00000496384
    seqs = sequences_from_transcript_ids(["ENST00000496384"])
    assert len(seqs) == 1


@pytest.mark.pirlygenes
def test_cta_sequences():
    seqs = cta_sequences()
    assert len(seqs) > 100  # ~257 CTA genes, some may lack protein
    # All should be non-empty protein sequences
    for seq in seqs.values():
        assert len(seq) > 0


@pytest.mark.pirlygenes
def test_available_tissues():
    tissues = available_tissues()
    assert "heart_muscle" in tissues
    assert "lung" in tissues
    assert "testis" in tissues
    assert len(tissues) >= 40


@pytest.mark.pirlygenes
def test_tissue_expressed_gene_ids():
    gene_ids = tissue_expressed_gene_ids(["testis"], min_ntpm=1.0)
    assert len(gene_ids) > 1000  # many genes expressed in testis


@pytest.mark.pirlygenes
def test_tissue_expressed_gene_ids_strict():
    loose = tissue_expressed_gene_ids(["heart_muscle"], min_ntpm=1.0)
    strict = tissue_expressed_gene_ids(["heart_muscle"], min_ntpm=100.0)
    assert len(strict) < len(loose)


def test_predictor_with_alleles_and_model_classes():
    from mhctools import RandomBindingPredictor
    from topiary import TopiaryPredictor, Affinity

    predictor = TopiaryPredictor(
        models=[RandomBindingPredictor],
        alleles=["A*03:01"],
        filter_by=Affinity <= 500,
    )
    assert len(predictor.models) == 1
    assert "HLA-A*03:01" in predictor.models[0].alleles


def test_predictor_filter_and_sort_by_separate():
    from mhctools import RandomBindingPredictor
    from topiary import TopiaryPredictor, Affinity, Presentation

    predictor = TopiaryPredictor(
        models=RandomBindingPredictor(alleles=["A*03:01"]),
        filter_by=Affinity <= 500,
        sort_by=[Presentation.score, Affinity.score],
    )
    assert predictor.filter_by is not None
    assert len(predictor.sort_by) == 2


# What release=None actually selects (#382). The docs claimed "the latest
# installed GRCh38 release (93 for human)"; neither half was true, and the
# stale claim caused the CI cache failure fixed by #379/#381.


def test_default_human_release_is_the_one_pyensembl_exposes():
    import pyensembl

    from topiary import ensembl_genome

    # Not "the latest release whose data is installed", and not a number
    # pinned in topiary: whatever the installed pyensembl points at.
    assert ensembl_genome(None, "human") is pyensembl.ensembl_grch38
    # Any spelling pyensembl accepts names the same species.
    assert ensembl_genome(None, "homo_sapiens") is pyensembl.ensembl_grch38


def test_non_human_species_has_no_default_release():
    from topiary.sources import ensembl_genome

    with pytest.raises(ValueError, match="Must specify release"):
        ensembl_genome(None, "mouse")


def test_the_module_docstring_states_the_rule_it_follows():
    """The docstring every public function's `release` entry points at."""
    import topiary.sources as sources

    note = sources.__doc__
    assert "Which Ensembl release" in note
    assert "ensembl_grch38" in note
    # The two claims that were wrong, and must not come back.
    assert "latest installed" not in note
    assert "93" not in note
    for name in ("ensembl_proteome", "sequences_from_gene_names", "cta_sequences",
                 "non_cta_sequences", "tissue_expressed_sequences"):
        assert "release : int, optional" in getattr(sources, name).__doc__, name


# ---------------------------------------------------------------------------
# Representative transcript (#573)
#
# Picking the longest translation handed predictors proteins Ensembl itself
# marks as incomplete: three CTA genes translate to a sequence starting with
# X, which MHCflurry rejects, and `topiary --cta` ended there.
# ---------------------------------------------------------------------------


class FakeTranscript:
    """The transcript attributes representative_transcript reads."""

    def __init__(self, transcript_id, protein_sequence, complete=True,
                 biotype="protein_coding"):
        self.id = transcript_id
        self.protein_sequence = protein_sequence
        self.complete = complete
        self.biotype = biotype


def test_representative_transcript_prefers_a_complete_translation():
    incomplete = FakeTranscript("ENST2", "X" + "A" * 200, complete=False)
    complete = FakeTranscript("ENST1", "M" + "A" * 100)

    assert representative_transcript([incomplete, complete]) is complete


def test_representative_transcript_skips_nonsense_mediated_decay():
    decay = FakeTranscript("ENST1", "M" + "A" * 200, biotype="nonsense_mediated_decay")
    coding = FakeTranscript("ENST2", "M" + "A" * 100)

    assert representative_transcript([decay, coding]) is coding


def test_representative_transcript_takes_the_longest_of_equally_good_ones():
    short = FakeTranscript("ENST1", "M" + "A" * 100)
    long = FakeTranscript("ENST2", "M" + "A" * 200)

    assert representative_transcript([short, long]) is long


def test_representative_transcript_breaks_ties_by_id():
    """Two transcripts of the same protein must not alternate between runs."""
    first = FakeTranscript("ENST1", "MAAA")
    second = FakeTranscript("ENST2", "MAAA")

    assert representative_transcript([second, first]) is first
    assert representative_transcript([first, second]) is first


def test_representative_transcript_falls_back_when_nothing_is_complete():
    """A GTF annotating no start codons still gets a representative."""
    short = FakeTranscript("ENST1", "MAAA", complete=False)
    long = FakeTranscript("ENST2", "MAAAAAA", complete=False)

    assert representative_transcript([short, long]) is long


def test_representative_transcript_without_any_translation():
    assert representative_transcript([FakeTranscript("ENST1", None)]) is None


def test_representative_transcript_short_circuits_complete_on_lower_ranked_isoforms():
    """Once the highest-ranked coding transcript is complete, lower isoforms are not queried."""
    checked = []

    class CountingTranscript(FakeTranscript):
        @property
        def complete(self):
            checked.append(self.id)
            return self._complete

        @complete.setter
        def complete(self, value):
            self._complete = value

    winner = CountingTranscript("ENST2", "M" + "A" * 200, complete=True)
    shorter = CountingTranscript("ENST1", "M" + "A" * 100, complete=True)
    noncoding = CountingTranscript("ENST3", "M" + "A" * 300, biotype="nonsense_mediated_decay", complete=True)
    assert representative_transcript([shorter, noncoding, winner]) is winner
    assert checked == ["ENST2"]

    # Exhaustive equivalence against full lexicographic rank across mixed attributes
    candidates = [
        FakeTranscript("ENST4", "X" + "A" * 300, complete=True, biotype="protein_coding"),
        FakeTranscript("ENST3", "M" + "A" * 150, complete=False, biotype="protein_coding"),
        FakeTranscript("ENST2", "M" + "A" * 150, complete=True, biotype="nonsense_mediated_decay"),
        FakeTranscript("ENST1", "M" + "A" * 120, complete=True, biotype="protein_coding"),
        FakeTranscript("ENST0", "M" + "A" * 120, complete=True, biotype="protein_coding"),
    ]
    assert representative_transcript(candidates) is candidates[-1]


def test_reported_gene_sequences_use_standard_residues():
    """The three genes from #573, read from the installed Ensembl release."""
    sequences = sequences_from_gene_names(["IZUMO2", "C16orf90", "LLCFC1"])

    assert len(sequences) >= 3
    for name, sequence in sequences.items():
        assert set(sequence).issubset(AMINO_ACIDS), name
        assert sequence.startswith("M"), name


@pytest.mark.parametrize("species", ["dog", "mouse"])
def test_cta_and_non_cta_sources_work_for_dog_and_mouse(monkeypatch, species):
    """cta_sequences, cta_fragments, and non_cta_sequences resolve real dog/mouse OncoRef CTAs (#726)."""
    from types import SimpleNamespace
    import topiary.sources as sources

    real_ctas = sources.cta_gene_ids(species=species)
    assert len(real_ctas) > 0
    cta_gene_id = sorted(real_ctas)[0]
    normal_gene_id = "ENSDUMMY_NON_CTA_GENE"
    assert normal_gene_id not in real_ctas

    cta_tx = FakeTranscript("TX_CTA", "MAAAACCCC")
    cta_tx.name = "CTA-201"
    cta_gene = SimpleNamespace(id=cta_gene_id, name="REAL_CTA", transcripts=[cta_tx])

    class FakeGenome:
        def gene_by_id(self, gene_id):
            if gene_id == cta_gene_id:
                return cta_gene
            raise ValueError(gene_id)

        def protein_ids(self):
            return ["P_CTA", "P_NORMAL"]

        def gene_id_of_protein_id(self, protein_id):
            return {"P_CTA": cta_gene_id, "P_NORMAL": normal_gene_id}[protein_id]

        def protein_sequence(self, protein_id):
            return {"P_CTA": "MAAAACCCC", "P_NORMAL": "MGGGGTTTT"}[protein_id]

    seen_genomes = []

    def fake_ensembl_genome(release=None, sp="human"):
        seen_genomes.append((release, sp))
        return FakeGenome()

    monkeypatch.setattr(sources, "ensembl_genome", fake_ensembl_genome)

    seqs = sources.cta_sequences(release=115, species=species)
    assert seqs == {"REAL_CTA|TX_CTA": "MAAAACCCC"}

    frags = sources.cta_fragments(release=115, species=species, sample_name="S1")
    assert len(frags) == 1
    assert frags[0].gene_id == cta_gene_id
    assert frags[0].sequence == "MAAAACCCC"
    assert frags[0].sample_name == "S1"

    non_cta = sources.non_cta_sequences(release=115, species=species)
    assert non_cta == {"P_NORMAL": "MGGGGTTTT"}
    assert seen_genomes == [(115, species), (115, species), (115, species)]


def test_cta_sources_forward_oncoref_groups_and_filters_consistently(monkeypatch):
    """cta_sequences, cta_fragments, and non_cta_sequences reflect OncoRef groups and filters (#728)."""
    from types import SimpleNamespace
    import topiary.sources as sources

    dog_all_cta = sources.cta_gene_ids("CTA", species="dog")
    dog_germline_only = sources.cta_gene_ids("CTA-G", species="dog")
    assert dog_germline_only < dog_all_cta

    g_in = sorted(dog_germline_only)[0]
    g_out = sorted(dog_all_cta - dog_germline_only)[0]
    g_normal = "ENSCAFG_NORMAL"

    genes = {
        g_in: SimpleNamespace(
            id=g_in,
            name="GERMLINE_CTA",
            transcripts=[FakeTranscript("TX_G", "MAAAACCCC")],
        ),
        g_out: SimpleNamespace(
            id=g_out,
            name="OTHER_CTA",
            transcripts=[FakeTranscript("TX_O", "MDDDDFFFF")],
        ),
    }
    genes[g_in].transcripts[0].name = "G-201"
    genes[g_out].transcripts[0].name = "O-201"

    class FakeGenome:
        def gene_by_id(self, gene_id):
            if gene_id in genes:
                return genes[gene_id]
            raise ValueError(gene_id)

        def protein_ids(self):
            return ["P_G", "P_O", "P_NORMAL"]

        def gene_id_of_protein_id(self, protein_id):
            return {"P_G": g_in, "P_O": g_out, "P_NORMAL": g_normal}[protein_id]

        def protein_sequence(self, protein_id):
            return {"P_G": "MAAAACCCC", "P_O": "MDDDDFFFF", "P_NORMAL": "MGGGGTTTT"}[protein_id]

    monkeypatch.setattr(sources, "ensembl_genome", lambda release=None, species="human": FakeGenome())

    all_seqs = sources.cta_sequences(release=115, species="dog", group="CTA")
    g_seqs = sources.cta_sequences(release=115, species="dog", group="CTA-G")
    assert set(all_seqs) == {"GERMLINE_CTA|TX_G", "OTHER_CTA|TX_O"}
    assert set(g_seqs) == {"GERMLINE_CTA|TX_G"}

    all_frags = sources.cta_fragments(release=115, species="dog", group="CTA")
    g_frags = sources.cta_fragments(release=115, species="dog", group="CTA-G")
    assert {f.gene_id for f in all_frags} == {g_in, g_out}
    assert {f.gene_id for f in g_frags} == {g_in}

    # Narrowing the excluded CTA group keeps g_out in non_cta_sequences.
    non_cta_all = sources.non_cta_sequences(release=115, species="dog", group="CTA")
    non_cta_g = sources.non_cta_sequences(release=115, species="dog", group="CTA-G")
    assert set(non_cta_all) == {"P_NORMAL"}
    assert set(non_cta_g) == {"P_O", "P_NORMAL"}


def test_bulk_protein_sequences_matches_public_api_with_versions_and_multi_gene_rows():
    """Bulk CDS query path in ensembl_proteome / non_cta_sequences matches public pyensembl lookup."""
    import contextlib
    import sqlite3
    from types import SimpleNamespace
    import topiary.sources as sources

    with contextlib.closing(sqlite3.connect(":memory:")) as conn:
        conn.execute(
            "CREATE TABLE CDS (protein_id TEXT, protein_version TEXT, gene_id TEXT)"
        )
        conn.executemany(
            "INSERT INTO CDS VALUES (?, ?, ?)",
            [
                ("ENSP001", "2", "ENSG_KEEP"),
                ("ENSP002", "1", "ENSG_CTA"),
                # Ambiguous protein mapping to two genes must be skipped like gene_id_of_protein_id()
                ("ENSP_AMBIG", "1", "ENSG_A"),
                ("ENSP_AMBIG", "1", "ENSG_B"),
                # Unversioned FASTA fallback
                ("ENSP_UNVER", "", "ENSG_KEEP"),
                # Version missing in FASTA dict -> falls back to genome.protein_sequence()
                ("ENSP_FALLBACK", "9", "ENSG_KEEP"),
            ],
        )
        fasta_dict = {
            "ENSP001.2": "MAAAA",
            "ENSP002.1": "MCCCC",
            "ENSP_AMBIG.1": "MDDDD",
            "ENSP_UNVER": "MGGGG",
        }
        fallback_calls = []

        class SQLiteGenome:
            db = SimpleNamespace(
                connection=conn,
                column_exists=lambda table, col: table == "CDS" and col == "protein_version",
            )
            protein_sequences = SimpleNamespace(fasta_dictionary=fasta_dict)

            def protein_sequence(self, protein_id):
                fallback_calls.append(protein_id)
                return "MTTTT" if protein_id == "ENSP_FALLBACK" else None

        genome = SQLiteGenome()
        all_prots = sources._protein_sequences_from_genome(genome)
        assert all_prots == {
            "ENSP001": "MAAAA",
            "ENSP002": "MCCCC",
            "ENSP_AMBIG": "MDDDD",
            "ENSP_UNVER": "MGGGG",
            "ENSP_FALLBACK": "MTTTT",
        }
        non_cta = sources._protein_sequences_from_genome(genome, exclude_gene_ids={"ENSG_CTA"})
        assert non_cta == {
            "ENSP001": "MAAAA",
            "ENSP_UNVER": "MGGGG",
            "ENSP_FALLBACK": "MTTTT",
        }
        assert fallback_calls == ["ENSP_FALLBACK", "ENSP_FALLBACK"]
