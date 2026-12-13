"""Tests for topiary.self_proteome.SelfProteome — construction, nearest
lookup, scope filtering, and TopiaryPredictor integration."""

from unittest.mock import MagicMock

import pytest
from mhctools import RandomBindingPredictor

from topiary import SelfProteome, TopiaryPredictor


# ---------------------------------------------------------------------------
# Construction + basic metadata
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_from_peptides_indexes_by_length(self):
        ref = SelfProteome.from_peptides(
            {"geneA": "MASIINFEKLGGG"},   # length 13 → 5 × 9-mers
            peptide_lengths=[9],
        )
        assert ref.peptide_lengths == [9]
        assert ref.n_reference_peptides == 5

    def test_from_peptides_multiple_lengths(self):
        ref = SelfProteome.from_peptides(
            {"geneA": "MASIINFEKLGGG"},
            peptide_lengths=[8, 9, 10],
        )
        assert ref.peptide_lengths == [8, 9, 10]
        # 13aa → 6 × 8-mers + 5 × 9-mers + 4 × 10-mers
        assert ref.n_reference_peptides == 6 + 5 + 4

    def test_reference_version_embeds_species_scope(self):
        ref = SelfProteome.from_peptides(
            {"g": "SIINFEKLA"}, peptide_lengths=[9],
        )
        # Built from peptides, not Ensembl (#409).
        assert ref.reference_version.startswith("peptides-synthetic+include-all+sha256:")

    def test_from_peptides_short_sequence_skips_longer_lengths(self):
        # 5aa sequence — can't produce any 9-mers
        ref = SelfProteome.from_peptides(
            {"geneA": "SIINF"},
            peptide_lengths=[9],
        )
        assert ref.n_reference_peptides == 0


# ---------------------------------------------------------------------------
# FASTA loader
# ---------------------------------------------------------------------------


class TestFastaLoader:
    def test_from_fasta_parses_multi_record(self, tmp_path):
        path = tmp_path / "ref.fa"
        path.write_text(
            ">geneA\n"
            "MASIINFEKLGGG\n"
            ">geneB description line\n"
            "QPRSTVWYACDEFGH\n"
        )
        ref = SelfProteome.from_fasta(path, peptide_lengths=[9])
        # 5 × 9-mers from A + 7 × 9-mers from B = 12 distinct
        assert ref.n_reference_peptides == 12

    def test_from_fasta_rejects_named_scope_without_metadata(self, tmp_path):
        path = tmp_path / "ref.fa"
        path.write_text(">geneA\nSIINFEKLA\n")
        with pytest.raises(ValueError, match="FASTA"):
            SelfProteome.from_fasta(
                path, peptide_lengths=[9], include="non_cta",
            )

    def test_from_fasta_accepts_callable_scope(self, tmp_path):
        path = tmp_path / "ref.fa"
        path.write_text(
            ">geneA\nMASIINFEKLGGG\n>geneB\nQPRSTVWYACDEF\n",
        )
        # Keep only geneA
        ref = SelfProteome.from_fasta(
            path, peptide_lengths=[9], include=lambda g: g == "geneA",
        )
        # Only geneA 9-mers: 5 × 9
        assert ref.n_reference_peptides == 5


# ---------------------------------------------------------------------------
# Nearest lookup
# ---------------------------------------------------------------------------


class TestNearest:
    def test_exact_match_distance_zero(self):
        ref = SelfProteome.from_peptides(
            {"g": "MASIINFEKLGGG"}, peptide_lengths=[9],
        )
        out = ref.nearest(["SIINFEKLG"])
        row = out.iloc[0]
        assert row["self_nearest_peptide"] == "SIINFEKLG"
        assert row["self_nearest_edit_distance"] == 0

    def test_one_substitution_distance_one(self):
        ref = SelfProteome.from_peptides(
            {"g": "SIINFEKLA"}, peptide_lengths=[9],
        )
        out = ref.nearest(["XIINFEKLA"])
        assert out.iloc[0]["self_nearest_edit_distance"] == 1
        assert out.iloc[0]["self_nearest_peptide"] == "SIINFEKLA"

    def test_multiple_queries_preserve_order(self):
        ref = SelfProteome.from_peptides(
            {"g": "MASIINFEKLGGGQRSTV"}, peptide_lengths=[9],
        )
        queries = ["SIINFEKLG", "XXXXXXXXX", "ASIINFEKL"]
        out = ref.nearest(queries)
        assert list(out["peptide"]) == queries

    def test_length_mismatch_returns_null_row(self):
        # Reference has 9-mers; query is an 8-mer.
        ref = SelfProteome.from_peptides(
            {"g": "SIINFEKLA"}, peptide_lengths=[9],
        )
        out = ref.nearest(["ABCDEFGH"])
        row = out.iloc[0]
        assert row["peptide"] == "ABCDEFGH"
        assert row["self_nearest_peptide"] is None
        assert row["self_nearest_edit_distance"] is None

    def test_provenance_is_populated(self):
        ref = SelfProteome.from_peptides(
            {"MY_GENE": "SIINFEKLA"}, peptide_lengths=[9],
        )
        out = ref.nearest(["SIINFEKLA"])
        row = out.iloc[0]
        assert row["self_nearest_gene_id"] == "MY_GENE"
        assert row["self_nearest_transcript_id"] == "MY_GENE"
        assert row["self_nearest_reference_offset"] == 0

    def test_reference_version_stamped_on_every_row(self):
        ref = SelfProteome.from_peptides(
            {"g": "SIINFEKLA"}, peptide_lengths=[9],
        )
        out = ref.nearest(["SIINFEKLA", "XXXXXXXXX"])
        assert (out["self_nearest_reference_version"] == ref.reference_version).all()

    def test_mixed_lengths_in_one_call(self):
        ref = SelfProteome.from_peptides(
            {"g": "MASIINFEKLGGG"},
            peptide_lengths=[8, 9],
        )
        out = ref.nearest(["SIINFEKL", "SIINFEKLG"])
        assert out.iloc[0]["self_nearest_peptide_length"] == 8
        assert out.iloc[1]["self_nearest_peptide_length"] == 9


# ---------------------------------------------------------------------------
# Scope resolution for from_ensembl (error paths, no actual Ensembl)
# ---------------------------------------------------------------------------


class TestEnsemblScopeErrors:
    def test_non_human_non_cta_without_source_raises(self, monkeypatch):
        # Stub out pyensembl so we don't hit network / disk.
        fake_release = MagicMock()
        fake_release.protein_ids.return_value = []
        monkeypatch.setattr(
            "pyensembl.EnsemblRelease",
            lambda release=None, species=None: fake_release,
        )
        with pytest.raises(ValueError, match="no default registered"):
            SelfProteome.from_ensembl(
                species="mouse", release=102, include="non_cta",
            )

    def test_pirlygenes_requires_human(self, monkeypatch):
        fake_release = MagicMock()
        fake_release.protein_ids.return_value = []
        monkeypatch.setattr(
            "pyensembl.EnsemblRelease",
            lambda release=None, species=None: fake_release,
        )
        with pytest.raises(ValueError, match="human-only"):
            SelfProteome.from_ensembl(
                species="mouse", release=102, include="non_cta",
                cta_source="pirlygenes",
            )

    def test_protected_tissues_not_yet_implemented(self, monkeypatch):
        fake_release = MagicMock()
        fake_release.protein_ids.return_value = []
        monkeypatch.setattr(
            "pyensembl.EnsemblRelease",
            lambda release=None, species=None: fake_release,
        )
        # Protected tissues now implemented — non-human without
        # tissue_gene_ids should raise (human-only default data).
        with pytest.raises(ValueError, match="human-only"):
            SelfProteome.from_ensembl(
                species="mouse", release=102, include="protected_tissues",
            )

    def test_unknown_scope_string_rejects(self, monkeypatch):
        fake_release = MagicMock()
        fake_release.protein_ids.return_value = []
        monkeypatch.setattr(
            "pyensembl.EnsemblRelease",
            lambda release=None, species=None: fake_release,
        )
        with pytest.raises(ValueError, match="Unknown include"):
            SelfProteome.from_ensembl(
                species="human", release=115, include="bananas",
            )

    def test_custom_cta_source_as_set(self, monkeypatch):
        fake_release = MagicMock()
        fake_release.protein_ids.return_value = []
        monkeypatch.setattr(
            "pyensembl.EnsemblRelease",
            lambda release=None, species=None: fake_release,
        )
        # Non-human + explicit CTA set should succeed.
        ref = SelfProteome.from_ensembl(
            species="mouse", release=102, include="non_cta",
            cta_source={"ENSMUSG0001", "ENSMUSG0002"},
        )
        assert "non_cta" in ref.reference_version
        assert "sha256:" in ref.reference_version


class TestEnsemblHappyPath:
    """End-to-end construction via a fully mocked pyensembl genome,
    exercising the from_ensembl pipeline (protein iteration, gene
    filtering, indexing, nearest lookup)."""

    def _fake_genome(self):
        # Two genes: KEEP_GENE (stays after CTA filter) and CTA_GENE.
        # Each has one protein-coding transcript.
        proteins = {
            "PROT_KEEP": {
                "gene_id": "KEEP_GENE",
                "transcript_id": "ENST_KEEP",
                "sequence": "MASIINFEKLGGG",  # 5 × 9-mers
            },
            "PROT_CTA": {
                "gene_id": "CTA_GENE",
                "transcript_id": "ENST_CTA",
                "sequence": "QRSTVWYACDEFGH",  # different 9-mers
            },
        }
        fake = MagicMock()
        fake.protein_ids.return_value = list(proteins.keys())
        fake.gene_id_of_protein_id.side_effect = (
            lambda pid: proteins[pid]["gene_id"]
        )
        fake.transcript_id_of_protein_id.side_effect = (
            lambda pid: proteins[pid]["transcript_id"]
        )
        fake.protein_sequence.side_effect = (
            lambda pid: proteins[pid]["sequence"]
        )
        return fake

    def test_from_ensembl_indexes_proteins_and_filters_cta(
        self, monkeypatch,
    ):
        fake = self._fake_genome()
        monkeypatch.setattr(
            "pyensembl.EnsemblRelease",
            lambda release=None, species=None: fake,
        )
        ref = SelfProteome.from_ensembl(
            species="human",
            release=93,
            peptide_lengths=[9],
            include="non_cta",
            cta_source={"CTA_GENE"},  # filter out CTA_GENE
        )
        # Only KEEP_GENE's 9-mers (5 of them) should be indexed.
        assert ref.n_reference_peptides == 5
        prefix, digest = ref.reference_version.rsplit("+sha256:", 1)
        assert prefix == (
            "ensembl-human-93+include-non_cta+cta-sha256:"
            + __import__("hashlib").sha256(b"CTA_GENE").hexdigest()[:12]
        )
        assert digest == ref.content_digest and len(digest) == 12

    def test_from_ensembl_nearest_returns_real_provenance(
        self, monkeypatch,
    ):
        fake = self._fake_genome()
        monkeypatch.setattr(
            "pyensembl.EnsemblRelease",
            lambda release=None, species=None: fake,
        )
        ref = SelfProteome.from_ensembl(
            species="human",
            release=93,
            peptide_lengths=[9],
            include="all",
        )
        # SIINFEKLG lives in KEEP_GENE at offset 2
        out = ref.nearest(["SIINFEKLG"])
        row = out.iloc[0]
        assert row["self_nearest_peptide"] == "SIINFEKLG"
        assert row["self_nearest_edit_distance"] == 0
        assert row["self_nearest_gene_id"] == "KEEP_GENE"
        assert row["self_nearest_transcript_id"] == "ENST_KEEP"
        assert row["self_nearest_reference_offset"] == 2


class TestTieBreaking:
    """Pin the documented (and deterministic) tie-breaking rule:
    when multiple reference peptides match at the same minimum
    distance, the first in internal array order wins."""

    def test_tie_at_distance_zero_first_reference_wins(self):
        # Two genes with the same 9-mer — tie at distance 0.
        # from_peptides builds the reference in insertion order, so
        # geneA (declared first) should win.
        ref = SelfProteome.from_peptides(
            {"geneA": "SIINFEKLA", "geneB": "SIINFEKLA"},
            peptide_lengths=[9],
        )
        out = ref.nearest(["SIINFEKLA"])
        row = out.iloc[0]
        assert row["self_nearest_edit_distance"] == 0
        assert row["self_nearest_gene_id"] == "geneA"


# ---------------------------------------------------------------------------
# Integration with TopiaryPredictor
# ---------------------------------------------------------------------------


class TestTopiaryPredictorIntegration:
    def test_self_nearest_columns_appear_on_predict_output(self):
        ref = SelfProteome.from_peptides(
            {"g": "MASIINFEKLGGG"}, peptide_lengths=[9],
        )
        predictor = TopiaryPredictor(
            models=RandomBindingPredictor(
                alleles=["HLA-A*02:01"], default_peptide_lengths=[9],
            ),
            self_proteome=ref,
        )
        df = predictor.predict_from_named_sequences(
            {"prot": "MASIINFEKLGGG"},
        )
        assert "self_nearest_peptide" in df.columns
        assert "self_nearest_edit_distance" in df.columns
        assert "self_nearest_reference_version" in df.columns
        # Every predicted peptide is in the reference → all distances 0.
        assert (df["self_nearest_edit_distance"] == 0).all()

    def test_no_self_proteome_no_columns(self):
        predictor = TopiaryPredictor(
            models=RandomBindingPredictor(
                alleles=["HLA-A*02:01"], default_peptide_lengths=[9],
            ),
        )
        df = predictor.predict_from_named_sequences(
            {"prot": "MASIINFEKLGGG"},
        )
        assert "self_nearest_peptide" not in df.columns

    def test_self_nearest_on_fragment_path(self):
        """Verify self_nearest_* columns appear on predict_from_fragments
        output (the fragment path goes through _finalize_rows →
        _apply_filter → _maybe_attach_self_nearest)."""
        from topiary import ProteinFragment

        ref = SelfProteome.from_peptides(
            {"g": "MASIINFEKLGGG"}, peptide_lengths=[9],
        )
        predictor = TopiaryPredictor(
            models=RandomBindingPredictor(
                alleles=["HLA-A*02:01"], default_peptide_lengths=[9],
            ),
            self_proteome=ref,
        )
        fragments = [
            ProteinFragment(
                fragment_id="test_frag",
                sequence="MASIINFEKLGGG",
            ),
        ]
        df = predictor.predict_from_fragments(fragments)
        assert "self_nearest_peptide" in df.columns
        assert "self_nearest_edit_distance" in df.columns
        assert (df["self_nearest_edit_distance"] == 0).all()


# ---------------------------------------------------------------------------
# include="protected_tissues"
# ---------------------------------------------------------------------------


class TestProtectedTissuesScope:
    """Test include="protected_tissues" — human via pirlygenes defaults
    and non-human via explicit tissue_gene_ids."""

    def test_non_human_without_tissue_gene_ids_raises(self, monkeypatch):
        fake = MagicMock()
        fake.protein_ids.return_value = []
        monkeypatch.setattr(
            "pyensembl.EnsemblRelease",
            lambda release=None, species=None: fake,
        )
        with pytest.raises(ValueError, match="human-only"):
            SelfProteome.from_ensembl(
                species="mouse", release=102, include="protected_tissues",
            )

    def test_non_human_with_explicit_gene_ids_works(self, monkeypatch):
        """Non-human users pass tissue_gene_ids= to supply their own
        gene set (e.g. from Tabula Muris) — bypasses pirlygenes."""
        fake = MagicMock()
        fake.protein_ids.return_value = ["PROT_A", "PROT_B"]
        fake.gene_id_of_protein_id.side_effect = {
            "PROT_A": "GENE_KEEP",
            "PROT_B": "GENE_DROP",
        }.get
        fake.transcript_id_of_protein_id.side_effect = {
            "PROT_A": "TX_KEEP",
            "PROT_B": "TX_DROP",
        }.get
        fake.protein_sequence.side_effect = {
            "PROT_A": "MASIINFEKLGGG",
            "PROT_B": "QRSTVWYACDEFGH",
        }.get
        monkeypatch.setattr(
            "pyensembl.EnsemblRelease",
            lambda release=None, species=None: fake,
        )
        ref = SelfProteome.from_ensembl(
            species="mouse",
            release=102,
            peptide_lengths=[9],
            include="protected_tissues",
            tissue_gene_ids={"GENE_KEEP"},
        )
        # Only GENE_KEEP's proteins should survive the filter.
        assert ref.n_reference_peptides == 5  # 5 × 9-mers from "MASIINFEKLGGG"
        assert "protected_tissues" in ref.reference_version
        assert "sha256:" in ref.reference_version

    def test_human_default_tissues(self, monkeypatch):
        """Human include='protected_tissues' with default tissues uses
        pirlygenes' tissue_expressed_gene_ids.  Mock it to avoid
        pirlygenes data load in CI."""
        keep_genes = {"GENE_A", "GENE_B"}
        monkeypatch.setattr(
            "topiary.sources.tissue_expressed_gene_ids",
            lambda tissues, min_ntpm=1.0: keep_genes,
        )
        fake = MagicMock()
        fake.protein_ids.return_value = ["P1", "P2"]
        fake.gene_id_of_protein_id.side_effect = {
            "P1": "GENE_A",
            "P2": "GENE_C",
        }.get
        fake.transcript_id_of_protein_id.side_effect = {
            "P1": "TX_A",
            "P2": "TX_C",
        }.get
        fake.protein_sequence.side_effect = {
            "P1": "MASIINFEKLGGG",
            "P2": "QRSTVWYACDEFGH",
        }.get
        monkeypatch.setattr("pyensembl.ensembl_grch38", fake)
        ref = SelfProteome.from_ensembl(
            species="human",
            include="protected_tissues",
            peptide_lengths=[9],
        )
        # Only GENE_A's proteins (GENE_C filtered out)
        assert ref.n_reference_peptides == 5
        assert "protected_tissues" in ref.reference_version
        assert "heart_muscle" in ref.reference_version

    def test_human_custom_tissues(self, monkeypatch):
        """Human with explicit tissues= list (not the default)."""
        monkeypatch.setattr(
            "topiary.sources.tissue_expressed_gene_ids",
            lambda tissues, min_ntpm=1.0: {"GENE_X"},
        )
        fake = MagicMock()
        fake.protein_ids.return_value = ["PX"]
        fake.gene_id_of_protein_id.side_effect = lambda pid: "GENE_X"
        fake.transcript_id_of_protein_id.side_effect = lambda pid: "TX_X"
        fake.protein_sequence.side_effect = lambda pid: "SIINFEKLA"
        monkeypatch.setattr("pyensembl.ensembl_grch38", fake)
        ref = SelfProteome.from_ensembl(
            species="human",
            include="protected_tissues",
            tissues=["lung", "brain"],
            peptide_lengths=[9],
        )
        assert ref.n_reference_peptides == 1
        assert "lung" in ref.reference_version
        assert "brain" in ref.reference_version


# ---------------------------------------------------------------------------
# BLOSUM62 distance metric
# ---------------------------------------------------------------------------


class TestBlosum62:
    def test_blosum62_exact_match_zero(self):
        ref = SelfProteome.from_peptides(
            {"g": "SIINFEKLA"}, peptide_lengths=[9],
        )
        out = ref.nearest(["SIINFEKLA"])
        assert out.iloc[0]["self_nearest_blosum_distance"] == 0
        assert out.iloc[0]["self_nearest_edit_distance"] == 0

    def test_blosum62_conservative_sub_low_distance(self):
        """I→L is a conservative substitution (BLOSUM62 score +2).
        Should produce a lower BLOSUM distance than I→W (score -3)."""
        ref = SelfProteome.from_peptides(
            {"g": "SIINFEKLA"}, peptide_lengths=[9],
        )
        out_conservative = ref.nearest(["SLINFEKLA"])  # I→L at pos 1
        out_radical = ref.nearest(["SWINFEKLA"])  # I→W at pos 1
        cons_dist = out_conservative.iloc[0]["self_nearest_blosum_distance"]
        rad_dist = out_radical.iloc[0]["self_nearest_blosum_distance"]
        assert cons_dist < rad_dist
        # Both are edit_distance=1 (one substitution)
        assert out_conservative.iloc[0]["self_nearest_edit_distance"] == 1
        assert out_radical.iloc[0]["self_nearest_edit_distance"] == 1

    def test_blosum62_picks_conservative_over_radical(self):
        """When two reference peptides are both edit-distance-1 from
        the query, BLOSUM62 as the metric prefers the conservative
        substitution over the radical one."""
        ref = SelfProteome.from_peptides(
            {"cons": "SLINFEKLA", "rad": "SWINFEKLA"},
            peptide_lengths=[9],
        )
        out = ref.nearest(["SIINFEKLA"])
        # BLOSUM62(I,L)=2 is better than BLOSUM62(I,W)=-3
        assert out.iloc[0]["self_nearest_peptide"] == "SLINFEKLA"

    @pytest.mark.parametrize(
        ("ambiguous", "canonical", "expected"),
        [
            ("B", "D", 2),
            ("B", "N", 2),
            ("J", "I", 1),
            ("J", "L", 1),
            ("Z", "E", 1),
            ("Z", "Q", 1),
            ("O", "A", 15),
            ("U", "A", 15),
            ("X", "A", 15),
            ("*", "A", 15),
            ("?", "A", 15),
        ],
    )
    def test_noncanonical_distances_are_symmetric(
        self,
        ambiguous,
        canonical,
        expected,
    ):
        forward_reference = SelfProteome.from_peptides(
            {"g": canonical},
            peptide_lengths=[1],
        )
        reverse_reference = SelfProteome.from_peptides(
            {"g": ambiguous},
            peptide_lengths=[1],
        )

        forward = forward_reference.nearest(
            [ambiguous],
            include_indels=False,
        )
        reverse = reverse_reference.nearest(
            [canonical],
            include_indels=False,
        )

        assert forward.iloc[0]["self_nearest_blosum_distance"] == expected
        assert reverse.iloc[0]["self_nearest_blosum_distance"] == expected

    def test_published_ambiguity_prefers_compatible_residue(self):
        ref = SelfProteome.from_peptides(
            {"compatible": "D", "radical": "W"},
            peptide_lengths=[1],
        )

        out = ref.nearest(["B"], include_indels=False)

        assert out.iloc[0]["self_nearest_peptide"] == "D"
        assert out.iloc[0]["self_nearest_blosum_distance"] == 2

    @pytest.mark.parametrize("unknown", list("OUX*") + ["?"])
    def test_unknown_never_creates_a_zero_distance(self, unknown):
        ref = SelfProteome.from_peptides(
            {"same_symbol": unknown, "canonical": "A"},
            peptide_lengths=[1],
        )

        out = ref.nearest([unknown], include_indels=False)

        assert out.iloc[0]["self_nearest_blosum_distance"] == 15

    def test_hamming_distinguishes_named_noncanonical_residues(self):
        ref = SelfProteome.from_peptides({"g": "O"}, peptide_lengths=[1])

        out = ref.nearest(["U"], metric="hamming", include_indels=False)

        assert out.iloc[0]["self_nearest_edit_distance"] == 1

    def test_hamming_metric_opt_in(self):
        ref = SelfProteome.from_peptides(
            {"g": "SIINFEKLA"}, peptide_lengths=[9],
        )
        out = ref.nearest(["SWINFEKLA"], metric="hamming")
        assert out.iloc[0]["self_nearest_edit_distance"] == 1
        assert "self_nearest_blosum_distance" not in out.columns

    def test_invalid_metric_raises(self):
        ref = SelfProteome.from_peptides(
            {"g": "SIINFEKLA"}, peptide_lengths=[9],
        )
        with pytest.raises(ValueError, match="metric"):
            ref.nearest(["SIINFEKLA"], metric="invalid")


# ---------------------------------------------------------------------------
# 1aa indel candidate matching
# ---------------------------------------------------------------------------


class TestIndels:
    def test_deletion_match_beats_distant_substitution(self):
        """A 1-deletion neighbor at edit_distance=1 should beat a
        same-length match at edit_distance≥2."""
        ref = SelfProteome.from_peptides(
            {"g": "MASIINFEKLGGG"},
            peptide_lengths=[8, 9],
        )
        # XMASIINFE: 9-mer, 2+ subs from any 9-mer ref, but
        # deletion at pos 0 → MASIINFE (8-mer) is in the reference.
        out = ref.nearest(["XMASIINFE"])
        row = out.iloc[0]
        assert row["self_nearest_edit_distance"] == 1
        assert row["self_nearest_edit_type"] == "deletion"
        assert row["self_nearest_peptide_length"] == 8

    def test_insertion_match_found(self):
        """A 1-insertion neighbor at L+1 should be found."""
        # A reference holding only 10-mers, so the 9-mer query has no
        # same-length match and only the indel path can answer. Its
        # 10-mers are MASIINFEKL, ASIINFEKLG, SIINFEKLGG and IINFEKLGGG;
        # inserting A before SIINFEKLG gives ASIINFEKLG.
        ref = SelfProteome.from_peptides(
            {"g": "MASIINFEKLGGG"},
            peptide_lengths=[10],
        )
        row = ref.nearest(["SIINFEKLG"]).iloc[0]
        assert row["self_nearest_edit_distance"] == 1
        assert row["self_nearest_edit_type"] == "insertion"
        assert row["self_nearest_peptide_length"] == 10

    def test_exact_match_beats_indel(self):
        """When an exact same-length match exists (edit_distance=0),
        indels at edit_distance=1 shouldn't replace it."""
        ref = SelfProteome.from_peptides(
            {"g": "MASIINFEKLGGG"},
            peptide_lengths=[8, 9],
        )
        out = ref.nearest(["SIINFEKLG"])
        row = out.iloc[0]
        assert row["self_nearest_edit_distance"] == 0
        assert row.get("self_nearest_edit_type") is None or \
            row.get("self_nearest_edit_type") != "deletion"

    def test_include_indels_false_disables(self):
        """include_indels=False skips the indel check entirely."""
        ref = SelfProteome.from_peptides(
            {"g": "MASIINFEKLGGG"},
            peptide_lengths=[8, 9],
        )
        out = ref.nearest(["XMASIINFE"], include_indels=False)
        row = out.iloc[0]
        # Without indels, the best same-length match is ≥2 subs away.
        assert row["self_nearest_edit_distance"] >= 2

    def test_indel_beats_distant_blosum_match(self):
        """An indel at edit_distance=1 should beat a same-length match
        at edit_distance≥2 even when BLOSUM62 is the distance metric."""
        # Reference has BOTH 8-mers and 9-mers.
        ref = SelfProteome.from_peptides(
            {"g": "MASIINFEKLGGG"},
            peptide_lengths=[8, 9],
        )
        # XMASIINFE: 9-mer, ≥2 subs from any 9-mer in the reference.
        # deletion at pos 0 → MASIINFE (8-mer) IS in the reference.
        out = ref.nearest(["XMASIINFE"], metric="blosum62")
        row = out.iloc[0]
        # Indel should win — edit_distance=1 beats any ≥2-sub match.
        assert row["self_nearest_edit_distance"] == 1
        assert row["self_nearest_edit_type"] == "deletion"
        # BLOSUM distance is None for indel matches (different lengths
        # can't be scored positionally).
        assert row["self_nearest_blosum_distance"] is None


class TestReferenceVersionIdentity:
    """reference_version identifies the proteome it stamps (#409).

    Two proteomes may share a string only when they hold the same
    sequences under the same identifiers; the same proteome must get the
    same string however it was asked for.
    """

    def test_different_content_gets_different_versions(self, tmp_path):
        a = SelfProteome.from_peptides({"p1": "SIINFEKLSIINFEKL"})
        b = SelfProteome.from_peptides({"p1": "AAAAAAAAWWWWWWWW"})
        assert a.reference_version != b.reference_version

        first, second = tmp_path / "a.fa", tmp_path / "b.fa"
        first.write_text(">protA\nSIINFEKLSIINFEKL\n")
        second.write_text(">protA\nAAAAAAAAWWWWWWWW\n")
        assert (SelfProteome.from_fasta(first).reference_version
                != SelfProteome.from_fasta(second).reference_version)

    def test_rebuilding_the_same_content_reproduces_the_version(self, tmp_path):
        peptides = {"p1": "SIINFEKLSIINFEKL", "p2": "GILGFVFTLGILGFVFTL"}
        assert (SelfProteome.from_peptides(peptides).reference_version
                == SelfProteome.from_peptides(dict(peptides)).reference_version)
        path = tmp_path / "ref.fa"
        path.write_text(">protA\nSIINFEKLSIINFEKL\n")
        assert (SelfProteome.from_fasta(path).reference_version
                == SelfProteome.from_fasta(path).reference_version)

    def test_sources_other_than_ensembl_say_where_they_came_from(self, tmp_path):
        path = tmp_path / "ref.fa"
        path.write_text(">protA\nSIINFEKLSIINFEKL\n")
        fasta = SelfProteome.from_fasta(path).reference_version
        peptides = SelfProteome.from_peptides({"p1": "SIINFEKL"}).reference_version
        assert fasta.startswith("fasta-fasta+include-all+sha256:")
        assert peptides.startswith("peptides-synthetic+include-all+sha256:")

    def test_default_and_explicit_cta_source_agree(self, monkeypatch):
        fake = TestEnsemblHappyPath()._fake_genome()
        monkeypatch.setattr(
            "pyensembl.EnsemblRelease",
            lambda release=None, species=None: fake,
        )
        monkeypatch.setattr(
            "topiary.sources.cta_gene_ids",
            lambda source=None, tier="default", species="human": {"CTA_GENE"},
        )
        # pirlygenes is optional and absent from CI's core jobs; pin the
        # version the label reads so this checks labelling, not installs.
        monkeypatch.setattr(
            "topiary.self_proteome.package_version", lambda name: "9.9.9",
        )
        versions = {
            cta_source: SelfProteome.from_ensembl(
                species="human", release=93, peptide_lengths=[9],
                include="non_cta", cta_source=cta_source,
            ).reference_version
            for cta_source in (None, "pirlygenes")
        }
        # The same proteome, asked for two ways, and both name the oncoref
        # release whose CTA list was removed -- not the shim that re-exports
        # it, which could move without the gene set moving (#124).
        assert versions[None] == versions["pirlygenes"]
        assert "+cta-oncoref-9.9.9+" in versions["pirlygenes"]

    def test_an_unrequested_release_records_the_one_selected(self, monkeypatch):
        """Human ``release=None`` builds from pyensembl's current genome (#581).

        It used to pass None straight to ``EnsemblRelease``, which refuses
        it, so the documented zero-configuration human call raised
        "Invalid Ensembl release: None".
        """
        fake = TestEnsemblHappyPath()._fake_genome()
        fake.release = 115
        monkeypatch.setattr("pyensembl.ensembl_grch38", fake)
        ref = SelfProteome.from_ensembl(
            species="human", peptide_lengths=[9], include="all",
        )
        assert ref.reference_version.startswith("ensembl-human-115+include-all+")

    def test_a_species_without_a_default_release_says_so(self, monkeypatch):
        """Non-human ``release=None`` names the missing argument (#581).

        Both doors onto Ensembl refuse it the same way, and take the same
        default when it is available, because ``from_ensembl`` and the
        ``topiary.sources`` readers resolve releases through one function.
        """
        from topiary.sources import ensembl_genome

        for call in (
            lambda: SelfProteome.from_ensembl(species="mouse", include="all"),
            lambda: ensembl_genome(None, "mouse"),
        ):
            with pytest.raises(ValueError, match="Must specify release"):
                call()

        fake = TestEnsemblHappyPath()._fake_genome()
        fake.release = 115
        monkeypatch.setattr("pyensembl.ensembl_grch38", fake)
        built = SelfProteome.from_ensembl(
            species="human", peptide_lengths=[9], include="all",
        )
        assert ensembl_genome(None, "human") is fake
        assert built.reference_version.startswith("ensembl-human-115+")

    def test_a_callable_filter_labels_the_same_on_every_run(self, tmp_path):
        path = tmp_path / "ref.fa"
        path.write_text(">keep\nSIINFEKLSIINFEKL\n>drop\nAAAAAAAAWWWWWWWW\n")

        def make_filter(kept):
            def keep_named(source_id):
                return source_id == kept
            return keep_named

        # Fresh function objects, as a rerun would create: their repr
        # differs by address, but they select the same records.
        first = SelfProteome.from_fasta(path, include=make_filter("keep"))
        again = SelfProteome.from_fasta(path, include=make_filter("keep"))
        other = SelfProteome.from_fasta(path, include=make_filter("drop"))
        assert first.reference_version == again.reference_version
        assert "include-callable-" in first.reference_version
        # Same label, different records: the digest tells them apart.
        assert other.reference_version != first.reference_version


class TestCtaSourcesAndTiers:
    """oncoref.cta_selection is the single CTA authority; aliases resolve to it (#124, #649).

    The sources are a conformance pair: a divergence between them would mean
    one install path silently removed different genes from self.
    """

    @staticmethod
    def _disposition_gene_ids(dispositions):
        import json

        out = set()
        for members in dispositions["gene_ids"]:
            if isinstance(members, str):
                members = json.loads(members)
            for gene_id in members:
                out.add(str(gene_id))
        return out

    @pytest.mark.pirlygenes
    @pytest.mark.parametrize("cta_source", [None, "pirlygenes", "tsarina", "oncoref"])
    def test_every_spelling_selects_the_same_genes(self, cta_source):
        from topiary.self_proteome import _resolve_cta_gene_ids

        canonical = _resolve_cta_gene_ids("human", "oncoref")
        assert _resolve_cta_gene_ids("human", cta_source) == canonical
        # The canonical set is oncoref's current screened direct CTA set
        # (category == "CTA" and shared_sequence == "allow"), matching Vaxrank.
        import oncoref.antigens
        from topiary.sources import _extract_gene_ids, _shared_sequence_roles

        dispositions = oncoref.antigens.table("all", species="human")
        roles = _shared_sequence_roles(dispositions)
        expected = _extract_gene_ids(
            dispositions[
                (dispositions["category"] == "CTA") & (roles == "allow")
            ]["member_gene_ids"]
        )
        unsafe = _extract_gene_ids(
            dispositions[dispositions["category"] == "Unsafe"]["member_gene_ids"]
        )
        assert canonical == expected
        assert "ENSG00000185686" in canonical  # PRAME
        assert "ENSG00000187545" in canonical  # PRAMEF10
        assert canonical.isdisjoint(unsafe)

    @pytest.mark.pirlygenes
    def test_tsarina_no_longer_raises_not_implemented(self):
        """It raised NotImplementedError for a set identical to the default."""
        from topiary.self_proteome import _resolve_cta_gene_ids

        assert len(_resolve_cta_gene_ids("human", "tsarina")) > 0

    @pytest.mark.pirlygenes
    @pytest.mark.parametrize("tier", [
        "default", "filtered", "unfiltered",
        "testis_restricted", "placental_restricted", "legacy",
    ])
    def test_each_tier_is_a_distinct_membership(self, tier):
        from topiary.self_proteome import _resolve_cta_gene_ids

        selected = _resolve_cta_gene_ids("human", "oncoref", tier)
        assert selected == _resolve_cta_gene_ids("human", "pirlygenes", tier)
        assert selected == _resolve_cta_gene_ids("human", "tsarina", tier)
        assert len(selected) > 0
        if tier != "default":
            assert selected != _resolve_cta_gene_ids("human", "oncoref")

    @pytest.mark.pirlygenes
    def test_the_tiers_nest_the_way_their_names_claim(self):
        """A wider tier cannot drop a gene a narrower one counted."""
        import oncoref.antigen_sets
        import oncoref.antigens
        from topiary.self_proteome import _resolve_cta_gene_ids
        from topiary.sources import _extract_gene_ids

        def tier(name):
            return _resolve_cta_gene_ids("human", "oncoref", name)

        dispositions = oncoref.antigens.table("all", species="human")
        unsafe = _extract_gene_ids(
            dispositions[dispositions["category"] == "Unsafe"]["member_gene_ids"]
        )
        all_screened = _extract_gene_ids(dispositions["member_gene_ids"])

        assert tier("default") < tier("filtered") < tier("unfiltered")
        assert tier("testis_restricted") <= tier("unfiltered")
        assert tier("placental_restricted") <= tier("unfiltered")
        assert tier("default").isdisjoint(unsafe)
        assert tier("filtered").isdisjoint(unsafe)
        # Unfiltered must not dump the entire ~20k screened proteome (#649).
        assert len(tier("unfiltered")) < len(all_screened) / 2
        # Legacy tier stays available as an explicit opt-in.
        assert tier("legacy") == set(oncoref.antigen_sets.gene_ids("CTA"))

    @pytest.mark.parametrize("tier", ["excluded", "never_expressed", "bananas"])
    def test_a_tier_that_is_not_a_cta_definition_is_refused(self, tier):
        """oncoref's complements would remove the wrong genes from self."""
        from topiary.self_proteome import _resolve_cta_gene_ids

        with pytest.raises(ValueError, match="Unsupported CTA tier"):
            _resolve_cta_gene_ids("human", "oncoref", tier)

    @pytest.mark.parametrize("cta_source", ["oncoref", "tsarina", "pirlygenes"])
    def test_named_sources_stay_human_only(self, cta_source):
        from topiary.self_proteome import _resolve_cta_gene_ids

        with pytest.raises(ValueError, match="human-only"):
            _resolve_cta_gene_ids("mouse", cta_source)


class TestCtaLabel:
    """The label names the version that decides the set, not the shim (#124)."""

    @pytest.mark.parametrize("cta_source", [None, "pirlygenes", "tsarina", "oncoref"])
    def test_one_proteome_gets_one_label(self, monkeypatch, cta_source):
        from topiary import self_proteome

        monkeypatch.setattr(
            self_proteome, "package_version",
            lambda name: {"oncoref": "1.8.194"}[name],
        )
        assert self_proteome._cta_label("human", cta_source, set()) == (
            "non_cta+cta-oncoref-1.8.194"
        )

    def test_the_tier_appears_only_when_it_is_not_the_default(self, monkeypatch):
        from topiary import self_proteome

        monkeypatch.setattr(self_proteome, "package_version", lambda name: "1.8.194")
        label = self_proteome._cta_label
        assert label("human", "oncoref", set(), "default") == "non_cta+cta-oncoref-1.8.194"
        assert label("human", "oncoref", set(), "filtered") == (
            "non_cta+cta-oncoref-1.8.194+tier-filtered"
        )

    def test_a_shim_without_oncoref_metadata_names_what_was_asked_for(self, monkeypatch):
        from importlib.metadata import PackageNotFoundError

        from topiary import self_proteome

        def missing(name):
            raise PackageNotFoundError(name)

        monkeypatch.setattr(self_proteome, "package_version", missing)
        # No version is claimed for a table whose provenance cannot be read.
        assert self_proteome._cta_label("human", "pirlygenes", set()) == (
            "non_cta+cta-pirlygenes"
        )

    def test_a_supplied_set_still_hashes_its_genes(self, monkeypatch):
        from topiary import self_proteome

        monkeypatch.setattr(self_proteome, "package_version", lambda name: "1.8.194")
        first = self_proteome._cta_label("human", {"ENSG1"}, {"ENSG1"})
        second = self_proteome._cta_label("human", {"ENSG2"}, {"ENSG2"})
        assert first.startswith("non_cta+cta-sha256:") and first != second


def _write_verified_oncoref_bundle(directory, records, *, reference_id="ensembl-human-115"):
    """Write a minimal, verified oncoref.sequence_bundle directory and return its bundle_id."""
    import gzip
    import json
    import re
    from oncoref import sequence_bundle as sb

    encoded_records = []
    occ_count = 0
    for rec in records:
        seq = rec["sequence"]
        segments = [
            {
                "start": m.start(),
                "end": m.end(),
                "sequence": m.group(0),
                "sha256": sb.digest(m.group(0).encode()),
            }
            for m in re.finditer(r"[ACDEFGHIKLMNPQRSTVWY]+", seq)
        ]
        occs = rec["occurrences"]
        occ_count += len(occs)
        rec_role = max((o["shared_sequence"] for o in occs), key=sb.ROLE_ORDER.get)
        encoded_records.append(
            {
                "record_id": rec["record_id"],
                "reference_id": reference_id,
                "sequence": seq,
                "sequence_sha256": sb.digest(seq.encode()),
                "shared_sequence": rec_role,
                "valid_segments": segments,
                "occurrences": occs,
            }
        )

    payload_bytes = {
        "records.jsonl.gz": gzip.compress(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in encoded_records).encode()
        ),
        "coverage.json": json.dumps(
            {"reference_id": reference_id, "missing_translations": []}, sort_keys=True
        ).encode(),
        "decisions.csv.gz": gzip.compress(b"entity_id,shared_sequence\n"),
        "orfdata-proteome.json.gz": gzip.compress(b"{}"),
    }
    directory.mkdir(parents=True, exist_ok=True)
    payloads_manifest = {}
    for name, raw in payload_bytes.items():
        (directory / name).write_bytes(raw)
        payloads_manifest[name] = {"bytes": len(raw), "sha256": sb.digest(raw)}

    manifest = {
        "schema": sb.SCHEMA,
        "schema_version": 1,
        "reference": {"reference_id": reference_id, "taxon_id": 9606, "species": "human"},
        "selection_policy_id": "test-selection-v1",
        "role_policy_id": sb.ROLE_POLICY_ID,
        "record_count": len(encoded_records),
        "occurrence_count": occ_count,
        "package_dependencies": {},
        "payloads": payloads_manifest,
    }
    manifest["bundle_id"] = sb.content_id(manifest)
    (directory / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    return manifest["bundle_id"]


class TestOncorefSequenceBundle:
    """SelfProteome.from_oncoref_bundle consumes verified oncoref bundles directly (#124)."""

    @staticmethod
    def _sample_records():
        return [
            {
                "record_id": "REC_SHARED",
                # Interrupted by X at index 4 so valid segments are [0:4] ("AAAA")
                # and [5:13] ("SIINFEKL"); must never bridge across X and must keep
                # offset=5 for SIINFEKL.
                "sequence": "AAAAXSIINFEKL",
                "occurrences": [
                    {
                        "occurrence_id": "occ-cta",
                        "gene_id": "ENSG_CTA",
                        "transcript_id": "ENST_CTA.1",
                        "shared_sequence": "allow",
                    },
                    {
                        "occurrence_id": "occ-unsafe",
                        "gene_id": "ENSG_UNSAFE",
                        "transcript_id": "ENST_UNSAFE.2",
                        "shared_sequence": "exclude",
                    },
                ],
            },
            {
                "record_id": "REC_REVIEW",
                "sequence": "GILGFVFT",
                "occurrences": [
                    {
                        "occurrence_id": "occ-review",
                        "gene_id": "ENSG_REVIEW",
                        "transcript_id": "ENST_REVIEW.3",
                        "shared_sequence": "review",
                    }
                ],
            },
            {
                "record_id": "REC_ALLOW_ONLY",
                "sequence": "ELAGIGIL",
                "occurrences": [
                    {
                        "occurrence_id": "occ-allow-only",
                        "gene_id": "ENSG_ALLOW_ONLY",
                        "transcript_id": "ENST_ALLOW_ONLY.1",
                        "shared_sequence": "allow",
                    }
                ],
            },
        ]

    def test_from_oncoref_bundle_path_loads_segments_offsets_and_roles(self, tmp_path):
        bundle_dir = tmp_path / "bundle"
        bundle_id = _write_verified_oncoref_bundle(bundle_dir, self._sample_records())

        ref = SelfProteome.from_oncoref_bundle(
            bundle_dir,
            peptide_lengths=[8],
            expected_id=bundle_id,
            require_current=False,
        )

        assert ref.source == "oncoref_bundle"
        assert ref.species == "human"
        assert ref.release == "ensembl-human-115"
        assert ref.bundle_metadata is not None
        assert ref.bundle_metadata["bundle_id"] == bundle_id
        assert ref.bundle_metadata["selection_policy_id"] == "test-selection-v1"
        assert ref.reference_version.startswith("oncoref_bundle-human-ensembl-human-115+include-all+bundle-")

        # Interruption X is never bridged: no 8-mer containing X or bridging across X.
        assert "SIINFEKL" in ref._provenance
        assert "AAAAXSIIN" not in ref._provenance
        assert "AAAASIIN" not in ref._provenance
        # Original zero-based offset after X (index 5) is preserved, version suffix stripped.
        assert ref._provenance["SIINFEKL"] == [
            ("ENSG_CTA", "ENST_CTA", 5),
            ("ENSG_UNSAFE", "ENST_UNSAFE", 5),
        ]
        assert ref._origin_roles == {
            ("ENSG_CTA", "ENST_CTA"): ("allow", "exclude"),
            ("ENSG_UNSAFE", "ENST_UNSAFE"): ("exclude", "exclude"),
            ("ENSG_REVIEW", "ENST_REVIEW"): ("review", "review"),
            ("ENSG_ALLOW_ONLY", "ENST_ALLOW_ONLY"): ("allow", "allow"),
        }

    def test_from_oncoref_bundle_include_scopes_filter_origins_without_dropping_unsafe_peptides(self, tmp_path):
        import oncoref.sequence_bundle as sb

        bundle_dir = tmp_path / "bundle"
        bundle_id = _write_verified_oncoref_bundle(bundle_dir, self._sample_records())
        loaded = sb.load(bundle_dir, expected_id=bundle_id, require_current=False)

        ref_excl_rev = SelfProteome.from_oncoref_bundle(
            loaded, peptide_lengths=[8], include="exclude_and_review", expected_id=bundle_id,
        )
        assert "SIINFEKL" in ref_excl_rev._provenance
        assert "GILGFVFT" in ref_excl_rev._provenance
        assert "ELAGIGIL" not in ref_excl_rev._provenance
        # nearest() sees ENSG_UNSAFE rather than ENSG_CTA on the shared peptide.
        nearest = ref_excl_rev.nearest(["SIINFEKL"])
        assert nearest.iloc[0]["self_nearest_gene_id"] == "ENSG_UNSAFE"
        assert nearest.iloc[0]["self_nearest_reference_offset"] == 5

        ref_excl = SelfProteome.from_oncoref_bundle(
            loaded, peptide_lengths=[8], include="exclude",
        )
        assert "SIINFEKL" in ref_excl._provenance
        assert "GILGFVFT" not in ref_excl._provenance
        assert "ELAGIGIL" not in ref_excl._provenance
        assert ref_excl.reference_version != ref_excl_rev.reference_version

    def test_from_oncoref_bundle_validation_errors(self, tmp_path):
        import oncoref.sequence_bundle as sb

        bundle_dir = tmp_path / "bundle"
        bundle_id = _write_verified_oncoref_bundle(bundle_dir, self._sample_records())
        loaded = sb.load(bundle_dir, expected_id=bundle_id, require_current=False)

        with pytest.raises(ValueError, match="include must be one of"):
            SelfProteome.from_oncoref_bundle(loaded, include="non_cta")
        with pytest.raises(ValueError, match="peptide_lengths"):
            SelfProteome.from_oncoref_bundle(loaded, peptide_lengths=[])
        with pytest.raises(ValueError, match="identity mismatch"):
            SelfProteome.from_oncoref_bundle(loaded, expected_id="oncoref:sequence-bundle:v1:sha256:wrong")
        with pytest.raises(TypeError, match="missing attributes"):
            SelfProteome.from_oncoref_bundle(object())

    @pytest.mark.parametrize("taxon_id,expected_species", [(10090, "mouse"), (9615, "dog")])
    def test_from_oncoref_bundle_infers_mouse_and_dog_species_from_taxon_id(self, taxon_id, expected_species):
        from types import SimpleNamespace

        bundle = SimpleNamespace(
            identity="oncoref:sequence-bundle:v1:sha256:abc123def456",
            manifest={
                "reference": {"reference_id": f"ensembl-{expected_species}-115", "taxon_id": taxon_id},
                "selection_policy_id": "test-species-v1",
                "role_policy_id": "test-role-v1",
            },
            segments=lambda *, min_length=1: [
                {
                    "start": 0,
                    "end": 8,
                    "sequence": "SIINFEKL",
                    "record_id": "REC1",
                    "shared_sequence": "exclude",
                    "occurrences": [
                        {
                            "occurrence_id": "occ-1",
                            "gene_id": "G_SPECIES",
                            "transcript_id": "T_SPECIES.1",
                            "shared_sequence": "exclude",
                        }
                    ],
                }
            ],
        )
        ref = SelfProteome.from_oncoref_bundle(bundle, peptide_lengths=[8])
        assert ref.species == expected_species
        assert ref.reference_version.startswith(f"oncoref_bundle-{expected_species}-")

    def test_cta_gene_ids_supports_screened_non_human_dispositions_and_fails_closed_when_unassessed(self, monkeypatch):
        from types import SimpleNamespace
        import pandas as pd
        from topiary.sources import cta_gene_ids

        # Packaged oncoref wheel currently has unassessed mouse rows -> fail closed.
        with pytest.raises(ValueError, match="human-only"):
            cta_gene_ids("oncoref", tier="default", species="mouse")

        # When screened non-human dispositions are provided, cta_gene_ids resolves them cleanly.
        screened_mouse = pd.DataFrame([
            {
                "category": "CTA",
                "shared_sequence": "allow",
                "assessment_status": "screened",
                "gene_ids": ["ENSMUSG00000000001"],
            },
            {
                "category": "Other",
                "shared_sequence": "allow",
                "assessment_status": "screened",
                "gene_ids": ["ENSMUSG00000000002"],
            },
            {
                "category": "Unsafe",
                "shared_sequence": "exclude",
                "assessment_status": "screened",
                "gene_ids": ["ENSMUSG00000000003"],
            },
        ])
        fake_mod = SimpleNamespace(table=lambda group="all", *, species="human": screened_mouse)
        monkeypatch.setattr("topiary.sources.require_dependency", lambda *args, **kwargs: fake_mod)
        assert cta_gene_ids("oncoref", tier="default", species="mouse") == {"ENSMUSG00000000001"}
        assert cta_gene_ids("oncoref", tier="filtered", species="mouse") == {
            "ENSMUSG00000000001", "ENSMUSG00000000002",
        }

    def test_extract_gene_ids_preserves_gencode_par_y_suffix(self):
        """Stripping Ensembl versions must not collapse _PAR_Y onto chrX."""
        from topiary.sources import _extract_gene_ids

        extracted = _extract_gene_ids([
            '["ENSG00000182378.14", "ENSG00000182378.14_PAR_Y"]',
            ["ENSG00000185686.9", "ENSG00000169093_PAR_Y"],
        ])
        assert extracted == {
            "ENSG00000182378",
            "ENSG00000182378_PAR_Y",
            "ENSG00000185686",
            "ENSG00000169093_PAR_Y",
        }
