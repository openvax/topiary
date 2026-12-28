"""Tests for topiary.protein_fragment (ProteinFragment + helpers)."""

import dataclasses
import inspect
import json
import tempfile
from pathlib import Path

import pytest

from topiary import ProteinFragment, make_fragment_id
from topiary.protein_fragment import _sanitize_prefix, _default_prefix, collect_annotations
from topiary.io_protein_fragment import read_fragments, write_fragments, iter_fragments


# ---------------------------------------------------------------------------
# fragment_id construction
# ---------------------------------------------------------------------------


class TestMakeFragmentId:
    def test_shape(self):
        fid = make_fragment_id("BRAF_p.V600E", "MAVS")
        assert "__" in fid
        prefix, rest = fid.split("__")
        assert prefix == "BRAF_p.V600E"
        assert len(rest) == 8  # default hash_length
        assert all(c in "0123456789abcdef" for c in rest)

    def test_deterministic(self):
        a = make_fragment_id("gene_X", "MAVS", variant="v1")
        b = make_fragment_id("gene_X", "MAVS", variant="v1")
        assert a == b

    def test_variant_changes_hash(self):
        a = make_fragment_id("gene_X", "MAVS", variant="v1")
        b = make_fragment_id("gene_X", "MAVS", variant="v2")
        assert a != b

    def test_sequence_changes_hash(self):
        a = make_fragment_id("X", "MAVS")
        b = make_fragment_id("X", "MAVT")
        assert a != b

    def test_prefix_sanitization(self):
        # Spaces, slashes, etc. collapse to single underscore
        fid = make_fragment_id("gene name / with   weird", "X")
        prefix, _ = fid.split("__")
        assert prefix == "gene_name_with_weird"

    def test_preserves_safe_chars(self):
        fid = make_fragment_id("BRAF_p.V600E:mut-1", "X")
        prefix, _ = fid.split("__")
        assert prefix == "BRAF_p.V600E:mut-1"

    def test_empty_prefix(self):
        fid = make_fragment_id("", "X")
        assert fid.startswith("__")
        assert len(fid) == 10  # "" + "__" + 8 hex chars


# ---------------------------------------------------------------------------
# Dataclass identity / hashing
# ---------------------------------------------------------------------------


class TestIdentity:
    def _sample(self, **overrides):
        kwargs = dict(
            fragment_id="test__abcdef01",
            source_type="variant:snv",
            sequence="MAAV",
            target_intervals=[(2, 3)],
        )
        kwargs.update(overrides)
        return ProteinFragment(**kwargs)

    def test_equality_by_id(self):
        a = self._sample()
        b = self._sample(sequence="DIFFERENT", target_intervals=None)
        # Same fragment_id → equal even though content differs
        assert a == b

    def test_hashable_in_set(self):
        a = self._sample()
        b = self._sample()
        assert {a, b} == {a}

    def test_inequality_by_id(self):
        a = self._sample(fragment_id="test__aaaaaaaa")
        b = self._sample(fragment_id="test__bbbbbbbb")
        assert a != b

    def test_hash_ignores_unhashable_fields(self):
        # target_intervals is a list, annotations a dict — both unhashable.
        # Auto-generated __hash__ would blow up; ours is fine because it keys
        # on fragment_id.
        f = self._sample(annotations={"vaf": 0.5})
        hash(f)  # does not raise

    def test_every_field_is_accepted_as_a_keyword(self):
        """What the published signature promises a caller can do.

        ``__init__`` is hand-written with ``**legacy_fields``, so a field
        added to the dataclass without being added there would be silently
        rejected by name.
        """
        required = ("id", "variant:snv", "SIINFEKLA")
        supplied = {}
        for position, field in enumerate(dataclasses.fields(ProteinFragment)):
            if field.default is not dataclasses.MISSING:
                supplied[field.name] = field.default
            elif field.default_factory is not dataclasses.MISSING:
                supplied[field.name] = field.default_factory()
            else:
                supplied[field.name] = required[position]

        # An unknown keyword raises, so a field missing from __init__ fails
        # here rather than being swallowed by **legacy_fields.
        fragment = ProteinFragment(**supplied)
        for name, value in supplied.items():
            assert getattr(fragment, name) == value, name

    def test_constructor_signature_tracks_the_dataclass_fields(self):
        """The hand-kept ``__signature__`` must not drift from the fields."""
        signature = inspect.signature(ProteinFragment)
        parameters = list(signature.parameters.values())
        fragment_fields = list(dataclasses.fields(ProteinFragment))

        assert [parameter.name for parameter in parameters] == [
            fragment_field.name for fragment_field in fragment_fields
        ]
        assert all(
            parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
            for parameter in parameters
        )
        assert signature.return_annotation is None

        implementation = inspect.signature(ProteinFragment.__init__)
        legacy = list(implementation.parameters.values())[-1]
        assert legacy.name == "legacy_fields"
        assert legacy.kind is inspect.Parameter.VAR_KEYWORD

        for parameter, fragment_field in zip(parameters, fragment_fields):
            if fragment_field.default is not dataclasses.MISSING:
                assert parameter.default == fragment_field.default
            elif fragment_field.default_factory is not dataclasses.MISSING:
                assert repr(parameter.default) == "<factory>"
            else:
                assert parameter.default is inspect.Parameter.empty

    def test_positional_construction_is_preserved(self):
        fragment = ProteinFragment("id", "variant:snv", "SIINFEKLA")

        assert fragment.fragment_id == "id"
        assert fragment.source_type == "variant:snv"
        assert fragment.sequence == "SIINFEKLA"

    def test_default_mappings_are_independent(self):
        first = ProteinFragment("first")
        second = ProteinFragment("second")

        assert first.field_provenance == second.field_provenance == {}
        assert first.annotations == second.annotations == {}
        assert first.field_provenance is not second.field_provenance
        assert first.annotations is not second.annotations

    def test_frozen_assignment_is_preserved(self):
        fragment = ProteinFragment("frozen")

        with pytest.raises(dataclasses.FrozenInstanceError):
            fragment.sequence = "CHANGED"


# ---------------------------------------------------------------------------
# Serialization round-trips
# ---------------------------------------------------------------------------


class TestSerialization:
    def _rich(self):
        return ProteinFragment(
            fragment_id="BRAF_p.V600E__abcdef01",
            source_type="variant:snv",
            sequence="MAAVTDVGMAV",
            reference_sequence="MAAVTDVGMAA",
            germline_sequence=None,
            target_intervals=[(10, 11)],
            variant="chr7:140753336",
            effect="p.Val600Glu",
            effect_type="Substitution",
            gene="BRAF",
            gene_id="ENSG00000157764",
            transcript_id="ENST00000288602",
            gene_expression=12.3,
            transcript_expression=8.1,
            n_rna_overlapping_reads=40,
            n_rna_alt_reads=12,
            n_rna_ref_reads=25,
            n_rna_other_reads=3,
            n_rna_alt_reads_supporting_protein_sequence=9,
            n_rna_overlapping_fragments=20,
            n_rna_alt_fragments=6,
            n_rna_ref_fragments=12,
            n_rna_other_fragments=2,
            n_rna_alt_fragments_supporting_protein_sequence=5,
            field_provenance={"n_rna_other_fragments": "measured"},
            annotations={"vaf": 0.42, "ccf": 0.9, "caller": "mutect2"},
        )

    def test_to_dict_shape(self):
        d = self._rich().to_dict()
        assert d["fragment_id"] == "BRAF_p.V600E__abcdef01"
        # target_intervals serialized as lists, not tuples
        assert d["target_intervals"] == [[10, 11]]

    def test_dict_roundtrip(self):
        f = self._rich()
        f2 = ProteinFragment.from_dict(f.to_dict())
        assert f2.to_dict() == f.to_dict()
        assert f2.target_intervals == [(10, 11)]  # restored as tuples

    def test_json_roundtrip(self):
        f = self._rich()
        f2 = ProteinFragment.from_json(f.to_json())
        assert f2.to_dict() == f.to_dict()

    def test_json_pretty(self):
        f = self._rich()
        s = f.to_json(indent=2)
        assert "\n" in s
        assert ProteinFragment.from_json(s) == f

    def test_from_dict_rejects_unknown_keys(self):
        with pytest.raises(ValueError, match="Unknown ProteinFragment field"):
            ProteinFragment.from_dict({
                "fragment_id": "x__00000000", "sequence": "M",
                "bogus_field": 1,
            })

    def test_from_dict_missing_optional_defaults(self):
        f = ProteinFragment.from_dict({
            "fragment_id": "x__00000000", "sequence": "M",
        })
        assert f.source_type is None
        assert f.target_intervals is None
        assert f.annotations == {}

    def test_none_target_intervals_serializes(self):
        f = ProteinFragment(fragment_id="x__00000000", sequence="M")
        d = f.to_dict()
        assert d["target_intervals"] is None
        f2 = ProteinFragment.from_dict(d)
        assert f2.target_intervals is None

    def test_empty_target_intervals(self):
        f = ProteinFragment(fragment_id="x__00000000", sequence="M", target_intervals=[])
        f2 = ProteinFragment.from_json(f.to_json())
        assert f2.target_intervals == []


# ---------------------------------------------------------------------------
# Stringification
# ---------------------------------------------------------------------------


class TestStringification:
    def test_str_is_compact(self):
        f = ProteinFragment(
            fragment_id="BRAF_p.V600E__abcdef01",
            source_type="variant:snv",
            sequence="MAAVTDVGMAV",
            target_intervals=[(10, 11)],
            gene="BRAF",
        )
        s = str(f)
        assert "BRAF_p.V600E__abcdef01" in s
        assert "11 aa" in s
        assert "variant:snv" in s
        assert "1 target interval" in s
        assert "gene=BRAF" in s

    def test_repr_unambiguous(self):
        f = ProteinFragment(fragment_id="x__00000000", sequence="M")
        r = repr(f)
        # dataclass-generated repr contains class name and fragment_id
        assert "ProteinFragment" in r
        assert "fragment_id='x__00000000'" in r


# ---------------------------------------------------------------------------
# Geometry: peptide_overlaps_target
# ---------------------------------------------------------------------------


class TestOverlaps:
    def _f(self, intervals):
        return ProteinFragment(
            fragment_id="x__00000000",
            sequence="A" * 20,
            target_intervals=intervals,
        )

    def test_none_intervals_never_overlap(self):
        f = self._f(None)
        assert f.peptide_overlaps_target(0, 9) is False
        assert f.has_target is False

    def test_empty_intervals_never_overlap(self):
        f = self._f([])
        assert f.peptide_overlaps_target(0, 9) is False
        assert f.has_target is False

    def test_single_interval_exact(self):
        # Target at [5, 6) — a single residue at position 5
        f = self._f([(5, 6)])
        assert f.has_target is True
        # Peptide covering [5, 5+9) — overlaps
        assert f.peptide_overlaps_target(5, 9) is True
        # Peptide ending at 5 — no overlap (half-open)
        assert f.peptide_overlaps_target(0, 5) is False
        # Peptide starting at 6 — no overlap
        assert f.peptide_overlaps_target(6, 9) is False

    def test_multiple_intervals(self):
        # Target at two disjoint positions
        f = self._f([(3, 4), (15, 16)])
        assert f.peptide_overlaps_target(0, 9) is True    # covers pos 3
        assert f.peptide_overlaps_target(5, 9) is False   # [5, 14): misses both
        assert f.peptide_overlaps_target(10, 9) is True   # covers 10-19, includes 15

    def test_interval_inside_peptide(self):
        f = self._f([(5, 8)])
        assert f.peptide_overlaps_target(3, 9) is True  # [3, 12) fully contains [5, 8)


# ---------------------------------------------------------------------------
# from_variant / from_junction
# ---------------------------------------------------------------------------


class TestClassmethods:
    def test_from_variant_inframe_snv(self):
        f = ProteinFragment.from_variant(
            sequence="MAAVTDVGMAV",
            mutation_start=10, mutation_end=11,
            inframe=True,
            gene="BRAF", effect="p.Ala290Val",
        )
        assert f.source_type == "variant:snv"
        assert f.target_intervals == [(10, 11)]
        assert f.gene == "BRAF"
        assert f.fragment_id.startswith("BRAF_p.Ala290Val")

    def test_from_variant_inframe_indel(self):
        f = ProteinFragment.from_variant(
            sequence="MAAVTDVGMAV",
            mutation_start=8, mutation_end=11,
            inframe=True,
        )
        assert f.source_type == "variant:indel"
        assert f.target_intervals == [(8, 11)]

    def test_from_variant_frameshift(self):
        f = ProteinFragment.from_variant(
            sequence="MAAVTDVGMAV",  # length 11
            mutation_start=5, mutation_end=5,
            inframe=False,
        )
        assert f.source_type == "variant:frameshift"
        # Targets everything from the shift to the end
        assert f.target_intervals == [(5, 11)]

    def test_from_junction_crossing_only(self):
        f = ProteinFragment.from_junction(
            sequence="AAAAAABBBBBB",
            junction_position=6,
            novel_downstream=False,
            gene="EWSR1", variant="EWSR1-FLI1",
        )
        assert f.source_type == "sv:fusion"
        assert f.target_intervals == [(6, 6)]
        assert [f.peptide_overlaps_target(i, 6) for i in (0, 3, 6)] == [False, True, False]

    def test_from_junction_novel_downstream(self):
        f = ProteinFragment.from_junction(
            sequence="AAAAAABBBBBB",  # length 12
            junction_position=6,
            novel_downstream=True,
        )
        assert f.target_intervals == [(6, 12)]

    def test_from_variant_fragment_id_prefix(self):
        # Provide all three fields; prefix should concatenate
        f = ProteinFragment.from_variant(
            sequence="ABC", mutation_start=1, mutation_end=2, inframe=True,
            gene="GENE", effect="p.Ala1Val", variant="chr1:100",
        )
        prefix, _ = f.fragment_id.split("__")
        assert "GENE" in prefix
        assert "p.Ala1Val" in prefix
        assert "chr1:100" in prefix


# ---------------------------------------------------------------------------
# effective_baseline property
# ---------------------------------------------------------------------------


class TestEffectiveBaseline:
    def test_germline_takes_precedence(self):
        f = ProteinFragment(
            fragment_id="x__00000000", sequence="M",
            reference_sequence="REF", germline_sequence="GERM",
        )
        assert f.effective_baseline == "GERM"

    def test_fallback_to_reference(self):
        f = ProteinFragment(
            fragment_id="x__00000000", sequence="M",
            reference_sequence="REF", germline_sequence=None,
        )
        assert f.effective_baseline == "REF"

    def test_both_none(self):
        f = ProteinFragment(fragment_id="x__00000000", sequence="M")
        assert f.effective_baseline is None


# ---------------------------------------------------------------------------
# TSV IO
# ---------------------------------------------------------------------------


class TestTsvIo:
    def _fragments(self):
        return [
            ProteinFragment.from_variant(
                sequence="MAAVTDVGMAV",
                reference_sequence="MAAVTDVGMAA",
                mutation_start=10, mutation_end=11,
                inframe=True,
                gene="BRAF", effect="p.Val600Glu",
                variant="chr7:140753336",
                annotations={"vaf": 0.42, "ccf": 0.9},
            ),
            ProteinFragment(
                fragment_id="erv_Hsap38.chr7__abcdef01",
                source_type="erv",
                sequence="MLGMNMLL",
                target_intervals=None,
                annotations={"erv_orf_id": "X", "erv_norm_cpm": 1.2},
            ),
        ]

    def test_roundtrip(self, tmp_path):
        frags = self._fragments() + [TestSerialization()._rich()]
        p = tmp_path / "antigens.tsv"
        write_fragments(frags, p)
        loaded = read_fragments(p)
        for a, b in zip(frags, loaded):
            assert a.to_dict() == b.to_dict()

    def test_file_is_tsv(self, tmp_path):
        frags = self._fragments()
        p = tmp_path / "antigens.tsv"
        write_fragments(frags, p)
        first_line = p.read_text().splitlines()[0]
        assert "\t" in first_line
        assert first_line.startswith("fragment_id\t")

    def test_unknown_column_raises(self, tmp_path):
        p = tmp_path / "bad.tsv"
        p.write_text(
            "fragment_id\tsequence\tfoobar\n"
            "x__00000000\tM\tvalue\n"
        )
        with pytest.raises(ValueError, match="Unknown fragment-TSV column"):
            read_fragments(p)

    def test_missing_optional_columns(self, tmp_path):
        p = tmp_path / "minimal.tsv"
        p.write_text("fragment_id\tsequence\nx__00000000\tMAVS\n")
        loaded = read_fragments(p)
        assert len(loaded) == 1
        assert loaded[0].sequence == "MAVS"
        assert loaded[0].annotations == {}
        assert loaded[0].target_intervals is None

    def test_legacy_evidence_columns_are_migrated(self, tmp_path):
        p = tmp_path / "legacy.tsv"
        p.write_text(
            "fragment_id\tsequence\tn_alt_reads\tn_other_fragments\t"
            "field_provenance\n"
            'legacy\tSIINFEKLA\t12\t3\t'
            '{"n_alt_reads":"approximated",'
            '"n_other_fragments":"measured"}\n'
        )

        fragment = read_fragments(p)[0]

        assert fragment.n_rna_alt_reads == 12
        assert fragment.n_rna_other_fragments == 3
        assert fragment.field_provenance == {
            "n_rna_alt_reads": "approximated",
            "n_rna_other_fragments": "measured",
        }

    def test_iter_fragments(self, tmp_path):
        frags = self._fragments()
        p = tmp_path / "antigens.tsv"
        write_fragments(frags, p)
        streamed = list(iter_fragments(p))
        assert len(streamed) == len(frags)
        for a, b in zip(frags, streamed):
            assert a == b

    @pytest.mark.parametrize("text", ["NAT", "NAN", "NONE", "NULL"])
    def test_literal_null_like_sequences_survive_tsv_roundtrip(self, tmp_path, text):
        """Valid amino-acid strings like NAN/NAT are not erased as null (#688)."""
        frags = [
            ProteinFragment(
                fragment_id=f"seq_{text}",
                sequence=text,
                reference_sequence=text,
                germline_sequence=text,
            ),
            # Genuine blanks remain empty/None as controls.
            ProteinFragment(
                fragment_id="blank_control",
                sequence="",
                reference_sequence=None,
                germline_sequence=None,
            ),
        ]
        path = tmp_path / f"frags_{text}.tsv"
        write_fragments(frags, path)

        for loaded in (read_fragments(path), list(iter_fragments(path))):
            assert len(loaded) == 2
            lit, blank = loaded
            assert lit.sequence == text
            assert lit.reference_sequence == text
            assert lit.germline_sequence == text
            assert blank.sequence == ""
            assert blank.reference_sequence is None
            assert blank.germline_sequence is None

    def test_fragment_export_rejects_colliding_json_annotation_keys(self, tmp_path):
        """Colliding stringified keys raise before opening output; distinct mixed keys round-trip (#689)."""
        # Non-colliding mixed keys still export and reload cleanly.
        ok_frag = ProteinFragment(
            fragment_id="mixed_ok",
            sequence="SIINFEKL",
            annotations={1: "one", "2": "two", "nested": [{True: "yes", "other": 3}]},
        )
        ok_path = tmp_path / "ok.tsv"
        write_fragments([ok_frag], ok_path)
        reloaded = read_fragments(ok_path)[0]
        assert reloaded.annotations == {
            "1": "one",
            "2": "two",
            "nested": [{"true": "yes", "other": 3}],
        }

        # Top-level and nested collisions fail before creating or replacing the file.
        for annotations in (
            {1: "first", "1": "second"},
            {"1": "second", 1: "first"},
            {"nested": [{"deep": {True: "a", "true": "b"}}]},
        ):
            bad_frag = ProteinFragment(
                fragment_id="colliding",
                sequence="TEST",
                annotations=annotations,
            )
            missing_path = tmp_path / "should_not_exist.tsv"
            with pytest.raises(ValueError, match="JSON key collision"):
                write_fragments([bad_frag], missing_path)
            assert not missing_path.exists()

            existing_path = tmp_path / "existing.tsv"
            existing_path.write_text("sentinel\n", encoding="utf-8")
            with pytest.raises(ValueError, match="JSON key collision"):
                write_fragments([bad_frag], existing_path)
            assert existing_path.read_text(encoding="utf-8") == "sentinel\n"

            with pytest.raises(ValueError, match="JSON key collision"):
                bad_frag.to_json()


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


class TestUtilities:
    def test_sanitize_prefix(self):
        assert _sanitize_prefix("  hello  world/foo ") == "hello_world_foo"
        assert _sanitize_prefix("already.clean-text:ok") == "already.clean-text:ok"
        assert _sanitize_prefix("") == ""

    def test_default_prefix_skips_none(self):
        assert _default_prefix("BRAF", None, "chr1:100") == "BRAF_chr1:100"
        assert _default_prefix(None, None, None) == ""

    def test_collect_annotations(self):
        frags = [
            ProteinFragment(fragment_id="a__00000000", sequence="M",
                            annotations={"x": 1, "y": 2}),
            ProteinFragment(fragment_id="b__00000000", sequence="M",
                            annotations={"y": 3, "z": 4}),
        ]
        assert collect_annotations(frags) == {"x", "y", "z"}


def test_variant_id_includes_canonical_target_mask_and_preserves_archived_ids():
    def create(intervals, **fields):
        return ProteinFragment.from_variant(
            sequence="ACDEFGHIK", mutation_start=1, mutation_end=2, variant="v",
            inframe=True, target_intervals=intervals, **fields,
        )

    first, last, point, disjoint = [create(mask) for mask in (
        [(1, 2)], [(7, 8)], [(1, 1)], [(1, 2), (7, 8)],
    )]
    assert len({first, last, point, disjoint}) == 4
    assert first.peptide_overlaps_target(0, 4) and not last.peptide_overlaps_target(0, 4)
    assert disjoint == create([[7, 8], [1, 2], [7, 8]])
    assert first == create(None)
    assert create(None, transcript_id="tx1") == create(None, transcript_id="tx2")
    assert create(None, reference_sequence="AGDEFGHIK") != create(None, reference_sequence="AFDEFGHIK")
    assert create(None, germline_sequence="AGDEFGHIK") != create(None, germline_sequence="AFDEFGHIK")
    old = first.to_dict() | {"fragment_id": "v__925f5e5e"}
    assert ProteinFragment.from_dict(old).fragment_id == old["fragment_id"]


def test_fragments_from_dataframe_does_not_misattribute_rna_alt_expression_method():
    """rna_alt_expression_method describes rna_alt_expression, never transcript_expression (#935)."""
    import pandas as pd
    from topiary import fragments_from_dataframe

    # pVACseq aggregated shape: gene_expression + source_reported rna_alt_expression, no transcript_expression.
    agg_df = pd.DataFrame([{
        "peptide": "SIINFEKLA",
        "gene": "BRAF",
        "gene_expression": 25.0,
        "rna_alt_expression": 12.5,
        "rna_alt_expression_method": "source_reported",
    }])
    agg_frag, = fragments_from_dataframe(agg_df)
    assert agg_frag.transcript_expression is None
    assert "transcript_expression" not in agg_frag.field_provenance
    assert agg_frag.annotations["rna_alt_expression"] == pytest.approx(12.5)
    assert agg_frag.annotations["rna_alt_expression_method"] == "source_reported"

    # pVACseq all_epitopes shape: measured transcript_expression alongside tpm_x_dna_vaf proxy.
    all_df = pd.DataFrame([{
        "peptide": "SIINFEKLA",
        "gene": "BRAF",
        "transcript_expression": 25.0,
        "rna_alt_expression": 12.5,
        "rna_alt_expression_method": "tpm_x_dna_vaf",
    }])
    all_frag, = fragments_from_dataframe(all_df)
    assert all_frag.transcript_expression == pytest.approx(25.0)
    assert "transcript_expression" not in all_frag.field_provenance
    assert all_frag.annotations["rna_alt_expression_method"] == "tpm_x_dna_vaf"
