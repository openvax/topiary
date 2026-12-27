"""Tests bridging Isovar 1.119+ unified RNACandidateSet into Topiary ProteinFragment (#704)."""

from dataclasses import replace

import isovar
from isovar import RNACandidate, RNACandidateSet, RNASupport, write_rna_candidates
from isovar.genetic_code import translate_cdna
from isovar.rna_evidence import evidence_set
import pytest
from mhctools import RandomBindingPredictor

import topiary
from topiary import (
    ISOVAR_KIND_TO_SOURCE_TYPE,
    MEASURED,
    Column,
    ProteinFragment,
    TopiaryPredictor,
    apply_filter,
    fragment_from_rna_candidate,
    fragments_from_isovar,
    read_fragments,
    reconstruct_isovar_fragments,
    write_fragments,
)


def _dna_for_peptide(peptide: str, *, with_stop: bool = True) -> str:
    codons = {
        "A": "GCT", "C": "TGT", "D": "GAT", "E": "GAA", "F": "TTT",
        "G": "GGT", "H": "CAT", "I": "ATT", "K": "AAA", "L": "CTG",
        "M": "ATG", "N": "AAT", "P": "CCT", "Q": "CAA", "R": "CGT",
        "S": "TCT", "T": "ACT", "V": "GTT", "W": "TGG", "Y": "TAT",
    }
    nt = "".join(codons[aa] for aa in peptide)
    return nt + ("TAA" if with_stop else "")


def _build_all_six_family_candidate_set() -> RNACandidateSet:
    # Build verified RNACandidates across all 6 Isovar target families.
    specs = [
        (
            "cand_var_1",
            "variant",
            "MGLATEKSRWSGSHQFEQL",
            ((10, 11),),
            True,
            True,
            "complete",
            False,
            False,
            RNASupport(reads=18, fragments=14, umis=10, cells=4),
            ("ENSG00000157764",),
            ("BRAF",),
            ("ENST00000288602",),
            None,
            "human",
            "MGLATEKSRVSGSHQFEQL",
            "MGLATEKSRVSGSHQFEQL",
            {"variant": {"contig": "7", "start": 140753336, "ref": "A", "alt": "T", "reference_name": "GRCh38"}},
        ),
        (
            "cand_ncorf_1",
            "ncorf",
            "MSIIKFEKLAGQSL",
            ((4, 5),),
            True,
            True,
            "complete",
            False,
            False,
            RNASupport(reads=9, fragments=7),
            ("ENSG00000185686",),
            ("PRAME",),
            ("ENST00000398741",),
            "uorf_prame_1",
            "human",
            "MSIINFEKLAGQSL",
            "MSIINFEKLAGQSL",
            {"variant": {"contig": "22", "start": 22556820, "ref": "G", "alt": "A"}},
        ),
        (
            "cand_sv_1",
            "sv",
            "MAAAGGGSSSVVVLLLKKK",
            ((8, 10),),
            False,
            True,
            "partial",
            True,
            False,
            RNASupport(reads=12, fragments=11),
            ("ENSG00000100001", "ENSG00000100002"),
            ("GENE_A", "GENE_B"),
            ("ENST00000100001",),
            None,
            "human",
            None,
            None,
            {"event_id": "sv_del_1", "sv_type": "DEL"},
        ),
        (
            "cand_fusion_1",
            "fusion",
            "MKKKLLLAAATTTGGGSSS",
            ((9, 11),),
            True,
            True,
            "complete",
            False,
            True,
            RNASupport(reads=20, fragments=15),
            ("ENSG00000186716", "ENSG00000097007"),
            ("BCR", "ABL1"),
            ("ENST00000305877", "ENST00000318560"),
            None,
            "human",
            None,
            None,
            {"fusion_id": "BCR--ABL1"},
        ),
        (
            "cand_viral_1",
            "viral",
            "MHGDTPTLHEYMLDLQPET",
            ((0, 19),),
            True,
            True,
            "complete",
            False,
            False,
            RNASupport(reads=44, fragments=31),
            (),
            ("E7",),
            (),
            "hpv16_e7",
            "hpv16",
            None,
            None,
            {"viral_contig": "NC_001526.4"},
        ),
        (
            "cand_cta_1",
            "antigen_isoform",
            "MERRRLWGSIQSRYISMSV",
            ((0, 19),),
            True,
            True,
            "complete",
            False,
            False,
            RNASupport(reads=30, fragments=24),
            ("ENSG00000185686",),
            ("PRAME",),
            ("ENST00000398741",),
            None,
            "human",
            None,
            None,
            {"isoform_id": "prame_iso_1"},
        ),
    ]

    candidates = []
    evidence = {}
    for (
        cid, kind, aa, intervals, stop, start, comp, partial, ambig,
        sup, gids, gnames, tids, orf_id, sp, cf, ref_p, origin,
    ) in specs:
        dna = _dna_for_peptide(aa, with_stop=stop)
        translated, observed_stop = translate_cdna(dna)
        assert translated == aa and observed_stop == stop
        # Paired mates share a fragment name. Use the same evidence scope
        # as the exported candidate set so its IDs survive Isovar validation.
        identities = [(cid, f"read{i % sup.fragments}", 64 if i < sup.fragments else 128)
                      for i in range(sup.reads)]
        record = evidence_set(["PAT_01", "isovar_rna"], identities)
        eid = record["evidence_set_id"]
        evidence[eid] = record
        candidates.append(
            RNACandidate(
                candidate_id=cid,
                kind=kind,
                amino_acids=aa,
                nucleotide_sequence=dna,
                target_intervals=intervals,
                ends_with_stop_codon=stop,
                starts_at_reference_start=start,
                completeness=comp,
                partial=partial,
                ambiguous=ambig,
                rna_support=replace(sup, evidence_set_id=eid),
                gene_ids=gids,
                gene_names=gnames,
                transcript_ids=tids,
                orf_id=orf_id,
                species=sp,
                counterfactual_protein=cf,
                reference_protein=ref_p,
                origin=origin,
            )
        )

    return RNACandidateSet(
        candidates=tuple(candidates),
        evidence_sets=evidence,
        sample_id="PAT_01",
        source="isovar_rna",
        reference_name="GRCh38",
        species="human",
    )


def test_normal_rna_in_candidate_origin_survives_portable_json(tmp_path):
    candidates = _build_all_six_family_candidate_set()
    variant, other = candidates.candidates[:2]
    control = isovar.NormalRNAEvidence("control.bam", "alt_observed", 3, 7, 1).to_record()
    variant = replace(variant, origin={**variant.origin, "normal_rna": control})
    candidates = replace(candidates, candidates=(variant, other))
    path = tmp_path / "candidates.json.gz"
    write_rna_candidates(candidates, path, write_tsv=False)
    for source in (candidates, path):
        observed, omitted = fragments_from_isovar(source)
        assert control.items() <= observed.annotations.items()
        assert not set(control).intersection(omitted.annotations)
        assert observed.n_rna_alt_reads_supporting_protein_sequence == 18


def test_exploratory_initiation_survives_candidate_and_fragment_replay(tmp_path):
    from isovar.orf_start import initiation_prediction

    candidates = _build_all_six_family_candidate_set()
    sv = candidates.candidates[2]
    prediction = initiation_prediction("ACCAAAATGGC", 6)
    origin = dict(sv.origin, sv_mode="exploratory_orf", path_id="p2", initiation_efficiency=prediction)
    sv = replace(sv, origin=origin)
    missing = replace(sv, candidate_id="missing", origin=dict(origin, initiation_efficiency=None))
    path = tmp_path / "candidates.json.gz"
    write_rna_candidates(replace(candidates, candidates=(sv, missing)), path, write_tsv=False)
    fragments = fragments_from_isovar(path)
    model = RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[9])
    for ext in ("json", "tsv"):
        out = tmp_path / ("fragments." + ext)
        write_fragments(fragments, out)
        scored, unknown = read_fragments(out)
        assert scored.annotations["isovar_origin"] == origin
        assert scored.annotations["sv_path_id"] == "p2"
        assert "initiation_efficiency" not in unknown.annotations
        frame = TopiaryPredictor(models=model).predict_from_fragments([scored, unknown])
        selected = apply_filter(frame, Column("initiation_efficiency").eq(prediction["efficiency"]))
        assert 0 < len(selected) < len(frame)
        assert set(selected.initiation_context) == {prediction["context"]}
        assert set(selected.initiation_model) == {"noderer2014"}
        assert set(selected.initiation_lower_bound) == {prediction["lower_bound"]}
        assert set(selected.initiation_upper_bound) == {prediction["upper_bound"]}


def test_fragments_from_isovar_covers_all_six_families_and_roundtrips_json_and_tsv(tmp_path):
    candidate_set = _build_all_six_family_candidate_set()

    # 1. Direct RNACandidateSet -> list[ProteinFragment]
    fragments = fragments_from_isovar(candidate_set)
    assert len(fragments) == 6
    assert all(isinstance(f, ProteinFragment) for f in fragments)
    assert all(f.sample_name == "PAT_01" for f in fragments)
    assert {f.source_type for f in fragments} == set(ISOVAR_KIND_TO_SOURCE_TYPE.values())

    by_kind = {f.annotations["isovar_kind"]: f for f in fragments}
    # Variant carries coordinates, baseline, measured support, UMI/cell metadata.
    var_frag = by_kind["variant"]
    assert var_frag.variant == "chr7:140753336:A>T"
    assert var_frag.target_intervals == [(10, 11)]
    assert var_frag.germline_sequence == "MGLATEKSRVSGSHQFEQL"
    assert var_frag.n_rna_alt_reads_supporting_protein_sequence == 18
    assert var_frag.n_rna_alt_fragments_supporting_protein_sequence == 14
    assert var_frag.provenance_of("n_rna_alt_reads_supporting_protein_sequence") == MEASURED
    assert var_frag.annotations["rna_support_umis"] == 10
    assert var_frag.annotations["rna_support_cells"] == 4

    # SV preserves split-codon junction mask and partial flag without filling sequence.
    sv_frag = by_kind["sv"]
    assert sv_frag.target_intervals == [(8, 10)]
    assert sv_frag.annotations["isovar_partial"] is True
    assert sv_frag.annotations["isovar_ends_with_stop_codon"] is False
    assert sv_frag.annotations["gene_names"] == ["GENE_A", "GENE_B"]

    # Fusion preserves ambiguous flag and partner genes.
    fus_frag = by_kind["fusion"]
    assert fus_frag.source_type == "sv:fusion_rna_assembled"
    assert fus_frag.annotations["isovar_ambiguous"] is True
    assert fus_frag.annotations["gene_names"] == ["BCR", "ABL1"]

    # Viral preserves pathogen species and full-protein target interval.
    vir_frag = by_kind["viral"]
    assert vir_frag.source_type == "viral:rna_assembled"
    assert vir_frag.annotations["species"] == "hpv16"
    assert vir_frag.target_intervals == [(0, 19)]

    # Antigen isoform carries CTA source_type and measured support.
    cta_frag = by_kind["antigen_isoform"]
    assert cta_frag.source_type == "cta:isoform_rna_assembled"
    assert cta_frag.gene == "PRAME"
    assert cta_frag.n_rna_alt_fragments_supporting_protein_sequence == 24

    # 2. Plain RNACandidateSet JSON.gz round-trip -> fragments_from_isovar(path)
    json_path = tmp_path / "candidates.json.gz"
    write_rna_candidates(candidate_set, json_path, write_tsv=False)
    import gzip as gzip_mod
    import json as json_mod
    raw_payload = json_mod.loads(gzip_mod.decompress(json_path.read_bytes()))
    assert "schema" not in raw_payload
    from_file = fragments_from_isovar(json_path)
    assert [f.fragment_id for f in from_file] == [f.fragment_id for f in fragments]
    assert [f.source_type for f in from_file] == [f.source_type for f in fragments]
    assert [f.target_intervals for f in from_file] == [f.target_intervals for f in fragments]

    # 3. Fragment TSV round-trip preserves all six families cleanly.
    tsv_path = tmp_path / "isovar_fragments.tsv"
    write_fragments(fragments, tsv_path)
    reloaded = read_fragments(tsv_path)
    for rows in (fragments, from_file, reloaded):
        assert {f.annotations["rna_support_evidence_set_id"] for f in rows} == set(candidate_set.evidence_sets)
    assert len(reloaded) == 6
    assert {f.source_type for f in reloaded} == set(ISOVAR_KIND_TO_SOURCE_TYPE.values())


def test_fragments_from_isovar_filtering_and_end_to_end_prediction_dsl():
    candidate_set = _build_all_six_family_candidate_set()

    # Kind filtering + partial/ambiguous gates.
    strict = fragments_from_isovar(
        candidate_set, allow_partial=False, allow_ambiguous=False
    )
    assert {f.annotations["isovar_kind"] for f in strict} == {
        "variant", "ncorf", "viral", "antigen_isoform"
    }

    viral_and_fusion = fragments_from_isovar(candidate_set, kinds=("viral", "fusion"))
    assert {f.annotations["isovar_kind"] for f in viral_and_fusion} == {"viral", "fusion"}

    with pytest.raises(ValueError, match="Unknown Isovar candidate kind"):
        fragments_from_isovar(candidate_set, kinds=("bogus",))

    # Full end-to-end prediction + DSL filtering across all 6 families.
    all_fragments = fragments_from_isovar(
        candidate_set,
        gene_expression={"ENSG00000157764": 32.0, "ENSG00000185686": 80.0},
    )
    predictor = TopiaryPredictor(
        models=RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[9])
    )
    df = predictor.predict_from_fragments(all_fragments)
    assert set(df["source_type"]) == set(ISOVAR_KIND_TO_SOURCE_TYPE.values())

    # Filter out partial & ambiguous candidates in DSL and confirm it changes output.
    clean = apply_filter(
        df,
        Column("isovar_partial").eq(False) & Column("isovar_ambiguous").eq(False),
    )
    assert set(clean["source_type"]) == {
        "variant:rna_assembled",
        "variant:ncorf_rna_assembled",
        "viral:rna_assembled",
        "cta:isoform_rna_assembled",
    }

    # Overlaps-target filtering removes non-overlapping flanking windows on variant/SV/fusion.
    overlapping = apply_filter(df, Column("overlaps_target").eq(True))
    assert len(overlapping) < len(df)
    assert overlapping["overlaps_target"].all()


def test_reconstruct_isovar_fragments_empty_request_returns_empty_list():
    empty = reconstruct_isovar_fragments(sample_name="EMPTY_S1", source="unit_test")
    assert empty == []


def test_isovar_rna_candidate_top_level_exports():
    from packaging.version import Version

    assert Version(isovar.__version__) >= Version("1.122.0")
    for name in (
        "ISOVAR_KIND_TO_SOURCE_TYPE",
        "fragment_from_rna_candidate",
        "fragments_from_isovar",
        "reconstruct_isovar_fragments",
    ):
        assert hasattr(topiary, name)
    # Smoke-test single-candidate helper directly.
    cset = _build_all_six_family_candidate_set()
    single = fragment_from_rna_candidate(cset[0], sample_name="S1")
    assert single.sample_name == "S1"
    assert single.source_type == "variant:rna_assembled"


def test_fragments_from_variants_rna_branch_accepts_bulk_expression_lookup(monkeypatch, tmp_path):
    from topiary import fragments_from_variants
    from topiary.rna import load_bulk_gene_expression
    from .test_isovar_run import _Result, _fake

    bulk_tsv = tmp_path / "bulk.tsv"
    bulk_tsv.write_text("gene_id\tgene_name\ttpm\nENSG00000157764\tBRAF\t37.5\n", encoding="utf-8")
    lookup = load_bulk_gene_expression(bulk_tsv)

    result = _Result()
    _fake(monkeypatch, [result])
    frags = fragments_from_variants(
        ["v"],
        alignment_file=object(),
        gene_expression=lookup,
    )
    assert len(frags) == 1
    assert frags[0].gene_expression == pytest.approx(37.5)
    assert frags[0].provenance_of("gene_expression") == MEASURED


def test_candidate_scope_checks_are_identical_for_objects_mappings_and_paths(tmp_path):
    cs = _build_all_six_family_candidate_set()
    path = tmp_path / "candidates.json.gz"
    write_rna_candidates(cs, path, write_tsv=False)
    for data in (cs, cs.to_dict(), path):
        fragments = fragments_from_isovar(data, sample_name=cs.sample_id, source_label=cs.source)
        assert {f.sample_name for f in fragments} == {cs.sample_id}
        assert {f.annotations["isovar_source"] for f in fragments} == {cs.source}
        with pytest.raises(ValueError, match="sample_id"):
            fragments_from_isovar(data, sample_name="other")
        with pytest.raises(ValueError, match="source"):
            fragments_from_isovar(data, source_label="other")


@pytest.mark.parametrize("field", [f"{bucket}_{unit}" for bucket in ("overlapping", "alt", "ref", "other")
                                    for unit in ("reads", "fragments")])
def test_candidate_locus_counts_preserve_zero_and_reject_coercion(field):
    cs = _build_all_six_family_candidate_set()
    for value in (True, False, 1.2, -1, "bad", float("inf"), float("nan"), 0, None):
        c = replace(cs[0], rna_support=RNASupport(extra={field: value}))
        data = replace(cs, candidates=(c,))
        for source in (data, data.to_dict()):
            if value is None or (type(value) is int and value == 0):
                fragment, = fragments_from_isovar(source)
                name = "n_rna_" + field
                assert getattr(fragment, name) == value
                assert fragment.field_provenance.get(name) == ("measured" if value == 0 else None)
            else:
                with pytest.raises(ValueError, match=field):
                    fragments_from_isovar(source)


@pytest.mark.parametrize("field", ["allow_partial", "allow_ambiguous",
                                  "require_passing_filters", "only_representatives"])
def test_candidate_selectors_require_booleans(field):
    with pytest.raises(TypeError, match=field):
        fragments_from_isovar(_build_all_six_family_candidate_set(), **{field: "false"})


@pytest.mark.parametrize("origin", [
    {"representative": "false"}, {"filters": {"passes_all_filters": "false"}},
    {"passes_all_filters": 0}, {"passes_all_filters": False, "filters": {"passes_all_filters": True}},
])
def test_candidate_filters_and_annotations_share_validated_flags(origin):
    cs = _build_all_six_family_candidate_set()
    candidate = replace(cs[0], origin=origin)
    with pytest.raises(ValueError, match="representative|passes_all_filters"):
        fragment_from_rna_candidate(candidate)
    with pytest.raises(ValueError, match="representative|passes_all_filters"):
        fragments_from_isovar(replace(cs, candidates=(candidate,)).to_dict(),
                              require_passing_filters=True, only_representatives=True)


def test_independent_identifier_lists_do_not_invent_expression_pairs():
    cs = _build_all_six_family_candidate_set()
    options = dict(gene_expression={"G1": 10., "G2": 1.}, transcript_expression={"TX1": .5, "TX9": 9.})
    # Sources G1/ZETA/TX9 and G2/ALPHA/TX1 have independently sorted IDs.
    multi = replace(cs[0], gene_ids=("G1", "G2"), gene_names=("ALPHA", "ZETA"), transcript_ids=("TX1", "TX9"))
    one_gene = replace(multi, gene_ids=("G1",), gene_names=("ZETA",))
    single = replace(one_gene, transcript_ids=("TX9",))
    for candidate, expected in (
        (multi, (None, None, None, None, None)),
        (one_gene, ("G1", "ZETA", None, 10., None)),
        (single, ("G1", "ZETA", "TX9", 10., 9.)),
    ):
        direct = fragment_from_rna_candidate(candidate, **options)
        imported, = fragments_from_isovar(replace(cs, candidates=(candidate,)).to_dict(), **options)
        for f in (direct, imported):
            assert (f.gene_id, f.gene, f.transcript_id, f.gene_expression, f.transcript_expression) == expected
            assert f.annotations["gene_ids"] == list(candidate.gene_ids)
            assert f.annotations["gene_names"] == list(candidate.gene_names)
            assert f.annotations["supporting_reference_transcripts"] == list(candidate.transcript_ids)


@pytest.mark.parametrize("flag, reasons", [
    (False, ()), (None, ("isovar_filters_failed",)), (False, ("isovar_filters_failed",)),
])
def test_filter_failure_has_one_consistent_projection(flag, reasons):
    cs = _build_all_six_family_candidate_set()
    c = replace(cs[0], origin={"filters": {"passes_all_filters": flag}}, reasons=reasons)
    data = replace(cs, candidates=(c,))
    for source in (data, data.to_dict()):
        f, = fragments_from_isovar(source)
        assert f.annotations["isovar_passes_all_filters"] is False
        assert f.annotations["isovar_reasons"] == ["isovar_filters_failed"]
        assert fragments_from_isovar(source, require_passing_filters=True) == []
    conflict = replace(c, origin={"passes_all_filters": True}, reasons=("isovar_filters_failed",))
    with pytest.raises(ValueError, match="contradicts"):
        fragment_from_rna_candidate(conflict)
