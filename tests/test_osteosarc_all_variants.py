"""Every website entry survives; every literal allele exercises the real workflow."""

from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path

from .sid_data import sid_data_root, sid_read
from .osteosarc_all_helpers import expected_current_rna_outcome

import pandas as pd
import pytest

from scripts.osteosarc_rna_overlay import POLICY, digest, panel
from scripts.osteosarc_variant_audit import (
    audit_variant, check_mutation_windows, reference_genome, variant_inventory,
)


ROOT = sid_data_root("osteosarc_all_variants")

# Varcode 11 reports the producer-preferred concrete comparison in these fields;
# alternatives remain on the native effect. All RNA counts, sequences, filters
# and statuses below stay pinned to the historical observations.
VARCODE11_COMPARISONS = {
    "BAZ1B-chr7-73498699": ("FrameShift", "p.V124fs", 123, 137),
    "BTBD11-chr12-107642169": ("PrematureStop", "p.Q974*", 973, 973),
    "PCDH19-chrX-100341898": ("Intronic", "intronic", None, None),
    "PPP6R3-chr11-68601969": ("Substitution", "p.A767S", 766, 767),
    "SULT6B1-chr2-37171433": ("FrameShift", "p.N209fs", 208, 233),
}

# Varcode 11.11.1 restored top_priority_effect's transcript-name tie-breakers
# (openvax/varcode#727): where two effects tie on effect class, biotype,
# completeness, CDS length, transcript length and exon count, the lower-numbered
# transcript wins again, where the tie had gone to whichever effect came first.
# Each of these three variants is now reported on another of its gene's equally
# ranked transcripts, so the substituted residue keeps its identity and moves
# position. The RNA evidence -- reads, fragments, filters, status -- is
# untouched, as the rest of each pinned outcome asserts.
VARCODE_11_11_1_COMPARISONS = {
    "ADCY10-chr1-167824546": ("Substitution", "p.L1328M", 1327, 1328),
    "IFT122-chr3-129502728": ("Substitution", "p.R648H", 647, 648),
    "PDZRN4-chr12-41572809": ("Substitution", "p.E677V", 676, 677),
}

# Varcode 14.10.0 adopted canonical and transcript-support-level (TSL)-aware
# tie-breaking in top_priority_effect() and stopped speculative weak splice
# candidates from inflating effect_priority() (openvax/varcode#883). These
# 18 loci move to a higher-support isoform (TSL=1 for 17/18, TSL=3 for MARCOL),
# changing only the reported residue coordinates while preserving effect class
# and all RNA evidence (reads, fragments, sequence, filters, status).
VARCODE_14_10_0_COMPARISONS = {
    "ABI3BP-chr3-100850671": ("Substitution", "p.R430M", 429, 430),
    "ANKRD17-chr4-73097139": ("Substitution", "p.G1606R", 1605, 1606),
    "BTD-chr3-15645183": ("Substitution", "p.F443V", 442, 443),
    "FGFR3-chr4-1805817": ("FrameShift", "p.P573fs", 572, 624),
    "GLIS3-chr9-3856149": ("FrameShift", "p.H620fs", 619, 699),
    "IFT122-chr3-129502728": ("Substitution", "p.R849H", 848, 849),
    "MAP2-chr2-209694768": ("FrameShift", "p.L863fs", 862, 902),
    "MAP2-chr2-209694772": ("FrameShift", "p.G864fs", 863, 900),
    "MARCOL-chr5-148242907": ("Substitution", "p.S171T", 170, 171),
    "NAV2-chr11-20080142": ("Substitution", "p.A1753V", 1752, 1753),
    "NDST4-chr4-114870902": ("Substitution", "p.G529W", 528, 529),
    "PCDH15-chr10-54079389": ("Substitution", "p.R678M", 677, 678),
    "PDZRN4-chr12-41572809": ("Substitution", "p.E419V", 418, 419),
    "PRICKLE2-chr3-64198863": ("Substitution", "p.R22K", 21, 22),
    "PRRC2C-chr1-171540477": ("Substitution", "p.R1002M", 1001, 1002),
    "RNF213-chr17-80327830": ("Deletion", "p.L1071del", 1070, 1070),
    "SLC17A4-chr6-25769158": ("Substitution", "p.W89R", 88, 89),
    "TMRO-chr9-97910412": ("Substitution", "p.G205E", 204, 205),
}

# PyEnsembl 2.47.0 exposed transcript GTF tags (CCDS / MANE_Select / Ensembl_canonical;
# openvax/pyensembl#591), activating Varcode 14.10.0's CCDS/canonical tie-breaker
# on these 7 loci. Only the reported residue coordinates move; effect class and
# all RNA evidence (reads, fragments, sequence, filters, status) are unchanged.
PYENSEMBL_2_47_0_VARCODE_14_10_0_COMPARISONS = {
    "ACVRL1-chr12-51913344": ("Substitution", "p.L103M", 102, 103),
    "BTBD11-chr12-107642169": ("PrematureStop", "p.Q511*", 510, 510),
    "KLHL33-chr14-20429267": ("Substitution", "p.E395V", 394, 395),
    "MAP2-chr2-209694768": ("FrameShift", "p.L867fs", 866, 906),
    "MAP2-chr2-209694772": ("FrameShift", "p.G868fs", 867, 904),
    "PUM1-chr1-30995054": ("Substitution", "p.S296I", 295, 296),
    "SULT6B1-chr2-37171433": ("FrameShift", "p.N171fs", 170, 195),
}

# Isovar 2.5.1 fixed high-depth assembly error hijacking (openvax/isovar#845),
# recovering the full 49-aa MT-ND5 protein sequence (previously truncated by 7
# N-terminal residues at 4,533 alt reads).
ISOVAR_2_5_1_COMPARISONS = {
    "MT_ND5-chrM-12994": {
        "protein_sequence": "WDPQQMALLNANPSLTPLLGLLLATAGKSAQLGLHPWLPSAMEGPTPVS",
        "protein_sequence_mutation_start_idx": 24,
        "protein_sequence_mutation_end_idx": 25,
        "mutation_start": 24,
        "mutation_end": 25,
        "protein_supporting_reads": 4044,
        "protein_supporting_fragments": 2432,
    },
}

# Isovar 2.39.3 fixed MD-less indel left-alignment (openvax/isovar#1070),
# rescuing the 7 alt reads / 4 alt fragments supporting the KTN1 chr14:55627965
# G>GTT frameshift insertion (previously counted as ref without MD tags) and
# reconstructing LTTLIHQLQEKDKFYSLL across all 6 KTN1 transcripts.
ISOVAR_2_39_3_COMPARISONS = {
    "KTN1-chr14-55627965-G-GTT": {
        "status": "passing",
        "num_ref_reads": 1033,
        "num_alt_reads": 7,
        "num_ref_fragments": 602,
        "num_alt_fragments": 4,
        "passes_all_filters": True,
        "filter_values": {
            "has_protein_changing_predicted_effect": True,
            "has_mutant_protein_sequence_from_rna": True,
            "protein_sequence_contains_mutation": True,
            "min_num_alt_reads": True,
            "min_num_alt_fragments": True,
            "min_fraction_alt_reads": True,
            "min_fraction_alt_fragments": True,
            "max_num_ref_reads": True,
            "max_num_ref_fragments": True,
            "max_fraction_ref_reads": True,
            "max_fraction_ref_fragments": True,
            "max_num_other_reads": True,
            "max_num_other_fragments": True,
            "max_fraction_other_reads": True,
            "max_fraction_other_fragments": True,
            "min_ratio_alt_to_other_fragments": True,
        },
        "failed_filters": [],
        "protein_sequence": "LTTLIHQLQEKDKFYSLL",
        "protein_sequence_mutation_start_idx": 13,
        "protein_sequence_mutation_end_idx": 18,
        "mutation_start": 13,
        "mutation_end": 18,
        "transcript_ids": [
            "ENST00000395308",
            "ENST00000395309",
            "ENST00000395311",
            "ENST00000395314",
            "ENST00000413890",
            "ENST00000438792",
        ],
        "protein_supporting_reads": 7,
        "protein_supporting_fragments": 4,
    },
}


def records():
    return json.loads((ROOT / "checked-inventory.json").read_text())["variants"]


@lru_cache(maxsize=None)
def pinned_outcomes():
    """The pinned outcome per variant ID, parsed once for every case."""
    return {r["input"]["variant_id"]: r for r in json.loads((ROOT / "expected.json").read_text())}


@lru_cache(maxsize=None)
def deletion_label_replay():
    return json.loads((ROOT / "deletion-label-replay.json").read_text())


def pinned_rna_outcome(
    variant_id, varcode_version, *, pyensembl_version=None, isovar_version=None,
):
    """Keep historical biology, choosing the documented annotation vocabulary."""
    from importlib.metadata import version
    from packaging.version import Version

    expected = expected_current_rna_outcome(pinned_outcomes()[variant_id]["rna"])
    expected["transcript_ids"] = sorted(expected["transcript_ids"])
    if Version(varcode_version) >= Version("10.21.2"):
        for change in deletion_label_replay()["changes"]:
            if change["variant_id"] == variant_id:
                assert expected["predicted_effect"] == change["before"]
                field = "after" if Version(varcode_version) >= Version("10.21.3") else "range"
                expected["predicted_effect"] = change[field]
    if Version(varcode_version) >= Version("11") and variant_id in VARCODE11_COMPARISONS:
        kind, description, start, end = VARCODE11_COMPARISONS[variant_id]
        expected.update(predicted_effect_class=kind, predicted_effect=description,
                        predicted_effect_aa_mutation_start_offset=start,
                        predicted_effect_aa_mutation_end_offset=end)
    if (Version(varcode_version) >= Version("11.11.1")
            and variant_id in VARCODE_11_11_1_COMPARISONS):
        kind, description, start, end = VARCODE_11_11_1_COMPARISONS[variant_id]
        expected.update(predicted_effect_class=kind, predicted_effect=description,
                        predicted_effect_aa_mutation_start_offset=start,
                        predicted_effect_aa_mutation_end_offset=end)
    if (Version(varcode_version) >= Version("14.10.0")
            and variant_id in VARCODE_14_10_0_COMPARISONS):
        kind, description, start, end = VARCODE_14_10_0_COMPARISONS[variant_id]
        expected.update(predicted_effect_class=kind, predicted_effect=description,
                        predicted_effect_aa_mutation_start_offset=start,
                        predicted_effect_aa_mutation_end_offset=end)
    if pyensembl_version is None:
        pyensembl_version = version("pyensembl")
    if (Version(varcode_version) >= Version("14.10.0")
            and Version(pyensembl_version) >= Version("2.47.0")
            and variant_id in PYENSEMBL_2_47_0_VARCODE_14_10_0_COMPARISONS):
        kind, description, start, end = PYENSEMBL_2_47_0_VARCODE_14_10_0_COMPARISONS[variant_id]
        expected.update(predicted_effect_class=kind, predicted_effect=description,
                        predicted_effect_aa_mutation_start_offset=start,
                        predicted_effect_aa_mutation_end_offset=end)
    if isovar_version is None:
        isovar_version = version("isovar")
    if (Version(isovar_version) >= Version("2.5.1")
            and variant_id in ISOVAR_2_5_1_COMPARISONS):
        expected.update(ISOVAR_2_5_1_COMPARISONS[variant_id])
    if (Version(isovar_version) >= Version("2.39.3")
            and variant_id in ISOVAR_2_39_3_COMPARISONS):
        expected.update(ISOVAR_2_39_3_COMPARISONS[variant_id])
    return expected


@pytest.mark.parametrize("varcode_version,field", [
    ("10.17.3", "before"), ("10.21.1", "before"),
    ("10.21.2", "range"), ("10.21.3", "after"), ("10.22.0", "after"),
])
def test_pinned_deletion_vocabularies_preserve_every_other_field(varcode_version, field):
    for change in deletion_label_replay()["changes"]:
        expected = pinned_rna_outcome(change["variant_id"], varcode_version)
        assert expected["predicted_effect"] == change[field]
        historical = expected_current_rna_outcome(pinned_outcomes()[change["variant_id"]]["rna"])
        historical["transcript_ids"] = sorted(historical["transcript_ids"])
        assert {k: v for k, v in expected.items() if k != "predicted_effect"} == {
            k: v for k, v in historical.items() if k != "predicted_effect"}


@pytest.mark.parametrize("variant_id", sorted(VARCODE_11_11_1_COMPARISONS))
def test_restored_tie_breakers_move_only_the_reported_effect(variant_id):
    """Varcode 11.11.1 renames the position; the RNA observation is the same."""
    before = pinned_rna_outcome(variant_id, "11.11.0")
    after = pinned_rna_outcome(variant_id, "11.11.1")
    kind, description, start, end = VARCODE_11_11_1_COMPARISONS[variant_id]
    assert after["predicted_effect"] == description != before["predicted_effect"]
    assert after["predicted_effect_class"] == kind == before["predicted_effect_class"]
    assert (after["predicted_effect_aa_mutation_start_offset"],
            after["predicted_effect_aa_mutation_end_offset"]) == (start, end)
    moved = {"predicted_effect", "predicted_effect_aa_mutation_start_offset",
             "predicted_effect_aa_mutation_end_offset"}
    assert {k: v for k, v in before.items() if k not in moved} == {
        k: v for k, v in after.items() if k not in moved}


@pytest.mark.parametrize("variant_id", sorted(VARCODE_14_10_0_COMPARISONS))
def test_varcode_14_10_0_canonical_ranking_moves_only_the_reported_effect(variant_id):
    """Varcode 14.10.0 TSL/canonical ranking moves coordinates; RNA evidence is unchanged."""
    before = pinned_rna_outcome(variant_id, "14.9.0", pyensembl_version="2.46.2")
    after = pinned_rna_outcome(variant_id, "14.10.0", pyensembl_version="2.46.2")
    kind, description, start, end = VARCODE_14_10_0_COMPARISONS[variant_id]
    assert after["predicted_effect"] == description != before["predicted_effect"]
    assert after["predicted_effect_class"] == kind == before["predicted_effect_class"]
    assert (after["predicted_effect_aa_mutation_start_offset"],
            after["predicted_effect_aa_mutation_end_offset"]) == (start, end)
    moved = {"predicted_effect", "predicted_effect_aa_mutation_start_offset",
             "predicted_effect_aa_mutation_end_offset"}
    assert {k: v for k, v in before.items() if k not in moved} == {
        k: v for k, v in after.items() if k not in moved}


@pytest.mark.parametrize("variant_id", sorted(PYENSEMBL_2_47_0_VARCODE_14_10_0_COMPARISONS))
def test_pyensembl_2_47_0_ccds_ranking_moves_only_the_reported_effect(variant_id):
    """PyEnsembl 2.47.0 CCDS tags refine Varcode 14.10.0 coordinates; RNA evidence is unchanged."""
    before = pinned_rna_outcome(variant_id, "14.10.0", pyensembl_version="2.46.2")
    after = pinned_rna_outcome(variant_id, "14.10.0", pyensembl_version="2.47.0")
    kind, description, start, end = PYENSEMBL_2_47_0_VARCODE_14_10_0_COMPARISONS[variant_id]
    assert after["predicted_effect"] == description != before["predicted_effect"]
    assert after["predicted_effect_class"] == kind == before["predicted_effect_class"]
    assert (after["predicted_effect_aa_mutation_start_offset"],
            after["predicted_effect_aa_mutation_end_offset"]) == (start, end)
    moved = {"predicted_effect", "predicted_effect_aa_mutation_start_offset",
             "predicted_effect_aa_mutation_end_offset"}
    assert {k: v for k, v in before.items() if k not in moved} == {
        k: v for k, v in after.items() if k not in moved}


@pytest.fixture(scope="module")
def all_variant_reference(tmp_path_factory):
    from .osteosarc_all_helpers import reference_models

    return reference_genome(ROOT, tmp_path_factory.mktemp("all-variant-reference")), reference_models(ROOT / "reference")


def test_all_original_assets_and_inventory_membership():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    for name, checksum in manifest["files"].items():
        assert digest(ROOT / name) == checksum
    with gzip.open(ROOT / "source/variants.html.gz", "rt") as handle:
        html = handle.read()
    with gzip.open(ROOT / "source/vafs.tsv.gz", "rt") as handle:
        vafs = handle.read()
    website = variant_inventory(html, vafs)
    assert len(website) == 182
    assert sum(r["vaccine_count"] > 0 for r in website) == 44
    # The pinned inventory is exactly what the parser derives from the pinned
    # sources — every allele, candidate list and status, not merely every ID —
    # followed only by the named additional candidates.
    pinned = json.loads((ROOT / "inventory.json").read_text())["variants"]
    assert pinned[:len(website)] == json.loads(json.dumps(website))
    assert {r.get("membership") for r in pinned[len(website):]} == {"additional_candidate_report"}
    # Reference checking only adds its evidence, and can only demote a ready
    # allele to a mismatch; it never rewrites or drops an input.
    current = records()
    assert len(current) == len(pinned) == len({r["variant_id"] for r in current}) == 184
    for before, after in zip(pinned, current):
        assert set(after) - set(before) <= {"reference_check", "observed_reference"}
        assert {k: after[k] for k in before if k != "input_status"} == {
            k: v for k, v in before.items() if k != "input_status"}
        assert after["input_status"] in {before["input_status"], "reference_mismatch"}
    assert Counter(r["input_status"] for r in current) == {
        "ready": 174, "non_literal_allele": 7, "missing_literal_allele": 3}
    assert {"GRCh38:" + key for key in panel()[1].allele_key} <= {r.get("allele_key") for r in current}
    assert all(r["observed_reference"] == r["ref"] for r in current if r["input_status"] == "ready")


def test_pinned_run_matches_its_source_receipts():
    """A verified source manifest must describe the run that made the outcomes."""
    run = json.loads((ROOT / "run.json").read_text())
    receipt = json.loads((ROOT / "source/bam.receipt.json").read_text())
    assert run["bam_sha256"] == receipt["sha256"]
    assert run["inventory_sha256"] == digest(ROOT / "checked-inventory.json")
    assert run["reference_sha256"] == digest(ROOT / "reference/manifest.json")
    for outcome in pinned_outcomes().values():
        if outcome["rna"] is not None:
            assert outcome["isovar_version"] == run["isovar_version"]
            assert outcome["collection_policy"] == run["collection_policy"]


@pytest.mark.parametrize("entry", [r for r in records() if r["input_status"] != "ready"], ids=lambda r: r["variant_id"])
def test_incomplete_alleles_have_no_invented_rna_outcome(entry):
    expected = pinned_outcomes()[entry["variant_id"]]
    assert expected["status"] == entry["input_status"]
    assert expected["rna"] is None
    assert "allele_key" not in entry


@pytest.mark.parametrize("strand", ["+", "-"])
@pytest.mark.parametrize("exons", [[(101, 110)], [(101, 105), (201, 210)]], ids=["one-exon", "spliced"])
def test_the_translation_oracle_places_edits_by_varcodes_convention(strand, exons):
    """Independent of the corpus, which has no insertion that reaches protein.

    Varcode anchors an insertion on the base before it, so ``G>GTT`` at 105
    inserts between 105 and 106; in transcript order that is after the
    earlier of the two. Substitutions start at their own base.
    """
    from varcode import Variant
    from .osteosarc_all_helpers import edit_offset
    from .osteosarc_helpers import transcript_offset

    def at(position):
        return transcript_offset(exons, strand, position)

    insertion = Variant("1", 104, "G", "GTT", genome=None)
    substitution = Variant("1", 104, "G", "T", genome=None)
    deletion = Variant("1", 103, "GAC", "G", genome=None)

    assert edit_offset(exons, strand, insertion) == max(at(104), at(105))
    assert edit_offset(exons, strand, substitution) == at(104)
    assert edit_offset(exons, strand, deletion) == min(at(104), at(105))
    assert at(105) - at(104) == (1 if strand == "+" else -1)


@pytest.mark.isovar
@pytest.mark.parametrize("entry", [r for r in records() if r["input_status"] == "ready"], ids=lambda r: r["variant_id"])
def test_every_literal_allele_has_a_checked_rna_and_consumer_outcome(entry, all_variant_reference, tmp_path):
    import isovar
    import pysam
    from importlib.metadata import version
    from mhctools import RandomBindingPredictor
    from topiary import (
        TopiaryPredictor, fragments_from_variants,
        read_fragments, read_tsv, write_fragments, TopiaryResult,
    )
    from .osteosarc_all_helpers import strip_isovar_1105_provenance, validate_rna_protein
    from .test_api_consistency import ISOVAR_RESULT_PATHS

    genome, models = all_variant_reference
    variant = audit_variant(entry, genome)
    bam_path = sid_read("osteosarc_all_variants/source/t2-all-variant-regions.bam")
    options = dict(read_collector=isovar.ReadCollector(**POLICY),
                   protein_sequence_creator=isovar.ProteinSequenceCreator(
                       protein_context_peptide_length=25, variant_sequence_assembly=True))
    with pysam.AlignmentFile(bam_path) as bam:
        result, = isovar.run_isovar([variant], bam, **options)
    describe, adapt = ISOVAR_RESULT_PATHS
    observed = describe(result)
    diagnostic_fragment = adapt(result)
    assert bool(diagnostic_fragment) == bool(observed["protein_sequence"])
    if diagnostic_fragment is not None:
        assert diagnostic_fragment.sequence == observed["protein_sequence"]
        assert diagnostic_fragment.target_intervals == [(observed["mutation_start"], observed["mutation_end"])]
        assert diagnostic_fragment.n_rna_alt_reads == observed["num_alt_reads"]
        assert diagnostic_fragment.n_rna_alt_fragments == observed["num_alt_fragments"]
        assert diagnostic_fragment.transcript_id == min(observed["transcript_ids"], default=None)
    # Pinned counts are evidence produced by one Isovar release. A different
    # installed release can legitimately change them; say so rather than
    # letting an upstream change read as a Topiary regression.
    run = json.loads((ROOT / "run.json").read_text())
    pinned = pinned_rna_outcome(entry["variant_id"], version("varcode"))
    assert strip_isovar_1105_provenance(observed) == pinned, (
        f"Differs from the outcome pinned with Isovar {run['isovar_version']} (installed "
        f"{isovar.__version__}, Varcode {version('varcode')}). If the installed release changed this evidence, re-run the "
        "audit and re-pin; otherwise Topiary regressed.")
    if entry["variant_id"] in VARCODE11_COMPARISONS:
        from varcode import get_effect_candidates
        candidates = get_effect_candidates(result.predicted_effect)
        assert len(candidates) > 1
        assert any(type(candidate.effect).__name__ == "Unresolved" for candidate in candidates)
    validate_rna_protein(result, models)
    # Both doors receive the SAME policy, including the normal result filters.
    with pysam.AlignmentFile(bam_path) as bam:
        fragments = fragments_from_variants([variant], bam, **options)
    adapted = diagnostic_fragment if observed["status"] == "passing" else None
    assert bool(fragments) == (adapted is not None) == (observed["status"] == "passing")
    if not fragments:
        assert observed["failed_filters"] or observed["protein_sequence"] is None
        return
    fragment, = fragments
    assert fragment.sequence == adapted.sequence == observed["protein_sequence"]
    assert fragment.target_intervals == adapted.target_intervals
    assert fragment.n_rna_alt_reads == observed["num_alt_reads"]
    assert fragment.n_rna_alt_fragments == observed["num_alt_fragments"]
    saved = tmp_path / "fragment.tsv"
    write_fragments(fragments, saved)
    restored, = read_fragments(saved)
    assert restored.to_dict() == fragment.to_dict()
    # Synthetic numbers test transport/selection, never binding accuracy.
    predictor = TopiaryPredictor(models=RandomBindingPredictor(
        alleles=["HLA-A*01:01"], default_peptide_lengths=[9]), only_novel_epitopes=True)
    frame = predictor.predict_from_fragments([restored])
    assert len(frame) > 0
    check_mutation_windows(frame, [restored])
    output = tmp_path / "predictions.tsv"
    TopiaryResult(frame).to_tsv(output)
    reread = read_tsv(output)
    pd.testing.assert_series_equal(reread.df.peptide.reset_index(drop=True), frame.peptide.reset_index(drop=True))
    assert set(reread.filter_by("n_rna_alt_reads >= 1").df.peptide) == set(frame.peptide)
    assert len(reread.filter_by("n_rna_alt_reads > 1000000")) == 0
