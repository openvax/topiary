"""Offline regressions for resolved #347 Osteosarc alleles and the #403 openvax-v1 T2 panel.

Complements ``tests/test_osteosarc_all_variants.py`` without altering its
full-depth T2 audit baseline:

- Exercises all ten originally incomplete catalogue entries from #347 against
  ``osteosarc.CORRECTIONS`` and ``openvax-v1``'s allele-balanced T2 RNA BAMs.
- Cross-checks all 174 ready audit loci against ``openvax-v1``'s template-complete,
  allele-balanced per-locus T2 RNA BAMs (#403), asserting exact parity with
  full-depth biological outcomes outside the eight documented downsampling-cap
  effects (where capping ref/alt/other depth alters VAF, alt:other ratios, or
  assembly reach).
"""

from importlib.metadata import version

import pytest

from .sid_data import SHARED_BUNDLE, T2_PANEL_PREFIX, sid_data_root, sid_t2_panel_read
from .test_osteosarc_all_variants import pinned_rna_outcome, records

ROOT = sid_data_root("osteosarc_all_variants")

# Seven #347 placeholder/missing entries resolved to literal GRCh38 alleles in
# osteosarc.CORRECTIONS with allele-balanced T2 RNA BAMs in openvax-v1.
RESOLVED_347_T2_CASES = (
    # (old_id, panel_id, chrom, pos, ref_len, alt_len, expected_bam_reads, expected_effect_class)
    ("CABLES1-chr18-23135500", "CABLES1-chr18-23135764", "chr18", 23135764, 1, 7, 4, "Insertion"),
    ("CCDC40-chr17-80058951", "CCDC40-chr17-80090148", "chr17", 80090148, 1, 33, 3, "FrameShift"),
    ("COL3A1-Splice", "COL3A1-Splice", "chr2", 189010889, 738, 1, 4, "Unresolved"),
    ("DCHS2-chr4-154322488", "DCHS2-chr4-154323273", "chr4", 154323273, 62, 60, 0, "Unresolved"),
    ("FAM157A-p_W70_Q71ins_14", "FAM157A-p_W70_Q71ins_14", "chr3", 198153259, 1, 43, 4, "NoncodingTranscript"),
    ("GAPVD1-chr9-125299105", "GAPVD1-chr9-125301980", "chr9", 125301980, 6, 5, 4, "FrameShift"),
    ("GOLGA6L2-chr15-23441121", "GOLGA6L2-chr15-23440197", "chr15", 23440197, 1, 121, 7, "Insertion"),
)

# Extra candidate indels whose openvax-v1 panel member names omit the REF-ALT suffix.
PANEL_ID_OVERRIDES = {
    "ACSL6-chr5-131988563-G-GTA": "ACSL6-chr5-131988563",
    "KTN1-chr14-55627965-G-GTT": "KTN1-chr14-55627965",
}

# Eight ready loci where openvax-v1's allele-balanced depth caps (~10 ref /
# ~20 alt / ~2-5 other) legitimately alter filter flags, status, or N-terminal
# assembly reach relative to the full-depth T2 BAM (55,610 reads).
EXPECTED_PANEL_CAP_DIFFS = {
    # 19 alt -> 2 alt triggers min_num_alt_reads under the cap.
    "ANKRD20A8P-chr2-94813391": {
        "failed_filters": [
            "has_mutant_protein_sequence_from_rna",
            "has_protein_changing_predicted_effect",
            "min_num_alt_reads",
            "protein_sequence_contains_mutation",
        ],
    },
    # Capping ref from 664 -> 12 inflates apparent VAF so min_fraction_alt_* clears.
    "COL4A2-chr13-110449715": {
        "failed_filters": [
            "has_mutant_protein_sequence_from_rna",
            "min_num_alt_fragments",
            "min_num_alt_reads",
            "protein_sequence_contains_mutation",
        ],
    },
    # 3 alt -> 0 alt under the cap moves status from no_protein_sequence to no_alt_reads.
    "FCGBP-chr19-39879706": {
        "status": "no_alt_reads",
        "failed_filters": [
            "has_mutant_protein_sequence_from_rna",
            "min_fraction_alt_fragments",
            "min_fraction_alt_reads",
            "min_num_alt_fragments",
            "min_num_alt_reads",
            "min_ratio_alt_to_other_fragments",
            "protein_sequence_contains_mutation",
        ],
    },
    # Real T2 fails min_ratio_alt_to_other_fragments (89 alt / 35 other);
    # capping to 22 alt / 2 other flips status from filtered to passing.
    "H1_2-chr6-26055824": {
        "status": "passing",
        "failed_filters": [],
    },
    # Capping ref from 884 -> 11 inflates apparent VAF so min_fraction_alt_* clears.
    "ITGB1-chr10-32911945": {
        "failed_filters": [
            "has_mutant_protein_sequence_from_rna",
            "min_num_alt_fragments",
            "min_num_alt_reads",
            "min_ratio_alt_to_other_fragments",
            "protein_sequence_contains_mutation",
        ],
    },
    # Capping ref from 384 -> 11 inflates apparent VAF so min_fraction_alt_* clears.
    "LRBA-chr4-151014497": {
        "failed_filters": [
            "has_mutant_protein_sequence_from_rna",
            "min_num_alt_fragments",
            "min_num_alt_reads",
            "protein_sequence_contains_mutation",
        ],
    },
    # Capping 2,725 alt -> 27 alt shortens assembled N-terminal context by 2 aa.
    "MT_ND5-chrM-12994": {
        "protein_sequence": "NANPSLTPLLGLLLATAGKSAQLGLHPWLPSAMEGPTPVS",
        "mutation_start": 15,
        "mutation_end": 16,
    },
    # Real T2 fails min_ratio_alt_to_other_fragments (19 alt / 13 other);
    # capping to 17 alt / 5 other flips status from filtered to passing.
    "RNF213-chr17-80327830": {
        "status": "passing",
        "failed_filters": [],
    },
}


def _resolved_alleles_from_osteosarc():
    """Extract verified GRCh38 literal alleles and resolution metadata from osteosarc.CORRECTIONS."""
    import osteosarc

    alleles = {}
    resolutions = {}
    correction_ids = {corr.id for corr in osteosarc.CORRECTIONS}
    for corr in osteosarc.CORRECTIONS:
        all_changes = list(corr.changes)
        for alt_group in corr.alternatives:
            all_changes.extend(alt_group)
        for change in all_changes:
            if change.source != "source_variants":
                continue
            vid = change.match.get("id") or change.match.get("variant_id")
            if not vid:
                continue
            payload = change.set
            if all(k in payload for k in ("chr", "pos", "ref", "alt")):
                alleles[vid] = (
                    payload["chr"],
                    int(payload["pos"]),
                    payload["ref"],
                    payload["alt"],
                )
            elif "allele_resolution" in payload:
                res = payload["allele_resolution"]
                resolutions[vid] = res
                if "allele" in res:
                    a = res["allele"]
                    alleles[vid] = (a["chrom"], int(a["pos"]), a["ref"], a["alt"])
    return alleles, resolutions, correction_ids


@pytest.mark.osteosarc
def test_all_ten_incomplete_catalog_entries_are_adjudicated_in_osteosarc():
    """Every #347 incomplete entry has verified resolution or explicit caveat in osteosarc."""
    alleles, resolutions, correction_ids = _resolved_alleles_from_osteosarc()

    # 1-7: Verified literal GRCh38 alleles with T2 RNA BAMs in openvax-v1.
    for old_id, _panel_id, chrom, pos, ref_len, alt_len, _reads, _eff in RESOLVED_347_T2_CASES:
        assert old_id in alleles, f"Missing osteosarc resolution for {old_id}"
        got_chrom, got_pos, got_ref, got_alt = alleles[old_id]
        assert (got_chrom, got_pos, len(got_ref), len(got_alt)) == (chrom, pos, ref_len, alt_len)
    assert "fam157a-withdrawn-protein" in correction_ids

    # 8: USH2A-chr1-215560752 adjudicated as transposed-digit duplicate of chr1:215650752.
    assert "ush2a-transposed-duplicate" in correction_ids

    # 9: OTUD4-p_A153del has CeGaT normal-DNA call with explicit non-somatic/Natera caveat.
    assert alleles["OTUD4-p_A153del"] == ("chr4", 145155970, "TCAG", "T")
    otud4_res = resolutions["OTUD4-p_A153del"]
    assert otud4_res["original_natera_report"] == "unavailable"
    assert otud4_res["somatic_status"] == "not_established"

    # 10: MUC3A-chr7-100953130 stays explicitly unresolved on GRCh38 (chain gap).
    assert "MUC3A-chr7-100953130" not in alleles
    assert resolutions["MUC3A-chr7-100953130"]["status"] == "unresolved_grch38_placement"


@pytest.mark.osteosarc
def test_resolved_347_alleles_have_indexed_t2_panel_bams():
    """All seven newly resolved #347 loci and USH2A are present as indexed T2 BAMs in openvax-v1."""
    import pysam

    for _old_id, panel_id, _chrom, _pos, _rlen, _alen, expected_reads, _eff in RESOLVED_347_T2_CASES:
        bam_path = sid_t2_panel_read(panel_id)
        assert bam_path.is_file()
        with pysam.AlignmentFile(bam_path) as bam:
            assert bam.has_index()
            assert bam.count() == expected_reads

    ush2a_bam = sid_t2_panel_read("USH2A-chr1-215650752")
    assert ush2a_bam.is_file()
    with pysam.AlignmentFile(ush2a_bam) as bam:
        assert bam.has_index()
        assert bam.count() == 0


@pytest.mark.parametrize(
    "old_id,panel_id,chrom,pos,ref_len,alt_len,expected_reads,expected_effect_class",
    RESOLVED_347_T2_CASES,
    ids=[case[1] for case in RESOLVED_347_T2_CASES],
)
def test_resolved_347_alleles_end_to_end_rna_and_varcode_outcomes(
    old_id, panel_id, chrom, pos, ref_len, alt_len, expected_reads, expected_effect_class
):
    """Run each resolved #347 allele offline through varcode, isovar, and Topiary on T2 RNA."""
    import isovar
    from pyensembl import ensembl_grch38
    import pysam
    from varcode import Variant

    from scripts.osteosarc_rna_overlay import POLICY
    from scripts.osteosarc_variant_audit import ensembl_contig
    from topiary import describe_isovar_result, fragments_from_variants

    alleles, _resolutions, _ids = _resolved_alleles_from_osteosarc()
    got_chrom, got_pos, got_ref, got_alt = alleles[old_id]
    assert (got_chrom, got_pos, len(got_ref), len(got_alt)) == (chrom, pos, ref_len, alt_len)

    variant = Variant(ensembl_contig(got_chrom), got_pos, got_ref, got_alt, genome=ensembl_grch38)
    bam_path = sid_t2_panel_read(panel_id)
    options = dict(
        read_collector=isovar.ReadCollector(**POLICY),
        protein_sequence_creator=isovar.ProteinSequenceCreator(
            protein_context_peptide_length=25,
            variant_sequence_assembly=True,
        ),
    )
    with pysam.AlignmentFile(bam_path) as bam:
        assert bam.count() == expected_reads
        result, = isovar.run_isovar([variant], bam, **options)
    observed = describe_isovar_result(result)
    assert observed["predicted_effect_class"] == expected_effect_class
    assert observed["status"] == "no_usable_reads"
    assert observed["num_alt_reads"] == 0
    assert observed["num_alt_fragments"] == 0
    assert observed["protein_sequence"] is None

    with pysam.AlignmentFile(bam_path) as bam:
        fragments = fragments_from_variants([variant], bam, **options)
    assert fragments == []


@pytest.mark.osteosarc
@pytest.mark.isovar
def test_t2_allele_balanced_panel_covers_all_174_ready_audit_loci(tmp_path):
    """Cross-check all 174 ready audit loci against openvax-v1's allele-balanced T2 BAMs (#403)."""
    import isovar
    import osteosarc
    import pysam

    from scripts.osteosarc_rna_overlay import POLICY
    from scripts.osteosarc_variant_audit import audit_variant, reference_genome
    from topiary import describe_isovar_result, fragments_from_variants
    from .osteosarc_all_helpers import strip_isovar_1105_provenance

    ready_entries = [r for r in records() if r["input_status"] == "ready"]
    assert len(ready_entries) == 174

    bundle_members = set(osteosarc.list_bundle(SHARED_BUNDLE))
    genome = reference_genome(ROOT, tmp_path / "compact-ref")
    varcode_ver = version("varcode")
    options = dict(
        read_collector=isovar.ReadCollector(**POLICY),
        protein_sequence_creator=isovar.ProteinSequenceCreator(
            protein_context_peptide_length=25,
            variant_sequence_assembly=True,
        ),
    )

    passing_checked = 0
    cap_diffs_seen = set()
    compare_fields = (
        "status",
        "failed_filters",
        "predicted_effect_class",
        "predicted_effect",
        "protein_sequence",
        "mutation_start",
        "mutation_end",
    )

    for entry in ready_entries:
        vid = entry["variant_id"]
        panel_id = PANEL_ID_OVERRIDES.get(vid, vid)
        assert (T2_PANEL_PREFIX + panel_id) in bundle_members, f"Missing openvax-v1 T2 panel member for {vid}"

        bam_path = sid_t2_panel_read(panel_id)
        variant = audit_variant(entry, genome)
        with pysam.AlignmentFile(bam_path) as bam:
            result, = isovar.run_isovar([variant], bam, **options)
        observed = strip_isovar_1105_provenance(describe_isovar_result(result))
        pinned = pinned_rna_outcome(vid, varcode_ver)

        if vid in EXPECTED_PANEL_CAP_DIFFS:
            cap_diffs_seen.add(vid)
            expected_override = EXPECTED_PANEL_CAP_DIFFS[vid]
            for field in compare_fields:
                target_val = expected_override.get(field, pinned[field])
                assert observed[field] == target_val, (
                    f"{vid} field {field!r}: got {observed[field]!r}, expected {target_val!r}"
                )
        else:
            for field in compare_fields:
                assert observed[field] == pinned[field], (
                    f"{vid} field {field!r} diverged under openvax-v1 panel: "
                    f"got {observed[field]!r}, pinned full-depth {pinned[field]!r}"
                )

        if observed["status"] == "passing":
            passing_checked += 1
            with pysam.AlignmentFile(bam_path) as bam:
                fragments = fragments_from_variants([variant], bam, **options)
            assert len(fragments) == 1
            frag = fragments[0]
            assert frag.sequence == observed["protein_sequence"]
            assert frag.target_intervals == [(observed["mutation_start"], observed["mutation_end"])]
            assert frag.n_rna_alt_reads == observed["num_alt_reads"]
            assert frag.n_rna_alt_fragments == observed["num_alt_fragments"]

    assert cap_diffs_seen == set(EXPECTED_PANEL_CAP_DIFFS)
    assert passing_checked > 0
