"""Sequence comparisons never impute a control genotype or change the baseline."""

from pathlib import Path

import pytest
from varcode import GermlineContext, Variant, parse_symbolic_alt

from topiary import compare_normal_dna, load_normal_dna_calls
from .test_cli_variant_context_and_nearest_self import _write_vcf


def allele(position, ref, alt):
    return Variant("1", position, ref, alt, genome=81)


def reference(sequence):
    return lambda contig, start, end: sequence[start - 1:end]


def test_repeat_shift_preserves_original_alleles_and_limits():
    tumor = allele(1, "CA", "C")
    normal = allele(4, "AA", "A")
    germline = GermlineContext.from_variants([normal])
    options = dict(sequence_provider=reference("CAAAAG"))
    result = compare_normal_dna(tumor, germline, **options)
    assert result["status"] == "equivalent"
    assert result["comparisons"][0]["exact_overlap"] is False
    assert result["calls"][0]["variant_original_start"] == 4
    assert result["calls"][0]["variant_original_ref"] == "AA"
    assert tumor.original_start == 1 and tuple(germline) == (normal,)

    result = compare_normal_dna(tumor, germline, flank=0, **options)
    assert (result["status"], result["reason"]) == ("unassessed", "no_local_calls")
    result = compare_normal_dna(tumor, germline, sequence_provider=reference(""))
    assert result["status"] == "unresolved"
    assert "Missing reference" in result["reason"]
    result = compare_normal_dna(tumor, GermlineContext.from_variants([allele(4, "AA", "")]), **options)
    assert result["status"] == "different"
    result = compare_normal_dna(tumor, GermlineContext.from_variants([tumor]), **options)
    assert result["comparisons"][0]["exact_overlap"] is True


@pytest.mark.parametrize("genotype, status", [
    ("0|1:2", "equivalent"), ("1|0:2", "different"),
    ("0/1:.", "unresolved"), ("0|1:3", "unresolved"),
])
def test_only_established_cis_edits_compose(tmp_path: Path, genotype, status):
    path = _write_vcf(tmp_path / "control.vcf", [
        "1\t2\ta\tC\tT\t.\tPASS\t.\tGT:PS\t0|1:2",
        f"1\t3\tb\tG\tA\t.\tPASS\t.\tGT:PS\t{genotype}",
    ], sample="N")
    tumor = allele(2, "CG", "TA")
    normal = load_normal_dna_calls(path, near_variants=[tumor])
    result = compare_normal_dna(tumor, normal, sequence_provider=reference("ACGT"))
    assert result["status"] == status
    matches = [r["normal_indices"] for r in result["comparisons"] if r["status"] == "equivalent"]
    assert matches == ([[0, 1]] if status == "equivalent" else [])
    if status == "unresolved":
        assert result["reason"] == "phase_unknown"


def test_no_call_does_not_confirm_shared_sequence(tmp_path):
    path = _write_vcf(tmp_path / "normal.vcf", [
        "1\t2\tref\tC\tT\t.\tPASS\t.\tGT\t0/0",
        "1\t3\tmissing\tG\tA\t.\tPASS\t.\tGT\t./.",
    ], sample="N")
    tumor = allele(2, "C", "T")
    normal = load_normal_dna_calls(path, near_variants=[tumor])
    result = compare_normal_dna(tumor, normal, sequence_provider=reference("ACGT"))
    assert result["status"] == "unassessed"
    assert result["reason"] == "no_called_alternate"
    assert not result["comparisons"]
    assert [call["sources"][0]["metadata"]["id"] for call in result["calls"]] == ["ref", "missing"]


def test_normal_dna_audit_keeps_its_loading_window_and_sample(tmp_path):
    path = _write_vcf(tmp_path / "normal.vcf", [
        "1\t2\tlocal\tC\tT\t.\tPASS\t.\tGT\t0/0",
        "1\t4\tdistant\tT\tA\t.\tPASS\t.\tGT\t0/1",
    ], sample="N")
    tumor = allele(2, "C", "T")
    context = load_normal_dna_calls(path, near_variants=[tumor], window_bp=1)
    assert [v.start for v in context] == [2]
    result = compare_normal_dna(tumor, context, sequence_provider=reference("ACGT"))
    assert (result["sample"], result["flank"], result["reason"]) == ("N", 1, "no_called_alternate")
    with pytest.raises(ValueError, match="Unknown normal sample"):
        load_normal_dna_calls(path, near_variants=[tumor], sample="missing")


def test_repeated_normal_edit_only_uses_records_on_the_supported_copy(tmp_path):
    path = _write_vcf(tmp_path / "normal.vcf", [
        "1\t2\tref\tC\tT\t.\tPASS\t.\tGT:PS\t0|0:2",
        "1\t2\ta\tC\tT\t.\tPASS\t.\tGT:PS\t0|1:2",
        "1\t2\ta2\tC\tT\t.\tPASS\t.\tGT:PS\t0|1:2",
        "1\t3\tb\tG\tA\t.\tPASS\t.\tGT:PS\t0|1:2",
    ], sample="N")
    tumor = allele(2, "CG", "TA")
    normal = load_normal_dna_calls(path, near_variants=[tumor])
    result = compare_normal_dna(tumor, normal, sequence_provider=reference("ACGT"))
    assert result["status"] == "equivalent"
    assert [call["sources"][0]["metadata"]["id"] for call in result["calls"]] == ["ref", "a", "a2", "b"]
    assert [c["normal_indices"] for c in result["comparisons"] if c["status"] == "equivalent"] == [[1, 2, 3]]


def test_repeated_normalized_edit_still_checks_each_original_reference(tmp_path):
    path = _write_vcf(tmp_path / "normal.vcf", [
        "1\t2\ta\tC\tT\t.\tPASS\t.\tGT:PS\t0|1:2",
        "1\t2\tbad\tCA\tTA\t.\tPASS\t.\tGT:PS\t0|1:2",
        "1\t3\tb\tG\tA\t.\tPASS\t.\tGT:PS\t0|1:2",
    ], sample="N")
    tumor = allele(2, "CG", "TA")
    normal = load_normal_dna_calls(path, near_variants=[tumor])
    result = compare_normal_dna(tumor, normal, sequence_provider=reference("ACGT"))
    assert result["status"] == "unresolved"
    assert "REF mismatch" in result["reason"]


def test_tandem_placement_and_bounded_replay():
    def duplication(tag, end=5):
        return parse_symbolic_alt("1", 2, "A", tag, {"END": end}, genome=81)

    insertion = allele(5, "", "GTC")
    normal = GermlineContext.from_variants([insertion])
    options = dict(sequence_provider=reference("AAGTCGTTAACC"))
    assert compare_normal_dna(duplication("<DUP:TANDEM>"), normal, **options)["status"] == "equivalent"
    result = compare_normal_dna(duplication("<DUP>"), normal, **options)
    assert result["status"] == "unresolved"
    assert "tandem" in result["reason"]

    def forbidden(*args):
        pytest.fail("no sequence should be acquired beyond a budget")

    giant = duplication("<DUP:TANDEM>", 60_000_000)
    assert compare_normal_dna(giant, normal, sequence_provider=forbidden)["reason"] == "span_limit"
    many = GermlineContext.from_variants([insertion, allele(4, "T", "A")])
    result = compare_normal_dna(insertion, many, sequence_provider=forbidden, max_candidates=1)
    assert (result["status"], result["reason"]) == ("unassessed", "candidate_limit")
    result = compare_normal_dna(insertion, GermlineContext.from_variants([giant]),
                                sequence_provider=forbidden)
    assert (result["status"], result["reason"]) == ("unassessed", "span_limit")


def test_phased_tumor_pair_matches_one_normal_substitution(tmp_path):
    from varcode import VCFPhaseResolver, load_vcf
    from topiary import VariantReport, fragments_from_variants
    from .test_cli_variant_context_and_nearest_self import _make_synthetic_genome

    genome = _make_synthetic_genome(tmp_path)
    path = _write_vcf(tmp_path / "tumor.vcf", [
        "1\t124\ta\tG\tA\t.\tPASS\t.\tGT:PS\t0|1:124",
        "1\t125\tb\tC\tT\t.\tPASS\t.\tGT:PS\t0|1:124",
    ])
    calls = load_vcf(path, genome=genome)
    germline = GermlineContext.from_variants([Variant("1", 124, "GC", "AT", genome=genome)])
    for resolver, expected in [(None, "unresolved"), (VCFPhaseResolver(calls, "TUMOR"), "equivalent")]:
        report = VariantReport(normal_dna=germline)
        fragments_from_variants(calls, phase_resolver=resolver, variant_report=report)
        rows = list(report.rows())
        assert [row["normal_dna_status"] for row in rows] == [expected, expected]
        if resolver:
            assert rows[0]["fragment_ids"] == rows[1]["fragment_ids"]
            group = rows[0]["normal_dna"]["comparisons"][-1]["tumor_group"]
            assert [call["variant_start"] for call in group] == [124, 125]


def test_normal_dna_api_example():
    doc = (Path(__file__).parents[1] / "docs/api.md").read_text()
    snippet = doc.split("### Matched-normal DNA", 1)[1].split("```python\n", 1)[1].split("```", 1)[0]
    exec(snippet, {})


def test_normal_dna_requires_named_control_for_multiple_samples(tmp_path):
    path = tmp_path / "multiple.vcf"
    path.write_text(
        "##fileformat=VCFv4.2\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA\tB\n"
        "1\t2\tsite\tC\tT,G\t.\tPASS\t.\tGT\t0/1\t0/2\n"
    )
    reference_dna = reference("ACGT")
    variant = allele(2, "C", "T")
    for sample, expected in [(None, "unassessed"), ("A", "equivalent"), ("B", "different")]:
        normal = load_normal_dna_calls(path, near_variants=[variant], sample=sample)
        result = compare_normal_dna(variant, normal, sequence_provider=reference_dna)
        assert result["status"] == expected
        if sample is None:
            assert result["reason"] == "ambiguous_normal_sample"


def test_compare_normal_dna_requires_a_control_and_report():
    from topiary.cli.args import arg_parser, predict_epitopes_from_args

    for options in (["--germline-vcf", "normal.vcf"], ["--output-variants", "variants.tsv"]):
        args = arg_parser.parse_args([
            "--vcf", "tumor.vcf", "--output-fragments", "products.tsv",
            "--compare-normal-dna", *options,
        ])
        with pytest.raises(ValueError, match="requires --output-variants and --germline-vcf"):
            predict_epitopes_from_args(args)


def test_cli_reads_normal_symbolic_alleles_separately_from_baseline(tmp_path):
    import csv
    import json
    from topiary.cli.script import main

    header = (
        "##fileformat=VCFv4.2\n##reference=GRCh37\n"
        '##INFO=<ID=END,Number=1,Type=Integer,Description="End">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
    )
    tumor, normal, fasta, output = (tmp_path / name for name in
                                    ("t.vcf", "n.vcf", "ref.fa", "calls.tsv"))
    tumor.write_text(header + "1\t11\tt\tC\tCGTC\t.\tPASS\t.\n")
    normal.write_text(header + "1\t8\tn\tA\t<DUP:TANDEM>\t.\tPASS\tEND=11\n")
    fasta.write_text(">1\nCAAAAGAAGTCACGT\n")
    with pytest.warns(UserWarning) as seen:
        assert main([
            "--vcf", str(tumor), "--germline-vcf", str(normal), "--genome-fasta", str(fasta),
            "--compare-normal-dna", "--output-variants", str(output),
        ]) == 0
    assert all("symbolic" in str(w.message) or "Limiting the germline" in str(w.message) for w in seen)
    with output.open() as stream:
        row, = csv.DictReader(stream, delimiter="\t")
    assert row["normal_dna_status"] == "equivalent"
    assert json.loads(row["normal_dna"])["calls"][0]["sv_type"] == "DUP"
    assert row["fragment_count"] == "0"


def test_variant_report_preserves_long_cis_neighbors_and_ignores_distant_variants(tmp_path):
    """VariantReport passes cis partners spanning enclosing normal alleles and ignores distant calls (#930)."""
    from varcode import VCFPhaseResolver, load_vcf
    from topiary import VariantReport

    # 300-bp reference DNA; two phased tumor variants at pos 100 (120-bp DEL, 100..219)
    # and pos 225 (SNV, C>G) compose identically to a single normal allele spanning 100..225.
    ref_seq = "A" * 99 + ("A" + "C" * 119) + "TTTTT" + "C" + "G" * 74
    ref_provider = reference(ref_seq)
    normal_ref = ref_seq[99:225]  # 1-based 100..225 (len 126)
    normal_alt = "A" + "TTTTT" + "G"  # deletion of 101..219 + C>G at 225

    tumor_vcf = _write_vcf(
        tmp_path / "tumor_long_cis.vcf",
        [
            f"1\t100\tv_del\t{ref_seq[99:219]}\tA\t.\tPASS\t.\tGT:PS\t0|1:100",
            "1\t225\tv_snv\tC\tG\t.\tPASS\t.\tGT:PS\t0|1:100",
        ],
        sample="T",
    )
    normal_vcf = _write_vcf(
        tmp_path / "normal_long_cis.vcf",
        [f"1\t100\tn_comb\t{normal_ref}\t{normal_alt}\t.\tPASS\t.\tGT\t0/1"],
        sample="N",
    )
    tumor_calls = load_vcf(tumor_vcf, genome=81)
    v_del, v_snv = list(tumor_calls)
    phase = VCFPhaseResolver(tumor_calls, sample="T")
    germline = load_normal_dna_calls(normal_vcf, near_variants=[v_del, v_snv], sample="N")

    # Direct compare_normal_dna with 70 distant variants on the same contig must not trip candidate_limit.
    distant = [allele(1000 + i, "A", "T") for i in range(70)]
    direct_del = compare_normal_dna(
        v_del, germline, sequence_provider=ref_provider,
        tumor_neighbors=[v_snv, *distant], phase_resolver=phase,
    )
    direct_snv = compare_normal_dna(
        v_snv, germline, sequence_provider=ref_provider,
        tumor_neighbors=[v_del, *distant], phase_resolver=phase,
    )
    assert direct_del["status"] == "equivalent"
    assert direct_snv["status"] == "equivalent"

    # VariantReport must agree with direct compare_normal_dna for both variants.
    report = VariantReport(normal_dna=germline, sequence_provider=ref_provider)
    report.start(tumor_calls, phase_resolver=phase)
    statuses = {row["variant_start"]: row["normal_dna_status"] for row in report.rows()}
    assert statuses == {v_del.start: "equivalent", v_snv.start: "equivalent"}

    # Two phased SNVs > 100 bp apart (pos 100 and pos 250) inside one enclosing normal allele (100..250).
    ref_seq2 = "A" * 99 + "C" + "T" * 149 + "G" + "A" * 50
    normal_ref2 = ref_seq2[99:250]  # 1-based 100..250
    normal_alt2 = "A" + "T" * 149 + "C"
    tumor_vcf2 = _write_vcf(
        tmp_path / "tumor_two_snvs.vcf",
        [
            "1\t100\ts1\tC\tA\t.\tPASS\t.\tGT:PS\t0|1:100",
            "1\t250\ts2\tG\tC\t.\tPASS\t.\tGT:PS\t0|1:100",
        ],
        sample="T",
    )
    normal_vcf2 = _write_vcf(
        tmp_path / "normal_two_snvs.vcf",
        [f"1\t100\tn2\t{normal_ref2}\t{normal_alt2}\t.\tPASS\t.\tGT\t0/1"],
        sample="N",
    )
    tumor_calls2 = load_vcf(tumor_vcf2, genome=81)
    phase2 = VCFPhaseResolver(tumor_calls2, sample="T")
    germline2 = load_normal_dna_calls(normal_vcf2, near_variants=list(tumor_calls2), sample="N")
    report2 = VariantReport(normal_dna=germline2, sequence_provider=reference(ref_seq2))
    report2.start(tumor_calls2, phase_resolver=phase2)
    statuses2 = {row["variant_start"]: row["normal_dna_status"] for row in report2.rows()}
    assert statuses2 == {100: "equivalent", 250: "equivalent"}
