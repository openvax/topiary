"""End-to-end CLI tests for unified target-space modes (#708)."""

from __future__ import annotations

from pathlib import Path

import isovar
from isovar import RNACandidate, RNACandidateSet, RNASupport, write_rna_candidates
import pandas as pd
import pytest

from topiary.cli.script import main
from topiary.io_protein_fragment import read_fragments

LENS_SAMPLE = Path(__file__).parent / "data" / "lens" / "sample_v1_9.tsv"
PVACSEQ_SAMPLE = (
    Path(__file__).parent
    / "data"
    / "pvacseq"
    / "osteosarc"
    / "2025.04.27.mhc_class_i.aggregated.tsv"
)


def _dna_for_peptide(peptide: str, *, with_stop: bool = True) -> str:
    codons = {
        "A": "GCT", "C": "TGT", "D": "GAT", "E": "GAA", "F": "TTT",
        "G": "GGT", "H": "CAT", "I": "ATT", "K": "AAA", "L": "CTG",
        "M": "ATG", "N": "AAT", "P": "CCT", "Q": "CAA", "R": "CGT",
        "S": "TCT", "T": "ACT", "V": "GTT", "W": "TGG", "Y": "TAT",
    }
    return "".join(codons[aa] for aa in peptide) + ("TAA" if with_stop else "")


def _make_candidate(
    *,
    candidate_id: str,
    kind: str,
    amino_acids: str,
    gene_ids: tuple[str, ...] = (),
    gene_names: tuple[str, ...] = (),
    transcript_ids: tuple[str, ...] = (),
    target_intervals: tuple[tuple[int, int], ...] = (),
    reads: int = 12,
    fragments: int = 9,
    reference_protein: str | None = None,
    origin: dict | None = None,
) -> RNACandidate:
    return RNACandidate(
        candidate_id=candidate_id,
        kind=kind,
        amino_acids=amino_acids,
        nucleotide_sequence=_dna_for_peptide(amino_acids, with_stop=True),
        target_intervals=target_intervals,
        ends_with_stop_codon=True,
        starts_at_reference_start=True,
        completeness="complete",
        partial=False,
        ambiguous=False,
        rna_support=RNASupport(reads=reads, fragments=fragments),
        gene_ids=gene_ids,
        gene_names=gene_names,
        transcript_ids=transcript_ids,
        species="human",
        reference_protein=reference_protein,
        origin=origin or {},
    )


def _write_isovar_v1_bundle(path: Path) -> Path:
    candidates = (
        _make_candidate(
            candidate_id="var_1",
            kind="variant",
            amino_acids="MASIINFEKLGGGGG",
            reference_protein="MASIINFEKAGGGGG",
            gene_ids=("ENSG00000157764",),
            gene_names=("BRAF",),
            transcript_ids=("ENST00000288602",),
            target_intervals=((2, 10),),
            reads=18,
            fragments=14,
            origin={
                "variant": {
                    "contig": "7",
                    "start": 140753336,
                    "ref": "A",
                    "alt": "T",
                    "reference_name": "GRCh38",
                }
            },
        ),
        _make_candidate(
            candidate_id="viral_1",
            kind="viral",
            amino_acids="MLLVLLVLLVAAAGG",
            gene_names=("HPV16_E7",),
            target_intervals=((0, 15),),
            reads=25,
            fragments=20,
            origin={"viral_contig": "NC_001526.4"},
        ),
        _make_candidate(
            candidate_id="sv_1",
            kind="sv",
            amino_acids="MKKKLLVLLVQQQQQ",
            gene_ids=("ENSG00000182944", "ENSG00000151702"),
            gene_names=("EWSR1", "FLI1"),
            target_intervals=((3, 11),),
            reads=9,
            fragments=7,
            origin={"event_id": "sv_1", "sv_type": "BND"},
        ),
    )
    cset = RNACandidateSet(
        sample_id="DEFAULT_SAMPLE",
        source="isovar",
        candidates=candidates,
    )
    write_rna_candidates(cset, path)
    return path


def test_cli_input_isovar_kinds_fragments_and_prediction(tmp_path):
    iso_path = _write_isovar_v1_bundle(tmp_path / "candidates.rna_candidates.json.gz")
    out_frags = tmp_path / "fragments.tsv"
    out_csv = tmp_path / "preds.csv"

    rc = main(
        [
            "--input-isovar", str(iso_path),
            "--isovar-kinds", "variant", "viral",
            "--sample-name", "DEFAULT_SAMPLE",
            "--output-fragments", str(out_frags),
            "--mhc-predictor", "random",
            "--mhc-alleles", "HLA-A*02:01",
            "--mhc-epitope-lengths", "9",
            "--output-csv", str(out_csv),
        ]
    )
    assert rc == 0

    frags = read_fragments(out_frags)
    assert len(frags) == 2
    assert {f.source_type for f in frags} == {"variant:rna_assembled", "viral:rna_assembled"}
    assert all(f.sample_name == "DEFAULT_SAMPLE" for f in frags)

    df = pd.read_csv(out_csv)
    assert not df.empty
    assert set(df["source_type"].unique()) == {"variant:rna_assembled", "viral:rna_assembled"}
    assert set(df["sample_name"].unique()) == {"DEFAULT_SAMPLE"}


def test_cli_input_isovar_standalone_output_fragments_without_predictor(tmp_path, capsys):
    iso_path = _write_isovar_v1_bundle(tmp_path / "candidates.rna_candidates.json.gz")
    out_frags = tmp_path / "fragments.tsv"

    rc = main(
        [
            "--input-isovar", str(iso_path),
            "--output-fragments", str(out_frags),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "No prediction rows to display or save." not in captured.err
    assert "3 fragments" in captured.err

    frags = read_fragments(out_frags)
    assert len(frags) == 3
    assert {f.source_type for f in frags} == {
        "variant:rna_assembled",
        "viral:rna_assembled",
        "variant:sv_rna_assembled",
    }


def test_cli_input_external_lens_keep_augment_rescore(tmp_path):
    out_keep = tmp_path / "keep.csv"
    out_frags = tmp_path / "lens_frags.tsv"
    rc_keep = main(
        [
            "--external-input", str(LENS_SAMPLE),
            "--sample-name", "LENS_PT1",
            "--cancer-type", "SKCM",
            "--output-fragments", str(out_frags),
            "--output-csv", str(out_keep),
        ]
    )
    assert rc_keep == 0
    keep_df = pd.read_csv(out_keep)
    assert not keep_df.empty
    assert "fragment_id" in keep_df.columns
    assert (keep_df["sample_name"] == "LENS_PT1").all()
    frags = read_fragments(out_frags)
    assert len(frags) > 0
    # LENS carries its own measured gene expression; --cancer-type does not clobber it.
    assert any(f.gene_expression == pytest.approx(0.741368) for f in frags)

    out_aug = tmp_path / "augment.csv"
    rc_aug = main(
        [
            "--external-input", str(LENS_SAMPLE),
            "--external-policy", "augment",
            "--mhc-predictor", "random",
            "--mhc-alleles", "HLA-A*02:01",
            "--output-csv", str(out_aug),
        ]
    )
    assert rc_aug == 0
    aug_df = pd.read_csv(out_aug)
    assert len(aug_df) > len(keep_df)
    assert "random" in set(aug_df["prediction_method_name"].dropna().unique())

    out_rescore = tmp_path / "rescore.csv"
    rc_rescore = main(
        [
            "--external-input", str(LENS_SAMPLE),
            "--external-policy", "rescore",
            "--mhc-predictor", "random",
            "--mhc-alleles", "HLA-A*02:01",
            "--output-csv", str(out_rescore),
        ]
    )
    assert rc_rescore == 0
    rescore_df = pd.read_csv(out_rescore)
    assert not rescore_df.empty
    assert set(rescore_df["prediction_method_name"].dropna().unique()) == {"random"}


def test_cli_input_external_pvacseq_keep_with_filter_and_cohort_proxy(tmp_path):
    out_all = tmp_path / "pvac_all.csv"
    out_filt = tmp_path / "pvac_filt.csv"

    assert (
        main(
            [
                "--external-input", str(PVACSEQ_SAMPLE),
                "--cancer-type", "SKCM",
                "--output-csv", str(out_all),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "--external-input", str(PVACSEQ_SAMPLE),
                "--filter-by", "affinity.value <= 200",
                "--output-csv", str(out_filt),
            ]
        )
        == 0
    )
    all_df = pd.read_csv(out_all)
    filt_df = pd.read_csv(out_filt)
    assert not all_df.empty
    assert "gene_expression_provenance" in all_df.columns
    assert "approximated" in set(all_df["gene_expression_provenance"].dropna().unique())
    assert 0 < len(filt_df) < len(all_df)


def test_cli_hybrid_expression_bulk_and_cancer_type_fallback(tmp_path):
    # Two-candidate Isovar bundle: BRAF has measured bulk TPM, MAGEA3 falls back to SKCM proxy.
    cset = RNACandidateSet(
        sample_id="HYBRID_SAMPLE",
        source="isovar",
        candidates=(
            _make_candidate(
                candidate_id="braf_1",
                kind="variant",
                amino_acids="MASIINFEKLGGGGG",
                gene_ids=("ENSG00000157764",),
                gene_names=("BRAF",),
                target_intervals=((2, 10),),
            ),
            _make_candidate(
                candidate_id="mage_1",
                kind="antigen_isoform",
                amino_acids="MLLVLLVLLVAAAGG",
                gene_ids=("ENSG00000221867",),
                gene_names=("MAGEA3",),
                target_intervals=((0, 15),),
            ),
        ),
    )
    iso_path = tmp_path / "two_genes.json.gz"
    write_rna_candidates(cset, iso_path)

    bulk_tsv = tmp_path / "bulk.tsv"
    bulk_tsv.write_text("gene_id\ttpm\nENSG00000157764\t42.5\n", encoding="utf-8")

    out_frags = tmp_path / "hybrid_frags.tsv"
    out_all = tmp_path / "hybrid_all.csv"
    out_measured = tmp_path / "hybrid_measured.csv"

    common = [
        "--input-isovar", str(iso_path),
        "--gene-expression", str(bulk_tsv),
        "--cancer-type", "SKCM",
        "--mhc-predictor", "random",
        "--mhc-alleles", "HLA-A*02:01",
        "--mhc-epitope-lengths", "9",
    ]
    assert main(common + ["--output-fragments", str(out_frags), "--output-csv", str(out_all)]) == 0
    assert (
        main(
            common
            + [
                "--filter-by", "gene_expression_provenance == 'measured'",
                "--output-csv", str(out_measured),
            ]
        )
        == 0
    )

    frags_by_gene = {f.gene: f for f in read_fragments(out_frags)}
    assert frags_by_gene["BRAF"].gene_expression == pytest.approx(42.5)
    assert frags_by_gene["BRAF"].provenance_of("gene_expression") == "measured"
    assert frags_by_gene["MAGEA3"].gene_expression is not None
    assert frags_by_gene["MAGEA3"].provenance_of("gene_expression") == "approximated"

    all_df = pd.read_csv(out_all)
    measured_df = pd.read_csv(out_measured)
    assert set(all_df["gene"].unique()) == {"BRAF", "MAGEA3"}
    assert set(measured_df["gene"].unique()) == {"BRAF"}


def test_cli_fasta_standalone_output_fragments(tmp_path):
    fasta = tmp_path / "antigens.fa"
    fasta.write_text(">HPV16_E6\nMASIINFEKLGGGGG\n", encoding="utf-8")
    out_frags = tmp_path / "fasta_frags.tsv"

    rc = main(
        [
            "--fasta", str(fasta),
            "--sample-name", "VIRAL_PT",
            "--output-fragments", str(out_frags),
        ]
    )
    assert rc == 0
    frags = read_fragments(out_frags)
    assert len(frags) == 1
    assert frags[0].source_type == "fasta"
    assert frags[0].sequence == "MASIINFEKLGGGGG"
    assert frags[0].sample_name == "VIRAL_PT"


def test_cli_repeatable_isovar_fusions_and_external_inputs(tmp_path):
    # Repeatable --input-isovar + --fusions combine seamlessly.
    cset_a = RNACandidateSet(
        sample_id="PT_REP",
        source="isovar",
        candidates=(
            _make_candidate(
                candidate_id="var_a",
                kind="variant",
                amino_acids="MASIINFEKLGGGGG",
                gene_names=("BRAF",),
                target_intervals=((2, 10),),
            ),
        ),
    )
    cset_b = RNACandidateSet(
        sample_id="PT_REP",
        source="isovar",
        candidates=(
            _make_candidate(
                candidate_id="viral_b",
                kind="viral",
                amino_acids="MLLVLLVLLVAAAGG",
                gene_names=("HPV16_E7",),
                target_intervals=((0, 15),),
            ),
        ),
    )
    iso_a = tmp_path / "a.json"
    iso_b = tmp_path / "b.json"
    write_rna_candidates(cset_a, iso_a)
    write_rna_candidates(cset_b, iso_b)

    fus_a = tmp_path / "arriba.tsv"
    fus_a.write_text(
        "#gene1\tgene2\tbreakpoint1\tbreakpoint2\treading_frame\tconfidence\t"
        "split_reads1\tsplit_reads2\tdiscordant_mates\tpeptide_sequence\n"
        "EIF3K\tCYP39A1\tchr19:38629972\tchr6:46639812\tin-frame\thigh\t62\t55\t32\t"
        "KLAEMLGDLS|aGLKTRVFL*\n",
        encoding="utf-8",
    )
    fus_b = tmp_path / "generic.tsv"
    fus_b.write_text(
        "gene1\tgene2\tpeptide_sequence\tsupporting_reads\n"
        "BCR\tABL1\tMKKKLLVLLV|AAAGGQQQQ\t12\n",
        encoding="utf-8",
    )

    out_frags = tmp_path / "combined_frags.tsv"
    rc = main(
        [
            "--input-isovar", str(iso_a),
            "--input-isovar", str(iso_b),
            "--fusions", str(fus_a),
            "--fusions", str(fus_b),
            "--output-fragments", str(out_frags),
        ]
    )
    assert rc == 0
    frags = read_fragments(out_frags)
    assert len(frags) == 4
    assert {f.gene for f in frags} == {"BRAF", "HPV16_E7", "EIF3K--CYP39A1", "BCR--ABL1"}

    # Repeatable --external-input merges LENS and pVACseq auto-detected reports.
    out_ext = tmp_path / "combined_ext.csv"
    out_ext_frags = tmp_path / "combined_ext_frags.tsv"
    rc_ext = main(
        [
            "--external-input", str(LENS_SAMPLE),
            "--external-input", str(PVACSEQ_SAMPLE),
            "--output-fragments", str(out_ext_frags),
            "--output-csv", str(out_ext),
        ]
    )
    assert rc_ext == 0
    ext_frags = read_fragments(out_ext_frags)
    assert {"lens", "pvacseq"} <= {f.annotations.get("external_format") for f in ext_frags}
    ext_df = pd.read_csv(out_ext)
    assert not ext_df.empty


@pytest.mark.parametrize(
    "argv,expected_substr",
    [
        (["--sv-variants", "sv.vcf", "--mhc-predictor", "random", "--mhc-alleles", "HLA-A*02:01"], "unrecognized arguments"),
        (["--isovar-kinds", "variant", "--fasta", "x.fa", "--mhc-predictor", "random", "--mhc-alleles", "HLA-A*02:01"], "--isovar-kinds requires --input-isovar"),
        (["--external-policy", "rescore", "--fasta", "x.fa", "--mhc-predictor", "random", "--mhc-alleles", "HLA-A*02:01"], "--external-policy requires --external-input"),
        (["--input-isovar", "a.json", "--external-input", "b.tsv"], "not both"),
        (["--external-input", str(LENS_SAMPLE), "--external-policy", "rescore"], "--mhc-predictor"),
        (["--fasta", "x.fa", "--input-isovar", "a.json", "--mhc-predictor", "random", "--mhc-alleles", "HLA-A*02:01"], "--input-isovar"),
        (["--input-isovar", "a.json", "--vcf", "somatic.vcf", "--mhc-predictor", "random", "--mhc-alleles", "HLA-A*02:01"], "--vcf"),
        (["--external-format", "lens", "--external-input", str(LENS_SAMPLE)], "unrecognized arguments"),
        (["--fusion-format", "arriba", "--fusions", "f.tsv"], "unrecognized arguments"),
        (["--bulk-gene-expression", "b.tsv", "--fasta", "x.fa"], "unrecognized arguments"),
    ],
)
def test_cli_target_space_invalid_flag_combinations(argv, expected_substr, capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(argv)
    assert exc_info.value.code in (1, 2)
    err = capsys.readouterr().err
    assert expected_substr in err
