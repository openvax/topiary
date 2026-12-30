"""End-to-end CLI tests for Variant Context and Nearest-Self Annotation flags."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from pyensembl import Genome
from pyensembl.species import find_species_by_name

from topiary.cli.args import (
    CommandLineError,
    arg_parser,
    predict_epitopes_from_args,
)
from topiary.cli.outputs import default_output_columns
from topiary.cli.script import main


def _make_synthetic_genome(tmp_path: Path, *, biotype: str = "protein_coding") -> Genome:
    cds_codons = 29
    seq = "C" * 9 + "ATG" + "GCC" * (cds_codons - 1) + "TAA" + "G" * 9
    attrs = (
        'gene_id "G1"; gene_name "GENE1"; transcript_id "T1"; protein_id "P1"; '
        f'gene_biotype "protein_coding"; transcript_biotype "{biotype}";'
    )
    gtf = tmp_path / f"ref_{biotype}.gtf"
    gtf.write_text(
        f'1\ttest\tgene\t100\t{99 + len(seq)}\t.\t+\t.\t{attrs}\n'
        f'1\ttest\ttranscript\t100\t{99 + len(seq)}\t.\t+\t.\t{attrs}\n'
        f'1\ttest\texon\t100\t{99 + len(seq)}\t.\t+\t.\t{attrs} exon_id "E1"; exon_number "1";\n'
        f'1\ttest\tCDS\t109\t{109 + cds_codons * 3 - 1}\t.\t+\t0\t{attrs} exon_number "1";\n'
        f'1\ttest\tstart_codon\t109\t111\t.\t+\t0\t{attrs} exon_number "1";\n'
        f'1\ttest\tstop_codon\t{109 + cds_codons * 3}\t{109 + cds_codons * 3 + 2}\t.\t+\t0\t{attrs} exon_number "1";\n'
    )
    tx_fa = tmp_path / f"tx_{biotype}.fa"
    tx_fa.write_text(">T1\n" + seq + "\n")
    pep_fa = tmp_path / f"pep_{biotype}.fa"
    pep_fa.write_text(">P1\n" + "M" + "A" * (cds_codons - 1) + "\n")
    genome = Genome(
        f"test_{biotype}",
        "test_ann",
        "1",
        gtf_path_or_url=str(gtf),
        transcript_fasta_paths_or_urls=[str(tx_fa)],
        protein_fasta_paths_or_urls=[str(pep_fa)],
        cache_directory_path=str(tmp_path),
    )
    genome.species = find_species_by_name("homo_sapiens")
    genome.index()
    return genome


def _write_vcf(path: Path, records: list[str], *, sample: str = "TUMOR") -> Path:
    header = [
        "##fileformat=VCFv4.2",
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        '##FORMAT=<ID=PS,Number=1,Type=Integer,Description="Phase set">',
        '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Read depth">',
        f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{sample}",
    ]
    path.write_text("\n".join(header + records) + "\n")
    return path


def test_cta_cli_help_references_oncoref_not_pirlygenes():
    help_by_flag = {
        opt: action.help or ""
        for action in arg_parser._actions
        for opt in action.option_strings
    }
    assert "oncoref" in help_by_flag["--cta"]
    assert "pirlygenes" not in help_by_flag["--cta"]
    assert "oncoref" in help_by_flag["--exclude-non-cta"]
    assert "pirlygenes" not in help_by_flag["--exclude-non-cta"]


def test_cli_nearest_self_fasta_and_predict_self_nearest(tmp_path):
    peptides = tmp_path / "peptides.fa"
    peptides.write_text(">cand1\nSIINFEKLG\n>cand2\nWWWWWWWWW\n")
    ref_fa = tmp_path / "self.fa"
    ref_fa.write_text(">SELF1\nSIINFEKLA\n")
    out_csv = tmp_path / "out.csv"

    rc = main(
        [
            "--mhc-predictor", "random",
            "--mhc-alleles", "HLA-A*02:01",
            "--mhc-epitope-lengths", "9",
            "--peptide-fasta", str(peptides),
            "--nearest-self-fasta", str(ref_fa),
            "--predict-self-nearest",
            "--output-csv", str(out_csv),
        ]
    )
    assert rc == 0
    df = pd.read_csv(out_csv, comment="#")
    assert set(["self_nearest_peptide", "self_nearest_edit_distance", "self_nearest_score"]).issubset(
        df.columns
    )
    cand1 = df[df["peptide"] == "SIINFEKLG"].iloc[0]
    assert cand1["self_nearest_peptide"] == "SIINFEKLA"
    assert cand1["self_nearest_edit_distance"] == 1
    assert pd.notna(cand1["self_nearest_score"])


def test_cli_nearest_self_fasta_accepts_multiple_files_and_duplicate_ids(tmp_path):
    """Regression test for #997: multi-FASTA --nearest-self-fasta combines records cleanly."""
    from topiary import SelfProteome

    peptides = tmp_path / "peptides.fa"
    peptides.write_text(">cand1\nSIINFEKLG\n>cand2\nGILGFVFTA\n")
    ref_fa_1 = tmp_path / "self1.fa"
    ref_fa_1.write_text(">SHARED_ID\nSIINFEKLA\n")
    ref_fa_2 = tmp_path / "self2.fa"
    ref_fa_2.write_text(">SHARED_ID\nGILGFVFTL\n")
    out_csv = tmp_path / "out_multi.csv"

    rc = main(
        [
            "--mhc-predictor", "random",
            "--mhc-alleles", "HLA-A*02:01",
            "--mhc-epitope-lengths", "9",
            "--peptide-fasta", str(peptides),
            "--nearest-self-fasta", str(ref_fa_1), str(ref_fa_2),
            "--output-csv", str(out_csv),
        ]
    )
    assert rc == 0
    df = pd.read_csv(out_csv, comment="#")
    by_pep = df.set_index("peptide")
    assert by_pep.loc["SIINFEKLG", "self_nearest_peptide"] == "SIINFEKLA"
    assert by_pep.loc["SIINFEKLG", "self_nearest_edit_distance"] == 1
    assert by_pep.loc["GILGFVFTA", "self_nearest_peptide"] == "GILGFVFTL"
    assert by_pep.loc["GILGFVFTA", "self_nearest_edit_distance"] == 1

    # Direct Python API also retains repeated IDs across multiple FASTAs and rejects empty lists.
    ref = SelfProteome.from_fasta([ref_fa_1, ref_fa_2], peptide_lengths=[9])
    assert "SIINFEKLA" in ref and "GILGFVFTL" in ref
    with pytest.raises(ValueError, match="at least one FASTA path"):
        SelfProteome.from_fasta([], peptide_lengths=[9])


def test_cli_nearest_self_oncoref_bundle(tmp_path, monkeypatch):
    import oncoref.sequence_bundle as sb
    from .test_self_proteome import _write_verified_oncoref_bundle

    bundle_dir = tmp_path / "oncoref-bundle"
    records = [
        {
            "record_id": "REC_1",
            "sequence": "MASIINFEKLAAA",
            "occurrences": [
                {
                    "occurrence_id": "occ-1",
                    "gene_id": "ENSG000001",
                    "transcript_id": "ENST000001.1",
                    "shared_sequence": "exclude",
                }
            ],
        }
    ]
    bundle_id = _write_verified_oncoref_bundle(bundle_dir, records)
    monkeypatch.setattr(sb, "descriptor", lambda: {"bundle_id": bundle_id})

    peptides = tmp_path / "peptides.fa"
    peptides.write_text(">cand1\nSIINFEKLA\n")

    args = arg_parser.parse_args(
        [
            "--mhc-predictor", "random",
            "--mhc-alleles", "HLA-A*02:01",
            "--mhc-epitope-lengths", "9",
            "--peptide-fasta", str(peptides),
            "--nearest-self-oncoref", str(bundle_dir),
        ]
    )
    df = predict_epitopes_from_args(args)
    assert len(df) == 1
    assert df.iloc[0]["self_nearest_peptide"] == "SIINFEKLA"
    assert df.iloc[0]["self_nearest_edit_distance"] == 0
    assert "oncoref_bundle-human-ensembl-human-115" in str(df.iloc[0]["self_nearest_reference_version"])


def test_cli_phase_sample_and_germline_vcf_end_to_end(tmp_path, monkeypatch):
    genome = _make_synthetic_genome(tmp_path)
    try:
        # Phased cis pair at codon 6: 124 G>A + 125 C>T -> p.A6I (unphased gives p.A6T & p.A6V).
        somatic_vcf = _write_vcf(
            tmp_path / "somatic.vcf",
            [
                "1\t124\t.\tG\tA\t.\tPASS\t.\tGT:PS\t0|1:124",
                "1\t125\t.\tC\tT\t.\tPASS\t.\tGT:PS\t0|1:124",
            ],
            sample="TUMOR",
        )
        # Germline variant at codon 4: 119 C>T (GCC -> GTC = Val)
        germline_vcf = _write_vcf(
            tmp_path / "germline.vcf",
            ["1\t119\t.\tC\tT\t.\tPASS\t.\tGT\t1/1"],
            sample="NORMAL",
        )

        # Route CLI variant loading to our synthetic genome.
        import topiary.cli.args as cli_args
        from varcode import load_vcf

        def _fake_vc_from_args(args):
            return load_vcf(args.vcf[0], genome=genome)

        monkeypatch.setattr(cli_args, "variant_collection_from_args", _fake_vc_from_args)
        monkeypatch.setattr(cli_args, "genome_from_args", lambda args: genome)

        base_cli = [
            "--mhc-predictor", "random",
            "--mhc-alleles", "HLA-A*02:01",
            "--mhc-epitope-lengths", "9",
            "--vcf", str(somatic_vcf),
        ]
        df_unphased = predict_epitopes_from_args(arg_parser.parse_args(base_cli))
        assert set(df_unphased["effect"]) == {"p.A6T", "p.A6V"}

        with pytest.warns(UserWarning, match="Limiting the germline baseline"):
            df_phased_germline = predict_epitopes_from_args(
                arg_parser.parse_args(
                    base_cli + ["--phase-sample", "TUMOR", "--germline-vcf", str(germline_vcf)]
                )
            )
        assert set(df_phased_germline["effect"]) == {"p.A6I"}
        # Mutant peptides carry germline V4 alongside somatic I6; WT comparator carries germline V4.
        vi_rows = df_phased_germline[
            df_phased_germline["peptide"].str.contains("V")
            & df_phased_germline["peptide"].str.contains("I")
        ]
        assert not vi_rows.empty
        assert vi_rows["wt_peptide"].str.contains("V").all()

        # Repeatable --germline-vcf inherited from varcode.cli merges multiple germline VCFs (#722).
        germline_vcf_2 = _write_vcf(
            tmp_path / "germline2.vcf",
            ["1\t131\t.\tC\tT\t.\tPASS\t.\tGT\t1/1"],
            sample="NORMAL",
        )
        parsed_multi = arg_parser.parse_args(
            base_cli
            + [
                "--phase-sample", "TUMOR",
                "--germline-vcf", str(germline_vcf),
                "--germline-vcf", str(germline_vcf_2),
            ]
        )
        assert parsed_multi.germline_vcf == [str(germline_vcf), str(germline_vcf_2)]
        with pytest.warns(UserWarning, match="Limiting the germline baseline"):
            df_multi_germline = predict_epitopes_from_args(parsed_multi)
        assert set(df_multi_germline["effect"]) == {"p.A6I"}
        # Codon 4 (V) and codon 8 (V) from both germline VCFs appear together on mutant & WT peptides.
        both_v_rows = df_multi_germline[
            df_multi_germline["peptide"].str.count("V") >= 2
        ]
        assert not both_v_rows.empty
        assert (both_v_rows["wt_peptide"].str.count("V") >= 2).all()
    finally:
        genome.close()


def test_cli_annotate_noncanonical_coding_flag(tmp_path, monkeypatch):
    genome = _make_synthetic_genome(tmp_path, biotype="nonsense_mediated_decay")
    try:
        somatic_vcf = _write_vcf(
            tmp_path / "nmd.vcf",
            ["1\t125\t.\tC\tT\t.\tPASS\t.\tGT\t0/1"],
        )
        import topiary.cli.args as cli_args
        from varcode import load_vcf

        monkeypatch.setattr(
            cli_args,
            "variant_collection_from_args",
            lambda args: load_vcf(args.vcf[0], genome=genome),
        )
        monkeypatch.setattr(cli_args, "genome_from_args", lambda args: genome)

        base_cli = [
            "--mhc-predictor", "random",
            "--mhc-alleles", "HLA-A*02:01",
            "--mhc-epitope-lengths", "9",
            "--vcf", str(somatic_vcf),
        ]
        assert predict_epitopes_from_args(arg_parser.parse_args(base_cli)).empty

        df = predict_epitopes_from_args(
            arg_parser.parse_args(
                base_cli + ["--annotate-noncanonical-coding", "--cryptic-splice-min-delta", "0.2"]
            )
        )
        assert not df.empty
        assert (df["effect"] == "p.A6V").all()
    finally:
        genome.close()


@pytest.mark.parametrize(
    "argv,match",
    [
        (
            ["--mhc-predictor", "random", "--mhc-alleles", "A0201", "--peptide-fasta", "x.fa", "--predict-self-nearest"],
            "--predict-self-nearest requires",
        ),
        (
            [
                "--mhc-predictor", "random", "--mhc-alleles", "A0201", "--peptide-fasta", "x.fa",
                "--nearest-self-oncoref", "--nearest-self-ensembl",
            ],
            "Specify at most one nearest-self source",
        ),
        (
            ["--mhc-predictor", "random", "--mhc-alleles", "A0201", "--vcf", "x.vcf", "--phase-vcf", "p.vcf"],
            "--phase-vcf requires --phase-sample",
        ),
        (
            ["--mhc-predictor", "random", "--mhc-alleles", "A0201", "--variant", "1", "100", "A", "T", "--phase-sample", "S1"],
            "--phase-sample requires --vcf or --phase-vcf",
        ),
        (
            ["--mhc-predictor", "random", "--mhc-alleles", "A0201", "--vcf", "x.vcf", "--cryptic-splice-min-delta", "1.5"],
            "--cryptic-splice-min-delta must be between 0 and 1",
        ),
        (
            [
                "--mhc-predictor", "random", "--mhc-alleles", "A0201",
                "--peptide-fasta", "x.fa", "--germline-vcf", "g.vcf",
            ],
            "--germline-vcf",
        ),
        (
            [
                "--mhc-predictor", "random", "--mhc-alleles", "A0201",
                "--peptide-fasta", "x.fa", "--annotate-noncanonical-coding",
            ],
            "--annotate-noncanonical-coding",
        ),
    ],
)
def test_cli_variant_context_and_nearest_self_validation_errors(argv, match):
    args = arg_parser.parse_args(argv)
    with pytest.raises(CommandLineError, match=match):
        predict_epitopes_from_args(args)


def test_default_output_columns_include_self_nearest_columns_when_enabled():
    args = arg_parser.parse_args(["--nearest-self-oncoref", "--predict-self-nearest"])
    cols = default_output_columns(args, include_variant=False)
    assert "self_nearest_peptide" in cols
    assert "self_nearest_edit_distance" in cols
    assert "self_nearest_score" in cols
