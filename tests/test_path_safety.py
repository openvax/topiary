"""Tests for preflight output/input path-collision safety and CLI pipeline unification (#937, #878-#882)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pysam
import pytest
from varcode import VariantCollection

from topiary import PlannedOutput, SelectionPolicy, validate_output_paths
from topiary.cli.args import CommandLineError
from topiary.cli.outputs import default_output_columns, has_explicit_ranking
from topiary.cli.script import main, parse_args, validate_cli_output_paths
from topiary.cli.targets import resolve_cli_host_species
from topiary.io_isovar import fragments_from_variants
from topiary.io_protein_fragment import read_fragments


def _create_empty_indexed_bam(path: Path) -> bytes:
    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "1", "LN": 1000}]}
    with pysam.AlignmentFile(str(path), "wb", header=header):
        pass
    pysam.index(str(path))
    return path.read_bytes()


def test_validate_output_paths_rejects_exact_symlink_hardlink_sidecar_and_dir_collisions(tmp_path):
    bam = tmp_path / "sample.bam"
    before = _create_empty_indexed_bam(bam)
    bai = Path(f"{bam}.bai")
    assert bai.exists()

    sym = tmp_path / "alias.bam"
    sym.symlink_to(bam)
    hard = tmp_path / "hardlink.bam"
    os.link(bam, hard)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()

    inputs = [("--bam", bam, False), ("--mhc-cache-directory", cache_dir, True)]

    for bad_out in (bam, sym, hard, bai, cache_dir / "nested.csv"):
        with pytest.raises(ValueError, match="must differ from input"):
            validate_output_paths([PlannedOutput("--output-csv", bad_out)], inputs)

    # Directory output enclosing an input
    with pytest.raises(ValueError, match="must differ from input"):
        validate_output_paths([PlannedOutput("--output-isovar-dir", tmp_path, is_dir=True)], inputs)

    # Output colliding with another output (even before either exists)
    shared = tmp_path / "same.tsv"
    with pytest.raises(ValueError, match="must differ from"):
        validate_output_paths(
            [
                PlannedOutput("--output-csv", shared),
                PlannedOutput("--output-fragments", shared),
            ],
            inputs,
        )

    # Stdout "-" allowed only when allow_stdout=True
    assert validate_output_paths([PlannedOutput("--output-csv", "-", allow_stdout=True)], inputs) == {}
    with pytest.raises(ValueError, match="not stdout"):
        validate_output_paths([PlannedOutput("--output-fragments", "-")], inputs)

    # Clean distinct outputs pass and BAM stays intact
    out_a = tmp_path / "a.csv"
    out_b = tmp_path / "b.tsv"
    resolved = validate_output_paths(
        [PlannedOutput("--output-csv", out_a), PlannedOutput("--output-fragments", out_b)],
        inputs,
    )
    assert resolved == {"--output-csv": out_a.resolve(), "--output-fragments": out_b.resolve()}
    assert bam.read_bytes() == before


def test_cli_preflight_blocks_all_output_flags_from_overwriting_bam_or_expression_specs(tmp_path):
    """CLI rejects every --output-* flag aliasing --bam, --normal-bam, --vcf, or spec:path inputs (#937)."""
    bam = tmp_path / "tumor.bam"
    normal_bam = tmp_path / "normal.bam"
    before_bam = _create_empty_indexed_bam(bam)
    before_normal = _create_empty_indexed_bam(normal_bam)
    vcf = tmp_path / "somatic.vcf"
    vcf.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
    expr = tmp_path / "expr.tsv"
    expr.write_text("gene_id\tTPM\nENSG00000157764\t10.0\n")
    sym_bam = tmp_path / "tumor_link.bam"
    sym_bam.symlink_to(bam)

    base = ["--vcf", str(vcf), "--bam", str(bam), "--normal-bam", str(normal_bam)]
    for flag in (
        "--output-csv",
        "--output-html",
        "--output-provenance",
        "--output-fragments",
        "--output-variants",
        "--output-effects-json",
        "--cache-miss-report",
    ):
        for target in (bam, sym_bam, normal_bam, vcf):
            args = parse_args(base + [flag, str(target)])
            with pytest.raises(CommandLineError, match="must differ from input"):
                validate_cli_output_paths(args)

    # Expression spec with prefix (tpm:expr.tsv) must still be protected
    args_expr = parse_args(
        base + ["--gene-expression", f"tpm:{expr}:gene_id:TPM", "--output-csv", str(expr)]
    )
    with pytest.raises(CommandLineError, match="must differ from input"):
        validate_cli_output_paths(args_expr)

    # Two distinct output flags pointing to the same destination fail preflight
    dup = tmp_path / "dup.tsv"
    args_dup = parse_args(base + ["--output-csv", str(dup), "--output-fragments", str(dup)])
    with pytest.raises(CommandLineError, match="must differ from"):
        validate_cli_output_paths(args_dup)

    assert bam.read_bytes() == before_bam
    assert normal_bam.read_bytes() == before_normal


def test_fragments_from_variants_refuses_to_overwrite_bam_and_preserves_bytes(tmp_path):
    """Python API fragments_from_variants never overwrites alignment_file or normal_bam (#937)."""
    bam = tmp_path / "sample.bam"
    normal_bam = tmp_path / "normal.bam"
    before_bam = _create_empty_indexed_bam(bam)
    before_normal = _create_empty_indexed_bam(normal_bam)
    sym_bam = tmp_path / "alias.bam"
    sym_bam.symlink_to(bam)
    hard_bam = tmp_path / "hard.bam"
    os.link(bam, hard_bam)

    vc = VariantCollection([])

    for target in (bam, sym_bam, hard_bam, Path(f"{bam}.bai")):
        with pytest.raises(ValueError, match="must differ from input"):
            fragments_from_variants(
                vc, alignment_file=bam, output_effects_json=target, nc_orf_catalog=False,
            )

    # Also protect normal_bam and isovar_kwargs output_varcode_effects / output_phase_refined_effects
    with pytest.raises(ValueError, match="must differ from input"):
        fragments_from_variants(
            vc,
            alignment_file=bam,
            normal_bam=normal_bam,
            output_effects_json=normal_bam,
            nc_orf_catalog=False,
        )
    with pytest.raises(ValueError, match="must differ from input"):
        fragments_from_variants(
            vc,
            alignment_file=bam,
            output_varcode_effects=bam,
            nc_orf_catalog=False,
        )
    with pytest.raises(ValueError, match="must differ from input"):
        fragments_from_variants(
            vc,
            alignment_file=bam,
            output_phase_refined_effects=bam,
            nc_orf_catalog=False,
        )

    # Open pysam.AlignmentFile handle is also protected via .filename
    with pysam.AlignmentFile(str(bam), "rb") as handle:
        with pytest.raises(ValueError, match="must differ from input"):
            fragments_from_variants(
                vc, alignment_file=handle, output_effects_json=bam, nc_orf_catalog=False,
            )

    # Byte-for-byte preservation of both BAMs after all rejected calls
    assert bam.read_bytes() == before_bam
    assert normal_bam.read_bytes() == before_normal


def test_cli_selection_policy_preserves_ranking_order_and_includes_output_row(tmp_path, capsys):
    """CLI --selection-policy keeps policy rank order instead of re-sorting by offset (#878)."""
    fasta = tmp_path / "prot.fa"
    # Two distinct 9-mers inside one sequence at offsets 0 and 9
    fasta.write_text(">P1\nAAAAAAAAASSSSSSSSS\n")
    cache = tmp_path / "cache.tsv"
    from topiary import to_tsv

    seq = "AAAAAAAAASSSSSSSSS"
    rows = []
    for off in range(len(seq) - 8):
        pep = seq[off : off + 9]
        score = 0.99 if pep == "SSSSSSSSS" else 0.10 + off * 0.01
        rank = 0.05 if pep == "SSSSSSSSS" else 5.0 - off * 0.1
        rows.append({
            "source_sequence_name": "P1",
            "peptide": pep,
            "peptide_offset": off,
            "allele": "HLA-A*02:01",
            "kind": "pMHC_presentation",
            "prediction_method_name": "mhcflurry",
            "predictor_version": "2.5.0",
            "value": score,
            "score": score,
            "percentile_rank": rank,
        })
    to_tsv(pd.DataFrame(rows), cache)
    pol_path = tmp_path / "policy.json"
    policy = SelectionPolicy(name="pres-rank", score_by="presentation.score", strata=())
    pol_path.write_text(json.dumps(policy.to_dict()))
    out_csv = tmp_path / "ranked.csv"

    args = parse_args([
        "--mhc-cache-file", str(cache),
        "--fasta", str(fasta),
        "--selection-policy", str(pol_path),
        "--output-csv", str(out_csv),
    ])
    assert has_explicit_ranking(args) is True
    assert "output_row" in default_output_columns(args, include_variant=False)

    rc = main([
        "--mhc-cache-file", str(cache),
        "--fasta", str(fasta),
        "--selection-policy", str(pol_path),
        "--output-csv", str(out_csv),
    ])
    capsys.readouterr()
    assert rc == 0
    df = pd.read_csv(out_csv)
    assert "output_row" in df.columns
    assert df["output_row"].tolist() == list(range(1, len(df) + 1))
    # Top-ranked hit (offset 9, score 0.99) must stay first, not re-sorted to last!
    assert df.iloc[0]["peptide"] == "SSSSSSSSS"
    assert int(df.iloc[0]["peptide_offset"]) == 9


def test_cli_cancer_type_rejects_mouse_genome_without_explicit_species(tmp_path, monkeypatch):
    """--cancer-type resolves species from --genome/fragments and rejects non-human hosts before genome download (#879)."""
    from topiary import ProteinFragment
    from topiary.cli.targets import _attach_cli_hybrid_expression

    args = parse_args(["--genome", "GRCm39", "--cancer-type", "SKCM"])
    assert resolve_cli_host_species(args) == ["mus_musculus"]

    # Rejects mouse --genome immediately during argument validation without
    # downloading or indexing GRCm39.
    empty_cache = tmp_path / "empty_pyensembl"
    empty_cache.mkdir()
    monkeypatch.setenv("PYENSEMBL_CACHE_DIR", str(empty_cache))
    out_frags = tmp_path / "mouse_frags.tsv"
    with pytest.raises(SystemExit) as exc_info:
        main([
            "--genome", "GRCm39",
            "--variant", "chr6", "1", "A", "T",
            "--cancer-type", "SKCM",
            "--output-fragments", str(out_frags),
        ])
    assert exc_info.value.code == 1
    assert not out_frags.exists()
    assert not list(empty_cache.rglob("*"))

    # Also rejects non-human fragments even when --genome and --species are omitted.
    frag = ProteinFragment(
        fragment_id="mouse-1",
        source_type="cta",
        sequence="MASIINFEKLGGG",
        gene="Trp53",
        annotations={"species": "mus_musculus"},
    )
    args_no_genome = parse_args(["--cancer-type", "SKCM"])
    assert resolve_cli_host_species(args_no_genome, fragments=[frag]) == ["mus_musculus"]
    with pytest.raises(ValueError, match="mus_musculus"):
        _attach_cli_hybrid_expression([frag], args_no_genome)


def test_cli_unified_pipeline_preserves_transcript_variant_expression_and_protein_change_with_fusions(
    tmp_path, capsys,
):
    """Unified mode wires --transcript-expression/--variant-expression and keeps --protein-change with --fusions (#880)."""
    fusions = tmp_path / "fusions.tsv"
    fusions.write_text(
        "gene1\tgene2\tpeptide_sequence\tsupporting_reads\n"
        "EIF3K\tCYP39A1\tMASIIN|FEKLGGGGG\t12\n"
    )
    out_frags = tmp_path / "combined_frags.tsv"
    rc = main([
        "--fusions", str(fusions),
        "--protein-change", "EGFR", "T790M",
        "--genome", "grch37",
        "--output-fragments", str(out_frags),
    ])
    capsys.readouterr()
    assert rc == 0
    frags = read_fragments(out_frags)
    source_types = {f.source_type for f in frags}
    assert any(st.startswith("fusion") for st in source_types)
    assert any(f.gene == "EGFR" and f.effect == "p.T790M" for f in frags)

    # --transcript-expression and --variant-expression in unified mode (--output-fragments + predictor)
    tx_expr = tmp_path / "tx.tsv"
    tx_expr.write_text("transcript_id\tTPM\nENST00000275493\t77.5\n")
    var_expr = tmp_path / "var.tsv"
    var_expr.write_text("variant\talt_reads\nchr7_55249071_C_T\t42\n")
    out_frags2 = tmp_path / "tx_frags.tsv"
    out_csv2 = tmp_path / "tx_preds.csv"

    rc2 = main([
        "--protein-change", "EGFR", "T790M",
        "--genome", "grch37",
        "--transcript-expression", str(tx_expr),
        "--mhc-predictor", "random",
        "--mhc-alleles", "HLA-A*02:01",
        "--mhc-peptide-lengths", "9",
        "--output-fragments", str(out_frags2),
        "--output-csv", str(out_csv2),
    ])
    capsys.readouterr()
    assert rc2 == 0
    frags2 = read_fragments(out_frags2)
    assert any(f.transcript_expression == pytest.approx(77.5) for f in frags2)
    preds2 = pd.read_csv(out_csv2)
    assert "transcript_tpm" in preds2.columns
    assert preds2["transcript_tpm"].dropna().iloc[0] == pytest.approx(77.5)

    # Fragments-only mode with --variant-expression must fail loudly instead of silently dropping it
    with pytest.raises(SystemExit) as exc_var:
        main([
            "--protein-change", "EGFR", "T790M",
            "--genome", "grch37",
            "--variant-expression", str(var_expr),
            "--output-fragments", str(tmp_path / "should_fail.tsv"),
        ])
    assert exc_var.value.code == 2


def test_cli_external_input_empty_result_prints_stderr_summary(tmp_path, capsys):
    """script.py checks args.external_input (not nonexistent input_external) (#882)."""
    lens_sample = Path(__file__).parent / "data" / "lens" / "sample_v1_9.tsv"
    out_frags = tmp_path / "ext_frags.tsv"
    rc = main([
        "--external-input", str(lens_sample),
        "--filter-by", "affinity.value < 0",
        "--output-fragments", str(out_frags),
    ])
    captured = capsys.readouterr()
    assert rc == 0
    assert "0 prediction rows" in captured.err
    assert "No prediction rows to display or save." in captured.err
