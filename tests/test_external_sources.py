"""Tests for unified external report cohabitation with ProteinFragment (#707)."""

from pathlib import Path

import pytest
from mhctools import RandomBindingPredictor

import topiary
from topiary import (
    APPROXIMATED,
    MEASURED,
    Affinity,
    CachedPredictor,
    Column,
    ExternalSource,
    Presentation,
    ProteinFragment,
    TopiaryPredictor,
    apply_filter,
    attach_expression_to_fragments,
    detect_external_source_format,
    evaluate_external_source,
    fragments_from_lens,
    fragments_from_pvacseq,
    load_external_source,
    read_fragments,
    read_lens,
    write_fragments,
)

LENS_V1_9 = Path("tests/data/lens/sample_v1_9.tsv")
PVAC_ALL = Path("tests/data/pvacseq/osteosarc/2025.04.27.mhc_class_i.all_epitopes.tsv")
PVAC_AGG = Path("tests/data/pvacseq/osteosarc/2025.04.27.mhc_class_i.aggregated.tsv")
PVAC_EMPTY = Path("tests/data/pvacseq/osteosarc/2025.04.27.mhc_class_i.filtered.tsv")


def test_detect_external_source_format_for_lens_pvacseq_exacto_and_topiary(tmp_path):
    assert detect_external_source_format(LENS_V1_9) == "lens"
    assert detect_external_source_format(PVAC_ALL) == "pvacseq"
    assert detect_external_source_format(PVAC_AGG) == "pvacseq"

    exacto_path = tmp_path / "exacto.tsv"
    exacto_path.write_text(
        "peptide_id\tmutant_peptide_id\tmutant_peptide_sequence\tk\t"
        "primary_structure_index_start\tprimary_structure_index_end\t"
        "rna_variant_call_ids\tdna_variant_call_ids\n"
        "P1\tMP1\tSIINFEKL\t8\t0\t23\tR1\tD1\n",
        encoding="utf-8",
    )
    assert detect_external_source_format(exacto_path) == "exacto"

    # Topiary TSV with comment metadata block
    topiary_meta_tsv = tmp_path / "topiary_meta.tsv"
    predictor = TopiaryPredictor(
        models=RandomBindingPredictor(alleles=["HLA-A*02:01"], default_peptide_lengths=[9])
    )
    df = predictor.predict_from_named_sequences({"BRAF_V600E": "MASIINFEKLGGGGG"})
    topiary.TopiaryResult(df).to_tsv(topiary_meta_tsv)
    assert detect_external_source_format(topiary_meta_tsv) == "topiary"

    # Header-only long-form Topiary TSV without comment block
    topiary_plain_tsv = tmp_path / "topiary_plain.tsv"
    topiary_plain_tsv.write_text(
        "peptide\tallele\tkind\tprediction_method_name\tvalue\n"
        "SIINFEKLA\tHLA-A*02:01\tpMHC_affinity\tmhcflurry\t42.0\n",
        encoding="utf-8",
    )
    assert detect_external_source_format(topiary_plain_tsv) == "topiary"

    # Load and evaluate a Topiary TSV through keep / augment / rescore
    ext = load_external_source(topiary_plain_tsv, sample_name="TOP_PT1")
    assert ext.format == "topiary"
    assert len(ext.fragments) == 1
    assert ext.fragments[0].sequence == "SIINFEKLA"
    assert ext.fragments[0].sample_name == "TOP_PT1"
    kept = evaluate_external_source(ext, policy="keep")
    assert set(kept.df["prediction_method_name"]) == {"mhcflurry"}
    assert kept.extra["external_format"] == "topiary"

    aug = evaluate_external_source(ext, predictor=predictor, policy="augment")
    assert set(aug.df["prediction_method_name"]) == {"mhcflurry", "random"}

    rescored = evaluate_external_source(ext, predictor=predictor, policy="rescore")
    assert set(rescored.df["prediction_method_name"]) == {"random"}

    unknown_path = tmp_path / "unknown.tsv"
    unknown_path.write_text("col_a\tcol_b\n1\t2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Could not detect external report format"):
        detect_external_source_format(unknown_path)


def test_read_lens_supports_long_form_matching_pvacseq():
    wide_res = read_lens(LENS_V1_9)
    long_res = read_lens(LENS_V1_9, form="long")
    assert wide_res.form == "wide"
    assert long_res.form == "long"
    assert "kind" in long_res.df.columns
    assert "prediction_method_name" in long_res.df.columns
    assert set(long_res.df["peptide"]) == set(wide_res.df["peptide"])

    with pytest.raises(ValueError, match="form must be"):
        read_lens(LENS_V1_9, form="tall")


def test_fragments_from_lens_extracts_provenance_and_roundtrips(tmp_path):
    fragments = fragments_from_lens(LENS_V1_9, sample_name="LENS_S1")
    assert len(fragments) > 0
    assert all(isinstance(f, ProteinFragment) for f in fragments)
    assert all(f.sample_name == "LENS_S1" for f in fragments)
    assert all(f.annotations["external_format"] == "lens" for f in fragments)

    source_types = {f.source_type for f in fragments}
    assert "variant:snv" in source_types
    assert "erv" in source_types or "sv:fusion" in source_types

    # Fragments with RNA counts carry honest provenance (overlapping measured, alt approximated).
    with_rna = [f for f in fragments if f.n_rna_alt_reads is not None]
    assert with_rna
    for frag in with_rna:
        assert frag.provenance_of("n_rna_alt_reads") == APPROXIMATED
        if frag.n_rna_overlapping_reads is not None:
            assert frag.provenance_of("n_rna_overlapping_reads") == MEASURED

    # Context mode preserves pep_context and derives target_intervals where unique.
    ctx_fragments = fragments_from_lens(LENS_V1_9, sequence_mode="context")
    assert len(ctx_fragments) == len(fragments)
    assert any(
        f.target_intervals is not None and len(f.sequence) > len(f.annotations["reported_peptide"])
        for f in ctx_fragments
    )

    # Round-trip via fragment TSV preserves sequence, provenance, and annotations.
    tsv_path = tmp_path / "lens_fragments.tsv"
    write_fragments(fragments, tsv_path)
    reloaded = read_fragments(tsv_path)
    assert len(reloaded) == len(fragments)
    assert [f.fragment_id for f in reloaded] == [f.fragment_id for f in fragments]
    assert [f.sequence for f in reloaded] == [f.sequence for f in fragments]


def test_fragments_from_pvacseq_on_real_osteosarc_corpus(tmp_path):
    frags_all = fragments_from_pvacseq(PVAC_ALL, sample_name="T2")
    assert len(frags_all) > 0
    assert all(f.sample_name == "T2" for f in frags_all)
    assert all(f.annotations["external_format"] == "pvacseq" for f in frags_all)
    assert any(f.reference_sequence is not None for f in frags_all)
    assert any(f.target_intervals is not None for f in frags_all)

    frags_agg = fragments_from_pvacseq(PVAC_AGG)
    assert len(frags_agg) > 0
    assert any(f.variant is not None for f in frags_agg)

    # Empty header-only filtered.tsv returns an empty fragment list cleanly.
    assert fragments_from_pvacseq(PVAC_EMPTY) == []

    tsv_path = tmp_path / "pvac_fragments.tsv"
    write_fragments(frags_all[:10], tsv_path)
    reloaded = read_fragments(tsv_path)
    assert len(reloaded) == 10
    assert [f.reference_sequence for f in reloaded] == [f.reference_sequence for f in frags_all[:10]]


def test_load_and_evaluate_external_source_keep_augment_rescore_lens():
    src = load_external_source(LENS_V1_9, sample_name="S_LENS")
    assert isinstance(src, ExternalSource)
    assert src.format == "lens"
    assert src.predictions is not None
    assert src.predictions.form == "long"
    assert "fragment_id" in src.predictions.df.columns
    assert src.predictions.df["fragment_id"].notna().all()

    # Policy 1: keep historical predictions directly.
    kept = evaluate_external_source(src, policy="keep")
    assert kept.form == "long"
    assert kept.extra["external_policy"] == "keep"
    assert "mhcflurry" in set(kept.df["prediction_method_name"])

    predictor = TopiaryPredictor(
        models=RandomBindingPredictor(
            alleles=["HLA-A*02:01"],
            default_peptide_lengths=[8, 9, 10, 11],
        )
    )
    with pytest.raises(ValueError, match="policy='keep'"):
        src.evaluate(predictor, policy="keep")

    # Policy 2: rescore scores ONLY the exact reported peptides (no extra sliding windows).
    rescored = src.evaluate(predictor, policy="rescore")
    assert rescored.form == "long"
    assert rescored.extra["external_policy"] == "rescore"
    assert set(rescored.df["prediction_method_name"]) == {"random"}
    reported_peptides = {f.sequence for f in src.fragments}
    assert set(rescored.df["peptide"]) <= reported_peptides
    assert set(rescored.df["fragment_id"]) <= {f.fragment_id for f in src.fragments}

    # Policy 3: augment combines carried historical predictions + fresh predictor in one result.
    augmented = src.evaluate(predictor, policy="augment")
    assert augmented.form == "long"
    assert augmented.extra["external_policy"] == "augment"
    methods = set(augmented.df["prediction_method_name"])
    assert "mhcflurry" in methods
    assert "random" in methods
    # DSL can query both historical and fresh predictors simultaneously.
    both_filtered = apply_filter(
        augmented.df,
        (Affinity["random"].value >= 0) & (Presentation["mhcflurry"].rank <= 100),
    )
    assert not both_filtered.empty

    # CachedPredictor wrapper works on carried predictions.
    cached = src.to_cached_predictor()
    assert isinstance(cached, CachedPredictor)

    # Augmenting with a predictor that duplicates carried (method, kind, fragment, peptide, allele) fails loudly.
    already_augmented = ExternalSource(
        format=src.format,
        fragments=src.fragments,
        predictions=augmented,
        source_label=src.source_label,
        path=src.path,
    )
    with pytest.raises(ValueError, match="duplicating carried"):
        already_augmented.evaluate(predictor, policy="augment")


def test_load_and_evaluate_external_source_pvacseq_and_exacto(tmp_path):
    pvac = load_external_source(PVAC_AGG, sample_name="T2")
    assert pvac.format == "pvacseq"
    assert pvac.predictions is not None
    assert pvac.predictions.form == "long"

    predictor = TopiaryPredictor(
        models=RandomBindingPredictor(
            alleles=["HLA-A*01:01"],
            default_peptide_lengths=[8, 9, 10, 11],
        )
    )
    augmented = pvac.evaluate(predictor, policy="augment")
    methods = set(augmented.df["prediction_method_name"])
    assert "pvacseq" in methods
    assert "random" in methods

    # Exacto has fragments only (no historical predictions): keep/augment fail loudly, rescore works.
    exacto_path = tmp_path / "exacto.tsv"
    exacto_path.write_text(
        "peptide_id\tmutant_peptide_id\tmutant_peptide_sequence\tk\t"
        "primary_structure_index_start\tprimary_structure_index_end\t"
        "rna_variant_call_ids\tdna_variant_call_ids\n"
        "P1\tMP1\tSIINFEKLA\t9\t0\t26\tR1\tD1\n",
        encoding="utf-8",
    )
    exacto_src = load_external_source(exacto_path, sample_name="S_EX")
    assert exacto_src.format == "exacto"
    assert exacto_src.predictions is None
    assert len(exacto_src.fragments) == 1

    with pytest.raises(ValueError, match="carries no predictions"):
        exacto_src.evaluate(policy="keep")
    with pytest.raises(ValueError, match="carries no historical predictions"):
        exacto_src.evaluate(predictor, policy="augment")

    ex_scored = exacto_src.evaluate(predictor, policy="rescore")
    assert set(ex_scored.df["peptide"]) == {"SIINFEKLA"}
    assert set(ex_scored.df["sample_name"]) == {"S_EX"}


def test_external_fragments_cohabit_with_native_fragments_and_hybrid_expression():
    pvac = load_external_source(PVAC_AGG, sample_name="MIX")
    native = ProteinFragment(
        fragment_id="native_braf",
        source_type="variant:reference",
        sequence="GLATEKSRW",
        reference_sequence="GLATEKSRV",
        target_intervals=[(8, 9)],
        gene="BRAF",
        gene_id="ENSG00000157764",
        sample_name="MIX",
    )
    pooled = attach_expression_to_fragments(
        [native, *pvac.fragments[:3]],
        {"BRAF": 42.0, (pvac.fragments[0].gene or ""): 15.0},
    )
    predictor = TopiaryPredictor(
        models=RandomBindingPredictor(
            alleles=["HLA-A*01:01"],
            default_peptide_lengths=[9],
        )
    )
    df = predictor.predict_from_fragments(pooled)
    high_expr = apply_filter(df, Column("gene_expression") >= 10.0)
    assert "native_braf" in set(high_expr["fragment_id"])


def test_external_source_top_level_exports():
    for name in (
        "EXTERNAL_FORMATS",
        "EXTERNAL_POLICIES",
        "ExternalSource",
        "detect_external_source_format",
        "evaluate_external_source",
        "fragments_from_lens",
        "fragments_from_pvacseq",
        "load_external_source",
    ):
        assert hasattr(topiary, name)
