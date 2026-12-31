"""Tests for pure-NumPy + PyArrow streaming proteome extraction, flank reconstruction,
compact occurrence storage, vectorized exclude_by, CSR synthesis rollup, and AUROC tie runs.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from topiary import (
    ProteomeArchive,
    compute_auroc,
    contexts_need_flank_reconstruction,
    extract_peptide_contexts,
    iter_peptide_context_batches,
    load_proteome_corpus,
    pack_protein_sequences,
    plan_proteome_run,
    predict_protein_synthesis_rate,
    predict_proteome,
    prepare_transcript_abundance,
    reconstruct_context_flanks,
    stream_peptide_contexts_to_parquet,
)
from topiary.inputs import exclude_by
from topiary.proteome import COMPACT_OCCURRENCE_COLUMNS
from topiary.proteome import corpus as corpus_mod
from topiary.proteome.planning import (
    PredictorCapability,
    filter_contexts_for_capability,
)


class _FlankAwarePMHCStub:
    """Deterministic pMHC predictor whose affinity & presentation depend on peptide AND flanks."""

    name = "stub-flanked-pmhc"
    flank_radius_n = 15
    flank_radius_c = 15
    min_peptide_length = 8
    max_peptide_length = 12
    is_allele_dependent = True
    mhc_class = "I"
    license_tier = "open"
    requires_calibration = False

    def __init__(self, alleles=()):
        self.alleles = list(alleles)
        self.calls: list[tuple[tuple[str, ...], int]] = []

    def predict_peptides(self, peptides, *, alleles=None, n_flanks=None, c_flanks=None, **kwargs):
        use_alleles = list(alleles) if alleles is not None else (self.alleles or ["HLA-A*02:01"])
        nf_list = list(n_flanks) if n_flanks is not None else [""] * len(peptides)
        cf_list = list(c_flanks) if c_flanks is not None else [""] * len(peptides)
        self.calls.append((tuple(use_alleles), len(peptides)))
        rows = []
        for al in use_alleles:
            al_shift = (sum(ord(c) for c in al) % 17) * 0.01
            for pep, nf, cf in zip(peptides, nf_list, cf_list, strict=True):
                # Explicitly incorporate exact flank lengths and characters so any
                # mismatch in reconstructed flanks shows up immediately in scores.
                flank_sig = (sum(ord(c) for c in nf) + 3 * sum(ord(c) for c in cf)) % 100
                base_pr = ((sum(ord(c) for c in pep) + flank_sig) % 40) * 0.1 + 0.1 + al_shift
                pres_score = max(0.01, min(0.99, 1.0 - base_pr / 10.0))
                rows.append(
                    SimpleNamespace(
                        peptide=pep,
                        allele=al,
                        kind="pMHC_presentation",
                        score=pres_score,
                        value=pres_score,
                        percentile_rank=base_pr,
                        affinity=50.0 + base_pr * 20.0,
                        n_flank=nf,
                        c_flank=cf,
                    )
                )
        return rows


class _FlankBlindPMHCStub:
    """Deterministic flank-blind pMHC predictor."""

    name = "stub-blind-pmhc"
    flank_radius_n = 0
    flank_radius_c = 0
    min_peptide_length = 8
    max_peptide_length = 12
    is_allele_dependent = True
    mhc_class = "I"
    license_tier = "open"
    requires_calibration = False

    def __init__(self, alleles=()):
        self.alleles = list(alleles)
        self.calls: list[tuple[tuple[str, ...], int]] = []

    def predict_peptides(self, peptides, *, alleles=None, **kwargs):
        use_alleles = list(alleles) if alleles is not None else (self.alleles or ["HLA-A*02:01"])
        self.calls.append((tuple(use_alleles), len(peptides)))
        rows = []
        for al in use_alleles:
            for pep in peptides:
                pr = ((sum(ord(c) for c in pep) + len(al)) % 50) * 0.1 + 0.2
                rows.append(
                    SimpleNamespace(
                        peptide=pep,
                        allele=al,
                        kind="pMHC_affinity",
                        score=max(0.01, 1.0 - pr / 10.0),
                        value=40.0 + pr * 15.0,
                        affinity=40.0 + pr * 15.0,
                        percentile_rank=pr,
                    )
                )
        return rows


class _FlankAwareProcessingStub:
    """Deterministic allele-independent processing predictor requiring C-flank >= 3."""

    name = "stub-flanked-proc"
    flank_radius_n = 8
    flank_radius_c = 8
    min_peptide_length = 8
    max_peptide_length = 12
    min_c_flank_length = 3
    is_allele_dependent = False
    mhc_class = "I"
    license_tier = "open"
    requires_calibration = False

    def predict_peptides(self, peptides, *, n_flanks=None, c_flanks=None, **kwargs):
        nf_list = list(n_flanks) if n_flanks is not None else [""] * len(peptides)
        cf_list = list(c_flanks) if c_flanks is not None else [""] * len(peptides)
        rows = []
        for pep, nf, cf in zip(peptides, nf_list, cf_list, strict=True):
            assert len(cf) >= 3
            val = ((sum(ord(c) for c in nf) * 5 + sum(ord(c) for c in cf) * 7 + len(pep)) % 95 + 2) / 100.0
            rows.append(
                SimpleNamespace(
                    peptide=pep,
                    allele=None,
                    kind="antigen_processing",
                    score=val,
                    value=val,
                    n_flank=nf,
                    c_flank=cf,
                )
            )
        return rows


def _reference_python_extract(seqs: dict[str, str], lengths: tuple[int, ...], flank_length: int, drop_nonstandard: bool):
    """Simple reference oracle matching original Python loop semantics."""
    canonical = set("ACDEFGHIKLMNPQRSTVWY")
    corpus = load_proteome_corpus(sequences=seqs)
    u = corpus.unique_sequences
    occ_rows = []
    n_nonstandard = 0
    for length in lengths:
        for sid, seq in zip(u["seq_id"].tolist(), u["sequence"].tolist(), strict=True):
            n = len(seq)
            for start in range(max(0, n - length + 1)):
                end = start + length
                pep = seq[start:end]
                if drop_nonstandard and not set(pep).issubset(canonical):
                    n_nonstandard += 1
                    continue
                nf = seq[max(0, start - flank_length) : start] if flank_length > 0 else ""
                cf = seq[end : min(n, end + flank_length)] if flank_length > 0 else ""
                occ_rows.append((pep, int(sid), int(start), nf, cf))
    occ_df = pd.DataFrame(occ_rows, columns=["peptide", "seq_id", "start_pos", "n_flank", "c_flank"])
    if occ_df.empty:
        return occ_df, pd.DataFrame(), n_nonstandard
    occ_sorted = occ_df.sort_values(["seq_id", "start_pos"], kind="mergesort")
    ctx_chunks = []
    for length in lengths:
        sub = occ_sorted[occ_sorted["peptide"].str.len() == length]
        if sub.empty:
            continue
        grp = (
            sub.groupby(["peptide", "n_flank", "c_flank"], sort=True)
            .agg(
                n_occurrences=("seq_id", "size"),
                n_unique_sequences=("seq_id", "nunique"),
                primary_seq_id=("seq_id", "first"),
                primary_start_pos=("start_pos", "first"),
            )
            .reset_index()
        )
        grp["peptide_length"] = length
        ctx_chunks.append(grp)
    ctx_df = pd.concat(ctx_chunks, ignore_index=True)
    return occ_df, ctx_df, n_nonstandard


def test_pack_and_reconstruct_context_flanks_exact_radii_and_overlays():
    seqs = {
        "P1": "AAAAASIINFEKLGGGGGTTTTT",
        "P2": "MMMMMSIINFEKLDDDDDSSSSS",
        "P3": "SIINFEKL",  # exact terminal boundaries on both ends
    }
    corpus = load_proteome_corpus(sequences=seqs)
    _, full_ctx, _ = extract_peptide_contexts(corpus, lengths=(8,), flank_length=15)
    _, compact_ctx, _ = extract_peptide_contexts(
        corpus, lengths=(8,), flank_length=15, include_flanks=False, include_occurrences=False
    )

    assert not contexts_need_flank_reconstruction(full_ctx)
    assert contexts_need_flank_reconstruction(compact_ctx)
    assert "n_flank" not in compact_ctx.columns
    assert "c_flank" not in compact_ctx.columns

    restored_15 = reconstruct_context_flanks(compact_ctx, corpus.proteins_df, flank_length=15)
    assert restored_15["n_flank"].tolist() == full_ctx["n_flank"].tolist()
    assert restored_15["c_flank"].tolist() == full_ctx["c_flank"].tolist()

    # Asymmetric radii (e.g. NetMHCpan-style 3 aa N, Pepsickle-style 8 aa C)
    restored_asym = reconstruct_context_flanks(
        compact_ctx, corpus.proteins_df, flank_radius_n=3, flank_radius_c=8
    )
    assert restored_asym["n_flank"].tolist() == [s[-3:] for s in full_ctx["n_flank"].tolist()]
    assert restored_asym["c_flank"].tolist() == [s[:8] for s in full_ctx["c_flank"].tolist()]

    # Reconstruct peptide + flanks from coordinates alone
    coord_only = compact_ctx[["primary_seq_id", "primary_start_pos", "peptide_length"]].copy()
    restored_with_pep = reconstruct_context_flanks(
        coord_only, corpus.proteins_df, flank_length=15, include_peptide=True
    )
    assert restored_with_pep["peptide"].tolist() == full_ctx["peptide"].tolist()
    assert restored_with_pep["n_flank"].tolist() == full_ctx["n_flank"].tolist()
    assert restored_with_pep["c_flank"].tolist() == full_ctx["c_flank"].tolist()

    # Overlay row with seq_id=-1 preserves its stored flanks while reference rows reconstruct
    mixed = compact_ctx.iloc[:2].copy()
    mixed["n_flank"] = pd.Series([pd.NA, pd.NA], index=mixed.index, dtype="object")
    mixed["c_flank"] = pd.Series([pd.NA, pd.NA], index=mixed.index, dtype="object")
    ov_row = pd.DataFrame([{
        "context_id": np.uint32(999),
        "peptide": "YLQPRTFLL",
        "peptide_length": 9,
        "primary_seq_id": -1,
        "primary_start_pos": -1,
        "n_flank": "QQQRRR",
        "c_flank": "VVVWWW",
    }])
    combined = pd.concat([mixed, ov_row], ignore_index=True)
    assert contexts_need_flank_reconstruction(combined)
    rebuilt = reconstruct_context_flanks(combined, corpus.proteins_df, flank_radius_n=4, flank_radius_c=5)
    assert rebuilt["n_flank"].iloc[0] == full_ctx["n_flank"].iloc[0][-4:]
    assert rebuilt["c_flank"].iloc[0] == full_ctx["c_flank"].iloc[0][:5]
    assert rebuilt["n_flank"].iloc[2] == "QRRR"
    assert rebuilt["c_flank"].iloc[2] == "VVVWW"


@pytest.mark.parametrize("flank_length", [0, 5, 15])
@pytest.mark.parametrize("drop_nonstandard", [True, False])
def test_extract_and_stream_contexts_exact_parity_including_bucketed_mode(
    tmp_path, monkeypatch, flank_length, drop_nonstandard
):
    # Force multi-bucket (first-byte) streaming even on a compact test proteome
    monkeypatch.setattr(corpus_mod, "_FIRST_BYTE_BUCKET_THRESHOLD", 10)
    seqs = {
        "P1": "MMMSIINFEKLAAASIINFEKLGGGUXXVVVV",  # repeated peptide inside same protein + U/X
        "P2": "MMMSIINFEKLAAASIINFEKLGGGUXXVVVV",  # exact duplicate sequence -> shares seq_id
        "P3": "QQQSIINFEKLAAARRRKLMNPQSTVWY",      # shared peptide in different protein/flank
        "P4": "ACDEFGHIKLMNPQRSTVWY",              # 20 canonical AAs
    }
    lengths = (6, 8, 9, 12)  # exercises <8, ==8, >8 paths simultaneously
    corpus = load_proteome_corpus(sequences=seqs)

    ref_occ, ref_ctx, ref_ns = _reference_python_extract(
        seqs, lengths, flank_length, drop_nonstandard
    )
    occ_df, ctx_df, stats = extract_peptide_contexts(
        corpus,
        lengths=lengths,
        flank_length=flank_length,
        drop_nonstandard_aa=drop_nonstandard,
    )

    assert stats["n_nonstandard_skipped"] == ref_ns
    assert stats["n_occurrences"] == len(ref_occ)
    assert stats["n_unique_contexts"] == len(ref_ctx)

    check_cols = [
        "peptide",
        "n_flank",
        "c_flank",
        "peptide_length",
        "n_occurrences",
        "n_unique_sequences",
        "primary_seq_id",
        "primary_start_pos",
    ]
    pd.testing.assert_frame_equal(
        ctx_df[check_cols].reset_index(drop=True),
        ref_ctx[check_cols].reset_index(drop=True),
        check_dtype=False,
    )
    assert sorted(occ_df.itertuples(index=False, name=None)) == sorted(
        ref_occ.itertuples(index=False, name=None)
    )

    # Verify iter_peptide_context_batches produces multiple buckets under the lowered threshold
    batches = list(
        iter_peptide_context_batches(
            corpus,
            lengths=lengths,
            flank_length=flank_length,
            drop_nonstandard_aa=drop_nonstandard,
            include_occurrences=True,
            include_flanks=False,
            occurrences_mode="compact",
        )
    )
    assert len(batches) > len(lengths)

    # Stream to Parquet in compact + store_flanks=False and verify transparent restoration
    out_dir = tmp_path / f"stream_f{flank_length}_d{int(drop_nonstandard)}"
    out_dir.mkdir()
    corpus.proteins_df.to_parquet(out_dir / "proteins.parquet", index=False)
    ctx_p, occ_p, sstats = stream_peptide_contexts_to_parquet(
        corpus,
        out_dir,
        lengths=lengths,
        flank_length=flank_length,
        drop_nonstandard_aa=drop_nonstandard,
        occurrences_storage="compact",
        store_flanks=False,
    )
    assert ctx_p.is_file()
    assert occ_p is not None and occ_p.is_file()
    assert sstats["n_occurrences"] == stats["n_occurrences"]
    assert sstats["n_unique_contexts"] == stats["n_unique_contexts"]
    assert sstats["n_unique_peptides"] == stats["n_unique_peptides"]
    assert sstats["n_nonstandard_skipped"] == stats["n_nonstandard_skipped"]

    # Raw Parquet on disk omits flank strings and stores coordinate-only occurrences
    assert "n_flank" not in pq.read_schema(ctx_p).names
    assert "c_flank" not in pq.read_schema(ctx_p).names
    assert pq.read_schema(occ_p).names == list(COMPACT_OCCURRENCE_COLUMNS)

    # Write minimal manifest with flank_length so archive knows exact reconstruction radius
    (out_dir / "manifest.json").write_text(f'{{"flank_length": {flank_length}}}\n', encoding="utf-8")
    arch = ProteomeArchive(out_dir)
    restored_ctx = arch.contexts()
    restored_occ = arch.occurrences()

    pd.testing.assert_frame_equal(
        restored_ctx[check_cols].reset_index(drop=True),
        ctx_df[check_cols].reset_index(drop=True),
        check_dtype=False,
    )
    assert sorted(restored_occ.itertuples(index=False, name=None)) == sorted(
        occ_df.itertuples(index=False, name=None)
    )


def test_stream_contexts_non_ascii_fallback_and_compact_occurrences(tmp_path):
    # Non-ASCII residue forces _iter_non_ascii_length_batches cleanly
    corpus = load_proteome_corpus(sequences={"P1": "AAAA\u00e9SIINFEKLGGGG"})
    assert pack_protein_sequences(
        corpus.unique_sequences["seq_id"].to_numpy(),
        corpus.unique_sequences["sequence"].tolist(),
        flank_length=4,
    ) is None

    occ_df, ctx_df, stats = extract_peptide_contexts(
        corpus, lengths=(8,), flank_length=4, drop_nonstandard_aa=True
    )
    assert "SIINFEKL" in set(ctx_df["peptide"])
    assert stats["n_nonstandard_skipped"] > 0

    out_dir = tmp_path / "non_ascii"
    out_dir.mkdir()
    corpus.proteins_df.to_parquet(out_dir / "proteins.parquet", index=False)
    (out_dir / "manifest.json").write_text('{"flank_length": 4}\n', encoding="utf-8")
    _, occ_p, sstats = stream_peptide_contexts_to_parquet(
        corpus, out_dir, lengths=(8,), flank_length=4, occurrences_storage="compact", store_flanks=False
    )
    assert occ_p is not None and pq.read_schema(occ_p).names == list(COMPACT_OCCURRENCE_COLUMNS)
    assert sstats["n_unique_contexts"] == stats["n_unique_contexts"]

    arch = ProteomeArchive(out_dir)
    assert sorted(arch.occurrences().itertuples(index=False, name=None)) == sorted(
        occ_df.itertuples(index=False, name=None)
    )


def test_stream_contexts_with_overlays_preserves_columns_and_compact_cids(tmp_path):
    extra_peps = pd.DataFrame([
        {
            "peptide": "SIINFEKL",
            "n_flank": "AAAA",
            "c_flank": "GGGG",
            "transcript_id": "ENST00000000001",
            "gene_id": "ENSG00000000001",
            "gene_symbol": "REFGENE",
            "alt_tpm": 42.0,
        },
        {
            "peptide": "YLQPRTFLL",
            "n_flank": "QQQQ",
            "c_flank": "RRRR",
            "transcript_id": "ENST00000000002",
            "gene_id": "ENSG00000000002",
            "gene_symbol": "MUTGENE",
            "alt_tpm": 88.5,
        },
    ])
    corpus = load_proteome_corpus(
        sequences={"P1": "AAAASIINFEKLGGGG"},
        extra_peptides=extra_peps,
    )
    out_dir = tmp_path / "ov_stream"
    out_dir.mkdir()
    corpus.proteins_df.to_parquet(out_dir / "proteins.parquet", index=False)
    (out_dir / "manifest.json").write_text('{"flank_length": 4}\n', encoding="utf-8")

    ctx_p, occ_p, sstats = stream_peptide_contexts_to_parquet(
        corpus,
        out_dir,
        lengths=(8, 9),
        flank_length=4,
        occurrences_storage="compact",
        store_flanks=False,
    )
    assert sstats["n_mutant_contexts"] == 1
    assert sstats["n_always_include_matched"] == 2  # both hit-existing and novel overlay rows

    raw_ctx = pd.read_parquet(ctx_p)
    # Overlay-only metadata columns must survive streaming schema alignment
    for col in ("transcript_id", "gene_id", "gene_symbol", "alt_tpm"):
        assert col in raw_ctx.columns
    # Reference rows stored null flanks (not materialized), overlay row stored its real flanks
    ref_rows = raw_ctx.loc[raw_ctx["primary_seq_id"] >= 0]
    mut_rows = raw_ctx.loc[raw_ctx["primary_seq_id"] < 0]
    assert ref_rows["n_flank"].isna().all()
    assert mut_rows["n_flank"].tolist() == ["QQQQ"]
    assert mut_rows["c_flank"].tolist() == ["RRRR"]

    # Compact occurrences point overlay rows to their exact context_ids
    arch = ProteomeArchive(out_dir)
    restored_ctx = arch.contexts()
    restored_occ = arch.occurrences()
    mut_occ = restored_occ.loc[restored_occ["seq_id"] == -1]
    assert set(mut_occ["peptide"]) == {"SIINFEKL", "YLQPRTFLL"}
    ylq_row = mut_occ.loc[mut_occ["peptide"] == "YLQPRTFLL"].iloc[0]
    assert ylq_row["n_flank"] == "QQQQ"
    assert ylq_row["c_flank"] == "RRRR"
    siin_ctx = restored_ctx.loc[restored_ctx["peptide"] == "SIINFEKL"].iloc[0]
    assert siin_ctx["n_flank"] == "AAAA"
    assert siin_ctx["c_flank"] == "GGGG"
    assert bool(siin_ctx["always_include"]) is True


def test_filter_contexts_for_capability_reconstructs_flanks_and_fails_without_proteins():
    corpus = load_proteome_corpus(sequences={"P1": "AAAAMMMSIINFEKLGGGGTTT"})
    _, compact_ctx, _ = extract_peptide_contexts(
        corpus, lengths=(8, 9), flank_length=15, include_flanks=False, include_occurrences=False
    )
    _, full_ctx, _ = extract_peptide_contexts(
        corpus, lengths=(8, 9), flank_length=15, include_flanks=True, include_occurrences=False
    )
    flanked_cap = PredictorCapability(
        name="pepsickle",
        mhctools_name="pepsickle",
        flank_radius_n=8,
        flank_radius_c=8,
        min_peptide_length=8,
        max_peptide_length=12,
        min_c_flank_length=3,
        is_allele_dependent=False,
        mhc_class="I",
        license_tier="open",
        wave_profile="proc_cpu",
    )
    blind_cap = PredictorCapability(
        name="mhcflurry-affinity",
        mhctools_name="mhcflurry-affinity",
        flank_radius_n=0,
        flank_radius_c=0,
        min_peptide_length=8,
        max_peptide_length=12,
        is_allele_dependent=True,
        mhc_class="I",
        license_tier="open",
        wave_profile="mhcflurry_gpu",
        use_flanks=False,
    )

    # Flank-blind model works without proteins_df
    b_compact, b_stats_c = filter_contexts_for_capability(compact_ctx, blind_cap)
    b_full, b_stats_f = filter_contexts_for_capability(full_ctx, blind_cap)
    pd.testing.assert_frame_equal(b_compact, b_full)
    assert b_stats_c == b_stats_f

    # Flank-aware model fails loudly if proteins_df is missing
    with pytest.raises(ValueError, match="proteins_df"):
        filter_contexts_for_capability(compact_ctx, flanked_cap)

    # With proteins_df, flank-aware model matches full_ctx 100% identically
    f_compact, f_stats_c = filter_contexts_for_capability(
        compact_ctx, flanked_cap, proteins_df=corpus.proteins_df
    )
    f_full, f_stats_f = filter_contexts_for_capability(full_ctx, flanked_cap)
    pd.testing.assert_frame_equal(f_compact, f_full)
    assert f_stats_c == f_stats_f


def test_predict_proteome_compact_and_flankless_matches_full_end_to_end(tmp_path):
    seqs = {
        "P1": "AAAAAMMMSIINFEKLGGGGTTTTRRRR",
        "P2": "CCCCCSSSSIINFEKLDDDDVVVVWWWW",
        "P3": "MKLAVWQRSTYFGHPDECNIKLAVWQR",
    }
    tx_meta = pd.DataFrame([
        {"protein_id": "P1", "transcript_id": "ENST00000000001", "gene_id": "ENSG1", "gene_symbol": "G1", "biotype": "protein_coding"},
        {"protein_id": "P2", "transcript_id": "ENST00000000002", "gene_id": "ENSG2", "gene_symbol": "G2", "biotype": "protein_coding"},
        {"protein_id": "P3", "transcript_id": "ENST00000000003", "gene_id": "ENSG3", "gene_symbol": "G3", "biotype": "protein_coding"},
    ])
    tx_tpm = {"ENST00000000001": 10.0, "ENST00000000002": 30.0, "ENST00000000003": 5.0}
    tx_tr = pd.DataFrame([
        {"transcript_id": "ENST00000000001", "ln_translation_efficiency_residual": 0.5, "units": "ln_compositional_regression_residual"},
        {"transcript_id": "ENST00000000002", "ln_translation_efficiency_residual": -0.2, "units": "ln_compositional_regression_residual"},
        {"transcript_id": "ENST00000000003", "ln_translation_efficiency_residual": 0.0, "units": "ln_compositional_regression_residual"},
    ])
    extra_peps = pd.DataFrame([
        {"peptide": "YLQPRTFLL", "n_flank": "QQQAAA", "c_flank": "VVVGGG", "transcript_id": "ENST00000000001", "alt_tpm": 25.0},
    ])
    alleles = ["HLA-A*02:01", "HLA-B*07:02"]

    full_dir = tmp_path / "archive_full"
    compact_dir = tmp_path / "archive_compact"

    arch_full = predict_proteome(
        output_dir=full_dir,
        sequences=seqs,
        transcript_metadata=tx_meta,
        extra_peptides=extra_peps,
        alleles=alleles,
        predictors=[_FlankAwarePMHCStub(), _FlankBlindPMHCStub(), _FlankAwareProcessingStub()],
        lengths=(8, 9),
        flank_length=15,
        transcript_tpm=tx_tpm,
        transcript_translation=tx_tr,
        translation_model="table",
        occurrences_storage="full",
        store_flanks=True,
        compact_ids=False,
        backend="local",
        live_progress=False,
    )
    arch_compact = predict_proteome(
        output_dir=compact_dir,
        sequences=seqs,
        transcript_metadata=tx_meta,
        extra_peptides=extra_peps,
        alleles=alleles,
        predictors=[_FlankAwarePMHCStub(), _FlankBlindPMHCStub(), _FlankAwareProcessingStub()],
        lengths=(8, 9),
        flank_length=15,
        transcript_tpm=tx_tpm,
        transcript_translation=tx_tr,
        translation_model="table",
        occurrences_storage="compact",
        store_flanks=False,
        compact_ids=True,
        backend="local",
        live_progress=False,
    )
    assert isinstance(arch_full, ProteomeArchive)
    assert isinstance(arch_compact, ProteomeArchive)

    # Verify compact on-disk schema
    assert pq.read_schema(compact_dir / "peptide_occurrences.parquet").names == list(COMPACT_OCCURRENCE_COLUMNS)
    assert arch_compact.manifest["storage"]["occurrences_storage"] == "compact"
    assert arch_compact.manifest["storage"]["store_flanks"] is False
    assert arch_compact.manifest["storage"]["compact_ids"] is True

    # Verify restored contexts, occurrences, pMHC, processing, and materialized sample tables match identically!
    pd.testing.assert_frame_equal(
        arch_compact.contexts().sort_values(["peptide", "n_flank", "c_flank"]).reset_index(drop=True),
        arch_full.contexts().sort_values(["peptide", "n_flank", "c_flank"]).reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        rtol=1e-5,
    )
    assert sorted(arch_compact.occurrences().itertuples(index=False, name=None)) == sorted(
        arch_full.occurrences().itertuples(index=False, name=None)
    )

    for pred_name in ("stub-flanked-pmhc", "stub-blind-pmhc"):
        df_c = arch_compact.pmhc(pred_name).sort_values(["peptide", "allele"]).reset_index(drop=True)
        df_f = arch_full.pmhc(pred_name).sort_values(["peptide", "allele"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(df_c, df_f, check_dtype=False, check_exact=False, rtol=1e-5)

    proc_c = arch_compact.processing("stub-flanked-proc").sort_values(["peptide", "n_flank", "c_flank"]).reset_index(drop=True)
    proc_f = arch_full.processing("stub-flanked-proc").sort_values(["peptide", "n_flank", "c_flank"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(proc_c, proc_f, check_dtype=False, check_exact=False, rtol=1e-5)

    mat_c = arch_compact.materialize_sample_table().sort_values(["peptide", "n_flank", "c_flank", "allele"]).reset_index(drop=True)
    mat_f = arch_full.materialize_sample_table().sort_values(["peptide", "n_flank", "c_flank", "allele"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(mat_c, mat_f, check_dtype=False, check_exact=False, rtol=1e-5)

    # Verify incremental resume adding a 3rd allele onto the compact flankless archive
    flanked_stub = _FlankAwarePMHCStub()
    arch_resumed = predict_proteome(
        output_dir=compact_dir,
        sequences=seqs,
        transcript_metadata=tx_meta,
        extra_peptides=extra_peps,
        alleles=[*alleles, "HLA-A*03:01"],
        predictors=[flanked_stub],
        lengths=(8, 9),
        flank_length=15,
        transcript_tpm=tx_tpm,
        transcript_translation=tx_tr,
        translation_model="table",
        occurrences_storage="compact",
        store_flanks=False,
        compact_ids=True,
        resume=True,
        backend="local",
        live_progress=False,
    )
    assert isinstance(arch_resumed, ProteomeArchive)
    # Only the 3rd allele should have been invoked on the predictor!
    scored_alleles = {al for call_als, _ in flanked_stub.calls for al in call_als}
    assert scored_alleles == {"HLA-A*03:01"}
    assert set(arch_resumed.pmhc_alleles("stub-flanked-pmhc")) == {
        "HLA-A*02:01",
        "HLA-B*07:02",
        "HLA-A*03:01",
    }

    # Verify occurrences_storage="none" omits peptide_occurrences.parquet cleanly
    none_dir = tmp_path / "archive_none"
    arch_none = predict_proteome(
        output_dir=none_dir,
        sequences=seqs,
        alleles=["HLA-A*02:01"],
        predictors=[_FlankBlindPMHCStub()],
        lengths=(8,),
        translation_model="none",
        occurrences_storage="none",
        store_flanks=False,
        backend="local",
        live_progress=False,
    )
    assert isinstance(arch_none, ProteomeArchive)
    assert not (none_dir / "peptide_occurrences.parquet").exists()
    assert not arch_none.pmhc("stub-blind-pmhc").empty

    # Verify plan_proteome_run computes exact flank-aware counts without materializing occurrences
    plan = plan_proteome_run(
        sequences=seqs,
        alleles=alleles,
        predictors=[_FlankAwarePMHCStub(), _FlankAwareProcessingStub()],
        lengths=(8, 9),
        flank_length=15,
        translation_model="none",
        backend="local",
    )
    assert plan.per_predictor_stats["stub-flanked-proc"]["n_skipped_c_flank"] > 0
    assert plan.per_predictor_stats["stub-flanked-pmhc"]["n_unique_inputs"] > 0


def test_exclude_by_vectorized_parity_across_lengths_boundaries_and_non_ascii(monkeypatch):
    from topiary import inputs as inputs_mod

    # Tiny chunk size exercises multi-chunk scanning + boundary straddling
    monkeypatch.setattr(inputs_mod, "_EXCLUDE_SCAN_CHUNK", 11)

    ref = {
        "heart1": "AAAASIINFEKLGGGG",
        "heart2": "TTTTYLQPRTFLLVVVV",
        "lung1": "MNPQRSTVWYACDEFGHIKLMNPQ",
        "short": "QWERT",
    }
    peptides = [
        "SIINFEKL",           # exact 8-mer in heart1
        "ASIINFEKL",          # 9-mer containing 8-mer SIINFEKL (substring hit, exact hit)
        "ZSIINFEKLZ",         # 10-mer containing 8-mer SIINFEKL (substring hit, not exact)
        "GGGGTTTT",           # crosses heart1|heart2 boundary -> MUST NOT match!
        "GGGTTTTY",           # crosses heart1|heart2 boundary -> MUST NOT match!
        "YLQPRTFLL",          # exact 9-mer in heart2
        "MNPQRSTVWYACDE",     # exact 14-mer (>8) in lung1
        "QWERT",              # exact 5-mer (<8) in short
        "NOVELPEPT",          # not present anywhere
        "NOVEL8AA",           # not present anywhere
        "siinfekl",           # lowercase -> case-sensitive mismatch
    ]
    df = pd.DataFrame({"peptide": peptides, "score": range(len(peptides))})

    # Exact mode
    exact_out = exclude_by(df, ref, mode="exact")
    assert exact_out["peptide"].tolist() == [
        "ZSIINFEKLZ",
        "GGGGTTTT",
        "GGGTTTTY",
        "NOVELPEPT",
        "NOVEL8AA",
        "siinfekl",
    ]

    # Substring mode k=8 (default)
    sub8_out = exclude_by(df, ref, mode="substring", min_kmer=8)
    assert sub8_out["peptide"].tolist() == [
        "GGGGTTTT",
        "GGGTTTTY",
        "QWERT",
        "NOVELPEPT",
        "NOVEL8AA",
        "siinfekl",
    ]

    # Substring mode k=5 (< 8 path)
    sub5_out = exclude_by(df, ref, mode="substring", min_kmer=5)
    assert "QWERT" not in set(sub5_out["peptide"])
    assert "GGGGTTTT" in set(sub5_out["peptide"])  # boundary still respected

    # Non-ASCII fallback matches exact semantics
    non_ascii_ref = {"p1": "AAAA\u00e9SIINFEKL"}
    na_df = pd.DataFrame({"peptide": ["\u00e9SIINFEK", "NOVELPEP"]})
    na_out = exclude_by(na_df, non_ascii_ref, mode="exact")
    assert na_out["peptide"].tolist() == ["NOVELPEP"]


def test_prepared_transcript_abundance_and_vectorized_synthesis_parity():
    pep_tx = pd.DataFrame([
        # P1 encoded by 2 coding transcripts + 1 retained_intron (excluded) + duplicate row
        {"peptide": "SIINFEKL", "transcript_id": "ENST00000000001.2", "biotype": "protein_coding"},
        {"peptide": "SIINFEKL", "transcript_id": "ENST00000000001.2", "biotype": "protein_coding"},
        {"peptide": "SIINFEKL", "transcript_id": "ENST00000000002.1", "biotype": "protein_coding"},
        {"peptide": "SIINFEKL", "transcript_id": "ENST00000000003.1", "biotype": "retained_intron"},
        # P2 encoded ONLY by a non-coding transcript -> preserved with 0 coding transcripts
        {"peptide": "NONCODEP", "transcript_id": "ENST00000000003.1", "biotype": "nonsense_mediated_decay"},
        # P3 encoded by one measured + one missing-translation transcript (with unavailable_reason)
        {"peptide": "PARTIALP", "transcript_id": "ENST00000000001.2", "biotype": "protein_coding"},
        {"peptide": "PARTIALP", "transcript_id": "ENST00000000004.1", "biotype": "protein_coding"},
        # P4 encoded by a transcript with NaN (unmeasured) TPM -> peptide_tpm & synthesis NaN
        {"peptide": "UNMEASP1", "transcript_id": "ENST00000000005.1", "biotype": "protein_coding"},
    ])
    tx_tpm = {
        "ENST00000000001.2": 10.0,
        "ENST00000000002.1": 30.0,
        "ENST00000000004.1": 20.0,
        "ENST00000000005.1": float("nan"),
    }
    tx_tr = pd.DataFrame([
        {"transcript_id": "ENST00000000001.2", "ln_translation_efficiency_residual": 0.5, "unavailable_reason": pd.NA, "units": "ln_compositional_regression_residual"},
        {"transcript_id": "ENST00000000002.1", "ln_translation_efficiency_residual": -0.5, "unavailable_reason": pd.NA, "units": "ln_compositional_regression_residual"},
        {"transcript_id": "ENST00000000004.1", "ln_translation_efficiency_residual": float("nan"), "unavailable_reason": "missing_5utr", "units": "ln_compositional_regression_residual"},
        {"transcript_id": "ENST00000000005.1", "ln_translation_efficiency_residual": 0.2, "unavailable_reason": pd.NA, "units": "ln_compositional_regression_residual"},
    ])

    full_res = predict_protein_synthesis_rate(
        pep_tx, transcript_tpm=tx_tpm, transcript_translation=tx_tr
    )
    assert full_res["peptide"].tolist() == ["SIINFEKL", "NONCODEP", "PARTIALP", "UNMEASP1"]

    r0 = full_res.iloc[0]
    w1, w2 = math.exp(0.5), math.exp(-0.5)
    assert math.isclose(r0["peptide_tpm"], 40.0)
    assert math.isclose(r0["relative_protein_synthesis_rate"], 10.0 * w1 + 30.0 * w2)
    assert math.isclose(r0["relative_translation_weight"], (10.0 * w1 + 30.0 * w2) / 40.0)
    assert r0["n_encoding_coding_transcripts"] == 2
    assert r0["n_expressed_coding_transcripts"] == 2
    assert r0["n_translation_matched_transcripts"] == 2
    assert r0["n_translation_missing_transcripts"] == 0

    r1 = full_res.iloc[1]
    assert r1["peptide_tpm"] == 0.0
    assert r1["n_encoding_coding_transcripts"] == 0
    assert math.isnan(r1["relative_translation_weight"])

    r2 = full_res.iloc[2]
    assert math.isclose(r2["peptide_tpm"], 30.0)
    assert math.isclose(r2["relative_protein_synthesis_rate"], 10.0 * w1 + 20.0 * 1.0)
    assert math.isclose(r2["relative_translation_weight"], w1)
    assert r2["unavailable_reasons"] == "missing_5utr"

    r3 = full_res.iloc[3]
    assert math.isnan(r3["peptide_tpm"])
    assert math.isnan(r3["relative_protein_synthesis_rate"])
    assert math.isclose(r3["relative_translation_weight"], math.exp(0.2))

    # PreparedTranscriptAbundance streaming batches match monolithic call identically
    prepared = prepare_transcript_abundance(transcript_tpm=tx_tpm, transcript_translation=tx_tr)
    batch_a = prepared.predict(pep_tx.iloc[:4], require_release_match=False)
    batch_b = prepared.predict(pep_tx.iloc[4:], require_release_match=False)
    stitched = pd.concat([batch_a, batch_b], ignore_index=True)
    pd.testing.assert_frame_equal(stitched, full_res)

    # DNA-only mode (transcript_tpm=None) with log2 scale
    dna_res = predict_protein_synthesis_rate(
        pep_tx.iloc[:3],
        transcript_tpm=None,
        transcript_translation={"ENST00000000001.2": 1.0, "ENST00000000002.1": -1.0},
        translation_units="log2_translation_efficiency",
    )
    assert math.isnan(dna_res.iloc[0]["peptide_tpm"])
    assert math.isnan(dna_res.iloc[0]["protein_synthesis_rate"])
    assert math.isclose(dna_res.iloc[0]["translation_rate"], 0.5 * (2.0 + 0.5))


def test_compute_auroc_vectorized_ties_parity():
    def _pairwise_auroc(y, s):
        y = np.asarray(y, dtype=int)
        s = np.nan_to_num(np.asarray(s, dtype=float), nan=-1e12, posinf=1e12, neginf=-1e12)
        pos = s[y == 1]
        neg = s[y == 0]
        if len(pos) == 0 or len(neg) == 0:
            return 0.5
        wins = np.sum(pos[:, None] > neg[None, :])
        ties = np.sum(pos[:, None] == neg[None, :])
        return float((wins + 0.5 * ties) / (len(pos) * len(neg)))

    rng = np.random.default_rng(7)
    # Heavy tie runs simulating float16-quantized scores
    y = rng.integers(0, 2, size=300)
    scores = rng.choice([0.0, 0.01, 0.02, 0.05, 0.1, 0.5, 1.0, np.nan], size=300)
    assert math.isclose(compute_auroc(y, scores), _pairwise_auroc(y, scores), rel_tol=1e-12, abs_tol=1e-12)
    assert compute_auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert compute_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0


def test_ensembl_fasta_fastpath_and_bulk_sqlite_transcript_offsets(tmp_path):
    """Direct pep.all.fa.gz parsing, Ensembl 75 gene_symbol backfill, transcript_biotype filtering, and bulk SQLite UTR/CDS offsets (#1020)."""
    import contextlib
    import gzip
    import sqlite3
    from types import SimpleNamespace

    from topiary.proteome import load_proteome_corpus
    from topiary.proteome.corpus import _load_ensembl_protein_rows

    # Build a realistic mini PyEnsembl SQLite DB with:
    # - ENST000001 (+ strand, 2 exons, split start codon across exon 1/2: 2bp + 1bp, 5'UTR=2, CDS=12, 3'UTR=3 -> cDNA len 17)
    # - ENST000002 (- strand, 2 exons, complete 3bp start/stop: 5'UTR=3, CDS=9, 3'UTR=2 -> cDNA len 14)
    # - ENST000003 (incomplete: missing stop codon -> excluded from transcripts_df)
    # - ENST000004 (nonsense_mediated_decay -> excluded by exclude_noncoding=True)
    db_path = tmp_path / "mini_ensembl.db"
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        conn.execute("CREATE TABLE gene (gene_id TEXT, gene_name TEXT)")
        conn.execute("CREATE TABLE exon (transcript_id TEXT, strand TEXT, start INT, end INT)")
        conn.execute("CREATE TABLE start_codon (transcript_id TEXT, strand TEXT, start INT, end INT)")
        conn.execute("CREATE TABLE stop_codon (transcript_id TEXT, strand TEXT, start INT, end INT)")
        conn.execute(
            "CREATE TABLE CDS (protein_id TEXT, transcript_id TEXT, gene_id TEXT, gene_name TEXT, "
            "transcript_biotype TEXT, protein_version TEXT, transcript_version TEXT)"
        )

        conn.executemany(
            "INSERT INTO gene VALUES (?, ?)",
            [("ENSG0001", "GENE1"), ("ENSG0002", "GENE2"), ("ENSG0003", "GENE3"), ("ENSG0004", "NMD4")],
        )
        # ENST000001 (+): exon1=[100..103] (4bp: spliced 0..3), exon2=[200..212] (13bp: spliced 4..16), total=17
        # start_codon split: [102..103] (spliced 2,3) + [200..200] (spliced 4) -> utr5=2
        # stop_codon: [207..209] (spliced 11,12,13) -> cds_end=14, cds=12, utr3=3
        conn.executemany(
            "INSERT INTO exon VALUES (?, ?, ?, ?)",
            [
                ("ENST000001", "+", 100, 103),
                ("ENST000001", "+", 200, 212),
                # ENST000002 (-): exon1=[500..505] (6bp: spliced 0..5, 505->0..500->5),
                # exon2=[400..407] (8bp: spliced 6..13, 407->6..400->13), total=14
                # start_codon: [500..502] -> spliced 3,4,5 -> utr5=3
                # stop_codon: [402..404] -> spliced 9,10,11 -> cds_end=12, cds=9, utr3=2
                ("ENST000002", "-", 400, 407),
                ("ENST000002", "-", 500, 505),
                ("ENST000003", "+", 600, 620),
                ("ENST000004", "+", 700, 720),
            ],
        )
        conn.executemany(
            "INSERT INTO start_codon VALUES (?, ?, ?, ?)",
            [
                ("ENST000001", "+", 102, 103),
                ("ENST000001", "+", 200, 200),
                ("ENST000002", "-", 500, 502),
                ("ENST000003", "+", 602, 604),
                ("ENST000004", "+", 702, 704),
            ],
        )
        conn.executemany(
            "INSERT INTO stop_codon VALUES (?, ?, ?, ?)",
            [
                ("ENST000001", "+", 207, 209),
                ("ENST000002", "-", 402, 404),
                ("ENST000004", "+", 711, 713),
            ],
        )
        conn.executemany(
            "INSERT INTO CDS VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("ENSP0001", "ENST000001", "ENSG0001", "GENE1", "protein_coding", "1", "2"),
                ("ENSP0002", "ENST000002", "ENSG0002", "GENE2", "protein_coding", "1", "1"),
                ("ENSP0003", "ENST000003", "ENSG0003", "GENE3", "protein_coding", "1", "1"),
                ("ENSP0004", "ENST000004", "ENSG0004", "NMD4", "nonsense_mediated_decay", "1", "1"),
            ],
        )
        conn.commit()

        def _col_exists(table: str, col: str) -> bool:
            cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            return col in cols

        db_stub = SimpleNamespace(connection=conn, column_exists=_col_exists)

        # 1. Ensembl 115-style pep.all.fa.gz + cdna.all.fa.gz (with unused ncrna.fa.gz skipped!)
        pep_gz = tmp_path / "Homo_sapiens.GRCh38.pep.all.fa.gz"
        with gzip.open(pep_gz, "wt", encoding="utf-8") as fh:
            fh.write(
                ">ENSP0001.1 pep chromosome:GRCh38:1:100:212:1 gene:ENSG0001.3 transcript:ENST000001.2 "
                "gene_biotype:protein_coding transcript_biotype:protein_coding gene_symbol:GENE1 description:d1\n"
                "MAAAAAAAA\n"
                ">ENSP0002.1 pep chromosome:GRCh38:1:400:505:-1 gene:ENSG0002.1 transcript:ENST000002.1 "
                "gene_biotype:protein_coding transcript_biotype:protein_coding gene_symbol:GENE2\n"
                "MCCCCCCCC*\n"
                ">ENSP0003.1 pep chromosome:GRCh38:1:600:620:1 gene:ENSG0003.1 transcript:ENST000003.1 "
                "gene_biotype:protein_coding transcript_biotype:protein_coding gene_symbol:GENE3\n"
                "MDDDDDDDD\n"
                ">ENSP0004.1 pep chromosome:GRCh38:1:700:720:1 gene:ENSG0004.1 transcript:ENST0004.1 "
                "gene_biotype:protein_coding transcript_biotype:nonsense_mediated_decay gene_symbol:NMD4\n"
                "MEEEEEEEE\n"
            )
        cdna_gz = tmp_path / "Homo_sapiens.GRCh38.cdna.all.fa.gz"
        with gzip.open(cdna_gz, "wt", encoding="utf-8") as fh:
            fh.write(
                ">ENST000001.2 cdna\n" + "AA" + "ATGAAACCCGGG" + "TTT" + "\n"
                ">ENST000002.1 cdna\n" + "CCC" + "ATGGGGTAA" + "GG" + "\n"
                ">ENST000003.1 cdna\n" + "AA" + "ATGGGGCCC" + "\n"
                ">ENST000004.1 cdna\n" + "AA" + "ATGGGGCCCTAA" + "AAA" + "\n"
            )
        ncrna_gz = tmp_path / "Homo_sapiens.GRCh38.ncrna.fa.gz"
        with gzip.open(ncrna_gz, "wt", encoding="utf-8") as fh:
            fh.write(">ENST999999.1 ncrna\nACGTACGT\n")

        def _forbid_tx_by_id(tid):
            raise AssertionError(f"Per-transcript transcript_by_id({tid!r}) must not be called in bulk path")

        genome_stub = SimpleNamespace(
            release=115,
            reference_name="GRCh38",
            db=db_stub,
            protein_sequences=SimpleNamespace(fasta_paths=[str(pep_gz)]),
            transcript_sequences=SimpleNamespace(fasta_paths=[str(cdna_gz), str(ncrna_gz)]),
            transcript_by_id=_forbid_tx_by_id,
        )

        corpus = load_proteome_corpus(
            species="human",
            genome=genome_stub,
            exclude_noncoding=True,
            include_transcript_sequences=True,
        )
        # NMD4 was properly filtered out via transcript_biotype (regression check!)
        assert sorted(corpus.proteins_df["protein_id"].tolist()) == ["ENSP0001", "ENSP0002", "ENSP0003"]
        assert corpus.proteins_df.loc[corpus.proteins_df["protein_id"] == "ENSP0002", "sequence"].iloc[0] == "MCCCCCCCC"
        assert corpus.transcripts_df is not None
        tx_by_id = corpus.transcripts_df.set_index("transcript_id")
        # Split-codon + strand transcript
        assert int(tx_by_id.loc["ENST000001.2", "utr5_size"]) == 2
        assert int(tx_by_id.loc["ENST000001.2", "cds_size"]) == 12
        assert int(tx_by_id.loc["ENST000001.2", "utr3_size"]) == 3
        # Minus-strand transcript
        assert int(tx_by_id.loc["ENST000002.1", "utr5_size"]) == 3
        assert int(tx_by_id.loc["ENST000002.1", "cds_size"]) == 9
        assert int(tx_by_id.loc["ENST000002.1", "utr3_size"]) == 2
        # Incomplete ENST000003 excluded
        assert "ENST000003.1" not in tx_by_id.index

        # 2. Ensembl 75-style FASTA without gene_symbol: backfills from SQLite gene table
        pep75_gz = tmp_path / "Homo_sapiens.GRCh37.75.pep.all.fa.gz"
        with gzip.open(pep75_gz, "wt", encoding="utf-8") as fh:
            fh.write(
                ">ENSP0001 pep:known chromosome:GRCh37:1:100:212:1 gene:ENSG0001 transcript:ENST000001 "
                "transcript_biotype:protein_coding\nMAAAAAAAA\n"
            )
        genome75 = SimpleNamespace(
            db=db_stub,
            protein_sequences=SimpleNamespace(fasta_paths=[str(pep75_gz)]),
        )
        df75, _ = _load_ensembl_protein_rows(genome75, include_transcript_sequences=False)
        assert df75.iloc[0]["gene_symbol"] == "GENE1"
        assert df75.iloc[0]["biotype"] == "protein_coding"

        # 3. Non-Ensembl FASTA falls back to SQLite CDS path and STILL populates transcript_biotype
        custom_fa = tmp_path / "custom.fa"
        custom_fa.write_text(">ENSP0001.1\nMAAAAAAAA\n>ENSP0004.1\nMEEEEEEEE\n", encoding="utf-8")
        genome_cds = SimpleNamespace(
            db=db_stub,
            protein_sequences=SimpleNamespace(
                fasta_paths=[str(custom_fa)],
                fasta_dictionary={"ENSP0001.1": "MAAAAAAAA", "ENSP0004.1": "MEEEEEEEE"},
            ),
        )
        df_cds, _ = _load_ensembl_protein_rows(genome_cds, include_transcript_sequences=False)
        bt_map = dict(zip(df_cds["protein_id"], df_cds["biotype"], strict=True))
        assert bt_map["ENSP0001"] == "protein_coding"
        assert bt_map["ENSP0004"] == "nonsense_mediated_decay"


def test_dry_run_skips_transcript_sequences_and_fast_estimates_large_proteome(tmp_path, monkeypatch):
    """dry_run=True skips include_transcript_sequences, and estimate_proteome_context_counts captures splice-isoform sharing (#1020)."""
    from topiary.proteome import (
        ProteomeCorpus,
        estimate_proteome_context_counts,
        load_proteome_corpus,
        plan_proteome_run,
        predict_proteome,
        resolve_predictor_capability,
    )

    # 1. Verify dry_run=True passes include_transcript_sequences=False even for translation_model='simple'
    seen_flags: list[bool] = []
    orig_loader = load_proteome_corpus

    def _spy_loader(*args, **kwargs):
        seen_flags.append(bool(kwargs.get("include_transcript_sequences", False)))
        return orig_loader(
            species="human",
            sequences={"P1": "MERRRLWGSIQSRYISMSVWTSPRRLVELAGQSLLKDEALAIAALELLPREL"},
        )

    monkeypatch.setattr("topiary.proteome.pipeline.load_proteome_corpus", _spy_loader)
    plan_dry = predict_proteome(
        output_dir=tmp_path / "dry_tx_skip",
        species="human",
        alleles=["HLA-A*02:01"],
        predictors=["mhcflurry"],
        lengths=(9,),
        translation_model="simple",
        backend="local",
        dry_run=True,
    )
    assert seen_flags == [False]
    assert plan_dry.translation_model == "simple"

    # 2. Gene-stratified estimator accurately reflects 4x within-gene splice-isoform redundancy
    rng = np.random.default_rng(123)
    aas = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    rows = []
    for g_idx in range(60):
        base = "".join(rng.choice(aas, size=80))
        # 4 splice isoforms sharing 65/80 residues -> true unique peptides << raw windows
        for iso in range(4):
            alt_tail = "".join(rng.choice(aas, size=15))
            rows.append({
                "protein_id": f"ENSP{g_idx:04d}_{iso}",
                "transcript_id": f"ENST{g_idx:04d}_{iso}",
                "gene_id": f"ENSG{g_idx:04d}",
                "gene_symbol": f"G{g_idx}",
                "biotype": "protein_coding",
                "orf_source": "ensembl",
                "sequence": base[:65] + alt_tail,
            })
    from topiary.proteome.corpus import _assign_seq_ids

    prots_df = _assign_seq_ids(pd.DataFrame(rows))
    syn_corpus = ProteomeCorpus(
        proteins_df=prots_df,
        provenance={
            "corpus_mode": "ensembl",
            "species": "homo_sapiens",
            "protein_count": len(prots_df),
            "unique_sequence_count": int(prots_df["seq_id"].nunique()),
        },
    )
    caps = [
        resolve_predictor_capability("mhcflurry"),
        resolve_predictor_capability("mhcflurry-no-flank"),
        resolve_predictor_capability("pepsickle"),
    ]
    _, exact_ctx, exact_stats = extract_peptide_contexts(
        syn_corpus,
        lengths=(8, 9, 10, 11, 12),
        flank_length=15,
        include_occurrences=False,
        include_flanks=False,
    )
    est_stats, est_pp, est_c1, est_c2 = estimate_proteome_context_counts(
        syn_corpus,
        caps,
        lengths=(8, 9, 10, 11, 12),
        class1_lengths=(8, 9, 10, 11, 12),
        class2_lengths=(),
        flank_length=15,
        sample_genes=30,
    )
    assert est_stats["estimated"] is True
    assert est_c2 == 0
    # Must match exact isoform-compressed unique peptide count within 15% (would be ~3x off without gene grouping!)
    exact_peps = int(exact_stats["n_unique_peptides"])
    est_peps = int(est_stats["n_unique_peptides"])
    assert abs(est_peps - exact_peps) / exact_peps < 0.15
    assert est_pp["mhcflurry"]["n_unique_inputs"] >= est_pp["mhcflurry-no-flank"]["n_unique_inputs"]
    assert est_pp["pepsickle"]["n_skipped_c_flank"] > 0
    assert est_c1 == est_stats["n_unique_contexts"]

    # 3. Verify plan_proteome_run switches cleanly to fast estimate when corpus exceeds threshold
    big_rows = []
    for g_idx in range(520):
        base = "".join(rng.choice(aas, size=60))
        for iso in range(4):
            big_rows.append({
                "protein_id": f"BIGP{g_idx:04d}_{iso}",
                "transcript_id": f"BIGT{g_idx:04d}_{iso}",
                "gene_id": f"BIGG{g_idx:04d}",
                "gene_symbol": f"BG{g_idx}",
                "biotype": "protein_coding",
                "orf_source": "ensembl",
                "sequence": base[:45] + "".join(rng.choice(aas, size=15)),
            })
    big_prots = _assign_seq_ids(pd.DataFrame(big_rows))
    big_corpus = ProteomeCorpus(
        proteins_df=big_prots,
        provenance={
            "corpus_mode": "ensembl",
            "species": "homo_sapiens",
            "protein_count": len(big_prots),
            "unique_sequence_count": int(big_prots["seq_id"].nunique()),
        },
    )
    assert big_corpus.unique_sequences.shape[0] > 2000
    monkeypatch.setattr(
        "topiary.proteome.pipeline.extract_peptide_contexts",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Full extract_peptide_contexts must not run on large dry-run")),
    )
    big_plan = plan_proteome_run(
        species="human",
        alleles=["HLA-A*02:01"],
        predictors=["mhcflurry", "mhcflurry-no-flank"],
        lengths=(9,),
        translation_model="none",
        backend="local",
        corpus=big_corpus,
    )
    assert big_plan.extraction_stats["estimated"] is True
    assert "estimated from" in big_plan.format_summary()
