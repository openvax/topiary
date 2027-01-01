"""Twin-conformance and end-to-end tests for Parakeet self-proteome kernels."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from topiary import SelfProteome
from topiary.amino_acids import (
    AA21_AMINO_ACIDS,
    ENCODED_AMINO_ACIDS,
    _ASCII_ENCODING_LUT,
    blosum62_distance_matrix,
    encode_amino_acids,
)
from topiary.self_kernels import (
    CODE_TO_ASCII,
    decode_kmer_keys,
    encode_kmer_keys,
    extract_byte_windows,
    hamming_within_radius,
    levenshtein_within_radius,
    nearest_blosum62,
    nearest_hamming,
    pack_single_peptide,
    packed_1del_neighbors,
    packed_1ins_neighbors,
    packed_1sub_neighbors,
    parakeet_available,
)


def _require_parakeet():
    if not parakeet_available():
        pytest.skip("No native Parakeet backend available in this environment")


def test_import_topiary_does_not_eagerly_import_parakeet():
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, topiary; assert 'parakeet' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_parakeet_probe_uses_only_the_selected_backend_after_torch():
    # An unwanted OpenMP initialization aborts Python before an exception
    # can be raised. Keep this import-order check in a fresh interpreter.
    proc = subprocess.run(
        [sys.executable, "-c", """
from importlib.util import find_spec
if find_spec("torch"):
    import torch
import parakeet
from topiary.self_kernels import parakeet_available
with parakeet.options(backend="c"):
    assert parakeet_available()
with parakeet.options(backend="python"):
    assert not parakeet_available()
"""],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("length", [1, 8, 9, 12])
def test_encode_and_decode_kmer_keys_parakeet_matches_numpy(length):
    _require_parakeet()
    seqs = [
        "SIINFEKLAAAU*XBJZO",
        "AC",  # shorter than 8/9/12
        "SIINFEKL" * 3,
        "MKLUGVFTL" + "A" * 20,
    ]
    lens = np.array([len(s) for s in seqs], dtype=np.int64)
    starts = np.zeros(len(seqs) + 1, dtype=np.int64)
    starts[1:] = np.cumsum(lens)
    raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8)
    codes = _ASCII_ENCODING_LUT[raw]
    counts = np.maximum(lens - length + 1, 0)
    occ_offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
    occ_offsets[1:] = np.cumsum(counts)

    k_np, r_np, p_np = encode_kmer_keys(codes, starts, occ_offsets, length, backend="numpy")
    k_pk, r_pk, p_pk = encode_kmer_keys(codes, starts, occ_offsets, length, backend="parakeet")
    assert np.array_equal(k_pk, k_np)
    assert np.array_equal(r_pk, r_np)
    assert np.array_equal(p_pk, p_np)

    dec_np = decode_kmer_keys(k_np, length, backend="numpy")
    dec_pk = decode_kmer_keys(k_pk, length, backend="parakeet")
    assert np.array_equal(dec_pk, dec_np)
    for row_idx in range(len(k_np)):
        rec = int(r_np[row_idx])
        pos = int(p_np[row_idx])
        expected_str = seqs[rec][pos:pos + length]
        actual_str = CODE_TO_ASCII[dec_pk[row_idx]].tobytes().decode("ascii")
        assert actual_str == expected_str


@pytest.mark.parametrize("length", [9, 13, 15, 25])
def test_extract_byte_windows_parakeet_matches_numpy(length):
    _require_parakeet()
    seqs = [
        "SIIN?EKL1234567890ABCDEFGHIJK",
        "SHORT",
        "ACDEFGHIKLMNPQRSTVWYU*X-?" * 2,
    ]
    lens = np.array([len(s) for s in seqs], dtype=np.int64)
    starts = np.zeros(len(seqs) + 1, dtype=np.int64)
    starts[1:] = np.cumsum(lens)
    raw = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8)
    counts = np.maximum(lens - length + 1, 0)
    occ_offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
    occ_offsets[1:] = np.cumsum(counts)

    w_np, r_np, p_np = extract_byte_windows(raw, starts, occ_offsets, length, backend="numpy")
    w_pk, r_pk, p_pk = extract_byte_windows(raw, starts, occ_offsets, length, backend="parakeet")
    assert np.array_equal(w_pk, w_np)
    assert np.array_equal(r_pk, r_np)
    assert np.array_equal(p_pk, p_np)


@pytest.mark.parametrize("length", [1, 8, 9, 15])
@pytest.mark.parametrize("n_q", [1, 7])
def test_nearest_blosum62_and_hamming_parakeet_matches_numpy(length, n_q):
    _require_parakeet()
    rng = np.random.default_rng(100 + length * 10 + n_q)
    # Include all 28 codes (canonical, B/J/Z, O/U/X/*, unknown=27) plus ties.
    refs = rng.integers(0, 28, size=(300, length), dtype=np.int8)
    # Duplicate several rows to force exact tie-breaking.
    refs[50] = refs[5]
    refs[250] = refs[5]
    queries = rng.integers(0, 28, size=(n_q, length), dtype=np.int8)
    queries[0] = refs[50]  # Exact match must resolve to earliest index 5.
    costs = blosum62_distance_matrix()

    idx_np, b_np, h_np = nearest_blosum62(queries, refs, costs, backend="numpy")
    idx_pk, b_pk, h_pk = nearest_blosum62(queries, refs, costs, backend="parakeet")
    assert np.array_equal(idx_pk, idx_np)
    assert np.array_equal(b_pk, b_np)
    assert np.array_equal(h_pk, h_np)
    assert idx_pk[0] == 5

    hidx_np, hd_np = nearest_hamming(queries, refs, backend="numpy")
    hidx_pk, hd_pk = nearest_hamming(queries, refs, backend="parakeet")
    assert np.array_equal(hidx_pk, hidx_np)
    assert np.array_equal(hd_pk, hd_np)
    assert hidx_pk[0] == 5


def test_nearest_blosum62_selenocysteine_u_tiebreak_in_parakeet():
    """Exact U self match (BLOSUM=15, Hamming=0) must beat 1-mismatch (BLOSUM=15, Hamming=1)."""
    _require_parakeet()
    refs = encode_amino_acids(["SIINAEKL", "SIINUEKL", "SIINWEKL"], 8)
    queries = encode_amino_acids(["SIINUEKL"], 8)
    costs = blosum62_distance_matrix()

    idx_np, b_np, h_np = nearest_blosum62(queries, refs, costs, backend="numpy")
    idx_pk, b_pk, h_pk = nearest_blosum62(queries, refs, costs, backend="parakeet")
    assert np.array_equal(idx_pk, idx_np)
    assert np.array_equal(b_pk, b_np)
    assert np.array_equal(h_pk, h_np)
    assert idx_pk[0] == 1
    assert b_pk[0] == 15
    assert h_pk[0] == 0


@pytest.mark.parametrize("radius", [0, 1, 2, 3])
def test_hamming_within_radius_parakeet_matches_numpy_and_skips_non_aa21(radius):
    _require_parakeet()
    rng = np.random.default_rng(2025 + radius)
    refs = rng.integers(0, 20, size=(5000, 9), dtype=np.int8)
    q = encode_amino_acids(["SIINUEKLA"], 9)[0]
    # Plant exact, 1-sub, 2-sub, 3-sub, and non-AA21 distractors (X, B, *, ?).
    refs[10] = q
    refs[100] = encode_amino_acids(["SIINAEKLA"], 9)[0]  # d=1
    refs[200] = encode_amino_acids(["SIINAAKLA"], 9)[0]  # d=2
    refs[300] = encode_amino_acids(["SIINAAALA"], 9)[0]  # d=3
    refs[400] = encode_amino_acids(["SIINXEKL" + "A"], 9)[0]  # X -> unsupported
    refs[401] = encode_amino_acids(["SIINBEKL" + "A"], 9)[0]  # B -> unsupported
    refs[402] = encode_amino_acids(["SIIN*EKL" + "A"], 9)[0]  # * -> unsupported
    refs[403] = encode_amino_acids(["SIIN?EKL" + "A"], 9)[0]  # ? -> unsupported

    idx_np, d_np = hamming_within_radius(q, refs, radius, backend="numpy")
    idx_pk, d_pk = hamming_within_radius(q, refs, radius, backend="parakeet")
    assert np.array_equal(idx_pk, idx_np)
    assert np.array_equal(d_pk, d_np)
    assert set(idx_pk.tolist()).isdisjoint({400, 401, 402, 403})
    assert 10 in idx_pk.tolist()
    if radius >= 1:
        assert 100 in idx_pk.tolist()
    if radius >= 2:
        assert 200 in idx_pk.tolist()
    if radius >= 3:
        assert 300 in idx_pk.tolist()


@pytest.mark.parametrize("ref_len", [7, 8, 9, 10, 11])
@pytest.mark.parametrize("radius", [0, 1, 2, 3])
def test_levenshtein_within_radius_parakeet_matches_numpy(ref_len, radius):
    _require_parakeet()
    rng = np.random.default_rng(3030 + ref_len * 10 + radius)
    refs = rng.integers(0, 20, size=(3000, ref_len), dtype=np.int8)
    query_str = "SIINUEKLA"
    q = encode_amino_acids([query_str], len(query_str))[0]

    # Plant nearby edits at each length plus non-AA21 distractors.
    planted = {
        7: ["SIINKLA", "SIINUEK", "SIINUXK"],
        8: ["SIINUKLA", "SIINUEKL", "SIINXEKL"],
        9: ["SIINUEKLA", "SIINAEKLA", "SIINAAKLA", "SIINXEKL" + "A"],
        10: ["SIINUWEKLA", "ASIINUEKLA", "SIINUXEKLA"],
        11: ["AASIINUEKLA", "SIINUWWEKLA", "SIINUXWEKLA"],
    }
    for slot, pep in enumerate(planted[ref_len]):
        refs[50 + slot * 100] = encode_amino_acids([pep], ref_len)[0]

    idx_np, d_np = levenshtein_within_radius(q, refs, radius, backend="numpy")
    idx_pk, d_pk = levenshtein_within_radius(q, refs, radius, backend="parakeet")
    assert np.array_equal(idx_pk, idx_np)
    assert np.array_equal(d_pk, d_np)


@pytest.mark.parametrize("q_len", [64, 70])
def test_levenshtein_within_radius_long_queries_match_numpy(q_len):
    """64-aa hits Myers 1-word boundary; 70-aa exercises the 2-row DP fallback."""
    _require_parakeet()
    base = ("ACDEFGHIKLMNPQRSTVWY" * 4)[:q_len]
    mut1 = base[:10] + "U" + base[11:]
    mut2 = base[:5] + "WW" + base[7:]
    q = encode_amino_acids([base], q_len)[0]
    refs = encode_amino_acids([base, mut1, mut2, "A" * q_len], q_len)

    idx_np, d_np = levenshtein_within_radius(q, refs, 2, backend="numpy")
    idx_pk, d_pk = levenshtein_within_radius(q, refs, 2, backend="parakeet")
    assert np.array_equal(idx_pk, idx_np)
    assert np.array_equal(d_pk, d_np)
    assert idx_pk.tolist() == [0, 1, 2]
    assert d_pk.tolist() == [0, 1, 2]


def test_packed_1edit_neighbor_keys_match_string_enumeration():
    pep = "SIINUEKL"
    key = pack_single_peptide(pep)
    assert key is not None

    expected_subs = [
        pack_single_peptide(pep[:i] + aa + pep[i + 1:])
        for i, orig in enumerate(pep)
        for aa in AA21_AMINO_ACIDS
        if aa != orig
    ]
    assert packed_1sub_neighbors(key, len(pep)).tolist() == expected_subs

    expected_dels = [
        pack_single_peptide(pep[:i] + pep[i + 1:])
        for i in range(len(pep))
    ]
    assert packed_1del_neighbors(key, len(pep)).tolist() == expected_dels

    expected_ins = [
        pack_single_peptide(pep[:i] + aa + pep[i:])
        for i in range(len(pep) + 1)
        for aa in AA21_AMINO_ACIDS
    ]
    assert packed_1ins_neighbors(key, len(pep)).tolist() == expected_ins


def test_self_proteome_large_scale_parakeet_end_to_end():
    """Exercise auto-Parakeet thresholds (>= 4096 kmers) across build, nearest, and match_candidates."""
    _require_parakeet()
    rng = np.random.default_rng(77)
    alphabet = np.frombuffer(b"ACDEFGHIKLMNPQRSTVWY", dtype=np.uint8)
    # 120 proteins x 60 aa = ~6,000+ unique 8/9/10/15-mers -> triggers Parakeet automatically.
    proteins = {
        f"GENE{i}": alphabet[rng.integers(0, 20, size=60)].tobytes().decode("ascii")
        for i in range(120)
    }
    # Plant known shared peptide across two genes, a selenocysteine peptide,
    # a 1-del indel target, and a 2-edit neighbor.
    proteins["PLANT_A"] = "AAAAASIINFEKLGGGGG"
    proteins["PLANT_B"] = "CCCCCSIINFEKLTTTTT"
    proteins["PLANT_U"] = "DDDDDSIINUEKLEEEEE"
    proteins["PLANT_DEL"] = "FFFFFMIINFEKHHHHHH"  # 8-mer MIINFEKL missing L -> 1-del of MIINFEKLA? No, MIINFEK is 7-mer; MIINFEKH is 8-mer
    proteins["PLANT_LONG"] = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL"

    ref = SelfProteome.from_peptides(proteins, peptide_lengths=[8, 9, 10, 15])
    assert "SIINFEKL" in ref
    assert "siinfekl" in ref
    assert "ZZZZZZZZ" not in ref
    assert ref.provenance("SIINFEKL") == [("PLANT_A", "PLANT_A", 5), ("PLANT_B", "PLANT_B", 5)]
    assert ref._provenance["SIINFEKL"] == [("PLANT_A", "PLANT_A", 5), ("PLANT_B", "PLANT_B", 5)]
    assert len(ref._reference_peptides[15]) > 0

    # Nearest (BLOSUM62 & Hamming, with and without indels) including 15-mers.
    queries = ["SIINFEKL", "SIINUEKL", "SIINFEKM", "ACDEFGHIKLMNPQR", "MIINFEKHH"]
    for metric in ("blosum62", "hamming"):
        df = ref.nearest(queries, metric=metric, include_indels=True)
        assert df.loc[0, "self_nearest_peptide"] == "SIINFEKL"
        assert df.loc[0, "self_nearest_edit_distance"] == 0
        assert df.loc[0, "self_nearest_gene_id"] == "PLANT_A"
        assert df.loc[1, "self_nearest_peptide"] == "SIINUEKL"
        assert df.loc[1, "self_nearest_edit_distance"] == 0
        assert df.loc[3, "self_nearest_peptide"] == "ACDEFGHIKLMNPQR"
        assert df.loc[3, "self_nearest_edit_distance"] == 0

    # match_candidates across radius 0, 1, 2 (both Hamming and Levenshtein).
    mc_h1 = ref.match_candidates(["SIINFEKM"], max_mismatches=1)
    assert "SIINFEKL" in set(mc_h1.df["self_peptide"].dropna())
    assert mc_h1.df.loc[mc_h1.df["self_peptide"] == "SIINFEKL", "self_gene_id"].tolist() == [
        "PLANT_A", "PLANT_B",
    ]

    mc_h2 = ref.match_candidates(["SIINFAKM"], max_mismatches=2)
    assert "SIINFEKL" in set(mc_h2.df["self_peptide"].dropna())

    mc_e1 = ref.match_candidates(["SIINFEKLA"], max_edits=1)
    assert "SIINFEKL" in set(mc_e1.df["self_peptide"].dropna())

    mc_e2 = ref.match_candidates(["SIINFAKLG"], max_edits=2)
    assert "SIINFEKL" in set(mc_e2.df["self_peptide"].dropna())


def test_self_proteome_preserves_unknown_ascii_and_non_ascii():
    """Corpora with '?' or non-ASCII chars preserve exact strings and exclude unsupported from match_candidates."""
    ref_ascii = SelfProteome.from_peptides(
        {"bad": "SIIN?EKL", "good": "SIINFEKL"},
        peptide_lengths=[8],
    )
    assert "SIIN?EKL" in ref_ascii
    assert ref_ascii.provenance("SIIN?EKL") == [("bad", "bad", 0)]
    mc = ref_ascii.match_candidates(["SIINFEKL"], max_mismatches=1)
    assert set(mc.df["self_peptide"].dropna()) == {"SIINFEKL"}
    assert mc.df["self_search_complete"].tolist() == [False]
    assert mc.df["self_search_reason"].tolist() == ["unsupported_reference_sequences"]

    ref_unicode = SelfProteome.from_peptides(
        {"uni": "SIINFÉKL", "good": "SIINFEKL"},
        peptide_lengths=[8],
    )
    assert "SIINFÉKL" in ref_unicode
    assert ref_unicode.provenance("SIINFÉKL") == [("uni", "uni", 0)]
    mc_u = ref_unicode.match_candidates(["SIINFEKL"], max_mismatches=1)
    assert set(mc_u.df["self_peptide"].dropna()) == {"SIINFEKL"}
    assert mc_u.df["self_search_complete"].tolist() == [False]
