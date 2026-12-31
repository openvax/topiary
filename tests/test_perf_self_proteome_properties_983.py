"""Exactness parity and regression tests for P2 SelfProteome, self_evidence, and properties (#983)."""

from __future__ import annotations

import contextlib
import random
import sqlite3

import numpy as np
import pandas as pd
import pytest

from topiary import SelfProteome
from topiary.amino_acids import (
    AA21_AMINO_ACIDS,
    AMINO_ACID_INDEX,
    UNKNOWN_AMINO_ACID_INDEX,
    encode_amino_acids,
)
from topiary.properties import add_peptide_properties, peptide_properties
from topiary.self_proteome import _iter_ensembl_proteins


def _brute_levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = curr
    return prev[-1]


def test_ascii_lut_encode_amino_acids_matches_reference_for_all_edge_cases():
    seqs = [
        "SIINFEKL",
        "siinfekl",
        "ACDEFGHU",
        "BJZOUX*?",
        "AA!@#$%^",
    ]
    encoded = encode_amino_acids(seqs, 8)
    assert encoded.dtype == np.int8
    assert encoded.shape == (len(seqs), 8)
    for r, s in enumerate(seqs):
        for c, ch in enumerate(s):
            assert encoded[r, c] == AMINO_ACID_INDEX.get(ch.upper(), UNKNOWN_AMINO_ACID_INDEX)

    # Mixed length padding/truncation and non-ASCII fallback
    mixed = encode_amino_acids(["SI", "SIINFEKLA", "SII\u00e9FEKL"], 6)
    assert mixed.shape == (3, 6)
    assert mixed[0, 2] == UNKNOWN_AMINO_ACID_INDEX
    assert mixed[1, 5] == AMINO_ACID_INDEX["E"]
    assert mixed[2, 3] == UNKNOWN_AMINO_ACID_INDEX
    assert encode_amino_acids([], 9).shape == (0, 9)


def test_self_proteome_nearest_dedup_exact_short_circuit_and_aa21():
    ref = SelfProteome.from_peptides(
        {
            "g1": "SIINFEKLA",
            "g2": "SIINUEKLA",
            "g3": "GILGFVFTL",
            "g4": "ELAGIGIL",  # 8-mer for 1-aa deletion hit on ELAGIGILT
        },
        peptide_lengths=[8, 9],
    )
    queries = [
        "SIINFEKLA",
        "siinfekla",
        "SIINUEKLA",
        "SIINUEKLA",
        "SIINFEKLA",
        "ELAGIGILT",
        "ELAGIGILT",
    ]
    df = ref.nearest(queries, metric="blosum62", include_indels=True)
    assert list(df["peptide"]) == queries
    assert df.loc[0, "self_nearest_peptide"] == "SIINFEKLA"
    assert df.loc[0, "self_nearest_edit_distance"] == 0
    assert df.loc[0, "self_nearest_blosum_distance"] == 0
    # Case-preserved query string with exact match reuse
    assert df.loc[1, "peptide"] == "siinfekla"
    assert df.loc[1, "self_nearest_peptide"] == "SIINFEKLA"
    assert df.loc[1, "self_nearest_edit_distance"] == 0
    # AA21 selenocysteine exact match preserves blosum distance 15 and edit 0
    assert df.loc[2, "self_nearest_peptide"] == "SIINUEKLA"
    assert df.loc[2, "self_nearest_edit_distance"] == 0
    assert df.loc[2, "self_nearest_blosum_distance"] == 15
    # 1-aa deletion match deduplicated across repeated queries
    assert df.loc[5, "self_nearest_peptide"] == "ELAGIGIL"
    assert df.loc[5, "self_nearest_edit_distance"] == 1
    assert df.loc[6, "self_nearest_peptide"] == "ELAGIGIL"


def test_indexed_match_candidates_matches_brute_force_on_large_proteome():
    """Verify 1-edit neighborhood and pigeonhole seed indices match brute force bit-for-bit."""
    rng = random.Random(42)
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    # Build >5,000 peptides at lengths 8, 9, 10 so BOTH >512 and >4096 fast paths run.
    peps_by_src: dict[str, str] = {}
    planted_q = "SIINFEKLA"
    planted_neighbors = [
        "SIINFEKLA",   # dist 0 (len 9)
        "SIINFEKLM",   # 1 sub (len 9)
        "AIINFEKLA",   # 1 sub at start (len 9)
        "SIINUEKLA",   # 1 sub with AA21 U (len 9)
        "SAINFEKLM",   # 2 subs (len 9)
        "SIINFEKL",    # 1 del (len 8)
        "SIINFKLA",    # 1 del internal (len 8)
        "SIINFEKLAQ",  # 1 ins end (len 10)
        "MSIINFEKLA",  # 1 ins start (len 10)
        "SIINFEK",     # 2 dels (len 7)
        "ASIINFEKLM",  # 1 ins + 1 sub = 2 edits (len 10)
        "SIINXEKLQ",   # unsupported X — must be excluded from matches, flagged in n_unsupported
    ]
    for i, seq in enumerate(planted_neighbors):
        peps_by_src[f"planted_{i}"] = seq
    for i in range(5200):
        peps_by_src[f"rand_{i}"] = "".join(rng.choice(alphabet) for _ in range(9))
    for i in range(4200):
        peps_by_src[f"rand8_{i}"] = "".join(rng.choice(alphabet) for _ in range(8))
        peps_by_src[f"rand10_{i}"] = "".join(rng.choice(alphabet) for _ in range(10))

    ref = SelfProteome.from_peptides(peps_by_src, peptide_lengths=[7, 8, 9, 10])
    assert len(ref._reference_peptides[9]) > 4096
    assert ref._n_unsupported(9) == 1

    supported = set(AA21_AMINO_ACIDS)

    # Hamming radius 0, 1, 2
    for radius in (0, 1, 2):
        res = ref.match_candidates([planted_q], max_mismatches=radius).df
        dedup = res[["self_peptide", "self_edit_distance"]].drop_duplicates()
        got = list(zip(dedup["self_peptide"].tolist(), dedup["self_edit_distance"].tolist()))
        expected = [
            (cand, sum(a != b for a, b in zip(planted_q, cand)))
            for cand in ref._reference_peptides[9]
            if set(cand) <= supported and sum(a != b for a, b in zip(planted_q, cand)) <= radius
        ]
        assert got == expected, f"Hamming radius={radius} mismatch"

    # Levenshtein radius 0, 1, 2
    for radius in (0, 1, 2):
        res = ref.match_candidates([planted_q], max_edits=radius).df
        dedup = res[["self_peptide", "self_edit_distance"]].drop_duplicates()
        got = list(zip(dedup["self_peptide"].tolist(), dedup["self_edit_distance"].tolist()))
        expected = []
        for length in range(max(1, 9 - radius), 9 + radius + 1):
            for cand in ref._reference_peptides.get(length, []):
                if not set(cand) <= supported:
                    continue
                d = _brute_levenshtein(planted_q, cand)
                if d <= radius:
                    expected.append((cand, d))
        assert got == expected, f"Levenshtein radius={radius} mismatch"


def test_binding_evidence_validates_predictions_only_once(monkeypatch):
    import topiary.self_binding as sb
    import topiary.self_evidence as se

    calls = 0
    orig = se._evidence_records

    def counting(data, *, observation):
        nonlocal calls
        if not observation:
            calls += 1
        return orig(data, observation=observation)

    monkeypatch.setattr(sb, "_evidence_records", counting)
    monkeypatch.setattr(se, "_evidence_records", counting)

    ref = SelfProteome.from_peptides({"g1": "SIINFEKLA"}, peptide_lengths=[9])
    preds = [
        {
            "peptide": "SIINFEKLA",
            "allele": "HLA-A*02:01",
            "kind": "pMHC_affinity",
            "value": 50.0,
            "percentile_rank": 0.5,
            "prediction_method_name": "mock",
            "predictor_version": "1.0",
        }
    ]
    out = ref.binding_evidence(
        ["SIINFEKLA"],
        alleles=["HLA-A*02:01"],
        predictions=preds,
        prediction_method_name="mock",
        predictor_version="1.0",
    )
    assert len(out.df) == 1
    assert calls == 1


def test_iter_ensembl_proteins_batched_sqlite_matches_fallback():
    with contextlib.closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE CDS (protein_id TEXT, gene_id TEXT, transcript_id TEXT)")
        conn.executemany(
            "INSERT INTO CDS VALUES (?, ?, ?)",
            [
                ("ENSP1", "ENSG1", "ENST1"),
                ("ENSP1", "ENSG1", "ENST1"),
                ("ENSP2", "ENSG2", "ENST2"),
                ("ENSP3", "ENSG3", "ENST3a"),
                ("ENSP3", "ENSG3", "ENST3b"),  # ambiguous tx -> fallback to protein_id
                ("ENSP4", "ENSG4a", "ENST4a"),
                ("ENSP4", "ENSG4b", "ENST4b"),  # ambiguous gene -> skipped
                ("ENSP5", "ENSG_SKIP", "ENST5"),
            ],
        )
        seqs = {
            "ENSP1": "MAAAA",
            "ENSP2": "MBBBB",
            "ENSP3": "MCCCC",
            "ENSP4": "MDDDD",
            "ENSP5": "MEEEE",
        }

        class _FakeDB:
            def column_exists(self, table, col):
                return table == "CDS" and col in {"protein_id", "gene_id", "transcript_id"}

            def run_sql_query(self, sql, query_params=()):
                return conn.execute(sql, query_params).fetchall()

        class _FakeGenome:
            def __init__(self, with_db):
                if with_db:
                    self.db = _FakeDB()

            def protein_ids(self):
                return ["ENSP1", "ENSP2", "ENSP3", "ENSP4", "ENSP5"]

            def gene_id_of_protein_id(self, pid):
                rows = conn.execute("SELECT DISTINCT gene_id FROM CDS WHERE protein_id=?", (pid,)).fetchall()
                if len(rows) != 1:
                    raise ValueError(pid)
                return rows[0][0]

            def transcript_id_of_protein_id(self, pid):
                rows = conn.execute("SELECT DISTINCT transcript_id FROM CDS WHERE protein_id=?", (pid,)).fetchall()
                if len(rows) != 1:
                    raise ValueError(pid)
                return rows[0][0]

            def protein_sequence(self, pid):
                return seqs.get(pid)

        def gene_filter(gid):
            return gid != "ENSG_SKIP"

        batched = list(_iter_ensembl_proteins(_FakeGenome(with_db=True), gene_filter))
        fallback = list(_iter_ensembl_proteins(_FakeGenome(with_db=False), gene_filter))
        assert batched == fallback == [
            ("ENSG1", "ENST1", "ENSP1", "MAAAA"),
            ("ENSG2", "ENST2", "ENSP2", "MBBBB"),
            ("ENSG3", "ENSP3", "ENSP3", "MCCCC"),
        ]


def test_factorized_properties_parity_with_scalar_nulls_and_dtypes():
    peps = ["SIINFEKL", "siinfekl", "GILGFVFTL", "SIINFEKL", None, "ELAGIGILTV", np.nan, "SIINUEKL", "SIINXEKL"]
    df = pd.DataFrame({"peptide": peps}, index=[10, 20, 30, 40, 50, 60, 70, 80, 90])
    out = add_peptide_properties(df)

    for idx, pep in zip(df.index, peps):
        if not isinstance(pep, str):
            assert pd.isna(out.loc[idx, "charge"])
            assert pd.isna(out.loc[idx, "difficult_nterm"])
            continue
        expected = peptide_properties(pep)
        for col, val in expected.items():
            actual = out.loc[idx, col]
            if isinstance(val, bool):
                assert bool(actual) is val
            else:
                assert actual == pytest.approx(val, nan_ok=True)

    # Non-null DataFrame preserves strict non-nullable dtypes
    clean_df = pd.DataFrame({"peptide": ["SIINFEKL", "SIINFEKL", "GILGFVFTL"]})
    clean_out = add_peptide_properties(clean_df)
    assert clean_out["charge"].dtype == np.float64
    assert clean_out["cysteine_count"].dtype == np.int64
    assert clean_out["difficult_nterm"].dtype == np.bool_

    # Non-string element still raises TypeError
    with pytest.raises(TypeError, match="Expected string or null"):
        add_peptide_properties(pd.DataFrame({"peptide": ["SIINFEKL", 123]}))
