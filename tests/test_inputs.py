"""Tests for topiary.inputs — CSV, FASTA, regions, exclusion."""

import gzip
import os
import tempfile

import pytest
from topiary import iter_fasta_records
from .test_api_consistency import FASTA_INPUT_PATHS

from topiary.inputs import (
    exclude_by,
    read_fasta,
    read_peptide_csv,
    read_peptide_fasta,
    read_sequence_csv,
    slice_regions,
)


def _tmpfile(content, suffix=".csv"):
    f = tempfile.NamedTemporaryFile(mode="w", suffix=suffix, delete=False)
    f.write(content)
    f.flush()
    f.close()
    return f.name


# ---------------------------------------------------------------------------
# Peptide CSV
# ---------------------------------------------------------------------------


def test_peptide_csv_basic():
    path = _tmpfile("peptide\nSIINFEKL\nELAGIGIL\n")
    result = read_peptide_csv(path)
    os.unlink(path)
    assert result == {"SIINFEKL": "SIINFEKL", "ELAGIGIL": "ELAGIGIL"}


def test_peptide_csv_with_names():
    path = _tmpfile("name,peptide\npep1,SIINFEKL\npep2,ELAGIGIL\n")
    result = read_peptide_csv(path)
    os.unlink(path)
    assert result == {"pep1": "SIINFEKL", "pep2": "ELAGIGIL"}


def test_peptide_csv_missing_column():
    path = _tmpfile("sequence\nSIINFEKL\n")
    with pytest.raises(ValueError, match="Missing required column"):
        read_peptide_csv(path)
    os.unlink(path)


# ---------------------------------------------------------------------------
# Sequence CSV
# ---------------------------------------------------------------------------


def test_sequence_csv_basic():
    path = _tmpfile("sequence\nMASIINFEKLGGG\n")
    result = read_sequence_csv(path)
    os.unlink(path)
    assert len(result) == 1
    assert list(result.values())[0] == "MASIINFEKLGGG"


def test_sequence_csv_with_names():
    path = _tmpfile("name,sequence\nBRAF,MASIINFEKLGGG\nTP53,MRKKLLLQQQ\n")
    result = read_sequence_csv(path)
    os.unlink(path)
    assert result == {"BRAF": "MASIINFEKLGGG", "TP53": "MRKKLLLQQQ"}


def test_sequence_csv_missing_column():
    path = _tmpfile("peptide\nSIINFEKL\n")
    with pytest.raises(ValueError, match="Missing required column"):
        read_sequence_csv(path)
    os.unlink(path)


# ---------------------------------------------------------------------------
# FASTA (protein sequences)
# ---------------------------------------------------------------------------


def test_fasta_basic():
    path = _tmpfile(">protein1\nMASIINFEKL\nGGGLLL\n>protein2\nMRKKLLL\n", ".fasta")
    result = read_fasta(path)
    os.unlink(path)
    assert result == {"protein1": "MASIINFEKLGGGLLL", "protein2": "MRKKLLL"}


def test_fasta_with_description():
    path = _tmpfile(">sp|P12345|BRAF_HUMAN some description\nMASIINFEKL\n", ".fasta")
    result = read_fasta(path)
    os.unlink(path)
    assert "sp|P12345|BRAF_HUMAN" in result


def test_fasta_empty():
    path = _tmpfile("", ".fasta")
    result = read_fasta(path)
    os.unlink(path)
    assert result == {}


def test_fasta_blank_lines():
    path = _tmpfile(">prot\n\nMASII\n\nNFEKL\n\n", ".fasta")
    result = read_fasta(path)
    os.unlink(path)
    assert result == {"prot": "MASIINFEKL"}


# ---------------------------------------------------------------------------
# Peptide FASTA (each entry is one peptide)
# ---------------------------------------------------------------------------


def test_peptide_fasta():
    path = _tmpfile(">pep1\nSIINFEKL\n>pep2\nELAGIGIL\n", ".fasta")
    result = read_peptide_fasta(path)
    os.unlink(path)
    assert result == {"pep1": "SIINFEKL", "pep2": "ELAGIGIL"}


@pytest.mark.parametrize("contents", ["ACDE\n>id\nGGHH\n", ">\nACDE\n",
                                      ">  \t\n", ">first\nACDE\n>\nGGHH\n"])
def test_fasta_inputs_share_malformed_record_errors(tmp_path, contents):
    path = tmp_path / "invalid.fa"
    path.write_text(contents)
    errors = []
    for _, reader in FASTA_INPUT_PATHS:
        with pytest.raises(ValueError) as error:
            reader(path)
        errors.append(str(error.value))
    assert len(set(errors)) == 1


@pytest.mark.parametrize("contents", ["", "\n \t\n", ">empty\n",
                                      ">first description\nACDE\n>second\nGGHH\n"])
def test_fasta_inputs_accept_the_same_record_shapes(tmp_path, contents):
    path = tmp_path / "valid.fa"
    path.write_text(contents)
    results = {name: reader(path) for name, reader in FASTA_INPUT_PATHS}
    assert results["proteins"] == results["peptides"] == dict(results["records"])
    assert results["self_proteome"].n_reference_peptides == 0  # all shorter than 8


def test_fasta_records_preserve_duplicate_ids_and_sequence_text(tmp_path):
    path = tmp_path / "repeated.fa"
    path.write_text("\n > same description\n aX* \n C D \n>same\nGGHH\n>empty\n")
    records = list(iter_fasta_records(path))
    assert records == [("same", "aX*C D"), ("same", "GGHH"), ("empty", "")]
    for reader in (read_fasta, read_peptide_fasta):
        assert reader(path) == {"same": "GGHH", "empty": ""}


def test_fasta_gzipped_round_trip(tmp_path):
    path = tmp_path / "proteins.fa.gz"
    path.write_bytes(gzip.compress(b">prot1 desc\nMASIIN\nFEKL\n>prot2\nMRKK\n"))
    assert list(iter_fasta_records(path)) == [
        ("prot1", "MASIINFEKL"),
        ("prot2", "MRKK"),
    ]
    assert read_fasta(path) == {"prot1": "MASIINFEKL", "prot2": "MRKK"}


# ---------------------------------------------------------------------------
# Region slicing
# ---------------------------------------------------------------------------


def test_slice_regions_single():
    seqs = {"spike": "A" * 100, "orf1a": "B" * 200}
    result = slice_regions(seqs, {"spike": [(10, 20)]})
    assert "spike:10-20" in result
    assert len(result["spike:10-20"]) == 10
    # orf1a has no regions specified → included in full
    assert "orf1a" in result
    assert len(result["orf1a"]) == 200


def test_slice_regions_multiple():
    seqs = {"nuc": "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}
    result = slice_regions(seqs, {"nuc": [(0, 5), (20, 26)]})
    assert "nuc:0-5" in result
    assert result["nuc:0-5"] == "ABCDE"
    assert "nuc:20-26" in result
    assert result["nuc:20-26"] == "UVWXYZ"


def test_slice_regions_exclude():
    seqs = {"keep": "AAA", "drop": "BBB"}
    result = slice_regions(seqs, {"drop": []})
    assert "keep" in result
    assert "drop" not in result


def test_slice_regions_no_regions_dict():
    seqs = {"a": "AAA", "b": "BBB"}
    result = slice_regions(seqs, {})
    assert result == seqs


# ---------------------------------------------------------------------------
# Exclusion set
# ---------------------------------------------------------------------------


def test_exclude_by_substring():
    """Substring mode: 8-mer from reference inside 9-mer prediction → excluded."""
    import pandas as pd
    ref = {"prot": "ABCDEFGHIJ"}  # contains 8-mers ABCDEFGH, BCDEFGHI, CDEFGHIJ
    df = pd.DataFrame({"peptide": ["XABCDEFGH", "ABCDEFGHI", "ZZZZZZZZZ"]})
    result = exclude_by(df, ref, mode="substring", min_kmer=8)
    assert "ZZZZZZZZZ" in result["peptide"].values
    assert "XABCDEFGH" not in result["peptide"].values
    assert "ABCDEFGHI" not in result["peptide"].values


def test_exclude_by_exact():
    """Exact mode: only full peptide matches are excluded."""
    import pandas as pd
    ref = {"prot": "ABCDEFGHIJ"}
    df = pd.DataFrame({"peptide": ["XABCDEFGH", "ABCDEFGH", "ZZZZZZZZ"]})
    result = exclude_by(df, ref, mode="exact")
    assert "XABCDEFGH" in result["peptide"].values  # not exact match
    assert "ABCDEFGH" not in result["peptide"].values  # exact match
    assert "ZZZZZZZZ" in result["peptide"].values


def test_exclude_by_substring_shorter_kmer():
    """8-mer from heart in a 10-mer CTA peptide → excluded."""
    import pandas as pd
    ref = {"heart_gene": "XXHEARTPEPXX"}
    df = pd.DataFrame({"peptide": [
        "XHEARTPEPX",  # 10-mer containing HEARTPEP → excluded
        "HEARTPEP",    # exact 8-mer → excluded
        "HEARPEPXX",   # doesn't contain any ref 8-mer → kept
    ]})
    result = exclude_by(df, ref, mode="substring", min_kmer=8)
    assert len(result) == 1
    assert result.iloc[0]["peptide"] == "HEARPEPXX"


@pytest.mark.parametrize("mode", ["exact", "substring"])
def test_exclusion_matches_independent_search_with_mixed_lengths(mode):
    """Preserve duplicate rows, short peptides, and separate protein boundaries."""
    import pandas as pd

    ref = {"one": "MTEYKLVVVGAGGVGK", "two": "SALTIQLIQNHFVDEY"}
    frame = pd.DataFrame({
        "peptide": ["KLVVVGAG", "YKLVVVGAG", "GVGKSALT", "KLV", "XLIQNHFVD", "GVGKSALT"],
        "row": list(range(6)),
    }, index=[10, 10, 50, 60, 80, 80])

    def keep(peptide):
        size = len(peptide) if mode == "exact" else 8
        return not any(
            peptide[i:i + size] in protein
            for protein in ref.values()
            for i in range(len(peptide) - size + 1)
        )

    expected = frame[frame.peptide.map(keep)].reset_index(drop=True)
    pd.testing.assert_frame_equal(exclude_by(frame, ref, mode=mode), expected)


def test_exclude_by_empty_ref():
    import pandas as pd
    df = pd.DataFrame({"peptide": ["AAA", "BBB"]})
    result = exclude_by(df, {}, mode="substring")
    assert len(result) == 2


