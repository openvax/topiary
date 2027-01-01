"""Compare the shared positional index to exhaustive literal search."""

from concurrent.futures import ThreadPoolExecutor
import mmap
import subprocess
import sys

import numpy as np
import pytest

from topiary import ProteinSequenceIndex
from topiary.self_kernels import parakeet_available, protein_prefix_index


@pytest.mark.parametrize("copies", [1, 2000])
def test_index_keeps_repeats_boundaries_and_literal_bytes(copies):
    entries = ["GATTACA", "ACDEFGHI", "ACDEFGHI", "XY*U", "XΩXY", "aaaab", "AAAAAAA", "ACDE" * 9] * copies
    index = ProteinSequenceIndex.from_sequences(entries)
    assert len(index) == len(entries)
    assert index.entry_sequence(-1) == entries[-1]
    assert index.entry_sequence(4) == entries[4]
    with pytest.raises(IndexError):
        index.entry_sequence(len(entries))
    for query in ["GATT", "AAA", "AAAA", "ACDEFGHI", "ACDE" * 8, "ΩXY", "XY*U", "aaaab",
                  "AAAAB", "TACAACDE", "TACA\x00ACDE", "", "ACDE" * 10, "X", "ACDF"]:
        expected = {i for i, seq in enumerate(entries) if query and query in seq}
        assert index.matching_entry_indices(query) == expected
        assert (query in index) == bool(expected)
    assert 123 not in index
    with pytest.raises(ValueError, match="NUL"):
        ProteinSequenceIndex.from_sequences(["GA\x00TT"])
    assert not ProteinSequenceIndex.from_sequences([])


def test_prefix_index_matches_literal_positions_in_both_backends():
    rng = np.random.default_rng(712)
    data = rng.choice(np.frombuffer(b"ABCDEFGHIJKLMNOPQRSTUVWXYZ\x00*?", dtype=np.uint8), 100000)
    data[:10] = np.frombuffer(b"AAAAA*ZZZZ", dtype=np.uint8)
    offsets, positions = protein_prefix_index(data, backend="numpy")
    assert positions[offsets[0]:offsets[1]][:2].tolist() == [0, 1]
    raw = data.tobytes()
    keys = [sum((code - 65) << shift for code, shift in zip(raw[i:i + 4], (15, 10, 5, 0)))
            for i in range(len(raw) - 3)
            if raw[i:i + 4].isalpha() and raw[i:i + 4].isupper()]
    assert np.array_equal(np.bincount(keys, minlength=2**20), np.diff(offsets))
    if parakeet_available():
        actual = protein_prefix_index(data, backend="parakeet")
        for native, reference in zip(actual, (offsets, positions)):
            np.testing.assert_array_equal(native, reference, strict=True)


def test_mapped_index_reuses_arrays_and_record_order(tmp_path):
    proteins = ["MASIINFEKL", "MASIINFEKL", "SIINFEKM", "CCCCC"] * 3000
    original = ProteinSequenceIndex.from_sequences(proteins)
    with ThreadPoolExecutor(3) as pool:
        matches = list(pool.map(original.matching_entry_indices, ["SIINFEKL"] * 3))
    assert matches[0] == matches[1] == matches[2]
    path = tmp_path / "proteins.bin"
    path.write_bytes(original.buffer)
    assert original.prefix_table is not None
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        restored = ProteinSequenceIndex(
            data, entry_starts=original.entry_starts, prefix_table=original.prefix_table
        )
        assert restored.prefix_table is original.prefix_table
        assert restored.entry_starts is original.entry_starts
        assert restored.matching_entry_indices("SIINFEKL") == matches[0]
        assert restored.matching_entry_indices("SIINFEKM") == set(range(2, len(proteins), 4))
        assert "FEKLMA" not in restored
        with pytest.raises(ValueError, match="entry offsets"):
            ProteinSequenceIndex(data, entry_starts=np.array([1], dtype=np.uint32))
        with pytest.raises(ValueError, match="prefix table"):
            ProteinSequenceIndex(data, prefix_table=original.prefix_table[::-1])


def test_small_reference_can_build_without_loading_a_native_runtime():
    subprocess.run([sys.executable, "-c", """
import sys
from topiary import ProteinSequenceIndex

index = ProteinSequenceIndex.from_sequences(["MASIINFEKL" * 10_000])
assert index.matching_entry_indices("SIINFEKL") == {0}
assert "parakeet" not in sys.modules
"""], check=True)
