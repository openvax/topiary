"""Exact peptide lookup over ordered protein records of arbitrary length."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Iterator
import mmap
from threading import Lock

import numpy as np

from .self_kernels import protein_prefix_index


class ProteinSequenceIndex:
    """Find every source record containing an exact, case-sensitive substring.

    Use :meth:`from_sequences` for strings in source order. Duplicate proteins
    retain their own indices. Use the buffer constructor to reopen mapped data
    without copying it. Keep the buffers unchanged for the life of the index.

    Parameters
    ----------
    buffer : bytes or mmap.mmap
        UTF-8 records separated by a single NUL byte. An empty buffer denotes
        an empty collection.
    entry_starts : ndarray, optional
        Previously computed record offsets for this buffer.
    prefix_table : pair of ndarrays, optional
        Previously computed prefix offsets and positions for the same buffer.
        See :func:`topiary.self_kernels.protein_prefix_index`.
    """

    def __init__(
        self,
        buffer: bytes | mmap.mmap,
        *,
        entry_starts: np.ndarray | None = None,
        prefix_table: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        self.buffer = buffer
        self._lock = Lock()
        self._prefix_table = prefix_table
        dtype = np.uint32 if len(buffer) < 2**32 else np.uint64
        if entry_starts is None:
            breaks = np.flatnonzero(np.frombuffer(buffer, dtype=np.uint8) == 0)
            entry_starts = np.zeros(len(breaks) + int(bool(buffer)), dtype=dtype)
            entry_starts[1:] = breaks + 1
        elif (
            entry_starts.ndim != 1 or entry_starts.dtype != dtype
            or bool(entry_starts.size) != bool(buffer)
            or (entry_starts.size and (entry_starts[0] != 0 or entry_starts[-1] > len(buffer)))
        ):
            raise ValueError("Invalid entry offsets for protein buffer")
        self.entry_starts = entry_starts
        if prefix_table is not None:
            offsets, positions = prefix_table
            if (offsets.shape != (2**20 + 1,) or positions.ndim != 1
                    or offsets.dtype != dtype or positions.dtype != dtype
                    or offsets[0] != 0 or offsets[-1] != positions.size):
                raise ValueError("Invalid prefix table for protein buffer")

    @classmethod
    def from_sequences(cls, sequences: Iterable[str]) -> ProteinSequenceIndex:
        """Index ordered, nonempty protein sequences without deduplication.

        Parameters
        ----------
        sequences : iterable of str
            Protein strings in source order. NUL is reserved as a separator.

        Returns
        -------
        ProteinSequenceIndex
            Index whose record numbers correspond to the input order.
        """
        records = []
        for sequence in sequences:
            if not sequence or "\x00" in sequence:
                raise ValueError("Expected a nonempty protein sequence without NUL")
            records.append(sequence.encode())
        return cls(b"\x00".join(records))

    def __len__(self) -> int:
        return len(self.entry_starts)

    def entry_sequence(self, index: int) -> str:
        """Return the protein sequence for a zero-based record number."""
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = int(self.entry_starts[index])
        end = int(self.entry_starts[index + 1]) - 1 if index + 1 < len(self) else len(self.buffer)
        return self.buffer[start:end].decode()

    @property
    def prefix_table(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Return reusable prefix arrays, or None for buffers below 64 KiB."""
        if self._prefix_table is None and len(self.buffer) >= 65_536:
            with self._lock:
                if self._prefix_table is None:
                    self._prefix_table = protein_prefix_index(np.frombuffer(self.buffer, dtype=np.uint8))
        return self._prefix_table

    def _positions(self, item: object) -> Iterator[int]:
        if not isinstance(item, str) or not item or "\x00" in item:
            return
        needle = item.encode()
        data = self.buffer
        width = len(needle)
        if width > len(data):
            return
        prefix = needle[:4]
        table = self.prefix_table if width >= 4 and prefix.isalpha() and prefix.isupper() else None
        if table is None:
            start = data.find(needle)
            while start >= 0:
                yield start
                start = data.find(needle, start + 1)
            return

        a, b, c, d = prefix
        key = ((a - 65) << 15) | ((b - 65) << 10) | ((c - 65) << 5) | (d - 65)
        offsets, positions = table
        lo, hi = int(offsets[key]), int(offsets[key + 1])
        if lo == hi:
            return
        candidates = positions[lo:hi]
        if hi - lo <= 32:
            for pos in candidates.tolist():
                if data[pos:pos + width] == needle:
                    yield pos
            return
        # Compare the full substring, including any internal record boundaries.
        # Only gather complete windows. The strided view allocates no corpus copy.
        n = len(data) - width + 1
        windows = np.ndarray((n,), dtype=f"V{width}", buffer=data, strides=(1,))
        candidates = candidates[candidates < n]
        # Bound temporary gathered bytes even for repeated long sequences.
        block = max(1, (4 << 20) // width)
        target = np.void(needle)
        for start in range(0, len(candidates), block):
            chunk = candidates[start:start + block]
            yield from chunk[windows[chunk] == target].tolist()

    def __contains__(self, item: object) -> bool:
        return next(self._positions(item), None) is not None

    def matching_entry_indices(self, peptide: str) -> set[int]:
        """Find every source containing a complete peptide.

        Parameters
        ----------
        peptide : str
            Case-sensitive, literal sequence of any length. Empty strings
            and queries containing NUL have no matches.

        Returns
        -------
        set of int
            Zero-based source indices, once per record even for repeated hits.
        """
        starts = self.entry_starts
        positions = list(self._positions(peptide))
        if not positions:
            return set()
        if len(positions) == 1:
            return {bisect_right(starts, positions[0]) - 1}
        # Match the mapped dtype so NumPy never promotes the entire offset table.
        hits = np.asarray(positions, dtype=starts.dtype)
        indices = np.searchsorted(starts, hits, side="right") - 1
        return set(indices.tolist())
