"""Parakeet-accelerated numerical kernels for :class:`topiary.SelfProteome`.

Provides a small, focused set of pure array kernels covering index construction
(5-bit k-mer packing / byte-window extraction) and sequence search (nearest
BLOSUM62 / Hamming neighbor and bounded-radius Hamming / Levenshtein scans).

Every kernel runs through ``parakeet`` (multi-core CPU threads or CUDA GPU when
installed) above a small work threshold and falls back cleanly to pure NumPy
for tiny synthetic inputs or environments without a native C/GPU compiler. Both
backends implement identical exact tie-breaking (first occurrence in reference
order) and AA21 selenocysteine (``U``) semantics.

``parakeet`` is imported lazily on first kernel invocation so ``import topiary``
and CLI startup incur zero JIT-compiler import overhead.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal, NamedTuple, Optional

import numpy as np

from .amino_acids import (
    AMINO_ACID_INDEX,
    AMINO_ACIDS,
    ENCODED_AMINO_ACIDS,
    UNKNOWN_AMINO_ACID_INDEX,
)

BackendChoice = Literal["auto", "parakeet", "numpy"]

# Below this work threshold (pairs or k-mer occurrences), pure NumPy finishes
# in microseconds and avoids one-time Parakeet import/compile latency on tiny
# synthetic inputs.
PARAKEET_WORK_THRESHOLD = 4096

# Default memory cap for the pure-NumPy block-chunked fallback.
DEFAULT_NUMPY_WORK_BYTES = 32 * 1024 * 1024

# Maximum peptide length that fits losslessly in a 64-bit unsigned integer
# using 5 bits per symbol (27 symbols in ENCODED_AMINO_ACIDS <= 31; 5 * 12 = 60).
MAX_PACKED_KMER_LENGTH = 12

_N_STD_AA = len(AMINO_ACIDS)  # 20
_U_CODE = AMINO_ACID_INDEX["U"]  # 24

# Inverse lookup from encoded int8 (0..26) back to uppercase ASCII byte.
CODE_TO_ASCII = np.zeros(UNKNOWN_AMINO_ACID_INDEX + 1, dtype=np.uint8)
for _idx, _ch in enumerate(ENCODED_AMINO_ACIDS):
    CODE_TO_ASCII[_idx] = ord(_ch)
CODE_TO_ASCII[UNKNOWN_AMINO_ACID_INDEX] = ord("?")
CODE_TO_ASCII.flags.writeable = False

# AA21 integer codes in AA21_AMINO_ACIDS order (0..19 followed by U=24).
AA21_CODES = tuple(AMINO_ACID_INDEX[ch] for ch in (AMINO_ACIDS + "U"))


def parakeet_available() -> bool:
    """Return whether Parakeet can initialize its configured native backend.

    Parakeet caches initialized backends. Enumerating all of them also
    loads unused runtimes, which can abort a process that already loaded
    PyTorch's copy of OpenMP on macOS (#1054).
    """
    try:
        from parakeet.api import get_backend

        get_backend()
    except Exception:
        return False
    return True


def _use_parakeet(backend: BackendChoice, work_units: int) -> bool:
    if backend == "numpy":
        return False
    if backend == "parakeet":
        if not parakeet_available():
            raise RuntimeError(
                "Parakeet backend was explicitly requested, but no native "
                "Parakeet backend (cuda/threads/openmp/gcd/c) is available."
            )
        return True
    if backend != "auto":
        raise ValueError(
            f"backend must be 'auto', 'parakeet', or 'numpy'; got {backend!r}."
        )
    return work_units >= PARAKEET_WORK_THRESHOLD and parakeet_available()


# ---------------------------------------------------------------------------
# Lazy-compiled Parakeet kernels
# ---------------------------------------------------------------------------


class _NearestHit(NamedTuple):
    composite: np.int64
    index: np.int64


def _first_min(left: _NearestHit, right: _NearestHit) -> _NearestHit:
    if right.composite < left.composite:
        return right
    if right.composite == left.composite and right.index < left.index:
        return right
    return left


@lru_cache(maxsize=1)
def _parakeet_kernels() -> dict[str, Any]:
    """Lazily define and cache all ``@par.jit`` kernels on first use."""
    import parakeet as par

    @par.jit
    def index_prefixes(raw):
        # Two linear passes keep peak memory independent of the number of
        # distinct peptides. The second pass scatters in source order.
        offsets = np.zeros(1048577, dtype=np.uint32)
        positions = np.empty(len(raw), dtype=np.uint32)
        for phase in range(2):
            key = 0
            valid = 0
            for pos in range(len(raw)):
                letter = int(raw[pos]) - 65
                if 0 <= letter and letter < 26:
                    key = ((key << 5) | letter) & 1048575
                    valid += 1
                    if valid >= 4:
                        if phase == 0:
                            offsets[key + 1] = np.uint32(int(offsets[key + 1]) + 1)
                        else:
                            positions[offsets[key]] = np.uint32(pos - 3)
                            offsets[key] = np.uint32(int(offsets[key]) + 1)
                else:
                    valid = 0
            if phase == 0:
                for i in range(1048576):
                    offsets[i + 1] = np.uint32(int(offsets[i + 1]) + int(offsets[i]))
        for i in range(1048576):
            offsets[1048576 - i] = offsets[1048575 - i]
        offsets[0] = np.uint32(0)
        return offsets, positions

    @par.jit(bounds_check=False)
    def pack_kmers_par(protein_codes, protein_starts, occ_offsets, k):
        n_proteins = len(protein_starts) - 1
        total = occ_offsets[n_proteins]
        keys = np.empty(total, dtype=np.uint64)
        rec_ids = np.empty(total, dtype=np.int32)
        positions = np.empty(total, dtype=np.int32)
        mask = (np.uint64(1) << np.uint64(5 * k)) - np.uint64(1)
        shift5 = np.uint64(5)

        def _one(p):
            s = protein_starts[p]
            e = protein_starts[p + 1]
            n = e - s - k + 1
            if n <= 0:
                return
            out = occ_offsets[p]
            val = np.uint64(0)
            for j in range(k - 1):
                val = (val << shift5) | np.uint64(protein_codes[s + j])
            for pos in range(n):
                val = ((val << shift5) | np.uint64(protein_codes[s + pos + k - 1])) & mask
                keys[out + pos] = val
                rec_ids[out + pos] = np.int32(p)
                positions[out + pos] = np.int32(pos)

        par.parfor(_one, n_proteins)
        return keys, rec_ids, positions

    @par.jit(bounds_check=False)
    def unpack_kmers_par(keys, k):
        n = len(keys)
        out = np.empty((n, k), dtype=np.int8)
        mask5 = np.uint64(31)
        shift5 = np.uint64(5)

        def _one(i):
            v = keys[i]
            for j in range(k - 1, -1, -1):
                out[i, j] = np.int8(v & mask5)
                v = v >> shift5

        par.parfor(_one, n)
        return out

    @par.jit(bounds_check=False)
    def extract_windows_par(raw_bytes, protein_starts, occ_offsets, k):
        n_proteins = len(protein_starts) - 1
        total = occ_offsets[n_proteins]
        windows = np.empty((total, k), dtype=np.uint8)
        rec_ids = np.empty(total, dtype=np.int32)
        positions = np.empty(total, dtype=np.int32)

        def _one(p):
            s = protein_starts[p]
            e = protein_starts[p + 1]
            n = e - s - k + 1
            if n <= 0:
                return
            out = occ_offsets[p]
            for pos in range(n):
                row = out + pos
                base = s + pos
                for j in range(k):
                    windows[row, j] = raw_bytes[base + j]
                rec_ids[row] = np.int32(p)
                positions[row] = np.int32(pos)

        par.parfor(_one, n_proteins)
        return windows, rec_ids, positions

    @par.jit(bounds_check=False)
    def nearest_blosum_par(queries, references, costs):
        length = queries.shape[1]
        stride = np.int64(length + 1)

        def _pair_score(q, r):
            b = 0
            h = 0
            for k in range(length):
                qk = q[k]
                rk = r[k]
                b += int(costs[qk, rk])
                if qk != rk:
                    h += 1
            return np.int64(b) * stride + np.int64(h)

        scores = par.allpairs(_pair_score, queries, references)
        return par.fold(
            _NearestHit,
            _first_min,
            scores,
            axis=1,
            indexed=True,
            emit=lambda w: w.index,
        )

    @par.jit(bounds_check=False)
    def nearest_hamming_par(queries, references):
        length = queries.shape[1]

        def _pair_score(q, r):
            h = 0
            for k in range(length):
                if q[k] != r[k]:
                    h += 1
            return np.int64(h)

        scores = par.allpairs(_pair_score, queries, references)
        return par.fold(
            _NearestHit,
            _first_min,
            scores,
            axis=1,
            indexed=True,
            emit=lambda w: w.index,
        )

    @par.jit(bounds_check=False)
    def hamming_radius_par(query, references, radius):
        n_ref = references.shape[0]
        length = references.shape[1]
        dists = np.empty(n_ref, dtype=np.int16)

        def _one(i):
            d = np.int64(0)
            for k in range(length):
                rk = references[i, k]
                if rk >= 20 and rk != 24:
                    dists[i] = np.int16(-1)
                    return
                if rk != query[k]:
                    d += 1
                    if d > radius:
                        dists[i] = np.int16(-1)
                        return
            dists[i] = np.int16(d)

        par.parfor(_one, n_ref)
        return dists

    @par.jit(bounds_check=False)
    def levenshtein_myers_par(query, references, radius):
        m = len(query)
        n_ref = references.shape[0]
        n_cols = references.shape[1]
        dists = np.empty(n_ref, dtype=np.int16)

        peq = np.zeros(28, dtype=np.uint64)
        one = np.uint64(1)
        for k in range(m):
            peq[query[k]] |= one << np.uint64(k)
        last_bit = one << np.uint64(m - 1)
        all_ones = ~np.uint64(0)

        def _one(i):
            pv = all_ones
            mv = np.uint64(0)
            score = m
            for j in range(n_cols):
                ch = references[i, j]
                if ch >= 20 and ch != 24:
                    dists[i] = np.int16(-1)
                    return
                eq = peq[ch]
                xv = eq | mv
                xh = (((eq & pv) + pv) ^ pv) | eq
                ph = mv | ~(xh | pv)
                mh = pv & xh
                if ph & last_bit:
                    score += 1
                elif mh & last_bit:
                    score -= 1
                ph = (ph << one) | one
                mh = mh << one
                pv = mh | ~(xv | ph)
                mv = ph & xv
            dists[i] = np.int16(score) if score <= radius else np.int16(-1)

        par.parfor(_one, n_ref)
        return dists

    return {
        "index_prefixes": index_prefixes,
        "pack_kmers": pack_kmers_par,
        "unpack_kmers": unpack_kmers_par,
        "extract_windows": extract_windows_par,
        "nearest_blosum": nearest_blosum_par,
        "nearest_hamming": nearest_hamming_par,
        "hamming_radius": hamming_radius_par,
        "levenshtein_myers": levenshtein_myers_par,
    }


# ---------------------------------------------------------------------------
# Packing / unpacking helpers (index build)
# ---------------------------------------------------------------------------


def protein_prefix_index(raw: np.ndarray, *, backend: BackendChoice = "auto") -> tuple[np.ndarray, np.ndarray]:
    """Group positions by the first four uppercase ASCII letters.

    Parameters
    ----------
    raw : ndarray
        One-dimensional uint8 protein buffer. Every byte outside A to Z
        interrupts a run, including NUL record separators.
    backend : {"auto", "numpy", "parakeet"}
        Automatic dispatch uses NumPy below 1 MiB to avoid compiler
        startup. Buffers of 4 GiB or larger use 64-bit NumPy positions.

    Returns
    -------
    offsets, positions : pair of ndarrays
        Prefix offsets and source positions in ascending order within each
        bucket. A prefix key packs four five-bit values (A=0 to Z=25) with
        the first letter in the high bits.
    """
    if raw.ndim != 1 or raw.dtype != np.uint8:
        raise ValueError("Expected one-dimensional uint8 protein data")
    # Building this table is a one-time operation. For small references the
    # native backend startup costs more than building the entire table (#1055).
    if backend == "auto" and len(raw) < 2**20:
        backend = "numpy"
    if _use_parakeet(backend, len(raw)) and len(raw) < 2**32:
        offsets, positions = _parakeet_kernels()["index_prefixes"](np.ascontiguousarray(raw))
        return offsets, positions[:int(offsets[-1])]

    dtype = np.uint32 if len(raw) < 2**32 else np.uint64
    offsets = np.zeros(2**20 + 1, dtype=dtype)
    if len(raw) < 4:
        return offsets, np.empty(0, dtype=dtype)
    codes = raw - np.uint8(65)
    valid = codes < 26
    positions = np.flatnonzero(valid[:-3] & valid[1:-2] & valid[2:-1] & valid[3:]).astype(dtype)
    keys = codes[positions].astype(np.uint32)
    for delta in range(1, 4):
        keys <<= 5
        keys |= codes[positions + delta]
    np.cumsum(np.bincount(keys, minlength=2**20), out=offsets[1:])
    if dtype is np.uint32:
        # Sorting the position as the low word preserves input order per key.
        packed = (keys.astype(np.uint64) << 32) | positions
        packed.sort()
        return offsets, packed.astype(dtype)
    return offsets, positions[np.argsort(keys, stable=True)]


def pack_single_peptide(peptide: str) -> Optional[int]:
    """Pack an uppercase peptide of length 1..12 into a 5-bit ``uint64`` key.

    Returns ``None`` if *peptide* is empty, longer than
    :data:`MAX_PACKED_KMER_LENGTH`, or contains any character outside
    :data:`topiary.amino_acids.ENCODED_AMINO_ACIDS`.
    """
    length = len(peptide)
    if length == 0 or length > MAX_PACKED_KMER_LENGTH:
        return None
    val = 0
    for ch in peptide:
        code = AMINO_ACID_INDEX.get(ch)
        if code is None:
            return None
        val = (val << 5) | code
    return val


def packed_1sub_neighbors(key: int, length: int) -> np.ndarray:
    """Return all AA21 1-substitution 5-bit ``uint64`` keys of *key* (excluding self)."""
    out: list[int] = []
    for pos in range(length):
        shift = 5 * (length - 1 - pos)
        orig = (key >> shift) & 31
        for code in AA21_CODES:
            if code != orig:
                out.append(key ^ ((orig ^ code) << shift))
    return np.array(out, dtype=np.uint64)


def packed_1del_neighbors(key: int, length: int) -> np.ndarray:
    """Return all 1-deletion 5-bit ``uint64`` keys of *key* in position order."""
    if length <= 1:
        return np.empty(0, dtype=np.uint64)
    out: list[int] = []
    for pos in range(length):
        right_bits = 5 * (length - 1 - pos)
        low_mask = (1 << right_bits) - 1
        high = key >> (right_bits + 5)
        out.append((high << right_bits) | (key & low_mask))
    return np.array(out, dtype=np.uint64)


def packed_1ins_neighbors(key: int, length: int) -> np.ndarray:
    """Return all AA21 1-insertion 5-bit ``uint64`` keys of *key* in (pos, aa) order."""
    if length + 1 > MAX_PACKED_KMER_LENGTH:
        return np.empty(0, dtype=np.uint64)
    out: list[int] = []
    for pos in range(length + 1):
        right_bits = 5 * (length - pos)
        low_mask = (1 << right_bits) - 1
        low = key & low_mask
        high = key >> right_bits
        high_shifted = high << 5
        for code in AA21_CODES:
            out.append(((high_shifted | code) << right_bits) | low)
    return np.array(out, dtype=np.uint64)


def encode_kmer_keys(
    protein_codes: np.ndarray,
    protein_starts: np.ndarray,
    occ_offsets: np.ndarray,
    length: int,
    *,
    backend: BackendChoice = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract lossless 5-bit ``uint64`` k-mer keys and provenance coordinates.

    Parameters
    ----------
    protein_codes : np.ndarray
        Concatenated ``int8`` amino-acid codes across all proteins (values in
        ``0..26``).
    protein_starts : np.ndarray
        ``int64`` offsets of length ``n_proteins + 1`` delimiting each protein
        inside *protein_codes*.
    occ_offsets : np.ndarray
        ``int64`` cumulative occurrence counts of length ``n_proteins + 1``
        for k-mers of width *length*.
    length : int
        Peptide length in ``1..12``.
    backend : {"auto", "parakeet", "numpy"}
        Execution backend selector.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(keys, rec_ids, positions)`` with dtypes ``(uint64, int32, int32)``.
    """
    if length < 1 or length > MAX_PACKED_KMER_LENGTH:
        raise ValueError(
            f"encode_kmer_keys requires 1 <= length <= {MAX_PACKED_KMER_LENGTH}; got {length}."
        )
    total = int(occ_offsets[-1]) if len(occ_offsets) else 0
    if total == 0:
        return (
            np.empty(0, dtype=np.uint64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )
    codes = np.ascontiguousarray(protein_codes, dtype=np.int8)
    starts = np.ascontiguousarray(protein_starts, dtype=np.int64)
    offsets = np.ascontiguousarray(occ_offsets, dtype=np.int64)

    if _use_parakeet(backend, total):
        return _parakeet_kernels()["pack_kmers"](codes, starts, offsets, int(length))

    keys = np.empty(total, dtype=np.uint64)
    rec_ids = np.empty(total, dtype=np.int32)
    positions = np.empty(total, dtype=np.int32)
    shifts = np.arange(length - 1, -1, -1, dtype=np.uint64) * np.uint64(5)
    for p in range(len(starts) - 1):
        s = int(starts[p])
        e = int(starts[p + 1])
        n = e - s - length + 1
        if n <= 0:
            continue
        out = int(offsets[p])
        win = np.lib.stride_tricks.sliding_window_view(codes[s:e], length)
        np.bitwise_or.reduce(
            win.astype(np.uint64) << shifts, axis=1, out=keys[out:out + n],
        )
        rec_ids[out:out + n] = p
        positions[out:out + n] = np.arange(n, dtype=np.int32)
    return keys, rec_ids, positions


def decode_kmer_keys(
    keys: np.ndarray,
    length: int,
    *,
    backend: BackendChoice = "auto",
) -> np.ndarray:
    """Unpack 5-bit ``uint64`` k-mer keys back into an ``(N, length)`` ``int8`` array."""
    keys_u64 = np.ascontiguousarray(keys, dtype=np.uint64)
    n = len(keys_u64)
    if n == 0 or length == 0:
        return np.empty((n, length), dtype=np.int8)
    if _use_parakeet(backend, n):
        return _parakeet_kernels()["unpack_kmers"](keys_u64, int(length))

    shifts = np.arange(length - 1, -1, -1, dtype=np.uint64) * np.uint64(5)
    return ((keys_u64[:, None] >> shifts[None, :]) & np.uint64(31)).astype(np.int8)


def extract_byte_windows(
    raw_bytes: np.ndarray,
    protein_starts: np.ndarray,
    occ_offsets: np.ndarray,
    length: int,
    *,
    backend: BackendChoice = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract raw ASCII byte windows ``(total, length)`` and provenance coordinates.

    Used for peptide lengths ``> 12`` (e.g., MHC-II 15-mers) or corpora
    containing ASCII characters outside :data:`ENCODED_AMINO_ACIDS`.
    """
    total = int(occ_offsets[-1]) if len(occ_offsets) else 0
    if total == 0:
        return (
            np.empty((0, length), dtype=np.uint8),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )
    buf = np.ascontiguousarray(raw_bytes, dtype=np.uint8)
    starts = np.ascontiguousarray(protein_starts, dtype=np.int64)
    offsets = np.ascontiguousarray(occ_offsets, dtype=np.int64)

    if _use_parakeet(backend, total):
        return _parakeet_kernels()["extract_windows"](buf, starts, offsets, int(length))

    windows = np.empty((total, length), dtype=np.uint8)
    rec_ids = np.empty(total, dtype=np.int32)
    positions = np.empty(total, dtype=np.int32)
    for p in range(len(starts) - 1):
        s = int(starts[p])
        e = int(starts[p + 1])
        n = e - s - length + 1
        if n <= 0:
            continue
        out = int(offsets[p])
        windows[out:out + n] = np.lib.stride_tricks.sliding_window_view(
            buf[s:e], length,
        )
        rec_ids[out:out + n] = p
        positions[out:out + n] = np.arange(n, dtype=np.int32)
    return windows, rec_ids, positions


# ---------------------------------------------------------------------------
# Nearest-neighbor search kernels (SelfProteome.nearest)
# ---------------------------------------------------------------------------


def nearest_blosum62(
    queries: np.ndarray,
    references: np.ndarray,
    costs: np.ndarray,
    *,
    backend: BackendChoice = "auto",
    work_bytes: int = DEFAULT_NUMPY_WORK_BYTES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find the nearest reference peptide per query under BLOSUM62 distance.

    Ties in BLOSUM62 distance are broken first by strictly lower Hamming
    distance (so exact AA21 selenocysteine ``U`` matches beat 1-mismatch
    neighbors despite ``costs[U, U] == 15``), then by lowest reference index.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(best_idx, best_blosum, best_hamming)`` each of shape ``(Q,)`` and
        dtype ``int64``.
    """
    q_arr = np.ascontiguousarray(queries, dtype=np.int8)
    r_arr = np.ascontiguousarray(references, dtype=np.int8)
    c_arr = np.ascontiguousarray(costs, dtype=np.int8)
    n_q, length = q_arr.shape
    n_r = r_arr.shape[0]
    if n_q == 0 or n_r == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty
    if length == 0:
        zeros = np.zeros(n_q, dtype=np.int64)
        return zeros, zeros, zeros

    if _use_parakeet(backend, n_q * n_r):
        best_idx = np.asarray(
            _parakeet_kernels()["nearest_blosum"](q_arr, r_arr, c_arr),
            dtype=np.int64,
        )
        matched = r_arr[best_idx]
        best_blosum = c_arr[q_arr, matched].sum(axis=1, dtype=np.int64)
        best_hamming = (q_arr != matched).sum(axis=1, dtype=np.int64)
        return best_idx, best_blosum, best_hamming

    # Block-chunked NumPy fallback.
    max_pairs = max(1, work_bytes // (length * c_arr.itemsize + np.dtype(np.int64).itemsize))
    q_step = min(1000, max_pairs)
    best_idx = np.zeros(n_q, dtype=np.int64)
    best_blosum = np.full(n_q, np.iinfo(np.int64).max, dtype=np.int64)
    best_hamming = np.full(n_q, np.iinfo(np.int64).max, dtype=np.int64)

    for q_start in range(0, n_q, q_step):
        q_end = min(q_start + q_step, n_q)
        q_chunk = q_arr[q_start:q_end]
        rows = np.arange(len(q_chunk))
        ref_step = max(1, max_pairs // len(q_chunk))
        cur_b = best_blosum[q_start:q_end]
        cur_h = best_hamming[q_start:q_end]
        cur_i = best_idx[q_start:q_end]
        for r_start in range(0, n_r, ref_step):
            r_chunk = r_arr[r_start:r_start + ref_step]
            dist = c_arr[q_chunk[:, None, :], r_chunk[None, :, :]].sum(axis=2, dtype=np.int64)
            ham = (q_chunk[:, None, :] != r_chunk[None, :, :]).sum(axis=2, dtype=np.int64)
            comp = dist * (length + 1) + ham
            local_idx = comp.argmin(axis=1)
            local_b = dist[rows, local_idx]
            local_h = ham[rows, local_idx]
            improved = (local_b < cur_b) | ((local_b == cur_b) & (local_h < cur_h))
            cur_b[improved] = local_b[improved]
            cur_h[improved] = local_h[improved]
            cur_i[improved] = r_start + local_idx[improved]
    return best_idx, best_blosum, best_hamming


def nearest_hamming(
    queries: np.ndarray,
    references: np.ndarray,
    *,
    backend: BackendChoice = "auto",
    work_bytes: int = DEFAULT_NUMPY_WORK_BYTES,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the nearest reference peptide per query under Hamming distance.

    Ties are broken by lowest reference index.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(best_idx, best_hamming)`` each of shape ``(Q,)`` and dtype ``int64``.
    """
    q_arr = np.ascontiguousarray(queries, dtype=np.int8)
    r_arr = np.ascontiguousarray(references, dtype=np.int8)
    n_q, length = q_arr.shape
    n_r = r_arr.shape[0]
    if n_q == 0 or n_r == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    if length == 0:
        zeros = np.zeros(n_q, dtype=np.int64)
        return zeros, zeros

    if _use_parakeet(backend, n_q * n_r):
        best_idx = np.asarray(
            _parakeet_kernels()["nearest_hamming"](q_arr, r_arr),
            dtype=np.int64,
        )
        best_hamming = (q_arr != r_arr[best_idx]).sum(axis=1, dtype=np.int64)
        return best_idx, best_hamming

    max_pairs = max(1, work_bytes // (length * np.dtype(bool).itemsize + np.dtype(np.int64).itemsize))
    q_step = min(1000, max_pairs)
    best_idx = np.zeros(n_q, dtype=np.int64)
    best_hamming = np.full(n_q, np.iinfo(np.int64).max, dtype=np.int64)

    for q_start in range(0, n_q, q_step):
        q_end = min(q_start + q_step, n_q)
        q_chunk = q_arr[q_start:q_end]
        rows = np.arange(len(q_chunk))
        ref_step = max(1, max_pairs // len(q_chunk))
        cur_h = best_hamming[q_start:q_end]
        cur_i = best_idx[q_start:q_end]
        for r_start in range(0, n_r, ref_step):
            r_chunk = r_arr[r_start:r_start + ref_step]
            ham = (q_chunk[:, None, :] != r_chunk[None, :, :]).sum(axis=2, dtype=np.int64)
            local_idx = ham.argmin(axis=1)
            local_h = ham[rows, local_idx]
            improved = local_h < cur_h
            cur_h[improved] = local_h[improved]
            cur_i[improved] = r_start + local_idx[improved]
    return best_idx, best_hamming


# ---------------------------------------------------------------------------
# Bounded-radius candidate scan kernels (self_evidence)
# ---------------------------------------------------------------------------


def hamming_within_radius(
    query: np.ndarray,
    references: np.ndarray,
    radius: int,
    *,
    backend: BackendChoice = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(indices, distances)`` of AA21 references within Hamming *radius*.

    Reference rows containing any non-AA21 symbol (code >= 20 and code != 24)
    are skipped. Returned indices are in strictly ascending reference order.
    """
    q_arr = np.ascontiguousarray(query, dtype=np.int8)
    r_arr = np.ascontiguousarray(references, dtype=np.int8)
    n_r = r_arr.shape[0]
    if n_r == 0 or radius < 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    if radius <= 32767 and _use_parakeet(backend, n_r):
        dists = _parakeet_kernels()["hamming_radius"](q_arr, r_arr, int(radius))
        indices = np.flatnonzero(dists >= 0).astype(np.int64, copy=False)
        return indices, dists[indices].astype(np.int64, copy=False)

    idx_parts: list[np.ndarray] = []
    dist_parts: list[np.ndarray] = []
    for start in range(0, n_r, 65536):
        chunk = r_arr[start:start + 65536]
        dists = (chunk != q_arr).sum(axis=1, dtype=np.int64)
        valid = ~((chunk >= _N_STD_AA) & (chunk != _U_CODE)).any(axis=1)
        hits = np.flatnonzero((dists <= radius) & valid)
        if len(hits):
            idx_parts.append(hits.astype(np.int64) + start)
            dist_parts.append(dists[hits])
    if not idx_parts:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    return np.concatenate(idx_parts), np.concatenate(dist_parts)


def _levenshtein_numpy_chunk(chunk: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Two-row Wagner-Fischer Levenshtein distances from *query* to each row."""
    length = chunk.shape[1]
    previous = np.broadcast_to(
        np.arange(length + 1, dtype=np.int64), (len(chunk), length + 1),
    ).copy()
    current = np.empty_like(previous)
    for i, residue in enumerate(query, 1):
        current[:, 0] = i
        for j in range(1, length + 1):
            current[:, j] = np.minimum(
                np.minimum(previous[:, j] + 1, current[:, j - 1] + 1),
                previous[:, j - 1] + (chunk[:, j - 1] != residue),
            )
        previous, current = current, previous
    return previous[:, -1]


def levenshtein_within_radius(
    query: np.ndarray,
    references: np.ndarray,
    radius: int,
    *,
    backend: BackendChoice = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(indices, distances)`` of AA21 references within Levenshtein *radius*.

    Uses Myers' 64-bit bit-parallel edit distance in Parakeet for queries up to
    64 residues (covering all Class I and Class II MHC peptides with zero
    per-peptide DP array allocations) and falls back cleanly to 2-row DP for
    longer queries or the NumPy backend. Reference rows containing any non-AA21
    symbol are skipped. Returned indices are in strictly ascending reference
    order.
    """
    q_arr = np.ascontiguousarray(query, dtype=np.int8)
    r_arr = np.ascontiguousarray(references, dtype=np.int8)
    n_r = r_arr.shape[0]
    m = len(q_arr)
    if n_r == 0 or radius < 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    if 1 <= m <= 64 and radius <= 32767 and _use_parakeet(backend, n_r):
        dists = _parakeet_kernels()["levenshtein_myers"](q_arr, r_arr, int(radius))
        indices = np.flatnonzero(dists >= 0).astype(np.int64, copy=False)
        return indices, dists[indices].astype(np.int64, copy=False)

    idx_parts: list[np.ndarray] = []
    dist_parts: list[np.ndarray] = []
    for start in range(0, n_r, 65536):
        chunk = r_arr[start:start + 65536]
        valid = ~((chunk >= _N_STD_AA) & (chunk != _U_CODE)).any(axis=1)
        if not valid.any():
            continue
        valid_pos = np.flatnonzero(valid)
        dists = _levenshtein_numpy_chunk(chunk[valid_pos], q_arr)
        hits = np.flatnonzero(dists <= radius)
        if len(hits):
            idx_parts.append(valid_pos[hits].astype(np.int64) + start)
            dist_parts.append(dists[hits].astype(np.int64))
    if not idx_parts:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    return np.concatenate(idx_parts), np.concatenate(dist_parts)


__all__ = [
    "AA21_CODES",
    "CODE_TO_ASCII",
    "DEFAULT_NUMPY_WORK_BYTES",
    "MAX_PACKED_KMER_LENGTH",
    "PARAKEET_WORK_THRESHOLD",
    "decode_kmer_keys",
    "encode_kmer_keys",
    "extract_byte_windows",
    "hamming_within_radius",
    "levenshtein_within_radius",
    "nearest_blosum62",
    "nearest_hamming",
    "pack_single_peptide",
    "packed_1del_neighbors",
    "packed_1ins_neighbors",
    "packed_1sub_neighbors",
    "parakeet_available",
    "protein_prefix_index",
]
