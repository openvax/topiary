"""Stage 1: Species-general proteome corpus selection and lossless multi-context extraction (#956).

Resolves reference Ensembl proteomes (via ``pyensembl``), optional noncanonical
ORFs and viral catalogs (via ``orfdata``), custom FASTA/GTF proteomes, plain
sequence dictionaries, or pre-extracted somatic peptide tables into a single
deduplicated :class:`ProteomeCorpus` with full ``(protein_id, transcript_id,
gene_id, gene_symbol, biotype, orf_source, protein_length, seq_id)``
provenance.

Multi-context peptide extraction iterates one peptide length ``L`` at a time so
genome-wide scans (e.g. 245k Ensembl proteins, 6M+ distinct 15-aa flanking
contexts) remain bounded in host memory while preserving every distinct
``(peptide, n_flank, c_flank)`` context and auditing skipped non-standard amino
acids.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
import gzip
import hashlib
import logging
from operator import itemgetter
import os
from pathlib import Path
import re
import threading
from typing import Any, Literal
import uuid

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pyensembl import normalize_species_name

from ..amino_acids import AMINO_ACIDS
from ..inputs import read_fasta
from ..protein_synthesis import (
    NONCODING_TRANSCRIPT_BIOTYPES,
    normalize_transcript_id,
)
from ..sources import ensembl_genome

logger = logging.getLogger(__name__)

CANONICAL_AMINO_ACID_SET: frozenset[str] = frozenset(AMINO_ACIDS)

PROTEIN_CATALOG_COLUMNS: tuple[str, ...] = (
    "protein_id",
    "transcript_id",
    "gene_id",
    "gene_symbol",
    "biotype",
    "orf_source",
    "protein_length",
    "seq_id",
    "sequence",
)

OCCURRENCE_COLUMNS: tuple[str, ...] = (
    "peptide",
    "seq_id",
    "start_pos",
    "n_flank",
    "c_flank",
)

COMPACT_OCCURRENCE_COLUMNS: tuple[str, ...] = (
    "context_id",
    "seq_id",
    "start_pos",
)

_CANONICAL_ASCII_MASK = np.zeros(256, dtype=np.bool_)
for _aa_ch in AMINO_ACIDS:
    _CANONICAL_ASCII_MASK[ord(_aa_ch)] = True
_CANONICAL_ASCII_MASK.flags.writeable = False

# Bucket by first peptide residue once a single length exceeds this many
# windows so peak working memory stays bounded (< 300 MB) on full proteomes
# while tiny corpora finish in a single vectorized pass.
_FIRST_BYTE_BUCKET_THRESHOLD = 250_000


@dataclass(frozen=True)
class PackedProteinBuffer:
    """Contiguous null-separated ``uint8`` buffer holding unique protein sequences.

    Every protein is separated by ``pad = max(1, flank_length)`` ``0x00`` bytes
    on both sides so slicing ``flat[pos - flank_length : pos + length + flank_length]``
    is automatically zero-padded at termini and can never bleed across protein
    boundaries.
    """

    flat: np.ndarray
    pad: int
    prot_starts: np.ndarray
    prot_ends: np.ndarray
    prot_seq_ids: np.ndarray
    seq_id_to_slot: dict[int, int]


def pack_protein_sequences(
    seq_ids: Sequence[int] | np.ndarray,
    seq_strs: Sequence[str],
    *,
    flank_length: int = 15,
) -> PackedProteinBuffer | None:
    """Pack uppercase ASCII protein sequences into one null-separated ``uint8`` buffer.

    Returns ``None`` if any sequence contains non-ASCII characters or embedded
    null bytes so callers can fall back cleanly to Python string slicing.
    """
    pad = max(1, int(flank_length))
    n = len(seq_strs)
    if n == 0:
        return PackedProteinBuffer(
            flat=np.zeros(pad, dtype=np.uint8),
            pad=pad,
            prot_starts=np.empty(0, dtype=np.int64),
            prot_ends=np.empty(0, dtype=np.int64),
            prot_seq_ids=np.empty(0, dtype=np.int64),
            seq_id_to_slot={},
        )
    encoded: list[bytes] = []
    for raw in seq_strs:
        try:
            b = str(raw).strip().upper().rstrip("*").encode("ascii")
        except UnicodeEncodeError:
            return None
        if b"\x00" in b:
            return None
        encoded.append(b)
    sep = b"\x00" * pad
    raw_buf = sep + sep.join(encoded) + sep
    flat = np.frombuffer(raw_buf, dtype=np.uint8)
    lengths = np.fromiter((len(b) for b in encoded), dtype=np.int64, count=n)
    starts = np.empty(n, dtype=np.int64)
    starts[0] = pad
    if n > 1:
        starts[1:] = pad + np.cumsum(lengths[:-1] + pad)
    ends = starts + lengths
    sid_arr = np.asarray(seq_ids, dtype=np.int64)
    seq_id_to_slot = {int(sid): idx for idx, sid in enumerate(sid_arr.tolist())}
    return PackedProteinBuffer(
        flat=flat,
        pad=pad,
        prot_starts=starts,
        prot_ends=ends,
        prot_seq_ids=sid_arr,
        seq_id_to_slot=seq_id_to_slot,
    )


def _extract_fixed_strings_arrow(
    flat: np.ndarray,
    positions: np.ndarray,
    width: int,
) -> pa.Array:
    """Zero-Python-string extraction of fixed-width ASCII slices into a PyArrow StringArray."""
    n = len(positions)
    if n == 0:
        return pa.array([], type=pa.string())
    if width <= 0:
        return pa.array([""] * n, type=pa.string())
    win_view = np.lib.stride_tricks.sliding_window_view(flat, width)
    raw = np.ascontiguousarray(win_view[positions])
    return pa.FixedSizeBinaryArray.from_buffers(
        pa.binary(width),
        n,
        [None, pa.py_buffer(raw)],
    ).cast(pa.string())


def _extract_flank_strings_arrow(
    flat: np.ndarray,
    positions: np.ndarray,
    flank_length: int,
    *,
    side: Literal["n", "c"],
) -> pa.Array:
    """Extract null-trimmed N- or C-terminal flanks directly in PyArrow C++."""
    n = len(positions)
    if n == 0:
        return pa.array([], type=pa.string())
    if flank_length <= 0:
        return pa.array([""] * n, type=pa.string())
    fixed = _extract_fixed_strings_arrow(flat, positions, flank_length)
    trim_fn = getattr(pc, "utf8_ltrim" if side == "n" else "utf8_rtrim")
    return trim_fn(fixed, "\x00")


def contexts_need_flank_reconstruction(
    df: pd.DataFrame,
    *,
    seq_id_col: str = "primary_seq_id",
    start_pos_col: str = "primary_start_pos",
) -> bool:
    """Return ``True`` if *df* lacks stored flanks or has unstored null reference flanks."""
    if df.empty:
        return False
    if "n_flank" not in df.columns or "c_flank" not in df.columns:
        return True
    has_coords = (
        (seq_id_col in df.columns and start_pos_col in df.columns)
        or ("seq_id" in df.columns and "start_pos" in df.columns)
    )
    if has_coords:
        return bool(df["n_flank"].isna().any() or df["c_flank"].isna().any())
    return False


def reconstruct_context_flanks(
    df: pd.DataFrame,
    proteins_df: pd.DataFrame,
    *,
    flank_length: int = 15,
    flank_radius_n: int | None = None,
    flank_radius_c: int | None = None,
    include_peptide: bool = False,
    seq_id_col: str = "primary_seq_id",
    start_pos_col: str = "primary_start_pos",
    length_col: str = "peptide_length",
) -> pd.DataFrame:
    """Reconstruct exact ``n_flank`` and ``c_flank`` (and optionally ``peptide``) from ``proteins_df``.

    Uses a single contiguous null-padded ``uint8`` buffer over unique protein
    sequences so archives written with ``store_flanks=False`` (or compact
    coordinate-only occurrences) can restore flanks of any requested radius on
    demand without duplicating 30-aa flanking strings on disk. Overlay rows
    with ``seq_id < 0`` keep their existing ``n_flank`` / ``c_flank`` values.

    Parameters
    ----------
    df : pandas.DataFrame
        Context or occurrence frame containing coordinate columns.
    proteins_df : pandas.DataFrame
        Proteome catalog containing ``seq_id`` and ``sequence``.
    flank_length : int, default 15
        Default N- and C-terminal flank radius when per-side radii are omitted.
    flank_radius_n, flank_radius_c : int, optional
        Optional per-side flank radii overriding *flank_length*.
    include_peptide : bool, default False
        When ``True`` and ``peptide`` is absent from *df*, also reconstruct
        ``peptide`` from ``(seq_id, start_pos, peptide_length)``.

    Returns
    -------
    pandas.DataFrame
        Copy of *df* with ``n_flank`` and ``c_flank`` populated.
    """
    rn = int(flank_length if flank_radius_n is None else flank_radius_n)
    rc = int(flank_length if flank_radius_c is None else flank_radius_c)
    if rn < 0 or rc < 0:
        raise ValueError(f"Flank radii must be >= 0, got rn={rn}, rc={rc}.")

    out = df.copy()
    if out.empty:
        if include_peptide and "peptide" not in out.columns:
            out["peptide"] = pd.Series([], index=out.index, dtype="str")
        if "n_flank" not in out.columns:
            out["n_flank"] = pd.Series([], index=out.index, dtype="str")
        if "c_flank" not in out.columns:
            out["c_flank"] = pd.Series([], index=out.index, dtype="str")
        return out

    if seq_id_col not in out.columns or start_pos_col not in out.columns:
        if "n_flank" not in out.columns:
            out["n_flank"] = ""
        if "c_flank" not in out.columns:
            out["c_flank"] = ""
        return out

    n_rows = len(out)
    existing_nf = (
        out["n_flank"].fillna("").astype(str).tolist()
        if "n_flank" in out.columns
        else [""] * n_rows
    )
    existing_cf = (
        out["c_flank"].fillna("").astype(str).tolist()
        if "c_flank" in out.columns
        else [""] * n_rows
    )
    if "n_flank" in out.columns and rn >= 0:
        existing_nf = [s[-rn:] if rn > 0 else "" for s in existing_nf]
    if "c_flank" in out.columns and rc >= 0:
        existing_cf = [s[:rc] if rc > 0 else "" for s in existing_cf]

    unique_prots = (
        proteins_df[["seq_id", "sequence"]]
        .drop_duplicates(subset=["seq_id"])
        .sort_values("seq_id", kind="mergesort")
        .reset_index(drop=True)
    )
    pad = max(1, rn, rc)
    packed = pack_protein_sequences(
        unique_prots["seq_id"].to_numpy(dtype=np.int64),
        unique_prots["sequence"].tolist(),
        flank_length=pad,
    )

    seq_ids_arr = pd.to_numeric(out[seq_id_col], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
    starts_arr = pd.to_numeric(out[start_pos_col], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
    if length_col in out.columns:
        lens_arr = pd.to_numeric(out[length_col], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
    elif "peptide" in out.columns:
        lens_arr = out["peptide"].fillna("").astype(str).str.len().to_numpy(dtype=np.int64)
    else:
        lens_arr = np.zeros(n_rows, dtype=np.int64)

    if packed is None:
        # Rare non-ASCII protein fallback
        seq_map = dict(
            zip(
                unique_prots["seq_id"].astype(int).tolist(),
                unique_prots["sequence"].astype(str).tolist(),
                strict=True,
            )
        )
        peps_out = (
            out["peptide"].fillna("").astype(str).tolist()
            if "peptide" in out.columns
            else [""] * n_rows
        )
        for i in range(n_rows):
            sid = int(seq_ids_arr[i])
            st = int(starts_arr[i])
            ln = int(lens_arr[i])
            seq = seq_map.get(sid)
            if seq is None or st < 0 or ln <= 0:
                continue
            if include_peptide and "peptide" not in out.columns:
                peps_out[i] = seq[st : st + ln]
            existing_nf[i] = seq[max(0, st - rn) : st] if rn > 0 else ""
            existing_cf[i] = seq[st + ln : min(len(seq), st + ln + rc)] if rc > 0 else ""
        if include_peptide and "peptide" not in out.columns:
            out["peptide"] = peps_out
        out["n_flank"] = existing_nf
        out["c_flank"] = existing_cf
        return out

    slot_arr = np.fromiter(
        (packed.seq_id_to_slot.get(int(s), -1) for s in seq_ids_arr),
        dtype=np.int64,
        count=n_rows,
    )
    ref_mask = (slot_arr >= 0) & (starts_arr >= 0) & (lens_arr > 0)
    if not ref_mask.any():
        out["n_flank"] = existing_nf
        out["c_flank"] = existing_cf
        if include_peptide and "peptide" not in out.columns:
            out["peptide"] = ""
        return out

    ref_idx = np.flatnonzero(ref_mask)
    flat_pos = packed.prot_starts[slot_arr[ref_idx]] + starts_arr[ref_idx]
    ref_lens = lens_arr[ref_idx]

    nf_pa = _extract_flank_strings_arrow(packed.flat, flat_pos - rn, rn, side="n")
    cf_pa = _extract_flank_strings_arrow(packed.flat, flat_pos + ref_lens, rc, side="c")

    if ref_mask.all():
        out["n_flank"] = nf_pa.to_pandas().to_numpy()
        out["c_flank"] = cf_pa.to_pandas().to_numpy()
    else:
        nf_vals = nf_pa.to_pylist()
        cf_vals = cf_pa.to_pylist()
        for pos_i, nf_s, cf_s in zip(ref_idx.tolist(), nf_vals, cf_vals, strict=True):
            existing_nf[pos_i] = nf_s
            existing_cf[pos_i] = cf_s
        out["n_flank"] = existing_nf
        out["c_flank"] = existing_cf

    if include_peptide and "peptide" not in out.columns:
        peps_res = [""] * n_rows
        for pep_len in sorted(set(ref_lens.tolist())):
            sub_mask = ref_lens == pep_len
            sub_rows = ref_idx[sub_mask]
            sub_pos = flat_pos[sub_mask]
            pep_vals = _extract_fixed_strings_arrow(packed.flat, sub_pos, int(pep_len)).to_pylist()
            for r_i, p_s in zip(sub_rows.tolist(), pep_vals, strict=True):
                peps_res[r_i] = p_s
        out["peptide"] = peps_res

    return out


def _dedup_bucket_positions(
    packed: PackedProteinBuffer,
    pos: np.ndarray,
    length: int,
    flank_length: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Two-stage exact pure-NumPy deduplication on ``(peptide, n_flank, c_flank)``.

    Stage 1 sorts on the first 8 peptide bytes packed as ``uint64`` (when
    ``length >= 8``) so unique 8-mer prefixes skip 39-byte flank comparison
    entirely. Stage 2 sorts only 8-mer prefix collisions on their exact
    contiguous ``(length + 2 * flank_length)``-byte window inside the null-
    padded buffer and computes ``n_occurrences``, ``n_unique_sequences``,
    ``primary_seq_id``, and ``primary_start_pos`` in one vectorized ``lexsort``
    + ``reduceat`` pass.
    """
    n_occ = len(pos)
    prot_idx = np.searchsorted(packed.prot_ends, pos, side="right")
    occ_seq_ids = packed.prot_seq_ids[prot_idx]
    occ_starts = (pos - packed.prot_starts[prot_idx]).astype(np.int32)
    occ_ctx_idx = np.empty(n_occ, dtype=np.int32)

    if n_occ == 1:
        occ_ctx_idx[0] = 0
        return (
            pos.copy(),
            np.array([1], dtype=np.int64),
            np.array([1], dtype=np.int64),
            occ_seq_ids.copy(),
            occ_starts.copy(),
            occ_seq_ids,
            occ_starts,
            occ_ctx_idx,
        )

    if length >= 8:
        u8_view = np.lib.stride_tricks.sliding_window_view(packed.flat, 8).view(np.uint64).ravel()
        k8 = u8_view[pos]
        ord8 = np.argsort(k8)
        k8_s = k8[ord8]
        same_next = np.empty(n_occ, dtype=np.bool_)
        same_next[:-1] = k8_s[:-1] == k8_s[1:]
        same_next[-1] = False
        has_dup = same_next.copy()
        has_dup[1:] |= same_next[:-1]
        s_orig = ord8[~has_dup]
        c_orig = ord8[has_dup]
    else:
        s_orig = np.empty(0, dtype=np.int64)
        c_orig = np.arange(n_occ, dtype=np.int64)

    n_s = len(s_orig)
    if n_s > 0:
        occ_ctx_idx[s_orig] = np.arange(n_s, dtype=np.int32)
        s_flat_pos = pos[s_orig]
        s_n_occ = np.ones(n_s, dtype=np.int64)
        s_n_uniq = np.ones(n_s, dtype=np.int64)
        s_prim_sid = occ_seq_ids[s_orig]
        s_prim_start = occ_starts[s_orig]
    else:
        s_flat_pos = np.empty(0, dtype=np.int64)
        s_n_occ = np.empty(0, dtype=np.int64)
        s_n_uniq = np.empty(0, dtype=np.int64)
        s_prim_sid = np.empty(0, dtype=np.int64)
        s_prim_start = np.empty(0, dtype=np.int32)

    n_c = len(c_orig)
    if n_c > 0:
        f = int(flank_length)
        width = length + 2 * f
        ctx_view = np.lib.stride_tricks.sliding_window_view(packed.flat, width)
        c_block = np.ascontiguousarray(ctx_view[pos[c_orig] - f])
        c_keys = c_block.view(f"V{width}").ravel()
        c_ord = np.argsort(c_keys)
        c_keys_s = c_keys[c_ord]
        c_is_new = np.empty(n_c, dtype=np.bool_)
        c_is_new[0] = True
        c_is_new[1:] = c_keys_s[1:] != c_keys_s[:-1]
        c_gid = np.cumsum(c_is_new, dtype=np.int32) - 1
        c_members = c_orig[c_ord]

        lex = np.lexsort((occ_starts[c_members], occ_seq_ids[c_members], c_gid))
        m_ord = c_members[lex]
        g_ord = c_gid[lex]
        sid_ord = occ_seq_ids[m_ord]
        st_ord = occ_starts[m_ord]

        g_new = np.empty(n_c, dtype=np.bool_)
        g_new[0] = True
        g_new[1:] = g_ord[1:] != g_ord[:-1]
        g_starts = np.flatnonzero(g_new)
        g_ends = np.empty_like(g_starts)
        g_ends[:-1] = g_starts[1:]
        g_ends[-1] = n_c

        cg_n_occ = (g_ends - g_starts).astype(np.int64)
        is_new_seq = np.empty(n_c, dtype=np.bool_)
        is_new_seq[0] = True
        is_new_seq[1:] = g_new[1:] | (sid_ord[1:] != sid_ord[:-1])
        cg_n_uniq = np.add.reduceat(is_new_seq.astype(np.int64), g_starts)
        cg_prim_sid = sid_ord[g_starts]
        cg_prim_start = st_ord[g_starts]
        cg_flat_pos = pos[m_ord[g_starts]]
        occ_ctx_idx[m_ord] = n_s + g_ord
    else:
        cg_flat_pos = np.empty(0, dtype=np.int64)
        cg_n_occ = np.empty(0, dtype=np.int64)
        cg_n_uniq = np.empty(0, dtype=np.int64)
        cg_prim_sid = np.empty(0, dtype=np.int64)
        cg_prim_start = np.empty(0, dtype=np.int32)

    if n_s > 0 and n_c > 0:
        u_flat_pos = np.concatenate([s_flat_pos, cg_flat_pos])
        u_n_occ = np.concatenate([s_n_occ, cg_n_occ])
        u_n_uniq = np.concatenate([s_n_uniq, cg_n_uniq])
        u_prim_sid = np.concatenate([s_prim_sid, cg_prim_sid])
        u_prim_start = np.concatenate([s_prim_start, cg_prim_start])
    elif n_s > 0:
        u_flat_pos, u_n_occ, u_n_uniq, u_prim_sid, u_prim_start = (
            s_flat_pos, s_n_occ, s_n_uniq, s_prim_sid, s_prim_start,
        )
    else:
        u_flat_pos, u_n_occ, u_n_uniq, u_prim_sid, u_prim_start = (
            cg_flat_pos, cg_n_occ, cg_n_uniq, cg_prim_sid, cg_prim_start,
        )

    return (
        u_flat_pos,
        u_n_occ,
        u_n_uniq,
        u_prim_sid,
        u_prim_start,
        occ_seq_ids,
        occ_starts,
        occ_ctx_idx,
    )


def _iter_non_ascii_length_batches(
    seq_ids: np.ndarray,
    seq_strs: Sequence[str],
    *,
    length_tuple: tuple[int, ...],
    flank_length: int,
    drop_nonstandard_aa: bool,
    include_occurrences: bool,
    include_flanks: bool,
    occurrences_mode: Literal["full", "compact"] = "full",
) -> Iterator[tuple[pd.DataFrame | None, pd.DataFrame, dict[str, int]]]:
    """Fallback batch iterator for corpora containing non-ASCII characters."""
    for length in length_tuple:
        peps: list[str] = []
        sids: list[int] = []
        starts: list[int] = []
        nflanks: list[str] = []
        cflanks: list[str] = []
        n_nonstandard = 0
        for sid, seq in zip(seq_ids, seq_strs, strict=True):
            seq_len = len(seq)
            if seq_len < length:
                continue
            for start in range(seq_len - length + 1):
                end = start + length
                pep = seq[start:end]
                if drop_nonstandard_aa and not set(pep).issubset(CANONICAL_AMINO_ACID_SET):
                    n_nonstandard += 1
                    continue
                nf = seq[max(0, start - flank_length) : start] if flank_length > 0 else ""
                cf = seq[end : min(seq_len, end + flank_length)] if flank_length > 0 else ""
                peps.append(pep)
                sids.append(int(sid))
                starts.append(start)
                nflanks.append(nf)
                cflanks.append(cf)
        if not peps:
            if n_nonstandard:
                yield None, pd.DataFrame(), {"length": length, "n_occurrences": 0, "n_nonstandard_skipped": n_nonstandard}
            continue
        occ_df = pd.DataFrame({
            "peptide": peps,
            "seq_id": np.asarray(sids, dtype=np.int64),
            "start_pos": np.asarray(starts, dtype=np.int32),
            "n_flank": nflanks,
            "c_flank": cflanks,
        })
        occ_sorted = occ_df.sort_values(["seq_id", "start_pos"], kind="mergesort")
        ctx_df = (
            occ_sorted.groupby(["peptide", "n_flank", "c_flank"], sort=True)
            .agg(
                n_occurrences=("seq_id", "size"),
                n_unique_sequences=("seq_id", "nunique"),
                primary_seq_id=("seq_id", "first"),
                primary_start_pos=("start_pos", "first"),
            )
            .reset_index()
        )
        ctx_df["peptide_length"] = np.int64(length)
        occ_out: pd.DataFrame | None = None
        if include_occurrences:
            if occurrences_mode == "compact":
                ctx_key = ctx_df[["peptide", "n_flank", "c_flank"]].copy()
                ctx_key["context_local_id"] = np.arange(len(ctx_key), dtype=np.int32)
                mapped = occ_df.merge(ctx_key, on=["peptide", "n_flank", "c_flank"], how="left")
                occ_out = pd.DataFrame({
                    "context_local_id": mapped["context_local_id"].to_numpy(dtype=np.int32),
                    "seq_id": mapped["seq_id"].to_numpy(dtype=np.int32),
                    "start_pos": mapped["start_pos"].to_numpy(dtype=np.int32),
                })
            else:
                occ_out = occ_df.copy()
                occ_out["start_pos"] = occ_out["start_pos"].astype(np.int64)
        if not include_flanks:
            ctx_df = ctx_df.drop(columns=["n_flank", "c_flank"])
        yield (
            occ_out,
            ctx_df,
            {"length": length, "n_occurrences": len(peps), "n_nonstandard_skipped": n_nonstandard},
        )


def iter_peptide_context_batches(
    corpus: ProteomeCorpus,
    *,
    lengths: Sequence[int] = (8, 9, 10, 11, 12),
    flank_length: int = 15,
    drop_nonstandard_aa: bool = True,
    include_occurrences: bool = True,
    include_flanks: bool = True,
    occurrences_mode: Literal["full", "compact"] = "full",
) -> Iterator[tuple[pd.DataFrame | None, pd.DataFrame, dict[str, int]]]:
    """Stream deduplicated ``(occ_batch, ctx_batch, batch_stats)`` batches in pure NumPy + PyArrow.

    Processes one peptide length ``L`` at a time and partitions large lengths by
    first residue byte (20 canonical buckets) so peak memory stays bounded
    (< 300 MB even across 35M-aa mammalian proteomes) while guaranteeing that all
    occurrences of any given peptide live in the same batch for exact
    per-peptide abundance aggregation.

    Parameters
    ----------
    corpus : ProteomeCorpus
        Resolved protein corpus from :func:`load_proteome_corpus`.
    lengths : sequence of int, default (8, 9, 10, 11, 12)
        Peptide lengths to extract in ascending order.
    flank_length : int, default 15
        N- and C-terminal flanking radius defining distinct contexts.
    drop_nonstandard_aa : bool, default True
        Exclude windows containing non-canonical amino acids.
    include_occurrences : bool, default True
        Whether to emit an occurrence batch alongside each context batch.
    include_flanks : bool, default True
        When ``False``, omit ``n_flank`` and ``c_flank`` strings from emitted
        context batches while keeping ``primary_seq_id``, ``primary_start_pos``,
        and ``peptide_length`` so flanks can be reconstructed on demand via
        :func:`reconstruct_context_flanks`.
    occurrences_mode : {"full", "compact"}, default "full"
        ``"full"`` emits ``(peptide, seq_id, start_pos, n_flank, c_flank)``.
        ``"compact"`` emits only ``(context_local_id, seq_id, start_pos)``
        (zero string duplication).
    """
    if isinstance(flank_length, bool) or not isinstance(flank_length, int) or flank_length < 0:
        raise ValueError(f"flank_length must be an int >= 0, got {flank_length!r}.")
    if occurrences_mode not in ("full", "compact"):
        raise ValueError(f"occurrences_mode must be 'full' or 'compact', got {occurrences_mode!r}.")
    length_tuple = _normalize_lengths(lengths)

    unique_seqs = corpus.unique_sequences
    if unique_seqs.empty:
        return

    seq_ids = unique_seqs["seq_id"].to_numpy(dtype=np.int64)
    seq_strs = unique_seqs["sequence"].tolist()
    packed = pack_protein_sequences(seq_ids, seq_strs, flank_length=flank_length)
    if packed is None:
        yield from _iter_non_ascii_length_batches(
            seq_ids,
            seq_strs,
            length_tuple=length_tuple,
            flank_length=flank_length,
            drop_nonstandard_aa=drop_nonstandard_aa,
            include_occurrences=include_occurrences,
            include_flanks=include_flanks,
            occurrences_mode=occurrences_mode,
        )
        return

    flat = packed.flat
    prot_lengths = packed.prot_ends - packed.prot_starts
    is_bad = (~_CANONICAL_ASCII_MASK[flat]) if drop_nonstandard_aa else (flat == 0)
    bad_csum = np.empty(len(flat) + 1, dtype=np.int32)
    bad_csum[0] = 0
    np.cumsum(is_bad, out=bad_csum[1:])

    for length in length_tuple:
        total_windows = int(np.maximum(0, prot_lengths - length + 1).sum())
        if total_windows == 0:
            continue
        valid_pos = np.flatnonzero(bad_csum[length:] == bad_csum[:-length]).astype(np.int64)
        n_nonstandard = (total_windows - len(valid_pos)) if drop_nonstandard_aa else 0
        if len(valid_pos) == 0:
            if n_nonstandard:
                yield None, pd.DataFrame(), {
                    "length": length,
                    "n_occurrences": 0,
                    "n_nonstandard_skipped": n_nonstandard,
                }
            continue

        if len(valid_pos) >= _FIRST_BYTE_BUCKET_THRESHOLD:
            first_bytes = flat[valid_pos]
            bucket_values = np.unique(first_bytes)
            buckets = [valid_pos[first_bytes == b] for b in bucket_values]
        else:
            buckets = [valid_pos]

        for b_idx, bpos in enumerate(buckets):
            if len(bpos) == 0:
                continue
            (
                u_flat_pos,
                u_n_occ,
                u_n_uniq,
                u_prim_sid,
                u_prim_start,
                occ_seq_ids,
                occ_starts,
                occ_ctx_idx,
            ) = _dedup_bucket_positions(packed, bpos, length, flank_length)

            n_u = len(u_flat_pos)
            if n_u > 1:
                pep_view = np.lib.stride_tricks.sliding_window_view(flat, length)
                pep_keys = np.ascontiguousarray(pep_view[u_flat_pos]).view(f"V{length}").ravel()
                perm = np.argsort(pep_keys, kind="mergesort")
                sorted_keys = pep_keys[perm]
                dup_adj = sorted_keys[1:] == sorted_keys[:-1]
                if dup_adj.any() and flank_length > 0:
                    # Only materialize flank strings on the tiny fraction of duplicate-peptide runs
                    # to guarantee exact deterministic (peptide, n_flank, c_flank) ordering.
                    run_starts = np.flatnonzero(np.concatenate(([True], ~dup_adj)))
                    run_ends = np.concatenate((run_starts[1:], [n_u]))
                    tie_runs = np.flatnonzero((run_ends - run_starts) > 1)
                    for r_idx in tie_runs.tolist():
                        rs = int(run_starts[r_idx])
                        re_ = int(run_ends[r_idx])
                        sub_pos = u_flat_pos[perm[rs:re_]]
                        sub_nf = _extract_flank_strings_arrow(
                            flat, sub_pos - flank_length, flank_length, side="n"
                        ).to_pylist()
                        sub_cf = _extract_flank_strings_arrow(
                            flat, sub_pos + length, flank_length, side="c"
                        ).to_pylist()
                        sub_ord = sorted(range(re_ - rs), key=lambda k: (sub_nf[k], sub_cf[k]))
                        perm[rs:re_] = perm[rs:re_][sub_ord]
                u_flat_pos = u_flat_pos[perm]
                u_n_occ = u_n_occ[perm]
                u_n_uniq = u_n_uniq[perm]
                u_prim_sid = u_prim_sid[perm]
                u_prim_start = u_prim_start[perm]
            else:
                perm = np.arange(n_u, dtype=np.int64)

            pep_pa = _extract_fixed_strings_arrow(flat, u_flat_pos, length)
            if include_flanks:
                nf_pa = _extract_flank_strings_arrow(flat, u_flat_pos - flank_length, flank_length, side="n")
                cf_pa = _extract_flank_strings_arrow(flat, u_flat_pos + length, flank_length, side="c")
                ctx_df = pd.DataFrame({
                    "peptide": pep_pa.to_pandas().to_numpy(),
                    "n_flank": nf_pa.to_pandas().to_numpy(),
                    "c_flank": cf_pa.to_pandas().to_numpy(),
                    "n_occurrences": u_n_occ,
                    "n_unique_sequences": u_n_uniq,
                    "primary_seq_id": u_prim_sid,
                    "primary_start_pos": u_prim_start,
                    "peptide_length": np.full(n_u, length, dtype=np.int64),
                })
            else:
                ctx_df = pd.DataFrame({
                    "peptide": pep_pa.to_pandas().to_numpy(),
                    "peptide_length": np.full(n_u, length, dtype=np.int64),
                    "n_occurrences": u_n_occ,
                    "n_unique_sequences": u_n_uniq,
                    "primary_seq_id": u_prim_sid,
                    "primary_start_pos": u_prim_start,
                })

            occ_df: pd.DataFrame | None = None
            if include_occurrences:
                inv_perm = np.empty(len(perm), dtype=np.int32)
                inv_perm[perm] = np.arange(len(perm), dtype=np.int32)
                remapped_ctx = inv_perm[occ_ctx_idx]
                if occurrences_mode == "compact":
                    occ_df = pd.DataFrame({
                        "context_local_id": remapped_ctx,
                        "seq_id": occ_seq_ids.astype(np.int32, copy=False),
                        "start_pos": occ_starts,
                    })
                else:
                    occ_pep = _extract_fixed_strings_arrow(flat, bpos, length).to_pandas().to_numpy()
                    occ_nf = _extract_flank_strings_arrow(
                        flat, bpos - flank_length, flank_length, side="n"
                    ).to_pandas().to_numpy()
                    occ_cf = _extract_flank_strings_arrow(
                        flat, bpos + length, flank_length, side="c"
                    ).to_pandas().to_numpy()
                    occ_df = pd.DataFrame({
                        "peptide": occ_pep,
                        "seq_id": occ_seq_ids,
                        "start_pos": occ_starts.astype(np.int64),
                        "n_flank": occ_nf,
                        "c_flank": occ_cf,
                    })

            yield occ_df, ctx_df, {
                "length": length,
                "n_occurrences": len(bpos),
                "n_nonstandard_skipped": n_nonstandard if b_idx == 0 else 0,
            }


@dataclass(frozen=True)
class ProteomeCorpus:
    """Resolved proteome catalog and optional spliced-transcript or pre-extracted peptide tables.

    Attributes
    ----------
    proteins_df : pandas.DataFrame
        One row per ``(protein_id, transcript_id, orf_source)`` mapping with
        deterministic integer ``seq_id`` deduplicating identical amino-acid
        sequences while retaining every encoding transcript for downstream
        ``peptide_tpm`` and synthesis-rate aggregation.
    transcripts_df : pandas.DataFrame or None
        Optional spliced mRNA table with ``transcript_id``, ``tx_sequence``,
        ``utr5_size``, ``cds_size`` (and optional ``gene_id``, ``gene_symbol``,
        ``biotype``) used for live ``orfdata`` translation-efficiency scoring.
    preextracted_peptides_df : pandas.DataFrame or None
        Optional pre-extracted candidate peptide+flank table supplied via
        ``--input-peptides`` (standalone somatic mutant / custom table mode).
    extra_peptides_df : pandas.DataFrame or None
        Optional additive mutant peptide+flank overlay supplied via
        ``--extra-peptides`` composed ON TOP of a reference proteome.
    extra_fragments : tuple
        Optional additive somatic mutant :class:`topiary.ProteinFragment`
        overlays translated from ``--extra-variants`` (VCF/MAF/VariantCollection).
    provenance : dict
        JSON-serializable provenance metadata recorded in ``manifest.json``
        (species, assembly, Ensembl release, ``orfdata`` version and ncORF
        sources, custom input SHA-256 digests, and corpus counts).
    """

    proteins_df: pd.DataFrame
    transcripts_df: pd.DataFrame | None = None
    preextracted_peptides_df: pd.DataFrame | None = None
    extra_peptides_df: pd.DataFrame | None = None
    extra_fragments: tuple[Any, ...] = ()
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def is_preextracted(self) -> bool:
        """Whether this corpus came from a pre-extracted peptide table."""
        return self.preextracted_peptides_df is not None

    @property
    def unique_sequences(self) -> pd.DataFrame:
        """Return unique ``(seq_id, sequence, protein_length)`` rows sorted by ``seq_id``."""
        if self.proteins_df.empty:
            return pd.DataFrame(columns=["seq_id", "sequence", "protein_length"])
        return (
            self.proteins_df[["seq_id", "sequence", "protein_length"]]
            .drop_duplicates(subset=["seq_id"])
            .sort_values("seq_id", kind="mergesort")
            .reset_index(drop=True)
        )


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file using 1 MiB streaming chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strip_id_version(value: Any) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if "." in text and text.upper().startswith("ENS"):
        head, tail = text.rsplit(".", 1)
        if tail.isdigit():
            return head
        if "_" in tail and tail.split("_", 1)[0].isdigit():
            suffix = tail.split("_", 1)[1]
            return f"{head}_{suffix}"
    return text


_SEQ_STRIP_WS_TRANS = str.maketrans("", "", "\n\r \t")
_ENSEMBL_PEP_TAG_RE = re.compile(
    r"(?:^|\s)(gene|transcript|gene_symbol|transcript_biotype):(\S+)"
)


def _assign_seq_ids(rows_df: pd.DataFrame) -> pd.DataFrame:
    """Assign deterministic integer ``seq_id`` values to identical protein sequences."""
    if rows_df.empty:
        return pd.DataFrame(columns=list(PROTEIN_CATALOG_COLUMNS))
    df = rows_df.copy()
    df["sequence"] = df["sequence"].astype(str).str.strip().str.upper().str.rstrip("*")
    df = df[df["sequence"].str.len() > 0].reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(columns=list(PROTEIN_CATALOG_COLUMNS))
    df["protein_length"] = df["sequence"].str.len().astype("int64")
    # Deterministic integer seq_id assignment ordered by first appearance after sorting
    # by (protein_id, transcript_id, orf_source) — adding sequence only as a tie-breaker
    # when needed so large Ensembl proteomes avoid sorting 245k full amino-acid strings.
    sort_cols = ["protein_id", "transcript_id", "orf_source"]
    if df.duplicated(subset=sort_cols).any():
        sort_cols.append("sequence")
    df = df.sort_values(
        sort_cols,
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)
    codes, _ = pd.factorize(df["sequence"], sort=False)
    df["seq_id"] = codes.astype("int64")
    for col in PROTEIN_CATALOG_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[list(PROTEIN_CATALOG_COLUMNS)].reset_index(drop=True)


def _filter_biotypes(
    df: pd.DataFrame,
    *,
    biotypes: Sequence[str] | None,
    exclude_noncoding: bool,
) -> pd.DataFrame:
    if df.empty or "biotype" not in df.columns:
        return df
    lowered = df["biotype"].fillna("").astype(str).str.strip().str.lower()
    if biotypes is not None:
        allowed = {str(b).strip().lower() for b in biotypes if str(b).strip()}
        if not allowed:
            raise ValueError("biotypes cannot be empty when specified.")
        mask = lowered.isin(allowed)
        return df.loc[mask].reset_index(drop=True)
    if exclude_noncoding:
        mask = (lowered == "") | (~lowered.isin(NONCODING_TRANSCRIPT_BIOTYPES))
        return df.loc[mask].reset_index(drop=True)
    return df


def _read_fasta_text(path: Path) -> str:
    """Read a plain or gzipped FASTA file into a single ASCII/UTF-8 string."""
    if path.suffix.lower() == ".gz":
        with gzip.open(path, "rb") as handle:
            return handle.read().decode("ascii", errors="replace")
    return path.read_bytes().decode("utf-8", errors="replace")


def _parse_simple_fasta_dict(paths: Sequence[Path]) -> dict[str, str]:
    """Parse one or more plain/gzipped FASTA files into ``{id: UPPER_SEQ}``."""
    out: dict[str, str] = {}
    for path in paths:
        raw_text = _read_fasta_text(path)
        for chunk in raw_text.split(">")[1:]:
            nl = chunk.find("\n")
            if nl < 0:
                continue
            hdr = chunk[:nl].strip()
            if not hdr:
                continue
            key = hdr.split(None, 1)[0]
            seq = chunk[nl + 1 :].translate(_SEQ_STRIP_WS_TRANS).upper()
            if key and seq:
                out[key] = seq
    return out


def _load_ensembl_proteins_from_fasta(
    genome: Any,
    conn: Any,
    db: Any,
) -> pd.DataFrame | None:
    """Fast-path Ensembl ``pep.all.fa.gz`` parser extracting full provenance without scanning CDS.

    Standard Ensembl protein FASTA headers carry ``gene:``, ``transcript:``,
    ``transcript_biotype:``, and (on modern releases) ``gene_symbol:``. Returns
    ``None`` immediately if any record lacks Ensembl ``transcript:`` / ``gene:``
    tags so custom or GENCODE FASTAs fall back cleanly to the SQLite ``CDS`` path.
    """
    protein_sequences = getattr(genome, "protein_sequences", None)
    raw_paths = getattr(protein_sequences, "fasta_paths", None)
    if not raw_paths or not isinstance(raw_paths, (list, tuple)):
        return None
    paths = [Path(p) for p in raw_paths]
    if not paths or not all(p.is_file() for p in paths):
        return None

    pids: list[str] = []
    tids: list[str] = []
    gids: list[str] = []
    gsyms: list[str] = []
    biotypes: list[str] = []
    seqs: list[str] = []
    any_symbol = False

    for path in paths:
        raw_text = _read_fasta_text(path)
        chunks = raw_text.split(">")
        if len(chunks) <= 1:
            return None
        for chunk in chunks[1:]:
            nl = chunk.find("\n")
            if nl < 0:
                continue
            hdr = chunk[:nl]
            desc_idx = hdr.find(" description:")
            meta_hdr = hdr[:desc_idx] if desc_idx >= 0 else hdr
            sp_idx = meta_hdr.find(" ")
            if sp_idx < 0:
                return None
            pid_raw = meta_hdr[:sp_idx].strip()
            pid = _strip_id_version(pid_raw) or pid_raw
            tid = ""
            gid = ""
            gsym = ""
            biotype = ""
            for key, val in _ENSEMBL_PEP_TAG_RE.findall(meta_hdr[sp_idx:]):
                if key == "transcript":
                    tid = val
                elif key == "gene":
                    gid = _strip_id_version(val) or val
                elif key == "gene_symbol":
                    gsym = val
                    any_symbol = True
                elif key == "transcript_biotype":
                    biotype = val
            if not tid or not gid:
                # Non-Ensembl FASTA header format -> fall back cleanly to SQLite CDS.
                return None
            seq = chunk[nl + 1 :].translate(_SEQ_STRIP_WS_TRANS)
            if not seq:
                continue
            if seq.endswith("*"):
                seq = seq.rstrip("*")
                if not seq:
                    continue
            if not seq.isupper():
                seq = seq.upper()
            pids.append(pid)
            tids.append(tid)
            gids.append(gid)
            gsyms.append(gsym)
            biotypes.append(biotype)
            seqs.append(seq)

    if not pids:
        return None

    # Older Ensembl releases (e.g. GRCh37 Ensembl 75) omit gene_symbol: from pep.all.fa.gz;
    # backfill from the small SQLite gene table (~60k rows, ~50 ms) when available.
    if not any_symbol and conn is not None and db is not None:
        column_exists = getattr(db, "column_exists", None)
        if callable(column_exists) and column_exists("gene", "gene_name"):
            try:
                gene_names = {
                    str(g_id): str(g_name)
                    for g_id, g_name in conn.execute(
                        "SELECT gene_id, gene_name FROM gene "
                        "WHERE gene_id IS NOT NULL AND gene_name IS NOT NULL AND gene_name != ''"
                    ).fetchall()
                }
                if gene_names:
                    gsyms = [gene_names.get(gid, "") for gid in gids]
            except Exception as exc:
                logger.debug("Gene symbol backfill from SQLite gene table failed: %s", exc)

    return pd.DataFrame({
        "protein_id": pids,
        "transcript_id": tids,
        "gene_id": gids,
        "gene_symbol": gsyms,
        "biotype": biotypes,
        "orf_source": "ensembl",
        "sequence": seqs,
    })


def _load_ensembl_transcript_sequences_bulk(
    genome: Any,
    proteins_df: pd.DataFrame,
) -> pd.DataFrame | None:
    """Bulk-load spliced transcript cDNA and exact UTR/CDS offsets via SQLite + cDNA FASTA (#1020).

    Replaces ~800k per-transcript PyEnsembl SQLite queries on full human Ensembl
    proteomes with three sequential table scans (``start_codon``, ``stop_codon``,
    ``exon``) plus one cDNA FASTA read while preserving exact parity with
    ``Transcript.complete``, ``start_codon_spliced_offsets``, and
    ``stop_codon_spliced_offsets``. Returns ``None`` if the genome lacks SQLite
    tables or transcript FASTAs so the caller can fall back to the PyEnsembl API.
    """
    db = getattr(genome, "db", None)
    conn = getattr(db, "connection", None)
    tx_sequences = getattr(genome, "transcript_sequences", None)
    if db is None or conn is None or tx_sequences is None or proteins_df.empty:
        return None

    # Map normalized stable transcript_id -> first observed metadata from proteins_df
    needed_meta: dict[str, tuple[str, str, str, str]] = {}
    for tid, gid, gsym, bt in zip(
        proteins_df["transcript_id"].tolist(),
        proteins_df["gene_id"].tolist(),
        proteins_df["gene_symbol"].tolist(),
        proteins_df["biotype"].tolist(),
        strict=True,
    ):
        stable = normalize_transcript_id(tid)
        if stable and stable not in needed_meta:
            needed_meta[stable] = (str(tid), str(gid or ""), str(gsym or ""), str(bt or ""))
    if not needed_meta:
        return None

    try:
        starts: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
        for tid, strand, s, e in conn.execute(
            "SELECT transcript_id, strand, start, end FROM start_codon"
        ):
            tid_s = str(tid)
            if tid_s in needed_meta:
                starts[tid_s].append((str(strand), int(s), int(e)))

        if not starts:
            return None

        stops: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
        for tid, strand, s, e in conn.execute(
            "SELECT transcript_id, strand, start, end FROM stop_codon"
        ):
            tid_s = str(tid)
            if tid_s in starts:
                stops[tid_s].append((str(strand), int(s), int(e)))

        # Require complete 3-bp start and stop codons before scanning exons
        candidate_tids: dict[str, str] = {}
        for tid_s, sp_list in stops.items():
            st_list = starts[tid_s]
            if sum(e - s + 1 for _, s, e in st_list) != 3:
                continue
            if sum(e - s + 1 for _, s, e in sp_list) != 3:
                continue
            candidate_tids[tid_s] = st_list[0][0]

        if not candidate_tids:
            return None

        exons: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for tid, s, e in conn.execute("SELECT transcript_id, start, end FROM exon"):
            tid_s = str(tid)
            if tid_s in candidate_tids:
                exons[tid_s].append((int(s), int(e)))
    except Exception as exc:
        logger.debug("Bulk SQLite transcript offset scan fell back to pyensembl API: %s", exc)
        return None

    # Compute exact spliced UTR/CDS geometry for every complete candidate transcript
    offsets_by_tid: dict[str, tuple[int, int, int]] = {}
    for tid_s, strand in candidate_tids.items():
        ex_list = exons.get(tid_s)
        if not ex_list:
            continue
        is_fwd = strand != "-"
        ex_list.sort(key=itemgetter(0), reverse=not is_fwd)

        cum = 0
        ex_spans: list[tuple[int, int, int]] = []
        for es, ee in ex_list:
            ex_spans.append((es, ee, cum))
            cum += ee - es + 1

        st_min = cum + 1
        st_max = -1
        valid = True
        for _, s, e in starts[tid_s]:
            for pos in range(s, e + 1):
                mapped = -1
                for es, ee, c in ex_spans:
                    if es <= pos <= ee:
                        mapped = c + (pos - es) if is_fwd else c + (ee - pos)
                        break
                if mapped < 0:
                    valid = False
                    break
                if mapped < st_min:
                    st_min = mapped
                if mapped > st_max:
                    st_max = mapped
            if not valid:
                break
        if not valid or (st_max - st_min) != 2:
            continue

        sp_min = cum + 1
        sp_max = -1
        for _, s, e in stops[tid_s]:
            for pos in range(s, e + 1):
                mapped = -1
                for es, ee, c in ex_spans:
                    if es <= pos <= ee:
                        mapped = c + (pos - es) if is_fwd else c + (ee - pos)
                        break
                if mapped < 0:
                    valid = False
                    break
                if mapped < sp_min:
                    sp_min = mapped
                if mapped > sp_max:
                    sp_max = mapped
            if not valid:
                break
        if not valid or (sp_max - sp_min) != 2:
            continue

        cds_end = sp_max + 1
        cds_size = cds_end - st_min
        if st_min < 0 or cds_size <= 0 or (cds_size % 3) != 0 or cds_end > cum:
            continue
        offsets_by_tid[tid_s] = (st_min, cds_size, cds_end)

    if not offsets_by_tid:
        return None

    # Load cDNA sequences once — prefer already-cached dictionary or cDNA-only FASTA
    # (skipping ~250k irrelevant ncRNA transcripts in Ensembl ncrna.fa.gz).
    cdna_dict: Mapping[str, str] | None = getattr(tx_sequences, "_fasta_dictionary", None)
    if not isinstance(cdna_dict, Mapping):
        raw_paths = getattr(tx_sequences, "fasta_paths", None)
        cdna_paths: list[Path] = []
        if isinstance(raw_paths, (list, tuple)):
            cdna_paths = [
                Path(p)
                for p in raw_paths
                if "cdna" in Path(p).name.lower() and Path(p).is_file()
            ]
        if cdna_paths:
            cdna_dict = _parse_simple_fasta_dict(cdna_paths)
        else:
            loaded = getattr(tx_sequences, "fasta_dictionary", None)
            cdna_dict = loaded if isinstance(loaded, Mapping) else None
    if not isinstance(cdna_dict, Mapping):
        return None

    unversioned_cdna: dict[str, str] = {}
    for raw_key, seq in cdna_dict.items():
        if not seq:
            continue
        key_s = str(raw_key)
        unversioned_cdna.setdefault(key_s, str(seq))
        stripped = _strip_id_version(key_s)
        if stripped:
            unversioned_cdna.setdefault(stripped, str(seq))

    tx_ids: list[str] = []
    tx_gids: list[str] = []
    tx_gsyms: list[str] = []
    tx_bts: list[str] = []
    tx_seqs: list[str] = []
    tx_u5: list[int] = []
    tx_cds: list[int] = []
    tx_u3: list[int] = []

    for stable_tid, (orig_tid, gid, gsym, bt) in needed_meta.items():
        geom = offsets_by_tid.get(stable_tid)
        if geom is None:
            continue
        utr5_size, cds_size, cds_end = geom
        cdna = cdna_dict.get(orig_tid) or cdna_dict.get(stable_tid) or unversioned_cdna.get(stable_tid)
        if not cdna:
            continue
        cdna_str = str(cdna)
        if not cdna_str.isupper():
            cdna_str = cdna_str.upper()
        if cds_end > len(cdna_str):
            continue
        tx_ids.append(orig_tid)
        tx_gids.append(gid)
        tx_gsyms.append(gsym)
        tx_bts.append(bt)
        tx_seqs.append(cdna_str)
        tx_u5.append(utr5_size)
        tx_cds.append(cds_size)
        tx_u3.append(len(cdna_str) - cds_end)

    if not tx_ids:
        return None
    return pd.DataFrame({
        "transcript_id": tx_ids,
        "gene_id": tx_gids,
        "gene_symbol": tx_gsyms,
        "biotype": tx_bts,
        "tx_sequence": tx_seqs,
        "utr5_size": tx_u5,
        "cds_size": tx_cds,
        "utr3_size": tx_u3,
    })


def _load_ensembl_protein_rows(
    genome: Any,
    *,
    include_transcript_sequences: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Load Ensembl protein-to-transcript-to-gene provenance and optional spliced transcripts.

    Uses a fast single-pass Ensembl ``pep.all.fa.gz`` header+sequence loader when
    standard Ensembl FASTA tags are present, falling back to bulk SQLite ``CDS``
    queries (supporting both ``transcript_biotype`` on modern Ensembl and legacy
    ``biotype``) and finally the per-protein PyEnsembl API. When
    ``include_transcript_sequences=True``, computes exact spliced UTR/CDS offsets
    via three bulk SQLite table scans instead of per-transcript queries (#1020).
    """
    db = getattr(genome, "db", None)
    conn = getattr(db, "connection", None)

    proteins_df = _load_ensembl_proteins_from_fasta(genome, conn, db)

    if proteins_df is None:
        protein_sequences = getattr(genome, "protein_sequences", None)
        fasta_dict = (
            getattr(protein_sequences, "fasta_dictionary", None)
            if protein_sequences is not None
            else None
        )
        pids: list[str] = []
        tids: list[str] = []
        gids: list[str] = []
        gsyms: list[str] = []
        bts: list[str] = []
        seqs: list[str] = []

        if db is not None and conn is not None and isinstance(fasta_dict, Mapping):
            try:
                # Index unversioned protein IDs -> FASTA sequences once in O(N).
                unversioned_fasta: dict[str, str] = {}
                for raw_key, seq in fasta_dict.items():
                    if not seq:
                        continue
                    unversioned_fasta.setdefault(str(raw_key), str(seq))
                    stripped = _strip_id_version(raw_key)
                    if stripped:
                        unversioned_fasta.setdefault(stripped, str(seq))

                column_exists = getattr(db, "column_exists", None)
                has_col = callable(column_exists)
                has_pver = bool(has_col and column_exists("CDS", "protein_version"))
                has_tver = bool(has_col and column_exists("CDS", "transcript_version"))
                cds_bt_col = (
                    "transcript_biotype"
                    if (has_col and column_exists("CDS", "transcript_biotype"))
                    else ("biotype" if (has_col and column_exists("CDS", "biotype")) else None)
                )
                has_cds_gname = bool(has_col and column_exists("CDS", "gene_name"))

                biotype_by_tx: dict[str, str] = {}
                if cds_bt_col is None and has_col:
                    tx_bt_col = (
                        "transcript_biotype"
                        if column_exists("transcript", "transcript_biotype")
                        else ("biotype" if column_exists("transcript", "biotype") else None)
                    )
                    if tx_bt_col is not None:
                        for tx_id, bt in conn.execute(
                            f"SELECT DISTINCT transcript_id, {tx_bt_col} FROM transcript "
                            "WHERE transcript_id IS NOT NULL AND transcript_id != ''"
                        ).fetchall():
                            biotype_by_tx[str(tx_id)] = str(bt or "")

                gene_name_by_tx: dict[str, str] = {}
                if not has_cds_gname and has_col and column_exists("transcript", "gene_name"):
                    for tx_id, gname in conn.execute(
                        "SELECT DISTINCT transcript_id, gene_name FROM transcript "
                        "WHERE transcript_id IS NOT NULL AND transcript_id != ''"
                    ).fetchall():
                        gene_name_by_tx[str(tx_id)] = str(gname or "")

                select_cols = ["protein_id", "transcript_id", "gene_id"]
                if has_cds_gname:
                    select_cols.append("gene_name")
                if cds_bt_col is not None:
                    select_cols.append(cds_bt_col)
                if has_pver:
                    select_cols.append("protein_version")
                if has_tver:
                    select_cols.append("transcript_version")
                col_idx = {name: i for i, name in enumerate(select_cols)}
                idx_gname = col_idx.get("gene_name")
                idx_bt = col_idx.get(cds_bt_col) if cds_bt_col is not None else None
                idx_pver = col_idx.get("protein_version")
                idx_tver = col_idx.get("transcript_version")

                query = (
                    f"SELECT DISTINCT {', '.join(select_cols)} FROM CDS "
                    "WHERE protein_id IS NOT NULL AND protein_id != ''"
                )
                for row in conn.execute(query).fetchall():
                    pid = str(row[0])
                    tid_raw = str(row[1] or "").strip()
                    gid = str(row[2] or "").strip()
                    pver = str(row[idx_pver] or "").strip() if idx_pver is not None else ""
                    tver = str(row[idx_tver] or "").strip() if idx_tver is not None else ""
                    versioned_tid = f"{tid_raw}.{tver}" if (tid_raw and tver) else tid_raw
                    raw_gname = row[idx_gname] if idx_gname is not None else None
                    gsym = str(raw_gname or gene_name_by_tx.get(tid_raw, "") or "").strip()
                    biotype = (
                        str(row[idx_bt] or "")
                        if idx_bt is not None
                        else biotype_by_tx.get(tid_raw, "")
                    )

                    seq = fasta_dict.get(f"{pid}.{pver}") if pver else None
                    if seq is None:
                        seq = fasta_dict.get(pid) or unversioned_fasta.get(_strip_id_version(pid))
                    if not seq:
                        prot_seq_fn = getattr(genome, "protein_sequence", None)
                        seq = prot_seq_fn(pid) if callable(prot_seq_fn) else None
                    if not seq:
                        continue
                    pids.append(pid)
                    tids.append(versioned_tid or tid_raw)
                    gids.append(gid)
                    gsyms.append(gsym)
                    bts.append(biotype)
                    seqs.append(str(seq))
            except Exception as exc:
                logger.debug("Bulk SQLite CDS query fell back to pyensembl API: %s", exc)
                pids.clear()
                tids.clear()
                gids.clear()
                gsyms.clear()
                bts.clear()
                seqs.clear()

        if not pids:
            for pid in genome.protein_ids():
                seq = genome.protein_sequence(pid)
                if not seq:
                    continue
                tid = ""
                gid = ""
                gsym = ""
                biotype = ""
                try:
                    tx = genome.transcript_by_protein_id(pid)
                    tid = str(getattr(tx, "id", "") or "")
                    gid = str(getattr(tx, "gene_id", "") or "")
                    gsym = str(getattr(tx, "gene_name", "") or "")
                    biotype = str(getattr(tx, "biotype", "") or "")
                except (KeyError, ValueError, TypeError, AttributeError, OSError) as exc:
                    logger.debug("Transcript metadata lookup fell back to gene_id_of_protein_id(%r): %s", pid, exc)
                    try:
                        gid = str(genome.gene_id_of_protein_id(pid) or "")
                    except (KeyError, ValueError, TypeError, AttributeError, OSError) as exc2:
                        logger.debug("gene_id_of_protein_id(%r) lookup missed: %s", pid, exc2)
                        gid = ""
                pids.append(str(pid))
                tids.append(tid)
                gids.append(gid)
                gsyms.append(gsym)
                bts.append(biotype)
                seqs.append(str(seq))

        proteins_df = (
            pd.DataFrame({
                "protein_id": pids,
                "transcript_id": tids,
                "gene_id": gids,
                "gene_symbol": gsyms,
                "biotype": bts,
                "orf_source": "ensembl",
                "sequence": seqs,
            })
            if pids
            else pd.DataFrame()
        )

    transcripts_df: pd.DataFrame | None = None
    if include_transcript_sequences and not proteins_df.empty:
        transcripts_df = _load_ensembl_transcript_sequences_bulk(genome, proteins_df)
        if transcripts_df is None:
            tx_rows: list[dict[str, Any]] = []
            seen_tids: set[str] = set()
            for tid in proteins_df["transcript_id"].tolist():
                stable_tid = normalize_transcript_id(tid)
                if not stable_tid or stable_tid in seen_tids:
                    continue
                seen_tids.add(stable_tid)
                try:
                    tx = genome.transcript_by_id(stable_tid)
                    cdna = getattr(tx, "sequence", None)
                    if not cdna or not getattr(tx, "complete", False):
                        continue
                    start_offsets = getattr(tx, "start_codon_spliced_offsets", None)
                    stop_offsets = getattr(tx, "stop_codon_spliced_offsets", None)
                    if not start_offsets or not stop_offsets:
                        continue
                    utr5_size = int(min(start_offsets))
                    cds_end = int(max(stop_offsets)) + 1
                    cds_size = cds_end - utr5_size
                    if utr5_size < 0 or cds_size <= 0 or cds_end > len(cdna):
                        continue
                    tx_rows.append({
                        "transcript_id": str(tid),
                        "gene_id": str(getattr(tx, "gene_id", "") or ""),
                        "gene_symbol": str(getattr(tx, "gene_name", "") or ""),
                        "biotype": str(getattr(tx, "biotype", "") or ""),
                        "tx_sequence": str(cdna).upper(),
                        "utr5_size": utr5_size,
                        "cds_size": cds_size,
                        "utr3_size": len(cdna) - cds_end,
                    })
                except (KeyError, ValueError, TypeError, AttributeError, IndexError) as exc:
                    logger.debug("Skipping incomplete transcript %r during UTR/CDS extraction: %s", tid, exc)
                    continue
            if tx_rows:
                transcripts_df = pd.DataFrame(tx_rows)

    return proteins_df, transcripts_df


def _load_orfdata_ncorfs(
    *,
    genome: Any,
    species: str,
    nc_orf_sources: str | Sequence[str],
    include_viral: bool,
    collections: Sequence[str] | None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load noncanonical ORFs or viral catalogs from ``orfdata`` when requested."""
    import orfdata

    meta: dict[str, Any] = {
        "orfdata_version": getattr(orfdata, "__version__", "unknown"),
        "nc_orf_sources": (
            nc_orf_sources if isinstance(nc_orf_sources, str) else list(nc_orf_sources)
        ),
        "include_viral": bool(include_viral),
        "collections": list(collections) if collections is not None else [],
    }
    rows: list[dict[str, Any]] = []

    if nc_orf_sources != "none":
        load_catalog = getattr(orfdata, "load_catalog", None)
        if load_catalog is None:
            raise NotImplementedError(
                f"Installed orfdata {meta['orfdata_version']} does not expose load_catalog()."
            )
        norm_sp = normalize_species_name(species)
        catalog_kwargs: dict[str, Any] = {"species": norm_sp}
        if isinstance(nc_orf_sources, str) and nc_orf_sources in ("ms", "all"):
            catalog_kwargs["preset"] = nc_orf_sources
        elif not isinstance(nc_orf_sources, str):
            catalog_kwargs["sources"] = list(nc_orf_sources)
        try:
            catalog = load_catalog(**catalog_kwargs)
        except TypeError:
            catalog = load_catalog(species=norm_sp)
        records = getattr(catalog, "orfs", None) or getattr(catalog, "records", None) or catalog
        for rec in records:
            seq = getattr(rec, "protein_sequence", None) or getattr(rec, "sequence", None)
            if not seq:
                continue
            orf_id = str(getattr(rec, "orf_id", None) or getattr(rec, "id", "") or "")
            tx_id = str(getattr(rec, "transcript_id", "") or "")
            gene_id = str(getattr(rec, "gene_id", "") or "")
            gene_name = str(getattr(rec, "gene_name", None) or getattr(rec, "gene_symbol", "") or "")
            src = str(getattr(rec, "source", None) or getattr(rec, "orf_type", "orfdata_ncorf") or "orfdata_ncorf")
            rows.append({
                "protein_id": orf_id or f"ncorf:{tx_id}",
                "transcript_id": tx_id,
                "gene_id": gene_id,
                "gene_symbol": gene_name,
                "biotype": str(getattr(rec, "biotype", "ncorf") or "ncorf"),
                "orf_source": f"orfdata:{src}",
                "sequence": str(seq),
            })

    if include_viral or collections:
        viral_loader = getattr(orfdata, "load_viral_proteome", None)
        if viral_loader is None:
            viral_mod = getattr(orfdata, "viral", None)
            viral_loader = getattr(viral_mod, "load_viral_proteome", None) if viral_mod is not None else None
        if viral_loader is not None:
            viral_obj = viral_loader(collections=list(collections) if collections else None)
            viral_items = viral_obj.items() if isinstance(viral_obj, Mapping) else viral_obj
            for item in viral_items:
                if isinstance(item, tuple) and len(item) == 2:
                    pid, seq = item
                    rows.append({
                        "protein_id": str(pid),
                        "transcript_id": "",
                        "gene_id": "",
                        "gene_symbol": str(pid),
                        "biotype": "viral_orf",
                        "orf_source": "orfdata:viral",
                        "sequence": str(seq),
                    })
                else:
                    seq = getattr(item, "protein_sequence", None) or getattr(item, "sequence", None)
                    if not seq:
                        continue
                    pid = str(getattr(item, "protein_id", None) or getattr(item, "id", "viral_orf"))
                    rows.append({
                        "protein_id": pid,
                        "transcript_id": str(getattr(item, "transcript_id", "") or ""),
                        "gene_id": str(getattr(item, "gene_id", "") or ""),
                        "gene_symbol": str(getattr(item, "gene_name", "") or pid),
                        "biotype": "viral_orf",
                        "orf_source": "orfdata:viral",
                        "sequence": str(seq),
                    })

    return pd.DataFrame(rows), meta


def _load_preextracted_peptides(
    source: str | Path | pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load pre-extracted somatic/custom ``(peptide, n_flank, c_flank, ...)`` rows."""
    digest_map: dict[str, str] = {}
    if isinstance(source, pd.DataFrame):
        df = source.copy().reset_index(drop=True)
    else:
        path = Path(source).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"input_peptides file not found: {path}")
        digest_map[str(path)] = sha256_file(path)
        suffix = path.suffix.lower()
        if suffix in (".parquet", ".pq"):
            df = pd.read_parquet(path)
        elif suffix == ".csv":
            df = pd.read_csv(path)
        else:
            df = pd.read_csv(path, sep="\t")
        df = df.reset_index(drop=True)

    if "peptide" not in df.columns:
        raise ValueError(
            f"input_peptides table missing required 'peptide' column; found {list(df.columns)}."
        )
    df["peptide"] = df["peptide"].astype(str).str.strip().str.upper()
    if (df["peptide"] == "").any():
        raise ValueError("input_peptides contains empty peptide strings.")
    for flank_col in ("n_flank", "c_flank"):
        if flank_col not in df.columns:
            df[flank_col] = ""
        else:
            df[flank_col] = df[flank_col].fillna("").astype(str).str.strip().str.upper()
    if "orf_source" not in df.columns:
        if "antigen_class" in df.columns:
            df["orf_source"] = df["antigen_class"].fillna("somatic").astype(str)
        else:
            df["orf_source"] = "input_peptides"
    return df, digest_map


def _load_extra_proteins_overlay(
    extra_proteins: str | Path | Mapping[str, str],
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Load additive custom proteoform/fusion sequences (FASTA path or mapping)."""
    digests: dict[str, str] = {}
    if isinstance(extra_proteins, Mapping):
        seq_map = {str(k): str(v) for k, v in extra_proteins.items()}
    else:
        path = Path(extra_proteins).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"extra_proteins file not found: {path}")
        digests[str(path)] = sha256_file(path)
        seq_map = read_fasta(str(path))
    rows = [
        {
            "protein_id": str(pid),
            "transcript_id": "",
            "gene_id": "",
            "gene_symbol": "",
            "biotype": "extra_protein",
            "orf_source": "extra_protein",
            "sequence": str(seq),
        }
        for pid, seq in seq_map.items()
        if str(seq).strip()
    ]
    return pd.DataFrame(rows), digests


def _load_extra_variants_overlay(
    extra_variants: str | Path | Any,
    *,
    genome: Any = None,
) -> tuple[tuple[Any, ...], dict[str, str]]:
    """Resolve additive somatic variants (VCF/MAF/VariantCollection/ProteinFragments) into fragments."""
    from ..io_isovar import fragments_from_variants
    from ..protein_fragment import ProteinFragment

    digests: dict[str, str] = {}
    if isinstance(extra_variants, (str, Path)):
        path = Path(extra_variants).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"extra_variants file not found: {path}")
        digests[str(path)] = sha256_file(path)
        import varcode

        lower_name = path.name.lower()
        if lower_name.endswith(".maf") or lower_name.endswith(".maf.gz"):
            variants_obj = varcode.load_maf(str(path))
        else:
            variants_obj = varcode.load_vcf(
                str(path), genome=genome, parse_structural_variants=True
            )
        frags = fragments_from_variants(
            variants_obj,
            alignment_file=None,
            padding_around_mutation=30,
            all_isoforms=True,
        )
        return tuple(frags), digests

    # Already a single ProteinFragment or iterable of ProteinFragments
    if isinstance(extra_variants, ProteinFragment):
        return (extra_variants,), digests
    if isinstance(extra_variants, Iterable) and not isinstance(extra_variants, (bytes, Mapping)):
        items = list(extra_variants)
        if not items:
            return (), digests
        if all(isinstance(x, ProteinFragment) for x in items):
            return tuple(items), digests
        # Otherwise treat as iterable of varcode.Variant / VariantCollection
        frags = fragments_from_variants(
            items,
            alignment_file=None,
            padding_around_mutation=30,
            all_isoforms=True,
        )
        return tuple(frags), digests

    # varcode.VariantCollection or compatible object
    frags = fragments_from_variants(
        extra_variants,
        alignment_file=None,
        padding_around_mutation=30,
        all_isoforms=True,
    )
    return tuple(frags), digests


def load_proteome_corpus(
    *,
    species: str = "human",
    ensembl_release: int | None = None,
    assembly: str | None = None,
    genome: Any = None,
    nc_orf_sources: str | Sequence[str] = "none",
    include_viral: bool = False,
    collections: Sequence[str] | None = None,
    biotypes: Sequence[str] | None = None,
    exclude_noncoding: bool = True,
    proteome_fasta: str | Path | None = None,
    transcriptome_gtf: str | Path | None = None,
    transcript_fasta: str | Path | None = None,
    sequences: Mapping[str, str] | None = None,
    transcript_metadata: pd.DataFrame | None = None,
    input_peptides: str | Path | pd.DataFrame | None = None,
    extra_variants: str | Path | Any | None = None,
    extra_proteins: str | Path | Mapping[str, str] | None = None,
    extra_peptides: str | Path | pd.DataFrame | None = None,
    include_transcript_sequences: bool = False,
    orf_source: str = "custom",
) -> ProteomeCorpus:
    """Resolve an exact, provenance-bearing proteome corpus for whole-proteome scoring.

    Supports four mutually exclusive input sources (plus optional ``orfdata``
    ncORF/viral augmentation on reference corpora):

    1. **Pre-extracted somatic/custom peptide table** (``input_peptides``):
       Parquet/TSV/CSV or DataFrame with ``peptide`` and optional ``n_flank``,
       ``c_flank``, ``transcript_id``, ``gene_id``, ``alt_tpm``, ``wt_peptide``,
       ``mutation_summary``, and ``antigen_class``.
    2. **In-memory protein sequences** (``sequences``): ``dict[str, str]`` with
       optional ``transcript_metadata`` DataFrame mapping ``protein_id`` to
       ``transcript_id``, ``gene_id``, ``gene_symbol``, ``biotype``, and
       ``orf_source``.
    3. **Custom FASTA proteome** (``proteome_fasta``): plain or gzipped protein
       FASTA with optional ``transcriptome_gtf`` / ``transcript_fasta`` and
       SHA-256 input digests.
    4. **Reference Ensembl proteome** (default, or explicit ``genome``):
       resolves ``pyensembl.Genome`` for any species and release via
       :func:`topiary.ensembl_genome` (never hard-coding GRCh38) and optionally
       appends ``orfdata`` ncORF / viral catalogs.

    Parameters
    ----------
    species : str, default "human"
        Species name normalized via ``pyensembl.normalize_species_name``.
    ensembl_release : int, optional
        Ensembl release number (required for non-human reference proteomes).
    assembly : str, optional
        Genome assembly string (inferred from *genome* when available).
    genome : pyensembl.Genome, optional
        Explicit preloaded ``pyensembl.Genome`` instance.
    nc_orf_sources : {"none", "ms", "all"} or sequence of str, default "none"
        Optional ``orfdata`` noncanonical ORF sources to append.
    include_viral : bool, default False
        Whether to append ``orfdata`` viral ORFs.
    collections : sequence of str, optional
        Optional ``orfdata`` viral / custom collection names.
    biotypes : sequence of str, optional
        Explicit allowlist of transcript biotypes. When ``None`` and
        ``exclude_noncoding=True``, excludes :data:`NONCODING_TRANSCRIPT_BIOTYPES`.
    exclude_noncoding : bool, default True
        Exclude retained-intron, NMD, and non-coding biotypes by default.
    proteome_fasta : str or Path, optional
        Custom protein FASTA file path.
    transcriptome_gtf, transcript_fasta : str or Path, optional
        Optional companion transcriptome GTF / transcript FASTA paths recorded
        in provenance digests.
    sequences : mapping of str to str, optional
        In-memory mapping ``{protein_id: amino_acid_sequence}``.
    transcript_metadata : pandas.DataFrame, optional
        Optional protein/transcript metadata table joined onto *sequences* or
        *proteome_fasta* (and carrying optional spliced ``tx_sequence``,
        ``utr5_size``, ``cds_size`` columns for live translation scoring).
    input_peptides : str, Path, or pandas.DataFrame, optional
        Pre-extracted somatic/custom candidate peptide table.
    include_transcript_sequences : bool, default False
        When ``True`` on an Ensembl genome, extract spliced transcript
        ``tx_sequence``, ``utr5_size``, and ``cds_size`` for live ``orfdata``
        translation-efficiency scoring.
    orf_source : str, default "custom"
        Source label assigned to ``proteome_fasta`` or ``sequences`` inputs.

    Returns
    -------
    ProteomeCorpus
    """
    norm_species = normalize_species_name(species)
    input_sources = sum(
        x is not None for x in (input_peptides, sequences, proteome_fasta, genome)
    )
    if input_sources > 1:
        raise ValueError(
            "Specify at most one of input_peptides, sequences, proteome_fasta, or genome."
        )

    input_digests: dict[str, str] = {}
    for opt_path in (transcriptome_gtf, transcript_fasta):
        if opt_path is not None:
            p = Path(opt_path).expanduser()
            if not p.is_file():
                raise FileNotFoundError(f"Companion transcriptome file not found: {p}")
            input_digests[str(p)] = sha256_file(p)

    # Mode 1: pre-extracted somatic / custom peptide table (standalone mode)
    if input_peptides is not None:
        if any(x is not None for x in (extra_variants, extra_proteins, extra_peptides)):
            raise ValueError(
                "input_peptides runs in standalone pre-extracted mode; use "
                "extra_variants / extra_proteins / extra_peptides alongside a "
                "reference proteome instead of combining them with input_peptides."
            )
        pep_df, pep_digests = _load_preextracted_peptides(input_peptides)
        input_digests.update(pep_digests)
        transcripts_df = (
            transcript_metadata.copy().reset_index(drop=True)
            if transcript_metadata is not None
            else None
        )
        provenance: dict[str, Any] = {
            "corpus_mode": "input_peptides",
            "input_peptides": str(Path(input_peptides).expanduser())
            if isinstance(input_peptides, (str, Path))
            else None,
            "species": norm_species,
            "assembly": assembly,
            "ensembl_release": ensembl_release,
            "input_digests": input_digests,
            "input_peptide_rows": int(len(pep_df)),
            "unique_peptides": int(pep_df["peptide"].nunique()),
            "protein_count": 0,
            "unique_sequence_count": 0,
        }
        return ProteomeCorpus(
            proteins_df=pd.DataFrame(columns=list(PROTEIN_CATALOG_COLUMNS)),
            transcripts_df=transcripts_df,
            preextracted_peptides_df=pep_df,
            provenance=provenance,
        )

    transcripts_df = None
    orfdata_meta: dict[str, Any] = {}
    resolved_release = ensembl_release
    resolved_assembly = assembly
    resolved_genome = genome

    # Mode 2 or 3: custom FASTA or in-memory sequences
    if proteome_fasta is not None or sequences is not None:
        if proteome_fasta is not None:
            fasta_path = Path(proteome_fasta).expanduser()
            if not fasta_path.is_file():
                raise FileNotFoundError(f"proteome_fasta file not found: {fasta_path}")
            input_digests[str(fasta_path)] = sha256_file(fasta_path)
            seq_map = read_fasta(str(fasta_path))
            corpus_mode = "proteome_fasta"
        else:
            assert sequences is not None
            seq_map = {str(k): str(v) for k, v in sequences.items()}
            corpus_mode = "sequences"

        if transcript_metadata is not None and not transcript_metadata.empty:
            meta_df = transcript_metadata.copy().reset_index(drop=True)
            if "protein_id" not in meta_df.columns:
                raise ValueError(
                    "transcript_metadata must include a 'protein_id' column when paired with "
                    "sequences or proteome_fasta."
                )
            rows_list: list[dict[str, Any]] = []
            matched_pids: set[str] = set()
            for row in meta_df.to_dict(orient="records"):
                pid = str(row["protein_id"])
                seq = seq_map.get(pid) or seq_map.get(_strip_id_version(pid))
                if not seq:
                    continue
                matched_pids.add(pid)
                rows_list.append({
                    "protein_id": pid,
                    "transcript_id": str(row.get("transcript_id", "") or ""),
                    "gene_id": str(row.get("gene_id", "") or ""),
                    "gene_symbol": str(
                        row.get("gene_symbol", row.get("gene_name", "")) or ""
                    ),
                    "biotype": str(row.get("biotype", "") or ""),
                    "orf_source": str(row.get("orf_source", orf_source) or orf_source),
                    "sequence": str(seq),
                })
            for pid, seq in seq_map.items():
                if pid not in matched_pids:
                    rows_list.append({
                        "protein_id": pid,
                        "transcript_id": "",
                        "gene_id": "",
                        "gene_symbol": "",
                        "biotype": "",
                        "orf_source": orf_source,
                        "sequence": str(seq),
                    })
            raw_proteins_df = pd.DataFrame(rows_list)
            if {"transcript_id", "tx_sequence", "utr5_size", "cds_size"}.issubset(
                meta_df.columns
            ):
                transcripts_df = (
                    meta_df.drop_duplicates(subset=["transcript_id"])
                    .reset_index(drop=True)
                )
        else:
            raw_proteins_df = pd.DataFrame([
                {
                    "protein_id": pid,
                    "transcript_id": "",
                    "gene_id": "",
                    "gene_symbol": "",
                    "biotype": "",
                    "orf_source": orf_source,
                    "sequence": str(seq),
                }
                for pid, seq in seq_map.items()
            ])
    else:
        # Mode 4: Reference Ensembl proteome via pyensembl
        corpus_mode = "ensembl"
        resolved_genome = (
            genome if genome is not None else ensembl_genome(ensembl_release, species)
        )
        if resolved_release is None:
            resolved_release = getattr(resolved_genome, "release", None)
        if resolved_assembly is None:
            resolved_assembly = getattr(resolved_genome, "reference_name", None)
        raw_proteins_df, transcripts_df = _load_ensembl_protein_rows(
            resolved_genome,
            include_transcript_sequences=include_transcript_sequences,
        )

    # Optional orfdata ncORF / viral augmentation
    if nc_orf_sources != "none" or include_viral or collections:
        nc_df, orfdata_meta = _load_orfdata_ncorfs(
            genome=genome,
            species=norm_species,
            nc_orf_sources=nc_orf_sources,
            include_viral=include_viral,
            collections=collections,
        )
        if not nc_df.empty:
            raw_proteins_df = pd.concat([raw_proteins_df, nc_df], ignore_index=True)

    # Optional additive overlays (extra_proteins, extra_variants, extra_peptides)
    # composed cleanly ON TOP of the reference proteome (#962).
    n_extra_proteins = 0
    if extra_proteins is not None:
        ep_df, ep_digests = _load_extra_proteins_overlay(extra_proteins)
        input_digests.update(ep_digests)
        n_extra_proteins = int(len(ep_df))
        if not ep_df.empty:
            raw_proteins_df = pd.concat([raw_proteins_df, ep_df], ignore_index=True)

    extra_fragments: tuple[Any, ...] = ()
    if extra_variants is not None:
        extra_fragments, var_digests = _load_extra_variants_overlay(
            extra_variants,
            genome=resolved_genome,
        )
        input_digests.update(var_digests)

    extra_peptides_df: pd.DataFrame | None = None
    if extra_peptides is not None:
        extra_peptides_df, xp_digests = _load_preextracted_peptides(extra_peptides)
        input_digests.update(xp_digests)
        extra_peptides_df = extra_peptides_df.copy()
        if "context_source" not in extra_peptides_df.columns:
            extra_peptides_df["context_source"] = "somatic_variant"
        if "is_mutant" not in extra_peptides_df.columns:
            extra_peptides_df["is_mutant"] = True

    filtered_df = _filter_biotypes(
        raw_proteins_df,
        biotypes=biotypes,
        exclude_noncoding=exclude_noncoding,
    )
    proteins_df = _assign_seq_ids(filtered_df)
    n_unique_seqs = int(proteins_df["seq_id"].nunique()) if not proteins_df.empty else 0
    n_transcripts = (
        int(proteins_df["transcript_id"].replace("", pd.NA).dropna().nunique())
        if not proteins_df.empty
        else 0
    )

    provenance = {
        "corpus_mode": corpus_mode,
        "proteome_fasta": str(Path(proteome_fasta).expanduser()) if proteome_fasta is not None else None,
        "transcriptome_gtf": str(Path(transcriptome_gtf).expanduser()) if transcriptome_gtf is not None else None,
        "transcript_fasta": str(Path(transcript_fasta).expanduser()) if transcript_fasta is not None else None,
        "extra_variants": str(Path(extra_variants).expanduser()) if isinstance(extra_variants, (str, Path)) else None,
        "extra_proteins": str(Path(extra_proteins).expanduser()) if isinstance(extra_proteins, (str, Path)) else None,
        "extra_peptides": str(Path(extra_peptides).expanduser()) if isinstance(extra_peptides, (str, Path)) else None,
        "species": norm_species,
        "assembly": resolved_assembly,
        "ensembl_release": resolved_release,
        "exclude_noncoding": bool(exclude_noncoding),
        "biotypes": list(biotypes) if biotypes is not None else None,
        "input_digests": input_digests,
        "protein_count": int(len(proteins_df)),
        "unique_sequence_count": n_unique_seqs,
        "transcript_count": n_transcripts,
        "extra_protein_count": n_extra_proteins,
        "extra_variant_fragment_count": len(extra_fragments),
        "extra_peptide_rows": int(len(extra_peptides_df)) if extra_peptides_df is not None else 0,
        **orfdata_meta,
    }
    return ProteomeCorpus(
        proteins_df=proteins_df,
        transcripts_df=transcripts_df,
        preextracted_peptides_df=None,
        extra_peptides_df=extra_peptides_df,
        extra_fragments=extra_fragments,
        provenance=provenance,
    )


def _normalize_lengths(lengths: Sequence[int]) -> tuple[int, ...]:
    if not lengths:
        raise ValueError("lengths must contain at least one positive integer.")
    cleaned: list[int] = []
    for raw in lengths:
        if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
            raise ValueError(f"Peptide length must be an integer, got {raw!r}.")
        val = int(raw)
        if val < 1:
            raise ValueError(f"Peptide length must be >= 1, got {val}.")
        if val not in cleaned:
            cleaned.append(val)
    return tuple(sorted(cleaned))


def _is_canonical_aa_string(text: str) -> bool:
    return bool(text) and set(text).issubset(CANONICAL_AMINO_ACID_SET)


def _classify_context_source(orf_source: Any) -> str:
    text = str(orf_source or "").strip().lower()
    if text == "extra_protein":
        return "extra_protein"
    if text == "somatic_variant":
        return "somatic_variant"
    if text == "orfdata:viral" or "viral" in text:
        return "viral"
    if text.startswith("orfdata:") or text == "ncorf":
        return "ncorf"
    return "reference"


def _extract_overlay_fragment_contexts(
    extra_fragments: Sequence[Any],
    *,
    length_tuple: tuple[int, ...],
    flank_length: int,
    drop_nonstandard_aa: bool,
) -> tuple[pd.DataFrame, int]:
    """Extract mutation-overlapping ``(peptide, n_flank, c_flank)`` rows from somatic ProteinFragments."""
    rows: list[dict[str, Any]] = []
    n_nonstandard = 0
    for frag in extra_fragments:
        seq = str(
            getattr(frag, "sequence", None) or getattr(frag, "amino_acids", "") or ""
        ).strip().upper().rstrip("*")
        if not seq:
            continue
        seq_len = len(seq)
        intervals = list(getattr(frag, "target_intervals", ()) or ())
        frag_id = str(getattr(frag, "fragment_id", "") or "")
        tx_id = str(
            getattr(frag, "transcript_id", None)
            or getattr(frag, "source_transcript_id", "")
            or ""
        )
        gene_id = str(getattr(frag, "gene_id", "") or "")
        gene_sym = str(getattr(frag, "gene", "") or "")
        variant_label = str(getattr(frag, "variant", "") or "")

        for length in length_tuple:
            if seq_len < length:
                continue
            for start in range(seq_len - length + 1):
                end = start + length
                if intervals and not any(start < int(iv_end) and end > int(iv_start) for iv_start, iv_end in intervals):
                    continue
                pep = seq[start:end]
                if drop_nonstandard_aa and not set(pep).issubset(CANONICAL_AMINO_ACID_SET):
                    n_nonstandard += 1
                    continue
                nf = seq[max(0, start - flank_length) : start] if flank_length > 0 else ""
                cf = seq[end : min(seq_len, end + flank_length)] if flank_length > 0 else ""
                rows.append({
                    "peptide": pep,
                    "n_flank": nf,
                    "c_flank": cf,
                    "peptide_length": int(length),
                    "n_occurrences": 1,
                    "n_unique_sequences": 1,
                    "primary_seq_id": -1,
                    "primary_protein_id": frag_id,
                    "primary_gene_id": gene_id,
                    "primary_gene_symbol": gene_sym,
                    "primary_orf_source": "somatic_variant",
                    "transcript_id": tx_id,
                    "gene_id": gene_id,
                    "gene_symbol": gene_sym,
                    "mutation_summary": variant_label,
                    "context_source": "somatic_variant",
                    "is_mutant": True,
                    "always_include": True,
                })
    if not rows:
        return pd.DataFrame(), n_nonstandard
    df = pd.DataFrame(rows).drop_duplicates(
        subset=["peptide", "n_flank", "c_flank"], keep="first"
    ).reset_index(drop=True)
    return df, n_nonstandard


def _normalize_extra_peptides_overlay(
    extra_peptides_df: pd.DataFrame,
    *,
    flank_length: int,
    drop_nonstandard_aa: bool,
) -> tuple[pd.DataFrame, int]:
    raw = extra_peptides_df.copy().reset_index(drop=True)
    n_nonstandard = 0
    if drop_nonstandard_aa:
        valid_mask = raw["peptide"].map(_is_canonical_aa_string)
        n_nonstandard = int((~valid_mask).sum())
        raw = raw.loc[valid_mask].reset_index(drop=True)
    if raw.empty:
        return raw, n_nonstandard
    raw["peptide_length"] = raw["peptide"].str.len().astype("int64")
    if flank_length > 0:
        raw["n_flank"] = raw["n_flank"].str[-flank_length:]
        raw["c_flank"] = raw["c_flank"].str[:flank_length]
    else:
        raw["n_flank"] = ""
        raw["c_flank"] = ""
    if "context_source" not in raw.columns:
        raw["context_source"] = "somatic_variant"
    if "is_mutant" not in raw.columns:
        raw["is_mutant"] = True
    else:
        raw["is_mutant"] = raw["is_mutant"].fillna(True).astype(bool)
    raw["always_include"] = True
    if "n_occurrences" not in raw.columns:
        raw["n_occurrences"] = 1
    if "n_unique_sequences" not in raw.columns:
        raw["n_unique_sequences"] = 1
    if "primary_seq_id" not in raw.columns:
        raw["primary_seq_id"] = -1
    if "primary_protein_id" not in raw.columns:
        raw["primary_protein_id"] = raw["transcript_id"].fillna("").astype(str) if "transcript_id" in raw.columns else ""
    if "primary_gene_id" not in raw.columns:
        raw["primary_gene_id"] = raw["gene_id"].fillna("").astype(str) if "gene_id" in raw.columns else ""
    if "primary_gene_symbol" not in raw.columns:
        raw["primary_gene_symbol"] = raw["gene_symbol"].fillna("").astype(str) if "gene_symbol" in raw.columns else ""
    if "primary_orf_source" not in raw.columns:
        raw["primary_orf_source"] = raw["orf_source"].fillna("somatic_variant").astype(str)
    return raw.drop_duplicates(subset=["peptide", "n_flank", "c_flank"], keep="first").reset_index(drop=True), n_nonstandard


def _assign_context_ids(contexts_df: pd.DataFrame) -> pd.DataFrame:
    out = contexts_df.copy().reset_index(drop=True)
    out.insert(0, "context_id", np.arange(len(out), dtype="uint32"))
    return out


def _build_primary_meta_table(proteins_df: pd.DataFrame) -> pd.DataFrame:
    if proteins_df.empty:
        return pd.DataFrame(
            columns=[
                "primary_seq_id",
                "primary_protein_id",
                "primary_gene_id",
                "primary_gene_symbol",
                "primary_orf_source",
            ]
        )
    return (
        proteins_df.drop_duplicates(subset=["seq_id"], keep="first")[
            ["seq_id", "protein_id", "gene_id", "gene_symbol", "orf_source"]
        ]
        .rename(
            columns={
                "seq_id": "primary_seq_id",
                "protein_id": "primary_protein_id",
                "gene_id": "primary_gene_id",
                "gene_symbol": "primary_gene_symbol",
                "orf_source": "primary_orf_source",
            }
        )
        .reset_index(drop=True)
    )


def _collect_overlay_contexts(
    corpus: ProteomeCorpus,
    *,
    length_tuple: tuple[int, ...],
    flank_length: int,
    drop_nonstandard_aa: bool,
) -> tuple[pd.DataFrame, int]:
    """Extract and combine optional somatic fragment / extra peptide overlays."""
    overlay_frames: list[pd.DataFrame] = []
    n_nonstandard = 0
    if corpus.extra_fragments:
        frag_ctx, frag_ns = _extract_overlay_fragment_contexts(
            corpus.extra_fragments,
            length_tuple=length_tuple,
            flank_length=flank_length,
            drop_nonstandard_aa=drop_nonstandard_aa,
        )
        n_nonstandard += frag_ns
        if not frag_ctx.empty:
            overlay_frames.append(frag_ctx)
    if corpus.extra_peptides_df is not None and not corpus.extra_peptides_df.empty:
        xp_ctx, xp_ns = _normalize_extra_peptides_overlay(
            corpus.extra_peptides_df,
            flank_length=flank_length,
            drop_nonstandard_aa=drop_nonstandard_aa,
        )
        n_nonstandard += xp_ns
        if not xp_ctx.empty:
            overlay_frames.append(xp_ctx)
    if not overlay_frames:
        return pd.DataFrame(), n_nonstandard
    combined = (
        overlay_frames[0].reset_index(drop=True)
        if len(overlay_frames) == 1
        else pd.concat(overlay_frames, ignore_index=True)
        .drop_duplicates(subset=["peptide", "n_flank", "c_flank"], keep="first")
        .reset_index(drop=True)
    )
    if "primary_start_pos" not in combined.columns:
        combined["primary_start_pos"] = np.int32(-1)
    return combined, n_nonstandard


def _empty_contexts_frame(*, include_flanks: bool = True) -> pd.DataFrame:
    cols = ["context_id", "peptide"]
    if include_flanks:
        cols.extend(["n_flank", "c_flank"])
    cols.extend([
        "peptide_length",
        "n_occurrences",
        "n_unique_sequences",
        "primary_seq_id",
        "primary_start_pos",
        "primary_protein_id",
        "primary_gene_id",
        "primary_gene_symbol",
        "primary_orf_source",
        "context_source",
        "is_mutant",
        "matches_reference_proteome",
        "always_include",
    ])
    return pd.DataFrame(columns=cols)


def _attach_primary_metadata(
    ctx_batch: pd.DataFrame,
    primary_meta: pd.DataFrame,
    always_set: set[str],
) -> pd.DataFrame:
    out = ctx_batch.merge(primary_meta, on="primary_seq_id", how="left")
    out["context_source"] = out["primary_orf_source"].map(_classify_context_source)
    out["is_mutant"] = (out["context_source"] == "extra_protein").astype(bool)
    out["matches_reference_proteome"] = ~out["is_mutant"]
    if always_set:
        out["always_include"] = out["peptide"].isin(always_set) | out["is_mutant"]
    else:
        out["always_include"] = out["is_mutant"].copy()
    return out


def extract_peptide_contexts(
    corpus: ProteomeCorpus,
    *,
    lengths: Sequence[int] = (8, 9, 10, 11, 12),
    flank_length: int = 15,
    drop_nonstandard_aa: bool = True,
    always_include_peptides: Iterable[str] | None = None,
    include_occurrences: bool = True,
    include_flanks: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Extract lossless multi-context peptides using vectorized pure-NumPy + PyArrow scanning.

    For protein corpora, scans deduplicated ``seq_id -> sequence`` records one
    peptide length ``L`` (and residue bucket) at a time via
    :func:`iter_peptide_context_batches`, eliminating per-window Python string
    slicing and ``set(pep)`` allocations while preserving every distinct
    ``(peptide, n_flank, c_flank)`` context and recording ``primary_start_pos``
    so flanks of any radius can also be reconstructed on demand from
    ``proteins.parquet``.

    Parameters
    ----------
    corpus : ProteomeCorpus
        Resolved corpus from :func:`load_proteome_corpus`.
    lengths : sequence of int, default (8, 9, 10, 11, 12)
        Peptide lengths to extract.
    flank_length : int, default 15
        Maximum N- and C-terminal flanking residues retained per occurrence.
    drop_nonstandard_aa : bool, default True
        When ``True``, skip peptides containing non-standard amino acids
        (``U``, ``X``, ``B``, ``Z``, etc.) and report the exact audit count.
    always_include_peptides : iterable of str, optional
        Peptide sequences forced to survive downstream prefiltering.
    include_occurrences : bool, default True
        When ``False``, skip materializing the full ``occurrences_df`` table
        (returning an empty frame with ``OCCURRENCE_COLUMNS`` while still
        reporting the exact ``stats["n_occurrences"]`` count).
    include_flanks : bool, default True
        When ``False``, omit ``n_flank`` and ``c_flank`` string columns from
        reference context rows (keeping ``primary_seq_id`` and
        ``primary_start_pos`` for on-demand flank reconstruction).

    Returns
    -------
    occurrences_df : pandas.DataFrame
        Columns ``(peptide, seq_id, start_pos, n_flank, c_flank)`` (empty when
        ``include_occurrences=False``).
    contexts_df : pandas.DataFrame
        One row per distinct ``(peptide, n_flank, c_flank)`` context with
        length, occurrence/protein counts, primary provenance, and
        ``always_include`` flag.
    stats : dict
        Audit summary (counts of unique peptides, unique contexts, occurrences,
        and skipped non-standard peptides).
    """
    if isinstance(flank_length, bool) or not isinstance(flank_length, int) or flank_length < 0:
        raise ValueError(f"flank_length must be an int >= 0, got {flank_length!r}.")
    length_tuple = _normalize_lengths(lengths)
    always_set = (
        {str(p).strip().upper() for p in always_include_peptides if str(p).strip()}
        if always_include_peptides is not None
        else set()
    )

    # Pre-extracted somatic / custom peptide mode
    if corpus.preextracted_peptides_df is not None:
        raw = corpus.preextracted_peptides_df.copy().reset_index(drop=True)
        raw["peptide_length"] = raw["peptide"].str.len().astype("int64")
        n_before = len(raw)
        n_nonstandard = 0
        if drop_nonstandard_aa:
            valid_mask = raw["peptide"].map(_is_canonical_aa_string)
            n_nonstandard = int((~valid_mask).sum())
            raw = raw.loc[valid_mask].reset_index(drop=True)
        if flank_length > 0:
            raw["n_flank"] = raw["n_flank"].str[-flank_length:]
            raw["c_flank"] = raw["c_flank"].str[:flank_length]
        else:
            raw["n_flank"] = ""
            raw["c_flank"] = ""
        if "context_source" not in raw.columns:
            raw["context_source"] = raw["orf_source"].map(
                lambda x: "somatic_variant" if str(x or "").strip().lower() in ("", "input_peptides", "somatic", "snv", "indel", "fusion") else str(x)
            )
        if "is_mutant" not in raw.columns:
            raw["is_mutant"] = True
        else:
            raw["is_mutant"] = raw["is_mutant"].fillna(True).astype(bool)
        raw["always_include"] = raw["peptide"].isin(always_set) | raw["is_mutant"]
        if "n_occurrences" not in raw.columns:
            counts = (
                raw.groupby(["peptide", "n_flank", "c_flank"], sort=False)
                .size()
                .rename("n_occurrences")
            )
            contexts_df = (
                raw.drop_duplicates(subset=["peptide", "n_flank", "c_flank"], keep="first")
                .merge(counts.reset_index(), on=["peptide", "n_flank", "c_flank"], how="left")
                .reset_index(drop=True)
            )
        else:
            contexts_df = raw.drop_duplicates(
                subset=["peptide", "n_flank", "c_flank"], keep="first"
            ).reset_index(drop=True)
        if "primary_start_pos" not in contexts_df.columns:
            contexts_df["primary_start_pos"] = np.int32(-1)
        contexts_df = _assign_context_ids(contexts_df)
        occurrences_df = (
            pd.DataFrame({
                "peptide": raw["peptide"],
                "seq_id": np.full(len(raw), -1, dtype="int64"),
                "start_pos": np.full(len(raw), -1, dtype="int64"),
                "n_flank": raw["n_flank"],
                "c_flank": raw["c_flank"],
            })
            if include_occurrences
            else pd.DataFrame(columns=list(OCCURRENCE_COLUMNS))
        )
        stats = {
            "lengths": list(length_tuple),
            "flank_length": flank_length,
            "n_input_rows": n_before,
            "n_occurrences": int(len(raw)),
            "n_unique_contexts": int(len(contexts_df)),
            "n_unique_peptides": int(contexts_df["peptide"].nunique()) if not contexts_df.empty else 0,
            "n_mutant_contexts": int(contexts_df["is_mutant"].sum()) if not contexts_df.empty else 0,
            "n_nonstandard_skipped": n_nonstandard,
            "n_always_include_matched": int(contexts_df["always_include"].sum()) if not contexts_df.empty else 0,
        }
        return occurrences_df, contexts_df, stats

    # Protein-scanning mode: vectorized NumPy + PyArrow extraction
    unique_seqs = corpus.unique_sequences
    if unique_seqs.empty and not corpus.extra_fragments and corpus.extra_peptides_df is None:
        empty_occ = pd.DataFrame(columns=list(OCCURRENCE_COLUMNS))
        empty_ctx = _empty_contexts_frame(include_flanks=include_flanks)
        return empty_occ, empty_ctx, {
            "lengths": list(length_tuple),
            "flank_length": flank_length,
            "n_occurrences": 0,
            "n_unique_contexts": 0,
            "n_unique_peptides": 0,
            "n_mutant_contexts": 0,
            "n_nonstandard_skipped": 0,
            "n_always_include_matched": 0,
        }

    occ_chunks: list[pd.DataFrame] = []
    ctx_chunks: list[pd.DataFrame] = []
    n_nonstandard = 0
    total_occ = 0

    for occ_b, ctx_b, bstats in iter_peptide_context_batches(
        corpus,
        lengths=length_tuple,
        flank_length=flank_length,
        drop_nonstandard_aa=drop_nonstandard_aa,
        include_occurrences=include_occurrences,
        include_flanks=include_flanks,
        occurrences_mode="full",
    ):
        n_nonstandard += int(bstats["n_nonstandard_skipped"])
        total_occ += int(bstats["n_occurrences"])
        if occ_b is not None and not occ_b.empty:
            occ_chunks.append(occ_b)
        if not ctx_b.empty:
            ctx_chunks.append(ctx_b)

    primary_meta = _build_primary_meta_table(corpus.proteins_df)
    if not ctx_chunks:
        occurrences_df = pd.DataFrame(columns=list(OCCURRENCE_COLUMNS))
        contexts_df = _empty_contexts_frame(include_flanks=include_flanks).drop(columns=["context_id"])
    else:
        occurrences_df = (
            (occ_chunks[0] if len(occ_chunks) == 1 else pd.concat(occ_chunks, ignore_index=True))
            if occ_chunks
            else pd.DataFrame(columns=list(OCCURRENCE_COLUMNS))
        )
        raw_ctx = ctx_chunks[0] if len(ctx_chunks) == 1 else pd.concat(ctx_chunks, ignore_index=True)
        contexts_df = _attach_primary_metadata(raw_ctx, primary_meta, always_set)
        # Only build a reference-peptide lookup when extra_protein mutant rows exist.
        if contexts_df["is_mutant"].any():
            mut_peps = set(contexts_df.loc[contexts_df["is_mutant"], "peptide"].tolist())
            ref_hits = set(
                contexts_df.loc[
                    (~contexts_df["is_mutant"]) & contexts_df["peptide"].isin(mut_peps),
                    "peptide",
                ].tolist()
            )
            contexts_df["matches_reference_proteome"] = (
                (~contexts_df["is_mutant"]) | contexts_df["peptide"].isin(ref_hits)
            )

    # Compose additive overlays (extra_variants fragments + extra_peptides table)
    overlay_all, ov_ns = _collect_overlay_contexts(
        corpus,
        length_tuple=length_tuple,
        flank_length=flank_length,
        drop_nonstandard_aa=drop_nonstandard_aa,
    )
    n_nonstandard += ov_ns

    if not overlay_all.empty:
        if "context_source" not in contexts_df.columns:
            contexts_df["context_source"] = "reference"
        if "is_mutant" not in contexts_df.columns:
            contexts_df["is_mutant"] = False
        if "matches_reference_proteome" not in contexts_df.columns:
            contexts_df["matches_reference_proteome"] = True

        ov_peps = set(overlay_all["peptide"].tolist())
        if not contexts_df.empty:
            ref_mask = ~contexts_df["is_mutant"].fillna(False).astype(bool)
            ref_hit_peps = set(
                contexts_df.loc[ref_mask & contexts_df["peptide"].isin(ov_peps), "peptide"].tolist()
            )
        else:
            ref_hit_peps = set()

        overlay_all = overlay_all.copy()
        overlay_all["matches_reference_proteome"] = overlay_all["peptide"].isin(ref_hit_peps)
        overlay_all["always_include"] = True

        if not contexts_df.empty:
            # Restrict exact (peptide, n_flank, c_flank) dedup to reference rows whose peptide
            # appears in overlay_all (avoids building an O(N_proteome) key set).
            cand_ref_idx = contexts_df.index[contexts_df["peptide"].isin(ov_peps)]
            if len(cand_ref_idx) > 0:
                cand_ref = contexts_df.loc[cand_ref_idx]
                if "n_flank" not in cand_ref.columns or "c_flank" not in cand_ref.columns:
                    cand_ref = reconstruct_context_flanks(
                        cand_ref, corpus.proteins_df, flank_length=flank_length
                    )
                overlay_keys = set(
                    zip(
                        overlay_all["peptide"].tolist(),
                        overlay_all["n_flank"].tolist(),
                        overlay_all["c_flank"].tolist(),
                        strict=True,
                    )
                )
                existing_keys = set(
                    zip(
                        cand_ref["peptide"].tolist(),
                        cand_ref["n_flank"].tolist(),
                        cand_ref["c_flank"].tolist(),
                        strict=True,
                    )
                )
                hit_rows = [
                    idx
                    for idx, p, nf, cf in zip(
                        cand_ref_idx.tolist(),
                        cand_ref["peptide"].tolist(),
                        cand_ref["n_flank"].tolist(),
                        cand_ref["c_flank"].tolist(),
                        strict=True,
                    )
                    if (p, nf, cf) in overlay_keys
                ]
                if hit_rows:
                    contexts_df.loc[hit_rows, "always_include"] = True
                novel_mask = [
                    (p, nf, cf) not in existing_keys
                    for p, nf, cf in zip(
                        overlay_all["peptide"].tolist(),
                        overlay_all["n_flank"].tolist(),
                        overlay_all["c_flank"].tolist(),
                        strict=True,
                    )
                ]
                overlay_novel = overlay_all.loc[novel_mask].reset_index(drop=True)
            else:
                overlay_novel = overlay_all.reset_index(drop=True)
            if not overlay_novel.empty:
                if not include_flanks and "n_flank" not in contexts_df.columns:
                    # Mark reference rows as unstored nulls while preserving overlay flanks verbatim.
                    contexts_df["n_flank"] = pd.Series([pd.NA] * len(contexts_df), index=contexts_df.index, dtype="object")
                    contexts_df["c_flank"] = pd.Series([pd.NA] * len(contexts_df), index=contexts_df.index, dtype="object")
                contexts_df = pd.concat([contexts_df, overlay_novel], ignore_index=True)
        else:
            contexts_df = overlay_all.reset_index(drop=True)

        contexts_df["is_mutant"] = contexts_df["is_mutant"].fillna(False).astype(bool)
        contexts_df["always_include"] = contexts_df["always_include"].fillna(False).astype(bool)
        contexts_df["matches_reference_proteome"] = (
            contexts_df["matches_reference_proteome"].fillna(False).astype(bool)
        )
        total_occ += int(len(overlay_all))
        if include_occurrences:
            ov_occ = pd.DataFrame({
                "peptide": overlay_all["peptide"],
                "seq_id": np.full(len(overlay_all), -1, dtype="int64"),
                "start_pos": np.full(len(overlay_all), -1, dtype="int64"),
                "n_flank": overlay_all["n_flank"],
                "c_flank": overlay_all["c_flank"],
            })
            occurrences_df = (
                pd.concat([occurrences_df, ov_occ], ignore_index=True)
                if not occurrences_df.empty
                else ov_occ
            )

    if "context_source" not in contexts_df.columns:
        contexts_df["context_source"] = pd.Series(dtype="object")
    if "is_mutant" not in contexts_df.columns:
        contexts_df["is_mutant"] = pd.Series(dtype="bool")
    if "matches_reference_proteome" not in contexts_df.columns:
        contexts_df["matches_reference_proteome"] = pd.Series(dtype="bool")

    contexts_df = _assign_context_ids(contexts_df)
    source_counts = (
        contexts_df["context_source"].value_counts().to_dict()
        if not contexts_df.empty and "context_source" in contexts_df.columns
        else {}
    )

    stats = {
        "lengths": list(length_tuple),
        "flank_length": flank_length,
        "n_occurrences": int(total_occ),
        "n_unique_contexts": int(len(contexts_df)),
        "n_unique_peptides": int(contexts_df["peptide"].nunique()) if not contexts_df.empty else 0,
        "n_mutant_contexts": int(contexts_df["is_mutant"].sum()) if not contexts_df.empty else 0,
        "context_source_counts": {str(k): int(v) for k, v in source_counts.items()},
        "n_nonstandard_skipped": n_nonstandard,
        "n_always_include_matched": int(contexts_df["always_include"].sum()) if not contexts_df.empty else 0,
    }
    return occurrences_df, contexts_df, stats


def stream_peptide_contexts_to_parquet(
    corpus: ProteomeCorpus,
    output_dir: str | Path,
    *,
    lengths: Sequence[int] = (8, 9, 10, 11, 12),
    flank_length: int = 15,
    drop_nonstandard_aa: bool = True,
    always_include_peptides: Iterable[str] | None = None,
    occurrences_storage: Literal["full", "compact", "none"] = "compact",
    store_flanks: bool = True,
    batch_enrich_fn: Callable[[pd.DataFrame, pd.DataFrame | None], pd.DataFrame] | None = None,
    compression: str = "zstd",
) -> tuple[Path, Path | None, dict[str, Any]]:
    """Stream extracted contexts and optional occurrences directly to compressed Parquet files.

    Bounded-memory counterpart to :func:`extract_peptide_contexts`: processes
    one ``(length, first_aa)`` bucket at a time, optionally enriches each bucket
    in place via *batch_enrich_fn* (e.g. transcript TPM / protein synthesis rate
    rollup), and writes directly to ZSTD-compressed ``contexts.parquet`` (and
    optional ``peptide_occurrences.parquet``) via ``pyarrow.parquet.ParquetWriter``
    without ever holding all lengths' extracted occurrence strings in RAM.

    Parameters
    ----------
    corpus : ProteomeCorpus
        Resolved proteome corpus.
    output_dir : str or Path
        Target archive directory.
    lengths : sequence of int, default (8, 9, 10, 11, 12)
        Peptide lengths to extract.
    flank_length : int, default 15
        N- and C-terminal flanking radius defining distinct contexts.
    drop_nonstandard_aa : bool, default True
        Skip windows containing non-canonical amino acids.
    always_include_peptides : iterable of str, optional
        Peptides forced to survive downstream prefiltering.
    occurrences_storage : {"full", "compact", "none"}, default "compact"
        - ``"compact"``: writes coordinate-only ``(context_id, seq_id, start_pos)``
          (~2 B/row ZSTD; :meth:`ProteomeArchive.occurrences` transparently
          restores sequences on read).
        - ``"full"``: streams legacy ``(peptide, seq_id, start_pos, n_flank, c_flank)``
          row groups directly to disk.
        - ``"none"``: skips writing ``peptide_occurrences.parquet``.
    store_flanks : bool, default True
        When ``False``, omits ``n_flank`` and ``c_flank`` string columns from
        ``contexts.parquet`` on pure reference corpora (saving ~3x disk and
        RAM; flanks of any radius are reconstructed on demand from
        ``proteins.parquet``).
    batch_enrich_fn : callable, optional
        Optional ``fn(ctx_batch_df, occ_compact_df) -> enriched_ctx_batch_df``
        called per bucket before writing to ``contexts.parquet``.
    compression : str, default "zstd"
        Parquet compression codec.

    Returns
    -------
    tuple[Path, Path | None, dict[str, Any]]
        ``(contexts_path, occurrences_path, stats)``.
    """
    if occurrences_storage not in ("full", "compact", "none"):
        raise ValueError(
            f"occurrences_storage must be 'full', 'compact', or 'none'; got {occurrences_storage!r}."
        )
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    ctx_path = out_root / "contexts.parquet"
    occ_path: Path | None = None if occurrences_storage == "none" else (out_root / "peptide_occurrences.parquet")

    # Pre-extracted peptide tables are already small & deduplicated; use direct path.
    if corpus.preextracted_peptides_df is not None:
        occ_df, ctx_df, stats = extract_peptide_contexts(
            corpus,
            lengths=lengths,
            flank_length=flank_length,
            drop_nonstandard_aa=drop_nonstandard_aa,
            always_include_peptides=always_include_peptides,
            include_occurrences=(occurrences_storage != "none"),
            include_flanks=True,
        )
        if batch_enrich_fn is not None:
            ctx_df = batch_enrich_fn(ctx_df, None)
        _write_df_parquet_atomic(ctx_df, ctx_path, compression=compression)
        if occ_path is not None:
            if occurrences_storage == "compact":
                key_cols = ["peptide", "n_flank", "c_flank"]
                cid_map = ctx_df[["context_id", *key_cols]].drop_duplicates(subset=key_cols)
                comp_occ = occ_df.merge(cid_map, on=key_cols, how="left")
                comp_df = pd.DataFrame({
                    "context_id": comp_occ["context_id"].fillna(0).astype(np.uint32),
                    "seq_id": comp_occ["seq_id"].astype(np.int32),
                    "start_pos": comp_occ["start_pos"].astype(np.int32),
                })
                _write_df_parquet_atomic(comp_df, occ_path, compression=compression)
            else:
                _write_df_parquet_atomic(occ_df, occ_path, compression=compression)
        stats["occurrences_storage"] = occurrences_storage
        stats["store_flanks"] = True
        return ctx_path, occ_path, stats

    length_tuple = _normalize_lengths(lengths)
    always_set = (
        {str(p).strip().upper() for p in always_include_peptides if str(p).strip()}
        if always_include_peptides is not None
        else set()
    )
    primary_meta = _build_primary_meta_table(corpus.proteins_df)
    has_extra_proteins = (
        not primary_meta.empty
        and bool((primary_meta["primary_orf_source"].map(_classify_context_source) == "extra_protein").any())
    )
    overlay_all, ov_ns = _collect_overlay_contexts(
        corpus,
        length_tuple=length_tuple,
        flank_length=flank_length,
        drop_nonstandard_aa=drop_nonstandard_aa,
    )
    effective_store_flanks = bool(store_flanks)
    ov_peps = set(overlay_all["peptide"].tolist()) if not overlay_all.empty else set()
    ov_keys = (
        set(
            zip(
                overlay_all["peptide"].tolist(),
                overlay_all["n_flank"].tolist(),
                overlay_all["c_flank"].tolist(),
                strict=True,
            )
        )
        if not overlay_all.empty
        else set()
    )
    seen_ov_key_to_cid: dict[tuple[str, str, str], int] = {}
    ref_hit_ov_peps: set[str] = set()
    ov_arrow_field_types: dict[str, pa.DataType] = {}
    if not overlay_all.empty:
        ov_sample_schema = pa.Table.from_pandas(overlay_all.iloc[0:1], preserve_index=False).schema
        for field_spec in ov_sample_schema:
            ftype = field_spec.type
            if pa.types.is_null(ftype):
                ftype = pa.string()
            ov_arrow_field_types[field_spec.name] = ftype

    need_occ_for_enrich = batch_enrich_fn is not None
    need_occ_batches = need_occ_for_enrich or (occurrences_storage != "none")
    occ_iter_mode: Literal["full", "compact"] = (
        "full" if occurrences_storage == "full" else "compact"
    )

    tmp_suffix = f"{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp_ctx = ctx_path.with_name(f".{ctx_path.name}.{tmp_suffix}")
    tmp_occ = (
        occ_path.with_name(f".{occ_path.name}.{tmp_suffix}")
        if occ_path is not None
        else None
    )
    ctx_writer: pq.ParquetWriter | None = None
    occ_writer: pq.ParquetWriter | None = None
    ctx_schema: pa.Schema | None = None
    occ_schema: pa.Schema | None = None

    next_context_id = 0
    n_occurrences = 0
    n_unique_contexts = 0
    n_unique_peptides = 0
    n_mutant_contexts = 0
    n_always_include = 0
    n_nonstandard = ov_ns
    source_counts: dict[str, int] = {}

    try:
        for occ_b, ctx_b, bstats in iter_peptide_context_batches(
            corpus,
            lengths=length_tuple,
            flank_length=flank_length,
            drop_nonstandard_aa=drop_nonstandard_aa,
            include_occurrences=need_occ_batches,
            include_flanks=effective_store_flanks or (not overlay_all.empty),
            occurrences_mode=occ_iter_mode,
        ):
            n_nonstandard += int(bstats["n_nonstandard_skipped"])
            n_occurrences += int(bstats["n_occurrences"])
            if ctx_b.empty:
                continue

            enriched = _attach_primary_metadata(ctx_b, primary_meta, always_set)
            if has_extra_proteins and enriched["is_mutant"].any():
                mut_sub = set(enriched.loc[enriched["is_mutant"], "peptide"].tolist())
                ref_hits = set(
                    enriched.loc[
                        (~enriched["is_mutant"]) & enriched["peptide"].isin(mut_sub),
                        "peptide",
                    ].tolist()
                )
                enriched["matches_reference_proteome"] = (
                    (~enriched["is_mutant"]) | enriched["peptide"].isin(ref_hits)
                )

            n_batch_ctx = len(enriched)
            cids = np.arange(next_context_id, next_context_id + n_batch_ctx, dtype=np.uint32)

            if ov_peps:
                hit_mask = enriched["peptide"].isin(ov_peps)
                if hit_mask.any():
                    ref_sub = enriched.loc[hit_mask & (~enriched["is_mutant"]), "peptide"]
                    ref_hit_ov_peps.update(ref_sub.tolist())
                    cand_sub = enriched.loc[hit_mask]
                    for r_idx, p, nf, cf in zip(
                        cand_sub.index.tolist(),
                        cand_sub["peptide"].tolist(),
                        cand_sub["n_flank"].tolist(),
                        cand_sub["c_flank"].tolist(),
                        strict=True,
                    ):
                        key = (p, nf, cf)
                        if key in ov_keys:
                            seen_ov_key_to_cid[key] = int(cids[r_idx])
                            enriched.loc[r_idx, "always_include"] = True

            if not effective_store_flanks and "n_flank" in enriched.columns:
                if overlay_all.empty:
                    enriched = enriched.drop(columns=["n_flank", "c_flank"])
                else:
                    # Keep nullable flank columns for overlays while storing zero reference flank bytes.
                    enriched["n_flank"] = pd.Series([None] * n_batch_ctx, index=enriched.index, dtype="object")
                    enriched["c_flank"] = pd.Series([None] * n_batch_ctx, index=enriched.index, dtype="object")

            enriched.insert(0, "context_id", cids)

            if batch_enrich_fn is not None:
                # Pass compact (context_local_id, seq_id) or full occ_b for on-the-fly abundance rollup
                enriched = batch_enrich_fn(enriched, occ_b)

            # Align & write context batch (promoting nullable/overlay-only columns to typed Arrow fields)
            ctx_table = pa.Table.from_pandas(enriched, preserve_index=False)
            if ctx_writer is None:
                fields: list[pa.Field] = []
                for f_spec in ctx_table.schema:
                    ftype = f_spec.type
                    if pa.types.is_null(ftype):
                        ftype = ov_arrow_field_types.get(f_spec.name, pa.string())
                    fields.append(pa.field(f_spec.name, ftype))
                existing_names = {f_spec.name for f_spec in fields}
                for ov_col, ov_type in ov_arrow_field_types.items():
                    if ov_col not in existing_names:
                        fields.append(pa.field(ov_col, ov_type))
                        existing_names.add(ov_col)
                ctx_schema = pa.schema(fields)
                ctx_table = _align_table_to_schema(ctx_table, ctx_schema)
                ctx_writer = pq.ParquetWriter(tmp_ctx, ctx_schema, compression=compression)
            else:
                assert ctx_schema is not None
                ctx_table = _align_table_to_schema(ctx_table, ctx_schema)
            ctx_writer.write_table(ctx_table)

            # Align & write occurrence batch
            if occ_path is not None and occ_b is not None and not occ_b.empty:
                if occurrences_storage == "compact":
                    occ_out = pd.DataFrame({
                        "context_id": (
                            occ_b["context_local_id"].to_numpy(dtype=np.uint32)
                            + np.uint32(next_context_id)
                        ),
                        "seq_id": occ_b["seq_id"].to_numpy(dtype=np.int32),
                        "start_pos": occ_b["start_pos"].to_numpy(dtype=np.int32),
                    })
                else:
                    occ_out = occ_b
                occ_table = pa.Table.from_pandas(occ_out, preserve_index=False)
                if occ_writer is None:
                    occ_schema = occ_table.schema
                    assert tmp_occ is not None
                    occ_writer = pq.ParquetWriter(tmp_occ, occ_schema, compression=compression)
                else:
                    assert occ_schema is not None
                    occ_table = _align_table_to_schema(occ_table, occ_schema)
                occ_writer.write_table(occ_table)

            next_context_id += n_batch_ctx
            n_unique_contexts += n_batch_ctx
            # Every occurrence of a peptide sits inside one (length, first_aa) bucket,
            # so unique peptide counts are strictly additive across buckets.
            n_unique_peptides += int(enriched["peptide"].nunique())
            n_mutant_contexts += int(enriched["is_mutant"].sum())
            n_always_include += int(enriched["always_include"].sum())
            for src_k, src_v in enriched["context_source"].value_counts().items():
                source_counts[str(src_k)] = source_counts.get(str(src_k), 0) + int(src_v)

        # Append novel additive overlay rows as final row group
        if not overlay_all.empty:
            novel_mask = [
                (p, nf, cf) not in seen_ov_key_to_cid
                for p, nf, cf in zip(
                    overlay_all["peptide"].tolist(),
                    overlay_all["n_flank"].tolist(),
                    overlay_all["c_flank"].tolist(),
                    strict=True,
                )
            ]
            ov_novel = overlay_all.loc[novel_mask].copy().reset_index(drop=True)
            if not ov_novel.empty:
                ov_novel["matches_reference_proteome"] = ov_novel["peptide"].isin(ref_hit_ov_peps)
                ov_novel["always_include"] = True
                ov_novel["is_mutant"] = ov_novel["is_mutant"].fillna(True).astype(bool)
                ov_cids = np.arange(next_context_id, next_context_id + len(ov_novel), dtype=np.uint32)
                ov_novel.insert(0, "context_id", ov_cids)
                for p, nf, cf, cid in zip(
                    ov_novel["peptide"].tolist(),
                    ov_novel["n_flank"].tolist(),
                    ov_novel["c_flank"].tolist(),
                    ov_cids.tolist(),
                    strict=True,
                ):
                    seen_ov_key_to_cid[(p, nf, cf)] = int(cid)
                if batch_enrich_fn is not None:
                    ov_novel = batch_enrich_fn(ov_novel, None)
                ov_table = pa.Table.from_pandas(ov_novel, preserve_index=False)
                if ctx_writer is None:
                    ctx_schema = ov_table.schema
                    ctx_writer = pq.ParquetWriter(tmp_ctx, ctx_schema, compression=compression)
                else:
                    assert ctx_schema is not None
                    ov_table = _align_table_to_schema(ov_table, ctx_schema)
                ctx_writer.write_table(ov_table)
                next_context_id += len(ov_novel)
                n_unique_contexts += len(ov_novel)
                novel_only_peps = set(ov_novel["peptide"].tolist()) - ref_hit_ov_peps
                n_unique_peptides += len(novel_only_peps)
                n_mutant_contexts += int(ov_novel["is_mutant"].sum())
                n_always_include += int(ov_novel["always_include"].sum())
                for src_k, src_v in ov_novel["context_source"].value_counts().items():
                    source_counts[str(src_k)] = source_counts.get(str(src_k), 0) + int(src_v)

            n_occurrences += int(len(overlay_all))
            if occ_path is not None:
                if occurrences_storage == "compact":
                    ov_occ_cids = np.asarray(
                        [
                            seen_ov_key_to_cid[(p, nf, cf)]
                            for p, nf, cf in zip(
                                overlay_all["peptide"].tolist(),
                                overlay_all["n_flank"].tolist(),
                                overlay_all["c_flank"].tolist(),
                                strict=True,
                            )
                        ],
                        dtype=np.uint32,
                    )
                    ov_occ_df = pd.DataFrame({
                        "context_id": ov_occ_cids,
                        "seq_id": np.full(len(overlay_all), -1, dtype=np.int32),
                        "start_pos": np.full(len(overlay_all), -1, dtype=np.int32),
                    })
                else:
                    ov_occ_df = pd.DataFrame({
                        "peptide": overlay_all["peptide"],
                        "seq_id": np.full(len(overlay_all), -1, dtype=np.int64),
                        "start_pos": np.full(len(overlay_all), -1, dtype=np.int64),
                        "n_flank": overlay_all["n_flank"],
                        "c_flank": overlay_all["c_flank"],
                    })
                ov_occ_tbl = pa.Table.from_pandas(ov_occ_df, preserve_index=False)
                if occ_writer is None:
                    occ_schema = ov_occ_tbl.schema
                    assert tmp_occ is not None
                    occ_writer = pq.ParquetWriter(tmp_occ, occ_schema, compression=compression)
                else:
                    assert occ_schema is not None
                    ov_occ_tbl = _align_table_to_schema(ov_occ_tbl, occ_schema)
                occ_writer.write_table(ov_occ_tbl)

        # Ensure empty corpora still emit valid typed empty Parquet files
        if ctx_writer is None:
            empty_ctx = _empty_contexts_frame(include_flanks=effective_store_flanks)
            if batch_enrich_fn is not None:
                empty_ctx = batch_enrich_fn(empty_ctx, None)
            _write_df_parquet_atomic(empty_ctx, ctx_path, compression=compression)
        else:
            ctx_writer.close()
            ctx_writer = None
            os.replace(tmp_ctx, ctx_path)

        if occ_path is not None:
            if occ_writer is None:
                empty_occ = (
                    pd.DataFrame({
                        "context_id": pd.Series([], dtype="uint32"),
                        "seq_id": pd.Series([], dtype="int32"),
                        "start_pos": pd.Series([], dtype="int32"),
                    })
                    if occurrences_storage == "compact"
                    else pd.DataFrame(columns=list(OCCURRENCE_COLUMNS))
                )
                _write_df_parquet_atomic(empty_occ, occ_path, compression=compression)
            else:
                occ_writer.close()
                occ_writer = None
                assert tmp_occ is not None
                os.replace(tmp_occ, occ_path)
    finally:
        if ctx_writer is not None:
            ctx_writer.close()
        if occ_writer is not None:
            occ_writer.close()
        if tmp_ctx.exists():
            tmp_ctx.unlink(missing_ok=True)
        if tmp_occ is not None and tmp_occ.exists():
            tmp_occ.unlink(missing_ok=True)

    stats = {
        "lengths": list(length_tuple),
        "flank_length": flank_length,
        "n_occurrences": int(n_occurrences),
        "n_unique_contexts": int(n_unique_contexts),
        "n_unique_peptides": int(n_unique_peptides),
        "n_mutant_contexts": int(n_mutant_contexts),
        "context_source_counts": source_counts,
        "n_nonstandard_skipped": int(n_nonstandard),
        "n_always_include_matched": int(n_always_include),
        "occurrences_storage": occurrences_storage,
        "store_flanks": effective_store_flanks,
    }
    return ctx_path, occ_path, stats


def _write_df_parquet_atomic(df: pd.DataFrame, path: Path, *, compression: str = "zstd") -> None:
    tmp = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    )
    table = pa.Table.from_pandas(df, preserve_index=False)
    try:
        pq.write_table(table, tmp, compression=compression)
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _align_table_to_schema(table: pa.Table, schema: pa.Schema) -> pa.Table:
    """Align a PyArrow batch table to an established ParquetWriter *schema*."""
    arrays: list[pa.Array] = []
    n = table.num_rows
    existing = set(table.column_names)
    for field_spec in schema:
        if field_spec.name in existing:
            col = table[field_spec.name]
            if col.type != field_spec.type:
                if pa.types.is_null(col.type):
                    col = pa.nulls(n, type=field_spec.type)
                else:
                    col = pc.cast(col, field_spec.type)
            arrays.append(col)
        else:
            arrays.append(pa.nulls(n, type=field_spec.type))
    return pa.Table.from_arrays(arrays, schema=schema)


def sample_reference_peptides(
    contexts_df: pd.DataFrame,
    *,
    n_peptides: int = 10_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Deterministically sample background ``(peptide, n_flank, c_flank)`` rows for ``%Rank`` calibration.

    Sampling directly from the target proteome guarantees smooth, leak-free
    per-allele percentile-rank calibration across any allele (including
    unlisted human alleles and canine/murine/NHP alleles).
    """
    if isinstance(n_peptides, bool) or not isinstance(n_peptides, int) or n_peptides < 1:
        raise ValueError(f"n_peptides must be an int >= 1, got {n_peptides!r}.")
    cols = [c for c in ("peptide", "n_flank", "c_flank") if c in contexts_df.columns]
    if "peptide" not in cols:
        cols = ["peptide"]
    if contexts_df.empty:
        out = contexts_df[cols].copy()
        for fc in ("n_flank", "c_flank"):
            if fc not in out.columns:
                out[fc] = pd.Series([], dtype="str")
        return out[["peptide", "n_flank", "c_flank"]]
    dedup = (
        contexts_df[cols]
        .drop_duplicates(subset=["peptide"], keep="first")
        .sort_values(cols, kind="mergesort")
        .reset_index(drop=True)
    )
    for fc in ("n_flank", "c_flank"):
        if fc not in dedup.columns:
            dedup[fc] = ""
    dedup = dedup[["peptide", "n_flank", "c_flank"]]
    if len(dedup) <= n_peptides:
        return dedup
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(dedup), size=n_peptides, replace=False))
    return dedup.iloc[idx].reset_index(drop=True)
