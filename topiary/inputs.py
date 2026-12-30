"""
Parse peptide and protein sequence inputs from CSV and FASTA files.

Supports regions of interest, exclusion filtering, and two FASTA modes
(protein scanning vs. peptide list).

Example — CTA-like targets with vital-organ exclusion::

    from topiary import TopiaryPredictor, Affinity, Presentation
    from topiary.sources import tissue_expressed_sequences
    from topiary.inputs import exclude_by
    from mhctools import NetMHCpan

    # Targets: genes expressed in reproductive tissues
    target_seqs = tissue_expressed_sequences(["testis", "placenta", "ovary"])

    # Vital organ proteome (for exclusion)
    vital_seqs = tissue_expressed_sequences(["heart_muscle", "lung", "liver"])

    # Predict
    predictor = TopiaryPredictor(
        models=NetMHCpan, alleles=["A0201", "A0301"],
        filter_by=Affinity <= 500,
        sort_by=Presentation.score,
    )
    df = predictor.predict_from_named_sequences(target_seqs)

    # Substring exclusion: heart 8-mer inside CTA 9-mer → excluded
    df = exclude_by(df, vital_seqs, mode="substring")

    # Or exact match only:
    df = exclude_by(df, vital_seqs, mode="exact")
"""

import gzip
import logging
from collections.abc import Iterator
from os import PathLike, fspath

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# CSV readers
# ---------------------------------------------------------------------------


def read_peptide_csv(path):
    """Read a CSV of peptides to predict across all specified alleles.

    Required column: ``peptide``.
    Optional columns: ``name``.

    Returns
    -------
    dict : name -> peptide sequence
    """
    df = pd.read_csv(path)
    _require_columns(df, ["peptide"], path)
    if "name" not in df.columns:
        df["name"] = df["peptide"]
    return dict(zip(df["name"], df["peptide"]))


def read_sequence_csv(path):
    """Read a CSV of protein sequences to scan with sliding window.

    Required column: ``sequence``.
    Optional column: ``name``.

    Returns
    -------
    dict : name -> amino acid sequence
    """
    df = pd.read_csv(path)
    _require_columns(df, ["sequence"], path)
    if "name" not in df.columns:
        df["name"] = [f"seq_{i}" for i in range(len(df))]
    return dict(zip(df["name"], df["sequence"]))


# ---------------------------------------------------------------------------
# FASTA readers
# ---------------------------------------------------------------------------


def _read_fasta_mapping(path: str | PathLike[str], *, empty_label: str) -> dict[str, str]:
    sequences = dict(iter_fasta_records(path))
    if not sequences:
        logging.warning("No %s found in FASTA file: %s", empty_label, path)
    return sequences


def read_fasta(path: str | PathLike[str]) -> dict[str, str]:
    """Read a FASTA file of protein/amino acid sequences.

    Use this for full-length protein sequences that will be scanned
    with a sliding window by the predictor.

    Returns
    -------
    dict : name -> amino acid sequence
        Empty files return an empty mapping. For duplicate identifiers the
        last record wins; use :func:`iter_fasta_records` to retain every record.
        Parsing and malformed-input errors follow that shared record reader.
    """
    return _read_fasta_mapping(path, empty_label="sequences")


def read_peptide_fasta(path: str | PathLike[str]) -> dict[str, str]:
    """Read a FASTA file where each entry is a single peptide.

    Unlike :func:`read_fasta`, these are predicted as-is (no sliding
    window scanning). Each entry should be a short peptide sequence.

    Returns
    -------
    dict : name -> peptide sequence
        Empty files return an empty mapping. For duplicate identifiers the
        last record wins; use :func:`iter_fasta_records` to retain every record.
        Parsing and malformed-input errors follow that shared record reader.
    """
    return _read_fasta_mapping(path, empty_label="peptides")


def iter_fasta_records(path: str | PathLike[str]) -> Iterator[tuple[str, str]]:
    """Yield FASTA identifiers and sequences without collapsing repeated IDs.

    Parameters
    ----------
    path : str or path-like
        Text FASTA file. The first whitespace-delimited header token is the
        identifier. Blank lines and surrounding line whitespace are ignored;
        wrapped sequence lines are joined. Internal whitespace, case and
        residue symbols are preserved without biological normalization.

    Yields
    ------
    tuple of (str, str)
        Identifier and sequence in file order, including repeated identifiers
        and records with empty sequences. Empty files yield no records.
        This iterator retains records for provenance-aware consumers; mapping
        readers can explicitly choose their duplicate-ID policy.

    Raises
    ------
    ValueError
        While iterating, if sequence data precedes the first header or a
        header has no identifier. The file closes when iteration completes
        or the generator is closed.
    """
    current_name = None
    current_seq: list[str] = []
    opener = gzip.open if fspath(path).lower().endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_name is not None:
                    yield current_name, "".join(current_seq)
                header = line[1:].strip()
                if not header:
                    raise ValueError(
                        "Empty FASTA header in %s (line is just '>')" % path
                    )
                current_name = header.split()[0]
                current_seq = []
            else:
                if current_name is None:
                    raise ValueError(
                        "Sequence data before first header in %s" % path
                    )
                current_seq.append(line)
    if current_name is not None:
        yield current_name, "".join(current_seq)


# ---------------------------------------------------------------------------
# Region slicing
# ---------------------------------------------------------------------------


def slice_regions(sequences, regions):
    """Extract subsequences at specified half-open intervals.

    This generalizes both full-protein scanning (no regions = use full
    sequence) and targeted analysis (e.g. mutational hotspots, domains).

    Parameters
    ----------
    sequences : dict
        name -> amino acid sequence

    regions : dict
        name -> list of (start, end) half-open intervals.
        Names not in this dict are included in full.
        Names mapped to an empty list are excluded entirely.

    Returns
    -------
    dict : name -> subsequence (with region suffix for multi-region entries)

    Examples
    --------
    >>> seqs = {"spike": "M" * 1273, "orf1a": "A" * 4405}
    >>> # RBD only for spike, full orf1a
    >>> result = slice_regions(seqs, {"spike": [(319, 541)]})
    >>> "spike:319-541" in result
    True
    >>> "orf1a" in result
    True
    """
    result = {}
    for name, seq in sequences.items():
        if name not in regions:
            # No regions specified → include full sequence
            result[name] = seq
            continue

        intervals = regions[name]
        if not intervals:
            # Explicitly empty → exclude this sequence
            continue

        for start, end in intervals:
            result[f"{name}:{start}-{end}"] = seq[start:end]

    return result


# ---------------------------------------------------------------------------
# Exclusion filtering
# ---------------------------------------------------------------------------


_EXCLUDE_SCAN_CHUNK = 2_000_000


def _match_kmers_against_reference_numpy(
    candidates: set[str],
    reference_sequences,
) -> set[str]:
    """Find which strings in *candidates* occur as contiguous windows inside *reference_sequences*.

    Packs all reference sequences into one null-separated ``uint8`` buffer and
    streams fixed-width ``sliding_window_view`` chunks (~16 MB working RAM)
    against sorted query keys (``uint64`` for ``k == 8`` and as a prefix filter
    for ``k > 8``, exact ``V{k}`` byte keys otherwise). Because no candidate
    contains ``0x00``, windows crossing a protein boundary can never match.
    Falls back to Python set intersection for non-ASCII inputs or empty keys.
    """
    if not candidates:
        return set()

    raw_seqs = [s for s in reference_sequences.values() if isinstance(s, str) and s]
    if not raw_seqs:
        return set()

    by_len: dict[int, list[str]] = {}
    can_use_numpy = True
    for cand in candidates:
        if not isinstance(cand, str) or len(cand) < 1 or not cand.isascii() or "\x00" in cand:
            can_use_numpy = False
            break
        by_len.setdefault(len(cand), []).append(cand)

    if can_use_numpy and not all(s.isascii() for s in raw_seqs):
        can_use_numpy = False

    if not can_use_numpy:
        lengths = sorted({len(c) for c in candidates})
        return candidates.intersection(
            seq[i:i + k]
            for seq in raw_seqs
            for k in lengths
            for i in range(len(seq) - k + 1)
        )

    joined = "\x00".join(raw_seqs).encode("ascii")
    flat = np.frombuffer(joined, dtype=np.uint8)
    n_bytes = len(flat)
    u64_view = (
        np.lib.stride_tricks.sliding_window_view(flat, 8).view(np.uint64).ravel()
        if n_bytes >= 8
        else None
    )

    matches: set[str] = set()
    for k, cands_k in by_len.items():
        n_win = n_bytes - k + 1
        if n_win <= 0:
            continue
        q_bytes = np.frombuffer("".join(cands_k).encode("ascii"), dtype=np.uint8).reshape(
            len(cands_k), k
        )
        if k == 8:
            assert u64_view is not None
            q_u64 = q_bytes.view(np.uint64).ravel()
            order = np.argsort(q_u64)
            q_sorted = q_u64[order]
            hit_sorted_pos: set[int] = set()
            for start in range(0, n_win, _EXCLUDE_SCAN_CHUNK):
                chunk = u64_view[start : start + _EXCLUDE_SCAN_CHUNK]
                pos = np.searchsorted(q_sorted, chunk)
                in_bounds = pos < len(q_sorted)
                if not in_bounds.any():
                    continue
                ib_pos = pos[in_bounds]
                eq_mask = q_sorted[ib_pos] == chunk[in_bounds]
                if eq_mask.any():
                    hit_sorted_pos.update(np.unique(ib_pos[eq_mask]).tolist())
            for sp in hit_sorted_pos:
                matches.add(cands_k[int(order[sp])])
        elif k > 8:
            assert u64_view is not None
            q_keys = q_bytes.view(f"V{k}").ravel()
            order = np.argsort(q_keys)
            q_sorted = q_keys[order]
            q_prefix = np.unique(np.ascontiguousarray(q_bytes[:, :8]).view(np.uint64).ravel())
            full_view = np.lib.stride_tricks.sliding_window_view(flat, k)
            hit_sorted_pos = set()
            for start in range(0, n_win, _EXCLUDE_SCAN_CHUNK):
                end = min(n_win, start + _EXCLUDE_SCAN_CHUNK)
                chunk_p = u64_view[start:end]
                p_pos = np.searchsorted(q_prefix, chunk_p)
                in_b = p_pos < len(q_prefix)
                if not in_b.any():
                    continue
                ib_idx = np.flatnonzero(in_b)
                p_hit = ib_idx[q_prefix[p_pos[ib_idx]] == chunk_p[ib_idx]]
                if len(p_hit) == 0:
                    continue
                cand_starts = start + p_hit
                full_block = np.ascontiguousarray(full_view[cand_starts]).view(f"V{k}").ravel()
                f_pos = np.searchsorted(q_sorted, full_block)
                f_in = f_pos < len(q_sorted)
                if f_in.any():
                    f_ib = f_pos[f_in]
                    eq_mask = q_sorted[f_ib] == full_block[f_in]
                    if eq_mask.any():
                        hit_sorted_pos.update(np.unique(f_ib[eq_mask]).tolist())
            for sp in hit_sorted_pos:
                matches.add(cands_k[int(order[sp])])
        else:
            q_keys = q_bytes.view(f"V{k}").ravel()
            order = np.argsort(q_keys)
            q_sorted = q_keys[order]
            full_view = np.lib.stride_tricks.sliding_window_view(flat, k)
            hit_sorted_pos = set()
            for start in range(0, n_win, _EXCLUDE_SCAN_CHUNK):
                end = min(n_win, start + _EXCLUDE_SCAN_CHUNK)
                chunk_k = np.ascontiguousarray(full_view[start:end]).view(f"V{k}").ravel()
                pos = np.searchsorted(q_sorted, chunk_k)
                in_b = pos < len(q_sorted)
                if not in_b.any():
                    continue
                ib_pos = pos[in_b]
                eq_mask = q_sorted[ib_pos] == chunk_k[in_b]
                if eq_mask.any():
                    hit_sorted_pos.update(np.unique(ib_pos[eq_mask]).tolist())
            for sp in hit_sorted_pos:
                matches.add(cands_k[int(order[sp])])

    return matches


def exclude_by(df, reference_sequences, mode="substring", min_kmer=8):
    """Remove predicted peptides found in reference protein sequences.

    Parameters
    ----------
    df : pandas.DataFrame
        Predictions DataFrame (must have a ``peptide`` column).

    reference_sequences : dict
        name -> amino acid sequence.  Any source: vital-organ proteome,
        germline, non-CTA proteins, etc.  Combine multiple sources
        before calling::

            ref = {**vital_organ_seqs, **germline_seqs}

    mode : ``"substring"`` or ``"exact"``
        **substring** (default): exclude a predicted peptide if *any*
        ``min_kmer``-length window from the reference appears as a
        contiguous substring.  Example: an 8-mer from heart tissue
        inside a 9-mer CTA peptide → excluded.

        **exact**: exclude only when the full predicted peptide appears
        as a k-mer in the reference (at matching length).

    min_kmer : int
        Window length (default 8).  In substring
        mode, shorter k-mers catch more containment.  In exact mode,
        the reference is scanned at the predicted peptide lengths instead.

    Returns
    -------
    pandas.DataFrame
        Filtered copy with excluded peptides removed.
    """
    if df.empty or not reference_sequences:
        return df

    peptides = df["peptide"]
    if mode == "exact":
        candidates = set(peptides)
    elif mode == "substring":
        candidates = {
            p[i:i + min_kmer]
            for p in peptides.unique()
            for i in range(len(p) - min_kmer + 1)
        }
    else:
        raise ValueError(f"mode must be 'substring' or 'exact', got {mode!r}")

    # A tissue proteome can have millions of distinct windows. Scan reference
    # sequences in bounded pure-NumPy uint8/uint64 chunks respecting protein boundaries.
    matches = _match_kmers_against_reference_numpy(candidates, reference_sequences)
    if mode == "exact":
        mask = peptides.isin(matches)
    else:
        mask = peptides.apply(lambda p: _contains_any(p, matches, min_kmer))

    n_removed = mask.sum()
    if n_removed:
        logging.info("Excluded %d/%d predictions (%s mode)", n_removed, len(df), mode)
    return df[~mask].reset_index(drop=True)


def _contains_any(peptide, kmer_set, k):
    """Check if any k-length window of peptide is in kmer_set."""
    if len(peptide) < k:
        return False
    for i in range(len(peptide) - k + 1):
        if peptide[i:i + k] in kmer_set:
            return True
    return False




# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_columns(df, required, path):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            "Missing required column(s) %s in %s. Found: %s"
            % (missing, path, list(df.columns))
        )
