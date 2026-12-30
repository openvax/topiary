"""SelfProteome — reference protein corpus for cross-reactivity analysis.

Holds a species-tagged, ``include=``-filtered protein set indexed by
peptide length.  Answers per-query nearest-neighbor lookups: "given
this mutant peptide, what's the most similar peptide in healthy self?"

Include modes
-------------
- ``"all"``: no filter, whole Ensembl proteome (any pyensembl-supported
  species).
- ``"non_cta"`` (default for human, dog, and mouse): remove cancer-testis or
  tumor antigen genes using OncoRef (``cta_source="oncoref"`` is the default
  for human, dog, and mouse), with ``cta_group=`` (default ``"CTA"``) and
  ``cta_filters=`` forwarding directly to ``oncoref.antigens``. Other species
  require an explicit ``cta_source=`` set or callable.
- ``"protected_tissues"``: keep only genes expressed in named tissues
  (pirlygenes/HPA for human; user-supplied ``tissue_gene_ids=`` for
  any species).
- callable: user-supplied ``gene → bool`` filter.  Works for any species.

Distance metrics
----------------
- ``"blosum62"`` (default): BLOSUM62-weighted substitution distance.
  Conservative substitutions (I↔L) produce lower distances than
  non-conservative (I↔W). Canonical scores and encoding come from
  :mod:`topiary.amino_acids` — no runtime dependency on Biopython.
- ``"hamming"``: count mismatched positions (all mismatches equal).

Indels
------
``nearest(include_indels=True)`` (default) checks 1-deletion (L-1) and
1-insertion (L+1) neighbors via hash-set lookup.  An indel match at
edit_distance=1 beats a same-length substitution match at
edit_distance≥2.

``match_candidates()`` retains all candidates within a same-length Hamming
radius (or an explicit Levenshtein radius), their origins and supplied evidence.
``binding_evidence()`` summarizes ``self_mimic_*`` and
``self_strongest_nearby_*`` under an explicit model/version/endpoint/metric
selection. These are sequence and predicted-binding evidence, not proof of
healthy-tissue presentation, TCR recognition or absence of biological risk.

Algorithm
---------
Compact flat-array CSR buckets (5-bit ``uint64`` k-mer packing for lengths
1–12 and fixed-width byte windows for longer peptides) paired with
Parakeet-compiled kernels in :mod:`topiary.self_kernels` (``par.allpairs`` +
``par.fold`` for ``nearest()``, early-exit ``par.parfor`` for bounded Hamming
scans, and Myers' 64-bit bit-parallel edit distance for bounded Levenshtein
scans), with identical pure-NumPy fallbacks for tiny inputs or environments
without a native compiler.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from collections import defaultdict
from collections.abc import Mapping as MappingABC, Sequence as SequenceABC
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd

from .defaults import DEFAULT_CLASS1_EPITOPE_LENGTHS
from .inputs import iter_fasta_records

from .amino_acids import (
    AA21_AMINO_ACIDS,
    AMINO_ACID_INDEX,
    AMINO_ACIDS,
    UNKNOWN_AMINO_ACID_INDEX,
    _ASCII_ENCODING_LUT,
    blosum62_distance_matrix,
    encode_amino_acids,
)
from .self_kernels import (
    CODE_TO_ASCII,
    DEFAULT_NUMPY_WORK_BYTES,
    MAX_PACKED_KMER_LENGTH,
    decode_kmer_keys,
    encode_kmer_keys,
    extract_byte_windows,
    nearest_blosum62,
    nearest_hamming,
    pack_single_peptide,
    packed_1del_neighbors,
    packed_1ins_neighbors,
)


# Cap the pure-NumPy fallback's temporary comparison tensor and reduction.
# Parakeet scans fuse distance + reduction without materializing pair tensors.
_NEAREST_WORK_BYTES = DEFAULT_NUMPY_WORK_BYTES


# ---------------------------------------------------------------------------
# Scope resolution
# ---------------------------------------------------------------------------


# Species → per-scope defaults.  oncoref ships screened CTA catalogs for human,
# dog, and mouse; other species raise a clear error when asked to default rather
# than silently returning unfiltered data.
_SPECIES_DEFAULTS: Dict[str, Dict[str, str]] = {
    "human": {
        "cta_source": "oncoref",
    },
    "dog": {
        "cta_source": "oncoref",
    },
    "mouse": {
        "cta_source": "oncoref",
    },
}

_ONCOREF_ROLE_ORDER: Dict[str, int] = {
    "allow": 0,
    "review": 1,
    "exclude": 2,
}

_ONCOREF_BUNDLE_SCOPES: Dict[str, frozenset[str]] = {
    "all": frozenset({"exclude", "review", "allow"}),
    "exclude_and_review": frozenset({"exclude", "review"}),
    "exclude": frozenset({"exclude"}),
}

_ONCOREF_TAXON_SPECIES: Dict[int, str] = {
    9606: "human",
    10090: "mouse",
    9615: "dog",
}


def _resolve_cta_gene_ids(
    species: str,
    cta_source,
    cta_group: str = "CTA",
    cta_filters: Optional[Mapping[str, Any]] = None,
) -> Union[Set[str], Callable]:
    """Produce either a set of CTA/antigen gene IDs or a callable filter.

    Packaged catalogs are resolved by :func:`topiary.cta_gene_ids`, the single
    implementation of OncoRef antigen membership shared by :mod:`topiary.sources`
    and :class:`SelfProteome`. When ``cta_source`` is ``None`` the species
    default is consulted; unregistered species raise.
    """
    from topiary.sources import (
        canonical_cta_species,
        cta_gene_ids,
        normalize_cta_filters,
        validate_cta_group,
    )

    cleaned_group = validate_cta_group(cta_group)
    active_filters = normalize_cta_filters(cta_filters)

    if cta_source is None:
        canonical = canonical_cta_species(species) or species
        defaults = _SPECIES_DEFAULTS.get(canonical, {})
        cta_source = defaults.get("cta_source")
        if cta_source is None:
            raise ValueError(
                f"include='non_cta' needs a CTA source for "
                f"species={species!r}; no default registered.  Pass "
                f"cta_source=<set or callable> explicitly, or use "
                f"include='all'."
            )

    if callable(cta_source):
        if cleaned_group != "CTA" or active_filters:
            raise ValueError(
                "cta_group and cta_filters only apply when cta_source='oncoref' "
                "(or default), not with a custom callable cta_source."
            )
        return cta_source
    if isinstance(cta_source, (set, frozenset)):
        if cleaned_group != "CTA" or active_filters:
            raise ValueError(
                "cta_group and cta_filters only apply when cta_source='oncoref' "
                "(or default), not with a custom gene-ID set cta_source."
            )
        return set(cta_source)
    if cta_source != "oncoref":
        raise ValueError(
            f"Unsupported cta_source: {cta_source!r}. Use 'oncoref', a set of "
            f"gene IDs, or a callable."
        )
    return cta_gene_ids(cleaned_group, species=species, **active_filters)


# ---------------------------------------------------------------------------
# Compact per-length index storage (zero upfront string / provenance dicts)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _RecordTable:
    genes: Tuple[Any, ...]
    transcripts: Tuple[Any, ...]
    base_offsets: np.ndarray  # int64[n_records]


@dataclass(slots=True)
class _LengthBucket:
    """Compact flat-array storage for all distinct peptides of one length ``L``."""

    length: int
    array: np.ndarray  # int8[M, L] in first-appearance insertion order
    records: Optional[_RecordTable]
    sorted_keys: Optional[np.ndarray]  # uint64[M] (L<=12 known) or V{L}[M] (ASCII)
    sorted_to_ins: Optional[np.ndarray]  # int64[M]
    ins_to_sorted: Optional[np.ndarray]  # int64[M]
    group_starts: Optional[np.ndarray]  # int64[M] in sorted-key order
    group_ends: Optional[np.ndarray]  # int64[M] in sorted-key order
    prov_rec: Optional[np.ndarray]  # int32[total_occ]
    prov_pos: Optional[np.ndarray]  # int32[total_occ]
    unique_bytes: Optional[np.ndarray]  # uint8[M, L] only if non-known ASCII chars exist
    n_unsupported: int
    is_u64: bool
    peptides: Optional["_PeptideSequence"] = None
    fallback_peptides: Optional[List[str]] = None
    fallback_index: Optional[Dict[str, int]] = None
    fallback_provenance: Optional[Dict[str, List[Tuple[Any, Any, int]]]] = None

    def __len__(self) -> int:
        return int(len(self.array))

    def decode(self, idx: int) -> str:
        if self.fallback_peptides is not None:
            return self.fallback_peptides[idx]
        if self.unique_bytes is not None:
            return self.unique_bytes[idx].tobytes().decode("ascii")
        return CODE_TO_ASCII[self.array[idx]].tobytes().decode("ascii")

    def lookup_sorted_rank(self, peptide: str) -> Optional[int]:
        if len(peptide) != self.length or len(self.array) == 0:
            return None
        if self.is_u64:
            assert self.sorted_keys is not None
            key = pack_single_peptide(peptide)
            if key is None:
                return None
            pos = int(np.searchsorted(self.sorted_keys, np.uint64(key)))
            if pos < len(self.sorted_keys) and int(self.sorted_keys[pos]) == key:
                return pos
            return None
        if self.sorted_keys is not None:
            if not peptide.isascii():
                return None
            q_void = np.frombuffer(peptide.encode("ascii"), dtype=self.sorted_keys.dtype)[0]
            pos = int(np.searchsorted(self.sorted_keys, q_void))
            if pos < len(self.sorted_keys) and self.sorted_keys[pos] == q_void:
                return pos
            return None
        if self.fallback_index is not None:
            return self.fallback_index.get(peptide)
        return None

    def lookup_index(self, peptide: str) -> Optional[int]:
        rank = self.lookup_sorted_rank(peptide)
        if rank is None:
            return None
        if self.sorted_to_ins is None:
            return rank
        return int(self.sorted_to_ins[rank])

    def lookup_u64_indices(self, keys_u64: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized binary search of ``uint64`` candidate keys against ``sorted_keys``.

        Returns ``(query_positions, ref_insertion_indices)`` for every hit,
        preserving the input order of *keys_u64*.
        """
        assert self.is_u64 and self.sorted_keys is not None and self.sorted_to_ins is not None
        if len(keys_u64) == 0 or len(self.sorted_keys) == 0:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty
        pos = np.searchsorted(self.sorted_keys, keys_u64)
        in_bounds = pos < len(self.sorted_keys)
        safe_pos = np.where(in_bounds, pos, 0)
        matched = in_bounds & (self.sorted_keys[safe_pos] == keys_u64)
        hit_q = np.flatnonzero(matched).astype(np.int64, copy=False)
        if len(hit_q) == 0:
            return hit_q, np.empty(0, dtype=np.int64)
        hit_ref = self.sorted_to_ins[pos[hit_q]]
        return hit_q, hit_ref

    def provenance_for_rank(self, rank: int) -> List[Tuple[Any, Any, int]]:
        if self.fallback_provenance is not None and self.fallback_peptides is not None:
            return list(self.fallback_provenance.get(self.fallback_peptides[rank], ()))
        assert (
            self.records is not None
            and self.group_starts is not None
            and self.group_ends is not None
            and self.prov_rec is not None
            and self.prov_pos is not None
        )
        lo = int(self.group_starts[rank])
        hi = int(self.group_ends[rank])
        recs = self.prov_rec[lo:hi]
        poss = self.prov_pos[lo:hi]
        genes = self.records.genes
        txs = self.records.transcripts
        bases = self.records.base_offsets
        return [
            (genes[int(r)], txs[int(r)], int(bases[int(r)]) + int(p))
            for r, p in zip(recs, poss)
        ]

    def first_provenance_for_index(self, idx: int) -> Tuple[Any, Any, Any]:
        if self.fallback_provenance is not None and self.fallback_peptides is not None:
            prov = self.fallback_provenance.get(self.fallback_peptides[idx])
            return prov[0] if prov else (None, None, None)
        assert (
            self.records is not None
            and self.ins_to_sorted is not None
            and self.group_starts is not None
            and self.prov_rec is not None
            and self.prov_pos is not None
        )
        rank = int(self.ins_to_sorted[idx])
        pos0 = int(self.group_starts[rank])
        r = int(self.prov_rec[pos0])
        p = int(self.prov_pos[pos0])
        return (
            self.records.genes[r],
            self.records.transcripts[r],
            int(self.records.base_offsets[r]) + p,
        )


class _PeptideSequence(SequenceABC[str]):
    """Read-only lazy sequence view decoding peptides from a :class:`_LengthBucket`."""

    __slots__ = ("_bucket",)

    def __init__(self, bucket: _LengthBucket):
        self._bucket = bucket

    def __len__(self) -> int:
        return len(self._bucket)

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self._bucket))
            return [self._bucket.decode(i) for i in range(start, stop, step)]
        n = len(self._bucket)
        i = int(index)
        if i < 0:
            i += n
        if i < 0 or i >= n:
            raise IndexError(index)
        return self._bucket.decode(i)

    def __contains__(self, item: object) -> bool:
        if not isinstance(item, str):
            return False
        return self._bucket.lookup_sorted_rank(item) is not None


class _ProvenanceView(MappingABC[str, List[Tuple[Any, Any, int]]]):
    """Read-only lazy mapping view resolving peptide provenance from CSR buckets."""

    __slots__ = ("_buckets",)

    def __init__(self, buckets: Dict[int, _LengthBucket]):
        self._buckets = buckets

    def __contains__(self, peptide: object) -> bool:
        if not isinstance(peptide, str):
            return False
        bucket = self._buckets.get(len(peptide))
        return bucket is not None and bucket.lookup_sorted_rank(peptide) is not None

    def __getitem__(self, peptide: str) -> List[Tuple[Any, Any, int]]:
        if not isinstance(peptide, str):
            raise KeyError(peptide)
        bucket = self._buckets.get(len(peptide))
        if bucket is None:
            raise KeyError(peptide)
        rank = bucket.lookup_sorted_rank(peptide)
        if rank is None:
            raise KeyError(peptide)
        return bucket.provenance_for_rank(rank)

    def get(self, key: object, default=None):
        if not isinstance(key, str):
            return default
        bucket = self._buckets.get(len(key))
        if bucket is None:
            return default
        rank = bucket.lookup_sorted_rank(key)
        if rank is None:
            return default
        return bucket.provenance_for_rank(rank)

    def __iter__(self):
        for bucket in self._buckets.values():
            for idx in range(len(bucket)):
                yield bucket.decode(idx)

    def __len__(self) -> int:
        return sum(len(bucket) for bucket in self._buckets.values())


# ---------------------------------------------------------------------------
# SelfProteome
# ---------------------------------------------------------------------------


class SelfProteome:
    """Reference proteome for cross-reactivity / nearest-self lookups.

    Constructed via :meth:`from_fasta`, :meth:`from_ensembl`,
    :meth:`from_oncoref_bundle`, or :meth:`from_peptides` (test helper).
    Holds compact per-length encoded arrays + CSR provenance tables, and
    answers :meth:`nearest`, :meth:`match_candidates`, and
    :meth:`binding_evidence` queries.
    """

    def __init__(
        self,
        *,
        source: str,
        species: str,
        release: Optional[str],
        include_label: str,
        content_digest: str,
        buckets: Optional[Dict[int, _LengthBucket]] = None,
        reference_arrays: Optional[Dict[int, np.ndarray]] = None,
        reference_peptides: Optional[Dict[int, Sequence[str]]] = None,
        provenance: Optional[Mapping[str, List[Tuple[Any, Any, int]]]] = None,
        origin_roles: Optional[Dict[Tuple[str, str], Tuple[str, str]]] = None,
        bundle_metadata: Optional[Dict[str, Any]] = None,
    ):
        self.source = source
        self.species = species
        self.release = release
        self.include_label = include_label
        self.content_digest = content_digest
        self._buckets: Dict[int, _LengthBucket] = buckets if buckets is not None else {}
        if buckets is not None:
            self._reference_arrays: Dict[int, np.ndarray] = {
                L: b.array for L, b in buckets.items()
            }
            self._reference_peptides: Dict[int, Sequence[str]] = {
                L: b.peptides for L, b in buckets.items() if b.peptides is not None
            }
            self._provenance: Mapping[str, List[Tuple[Any, Any, int]]] = _ProvenanceView(
                self._buckets
            )
        else:
            self._reference_arrays = dict(reference_arrays or {})
            self._reference_peptides = dict(reference_peptides or {})
            self._provenance = dict(provenance or {})
        self._origin_roles = origin_roles
        self.bundle_metadata = dict(bundle_metadata) if bundle_metadata is not None else None

    # --- metadata ---

    @property
    def peptide_lengths(self) -> List[int]:
        return sorted(self._reference_arrays.keys())

    @property
    def n_reference_peptides(self) -> int:
        return sum(len(v) for v in self._reference_peptides.values())

    def __contains__(self, peptide: object) -> bool:
        if not isinstance(peptide, str):
            return False
        return self._lookup_index(len(peptide), peptide.upper()) is not None

    def provenance(self, peptide: str) -> List[Tuple[Any, Any, int]]:
        """Return all ``(gene_id, transcript_id, offset)`` origins for *peptide*.

        Returns an empty list when *peptide* is absent from this corpus.
        """
        return list(self._provenance.get(peptide.upper(), ()))

    @property
    def reference_version(self) -> str:
        """Composite version string for reproducibility.

        Stamped on every row of :meth:`nearest`'s output; two runs with
        matching strings produce interchangeable ``self_nearest_*`` values.

        The form is
        ``{source}-{species}[-{release}]+include-{scope}+sha256:{digest}``,
        where *source* is ``ensembl``, ``fasta`` or ``peptides``. The
        leading parts describe the proteome for a reader; the digest is
        what identifies it. It covers every record the index was built
        from and the peptide lengths, so two proteomes share a string only
        when they hold the same sequences under the same identifiers --
        however they were labelled, and whatever a callable filter's
        ``repr`` happened to be.
        """
        release_part = f"-{self.release}" if self.release is not None else ""
        return (
            f"{self.source}-{self.species}{release_part}"
            f"+include-{self.include_label}+sha256:{self.content_digest}"
        )

    # --- lookup ---

    def match_candidates(self, peptides, *, max_mismatches=0, max_edits=None, alleles=None,
                         excluded_gene_ids=(), in_scope_roles=None, observations=None, predictions=None):
        """Return all bounded self matches with origins and supplied evidence.

        Parameters
        ----------
        peptides : iterable of str
            Query sequences, preserving order and repeats.
        max_mismatches : int
            Nonnegative same-length Hamming radius. Defaults to exact matches.
        max_edits : int or None
            Explicit Levenshtein radius (substitutions, insertions, and
            deletions).
        alleles : iterable of str or None, optional
            One explicit allele per query; missing remains unknown.
        excluded_gene_ids : iterable of str
            Caller-resolved exclusions; origins survive with an out-of-scope flag.
        in_scope_roles : iterable of str or None, optional
            For bundle-backed references carrying ``oncoref`` roles
            (``"exclude"``, ``"review"``, ``"allow"``), which origin roles count
            as ``self_in_scope=True``. Defaults to ``("exclude", "review")``.
        observations, predictions : DataFrame or iterable of mappings, optional
            Supplied self-presentation evidence records.

        Returns
        -------
        TopiaryResult
            All matches, source origins, supplied evidence and coverage reasons.
            Empty input returns an empty schema. A missing match never establishes
            absence of risk. Structured evidence survives ordinary CSV/TSV IO.
        """
        from .self_evidence import _match_self_peptides
        return _match_self_peptides(
            self, peptides, max_mismatches=max_mismatches, max_edits=max_edits, alleles=alleles,
            excluded_gene_ids=excluded_gene_ids, in_scope_roles=in_scope_roles,
            observations=observations, predictions=predictions)

    def binding_evidence(self, peptides, **options):
        """Return binding-conditioned self evidence through the shared API.

        Parameters
        ----------
        peptides : iterable of str
            Query sequences, preserving order and repeats.
        **options
            Explicit alleles, supplied predictions, model/version/endpoint,
            metric and bounded search arguments.

        Returns
        -------
        TopiaryResult
            The shared function's all-origin candidate lists, tied axes and
            separate search/prediction completeness. No model is run and no
            tissue presentation or TCR recognition is inferred.
        """
        from .self_binding import _binding_aware_self_evidence
        return _binding_aware_self_evidence(self, peptides, **options)

    def nearest(
        self,
        peptides: Iterable[str],
        metric: str = "blosum62",
        include_indels: bool = True,
    ) -> pd.DataFrame:
        """For each query peptide, return the closest reference peptide
        at the same length.

        Parameters
        ----------
        peptides : iterable of str
        metric : ``"blosum62"`` (default) or ``"hamming"``
            ``"blosum62"`` uses the BLOSUM62 substitution matrix to
            score each position — conservative substitutions (I↔L)
            contribute less distance than non-conservative ones (W↔A).

            ``"hamming"`` counts the number of mismatched positions
            (all mismatches weighted equally).

        Returns a DataFrame with one row per input peptide, preserving
        input order.  Columns: ``peptide``, ``self_nearest_peptide``,
        ``self_nearest_peptide_length``, ``self_nearest_edit_distance``
        (Hamming), ``self_nearest_blosum_distance`` (BLOSUM62-based,
        only when ``metric="blosum62"``), ``self_nearest_gene_id``,
        ``self_nearest_transcript_id``, ``self_nearest_reference_offset``,
        ``self_nearest_reference_version``.

        Tie-breaking: when multiple reference peptides share the
        minimum distance, the first in the internal reference array
        (construction / insertion order) is returned.

        Indel matching: when ``include_indels=True`` and the best
        same-length match has ``edit_distance ≥ 2``, the method also
        checks 1-deletion (L-1) and 1-insertion (L+1) neighbors via
        hash-set lookup.  The **first** indel hit found (deletions
        checked before insertions, in position order) is returned —
        not necessarily the best among all indel candidates.  This is
        fast (~200 lookups per 9-mer) but not exhaustive. Use
        ``match_candidates(max_edits=...)`` for a bounded edit search.
        Query and reference blocks limit temporary storage while preserving
        the original insertion order for ties.
        """
        if metric not in ("blosum62", "hamming"):
            raise ValueError(
                f"metric must be 'blosum62' or 'hamming'; got {metric!r}."
            )
        peptides = [str(p) for p in peptides]
        if not peptides:
            empty_cols = [
                "peptide",
                "self_nearest_peptide",
                "self_nearest_peptide_length",
                "self_nearest_edit_distance",
                "self_nearest_gene_id",
                "self_nearest_transcript_id",
                "self_nearest_reference_offset",
                "self_nearest_reference_version",
            ]
            if metric == "blosum62":
                empty_cols.append("self_nearest_blosum_distance")
            return pd.DataFrame(columns=empty_cols)
        by_length: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        for idx, pep in enumerate(peptides):
            by_length[len(pep)].append((idx, pep))

        results: List[Optional[dict]] = [None] * len(peptides)
        for L, items in by_length.items():
            # Emptiness, not key presence: a bucket with no peptides
            # answers the query exactly as an absent one does — there is
            # no self peptide of this length to compare against — and
            # sending it on reaches ``argmin`` over a zero-width axis.
            reference = self._reference_arrays.get(L)
            if reference is None or len(reference) == 0:
                for idx, pep in items:
                    results[idx] = self._empty_row(pep, metric)
                continue
            self._resolve_length(L, items, results, metric=metric)

        # Check 1aa indel neighbors when enabled (deduplicated per unique
        # upper-case peptide so repeated queries share one indel lookup, #983).
        if include_indels:
            indel_cache: Dict[str, Optional[dict]] = {}
            for idx, pep in enumerate(peptides):
                current = results[idx]
                if current is None:
                    continue
                best_edit = current.get("self_nearest_edit_distance")
                if best_edit is not None and best_edit <= 1:
                    continue
                upper = pep.upper()
                if upper in indel_cache:
                    cached_hit = indel_cache[upper]
                else:
                    cached_hit = self._check_indel_neighbors(upper, metric)
                    indel_cache[upper] = cached_hit
                if cached_hit is not None:
                    hit = dict(cached_hit)
                    hit["peptide"] = pep
                    results[idx] = hit

        return pd.DataFrame(results)

    def _synced_bucket(self, L: int) -> Optional[_LengthBucket]:
        """Return the compact bucket for length *L* unless externally mutated."""
        bucket = self._buckets.get(L)
        if (
            bucket is not None
            and self._reference_arrays.get(L) is bucket.array
            and self._reference_peptides.get(L) is bucket.peptides
        ):
            return bucket
        return None

    def _lookup_index(self, L: int, upper_peptide: str) -> Optional[int]:
        """Return insertion-order index of *upper_peptide* at length *L*, or ``None``."""
        bucket = self._synced_bucket(L)
        if bucket is not None:
            return bucket.lookup_index(upper_peptide)
        peps = self._reference_peptides.get(L)
        if not peps:
            return None
        try:
            return peps.index(upper_peptide)
        except ValueError:
            return None

    def _n_unsupported(self, L: int) -> int:
        """Count of reference peptides at length *L* containing non-AA21 symbols."""
        bucket = self._synced_bucket(L)
        if bucket is not None:
            return bucket.n_unsupported
        array = self._reference_arrays.get(L)
        if array is None or len(array) == 0:
            return 0
        u_index = AMINO_ACID_INDEX["U"]
        n_std = len(AMINO_ACIDS)
        return sum(
            int(((chunk >= n_std) & (chunk != u_index)).any(axis=1).sum())
            for start in range(0, len(array), 65536)
            for chunk in (array[start:start + 65536],)
        )

    def _first_provenance(
        self, L: int, ref_idx: Optional[int], ref_pep: str,
    ) -> Tuple[Any, Any, Any]:
        bucket = self._synced_bucket(L)
        if bucket is not None and ref_idx is not None:
            return bucket.first_provenance_for_index(ref_idx)
        prov = self._provenance.get(ref_pep)
        if prov:
            return prov[0]
        return None, None, None

    def _check_indel_neighbors(
        self, peptide: str, metric: str,
    ) -> Optional[dict]:
        """Check if any 1-deletion (L-1) or 1-insertion (L+1) neighbor exists.

        Returns a result row for the first hit found (deletions checked before
        insertions, in position and AA21 order), or ``None``.
        """
        query = peptide.upper()
        L = len(query)
        q_key = pack_single_peptide(query)

        # Try 1-deletions first (L probes at length L - 1).
        if L > 1:
            del_len = L - 1
            bucket_del = self._synced_bucket(del_len)
            if bucket_del is not None and bucket_del.is_u64 and q_key is not None:
                hit_q, hit_ref = bucket_del.lookup_u64_indices(packed_1del_neighbors(q_key, L))
                if len(hit_q) > 0:
                    ref_idx = int(hit_ref[0])
                    return self._indel_row(
                        peptide, bucket_del.decode(ref_idx), del_len, "deletion", metric, ref_idx=ref_idx,
                    )
            elif self._reference_peptides.get(del_len):
                for i in range(L):
                    candidate = query[:i] + query[i + 1:]
                    ref_idx = self._lookup_index(del_len, candidate)
                    if ref_idx is not None:
                        return self._indel_row(
                            peptide, candidate, del_len, "deletion", metric, ref_idx=ref_idx,
                        )

        # Try 1-insertions ((L + 1) * 21 probes at length L + 1).
        ins_len = L + 1
        bucket_ins = self._synced_bucket(ins_len)
        if bucket_ins is not None and bucket_ins.is_u64 and q_key is not None and ins_len <= MAX_PACKED_KMER_LENGTH:
            hit_q, hit_ref = bucket_ins.lookup_u64_indices(packed_1ins_neighbors(q_key, L))
            if len(hit_q) > 0:
                ref_idx = int(hit_ref[0])
                return self._indel_row(
                    peptide, bucket_ins.decode(ref_idx), ins_len, "insertion", metric, ref_idx=ref_idx,
                )
        elif self._reference_peptides.get(ins_len):
            for i in range(L + 1):
                for aa in AA21_AMINO_ACIDS:
                    candidate = query[:i] + aa + query[i:]
                    ref_idx = self._lookup_index(ins_len, candidate)
                    if ref_idx is not None:
                        return self._indel_row(
                            peptide, candidate, ins_len, "insertion", metric, ref_idx=ref_idx,
                        )
        return None

    def _indel_row(
        self, peptide: str, match: str, match_len: int,
        edit_type: str, metric: str, *, ref_idx: Optional[int] = None,
    ) -> dict:
        gene_id, transcript_id, offset = self._first_provenance(match_len, ref_idx, match)
        row = {
            "peptide": peptide,
            "self_nearest_peptide": match,
            "self_nearest_peptide_length": match_len,
            "self_nearest_edit_distance": 1,
            "self_nearest_edit_type": edit_type,
            "self_nearest_gene_id": gene_id,
            "self_nearest_transcript_id": transcript_id,
            "self_nearest_reference_offset": offset,
            "self_nearest_reference_version": self.reference_version,
        }
        if metric == "blosum62":
            row["self_nearest_blosum_distance"] = None
        return row

    def _empty_row(self, peptide: str, metric: str) -> dict:
        row = {
            "peptide": peptide,
            "self_nearest_peptide": None,
            "self_nearest_peptide_length": None,
            "self_nearest_edit_distance": None,
            "self_nearest_gene_id": None,
            "self_nearest_transcript_id": None,
            "self_nearest_reference_offset": None,
            "self_nearest_reference_version": self.reference_version,
        }
        if metric == "blosum62":
            row["self_nearest_blosum_distance"] = None
        return row

    def _resolve_length(
        self,
        L: int,
        items: List[Tuple[int, str]],
        results: List[Optional[dict]],
        metric: str = "blosum62",
    ) -> None:
        ref_arr = self._reference_arrays[L]
        ref_peps = self._reference_peptides[L]
        use_blosum = metric == "blosum62"
        costs = blosum62_distance_matrix() if use_blosum else None
        ref_version = self.reference_version

        def _make_row(
            orig_pep: str,
            ref_pep: str,
            ref_idx: int,
            edit_dist: int,
            blosum_dist: Optional[int],
        ) -> dict:
            gene_id, transcript_id, offset = self._first_provenance(L, ref_idx, ref_pep)
            row = {
                "peptide": orig_pep,
                "self_nearest_peptide": ref_pep,
                "self_nearest_peptide_length": L,
                "self_nearest_edit_distance": edit_dist,
                "self_nearest_gene_id": gene_id,
                "self_nearest_transcript_id": transcript_id,
                "self_nearest_reference_offset": offset,
                "self_nearest_reference_version": ref_version,
            }
            if use_blosum:
                row["self_nearest_blosum_distance"] = blosum_dist
            return row

        # Deduplicate queries by uppercase sequence and short-circuit exact
        # self matches in O(log M) via the sorted key index (#983).
        grouped: Dict[str, List[Tuple[int, str]]] = {}
        for orig_idx, orig_pep in items:
            grouped.setdefault(orig_pep.upper(), []).append((orig_idx, orig_pep))

        non_exact_uppers: List[str] = []
        for upper_pep, occurrences in grouped.items():
            exact_idx = self._lookup_index(L, upper_pep)
            if exact_idx is not None:
                if use_blosum:
                    assert costs is not None
                    q_enc = encode_amino_acids([upper_pep], L)[0]
                    exact_blosum: Optional[int] = int(costs[q_enc, q_enc].sum())
                else:
                    exact_blosum = None
                template = _make_row(upper_pep, upper_pep, exact_idx, 0, exact_blosum)
                for orig_idx, orig_pep in occurrences:
                    row = dict(template)
                    row["peptide"] = orig_pep
                    results[orig_idx] = row
            else:
                non_exact_uppers.append(upper_pep)

        if not non_exact_uppers:
            return

        q_arr = encode_amino_acids(non_exact_uppers, L)
        backend = "numpy" if _NEAREST_WORK_BYTES != DEFAULT_NUMPY_WORK_BYTES else "auto"
        if use_blosum:
            assert costs is not None
            best_idx, best_blosum, best_hamming = nearest_blosum62(
                q_arr, ref_arr, costs, backend=backend, work_bytes=_NEAREST_WORK_BYTES,
            )
        else:
            best_idx, best_hamming = nearest_hamming(
                q_arr, ref_arr, backend=backend, work_bytes=_NEAREST_WORK_BYTES,
            )
            best_blosum = None

        for k, upper_pep in enumerate(non_exact_uppers):
            ref_idx = int(best_idx[k])
            ref_pep = ref_peps[ref_idx]
            template = _make_row(
                upper_pep,
                ref_pep,
                ref_idx,
                int(best_hamming[k]),
                int(best_blosum[k]) if best_blosum is not None else None,
            )
            for orig_idx, orig_pep in grouped[upper_pep]:
                row = dict(template)
                row["peptide"] = orig_pep
                results[orig_idx] = row

    # --- constructors ---

    @classmethod
    def from_peptides(
        cls,
        peptides_by_source: Dict[str, str],
        *,
        peptide_lengths: Iterable[int] = DEFAULT_CLASS1_EPITOPE_LENGTHS,
        species: str = "synthetic",
        release: Optional[str] = None,
        include_label: str = "all",
    ) -> "SelfProteome":
        """Build from an in-memory ``{source_id: amino_acid_sequence}``
        mapping.  Primarily a test helper; also useful for small
        programmatic reference sets.

        ``source_id`` is recorded as both ``gene_id`` and
        ``transcript_id`` in the provenance index since this constructor
        doesn't distinguish between them.
        """
        buckets, digest = _build_index(
            (
                (source_id, source_id, source_id, seq)
                for source_id, seq in peptides_by_source.items()
            ),
            peptide_lengths,
        )
        return cls(
            source="peptides",
            species=species,
            release=release,
            include_label=include_label,
            content_digest=digest,
            buckets=buckets,
        )

    @classmethod
    def from_fasta(
        cls,
        path,
        *,
        peptide_lengths: Iterable[int] = DEFAULT_CLASS1_EPITOPE_LENGTHS,
        species: str = "fasta",
        release: Optional[str] = None,
        include: Union[str, Callable] = "all",
    ) -> "SelfProteome":
        """Build from one or more FASTA files.

        ``path`` accepts a single path (``str`` or ``os.PathLike``) or an
        iterable of paths, read in order. Each record's ID is used as both
        gene_id and transcript_id in provenance (FASTA doesn't carry the
        distinction).

        ``include`` accepts ``"all"`` or a callable ``(source_id) -> bool``;
        ``"non_cta"`` and ``"protected_tissues"`` require gene-metadata
        that FASTA doesn't provide, so use :meth:`from_ensembl` for
        those.

        All records are retained, including repeated identifiers within or
        across files. Parsing and malformed-input errors follow
        :func:`topiary.iter_fasta_records`. Empty files produce an empty
        reference; an empty path iterable raises ``ValueError``.
        """
        if isinstance(path, (str, bytes, os.PathLike)):
            paths = [path]
        elif isinstance(path, Iterable):
            paths = list(path)
            if not paths:
                raise ValueError("from_fasta requires at least one FASTA path.")
        else:
            paths = [path]
        records = [
            (name, name, name, sequence)
            for p in paths
            for name, sequence in iter_fasta_records(p)
        ]
        include_label, records = _apply_fasta_scope(include, records)
        buckets, digest = _build_index(records, peptide_lengths)
        return cls(
            source="fasta",
            species=species,
            release=release,
            include_label=include_label,
            content_digest=digest,
            buckets=buckets,
        )

    @classmethod
    def from_ensembl(
        cls,
        species: str = "human",
        release: Optional[int] = None,
        *,
        peptide_lengths: Iterable[int] = DEFAULT_CLASS1_EPITOPE_LENGTHS,
        include: Union[str, Callable] = "non_cta",
        cta_source=None,
        cta_group: str = "CTA",
        cta_filters: Optional[Mapping[str, Any]] = None,
        tissues: Optional[List[str]] = None,
        tissue_gene_ids: Optional[Set[str]] = None,
        min_tissue_ntpm: float = 1.0,
    ) -> "SelfProteome":
        """Build from a pyensembl EnsemblRelease.

        ``release`` selects the Ensembl annotation release, resolved by
        :func:`topiary.sources.ensembl_genome`: ``None`` means the release
        the installed pyensembl exposes as ``ensembl_grch38`` for human,
        and is refused for other species, which have no default. Pass a
        release explicitly for any analysis meant to be reproducible.

        ``include`` accepts ``"all"``, ``"non_cta"``,
        ``"protected_tissues"``, or a callable ``(gene_id) -> bool``.

        For ``include="non_cta"`` with ``species`` in ``("human", "dog", "mouse")``
        (including Latin/Ensembl aliases such as ``"canis_familiaris"`` or
        ``"mus_musculus"``), the default ``cta_source="oncoref"`` needs no
        configuration. Other species must pass ``cta_source=<set or callable>``
        explicitly.

        When ``cta_source`` is ``"oncoref"`` (or ``None`` for a supported
        species), ``cta_group`` selects the OncoRef candidate antigen group
        (default ``"CTA"``; e.g. ``"CA"``, ``"RA"``, ``"CA|RA"``, ``"CTA-M"``,
        ``"CTA-F"``, ``"CTA-G"``, ``"CTA-Dev"``, ``"CTA-Pl"``, ``"CTA-O"``, or
        composites like ``"CTA-G+Dev"``), and ``cta_filters`` forwards optional
        ``oncoref.antigens`` filtering keyword arguments (``origin``,
        ``exclude_origin``, ``sex``, ``pregnant``, ``lactating``, ``protect``,
        ``accept_loss``, ``absent``, ``allow_incomplete_scope``,
        ``ectopic_only``, ``replicated_only``, ``min_fold``, ``min_patients``,
        ``criteria``, ``mode``) directly to :func:`topiary.cta_gene_ids`.
        Background/exclusion categories (``"all"``, ``"Unsafe"``, ``"Other"``,
        ``"Unsafe|Other"``) are refused. For OncoRef ``shared_sequence`` role
        filtering (``"exclude"``, ``"exclude_and_review"``, ``"all"``), use
        :meth:`from_oncoref_bundle`.

        For ``include="protected_tissues"``:

        - **Human (default)**: filters to genes expressed in the
          ``tissues`` list via pirlygenes' HPA expression data.
          ``tissues`` defaults to a curated vital-organ set
          (``["heart_muscle", "lung", "liver", "kidney",
          "cerebral_cortex"]``).  ``min_tissue_ntpm`` sets the
          expression threshold (normalized TPM).
        - **Any species with explicit data**: pass
          ``tissue_gene_ids=<set of gene IDs>`` to supply the gene set
          directly.  ``tissues`` and ``min_tissue_ntpm`` are ignored
          when ``tissue_gene_ids`` is provided.  This is the path for
          mouse (e.g. Tabula Muris data), dog, or any non-human
          species.
        - **Non-human without ``tissue_gene_ids``**: raises a
          ``ValueError`` explaining that pirlygenes tissue data is
          human-only.
        """
        from topiary.sources import ensembl_genome

        genome = ensembl_genome(release, species)
        include_label, gene_filter = _resolve_ensembl_scope(
            include, species, cta_source,
            cta_group=cta_group,
            cta_filters=cta_filters,
            tissues=tissues,
            tissue_gene_ids=tissue_gene_ids,
            min_tissue_ntpm=min_tissue_ntpm,
        )
        records = list(_iter_ensembl_proteins(genome, gene_filter))
        buckets, digest = _build_index(records, peptide_lengths)
        return cls(
            source="ensembl",
            species=species,
            # release=None means "whatever pyensembl selects"; record the
            # release it actually selected, not the absence of a request.
            release=str(release if release is not None else genome.release),
            include_label=include_label,
            content_digest=digest,
            buckets=buckets,
        )

    @classmethod
    def from_oncoref_bundle(
        cls,
        bundle=None,
        *,
        peptide_lengths: Iterable[int] = DEFAULT_CLASS1_EPITOPE_LENGTHS,
        include: str = "all",
        expected_id: Optional[str] = None,
        require_current: bool = True,
    ) -> "SelfProteome":
        """Build from a verified ``oncoref.sequence_bundle.SequenceBundle``.

        Consumes ``oncoref``'s offline verified proteome bundle directly rather
        than maintaining a second Topiary-owned proteome artifact (#124). No
        network access is performed; to acquire a bundle, call
        ``oncoref.sequence_bundle.ensure(download=True)`` explicitly first.

        Every valid segment from ``bundle.segments(...)`` is indexed with its
        original zero-based protein coordinates: ``oncoref >= 1.67`` AA21
        bundles retain selenocysteine (``U``) inside valid segments while never
        concatenating across ``X``/stop or other non-alphabet interruptions.
        Each ``(gene_id, transcript_id)``
        origin retains its ``oncoref`` ``shared_sequence`` role
        (``"exclude"``, ``"review"``, or ``"allow"``) and record-level role
        (``exclude > review > allow`` precedence), so downstream
        :meth:`SelfProteome.match_candidates` and
        :meth:`SelfProteome.binding_evidence` preserve both unsafe and
        cleared origins without erasing provenance.

        Parameters
        ----------
        bundle : oncoref.sequence_bundle.SequenceBundle, str, Path, or None
            An already-loaded ``SequenceBundle`` (or compatible object exposing
            ``identity``, ``manifest``, and ``segments``), a local directory
            path to an unpacked verified bundle, or ``None`` to load the
            current locally cached pin via ``oncoref.sequence_bundle.load()``.
        peptide_lengths : iterable of int
            Positive peptide lengths to index.
        include : {"all", "exclude_and_review", "exclude"}
            Which occurrence roles to index:

            - ``"all"`` (default): index every role (``exclude``, ``review``,
              and ``allow``) so all-origin queries retain full provenance and
              flag ``self_in_scope`` from each origin's role.
            - ``"exclude_and_review"``: index only ``Unsafe`` (``exclude``) and
              ``Other:review`` (``review``) occurrences.
            - ``"exclude"``: index only ``Unsafe`` (``exclude``) occurrences.
        expected_id : str, optional
            Expected ``bundle_id`` pin. Verified against the loaded bundle.
        require_current : bool
            Passed to ``oncoref.sequence_bundle.load`` when loading from disk
            or cache (default ``True``).

        Returns
        -------
        SelfProteome
        """
        if include not in _ONCOREF_BUNDLE_SCOPES:
            raise ValueError(
                f"include must be one of {sorted(_ONCOREF_BUNDLE_SCOPES)}; "
                f"got {include!r}."
            )
        lengths = sorted(set(peptide_lengths))
        if not lengths or any(
            isinstance(length, bool) or not isinstance(length, int) or length < 1
            for length in lengths
        ):
            raise ValueError(
                f"peptide_lengths must contain positive integers; got {peptide_lengths!r}."
            )

        loaded = _load_oncoref_bundle(
            bundle, expected_id=expected_id, require_current=require_current,
        )
        allowed_roles = _ONCOREF_BUNDLE_SCOPES[include]
        manifest = loaded.manifest
        ref = manifest.get("reference") or {}
        taxon_id = ref.get("taxon_id")
        species = str(
            ref.get("species")
            or _ONCOREF_TAXON_SPECIES.get(taxon_id, "unknown")
        )
        reference_id = str(ref.get("reference_id") or "") or None
        bundle_id = str(loaded.identity)
        selection_policy_id = manifest.get("selection_policy_id")
        role_policy_id = manifest.get("role_policy_id")

        records, origin_roles = _extract_oncoref_bundle_records(
            loaded, min_length=min(lengths), allowed_roles=allowed_roles,
        )
        metadata: Dict[str, Any] = {
            "bundle_id": bundle_id,
            "reference_id": reference_id,
            "selection_policy_id": selection_policy_id,
            "role_policy_id": role_policy_id,
            "include": include,
        }
        buckets, digest = _build_index(
            records,
            lengths,
            extra_digest_lines=(
                json.dumps(
                    {
                        "bundle_metadata": metadata,
                        "origin_roles": sorted(
                            [g, t, o_role, r_role]
                            for (g, t), (o_role, r_role) in origin_roles.items()
                        ),
                    },
                    sort_keys=True,
                ),
            ),
        )
        bundle_short = bundle_id.rsplit(":", 1)[-1][:12]
        include_label = f"{include}+bundle-{bundle_short}"
        return cls(
            source="oncoref_bundle",
            species=species,
            release=reference_id,
            include_label=include_label,
            content_digest=digest,
            buckets=buckets,
            origin_roles=origin_roles,
            bundle_metadata=metadata,
        )


# ---------------------------------------------------------------------------
# FASTA + Ensembl helpers
# ---------------------------------------------------------------------------


def _apply_fasta_scope(include, records):
    """Filter FASTA records by include mode.  Returns (include_label, filtered)."""
    if include == "all":
        return "all", records
    if callable(include):
        return _callable_label(include), [r for r in records if include(r[0])]
    raise ValueError(
        f"include={include!r} isn't available for from_fasta (FASTA has no "
        f"gene/tissue metadata).  Use 'all', a callable, or switch to "
        f"from_ensembl."
    )


_DEFAULT_PROTECTED_TISSUES = [
    "heart_muscle", "lung", "liver", "kidney", "cerebral_cortex",
]


def _resolve_ensembl_scope(
    include, species, cta_source, *,
    cta_group="CTA", cta_filters=None, tissues=None, tissue_gene_ids=None,
    min_tissue_ntpm=1.0,
):
    """Return (include_label, gene_filter) where gene_filter takes a gene_id
    and returns True to keep."""
    if include != "non_cta" and (cta_group != "CTA" or cta_filters is not None):
        from topiary.sources import normalize_cta_filters, validate_cta_group

        if validate_cta_group(cta_group) != "CTA" or normalize_cta_filters(cta_filters):
            raise ValueError(
                "cta_group and cta_filters only apply when include='non_cta'."
            )
    if callable(include):
        return _callable_label(include), include
    if include == "all":
        return "all", lambda _gene_id: True
    if include == "non_cta":
        cta = _resolve_cta_gene_ids(
            species, cta_source, cta_group=cta_group, cta_filters=cta_filters,
        )
        if callable(cta):
            return "non_cta-callable", lambda g: not cta(g)
        label = _cta_label(
            species, cta_source, cta, cta_group=cta_group, cta_filters=cta_filters,
        )
        cta_set = cta  # set of gene IDs
        return label, lambda gene_id: gene_id not in cta_set
    if include == "protected_tissues":
        keep_ids, label = _resolve_protected_tissues(
            species, tissues, tissue_gene_ids, min_tissue_ntpm,
        )
        return label, lambda gene_id: gene_id in keep_ids
    raise ValueError(f"Unknown include value: {include!r}.")


def _resolve_protected_tissues(species, tissues, tissue_gene_ids, min_ntpm):
    """Resolve the gene set for ``include="protected_tissues"``.

    Returns ``(keep_gene_ids: set[str], include_label: str)``.

    Three paths:

    1. **Explicit gene set** (``tissue_gene_ids`` provided): used
       as-is, any species.  ``tissues`` / ``min_ntpm`` ignored.
    2. **Human default** (``tissue_gene_ids`` is None, species is
       human): queries pirlygenes via
       ``topiary.sources.tissue_expressed_gene_ids`` with the
       requested tissue list (or the curated vital-organ default)
       and ``min_ntpm`` threshold.
    3. **Non-human without explicit gene set**: raises a clear error
       telling the user to supply ``tissue_gene_ids=``.
    """
    if tissue_gene_ids is not None:
        keep = set(tissue_gene_ids)
        digest = hashlib.sha256(
            "\n".join(sorted(keep)).encode()
        ).hexdigest()[:12]
        return keep, f"protected_tissues+gene_ids-sha256:{digest}"

    # Default path — pirlygenes tissue data (human only).
    from pyensembl import normalize_species_name

    if normalize_species_name(species) != "homo_sapiens":
        raise ValueError(
            f"include='protected_tissues' without tissue_gene_ids= "
            f"defaults to pirlygenes/HPA expression data, which is "
            f"human-only; got species={species!r}.  For non-human "
            f"species, pass tissue_gene_ids=<set of gene IDs> with "
            f"the gene IDs expressed in your protected tissues "
            f"(e.g. from Tabula Muris for mouse, or your own "
            f"RNA-seq data)."
        )

    if tissues is None:
        tissues = list(_DEFAULT_PROTECTED_TISSUES)

    from topiary.sources import tissue_expressed_gene_ids
    keep = tissue_expressed_gene_ids(tissues, min_ntpm=min_ntpm)
    tissue_str = "+".join(sorted(tissues))
    return keep, (
        f"protected_tissues+tissues-{tissue_str}+min_ntpm-{min_ntpm}"
    )


def _callable_label(fn):
    """Name a callable scope filter the same way on every run.

    ``repr`` of a function embeds its memory address, which changes from
    run to run; the qualified name does not. The content digest in
    ``reference_version`` is what tells two filters apart, so the label
    only has to be stable and readable.
    """
    name = getattr(fn, "__qualname__", None) or type(fn).__name__
    return f"callable-{name}"


def _cta_label(
    species,
    cta_source,
    cta_set,
    cta_group: str = "CTA",
    cta_filters: Optional[Mapping[str, Any]] = None,
):
    """Compose a deterministic, human-readable label for the ``non_cta`` scope.

    Packaged OncoRef catalogs record the installed ``oncoref`` package version
    followed by a deterministic suffix encoding any non-default ``cta_group``
    and active ``cta_filters`` so distinct OncoRef selections never share an
    ``include_label``. Default ``group="CTA"`` with no active filters keeps
    the compact ``non_cta+cta-oncoref-<version>`` form.
    """
    from topiary.sources import canonical_cta_species, format_cta_filter_label

    if cta_source is None:
        canonical = canonical_cta_species(species) or species
        cta_source = _SPECIES_DEFAULTS.get(canonical, {}).get("cta_source")
    if cta_source == "oncoref":
        try:
            authority = f"oncoref-{package_version('oncoref')}"
        except PackageNotFoundError:
            authority = "oncoref"
        suffix = format_cta_filter_label(cta_group, cta_filters)
        return f"non_cta+cta-{authority}{suffix}"
    if isinstance(cta_source, str):
        return f"non_cta+cta-{cta_source}"
    # Custom set -- hash the gene IDs for reproducibility.
    digest = hashlib.sha256(
        "\n".join(sorted(cta_set)).encode()
    ).hexdigest()[:12]
    return f"non_cta+cta-sha256:{digest}"


def _iter_ensembl_proteins(genome, gene_filter):
    """Yield ``(gene_id, transcript_id, protein_id, sequence)`` tuples for
    every protein whose gene passes ``gene_filter``.

    Uses a single batched SQLite CDS query when *genome* exposes pyensembl's
    ``db`` handle, avoiding ~200k per-protein SQLite round-trips while
    preserving exact ``genome.protein_ids()`` order (#983).
    """
    db = getattr(genome, "db", None)
    if (
        db is not None
        and callable(getattr(db, "run_sql_query", None))
        and callable(getattr(db, "column_exists", None))
        and db.column_exists("CDS", "protein_id") is True
        and db.column_exists("CDS", "gene_id") is True
    ):
        has_tx = db.column_exists("CDS", "transcript_id") is True
        if has_tx:
            rows = db.run_sql_query(
                "SELECT DISTINCT protein_id, gene_id, transcript_id "
                "FROM CDS WHERE protein_id IS NOT NULL",
                query_params=[],
            )
        else:
            rows = db.run_sql_query(
                "SELECT DISTINCT protein_id, gene_id "
                "FROM CDS WHERE protein_id IS NOT NULL",
                query_params=[],
            )
        if not isinstance(rows, (list, tuple)):
            rows = None
    else:
        rows = None
    if rows is not None:
        gene_ids_by_pid: Dict[str, Set[str]] = defaultdict(set)
        tx_ids_by_pid: Dict[str, Set[str]] = defaultdict(set)
        for row in rows:
            pid = row[0]
            gid = row[1]
            if not pid:
                continue
            pid_str = str(pid)
            if gid:
                gene_ids_by_pid[pid_str].add(str(gid))
            if has_tx and row[2]:
                tx_ids_by_pid[pid_str].add(str(row[2]))

        for protein_id in genome.protein_ids():
            pid_str = str(protein_id)
            gids = gene_ids_by_pid.get(pid_str)
            if not gids or len(gids) != 1:
                continue
            gene_id = next(iter(gids))
            if not gene_filter(gene_id):
                continue
            tids = tx_ids_by_pid.get(pid_str)
            transcript_id = next(iter(tids)) if tids and len(tids) == 1 else protein_id
            seq = genome.protein_sequence(protein_id)
            if not seq:
                continue
            yield gene_id, transcript_id, protein_id, seq
        return

    for protein_id in genome.protein_ids():
        try:
            gene_id = genome.gene_id_of_protein_id(protein_id)
        except ValueError:
            continue
        if not gene_filter(gene_id):
            continue
        try:
            transcript_id = genome.transcript_id_of_protein_id(protein_id)
        except (ValueError, AttributeError):
            transcript_id = protein_id
        seq = genome.protein_sequence(protein_id)
        if not seq:
            continue
        yield gene_id, transcript_id, protein_id, seq


def _load_oncoref_bundle(bundle, *, expected_id, require_current):
    """Resolve an ``oncoref.sequence_bundle.SequenceBundle`` without network I/O."""
    if bundle is not None and not isinstance(bundle, (str, Path)):
        missing = [
            attr for attr in ("identity", "manifest", "segments")
            if not hasattr(bundle, attr)
        ]
        if missing:
            raise TypeError(
                f"bundle must be a SequenceBundle, path, or None; "
                f"missing attributes {missing}."
            )
        if expected_id is not None and str(bundle.identity) != expected_id:
            raise ValueError(
                f"Sequence bundle identity mismatch: expected {expected_id!r}, "
                f"got {bundle.identity!r}."
            )
        return bundle

    from .dependencies import require_dependency

    sb = require_dependency(
        "oncoref.sequence_bundle",
        feature="loading verified OncoRef sequence bundles",
        required_callables=("load",),
    )
    return sb.load(bundle, expected_id=expected_id, require_current=require_current)


def _extract_oncoref_bundle_records(bundle, *, min_length: int, allowed_roles: frozenset[str]):
    """Extract segment index records and per-origin role provenance from a bundle.

    Returns ``(records, origin_roles)`` where each record is a 5-tuple
    ``(gene_id, transcript_id, record_id, segment_sequence, base_offset)`` and
    ``origin_roles[(gene_id, transcript_id)] = (origin_role, record_role)``
    with ``exclude > review > allow`` precedence.
    """
    records: List[Tuple[str, str, str, str, int]] = []
    origin_roles: Dict[Tuple[str, str], Tuple[str, str]] = {}

    for segment in bundle.segments(min_length=min_length):
        seq = segment.get("sequence")
        if not seq:
            continue
        base_offset = int(segment["start"])
        rec_id = str(segment["record_id"])
        rec_role = str(segment["shared_sequence"])
        if rec_role not in _ONCOREF_ROLE_ORDER:
            raise ValueError(f"Unknown sequence bundle record role: {rec_role!r}")
        for occ in segment.get("occurrences") or ():
            occ_role = str(occ.get("shared_sequence", rec_role))
            if occ_role not in _ONCOREF_ROLE_ORDER:
                raise ValueError(
                    f"Unknown sequence bundle occurrence role: {occ_role!r}"
                )
            if occ_role not in allowed_roles:
                continue
            gene_id = str(occ.get("gene_id") or "")
            if not gene_id:
                raise ValueError(
                    f"Sequence bundle occurrence in record {rec_id!r} is missing gene_id."
                )
            raw_tid = str(occ.get("transcript_id") or rec_id)
            transcript_id = raw_tid.split(".", 1)[0]
            records.append((gene_id, transcript_id, rec_id, seq, base_offset))

            key = (gene_id, transcript_id)
            prev = origin_roles.get(key)
            if prev is None:
                origin_roles[key] = (occ_role, rec_role)
            else:
                prev_occ, prev_rec = prev
                origin_roles[key] = (
                    max((prev_occ, occ_role), key=_ONCOREF_ROLE_ORDER.__getitem__),
                    max((prev_rec, rec_role), key=_ONCOREF_ROLE_ORDER.__getitem__),
                )
    return records, origin_roles


# ---------------------------------------------------------------------------
# Index construction
# ---------------------------------------------------------------------------


def _dedupe_sorted_keys(
    keys: np.ndarray,
    rec_ids: np.ndarray,
    positions: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Group occurrences by key while preserving exact first-appearance order.

    Returns ``(sorted_unique_keys, sorted_to_ins, ins_to_sorted, group_starts,
    group_ends, prov_rec, prov_pos)``.
    """
    total = len(keys)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    prov_rec = rec_ids[order]
    prov_pos = positions[order]

    is_new = np.empty(total, dtype=np.bool_)
    is_new[0] = True
    is_new[1:] = sorted_keys[1:] != sorted_keys[:-1]
    group_starts = np.flatnonzero(is_new).astype(np.int64, copy=False)
    group_ends = np.empty_like(group_starts)
    group_ends[:-1] = group_starts[1:]
    group_ends[-1] = total

    first_occ = order[group_starts]
    ins_to_sorted = np.argsort(first_occ).astype(np.int64, copy=False)
    sorted_to_ins = np.empty(len(ins_to_sorted), dtype=np.int64)
    sorted_to_ins[ins_to_sorted] = np.arange(len(ins_to_sorted), dtype=np.int64)
    sorted_unique_keys = sorted_keys[group_starts]
    return (
        sorted_unique_keys,
        sorted_to_ins,
        ins_to_sorted,
        group_starts,
        group_ends,
        prov_rec,
        prov_pos,
    )


def _count_unsupported(array: np.ndarray) -> int:
    if len(array) == 0:
        return 0
    u_index = AMINO_ACID_INDEX["U"]
    n_std = len(AMINO_ACIDS)
    return int(((array >= n_std) & (array != u_index)).any(axis=1).sum())


def _build_non_ascii_buckets(
    seqs: List[str],
    genes: List[Any],
    transcripts: List[Any],
    base_offsets: List[int],
    peptide_lengths: List[int],
) -> Dict[int, _LengthBucket]:
    """Tiny fallback when input sequences contain non-ASCII characters."""
    buckets: Dict[int, _LengthBucket] = {}
    for L in peptide_lengths:
        pep_dict: Dict[str, None] = {}
        prov: Dict[str, List[Tuple[Any, Any, int]]] = defaultdict(list)
        for gene, tx, base_off, seq in zip(genes, transcripts, base_offsets, seqs):
            if L > len(seq):
                continue
            for offset in range(len(seq) - L + 1):
                pep = seq[offset:offset + L]
                pep_dict[pep] = None
                prov[pep].append((gene, tx, base_off + offset))
        peps = list(pep_dict.keys())
        if not peps:
            continue
        arr = encode_amino_acids(peps, L)
        bucket = _LengthBucket(
            length=L,
            array=arr,
            records=None,
            sorted_keys=None,
            sorted_to_ins=None,
            ins_to_sorted=None,
            group_starts=None,
            group_ends=None,
            prov_rec=None,
            prov_pos=None,
            unique_bytes=None,
            n_unsupported=_count_unsupported(arr),
            is_u64=False,
            fallback_peptides=peps,
            fallback_index={pep: i for i, pep in enumerate(peps)},
            fallback_provenance=dict(prov),
        )
        bucket.peptides = _PeptideSequence(bucket)
        buckets[L] = bucket
    return buckets


def _build_index(records, peptide_lengths, *, extra_digest_lines=()):
    """Build compact per-length reference buckets and provenance CSR tables.

    ``records`` yields ``(gene_id, transcript_id, protein_id, sequence)`` or
    ``(gene_id, transcript_id, protein_id, sequence, base_offset)``.

    Returns ``(buckets, digest)`` where ``buckets[L]`` is a
    :class:`_LengthBucket` storing encoded ``(M_L, L)`` ``int8`` arrays in
    exact first-appearance insertion order together with sorted keys and CSR
    provenance pointers (zero upfront Python peptide string or dict
    allocation). ``digest`` is 12 hex characters of SHA-256 over the input
    records in order, extra metadata lines, and indexed lengths.
    """
    content = hashlib.sha256()
    lengths_sorted = sorted(set(peptide_lengths))
    genes: List[Any] = []
    transcripts: List[Any] = []
    base_offsets: List[int] = []
    seqs: List[str] = []
    all_ascii = True

    for record in records:
        if len(record) == 5:
            gene_id, transcript_id, _protein_id, seq, base_offset = record
        else:
            gene_id, transcript_id, _protein_id, seq = record
            base_offset = 0
        seq = str(seq).upper()
        gene_key = sys.intern(gene_id) if isinstance(gene_id, str) else gene_id
        tx_key = sys.intern(transcript_id) if isinstance(transcript_id, str) else transcript_id
        digest_item = (
            [gene_id, transcript_id, seq]
            if base_offset == 0
            else [gene_id, transcript_id, seq, base_offset]
        )
        content.update((json.dumps(digest_item, default=repr) + "\n").encode())
        genes.append(gene_key)
        transcripts.append(tx_key)
        base_offsets.append(int(base_offset))
        seqs.append(seq)
        if all_ascii and not seq.isascii():
            all_ascii = False

    for line in extra_digest_lines:
        content.update((line + "\n").encode())

    buckets: Dict[int, _LengthBucket] = {}
    if seqs and lengths_sorted:
        if not all_ascii:
            buckets = _build_non_ascii_buckets(
                seqs, genes, transcripts, base_offsets, lengths_sorted,
            )
        else:
            record_table = _RecordTable(
                genes=tuple(genes),
                transcripts=tuple(transcripts),
                base_offsets=np.array(base_offsets, dtype=np.int64),
            )
            seq_lens = np.array([len(s) for s in seqs], dtype=np.int64)
            protein_starts = np.zeros(len(seqs) + 1, dtype=np.int64)
            protein_starts[1:] = np.cumsum(seq_lens)
            raw_bytes = np.frombuffer("".join(seqs).encode("ascii"), dtype=np.uint8)
            protein_codes = _ASCII_ENCODING_LUT[raw_bytes]
            all_known_codes = bool(np.all(protein_codes < UNKNOWN_AMINO_ACID_INDEX))
            u_index = AMINO_ACID_INDEX["U"]
            n_std = len(AMINO_ACIDS)
            all_aa21 = bool(np.all((protein_codes < n_std) | (protein_codes == u_index)))

            for L in lengths_sorted:
                counts = np.maximum(seq_lens - L + 1, 0)
                total = int(counts.sum())
                if total == 0:
                    continue
                occ_offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
                occ_offsets[1:] = np.cumsum(counts)

                if all_known_codes and 1 <= L <= MAX_PACKED_KMER_LENGTH:
                    keys, rec_ids, positions = encode_kmer_keys(
                        protein_codes, protein_starts, occ_offsets, L,
                    )
                    (
                        sorted_unique_keys,
                        sorted_to_ins,
                        ins_to_sorted,
                        group_starts,
                        group_ends,
                        prov_rec,
                        prov_pos,
                    ) = _dedupe_sorted_keys(keys, rec_ids, positions)
                    unique_keys = sorted_unique_keys[ins_to_sorted]
                    ref_arr = decode_kmer_keys(unique_keys, L)
                    unique_bytes = None
                    is_u64 = True
                else:
                    windows, rec_ids, positions = extract_byte_windows(
                        raw_bytes, protein_starts, occ_offsets, L,
                    )
                    void_keys = np.ascontiguousarray(windows).view(f"V{L}").ravel()
                    (
                        sorted_unique_keys,
                        sorted_to_ins,
                        ins_to_sorted,
                        group_starts,
                        group_ends,
                        prov_rec,
                        prov_pos,
                    ) = _dedupe_sorted_keys(void_keys, rec_ids, positions)
                    unique_void = np.ascontiguousarray(sorted_unique_keys[ins_to_sorted])
                    unique_raw = unique_void.view(np.uint8).reshape(-1, L)
                    ref_arr = _ASCII_ENCODING_LUT[unique_raw]
                    unique_bytes = None if all_known_codes else unique_raw
                    is_u64 = False

                n_unsupported = 0 if all_aa21 else _count_unsupported(ref_arr)
                bucket = _LengthBucket(
                    length=L,
                    array=ref_arr,
                    records=record_table,
                    sorted_keys=sorted_unique_keys,
                    sorted_to_ins=sorted_to_ins,
                    ins_to_sorted=ins_to_sorted,
                    group_starts=group_starts,
                    group_ends=group_ends,
                    prov_rec=prov_rec,
                    prov_pos=prov_pos,
                    unique_bytes=unique_bytes,
                    n_unsupported=n_unsupported,
                    is_u64=is_u64,
                )
                bucket.peptides = _PeptideSequence(bucket)
                buckets[L] = bucket

    logging.info(
        "SelfProteome index: %d distinct peptides across lengths %s",
        sum(len(b) for b in buckets.values()),
        lengths_sorted,
    )
    # A requested length with no bucket is not part of what was indexed.
    content.update(f"lengths:{sorted(buckets)}".encode())
    digest = content.hexdigest()[:12]
    return buckets, digest
