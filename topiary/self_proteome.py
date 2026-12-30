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
SIMD-vectorized distance against int8-encoded reference arrays. Indels
follow-up alongside seed-and-extend for larger reference corpora.  See
#124 for the benchmark plan driving the eventual algorithm choice.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sys
from collections import defaultdict
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd

from .defaults import DEFAULT_CLASS1_EPITOPE_LENGTHS
from .inputs import iter_fasta_records

from .amino_acids import (
    AA21_AMINO_ACIDS,
    AMINO_ACID_INDEX,
    AMINO_ACIDS,
    blosum62_distance_matrix,
    encode_amino_acids,
)


# Cap the comparison tensor and its int64 reduction together, independent
# of the number of reference sequences. The index itself stays resident.
_NEAREST_WORK_BYTES = 32 * 1024 * 1024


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
# SelfProteome
# ---------------------------------------------------------------------------


class SelfProteome:
    """Reference proteome for cross-reactivity / nearest-self lookups.

    Constructed via :meth:`from_fasta`, :meth:`from_ensembl`, or
    :meth:`from_peptides` (test helper).  Holds per-length reference
    arrays + a provenance index, and answers :meth:`nearest` queries.
    """

    def __init__(
        self,
        *,
        source: str,
        species: str,
        release: Optional[str],
        include_label: str,
        content_digest: str,
        reference_arrays: Dict[int, np.ndarray],
        reference_peptides: Dict[int, List[str]],
        provenance: Dict[str, List[Tuple[str, str, int]]],
        origin_roles: Optional[Dict[Tuple[str, str], Tuple[str, str]]] = None,
        bundle_metadata: Optional[Dict[str, Any]] = None,
    ):
        self.source = source
        self.species = species
        self.release = release
        self.include_label = include_label
        self.content_digest = content_digest
        self._reference_arrays = reference_arrays
        self._reference_peptides = reference_peptides
        self._provenance = provenance
        self._origin_roles = origin_roles
        self.bundle_metadata = dict(bundle_metadata) if bundle_metadata is not None else None

    # --- metadata ---

    @property
    def peptide_lengths(self) -> List[int]:
        return sorted(self._reference_arrays.keys())

    @property
    def n_reference_peptides(self) -> int:
        return sum(len(v) for v in self._reference_peptides.values())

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

    def _reference_set(self, L: int) -> set:
        """Lazy-built set of reference peptide strings at length L."""
        if not hasattr(self, "_reference_sets_cache"):
            self._reference_sets_cache: Dict[int, set] = {}
        if L not in self._reference_sets_cache:
            peps = self._reference_peptides.get(L, [])
            self._reference_sets_cache[L] = set(peps)
        return self._reference_sets_cache[L]

    def _reference_index_map(self, L: int) -> Dict[str, int]:
        """Lazy-built peptide -> insertion-order index map at length L (#983)."""
        if not hasattr(self, "_reference_index_maps_cache"):
            self._reference_index_maps_cache: Dict[int, Dict[str, int]] = {}
        if L not in self._reference_index_maps_cache:
            peps = self._reference_peptides.get(L, [])
            self._reference_index_maps_cache[L] = {pep: i for i, pep in enumerate(peps)}
        return self._reference_index_maps_cache[L]

    def _n_unsupported(self, L: int) -> int:
        """Cached count of reference peptides at length L containing non-AA21 symbols (#983)."""
        if not hasattr(self, "_unsupported_counts_cache"):
            self._unsupported_counts_cache: Dict[int, int] = {}
        if L not in self._unsupported_counts_cache:
            array = self._reference_arrays.get(L)
            if array is None or len(array) == 0:
                self._unsupported_counts_cache[L] = 0
            else:
                u_index = AMINO_ACID_INDEX["U"]
                n_std = len(AMINO_ACIDS)
                self._unsupported_counts_cache[L] = sum(
                    int(((chunk >= n_std) & (chunk != u_index)).any(axis=1).sum())
                    for start in range(0, len(array), 65536)
                    for chunk in (array[start:start + 65536],)
                )
        return self._unsupported_counts_cache[L]

    def _hamming_seed_index(
        self, L: int, radius: int,
    ) -> Tuple[Tuple[Tuple[int, int], ...], Tuple[Dict[str, List[int]], ...]]:
        """Lazy exact pigeonhole block index for Hamming radius >= 2 (#983)."""
        if not hasattr(self, "_hamming_seed_cache"):
            self._hamming_seed_cache: Dict[Tuple[int, int], Tuple[Tuple[Tuple[int, int], ...], Tuple[Dict[str, List[int]], ...]]] = {}
        key = (L, radius)
        if key not in self._hamming_seed_cache:
            n_blocks = radius + 1
            base = L // n_blocks
            rem = L % n_blocks
            spans: List[Tuple[int, int]] = []
            pos = 0
            for b in range(n_blocks):
                w = base + (1 if b < rem else 0)
                spans.append((pos, pos + w))
                pos += w
            tables: List[Dict[str, List[int]]] = [defaultdict(list) for _ in range(n_blocks)]
            peps = self._reference_peptides.get(L, [])
            for idx, pep in enumerate(peps):
                for b, (s, e) in enumerate(spans):
                    tables[b][pep[s:e]].append(idx)
            self._hamming_seed_cache[key] = (
                tuple(spans),
                tuple(dict(t) for t in tables),
            )
        return self._hamming_seed_cache[key]

    def _kmer_seed_index(self, L: int, k: int) -> Dict[str, List[int]]:
        """Lazy exact k-mer substring index for Levenshtein radius >= 2 (#983)."""
        if not hasattr(self, "_kmer_seed_cache"):
            self._kmer_seed_cache: Dict[Tuple[int, int], Dict[str, List[int]]] = {}
        key = (L, k)
        if key not in self._kmer_seed_cache:
            table: Dict[str, List[int]] = defaultdict(list)
            peps = self._reference_peptides.get(L, [])
            n_windows = L - k + 1
            for idx, pep in enumerate(peps):
                seen_kmers: Set[str] = set()
                for s in range(n_windows):
                    kmer = pep[s:s + k]
                    if kmer not in seen_kmers:
                        seen_kmers.add(kmer)
                        table[kmer].append(idx)
            self._kmer_seed_cache[key] = dict(table)
        return self._kmer_seed_cache[key]

    def _check_indel_neighbors(
        self, peptide: str, metric: str,
    ) -> Optional[dict]:
        """Check if any 1-insertion or 1-deletion neighbor of ``peptide``
        exists in the reference at lengths L±1.  Returns a result row
        for the first hit found (edit_distance=1), or ``None``.

        Deletion: remove one character at each position → L-1 length.
        Insertion: insert one of 21 AAs at each position → L+1 length.

        ~L + L×21 ≈ 200 hash-set lookups for a 9-mer.  Fast.
        """
        query = peptide.upper()
        L = len(query)
        # Try deletions first (cheaper: L lookups vs L×21 for insertions)
        if L > 1:
            ref_set_del = self._reference_set(L - 1)
            if ref_set_del:
                for i in range(L):
                    candidate = query[:i] + query[i + 1:]
                    if candidate in ref_set_del:
                        return self._indel_row(
                            peptide, candidate, L - 1, "deletion", metric,
                        )
        # Try insertions
        ref_set_ins = self._reference_set(L + 1)
        if ref_set_ins:
            for i in range(L + 1):
                for aa in AA21_AMINO_ACIDS:
                    candidate = query[:i] + aa + query[i:]
                    if candidate in ref_set_ins:
                        return self._indel_row(
                            peptide, candidate, L + 1, "insertion", metric,
                        )
        return None

    def _indel_row(
        self, peptide: str, match: str, match_len: int,
        edit_type: str, metric: str,
    ) -> dict:
        prov = self._provenance.get(match)
        if prov:
            gene_id, transcript_id, offset = prov[0]
        else:
            gene_id, transcript_id, offset = None, None, None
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
        ref_set = self._reference_set(L)
        use_blosum = metric == "blosum62"
        costs = blosum62_distance_matrix() if use_blosum else None
        ref_version = self.reference_version

        def _make_row(orig_pep: str, ref_pep: str, edit_dist: int, blosum_dist: Optional[int]) -> dict:
            prov = self._provenance.get(ref_pep)
            if prov:
                gene_id, transcript_id, offset = prov[0]
            else:
                gene_id, transcript_id, offset = None, None, None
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
        # self matches in O(1) without touching the chunked distance matrix (#983).
        grouped: Dict[str, List[Tuple[int, str]]] = {}
        for orig_idx, orig_pep in items:
            grouped.setdefault(orig_pep.upper(), []).append((orig_idx, orig_pep))

        non_exact_uppers: List[str] = []
        for upper_pep, occurrences in grouped.items():
            if upper_pep in ref_set:
                if use_blosum:
                    assert costs is not None
                    q_enc = encode_amino_acids([upper_pep], L)[0]
                    exact_blosum = int(costs[q_enc, q_enc].sum())
                else:
                    exact_blosum = None
                template = _make_row(upper_pep, upper_pep, 0, exact_blosum)
                for orig_idx, orig_pep in occurrences:
                    row = dict(template)
                    row["peptide"] = orig_pep
                    results[orig_idx] = row
            else:
                non_exact_uppers.append(upper_pep)

        if not non_exact_uppers:
            return

        item_size = costs.itemsize if costs is not None else np.dtype(bool).itemsize
        max_pairs = max(1, _NEAREST_WORK_BYTES // (L * item_size + np.dtype(np.int64).itemsize))
        chunk_size = min(1000, max_pairs)

        for start in range(0, len(non_exact_uppers), chunk_size):
            end = min(start + chunk_size, len(non_exact_uppers))
            chunk_peps = non_exact_uppers[start:end]
            q_chunk = encode_amino_acids(chunk_peps, L)
            rows = np.arange(len(q_chunk))
            ref_step = max(1, max_pairs // len(q_chunk))
            best_dist = np.full(len(q_chunk), np.iinfo(np.int64).max, dtype=np.int64)
            best_hamming = np.full(len(q_chunk), np.iinfo(np.int64).max, dtype=np.int64)
            best_idx = np.zeros(len(q_chunk), dtype=np.intp)
            for offset in range(0, len(ref_arr), ref_step):
                reference = ref_arr[offset:offset + ref_step]
                if costs is None:
                    distances = (q_chunk[:, None, :] != reference[None, :, :]).sum(axis=2, dtype=np.int64)
                    local_idx = distances.argmin(axis=1)
                    local_dist = distances[rows, local_idx]
                    del distances
                    # Strict improvement preserves the first reference on ties.
                    improved = local_dist < best_dist
                    best_dist[improved] = local_dist[improved]
                    best_hamming[improved] = local_dist[improved]
                    best_idx[improved] = offset + local_idx[improved]
                else:
                    distances = costs[q_chunk[:, None, :], reference[None, :, :]].sum(axis=2, dtype=np.int64)
                    hamming = (q_chunk[:, None, :] != reference[None, :, :]).sum(axis=2, dtype=np.int64)
                    # Tie-break equal BLOSUM62 distances by strictly lower Hamming
                    # distance so exact AA21 selenocysteine (U) self matches beat
                    # 1-mismatch neighbors even when (U, U) carries fixed cost 15 (#980).
                    composite = distances * (L + 1) + hamming
                    local_idx = composite.argmin(axis=1)
                    local_dist = distances[rows, local_idx]
                    local_ham = hamming[rows, local_idx]
                    del distances, hamming, composite
                    improved = (local_dist < best_dist) | (
                        (local_dist == best_dist) & (local_ham < best_hamming)
                    )
                    best_dist[improved] = local_dist[improved]
                    best_hamming[improved] = local_ham[improved]
                    best_idx[improved] = offset + local_idx[improved]

            for k, upper_pep in enumerate(chunk_peps):
                ref_pep = ref_peps[int(best_idx[k])]
                template = _make_row(
                    upper_pep,
                    ref_pep,
                    int(best_hamming[k]),
                    int(best_dist[k]) if use_blosum else None,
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
        reference_arrays, reference_peptides, provenance, digest = _build_index(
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
            reference_arrays=reference_arrays,
            reference_peptides=reference_peptides,
            provenance=provenance,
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
        """Build from a FASTA file.  Each record's ID is used as both
        gene_id and transcript_id in provenance (FASTA doesn't carry
        the distinction).

        ``include`` accepts ``"all"`` or a callable ``(source_id) -> bool``;
        ``"non_cta"`` and ``"protected_tissues"`` require gene-metadata
        that FASTA doesn't provide, so use :meth:`from_ensembl` for
        those.

        All records are retained, including repeated identifiers. Parsing and
        malformed-input errors follow :func:`topiary.iter_fasta_records`.
        Empty files produce an empty reference.
        """
        records = [(name, name, name, sequence)
                   for name, sequence in iter_fasta_records(path)]
        include_label, records = _apply_fasta_scope(include, records)
        reference_arrays, reference_peptides, provenance, digest = _build_index(
            records, peptide_lengths,
        )
        return cls(
            source="fasta",
            species=species,
            release=release,
            include_label=include_label,
            content_digest=digest,
            reference_arrays=reference_arrays,
            reference_peptides=reference_peptides,
            provenance=provenance,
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
        reference_arrays, reference_peptides, provenance, digest = _build_index(
            records, peptide_lengths,
        )
        return cls(
            source="ensembl",
            species=species,
            # release=None means "whatever pyensembl selects"; record the
            # release it actually selected, not the absence of a request.
            release=str(release if release is not None else genome.release),
            include_label=include_label,
            content_digest=digest,
            reference_arrays=reference_arrays,
            reference_peptides=reference_peptides,
            provenance=provenance,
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
        reference_arrays, reference_peptides, provenance, digest = _build_index(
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
            reference_arrays=reference_arrays,
            reference_peptides=reference_peptides,
            provenance=provenance,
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


def _build_index(records, peptide_lengths, *, extra_digest_lines=()):
    """Build per-length reference arrays and a provenance index.

    ``records`` yields ``(gene_id, transcript_id, protein_id, sequence)`` or
    ``(gene_id, transcript_id, protein_id, sequence, base_offset)``.

    Returns (reference_arrays, reference_peptides, provenance, digest) where:
    - ``reference_arrays[L]`` is an ``(M_L, L)`` int8 NumPy array.
    - ``reference_peptides[L]`` is a list of peptide strings aligned to
      the rows of ``reference_arrays[L]``.
    - ``provenance[peptide]`` is a list of
      ``(gene_id, transcript_id, offset)`` tuples — one entry per
      occurrence, so paralogs / repeats all contribute.
    - ``digest`` is 12 hex characters of SHA-256 over exactly what the
      index is built from: each record's gene id, transcript id and
      sequence (plus base offset when nonzero), in order (order decides
      ties between equally near peptides), then any extra metadata lines
      and the lengths actually indexed.
    """
    content = hashlib.sha256()
    peptide_lengths = sorted(set(peptide_lengths))
    # Dedupe peptides per length while accumulating provenance.
    peptides_by_length: Dict[int, Dict[str, None]] = {
        L: {} for L in peptide_lengths
    }
    provenance: Dict[str, List[Tuple[str, str, int]]] = defaultdict(list)

    for record in records:
        if len(record) == 5:
            gene_id, transcript_id, _protein_id, seq, base_offset = record
        else:
            gene_id, transcript_id, _protein_id, seq = record
            base_offset = 0
        # Normalize soft-masked / lowercase protein residues to uppercase so
        # _reference_peptides, _reference_set, and _reference_arrays agree.
        seq = str(seq).upper()
        gene_key = sys.intern(gene_id) if isinstance(gene_id, str) else gene_id
        tx_key = sys.intern(transcript_id) if isinstance(transcript_id, str) else transcript_id
        digest_item = (
            [gene_id, transcript_id, seq]
            if base_offset == 0
            else [gene_id, transcript_id, seq, base_offset]
        )
        content.update(
            (json.dumps(digest_item, default=repr) + "\n").encode()
        )
        for L in peptide_lengths:
            if L > len(seq):
                continue
            pep_bucket = peptides_by_length[L]
            for offset in range(len(seq) - L + 1):
                pep = seq[offset:offset + L]
                pep_bucket[pep] = None
                provenance[pep].append((gene_key, tx_key, base_offset + offset))

    for line in extra_digest_lines:
        content.update((line + "\n").encode())

    reference_peptides: Dict[int, List[str]] = {}
    reference_arrays: Dict[int, np.ndarray] = {}
    for L, pep_dict in peptides_by_length.items():
        peps = list(pep_dict.keys())
        if not peps:
            # A requested length no source sequence was long enough to
            # yield. Recording an empty bucket would make
            # ``peptide_lengths`` claim a coverage the proteome does not
            # have, and makes "no bucket" and "empty bucket" two
            # different answers to one question.
            continue
        reference_peptides[L] = peps
        reference_arrays[L] = encode_amino_acids(peps, L)

    logging.info(
        "SelfProteome index: %d distinct peptides across lengths %s",
        sum(len(v) for v in reference_peptides.values()),
        peptide_lengths,
    )
    # A requested length with no bucket is not part of what was indexed.
    content.update(f"lengths:{sorted(reference_arrays)}".encode())
    digest = content.hexdigest()[:12]
    return reference_arrays, reference_peptides, dict(provenance), digest
