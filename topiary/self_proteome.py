"""SelfProteome — reference protein corpus for cross-reactivity analysis.

Holds a species-tagged, ``include=``-filtered protein set indexed by
peptide length.  Answers per-query nearest-neighbor lookups: "given
this mutant peptide, what's the most similar peptide in healthy self?"

Include modes
-------------
- ``"all"``: no filter, whole Ensembl proteome (any pyensembl-supported
  species).
- ``"non_cta"`` (default for human): remove cancer-testis-antigen genes.
  oncoref is the single authority (``cta_source="oncoref"`` is the human
  default, with ``"pirlygenes"`` and ``"tsarina"`` aliased to it), so all
  three select the same ``oncoref.cta_selection`` table, and ``cta_tier=``
  chooses which membership counts as a CTA.
  Non-human species require an explicit ``cta_source=`` set or callable —
  oncoref's table is human-only today.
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
from collections import defaultdict
from importlib.metadata import PackageNotFoundError, version as package_version
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd

from .inputs import iter_fasta_records

from .amino_acids import (
    AMINO_ACIDS,
    blosum62_distance_matrix,
    encode_amino_acids,
)


# ---------------------------------------------------------------------------
# Scope resolution
# ---------------------------------------------------------------------------


# Species → per-scope defaults.  Only human is populated today; other
# species raise a clear error when asked to default rather than silently
# returning unfiltered data.
_SPECIES_DEFAULTS: Dict[str, Dict[str, str]] = {
    "human": {
        "cta_source": "oncoref",
    },
}


def _resolve_cta_gene_ids(
    species: str, cta_source, cta_tier: str = "default",
) -> Union[Set[str], Callable]:
    """Produce either a set of CTA gene IDs or a callable filter.

    Named sources and tiers are resolved by :func:`topiary.cta_gene_ids`, the
    one implementation of "which genes count as cancer-testis antigens" -- the
    exclusion sources in :mod:`topiary.sources` read the same function, so the
    two cannot drift apart. When ``cta_source`` is ``None`` the species
    default is consulted; unregistered species raise.
    """
    if cta_source is None:
        defaults = _SPECIES_DEFAULTS.get(species, {})
        cta_source = defaults.get("cta_source")
        if cta_source is None:
            raise ValueError(
                f"include='non_cta' needs a CTA source for "
                f"species={species!r}; no default registered.  Pass "
                f"cta_source=<set or callable> explicitly, or use "
                f"include='all'."
            )

    if callable(cta_source):
        return cta_source
    if isinstance(cta_source, (set, frozenset)):
        return set(cta_source)
    from topiary.sources import cta_gene_ids
    return cta_gene_ids(cta_source, cta_tier, species)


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
    ):
        self.source = source
        self.species = species
        self.release = release
        self.include_label = include_label
        self.content_digest = content_digest
        self._reference_arrays = reference_arrays
        self._reference_peptides = reference_peptides
        self._provenance = provenance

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
                         excluded_gene_ids=(), observations=None, predictions=None):
        """Return all bounded self matches with origins and supplied evidence.

        Parameters
        ----------
        peptides : iterable of str
            Query sequences, preserving order and repeats.
        max_mismatches : int
            Nonnegative same-length Hamming radius. Defaults to exact matches.
        max_edits : int or None
            Explicit Levenshtein radius, as in :func:`match_self_peptides`.
        alleles : iterable of str or None, optional
            One explicit allele per query; missing remains unknown.
        excluded_gene_ids : iterable of str
            Caller-resolved exclusions; origins survive with an out-of-scope flag.
        observations, predictions : DataFrame or iterable of mappings, optional
            Supplied evidence with the schema of :func:`topiary.match_self_peptides`.

        Returns
        -------
        TopiaryResult
            All matches, source origins, supplied evidence and coverage reasons,
            through the shared :func:`topiary.match_self_peptides` implementation.
            Empty input returns an empty schema. A missing match never establishes
            absence of risk. Structured evidence survives ordinary CSV/TSV IO.
        """
        from .self_evidence import match_self_peptides
        return match_self_peptides(
            self, peptides, max_mismatches=max_mismatches, max_edits=max_edits, alleles=alleles,
            excluded_gene_ids=excluded_gene_ids, observations=observations, predictions=predictions)

    def binding_evidence(self, peptides, **options):
        """Return binding-conditioned self evidence through the shared API.

        Parameters
        ----------
        peptides : iterable of str
            Query sequences, preserving order and repeats.
        **options
            Explicit alleles, supplied predictions, model/version/endpoint,
            metric and bounded search arguments accepted by
            :func:`topiary.binding_aware_self_evidence`.

        Returns
        -------
        TopiaryResult
            The shared function's all-origin candidate lists, tied axes and
            separate search/prediction completeness. No model is run and no
            tissue presentation or TCR recognition is inferred.
        """
        from .self_binding import binding_aware_self_evidence
        return binding_aware_self_evidence(self, peptides, **options)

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
        fast (~200 lookups per 9-mer) but not exhaustive. ``match_candidates``
        exposes all candidates within a same-length Hamming radius; it does
        not enumerate indels.
        """
        if metric not in ("blosum62", "hamming"):
            raise ValueError(
                f"metric must be 'blosum62' or 'hamming'; got {metric!r}."
            )
        peptides = [str(p) for p in peptides]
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

        # Check 1aa indel neighbors when enabled.  An indel match
        # at edit_distance=1 beats a same-length match at edit_distance≥2.
        if include_indels:
            for idx, pep in enumerate(peptides):
                current = results[idx]
                if current is None:
                    continue
                best_edit = current.get("self_nearest_edit_distance")
                if best_edit is not None and best_edit <= 1:
                    continue
                indel_hit = self._check_indel_neighbors(pep, metric)
                if indel_hit is not None:
                    results[idx] = indel_hit

        return pd.DataFrame(results)

    def _reference_set(self, L: int) -> set:
        """Lazy-built set of reference peptide strings at length L."""
        if not hasattr(self, "_reference_sets_cache"):
            self._reference_sets_cache: Dict[int, set] = {}
        if L not in self._reference_sets_cache:
            peps = self._reference_peptides.get(L, [])
            self._reference_sets_cache[L] = set(peps)
        return self._reference_sets_cache[L]

    def _check_indel_neighbors(
        self, peptide: str, metric: str,
    ) -> Optional[dict]:
        """Check if any 1-insertion or 1-deletion neighbor of ``peptide``
        exists in the reference at lengths L±1.  Returns a result row
        for the first hit found (edit_distance=1), or ``None``.

        Deletion: remove one character at each position → L-1 length.
        Insertion: insert one of 20 AAs at each position → L+1 length.

        ~L + L×20 ≈ 200 hash-set lookups for a 9-mer.  Fast.
        """
        L = len(peptide)
        # Try deletions first (cheaper: L lookups vs L×20 for insertions)
        ref_set_del = self._reference_set(L - 1) if L > 1 else set()
        for i in range(L):
            candidate = peptide[:i] + peptide[i + 1:]
            if candidate in ref_set_del:
                return self._indel_row(
                    peptide, candidate, L - 1, "deletion", metric,
                )
        # Try insertions
        ref_set_ins = self._reference_set(L + 1)
        for i in range(L + 1):
            for aa in AMINO_ACIDS:
                candidate = peptide[:i] + aa + peptide[i:]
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
        chunk_size: int = 1000,
    ) -> None:
        ref_arr = self._reference_arrays[L]
        ref_peps = self._reference_peptides[L]
        query_peps = [pep for _, pep in items]
        query_arr = encode_amino_acids(query_peps, L)

        use_blosum = metric == "blosum62"
        blosum_distances = blosum62_distance_matrix() if use_blosum else None

        for start in range(0, len(query_arr), chunk_size):
            end = min(start + chunk_size, len(query_arr))
            q_chunk = query_arr[start:end]

            if blosum_distances is not None:
                # Sum explicit per-position distances. Canonical pairs retain
                # historical behavior; ambiguous/unknown pairs are symmetric.
                dists = blosum_distances[
                    q_chunk[:, None, :], ref_arr[None, :, :]
                ].sum(axis=2)
            else:
                # Hamming: count mismatched positions.
                dists = (
                    q_chunk[:, None, :] != ref_arr[None, :, :]
                ).sum(axis=2)

            best_idx = dists.argmin(axis=1)
            best_dist = dists[np.arange(len(q_chunk)), best_idx]

            # Also compute Hamming for the edit_distance column
            # regardless of metric (it's always useful).
            if use_blosum:
                hamming = (
                    q_chunk[:, None, :] != ref_arr[None, :, :]
                ).sum(axis=2)
                best_hamming = hamming[np.arange(len(q_chunk)), best_idx]
            else:
                best_hamming = best_dist

            for k, (orig_idx, orig_pep) in enumerate(items[start:end]):
                ref_pep = ref_peps[int(best_idx[k])]
                prov = self._provenance.get(ref_pep)
                if prov:
                    gene_id, transcript_id, offset = prov[0]
                else:
                    gene_id, transcript_id, offset = None, None, None
                row = {
                    "peptide": orig_pep,
                    "self_nearest_peptide": ref_pep,
                    "self_nearest_peptide_length": L,
                    "self_nearest_edit_distance": int(best_hamming[k]),
                    "self_nearest_gene_id": gene_id,
                    "self_nearest_transcript_id": transcript_id,
                    "self_nearest_reference_offset": offset,
                    "self_nearest_reference_version": self.reference_version,
                }
                if use_blosum:
                    row["self_nearest_blosum_distance"] = int(best_dist[k])
                results[orig_idx] = row

    # --- constructors ---

    @classmethod
    def from_peptides(
        cls,
        peptides_by_source: Dict[str, str],
        *,
        peptide_lengths: Iterable[int] = (8, 9, 10, 11),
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
        peptide_lengths: Iterable[int] = (8, 9, 10, 11),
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
        peptide_lengths: Iterable[int] = (8, 9, 10, 11),
        include: Union[str, Callable] = "non_cta",
        cta_source=None,
        cta_tier: str = "default",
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

        For ``include="non_cta"`` with ``species="human"``, the default
        ``cta_source="pirlygenes"`` needs no configuration.  Non-human
        species must pass ``cta_source=<set or callable>`` explicitly.

        ``cta_source`` also accepts ``"oncoref"``, the single authority both
        it and ``"tsarina"`` re-export, and ``cta_tier`` selects which of
        oncoref's memberships counts as a CTA: ``"default"`` (293 genes),
        ``"filtered"`` (302), ``"unfiltered"`` (390),
        ``"testis_restricted"`` (248) or ``"placental_restricted"`` (11).
        Which tier counts as self is the caller's decision, so Topiary makes
        it explicit rather than choosing beyond the canonical default.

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
            cta_tier=cta_tier,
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
    cta_tier="default", tissues=None, tissue_gene_ids=None,
    min_tissue_ntpm=1.0,
):
    """Return (include_label, gene_filter) where gene_filter takes a gene_id
    and returns True to keep."""
    if callable(include):
        return _callable_label(include), include
    if include == "all":
        return "all", lambda _gene_id: True
    if include == "non_cta":
        cta = _resolve_cta_gene_ids(species, cta_source, cta_tier)
        if callable(cta):
            return "non_cta-callable", lambda g: not cta(g)
        label = _cta_label(species, cta_source, cta, cta_tier)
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
    if species != "human":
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


def _cta_label(species, cta_source, cta_set, cta_tier="default"):
    """Compose a human-readable label for the non_cta scope.

    Every named source resolves to oncoref's table, so the label records the
    oncoref version that determines the gene set rather than the shim it was
    reached through: asking for ``"pirlygenes"``, ``"tsarina"`` or
    ``"oncoref"`` describes one proteome one way (#124). A shim version would
    move without the set moving, and -- worse -- stay still when oncoref's
    table changed underneath it. The tier appears only when it is not the
    default, so existing default labels are unchanged in shape.
    """
    if cta_source is None:
        cta_source = _SPECIES_DEFAULTS.get(species, {}).get("cta_source")
    from topiary.sources import _CTA_SOURCE_ALIASES, _CTA_SOURCES
    named = _CTA_SOURCE_ALIASES.keys() | _CTA_SOURCES.keys()
    if isinstance(cta_source, str) and cta_source in named:
        try:
            authority = f"oncoref-{package_version('oncoref')}"
        except PackageNotFoundError:
            # Reached through a shim that vendors the table without declaring
            # oncoref: name what was asked for rather than claim a version.
            authority = str(cta_source)
        tier = "" if cta_tier == "default" else f"+tier-{cta_tier}"
        return f"non_cta+cta-{authority}{tier}"
    if isinstance(cta_source, str):
        return f"non_cta+cta-{cta_source}"
    # Custom set -- hash the gene IDs for reproducibility.
    digest = hashlib.sha256(
        "\n".join(sorted(cta_set)).encode()
    ).hexdigest()[:12]
    return f"non_cta+cta-sha256:{digest}"


def _iter_ensembl_proteins(genome, gene_filter):
    """Yield ``(gene_id, transcript_id, protein_id, sequence)`` tuples for
    every protein whose gene passes ``gene_filter``."""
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


# ---------------------------------------------------------------------------
# Index construction
# ---------------------------------------------------------------------------


def _build_index(records, peptide_lengths):
    """Build per-length reference arrays and a provenance index.

    ``records`` yields ``(gene_id, transcript_id, protein_id, sequence)``.

    Returns (reference_arrays, reference_peptides, provenance, digest) where:
    - ``reference_arrays[L]`` is an ``(M_L, L)`` int8 NumPy array.
    - ``reference_peptides[L]`` is a list of peptide strings aligned to
      the rows of ``reference_arrays[L]``.
    - ``provenance[peptide]`` is a list of
      ``(gene_id, transcript_id, offset)`` tuples — one entry per
      occurrence, so paralogs / repeats all contribute.
    - ``digest`` is 12 hex characters of SHA-256 over exactly what the
      index is built from: each record's gene id, transcript id and
      sequence, in order (order decides ties between equally near
      peptides), then the lengths actually indexed.
    """
    content = hashlib.sha256()
    peptide_lengths = sorted(set(peptide_lengths))
    # Dedupe peptides per length while accumulating provenance.
    peptides_by_length: Dict[int, Dict[str, None]] = {
        L: {} for L in peptide_lengths
    }
    provenance: Dict[str, List[Tuple[str, str, int]]] = defaultdict(list)

    for gene_id, transcript_id, _protein_id, seq in records:
        content.update(
            (json.dumps([gene_id, transcript_id, seq], default=repr) + "\n").encode()
        )
        for L in peptide_lengths:
            if L > len(seq):
                continue
            for offset in range(len(seq) - L + 1):
                pep = seq[offset:offset + L]
                peptides_by_length[L][pep] = None
                provenance[pep].append((gene_id, transcript_id, offset))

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
