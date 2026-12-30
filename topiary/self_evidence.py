"""Bounded self-sequence searches and supplied presentation evidence."""

from copy import deepcopy
import hashlib
import json
import math
from collections import defaultdict

from .alleles import _canonical_allele_or_missing
import numpy as np
import pandas as pd

from .amino_acids import AA21_AMINO_ACIDS, encode_amino_acids
from .ranking import is_stated, row_mhc_dependence
from .result import TopiaryResult
from .serialization import normalize_python_types


_VALID_ORIGIN_ROLES = frozenset({"exclude", "review", "allow"})
_DEFAULT_IN_SCOPE_ROLES = frozenset({"exclude", "review"})


def _match_self_peptides(reference, peptides, *, max_mismatches=0, max_edits=None, alleles=None,
                         excluded_gene_ids=(), in_scope_roles=None, observations=None, predictions=None,
                         _prevalidated_predictions=None):
    """Internal implementation for :meth:`SelfProteome.match_candidates`.

    Parameters
    ----------
    reference : SelfProteome
        The explicit corpus searched. Use an unfiltered corpus plus
        ``excluded_gene_ids`` to retain both CTA and non-CTA origins of shared
        peptides. A filtered corpus cannot recover omitted origins.
    peptides : iterable of str
        Query sequences, retaining order and duplicates via ``query_index``.
    max_mismatches : int
        Nonnegative same-length Hamming radius; zero means exact matching.
        Indels and TCR recognition are not evaluated. Reference comparisons
        are chunked, without a query-by-whole-proteome distance matrix.
    max_edits : int or None
        Opt into a bounded Levenshtein search across lengths L-radius through
        L+radius, allowing substitutions, insertions and deletions. Cannot be
        combined with a nonzero max_mismatches. Every requested positive length
        must be indexed for complete search coverage. Larger radii cost more;
        reference comparisons are chunked. No TCR-position weights are applied.
    alleles : iterable of str or None, optional
        One allele per query, parsed with mhcgnomes. Missing alleles remain
        unknown; no genotype is borrowed from predictions or other queries.
    excluded_gene_ids : iterable of str
        Caller-resolved reference exclusions, for example from oncoref. These
        mark origins out of scope but never discard them. Topiary owns no CTA
        membership or tissue-reference catalog.
    in_scope_roles : iterable of str or None, optional
        For references carrying per-origin ``oncoref`` roles (such as
        :meth:`SelfProteome.from_oncoref_bundle`), which origin roles count as
        ``self_in_scope=True``. Defaults to ``("exclude", "review")`` so both
        ``Unsafe`` (``exclude``) and ``Other:review`` holds remain in scope
        while cleared ``allow`` origins stay visible with
        ``self_in_scope=False``. Passing ``in_scope_roles`` for a reference
        without origin roles raises ``ValueError``.
    observations : DataFrame or iterable of mappings, optional
        Supplied records with unique ``evidence_id``, ``peptide``, ``source``,
        ``evidence_kind`` (observed/predicted), and ``allele_assignment``
        (confirmed/predicted/unknown). Confirmed or predicted assignments need
        an ``allele``; an unresolved ``allele_set`` is not confirmed restriction.
        Optional gene_id restricts attribution to that origin. Tissue, assay,
        source version and other JSON-compatible facts survive unchanged.
    predictions : DataFrame or iterable of mappings, optional
        Long-form records with peptide, allele, kind, value,
        prediction_method_name and predictor_version. Unknown provenance stays
        unknown. All same-peptide records survive, including conflicts; only
        finite, per-allele measurements at the query allele count toward
        same-allele coverage. No prediction or model selection is run here.

    Returns
    -------
    TopiaryResult
        One row per query/matched-sequence/reference occurrence. No-hit and
        unassessed queries retain a row with a missing self peptide. Search
        status, reason and completeness are separate from observation and
        prediction coverage. ``self_in_scope`` marks non-excluded origins.
        Structured observation/prediction cells and complete search/evidence
        identity round-trip through ordinary Topiary CSV/TSV.

        Observation flags describe the supplied records, not biological
        absence. Unreported observations remain unknown. Peptide observations
        without gene attribution do not establish which matching gene produced
        them. Presentation, similarity and binding do not establish TCR
        recognition. ``no_match_in_scope`` is bounded negative search evidence,
        never a statement of no risk. Empty input returns an empty schema.
    """
    if isinstance(peptides, str):
        raise TypeError("peptides must be an iterable of sequences, not one string")
    peptides = list(peptides)
    if any(not isinstance(peptide, str) or not peptide for peptide in peptides):
        raise ValueError("Query peptides must be nonempty strings")
    if type(max_mismatches) is not int or max_mismatches < 0:
        raise ValueError("max_mismatches must be a nonnegative integer")
    if max_edits is not None and (type(max_edits) is not int or max_edits < 0):
        raise ValueError("max_edits must be a nonnegative integer or None")
    if max_edits is not None and max_mismatches != 0:
        raise ValueError("Choose max_edits or max_mismatches, not both")
    if isinstance(alleles, str):
        raise TypeError("alleles must supply one allele per query")
    alleles = [None] * len(peptides) if alleles is None else list(alleles)
    if len(alleles) != len(peptides):
        raise ValueError("alleles must supply one allele per query")
    alleles = [_canonical_allele_or_missing(value) for value in alleles]
    if isinstance(excluded_gene_ids, str):
        raise TypeError("excluded_gene_ids must be an iterable of gene IDs")
    excluded_list = sorted(set(excluded_gene_ids))
    if any(not isinstance(gene, str) or not gene for gene in excluded_list):
        raise ValueError("Excluded gene IDs must be nonempty strings")
    origin_roles = getattr(reference, "_origin_roles", None)
    if origin_roles is None:
        if in_scope_roles is not None:
            raise ValueError(
                "in_scope_roles requires a SelfProteome carrying origin roles "
                "(such as SelfProteome.from_oncoref_bundle)"
            )
        allowed_roles = None
    elif in_scope_roles is None:
        allowed_roles = _DEFAULT_IN_SCOPE_ROLES
    else:
        if isinstance(in_scope_roles, str):
            raise TypeError("in_scope_roles must be an iterable of role names, not one string")
        allowed_roles = frozenset(in_scope_roles)
        unknown_roles = allowed_roles - _VALID_ORIGIN_ROLES
        if unknown_roles:
            raise ValueError(
                f"Unknown origin roles {sorted(unknown_roles)}; "
                f"choose from {sorted(_VALID_ORIGIN_ROLES)}"
            )
    observation_records = _evidence_records(observations, observation=True)
    prediction_records = (
        _prevalidated_predictions
        if _prevalidated_predictions is not None
        else _evidence_records(predictions, observation=False)
    )
    by_observation, by_prediction = defaultdict(list), defaultdict(list)
    for row in observation_records:
        by_observation[row["peptide"]].append(row)
    for row in prediction_records:
        by_prediction[row["peptide"]].append(row)
    supported = set(AA21_AMINO_ACIDS)
    excluded = set(excluded_list)
    reference_coverage = {}
    lengths = {length for peptide in peptides for length in (
        range(max(1, len(peptide) - max_edits), len(peptide) + max_edits + 1)
        if max_edits is not None else [len(peptide)])}
    for length in sorted(lengths):
        array = reference._reference_arrays.get(length, [])
        unsupported = reference._n_unsupported(length)
        reference_coverage[str(length)] = dict(n_peptides=len(array), n_unsupported=unsupported)
    searches, rows = {}, []
    for query_index, (peptide, allele) in enumerate(zip(peptides, alleles)):
        if peptide not in searches:
            searches[peptide] = (_search_edits(reference, peptide, max_edits, supported, reference_coverage)
                                if max_edits is not None else _search(
                                    reference, peptide, max_mismatches, supported,
                                    reference_coverage[str(len(peptide))]["n_unsupported"]))
        matches, complete, reason = searches[peptide]
        status = "matched" if matches else "no_match_in_scope" if complete else "unassessed"
        origins = [(match, distance, origin) for match, distance in matches
                   for origin in reference._provenance.get(match, [(None, None, None)])]
        for match, distance, (gene, transcript, offset) in origins or [(None, None, (None, None, None))]:
            observed = [record for record in by_observation[match]
                        if record.get("gene_id") is None or record["gene_id"] == gene]
            predicted = by_prediction[match]
            same_allele = [record for record in predicted if allele is not None
                           and record["allele"] == allele and record["prediction_mhc_dependence"] == "single_allele"
                           and isinstance(record["value"], (int, float)) and not isinstance(record["value"], bool)]
            measured = [record for record in observed if record["evidence_kind"] == "observed"]
            identity = None if match is None else _digest([reference.reference_version, match, gene, transcript, offset])
            if origin_roles is not None and gene is not None:
                origin_role, record_role = origin_roles.get((gene, transcript), (None, None))
            else:
                origin_role, record_role = None, None
            if gene is None:
                in_scope = None
            elif gene in excluded:
                in_scope = False
            elif allowed_roles is not None:
                in_scope = None if origin_role is None else origin_role in allowed_roles
            else:
                in_scope = True
            rows.append(dict(
                query_index=query_index, peptide=peptide, peptide_length=len(peptide), allele=allele,
                self_match_id=identity, self_peptide=match,
                self_edit_distance=distance,
                self_mismatches=(sum(a != b for a, b in zip(peptide, match))
                                 if match is not None and len(peptide) == len(match) else None),
                self_gene_id=gene, self_transcript_id=transcript, self_reference_offset=offset,
                self_origin_role=origin_role, self_record_role=record_role,
                self_in_scope=in_scope,
                self_reference_version=reference.reference_version,
                self_search_status=status, self_search_complete=complete, self_search_reason=reason,
                self_observation_status="not_supplied" if observations is None else "reported" if observed else "not_reported",
                self_observed=bool(measured) if observed else None,
                self_observed_confirmed_same_allele=(any(record["allele_assignment"] == "confirmed"
                    and record.get("allele") == allele for record in measured) if observed and allele else None),
                self_observed_predicted_same_allele=(any(record["allele_assignment"] == "predicted"
                    and record.get("allele") == allele for record in measured) if observed and allele else None),
                self_prediction_status=("not_supplied" if predictions is None else "query_allele_unknown"
                                        if allele is None else "reported_for_allele" if same_allele else "not_reported_for_allele"),
                self_observations=observed, self_predictions=predicted, self_same_allele_predictions=same_allele,
            ))
    columns = ["query_index", "peptide", "peptide_length", "allele", "self_match_id", "self_peptide", "self_mismatches",
               "self_edit_distance",
               "self_gene_id", "self_transcript_id", "self_reference_offset",
               "self_origin_role", "self_record_role", "self_in_scope",
               "self_reference_version", "self_search_status", "self_search_complete", "self_search_reason",
               "self_observation_status", "self_observed", "self_observed_confirmed_same_allele",
               "self_observed_predicted_same_allele", "self_prediction_status", "self_observations",
               "self_predictions", "self_same_allele_predictions"]
    scope = dict(reference_version=reference.reference_version,
                 search="bounded_levenshtein" if max_edits is not None else "same_length_hamming",
                 reference_coverage=reference_coverage,
                 max_mismatches=max_mismatches if max_edits is None else None,
                 max_edits=max_edits, include_indels=max_edits is not None, excluded_gene_ids=sorted(excluded),
                 in_scope_roles=None if allowed_roles is None else sorted(allowed_roles),
                 bundle_metadata=getattr(reference, "bundle_metadata", None),
                 observation_input="not_supplied" if observations is None else "supplied",
                 observation_sha256=_digest(observation_records), prediction_input="not_supplied"
                 if predictions is None else "supplied", prediction_sha256=_digest(prediction_records))
    return TopiaryResult(pd.DataFrame(rows, columns=columns), extra={"self_search": scope})


def self_matches_in_windows(windows, reference, *, peptide_lengths, alleles=None,
                            excluded_gene_ids=(), in_scope_roles=None, observations=None, predictions=None):
    """Find exact reference peptides at every requested position in windows.

    Parameters
    ----------
    windows : mapping of str to str
        Window ID to complete proposed sequence. IDs and sequences must be
        nonempty strings. Repeated peptides and every source offset survive.
    reference : SelfProteome
        Corpus passed to :meth:`SelfProteome.match_candidates` without further filtering.
    peptide_lengths : iterable of int
        Explicit positive lengths to enumerate. Missing reference lengths
        remain unassessed; they are never silently removed from the request.
    alleles : mapping of str to iterable of str, optional
        Explicit alleles for each window. An absent/empty entry produces
        unknown allele context; another window's genotype is never borrowed.
    excluded_gene_ids, observations, predictions
        Passed to :meth:`SelfProteome.match_candidates` with its evidence semantics.

    Returns
    -------
    TopiaryResult
        Exact-match evidence with window_id, window_sequence and zero-based
        peptide_offset. The peptide columns denote window occurrences, not
        administered molecules for a cleavage model. Metadata also records
        requested window/length combinations too short to contain a peptide.
        Empty windows input returns an empty schema. No predictor runs and no
        window is chosen, trimmed or declared safe by this function.
    """
    windows = dict(windows)
    lengths = list(peptide_lengths)
    if not lengths or any(type(length) is not int or length <= 0 for length in lengths):
        raise ValueError("peptide_lengths must contain positive integers")
    lengths = sorted(set(lengths))
    alleles = {} if alleles is None else dict(alleles)
    if set(alleles) - set(windows):
        raise ValueError("Alleles name an unknown window")
    queries, coverage = [], []
    for name, sequence in windows.items():
        if not isinstance(name, str) or not name or not isinstance(sequence, str) or not sequence:
            raise ValueError("Window IDs and sequences must be nonempty strings")
        named = alleles.get(name, ())
        if isinstance(named, str):
            raise TypeError("Window alleles must be an iterable, not one string")
        genotype = list(dict.fromkeys(_canonical_allele_or_missing(allele) for allele in named)) or [None]
        for length in lengths:
            count = max(0, len(sequence) - length + 1)
            coverage.append(dict(window_id=name, peptide_length=length, n_occurrences=count,
                                 reason=None if count else "window_shorter_than_peptide_length"))
            for offset in range(count):
                for allele in genotype:
                    queries.append(dict(window_id=name, window_sequence=sequence, peptide_offset=offset,
                                        peptide=sequence[offset:offset + length], allele=allele))
    result = _match_self_peptides(reference, [row["peptide"] for row in queries],
                                  alleles=[row["allele"] for row in queries], excluded_gene_ids=excluded_gene_ids,
                                  in_scope_roles=in_scope_roles, observations=observations, predictions=predictions)
    frame = result.df.copy()
    for column in ("window_id", "window_sequence", "peptide_offset"):
        frame[column] = [queries[index][column] for index in frame.query_index]
    return TopiaryResult(frame, extra={**result.extra, "self_window_coverage": coverage})


_BINDING_ATTACH_COLUMNS = (
    "self_query_prediction_status",
    "self_prediction_complete",
    *(
        f"{prefix}_{suffix}"
        for prefix in ("self_mimic", "self_strongest_nearby")
        for suffix in (
            "candidates", "complete", "status", "peptide", "edit_distance",
            "value", "score", "percentile_rank", "value_unit",
        )
    ),
)

_ATTACH_BASE_COLUMNS = (
    "self_reference_version",
    "self_search_status",
    "self_search_complete",
    "self_search_reason",
    "self_in_scope_match_count",
    "self_nearest_in_scope_edit_distance",
    "self_in_scope_roles",
    "self_has_unsafe_match",
    "self_has_review_match",
    "self_observation_status",
    "self_has_observed_match",
    "self_has_observed_confirmed_same_allele",
    "self_has_observed_predicted_same_allele",
    "self_nearest_candidates",
)


def _clean_scalar(value):
    return None if pd.api.types.is_scalar(value) and pd.isna(value) else value


def _summarize_self_evidence(self_evidence):
    """Aggregate match-level or binding-aware self evidence per (peptide, allele)."""
    ev_df = self_evidence.df
    if not ev_df.columns.is_unique:
        raise ValueError("self_evidence has duplicate column names")
    if "self_search" not in self_evidence.extra or not isinstance(self_evidence.extra["self_search"], dict):
        raise ValueError(
            "self_evidence must be a TopiaryResult produced by "
            "SelfProteome.match_candidates, self_matches_in_windows, or "
            "SelfProteome.binding_evidence"
        )
    is_binding = "self_nearest_candidates" in ev_df.columns
    if is_binding:
        required = {"query_index", "peptide", "allele", "self_reference_version",
                    "self_search_complete", "self_search_reason", "self_nearest_candidates",
                    *_BINDING_ATTACH_COLUMNS}
    else:
        required = {"query_index", "peptide", "allele", "self_reference_version",
                    "self_peptide", "self_edit_distance", "self_in_scope",
                    "self_search_status", "self_search_complete", "self_search_reason",
                    "self_observation_status", "self_observed",
                    "self_observed_confirmed_same_allele", "self_observed_predicted_same_allele"}
    missing = required - set(ev_df.columns)
    if missing:
        raise ValueError(f"self_evidence is missing required columns: {sorted(missing)}")

    search_meta = self_evidence.extra["self_search"]
    obs_supplied = search_meta.get("observation_input") == "supplied"
    has_origin_roles = search_meta.get("in_scope_roles") is not None
    out_columns = (
        (*_ATTACH_BASE_COLUMNS, *_BINDING_ATTACH_COLUMNS)
        if is_binding
        else _ATTACH_BASE_COLUMNS
    )

    by_key = {}
    digests = {}
    if not ev_df.empty:
        # query_index starts at zero in each batch. Preserve distinct
        # occurrences, but never pool different peptides or alleles.
        if ev_df["query_index"].isna().any():
            raise ValueError("self_evidence contains a missing query_index")
        if not ev_df["peptide"].map(lambda p: isinstance(p, str) and bool(p)).all():
            raise ValueError("self_evidence contains a missing peptide key")
        alleles = ev_df["allele"].map(_canonical_allele_or_missing)
        shared = ["self_reference_version", "self_search_complete", "self_search_reason"]
        if not is_binding:
            shared.append("self_search_status")
        for (_, peptide, raw_allele), group in ev_df.groupby(
            ["query_index", "peptide", alleles], sort=False, dropna=False,
        ):
            allele = _clean_scalar(raw_allele)
            first = group.iloc[0]
            if len(group) > 1:
                if is_binding or any(group[col].nunique(dropna=False) > 1 for col in shared):
                    raise ValueError(f"Conflicting self_evidence rows for {(peptide, allele)!r}")
            if _clean_scalar(first["self_reference_version"]) != search_meta.get("reference_version"):
                raise ValueError("Conflicting self_evidence reference version")
            if is_binding:
                candidates = list(first["self_nearest_candidates"] or ())
            else:
                candidates = []
                for row in group.to_dict("records"):
                    if not is_stated(row["self_peptide"]):
                        continue
                    candidates.append(
                        {
                            key: _clean_scalar(value)
                            for key, value in row.items()
                            if key.startswith("self_")
                        }
                    )
            search_complete = bool(first["self_search_complete"])
            search_reason = _clean_scalar(first["self_search_reason"])
            search_status = (
                ("matched" if candidates else "no_match_in_scope" if search_complete else "unassessed")
                if is_binding
                else _clean_scalar(first["self_search_status"])
            )
            in_scope = [c for c in candidates if c.get("self_in_scope") is True]
            distances = [
                c["self_edit_distance"]
                for c in in_scope
                if c.get("self_edit_distance") is not None
            ]
            roles = sorted({
                c["self_origin_role"]
                for c in in_scope
                if c.get("self_origin_role") is not None
            })
            has_unsafe = (
                True if "exclude" in roles
                else (False if has_origin_roles and search_complete else None)
            )
            has_review = (
                True if "review" in roles
                else (False if has_origin_roles and search_complete else None)
            )
            reported = [
                c for c in in_scope
                if c.get("self_observation_status") == "reported"
            ]
            obs_status = (
                "not_supplied" if not obs_supplied
                else ("reported" if reported else "not_reported")
            )
            has_observed = (
                True if any(c.get("self_observed") is True for c in reported)
                else (False if reported else None)
            )
            has_confirmed_same = (
                None if allele is None
                else (
                    True if any(c.get("self_observed_confirmed_same_allele") is True for c in reported)
                    else (False if reported else None)
                )
            )
            has_predicted_same = (
                None if allele is None
                else (
                    True if any(c.get("self_observed_predicted_same_allele") is True for c in reported)
                    else (False if reported else None)
                )
            )
            summary = {
                "self_reference_version": _clean_scalar(first["self_reference_version"]),
                "self_search_status": search_status,
                "self_search_complete": search_complete,
                "self_search_reason": search_reason,
                "self_in_scope_match_count": len(in_scope),
                "self_nearest_in_scope_edit_distance": min(distances) if distances else None,
                "self_in_scope_roles": roles,
                "self_has_unsafe_match": has_unsafe,
                "self_has_review_match": has_review,
                "self_observation_status": obs_status,
                "self_has_observed_match": has_observed,
                "self_has_observed_confirmed_same_allele": has_confirmed_same,
                "self_has_observed_predicted_same_allele": has_predicted_same,
                "self_nearest_candidates": candidates,
            }
            if is_binding:
                for col in _BINDING_ATTACH_COLUMNS:
                    summary[col] = _clean_scalar(first[col])

            key = (peptide, allele)
            summary_digest = _digest(normalize_python_types(summary))
            if key in digests:
                if digests[key] != summary_digest:
                    raise ValueError(
                        f"Conflicting self_evidence entries for key {key!r}"
                    )
            else:
                digests[key] = summary_digest
                by_key[key] = summary

    return by_key, out_columns, is_binding


def _attach_self_evidence(result: TopiaryResult, self_evidence: TopiaryResult) -> TopiaryResult:
    """Internal implementation for :meth:`TopiaryResult.attach_self_evidence`.

    Joins per-``(peptide, allele)`` summaries from
    :meth:`SelfProteome.match_candidates`, :func:`self_matches_in_windows`, or
    :meth:`SelfProteome.binding_evidence` onto ``result`` without altering row
    order, existing predictions, or legacy ``self_nearest_*`` columns (#224).

    Unmatched prediction rows (including alleles not evaluated in
    ``self_evidence``) receive missing values, never fabricated zeros or
    borrowed measurements from another allele. When ``self_evidence`` is
    purely allele-agnostic (every query had ``allele=None``), sequence-level
    summaries join by ``peptide`` while allele-specific presentation flags
    remain ``None`` (unknown).

    Independent presentation-tier flags
    (``self_has_observed_confirmed_same_allele``,
    ``self_has_observed_predicted_same_allele``, ``self_has_observed_match``)
    and ``oncoref`` role flags (``self_has_unsafe_match``,
    ``self_has_review_match``, ``self_in_scope_roles``) preserve unreported
    observations and incomplete searches as ``None`` (unknown) rather than
    fabricating absence of risk. Every candidate origin and observation record
    remains accessible in ``self_nearest_candidates``.

    Parameters
    ----------
    result : TopiaryResult
        Prediction table in long or wide form with a ``peptide`` column.
    self_evidence : TopiaryResult
        Output of :meth:`SelfProteome.match_candidates`,
        :func:`self_matches_in_windows`, or
        :meth:`SelfProteome.binding_evidence`.

    Returns
    -------
    TopiaryResult
        New result with summary columns attached and ``self_search`` (plus
        ``self_binding`` when present) recorded in ``result.extra``.
    """
    if not isinstance(result, TopiaryResult):
        raise TypeError("result must be a TopiaryResult")
    if not isinstance(self_evidence, TopiaryResult):
        raise TypeError("self_evidence must be a TopiaryResult")
    frame = result.df
    if not frame.columns.is_unique:
        raise ValueError("result has duplicate column names")
    if "peptide" not in frame.columns:
        raise ValueError("result lacks required join column 'peptide'")

    by_key, out_columns, is_binding = _summarize_self_evidence(self_evidence)
    collisions = set(out_columns) & set(frame.columns)
    if collisions:
        raise ValueError(f"Self-evidence columns already exist on result: {sorted(collisions)}")

    allele_agnostic = bool(by_key) and all(allele is None for _pep, allele in by_key)
    has_allele = "allele" in frame.columns
    peptides = frame["peptide"].tolist()
    alleles = (
        [_canonical_allele_or_missing(_clean_scalar(a)) for a in frame["allele"].tolist()]
        if has_allele
        else [None] * len(frame)
    )

    attached_rows = []
    for pep, allele in zip(peptides, alleles):
        pep_clean = _clean_scalar(pep)
        matched = by_key.get((pep_clean, allele))
        if matched is None and allele_agnostic:
            matched = by_key.get((pep_clean, None))
        if matched is None:
            attached_rows.append({col: None for col in out_columns})
        else:
            attached_rows.append(deepcopy(matched))

    merged = frame.copy()
    if frame.empty:
        for col in out_columns:
            merged[col] = pd.Series(dtype=object, index=frame.index)
    else:
        added = pd.DataFrame(attached_rows, columns=list(out_columns), index=frame.index)
        for col in out_columns:
            merged[col] = added[col]
    merged.attrs = deepcopy(frame.attrs)

    metadata = deepcopy(result.metadata)
    metadata.extra["self_search"] = deepcopy(self_evidence.extra["self_search"])
    if is_binding and "self_binding" in self_evidence.extra:
        metadata.extra["self_binding"] = deepcopy(self_evidence.extra["self_binding"])
    return TopiaryResult(
        merged,
        metadata=metadata,
        filter_by_ast=result.filter_by_ast,
        sort_by_ast=result.sort_by_ast,
    )


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _evidence_records(data, *, observation):
    if data is None:
        return []
    frame = pd.DataFrame(data).copy()
    if not frame.columns.is_unique:
        raise ValueError("Evidence columns must be unique")
    if frame.empty:
        return []
    required = {"peptide", "evidence_id", "source", "evidence_kind", "allele_assignment"} if observation else {
        "peptide", "allele", "kind", "value", "prediction_method_name", "predictor_version"}
    if required - set(frame):
        raise ValueError(f"Missing self evidence columns: {sorted(required - set(frame))}")
    records = []
    for raw in frame.to_dict("records"):
        row = {key: None if pd.api.types.is_scalar(value) and pd.isna(value) else normalize_python_types(value)
               for key, value in raw.items()}
        if not isinstance(row["peptide"], str) or not row["peptide"]:
            raise ValueError("Evidence peptide must be a nonempty string")
        row["allele"] = _canonical_allele_or_missing(row.get("allele"))
        if row.get("allele_set"):
            from .ranking import format_allele_set, split_allele_set
            row["allele_set"] = format_allele_set(
                _canonical_allele_or_missing(name) for name in split_allele_set(row["allele_set"])
            )
        if observation:
            if any(not isinstance(row[key], str) or not row[key] for key in ("evidence_id", "source")):
                raise ValueError("Observation evidence_id and source must be nonempty strings")
            if row["evidence_kind"] not in {"observed", "predicted"} or row["allele_assignment"] not in {"confirmed", "predicted", "unknown"}:
                raise ValueError("Unknown observation evidence kind or allele assignment")
            if row["allele_assignment"] != "unknown" and not row["allele"]:
                raise ValueError("An assigned observation allele must be supplied explicitly")
        else:
            for metric_key in ("value", "score", "percentile_rank"):
                metric_val = row.get(metric_key)
                if isinstance(metric_val, float) and not math.isfinite(metric_val):
                    row[metric_key] = None
            dependence = row.get("prediction_mhc_dependence")
            if not dependence:
                dependence = row_mhc_dependence(
                    row["kind"],
                    allele=row.get("allele"),
                    allele_set=row.get("allele_set"),
                    has_allele_field="allele" in row,
                )
            if dependence not in {"single_allele", "haplotype", "none"}:
                raise ValueError("Unknown prediction MHC dependence")
            row["prediction_mhc_dependence"] = dependence
        _digest(row)  # Reject non-JSON facts rather than silently stringifying them.
        records.append(row)
    if observation and len({row["evidence_id"] for row in records}) != len(records):
        raise ValueError("Observation evidence_id must be unique")
    return records


def _levenshtein_chunk(chunk: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Compute exact Levenshtein distances from *query* to every row of *chunk*."""
    length = chunk.shape[1]
    previous = np.broadcast_to(np.arange(length + 1), (len(chunk), length + 1)).copy()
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


def _search(reference, peptide, radius, supported, unsupported):
    if not set(peptide) <= supported:
        return [], False, "query_sequence_unsupported"
    length = len(peptide)
    candidates = reference._reference_peptides.get(length, [])
    if not candidates:
        return [], False, "reference_length_unavailable"
    complete, reason = not unsupported, "unsupported_reference_sequences" if unsupported else None
    if radius == 0:
        # Exact matching requires no sequence-model assumption or distance matrix.
        return ([(peptide, 0)] if peptide in reference._reference_set(length) else []), complete, reason
    if radius == 1 and len(candidates) > 512:
        # Exact 1-substitution neighborhood lookup: O(L * 21) hash probes
        # preserving reference insertion order (#983).
        index_map = reference._reference_index_map(length)
        hits: list[tuple[int, str, int]] = []
        pos0 = index_map.get(peptide)
        if pos0 is not None:
            hits.append((pos0, peptide, 0))
        for i, orig_aa in enumerate(peptide):
            prefix = peptide[:i]
            suffix = peptide[i + 1:]
            for aa in AA21_AMINO_ACIDS:
                if aa == orig_aa:
                    continue
                cand = prefix + aa + suffix
                pos = index_map.get(cand)
                if pos is not None:
                    hits.append((pos, cand, 1))
        hits.sort(key=lambda item: item[0])
        return [(cand, dist) for _, cand, dist in hits], complete, reason
    query = encode_amino_acids([peptide], length)[0]
    array = reference._reference_arrays[length]
    if radius >= 2 and len(candidates) > 4096 and length // (radius + 1) >= 2:
        # Exact pigeonhole seed index: at least one of (radius + 1) disjoint
        # blocks must match identically (#983).
        spans, tables = reference._hamming_seed_index(length, radius)
        cand_indices_set: set[int] = set()
        for (s, e), table in zip(spans, tables, strict=True):
            bucket = table.get(peptide[s:e])
            if bucket:
                cand_indices_set.update(bucket)
        if not cand_indices_set:
            return [], complete, reason
        cand_indices = sorted(cand_indices_set)
        matches = []
        for start in range(0, len(cand_indices), 65536):
            batch = cand_indices[start:start + 65536]
            sub = array[batch]
            distances = (sub != query).sum(axis=1)
            for local_idx in np.flatnonzero(distances <= radius):
                candidate = candidates[batch[int(local_idx)]]
                if set(candidate) <= supported:
                    matches.append((candidate, int(distances[local_idx])))
        return matches, complete, reason
    matches = []
    for start in range(0, len(array), 65536):
        distances = (array[start:start + 65536] != query).sum(axis=1)
        for index in np.flatnonzero(distances <= radius):
            candidate = candidates[start + int(index)]
            if not set(candidate) <= supported:
                continue
            matches.append((candidate, int(distances[index])))
    return matches, complete, reason


def _search_edits(reference, peptide, radius, supported, coverage):
    if not set(peptide) <= supported:
        return [], False, "query_sequence_unsupported"
    q_len = len(peptide)
    matches, reasons = [], set()
    if radius == 0:
        facts = coverage[str(q_len)]
        if not facts["n_peptides"]:
            return [], False, "reference_length_unavailable"
        if facts["n_unsupported"]:
            reasons.add("unsupported_reference_sequences")
        if peptide in reference._reference_set(q_len):
            matches.append((peptide, 0))
        return matches, not reasons, ";".join(sorted(reasons)) or None

    if radius == 1:
        # Exact 1-edit neighborhood lookup across lengths L-1, L, L+1 in
        # ascending length and reference insertion order (#983).
        for length in range(max(1, q_len - 1), q_len + 2):
            facts = coverage[str(length)]
            if not facts["n_peptides"]:
                reasons.add("reference_length_unavailable")
                continue
            if facts["n_unsupported"]:
                reasons.add("unsupported_reference_sequences")
            index_map = reference._reference_index_map(length)
            hits: dict[int, tuple[str, int]] = {}
            if length == q_len - 1:
                for i in range(q_len):
                    cand = peptide[:i] + peptide[i + 1:]
                    pos = index_map.get(cand)
                    if pos is not None and pos not in hits:
                        hits[pos] = (cand, 1)
            elif length == q_len:
                pos0 = index_map.get(peptide)
                if pos0 is not None:
                    hits[pos0] = (peptide, 0)
                for i, orig_aa in enumerate(peptide):
                    prefix = peptide[:i]
                    suffix = peptide[i + 1:]
                    for aa in AA21_AMINO_ACIDS:
                        if aa == orig_aa:
                            continue
                        cand = prefix + aa + suffix
                        pos = index_map.get(cand)
                        if pos is not None and pos not in hits:
                            hits[pos] = (cand, 1)
            else:  # length == q_len + 1
                for i in range(q_len + 1):
                    prefix = peptide[:i]
                    suffix = peptide[i:]
                    for aa in AA21_AMINO_ACIDS:
                        cand = prefix + aa + suffix
                        pos = index_map.get(cand)
                        if pos is not None and pos not in hits:
                            hits[pos] = (cand, 1)
            for pos in sorted(hits):
                matches.append(hits[pos])
        return matches, not reasons, ";".join(sorted(reasons)) or None

    query = encode_amino_acids([peptide], q_len)[0]
    k_seed = q_len // (radius + 1)
    query_seeds = (
        [peptide[i * k_seed:(i + 1) * k_seed] for i in range(radius + 1)]
        if k_seed >= 2
        else []
    )
    for length in range(max(1, q_len - radius), q_len + radius + 1):
        facts = coverage[str(length)]
        if not facts["n_peptides"]:
            reasons.add("reference_length_unavailable")
            continue
        if facts["n_unsupported"]:
            reasons.add("unsupported_reference_sequences")
        array = reference._reference_arrays[length]
        candidates = reference._reference_peptides[length]
        if query_seeds and len(candidates) > 4096 and length >= k_seed:
            # Exact pigeonhole k-mer seed index: any string within edit
            # distance <= radius must contain >= 1 disjoint k-mer of query (#983).
            kmer_table = reference._kmer_seed_index(length, k_seed)
            cand_indices_set: set[int] = set()
            for seed in query_seeds:
                bucket = kmer_table.get(seed)
                if bucket:
                    cand_indices_set.update(bucket)
            if not cand_indices_set:
                continue
            cand_indices = sorted(cand_indices_set)
            for start in range(0, len(cand_indices), 65536):
                batch = cand_indices[start:start + 65536]
                distances = _levenshtein_chunk(array[batch], query)
                for local_idx in np.flatnonzero(distances <= radius):
                    candidate = candidates[batch[int(local_idx)]]
                    if set(candidate) <= supported:
                        matches.append((candidate, int(distances[local_idx])))
            continue
        for start in range(0, len(array), 65536):
            chunk = array[start:start + 65536]
            distances = _levenshtein_chunk(chunk, query)
            for index in np.flatnonzero(distances <= radius):
                candidate = candidates[start + int(index)]
                if set(candidate) <= supported:
                    matches.append((candidate, int(distances[index])))
    return matches, not reasons, ";".join(sorted(reasons)) or None
