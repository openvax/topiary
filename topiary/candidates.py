"""Combine source observations and add explicitly requested prediction features."""

from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import re
from typing import Any

import numpy as np
import pandas as pd
from .alleles import _canonical_allele_or_missing, canonical_allele_name, derive_mhc_class
from mhctools.pred import value_unit

from ._predictor_specs import model_alleles_for_kind
from .peptide_occurrences import predict_peptide_occurrences
from .ranking import (
    apply_filter, as_dsl_node, evaluate_scores, format_allele_set, is_stated,
    mhc_dependence, split_allele_set, stated_values,
)
from .result import TopiaryResult, stack_results
from .serialization import normalize_python_types
from .wide import PREDICTION_COLUMNS, SOURCE_PREDICTION_COLUMNS, PROTEIN_SCAN_METADATA_COLUMNS, group_token


# Comparator scores vary by model/kind/allele just like the primary scores.
# Their peptides, genes and context remain observation identity; only the
# explicitly named prediction fields belong to the measurement axes.
_PREDICTION_MEASUREMENTS = PREDICTION_COLUMNS | set(PROTEIN_SCAN_METADATA_COLUMNS) | {
    f"{scope}_{field}"
    for scope in ("wt", "self", "self_nearest", "self_mimic", "self_strongest_nearby", "shuffled")
    for field in ("value", "score", "percentile_rank", "affinity",
                  "prediction_method_name", "predictor_version", "value_unit", "measurement_context")
}
_MEASUREMENT_FIELDS = (_PREDICTION_MEASUREMENTS - {"prediction_run_name"}) | {
    "allele", "allele_set", "mhc_class", "value_unit", "measurement_context",
    "peptide_input", "cache_key", "prediction_mhc_dependence",
}
_ADDED_COLUMNS = (
    "source_label", "source_row", "source_observation_id", "candidate_id",
    "candidate_sample", "candidate_allele", "candidate_mhc_class",
    "protein_sequence_id", "source_prediction_mhc_dependence", *SOURCE_PREDICTION_COLUMNS.values(),
)


def _canonical_allele_set(value) -> str:
    """Canonicalize a comma-separated allele_set string or iterable."""
    names = split_allele_set(value)
    if not names:
        return ""
    return format_allele_set(canonical_allele_name(name) for name in names)


def _identity(values):
    def encode(value):
        t = type(value)
        if value is None:
            return None
        if t is str:
            return value if is_stated(value) else None
        if t is int or t is bool:
            return str(value)
        if t is float:
            return None if math.isnan(value) else str(value)
        if t is list or t is tuple:
            return [encode(v) for v in value]
        value = normalize_python_types(value, dataclasses_as_dict=True)
        if isinstance(value, Mapping):
            return [
                [str(type(k)), str(k), encode(v)]
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            ]
        if isinstance(value, np.ndarray):
            return encode(value.tolist())
        if isinstance(value, (set, frozenset)):
            return sorted([encode(v) for v in value], key=str)
        if isinstance(value, (list, tuple)):
            return [encode(v) for v in value]
        return str(value) if is_stated(value) else None

    payload = json.dumps(encode(values), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _encode_identity_part(value):
    """Canonical hashable representation matching ``_identity`` without JSON/SHA-256."""
    t = type(value)
    if value is None:
        return None
    if t is str:
        return value if is_stated(value) else None
    if t is int or t is bool:
        return str(value)
    if t is float:
        return None if math.isnan(value) else str(value)
    if t is list or t is tuple:
        return tuple(_encode_identity_part(v) for v in value)
    value = normalize_python_types(value, dataclasses_as_dict=True)
    if isinstance(value, Mapping):
        return tuple(
            (str(type(k)), str(k), _encode_identity_part(v))
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        )
    if isinstance(value, np.ndarray):
        return _encode_identity_part(value.tolist())
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_encode_identity_part(v) for v in value), key=str))
    if isinstance(value, (list, tuple)):
        return tuple(_encode_identity_part(v) for v in value)
    return str(value) if is_stated(value) else None


def _encoded_column(series: pd.Series) -> list[Any]:
    """Encode a column with ``_encode_identity_part``, memoizing hashable scalars."""
    cache: dict[Any, Any] = {}
    out: list[Any] = []
    for val in series.tolist():
        t = type(val)
        if t is str or t is int or t is bool or val is None:
            enc = cache.get(val, _UNSET_SENTINEL)
            if enc is _UNSET_SENTINEL:
                enc = _encode_identity_part(val)
                cache[val] = enc
            out.append(enc)
        else:
            out.append(_encode_identity_part(val))
    return out


_UNSET_SENTINEL = object()


def _check_conflicting_predictions(frame, axes, value_columns, label):
    """Raise if two rows occupy the same prediction slot with different measurements."""
    if len(frame) < 2 or not value_columns:
        return
    slot_cols = [_encoded_column(frame[col]) for col in axes]
    slots = list(zip(*slot_cols))
    # Distinct slots cannot conflict; skip encoding measurements on the common path.
    if len(set(slots)) == len(slots):
        return
    slot_counts = Counter(slots)
    dup_indices = [i for i, slot in enumerate(slots) if slot_counts[slot] > 1]
    dup_frame = frame.iloc[dup_indices]
    meas_cols = [_encoded_column(dup_frame[col]) for col in value_columns]
    seen_by_slot: dict[Any, Any] = {}
    for idx, measurement in zip(dup_indices, zip(*meas_cols)):
        slot = slots[idx]
        previous = seen_by_slot.get(slot)
        if previous is None:
            seen_by_slot[slot] = measurement
        elif previous != measurement:
            raise ValueError(
                f"Source {label!r} has conflicting predictions for one observation; "
                "supply distinct source labels or prediction_run_name values"
            )


def candidate_identifier(sample, peptide, allele):
    """Return the stable sample/peptide/canonical-MHC candidate identity.

    Parameters
    ----------
    sample, peptide, allele : str or None
        Explicit sample, peptide and allele. Missing peptide or allele returns
        None: supporting evidence alone is not a pMHC candidate. Missing sample
        for a stated peptide/allele raises ValueError.

    Returns
    -------
    str or None
        The identity used by combine_sources and projected policy groups.
        Alleles are canonicalized through mhcgnomes.
    """
    allele = _canonical_allele_or_missing(allele, missing="")
    if not allele or not is_stated(peptide):
        return None
    if not is_stated(sample):
        raise ValueError("Candidate identity requires a stated sample")
    return _identity([sample, peptide, allele])


def combine_sources(sources, *, sample_name=None):
    """Combine prediction tables without running models or merging evidence.

    Parameters
    ----------
    sources : mapping of str to TopiaryResult or pandas.DataFrame
        Unique caller-chosen source labels and normalized prediction tables.
        LENS, pVACseq and Topiary results may mix long and wide forms. An
        ORF/RNA-only table supplies ``protein_sequence`` and needs no peptide,
        allele or prediction columns. Every original column is retained.
        ``protein_sequence`` means a full translated ORF/protein; contextual
        fragments in ``sequence``/``pep_context`` are not promoted to ORFs.
        ``protein_hypothesis_sequence`` also admits comparison-only translated
        windows. These have no candidate ID, and partial windows do not receive
        a full-protein identity or enter ``protein_evidence_view``.
    sample_name : str, optional
        Sample identity for rows whose ``sample_name`` is unstated. Existing
        sample names take precedence. Unlabelled nonempty input requires this
        argument: absent identity must not merge different patients silently.

    Returns
    -------
    TopiaryResult
        Long-form observations, with ``source_label`` and zero-based
        ``source_row`` identifying each normalized input row. ``candidate_id``
        links the same sample/peptide/canonical allele across sources;
        allele-free evidence has no candidate ID. ``source_observation_id``
        preserves each source/sequence/transcript/context for DSL evaluation.
        Counts and conflicting predictions are never summed or overwritten.
        ``protein_sequence_id`` links exact full protein sequences. A shared
        caller-normalized ``event_id`` may link the same variant/event across
        tools; native variant strings are not assumed equivalent.
        Original metadata is retained in ``extra['combined_sources']``.
        An empty mapping returns an empty result with the combined schema.

    Notes
    -----
    This combines the candidates actually reported, including missing scores.
    It neither establishes tumor specificity nor recovers candidates omitted
    by an aggregated report. Use :func:`rank_candidates` for an explicit
    choice among multiple observations of a candidate.
    """
    if not isinstance(sources, Mapping):
        raise TypeError("sources must map unique source labels to prediction tables")
    if sample_name is not None and (not isinstance(sample_name, str) or not is_stated(sample_name)):
        raise ValueError("sample_name must be a nonempty sample label")
    results, provenance = [], {}
    for label, source in sources.items():
        if not isinstance(label, str) or not is_stated(label):
            raise ValueError("source labels must be nonempty strings")
        if isinstance(source, pd.DataFrame):
            source = TopiaryResult(source)
        if not isinstance(source, TopiaryResult):
            raise TypeError(f"Source {label!r} must be a TopiaryResult or DataFrame")
        native = source.df if source.form == "unknown" else source.long_df
        frame = native.copy().reset_index(drop=True)
        if not frame.columns.is_unique:
            raise ValueError(f"Source {label!r} has duplicate columns")
        collisions = set(_ADDED_COLUMNS) & set(frame)
        if collisions:
            raise ValueError(f"Source {label!r} already has combined columns: {sorted(collisions)}")
        for column in ("peptide", "allele", "kind", "prediction_method_name", "predictor_version"):
            if column not in frame:
                frame[column] = None
        proteins = frame.get("protein_sequence", pd.Series(None, index=frame.index, dtype=object))
        hypotheses = frame.get("protein_hypothesis_sequence", pd.Series(None, index=frame.index, dtype=object))
        if not (stated_values(frame.peptide) | stated_values(proteins) | stated_values(hypotheses)).all():
            raise ValueError(f"Source {label!r} needs a peptide or explicit protein_sequence "
                             "or protein_hypothesis_sequence on every row")
        samples = frame.get("sample_name", pd.Series(None, index=frame.index, dtype=object))
        samples = samples.where(stated_values(samples), sample_name)
        if not stated_values(samples).all():
            raise ValueError(f"Source {label!r} needs sample_name for unlabelled rows")
        sample_list = samples.tolist()
        # Alleles repeat across thousands of peptides; parse each distinct string once.
        allele_cache: dict[str, str] = {}
        canonical_alleles = []
        for value in frame["allele"].tolist():
            if type(value) is str:
                canon = allele_cache.get(value)
                if canon is None:
                    canon = _canonical_allele_or_missing(value, missing="")
                    allele_cache[value] = canon
                canonical_alleles.append(canon)
            else:
                canonical_alleles.append(_canonical_allele_or_missing(value, missing=""))
        frame["source_label"] = label
        frame["source_row"] = np.arange(len(frame))
        frame["candidate_sample"] = samples
        frame["candidate_allele"] = canonical_alleles
        frame["candidate_mhc_class"] = derive_mhc_class(frame.candidate_allele)
        # Deduplicate SHA-256 hashing across repeated proteins, candidates, and
        # multi-allele/multi-kind observations (#985).
        protein_id_cache: dict[str, str] = {}
        protein_ids: list[str | None] = []
        for s in proteins.tolist():
            if type(s) is str:
                if is_stated(s):
                    pid = protein_id_cache.get(s)
                    if pid is None:
                        pid = _identity([s])
                        protein_id_cache[s] = pid
                    protein_ids.append(pid)
                else:
                    protein_ids.append(None)
            else:
                protein_ids.append(_identity([s]) if is_stated(s) else None)
        frame["protein_sequence_id"] = protein_ids
        for column, source_column in SOURCE_PREDICTION_COLUMNS.items():
            frame[source_column] = frame[column] if column in frame else None
        # Samples are already validated as stated and alleles canonicalized above.
        cand_id_cache: dict[tuple[str, str, str], str] = {}
        candidate_ids: list[str | None] = []
        for sample, peptide, allele in zip(
            sample_list, frame["peptide"].tolist(), canonical_alleles,
        ):
            if allele and is_stated(peptide):
                if type(sample) is str and type(peptide) is str:
                    ckey = (sample, peptide, allele)
                    cid = cand_id_cache.get(ckey)
                    if cid is None:
                        cid = _identity([sample, peptide, allele])
                        cand_id_cache[ckey] = cid
                    candidate_ids.append(cid)
                else:
                    candidate_ids.append(_identity([sample, peptide, allele]))
            else:
                candidate_ids.append(None)
        frame["candidate_id"] = candidate_ids
        # Differing annotations/abundance are separate source observations,
        # even when sequence identity agrees. Prediction kinds and alleles
        # remain axes within an observation, so peptide_view still composes.
        fields = sorted(set(native.columns) - _MEASUREMENT_FIELDS)
        flank_indices = [
            (idx, name) for idx, name in enumerate(fields) if name in {"n_flank", "c_flank"}
        ]
        if fields:
            obs_id_cache: dict[Any, str] = {}
            field_rows = zip(*(frame[col].tolist() for col in fields))
            obs_ids: list[str] = []
            for sample, row_values in zip(sample_list, field_rows):
                # Include exact runtime types so Python equality (True == 1 == 1.0)
                # cannot collide distinct _identity encodings.
                cache_key = (
                    (type(sample), sample),
                    tuple((type(v), v) for v in row_values),
                )
                try:
                    oid = obs_id_cache.get(cache_key)
                except TypeError:
                    oid = None
                    cache_key = None
                if oid is None:
                    oid = _identity([
                        label, sample, fields, *row_values,
                        {name: isinstance(row_values[idx], str) for idx, name in flank_indices},
                    ])
                    if cache_key is not None:
                        obs_id_cache[cache_key] = oid
                obs_ids.append(oid)
            frame["source_observation_id"] = obs_ids
        else:
            obs_sample_cache: dict[Any, str] = {}
            obs_ids = []
            for sample in sample_list:
                skey = (type(sample), sample)
                try:
                    oid = obs_sample_cache.get(skey)
                except TypeError:
                    oid = None
                    skey = None
                if oid is None:
                    oid = _identity([label, sample, fields, {}])
                    if skey is not None:
                        obs_sample_cache[skey] = oid
                obs_ids.append(oid)
            frame["source_observation_id"] = obs_ids
        # The ordinary DSL reads one value per observation/model. Refuse
        # contradictory rows in that slot instead of letting its first-row
        # reduction silently choose one. Distinct source labels or run names
        # retain independent measurements as separate observations.
        axes = ["source_observation_id", "candidate_allele", "kind",
                "prediction_method_name", "predictor_version"]
        if "allele_set" in frame:
            axes.append("allele_set")
        values = sorted((_PREDICTION_MEASUREMENTS | {"value_unit", "measurement_context"})
                        & set(frame) - set(axes))
        _check_conflicting_predictions(frame, axes, values, label)
        frame["source_prediction_mhc_dependence"] = None
        for (kind, _), rows in frame.groupby(["kind", "prediction_method_name"], dropna=False):
            if is_stated(kind):
                frame.loc[rows.index, "source_prediction_mhc_dependence"] = mhc_dependence(
                    kind, kind_support=source._kind_support(), rows=rows)
        metadata = deepcopy(source.metadata)
        provenance[label] = dict(
            sources=list(source.sources), models=dict(source.models),
            extra=deepcopy(source.extra), filter_by=source.filter_by_str,
            sort_by=source.sort_by_str, columns=list(native.columns),
        )
        # Source-specific context declarations may differ for the same model
        # (for example per-allele vs haplotype presentation). They are retained
        # in combined_sources provenance and on each row's
        # source_prediction_mhc_dependence before stacking.
        metadata.extra.pop("kind_support", None)
        results.append(TopiaryResult(frame, metadata=metadata, form="long"))
    if not results:
        return TopiaryResult(pd.DataFrame(columns=[
            "peptide", "allele", "kind", "prediction_method_name", *_ADDED_COLUMNS,
        ]), form="long", extra={"combined_sources": {}})
    combined = stack_results(results)
    combined.extra["combined_sources"] = provenance
    # Source-specific context declarations may differ for the same model.
    # Retain them above and on each row; a last-source global override would
    # silently reinterpret another source's predictions.
    combined.extra.pop("kind_support", None)
    return combined


def protein_evidence_view(result):
    """Link identical full protein products while retaining ORF observations.

    Parameters
    ----------
    result : TopiaryResult
        Combined tables. Only explicit ``protein_sequence`` observations
        participate; peptide-only and local-context records remain available
        in the original result without being misrepresented as full ORFs.

    Returns
    -------
    pandas.DataFrame
        One row per sample, event and exact protein sequence. Equal sequences
        share ``protein_sequence_id`` across sources; different sequences
        under the same explicit ``event_id`` remain alternative rows.
        Without event_id, observations remain separate (the exact sequence ID
        still shows sequence agreement). JSON ``source_labels``,
        ``source_observations`` and ``candidate_ids`` link back to the original
        abundance measurements and predictions; no abundance is averaged,
        summed or promoted from one biological context to another.
        ``event_key`` records the explicit event or the observation fallback.
        Empty/protein-free input returns an empty frame with this schema.

    Notes
    -----
    A caller-normalized event ID must include reference and variant identity
    as appropriate. This function cannot infer that unrelated source-specific
    identifiers denote the same genomic event.
    Equal translated sequences do not imply identical nucleotide ORFs:
    differing ORF/transcript/coding-sequence annotations remain independent
    source observations linked from the protein view.
    """
    frame = _combined_frame(result)
    columns = ["candidate_sample", "event_key", "protein_sequence_id", "protein_sequence",
               "source_labels", "source_observations", "candidate_ids"]
    if "protein_sequence" not in frame:
        return pd.DataFrame(columns=columns)
    frame = frame[frame.protein_sequence_id.notna()].copy()
    events = frame.get("event_id", pd.Series(None, index=frame.index, dtype=object))
    frame["event_key"] = [
        "event:" + str(event) if is_stated(event) else "observation:" + observation
        for event, observation in zip(events, frame.source_observation_id)
    ]
    rows = []
    for (sample, event, sequence), group in frame.groupby(
            ["candidate_sample", "event_key", "protein_sequence_id"], sort=False):
        rows.append(dict(candidate_sample=sample, event_key=event,
                         protein_sequence_id=sequence, protein_sequence=group.protein_sequence.iloc[0],
                         source_labels=json.dumps(sorted(set(group.source_label))),
                         source_observations=json.dumps(sorted(set(group.source_observation_id))),
                         candidate_ids=json.dumps(sorted(set(group.candidate_id.dropna())))))
    return pd.DataFrame(rows, columns=columns)


def _combined_frame(result):
    if not isinstance(result, TopiaryResult):
        raise TypeError("result must be a TopiaryResult from combine_sources")
    frame = result.long_df
    missing = set(_ADDED_COLUMNS) - set(frame)
    if missing:
        raise ValueError(f"Use combine_sources first; missing {sorted(missing)}")
    return frame


def _select_ranked_representatives(frame, keys, *, ascending, duplicates):
    """Select one representative row per ``keys`` group in first-seen group order.

    Uses ``groupby(keys, dropna=False, sort=False).ngroup()`` so null-collapsing
    and first-seen group ordering match pandas ``groupby`` exactly, while picking
    the winning row per group without iterating over groups in Python.
    """
    if frame.empty:
        ranked = frame.copy()
        ranked["candidate_observations"] = pd.Series(dtype=object)
        return ranked

    group_ids = frame.groupby(keys, dropna=False, sort=False).ngroup().to_numpy()
    n_groups = int(group_ids.max()) + 1
    if n_groups == len(frame):
        # Every candidate group has a single observation: no conflicts or ties to resolve.
        ranked = frame.copy()
        ranked["candidate_observations"] = [
            json.dumps([obs]) for obs in frame["source_observation_id"].tolist()
        ]
        return ranked

    group_sizes = np.bincount(group_ids, minlength=n_groups)
    is_dup_row = group_sizes[group_ids] > 1
    if duplicates == "error":
        dup_scores = frame["candidate_score"].iloc[is_dup_row]
        distinct = dup_scores.groupby(group_ids[is_dup_row], sort=False).nunique(dropna=False)
        conflicts = distinct[distinct > 1]
        if not conflicts.empty:
            examples = []
            for gid, count in conflicts.iloc[:3].items():
                rows = frame.iloc[np.flatnonzero(group_ids == gid)]
                first = rows.iloc[0]
                # Show one observation per score so repeated ties cannot hide the conflict.
                sample = rows.drop_duplicates("candidate_score").head(3)
                observations = []
                for observation, score in zip(sample.source_observation_id, sample.candidate_score):
                    value = "missing" if pd.isna(score) else str(score)
                    observations.append(f"source_observation_id={observation} candidate_score={value}")
                if count > len(sample):
                    remaining = count - len(sample)
                    observations.append(f"{remaining} more distinct score" + ("s" if remaining != 1 else ""))
                examples.append(
                    f"candidate_id={first.candidate_id} candidate_allele={first.candidate_allele} "
                    + ", ".join(observations)
                )
            groups = "group" if len(conflicts) == 1 else "groups"
            raise ValueError(
                f"Candidate observations have conflicting scores in {len(conflicts)} {groups}. "
                "Choose duplicates='best' or 'worst'.\n" + "\n".join(examples)
            )

    order = ascending if duplicates != "worst" else not ascending
    # Stable sort of positional row indices; the first row seen for each group
    # matches group.sort_values(..., kind="stable").iloc[0]. Scattering back by
    # group_id restores first-seen group order before the final rank sort.
    row_order = (
        frame["candidate_score"]
        .reset_index(drop=True)
        .sort_values(ascending=order, na_position="last", kind="stable")
        .index.to_numpy()
    )
    ordered_groups = group_ids[row_order]
    first_for_group = ~pd.Index(ordered_groups).duplicated(keep="first")
    winner_positions = np.empty(n_groups, dtype=np.intp)
    winner_positions[ordered_groups[first_for_group]] = row_order[first_for_group]

    observations = [
        json.dumps([obs])
        for obs in frame["source_observation_id"].iloc[winner_positions].tolist()
    ]
    obs_by_group: dict[int, set] = {}
    for gid, obs in zip(
        group_ids[is_dup_row].tolist(),
        frame["source_observation_id"].iloc[is_dup_row].tolist(),
    ):
        obs_by_group.setdefault(gid, set()).add(obs)
    for gid, obs_set in obs_by_group.items():
        observations[gid] = json.dumps(sorted(obs_set))

    ranked = frame.iloc[winner_positions].copy()
    ranked["candidate_observations"] = observations
    return ranked


def rank_candidates(result, score_by, *, filter_by=None, ascending=False,
                    duplicates="error", strata=("candidate_mhc_class",),
                    default_methods=None, default_versions=None):
    """Rank table candidates using existing DSL features and predictions.

    Parameters
    ----------
    result : TopiaryResult
        Output of :func:`combine_sources`, optionally with added features.
    score_by : str, DSLNode or KindAccessor
        Explicit scoring expression. Original predictions remain the default
        namespace even after re-scoring. Missing scores remain missing.
    filter_by : str, DSLNode or KindAccessor, optional
        Existing Topiary filter semantics, applied per source observation.
        The original result is not modified or narrowed.
    ascending : bool
        Whether smaller scores rank first (for example, IC50). Default False.
    duplicates : {'error', 'best', 'worst'}
        Explicit policy for multiple observations of one candidate. Default
        rejects conflicting scores, including scored vs unscored evidence.
        Best/worst selects an actual observation; it never adds evidence.
    strata : sequence of str
        Independent ranking partitions. Defaults to MHC class; include
        ``source_label`` or an antigen-category column for stratified lists.
        Pass an empty sequence only to request a cross-class ranking.
    default_methods, default_versions : dict, optional
        Passed unchanged to the DSL's filter and score evaluators.

    Returns
    -------
    pandas.DataFrame
        One representative row per candidate per stratum, with
        ``candidate_score``, nullable ``candidate_rank``, ``ranking_status``
        and JSON ``candidate_observations`` listing all contributing source
        observations in the selected view. Missing scores have no rank and
        sort last. The full, unchanged evidence remains in ``result``.
        Allele-free rows support DSL evaluation but are not candidate pMHCs.
    """
    frame = _combined_frame(result)
    # ORF/RNA observations have no peptide to score. They must not enter
    # normalization/aggregation denominators in a candidate ranking.
    frame = frame[frame.peptide.map(is_stated).astype(bool)]
    if duplicates not in {"error", "best", "worst"}:
        raise ValueError("duplicates must be 'error', 'best', or 'worst'")
    if isinstance(strata, str):
        raise TypeError("strata must be a sequence of column names")
    strata = list(strata)
    if len(set(strata)) != len(strata) or set(strata) - set(frame):
        raise ValueError("strata must name distinct existing columns")
    context = dict(default_methods=default_methods, default_versions=default_versions,
                   kind_support=result._kind_support())
    if filter_by is not None:
        frame = apply_filter(frame, as_dsl_node(filter_by), **context)
    frame = frame.copy()
    frame["candidate_score"] = evaluate_scores(frame, as_dsl_node(score_by), **context)
    frame = frame[frame.candidate_id.notna()]
    observation_keys = list(dict.fromkeys(["source_observation_id", "candidate_id", "allele",
                                           *( ["allele_set"] if "allele_set" in frame else []), *strata]))
    frame = frame.drop_duplicates(observation_keys)
    keys = list(dict.fromkeys([*strata, "candidate_id"]))
    ranked = _select_ranked_representatives(
        frame, keys, ascending=ascending, duplicates=duplicates,
    )
    ranked = ranked.sort_values("candidate_score", ascending=ascending, na_position="last", kind="stable")
    scores = ranked.groupby(strata, dropna=False)["candidate_score"] if strata else ranked.candidate_score
    ranked["candidate_rank"] = scores.rank(method="min", ascending=ascending).astype("Int64")
    ranked["ranking_status"] = np.where(ranked.candidate_score.notna(), "ranked", "missing_score")
    return ranked.reset_index(drop=True)


def rescore_candidates(result, models, *, prefix, select=None, use_flanks=True):
    """Append prediction features for selected exact peptides on demand.

    Parameters
    ----------
    result : TopiaryResult
        Combined source observations. Original values, rows and metadata
        remain intact; this operation does not change the ranking policy.
    models : predictor or HistoricalPredictor, or sequence of instances
        Configured mhctools models exposing ``predict_dataframe`` and
        ``kind_support()``. Their configured alleles must cover the selected
        candidates for every declared allele-dependent kind. Allele-free
        processing cannot satisfy missing affinity/presentation coverage;
        processing-only models need no allele coverage. Models are called
        only here, never during combination.
        HistoricalPredictor sources instead match the selected reported
        occurrences exactly, preserving sparse model/allele coverage. Their
        missing='omit' policy leaves absent features missing. Historical and
        live sources use separate prefixes when their model versions differ.
        Each feature requires one source identity, version, unit and measurement
        context; partition a historical source before rescoring if those differ
        within a method/kind. Known features remain present even if all selected
        occurrences are missing from the historical source.
    prefix : str
        Unique run identifier used in added feature names, for example
        ``fresh__mhcflurry__pMHC_affinity__value``. Double separators keep
        features distinct from native prediction columns during wide/long IO.
    select : str, DSLNode or KindAccessor, optional
        Filter selecting source observations to re-score. Other rows receive
        missing features. No new peptide windows or HLA candidates are added.
    use_flanks : bool
        Forward current occurrence context. When a nonempty
        ``source_sequence`` and ``peptide_offset`` are present, derive the new
        request's flanks from that exact window without changing historical
        flank columns. Otherwise, a flank-dependent model requires both
        ``n_flank`` and ``c_flank`` to be stated (empty strings mean known
        termini). Set False explicitly to request peptide-only predictions.

    Returns
    -------
    TopiaryResult
        Long-form copy with DSL-addressable numeric feature columns. Model,
        version, kind, field, units and invocation settings are recorded in
        ``extra['candidate_rescoring']``. Same-peptide calls are shared only
        within matching sample, flank and genotype context. Empty selections
        call no predictor. Existing prefixes or conflicting outputs raise.
    """
    from .historical import HistoricalPredictor

    frame = _combined_frame(result)
    if not isinstance(prefix, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", prefix):
        raise ValueError("prefix must be an identifier starting with a letter")
    metadata = deepcopy(result.metadata)
    runs = metadata.extra.setdefault("candidate_rescoring", {})
    if not isinstance(runs, dict):
        raise ValueError("candidate_rescoring metadata must be a mapping of run identifiers")
    if prefix in runs or any(c.startswith(prefix + "__") for c in frame):
        raise ValueError(f"Re-scoring prefix {prefix!r} already exists")
    models = list(models) if isinstance(models, (list, tuple)) else [models]
    if not models or any(not isinstance(m, HistoricalPredictor) and not callable(getattr(m, method, None))
                         for m in models for method in ("predict_dataframe", "kind_support")):
        raise TypeError("models must expose predict_dataframe and kind_support; pass configured mhctools instances")
    selected = apply_filter(frame, as_dsl_node(select)) if select is not None else frame
    selected = selected[selected.candidate_id.notna()]
    selected = selected.drop_duplicates(["source_observation_id", "candidate_id", "allele_set"]
                                        if "allele_set" in selected else ["source_observation_id", "candidate_id"])
    selected = selected.reset_index(drop=True)
    request_columns = [
        "peptide", "candidate_sample", "source_sequence", "peptide_offset",
        "n_flank", "c_flank", "allele_set",
    ]
    requests = selected.reindex(columns=request_columns).copy()
    # A source window describes the occurrence being scored now. The flank
    # columns on an imported row describe its historical model invocation and
    # remain untouched in ``frame``; do not silently relabel them as current.
    exact_source = requests.source_sequence.map(
        lambda value: isinstance(value, str) and bool(value)) & requests.peptide_offset.notna()
    requests.loc[exact_source, ["n_flank", "c_flank"]] = None
    requests["prediction_id"] = [str(index) for index in range(len(requests))]
    features: dict[str, dict[Any, Any]] = {}
    descriptors: dict[str, dict[str, Any]] = {}

    def add_prediction(prediction, dependence, model, historical, key=None):
        kind = str(prediction["kind"])
        if not is_stated(prediction.get("prediction_method_name")):
            raise ValueError("Prediction features require a stated model name")
        method = str(prediction["prediction_method_name"])
        if not re.fullmatch(r"[A-Za-z0-9_]+", method):
            raise ValueError(f"Predictor name {method!r} cannot form a DSL feature identifier")
        for field in ("value", "score", "percentile_rank"):
            if field not in prediction or (key is not None and not is_stated(prediction[field])):
                continue
            column = f"{prefix}__{method}__{kind}__{field}"
            measurement = normalize_python_types(prediction.get("measurement_context"),
                                                 dataclasses_as_dict=True)
            unit = prediction.get("value_unit")
            if not is_stated(unit):
                unit = measurement.get("unit") if isinstance(measurement, Mapping) else value_unit(kind)
            raw_descriptor = dict(model=method, version=prediction.get("predictor_version"),
                                  kind=kind, field=field, mhc_dependence=dependence,
                                  unit=unit if field == "value" else ("percent" if field == "percentile_rank" else None))
            descriptor: dict[str, Any] = {k: str(v) if is_stated(v) else None for k, v in raw_descriptor.items()}
            if dependence != "none" and not historical:
                pred_allele_set = _canonical_allele_set(prediction.get("allele_set"))
                descriptor["configured_alleles"] = (
                    split_allele_set(pred_allele_set)
                    if (dependence == "haplotype" and pred_allele_set)
                    else model_alleles_for_kind(model, kind)
                )
            if historical:
                descriptor["historical_source_id"] = prediction["historical_source_id"]
            if historical:
                descriptor["measurement_context"] = (
                    None if pd.api.types.is_scalar(measurement) and pd.isna(measurement)
                    else measurement)
            elif isinstance(measurement, Mapping):
                descriptor["measurement_context"] = dict(measurement)
            if column in descriptors and group_token(descriptors[column]) != group_token(descriptor):
                raise ValueError("Multiple versions/units/contexts or historical sources need separate re-scoring prefixes")
            descriptors[column] = descriptor
            values = features.setdefault(column, {})
            if key is None:
                continue
            value = prediction[field]
            if key in values and values[key] != value:
                raise ValueError("Conflicting re-scoring values for the same observation")
            values[key] = value

    for model in models:
        historical = isinstance(model, HistoricalPredictor)
        if historical:
            predicted = model.lookup_occurrences(selected, use_flanks=use_flanks)
            if not selected.empty:
                for reported in model.to_dataframe(selected=True).to_dict("records"):
                    add_prediction(reported, reported["prediction_mhc_dependence"], model, True)
            support = {}
            query_key = "historical_query_index"
        else:
            predicted = predict_peptide_occurrences(requests, model, use_flanks=use_flanks)
            support = model.kind_support()
            query_key = "prediction_id"
        by_occurrence = (
            {str(name): rows.to_dict("records") for name, rows in predicted.groupby(query_key, sort=False)}
            if not predicted.empty
            else {}
        )
        for index, row in enumerate(selected.to_dict("records")):
            genotype = _canonical_allele_set(row.get("allele_set"))
            if historical and str(index) not in by_occurrence:
                continue
            predictions = by_occurrence[str(index)]
            matched_kinds = set()
            for prediction in predictions:
                kind = str(prediction["kind"])
                spec: dict[str, Any] = next((v for k, v in support.items() if str(getattr(k, "value", k)) == kind), {})
                row_dep = prediction.get("prediction_mhc_dependence")
                dependence = (
                    row_dep
                    if (historical or is_stated(row_dep))
                    else spec.get("mhc_dependence")
                )
                if dependence not in {"none", "single_allele", "haplotype"}:
                    raise ValueError(f"Model must declare MHC dependence for {kind!r}")
                if dependence == "haplotype":
                    actual = (
                        _canonical_allele_set(prediction.get("allele_set"))
                        or format_allele_set(model_alleles_for_kind(model, kind))
                    )
                    if not genotype or genotype != actual:
                        raise ValueError("Haplotype re-scoring requires allele_set matching the configured model")
                elif dependence != "none" and _canonical_allele_or_missing(prediction.get("allele"), missing="") != row["candidate_allele"]:
                    continue
                matched_kinds.add(kind)
                add_prediction(prediction, dependence, model, historical,
                               (row["source_observation_id"], row["candidate_id"], genotype))
            # Processing output is useful on its own, but cannot stand in for
            # a missing affinity/presentation result for the selected allele.
            required_kinds = {
                str(getattr(kind, "value", kind)) for kind, spec in support.items()
                if spec.get("mhc_dependence") in {"single_allele", "haplotype"}
            }
            missing_kinds = required_kinds - matched_kinds
            if missing_kinds:
                raise ValueError(f"Model returned no {', '.join(sorted(missing_kinds))} prediction "
                                 f"for {row['peptide']}/{row['candidate_allele']}")
            if not matched_kinds and not historical:
                raise ValueError(f"Model returned no prediction for {row['peptide']}/{row['candidate_allele']}")
    output = frame.copy()
    genotypes = frame.get("allele_set", pd.Series(None, index=frame.index, dtype=object)).map(
        _canonical_allele_set)
    keys = list(zip(frame.source_observation_id, frame.candidate_id, genotypes))
    for column, values in features.items():
        output[column] = [values.get(key, np.nan) for key in keys]
    runs[prefix] = dict(producer="topiary", created_at=datetime.now(timezone.utc).isoformat(),
                        features=descriptors, use_flanks=use_flanks,
                        input_sources=sorted(set(selected.source_label)),
                        select=as_dsl_node(select).to_expr_string() if select is not None else None)
    return TopiaryResult(output, metadata=metadata, form="long",
                         filter_by_ast=result.filter_by_ast, sort_by_ast=result.sort_by_ast)
