"""CachedPredictor — serve MHC binding predictions from a pre-computed table.

Plugs into :class:`topiary.TopiaryPredictor` alongside live mhctools
predictors.  Supports three producer paths:

1. External predictor output files (mhcflurry CSV, NetMHC-family
   stdout captures, generic TSV/CSV with column mapping).
2. Topiary's own saved predictions (``predict_*`` output round-tripped
   through Parquet / TSV).
3. Caller-supplied DataFrames (programmatic / in-memory construction).

All three load into the same index keyed by :data:`PREDICTION_KEY_COLUMNS`,
including kind, inference flanks and MHC scope.

Core invariant
--------------
A single :class:`CachedPredictor` holds predictions from exactly one
``(prediction_method_name, predictor_version)`` pair by default. Known
software and weight identifiers must agree across all rows and fallback batches.

Fallback semantics
------------------
- ``fallback=None`` (default): a miss raises ``KeyError``.
- ``fallback=<predictor>``: misses delegate to the fallback, and the
  result is merged back into the cache so subsequent queries for the
  same ``(peptide, allele, peptide_length)`` are served locally.
  The fallback's ``(prediction_method_name, predictor_version)`` must
  match the cache's — verified on every fallback batch.
"""
from __future__ import annotations

from copy import copy
import gzip
import inspect
from collections import Counter
from itertools import repeat
from numbers import Integral
from pathlib import Path
from os import PathLike
from typing import Any, Callable, Iterable, List, Mapping, Optional, Sequence, Union

import pandas as pd
from mhctools import PeptideInput

from .alleles import canonical_allele_name
from .io import _float_precision_kwargs
from .prediction_columns import MODEL_IDENTITY_COLUMNS
from .serialization import normalize_python_types
from .wide import group_token
from .ranking import (
    KIND_MHC_DEPENDENCE, is_stated, stated_values, mhc_dependence,
    prediction_mhc_scope, row_mhc_dependence, split_allele_set,
)
from ._cached_identity import (
    PREDICTION_CONTEXT_COLUMNS,
    PREDICTION_KEY_COLUMNS,
    PREDICTION_VALUE_COLUMNS,
    PROTEIN_SCAN_COLUMNS,
    _CACHE_COLUMNS as _CACHE_COLUMNS,
    _REQUIRED_COLUMNS,
    _allele_set_key as _allele_set_key,
    _conflict_message,
    _dependence_tag as _dependence_tag,
    _distinct_cache_rows,
    _flank_flag as _flank_flag,
    _flank_key as _flank_key,
    _more_suffix,
    coerce_peptide_input,
    conflicting_predictions,
    peptide_chemical_identity,
    peptide_inference_identity,
    peptide_record_identity,
    prediction_model_identity,
    prediction_flank_limits,
    prediction_flanks_match,
    prediction_peptide_input_matches,
)
from ._cached_coverage import (
    CachedPredictorCoverageError,
    PredictorSetupError,
    _MAX_STORED_MISMATCHES_PER_KEY,
    _coverage_key,
    _raise_on_uncovered_occurrences,
    prediction_matches_protein_context,
)
from ._cached_parsers import (
    _bindings_to_dataframe as _bindings_to_dataframe,
    _call_mhctools_parser,
    _explode_mhcflurry_kinds,
    _predictions_to_dataframe as _predictions_to_dataframe,
    _read_text,
    _version_from_header,
    mhcflurry_composite_version,
)

__all__ = [
    "CachedPredictor",
    "CachedPredictorCoverageError",
    "PREDICTION_CONTEXT_COLUMNS",
    "PREDICTION_KEY_COLUMNS",
    "PREDICTION_VALUE_COLUMNS",
    "PROTEIN_SCAN_COLUMNS",
    "PredictorSetupError",
    "coerce_peptide_input",
    "conflicting_predictions",
    "mhcflurry_composite_version",
    "peptide_chemical_identity",
    "peptide_inference_identity",
    "peptide_record_identity",
    "prediction_model_identity",
    "prediction_flank_limits",
    "prediction_flanks_match",
    "prediction_matches_protein_context",
    "prediction_peptide_input_matches",
]


class CachedPredictor:
    """Predictor that answers MHC binding queries from a pre-computed table.

    Implements enough of the mhctools predictor protocol
    (``predict_peptides_dataframe``, ``predict_proteins_dataframe``,
    ``alleles``, ``default_peptide_lengths``) to drop into
    :class:`topiary.TopiaryPredictor` as a model.

    Parameters
    ----------
    df : pandas.DataFrame
        Normalized rows (one per ``(peptide, allele, peptide_length)``)
        with at least the columns in ``_REQUIRED_COLUMNS``.
    fallback : mhctools predictor or CachedPredictor, optional
        If set, cache misses are delegated here and the results are
        merged back into the cache.  Its
        ``(prediction_method_name, predictor_version)`` must match the
        cache's.

    Notes
    -----
    **Peptide-length coverage.** ``available_peptide_lengths`` reports
    lengths present in the cache or advertised by its fallback.
    ``default_peptide_lengths`` initially uses all of them; assign a
    covered subset to scan only those lengths. This controls protein
    windows, not explicit peptide lookups, and does not delete stored rows.
    Individual missing peptides still raise a coverage error or use the
    fallback, even when their length is available.

    **Thread safety.**  :meth:`predict_peptides_dataframe` and
    :meth:`predict_proteins_dataframe` mutate internal state (the
    ``(peptide, allele, peptide_length)`` index and the backing
    DataFrame) when a fallback is configured.  The class is **not
    thread-safe**; wrap calls in a lock if the cache is shared across
    worker threads.
    """

    def __init__(
        self,
        df: Optional[pd.DataFrame] = None,
        fallback: Any = None,
        *,
        also_accept_versions: Optional[Iterable[str]] = None,
    ) -> None:
        self.fallback = fallback
        self._requested_peptide_lengths: tuple[int, ...] | None = None
        self._requested_alleles: tuple[str, ...] | None = None
        self.also_accept_versions = (
            frozenset(also_accept_versions) if also_accept_versions else frozenset()
        )

        # Empty-cache + fallback: (name, version) discovered on its first
        # successful query and verified on every subsequent fallback batch.
        if df is None or len(df) == 0:
            if fallback is None:
                raise ValueError(
                    "CachedPredictor: pass either `df` (pre-loaded rows) "
                    "or `fallback` (a live predictor).  An empty cache "
                    "with no fallback has no way to answer queries."
                )
            self._df = pd.DataFrame(columns=list(_CACHE_COLUMNS))
            self.prediction_method_name = None
            self.predictor_version = None
            self._index: dict[tuple, int] = {}
            self._prefix_index: dict[tuple, list[int]] = {}
            self._col_arrays: tuple[tuple[str, Any], ...] | None = None
            self._alleles_cache: list[str] | None = None
            return

        self._df = self._normalize(df)
        prediction_model_identity(self._df)
        # The same check concat makes, from the same function, so the two
        # doors into a cache cannot disagree about what a repeated key
        # means. A key with two different answers has no defined lookup
        # result; this used to return whichever row came last.
        conflicts = conflicting_predictions(self._df)
        if not conflicts.empty:
            raise ValueError(_conflict_message("CachedPredictor", conflicts))
        # One prediction stated twice is still one cache entry. concat
        # already applies this rule; applying it here makes both public
        # construction paths return the same cache, not merely agree
        # that the input is acceptable.
        self._df = _distinct_cache_rows(self._df).reset_index(drop=True)
        self.prediction_method_name, self.predictor_version = \
            self._unique_version_pair(self._df)
        self._index, self._prefix_index = self._build_index(self._df)
        self._col_arrays = None
        self._alleles_cache = None

    @classmethod
    def _from_validated_frame(
        cls,
        df: pd.DataFrame,
        *,
        prediction_method_name: str | None,
        predictor_version: str | None,
        fallback: Any = None,
        also_accept_versions: Optional[Iterable[str]] = None,
    ) -> "CachedPredictor":
        """Construct from an already normalized, conflict-free DataFrame (#984)."""
        obj = cls.__new__(cls)
        obj.fallback = fallback
        obj._requested_peptide_lengths = None
        obj._requested_alleles = None
        obj.also_accept_versions = (
            frozenset(also_accept_versions) if also_accept_versions else frozenset()
        )
        obj._df = df
        obj.prediction_method_name = prediction_method_name
        obj.predictor_version = predictor_version
        obj._index, obj._prefix_index = cls._build_index(df)
        obj._col_arrays = None
        obj._alleles_cache = None
        return obj

    # --- normalization + invariants ---------------------------------

    @staticmethod
    def _normalize(df: pd.DataFrame) -> pd.DataFrame:
        """Validate required columns and coerce cache rows to canonical schema and dtypes."""
        missing = set(_REQUIRED_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(
                f"CachedPredictor rows missing required columns: "
                f"{sorted(missing)}. Provide these columns in the input; "
                "only prediction_method_name and predictor_version can be "
                "supplied through the loader's same-named arguments."
            )
        # Reject null / empty identity columns before coercing to str.
        # known_versions is the one definition of "was this stated at
        # all"; a local isin([...]) list here drifted from it before
        # (it missed "NAN" and "<NA>").
        for col in ("prediction_method_name", "predictor_version"):
            na_mask = ~stated_values(df[col])
            if na_mask.any():
                raise ValueError(
                    f"CachedPredictor: column {col!r} must be a non-empty "
                    f"string on every row (got {int(na_mask.sum())} "
                    f"null/empty value(s)).  Silent None/NaN would mask "
                    f"the version invariant — supply a value via the "
                    f"loader's prediction_method_name / predictor_version args."
                )
        # Reject null / empty kind the same way — multi-kind cache
        # keys on (peptide, allele, length, kind); NaN/missing kind
        # would silently collide across kinds.
        na_mask = ~stated_values(df["kind"])
        if na_mask.any():
            raise ValueError(
                f"CachedPredictor: column 'kind' must be a non-empty "
                f"string on every row (got {int(na_mask.sum())} "
                f"null/empty value(s)).  The cache keys on "
                f"(peptide, allele, peptide_length, kind); missing "
                f"kind would collide across kinds."
            )
        # peptide is the other half of the cache key and is never
        # legitimately absent — reject missing or blank entries rather than
        # letting astype(str) turn None into "None", while preserving valid
        # amino-acid sequences like "NAN" / "NAT" (#980).
        na_mask = df["peptide"].map(
            lambda v: (not isinstance(v, str)) or (not v.strip())
        )
        if na_mask.any():
            raise ValueError(
                f"CachedPredictor: column 'peptide' must be a non-empty "
                f"string on every row (got {int(na_mask.sum())} "
                f"null/empty value(s))."
            )
        keep = [c for c in _CACHE_COLUMNS if c in df.columns]
        out = df[keep].copy()
        flags = out.get("prediction_flanks_supplied", pd.Series(None, index=out.index, dtype=object))
        flags = flags.map(_flank_flag)
        # Validate that explicit-flank rows actually carry flank columns
        # before backfilling absent columns with "" (#980). Plain CLI CSV/TSV
        # files cannot distinguish "" termini from blank cells, so present
        # columns still normalize through _flank_key.
        if bool(flags.eq(True).any()):
            for flank_col in ("n_flank", "c_flank"):
                if flank_col not in out.columns:
                    raise ValueError(
                        f"CachedPredictor: prediction_flanks_supplied=True requires "
                        f"{flank_col!r} column to be present."
                    )
        # n_flank / c_flank are part of the composite key — backfill
        # with empty string when the source file doesn't provide them
        # so every row has a well-defined key shape and there's no
        # NaN-vs-None ambiguity in hashes or groupby passes.
        for flank_col in ("n_flank", "c_flank"):
            if flank_col not in out.columns:
                out[flank_col] = ""
            else:
                out[flank_col] = out[flank_col].map(_flank_key)
        inferred = out.n_flank.ne("") & out.c_flank.ne("")
        out["prediction_flanks_supplied"] = pd.Series(flags.where(flags.notna(), inferred.where(inferred)), dtype="boolean")
        limits = []
        for n_flank, c_flank, flag, n_limit, c_limit in zip(
                out.n_flank, out.c_flank, out.prediction_flanks_supplied,
                out.get("prediction_n_flank_limit", repeat(None, len(out))),
                out.get("prediction_c_flank_limit", repeat(None, len(out)))):
            pair = prediction_flank_limits(dict(prediction_n_flank_limit=n_limit,
                                                prediction_c_flank_limit=c_limit))
            flag = _flank_flag(flag)
            for flank, limit in zip((n_flank, c_flank), pair):
                if limit is not None and flag is not True:
                    raise ValueError("Protein flank limits require explicitly supplied inference flanks")
                if limit is not None and len(flank) > limit:
                    raise ValueError("Stored inference flank exceeds its declared protein window limit")
            limits.append(pair)
        for index, column in enumerate(("prediction_n_flank_limit", "prediction_c_flank_limit")):
            out[column] = pd.array([pair[index] for pair in limits], dtype="Int64")
        modes = out.get("prediction_mhc_dependence", pd.Series(None, index=out.index, dtype=object))
        out["prediction_mhc_dependence"] = modes.map(_dependence_tag).astype("string")
        # allele_set is part of the key for the same reason and gets the
        # same treatment: materialize it so the key shape is well
        # defined whether or not the source had a genotype column, and
        # collapse every spelling of "no genotype" onto one so two
        # spellings are not two cache entries.
        if "allele_set" not in out.columns:
            out["allele_set"] = ""
        else:
            out["allele_set"] = out["allele_set"].map(_allele_set_key).astype(str)
        out["peptide"] = out["peptide"].astype(str)
        # Normalize optional PeptideInput records and derive the canonical
        # inference_identity_sha256 cache key. Missing context stays None in
        # peptide_input and "" in the key column, never coerced to a fake form.
        has_peptide_input = "peptide_input" in out.columns
        raw_inputs = (
            out["peptide_input"].tolist() if has_peptide_input else [None] * len(out)
        )
        raw_identities = (
            out["peptide_inference_identity"].tolist()
            if "peptide_inference_identity" in out.columns
            else [None] * len(out)
        )
        normalized_inputs: list[dict[str, Any] | None] = []
        normalized_identities: list[str] = []
        for row_peptide, raw_input, raw_id in zip(
            out["peptide"].tolist(), raw_inputs, raw_identities,
        ):
            stated_id = str(raw_id).strip() if is_stated(raw_id) else ""
            parsed_input: PeptideInput | None = None
            if raw_input is not None and not (
                pd.api.types.is_scalar(raw_input) and pd.isna(raw_input)
            ):
                parsed_input = coerce_peptide_input(raw_input)
            if parsed_input is not None:
                if parsed_input.sequence != row_peptide:
                    raise ValueError(
                        f"CachedPredictor: peptide_input.sequence "
                        f"{parsed_input.sequence!r} disagrees with peptide "
                        f"{row_peptide!r}."
                    )
                derived_id = str(parsed_input.inference_identity_sha256)
                if stated_id and stated_id != derived_id:
                    raise ValueError(
                        "CachedPredictor: peptide_inference_identity disagrees "
                        "with peptide_input."
                    )
                normalized_inputs.append(normalize_python_types(parsed_input.to_dict()))
                normalized_identities.append(derived_id)
            else:
                normalized_inputs.append(None)
                normalized_identities.append(stated_id)
        if has_peptide_input:
            out["peptide_input"] = pd.Series(normalized_inputs, index=out.index, dtype=object)
        out["peptide_inference_identity"] = pd.Series(
            normalized_identities, index=out.index, dtype=object,
        ).astype(str)
        # allele *is* legitimately absent — an allele-free kind
        # (proteasome_cleavage, antigen_processing) has no allele. But
        # astype(str) would spell each absence differently: None becomes
        # "None", NaN becomes "nan", and "" stays "". Since the cache
        # keys on (peptide, allele, peptide_length, kind), that splits
        # one predictor's allele-free evidence across three buckets and
        # surfaces "None" from .alleles as if it were an allele. Collapse
        # every spelling onto one, the way n_flank/c_flank are.
        out["allele"] = out["allele"].where(
            stated_values(out["allele"]), ""
        ).astype(str)
        out["peptide_length"] = out["peptide_length"].astype(int)
        out["kind"] = out["kind"].astype(str)
        # Version strings may look numeric ("1.0") and get coerced by
        # pandas on TSV/CSV reload — force to str so the invariant
        # compares the same shape on both sides of a round-trip.
        out["prediction_method_name"] = out["prediction_method_name"].astype(str)
        out["predictor_version"] = out["predictor_version"].astype(str)

        # The numeric value columns are float64 whatever they hold. Left
        # to pandas they come out object when every entry is absent and
        # float64 otherwise, so a cache's dtypes depended on its
        # contents: two shards of one table could disagree, which made
        # concat's dtype result depend on which shard was read first.
        for column in ("score", "affinity", "percentile_rank", "value"):
            if column in out.columns:
                numeric = pd.to_numeric(out[column], errors="coerce")
                invalid = stated_values(out[column]) & numeric.isna()
                if invalid.any():
                    examples = out.loc[invalid, column].head(3).tolist()
                    raise ValueError(
                        f"CachedPredictor: column {column!r} has "
                        f"{int(invalid.sum())} non-numeric value(s), for "
                        f"example {examples}."
                    )
                out[column] = numeric.astype("float64")
        return out

    @staticmethod
    def _unique_version_pair(df: pd.DataFrame) -> tuple:
        pairs = df[["prediction_method_name", "predictor_version"]].drop_duplicates()
        if len(pairs) == 0:
            raise ValueError(
                "CachedPredictor: empty DataFrame has no "
                "(prediction_method_name, predictor_version) pair."
            )
        if len(pairs) > 1:
            pair_list = ", ".join(
                f"({r.prediction_method_name!r}, {r.predictor_version!r})"
                for r in pairs.itertuples(index=False)
            )
            raise ValueError(
                f"CachedPredictor rows span multiple "
                f"(prediction_method_name, predictor_version) pairs: "
                f"{pair_list}.  A single cache must hold predictions from "
                f"exactly one model version."
            )
        row = pairs.iloc[0]
        return row["prediction_method_name"], row["predictor_version"]

    @staticmethod
    def _row_key_from_values(
        peptide,
        allele,
        peptide_length,
        kind,
        n_flank,
        c_flank,
        allele_set=None,
        prediction_flanks_supplied=None,
        prediction_mhc_dependence=None,
        prediction_n_flank_limit=None,
        prediction_c_flank_limit=None,
        peptide_inference_identity=None,
    ):
        """Composite cache key from already-extracted row values.

        ``allele_set`` goes through the same not-stated rule the rest of
        topiary uses, so a genotype column that has been through
        ``astype(str)`` — carrying ``"nan"`` where it carried ``NaN`` —
        keys the same as a genuinely blank one. Two spellings of "no
        genotype" must not be two cache entries.
        """
        return (
            str(peptide),
            str(allele),
            int(peptide_length),
            str(kind),
            _flank_key(n_flank),
            _flank_key(c_flank),
            _allele_set_key(allele_set),
            _flank_flag(prediction_flanks_supplied),
            _dependence_tag(prediction_mhc_dependence) or "",
            *prediction_flank_limits(dict(prediction_n_flank_limit=prediction_n_flank_limit,
                                          prediction_c_flank_limit=prediction_c_flank_limit)),
            str(peptide_inference_identity).strip() if is_stated(peptide_inference_identity) else "",
        )

    @classmethod
    def _row_keys_from_frame(cls, df: pd.DataFrame):
        """Yield cache keys by walking columns, not materialized row dicts."""
        n = len(df)
        n_flanks = (
            df["n_flank"].to_numpy(copy=False)
            if "n_flank" in df.columns
            else repeat(None, n)
        )
        c_flanks = (
            df["c_flank"].to_numpy(copy=False)
            if "c_flank" in df.columns
            else repeat(None, n)
        )
        allele_sets = (
            df["allele_set"].to_numpy(copy=False)
            if "allele_set" in df.columns
            else repeat(None, n)
        )
        flank_flags = (
            df["prediction_flanks_supplied"].to_numpy(copy=False)
            if "prediction_flanks_supplied" in df else repeat(None, n)
        )
        modes = (
            df["prediction_mhc_dependence"].to_numpy(copy=False)
            if "prediction_mhc_dependence" in df else repeat(None, n)
        )
        peptide_ids = (
            df["peptide_inference_identity"].to_numpy(copy=False)
            if "peptide_inference_identity" in df.columns
            else repeat(None, n)
        )
        for values in zip(
            df["peptide"].to_numpy(copy=False),
            df["allele"].to_numpy(copy=False),
            df["peptide_length"].to_numpy(copy=False),
            df["kind"].to_numpy(copy=False),
            n_flanks,
            c_flanks,
            allele_sets,
            flank_flags,
            modes,
            df["prediction_n_flank_limit"].to_numpy(copy=False) if "prediction_n_flank_limit" in df else repeat(None, n),
            df["prediction_c_flank_limit"].to_numpy(copy=False) if "prediction_c_flank_limit" in df else repeat(None, n),
            peptide_ids,
        ):
            yield cls._row_key_from_values(*values)

    @classmethod
    def _build_index(cls, df: pd.DataFrame) -> tuple[dict, dict]:
        """Build ``(peptide, allele, peptide_length, kind, n_flank,
        c_flank) → row_position`` index.  The full key lets a single cache
        hold multiple kinds per (peptide, allele) — and, within a kind
        that depends on flanking context (mhcflurry processing and
        presentation), distinguish the same peptide at different
        source-protein positions.

        Store integer row positions rather than row dictionaries so
        whole-proteome caches do not duplicate every row in Python
        objects. A separate prefix index keeps batch lookups O(matches)
        instead of scanning all keys.
        """
        index = {}
        for pos, key in enumerate(cls._row_keys_from_frame(df)):
            index[key] = pos
        prefix_index: dict[tuple, list[int]] = {}
        for key, pos in index.items():
            prefix_index.setdefault(key[:3], []).append(pos)
        return index, prefix_index

    # --- mhctools protocol ------------------------------------------

    @property
    def alleles(self) -> list[str]:
        """Alleles selected for contextual occurrence queries.

        Returns
        -------
        list of str
            The assigned canonical allele set, or by default the union of
            cached alleles/genotypes and fallback alleles. Assign a sequence
            to select one genotype from a multi-genotype cache; assigning None
            restores the union. Contextual exact-peptide and protein-scan
            queries both honor this selection. Legacy flat peptide lookups
            still return all stored alleles and contexts. Selection is not a
            coverage guarantee.

        Allele-free rows are excluded: a row with no allele is not a
        row about an allele, and reporting its blank key here would
        offer callers an allele they cannot predict for.
        """
        if self._requested_alleles is not None:
            return list(self._requested_alleles)
        column = self._df["allele"]
        a = set(column[stated_values(column)].unique().tolist())
        if "allele_set" in self._df:
            for genotype in self._df.allele_set:
                if is_stated(genotype):
                    a.update(split_allele_set(genotype))
        if self.fallback is not None:
            a.update(getattr(self.fallback, "alleles", []))
        return sorted(a)

    @alleles.setter
    def alleles(self, values: Iterable[str] | None) -> None:
        """Select query alleles/genotype; None restores the available union."""
        if values is None:
            self._requested_alleles = None
            return
        if isinstance(values, str):
            raise ValueError("alleles must be a sequence, not one string")
        parsed = tuple(sorted({canonical_allele_name(value) for value in values}))
        if not parsed:
            raise ValueError("alleles must be nonempty; use None to restore defaults")
        self._requested_alleles = parsed

    @property
    def available_peptide_lengths(self) -> list[int]:
        """Lengths stored in the cache or advertised by its fallback.

        Returns
        -------
        list of int
            Sorted unique lengths, independent of the selected scan lengths.
            An empty cache contributes no lengths. This is not a guarantee
            that every peptide, allele, or context at each length is covered;
            individual queries still check coverage.
        """
        lengths = set(int(x) for x in self._df["peptide_length"].unique().tolist())
        if self.fallback is not None:
            lengths.update(getattr(self.fallback, "default_peptide_lengths", []))
        return sorted(lengths)

    @property
    def default_peptide_lengths(self) -> list[int]:
        """Selected protein-window lengths, initially all available lengths.

        Returns
        -------
        list of int
            A fresh list of lengths used by :meth:`predict_proteins_dataframe`.

        Notes
        -----
        Assign an iterable of positive integers to select a covered subset;
        an empty iterable, invalid length, or unavailable length raises
        ``ValueError``. Assign ``None`` to restore all available lengths.
        Selection leaves stored rows and scores intact. Explicit peptides
        passed to :meth:`predict_peptides_dataframe` are still queried as-is,
        irrespective of the protein-window selection. Saving a cache persists
        its rows, not this per-run selection.
        """
        if self._requested_peptide_lengths is None:
            return self.available_peptide_lengths
        return list(self._requested_peptide_lengths)

    @default_peptide_lengths.setter
    def default_peptide_lengths(self, lengths: Iterable[int] | None) -> None:
        if lengths is None:
            self._requested_peptide_lengths = None
            return
        requested = list(lengths)
        if not requested or any(
            isinstance(length, bool) or not isinstance(length, Integral) or length <= 0
            for length in requested
        ):
            raise ValueError("Peptide lengths must be a non-empty iterable of positive integers.")
        requested = sorted(set(int(length) for length in requested))
        available = self.available_peptide_lengths
        missing = sorted(set(requested) - set(available))
        if missing:
            raise ValueError(
                f"Requested peptide lengths {missing} are not available; "
                f"the cache and its fallback cover {available}. "
                "Re-predict at the lengths you need, or omit the length "
                "selection to use the available lengths."
            )
        self._requested_peptide_lengths = tuple(requested)

    def kind_support(self) -> dict[str, dict[str, Any]]:
        """MHC context for kinds present in the cache.

        Mirrors ``mhctools.BasePredictor.kind_support()``. If a fallback is
        configured, its declared kinds are included even before any rows are
        cached. Explicit cached MHC-dependence metadata takes precedence;
        otherwise the fallback declaration, stored genotype and known kind
        semantics resolve dependence. Legacy unresolved kinds retain the
        ``single_allele`` / class I default. Conflicting explicit modes raise;
        a cache query cannot guess which model configuration the caller meant.
        """
        cached_kinds = self._cache_kinds()
        fallback_support = {}
        if self.fallback is not None and hasattr(self.fallback, "kind_support"):
            fallback_support = {str(getattr(kind, "value", kind)): spec
                                for kind, spec in self.fallback.kind_support().items()}
        support = {}
        for kind in sorted(set(cached_kinds) | set(fallback_support)):
            rows = self._df.loc[self._df.kind.eq(kind)]
            if "prediction_mhc_dependence" in rows and rows.prediction_mhc_dependence.notna().any():
                dependence = mhc_dependence(kind, rows=rows.rename(columns={
                    "prediction_mhc_dependence": "source_prediction_mhc_dependence"}))
                support[kind] = dict(fallback_support.get(kind, {
                    "mhc_class": "none" if dependence == "none" else "I"}))
                support[kind]["mhc_dependence"] = dependence
            elif kind in fallback_support:
                support[kind] = dict(fallback_support[kind])
            elif KIND_MHC_DEPENDENCE.get(kind) == "none":
                support[kind] = {"mhc_dependence": "none", "mhc_class": "none"}
            elif "allele_set" in rows and stated_values(rows.allele_set).any():
                support[kind] = {"mhc_dependence": mhc_dependence(kind, rows=rows), "mhc_class": "I"}
            else:
                support[kind] = {"mhc_dependence": "single_allele", "mhc_class": "I"}
        return support

    @property
    def supported_kinds(self) -> tuple[str, ...]:
        return tuple(self.kind_support())

    def _cache_alleles(self):
        if self._alleles_cache is None:
            self._alleles_cache = sorted(set(self._df["allele"].unique().tolist()))
        return self._alleles_cache

    @staticmethod
    def _row_mhc_scope(row):
        dependence = row_mhc_dependence(
            row["kind"],
            allele=row.get("allele"),
            allele_set=row.get("allele_set"),
            source_dependence=row.get("prediction_mhc_dependence"),
            has_allele_field="allele" in row,
        )
        return dependence, prediction_mhc_scope(
            row["allele"], dependence=dependence, allele_set=row.get("allele_set"))

    def _selected_cache_rows(self, peptide, length):
        """Stored rows for one peptide within the selected MHC scope."""
        rows = [row for allele in self._cache_alleles()
                for row in self._lookup_by_prefix(peptide, allele, length)]
        if self._requested_alleles is None:
            return rows
        selected = {
            prediction_mhc_scope(allele, dependence="single_allele")
            for allele in self._requested_alleles}
        haplotype = prediction_mhc_scope(
            None, dependence="haplotype", allele_set=self._requested_alleles)
        retained = []
        for row in rows:
            dependence, scope = self._row_mhc_scope(row)
            if (dependence == "none"
                    or dependence == "single_allele" and scope in selected
                    or dependence == "haplotype" and scope == haplotype):
                retained.append(row)
        return retained

    def predict_peptides_dataframe(
        self, peptides: Iterable[Any],
    ) -> pd.DataFrame:
        """Return one row per ``(peptide, allele, kind)`` — every kind
        the cache carries for a given ``(peptide, allele)`` produces
        its own row.  mhcflurry's class1_presentation pipeline stores
        three kinds per key (affinity + presentation + processing);
        NetMHCpan ``-BA`` stores two (affinity + elution score).  This
        matches the shape ``mhctools.predict_proteins_dataframe`` emits.

        Accepts plain peptide strings (legacy natural-peptide shorthand)
        and :class:`mhctools.PeptideInput` records. Chemically distinct
        forms (changed ``n_term``, ``c_term``, ``attachments``, or
        :class:`mhctools.PeptideContext`) never share a cache identity or
        substitute for one another. Repeated occurrences sharing an
        ``inference_identity_sha256`` reuse cached inference while
        retaining each requested occurrence's own provenance.

        Misses are resolved through ``self.fallback`` (which merges
        into the cache) if set; else raise ``CachedPredictorCoverageError``.
        """
        items: list[tuple[str | PeptideInput, str, str]] = []
        for item in peptides:
            if isinstance(item, PeptideInput):
                items.append((item, item.sequence, str(item.inference_identity_sha256)))
            elif isinstance(item, str):
                items.append((str(item), str(item), ""))
            else:
                raise TypeError(
                    "predict_peptides_dataframe expects peptide strings or "
                    f"mhctools.PeptideInput; got {type(item).__name__}"
                )

        query_alleles = self._cache_alleles()
        if self.fallback is not None:
            query_alleles = sorted(
                set(query_alleles)
                | set(getattr(self.fallback, "alleles", []))
            )

        # Identify items with at least one missing (peptide, allele,
        # chemistry/context) across any known kind.
        missed_by_key: dict[tuple[str, str], str | PeptideInput] = {}
        for item, sequence, identity in items:
            length = len(sequence)
            if not query_alleles:
                if self.fallback is not None:
                    missed_by_key.setdefault((sequence, identity), item)
                continue
            for allele in query_alleles:
                matches = [
                    row for row in self._lookup_by_prefix(sequence, allele, length)
                    if prediction_peptide_input_matches(row, item)
                ]
                if not matches:
                    missed_by_key.setdefault((sequence, identity), item)
                    break

        # Resolve misses through fallback (populates self._index in place).
        if missed_by_key:
            ordered_misses = [
                missed_by_key[key] for key in sorted(missed_by_key)
            ]
            self._fallback_resolve(ordered_misses)
            query_alleles = self._cache_alleles()
            if self.fallback is not None:
                query_alleles = sorted(
                    set(query_alleles)
                    | set(getattr(self.fallback, "alleles", []))
                )

        # Assemble output — every cache row matching (peptide, allele,
        # chemistry/context) across every kind + flank combo.
        rows = []
        for item, sequence, identity in items:
            length = len(sequence)
            for allele in query_alleles:
                for matched in self._lookup_by_prefix(sequence, allele, length):
                    if not prediction_peptide_input_matches(matched, item):
                        continue
                    row = dict(matched)
                    if isinstance(item, PeptideInput):
                        row["peptide_input"] = normalize_python_types(item.to_dict())
                        row["peptide_inference_identity"] = identity
                        row["peptide_offset"] = item.source_start
                        if item.source_sequence_name is not None:
                            row["source_sequence_name"] = item.source_sequence_name
                    rows.append(row)

        if not rows:
            return pd.DataFrame(columns=list(_CACHE_COLUMNS))
        return pd.DataFrame(rows).reindex(columns=list(_CACHE_COLUMNS))

    def _lookup_by_prefix(self, peptide, allele, length):
        """Return every cached row matching ``(peptide, allele,
        peptide_length)`` — all kinds and flank contexts."""
        prefix = (str(peptide), str(allele), int(length))
        row_positions = self._prefix_index.get(prefix, [])
        if not row_positions:
            return []
        col_arrays = self._col_arrays
        if col_arrays is None:
            col_arrays = tuple(
                (col, self._df[col].to_numpy(copy=False))
                for col in self._df.columns
            )
            self._col_arrays = col_arrays
        return [
            {col: arr[pos] for col, arr in col_arrays}
            for pos in row_positions
        ]

    def _cache_kinds(self):
        """Distinct kinds present in the cache, sorted.

        The one definition, so :meth:`kind_support` and anything else
        asking "which kinds does this cache hold" cannot answer it
        differently.  ``_normalize`` already casts the column to ``str``;
        the coercion here is insurance for a frame that reached this
        some other way.
        """
        return sorted({str(k) for k in self._df["kind"].unique().tolist()})

    # mhctools compat: some code paths probe for ``predict_dataframe``.
    predict_dataframe = predict_peptides_dataframe

    def predict_contextual_peptides_dataframe(
        self, peptides: Iterable[str], *,
        n_flanks: Iterable[str] | None = None,
        c_flanks: Iterable[str] | None = None,
        peptide_inputs: Iterable[Any] | None = None,
    ) -> pd.DataFrame:
        """Query exact peptides at one explicitly selected prediction context.

        Parameters
        ----------
        peptides : iterable of str
            Exact sequences to score, including repeated sequences. Empty
            input returns an empty frame without calling the fallback.
        n_flanks, c_flanks : sequence of str, optional
            Parallel upstream/downstream context. Both must be present or
            absent; empty strings mean known termini. Omitting both explicitly
            selects peptide-only predictions, never a different stored flank.
        peptide_inputs : iterable of mhctools.PeptideInput, mapping, or None, optional
            Parallel exact chemical/context specifications. When supplied for
            an entry, cache matching requires exact agreement on
            ``inference_identity_sha256`` in addition to flanking context and
            MHC scope; missing stored chemistry never satisfies an explicit
            ``PeptideInput``.

        Returns
        -------
        pandas.DataFrame
            One row for each requested peptide, declared kind and MHC scope.
            ``alleles`` selects the per-allele set or full haplotype; assign it
            after loading to select a genotype from a multi-genotype cache.
            Missing kind/allele/context coverage raises
            CachedPredictorCoverageError, or is computed by the configured
            fallback with its version checked before insertion. Existing
            measurements are retained. Queries never scan extra peptides.

        Notes
        -----
        This entry point is used by ``predict_peptide_occurrences``. The
        legacy ``predict_peptides_dataframe`` / ``predict_dataframe`` lookup
        deliberately returns all stored flank contexts instead.
        Unknown legacy flanks cannot satisfy a known-context request.
        """
        if isinstance(peptides, str):
            raise ValueError("peptides must be a sequence, not one string")
        peptides = list(peptides)
        if any(not isinstance(p, str) or not p.strip() for p in peptides):
            raise ValueError("peptides must contain nonempty strings")
        if (n_flanks is None) != (c_flanks is None):
            raise ValueError("Supply both n_flanks and c_flanks or neither")
        supplied = n_flanks is not None
        n_contexts: Sequence[str | None]
        c_contexts: Sequence[str | None]
        if n_flanks is not None and c_flanks is not None:
            if isinstance(n_flanks, str) or isinstance(c_flanks, str):
                raise ValueError("Flanks must be parallel sequences of strings")
            n_contexts = list(n_flanks)
            c_contexts = list(c_flanks)
            if len(n_contexts) != len(peptides) or len(c_contexts) != len(peptides):
                raise ValueError("Flanks must align positionally with peptides")
            if not all(isinstance(v, str) for v in (*n_contexts, *c_contexts)):
                raise ValueError("Known flanks must be strings; empty strings mean termini")
        else:
            n_contexts = c_contexts = [None] * len(peptides)
        parsed_inputs: list[PeptideInput | None]
        if peptide_inputs is not None:
            if isinstance(peptide_inputs, (str, PeptideInput, Mapping)):
                raise ValueError("peptide_inputs must be a parallel sequence")
            raw_peptide_inputs = list(peptide_inputs)
            if len(raw_peptide_inputs) != len(peptides):
                raise ValueError("peptide_inputs must align positionally with peptides")
            parsed_inputs = []
            for peptide, raw_item in zip(peptides, raw_peptide_inputs):
                parsed = coerce_peptide_input(raw_item)
                if parsed is not None and parsed.sequence != peptide:
                    raise ValueError(
                        f"peptide_input.sequence {parsed.sequence!r} disagrees "
                        f"with peptide {peptide!r}"
                    )
                parsed_inputs.append(parsed)
        else:
            parsed_inputs = [None] * len(peptides)
        if not peptides:
            return pd.DataFrame(columns=list(_CACHE_COLUMNS))
        support = self.kind_support()
        if not support or any(spec.get("mhc_dependence") not in {"none", "single_allele", "haplotype"}
                              for spec in support.values()):
            raise ValueError("Contextual cache queries require declared prediction kinds and MHC dependence")
        alleles = self.alleles
        if any(spec["mhc_dependence"] != "none" for spec in support.values()) and not alleles:
            raise ValueError("Allele-dependent cache queries require configured alleles")
        requests = list(zip(peptides, n_contexts, c_contexts, parsed_inputs))

        def contextual_rows(cache, peptide, n_flank, c_flank, peptide_input):
            rows = pd.DataFrame(
                cache._selected_cache_rows(peptide, len(peptide)), columns=cache._df.columns)
            target = peptide_input if peptide_input is not None else peptide
            return rows.loc[[
                prediction_flanks_match(row, n_flank=n_flank, c_flank=c_flank)
                and prediction_peptide_input_matches(row, target)
                for row in rows.to_dict("records")
            ]]

        def lookup(cache):
            output, missing = [], []
            for peptide, n_flank, c_flank, peptide_input in requests:
                contextual = contextual_rows(cache, peptide, n_flank, c_flank, peptide_input)
                for kind, spec in support.items():
                    dependence = spec["mhc_dependence"]
                    expected = alleles if dependence == "single_allele" else [None]
                    candidates = contextual.loc[contextual.kind.eq(kind)]
                    for allele in expected:
                        scope = prediction_mhc_scope(allele, dependence=dependence, allele_set=alleles)
                        matching = candidates.loc[[cache._row_mhc_scope(row)[1] == scope
                                                   for row in candidates.to_dict("records")]]
                        if matching.empty:
                            missing.append((peptide, n_flank, c_flank, peptide_input))
                            continue
                        values = [c for c in PREDICTION_VALUE_COLUMNS if c in matching]
                        if len(_distinct_cache_rows(matching[values])) > 1:
                            raise ValueError(f"Ambiguous cached predictions for {peptide}/{kind}/{scope}")
                        selected = matching.iloc[0].to_dict()
                        if dependence == "none":
                            selected["allele"] = ""
                        # Source annotations may retain flanks even when the
                        # recorded inference explicitly omitted them. Report
                        # the queried inference context without rewriting the store.
                        selected.update(n_flank=n_flank, c_flank=c_flank)
                        if peptide_input is not None:
                            selected["peptide_input"] = normalize_python_types(peptide_input.to_dict())
                            selected["peptide_inference_identity"] = str(peptide_input.inference_identity_sha256)
                        output.append(selected)
            deduped_missing = []
            seen_missing: set[tuple[str, str | None, str | None, str]] = set()
            for entry in missing:
                peptide, n_flank, c_flank, peptide_input = entry
                miss_key = (
                    peptide, n_flank, c_flank,
                    "" if peptide_input is None else str(peptide_input.inference_identity_sha256),
                )
                if miss_key not in seen_missing:
                    seen_missing.add(miss_key)
                    deduped_missing.append(entry)
            return output, deduped_missing

        output, missing = lookup(self)
        if missing and self.fallback is not None:
            if not callable(getattr(self.fallback, "kind_support", None)):
                raise TypeError("Contextual fallback must declare kind_support")
            fallback_support = {str(getattr(kind, "value", kind)): spec
                                for kind, spec in self.fallback.kind_support().items()}
            fallback_alleles = getattr(self.fallback, "alleles", ())
            for kind, spec in fallback_support.items():
                if kind in support and spec["mhc_dependence"] != support[kind]["mhc_dependence"]:
                    raise ValueError("Fallback MHC dependence differs from the cached model")
                if spec["mhc_dependence"] == "haplotype" and prediction_mhc_scope(
                    None, dependence="haplotype", allele_set=fallback_alleles) != prediction_mhc_scope(
                        None, dependence="haplotype", allele_set=alleles):
                    raise ValueError("Fallback genotype differs from the requested genotype")
            # Use the public occurrence workflow for output validation, batched
            # execution (#826), and scope stamping, so fresh and fallback
            # inference cannot drift.
            from .peptide_occurrences import predict_peptide_occurrences

            records = []
            for index, (peptide, n_flank, c_flank, peptide_input) in enumerate(missing):
                rec: dict[str, Any] = dict(
                    prediction_id=str(index),
                    peptide=peptide,
                    n_flank=_flank_key(n_flank) if supplied else None,
                    c_flank=_flank_key(c_flank) if supplied else None,
                )
                if peptide_input is not None:
                    rec["peptide_input"] = peptide_input
                records.append(rec)
            fresh = predict_peptide_occurrences(records, self.fallback, use_flanks=supplied)
            # Stage updates on a detached copy so validation/coverage failures
            # never leave self._df mutated with conflicting or partial rows.
            trial = copy(self)
            trial._verify_fallback_version(fresh)
            normalized = self._normalize(fresh)
            conflicts = conflicting_predictions(normalized)
            if not conflicts.empty:
                raise ValueError(_conflict_message("Contextual fallback", conflicts))
            # A legacy row can answer the same query without carrying
            # the explicit metadata emitted by fresh inference. Retain
            # that measurement too, rather than introducing a second answer.
            def _norm_flank(val):
                if not supplied:
                    return None
                return _flank_key(val)

            existing = {
                (
                    row["peptide"],
                    _norm_flank(n_flank),
                    _norm_flank(c_flank),
                    row["kind"],
                    self._row_mhc_scope(row)[1],
                    row.get("peptide_inference_identity", ""),
                )
                for peptide, n_flank, c_flank, peptide_input in missing
                for row in contextual_rows(self, peptide, n_flank, c_flank, peptide_input).to_dict("records")
            }
            existing_keys = set(self._index)
            seen_novel_keys: set[tuple] = set()
            novel_mask: list[bool] = []
            for key, row in zip(
                self._row_keys_from_frame(normalized),
                normalized.to_dict("records"),
                strict=True,
            ):
                semantic = (
                    row["peptide"],
                    _norm_flank(row.get("n_flank")),
                    _norm_flank(row.get("c_flank")),
                    row["kind"],
                    self._row_mhc_scope(row)[1],
                    row.get("peptide_inference_identity", ""),
                )
                is_novel = (
                    key not in existing_keys
                    and key not in seen_novel_keys
                    and semantic not in existing
                )
                if is_novel:
                    seen_novel_keys.add(key)
                novel_mask.append(is_novel)
            novel = normalized.loc[novel_mask]
            if not novel.empty:
                combined = (
                    novel.copy()
                    if self._df.empty
                    else pd.concat([self._df, novel], ignore_index=True)
                )
                combined_conflicts = conflicting_predictions(combined)
                if not combined_conflicts.empty:
                    raise ValueError(
                        _conflict_message("Contextual fallback", combined_conflicts)
                    )
                trial._df = combined
                trial._index, trial._prefix_index = self._build_index(trial._df)
                trial._col_arrays = None
                trial._alleles_cache = None
            output, missing = lookup(trial)
            if missing:
                raise CachedPredictorCoverageError(
                    f"CachedPredictor: no complete kind/allele/context coverage for {missing[:5]!r}"
                )
            self._df = trial._df
            self._index = trial._index
            self._prefix_index = trial._prefix_index
            self._col_arrays = trial._col_arrays
            self._alleles_cache = trial._alleles_cache
            self.prediction_method_name = trial.prediction_method_name
            self.predictor_version = trial.predictor_version
        if missing:
            raise CachedPredictorCoverageError(
                f"CachedPredictor: no complete kind/allele/context coverage for {missing[:5]!r}"
            )
        return pd.DataFrame(output).reindex(columns=list(_CACHE_COLUMNS))

    def protein_window_flank_limits(self) -> tuple[int, int] | None:
        """Return conservative context limits for selecting original windows.

        Returns
        -------
        tuple of int or None
            Maximum declared N/C limits across stored rows and the fallback.
            Explicit peptide-only rows (including legacy blank context) need
            no flanks. Any unknown used context returns None. Observed strings
            never establish a missing limit. This declaration is for selection;
            stored rows retain their own inference flags and limits.
        """
        from .protein_inputs import protein_scan_flank_lengths

        limits = []
        columns = ["prediction_flanks_supplied", "prediction_n_flank_limit",
                   "prediction_c_flank_limit", "n_flank", "c_flank"]
        for row in self._df.reindex(columns=columns).drop_duplicates().to_dict("records"):
            flag = _flank_flag(row.get("prediction_flanks_supplied"))
            if flag is False or (flag is None and not any(_flank_key(row.get(c)) for c in ("n_flank", "c_flank"))):
                limits.append((0, 0))
            else:
                declared = prediction_flank_limits(row)
                if flag is None or None in declared:
                    return None
                n_limit, c_limit = declared
                assert n_limit is not None and c_limit is not None
                limits.append((n_limit, c_limit))
        if self.fallback is not None:
            declared = protein_scan_flank_lengths(self.fallback)
            if declared is None:
                return None
            limits.append(declared)
        return (max((n for n, _ in limits), default=0), max((c for _, c in limits), default=0))

    def predict_proteins_dataframe(
        self, name_to_sequence: Mapping[str, str], *, windows=None,
    ) -> pd.DataFrame:
        """Scan requested windows, filling missing contexts through a live scanner.

        Parameters
        ----------
        name_to_sequence : mapping of str to str
            Original named proteins. ``default_peptide_lengths`` selects the
            windows. Empty inputs and proteins shorter than every selected
            length return an empty frame without calling a fallback.
        windows : iterable of tuple, optional
            Explicit ``(source_name, offset, length)`` triples at the configured
            lengths. Only these original occurrences require coverage. A live
            fallback scores them with their original context; no full scan or
            artificial termini are introduced. Omit to scan all windows.

        Returns
        -------
        pandas.DataFrame
            Rows in ``PROTEIN_SCAN_COLUMNS``, with coordinates belonging to the
            requested proteins. Stored model inputs must match each occurrence;
            incompatible flanks or genotype scopes are never relabelled.

        Notes
        -----
        Without explicit ``windows``, a fallback with
        ``predict_proteins_dataframe`` scans each affected full protein once. Its complete output is validated before
        missing measurements are inserted. Original cache hits remain intact,
        and any failed scanner batch leaves this cache unchanged. The fallback's
        configuration is never mutated. Assigning :attr:`alleles` selects the
        same per-allele or haplotype scope as an exact-context query; assigning
        ``None`` restores every stored/fallback scope.

        Peptide-only fallbacks retain peptide-miss support, but cannot resolve a
        different stored flank context. Cache-only scans preserve sparse stored
        kinds/genotypes; a live fallback must cover its declared kinds and the
        requested alleles. Subsequent queries and file replay need no inference.
        """
        from .protein_predictions import _protein_windows

        lengths = self.default_peptide_lengths
        selected_windows = _protein_windows(name_to_sequence, lengths, windows)
        positions: dict[str, list[tuple[str, int, int]]] = {}
        for name, offset, length in selected_windows:
            peptide = name_to_sequence[name][offset:offset + length]
            positions.setdefault(peptide, []).append((name, offset, length))
        if not positions:
            return pd.DataFrame(columns=list(PROTEIN_SCAN_COLUMNS))
        scanner = getattr(self.fallback, "predict_proteins_dataframe", None)
        if not callable(scanner):
            # Keep the legacy peptide-only fallback contract, including strict
            # errors for stored context mismatches it cannot resolve, without
            # scanning the full cache 3x when fallback is absent or all covered (#984).
            expanded, unmatched, counts = self._scan_cached_occurrences(positions, name_to_sequence)
            _raise_on_uncovered_occurrences(expanded, unmatched, counts)
            query_alleles = self._cache_alleles()
            if self.fallback is not None:
                query_alleles = sorted(
                    set(query_alleles)
                    | set(getattr(self.fallback, "alleles", []))
                )
            missed_peptides: list[str] = []
            for peptide in sorted(positions):
                length = len(peptide)
                if not query_alleles:
                    if self.fallback is not None:
                        missed_peptides.append(peptide)
                    continue
                for allele in query_alleles:
                    if not any(
                        prediction_peptide_input_matches(row, peptide)
                        for row in self._lookup_by_prefix(peptide, allele, length)
                    ):
                        missed_peptides.append(peptide)
                        break
            if missed_peptides:
                self._fallback_resolve(missed_peptides)
                expanded, unmatched, counts = self._scan_cached_occurrences(
                    positions, name_to_sequence
                )
                _raise_on_uncovered_occurrences(expanded, unmatched, counts)
            return pd.DataFrame(expanded, columns=list(PROTEIN_SCAN_COLUMNS))

        if not callable(getattr(self.fallback, "kind_support", None)):
            raise TypeError("Protein fallback must declare kind_support")
        support = {str(getattr(kind, "value", kind)): spec
                   for kind, spec in self.fallback.kind_support().items()}
        if not support:
            raise ValueError("Protein fallback must declare at least one prediction kind")
        declared = self.kind_support()
        fallback_alleles = getattr(self.fallback, "alleles", ())
        scan_alleles = (list(self._requested_alleles)
                        if self._requested_alleles is not None else
                        sorted({allele for allele in self._cache_alleles() if allele}
                               | set(fallback_alleles)))
        for kind, spec in support.items():
            if spec.get("mhc_dependence") not in {"none", "single_allele", "haplotype"}:
                raise ValueError("Protein fallback must declare MHC dependence")
            if declared[kind]["mhc_dependence"] != spec["mhc_dependence"]:
                raise ValueError("Fallback MHC dependence differs from the cached model")
            if (self._requested_alleles is not None and spec["mhc_dependence"] == "haplotype"
                    and prediction_mhc_scope(
                        None, dependence="haplotype", allele_set=fallback_alleles)
                    != prediction_mhc_scope(
                        None, dependence="haplotype", allele_set=scan_alleles)):
                raise ValueError("Fallback genotype differs from the requested genotype")
        expanded, unmatched, counts = self._scan_cached_occurrences(positions, name_to_sequence)
        covered = {_coverage_key(row, row["source_sequence_name"], row["offset"]) for row in expanded}
        expected = covered | set(unmatched)
        for peptide, occurrences in positions.items():
            for kind, spec in support.items():
                mode = spec["mhc_dependence"]
                for allele in scan_alleles if mode == "single_allele" else [""]:
                    template = dict(peptide=peptide, allele=allele, kind=kind,
                                    prediction_mhc_dependence=mode,
                                    allele_set=(scan_alleles if self._requested_alleles is not None
                                                else fallback_alleles) if mode == "haplotype" else "")
                    for name, offset, _ in occurrences:
                        expected.add(_coverage_key(template, name, offset))
        missing = expected - covered
        if not missing:
            return pd.DataFrame(expanded, columns=list(PROTEIN_SCAN_COLUMNS))
        affected_names = {key[-2] for key in missing}
        affected = {name: sequence for name, sequence in name_to_sequence.items() if name in affected_names}
        affected_windows = None
        if windows is None:
            parameters = inspect.signature(scanner).parameters
            kwargs = {"peptide_lengths": lengths} if "peptide_lengths" in parameters else {}
            raw = self._conform_predictor_output(scanner(affected, **kwargs))
        else:
            from .protein_inputs import predict_protein_windows
            affected_windows = [window for window in selected_windows if window[0] in affected]
            raw = self._conform_predictor_output(
                predict_protein_windows(self.fallback, affected, affected_windows))
        # Work on a detached cache state: identity adoption, validation, and
        # coverage checks must all succeed before anything becomes a cache hit.
        trial = copy(self)
        trial._verify_fallback_version(raw)
        from .protein_predictions import validate_protein_predictions
        fresh = validate_protein_predictions(
            raw, affected, self.fallback, peptide_lengths=lengths, windows=affected_windows)
        normalized = self._normalize(fresh)
        conflicts = conflicting_predictions(normalized)
        if not conflicts.empty:
            raise ValueError(_conflict_message("Protein fallback", conflicts))
        novel = normalized.loc[[
            _coverage_key(row, row["source_sequence_name"], row["peptide_offset"]) in missing
            and key not in self._index
            for row, key in zip(normalized.to_dict("records"), self._row_keys_from_frame(normalized))]]
        trial._df = novel.copy() if self._df.empty else pd.concat([self._df, novel], ignore_index=True)
        trial._index, trial._prefix_index = self._build_index(trial._df)
        trial._col_arrays = None
        trial._alleles_cache = None
        result, remaining, remaining_counts = trial._scan_cached_occurrences(positions, name_to_sequence)
        actual = {_coverage_key(row, row["source_sequence_name"], row["offset"]) for row in result}
        _raise_on_uncovered_occurrences(result, remaining, remaining_counts)
        if expected - actual:
            raise CachedPredictorCoverageError("Protein fallback did not cover every requested kind, allele and occurrence")
        # A newly inserted general prediction must not introduce a conflicting
        # answer at an occurrence already covered by a more specific cache row.
        original: dict[tuple, list[dict[str, Any]]] = {}
        for row in expanded:
            original.setdefault(_coverage_key(row, row["source_sequence_name"], row["offset"]), []).append(row)
        for row in result:
            key = _coverage_key(row, row["source_sequence_name"], row["offset"])
            if key in original:
                measurements = [column for column in PREDICTION_VALUE_COLUMNS if column in row]
                if not any(all(group_token(row.get(column)) == group_token(old.get(column))
                               for column in measurements) for old in original[key]):
                    raise ValueError("Protein fallback conflicts with an existing occurrence prediction")
        self._df, self._index, self._prefix_index = trial._df, trial._index, trial._prefix_index
        self._col_arrays, self._alleles_cache = trial._col_arrays, trial._alleles_cache
        self.prediction_method_name, self.predictor_version = trial.prediction_method_name, trial.predictor_version
        return pd.DataFrame(result, columns=list(PROTEIN_SCAN_COLUMNS))

    def _scan_cached_occurrences(self, per_peptide_positions, name_to_sequence):
        """Read-only expansion and coverage bookkeeping for a protein query."""
        # Expand: one row per (peptide, allele) × (name, offset) matching
        # length.  Each output row describes the *requested* occurrence,
        # so every column saying where the peptide was found is rewritten
        # to that occurrence — as a unit.  Rewriting only some of them is
        # how this went wrong before: the row named the requested protein
        # while the coordinate and flanks still described the protein the
        # cache was built from.
        expanded = []
        unmatched_context: dict[tuple, list[dict[Any, Any]]] = {}
        # How many mismatched rows exist per key, independent of how
        # many :data:`_MAX_STORED_MISMATCHES_PER_KEY` actually keeps --
        # the cache's own uniqueness invariant makes every row under one
        # key a distinct flanking context (flanks are themselves part of
        # what makes two cache rows distinct), so this is exactly the
        # count of distinct contexts that failed to match, and the raised
        # error can say "(and N more)" truthfully even once the cap
        # drops the rows themselves.
        unmatched_counts: Counter[tuple] = Counter()
        for peptide in sorted(per_peptide_positions):
            positions = per_peptide_positions[peptide]
            for row in self._selected_cache_rows(peptide, len(peptide)):
                for (name, offset, length) in positions:
                    if int(row["peptide_length"]) != length:
                        continue
                    sequence = name_to_sequence[name]
                    if not prediction_matches_protein_context(row, sequence, offset):
                        # The cached score was computed with flanking
                        # residues this occurrence does not have, so it is a
                        # prediction about a different context.  Record it
                        # under its own kind and genotype: a cache mixing a
                        # flank-reading predictor with one that ignores
                        # flanks, or holding two genotypes' presentation
                        # calls, would otherwise count the occurrence as
                        # covered by whichever kind/genotype survived, and
                        # drop the other silently (#302).
                        key = _coverage_key(row, name, offset)
                        unmatched_counts[key] += 1
                        bucket = unmatched_context.setdefault(key, [])
                        # Capped rather than unbounded: every row here is
                        # read back only if the key stays uncovered, and
                        # only to list its flanking context in the raised
                        # error, so a handful is enough to report from
                        # without growing this dict without limit on a
                        # cache holding many mismatched flank contexts for
                        # one (peptide, allele, kind, allele_set).
                        if len(bucket) < _MAX_STORED_MISMATCHES_PER_KEY:
                            bucket.append(row)
                        continue
                    r = dict(row)
                    r.pop("peptide_offset", None)
                    r["source_sequence_name"] = name
                    r["offset"] = offset
                    if _flank_flag(row.get("prediction_flanks_supplied")) is False:
                        # These are annotations, not model inputs. Rebind them to
                        # the queried occurrence without changing the stored row.
                        n, c = len(_flank_key(row.get("n_flank"))), len(_flank_key(row.get("c_flank")))
                        r["n_flank"] = sequence[max(0, offset - n):offset]
                        r["c_flank"] = sequence[offset + length:offset + length + c]
                    expanded.append(r)

        return expanded, unmatched_context, unmatched_counts

    # --- fallback resolution ----------------------------------------

    def _fallback_resolve(self, peptides) -> None:
        """Run the fallback on ``peptides``, verify the version invariant,
        and merge results into ``self._df`` and ``self._index``.

        No return value — the caller re-reads from ``self._index``.
        """
        if self.fallback is None:
            missed_preview = [
                (
                    f"{item.sequence}(n_term={item.n_term}, c_term={item.c_term}, "
                    f"id={item.inference_identity_sha256[:12]})"
                    if isinstance(item, PeptideInput) else item
                )
                for item in peptides[:5]
            ]
            extra = _more_suffix(len(peptides), 5)
            raise CachedPredictorCoverageError(
                f"CachedPredictor: {len(peptides)} peptide(s) missed and "
                f"no fallback set.  Missed peptides: {missed_preview}{extra}."
            )

        if hasattr(self.fallback, "predict_dataframe"):
            fb_df = self.fallback.predict_dataframe(peptides)
        elif hasattr(self.fallback, "predict_peptides_dataframe"):
            fb_df = self.fallback.predict_peptides_dataframe(peptides)
        else:
            raise TypeError(
                f"fallback does not implement predict_peptides_dataframe "
                f"or predict_dataframe: {type(self.fallback).__name__}"
            )

        fb_df = self._conform_predictor_output(fb_df)
        self._verify_fallback_version(fb_df)
        new_rows = self._normalize(fb_df)
        conflicts = conflicting_predictions(new_rows)
        if not conflicts.empty:
            raise ValueError(_conflict_message("Fallback", conflicts))

        # Filter to only keys not already in the cache (and deduplicate any
        # repeated agreeing keys returned by the fallback).  The fallback
        # typically predicts across all its alleles for each missed
        # peptide; without this guard, a partial-allele cache (peptide
        # P present for allele A, missing for allele B) would see its
        # (P, A) row silently overwritten by the fallback's output
        # when (P, B) triggers a fallback call.  Preserve user intent.
        seen_new: set[tuple] = set()
        novel_keys: list[tuple] = []
        novel_mask: list[bool] = []
        for key in self._row_keys_from_frame(new_rows):
            is_novel = key not in self._index and key not in seen_new
            if is_novel:
                seen_new.add(key)
                novel_keys.append(key)
            novel_mask.append(is_novel)
        novel_rows = new_rows[novel_mask].copy()

        if len(novel_rows) == 0:
            return
        # Empty-cache mode: self._df is an empty all-NA frame from
        # __init__; concatenating through it trips a pandas FutureWarning.
        # Assign directly instead when there's nothing to preserve.
        # Because self._df is conflict-free, new_rows passed conflicting_predictions,
        # and every novel key is disjoint from self._index, appending novel_rows
        # preserves the conflict-free invariant in O(M) without rebuilding _index (#984).
        base_pos = len(self._df)
        if base_pos == 0:
            self._df = novel_rows.reset_index(drop=True)
        else:
            self._df = pd.concat(
                [self._df, novel_rows], ignore_index=True,
            )
        for offset, key in enumerate(novel_keys):
            pos = base_pos + offset
            self._index[key] = pos
            self._prefix_index.setdefault(key[:3], []).append(pos)
        self._col_arrays = None
        self._alleles_cache = None

    @staticmethod
    def _conform_predictor_output(df: pd.DataFrame) -> pd.DataFrame:
        """Coerce an mhctools predictor output frame into the cache
        column conventions: ``peptide_length`` not ``length``,
        ``prediction_method_name`` not ``predictor_name``, and
        ``predictor_version`` populated (NaN ok — still satisfies the
        required-column check)."""
        df = df.copy()
        if "peptide_length" not in df.columns and "length" in df.columns:
            df = df.rename(columns={"length": "peptide_length"})
        if "peptide_length" not in df.columns and "peptide" in df.columns:
            df["peptide_length"] = df["peptide"].str.len()
        if ("prediction_method_name" not in df.columns
                and "predictor_name" in df.columns):
            df = df.rename(columns={"predictor_name": "prediction_method_name"})
        if "predictor_version" not in df.columns:
            df["predictor_version"] = None
        return df

    def _verify_fallback_version(self, fb_df: pd.DataFrame):
        fb_pair = self._unique_version_pair(fb_df)
        prediction_model_identity(self._df, fb_df)

        # Empty-cache mode: adopt the fallback's identity on first call.
        if self.prediction_method_name is None:
            self.prediction_method_name, self.predictor_version = fb_pair
            return

        cache_pair = (self.prediction_method_name, self.predictor_version)
        # Names must match exactly — different predictors are different.
        if fb_pair[0] != cache_pair[0]:
            raise ValueError(
                f"CachedPredictor fallback predictor_name mismatch: "
                f"cache={cache_pair[0]!r}, fallback={fb_pair[0]!r}."
            )
        # Versions match if equal OR in the caller's equivalence set.
        if (fb_pair[1] != cache_pair[1]
                and fb_pair[1] not in self.also_accept_versions):
            raise ValueError(
                f"CachedPredictor fallback version mismatch: cache="
                f"({cache_pair[0]!r}, {cache_pair[1]!r}), fallback="
                f"({fb_pair[0]!r}, {fb_pair[1]!r}).  Mixing versions is "
                f"not allowed by default — pass "
                f"also_accept_versions={{{fb_pair[1]!r}}} at cache "
                f"construction to opt in to treating these as "
                f"interchangeable."
            )

    # --- persistence ------------------------------------------------

    def to_dataframe(self) -> pd.DataFrame:
        """Return a copy of the cache as a DataFrame (cache schema)."""
        return self._df.copy()

    def save(self, path: str | PathLike[str]) -> None:
        """Write Parquet or typed Topiary TSV/CSV, optionally gzip-compressed.

        Structured measurement contexts retain their original dictionary
        representation through Topiary's shared table codec.

        Raises ``ValueError`` if the cache has no identity yet — an
        empty cache built with only a fallback hasn't learned its
        ``(prediction_method_name, predictor_version)`` until the
        first query runs.  Saving in that state would produce a
        schema-only file that can't be round-tripped through
        :meth:`from_topiary_output`.
        """
        if self.prediction_method_name is None or len(self._df) == 0:
            raise ValueError(
                "CachedPredictor.save(): no rows to persist.  An empty "
                "cache built with `fallback=` learns its "
                "(prediction_method_name, predictor_version) identity "
                "from the fallback's output on the first query.  Run "
                "at least one query that populates the cache, then save."
            )
        path_str = str(path)
        if path_str.endswith((".parquet", ".pq")):
            from .io import to_parquet

            to_parquet(self._df, path)
        else:
            from .io import to_tsv, to_csv
            writer = to_tsv if path_str.endswith((".tsv", ".tsv.gz")) else to_csv
            writer(self._df, path)

    # --- loaders ----------------------------------------------------

    @classmethod
    def _prepare_dataframe_for_cache(
        cls,
        df: pd.DataFrame,
        *,
        prediction_method_name: Optional[str] = None,
        predictor_version: Optional[str] = None,
    ) -> pd.DataFrame:
        """Apply provenance fill-ins and column renames prior to cache normalization."""
        df = df.copy()
        for column, supplied in (
            ("prediction_method_name", prediction_method_name),
            ("predictor_version", predictor_version),
        ):
            if supplied is None:
                continue
            if not is_stated(supplied):
                raise ValueError(f"{column} must be a non-empty provenance value.")
            supplied = str(supplied)
            if column not in df.columns:
                df[column] = supplied
                continue
            stated = stated_values(df[column])
            recorded = set(df.loc[stated, column].astype(str))
            if recorded - {supplied}:
                raise ValueError(
                    f"Supplied {column} {supplied!r} conflicts with recorded "
                    f"values {sorted(recorded)!r}. Provenance arguments fill "
                    "missing cells; they do not relabel recorded predictions."
                )
            df[column] = df[column].where(stated, supplied)
        if "peptide_length" not in df.columns and "length" in df.columns:
            df = df.rename(columns={"length": "peptide_length"})
        if "peptide_length" not in df.columns and "peptide" in df.columns:
            df["peptide_length"] = df["peptide"].str.len()
        return df

    @staticmethod
    def _read_topiary_output_frame(path: str | PathLike[str]) -> pd.DataFrame:
        path_str = str(path)
        if path_str.endswith((".parquet", ".pq")):
            from .io import read_parquet

            return read_parquet(path).df
        from .io import read_tsv, read_csv

        reader = read_tsv if path_str.endswith((".tsv", ".tsv.gz")) else read_csv
        return reader(path).df

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        *,
        prediction_method_name: Optional[str] = None,
        predictor_version: Optional[str] = None,
        fallback: Any = None,
        also_accept_versions: Optional[Iterable[str]] = None,
    ) -> "CachedPredictor":
        """Construct a cache, filling missing provenance without relabeling it.

        Parameters
        ----------
        df : pandas.DataFrame
            Prediction rows. An empty frame requires a fallback predictor.
            The caller's frame is not modified.
        prediction_method_name, predictor_version : str, optional
            Provenance supplied by the caller for absent columns or unstated
            cells. Existing stated values must agree; conflicts raise
            ``ValueError`` rather than hiding mixed methods or versions.
            No identity is inferred from the currently installed software.
        fallback : predictor, optional
            Predictor to query for entries absent from the cache.
        also_accept_versions : iterable of str, optional
            Additional fallback versions explicitly accepted by the caller.

        Returns
        -------
        CachedPredictor
            Cache retaining the stored measurements and their provenance.
        """
        prepared = cls._prepare_dataframe_for_cache(
            df,
            prediction_method_name=prediction_method_name,
            predictor_version=predictor_version,
        )
        return cls(
            prepared, fallback=fallback, also_accept_versions=also_accept_versions,
        )

    @classmethod
    def from_topiary_output(
        cls, path: str | PathLike[str], *, fallback: Any = None,
        prediction_method_name: Optional[str] = None,
        predictor_version: Optional[str] = None,
        also_accept_versions: Optional[Iterable[str]] = None,
    ) -> "CachedPredictor":
        """Load saved prediction rows without inferring their historical identity.

        Parameters
        ----------
        path : str or path-like
            Topiary output in Parquet, CSV, TSV, or compressed TSV format.
            Extra pipeline columns are ignored; stored measurements are kept.
        prediction_method_name, predictor_version : str, optional
            Fill absent provenance as in :meth:`from_dataframe`. Existing
            stated values must agree; the current installation is not evidence
            of which model generated an archived file.
        fallback : predictor, optional
            Predictor to query for entries absent from the cache. An empty
            table without a fallback is rejected.
        also_accept_versions : iterable of str, optional
            Additional fallback versions explicitly accepted by the caller.

        Returns
        -------
        CachedPredictor
            Loaded predictions. Invalid tables raise ``ValueError`` naming
            the input path; file-access errors propagate unchanged.
        """
        path_str = str(path)
        try:
            df = cls._read_topiary_output_frame(path)
            return cls.from_dataframe(
                df, fallback=fallback,
                prediction_method_name=prediction_method_name,
                predictor_version=predictor_version,
                also_accept_versions=also_accept_versions,
            )
        except ValueError as error:
            raise ValueError(
                f"Could not load cache file {path_str!r} as topiary_output: {error}"
            ) from error

    @classmethod
    def from_tsv(
        cls,
        path: str | PathLike[str],
        *,
        columns: Optional[Mapping[str, str]] = None,
        sep: str = "\t",
        prediction_method_name: Optional[str] = None,
        predictor_version: Optional[str] = None,
        fallback: Any = None,
        also_accept_versions: Optional[Iterable[str]] = None,
    ) -> "CachedPredictor":
        """Generic tab- or comma-delimited loader for third-party
        prediction output.

        ``columns`` maps canonical cache column names to the column
        names actually present in the file, e.g.
        ``{"affinity": "ic50", "percentile_rank": "rank", "kind": "score_kind"}``.
        Pass ``sep=","`` for CSV files.

        The file **must** have a ``kind`` column per row (either
        natively or via the ``columns=`` mapping) — one of
        ``"pMHC_affinity"``, ``"pMHC_presentation"``,
        ``"pMHC_stability"``, ``"antigen_processing"``.  The DSL's
        ``Affinity.*`` / ``Presentation.*`` / ``Stability.*`` scopes
        dispatch on it.  A single-kind table is easy: add a ``kind``
        column with the same value on every row.  Multi-kind tables
        (e.g. affinity + presentation in the same file) work out of
        the box.
        """
        # Versions are identities, not numbers: 2.10 must not become 2.1.
        # Converters also leave missing-value interpretation to stated_values.
        if not columns and sep in ("\t", ","):
            from .io import read_tsv, read_csv
            df = (read_tsv if sep == "\t" else read_csv)(path).df
        else:
            # Skip leading Topiary/metadata '#' comment lines before reading (#980).
            path_str = str(path)
            opener = gzip.open if path_str.endswith(".gz") else open
            n_comment = 0
            with opener(path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if line.lstrip().startswith("#"):
                        n_comment += 1
                    else:
                        break
            df = pd.read_csv(path, sep=sep, skiprows=n_comment, converters={
                (columns or {}).get(column, column): str
                for column in ("prediction_method_name", "predictor_version", *MODEL_IDENTITY_COLUMNS)
            }, **_float_precision_kwargs())
        if columns:
            df = df.rename(columns={v: k for k, v in columns.items()})
        if "kind" not in df.columns:
            raise ValueError(
                f"Cache TSV {str(path)!r} requires a 'kind' column on every row "
                "(for example, pMHC_affinity). Add the column or map an existing "
                "one with columns={'kind': 'FILE_COLUMN'}; on the CLI use "
                "--mhc-cache-tsv-column kind=FILE_COLUMN."
            )
        return cls.from_dataframe(
            df,
            prediction_method_name=prediction_method_name,
            predictor_version=predictor_version,
            fallback=fallback,
            also_accept_versions=also_accept_versions,
        )

    @classmethod
    def from_mhcflurry(
        cls,
        path: str | PathLike[str],
        *,
        predictor_version: Optional[str] = None,
        fallback: Any = None,
        also_accept_versions: Optional[Iterable[str]] = None,
    ) -> "CachedPredictor":
        """Load mhcflurry-predict CSV output.

        Maps mhcflurry's ``mhcflurry_affinity`` /
        ``mhcflurry_affinity_percentile`` /
        ``mhcflurry_presentation_score`` columns onto the cache's
        canonical ``affinity`` / ``percentile_rank`` / ``score``.

        **mhcflurry-specific version note.** Unlike NetMHCpan (which
        bakes models into the binary), mhcflurry fetches model weights
        separately via ``mhcflurry-downloads fetch``.  Two systems with
        the same package version can produce different predictions if
        they have different model bundles installed.  The cache's
        ``predictor_version`` must capture both.

        When ``predictor_version`` is omitted, the loader auto-composes
        it via :func:`mhcflurry_composite_version` — e.g.
        ``"2.2.1+release-2.2.0"``.  Users never have to enumerate the
        installed model bundle manually.  Pass an explicit string only
        when you need a custom label.
        """
        df = pd.read_csv(path, **_float_precision_kwargs())
        # mhcflurry's wide-format output carries up to three kinds of
        # prediction per (peptide, allele) row: binding affinity,
        # presentation, antigen processing.  Explode into one row per
        # (peptide, allele, kind), skipping kinds whose columns aren't
        # populated.  The cache keys on the 4-tuple so all kinds
        # coexist cleanly.
        df = _explode_mhcflurry_kinds(df)
        if predictor_version is None:
            predictor_version = mhcflurry_composite_version()
        return cls.from_dataframe(
            df,
            prediction_method_name="mhcflurry",
            predictor_version=predictor_version,
            fallback=fallback,
            also_accept_versions=also_accept_versions,
        )

    # --- NetMHC-family loaders ---
    # Thin adapters over mhctools.parsing.*_stdout functions.  They
    # read an NetMHC-tool stdout capture, run the mhctools parser,
    # convert the resulting list[BindingPrediction] into a DataFrame
    # shaped for the cache, and hand off to from_dataframe.

    @classmethod
    def from_netmhcpan_stdout(
        cls,
        path: str | PathLike[str],
        *,
        predictor_version: Optional[str] = None,
        fallback: Any = None,
        also_accept_versions: Optional[Iterable[str]] = None,
    ) -> "CachedPredictor":
        """Load a NetMHCpan stdout capture (2.8 / 3 / 4 / 4.1).

        Uses ``mhctools.parsing.parse_netmhcpan_to_preds`` which auto-
        detects the version and returns **every kind** present in the
        output — a ``-BA`` run carries both binding-affinity and
        elution-score rows per (peptide, allele), and both land in the
        cache as separate ``pMHC_affinity`` + ``pMHC_presentation``
        rows.

        When ``predictor_version`` is omitted, the version string is
        parsed from the stdout preamble (e.g. ``"4.1b"``).
        """
        from mhctools.parsing import parse_netmhcpan_to_preds
        text = _read_text(path)
        if predictor_version is None:
            predictor_version = _version_from_header(text) or "unknown"
        preds = _call_mhctools_parser(
            parse_netmhcpan_to_preds,
            text,
            predictor_name="netmhcpan",
            predictor_version=predictor_version,
        )
        return cls.from_dataframe(
            _predictions_to_dataframe(preds),
            prediction_method_name="netmhcpan",
            predictor_version=predictor_version,
            fallback=fallback,
            also_accept_versions=also_accept_versions,
        )

    @classmethod
    def from_netmhc_stdout(
        cls,
        path: str | PathLike[str],
        *,
        version: str = "4",
        predictor_version: Optional[str] = None,
        fallback: Any = None,
        also_accept_versions: Optional[Iterable[str]] = None,
    ) -> "CachedPredictor":
        """Load a classic NetMHC stdout capture (3 / 4).

        ``version`` selects the parser: ``"3"`` or ``"4"``. ``"4.1"`` is
        refused: the mhctools parser it named read NetMHCpan 4.1 output and
        was removed in mhctools 4.5.4. Load NetMHCpan 4.1 output with
        :meth:`from_netmhcpan_stdout`.
        """
        from mhctools import parsing as _p
        parsers = {
            "3": _p.parse_netmhc3_stdout,
            "4": _p.parse_netmhc4_stdout,
        }
        if version == "4.1":
            raise ValueError(
                "NetMHC version '4.1' is not supported: there is no classic "
                "NetMHC 4.1 parser. For NetMHCpan 4.1 output use "
                "CachedPredictor.from_netmhcpan_stdout "
                "(--mhc-cache-format netmhcpan)."
            )
        if version not in parsers:
            raise ValueError(
                f"NetMHC version {version!r} not supported — choose "
                f"from {sorted(parsers)}."
            )
        text = _read_text(path)
        preds = _call_mhctools_parser(
            parsers[version],
            text,
            prediction_method_name="netmhc",
            classic_netmhc=True,
        )
        if predictor_version is None:
            predictor_version = _version_from_header(text) or version
        return cls.from_dataframe(
            _bindings_to_dataframe(preds, kind="pMHC_affinity"),
            prediction_method_name="netmhc",
            predictor_version=predictor_version,
            fallback=fallback,
            also_accept_versions=also_accept_versions,
        )

    @classmethod
    def from_netmhcpan_cons_stdout(
        cls,
        path: str | PathLike[str],
        *,
        predictor_version: Optional[str] = None,
        fallback: Any = None,
        also_accept_versions: Optional[Iterable[str]] = None,
    ) -> "CachedPredictor":
        """Load a NetMHCcons stdout capture (consensus of multiple
        methods)."""
        from mhctools.parsing import parse_netmhccons_stdout
        text = _read_text(path)
        preds = _call_mhctools_parser(
            parse_netmhccons_stdout,
            text,
            classic_netmhc=True,
        )
        if predictor_version is None:
            predictor_version = _version_from_header(text) or "unknown"
        return cls.from_dataframe(
            _bindings_to_dataframe(preds, kind="pMHC_affinity"),
            prediction_method_name="netmhccons",
            predictor_version=predictor_version,
            fallback=fallback,
            also_accept_versions=also_accept_versions,
        )

    @classmethod
    def from_netmhciipan_stdout(
        cls,
        path: str | PathLike[str],
        *,
        version: str = "4.3",
        mode: str = "elution_score",
        predictor_version: Optional[str] = None,
        fallback: Any = None,
        also_accept_versions: Optional[Iterable[str]] = None,
    ) -> "CachedPredictor":
        """Load a NetMHCIIpan stdout capture (class II).

        ``version`` selects the parser: ``"legacy"``, ``"4"``, or
        ``"4.3"`` (default — latest).  ``mode`` picks between
        ``"elution_score"`` (default, NetMHCIIpan 4+) and
        ``"binding_affinity"``.
        """
        from mhctools import parsing as _p
        parsers: dict[str, Callable[..., Any]] = {
            "legacy": _p.parse_netmhciipan_stdout,
            "4": _p.parse_netmhciipan4_stdout,
            "4.3": _p.parse_netmhciipan43_stdout,
        }
        if version not in parsers:
            raise ValueError(
                f"NetMHCIIpan version {version!r} not supported — "
                f"choose from {sorted(parsers)}."
            )
        text = _read_text(path)
        parser = parsers[version]
        # The legacy parser doesn't take mode; guard the call.
        if version == "legacy":
            preds = _call_mhctools_parser(parser, text)
        else:
            preds = _call_mhctools_parser(parser, text, mode=mode)
        if predictor_version is None:
            predictor_version = _version_from_header(text) or version
        kind = (
            "pMHC_presentation" if mode == "elution_score"
            else "pMHC_affinity"
        )
        return cls.from_dataframe(
            _bindings_to_dataframe(preds, kind=kind),
            prediction_method_name="netmhciipan",
            predictor_version=predictor_version,
            fallback=fallback,
            also_accept_versions=also_accept_versions,
        )

    # --- sharding ---

    @classmethod
    def concat(
        cls,
        caches: List["CachedPredictor"],
        *,
        on_overlap: Union[str, Callable] = "raise",
        fallback: Any = None,
        also_accept_versions: Optional[Iterable[str]] = None,
    ) -> "CachedPredictor":
        """Merge several CachedPredictors into one.

        All shards must share the same
        ``(prediction_method_name, predictor_version)`` — the core
        invariant applies across shards the same way it applies
        inside one.  Use ``also_accept_versions`` on the returned
        cache to widen what its fallback attachment will accept.

        Parameters
        ----------
        caches : list of CachedPredictor
            Shards to merge.  Must be non-empty.
        on_overlap : ``"raise"`` | ``"last"`` | ``"first"`` | callable
            Policy when two shards have the same
            ``(peptide, allele, peptide_length)`` key:

            - ``"raise"`` (default): refuse to merge, showing a
              sample of the conflicting keys.
            - ``"last"``: the later shard in ``caches`` wins.
            - ``"first"``: the earlier shard wins.
            - callable ``(row_a_dict, row_b_dict) -> row_dict``:
              user-supplied resolver, called pairwise per duplicate
              group.
        fallback : predictor, optional
            Attached to the merged cache for miss-resolution.
        """
        if not caches:
            raise ValueError("CachedPredictor.concat: no caches given.")

        # Mixed (name, version) across shards fails the core invariant
        # when we hand the combined df to the constructor below.
        #
        # Empty shards are dropped first: pandas warns that it will stop
        # ignoring them when deciding result dtypes, and an empty frame
        # has no rows to contribute either way. Dtypes of what remains
        # are settled by _normalize in the constructor below.
        frames = [c._df for c in caches if not c._df.empty]
        template = caches[0]._df.iloc[:0].copy()
        return cls._concat_normalized_frames(
            frames,
            template=template,
            on_overlap=on_overlap,
            fallback=fallback,
            also_accept_versions=also_accept_versions,
        )

    @classmethod
    def _concat_normalized_frames(
        cls,
        frames: list[pd.DataFrame],
        *,
        template: pd.DataFrame,
        on_overlap: Union[str, Callable] = "raise",
        fallback: Any = None,
        also_accept_versions: Optional[Iterable[str]] = None,
    ) -> "CachedPredictor":
        """Combine already-normalized shard frames with single-pass validation (#984)."""
        combined = pd.concat(frames, ignore_index=True) if frames else template
        key_cols = [c for c in PREDICTION_KEY_COLUMNS if c in combined.columns]
        # Check single-predictor identity and (method, version) invariants
        # before any overlap policy can discard the conflicting source.
        prediction_model_identity(combined)
        if combined.empty:
            return cls(
                combined,
                fallback=fallback,
                also_accept_versions=also_accept_versions,
            )
        method_name, predictor_version = cls._unique_version_pair(combined)

        # A repeated key is only a problem when the rows disagree, which
        # is the constructor's rule too, from the same function. concat
        # used to raise on any repeat: two shards sharing one identical
        # row made from_directory fail on a cache that was perfectly
        # consistent.
        if on_overlap == "raise":
            conflicts = conflicting_predictions(combined)
            if not conflicts.empty:
                raise ValueError(
                    _conflict_message("CachedPredictor.concat", conflicts)
                    + " Pass on_overlap='last' / 'first' / callable to "
                    "resolve them instead."
                )
            # Identical rows carry no information twice over; rows that
            # differ only in context do, so only exact duplicates go.
            combined = _distinct_cache_rows(combined).reset_index(drop=True)
            return cls._from_validated_frame(
                combined,
                prediction_method_name=method_name,
                predictor_version=predictor_version,
                fallback=fallback,
                also_accept_versions=also_accept_versions,
            )

        dup_mask = combined.duplicated(subset=key_cols, keep=False)
        if dup_mask.any():
            combined = cls._resolve_overlaps(
                combined, key_cols, dup_mask, on_overlap,
            )
        if callable(on_overlap):
            # A caller-supplied overlap resolver can return arbitrary dicts;
            # run full normalization and invariant validation on its output.
            return cls(
                combined,
                fallback=fallback,
                also_accept_versions=also_accept_versions,
            )
        combined = combined.reset_index(drop=True)
        return cls._from_validated_frame(
            combined,
            prediction_method_name=method_name,
            predictor_version=predictor_version,
            fallback=fallback,
            also_accept_versions=also_accept_versions,
        )

    @staticmethod
    def _resolve_overlaps(df, key_cols, dup_mask, on_overlap):
        if on_overlap == "raise":
            dupes = df[dup_mask][key_cols].drop_duplicates()
            sample = dupes.head(5).to_dict("records")
            extra = _more_suffix(len(dupes), 5)
            raise ValueError(
                f"CachedPredictor.concat: {len(dupes)} overlapping "
                f"{tuple(key_cols)} key(s) across "
                f"shards.  Sample: {sample}{extra}.  Pass "
                f"on_overlap='last' / 'first' / callable to resolve."
            )
        if on_overlap == "last":
            return df.drop_duplicates(subset=key_cols, keep="last")
        if on_overlap == "first":
            return df.drop_duplicates(subset=key_cols, keep="first")
        if callable(on_overlap):
            singletons = df[~dup_mask]
            resolved = []
            for _, group in df[dup_mask].groupby(key_cols, sort=False, dropna=False):
                rows = [r.to_dict() for _, r in group.iterrows()]
                merged = rows[0]
                for nxt in rows[1:]:
                    merged = on_overlap(merged, nxt)
                resolved.append(merged)
            return pd.concat(
                [singletons, pd.DataFrame(resolved)], ignore_index=True,
            )
        raise ValueError(
            f"CachedPredictor.concat: on_overlap must be 'raise', "
            f"'last', 'first', or a callable; got {on_overlap!r}."
        )

    @classmethod
    def from_directory(
        cls,
        path: str | PathLike[str],
        *,
        pattern: str = "*",
        on_overlap: Union[str, Callable] = "raise",
        fallback: Any = None,
        prediction_method_name: Optional[str] = None,
        predictor_version: Optional[str] = None,
        also_accept_versions: Optional[Iterable[str]] = None,
    ) -> "CachedPredictor":
        """Load matching topiary-output shards and concatenate them.

        Parameters
        ----------
        path : str or path-like
            Directory of saved Topiary predictions, not raw predictor output.
            A missing directory or a pattern matching no files raises
            ``ValueError``. Malformed tables name the offending shard.
        pattern : str, optional
            Glob passed to :meth:`pathlib.Path.glob`; defaults to all files.
        on_overlap : str or callable, optional
            Duplicate-key policy, following :meth:`concat` semantics.
        prediction_method_name, predictor_version : str, optional
            Fill missing provenance in each shard via :meth:`from_topiary_output`.
            Conflicting recorded values are refused, not overwritten.
        fallback : predictor, optional
            Predictor to query for entries absent from the combined cache.
        also_accept_versions : iterable of str, optional
            Additional fallback versions explicitly accepted by the caller.

        Returns
        -------
        CachedPredictor
            Combined cache. All shards must agree on method and version;
            separate files do not relax the single-identity invariant.
        """
        directory = Path(path)
        if not directory.is_dir():
            raise ValueError(
                f"CachedPredictor.from_directory: {path!r} is not a "
                f"directory."
            )
        files = sorted(
            f for f in directory.glob(pattern) if f.is_file()
        )
        if not files:
            raise ValueError(
                f"CachedPredictor.from_directory: no files matching "
                f"{pattern!r} in {path!r}."
            )
        # Normalize and validate each shard's provenance without building a
        # throwaway index per shard, then validate and index once across the
        # concatenated table (#984).
        normalized_frames: list[pd.DataFrame] = []
        for f in files:
            path_str = str(f)
            try:
                raw_df = cls._read_topiary_output_frame(f)
                prepared = cls._prepare_dataframe_for_cache(
                    raw_df,
                    prediction_method_name=prediction_method_name,
                    predictor_version=predictor_version,
                )
                if len(prepared) == 0:
                    raise ValueError(
                        "CachedPredictor: pass either `df` (pre-loaded rows) "
                        "or `fallback` (a live predictor).  An empty cache "
                        "with no fallback has no way to answer queries."
                    )
                norm = cls._normalize(prepared)
                prediction_model_identity(norm)
                cls._unique_version_pair(norm)
                conflicts = conflicting_predictions(norm)
                if not conflicts.empty:
                    raise ValueError(_conflict_message("CachedPredictor", conflicts))
                normalized_frames.append(norm)
            except ValueError as error:
                raise ValueError(
                    f"Could not load cache file {path_str!r} as topiary_output: {error}"
                ) from error
        return cls._concat_normalized_frames(
            normalized_frames,
            template=normalized_frames[0].iloc[:0].copy(),
            on_overlap=on_overlap,
            fallback=fallback,
            also_accept_versions=also_accept_versions,
        )

    @classmethod
    def from_netmhcstabpan_stdout(
        cls,
        path: str | PathLike[str],
        *,
        predictor_version: Optional[str] = None,
        fallback: Any = None,
        also_accept_versions: Optional[Iterable[str]] = None,
    ) -> "CachedPredictor":
        """Load a NetMHCstabpan stdout capture (pMHC stability)."""
        from mhctools.parsing import parse_netmhcstabpan
        text = _read_text(path)
        preds = _call_mhctools_parser(parse_netmhcstabpan, text)
        if predictor_version is None:
            predictor_version = _version_from_header(text) or "unknown"
        return cls.from_dataframe(
            _bindings_to_dataframe(preds, kind="pMHC_stability"),
            prediction_method_name="netmhcstabpan",
            predictor_version=predictor_version,
            fallback=fallback,
            also_accept_versions=also_accept_versions,
        )
