# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Internal cache schema, peptide/flank identity, and conflict-checking helpers."""

from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping

import numpy as np
import pandas as pd
from mhctools import PeptideInput
from mhctools.unsupported_residue import UnsupportedResidueError

from .prediction_columns import MODEL_IDENTITY_COLUMNS
from .ranking import is_stated
from .serialization import normalize_python_types
from .wide import group_token


# Columns a cache row must carry so the core invariant and lookup work.
_REQUIRED_COLUMNS = (
    "peptide", "allele", "peptide_length", "kind",
    "prediction_method_name", "predictor_version",
)

# All columns the cache preserves on load and round-trip.
_CACHE_COLUMNS = (
    "peptide", "allele", "peptide_length", "kind",
    "score", "affinity", "percentile_rank", "value",
    "prediction_method_name", "predictor_version",
    *MODEL_IDENTITY_COLUMNS,
    # Provenance / context — carried through when the source file has
    # them.  n_flank / c_flank matter for mhcflurry's processing
    # prediction (flanking residues influence the score);
    # source_sequence_name + peptide_offset identify which protein +
    # position a peptide came from; sample_name discriminates multi-
    # sample inputs.  All optional; absent -> None.
    "source_sequence_name", "peptide_offset",
    "n_flank", "c_flank", "sample_name",
    # The genotype a haplotype-mode prediction was scored against; blank
    # for per-allele rows. Without it a cached presentation row reads as
    # a prediction for its deconvolved best allele.
    "allele_set",
    "prediction_flanks_supplied", "prediction_mhc_dependence",
    "prediction_n_flank_limit", "prediction_c_flank_limit",
    "measurement_context",
    # Administered chemical form and assay/model-input context from
    # mhctools.PeptideInput. ``peptide_inference_identity`` keys the cache on
    # sequence + terminal chemistry + attachments + PeptideContext while
    # keeping source occurrence provenance in ``peptide_input`` separate.
    "peptide_input", "peptide_inference_identity",
)

#: Columns a sliding-window protein scan emits, in mhctools' vocabulary.
#:
#: A protein scan answers "where does this peptide sit in the sequence I
#: just handed you", so the requested occurrence — not the occurrence the
#: cache happened to be built from — owns the coordinate. It is spelled
#: ``offset`` because that is what mhctools' protein-scan output calls it
#: and what :func:`topiary.predictor._normalize_prediction_frame` renames
#: to ``peptide_offset``; emitting the cached ``peptide_offset`` alongside
#: it would rename onto an existing column and produce two columns of the
#: same name, one of them describing a protein the caller never asked
#: about.
PROTEIN_SCAN_COLUMNS = tuple(
    column for column in _CACHE_COLUMNS if column != "peptide_offset"
) + ("offset",)

#: Columns carrying what was predicted, as opposed to which row it was.
#:
#: Two rows sharing a :data:`PREDICTION_KEY_COLUMNS` key must agree on
#: every one of these or the cache has two answers for one question.
#: Comparing a subset is how the first attempt at this failed: it left
#: ``affinity`` out, so caches disagreeing only about affinity merged
#: silently.
PREDICTION_VALUE_COLUMNS = (
    "score", "affinity", "percentile_rank", "value",
    "prediction_method_name", "predictor_version",
    *MODEL_IDENTITY_COLUMNS,
    "measurement_context",
)

#: Columns saying where a peptide was found, not what was predicted.
#:
#: Two rows may differ here and still be the same prediction -- one
#: peptide can occur in two proteins, or two samples. They are excluded
#: from the key for that reason, and excluded from the value comparison
#: for the same one: rows differing only here are not in conflict, and
#: dropping one of them loses provenance the caller put there. The first
#: attempt at this dropped them.
PREDICTION_CONTEXT_COLUMNS = (
    "source_sequence_name", "peptide_offset", "sample_name",
    "peptide_input",
)

#: The columns that decide whether two rows are the same prediction.
#:
#: Public because it is a decision a consumer has to agree with rather
#: than guess at: anyone building a cache table, de-duplicating one, or
#: checking whether two shards overlap needs the same answer topiary
#: uses, and a private copy of this tuple is a copy that drifts.
PREDICTION_KEY_COLUMNS = (
    "peptide", "allele", "peptide_length", "kind",
    "n_flank", "c_flank", "allele_set",
    "prediction_flanks_supplied", "prediction_mhc_dependence",
    "prediction_n_flank_limit", "prediction_c_flank_limit",
    "peptide_inference_identity",
)


def prediction_model_identity(*frames: pd.DataFrame) -> dict[str, str]:
    """Collect the stated software and weight identifiers for one predictor.

    Parameters
    ----------
    *frames : pandas.DataFrame
        One or more prediction batches for the same predictor. The software
        release and the trained weights can change independently.

    Returns
    -------
    dict of str to str
        Known fields from ``MODEL_IDENTITY_COLUMNS``. Empty or historical
        batches with no stated identity contribute nothing. This check
        never fills missing values on individual predictions.

    Raises
    ------
    ValueError
        If two batches or rows disagree on any stated identifier, even if
        they cover different peptides or have the same predictor version.
    """
    identity = {}
    for frame in frames:
        for field in MODEL_IDENTITY_COLUMNS:
            if field not in frame:
                continue
            for value in frame[field].unique():
                if not is_stated(value):
                    continue
                text = str(value).strip()
                previous = identity.setdefault(field, text)
                if previous != text:
                    raise ValueError(f"Conflicting {field} for one predictor: {previous!r} and {text!r}")
    return identity


def _clean_peptide_input_mapping(mapping: Mapping[Any, Any]) -> dict[str, Any]:
    """Normalize serialized Parquet/JSON structures for ``PeptideInput.from_dict``."""
    def _clean(value: Any, *, integer_field: bool = False) -> Any:
        if isinstance(value, np.ndarray):
            return [_clean(item) for item in value.tolist()]
        if isinstance(value, Mapping):
            return {
                str(k): _clean(v, integer_field=str(k) in {"source_start", "schema_version"})
                for k, v in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [_clean(item) for item in value]
        value = normalize_python_types(value)
        if isinstance(value, float) and math.isnan(value):
            return None
        if integer_field and isinstance(value, float) and not isinstance(value, bool):
            if math.isfinite(value) and value == int(value):
                return int(value)
        return value

    return _clean(mapping)


def coerce_peptide_input(value: Any) -> PeptideInput | None:
    """Validate and normalize a peptide chemical/context input, or return ``None``.

    Parameters
    ----------
    value : mhctools.PeptideInput, mapping, str, or None
        An exact :class:`mhctools.PeptideInput`, its serialized dictionary
        representation (including Parquet or typed CSV/TSV round-tripped
        mappings), a canonical peptide string shorthand, or a missing value
        (``None``, ``NaN``, ``pd.NA``, or blank string).

    Returns
    -------
    mhctools.PeptideInput or None
        Validated ``PeptideInput`` carrying exact sequence, terminal chemistry,
        attachments, optional :class:`mhctools.PeptideContext`, and source
        occurrence provenance. Missing values return ``None`` rather than
        inventing defaults.

    Raises
    ------
    TypeError
        If *value* is not a ``PeptideInput``, mapping, string, or missing value.
    ValueError
        If *value* carries invalid terminal chemistry, attachments, context,
        coordinates, or non-canonical residues.
    """
    if isinstance(value, PeptideInput):
        return value
    if isinstance(value, Mapping):
        return PeptideInput.from_dict(_clean_peptide_input_mapping(value))
    if isinstance(value, str):
        text = value.strip()
        if not text or not is_stated(text):
            return None
        return PeptideInput(text.upper())
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return None
    raise TypeError(
        "Expected mhctools.PeptideInput, serialized mapping, peptide string, "
        f"or None; got {type(value).__name__}"
    )


def peptide_chemical_identity(value: Any) -> str | None:
    """Return ``PeptideInput.chemical_identity_sha256`` or ``None`` when absent.

    Captures sequence, N-/C-terminal chemistry, and attachments only; excludes
    both :class:`mhctools.PeptideContext` and source occurrence provenance.

    Parameters
    ----------
    value : mhctools.PeptideInput, mapping, str, or None
        Input accepted by :func:`coerce_peptide_input`.

    Returns
    -------
    str or None
        SHA-256 hex digest of the chemical form, or ``None`` when *value* is
        missing.
    """
    parsed = coerce_peptide_input(value)
    return None if parsed is None else str(parsed.chemical_identity_sha256)


def peptide_inference_identity(value: Any) -> str | None:
    """Return ``PeptideInput.inference_identity_sha256`` or ``None`` when absent.

    Captures sequence, N-/C-terminal chemistry, attachments, and model-input
    :class:`mhctools.PeptideContext`, while excluding source occurrence
    provenance (``occurrence_id``, ``source_sequence_name``, ``source_start``,
    ``source_gene``, ``source_species``). This is the canonical cache-key
    identity used by :class:`CachedPredictor`.

    Parameters
    ----------
    value : mhctools.PeptideInput, mapping, str, or None
        Input accepted by :func:`coerce_peptide_input`.

    Returns
    -------
    str or None
        SHA-256 hex digest of the chemistry and model-input context, or
        ``None`` when *value* is missing.
    """
    parsed = coerce_peptide_input(value)
    return None if parsed is None else str(parsed.inference_identity_sha256)


def peptide_record_identity(value: Any) -> str | None:
    """Return ``PeptideInput.record_identity_sha256`` or ``None`` when absent.

    Captures the full :class:`mhctools.PeptideInput` record, including source
    occurrence provenance (``occurrence_id``, ``source_sequence_name``,
    ``source_start``, ``source_gene``, ``source_species``), so repeated
    epitopes at different source coordinates have distinct record identities.

    Parameters
    ----------
    value : mhctools.PeptideInput, mapping, str, or None
        Input accepted by :func:`coerce_peptide_input`.

    Returns
    -------
    str or None
        SHA-256 hex digest of the complete record, or ``None`` when *value* is
        missing.
    """
    parsed = coerce_peptide_input(value)
    return None if parsed is None else str(parsed.record_identity_sha256)


def _stored_peptide_inference_identity(prediction: Mapping[Any, Any] | pd.Series) -> str:
    """Extract and validate the stored ``peptide_inference_identity`` from a row."""
    raw_id = prediction.get("peptide_inference_identity")
    stored_id = str(raw_id).strip() if is_stated(raw_id) else ""
    raw_input = prediction.get("peptide_input")
    parsed: PeptideInput | None = None
    if raw_input is not None and not (pd.api.types.is_scalar(raw_input) and pd.isna(raw_input)):
        parsed = coerce_peptide_input(raw_input)
    if parsed is not None:
        derived = str(parsed.inference_identity_sha256)
        if stored_id and stored_id != derived:
            raise ValueError(
                "Prediction peptide_inference_identity disagrees with peptide_input"
            )
        return derived
    return stored_id


def prediction_peptide_input_matches(
    prediction: Mapping[Any, Any] | pd.Series,
    peptide_input: Any = None,
) -> bool:
    """Whether a cached prediction matches the requested peptide chemical/context form.

    Parameters
    ----------
    prediction : mapping
        A prediction row carrying optional ``peptide``, ``peptide_input``, and
        ``peptide_inference_identity`` fields.
    peptide_input : mhctools.PeptideInput, mapping, str, or None, optional
        - A ``PeptideInput`` (or serialized mapping) requires an exact match on
          ``inference_identity_sha256``. Legacy rows without chemistry/context
          metadata never satisfy an explicit ``PeptideInput`` query.
        - A plain peptide ``str`` is the legacy natural-peptide shorthand: it
          matches legacy rows without ``peptide_inference_identity`` as well as
          rows recorded for the unmodified free-terminal sequence with no
          attachments and ``context=None``, and never matches modified
          chemistry or an explicit :class:`mhctools.PeptideContext`.
        - ``None`` matches only rows with missing ``peptide_inference_identity``.

    Returns
    -------
    bool
        ``True`` only when the stored chemical form and model-input context
        apply to the requested input.
    """
    stored_id = _stored_peptide_inference_identity(prediction)
    row_peptide = prediction.get("peptide")
    if peptide_input is None:
        return stored_id == ""
    if isinstance(peptide_input, str):
        seq = peptide_input.strip()
        if not seq:
            raise ValueError("peptide_input string must be nonempty")
        if is_stated(row_peptide) and str(row_peptide) != seq:
            return False
        if stored_id == "":
            return True
        try:
            natural_id = str(PeptideInput(seq.upper()).inference_identity_sha256)
        except (ValueError, UnsupportedResidueError):
            return False
        return stored_id == natural_id
    if isinstance(peptide_input, (PeptideInput, Mapping)):
        target = coerce_peptide_input(peptide_input)
        assert target is not None
        if is_stated(row_peptide) and str(row_peptide) != target.sequence:
            return False
        return stored_id == str(target.inference_identity_sha256)
    raise TypeError(
        "peptide_input must be mhctools.PeptideInput, mapping, str, or None; "
        f"got {type(peptide_input).__name__}"
    )


def prediction_flank_limits(prediction: Mapping[Any, Any] | pd.Series) -> tuple[int | None, int | None]:
    """Return the declared N/C protein-scan window limits for a prediction.

    Parameters
    ----------
    prediction : mapping
        Optional ``prediction_n_flank_limit`` / ``prediction_c_flank_limit``
        fields. Each limit is a nonnegative integer; integral numeric values
        and their CSV spellings are accepted. Missing means unknown, not zero.

    Returns
    -------
    tuple of int or None
        The maximum upstream/downstream context supplied by the original
        scanner. Zero means that side supplied no residues. Observed strings,
        source names and coordinates never establish a missing limit. Invalid
        or negative values raise ValueError.
    """
    limits: list[int | None] = []
    for column in ("prediction_n_flank_limit", "prediction_c_flank_limit"):
        value = prediction.get(column)
        if not is_stated(value):
            limits.append(None)
            continue
        try:
            number = Decimal(str(value))
        except InvalidOperation as error:
            raise ValueError(f"{column} must be a nonnegative integer or missing") from error
        if isinstance(value, bool) or not number.is_finite() or number < 0 or number != number.to_integral_value():
            raise ValueError(f"{column} must be a nonnegative integer or missing")
        limits.append(int(number))
    return limits[0], limits[1]


def _flank_key(value):
    """Normalize a flank column value for use as part of the cache key.

    Empty string ``""`` represents "no flank context" (predictors that
    don't take flanks, or source files that didn't provide them).
    ``NaN`` / ``None`` / whitespace-only all coerce to ``""`` so
    round-trips through TSV / Parquet stay stable.  Otherwise:
    uppercased stripped string.
    """
    # pd.isna(None) is already True, so a separate `value is None` check
    # ahead of it would only re-decide a case this one already covers.
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    s = str(value).strip()
    if not s or s.lower() == "nan":
        return ""
    return s.upper()


def _allele_set_key(value):
    """Normalize a genotype column value for use as part of a cache key.

    Every not-stated spelling — ``None``, ``NaN``, whitespace-only —
    collapses to ``""``, the way :func:`_flank_key` collapses flank
    spellings, so two rows differing only in how they wrote "no
    genotype" are one key rather than two.  Unlike a flank, an
    ``allele_set`` string is not upper-cased: HLA allele names carry
    their own canonical case (``"HLA-A*02:01"``), and forcing it would
    not collapse any real spelling variance here the way it does for a
    flank read off a raw sequence.
    """
    return str(value).strip() if is_stated(value) else ""


def _flank_flag(value):
    """Decode the optional boolean field after CSV/Parquet scalar coercion."""
    if not is_stated(value):
        return None
    text = str(value).lower()
    if text in ("true", "1", "1.0"):
        return True
    if text in ("false", "0", "0.0"):
        return False
    raise ValueError("prediction_flanks_supplied must be boolean or missing")


def _dependence_tag(value):
    """Preserve the literal 'none' mode while decoding missing scalar cells."""
    if isinstance(value, str) and value in {"none", "single_allele", "haplotype"}:
        return value
    if not is_stated(value):
        return None
    raise ValueError(f"Unknown prediction_mhc_dependence: {value!r}")


def prediction_flanks_match(
    prediction: Mapping[Any, Any] | pd.Series, *,
    n_flank: str | None = None, c_flank: str | None = None,
) -> bool:
    """Whether a cached measurement has the requested inference context.

    Parameters
    ----------
    prediction : mapping
        A prediction row with optional flanks and ``prediction_flanks_supplied``.
        Two nonempty legacy flanks establish supplied context. A blank legacy
        flank cannot establish a known molecular terminus without the flag.
    n_flank, c_flank : str or None
        Both strings request exactly that context; empty strings state known
        termini. Both None explicitly request peptide-only predictions.

    Returns
    -------
    bool
        Known-context queries require matching supplied flanks. Peptide-only
        queries accept explicitly uncontextual predictions and legacy rows
        without context. Missing context never satisfies a known-context query.
        Flanks use the cache's case/whitespace normalization. A partially
        specified query or invalid context flag raises ValueError.
    """
    if (n_flank is None) != (c_flank is None):
        raise ValueError("Supply both flanks or neither")
    if n_flank is not None and not all(isinstance(v, str) for v in (n_flank, c_flank)):
        raise ValueError("Flanks must be strings or None")
    supplied = _flank_flag(prediction.get("prediction_flanks_supplied"))
    cached_n, cached_c = (_flank_key(prediction.get(c)) for c in ("n_flank", "c_flank"))
    if supplied is None and cached_n and cached_c:
        supplied = True
    if n_flank is None:
        return supplied is False or supplied is None and not (cached_n or cached_c)
    return supplied is True and (cached_n, cached_c) == (_flank_key(n_flank), _flank_key(c_flank))


def _cache_comparison_frame(df):
    """Use hashable context tokens only while comparing rows, preserving cells."""
    structured = [c for c in ("measurement_context", "peptide_input") if c in df]
    if not structured:
        return df
    comparison = df.copy(deep=False)
    for column in structured:
        comparison[column] = df[column].map(group_token)
    return comparison


def _distinct_cache_rows(df, subset=None):
    return df.loc[~_cache_comparison_frame(df).duplicated(subset=subset)]


def conflicting_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Rows sharing a prediction key but disagreeing about the prediction.

    The single place that decides whether a duplicate key is a problem, so
    :class:`CachedPredictor` and :meth:`CachedPredictor.concat` cannot answer
    it differently. They used
    to: :meth:`CachedPredictor.concat` raised on *any* repeated key,
    including rows that agreed on everything, which broke
    :meth:`CachedPredictor.from_directory` whenever two shards happened
    to share a row; the constructor checked nothing at all and let a key
    with two different scores through, after which a lookup returned
    whichever row came last.

    Parameters
    ----------
    df : pandas.DataFrame
        Cache rows.

    Returns
    -------
    pandas.DataFrame
        The offending rows, empty when there are none. Returned rather
        than a bool so the caller can name them in an error.

    Notes
    -----
    Agreement is judged on :data:`PREDICTION_VALUE_COLUMNS` only.
    Rows differing solely in :data:`PREDICTION_CONTEXT_COLUMNS` -- one
    peptide found in two proteins, or two samples -- are the same
    prediction reported twice, not a conflict.

    Missing values compare equal to each other, so two rows that both
    leave ``affinity`` unstated agree about it. ``NaN != NaN`` would
    otherwise report every such pair as a conflict.
    """
    if df.empty:
        return df

    key = [c for c in PREDICTION_KEY_COLUMNS if c in df.columns]
    value = [c for c in PREDICTION_VALUE_COLUMNS if c in df.columns]
    if not key:
        return df.iloc[:0]

    # Collapse rows that agree on key *and* value, then any key still
    # repeated is one the source gave two different answers for.
    # drop_duplicates and duplicated both treat NA as equal to NA, which
    # is the comparison we want and the one `==` will not give.
    distinct = _distinct_cache_rows(df, subset=key + value)
    return distinct[distinct.duplicated(subset=key, keep=False)]


def _conflict_message(where: str, conflicts: pd.DataFrame) -> str:
    """One wording for both doors, naming the key and what differed."""
    key = [c for c in PREDICTION_KEY_COLUMNS if c in conflicts.columns]
    value = [c for c in PREDICTION_VALUE_COLUMNS if c in conflicts.columns]
    groups = _cache_comparison_frame(conflicts).groupby(key, dropna=False, sort=False)
    disagreed = sorted({
        column
        for _, group in groups
        for column in value
        if group[column].drop_duplicates().shape[0] > 1
    })
    sample = conflicts[key].drop_duplicates().head(3).to_dict("records")
    return (
        f"{where}: {groups.ngroups} prediction key(s) with more than one "
        f"answer. Disagreed on: {disagreed}. Sample key(s): {sample}. "
        f"A cache key with two values has no defined lookup result -- "
        f"drop or reconcile the losing rows before loading. Rows that "
        f"differ only in {list(PREDICTION_CONTEXT_COLUMNS)} are not "
        f"conflicts and are kept."
    )


def _more_suffix(n_total, n_shown):
    """``" (and N more)"`` once *n_total* exceeds *n_shown*, else ``""``.

    Every diagnostic in this module that previews a handful of a larger
    problem set (missed peptides, overlapping keys, uncovered
    occurrences) needs this exact phrase; a copy per call site is a
    wording fix that has to be found and applied three times instead of
    one.
    """
    extra = n_total - n_shown
    return "" if extra <= 0 else f" (and {extra} more)"
