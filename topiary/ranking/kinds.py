"""Prediction kind compatibility, aliases, statedness, and MHC dependence."""

from __future__ import annotations

import math
from collections.abc import Iterable
from difflib import get_close_matches
from types import MappingProxyType

import numpy as np
import pandas as pd
from mhctools import MHC_DEPENDENCE_VALUES, Kind


# =============================================================================
# mhctools Kind compatibility
# =============================================================================


def kind_name(kind):
    """Return the canonical mhctools kind name string.

    Parameters
    ----------
    kind : mhctools.Kind or str
        A prediction kind constant or string spelling (for example,
        ``Kind.pMHC_affinity`` or ``"pMHC_affinity"``).

    Returns
    -------
    str
        The canonical name (``kind.name`` for enum members, otherwise
        ``str(kind)``). Preserves original casing such as ``"pMHC_affinity"``
        so callers working across enum and string-constant mhctools APIs see
        one uniform label.
    """
    return getattr(kind, "name", str(kind))


def kind_value(kind):
    """Return the DataFrame ``kind`` column value for a prediction kind.

    Parameters
    ----------
    kind : mhctools.Kind or str
        A prediction kind constant or string value.

    Returns
    -------
    object
        ``kind.value`` when *kind* is an enum-like constant, otherwise *kind*
        unchanged. Use this when comparing against or writing into a
        prediction DataFrame's ``kind`` column, which stores plain strings
        rather than enum members.
    """
    return getattr(kind, "value", kind)


def kind_short_name(kind):
    """Return the lowercase DSL and wide-column short name for a kind.

    Parameters
    ----------
    kind : mhctools.Kind or str
        A prediction kind constant or canonical name string.

    Returns
    -------
    str
        Lowercase name with the ``"pmhc_"`` prefix stripped — for example,
        ``"affinity"`` for ``pMHC_affinity``, ``"presentation"`` for
        ``pMHC_presentation``, and ``"antigen_processing"`` for
        ``antigen_processing``. Matches the short kind tokens used in the
        ranking DSL and wide-table column prefixes.
    """
    return kind_name(kind).lower().replace("pmhc_", "")


def kind_matches(left, right):
    """Check whether two prediction kinds refer to the same kind.

    Parameters
    ----------
    left, right : mhctools.Kind or str
        Kind constants or string values to compare.

    Returns
    -------
    bool
        True when :func:`kind_value` agrees for both inputs, so enum members
        and their corresponding DataFrame string values compare equal.
    """
    return kind_value(left) == kind_value(right)


def known_kinds(kind_source=Kind):
    """Return the known mhctools prediction kind constants in canonical order.

    Parameters
    ----------
    kind_source : type or iterable, optional
        Enum class or string-constant namespace exposing prediction kinds.
        Defaults to ``mhctools.Kind``.

    Returns
    -------
    list
        Deduplicated kind constants in declaration order. Supports both
        ``Enum``-based and plain string-constant ``Kind`` classes so callers
        do not need to inspect mhctools internals directly.
    """
    if isinstance(kind_source, Iterable):
        candidates = list(kind_source)
    else:
        candidates = [
            value
            for name, value in vars(kind_source).items()
            if not name.startswith("_") and isinstance(value, str)
        ]

    seen = set()
    kinds = []
    for kind in candidates:
        name = kind_name(kind)
        if name in seen:
            continue
        seen.add(name)
        kinds.append(kind)
    return kinds


def _build_kind_aliases(kind_source=Kind):
    """Build parser aliases for the currently installed mhctools Kind API."""
    aliases = {}
    for kind in known_kinds(kind_source):
        name = kind_name(kind).lower()
        aliases[name] = kind
        aliases[kind_short_name(kind)] = kind
    aliases["el"] = kind_source.pMHC_presentation
    aliases["ba"] = kind_source.pMHC_affinity
    aliases["aff"] = kind_source.pMHC_affinity
    aliases["ic50"] = kind_source.pMHC_affinity
    aliases["processing"] = kind_source.antigen_processing
    return aliases

#: Text that means "no value was stated here".
#:
#: These are the spellings a missing value takes once anything calls
#: ``str()`` on it — which happens on ``astype(str)``, on a CSV round
#: trip, and on a cache export — plus the blank forms. A column that has
#: been through any of those carries ``"nan"`` where it once carried
#: ``NaN``, and a check that only tests for blankness lets it through as
#: a real value.
#: The text a missing value becomes under ``str()``.
#:
#: The empty string is deliberately **not** here: ``str(None)`` is
#: ``"None"``, never ``""``. A blank cell is a stated-but-empty value,
#: which some frames use as a group of its own (an allele-free
#: prediction row), so collapsing it into null would merge groups a
#: caller meant to keep apart.
NULL_TEXT = frozenset({"nan", "none", "<na>", "nat", "null"})

NOT_STATED = NULL_TEXT | {""}

_CONTAINER_TYPES = (pd.Series, pd.Index, np.ndarray, list, tuple, set)


def is_stated(value) -> bool:
    """Whether *value* is a value at all, rather than a missing one.

    **The one definition of "did the source say anything here?"** —
    used for allele names, predictor versions, kinds, method names and
    fragment fields alike. Nothing in topiary should write this test
    again; a second copy is how the two answers drift apart.

    Not stated: ``None``, ``NaN``, ``pd.NA``, ``pd.NaT``, the empty and
    whitespace-only strings, and every spelling in :data:`NOT_STATED` —
    which includes ``"nan"`` and ``"None"``, because those are what a
    missing value *becomes* the moment it is stringified.

    The obvious version of this test, ``if str(v).strip()``, excludes
    only the blank spellings: ``str(None)`` is ``"None"`` and
    ``str(float("nan"))`` is ``"nan"``, both truthy. So the naive rule
    admits most of the ways a value goes missing, and the mistake is
    invisible until a frame round-trips through text.

    Parameters
    ----------
    value : scalar
        One cell. Pass a Series to :func:`stated_values` instead; a
        container here raises rather than being silently truthy.

    Returns
    -------
    bool
        True when the value says something.

    Raises
    ------
    TypeError
        If *value* is a container. Answering "yes" for a column of
        missing values is the outcome this function exists to prevent.

    See Also
    --------
    stated_values : the same rule over a Series.
    is_named_version : this rule, named for the ``predictor_version`` case.

    Examples
    --------
    >>> is_stated("HLA-A*02:01")
    True
    >>> [is_stated(v) for v in (None, float("nan"), "", " ", "nan", "None")]
    [False, False, False, False, False, False]
    """
    t = type(value)
    if t is str:
        return value.strip().lower() not in NOT_STATED
    if value is None:
        return False
    if t is int or t is bool:
        return True
    if t is float:
        return not math.isnan(value)
    if isinstance(value, _CONTAINER_TYPES):
        raise TypeError(
            f"is_stated takes one value, got {type(value).__name__}. "
            f"Use stated_values() for a Series."
        )
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip().lower() not in NOT_STATED


def stated_values(values) -> pd.Series:
    """:func:`is_stated` over a Series, as a boolean mask.

    The vectorized form of the same rule, built from the same
    :data:`NOT_STATED` set rather than restating the test, so the two
    cannot drift. ``tests/test_public_helpers.py`` asserts they agree
    across every spelling in the set.

    Parameters
    ----------
    values : pandas.Series

    Returns
    -------
    pandas.Series
        Boolean mask, True where the row states a value.
    """
    text = values.astype(str).str.strip().str.lower()
    return values.notna() & ~text.isin(NOT_STATED)


def is_named_version(value) -> bool:
    """Whether *value* names a predictor version.

    :func:`is_stated` under the name the ``predictor_version`` case
    reaches for. A missing version is the absence of a version claim,
    not a version called ``"nan"`` — treating it as one produces a
    phantom second version, and then an ambiguity error naming a version
    the caller cannot possibly pass.

    Examples
    --------
    >>> is_named_version("4.1b")
    True
    >>> [is_named_version(v) for v in (None, float("nan"), "", "nan")]
    [False, False, False, False]
    """
    return is_stated(value)


def known_versions(values) -> pd.Series:
    """:func:`stated_values` over a ``predictor_version`` column."""
    return stated_values(values)

#: Column holding the allele set a genotype-level prediction was scored
#: against, comma-joined and sorted. Populated only for kinds whose
#: ``mhc_dependence`` is ``haplotype``; blank elsewhere.
ALLELE_SET_COLUMN = "allele_set"


_ALLELE_SET_SEPARATOR = ","


def _is_blank(value) -> bool:
    """True for null or whitespace-only — "this cell carries no value"."""
    return not is_stated(value)


def _has_real_values(values) -> bool:
    """True when *values* holds at least one non-null, non-blank entry.

    ``mhctools`` stamps ``""`` on columns a run carries no value for —
    ``sample_name`` on a single-sample run, ``allele`` on an
    allele-independent prediction — so a column's presence says nothing
    about whether it carries identity.  One definition of "blank" for
    every caller that has to make that distinction.
    """
    # The columns this is asked about are near-constant, so the distinct
    # set is tiny: one hashing pass, then a test over a couple of values
    # rather than every row.
    return any(not _is_blank(v) for v in pd.unique(values.to_numpy()))


def split_allele_set(value):
    """Parse an ``allele_set`` cell into a list of allele names.

    Splitting on the separator is not optional: allele names prefix one
    another (``HLA-A*02:01`` is a prefix of ``HLA-A*02:010``, and
    mhcgnomes parses both as real, distinct alleles), so a substring
    test against the joined string reports false membership.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return []
    return [
        part.strip() for part in text.split(_ALLELE_SET_SEPARATOR)
        if part.strip()
    ]


def format_allele_set(alleles):
    """Render alleles as a canonical ``allele_set`` cell.

    Sorted so two predictions over the same set compare and hash equal
    regardless of the order the caller listed them in. Unstated entries
    (``None``, ``NaN``, blank strings) are excluded (#980).
    """
    names = sorted({str(a).strip() for a in alleles if is_stated(a)})
    return _ALLELE_SET_SEPARATOR.join(names)

#: The allele modes mhctools reports, taken from mhctools rather than
#: restated here — a copy is exactly what drifts.  Anything outside it is
#: a version skew we must not guess at.
_MHC_DEPENDENCE_VALUES = MHC_DEPENDENCE_VALUES

#: Default MHC relationship of each prediction kind, independent of any
#: model or any rows: does the kind describe a peptide-MHC pair, or the
#: peptide on its own?
#:
#: The ``pMHC_`` kinds name a peptide-MHC pair, so they are per-allele.
#: Cleavage, transport, trimming and circulating-peptide half-life describe
#: the peptide apart from MHC loading. ``immunogenicity`` defaults to
#: per-allele for models such as DeepImmuno, PRIME and TLimmuno2; an
#: allele-free model such as Calis overrides that default through metadata.
#:
#: This is the default a kind carries when nothing more specific is
#: known.  A predictor's own ``kind_support()`` overrides it — MHCflurry
#: presentation reports ``haplotype`` in haplotype mode, and a TCR model
#: that ignores the MHC reports ``none`` — and so does an ``allele_set``
#: in the rows.
KIND_MHC_DEPENDENCE = MappingProxyType({
    "pMHC_affinity": "single_allele",
    "pMHC_presentation": "single_allele",
    "pMHC_stability": "single_allele",
    "pMHC_TCR_binding": "single_allele",
    "immunogenicity": "single_allele",
    "foreignness": "none",
    "antigen_processing": "none",
    "proteasome_cleavage": "none",
    "endolysosomal_cleavage": "none",
    # mhctools 3.47 adds whole-substrate cleavage observations, separate
    # from per-bond processing and MHC loading. Older supported releases
    # do not expose this kind, so do not advertise it in their registry.
    **({Kind.substrate_cleavage: "none"} if hasattr(Kind, "substrate_cleavage") else {}),
    "erap_trimming": "none",
    "tap_transport": "none",
    "serum_half_life": "none",
    "blood_half_life": "none",
    "plasma_half_life": "none",
    # Half-life of the free peptide without a stated assay matrix, which
    # the matrix-specific three above do state. Still a property of the
    # peptide alone, so still peptide-level.
    "peptide_half_life": "none",
    # Pharmacokinetics of the free peptide: an in-vivo elimination
    # half-life, the clearance/volume/exposure trio whose units live in
    # mhctools' MeasurementContext rather than a fixed unit table, and
    # cell-penetration and tissue-distribution readouts. None of them
    # describes a peptide-MHC pair, so all are peptide-level, the same
    # answer the ex-vivo half-lives above get.
    "systemic_elimination_half_life": "none",
    "systemic_clearance": "none",
    "distribution_volume": "none",
    "systemic_exposure": "none",
    "cpp_classification": "none",
    "cellular_uptake": "none",
    "tissue_concentration": "none",
})


def _model_base_name(model_key):
    """``mhcflurry__2`` -> ``mhcflurry``.

    ``TopiaryPredictor`` disambiguates same-named models with a ``__N``
    suffix, but rows only ever carry the shared
    ``prediction_method_name``.
    """
    return str(model_key).split("__")[0]


def _methods_present(sub):
    """Lower-cased ``prediction_method_name`` values in *sub*.

    ``None`` when the frame can't say — no rows, or no such column — in
    which case every reported model stays in play.
    """
    if sub is None or sub.empty or "prediction_method_name" not in sub.columns:
        return None
    return {
        str(m).lower() for m in sub["prediction_method_name"].dropna().unique()
    }


def _reported_dependences(kind_support, kind, methods=None):
    """``{model_key: mhc_dependence}`` from *kind_support* for *kind*.

    The one place that walks mhctools' per-(model, kind) metadata.
    *methods* is the set of lower-cased method names to keep, normally
    the ones the frame actually contains: metadata for a model that
    produced no rows here must not decide — or veto — this frame's
    projection.
    """
    if not kind_support:
        return {}
    kind_val = kind_value(kind)
    reported = {}
    for model_key, kind_map in kind_support.items():
        if kind_val not in kind_map:
            continue
        if (
            methods is not None
            and _model_base_name(model_key).lower() not in methods
        ):
            continue
        dep = kind_map[kind_val].get("mhc_dependence")
        if dep:
            reported[model_key] = dep
    return reported


def _rows_for_kind(rows, kind):
    """Narrow *rows* to one kind, so callers may pass a whole frame."""
    if rows is None or rows.empty or "kind" not in rows.columns:
        return rows
    return rows[rows["kind"] == kind_value(kind)]


def _warn_missing_allele(kind, sub):
    """Flag rows of an allele-scoped kind that arrived without an allele.

    Such a row is malformed, not peptide-level — the two are
    indistinguishable by inspection, and reading it as peptide-level
    spreads one value across alleles the model never scored, inventing
    evidence.  The kind is what tells them apart, so say so rather than
    silently keeping the row in a group of its own.
    """
    if sub is None or sub.empty or "allele" not in sub.columns:
        return
    values = sub["allele"]
    # Alleles repeat heavily, so the distinct set is small: one hashing
    # pass rules out the common (well-formed) case without touching
    # every row.  Counting happens only on the malformed path.
    if not any(_is_blank(v) for v in pd.unique(values.to_numpy())):
        return
    blank = ~stated_values(values)
    import warnings
    warnings.warn(
        f"{int(blank.sum())} {kind_short_name(kind)} row(s) carry no "
        f"allele, but {kind_value(kind)} describes a peptide-MHC pair. "
        f"They are kept as per-allele rows with a missing allele rather "
        f"than read as peptide-level predictions, which would spread one "
        f"value across alleles no model scored — check the producer of "
        f"this frame.",
        UserWarning, stacklevel=6,
    )


def _resolve_mhc_dependence(ctx, kind, sub):
    """:func:`mhc_dependence` for an :class:`EvalContext` and a row slice.

    *sub* is the already-selected slice — the rows this expression will
    read, after kind, method and version filtering.  Resolving from it
    rather than from the whole frame keeps one model's per-allele rows
    from reclassifying another model's allele-free ones, and keeps
    metadata for a model that contributed nothing here out of the
    decision.
    """
    return _mhc_dependence(kind, getattr(ctx, "kind_support", None), sub)


def row_mhc_dependence(
    kind,
    *,
    allele=None,
    allele_set=None,
    source_dependence=None,
    kind_support=None,
    method=None,
    has_allele_field: bool = True,
) -> str:
    """Resolve MHC dependence for a single prediction row without allocating a DataFrame.

    Scalar counterpart to :func:`mhc_dependence` following the same four-tier
    precedence order (explicit ``source_dependence``, ``kind_support``,
    ``allele_set``, :data:`KIND_MHC_DEPENDENCE`, then row ``allele`` presence
    for unknown kinds).

    Parameters
    ----------
    kind : mhctools Kind or str
        Prediction kind identifier.
    allele : str or None, optional
        Row allele value, used only for missing-allele warnings on known
        allele-scoped kinds and as the fallback signal for unknown kinds.
    allele_set : str or None, optional
        Row genotype string; when stated, resolves to ``"haplotype"``.
    source_dependence : str or None, optional
        Explicit per-row ``prediction_mhc_dependence`` /
        ``source_prediction_mhc_dependence`` value, if stated.
    kind_support : dict, optional
        ``{model_key: {kind: {"mhc_dependence": ...}}}`` metadata map.
    method : str or None, optional
        Row ``prediction_method_name`` used to narrow *kind_support*.
    has_allele_field : bool, default True
        Whether the source record carries an ``allele`` field (controls
        whether a blank allele emits the missing-allele warning).

    Returns
    -------
    str
        One of ``"single_allele"``, ``"haplotype"``, or ``"none"``.
    """
    if source_dependence is not None and not (
        isinstance(source_dependence, float) and math.isnan(source_dependence)
    ) and source_dependence is not pd.NA:
        if source_dependence not in _MHC_DEPENDENCE_VALUES:
            raise ValueError(f"Unknown source MHC dependence: {[source_dependence]}")
        return str(source_dependence)

    methods = {str(method).lower()} if is_stated(method) else None
    reported = _reported_dependences(kind_support, kind, methods)
    for dependence in set(reported.values()):
        if dependence not in _MHC_DEPENDENCE_VALUES:
            raise ValueError(
                f"peptide_view on {kind_short_name(kind)}: unknown "
                f"mhc_dependence {dependence!r} (known: "
                f"{sorted(_MHC_DEPENDENCE_VALUES)}). This topiary is older "
                f"than the mhctools that produced the metadata; upgrade "
                f"topiary rather than guessing the projection."
            )
    found = set(reported.values())
    if len(found) > 1:
        raise _dependence_conflict_error(kind, reported)
    if found:
        return found.pop()

    if is_stated(allele_set):
        return "haplotype"

    declared = KIND_MHC_DEPENDENCE.get(kind_value(kind))
    if declared is not None:
        if declared != "none" and has_allele_field and _is_blank(allele):
            import warnings
            warnings.warn(
                f"1 {kind_short_name(kind)} row(s) carry no "
                f"allele, but {kind_value(kind)} describes a peptide-MHC pair. "
                f"They are kept as per-allele rows with a missing allele rather "
                f"than read as peptide-level predictions, which would spread one "
                f"value across alleles no model scored — check the producer of "
                f"this frame.",
                UserWarning, stacklevel=5,
            )
        return declared

    if not has_allele_field:
        return "none"
    return "single_allele" if is_stated(allele) else "none"


def mhc_dependence(kind, *, kind_support=None, rows=None):
    """How *kind* relates to alleles: the one resolver.

    Answers "does this prediction describe a peptide-MHC pair, or the
    peptide alone?" — as ``"single_allele"``, ``"haplotype"`` or
    ``"none"``.  Usable with nothing but a kind, which is the case on
    external-input runs where there is no predictor and therefore no
    ``kind_support`` at all.

    Evidence is consulted in order of how specific it is:

    1. *kind_support* — a model's own statement about what it emitted,
       filtered to the models the rows actually came from.
    2. An ``allele_set`` in *rows* — the data saying this prediction
       covers a genotype.
    3. :data:`KIND_MHC_DEPENDENCE` — what the kind means, absent
       anything more specific.
    4. *rows*, and only for a kind this topiary does not know.

    Row inspection is last because it cannot answer the question it
    looks like it can: a peptide-level record and an allele-scoped
    record that arrived without its allele are identical row by row.
    Only the kind separates them, so a blank allele on an allele-scoped
    kind is reported as such rather than read as peptide-level.

    Parameters
    ----------
    kind : mhctools Kind or str
    kind_support : dict, optional
        ``{model_key: {kind: {"mhc_dependence": ...}}}``, as
        :attr:`TopiaryPredictor.kind_support` produces.
    rows : pandas.DataFrame, optional
        Prediction rows.  Filtered to *kind* when they carry a ``kind``
        column, so a whole frame can be passed.
    """
    return _mhc_dependence(kind, kind_support, _rows_for_kind(rows, kind))


def _mhc_dependence(kind, kind_support, rows):
    """:func:`mhc_dependence` for rows already narrowed to *kind*."""
    if rows is not None and "source_prediction_mhc_dependence" in rows:
        reported_modes = set(rows["source_prediction_mhc_dependence"].dropna())
        if reported_modes - _MHC_DEPENDENCE_VALUES:
            raise ValueError(f"Unknown source MHC dependence: {sorted(reported_modes)}")
        if len(reported_modes) > 1:
            raise ValueError("Source predictions have different MHC dependence; "
                             "filter to compatible sources before evaluating this kind")
        if reported_modes:
            return reported_modes.pop()
    reported = _reported_dependences(kind_support, kind, _methods_present(rows))
    # Validate before comparing: an unknown value can't be resolved by
    # picking one of the others, so say what it actually is.
    for dependence in set(reported.values()):
        if dependence not in _MHC_DEPENDENCE_VALUES:
            raise ValueError(
                f"peptide_view on {kind_short_name(kind)}: unknown "
                f"mhc_dependence {dependence!r} (known: "
                f"{sorted(_MHC_DEPENDENCE_VALUES)}). This topiary is older "
                f"than the mhctools that produced the metadata; upgrade "
                f"topiary rather than guessing the projection."
            )
    found = set(reported.values())
    if len(found) > 1:
        raise _dependence_conflict_error(kind, reported)
    if found:
        return found.pop()

    if rows is not None and not rows.empty and ALLELE_SET_COLUMN in rows.columns:
        if _has_real_values(rows[ALLELE_SET_COLUMN]):
            # The rows say so themselves — no kind_support needed.
            return "haplotype"

    declared = KIND_MHC_DEPENDENCE.get(kind_value(kind))
    if declared is not None:
        if declared != "none":
            _warn_missing_allele(kind, rows)
        return declared

    # A kind this topiary doesn't know: read what the rows show.
    if rows is None or rows.empty or "allele" not in rows.columns:
        return "none"
    return "single_allele" if _has_real_values(rows["allele"]) else "none"


def _dependence_conflict_error(kind, reported):
    """Explain disagreeing models — and whether method can separate them."""
    kind_name = kind_short_name(kind)
    modes = sorted(set(reported.values()))
    base_names = {_model_base_name(k) for k in reported}
    if len(base_names) == 1:
        # TopiaryPredictor disambiguates same-named models as name__1 /
        # name__2, but rows only carry the shared prediction_method_name,
        # so no DSL expression can tell them apart.
        return ValueError(
            f"peptide_view on {kind_name}: models {sorted(reported)} report "
            f"different mhc_dependence ({modes}) but share the "
            f"prediction_method_name {base_names.pop()!r}, so qualifying the "
            f"kind by method cannot separate them. Score the runs "
            f"separately, or pass kind_support for only the model this "
            f"frame came from."
        )
    return ValueError(
        f"peptide_view on {kind_name}: models disagree about mhc_dependence "
        f"({modes}). Qualify the kind with a method, e.g. "
        f"{kind_name}[{sorted(base_names)[0]!r}], so one projection applies."
    )

# =============================================================================
# Kind / field name resolution — used by both the parser and callers
# =============================================================================

KIND_ALIASES = _build_kind_aliases()
"""Public mapping of every accepted kind spelling (canonical, short
name, common abbreviations like ``"ba"``/``"el"``) to the
``mhctools.Kind`` constant. Stable across topiary minor releases —
external consumers (e.g. vaxrank) can rely on this name.
"""

_FIELD_ALIASES = {
    "value": "value", "val": "value", "ic50": "value",
    "rank": "percentile_rank", "percentile_rank": "percentile_rank",
    "percentile": "percentile_rank",
    "score": "score",
}


def resolve_kind(name):
    """Resolve a DSL kind spelling to its registered value.

    Accepts any spelling :data:`KIND_ALIASES` registers: the canonical
    name (``"pMHC_affinity"``), the DSL short name (``"affinity"``), and
    the recognized abbreviations (``"ba"``, ``"el"``, ``"aff"``,
    ``"ic50"``, ``"processing"``). Case-insensitive; surrounding
    whitespace is stripped.

    The one place that turns a plain kind spelling into a value and a
    diagnostic when it isn't one — a caller normalizing a DSL string by
    hand gets the same "did you mean" answer :func:`parse` itself gives,
    rather than a private ``KIND_ALIASES`` lookup with no equivalent.

    Does **not** accept the ``tool_kind`` compound form a bare DSL
    identifier allows (``mhcflurry_pmhc_affinity``) — that splitting is
    a parsing-grammar convenience for one identifier token, not a
    property of the kind name itself, and resolving it needs the
    bracket or ``tool.kind`` forms' own method handling alongside it.

    Parameters
    ----------
    name : str
        A kind spelling, in any of the recognized forms above.

    Returns
    -------
    The registered value from :data:`KIND_ALIASES` — an ``mhctools.Kind``
    constant on a normally installed mhctools, or the string it wraps.

    Raises
    ------
    ValueError
        If *name* is not a registered kind spelling, naming the closest
        registered spellings (or the full list, when none are close).
    """
    key = name.strip().lower()
    if key in KIND_ALIASES:
        return KIND_ALIASES[key]
    available = sorted(KIND_ALIASES.keys())
    close = get_close_matches(key, available, n=3, cutoff=0.6)
    msg = f"Unknown prediction kind {name!r}."
    if close:
        msg += f" Did you mean: {close}?"
    else:
        msg += f" Available: {available}"
    raise ValueError(msg)


def resolve_qualified_kind(name):
    """Resolve a plain kind or ``tool_kind`` token to ``(kind, method)``.

    Extends :func:`resolve_kind` with the underscore-qualified shorthand used
    in CLI ``--sort-by`` tokens and DSL expressions (for example,
    ``"mhcflurry_el"`` -> ``(Kind.pMHC_presentation, "mhcflurry")`` or
    ``"netmhcpan_antigen_processing"`` ->
    ``(Kind.antigen_processing, "netmhcpan")``).

    Plain kind spellings are checked before splitting on ``"_"`` so
    multi-word kinds like ``"antigen_processing"`` resolve as
    ``(Kind.antigen_processing, None)`` rather than treating ``"antigen"``
    as a tool name. Case-insensitive; surrounding whitespace is stripped.

    Parameters
    ----------
    name : str
        A registered kind spelling or ``<method>_<kind>`` token.

    Returns
    -------
    tuple of (mhctools.Kind or str, str or None)
        ``(kind, method)`` where *kind* is the registered value from
        :data:`KIND_ALIASES` and *method* is the lowercase method prefix or
        ``None`` for an unqualified kind.

    Raises
    ------
    ValueError
        If *name* matches neither a registered kind nor a ``tool_kind``
        prefix/suffix split, listing close matches when available.
    """
    key = name.strip().lower()
    if key in KIND_ALIASES:
        return KIND_ALIASES[key], None
    parts = key.split("_")
    for i in range(1, len(parts)):
        tool = "_".join(parts[:i])
        kind_str = "_".join(parts[i:])
        if kind_str in KIND_ALIASES:
            return KIND_ALIASES[kind_str], tool
    available = sorted(KIND_ALIASES.keys())
    close = get_close_matches(key, available, n=3, cutoff=0.6)
    msg = f"Unknown prediction kind {name!r}. Use 'kind' or 'tool_kind' format."
    if close:
        msg += f" Did you mean: {close}?"
    else:
        msg += f" Available kinds: {available}"
    raise ValueError(msg)


def _resolve_field(name):
    key = name.strip().lower()
    if key in _FIELD_ALIASES:
        return _FIELD_ALIASES[key]
    available = sorted(_FIELD_ALIASES.keys())
    close = get_close_matches(key, available, n=3, cutoff=0.6)
    msg = f"Unknown field {name!r}."
    if close:
        msg += f" Did you mean: {close}?"
    else:
        msg += f" Available: {available}"
    raise ValueError(msg)
