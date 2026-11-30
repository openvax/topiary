"""Default model and predictor-version resolution and validation."""

from __future__ import annotations

from difflib import get_close_matches

from packaging.version import InvalidVersion, Version

from .kinds import (
    _build_kind_aliases,
    kind_name,
    kind_value,
    known_versions,
)


#: Order used to pick one model when a kind has several and the caller
#: hasn't said which.  This is a **tie-break convention, not a quality
#: ranking** — topiary is not asserting that one predictor is better
#: than another.  It orders general-purpose predictors ahead of ones
#: whose output for a kind is secondary to their main job (NetMHCstabPan
#: predicts stability; its affinity comes along with it), and mode
#: variants after the model they vary.  Anything unlisted sorts
#: alphabetically after these, so the answer is always deterministic.
#:
#: Callers who care which model answers should qualify the reference —
#: ``Affinity["netmhcpan"]`` — or pass their own *preference*.
CANONICAL_METHOD_PREFERENCE = (
    "mhcflurry",
    "netmhcpan",
    "netmhcpan_ba",
    "netmhcpan_el",
    "netmhcstabpan",
)


def resolve_default_methods(df, preference=None):
    """Pick one ``prediction_method_name`` per kind that has several.

    Unqualified references raise when a kind was produced by more than
    one model, which is the right default — silently choosing a model is
    not something topiary should do behind a caller's back.  This is the
    explicit way to say "pick the canonical one", so consumers stop
    writing their own preference table and disagreeing with each other
    about what canonical means.

    Kinds with a single model are omitted: the result only speaks where
    there is a real choice.  Returns a mapping suitable for
    ``default_methods=``.

    *preference* overrides :data:`CANONICAL_METHOD_PREFERENCE`.
    """
    if df is None or df.empty:
        return {}
    needed = {"kind", "prediction_method_name"}
    if not needed.issubset(df.columns):
        return {}
    order = list(CANONICAL_METHOD_PREFERENCE if preference is None else preference)
    rank = {name.lower(): i for i, name in enumerate(order)}

    resolved = {}
    for kind_val, group in df.groupby("kind", sort=False, dropna=True):
        methods = sorted({
            str(m) for m in group["prediction_method_name"].dropna().unique()
        })
        if len(methods) < 2:
            continue
        resolved[str(kind_val)] = min(
            methods, key=lambda m: (rank.get(m.lower(), len(order)), m.lower()),
        )
    return resolved


def resolve_default_versions(df, prefer="newest"):
    """Pick one ``predictor_version`` per (kind, model) that has several.

    The version-level counterpart of :func:`resolve_default_methods`, and
    for the same reason: raising on ambiguity is the right default, but a
    consumer needs one supported way to say "use the newest" rather than
    each inventing its own preference table and disagreeing about what
    newest means.

    Ordering is PEP 440 where the versions parse as PEP 440, which is the
    only ordering under which ``4.10`` beats ``4.9``; anything unparseable
    sorts before everything that parses, and ties break on the string, so
    the answer is always deterministic. Pass ``prefer="oldest"`` for a
    pipeline pinned to an older validated model.

    Pairs with a single version are omitted: the result only speaks where
    there is a real choice. Returns a mapping suitable for
    ``default_versions=``.

    :func:`describe_default_versions` returns the candidates this chose
    between, for telling a user what was ambiguous and what won.
    """
    if prefer not in ("newest", "oldest"):
        raise ValueError(
            f"prefer must be 'newest' or 'oldest', got {prefer!r}"
        )
    if df is None or df.empty:
        return {}
    needed = {"kind", "prediction_method_name", "predictor_version"}
    if not needed.issubset(df.columns):
        return {}

    return {
        key: (candidates[-1] if prefer == "newest" else candidates[0])
        for key, candidates in describe_default_versions(df).items()
    }


def describe_default_versions(df):
    """The versions :func:`resolve_default_versions` is choosing between.

    ``{(kind, model): [version, ...]}`` for every pair a model produced at
    more than one version, ordered oldest to newest by the same PEP 440
    rule the resolver uses — so the winner is the last entry for
    ``prefer="newest"`` and the first for ``prefer="oldest"``.

    Picking a version silently is right for scoring but not something to
    do quietly to a user. Telling them "netMHCpan reports 4.1b and 4.2,
    scoring with 4.2" needs what the winner won *against*, and deriving
    that from the frame means re-implementing "was a version named at
    all" — the rule whose subtlety is the whole reason a caller should
    not be writing it. A blank, ``None``, ``NaN`` or the literal string
    ``"nan"`` is not a version, here as everywhere else.

    Keys match :func:`resolve_default_versions` exactly, so the two zip.
    """
    if df is None or df.empty:
        return {}
    needed = {"kind", "prediction_method_name", "predictor_version"}
    if not needed.issubset(df.columns):
        return {}

    described = {}
    grouped = df.dropna(subset=["prediction_method_name"]).groupby(
        ["kind", "prediction_method_name"], sort=False, dropna=True,
    )
    for (kind_val, method), group in grouped:
        known = group["predictor_version"][
            known_versions(group["predictor_version"])
        ]
        versions = {str(v).strip() for v in known.unique()}
        if len(versions) < 2:
            continue
        described[(str(kind_val), str(method))] = sorted(
            versions, key=_version_sort_key,
        )
    return described


def _version_sort_key(version):
    """PEP 440 order where possible, deterministic where not.

    ``packaging`` is imported at module scope rather than here so a
    missing install fails loudly. Catching ImportError alongside
    InvalidVersion would silently demote *every* version to string
    order, which is the ordering this function exists to avoid.
    """
    try:
        return (1, Version(str(version)), "")
    except InvalidVersion:
        # Not PEP 440 (a build tag, a date, a git hash). Sorting these
        # before every parseable version keeps "newest" meaning a real
        # release rather than whichever string happened to sort last.
        return (0, _UNPARSEABLE_VERSION, str(version))


class _UnparseableVersion:
    """Sorts equal to itself, so the string tiebreak decides."""

    __slots__ = ()

    def __lt__(self, other):
        return False

    def __gt__(self, other):
        return False

    def __eq__(self, other):
        return isinstance(other, _UnparseableVersion)

    def __hash__(self):
        return hash(_UnparseableVersion)


_UNPARSEABLE_VERSION = _UnparseableVersion()


def _normalize_default_versions(mapping):
    """Canonicalize ``default_versions`` keys to ``(kind, model)`` pairs."""
    aliases = _build_kind_aliases()
    out = {}
    for key, version in mapping.items():
        if (
            not isinstance(key, tuple)
            or len(key) != 2
        ):
            raise TypeError(
                f"default_versions keys must be (kind, model) pairs, "
                f"got {key!r}. A version is only meaningful within a "
                f"model, so the model has to be named."
            )
        kind_key, method = key
        if not isinstance(version, str):
            raise TypeError(
                f"default_versions[{key!r}] must be a version string, "
                f"got {type(version).__name__}"
            )
        if not isinstance(method, str):
            raise TypeError(
                f"default_versions[{key!r}] model must be a string, "
                f"got {type(method).__name__}"
            )
        kind_value = _canonical_kind_key(kind_key, aliases, "default_versions")
        out[(kind_value, method)] = version
    return out


def validate_default_versions(df, default_versions):
    """Raise if *default_versions* names a (kind, model) or version *df* lacks.

    Same rationale as :func:`validate_default_methods`: a default is only
    consulted when a reference is actually ambiguous, so an entry naming
    a model or version that never ran sits inert until the day it starts
    deciding.
    """
    normalized = _normalize_default_versions(default_versions)
    if df is None or df.empty:
        return
    needed = {"kind", "prediction_method_name", "predictor_version"}
    if not needed.issubset(df.columns):
        return
    for (kind_val, method), version in normalized.items():
        rows = df[
            (df["kind"] == kind_val)
            & (df["prediction_method_name"] == method)
        ]
        if rows.empty:
            continue
        available = sorted({
            str(v).strip() for v in rows["predictor_version"][
                known_versions(rows["predictor_version"])
            ].unique()
        })
        if version not in available:
            raise ValueError(
                f"No {kind_val} predictions from {method} at "
                f"predictor_version {version!r}. Available: {available}"
            )


def validate_default_methods(df, default_methods):
    """Raise if *default_methods* names a kind or model *df* doesn't have.

    ``EvalContext`` only consults a default when a kind is actually
    ambiguous, so an entry naming a model that never ran is otherwise
    silently inert — and stays inert until the day two models do produce
    that kind, when it starts deciding.  Checking up front turns a typo
    in a config file into an error at the point it was written.
    """
    if not default_methods:
        return
    normalized = _normalize_default_methods(default_methods)
    if df is None or df.empty or "kind" not in df.columns:
        return
    if "prediction_method_name" not in df.columns:
        return
    for kind_val, method in normalized.items():
        rows = df[df["kind"] == kind_val]
        if rows.empty:
            continue
        available = sorted({
            str(m) for m in rows["prediction_method_name"].dropna().unique()
        })
        lowered = method.lower()
        if not any(lowered in name.lower() for name in available):
            raise _method_not_found_error(kind_val, method, available)


def _normalize_default_methods(mapping):
    """Canonicalize ``default_methods`` keys to DataFrame ``kind`` values.

    Accepts canonical names (``"pMHC_affinity"``), DSL short names
    (``"affinity"``, ``"ba"``, ``"el"``, ...), and mhctools ``Kind``
    constants.  Values are method strings passed through unchanged.
    """
    aliases = _build_kind_aliases()
    out = {}
    for key, method in mapping.items():
        if not isinstance(method, str):
            raise TypeError(
                f"default_methods[{key!r}] must be a method name string, "
                f"got {type(method).__name__}"
            )
        out[_canonical_kind_key(key, aliases, "default_methods")] = method
    return out


def _canonical_kind_key(key, aliases, label):
    """A kind spelling → its canonical ``kind`` value, or a helpful raise."""
    kind = aliases.get(kind_name(key).lower())
    if kind is None:
        # Surface the canonical kind values and every DSL short alias so
        # a user who typed 'banana' sees that 'ba' / 'affinity' /
        # 'pMHC_affinity' all map to the same kind. The alias dict is
        # lower-cased for case-insensitive lookup; skip lower-case
        # duplicates of canonicals to keep the list readable.
        canonical = {kind_value(k) for k in aliases.values()}
        canonical_lower = {c.lower() for c in canonical}
        shorts = {a for a in aliases.keys() if a not in canonical_lower}
        accepted = sorted(shorts | canonical)
        raise ValueError(
            f"{label} key {key!r} is not a known kind. "
            f"Accepted spellings: {accepted}"
        )
    return kind_value(kind)

def _method_not_found_error(kind_name, method, available):
    msg = (
        f"No {kind_name} predictions from method matching {method!r}. "
        f"Available: {available}"
    )
    close = get_close_matches(method.lower(), [a.lower() for a in available], n=2, cutoff=0.6)
    if close:
        suggestions = [next(a for a in available if a.lower() == c) for c in close]
        msg += f". Did you mean: {suggestions}?"
    return ValueError(msg)
