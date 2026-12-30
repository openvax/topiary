"""MHC allele parsing and canonical names for Topiary.

Every allele name Topiary compares, caches or reports goes through this
module. mhcgnomes does the parsing and owns the nomenclature; this module
only decides which kinds of mhcgnomes result Topiary treats as one allele.
``mhcgnomes.parse`` succeeds on many inputs that are not alleles: ``"A2"``
is the serotype HLA-A2, ``"HLA-A"`` is a gene and
``"HLA-A*02:01/HLA-A*02:02"`` is a "pair" of two class I alleles. Taking
the canonical spelling of such a result produced a name that looked like an
allele and was not one.

Accepted
--------
- An ``Allele`` or ``AlleleWithoutGene`` (``HLA-A*02:01``, ``H2-K*b``,
  ``BoLA-T2c``).
- A ``Pair`` whose chains mhcgnomes marks as a class II alpha and a class II
  beta (``HLA-DQA1*01:01/DQB1*06:02``).

Rejected, with :class:`AlleleError`
-----------------------------------
- A missing value, a non-string, or a string mhcgnomes cannot parse.
- Any other mhcgnomes result: serotype, supertype, haplotype, ambiguous
  alleles, gene, class II locus, MHC class or species.
- An allele mhcgnomes marks as an allele group (``is_allele_group``), such
  as ``HLA-A*02`` or ``HLA-DRB1*04``, or a pair with such a chain. A group
  covers many molecules; G/P binding-domain typings are also refused rather
  than substituted with one full allele identity.
- An allele mhcgnomes marks as null (``annotation_null``): it is not
  expressed, so Topiary excludes it from presentation analysis.
- A ``Pair`` that is not a class II alpha/beta heterodimer, or a
  slash/semicolon combination of parseable MHC chains that mhcgnomes
  refuses as a biologically invalid pair (for example two class I alleles,
  two alpha chains, or a cross-locus class II pair such as ``DQA1/DRB1``).
  Reversed same-locus class II pairs (``DRB1/DRA``) are canonicalized to
  ``alpha/beta`` by ``mhcgnomes>=3.83.0``.

Old names
---------
Names are read with mhcgnomes' defaults, which do not resolve old names.
NetMHC's short macaque names (``Mamu-A01``, ``Mamu-B08``) therefore parse as
the allele groups ``Mamu-A*01`` and ``Mamu-B*008`` and are refused. The
error names the allele mhcgnomes resolves the old name to when asked
(``use_allele_aliases=True``; ``Mamu-A1*001:01``), via
:func:`resolve_old_allele_name`. Topiary does not resolve old names itself,
because that would rename alleles it already accepts.

Expression caveats
------------------
An allele whose name mhcgnomes says bears on cell-surface expression
(``cell_surface_expression``: low, uncertain or absent, such as a secreted,
cytoplasmic or pseudogene allele) is accepted with a warning logged once per
process, worded with mhcgnomes' meaning of each annotation
(``annotation_descriptions``). The molecule exists, so a binding prediction
is well defined, but it may present little or nothing on the cell surface.

Not checked
-----------
- Whether the allele exists (mhcgnomes parses ``HLA-A*99:99``), and whether
  a given predictor supports it; the predictor answers that.
- A class II beta chain alone (``HLA-DQB1*06:02``) stays a single-chain
  allele: no alpha chain is inferred.
"""

import functools
import logging

import mhcgnomes
import pandas as pd
from mhcgnomes.allele_annotations import annotation_descriptions

logger = logging.getLogger(__name__)

#: A specific allele, shown in messages as an example of what to write.
EXAMPLE_ALLELE = "HLA-A*02:01"

#: A class II alpha/beta pair, shown in messages as an example.
EXAMPLE_CLASS2_PAIR = "HLA-DQA1*01:01/DQB1*06:02"

#: The mhcgnomes result types that can name one allele. ``mhcgnomes.parse``
#: returns other types too (serotype, gene, haplotype, ...); those are refused.
ALLELE_RESULT_TYPES = (mhcgnomes.Allele, mhcgnomes.AlleleWithoutGene, mhcgnomes.Pair)

#: How a gene-curated pseudogene (``HLA-H``), which carries no ``Ps``
#: annotation, is described in an expression caveat: mhcgnomes' own meaning
#: of the ``Ps`` annotation.
PSEUDOGENE_DESCRIPTION = annotation_descriptions["Ps"]


class AlleleError(ValueError):
    """An input that does not name one specific MHC allele.

    The message names the input, says what mhcgnomes parsed it as (when it
    parsed at all) and why that was refused. It is a ``ValueError``, so code
    that already handles ``ValueError``, such as the command line's one-line
    error report, handles it too.

    Parameters
    ----------
    message : str
        The full explanation.
    value : object, optional
        The input as given.
    parsed : mhcgnomes.Result, optional
        What mhcgnomes parsed *value* as; None when it did not parse.

    Attributes
    ----------
    value : object
        The input as given.
    parsed : mhcgnomes.Result or None
        What mhcgnomes parsed *value* as. Not kept when the error is
        pickled, since mhcgnomes results do not pickle.
    """

    def __init__(self, message, value=None, parsed=None):
        super().__init__(message)
        self.value = value
        self.parsed = parsed

    def __reduce__(self):
        # An exception that cannot be pickled cannot cross a process
        # boundary at all, so keep the message and input and drop `parsed`.
        return (type(self), (str(self), self.value))


def allele_chains(parsed):
    """List the single-chain alleles in an mhcgnomes result.

    Parameters
    ----------
    parsed : mhcgnomes.Result
        Anything ``mhcgnomes.parse`` returns.

    Returns
    -------
    tuple of mhcgnomes.Allele
        ``(alpha, beta)`` for a ``Pair``, ``(parsed,)`` for an ``Allele``,
        and empty for anything else, including ``AlleleWithoutGene``, which
        carries no annotations.
    """
    if isinstance(parsed, mhcgnomes.Pair):
        return (parsed.alpha, parsed.beta)
    if isinstance(parsed, mhcgnomes.Allele):
        return (parsed,)
    return ()


def allele_rejection_reason(parsed):
    """Say why an mhcgnomes result is not one specific allele.

    Parameters
    ----------
    parsed : mhcgnomes.Result
        Anything ``mhcgnomes.parse`` returns.

    Returns
    -------
    str or None
        None when *parsed* is a usable allele (see the module docstring for
        the rules). Otherwise a clause that completes a sentence about the
        input and suggests what to write instead, such as ``"parses as the
        mhcgnomes Serotype HLA-A2, not an allele; give one of its 47
        alleles, such as HLA-A*02:01, ..."``. :func:`parse_allele` puts the
        input in front.
    """
    if not isinstance(parsed, ALLELE_RESULT_TYPES):
        members = getattr(parsed, "alleles", None) or ()
        if members:
            examples = ", ".join(allele.to_string() for allele in members[:3])
            advice = f"give one of its {len(members)} alleles, such as {examples}"
        else:
            advice = f"give one specific allele, such as {EXAMPLE_ALLELE}"
        return f"parses as the mhcgnomes {type(parsed).__name__} {parsed.to_string()}, not an allele; {advice}"
    if isinstance(parsed, mhcgnomes.Pair) and not (
            isinstance(parsed.alpha, mhcgnomes.Allele)
            and isinstance(parsed.beta, mhcgnomes.Allele)
            and parsed.alpha.species == parsed.beta.species
            and parsed.alpha.is_class2_alpha and parsed.beta.is_class2_beta):
        return (
            f"pairs {parsed.alpha.to_string()} with {parsed.beta.to_string()}, "
            f"which is not a class II alpha/beta heterodimer; give one allele, "
            f"or a class II pair written alpha/beta such as {EXAMPLE_CLASS2_PAIR}"
        )
    verb = "contains" if isinstance(parsed, mhcgnomes.Pair) else "is"
    for chain in allele_chains(parsed):
        if chain.annotation_null:
            return (
                f"{verb} the null allele {chain.to_string()}, which is not expressed, "
                f"so Topiary excludes it from presentation analysis"
            )
        if chain.is_allele_group or set(chain.annotations).intersection({"G", "P"}):
            return (
                f"{verb} the allele group {chain.to_string()}, not one allele; "
                f"give one specific allele, such as {EXAMPLE_ALLELE}"
            )
    return None


def resolve_old_allele_name(value, species=None):
    """Name the allele mhcgnomes resolves an old, group-looking name to.

    Some single molecules have old names that now read as allele groups,
    such as NetMHC's ``Mamu-A01``, which mhcgnomes parses by default as the
    group ``Mamu-A*01``. mhcgnomes resolves old names only when asked
    (``use_allele_aliases=True``). Topiary keeps the default names in
    :func:`canonical_allele_name`, since resolving unconditionally would
    rename alleles it already accepts, and uses this for error hints and for
    verified native predictor output via :func:`canonical_native_allele_name`.

    Parameters
    ----------
    value : str
        One allele name as given.
    species : str, optional
        The species of *value*; see :func:`parse_allele`.

    Returns
    -------
    str or None
        The canonical name of the allele mhcgnomes resolves *value* to, such
        as ``"Mamu-A1*001:01"`` for ``"Mamu-A01"``. None unless *value*
        parses by default as an allele group and, with old names resolved,
        as an allele this module accepts. Also None when *value* does not
        parse.
    """
    if not isinstance(value, str):
        return None
    normalized = value.strip().replace(";", "/")
    parsed = mhcgnomes.parse(
        normalized,
        use_allele_aliases=False,
        species=species,
        infer_class2_pairing=False,
        collapse_singleton_haplotypes=True,
        collapse_singleton_serotypes=False,
        max_allele_fields=None,
        raise_on_error=False,
    )
    if not isinstance(parsed, mhcgnomes.Allele) or not parsed.is_allele_group:
        return None
    resolved = mhcgnomes.parse(
        normalized,
        use_allele_aliases=True,
        species=species,
        infer_class2_pairing=False,
        collapse_singleton_haplotypes=True,
        collapse_singleton_serotypes=False,
        max_allele_fields=None,
        raise_on_error=False,
    )
    if resolved is None or allele_rejection_reason(resolved) is not None:
        return None
    return resolved.to_string()


def canonical_native_allele_name(value, species=None):
    """Canonicalize a verified predictor-output allele, bridging legacy short names.

    Specific alleles accepted by :func:`canonical_allele_name` are returned
    unchanged — for example, ``Mamu-A2201`` stays ``Mamu-A*22:01`` and
    ``HLA-C*04:22`` stays ``HLA-C*04:22``, preserving existing canonical names
    and cache keys.

    Only when default parsing rejects *value* as an allele group does this
    consult mhcgnomes' curated historical aliases (:func:`resolve_old_allele_name`).
    That resolves NetMHC's short macaque spellings such as ``Mamu-A01``
    (``Mamu-A1*001:01``) and ``Mamu-B08`` (``Mamu-B*008:01``) while continuing
    to refuse genuine allele groups (``HLA-A*02``, ``Mamu-B*008``), G/P
    typings, serotypes, null alleles, and genes (``HLA-A``, ``H-2-Qa1``,
    ``H-2-Qa2``, ``Mamu-B17``).

    This function is intended for adapter boundaries reading predictor catalogs
    or stdout captures (such as :meth:`topiary.CachedPredictor.from_netmhc_stdout`),
    not as a general user-input normalizer.

    Parameters
    ----------
    value : str
        One allele token from a predictor catalog or stdout capture.
    species : str, optional
        The species of *value*; see :func:`parse_allele`.

    Returns
    -------
    str
        Canonical allele name.

    Raises
    ------
    AlleleError
        If *value* does not identify one specific allele even after consulting
        historical allele-group aliases.
    ValueError
        If *species* is not one species mhcgnomes knows.
    """
    try:
        return canonical_allele_name(value, species=species)
    except AlleleError as error:
        if isinstance(error.parsed, mhcgnomes.Allele) and error.parsed.is_allele_group:
            resolved = resolve_old_allele_name(value, species=species)
            if resolved is not None:
                return canonical_allele_name(resolved, species=species)
        raise


def allele_expression_caveats(parsed):
    """List the chains whose names mhcgnomes says bear on surface expression.

    Which names count, and what each annotation means, are mhcgnomes'
    (``cell_surface_expression`` and ``annotation_descriptions``), so the
    wording follows mhcgnomes rather than a table kept here.

    Parameters
    ----------
    parsed : mhcgnomes.Result
        Usually a result :func:`parse_allele` accepted.

    Returns
    -------
    tuple of str
        One entry per allele, or per chain of a pair, whose
        ``cell_surface_expression`` is not None, naming the allele and what
        its annotations mean, such as ``"HLA-A*24:02:01:02L (low
        cell-surface expression)"``. A pseudogene by gene curation, such as
        ``HLA-H*01:01``, which carries no annotation, is described as
        :data:`PSEUDOGENE_DESCRIPTION`. Empty for an allele whose name says
        nothing about expression and for anything that is not an Allele or
        Pair.
    """
    caveats = []
    for chain in allele_chains(parsed):
        if chain.cell_surface_expression is None:
            continue
        meanings = list(chain.annotation_descriptions.values())
        if chain.is_pseudogene and not chain.annotation_pseudogene:
            meanings.append(PSEUDOGENE_DESCRIPTION)
        caveats.append(f"{chain.to_string()} ({'; '.join(meanings)})")
    return tuple(caveats)


@functools.cache
def log_allele_caveat_once(caveat):
    """Log an expression caveat as a warning, once per process.

    Strict callers canonicalize alleles row by row, so logging on every
    parse would repeat the same warning for every row of a table.

    Parameters
    ----------
    caveat : str
        One entry from :func:`allele_expression_caveats`.

    Returns
    -------
    None
    """
    logger.warning(
        "Accepting allele %s: binding predictions for it are well defined, "
        "but it may present little or nothing on the cell surface", caveat,
    )


def _invalid_allele_pair_parts(normalized, species=None):
    """Return parsed chains if *normalized* is a slash-joined invalid MHC pair."""
    if "/" not in normalized:
        return None
    parts = [part.strip() for part in normalized.split("/")]
    if len(parts) < 2 or any(not part for part in parts):
        return None
    first = mhcgnomes.parse(
        parts[0],
        species=species,
        use_allele_aliases=False,
        infer_class2_pairing=False,
        collapse_singleton_haplotypes=True,
        collapse_singleton_serotypes=False,
        max_allele_fields=None,
        raise_on_error=False,
    )
    if first is None:
        return None
    part_species = species if species is not None else getattr(first, "species", None)
    parsed_parts = [first]
    for part in parts[1:]:
        parsed_part = mhcgnomes.parse(
            part,
            species=part_species,
            use_allele_aliases=False,
            infer_class2_pairing=False,
            collapse_singleton_haplotypes=True,
            collapse_singleton_serotypes=False,
            max_allele_fields=None,
            raise_on_error=False,
        )
        if parsed_part is None:
            return None
        parsed_parts.append(parsed_part)
    return tuple(parsed_parts)


@functools.lru_cache(maxsize=256)
def _is_known_species(species: str) -> bool:
    """Return True when mhcgnomes recognizes *species* (memoized for hot loops)."""
    return mhcgnomes.Species.get(species) is not None


@functools.lru_cache(maxsize=4096)
def _parse_allele_cached(
    normalized: str, species: str | None,
) -> tuple | None:
    """Memoized happy-path allele parse returning ``(parsed, canonical, caveats)``.

    Returns ``None`` on any parse or rejection error so callers fall through
    to the detailed error-reporting path with the original raw input spelling.
    """
    parsed = mhcgnomes.parse(
        normalized,
        species=species,
        use_allele_aliases=False,
        infer_class2_pairing=False,
        collapse_singleton_haplotypes=True,
        collapse_singleton_serotypes=False,
        max_allele_fields=None,
        raise_on_error=False,
    )
    if parsed is None or allele_rejection_reason(parsed) is not None:
        return None
    return parsed, parsed.to_string(), allele_expression_caveats(parsed)


def parse_allele(value, species=None):
    """Parse one MHC allele with mhcgnomes, refusing anything else.

    Parameters
    ----------
    value : str
        One allele in any spelling mhcgnomes accepts (``HLA-A0201``,
        ``A*02:01``, ``H-2-Kb``, ``HLA-DQA1*01:01-DQB1*06:02``).
    species : str, optional
        The species every input belongs to, as a latin name, common name or
        MHC prefix (``"Mus musculus"``, ``"mouse"``, ``"H2"``). It is passed
        to ``mhcgnomes.parse(species=...)``, which reads unprefixed names
        (``"Kb"``) as that species and rejects names whose prefix says
        otherwise. Without it, unprefixed names are read as human, except
        where only one species has the gene (``"88*001:01"`` is DLA).

    Returns
    -------
    mhcgnomes.Allele, mhcgnomes.Pair or mhcgnomes.AlleleWithoutGene
        The parsed allele. Expression caveats (``L``, ``Q``, ...) are logged
        once per process, not raised.

    Raises
    ------
    AlleleError
        If *value* is missing (None, NaN, ``pd.NA``, blank, or text such as
        ``"nan"`` that :func:`topiary.is_stated` reads as missing), is not a
        string, cannot be parsed, or parses as something other than one
        specific allele, such as an allele group (see the module docstring).
        Each case has its own message naming the input; for an old name that
        reads as a group, it also names the allele mhcgnomes resolves it to
        (:func:`resolve_old_allele_name`).
    ValueError
        If *species* is not one species mhcgnomes knows. This is a mistake in
        the call rather than in the data, so it is not an AlleleError and
        the lenient :func:`canonical_allele_names_or_raw` does not absorb it.
    """
    # Imported here because topiary.ranking.nodes imports this module.
    from .ranking.nodes import NOT_STATED, is_stated

    if species is not None:
        known = (
            _is_known_species(species)
            if isinstance(species, str)
            else mhcgnomes.Species.get(species) is not None
        )
        if not known:
            raise ValueError(
                f"species {species!r} is not one species mhcgnomes knows; "
                f"give a latin name, common name or MHC prefix such as 'Mus musculus', 'mouse' or 'H2'"
            )
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() in NOT_STATED:
            raise AlleleError(f"missing allele: got {value!r}", value)
        normalized = stripped.replace(";", "/") if ";" in stripped else stripped
        if species is None or isinstance(species, str):
            cached = _parse_allele_cached(normalized, species)
            if cached is not None:
                parsed, _, caveats = cached
                if caveats:
                    for caveat in caveats:
                        log_allele_caveat_once(caveat)
                return parsed
    else:
        if pd.api.types.is_scalar(value) and not is_stated(value):
            raise AlleleError(f"missing allele: got {value!r}", value)
        raise AlleleError(f"an allele must be a string, not {type(value).__name__}: {value!r}", value)
    try:
        parsed = mhcgnomes.parse(
            normalized, species=species,
            use_allele_aliases=False, infer_class2_pairing=False,
            collapse_singleton_haplotypes=True, collapse_singleton_serotypes=False,
            max_allele_fields=None, raise_on_error=True)
    except mhcgnomes.ParseError as error:
        invalid_parts = _invalid_allele_pair_parts(normalized, species=species)
        if invalid_parts is not None:
            if len(invalid_parts) == 2:
                pair_desc = f"{invalid_parts[0].to_string()} with {invalid_parts[1].to_string()}"
            else:
                pair_desc = " / ".join(part.to_string() for part in invalid_parts)
            raise AlleleError(
                f"{value!r} pairs {pair_desc}, which is not a class II alpha/beta "
                f"heterodimer; give one allele, or a class II pair written alpha/beta "
                f"such as {EXAMPLE_CLASS2_PAIR}",
                value,
            ) from None
        if species is None:
            raise AlleleError(
                f"could not parse {value!r} as one MHC allele (mhcgnomes: {error}). Give one "
                f"allele per value; names without a species prefix are read as human, so write "
                f"a non-human allele with its prefix, such as H2-K*b or Mamu-A1*001:01, or pass species=",
                value,
            ) from error
        raise AlleleError(
            f"could not parse {value!r} as one MHC allele of species {species!r} (mhcgnomes: {error})",
            value,
        ) from error
    reason = allele_rejection_reason(parsed)
    if reason is not None:
        message = f"{value!r} {reason}"
        resolved = resolve_old_allele_name(value, species=species)
        if resolved is not None:
            message += f". mhcgnomes resolves {value!r} as an old name of {resolved}; write that if you mean it"
        raise AlleleError(message, value, parsed)
    for caveat in allele_expression_caveats(parsed):
        log_allele_caveat_once(caveat)
    return parsed


def canonical_allele_name(value, species=None):
    """Return the mhcgnomes canonical name of one allele.

    Parameters
    ----------
    value : str
        One allele in any spelling mhcgnomes accepts.
    species : str, optional
        The species of *value*; see :func:`parse_allele`.

    Returns
    -------
    str
        ``to_string()`` of the parsed allele, such as ``HLA-A*02:01``,
        ``H2-K*b`` or ``HLA-DQA1*01:01/DQB1*06:02``. Canonicalizing a
        canonical name returns it unchanged.

    Raises
    ------
    AlleleError
        If *value* is not one specific allele; see :func:`parse_allele`.
    ValueError
        If *species* is not one species mhcgnomes knows.
    """
    if isinstance(value, str) and (species is None or isinstance(species, str)):
        if species is None or _is_known_species(species):
            stripped = value.strip()
            if stripped:
                normalized = stripped.replace(";", "/") if ";" in stripped else stripped
                cached = _parse_allele_cached(normalized, species)
                if cached is not None:
                    _, canonical, caveats = cached
                    if caveats:
                        for caveat in caveats:
                            log_allele_caveat_once(caveat)
                    return canonical
    return parse_allele(value, species=species).to_string()


def canonical_allele_names_or_raw(values, species=None):
    """Canonicalize allele values, keeping any that are not alleles as given.

    For readers of external tables (pVACseq, LENS), where one bad cell
    should not fail the whole file. A value that is not one allele is kept
    as given rather than made missing: a missing allele would turn the row
    into allele-free evidence downstream, while the original text stays
    visible and a strict step later (such as :func:`topiary.combine_sources`)
    names it in its error.

    Parameters
    ----------
    values : iterable
        Allele values, typically a pandas Series.
    species : str, optional
        The species of every value; see :func:`parse_allele`.

    Returns
    -------
    list
        One entry per input value, in order. Each allele becomes its
        canonical name. Missing values and non-strings pass through
        unchanged and silently. Any other string that is not one allele
        passes through unchanged, and one warning per distinct value is
        logged with the reason. Each distinct spelling is parsed once.

    Raises
    ------
    ValueError
        If *species* is not one species mhcgnomes knows (checked when the
        first stated string is parsed).
    """
    # Imported here because topiary.ranking.nodes imports this module.
    from .ranking.nodes import is_stated

    names = {}
    result = []
    for value in values:
        if not isinstance(value, str) or not is_stated(value):
            result.append(value)
            continue
        if value not in names:
            try:
                names[value] = canonical_allele_name(value, species=species)
            except AlleleError as error:
                logger.warning("Allele value kept as given: %s", error)
                names[value] = value
        result.append(names[value])
    return result


def _canonical_allele_or_missing(value, *, missing=None, species=None):
    """Canonicalize a stated allele or return *missing* when absent."""
    # Imported here because topiary.ranking.nodes imports this module.
    from .ranking.nodes import is_stated

    if pd.api.types.is_scalar(value) and not is_stated(value):
        return missing
    return canonical_allele_name(value, species=species)


def _is_only_null_allele_rejection(parsed):
    """Whether *parsed* is a valid allele identity rejected solely for a null chain."""
    if not isinstance(parsed, ALLELE_RESULT_TYPES):
        return False
    if isinstance(parsed, mhcgnomes.Pair) and not (
            isinstance(parsed.alpha, mhcgnomes.Allele)
            and isinstance(parsed.beta, mhcgnomes.Allele)
            and parsed.alpha.species == parsed.beta.species
            and parsed.alpha.is_class2_alpha and parsed.beta.is_class2_beta):
        return False
    chains = allele_chains(parsed)
    return (
        any(chain.annotation_null for chain in chains)
        and not any(
            chain.is_allele_group or set(chain.annotations).intersection({"G", "P"})
            for chain in chains
        )
    )


def _normalize_allele_name_or_raw(value):
    """Canonicalize an allele name, keeping unparseable raw spellings like mhctools CLI.

    Valid specific alleles canonicalize through :func:`canonical_allele_name`.
    Strings that mhcgnomes cannot parse fall back to
    ``str(value).strip().replace("*", "")``, matching
    ``mhctools.cli.mhc_alleles_from_args``. Parsed non-alleles (allele groups,
    G/P typings, genes, serotypes, invalid pairs) still raise
    :class:`AlleleError`. Null-annotated alleles that otherwise form a valid
    allele identity keep their canonical spelling so unrequested null-allele
    rows in a shared cache do not block lookups for requested alleles.
    """
    stripped = str(value).strip()
    try:
        return canonical_allele_name(stripped)
    except AlleleError as error:
        if isinstance(error.__cause__, mhcgnomes.ParseError):
            return stripped.replace("*", "")
        if error.parsed is not None and _is_only_null_allele_rejection(error.parsed):
            return error.parsed.to_string()
        raise


def _normalize_native_allele_name_or_raw(value, *, classic_netmhc=False):
    """Normalize one allele token emitted by a NetMHC-family stdout parser.

    Specific alleles keep their :func:`canonical_allele_name` identity without
    renaming. Historical short names that parse as allele groups resolve via
    :func:`canonical_native_allele_name` (for example ``Mamu-A01`` ->
    ``Mamu-A1*001:01``, ``Mamu-B08`` -> ``Mamu-B*008:01``). When
    ``classic_netmhc=True`` (NetMHC 3/4 and NetMHCcons stdout captures),
    ``Mamu-B17`` — NetMHC's published ``MHC_allele_names.txt`` shorthand for
    ``Mamu-B*017:01`` — resolves through ``Mamu-B*17`` without altering
    general user-input parsing where ``Mamu-B17`` is an IPD-MHC gene.
    Unparseable native tokens keep ``stripped.replace("*", "")`` and null
    alleles keep their canonical spelling, matching
    :func:`_normalize_allele_name_or_raw`.
    """
    stripped = str(value).strip()
    if classic_netmhc and stripped == "Mamu-B17":
        return canonical_native_allele_name("Mamu-B*17")
    try:
        return canonical_native_allele_name(stripped)
    except AlleleError as error:
        if isinstance(error.__cause__, mhcgnomes.ParseError):
            return stripped.replace("*", "")
        if error.parsed is not None and _is_only_null_allele_rejection(error.parsed):
            return error.parsed.to_string()
        raise


def allele_species(value):
    """Return the ``mhcgnomes.Species`` of an allele string, or ``None``.

    Parses *value* with ``mhcgnomes`` without guessing from string prefixes.
    Blank, missing, or unparseable values return ``None``.

    Parameters
    ----------
    value : object
        Allele name (for example ``"HLA-A*02:01"``, ``"H2-Kb"``,
        ``"DLA-88*508:01"``, or a class II pair).

    Returns
    -------
    mhcgnomes.Species or None
        Species parsed by ``mhcgnomes``, or ``None`` when unavailable.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = mhcgnomes.parse(value.strip().replace(";", "/"), raise_on_error=False)
    except Exception:  # noqa: BLE001 — mhcgnomes raises many types
        return None
    if parsed is None:
        return None
    return getattr(parsed, "species", None)


def alleles_incompatible_with_species(alleles, expected_species):
    """Return ``(allele, species_latin_name)`` pairs incompatible with *expected_species*.

    Uses ``mhcgnomes`` species compatibility rather than string prefixes.
    Deduplicates repeated allele spellings in input order; blank, missing,
    unparseable, and compatible alleles are omitted.

    Parameters
    ----------
    alleles : iterable of object
        Allele strings to classify.
    expected_species : str or mhcgnomes.Species
        Expected host species (for example ``"Homo sapiens"`` or
        ``"Mus musculus"``).

    Returns
    -------
    list of (str, str)
        One ``(canonical_or_raw_allele, latin_name)`` pair per distinct
        allele whose species is incompatible with *expected_species*.

    Raises
    ------
    ValueError
        If *expected_species* cannot be resolved by ``mhcgnomes``.
    """
    if isinstance(expected_species, mhcgnomes.Species):
        target = expected_species
    elif isinstance(expected_species, str) and expected_species.strip():
        target = mhcgnomes.Species.get(expected_species.strip())
    else:
        target = None
    if target is None:
        raise ValueError(f"Unknown species {expected_species!r}")

    found = []
    seen = set()
    for raw in alleles or ():
        if not isinstance(raw, str):
            continue
        text = raw.strip().replace(";", "/")
        if not text or text in seen:
            continue
        seen.add(text)
        try:
            parsed = mhcgnomes.parse(
                text,
                infer_class2_pairing=False,
                raise_on_error=False,
            )
        except Exception:  # noqa: BLE001
            continue
        species = getattr(parsed, "species", None)
        if species is None or target.compatible_with(species):
            continue
        label = parsed.to_string() if hasattr(parsed, "to_string") else text
        found.append((label, species.latin_name))
    return found


def non_human_alleles(alleles):
    """Return non-human ``(allele, species_latin_name)`` pairs identified by ``mhcgnomes``.

    Deduplicates repeated allele spellings in input order. Blank, missing,
    human (``Homo sapiens``), and unparseable tokens are omitted.

    Parameters
    ----------
    alleles : iterable of object
        Allele strings to classify.

    Returns
    -------
    list of (str, str)
        One ``(canonical_or_raw_allele, latin_name)`` pair per distinct
        non-human allele.
    """
    return alleles_incompatible_with_species(alleles, "Homo sapiens")


@functools.lru_cache(maxsize=4096)
def _parse_allele_metadata(text: str) -> tuple[str | None, str | None, str | None]:
    """Parse ``(gene_name, species_prefix, mhc_class)`` once per distinct allele string.

    Uses ``mhcgnomes.parse(..., infer_class2_pairing=False, raise_on_error=False)``
    so two-field, four-field, non-human (``H2``, ``DLA``, ``Mamu``, ``BoLA``,
    ``SLA``), class II pairs, and unparseable strings never raise.
    """
    try:
        parsed = mhcgnomes.parse(
            text.replace(";", "/"),
            infer_class2_pairing=False,
            raise_on_error=False,
        )
    except Exception:  # noqa: BLE001 — mhcgnomes raises many types
        return (None, None, None)
    if parsed is None:
        return (None, None, None)

    raw_gene = getattr(parsed, "gene_name", None)
    gene_name = raw_gene if isinstance(raw_gene, str) and raw_gene.strip() else None

    species = getattr(parsed, "species", None)
    raw_prefix = getattr(species, "prefix", None) if species is not None else None
    species_prefix = raw_prefix if isinstance(raw_prefix, str) and raw_prefix.strip() else None

    mhc_class: str | None = None
    if getattr(parsed, "has_mhc_class", False):
        if parsed.is_class1:
            mhc_class = "I"
        elif parsed.is_class2:
            mhc_class = "II"

    return (gene_name, species_prefix, mhc_class)


def allele_gene_name(value) -> str | None:
    """Return the ``mhcgnomes``-parsed MHC gene name of an allele string, or ``None``.

    Parses *value* through ``mhcgnomes`` without string-prefix heuristics.
    Works across human (``HLA-A*01:01`` -> ``"A"``, ``HLA-C*03:04`` -> ``"C"``,
    ``HLA-DQA1*01:01/DQB1*06:02`` -> ``"DQA1/DQB1"``), mouse (``H-2-Kb`` ->
    ``"K"``, ``H-2-Db`` -> ``"D"``, ``H2-Ld`` -> ``"L"``), dog (``DLA-88*508:01``
    -> ``"88"``), and non-human primate alleles (``Mamu-A1*001:01`` -> ``"A1"``).
    Missing, non-string, unparseable, and gene-free inputs (such as bare species
    or ``BoLA-T2c``) return ``None`` without raising.

    Parameters
    ----------
    value : object
        Allele name (mhcgnomes-normalized or raw).

    Returns
    -------
    str or None
        Parsed gene name, or ``None`` when unavailable.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    return _parse_allele_metadata(text)[0]


def allele_species_prefix(value) -> str | None:
    """Return the ``mhcgnomes`` MHC species prefix of an allele string, or ``None``.

    Parses *value* through ``mhcgnomes`` without string-prefix heuristics.
    Returns canonical MHC prefixes such as ``"HLA"`` (human), ``"H2"`` (mouse),
    ``"DLA"`` (dog), ``"Mamu"`` (rhesus macaque), and ``"BoLA"`` (cattle).
    Missing, non-string, and unparseable inputs return ``None`` without raising.

    Parameters
    ----------
    value : object
        Allele name (mhcgnomes-normalized or raw).

    Returns
    -------
    str or None
        Canonical MHC species prefix, or ``None`` when unavailable.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    return _parse_allele_metadata(text)[1]


def _class_of_allele(allele):
    """Return ``"I"`` / ``"II"`` for an allele string, else ``pd.NA``.

    Parsed with mhcgnomes rather than matched on a name prefix.  The
    prefix test read ``HLA-A/B/C`` as class I and ``HLA-D*`` as class
    II, which left every other real allele unclassified: the
    non-classical human class I genes (``HLA-E``, ``-F``, ``-G``) and
    all non-human MHC (mouse ``H2-Kb``, ``BoLA``, ``Mamu``, ``SLA``).
    Unclassified is not a harmless answer — ``pd.NA`` drops a row from
    the ``class_i`` *and* ``class_ii`` filters alike, so the peptide
    simply isn't there.

    The class comes from mhcgnomes' own ``is_class1`` / ``is_class2``
    predicates rather than from reading its ``mhc_class`` label, which
    distinguishes ``Ia`` / ``Ib`` / ``IIa`` / ``IIb``.  Collapsing those
    to ``I`` / ``II`` by string prefix would be the same kind of guess
    this function exists to stop making — one layer up.
    """
    if not isinstance(allele, str):
        return pd.NA
    text = allele.strip()
    if not text:
        return pd.NA
    mhc_class = _parse_allele_metadata(text)[2]
    return pd.NA if mhc_class is None else mhc_class


def _derive_allele_series(allele_series: pd.Series, mapper) -> pd.Series:
    """Map an allele Series once per unique non-null spelling, preserving index."""
    if allele_series.empty:
        return allele_series.map(mapper)
    unique = pd.Series(allele_series.dropna().unique())
    resolved = dict(zip(unique, unique.map(mapper)))
    return allele_series.map(lambda a: resolved.get(a, pd.NA))


def derive_mhc_gene(allele_series: pd.Series) -> pd.Series:
    """Map an allele Series to its ``mhcgnomes``-parsed MHC gene name or ``pd.NA``.

    Parameters
    ----------
    allele_series : pandas.Series
        Allele strings (mhcgnomes-normalized or raw).

    Returns
    -------
    pandas.Series
        Same index as the input. Gene names such as ``"A"``, ``"B"``, ``"C"``,
        ``"K"``, ``"D"``, ``"L"``, ``"88"``, ``"DQA1/DQB1"``, or ``pd.NA`` when
        missing, unparseable, or gene-free.
    """
    return _derive_allele_series(
        allele_series,
        lambda a: pd.NA if (g := allele_gene_name(a)) is None else g,
    )


def derive_mhc_species(allele_series: pd.Series) -> pd.Series:
    """Map an allele Series to its ``mhcgnomes`` MHC species prefix or ``pd.NA``.

    Parameters
    ----------
    allele_series : pandas.Series
        Allele strings (mhcgnomes-normalized or raw).

    Returns
    -------
    pandas.Series
        Same index as the input. Canonical MHC species prefixes such as
        ``"HLA"``, ``"H2"``, ``"DLA"``, ``"Mamu"``, or ``pd.NA`` when missing
        or unparseable.
    """
    return _derive_allele_series(
        allele_series,
        lambda a: pd.NA if (sp := allele_species_prefix(a)) is None else sp,
    )


def derive_mhc_class(allele_series: pd.Series) -> pd.Series:
    """Map an allele Series to its MHC class (``"I"`` / ``"II"`` / NA).

    Useful for stamping the ``mhc_class`` column on a DataFrame that
    doesn't already have it (e.g. a fresh ``TopiaryPredictor`` result),
    so the :data:`topiary.class_i` / :data:`topiary.class_ii` filters
    work without rooting through ``Metadata.kind_support``.

    Parameters
    ----------
    allele_series : pandas.Series
        Allele strings (mhcgnomes-normalized or raw).

    Returns
    -------
    pandas.Series
        Same index as the input.  Class I (including the non-classical
        ``HLA-E`` / ``-F`` / ``-G`` and non-human MHC) → ``"I"``; class
        II → ``"II"``; anything mhcgnomes can't place → ``pd.NA``.
    """
    return _derive_allele_series(allele_series, _class_of_allele)
