"""Portable selection policy definitions over Topiary's existing DSL."""

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .selection_criteria import SelectionCriterion, RankingTerm, resolve_selection_expression


_V1_FIELDS = {"schema_version", "name", "score_by", "filter_by", "ascending",
                  "duplicates", "strata", "default_methods", "default_versions"}
_POLICY_FIELDS = _V1_FIELDS | {"score_fill", "min_score", "criteria", "ranking_by", "unknown",
                               "expanded"}


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


@dataclass(frozen=True)
class SelectionPolicy:
    """A named filter and scoring policy for combined source candidates.

    Parameters
    ----------
    name : str
        User-assigned policy identifier, for example ``openvax-v1``. Give a
        changed policy a new name; the content digest also distinguishes
        different definitions carrying the same name.
    score_by : str
        Numeric Topiary DSL expression. There is no implicit scientific
        recipe: callers must state the expression they want to preserve.
    filter_by : str, optional
        Boolean Topiary DSL expression; None applies no additional filter.
        Existing ranker semantics apply, including exclusion on unknown
        filter results and retention of missing scores as unranked candidates.
    ascending : bool
        False ranks larger scores first; True ranks smaller scores first.
    duplicates : {'error', 'best', 'worst'}
        Policy for conflicting observations of a candidate. Default error
        requires an explicit choice instead of silently choosing evidence.
    strata : sequence of str
        Independent ranking partitions, defaulting to MHC class. An empty
        sequence explicitly requests a ranking across classes.
    default_methods : mapping of str to str, optional
        Explicit kind-to-method selections. None leaves model resolution to
        the existing DSL; no model is selected from installed software.
    default_versions : mapping of (str, str) to str, optional
        Explicit (kind, method)-to-version selections. Unknown source versions
        remain unknown. JSON represents these tuple keys as records.
    score_fill : float, optional
        Replacement for missing occurrence scores, after evaluation. None
        preserves missingness. Raw scores always remain in the audit view.
    min_score : float, optional
        Inclusive minimum on the effective occurrence score. This gate runs
        after scoring, independently of the pre-filter; None adds no gate.
    criteria : sequence of SelectionCriterion
        Embedded named criteria. Explicit criterion("name") references reuse
        them; unused definitions are audited as not evaluated.
    ranking_by : sequence of RankingTerm
        Ordered tie-break expressions following the primary score.
    unknown : {'exclude', 'include', 'error'}
        Decision on unknown named eligibility evidence. Its audit value remains
        unknown under every decision. Direct expression policies retain legacy
        filter semantics when criteria is empty.

    Notes
    -----
    Expressions are validated when the policy is created. Referenced input
    columns and model selections are resolved by the existing ranker when
    the policy is applied. Sequences and mappings are copied and made immutable,
    so editing the caller's
    configuration cannot change a saved policy. Policies do not run predictors.
    """

    name: str
    score_by: str
    filter_by: str | None = None
    ascending: bool = False
    duplicates: str = "error"
    strata: tuple[str, ...] = ("candidate_mhc_class",)
    default_methods: Mapping | None = None
    default_versions: Mapping | None = None
    score_fill: float | None = None
    min_score: float | None = None
    criteria: tuple = ()
    ranking_by: tuple = ()
    unknown: str = "exclude"
    _schema_version: int = field(default=2, init=False, repr=False, compare=False)

    def __post_init__(self):
        _text(self.name, "name")
        for label, expected in (("criteria", SelectionCriterion), ("ranking_by", RankingTerm)):
            supplied = getattr(self, label)
            if not isinstance(supplied, (list, tuple)) or any(not isinstance(item, expected) for item in supplied):
                raise ValueError(f"{label} must be a sequence of {expected.__name__}")
            object.__setattr__(self, label, tuple(supplied))
        if self.unknown not in {"exclude", "include", "error"}:
            raise ValueError("unknown must be exclude, include, or error")
        for label in ("score_by", "filter_by"):
            value = getattr(self, label)
            if value is None and label == "filter_by":
                continue
            try:
                resolve_selection_expression(_text(value, label), self.criteria,
                                             role="eligibility" if label == "filter_by" else "score")
            except (ValueError, SyntaxError) as error:
                raise ValueError(f"{label}: {error}") from error
        # Validate every definition, including unused ones, so a saved recipe
        # cannot carry a hidden unresolved dependency or cycle.
        for criterion in self.criteria:
            resolve_selection_expression(f"criterion({criterion.name!r})", self.criteria, role=criterion.role)
        for term in self.ranking_by:
            resolve_selection_expression(term.expression, self.criteria, role="ranking")
        if type(self.ascending) is not bool:
            raise ValueError("ascending must be a boolean")
        if not isinstance(self.duplicates, str) or self.duplicates not in {"error", "best", "worst"}:
            raise ValueError("duplicates must be 'error', 'best', or 'worst'")
        if isinstance(self.strata, str) or not isinstance(self.strata, (list, tuple)):
            raise ValueError("strata must be a sequence of distinct column names")
        strata = tuple(_text(value, "stratum") for value in self.strata)
        if len(set(strata)) != len(strata):
            raise ValueError("strata must name distinct columns")
        object.__setattr__(self, "strata", strata)
        for label in ("score_fill", "min_score"):
            value = getattr(self, label)
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                    raise ValueError(f"{label} must be a finite number or None")
                object.__setattr__(self, label, float(value))
        for label in ("default_methods", "default_versions"):
            supplied = getattr(self, label)
            if supplied is None:
                continue
            if not isinstance(supplied, Mapping):
                raise ValueError(f"{label} must be a mapping or None")
            copied = dict(supplied)
            for key, value in copied.items():
                if label == "default_versions":
                    if not isinstance(key, tuple) or len(key) != 2:
                        raise ValueError("default_versions keys must be (kind, method) pairs")
                    for part in key:
                        _text(part, "version selection kind/method")
                else:
                    _text(key, "method selection kind")
                _text(value, label)
            object.__setattr__(self, label, MappingProxyType(copied))

    def to_dict(self):
        """Return an independent, JSON-compatible versioned definition.

        Explicit None selections remain None; empty mappings remain empty.
        Every setting is written, including defaults, so a future constructor
        default cannot alter the meaning of the saved definition.

        Returns
        -------
        dict
            Complete definition with string keys, suitable for JSON or YAML.
        """
        versions = self.default_versions
        definition: dict[str, Any] = dict(
            schema_version=self._schema_version, name=self.name, score_by=self.score_by,
            filter_by=self.filter_by, ascending=self.ascending,
            duplicates=self.duplicates, strata=list(self.strata),
            default_methods=None if self.default_methods is None else dict(sorted(self.default_methods.items())),
            default_versions=None if versions is None else [
                dict(kind=kind, method=method, version=version)
                for (kind, method), version in sorted(versions.items())],
        )
        if self._schema_version >= 2:
            definition.update(score_fill=self.score_fill, min_score=self.min_score,
                              criteria=[item.to_dict() for item in self.criteria],
                              ranking_by=[item.to_dict() for item in self.ranking_by],
                              unknown=self.unknown, expanded=self.expanded)
        return definition

    @property
    def expanded(self):
        """Complete DSL expansion and references, independent of any registry."""
        def resolve(expression, role):
            return None if expression is None else resolve_selection_expression(expression, self.criteria, role=role)
        return dict(
            filter_by=resolve(self.filter_by, "eligibility"), score_by=resolve(self.score_by, "score"),
            ranking_by=[resolve(term.expression, "ranking") for term in self.ranking_by],
            criteria={item.name: dict(expression=resolve(item.expression, item.role),
                                     applies_to=resolve(item.applies_to, "eligibility")) for item in self.criteria},
        )

    @classmethod
    def from_dict(cls, definition):
        """Load a complete saved definition, rejecting unknown/missing fields.

        Schema versions 1 and 2 are accepted. Version 1 retains its original
        definition and digest. Duplicate model/version selections
        raise instead of silently taking the last record.

        Parameters
        ----------
        definition : mapping
            Complete output of ``to_dict()``, including explicit defaults.
            Empty, partial or extra-field definitions raise ValueError.

        Returns
        -------
        SelectionPolicy
            Validated immutable policy, independent of the supplied mapping.
        """
        if not isinstance(definition, Mapping):
            raise ValueError("SelectionPolicy definition must be a mapping")
        version = definition.get("schema_version")
        if type(version) is not int or version not in (1, 2):
            raise ValueError("Unsupported selection policy schema_version; expected 1 or 2")
        fields = _V1_FIELDS if version == 1 else _POLICY_FIELDS
        missing, unknown = fields - set(definition), set(definition) - fields
        if missing or unknown:
            raise ValueError(f"SelectionPolicy fields: missing={sorted(missing)!r}, unknown={sorted(unknown, key=str)!r}")
        values = dict(definition)
        del values["schema_version"]
        expanded = values.pop("expanded", None)
        if version >= 2:
            for label, constructor in (("criteria", SelectionCriterion), ("ranking_by", RankingTerm)):
                records = values[label]
                if not isinstance(records, list):
                    raise ValueError(f"Saved {label} must be a list")
                try:
                    values[label] = tuple(constructor(**record) for record in records)
                except (TypeError, ValueError) as error:
                    raise ValueError(f"Invalid saved {label}: {error}") from error
        versions = values["default_versions"]
        if versions is not None:
            if not isinstance(versions, list):
                raise ValueError("Saved default_versions must be a list of kind/method/version records")
            decoded = {}
            for record in versions:
                if not isinstance(record, Mapping) or set(record) != {"kind", "method", "version"}:
                    raise ValueError("Each version selection must contain kind, method, and version")
                key = (_text(record["kind"], "kind"), _text(record["method"], "method"))
                if key in decoded:
                    raise ValueError(f"Duplicate version selection for {key!r}")
                decoded[key] = record["version"]
            values["default_versions"] = decoded
        policy = cls(**values)
        if version >= 2 and expanded != policy.expanded:
            raise ValueError("Saved expanded definitions do not match criterion references")
        object.__setattr__(policy, "_schema_version", version)
        return policy

    @property
    def sha256(self):
        """SHA-256 of the complete canonical definition, including its name."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def resolve_selection_policy(configuration):
    """Resolve an already-composed authoring mapping into a complete policy.

    Parameters
    ----------
    configuration : mapping
        JSON/YAML-compatible settings. ``name`` and ``score_by`` are required;
        other fields use the current constructor defaults if omitted. Version
        selections use the same list of records as :meth:`SelectionPolicy.to_dict`.
        Unknown fields and unsupported schema versions raise ValueError.

    Returns
    -------
    SelectionPolicy
        Immutable effective policy with every default materialized. Persist
        ``to_dict()`` and reload it using ``from_dict()``; do not resolve a
        historical partial configuration against newer defaults.

    Notes
    -----
    Compose authoring overrides *before* this call. An omitted filter can
    inherit a base value during that composition; an explicit null replaces
    it with no filter. This function does not merge files, AND expressions,
    concatenate lists, resolve models from input, or interpret Vaxrank settings.
    Consumers retain their derivation/override records separately from the
    effective definition and digest.
    """
    if not isinstance(configuration, Mapping):
        raise ValueError("SelectionPolicy configuration must be a mapping")
    unknown = set(configuration) - _POLICY_FIELDS
    missing = {"name", "score_by"} - set(configuration)
    if unknown or missing:
        raise ValueError(f"SelectionPolicy fields: missing={sorted(missing)!r}, unknown={sorted(unknown, key=str)!r}")
    defaults = SelectionPolicy(configuration["name"], "0").to_dict()
    if configuration.get("schema_version") == 1:
        defaults = {key: value for key, value in defaults.items() if key in _V1_FIELDS}
    defaults.update(configuration)
    if defaults.get("schema_version") == 2 and "expanded" not in configuration:
        # Resolve authoring references after all consumer overrides, not against
        # the temporary constructor used to materialize scalar defaults above.
        settings = dict(defaults)
        settings.pop("schema_version")
        settings.pop("expanded")
        settings["criteria"] = tuple(SelectionCriterion(**item) for item in settings["criteria"])
        settings["ranking_by"] = tuple(RankingTerm(**item) for item in settings["ranking_by"])
        settings["default_versions"] = None if settings["default_versions"] is None else {
            (item["kind"], item["method"]): item["version"] for item in settings["default_versions"]}
        # from_dict below still checks duplicate version records.
        defaults["expanded"] = SelectionPolicy(**settings).expanded
    return SelectionPolicy.from_dict(defaults)


def _unique_json_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate selection policy JSON key: {key!r}")
        result[key] = value
    return result


def read_selection_policy(path):
    """Read a named selection policy from a UTF-8 JSON file.

    The file must contain a complete versioned definition produced by
    :func:`write_selection_policy`. Malformed JSON, duplicate keys, unsupported
    schema versions, and invalid expressions raise ValueError.

    Parameters
    ----------
    path : str or path-like
        Path containing a complete saved definition, not a partial override.

    Returns
    -------
    SelectionPolicy
        Validated, immutable definition. An empty file raises ValueError.
    """
    definition = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_json_keys)
    return SelectionPolicy.from_dict(definition)


def write_selection_policy(policy, path):
    """Save a SelectionPolicy as a new UTF-8 JSON file.

    Existing files raise FileExistsError: save a changed policy under a new
    version/name and path instead of overwriting the historical definition.
    This stores configuration only; observations belong in the result file.

    Parameters
    ----------
    policy : SelectionPolicy
        Complete effective definition to preserve.
    path : str or path-like
        New file to create. Its parent directory must exist.

    Returns
    -------
    None
        The definition is written with all defaults explicitly present.
    """
    if not isinstance(policy, SelectionPolicy):
        raise TypeError("policy must be a SelectionPolicy")
    text = json.dumps(policy.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(text)


# These are expressions so serialized policies include the actual recipes.
# Rounded zero percentile ranks need a finite lower bound before log10.
_PRESENTATION = "(-Presentation['mhcflurry'].best_rank.clip(0.000001).log10()).zscore()"
_EXPRESSION = "(1 + column(alt_tpm)).log2().zscore()"
_RNA_GATE = "column(alt_tpm) >= 0.25"
_TAP = "peptide_view(tap_transport['deeptap_cla'].score)"
_STABILITY = "Stability['netmhcstabpan'].best_value.log1p().zscore()"


def class1_rna_precision():
    """Rank class I candidates with measured alternate RNA abundance.

    Returns
    -------
    SelectionPolicy
        Require at least 0.25 alternate TPM. Combine MHCflurry presentation,
        alternate RNA, DeepTAP and complex half-life after standardization.
        Use flanked presentation and maximum DeepTAP over extensions 0–4.
        No additional processing or cleavage term is applied.
    """
    return SelectionPolicy(
        name="class1_rna_precision",
        filter_by=_RNA_GATE,
        score_by=f"0.55 * {_PRESENTATION} + 0.35 * {_EXPRESSION} + "
                 f"0.05 * {_TAP}.zscore() + 0.05 * {_STABILITY}",
    )


def class1_rna_high_sensitivity(*, tap_gate=False):
    """Screen class I candidates by flanked presentation and alternate RNA.

    Parameters
    ----------
    tap_gate : bool
        Exclude values below the first quartile of mean DeepTAP scores
        for 3- and 4-residue extensions after the RNA gate. Ties pass.
        The default requires no TAP measurements.

    Returns
    -------
    SelectionPolicy
        Require at least 0.25 alternate TPM, then rank by standardized
        MHCflurry presentation and log-transformed alternate TPM.
    """
    if not isinstance(tap_gate, bool):
        raise TypeError("tap_gate must be a boolean")
    gate = _RNA_GATE
    if tap_gate:
        gate = f"({_RNA_GATE}) & ({_TAP} >= {_TAP}.population_quantile(0.25, {_RNA_GATE}))"
    return SelectionPolicy(
        name="class1_rna_high_sensitivity",
        filter_by=gate,
        score_by=f"0.65 * {_PRESENTATION} + 0.35 * {_EXPRESSION}",
    )


def class1_dna_only(*, anchor="mhcflurry_presentation"):
    """Rank class I candidates without RNA measurements.

    Parameters
    ----------
    anchor : {"mhcflurry_presentation", "netmhcpan_el", "mhcflurry_ba"}
        Use flanked MHCflurry presentation with DeepTAP maximum over
        extensions 0–4 and NetMHCstabpan half-life. For unflanked eluted
        ligand or binding affinity ranks, use the combined processing
        score instead.

    Returns
    -------
    SelectionPolicy
        Weight standardized negative log rank by 0.8 and reserve the
        remaining 0.2 for processing or the two complementary features.
    """
    if anchor == "mhcflurry_presentation":
        score = f"0.80 * {_PRESENTATION} + 0.10 * {_TAP}.zscore() + 0.10 * {_STABILITY}"
    else:
        anchors = {"netmhcpan_el": "Presentation['netmhcpan']", "mhcflurry_ba": "Affinity['mhcflurry']"}
        if anchor not in anchors:
            raise ValueError("Expected mhcflurry_presentation, netmhcpan_el or mhcflurry_ba")
        score = (f"0.80 * (-{anchors[anchor]}.best_rank.clip(0.000001).log10()).zscore()"
                 " + 0.20 * peptide_view(Processing['class1_processing'].score).zscore()")
    return SelectionPolicy(name="class1_dna_only", score_by=score)
