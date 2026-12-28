# Copyright (c) 2016. Mount Sinai School of Medicine
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Class I processing recipes adapted from MHCTools 4.41.0."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from importlib.resources import files
import json
import math
from numbers import Real
from types import MappingProxyType
from typing import Any
import warnings

from mhctools import DeepTAP, ERAMER, Kind, MHCflurry_Processing, PeptideResult, Prediction, expand_tap_precursors
from mhctools.base_predictor import BasePredictor, _normalize_sequence_dict
from mhctools.pred import aligned_peptide_results, peptide_results_dataframe

from .defaults import DEFAULT_CLASS1_EPITOPE_LENGTHS
from .protein_inputs import predict_precursor_evidence


CALIBRATION_RESOURCE_FILENAME = "class1_processing_calibration.json"

CLASS1_PROCESSING_MODES = ("default", "mechanistic")

DEFAULT_CLASS1_PROCESSING_WEIGHTS: dict[str, float] = {
    "mhcflurry_processing": 0.6,
    "deeptap": 0.4,
}

MECHANISTIC_CLASS1_PROCESSING_WEIGHTS: dict[str, float] = {
    "pepsickle": 0.5,
    "deeptap": 0.5,
}

_SUPPORTED_WEIGHT_COMPONENTS = frozenset((
    "mhcflurry_processing",
    "deeptap",
    "pepsickle",
))


class SpeciesMismatchWarning(UserWarning):
    """Warning emitted when human-trained processing/TAP/ERAP models score non-human hosts."""


def parse_processing_weights(spec: str | Mapping[str, float]) -> dict[str, float]:
    """Parse ``component=weight`` pairs into normalized processing weights.

    Parameters
    ----------
    spec : str or mapping of str to float
        Comma-separated ``component=weight`` string (for example
        ``"mhcflurry_processing=0.6,deeptap=0.4"`` or
        ``"pepsickle=0.5,deeptap=0.5"``) or an explicit mapping.

    Returns
    -------
    dict of str to float
        Validated nonnegative weights summing to one.
    """
    if isinstance(spec, Mapping):
        return processing_weights("default", spec)
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError(
            "Processing weights must be a nonempty comma-separated 'component=weight' string "
            "(for example 'mhcflurry_processing=0.6,deeptap=0.4')."
        )
    parsed: dict[str, float] = {}
    for token in spec.split(","):
        item = token.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                f"Invalid processing weight entry {item!r}; expected 'component=weight'."
            )
        raw_name, raw_val = item.split("=", 1)
        name = raw_name.strip().lower()
        if name in parsed:
            raise ValueError(f"Duplicate processing weight component {name!r}.")
        try:
            value = float(raw_val.strip())
        except ValueError as error:
            raise ValueError(
                f"Invalid numeric weight for {name!r}: {raw_val.strip()!r}."
            ) from error
        parsed[name] = value
    return processing_weights("default", parsed)


def class1_processing_expression(
    *,
    mode: str = "default",
    weights: Mapping[str, float] | str | None = None,
    with_flanks: bool = True,
    mhcflurry_method: str = "mhcflurry",
    deeptap_reference: str = "deeptap_cla_max_k0_4",
    pepsickle_reference: str = "pepsickle_human_cterm",
    proteasome_state=None,
    pepsickle_constitutive_method: str | None = None,
    pepsickle_immunoproteasome_method: str | None = None,
    calibration: Mapping[str, Any] | None = None,
):
    """Build an adjustable Topiary DSL expression for fixed-scale class I processing.

    Standardizes each component prediction against the fixed human GRCh38
    reference distributions in ``class1_processing_calibration.json`` and
    combines them with the same weighted sigmoid transform used by
    :class:`Class1Processing` and :func:`combine_processing_scores`.

    Parameters
    ----------
    mode : {"default", "mechanistic"}
        Default combines MHCflurry processing (0.6) and ``deeptap`` (0.4);
        ``mechanistic`` combines ``pepsickle`` (0.5) and ``deeptap`` (0.5).
    weights : mapping or str, optional
        Optional component weight override (mapping or ``"comp=w,..."`` string).
    with_flanks : bool, default True
        Whether to use the flanked or unflanked ``mhcflurry_processing``
        reference distribution.
    mhcflurry_method : str, default "mhcflurry"
        Method selector for ``Processing[...]`` rows. The default
        ``"mhcflurry"`` matches full ``MHCflurry`` output
        (``prediction_method_name="mhcflurry"``) by exact match and standalone
        ``MHCflurry_Processing`` (``"mhcflurry_processing"``) by substring
        match without matching ``"class1_processing"``. Pass
        ``"mhcflurry_processing"`` explicitly to select standalone rows when
        both are present.
    deeptap_reference : str, default "deeptap_cla_max_k0_4"
        Calibration key for ``deeptap_cla`` (for example
        ``"deeptap_cla_max_k0_4"``, ``"deeptap_cla_mean_k3_4"``, or
        ``"deeptap_cla_k0"``).
    pepsickle_reference : str, default "pepsickle_human_cterm"
        Calibration key for ``pepsickle`` (``"pepsickle_human_cterm"`` or
        ``"pepsickle_human_nterm_cterm"``).
    proteasome_state : ProteasomeState, float, or str, optional
        Optional sample proteasome conditioning (``ProteasomeState``, explicit
        immunoproteasome weight ``lambda`` in ``[0, 1]``, or named regime
        ``"constitutive"`` / ``"mixed"`` / ``"immunoproteasome"``). When
        resolved to a finite ``lambda``, blends constitutive and
        immunoproteasome Pepsickle cleavage via
        :func:`~topiary.proteasome_blend_expression`. Requires ``"pepsickle"``
        to be active in the recipe. An unmeasured ``ProteasomeState``
        (``immunoproteasome_weight=None``) falls back explicitly to the
        unconditioned ``pepsickle`` accessor without fabricating a weight.
    pepsickle_constitutive_method, pepsickle_immunoproteasome_method : str, optional
        Method name overrides forwarded to
        :func:`~topiary.proteasome_blend_expression` when *proteasome_state*
        blends constitutive and immunoproteasome cleavage.
    calibration : mapping, optional
        Calibration dictionary; defaults to :func:`load_processing_calibration`.

    Returns
    -------
    topiary.ranking.DSLNode
        Composable, serializable DSL expression returning scores in ``(0, 1)``.
        Uses MHCflurry ``antigen_processing`` (from either full ``MHCflurry``
        or standalone ``MHCflurry_Processing``), ``deeptap_cla``, and/or
        ``pepsickle`` component rows without running a predictor.
    """
    from .apm_conditioning import (
        PEPSICKLE_CONSTITUTIVE_METHOD,
        PEPSICKLE_IMMUNOPROTEASOME_METHOD,
        coerce_proteasome_state,
        proteasome_blend_expression,
    )
    from .ranking.nodes import Processing, ProteasomeCleavage, TapTransport, peptide_view

    if not isinstance(mhcflurry_method, str) or not mhcflurry_method.strip():
        raise ValueError(
            f"mhcflurry_method must be a nonempty string, got {mhcflurry_method!r}"
        )
    mhcflurry_method = mhcflurry_method.strip()

    if isinstance(weights, str):
        resolved_weights = parse_processing_weights(weights)
    else:
        resolved_weights = processing_weights(mode, weights)
    resolved_proteasome = coerce_proteasome_state(proteasome_state)
    if resolved_proteasome is not None and "pepsickle" not in resolved_weights:
        raise ValueError(
            "proteasome_state requires a recipe containing 'pepsickle' "
            "(for example mode='mechanistic' or explicit pepsickle weight)."
        )
    cal = load_processing_calibration() if calibration is None else calibration
    components = cal["components"]
    reference_keys = {
        "mhcflurry_processing": (
            "mhcflurry_processing_with_flanks"
            if with_flanks
            else "mhcflurry_processing_without_flanks"
        ),
        "deeptap": deeptap_reference,
        "pepsickle": pepsickle_reference,
    }
    if (
        resolved_proteasome is not None
        and resolved_proteasome.immunoproteasome_weight is not None
    ):
        pepsickle_accessor = proteasome_blend_expression(
            resolved_proteasome,
            constitutive_method=(
                pepsickle_constitutive_method or PEPSICKLE_CONSTITUTIVE_METHOD
            ),
            immunoproteasome_method=(
                pepsickle_immunoproteasome_method or PEPSICKLE_IMMUNOPROTEASOME_METHOD
            ),
        )
    else:
        pepsickle_accessor = peptide_view(ProteasomeCleavage["pepsickle"].score)

    accessors = {
        "mhcflurry_processing": peptide_view(Processing[mhcflurry_method].score),
        "deeptap": peptide_view(TapTransport["deeptap_cla"].score),
        "pepsickle": pepsickle_accessor,
    }

    z_expr = None
    for name, weight in resolved_weights.items():
        ref_key = reference_keys[name]
        if ref_key not in components:
            raise KeyError(
                "Unknown processing calibration component %r; choose from %s"
                % (ref_key, sorted(components))
            )
        stats = components[ref_key]
        mean = float(stats["mean"])
        std = float(stats["std"])
        if not math.isfinite(mean) or not math.isfinite(std) or std <= 0.0:
            raise ValueError(
                f"Invalid calibration statistics for {ref_key!r}: mean={mean!r}, std={std!r}"
            )
        standardized = (accessors[name] - mean) / std
        term = weight * standardized
        z_expr = term if z_expr is None else (z_expr + term)

    assert z_expr is not None
    return 1.0 / (1.0 + (-(z_expr.clip(-30.0, 30.0))).exp())


def _iter_leaf_models(models, *, _seen: set[int] | None = None) -> Iterable[Any]:
    """Yield configured predictor instances, unwrapping TopiaryPredictor, Panels, and CachedPredictors."""
    from mhctools import Panel
    from .cached import CachedPredictor
    from .predictor import TopiaryPredictor

    seen = set() if _seen is None else _seen
    items = [models] if not isinstance(models, (list, tuple, set)) else list(models)
    for model in items:
        if model is None or id(model) in seen:
            continue
        seen.add(id(model))
        if isinstance(model, TopiaryPredictor):
            yield from _iter_leaf_models(model.models, _seen=seen)
            continue
        yield model
        if isinstance(model, Panel):
            for _, step in model.steps:
                yield from _iter_leaf_models(step, _seen=seen)
        elif isinstance(model, CachedPredictor) and getattr(model, "fallback", None) is not None:
            yield from _iter_leaf_models(model.fallback, _seen=seen)


def _resolve_host_species_entries(species) -> list[tuple[str, Any]]:
    """Return unique ``(normalized_name, mhcgnomes_species_or_none)`` host entries.

    Preserves all host species including ``homo_sapiens`` so species-specific
    models such as ``MouseTAPSMM`` can reject human host inputs as well as
    third-species hosts.
    """
    if species is None:
        return []
    import mhcgnomes
    import pyensembl

    if isinstance(species, (str, mhcgnomes.Species)) or not isinstance(species, Iterable):
        raw_items = [species]
    else:
        raw_items = list(species)
    if not raw_items:
        return []

    entries: list[tuple[str, Any]] = []
    seen: set[str] = set()
    for item in raw_items:
        if item is None:
            continue
        if isinstance(item, mhcgnomes.Species):
            parsed = item
            text = item.latin_name
        else:
            text = getattr(item, "latin_name", None) or getattr(item, "species_name", None) or str(item)
            text = str(text).strip()
            if not text:
                continue
            parsed = mhcgnomes.Species.get(text)
        norm = pyensembl.normalize_species_name(
            parsed.latin_name if parsed is not None else text
        )
        if parsed is None:
            parsed = mhcgnomes.Species.get(norm)
        if norm not in seen:
            seen.add(norm)
            entries.append((norm, parsed))
    return entries


def _normalize_all_host_species_names(species) -> list[str]:
    """Return normalized host species names including human (unique, input order)."""
    return [norm for norm, _ in _resolve_host_species_entries(species)]


def _normalize_host_species_names(species) -> list[str]:
    """Return normalized non-human host species names (unique, input order)."""
    return [norm for norm, _ in _resolve_host_species_entries(species) if norm != "homo_sapiens"]


def _incompatible_host_species(host_entries: list[tuple[str, Any]], expected_species) -> list[str]:
    """Return host species labels from *host_entries* incompatible with *expected_species*."""
    import mhcgnomes
    import pyensembl

    if isinstance(expected_species, mhcgnomes.Species):
        target = expected_species
    elif isinstance(expected_species, str) and expected_species.strip():
        target = mhcgnomes.Species.get(expected_species.strip())
    else:
        target = None
    expected_norm = pyensembl.normalize_species_name(
        target.latin_name if target is not None else str(expected_species)
    )

    mismatched: list[str] = []
    seen: set[str] = set()
    for host_norm, host_sp in host_entries:
        if target is not None and host_sp is not None:
            compatible = bool(target.compatible_with(host_sp))
            label = host_sp.latin_name
        else:
            compatible = host_norm == expected_norm
            label = host_sp.latin_name if host_sp is not None else host_norm
        if not compatible and label not in seen:
            seen.add(label)
            mismatched.append(label)
    return mismatched


def check_predictor_species(models, *, alleles=(), species=None) -> list[str]:
    """Validate species assumptions of class I processing, presentation, and TAP models.

    Checks MHC alleles (via ``mhcgnomes``) and optional host species names
    against predictors whose weights, scoring matrices, or fixed reference
    calibrations are species-specific:

    - ``mhctools.TAPSMM`` (``HumanTAPSMM`` / Peters 2003 and ``MouseTAPSMM`` /
      Burgevin 2008) carries an explicit ``species`` (``"Homo sapiens"`` or
      ``"Mus musculus"``) and raises ``ValueError`` when paired with
      incompatible MHC alleles or host species (for example ``HumanTAPSMM``
      with ``H2-Kb`` / ``Mus musculus``, ``MouseTAPSMM`` with ``HLA-A*02:01``
      / ``Homo sapiens``, or either with a third species such as canine).
    - :class:`Class1Presentation` and :class:`Class1Processing` combine
      human-trained TAP/processing models with fixed human (GRCh38 /
      COLO829-HCC1395) reference calibrations and raise ``ValueError`` when
      paired with non-human host alleles or species.
    - Standalone ``DeepTAP`` (human TAP1/TAP2; mouse TAP selects against
      basic C-termini), ``ERAMER`` (human ERAP1; mice lack ERAP2 and have
      distinct ERAAP specificity), ``MHCflurry_Processing`` (human HLA-I
      MS ligands), and ``Pepsickle(human_only=True)`` emit a
      :class:`SpeciesMismatchWarning` when paired with non-human host alleles
      or species. ``Pepsickle(human_only=False)`` (all-mammal) does not warn.

    Parameters
    ----------
    models : predictor or iterable of predictors
        Live predictor(s), ``TopiaryPredictor``, ``mhctools.Panel``, or
        ``CachedPredictor``.
    alleles : iterable of str, optional
        Additional MHC alleles beyond those attached to *models*.
    species : str, mhcgnomes.Species, or iterable, optional
        Optional host species name(s) (for example from ``--species`` or
        variant reference genomes). Do not pass pathogen/viral species here.

    Returns
    -------
    list of str
        Warning messages emitted (empty when all inputs match their model
        species or no species-restricted warning model is present).

    Raises
    ------
    ValueError
        When ``TAPSMM``, ``Class1Presentation``, or ``Class1Processing`` is
        paired with incompatible host alleles or species.
    """
    import mhctools
    from mhctools import Pepsickle
    from .alleles import alleles_incompatible_with_species, non_human_alleles
    from .class1_presentation import Class1Presentation
    from .mouse_class1_processing import MouseClass1Processing

    presentation_types = tuple(
        cls
        for cls in (Class1Presentation, getattr(mhctools, "Class1Presentation", None))
        if isinstance(cls, type)
    )
    processing_types = tuple(
        cls
        for cls in (Class1Processing, getattr(mhctools, "Class1Processing", None))
        if isinstance(cls, type)
    )
    tap_smm_cls = getattr(mhctools, "TAPSMM", None)

    leaf_models = list(_iter_leaf_models(models))
    collected_alleles = list(alleles or ())
    for model in leaf_models:
        model_alleles = getattr(model, "alleles", None)
        if model_alleles:
            collected_alleles.extend(model_alleles)

    host_entries = _resolve_host_species_entries(species)

    if collected_alleles or host_entries:
        for model in leaf_models:
            if isinstance(model, MouseClass1Processing):
                bad_alleles = alleles_incompatible_with_species(collected_alleles, "Mus musculus")
                bad_host_species = _incompatible_host_species(host_entries, "Mus musculus")
                if bad_alleles or bad_host_species:
                    mismatch_parts: list[str] = []
                    if bad_alleles:
                        formatted = ", ".join(f"{a} ({sp})" for a, sp in bad_alleles)
                        mismatch_parts.append(f"incompatible MHC allele(s): {formatted}")
                    if bad_host_species:
                        mismatch_parts.append(
                            f"incompatible host species: {', '.join(bad_host_species)}"
                        )
                    raise ValueError(
                        "MouseClass1Processing combines murine MouseTAPSMM and fixed "
                        "GRCm39 mouse proteome calibration "
                        "(mouse_class1_processing_calibration.json); "
                        + "; ".join(mismatch_parts)
                        + ". Use Class1Processing for human hosts."
                    )
            if isinstance(tap_smm_cls, type) and isinstance(model, tap_smm_cls):
                model_species = getattr(model, "species", None)
                if not model_species:
                    continue
                bad_alleles = alleles_incompatible_with_species(collected_alleles, model_species)
                bad_host_species = _incompatible_host_species(host_entries, model_species)
                if bad_alleles or bad_host_species:
                    mismatch_parts = []
                    if bad_alleles:
                        formatted = ", ".join(f"{a} ({sp})" for a, sp in bad_alleles)
                        mismatch_parts.append(f"incompatible MHC allele(s): {formatted}")
                    if bad_host_species:
                        mismatch_parts.append(
                            f"incompatible host species: {', '.join(bad_host_species)}"
                        )
                    raise ValueError(
                        f"{type(model).__name__} models {model_species} TAP transport "
                        "(human and murine TAP have incompatible C-terminal specificities); "
                        + "; ".join(mismatch_parts)
                        + ". Use HumanTAPSMM for human hosts or MouseTAPSMM for murine hosts."
                    )

    non_human_allele_pairs = non_human_alleles(collected_alleles)
    non_human_host_species = [norm for norm, _ in host_entries if norm != "homo_sapiens"]
    if not non_human_allele_pairs and not non_human_host_species:
        return []

    target_parts: list[str] = []
    if non_human_allele_pairs:
        formatted = ", ".join(f"{a} ({sp})" for a, sp in non_human_allele_pairs)
        target_parts.append(f"non-human MHC allele(s): {formatted}")
    if non_human_host_species:
        target_parts.append(f"non-human host species: {', '.join(non_human_host_species)}")
    target_desc = "; ".join(target_parts)

    for model in leaf_models:
        if isinstance(model, presentation_types):
            raise ValueError(
                "Class1Presentation combines human-trained DeepTAP and fixed human "
                "(COLO829/HCC1395) reference distributions; incompatible with "
                f"{target_desc}. Use species-appropriate MHC predictors (such as "
                "NetMHCpan or MHCflurry affinity) directly instead."
            )
        if isinstance(model, processing_types):
            raise ValueError(
                "Class1Processing combines human-trained TAP/processing models with fixed "
                "human GRCh38 proteome calibration (class1_processing_calibration.json); "
                f"incompatible with {target_desc}. For non-human mammals, use "
                "pepsickle-in-vivo-all-mammal (Pepsickle(human_only=False)) or "
                "species-appropriate MHC predictors directly."
            )

    advisories: list[str] = []
    seen_labels: set[str] = set()
    for model in leaf_models:
        if isinstance(model, DeepTAP) and "DeepTAP" not in seen_labels:
            seen_labels.add("DeepTAP")
            advisories.append(
                "DeepTAP is trained on human TAP1/TAP2 (non-human TAP such as mouse Tap1/Tap2 "
                "has distinct C-terminal specificity and excludes basic C-termini)"
            )
        elif isinstance(model, ERAMER) and "ERAMER" not in seen_labels:
            seen_labels.add("ERAMER")
            advisories.append(
                "ERAMER models human ERAP1 trimming (non-human aminopeptidases such as mouse "
                "ERAAP differ and mice lack ERAP2)"
            )
        elif isinstance(model, MHCflurry_Processing) and "MHCflurry_Processing" not in seen_labels:
            seen_labels.add("MHCflurry_Processing")
            advisories.append(
                "MHCflurry_Processing is trained on human HLA-I mass-spectrometry ligands"
            )
        elif (
            isinstance(model, Pepsickle)
            and getattr(model, "human_only", False)
            and "Pepsickle(human_only=True)" not in seen_labels
        ):
            seen_labels.add("Pepsickle(human_only=True)")
            advisories.append(
                "Pepsickle(human_only=True) uses human-only cleavage weights "
                "(use human_only=False / pepsickle-in-vivo-all-mammal for non-human mammals)"
            )

    if not advisories:
        return []
    message = (
        f"Human-trained processing predictor(s) used with {target_desc}: "
        + "; ".join(advisories)
        + "."
    )
    warnings.warn(message, SpeciesMismatchWarning, stacklevel=2)
    return [message]


def load_processing_calibration() -> dict[str, Any]:
    """Read the fixed human-proteome calibration used by Class1Processing.

    Returns
    -------
    dict
        Reference provenance, component means, SDs and empirical quantiles.
    """
    return json.loads(files("topiary").joinpath(CALIBRATION_RESOURCE_FILENAME).read_text(encoding="utf-8"))


def standardize_processing_score(
        score: float,
        reference_key: str,
        calibration: Mapping[str, Any] | None = None) -> float:
    """Convert a raw component score into a fixed human-proteome z-score.

    Parameters
    ----------
    score : float
        Raw finite prediction score from one processing component.
    reference_key : str
        Component key in ``class1_processing_calibration.json`` (for example
        ``"mhcflurry_processing_with_flanks"``, ``"deeptap_cla_max_k0_4"``, or
        ``"pepsickle_human_cterm"``).
    calibration : mapping, optional
        Calibration dictionary; defaults to :func:`load_processing_calibration`.

    Returns
    -------
    float
        Standardized score ``(score - mean_ref) / std_ref``.
    """
    cal = load_processing_calibration() if calibration is None else calibration
    components = cal["components"]
    if reference_key not in components:
        raise KeyError(
            "Unknown processing calibration component %r; choose from %s"
            % (reference_key, sorted(components)))
    stats = components[reference_key]
    mean = float(stats["mean"])
    std = float(stats["std"])
    val = _require_finite_score(score, "Processing score")
    if not math.isfinite(mean):
        raise ValueError("Processing score and reference mean must be finite")
    if not math.isfinite(std) or std <= 0.0:
        raise ValueError(
            "Invalid non-positive reference std for %r: %r"
            % (reference_key, std))
    return (val - mean) / std


def _require_finite_score(value: float, label: str = "Processing score") -> float:
    """Validate that a numeric processing score or z-score is finite and non-boolean."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return numeric


def _is_pepsickle_nterm_cterm(pep) -> bool:
    """Return True when a Pepsickle predictor uses N- and C-terminal scoring."""
    scoring = getattr(pep, "scoring", None)
    if scoring == "nterm_cterm":
        return True
    return getattr(scoring, "__name__", None) == "score_nterm_cterm"


def _component_protein_flank_lengths(
    components: Mapping[str, tuple[Any, Any]],
) -> tuple[int, int]:
    """Return max ``(n_flank, c_flank)`` lengths required across processing components."""
    from .protein_inputs import protein_scan_flank_lengths

    # Both human and murine Pepsickle/MHCflurry processing references use 15-aa flanks.
    lengths = [
        protein_scan_flank_lengths(model) or (15, 15)
        for _, model in components.values()
    ]
    if not lengths:
        return (0, 0)
    return max(n for n, _ in lengths), max(c for _, c in lengths)


def _predict_pepsickle_cleavage_windows(predictor, sequence_dict, windows):
    """Score selected protein windows with native Pepsickle cleavage and X-window slicing."""
    scanners = predictor.protein_cleavage_models
    if not scanners:
        raise ValueError("Native cleavage windows require Pepsickle")
    n, c = predictor.protein_flank_lengths()
    sources = _normalize_sequence_dict(sequence_dict)
    windows = list(windows)
    if not windows:
        return {name: [] for name in sources}
    for name, pos, size in windows:
        if name not in sources:
            raise ValueError(f"Unknown protein source {name!r}")
        if pos < 0 or size < 1 or pos + size > len(sources[name]):
            raise ValueError(f"Window {(name, pos, size)!r} is out of bounds")
    # With the X-free windows policy, an unselected part of an X-containing
    # source can still contain X. Slice only affected sources to the
    # complete declared input window while keeping clean proteins intact.
    dirty = {name for name in {w[0] for w in windows} if "X" in sources[name].upper()}
    if dirty:
        inputs, requests = {}, []
        for i, (name, offset, length) in enumerate(windows):
            if name in dirty:
                key = f"__window_{i}"
                while key in inputs or key in sources:
                    key = "_" + key
                start = max(0, offset - n)
                inputs[key] = sources[name][start : offset + length + c]
                requests.append((key, offset - start, length))
            else:
                inputs[name] = sources[name]
                requests.append((name, offset, length))
    else:
        inputs = sources
        requests = windows
    cleavage_map = {
        comp_name: scanner.predict_protein_windows(inputs, requests)
        for comp_name, scanner in scanners.items()
    }
    first_cleavage = next(iter(cleavage_map.values()))
    peptides = [row.preds[0].peptide for row in first_cleavage]
    upstream = [sources[name][max(0, pos - n) : pos] for name, pos, _ in windows]
    downstream = [sources[name][pos + size : pos + size + c] for name, pos, size in windows]
    cleavage_arg = (
        cleavage_map["pepsickle"] if list(cleavage_map) == ["pepsickle"] else cleavage_map
    )
    combined = predictor.predict_components(peptides, upstream, downstream, cleavage=cleavage_arg)
    results = {name: [] for name in sources}
    for (name, pos, _), row in zip(windows, combined, strict=True):
        results[name].append(
            PeptideResult(
                preds=tuple(
                    replace(pred, source_sequence_name=name, offset=pos) for pred in row.preds
                )
            )
        )
    return results


def processing_score_from_z(z_score: float) -> float:
    """Map a standardized processing score to the unit interval.

    Parameters
    ----------
    z_score : float
        Weighted sum of standardized processing features.

    Returns
    -------
    float
        Sigmoid score for ranking.
    """
    val = _require_finite_score(z_score, "Processing z-score")
    clamped = max(-30.0, min(30.0, val))
    return 1.0 / (1.0 + math.exp(-clamped))


def processing_percentile_rank(
        score: float,
        reference_key: str,
        calibration: Mapping[str, Any] | None = None) -> float:
    """Estimate a component's empirical human-proteome percentile rank.

    Parameters
    ----------
    score : float
        Raw component score.
    reference_key : str
        Name of the component reference distribution.
    calibration : mapping, optional
        Defaults to the fixed processing calibration.

    Returns
    -------
    float
        Rank from zero to 100. Lower is better.
    """
    val = _require_finite_score(score, "Processing score")
    cal = load_processing_calibration() if calibration is None else calibration
    components = cal["components"]
    if reference_key not in components:
        raise KeyError(
            "Unknown processing calibration component %r; choose from %s"
            % (reference_key, sorted(components)))
    quantiles = components[reference_key].get("quantiles_0_to_100")
    if not quantiles or len(quantiles) != 101:
        z = standardize_processing_score(val, reference_key, cal)
        return 100.0 * 0.5 * math.erfc(z / math.sqrt(2.0))

    if val <= quantiles[0]:
        return 100.0
    if val >= quantiles[-1]:
        return 0.0
    # Find upper/lower bracket in monotonic 101-point CDF (indices 0..100).
    lo, hi = 0, 100
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if quantiles[mid] <= val:
            lo = mid
        else:
            hi = mid
    q_lo, q_hi = float(quantiles[lo]), float(quantiles[hi])
    if q_hi <= q_lo:
        cdf_pct = float(hi)
    else:
        frac = (val - q_lo) / (q_hi - q_lo)
        cdf_pct = lo + frac
    return max(0.0, min(100.0, 100.0 - cdf_pct))


def combine_processing_scores(
        component_scores: Mapping[str, float],
        weights: Mapping[str, float],
        reference_keys: Mapping[str, str],
        calibration: Mapping[str, Any] | None = None) -> tuple[float, float, float]:
    """Combine raw component scores via fixed human-proteome z-score weighting.

    Parameters
    ----------
    component_scores : mapping of str -> float
        Observed component scores for one trimmed peptide.
    weights : mapping of str -> float
        Non-negative component weights.
    reference_keys : mapping of str -> str
        Mapping from component name to its calibration key.
    calibration : mapping, optional
        Calibration dictionary; defaults to :func:`load_processing_calibration`.

    Returns
    -------
    tuple of (score, z_score, percentile_rank)
        ``score`` in ``(0, 1)`` (higher = better processing), combined
        standardized ``z_score``, and estimated ``percentile_rank`` in
        ``[0, 100]`` (lower = better).
    """
    cal = load_processing_calibration() if calibration is None else calibration
    weights = processing_weights("default", weights)
    weighted_sum = 0.0
    weight_total = 0.0
    for name, weight in weights.items():
        raw = component_scores.get(name)
        if raw is None:
            continue
        z = standardize_processing_score(float(raw), reference_keys[name], cal)
        weighted_sum += weight * z
        weight_total += weight
    if weight_total <= 0.0:
        raise ValueError("No finite weighted component scores available to combine")
    z_combined = weighted_sum / weight_total
    score = processing_score_from_z(z_combined)
    pct_rank = 100.0 * 0.5 * math.erfc(z_combined / math.sqrt(2.0))
    return score, z_combined, max(0.0, min(100.0, pct_rank))


def processing_weights(
        mode: str,
        weights: Mapping[str, float] | None) -> dict[str, float]:
    """Normalize nonnegative processing weights, omitting zero weights.

    Parameters
    ----------
    mode : {"default", "mechanistic"}
        Recipe to use when weights are absent.
    weights : mapping or None
        Component overrides. At least one weight must be positive.

    Returns
    -------
    dict
        Component weights summing to one.
    """
    if mode not in CLASS1_PROCESSING_MODES:
        raise ValueError(
            "mode must be one of %s, got %r" % (CLASS1_PROCESSING_MODES, mode))
    if weights is None:
        base = (
            DEFAULT_CLASS1_PROCESSING_WEIGHTS
            if mode == "default"
            else MECHANISTIC_CLASS1_PROCESSING_WEIGHTS
        )
        return dict(base)
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError("weights must be a non-empty mapping of component -> float")
    unknown = set(weights) - _SUPPORTED_WEIGHT_COMPONENTS
    if unknown:
        raise ValueError(
            "Unsupported component(s) in weights: %s (choose from %s)"
            % (sorted(unknown), sorted(_SUPPORTED_WEIGHT_COMPONENTS)))
    cleaned: dict[str, float] = {}
    for key, val in weights.items():
        if isinstance(val, bool) or not isinstance(val, Real):
            raise ValueError(
                "Weight for %r must be a finite non-negative number, got %r"
                % (key, val))
        num = float(val)
        if not math.isfinite(num) or num < 0.0:
            raise ValueError(
                "Weight for %r must be a finite non-negative number, got %r"
                % (key, val))
        if num > 0.0:
            cleaned[key] = num
    total = sum(cleaned.values())
    if total <= 0.0:
        raise ValueError("At least one component weight must be strictly positive")
    return {k: v / total for k, v in cleaned.items()}


def _precursor_identity_fields(
    kind: str,
    predictor_name: str,
    source_preds: Iterable[Prediction] = (),
    *,
    model: Any = None,
) -> tuple[str, str, str, str, str]:
    """Return ``(predictor_version, software_version, model_name, weights_version, weights_sha256)``.

    Preserves provenance fields carried by precursor predictions and falls back
    to the installed mhctools ``DeepTAP`` / ``ERAMER`` ``predictor_version`` so
    aggregated or empty-precursor predictions match direct ``model.predict()``
    outputs across mhctools versions.
    """
    preds = list(source_preds)
    model_cls = (
        DeepTAP
        if kind == Kind.tap_transport
        else ERAMER
        if kind == Kind.erap_trimming
        else None
    )
    default_version = str(
        getattr(model, "predictor_version", "")
        or getattr(model_cls, "predictor_version", "")
        or ""
    )

    def _first(field: str, fallback: str = "") -> str:
        for pred in preds:
            val = getattr(pred, field, "") or ""
            if val:
                return str(val)
        return fallback

    predictor_version = _first("predictor_version", default_version)
    software_version = _first("software_version", predictor_version)
    model_name = _first("model_name", predictor_name if software_version else "")
    weights_version = _first("weights_version", "")
    weights_sha256 = _first("weights_sha256", "")
    return (
        predictor_version,
        software_version,
        model_name,
        weights_version,
        weights_sha256,
    )


@dataclass(frozen=True, slots=True)
class Class1PrecursorEvidence:
    """Substrate scores for one occurrence, before the ranking policy is applied.

    Parameters
    ----------
    peptide, n_flank : str
        Mature peptide and observed upstream context.
    deeptap, eramer : mapping of int to mhctools.Prediction, optional
        Predictions keyed by extension length. None means the component was
        omitted. An empty mapping means no substrate fit the model.
    """

    peptide: str
    n_flank: str
    deeptap: Mapping[int, Prediction] | None = None
    eramer: Mapping[int, Prediction] | None = None

    def __post_init__(self):
        if not isinstance(self.peptide, str) or not isinstance(self.n_flank, str):
            raise TypeError("Class1PrecursorEvidence peptide and n_flank must be strings")
        peptide = self.peptide.strip().upper()
        n_flank = self.n_flank.strip().upper()
        if not peptide:
            raise ValueError("Class1PrecursorEvidence peptide must be non-empty")
        object.__setattr__(self, "peptide", peptide)
        object.__setattr__(self, "n_flank", n_flank)
        for name, kind, predictor, minimum in (
            ("deeptap", Kind.tap_transport, "deeptap_cla", 0),
            ("eramer", Kind.erap_trimming, "eramer", 1),
        ):
            raw = getattr(self, name)
            if raw is None:
                continue
            if not isinstance(raw, Mapping):
                raise TypeError(f"Expected a mapping of extension length to Prediction for {name}")
            values = dict(raw)
            for k, pred in values.items():
                if type(k) is not int or not minimum <= k <= len(n_flank):
                    raise ValueError(f"Invalid {name} extension length {k} for {peptide}")
                substrate = (n_flank[-k:] if k else "") + peptide
                if (not isinstance(pred, Prediction) or pred.kind != kind
                        or pred.predictor_name != predictor or pred.peptide != substrate
                        or pred.score is None or not math.isfinite(pred.score)):
                    raise ValueError(f"Invalid {name} prediction at extension {k} for {peptide}")
            object.__setattr__(self, name, MappingProxyType(values))

    def aggregate(self, kind, substrates, aggregation, c_flank=""):
        """Reduce the requested substrates onto the mature peptide.

        Parameters
        ----------
        kind : str
            TAP transport or ERAP trimming.
        substrates : iterable of str
            Exact eligible precursor sequences for the consuming model.
        aggregation : {"max", "mean"}
            Reduction used by the scoring policy.
        c_flank : str
            Downstream context for reporting only.

        Returns
        -------
        mhctools.Prediction
            Mature-peptide score, missing only for an empty substrate list.
        """
        if kind == Kind.tap_transport:
            values, name = self.deeptap, "deeptap_cla"
        elif kind == Kind.erap_trimming:
            values, name = self.eramer, "eramer"
        else:
            raise ValueError(f"Unsupported precursor kind {kind}")
        if values is None:
            raise ValueError(f"No {name} evidence was collected")
        if aggregation not in ("max", "mean"):
            raise ValueError(f"Unsupported precursor aggregation {aggregation}")
        scores = []
        used_preds = []
        for sequence in substrates:
            pred = values.get(len(sequence) - len(self.peptide))
            if pred is None or pred.peptide != sequence or pred.score is None:
                raise ValueError(f"Missing {name} prediction for valid precursor {sequence}")
            scores.append(pred.score)
            used_preds.append(pred)
        if not isinstance(c_flank, str):
            raise TypeError("c_flank must be a string")
        c_flank = c_flank.strip().upper()
        score = None
        if scores:
            score = max(scores) if aggregation == "max" else sum(scores) / len(scores)
        pred_ver, sw_ver, model_name, weights_ver, weights_sha = _precursor_identity_fields(
            kind,
            name,
            used_preds or values.values(),
        )
        return Prediction(
            kind=kind,
            score=score,
            peptide=self.peptide,
            n_flank=self.n_flank,
            c_flank=c_flank,
            predictor_name=name,
            predictor_version=pred_ver,
            software_version=sw_ver,
            model_name=model_name,
            weights_version=weights_ver,
            weights_sha256=weights_sha,
        )


def aligned_precursor_evidence(peptides, n_flanks, evidence):
    """Require the same occurrence order and observed upstream sequences."""
    if n_flanks is None:
        raise ValueError("Reusing precursor evidence requires explicit n_flanks")
    rows = list(evidence)
    if len(rows) != len(peptides):
        raise ValueError("Expected one precursor evidence record per peptide")
    for i, (pep, n, row) in enumerate(zip(peptides, n_flanks, rows, strict=True)):
        if (row.peptide, row.n_flank) != (pep.strip().upper(), n.strip().upper()):
            raise ValueError(f"Mismatched precursor evidence at input {i}")
    return rows


class Class1Processing(BasePredictor):
    """Combine allele-independent class I processing predictions.

    Parameters
    ----------
    mode : {"default", "mechanistic"}
        Use MHCflurry processing and DeepTAP (60/40), or human pepsickle
        C-terminal cleavage and DeepTAP (50/50).
    weights : mapping, optional
        Override the weights with named components. ERAMER is evidence
        only and is never silently added to the weighted sum.
    mhcflurry_predictor, deeptap_predictor, pepsickle_predictor, eramer_predictor : optional
        Configured component instances. Each supplied component is reported,
        even if it carries no weight. The default TAP classifier uses the
        maximum over extensions of zero to four residues.
    include_eramer, include_pepsickle : bool
        Report additional evidence using the default component models.
    default_peptide_lengths : sequence of int
        Protein scan lengths, default 8 through 12.
    calibration : mapping, optional
        Fixed component distributions. The input batch never sets the scale.
    """

    uses_flanking_sequences = True
    prediction_method_name = "class1_processing"

    def __init__(
        self, mode="default", weights=None, *, mhcflurry_predictor=None,
        deeptap_predictor=None, pepsickle_predictor=None, eramer_predictor=None,
        pepsickle_constitutive_predictor=None, pepsickle_immunoproteasome_predictor=None,
        proteasome_state=None,
        include_eramer=False, include_pepsickle=False,
        default_peptide_lengths=DEFAULT_CLASS1_EPITOPE_LENGTHS, calibration=None,
    ):
        from .apm_conditioning import coerce_proteasome_state

        super().__init__(default_peptide_lengths=default_peptide_lengths)
        self.mode = mode
        self.weights = processing_weights(mode, weights)
        self.calibration = load_processing_calibration() if calibration is None else calibration
        self.proteasome_state = coerce_proteasome_state(proteasome_state)
        self.components = {}
        if "mhcflurry_processing" in self.weights or mhcflurry_predictor is not None:
            self.components["mhcflurry_processing"] = (Kind.antigen_processing, mhcflurry_predictor)
        if "deeptap" in self.weights or deeptap_predictor is not None:
            tap = DeepTAP() if deeptap_predictor is None else deeptap_predictor
            if isinstance(tap, DeepTAP) and (tap.task_type != "cla" or
                    (tap.aggregation, tuple(tap.precursor_overhangs)) not in {
                        ("max", (0, 1, 2, 3, 4)), ("mean", (3, 4)), ("max", (0,)),
                    }):
                raise ValueError("Expected a calibrated DeepTAP classifier configuration")
            self.components["deeptap"] = (Kind.tap_transport, tap)

        has_custom_ci = (
            pepsickle_constitutive_predictor is not None
            or pepsickle_immunoproteasome_predictor is not None
        )
        pepsickle_active = (
            "pepsickle" in self.weights
            or include_pepsickle
            or pepsickle_predictor is not None
            or has_custom_ci
        )
        if self.proteasome_state is not None and not pepsickle_active:
            raise ValueError(
                "proteasome_state requires Pepsickle cleavage to be active "
                "(use mode='mechanistic', include 'pepsickle' in weights, or pass include_pepsickle=True)."
            )
        if has_custom_ci and (
            self.proteasome_state is None
            or self.proteasome_state.immunoproteasome_weight is None
        ):
            raise ValueError(
                "pepsickle_constitutive_predictor / pepsickle_immunoproteasome_predictor "
                "require a proteasome_state with a finite immunoproteasome_weight."
            )

        self._blended_proteasome = (
            self.proteasome_state is not None
            and self.proteasome_state.immunoproteasome_weight is not None
        )
        if self._blended_proteasome:
            if pepsickle_predictor is not None:
                raise ValueError(
                    "Cannot combine pepsickle_predictor with blended proteasome_state; "
                    "pass pepsickle_constitutive_predictor and/or pepsickle_immunoproteasome_predictor."
                )
            from mhctools import Pepsickle

            const_model = (
                Pepsickle(model_type="in-vitro-2", human_only=True, proteasome_type="C", scoring="cterm")
                if pepsickle_constitutive_predictor is None
                else pepsickle_constitutive_predictor
            )
            immuno_model = (
                Pepsickle(model_type="in-vitro-2", human_only=True, proteasome_type="I", scoring="cterm")
                if pepsickle_immunoproteasome_predictor is None
                else pepsickle_immunoproteasome_predictor
            )
            self.components["pepsickle_constitutive"] = (Kind.proteasome_cleavage, const_model)
            self.components["pepsickle_immunoproteasome"] = (Kind.proteasome_cleavage, immuno_model)
        elif pepsickle_active:
            if pepsickle_predictor is None:
                from mhctools import Pepsickle
                pepsickle_predictor = Pepsickle(model_type="epitope", human_only=True, scoring="cterm")
            self.components["pepsickle"] = (Kind.proteasome_cleavage, pepsickle_predictor)
        if include_eramer or eramer_predictor is not None:
            self.components["eramer"] = (Kind.erap_trimming, ERAMER() if eramer_predictor is None else eramer_predictor)

    def kind_support(self):
        kinds = dict.fromkeys([Kind.antigen_processing, *(kind for kind, _ in self.components.values())])
        return {kind: {"mhc_dependence": "none", "mhc_class": "I"} for kind in kinds}

    def protein_flank_lengths(self):
        return _component_protein_flank_lengths(self.components)

    def protein_input_flank_lengths(self):
        return self.protein_flank_lengths()

    def predict_precursors(self, peptides, n_flanks) -> list[Class1PrecursorEvidence]:
        """Collect individual DeepTAP and optional ERAMER predictions once.

        Parameters
        ----------
        peptides, n_flanks : str or iterable of str
            Mature peptides and aligned, observed upstream context.

        Returns
        -------
        list of Class1PrecursorEvidence
            One record per occurrence. Pass these to processing and
            presentation as ``precursor_evidence`` to share a single run.
        """
        peptides, nf, _ = self._check_flank_inputs(peptides, n_flanks)
        if nf is None:
            raise ValueError("predict_precursors requires explicit n_flanks")
        peptides = [p.strip().upper() for p in peptides]
        nf = [n.strip().upper() for n in nf]
        batches = {}
        for name, model_type in (("deeptap", DeepTAP), ("eramer", ERAMER)):
            if name not in self.components:
                continue
            _, model = self.components[name]
            if not isinstance(model, model_type):
                raise TypeError(f"Expected a {model_type.__name__} adapter to collect {name} evidence")
            batch = model.predict_precursors(peptides, nf)
            for pep, n, row in zip(peptides, nf, batch, strict=True):
                expected = model.precursor_sequences(pep, n)
                if {p.peptide for p in row.values()} != set(expected):
                    raise ValueError(f"Incomplete {name} precursor predictions for {pep}")
            batches[name] = batch
        if not batches:
            raise ValueError("Configure DeepTAP or ERAMER to collect precursor evidence")
        return [
            Class1PrecursorEvidence(p, n, **{name: batch[i] for name, batch in batches.items()})
            for i, (p, n) in enumerate(zip(peptides, nf, strict=True))
        ]

    def predict(self, peptides, n_flanks=None, c_flanks=None, *, precursor_evidence=None):
        """Score mature epitopes and their processing components.

        Parameters
        ----------
        peptides : sequence of str
            Mature class I epitopes in occurrence order.
        n_flanks, c_flanks : sequence of str, optional
            Aligned upstream and downstream context. Omit for unflanked
            inference. An explicit empty string denotes a known terminus.
        precursor_evidence : sequence of Class1PrecursorEvidence, optional
            Reuse the output of ``predict_precursors`` for this batch.

        Returns
        -------
        list of mhctools.PeptideResult
            Composite first, followed by the aligned component evidence.
            Components without a possible precursor have missing scores.
        """
        return self.predict_components(
            peptides, n_flanks, c_flanks, precursor_evidence=precursor_evidence)

    def predict_components(self, peptides, n_flanks, c_flanks, *, precursor_evidence=None, cleavage=None):
        """Combine aligned inputs, retaining native cleavage results for protein scans."""
        from .apm_conditioning import PEPSICKLE_PROTEASOME_BLEND_METHOD

        peptides, nf, cf = self._check_flank_inputs(peptides, n_flanks, c_flanks)
        peptides = [p.strip().upper() for p in peptides]
        nf = [n.strip().upper() for n in nf] if nf is not None else None
        cf = [c.strip().upper() for c in cf] if cf is not None else None
        cleavage_by_component: dict[str, list[Any]] = {}
        if cleavage is not None:
            if isinstance(cleavage, Mapping):
                for key, val in cleavage.items():
                    if key not in self.components:
                        raise ValueError(f"Precomputed cleavage component {key!r} is not configured")
                    rows_list = list(val)
                    if len(rows_list) != len(peptides):
                        raise ValueError(f"Expected one cleavage result per peptide for {key!r}")
                    cleavage_by_component[key] = rows_list
            else:
                if "pepsickle" not in self.components:
                    raise ValueError("Precomputed cleavage requires a pepsickle component")
                rows_list = list(cleavage)
                if len(rows_list) != len(peptides):
                    raise ValueError("Expected one cleavage result per peptide")
                cleavage_by_component["pepsickle"] = rows_list
        if precursor_evidence is not None:
            precursor_evidence = aligned_precursor_evidence(peptides, nf, precursor_evidence)
        if not peptides:
            return []
        upstream = nf if nf is not None else [""] * len(peptides)
        downstream = cf if cf is not None else [""] * len(peptides)
        by_component = {}
        for name, (kind, model) in self.components.items():
            if precursor_evidence is not None and name in ("deeptap", "eramer"):
                if not isinstance(model, (DeepTAP, ERAMER)):
                    raise TypeError(f"Expected a native {name} adapter to reuse precursor evidence")
                by_component[name] = [
                    row.aggregate(kind, model.precursor_sequences(row.peptide, row.n_flank),
                                  model.aggregation, c)
                    for row, c in zip(precursor_evidence, downstream, strict=True)
                ]
                continue
            if model is None:
                if name != "mhcflurry_processing":
                    raise ValueError(f"Missing component predictor for {name}")
                model = MHCflurry_Processing()
                self.components[name] = (kind, model)
            if name in cleavage_by_component:
                aligned = list(aligned_peptide_results(peptides, cleavage_by_component[name]))
                for result, n, c in zip(aligned, upstream, downstream, strict=True):
                    for pred in result.preds:
                        if nf is not None and pred.n_flank and not n.endswith(pred.n_flank.strip().upper()):
                            raise ValueError(
                                f"Cleavage n_flank {pred.n_flank!r} disagrees with {n!r} for {pred.peptide}")
                        if cf is not None and pred.c_flank and not c.startswith(pred.c_flank.strip().upper()):
                            raise ValueError(
                                f"Cleavage c_flank {pred.c_flank!r} disagrees with {c!r} for {pred.peptide}")
            else:
                if isinstance(model, (DeepTAP, ERAMER)) and (nf is not None or isinstance(model, ERAMER)):
                    rows = predict_precursor_evidence(model, peptides, upstream, downstream)
                else:
                    rows = model.predict(peptides, n_flanks=nf, c_flanks=cf)
                aligned = aligned_peptide_results(peptides, rows, n_flanks=nf, c_flanks=cf)
            predictions = []
            for peptide, result in zip(peptides, aligned, strict=True):
                matches = [p for p in result.preds if p.kind == kind]
                if len(matches) != 1:
                    raise ValueError(f"Expected one {name} prediction for {peptide}")
                predictions.append(matches[0])
            by_component[name] = predictions

        mf = self.components.get("mhcflurry_processing", (None, None))[1]
        tap = self.components.get("deeptap", (None, None))[1]
        pep = (
            self.components.get("pepsickle_constitutive", (None, None))[1]
            if self._blended_proteasome
            else self.components.get("pepsickle", (None, None))[1]
        )
        flanked = (nf is not None or cf is not None) and getattr(mf, "use_flanks", True)
        references = {
            "mhcflurry_processing": ("mhcflurry_processing_with_flanks" if flanked
                                     else "mhcflurry_processing_without_flanks"),
            "pepsickle": (
                "pepsickle_human_nterm_cterm"
                if _is_pepsickle_nterm_cterm(pep)
                else "pepsickle_human_cterm"
            ),
        }
        extensions = tuple(k for k in getattr(tap, "precursor_overhangs", (0, 1, 2, 3, 4)) if k)
        lam = (
            float(self.proteasome_state.immunoproteasome_weight)
            if (self._blended_proteasome and self.proteasome_state is not None
                and self.proteasome_state.immunoproteasome_weight is not None)
            else None
        )
        results = []
        for i, (peptide, n, c) in enumerate(zip(peptides, upstream, downstream, strict=True)):
            references["deeptap"] = "deeptap_cla_k0"
            has_extension = (
                any(len(seq) > len(peptide) for seq in tap.precursor_sequences(peptide, n))
                if isinstance(tap, DeepTAP)
                else bool(n and extensions and expand_tap_precursors(peptide, n, extensions))
            )
            if has_extension:
                references["deeptap"] = ("deeptap_cla_mean_k3_4" if getattr(tap, "aggregation", None) == "mean"
                                         else "deeptap_cla_max_k0_4")
            scores = {
                name: rows[i].score
                for name, rows in by_component.items()
                if name not in ("pepsickle_constitutive", "pepsickle_immunoproteasome")
                and rows[i].score is not None
            }
            extra_evidence: list[Prediction] = []
            if lam is not None:
                c_score = by_component["pepsickle_constitutive"][i].score
                i_score = by_component["pepsickle_immunoproteasome"][i].score
                if lam == 0.0:
                    blended = float(c_score) if c_score is not None else None
                elif lam == 1.0:
                    blended = float(i_score) if i_score is not None else None
                else:
                    blended = (
                        ((1.0 - lam) * float(c_score) + lam * float(i_score))
                        if (c_score is not None and i_score is not None)
                        else None
                    )
                if blended is not None:
                    scores["pepsickle"] = blended
                extra_evidence.append(
                    Prediction(
                        kind=Kind.proteasome_cleavage,
                        score=blended,
                        peptide=peptide,
                        n_flank=n,
                        c_flank=c,
                        predictor_name=PEPSICKLE_PROTEASOME_BLEND_METHOD,
                    )
                )
            score, _, rank = combine_processing_scores(scores, self.weights, references, self.calibration)
            combined = Prediction(kind=Kind.antigen_processing, score=score, percentile_rank=rank,
                                  peptide=peptide, n_flank=n, c_flank=c, predictor_name=self.prediction_method_name)
            evidence = [*extra_evidence, *(replace(rows[i], n_flank=n, c_flank=c) for rows in by_component.values())]
            results.append(PeptideResult(preds=(combined, *evidence)))
        return results

    @property
    def protein_cleavage_models(self) -> dict[str, Any]:
        """Return all configured native Pepsickle protein scanners keyed by component name."""
        from mhctools import Pepsickle

        return {
            name: model
            for name, (_, model) in self.components.items()
            if isinstance(model, Pepsickle)
        }

    @property
    def protein_cleavage_model(self):
        """Return the primary native protein scanner when cleavage is part of the recipe."""
        scanners = self.protein_cleavage_models
        return next(iter(scanners.values()), None)

    def predict_proteins(self, sequence_dict, peptide_lengths=None):
        """Scan complete sequences with native protein cleavage at their ends."""
        if not self.protein_cleavage_models:
            return super().predict_proteins(sequence_dict, peptide_lengths)
        from .protein_predictions import _protein_windows
        sources = _normalize_sequence_dict(sequence_dict)
        windows = _protein_windows(sources, self._check_peptide_lengths(peptide_lengths))
        return self.predict_cleavage_windows(sources, windows)

    def predict_cleavage_windows(self, sources, windows):
        """Combine native protein cleavage with the other components.

        Parameters
        ----------
        sources : mapping of str to str
            Original protein sequences.
        windows : iterable of (str, int, int)
            Source, zero-based offset and length of each selected peptide.

        Returns
        -------
        dict of str to list of mhctools.PeptideResult
            Scores for the requested windows at their original locations.
        """
        return _predict_pepsickle_cleavage_windows(self, sources, windows)

    def predict_with_flanks(self, peptides, n_flanks, c_flanks, *, precursor_evidence=None):
        return self.predict(peptides, n_flanks, c_flanks, precursor_evidence=precursor_evidence)

    def predict_dataframe(self, peptides, sample_name="", n_flanks=None, c_flanks=None, *, precursor_evidence=None):
        """Return processing scores and their components in long form."""
        rows = self.predict(peptides, n_flanks, c_flanks, precursor_evidence=precursor_evidence)
        return peptide_results_dataframe(rows, sample_name)
