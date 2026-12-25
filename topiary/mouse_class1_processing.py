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

"""Murine (Mus musculus) class I antigen-processing recipes and GRCm39 calibration.

Combines Burgevin et al. (2008) murine TAP SMM transport (``mhctools.MouseTAPSMM``)
with all-mammal Pepsickle proteasomal cleavage (``Pepsickle(human_only=False)``),
standardized against fixed Ensembl GRCm39 canonical mouse proteome distributions
(``mouse_class1_processing_calibration.json``). Unlike human :class:`Class1Processing`,
no human-only models (DeepTAP, MHCflurry processing, ERAMER, or human-only
Pepsickle) are used.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from importlib.resources import files
import json
import math
from numbers import Real
from typing import Any

from mhctools import Kind, MouseTAPSMM, PeptideResult, Prediction, TAPSMM
from mhctools.base_predictor import BasePredictor, _normalize_sequence_dict
from mhctools.pred import aligned_peptide_results, peptide_results_dataframe

from .class1_processing import (
    processing_score_from_z,
    standardize_processing_score,
)
from .defaults import DEFAULT_CLASS1_EPITOPE_LENGTHS

MOUSE_CALIBRATION_RESOURCE_FILENAME = "mouse_class1_processing_calibration.json"

DEFAULT_MOUSE_CLASS1_PROCESSING_WEIGHTS: dict[str, float] = {
    "pepsickle": 0.5,
    "tap_smm_mouse": 0.5,
}

PEPSICKLE_ALL_MAMMAL_CONSTITUTIVE_METHOD = "pepsickle-in-vitro-2-all-mammal-constitutive"
PEPSICKLE_ALL_MAMMAL_IMMUNOPROTEASOME_METHOD = "pepsickle-in-vitro-2-all-mammal-immunoproteasome"
PEPSICKLE_ALL_MAMMAL_PROTEASOME_BLEND_METHOD = "pepsickle_all_mammal_proteasome_blend"

_MOUSE_SUPPORTED_WEIGHT_COMPONENTS = frozenset((
    "pepsickle",
    "tap_smm_mouse",
))

_PEPSICKLE_CONSTITUTIVE_CAL_KEY = "pepsickle_all_mammal_invitro2_constitutive"
_PEPSICKLE_IMMUNOPROTEASOME_CAL_KEY = "pepsickle_all_mammal_invitro2_immunoproteasome"


def load_mouse_processing_calibration() -> dict[str, Any]:
    """Read the fixed Ensembl GRCm39 mouse-proteome calibration used by MouseClass1Processing.

    Returns
    -------
    dict
        Reference provenance, component means, SDs, medians, and empirical
        0–100 percentiles computed on canonical GRCm39 mouse proteins.
    """
    return json.loads(
        files("topiary")
        .joinpath(MOUSE_CALIBRATION_RESOURCE_FILENAME)
        .read_text(encoding="utf-8")
    )


def mouse_processing_weights(
    weights: Mapping[str, float] | str | None = None,
) -> dict[str, float]:
    """Validate and normalize murine class I processing component weights.

    Parameters
    ----------
    weights : mapping of str to float, str, or None, optional
        Defaults to ``{"pepsickle": 0.5, "tap_smm_mouse": 0.5}``. Accepts
        either a mapping or a comma-separated ``"component=weight"`` string
        (for example ``"pepsickle=0.4,tap_smm_mouse=0.6"``).

    Returns
    -------
    dict of str to float
        Validated positive weights summing to one.
    """
    if weights is None:
        return dict(DEFAULT_MOUSE_CLASS1_PROCESSING_WEIGHTS)
    if isinstance(weights, str):
        if not weights.strip():
            raise ValueError(
                "Mouse processing weights must be a nonempty comma-separated "
                "'component=weight' string (for example 'pepsickle=0.5,tap_smm_mouse=0.5')."
            )
        parsed: dict[str, float] = {}
        for token in weights.split(","):
            item = token.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(
                    f"Invalid mouse processing weight entry {item!r}; expected 'component=weight'."
                )
            raw_name, raw_val = item.split("=", 1)
            name = raw_name.strip().lower()
            if name in parsed:
                raise ValueError(f"Duplicate mouse processing weight component {name!r}.")
            try:
                parsed[name] = float(raw_val.strip())
            except ValueError as error:
                raise ValueError(
                    f"Invalid numeric weight for {name!r}: {raw_val.strip()!r}."
                ) from error
        raw_weights: Mapping[str, float] = parsed
    elif isinstance(weights, Mapping):
        raw_weights = weights
    else:
        raise TypeError("Mouse processing weights must be a mapping, string, or None")

    if not raw_weights:
        raise ValueError("Mouse processing weights must not be empty")
    unknown = sorted(set(raw_weights) - _MOUSE_SUPPORTED_WEIGHT_COMPONENTS)
    if unknown:
        raise ValueError(
            f"Unsupported mouse processing component(s): {', '.join(unknown)}; "
            f"choose from {sorted(_MOUSE_SUPPORTED_WEIGHT_COMPONENTS)}"
        )
    cleaned: dict[str, float] = {}
    for name, value in raw_weights.items():
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"Invalid weight for {name!r}: {value!r}")
        weight = float(value)
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(f"Invalid weight for {name!r}: {value!r}")
        if weight > 0.0:
            cleaned[str(name)] = weight
    total = sum(cleaned.values())
    if total <= 0.0:
        raise ValueError("Mouse processing weights must include at least one positive weight")
    return {name: weight / total for name, weight in cleaned.items()}


def _calibration_mean_std(components: Mapping[str, Any], key: str) -> tuple[float, float]:
    if key not in components:
        raise KeyError(
            f"Unknown mouse processing calibration component {key!r}; "
            f"choose from {sorted(components)}"
        )
    stats = components[key]
    mean = float(stats["mean"])
    std = float(stats["std"])
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0.0:
        raise ValueError(
            f"Invalid calibration statistics for {key!r}: mean={mean!r}, std={std!r}"
        )
    return mean, std


def mouse_class1_processing_expression(
    *,
    weights: Mapping[str, float] | str | None = None,
    tap_reference: str = "tap_smm_mouse_k0",
    pepsickle_reference: str = "pepsickle_all_mammal_cterm",
    proteasome_state=None,
    pepsickle_constitutive_method: str | None = None,
    pepsickle_immunoproteasome_method: str | None = None,
    calibration: Mapping[str, Any] | None = None,
):
    """Build an adjustable Topiary DSL expression for fixed-scale murine class I processing.

    Standardizes murine TAP transport (``tap_smm_mouse``) and all-mammal
    Pepsickle cleavage (``pepsickle``, or proteasome-blended all-mammal
    ``in-vitro-2`` constitutive/immunoproteasome cleavage) against the fixed
    Ensembl GRCm39 reference distributions in
    ``mouse_class1_processing_calibration.json``, applying the exact same
    weighted sigmoid transform used by :class:`MouseClass1Processing`.

    Parameters
    ----------
    weights : mapping or str, optional
        Component weights over ``{"pepsickle", "tap_smm_mouse"}`` (default
        50/50). Accepts a mapping or ``"pepsickle=0.6,tap_smm_mouse=0.4"``.
    tap_reference : str, default "tap_smm_mouse_k0"
        Calibration key for ``tap_smm_mouse`` (``"tap_smm_mouse_k0"`` or
        ``"tap_smm_mouse_mean_k0_1"``).
    pepsickle_reference : str, default "pepsickle_all_mammal_cterm"
        Calibration key for unconditioned ``pepsickle``
        (``"pepsickle_all_mammal_cterm"`` or
        ``"pepsickle_all_mammal_nterm_cterm"``).
    proteasome_state : ProteasomeState, float, or str, optional
        Optional sample proteasome conditioning (``ProteasomeState``, explicit
        ``lambda`` in ``[0, 1]``, or regime name). When resolved to a finite
        ``lambda``, blends standardized all-mammal ``in-vitro-2`` constitutive
        and immunoproteasome cleavage scores so the reference mean stays zero
        across ``lambda`` in ``[0, 1]``. Requires ``"pepsickle"`` in *weights*.
        An unmeasured ``ProteasomeState`` (``immunoproteasome_weight=None``)
        falls back explicitly to unconditioned ``pepsickle``.
    pepsickle_constitutive_method, pepsickle_immunoproteasome_method : str, optional
        Method name overrides for constitutive and immunoproteasome all-mammal
        Pepsickle rows.
    calibration : mapping, optional
        Calibration dictionary; defaults to
        :func:`load_mouse_processing_calibration`.

    Returns
    -------
    topiary.ranking.DSLNode
        Serializable Topiary DSL expression scoring murine class I processing
        in ``(0, 1)``.
    """
    from .apm_conditioning import coerce_proteasome_state
    from .ranking.nodes import ProteasomeCleavage, TapTransport, peptide_view

    resolved_weights = mouse_processing_weights(weights)
    resolved_proteasome = coerce_proteasome_state(proteasome_state)
    if resolved_proteasome is not None and "pepsickle" not in resolved_weights:
        raise ValueError(
            "proteasome_state requires a mouse processing recipe containing 'pepsickle'."
        )
    cal = load_mouse_processing_calibration() if calibration is None else calibration
    components = cal["components"]

    z_expr = None
    for name, weight in resolved_weights.items():
        if name == "tap_smm_mouse":
            mean, std = _calibration_mean_std(components, tap_reference)
            standardized = (peptide_view(TapTransport["tap_smm_mouse"].score) - mean) / std
        elif name == "pepsickle":
            if (
                resolved_proteasome is not None
                and resolved_proteasome.immunoproteasome_weight is not None
            ):
                lam = float(resolved_proteasome.immunoproteasome_weight)
                c_method = pepsickle_constitutive_method or PEPSICKLE_ALL_MAMMAL_CONSTITUTIVE_METHOD
                i_method = pepsickle_immunoproteasome_method or PEPSICKLE_ALL_MAMMAL_IMMUNOPROTEASOME_METHOD
                c_mean, c_std = _calibration_mean_std(components, _PEPSICKLE_CONSTITUTIVE_CAL_KEY)
                i_mean, i_std = _calibration_mean_std(components, _PEPSICKLE_IMMUNOPROTEASOME_CAL_KEY)
                z_c = (peptide_view(ProteasomeCleavage[c_method].score) - c_mean) / c_std
                z_i = (peptide_view(ProteasomeCleavage[i_method].score) - i_mean) / i_std
                if lam == 0.0:
                    standardized = z_c
                elif lam == 1.0:
                    standardized = z_i
                else:
                    standardized = (1.0 - lam) * z_c + lam * z_i
            else:
                mean, std = _calibration_mean_std(components, pepsickle_reference)
                standardized = (peptide_view(ProteasomeCleavage["pepsickle"].score) - mean) / std
        else:
            raise ValueError(f"Unsupported mouse processing component {name!r}")
        term = weight * standardized
        z_expr = term if z_expr is None else (z_expr + term)

    assert z_expr is not None
    return 1.0 / (1.0 + (-(z_expr.clip(-30.0, 30.0))).exp())


class MouseClass1Processing(BasePredictor):
    """Combine allele-independent murine (Mus musculus) class I processing predictions.

    Combines all-mammal Pepsickle proteasomal cleavage
    (``Pepsickle(human_only=False)``) and murine TAP SMM transport
    (:class:`mhctools.MouseTAPSMM`, Burgevin et al. 2008) standardized against
    fixed Ensembl GRCm39 mouse proteome reference distributions.

    Parameters
    ----------
    weights : mapping or str, optional
        Component weights over ``{"pepsickle", "tap_smm_mouse"}`` (default
        50/50).
    tap_predictor : mhctools.MouseTAPSMM, optional
        Optional configured murine TAP SMM predictor. Non-mouse ``TAPSMM``
        instances are rejected with ``ValueError``.
    pepsickle_predictor : mhctools.Pepsickle, optional
        Optional all-mammal Pepsickle instance (``human_only=False``) when
        unconditioned cleavage is used.
    pepsickle_constitutive_predictor, pepsickle_immunoproteasome_predictor : mhctools.Pepsickle, optional
        Optional all-mammal constitutive / immunoproteasome Pepsickle instances
        when *proteasome_state* specifies a finite blend weight.
    proteasome_state : ProteasomeState, float, or str, optional
        Optional sample proteasome conditioning (``ProteasomeState``, explicit
        ``lambda`` in ``[0, 1]``, or named regime). When resolved to a finite
        ``lambda``, evaluates all-mammal ``in-vitro-2`` constitutive and
        immunoproteasome cleavage, emits both raw components plus
        ``pepsickle_all_mammal_proteasome_blend``, and blends standardized
        cleavage z-scores without shifting the baseline scale.
    default_peptide_lengths : sequence of int
        Protein scan lengths, default 8 through 12.
    calibration : mapping, optional
        Fixed GRCm39 component distributions; defaults to
        :func:`load_mouse_processing_calibration`.
    """

    uses_flanking_sequences = True
    prediction_method_name = "mouse_class1_processing"
    species = "Mus musculus"

    def __init__(
        self,
        weights: Mapping[str, float] | str | None = None,
        *,
        tap_predictor=None,
        pepsickle_predictor=None,
        pepsickle_constitutive_predictor=None,
        pepsickle_immunoproteasome_predictor=None,
        proteasome_state=None,
        default_peptide_lengths=DEFAULT_CLASS1_EPITOPE_LENGTHS,
        calibration: Mapping[str, Any] | None = None,
    ):
        from mhctools import Pepsickle
        from .apm_conditioning import coerce_proteasome_state

        super().__init__(default_peptide_lengths=default_peptide_lengths)
        self.weights = mouse_processing_weights(weights)
        self.calibration = (
            load_mouse_processing_calibration() if calibration is None else calibration
        )
        self.proteasome_state = coerce_proteasome_state(proteasome_state)
        self.components: dict[str, tuple[str, Any]] = {}

        if "tap_smm_mouse" in self.weights or tap_predictor is not None:
            tap = MouseTAPSMM() if tap_predictor is None else tap_predictor
            if isinstance(tap, TAPSMM) and getattr(tap, "species", None) != "Mus musculus":
                raise ValueError(
                    "MouseClass1Processing requires a Mus musculus TAPSMM predictor "
                    f"(MouseTAPSMM), got species={getattr(tap, 'species', None)!r}."
                )
            if isinstance(tap, TAPSMM) and (
                tuple(tap.precursor_overhangs) not in {(0,), (0, 1)}
                or (tuple(tap.precursor_overhangs) == (0, 1) and tap.aggregation != "mean")
            ):
                raise ValueError(
                    "MouseClass1Processing requires a calibrated MouseTAPSMM configuration "
                    "(precursor_overhangs=(0,) or (0, 1) with aggregation='mean')."
                )
            self.components["tap_smm_mouse"] = (Kind.tap_transport, tap)

        has_custom_ci = (
            pepsickle_constitutive_predictor is not None
            or pepsickle_immunoproteasome_predictor is not None
        )
        pepsickle_active = (
            "pepsickle" in self.weights
            or pepsickle_predictor is not None
            or has_custom_ci
        )
        if self.proteasome_state is not None and not pepsickle_active:
            raise ValueError(
                "proteasome_state requires Pepsickle cleavage to be active in MouseClass1Processing."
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
            const_model = (
                Pepsickle(
                    model_type="in-vitro-2",
                    human_only=False,
                    proteasome_type="C",
                    scoring="cterm",
                )
                if pepsickle_constitutive_predictor is None
                else pepsickle_constitutive_predictor
            )
            immuno_model = (
                Pepsickle(
                    model_type="in-vitro-2",
                    human_only=False,
                    proteasome_type="I",
                    scoring="cterm",
                )
                if pepsickle_immunoproteasome_predictor is None
                else pepsickle_immunoproteasome_predictor
            )
            for label, model in (("constitutive", const_model), ("immunoproteasome", immuno_model)):
                if isinstance(model, Pepsickle) and getattr(model, "human_only", False):
                    raise ValueError(
                        f"MouseClass1Processing {label} Pepsickle must use human_only=False "
                        "(all-mammal cleavage weights)."
                    )
            self.components["pepsickle_constitutive"] = (Kind.proteasome_cleavage, const_model)
            self.components["pepsickle_immunoproteasome"] = (Kind.proteasome_cleavage, immuno_model)
        elif pepsickle_active:
            model = (
                Pepsickle(model_type="epitope", human_only=False, scoring="cterm")
                if pepsickle_predictor is None
                else pepsickle_predictor
            )
            if isinstance(model, Pepsickle) and getattr(model, "human_only", False):
                raise ValueError(
                    "MouseClass1Processing requires all-mammal Pepsickle (human_only=False)."
                )
            self.components["pepsickle"] = (Kind.proteasome_cleavage, model)

    def _default_pred_kind(self):
        return Kind.antigen_processing

    def kind_support(self):
        kinds = {str(Kind.antigen_processing)}
        for kind, _ in self.components.values():
            kinds.add(str(kind))
        return {
            kind: {"mhc_dependence": "none", "mhc_class": "I"}
            for kind in kinds
        }

    def protein_flank_lengths(self) -> tuple[int, int]:
        """Return upstream and downstream context needed by active murine components."""
        n, c = 0, 0
        tap = self.components.get("tap_smm_mouse", (None, None))[1]
        if tap is not None:
            overhangs = getattr(tap, "precursor_overhangs", (0,))
            n = max(n, max(overhangs) if overhangs else 0)
        if any(k in self.components for k in ("pepsickle", "pepsickle_constitutive", "pepsickle_immunoproteasome")):
            n = max(n, 7)
            c = max(c, 7)
        return (n, c)

    def protein_input_flank_lengths(self) -> tuple[int, int]:
        """Alias matching MHCTools' protein flank declaration protocol."""
        return self.protein_flank_lengths()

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
        """Return the primary native Pepsickle scanner when cleavage is active."""
        scanners = self.protein_cleavage_models
        return next(iter(scanners.values()), None)

    def predict(self, peptides, n_flanks=None, c_flanks=None):
        """Predict combined murine processing scores and component evidence."""
        return self.predict_components(peptides, n_flanks, c_flanks)

    def predict_components(self, peptides, n_flanks, c_flanks, *, cleavage=None):
        """Combine aligned murine TAP and cleavage scores, retaining native cleavage results."""
        peptides, nf, cf = self._check_flank_inputs(peptides, n_flanks, c_flanks)
        peptides = [p.strip().upper() for p in peptides]
        nf = [n.strip().upper() for n in nf] if nf is not None else None
        cf = [c.strip().upper() for c in cf] if cf is not None else None

        cleavage_by_component: dict[str, list[Any]] = {}
        if cleavage is not None:
            if isinstance(cleavage, Mapping):
                for key, val in cleavage.items():
                    if key not in self.components:
                        raise ValueError(
                            f"Precomputed cleavage component {key!r} is not configured"
                        )
                    rows_list = list(val)
                    if len(rows_list) != len(peptides):
                        raise ValueError(
                            f"Expected one cleavage result per peptide for {key!r}"
                        )
                    cleavage_by_component[key] = rows_list
            else:
                if "pepsickle" not in self.components:
                    raise ValueError("Precomputed cleavage requires a pepsickle component")
                rows_list = list(cleavage)
                if len(rows_list) != len(peptides):
                    raise ValueError("Expected one cleavage result per peptide")
                cleavage_by_component["pepsickle"] = rows_list

        if not peptides:
            return []

        upstream = [""] * len(peptides) if nf is None else nf
        downstream = [""] * len(peptides) if cf is None else cf
        by_component: dict[str, list[Prediction]] = {}
        for name, (kind, model) in self.components.items():
            if name in cleavage_by_component:
                aligned = list(aligned_peptide_results(peptides, cleavage_by_component[name]))
                for result, n_val, c_val in zip(aligned, upstream, downstream, strict=True):
                    for pred in result.preds:
                        if nf is not None and pred.n_flank and not n_val.endswith(pred.n_flank.strip().upper()):
                            raise ValueError("Precomputed cleavage n_flank does not match input")
                        if cf is not None and pred.c_flank and not c_val.startswith(pred.c_flank.strip().upper()):
                            raise ValueError("Precomputed cleavage c_flank does not match input")
            else:
                rows = model.predict(peptides, n_flanks=nf, c_flanks=cf)
                aligned = list(aligned_peptide_results(peptides, rows))
            preds = []
            for result in aligned:
                matches = [p for p in result.preds if p.kind == kind]
                if len(matches) != 1:
                    raise ValueError(f"Expected one {kind} prediction per peptide from {name}")
                preds.append(matches[0])
            by_component[name] = preds

        tap = self.components.get("tap_smm_mouse", (None, None))[1]
        pep = (
            self.components.get("pepsickle_constitutive", (None, None))[1]
            if self._blended_proteasome
            else self.components.get("pepsickle", (None, None))[1]
        )
        tap_overhangs = tuple(getattr(tap, "precursor_overhangs", (0,)))
        tap_ref = "tap_smm_mouse_mean_k0_1" if tap_overhangs == (0, 1) else "tap_smm_mouse_k0"
        pep_ref = (
            "pepsickle_all_mammal_nterm_cterm"
            if getattr(pep, "scoring", None) == "nterm_cterm"
            else "pepsickle_all_mammal_cterm"
        )
        lam = (
            float(self.proteasome_state.immunoproteasome_weight)
            if (
                self._blended_proteasome
                and self.proteasome_state is not None
                and self.proteasome_state.immunoproteasome_weight is not None
            )
            else None
        )

        results: list[PeptideResult] = []
        for i, (peptide, n_val, c_val) in enumerate(zip(peptides, upstream, downstream, strict=True)):
            extra_evidence: list[Prediction] = []
            z_components: dict[str, float] = {}
            missing_required = False

            if "tap_smm_mouse" in self.weights:
                raw_tap = by_component["tap_smm_mouse"][i].score
                if raw_tap is None or not math.isfinite(float(raw_tap)):
                    missing_required = True
                else:
                    z_components["tap_smm_mouse"] = standardize_processing_score(
                        float(raw_tap), tap_ref, self.calibration
                    )

            if lam is not None:
                c_score = by_component["pepsickle_constitutive"][i].score
                i_score = by_component["pepsickle_immunoproteasome"][i].score
                blended = (
                    ((1.0 - lam) * float(c_score) + lam * float(i_score))
                    if (c_score is not None and i_score is not None)
                    else None
                )
                extra_evidence.append(
                    Prediction(
                        kind=Kind.proteasome_cleavage,
                        score=blended,
                        peptide=peptide,
                        n_flank=n_val,
                        c_flank=c_val,
                        predictor_name=PEPSICKLE_ALL_MAMMAL_PROTEASOME_BLEND_METHOD,
                    )
                )
                if "pepsickle" in self.weights:
                    if lam == 0.0:
                        if c_score is None or not math.isfinite(float(c_score)):
                            missing_required = True
                        else:
                            z_components["pepsickle"] = standardize_processing_score(
                                float(c_score), _PEPSICKLE_CONSTITUTIVE_CAL_KEY, self.calibration
                            )
                    elif lam == 1.0:
                        if i_score is None or not math.isfinite(float(i_score)):
                            missing_required = True
                        else:
                            z_components["pepsickle"] = standardize_processing_score(
                                float(i_score), _PEPSICKLE_IMMUNOPROTEASOME_CAL_KEY, self.calibration
                            )
                    elif (
                        c_score is None
                        or i_score is None
                        or not math.isfinite(float(c_score))
                        or not math.isfinite(float(i_score))
                    ):
                        missing_required = True
                    else:
                        z_c = standardize_processing_score(
                            float(c_score), _PEPSICKLE_CONSTITUTIVE_CAL_KEY, self.calibration
                        )
                        z_i = standardize_processing_score(
                            float(i_score), _PEPSICKLE_IMMUNOPROTEASOME_CAL_KEY, self.calibration
                        )
                        z_components["pepsickle"] = (1.0 - lam) * z_c + lam * z_i
            elif "pepsickle" in self.weights:
                raw_pep = by_component["pepsickle"][i].score
                if raw_pep is None or not math.isfinite(float(raw_pep)):
                    missing_required = True
                else:
                    z_components["pepsickle"] = standardize_processing_score(
                        float(raw_pep), pep_ref, self.calibration
                    )

            if missing_required:
                score, rank = None, None
            else:
                z = sum(
                    weight * z_components[comp_name]
                    for comp_name, weight in self.weights.items()
                )
                score = processing_score_from_z(z)
                rank = max(0.0, min(100.0, 100.0 * 0.5 * math.erfc(z / math.sqrt(2.0))))

            combined = Prediction(
                kind=Kind.antigen_processing,
                score=score,
                percentile_rank=rank,
                peptide=peptide,
                n_flank=n_val,
                c_flank=c_val,
                predictor_name=self.prediction_method_name,
            )
            evidence = [
                *extra_evidence,
                *(replace(rows[i], n_flank=n_val, c_flank=c_val) for rows in by_component.values()),
            ]
            results.append(PeptideResult(preds=(combined, *evidence)))
        return results

    def predict_proteins(self, sequence_dict, peptide_lengths=None):
        """Scan complete protein sequences with native all-mammal Pepsickle cleavage."""
        if not self.protein_cleavage_models:
            return super().predict_proteins(sequence_dict, peptide_lengths)
        from .protein_predictions import _protein_windows

        sources = _normalize_sequence_dict(sequence_dict)
        lengths = self.default_peptide_lengths if peptide_lengths is None else peptide_lengths
        windows = _protein_windows(sources, lengths)
        if not windows:
            return {name: [] for name in sources}
        return self.predict_cleavage_windows(sources, windows)

    def predict_cleavage_windows(self, sequence_dict, windows):
        """Score selected protein windows using native all-mammal Pepsickle cleavage."""
        scanners = self.protein_cleavage_models
        if not scanners:
            raise ValueError("Native cleavage windows require Pepsickle")
        n, c = self.protein_flank_lengths()
        windows = list(windows)
        sources = _normalize_sequence_dict(sequence_dict)
        if not windows:
            return {name: [] for name in sources}
        for name, pos, size in windows:
            if name not in sources or pos < 0 or size < 1 or pos + size > len(sources[name]):
                raise ValueError(f"Window {(name, pos, size)!r} is out of bounds")
        cleavage_map = {
            comp_name: scanner.predict_protein_windows(sources, windows)
            for comp_name, scanner in scanners.items()
        }
        first_cleavage = next(iter(cleavage_map.values()))
        peptides = [row.preds[0].peptide for row in first_cleavage]
        upstream = [sources[name][max(0, pos - n) : pos] for name, pos, _ in windows]
        downstream = [sources[name][pos + size : pos + size + c] for name, pos, size in windows]
        cleavage_arg = (
            cleavage_map["pepsickle"] if list(cleavage_map) == ["pepsickle"] else cleavage_map
        )
        combined = self.predict_components(peptides, upstream, downstream, cleavage=cleavage_arg)
        results: dict[str, list[PeptideResult]] = {name: [] for name in sources}
        for (name, pos, _), row in zip(windows, combined, strict=True):
            results[name].append(
                PeptideResult(
                    preds=tuple(
                        replace(pred, source_sequence_name=name, offset=pos) for pred in row.preds
                    )
                )
            )
        return results

    def predict_proteins_dataframe(self, sequence_dict, peptide_lengths=None, sample_name=""):
        """``predict_proteins()`` flattened to a DataFrame."""
        return peptide_results_dataframe(
            self.predict_proteins(sequence_dict, peptide_lengths), sample_name
        )
