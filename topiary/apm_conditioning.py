"""Sample RNA-conditioned antigen-processing blends and enzyme panels (#829).

Provides pure, provenance-preserving conditioning over stateless upstream
processing models in ``mhctools``:

1. **Proteasome catalytic state (Class I)**: infer or specify an
   immunoproteasome blend weight ``lambda`` in ``[0, 1]`` from
   ``PSMB8/PSMB9/PSMB10`` relative to constitutive ``PSMB5/PSMB6/PSMB7``
   subunits for blending ``Pepsickle(model_type="in-vitro-2", human_only=True)``
   constitutive (``"C"``) and immunoproteasome (``"I"``) cleavage scores while
   retaining ``PSMB11`` (thymoproteasome beta5t) as distinct state metadata.
2. **ER trimming context (ERAP1 / ERAP2)**: annotate and gate ``ERAMER``
   (canonical human ERAP1 PWM) and ``erap2-basic`` (binary motif rule) using
   sample ``ERAP1``/``ERAP2`` expression, optional ``ERAP2``-null status, and
   species biology (mice lack ``Erap2``).
3. **Endolysosomal / APC enzyme panel conditioning**: select, omit, and
   annotate ``mhctools`` protease models across ``CTSS``, ``CTSL``, ``CTSB``,
   ``CTSH``, ``LGMN``, ``ELANE``, ``CTSG``, and ``LNPEP`` with explicit
   tracking of upstream model gaps (``CTSL``, ``LGMN``) and evidence types.

Guardrails enforced throughout:

- Missing/unmeasured genes stay ``None`` and are never coerced to ``0.0`` or
  used to fabricate blend weights.
- Bulk tumor RNA admixture is flagged explicitly unless the caller states
  ``expression_source="deconvolved_tumor"`` or ``"cell_type_specific"``.
- mRNA abundance is strictly conditioning and provenance metadata, never
  evidence of active-site availability, zymogen activation, or compartment pH.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from numbers import Real
from types import MappingProxyType
from typing import Any

import pandas as pd
from pyensembl import normalize_ensembl_id, normalize_species_name

from .rna.gene_expression import GeneExpressionTable
from .rna.proxy_expression import (
    BulkGeneExpressionLookup,
    CohortProxyExpressionLookup,
)


CONSTITUTIVE_PROTEASOME_GENES: tuple[str, ...] = ("PSMB5", "PSMB6", "PSMB7")
IMMUNOPROTEASOME_GENES: tuple[str, ...] = ("PSMB8", "PSMB9", "PSMB10")
THYMOPROTEASOME_GENE: str = "PSMB11"
ER_TRIMMING_GENES: tuple[str, ...] = ("ERAP1", "ERAP2")
ENDOLYSOSOMAL_ENZYME_GENES: tuple[str, ...] = (
    "CTSS",
    "CTSL",
    "CTSB",
    "CTSH",
    "LGMN",
    "ELANE",
    "CTSG",
    "LNPEP",
)

#: Verified primary-assembly GRCh38 Ensembl gene IDs for canonical human APM genes.
APM_HUMAN_ENSEMBL_IDS: Mapping[str, str] = MappingProxyType({
    "PSMB5": "ENSG00000100804",
    "PSMB6": "ENSG00000142507",
    "PSMB7": "ENSG00000136930",
    "PSMB8": "ENSG00000204264",
    "PSMB9": "ENSG00000240065",
    "PSMB10": "ENSG00000205220",
    "PSMB11": "ENSG00000222028",
    "ERAP1": "ENSG00000164307",
    "ERAP2": "ENSG00000164308",
    "CTSS": "ENSG00000163131",
    "CTSL": "ENSG00000135047",
    "CTSB": "ENSG00000164733",
    "CTSH": "ENSG00000103811",
    "LGMN": "ENSG00000100600",
    "ELANE": "ENSG00000197561",
    "CTSG": "ENSG00000100448",
    "LNPEP": "ENSG00000113441",
})

#: Named proteasome catalytic regimes mapped to immunoproteasome weight lambda in [0, 1].
PROTEASOME_REGIMES: Mapping[str, float] = MappingProxyType({
    "constitutive": 0.0,
    "mixed": 0.5,
    "immunoproteasome": 1.0,
})

APM_EXPRESSION_SOURCES: tuple[str, ...] = (
    "bulk_tumor",
    "deconvolved_tumor",
    "cell_type_specific",
    "cohort_proxy",
    "explicit_override",
    "unmeasured",
)

PEPSICKLE_CONSTITUTIVE_METHOD = "pepsickle-in-vitro-2-human-only-constitutive"
PEPSICKLE_IMMUNOPROTEASOME_METHOD = "pepsickle-in-vitro-2-human-only-immunoproteasome"
PEPSICKLE_PROTEASOME_BLEND_METHOD = "pepsickle_proteasome_blend"

_SPECIES_WITHOUT_ERAP2 = frozenset({
    "mus_musculus",
    "rattus_norvegicus",
})

_MRNA_ACTIVATION_CAVEAT = (
    "mRNA abundance provides conditioning and provenance metadata only; it does not "
    "establish protease translation, zymogen activation, active-site availability, "
    "allotype kinetics, or compartment pH."
)

_BULK_ADMIXTURE_PROTEASOME_CAVEAT = (
    "Bulk tumor RNA mixes malignant cells with infiltrating immune cells that "
    "strongly express PSMB8/PSMB9/PSMB10; naive bulk ratios can overestimate "
    "tumor-cell immunoproteasome activity. Supply deconvolved_tumor or "
    "cell_type_specific expression when available."
)

_BULK_ADMIXTURE_ENDOLYSOSOMAL_CAVEAT = (
    "Bulk tumor RNA mixes malignant cells with infiltrating myeloid/APC/lymphoid "
    "populations that strongly express CTSS, ELANE, and CTSG; supply "
    "deconvolved_tumor or cell_type_specific expression when profiling a specific "
    "antigen-presenting cell subset."
)

_ITCELL_VALID_MINUTES = (15, 60, 240)

#: Mapping from enzyme gene symbol to available mhctools cleavage models and metadata.
ENDOLYSOSOMAL_MODEL_SPECS: Mapping[str, Mapping[str, Any]] = MappingProxyType({
    "CTSS": MappingProxyType({
        "enzyme_name": "Cathepsin S",
        "compartment": "endosome",
        "quantitative_template": "itcell-cats-{minutes}",
        "motif_models": (),
        "reference_models": (),
        "unavailable_reason": None,
    }),
    "CTSB": MappingProxyType({
        "enzyme_name": "Cathepsin B",
        "compartment": "endosome",
        "quantitative_template": "itcell-catb-{minutes}",
        "motif_models": (),
        "reference_models": (),
        "unavailable_reason": None,
    }),
    "CTSH": MappingProxyType({
        "enzyme_name": "Cathepsin H",
        "compartment": "endosome",
        "quantitative_template": "itcell-cath-{minutes}",
        "motif_models": (),
        "reference_models": (),
        "unavailable_reason": None,
    }),
    "CTSL": MappingProxyType({
        "enzyme_name": "Cathepsin L",
        "compartment": "endosome",
        "quantitative_template": None,
        "motif_models": (),
        "reference_models": (),
        "unavailable_reason": (
            "No standalone Cathepsin L cleavage predictor is available in mhctools yet "
            "(tracked in openvax/mhctools#470 and openvax/mhctools#514)."
        ),
    }),
    "LGMN": MappingProxyType({
        "enzyme_name": "Legumain (AEP)",
        "compartment": "endosome",
        "quantitative_template": None,
        "motif_models": (),
        "reference_models": (),
        "unavailable_reason": (
            "No standalone legumain/AEP cleavage predictor is available in mhctools yet "
            "(tracked in openvax/mhctools#515)."
        ),
    }),
    "ELANE": MappingProxyType({
        "enzyme_name": "Neutrophil elastase",
        "compartment": "extracellular",
        "quantitative_template": "phagescout-elane-pwm-relaxed-aligned",
        "motif_models": ("elane-extended",),
        "reference_models": ("elane-observed",),
        "unavailable_reason": None,
    }),
    "CTSG": MappingProxyType({
        "enzyme_name": "Cathepsin G",
        "compartment": "extracellular",
        "quantitative_template": "phagescout-ctsg-pwm-relaxed-aligned",
        "motif_models": ("ctsg-extended",),
        "reference_models": ("ctsg-observed",),
        "unavailable_reason": None,
    }),
    "LNPEP": MappingProxyType({
        "enzyme_name": "IRAP (LNPEP)",
        "compartment": "endosome",
        "quantitative_template": None,
        "motif_models": (),
        "reference_models": ("lnpep-observed",),
        "unavailable_reason": None,
    }),
})

_MODEL_TO_ENDOLYSOSOMAL_GENE: Mapping[str, str] = MappingProxyType({
    "itcell-cats-15": "CTSS",
    "itcell-cats-60": "CTSS",
    "itcell-cats-240": "CTSS",
    "itcell-catb-15": "CTSB",
    "itcell-catb-60": "CTSB",
    "itcell-catb-240": "CTSB",
    "itcell-cath-15": "CTSH",
    "itcell-cath-60": "CTSH",
    "itcell-cath-240": "CTSH",
    "phagescout-elane-pwm-relaxed-aligned": "ELANE",
    "phagescout-elane-pwm-relaxed-unaligned": "ELANE",
    "phagescout-elane-pwm-deseq2": "ELANE",
    "phagescout-elane-peptide-relaxed-aligned": "ELANE",
    "phagescout-elane-peptide-relaxed-unaligned": "ELANE",
    "phagescout-elane-peptide-deseq2": "ELANE",
    "elane-extended": "ELANE",
    "elane-observed": "ELANE",
    "phagescout-ctsg-pwm-relaxed-aligned": "CTSG",
    "phagescout-ctsg-pwm-relaxed-unaligned": "CTSG",
    "phagescout-ctsg-pwm-deseq2": "CTSG",
    "phagescout-ctsg-peptide-relaxed-aligned": "CTSG",
    "phagescout-ctsg-peptide-relaxed-unaligned": "CTSG",
    "phagescout-ctsg-peptide-deseq2": "CTSG",
    "ctsg-extended": "CTSG",
    "ctsg-observed": "CTSG",
    "lnpep-observed": "LNPEP",
})


def _validate_nonnegative_threshold(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return num


def _validate_blend_weight(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(
            f"immunoproteasome_weight must be a finite float in [0, 1], got {value!r}"
        )
    num = float(value)
    if not math.isfinite(num) or not (0.0 <= num <= 1.0):
        raise ValueError(
            f"immunoproteasome_weight must be a finite float in [0, 1], got {value!r}"
        )
    return num


def _validate_expression_source(source: str | None, *, default: str) -> str:
    resolved = default if source is None else source
    if not isinstance(resolved, str) or resolved not in APM_EXPRESSION_SOURCES:
        raise ValueError(
            f"expression_source must be one of {APM_EXPRESSION_SOURCES}, got {resolved!r}"
        )
    return resolved


def _infer_default_expression_source(expression) -> str:
    if expression is None:
        return "unmeasured"
    if isinstance(expression, CohortProxyExpressionLookup):
        return "cohort_proxy"
    return "bulk_tumor"


def _normalize_species(species: str | None) -> str:
    if species is None:
        return "homo_sapiens"
    if not isinstance(species, str) or not species.strip():
        raise ValueError(f"species must be a nonempty string, got {species!r}")
    return normalize_species_name(species.strip())


def _extract_gene_tpm_map(
    expression,
    genes: tuple[str, ...],
    *,
    species: str,
) -> dict[str, float | None]:
    """Read linear TPM for *genes* from dict, BulkGeneExpressionLookup, CohortProxy, or GeneExpressionTable.

    Missing or NaN entries remain ``None``; measured ``0.0`` stays ``0.0``.
    Negative values raise ``ValueError``.
    """
    if expression is None:
        return {gene: None for gene in genes}

    if isinstance(expression, GeneExpressionTable):
        expression = BulkGeneExpressionLookup.from_table(expression)

    if isinstance(expression, (BulkGeneExpressionLookup, CohortProxyExpressionLookup)):
        out: dict[str, float | None] = {}
        for gene in genes:
            gid = APM_HUMAN_ENSEMBL_IDS.get(gene) if species == "homo_sapiens" else None
            entry = expression.lookup(gene_id=gid, gene_name=gene)
            out[gene] = None if entry is None else float(entry.tpm)
        return out

    if not isinstance(expression, Mapping):
        raise TypeError(
            "expression must be a mapping of gene -> TPM, BulkGeneExpressionLookup, "
            "CohortProxyExpressionLookup, GeneExpressionTable, or None; "
            f"got {type(expression).__name__}."
        )

    normalized_by_key: dict[str, float | None] = {}
    for raw_key, raw_val in expression.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            continue
        key = raw_key.strip().upper()
        if key.startswith("ENS"):
            key = normalize_ensembl_id(key, preserve_par_y=True).upper()
        if raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)):
            val: float | None = None
        elif isinstance(raw_val, bool) or not isinstance(raw_val, Real):
            raise ValueError(
                f"Expression value for {raw_key!r} must be a non-negative float or None, "
                f"got {raw_val!r}"
            )
        else:
            num = float(raw_val)
            if not math.isfinite(num) or num < 0.0:
                raise ValueError(
                    f"Expression value for {raw_key!r} must be a finite non-negative float, "
                    f"got {raw_val!r}"
                )
            val = num
        normalized_by_key[key] = val

    out = {}
    for gene in genes:
        val = normalized_by_key.get(gene.upper())
        if val is None and species == "homo_sapiens":
            gid = APM_HUMAN_ENSEMBL_IDS.get(gene)
            if gid is not None and gid in normalized_by_key:
                val = normalized_by_key[gid]
        out[gene] = val
    return out


@dataclass(frozen=True, slots=True)
class ProteasomeState:
    """Sample-level constitutive vs. immunoproteasome catalytic state.

    Parameters
    ----------
    immunoproteasome_weight : float or None
        Blend weight ``lambda`` in ``[0, 1]`` for immunoproteasome cleavage
        (``0.0`` = pure constitutive 20S, ``1.0`` = pure immunoproteasome).
        ``None`` when required catalytic subunits are unmeasured or sum to zero.
    regime : {"constitutive", "mixed", "immunoproteasome", "unmeasured", "zero_expression"}
        Discrete proteasome state classification.
    status : {"explicit", "complete", "partial", "zero_expression", "unmeasured"}
        Measurement completeness of the underlying catalytic subunit expression.
    expression_source : str
        Origin of expression data (``"bulk_tumor"``, ``"deconvolved_tumor"``,
        ``"cell_type_specific"``, ``"cohort_proxy"``, ``"explicit_override"``,
        or ``"unmeasured"``).
    species : str
        Normalized host species name (e.g. ``"homo_sapiens"``).
    constitutive_tpm : mapping of str to float or None
        Measured TPM for ``PSMB5``, ``PSMB6``, ``PSMB7`` (``None`` = unmeasured).
    immunoproteasome_tpm : mapping of str to float or None
        Measured TPM for ``PSMB8``, ``PSMB9``, ``PSMB10`` (``None`` = unmeasured).
    psmb11_tpm : float or None
        Measured TPM for thymoproteasome catalytic subunit ``PSMB11`` (beta5t),
        retained strictly as distinct metadata and never folded into ``lambda``.
    thymoproteasome_detected : bool or None
        Whether ``PSMB11`` exceeded the detection threshold (``None`` when
        ``PSMB11`` is unmeasured).
    caveats : tuple of str
        Explicit biological, bulk-admixture, or species caveats.
    """

    immunoproteasome_weight: float | None
    regime: str
    status: str
    expression_source: str
    species: str
    constitutive_tpm: Mapping[str, float | None]
    immunoproteasome_tpm: Mapping[str, float | None]
    psmb11_tpm: float | None
    thymoproteasome_detected: bool | None
    caveats: tuple[str, ...]

    @property
    def constitutive_weight(self) -> float | None:
        """Complement ``1 - immunoproteasome_weight``, or ``None`` when unmeasured."""
        if self.immunoproteasome_weight is None:
            return None
        return 1.0 - self.immunoproteasome_weight

    @property
    def measured_constitutive_genes(self) -> tuple[str, ...]:
        """Constitutive subunits with non-null measurements."""
        return tuple(g for g, v in self.constitutive_tpm.items() if v is not None)

    @property
    def measured_immunoproteasome_genes(self) -> tuple[str, ...]:
        """Immunoproteasome subunits with non-null measurements."""
        return tuple(g for g, v in self.immunoproteasome_tpm.items() if v is not None)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this proteasome state."""
        return {
            "immunoproteasome_weight": self.immunoproteasome_weight,
            "constitutive_weight": self.constitutive_weight,
            "regime": self.regime,
            "status": self.status,
            "expression_source": self.expression_source,
            "species": self.species,
            "constitutive_tpm": dict(self.constitutive_tpm),
            "immunoproteasome_tpm": dict(self.immunoproteasome_tpm),
            "psmb11_tpm": self.psmb11_tpm,
            "thymoproteasome_detected": self.thymoproteasome_detected,
            "caveats": list(self.caveats),
        }


def infer_proteasome_state(
    expression=None,
    *,
    immunoproteasome_weight: float | None = None,
    regime: str | None = None,
    expression_source: str | None = None,
    species: str = "human",
    min_thymoproteasome_tpm: float = 1.0,
) -> ProteasomeState:
    """Compute or validate a sample's constitutive vs. immunoproteasome state.

    Computes ``lambda = mean(PSMB8, PSMB9, PSMB10) / (mean(PSMB8..10) + mean(PSMB5..7))``
    over measured subunits when sample RNA expression is provided, or accepts an
    explicit ``immunoproteasome_weight`` (in ``[0, 1]``) or named ``regime``
    (``"constitutive"``, ``"mixed"``, ``"immunoproteasome"``).

    ``PSMB11`` (thymoproteasome beta5t) is always recorded separately and never
    folded into constitutive or immunoproteasome weights. Missing subunits stay
    ``None`` and never fabricate a blend weight.

    Parameters
    ----------
    expression : mapping, BulkGeneExpressionLookup, CohortProxyExpressionLookup, or GeneExpressionTable, optional
        Sample gene expression in linear TPM, keyed by gene symbol (e.g.
        ``"PSMB8"``) or GRCh38 Ensembl gene ID.
    immunoproteasome_weight : float, optional
        Explicit immunoproteasome weight ``lambda`` in ``[0, 1]``. Cannot be
        combined with *regime*.
    regime : {"constitutive", "mixed", "immunoproteasome"}, optional
        Named proteasome regime override (``0.0``, ``0.5``, or ``1.0``). Cannot
        be combined with *immunoproteasome_weight*.
    expression_source : {"bulk_tumor", "deconvolved_tumor", "cell_type_specific", "cohort_proxy", "explicit_override", "unmeasured"}, optional
        Provenance of the expression input. Defaults to ``"bulk_tumor"`` when
        inferred from bulk expression, ``"cohort_proxy"`` for OncoRef cohorts,
        ``"explicit_override"`` for direct weight/regime overrides, or
        ``"unmeasured"`` when omitted.
    species : str, default "human"
        Host species name normalized via ``pyensembl``.
    min_thymoproteasome_tpm : float, default 1.0
        Expression threshold above which ``PSMB11`` is flagged as detected.

    Returns
    -------
    ProteasomeState
        Immutable proteasome state with weights, measured TPMs, ``PSMB11``
        metadata, and provenance caveats.
    """
    if immunoproteasome_weight is not None and regime is not None:
        raise ValueError("Pass either immunoproteasome_weight or regime, not both.")
    min_thymo = _validate_nonnegative_threshold(
        "min_thymoproteasome_tpm", min_thymoproteasome_tpm
    )
    norm_species = _normalize_species(species)

    all_genes = (*CONSTITUTIVE_PROTEASOME_GENES, *IMMUNOPROTEASOME_GENES, THYMOPROTEASOME_GENE)
    gene_tpms = _extract_gene_tpm_map(expression, all_genes, species=norm_species)
    const_tpm = MappingProxyType({g: gene_tpms[g] for g in CONSTITUTIVE_PROTEASOME_GENES})
    immuno_tpm = MappingProxyType({g: gene_tpms[g] for g in IMMUNOPROTEASOME_GENES})
    psmb11_tpm = gene_tpms[THYMOPROTEASOME_GENE]
    thymo_detected: bool | None = None if psmb11_tpm is None else (psmb11_tpm >= min_thymo)

    caveats: list[str] = []
    if norm_species != "homo_sapiens":
        caveats.append(
            f"Pepsickle in-vitro-2 human_only=True proteasome models are human-specific; "
            f"host species is {norm_species!r}."
        )
    if thymo_detected:
        caveats.append(
            f"PSMB11 (thymoproteasome beta5t) is expressed ({psmb11_tpm:.2f} TPM >= "
            f"{min_thymo:.2f} TPM); retained separately because no standalone beta5t "
            "cleavage predictor exists."
        )

    if immunoproteasome_weight is not None or regime is not None:
        if regime is not None:
            if not isinstance(regime, str) or regime.strip().lower() not in PROTEASOME_REGIMES:
                raise ValueError(
                    f"Unknown proteasome regime {regime!r}; choose from {sorted(PROTEASOME_REGIMES)}."
                )
            resolved_regime = regime.strip().lower()
            lam = PROTEASOME_REGIMES[resolved_regime]
        else:
            assert immunoproteasome_weight is not None
            lam = _validate_blend_weight(immunoproteasome_weight)
            resolved_regime = _classify_proteasome_regime(lam)
        resolved_source = _validate_expression_source(
            expression_source, default="explicit_override"
        )
        return ProteasomeState(
            immunoproteasome_weight=lam,
            regime=resolved_regime,
            status="explicit",
            expression_source=resolved_source,
            species=norm_species,
            constitutive_tpm=const_tpm,
            immunoproteasome_tpm=immuno_tpm,
            psmb11_tpm=psmb11_tpm,
            thymoproteasome_detected=thymo_detected,
            caveats=tuple(caveats),
        )

    resolved_source = _validate_expression_source(
        expression_source, default=_infer_default_expression_source(expression)
    )
    if resolved_source in ("bulk_tumor", "cohort_proxy"):
        caveats.append(_BULK_ADMIXTURE_PROTEASOME_CAVEAT)
    if expression is not None:
        caveats.append(_MRNA_ACTIVATION_CAVEAT)

    measured_const = [v for v in const_tpm.values() if v is not None]
    measured_immuno = [v for v in immuno_tpm.values() if v is not None]
    if not measured_const or not measured_immuno:
        if expression is not None:
            caveats.append(
                "At least one constitutive (PSMB5/PSMB6/PSMB7) and one immunoproteasome "
                "(PSMB8/PSMB9/PSMB10) subunit must be measured to compute lambda; "
                "leaving immunoproteasome_weight=None rather than fabricating a blend."
            )
        return ProteasomeState(
            immunoproteasome_weight=None,
            regime="unmeasured",
            status="unmeasured",
            expression_source=resolved_source,
            species=norm_species,
            constitutive_tpm=const_tpm,
            immunoproteasome_tpm=immuno_tpm,
            psmb11_tpm=psmb11_tpm,
            thymoproteasome_detected=thymo_detected,
            caveats=tuple(caveats),
        )

    mean_const = sum(measured_const) / len(measured_const)
    mean_immuno = sum(measured_immuno) / len(measured_immuno)
    denom = mean_const + mean_immuno
    if denom <= 0.0:
        caveats.append(
            "Measured constitutive and immunoproteasome catalytic subunits are all 0.0 TPM; "
            "leaving immunoproteasome_weight=None rather than fabricating a blend."
        )
        return ProteasomeState(
            immunoproteasome_weight=None,
            regime="zero_expression",
            status="zero_expression",
            expression_source=resolved_source,
            species=norm_species,
            constitutive_tpm=const_tpm,
            immunoproteasome_tpm=immuno_tpm,
            psmb11_tpm=psmb11_tpm,
            thymoproteasome_detected=thymo_detected,
            caveats=tuple(caveats),
        )

    lam = mean_immuno / denom
    complete = (
        len(measured_const) == len(CONSTITUTIVE_PROTEASOME_GENES)
        and len(measured_immuno) == len(IMMUNOPROTEASOME_GENES)
    )
    if not complete:
        missing = sorted(
            g
            for g in (*CONSTITUTIVE_PROTEASOME_GENES, *IMMUNOPROTEASOME_GENES)
            if gene_tpms[g] is None
        )
        caveats.append(
            f"Computed lambda from partial catalytic subunit measurements (missing: {', '.join(missing)})."
        )
    return ProteasomeState(
        immunoproteasome_weight=lam,
        regime=_classify_proteasome_regime(lam),
        status="complete" if complete else "partial",
        expression_source=resolved_source,
        species=norm_species,
        constitutive_tpm=const_tpm,
        immunoproteasome_tpm=immuno_tpm,
        psmb11_tpm=psmb11_tpm,
        thymoproteasome_detected=thymo_detected,
        caveats=tuple(caveats),
    )


def _classify_proteasome_regime(lam: float) -> str:
    if lam >= 0.65:
        return "immunoproteasome"
    if lam <= 0.35:
        return "constitutive"
    return "mixed"


def coerce_proteasome_state(
    value: ProteasomeState | float | str | None,
    *,
    species: str = "human",
) -> ProteasomeState | None:
    """Normalize a ``ProteasomeState``, numeric weight, or regime name."""
    if value is None:
        return None
    if isinstance(value, ProteasomeState):
        return value
    if isinstance(value, str):
        return infer_proteasome_state(regime=value, species=species)
    if isinstance(value, Real) and not isinstance(value, bool):
        return infer_proteasome_state(
            immunoproteasome_weight=float(value), species=species
        )
    raise TypeError(
        "proteasome_state must be a ProteasomeState, float in [0, 1], "
        f"regime name ({', '.join(sorted(PROTEASOME_REGIMES))}), or None; "
        f"got {type(value).__name__}."
    )


def proteasome_blend_expression(
    proteasome_state: ProteasomeState | float | str,
    *,
    constitutive_method: str = PEPSICKLE_CONSTITUTIVE_METHOD,
    immunoproteasome_method: str = PEPSICKLE_IMMUNOPROTEASOME_METHOD,
):
    """Build a composable Topiary DSL expression blending constitutive and immunoproteasome cleavage.

    Computes ``(1 - lambda) * constitutive + lambda * immunoproteasome`` over
    two separately stored ``Kind.proteasome_cleavage`` predictions without
    hiding either raw component score.

    Parameters
    ----------
    proteasome_state : ProteasomeState, float, or str
        Resolved :class:`ProteasomeState`, explicit ``lambda`` in ``[0, 1]``,
        or named regime (``"constitutive"``, ``"mixed"``, ``"immunoproteasome"``).
        Raises ``ValueError`` when ``immunoproteasome_weight`` is ``None``
        (unmeasured).
    constitutive_method : str, default "pepsickle-in-vitro-2-human-only-constitutive"
        Method name for constitutive 20S ``ProteasomeCleavage`` rows.
    immunoproteasome_method : str, default "pepsickle-in-vitro-2-human-only-immunoproteasome"
        Method name for immunoproteasome ``ProteasomeCleavage`` rows.

    Returns
    -------
    topiary.ranking.DSLNode
        Serializable DSL expression returning blended cleavage scores.
    """
    from .ranking.nodes import ProteasomeCleavage, peptide_view

    state = coerce_proteasome_state(proteasome_state)
    if state is None or state.immunoproteasome_weight is None:
        raise ValueError(
            "proteasome_blend_expression requires a finite immunoproteasome_weight in [0, 1] "
            "(got an unmeasured ProteasomeState)."
        )
    for label, method in (
        ("constitutive_method", constitutive_method),
        ("immunoproteasome_method", immunoproteasome_method),
    ):
        if not isinstance(method, str) or not method.strip():
            raise ValueError(f"{label} must be a nonempty string, got {method!r}")
    lam = float(state.immunoproteasome_weight)
    c_node = peptide_view(ProteasomeCleavage[constitutive_method.strip()].score)
    i_node = peptide_view(ProteasomeCleavage[immunoproteasome_method.strip()].score)
    return (1.0 - lam) * c_node + lam * i_node


@dataclass(frozen=True, slots=True)
class ERTrimmingState:
    """Sample ER aminopeptidase trimming context (ERAP1 / ERAP2).

    Keeps ``ERAMER`` (canonical human ERAP1 PWM quantitative model, not
    allotype-specific) and ``erap2-basic`` (binary basic N-terminal motif rule)
    semantically distinct in recommendations and metadata.
    """

    species: str
    expression_source: str
    erap1_tpm: float | None
    erap2_tpm: float | None
    erap2_absent_in_species: bool
    erap2_null: bool | None
    erap2_null_source: str
    erap1_active: bool | None
    erap2_active: bool | None
    recommended_models: tuple[str, ...]
    model_semantics: Mapping[str, str]
    caveats: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this ER trimming state."""
        return {
            "species": self.species,
            "expression_source": self.expression_source,
            "erap1_tpm": self.erap1_tpm,
            "erap2_tpm": self.erap2_tpm,
            "erap2_absent_in_species": self.erap2_absent_in_species,
            "erap2_null": self.erap2_null,
            "erap2_null_source": self.erap2_null_source,
            "erap1_active": self.erap1_active,
            "erap2_active": self.erap2_active,
            "recommended_models": list(self.recommended_models),
            "model_semantics": dict(self.model_semantics),
            "caveats": list(self.caveats),
        }


def infer_er_trimming_state(
    expression=None,
    *,
    erap2_null: bool | None = None,
    min_expressed_tpm: float = 1.0,
    erap2_null_max_tpm: float = 0.25,
    expression_source: str | None = None,
    species: str = "human",
) -> ERTrimmingState:
    """Assess ERAP1 / ERAP2 trimming context from sample RNA expression and genotype.

    Parameters
    ----------
    expression : mapping, BulkGeneExpressionLookup, CohortProxyExpressionLookup, or GeneExpressionTable, optional
        Sample gene expression in linear TPM.
    erap2_null : bool, optional
        Explicit germline/sample ``ERAP2``-null status (homozygous loss-of-function
        occurs in ~25% of humans). Takes precedence over RNA abundance.
    min_expressed_tpm : float, default 1.0
        Minimum TPM to consider ``ERAP1`` or ``ERAP2`` expressed.
    erap2_null_max_tpm : float, default 0.25
        TPM ceiling at or below which measured human ``ERAP2`` expression is
        flagged as expression-consistent with an ``ERAP2``-null state.
    expression_source : str, optional
        Expression provenance label (defaults to ``"bulk_tumor"`` /
        ``"cohort_proxy"`` / ``"unmeasured"``).
    species : str, default "human"
        Host species name. Rodents (such as ``"mouse"`` / ``mus_musculus``) lack
        an ``ERAP2`` ortholog and have distinct ERAAP trimming specificity.

    Returns
    -------
    ERTrimmingState
        Immutable ER trimming state keeping ``ERAMER`` (quantitative human ERAP1
        PWM) and ``erap2-basic`` (binary motif rule) semantically separate.
    """
    if erap2_null is not None and not isinstance(erap2_null, bool):
        raise TypeError(f"erap2_null must be a bool or None, got {erap2_null!r}")
    min_tpm = _validate_nonnegative_threshold("min_expressed_tpm", min_expressed_tpm)
    null_max = _validate_nonnegative_threshold("erap2_null_max_tpm", erap2_null_max_tpm)
    norm_species = _normalize_species(species)
    resolved_source = _validate_expression_source(
        expression_source, default=_infer_default_expression_source(expression)
    )

    tpms = _extract_gene_tpm_map(expression, ER_TRIMMING_GENES, species=norm_species)
    erap1_tpm = tpms["ERAP1"]
    erap2_absent = norm_species in _SPECIES_WITHOUT_ERAP2
    erap2_tpm = None if erap2_absent else tpms["ERAP2"]

    caveats: list[str] = [_MRNA_ACTIVATION_CAVEAT]
    if norm_species != "homo_sapiens":
        caveats.append(
            f"ERAMER models canonical human ERAP1 trimming and erap2-basic models human ERAP2; "
            f"host species is {norm_species!r}."
        )
    if erap2_absent:
        caveats.append(
            f"Species {norm_species!r} lacks an ERAP2 ortholog (mice rely solely on ERAAP/Erap1)."
        )

    erap1_active: bool | None = None if erap1_tpm is None else (erap1_tpm >= min_tpm)

    if erap2_absent:
        resolved_erap2_null: bool | None = True
        erap2_null_source = "species_biology"
        erap2_active: bool | None = False
    elif erap2_null is True:
        resolved_erap2_null = True
        erap2_null_source = "explicit_genotype"
        erap2_active = False
    elif erap2_null is False:
        resolved_erap2_null = False
        erap2_null_source = "explicit_genotype"
        erap2_active = True if erap2_tpm is None else (erap2_tpm >= min_tpm)
    elif erap2_tpm is None:
        resolved_erap2_null = None
        erap2_null_source = "unmeasured"
        erap2_active = None
    elif erap2_tpm <= null_max:
        resolved_erap2_null = True
        erap2_null_source = "measured_expression"
        erap2_active = False
    else:
        resolved_erap2_null = False
        erap2_null_source = "measured_expression"
        erap2_active = erap2_tpm >= min_tpm

    recommended: list[str] = []
    semantics: dict[str, str] = {}
    if norm_species == "homo_sapiens":
        if erap1_active is not False:
            recommended.append("eramer")
            semantics["eramer"] = (
                "quantitative_model (canonical human ERAP1 PWM; single reference specificity, "
                "not allotype-specific)"
            )
            caveats.append(
                "ERAMER uses a single canonical human ERAP1 PWM and does not capture "
                "allotype-specific ERAP1 catalytic variation."
            )
        if erap2_active is True:
            recommended.append("erap2-basic")
            semantics["erap2-basic"] = (
                "motif_rule (binary human ERAP2 N-terminal basic-residue preference; "
                "distinct from ERAMER quantitative scores)"
            )

    return ERTrimmingState(
        species=norm_species,
        expression_source=resolved_source,
        erap1_tpm=erap1_tpm,
        erap2_tpm=erap2_tpm,
        erap2_absent_in_species=erap2_absent,
        erap2_null=resolved_erap2_null,
        erap2_null_source=erap2_null_source,
        erap1_active=erap1_active,
        erap2_active=erap2_active,
        recommended_models=tuple(recommended),
        model_semantics=MappingProxyType(semantics),
        caveats=tuple(caveats),
    )


@dataclass(frozen=True, slots=True)
class EndolysosomalPanelPlan:
    """Expression-conditioned selection and provenance for endolysosomal/APC proteases."""

    species: str
    expression_source: str
    min_expressed_tpm: float
    gene_tpm: Mapping[str, float | None]
    gene_status: Mapping[str, str]
    selected_models: tuple[str, ...]
    omitted_models: Mapping[str, str]
    unmodeled_expressed_genes: Mapping[str, str]
    evidence_types: Mapping[str, str]
    caveats: tuple[str, ...]

    def build_cleavage_models(self) -> list[Any]:
        """Instantiate every selected cleavage model via ``mhctools.get_cleavage_model``."""
        from mhctools import get_cleavage_model

        return [get_cleavage_model(name) for name in self.selected_models]

    def annotate_cleavage_table(self, sites: pd.DataFrame) -> pd.DataFrame:
        """Attach sample protease RNA expression provenance to a ``from_cleavage_results`` table.

        Leaves cleavage scores, bond coordinates, and missing values untouched.

        Parameters
        ----------
        sites : pandas.DataFrame
            Site table returned by :func:`topiary.from_cleavage_results`.

        Returns
        -------
        pandas.DataFrame
            Copy of *sites* with ``apm_gene``, ``apm_gene_tpm``,
            ``apm_gene_status``, and ``apm_expression_source`` columns.
        """
        if not isinstance(sites, pd.DataFrame) or "prediction_method_name" not in sites.columns:
            raise ValueError(
                "Expected a cleavage site table containing 'prediction_method_name' "
                "(from from_cleavage_results)."
            )
        out = sites.copy()
        genes = out["prediction_method_name"].map(
            lambda m: _MODEL_TO_ENDOLYSOSOMAL_GENE.get(str(m).strip().lower())
            if isinstance(m, str)
            else None
        )
        out["apm_gene"] = genes
        out["apm_gene_tpm"] = genes.map(
            lambda g: self.gene_tpm.get(g) if g is not None else None
        )
        out["apm_gene_status"] = genes.map(
            lambda g: self.gene_status.get(g) if g is not None else None
        )
        out["apm_expression_source"] = self.expression_source
        return out

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this enzyme panel plan."""
        return {
            "species": self.species,
            "expression_source": self.expression_source,
            "min_expressed_tpm": self.min_expressed_tpm,
            "gene_tpm": dict(self.gene_tpm),
            "gene_status": dict(self.gene_status),
            "selected_models": list(self.selected_models),
            "omitted_models": dict(self.omitted_models),
            "unmodeled_expressed_genes": dict(self.unmodeled_expressed_genes),
            "evidence_types": dict(self.evidence_types),
            "caveats": list(self.caveats),
        }


def select_endolysosomal_panel(
    expression=None,
    *,
    min_expressed_tpm: float = 1.0,
    include_unmeasured: bool = False,
    include_motif_and_reference: bool = True,
    itcell_minutes: int = 240,
    expression_source: str | None = None,
    species: str = "human",
) -> EndolysosomalPanelPlan:
    """Filter and annotate endolysosomal / APC enzyme models using sample RNA expression.

    Evaluates ``CTSS``, ``CTSL``, ``CTSB``, ``CTSH``, ``LGMN``, ``ELANE``,
    ``CTSG``, and ``LNPEP`` against *min_expressed_tpm*, preserving missing vs.
    measured zero distinctions and surfacing expressed genes that do not yet
    have standalone ``mhctools`` models (``CTSL`` and ``LGMN``).

    Parameters
    ----------
    expression : mapping, BulkGeneExpressionLookup, CohortProxyExpressionLookup, or GeneExpressionTable, optional
        Sample or cell-type gene expression in linear TPM.
    min_expressed_tpm : float, default 1.0
        Minimum TPM required to include a protease's models in the panel.
    include_unmeasured : bool, default False
        When ``True``, retain models whose enzyme gene was absent/unmeasured
        from *expression* (still omitting genes measured below threshold or at
        ``0.0`` TPM). Defaults to ``False`` (explicit inclusion only).
    include_motif_and_reference : bool, default True
        When ``True``, also include ``motif_rule`` (``elane-extended``,
        ``ctsg-extended``) and ``substrate_reference`` (``lnpep-observed``,
        ``elane-observed``, ``ctsg-observed``) models alongside quantitative
        models (``ITCellCleavage``, ``PhageScout``), recording each model's
        ``evidence_type`` explicitly.
    itcell_minutes : {15, 60, 240}, default 240
        Digestion timepoint for ``ITCellCleavage`` models (Cathepsin S, B, H).
    expression_source : str, optional
        Origin of expression data (defaults to ``"bulk_tumor"`` /
        ``"cohort_proxy"`` / ``"unmeasured"``).
    species : str, default "human"
        Host species name. Endolysosomal ``ITCellCleavage``, ``PhageScout``,
        and human ``mhctools`` motif/reference panels are curated for human
        proteases; non-human hosts record a species caveat and omit human-only
        models unless explicitly inspected.

    Returns
    -------
    EndolysosomalPanelPlan
        Selected models, omission reasons, unmodeled expressed genes, evidence
        types, and biological caveats.
    """
    if not isinstance(include_unmeasured, bool):
        raise TypeError(f"include_unmeasured must be a bool, got {include_unmeasured!r}")
    if not isinstance(include_motif_and_reference, bool):
        raise TypeError(
            f"include_motif_and_reference must be a bool, got {include_motif_and_reference!r}"
        )
    if isinstance(itcell_minutes, bool) or itcell_minutes not in _ITCELL_VALID_MINUTES:
        raise ValueError(
            f"itcell_minutes must be one of {_ITCELL_VALID_MINUTES}, got {itcell_minutes!r}"
        )
    min_tpm = _validate_nonnegative_threshold("min_expressed_tpm", min_expressed_tpm)
    norm_species = _normalize_species(species)
    resolved_source = _validate_expression_source(
        expression_source, default=_infer_default_expression_source(expression)
    )

    tpms = _extract_gene_tpm_map(expression, ENDOLYSOSOMAL_ENZYME_GENES, species=norm_species)
    gene_status: dict[str, str] = {}
    for gene, tpm in tpms.items():
        if tpm is None:
            gene_status[gene] = "unmeasured"
        elif tpm == 0.0:
            gene_status[gene] = "measured_zero"
        elif tpm < min_tpm:
            gene_status[gene] = "below_threshold"
        else:
            gene_status[gene] = "expressed"

    selected: list[str] = []
    omitted: dict[str, str] = {}
    unmodeled: dict[str, str] = {}
    evidence_types: dict[str, str] = {}

    is_human = norm_species == "homo_sapiens"
    for gene in ENDOLYSOSOMAL_ENZYME_GENES:
        spec = ENDOLYSOSOMAL_MODEL_SPECS[gene]
        status = gene_status[gene]
        if spec["unavailable_reason"] is not None:
            if status == "expressed":
                unmodeled[gene] = spec["unavailable_reason"]
            continue

        candidate_models: list[tuple[str, str]] = []
        if spec["quantitative_template"] is not None:
            model_name = spec["quantitative_template"].format(minutes=itcell_minutes)
            candidate_models.append((model_name, "quantitative_model"))
        if include_motif_and_reference:
            for model_name in spec["motif_models"]:
                candidate_models.append((model_name, "motif_rule"))
            for model_name in spec["reference_models"]:
                candidate_models.append((model_name, "substrate_reference"))

        for model_name, ev_type in candidate_models:
            evidence_types[model_name] = ev_type
            if not is_human:
                omitted[model_name] = f"non_human_host ({norm_species})"
            elif status == "expressed" or (status == "unmeasured" and include_unmeasured):
                selected.append(model_name)
            else:
                omitted[model_name] = status

    caveats: list[str] = [_MRNA_ACTIVATION_CAVEAT]
    if resolved_source in ("bulk_tumor", "cohort_proxy"):
        caveats.append(_BULK_ADMIXTURE_ENDOLYSOSOMAL_CAVEAT)
    if not is_human:
        caveats.append(
            f"Endolysosomal ITCellCleavage, PhageScout, and LNPEP models in mhctools are "
            f"curated for human proteases; omitted for host species {norm_species!r}."
        )
    if unmodeled:
        caveats.append(
            f"Expressed endolysosomal gene(s) without standalone mhctools predictors: "
            f"{', '.join(sorted(unmodeled))}."
        )

    return EndolysosomalPanelPlan(
        species=norm_species,
        expression_source=resolved_source,
        min_expressed_tpm=min_tpm,
        gene_tpm=MappingProxyType(tpms),
        gene_status=MappingProxyType(gene_status),
        selected_models=tuple(selected),
        omitted_models=MappingProxyType(omitted),
        unmodeled_expressed_genes=MappingProxyType(unmodeled),
        evidence_types=MappingProxyType(evidence_types),
        caveats=tuple(caveats),
    )


@dataclass(frozen=True, slots=True)
class SampleAPMProfile:
    """Combined sample antigen-processing machinery (APM) conditioning state."""

    proteasome: ProteasomeState
    er_trimming: ERTrimmingState
    endolysosomal: EndolysosomalPanelPlan

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary across proteasome, ER, and endolysosomal stages."""
        return {
            "proteasome": self.proteasome.to_dict(),
            "er_trimming": self.er_trimming.to_dict(),
            "endolysosomal": self.endolysosomal.to_dict(),
        }


def build_sample_apm_profile(
    expression=None,
    *,
    immunoproteasome_weight: float | None = None,
    proteasome_regime: str | None = None,
    erap2_null: bool | None = None,
    min_expressed_tpm: float = 1.0,
    include_unmeasured_endolysosomal: bool = False,
    include_motif_and_reference: bool = True,
    itcell_minutes: int = 240,
    expression_source: str | None = None,
    species: str = "human",
) -> SampleAPMProfile:
    """Build a unified :class:`SampleAPMProfile` across proteasome, ERAP, and endolysosomal enzymes.

    Parameters
    ----------
    expression : mapping, BulkGeneExpressionLookup, CohortProxyExpressionLookup, or GeneExpressionTable, optional
        Sample or cell-type gene expression in linear TPM.
    immunoproteasome_weight : float, optional
        Optional explicit proteasome blend weight ``lambda`` in ``[0, 1]``.
    proteasome_regime : {"constitutive", "mixed", "immunoproteasome"}, optional
        Optional explicit named proteasome regime.
    erap2_null : bool, optional
        Optional explicit ``ERAP2``-null status.
    min_expressed_tpm : float, default 1.0
        Minimum TPM threshold for enzyme expression calls.
    include_unmeasured_endolysosomal : bool, default False
        Whether to keep endolysosomal models whose gene is unmeasured.
    include_motif_and_reference : bool, default True
        Whether to include motif/reference models alongside quantitative models.
    itcell_minutes : {15, 60, 240}, default 240
        Digestion timepoint for ``ITCellCleavage`` models.
    expression_source : str, optional
        Provenance label (``"bulk_tumor"``, ``"deconvolved_tumor"``,
        ``"cell_type_specific"``, etc.).
    species : str, default "human"
        Host species name.

    Returns
    -------
    SampleAPMProfile
        Combined proteasome, ER trimming, and endolysosomal conditioning profile.
    """
    return SampleAPMProfile(
        proteasome=infer_proteasome_state(
            expression,
            immunoproteasome_weight=immunoproteasome_weight,
            regime=proteasome_regime,
            expression_source=expression_source,
            species=species,
            min_thymoproteasome_tpm=min_expressed_tpm,
        ),
        er_trimming=infer_er_trimming_state(
            expression,
            erap2_null=erap2_null,
            min_expressed_tpm=min_expressed_tpm,
            expression_source=expression_source,
            species=species,
        ),
        endolysosomal=select_endolysosomal_panel(
            expression,
            min_expressed_tpm=min_expressed_tpm,
            include_unmeasured=include_unmeasured_endolysosomal,
            include_motif_and_reference=include_motif_and_reference,
            itcell_minutes=itcell_minutes,
            expression_source=expression_source,
            species=species,
        ),
    )
