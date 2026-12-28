"""Sample RNA-conditioned antigen-processing blends and enzyme panels (#829, #841).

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
   sample ``ERAP1``/``ERAP2`` expression, optional ``ERAP2``-null status,
   optional ``ERAP1`` coding allotype annotations (such as ``K528R`` or
   ``Q730E``), and species biology (mice lack ``Erap2``).
3. **Endolysosomal and inflammatory protease panel conditioning**: select,
   omit, and annotate ``mhctools>=4.48.1`` protease models across ``CTSS``,
   ``CTSL``, ``CTSB``, ``CTSH``, ``LGMN``, ``ELANE``, ``PRTN3``, ``CTSG``, and
   ``LNPEP`` — including quantitative EMBL-EBI MEROPS P4-P4' PWMs
   (``merops-ctsl-pwm``, ``merops-lgmn-pwm``), activation-gated motif rules
   (``ctsl-p2-aromatic``, ``lgmn-ph6-asn``, ``lgmn-ph4-asn-asp``,
   ``elane-extended``, ``prtn3-extended``, ``ctsg-extended``), LGMN endosomal
   (pH ~6.0) vs. lysosomal (pH ~4.0) scoping, exact-substrate reference
   catalogs, endogenous cystatin (``CST3``, ``CSTB``, ``CSTA``, ``CST7``) and
   serpin (``SERPINB1``, ``SERPINB6``, ``SERPINB9``, ``SERPINA1``) inhibitor
   co-expression tracking, and bone-marrow-packaged neutrophil granule caveats.
4. **Cytosolic peptidase panel conditioning**: select, omit, and annotate the
   12 curated human cytosolic peptidases from ``mhctools>=4.46.0`` (``TPP2``,
   ``NPEPPS``, ``THOP1``, ``NLN``, ``NRDC``, ``IDE``, ``LAP3``, ``BLMH``,
   ``DPP8``, ``DPP9``, ``PREP``, ``XPNPEP1``), preserving motif-rule vs.
   exact-substrate reference semantics and compartment caveats.

Guardrails enforced throughout:

- Missing/unmeasured genes stay ``None`` and are never coerced to ``0.0`` or
  used to fabricate blend weights.
- Bulk tumor RNA admixture is flagged explicitly unless the caller states
  ``expression_source="deconvolved_tumor"`` or ``"cell_type_specific"``.
- Every conditioned enzyme carries an explicit RNA-to-activity reliability tier
  (:data:`APM_RNA_ACTIVITY_RELIABILITY`) so callers never mistake mRNA TPM for
  catalytic rate, zymogen activation, active-site occupancy, or compartment pH.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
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
NEUTROPHIL_GRANULE_PROTEASE_GENES: tuple[str, ...] = ("ELANE", "PRTN3", "CTSG")
ENDOLYSOSOMAL_ENZYME_GENES: tuple[str, ...] = (
    "CTSS",
    "CTSL",
    "CTSB",
    "CTSH",
    "LGMN",
    "ELANE",
    "PRTN3",
    "CTSG",
    "LNPEP",
)
CYTOSOLIC_PEPTIDASE_GENES: tuple[str, ...] = (
    "TPP2",
    "NPEPPS",
    "THOP1",
    "NLN",
    "NRDC",
    "IDE",
    "LAP3",
    "BLMH",
    "DPP8",
    "DPP9",
    "PREP",
    "XPNPEP1",
)
CYSTATIN_INHIBITOR_GENES: tuple[str, ...] = ("CST3", "CSTB", "CSTA", "CST7")
SERPIN_INHIBITOR_GENES: tuple[str, ...] = (
    "SERPINB1",
    "SERPINB6",
    "SERPINB9",
    "SERPINA1",
)
APM_INHIBITOR_GENES: tuple[str, ...] = (
    *CYSTATIN_INHIBITOR_GENES,
    *SERPIN_INHIBITOR_GENES,
)
LGMN_PH_SCOPES: tuple[str, ...] = ("both", "endosomal_ph6", "lysosomal_ph4")

#: Enzyme-class RNA-to-catalytic-activity reliability tiers (#841).
RNA_ACTIVITY_RELIABILITY_TIERS: tuple[str, ...] = (
    "transcriptional_switch",
    "expression_plus_genotype",
    "weak_moderate_constitutive",
    "zymogen_inhibitor_gated",
    "granule_or_systemic_zymogen",
)

#: Mapping from canonical APM enzyme gene symbol to its RNA-to-activity reliability tier (#841).
APM_RNA_ACTIVITY_RELIABILITY: Mapping[str, str] = MappingProxyType({
    "PSMB5": "transcriptional_switch",
    "PSMB6": "transcriptional_switch",
    "PSMB7": "transcriptional_switch",
    "PSMB8": "transcriptional_switch",
    "PSMB9": "transcriptional_switch",
    "PSMB10": "transcriptional_switch",
    "PSMB11": "transcriptional_switch",
    "ERAP1": "expression_plus_genotype",
    "ERAP2": "expression_plus_genotype",
    "TPP2": "weak_moderate_constitutive",
    "NPEPPS": "weak_moderate_constitutive",
    "THOP1": "weak_moderate_constitutive",
    "NLN": "weak_moderate_constitutive",
    "NRDC": "weak_moderate_constitutive",
    "IDE": "weak_moderate_constitutive",
    "LAP3": "weak_moderate_constitutive",
    "BLMH": "weak_moderate_constitutive",
    "DPP8": "weak_moderate_constitutive",
    "DPP9": "weak_moderate_constitutive",
    "PREP": "weak_moderate_constitutive",
    "XPNPEP1": "weak_moderate_constitutive",
    "LNPEP": "weak_moderate_constitutive",
    "CTSS": "zymogen_inhibitor_gated",
    "CTSL": "zymogen_inhibitor_gated",
    "CTSB": "zymogen_inhibitor_gated",
    "CTSH": "zymogen_inhibitor_gated",
    "LGMN": "zymogen_inhibitor_gated",
    "ELANE": "granule_or_systemic_zymogen",
    "PRTN3": "granule_or_systemic_zymogen",
    "CTSG": "granule_or_systemic_zymogen",
})

#: Verified primary-assembly GRCh38 Ensembl gene IDs for canonical human APM and inhibitor genes.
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
    "PRTN3": "ENSG00000196415",
    "CTSG": "ENSG00000100448",
    "LNPEP": "ENSG00000113441",
    "TPP2": "ENSG00000134900",
    "NPEPPS": "ENSG00000141279",
    "THOP1": "ENSG00000172009",
    "NLN": "ENSG00000123213",
    "NRDC": "ENSG00000078618",
    "IDE": "ENSG00000119912",
    "LAP3": "ENSG00000002549",
    "BLMH": "ENSG00000108578",
    "DPP8": "ENSG00000074603",
    "DPP9": "ENSG00000142002",
    "PREP": "ENSG00000085377",
    "XPNPEP1": "ENSG00000108039",
    "CST3": "ENSG00000101439",
    "CSTB": "ENSG00000160213",
    "CSTA": "ENSG00000121552",
    "CST7": "ENSG00000077984",
    "SERPINB1": "ENSG00000021355",
    "SERPINB6": "ENSG00000124570",
    "SERPINB9": "ENSG00000170542",
    "SERPINA1": "ENSG00000197249",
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
    "populations that strongly express CTSS, ELANE, PRTN3, and CTSG; supply "
    "deconvolved_tumor or cell_type_specific expression when profiling a specific "
    "antigen-presenting cell subset."
)

_BULK_ADMIXTURE_CYTOSOLIC_CAVEAT = (
    "Bulk tumor RNA mixes malignant cells with infiltrating immune and stromal "
    "populations whose cytosolic peptidase levels (such as IFN-gamma-inducible "
    "LAP3 or immune-enriched DPP8/DPP9) can differ from tumor cells; supply "
    "deconvolved_tumor or cell_type_specific expression when profiling a specific "
    "cell population."
)

_EMPTY_STR_MAPPING: Mapping[str, str] = MappingProxyType({})
_EMPTY_TPM_MAPPING: Mapping[str, float | None] = MappingProxyType({})
_ENDOLYSOSOMAL_RELIABILITY_MAP: Mapping[str, str] = MappingProxyType({
    gene: APM_RNA_ACTIVITY_RELIABILITY[gene] for gene in ENDOLYSOSOMAL_ENZYME_GENES
})
_CYTOSOLIC_RELIABILITY_MAP: Mapping[str, str] = MappingProxyType({
    gene: APM_RNA_ACTIVITY_RELIABILITY[gene] for gene in CYTOSOLIC_PEPTIDASE_GENES
})


def rna_activity_reliability(gene: str) -> str:
    """Return the RNA-to-catalytic-activity reliability tier for an APM enzyme gene.

    Parameters
    ----------
    gene : str
        Canonical human APM enzyme gene symbol (case-insensitive, e.g.
        ``"PSMB8"``, ``"ERAP1"``, ``"CTSL"``, ``"ELANE"``, or ``"TPP2"``).

    Returns
    -------
    str
        One of :data:`RNA_ACTIVITY_RELIABILITY_TIERS`:
        ``"transcriptional_switch"``, ``"expression_plus_genotype"``,
        ``"weak_moderate_constitutive"``, ``"zymogen_inhibitor_gated"``, or
        ``"granule_or_systemic_zymogen"``.
    """
    if not isinstance(gene, str) or not gene.strip():
        raise ValueError(f"gene must be a nonempty string, got {gene!r}")
    key = gene.strip().upper()
    tier = APM_RNA_ACTIVITY_RELIABILITY.get(key)
    if tier is None:
        raise ValueError(
            f"Unknown APM enzyme gene {gene!r}; known genes: "
            f"{', '.join(sorted(APM_RNA_ACTIVITY_RELIABILITY))}."
        )
    return tier

_ITCELL_VALID_MINUTES = (15, 60, 240)

_LGMN_MOTIF_MODELS_BY_PH_SCOPE: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "both": ("lgmn-ph6-asn", "lgmn-ph4-asn-asp"),
    "endosomal_ph6": ("lgmn-ph6-asn",),
    "lysosomal_ph4": ("lgmn-ph4-asn-asp",),
})

#: Mapping from endolysosomal/APC enzyme gene symbol to mhctools cleavage models and metadata.
ENDOLYSOSOMAL_MODEL_SPECS: Mapping[str, Mapping[str, Any]] = MappingProxyType({
    "CTSS": MappingProxyType({
        "enzyme_name": "Cathepsin S",
        "compartment": "endosome",
        "compartments": ("endosome",),
        "quantitative_template": "itcell-cats-{minutes}",
        "motif_models": (),
        "reference_models": (),
        "quantitative_unavailable_reason": None,
        "unavailable_reason": None,
    }),
    "CTSB": MappingProxyType({
        "enzyme_name": "Cathepsin B",
        "compartment": "endosome",
        "compartments": ("endosome",),
        "quantitative_template": "itcell-catb-{minutes}",
        "motif_models": (),
        "reference_models": (),
        "quantitative_unavailable_reason": None,
        "unavailable_reason": None,
    }),
    "CTSH": MappingProxyType({
        "enzyme_name": "Cathepsin H",
        "compartment": "endosome",
        "compartments": ("endosome",),
        "quantitative_template": "itcell-cath-{minutes}",
        "motif_models": (),
        "reference_models": (),
        "quantitative_unavailable_reason": None,
        "unavailable_reason": None,
    }),
    "CTSL": MappingProxyType({
        "enzyme_name": "Cathepsin L",
        "compartment": "endosome",
        "compartments": ("endosome",),
        "quantitative_template": "merops-ctsl-pwm",
        "motif_models": ("ctsl-p2-aromatic",),
        "reference_models": ("ctsl-observed",),
        "quantitative_unavailable_reason": None,
        "unavailable_reason": None,
    }),
    "LGMN": MappingProxyType({
        "enzyme_name": "Legumain (AEP)",
        "compartment": "endosome",
        "compartments": ("endosome",),
        "quantitative_template": "merops-lgmn-pwm",
        "motif_models": ("lgmn-ph6-asn", "lgmn-ph4-asn-asp"),
        "reference_models": ("lgmn-observed",),
        "quantitative_unavailable_reason": None,
        "unavailable_reason": None,
    }),
    "ELANE": MappingProxyType({
        "enzyme_name": "Neutrophil elastase",
        "compartment": "extracellular",
        "compartments": ("extracellular",),
        "quantitative_template": "phagescout-elane-pwm-relaxed-aligned",
        "motif_models": ("elane-extended",),
        "reference_models": ("elane-observed",),
        "quantitative_unavailable_reason": None,
        "unavailable_reason": None,
    }),
    "PRTN3": MappingProxyType({
        "enzyme_name": "Proteinase 3 (PRTN3)",
        "compartment": "extracellular",
        "compartments": ("extracellular",),
        "quantitative_template": None,
        "motif_models": ("prtn3-extended",),
        "reference_models": ("prtn3-observed",),
        "quantitative_unavailable_reason": (
            "No quantitative proteinase 3 (PRTN3) cleavage predictor is available in "
            "mhctools yet (tracked in openvax/mhctools#875); activation-gated motif "
            "rule (prtn3-extended) and exact-substrate reference catalog "
            "(prtn3-observed) are available."
        ),
        "unavailable_reason": None,
    }),
    "CTSG": MappingProxyType({
        "enzyme_name": "Cathepsin G",
        "compartment": "extracellular",
        "compartments": ("extracellular",),
        "quantitative_template": "phagescout-ctsg-pwm-relaxed-aligned",
        "motif_models": ("ctsg-extended",),
        "reference_models": ("ctsg-observed",),
        "quantitative_unavailable_reason": None,
        "unavailable_reason": None,
    }),
    "LNPEP": MappingProxyType({
        "enzyme_name": "IRAP (LNPEP)",
        "compartment": "endosome",
        "compartments": ("endosome",),
        "quantitative_template": None,
        "motif_models": (),
        "reference_models": ("lnpep-observed",),
        "quantitative_unavailable_reason": (
            "No quantitative IRAP (LNPEP) cleavage predictor is available in mhctools yet; "
            "exact-substrate reference catalog (lnpep-observed) is available."
        ),
        "unavailable_reason": None,
    }),
})

#: Mapping from cytosolic peptidase gene symbol to curated mhctools>=4.46.0 cleavage models.
CYTOSOLIC_PEPTIDASE_MODEL_SPECS: Mapping[str, Mapping[str, Any]] = MappingProxyType({
    "TPP2": MappingProxyType({
        "enzyme_name": "Tripeptidyl-peptidase 2 (TPP2)",
        "compartment": "cytosol",
        "compartments": ("cytosol",),
        "quantitative_template": None,
        "motif_models": ("tpp2-tripeptidyl",),
        "reference_models": ("tpp2-observed",),
        "quantitative_unavailable_reason": (
            "No quantitative TPP2 cleavage predictor is available in mhctools; "
            "motif rule (tpp2-tripeptidyl) and exact-substrate reference catalog "
            "(tpp2-observed) are available."
        ),
        "unavailable_reason": None,
    }),
    "NPEPPS": MappingProxyType({
        "enzyme_name": "Puromycin-sensitive aminopeptidase (PSA / NPEPPS)",
        "compartment": "cytosol",
        "compartments": ("cytosol",),
        "quantitative_template": None,
        "motif_models": ("npepps-n-terminal",),
        "reference_models": ("npepps-observed",),
        "quantitative_unavailable_reason": (
            "No quantitative NPEPPS cleavage predictor is available in mhctools; "
            "motif rule (npepps-n-terminal) and exact-substrate reference catalog "
            "(npepps-observed) are available."
        ),
        "unavailable_reason": None,
    }),
    "THOP1": MappingProxyType({
        "enzyme_name": "Thimet oligopeptidase (THOP1 / TOP)",
        "compartment": "cytosol",
        "compartments": ("cytosol",),
        "quantitative_template": None,
        "motif_models": (),
        "reference_models": ("thop1-observed",),
        "quantitative_unavailable_reason": (
            "No quantitative THOP1 cleavage predictor or linear motif rule is available "
            "in mhctools; exact-substrate reference catalog (thop1-observed) is available."
        ),
        "unavailable_reason": None,
    }),
    "NLN": MappingProxyType({
        "enzyme_name": "Neurolysin (NLN)",
        "compartment": "cytosol",
        "compartments": ("cytosol",),
        "quantitative_template": None,
        "motif_models": (),
        "reference_models": ("nln-observed",),
        "quantitative_unavailable_reason": (
            "No quantitative neurolysin (NLN) cleavage predictor or linear motif rule is "
            "available in mhctools; exact-substrate reference catalog (nln-observed) is available."
        ),
        "unavailable_reason": None,
    }),
    "NRDC": MappingProxyType({
        "enzyme_name": "Nardilysin (NRDC)",
        "compartment": "cytosol",
        "compartments": ("cytosol", "extracellular"),
        "quantitative_template": None,
        "motif_models": ("nrdc-dibasic",),
        "reference_models": ("nrdc-observed",),
        "quantitative_unavailable_reason": (
            "No quantitative nardilysin (NRDC) cleavage predictor is available in mhctools; "
            "motif rule (nrdc-dibasic) and exact-substrate reference catalog "
            "(nrdc-observed) are available."
        ),
        "unavailable_reason": None,
    }),
    "IDE": MappingProxyType({
        "enzyme_name": "Insulin-degrading enzyme (IDE)",
        "compartment": "cytosol",
        "compartments": ("cytosol", "extracellular"),
        "quantitative_template": None,
        "motif_models": (),
        "reference_models": ("ide-observed",),
        "quantitative_unavailable_reason": (
            "No quantitative IDE cleavage predictor or linear motif rule is available in "
            "mhctools (IDE recognizes substrates via a 3D catalytic crypt chamber rather "
            "than a primary-sequence motif); exact-substrate reference catalog "
            "(ide-observed) is available."
        ),
        "unavailable_reason": None,
    }),
    "LAP3": MappingProxyType({
        "enzyme_name": "Cytosol aminopeptidase (LAP3 / LAP)",
        "compartment": "cytosol",
        "compartments": ("cytosol",),
        "quantitative_template": None,
        "motif_models": ("lap3-n-terminal",),
        "reference_models": ("lap3-observed",),
        "quantitative_unavailable_reason": (
            "No quantitative LAP3 cleavage predictor is available in mhctools; "
            "motif rule (lap3-n-terminal) and exact-substrate reference catalog "
            "(lap3-observed) are available."
        ),
        "unavailable_reason": None,
    }),
    "BLMH": MappingProxyType({
        "enzyme_name": "Bleomycin hydrolase (BLMH / BH)",
        "compartment": "cytosol",
        "compartments": ("cytosol",),
        "quantitative_template": None,
        "motif_models": ("blmh-n-terminal",),
        "reference_models": (),
        "quantitative_unavailable_reason": (
            "No quantitative BLMH cleavage predictor is available in mhctools; "
            "motif rule (blmh-n-terminal) is available."
        ),
        "unavailable_reason": None,
    }),
    "DPP8": MappingProxyType({
        "enzyme_name": "Dipeptidyl peptidase 8 (DPP8)",
        "compartment": "cytosol",
        "compartments": ("cytosol",),
        "quantitative_template": None,
        "motif_models": ("dpp8-xp-xa",),
        "reference_models": (),
        "quantitative_unavailable_reason": (
            "No quantitative DPP8 cleavage predictor is available in mhctools; "
            "motif rule (dpp8-xp-xa) is available."
        ),
        "unavailable_reason": None,
    }),
    "DPP9": MappingProxyType({
        "enzyme_name": "Dipeptidyl peptidase 9 (DPP9)",
        "compartment": "cytosol",
        "compartments": ("cytosol",),
        "quantitative_template": None,
        "motif_models": ("dpp9-xp-xa",),
        "reference_models": (),
        "quantitative_unavailable_reason": (
            "No quantitative DPP9 cleavage predictor is available in mhctools; "
            "motif rule (dpp9-xp-xa) is available."
        ),
        "unavailable_reason": None,
    }),
    "PREP": MappingProxyType({
        "enzyme_name": "Prolyl endopeptidase (PREP / POP)",
        "compartment": "cytosol",
        "compartments": ("cytosol", "extracellular", "serum"),
        "quantitative_template": None,
        "motif_models": ("prep-pro",),
        "reference_models": (),
        "quantitative_unavailable_reason": (
            "No quantitative PREP cleavage predictor is available in mhctools; "
            "motif rule (prep-pro) is available."
        ),
        "unavailable_reason": None,
    }),
    "XPNPEP1": MappingProxyType({
        "enzyme_name": "Xaa-Pro aminopeptidase 1 (APP1 / XPNPEP1)",
        "compartment": "cytosol",
        "compartments": ("cytosol",),
        "quantitative_template": None,
        "motif_models": ("app1-xp",),
        "reference_models": (),
        "quantitative_unavailable_reason": (
            "No quantitative XPNPEP1/APP1 cleavage predictor is available in mhctools; "
            "motif rule (app1-xp) is available."
        ),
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
    "merops-ctsl-pwm": "CTSL",
    "ctsl-p2-aromatic": "CTSL",
    "ctsl-observed": "CTSL",
    "merops-lgmn-pwm": "LGMN",
    "lgmn-ph6-asn": "LGMN",
    "lgmn-ph4-asn-asp": "LGMN",
    "lgmn-observed": "LGMN",
    "phagescout-elane-pwm-relaxed-aligned": "ELANE",
    "phagescout-elane-pwm-relaxed-unaligned": "ELANE",
    "phagescout-elane-pwm-deseq2": "ELANE",
    "phagescout-elane-peptide-relaxed-aligned": "ELANE",
    "phagescout-elane-peptide-relaxed-unaligned": "ELANE",
    "phagescout-elane-peptide-deseq2": "ELANE",
    "elane-extended": "ELANE",
    "elane-observed": "ELANE",
    "prtn3-extended": "PRTN3",
    "prtn3-observed": "PRTN3",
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

_ENDOLYSOSOMAL_MODEL_EVIDENCE_TYPES: Mapping[str, str] = MappingProxyType({
    "itcell-cats-15": "quantitative_model",
    "itcell-cats-60": "quantitative_model",
    "itcell-cats-240": "quantitative_model",
    "itcell-catb-15": "quantitative_model",
    "itcell-catb-60": "quantitative_model",
    "itcell-catb-240": "quantitative_model",
    "itcell-cath-15": "quantitative_model",
    "itcell-cath-60": "quantitative_model",
    "itcell-cath-240": "quantitative_model",
    "merops-ctsl-pwm": "quantitative_model",
    "ctsl-p2-aromatic": "motif_rule",
    "ctsl-observed": "substrate_reference",
    "merops-lgmn-pwm": "quantitative_model",
    "lgmn-ph6-asn": "motif_rule",
    "lgmn-ph4-asn-asp": "motif_rule",
    "lgmn-observed": "substrate_reference",
    "phagescout-elane-pwm-relaxed-aligned": "quantitative_model",
    "phagescout-elane-pwm-relaxed-unaligned": "quantitative_model",
    "phagescout-elane-pwm-deseq2": "quantitative_model",
    "phagescout-elane-peptide-relaxed-aligned": "quantitative_model",
    "phagescout-elane-peptide-relaxed-unaligned": "quantitative_model",
    "phagescout-elane-peptide-deseq2": "quantitative_model",
    "elane-extended": "motif_rule",
    "elane-observed": "substrate_reference",
    "prtn3-extended": "motif_rule",
    "prtn3-observed": "substrate_reference",
    "phagescout-ctsg-pwm-relaxed-aligned": "quantitative_model",
    "phagescout-ctsg-pwm-relaxed-unaligned": "quantitative_model",
    "phagescout-ctsg-pwm-deseq2": "quantitative_model",
    "phagescout-ctsg-peptide-relaxed-aligned": "quantitative_model",
    "phagescout-ctsg-peptide-relaxed-unaligned": "quantitative_model",
    "phagescout-ctsg-peptide-deseq2": "quantitative_model",
    "ctsg-extended": "motif_rule",
    "ctsg-observed": "substrate_reference",
    "lnpep-observed": "substrate_reference",
})

_MODEL_TO_CYTOSOLIC_GENE: Mapping[str, str] = MappingProxyType({
    "tpp2-tripeptidyl": "TPP2",
    "tpp2-observed": "TPP2",
    "npepps-n-terminal": "NPEPPS",
    "npepps-observed": "NPEPPS",
    "thop1-observed": "THOP1",
    "nln-observed": "NLN",
    "nrdc-dibasic": "NRDC",
    "nrdc-observed": "NRDC",
    "ide-observed": "IDE",
    "lap3-n-terminal": "LAP3",
    "lap3-observed": "LAP3",
    "blmh-n-terminal": "BLMH",
    "dpp8-xp-xa": "DPP8",
    "dpp9-xp-xa": "DPP9",
    "prep-pro": "PREP",
    "app1-xp": "XPNPEP1",
})

_CYTOSOLIC_MODEL_EVIDENCE_TYPES: Mapping[str, str] = MappingProxyType({
    "tpp2-tripeptidyl": "motif_rule",
    "tpp2-observed": "substrate_reference",
    "npepps-n-terminal": "motif_rule",
    "npepps-observed": "substrate_reference",
    "thop1-observed": "substrate_reference",
    "nln-observed": "substrate_reference",
    "nrdc-dibasic": "motif_rule",
    "nrdc-observed": "substrate_reference",
    "ide-observed": "substrate_reference",
    "lap3-n-terminal": "motif_rule",
    "lap3-observed": "substrate_reference",
    "blmh-n-terminal": "motif_rule",
    "dpp8-xp-xa": "motif_rule",
    "dpp9-xp-xa": "motif_rule",
    "prep-pro": "motif_rule",
    "app1-xp": "motif_rule",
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
        if raw_val is None or (
            isinstance(raw_val, Real)
            and not isinstance(raw_val, bool)
            and math.isnan(float(raw_val))
        ):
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
    rna_activity_reliability: str = "transcriptional_switch"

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
            "rna_activity_reliability": self.rna_activity_reliability,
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
    if lam == 0.0:
        return c_node
    if lam == 1.0:
        return i_node
    return (1.0 - lam) * c_node + lam * i_node


def _normalize_erap1_allotypes(
    allotypes: Iterable[str] | str | None,
) -> tuple[str, ...]:
    if allotypes is None:
        return ()
    if isinstance(allotypes, str):
        items: Iterable[Any] = (allotypes,)
    elif isinstance(allotypes, Iterable):
        items = allotypes
    else:
        raise TypeError(
            "erap1_allotypes must be a string, an iterable of strings, or None; "
            f"got {type(allotypes).__name__}."
        )
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(
                f"Each erap1_allotypes entry must be a nonempty string, got {raw!r}"
            )
        cleaned = raw.strip()
        if cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return tuple(out)


@dataclass(frozen=True, slots=True)
class ERTrimmingState:
    """Sample ER aminopeptidase trimming context (ERAP1 / ERAP2).

    Keeps ``ERAMER`` (canonical human ERAP1 PWM quantitative model, not
    allotype-specific) and ``erap2-basic`` (binary basic N-terminal motif rule)
    semantically distinct in recommendations and metadata, while recording
    optional ``ERAP1`` coding allotype annotations (e.g. ``K528R``, ``Q730E``,
    ``R725Q``, ``Hap10``) and enzyme-class RNA-to-activity reliability.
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
    erap1_allotypes: tuple[str, ...] = ()
    rna_activity_reliability: str = "expression_plus_genotype"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this ER trimming state."""
        return {
            "species": self.species,
            "expression_source": self.expression_source,
            "rna_activity_reliability": self.rna_activity_reliability,
            "erap1_tpm": self.erap1_tpm,
            "erap2_tpm": self.erap2_tpm,
            "erap1_allotypes": list(self.erap1_allotypes),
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
    erap1_allotypes: Iterable[str] | str | None = None,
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
    erap1_allotypes : str or iterable of str, optional
        Optional germline/sample ``ERAP1`` coding allotype or variant annotations
        (for example ``("K528R", "Q730E")`` or ``"Hap10"``). Retained as
        provenance metadata because ``ERAMER`` uses a single canonical reference
        PWM and does not model allotype-specific trimming kinetics.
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
    normalized_allotypes = _normalize_erap1_allotypes(erap1_allotypes)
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
            if normalized_allotypes:
                caveats.append(
                    "Recorded ERAP1 coding allotype/variant annotation(s) "
                    f"({', '.join(normalized_allotypes)}); ERAMER uses a single canonical "
                    "human ERAP1 PWM and does not capture allotype-specific catalytic "
                    "variation."
                )
            else:
                caveats.append(
                    "ERAMER uses a single canonical human ERAP1 PWM and does not capture "
                    "allotype-specific ERAP1 catalytic variation."
                )
        elif normalized_allotypes:
            caveats.append(
                "Recorded ERAP1 coding allotype/variant annotation(s) "
                f"({', '.join(normalized_allotypes)}) as provenance metadata; "
                "ERAMER does not model allotype-specific trimming kinetics."
            )
        if erap2_active is True:
            recommended.append("erap2-basic")
            semantics["erap2-basic"] = (
                "motif_rule (binary human ERAP2 N-terminal basic-residue preference; "
                "distinct from ERAMER quantitative scores)"
            )
    elif normalized_allotypes:
        caveats.append(
            "Recorded ERAP1 coding allotype/variant annotation(s) "
            f"({', '.join(normalized_allotypes)}) as provenance metadata."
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
        erap1_allotypes=normalized_allotypes,
    )


def _classify_gene_statuses(
    tpms: Mapping[str, float | None],
    *,
    min_expressed_tpm: float,
) -> dict[str, str]:
    gene_status: dict[str, str] = {}
    for gene, tpm in tpms.items():
        if tpm is None:
            gene_status[gene] = "unmeasured"
        elif tpm == 0.0:
            gene_status[gene] = "measured_zero"
        elif tpm < min_expressed_tpm:
            gene_status[gene] = "below_threshold"
        else:
            gene_status[gene] = "expressed"
    return gene_status


def _resolve_motif_and_reference_flags(
    *,
    include_motif_and_reference: bool,
    include_motif_rules: bool | None,
    include_reference_catalogs: bool | None,
) -> tuple[bool, bool]:
    if not isinstance(include_motif_and_reference, bool):
        raise TypeError(
            "include_motif_and_reference must be a bool, "
            f"got {include_motif_and_reference!r}"
        )
    if include_motif_rules is not None and not isinstance(include_motif_rules, bool):
        raise TypeError(
            f"include_motif_rules must be a bool or None, got {include_motif_rules!r}"
        )
    if include_reference_catalogs is not None and not isinstance(
        include_reference_catalogs, bool
    ):
        raise TypeError(
            "include_reference_catalogs must be a bool or None, "
            f"got {include_reference_catalogs!r}"
        )
    if include_motif_and_reference is False and (
        include_motif_rules is not None or include_reference_catalogs is not None
    ):
        raise ValueError(
            "Pass either include_motif_and_reference=False or explicit "
            "include_motif_rules / include_reference_catalogs flags, not both."
        )
    resolved_motif = (
        include_motif_and_reference
        if include_motif_rules is None
        else include_motif_rules
    )
    resolved_ref = (
        include_motif_and_reference
        if include_reference_catalogs is None
        else include_reference_catalogs
    )
    return resolved_motif, resolved_ref


def _select_cleavage_panel_models(
    *,
    genes: tuple[str, ...],
    specs: Mapping[str, Mapping[str, Any]],
    gene_status: Mapping[str, str],
    norm_species: str,
    include_unmeasured: bool,
    include_motif_rules: bool,
    include_reference_catalogs: bool,
    itcell_minutes: int | None = None,
    lgmn_ph_scope: str | None = None,
) -> tuple[
    tuple[str, ...],
    dict[str, str],
    dict[str, str],
    dict[str, str],
    tuple[str, ...],
    dict[str, str],
]:
    """Select cleavage models across *genes* using shared expression and activation rules."""
    from mhctools import cleavage_model_requires_activation

    selected: list[str] = []
    omitted: dict[str, str] = {}
    unmodeled: dict[str, str] = {}
    evidence_types: dict[str, str] = {}
    activation_required: list[str] = []
    quantitative_gaps: dict[str, str] = {}

    is_human = norm_species == "homo_sapiens"
    allowed_lgmn_motifs = (
        _LGMN_MOTIF_MODELS_BY_PH_SCOPE[lgmn_ph_scope]
        if lgmn_ph_scope is not None
        else None
    )

    for gene in genes:
        spec = specs[gene]
        status = gene_status[gene]
        if spec["unavailable_reason"] is not None:
            if status == "expressed":
                unmodeled[gene] = spec["unavailable_reason"]
            continue

        quant_template = spec["quantitative_template"]
        if quant_template is None and status == "expressed":
            gap_reason = spec.get("quantitative_unavailable_reason")
            if gap_reason:
                quantitative_gaps[gene] = gap_reason

        candidate_models: list[tuple[str, str]] = []
        scope_excluded_motifs: list[str] = []
        if quant_template is not None:
            model_name = (
                quant_template.format(minutes=itcell_minutes)
                if itcell_minutes is not None
                else quant_template
            )
            candidate_models.append((model_name, "quantitative_model"))
        if include_motif_rules:
            for model_name in spec["motif_models"]:
                if (
                    gene == "LGMN"
                    and allowed_lgmn_motifs is not None
                    and model_name not in allowed_lgmn_motifs
                ):
                    scope_excluded_motifs.append(model_name)
                else:
                    candidate_models.append((model_name, "motif_rule"))
        if include_reference_catalogs:
            for model_name in spec["reference_models"]:
                candidate_models.append((model_name, "substrate_reference"))

        eligible = is_human and (
            status == "expressed" or (status == "unmeasured" and include_unmeasured)
        )

        for model_name in scope_excluded_motifs:
            evidence_types[model_name] = "motif_rule"
            if not is_human:
                omitted[model_name] = f"non_human_host ({norm_species})"
            elif eligible:
                omitted[model_name] = f"excluded_by_lgmn_ph_scope ({lgmn_ph_scope})"
            else:
                omitted[model_name] = status

        if not candidate_models:
            if status == "expressed":
                if not include_motif_rules and not include_reference_catalogs:
                    unmodeled[gene] = spec.get("quantitative_unavailable_reason") or (
                        f"No quantitative cleavage predictor is available for {gene}."
                    )
                elif not include_reference_catalogs and spec["reference_models"]:
                    unmodeled[gene] = (
                        f"Available {gene} models are substrate_reference catalogs "
                        f"({', '.join(spec['reference_models'])}), omitted because "
                        "include_reference_catalogs=False."
                    )
                elif not include_motif_rules and spec["motif_models"]:
                    unmodeled[gene] = (
                        f"Available {gene} models are motif_rule models "
                        f"({', '.join(spec['motif_models'])}), omitted because "
                        "include_motif_rules=False."
                    )
            continue

        for model_name, ev_type in candidate_models:
            evidence_types[model_name] = ev_type
            if not is_human:
                omitted[model_name] = f"non_human_host ({norm_species})"
            elif eligible:
                selected.append(model_name)
                if cleavage_model_requires_activation(model_name):
                    activation_required.append(model_name)
            else:
                omitted[model_name] = status

    return (
        tuple(selected),
        omitted,
        unmodeled,
        evidence_types,
        tuple(activation_required),
        quantitative_gaps,
    )


def _annotate_panel_cleavage_table(
    sites: pd.DataFrame,
    *,
    model_to_gene: Mapping[str, str],
    model_evidence_types: Mapping[str, str],
    gene_tpm: Mapping[str, float | None],
    gene_status: Mapping[str, str],
    expression_source: str,
    model_expression_source: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Attach sample protease RNA provenance and activation metadata to a cleavage table."""
    from mhctools import cleavage_model_requires_activation

    if not isinstance(sites, pd.DataFrame) or "prediction_method_name" not in sites.columns:
        raise ValueError(
            "Expected a cleavage site table containing 'prediction_method_name' "
            "(from from_cleavage_results)."
        )
    out = sites.copy()
    norm_methods = out["prediction_method_name"].map(
        lambda m: str(m).strip().lower() if isinstance(m, str) else None
    )
    genes = norm_methods.map(
        lambda m: model_to_gene.get(m) if m is not None else None
    )
    out["apm_gene"] = genes
    out["apm_gene_tpm"] = genes.map(
        lambda g: gene_tpm.get(g) if g is not None else None
    )
    out["apm_gene_status"] = genes.map(
        lambda g: gene_status.get(g) if g is not None else None
    )
    if model_expression_source is None:
        out["apm_expression_source"] = expression_source
    else:
        out["apm_expression_source"] = norm_methods.map(
            lambda m: model_expression_source.get(m, expression_source)
            if m is not None
            else expression_source
        )
    out["apm_evidence_type"] = norm_methods.map(
        lambda m: model_evidence_types.get(m) if m is not None else None
    )
    out["apm_requires_activation"] = norm_methods.map(
        lambda m: bool(cleavage_model_requires_activation(m))
        if m is not None and m in model_to_gene
        else None
    )
    out["apm_rna_activity_reliability"] = genes.map(
        lambda g: APM_RNA_ACTIVITY_RELIABILITY.get(g) if g is not None else None
    )
    return out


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
    activation_required_models: tuple[str, ...] = ()
    quantitative_gap_genes: Mapping[str, str] = field(
        default_factory=lambda: _EMPTY_STR_MAPPING
    )
    lgmn_ph_scope: str = "both"
    rna_activity_reliability: Mapping[str, str] = field(
        default_factory=lambda: _ENDOLYSOSOMAL_RELIABILITY_MAP
    )
    inhibitor_tpm: Mapping[str, float | None] = field(
        default_factory=lambda: _EMPTY_TPM_MAPPING
    )
    inhibitor_status: Mapping[str, str] = field(
        default_factory=lambda: _EMPTY_STR_MAPPING
    )

    def build_cleavage_models(self) -> list[Any]:
        """Instantiate every selected cleavage model via ``mhctools.get_cleavage_model``."""
        from mhctools import get_cleavage_model

        return [get_cleavage_model(name) for name in self.selected_models]

    def predict_cleavage(
        self,
        peptide,
        *,
        enzyme_states: Mapping[str, str] | None = None,
        compartment: str | None = None,
    ) -> list[Any]:
        """Run ``mhctools.predict_cleavage`` across ``self.selected_models``.

        Never fabricates ``enzyme_states`` from mRNA abundance. Activation-gated
        motif rules listed in :attr:`activation_required_models` remain
        unassessed unless the caller explicitly supplies ``enzyme_states``
        (for example ``{"CTSL": "active", "LGMN": "active"}``).

        Parameters
        ----------
        peptide : str or mhctools.PeptideInput
            Peptide or protein precursor sequence to evaluate.
        enzyme_states : mapping of str to str, optional
            Explicit enzyme activation states passed straight through to
            ``mhctools.predict_cleavage``.
        compartment : str, optional
            Optional compartment filter forwarded to ``mhctools.predict_cleavage``.

        Returns
        -------
        list of mhctools.CleavageResult
            Distinct per-model cleavage results for ``self.selected_models``.
        """
        from mhctools import predict_cleavage

        return predict_cleavage(
            peptide,
            models=self.selected_models,
            compartment=compartment,
            enzyme_states=enzyme_states,
        )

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
            ``apm_gene_status``, ``apm_expression_source``,
            ``apm_evidence_type``, ``apm_requires_activation``, and
            ``apm_rna_activity_reliability`` columns.
        """
        return _annotate_panel_cleavage_table(
            sites,
            model_to_gene=_MODEL_TO_ENDOLYSOSOMAL_GENE,
            model_evidence_types=_ENDOLYSOSOMAL_MODEL_EVIDENCE_TYPES,
            gene_tpm=self.gene_tpm,
            gene_status=self.gene_status,
            expression_source=self.expression_source,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this enzyme panel plan."""
        return {
            "species": self.species,
            "expression_source": self.expression_source,
            "min_expressed_tpm": self.min_expressed_tpm,
            "lgmn_ph_scope": self.lgmn_ph_scope,
            "gene_tpm": dict(self.gene_tpm),
            "gene_status": dict(self.gene_status),
            "rna_activity_reliability": dict(self.rna_activity_reliability),
            "inhibitor_tpm": dict(self.inhibitor_tpm),
            "inhibitor_status": dict(self.inhibitor_status),
            "selected_models": list(self.selected_models),
            "omitted_models": dict(self.omitted_models),
            "activation_required_models": list(self.activation_required_models),
            "unmodeled_expressed_genes": dict(self.unmodeled_expressed_genes),
            "quantitative_gap_genes": dict(self.quantitative_gap_genes),
            "evidence_types": dict(self.evidence_types),
            "caveats": list(self.caveats),
        }


def select_endolysosomal_panel(
    expression=None,
    *,
    min_expressed_tpm: float = 1.0,
    include_unmeasured: bool = False,
    include_motif_and_reference: bool = True,
    include_motif_rules: bool | None = None,
    include_reference_catalogs: bool | None = None,
    itcell_minutes: int = 240,
    lgmn_ph_scope: str = "both",
    expression_source: str | None = None,
    species: str = "human",
) -> EndolysosomalPanelPlan:
    """Filter and annotate endolysosomal / APC enzyme models using sample RNA expression.

    Evaluates ``CTSS``, ``CTSL``, ``CTSB``, ``CTSH``, ``LGMN``, ``ELANE``,
    ``PRTN3``, ``CTSG``, and ``LNPEP`` against *min_expressed_tpm*, alongside
    endogenous cystatin (``CST3``, ``CSTB``, ``CSTA``, ``CST7``) and serpin
    (``SERPINB1``, ``SERPINB6``, ``SERPINB9``, ``SERPINA1``) inhibitors.
    Preserves missing vs. measured zero distinctions, keeps quantitative models
    (``ITCellCleavage``, ``MEROPSCleavage``, ``PhageScout``), activation-gated
    motif rules (``ctsl-p2-aromatic``, ``lgmn-ph6-asn``, ``lgmn-ph4-asn-asp``,
    ``elane-extended``, ``prtn3-extended``, ``ctsg-extended``), and
    exact-substrate reference catalogs (``ctsl-observed``, ``lgmn-observed``,
    ``lnpep-observed``, ``elane-observed``, ``prtn3-observed``,
    ``ctsg-observed``) semantically distinct, and surfaces expressed genes that
    lack quantitative predictors in ``quantitative_gap_genes``.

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
        Shorthand to include both ``motif_rule`` and ``substrate_reference``
        tracks alongside quantitative models (``ITCellCleavage``,
        ``MEROPSCleavage``, ``PhageScout``). Pass ``False`` to restrict strictly
        to quantitative models.
    include_motif_rules : bool, optional
        Fine-grained override controlling ``motif_rule`` models independently
        of reference catalogs (cannot be combined with
        ``include_motif_and_reference=False``).
    include_reference_catalogs : bool, optional
        Fine-grained override controlling ``substrate_reference`` catalogs
        independently of motif rules (cannot be combined with
        ``include_motif_and_reference=False``).
    itcell_minutes : {15, 60, 240}, default 240
        Digestion timepoint for ``ITCellCleavage`` models (Cathepsin S, B, H).
    lgmn_ph_scope : {"both", "endosomal_ph6", "lysosomal_ph4"}, default "both"
        Compartment pH scope for legumain (``LGMN``) motif rules:
        ``"endosomal_ph6"`` selects ``lgmn-ph6-asn`` (Asn-selective endosomal
        pH ~6.0), ``"lysosomal_ph4"`` selects ``lgmn-ph4-asn-asp`` (Asn/Asp
        acidic lysosomal pH ~4.0), and ``"both"`` selects both tracks.
    expression_source : str, optional
        Origin of expression data (defaults to ``"bulk_tumor"`` /
        ``"cohort_proxy"`` / ``"unmeasured"``).
    species : str, default "human"
        Host species name. Endolysosomal ``ITCellCleavage``, ``MEROPSCleavage``,
        ``PhageScout``, and human ``mhctools`` motif/reference panels are curated
        for human proteases; non-human hosts record a species caveat and omit
        human-only models.

    Returns
    -------
    EndolysosomalPanelPlan
        Selected models, omission reasons, activation-gated models, unmodeled
        expressed genes, quantitative gap metadata, inhibitor co-expression
        state, enzyme-class RNA-to-activity reliability tiers, evidence types,
        and biological caveats.
    """
    if not isinstance(include_unmeasured, bool):
        raise TypeError(f"include_unmeasured must be a bool, got {include_unmeasured!r}")
    resolved_motif, resolved_ref = _resolve_motif_and_reference_flags(
        include_motif_and_reference=include_motif_and_reference,
        include_motif_rules=include_motif_rules,
        include_reference_catalogs=include_reference_catalogs,
    )
    if isinstance(itcell_minutes, bool) or itcell_minutes not in _ITCELL_VALID_MINUTES:
        raise ValueError(
            f"itcell_minutes must be one of {_ITCELL_VALID_MINUTES}, got {itcell_minutes!r}"
        )
    if not isinstance(lgmn_ph_scope, str) or lgmn_ph_scope not in LGMN_PH_SCOPES:
        raise ValueError(
            f"lgmn_ph_scope must be one of {LGMN_PH_SCOPES}, got {lgmn_ph_scope!r}"
        )
    min_tpm = _validate_nonnegative_threshold("min_expressed_tpm", min_expressed_tpm)
    norm_species = _normalize_species(species)
    resolved_source = _validate_expression_source(
        expression_source, default=_infer_default_expression_source(expression)
    )

    tpms = _extract_gene_tpm_map(expression, ENDOLYSOSOMAL_ENZYME_GENES, species=norm_species)
    gene_status = _classify_gene_statuses(tpms, min_expressed_tpm=min_tpm)
    inhibitor_tpms = _extract_gene_tpm_map(
        expression, APM_INHIBITOR_GENES, species=norm_species
    )
    inhibitor_status = _classify_gene_statuses(
        inhibitor_tpms, min_expressed_tpm=min_tpm
    )
    (
        selected,
        omitted,
        unmodeled,
        evidence_types,
        activation_required,
        quantitative_gaps,
    ) = _select_cleavage_panel_models(
        genes=ENDOLYSOSOMAL_ENZYME_GENES,
        specs=ENDOLYSOSOMAL_MODEL_SPECS,
        gene_status=gene_status,
        norm_species=norm_species,
        include_unmeasured=include_unmeasured,
        include_motif_rules=resolved_motif,
        include_reference_catalogs=resolved_ref,
        itcell_minutes=itcell_minutes,
        lgmn_ph_scope=lgmn_ph_scope,
    )

    is_human = norm_species == "homo_sapiens"
    caveats: list[str] = [_MRNA_ACTIVATION_CAVEAT]
    if resolved_source in ("bulk_tumor", "cohort_proxy"):
        caveats.append(_BULK_ADMIXTURE_ENDOLYSOSOMAL_CAVEAT)
    if not is_human:
        caveats.append(
            "Endolysosomal ITCellCleavage, MEROPSCleavage, PhageScout, CTSL, LGMN, "
            "PRTN3, and LNPEP models in mhctools are curated for human proteases; "
            f"omitted for host species {norm_species!r}."
        )
    if "merops-lgmn-pwm" in selected:
        caveats.append(
            "merops-lgmn-pwm scores P4-P4' enrichment from pooled acidic MEROPS "
            "C13.004 conditions (~65% P1-Asn, ~30% P1-Asp from Vidmar et al. 2017 "
            "DIPPS) and does not separate endosomal pH ~6.0 (Asn-selective) from "
            "lysosomal pH ~4.0 (Asn/Asp) gating; use lgmn-ph6-asn or "
            "lgmn-ph4-asn-asp when pH-specific cleavage gating is needed."
        )
    if activation_required:
        caveats.append(
            "Selected activation-gated motif rule(s) "
            f"({', '.join(activation_required)}) remain unassessed in "
            "mhctools.predict_cleavage() unless the caller explicitly supplies "
            "enzyme_states (for example {'CTSL': 'active', 'LGMN': 'active'}); "
            "mRNA expression never fabricates active enzyme state."
        )
    expressed_cystatins = [
        g for g in CYSTATIN_INHIBITOR_GENES if inhibitor_status[g] == "expressed"
    ]
    if expressed_cystatins:
        cystatin_summary = ", ".join(
            f"{g}={inhibitor_tpms[g]:.2f} TPM"
            for g in expressed_cystatins
            if inhibitor_tpms[g] is not None
        )
        caveats.append(
            f"Endogenous cystatin inhibitor(s) expressed ({cystatin_summary}); "
            "cystatins inhibit cysteine cathepsins (CTSB/CTSL/CTSS/CTSH) and "
            "legumain (LGMN) post-translationally so protease mRNA does not "
            "reflect active-site occupancy."
        )
    expressed_serpins = [
        g for g in SERPIN_INHIBITOR_GENES if inhibitor_status[g] == "expressed"
    ]
    if expressed_serpins:
        serpin_summary = ", ".join(
            f"{g}={inhibitor_tpms[g]:.2f} TPM"
            for g in expressed_serpins
            if inhibitor_tpms[g] is not None
        )
        caveats.append(
            f"Endogenous serpin inhibitor(s) expressed ({serpin_summary}); "
            "serpins neutralize neutrophil and inflammatory serine proteases "
            "(ELANE/PRTN3/CTSG, granzyme B) independently of protease mRNA "
            "abundance."
        )
    low_or_zero_granule = [
        g
        for g in NEUTROPHIL_GRANULE_PROTEASE_GENES
        if gene_status[g] in ("measured_zero", "below_threshold")
    ]
    if low_or_zero_granule:
        granule_summary = ", ".join(
            f"{g}={tpms[g]:.2f} TPM"
            for g in low_or_zero_granule
            if tpms[g] is not None
        )
        caveats.append(
            "Neutrophil granule serine protease(s) "
            f"({', '.join(low_or_zero_granule)}) have low or zero mRNA "
            f"({granule_summary}), but ELANE, PRTN3, and CTSG are pre-packaged "
            "in azurophilic granules during bone-marrow maturation; low or zero "
            "mature-cell or bulk RNA-seq mRNA does not rule out active neutrophil "
            "protease presence."
        )
    if unmodeled:
        caveats.append(
            "Expressed endolysosomal gene(s) with no selected mhctools models under "
            f"current panel settings: {', '.join(sorted(unmodeled))}."
        )
    if quantitative_gaps:
        caveats.append(
            "Expressed endolysosomal gene(s) without quantitative mhctools predictors "
            f"(covered only by motif/reference tracks when enabled): "
            f"{', '.join(sorted(quantitative_gaps))}."
        )

    return EndolysosomalPanelPlan(
        species=norm_species,
        expression_source=resolved_source,
        min_expressed_tpm=min_tpm,
        gene_tpm=MappingProxyType(tpms),
        gene_status=MappingProxyType(gene_status),
        selected_models=selected,
        omitted_models=MappingProxyType(omitted),
        unmodeled_expressed_genes=MappingProxyType(unmodeled),
        evidence_types=MappingProxyType(evidence_types),
        caveats=tuple(caveats),
        activation_required_models=activation_required,
        quantitative_gap_genes=MappingProxyType(quantitative_gaps),
        lgmn_ph_scope=lgmn_ph_scope,
        rna_activity_reliability=_ENDOLYSOSOMAL_RELIABILITY_MAP,
        inhibitor_tpm=MappingProxyType(inhibitor_tpms),
        inhibitor_status=MappingProxyType(inhibitor_status),
    )


@dataclass(frozen=True, slots=True)
class CytosolicPeptidasePanelPlan:
    """Expression-conditioned selection and provenance for cytosolic peptidases."""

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
    activation_required_models: tuple[str, ...] = ()
    quantitative_gap_genes: Mapping[str, str] = field(
        default_factory=lambda: _EMPTY_STR_MAPPING
    )
    rna_activity_reliability: Mapping[str, str] = field(
        default_factory=lambda: _CYTOSOLIC_RELIABILITY_MAP
    )

    def build_cleavage_models(self) -> list[Any]:
        """Instantiate every selected cleavage model via ``mhctools.get_cleavage_model``."""
        from mhctools import get_cleavage_model

        return [get_cleavage_model(name) for name in self.selected_models]

    def predict_cleavage(
        self,
        peptide,
        *,
        enzyme_states: Mapping[str, str] | None = None,
        compartment: str | None = None,
    ) -> list[Any]:
        """Run ``mhctools.predict_cleavage`` across ``self.selected_models``.

        Never fabricates ``enzyme_states`` from mRNA abundance.

        Parameters
        ----------
        peptide : str or mhctools.PeptideInput
            Peptide or precursor sequence to evaluate.
        enzyme_states : mapping of str to str, optional
            Optional explicit enzyme activation states passed to
            ``mhctools.predict_cleavage``.
        compartment : str, optional
            Optional compartment filter forwarded to ``mhctools.predict_cleavage``.

        Returns
        -------
        list of mhctools.CleavageResult
            Distinct per-model cleavage results for ``self.selected_models``.
        """
        from mhctools import predict_cleavage

        return predict_cleavage(
            peptide,
            models=self.selected_models,
            compartment=compartment,
            enzyme_states=enzyme_states,
        )

    def annotate_cleavage_table(self, sites: pd.DataFrame) -> pd.DataFrame:
        """Attach sample cytosolic peptidase RNA provenance to a ``from_cleavage_results`` table.

        Leaves cleavage scores, bond coordinates, and missing values untouched.

        Parameters
        ----------
        sites : pandas.DataFrame
            Site table returned by :func:`topiary.from_cleavage_results`.

        Returns
        -------
        pandas.DataFrame
            Copy of *sites* with ``apm_gene``, ``apm_gene_tpm``,
            ``apm_gene_status``, ``apm_expression_source``,
            ``apm_evidence_type``, ``apm_requires_activation``, and
            ``apm_rna_activity_reliability`` columns.
        """
        return _annotate_panel_cleavage_table(
            sites,
            model_to_gene=_MODEL_TO_CYTOSOLIC_GENE,
            model_evidence_types=_CYTOSOLIC_MODEL_EVIDENCE_TYPES,
            gene_tpm=self.gene_tpm,
            gene_status=self.gene_status,
            expression_source=self.expression_source,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this cytosolic peptidase plan."""
        return {
            "species": self.species,
            "expression_source": self.expression_source,
            "min_expressed_tpm": self.min_expressed_tpm,
            "gene_tpm": dict(self.gene_tpm),
            "gene_status": dict(self.gene_status),
            "rna_activity_reliability": dict(self.rna_activity_reliability),
            "selected_models": list(self.selected_models),
            "omitted_models": dict(self.omitted_models),
            "activation_required_models": list(self.activation_required_models),
            "unmodeled_expressed_genes": dict(self.unmodeled_expressed_genes),
            "quantitative_gap_genes": dict(self.quantitative_gap_genes),
            "evidence_types": dict(self.evidence_types),
            "caveats": list(self.caveats),
        }


def select_cytosolic_peptidase_panel(
    expression=None,
    *,
    min_expressed_tpm: float = 1.0,
    include_unmeasured: bool = False,
    include_motif_rules: bool = True,
    include_reference_catalogs: bool = True,
    expression_source: str | None = None,
    species: str = "human",
) -> CytosolicPeptidasePanelPlan:
    """Filter and annotate curated cytosolic peptidase models using sample RNA expression.

    Evaluates the 12 curated human cytosolic peptidases from ``mhctools>=4.46.0``
    (``TPP2``, ``NPEPPS``, ``THOP1``, ``NLN``, ``NRDC``, ``IDE``, ``LAP3``,
    ``BLMH``, ``DPP8``, ``DPP9``, ``PREP``, and ``XPNPEP1``) against
    *min_expressed_tpm*, keeping binary motif rules and exact-substrate
    reference catalogs semantically distinct and surfacing enzymes whose only
    available track is omitted (such as ``IDE``, ``THOP1``, and ``NLN`` when
    ``include_reference_catalogs=False``).

    Parameters
    ----------
    expression : mapping, BulkGeneExpressionLookup, CohortProxyExpressionLookup, or GeneExpressionTable, optional
        Sample or cell-type gene expression in linear TPM.
    min_expressed_tpm : float, default 1.0
        Minimum TPM required to include a peptidase's models in the panel.
    include_unmeasured : bool, default False
        When ``True``, retain models whose enzyme gene was absent/unmeasured
        from *expression* (still omitting genes measured below threshold or at
        ``0.0`` TPM). Defaults to ``False`` (explicit inclusion only).
    include_motif_rules : bool, default True
        Whether to include binary ``motif_rule`` models (``tpp2-tripeptidyl``,
        ``npepps-n-terminal``, ``nrdc-dibasic``, ``lap3-n-terminal``,
        ``blmh-n-terminal``, ``dpp8-xp-xa``, ``dpp9-xp-xa``, ``prep-pro``,
        ``app1-xp``).
    include_reference_catalogs : bool, default True
        Whether to include exact-substrate ``substrate_reference`` catalogs
        (``tpp2-observed``, ``npepps-observed``, ``thop1-observed``,
        ``nln-observed``, ``nrdc-observed``, ``ide-observed``,
        ``lap3-observed``).
    expression_source : str, optional
        Origin of expression data (defaults to ``"bulk_tumor"`` /
        ``"cohort_proxy"`` / ``"unmeasured"``).
    species : str, default "human"
        Host species name. Curated cytosolic peptidase models in ``mhctools``
        are human-curated; non-human hosts record a species caveat and omit
        human-only models.

    Returns
    -------
    CytosolicPeptidasePanelPlan
        Selected models, omission reasons, unmodeled expressed genes,
        quantitative gap metadata, evidence types, and biological caveats.
    """
    if not isinstance(include_unmeasured, bool):
        raise TypeError(f"include_unmeasured must be a bool, got {include_unmeasured!r}")
    if not isinstance(include_motif_rules, bool):
        raise TypeError(
            f"include_motif_rules must be a bool, got {include_motif_rules!r}"
        )
    if not isinstance(include_reference_catalogs, bool):
        raise TypeError(
            "include_reference_catalogs must be a bool, "
            f"got {include_reference_catalogs!r}"
        )
    min_tpm = _validate_nonnegative_threshold("min_expressed_tpm", min_expressed_tpm)
    norm_species = _normalize_species(species)
    resolved_source = _validate_expression_source(
        expression_source, default=_infer_default_expression_source(expression)
    )

    tpms = _extract_gene_tpm_map(expression, CYTOSOLIC_PEPTIDASE_GENES, species=norm_species)
    gene_status = _classify_gene_statuses(tpms, min_expressed_tpm=min_tpm)
    (
        selected,
        omitted,
        unmodeled,
        evidence_types,
        activation_required,
        quantitative_gaps,
    ) = _select_cleavage_panel_models(
        genes=CYTOSOLIC_PEPTIDASE_GENES,
        specs=CYTOSOLIC_PEPTIDASE_MODEL_SPECS,
        gene_status=gene_status,
        norm_species=norm_species,
        include_unmeasured=include_unmeasured,
        include_motif_rules=include_motif_rules,
        include_reference_catalogs=include_reference_catalogs,
    )

    is_human = norm_species == "homo_sapiens"
    caveats: list[str] = [_MRNA_ACTIVATION_CAVEAT]
    if resolved_source in ("bulk_tumor", "cohort_proxy"):
        caveats.append(_BULK_ADMIXTURE_CYTOSOLIC_CAVEAT)
    if not is_human:
        caveats.append(
            "Curated cytosolic peptidase models in mhctools are human-curated; "
            f"omitted for host species {norm_species!r}."
        )
    if activation_required:
        caveats.append(
            "Selected activation-gated motif rule(s) "
            f"({', '.join(activation_required)}) remain unassessed in "
            "mhctools.predict_cleavage() unless the caller explicitly supplies "
            "enzyme_states; mRNA expression never fabricates active enzyme state."
        )
    if unmodeled:
        caveats.append(
            "Expressed cytosolic peptidase gene(s) with no selected mhctools models "
            f"under current panel settings: {', '.join(sorted(unmodeled))}."
        )
    if quantitative_gaps:
        caveats.append(
            "Curated cytosolic peptidase models in mhctools currently provide binary "
            "motif rules and/or exact-substrate reference catalogs rather than "
            "quantitative cleavage rates."
        )

    return CytosolicPeptidasePanelPlan(
        species=norm_species,
        expression_source=resolved_source,
        min_expressed_tpm=min_tpm,
        gene_tpm=MappingProxyType(tpms),
        gene_status=MappingProxyType(gene_status),
        selected_models=selected,
        omitted_models=MappingProxyType(omitted),
        unmodeled_expressed_genes=MappingProxyType(unmodeled),
        evidence_types=MappingProxyType(evidence_types),
        caveats=tuple(caveats),
        activation_required_models=activation_required,
        quantitative_gap_genes=MappingProxyType(quantitative_gaps),
    )


@dataclass(frozen=True, slots=True)
class SampleAPMProfile:
    """Combined sample antigen-processing machinery (APM) conditioning state."""

    proteasome: ProteasomeState
    er_trimming: ERTrimmingState
    endolysosomal: EndolysosomalPanelPlan
    cytosolic: CytosolicPeptidasePanelPlan | None = None

    def annotate_cleavage_table(self, sites: pd.DataFrame) -> pd.DataFrame:
        """Attach sample RNA provenance across both endolysosomal and cytosolic panels.

        Parameters
        ----------
        sites : pandas.DataFrame
            Site table returned by :func:`topiary.from_cleavage_results`.

        Returns
        -------
        pandas.DataFrame
            Copy of *sites* with ``apm_gene``, ``apm_gene_tpm``,
            ``apm_gene_status``, ``apm_expression_source``,
            ``apm_evidence_type``, ``apm_requires_activation``, and
            ``apm_rna_activity_reliability`` columns.
        """
        model_to_gene = dict(_MODEL_TO_ENDOLYSOSOMAL_GENE)
        model_evidence = dict(_ENDOLYSOSOMAL_MODEL_EVIDENCE_TYPES)
        gene_tpm = dict(self.endolysosomal.gene_tpm)
        gene_status = dict(self.endolysosomal.gene_status)
        model_sources: dict[str, str] = {
            m: self.endolysosomal.expression_source
            for m in _MODEL_TO_ENDOLYSOSOMAL_GENE
        }
        if self.cytosolic is not None:
            model_to_gene.update(_MODEL_TO_CYTOSOLIC_GENE)
            model_evidence.update(_CYTOSOLIC_MODEL_EVIDENCE_TYPES)
            gene_tpm.update(self.cytosolic.gene_tpm)
            gene_status.update(self.cytosolic.gene_status)
            for m in _MODEL_TO_CYTOSOLIC_GENE:
                model_sources[m] = self.cytosolic.expression_source
        return _annotate_panel_cleavage_table(
            sites,
            model_to_gene=model_to_gene,
            model_evidence_types=model_evidence,
            gene_tpm=gene_tpm,
            gene_status=gene_status,
            expression_source=self.endolysosomal.expression_source,
            model_expression_source=model_sources,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary across proteasome, ER, endolysosomal, and cytosolic stages."""
        return {
            "proteasome": self.proteasome.to_dict(),
            "er_trimming": self.er_trimming.to_dict(),
            "endolysosomal": self.endolysosomal.to_dict(),
            "cytosolic": None if self.cytosolic is None else self.cytosolic.to_dict(),
        }


def build_sample_apm_profile(
    expression=None,
    *,
    immunoproteasome_weight: float | None = None,
    proteasome_regime: str | None = None,
    erap2_null: bool | None = None,
    erap1_allotypes: Iterable[str] | str | None = None,
    min_expressed_tpm: float = 1.0,
    include_unmeasured_endolysosomal: bool = False,
    include_unmeasured_cytosolic: bool = False,
    include_motif_and_reference: bool = True,
    include_motif_rules: bool | None = None,
    include_reference_catalogs: bool | None = None,
    itcell_minutes: int = 240,
    lgmn_ph_scope: str = "both",
    expression_source: str | None = None,
    species: str = "human",
) -> SampleAPMProfile:
    """Build a unified :class:`SampleAPMProfile` across proteasome, ERAP, endolysosomal, and cytosolic enzymes.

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
    erap1_allotypes : str or iterable of str, optional
        Optional ``ERAP1`` coding allotype or variant annotations (for example
        ``("K528R", "Q730E")`` or ``"Hap10"``).
    min_expressed_tpm : float, default 1.0
        Minimum TPM threshold for enzyme expression calls.
    include_unmeasured_endolysosomal : bool, default False
        Whether to keep endolysosomal models whose gene is unmeasured.
    include_unmeasured_cytosolic : bool, default False
        Whether to keep cytosolic peptidase models whose gene is unmeasured.
    include_motif_and_reference : bool, default True
        Whether to include motif/reference models alongside quantitative models.
    include_motif_rules : bool, optional
        Fine-grained override controlling ``motif_rule`` models across both
        endolysosomal and cytosolic panels.
    include_reference_catalogs : bool, optional
        Fine-grained override controlling ``substrate_reference`` catalogs
        across both endolysosomal and cytosolic panels.
    itcell_minutes : {15, 60, 240}, default 240
        Digestion timepoint for ``ITCellCleavage`` models.
    lgmn_ph_scope : {"both", "endosomal_ph6", "lysosomal_ph4"}, default "both"
        Compartment pH scope for legumain (``LGMN``) motif rules.
    expression_source : str, optional
        Provenance label (``"bulk_tumor"``, ``"deconvolved_tumor"``,
        ``"cell_type_specific"``, etc.).
    species : str, default "human"
        Host species name.

    Returns
    -------
    SampleAPMProfile
        Combined proteasome, ER trimming, endolysosomal, and cytosolic
        peptidase conditioning profile.
    """
    resolved_motif, resolved_ref = _resolve_motif_and_reference_flags(
        include_motif_and_reference=include_motif_and_reference,
        include_motif_rules=include_motif_rules,
        include_reference_catalogs=include_reference_catalogs,
    )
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
            erap1_allotypes=erap1_allotypes,
            min_expressed_tpm=min_expressed_tpm,
            expression_source=expression_source,
            species=species,
        ),
        endolysosomal=select_endolysosomal_panel(
            expression,
            min_expressed_tpm=min_expressed_tpm,
            include_unmeasured=include_unmeasured_endolysosomal,
            include_motif_rules=resolved_motif,
            include_reference_catalogs=resolved_ref,
            itcell_minutes=itcell_minutes,
            lgmn_ph_scope=lgmn_ph_scope,
            expression_source=expression_source,
            species=species,
        ),
        cytosolic=select_cytosolic_peptidase_panel(
            expression,
            min_expressed_tpm=min_expressed_tpm,
            include_unmeasured=include_unmeasured_cytosolic,
            include_motif_rules=resolved_motif,
            include_reference_catalogs=resolved_ref,
            expression_source=expression_source,
            species=species,
        ),
    )
