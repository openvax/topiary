"""Broad MHC allele panels, public cell-line genotypes, tsarina delegation, and class routing (#956, #969).

Provides composable, ``mhcgnomes``-canonicalized allele sets for whole-proteome
scans spanning:

- **Tsarina population panels** (delegating to :mod:`tsarina.alleles` and
  :mod:`tsarina.regions` when installed, with identical static fallbacks):
  ``tsarina:iedb27_ab`` (27), ``tsarina:iedb36_abc`` (36),
  ``tsarina:global44_abc`` (44), ``tsarina:global48_abc`` (48),
  ``tsarina:global51_abc_ssa`` (51), ``tsarina:global51_abc`` (51),
  ``tsarina:global53_abc`` (53), ``tsarina:global54_abc`` (54), and
  ``tsarina-all`` (the 64-allele union of all Tsarina panels and regional
  frequency tables).
- **Top-100 global HLA Class I** (``global100-class1`` / ``top100-hla-i``):
  100 globally most frequent 2-field HLA-A, HLA-B, and HLA-C alleles grounded
  in CIWD 3.0 (Hurley et al., *HLA* 2020), Sarkizova et al. HLA-C frequencies,
  and Tsarina's regional bone-marrow donor registries.
- **Global HLA Class II panels**: ``iedb27-class2`` (Greenbaum et al.,
  *Immunogenetics* 2011; 27-allele IEDB Class II reference set covering >99%
  global population across DRB1, DRB3/4/5, DQA1/DQB1, and DPA1/DPB1) and
  ``global50-class2`` (50 common global Class II alleles and heterodimers).
- **Public cell-line & strain MHC genotypes**: resolved dynamically via
  ``hitlist.mhc_genotypes`` (publicly typed cell lines such as ``HeLa``,
  ``A549``, ``A-375``, ``JY``, ``MCF-7``, ``THP-1``, ``HAP1``, ``HCT 116``,
  ``B16-F10``, plus inbred/transgenic strains via ``cell:<NAME>`` /
  ``strain:<NAME>``), with user-defined cohorts passed cleanly via config
  files (:func:`load_sample_genotypes_file`, ``--samples-file``).
- **Non-human reference panels**: ``mouse-c57bl6`` (C57BL/6 Class I + II),
  ``mouse-balbc`` (BALB/c Class I + II), ``dog-common`` (8 common canine
  DLA Class I alleles), and ``macaque-mamu`` (10 common rhesus macaque
  Mamu Class I alleles).
- **Dynamic frequency slicing & broad unions**: ``top<N>-class1``,
  ``top<N>-class2``, ``top<N>-hla``, ``broad-human-class1``
  (``global100-class1``), and ``broad-human`` (``global100-class1`` +
  ``iedb27-class2``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
import importlib
import json
import logging
from pathlib import Path
import re
from typing import Any, Literal

import mhcgnomes
import numpy as np
import pandas as pd

from ..alleles import (
    allele_gene_name,
    allele_species,
    canonical_allele_name,
    derive_mhc_class,
    parse_allele,
)
from ..ranking.kinds import stated_values

logger = logging.getLogger(__name__)

#: Global HLA Class I alleles ordered by published global frequency (CIWD 3.0 /
#: Sarkizova HLA-C / Tsarina regional bone-marrow donor registries).
#: Contains 100% of Tsarina's 64-allele union plus the next 36 most common
#: 2-field HLA-A/B/C alleles worldwide (exact 100 alleles).
GLOBAL100_CLASS1_FREQUENCIES: tuple[tuple[str, float, str], ...] = (
    ("HLA-A*02:01", 0.24065, "CIWD 3.0 / Tsarina"),
    ("HLA-A*01:01", 0.13343, "CIWD 3.0 / Tsarina"),
    ("HLA-C*07:01", 0.11948, "CIWD 3.0 / Tsarina"),
    ("HLA-A*03:01", 0.11852, "CIWD 3.0 / Tsarina"),
    ("HLA-C*07:02", 0.11093, "CIWD 3.0 / Tsarina"),
    ("HLA-C*04:01", 0.11062, "CIWD 3.0 / Tsarina"),
    ("HLA-B*07:02", 0.10205, "CIWD 3.0 / Tsarina"),
    ("HLA-A*24:02", 0.08948, "CIWD 3.0 / Tsarina"),
    ("HLA-C*06:02", 0.08771, "CIWD 3.0 / Tsarina"),
    ("HLA-B*08:01", 0.08462, "CIWD 3.0 / Tsarina"),
    ("HLA-B*44:02", 0.06295, "CIWD 3.0 / Tsarina"),
    ("HLA-A*11:01", 0.06098, "CIWD 3.0 / Tsarina"),
    ("HLA-C*03:04", 0.06076, "CIWD 3.0 / Tsarina"),
    ("HLA-C*05:01", 0.05600, "CIWD 3.0 / Tsarina"),
    ("HLA-C*12:03", 0.05491, "CIWD 3.0 / Tsarina"),
    ("HLA-B*51:01", 0.05432, "CIWD 3.0 / Tsarina"),
    ("HLA-B*35:01", 0.05270, "CIWD 3.0 / Tsarina"),
    ("HLA-B*15:01", 0.05000, "CIWD 3.0 / Tsarina"),
    ("HLA-B*18:01", 0.04534, "CIWD 3.0 / Tsarina"),
    ("HLA-C*02:02", 0.04280, "CIWD 3.0 / Tsarina"),
    ("HLA-B*44:03", 0.04280, "CIWD 3.0 / Tsarina"),
    ("HLA-C*03:03", 0.04240, "CIWD 3.0 / Tsarina"),
    ("HLA-B*40:01", 0.03957, "CIWD 3.0 / Tsarina"),
    ("HLA-C*01:02", 0.03512, "CIWD 3.0 / Tsarina"),
    ("HLA-A*26:01", 0.03350, "CIWD 3.0 / Tsarina"),
    ("HLA-A*68:01", 0.03338, "CIWD 3.0 / Tsarina"),
    ("HLA-A*32:01", 0.03200, "CIWD 3.0 / Tsarina"),
    ("HLA-B*57:01", 0.03130, "CIWD 3.0 / Tsarina"),
    ("HLA-A*33:03", 0.03100, "CIWD 3.0"),
    ("HLA-B*27:05", 0.02950, "CIWD 3.0 / Tsarina"),
    ("HLA-C*15:02", 0.02573, "CIWD 3.0 / Tsarina"),
    ("HLA-C*08:02", 0.02480, "CIWD 3.0 / Tsarina"),
    ("HLA-A*31:01", 0.02460, "CIWD 3.0 / Tsarina"),
    ("HLA-B*52:01", 0.02300, "CIWD 3.0"),
    ("HLA-C*16:01", 0.02240, "CIWD 3.0 / Tsarina"),
    ("HLA-B*13:02", 0.02200, "CIWD 3.0"),
    ("HLA-A*29:02", 0.02166, "CIWD 3.0 / Tsarina"),
    ("HLA-B*14:02", 0.02100, "CIWD 3.0"),
    ("HLA-A*23:01", 0.02100, "CIWD 3.0 / Tsarina"),
    ("HLA-C*04:03", 0.01900, "Sarkizova HLA-C / Tsarina"),
    ("HLA-B*38:01", 0.01800, "CIWD 3.0"),
    ("HLA-C*07:04", 0.01710, "CIWD 3.0 / Tsarina"),
    ("HLA-B*35:03", 0.01700, "CIWD 3.0"),
    ("HLA-B*39:01", 0.01700, "CIWD 3.0"),
    ("HLA-A*30:01", 0.01589, "CIWD 3.0 / Tsarina"),
    ("HLA-B*40:02", 0.01534, "CIWD 3.0 / Tsarina"),
    ("HLA-C*12:02", 0.01530, "CIWD 3.0 / Tsarina"),
    ("HLA-A*25:01", 0.01500, "CIWD 3.0"),
    ("HLA-B*13:01", 0.01400, "CIWD 3.0"),
    ("HLA-B*55:01", 0.01400, "CIWD 3.0"),
    ("HLA-C*14:02", 0.01380, "CIWD 3.0 / Tsarina"),
    ("HLA-C*17:01", 0.01273, "CIWD 3.0 / Tsarina"),
    ("HLA-B*58:01", 0.01224, "CIWD 3.0 / Tsarina"),
    ("HLA-B*37:01", 0.01200, "CIWD 3.0"),
    ("HLA-B*49:01", 0.01100, "CIWD 3.0"),
    ("HLA-A*02:07", 0.01050, "Tsarina regional / East Asia"),
    ("HLA-A*02:05", 0.00950, "CIWD 3.0"),
    ("HLA-B*42:01", 0.00950, "CIWD 3.0"),
    ("HLA-B*35:02", 0.00900, "CIWD 3.0"),
    ("HLA-B*54:01", 0.00900, "CIWD 3.0"),
    ("HLA-A*02:02", 0.00850, "CIWD 3.0"),
    ("HLA-B*45:01", 0.00850, "CIWD 3.0"),
    ("HLA-A*30:02", 0.00840, "CIWD 3.0 / Tsarina"),
    ("HLA-A*68:02", 0.00834, "CIWD 3.0 / Tsarina"),
    ("HLA-B*14:01", 0.00800, "CIWD 3.0"),
    ("HLA-B*48:01", 0.00800, "CIWD 3.0"),
    ("HLA-C*03:02", 0.00780, "CIWD 3.0 / Tsarina"),
    ("HLA-B*50:01", 0.00760, "Tsarina regional / MENA"),
    ("HLA-A*33:01", 0.00750, "CIWD 3.0 / Tsarina"),
    ("HLA-B*40:06", 0.00720, "Tsarina regional / South Asia"),
    ("HLA-B*53:01", 0.00700, "CIWD 3.0 / Tsarina"),
    ("HLA-B*41:01", 0.00700, "CIWD 3.0"),
    ("HLA-C*16:02", 0.00700, "CIWD 3.0"),
    ("HLA-B*15:10", 0.00650, "CIWD 3.0"),
    ("HLA-B*56:01", 0.00650, "CIWD 3.0"),
    ("HLA-B*15:03", 0.00620, "Tsarina regional / SSA"),
    ("HLA-A*34:02", 0.00600, "CIWD 3.0"),
    ("HLA-B*15:17", 0.00600, "CIWD 3.0"),
    ("HLA-A*02:06", 0.00569, "CIWD 3.0 / Tsarina"),
    ("HLA-A*66:01", 0.00550, "CIWD 3.0"),
    ("HLA-B*07:05", 0.00550, "CIWD 3.0"),
    ("HLA-B*15:18", 0.00550, "CIWD 3.0"),
    ("HLA-B*58:02", 0.00540, "Tsarina regional / SSA"),
    ("HLA-A*74:01", 0.00530, "Tsarina regional / SSA"),
    ("HLA-C*08:01", 0.00515, "CIWD 3.0 / Tsarina"),
    ("HLA-A*24:07", 0.00500, "CIWD 3.0"),
    ("HLA-C*18:01", 0.00500, "CIWD 3.0"),
    ("HLA-A*02:11", 0.00480, "Tsarina regional / South Asia"),
    ("HLA-B*57:03", 0.00470, "Tsarina regional / SSA"),
    ("HLA-B*81:01", 0.00460, "Tsarina regional / SSA"),
    ("HLA-A*36:01", 0.00450, "CIWD 3.0"),
    ("HLA-B*27:02", 0.00450, "CIWD 3.0"),
    ("HLA-B*39:06", 0.00450, "CIWD 3.0"),
    ("HLA-C*15:05", 0.00450, "CIWD 3.0"),
    ("HLA-A*34:01", 0.00400, "CIWD 3.0"),
    ("HLA-B*35:08", 0.00400, "CIWD 3.0"),
    ("HLA-B*15:02", 0.00261, "CIWD 3.0 / Tsarina"),
    ("HLA-B*46:01", 0.00215, "CIWD 3.0 / Tsarina"),
    ("HLA-A*02:03", 0.00174, "CIWD 3.0 / Tsarina"),
    ("HLA-C*14:03", 0.00067, "CIWD 3.0 / Tsarina"),
)

GLOBAL100_CLASS1_ALLELES: tuple[str, ...] = tuple(a for a, _, _ in GLOBAL100_CLASS1_FREQUENCIES)

#: Published IEDB 27-allele HLA Class II reference panel (Greenbaum et al.,
#: Immunogenetics 2011; >99% global population coverage across DR, DQ, DP).
IEDB27_CLASS2_ALLELES: tuple[str, ...] = (
    # DRB1 (11)
    "HLA-DRB1*01:01",
    "HLA-DRB1*03:01",
    "HLA-DRB1*04:01",
    "HLA-DRB1*04:05",
    "HLA-DRB1*07:01",
    "HLA-DRB1*08:02",
    "HLA-DRB1*09:01",
    "HLA-DRB1*11:01",
    "HLA-DRB1*12:01",
    "HLA-DRB1*13:02",
    "HLA-DRB1*15:01",
    # DRB3/4/5 (4)
    "HLA-DRB3*01:01",
    "HLA-DRB3*02:02",
    "HLA-DRB4*01:01",
    "HLA-DRB5*01:01",
    # DQA1/DQB1 heterodimers (6)
    "HLA-DQA1*01:01/DQB1*05:01",
    "HLA-DQA1*01:02/DQB1*06:02",
    "HLA-DQA1*03:01/DQB1*03:02",
    "HLA-DQA1*04:01/DQB1*04:02",
    "HLA-DQA1*05:01/DQB1*02:01",
    "HLA-DQA1*05:01/DQB1*03:01",
    # DPA1/DPB1 heterodimers (6)
    "HLA-DPA1*01:03/DPB1*04:01",
    "HLA-DPA1*01:03/DPB1*02:01",
    "HLA-DPA1*02:01/DPB1*01:01",
    "HLA-DPA1*02:01/DPB1*05:01",
    "HLA-DPA1*03:01/DPB1*04:02",
    "HLA-DPA1*02:01/DPB1*14:01",
)

#: Extended 50-allele global HLA Class II panel (IEDB-27 + 23 common global DR/DQ/DP).
GLOBAL50_CLASS2_ALLELES: tuple[str, ...] = IEDB27_CLASS2_ALLELES + (
    "HLA-DRB1*01:02",
    "HLA-DRB1*01:03",
    "HLA-DRB1*04:02",
    "HLA-DRB1*04:03",
    "HLA-DRB1*04:04",
    "HLA-DRB1*04:07",
    "HLA-DRB1*08:01",
    "HLA-DRB1*08:03",
    "HLA-DRB1*10:01",
    "HLA-DRB1*11:04",
    "HLA-DRB1*12:02",
    "HLA-DRB1*13:01",
    "HLA-DRB1*13:03",
    "HLA-DRB1*14:01",
    "HLA-DRB1*14:54",
    "HLA-DRB1*15:02",
    "HLA-DRB1*15:03",
    "HLA-DRB1*16:01",
    "HLA-DQA1*01:02/DQB1*05:02",
    "HLA-DQA1*01:03/DQB1*06:03",
    "HLA-DQA1*02:01/DQB1*02:02",
    "HLA-DQA1*03:01/DQB1*03:01",
    "HLA-DPA1*01:03/DPB1*03:01",
)

#: Standard non-human laboratory and translational MHC allele panels (all canonicalized via mhcgnomes).
MOUSE_C57BL6_ALLELES: tuple[str, ...] = (
    "H2-K*b",
    "H2-D*b",
    "H2-AA*b/AB*b",
)

MOUSE_BALBC_ALLELES: tuple[str, ...] = (
    "H2-K*d",
    "H2-D*d",
    "H2-L*d",
    "H2-AA*d/AB*d",
    "H2-EA*d/EB*d",
)

DOG_COMMON_ALLELES: tuple[str, ...] = (
    "DLA-88*508:01",
    "DLA-88*001:01",
    "DLA-88*004:01",
    "DLA-88*006:01",
    "DLA-88*012:01",
    "DLA-88*034:01",
    "DLA-88*501:01",
    "DLA-12*001:01",
)

MACAQUE_MAMU_ALLELES: tuple[str, ...] = (
    "Mamu-A1*001:01",
    "Mamu-A1*002:01",
    "Mamu-A1*004:01",
    "Mamu-A1*007:01",
    "Mamu-A1*011:01",
    "Mamu-A1*026:01",
    "Mamu-B*001:01",
    "Mamu-B*008:01",
    "Mamu-B*017:01",
    "Mamu-B*029:01",
)

# Static fallback for Tsarina's permissive union when tsarina is not installed.
_TSARINA_ALL_FALLBACK: tuple[str, ...] = tuple(
    a for a, _, src in GLOBAL100_CLASS1_FREQUENCIES if "Tsarina" in src
)

_TSARINA_GLOBAL54_FALLBACK: tuple[str, ...] = tuple(
    a
    for a, _, src in GLOBAL100_CLASS1_FREQUENCIES
    if "CIWD 3.0 / Tsarina" in src or "Sarkizova HLA-C / Tsarina" in src
)


@dataclass(frozen=True)
class AlleleClassification:
    """``mhcgnomes``-derived species, MHC class, and gene classification for one allele."""

    allele: str
    species_latin: str | None
    mhc_prefix: str | None
    mhc_class: str | None
    mhc_gene: str | None
    is_human: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_alleles_for_planning(
    alleles: Sequence[str],
) -> tuple[AlleleClassification, ...]:
    """Classify canonical MHC alleles by species, MHC class, and gene via ``mhcgnomes``.

    Never inspects string prefixes directly — delegates species compatibility
    to ``mhcgnomes.Species.get("Homo sapiens").compatible_with(...)``, gene
    parsing to :func:`topiary.allele_gene_name`, and class parsing to
    :func:`topiary.derive_mhc_class`.
    """
    if not alleles:
        return ()
    dedup = list(dict.fromkeys(canonical_allele_name(str(a)) for a in alleles if str(a).strip()))
    classes = derive_mhc_class(pd.Series(dedup)).tolist()
    human_species = mhcgnomes.Species.get("Homo sapiens")
    out: list[AlleleClassification] = []
    for allele, cls in zip(dedup, classes, strict=True):
        sp = allele_species(allele)
        latin = getattr(sp, "latin_name", None) if sp is not None else None
        prefix = getattr(sp, "prefix", None) if sp is not None else None
        is_human = bool(
            sp is not None
            and human_species is not None
            and human_species.compatible_with(sp)
        )
        gene = allele_gene_name(allele)
        out.append(
            AlleleClassification(
                allele=allele,
                species_latin=latin,
                mhc_prefix=prefix,
                mhc_class=cls if cls in ("I", "II") else None,
                mhc_gene=gene,
                is_human=is_human,
            )
        )
    return tuple(out)


@dataclass(frozen=True)
class CellLineProfile:
    """Resolved HLA genotype, expression availability, and Hitlist MS study summary for a cell line."""

    name: str
    alleles: tuple[str, ...]
    class1_alleles: tuple[str, ...]
    class2_alleles: tuple[str, ...]
    other_alleles: tuple[str, ...]
    species: str
    kind: str = "cell_line"
    mhc_null_class_i: bool = False
    low_endogenous_class_i: bool = False
    endogenous_mhc_ko: bool = False
    engineered_host: str = ""
    transfected_alleles: tuple[str, ...] = ()
    genotype_source: str = "topiary"
    evidence_reference: str = ""
    expression_source: str | None = None
    expression_detail: str = ""
    hitlist_ms_studies: int = 0
    hitlist_dia_studies: int = 0
    hitlist_dia_pmids: tuple[str, ...] = ()
    hitlist_proteomics_accessions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _try_import_hitlist_genotypes() -> Any | None:
    try:
        return importlib.import_module("hitlist.mhc_genotypes")
    except ImportError:
        return None


def _try_import_hitlist_line_expression() -> Any | None:
    try:
        return importlib.import_module("hitlist.line_expression")
    except ImportError:
        return None


def _try_import_hitlist_bulk_proteomics() -> Any | None:
    try:
        return importlib.import_module("hitlist.bulk_proteomics")
    except ImportError:
        return None


def _normalize_cell_line_lookup_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).strip().lower())


def _canonicalize_allele_tuple(raw_alleles: Iterable[str]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in raw_alleles:
        text = str(raw).strip()
        if not text:
            continue
        try:
            canon = canonical_allele_name(text)
        except Exception:
            continue
        if canon not in seen:
            seen.add(canon)
            out.append(canon)
    return tuple(out)


def _profile_from_hitlist_match(hit: Any, fallback_name: str) -> CellLineProfile:
    canon_alleles = _canonicalize_allele_tuple(getattr(hit, "alleles", ()) or ())
    c1, c2, other = split_alleles_by_mhc_class(canon_alleles)
    sp = str(
        getattr(hit, "host_species", None)
        or getattr(hit, "mhc_species", None)
        or "Homo sapiens"
    )
    return CellLineProfile(
        name=str(getattr(hit, "name", fallback_name)),
        alleles=canon_alleles,
        class1_alleles=c1,
        class2_alleles=c2,
        other_alleles=other,
        species=sp,
        kind=str(getattr(hit, "kind", "cell_line") or "cell_line"),
        mhc_null_class_i=bool(getattr(hit, "mhc_null_class_i", False)),
        low_endogenous_class_i=bool(getattr(hit, "low_endogenous_class_i", False)),
        endogenous_mhc_ko=bool(getattr(hit, "endogenous_mhc_ko", False)),
        genotype_source="hitlist.mhc_genotypes",
        evidence_reference=str(getattr(hit, "evidence_reference", "") or ""),
    )


def _lookup_registry_null_host(mg: Any, raw: str) -> CellLineProfile | None:
    """Resolve MHC-null host lines (such as K562) present in hitlist's registry with empty allele lists."""
    try:
        reg = mg.load_reference_mhc_genotypes()
    except Exception as exc:
        logger.debug("Could not load hitlist reference MHC genotypes registry: %s", exc)
        return None
    cl_map = reg.get("cell_lines")
    if not isinstance(cl_map, Mapping):
        return None
    target_norm = _normalize_cell_line_lookup_key(raw)
    for entry_name, entry in cl_map.items():
        if not isinstance(entry, Mapping):
            continue
        names = [str(entry_name), *(str(s) for s in (entry.get("synonyms") or ()))]
        if any(_normalize_cell_line_lookup_key(n) == target_norm for n in names):
            c1 = _canonicalize_allele_tuple(entry.get("class_i_alleles") or ())
            c2 = _canonicalize_allele_tuple(entry.get("class_ii_alleles") or ())
            all_als = tuple(dict.fromkeys([*c1, *c2]))
            sp = str(entry.get("species") or "Homo sapiens")
            return CellLineProfile(
                name=str(entry_name),
                alleles=all_als,
                class1_alleles=c1,
                class2_alleles=c2,
                other_alleles=(),
                species=sp,
                kind="cell_line",
                mhc_null_class_i=bool(entry.get("mhc_null_class_i", False)),
                low_endogenous_class_i=bool(entry.get("low_endogenous_class_i", False)),
                endogenous_mhc_ko=bool(entry.get("endogenous_mhc_ko", False)),
                genotype_source="hitlist.mhc_genotypes",
                evidence_reference=str(entry.get("evidence_reference") or ""),
            )
    return None


def _parse_engineered_construct(
    raw: str,
    mg: Any,
) -> CellLineProfile | None:
    """Resolve mono-allelic ``<host>.<allele>`` constructs such as ``C1R.A*02:01`` or ``721.221.A*02:01``."""
    if "." not in raw:
        return None
    dot_positions = [idx for idx, ch in enumerate(raw) if ch == "."]
    # Try rightmost split first so dotted host names like "721.221.A*02:01" split at "721.221" / "A*02:01".
    for pos in reversed(dot_positions):
        host_part = raw[:pos].strip()
        allele_part = raw[pos + 1 :].strip()
        if not host_part or not allele_part:
            continue
        parsed_al = None
        for cand_al in (allele_part, f"HLA-{allele_part}"):
            try:
                parsed = parse_allele(cand_al)
                if parsed is not None:
                    parsed_al = canonical_allele_name(cand_al)
                    break
            except Exception:
                continue
        if parsed_al is None:
            continue
        try:
            host_prof = _resolve_host_profile(host_part, mg, allow_low_endogenous=True)
        except ValueError:
            continue
        if host_prof is None:
            continue
        c1, c2, other = split_alleles_by_mhc_class((parsed_al,))
        return CellLineProfile(
            name=f"{host_prof.name}.{allele_part}",
            alleles=(parsed_al,),
            class1_alleles=c1,
            class2_alleles=c2,
            other_alleles=other,
            species=host_prof.species,
            kind="engineered_cell_line",
            mhc_null_class_i=host_prof.mhc_null_class_i,
            low_endogenous_class_i=host_prof.low_endogenous_class_i,
            endogenous_mhc_ko=host_prof.endogenous_mhc_ko,
            engineered_host=host_prof.name,
            transfected_alleles=(parsed_al,),
            genotype_source=f"engineered:{host_prof.genotype_source}",
            evidence_reference=(
                f"Engineered {host_prof.name} transfectant expressing {parsed_al}. "
                f"{host_prof.evidence_reference}".strip()
            ),
        )
    return None


def _resolve_host_profile(
    raw: str,
    mg: Any,
    *,
    allow_low_endogenous: bool,
) -> CellLineProfile | None:
    hit = mg.lookup_cell_line_genotype(raw)
    if hit is None and allow_low_endogenous:
        try:
            hit = mg.lookup_cell_line_genotype(raw, allow_low_endogenous=True)
        except TypeError:
            hit = None
    if hit is None:
        hit = mg.lookup_strain_genotype(raw)
    if hit is not None:
        return _profile_from_hitlist_match(hit, raw)
    if allow_low_endogenous:
        return _lookup_registry_null_host(mg, raw)
    return None


def resolve_cell_line_profile(
    name: str,
    *,
    allow_low_endogenous: bool = True,
) -> CellLineProfile:
    """Resolve a public cell line, engineered construct, or inbred strain via ``hitlist.mhc_genotypes``.

    Consults ``hitlist.mhc_genotypes`` for curated human and murine cell lines
    (including ``HeLa``, ``A549``, ``A-375``, ``JY``, ``MCF-7``, ``THP-1``,
    ``HAP1``, ``HCT 116``, ``Expi293F``, ``B16-F10``, ``EL-4``), inbred and
    transgenic strains (``C57BL/6``, ``BALB/c``), low-endogenous or MHC-null
    hosts (``C1R``, ``K562``, ``721.221`` when *allow_low_endogenous* is
    ``True``), and mono-allelic engineered constructs in ``<host>.<allele>``
    form (for example ``C1R.A*02:01``, ``K562.B*07:02``, ``721.221.A*02:01``).
    For unlisted lines, supply explicit ``alleles=`` / ``allele_sets=`` or
    ``--samples-file`` (:func:`load_sample_genotypes_file`).
    """
    raw = str(name).strip()
    if not raw:
        raise ValueError("Cell line name must be non-empty.")

    mg = _try_import_hitlist_genotypes()
    if mg is None:
        raise ValueError(
            f"Cannot look up public cell-line MHC genotype for {name!r} because "
            "'hitlist' is not installed. Install 'hitlist' for public cell-line "
            "genotypes, or pass explicit --alleles / --samples-file / allele_sets={...}."
        )

    prof = _resolve_host_profile(raw, mg, allow_low_endogenous=allow_low_endogenous)
    if prof is not None:
        # The exon-only legacy call was superseded by full-length typing
        # (pirl-unc/hitlist#1872, Bowen-James et al. 2025, Figure 3).
        # Leave other lines and explicitly supplied genotypes untouched.
        if _normalize_cell_line_lookup_key(prof.name) == "colo829" and "HLA-C*07:06" in prof.class1_alleles:
            raise ValueError(
                "Stale COLO 829 genotype in the installed Hitlist catalog (HLA-C*07:06). "
                "Use the corrected Hitlist catalog (pirl-unc/hitlist#1872) or supply "
                "a verified genotype via --samples-file instead of --cell-lines."
            )
        return prof

    engineered = _parse_engineered_construct(raw, mg)
    if engineered is not None:
        return engineered

    known_names: set[str] = set()
    try:
        reg = mg.load_reference_mhc_genotypes()
        for section in ("cell_lines", "strains"):
            entries = reg.get(section, ())
            if isinstance(entries, Mapping):
                known_names.update(str(k) for k in entries)
            else:
                for entry in entries:
                    entry_name = entry.get("name") if isinstance(entry, dict) else str(entry)
                    if entry_name:
                        known_names.add(str(entry_name))
    except Exception as exc:
        logger.debug("Could not enumerate hitlist reference cell lines: %s", exc)
    known_preview = sorted(known_names, key=str.lower)
    raise ValueError(
        f"Unknown public cell line or strain {name!r}; known lines ({len(known_preview)}): "
        f"{', '.join(known_preview[:15])}{'...' if len(known_preview) > 15 else ''}. "
        "Supply explicit --alleles or a --samples-file config for unlisted lines."
    )


def list_cell_lines(*, include_strains: bool = False) -> dict[str, CellLineProfile]:
    """Return all public cell lines (and optionally strains) with known MHC genotypes from ``hitlist``."""
    profiles: dict[str, CellLineProfile] = {}
    mg = _try_import_hitlist_genotypes()
    if mg is None:
        return profiles
    try:
        reg = mg.load_reference_mhc_genotypes()
        cl_entries = reg.get("cell_lines", ())
        cl_names = list(cl_entries.keys()) if isinstance(cl_entries, Mapping) else [
            entry.get("name") if isinstance(entry, dict) else str(entry) for entry in cl_entries
        ]
        for entry_name in cl_names:
            if not entry_name:
                continue
            prof = _resolve_host_profile(str(entry_name), mg, allow_low_endogenous=True)
            if prof is not None and (prof.alleles or prof.mhc_null_class_i or prof.low_endogenous_class_i):
                profiles[prof.name] = prof
        if include_strains:
            st_entries = reg.get("strains", ())
            st_names = list(st_entries.keys()) if isinstance(st_entries, Mapping) else [
                entry.get("name") if isinstance(entry, dict) else str(entry) for entry in st_entries
            ]
            for entry_name in st_names:
                if not entry_name:
                    continue
                hit = mg.lookup_strain_genotype(str(entry_name))
                if hit is None:
                    continue
                prof = _profile_from_hitlist_match(hit, str(entry_name))
                if prof.alleles and prof.name not in profiles:
                    profiles[prof.name] = prof
    except Exception as exc:
        logger.debug("Could not list cell lines from hitlist: %s", exc)
    return dict(sorted(profiles.items(), key=lambda kv: kv[0].lower()))


def load_sample_genotypes_file(path: str | Path) -> dict[str, tuple[str, ...]]:
    """Load custom sample or cell-line MHC genotypes from a YAML, JSON, or TSV/CSV config file (#969).

    Supports three simple formats:

    - **YAML / JSON mapping**::

        {
          "sample_1": ["HLA-A*01:01", "HLA-B*08:01"],
          "sample_2": {"alleles": ["HLA-A*02:01", "HLA-B*07:02"]}
        }

      (Optionally wrapped under a top-level ``samples`` or ``cell_lines`` key.)
    - **Wide TSV / CSV** with columns ``sample_name`` (or ``sample`` / ``cell_line``)
      and ``alleles`` (comma-, semicolon-, or whitespace-separated).
    - **Long TSV / CSV** with columns ``sample_name`` (or ``sample`` / ``cell_line``)
      and ``allele`` (one allele per row).

    All alleles are canonicalized via ``mhcgnomes``.
    """
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Sample genotypes file not found: {p}")

    suffix = p.suffix.lower()
    raw_map: dict[str, list[str]] = {}

    if suffix in (".yaml", ".yml", ".json"):
        if suffix == ".json":
            payload = json.loads(p.read_text(encoding="utf-8"))
        else:
            import yaml

            payload = yaml.safe_load(p.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError(
                f"Sample genotypes config {p} must contain a mapping of sample_name -> alleles."
            )
        if len(payload) == 1 and next(iter(payload)) in ("samples", "cell_lines", "allele_sets"):
            inner = next(iter(payload.values()))
            if not isinstance(inner, Mapping):
                raise ValueError(f"Top-level key in {p} must map sample names to alleles.")
            payload = inner
        for raw_name, raw_val in payload.items():
            sname = str(raw_name).strip()
            if not sname:
                continue
            if isinstance(raw_val, Mapping):
                al_items = raw_val.get("alleles") or raw_val.get("mhc_alleles") or raw_val.get("hla_alleles") or ()
            elif isinstance(raw_val, str):
                al_items = [tok for tok in re.split(r"[,;\s]+", raw_val) if tok.strip()]
            elif isinstance(raw_val, Iterable):
                al_items = list(raw_val)
            else:
                raise ValueError(
                    f"Unsupported allele entry for sample {sname!r} in {p}: {raw_val!r}."
                )
            raw_map[sname] = [str(a).strip() for a in al_items if str(a).strip()]
    else:
        sep = "," if suffix == ".csv" else "\t"
        df = pd.read_csv(p, sep=sep)
        sample_col = next(
            (c for c in ("sample_name", "sample", "cell_line", "name", "id") if c in df.columns),
            None,
        )
        if sample_col is None:
            raise ValueError(
                f"Tabular sample genotypes file {p} must contain a 'sample_name' "
                f"(or 'sample' / 'cell_line') column; found {list(df.columns)}."
            )
        if "alleles" in df.columns:
            for sname, raw_als in zip(df[sample_col].tolist(), df["alleles"].tolist(), strict=True):
                s_clean = str(sname or "").strip()
                if not s_clean or pd.isna(raw_als):
                    continue
                toks = [t.strip() for t in re.split(r"[,;\s]+", str(raw_als)) if t.strip()]
                raw_map.setdefault(s_clean, []).extend(toks)
        elif "allele" in df.columns:
            for sname, raw_al in zip(df[sample_col].tolist(), df["allele"].tolist(), strict=True):
                s_clean = str(sname or "").strip()
                if not s_clean or pd.isna(raw_al):
                    continue
                al_clean = str(raw_al).strip()
                if al_clean:
                    raw_map.setdefault(s_clean, []).append(al_clean)
        else:
            raise ValueError(
                f"Tabular sample genotypes file {p} must contain an 'alleles' or 'allele' column; "
                f"found {list(df.columns)}."
            )

    if not raw_map:
        raise ValueError(f"Sample genotypes file {p} did not define any samples with alleles.")

    result: dict[str, tuple[str, ...]] = {}
    for sname, als in raw_map.items():
        canon = tuple(dict.fromkeys(canonical_allele_name(a) for a in als))
        if not canon:
            raise ValueError(f"Sample {sname!r} in {p} has no valid MHC alleles.")
        result[sname] = canon
    return result


def _expression_lookup_host(cell_line: str) -> tuple[str, str | None]:
    """Return ``(lookup_name, engineered_host_or_none)`` so engineered lines inherit host expression."""
    raw = str(cell_line).strip()
    if "." not in raw:
        return raw, None
    mg = _try_import_hitlist_genotypes()
    if mg is None:
        return raw, None
    eng = _parse_engineered_construct(raw, mg)
    if eng is not None and eng.engineered_host:
        return eng.engineered_host, eng.engineered_host
    return raw, None


def load_cell_line_expression(
    cell_line: str,
    *,
    granularity: Literal["gene", "transcript"] = "gene",
) -> tuple[dict[str, float] | None, dict[str, Any]]:
    """Load reference gene-level or transcript-level linear TPM for *cell_line*.

    Filters ``hitlist.line_expression`` strictly by *granularity* so gene-level
    and isoform-level transcript TPM are never mixed in a median aggregation.
    Engineered constructs (for example ``C1R.A*02:01``) inherit their host line's
    reference expression with explicit ``expression_host`` provenance.

    Parameters
    ----------
    cell_line : str
        Public cell-line name or engineered ``<host>.<allele>`` construct.
    granularity : {"gene", "transcript"}, default "gene"
        ``"gene"`` loads Ensembl gene-level linear TPM (checking
        ``hitlist.line_expression`` tiers 1–3, then cached ``oncoref`` HPA/CCLE).
        ``"transcript"`` loads isoform-level transcript linear TPM strictly from
        ``hitlist.line_expression`` (for ``peptide_tpm`` and translation-weighted
        protein synthesis rates).

    Returns
    -------
    tuple of (dict[str, float] | None, dict[str, Any])
        Mapping from Ensembl ``gene_id`` (or ``transcript_id``) to linear TPM,
        plus provenance metadata. Returns ``(None, meta)`` when unavailable.
    """
    raw = str(cell_line).strip()
    return load_cell_line_expression_batch([raw], granularity=granularity)[raw][granularity]


def load_cell_line_expression_batch(
    cell_lines: Sequence[str],
    *,
    granularity: Literal["gene", "transcript"] | None = None,
) -> dict[str, dict[str, tuple[dict[str, float] | None, dict[str, Any]]]]:
    """Read reference RNA once for a cohort, keeping gene and transcript TPM separate.

    Parameters
    ----------
    cell_lines : sequence of str
        Cell lines or engineered constructs. Constructs share their host's
        expression key and retain their own provenance.
    granularity : {"gene", "transcript"} or None
        Request one level or both (the default). Only missing gene profiles
        can fall back to the cached OncoRef HPA table.

    Returns
    -------
    dict
        Requested name to level to the same (TPM mapping, metadata) pair as
        :func:`load_cell_line_expression`. Missing profiles have a None mapping.
        An empty request returns an empty dictionary without reading any data.
    """
    if granularity not in (None, "gene", "transcript"):
        raise ValueError(f"granularity must be 'gene' or 'transcript', got {granularity!r}.")
    levels = (granularity,) if granularity else ("gene", "transcript")
    names = dict.fromkeys(str(name).strip() for name in cell_lines)
    if not names:
        return {}
    hosts = {name: _expression_lookup_host(name) for name in names}
    anchors: dict[str, Any] = {}
    profiles: dict[tuple[str, str], dict[str, float]] = {}
    le = _try_import_hitlist_line_expression()
    if le is not None:
        for lookup in dict.fromkeys(host for host, _ in hosts.values()):
            if not lookup:
                continue
            try:
                anchor = le.resolve_sample_expression_anchor(lookup)
            except Exception as exc:
                logger.warning("Hitlist expression anchor lookup failed for %r: %s", lookup, exc)
                continue
            if int(getattr(anchor, "expression_match_tier", 6) or 6) <= 3 and getattr(anchor, "expression_key", None):
                anchors[lookup] = anchor

        keys = list(dict.fromkeys(str(a.expression_key) for a in anchors.values()))
        if keys:
            columns = ["line_key", "granularity", *(f"{level}_id" for level in levels), "tpm"]
            try:
                rows = le.load_line_expression(line_key=keys, granularity=granularity, columns=columns)
            except Exception as exc:
                logger.warning("Hitlist expression load failed for %d keys: %s", len(keys), exc)
                rows = None
            if rows is not None and not rows.empty:
                for level in levels:
                    id_col = f"{level}_id"
                    if id_col not in rows:
                        continue
                    selected = rows.loc[rows["granularity"].eq(level), ["line_key", id_col, "tpm"]]
                    selected["tpm"] = pd.to_numeric(selected["tpm"], errors="coerce")
                    selected = selected.loc[selected["tpm"].notna() & stated_values(selected[id_col])]
                    medians = selected.groupby(["line_key", id_col], sort=False)["tpm"].median()
                    for key, values in medians.groupby(level=0, sort=False):
                        profiles[str(key), level] = values.droplevel(0).astype(float).to_dict()
                del rows

    missing_genes = {
        _normalize_cell_line_lookup_key(lookup)
        for lookup, _ in hosts.values()
        if lookup and "gene" in levels
        and (str(getattr(anchors.get(lookup), "expression_key", "")), "gene") not in profiles
    }
    hpa = _cached_hpa_profiles(missing_genes) if missing_genes else {}
    result: dict[str, dict[str, tuple[dict[str, float] | None, dict[str, Any]]]] = {}
    for raw, (lookup, host) in hosts.items():
        result[raw] = {}
        anchor = anchors.get(lookup)
        key = str(getattr(anchor, "expression_key", ""))
        for level in levels:
            meta: dict[str, Any] = {"source": None, "granularity": level}
            if not raw:
                result[raw][level] = None, {**meta, "reason": "empty cell_line name"}
                continue
            meta["cell_line_requested"] = raw
            values_map = profiles.get((key, level))
            if values_map:
                meta.update(
                    source="hitlist.line_expression",
                    expression_key=key,
                    expression_backend=str(getattr(anchor, "expression_backend", "")),
                    expression_match_tier=int(getattr(anchor, "expression_match_tier", 6)),
                )
            elif level == "transcript":
                meta["reason"] = f"No transcript-level RNA expression found in hitlist.line_expression for {raw!r}."
            else:
                fallback = hpa.get(_normalize_cell_line_lookup_key(lookup))
                if fallback and fallback[1]:
                    matched, values_map = fallback
                    meta.update(source="oncoref:hpa_cell_line_rna", cell_line_matched=matched)
                else:
                    meta["reason"] = (
                        f"No reference cell-line RNA expression found in hitlist or cached oncoref HPA/CCLE "
                        f"for {raw!r}; pass --transcript-tpm or --gene-tpm to attach measured RNA expression."
                    )
            if values_map:
                meta[f"n_{level}s"] = len(values_map)
                meta["provenance"] = "cell_line_reference"
                if host is not None:
                    meta["expression_host"] = host
            result[raw][level] = values_map, meta
    return result


def _cached_hpa_profiles(targets: set[str]) -> dict[str, tuple[str, dict[str, float]]]:
    """Stream the optional OncoRef table once, preserving first-match line names."""
    profiles: dict[str, tuple[str, dict[str, float]]] = {}
    try:
        rd = importlib.import_module("oncoref.reference_data")
        if not rd.is_cached("hpa_cell_line_rna"):
            return {}
        for chunk in pd.read_csv(
            rd.local_path("hpa_cell_line_rna"), sep="\t",
            usecols=["Gene", "Cell line", "TPM"], chunksize=250_000,
        ):
            for line, sub in chunk.groupby("Cell line", sort=False):
                key = _normalize_cell_line_lookup_key(str(line))
                if key not in targets:
                    continue
                matched, gene_map = profiles.setdefault(key, (str(line), {}))
                if matched == line:
                    tpms = pd.to_numeric(sub["TPM"], errors="coerce")
                    gene_map.update(zip(sub["Gene"][tpms.notna()].astype(str), tpms.dropna().astype(float), strict=True))
    except Exception as exc:
        logger.warning("Cached OncoRef HPA/CCLE expression lookup failed: %s", exc)
        return {}
    return profiles


def load_cell_line_bulk_proteomics(
    cell_line: str,
    *,
    source: str | None = None,
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """Load reference steady-state bulk proteomics abundance for *cell_line* from ``hitlist.bulk_proteomics``.

    Aggregates CCLE and Bekker-Jensen protein-level bulk MS measurements using
    within-cell-line ``abundance_percentile`` (0 to 1, comparable across sources
    where raw TMT vs. label-free intensities are not directly comparable).
    Missing proteins remain absent (``NaN`` when joined, never zero).

    Returns
    -------
    tuple of (pandas.DataFrame | None, dict[str, Any])
        DataFrame with columns ``gene_id``, ``gene_symbol``, ``protein_abundance``,
        ``protein_abundance_percentile``, and ``source`` (or ``None`` when
        unavailable), plus provenance metadata.
    """
    raw = str(cell_line).strip()
    if not raw:
        return None, {"source": None, "reason": "empty cell_line name"}
    lookup_name, host_name = _expression_lookup_host(raw)

    bp = _try_import_hitlist_bulk_proteomics()
    if bp is None:
        return None, {
            "source": None,
            "cell_line_requested": raw,
            "reason": "hitlist.bulk_proteomics is not installed.",
        }
    try:
        is_built = getattr(bp, "is_bulk_proteomics_built", None)
        if callable(is_built) and not is_built():
            return None, {
                "source": None,
                "cell_line_requested": raw,
                "reason": "hitlist bulk proteomics index is not built locally.",
            }
        kwargs: dict[str, Any] = {"cell_line": lookup_name}
        if source is not None:
            kwargs["source"] = source
        df = bp.load_bulk_proteomics(**kwargs)
    except Exception as exc:
        logger.debug("hitlist.bulk_proteomics lookup failed for %r: %s", raw, exc)
        return None, {
            "source": None,
            "cell_line_requested": raw,
            "reason": f"hitlist.bulk_proteomics lookup failed: {exc}",
        }

    if df is None or df.empty:
        return None, {
            "source": None,
            "cell_line_requested": raw,
            "reason": f"No bulk proteomics rows found in hitlist for {raw!r}.",
        }

    sym_col = "gene_symbol" if "gene_symbol" in df.columns else ("gene_name" if "gene_name" in df.columns else None)
    gid_col = "gene_id" if "gene_id" in df.columns else None
    pct_col = "abundance_percentile" if "abundance_percentile" in df.columns else None
    if pct_col is None or (sym_col is None and gid_col is None):
        return None, {
            "source": None,
            "cell_line_requested": raw,
            "reason": "Bulk proteomics table lacks expected gene_symbol/gene_id or abundance_percentile columns.",
        }

    work = pd.DataFrame({
        "gene_id": df[gid_col].fillna("").astype(str) if gid_col is not None else "",
        "gene_symbol": df[sym_col].fillna("").astype(str) if sym_col is not None else "",
        "protein_abundance_percentile": pd.to_numeric(df[pct_col], errors="coerce"),
    })
    work = work.dropna(subset=["protein_abundance_percentile"])
    work = work.loc[stated_values(work["gene_id"]) | stated_values(work["gene_symbol"])]
    if work.empty:
        return None, {
            "source": None,
            "cell_line_requested": raw,
            "reason": f"No finite bulk proteomics abundance rows for {raw!r}.",
        }

    agg: pd.DataFrame = (
        work.groupby(["gene_id", "gene_symbol"], as_index=False, sort=False)
        .agg(protein_abundance_percentile=("protein_abundance_percentile", "median"))
    )
    agg["protein_abundance"] = agg["protein_abundance_percentile"].astype("float32")
    agg["protein_abundance_percentile"] = agg["protein_abundance_percentile"].astype("float32")
    sources = (
        sorted({str(s) for s in df["source"].dropna().unique().tolist() if str(s).strip()})
        if "source" in df.columns
        else ["hitlist.bulk_proteomics"]
    )
    agg["source"] = ",".join(sources)
    meta: dict[str, Any] = {
        "source": "hitlist.bulk_proteomics",
        "bulk_proteomics_sources": sources,
        "cell_line_requested": raw,
        "n_proteins": int(len(agg)),
        "provenance": "cell_line_bulk_proteomics",
    }
    if host_name is not None:
        meta["expression_host"] = host_name
    return agg, meta


def load_cell_line_multi_omic_expression(cell_line: str) -> dict[str, Any]:
    """Load gene TPM, transcript TPM, and bulk proteomics for *cell_line* with full provenance.

    Combines :func:`load_cell_line_expression` (both ``granularity="gene"`` and
    ``granularity="transcript"``) and :func:`load_cell_line_bulk_proteomics`
    into a single normalized dictionary for multi-cell-line proteome archives.
    """
    raw = str(cell_line).strip()
    return load_cell_line_multi_omic_expression_batch([raw])[raw]


def load_cell_line_multi_omic_expression_batch(cell_lines: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Load both RNA levels in one query and attach each line's bulk proteomics.

    Parameters
    ----------
    cell_lines : sequence of str
        Public cell lines or engineered constructs.

    Returns
    -------
    dict
        One :func:`load_cell_line_multi_omic_expression` bundle per stripped
        cell-line name, or an empty dictionary for an empty request.
    """
    bundles = {}
    for raw, levels in load_cell_line_expression_batch(cell_lines).items():
        gene_map, gene_meta = levels["gene"]
        tx_map, tx_meta = levels["transcript"]
        prot_df, prot_meta = load_cell_line_bulk_proteomics(raw)
        bundles[raw] = {
            "cell_line": raw,
            "gene_tpm": gene_map,
            "gene_meta": gene_meta,
            "transcript_tpm": tx_map,
            "transcript_meta": tx_meta,
            "bulk_proteomics": prot_df,
            "bulk_proteomics_meta": prot_meta,
        }
    return bundles


def lookup_hitlist_cell_line_ms_studies(cell_line: str) -> dict[str, Any]:
    """Inspect curated Hitlist MS immunopeptidomics studies (including DIA) for *cell_line*.

    Reads ``hitlist.generate_ms_samples_table()`` (zero external downloads when
    ``hitlist`` is installed) and summarizes matching DIA and DDA studies,
    PMIDs, and ProteomeXchange / MassIVE accessions.
    """
    raw = str(cell_line).strip()
    return lookup_hitlist_cell_line_ms_studies_batch([raw])[raw]


def lookup_hitlist_cell_line_ms_studies_batch(cell_lines: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Summarize curated studies for a cohort from one Hitlist registry snapshot.

    Parameters
    ----------
    cell_lines : sequence of str
        Requested public cell lines.

    Returns
    -------
    dict
        Study counts, acquisition modes and references by stripped name.
        Missing registry data gives zero counts and no source.
    """
    names = dict.fromkeys(str(name).strip() for name in cell_lines)
    if not names:
        return {}
    try:
        registry = importlib.import_module("hitlist").generate_ms_samples_table()
    except Exception as exc:
        logger.debug("Hitlist study inventory unavailable: %s", exc)
        registry = None
    return {name: _summarize_ms_studies(name, registry) for name in names}


def _summarize_ms_studies(raw: str, ms_df: pd.DataFrame | None) -> dict[str, Any]:
    empty: dict[str, Any] = {
        "cell_line": raw,
        "source": None,
        "n_studies": 0,
        "n_dia_studies": 0,
        "n_dda_studies": 0,
        "dia_pmids": [],
        "all_pmids": [],
        "acquisition_modes": [],
        "proteomics_accessions": [],
    }
    if not raw or ms_df is None:
        return empty
    if ms_df.empty:
        return {**empty, "source": "hitlist.ms_samples"}

    # Match cell line name as a clean token in sample_label or mhc_genotype_cell
    target_norm = _normalize_cell_line_lookup_key(raw)
    token_re = re.compile(
        r"(?<![A-Za-z0-9])" + re.escape(raw) + r"(?![A-Za-z0-9])",
        re.IGNORECASE,
    )

    def _matches_row(label: Any, geno_cell: Any) -> bool:
        lbl = str(label or "")
        gc = str(geno_cell or "")
        if token_re.search(lbl) or token_re.search(gc):
            return True
        if target_norm and len(target_norm) >= 3:
            if _normalize_cell_line_lookup_key(gc) == target_norm:
                return True
        return False

    labels = ms_df["sample_label"].tolist() if "sample_label" in ms_df.columns else [""] * len(ms_df)
    gcells = (
        ms_df["mhc_genotype_cell"].tolist()
        if "mhc_genotype_cell" in ms_df.columns
        else [""] * len(ms_df)
    )
    mask = [_matches_row(lbl, gc) for lbl, gc in zip(labels, gcells, strict=True)]
    sub = ms_df.loc[mask]
    if sub.empty:
        return {**empty, "source": "hitlist.ms_samples"}

    acq_series = (
        sub["acquisition_mode"].fillna("").astype(str)
        if "acquisition_mode" in sub.columns
        else pd.Series("", index=sub.index)
    )
    is_dia = acq_series.str.upper().str.contains("DIA", regex=False)
    is_dda = acq_series.str.upper().str.contains("DDA", regex=False)

    def _collect_unique(series: pd.Series) -> list[str]:
        seen: list[str] = []
        for val in series.dropna().astype(str).tolist():
            for tok in re.split(r"[;,]+", val):
                cleaned = tok.strip()
                if cleaned and cleaned not in seen:
                    seen.append(cleaned)
        return seen

    pmid_col = sub["pmid"] if "pmid" in sub.columns else pd.Series(dtype="object")
    acc_col = (
        sub["proteomics_accessions"]
        if "proteomics_accessions" in sub.columns
        else pd.Series(dtype="object")
    )
    dia_pmids = _collect_unique(pmid_col.loc[is_dia])
    all_pmids = _collect_unique(pmid_col)
    accessions = _collect_unique(acc_col)
    modes = sorted({m.strip() for m in acq_series.tolist() if m.strip()})
    return {
        "cell_line": raw,
        "source": "hitlist.ms_samples",
        "n_studies": int(len(sub)),
        "n_dia_studies": int(is_dia.sum()),
        "n_dda_studies": int(is_dda.sum()),
        "dia_pmids": dia_pmids,
        "all_pmids": all_pmids,
        "acquisition_modes": modes,
        "proteomics_accessions": accessions,
    }


def load_hitlist_cell_line_ligands(
    cell_line: str,
    *,
    bundle: str | Path | None = None,
    acquisition_modes: Sequence[str] | None = None,
    mhc_class: str | None = None,
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """Load observed MHC ligands (including DIA MS ligands) for *cell_line* from ``hitlist``.

    When a local Hitlist dataset bundle or v2 release is available (via
    *bundle* or ``hitlist.latest_bundle()``), loads matching peptide
    observations with acquisition-mode flags (``hitlist_ms_observed``,
    ``hitlist_dia_observed``, ``hitlist_dda_observed``,
    ``hitlist_acquisition_modes``, ``hitlist_pmids``). When no local bundle is
    built yet, returns ``(None, provenance)`` carrying the curated DIA/DDA
    study inventory from ``hitlist.generate_ms_samples_table()`` without
    fabricating observations.
    """
    raw = str(cell_line).strip()
    return load_hitlist_cell_line_ligands_batch(
        [raw], bundle=bundle, acquisition_modes=acquisition_modes, mhc_class=mhc_class
    )[raw]


def load_hitlist_cell_line_ligands_batch(
    cell_lines: Sequence[str],
    *,
    bundle: str | Path | None = None,
    acquisition_modes: Sequence[str] | None = None,
    mhc_class: str | None = None,
    study_summaries: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, tuple[pd.DataFrame | None, dict[str, Any]]]:
    """Read one Hitlist MS bundle and aggregate observations separately per line.

    Parameters
    ----------
    cell_lines : sequence of str
        Cell-line names to match against sample labels and genotype fields.
    bundle : str or Path, optional
        Local Hitlist bundle. Defaults to the latest local bundle.
    acquisition_modes : sequence of str, optional
        Keep observations matching any requested acquisition mode.
    mhc_class : str, optional
        Class filter passed through to Hitlist.
    study_summaries : mapping, optional
        Already loaded :func:`lookup_hitlist_cell_line_ms_studies_batch` result.

    Returns
    -------
    dict
        Stripped names mapped to (ligands, provenance). An unavailable
        bundle gives None for each table. A loaded bundle with no matches
        gives an empty table. An empty request performs no reads.
    """
    names = list(dict.fromkeys(str(name).strip() for name in cell_lines))
    if not names:
        return {}
    if study_summaries is None:
        study_summaries = lookup_hitlist_cell_line_ms_studies_batch(names)
    modes = [str(m).strip().upper() for m in (acquisition_modes or ()) if str(m).strip()]
    meta = {
        name: {
            "cell_line": name,
            "requested_acquisition_modes": modes or None,
            "mhc_class": mhc_class,
            "curated_ms_studies": study_summaries[name],
        }
        for name in names
    }

    def unavailable(status: str, source: str | None, reason: str):
        return {
            name: (None, {**info, "status": status, "source": source, "reason": reason})
            for name, info in meta.items()
        }

    try:
        hitlist_mod = importlib.import_module("hitlist")
    except ImportError:
        return unavailable("hitlist_not_installed", None, "Install hitlist to attach MS MHC ligand observations.")

    if bundle is not None:
        path = Path(bundle).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Hitlist bundle path not found: {path}")
    else:
        try:
            found = hitlist_mod.latest_bundle()
        except Exception as exc:
            logger.debug("Hitlist bundle discovery failed: %s", exc)
            found = None
        if found is None:
            return unavailable(
                "bundle_not_built", "hitlist.ms_samples",
                "No local Hitlist dataset bundle found. Run hitlist build or pass hitlist_bundle=<path>.",
            )
        path = Path(str(found))

    load_ms = getattr(hitlist_mod, "load_ms_dataset", None)
    if not callable(load_ms):
        return unavailable("unsupported_hitlist_version", str(path), "Installed hitlist does not expose load_ms_dataset().")
    try:
        rows = load_ms(bundle=path, mhc_class=mhc_class, with_sample_context=True)
    except Exception as exc:
        return unavailable("load_failed", str(path), f"Failed to load Hitlist MS bundle at {path}: {exc}")

    columns = ["cell_line_name", "sample_label", "mhc_genotype_cell", "sample_name"]
    if rows is None or rows.empty or "peptide" not in rows:
        rows = pd.DataFrame(columns=["peptide"])
    rows = rows.loc[:, [c for c in [*columns, "peptide", "acquisition_mode", "pmid"] if c in rows]]
    if "acquisition_mode" not in rows:
        rows = rows.assign(acquisition_mode="")
    if "pmid" not in rows:
        rows = rows.assign(pmid="")
    if modes:
        acq = rows["acquisition_mode"].fillna("").astype(str).str.upper()
        rows = rows.loc[acq.str.contains("|".join(map(re.escape, modes)))]

    # Match each distinct label once. One observation can match multiple
    # fields for a line, or legitimately refer to more than one line.
    matches: dict[str, list[np.ndarray]] = {name: [] for name in names}
    tokens = {
        name: re.compile(r"(?<![A-Za-z0-9])" + re.escape(name) + r"(?![A-Za-z0-9])", re.I)
        for name in names if name
    }
    normalized = {name: _normalize_cell_line_lookup_key(name) for name in tokens}
    for col in columns:
        if col not in rows:
            continue
        for label, positions in rows.groupby(col, sort=False).indices.items():
            norm = _normalize_cell_line_lookup_key(str(label))
            for name, token in tokens.items():
                if norm == normalized[name] or token.search(str(label)):
                    matches[name].append(np.asarray(positions, dtype=np.intp))

    observations = rows[["peptide", "acquisition_mode", "pmid"]]
    result = {}
    for name, groups in matches.items():
        indices = np.unique(np.concatenate(groups)) if groups else np.empty(0, dtype=np.intp)
        ligands = _aggregate_hitlist_ligands(observations.iloc[indices])
        result[name] = ligands, {
            **meta[name],
            "status": "loaded",
            "source": str(path),
            "n_matched_peptides": len(ligands),
            "n_dia_peptides": int(ligands["hitlist_dia_observed"].sum()),
            "n_dda_peptides": int(ligands["hitlist_dda_observed"].sum()),
        }
    return result


def _aggregate_hitlist_ligands(rows: pd.DataFrame) -> pd.DataFrame:
    """Count every observation but list each mode and PMID only once per peptide."""
    modes = rows["acquisition_mode"].fillna("").astype(str).str.strip().str.upper()
    work = pd.DataFrame({
        "peptide": rows["peptide"].astype(str).str.strip().str.upper(),
        "hitlist_acquisition_modes": modes,
        "hitlist_pmids": rows["pmid"].fillna("").astype(str).str.strip(),
        "dia": modes.str.contains("DIA", regex=False),
        "dda": modes.str.contains("DDA", regex=False),
    })
    out = work.groupby("peptide", sort=True).agg(
        hitlist_dia_observed=("dia", "any"),
        hitlist_dda_observed=("dda", "any"),
        hitlist_n_observations=("dia", "size"),
    )
    out.insert(0, "hitlist_ms_observed", True)
    for col in ("hitlist_acquisition_modes", "hitlist_pmids"):
        distinct = work.loc[work[col].ne(""), ["peptide", col]].drop_duplicates().sort_values(col)
        # Grouped string sum avoids a Python function call per peptide.
        joined = (distinct[col] + ";").groupby(distinct["peptide"], sort=False).sum()
        out[col] = joined.str.slice(stop=-1).reindex(out.index, fill_value="")
    out["hitlist_n_observations"] = out.pop("hitlist_n_observations")
    return out.reset_index()


def describe_cell_line(name: str) -> CellLineProfile:
    """Return full genotype, expression availability, and Hitlist DIA/DDA MS provenance for *name*.

    Convenience public entry point combining :func:`resolve_cell_line_profile`,
    lightweight expression-anchor discovery (``hitlist.line_expression`` and
    cached ``oncoref`` HPA/CCLE), and :func:`lookup_hitlist_cell_line_ms_studies`.
    """
    base = resolve_cell_line_profile(name)

    expr_source: str | None = None
    expr_detail = ""
    expr_lookup = base.engineered_host or base.name
    le = _try_import_hitlist_line_expression()
    if le is not None:
        try:
            anchor = le.resolve_sample_expression_anchor(expr_lookup)
            tier = int(getattr(anchor, "expression_match_tier", 6) or 6)
            line_key = str(getattr(anchor, "expression_key", "") or "")
            if tier <= 3 and line_key:
                expr_source = "hitlist.line_expression"
                expr_detail = (
                    f"tier {tier} ({getattr(anchor, 'expression_backend', '')}: {line_key})"
                )
        except Exception as exc:
            logger.debug("hitlist expression anchor lookup failed for %r: %s", expr_lookup, exc)
    if expr_source is None:
        try:
            rd = importlib.import_module("oncoref.reference_data")
            if rd.is_cached("hpa_cell_line_rna"):
                hpa_path = rd.local_path("hpa_cell_line_rna")
                norm_target = _normalize_cell_line_lookup_key(expr_lookup)
                all_lines = pd.read_csv(hpa_path, sep="\t", usecols=["Cell line"])["Cell line"].dropna().unique()
                hit_line = next(
                    (str(line) for line in all_lines if _normalize_cell_line_lookup_key(str(line)) == norm_target),
                    None,
                )
                if hit_line is not None:
                    expr_source = "oncoref:hpa_cell_line_rna"
                    expr_detail = f"HPA v23 + CCLE ({hit_line})"
        except Exception as exc:
            logger.debug("oncoref HPA lookup failed for %r: %s", expr_lookup, exc)

    ms_info = lookup_hitlist_cell_line_ms_studies(expr_lookup)
    return CellLineProfile(
        name=base.name,
        alleles=base.alleles,
        class1_alleles=base.class1_alleles,
        class2_alleles=base.class2_alleles,
        other_alleles=base.other_alleles,
        species=base.species,
        kind=base.kind,
        mhc_null_class_i=base.mhc_null_class_i,
        low_endogenous_class_i=base.low_endogenous_class_i,
        endogenous_mhc_ko=base.endogenous_mhc_ko,
        engineered_host=base.engineered_host,
        transfected_alleles=base.transfected_alleles,
        genotype_source=base.genotype_source,
        evidence_reference=base.evidence_reference,
        expression_source=expr_source,
        expression_detail=expr_detail,
        hitlist_ms_studies=int(ms_info["n_studies"]),
        hitlist_dia_studies=int(ms_info["n_dia_studies"]),
        hitlist_dia_pmids=tuple(ms_info["dia_pmids"]),
        hitlist_proteomics_accessions=tuple(ms_info["proteomics_accessions"]),
    )


def build_sample_catalog_frame(
    sample_allele_sets: Mapping[str, Sequence[str]],
    *,
    cell_line_profiles: Mapping[str, CellLineProfile] | None = None,
    expression_sources: Mapping[str, str] | None = None,
    expression_details: Mapping[str, str] | None = None,
    hitlist_ms_summaries: Mapping[str, Mapping[str, Any]] | None = None,
) -> pd.DataFrame:
    """Build the ``samples.parquet`` catalog recording each sample/cell line's genotype & provenance."""
    from ..ranking import format_allele_set

    cols = [
        "sample_name",
        "allele_set",
        "class1_allele_set",
        "class2_allele_set",
        "n_class1_alleles",
        "n_class2_alleles",
        "species",
        "mhc_null_class_i",
        "genotype_source",
        "genotype_evidence",
        "expression_source",
        "expression_detail",
        "hitlist_ms_studies",
        "hitlist_dia_studies",
        "hitlist_dia_pmids",
    ]
    if not sample_allele_sets:
        return pd.DataFrame(columns=cols)
    rows: list[dict[str, Any]] = []
    profiles = cell_line_profiles or {}
    expr_map = expression_sources or {}
    expr_det_map = expression_details or {}
    ms_map = hitlist_ms_summaries or {}
    for sample_name, raw_als in sample_allele_sets.items():
        canon = _canonicalize_allele_tuple(raw_als)
        c1, c2, _ = split_alleles_by_mhc_class(canon)
        prof = profiles.get(sample_name)
        ms_entry = ms_map.get(sample_name, {})
        rows.append({
            "sample_name": str(sample_name),
            "allele_set": format_allele_set(canon) if canon else "",
            "class1_allele_set": format_allele_set(c1) if c1 else "",
            "class2_allele_set": format_allele_set(c2) if c2 else "",
            "n_class1_alleles": len(c1),
            "n_class2_alleles": len(c2),
            "species": prof.species if prof is not None else "",
            "mhc_null_class_i": bool(prof.mhc_null_class_i) if prof is not None else False,
            "genotype_source": prof.genotype_source if prof is not None else "explicit",
            "genotype_evidence": prof.evidence_reference if prof is not None else "",
            "expression_source": str(expr_map.get(sample_name, "") or ""),
            "expression_detail": str(expr_det_map.get(sample_name, "") or ""),
            "hitlist_ms_studies": int(ms_entry.get("n_studies", prof.hitlist_ms_studies if prof else 0)),
            "hitlist_dia_studies": int(ms_entry.get("n_dia_studies", prof.hitlist_dia_studies if prof else 0)),
            "hitlist_dia_pmids": ";".join(
                ms_entry.get("dia_pmids", prof.hitlist_dia_pmids if prof else ())
            ),
        })
    return pd.DataFrame(rows, columns=cols)


@dataclass(frozen=True)
class AllelePanelResolution:
    """Resolved canonical allele list with per-allele class and panel provenance."""

    alleles: tuple[str, ...]
    class1_alleles: tuple[str, ...]
    class2_alleles: tuple[str, ...]
    other_alleles: tuple[str, ...]
    sources_by_allele: dict[str, tuple[str, ...]]
    requested_panels: tuple[str, ...]


def _try_import_tsarina_alleles() -> tuple[Any | None, Any | None]:
    try:
        alleles_mod = importlib.import_module("tsarina.alleles")
        regions_mod = importlib.import_module("tsarina.regions")
        return alleles_mod, regions_mod
    except ImportError:
        return None, None


def _tsarina_all_alleles() -> list[str]:
    alleles_mod, regions_mod = _try_import_tsarina_alleles()
    if alleles_mod is not None:
        union: set[str] = set()
        for entry in alleles_mod.PANEL_DEFINITIONS.values():
            union.update(entry["alleles"])
        if regions_mod is not None:
            for row in getattr(regions_mod, "GLOBAL_ALLELE_FREQUENCY_ROWS", ()):
                union.add(row["allele"])
            for row in getattr(regions_mod, "REGION_PRIORITY_ROWS", ()):
                union.add(row["allele"])
        return sorted(canonical_allele_name(a) for a in union)
    return sorted(_TSARINA_ALL_FALLBACK)


def _tsarina_named_panel(panel_key: str) -> list[str]:
    alleles_mod, _ = _try_import_tsarina_alleles()
    if alleles_mod is not None:
        if panel_key not in alleles_mod.PANEL_DEFINITIONS:
            raise ValueError(
                f"Unknown tsarina allele panel {panel_key!r}; available: "
                f"{list(alleles_mod.PANEL_DEFINITIONS.keys())}."
            )
        return [canonical_allele_name(a) for a in alleles_mod.get_panel(panel_key)]
    if panel_key == "global54_abc":
        return sorted(_TSARINA_GLOBAL54_FALLBACK)
    if panel_key == "iedb27_ab":
        return list(GLOBAL100_CLASS1_ALLELES[:27])
    raise ImportError(
        f"Tsarina panel {panel_key!r} requires 'tsarina' to be installed "
        "(or use 'tsarina-all', 'global100-class1', or 'broad-human')."
    )


def list_allele_panels() -> dict[str, str]:
    """Return built-in general-purpose public MHC allele panels and concise descriptions."""
    return {
        "tsarina-all": "Most permissive Tsarina Class I union (64 alleles across all 8 Tsarina panels + regional registries)",
        "tsarina:global54_abc": "Tsarina default Global-54 A/B/C population panel (54 Class I alleles)",
        "tsarina:iedb27_ab": "IEDB-27 global HLA-A/B baseline panel (27 Class I alleles)",
        "global100-class1": "Top 100 global HLA-A/B/C alleles by CIWD 3.0 / Tsarina frequency",
        "iedb27-class2": "Greenbaum 2011 IEDB 27-allele HLA Class II reference panel (>99% global coverage)",
        "global50-class2": "Extended 50-allele global HLA Class II panel (DRB1, DRB3/4/5, DQ, DP)",
        "broad-human-class1": "Global top-100 human HLA Class I panel (100 alleles)",
        "broad-human": "Union of global100-class1 + iedb27-class2 (127 Class I + II population alleles)",
        "human-class1-iedb27": "IEDB 27-allele global HLA Class I reference panel (alias of tsarina:iedb27_ab)",
        "human-class1-top100": "Top 100 global HLA Class I alleles (alias of global100-class1)",
        "human-class2-iedb27": "IEDB 27-allele global HLA Class II reference panel (alias of iedb27-class2)",
        "mouse-c57bl6": "C57BL/6 mouse MHC Class I + II (H2-K*b, H2-D*b, H2-AA*b/AB*b)",
        "mouse-balbc": "BALB/c mouse MHC Class I + II (H2-K*d, H2-D*d, H2-L*d, I-Ad, I-Ed)",
        "dog-common": "Common canine DLA Class I panel (8 DLA-88 / DLA-12 alleles)",
        "macaque-mamu": "Common rhesus macaque Mamu Class I panel (10 Mamu-A1 / Mamu-B alleles)",
    }


_TOP_N_RE = re.compile(r"^top[-_:]?(\d+)(?:[-_](class1|class2|hla-?i|hla-?ii|hla))?$")


def resolve_single_allele_panel(panel_spec: str) -> list[str]:
    """Resolve one named panel, public ``cell:<LINE>`` / ``strain:<STRAIN>`` token, ``tsarina:<name>``, or ``top<N>-class1`` spec."""
    raw = str(panel_spec).strip()
    if not raw:
        raise ValueError("Allele panel name must be non-empty.")
    lower = raw.lower()

    # Direct public cell-line / strain token (`cell:HeLa`, `cell:A549`, `strain:C57BL/6`)
    if lower.startswith("cell:") or lower.startswith("cell-line:") or lower.startswith("strain:"):
        cell_raw = raw.split(":", 1)[1].strip()
        prof = resolve_cell_line_profile(cell_raw)
        if not prof.alleles:
            raise ValueError(
                f"Cell line {prof.name!r} has no typed MHC alleles "
                f"(mhc_null_class_i={prof.mhc_null_class_i})."
            )
        return list(prof.alleles)

    # Tsarina named panel (`tsarina:global54_abc` or bare Tsarina panel name)
    if lower.startswith("tsarina:"):
        return _tsarina_named_panel(lower.split(":", 1)[1].strip())
    if lower in ("tsarina-all", "tsarina_all", "tsarina-permissive"):
        return _tsarina_all_alleles()
    if lower in (
        "iedb27_ab",
        "iedb36_abc",
        "global44_abc",
        "global48_abc",
        "global51_abc_ssa",
        "global51_abc",
        "global53_abc",
        "global54_abc",
    ):
        return _tsarina_named_panel(lower)

    # Named global / cohort / non-human panels
    if lower in (
        "human-class1-iedb27",
        "human_class1_iedb27",
        "iedb27-hla-class1",
        "iedb27-class1",
    ):
        return _tsarina_named_panel("iedb27_ab")
    if lower in ("global54-hla-class1", "global54-class1", "human-class1-global54"):
        return _tsarina_named_panel("global54_abc")
    if lower in ("global64-hla-class1", "global64-class1"):
        return _tsarina_all_alleles()
    if lower in (
        "global100-class1",
        "global100_class1",
        "human-class1-top100",
        "human_class1_top100",
        "top100-hla-class1",
        "top100-hla-i",
        "top100-class1",
    ):
        return list(GLOBAL100_CLASS1_ALLELES)
    if lower in (
        "iedb27-class2",
        "iedb27_class2",
        "human-class2-iedb27",
        "human_class2_iedb27",
        "iedb27-hla-class2",
        "global-class2",
        "class2-core",
    ):
        return list(IEDB27_CLASS2_ALLELES)
    if lower in (
        "global50-class2",
        "global50_class2",
        "human-class2-top50",
        "top50-hla-class2",
        "top50-hla-ii",
        "top50-class2",
    ):
        return list(GLOBAL50_CLASS2_ALLELES)
    if lower in ("mouse-c57bl6", "mouse_c57bl6", "mouse-b6", "c57bl6"):
        return list(MOUSE_C57BL6_ALLELES)
    if lower in ("mouse-balbc", "mouse_balbc", "balbc", "balb-c"):
        return list(MOUSE_BALBC_ALLELES)
    if lower in ("dog-common", "dog_common", "canine-common", "dla-common"):
        return list(DOG_COMMON_ALLELES)
    if lower in ("macaque-mamu", "macaque_mamu", "rhesus-mamu", "nhp-mamu"):
        return list(MACAQUE_MAMU_ALLELES)
    if lower in ("broad-human-class1", "broad_human_class1"):
        return list(GLOBAL100_CLASS1_ALLELES)
    if lower in ("broad-human", "broad_human"):
        return list(
            dict.fromkeys([
                *GLOBAL100_CLASS1_ALLELES,
                *IEDB27_CLASS2_ALLELES,
            ])
        )

    # Dynamic `top<N>-class1`, `top<N>-class2`, `top<N>-hla`
    m = _TOP_N_RE.match(lower)
    if m:
        n = int(m.group(1))
        scope = (m.group(2) or "class1").replace("-", "")
        if n <= 0:
            raise ValueError(f"top-N allele count must be >= 1, got {n!r}.")
        if scope in ("class1", "hlai"):
            if n > len(GLOBAL100_CLASS1_ALLELES):
                raise ValueError(
                    f"Requested top {n} Class I alleles exceeds curated global table "
                    f"({len(GLOBAL100_CLASS1_ALLELES)})."
                )
            return list(GLOBAL100_CLASS1_ALLELES[:n])
        if scope in ("class2", "hlaii"):
            if n > len(GLOBAL50_CLASS2_ALLELES):
                raise ValueError(
                    f"Requested top {n} Class II alleles exceeds curated global table "
                    f"({len(GLOBAL50_CLASS2_ALLELES)})."
                )
            return list(GLOBAL50_CLASS2_ALLELES[:n])
        # scope == "hla": fill Class I up to min(n, 100), then Class II if n > 100
        if n <= len(GLOBAL100_CLASS1_ALLELES):
            return list(GLOBAL100_CLASS1_ALLELES[:n])
        rem = n - len(GLOBAL100_CLASS1_ALLELES)
        if rem > len(GLOBAL50_CLASS2_ALLELES):
            raise ValueError(
                f"Requested top {n} HLA alleles exceeds curated global tables "
                f"({len(GLOBAL100_CLASS1_ALLELES) + len(GLOBAL50_CLASS2_ALLELES)})."
            )
        return list(GLOBAL100_CLASS1_ALLELES) + list(GLOBAL50_CLASS2_ALLELES[:rem])

    raise ValueError(
        f"Unknown allele panel {panel_spec!r}; available panels: {sorted(list_allele_panels())}, "
        "plus dynamic 'top<N>-class1', 'top<N>-class2', 'tsarina:<panel>', and 'cell:<LINE>'."
    )


def split_alleles_by_mhc_class(
    alleles: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Partition canonical alleles into ``(class1, class2, other)`` via ``mhcgnomes``."""
    if not alleles:
        return (), (), ()
    canon = [canonical_allele_name(str(a)) for a in alleles if str(a).strip()]
    dedup = list(dict.fromkeys(canon))
    classes = derive_mhc_class(pd.Series(dedup)).tolist()
    c1: list[str] = []
    c2: list[str] = []
    other: list[str] = []
    for allele, cls in zip(dedup, classes, strict=True):
        if cls == "I":
            c1.append(allele)
        elif cls == "II":
            c2.append(allele)
        else:
            other.append(allele)
    return tuple(c1), tuple(c2), tuple(other)


def resolve_allele_panels(
    *,
    alleles: Iterable[str] | None = None,
    allele_panels: str | Iterable[str] | None = None,
) -> AllelePanelResolution:
    """Resolve and deduplicate explicit alleles + named panels with ``mhcgnomes`` class routing.

    Parameters
    ----------
    alleles : iterable of str, optional
        Explicit MHC allele names (human HLA-I/II or non-human H2/DLA/Mamu/BoLA).
    allele_panels : str or iterable of str, optional
        One or more named panel tokens (e.g. ``"global100-class1"``,
        ``"broad-human"``, ``"tsarina-all"``, ``"iedb27-class2"``,
        ``"cell:HeLa"``, ``"top100-class1"``). Comma-separated strings are
        also accepted.

    Returns
    -------
    AllelePanelResolution
    """
    panel_tokens: list[str] = []
    if allele_panels is not None:
        raw_items = [allele_panels] if isinstance(allele_panels, str) else list(allele_panels)
        for item in raw_items:
            for piece in str(item).split(","):
                cleaned = piece.strip()
                if cleaned:
                    panel_tokens.append(cleaned)

    sources: dict[str, list[str]] = {}
    ordered: list[str] = []

    def _add(raw_allele: str, source_tag: str) -> None:
        text = str(raw_allele).strip()
        if not text:
            return
        canon = canonical_allele_name(text)
        if canon not in sources:
            sources[canon] = []
            ordered.append(canon)
        if source_tag not in sources[canon]:
            sources[canon].append(source_tag)

    for token in panel_tokens:
        for a in resolve_single_allele_panel(token):
            _add(a, token)

    if alleles is not None:
        for raw_a in alleles:
            for piece in str(raw_a).split(","):
                if piece.strip():
                    _add(piece.strip(), "explicit")

    c1, c2, other = split_alleles_by_mhc_class(ordered)
    return AllelePanelResolution(
        alleles=tuple(ordered),
        class1_alleles=c1,
        class2_alleles=c2,
        other_alleles=other,
        sources_by_allele={k: tuple(v) for k, v in sources.items()},
        requested_panels=tuple(panel_tokens),
    )


def build_allele_catalog_frame(resolution: AllelePanelResolution) -> pd.DataFrame:
    """Build the ``alleles.parquet`` metadata table with species, class, gene, frequency, and panel provenance."""
    if not resolution.alleles:
        return pd.DataFrame(
            columns=[
                "allele",
                "species",
                "mhc_prefix",
                "mhc_class",
                "mhc_gene",
                "global_frequency",
                "frequency_source",
                "panel_sources",
            ]
        )
    freq_lookup = {a: (f, src) for a, f, src in GLOBAL100_CLASS1_FREQUENCIES}
    classified = classify_alleles_for_planning(resolution.alleles)
    rows: list[dict[str, Any]] = []
    for item in classified:
        f_info = freq_lookup.get(item.allele)
        rows.append({
            "allele": item.allele,
            "species": item.species_latin or "",
            "mhc_prefix": item.mhc_prefix or "",
            "mhc_class": item.mhc_class or "",
            "mhc_gene": item.mhc_gene or "",
            "global_frequency": float(f_info[0]) if f_info is not None else float("nan"),
            "frequency_source": f_info[1] if f_info is not None else "",
            "panel_sources": ";".join(resolution.sources_by_allele.get(item.allele, ())),
        })
    return pd.DataFrame(rows)
