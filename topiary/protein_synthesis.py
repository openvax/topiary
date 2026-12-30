"""Standardized 4-quantity peptide abundance & nascent protein synthesis rate helpers (#862, #936, #946).

Implements lightweight, zero-GPU helpers aligned with the cross-repo OpenVax /
PIRL-UNC 4-quantity abundance vocabulary (``orfdata``, ``isovar``,
``tsamerge``, ``topiary``, ``vaxrank``, ``oncoref``, ``tsarun``, ``hitlist``):

1. ``tpm`` / ``peptide_tpm`` / ``alt_tpm`` -- mRNA abundance in linear TPM
   (``peptide_tpm = sum_{t: p in ORF(t)} TPM(t)`` over encoding coding
   transcripts, excluding retained-intron, NMD, and non-coding biotypes, with
   Ensembl release and transcript-version checks).
2. Per-mRNA translation efficiency and linear rate (turnover-free), with
   explicit ``ln_`` / ``log2_`` / ``linear_`` scale prefixes verified against
   upstream papers and source code:

   - ``ln_translation_efficiency_residual`` (``units="ln_compositional_regression_residual"``,
     also accepting ``orfdata 0.85.x`` ``"compositional_regression_residual"``;
     RiboNN and ``orfdata``'s CPU translation model natural-log CLR residual from
     ``CenikLab/TE_model`` / ``propr``) transforms via ``exp(score)`` into
     dimensionless ``relative_translation_weight``.
   - ``ln_translation_efficiency`` (``units="ln_translation_efficiency"``;
     natural-log ratio ``ln(RPF / mRNA)`` from UTR-LM translation efficiency
     heads, Cao-RF, and MTtrans Ribo-seq tasks) transforms via
     ``exp(alpha * score)`` into ``translation_rate``.
   - ``log2_translation_efficiency`` (``units="log2_translation_efficiency"``;
     classical base-2 ratio ``log2(RPF / mRNA)`` from paired Ribo-seq / Xtail /
     DeltaTE / RiboDiff) transforms via ``2^(alpha * score)`` into
     ``translation_rate``.
   - ``translation_rate`` (``units="linear_translation_rate"``, also accepting
     ``"linear_rate"``; independently calibrated linear proteins translated per
     mRNA from paired Ribo-seq ``RPF / mRNA`` or pulse-SILAC).
   - ``linear_mean_ribosome_load`` (also rejecting ``"mean_ribosome_load"``;
     Optimus 5-Prime, FramePool, UTR-LM mean ribosome load head) is linear
     ribosomes/mRNA and is rejected from log exponentiation.

   Missing estimates (such as unannotated 5' UTRs) stay ``NaN`` in tables and
   opt into neutrality with ``Column(...).fillna(1.0)`` in expressions.
3. ``protein_synthesis_rate`` / ``alt_protein_synthesis_rate`` (calibrated
   nascent production rate per unit time, turnover-free) and
   ``relative_protein_synthesis_rate`` (weighted TPM
   ``sum_{t: p in ORF(t)} TPM(t) * exp(ln_translation_efficiency_residual(t))``
   for ranking, never labeled as absolute protein copies per cell per hour).
   Both remain ``NaN`` in DNA-only mode (``transcript_tpm is None``).
4. ``protein_abundance`` -- reserved strictly for steady-state MS proteomics
   mass / copies per cell (``protein_synthesis_rate * protein_half_life``,
   including turnover), where missing ``NaN`` is never conflated with ``0.0``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import functools
import math
from numbers import Real
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from pyensembl import normalize_ensembl_id, normalize_species_name

from .ranking.ops import DEFAULT_INV_RANK_FLOOR, DEFAULT_ODDS_MAX_P

PEPTIDE_TPM_COLUMN = "peptide_tpm"
TRANSLATION_RATE_COLUMN = "translation_rate"
LOG2_TRANSLATION_EFFICIENCY_COLUMN = "log2_translation_efficiency"
LN_TRANSLATION_EFFICIENCY_COLUMN = "ln_translation_efficiency"
LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN = "ln_translation_efficiency_residual"
RELATIVE_TRANSLATION_WEIGHT_COLUMN = "relative_translation_weight"
PROTEIN_SYNTHESIS_RATE_COLUMN = "protein_synthesis_rate"
ALT_PROTEIN_SYNTHESIS_RATE_COLUMN = "alt_protein_synthesis_rate"
RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN = "relative_protein_synthesis_rate"
PROTEIN_ABUNDANCE_COLUMN = "protein_abundance"

LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS = "ln_compositional_regression_residual"
LN_TRANSLATION_EFFICIENCY_UNITS = "ln_translation_efficiency"
LOG2_TRANSLATION_EFFICIENCY_UNITS = "log2_translation_efficiency"
LINEAR_TRANSLATION_RATE_UNITS = "linear_translation_rate"
RELATIVE_TRANSLATION_WEIGHT_UNITS = "relative_translation_weight"
LINEAR_MEAN_RIBOSOME_LOAD_UNITS = "linear_mean_ribosome_load"
SUPPORTED_ORFDATA_TRANSLATION_UNITS: frozenset[str] = frozenset({
    LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
    LN_TRANSLATION_EFFICIENCY_UNITS,
    LOG2_TRANSLATION_EFFICIENCY_UNITS,
    LINEAR_TRANSLATION_RATE_UNITS,
})
SUPPORTED_TRANSLATION_UNITS: frozenset[str] = SUPPORTED_ORFDATA_TRANSLATION_UNITS | {
    RELATIVE_TRANSLATION_WEIGHT_UNITS,
}

#: All canonical abundance columns across the 4-quantity vocabulary.
ABUNDANCE_VOCABULARY_COLUMNS: tuple[str, ...] = (
    "tpm",
    "gene_tpm",
    "transcript_tpm",
    PEPTIDE_TPM_COLUMN,
    "alt_tpm",
    TRANSLATION_RATE_COLUMN,
    LOG2_TRANSLATION_EFFICIENCY_COLUMN,
    LN_TRANSLATION_EFFICIENCY_COLUMN,
    LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN,
    RELATIVE_TRANSLATION_WEIGHT_COLUMN,
    PROTEIN_SYNTHESIS_RATE_COLUMN,
    ALT_PROTEIN_SYNTHESIS_RATE_COLUMN,
    RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN,
    PROTEIN_ABUNDANCE_COLUMN,
)

DEFAULT_TRANSLATION_EFFICIENCY_ALPHA = 1.0
DEFAULT_HLA_C_WEIGHT = 0.35

#: Transcript biotypes excluded when ``exclude_noncoding=True``.
NONCODING_TRANSCRIPT_BIOTYPES: frozenset[str] = frozenset({
    "retained_intron",
    "nonsense_mediated_decay",
    "non_stop_decay",
    "processed_transcript",
    "lncrna",
    "lincrna",
    "antisense",
    "sense_intronic",
    "sense_overlapping",
    "3prime_overlapping_ncrna",
    "processed_pseudogene",
    "unprocessed_pseudogene",
    "transcribed_unprocessed_pseudogene",
    "transcribed_processed_pseudogene",
    "unitary_pseudogene",
    "polymorphic_pseudogene",
    "pseudogene",
    "misc_rna",
    "mirna",
    "snrna",
    "snorna",
    "rrna",
    "sca_rna",
    "ribozyme",
    "s_rna",
    "vault_rna",
    "tec",
    "artifact",
})

_TRANSCRIPT_ID_CANDIDATES = (
    "transcript_id",
    "ensembl_transcript_id",
    "versioned_transcript_id",
    "target_id",
    "Name",
    "name",
    "tx_id",
)
_TPM_COLUMN_CANDIDATES = ("tpm", "TPM", "fl_tpm", "FL_TPM", "transcript_tpm", "value")
_LOG2_TRANSLATION_EFFICIENCY_COLUMN_CANDIDATES = (
    "log2_translation_efficiency",
    "log2_te",
    "predicted_te",
    "translation_efficiency",
    "mean_predicted_te",
    "ribonn_mean_te",
    "ribonn_te",
    "te",
    "TE",
)
_LN_TRANSLATION_EFFICIENCY_COLUMN_CANDIDATES = (
    "ln_translation_efficiency",
    "natural_log_translation_efficiency",
    "te_log",
    "log_te",
    "translation_efficiency",
)
_LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN_CANDIDATES = (
    "ln_translation_efficiency_residual",
    "mean_ln_translation_efficiency_residual",
    "translation_efficiency_residual",
    "mean_translation_efficiency_residual",
    "te_residual",
    "mean_predicted_te",
    "mean_te",
)
_TRANSLATION_RATE_COLUMN_CANDIDATES = (
    "translation_rate",
    "ribo_seq_rate",
    "rpf_per_rna",
)
_RELATIVE_TRANSLATION_WEIGHT_COLUMN_CANDIDATES = (
    "relative_translation_weight",
)
_BIOTYPE_COLUMN_CANDIDATES = ("transcript_biotype", "biotype", "tx_biotype")
_ENSEMBL_VERSION_RE = re.compile(r"^(ENS[A-Z]*[GTPE]\d+)\.(\d+)(_PAR_Y)?$")


def normalize_transcript_id(transcript_id: Any) -> str:
    """Normalize a transcript identifier while preserving GENCODE ``_PAR_Y`` suffixes.

    Parameters
    ----------
    transcript_id : object
        Ensembl transcript ID (optionally versioned, e.g. ``"ENST00000367770.8"``
        or ``"ENST00000381657.7_PAR_Y"``) or non-Ensembl transcript label.

    Returns
    -------
    str
        Canonical stripped transcript identifier, or ``""`` when missing/blank.
    """
    from .ranking.kinds import is_stated

    if not is_stated(transcript_id):
        return ""
    text = str(transcript_id).strip()
    if text.lower() == "na":
        return ""
    upper = text.upper()
    if upper.startswith("ENS"):
        return normalize_ensembl_id(upper, preserve_par_y=True).upper()
    return text


def _clean_transcript_version(value: Any) -> str | None:
    from .ranking.kinds import is_stated

    if not is_stated(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"transcript_version must be an integer or string, got {value!r}")
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval) or not fval.is_integer():
            raise ValueError(f"transcript_version must be an integer or string, got {value!r}")
        return str(int(fval))
    text = str(value).strip()
    if not text or text.lower() == "na":
        return None
    return text


@functools.lru_cache(maxsize=262144)
def _split_transcript_id_and_version_cached(
    text: str,
    explicit_clean: str | None,
) -> tuple[str, str | None]:
    """Memoized fast path for :func:`_split_transcript_id_and_version` (#982)."""
    stripped = text.strip()
    if not stripped or stripped.lower() in ("na", "nan", "none", "<na>", "nat", "null"):
        return "", None
    upper = stripped.upper()
    embedded_version: str | None = None
    if upper.startswith("ENS"):
        match = _ENSEMBL_VERSION_RE.match(upper)
        if match is not None:
            embedded_version = match.group(2)
        stable = normalize_ensembl_id(upper, preserve_par_y=True).upper()
    else:
        stable = stripped
    if (
        embedded_version is not None
        and explicit_clean is not None
        and embedded_version != explicit_clean
    ):
        raise ValueError(
            f"Conflicting transcript version for {text!r}: "
            f"ID carries .{embedded_version} while transcript_version={explicit_clean!r}."
        )
    return stable, explicit_clean if explicit_clean is not None else embedded_version


def _split_transcript_id_and_version(
    transcript_id: Any,
    explicit_version: Any = None,
) -> tuple[str, str | None]:
    """Extract canonical stable transcript ID and optional stated version before stripping."""
    if type(transcript_id) is str:
        explicit_clean = (
            None
            if explicit_version is None
            else _clean_transcript_version(explicit_version)
        )
        return _split_transcript_id_and_version_cached(transcript_id, explicit_clean)
    from .ranking.kinds import is_stated

    if not is_stated(transcript_id):
        return "", None
    explicit_clean = _clean_transcript_version(explicit_version)
    return _split_transcript_id_and_version_cached(str(transcript_id), explicit_clean)


def _format_versioned_transcript_id(stable_id: str, version: str | None) -> str:
    if not stable_id or version is None:
        return stable_id
    if stable_id.endswith("_PAR_Y"):
        base = stable_id[: -len("_PAR_Y")]
        return f"{base}.{version}_PAR_Y"
    return f"{stable_id}.{version}"


def _validate_finite_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return val


def _coerce_ensembl_release_int(value: Any, *, label: str) -> int:
    """Strictly parse a positive integer Ensembl release, rejecting bools and fractional floats."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} ensembl_release must be an integer, got {value!r}")
    if isinstance(value, (int, np.integer)):
        rel = int(value)
    elif isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval) or not fval.is_integer():
            raise ValueError(f"{label} ensembl_release must be an integer, got {value!r}")
        rel = int(fval)
    elif isinstance(value, str):
        try:
            rel = int(value.strip())
        except ValueError as exc:
            raise ValueError(
                f"{label} ensembl_release must be an integer, got {value!r}"
            ) from exc
    else:
        raise ValueError(f"{label} ensembl_release must be an integer, got {value!r}")
    if rel <= 0:
        raise ValueError(f"{label} ensembl_release must be a positive integer, got {value!r}")
    return rel


def _extract_ensembl_release(obj: Any, *, label: str) -> int | None:
    """Extract a single stated Ensembl release from attrs or an ``ensembl_release`` column."""
    from .ranking.kinds import is_stated

    found: set[int] = set()
    if hasattr(obj, "ensembl_release") and not isinstance(obj, pd.DataFrame):
        raw_attr = getattr(obj, "ensembl_release")
        if raw_attr is not None and is_stated(raw_attr):
            found.add(_coerce_ensembl_release_int(raw_attr, label=label))
    frame = obj.frame if hasattr(obj, "frame") and isinstance(obj.frame, pd.DataFrame) else obj
    if isinstance(frame, pd.DataFrame):
        attr_rel = frame.attrs.get("ensembl_release")
        if attr_rel is not None and is_stated(attr_rel):
            found.add(_coerce_ensembl_release_int(attr_rel, label=label))
        if "ensembl_release" in frame.columns:
            stated = frame["ensembl_release"].dropna().unique()
            for raw in stated:
                if is_stated(raw):
                    found.add(_coerce_ensembl_release_int(raw, label=label))
    if len(found) > 1:
        raise ValueError(
            f"{label} contains multiple conflicting Ensembl releases: {sorted(found)}"
        )
    return next(iter(found)) if found else None


def _extract_single_string_meta(
    obj: Any,
    *,
    keys: tuple[str, ...],
    label: str,
    field_name: str,
    normalize_species: bool = False,
) -> str | None:
    from .ranking.kinds import is_stated

    found: set[str] = set()
    if not isinstance(obj, pd.DataFrame):
        for key in keys:
            val = getattr(obj, key, None)
            if isinstance(val, str) and is_stated(val):
                cleaned = normalize_species_name(val) if normalize_species else val.strip()
                found.add(cleaned)
    frame = obj.frame if hasattr(obj, "frame") and isinstance(obj.frame, pd.DataFrame) else obj
    if isinstance(frame, pd.DataFrame):
        for key in keys:
            val = frame.attrs.get(key)
            if isinstance(val, str) and is_stated(val):
                cleaned = normalize_species_name(val) if normalize_species else val.strip()
                found.add(cleaned)
            if key in frame.columns:
                for raw in frame[key].dropna().unique():
                    if is_stated(raw):
                        text = str(raw).strip()
                        cleaned = normalize_species_name(text) if normalize_species else text
                        found.add(cleaned)
    if len(found) > 1:
        raise ValueError(
            f"{label} contains multiple conflicting {field_name} values: {sorted(found)}"
        )
    return next(iter(found)) if found else None


def _extract_translation_units(obj: Any, *, label: str) -> str | None:
    return _extract_single_string_meta(
        obj,
        keys=("units", "translation_score_units"),
        label=label,
        field_name="units",
    )


def _find_column_optional(
    df: pd.DataFrame,
    explicit: str | None,
    candidates: tuple[str, ...],
    *,
    label: str,
) -> str | None:
    if explicit is not None:
        if explicit not in df.columns:
            raise ValueError(
                f"{label} column {explicit!r} not found; available: {sorted(map(str, df.columns))}"
            )
        return explicit
    for cand in candidates:
        if cand in df.columns:
            return cand
    lower_map = {str(col).lower(): col for col in df.columns}
    for cand in candidates:
        matched = lower_map.get(cand.lower())
        if matched is not None:
            return str(matched)
    return None


def _pick_column(
    df: pd.DataFrame,
    explicit: str | None,
    candidates: tuple[str, ...],
    *,
    label: str,
) -> str:
    found = _find_column_optional(df, explicit, candidates, label=label)
    if found is not None:
        return found
    raise ValueError(
        f"Could not locate {label} column (tried {candidates}); "
        f"available: {sorted(map(str, df.columns))}"
    )


def _record_version(
    versions: dict[str, str],
    tid: str,
    version: str | None,
    *,
    label: str,
) -> None:
    if version is None:
        return
    prev = versions.get(tid)
    if prev is not None and prev != version:
        raise ValueError(
            f"Conflicting transcript versions inside {label} for {tid!r}: "
            f"{prev!r} vs {version!r}."
        )
    versions[tid] = version


def _validate_version_agreement(
    version_maps: list[tuple[str, dict[str, str]]],
) -> None:
    """Reject mismatched transcript versions across inputs before joining on stable IDs."""
    for i, (label_a, map_a) in enumerate(version_maps):
        if not map_a:
            continue
        for label_b, map_b in version_maps[i + 1 :]:
            if not map_b:
                continue
            shared = set(map_a) & set(map_b)
            for tid in sorted(shared):
                if map_a[tid] != map_b[tid]:
                    raise ValueError(
                        f"Transcript version mismatch for {tid!r}: "
                        f"{label_a} has version {map_a[tid]!r} while "
                        f"{label_b} has version {map_b[tid]!r}."
                    )


def _coerce_transcript_scalar_map(
    source: Mapping[str, Any] | pd.DataFrame | Any,
    *,
    label: str,
    value_candidates: tuple[str, ...],
    explicit_id_col: str | None,
    explicit_val_col: str | None,
    nonnegative: bool,
) -> tuple[
    dict[str, float | None],
    dict[str, str],
    dict[str, str],
    int | None,
    str | None,
    str | None,
]:
    """Parse transcript -> scalar mapping alongside stated versions and unavailable reasons."""
    from .ranking.kinds import is_stated

    release = _extract_ensembl_release(source, label=label)
    species = _extract_single_string_meta(
        source, keys=("species",), label=label, field_name="species", normalize_species=True
    )
    assembly = _extract_single_string_meta(
        source, keys=("assembly",), label=label, field_name="assembly"
    )
    out: dict[str, float | None] = {}
    versions: dict[str, str] = {}
    reasons: dict[str, str] = {}

    frame = source.frame if hasattr(source, "frame") and isinstance(source.frame, pd.DataFrame) else source

    if isinstance(frame, Mapping):
        items: Iterable[tuple[Any, Any, Any, Any]] = (
            (raw_tid, raw_val, None, None) for raw_tid, raw_val in frame.items()
        )
    elif isinstance(frame, pd.DataFrame):
        id_col = _pick_column(
            frame, explicit_id_col, _TRANSCRIPT_ID_CANDIDATES,
            label=f"{label} transcript_id",
        )
        val_col = _pick_column(frame, explicit_val_col, value_candidates, label=label)
        ver_col = "transcript_version" if "transcript_version" in frame.columns else None
        reason_col = "unavailable_reason" if "unavailable_reason" in frame.columns else None
        items = zip(
            frame[id_col].tolist(),
            frame[val_col].tolist(),
            frame[ver_col].tolist() if ver_col is not None else [None] * len(frame),
            frame[reason_col].tolist() if reason_col is not None else [None] * len(frame),
            strict=True,
        )
    else:
        raise TypeError(
            f"{label} must be a mapping of transcript_id -> float, a pandas DataFrame, "
            f"an orfdata TranslationTable, or None; got {type(source).__name__}."
        )

    for raw_tid, raw_val, raw_ver, raw_reason in items:
        tid, ver = _split_transcript_id_and_version(raw_tid, raw_ver)
        if not tid:
            continue
        _record_version(versions, tid, ver, label=label)
        if raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)) or pd.isna(raw_val):
            parsed: float | None = None
        elif isinstance(raw_val, bool) or not isinstance(raw_val, Real):
            raise ValueError(
                f"{label} value for transcript {raw_tid!r} must be a finite number or NaN/None, "
                f"got {raw_val!r}"
            )
        else:
            num = float(raw_val)
            if not math.isfinite(num):
                raise ValueError(
                    f"{label} value for transcript {raw_tid!r} must be finite, got {raw_val!r}"
                )
            if nonnegative and num < 0.0:
                raise ValueError(
                    f"{label} value for transcript {raw_tid!r} must be non-negative, got {raw_val!r}"
                )
            parsed = num

        if parsed is None and is_stated(raw_reason):
            reason_text = str(raw_reason).strip()
            if reason_text:
                reasons[tid] = reason_text

        if tid in out:
            prev = out[tid]
            if prev is not None and parsed is not None and not math.isclose(prev, parsed, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(
                    f"Conflicting duplicate {label} values for transcript {tid!r}: {prev} vs {parsed}"
                )
            if prev is None and parsed is not None:
                out[tid] = parsed
                reasons.pop(tid, None)
        else:
            out[tid] = parsed

    return out, versions, reasons, release, species, assembly


def _is_coding_row(biotype: Any, is_coding: Any) -> bool:
    if is_coding is not None and not (isinstance(is_coding, float) and math.isnan(is_coding)) and not pd.isna(is_coding):
        if isinstance(is_coding, (bool, np.bool_)):
            return bool(is_coding)
        text = str(is_coding).strip().lower()
        if text in ("true", "1", "yes"):
            return True
        if text in ("false", "0", "no"):
            return False
        raise ValueError(f"Unrecognized boolean is_coding value: {is_coding!r}")
    if biotype is None or (isinstance(biotype, float) and math.isnan(biotype)) or pd.isna(biotype):
        return True
    cleaned = str(biotype).strip().lower()
    if not cleaned:
        return True
    return cleaned not in NONCODING_TRANSCRIPT_BIOTYPES


def _normalize_peptide_transcript_edges(
    peptide_transcripts: pd.DataFrame | Mapping[str, Iterable[str]],
    *,
    peptide_column: str,
    transcript_id_column: str | None,
    biotype_column: str | None,
    exclude_noncoding: bool,
) -> tuple[
    list[str],
    list[str],
    np.ndarray,
    np.ndarray,
    dict[str, str],
    int | None,
    str | None,
    str | None,
]:
    """Normalize *peptide_transcripts* into dense integer ``(e_pep, e_tid)`` CSR edge arrays."""
    release = _extract_ensembl_release(peptide_transcripts, label="peptide_transcripts")
    species = _extract_single_string_meta(
        peptide_transcripts,
        keys=("species",),
        label="peptide_transcripts",
        field_name="species",
        normalize_species=True,
    )
    assembly = _extract_single_string_meta(
        peptide_transcripts,
        keys=("assembly",),
        label="peptide_transcripts",
        field_name="assembly",
    )
    versions: dict[str, str] = {}

    if isinstance(peptide_transcripts, Mapping):
        peptide_order: list[str] = []
        pep_to_idx: dict[str, int] = {}
        unique_tids: list[str] = []
        tid_to_idx: dict[str, int] = {}
        e_pep_list: list[int] = []
        e_tid_list: list[int] = []
        seen_pairs: set[tuple[int, int]] = set()
        for raw_pep, tids in peptide_transcripts.items():
            if not isinstance(raw_pep, str) or not raw_pep.strip():
                continue
            pep = raw_pep.strip()
            p_idx = pep_to_idx.get(pep)
            if p_idx is None:
                p_idx = len(peptide_order)
                pep_to_idx[pep] = p_idx
                peptide_order.append(pep)
            for raw_tid in tids:
                tid, ver = _split_transcript_id_and_version(raw_tid)
                if tid:
                    _record_version(versions, tid, ver, label="peptide_transcripts")
                    t_idx = tid_to_idx.get(tid)
                    if t_idx is None:
                        t_idx = len(unique_tids)
                        tid_to_idx[tid] = t_idx
                        unique_tids.append(tid)
                    pair = (p_idx, t_idx)
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        e_pep_list.append(p_idx)
                        e_tid_list.append(t_idx)
        return (
            peptide_order,
            unique_tids,
            np.asarray(e_pep_list, dtype=np.int64),
            np.asarray(e_tid_list, dtype=np.int64),
            versions,
            release,
            species,
            assembly,
        )

    if not isinstance(peptide_transcripts, pd.DataFrame):
        raise TypeError(
            "peptide_transcripts must be a DataFrame or mapping of peptide -> transcript IDs; "
            f"got {type(peptide_transcripts).__name__}."
        )
    if peptide_column not in peptide_transcripts.columns:
        raise ValueError(
            f"peptide_column {peptide_column!r} not found in peptide_transcripts; "
            f"available: {sorted(map(str, peptide_transcripts.columns))}"
        )
    tid_col = _pick_column(
        peptide_transcripts, transcript_id_column, _TRANSCRIPT_ID_CANDIDATES,
        label="peptide_transcripts transcript_id",
    )
    resolved_biotype_col: str | None = None
    if biotype_column is not None:
        if biotype_column not in peptide_transcripts.columns:
            raise ValueError(f"biotype_column {biotype_column!r} not found in peptide_transcripts")
        resolved_biotype_col = biotype_column
    else:
        for cand in _BIOTYPE_COLUMN_CANDIDATES:
            if cand in peptide_transcripts.columns:
                resolved_biotype_col = cand
                break
    has_is_coding = "is_coding" in peptide_transcripts.columns
    has_ver = "transcript_version" in peptide_transcripts.columns

    if peptide_transcripts.empty:
        return (
            [],
            [],
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            versions,
            release,
            species,
            assembly,
        )

    raw_peps = peptide_transcripts[peptide_column]
    if pd.api.types.is_string_dtype(raw_peps.dtype):
        stripped = raw_peps.str.strip()
        valid_pep_mask = (stripped.notna() & (stripped != "")).to_numpy(dtype=np.bool_)
    else:
        is_str_mask = raw_peps.map(lambda v: isinstance(v, str)).to_numpy(dtype=np.bool_)
        stripped = pd.Series(
            [v.strip() if isinstance(v, str) else "" for v in raw_peps.tolist()],
            index=peptide_transcripts.index,
        )
        valid_pep_mask = is_str_mask & (stripped != "").to_numpy(dtype=np.bool_)

    if not valid_pep_mask.any():
        return (
            [],
            [],
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            versions,
            release,
            species,
            assembly,
        )

    valid_idx = np.flatnonzero(valid_pep_mask)
    pep_codes, pep_uniques = pd.factorize(stripped.iloc[valid_idx], sort=False)
    peptide_order = pep_uniques.tolist()

    # Vectorized coding-biotype filtering evaluating _is_coding_row only on unique values
    if exclude_noncoding and (has_is_coding or resolved_biotype_col is not None):
        coding_mask = np.ones(len(valid_idx), dtype=np.bool_)
        if has_is_coding:
            ic_series = peptide_transcripts["is_coding"].iloc[valid_idx]
            ic_codes, ic_uniques = pd.factorize(ic_series, sort=False, use_na_sentinel=True)
            ic_valid = np.array(
                [_is_coding_row(None, u) for u in ic_uniques.tolist()],
                dtype=np.bool_,
            )
            has_ic = ic_codes >= 0
            if resolved_biotype_col is not None:
                bt_series = peptide_transcripts[resolved_biotype_col].iloc[valid_idx]
                bt_codes, bt_uniques = pd.factorize(bt_series, sort=False, use_na_sentinel=True)
                bt_valid = np.array(
                    [_is_coding_row(u, None) for u in bt_uniques.tolist()],
                    dtype=np.bool_,
                )
                bt_ok = np.where(bt_codes >= 0, bt_valid[np.maximum(bt_codes, 0)], True)
                coding_mask = np.where(has_ic, ic_valid[np.maximum(ic_codes, 0)], bt_ok)
            else:
                coding_mask = np.where(has_ic, ic_valid[np.maximum(ic_codes, 0)], True)
        elif resolved_biotype_col is not None:
            bt_series = peptide_transcripts[resolved_biotype_col].iloc[valid_idx]
            bt_codes, bt_uniques = pd.factorize(bt_series, sort=False, use_na_sentinel=True)
            bt_valid = np.array(
                [_is_coding_row(u, None) for u in bt_uniques.tolist()],
                dtype=np.bool_,
            )
            coding_mask = np.where(bt_codes >= 0, bt_valid[np.maximum(bt_codes, 0)], True)
        keep_pos = np.flatnonzero(coding_mask)
        if len(keep_pos) == 0:
            return (
                peptide_order,
                [],
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                versions,
                release,
                species,
                assembly,
            )
        row_positions = valid_idx[keep_pos]
        edge_pep = pep_codes[keep_pos].astype(np.int64, copy=False)
    else:
        row_positions = valid_idx
        edge_pep = pep_codes.astype(np.int64, copy=False)

    # Normalize transcript IDs + versions on unique raw values only (O(unique transcripts))
    raw_tids = peptide_transcripts[tid_col].iloc[row_positions]
    unique_tids: list[str] = []
    tid_to_idx: dict[str, int] = {}

    if not has_ver:
        raw_codes, raw_uniques = pd.factorize(raw_tids, sort=False, use_na_sentinel=True)
        mapped_tids = np.full(len(raw_uniques), -1, dtype=np.int64)
        for u_i, raw_tid in enumerate(raw_uniques.tolist()):
            tid, ver = _split_transcript_id_and_version(raw_tid)
            if tid:
                _record_version(versions, tid, ver, label="peptide_transcripts")
                t_idx = tid_to_idx.get(tid)
                if t_idx is None:
                    t_idx = len(unique_tids)
                    tid_to_idx[tid] = t_idx
                    unique_tids.append(tid)
                mapped_tids[u_i] = t_idx
        edge_tid = np.where(raw_codes >= 0, mapped_tids[np.maximum(raw_codes, 0)], -1)
    else:
        raw_vers = peptide_transcripts["transcript_version"].iloc[row_positions]
        pair_df = pd.DataFrame({
            "_tid": raw_tids.to_numpy(),
            "_ver": raw_vers.to_numpy(),
        })
        p_codes, p_uniques = pd.MultiIndex.from_frame(pair_df).factorize(sort=False)
        assert isinstance(p_uniques, pd.MultiIndex)
        mapped_tids = np.full(len(p_uniques), -1, dtype=np.int64)
        uniq_tids_lvl = p_uniques.get_level_values(0).tolist()
        uniq_vers_lvl = p_uniques.get_level_values(1).tolist()
        for u_i, (raw_tid, raw_ver) in enumerate(zip(uniq_tids_lvl, uniq_vers_lvl, strict=True)):
            tid, ver = _split_transcript_id_and_version(raw_tid, raw_ver)
            if tid:
                _record_version(versions, tid, ver, label="peptide_transcripts")
                t_idx = tid_to_idx.get(tid)
                if t_idx is None:
                    t_idx = len(unique_tids)
                    tid_to_idx[tid] = t_idx
                    unique_tids.append(tid)
                mapped_tids[u_i] = t_idx
        edge_tid = np.where(p_codes >= 0, mapped_tids[np.maximum(p_codes, 0)], -1)

    valid_edge = edge_tid >= 0
    if not valid_edge.any():
        return (
            peptide_order,
            [],
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            versions,
            release,
            species,
            assembly,
        )

    e_pep = edge_pep[valid_edge]
    e_tid = edge_tid[valid_edge]

    # Deduplicate (e_pep, e_tid) preserving exact first-appearance order
    n_t = len(unique_tids)
    n_p = len(peptide_order)
    if len(e_pep) > 1:
        if n_p * n_t < (1 << 62):
            pair_key = e_pep * np.int64(n_t) + e_tid
            _, first_idx = np.unique(pair_key, return_index=True)
            first_idx.sort()
            e_pep = e_pep[first_idx]
            e_tid = e_tid[first_idx]
        else:
            dedup = pd.DataFrame({"p": e_pep, "t": e_tid}).drop_duplicates(keep="first")
            e_pep = dedup["p"].to_numpy(dtype=np.int64)
            e_tid = dedup["t"].to_numpy(dtype=np.int64)

    return peptide_order, unique_tids, e_pep, e_tid, versions, release, species, assembly


_UNIT_ALIASES: dict[str, str] = {
    "compositional_regression_residual": LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
    "ln_compositional_regression_residual": LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
    "ln_translation_efficiency": LN_TRANSLATION_EFFICIENCY_UNITS,
    "natural_log_translation_efficiency": LN_TRANSLATION_EFFICIENCY_UNITS,
    "log2_translation_efficiency": LOG2_TRANSLATION_EFFICIENCY_UNITS,
    "linear_translation_rate": LINEAR_TRANSLATION_RATE_UNITS,
    "linear_rate": LINEAR_TRANSLATION_RATE_UNITS,
    "relative_translation_weight": RELATIVE_TRANSLATION_WEIGHT_UNITS,
}

_CANONICAL_COLUMN_TO_UNITS: dict[str, str] = {
    RELATIVE_TRANSLATION_WEIGHT_COLUMN: RELATIVE_TRANSLATION_WEIGHT_UNITS,
    LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN: LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
    LN_TRANSLATION_EFFICIENCY_COLUMN: LN_TRANSLATION_EFFICIENCY_UNITS,
    LOG2_TRANSLATION_EFFICIENCY_COLUMN: LOG2_TRANSLATION_EFFICIENCY_UNITS,
    TRANSLATION_RATE_COLUMN: LINEAR_TRANSLATION_RATE_UNITS,
}


def _normalize_translation_units(
    units: str,
    *,
    context: str,
    allow_relative_weight: bool = True,
) -> str:
    if not isinstance(units, str) or not units.strip():
        raise ValueError(f"Unsupported translation score units {units!r} for {context}.")
    cleaned = units.strip()
    if cleaned in (LINEAR_MEAN_RIBOSOME_LOAD_UNITS, "mean_ribosome_load"):
        raise ValueError(
            f"Unsupported translation score units {cleaned!r} for {context}: "
            "Mean Ribosome Load (average ribosomes per mRNA from polysome profiling, "
            "e.g., Optimus 5-Prime, FramePool, or UTR-LM mean ribosome load heads) "
            "is already on a linear ribosome-count scale and must not be exponentiated "
            "as a log translation efficiency."
        )
    allowed = SUPPORTED_TRANSLATION_UNITS if allow_relative_weight else SUPPORTED_ORFDATA_TRANSLATION_UNITS
    canonical = _UNIT_ALIASES.get(cleaned)
    if canonical is None or canonical not in allowed:
        raise ValueError(
            f"Unsupported translation score units {units!r} for {context}; "
            f"supported: {sorted(allowed)}."
        )
    return canonical


def _infer_translation_units_from_frame(
    frame: pd.DataFrame,
    *,
    explicit_column: str | None,
) -> str | None:
    if explicit_column is not None:
        return _CANONICAL_COLUMN_TO_UNITS.get(explicit_column)
    present = [col for col in _CANONICAL_COLUMN_TO_UNITS if col in frame.columns]
    if not present:
        return None
    if len(present) == 1:
        return _CANONICAL_COLUMN_TO_UNITS[present[0]]
    # Normalized orfdata residual tables carry both relative_translation_weight
    # and ln_translation_efficiency_residual together.
    if set(present) == {
        RELATIVE_TRANSLATION_WEIGHT_COLUMN,
        LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN,
    }:
        return RELATIVE_TRANSLATION_WEIGHT_UNITS
    raise ValueError(
        "transcript_translation DataFrame contains multiple canonical translation columns "
        f"({present}) without explicit 'units' metadata; pass translation_units=... "
        "or translation_column=... to disambiguate."
    )


def _resolve_translation_units(
    source: Mapping[str, Any] | pd.DataFrame | Any,
    *,
    translation_units: str | None,
    translation_column: str | None,
) -> str:
    stated_raw = _extract_translation_units(source, label="transcript_translation")
    stated = (
        _normalize_translation_units(stated_raw, context="transcript_translation")
        if stated_raw is not None
        else None
    )
    requested = (
        _normalize_translation_units(translation_units, context="translation_units")
        if translation_units is not None
        else None
    )
    if stated is not None and requested is not None and stated != requested:
        # An orfdata table with units="ln_compositional_regression_residual" and a
        # precomputed relative_translation_weight column is compatible with
        # translation_units="relative_translation_weight".
        frame = (
            source.frame
            if hasattr(source, "frame") and isinstance(source.frame, pd.DataFrame)
            else source
        )
        compatible_weight = (
            stated == LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS
            and requested == RELATIVE_TRANSLATION_WEIGHT_UNITS
            and isinstance(frame, pd.DataFrame)
            and RELATIVE_TRANSLATION_WEIGHT_COLUMN in frame.columns
        )
        compatible_rate = (
            stated in (LN_TRANSLATION_EFFICIENCY_UNITS, LOG2_TRANSLATION_EFFICIENCY_UNITS)
            and requested == LINEAR_TRANSLATION_RATE_UNITS
            and isinstance(frame, pd.DataFrame)
            and TRANSLATION_RATE_COLUMN in frame.columns
        )
        if not (compatible_weight or compatible_rate):
            raise ValueError(
                f"Conflicting translation units: transcript_translation declares {stated!r} "
                f"while translation_units={requested!r} was requested."
            )
    if requested is not None:
        return requested
    if stated is not None:
        return stated

    frame = (
        source.frame
        if hasattr(source, "frame") and isinstance(source.frame, pd.DataFrame)
        else source
    )
    if isinstance(frame, pd.DataFrame):
        inferred = _infer_translation_units_from_frame(
            frame, explicit_column=translation_column
        )
        if inferred is not None:
            return inferred

    raise ValueError(
        "Cannot infer translation scale for untagged transcript_translation; "
        "pass translation_units=... explicitly "
        f"(one of {sorted(SUPPORTED_TRANSLATION_UNITS)}) or supply a DataFrame "
        "carrying a 'units' column/attr or a canonical column name "
        f"({sorted(_CANONICAL_COLUMN_TO_UNITS)})."
    )


@dataclass(frozen=True)
class PreparedTranscriptAbundance:
    """Pre-parsed transcript mRNA TPM and translation-rate tables for fast streaming synthesis rollup.

    Created once via :func:`prepare_transcript_abundance` and reused across
    streaming peptide buckets via :meth:`predict` so 200k-transcript tables are
    parsed and validated once instead of once per bucket.
    """

    tpm_map: dict[str, float | None] | None
    rate_map: dict[str, float | None] | None
    score_map: dict[str, float | None] | None
    reason_map: dict[str, str]
    has_reason_column: bool
    resolved_units: str | None
    relative_mode: bool
    ln_mode: bool
    log2_mode: bool
    alpha_val: float
    rate_out_col: str
    score_out_col: str
    synth_out_col: str
    version_maps: tuple[tuple[str, dict[str, str]], ...]
    release_items: tuple[tuple[str, int | None], ...]
    species_items: tuple[tuple[str, str | None], ...]
    assembly_items: tuple[tuple[str, str | None], ...]
    score_source_attrs: dict[Any, Any]

    def output_columns(self, peptide_column: str = "peptide") -> list[str]:
        """Return exact output column list emitted by :meth:`predict`."""
        cols = [
            peptide_column,
            PEPTIDE_TPM_COLUMN,
            self.rate_out_col,
            self.score_out_col,
            self.synth_out_col,
            "n_encoding_coding_transcripts",
            "n_expressed_coding_transcripts",
            "n_translation_matched_transcripts",
            "n_translation_missing_transcripts",
        ]
        if self.has_reason_column or self.reason_map:
            cols.append("unavailable_reasons")
        return cols

    def predict(
        self,
        peptide_transcripts: pd.DataFrame | Mapping[str, Iterable[str]],
        *,
        require_release_match: bool = True,
        exclude_noncoding: bool = True,
        peptide_column: str = "peptide",
        transcript_id_column: str | None = None,
        biotype_column: str | None = None,
    ) -> pd.DataFrame:
        """Aggregate transcript mRNA TPM and translation rate onto *peptide_transcripts* in pure NumPy."""
        (
            peptide_order,
            unique_tids,
            e_pep,
            e_tid,
            pt_versions,
            pt_release,
            pt_species,
            pt_assembly,
        ) = _normalize_peptide_transcript_edges(
            peptide_transcripts,
            peptide_column=peptide_column,
            transcript_id_column=transcript_id_column,
            biotype_column=biotype_column,
            exclude_noncoding=exclude_noncoding,
        )

        version_maps = [("peptide_transcripts", pt_versions), *self.version_maps]
        release_items = [*self.release_items, ("peptide_transcripts", pt_release)]
        species_items = [*self.species_items, ("peptide_transcripts", pt_species)]
        assembly_items = [*self.assembly_items, ("peptide_transcripts", pt_assembly)]

        stated_releases = {k: v for k, v in release_items if v is not None}
        stated_species = {k: v for k, v in species_items if v is not None}
        stated_assemblies = {k: v for k, v in assembly_items if v is not None}
        if require_release_match:
            if len(set(stated_releases.values())) > 1:
                details = ", ".join(f"{k}={v}" for k, v in stated_releases.items())
                raise ValueError(
                    f"Ensembl release mismatch across transcript inputs ({details}); "
                    "refusing to silently zero abundance across mismatched transcript releases."
                )
            if len(set(stated_species.values())) > 1:
                details = ", ".join(f"{k}={v!r}" for k, v in stated_species.items())
                raise ValueError(
                    f"Species mismatch across transcript inputs ({details})."
                )
            if len(set(stated_assemblies.values())) > 1:
                details = ", ".join(f"{k}={v!r}" for k, v in stated_assemblies.items())
                raise ValueError(
                    f"Assembly mismatch across transcript inputs ({details})."
                )
            _validate_version_agreement(version_maps)

        resolved_release = next(iter(stated_releases.values())) if stated_releases else None
        resolved_species = next(iter(stated_species.values())) if stated_species else None
        resolved_assembly = next(iter(stated_assemblies.values())) if stated_assemblies else None

        if require_release_match and unique_tids:
            tid_set = set(unique_tids)
            for map_label, mapping in (
                ("transcript_tpm", self.tpm_map),
                ("transcript_translation", self.rate_map),
            ):
                if mapping is not None and len(mapping) > 0 and not (tid_set & set(mapping)):
                    raise ValueError(
                        f"Zero transcript ID overlap between peptide_transcripts and {map_label}; "
                        "check Ensembl release / transcript ID format (pass require_release_match=False to override)."
                    )

        cols = self.output_columns(peptide_column=peptide_column)
        n_peps = len(peptide_order)
        if n_peps == 0:
            result = pd.DataFrame(columns=cols)
        else:
            n_tids = len(unique_tids)
            tpm_map = self.tpm_map
            rate_map = self.rate_map
            score_map = self.score_map
            reason_map = self.reason_map

            # Populate compact 1D transcript-level vectors (O(unique_tids))
            tid_has_rate = np.zeros(n_tids, dtype=np.bool_)
            tid_rate = np.ones(n_tids, dtype=np.float64)
            if rate_map is not None and n_tids > 0:
                for i, tid in enumerate(unique_tids):
                    r_val = rate_map.get(tid)
                    if r_val is not None:
                        tid_has_rate[i] = True
                        tid_rate[i] = r_val

            tid_has_score = np.zeros(n_tids, dtype=np.bool_)
            tid_score = np.zeros(n_tids, dtype=np.float64)
            if score_map is not None and n_tids > 0:
                for i, tid in enumerate(unique_tids):
                    s_val = score_map.get(tid)
                    if s_val is not None:
                        tid_has_score[i] = True
                        tid_score[i] = s_val

            if len(e_pep) > 0:
                n_coding = np.bincount(e_pep, minlength=n_peps).astype(np.int64)
                e_has_rate = tid_has_rate[e_tid]
                e_rate = tid_rate[e_tid]
                rate_matched = np.bincount(e_pep, weights=e_has_rate, minlength=n_peps).astype(np.int64)
                rate_missing = n_coding - rate_matched
                sum_rates = np.bincount(
                    e_pep, weights=np.where(e_has_rate, e_rate, 0.0), minlength=n_peps
                )
                if score_map is not None:
                    e_has_score = tid_has_score[e_tid]
                    e_score = tid_score[e_tid]
                    score_matched = np.bincount(e_pep, weights=e_has_score, minlength=n_peps)
                    sum_scores = np.bincount(
                        e_pep, weights=np.where(e_has_score, e_score, 0.0), minlength=n_peps
                    )
                else:
                    e_has_score = np.zeros(len(e_pep), dtype=np.bool_)
                    e_score = np.zeros(len(e_pep), dtype=np.float64)
                    score_matched = np.zeros(n_peps, dtype=np.float64)
                    sum_scores = np.zeros(n_peps, dtype=np.float64)
            else:
                n_coding = np.zeros(n_peps, dtype=np.int64)
                rate_matched = np.zeros(n_peps, dtype=np.int64)
                rate_missing = np.zeros(n_peps, dtype=np.int64)
                sum_rates = np.zeros(n_peps, dtype=np.float64)
                score_matched = np.zeros(n_peps, dtype=np.float64)
                sum_scores = np.zeros(n_peps, dtype=np.float64)
                e_has_rate = np.zeros(0, dtype=np.bool_)
                e_rate = np.zeros(0, dtype=np.float64)
                e_has_score = np.zeros(0, dtype=np.bool_)
                e_score = np.zeros(0, dtype=np.float64)

            unweighted_rate = np.divide(
                sum_rates, rate_matched, out=np.full(n_peps, np.nan), where=rate_matched > 0
            )
            unweighted_score = (
                np.divide(
                    sum_scores, score_matched, out=np.full(n_peps, np.nan), where=score_matched > 0
                )
                if score_map is not None
                else np.full(n_peps, np.nan)
            )

            if tpm_map is not None:
                if len(e_pep) > 0:
                    tid_unmeasured = np.zeros(n_tids, dtype=np.bool_)
                    tid_tpm = np.zeros(n_tids, dtype=np.float64)
                    for i, tid in enumerate(unique_tids):
                        if tid in tpm_map:
                            raw_tpm = tpm_map[tid]
                            if raw_tpm is None:
                                tid_unmeasured[i] = True
                            else:
                                tid_tpm[i] = raw_tpm
                    e_unmeas = tid_unmeasured[e_tid]
                    e_tpm = np.where(e_unmeas, 0.0, tid_tpm[e_tid])
                    e_expr = e_tpm > 0.0
                    has_unmeasured = np.bincount(e_pep, weights=e_unmeas, minlength=n_peps) > 0
                    n_expressed = np.bincount(e_pep, weights=e_expr, minlength=n_peps).astype(np.int64)
                    tpm_sum = np.bincount(e_pep, weights=e_tpm, minlength=n_peps)
                    # Missing/NaN rate or weight acts neutrally (1.0x) inside RNA synthesis summing.
                    synthesis_sum = np.bincount(e_pep, weights=e_tpm * e_rate, minlength=n_peps)
                    w_rate_mask = e_expr & e_has_rate
                    w_rate_num = np.bincount(
                        e_pep, weights=np.where(w_rate_mask, e_tpm * e_rate, 0.0), minlength=n_peps
                    )
                    w_rate_den = np.bincount(
                        e_pep, weights=np.where(w_rate_mask, e_tpm, 0.0), minlength=n_peps
                    )
                    weighted_rate = np.divide(
                        w_rate_num, w_rate_den, out=np.full(n_peps, np.nan), where=w_rate_den > 0.0
                    )
                    eff_rate = np.where(
                        (~has_unmeasured) & (w_rate_den > 0.0), weighted_rate, unweighted_rate
                    )
                    if score_map is not None:
                        w_score_mask = e_expr & e_has_score
                        w_score_num = np.bincount(
                            e_pep,
                            weights=np.where(w_score_mask, e_tpm * e_score, 0.0),
                            minlength=n_peps,
                        )
                        w_score_den = np.bincount(
                            e_pep, weights=np.where(w_score_mask, e_tpm, 0.0), minlength=n_peps
                        )
                        weighted_score = np.divide(
                            w_score_num,
                            w_score_den,
                            out=np.full(n_peps, np.nan),
                            where=w_score_den > 0.0,
                        )
                        eff_score = np.where(
                            (~has_unmeasured) & (w_score_den > 0.0),
                            weighted_score,
                            unweighted_score,
                        )
                    else:
                        eff_score = np.full(n_peps, np.nan)
                    tpm_sum = np.where(has_unmeasured, np.nan, tpm_sum)
                    synthesis_sum = np.where(has_unmeasured, np.nan, synthesis_sum)
                else:
                    tpm_sum = np.zeros(n_peps, dtype=np.float64)
                    synthesis_sum = np.zeros(n_peps, dtype=np.float64)
                    n_expressed = np.zeros(n_peps, dtype=np.int64)
                    eff_rate = unweighted_rate
                    eff_score = unweighted_score
            else:
                # DNA-only mode: peptide_tpm and synthesis rate stay NaN (no RNA measured).
                # Aggregate per-transcript linear rates arithmetically across all
                # scales (log2, ln, ln_residual, linear) so DNA-only matches
                # equal-TPM and 0-TPM RNA-mode averaging (#980).
                tpm_sum = np.full(n_peps, np.nan, dtype=np.float64)
                synthesis_sum = np.full(n_peps, np.nan, dtype=np.float64)
                n_expressed = np.zeros(n_peps, dtype=np.int64)
                eff_rate = unweighted_rate
                eff_score = unweighted_score

            data: dict[str, Any] = {
                peptide_column: peptide_order,
                PEPTIDE_TPM_COLUMN: tpm_sum,
                self.rate_out_col: eff_rate,
                self.score_out_col: eff_score,
                self.synth_out_col: synthesis_sum,
                "n_encoding_coding_transcripts": n_coding,
                "n_expressed_coding_transcripts": n_expressed,
                "n_translation_matched_transcripts": rate_matched,
                "n_translation_missing_transcripts": rate_missing,
            }

            if self.has_reason_column or reason_map:
                reasons_out: list[Any] = [pd.NA] * n_peps
                if reason_map and len(e_pep) > 0:
                    tid_reasons = [reason_map.get(tid) for tid in unique_tids]
                    tid_has_reason = np.array([bool(r) for r in tid_reasons], dtype=np.bool_)
                    miss_mask = (~e_has_rate) & tid_has_reason[e_tid]
                    if miss_mask.any():
                        per_pep_reasons: dict[int, list[str]] = {}
                        for p_i, t_i in zip(
                            e_pep[miss_mask].tolist(), e_tid[miss_mask].tolist(), strict=True
                        ):
                            r_str = tid_reasons[t_i]
                            if r_str:
                                bucket = per_pep_reasons.setdefault(p_i, [])
                                if r_str not in bucket:
                                    bucket.append(r_str)
                        for p_i, r_list in per_pep_reasons.items():
                            reasons_out[p_i] = ";".join(r_list)
                data["unavailable_reasons"] = pd.Series(reasons_out, dtype="str")

            result = pd.DataFrame(data, columns=cols)

        for key in ("model", "model_version", "training_revision", "panel", "transfer"):
            if key in self.score_source_attrs:
                result.attrs[key] = self.score_source_attrs[key]
        if self.relative_mode:
            out_units = (
                LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS
                if self.resolved_units == LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS
                or self.score_map is not None
                else RELATIVE_TRANSLATION_WEIGHT_UNITS
            )
            result.attrs["translation_score_units"] = out_units
            result.attrs["units"] = out_units
        elif self.ln_mode:
            result.attrs["topiary_translation_efficiency_alpha"] = self.alpha_val
            result.attrs["translation_score_units"] = LN_TRANSLATION_EFFICIENCY_UNITS
            result.attrs["units"] = LN_TRANSLATION_EFFICIENCY_UNITS
        elif self.log2_mode:
            result.attrs["topiary_translation_efficiency_alpha"] = self.alpha_val
            result.attrs["translation_score_units"] = LOG2_TRANSLATION_EFFICIENCY_UNITS
            result.attrs["units"] = LOG2_TRANSLATION_EFFICIENCY_UNITS
        elif self.resolved_units == LINEAR_TRANSLATION_RATE_UNITS:
            result.attrs["translation_score_units"] = LINEAR_TRANSLATION_RATE_UNITS
            result.attrs["units"] = LINEAR_TRANSLATION_RATE_UNITS
        if resolved_release is not None:
            result.attrs["ensembl_release"] = resolved_release
        if resolved_species is not None:
            result.attrs["species"] = resolved_species
        if resolved_assembly is not None:
            result.attrs["assembly"] = resolved_assembly
        return result


def prepare_transcript_abundance(
    transcript_tpm: Mapping[str, Any] | pd.DataFrame | None = None,
    *,
    transcript_translation: Mapping[str, Any] | pd.DataFrame | Any | None = None,
    translation_units: str | None = None,
    translation_column: str | None = None,
    alpha: float | None = None,
    ensembl_release: int | None = None,
    species: str | None = None,
    assembly: str | None = None,
    transcript_id_column: str | None = None,
    tpm_column: str | None = None,
) -> PreparedTranscriptAbundance:
    """Parse and validate transcript TPM and translation efficiency tables once for reuse across batches.

    Used internally by :func:`predict_protein_synthesis_rate` and directly by
    streaming proteome extraction so 200k-transcript tables are normalized once
    instead of once per peptide bucket.

    Returns
    -------
    PreparedTranscriptAbundance
    """
    if transcript_translation is None:
        if translation_units is not None:
            raise ValueError(
                "translation_units was provided without transcript_translation."
            )
        if translation_column is not None:
            raise ValueError(
                "translation_column was provided without transcript_translation."
            )
        resolved_units: str | None = None
    else:
        resolved_units = _resolve_translation_units(
            transcript_translation,
            translation_units=translation_units,
            translation_column=translation_column,
        )

    if alpha is not None and resolved_units not in (
        LN_TRANSLATION_EFFICIENCY_UNITS,
        LOG2_TRANSLATION_EFFICIENCY_UNITS,
    ):
        if resolved_units == LINEAR_TRANSLATION_RATE_UNITS:
            raise ValueError(
                "alpha applies only to log translation efficiency inputs "
                "(ln_translation_efficiency or log2_translation_efficiency), "
                "not already-linear linear_translation_rate."
            )
        if resolved_units in (
            LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
            RELATIVE_TRANSLATION_WEIGHT_UNITS,
        ):
            raise ValueError(
                "alpha applies only to log translation efficiency inputs "
                "(ln_translation_efficiency or log2_translation_efficiency), not "
                "ln_compositional_regression_residual scores or relative weights "
                "(which use exp(score))."
            )
    alpha_val = (
        DEFAULT_TRANSLATION_EFFICIENCY_ALPHA
        if alpha is None
        else _validate_finite_number("alpha", alpha)
    )
    if ensembl_release is not None:
        ensembl_release = _coerce_ensembl_release_int(ensembl_release, label="expected")
    expected_species = normalize_species_name(species) if species is not None else None
    expected_assembly = assembly.strip() if isinstance(assembly, str) and assembly.strip() else None

    version_maps: list[tuple[str, dict[str, str]]] = []
    release_items: list[tuple[str, int | None]] = [("expected", ensembl_release)]
    species_items: list[tuple[str, str | None]] = [("expected", expected_species)]
    assembly_items: list[tuple[str, str | None]] = [("expected", expected_assembly)]

    tpm_map: dict[str, float | None] | None = None
    if transcript_tpm is not None:
        tpm_map, tpm_versions, _, tpm_release, tpm_species, tpm_assembly = (
            _coerce_transcript_scalar_map(
                transcript_tpm,
                label="transcript_tpm",
                value_candidates=_TPM_COLUMN_CANDIDATES,
                explicit_id_col=transcript_id_column,
                explicit_val_col=tpm_column,
                nonnegative=True,
            )
        )
        version_maps.append(("transcript_tpm", tpm_versions))
        release_items.append(("transcript_tpm", tpm_release))
        species_items.append(("transcript_tpm", tpm_species))
        assembly_items.append(("transcript_tpm", tpm_assembly))

    relative_mode = resolved_units in (
        LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
        RELATIVE_TRANSLATION_WEIGHT_UNITS,
    )
    ln_mode = resolved_units == LN_TRANSLATION_EFFICIENCY_UNITS
    log2_mode = resolved_units == LOG2_TRANSLATION_EFFICIENCY_UNITS

    score_map: dict[str, float | None] | None = None
    rate_map: dict[str, float | None] | None = None
    reason_map: dict[str, str] = {}
    has_reason_column = False
    score_source_attrs: dict[Any, Any] = {}

    if transcript_translation is not None and resolved_units is not None:
        src_frame = (
            transcript_translation.frame
            if hasattr(transcript_translation, "frame")
            and isinstance(transcript_translation.frame, pd.DataFrame)
            else transcript_translation
        )
        if isinstance(src_frame, pd.DataFrame):
            has_reason_column = "unavailable_reason" in src_frame.columns
            score_source_attrs = dict(src_frame.attrs)
            if (
                alpha is None
                and resolved_units in (LN_TRANSLATION_EFFICIENCY_UNITS, LOG2_TRANSLATION_EFFICIENCY_UNITS)
                and "topiary_translation_efficiency_alpha" in score_source_attrs
            ):
                alpha_val = _validate_finite_number(
                    "alpha", score_source_attrs["topiary_translation_efficiency_alpha"]
                )

        if resolved_units == LOG2_TRANSLATION_EFFICIENCY_UNITS:
            score_map, tr_versions, reason_map, tr_release, tr_species, tr_assembly = (
                _coerce_transcript_scalar_map(
                    transcript_translation,
                    label="transcript_translation",
                    value_candidates=_LOG2_TRANSLATION_EFFICIENCY_COLUMN_CANDIDATES,
                    explicit_id_col=transcript_id_column,
                    explicit_val_col=translation_column,
                    nonnegative=False,
                )
            )
            rate_map = {
                tid: (None if val is None else 2.0 ** (alpha_val * val))
                for tid, val in score_map.items()
            }
        elif resolved_units == LN_TRANSLATION_EFFICIENCY_UNITS:
            score_map, tr_versions, reason_map, tr_release, tr_species, tr_assembly = (
                _coerce_transcript_scalar_map(
                    transcript_translation,
                    label="transcript_translation",
                    value_candidates=_LN_TRANSLATION_EFFICIENCY_COLUMN_CANDIDATES,
                    explicit_id_col=transcript_id_column,
                    explicit_val_col=translation_column,
                    nonnegative=False,
                )
            )
            rate_map = {
                tid: (None if val is None else math.exp(alpha_val * val))
                for tid, val in score_map.items()
            }
        elif resolved_units == LINEAR_TRANSLATION_RATE_UNITS:
            rate_map, tr_versions, reason_map, tr_release, tr_species, tr_assembly = (
                _coerce_transcript_scalar_map(
                    transcript_translation,
                    label="transcript_translation",
                    value_candidates=_TRANSLATION_RATE_COLUMN_CANDIDATES,
                    explicit_id_col=transcript_id_column,
                    explicit_val_col=translation_column,
                    nonnegative=True,
                )
            )
        elif resolved_units == RELATIVE_TRANSLATION_WEIGHT_UNITS or (
            resolved_units == LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS
            and isinstance(src_frame, pd.DataFrame)
            and RELATIVE_TRANSLATION_WEIGHT_COLUMN in src_frame.columns
            and translation_column is None
        ):
            rate_map, tr_versions, reason_map, tr_release, tr_species, tr_assembly = (
                _coerce_transcript_scalar_map(
                    transcript_translation,
                    label="transcript_translation",
                    value_candidates=_RELATIVE_TRANSLATION_WEIGHT_COLUMN_CANDIDATES,
                    explicit_id_col=transcript_id_column,
                    explicit_val_col=translation_column,
                    nonnegative=True,
                )
            )
            if (
                isinstance(src_frame, pd.DataFrame)
                and _find_column_optional(
                    src_frame,
                    None,
                    (LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN,),
                    label="transcript_translation ln_translation_efficiency_residual",
                )
                is not None
            ):
                score_map, _, _, _, _, _ = _coerce_transcript_scalar_map(
                    src_frame,
                    label="transcript_translation",
                    value_candidates=(LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN,),
                    explicit_id_col=transcript_id_column,
                    explicit_val_col=None,
                    nonnegative=False,
                )
        else:
            # LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS raw residuals -> exp(score)
            score_map, tr_versions, reason_map, tr_release, tr_species, tr_assembly = (
                _coerce_transcript_scalar_map(
                    transcript_translation,
                    label="transcript_translation",
                    value_candidates=_LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN_CANDIDATES,
                    explicit_id_col=transcript_id_column,
                    explicit_val_col=translation_column,
                    nonnegative=False,
                )
            )
            rate_map = {
                tid: (None if val is None else math.exp(val))
                for tid, val in score_map.items()
            }

        version_maps.append(("transcript_translation", tr_versions))
        release_items.append(("transcript_translation", tr_release))
        species_items.append(("transcript_translation", tr_species))
        assembly_items.append(("transcript_translation", tr_assembly))

    if relative_mode:
        rate_out_col = RELATIVE_TRANSLATION_WEIGHT_COLUMN
        score_out_col = LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN
        synth_out_col = RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN
    elif ln_mode:
        rate_out_col = TRANSLATION_RATE_COLUMN
        score_out_col = LN_TRANSLATION_EFFICIENCY_COLUMN
        synth_out_col = PROTEIN_SYNTHESIS_RATE_COLUMN
    else:
        rate_out_col = TRANSLATION_RATE_COLUMN
        score_out_col = LOG2_TRANSLATION_EFFICIENCY_COLUMN
        synth_out_col = PROTEIN_SYNTHESIS_RATE_COLUMN

    return PreparedTranscriptAbundance(
        tpm_map=tpm_map,
        rate_map=rate_map,
        score_map=score_map,
        reason_map=reason_map,
        has_reason_column=has_reason_column,
        resolved_units=resolved_units,
        relative_mode=relative_mode,
        ln_mode=ln_mode,
        log2_mode=log2_mode,
        alpha_val=alpha_val,
        rate_out_col=rate_out_col,
        score_out_col=score_out_col,
        synth_out_col=synth_out_col,
        version_maps=tuple(version_maps),
        release_items=tuple(release_items),
        species_items=tuple(species_items),
        assembly_items=tuple(assembly_items),
        score_source_attrs=score_source_attrs,
    )


def predict_protein_synthesis_rate(
    peptide_transcripts: pd.DataFrame | Mapping[str, Iterable[str]],
    transcript_tpm: Mapping[str, Any] | pd.DataFrame | None = None,
    *,
    transcript_translation: Mapping[str, Any] | pd.DataFrame | Any | None = None,
    translation_units: str | None = None,
    translation_column: str | None = None,
    alpha: float | None = None,
    ensembl_release: int | None = None,
    species: str | None = None,
    assembly: str | None = None,
    require_release_match: bool = True,
    exclude_noncoding: bool = True,
    peptide_column: str = "peptide",
    transcript_id_column: str | None = None,
    tpm_column: str | None = None,
    biotype_column: str | None = None,
) -> pd.DataFrame:
    """Predict per-peptide mRNA TPM and nascent protein synthesis rate across coding transcripts.

    Uses a single ``transcript_translation`` input paired with explicit
    ``ln_`` / ``log2_`` / ``linear_`` scale semantics so callers never have to
    guess base-*e* vs. base-2 vs. linear transforms:

    - **Self-describing tables** (such as ``orfdata.load_translation_table()``,
      :func:`load_orfdata_translation_table`, or
      :func:`predict_orfdata_translation_weights`) carry their own ``units``
      metadata and dispatch automatically with ``transcript_translation=table``.
    - **Untagged DataFrames** with one canonical column
      (``ln_translation_efficiency_residual``, ``ln_translation_efficiency``,
      ``log2_translation_efficiency``, ``translation_rate``, or
      ``relative_translation_weight``) infer the matching scale automatically.
    - **Bare ``{transcript_id: float}`` mappings** require explicit
      ``translation_units=...`` (Topiary refuses to guess between base *e*,
      base 2, and linear).

    Supported scales:

    1. ``"ln_compositional_regression_residual"`` (also accepting ``orfdata 0.85.x``
       ``"compositional_regression_residual"``; RiboNN and ``orfdata`` CPU
       translation model natural-log CLR residuals): applies ``exp(score)`` per
       transcript (or reuses precomputed ``relative_translation_weight`` when
       present) and emits ``peptide_tpm``, ``relative_translation_weight``,
       ``ln_translation_efficiency_residual``, and
       ``relative_protein_synthesis_rate`` (weighted TPM, never labeled as
       absolute copies per cell per hour).
    2. ``"relative_translation_weight"``: pre-exponentiated dimensionless
       weights emitting ``relative_translation_weight`` and
       ``relative_protein_synthesis_rate``.
    3. ``"ln_translation_efficiency"`` (UTR-LM translation efficiency heads,
       Cao-RF, MTtrans Ribo-seq ``ln(RPF / mRNA)``): applies
       ``exp(alpha * score)`` and emits ``peptide_tpm``, ``translation_rate``,
       ``ln_translation_efficiency``, and ``protein_synthesis_rate``.
    4. ``"log2_translation_efficiency"`` (classical paired Ribo-seq
       ``log2(RPF / mRNA)`` from Ingolia / Xtail / DeltaTE / RiboDiff):
       applies ``2^(alpha * score)`` and emits ``peptide_tpm``,
       ``translation_rate``, ``log2_translation_efficiency``, and
       ``protein_synthesis_rate``.
    5. ``"linear_translation_rate"`` (also accepting ``"linear_rate"``; direct
       paired Ribo-seq ``RPF / mRNA`` or calibrated synthesis rate): uses
       supplied non-negative linear rates directly and emits ``peptide_tpm``,
       ``translation_rate``, ``log2_translation_efficiency`` (``NaN``), and
       ``protein_synthesis_rate``.
    6. ``"linear_mean_ribosome_load"`` / ``"mean_ribosome_load"`` (Optimus
       5-Prime, FramePool, UTR-LM mean ribosome load head): rejected loudly so
       linear ribosomes/mRNA are never exponentiated.

    Missingness and scope rules:

    - **RNA mode** (``transcript_tpm is not None``): a transcript lacking a
      finite rate/weight (such as an unannotated 5' UTR) contributes neutral
      ``1.0`` inside the synthesis sum so expressed candidates are not dropped,
      while ``translation_rate`` / ``relative_translation_weight`` and the log
      efficiency / residual summary remain explicitly ``NaN`` when no encoding
      transcript has an estimate.
    - **DNA-only mode** (``transcript_tpm is None``): ``peptide_tpm`` and
      ``protein_synthesis_rate`` / ``relative_protein_synthesis_rate`` stay
      ``NaN``.
    - **Scope validation** (``require_release_match=True``): checks matching
      ``species``, ``assembly``, ``ensembl_release``, and transcript versions
      before stripping Ensembl versions, and rejects conflicting or unsupported
      ``units``.

    Parameters
    ----------
    peptide_transcripts : pandas.DataFrame or mapping
        Mapping ``{peptide: iterable_of_transcript_ids}`` or DataFrame with
        ``peptide`` and ``transcript_id`` columns (plus optional ``biotype`` /
        ``transcript_biotype`` or boolean ``is_coding``).
    transcript_tpm : mapping or pandas.DataFrame, optional
        Transcript-level linear TPM. ``None`` selects DNA-only mode.
    transcript_translation : mapping, pandas.DataFrame, or orfdata TranslationTable, optional
        Transcript-level translation efficiency scores, residuals, linear
        rates, or relative weights.
    translation_units : str, optional
        Explicit scale for *transcript_translation*: one of
        ``"ln_compositional_regression_residual"``,
        ``"ln_translation_efficiency"``, ``"log2_translation_efficiency"``,
        ``"linear_translation_rate"``, or ``"relative_translation_weight"``
        (also accepting ``"compositional_regression_residual"`` and
        ``"linear_rate"``). Optional when *transcript_translation* carries
        ``units`` metadata or an unambiguous canonical column; required for
        bare mappings.
    translation_column : str, optional
        Explicit value column override when *transcript_translation* is a
        DataFrame.
    alpha : float, optional
        Exponent scaling factor valid only with ``"ln_translation_efficiency"``
        (``exp(alpha * score)``) or ``"log2_translation_efficiency"``
        (``2^(alpha * score)``).
    ensembl_release : int, optional
        Expected Ensembl release verified across all transcript inputs.
    species : str, optional
        Expected species verified across inputs that declare ``species``.
    assembly : str, optional
        Expected genome assembly verified across inputs that declare ``assembly``.
    require_release_match : bool, default True
        When ``True``, reject conflicting ``species``/``assembly``/
        ``ensembl_release`` metadata, conflicting transcript versions, and
        zero transcript-ID overlap.
    exclude_noncoding : bool, default True
        Exclude retained-intron, NMD, and non-coding transcripts when
        ``biotype`` or ``is_coding`` is supplied in *peptide_transcripts*.
    peptide_column : str, default "peptide"
        Peptide column name in *peptide_transcripts*.
    transcript_id_column : str, optional
        Explicit transcript ID column override.
    tpm_column, biotype_column : str, optional
        Explicit column name overrides for TPM and biotype tables.

    Returns
    -------
    pandas.DataFrame
        One row per peptide with mRNA TPM, translation rate/weight, synthesis
        rate, and matched/missing transcript counts.
    """
    prepared = prepare_transcript_abundance(
        transcript_tpm=transcript_tpm,
        transcript_translation=transcript_translation,
        translation_units=translation_units,
        translation_column=translation_column,
        alpha=alpha,
        ensembl_release=ensembl_release,
        species=species,
        assembly=assembly,
        transcript_id_column=transcript_id_column,
        tpm_column=tpm_column,
    )
    return prepared.predict(
        peptide_transcripts,
        require_release_match=require_release_match,
        exclude_noncoding=exclude_noncoding,
        peptide_column=peptide_column,
        transcript_id_column=transcript_id_column,
        biotype_column=biotype_column,
    )


def attach_protein_synthesis_rate(
    predictions: pd.DataFrame | Any,
    peptide_transcripts: pd.DataFrame | Mapping[str, Iterable[str]],
    transcript_tpm: Mapping[str, Any] | pd.DataFrame | None = None,
    *,
    transcript_translation: Mapping[str, Any] | pd.DataFrame | Any | None = None,
    translation_units: str | None = None,
    translation_column: str | None = None,
    alpha: float | None = None,
    ensembl_release: int | None = None,
    species: str | None = None,
    assembly: str | None = None,
    require_release_match: bool = True,
    exclude_noncoding: bool = True,
    peptide_column: str = "peptide",
    transcript_id_column: str | None = None,
    tpm_column: str | None = None,
    biotype_column: str | None = None,
    include_counts: bool = False,
):
    """Attach peptide-level mRNA TPM and nascent protein synthesis rate columns.

    Attaches ``peptide_tpm``, ``translation_rate``,
    ``log2_translation_efficiency`` (or ``ln_translation_efficiency``), and
    ``protein_synthesis_rate`` for calibrated/log-ratio inputs, or
    ``peptide_tpm``, ``relative_translation_weight``,
    ``ln_translation_efficiency_residual``, and
    ``relative_protein_synthesis_rate`` in
    ``ln_compositional_regression_residual`` / ``relative_translation_weight``
    mode. Accepts either a :class:`pandas.DataFrame` or a
    :class:`~topiary.TopiaryResult` and returns the same container type without
    mutating the input in place.
    """
    from .result import TopiaryResult

    is_result = isinstance(predictions, TopiaryResult)
    df = predictions.df if is_result else predictions
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"predictions must be a DataFrame or TopiaryResult, got {type(predictions).__name__}."
        )
    if peptide_column not in df.columns:
        raise ValueError(
            f"peptide_column {peptide_column!r} not found in predictions DataFrame."
        )

    synth_df = predict_protein_synthesis_rate(
        peptide_transcripts,
        transcript_tpm=transcript_tpm,
        transcript_translation=transcript_translation,
        translation_units=translation_units,
        translation_column=translation_column,
        alpha=alpha,
        ensembl_release=ensembl_release,
        species=species,
        assembly=assembly,
        require_release_match=require_release_match,
        exclude_noncoding=exclude_noncoding,
        peptide_column=peptide_column,
        transcript_id_column=transcript_id_column,
        tpm_column=tpm_column,
        biotype_column=biotype_column,
    )
    attach_cols = [
        col
        for col in synth_df.columns
        if col != peptide_column
        and (
            include_counts
            or not col.startswith("n_")
        )
    ]

    indexed_synth = synth_df.set_index(peptide_column)
    out = df.copy(deep=False)
    pep_series = out[peptide_column]
    # Compute one peptide indexer across all attached synthesis columns (#982).
    pos = indexed_synth.index.get_indexer(pd.Index(pep_series))
    found = pos >= 0
    found_idx = np.flatnonzero(found)
    matched_pos = pos[found_idx]
    n_out = len(out)
    for col in attach_cols:
        src = indexed_synth[col]
        if pd.api.types.is_float_dtype(src.dtype):
            arr = np.full(n_out, np.nan, dtype=np.float64)
            if len(found_idx):
                arr[found_idx] = src.to_numpy(dtype=np.float64, copy=False)[matched_pos]
            out[col] = arr
        elif pd.api.types.is_integer_dtype(src.dtype) and not pd.api.types.is_bool_dtype(src.dtype):
            if len(found_idx) == n_out:
                out[col] = src.to_numpy(copy=False)[matched_pos]
            else:
                arr_f = np.full(n_out, np.nan, dtype=np.float64)
                if len(found_idx):
                    arr_f[found_idx] = src.to_numpy(dtype=np.float64, na_value=np.nan)[matched_pos]
                out[col] = arr_f
        else:
            arr_obj = np.full(n_out, np.nan, dtype=object)
            if len(found_idx):
                arr_obj[found_idx] = src.to_numpy(dtype=object, copy=False)[matched_pos]
            out[col] = pd.Series(arr_obj, index=out.index, dtype=object)
    out.attrs = dict(df.attrs)
    for attr_key in (
        "topiary_translation_efficiency_alpha",
        "ensembl_release",
        "species",
        "assembly",
        "translation_score_units",
        "units",
        "model",
        "model_version",
        "training_revision",
        "panel",
        "transfer",
    ):
        if attr_key in synth_df.attrs:
            out.attrs[attr_key] = synth_df.attrs[attr_key]

    if isinstance(predictions, TopiaryResult):
        return TopiaryResult(out, predictions.metadata)
    return out


def _resolve_orfdata_attr(orfdata_mod: Any, *names: str) -> Any:
    """Look up a function/symbol on top-level ``orfdata`` or ``orfdata.translation``."""
    for name in names:
        val = getattr(orfdata_mod, name, None)
        if val is not None:
            return val
    try:
        submod = getattr(orfdata_mod, "translation", None)
        if submod is None and getattr(orfdata_mod, "__file__", None):
            import importlib

            submod = importlib.import_module("orfdata.translation")
    except Exception:
        submod = None
    if submod is not None:
        for name in names:
            val = getattr(submod, name, None)
            if val is not None:
                return val
    return None


def _resolve_orfdata_scope(
    orfdata_mod: Any,
    norm_species: str,
    assembly: str | None,
    ensembl_release: int | None,
) -> tuple[str, int]:
    """Resolve explicit or uniquely pinned (assembly, ensembl_release) for orfdata."""
    if assembly is not None and ensembl_release is not None:
        clean_asm = assembly.strip()
        if not clean_asm:
            raise ValueError("assembly must be a non-empty string.")
        return clean_asm, ensembl_release

    releases_fn = _resolve_orfdata_attr(orfdata_mod, "translation_releases")
    if releases_fn is None:
        raise ValueError(
            "Explicit assembly and ensembl_release are required for "
            "orfdata.load_translation_table()."
        )
    candidates = []
    for entry in releases_fn():
        entry_sp = normalize_species_name(str(entry.get("species", "")))
        if entry_sp != norm_species:
            continue
        if assembly is not None and str(entry.get("assembly", "")) != assembly.strip():
            continue
        if ensembl_release is not None and int(entry.get("ensembl_release", -1)) != ensembl_release:
            continue
        candidates.append((str(entry["assembly"]), int(entry["ensembl_release"])))
    unique = sorted(set(candidates))
    if len(unique) == 1:
        return unique[0]
    if not unique:
        raise ValueError(
            f"No pinned orfdata translation release matches species={norm_species!r}, "
            f"assembly={assembly!r}, ensembl_release={ensembl_release!r}."
        )
    raise ValueError(
        f"Multiple pinned orfdata translation releases match species={norm_species!r}: "
        f"{unique}. Specify assembly=... and ensembl_release=... explicitly."
    )


_PANEL_PREFIXES = (
    "ln_translation_efficiency_residual_",
    "ln_translation_efficiency_",
    "translation_efficiency_residual_",
    "translation_efficiency_",
    "te_",
)


def _strip_panel_prefix(name: str) -> str:
    for prefix in _PANEL_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def _resolve_panel_name(panel: str | None, cell_type: str | None) -> str:
    if panel is not None and cell_type is not None:
        p_clean = panel.strip()
        c_clean = cell_type.strip()
        if _strip_panel_prefix(p_clean) != _strip_panel_prefix(c_clean):
            raise ValueError(
                f"Conflicting panel={panel!r} and cell_type={cell_type!r}; pass only one."
            )
    selected = panel if panel is not None else cell_type
    if selected is None:
        return "mean"
    cleaned = selected.strip()
    if not cleaned or cleaned.lower() == "mean":
        return "mean"
    return cleaned


def load_orfdata_translation_table(
    species: str = "human",
    *,
    assembly: str | None = None,
    ensembl_release: int | None = None,
    panel: str | None = None,
    cell_type: str | None = None,
    download: bool = False,
    cache_root: str | Path | None = None,
    path: str | Path | None = None,
    alpha: float | None = None,
) -> pd.DataFrame:
    """Load precomputed transcript-level translation predictions from ``orfdata``.

    Connects to ``orfdata>=0.85.0``'s :func:`orfdata.load_translation_table`
    (RiboNN precomputed reference tables with
    ``units="ln_compositional_regression_residual"`` or ``orfdata 0.85.x``
    ``"compositional_regression_residual"``), while supporting tables in
    ``units="ln_translation_efficiency"`` (``exp(alpha * score)``),
    ``units="log2_translation_efficiency"`` (``2^(alpha * score)``), and
    ``units="linear_translation_rate"`` (or ``"linear_rate"``).

    Unit semantics:

    - For ``units="ln_compositional_regression_residual"`` (also accepting
      ``orfdata 0.85.x`` ``"compositional_regression_residual"``): preserves
      the native transcript score in ``ln_translation_efficiency_residual`` and
      computes dimensionless
      ``relative_translation_weight = exp(ln_translation_efficiency_residual)``.
      Does **not** apply ``2^(alpha * score)`` or claim an independently
      calibrated absolute ``translation_rate``. Pass the returned DataFrame
      directly to ``predict_protein_synthesis_rate(..., transcript_translation=table)``.
    - For ``units="ln_translation_efficiency"`` (UTR-LM translation efficiency
      heads, Cao-RF, MTtrans Ribo-seq tasks): preserves
      ``ln_translation_efficiency`` and computes
      ``translation_rate = exp(alpha * score)``.
    - For ``units="log2_translation_efficiency"`` (classical paired Ribo-seq
      ``log2(RPF / mRNA)``): preserves ``log2_translation_efficiency`` and
      computes ``translation_rate = 2^(alpha * score)``.
    - Preserves ``transcript_version``, ``versioned_transcript_id``,
      ``unavailable_reason``, ``missing_5utr``, ``transfer``, ``species``,
      ``assembly``, ``ensembl_release``, ``model``, ``model_version``,
      ``units``, and ``panel`` so version checks happen before Ensembl
      version stripping.
    - Rejects ``units="linear_mean_ribosome_load"`` / ``"mean_ribosome_load"``,
      unknown score ``units``, unknown tissue panels, and release or assembly
      mismatches.

    Parameters
    ----------
    species : str, default "human"
        Species name normalized via ``pyensembl.normalize_species_name``
        (e.g. ``"human"``, ``"mouse"``, ``"dog"``).
    assembly : str, optional
        Genome assembly (e.g. ``"GRCh38"``, ``"GRCm39"``, ``"ROS_Cfam_1.0"``).
        Auto-resolved only when ``orfdata.translation_releases()`` has a single
        unambiguous release for *species* (and required when *path* is supplied).
    ensembl_release : int, optional
        Ensembl release number (e.g. ``115``).
    panel : str, optional
        Tissue / cell-line panel to select (e.g. ``"HepG2"``, ``"K562"``,
        ``"ln_translation_efficiency_residual_HepG2"``, or upstream
        ``"te_HepG2"``). Defaults to ``"mean"``.
    cell_type : str, optional
        Alias for *panel*.
    download : bool, default False
        Forwarded to ``orfdata.load_translation_table(download=...)``.
    cache_root : str or Path, optional
        Optional DataCache root override forwarded to ``orfdata``.
    path : str or Path, optional
        Optional local Parquet file path forwarded to
        ``orfdata.load_translation_table(path=...)``.
    alpha : float, optional
        Scaling exponent valid only for ``log2_translation_efficiency``
        (``2^(alpha * score)``) or ``ln_translation_efficiency``
        (``exp(alpha * score)``) tables. Rejected on
        ``ln_compositional_regression_residual`` and
        ``linear_translation_rate`` tables.

    Returns
    -------
    pandas.DataFrame
        Normalized transcript-level DataFrame ready for
        :func:`predict_protein_synthesis_rate` /
        :func:`attach_protein_synthesis_rate`.

    Raises
    ------
    NotImplementedError
        If the installed ``orfdata`` package does not expose
        ``load_translation_table`` (requires ``orfdata>=0.85.0``).
    ValueError
        On ``linear_mean_ribosome_load`` / ``mean_ribosome_load`` or unknown
        score ``units``, unknown panel names, or scope mismatches.
    """
    import orfdata

    norm_species = normalize_species_name(species)
    selected_panel = _resolve_panel_name(panel, cell_type)
    if ensembl_release is not None:
        ensembl_release = _coerce_ensembl_release_int(ensembl_release, label="requested")
    alpha_val = (
        DEFAULT_TRANSLATION_EFFICIENCY_ALPHA
        if alpha is None
        else _validate_finite_number("alpha", alpha)
    )
    custom_alpha = alpha is not None and not math.isclose(
        alpha_val, DEFAULT_TRANSLATION_EFFICIENCY_ALPHA, rel_tol=0.0, abs_tol=1e-12
    )

    table_loader = _resolve_orfdata_attr(orfdata, "load_translation_table")
    if table_loader is not None:
        include_tissues = selected_panel != "mean"
        if path is not None:
            if assembly is None or ensembl_release is None:
                raise ValueError(
                    "Explicit assembly and ensembl_release are required when loading a "
                    "local translation table path."
                )
            resolved_assembly, resolved_release = assembly.strip(), ensembl_release
        else:
            resolved_assembly, resolved_release = _resolve_orfdata_scope(
                orfdata, norm_species, assembly, ensembl_release
            )
        load_kwargs: dict[str, Any] = {
            "species": norm_species,
            "assembly": resolved_assembly,
            "ensembl_release": resolved_release,
            "include_tissues": include_tissues,
        }
        if path is not None:
            load_kwargs["path"] = path
        else:
            load_kwargs["download"] = download
            if cache_root is not None:
                load_kwargs["cache_root"] = cache_root
        loaded = table_loader(**load_kwargs)
        raw_df = (
            loaded.frame.reset_index(drop=True)
            if hasattr(loaded, "frame") and isinstance(loaded.frame, pd.DataFrame)
            else loaded
        )
        if not isinstance(raw_df, pd.DataFrame):
            raise TypeError(
                f"orfdata.load_translation_table returned {type(loaded).__name__}, "
                "expected TranslationTable or DataFrame."
            )
        return _normalize_orfdata_translation_frame(
            raw_df,
            species=norm_species,
            assembly=resolved_assembly,
            ensembl_release=resolved_release,
            selected_panel=selected_panel,
            alpha=alpha,
        )

    # Compatibility path for older or custom/mocked orfdata exposing
    # load_translation_rate / load_translation_efficiency.
    legacy_loader = getattr(orfdata, "load_translation_rate", None) or getattr(
        orfdata, "load_translation_efficiency", None
    )
    if legacy_loader is None:
        raise NotImplementedError(
            f"Installed orfdata {getattr(orfdata, '__version__', 'unknown')} does not expose "
            "load_translation_table() (requires orfdata>=0.85.0; tracked in #936 / "
            "openvax/orfdata#282). Upgrade orfdata or pass "
            "transcript_translation=... with translation_units=... directly to "
            "predict_protein_synthesis_rate()."
        )
    legacy_kwargs: dict[str, Any] = {"species": norm_species}
    if ensembl_release is not None:
        legacy_kwargs["ensembl_release"] = ensembl_release
    if selected_panel != "mean":
        legacy_kwargs["cell_type"] = selected_panel
    table = legacy_loader(**legacy_kwargs)
    if not isinstance(table, pd.DataFrame):
        raise TypeError(
            f"orfdata translation loader returned {type(table).__name__}, expected DataFrame."
        )
    stated_units_raw = _extract_translation_units(table, label="orfdata translation table")
    if stated_units_raw is not None:
        stated_units = _normalize_translation_units(
            stated_units_raw,
            context="orfdata translation table",
            allow_relative_weight=False,
        )
        if stated_units in (
            LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
            LN_TRANSLATION_EFFICIENCY_UNITS,
        ):
            return _normalize_orfdata_translation_frame(
                table,
                species=norm_species,
                assembly=assembly,
                ensembl_release=ensembl_release,
                selected_panel=selected_panel,
                alpha=alpha,
            )

    id_col = _pick_column(table, None, _TRANSCRIPT_ID_CANDIDATES, label="orfdata transcript_id")
    out = table.copy()
    if id_col != "transcript_id":
        out["transcript_id"] = out[id_col]
    out["transcript_id"] = out["transcript_id"].map(normalize_transcript_id)

    explicit_panel = None if selected_panel == "mean" else selected_panel
    rate_col = (
        _find_column_optional(
            out, None, _TRANSLATION_RATE_COLUMN_CANDIDATES, label="orfdata translation_rate"
        )
        if explicit_panel is None
        else None
    )
    log2_col = _find_column_optional(
        out,
        explicit_panel,
        _LOG2_TRANSLATION_EFFICIENCY_COLUMN_CANDIDATES,
        label="orfdata log2_translation_efficiency",
    )

    if explicit_panel is not None or custom_alpha:
        if log2_col is None:
            if custom_alpha and rate_col is not None:
                raise ValueError(
                    f"alpha={alpha_val} cannot be applied when orfdata returns only linear "
                    f"{rate_col!r} without a log2_translation_efficiency column."
                )
            log2_col = _pick_column(
                out,
                explicit_panel,
                _LOG2_TRANSLATION_EFFICIENCY_COLUMN_CANDIDATES,
                label="orfdata log2_translation_efficiency",
            )
        out[LOG2_TRANSLATION_EFFICIENCY_COLUMN] = pd.to_numeric(out[log2_col], errors="coerce")
        out[TRANSLATION_RATE_COLUMN] = np.power(
            2.0, alpha_val * out[LOG2_TRANSLATION_EFFICIENCY_COLUMN]
        )
        out.attrs = dict(table.attrs)
        out.attrs["units"] = LOG2_TRANSLATION_EFFICIENCY_UNITS
        out.attrs["translation_score_units"] = LOG2_TRANSLATION_EFFICIENCY_UNITS
        out.attrs["topiary_translation_efficiency_alpha"] = alpha_val
    elif rate_col is not None:
        out[TRANSLATION_RATE_COLUMN] = pd.to_numeric(out[rate_col], errors="coerce")
        out.attrs = dict(table.attrs)
        out.attrs["units"] = LINEAR_TRANSLATION_RATE_UNITS
        out.attrs["translation_score_units"] = LINEAR_TRANSLATION_RATE_UNITS
    else:
        log2_col = _pick_column(
            out,
            None,
            _LOG2_TRANSLATION_EFFICIENCY_COLUMN_CANDIDATES,
            label="orfdata log2_translation_efficiency",
        )
        out[LOG2_TRANSLATION_EFFICIENCY_COLUMN] = pd.to_numeric(out[log2_col], errors="coerce")
        out[TRANSLATION_RATE_COLUMN] = np.power(
            2.0, alpha_val * out[LOG2_TRANSLATION_EFFICIENCY_COLUMN]
        )
        out.attrs = dict(table.attrs)
        out.attrs["units"] = LOG2_TRANSLATION_EFFICIENCY_UNITS
        out.attrs["translation_score_units"] = LOG2_TRANSLATION_EFFICIENCY_UNITS
        out.attrs["topiary_translation_efficiency_alpha"] = alpha_val

    if ensembl_release is not None:
        stated = _extract_ensembl_release(out, label="orfdata translation table")
        if stated is not None and stated != ensembl_release:
            raise ValueError(
                f"orfdata translation table Ensembl release {stated} does not match "
                f"requested release {ensembl_release}."
            )
    return out


def _normalize_orfdata_translation_frame(
    raw_df: pd.DataFrame,
    *,
    species: str,
    assembly: str | None,
    ensembl_release: int | None,
    selected_panel: str,
    alpha: float | None,
) -> pd.DataFrame:
    """Validate scope/units and convert a released orfdata translation frame."""
    stated_units_raw = _extract_translation_units(raw_df, label="orfdata translation table")
    if stated_units_raw is None:
        raise ValueError(
            "orfdata translation table is missing required 'units' metadata."
        )
    stated_units = _normalize_translation_units(
        stated_units_raw,
        context="orfdata translation table",
        allow_relative_weight=False,
    )

    stated_species = _extract_single_string_meta(
        raw_df,
        keys=("species",),
        label="orfdata translation table",
        field_name="species",
        normalize_species=True,
    )
    if stated_species is not None and stated_species != species:
        raise ValueError(
            f"orfdata translation table species {stated_species!r} does not match "
            f"requested species {species!r}."
        )
    stated_assembly = _extract_single_string_meta(
        raw_df,
        keys=("assembly",),
        label="orfdata translation table",
        field_name="assembly",
    )
    if assembly is not None and stated_assembly is not None and stated_assembly != assembly:
        raise ValueError(
            f"orfdata translation table assembly {stated_assembly!r} does not match "
            f"requested assembly {assembly!r}."
        )
    stated_release = _extract_ensembl_release(raw_df, label="orfdata translation table")
    if ensembl_release is not None and stated_release is not None and stated_release != ensembl_release:
        raise ValueError(
            f"orfdata translation table Ensembl release {stated_release} does not match "
            f"requested release {ensembl_release}."
        )

    out = raw_df.copy().reset_index(drop=True)
    id_col = _pick_column(out, None, _TRANSCRIPT_ID_CANDIDATES, label="orfdata transcript_id")
    ver_col = "transcript_version" if "transcript_version" in out.columns else None
    stables: list[str] = []
    versions: list[Any] = []
    versioned_ids: list[str] = []
    for raw_tid, raw_ver in zip(
        out[id_col].tolist(),
        out[ver_col].tolist() if ver_col is not None else [None] * len(out),
        strict=True,
    ):
        stable, ver = _split_transcript_id_and_version(raw_tid, raw_ver)
        stables.append(stable)
        versions.append(ver if ver is not None else pd.NA)
        versioned_ids.append(_format_versioned_transcript_id(stable, ver))
    out["transcript_id"] = stables
    out["transcript_version"] = versions
    out["versioned_transcript_id"] = versioned_ids

    if selected_panel == "mean":
        score_col = _pick_column(
            out,
            None,
            (
                "mean_ln_translation_efficiency_residual",
                "ln_translation_efficiency_residual",
                "mean_translation_efficiency_residual",
                "translation_efficiency_residual",
                "ln_translation_efficiency",
                "natural_log_translation_efficiency",
                "log2_translation_efficiency",
                "mean_predicted_te",
                "mean_te",
                "predicted_te",
                "te_residual",
                "te_log",
                "log_te",
            ),
            label="orfdata mean translation score",
        )
        panel_label = "mean"
    else:
        tissue_cols = sorted(
            str(c)
            for c in out.columns
            if isinstance(c, str) and any(c.startswith(prefix) for prefix in _PANEL_PREFIXES)
        )
        available_panels = sorted({_strip_panel_prefix(c) for c in tissue_cols})
        bare_panel = _strip_panel_prefix(selected_panel)
        matched_col: str | None = None
        for prefix in _PANEL_PREFIXES:
            candidate_col = f"{prefix}{bare_panel}"
            if candidate_col in out.columns:
                matched_col = candidate_col
                break
        if matched_col is None and selected_panel in out.columns:
            matched_col = selected_panel
        if matched_col is None:
            raise ValueError(
                f"Unknown orfdata translation panel {selected_panel!r}; "
                f"available tissue panels: {available_panels}."
            )
        score_col = matched_col
        panel_label = bare_panel

    out.attrs = dict(raw_df.attrs)
    if stated_units == LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS:
        if alpha is not None:
            raise ValueError(
                "alpha applies only to log translation efficiency ratio inputs, not "
                "units='ln_compositional_regression_residual' scores (which transform via "
                "exp(score) into dimensionless relative_translation_weight)."
            )
        scores = pd.to_numeric(out[score_col], errors="coerce").astype("float64")
        out[LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN] = scores
        out[RELATIVE_TRANSLATION_WEIGHT_COLUMN] = np.exp(scores).astype("float64")
    elif stated_units == LN_TRANSLATION_EFFICIENCY_UNITS:
        alpha_val = (
            DEFAULT_TRANSLATION_EFFICIENCY_ALPHA
            if alpha is None
            else _validate_finite_number("alpha", alpha)
        )
        scores = pd.to_numeric(out[score_col], errors="coerce").astype("float64")
        out[LN_TRANSLATION_EFFICIENCY_COLUMN] = scores
        out[TRANSLATION_RATE_COLUMN] = np.exp(alpha_val * scores).astype("float64")
        out.attrs["topiary_translation_efficiency_alpha"] = alpha_val
    elif stated_units == LOG2_TRANSLATION_EFFICIENCY_UNITS:
        alpha_val = (
            DEFAULT_TRANSLATION_EFFICIENCY_ALPHA
            if alpha is None
            else _validate_finite_number("alpha", alpha)
        )
        scores = pd.to_numeric(out[score_col], errors="coerce").astype("float64")
        out[LOG2_TRANSLATION_EFFICIENCY_COLUMN] = scores
        out[TRANSLATION_RATE_COLUMN] = np.power(2.0, alpha_val * scores).astype("float64")
        out.attrs["topiary_translation_efficiency_alpha"] = alpha_val
    else:
        if alpha is not None:
            raise ValueError(
                f"alpha={alpha} cannot be applied to linear_translation_rate translation tables."
            )
        rate_col = _pick_column(
            out, None, _TRANSLATION_RATE_COLUMN_CANDIDATES, label="orfdata translation_rate"
        )
        out[TRANSLATION_RATE_COLUMN] = pd.to_numeric(out[rate_col], errors="coerce").astype("float64")

    if "units" in out.columns:
        out["units"] = stated_units
    out["panel"] = panel_label
    out.attrs["species"] = stated_species or species
    if stated_assembly or assembly:
        out.attrs["assembly"] = stated_assembly or assembly
    if stated_release is not None or ensembl_release is not None:
        out.attrs["ensembl_release"] = (
            stated_release if stated_release is not None else ensembl_release
        )
    out.attrs["units"] = stated_units
    out.attrs["translation_score_units"] = stated_units
    out.attrs["panel"] = panel_label
    for meta_col in ("model", "model_version", "training_revision"):
        meta_val = _extract_single_string_meta(
            out, keys=(meta_col,), label="orfdata translation table", field_name=meta_col
        )
        if meta_val is not None:
            out.attrs[meta_col] = meta_val
    if "transfer" in out.columns and not out["transfer"].dropna().empty:
        transfers: set[bool] = set()
        for raw_val in out["transfer"].dropna().tolist():
            if isinstance(raw_val, (bool, np.bool_)):
                transfers.add(bool(raw_val))
            elif isinstance(raw_val, str):
                token = raw_val.strip().lower()
                if token in {"true", "1", "yes"}:
                    transfers.add(True)
                elif token in {"false", "0", "no"}:
                    transfers.add(False)
                else:
                    raise ValueError(f"Invalid boolean value in 'transfer' column: {raw_val!r}")
            elif isinstance(raw_val, (int, np.integer)) and raw_val in (0, 1):
                transfers.add(bool(raw_val))
            elif isinstance(raw_val, (float, np.floating)) and raw_val in (0.0, 1.0):
                transfers.add(bool(raw_val))
            else:
                raise ValueError(f"Invalid boolean value in 'transfer' column: {raw_val!r}")
        if len(transfers) == 1:
            out.attrs["transfer"] = next(iter(transfers))
    return out


def predict_orfdata_translation_weights(
    transcripts: pd.DataFrame,
    *,
    species: str = "human",
    panel: str | None = None,
    model: Any = None,
    model_mode: str = "auto",
    weight_alpha: float = 1.0,
    assembly: str | None = None,
    ensembl_release: int | None = None,
    download: bool = False,
    cache_root: str | Path | None = None,
) -> pd.DataFrame:
    """Score spliced mRNA transcripts with ``orfdata``'s CPU translation model into ``exp(score)`` weights.

    Validates each row before batch scoring so unscored transcripts (such as
    missing 5' UTRs or ambiguous nucleotides) remain in the output with
    explicit ``NaN`` scores and ``unavailable_reason`` rather than failing the
    entire batch. Preserves native ``ln_translation_efficiency_residual`` scores
    alongside dimensionless
    ``relative_translation_weight = exp(weight_alpha * ln_translation_efficiency_residual)``
    and scope metadata.

    Parameters
    ----------
    transcripts : pandas.DataFrame
        Unique transcript rows with ``transcript_id``, ``tx_sequence``,
        ``utr5_size``, and ``cds_size`` (in nucleotides, including the terminal
        stop codon in ``cds_size``).
    species : str, default "human"
        Target species (e.g. ``"human"``, ``"mouse"``, ``"dog"``, or any
        non-human mammal supported via ``model_mode="joint"`` / ``"auto"``).
    panel : str, optional
        Cell-line panel column (e.g. ``"HepG2"``, ``"K562"``). Defaults to
        ``"mean"``. Not valid for cross-species transfer.
    model : object, optional
        Preloaded ``orfdata`` CPU translation model reused across worker
        batches. When omitted, loads via ``orfdata``.
    model_mode : {"auto", "simple", "joint"}, default "auto"
        Model variant selection: ``"simple"`` uses a single-species human or
        mouse fit; ``"joint"`` uses the joint human+mouse fit (averaging human
        and mouse mean residuals with ``transfer=True`` for other mammals such
        as dog); ``"auto"`` selects ``"simple"`` on human/mouse and ``"joint"``
        on other mammals.
    weight_alpha : float, default 1.0
        Optional damping exponent applied inside
        ``exp(weight_alpha * ln_translation_efficiency_residual)`` (for example
        ``0.5`` to dampen atypical-UTR somatic neoantigen variance).
    assembly : str, optional
        Optional genome assembly label recorded in provenance metadata.
    ensembl_release : int, optional
        Optional Ensembl release number recorded in provenance metadata.
    download : bool, default False
        Forwarded to ``orfdata`` model loading when *model* is not supplied.
    cache_root : str or Path, optional
        Optional DataCache root override forwarded to ``orfdata``.

    Returns
    -------
    pandas.DataFrame
        Transcript-level DataFrame with ``transcript_id``,
        ``transcript_version``, ``versioned_transcript_id``,
        ``ln_translation_efficiency_residual``,
        ``relative_translation_weight``, ``unavailable_reason``, and model /
        scope provenance columns and ``attrs``.
    """
    import orfdata

    if not isinstance(transcripts, pd.DataFrame):
        raise TypeError(
            f"transcripts must be a pandas DataFrame, got {type(transcripts).__name__}."
        )
    required_cols = {"transcript_id", "tx_sequence", "utr5_size", "cds_size"}
    missing_cols = sorted(required_cols - set(transcripts.columns))
    if missing_cols:
        raise ValueError(
            f"transcripts DataFrame missing required spliced-transcript columns: {missing_cols}."
        )
    if model_mode not in ("auto", "simple", "joint"):
        raise ValueError(
            f"model_mode must be 'auto', 'simple', or 'joint', got {model_mode!r}."
        )
    alpha_val = _validate_finite_number("weight_alpha", weight_alpha)
    if alpha_val < 0.0:
        raise ValueError(f"weight_alpha must be non-negative, got {weight_alpha!r}.")

    norm_species = normalize_species_name(species)
    native_map = {"homo_sapiens": "human", "mus_musculus": "mouse"}
    native_sp = native_map.get(norm_species)
    is_transfer = native_sp is None

    if model_mode == "simple" and is_transfer:
        raise ValueError(
            f"orfdata single-species CPU translation model supports human and mouse transcripts "
            f"(got species={species!r}); pass model_mode='joint' / 'auto' or use "
            "load_orfdata_translation_table() for cross-species transfer."
        )
    resolved_mode = (
        ("joint" if is_transfer else "simple") if model_mode == "auto" else model_mode
    )
    selected_panel = _resolve_panel_name(panel, None)
    if is_transfer and selected_panel != "mean":
        raise ValueError(
            f"Cross-species transfer for species={species!r} has no native tissue panels "
            f"(got panel={panel!r}); omit panel or pass panel='mean'."
        )
    if ensembl_release is not None:
        ensembl_release = _coerce_ensembl_release_int(ensembl_release, label="requested")

    if model is None:
        loader = _resolve_orfdata_attr(
            orfdata, "load_simple_translation_efficiency", "load_simple_te"
        )
        if loader is None:
            raise NotImplementedError(
                f"Installed orfdata {getattr(orfdata, '__version__', 'unknown')} does not expose "
                "a CPU translation model loader (requires orfdata>=0.85.0)."
            )
        load_kwargs: dict[str, Any] = {"download": download}
        if cache_root is not None:
            load_kwargs["cache_root"] = cache_root
        target_key = "joint" if resolved_mode == "joint" else str(native_sp)
        model = loader(target_key, **load_kwargs)

    exclusion_fn = _resolve_orfdata_attr(orfdata, "ribonn_exclusion")
    rows_df = transcripts.reset_index(drop=True).copy()
    if rows_df["transcript_id"].isna().any():
        raise ValueError("transcripts['transcript_id'] cannot contain missing values.")
    raw_tids = [str(v).strip() for v in rows_df["transcript_id"].tolist()]
    if any(not tid for tid in raw_tids):
        raise ValueError("transcripts['transcript_id'] cannot contain blank values.")
    if len(set(raw_tids)) != len(raw_tids):
        raise ValueError("transcripts['transcript_id'] values must be unique per batch.")

    reasons: list[str | None] = []
    valid_indices: list[int] = []
    cleaned_batch_rows: list[dict[str, Any]] = []
    for pos, (seq_raw, utr5_raw, cds_raw) in enumerate(
        zip(
            rows_df["tx_sequence"].tolist(),
            rows_df["utr5_size"].tolist(),
            rows_df["cds_size"].tolist(),
            strict=True,
        )
    ):
        if not isinstance(seq_raw, str) or not seq_raw.strip():
            reasons.append("missing_sequence")
            continue
        seq = seq_raw.strip().upper().replace("U", "T")
        if (
            isinstance(utr5_raw, (bool, np.bool_))
            or isinstance(cds_raw, (bool, np.bool_))
            or pd.isna(utr5_raw)
            or pd.isna(cds_raw)
        ):
            reasons.append("incomplete_cds")
            continue
        try:
            utr5_f = float(utr5_raw)
            cds_f = float(cds_raw)
        except (TypeError, ValueError):
            reasons.append("incomplete_cds")
            continue
        if (
            not math.isfinite(utr5_f)
            or not math.isfinite(cds_f)
            or not utr5_f.is_integer()
            or not cds_f.is_integer()
        ):
            reasons.append("incomplete_cds")
            continue
        utr5_int = int(utr5_f)
        cds_int = int(cds_f)
        if utr5_int < 0 or cds_int <= 0 or utr5_int + cds_int > len(seq):
            reasons.append("incomplete_cds")
            continue
        if exclusion_fn is not None:
            try:
                reason = exclusion_fn(seq, utr5_int, utr5_int + cds_int, norm_species)
            except ValueError:
                # Non-human/mouse/dog mammals still check 15-nt leader and canonical CDS via human rules.
                if utr5_int < 15:
                    reason = "missing_5utr"
                else:
                    reason = exclusion_fn(seq, utr5_int, utr5_int + cds_int, "homo_sapiens")
            if reason is not None:
                reasons.append(str(reason))
                continue
        reasons.append(None)
        valid_indices.append(pos)
        cleaned_batch_rows.append({
            "transcript_id": raw_tids[pos],
            "tx_sequence": seq,
            "utr5_size": utr5_int,
            "cds_size": cds_int,
        })

    mean_candidates = (
        "mean_ln_translation_efficiency_residual",
        "mean_translation_efficiency_residual",
        "mean_translation_efficiency",
        "mean_te",
    )

    residual_scores = np.full(len(rows_df), np.nan, dtype="float64")
    human_transfer_scores: np.ndarray | None = (
        np.full(len(rows_df), np.nan, dtype="float64") if is_transfer else None
    )
    mouse_transfer_scores: np.ndarray | None = (
        np.full(len(rows_df), np.nan, dtype="float64") if is_transfer else None
    )
    if cleaned_batch_rows:
        batch_df = pd.DataFrame(cleaned_batch_rows)
        if is_transfer:
            pred_human = model.predict(batch_df, species="human")
            pred_mouse = model.predict(batch_df, species="mouse")
            h_col = next((c for c in mean_candidates if c in pred_human.columns), None)
            m_col = next((c for c in mean_candidates if c in pred_mouse.columns), None)
            if h_col is None or m_col is None:
                raise ValueError(
                    "orfdata CPU translation model prediction frame missing mean score column "
                    f"(tried {mean_candidates})."
                )
            h_vals = pd.to_numeric(pred_human[h_col], errors="coerce").to_numpy(dtype="float64")
            m_vals = pd.to_numeric(pred_mouse[m_col], errors="coerce").to_numpy(dtype="float64")
            assert human_transfer_scores is not None and mouse_transfer_scores is not None
            for out_idx, hv, mv in zip(valid_indices, h_vals, m_vals, strict=True):
                human_transfer_scores[out_idx] = hv
                mouse_transfer_scores[out_idx] = mv
                residual_scores[out_idx] = 0.5 * (hv + mv)
            panel_label = "mean"
        else:
            try:
                pred_df = model.predict(batch_df, species=native_sp)
            except TypeError:
                pred_df = model.predict(batch_df)
            if selected_panel == "mean":
                score_col = next((c for c in mean_candidates if c in pred_df.columns), None)
                if score_col is None:
                    raise ValueError(
                        "orfdata CPU translation model prediction frame missing mean score column "
                        f"(tried {mean_candidates}); available: {list(pred_df.columns)}"
                    )
                panel_label = "mean"
            else:
                bare = _strip_panel_prefix(selected_panel)
                if bare in pred_df.columns:
                    score_col = bare
                    panel_label = bare
                elif selected_panel in pred_df.columns:
                    score_col = selected_panel
                    panel_label = bare
                else:
                    avail = [
                        str(c)
                        for c in pred_df.columns
                        if c not in mean_candidates
                    ]
                    raise ValueError(
                        f"Unknown orfdata CPU translation model panel {selected_panel!r}; "
                        f"available panels: {avail}."
                    )
            scored_vals = pd.to_numeric(pred_df[score_col], errors="coerce").to_numpy(dtype="float64")
            for out_idx, val in zip(valid_indices, scored_vals, strict=True):
                residual_scores[out_idx] = val
    else:
        panel_label = "mean" if selected_panel == "mean" else _strip_panel_prefix(selected_panel)

    stables: list[str] = []
    versions: list[Any] = []
    versioned_ids: list[str] = []
    for raw_tid in raw_tids:
        stable, ver = _split_transcript_id_and_version(raw_tid)
        stables.append(stable)
        versions.append(ver if ver is not None else pd.NA)
        versioned_ids.append(_format_versioned_transcript_id(stable, ver))

    model_name = str(getattr(model, "name", resolved_mode))
    model_version = str(getattr(model, "model_version", ""))
    training_revision = getattr(model, "training_revision", None)

    out_dict: dict[str, Any] = {
        "transcript_id": stables,
        "transcript_version": versions,
        "versioned_transcript_id": versioned_ids,
        LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN: residual_scores,
        RELATIVE_TRANSLATION_WEIGHT_COLUMN: np.exp(alpha_val * residual_scores).astype("float64"),
        "unavailable_reason": [r if r is not None else pd.NA for r in reasons],
        "species": norm_species,
        "model": model_name,
        "model_version": model_version,
        "training_revision": training_revision if training_revision is not None else pd.NA,
        "units": LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
        "panel": panel_label,
        "transfer": is_transfer,
    }
    if is_transfer and human_transfer_scores is not None and mouse_transfer_scores is not None:
        out_dict["human_mean_ln_translation_efficiency_residual"] = human_transfer_scores
        out_dict["mouse_mean_ln_translation_efficiency_residual"] = mouse_transfer_scores
    out = pd.DataFrame(out_dict)
    if assembly is not None:
        out["assembly"] = assembly.strip()
    if ensembl_release is not None:
        out["ensembl_release"] = ensembl_release
    out.attrs = {
        "species": norm_species,
        "model": model_name,
        "model_version": model_version,
        "units": LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
        "translation_score_units": LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
        "panel": panel_label,
        "transfer": is_transfer,
        "topiary_translation_weight_alpha": alpha_val,
    }
    if training_revision is not None:
        out.attrs["training_revision"] = training_revision
    if assembly is not None:
        out.attrs["assembly"] = assembly.strip()
    if ensembl_release is not None:
        out.attrs["ensembl_release"] = ensembl_release
    return out


def hla_c_locus_weight(c_weight: float = DEFAULT_HLA_C_WEIGHT):
    """Build the canonical MHC locus weight ``where(mhc_gene.eq("C"), c_weight, 1.0)``.

    Parameters
    ----------
    c_weight : float, default 0.35
        Multiplicative weight applied to gene ``"C"`` (HLA-C) rows; all other
        loci and missing/unparseable alleles receive ``1.0``.

    Returns
    -------
    WhereExpr
        Standard conditional DSL expression round-tripping through
        :func:`topiary.ranking.parse`.
    """
    from .ranking.base import mhc_gene
    from .ranking.ops import where

    w = _validate_finite_number("c_weight", c_weight)
    if w < 0.0:
        raise ValueError(f"c_weight must be non-negative, got {c_weight!r}")
    return where(mhc_gene.eq("C"), w, 1.0)


def odds_synthesis_expression(
    *,
    presentation_method: str | None = "mhcflurry",
    locus_c_weight: float = DEFAULT_HLA_C_WEIGHT,
    max_p: float = DEFAULT_ODDS_MAX_P,
    abundance_column: str | None = None,
    rate_column: str | None = None,
    dna_only: bool = False,
):
    """Build the uncompressed odds-space presentation × synthesis rate DSL expression.

    RNA mode (default)::

        where(mhc_gene.eq("C"), c_weight, 1.0) * Presentation[method].score.odds(max_p) * (1 + Column(abundance_column)).log2()

    DNA-only mode (``dna_only=True``)::

        where(mhc_gene.eq("C"), c_weight, 1.0) * Presentation[method].score.odds(max_p) * Column(rate_column).fillna(1.0)

    Parameters
    ----------
    presentation_method : str or None, default "mhcflurry"
        Presentation predictor name, or ``None`` for unqualified ``Presentation.score``.
    locus_c_weight : float, default 0.35
        Multiplicative weight for gene ``"C"`` (HLA-C) rows.
    max_p : float, default 0.9999
        Upper probability clip in ``.odds(max_p)``.
    abundance_column : str, optional
        Abundance column to log2(1 + x)-scale in RNA mode (defaults to
        ``"protein_synthesis_rate"``; may also be
        ``"relative_protein_synthesis_rate"``,
        ``"alt_protein_synthesis_rate"``, ``"peptide_tpm"``, ``"alt_tpm"``, or
        ``"protein_abundance"``). Cannot be combined with ``dna_only=True``.
    rate_column : str, optional
        Rate/weight column used when ``dna_only=True`` (defaults to
        ``"translation_rate"``; pass ``"relative_translation_weight"`` for
        ``orfdata`` ``exp(score)`` weights). Cannot be combined with
        ``dna_only=False``.
    dna_only : bool, default False
        When ``True``, multiply by ``Column(rate_column).fillna(1.0)``
        instead of an RNA/synthesis abundance column.

    Returns
    -------
    DSLNode
        Standard composable DSL expression serializable via ``parse(repr(expr))``.
    """
    from .ranking.accessors import Presentation
    from .ranking.base import Column

    if dna_only and abundance_column is not None:
        raise ValueError("abundance_column cannot be specified when dna_only=True")
    if not dna_only and rate_column is not None:
        raise ValueError("rate_column applies only when dna_only=True")
    pres = Presentation[presentation_method].score if presentation_method else Presentation.score
    odds = pres.odds(max_p)
    locus = hla_c_locus_weight(locus_c_weight)
    if dna_only:
        r_col = TRANSLATION_RATE_COLUMN if rate_column is None else rate_column
        return locus * odds * Column(r_col).fillna(1.0)
    col = PROTEIN_SYNTHESIS_RATE_COLUMN if abundance_column is None else abundance_column
    return locus * odds * (1.0 + Column(col)).log2()


def inv_rank_synthesis_expression(
    *,
    presentation_methods: str | Iterable[str] | None = None,
    locus_c_weight: float = DEFAULT_HLA_C_WEIGHT,
    floor: float = DEFAULT_INV_RANK_FLOOR,
    weights: Iterable[float] | None = None,
    consensus: str = "geomean",
    abundance_column: str | None = None,
    rate_column: str | None = None,
    dna_only: bool = False,
):
    """Build the inverse-%rank (single-model or consensus) × synthesis rate DSL expression.

    Parameters
    ----------
    presentation_methods : str, iterable of str, or None, optional
        Single method name (e.g. ``"mhcflurry"``), multiple method names for
        multi-model consensus (e.g. ``("mhcflurry", "mhcprime")``), or ``None``
        for unqualified ``Presentation.rank``.
    locus_c_weight : float, default 0.35
        Multiplicative weight for gene ``"C"`` (HLA-C) rows.
    floor : float, default 0.01
        Stabilizing floor in ``1 / (max(rank, 0) + floor)``.
    weights : iterable of float, optional
        Optional per-method weights when *presentation_methods* lists multiple
        methods (NaN-skipping per-row weight renormalization).
    consensus : {'geomean', 'mean'}, default 'geomean'
        Multi-method consensus mode: ``'geomean'`` (Soft-AND via
        :func:`~topiary.ranking.inv_rank_geomean`) or ``'mean'`` (Soft-OR via
        :func:`~topiary.ranking.inv_rank_mean`).
    abundance_column : str, optional
        Abundance column to ``log2(1 + x)``-scale in RNA mode (defaults to
        ``"protein_synthesis_rate"``; may also be
        ``"relative_protein_synthesis_rate"``). Cannot be combined with
        ``dna_only=True``.
    rate_column : str, optional
        Rate/weight column used when ``dna_only=True`` (defaults to
        ``"translation_rate"``; pass ``"relative_translation_weight"`` for
        ``orfdata`` ``exp(score)`` weights). Cannot be combined with
        ``dna_only=False``.
    dna_only : bool, default False
        When ``True``, multiply by ``Column(rate_column).fillna(1.0)``
        instead of an RNA/synthesis abundance column.

    Returns
    -------
    DSLNode
        Standard composable DSL expression serializable via ``parse(repr(expr))``.
    """
    from .ranking.accessors import Presentation
    from .ranking.base import Column
    from .ranking.ops import inv_rank_geomean, inv_rank_mean

    if dna_only and abundance_column is not None:
        raise ValueError("abundance_column cannot be specified when dna_only=True")
    if not dna_only and rate_column is not None:
        raise ValueError("rate_column applies only when dna_only=True")
    if consensus not in ("geomean", "mean"):
        raise ValueError(f"consensus must be 'geomean' or 'mean', got {consensus!r}")

    if presentation_methods is None:
        if weights is not None:
            raise ValueError("weights requires multiple presentation_methods")
        rank_score = Presentation.rank.inv_rank(floor)
    elif isinstance(presentation_methods, str):
        if weights is not None:
            raise ValueError("weights requires multiple presentation_methods")
        rank_score = Presentation[presentation_methods].rank.inv_rank(floor)
    else:
        methods = list(presentation_methods)
        if not methods:
            raise ValueError("presentation_methods cannot be empty")
        if len(methods) == 1:
            if weights is not None:
                raise ValueError("weights requires multiple presentation_methods")
            rank_score = Presentation[methods[0]].rank.inv_rank(floor)
        else:
            rank_nodes = [Presentation[m].rank for m in methods]
            fn = inv_rank_geomean if consensus == "geomean" else inv_rank_mean
            rank_score = fn(*rank_nodes, floor=floor, weights=weights)

    locus = hla_c_locus_weight(locus_c_weight)
    if dna_only:
        r_col = TRANSLATION_RATE_COLUMN if rate_column is None else rate_column
        return locus * rank_score * Column(r_col).fillna(1.0)
    col = PROTEIN_SYNTHESIS_RATE_COLUMN if abundance_column is None else abundance_column
    return locus * rank_score * (1.0 + Column(col)).log2()
