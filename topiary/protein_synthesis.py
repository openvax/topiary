"""Standardized 4-quantity peptide abundance & nascent protein synthesis helpers (#862, #936, #946).

Implements lightweight, zero-GPU helpers aligned with the cross-repo OpenVax /
PIRL-UNC 4-quantity abundance vocabulary (``orfdata``, ``isovar``,
``tsamerge``, ``topiary``, ``vaxrank``, ``oncoref``, ``tsarun``):

1. ``tpm`` / ``peptide_tpm`` / ``alt_tpm`` -- mRNA abundance in linear TPM
   (``peptide_tpm = sum_{t: p in ORF(t)} TPM(t)`` over encoding coding
   transcripts, excluding retained-intron, NMD, and non-coding biotypes, with
   Ensembl release and transcript-version checks).
2. Per-mRNA translation efficiency and linear multiplier (turnover-free), with
   explicit base-$e$ vs. base-2 scale separation verified against upstream
   papers and source code:

   - ``translation_efficiency_residual`` (``units="compositional_regression_residual"``,
     from ``orfdata`` RiboNN and SimpleTE; natural-log CLR residual in
     ``CenikLab/TE_model`` / ``propr``) transforms via ``exp(score)`` into
     dimensionless ``relative_translation_weight``.
   - ``natural_log_translation_efficiency`` (``units="natural_log_translation_efficiency"``,
     natural-log ratio ``ln(RPF / mRNA)`` from UTR-LM TE heads, Cao-RF, and
     MTtrans Ribo-seq tasks) transforms via ``exp(alpha * score)`` into
     ``translation_rate``.
   - ``log2_translation_efficiency`` (``units="log2_translation_efficiency"``,
     classical base-2 ratio ``log2(RPF / mRNA)`` from paired Ribo-seq / Xtail /
     DeltaTE / RiboDiff) transforms via ``2^(alpha * score)`` into
     ``translation_rate``.
   - ``translation_rate`` (``units="linear_rate"``, independently calibrated
     linear proteins translated per mRNA from paired Ribo-seq ``RPF / mRNA``
     or pulse-SILAC).
   - Linear Mean Ribosome Load (``units="mean_ribosome_load"``, e.g., Optimus
     5-Prime, FramePool, UTR-LM MRL head) is rejected from log exponentiation.

   Missing estimates (such as unannotated 5' UTRs) stay ``NaN`` in tables and
   opt into neutrality with ``Column(...).fillna(1.0)`` in expressions.
3. ``protein_synthesis`` / ``alt_protein_synthesis`` (calibrated linear rates)
   and ``relative_protein_synthesis`` (weighted TPM
   ``sum_{t: p in ORF(t)} TPM(t) * exp(translation_efficiency_residual(t))``
   for ranking, never labeled as absolute protein copies per cell per hour).
   Both remain ``NaN`` in DNA-only mode (``transcript_tpm is None``).
4. ``protein_abundance`` -- reserved strictly for steady-state MS proteomics
   mass / copies per cell (``protein_synthesis * protein_half_life``,
   including turnover), where missing ``NaN`` is never conflated with ``0.0``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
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
NATURAL_LOG_TRANSLATION_EFFICIENCY_COLUMN = "natural_log_translation_efficiency"
PROTEIN_SYNTHESIS_COLUMN = "protein_synthesis"
ALT_PROTEIN_SYNTHESIS_COLUMN = "alt_protein_synthesis"
PROTEIN_ABUNDANCE_COLUMN = "protein_abundance"
TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN = "translation_efficiency_residual"
RELATIVE_TRANSLATION_WEIGHT_COLUMN = "relative_translation_weight"
RELATIVE_PROTEIN_SYNTHESIS_COLUMN = "relative_protein_synthesis"

COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS = "compositional_regression_residual"
NATURAL_LOG_TRANSLATION_EFFICIENCY_UNITS = "natural_log_translation_efficiency"
LOG2_TRANSLATION_EFFICIENCY_UNITS = "log2_translation_efficiency"
LINEAR_RATE_UNITS = "linear_rate"
SUPPORTED_ORFDATA_TRANSLATION_UNITS: frozenset[str] = frozenset({
    COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
    NATURAL_LOG_TRANSLATION_EFFICIENCY_UNITS,
    LOG2_TRANSLATION_EFFICIENCY_UNITS,
    LINEAR_RATE_UNITS,
})

#: All canonical abundance columns across the 4-quantity vocabulary.
ABUNDANCE_VOCABULARY_COLUMNS: tuple[str, ...] = (
    "tpm",
    "gene_tpm",
    "transcript_tpm",
    PEPTIDE_TPM_COLUMN,
    "alt_tpm",
    TRANSLATION_RATE_COLUMN,
    LOG2_TRANSLATION_EFFICIENCY_COLUMN,
    NATURAL_LOG_TRANSLATION_EFFICIENCY_COLUMN,
    TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN,
    RELATIVE_TRANSLATION_WEIGHT_COLUMN,
    PROTEIN_SYNTHESIS_COLUMN,
    ALT_PROTEIN_SYNTHESIS_COLUMN,
    RELATIVE_PROTEIN_SYNTHESIS_COLUMN,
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
_NATURAL_LOG_TRANSLATION_EFFICIENCY_COLUMN_CANDIDATES = (
    "natural_log_translation_efficiency",
    "ln_translation_efficiency",
    "te_log",
    "log_te",
    "translation_efficiency",
)
_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN_CANDIDATES = (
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


def _split_transcript_id_and_version(
    transcript_id: Any,
    explicit_version: Any = None,
) -> tuple[str, str | None]:
    """Extract canonical stable transcript ID and optional stated version before stripping."""
    from .ranking.kinds import is_stated

    if not is_stated(transcript_id):
        return "", None
    text = str(transcript_id).strip()
    if text.lower() == "na":
        return "", None
    upper = text.upper()
    embedded_version: str | None = None
    if upper.startswith("ENS"):
        match = _ENSEMBL_VERSION_RE.match(upper)
        if match is not None:
            embedded_version = match.group(2)
        stable = normalize_ensembl_id(upper, preserve_par_y=True).upper()
    else:
        stable = text
    explicit_clean = _clean_transcript_version(explicit_version)
    if (
        embedded_version is not None
        and explicit_clean is not None
        and embedded_version != explicit_clean
    ):
        raise ValueError(
            f"Conflicting transcript version for {transcript_id!r}: "
            f"ID carries .{embedded_version} while transcript_version={explicit_clean!r}."
        )
    return stable, explicit_clean if explicit_clean is not None else embedded_version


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


def _normalize_peptide_transcript_rows(
    peptide_transcripts: pd.DataFrame | Mapping[str, Iterable[str]],
    *,
    peptide_column: str,
    transcript_id_column: str | None,
    biotype_column: str | None,
    exclude_noncoding: bool,
) -> tuple[list[str], dict[str, list[str]], dict[str, str], int | None, str | None, str | None]:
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
    peptide_order: list[str] = []
    seen_peptides: set[str] = set()
    by_peptide: dict[str, list[str]] = {}
    seen_pairs: set[tuple[str, str]] = set()
    versions: dict[str, str] = {}

    if isinstance(peptide_transcripts, Mapping):
        for raw_pep, tids in peptide_transcripts.items():
            if not isinstance(raw_pep, str) or not raw_pep.strip():
                continue
            pep = raw_pep.strip()
            if pep not in seen_peptides:
                seen_peptides.add(pep)
                peptide_order.append(pep)
                by_peptide[pep] = []
            for raw_tid in tids:
                tid, ver = _split_transcript_id_and_version(raw_tid)
                if tid:
                    _record_version(versions, tid, ver, label="peptide_transcripts")
                    if (pep, tid) not in seen_pairs:
                        seen_pairs.add((pep, tid))
                        by_peptide[pep].append(tid)
        return peptide_order, by_peptide, versions, release, species, assembly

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

    peptides_col = peptide_transcripts[peptide_column].tolist()
    tids_col = peptide_transcripts[tid_col].tolist()
    vers_col = (
        peptide_transcripts["transcript_version"].tolist()
        if has_ver
        else [None] * len(peptides_col)
    )
    biotypes_col = (
        peptide_transcripts[resolved_biotype_col].tolist()
        if resolved_biotype_col is not None
        else [None] * len(peptides_col)
    )
    is_coding_col = (
        peptide_transcripts["is_coding"].tolist()
        if has_is_coding
        else [None] * len(peptides_col)
    )

    for raw_pep, raw_tid, raw_ver, bt, coding_flag in zip(
        peptides_col, tids_col, vers_col, biotypes_col, is_coding_col, strict=True
    ):
        if not isinstance(raw_pep, str) or not raw_pep.strip():
            continue
        pep = raw_pep.strip()
        if pep not in seen_peptides:
            seen_peptides.add(pep)
            peptide_order.append(pep)
            by_peptide[pep] = []
        if exclude_noncoding and not _is_coding_row(bt, coding_flag):
            continue
        tid, ver = _split_transcript_id_and_version(raw_tid, raw_ver)
        if tid:
            _record_version(versions, tid, ver, label="peptide_transcripts")
            if (pep, tid) not in seen_pairs:
                seen_pairs.add((pep, tid))
                by_peptide[pep].append(tid)

    return peptide_order, by_peptide, versions, release, species, assembly


def _reject_mrl_units(units: str, *, context: str) -> None:
    if units == "mean_ribosome_load":
        raise ValueError(
            f"Unsupported translation score units 'mean_ribosome_load' for {context}: "
            "Mean Ribosome Load (average ribosomes per mRNA from polysome profiling, "
            "e.g., Optimus 5-Prime, FramePool, or UTR-LM MRL heads) is already on a "
            "linear ribosome-count scale and must not be exponentiated as a log "
            "translation efficiency."
        )


def _validate_input_units(
    obj: Any,
    *,
    label: str,
    expected_units: str,
    guidance: Mapping[str, str],
) -> None:
    stated = _extract_translation_units(obj, label=label)
    if stated is None or stated == expected_units:
        return
    _reject_mrl_units(stated, context=label)
    hint = guidance.get(stated)
    if hint is not None:
        raise ValueError(hint)
    raise ValueError(
        f"Unsupported units {stated!r} for {label}; expected {expected_units!r}."
    )


def compute_protein_synthesis(
    peptide_transcripts: pd.DataFrame | Mapping[str, Iterable[str]],
    transcript_tpm: Mapping[str, Any] | pd.DataFrame | None = None,
    *,
    transcript_log2_translation_efficiency: Mapping[str, Any] | pd.DataFrame | None = None,
    transcript_natural_log_translation_efficiency: Mapping[str, Any] | pd.DataFrame | None = None,
    transcript_translation_rate: Mapping[str, Any] | pd.DataFrame | None = None,
    transcript_translation_efficiency_residual: Mapping[str, Any] | pd.DataFrame | Any | None = None,
    transcript_relative_translation_weight: Mapping[str, Any] | pd.DataFrame | None = None,
    alpha: float | None = None,
    ensembl_release: int | None = None,
    species: str | None = None,
    assembly: str | None = None,
    require_release_match: bool = True,
    exclude_noncoding: bool = True,
    peptide_column: str = "peptide",
    transcript_id_column: str | None = None,
    tpm_column: str | None = None,
    log2_translation_efficiency_column: str | None = None,
    natural_log_translation_efficiency_column: str | None = None,
    translation_rate_column: str | None = None,
    translation_efficiency_residual_column: str | None = None,
    relative_translation_weight_column: str | None = None,
    biotype_column: str | None = None,
) -> pd.DataFrame:
    """Compute per-peptide mRNA TPM and translation-weighted synthesis across coding transcripts.

    Supports four explicitly separated biophysical scales so base-e natural-log
    models, base-2 log ratios, linear rates, and dimensionless ranking weights
    are never conflated:

    1. **Relative ranking weight mode** (``transcript_translation_efficiency_residual``
       or ``transcript_relative_translation_weight``, for ``orfdata`` RiboNN and
       SimpleTE predictions in ``units="compositional_regression_residual"``,
       which live in natural-log CLR coordinates)::

           relative_translation_weight(t) = exp(translation_efficiency_residual(t))
           relative_protein_synthesis(p)  = sum_{t: p in ORF(t)} TPM(t) * weight_eff(t)

       Applies ``exp(score)`` per transcript **before** aggregation and emits
       ``peptide_tpm``, ``relative_translation_weight``,
       ``translation_efficiency_residual``, and ``relative_protein_synthesis``
       (weighted TPM, never labeled as absolute copies per cell per hour).
    2. **Natural-log translation efficiency mode**
       (``transcript_natural_log_translation_efficiency``, for models trained on
       natural-log ``ln(RPF / mRNA)`` such as UTR-LM TE heads, Cao-RF, and
       MTtrans Ribo-seq tasks)::

           translation_rate(t)  = exp(alpha * natural_log_translation_efficiency(t))
           protein_synthesis(p) = sum_{t: p in ORF(t)} TPM(t) * rate_eff(t)

       Emits ``peptide_tpm``, ``translation_rate``,
       ``natural_log_translation_efficiency``, and ``protein_synthesis``.
    3. **Base-2 log translation efficiency mode**
       (``transcript_log2_translation_efficiency``, for classical paired
       Ribo-seq ``log2(RPF / mRNA)`` from Ingolia / Xtail / DeltaTE / RiboDiff)::

           translation_rate(t)  = 2^(alpha * log2_translation_efficiency(t))
           protein_synthesis(p) = sum_{t: p in ORF(t)} TPM(t) * rate_eff(t)

       Emits ``peptide_tpm``, ``translation_rate``,
       ``log2_translation_efficiency``, and ``protein_synthesis``.
    4. **Calibrated linear translation rate mode**
       (``transcript_translation_rate``, direct ``RPF / mRNA`` or calibrated
       proteins translated per mRNA)::

           protein_synthesis(p) = sum_{t: p in ORF(t)} TPM(t) * rate_eff(t)

       Emits ``peptide_tpm``, ``translation_rate``,
       ``log2_translation_efficiency`` (``NaN``), and ``protein_synthesis``.

    All translation inputs are keyword-only so natural-log predictions can
    never be passed positionally into a base-2 slot.

    Missingness and scope rules:

    - **RNA mode** (``transcript_tpm is not None``): a transcript lacking a
      finite rate/weight (such as an unannotated 5' UTR) contributes neutral
      ``1.0`` inside the synthesis sum so expressed candidates are not dropped,
      while ``translation_rate`` / ``relative_translation_weight`` and the log
      efficiency / residual summary remain explicitly ``NaN`` when no encoding
      transcript has an estimate.
    - **DNA-only mode** (``transcript_tpm is None``): ``peptide_tpm`` and
      ``protein_synthesis`` / ``relative_protein_synthesis`` stay ``NaN``.
    - **Scope validation** (``require_release_match=True``): checks matching
      ``species``, ``assembly``, ``ensembl_release``, and transcript versions
      before stripping Ensembl versions, and rejects unknown or mismatched
      score ``units`` (including ``units="mean_ribosome_load"``).

    Parameters
    ----------
    peptide_transcripts : pandas.DataFrame or mapping
        Mapping ``{peptide: iterable_of_transcript_ids}`` or DataFrame with
        ``peptide`` and ``transcript_id`` columns (plus optional ``biotype`` /
        ``transcript_biotype`` or boolean ``is_coding``).
    transcript_tpm : mapping or pandas.DataFrame, optional
        Transcript-level linear TPM. ``None`` selects DNA-only mode.
    transcript_log2_translation_efficiency : mapping or pandas.DataFrame, optional
        Transcript-level base-2 log translation efficiency ``log2(RPF / mRNA)``
        (transforms via ``2^(alpha * score)``). Mutually exclusive with all
        other translation inputs.
    transcript_natural_log_translation_efficiency : mapping or pandas.DataFrame, optional
        Transcript-level natural-log translation efficiency ``ln(RPF / mRNA)``
        such as UTR-LM TE heads, Cao-RF, or MTtrans Ribo-seq tasks (transforms
        via ``exp(alpha * score)``).
    transcript_translation_rate : mapping or pandas.DataFrame, optional
        Transcript-level independently calibrated linear rate (non-negative
        proteins translated per mRNA).
    transcript_translation_efficiency_residual : mapping, pandas.DataFrame, or orfdata TranslationTable, optional
        Transcript-level natural-log compositional regression residuals
        (``units="compositional_regression_residual"`` from ``orfdata`` RiboNN
        or SimpleTE), converted per transcript via ``exp(score)`` before
        aggregation into ``relative_protein_synthesis``.
    transcript_relative_translation_weight : mapping or pandas.DataFrame, optional
        Transcript-level pre-exponentiated dimensionless relative weights
        (for example the DataFrame returned by
        :func:`load_orfdata_translation_rate` or
        :func:`predict_orfdata_translation_weights`).
    alpha : float, optional
        Exponent scaling factor valid only with
        *transcript_log2_translation_efficiency* (``2^(alpha * score)``) or
        *transcript_natural_log_translation_efficiency* (``exp(alpha * score)``).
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
    tpm_column, log2_translation_efficiency_column, natural_log_translation_efficiency_column, translation_rate_column, translation_efficiency_residual_column, relative_translation_weight_column, biotype_column : str, optional
        Explicit column name overrides for the corresponding tables.

    Returns
    -------
    pandas.DataFrame
        One row per peptide with mRNA TPM, translation rate/weight, synthesis,
        and matched/missing transcript counts.
    """
    provided_modes = [
        name
        for name, val in (
            ("transcript_log2_translation_efficiency", transcript_log2_translation_efficiency),
            (
                "transcript_natural_log_translation_efficiency",
                transcript_natural_log_translation_efficiency,
            ),
            ("transcript_translation_rate", transcript_translation_rate),
            (
                "transcript_translation_efficiency_residual",
                transcript_translation_efficiency_residual,
            ),
            (
                "transcript_relative_translation_weight",
                transcript_relative_translation_weight,
            ),
        )
        if val is not None
    ]
    if len(provided_modes) > 1:
        raise ValueError(
            f"Pass at most one translation input (got {', '.join(provided_modes)}; not both)."
        )
    has_log_ratio_input = (
        transcript_log2_translation_efficiency is not None
        or transcript_natural_log_translation_efficiency is not None
    )
    if alpha is not None and not has_log_ratio_input:
        if transcript_translation_rate is not None:
            raise ValueError(
                "alpha applies only to log translation efficiency inputs "
                "(transcript_log2_translation_efficiency or "
                "transcript_natural_log_translation_efficiency), not already-linear "
                "transcript_translation_rate."
            )
        if (
            transcript_translation_efficiency_residual is not None
            or transcript_relative_translation_weight is not None
        ):
            raise ValueError(
                "alpha applies only to log translation efficiency inputs "
                "(transcript_log2_translation_efficiency or "
                "transcript_natural_log_translation_efficiency), not "
                "compositional_regression_residual scores or relative weights "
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

    # Validate explicit score units before reading columns so natural-log residuals,
    # natural-log ratios, base-2 ratios, linear rates, and MRL cannot cross paths.
    if transcript_log2_translation_efficiency is not None:
        _validate_input_units(
            transcript_log2_translation_efficiency,
            label="transcript_log2_translation_efficiency",
            expected_units=LOG2_TRANSLATION_EFFICIENCY_UNITS,
            guidance={
                COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS: (
                    "transcript_log2_translation_efficiency expects base-2 log ratios "
                    "(2^(alpha * score)), not units='compositional_regression_residual'. "
                    "Pass transcript_translation_efficiency_residual=... or "
                    "transcript_relative_translation_weight=... to transform via exp(score) "
                    "into relative_protein_synthesis."
                ),
                NATURAL_LOG_TRANSLATION_EFFICIENCY_UNITS: (
                    "transcript_log2_translation_efficiency expects base-2 log ratios "
                    "(2^(alpha * score)), not units='natural_log_translation_efficiency'. "
                    "Pass transcript_natural_log_translation_efficiency=... to transform "
                    "via exp(alpha * score)."
                ),
            },
        )
    if transcript_natural_log_translation_efficiency is not None:
        _validate_input_units(
            transcript_natural_log_translation_efficiency,
            label="transcript_natural_log_translation_efficiency",
            expected_units=NATURAL_LOG_TRANSLATION_EFFICIENCY_UNITS,
            guidance={
                COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS: (
                    "transcript_natural_log_translation_efficiency expects natural-log "
                    "ratios ln(RPF / mRNA), not units='compositional_regression_residual'. "
                    "Pass transcript_translation_efficiency_residual=... or "
                    "transcript_relative_translation_weight=... for relative_protein_synthesis."
                ),
                LOG2_TRANSLATION_EFFICIENCY_UNITS: (
                    "transcript_natural_log_translation_efficiency expects natural-log "
                    "ratios (exp(alpha * score)), not units='log2_translation_efficiency'. "
                    "Pass transcript_log2_translation_efficiency=... instead."
                ),
            },
        )
    if transcript_translation_rate is not None:
        _validate_input_units(
            transcript_translation_rate,
            label="transcript_translation_rate",
            expected_units=LINEAR_RATE_UNITS,
            guidance={
                COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS: (
                    "transcript_translation_rate expects independently calibrated linear rates "
                    "(proteins per mRNA), not units='compositional_regression_residual' relative "
                    "weights. Pass transcript_relative_translation_weight=... or "
                    "transcript_translation_efficiency_residual=... instead."
                ),
                NATURAL_LOG_TRANSLATION_EFFICIENCY_UNITS: (
                    "transcript_translation_rate expects linear rates, not "
                    "units='natural_log_translation_efficiency'. Pass "
                    "transcript_natural_log_translation_efficiency=... instead."
                ),
                LOG2_TRANSLATION_EFFICIENCY_UNITS: (
                    "transcript_translation_rate expects linear rates, not "
                    "units='log2_translation_efficiency'. Pass "
                    "transcript_log2_translation_efficiency=... instead."
                ),
            },
        )
    if transcript_translation_efficiency_residual is not None:
        _validate_input_units(
            transcript_translation_efficiency_residual,
            label="transcript_translation_efficiency_residual",
            expected_units=COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
            guidance={},
        )
    if transcript_relative_translation_weight is not None:
        _validate_input_units(
            transcript_relative_translation_weight,
            label="transcript_relative_translation_weight",
            expected_units=COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
            guidance={},
        )

    (
        peptide_order,
        by_peptide,
        pt_versions,
        pt_release,
        pt_species,
        pt_assembly,
    ) = _normalize_peptide_transcript_rows(
        peptide_transcripts,
        peptide_column=peptide_column,
        transcript_id_column=transcript_id_column,
        biotype_column=biotype_column,
        exclude_noncoding=exclude_noncoding,
    )

    version_maps: list[tuple[str, dict[str, str]]] = [("peptide_transcripts", pt_versions)]
    release_items: list[tuple[str, int | None]] = [
        ("expected", ensembl_release),
        ("peptide_transcripts", pt_release),
    ]
    species_items: list[tuple[str, str | None]] = [
        ("expected", expected_species),
        ("peptide_transcripts", pt_species),
    ]
    assembly_items: list[tuple[str, str | None]] = [
        ("expected", expected_assembly),
        ("peptide_transcripts", pt_assembly),
    ]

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

    relative_mode = (
        transcript_translation_efficiency_residual is not None
        or transcript_relative_translation_weight is not None
    )
    natural_log_mode = transcript_natural_log_translation_efficiency is not None
    log2_map: dict[str, float | None] | None = None
    ln_map: dict[str, float | None] | None = None
    residual_map: dict[str, float | None] | None = None
    rate_map: dict[str, float | None] | None = None
    reason_map: dict[str, str] = {}
    has_reason_column = False
    score_source_attrs: dict[Any, Any] = {}

    if transcript_log2_translation_efficiency is not None:
        log2_map, log2_versions, reason_map, log2_release, log2_species, log2_assembly = (
            _coerce_transcript_scalar_map(
                transcript_log2_translation_efficiency,
                label="transcript_log2_translation_efficiency",
                value_candidates=_LOG2_TRANSLATION_EFFICIENCY_COLUMN_CANDIDATES,
                explicit_id_col=transcript_id_column,
                explicit_val_col=log2_translation_efficiency_column,
                nonnegative=False,
            )
        )
        rate_map = {
            tid: (None if val is None else 2.0 ** (alpha_val * val))
            for tid, val in log2_map.items()
        }
        version_maps.append(("transcript_log2_translation_efficiency", log2_versions))
        release_items.append(("transcript_log2_translation_efficiency", log2_release))
        species_items.append(("transcript_log2_translation_efficiency", log2_species))
        assembly_items.append(("transcript_log2_translation_efficiency", log2_assembly))
    elif transcript_natural_log_translation_efficiency is not None:
        ln_map, ln_versions, reason_map, ln_release, ln_species, ln_assembly = (
            _coerce_transcript_scalar_map(
                transcript_natural_log_translation_efficiency,
                label="transcript_natural_log_translation_efficiency",
                value_candidates=_NATURAL_LOG_TRANSLATION_EFFICIENCY_COLUMN_CANDIDATES,
                explicit_id_col=transcript_id_column,
                explicit_val_col=natural_log_translation_efficiency_column,
                nonnegative=False,
            )
        )
        rate_map = {
            tid: (None if val is None else math.exp(alpha_val * val))
            for tid, val in ln_map.items()
        }
        version_maps.append(("transcript_natural_log_translation_efficiency", ln_versions))
        release_items.append(("transcript_natural_log_translation_efficiency", ln_release))
        species_items.append(("transcript_natural_log_translation_efficiency", ln_species))
        assembly_items.append(("transcript_natural_log_translation_efficiency", ln_assembly))
    elif transcript_translation_rate is not None:
        rate_map, rate_versions, reason_map, rate_release, rate_species, rate_assembly = (
            _coerce_transcript_scalar_map(
                transcript_translation_rate,
                label="transcript_translation_rate",
                value_candidates=_TRANSLATION_RATE_COLUMN_CANDIDATES,
                explicit_id_col=transcript_id_column,
                explicit_val_col=translation_rate_column,
                nonnegative=True,
            )
        )
        version_maps.append(("transcript_translation_rate", rate_versions))
        release_items.append(("transcript_translation_rate", rate_release))
        species_items.append(("transcript_translation_rate", rate_species))
        assembly_items.append(("transcript_translation_rate", rate_assembly))
    elif transcript_translation_efficiency_residual is not None:
        src_frame = (
            transcript_translation_efficiency_residual.frame
            if hasattr(transcript_translation_efficiency_residual, "frame")
            and isinstance(transcript_translation_efficiency_residual.frame, pd.DataFrame)
            else transcript_translation_efficiency_residual
        )
        has_reason_column = (
            isinstance(src_frame, pd.DataFrame) and "unavailable_reason" in src_frame.columns
        )
        if isinstance(src_frame, pd.DataFrame):
            score_source_attrs = dict(src_frame.attrs)
        residual_map, res_versions, reason_map, res_release, res_species, res_assembly = (
            _coerce_transcript_scalar_map(
                transcript_translation_efficiency_residual,
                label="transcript_translation_efficiency_residual",
                value_candidates=_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN_CANDIDATES,
                explicit_id_col=transcript_id_column,
                explicit_val_col=translation_efficiency_residual_column,
                nonnegative=False,
            )
        )
        rate_map = {
            tid: (None if val is None else math.exp(val))
            for tid, val in residual_map.items()
        }
        version_maps.append(("transcript_translation_efficiency_residual", res_versions))
        release_items.append(("transcript_translation_efficiency_residual", res_release))
        species_items.append(("transcript_translation_efficiency_residual", res_species))
        assembly_items.append(("transcript_translation_efficiency_residual", res_assembly))
    elif transcript_relative_translation_weight is not None:
        if isinstance(transcript_relative_translation_weight, pd.DataFrame):
            has_reason_column = "unavailable_reason" in transcript_relative_translation_weight.columns
            score_source_attrs = dict(transcript_relative_translation_weight.attrs)
        rate_map, wt_versions, reason_map, wt_release, wt_species, wt_assembly = (
            _coerce_transcript_scalar_map(
                transcript_relative_translation_weight,
                label="transcript_relative_translation_weight",
                value_candidates=_RELATIVE_TRANSLATION_WEIGHT_COLUMN_CANDIDATES,
                explicit_id_col=transcript_id_column,
                explicit_val_col=relative_translation_weight_column,
                nonnegative=True,
            )
        )
        if (
            isinstance(transcript_relative_translation_weight, pd.DataFrame)
            and _find_column_optional(
                transcript_relative_translation_weight,
                translation_efficiency_residual_column,
                (TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN,),
                label="transcript_relative_translation_weight translation_efficiency_residual",
            )
            is not None
        ):
            residual_map, _, _, _, _, _ = _coerce_transcript_scalar_map(
                transcript_relative_translation_weight,
                label="transcript_relative_translation_weight",
                value_candidates=(TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN,),
                explicit_id_col=transcript_id_column,
                explicit_val_col=translation_efficiency_residual_column,
                nonnegative=False,
            )
        version_maps.append(("transcript_relative_translation_weight", wt_versions))
        release_items.append(("transcript_relative_translation_weight", wt_release))
        species_items.append(("transcript_relative_translation_weight", wt_species))
        assembly_items.append(("transcript_relative_translation_weight", wt_assembly))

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

    all_coding_tids = {tid for tids in by_peptide.values() for tid in tids}
    if require_release_match and all_coding_tids:
        for map_label, mapping in (
            ("transcript_tpm", tpm_map),
            ("transcript_log2_translation_efficiency", log2_map),
            ("transcript_natural_log_translation_efficiency", ln_map),
            ("transcript_translation_rate", rate_map if transcript_translation_rate is not None else None),
            (
                "transcript_translation_efficiency_residual",
                residual_map if transcript_translation_efficiency_residual is not None else None,
            ),
            (
                "transcript_relative_translation_weight",
                rate_map if transcript_relative_translation_weight is not None else None,
            ),
        ):
            if mapping is not None and len(mapping) > 0 and not (all_coding_tids & set(mapping)):
                raise ValueError(
                    f"Zero transcript ID overlap between peptide_transcripts and {map_label}; "
                    "check Ensembl release / transcript ID format (pass require_release_match=False to override)."
                )

    if relative_mode:
        score_map = residual_map
        rate_out_col = RELATIVE_TRANSLATION_WEIGHT_COLUMN
        score_out_col = TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN
        synth_out_col = RELATIVE_PROTEIN_SYNTHESIS_COLUMN
    elif natural_log_mode:
        score_map = ln_map
        rate_out_col = TRANSLATION_RATE_COLUMN
        score_out_col = NATURAL_LOG_TRANSLATION_EFFICIENCY_COLUMN
        synth_out_col = PROTEIN_SYNTHESIS_COLUMN
    else:
        score_map = log2_map
        rate_out_col = TRANSLATION_RATE_COLUMN
        score_out_col = LOG2_TRANSLATION_EFFICIENCY_COLUMN
        synth_out_col = PROTEIN_SYNTHESIS_COLUMN

    rows: list[dict[str, Any]] = []
    for pep in peptide_order:
        tids = by_peptide[pep]
        n_coding = len(tids)

        rate_matched = 0
        rate_missing = 0
        finite_rates: list[float] = []
        finite_scores: list[float] = []
        missing_reasons: list[str] = []
        for tid in tids:
            r_val = None if rate_map is None else rate_map.get(tid)
            if r_val is None:
                rate_missing += 1
                reason = reason_map.get(tid)
                if reason and reason not in missing_reasons:
                    missing_reasons.append(reason)
            else:
                rate_matched += 1
                finite_rates.append(r_val)
            if score_map is not None:
                s_val = score_map.get(tid)
                if s_val is not None:
                    finite_scores.append(s_val)

        if tpm_map is not None:
            tpm_sum = 0.0
            synthesis_sum = 0.0
            weighted_rate_num = 0.0
            weighted_rate_den = 0.0
            weighted_score_num = 0.0
            weighted_score_den = 0.0
            n_expressed = 0
            has_unmeasured_tpm = False
            for tid in tids:
                if tid in tpm_map:
                    raw_tpm = tpm_map[tid]
                    if raw_tpm is None:
                        has_unmeasured_tpm = True
                        continue
                    tpm = raw_tpm
                else:
                    tpm = 0.0
                if tpm > 0.0:
                    n_expressed += 1
                tpm_sum += tpm
                r_val = None if rate_map is None else rate_map.get(tid)
                # Missing/NaN rate or weight acts neutrally (1.0x) inside RNA synthesis summing.
                rate_eff = 1.0 if r_val is None else r_val
                synthesis_sum += tpm * rate_eff
                if r_val is not None and tpm > 0.0:
                    weighted_rate_num += tpm * r_val
                    weighted_rate_den += tpm
                if score_map is not None:
                    s_val = score_map.get(tid)
                    if s_val is not None and tpm > 0.0:
                        weighted_score_num += tpm * s_val
                        weighted_score_den += tpm

            if has_unmeasured_tpm:
                tpm_sum = float("nan")
                synthesis_sum = float("nan")
                eff_rate = (
                    sum(finite_rates) / len(finite_rates)
                    if finite_rates
                    else float("nan")
                )
                eff_score = (
                    sum(finite_scores) / len(finite_scores)
                    if score_map is not None and finite_scores
                    else float("nan")
                )
            else:
                if weighted_rate_den > 0.0:
                    eff_rate = weighted_rate_num / weighted_rate_den
                elif finite_rates:
                    eff_rate = sum(finite_rates) / len(finite_rates)
                else:
                    eff_rate = float("nan")

                if score_map is None:
                    eff_score = float("nan")
                elif weighted_score_den > 0.0:
                    eff_score = weighted_score_num / weighted_score_den
                elif finite_scores:
                    eff_score = sum(finite_scores) / len(finite_scores)
                else:
                    eff_score = float("nan")

            row_dict: dict[str, Any] = {
                peptide_column: pep,
                PEPTIDE_TPM_COLUMN: tpm_sum,
                rate_out_col: eff_rate,
                score_out_col: eff_score,
                synth_out_col: synthesis_sum,
                "n_encoding_coding_transcripts": n_coding,
                "n_expressed_coding_transcripts": n_expressed,
                "n_translation_rate_matched_transcripts": rate_matched,
                "n_translation_rate_missing_transcripts": rate_missing,
            }
        else:
            # DNA-only mode: peptide_tpm and synthesis stay NaN (no RNA measured).
            if not relative_mode and log2_map is not None:
                if finite_scores:
                    mean_score = sum(finite_scores) / len(finite_scores)
                    dna_rate = 2.0 ** (alpha_val * mean_score)
                else:
                    mean_score = float("nan")
                    dna_rate = float("nan")
            else:
                mean_score = (
                    sum(finite_scores) / len(finite_scores)
                    if score_map is not None and finite_scores
                    else float("nan")
                )
                # Transform (exp(score) / exp(alpha * score)) already applied per transcript.
                dna_rate = (
                    sum(finite_rates) / len(finite_rates)
                    if finite_rates
                    else float("nan")
                )
            row_dict = {
                peptide_column: pep,
                PEPTIDE_TPM_COLUMN: float("nan"),
                rate_out_col: dna_rate,
                score_out_col: mean_score,
                synth_out_col: float("nan"),
                "n_encoding_coding_transcripts": n_coding,
                "n_expressed_coding_transcripts": 0,
                "n_translation_rate_matched_transcripts": rate_matched,
                "n_translation_rate_missing_transcripts": rate_missing,
            }

        if has_reason_column or reason_map:
            row_dict["unavailable_reasons"] = (
                ";".join(missing_reasons) if missing_reasons else pd.NA
            )
        rows.append(row_dict)

    cols = [
        peptide_column,
        PEPTIDE_TPM_COLUMN,
        rate_out_col,
        score_out_col,
        synth_out_col,
        "n_encoding_coding_transcripts",
        "n_expressed_coding_transcripts",
        "n_translation_rate_matched_transcripts",
        "n_translation_rate_missing_transcripts",
    ]
    if has_reason_column or reason_map:
        cols.append("unavailable_reasons")
    result = pd.DataFrame(rows, columns=cols)
    for key in ("model", "model_version", "training_revision", "panel", "transfer"):
        if key in score_source_attrs:
            result.attrs[key] = score_source_attrs[key]
    if relative_mode:
        result.attrs["translation_score_units"] = COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS
        result.attrs["units"] = COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS
    elif transcript_natural_log_translation_efficiency is not None:
        result.attrs["topiary_translation_efficiency_alpha"] = alpha_val
        result.attrs["translation_score_units"] = NATURAL_LOG_TRANSLATION_EFFICIENCY_UNITS
    elif transcript_log2_translation_efficiency is not None:
        result.attrs["topiary_translation_efficiency_alpha"] = alpha_val
        result.attrs["translation_score_units"] = LOG2_TRANSLATION_EFFICIENCY_UNITS
    elif transcript_translation_rate is not None:
        result.attrs["translation_score_units"] = LINEAR_RATE_UNITS
    if resolved_release is not None:
        result.attrs["ensembl_release"] = resolved_release
    if resolved_species is not None:
        result.attrs["species"] = resolved_species
    if resolved_assembly is not None:
        result.attrs["assembly"] = resolved_assembly
    return result


def attach_protein_synthesis(
    predictions: pd.DataFrame | Any,
    peptide_transcripts: pd.DataFrame | Mapping[str, Iterable[str]],
    transcript_tpm: Mapping[str, Any] | pd.DataFrame | None = None,
    *,
    transcript_log2_translation_efficiency: Mapping[str, Any] | pd.DataFrame | None = None,
    transcript_natural_log_translation_efficiency: Mapping[str, Any] | pd.DataFrame | None = None,
    transcript_translation_rate: Mapping[str, Any] | pd.DataFrame | None = None,
    transcript_translation_efficiency_residual: Mapping[str, Any] | pd.DataFrame | Any | None = None,
    transcript_relative_translation_weight: Mapping[str, Any] | pd.DataFrame | None = None,
    alpha: float | None = None,
    ensembl_release: int | None = None,
    species: str | None = None,
    assembly: str | None = None,
    require_release_match: bool = True,
    exclude_noncoding: bool = True,
    peptide_column: str = "peptide",
    transcript_id_column: str | None = None,
    tpm_column: str | None = None,
    log2_translation_efficiency_column: str | None = None,
    natural_log_translation_efficiency_column: str | None = None,
    translation_rate_column: str | None = None,
    translation_efficiency_residual_column: str | None = None,
    relative_translation_weight_column: str | None = None,
    biotype_column: str | None = None,
    include_counts: bool = False,
):
    """Attach peptide-level mRNA TPM and translation-weighted synthesis columns.

    Attaches ``peptide_tpm``, ``translation_rate``,
    ``log2_translation_efficiency`` (or ``natural_log_translation_efficiency``),
    and ``protein_synthesis`` for calibrated/log-ratio inputs, or
    ``peptide_tpm``, ``relative_translation_weight``,
    ``translation_efficiency_residual``, and ``relative_protein_synthesis`` in
    ``compositional_regression_residual`` mode. Accepts either a
    :class:`pandas.DataFrame` or a :class:`~topiary.TopiaryResult` and returns
    the same container type without mutating the input in place.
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

    synth_df = compute_protein_synthesis(
        peptide_transcripts,
        transcript_tpm=transcript_tpm,
        transcript_log2_translation_efficiency=transcript_log2_translation_efficiency,
        transcript_natural_log_translation_efficiency=transcript_natural_log_translation_efficiency,
        transcript_translation_rate=transcript_translation_rate,
        transcript_translation_efficiency_residual=transcript_translation_efficiency_residual,
        transcript_relative_translation_weight=transcript_relative_translation_weight,
        alpha=alpha,
        ensembl_release=ensembl_release,
        species=species,
        assembly=assembly,
        require_release_match=require_release_match,
        exclude_noncoding=exclude_noncoding,
        peptide_column=peptide_column,
        transcript_id_column=transcript_id_column,
        tpm_column=tpm_column,
        log2_translation_efficiency_column=log2_translation_efficiency_column,
        natural_log_translation_efficiency_column=natural_log_translation_efficiency_column,
        translation_rate_column=translation_rate_column,
        translation_efficiency_residual_column=translation_efficiency_residual_column,
        relative_translation_weight_column=relative_translation_weight_column,
        biotype_column=biotype_column,
    )
    relative_mode = (
        transcript_translation_efficiency_residual is not None
        or transcript_relative_translation_weight is not None
    )
    natural_log_mode = transcript_natural_log_translation_efficiency is not None
    if relative_mode:
        attach_cols = [
            PEPTIDE_TPM_COLUMN,
            RELATIVE_TRANSLATION_WEIGHT_COLUMN,
            TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN,
            RELATIVE_PROTEIN_SYNTHESIS_COLUMN,
        ]
    elif natural_log_mode:
        attach_cols = [
            PEPTIDE_TPM_COLUMN,
            TRANSLATION_RATE_COLUMN,
            NATURAL_LOG_TRANSLATION_EFFICIENCY_COLUMN,
            PROTEIN_SYNTHESIS_COLUMN,
        ]
    else:
        attach_cols = [
            PEPTIDE_TPM_COLUMN,
            TRANSLATION_RATE_COLUMN,
            LOG2_TRANSLATION_EFFICIENCY_COLUMN,
            PROTEIN_SYNTHESIS_COLUMN,
        ]
    if "unavailable_reasons" in synth_df.columns:
        attach_cols.append("unavailable_reasons")
    if include_counts:
        attach_cols.extend([
            "n_encoding_coding_transcripts",
            "n_expressed_coding_transcripts",
            "n_translation_rate_matched_transcripts",
            "n_translation_rate_missing_transcripts",
        ])

    indexed_synth = synth_df.set_index(peptide_column)
    out = df.copy()
    pep_series = out[peptide_column]
    for col in attach_cols:
        out[col] = pep_series.map(indexed_synth[col])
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

    releases_fn = getattr(orfdata_mod, "translation_releases", None)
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


def load_orfdata_translation_rate(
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
    ``units="compositional_regression_residual"``), while supporting tables in
    ``units="natural_log_translation_efficiency"`` (``exp(alpha * score)``),
    ``units="log2_translation_efficiency"`` (``2^(alpha * score)``), and
    ``units="linear_rate"``.

    Unit semantics:

    - For ``units="compositional_regression_residual"`` (``orfdata`` RiboNN
      tables): preserves the native transcript score in
      ``translation_efficiency_residual`` and computes dimensionless
      ``relative_translation_weight = exp(translation_efficiency_residual)``.
      Does **not** apply ``2^(alpha * score)`` or claim an independently
      calibrated absolute ``translation_rate``. Pass the returned DataFrame to
      ``compute_protein_synthesis(..., transcript_relative_translation_weight=table)``.
    - For ``units="natural_log_translation_efficiency"`` (UTR-LM TE heads,
      Cao-RF, MTtrans Ribo-seq tasks): preserves
      ``natural_log_translation_efficiency`` and computes
      ``translation_rate = exp(alpha * score)``.
    - For ``units="log2_translation_efficiency"`` (classical paired Ribo-seq
      ``log2(RPF / mRNA)``): preserves ``log2_translation_efficiency`` and
      computes ``translation_rate = 2^(alpha * score)``.
    - Preserves ``transcript_version``, ``versioned_transcript_id``,
      ``unavailable_reason``, ``missing_5utr``, ``transfer``, ``species``,
      ``assembly``, ``ensembl_release``, ``model``, ``model_version``,
      ``units``, and ``panel`` so version checks happen before Ensembl
      version stripping.
    - Rejects ``units="mean_ribosome_load"``, unknown score ``units``, unknown
      tissue panels, and release or assembly mismatches.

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
        ``"translation_efficiency_residual_HepG2"``, or upstream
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
        (``2^(alpha * score)``) or ``natural_log_translation_efficiency``
        (``exp(alpha * score)``) tables. Rejected on
        ``compositional_regression_residual`` and ``linear_rate`` tables.

    Returns
    -------
    pandas.DataFrame
        Normalized transcript-level DataFrame ready for
        :func:`compute_protein_synthesis` / :func:`attach_protein_synthesis`.

    Raises
    ------
    NotImplementedError
        If the installed ``orfdata`` package does not expose
        ``load_translation_table`` (requires ``orfdata>=0.85.0``).
    ValueError
        On ``mean_ribosome_load`` or unknown score ``units``, unknown panel
        names, or scope mismatches.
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

    table_loader = getattr(orfdata, "load_translation_table", None)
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
            "transcript_translation_efficiency_residual, "
            "transcript_relative_translation_weight, "
            "transcript_natural_log_translation_efficiency, "
            "transcript_log2_translation_efficiency, or "
            "transcript_translation_rate directly to compute_protein_synthesis()."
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
    stated_units = _extract_translation_units(table, label="orfdata translation table")
    if stated_units is not None:
        _reject_mrl_units(stated_units, context="orfdata translation table")
        if stated_units not in SUPPORTED_ORFDATA_TRANSLATION_UNITS:
            raise ValueError(
                f"Unsupported orfdata translation score units {stated_units!r}; "
                f"supported: {sorted(SUPPORTED_ORFDATA_TRANSLATION_UNITS)}."
            )
        if stated_units in (
            COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
            NATURAL_LOG_TRANSLATION_EFFICIENCY_UNITS,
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
    elif rate_col is not None:
        out[TRANSLATION_RATE_COLUMN] = pd.to_numeric(out[rate_col], errors="coerce")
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
    stated_units = _extract_translation_units(raw_df, label="orfdata translation table")
    if stated_units is None:
        raise ValueError(
            "orfdata translation table is missing required 'units' metadata."
        )
    _reject_mrl_units(stated_units, context="orfdata translation table")
    if stated_units not in SUPPORTED_ORFDATA_TRANSLATION_UNITS:
        raise ValueError(
            f"Unsupported orfdata translation score units {stated_units!r}; "
            f"supported: {sorted(SUPPORTED_ORFDATA_TRANSLATION_UNITS)}."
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
                "mean_translation_efficiency_residual",
                "translation_efficiency_residual",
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

    if stated_units == COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS:
        if alpha is not None:
            raise ValueError(
                "alpha applies only to log translation efficiency ratio inputs, not "
                "units='compositional_regression_residual' scores (which transform via "
                "exp(score) into dimensionless relative_translation_weight)."
            )
        scores = pd.to_numeric(out[score_col], errors="coerce").astype("float64")
        out[TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN] = scores
        out[RELATIVE_TRANSLATION_WEIGHT_COLUMN] = np.exp(scores).astype("float64")
    elif stated_units == NATURAL_LOG_TRANSLATION_EFFICIENCY_UNITS:
        alpha_val = (
            DEFAULT_TRANSLATION_EFFICIENCY_ALPHA
            if alpha is None
            else _validate_finite_number("alpha", alpha)
        )
        scores = pd.to_numeric(out[score_col], errors="coerce").astype("float64")
        out[NATURAL_LOG_TRANSLATION_EFFICIENCY_COLUMN] = scores
        out[TRANSLATION_RATE_COLUMN] = np.exp(alpha_val * scores).astype("float64")
    elif stated_units == LOG2_TRANSLATION_EFFICIENCY_UNITS:
        alpha_val = (
            DEFAULT_TRANSLATION_EFFICIENCY_ALPHA
            if alpha is None
            else _validate_finite_number("alpha", alpha)
        )
        scores = pd.to_numeric(out[score_col], errors="coerce").astype("float64")
        out[LOG2_TRANSLATION_EFFICIENCY_COLUMN] = scores
        out[TRANSLATION_RATE_COLUMN] = np.power(2.0, alpha_val * scores).astype("float64")
    else:
        if alpha is not None:
            raise ValueError(
                f"alpha={alpha} cannot be applied to linear_rate translation tables."
            )
        rate_col = _pick_column(
            out, None, _TRANSLATION_RATE_COLUMN_CANDIDATES, label="orfdata translation_rate"
        )
        out[TRANSLATION_RATE_COLUMN] = pd.to_numeric(out[rate_col], errors="coerce").astype("float64")

    out["panel"] = panel_label
    out.attrs = dict(raw_df.attrs)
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
        transfers = set(bool(v) for v in out["transfer"].dropna().tolist())
        if len(transfers) == 1:
            out.attrs["transfer"] = next(iter(transfers))
    return out


def predict_orfdata_translation_weights(
    transcripts: pd.DataFrame,
    *,
    species: str = "human",
    panel: str | None = None,
    model: Any = None,
    assembly: str | None = None,
    ensembl_release: int | None = None,
    download: bool = False,
    cache_root: str | Path | None = None,
) -> pd.DataFrame:
    """Score spliced mRNA transcripts with ``orfdata``'s CPU translation model into ``exp(score)`` weights.

    Validates each row before batch scoring so unscored transcripts (such as
    missing 5' UTRs or ambiguous nucleotides) remain in the output with
    explicit ``NaN`` scores and ``unavailable_reason`` rather than failing the
    entire batch. Preserves native ``translation_efficiency_residual`` scores
    alongside dimensionless
    ``relative_translation_weight = exp(translation_efficiency_residual)`` and
    scope metadata.

    Parameters
    ----------
    transcripts : pandas.DataFrame
        Unique transcript rows with ``transcript_id``, ``tx_sequence``,
        ``utr5_size``, and ``cds_size`` (in nucleotides, including the terminal
        stop codon in ``cds_size``).
    species : str, default "human"
        Target species (``"human"`` or ``"mouse"``; the CPU model does not
        support cross-species dog transfer).
    panel : str, optional
        Cell-line panel column (e.g. ``"HepG2"``, ``"K562"``). Defaults to
        ``"mean"``.
    model : object, optional
        Preloaded ``orfdata`` CPU translation model reused across worker
        batches. When omitted, loads via ``orfdata``.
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
        ``translation_efficiency_residual``, ``relative_translation_weight``,
        ``unavailable_reason``, and model / scope provenance columns and
        ``attrs``.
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
    norm_species = normalize_species_name(species)
    native_map = {"homo_sapiens": "human", "mus_musculus": "mouse"}
    if norm_species not in native_map:
        raise ValueError(
            f"SimpleTE supports human and mouse transcripts (got species={species!r}); "
            "use load_orfdata_translation_rate() for dog transfer tables."
        )
    native_sp = native_map[norm_species]
    selected_panel = _resolve_panel_name(panel, None)
    if ensembl_release is not None:
        ensembl_release = _coerce_ensembl_release_int(ensembl_release, label="requested")

    if model is None:
        loader = getattr(orfdata, "load_simple_translation_efficiency", None) or getattr(
            orfdata, "load_simple_te", None
        )
        if loader is None:
            raise NotImplementedError(
                f"Installed orfdata {getattr(orfdata, '__version__', 'unknown')} does not expose "
                "a CPU translation model loader (requires orfdata>=0.85.0)."
            )
        load_kwargs: dict[str, Any] = {"download": download}
        if cache_root is not None:
            load_kwargs["cache_root"] = cache_root
        model = loader(native_sp, **load_kwargs)

    exclusion_fn = getattr(orfdata, "ribonn_exclusion", None)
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
        utr5_int = int(utr5_raw)
        cds_int = int(cds_raw)
        if utr5_int < 0 or cds_int <= 0 or utr5_int + cds_int > len(seq):
            reasons.append("incomplete_cds")
            continue
        if exclusion_fn is not None:
            reason = exclusion_fn(seq, utr5_int, utr5_int + cds_int, norm_species)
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

    residual_scores = np.full(len(rows_df), np.nan, dtype="float64")
    if cleaned_batch_rows:
        batch_df = pd.DataFrame(cleaned_batch_rows)
        try:
            pred_df = model.predict(batch_df, species=native_sp)
        except TypeError:
            pred_df = model.predict(batch_df)
        if selected_panel == "mean":
            mean_candidates = (
                "mean_translation_efficiency_residual",
                "mean_translation_efficiency",
                "mean_te",
            )
            score_col = next((c for c in mean_candidates if c in pred_df.columns), None)
            if score_col is None:
                raise ValueError(
                    "SimpleTE prediction frame missing mean score column "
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
                    if c not in ("mean_te", "mean_translation_efficiency", "mean_translation_efficiency_residual")
                ]
                raise ValueError(
                    f"Unknown SimpleTE panel {selected_panel!r}; available panels: {avail}."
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

    model_name = str(getattr(model, "name", "simple"))
    model_version = str(getattr(model, "model_version", ""))
    training_revision = getattr(model, "training_revision", None)

    out = pd.DataFrame({
        "transcript_id": stables,
        "transcript_version": versions,
        "versioned_transcript_id": versioned_ids,
        TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN: residual_scores,
        RELATIVE_TRANSLATION_WEIGHT_COLUMN: np.exp(residual_scores).astype("float64"),
        "unavailable_reason": [r if r is not None else pd.NA for r in reasons],
        "species": norm_species,
        "model": model_name,
        "model_version": model_version,
        "training_revision": training_revision if training_revision is not None else pd.NA,
        "units": COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
        "panel": panel_label,
        "transfer": False,
    })
    if assembly is not None:
        out["assembly"] = assembly.strip()
    if ensembl_release is not None:
        out["ensembl_release"] = ensembl_release
    out.attrs = {
        "species": norm_species,
        "model": model_name,
        "model_version": model_version,
        "units": COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
        "translation_score_units": COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
        "panel": panel_label,
        "transfer": False,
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
    """Build the uncompressed odds-space presentation × synthesis DSL expression.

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
        ``"protein_synthesis"``; may also be ``"relative_protein_synthesis"``,
        ``"alt_protein_synthesis"``, ``"peptide_tpm"``, ``"alt_tpm"``, or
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
    col = PROTEIN_SYNTHESIS_COLUMN if abundance_column is None else abundance_column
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
    """Build the inverse-%rank (single-model or consensus) × synthesis DSL expression.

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
        ``"protein_synthesis"``; may also be ``"relative_protein_synthesis"``).
        Cannot be combined with ``dna_only=True``.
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
    col = PROTEIN_SYNTHESIS_COLUMN if abundance_column is None else abundance_column
    return locus * rank_score * (1.0 + Column(col)).log2()
