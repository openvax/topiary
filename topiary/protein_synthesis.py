"""Standardized 4-quantity peptide abundance & nascent protein synthesis helpers (#862).

Implements lightweight, zero-GPU helpers aligned with the cross-repo OpenVax /
PIRL-UNC 4-quantity abundance vocabulary (``orfdata``, ``tsamerge``,
``topiary``, ``vaxrank``, ``oncoref``, ``tsarun``):

1. ``tpm`` / ``peptide_tpm`` / ``alt_tpm`` — mRNA abundance in linear TPM
   (``peptide_tpm = sum_{t: p in ORF(t)} TPM(t)`` over encoding coding
   transcripts, excluding retained-intron, NMD, and non-coding biotypes, with
   Ensembl release provenance checks).
2. ``translation_rate`` — linear proteins translated per mRNA (turnover-free),
   derived from log2 ``predicted_te`` via ``2^(alpha * TE)`` or supplied
   directly from paired Ribo-seq ``RPF / RNA`` or precomputed ``orfdata``
   tables. Preserves explicit ``NaN`` when missing (e.g. unannotated canine
   5' UTRs ``< 15 nt``); expressions opt into neutrality explicitly via
   ``Column("translation_rate").fillna(1.0)``.
3. ``protein_synthesis`` (and ``alt_protein_synthesis`` for mutant alleles) —
   nascent protein production per unit time driving steady-state HLA-I supply
   (turnover-free): ``sum_{t: p in ORF(t)} TPM(t) * translation_rate(t)``.
   Remains ``NaN`` in DNA-only mode (``transcript_tpm is None``) so
   dimensionless ``translation_rate`` is never conflated with mRNA-scaled
   nascent synthesis.
4. ``protein_abundance`` — reserved strictly for steady-state MS proteomics
   mass / copies per cell (``protein_synthesis * protein_half_life``,
   including turnover), where missing ``NaN`` is never conflated with ``0.0``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import math
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd
from pyensembl import normalize_ensembl_id, normalize_species_name

from .ranking.ops import DEFAULT_INV_RANK_FLOOR, DEFAULT_ODDS_MAX_P

PEPTIDE_TPM_COLUMN = "peptide_tpm"
TRANSLATION_RATE_COLUMN = "translation_rate"
PREDICTED_TE_COLUMN = "predicted_te"
PROTEIN_SYNTHESIS_COLUMN = "protein_synthesis"
ALT_PROTEIN_SYNTHESIS_COLUMN = "alt_protein_synthesis"
PROTEIN_ABUNDANCE_COLUMN = "protein_abundance"

#: All canonical abundance columns across the 4-quantity vocabulary.
ABUNDANCE_VOCABULARY_COLUMNS: tuple[str, ...] = (
    "tpm",
    "gene_tpm",
    "transcript_tpm",
    PEPTIDE_TPM_COLUMN,
    "alt_tpm",
    TRANSLATION_RATE_COLUMN,
    PREDICTED_TE_COLUMN,
    PROTEIN_SYNTHESIS_COLUMN,
    ALT_PROTEIN_SYNTHESIS_COLUMN,
    PROTEIN_ABUNDANCE_COLUMN,
)

DEFAULT_TE_ALPHA = 1.0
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
    "target_id",
    "Name",
    "name",
    "tx_id",
)
_TPM_COLUMN_CANDIDATES = ("tpm", "TPM", "fl_tpm", "FL_TPM", "transcript_tpm", "value")
_TE_COLUMN_CANDIDATES = (
    "predicted_te",
    "translation_efficiency",
    "mean_predicted_te",
    "ribonn_mean_te",
    "ribonn_te",
    "te",
    "TE",
)
_TRANSLATION_RATE_COLUMN_CANDIDATES = (
    "translation_rate",
    "ribo_seq_rate",
    "rpf_per_rna",
)
_BIOTYPE_COLUMN_CANDIDATES = ("transcript_biotype", "biotype", "tx_biotype")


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
    if isinstance(obj, pd.DataFrame):
        attr_rel = obj.attrs.get("ensembl_release")
        if attr_rel is not None and is_stated(attr_rel):
            found.add(_coerce_ensembl_release_int(attr_rel, label=label))
        if "ensembl_release" in obj.columns:
            stated = obj["ensembl_release"].dropna().unique()
            for raw in stated:
                if is_stated(raw):
                    found.add(_coerce_ensembl_release_int(raw, label=label))
    if len(found) > 1:
        raise ValueError(
            f"{label} contains multiple conflicting Ensembl releases: {sorted(found)}"
        )
    return next(iter(found)) if found else None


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


def _coerce_transcript_scalar_map(
    source: Mapping[str, Any] | pd.DataFrame,
    *,
    label: str,
    value_candidates: tuple[str, ...],
    explicit_id_col: str | None,
    explicit_val_col: str | None,
    nonnegative: bool,
) -> tuple[dict[str, float | None], int | None]:
    release = _extract_ensembl_release(source, label=label)
    out: dict[str, float | None] = {}

    if isinstance(source, Mapping):
        items = source.items()
    elif isinstance(source, pd.DataFrame):
        id_col = _pick_column(
            source, explicit_id_col, _TRANSCRIPT_ID_CANDIDATES,
            label=f"{label} transcript_id",
        )
        val_col = _pick_column(source, explicit_val_col, value_candidates, label=label)
        items = zip(source[id_col].tolist(), source[val_col].tolist())
    else:
        raise TypeError(
            f"{label} must be a mapping of transcript_id -> float, a pandas DataFrame, or None; "
            f"got {type(source).__name__}."
        )

    for raw_tid, raw_val in items:
        tid = normalize_transcript_id(raw_tid)
        if not tid:
            continue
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

        if tid in out:
            prev = out[tid]
            if prev is not None and parsed is not None and not math.isclose(prev, parsed, rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError(
                    f"Conflicting duplicate {label} values for transcript {tid!r}: {prev} vs {parsed}"
                )
            if prev is None and parsed is not None:
                out[tid] = parsed
        else:
            out[tid] = parsed

    return out, release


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
) -> tuple[list[str], dict[str, list[str]], int | None]:
    release = _extract_ensembl_release(peptide_transcripts, label="peptide_transcripts")
    peptide_order: list[str] = []
    seen_peptides: set[str] = set()
    by_peptide: dict[str, list[str]] = {}
    seen_pairs: set[tuple[str, str]] = set()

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
                tid = normalize_transcript_id(raw_tid)
                if tid and (pep, tid) not in seen_pairs:
                    seen_pairs.add((pep, tid))
                    by_peptide[pep].append(tid)
        return peptide_order, by_peptide, release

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

    peptides_col = peptide_transcripts[peptide_column].tolist()
    tids_col = peptide_transcripts[tid_col].tolist()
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

    for raw_pep, raw_tid, bt, coding_flag in zip(
        peptides_col, tids_col, biotypes_col, is_coding_col, strict=True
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
        tid = normalize_transcript_id(raw_tid)
        if tid and (pep, tid) not in seen_pairs:
            seen_pairs.add((pep, tid))
            by_peptide[pep].append(tid)

    return peptide_order, by_peptide, release


def compute_protein_synthesis(
    peptide_transcripts: pd.DataFrame | Mapping[str, Iterable[str]],
    transcript_tpm: Mapping[str, Any] | pd.DataFrame | None = None,
    transcript_te: Mapping[str, Any] | pd.DataFrame | None = None,
    *,
    transcript_translation_rate: Mapping[str, Any] | pd.DataFrame | None = None,
    alpha: float | None = None,
    ensembl_release: int | None = None,
    require_release_match: bool = True,
    exclude_noncoding: bool = True,
    peptide_column: str = "peptide",
    transcript_id_column: str | None = None,
    tpm_column: str | None = None,
    te_column: str | None = None,
    translation_rate_column: str | None = None,
    biotype_column: str | None = None,
) -> pd.DataFrame:
    """Compute per-peptide ``peptide_tpm``, ``translation_rate``, and ``protein_synthesis``.

    Sums mRNA abundance and nascent protein synthesis across all encoding
    coding transcripts (isoforms and paralogs) for each peptide::

        peptide_tpm(p)       = sum_{t: p in ORF(t)} TPM(t)
        translation_rate(t)  = 2^(alpha * TE(t))          (or supplied linear rate)
        protein_synthesis(p) = sum_{t: p in ORF(t)} TPM(t) * rate_eff(t)

    Missingness and biophysical-unit rules:

    - **RNA mode** (``transcript_tpm is not None``): a transcript lacking a
      finite ``translation_rate`` / ``TE`` (such as an unannotated canine
      5' UTR ``< 15 nt`` or novel isoform) contributes neutral ``rate_eff(t) =
      1.0`` inside ``protein_synthesis`` so expressed candidates are never
      dropped, while ``translation_rate`` and ``predicted_te`` stay explicitly
      ``NaN`` when no encoding transcript has a finite estimate.
    - **DNA-only mode** (``transcript_tpm is None``): ``peptide_tpm`` and
      ``protein_synthesis`` both stay ``NaN`` (never fabricated as zero or
      conflated with dimensionless ``translation_rate``). ``translation_rate``
      (and ``predicted_te`` when log2 TE is supplied) carry the per-peptide
      TE-only summary, preserving explicit ``NaN`` for unannotated 5' UTRs so
      expressions apply ``Column("translation_rate").fillna(1.0)`` explicitly.

    Parameters
    ----------
    peptide_transcripts : pandas.DataFrame or mapping
        Mapping ``{peptide: iterable_of_transcript_ids}`` or DataFrame with
        ``peptide`` and ``transcript_id`` columns (plus optional ``biotype`` /
        ``transcript_biotype`` or boolean ``is_coding``).
    transcript_tpm : mapping or pandas.DataFrame, optional
        Transcript-level linear TPM (for example from Salmon, Kallisto,
        PacBio Kinnex/Pigeon, or a dict). ``None`` selects DNA-only mode.
    transcript_te : mapping or pandas.DataFrame, optional
        Transcript-level log2 translation efficiency ``TE = log2(RPF / mRNA)``
        (for example from ``orfdata`` precomputed RiboNN/Orthrus tables).
        Mutually exclusive with *transcript_translation_rate*.
    transcript_translation_rate : mapping or pandas.DataFrame, optional
        Transcript-level linear ``translation_rate`` (non-negative proteins
        translated per mRNA, e.g. paired Ribo-seq ``RPF / RNA`` or precomputed
        linear ``orfdata`` column). Mutually exclusive with *transcript_te*.
    alpha : float, optional
        Exponent scaling factor in ``2^(alpha * TE)`` (defaults to ``1.0``
        when using *transcript_te*). Cannot be passed alongside
        *transcript_translation_rate*.
    ensembl_release : int, optional
        Expected Ensembl release for all transcript-keyed inputs. Any stated
        release mismatch raises ``ValueError`` when ``require_release_match=True``.
    require_release_match : bool, default True
        When ``True``, reject conflicting ``ensembl_release`` metadata and
        non-empty transcript tables that have zero ID overlap with
        *peptide_transcripts* (guarding against silent zeroing from release
        churn).
    exclude_noncoding : bool, default True
        Exclude retained-intron, NMD, and non-coding transcripts when
        ``biotype`` or ``is_coding`` is supplied in *peptide_transcripts*.
    peptide_column : str, default "peptide"
        Peptide column name in *peptide_transcripts*.
    transcript_id_column : str, optional
        Explicit transcript ID column name override.
    tpm_column : str, optional
        Explicit TPM column name override in *transcript_tpm*.
    te_column : str, optional
        Explicit log2 TE column name override in *transcript_te*.
    translation_rate_column : str, optional
        Explicit linear rate column name override in *transcript_translation_rate*.
    biotype_column : str, optional
        Explicit biotype column name override in *peptide_transcripts*.

    Returns
    -------
    pandas.DataFrame
        One row per peptide with columns ``peptide``, ``peptide_tpm``,
        ``translation_rate``, ``predicted_te``, ``protein_synthesis``,
        ``n_encoding_coding_transcripts``, ``n_expressed_coding_transcripts``,
        ``n_translation_rate_matched_transcripts``, and
        ``n_translation_rate_missing_transcripts``.
    """
    if transcript_te is not None and transcript_translation_rate is not None:
        raise ValueError(
            "Pass either transcript_te (log2) or transcript_translation_rate (linear), not both."
        )
    if transcript_translation_rate is not None and alpha is not None:
        raise ValueError(
            "alpha applies only to log2 transcript_te (2^(alpha * TE)), not already-linear "
            "transcript_translation_rate."
        )
    alpha_val = DEFAULT_TE_ALPHA if alpha is None else _validate_finite_number("alpha", alpha)
    if ensembl_release is not None:
        ensembl_release = _coerce_ensembl_release_int(ensembl_release, label="expected")

    peptide_order, by_peptide, pt_release = _normalize_peptide_transcript_rows(
        peptide_transcripts,
        peptide_column=peptide_column,
        transcript_id_column=transcript_id_column,
        biotype_column=biotype_column,
        exclude_noncoding=exclude_noncoding,
    )

    tpm_map: dict[str, float | None] | None = None
    tpm_release: int | None = None
    if transcript_tpm is not None:
        tpm_map, tpm_release = _coerce_transcript_scalar_map(
            transcript_tpm,
            label="transcript_tpm",
            value_candidates=_TPM_COLUMN_CANDIDATES,
            explicit_id_col=transcript_id_column,
            explicit_val_col=tpm_column,
            nonnegative=True,
        )

    te_map: dict[str, float | None] | None = None
    te_release: int | None = None
    rate_map: dict[str, float | None] | None = None
    rate_release: int | None = None

    if transcript_te is not None:
        te_map, te_release = _coerce_transcript_scalar_map(
            transcript_te,
            label="transcript_te",
            value_candidates=_TE_COLUMN_CANDIDATES,
            explicit_id_col=transcript_id_column,
            explicit_val_col=te_column,
            nonnegative=False,
        )
        rate_map = {
            tid: (None if val is None else 2.0 ** (alpha_val * val))
            for tid, val in te_map.items()
        }
    elif transcript_translation_rate is not None:
        rate_map, rate_release = _coerce_transcript_scalar_map(
            transcript_translation_rate,
            label="transcript_translation_rate",
            value_candidates=_TRANSLATION_RATE_COLUMN_CANDIDATES,
            explicit_id_col=transcript_id_column,
            explicit_val_col=translation_rate_column,
            nonnegative=True,
        )

    stated_releases = {
        label: rel
        for label, rel in (
            ("expected", ensembl_release),
            ("peptide_transcripts", pt_release),
            ("transcript_tpm", tpm_release),
            ("transcript_te", te_release),
            ("transcript_translation_rate", rate_release),
        )
        if rel is not None
    }
    if require_release_match and len(set(stated_releases.values())) > 1:
        details = ", ".join(f"{k}={v}" for k, v in stated_releases.items())
        raise ValueError(
            f"Ensembl release mismatch across transcript inputs ({details}); "
            "refusing to silently zero abundance across mismatched transcript releases."
        )
    resolved_release = next(iter(stated_releases.values())) if stated_releases else None

    all_coding_tids = {tid for tids in by_peptide.values() for tid in tids}
    if require_release_match and all_coding_tids:
        if tpm_map is not None and len(tpm_map) > 0 and not (all_coding_tids & set(tpm_map)):
            raise ValueError(
                "Zero transcript ID overlap between peptide_transcripts and transcript_tpm; "
                "check Ensembl release / transcript ID format (pass require_release_match=False to override)."
            )
        if te_map is not None and len(te_map) > 0 and not (all_coding_tids & set(te_map)):
            raise ValueError(
                "Zero transcript ID overlap between peptide_transcripts and transcript_te; "
                "check Ensembl release / transcript ID format (pass require_release_match=False to override)."
            )
        if (
            transcript_translation_rate is not None
            and rate_map is not None
            and len(rate_map) > 0
            and not (all_coding_tids & set(rate_map))
        ):
            raise ValueError(
                "Zero transcript ID overlap between peptide_transcripts and transcript_translation_rate; "
                "check Ensembl release / transcript ID format (pass require_release_match=False to override)."
            )

    rows: list[dict[str, Any]] = []
    for pep in peptide_order:
        tids = by_peptide[pep]
        n_coding = len(tids)

        rate_matched = 0
        rate_missing = 0
        finite_rates: list[float] = []
        finite_tes: list[float] = []
        for tid in tids:
            r_val = None if rate_map is None else rate_map.get(tid)
            if r_val is None:
                rate_missing += 1
            else:
                rate_matched += 1
                finite_rates.append(r_val)
            if te_map is not None:
                t_val = te_map.get(tid)
                if t_val is not None:
                    finite_tes.append(t_val)

        if tpm_map is not None:
            tpm_sum = 0.0
            synthesis_sum = 0.0
            weighted_rate_num = 0.0
            weighted_rate_den = 0.0
            weighted_te_num = 0.0
            weighted_te_den = 0.0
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
                # Missing/NaN translation_rate acts neutrally (1.0x) inside RNA synthesis summing.
                rate_eff = 1.0 if r_val is None else r_val
                synthesis_sum += tpm * rate_eff
                if r_val is not None and tpm > 0.0:
                    weighted_rate_num += tpm * r_val
                    weighted_rate_den += tpm
                if te_map is not None:
                    t_val = te_map.get(tid)
                    if t_val is not None and tpm > 0.0:
                        weighted_te_num += tpm * t_val
                        weighted_te_den += tpm

            if has_unmeasured_tpm:
                tpm_sum = float("nan")
                synthesis_sum = float("nan")
                eff_rate = (
                    sum(finite_rates) / len(finite_rates)
                    if finite_rates
                    else float("nan")
                )
                eff_te = (
                    sum(finite_tes) / len(finite_tes)
                    if te_map is not None and finite_tes
                    else float("nan")
                )
            else:
                if weighted_rate_den > 0.0:
                    eff_rate = weighted_rate_num / weighted_rate_den
                elif finite_rates:
                    eff_rate = sum(finite_rates) / len(finite_rates)
                else:
                    eff_rate = float("nan")

                if te_map is None:
                    eff_te = float("nan")
                elif weighted_te_den > 0.0:
                    eff_te = weighted_te_num / weighted_te_den
                elif finite_tes:
                    eff_te = sum(finite_tes) / len(finite_tes)
                else:
                    eff_te = float("nan")

            rows.append({
                peptide_column: pep,
                PEPTIDE_TPM_COLUMN: tpm_sum,
                TRANSLATION_RATE_COLUMN: eff_rate,
                PREDICTED_TE_COLUMN: eff_te,
                PROTEIN_SYNTHESIS_COLUMN: synthesis_sum,
                "n_encoding_coding_transcripts": n_coding,
                "n_expressed_coding_transcripts": n_expressed,
                "n_translation_rate_matched_transcripts": rate_matched,
                "n_translation_rate_missing_transcripts": rate_missing,
            })
        else:
            # DNA-only mode: peptide_tpm and protein_synthesis stay NaN (no RNA measured).
            if te_map is not None:
                if finite_tes:
                    mean_te = sum(finite_tes) / len(finite_tes)
                    dna_rate = 2.0 ** (alpha_val * mean_te)
                else:
                    mean_te = float("nan")
                    dna_rate = float("nan")
            else:
                mean_te = float("nan")
                dna_rate = (
                    sum(finite_rates) / len(finite_rates)
                    if finite_rates
                    else float("nan")
                )
            rows.append({
                peptide_column: pep,
                PEPTIDE_TPM_COLUMN: float("nan"),
                TRANSLATION_RATE_COLUMN: dna_rate,
                PREDICTED_TE_COLUMN: mean_te,
                PROTEIN_SYNTHESIS_COLUMN: float("nan"),
                "n_encoding_coding_transcripts": n_coding,
                "n_expressed_coding_transcripts": 0,
                "n_translation_rate_matched_transcripts": rate_matched,
                "n_translation_rate_missing_transcripts": rate_missing,
            })

    cols = [
        peptide_column,
        PEPTIDE_TPM_COLUMN,
        TRANSLATION_RATE_COLUMN,
        PREDICTED_TE_COLUMN,
        PROTEIN_SYNTHESIS_COLUMN,
        "n_encoding_coding_transcripts",
        "n_expressed_coding_transcripts",
        "n_translation_rate_matched_transcripts",
        "n_translation_rate_missing_transcripts",
    ]
    result = pd.DataFrame(rows, columns=cols)
    if transcript_te is not None:
        result.attrs["topiary_te_alpha"] = alpha_val
    if resolved_release is not None:
        result.attrs["ensembl_release"] = resolved_release
    return result


def attach_protein_synthesis(
    predictions: pd.DataFrame | Any,
    peptide_transcripts: pd.DataFrame | Mapping[str, Iterable[str]],
    transcript_tpm: Mapping[str, Any] | pd.DataFrame | None = None,
    transcript_te: Mapping[str, Any] | pd.DataFrame | None = None,
    *,
    transcript_translation_rate: Mapping[str, Any] | pd.DataFrame | None = None,
    alpha: float | None = None,
    ensembl_release: int | None = None,
    require_release_match: bool = True,
    exclude_noncoding: bool = True,
    peptide_column: str = "peptide",
    transcript_id_column: str | None = None,
    tpm_column: str | None = None,
    te_column: str | None = None,
    translation_rate_column: str | None = None,
    biotype_column: str | None = None,
    include_counts: bool = False,
):
    """Attach ``peptide_tpm``, ``translation_rate``, ``predicted_te``, and ``protein_synthesis``.

    Accepts either a :class:`pandas.DataFrame` or a :class:`~topiary.TopiaryResult`
    and returns the same container type without mutating the input in place.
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
        transcript_te=transcript_te,
        transcript_translation_rate=transcript_translation_rate,
        alpha=alpha,
        ensembl_release=ensembl_release,
        require_release_match=require_release_match,
        exclude_noncoding=exclude_noncoding,
        peptide_column=peptide_column,
        transcript_id_column=transcript_id_column,
        tpm_column=tpm_column,
        te_column=te_column,
        translation_rate_column=translation_rate_column,
        biotype_column=biotype_column,
    )
    attach_cols = [
        PEPTIDE_TPM_COLUMN,
        TRANSLATION_RATE_COLUMN,
        PREDICTED_TE_COLUMN,
        PROTEIN_SYNTHESIS_COLUMN,
    ]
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
    if "topiary_te_alpha" in synth_df.attrs:
        out.attrs["topiary_te_alpha"] = synth_df.attrs["topiary_te_alpha"]
    if "ensembl_release" in synth_df.attrs:
        out.attrs["ensembl_release"] = synth_df.attrs["ensembl_release"]

    if isinstance(predictions, TopiaryResult):
        return TopiaryResult(out, predictions.metadata)
    return out


def load_orfdata_translation_rate(
    species: str = "human",
    *,
    ensembl_release: int | None = None,
    cell_type: str | None = None,
    alpha: float = DEFAULT_TE_ALPHA,
) -> pd.DataFrame:
    """Load precomputed transcript-level ``translation_rate`` from ``orfdata`` when available.

    Keeps Topiary free of PyTorch/RiboNN/ViennaRNA runtime dependencies by
    delegating precomputed Ensembl transcript TE / translation-rate tables to
    ``orfdata`` (tracked in ``openvax/orfdata#282``).

    Parameters
    ----------
    species : str, default "human"
        Species name normalized via ``pyensembl.normalize_species_name``
        (e.g. ``"human"``, ``"mouse"``, ``"dog"``).
    ensembl_release : int, optional
        Optional Ensembl release to request / verify against the loaded table.
    cell_type : str, optional
        Optional cell-type or cancer-lineage column when provided by ``orfdata``.
    alpha : float, default 1.0
        Scaling exponent used when deriving linear ``translation_rate =
        2^(alpha * predicted_te)`` from an ``orfdata`` log2 TE table that does
        not already carry ``translation_rate``.

    Returns
    -------
    pandas.DataFrame
        Transcript-level table with ``transcript_id`` and ``translation_rate``
        (plus ``predicted_te`` when supplied), preserving explicit ``NaN`` for
        unannotated 5' UTRs and ``attrs["ensembl_release"]`` when reported.

    Raises
    ------
    NotImplementedError
        If the installed ``orfdata`` release does not yet expose
        ``load_translation_rate`` or ``load_translation_efficiency`` (pending
        ``openvax/orfdata#282``).
    """
    import orfdata

    alpha_val = _validate_finite_number("alpha", alpha)
    norm_species = normalize_species_name(species)
    loader = getattr(orfdata, "load_translation_rate", None) or getattr(
        orfdata, "load_translation_efficiency", None
    )
    if loader is None:
        raise NotImplementedError(
            f"Installed orfdata {getattr(orfdata, '__version__', 'unknown')} does not yet "
            "expose load_translation_rate() / load_translation_efficiency() (tracked in "
            "openvax/orfdata#282). Supply a transcript_te or transcript_translation_rate "
            "DataFrame or mapping directly to compute_protein_synthesis() / "
            "attach_protein_synthesis()."
        )
    if ensembl_release is not None:
        ensembl_release = _coerce_ensembl_release_int(ensembl_release, label="requested")
    kwargs: dict[str, Any] = {"species": norm_species}
    if ensembl_release is not None:
        kwargs["ensembl_release"] = ensembl_release
    if cell_type is not None:
        kwargs["cell_type"] = cell_type
    table = loader(**kwargs)
    if not isinstance(table, pd.DataFrame):
        raise TypeError(
            f"orfdata translation loader returned {type(table).__name__}, expected DataFrame."
        )
    id_col = _pick_column(table, None, _TRANSCRIPT_ID_CANDIDATES, label="orfdata transcript_id")
    out = table.copy()
    if id_col != "transcript_id":
        out["transcript_id"] = out[id_col]
    out["transcript_id"] = out["transcript_id"].map(normalize_transcript_id)

    rate_col = (
        _find_column_optional(
            out, None, _TRANSLATION_RATE_COLUMN_CANDIDATES, label="orfdata translation_rate"
        )
        if cell_type is None
        else None
    )
    te_col = _find_column_optional(out, cell_type, _TE_COLUMN_CANDIDATES, label="orfdata TE")
    custom_alpha = not math.isclose(alpha_val, DEFAULT_TE_ALPHA, rel_tol=0.0, abs_tol=1e-12)

    if cell_type is not None or custom_alpha:
        if te_col is None:
            if custom_alpha and rate_col is not None:
                raise ValueError(
                    f"alpha={alpha_val} cannot be applied when orfdata returns only linear "
                    f"{rate_col!r} without a log2 TE column."
                )
            te_col = _pick_column(out, cell_type, _TE_COLUMN_CANDIDATES, label="orfdata TE")
        out[PREDICTED_TE_COLUMN] = pd.to_numeric(out[te_col], errors="coerce")
        out[TRANSLATION_RATE_COLUMN] = np.power(2.0, alpha_val * out[PREDICTED_TE_COLUMN])
    elif rate_col is not None:
        out[TRANSLATION_RATE_COLUMN] = pd.to_numeric(out[rate_col], errors="coerce")
    else:
        te_col = _pick_column(out, None, _TE_COLUMN_CANDIDATES, label="orfdata TE")
        out[PREDICTED_TE_COLUMN] = pd.to_numeric(out[te_col], errors="coerce")
        out[TRANSLATION_RATE_COLUMN] = np.power(2.0, alpha_val * out[PREDICTED_TE_COLUMN])

    if ensembl_release is not None:
        stated = _extract_ensembl_release(out, label="orfdata translation table")
        if stated is not None and stated != ensembl_release:
            raise ValueError(
                f"orfdata translation table Ensembl release {stated} does not match "
                f"requested release {ensembl_release}."
            )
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
    dna_only: bool = False,
):
    """Build the uncompressed odds-space presentation × nascent-synthesis DSL expression.

    RNA mode (default)::

        where(mhc_gene.eq("C"), c_weight, 1.0) * Presentation[method].score.odds(max_p) * (1 + Column(abundance_column)).log2()

    DNA-only mode (``dna_only=True``)::

        where(mhc_gene.eq("C"), c_weight, 1.0) * Presentation[method].score.odds(max_p) * Column("translation_rate").fillna(1.0)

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
        ``"protein_synthesis"``; may also be ``"alt_protein_synthesis"``,
        ``"peptide_tpm"``, ``"alt_tpm"``, or ``"protein_abundance"``).
        Cannot be combined with ``dna_only=True``.
    dna_only : bool, default False
        When ``True``, multiply by ``Column("translation_rate").fillna(1.0)``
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
    pres = Presentation[presentation_method].score if presentation_method else Presentation.score
    odds = pres.odds(max_p)
    locus = hla_c_locus_weight(locus_c_weight)
    if dna_only:
        return locus * odds * Column(TRANSLATION_RATE_COLUMN).fillna(1.0)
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
    dna_only: bool = False,
):
    """Build the inverse-%rank (single-model or consensus) × nascent-synthesis DSL expression.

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
        ``"protein_synthesis"``). Cannot be combined with ``dna_only=True``.
    dna_only : bool, default False
        When ``True``, multiply by ``Column("translation_rate").fillna(1.0)``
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
        return locus * rank_score * Column(TRANSLATION_RATE_COLUMN).fillna(1.0)
    col = PROTEIN_SYNTHESIS_COLUMN if abundance_column is None else abundance_column
    return locus * rank_score * (1.0 + Column(col)).log2()
