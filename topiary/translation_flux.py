"""Peptide-level coding-transcript summed TPM and translation-efficiency flux (#855).

Provides lightweight, zero-GPU helpers for combining transcript-level RNA
abundance with transcript-level predicted translation efficiency (for example
from ``orfdata`` precomputed RiboNN/Orthrus tables or user-supplied TE tables)
into peptide-level abundance features without adding PyTorch, RiboNN, or
ViennaRNA runtime dependencies to Topiary:

- ``coding_tx_tpm_sum``: ``sum_{t: p in ORF(t)} TPM(t)`` over expressed coding
  transcripts (excluding retained-intron, NMD, and non-coding biotypes, and
  summing across expressed encoding isoforms and paralogs).
- ``translated_flux``: ``sum_{t: p in ORF(t)} TPM(t) * 2^(alpha * TE_eff(t))``
  where missing/NaN ``TE(t)`` (such as unannotated canine 5' UTRs or novel
  transcripts) is treated neutrally as ``0.0`` (multiplier ``1.0``) in RNA+TE
  mode so missing 5' UTRs never drop candidates, while preserving explicit
  ``NaN`` in ``translation_efficiency`` and DNA-only mode.
- Ensembl release provenance checks so transcript-ID churn across releases
  fails loudly rather than silently zeroing abundance.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import math
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd
from pyensembl import normalize_ensembl_id, normalize_species_name

CODING_TX_TPM_SUM_COLUMN = "coding_tx_tpm_sum"
TRANSLATED_FLUX_COLUMN = "translated_flux"
TRANSLATION_EFFICIENCY_COLUMN = "translation_efficiency"

DEFAULT_TE_ALPHA = 1.0
DEFAULT_ODDS_MAX_PROB = 0.9999
DEFAULT_RANK_EPS = 0.01
DEFAULT_HLA_C_WEIGHT = 0.35

#: Canonical column resolution order when auto-selecting abundance in TranslatedFlux.
ABUNDANCE_COLUMN_PRIORITY: tuple[str, ...] = (
    CODING_TX_TPM_SUM_COLUMN,
    "alt_tpm",
    "transcript_expression",
    "transcript_tpm",
    "gene_expression",
    "gene_tpm",
)

#: Canonical column resolution order when auto-selecting translation efficiency.
TE_COLUMN_PRIORITY: tuple[str, ...] = (
    TRANSLATION_EFFICIENCY_COLUMN,
    "ribonn_te",
    "predicted_te",
    "te",
)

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
    "translation_efficiency",
    "mean_predicted_te",
    "ribonn_mean_te",
    "ribonn_te",
    "predicted_te",
    "te",
    "TE",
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
    if transcript_id is None:
        return ""
    if isinstance(transcript_id, float) and math.isnan(transcript_id):
        return ""
    text = str(transcript_id).strip()
    if not text or text.lower() in ("nan", "none", "<na>", "na"):
        return ""
    upper = text.upper()
    if upper.startswith("ENS"):
        return normalize_ensembl_id(upper, preserve_par_y=True).upper()
    return text


def _validate_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, Real):
        raise ValueError(f"alpha must be a finite number, got {alpha!r}")
    val = float(alpha)
    if not math.isfinite(val):
        raise ValueError(f"alpha must be a finite number, got {alpha!r}")
    return val


def _extract_ensembl_release(obj: Any, *, label: str) -> int | None:
    """Extract a single stated Ensembl release from attrs or an ``ensembl_release`` column."""
    found: set[int] = set()
    if isinstance(obj, pd.DataFrame):
        attr_rel = obj.attrs.get("ensembl_release")
        if attr_rel is not None and not (isinstance(attr_rel, float) and math.isnan(attr_rel)):
            if isinstance(attr_rel, bool):
                raise ValueError(f"{label} ensembl_release must be an integer, got {attr_rel!r}")
            found.add(int(attr_rel))
        if "ensembl_release" in obj.columns:
            stated = obj["ensembl_release"].dropna().unique()
            for raw in stated:
                if isinstance(raw, bool):
                    raise ValueError(f"{label} ensembl_release must be an integer, got {raw!r}")
                found.add(int(raw))
    if len(found) > 1:
        raise ValueError(
            f"{label} contains multiple conflicting Ensembl releases: {sorted(found)}"
        )
    return next(iter(found)) if found else None


def _pick_column(df: pd.DataFrame, explicit: str | None, candidates: tuple[str, ...], *, label: str) -> str:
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
        id_col = _pick_column(source, explicit_id_col, _TRANSCRIPT_ID_CANDIDATES, label=f"{label} transcript_id")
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


def compute_peptide_translated_flux(
    peptide_transcripts: pd.DataFrame | Mapping[str, Iterable[str]],
    transcript_tpm: Mapping[str, Any] | pd.DataFrame | None = None,
    transcript_te: Mapping[str, Any] | pd.DataFrame | None = None,
    *,
    alpha: float = DEFAULT_TE_ALPHA,
    ensembl_release: int | None = None,
    require_release_match: bool = True,
    exclude_noncoding: bool = True,
    peptide_column: str = "peptide",
    transcript_id_column: str | None = None,
    tpm_column: str | None = None,
    te_column: str | None = None,
    biotype_column: str | None = None,
) -> pd.DataFrame:
    """Compute per-peptide coding-transcript summed TPM and TE-scaled translated flux.

    Sums abundance across all encoding coding transcripts (isoforms and
    paralogs) for each peptide::

        coding_tx_tpm_sum(p) = sum_{t: p in ORF(t)} TPM(t)
        translated_flux(p)   = sum_{t: p in ORF(t)} TPM(t) * 2^(alpha * TE_eff(t))

    In RNA+TE mode (``transcript_tpm is not None``), a missing or ``NaN``
    transcript ``TE(t)`` (such as an unannotated canine 5' UTR or novel
    transcript) is treated neutrally as ``0.0`` (multiplier ``1.0``) so missing
    5' UTR annotations never drop expressed candidates.

    In DNA-only mode (``transcript_tpm is None``), ``coding_tx_tpm_sum`` stays
    ``NaN`` (never fabricated as zero), ``translation_efficiency`` is the mean
    finite ``TE(t)`` across encoding coding transcripts (remaining ``NaN`` when
    all encoding transcripts lack TE), and ``translated_flux`` is
    ``2^(alpha * translation_efficiency)`` (remaining ``NaN`` when TE is
    missing).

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
        (for example from ``orfdata`` precomputed RiboNN tables or custom
        predictors). ``None`` leaves TE neutral (``translated_flux ==
        coding_tx_tpm_sum`` in RNA mode, or ``NaN`` in DNA-only mode).
    alpha : float, default 1.0
        Exponent scaling factor in ``2^(alpha * TE)``.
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
        Explicit TE column name override in *transcript_te*.
    biotype_column : str, optional
        Explicit biotype column name override in *peptide_transcripts*.

    Returns
    -------
    pandas.DataFrame
        One row per peptide with columns ``peptide``, ``coding_tx_tpm_sum``,
        ``translated_flux``, ``translation_efficiency``,
        ``n_encoding_coding_transcripts``, ``n_expressed_coding_transcripts``,
        ``n_te_matched_transcripts``, and ``n_te_missing_transcripts``.
    """
    alpha_val = _validate_alpha(alpha)
    if ensembl_release is not None and (isinstance(ensembl_release, bool) or not isinstance(ensembl_release, int)):
        raise ValueError(f"ensembl_release must be an integer or None, got {ensembl_release!r}")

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
    if transcript_te is not None:
        te_map, te_release = _coerce_transcript_scalar_map(
            transcript_te,
            label="transcript_te",
            value_candidates=_TE_COLUMN_CANDIDATES,
            explicit_id_col=transcript_id_column,
            explicit_val_col=te_column,
            nonnegative=False,
        )

    stated_releases = {
        label: rel
        for label, rel in (
            ("expected", ensembl_release),
            ("peptide_transcripts", pt_release),
            ("transcript_tpm", tpm_release),
            ("transcript_te", te_release),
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

    rows: list[dict[str, Any]] = []
    for pep in peptide_order:
        tids = by_peptide[pep]
        n_coding = len(tids)

        te_matched = 0
        te_missing = 0
        finite_tes: list[float] = []
        for tid in tids:
            te_val = None if te_map is None else te_map.get(tid)
            if te_val is None:
                te_missing += 1
            else:
                te_matched += 1
                finite_tes.append(te_val)

        if tpm_map is not None:
            tpm_sum = 0.0
            flux_sum = 0.0
            weighted_te_num = 0.0
            weighted_te_den = 0.0
            n_expressed = 0
            for tid in tids:
                raw_tpm = tpm_map.get(tid)
                tpm = 0.0 if raw_tpm is None else raw_tpm
                if tpm > 0.0:
                    n_expressed += 1
                tpm_sum += tpm
                te_val = None if te_map is None else te_map.get(tid)
                # Missing/NaN TE is treated neutrally as 0.0 (2^0 == 1.0) in RNA+TE mode.
                te_eff = 0.0 if te_val is None else te_val
                flux_sum += tpm * (2.0 ** (alpha_val * te_eff))
                if te_val is not None and tpm > 0.0:
                    weighted_te_num += tpm * te_val
                    weighted_te_den += tpm
            if weighted_te_den > 0.0:
                eff_te = weighted_te_num / weighted_te_den
            elif finite_tes:
                eff_te = sum(finite_tes) / len(finite_tes)
            else:
                eff_te = float("nan")
            rows.append({
                peptide_column: pep,
                CODING_TX_TPM_SUM_COLUMN: tpm_sum,
                TRANSLATED_FLUX_COLUMN: flux_sum,
                TRANSLATION_EFFICIENCY_COLUMN: eff_te,
                "n_encoding_coding_transcripts": n_coding,
                "n_expressed_coding_transcripts": n_expressed,
                "n_te_matched_transcripts": te_matched,
                "n_te_missing_transcripts": te_missing,
            })
        else:
            if finite_tes:
                mean_te = sum(finite_tes) / len(finite_tes)
                dna_flux = 2.0 ** (alpha_val * mean_te)
            else:
                mean_te = float("nan")
                dna_flux = float("nan")
            rows.append({
                peptide_column: pep,
                CODING_TX_TPM_SUM_COLUMN: float("nan"),
                TRANSLATED_FLUX_COLUMN: dna_flux,
                TRANSLATION_EFFICIENCY_COLUMN: mean_te,
                "n_encoding_coding_transcripts": n_coding,
                "n_expressed_coding_transcripts": 0,
                "n_te_matched_transcripts": te_matched,
                "n_te_missing_transcripts": te_missing,
            })

    cols = [
        peptide_column,
        CODING_TX_TPM_SUM_COLUMN,
        TRANSLATED_FLUX_COLUMN,
        TRANSLATION_EFFICIENCY_COLUMN,
        "n_encoding_coding_transcripts",
        "n_expressed_coding_transcripts",
        "n_te_matched_transcripts",
        "n_te_missing_transcripts",
    ]
    result = pd.DataFrame(rows, columns=cols)
    result.attrs["topiary_translated_flux_alpha"] = alpha_val
    if resolved_release is not None:
        result.attrs["ensembl_release"] = resolved_release
    return result


def attach_translated_flux(
    predictions: pd.DataFrame | Any,
    peptide_transcripts: pd.DataFrame | Mapping[str, Iterable[str]],
    transcript_tpm: Mapping[str, Any] | pd.DataFrame | None = None,
    transcript_te: Mapping[str, Any] | pd.DataFrame | None = None,
    *,
    alpha: float = DEFAULT_TE_ALPHA,
    ensembl_release: int | None = None,
    require_release_match: bool = True,
    exclude_noncoding: bool = True,
    peptide_column: str = "peptide",
    transcript_id_column: str | None = None,
    tpm_column: str | None = None,
    te_column: str | None = None,
    biotype_column: str | None = None,
    include_counts: bool = False,
):
    """Attach peptide-level coding-transcript summed TPM and translated flux to a prediction table.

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

    flux_df = compute_peptide_translated_flux(
        peptide_transcripts,
        transcript_tpm=transcript_tpm,
        transcript_te=transcript_te,
        alpha=alpha,
        ensembl_release=ensembl_release,
        require_release_match=require_release_match,
        exclude_noncoding=exclude_noncoding,
        peptide_column=peptide_column,
        transcript_id_column=transcript_id_column,
        tpm_column=tpm_column,
        te_column=te_column,
        biotype_column=biotype_column,
    )
    attach_cols = [
        CODING_TX_TPM_SUM_COLUMN,
        TRANSLATED_FLUX_COLUMN,
        TRANSLATION_EFFICIENCY_COLUMN,
    ]
    if include_counts:
        attach_cols.extend([
            "n_encoding_coding_transcripts",
            "n_expressed_coding_transcripts",
            "n_te_matched_transcripts",
            "n_te_missing_transcripts",
        ])

    indexed_flux = flux_df.set_index(peptide_column)
    out = df.copy()
    pep_series = out[peptide_column]
    for col in attach_cols:
        out[col] = pep_series.map(indexed_flux[col])
    out.attrs = dict(df.attrs)
    out.attrs["topiary_translated_flux_alpha"] = float(alpha)
    if "ensembl_release" in flux_df.attrs:
        out.attrs["ensembl_release"] = flux_df.attrs["ensembl_release"]

    if isinstance(predictions, TopiaryResult):
        return TopiaryResult(out, predictions.metadata)
    return out


def load_orfdata_translation_efficiency(
    species: str = "human",
    *,
    ensembl_release: int | None = None,
    cell_type: str | None = None,
) -> pd.DataFrame:
    """Load precomputed transcript-level translation efficiency from ``orfdata`` when available.

    Keeps Topiary free of PyTorch/RiboNN/ViennaRNA runtime dependencies by
    delegating precomputed Ensembl transcript TE tables to ``orfdata``
    (tracked in ``openvax/orfdata#282``).

    Parameters
    ----------
    species : str, default "human"
        Species name normalized via ``pyensembl.normalize_species_name``
        (e.g. ``"human"``, ``"mouse"``, ``"dog"``).
    ensembl_release : int, optional
        Optional Ensembl release to request / verify against the loaded table.
    cell_type : str, optional
        Optional cell-type or cancer-lineage TE column when provided by ``orfdata``.

    Returns
    -------
    pandas.DataFrame
        Transcript-level TE table with ``transcript_id`` and
        ``translation_efficiency`` columns (preserving explicit ``NaN`` for
        unannotated 5' UTRs) and ``attrs["ensembl_release"]`` when reported.

    Raises
    ------
    NotImplementedError
        If the installed ``orfdata`` release does not yet expose
        ``load_translation_efficiency`` (pending ``openvax/orfdata#282``).
    """
    import orfdata

    norm_species = normalize_species_name(species)
    loader = getattr(orfdata, "load_translation_efficiency", None)
    if loader is None:
        raise NotImplementedError(
            f"Installed orfdata {getattr(orfdata, '__version__', 'unknown')} does not yet "
            "expose load_translation_efficiency() (tracked in openvax/orfdata#282). "
            "Supply a transcript TE DataFrame or mapping directly to "
            "compute_peptide_translated_flux() / attach_translated_flux() or pass a "
            "'translation_efficiency' / 'te' column on your prediction table."
        )
    kwargs: dict[str, Any] = {"species": norm_species}
    if ensembl_release is not None:
        kwargs["ensembl_release"] = ensembl_release
    if cell_type is not None:
        kwargs["cell_type"] = cell_type
    table = loader(**kwargs)
    if not isinstance(table, pd.DataFrame):
        raise TypeError(
            f"orfdata.load_translation_efficiency returned {type(table).__name__}, expected DataFrame."
        )
    id_col = _pick_column(table, None, _TRANSCRIPT_ID_CANDIDATES, label="orfdata TE transcript_id")
    te_col = _pick_column(table, cell_type, _TE_COLUMN_CANDIDATES, label="orfdata TE")
    out = table.copy()
    if id_col != "transcript_id":
        out["transcript_id"] = out[id_col]
    if te_col != TRANSLATION_EFFICIENCY_COLUMN:
        out[TRANSLATION_EFFICIENCY_COLUMN] = out[te_col]
    out["transcript_id"] = out["transcript_id"].map(normalize_transcript_id)
    if ensembl_release is not None:
        stated = _extract_ensembl_release(out, label="orfdata TE")
        if stated is not None and stated != ensembl_release:
            raise ValueError(
                f"orfdata TE table Ensembl release {stated} does not match requested release {ensembl_release}."
            )
    return out


def _dna_only_te_multiplier(te, alpha: float | None):
    """Build ``2 ** (alpha * te.fillna(0.0))`` ignoring any RNA abundance columns."""
    from .ranking.base import Column, Const, _as_node
    from .ranking.translation import TranslationEfficiency

    eff_alpha = DEFAULT_TE_ALPHA if alpha is None else _validate_alpha(alpha)
    if te is None:
        te_node = TranslationEfficiency()
    elif isinstance(te, str):
        te_node = Column(te)
    else:
        te_node = _as_node(te)
    te_neutral = te_node.fillna(0.0)
    if math.isclose(eff_alpha, 1.0, rel_tol=0.0, abs_tol=1e-12):
        return Const(2.0) ** te_neutral
    return Const(2.0) ** (Const(eff_alpha) * te_neutral)


def odds_flux_expression(
    *,
    presentation_method: str | None = "mhcflurry",
    locus_c_weight: float = DEFAULT_HLA_C_WEIGHT,
    max_prob: float = DEFAULT_ODDS_MAX_PROB,
    alpha: float | None = None,
    abundance=None,
    te=None,
    dna_only: bool = False,
):
    """Build the uncompressed odds-space presentation × translated-flux DSL expression (#855).

    Multiplies in uncompressed odds space rather than raw sigmoid probability::

        locus_weight(c_weight) * Presentation[method].score.odds(max_prob) * log2(1 + translated_flux)

    In ``dna_only=True`` mode (no patient RNA-seq), strictly ignores RNA
    abundance columns and scales uncompressed odds by the TE multiplier
    ``2^(alpha * translation_efficiency().fillna(0.0))`` (neutral ``1.0`` where
    TE is missing or absent, such as unannotated canine 5' UTRs). Zero-fitting,
    batch-invariant (no cohort z-scoring), strictly non-negative, and
    serializable through ``parse(repr(expr))``.
    """
    from .ranking.accessors import Presentation
    from .ranking.translation import LocusWeight, TranslatedFlux

    pres = Presentation[presentation_method].score if presentation_method else Presentation.score
    odds = pres.odds(max_prob)
    locus = LocusWeight(c_weight=locus_c_weight)
    if dna_only:
        if abundance is not None:
            raise ValueError("abundance cannot be specified when dna_only=True")
        return locus * odds * _dna_only_te_multiplier(te, alpha)
    flux = TranslatedFlux(
        abundance=abundance,
        te=te,
        alpha=alpha,
        neutral_missing_te=True,
    )
    return locus * odds * (1.0 + flux).log2()


def inverse_rank_flux_expression(
    *,
    presentation_method: str | None = None,
    locus_c_weight: float = DEFAULT_HLA_C_WEIGHT,
    rank_eps: float = DEFAULT_RANK_EPS,
    alpha: float | None = None,
    abundance=None,
    te=None,
    dna_only: bool = False,
):
    """Build the uncompressed inverse-%rank × translated-flux DSL expression (#855).

    Evaluates::

        locus_weight(c_weight) * Presentation[method].rank.inverse_rank(rank_eps) * log2(1 + translated_flux)

    In ``dna_only=True`` mode, strictly ignores RNA abundance columns and uses
    ``2^(alpha * translation_efficiency().fillna(0.0))``. Zero-fitting,
    batch-invariant, strictly non-negative, and serializable through
    ``parse(repr(expr))``.
    """
    from .ranking.accessors import Presentation
    from .ranking.translation import LocusWeight, TranslatedFlux

    rank_node = (
        Presentation[presentation_method].rank
        if presentation_method
        else Presentation.rank
    )
    inv_rank = rank_node.inverse_rank(rank_eps)
    locus = LocusWeight(c_weight=locus_c_weight)
    if dna_only:
        if abundance is not None:
            raise ValueError("abundance cannot be specified when dna_only=True")
        return locus * inv_rank * _dna_only_te_multiplier(te, alpha)
    flux = TranslatedFlux(
        abundance=abundance,
        te=te,
        alpha=alpha,
        neutral_missing_te=True,
    )
    return locus * inv_rank * (1.0 + flux).log2()
