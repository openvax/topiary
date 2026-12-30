"""Immunopeptidomics QC, functional HLA LOH auditing, and allele weighting (#978).

Provides ``mhcgnomes``-backed diagnostics and allele-masking helpers shared
between :mod:`topiary.proteome.archive`, :mod:`topiary.proteome.pipeline`, and
the proteome diagnostic report generator:

- :func:`audit_allele_depletion`: Detects severely depleted / functionally lost
  MHC alleles (for example HLA loss of heterozygosity or locus silencing) from
  Top-0.1% strong-binder mass-spectrometry recovery at expressed loci
  (``TPM >= 10``), comparing each allele against both the sample's best active
  HLA-A/B allele (or best active allele on non-human species) and its same-locus
  sister allele, alongside 9-mer P2/P9 anchor motif summaries.
- :func:`audit_tryptic_contamination`: Quantifies the non-binder MS tail
  (``%Rank > 5%``) and full-tryptic carryover (preceding amino acid in
  ``{K, R}`` and C-terminal residue in ``{K, R}``) from serum/housekeeping
  digests.
- :func:`mask_loh_alleles`: Masks functionally lost or excluded alleles to
  non-binder values while keeping the full candidate peptide universe intact so
  positive base rates are never distorted.
- :func:`normalize_excluded_alleles` and :func:`parse_allele_weights`:
  Canonicalize ``--exclude-alleles`` and ``--allele-weights`` specifications
  through ``mhcgnomes`` with fail-early validation.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import pandas as pd

from ..alleles import (
    allele_gene_name,
    allele_species_prefix,
    canonical_allele_name,
)

DEFAULT_RANK_COLUMN_CANDIDATES: tuple[str, ...] = (
    "netmhcpan_el_pr",
    "netmhcpan42_el_pr",
    "nmp42_el_pct",
    "mhcflurry_pres_pr",
    "mf_flank_pres_pct",
    "mhcprime_pr",
    "mhcprime_pct",
    "hlapollo_per_allele_pr",
    "hlapollo_global_pr",
    "hlapollo_pr",
    "hlapollo_global_pct",
    "hlapollo_per_allele_pct",
    "bigmhc_el_pr",
    "bigmhc_el_pct",
    "caphla_el_pr",
    "caphla_el_pct",
    "percentile_rank",
)

DEFAULT_ALLELE_COLUMN_CANDIDATES: tuple[str, ...] = (
    "allele",
    "netmhcpan_best_allele",
    "netmhcpan_el_best_allele",
    "nmp42_el_best_allele",
    "mhcflurry_best_allele",
    "mf_flank_best_allele",
    "mhcprime_best_allele",
    "hlapollo_best_allele",
    "hlapollo_global_best_allele",
    "bigmhc_el_best_allele",
    "bigmhc_best_allele",
    "caphla_el_best_allele",
    "caphla_best_allele",
    "best_allele",
)

DEFAULT_MS_COLUMN_CANDIDATES: tuple[str, ...] = (
    "is_ms_bioworks_astral",
    "is_ms_biognosys",
    "hitlist_ms_observed",
    "hitlist_dia_observed",
    "is_ms_hit",
    "ms_hit",
    "is_detected",
    "detected",
)

DEFAULT_TPM_COLUMN_CANDIDATES: tuple[str, ...] = (
    "peptide_tpm",
    "tpm",
    "alt_tpm",
    "bulk_gene_tpm",
    "gene_tpm",
)

DEFAULT_NFLANK_COLUMN_CANDIDATES: tuple[str, ...] = (
    "n_flank",
    "n_flank_15",
    "prev_aa",
)

DEFAULT_GENE_COLUMN_CANDIDATES: tuple[str, ...] = (
    "primary_gene_symbol",
    "primary_gene",
    "gene_symbol",
    "gene_name",
    "gene",
    "primary_gene_id",
    "gene_id",
)

DEFAULT_CTA_COLUMN_CANDIDATES: tuple[str, ...] = (
    "is_cta",
    "cta",
)

# Paired wide-table column metadata used when masking LOH alleles across
# per-predictor best-allele tables: (allele_col, rank_cols, score_cols, is_ba).
WIDE_PREDICTOR_MASK_SPECS: tuple[
    tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], bool], ...
] = (
    (
        ("mhcflurry_best_allele", "mf_flank_best_allele"),
        ("mhcflurry_pres_pr", "mf_flank_pres_pct"),
        ("mhcflurry_pres", "mf_flank_pres"),
        False,
    ),
    (
        ("mhcflurry_best_allele_no_flank", "mf_noflank_best_allele", "mf_pres_best_allele"),
        ("mhcflurry_pres_no_flank_pr", "mhcflurry_pres_pr_no_flank", "mf_noflank_pres_pct", "mf_pres_pct"),
        ("mhcflurry_pres_no_flank", "mf_noflank_pres", "mf_pres"),
        False,
    ),
    (
        ("mhcprime_best_allele",),
        ("mhcprime_pr", "mhcprime_pct"),
        ("mhcprime_score",),
        False,
    ),
    (
        ("hlapollo_best_allele", "hlapollo_global_best_allele"),
        ("hlapollo_per_allele_pr", "hlapollo_global_pr", "hlapollo_pr", "hlapollo_global_pct", "hlapollo_per_allele_pct"),
        ("hlapollo_logit",),
        False,
    ),
    (
        ("netmhcpan_best_allele", "netmhcpan_el_best_allele", "nmp42_el_best_allele"),
        ("netmhcpan_el_pr", "netmhcpan42_el_pr", "nmp42_el_pct"),
        ("netmhcpan_el", "nmp42_el", "nmp42_el_score"),
        False,
    ),
    (
        ("bigmhc_el_best_allele", "bigmhc_best_allele"),
        ("bigmhc_el_pr", "bigmhc_el_pct"),
        ("bigmhc_el",),
        False,
    ),
    (
        ("caphla_el_best_allele", "caphla_best_allele"),
        ("caphla_el_pr", "caphla_el_pct"),
        ("caphla_el",),
        False,
    ),
    (
        ("netmhcpan_ba_best_allele", "nmp42_ba_best_allele", "netmhcpan_best_allele"),
        ("netmhcpan_ba_pr", "netmhcpan42_ba_pr", "nmp42_ba_pct"),
        ("netmhcpan_ba", "nmp42_ba_nm"),
        True,
    ),
    (
        ("mhcflurry_ba_best_allele", "mf_flank_best_allele", "mf_aff_best_allele"),
        ("mhcflurry_ba_pr", "mf_flank_aff_pct", "mf_aff_pct"),
        ("mhcflurry_ba", "mf_flank_aff_nm", "mf_aff_nm"),
        True,
    ),
)


@dataclass(frozen=True)
class AlleleDepletionRecord:
    """Per-allele strong-binder MS recovery and functional MHC LOH audit record.

    Attributes
    ----------
    allele : str
        Canonical MHC allele name (via ``mhcgnomes``).
    locus : str
        Species-prefixed MHC gene locus (e.g. ``"HLA-A"``, ``"HLA-B"``,
        ``"HLA-C"``, ``"H2-K"``, ``"DLA-88"``).
    n_strong_binders : int
        Number of expressed (``TPM >= min_tpm`` when available) non-CTA
        strong-binder candidates (``rank <= rank_cutoff``) assigned to this
        allele.
    n_strong_binder_hits : int
        Number of those strong-binder candidates detected by mass spectrometry.
    recovery_top01_pct : float
        Percentage ``100 * n_strong_binder_hits / max(n_strong_binders, 1)``.
    total_hits : int
        Total MS-detected non-CTA peptides assigned to this allele.
    hit_share_pct : float
        Percentage of all sample MS hits assigned to this allele.
    vs_best_ab_ratio : float
        Recovery ratio relative to the sample's best classical HLA-A/B allele
        (or best active allele on non-human species).
    vs_same_locus_ratio : float
        Recovery ratio relative to the strongest allele sharing the same MHC
        locus.
    flagged_loh : bool
        ``True`` when the allele passes both depletion thresholds
        (``vs_best_ab_ratio < max_best_ab_ratio`` and
        ``vs_same_locus_ratio <= max_same_locus_ratio`` with
        ``n_strong_binders > 0``).
    motif_p2 : str
        Top two observed 9-mer P2 anchor residues among MS hits assigned to
        this allele (``"-"`` when no 9-mer hits exist).
    motif_p9 : str
        Top two observed 9-mer P9 anchor residues among MS hits assigned to
        this allele (``"-"`` when no 9-mer hits exist).
    """

    allele: str
    locus: str
    n_strong_binders: int
    n_strong_binder_hits: int
    recovery_top01_pct: float
    total_hits: int
    hit_share_pct: float
    vs_best_ab_ratio: float
    vs_same_locus_ratio: float
    flagged_loh: bool
    motif_p2: str = ""
    motif_p9: str = ""


@dataclass(frozen=True)
class TrypticQcSummary:
    """Non-binder tail and full-tryptic carryover QC summary for an MS dataset.

    Attributes
    ----------
    total_hits : int
        Number of MS-detected non-CTA peptides evaluated.
    n_nonbinders : int
        MS hits with percentile rank strictly greater than
        ``nonbinder_rank_cutoff`` (default ``5.0``).
    nonbinder_pct : float
        Percentage of MS hits classified as non-binders.
    nonbinder_rank_cutoff : float
        Percentile rank cutoff separating binders from non-binders.
    p99_binder_rank : float
        99th percentile rank across all MS hits.
    c_term_kr_pct : float
        Percentage of non-binder MS hits ending in lysine (``K``) or arginine
        (``R``).
    prev_aa_kr_pct : float
        Percentage of non-binder MS hits immediately preceded by ``K`` or ``R``
        (``0.0`` when no N-terminal flanking column is present).
    full_tryptic_pct : float
        Percentage of non-binder MS hits having both preceding ``K``/``R`` and
        C-terminal ``K``/``R``.
    flagged_tryptic_carryover : bool
        ``True`` when ``nonbinder_pct >= 5.0`` and ``full_tryptic_pct >= 35.0``
        (or ``c_term_kr_pct >= 50.0`` when flanking sequences are unavailable).
    top_nonbinder_genes : dict of str to int
        Top source genes ranked by non-binder MS hit count.
    """

    total_hits: int
    n_nonbinders: int
    nonbinder_pct: float
    nonbinder_rank_cutoff: float
    p99_binder_rank: float
    c_term_kr_pct: float
    prev_aa_kr_pct: float
    full_tryptic_pct: float
    flagged_tryptic_carryover: bool
    top_nonbinder_genes: dict[str, int] = field(default_factory=dict)


def _first_present(columns: Iterable[str], candidates: Sequence[str]) -> str | None:
    col_set = set(columns)
    for name in candidates:
        if name in col_set:
            return name
    return None


def allele_locus(allele: str) -> str:
    """Return the ``mhcgnomes``-derived species-prefixed MHC locus for *allele*.

    Uses :func:`topiary.allele_species_prefix` and
    :func:`topiary.allele_gene_name` rather than string-prefix splitting, so
    human (``"HLA-A*02:01"`` -> ``"HLA-A"``, ``"HLA-C*07:06"`` -> ``"HLA-C"``),
    mouse (``"H2-Kb"`` -> ``"H2-K"``), canine (``"DLA-88*508:01"`` ->
    ``"DLA-88"``), and Class II heterodimers
    (``"HLA-DQA1*01:01/DQB1*06:02"`` -> ``"HLA-DQA1/DQB1"``) resolve cleanly.

    Parameters
    ----------
    allele : str
        MHC allele string (canonical or raw).

    Returns
    -------
    str
        Species-prefixed MHC locus, gene name, or stripped raw input when
        unparseable.
    """
    text = str(allele or "").strip()
    if not text:
        return ""
    prefix = allele_species_prefix(text)
    gene = allele_gene_name(text)
    if prefix and gene:
        return f"{prefix}-{gene}"
    if gene:
        return gene
    return text


def _canonicalize_or_raw(allele: str) -> str:
    text = str(allele or "").strip()
    if not text:
        return ""
    try:
        return canonical_allele_name(text)
    except Exception:
        return text


def normalize_excluded_alleles(
    exclude_alleles: str | Iterable[str] | None,
) -> tuple[str, ...]:
    """Canonicalize and deduplicate an excluded-allele specification via ``mhcgnomes``.

    Parameters
    ----------
    exclude_alleles : str or iterable of str, optional
        Comma/whitespace-separated allele string or iterable of allele names
        (e.g. ``"HLA-B*08:01,HLA-C*07:06"`` or ``["B*08:01", "C*07:06"]``).

    Returns
    -------
    tuple of str
        Deduplicated canonical MHC allele names in input order.
    """
    if exclude_alleles is None:
        return ()
    tokens: list[str] = []
    raw_items = [exclude_alleles] if isinstance(exclude_alleles, str) else list(exclude_alleles)
    for item in raw_items:
        for comma_part in str(item).split(","):
            for tok in comma_part.split():
                cleaned = tok.strip()
                if cleaned:
                    tokens.append(cleaned)
    out: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        canon = canonical_allele_name(tok)
        if canon not in seen:
            seen.add(canon)
            out.append(canon)
    return tuple(out)


def parse_allele_weights(
    allele_weights: str | Sequence[str] | Mapping[str, float] | None,
) -> dict[str, float]:
    """Parse and canonicalize per-allele presentation weights via ``mhcgnomes``.

    Accepts a mapping (``{"HLA-B*08:01": 0.0, "HLA-C*07:06": 0.25}``), a
    comma/whitespace-separated CLI string
    (``"HLA-B*08:01=0.0,HLA-C*07:06=0.25"``), or a sequence of ``ALLELE=WEIGHT``
    tokens. Every allele is canonicalized via ``mhcgnomes`` and every weight
    must be a finite float ``>= 0.0``.

    Parameters
    ----------
    allele_weights : str, sequence of str, or mapping of str to float, optional
        Per-allele non-negative weights.

    Returns
    -------
    dict of str to float
        Canonical allele name -> finite non-negative weight.
    """
    if allele_weights is None:
        return {}
    parsed: dict[str, float] = {}
    if isinstance(allele_weights, Mapping):
        items: list[tuple[str, Any]] = [(str(k), v) for k, v in allele_weights.items()]
    else:
        raw_entries = (
            [allele_weights] if isinstance(allele_weights, str) else list(allele_weights)
        )
        items = []
        for entry in raw_entries:
            for comma_part in str(entry).split(","):
                for tok in comma_part.split():
                    cleaned = tok.strip()
                    if not cleaned:
                        continue
                    if "=" not in cleaned:
                        raise ValueError(
                            f"Invalid allele weight entry {cleaned!r}; expected "
                            "ALLELE=WEIGHT (for example 'HLA-B*08:01=0.0')."
                        )
                    raw_al, raw_w = cleaned.split("=", 1)
                    items.append((raw_al.strip(), raw_w.strip()))

    for raw_al, raw_w in items:
        canon = canonical_allele_name(raw_al)
        if isinstance(raw_w, bool):
            raise ValueError(
                f"Allele weight for {canon!r} must be a non-negative number, got bool {raw_w!r}."
            )
        try:
            weight = float(raw_w)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Allele weight for {canon!r} must be a finite number >= 0, got {raw_w!r}."
            ) from exc
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(
                f"Allele weight for {canon!r} must be a finite number >= 0, got {weight!r}."
            )
        parsed[canon] = weight
    return parsed


def validate_allele_exclusion_and_weights(
    exclude_alleles: Sequence[str],
    allele_weights: Mapping[str, float],
) -> None:
    """Reject contradictory configurations where an excluded allele carries weight > 0."""
    excluded_set = set(exclude_alleles)
    conflicts = [
        f"{al}={w}" for al, w in allele_weights.items() if al in excluded_set and float(w) > 0.0
    ]
    if conflicts:
        raise ValueError(
            "Contradictory exclude_alleles and allele_weights: "
            f"{', '.join(conflicts)} cannot both be excluded and assigned weight > 0."
        )


def _collapse_to_best_allele_per_peptide(
    df: pd.DataFrame,
    *,
    peptide_col: str,
    rank_col: str,
) -> pd.DataFrame:
    """Collapse a long ``(peptide, allele)`` table to one minimum-rank row per peptide."""
    if df.empty or peptide_col not in df.columns or not df[peptide_col].duplicated().any():
        return df
    ranks = pd.to_numeric(df[rank_col], errors="coerce").fillna(float("inf"))
    work = df.assign(__qc_rank__=ranks)
    best_idx = work.groupby(peptide_col, sort=False)["__qc_rank__"].idxmin()
    return df.loc[best_idx].reset_index(drop=True)


def audit_allele_depletion(
    df: pd.DataFrame,
    *,
    allele_col: str | None = None,
    rank_col: str | None = None,
    ms_col: str | None = None,
    tpm_col: str | None = None,
    cta_col: str | None = None,
    peptide_col: str = "peptide",
    rank_cutoff: float = 0.10,
    min_tpm: float = 10.0,
    max_best_ab_ratio: float = 0.08,
    max_same_locus_ratio: float = 0.32,
    deduplicate_by_best_rank: bool = True,
) -> list[AlleleDepletionRecord]:
    """Audit per-allele strong-binder MS recovery to detect functional MHC LOH or silencing.

    Flags an allele as severely depleted / functionally lost when its Top-0.1%
    strong-binder MS recovery (at ``TPM >= min_tpm`` when expression is present)
    is both strictly below ``max_best_ab_ratio`` (default ``0.08``) of the
    sample's best classical HLA-A/B allele (or best active allele on non-human
    species) and at or below ``max_same_locus_ratio`` (default ``0.32``) of its
    same-locus sister allele.

    Works on both wide per-peptide tables (one row per peptide with a best
    allele column) and long ``(peptide, allele)`` tables produced by
    :func:`topiary.proteome.materialize_sample_table`: when duplicate peptides
    appear across alleles and ``deduplicate_by_best_rank=True`` (the default),
    each peptide is assigned to its lowest-rank allele before counting hits and
    recoveries.

    Parameters
    ----------
    df : pandas.DataFrame
        Proteome prediction table with allele labels, percentile ranks, and
        binary MS detections.
    allele_col : str, optional
        Column holding MHC allele labels. Auto-detected when omitted.
    rank_col : str, optional
        Column holding eluted-ligand percentile ranks (lower is stronger).
        Auto-detected when omitted.
    ms_col : str, optional
        Binary MS detection indicator column. Auto-detected when omitted.
    tpm_col : str, optional
        Optional expression column in linear TPM used to filter strong binders
        to ``>= min_tpm``. Auto-detected when omitted.
    cta_col : str, optional
        Optional CTA indicator column; when present, non-CTA rows (``== 0`` /
        ``False``) are audited. Auto-detected when omitted.
    peptide_col : str, default "peptide"
        Peptide sequence column used for deduplication and 9-mer P2/P9 anchor
        motif summaries.
    rank_cutoff : float, default 0.10
        Strong-binder percentile rank cutoff.
    min_tpm : float, default 10.0
        Minimum linear TPM cutoff when *tpm_col* is present.
    max_best_ab_ratio : float, default 0.08
        Maximum recovery ratio relative to the best classical HLA-A/B allele
        (or best species allele) required to flag LOH.
    max_same_locus_ratio : float, default 0.32
        Maximum recovery ratio relative to the strongest allele at the same MHC
        locus required to flag LOH.
    deduplicate_by_best_rank : bool, default True
        Collapse long ``(peptide, allele)`` tables to each peptide's lowest-rank
        row before auditing.

    Returns
    -------
    list of AlleleDepletionRecord
        One audit record per unique non-empty allele, sorted alphabetically.
    """
    if df.empty:
        return []
    resolved_allele = allele_col or _first_present(df.columns, DEFAULT_ALLELE_COLUMN_CANDIDATES)
    resolved_rank = rank_col or _first_present(df.columns, DEFAULT_RANK_COLUMN_CANDIDATES)
    resolved_ms = ms_col or _first_present(df.columns, DEFAULT_MS_COLUMN_CANDIDATES)
    if resolved_allele is None or resolved_allele not in df.columns:
        raise ValueError(
            f"audit_allele_depletion requires an allele column; got allele_col={allele_col!r}."
        )
    if resolved_rank is None or resolved_rank not in df.columns:
        raise ValueError(
            f"audit_allele_depletion requires a percentile rank column; got rank_col={rank_col!r}."
        )
    if resolved_ms is None or resolved_ms not in df.columns:
        raise ValueError(
            f"audit_allele_depletion requires a binary MS detection column; got ms_col={ms_col!r}."
        )
    resolved_tpm = tpm_col if (tpm_col and tpm_col in df.columns) else (
        None if tpm_col is not None else _first_present(df.columns, DEFAULT_TPM_COLUMN_CANDIDATES)
    )
    resolved_cta = cta_col if (cta_col and cta_col in df.columns) else (
        None if cta_col is not None else _first_present(df.columns, DEFAULT_CTA_COLUMN_CANDIDATES)
    )

    sub = df
    if resolved_cta and resolved_cta in sub.columns:
        cta_vals = sub[resolved_cta].fillna(False)
        if pd.api.types.is_bool_dtype(cta_vals.dtype):
            sub = sub.loc[~cta_vals]
        else:
            sub = sub.loc[pd.to_numeric(cta_vals, errors="coerce").fillna(0) == 0]
    if sub.empty:
        return []

    if deduplicate_by_best_rank and peptide_col in sub.columns:
        sub = _collapse_to_best_allele_per_peptide(
            sub,
            peptide_col=peptide_col,
            rank_col=resolved_rank,
        )

    raw_alleles = sub[resolved_allele].fillna("").astype(str).str.strip()
    uniq_raw = [a for a in raw_alleles.unique().tolist() if a]
    if not uniq_raw:
        return []
    canon_map = {a: _canonicalize_or_raw(a) for a in uniq_raw}
    canon_series = raw_alleles.map(lambda x: canon_map.get(x, ""))
    alleles = sorted({a for a in canon_map.values() if a})

    ms_flags = sub[resolved_ms].fillna(0).astype(int)
    tot_hits = int(ms_flags.sum())
    ranks = pd.to_numeric(sub[resolved_rank], errors="coerce")
    sb_mask = ranks <= float(rank_cutoff)
    if resolved_tpm and resolved_tpm in sub.columns:
        tpm_vals = pd.to_numeric(sub[resolved_tpm], errors="coerce").fillna(0.0)
        sb_mask = sb_mask & (tpm_vals >= float(min_tpm))

    has_pep = peptide_col in sub.columns
    peptides = sub[peptide_col].fillna("").astype(str) if has_pep else None

    raw_rows: list[dict[str, Any]] = []
    for allele in alleles:
        loc = allele_locus(allele)
        al_mask = canon_series == allele
        al_sb_mask = al_mask & sb_mask
        n_sb = int(al_sb_mask.sum())
        h_sb = int(ms_flags.loc[al_sb_mask].sum()) if n_sb else 0
        rec = 100.0 * h_sb / max(n_sb, 1)
        h_all = int(ms_flags.loc[al_mask].sum())
        share = 100.0 * h_all / max(tot_hits, 1)

        if has_pep and peptides is not None and h_all > 0:
            hit_peps = peptides.loc[al_mask & (ms_flags == 1)].tolist()
            hits9 = [p for p in hit_peps if len(p) == 9]
        else:
            hits9 = []

        if hits9:
            p2 = ", ".join(
                f"{aa}:{round(100 * c / len(hits9))}%"
                for aa, c in Counter(p[1] for p in hits9).most_common(2)
            )
            p9 = ", ".join(
                f"{aa}:{round(100 * c / len(hits9))}%"
                for aa, c in Counter(p[-1] for p in hits9).most_common(2)
            )
        else:
            p2 = "-"
            p9 = "-"

        sp_prefix = allele_species_prefix(allele)
        gene = allele_gene_name(allele)
        is_human_ab = bool(sp_prefix == "HLA" and gene in ("A", "B"))
        raw_rows.append({
            "allele": allele,
            "locus": loc,
            "is_human_ab": is_human_ab,
            "n_sb": n_sb,
            "h_sb": h_sb,
            "rec": rec,
            "h_all": h_all,
            "share": share,
            "p2": p2,
            "p9": p9,
        })

    ab_recs = [r["rec"] for r in raw_rows if r["is_human_ab"]]
    max_ab = max(ab_recs) if ab_recs else max(r["rec"] for r in raw_rows)
    loc_max: dict[str, float] = {}
    for r in raw_rows:
        loc_max[r["locus"]] = max(loc_max.get(r["locus"], 0.0), r["rec"])

    records: list[AlleleDepletionRecord] = []
    for r in raw_rows:
        vs_ab = float(r["rec"] / max(max_ab, 1e-9)) if max_ab > 0.0 else 1.0
        same_loc_best = loc_max.get(r["locus"], 0.0)
        vs_loc = float(r["rec"] / max(same_loc_best, 1e-9)) if same_loc_best > 0.0 else 1.0
        flagged = bool(
            r["n_sb"] > 0
            and max_ab > 0.0
            and vs_ab < float(max_best_ab_ratio)
            and vs_loc <= float(max_same_locus_ratio)
        )
        records.append(
            AlleleDepletionRecord(
                allele=r["allele"],
                locus=r["locus"],
                n_strong_binders=r["n_sb"],
                n_strong_binder_hits=r["h_sb"],
                recovery_top01_pct=round(r["rec"], 3),
                total_hits=r["h_all"],
                hit_share_pct=round(r["share"], 2),
                vs_best_ab_ratio=round(vs_ab, 3),
                vs_same_locus_ratio=round(vs_loc, 3),
                flagged_loh=flagged,
                motif_p2=r["p2"],
                motif_p9=r["p9"],
            )
        )
    return records


def audit_tryptic_contamination(
    df: pd.DataFrame,
    *,
    peptide_col: str = "peptide",
    n_flank_col: str | None = None,
    rank_col: str | None = None,
    ms_col: str | None = None,
    gene_col: str | None = None,
    cta_col: str | None = None,
    nonbinder_rank_cutoff: float = 5.0,
    deduplicate_by_best_rank: bool = True,
) -> TrypticQcSummary:
    """Quantify non-binder fraction and full-tryptic (Prev & C-term K/R) carryover in MS hits.

    Evaluates non-CTA MS-detected peptides whose best eluted-ligand percentile
    rank exceeds ``nonbinder_rank_cutoff`` (default ``5.0``) and checks whether
    they carry full-tryptic cleavage signatures (preceding residue in ``{K, R}``
    and C-terminal residue in ``{K, R}``), characteristic of plasma or
    housekeeping tryptic digest carryover (e.g. ``APOB``, ``C3``, ``ALB``,
    ``C4B``, ``H4C11``).

    Parameters
    ----------
    df : pandas.DataFrame
        Proteome prediction table with MS hits and eluted-ligand percentile
        ranks.
    peptide_col : str, default "peptide"
        Peptide sequence column.
    n_flank_col : str, optional
        N-terminal flanking sequence column (last character is the preceding
        protein residue). Auto-detected when omitted.
    rank_col : str, optional
        Primary eluted-ligand percentile rank column. Auto-detected when omitted.
    ms_col : str, optional
        Binary MS hit indicator column. Auto-detected when omitted.
    gene_col : str, optional
        Gene symbol column used to report top non-binder source genes.
        Auto-detected when omitted.
    cta_col : str, optional
        Optional CTA indicator column (evaluates non-CTA rows when present).
        Auto-detected when omitted.
    nonbinder_rank_cutoff : float, default 5.0
        Percentile rank strictly above which an MS hit counts as a non-binder.
    deduplicate_by_best_rank : bool, default True
        Collapse long ``(peptide, allele)`` tables to each peptide's minimum
        rank before counting MS hits and non-binders.

    Returns
    -------
    TrypticQcSummary
        Diagnostic summary flagging tryptic carryover when ``nonbinder_pct >=
        5.0`` and ``full_tryptic_pct >= 35.0`` (or ``c_term_kr_pct >= 50.0``
        when no N-terminal flanking column is available).
    """
    resolved_rank = rank_col or _first_present(df.columns, DEFAULT_RANK_COLUMN_CANDIDATES)
    resolved_ms = ms_col or _first_present(df.columns, DEFAULT_MS_COLUMN_CANDIDATES)
    if resolved_rank is None or resolved_rank not in df.columns:
        raise ValueError(
            f"audit_tryptic_contamination requires a percentile rank column; got rank_col={rank_col!r}."
        )
    if resolved_ms is None or resolved_ms not in df.columns:
        raise ValueError(
            f"audit_tryptic_contamination requires a binary MS detection column; got ms_col={ms_col!r}."
        )
    if peptide_col not in df.columns:
        raise ValueError(
            f"audit_tryptic_contamination requires peptide column {peptide_col!r}."
        )

    resolved_nflank = n_flank_col if (n_flank_col and n_flank_col in df.columns) else (
        None if n_flank_col is not None else _first_present(df.columns, DEFAULT_NFLANK_COLUMN_CANDIDATES)
    )
    resolved_gene = gene_col if (gene_col and gene_col in df.columns) else (
        None if gene_col is not None else _first_present(df.columns, DEFAULT_GENE_COLUMN_CANDIDATES)
    )
    resolved_cta = cta_col if (cta_col and cta_col in df.columns) else (
        None if cta_col is not None else _first_present(df.columns, DEFAULT_CTA_COLUMN_CANDIDATES)
    )

    sub = df
    if resolved_cta and resolved_cta in sub.columns:
        cta_vals = sub[resolved_cta].fillna(False)
        if pd.api.types.is_bool_dtype(cta_vals.dtype):
            sub = sub.loc[~cta_vals]
        else:
            sub = sub.loc[pd.to_numeric(cta_vals, errors="coerce").fillna(0) == 0]

    if deduplicate_by_best_rank and not sub.empty:
        sub = _collapse_to_best_allele_per_peptide(
            sub,
            peptide_col=peptide_col,
            rank_col=resolved_rank,
        )

    ms_flags = sub[resolved_ms].fillna(0).astype(int) if not sub.empty else pd.Series(dtype=int)
    hits = sub.loc[ms_flags == 1] if not sub.empty else sub
    total_hits = int(len(hits))
    if total_hits == 0:
        return TrypticQcSummary(
            total_hits=0,
            n_nonbinders=0,
            nonbinder_pct=0.0,
            nonbinder_rank_cutoff=float(nonbinder_rank_cutoff),
            p99_binder_rank=0.0,
            c_term_kr_pct=0.0,
            prev_aa_kr_pct=0.0,
            full_tryptic_pct=0.0,
            flagged_tryptic_carryover=False,
            top_nonbinder_genes={},
        )

    ranks = pd.to_numeric(hits[resolved_rank], errors="coerce").to_numpy(dtype=np.float64)
    finite_ranks = ranks[np.isfinite(ranks)]
    p99 = float(np.percentile(finite_ranks, 99)) if len(finite_ranks) > 0 else 0.0
    nb_mask = np.isfinite(ranks) & (ranks > float(nonbinder_rank_cutoff))
    nb = hits.iloc[np.flatnonzero(nb_mask)]
    n_nb = int(len(nb))
    nb_pct = 100.0 * n_nb / total_hits

    if n_nb == 0:
        return TrypticQcSummary(
            total_hits=total_hits,
            n_nonbinders=0,
            nonbinder_pct=0.0,
            nonbinder_rank_cutoff=float(nonbinder_rank_cutoff),
            p99_binder_rank=round(p99, 2),
            c_term_kr_pct=0.0,
            prev_aa_kr_pct=0.0,
            full_tryptic_pct=0.0,
            flagged_tryptic_carryover=False,
            top_nonbinder_genes={},
        )

    c_kr = nb[peptide_col].fillna("").astype(str).str[-1:].isin(["K", "R"]).to_numpy(dtype=bool)
    c_kr_pct = float(100.0 * c_kr.mean())
    if resolved_nflank and resolved_nflank in nb.columns:
        prev_kr = nb[resolved_nflank].fillna("").astype(str).str[-1:].isin(["K", "R"]).to_numpy(dtype=bool)
        prev_kr_pct = float(100.0 * prev_kr.mean())
        full_tryp_pct = float(100.0 * (c_kr & prev_kr).mean())
        flagged = bool(nb_pct >= 5.0 and full_tryp_pct >= 35.0)
    else:
        prev_kr_pct = 0.0
        full_tryp_pct = 0.0
        flagged = bool(nb_pct >= 5.0 and c_kr_pct >= 50.0)

    top_genes: dict[str, int] = {}
    if resolved_gene and resolved_gene in nb.columns:
        gene_vals = nb[resolved_gene].dropna().astype(str)
        gene_vals = gene_vals.loc[gene_vals.str.strip() != ""]
        if not gene_vals.empty:
            top_genes = {str(k): int(v) for k, v in gene_vals.value_counts().head(6).items()}

    return TrypticQcSummary(
        total_hits=total_hits,
        n_nonbinders=n_nb,
        nonbinder_pct=round(nb_pct, 2),
        nonbinder_rank_cutoff=float(nonbinder_rank_cutoff),
        p99_binder_rank=round(p99, 2),
        c_term_kr_pct=round(c_kr_pct, 1),
        prev_aa_kr_pct=round(prev_kr_pct, 1),
        full_tryptic_pct=round(full_tryp_pct, 1),
        flagged_tryptic_carryover=flagged,
        top_nonbinder_genes=top_genes,
    )


def _match_excluded_allele_mask(
    series: pd.Series,
    excluded_canonical: set[str],
    excluded_raw: set[str],
) -> np.ndarray:
    """Return boolean mask matching *excluded_canonical* via memoized ``mhcgnomes`` parsing."""
    raw = series.fillna("").astype(str).str.strip()
    uniq = raw.unique().tolist()
    hit_values: set[str] = set()
    for val in uniq:
        if not val:
            continue
        if val in excluded_canonical or val in excluded_raw:
            hit_values.add(val)
            continue
        if _canonicalize_or_raw(val) in excluded_canonical:
            hit_values.add(val)
    if not hit_values:
        return np.zeros(len(series), dtype=bool)
    return raw.isin(hit_values).to_numpy(dtype=bool)


def mask_loh_alleles(
    df: pd.DataFrame,
    exclude_alleles: str | Iterable[str],
    *,
    predictor_specs: Sequence[Mapping[str, Any]] | None = None,
    inplace: bool = False,
) -> pd.DataFrame:
    """Mask functionally lost or excluded MHC alleles to non-binder values while keeping all rows.

    Preserves the full candidate row universe so positive base rates and
    precision-recall denominators are never distorted. Handles both:

    - **Wide per-peptide tables** with per-predictor ``*_best_allele`` columns
      (masking matched rows to ``rank=100.0``, EL ``score=0.0``, BA
      ``affinity=50000.0``, and ``best_allele=""``).
    - **Long ``(peptide, allele)`` tables** produced by
      :func:`topiary.proteome.materialize_sample_table` (masking ``*_pr`` /
      ``*_pct`` / ``percentile_rank`` to ``100.0``, ``*_ba`` / ``*_aff_nm`` to
      ``50000.0``, presentation scores to ``0.0``, and setting
      ``allele_weight=0.0``).

    Parameters
    ----------
    df : pandas.DataFrame
        Proteome prediction DataFrame (wide or long layout).
    exclude_alleles : str or iterable of str
        One or more MHC alleles to mask (canonicalized via ``mhcgnomes``).
    predictor_specs : sequence of mapping, optional
        Optional explicit predictor column descriptors (each with
        ``allele_col``, ``rank_col``, ``score_col``, ``is_ba``), used by
        :mod:`topiary.proteome.report`.
    inplace : bool, default False
        When ``True``, mutates *df* in place to avoid duplicating multi-million-
        row tables.

    Returns
    -------
    pandas.DataFrame
    """
    excluded = normalize_excluded_alleles(exclude_alleles)
    if not excluded or df.empty:
        return df if inplace else df.copy()

    raw_set: set[str] = set()
    if isinstance(exclude_alleles, str):
        raw_set.update(t.strip() for p in exclude_alleles.split(",") for t in p.split() if t.strip())
    else:
        raw_set.update(str(a).strip() for a in exclude_alleles if str(a).strip())
    canon_set = set(excluded)
    out = df if inplace else df.copy()

    # 1. Explicit predictor specs (e.g. from detect_proteome_columns in report.py)
    if predictor_specs is not None:
        # Compute per-allele-column masks BEFORE clearing any shared allele column
        # (for example when BA and EL share mf_flank_best_allele or netmhcpan_best_allele).
        spec_masks: dict[str, np.ndarray] = {}
        for pinfo in predictor_specs:
            acol = pinfo.get("allele_col")
            if acol and acol in out.columns and acol not in spec_masks:
                spec_masks[acol] = _match_excluded_allele_mask(out[acol], canon_set, raw_set)
        for pinfo in predictor_specs:
            acol = pinfo.get("allele_col")
            if not acol or acol not in spec_masks:
                continue
            mask = spec_masks[acol]
            if not mask.any():
                continue
            rcol = pinfo.get("rank_col")
            if rcol and rcol in out.columns:
                arr = out[rcol].to_numpy(np.float64, copy=True)
                arr[mask] = 100.0
                out[rcol] = arr
            scol = pinfo.get("score_col")
            if scol and scol in out.columns:
                arr = out[scol].to_numpy(np.float64, copy=True)
                arr[mask] = 50000.0 if pinfo.get("is_ba") else 0.0
                out[scol] = arr
        for acol, mask in spec_masks.items():
            if mask.any():
                al_arr = out[acol].fillna("").astype(str).to_numpy(dtype=object, copy=True)
                al_arr[mask] = ""
                out[acol] = al_arr
        return out

    # 2. Auto-detected wide per-predictor best-allele tables
    wide_matches: list[tuple[str, tuple[str, ...], tuple[str, ...], bool]] = []
    wide_masks: dict[str, np.ndarray] = {}
    for allele_cands, rank_cands, score_cands, is_ba in WIDE_PREDICTOR_MASK_SPECS:
        acol = _first_present(out.columns, allele_cands)
        if acol is None:
            continue
        wide_matches.append((acol, rank_cands, score_cands, is_ba))
        if acol not in wide_masks:
            wide_masks[acol] = _match_excluded_allele_mask(out[acol], canon_set, raw_set)

    handled_wide = bool(wide_matches)
    if handled_wide:
        for acol, rank_cands, score_cands, is_ba in wide_matches:
            mask = wide_masks[acol]
            if not mask.any():
                continue
            for rcol in rank_cands:
                if rcol in out.columns:
                    arr = out[rcol].to_numpy(np.float64, copy=True)
                    arr[mask] = 100.0
                    out[rcol] = arr
            for scol in score_cands:
                if scol in out.columns:
                    arr = out[scol].to_numpy(np.float64, copy=True)
                    arr[mask] = 50000.0 if is_ba else 0.0
                    out[scol] = arr
        for acol, mask in wide_masks.items():
            if mask.any():
                al_arr = out[acol].fillna("").astype(str).to_numpy(dtype=object, copy=True)
                al_arr[mask] = ""
                out[acol] = al_arr

    # 3. Long per-(peptide, allele) materialized tables
    if not handled_wide and "allele" in out.columns:
        mask = _match_excluded_allele_mask(out["allele"], canon_set, raw_set)
        if mask.any():
            for col in out.columns:
                if col == "allele" or not pd.api.types.is_numeric_dtype(out[col].dtype):
                    continue
                if col.endswith(("_pr", "_pct")) or col == "percentile_rank":
                    arr = out[col].to_numpy(np.float64, copy=True)
                    arr[mask] = 100.0
                    out[col] = arr
                elif col.endswith(("_ba", "_ba_no_flank", "_aff_nm")) or col == "affinity":
                    arr = out[col].to_numpy(np.float64, copy=True)
                    arr[mask] = 50000.0
                    out[col] = arr
                elif col.endswith(("_pres", "_pres_no_flank", "_el", "_score", "_im")) or col in ("score", "rank_score"):
                    arr = out[col].to_numpy(np.float64, copy=True)
                    arr[mask] = 0.0
                    out[col] = arr
            if "allele_weight" in out.columns:
                w_arr = out["allele_weight"].to_numpy(np.float64, copy=True)
                w_arr[mask] = 0.0
                out["allele_weight"] = w_arr
            else:
                w_arr = np.ones(len(out), dtype=np.float64)
                w_arr[mask] = 0.0
                out["allele_weight"] = w_arr

    return out
