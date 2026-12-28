"""Unified ingestion and scoring of external epitope reports (LENS, pVACseq, Exacto, Topiary TSV).

External reports cohabit with Topiary's :class:`~topiary.ProteinFragment`
pipeline instead of living as disconnected sidecar tables:

- :func:`load_external_source` parses a LENS, pVACseq, Exacto, or Topiary
  prediction file into an :class:`ExternalSource` carrying both its extracted
  :class:`~topiary.ProteinFragment` records and (when the report includes
  precomputed scores) a normalized long-form :class:`~topiary.TopiaryResult`.
- :func:`evaluate_external_source` executes one of three explicit scoring
  policies on the exact reported candidate universe (never silently scanning
  extra sliding windows):

  - ``"keep"`` — return the report's historical predictions as-is.
  - ``"augment"`` — retain historical predictions and add non-overlapping
    predictions from a :class:`~topiary.TopiaryPredictor`.
  - ``"rescore"`` — discard historical predictions and score the extracted
    peptide occurrences freshly with a :class:`~topiary.TopiaryPredictor`.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
import csv
from dataclasses import dataclass
import gzip
import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .cached import CachedPredictor
from .io import Metadata, read_csv, read_tsv
from .io_exacto import EXACTO_SCHEMAS, read_exacto_fragments
from .io_lens import detect_lens_version, fragments_from_lens, read_lens
from .io_pvacseq import (
    _pvacseq_fragment_key_for_row,
    _pvacseq_target_intervals_key,
    detect_pvacseq_format,
    fragments_from_pvacseq,
    melt_pvacseq_algorithms,
    read_pvacseq,
)
from .protein_fragment import ProteinFragment, make_fragment_id
from .ranking import stated_values
from .result import TopiaryResult
from .wide import concat_frames

EXTERNAL_FORMATS = frozenset({"lens", "pvacseq", "exacto", "topiary"})
EXTERNAL_POLICIES = frozenset({"keep", "augment", "rescore"})


def _read_external_header(filepath: Path) -> tuple[list[str], list[str], str]:
    """Read leading ``#`` comment lines, header column names, and delimiter."""
    from .io import _is_gzip_file

    opener = (
        (lambda p: gzip.open(p, "rt", encoding="utf-8", newline=""))
        if _is_gzip_file(filepath)
        else (lambda p: p.open("r", encoding="utf-8", newline=""))
    )
    comments: list[str] = []
    header_line = ""
    with opener(filepath) as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                comments.append(stripped)
                continue
            header_line = line
            break
    if not header_line:
        return comments, [], "\t"
    delimiter = "\t" if "\t" in header_line else ","
    columns = next(csv.reader([header_line], delimiter=delimiter))
    return comments, [c.strip() for c in columns], delimiter


def _has_topiary_comment_header(comments: list[str]) -> bool:
    return any(
        line.startswith("#topiary_version=") or line.startswith("#form=")
        for line in comments
    )


def detect_external_source_format(path: str | Path) -> str:
    """Detect whether *path* is a LENS, pVACseq, Exacto, or Topiary prediction table.

    Parameters
    ----------
    path : str or Path
        Input TSV/CSV (plain or gzip-compressed).

    Returns
    -------
    str
        ``"pvacseq"``, ``"lens"``, ``"exacto"``, or ``"topiary"``.

    Raises
    ------
    ValueError
        If the file header does not match any supported external report format.
    """
    filepath = Path(path)
    comments, columns, _ = _read_external_header(filepath)
    col_set = set(columns)

    if _has_topiary_comment_header(comments):
        return "topiary"
    if detect_pvacseq_format(columns) is not None:
        return "pvacseq"
    if detect_lens_version(columns) is not None or (
        {"peptide", "antigen_source"} <= col_set
    ):
        return "lens"
    if any(
        set(required) <= col_set
        for schema_name, required in EXACTO_SCHEMAS.items()
        if schema_name != "transcript_read_support"
    ):
        return "exacto"
    if (
        {"peptide", "kind", "prediction_method_name"} <= col_set
        and bool({"value", "score", "percentile_rank"} & col_set)
    ):
        return "topiary"

    raise ValueError(
        f"Could not detect external report format for {filepath.name} "
        f"(columns: {columns[:10]}). Expected LENS, pVACseq, Exacto, or Topiary TSV."
    )


def _fragment_key_for_row(row: dict, fmt: str) -> tuple:
    def _clean(val) -> str:
        if val is None:
            return ""
        try:
            if pd.isna(val):
                return ""
        except (TypeError, ValueError):
            pass
        return str(val).strip()

    if fmt == "pvacseq":
        return _pvacseq_fragment_key_for_row(row)
    if fmt == "topiary":
        return (
            _clean(row.get("fragment_id")),
            _clean(row.get("source_sequence_name")),
            _clean(row.get("peptide")),
            _clean(row.get("wt_peptide")),
            _clean(row.get("variant")),
            _clean(row.get("gene")),
            _clean(row.get("transcript_id")),
        )
    # LENS
    return (
        _clean(row.get("source_sequence_name")),
        _clean(row.get("peptide")),
        _clean(row.get("pep_context")),
        _clean(row.get("variant")),
        _clean(row.get("gene")),
        _clean(row.get("transcript_id")),
    )


def _fragment_key_for_fragment(fragment: ProteinFragment, fmt: str) -> tuple:
    src_name = str(fragment.annotations.get("source_sequence_name") or "").strip()
    peptide = str(fragment.annotations.get("reported_peptide") or fragment.sequence).strip()
    if fmt == "pvacseq":
        return (
            src_name,
            peptide,
            (fragment.reference_sequence or "").strip(),
            (fragment.variant or "").strip(),
            (fragment.gene or "").strip(),
            (fragment.transcript_id or "").strip(),
            _pvacseq_target_intervals_key(fragment.target_intervals),
        )
    if fmt == "topiary":
        orig_fid = str(fragment.annotations.get("source_fragment_id") or "").strip()
        return (
            orig_fid,
            src_name,
            peptide,
            (fragment.reference_sequence or "").strip(),
            (fragment.variant or "").strip(),
            (fragment.gene or "").strip(),
            (fragment.transcript_id or "").strip(),
        )
    return (
        src_name,
        peptide,
        str(fragment.annotations.get("pep_context") or "").strip(),
        (fragment.variant or "").strip(),
        (fragment.gene or "").strip(),
        (fragment.transcript_id or "").strip(),
    )


def _fragments_from_topiary_result(
    result: TopiaryResult,
    *,
    sample_name: Optional[str] = None,
) -> list[ProteinFragment]:
    """Extract deduplicated :class:`ProteinFragment` records from a Topiary table."""
    long_df = result.long_df
    if long_df.empty:
        return []

    def _opt_str(val) -> Optional[str]:
        if val is None:
            return None
        try:
            if pd.isna(val):
                return None
        except (TypeError, ValueError):
            pass
        text = str(val).strip()
        return text if text and text.lower() != "nan" else None

    def _opt_float(val) -> Optional[float]:
        if val is None:
            return None
        try:
            if pd.isna(val):
                return None
            return float(val)
        except (TypeError, ValueError):
            return None

    def _opt_int(val) -> Optional[int]:
        f = _opt_float(val)
        return None if f is None else int(round(f))

    unique_rows: list[dict] = []
    seen: set[tuple] = set()
    orig_fid_counts: Counter[str] = Counter()
    for row in long_df.to_dict("records"):
        peptide = _opt_str(row.get("peptide"))
        if not peptide:
            continue
        key = _fragment_key_for_row(row, "topiary")
        if key in seen:
            continue
        seen.add(key)
        unique_rows.append(row)
        orig_fid = _opt_str(row.get("fragment_id"))
        if orig_fid is not None:
            orig_fid_counts[orig_fid] += 1

    fragments: list[ProteinFragment] = []
    used_fids: set[str] = set()
    for row in unique_rows:
        peptide = _opt_str(row.get("peptide"))
        assert peptide is not None

        orig_fid = _opt_str(row.get("fragment_id"))
        src_name = _opt_str(row.get("source_sequence_name"))
        wt_peptide = _opt_str(row.get("wt_peptide"))
        variant = _opt_str(row.get("variant"))
        effect = _opt_str(row.get("effect"))
        effect_type = _opt_str(row.get("effect_type"))
        gene = _opt_str(row.get("gene"))
        gene_id = _opt_str(row.get("gene_id"))
        transcript_id = _opt_str(row.get("transcript_id"))
        transcript_name = _opt_str(row.get("transcript_name"))
        source_type = _opt_str(row.get("source_type")) or "external:topiary"
        row_sample = sample_name if sample_name is not None else _opt_str(row.get("sample_name"))

        annotations: dict = {
            "external_format": "topiary",
            "reported_peptide": peptide,
        }
        if src_name is not None:
            annotations["source_sequence_name"] = src_name
        if orig_fid is not None:
            annotations["source_fragment_id"] = orig_fid
        for flank_col in ("n_flank", "c_flank"):
            val = row.get(flank_col)
            if isinstance(val, str) and not pd.isna(val):
                annotations[flank_col] = val

        prov: dict[str, str] = {}
        gene_expr = _opt_float(row.get("gene_expression"))
        gene_expr_prov = _opt_str(row.get("gene_expression_provenance"))
        if gene_expr is not None and gene_expr_prov is not None:
            prov["gene_expression"] = gene_expr_prov

        if orig_fid is not None and orig_fid_counts[orig_fid] == 1 and orig_fid not in used_fids:
            fid = orig_fid
        else:
            payload = "|".join((
                orig_fid or "",
                src_name or "",
                peptide,
                wt_peptide or "",
                variant or "",
                gene or "",
                transcript_id or "",
            ))
            fid = make_fragment_id(
                orig_fid or src_name or variant or gene or "topiary",
                payload,
            )
            if fid in used_fids:
                suffix = 2
                while f"{fid}_{suffix}" in used_fids:
                    suffix += 1
                fid = f"{fid}_{suffix}"
        used_fids.add(fid)
        fragments.append(
            ProteinFragment(
                fragment_id=fid,
                source_type=source_type,
                sequence=peptide,
                reference_sequence=wt_peptide,
                variant=variant,
                effect=effect,
                effect_type=effect_type,
                gene=gene,
                gene_id=gene_id,
                transcript_id=transcript_id,
                transcript_name=transcript_name,
                gene_expression=gene_expr,
                transcript_expression=_opt_float(row.get("transcript_expression")),
                n_rna_overlapping_reads=_opt_int(row.get("n_rna_overlapping_reads")),
                n_rna_alt_reads=_opt_int(row.get("n_rna_alt_reads")),
                n_rna_ref_reads=_opt_int(row.get("n_rna_ref_reads")),
                field_provenance=prov,
                annotations=annotations,
                sample_name=row_sample,
            )
        )
    return fragments


def _attach_fragment_ids_to_predictions(
    result: TopiaryResult,
    fragments: list[ProteinFragment],
    fmt: str,
    sample_name: Optional[str],
) -> TopiaryResult:
    long_df = result.long_df.copy()
    if long_df.empty:
        if "fragment_id" not in long_df.columns:
            long_df["fragment_id"] = pd.Series([], dtype="str")
        return TopiaryResult(
            long_df,
            Metadata(
                form="long",
                models=dict(result.models),
                sources=list(result.sources),
                extra=dict(result.extra),
            ),
        )

    key_to_fid = {
        _fragment_key_for_fragment(f, fmt): f.fragment_id
        for f in fragments
    }
    fallback_by_src_pep = {
        (
            str(f.annotations.get("source_sequence_name") or "").strip(),
            str(f.annotations.get("reported_peptide") or f.sequence).strip(),
        ): f.fragment_id
        for f in fragments
    }
    fids = []
    for row in long_df.to_dict("records"):
        fid = key_to_fid.get(_fragment_key_for_row(row, fmt))
        if fid is None:
            src_val = row.get("source_sequence_name")
            pep_val = row.get("peptide")
            fid = fallback_by_src_pep.get((
                "" if src_val is None or pd.isna(src_val) else str(src_val).strip(),
                "" if pep_val is None or pd.isna(pep_val) else str(pep_val).strip(),
            ))
        fids.append(fid)
    long_df["fragment_id"] = fids
    if sample_name is not None:
        long_df["sample_name"] = sample_name

    meta = Metadata(
        form="long",
        models=dict(result.models),
        sources=list(result.sources),
        extra=dict(result.extra),
    )
    return TopiaryResult(long_df, meta)


@dataclass(frozen=True)
class ExternalSource:
    """An external epitope report represented as fragments plus optional carried scores.

    Parameters
    ----------
    format : str
        External format identifier: ``"lens"``, ``"pvacseq"``, or ``"exacto"``.
    fragments : list of ProteinFragment
        Candidate target fragments extracted from the report.
    predictions : TopiaryResult or None
        Carried historical predictions normalized to **long form** with
        ``fragment_id`` linked to ``fragments``, or ``None`` for sequence-only
        formats such as Exacto.
    source_label : str
        Human-readable provenance tag for this source.
    path : str, optional
        Source file path when loaded from disk.
    """

    format: str
    fragments: list[ProteinFragment]
    predictions: Optional[TopiaryResult]
    source_label: str
    path: str = ""

    def to_cached_predictor(
        self,
        prediction_method_name: Optional[str] = None,
        predictor_version: Optional[str] = None,
    ) -> CachedPredictor:
        """Wrap carried historical predictions in a :class:`~topiary.CachedPredictor`.

        Parameters
        ----------
        prediction_method_name : str, optional
            Required when the source carries predictions from multiple models
            (for example multi-model LENS or pVACseq ``all_epitopes`` reports).
        predictor_version : str, optional
            Filter to one stated version when multiple versions are present,
            or stamp an explicit version when the external report format does
            not record predictor versions (for example pVACseq reports).

        Returns
        -------
        CachedPredictor
            Single-model cache over the selected historical rows.

        Raises
        ------
        ValueError
            If the source carries no predictions, spans multiple models or
            versions without selection, or lacks a stated ``predictor_version``
            without one supplied. Use :class:`~topiary.HistoricalPredictor`
            for multi-model or unversioned historical tables.
        """
        if self.predictions is None or self.predictions.df.empty:
            raise ValueError(
                f"ExternalSource ({self.format!r}) carries no historical predictions."
            )
        df = self.predictions.long_df.copy()

        method_stated = (
            stated_values(df["prediction_method_name"])
            if "prediction_method_name" in df.columns
            else pd.Series(False, index=df.index)
        )
        available_methods = sorted({
            str(m).strip()
            for m in df.loc[method_stated, "prediction_method_name"]
        })

        if prediction_method_name is not None:
            if not isinstance(prediction_method_name, str) or not prediction_method_name.strip():
                raise ValueError(
                    "prediction_method_name must be a non-empty string when provided."
                )
            selected_method = prediction_method_name.strip()
            df = df[
                method_stated
                & (df["prediction_method_name"].astype("string").str.strip() == selected_method)
            ].copy()
            if df.empty:
                raise ValueError(
                    f"ExternalSource ({self.format!r}) has no predictions for "
                    f"prediction_method_name={selected_method!r}; available models: "
                    f"{available_methods}."
                )
        elif len(available_methods) > 1:
            raise ValueError(
                f"ExternalSource ({self.format!r}) carries predictions from multiple "
                f"models ({available_methods}); CachedPredictor holds a single "
                "(prediction_method_name, predictor_version) pair. Pass "
                "prediction_method_name=... to select one model, or use "
                "HistoricalPredictor for multi-model historical tables."
            )
        else:
            selected_method = available_methods[0] if available_methods else "<unstated>"

        ver_stated = (
            stated_values(df["predictor_version"])
            if "predictor_version" in df.columns
            else pd.Series(False, index=df.index)
        )
        stated_versions = sorted({
            str(v).strip()
            for v in df.loc[ver_stated, "predictor_version"]
        })

        if predictor_version is not None:
            if not isinstance(predictor_version, str) or not predictor_version.strip():
                raise ValueError(
                    "predictor_version must be a non-empty string when provided."
                )
            ver_clean = predictor_version.strip()
            if not ver_stated.any():
                df["predictor_version"] = ver_clean
            elif ver_clean in stated_versions:
                df = df[
                    ver_stated
                    & (df["predictor_version"].astype("string").str.strip() == ver_clean)
                ].copy()
            else:
                raise ValueError(
                    f"ExternalSource ({self.format!r}) has stated predictor_version(s) "
                    f"{stated_versions} for {selected_method!r}, none matching "
                    f"predictor_version={ver_clean!r}."
                )
        else:
            if not ver_stated.any():
                raise ValueError(
                    f"ExternalSource ({self.format!r}) carries no stated "
                    f"predictor_version for {selected_method!r} (required by "
                    "CachedPredictor). Pass an explicit predictor_version=... to "
                    "stamp historical rows, or use HistoricalPredictor for "
                    "unversioned reports."
                )
            if len(stated_versions) > 1 or (~ver_stated).any():
                raise ValueError(
                    f"ExternalSource ({self.format!r}) has multiple or partially "
                    f"missing predictor_version values ({stated_versions}) for "
                    f"{selected_method!r}. Pass predictor_version=... to select one "
                    "version, or use HistoricalPredictor."
                )

        return CachedPredictor(df)

    def evaluate(
        self,
        predictor=None,
        *,
        policy: str = "keep",
        use_flanks: bool = True,
    ) -> TopiaryResult:
        """Evaluate this source under ``"keep"``, ``"augment"``, or ``"rescore"``."""
        return evaluate_external_source(
            self,
            predictor=predictor,
            policy=policy,
            use_flanks=use_flanks,
        )


def load_external_source(
    path: str | Path,
    *,
    format: Optional[str] = None,
    sample_name: Optional[str] = None,
    tag: Optional[str] = None,
    melt_algorithms: bool = False,
    binding_metrics=None,
    sequence_mode: str = "peptide",
    **exacto_kwargs,
) -> ExternalSource:
    """Load a LENS, pVACseq, or Exacto report as an :class:`ExternalSource`.

    Always normalizes carried predictions to **long form** (resolving the
    historical LENS-wide vs pVACseq-long mismatch) and extracts aligned
    :class:`~topiary.ProteinFragment` records for every supported format.

    Parameters
    ----------
    path : str or Path
        Input report TSV path.
    format : {"lens", "pvacseq", "exacto"}, optional
        External report format. Auto-detected from columns when omitted.
    sample_name : str, optional
        Sample label applied to fragments and predictions (required by Exacto).
    tag : str, optional
        Custom provenance label overriding the default source label.
    melt_algorithms : bool, optional
        For pVACseq ``all_epitopes`` reports, also melt individual algorithm
        affinity columns via :func:`~topiary.melt_pvacseq_algorithms`.
    binding_metrics : mapping, optional
        Optional binding-column overrides forwarded to :func:`~topiary.read_lens`.
    sequence_mode : {"peptide", "context"}, optional
        Sequence mode forwarded to :func:`~topiary.fragments_from_lens`.
    **exacto_kwargs
        Additional keyword arguments forwarded to :func:`~topiary.read_exacto_fragments`
        (e.g. ``primary_structures``, ``transcript_read_support``).

    Returns
    -------
    ExternalSource
        Fragments + normalized long-form carried predictions (or ``None`` for Exacto).
    """
    filepath = Path(path)
    fmt = format.strip().lower() if isinstance(format, str) else detect_external_source_format(filepath)
    if fmt not in EXTERNAL_FORMATS:
        raise ValueError(
            f"Unsupported external format {fmt!r}; expected one of {sorted(EXTERNAL_FORMATS)}."
        )

    if fmt == "lens":
        raw = read_lens(filepath, tag=tag, binding_metrics=binding_metrics)
        fragments = fragments_from_lens(
            raw,
            sample_name=sample_name,
            sequence_mode=sequence_mode,
        )
        predictions = _attach_fragment_ids_to_predictions(raw, fragments, "lens", sample_name)
        label = raw.sources[0] if raw.sources else (tag or filepath.name)
        return ExternalSource(
            format="lens",
            fragments=fragments,
            predictions=predictions,
            source_label=label,
            path=str(filepath),
        )

    if fmt == "pvacseq":
        raw = read_pvacseq(filepath, tag=tag)
        if melt_algorithms:
            raw = melt_pvacseq_algorithms(raw)
        fragments = fragments_from_pvacseq(raw, sample_name=sample_name)
        predictions = _attach_fragment_ids_to_predictions(raw, fragments, "pvacseq", sample_name)
        label = raw.sources[0] if raw.sources else (tag or filepath.name)
        return ExternalSource(
            format="pvacseq",
            fragments=fragments,
            predictions=predictions,
            source_label=label,
            path=str(filepath),
        )

    if fmt == "topiary":
        _, _, delimiter = _read_external_header(filepath)
        raw = (
            read_tsv(filepath, tag=tag)
            if delimiter == "\t"
            else read_csv(filepath, tag=tag)
        )
        long_result = raw.to_long()
        fragments = _fragments_from_topiary_result(long_result, sample_name=sample_name)
        predictions = _attach_fragment_ids_to_predictions(
            long_result, fragments, "topiary", sample_name
        )
        label = (
            tag
            or (long_result.sources[0] if long_result.sources else None)
            or f"topiary:{filepath.name}"
        )
        return ExternalSource(
            format="topiary",
            fragments=fragments,
            predictions=predictions,
            source_label=label,
            path=str(filepath),
        )

    # Exacto (sequence/ORF only, no precomputed MHC scores)
    if sample_name is None:
        raise ValueError("Exacto external sources require sample_name.")
    fragments = read_exacto_fragments(
        filepath,
        sample_name=sample_name,
        tag=tag,
        **exacto_kwargs,
    )
    label = tag or f"exacto:{filepath.name}"
    return ExternalSource(
        format="exacto",
        fragments=fragments,
        predictions=None,
        source_label=label,
        path=str(filepath),
    )


def _coerce_nonneg_int(val) -> Optional[int]:
    if val is None or isinstance(val, (bool, np.bool_)):
        return None
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        return iv if iv >= 0 else None
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if math.isfinite(fv) and fv >= 0 and fv.is_integer():
            return int(fv)
    return None


def _resolve_occurrence_offset(
    fragment: ProteinFragment,
    peptide: str,
    exacto_obs: Optional[dict],
) -> Optional[int]:
    """Locate *peptide* in ``fragment.sequence`` without guessing ambiguous hits."""
    seq = fragment.sequence
    pep_len = len(peptide)
    if seq == peptide:
        return 0
    for candidate in (
        fragment.annotations.get("peptide_offset"),
        exacto_obs.get("peptide_start") if isinstance(exacto_obs, dict) else None,
    ):
        pos = _coerce_nonneg_int(candidate)
        if (
            pos is not None
            and pos + pep_len <= len(seq)
            and seq[pos:pos + pep_len] == peptide
        ):
            return pos
    pos = seq.find(peptide)
    if pos >= 0 and seq.find(peptide, pos + 1) < 0:
        return pos
    return None


def _occurrences_from_fragments(fragments: list[ProteinFragment]) -> pd.DataFrame:
    """Build explicit peptide-occurrence records from external-report fragments."""
    rows: list[dict] = []
    has_missing_offset = False
    for fragment in fragments:
        exacto_obs = fragment.annotations.get("exacto_observation")
        reported = fragment.annotations.get("reported_peptide")
        if isinstance(reported, str) and reported:
            peptide = reported
        elif isinstance(exacto_obs, dict):
            obs_peptide = exacto_obs.get("peptide")
            if isinstance(obs_peptide, str) and obs_peptide:
                peptide = obs_peptide
            else:
                raise ValueError(
                    "Exacto external source contains ORF/protein-only fragments "
                    "without reported peptides (e.g. translations or "
                    "primary_structures). Use "
                    "TopiaryPredictor.predict_from_fragments(source.fragments) "
                    "to scan sliding peptide windows."
                )
        else:
            peptide = fragment.sequence

        offset = _resolve_occurrence_offset(fragment, peptide, exacto_obs)
        if offset is None:
            has_missing_offset = True
        row: dict = {
            "prediction_id": fragment.fragment_id,
            "fragment_id": fragment.fragment_id,
            "source_sequence_name": (
                fragment.annotations.get("source_sequence_name") or fragment.fragment_id
            ),
            "peptide": peptide,
            "peptide_offset": offset if offset is not None else pd.NA,
            "source_type": fragment.source_type,
            "variant": fragment.variant,
            "effect": fragment.effect,
            "effect_type": fragment.effect_type,
            "gene": fragment.gene,
            "gene_id": fragment.gene_id,
            "transcript_id": fragment.transcript_id,
        }
        if fragment.sample_name is not None:
            row["sample_name"] = fragment.sample_name
        if fragment.gene_expression is not None:
            row["gene_expression"] = fragment.gene_expression
        if fragment.provenance_of("gene_expression") is not None:
            row["gene_expression_provenance"] = fragment.provenance_of("gene_expression")
        if fragment.transcript_expression is not None:
            row["transcript_expression"] = fragment.transcript_expression
        if fragment.reference_sequence is not None:
            row["wt_peptide"] = fragment.reference_sequence
        n_flank = fragment.annotations.get("n_flank")
        c_flank = fragment.annotations.get("c_flank")
        if not isinstance(n_flank, str) and isinstance(exacto_obs, dict):
            obs_n = exacto_obs.get("n_flank")
            if isinstance(obs_n, str):
                n_flank = obs_n
        if not isinstance(c_flank, str) and isinstance(exacto_obs, dict):
            obs_c = exacto_obs.get("c_flank")
            if isinstance(obs_c, str):
                c_flank = obs_c
        if isinstance(n_flank, str):
            row["n_flank"] = n_flank
        if isinstance(c_flank, str):
            row["c_flank"] = c_flank
        if fragment.target_intervals is not None and offset is not None:
            overlaps = fragment.peptide_overlaps_target(offset, offset + len(peptide))
            row["overlaps_target"] = overlaps
            if (fragment.source_type or "").startswith("variant"):
                row["contains_mutant_residues"] = overlaps
        if fragment.n_rna_overlapping_reads is not None:
            row["n_rna_overlapping_reads"] = fragment.n_rna_overlapping_reads
        if fragment.n_rna_alt_reads is not None:
            row["n_rna_alt_reads"] = fragment.n_rna_alt_reads
        if fragment.n_rna_ref_reads is not None:
            row["n_rna_ref_reads"] = fragment.n_rna_ref_reads
        for key, val in fragment.annotations.items():
            if str(key).startswith("_") or key in row:
                continue
            if isinstance(val, (list, dict)):
                continue
            row[str(key)] = val
        rows.append(row)
    frame = pd.DataFrame(rows)
    if has_missing_offset and "peptide_offset" in frame.columns:
        frame["peptide_offset"] = pd.array(
            [row["peptide_offset"] for row in rows],
            dtype="Int64",
        )
    return frame


def evaluate_external_source(
    source: ExternalSource,
    predictor=None,
    *,
    policy: str = "keep",
    use_flanks: bool = True,
) -> TopiaryResult:
    """Evaluate an :class:`ExternalSource` under ``"keep"``, ``"augment"``, or ``"rescore"``.

    - ``"keep"``: returns carried historical predictions in long form. Requires
      ``predictor is None`` and ``source.predictions is not None``.
    - ``"rescore"``: scores the exact reported peptide occurrences in
      ``source.fragments`` freshly via
      :meth:`~topiary.TopiaryPredictor.predict_from_peptide_occurrences`
      (never slicing extra sliding windows).
    - ``"augment"``: retains carried historical predictions and appends fresh
      predictions from ``predictor`` on the same reported occurrences, raising
      ``ValueError`` if ``predictor`` duplicates a ``(prediction_method_name,
      kind, fragment_id, peptide, allele)`` key already carried historically.

    Parameters
    ----------
    source : ExternalSource
        Loaded external source from :func:`load_external_source`.
    predictor : TopiaryPredictor, optional
        Live (or cached) predictor required for ``"augment"`` and ``"rescore"``.
    policy : {"keep", "augment", "rescore"}, optional
        Scoring policy (default ``"keep"``).
    use_flanks : bool, optional
        Whether to pass unambiguously known flanks to flank-aware predictors
        during ``"augment"`` / ``"rescore"`` (default ``True``).

    Returns
    -------
    TopiaryResult
        Long-form prediction result with ``extra["external_policy"]`` and
        ``extra["external_format"]`` recorded.
    """
    if not isinstance(source, ExternalSource):
        raise TypeError(f"Expected ExternalSource, got {type(source).__name__}.")
    if policy not in EXTERNAL_POLICIES:
        raise ValueError(
            f"Unsupported external policy {policy!r}; use one of {sorted(EXTERNAL_POLICIES)}."
        )

    if policy == "keep":
        if predictor is not None:
            raise ValueError(
                "policy='keep' returns carried predictions without running a predictor; "
                "omit predictor or use policy='augment' / policy='rescore'."
            )
        if source.predictions is None:
            raise ValueError(
                f"ExternalSource ({source.format!r}) carries no predictions; "
                "use policy='rescore' with a TopiaryPredictor."
            )
        carried = source.predictions.to_long()
        extra = dict(carried.extra)
        extra["external_format"] = source.format
        extra["external_policy"] = "keep"
        return TopiaryResult(
            carried.df.copy(),
            form="long",
            models=dict(carried.models),
            sources=list(carried.sources),
            extra=extra,
        )

    if predictor is None:
        raise ValueError(f"policy={policy!r} requires a TopiaryPredictor.")

    if policy == "augment" and source.predictions is None:
        raise ValueError(
            f"ExternalSource ({source.format!r}) carries no historical predictions to "
            "augment; use policy='rescore' instead."
        )

    if not source.fragments:
        empty_df = pd.DataFrame()
        return TopiaryResult(
            empty_df,
            form="long",
            sources=[source.source_label],
            extra={"external_format": source.format, "external_policy": policy},
        )

    occurrences = _occurrences_from_fragments(source.fragments)
    fresh_df = predictor.predict_from_peptide_occurrences(
        occurrences,
        use_flanks=use_flanks,
    )
    if "source" not in fresh_df.columns and not fresh_df.empty:
        fresh_df = fresh_df.copy()
        fresh_df["source"] = source.source_label

    fresh_models: OrderedDict[str, str] = OrderedDict()
    if "prediction_method_name" in fresh_df.columns and not fresh_df.empty:
        for method, rows in fresh_df.groupby("prediction_method_name", sort=False, dropna=True):
            vers = (
                rows["predictor_version"].dropna().astype(str).unique().tolist()
                if "predictor_version" in rows.columns
                else []
            )
            fresh_models[str(method)] = vers[0] if len(vers) == 1 else ""

    if policy == "rescore":
        return TopiaryResult(
            fresh_df,
            form="long",
            models=dict(fresh_models),
            sources=[source.source_label],
            extra={"external_format": source.format, "external_policy": "rescore"},
        )

    # policy == "augment"
    assert source.predictions is not None
    carried_df = source.predictions.long_df.copy()

    def _row_keys(frame: pd.DataFrame) -> set[tuple]:
        if frame.empty:
            return set()
        cols = ("prediction_method_name", "kind", "fragment_id", "peptide", "allele")
        keys = set()
        for row in frame.to_dict("records"):
            keys.add(tuple(
                "" if row.get(c) is None or pd.isna(row.get(c)) else str(row.get(c))
                for c in cols
            ))
        return keys

    overlap = _row_keys(carried_df) & _row_keys(fresh_df)
    if overlap:
        sample = sorted(overlap)[:3]
        raise ValueError(
            "policy='augment' found predictions duplicating carried "
            "(prediction_method_name, kind, fragment_id, peptide, allele) rows: "
            f"{sample}. Use policy='rescore' to replace historical scores or supply "
            "non-overlapping predictors."
        )

    combined = concat_frames([carried_df, fresh_df])
    merged_models = OrderedDict(source.predictions.models)
    for method, ver in fresh_models.items():
        merged_models.setdefault(method, ver)

    extra = dict(source.predictions.extra)
    extra["external_format"] = source.format
    extra["external_policy"] = "augment"
    return TopiaryResult(
        combined,
        form="long",
        models=dict(merged_models),
        sources=list(source.predictions.sources) or [source.source_label],
        extra=extra,
    )
