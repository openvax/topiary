"""Unified ingestion and scoring of external epitope reports (LENS, pVACseq, Exacto).

External reports cohabit with Topiary's :class:`~topiary.ProteinFragment`
pipeline instead of living as disconnected sidecar tables:

- :func:`load_external_source` parses a LENS, pVACseq, or Exacto file into an
  :class:`ExternalSource` carrying both its extracted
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

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from .cached import CachedPredictor
from .io import Metadata
from .io_exacto import read_exacto_fragments
from .io_lens import detect_lens_version, fragments_from_lens, read_lens
from .io_pvacseq import (
    detect_pvacseq_format,
    fragments_from_pvacseq,
    melt_pvacseq_algorithms,
    read_pvacseq,
)
from .protein_fragment import ProteinFragment
from .result import TopiaryResult
from .wide import concat_frames

EXTERNAL_FORMATS = frozenset({"lens", "pvacseq", "exacto"})
EXTERNAL_POLICIES = frozenset({"keep", "augment", "rescore"})


def detect_external_source_format(path: str | Path) -> str:
    """Detect whether *path* is a LENS, pVACseq, or Exacto TSV report.

    Parameters
    ----------
    path : str or Path
        Input TSV (plain or gzip-compressed).

    Returns
    -------
    str
        ``"pvacseq"``, ``"lens"``, or ``"exacto"``.

    Raises
    ------
    ValueError
        If the file header does not match any supported external report format.
    """
    from .io import _is_gzip_file

    filepath = Path(path)
    compression = "gzip" if _is_gzip_file(filepath) else "infer"
    header = pd.read_csv(filepath, sep="\t", nrows=0, compression=compression)
    columns = list(header.columns)
    col_set = set(columns)

    if detect_pvacseq_format(columns) is not None:
        return "pvacseq"
    if detect_lens_version(columns) is not None or (
        {"peptide", "antigen_source"} <= col_set
    ):
        return "lens"
    if (
        {"peptide_id", "mutant_peptide_sequence", "k"} <= col_set
        or {"peptide_id", "rna_id", "rna_sequence", "orf_start", "orf_end"} <= col_set
        or {"peptide_id", "primary_structure_sequence"} <= col_set
    ):
        return "exacto"

    raise ValueError(
        f"Could not detect external report format for {filepath.name} "
        f"(columns: {columns[:10]}). Pass format='lens', 'pvacseq', or 'exacto'."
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
        transcript_id = _clean(row.get("transcript")) or _clean(row.get("transcript_id"))
        start = row.get("mutation_start_in_peptide")
        end = row.get("mutation_end_in_peptide")
        start_int = None if start is None or pd.isna(start) else int(round(float(start)))
        end_int = None if end is None or pd.isna(end) else int(round(float(end)))
        return (
            _clean(row.get("source_sequence_name")),
            _clean(row.get("peptide")),
            _clean(row.get("wt_peptide")),
            _clean(row.get("variant")),
            _clean(row.get("gene")),
            transcript_id,
            start_int,
            end_int,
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
        start = fragment.target_intervals[0][0] if fragment.target_intervals else None
        end = fragment.target_intervals[0][1] if fragment.target_intervals else None
        return (
            src_name,
            peptide,
            (fragment.reference_sequence or "").strip(),
            (fragment.variant or "").strip(),
            (fragment.gene or "").strip(),
            (fragment.transcript_id or "").strip(),
            start,
            end,
        )
    return (
        src_name,
        peptide,
        str(fragment.annotations.get("pep_context") or "").strip(),
        (fragment.variant or "").strip(),
        (fragment.gene or "").strip(),
        (fragment.transcript_id or "").strip(),
    )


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

    def to_cached_predictor(self) -> CachedPredictor:
        """Wrap carried historical predictions in a :class:`~topiary.CachedPredictor`."""
        if self.predictions is None or self.predictions.df.empty:
            raise ValueError(
                f"ExternalSource ({self.format!r}) carries no historical predictions."
            )
        return CachedPredictor(self.predictions.long_df)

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


def _occurrences_from_fragments(fragments: list[ProteinFragment]) -> pd.DataFrame:
    """Build explicit peptide-occurrence records from external-report fragments."""
    rows: list[dict] = []
    for fragment in fragments:
        peptide = str(fragment.annotations.get("reported_peptide") or fragment.sequence)
        row: dict = {
            "prediction_id": fragment.fragment_id,
            "fragment_id": fragment.fragment_id,
            "source_sequence_name": (
                fragment.annotations.get("source_sequence_name") or fragment.fragment_id
            ),
            "peptide": peptide,
            "peptide_offset": 0,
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
        if isinstance(n_flank, str):
            row["n_flank"] = n_flank
        if isinstance(c_flank, str):
            row["c_flank"] = c_flank
        if fragment.target_intervals is not None:
            overlaps = fragment.peptide_overlaps_target(0, len(peptide))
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
    return pd.DataFrame(rows)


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
