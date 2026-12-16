"""First-class RNA fusion caller and Isovar fusion ingestion into :class:`ProteinFragment`."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import csv
import gzip
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from .amino_acids import AMINO_ACIDS
from .evidence import FUSION_CALLER, RNA_ALIGNMENT
from .protein_fragment import ProteinFragment, fragments_for_sample, make_fragment_id, require_sample_name
from .serialization import normalize_python_types

FUSION_FORMATS = ("arriba", "star_fusion", "generic", "isovar")

_ARRIBA_CONFIDENCE_RANK = {"low": 1, "medium": 2, "high": 3}
_NULL_TOKENS = frozenset({"", ".", "na", "nan", "none", "null", "-"})
_VALID_PROTEIN_CHARS = frozenset(AMINO_ACIDS) | {"X", "U", "O", "B", "Z", "J"}


def _clean_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    text = str(value).strip()
    if text.lower() in _NULL_TOKENS:
        return None
    return text


def _clean_int(value: Any) -> Optional[int]:
    text = _clean_text(value)
    if text is None:
        return None
    try:
        parsed = int(float(text))
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def _open_text(path: Path):
    from .io import _is_gzip_file

    if path.suffix.lower() == ".gz" or _is_gzip_file(path):
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def _looks_like_json_file(path: Path) -> bool:
    """Return True when *path* begins with a JSON object or array token."""
    try:
        with _open_text(path) as handle:
            chunk = handle.read(4096).lstrip()
    except (OSError, UnicodeDecodeError):
        return False
    return bool(chunk) and chunk[0] in ("{", "[")


def _read_tabular_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with _open_text(path) as handle:
        first_line = handle.readline()
        if not first_line:
            return [], []
        delimiter = "\t" if "\t" in first_line else ","
        raw_headers = next(csv.reader([first_line], delimiter=delimiter))
        headers = [h.lstrip("#").strip() for h in raw_headers]
        reader = csv.DictReader(handle, fieldnames=headers, delimiter=delimiter)
        rows = [dict(row) for row in reader]
    return headers, rows


def detect_fusion_format(source: str | Path) -> str:
    """Detect whether *source* is an Arriba, STAR-Fusion, generic TSV, or Isovar fusion JSON.

    Parameters
    ----------
    source : str or pathlib.Path
        Path to a fusion caller output table (plain or ``.gz``) or Isovar
        fusion / ``RNACandidateSet`` JSON file.

    Returns
    -------
    {"arriba", "star_fusion", "generic", "isovar"}
    """
    path = Path(source)
    name_lower = path.name.lower()
    if name_lower.endswith(".json") or name_lower.endswith(".json.gz") or _looks_like_json_file(path):
        return "isovar"

    headers, _ = _read_tabular_rows(path)
    header_set = {h.lower() for h in headers}
    if {"gene1", "gene2", "peptide_sequence"} <= header_set and (
        "breakpoint1" in header_set or "split_reads1" in header_set or "reading_frame" in header_set
    ):
        return "arriba"
    if {"fusionname", "fusion_transl"} <= header_set or {
        "fusionname",
        "leftgene",
        "rightgene",
    } <= header_set:
        return "star_fusion"
    if any(
        col in header_set
        for col in (
            "peptide_sequence",
            "protein_sequence",
            "fusion_protein",
            "fusion_transl",
            "fusion_peptide",
            "sequence",
        )
    ):
        return "generic"
    raise ValueError(
        f"Unrecognized fusion file headers in {path.name!r}: {headers}. "
        "Expected Arriba (gene1/gene2/peptide_sequence), STAR-Fusion "
        "(FusionName/FUSION_TRANSL), generic fusion table, or Isovar JSON."
    )


def parse_junction_protein(
    raw_sequence: str,
    *,
    junction_index: Optional[int] = None,
    split_codon: bool = False,
    is_frameshift: bool = False,
) -> Optional[tuple[str, list[tuple[int, int]], Optional[int]]]:
    """Normalize a fusion protein sequence and compute junction-spanning ``target_intervals``.

    Supports Arriba-style ``|`` junction delimiters (including mixed-case split-codon
    highlighting such as ``AEMLGDLS|a...`` or ``AEMLGDL|sA...``), stop-codon clipping
    at the first ``*``, and explicit ``junction_index`` coordinates (e.g. from
    STAR-Fusion ``CDS_LEFT_RANGE``).

    Parameters
    ----------
    raw_sequence : str
        Raw fusion protein sequence, optionally containing ``|`` at the fusion
        breakpoint and ``*`` for stop codons.
    junction_index : int, optional
        0-based amino-acid index of the fusion junction when ``|`` is absent.
    split_codon : bool, optional
        Whether the codon at ``junction_index`` spans the exon-exon fusion
        boundary (producing a novel chimeric residue at ``[j, j + 1)``).
    is_frameshift : bool, optional
        Whether the 3' partner translates out of frame, making the entire
        downstream tail ``[j, len(seq))`` novel.

    Returns
    -------
    tuple of (sequence, target_intervals, junction_pos) or None
        ``None`` when the sequence is empty, terminates at a stop codon before
        the junction, or contains no usable amino-acid sequence.
    """
    text = _clean_text(raw_sequence)
    if not text:
        return None
    # Strip Arriba unknown-flank placeholders ('?') while keeping junction and stops.
    text = text.replace("?", "")
    if not text:
        return None

    inferred_split = split_codon
    j_pos = junction_index

    if "|" in text:
        parts = text.split("|")
        if len(parts) != 2:
            raise ValueError(
                f"Fusion sequence must contain at most one '|' junction marker; got {raw_sequence!r}."
            )
        left_raw, right_raw = parts
        if "*" in left_raw:
            # Stop codon occurred upstream of the fusion junction; no chimeric protein.
            return None
        stop_idx = right_raw.find("*")
        if stop_idx >= 0:
            right_raw = right_raw[:stop_idx]

        # Detect Arriba mixed-case split-codon convention (a single lowercase residue
        # adjacent to '|', while the rest of the sequence is uppercase).
        letters_only = "".join(ch for ch in (left_raw + right_raw) if ch.isalpha())
        has_mixed_case = any(ch.isupper() for ch in letters_only) and any(
            ch.islower() for ch in letters_only
        )
        left_upper = left_raw.upper()
        right_upper = right_raw.upper()
        cleaned = left_upper + right_upper
        if not cleaned:
            return None
        j_pos = len(left_upper)

        if has_mixed_case:
            if right_raw and right_raw[0].islower():
                inferred_split = True
            elif left_raw and left_raw[-1].islower():
                inferred_split = True
                j_pos = len(left_upper) - 1
    else:
        stop_idx = text.find("*")
        if stop_idx >= 0:
            if j_pos is not None and stop_idx < j_pos:
                return None
            text = text[:stop_idx]
        cleaned = text.upper()
        if not cleaned:
            return None

    # Validate amino-acid alphabet (allow standard AAs plus ambiguous letters like X).
    cleaned = "".join(ch for ch in cleaned if ch in _VALID_PROTEIN_CHARS)
    if not cleaned:
        return None

    if j_pos is None:
        return cleaned, [(0, len(cleaned))], None

    j_pos = max(0, min(int(j_pos), len(cleaned)))
    if is_frameshift:
        if j_pos >= len(cleaned):
            return None
        intervals = [(j_pos, len(cleaned))]
    elif inferred_split and j_pos < len(cleaned):
        intervals = [(j_pos, j_pos + 1)]
    else:
        # Clean in-frame boundary between residue j_pos-1 and j_pos.
        # ProteinFragment.peptide_overlaps_target checks (p_start < t_end and t_start < p_end),
        # so [(j_pos, j_pos)] matches strictly junction-crossing peptides (p_start < j_pos < p_end).
        if j_pos == 0 or j_pos == len(cleaned):
            return None
        intervals = [(j_pos, j_pos)]

    return cleaned, intervals, j_pos


def _window_around_target(
    sequence: str,
    target_intervals: list[tuple[int, int]],
    junction_pos: Optional[int],
    padding: Optional[int],
) -> tuple[str, list[tuple[int, int]], Optional[int]]:
    if padding is None:
        return sequence, target_intervals, junction_pos
    if padding < 0:
        raise ValueError(f"padding_around_junction must be non-negative; got {padding}.")
    t_start = min(s for s, _ in target_intervals)
    t_end = max(e for _, e in target_intervals)
    w_start = max(0, t_start - padding)
    w_end = min(len(sequence), t_end + padding)
    sliced = sequence[w_start:w_end]
    shifted_intervals = [(s - w_start, e - w_start) for s, e in target_intervals]
    shifted_j = None if junction_pos is None else (junction_pos - w_start)
    return sliced, shifted_intervals, shifted_j


def _parse_star_fusion_cds_left_range(raw: Optional[str]) -> tuple[Optional[int], bool]:
    """Parse STAR-Fusion ``CDS_LEFT_RANGE`` (e.g. ``'1-500'``) -> ``(junction_aa, split_codon)``."""
    text = _clean_text(raw)
    if not text or "-" not in text:
        return None, False
    parts = text.split("-", 1)
    try:
        start_nt = int(parts[0])
        end_nt = int(parts[1])
    except ValueError:
        return None, False
    if end_nt < start_nt or start_nt < 1:
        return None, False
    left_nt_len = end_nt - start_nt + 1
    return left_nt_len // 3, (left_nt_len % 3 != 0)


def _strip_gene_id_suffix(raw: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Split STAR-Fusion ``GENE^ENSG000001.2`` into ``(gene_name, gene_id)``."""
    text = _clean_text(raw)
    if text is None:
        return None, None
    if "^" in text:
        name, gid = text.split("^", 1)
        return _clean_text(name), _clean_text(gid)
    return text, None


def _row_to_fusion_fragment(
    row: Mapping[Any, Any],
    *,
    fmt: str,
    min_supporting_reads: Optional[int],
    padding_around_junction: Optional[int],
    include_frameshifts: bool,
    include_out_of_frame: bool,
    min_confidence: Optional[str],
) -> Optional[ProteinFragment]:
    lower = {str(k).lstrip("#").strip().lower(): v for k, v in row.items()}

    gene1: Optional[str] = None
    gene2: Optional[str] = None
    gene_id1: Optional[str] = None
    gene_id2: Optional[str] = None
    tx1: Optional[str] = None
    tx2: Optional[str] = None
    bp1: Optional[str] = None
    bp2: Optional[str] = None
    reading_frame: Optional[str] = None
    confidence: Optional[str] = None
    raw_seq: Optional[str] = None
    junction_idx: Optional[int] = None
    split_codon = False
    junction_reads: Optional[int] = None
    spanning_frags: Optional[int] = None
    caller_name = fmt

    if fmt == "arriba":
        gene1 = _clean_text(lower.get("gene1"))
        gene2 = _clean_text(lower.get("gene2"))
        gene_id1 = _clean_text(lower.get("gene_id1"))
        gene_id2 = _clean_text(lower.get("gene_id2"))
        tx1 = _clean_text(lower.get("transcript_id1"))
        tx2 = _clean_text(lower.get("transcript_id2"))
        bp1 = _clean_text(lower.get("breakpoint1"))
        bp2 = _clean_text(lower.get("breakpoint2"))
        reading_frame = _clean_text(lower.get("reading_frame"))
        confidence = _clean_text(lower.get("confidence"))
        raw_seq = _clean_text(lower.get("peptide_sequence"))
        sr1 = _clean_int(lower.get("split_reads1"))
        sr2 = _clean_int(lower.get("split_reads2"))
        disc = _clean_int(lower.get("discordant_mates"))
        if sr1 is not None or sr2 is not None:
            junction_reads = (sr1 or 0) + (sr2 or 0)
        if junction_reads is not None or disc is not None:
            spanning_frags = (junction_reads or 0) + (disc or 0)
    elif fmt == "star_fusion":
        fusion_name_raw = _clean_text(lower.get("fusionname"))
        gene1, gene_id1 = _strip_gene_id_suffix(lower.get("leftgene"))
        gene2, gene_id2 = _strip_gene_id_suffix(lower.get("rightgene"))
        if (gene1 is None or gene2 is None) and fusion_name_raw and "--" in fusion_name_raw:
            p1, p2 = fusion_name_raw.split("--", 1)
            gene1 = gene1 or _clean_text(p1)
            gene2 = gene2 or _clean_text(p2)
        tx1 = _clean_text(lower.get("cds_left_id"))
        tx2 = _clean_text(lower.get("cds_right_id"))
        bp1 = _clean_text(lower.get("leftbreakpoint"))
        bp2 = _clean_text(lower.get("rightbreakpoint"))
        reading_frame = _clean_text(lower.get("prot_fusion_type"))
        raw_seq = _clean_text(lower.get("fusion_transl"))
        junction_idx, split_codon = _parse_star_fusion_cds_left_range(
            lower.get("cds_left_range")
        )
        junction_reads = _clean_int(lower.get("junctionreadcount"))
        span_only = _clean_int(lower.get("spanningfragcount"))
        if junction_reads is not None or span_only is not None:
            spanning_frags = (junction_reads or 0) + (span_only or 0)
    else:
        caller_name = _clean_text(lower.get("caller") or lower.get("fusion_caller")) or "generic"
        fusion_name_raw = _clean_text(
            lower.get("fusion_name") or lower.get("fusionname") or lower.get("fusion")
        )
        gene1 = _clean_text(lower.get("gene1") or lower.get("5p_gene") or lower.get("left_gene"))
        gene2 = _clean_text(lower.get("gene2") or lower.get("3p_gene") or lower.get("right_gene"))
        if (gene1 is None or gene2 is None) and fusion_name_raw and "--" in fusion_name_raw:
            p1, p2 = fusion_name_raw.split("--", 1)
            gene1 = gene1 or _clean_text(p1)
            gene2 = gene2 or _clean_text(p2)
        gene_id1 = _clean_text(lower.get("gene_id1") or lower.get("5p_gene_id"))
        gene_id2 = _clean_text(lower.get("gene_id2") or lower.get("3p_gene_id"))
        tx1 = _clean_text(lower.get("transcript_id1") or lower.get("5p_transcript_id") or lower.get("transcript1"))
        tx2 = _clean_text(lower.get("transcript_id2") or lower.get("3p_transcript_id") or lower.get("transcript2"))
        bp1 = _clean_text(lower.get("breakpoint1") or lower.get("5p_breakpoint"))
        bp2 = _clean_text(lower.get("breakpoint2") or lower.get("3p_breakpoint"))
        reading_frame = _clean_text(
            lower.get("reading_frame") or lower.get("effect_type") or lower.get("prot_fusion_type")
        )
        confidence = _clean_text(lower.get("confidence"))
        raw_seq = _clean_text(
            lower.get("peptide_sequence")
            or lower.get("protein_sequence")
            or lower.get("fusion_protein")
            or lower.get("fusion_transl")
            or lower.get("fusion_peptide")
            or lower.get("sequence")
        )
        junction_idx = _clean_int(
            lower.get("junction_position")
            or lower.get("junction_aa")
            or lower.get("breakpoint_aa")
        )
        split_flag = _clean_text(lower.get("split_codon"))
        split_codon = bool(split_flag and split_flag.lower() in ("true", "1", "yes"))
        junction_reads = _clean_int(
            lower.get("junction_reads")
            or lower.get("split_reads")
            or lower.get("supporting_reads")
            or lower.get("n_rna_alt_reads")
            or lower.get("rna_alt_reads")
        )
        spanning_frags = _clean_int(
            lower.get("spanning_fragments")
            or lower.get("junction_fragments")
            or lower.get("n_rna_alt_fragments")
        )
        if spanning_frags is None:
            spanning_frags = junction_reads

    if not raw_seq:
        return None

    # Filter by Arriba/generic confidence if requested.
    if min_confidence is not None:
        min_rank = _ARRIBA_CONFIDENCE_RANK.get(min_confidence.strip().lower())
        if min_rank is None:
            raise ValueError(
                f"min_confidence must be one of {sorted(_ARRIBA_CONFIDENCE_RANK)}; got {min_confidence!r}."
            )
        row_rank = _ARRIBA_CONFIDENCE_RANK.get((confidence or "").lower(), 0)
        if row_rank < min_rank:
            return None

    # Filter by supporting read/fragment count if requested.
    support_count = spanning_frags if spanning_frags is not None else junction_reads
    if min_supporting_reads is not None:
        if support_count is None or support_count < min_supporting_reads:
            return None

    rf_norm = (reading_frame or "").lower().replace("-", "_").replace(" ", "_")
    is_frameshift = "out_of_frame" in rf_norm or "frameshift" in rf_norm
    if is_frameshift and not (include_frameshifts and include_out_of_frame):
        return None

    parsed = parse_junction_protein(
        raw_seq,
        junction_index=junction_idx,
        split_codon=split_codon,
        is_frameshift=is_frameshift,
    )
    if parsed is None:
        return None
    sequence, target_intervals, junction_pos = parsed
    sequence, target_intervals, junction_pos = _window_around_target(
        sequence,
        target_intervals,
        junction_pos,
        padding_around_junction,
    )
    if not sequence:
        return None

    fusion_name = (
        f"{gene1}--{gene2}"
        if gene1 and gene2
        else (gene1 or gene2 or "fusion")
    )
    variant_label = f"{bp1}::{bp2}" if bp1 and bp2 else (bp1 or bp2)
    effect_type = "FrameshiftFusion" if is_frameshift else "InFrameFusion"
    effect_label = f"{fusion_name} ({reading_frame})" if reading_frame else fusion_name

    counts: dict[str, Optional[int]] = {}
    provenance: dict[str, str] = {}
    if junction_reads is not None:
        counts["n_rna_alt_reads"] = junction_reads
        counts["n_rna_alt_reads_supporting_protein_sequence"] = junction_reads
        provenance["n_rna_alt_reads"] = "measured"
        provenance["n_rna_alt_reads_supporting_protein_sequence"] = "measured"
    if spanning_frags is not None:
        counts["n_rna_alt_fragments"] = spanning_frags
        counts["n_rna_alt_fragments_supporting_protein_sequence"] = spanning_frags
        provenance["n_rna_alt_fragments"] = "measured"
        provenance["n_rna_alt_fragments_supporting_protein_sequence"] = "measured"

    annotations: dict[str, Any] = {
        "sequence_source": FUSION_CALLER,
        "fusion_caller": caller_name,
        "fusion_name": fusion_name,
    }
    if counts:
        annotations["rna_evidence_method"] = RNA_ALIGNMENT
    for key, val in (
        ("fusion_gene1", gene1),
        ("fusion_gene2", gene2),
        ("fusion_gene_id1", gene_id1),
        ("fusion_gene_id2", gene_id2),
        ("fusion_transcript_id1", tx1),
        ("fusion_transcript_id2", tx2),
        ("fusion_breakpoint1", bp1),
        ("fusion_breakpoint2", bp2),
        ("fusion_reading_frame", reading_frame),
        ("fusion_confidence", confidence),
        ("fusion_junction_position", junction_pos),
    ):
        if val is not None:
            annotations[key] = normalize_python_types(val)

    id_prefix = f"fusion:{fusion_name}"
    if tx1 and tx2:
        id_prefix = f"{id_prefix}:{tx1}--{tx2}"
    elif variant_label:
        id_prefix = f"{id_prefix}:{variant_label}"

    return ProteinFragment(
        fragment_id=make_fragment_id(id_prefix, f"{sequence}|{target_intervals}"),
        source_type="fusion",
        sequence=sequence,
        target_intervals=target_intervals,
        variant=variant_label,
        effect=effect_label,
        effect_type=effect_type,
        gene=fusion_name,
        gene_id=gene_id1 or gene_id2,
        transcript_id=tx1 or tx2,
        n_rna_alt_reads=junction_reads,
        n_rna_alt_reads_supporting_protein_sequence=junction_reads,
        n_rna_alt_fragments=spanning_frags,
        n_rna_alt_fragments_supporting_protein_sequence=spanning_frags,
        field_provenance=provenance,
        annotations=annotations,
    )


def fragments_from_fusions(
    source: str | Path | pd.DataFrame | Mapping[str, Any] | Iterable[Mapping[str, Any]],
    *,
    format: Optional[str] = None,
    sample_name: Optional[str] = None,
    min_supporting_reads: Optional[int] = None,
    padding_around_junction: Optional[int] = None,
    include_frameshifts: bool = True,
    include_out_of_frame: bool = True,
    min_confidence: Optional[str] = None,
    gene_expression=None,
) -> list[ProteinFragment]:
    """Load RNA fusion caller outputs or Isovar fusion records into :class:`ProteinFragment` objects.

    Supports Arriba (``fusions.tsv``), STAR-Fusion coding-effect tables
    (``star-fusion.fusion_predictions.abridged.coding_effect.tsv``), generic /
    pVACfuse / INTEGRATE fusion tables, and Isovar fusion JSON /
    ``RNACandidateSet`` inputs. Emits chimeric fragments with exact
    junction-spanning ``target_intervals`` so MHC predictors score every
    junction-crossing peptide without requiring a DNA SV VCF breakpoint.

    Parameters
    ----------
    source : str, pathlib.Path, pandas.DataFrame, Mapping, or iterable of Mapping
        Fusion caller table path (plain or ``.gz``), DataFrame, iterable of
        row dicts, or an Isovar fusion JSON / ``RNACandidateSet``.
    format : {"arriba", "star_fusion", "generic", "isovar"}, optional
        Explicit format override; auto-detected from extension and column
        headers when omitted.
    sample_name : str, optional
        Optional sample label applied to each returned fragment.
    min_supporting_reads : int, optional
        Minimum supporting junction/spanning read count required to retain a
        fusion fragment.
    padding_around_junction : int, optional
        Optional number of amino acids to keep on each side of the target
        interval (useful for long full-length fusion translations; ``None``
        retains the full translated sequence).
    include_frameshifts : bool, optional
        Whether to retain frameshift fusions (default ``True``).
    include_out_of_frame : bool, optional
        Alias for ``include_frameshifts`` matching Arriba's ``out-of-frame``
        terminology (default ``True``).
    min_confidence : {"low", "medium", "high"}, optional
        Minimum Arriba/caller confidence tier required when specified.
    gene_expression : BulkGeneExpressionLookup, CohortProxyExpressionLookup, or dict, optional
        Optional whole-gene expression source to attach to the returned
        fragments (matching either the 5' or 3' partner gene).

    Returns
    -------
    list of ProteinFragment
        One deduplicated ``source_type="fusion"`` (or ``"sv:fusion_rna_assembled"``
        for Isovar inputs) fragment per translatable fusion record.
    """
    if sample_name is not None:
        sample_name = require_sample_name(sample_name)
    if format is not None and format not in FUSION_FORMATS:
        raise ValueError(
            f"Unsupported fusion format {format!r}; use one of {FUSION_FORMATS}."
        )

    # Delegate Isovar RNACandidateSet / fusion JSON directly to fragments_from_isovar.
    is_isovar_obj = type(source).__module__.startswith("isovar")
    if format == "isovar" or is_isovar_obj or isinstance(source, Mapping):
        from .io_isovar import fragments_from_isovar

        return fragments_from_isovar(
            source,
            kinds=("fusion",),
            sample_name=sample_name,
            gene_expression=gene_expression,
        )

    if isinstance(source, (str, Path)):
        path = Path(source)
        fmt = format or detect_fusion_format(path)
        if fmt == "isovar":
            from .io_isovar import fragments_from_isovar

            return fragments_from_isovar(
                path,
                kinds=("fusion",),
                sample_name=sample_name,
                gene_expression=gene_expression,
            )
        _, rows = _read_tabular_rows(path)
    elif isinstance(source, pd.DataFrame):
        rows = source.to_dict("records")
        if format is not None:
            fmt = format
        else:
            header_set = {str(c).lstrip("#").strip().lower() for c in source.columns}
            if {"gene1", "gene2", "peptide_sequence"} <= header_set and (
                "breakpoint1" in header_set or "split_reads1" in header_set
            ):
                fmt = "arriba"
            elif {"fusionname", "fusion_transl"} <= header_set:
                fmt = "star_fusion"
            else:
                fmt = "generic"
    else:
        rows = [dict(r) for r in source]
        fmt = format or "generic"

    fragments: list[ProteinFragment] = []
    seen: set[tuple[str, str, tuple[tuple[int, int], ...]]] = set()
    for row in rows:
        frag = _row_to_fusion_fragment(
            row,
            fmt=fmt,
            min_supporting_reads=min_supporting_reads,
            padding_around_junction=padding_around_junction,
            include_frameshifts=include_frameshifts,
            include_out_of_frame=include_out_of_frame,
            min_confidence=min_confidence,
        )
        if frag is None:
            continue
        key = (
            frag.gene or "",
            frag.sequence,
            tuple(tuple(iv) for iv in (frag.target_intervals or ())),
        )
        if key in seen:
            continue
        seen.add(key)
        fragments.append(frag)

    if gene_expression is not None and fragments:
        from .rna.proxy_expression import attach_expression_to_fragments

        if isinstance(gene_expression, dict):
            updated: list[ProteinFragment] = []
            for frag in fragments:
                val = None
                for candidate_id in (
                    frag.annotations.get("fusion_gene_id1"),
                    frag.annotations.get("fusion_gene_id2"),
                    frag.annotations.get("fusion_gene1"),
                    frag.annotations.get("fusion_gene2"),
                ):
                    if candidate_id and candidate_id in gene_expression:
                        val = gene_expression[candidate_id]
                        break
                if val is not None:
                    d = frag.to_dict()
                    d["gene_expression"] = val
                    updated.append(ProteinFragment.from_dict(d))
                else:
                    updated.append(frag)
            fragments = updated
        else:
            fragments = attach_expression_to_fragments(fragments, gene_expression)

    if sample_name is not None:
        fragments = fragments_for_sample(fragments, sample_name)
    return fragments
