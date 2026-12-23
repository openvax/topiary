"""Read RNA fusion calls and Isovar fusion products into ProteinFragment records."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import csv
from dataclasses import replace
import gzip
import logging
from numbers import Integral
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from .amino_acids import ENCODED_AMINO_ACIDS
from .evidence import FUSION_CALLER, RNA_ALIGNMENT
from .protein_fragment import (
    APPROXIMATED, MEASURED, ProteinFragment, fragments_for_sample, junction_interval, make_fragment_id,
    require_sample_name, unique_fragments,
)

logger = logging.getLogger(__name__)
FUSION_FORMATS = ("arriba", "star_fusion", "generic", "isovar")
_ARRIBA_CONFIDENCE_RANK = {"low": 1, "medium": 2, "high": 3}
_NULL_TOKENS = frozenset({"", ".", "na", "nan", "none", "null", "-"})
_SEQUENCE_COLUMNS = (
    "peptide_sequence", "protein_sequence", "fusion_protein", "fusion_transl", "fusion_peptide", "sequence",
)


def _clean_text(value: Any) -> str | None:
    if value is None or value is pd.NA or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    return None if text.lower() in _NULL_TOKENS else text


def _open_text(path: Path):
    from .io import _is_gzip_file

    if path.suffix.lower() == ".gz" or _is_gzip_file(path):
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def _table_format(columns, fmt):
    keys = {str(c).strip().lstrip("#").lower() for c in columns}
    if fmt is None:
        if "fusionname" in keys and keys.intersection(
            ("fusion_transl", "leftgene", "rightgene", "junctionreadcount", "spanningfragcount")
        ):
            fmt = "star_fusion"
        elif {"gene1", "gene2", "peptide_sequence"} <= keys and keys.intersection(
            ("split_reads1", "split_reads2", "discordant_mates", "strand1(gene/fusion)", "fusion_transcript")
        ):
            fmt = "arriba"
        else:
            fmt = "generic"
    if fmt == "star_fusion" and "fusion_transl" not in keys:
        raise ValueError("STAR-Fusion requires FUSION_TRANSL. Supply the translated coding-effect "
                         "table produced with --examine_coding_effect.")
    if fmt == "arriba" and "peptide_sequence" not in keys:
        raise ValueError("Arriba requires peptide_sequence")
    if fmt == "generic" and keys.isdisjoint(_SEQUENCE_COLUMNS):
        raise ValueError(f"Unrecognized fusion headers {sorted(keys)}. Expected a protein sequence column.")
    return fmt


def _fusion_input(source, fmt, *, headers_only=False):
    if fmt == "isovar":
        return "isovar", ()
    if isinstance(source, (str, Path)):
        path = Path(source)
        with _open_text(path) as handle:
            first = handle.readline()
            if fmt is None and (path.name.lower().endswith((".json", ".json.gz"))
                                or first.lstrip().startswith(("{", "["))):
                return "isovar", ()
            delimiter = "\t" if "\t" in first else ","
            headers = next(csv.reader([first], delimiter=delimiter))
            fmt = _table_format(headers, fmt)
            return fmt, () if headers_only else list(csv.DictReader(handle, fieldnames=headers, delimiter=delimiter))
    if isinstance(source, pd.DataFrame):
        return _table_format(source.columns, fmt), () if headers_only else source.to_dict("records")
    if isinstance(source, Mapping):
        if fmt is None:
            from isovar.rna_candidates import is_candidate_set_dict

            if is_candidate_set_dict(source) or str(source.get("schema", "")).startswith("isovar."):
                return "isovar", ()
        return _table_format(source, fmt), (source,)
    if type(source).__module__.startswith("isovar"):
        if fmt is not None:
            raise ValueError(f"Cannot read an Isovar object as a {fmt} table")
        return "isovar", ()
    rows = list(source)
    if not rows:
        if headers_only and fmt is None:
            raise ValueError("Cannot detect a fusion format without columns")
        return fmt or "generic", ()
    if not all(isinstance(row, Mapping) for row in rows):
        raise TypeError("Expected an iterable of fusion row mappings")
    return _table_format({key for row in rows for key in row}, fmt), rows


def detect_fusion_format(source) -> str:
    """Identify a fusion source and validate required table columns.

    Parameters
    ----------
    source : path, DataFrame, mapping, iterable of mappings or Isovar candidate set
        Table keys, including an optional leading hash, have the same meaning
        in every representation. Inspecting an iterator consumes it.

    Returns
    -------
    str
        One of the names in ``FUSION_FORMATS``.

    Raises
    ------
    ValueError
        Missing headers or translation column. A valid header alone suffices.
    """
    return _fusion_input(source, None, headers_only=True)[0]


def parse_junction_protein(
    raw_sequence: str,
    *,
    junction_index: Optional[int] = None,
    split_codon: bool = False,
    is_frameshift: bool = False,
) -> Optional[tuple[str, list[tuple[int, int]], int]]:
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

    Raises
    ------
    ValueError
        Invalid residues, missing or conflicting locations, or out-of-range cuts.
    """
    text = _clean_text(raw_sequence)
    if not text:
        return None
    if junction_index is not None and (
        isinstance(junction_index, bool) or not isinstance(junction_index, Integral) or junction_index < 0
    ):
        raise ValueError(f"Invalid junction index {junction_index!r}")
    if text.count("|") > 1:
        raise ValueError("Expected at most one '|' junction marker")
    translated, stop, _ = text.partition("*")
    if stop and "|" in text and "|" not in translated:
        return None
    if not translated:
        return None

    # An Arriba '?' denotes one untranslatable codon. Removing it would
    # change the coordinates of every downstream residue.
    translated = translated.replace("?", "X")
    for offset, residue in enumerate(translated):
        if residue != "|" and (not residue.isascii() or residue.upper() not in ENCODED_AMINO_ACIDS):
            raise ValueError(f"Unsupported residue {residue!r} at offset {offset}")

    left, marker, right = translated.partition("|")
    sequence = (left + right).upper()
    if not sequence:
        return None
    if marker:
        position = len(left)
        if not translated.islower():
            if right[:1].islower():
                split_codon = True
            elif left[-1:].islower():
                split_codon = True
                position -= 1
        if junction_index is not None and position != junction_index:
            raise ValueError(f"Junction marker at {position} conflicts with index {junction_index}")
        junction_index = position
    if junction_index is None:
        raise ValueError("Fusion translation requires a junction marker or position")
    if stop and len(sequence) <= junction_index <= len(text.replace("|", "")) - 1:
        return None
    interval = junction_interval(
        junction_index, len(sequence), split_codon=split_codon, novel_downstream=is_frameshift,
    )
    return sequence, [interval], junction_index


def _parse_star_fusion_cds_left_range(raw) -> tuple[int | None, bool]:
    text = _clean_text(raw)
    if text is None:
        return None, False
    start, _, end = text.partition("-")
    if not start.isdecimal() or not end.isdecimal() or not 1 <= int(start) <= int(end):
        raise ValueError(f"Invalid CDS_LEFT_RANGE {text!r}")
    codons, remainder = divmod(int(end) - int(start) + 1, 3)
    return codons, bool(remainder)


def _strip_gene_id_suffix(raw: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Split STAR-Fusion ``GENE^ENSG000001.2`` into ``(gene_name, gene_id)``."""
    text = _clean_text(raw)
    if text is None:
        return None, None
    if "^" in text:
        name, gid = text.split("^", 1)
        return _clean_text(name), _clean_text(gid)
    return text, None


def _row_to_fusion_fragment(row: Mapping, fmt: str) -> ProteinFragment | None:
    lower = {str(k).strip().lstrip("#").lower(): v for k, v in row.items()}

    def field(*keys):
        for key in keys:
            value = _clean_text(lower.get(key))
            if value is not None:
                return value
        return None

    def integer(*keys):
        for key in keys:
            text = field(key)
            if text is None:
                continue
            # A column with missing values may carry integer counts as floats.
            whole, _, fraction = text.partition(".")
            if not whole.isdecimal() or fraction.strip("0"):
                raise ValueError(f"{key} must be a nonnegative integer, got {text!r}")
            return int(whole)
        return None

    caller_name = fmt
    junction_idx = None
    split_codon = False
    confidence = None
    total = None
    if fmt == "star_fusion":
        raw_seq = field("fusion_transl")
        if not raw_seq:
            return None
        # Some coding-effect tables explicitly mark the cut with a caret.
        raw_seq = raw_seq.replace("^", "|")
        fusion_name_raw = field("fusionname")
        gene1, gene_id1 = _strip_gene_id_suffix(field("leftgene"))
        gene2, gene_id2 = _strip_gene_id_suffix(field("rightgene"))
        tx1, tx2 = field("cds_left_id"), field("cds_right_id")
        bp1, bp2 = field("leftbreakpoint"), field("rightbreakpoint")
        reading_frame = field("prot_fusion_type")
        junction_idx, split_codon = _parse_star_fusion_cds_left_range(field("cds_left_range"))
        junction_reads = integer("junctionreadcount")
        additional = integer("spanningfragcount")
    else:
        raw_seq = field("peptide_sequence") if fmt == "arriba" else field(*_SEQUENCE_COLUMNS)
        if not raw_seq:
            return None
        fusion_name_raw = field("fusion_name", "fusionname", "fusion")
        gene1, gene2 = field("gene1", "5p_gene", "left_gene"), field("gene2", "3p_gene", "right_gene")
        gene_id1, gene_id2 = field("gene_id1", "5p_gene_id"), field("gene_id2", "3p_gene_id")
        tx1 = field("transcript_id1", "5p_transcript_id", "transcript1")
        tx2 = field("transcript_id2", "3p_transcript_id", "transcript2")
        bp1, bp2 = field("breakpoint1", "5p_breakpoint"), field("breakpoint2", "3p_breakpoint")
        reading_frame = field("reading_frame", "effect_type", "prot_fusion_type")
        confidence = field("confidence")
        if fmt == "arriba":
            split_reads = [integer("split_reads1"), integer("split_reads2")]
            junction_reads = None if split_reads == [None, None] else sum(n for n in split_reads if n is not None)
            additional = integer("discordant_mates")
        else:
            caller_name = field("caller", "fusion_caller") or "generic"
            junction_idx = integer("junction_position", "junction_aa", "breakpoint_aa")
            flag = (field("split_codon") or "false").lower()
            if flag not in ("true", "1", "yes", "false", "0", "no"):
                raise ValueError(f"Invalid split_codon value {flag!r}")
            split_codon = flag in ("true", "1", "yes")
            junction_reads = integer(
                "junction_reads", "split_reads", "supporting_reads", "n_rna_alt_reads", "rna_alt_reads",
            )
            total = integer("spanning_fragments", "junction_fragments", "n_rna_alt_fragments")
            additional = None

    if fusion_name_raw and "--" in fusion_name_raw:
        p1, p2 = fusion_name_raw.split("--", 1)
        gene1 = gene1 or _clean_text(p1)
        gene2 = gene2 or _clean_text(p2)
    if additional is not None:
        total = (junction_reads or 0) + additional

    frame = (reading_frame or "").lower().replace("-", "").replace("_", "").replace(" ", "")
    is_frameshift = frame in ("outofframe", "frameshift", "frameshiftfusion")
    parsed = parse_junction_protein(
        raw_seq, junction_index=junction_idx, split_codon=split_codon, is_frameshift=is_frameshift,
    )
    if parsed is None:
        return None
    sequence, target_intervals, junction_pos = parsed
    fusion_name = f"{gene1}--{gene2}" if gene1 and gene2 else (gene1 or gene2 or "fusion")
    variant_label = f"{bp1}::{bp2}" if bp1 and bp2 else (bp1 or bp2)
    effect_type = "FrameshiftFusion" if is_frameshift else "Fusion"
    if frame in ("inframe", "inframefusion"):
        effect_type = "InFrameFusion"
    effect_label = f"{fusion_name} ({reading_frame})" if reading_frame else fusion_name

    counts: dict[str, Any] = {}
    provenance = {}
    for unit, value in (("reads", junction_reads), ("fragments", total)):
        if value is not None:
            # A caller counts support for the fusion. Its use as support
            # for a particular translation is an approximation.
            observed = f"n_rna_alt_{unit}"
            projected = f"{observed}_supporting_protein_sequence"
            counts[observed] = counts[projected] = value
            provenance[observed] = MEASURED
            provenance[projected] = APPROXIMATED

    annotations = {
        "sequence_source": FUSION_CALLER,
        "fusion_caller": caller_name,
        "fusion_name": fusion_name,
        "fusion_gene1": gene1,
        "fusion_gene2": gene2,
        "fusion_gene_id1": gene_id1,
        "fusion_gene_id2": gene_id2,
        "fusion_transcript_id1": tx1,
        "fusion_transcript_id2": tx2,
        "fusion_breakpoint1": bp1,
        "fusion_breakpoint2": bp2,
        "fusion_reading_frame": reading_frame,
        "fusion_confidence": confidence,
        "fusion_junction_position": junction_pos,
    }
    if counts:
        annotations["rna_evidence_method"] = RNA_ALIGNMENT
        annotations["rna_support_scope"] = "fusion_call"
    if fmt == "star_fusion":
        annotations["fusion_spanning_fragments"] = additional
    elif fmt == "arriba":
        annotations["fusion_discordant_mates"] = additional

    return ProteinFragment(
        fragment_id=make_fragment_id(
            f"fusion:{fusion_name}", sequence,
            qualifiers=(caller_name, gene1, gene2, gene_id1, gene_id2, tx1, tx2, bp1, bp2, str(target_intervals)),
        ),
        source_type="fusion",
        sample_name=field("sample_name", "sample_id"),
        sequence=sequence,
        target_intervals=target_intervals,
        variant=variant_label,
        effect=effect_label,
        effect_type=effect_type,
        gene=fusion_name,
        gene_id=gene_id1 or gene_id2,
        transcript_id=tx1 or tx2,
        field_provenance=provenance,
        annotations={k: v for k, v in annotations.items() if v is not None},
        **counts,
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
        Minimum support, using fragments when measured and otherwise reads.
        A measured zero takes precedence over a positive read count.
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
        raise ValueError(f"Unsupported fusion format {format!r}. Choose one of {FUSION_FORMATS}.")
    for name, value in (("min_supporting_reads", min_supporting_reads),
                        ("padding_around_junction", padding_around_junction)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, Integral) or value < 0):
            raise ValueError(f"{name} must be a nonnegative integer")
    min_rank = None
    if min_confidence is not None:
        min_rank = _ARRIBA_CONFIDENCE_RANK.get(min_confidence.strip().lower())
        if min_rank is None:
            raise ValueError(f"min_confidence must be one of {sorted(_ARRIBA_CONFIDENCE_RANK)}")

    fmt, rows = _fusion_input(source, format)
    exclude_frameshifts = not (include_frameshifts and include_out_of_frame)
    if fmt == "isovar":
        from .io_isovar import fragments_from_isovar

        if min_rank is not None or exclude_frameshifts:
            raise ValueError("Isovar fusion candidates lack caller confidence and reading frame classifications. "
                             "Cannot apply min_confidence or exclude frameshifts.")
        fragments = fragments_from_isovar(
            source, kinds=("fusion",), sample_name=sample_name, gene_expression=gene_expression,
        )
    else:
        fragments = []
        untranslated = 0
        for index, row in enumerate(rows, 1):
            try:
                fragment = _row_to_fusion_fragment(row, fmt)
            except ValueError as exc:
                raise ValueError(f"{fmt} row {index}: {exc}") from exc
            if fragment is None:
                untranslated += 1
            else:
                fragments.append(fragment)
        if untranslated:
            logger.warning("Skipped %d untranslated %s fusion rows", untranslated, fmt)
        if sample_name is not None:
            fragments = fragments_for_sample(fragments, sample_name)

    retained = []
    for fragment in unique_fragments(fragments):
        annotations = fragment.annotations
        if min_rank is not None:
            confidence = annotations.get("fusion_confidence", "").lower()
            if confidence not in _ARRIBA_CONFIDENCE_RANK:
                raise ValueError(f"min_confidence requires a known confidence tier for {fragment.fragment_id}")
            if _ARRIBA_CONFIDENCE_RANK[confidence] < min_rank:
                continue
        if exclude_frameshifts:
            if fragment.effect_type == "Fusion":
                raise ValueError(f"Excluding frameshifts requires a reading frame for {fragment.fragment_id}")
            if fragment.effect_type == "FrameshiftFusion":
                continue
        support = fragment.n_rna_supporting_protein_sequence if fmt == "isovar" else fragment.n_rna_alt
        if min_supporting_reads is not None and (support is None or support < min_supporting_reads):
            continue
        if padding_around_junction is not None:
            fragment = fragment.window_around_targets(padding_around_junction)
            if fragment is None:
                continue
        retained.append(fragment)

    if fmt == "isovar" or gene_expression is None or not retained:
        return retained
    if not isinstance(gene_expression, dict):
        from .rna.proxy_expression import attach_expression_to_fragments

        return attach_expression_to_fragments(retained, gene_expression)
    for index, fragment in enumerate(retained):
        for key in ("fusion_gene_id1", "fusion_gene_id2", "fusion_gene1", "fusion_gene2"):
            partner = fragment.annotations.get(key)
            if partner and partner in gene_expression:
                retained[index] = replace(fragment, gene_expression=gene_expression[partner])
                break
    return retained
