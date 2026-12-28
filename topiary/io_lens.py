"""LENS (Landscape of Effective Neoantigens Software) report loader.

Reads LENS TSV reports (v1.4, v1.5.1, v1.9) into Topiary's wide-form
schema with a :class:`TopiaryResult` return.  Binding columns are
remapped to Topiary's ``{model}_{kind}_{field}`` convention, or
``{model}_{version}_{kind}_{field}`` where one tool appears at two
versions for the same metric; per-model versions go into the metadata
comment block. Known LENS metrics use an exact map; new columns fall back to
the shared external prediction vocabulary used by the pVACseq reader.
LENS-specific columns
(``erv_*``, ``priority_score_*``, ``b2m_*``, etc.) pass through as
annotation columns for use via ``Column("...")`` in the DSL.

Schema losses worth knowing about:

- ``peptide_offset`` is set to 0 for every row — LENS doesn't record
  the peptide's position within its source protein.
- ``contains_mutant_residues`` / ``mutation_start_in_peptide`` /
  ``mutation_end_in_peptide`` are left NaN. LENS's ``mut_aa_pos``
  semantics are ambiguous across antigen_source types.
- ``n_flank`` / ``c_flank`` are derived from ``pep_context`` only for
  SNV / SPLICE / FUSION rows where the peptide appears exactly once in
  the context. ERV / INDEL / CTA contexts may be the full source ORF,
  so flank derivation is skipped.
- LENS-computed agretopicity / priority scores pass through as columns
  but have no sibling in fresh Topiary predictions — re-predicting
  produces rows with NaN for these fields.
- ``b2m_*`` / ``tap*_*`` / ``hla_allele_*`` are per-sample constants
  that LENS repeats on every row; we carry them the same way. A
  future change may promote these to :class:`Metadata` ``extra``.
"""

from __future__ import annotations

import logging
import re
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from .alleles import canonical_allele_names_or_raw
from .io import Metadata
from .evidence import (
    LENS_PEP_CONTEXT,
    RNA_DEPTH_X_SOURCE_VAF,
    attach_rna_evidence,
    source_column,
    attach_sequence_source,
)
from .result import TopiaryResult
from .prediction_columns import parse_prediction_metric
from .ranking import kind_short_name
from .wide import LONG_TO_WIDE_FIELD, WIDE_FIELDS, known_kind_short_names

logger = logging.getLogger(__name__)


# =============================================================================
# Column maps and version markers
# =============================================================================

# LENS binding column → (model, version, kind, wide-field)
#
# The version is extracted here so we can populate ``Metadata.models``.
# The emitted wide-form name is ``{model}_{kind}_{field}`` — no version —
# except where one tool appears with several versions for the same
# metric, when the version is included to keep both, matching what
# ``to_wide`` does in the same situation.
#: LENS names a binding column ``<tool>_<version>.<metric>``. The
#: version is opaque: ``aff_nm`` is an IC50 whether NetMHCpan 4.1, 4.1b
#: or 4.2 produced it. Keying the table on the version too meant a
#: spelling topiary had not seen dropped that predictor's whole axis
#: from the frame, with nothing raised — so the table is keyed on what
#: determines meaning, and the version is recorded rather than matched.
_BINDING_METRICS = {
    ("netmhcpan", "aff_nm"):              ("affinity",           "value"),
    ("netmhcpan", "score_ba"):            ("affinity",           "score"),
    ("netmhcpan", "perc_rank_ba"):        ("affinity",           "rank"),
    ("netmhcpan", "score_el"):            ("presentation",       "score"),
    ("netmhcpan", "perc_rank_el"):        ("presentation",       "rank"),
    ("mhcflurry", "aff"):                 ("affinity",           "value"),
    ("mhcflurry", "aff_perc"):            ("affinity",           "rank"),
    ("mhcflurry", "proc_score"):          ("antigen_processing", "score"),
    ("mhcflurry", "pres_score"):          ("presentation",       "score"),
    ("mhcflurry", "pres_perc"):           ("presentation",       "rank"),
    ("netmhcstabpan", "stab_pred_score"): ("stability",          "score"),
    ("netmhcstabpan", "halflife_hours"):  ("stability",          "value"),
    ("netmhcstabpan", "perc_rank_stab"):  ("stability",          "rank"),
}

#: ``<tool>_<version>.<metric>`` — the shape of a LENS binding column. The
#: final underscore before a digit-led version is the delimiter, so tool names
#: such as ``foo_2`` remain intact in ``foo_2_1.0.<metric>``.
#: A column matching this that the table doesn't cover is a predictor
#: topiary hasn't met, which is worth saying out loud rather than
#: leaving as an absence.
_BINDING_COLUMN = re.compile(
    r"^([A-Za-z][A-Za-z0-9_.-]*)_(\d[A-Za-z0-9.-]*)\.(.+)$"
)

#: The tool half of ``_BINDING_COLUMN``, for checking that an override
#: key could ever match a column at all.
_BINDING_TOOL = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")

#: Sentinel in the ``field`` slot for a column the caller declared is
#: not a prediction, to tell "topiary doesn't know this column" from
#: "the caller says there is nothing to know".
_ACKNOWLEDGED = object()


def _parse_binding_column(
    column,
    binding_metrics: Mapping[tuple[str, str], tuple[str, str] | None]
    | None = None,
):
    """``(tool, version, kind, field)`` for a LENS binding column.

    Returns ``None`` when the column isn't predictor-shaped at all, and
    ``(tool, version, None, None)`` when it is but names a tool or
    metric the table doesn't cover — the caller reports those rather
    than dropping them silently.

    *binding_metrics* is a caller override, already normalized and
    merged over the built-in table by :func:`_resolve_binding_metrics`.
    A key mapped to ``None`` there is one the caller has declared is not
    a prediction: it reads as unmapped, but is not reported as a gap.
    """
    if not isinstance(column, str):
        return None
    match = _BINDING_COLUMN.match(column)
    if match is None:
        return None
    tool, version, metric = match.groups()
    table = _BINDING_METRICS if binding_metrics is None else binding_metrics
    key = (tool.lower(), metric.lower())
    if key not in table:
        inferred = parse_prediction_metric(tool, metric)
        if inferred is None:
            return tool.lower(), version, None, None
        long_field = inferred.field
        if inferred.sequence == "wt":
            long_field = f"wt_{long_field}"
        return (
            inferred.prediction_method_name,
            version,
            kind_short_name(inferred.kind),
            LONG_TO_WIDE_FIELD[long_field],
        )
    spec = table[key]
    if spec is None:
        # Acknowledged by the caller as a non-prediction column. It
        # still passes through to the frame as an annotation column;
        # what changes is only that it is no longer reported as a gap.
        return tool.lower(), version, None, _ACKNOWLEDGED
    kind, field = spec
    return tool.lower(), version, kind, field


def _resolve_binding_metrics(
    binding_metrics: Mapping[tuple[str, str], tuple[str, str] | None]
    | None,
):
    """Merge a caller's binding-metric overrides over the built-in table.

    Keys are ``(tool, metric)`` — the same key the built-in table uses,
    and the same pair the unmapped-column warning names, so what topiary
    tells you is what you pass back. Deliberately *not* the raw column
    name: that would carry the version, and a mapping that stops working
    when a file spells the version differently is the brittleness #206
    removed.

    Values are ``(kind, field)``, or ``None`` to declare the column a
    non-prediction — which silences the unmapped warning for it and
    leaves the column itself untouched.
    """
    if binding_metrics is None:
        return None
    if not isinstance(binding_metrics, Mapping):
        raise TypeError(
            f"binding_metrics must be a mapping of (tool, metric) -> "
            f"(kind, field), got {type(binding_metrics).__name__}"
        )
    known_kinds = known_kind_short_names()
    resolved: dict[tuple[str, str], tuple[str, str] | None] = dict(_BINDING_METRICS)
    seen: dict[tuple[str, str], tuple[str, str]] = {}
    for key, spec in binding_metrics.items():
        if (
            not isinstance(key, tuple)
            or len(key) != 2
            or not all(isinstance(part, str) for part in key)
        ):
            raise ValueError(
                f"binding_metrics keys must be (tool, metric) string "
                f"pairs, got {key!r}"
            )
        tool, metric = (part.strip().lower() for part in key)
        # A key no column could ever produce is a silent no-op, which is
        # the very thing validating up front is for.
        if not _BINDING_TOOL.match(tool):
            raise ValueError(
                f"binding_metrics key {key!r} names a tool no LENS "
                f"column can match: a tool starts with a letter and "
                f"uses letters, digits, periods, hyphens, or underscores, "
                f"since the column name is "
                f"'<tool>_<version>.<metric>'."
            )
        if not metric:
            raise ValueError(
                f"binding_metrics key {key!r} has an empty metric."
            )
        # Keys are normalized, so two spellings of one key would
        # otherwise collapse last-one-wins and discard an entry the
        # caller wrote.
        if (tool, metric) in seen:
            raise ValueError(
                f"binding_metrics has two keys that mean the same "
                f"(tool, metric): {seen[(tool, metric)]!r} and {key!r}."
            )
        seen[(tool, metric)] = key
        if spec is None:
            resolved[(tool, metric)] = None
            continue
        if not isinstance(spec, tuple) or len(spec) != 2:
            raise ValueError(
                f"binding_metrics[{key!r}] must be a (kind, field) pair, "
                f"or None to declare it a non-prediction column; "
                f"got {spec!r}"
            )
        kind, field = spec
        # Validate up front. An unknown kind or field would emit a
        # wide-form column name that ``_parse_wide_column`` cannot read
        # back, so the data would reach the frame and then vanish on
        # ``to_long()`` — the failure mode this whole area keeps
        # producing, and not one to hand a caller a new way to cause.
        if isinstance(kind, str):
            kind = kind.strip().lower()
        if not isinstance(kind, str) or kind not in known_kinds:
            raise ValueError(
                f"binding_metrics[{key!r}] names an unknown kind "
                f"{kind!r}. Use a short kind name, one of "
                f"{sorted(known_kinds)}."
            )
        if not isinstance(field, str) or field.strip().lower() not in (
            WIDE_FIELDS
        ):
            raise ValueError(
                f"binding_metrics[{key!r}] names an unknown field "
                f"{field!r}. Use one of {sorted(WIDE_FIELDS)}."
            )
        resolved[(tool, metric)] = (kind, field.strip().lower())
    return resolved



# LENS metadata column → Topiary column (pass-through rename).
_ANNOTATION_RENAME = {
    "gene_name": "gene",
    "variant_coords": "variant",
    "variant_effect": "effect",  # v1.5.1+; NaN for earlier
    # tpm has special handling (fusion composite strings) — don't blind-rename.
}

# Columns used by version detection.
#: Columns used by version detection.  The v1.4 marker is expressed as
#: a (tool, metric) pair for the same reason the binding table is: a
#: NetMHCstabPan release topiary hasn't seen should not make a v1.4 file
#: undetectable.
_VERSION_MARKERS = [
    ("v1.9",   {"lohhla_allele_loss_pval"}),
    ("v1.5.1", {"snaf_exp"}),
]
_VERSION_MARKER_METRICS = [
    ("v1.4", ("netmhcstabpan", "stab_pred_score")),
]


# =============================================================================
# Public entry points
# =============================================================================


def detect_lens_version(columns) -> str | None:
    """Return ``'v1.4'`` / ``'v1.5.1'`` / ``'v1.9'``, or ``None``."""
    cols = set(columns)
    for version, markers in _VERSION_MARKERS:
        if markers <= cols:
            return version
    present = set()
    for column in cols:
        parsed = _parse_binding_column(column)
        if parsed is not None:
            tool, _, _, _ = parsed
            match = _BINDING_COLUMN.match(column)
            if match is not None:
                present.add((tool, match.group(3).lower()))
    for version, marker in _VERSION_MARKER_METRICS:
        if marker in present:
            return version
    return None


def read_lens(
    path,
    tag: str | None = None,
    *,
    form: str = "wide",
    binding_metrics: Mapping[
        tuple[str, str], tuple[str, str] | None
    ] | None = None,
) -> TopiaryResult:
    """Read a LENS TSV report into a :class:`TopiaryResult`.

    Parameters
    ----------
    path : str or Path
        LENS TSV report.
    tag : str, optional
        Source label for :class:`Metadata.sources`. Defaults to the
        filename.
    binding_metrics : mapping, optional
        Overrides for the built-in binding-column map, merged over it
        rather than replacing it — patch one column without restating
        the rest. New unambiguous metrics are inferred first using
        :func:`topiary.parse_prediction_metric`: ``EL`` is presentation,
        ``BA`` / ``Aff`` / ``Affinity`` are affinity, and explicit quantity
        words take precedence. Keys are ``(tool, metric)``, the same pair the
        unmapped-column warning names, so what topiary tells you is what
        you pass back::

            read_lens(path, binding_metrics={
                ("netmhcpan", "el_score"): ("presentation", "score"),
                ("sometool", "noisy_metric"): None,   # not a prediction
            })

        Values are ``(kind, field)`` with *kind* a short kind name
        (``"affinity"``, ``"presentation"``, ...) and *field* one of
        ``"value"`` / ``"score"`` / ``"rank"``.  Both parts are
        validated up front, since an unreadable wide-form name would
        put data in the frame that ``to_long()`` then silently drops.

        ``None`` says "this one is not a prediction" — it silences the
        unmapped-column warning without remapping anything.  The column
        is left alone, passing through as an annotation column reachable
        as ``Column("sometool_1.0.noisy_metric")``; overriding a mapping
        does not delete data.

        Keys are deliberately version-free: a mapping keyed on the raw
        column name would stop working the moment a file spelled the
        version differently.

    Returns
    -------
    TopiaryResult
        Wide-form DataFrame with binding columns remapped,
        :class:`Metadata` carrying the detected LENS version and the
        (method → version) map for every binding model found.
    """
    if form not in ("wide", "long"):
        raise ValueError(f"form must be 'wide' or 'long'; got {form!r}.")
    path = Path(path)
    # Before the read, not after: the overrides depend on nothing in the
    # file, and a malformed one should not cost a full parse of a large
    # TSV first.
    resolved_metrics = _resolve_binding_metrics(binding_metrics)

    from .io import _is_gzip_file

    compression = "gzip" if _is_gzip_file(path) else "infer"
    df = pd.read_csv(path, sep="\t", na_values=["NA"], compression=compression)

    version = detect_lens_version(df.columns)
    if version is None:
        logger.warning(
            "Could not detect LENS version from columns of %s; "
            "proceeding with best-effort mapping", path.name,
        )

    df, models, model_key_parts = _remap_binding_columns(
        df, resolved_metrics,
    )
    df = _normalize_alleles(df)
    df = _rename_annotations(df)
    df = _handle_tpm(df)
    df = _derive_peptide_columns(df)
    df = _derive_effect_type(df)
    if "antigen_source" in df.columns:
        df["source_type"] = df["antigen_source"].map({
            "SNV": "variant:snv", "INDEL": "variant:indel",
            "FUSION": "sv:fusion", "SPLICE": "splice",
            "ERV": "erv", "CTA": "cta", "CTA/SELF": "self", "SELF": "self",
            "VIRAL": "viral",
        })
        df.loc[df["antigen_source"].eq("INDEL") & df["effect_type"].eq("FrameShift"),
               "source_type"] = "variant:frameshift"
    # RNA read-level evidence. LENS counts reads covering the genomic
    # origin (a direct count) and reads covering it *with the peptide's
    # CDS* — also a count, but of reads overlapping the coding sequence
    # rather than supporting the variant allele, which is why that one
    # is named cds_overlap_reads rather than rna_reads.
    # LENS carries one unqualified `vaf` while naming its read columns
    # `rna_*` explicitly, so the fraction's assay is unstated. It is
    # still the best available split of the RNA depth, but it is not a
    # DNA VAF, so it is not used to scale expression — doing so would
    # assert an assay nobody stated. LENS rows carried no expression
    # estimate anyway.
    df = attach_rna_evidence(
        df,
        overlapping=df.get("rna_reads_covering_genomic_origin"),
        vaf=df.get("vaf"),
        vaf_method=RNA_DEPTH_X_SOURCE_VAF,
    )
    # LENS's own numbers keep LENS's name. `vaf` especially: an
    # unqualified fraction landing in a frame beside pVACseq's
    # `pvacseq_tumor_rna_vaf` would be the one column a caller could not
    # attribute. No DNA columns are written — LENS never says its
    # fraction is from DNA, and asserting it would be a guess.
    df = df.rename(columns={
        name: source_column("lens", name)
        for name in (
            "vaf",
            "rna_reads_covering_genomic_origin",
            "rna_reads_covering_genomic_origin_with_peptide_cds",
            "proportion_rna_reads_covering_genomic_origin_with_peptide_cds",
        )
        if name in df.columns
    })
    df = attach_sequence_source(df, LENS_PEP_CONTEXT)
    df = _add_source_sequence_name(df)
    df["peptide_offset"] = 0

    source_label = tag or f"lens-{version}" if version else (tag or path.name)
    df["source"] = source_label

    meta = Metadata(
        form="wide",
        models=models,
        sources=[source_label],
    )
    if version is not None:
        meta.extra["lens_version"] = version
    # ``models`` is keyed by method, so it cannot express a file that
    # carries two versions of one tool. Record what each emitted model
    # key was actually built from, which is what ``from_wide`` reads to
    # split a key back into method and version.
    meta.extra["topiary_model_keys"] = model_key_parts
    df.attrs["topiary_model_keys"] = model_key_parts
    if binding_metrics:
        # Provenance, alongside lens_version and topiary_model_keys: a
        # frame whose binding columns came from a corrected map should
        # not be indistinguishable from one built with the defaults.
        meta.extra["lens_binding_metrics"] = {
            f"{tool}.{metric}": list(spec) if spec else None
            for (tool, metric), spec in sorted(
                _resolve_binding_metrics(binding_metrics).items()
            )
            if _BINDING_METRICS.get((tool, metric)) != spec
        }

    result = TopiaryResult(df, meta)
    return result.to_long() if form == "long" else result


def _lens_scalar(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple, dict, set)):
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, str):
        text = value.strip()
        return text if text else None
    return value


def _lens_int(value) -> int | None:
    scalar = _lens_scalar(value)
    if scalar is None or isinstance(scalar, bool):
        return None
    try:
        return int(round(float(scalar)))
    except (TypeError, ValueError):
        return None


def _lens_float(value) -> float | None:
    scalar = _lens_scalar(value)
    if scalar is None or isinstance(scalar, bool):
        return None
    try:
        parsed = float(scalar)
    except (TypeError, ValueError):
        return None
    return parsed if pd.notna(parsed) else None


def fragments_from_lens(
    source,
    *,
    tag: str | None = None,
    sample_name: str | None = None,
    binding_metrics: Mapping[
        tuple[str, str], tuple[str, str] | None
    ] | None = None,
    sequence_mode: str = "peptide",
):
    """Extract :class:`~topiary.ProteinFragment` records from a LENS TSV or result.

    Deduplicates candidate peptide/context occurrences across HLA alleles so
    LENS targets cohabit directly with native Isovar/Varcode ``ProteinFragment``
    pipelines (re-scoring, ``SelfProteome`` nearest-self annotation, hybrid
    expression attachment, or Vaxrank handoff).

    Parameters
    ----------
    source : str, Path, or TopiaryResult
        Path to a LENS TSV report or a :class:`TopiaryResult` from :func:`read_lens`.
    tag : str, optional
        Source label passed to :func:`read_lens` when *source* is a path.
    sample_name : str, optional
        Optional sample label applied to each returned fragment.
    binding_metrics : mapping, optional
        Binding-column override mapping forwarded to :func:`read_lens`.
    sequence_mode : {"peptide", "context"}, optional
        ``"peptide"`` (default) stores the exact reported epitope as
        ``ProteinFragment.sequence`` while preserving ``pep_context``,
        ``n_flank``, and ``c_flank`` in ``annotations`` so rescoring does not
        invent extra sliding windows. ``"context"`` uses ``pep_context`` when
        present and records the peptide's unique span in ``target_intervals``.

    Returns
    -------
    list of ProteinFragment
        One fragment per distinct reported LENS candidate occurrence.
    """
    from .protein_fragment import (
        APPROXIMATED,
        MEASURED,
        ProteinFragment,
        fragments_for_sample,
        make_fragment_id,
    )
    from .serialization import normalize_python_types

    if sequence_mode not in ("peptide", "context"):
        raise ValueError(
            f"sequence_mode must be 'peptide' or 'context'; got {sequence_mode!r}."
        )

    result = (
        source
        if isinstance(source, TopiaryResult)
        else read_lens(source, tag=tag, binding_metrics=binding_metrics)
    )
    df = result.wide_df if result.form == "wide" else result.df
    if df.empty or "peptide" not in df.columns:
        return []

    from .wide import WIDE_FIELDS

    wide_metric_suffixes = tuple(f"_{field}" for field in WIDE_FIELDS)
    lens_version = result.extra.get("lens_version")
    skip_ann_cols = {
        "peptide",
        "allele",
        "peptide_length",
        "peptide_offset",
        "source_type",
        "variant",
        "effect",
        "effect_type",
        "gene",
        "gene_id",
        "transcript_id",
        "gene_expression",
        "n_rna_overlapping",
        "n_rna_alt",
        "n_rna_ref",
        "kind",
        "score",
        "value",
        "affinity",
        "percentile_rank",
        "prediction_method_name",
        "predictor_version",
        "wt_value",
        "wt_score",
        "wt_affinity",
        "wt_percentile_rank",
        "wt_prediction_method_name",
        "wt_predictor_version",
    }
    model_prefixes = tuple(f"{m}_" for m in (result.models or ()))

    def _is_prediction_col(col: str) -> bool:
        if col in skip_ann_cols:
            return True
        if model_prefixes and col.startswith(model_prefixes) and col.endswith(wide_metric_suffixes):
            return True
        return False

    grouped_rows: dict[tuple, list[dict]] = {}
    for row in df.to_dict("records"):
        peptide = _lens_scalar(row.get("peptide"))
        if not isinstance(peptide, str):
            continue
        pep_context = _lens_scalar(row.get("pep_context"))
        ctx_str = pep_context if isinstance(pep_context, str) else ""
        seq = ctx_str if (sequence_mode == "context" and ctx_str) else peptide
        key = (
            _lens_scalar(row.get("source_sequence_name")) or "",
            seq,
            peptide,
            ctx_str,
            _lens_scalar(row.get("variant")) or "",
            _lens_scalar(row.get("gene")) or "",
            _lens_scalar(row.get("transcript_id")) or "",
        )
        grouped_rows.setdefault(key, []).append(row)

    fragments: list[ProteinFragment] = []
    for key, rows in grouped_rows.items():
        first = rows[0]
        src_name, seq, peptide, ctx_str, variant, gene, transcript_id = key
        alleles = sorted({
            a
            for r in rows
            if isinstance((a := _lens_scalar(r.get("allele"))), str)
        })

        target_intervals = None
        peptide_offset = None
        if sequence_mode == "context" and seq != peptide:
            pos = seq.find(peptide)
            if pos >= 0 and seq.find(peptide, pos + 1) < 0:
                target_intervals = [(pos, pos + len(peptide))]
                peptide_offset = pos

        n_overlap = _lens_int(first.get("n_rna_overlapping"))
        n_alt = _lens_int(first.get("n_rna_alt"))
        n_ref = _lens_int(first.get("n_rna_ref"))
        provenance: dict[str, str] = {}
        if n_overlap is not None:
            provenance["n_rna_overlapping_reads"] = MEASURED
        if n_alt is not None:
            provenance["n_rna_alt_reads"] = APPROXIMATED
        if n_ref is not None:
            provenance["n_rna_ref_reads"] = APPROXIMATED

        gene_expr = _lens_float(first.get("gene_expression"))
        if gene_expr is not None:
            provenance["gene_expression"] = MEASURED

        annotations: dict[str, Any] = {
            "external_format": "lens",
            "sequence_source": LENS_PEP_CONTEXT,
        }
        if src_name:
            annotations["source_sequence_name"] = src_name
        if lens_version is not None:
            annotations["lens_version"] = str(lens_version)
        if alleles:
            annotations["reported_alleles"] = alleles
        if sequence_mode == "context":
            annotations["reported_peptide"] = peptide
            if peptide_offset is not None:
                annotations["peptide_offset"] = peptide_offset

        for col, raw_val in first.items():
            if _is_prediction_col(str(col)):
                continue
            val = _lens_scalar(raw_val)
            if val is not None:
                annotations[str(col)] = normalize_python_types(val)

        id_prefix = src_name or gene or "lens"
        hash_payload = "|".join((seq, peptide, ctx_str, variant, gene, transcript_id))
        fragments.append(
            ProteinFragment(
                fragment_id=make_fragment_id(f"lens:{id_prefix}", hash_payload),
                source_type=_lens_scalar(first.get("source_type")),
                sequence=seq,
                target_intervals=target_intervals,
                variant=variant or None,
                effect=_lens_scalar(first.get("effect")),
                effect_type=_lens_scalar(first.get("effect_type")),
                gene=gene or None,
                gene_id=_lens_scalar(first.get("gene_id")),
                transcript_id=transcript_id or None,
                gene_expression=gene_expr,
                n_rna_overlapping_reads=n_overlap,
                n_rna_alt_reads=n_alt,
                n_rna_ref_reads=n_ref,
                field_provenance=provenance,
                annotations=annotations,
            )
        )

    if sample_name is not None:
        fragments = fragments_for_sample(fragments, sample_name)
    return fragments


# =============================================================================
# Internals
# =============================================================================


def _remap_binding_columns(
    df: pd.DataFrame,
    binding_metrics: Mapping[tuple[str, str], tuple[str, str] | None]
    | None = None,
):
    """Rename LENS binding columns to Topiary wide form.

    Returns ``(df, models_dict, model_key_parts)``.  *models_dict* maps
    method name → version for every binding model present, keeping that
    shape even when a method has several versions (it then holds the
    first).  *model_key_parts* maps each emitted model key to its
    ``[method, version]``, which is what lets ``from_wide`` recover the
    two separately.
    """
    parsed_columns = []
    unmapped = []
    versions_by_model: dict[str, list[str]] = {}
    for column in df.columns:
        parsed = _parse_binding_column(column, binding_metrics)
        if parsed is None:
            continue
        model, version, kind, field = parsed
        if kind is None:
            # A column the caller has acknowledged is not a gap.
            if field is not _ACKNOWLEDGED:
                match = _BINDING_COLUMN.match(column)
                if match is not None:
                    unmapped.append((column, model, match.group(3).lower()))
            continue
        parsed_columns.append((column, model, version, kind, field))
        versions_by_model.setdefault(model, []).append(version)

    # A LENS table may legitimately carry two versions of one tool. The
    # emitted name has no room for a version, so both would land on the
    # same column and one set of values would be lost — silently, since
    # the collision only surfaces later as a pandas duplicate-column
    # warning that doesn't name the predictor. Qualify the name instead,
    # the way ``to_wide`` does for the same situation.
    #
    # The test is whether two versions claim the *same output column*,
    # not whether two version strings appear anywhere for the tool: a
    # file that spells one run's version inconsistently across metrics
    # (``netmhcpan_4.1b.aff_nm`` beside ``netmhcpan_4.1.score_ba``) has
    # no collision, and splitting it into two predictors would undo
    # exactly what keying on (tool, metric) was for.
    versions_by_output: dict[tuple[str, str, str], set[str]] = {}
    for column, model, version, kind, field in parsed_columns:
        versions_by_output.setdefault((model, kind, field), set()).add(version)
    collided_models = {
        model for (model, _, _), versions in versions_by_output.items()
        if len(versions) > 1
    }
    collided = {
        model: sorted(set(versions))
        for model, versions in versions_by_model.items()
        if model in collided_models
    }
    if collided:
        warnings.warn(
            "; ".join(
                f"{model} appears with versions {versions}"
                for model, versions in sorted(collided.items())
            )
            + ". Including the version in the column names so both are "
            "kept — the emitted names are "
            "'{tool}_{version}_{kind}_{field}' for these tools.",
            UserWarning, stacklevel=3,
        )

    rename: dict[str, str] = {}
    models: dict[str, str] = {}
    model_key_parts = {}
    for column, model, version, kind, field in parsed_columns:
        if model in collided:
            key = f"{model}_{version}"
            rename[column] = f"{key}_{kind}_{field}"
            model_key_parts[key] = [model, version]
        else:
            rename[column] = f"{model}_{kind}_{field}"
            model_key_parts[model] = [model, version]
        # ``models`` keeps its documented shape — method name → version —
        # so ``models["netmhcpan"]`` still answers for every file. When one
        # method has several versions it can only hold one of them; the
        # full mapping lives in ``model_key_parts``, which is what
        # ``from_wide`` reads to recover method and version separately.
        models.setdefault(model, version)

    # Two source columns landing on one output name would put a
    # duplicate column in the frame: pandas allows it, one set of values
    # becomes unreachable, and ``to_long()`` then raises "Expected a 1D
    # array". That is #208's shape, and an override is the one way left
    # to cause it -- the built-in table is injective per tool, but a
    # caller can map a metric onto a (kind, field) another metric of the
    # same tool already produces. Unlike a version collision there is no
    # "keep both" to fall back on, since both would be the same
    # predictor's same field, so this is refused rather than qualified.
    claimed: dict[str, list[str]] = {}
    for column, target in rename.items():
        claimed.setdefault(target, []).append(column)
    conflicts = {
        target: sorted(columns)
        for target, columns in claimed.items() if len(columns) > 1
    }
    if conflicts:
        detail = "; ".join(
            f"{columns} would all become {target!r}"
            for target, columns in sorted(conflicts.items())
        )
        raise ValueError(
            f"binding_metrics maps more than one column to the same "
            f"output: {detail}. Two columns cannot share one "
            f"(tool, kind, field) -- one set of values would be "
            f"unreachable and to_long() would fail. Map them to "
            f"different fields, or None to leave one unnormalized."
        )

    if unmapped:
        # Name the (tool, metric) pairs, not just the column names: that
        # pair is the ``binding_metrics`` key, so the warning can be
        # pasted straight into an override without the reader having to
        # split the column and strip the version by hand.
        keys = sorted({
            (tool, metric) for _, tool, metric in unmapped
        })
        warnings.warn(
            f"LENS binding column(s) {sorted(c for c, _, _ in unmapped)} "
            f"look like predictor output but name a tool or metric this "
            f"topiary doesn't know, so they are left unnormalized. Their "
            f"values are still in the frame under the original names — "
            f"nothing was dropped — but no kind or field was assigned to "
            f"them. Pass binding_metrics={{{', '.join(repr(k) for k in keys)}"
            f": (kind, field)}} to map them, or None to declare them "
            f"non-predictions.",
            UserWarning, stacklevel=3,
        )
    return df.rename(columns=rename), models, model_key_parts


def _normalize_alleles(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize ``allele`` via mhcgnomes (handles Class I / II / mouse)."""
    if "allele" not in df.columns:
        return df
    df = df.copy()
    df["allele"] = canonical_allele_names_or_raw(df["allele"])
    return df


def _rename_annotations(df: pd.DataFrame) -> pd.DataFrame:
    """Rename the few LENS annotation columns that map 1:1 to Topiary."""
    rename = {src: dst for src, dst in _ANNOTATION_RENAME.items() if src in df.columns}
    return df.rename(columns=rename)


def _handle_tpm(df: pd.DataFrame) -> pd.DataFrame:
    """LENS ``tpm`` is numeric for most rows but a composite string
    ``ENST1:tpm1-ENST2:tpm2`` for fusion rows.  Emit a numeric
    ``gene_tpm`` (NaN for fusion rows) and preserve the raw string in
    ``gene_tpm_raw``.
    """
    if "tpm" not in df.columns:
        return df
    df = df.copy()
    df["gene_tpm_raw"] = df["tpm"]
    df["gene_tpm"] = pd.to_numeric(df["tpm"], errors="coerce")
    # Also under topiary's own name for gene-level abundance, which is
    # what ProteinFragment.gene_expression and read_pvacseq already use.
    # Without it a filter reading "gene_expression" matches nothing on a
    # LENS frame and everything on a pVACseq one — a consumer would have
    # to know which reader produced the frame, which is the thing the
    # shared vocabulary exists to avoid. gene_tpm stays as the
    # LENS-native spelling.
    df["gene_expression"] = df["gene_tpm"]
    df = df.drop(columns=["tpm"])
    # If every raw value coerced cleanly, drop the raw column.
    if df["gene_tpm"].notna().sum() == df["gene_tpm_raw"].notna().sum():
        df = df.drop(columns=["gene_tpm_raw"])
    return df


def _derive_peptide_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``peptide_length``, ``n_flank``, ``c_flank``.

    Flanks are derived from ``pep_context`` only for SNV / SPLICE /
    FUSION where the context is a short window.  ERV / INDEL / CTA
    contexts are the full ORF (or ambiguous), so flanks are left NaN
    for those sources.
    """
    if "peptide" not in df.columns:
        return df
    df = df.copy()
    df["peptide_length"] = df["peptide"].str.len()

    flank_ok_sources = {"SNV", "SPLICE", "FUSION"}
    n_flank: list[Any] = []
    c_flank: list[Any] = []
    has_context = "pep_context" in df.columns
    has_source = "antigen_source" in df.columns
    for idx in df.index:
        pep = df.at[idx, "peptide"] if has_context else None
        ctx = df.at[idx, "pep_context"] if has_context else None
        src = df.at[idx, "antigen_source"] if has_source else None
        if (
            not isinstance(pep, str) or not isinstance(ctx, str)
            or src not in flank_ok_sources
        ):
            n_flank.append(pd.NA)
            c_flank.append(pd.NA)
            continue
        pos = ctx.find(pep)
        # Require exactly one occurrence; ambiguous matches → NaN.
        if pos < 0 or ctx.find(pep, pos + 1) >= 0:
            n_flank.append(pd.NA)
            c_flank.append(pd.NA)
            continue
        n_flank.append(ctx[:pos])
        c_flank.append(ctx[pos + len(pep):])
    df["n_flank"] = n_flank
    df["c_flank"] = c_flank
    return df


# HGVS → Topiary effect_type (varcode-style class names).
# Order matters: more specific patterns first.
_HGVS_EFFECT_RULES = [
    (re.compile(r"fs\b"),        "FrameShift"),
    (re.compile(r"del$|del(ins)?\b"), "Deletion"),
    (re.compile(r"ins\b|dup\b"), "Insertion"),
    (re.compile(r"\*"),          "StopGain"),
    (re.compile(r"="),           "Silent"),
    # Fallback for p.X{pos}{Y} substitutions.
    (re.compile(r"^p\.[A-Z][a-z]{2}\d+[A-Z][a-z]{2}$"), "Substitution"),
]

_ANTIGEN_SOURCE_FALLBACK = {
    "SNV":      "Substitution",
    "INDEL":    "Indel",
    "SPLICE":   "Splice",
    "FUSION":   "Fusion",
    "ERV":      "ERV",
    "CTA/SELF": "Self",
    "VIRAL":    "Viral",
}


def _derive_effect_type(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``effect_type`` derived from HGVS ``effect`` when present,
    else fall back to ``antigen_source``."""
    df = df.copy()
    has_effect = "effect" in df.columns
    has_source = "antigen_source" in df.columns
    effect_types = []
    for idx in df.index:
        val = None
        if has_effect:
            hgvs = df.at[idx, "effect"]
            if isinstance(hgvs, str):
                for pat, label in _HGVS_EFFECT_RULES:
                    if pat.search(hgvs):
                        val = label
                        break
        if val is None and has_source:
            src = df.at[idx, "antigen_source"]
            if isinstance(src, str):
                val = _ANTIGEN_SOURCE_FALLBACK.get(src)
        effect_types.append(val)
    df["effect_type"] = effect_types
    return df


def _add_source_sequence_name(df: pd.DataFrame) -> pd.DataFrame:
    """Synthesize a ``source_sequence_name`` from ``antigen_source`` +
    ``origin_descriptor`` so Topiary's group key is well-defined.

    For rows without ``origin_descriptor`` we fall back to just the
    ``antigen_source`` (uncommon in practice — most LENS rows have it).
    """
    df = df.copy()
    has_src = "antigen_source" in df.columns
    has_origin = "origin_descriptor" in df.columns
    if not has_src:
        df["source_sequence_name"] = pd.NA
        return df

    def _synth(row):
        src = row.get("antigen_source")
        origin = row.get("origin_descriptor") if has_origin else None
        if not isinstance(src, str):
            return pd.NA
        if isinstance(origin, str) and origin:
            return f"{src}:{origin}"
        return src

    df["source_sequence_name"] = df.apply(_synth, axis=1)
    return df
