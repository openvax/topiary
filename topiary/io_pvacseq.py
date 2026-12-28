"""pVACseq report loader.

Parses both pVACtools output flavors into Topiary long form:

- ``*.all_epitopes.aggregated.tsv`` — one row per variant.  pVACseq picks
  a single Best Peptide × Allele based on its Median IC50 across the
  configured prediction algorithms.
- ``*.all_epitopes.tsv`` — one row per candidate peptide × allele ×
  length.

Both flavors preserve binding measurements as ``pMHC_affinity`` rows. They
also emit separate native rows for presentation, processing, and
immunogenicity measurements when those columns are present. The pVACseq
aggregate keeps ``prediction_method_name="pvacseq"``; algorithm-level rows use
Topiary's canonical predictor names (for example, ``mhcflurry``,
``netmhcpan``, and ``bigmhc_el``). MT and WT values populate the corresponding
unscoped / ``wt_*`` columns so DSL expressions like ``wt.Affinity.value`` and
``Presentation.rank`` work without further setup.

Derived columns aligned with :class:`TopiaryPredictor` output so vaxrank
and other downstream consumers don't have to special-case loader source:

- ``mhc_class`` (``"I"`` / ``"II"``) — derived from the allele string.
- ``contains_mutant_residues`` (boolean) — true iff pVACseq's reported
  mutation position falls inside the candidate peptide.
- ``mutation_start_in_peptide`` / ``mutation_end_in_peptide`` (Int64,
  0-based half-open) — derived from pVACseq's 1-based Pos / Mutation
  Position when it describes one contiguous interval. Disjoint intervals
  remain separate in JSON-encoded ``mutation_intervals_in_peptide``.
  Missing/unsupported positions remain unknown; historical single positions
  are not expanded into inferred indel spans or frameshift tails.
- ``source_type`` — biological variant category, separate from pipeline/file
  provenance. Reported WT peptides remain scoped to their reported window.
- ``source`` — per-row provenance label (tag or ``pvacseq-{flavor}:{filename}``),
  matching :func:`read_tsv` convention so multi-file stacks stay
  distinguishable.

For missense aggregated rows, the WT peptide sequence is reconstructed
from ``Best Peptide`` + ``Pos`` + ``AA Change`` (the aggregated TSV
itself doesn't carry the WT sequence).  Indel / frameshift / multi-AA
rows leave ``wt_peptide`` NaN; users wanting full WT context for those
should load the unaggregated ``all_epitopes.tsv`` flavor, which has a
``WT Epitope Seq`` column.

Per-algorithm affinity columns in the all_epitopes flavor (e.g.
"NetMHCpan MT IC50 Score", "MHCflurry WT Percentile") pass through as
snake_cased ``pvacseq_<algo>_{ic50,score,pct}_{mt,wt}`` annotation columns,
accessible from the DSL via ``Column("...")``.  They aren't melted into
extra ``prediction_method_name`` rows, so the DSL's ``Affinity['netmhcpan']``
selector won't reach them — callers wanting per-algorithm DSL access
should melt them out themselves or re-predict via :class:`TopiaryPredictor`.
Other prediction kinds are already emitted as native long-form rows and do
not require this extra melting step.
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .alleles import _class_of_allele, canonical_allele_names_or_raw, derive_mhc_class
from .ranking import stated_values
from .report_geometry import mutation_intervals_from_positions
from .evidence import (
    PVACSEQ_EPITOPE,
    attach_dna_evidence,
    attach_rna_evidence,
    attach_sequence_source,
)
from .io import Metadata
from .prediction_columns import parse_prediction_metric
from .result import TopiaryResult


# =============================================================================
# Format detection
# =============================================================================

_AGG_SIGNATURE = frozenset({"Best Peptide", "IC50 MT", "%ile MT", "Allele"})
_ALL_SIGNATURE = frozenset({"MT Epitope Seq", "HLA Allele"})
_ALL_MEDIAN = frozenset({"Median MT IC50 Score", "Median MT Percentile"})
_ALL_BEST = frozenset({"Best MT IC50 Score", "Best MT Percentile"})


def detect_pvacseq_format(columns) -> str | None:
    """Identify which pVACseq output flavor a column header set represents.

    Used by :func:`read_pvacseq` to dispatch to the right parser, and
    exposed publicly so callers writing their own readers (or routing
    code that needs to choose between flavor-specific handlers) can
    classify a TSV without loading it.

    Parameters
    ----------
    columns : iterable of str
        Column headers from a pVACseq TSV (e.g. the ``columns``
        attribute of a ``pd.read_csv(..., nrows=0)`` DataFrame).

    Returns
    -------
    ``"aggregated"`` for ``*.all_epitopes.aggregated.tsv``;
    ``"all_epitopes"`` for the unaggregated flavor; ``None`` if the
    header doesn't match either signature.
    """
    cols = set(columns)
    if _AGG_SIGNATURE <= cols:
        return "aggregated"
    if _ALL_SIGNATURE <= cols and (_ALL_MEDIAN <= cols or _ALL_BEST <= cols):
        return "all_epitopes"
    return None


# =============================================================================
# Allele / sequence helpers
# =============================================================================


# Matches the pVACseq aggregated AA Change format for a single missense:
# "E806V" → wt='E', mt='V'.  Indels / multi-residue / frameshift formats
# (e.g. "EE764-765EK", "FS342", "SNNDRL233-238S") don't match, so WT
# reconstruction is skipped — there's no unambiguous way to recover the
# WT peptide for them without the upstream variants TSV.
_MISSENSE_AA_CHANGE = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def _reconstruct_wt_peptide(mt_peptide, pos_in_peptide, aa_change):
    """Recover the WT peptide for a single-AA missense; else return None."""
    if not isinstance(mt_peptide, str) or not isinstance(aa_change, str):
        return None
    m = _MISSENSE_AA_CHANGE.match(aa_change.strip())
    if m is None:
        return None
    wt_aa, _, mt_aa = m.groups()
    try:
        idx = int(pos_in_peptide) - 1  # pVACseq Pos is 1-based
    except (TypeError, ValueError):
        return None
    if idx < 0 or idx >= len(mt_peptide):
        return None
    if mt_peptide[idx] != mt_aa:
        # Pos / AA Change disagree with the peptide — skip rather than guess.
        return None
    return mt_peptide[:idx] + wt_aa + mt_peptide[idx + 1:]


# =============================================================================
# Effect-type derivation
# =============================================================================

_VARIANT_TYPE_MAP = {
    "missense":    "Substitution",
    "inframe_ins": "Insertion",
    "inframe_del": "Deletion",
    "frameshift":  "FrameShift",
    "fs":          "FrameShift",
}


def _classify_effect(aa_change=None, variant_type=None):
    """Best-effort varcode-style ``effect_type`` from pVACseq columns.

    ``variant_type`` (from the all_epitopes flavor) wins when set; the
    aggregated flavor only has ``AA Change`` strings, classified by shape.
    """
    if isinstance(variant_type, str):
        mapped = _VARIANT_TYPE_MAP.get(variant_type.strip().lower())
        if mapped is not None:
            return mapped
    if isinstance(aa_change, str):
        s = aa_change.strip()
        # pVACseq frameshifts are "FS<pos>" or "FS<start>-<end>" (e.g. "FS342").
        if re.match(r"^FS\d", s, re.IGNORECASE):
            return "FrameShift"
        if _MISSENSE_AA_CHANGE.match(s):
            return "Substitution"
        if re.search(r"\bdel\b|del$", s, re.IGNORECASE):
            return "Deletion"
        if re.search(r"\bins\b|ins$|\bdup\b", s, re.IGNORECASE):
            return "Insertion"
        # Multi-residue replacement (e.g. "EE764-765EK")
        if re.match(r"^[A-Z]+\d+(-\d+)?[A-Z]+$", s):
            return "Substitution"
    return None


# =============================================================================
# Column maps
# =============================================================================

# (pVACseq column → topiary column) for aggregated-flavor annotations.
# "Pos" is pVACseq's position-of-mutation-within-the-Best-Peptide (1-based)
# in aggregated TSVs; it's the analog of all_epitopes' "Mutation Position".
_AGG_ANNOTATIONS = {
    "Gene":                    "gene",
    "Best Transcript":         "transcript",
    "ID":                      "variant",
    # Same names the all_epitopes path uses. A reader that speaks two
    # vocabularies depending on which flavour of its own format it was
    # given means no single filter works across two pVACseq files.
    # pVACseq defines this as expression for the annotated gene, not the
    # Best Transcript. Calling it transcript-level invents a resolution
    # the source does not supply.
    "RNA Expr":                "gene_expression",
    "RNA VAF":                 "pvacseq_tumor_rna_vaf",
    "RNA Depth":               "pvacseq_tumor_rna_depth",
    "DNA VAF":                 "pvacseq_tumor_dna_vaf",
    "Tier":                    "pvacseq_tier",
    "Num Passing Transcripts": "pvacseq_num_passing_transcripts",
    "Num Included Peptides":   "pvacseq_num_included_peptides",
    "Num Passing Peptides":    "pvacseq_num_passing_peptides",
    "MANE Select":             "mane_select",
    "Canonical":               "canonical",
    "TSL":                     "transcript_support_level",
    "AA Change":               "aa_change",
    "Pos":                     "mutation_position",
    "Ref Match":               "pvacseq_ref_match",
    "Evaluation":              "pvacseq_evaluation",
    "Prob Pos":                "pvacseq_prob_pos",
}

# (pVACseq column → topiary column) for all_epitopes-flavor annotations.
_ALL_ANNOTATIONS = {
    "Gene Name":             "gene",
    "Transcript":            "transcript",
    "Gene Expression":       "gene_expression",
    "Transcript Expression": "transcript_expression",
    "Tumor DNA Depth":       "pvacseq_tumor_dna_depth",
    "Tumor DNA VAF":         "pvacseq_tumor_dna_vaf",
    "Tumor RNA Depth":       "pvacseq_tumor_rna_depth",
    "Tumor RNA VAF":         "pvacseq_tumor_rna_vaf",
    "Normal Depth":          "pvacseq_normal_depth",
    "Normal VAF":            "pvacseq_normal_vaf",
    "Protein Position":      "protein_position",
    "HGVSc":                 "hgvsc",
    "HGVSp":                 "hgvsp",
    "Mutation":              "aa_change",
    "Variant Type":          "variant_type",
    "Mutation Position":     "mutation_position",
}

# Annotation columns whose native pVACseq values are numeric and may contain
# pVACseq's "X" sentinel for unscored/missing entries.
_NUMERIC_ANNOTATIONS = frozenset({
    "gene_expression",
    "transcript_expression",
    "pvacseq_tumor_rna_vaf",
    "pvacseq_tumor_rna_depth",
    "pvacseq_tumor_dna_vaf",
    "pvacseq_tumor_dna_depth",
    "pvacseq_normal_depth",
    "pvacseq_normal_vaf",
    "pvacseq_num_passing_transcripts",
    "pvacseq_num_included_peptides",
    "pvacseq_num_passing_peptides",
})


def _coerce_pvacseq_annotation(series: pd.Series, dst: str):
    if dst in _NUMERIC_ANNOTATIONS and not series.empty:
        return pd.to_numeric(series, errors="coerce").to_numpy()
    return series.to_numpy()


def _coerce_pvacseq_unmapped(series: pd.Series):
    """Coerce pVACseq's 'X' sentinel on unmapped prediction-like columns."""
    if series.empty or pd.api.types.is_numeric_dtype(series):
        return series.to_numpy()
    cleaned = series.where(series.astype("string").ne("X"), pd.NA)
    numeric = pd.to_numeric(cleaned, errors="coerce")
    if numeric.notna().sum() == cleaned.notna().sum():
        return numeric.to_numpy()
    return cleaned.to_numpy()

_SUMMARY_ALGORITHMS = frozenset({"Median", "Best", "Corresponding"})
_AFFINITY_FIELD_SHORT = {
    "value": "ic50",
    "score": "score",
    "percentile_rank": "pct",
}
_PREDICTION_SEQUENCE_RE = re.compile(
    r"(?:^|[ _-])(MT|WT)(?:$|[ _-])", re.IGNORECASE,
)
_PREDICTION_FIELD_RE = re.compile(
    r"(?:^|[ _-])(?:score|value|percentile|rank|%ile|%rank)(?:$|[ _-])",
    re.IGNORECASE,
)


def _algorithm_metric(column):
    """Return the algorithm and metric parts of a pVACtools column."""
    if not isinstance(column, str):
        return None
    algorithm, separator, metric = column.partition(" ")
    if not separator or algorithm in _SUMMARY_ALGORITHMS:
        return None
    return algorithm, metric


def _parse_algorithm_column(column, default_kind=None):
    """Classify one pVACtools per-algorithm column, or return ``None``."""
    parts = _algorithm_metric(column)
    if parts is None:
        return None
    algorithm, metric = parts
    parsed = parse_prediction_metric(algorithm, metric)
    if parsed is None and default_kind is not None:
        parsed = parse_prediction_metric(
            algorithm, f"{default_kind} {metric}",
        )
    if parsed is None or parsed.sequence is None:
        return None
    return parsed


def _algorithm_columns(df):
    """Return classified predictions and ambiguous predictor-like columns."""
    candidates = []
    kinds_by_algorithm: dict[str, set[str]] = {}
    for column in df.columns:
        parts = _algorithm_metric(column)
        if parts is None:
            continue
        algorithm, _ = parts
        parsed = _parse_algorithm_column(column)
        candidates.append((column, algorithm, parsed))
        if parsed is not None:
            kinds_by_algorithm.setdefault(algorithm.casefold(), set()).add(
                parsed.kind,
            )

    by_prediction: dict[tuple[str, str], dict[str, str]] = {}
    unmapped = []
    for column, algorithm, parsed in candidates:
        if parsed is None:
            companion_kinds = kinds_by_algorithm.get(algorithm.casefold(), set())
            if len(companion_kinds) == 1:
                parsed = _parse_algorithm_column(
                    column, default_kind=next(iter(companion_kinds)),
                )
        if parsed is None:
            _, metric = _algorithm_metric(column)
            if (
                _PREDICTION_SEQUENCE_RE.search(metric)
                and _PREDICTION_FIELD_RE.search(metric)
            ):
                unmapped.append(column)
            continue
        prediction = (parsed.prediction_method_name, parsed.kind)
        field = f"{parsed.field}_{parsed.sequence}"
        columns = by_prediction.setdefault(prediction, {})
        if field in columns:
            raise ValueError(
                f"pVACtools columns {columns[field]!r} and {column!r} both "
                f"claim ({prediction[0]!r}, {prediction[1]!r}, "
                f"{parsed.field!r}, {parsed.sequence!r}); one would overwrite "
                f"the other. Remove or explicitly rename the duplicate."
            )
        columns[field] = column
    if unmapped:
        warnings.warn(
            f"pVACtools column(s) {unmapped} look like MT/WT prediction "
            f"metrics but do not state enough to infer a prediction kind. "
            f"They are preserved as annotation columns under their original "
            f"names rather than dropped.",
            UserWarning, stacklevel=3,
        )
    return by_prediction, unmapped


def _summary_prediction_columns(df):
    """Map each non-affinity summary kind to its preferred MT/WT columns."""
    by_kind: dict[str, dict[str, str]] = {}
    priorities: dict[tuple[str, str], int] = {}
    for column in df.columns:
        if not isinstance(column, str):
            continue
        summary, separator, metric = column.partition(" ")
        if not separator or summary not in _SUMMARY_ALGORITHMS:
            continue
        parsed = parse_prediction_metric("pvacseq", metric)
        if (
            parsed is None
            or parsed.sequence is None
            or parsed.kind == "pMHC_affinity"
        ):
            continue
        field = f"{parsed.field}_{parsed.sequence}"
        # Prefer Median. For the fallback pair, pVACtools calls the mutant
        # summary Best and its wildtype companion Corresponding.
        if summary == "Median":
            priority = 0
        elif (
            (summary == "Best" and parsed.sequence == "mt")
            or (summary == "Corresponding" and parsed.sequence == "wt")
        ):
            priority = 1
        else:
            priority = 2
        key = (parsed.kind, field)
        if priority < priorities.get(key, 99):
            by_kind.setdefault(parsed.kind, {})[field] = column
            priorities[key] = priority
    return by_kind


def _first_present_column(df, *candidates):
    """Return the first DataFrame column whose name is in *candidates*, or None."""
    for name in candidates:
        if name in df.columns:
            return df[name]
    return None


def _coords_variant_id(df: pd.DataFrame) -> pd.Series:
    """A ``chr-start-ref-alt`` id, or null where a part is missing.

    Concatenating the stringified columns turns a blank field into the
    literal text ``nan`` inside the identifier — ``chr1-154590262-nan-A``
    — which looks well-formed, is wrong, and is *stable*, so every row
    sharing that gap silently groups together under one fabricated id.

    An absent identifier is honest; a fabricated one is not, and nothing
    downstream can tell it from a real one. Rows missing any part get
    ``pd.NA`` and are counted in a warning.
    """
    parts = ["Chromosome", "Start", "Reference", "Variant"]
    text = {}
    complete = pd.Series(True, index=df.index)
    for part in parts:
        column = df[part]
        known = stated_values(column)
        complete &= known
        text[part] = column.astype(str).str.strip()

    ids = (
        text["Chromosome"] + "-" + text["Start"] + "-"
        + text["Reference"] + "-" + text["Variant"]
    ).where(complete, None)

    missing = int((~complete).sum())
    if missing:
        incomplete = sorted(
            part for part in parts
            if (~stated_values(df[part])).any()
        )
        warnings.warn(
            f"{missing} pVACseq row(s) are missing one of "
            f"{parts} ({incomplete} incomplete), so no coordinate variant "
            f"id could be built for them and 'variant' is null there. "
            f"Building one anyway would embed the missing field as the "
            f"text 'nan', producing an id that looks real and silently "
            f"groups every row sharing that gap.",
            UserWarning, stacklevel=3,
        )
    return ids


def _summarize_mhc_class(allele_series):
    """File-level MHC class summary: ``"I"`` / ``"II"`` / ``"both"`` / ``None``."""
    classes = {c for c in (_class_of_allele(a) for a in allele_series) if c is not pd.NA}
    if classes == {"I"}:
        return "I"
    if classes == {"II"}:
        return "II"
    if classes == {"I", "II"}:
        return "both"
    return None


_METHOD_KIND_SUPPORT = {
    # mhctools.Calis is an allele-free class-I immunogenicity model. Its
    # output may be repeated beside pVACtools allele rows, but the score itself
    # does not depend on that allele.
    ("calis", "immunogenicity"): {
        "mhc_dependence": "none",
        "mhc_class": "I",
    },
}


def _build_kind_support(mhc_class, rows):
    """Synthesize kind_support for every prediction emitted by pVACseq.

    MHC affinity and presentation operate per allele; processing and
    transport/cleavage quantities are MHC-independent. Immunogenicity follows
    model semantics: Calis is allele-independent, while other currently known
    models are allele-specific. ``mhc_class`` reflects what's actually in the
    file except for model-specific declarations such as Calis class I.
    Shape matches ``TopiaryPredictor.kind_support``: dict of
    ``model_key -> {kind -> {mhc_dependence, mhc_class}}``. Every
    method/kind pair actually emitted by the reader is registered.
    """
    support: dict[str, dict[str, dict[str, str]]] = {}
    mhc_independent = {
        "antigen_processing", "proteasome_cleavage",
        "endolysosomal_cleavage", "tap_transport", "erap_trimming",
    }
    pairs = rows[["prediction_method_name", "kind"]].drop_duplicates()
    for method, kind in pairs.itertuples(index=False, name=None):
        method_support = _METHOD_KIND_SUPPORT.get((method, kind))
        if method_support is not None:
            support.setdefault(method, {})[kind] = dict(method_support)
            continue
        independent = kind in mhc_independent
        support.setdefault(method, {})[kind] = {
            "mhc_dependence": "none" if independent else "single_allele",
            "mhc_class": "none" if independent else (mhc_class or "none"),
        }
    return support


def _derive_mutation_interval(parsed):
    """Preserve reported positions, disjoint spans and unknown geometry."""
    positions = parsed.get("mutation_position", [None] * len(parsed))
    intervals = [mutation_intervals_from_positions(pos, len(peptide)) if isinstance(peptide, str) else None
                 for pos, peptide in zip(positions, parsed["peptide"])]
    return {
        "contains_mutant_residues": pd.array(
            [None if value is None else bool(value) for value in intervals], dtype="boolean"),
        # JSON keeps the reader's wide/long/TSV annotation cells hashable and
        # round-trippable. A bounding interval would invent targets in gaps.
        "mutation_intervals_in_peptide": [
            None if value is None else json.dumps(value) for value in intervals],
        "mutation_start_in_peptide": pd.array(
            [value[0][0] if value and len(value) == 1 else None for value in intervals], dtype="Int64"),
        "mutation_end_in_peptide": pd.array(
            [value[0][1] if value and len(value) == 1 else None for value in intervals], dtype="Int64"),
    }


# =============================================================================
# Per-flavor parsing
# =============================================================================


def _parse_aggregated(df):
    """Aggregated-format DataFrame → parsed-rows DataFrame."""
    out = pd.DataFrame(index=df.index)
    out["peptide"] = df["Best Peptide"]
    out["allele"] = canonical_allele_names_or_raw(df["Allele"])
    out["value"] = pd.to_numeric(df["IC50 MT"], errors="coerce")
    out["percentile_rank"] = pd.to_numeric(df["%ile MT"], errors="coerce")
    out["wt_value"] = (
        pd.to_numeric(df["IC50 WT"], errors="coerce")
        if "IC50 WT" in df.columns else np.nan
    )
    out["wt_percentile_rank"] = (
        pd.to_numeric(df["%ile WT"], errors="coerce")
        if "%ile WT" in df.columns else np.nan
    )

    pos = df["Pos"] if "Pos" in df.columns else [None] * len(df)
    aa_change = df["AA Change"] if "AA Change" in df.columns else [None] * len(df)
    out["wt_peptide"] = [
        _reconstruct_wt_peptide(pep, p, a)
        for pep, p, a in zip(df["Best Peptide"], pos, aa_change)
    ]
    out["effect_type"] = [_classify_effect(a, None) for a in aa_change]

    for src, dst in _AGG_ANNOTATIONS.items():
        if src in df.columns:
            out[dst] = _coerce_pvacseq_annotation(df[src], dst)

    # The same evidence columns the all_epitopes path emits. pVACseq's
    # aggregated report supplies "Allele Expr" itself, so that value is
    # kept and labelled source_reported rather than being recomputed or
    # passed through unlabelled.
    out = attach_rna_evidence(
        out,
        overlapping=df["RNA Depth"] if "RNA Depth" in df else None,
        vaf=df["RNA VAF"] if "RNA VAF" in df else None,
        reported_rna_alt_expression=(
            df["Allele Expr"] if "Allele Expr" in df else None
        ),
    )
    # The aggregated report states a DNA VAF but no DNA depth, so the
    # fraction is all topiary can carry: no depth means no alt/ref split.
    out = attach_dna_evidence(
        out, vaf=df["DNA VAF"] if "DNA VAF" in df else None,
    )
    return attach_sequence_source(out, PVACSEQ_EPITOPE)


def _parse_all_epitopes(df, algorithm_columns, unmapped_columns):
    """All-epitopes-format DataFrame → parsed-rows DataFrame."""
    out = pd.DataFrame(index=df.index)
    out["peptide"] = df["MT Epitope Seq"]
    out["allele"] = canonical_allele_names_or_raw(df["HLA Allele"])

    mt_ic50 = _first_present_column(df, "Median MT IC50 Score", "Best MT IC50 Score")
    wt_ic50 = _first_present_column(df, "Median WT IC50 Score", "Corresponding WT IC50 Score")
    mt_pct  = _first_present_column(df, "Median MT Percentile", "Best MT Percentile")
    wt_pct  = _first_present_column(df, "Median WT Percentile", "Corresponding WT Percentile")

    out["value"] = pd.to_numeric(mt_ic50, errors="coerce") if mt_ic50 is not None else np.nan
    out["percentile_rank"] = pd.to_numeric(mt_pct, errors="coerce") if mt_pct is not None else np.nan
    out["wt_value"] = pd.to_numeric(wt_ic50, errors="coerce") if wt_ic50 is not None else np.nan
    out["wt_percentile_rank"] = pd.to_numeric(wt_pct, errors="coerce") if wt_pct is not None else np.nan

    if "WT Epitope Seq" in df.columns:
        out["wt_peptide"] = df["WT Epitope Seq"].values
    else:
        out["wt_peptide"] = pd.NA

    if "Variant Type" in df.columns:
        out["effect_type"] = [_classify_effect(None, v) for v in df["Variant Type"]]
    else:
        out["effect_type"] = pd.NA

    # Stable variant id from chr-coords if "Index" isn't usable.
    if "Index" in df.columns:
        out["variant"] = df["Index"]
    elif {"Chromosome", "Start", "Reference", "Variant"} <= set(df.columns):
        out["variant"] = _coords_variant_id(df)

    for src, dst in _ALL_ANNOTATIONS.items():
        if src in df.columns:
            out[dst] = _coerce_pvacseq_annotation(df[src], dst)

    # RNA read-level evidence. pVACseq reports a depth and a variant
    # allele fraction, so the alt/ref split is arithmetic rather than
    # counted — attach_rna_evidence names that on every row it derives.
    out = attach_rna_evidence(
        out,
        overlapping=df["Tumor RNA Depth"] if "Tumor RNA Depth" in df else None,
        vaf=df["Tumor RNA VAF"] if "Tumor RNA VAF" in df else None,
        expression=(
            df["Transcript Expression"]
            if "Transcript Expression" in df
            else df.get("Gene Expression")
        ),
        dna_vaf=df["Tumor DNA VAF"] if "Tumor DNA VAF" in df else None,
    )
    # all_epitopes states both a DNA depth and a DNA VAF, so the same
    # depth x VAF arithmetic that produces n_rna_* produces n_dna_*.
    out = attach_dna_evidence(
        out,
        depth=df["Tumor DNA Depth"] if "Tumor DNA Depth" in df else None,
        vaf=df["Tumor DNA VAF"] if "Tumor DNA VAF" in df else None,
    )
    out = attach_sequence_source(out, PVACSEQ_EPITOPE)

    # Keep affinity algorithms as annotations for the established
    # melt_pvacseq_algorithms workflow. Other kinds become native long-form
    # rows in _prediction_frames below.
    for (method, kind), columns in algorithm_columns.items():
        if kind != "pMHC_affinity":
            continue
        for field_and_sequence, source_column in columns.items():
            field, sequence = field_and_sequence.rsplit("_", 1)
            short = _AFFINITY_FIELD_SHORT[field]
            out[f"pvacseq_{method}_{short}_{sequence}"] = pd.to_numeric(
                df[source_column], errors="coerce",
            )

    for source_column in unmapped_columns:
        if source_column in out.columns:
            raise ValueError(
                f"pVACtools column {source_column!r} would overwrite existing "
                f"annotation of the same name; rename the source column."
            )
        out[source_column] = _coerce_pvacseq_unmapped(df[source_column])

    return out


# =============================================================================
# Shared finalizer
# =============================================================================

# Final column order — present columns appear in this order; absent columns
# are silently dropped.  Annotation pass-throughs (incl. pvacseq_*) sort
# alphabetically after the canonical columns.
_CANONICAL_ORDER = [
    "source", "source_sequence_name",
    "gene", "transcript", "variant", "effect_type", "variant_type",
    "peptide", "peptide_offset", "peptide_length",
    "contains_mutant_residues",
    "mutation_start_in_peptide", "mutation_end_in_peptide",
    "allele", "mhc_class",
    "kind", "score", "value", "affinity", "percentile_rank",
    "prediction_method_name", "predictor_version",
    "wt_peptide", "wt_peptide_length",
    "wt_value", "wt_affinity", "wt_score", "wt_percentile_rank",
    "wt_prediction_method_name", "wt_predictor_version",
]


def _build_source_sequence_name(parsed):
    """Compose ``gene:variant`` when both are available; otherwise return
    whichever is present.  Both flavors guarantee at least one."""
    has_gene = "gene" in parsed.columns
    has_variant = "variant" in parsed.columns
    if has_gene and has_variant:
        return (
            parsed["gene"].astype(object).where(parsed["gene"].notna(), "?") + ":"
            + parsed["variant"].astype(object).where(parsed["variant"].notna(), "?")
        )
    if has_variant:
        return parsed["variant"]
    if has_gene:
        return parsed["gene"]
    raise KeyError(
        "source_sequence_name needs at least one of 'gene' or 'variant'; "
        "neither column was populated by the flavor parser."
    )


def _finalize(parsed, *, source):
    """Add synthesized constants, mirrors, and column order in one allocation.

    *source* is stamped on every row to match topiary's read_tsv provenance
    convention; downstream stacking across MHC-I and MHC-II files stays
    distinguishable without rooting through Metadata.
    """
    # peptide_offset = 0: pVACseq doesn't ship the source-protein offset
    # of the peptide; LENS loader uses the same convention.
    mutation_cols = _derive_mutation_interval(parsed)
    augmented = parsed.assign(
        source=source,
        source_type=parsed["effect_type"].map({
            "Substitution": "variant:substitution", "Insertion": "variant:indel",
            "Deletion": "variant:indel", "FrameShift": "variant:frameshift",
        }).fillna("variant"),
        peptide_length=parsed["peptide"].astype("string").str.len(),
        peptide_offset=0,
        kind="pMHC_affinity",
        mhc_class=derive_mhc_class(parsed["allele"]),
        prediction_method_name="pvacseq",
        predictor_version=pd.NA,
        affinity=parsed["value"],
        score=parsed["value"],
        wt_peptide_length=parsed["wt_peptide"]
            .map(lambda s: len(s) if isinstance(s, str) else pd.NA)
            .astype("Int64"),
        wt_affinity=parsed["wt_value"],
        wt_score=parsed["wt_value"],
        wt_prediction_method_name="pvacseq",
        wt_predictor_version=pd.NA,
        source_sequence_name=_build_source_sequence_name(parsed),
        **mutation_cols,
    )

    canonical = [c for c in _CANONICAL_ORDER if c in augmented.columns]
    extra = sorted(c for c in augmented.columns if c not in canonical)
    # DataFrame.__getitem__ with a column list returns a fresh frame —
    # no extra .copy() needed.
    return augmented[canonical + extra]


def _numeric_source_column(source_df, name):
    """Return one source column as numeric, or an all-null aligned Series."""
    if name is None or name not in source_df.columns:
        return pd.Series(np.nan, index=source_df.index, dtype=float)
    return pd.to_numeric(source_df[name], errors="coerce")


def _prediction_frame(base, source_df, *, method, kind, columns):
    """Build native long-form rows for one method and prediction kind."""
    value = _numeric_source_column(source_df, columns.get("value_mt"))
    score = _numeric_source_column(source_df, columns.get("score_mt"))
    rank = _numeric_source_column(
        source_df, columns.get("percentile_rank_mt"),
    )
    wt_value = _numeric_source_column(source_df, columns.get("value_wt"))
    wt_score = _numeric_source_column(source_df, columns.get("score_wt"))
    wt_rank = _numeric_source_column(
        source_df, columns.get("percentile_rank_wt"),
    )
    stated = pd.concat(
        [value, score, rank, wt_value, wt_score, wt_rank], axis=1,
    ).notna().any(axis=1)
    if not stated.any():
        return base.head(0)

    rows = base.loc[stated].copy()
    rows["kind"] = kind
    rows["score"] = score.loc[stated]
    # For score-only kinds, score is the primary value. This matches
    # TopiaryPredictor and CachedPredictor; raw-unit kinds keep their stated
    # value instead.
    primary_value = value.where(value.notna(), score)
    rows["value"] = primary_value.loc[stated]
    rows["affinity"] = (
        primary_value.loc[stated] if kind == "pMHC_affinity" else np.nan
    )
    rows["percentile_rank"] = rank.loc[stated]
    rows["prediction_method_name"] = method
    rows["predictor_version"] = pd.NA
    rows["wt_score"] = wt_score.loc[stated]
    wt_primary_value = wt_value.where(wt_value.notna(), wt_score)
    rows["wt_value"] = wt_primary_value.loc[stated]
    rows["wt_affinity"] = (
        wt_primary_value.loc[stated] if kind == "pMHC_affinity" else np.nan
    )
    rows["wt_percentile_rank"] = wt_rank.loc[stated]
    rows["wt_prediction_method_name"] = method
    rows["wt_predictor_version"] = pd.NA
    return rows


def _prediction_frames(source_df, base, fmt, algorithm_columns):
    """Return aggregate and per-algorithm non-affinity prediction frames."""
    aggregate_specs = {}
    if fmt == "aggregated":
        aggregate_specs["pMHC_presentation"] = {
            "percentile_rank_mt": "Pres %ile MT",
            "percentile_rank_wt": "Pres %ile WT",
        }
    else:
        aggregate_specs = _summary_prediction_columns(source_df)

    frames = [
        _prediction_frame(
            base, source_df, method="pvacseq", kind=kind, columns=columns,
        )
        for kind, columns in aggregate_specs.items()
    ]
    if fmt == "all_epitopes":
        for (method, kind), columns in sorted(algorithm_columns.items()):
            if kind == "pMHC_affinity":
                continue
            frames.append(
                _prediction_frame(
                    base, source_df, method=method, kind=kind, columns=columns,
                )
            )
    return [frame for frame in frames if not frame.empty]


# =============================================================================
# Public entry point
# =============================================================================


def read_pvacseq(path, *, tag=None) -> TopiaryResult:
    """Read a pVACseq aggregated or all_epitopes TSV.

    Parameters
    ----------
    path : str or Path
        pVACseq TSV file.  Both ``*.all_epitopes.tsv`` and
        ``*.all_epitopes.aggregated.tsv`` flavors are auto-detected from
        column headers; MHC class (I vs II) is implicit in the allele
        column.
    tag : str, optional
        Source label for :class:`Metadata.sources`.  Defaults to a
        ``pvacseq-{format}:{filename}`` string.

    Returns
    -------
    TopiaryResult
        Long-form DataFrame with each prediction kind in a separate row per
        (peptide, allele), and
        ``Metadata.extra["pvacseq_format"]`` recording the file flavor.
        Compose multiple files with :func:`topiary.stack_results`.
    """
    path = Path(path)
    from .io import _is_gzip_file

    # Do not pass global na_values=["X"]: Chromosome=="X" is a valid
    # chromosome on X-linked variants (ATRX, KDM6A, STAG2, DDX3X, MAGEA*,
    # CTAG1B, ...). Numeric score, evidence, and expression columns already
    # coerce pVACseq's "X" sentinel to NaN via pd.to_numeric(..., errors="coerce").
    compression = "gzip" if _is_gzip_file(path) else "infer"
    df = pd.read_csv(path, sep="\t", compression=compression)
    fmt = detect_pvacseq_format(df.columns)
    if fmt is None:
        raise ValueError(
            f"Could not detect pVACseq format in {path.name}: expected an "
            "aggregated TSV (e.g. *.all_epitopes.aggregated.tsv) or an "
            f"all_epitopes TSV.  Got columns: {sorted(df.columns)[:8]}..."
        )

    algorithm_columns = {}
    if fmt == "aggregated":
        parsed = _parse_aggregated(df)
    else:
        algorithm_columns, unmapped_columns = _algorithm_columns(df)
        parsed = _parse_all_epitopes(
            df, algorithm_columns, unmapped_columns,
        )
    source_label = tag or f"pvacseq-{fmt}:{path.name}"
    out = _finalize(parsed, source=source_label)
    predictions = _prediction_frames(df, out, fmt, algorithm_columns)
    if predictions:
        out = pd.concat([out] + predictions, ignore_index=True)

    mhc_class = _summarize_mhc_class(out["allele"])
    meta = Metadata(form="long", sources=[source_label])
    meta.extra["pvacseq_format"] = fmt
    # kind_support has the same shape as TopiaryPredictor.kind_support so
    # downstream callers (e.g. vaxrank's evaluate_scores) can pass
    # `r.extra["kind_support"]` through without branching on loader source.
    meta.extra["kind_support"] = _build_kind_support(mhc_class, out)
    return TopiaryResult(out, meta)


# =============================================================================
# Per-algorithm melt helper
# =============================================================================

_ALGO_COL_RE = re.compile(
    r"^pvacseq_(?P<algo>[\w]+)_(?P<field>ic50|score|pct)_(?P<mtwt>mt|wt)$"
)


def melt_pvacseq_algorithms(result: TopiaryResult) -> TopiaryResult:
    """Expand per-algorithm columns into one row per (peptide, allele, algorithm).

    The all_epitopes flavor carries individual-algorithm scores as
    ``pvacseq_<algo>_{ic50,pct}_{mt,wt}`` columns (see :func:`read_pvacseq`).
    By default the DSL only sees the Median row
    (``prediction_method_name="pvacseq"``); after melting, each algorithm
    becomes a separate row with ``prediction_method_name=<algo>``, so
    expressions like ``Affinity['mhcflurry'].value`` reach it natively.

    The original aggregate and non-affinity prediction rows are preserved.
    Algorithms that don't have
    any non-null score for a given (peptide, allele) still get a row
    (with NaN value / percentile_rank); the caller can filter those out
    if undesired.

    Parameters
    ----------
    result : TopiaryResult
        A long-form result from :func:`read_pvacseq` (typically the
        all_epitopes flavor; aggregated TSVs only carry Median scores
        and round-trip unchanged).

    Returns
    -------
    TopiaryResult
        Same metadata, longer DataFrame.  ``Metadata.extra["kind_support"]``
        is extended to register each melted algorithm under the same
        ``mhc_class`` as ``"pvacseq"``.
    """
    df = result.df
    algos = sorted({
        m.group("algo")
        for m in (_ALGO_COL_RE.match(c) for c in df.columns)
        if m is not None
    })
    if not algos:
        return result

    # Only the aggregate affinity rows own the pvacseq_* IC50 annotations.
    # Presentation siblings copy those annotations for row context, but they
    # must not themselves be cloned into fake affinity-algorithm rows.
    aggregate_affinity = df[
        (df["kind"] == "pMHC_affinity")
        & (df["prediction_method_name"] == "pvacseq")
    ]
    if aggregate_affinity.empty:
        return result

    rows_per_algo = []
    for algo in algos:
        row = aggregate_affinity.copy()
        prediction_fields = [
            "value", "affinity", "score", "percentile_rank",
            "wt_value", "wt_affinity", "wt_score", "wt_percentile_rank",
        ]
        row[prediction_fields] = np.nan
        row["prediction_method_name"] = algo
        row["predictor_version"] = pd.NA
        mt_ic50 = f"pvacseq_{algo}_ic50_mt"
        mt_score = f"pvacseq_{algo}_score_mt"
        mt_pct = f"pvacseq_{algo}_pct_mt"
        wt_ic50 = f"pvacseq_{algo}_ic50_wt"
        wt_score = f"pvacseq_{algo}_score_wt"
        wt_pct = f"pvacseq_{algo}_pct_wt"
        if mt_ic50 in aggregate_affinity.columns:
            row["value"] = aggregate_affinity[mt_ic50]
            row["affinity"] = aggregate_affinity[mt_ic50]
            row["score"] = aggregate_affinity[mt_ic50]
        if mt_score in aggregate_affinity.columns:
            row["score"] = aggregate_affinity[mt_score]
        if mt_pct in aggregate_affinity.columns:
            row["percentile_rank"] = aggregate_affinity[mt_pct]
        if wt_ic50 in aggregate_affinity.columns:
            row["wt_value"] = aggregate_affinity[wt_ic50]
            row["wt_affinity"] = aggregate_affinity[wt_ic50]
            row["wt_score"] = aggregate_affinity[wt_ic50]
        if wt_score in aggregate_affinity.columns:
            row["wt_score"] = aggregate_affinity[wt_score]
        if wt_pct in aggregate_affinity.columns:
            row["wt_percentile_rank"] = aggregate_affinity[wt_pct]
        row["wt_prediction_method_name"] = algo
        row["wt_predictor_version"] = pd.NA
        rows_per_algo.append(row)

    combined = pd.concat([df] + rows_per_algo, ignore_index=True)

    # Preserve & extend kind_support so DSL evaluations of
    # `Affinity['<algo>'].value` find consistent metadata for each.
    new_kind_support = {
        method: {
            kind: dict(detail)
            for kind, detail in support.items()
        }
        for method, support in result.extra.get("kind_support", {}).items()
    }
    template = new_kind_support.get("pvacseq", {}).get("pMHC_affinity")
    if template is not None:
        for algo in algos:
            new_kind_support.setdefault(algo, {})["pMHC_affinity"] = dict(template)

    new_extra = dict(result.extra)
    new_extra["kind_support"] = new_kind_support
    new_extra["pvacseq_algorithms_melted"] = ",".join(algos)

    return TopiaryResult(
        combined,
        topiary_version=result.topiary_version,
        form=result.form,
        models=result.models,
        sources=result.sources,
        extra=new_extra,
    )


def _pvacseq_scalar(value):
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


def _pvacseq_int(value) -> int | None:
    scalar = _pvacseq_scalar(value)
    if scalar is None or isinstance(scalar, bool):
        return None
    try:
        return int(round(float(scalar)))
    except (TypeError, ValueError):
        return None


def _pvacseq_float(value) -> float | None:
    scalar = _pvacseq_scalar(value)
    if scalar is None or isinstance(scalar, bool):
        return None
    try:
        parsed = float(scalar)
    except (TypeError, ValueError):
        return None
    return parsed if pd.notna(parsed) else None


def _pvacseq_target_intervals(row: dict, peptide_len: int) -> list[tuple[int, int]] | None:
    raw_json = _pvacseq_scalar(row.get("mutation_intervals_in_peptide"))
    if isinstance(raw_json, str):
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            if not parsed:
                return []
            intervals = []
            for pair in parsed:
                if (
                    isinstance(pair, (list, tuple))
                    and len(pair) == 2
                    and not isinstance(pair[0], bool)
                    and not isinstance(pair[1], bool)
                    and isinstance(pair[0], int)
                    and isinstance(pair[1], int)
                    and 0 <= pair[0] <= pair[1] <= peptide_len
                ):
                    intervals.append((pair[0], pair[1]))
            if intervals:
                return intervals
    start = _pvacseq_int(row.get("mutation_start_in_peptide"))
    end = _pvacseq_int(row.get("mutation_end_in_peptide"))
    if start is not None and end is not None and 0 <= start <= end <= peptide_len:
        return [(start, end)]
    return None


def _pvacseq_target_intervals_key(
    intervals: list[tuple[int, int]] | tuple[tuple[int, int], ...] | None,
) -> tuple[tuple[int, int], ...] | None:
    if intervals is None:
        return None
    return tuple((int(start), int(end)) for start, end in intervals)


def _pvacseq_fragment_key_for_row(row: dict) -> tuple:
    peptide = _pvacseq_scalar(row.get("peptide"))
    peptide_str = peptide if isinstance(peptide, str) else ""
    wt_peptide = _pvacseq_scalar(row.get("wt_peptide"))
    wt_str = wt_peptide if isinstance(wt_peptide, str) else ""
    transcript_id = _pvacseq_scalar(row.get("transcript")) or _pvacseq_scalar(
        row.get("transcript_id")
    )
    src_name = _pvacseq_scalar(row.get("source_sequence_name"))
    variant = _pvacseq_scalar(row.get("variant"))
    gene = _pvacseq_scalar(row.get("gene"))
    intervals = (
        _pvacseq_target_intervals(row, len(peptide_str))
        if peptide_str
        else None
    )
    return (
        str(src_name) if src_name is not None else "",
        peptide_str,
        wt_str,
        str(variant) if variant is not None else "",
        str(gene) if gene is not None else "",
        str(transcript_id) if transcript_id is not None else "",
        _pvacseq_target_intervals_key(intervals),
    )


def fragments_from_pvacseq(
    source,
    *,
    tag: str | None = None,
    sample_name: str | None = None,
):
    """Extract :class:`~topiary.ProteinFragment` records from a pVACseq TSV or result.

    Deduplicates candidate peptide occurrences across alleles and prediction
    kinds so pVACseq outputs cohabit directly with native Isovar/Varcode
    ``ProteinFragment`` pipelines (re-scoring, ``SelfProteome`` nearest-self
    annotation, hybrid expression attachment, or Vaxrank handoff).

    Parameters
    ----------
    source : str, Path, or TopiaryResult
        Path to a pVACseq TSV (``all_epitopes.tsv`` or
        ``all_epitopes.aggregated.tsv``) or a :class:`TopiaryResult` from
        :func:`read_pvacseq`.
    tag : str, optional
        Source label passed to :func:`read_pvacseq` when *source* is a path.
    sample_name : str, optional
        Optional sample label applied to each returned fragment.

    Returns
    -------
    list of ProteinFragment
        One fragment per distinct reported pVACseq peptide occurrence.
    """
    from .protein_fragment import (
        APPROXIMATED,
        MEASURED,
        ProteinFragment,
        fragments_for_sample,
        make_fragment_id,
    )
    from .serialization import normalize_python_types

    result = (
        source
        if isinstance(source, TopiaryResult)
        else read_pvacseq(source, tag=tag)
    )
    df = result.long_df if result.form != "long" else result.df
    if df.empty or "peptide" not in df.columns:
        return []

    pvacseq_format = result.extra.get("pvacseq_format")
    skip_ann_cols = {
        "peptide",
        "peptide_offset",
        "peptide_length",
        "allele",
        "mhc_class",
        "kind",
        "score",
        "value",
        "affinity",
        "percentile_rank",
        "prediction_method_name",
        "predictor_version",
        "wt_peptide",
        "wt_peptide_length",
        "wt_value",
        "wt_affinity",
        "wt_score",
        "wt_percentile_rank",
        "wt_prediction_method_name",
        "wt_predictor_version",
        "contains_mutant_residues",
        "mutation_start_in_peptide",
        "mutation_end_in_peptide",
        "mutation_intervals_in_peptide",
        "source_type",
        "variant",
        "effect",
        "effect_type",
        "gene",
        "transcript",
        "transcript_id",
        "gene_expression",
        "transcript_expression",
        "n_rna_overlapping",
        "n_rna_alt",
        "n_rna_ref",
    }

    grouped_rows: dict[tuple, list[dict]] = {}
    for row in df.to_dict("records"):
        peptide = _pvacseq_scalar(row.get("peptide"))
        if not isinstance(peptide, str):
            continue
        key = _pvacseq_fragment_key_for_row(row)
        grouped_rows.setdefault(key, []).append(row)

    fragments: list[ProteinFragment] = []
    for key, rows in grouped_rows.items():
        first = rows[0]
        (
            src_name,
            peptide,
            wt_peptide,
            variant,
            gene,
            transcript_id,
            target_intervals_key,
        ) = key
        alleles = sorted({
            a
            for r in rows
            if isinstance((a := _pvacseq_scalar(r.get("allele"))), str)
        })
        target_intervals = (
            None if target_intervals_key is None else list(target_intervals_key)
        )

        n_overlap = _pvacseq_int(first.get("n_rna_overlapping"))
        n_alt = _pvacseq_int(first.get("n_rna_alt"))
        n_ref = _pvacseq_int(first.get("n_rna_ref"))
        provenance: dict[str, str] = {}
        if n_overlap is not None:
            provenance["n_rna_overlapping_reads"] = MEASURED
        if n_alt is not None:
            provenance["n_rna_alt_reads"] = APPROXIMATED
        if n_ref is not None:
            provenance["n_rna_ref_reads"] = APPROXIMATED

        gene_expr = _pvacseq_float(first.get("gene_expression"))
        tx_expr = _pvacseq_float(first.get("transcript_expression"))
        if gene_expr is not None:
            provenance["gene_expression"] = MEASURED
        if tx_expr is not None:
            provenance["transcript_expression"] = MEASURED

        effect = _pvacseq_scalar(first.get("hgvsp")) or _pvacseq_scalar(
            first.get("aa_change")
        )

        annotations: dict = {
            "external_format": "pvacseq",
            "sequence_source": PVACSEQ_EPITOPE,
        }
        if src_name:
            annotations["source_sequence_name"] = src_name
        if pvacseq_format is not None:
            annotations["pvacseq_format"] = str(pvacseq_format)
        if alleles:
            annotations["reported_alleles"] = alleles

        for col, raw_val in first.items():
            col_str = str(col)
            if col_str in skip_ann_cols or _ALGO_COL_RE.match(col_str):
                continue
            val = _pvacseq_scalar(raw_val)
            if val is not None:
                annotations[col_str] = normalize_python_types(val)

        id_prefix = src_name or variant or gene or "pvacseq"
        hash_payload = "|".join((
            peptide,
            wt_peptide,
            variant,
            gene,
            transcript_id,
            str(target_intervals),
        ))
        fragments.append(
            ProteinFragment(
                fragment_id=make_fragment_id(f"pvacseq:{id_prefix}", hash_payload),
                source_type=_pvacseq_scalar(first.get("source_type")),
                sequence=peptide,
                reference_sequence=wt_peptide or None,
                target_intervals=target_intervals,
                variant=variant or None,
                effect=effect if isinstance(effect, str) else None,
                effect_type=_pvacseq_scalar(first.get("effect_type")),
                gene=gene or None,
                transcript_id=transcript_id or None,
                gene_expression=gene_expr,
                transcript_expression=tx_expr,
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
