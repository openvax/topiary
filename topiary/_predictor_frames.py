# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Internal effect-to-fragment, expression-join, and prediction-frame helpers."""

import logging
from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd
from mhctools.pred import COLUMNS as _PRED_COLUMNS

from .evidence import VARCODE_TRANSLATION
from .protein_fragment import ProteinFragment
from .ranking import ALLELE_SET_COLUMN, format_allele_set, is_stated, kind_value
from .sequence_helpers import peptide_mutation_interval


_JOIN_COLUMNS = {
    "gene": "gene_id",
    "transcript": "transcript_id",
    "variant": "variant",
}

# Annotation keys used to plumb per-effect bookkeeping through
# _build_fragment_rows so the legacy variant path can rebase
# peptide_offset and derive mutation_start/end_in_peptide.  Leading
# underscore marks them as implementation detail — they're stripped
# from the returned DataFrame.
_SUBSEQ_OFFSET_KEY = "_subsequence_offset"
# Which record (observation) a fragment prediction row belongs to, while
# fragment-derived columns are being attached.
_RECORD_COLUMN = "_fragment_record"
_MUTATION_START_KEY = "_mutation_start_in_protein"
_MUTATION_END_KEY = "_mutation_end_in_protein"

# Effect-class -> source_type mapping.  Unlisted classes fall through
# to ``variant:<classname_lowered>`` — source_type is documented as
# free-form, so producers / downstream tools can always read the raw
# class name when they need more resolution.
_EFFECT_SOURCE_TYPES = {
    "Substitution": "variant:snv",       # collapses to indel if span > 1
    "ComplexSubstitution": "variant:indel",
    "HaplotypeEffect": "variant:haplotype",
    "Insertion": "variant:indel",
    "Deletion": "variant:indel",
    "FrameShift": "variant:frameshift",
    "FrameShiftTruncation": "variant:frameshift",
    "PrematureStop": "variant:stop_gain",
    "StopLoss": "variant:stop_loss",
    "StartLoss": "variant:start_loss",
    "ExonLoss": "variant:exon_loss",
    "AlternateStartCodon": "variant:alternate_start",
}


def _effect_modifies_protein(effect) -> bool | None:
    """Whether *effect* changes protein sequence, working around varcode#821 on HaplotypeEffect."""
    from varcode.effects.effect_classes import HaplotypeEffect

    if isinstance(effect, HaplotypeEffect):
        mutant = getattr(effect, "mutant_protein_sequence", None)
        original = getattr(effect, "original_protein_sequence", None)
        if mutant is not None and original is not None:
            return bool(mutant != original)
        return None
    return getattr(effect, "modifies_protein_sequence", None)


def _effect_protein_interval(effect) -> tuple[int, int] | None:
    """Return ``(start, end)`` mutated protein offsets, supporting HaplotypeEffect."""
    mut_start = getattr(effect, "aa_mutation_start_offset", None)
    mut_end = getattr(effect, "aa_mutation_end_offset", None)
    if mut_start is not None and mut_end is not None:
        return int(mut_start), int(mut_end)
    interval = getattr(effect, "altered_protein_interval", None)
    if (
        isinstance(interval, tuple)
        and len(interval) == 2
        and interval[0] is not None
        and interval[1] is not None
    ):
        return int(interval[0]), int(interval[1])
    # Workaround for openvax/varcode#821: HaplotypeEffect leaves
    # modifies_protein_sequence=False so altered_protein_interval returns None
    # even when mutant_protein_sequence differs from original_protein_sequence.
    from varcode.effects.effect_classes import HaplotypeEffect

    if isinstance(effect, HaplotypeEffect):
        mutant = getattr(effect, "mutant_protein_sequence", None)
        original = getattr(effect, "original_protein_sequence", None)
        if isinstance(mutant, str) and isinstance(original, str) and mutant != original:
            prefix = 0
            limit = min(len(mutant), len(original))
            while prefix < limit and mutant[prefix] == original[prefix]:
                prefix += 1
            suffix = 0
            while (
                suffix < limit - prefix
                and mutant[len(mutant) - 1 - suffix] == original[len(original) - 1 - suffix]
            ):
                suffix += 1
            return prefix, len(mutant) - suffix
    return None


def _clip_aligned_window(
    protein: str | None,
    expected_length: int,
    seq_start: int,
    seq_end: int,
) -> str | None:
    """Slice a 1:1 aligned comparator window, clipping at its own stop codon."""
    if not protein or len(protein) != expected_length:
        return None
    subseq = protein[seq_start:seq_end]
    stop = subseq.find("*")
    if stop >= 0:
        return subseq[:stop] or None
    return subseq


def _changed_subsequence_intervals(
    subsequence: str,
    baseline: str,
) -> list[tuple[int, int]]:
    """Maximal half-open intervals where equal-length *subsequence* differs from *baseline*."""
    intervals: list[tuple[int, int]] = []
    start: int | None = None
    for idx, (aa_mut, aa_ref) in enumerate(zip(subsequence, baseline)):
        if aa_mut != aa_ref:
            if start is None:
                start = idx
        elif start is not None:
            intervals.append((start, idx))
            start = None
    if start is not None:
        intervals.append((start, len(subsequence)))
    return intervals

#: mhctools' own row vocabulary, so an empty result still has the
#: right shape without topiary restating the columns.
_MHCTOOLS_COLUMNS = _PRED_COLUMNS


def _transcript_expression_dict_from_data(expression_data):
    """Extract a transcript_id -> expression dict from new-style expression data.

    Uses the first transcript-level source's first value column.
    Returns None if no transcript expression data is available.
    """
    transcript_sources = expression_data.get("transcript", [])
    if not transcript_sources:
        return None
    _name_prefix, id_col, df = transcript_sources[0]
    value_cols = [c for c in df.columns if c != id_col]
    if not value_cols:
        return None
    return dict(zip(df[id_col], df[value_cols[0]]))


def _attach_expression_data(df, expression_data):
    """Join expression DataFrames onto prediction DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Prediction DataFrame with gene_id/transcript_id/variant columns.
    expression_data : dict
        Keys: 'gene', 'transcript', 'variant'. Values: list of
        (name_prefix, id_col, DataFrame) tuples from expression_data_from_args.
    """
    for level, join_col in _JOIN_COLUMNS.items():
        for name_prefix, id_col, expr_df in expression_data.get(level, []):
            if join_col not in df.columns:
                logging.warning(
                    "Cannot join %s-level expression: column %r not in "
                    "predictions (available: %s)",
                    level, join_col, sorted(df.columns.tolist()),
                )
                continue
            # Rename ID column in expression data to match the join column
            merge_df = expr_df.rename(columns={id_col: join_col})
            # Aggregate duplicate join keys — sum numeric columns so that
            # e.g. multiple transcripts per gene have their TPM summed.
            if merge_df[join_col].duplicated().any():
                n_dupes = merge_df[join_col].duplicated().sum()
                logging.warning(
                    "%s-level expression (%s) has %d duplicate %s values; "
                    "summing numeric columns per %s",
                    level, name_prefix or "unnamed", n_dupes,
                    join_col, join_col,
                )
                numeric_cols = merge_df.select_dtypes(include="number").columns
                agg = {c: "sum" for c in numeric_cols}
                non_numeric = [
                    c for c in merge_df.columns
                    if c != join_col and c not in numeric_cols
                ]
                for c in non_numeric:
                    agg[c] = "first"
                merge_df = merge_df.groupby(join_col, sort=False).agg(agg).reset_index()
            # Prefix value columns with name_prefix if provided.
            # Column names are lowercased so that e.g. Salmon's "TPM"
            # becomes "gene_tpm", matching the documented ranking syntax.
            if name_prefix:
                for col in merge_df.columns:
                    if col != join_col:
                        col_lower = col.lower()
                        if col_lower.startswith(name_prefix):
                            new_name = col_lower
                        else:
                            new_name = f"{name_prefix}_{col_lower}"
                        merge_df = merge_df.rename(columns={col: new_name})
            # Left join — keep all prediction rows, fill missing with NaN
            n_before = len(df)
            df = df.merge(merge_df, on=join_col, how="left")
            n_matched = df[merge_df.columns[-1]].notna().sum()
            logging.info(
                "Joined %s-level expression (%s): %d/%d rows matched",
                level, name_prefix or "unnamed", n_matched, n_before,
            )
    return df


def _source_type_from_effect(effect, mutation_span):
    """Pick a source_type string for *effect*.  Aligns with the
    vocabulary documented in ``docs/fragments.md``; unknown effect
    classes fall back to ``variant:<lowered_classname>`` so any future
    varcode effect type remains representable without a Topiary change.
    """
    cls = type(effect).__name__
    # Multi-residue Substitution / ComplexSubstitution -> indel per docs
    # (single-residue Substitution stays SNV).
    if cls == "Substitution" and mutation_span != 1:
        return "variant:indel"
    if cls in _EFFECT_SOURCE_TYPES:
        return _EFFECT_SOURCE_TYPES[cls]
    return f"variant:{cls.lower()}"


def fragment_from_effect(
    effect,
    padding_around_mutation,
    gene_expression=None,
    transcript_expression=None,
):
    """Build a :class:`ProteinFragment` from one varcode variant effect.

    This is the varcode arm of the multi-source fragment story: the same
    :class:`ProteinFragment` a LENS or pVACseq reader produces, built
    instead from a translated variant effect. A caller doing its own
    variant annotation can use it directly rather than reimplementing
    the windowing and the reference-alignment rule below.

    Parameters
    ----------
    effect : varcode effect
        Any effect exposing ``mutant_protein_sequence``,
        ``aa_mutation_start_offset`` / ``aa_mutation_end_offset``, and
        the usual gene/transcript attributes.
    padding_around_mutation : int
        Residues to keep on each side of the mutated span. The window is
        clipped at the protein's start and at its first stop codon, so a
        mutation near either end yields a shorter fragment rather than a
        padded one.
    gene_expression, transcript_expression : float, optional
        Expression evidence to carry onto the fragment. Left ``None``
        when the caller has none — which is not the same as zero; see
        :class:`~topiary.ProteinFragment`.

    Returns
    -------
    ProteinFragment or None
        ``None`` when the effect has no mutant protein sequence at all
        (silent, non-coding, or untranslatable). That is an absence, not
        an error: a variant with nothing to present is a normal input.

    Notes
    -----
    ``target_intervals`` comes from the effect's own reported mutation
    interval, which is what makes ``contains_mutant_residues`` agree
    with varcode exactly rather than approximately.

    ``reference_sequence`` is populated **only** when the pre- and
    post-mutation proteins are the same length, i.e. when they align
    1:1. An indel or frameshift shifts every downstream residue, so the
    window sliced at the same offsets would not be the matching
    reference — it would be a different piece of protein presented as a
    comparator. Leaving it ``None`` there is the same restriction
    ``wt_peptide`` applies, for the same reason.
    """
    if padding_around_mutation < 0:
        raise ValueError(
            f"padding_around_mutation is a count of residues to keep on "
            f"each side, so it cannot be negative; got "
            f"{padding_around_mutation}."
        )

    protein_seq = effect.mutant_protein_sequence
    if not protein_seq:
        return None

    interval = _effect_protein_interval(effect)
    if interval is None:
        # Several varcode classes expose a mutant protein while leaving
        # the offsets at their class-level None (e.g. ExonicSpliceSite or
        # unresolved haplotypes). An unguarded subtraction gives a TypeError
        # naming neither the effect nor the attribute.
        raise ValueError(
            f"{type(effect).__name__} has a mutant protein sequence but "
            f"no aa_mutation_start_offset/aa_mutation_end_offset, so the "
            f"mutated span cannot be located within it. Build the "
            f"fragment directly with ProteinFragment.from_variant if you "
            f"know the offsets."
        )
    mut_start, mut_end = interval

    first_stop = protein_seq.find("*")
    if first_stop < 0:
        first_stop = len(protein_seq)

    # Clamp the mutated span into the translated region before padding.
    # A stop codon upstream of the reported mutation would otherwise
    # give seq_end < seq_start — an empty sequence carrying a target
    # interval that points outside it, which reads as a fragment whose
    # every peptide is novel.
    # Clamp for the *window* only. The annotations below record what the
    # effect reported, because _add_legacy_mutation_columns rebases
    # peptide offsets to absolute protein coordinates with them.
    window_start = min(mut_start, first_stop)
    window_end = min(mut_end, first_stop)
    seq_start = max(0, window_start - padding_around_mutation)
    seq_end = max(
        seq_start, min(first_stop, window_end + padding_around_mutation)
    )
    subsequence = protein_seq[seq_start:seq_end]
    if not subsequence:
        # Nothing survives the stop clip; there is no fragment to make.
        return None

    # Comparator baselines are populated only when pre- and post-mutation
    # proteins align 1:1. On germline-aware effects, original_protein_sequence
    # carries the patient's germline baseline while transcript.protein_sequence
    # holds the canonical reference, so we preserve both cleanly.
    original_protein = getattr(effect, "original_protein_sequence", None)
    baseline_subseq = _clip_aligned_window(
        original_protein, len(protein_seq), seq_start, seq_end
    )
    transcript = getattr(effect, "transcript", None)
    canonical_ref = getattr(transcript, "protein_sequence", None)
    if (
        isinstance(original_protein, str)
        and isinstance(canonical_ref, str)
        and original_protein != canonical_ref
    ):
        germline_subseq = baseline_subseq
        reference_subseq = _clip_aligned_window(
            canonical_ref, len(protein_seq), seq_start, seq_end
        )
    else:
        germline_subseq = None
        reference_subseq = baseline_subseq

    raw_phased_variants = getattr(effect, "variants", None)
    phased_variants: tuple = (
        tuple(raw_phased_variants)
        if isinstance(raw_phased_variants, (tuple, list)) and len(raw_phased_variants) > 1
        else ()
    )
    is_joint_haplotype = bool(phased_variants)
    target_intervals: list[tuple[int, int]] | None = None
    if (
        is_joint_haplotype
        and baseline_subseq is not None
        and len(baseline_subseq) == len(subsequence)
    ):
        diff_intervals = _changed_subsequence_intervals(subsequence, baseline_subseq)
        if diff_intervals:
            target_intervals = diff_intervals

    variant_label: str | None
    if is_joint_haplotype:
        variant_label = ";".join(
            getattr(v, "short_description", str(v)) for v in phased_variants
        )
    else:
        variant_label = getattr(effect.variant, "short_description", None)

    annotations: dict = {
        _SUBSEQ_OFFSET_KEY: seq_start,
        _MUTATION_START_KEY: mut_start,
        _MUTATION_END_KEY: mut_end,
        # A genomic coordinate can carry variant-level expression and
        # read evidence; a named protein change cannot. Keep that
        # distinction on every output row and make it available to the
        # ranking DSL before filtering.
        "mutation_input": (
            "genomic_variant" if (effect.variant is not None or is_joint_haplotype)
            else "protein_change"
        ),
        # Translated from the reference, not assembled from reads:
        # this sequence carries the reference everywhere except the
        # variant itself, which is the difference a consumer
        # auditing a ranking needs to see.
        "sequence_source": VARCODE_TRANSLATION,
    }
    if is_joint_haplotype:
        annotations["phased_variants"] = [
            getattr(v, "short_description", str(v)) for v in phased_variants
        ]
        phase_source = getattr(effect, "phase_source", None)
        if phase_source:
            annotations["phase_source"] = str(phase_source)
    source_variants = getattr(getattr(effect, "variant", None), "source_variants", None)
    if source_variants:
        annotations["source_variants"] = [
            getattr(v, "short_description", str(v)) for v in source_variants
        ]

    return ProteinFragment.from_variant(
        sequence=subsequence,
        reference_sequence=reference_subseq,
        germline_sequence=germline_subseq,
        mutation_start=window_start - seq_start,
        mutation_end=min(window_end, seq_end) - seq_start,
        target_intervals=target_intervals,
        # varcode FrameShift sets aa_mutation_end_offset == len(mutant_protein_sequence),
        # so inframe=True yields the correct target_intervals for frameshifts too.
        inframe=True,
        source_type=_source_type_from_effect(effect, mut_end - mut_start),
        # A protein change named directly (--protein-change EGFR T790M) has
        # no genomic variant behind it, so the column stays empty rather
        # than inventing a coordinate.
        variant=variant_label,
        effect=effect.short_description,
        effect_type=type(effect).__name__,
        gene=effect.gene_name,
        gene_id=effect.gene_id,
        transcript_id=effect.transcript_id,
        transcript_name=effect.transcript_name,
        gene_expression=gene_expression,
        transcript_expression=transcript_expression,
        annotations=annotations,
    )


def _add_legacy_mutation_columns(df, fragments):
    """Rebase peptide_offset to absolute protein coords and derive
    ``mutation_start_in_peptide`` / ``mutation_end_in_peptide`` for the
    legacy ``predict_from_mutation_effects`` column contract.

    Expects prediction rows whose fragments were built by
    :func:`fragment_from_effect` (carries the needed offsets in
    ``annotations``).
    """
    df = df.copy()

    # Vectorized rebase: Series-map fragment_id -> offset, then add.
    def _ann(key):
        lookup = {
            f.fragment_id: f.annotations.get(key) for f in fragments
        }
        return df["fragment_id"].map(lookup)

    df["peptide_offset"] = (
        df["peptide_offset"].astype(int) + _ann(_SUBSEQ_OFFSET_KEY).fillna(0).astype(int)
    )

    mut_start = _ann(_MUTATION_START_KEY)
    mut_end = _ann(_MUTATION_END_KEY)
    peptide_start = df["peptide_offset"].astype(int)
    peptide_length = df["peptide_length"].astype(int)
    peptide_end = peptide_start + peptide_length

    overlaps = (
        mut_start.notna()
        & mut_end.notna()
        & (peptide_start < mut_end)
        & (peptide_end > mut_start)
    )

    def _interval(row):
        if not row["_overlap"]:
            return (None, None)
        return peptide_mutation_interval(
            peptide_start_in_protein=int(row["peptide_offset"]),
            peptide_length=int(row["peptide_length"]),
            mutation_start_in_protein=int(row["_mut_start"]),
            mutation_end_in_protein=int(row["_mut_end"]),
        )

    tmp = df.assign(_overlap=overlaps, _mut_start=mut_start, _mut_end=mut_end)
    intervals = tmp.apply(_interval, axis=1, result_type="expand")
    df["mutation_start_in_peptide"] = intervals[0]
    df["mutation_end_in_peptide"] = intervals[1]
    return df


def _reject_conflicting_offset_columns(df):
    """Refuse a frame that states the peptide's coordinate twice.

    ``offset`` is mhctools' name for it and ``peptide_offset`` topiary's,
    so :func:`_normalize_prediction_frame` renames the first to the
    second.  When a producer emits both, that rename lands on a column
    that already exists and pandas keeps them both: the frame comes out
    with two columns named ``peptide_offset``, and ``frame[key]`` returns
    a DataFrame where every consumer expects a Series.  The failure then
    surfaces far away as ``'DataFrame' object has no attribute 'dtype'``,
    which says nothing about the producer that caused it.

    Neither column can be preferred here.  They disagree exactly when a
    cached prediction has been rebound to a new occurrence, and the frame
    alone does not say which of the two coordinates describes the protein
    the caller asked about — so this reports the contract violation
    instead of guessing at one and silently mislabelling the rows.
    """
    if "offset" not in df.columns or "peptide_offset" not in df.columns:
        return
    raise ValueError(
        "Prediction frame states the peptide coordinate twice: it has "
        "both 'offset' (mhctools' name) and 'peptide_offset' (topiary's), "
        "which would rename onto each other and leave two columns of the "
        "same name.  A producer must emit exactly one coordinate, "
        "describing the occurrence it was asked about."
    )


def _normalize_prediction_frame(df):
    """Put an mhctools prediction frame into topiary's long form.

    Renames to topiary's column vocabulary, fills the context columns a
    producer may not have set, derives ``peptide_length``, and backfills
    ``affinity`` for affinity rows.  The single definition of what the
    long form is, shared by the predictor and :func:`from_predictions`.
    """
    _reject_conflicting_offset_columns(df)
    if "predictor_name" in df.columns and "prediction_method_name" in df.columns:
        left, right = df["predictor_name"], df["prediction_method_name"]
        equal = left.eq(right).fillna(False) | (left.isna() & right.isna())
        if not equal.all():
            raise ValueError("Prediction frame has conflicting model-name aliases")
        df = df.drop(columns="predictor_name")
    df = df.rename(columns={
        "offset": "peptide_offset",
        "predictor_name": "prediction_method_name",
    }).copy()
    if "source_sequence_name" not in df.columns:
        df["source_sequence_name"] = None
    if "peptide_offset" not in df.columns:
        df["peptide_offset"] = 0
    if df.empty:
        # No rows to derive from, but the shape still has to be topiary's
        # — a caller that got mhctools' column names back from an empty
        # result would break on the frame, not on the emptiness.
        for column in ("peptide_length", "affinity"):
            if column not in df.columns:
                df[column] = pd.Series(dtype=float)
        return df
    df["peptide_length"] = df["peptide"].str.len()
    if "affinity" not in df.columns:
        df["affinity"] = np.where(
            df["kind"] == "pMHC_affinity", df["value"], np.nan
        )
    if "peptide_input" in df.columns and df["peptide_input"].notna().any():
        from .cached import peptide_inference_identity

        derived = [
            peptide_inference_identity(val)
            if val is not None and not (pd.api.types.is_scalar(val) and pd.isna(val))
            else None
            for val in df["peptide_input"].tolist()
        ]
        if "peptide_inference_identity" in df.columns:
            for existing, expected in zip(df["peptide_inference_identity"].tolist(), derived):
                if is_stated(existing) and expected is not None and str(existing).strip() != expected:
                    raise ValueError(
                        "Prediction frame has peptide_inference_identity disagreeing with peptide_input"
                    )
            df["peptide_inference_identity"] = [
                expected if expected is not None else (
                    str(existing).strip() if is_stated(existing) else None
                )
                for existing, expected in zip(df["peptide_inference_identity"].tolist(), derived)
            ]
        else:
            df["peptide_inference_identity"] = derived
    return df


def from_predictions(predictions, *, sample_name="", allele_set=None,
                     extra_columns=None):
    """Build topiary's long-form frame from mhctools predictions.

    For callers holding ``mhctools.Prediction`` objects — a report
    reader, a cache, anything that didn't run a
    :class:`TopiaryPredictor` end to end — rather than hand-writing the
    schema.  A hand-written builder is a copy of topiary's long form
    that topiary can't see and can't migrate: a column added here (
    ``allele_set``, say) silently never reaches it.

    Parameters
    ----------
    predictions : iterable of mhctools.Prediction, or DataFrame
        Predictions, or a frame already in mhctools' row shape (what
        ``predict_dataframe()`` returns).
    sample_name : str
        Written to every row.  Blank is normal for a single-sample run
        and is not treated as identity.
    allele_set : sequence, dict, or callable, optional
        The genotype a prediction was scored against, for kinds where
        that is the subject rather than the single ``allele`` on the row
        (see ``allele_set`` in the docs).  Three forms:

        - a **sequence** of allele names — applies to every row;
        - a ``{kind: alleles}`` **mapping** — applies per kind, for a
          mixed list of per-allele and genotype-level predictions;
        - a **callable** taking one prediction (or one row, for a
          DataFrame input) and returning its alleles, or ``None`` —
          for a frame where different predictions were scored against
          different genotypes.

        All three declare *what a prediction was scored against*. None
        of them withholds a peptide-level score from an allele: that
        score projects to every allele group present, so naming a subset
        here does not restrict it. Attribution — crediting a
        peptide-level score to some alleles and not others — is a
        separate decision topiary does not make for you.
    extra_columns : dict, optional
        Columns to write alongside the schema, as ``{name: value}``.
        A scalar fills the column; a sequence is taken positionally,
        one entry per prediction, and must match the input's length.

        This is for identity a prediction doesn't carry: a provenance
        key the consumer groups by, or an offset that belongs to the
        candidate a peptide came from rather than to the prediction
        object.  Without it a caller with its own group identity would
        still be hand-writing the frame, which is what this function
        exists to stop.

    Returns
    -------
    pandas.DataFrame
        Long form: one row per prediction, **in input order**, ready for
        the ranking DSL and for :func:`topiary.to_csv`.  The 1:1 order
        is part of the contract, so positional data lines up.
    """
    if isinstance(predictions, pd.DataFrame):
        sources = [row for _, row in predictions.iterrows()]
        raw = predictions.copy().reset_index(drop=True)
    else:
        sources = list(predictions)
        rows = [p.to_row(sample_name) for p in sources]
        if not rows:
            empty = _normalize_prediction_frame(
                pd.DataFrame(columns=list(_MHCTOOLS_COLUMNS))
            )
            return _attach_extra_columns(empty, extra_columns, sources)
        raw = pd.DataFrame(rows)

    df = _normalize_prediction_frame(raw)
    df = _attach_extra_columns(df, extra_columns, sources)
    if df.empty or allele_set is None:
        return df
    return _attach_allele_sets(df, allele_set, sources)


def _attach_extra_columns(df, extra_columns, sources):
    """Write caller-supplied columns, scalars or one value per prediction."""
    if not extra_columns:
        return df
    df = df.copy()
    for name, value in extra_columns.items():
        if isinstance(value, str) or not isinstance(value, Iterable):
            df[name] = value
            continue
        values = list(value)
        if len(values) != len(sources):
            raise ValueError(
                f"extra_columns[{name!r}] has {len(values)} values for "
                f"{len(sources)} prediction(s). A sequence is positional — "
                f"one value per prediction, in input order — so the lengths "
                f"have to match. Pass a scalar to fill the column instead."
            )
        df[name] = values
    return df


def _attach_allele_sets(df, allele_set, sources):
    """Write ``allele_set``: per row, per kind, or one set for the frame."""
    df = df.copy()
    if ALLELE_SET_COLUMN not in df.columns:
        df[ALLELE_SET_COLUMN] = ""
    if callable(allele_set):
        df[ALLELE_SET_COLUMN] = [
            format_allele_set(allele_set(source) or ()) for source in sources
        ]
    elif isinstance(allele_set, Mapping):
        for kind, alleles in allele_set.items():
            resolved_kind = kind_value(kind)
            formatted = format_allele_set(alleles)
            df.loc[df["kind"] == resolved_kind, ALLELE_SET_COLUMN] = formatted
    else:
        df[ALLELE_SET_COLUMN] = format_allele_set(allele_set)
    return df
