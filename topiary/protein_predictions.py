"""Validate protein-scan output before using its occurrence predictions."""

from numbers import Integral, Real
from itertools import repeat
import math
from collections.abc import Mapping
from typing import Any

from .alleles import canonical_allele_name
import pandas as pd

from .predictor import from_predictions
from .ranking import format_allele_set, is_stated, prediction_mhc_scope


MULTI_METHOD_OCCURRENCE_KINDS = frozenset({
    "antigen_processing",
    "proteasome_cleavage",
})


def annotate_protein_prediction_context(predictions, model):
    """Record the configured scanner window without inferring it from rows.

    Parameters
    ----------
    predictions : pandas.DataFrame
        Fresh output from this model's protein scanner. Existing explicit
        inference flags are retained. The input frame is not modified.
    model : predictor
        A producer exposing ``protein_input_flank_lengths()`` or ``protein_flank_lengths()`` and
        ``uses_flanking_sequences``. Legacy producers without that public
        declaration retain unknown limits; cached producers preserve their
        original row metadata instead of relabelling it.

    Returns
    -------
    pandas.DataFrame
        Rows with declared N/C window limits on flank-supplied predictions.
        A returned limit contradicting the configured producer raises
        ValueError. Explicit peptide-only rows carry no inference window.
        Empty frames retain the same declared metadata columns.
    """
    from .cached import _flank_flag, prediction_flank_limits

    frame = predictions.copy()
    from .protein_inputs import protein_scan_flank_lengths

    flank_api = callable(getattr(model, "protein_input_flank_lengths", None))
    supplied = getattr(model, "uses_flanking_sequences", None)
    if not flank_api and (not callable(getattr(model, "protein_flank_lengths", None)) or supplied is None):
        return frame
    limits = protein_scan_flank_lengths(model)
    if limits is None:
        raise ValueError("protein_flank_lengths must declare both window limits")
    columns = ("prediction_n_flank_limit", "prediction_c_flank_limit")
    if flank_api:
        supplied = any(limits)
        # Some scanners record extra residues on the unused side. Cache
        # identity describes exactly the input window consumed by the model.
        for side, limit in zip(("n_flank", "c_flank"), limits):
            if supplied and side in frame:
                frame[side] = frame[side].map(
                    lambda value: (value[-limit:] if side == "n_flank" and limit else value[:limit])
                    if isinstance(value, str) else value
                )
    flags = frame.get("prediction_flanks_supplied", pd.Series(None, index=frame.index, dtype=object)).map(_flank_flag)
    flags = flags.where(flags.notna(), bool(supplied))
    frame["prediction_flanks_supplied"] = pd.array(flags, dtype="boolean")
    values = []
    for flag, n_limit, c_limit in zip(
            frame.prediction_flanks_supplied,
            frame.get(columns[0], repeat(None, len(frame))),
            frame.get(columns[1], repeat(None, len(frame)))):
        expected = limits if flag else (None, None)
        recorded_limits = prediction_flank_limits(dict(zip(columns, (n_limit, c_limit))))
        for recorded, limit in zip(recorded_limits, expected):
            if recorded is not None and recorded != limit:
                raise ValueError("Returned protein flank limit differs from the configured scanner")
        values.append(expected)
    for index, column in enumerate(columns):
        frame[column] = pd.array([pair[index] for pair in values], dtype="Int64")
    return frame


def _protein_windows(sequences, peptide_lengths, windows=None):
    """Normalize scan geometry shared by validation, selection and cache lookup."""
    if not isinstance(sequences, Mapping) or any(
            not isinstance(name, str) or not name or not isinstance(sequence, str)
            for name, sequence in sequences.items()):
        raise ValueError("Protein inputs must map nonempty names to sequence strings")
    lengths = list(peptide_lengths)
    if any(isinstance(length, bool) or not isinstance(length, Integral) or length <= 0 for length in lengths):
        raise ValueError("Protein window lengths must be positive integers")
    if windows is None:
        return [(name, offset, length) for name, sequence in sequences.items()
                for length in dict.fromkeys(lengths) for offset in range(len(sequence) - length + 1)]
    selected = []
    for name, offset, length in windows:
        if (name not in sequences or isinstance(offset, bool) or not isinstance(offset, Integral)
                or int(offset) < 0 or isinstance(length, bool) or not isinstance(length, Integral)
                or length not in lengths or int(offset) + int(length) > len(sequences[name])):
            raise ValueError("Selected protein window has an invalid source, offset or length")
        selected.append((name, int(offset), int(length)))
    if len(set(selected)) != len(selected):
        raise ValueError("Selected protein windows must be unique")
    return selected


def validate_protein_predictions(predictions, sequences, model, *, peptide_lengths, windows=None):
    """Validate and normalize one configured model's protein-scan response.

    Parameters
    ----------
    predictions : pandas.DataFrame
        Scanner output with explicit source names and ``offset`` (or
        ``peptide_offset``), peptides, kinds, alleles and model provenance.
    sequences : mapping of str to str
        Original named proteins supplied to the scanner. Coordinates must
        identify the reported peptide exactly within one of these sequences.
    model : predictor
        Configured producer declaring ``kind_support()`` and ``alleles``.
        Missing inference flags and haplotype labels are filled from this
        explicit invocation, never from a different cached prediction.
    peptide_lengths : iterable of int
        Requested positive window lengths. Extra lengths emitted by a scanner
        are validated but excluded from the returned frame. Model configuration
        is not changed. Empty proteins or lengths with no windows require no rows.
    windows : iterable of tuple, optional
        Selected ``(source_name, offset, length)`` triples. When supplied,
        coverage is required only for these occurrences; extra occurrences at
        requested lengths are errors. Omit to validate the entire protein scan.

    Returns
    -------
    pandas.DataFrame
        Topiary long-form rows for the requested lengths. Every requested
        occurrence must have each declared kind and configured MHC scope exactly
        once per method. Repeated peptide sequences keep their own coordinates. Malformed,
        out-of-scope, duplicate or incomplete responses raise ValueError.
        Numerical/model-version cache consistency is checked by CachedPredictor
        before insertion; this function validates the producer's geometry and
        declared inference scope.
    """
    from .cached import _flank_flag, _flank_key, prediction_matches_protein_context

    lengths = list(peptide_lengths)
    selected_windows = _protein_windows(sequences, lengths, windows)
    if not callable(getattr(model, "kind_support", None)):
        raise TypeError("Protein fallback must declare kind_support")
    support = {str(getattr(kind, "value", kind)): spec for kind, spec in model.kind_support().items()}
    if not support or any(spec.get("mhc_dependence") not in {"none", "single_allele", "haplotype"}
                          for spec in support.values()):
        raise ValueError("Protein fallback must declare MHC dependence for every kind")
    alleles = sorted({canonical_allele_name(allele) for allele in getattr(model, "alleles", ())})
    if any(spec["mhc_dependence"] != "none" for spec in support.values()) and not alleles:
        raise ValueError("Protein fallback requires configured alleles")
    expected = set()
    for name, offset, length in selected_windows:
        for kind, spec in support.items():
            mode = spec["mhc_dependence"]
            for allele in alleles if mode == "single_allele" else [None]:
                expected.add((name, offset, length, kind,
                              prediction_mhc_scope(allele, dependence=mode, allele_set=alleles)))
    raw = pd.DataFrame(predictions).copy()
    if not raw.columns.is_unique:
        raise ValueError("Protein fallback columns must be unique")
    if raw.empty:
        if expected:
            raise ValueError("Protein fallback returned no predictions for requested windows")
        return from_predictions(raw)
    required = {"peptide", "source_sequence_name", "kind", "allele"}
    offset_column = "offset" if "offset" in raw else "peptide_offset"
    if required - set(raw) or offset_column not in raw:
        raise ValueError("Protein fallback requires explicit source, coordinate, peptide, kind and allele")

    # Vectorized / deduplicated raw coordinate validation without raw.to_dict("records") (#982).
    seq_upper = {name: seq.upper() for name, seq in sequences.items()}
    offsets_series = raw[offset_column]
    offsets_int: list[int]
    if pd.api.types.is_integer_dtype(offsets_series.dtype) and not pd.api.types.is_bool_dtype(offsets_series.dtype):
        if offsets_series.isna().any() or bool((offsets_series < 0).any()):
            raise ValueError("Protein fallback offsets must be nonnegative integers")
        offsets_int = [int(v) for v in offsets_series.tolist()]
    else:
        offsets_int = []
        for offset in offsets_series.tolist():
            if isinstance(offset, bool) or not isinstance(offset, Real):
                raise ValueError("Protein fallback offsets must be nonnegative integers")
            if isinstance(offset, Integral):
                offset_int = int(offset)
                if offset_int < 0:
                    raise ValueError("Protein fallback offsets must be nonnegative integers")
            else:
                offset_val = float(offset)
                if not math.isfinite(offset_val) or offset_val < 0 or not offset_val.is_integer():
                    raise ValueError("Protein fallback offsets must be nonnegative integers")
                offset_int = int(offset_val)
            offsets_int.append(offset_int)

    raw_peptides = raw["peptide"].tolist()
    raw_names = raw["source_sequence_name"].tolist()
    verified_coords: set[tuple[str, int, str]] = set()
    for name, offset_int, peptide in zip(raw_names, offsets_int, raw_peptides, strict=True):
        if not isinstance(peptide, str) or not peptide or not isinstance(name, str) or name not in seq_upper:
            raise ValueError("Protein fallback returned an unknown source or invalid peptide")
        coord_key = (name, offset_int, peptide)
        if coord_key not in verified_coords:
            if seq_upper[name][offset_int : offset_int + len(peptide)] != peptide.upper():
                raise ValueError("Protein fallback peptide does not match its source coordinate")
            verified_coords.add(coord_key)

    for column in ("peptide_length", "length"):
        if column not in raw.columns:
            continue
        col_s = raw[column]
        if pd.api.types.is_bool_dtype(col_s.dtype):
            raise ValueError("Protein fallback peptide length disagrees with its sequence")
        if pd.api.types.is_integer_dtype(col_s.dtype):
            if not col_s.eq(raw["peptide"].str.len()).all():
                raise ValueError("Protein fallback peptide length disagrees with its sequence")
        else:
            for val, pep in zip(col_s.tolist(), raw_peptides, strict=True):
                if isinstance(val, bool) or val != len(pep):
                    raise ValueError("Protein fallback peptide length disagrees with its sequence")

    frame = annotate_protein_prediction_context(from_predictions(raw), model)
    uniq_alleles = pd.unique(frame["allele"].to_numpy(copy=False))
    allele_map = {
        val: (canonical_allele_name(val) if is_stated(val) else "")
        for val in uniq_alleles
    }
    frame["allele"] = frame["allele"].map(allele_map)
    if frame["allele"].isna().any():
        frame["allele"] = frame["allele"].fillna("")

    if not frame["kind"].isin(support).all():
        raise ValueError("Protein fallback returned an undeclared prediction kind")
    kind_to_mode = {k: spec["mhc_dependence"] for k, spec in support.items()}
    mode_series = frame["kind"].map(kind_to_mode)
    if "prediction_mhc_dependence" in frame.columns:
        reported = frame["prediction_mhc_dependence"]
        if (reported.notna() & reported.ne(mode_series)).any():
            raise ValueError("Protein fallback returned a different MHC dependence")
    frame["prediction_mhc_dependence"] = mode_series

    allele_set_allowed = set(alleles)
    none_mask = mode_series.eq("none")
    if none_mask.any() and not frame.loc[none_mask, "allele"].eq("").all():
        raise ValueError("Protein fallback returned an allele outside its configured scope")
    single_mask = mode_series.eq("single_allele")
    if single_mask.any() and not frame.loc[single_mask, "allele"].isin(allele_set_allowed).all():
        raise ValueError("Protein fallback returned an allele outside its configured scope")
    hap_mask = mode_series.eq("haplotype")
    if hap_mask.any():
        if not frame.loc[hap_mask, "allele"].isin(allele_set_allowed | {""}).all():
            raise ValueError("Protein fallback returned an allele outside its configured scope")
        configured_hap = prediction_mhc_scope(None, dependence="haplotype", allele_set=alleles)
        formatted_alleles = format_allele_set(alleles)
        if "allele_set" in frame.columns:
            for raw_aset in pd.unique(frame.loc[hap_mask, "allele_set"].to_numpy(copy=False)):
                genotype = prediction_mhc_scope(None, dependence="haplotype", allele_set=raw_aset)
                if genotype is not None and genotype != configured_hap:
                    raise ValueError("Protein fallback returned a different genotype")
        else:
            frame["allele_set"] = ""
        frame.loc[hap_mask, "allele_set"] = formatted_alleles

    declared_flanks = getattr(model, "uses_flanking_sequences", None)
    default_flag = None if declared_flanks is None else bool(declared_flanks)
    if "prediction_flanks_supplied" in frame.columns:
        raw_flags = frame["prediction_flanks_supplied"].tolist()
        resolved_flags = [
            default_flag if (f := _flank_flag(v)) is None else f
            for v in raw_flags
        ]
    else:
        resolved_flags = [default_flag] * len(frame)
    frame["prediction_flanks_supplied"] = resolved_flags

    # Validate flank context on deduplicated (source, offset, peptide, flanks, flags, limits) tuples (#982).
    has_n_flank = "n_flank" in frame.columns
    has_c_flank = "c_flank" in frame.columns
    has_n_lim = "prediction_n_flank_limit" in frame.columns
    has_c_lim = "prediction_c_flank_limit" in frame.columns
    f_names = frame["source_sequence_name"].tolist()
    f_offsets = [int(v) for v in frame["peptide_offset"].tolist()]
    f_peps = frame["peptide"].tolist()
    f_n_flanks = frame["n_flank"].tolist() if has_n_flank else [None] * len(frame)
    f_c_flanks = frame["c_flank"].tolist() if has_c_flank else [None] * len(frame)
    f_n_lims = frame["prediction_n_flank_limit"].tolist() if has_n_lim else [None] * len(frame)
    f_c_lims = frame["prediction_c_flank_limit"].tolist() if has_c_lim else [None] * len(frame)

    checked_contexts: set[tuple[Any, ...]] = set()
    for name, offset_i, pep, nf, cf, flag, nlim, clim in zip(
        f_names, f_offsets, f_peps, f_n_flanks, f_c_flanks, resolved_flags, f_n_lims, f_c_lims, strict=True
    ):
        ctx_key = (
            name,
            offset_i,
            pep,
            nf if isinstance(nf, str) else (None if pd.api.types.is_scalar(nf) and pd.isna(nf) else (type(nf), nf)),
            cf if isinstance(cf, str) else (None if pd.api.types.is_scalar(cf) and pd.isna(cf) else (type(cf), cf)),
            flag,
            None if (nlim is None or pd.isna(nlim)) else int(nlim),
            None if (clim is None or pd.isna(clim)) else int(clim),
        )
        if ctx_key in checked_contexts:
            continue
        sequence = sequences[name]
        for column, value in (("n_flank", nf), ("c_flank", cf)):
            if flag and not isinstance(value, str):
                raise ValueError("Protein fallback must report both supplied inference flanks")
            if is_stated(value) and not isinstance(value, str):
                raise ValueError("Protein fallback flanks must be strings")
            flank = _flank_key(value)
            observed = (
                sequence[max(0, offset_i - len(flank)) : offset_i]
                if column == "n_flank"
                else sequence[offset_i + len(pep) : offset_i + len(pep) + len(flank)]
            )
            if flank and observed.upper() != flank:
                raise ValueError("Protein fallback returned flank context from another occurrence")
        probe = {
            "peptide": pep,
            "n_flank": nf,
            "c_flank": cf,
            "prediction_flanks_supplied": flag,
            "prediction_n_flank_limit": nlim,
            "prediction_c_flank_limit": clim,
        }
        if not prediction_matches_protein_context(probe, sequence, offset_i):
            raise ValueError("Protein fallback inference context does not match the occurrence")
        checked_contexts.add(ctx_key)

    lengths_set = set(lengths)
    keep_len = frame["peptide_length"].isin(lengths_set)
    filtered = frame.loc[keep_len].reset_index(drop=True)

    actual: set[tuple[Any, ...]] = set()
    measurements: set[tuple[Any, ...]] = set()
    k_names = filtered["source_sequence_name"].tolist()
    k_offsets = [int(v) for v in filtered["peptide_offset"].tolist()]
    k_lens = [int(v) for v in filtered["peptide_length"].tolist()]
    k_kinds = filtered["kind"].tolist()
    k_modes = filtered["prediction_mhc_dependence"].tolist()
    k_alleles = filtered["allele"].tolist()
    k_asets = filtered["allele_set"].tolist() if "allele_set" in filtered.columns else [None] * len(filtered)
    k_methods = (
        filtered["prediction_method_name"].tolist()
        if "prediction_method_name" in filtered.columns
        else [None] * len(filtered)
    )
    for name, offset_i, pep_len, kind, mode, allele, aset, method in zip(
        k_names, k_offsets, k_lens, k_kinds, k_modes, k_alleles, k_asets, k_methods, strict=True
    ):
        scope = prediction_mhc_scope(allele, dependence=mode, allele_set=aset)
        key = (name, offset_i, pep_len, kind, scope)
        eff_method = method if kind in MULTI_METHOD_OCCURRENCE_KINDS else None
        measurement = (key, eff_method if is_stated(eff_method) else None)
        if measurement in measurements:
            raise ValueError("Protein fallback returned duplicate occurrence predictions")
        measurements.add(measurement)
        actual.add(key)

    if actual != expected:
        raise ValueError(f"Protein fallback lacks complete kind/allele/occurrence coverage ({len(expected - actual)} missing)")

    # Match pd.DataFrame(records) dtype inference on object-dtype measurement
    # columns carrying mixed None + numeric values (e.g. ERAMER boundary rows
    # with None score alongside float scores).
    for col in ("score", "value", "affinity", "percentile_rank"):
        if col not in filtered.columns or filtered[col].dtype != object:
            continue
        non_null = [v for v in filtered[col].tolist() if v is not None and not (pd.api.types.is_scalar(v) and pd.isna(v))]
        if non_null and all(isinstance(v, Real) and not isinstance(v, bool) for v in non_null):
            filtered[col] = pd.to_numeric(filtered[col], errors="raise").astype("float64")

    out_cols = list(dict.fromkeys([
        *filtered.columns,
        "prediction_mhc_dependence",
        "prediction_flanks_supplied",
        "allele_set",
        "prediction_n_flank_limit",
        "prediction_c_flank_limit",
    ]))
    return filtered.reindex(columns=out_cols)
