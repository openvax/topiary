"""Shared input policy for protein scans, independent of antigen category."""

import warnings
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from ._predictor_specs import model_scan_peptide_lengths


class ProteinInputWarning(UserWarning):
    """Protein scan inputs containing X were excluded by the input policy."""


def filter_protein_sequences(named_sequences, *, allow_x=False):
    """Select complete scan inputs under Topiary's unknown-residue policy.

    Parameters
    ----------
    named_sequences : mapping
        Source names to protein sequences. Empty mappings return an empty dict.
    allow_x : bool, default False
        Pass through proteins containing ``X`` (including lowercase ``x``).
        Otherwise exclude those entire proteins, including their clean windows,
        and emit one :class:`ProteinInputWarning` with a count and example names.

    Returns
    -------
    dict
        Selected inputs in their original order. Names, sequences and the input
        mapping are not modified. Other residues are left to the producer.
        This selects inputs, not predictions: it neither probes model support
        nor relaxes cache coverage for the inputs that remain.

    Notes
    -----
    Excluding whole inputs preserves coordinates and flank context; trimming
    around X or substituting residues would describe a different model input.
    The policy applies to the supplied scan sequences, which may already be
    extracted regions or variant fragments rather than full-length proteins.
    """
    selected, excluded = {}, []
    for name, sequence in named_sequences.items():
        if not allow_x and "X" in sequence.upper():
            excluded.append(name)
        else:
            selected[name] = sequence
    if excluded:
        warnings.warn(
            f"Skipped {len(excluded)} protein scan input(s) containing X, including all their windows; "
            f"example source names: {excluded[:3]!r}. "
            'Use protein_x_policy="windows" / --protein-x-policy windows to score X-free windows.',
            ProteinInputWarning,
            stacklevel=2,
        )
    return selected


def protein_scan_flank_lengths(model):
    """Read a producer's declared protein context, without guessing from rows.

    Parameters
    ----------
    model : predictor
        A live producer or CachedPredictor. Peptide-only producers may declare
        ``uses_flanking_sequences=False``; others declare
        ``protein_input_flank_lengths()`` or ``protein_flank_lengths()``. Caches combine stored and fallback limits.
        Panels report the maximum input requirement across their steps.

    Returns
    -------
    tuple of int or None
        Maximum N/C context lengths, or None when context is unknown. Unknown
        is not zero; observed short flanks never establish a scanner limit.
    """
    from mhctools import Panel
    from .cached import CachedPredictor, prediction_flank_limits

    if isinstance(model, Panel):
        return model.protein_input_flank_lengths()
    if isinstance(model, CachedPredictor):
        return model.protein_window_flank_limits()
    resolver = getattr(model, "protein_input_flank_lengths", None)
    if not callable(resolver):
        resolver = getattr(model, "protein_flank_lengths", None)
    limits = (
        resolver()
        if callable(resolver)
        else (
            (0, 0) if getattr(model, "uses_flanking_sequences", None) is False else None
        )
    )
    if limits is None:
        return None
    if len(limits) != 2:
        raise ValueError("protein_flank_lengths must return two nonnegative integers")
    parsed = prediction_flank_limits(
        dict(zip(("prediction_n_flank_limit", "prediction_c_flank_limit"), limits))
    )
    return None if None in parsed else parsed


def x_free_protein_windows(named_sequences, peptide_lengths, *, flank_lengths=(0, 0), windows=None):
    """Select original windows whose peptide and required context contain no X.

    Parameters
    ----------
    named_sequences : mapping of str to str
        Original proteins. Names, sequences and offsets are never rewritten.
    peptide_lengths : iterable of int
        Positive requested lengths. Short proteins contribute no windows.
    flank_lengths : pair of int, default (0, 0)
        Declared maximum N/C inference context. Context is shortened only at a
        true input boundary, never at an internal X. Matching is case insensitive.
    windows : iterable of tuple, optional
        Restrict the check to these (source, offset, length) triples.

    Returns
    -------
    list of tuple
        ``(source_name, offset, length)`` triples in supplied order, or
        source/length/offset order for an unrestricted scan.
        Empty inputs or all-excluded windows return an empty list. No residues
        are substituted or concatenated; other amino acids remain unchanged.
    """
    from .cached import prediction_flank_limits
    from .protein_predictions import _protein_windows

    if len(flank_lengths) != 2:
        raise ValueError("flank_lengths must contain two nonnegative integers")
    n_limit, c_limit = prediction_flank_limits(
        dict(
            zip(("prediction_n_flank_limit", "prediction_c_flank_limit"), flank_lengths)
        )
    )
    if n_limit is None or c_limit is None:
        raise ValueError("X-free selection requires both flank limits")
    return [
        (name, offset, length)
        for name, offset, length in _protein_windows(named_sequences, peptide_lengths, windows)
        if "X"
        not in named_sequences[name][
            max(0, offset - n_limit) : offset + length + c_limit
        ].upper()
    ]


def _peptide_only_step(model):
    """MHCTools Panel dispatches steps without a scanner via predict()."""
    return (
        not callable(getattr(model, "predict_proteins", None))
        and callable(getattr(model, "predict", None))
        and not getattr(model, "uses_flanking_sequences", False)
    )


def predict_precursor_evidence(model, peptides, n_flanks, c_flanks):
    """Keep mature peptide occurrences when no precursor fits at a terminus.

    Parameters
    ----------
    model : mhctools.DeepTAP or mhctools.ERAMER
        Configured transport or trimming model.
    peptides, n_flanks, c_flanks : sequences of str
        Aligned mature peptides and their observed flanks. Empty strings
        denote known boundaries.

    Returns
    -------
    list of mhctools.PeptideResult
        One aligned result per input, with a missing measurement when no
        requested precursor exists. Missing predictions for feasible
        precursors raise. Empty input returns an empty list.
    """
    from mhctools import DeepTAP, ERAMER, Kind, PeptideResult, Prediction
    from mhctools.pred import aligned_peptide_results

    if isinstance(model, DeepTAP):
        kind, name = Kind.tap_transport, f"deeptap_{model.task_type}"
    elif isinstance(model, ERAMER):
        kind, name = Kind.erap_trimming, "eramer"
    else:
        raise TypeError("Expected DeepTAP or ERAMER")
    if len(peptides) != len(n_flanks) or len(peptides) != len(c_flanks):
        raise ValueError("Expected one pair of flanks per peptide")
    if not peptides:
        return []
    raw = model.predict(peptides, n_flanks=n_flanks, c_flanks=c_flanks)
    checked = aligned_peptide_results(peptides, raw, n_flanks=n_flanks, c_flanks=c_flanks)
    results = []
    for peptide, n, c, result in zip(peptides, n_flanks, c_flanks, checked, strict=True):
        if not result.preds:
            if model.precursor_sequences(peptide, n):
                raise ValueError(f"Missing {name} prediction for {peptide} with valid precursor")
            from .class1_processing import _precursor_identity_fields

            pred_ver, sw_ver, model_name, weights_ver, weights_sha = _precursor_identity_fields(
                kind,
                name,
                model=model,
            )
            result = PeptideResult(preds=(Prediction(
                kind=kind,
                score=None,
                peptide=peptide,
                n_flank=n,
                c_flank=c,
                predictor_name=name,
                predictor_version=pred_ver,
                software_version=sw_ver,
                model_name=model_name,
                weights_version=weights_ver,
                weights_sha256=weights_sha,
            ),))
        results.append(result)
    return results


def predict_protein_windows(model, named_sequences, windows, *, peptide_lengths=None):
    """Score selected original occurrences without introducing new termini.

    Parameters
    ----------
    model : predictor
        A CachedPredictor, native mhctools predictor, or a DataFrame producer
        supported by ``predict_peptide_occurrences``. Live models must declare
        their protein context and kinds. Native inputs are deduplicated and
        predicted in one aligned batch, then expanded to original occurrences.
    named_sequences : mapping of str to str
        Original complete scan inputs.
    windows : iterable of tuple or None
        ``(source_name, offset, length)`` triples or None for every window.
        Empty selections return an empty prediction table without inference.
    peptide_lengths : iterable of int, optional
        Scan lengths for this call. A panel supplies its shared lengths to
        each step without changing the step's own defaults.

    Returns
    -------
    pandas.DataFrame
        Validated predictions retaining original coordinates and required
        context. Missing/malformed live predictions and cache misses remain
        errors. Cache-only scans retain their native sparse-kind semantics.
    """
    from mhctools import DeepTAP, ERAMER, Panel
    from mhctools.base_predictor import BasePredictor
    from .cached import CachedPredictor
    from .class1_processing import Class1Processing
    from .mouse_class1_processing import MouseClass1Processing
    from .peptide_occurrences import predict_peptide_occurrences
    from .predictor import from_predictions
    from .protein_predictions import _protein_windows, validate_protein_predictions

    if isinstance(model, Panel):
        return predict_panel_proteins(model, named_sequences, windows=windows,
                                      peptide_lengths=peptide_lengths)
    lengths = list(model_scan_peptide_lengths(model) if peptide_lengths is None else peptide_lengths)
    windows = _protein_windows(named_sequences, lengths, windows)
    if not windows:
        return from_predictions([])
    if isinstance(model, CachedPredictor):
        return model.predict_proteins_dataframe(named_sequences, windows=windows)
    if isinstance(model, (Class1Processing, MouseClass1Processing)) and model.protein_cleavage_model is not None:
        from mhctools import peptide_results_dataframe
        rows = model.predict_cleavage_windows(named_sequences, windows)
        return validate_protein_predictions(
            peptide_results_dataframe(rows), named_sequences, model, peptide_lengths=lengths, windows=windows)
    # A panel can include a peptide-only step (e.g. Calis) that supplies
    # predict() and kind_support(), but no protein scanner.
    peptide_only = peptide_lengths is not None and _peptide_only_step(model)
    limits = (0, 0) if peptide_only else protein_scan_flank_lengths(model)
    if limits is None:
        raise ValueError("Selected protein windows require declared model flank limits")
    n_limit, c_limit = limits
    contexts: dict[tuple[str, str, str], list[tuple[Any, int]]] = {}
    for name, offset, length in windows:
        sequence = named_sequences[name]
        key = (
            sequence[offset : offset + length],
            sequence[max(0, offset - n_limit) : offset],
            sequence[offset + length : offset + length + c_limit],
        )
        contexts.setdefault(key, []).append((name, offset))
    flank_api = callable(getattr(model, "protein_input_flank_lengths", None))
    if isinstance(model, BasePredictor) or peptide_only or flank_api:
        inputs = list(contexts)
        if isinstance(model, (DeepTAP, ERAMER)):
            results = predict_precursor_evidence(
                model, [p for p, _, _ in inputs], [n for _, n, _ in inputs], [c for _, _, c in inputs],
            )
        elif not peptide_only and (any(limits) if flank_api else model.uses_flanking_sequences):
            predict = model.predict if flank_api else model.predict_with_flanks
            results = predict(
                [p for p, _, _ in inputs],
                n_flanks=[n for _, n, _ in inputs],
                c_flanks=[c for _, _, c in inputs],
            )
        else:
            results = model.predict([p for p, _, _ in inputs])
        if len(results) != len(inputs):
            raise ValueError(
                "Selected protein prediction returned an incorrect result count"
            )
        from mhctools import PeptideResult, peptide_results_dataframe

        for (peptide, _, _), result in zip(inputs, results):
            if not result.preds or any(p.peptide.upper() != peptide.upper() for p in result.preds):
                raise ValueError(
                    "Selected protein prediction returned an incorrect peptide"
                )
        # Relocate immutable predictions before formatting. MHCTools preserves
        # missing values per occurrence as well as the canonical column order.
        raw = peptide_results_dataframe(
            PeptideResult(preds=tuple(
                replace(p, source_sequence_name=name, offset=offset,
                        n_flank=key[1], c_flank=key[2])
                for p in result.preds
            ))
            for key, result in zip(inputs, results)
            for name, offset in contexts[key]
        )
        if peptide_only:
            raw["prediction_flanks_supplied"] = False
    else:
        records: list[dict[str, Any]] = []
        for (peptide, n_flank, c_flank), locations in contexts.items():
            for name, offset in locations:
                records.append(
                    dict(
                        prediction_id=str(len(records)),
                        source_sequence_name=name,
                        peptide_offset=offset,
                        peptide=peptide,
                        n_flank=n_flank,
                        c_flank=c_flank,
                    )
                )
        raw = predict_peptide_occurrences(
            pd.DataFrame(records),
            model,
            use_flanks=getattr(model, "uses_flanking_sequences", True),
        ).drop(columns="prediction_id")
    return validate_protein_predictions(
        raw, named_sequences, model, peptide_lengths=lengths, windows=windows
    )


def predict_panel_proteins(panel, named_sequences, *, windows=None, peptide_lengths=None, x_free=False):
    """Scan a panel at shared lengths while retaining each producer's context.

    Parameters
    ----------
    panel : mhctools.Panel
        A configured panel, possibly containing nested panels.
    named_sequences : mapping of str to str
        Original protein inputs. No subsequences are spliced or renumbered.
    windows : iterable of tuple, optional
        Limit results to these (name, offset, length) occurrences. Ordinary
        native scanners score only those inputs. Specialized scanners still
        see the original proteins and their outputs are selected afterwards.
    peptide_lengths : iterable of int, optional
        Override the panel's resolved lengths for this scan.
    x_free : bool, default False
        Exclude X-containing windows using each native step's own limits.
        Steps requiring an intact protein skip affected inputs with a warning.

    Returns
    -------
    pandas.DataFrame
        Long-form predictions in occurrence and step order. Empty inputs or
        selections return an empty table. Inference limits belong to each
        producer, including at termini where the observed flanks are shorter.
    """
    from mhctools import DeepTAP, ERAMER, Panel
    from mhctools.base_predictor import BasePredictor
    from ._predictor_frames import _normalize_prediction_frame
    from .predictor import TopiaryPredictor, from_predictions
    from .protein_predictions import _protein_windows, annotate_protein_prediction_context
    from .wide import concat_frames

    lengths = list(dict.fromkeys(panel.resolve_peptide_lengths(peptide_lengths)))
    if windows is not None:
        windows = _protein_windows(named_sequences, lengths, windows)
    if not named_sequences or (windows is not None and not windows):
        return from_predictions([])

    def leaves(group):
        for step in group:
            if isinstance(step, Panel):
                yield from leaves(step)
            else:
                yield step() if isinstance(step, type) else step

    frames = []
    unknown = {name: seq for name, seq in named_sequences.items() if "X" in seq.upper()} if x_free else {}
    for step in leaves(panel):
        # Panel dispatches through predict_proteins. An override can model
        # whole-protein effects or intentionally omit terminal predictions.
        scanner = getattr(step, "predict_proteins", None)
        native = getattr(scanner, "__func__", None) is BasePredictor.predict_proteins
        peptide_only = _peptide_only_step(step)
        flank_api = callable(getattr(step, "protein_input_flank_lengths", None))
        limits = protein_scan_flank_lengths(step) if native or flank_api else None
        if peptide_only:
            limits = (0, 0)
        selected = windows
        if unknown and limits is not None:
            selected = x_free_protein_windows(named_sequences, lengths, flank_lengths=limits, windows=windows)
        if limits is not None and (selected is not None or isinstance(step, (DeepTAP, ERAMER))):
            frame = predict_protein_windows(step, named_sequences, selected, peptide_lengths=lengths)
        else:
            inputs = _intact_proteins(step, named_sequences, unknown) if unknown else named_sequences
            if not inputs:
                continue
            # Delegate specialized and peptide-only dispatch to MHCTools.
            raw = Panel([step]).predict_proteins_dataframe(inputs, peptide_lengths=lengths)
            if peptide_only:
                raw["prediction_flanks_supplied"] = False
            frame = _normalize_prediction_frame(annotate_protein_prediction_context(raw, step))
            if windows is not None and not frame.empty:
                keys = pd.MultiIndex.from_frame(frame[["source_sequence_name", "peptide_offset", "peptide_length"]])
                frame = frame.loc[keys.isin(windows)].reset_index(drop=True)
        if not frame.empty:
            support_fn = getattr(step, "kind_support", None)
            if callable(support_fn) and "kind" in frame.columns:
                step_support = support_fn()
                if step_support:
                    frame = frame.copy()
                    if "prediction_mhc_dependence" not in frame.columns:
                        frame["prediction_mhc_dependence"] = pd.Series(
                            pd.NA, index=frame.index, dtype="string"
                        )
                    else:
                        frame["prediction_mhc_dependence"] = frame[
                            "prediction_mhc_dependence"
                        ].astype("string")
                    from .ranking import kind_value
                    from .ranking.context import stated_values

                    for k, meta in step_support.items():
                        dep = meta.get("mhc_dependence")
                        if not dep:
                            continue
                        mask = frame["kind"].eq(kind_value(k)) & ~stated_values(
                            frame["prediction_mhc_dependence"]
                        )
                        if mask.any():
                            frame.loc[mask, "prediction_mhc_dependence"] = str(dep)
            frames.append(TopiaryPredictor._attach_allele_set(frame, step))
    if not frames:
        return from_predictions([])
    if len(frames) == 1:
        return frames[0]
    # Match MHCTools' source / length / offset traversal, retaining step
    # order for ties even when two steps declare the same prediction kind.
    combined = concat_frames(frames)
    names = pd.Categorical(combined.source_sequence_name, categories=list(named_sequences), ordered=True)
    sizes = pd.Categorical(combined.peptide_length, categories=lengths, ordered=True)
    order = np.lexsort((combined.peptide_offset, sizes.codes, names.codes))
    return combined.iloc[order].reset_index(drop=True)


def predict_protein_batch(model, named_sequences):
    """Scan named proteins together and build one table for the entire batch.

    Parameters
    ----------
    model : predictor
        Configured MHCTools protein predictor or compatible DataFrame producer.
        The native scanner handles peptide lengths, deduplication, flanking
        sequences and mapping predictions back to their source positions.
    named_sequences : mapping of str to str
        Protein names and sequences for one inference pass. Supply all
        fragments together so the model can reuse inputs across variants.

    Returns
    -------
    pandas.DataFrame
        The model's raw protein predictions in scan order. A native scan
        with no windows returns an empty table with the MHCTools columns.
        Custom DataFrame producers, including caches, keep their own schema.
    """
    from mhctools import DeepTAP, ERAMER

    if isinstance(model, (DeepTAP, ERAMER)):
        return predict_protein_windows(model, named_sequences, None)
    return model.predict_proteins_dataframe(named_sequences)


def _intact_proteins(model, named_sequences, unknown):
    warnings.warn(
        f"Skipped {len(unknown)} protein scan input(s) containing X because "
        f"{type(model).__name__} requires intact proteins or has unknown protein flank limits; "
        f"example source names: {list(unknown)[:3]!r}.",
        ProteinInputWarning,
        stacklevel=3,
    )
    return {name: seq for name, seq in named_sequences.items() if name not in unknown}


def predict_x_free_proteins(model, named_sequences, *, windows=None):
    """Scan original X-free windows, reusing identical inputs across all proteins.

    Parameters
    ----------
    model : predictor
        Protein producer or cache with selected peptide lengths. Unknown
        scanner context excludes X-containing inputs with ProteinInputWarning;
        clean inputs still use the native protein path.
    named_sequences : mapping of str to str
        Inputs kept under the explicit ``windows`` policy.
    windows : iterable of tuple, optional
        Score only the requested (source, offset, length) triples that
        survive the X check, retaining their original flanking context.

    Returns
    -------
    pandas.DataFrame
        Selected original occurrences, batched together when X is present and
        context is known. Unrestricted clean inputs retain the native scan path.
        No backend call is made for an empty selection. Unrelated model errors
        and missing coverage for retained windows remain strict.
    """
    from mhctools import Panel
    from .predictor import from_predictions

    if isinstance(model, Panel):
        return predict_panel_proteins(model, named_sequences, windows=windows, x_free=True)
    if not named_sequences:
        return from_predictions([])
    unknown = {name: seq for name, seq in named_sequences.items() if "X" in seq.upper()}
    if not unknown:
        if windows is not None:
            return predict_protein_windows(model, named_sequences, windows)
        return predict_protein_batch(model, named_sequences)
    limits = protein_scan_flank_lengths(model)
    if limits is None:
        clean = _intact_proteins(model, named_sequences, unknown)
        if windows is not None:
            return predict_protein_windows(model, clean, [w for w in windows if w[0] in clean])
        return (
            predict_protein_batch(model, clean) if clean else from_predictions([])
        )
    selected = x_free_protein_windows(
        named_sequences, model_scan_peptide_lengths(model), flank_lengths=limits, windows=windows
    )
    # If only intact proteins survived, the ordinary batch already covers
    # exactly the requested occurrences. Keep custom protein scanners intact.
    if windows is None and not any(name in unknown for name, _, _ in selected):
        clean = {name: seq for name, seq in named_sequences.items() if name not in unknown}
        return predict_protein_batch(model, clean) if selected else from_predictions([])
    return predict_protein_windows(model, named_sequences, selected)
