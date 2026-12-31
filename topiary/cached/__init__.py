"""Cached MHC prediction subpackage (`topiary.cached`, #1012).

Organizes cached prediction identity, coverage checks, external-format parsers,
and :class:`CachedPredictor` into four focused modules:

- :mod:`topiary.cached.predictor` — :class:`CachedPredictor` implementation.
- :mod:`topiary.cached.identity` — cache key columns, peptide/flank/model identity helpers.
- :mod:`topiary.cached.coverage` — protein-context matching and coverage error reporting.
- :mod:`topiary.cached.parsers` — external predictor output parsers (MHCflurry, NetMHC, TSV).
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .coverage import (
        CachedPredictorCoverageError,
        PredictorSetupError,
        _MAX_STORED_MISMATCHES_PER_KEY,
        _coverage_key,
        _raise_on_uncovered_occurrences,
        prediction_matches_protein_context,
    )
    from .identity import (
        PREDICTION_CONTEXT_COLUMNS,
        PREDICTION_KEY_COLUMNS,
        PREDICTION_VALUE_COLUMNS,
        PROTEIN_SCAN_COLUMNS,
        _CACHE_COLUMNS,
        _REQUIRED_COLUMNS,
        _allele_set_key,
        _conflict_message,
        _dependence_tag,
        _distinct_cache_rows,
        _flank_flag,
        _flank_key,
        _more_suffix,
        coerce_peptide_input,
        conflicting_predictions,
        peptide_chemical_identity,
        peptide_inference_identity,
        peptide_record_identity,
        prediction_flank_limits,
        prediction_flanks_match,
        prediction_model_identity,
        prediction_peptide_input_matches,
    )
    from .parsers import (
        _bindings_to_dataframe,
        _call_mhctools_parser,
        _explode_mhcflurry_kinds,
        _predictions_to_dataframe,
        _read_text,
        _version_from_header,
        mhcflurry_composite_version,
    )
    from .predictor import CachedPredictor

_EXPORTS: dict[str, tuple[str, str]] = {
    "CachedPredictorCoverageError": (".coverage", "CachedPredictorCoverageError"),
    "PredictorSetupError": (".coverage", "PredictorSetupError"),
    "_MAX_STORED_MISMATCHES_PER_KEY": (".coverage", "_MAX_STORED_MISMATCHES_PER_KEY"),
    "_coverage_key": (".coverage", "_coverage_key"),
    "_raise_on_uncovered_occurrences": (".coverage", "_raise_on_uncovered_occurrences"),
    "prediction_matches_protein_context": (".coverage", "prediction_matches_protein_context"),
    "PREDICTION_CONTEXT_COLUMNS": (".identity", "PREDICTION_CONTEXT_COLUMNS"),
    "PREDICTION_KEY_COLUMNS": (".identity", "PREDICTION_KEY_COLUMNS"),
    "PREDICTION_VALUE_COLUMNS": (".identity", "PREDICTION_VALUE_COLUMNS"),
    "PROTEIN_SCAN_COLUMNS": (".identity", "PROTEIN_SCAN_COLUMNS"),
    "_CACHE_COLUMNS": (".identity", "_CACHE_COLUMNS"),
    "_REQUIRED_COLUMNS": (".identity", "_REQUIRED_COLUMNS"),
    "_allele_set_key": (".identity", "_allele_set_key"),
    "_conflict_message": (".identity", "_conflict_message"),
    "_dependence_tag": (".identity", "_dependence_tag"),
    "_distinct_cache_rows": (".identity", "_distinct_cache_rows"),
    "_flank_flag": (".identity", "_flank_flag"),
    "_flank_key": (".identity", "_flank_key"),
    "_more_suffix": (".identity", "_more_suffix"),
    "coerce_peptide_input": (".identity", "coerce_peptide_input"),
    "conflicting_predictions": (".identity", "conflicting_predictions"),
    "peptide_chemical_identity": (".identity", "peptide_chemical_identity"),
    "peptide_inference_identity": (".identity", "peptide_inference_identity"),
    "peptide_record_identity": (".identity", "peptide_record_identity"),
    "prediction_flank_limits": (".identity", "prediction_flank_limits"),
    "prediction_flanks_match": (".identity", "prediction_flanks_match"),
    "prediction_model_identity": (".identity", "prediction_model_identity"),
    "prediction_peptide_input_matches": (".identity", "prediction_peptide_input_matches"),
    "_bindings_to_dataframe": (".parsers", "_bindings_to_dataframe"),
    "_call_mhctools_parser": (".parsers", "_call_mhctools_parser"),
    "_explode_mhcflurry_kinds": (".parsers", "_explode_mhcflurry_kinds"),
    "_predictions_to_dataframe": (".parsers", "_predictions_to_dataframe"),
    "_read_text": (".parsers", "_read_text"),
    "_version_from_header": (".parsers", "_version_from_header"),
    "mhcflurry_composite_version": (".parsers", "mhcflurry_composite_version"),
    "CachedPredictor": (".predictor", "CachedPredictor"),
}

__all__ = [
    "CachedPredictor",
    "CachedPredictorCoverageError",
    "PREDICTION_CONTEXT_COLUMNS",
    "PREDICTION_KEY_COLUMNS",
    "PREDICTION_VALUE_COLUMNS",
    "PROTEIN_SCAN_COLUMNS",
    "PredictorSetupError",
    "coerce_peptide_input",
    "conflicting_predictions",
    "mhcflurry_composite_version",
    "peptide_chemical_identity",
    "peptide_inference_identity",
    "peptide_record_identity",
    "prediction_flank_limits",
    "prediction_flanks_match",
    "prediction_matches_protein_context",
    "prediction_model_identity",
    "prediction_peptide_input_matches",
]


def __getattr__(name: str):
    target = _EXPORTS.get(name)
    if target is not None:
        module_name, attr_name = target
        module = import_module(module_name, package=__name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
