"""Core MHC epitope prediction orchestration subpackage (`topiary.predictor`, #1012).

Organizes model specification helpers, prediction frame normalization, and
:class:`TopiaryPredictor` orchestration into three focused modules:

- :mod:`topiary.predictor.core` — :class:`TopiaryPredictor` and :func:`describe_prediction_models`.
- :mod:`topiary.predictor.specs` — model specification parsing, panel traversal, and length/allele inspection.
- :mod:`topiary.predictor.frames` — prediction frame normalization, fragment creation, and expression attachment.
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .core import (
        _MODEL_KEY_COLUMN,
        _WT_OFFSET_COLUMN,
        TopiaryPredictor,
        describe_prediction_models,
    )
    from .frames import (
        _MUTATION_END_KEY,
        _MUTATION_START_KEY,
        _RECORD_COLUMN,
        _SUBSEQ_OFFSET_KEY,
        _add_legacy_mutation_columns,
        _attach_expression_data,
        _effect_protein_interval,
        _normalize_prediction_frame,
        _transcript_expression_dict_from_data,
        fragment_from_effect,
        from_predictions,
    )
    from .specs import (
        _build_model_lookup,
        _describe_model_record,
        _model_metadata_name,
        _model_metadata_versions,
        _resolve_model_name,
        _unique_model_keys,
        is_whole_peptide_epitope_model,
        iter_panel_leaf_steps,
        model_accepts_peptide_length,
        model_alleles_for_kind,
        model_from_spec,
        model_scan_peptide_lengths,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "_MODEL_KEY_COLUMN": (".core", "_MODEL_KEY_COLUMN"),
    "_WT_OFFSET_COLUMN": (".core", "_WT_OFFSET_COLUMN"),
    "TopiaryPredictor": (".core", "TopiaryPredictor"),
    "describe_prediction_models": (".core", "describe_prediction_models"),
    "_MUTATION_END_KEY": (".frames", "_MUTATION_END_KEY"),
    "_MUTATION_START_KEY": (".frames", "_MUTATION_START_KEY"),
    "_RECORD_COLUMN": (".frames", "_RECORD_COLUMN"),
    "_SUBSEQ_OFFSET_KEY": (".frames", "_SUBSEQ_OFFSET_KEY"),
    "_add_legacy_mutation_columns": (".frames", "_add_legacy_mutation_columns"),
    "_attach_expression_data": (".frames", "_attach_expression_data"),
    "_effect_protein_interval": (".frames", "_effect_protein_interval"),
    "_normalize_prediction_frame": (".frames", "_normalize_prediction_frame"),
    "_transcript_expression_dict_from_data": (".frames", "_transcript_expression_dict_from_data"),
    "fragment_from_effect": (".frames", "fragment_from_effect"),
    "from_predictions": (".frames", "from_predictions"),
    "_build_model_lookup": (".specs", "_build_model_lookup"),
    "_describe_model_record": (".specs", "_describe_model_record"),
    "_model_metadata_name": (".specs", "_model_metadata_name"),
    "_model_metadata_versions": (".specs", "_model_metadata_versions"),
    "_resolve_model_name": (".specs", "_resolve_model_name"),
    "_unique_model_keys": (".specs", "_unique_model_keys"),
    "is_whole_peptide_epitope_model": (".specs", "is_whole_peptide_epitope_model"),
    "iter_panel_leaf_steps": (".specs", "iter_panel_leaf_steps"),
    "model_accepts_peptide_length": (".specs", "model_accepts_peptide_length"),
    "model_alleles_for_kind": (".specs", "model_alleles_for_kind"),
    "model_from_spec": (".specs", "model_from_spec"),
    "model_scan_peptide_lengths": (".specs", "model_scan_peptide_lengths"),
}

__all__ = [
    "TopiaryPredictor",
    "describe_prediction_models",
    "fragment_from_effect",
    "from_predictions",
    "model_from_spec",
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
