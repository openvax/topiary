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

"""Internal model-specification resolution and inventory helpers for TopiaryPredictor."""

from collections import Counter
from collections.abc import Mapping
from functools import lru_cache
from inspect import Parameter, signature
from types import MappingProxyType
from typing import Any

import numpy as np
from mhctools import Panel
from mhctools.wrapper_base import AlleleFreePredictor

from ..io import model_version_str
from ..ranking import is_stated, kind_name


def _stated_model_metadata_name(model):
    """The model's stated logical name, without a class-name guess."""
    return next((
        str(value) for attribute in (
            "prediction_method_name", "predictor_name", "name",
        )
        if is_stated(value := getattr(model, attribute, None))
    ), None)


def _model_metadata_name(model):
    return _stated_model_metadata_name(model) or type(model).__name__


def iter_panel_leaf_steps(model):
    """Yield non-Panel leaf predictors from a single model or nested Panel."""
    if isinstance(model, Panel):
        for _, step in model.steps:
            yield from iter_panel_leaf_steps(step)
    else:
        yield model


def model_alleles_for_kind(
    model,
    kind: str,
    *,
    mhc_dependence: str | None = None,
) -> list[str]:
    """Return sorted canonical configured alleles for *kind* across a predictor or Panel."""
    from ..alleles import canonical_allele_name
    from ..ranking import kind_value

    target = kind_value(kind)
    alleles: set[str] = set()
    for step in iter_panel_leaf_steps(model):
        support_fn = getattr(step, "kind_support", None)
        if callable(support_fn):
            step_support = {kind_value(k): meta for k, meta in support_fn().items()}
            if target not in step_support:
                continue
            if (
                mhc_dependence is not None
                and step_support[target].get("mhc_dependence") != mhc_dependence
            ):
                continue
        for allele in getattr(step, "alleles", ()) or ():
            alleles.add(canonical_allele_name(allele))
    return sorted(alleles)


def _unique_model_keys(models):
    """Readable, unique internal names for configured model instances."""
    bases = [str(_model_metadata_name(model)) for model in models]

    totals = Counter(bases)
    seen: Counter[str] = Counter()
    keys = []
    for base in bases:
        seen[base] += 1
        if totals[base] == 1:
            keys.append(base)
        else:
            keys.append(f"{base}__{seen[base]}")
    return keys


def _model_metadata_versions(models):
    versions = {}
    for model in models:
        name = _model_metadata_name(model)
        version = model_version_str(getattr(model, "predictor_version", None))
        if name and version:
            versions[str(name)] = version
    return versions


@lru_cache(maxsize=1)
def _build_model_lookup():
    """Build a normalized name -> mhctools predictor factory mapping.

    Use mhctools' public CLI registry rather than module introspection.  Some
    heavyweight predictors are PEP 562 lazy exports, so they do not appear in
    ``inspect.getmembers(mhctools)`` until another caller has already loaded
    them.  The registry keeps those predictors lazy while still naming them.
    """
    from mhctools.cli import mhc_predictors

    def normalized(name):
        return name.lower().replace("-", "").replace("_", "").replace(" ", "")

    lookup = {}
    for registry_name, factory in mhc_predictors.items():
        names = (registry_name, getattr(factory, "__name__", ""))
        for name in names:
            if name:
                lookup[name.lower()] = factory
                lookup[normalized(name)] = factory
    return MappingProxyType(lookup)


def _resolve_model_name(name):
    """Resolve a string model name to an mhctools predictor class or factory.

    Supports case-insensitive matching against mhctools class names,
    e.g. ``"netmhcpan41"`` -> ``NetMHCpan41``, ``"mhcflurry"`` -> ``MHCflurry``.
    Some mhctools entries are factory functions that pick a class from the
    installed tool's version rather than classes — ``"netmhcpan"`` is one —
    and resolve to that factory, which :func:`model_from_spec` then calls.
    """
    import mhctools

    model_lookup = _build_model_lookup()

    key = name.lower().replace("-", "").replace("_", "").replace(" ", "")
    if key in {"class1processing", "class1presentation", "mouseclass1processing"}:
        from ..class1_processing import Class1Processing
        from ..class1_presentation import Class1Presentation
        from ..mouse_class1_processing import MouseClass1Processing
        if key == "mouseclass1processing":
            return MouseClass1Processing
        return Class1Processing if key == "class1processing" else Class1Presentation
    factory = model_lookup.get(key)
    if factory is None:
        factory = model_lookup.get(name.lower())
    if factory is None:
        # Whole-peptide models need not participate in the MHC CLI. Resolve
        # a matching public export only, without loading other ML runtimes.
        for export_name in mhctools.__all__:
            if export_name.lower().replace("_", "") == key:
                factory = getattr(mhctools, export_name)
                break
    if factory is None:
        available = sorted(model_lookup.keys())
        raise ValueError(
            f"Unknown model name {name!r}. Available: {available}"
        )

    # mhctools represents heavyweight entries with lazy callable factories.
    # Resolve only the selected one through the corresponding public root
    # export; building the lookup must not import every optional ML runtime.
    if isinstance(factory, type):
        model = factory
    else:
        export_name = getattr(factory, "__name__", "")
        model = getattr(mhctools, export_name, factory)
    # A factory is callable but has no prediction methods to check until it
    # has built something, so a class is checked and a factory is taken on
    # the registry's word.
    predicts = (
        hasattr(model, "predict_dataframe")
        or hasattr(model, "predict_peptides_dataframe")
    ) if isinstance(model, type) else callable(model)
    if not predicts:
        raise ValueError(f"mhctools model {name!r} is not a peptide predictor")
    return model


def model_from_spec(spec, alleles=None):
    """Build one configured prediction model from a ``models=`` entry.

    Parameters
    ----------
    spec : str, class, callable or predictor instance
        How a caller names a model:

        - a case-insensitive mhctools registry or public class name,
          ``"netmhcpan42"`` or ``"mhcflurry"``;
        - a predictor class, ``NetMHCpan42``;
        - a factory that returns a configured predictor, which is what
          mhctools' ``NetMHCpan``, ``NetMHC`` and ``NetMHCIIpan`` are:
          functions that run the installed tool to learn its version and
          return a configured instance of the matching class;
        - an already-configured predictor instance,
          ``NetMHCpan42(alleles=[...])``, used as given.
    alleles : list of str, optional
        Alleles for a model that is built here. Classes declaring the
        ``AlleleFreePredictor`` base are always built without alleles.
        Other classes and factories receive them only if their signature
        accepts ``alleles`` or arbitrary keyword arguments, following
        mhctools' command-line construction rule.

    Returns
    -------
    A configured predictor: the instance that was passed in, or the one the
    class or factory returned.

    Raises
    ------
    ValueError
        When the model takes alleles and none were given. Classes and
        factories are constructed here, so a predictor needing alleles
        cannot be configured without them; pass an instance to supply
        other constructor options.
    """
    if isinstance(spec, str):
        spec = _resolve_model_name(spec)
    # A configured predictor may also be callable. Preserve its identity and
    # configuration before interpreting callable objects as factories (#597).
    # Classes expose these methods too, but still need construction.
    if not isinstance(spec, type) and (
        callable(getattr(spec, "predict_dataframe", None))
        or callable(getattr(spec, "predict_peptides_dataframe", None))
    ):
        return spec
    if not callable(spec):
        return spec
    # Preserve the declared class contract even when a forwarding constructor
    # exposes **kwargs rather than the allele-free parent's signature (#598).
    if isinstance(spec, type) and issubclass(spec, AlleleFreePredictor):
        return spec()
    parameters = signature(spec).parameters
    takes_alleles = "alleles" in parameters or any(
        parameter.kind is Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    if not takes_alleles:
        return spec()
    if alleles is None:
        name = getattr(spec, "__name__", None) or type(spec).__name__
        raise ValueError(f"alleles required when passing model {name}")
    return spec(alleles=alleles)


def _model_integer(value, label, *, positive=False):
    """Normalize one optional integer declared by a prediction model."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{label} must be an integer or None")
    value = int(value)
    if value < (1 if positive else 0):
        qualifier = "positive" if positive else "nonnegative"
        raise ValueError(f"{label} must be {qualifier}")
    return value


def _describe_model_record(model_key, model):
    """Build one JSON-compatible inventory record for a configured model."""
    missing: Any = object()
    stated_method = _stated_model_metadata_name(model)
    declared_alleles = getattr(model, "alleles", missing)
    if declared_alleles is missing or declared_alleles is None:
        alleles = None
    elif isinstance(declared_alleles, str):
        alleles = [declared_alleles]
    else:
        alleles = [str(allele) for allele in declared_alleles]

    declared_lengths = getattr(model, "default_peptide_lengths", None)
    if declared_lengths is None:
        default_lengths = None
    elif isinstance(declared_lengths, (str, bytes)):
        raise ValueError("default_peptide_lengths must be an iterable of integers")
    else:
        default_lengths = [
            _model_integer(length, "default_peptide_lengths", positive=True)
            for length in declared_lengths
        ]

    uses_flanks = getattr(model, "uses_flanking_sequences", missing)
    if uses_flanks is missing or uses_flanks is None:
        uses_flanks = None
    elif isinstance(uses_flanks, (bool, np.bool_)):
        uses_flanks = bool(uses_flanks)
    else:
        raise ValueError("uses_flanking_sequences must be a boolean or None")

    flank_resolver = getattr(model, "protein_input_flank_lengths", None)
    if isinstance(model, Panel) or not callable(flank_resolver):
        flank_resolver = getattr(model, "protein_flank_lengths", None)
    if callable(flank_resolver):
        declared_flanks = tuple(flank_resolver())
        if len(declared_flanks) != 2:
            raise ValueError("protein_flank_lengths must return two integers")
        flank_lengths = {
            side: _model_integer(value, f"protein_flank_lengths.{side}")
            for side, value in zip(("n", "c"), declared_flanks)
        }
        if uses_flanks is None and callable(getattr(model, "protein_input_flank_lengths", None)):
            uses_flanks = any(flank_lengths.values())
        if any(value is None for value in flank_lengths.values()):
            raise ValueError("protein_flank_lengths must declare both limits")
    else:
        flank_lengths = None

    support = getattr(model, "kind_support", None)
    if callable(support):
        reported = support()
        if not isinstance(reported, Mapping):
            raise ValueError("kind_support must return a mapping")
        kinds = []
        for kind, metadata in reported.items():
            if not isinstance(metadata, Mapping):
                raise ValueError("kind_support values must be mappings")
            kinds.append({
                "kind": str(getattr(kind, "value", kind)),
                "mhc_dependence": (
                    None if metadata.get("mhc_dependence") is None
                    else str(getattr(metadata["mhc_dependence"], "value", metadata["mhc_dependence"]))
                ),
                "mhc_class": (
                    None if metadata.get("mhc_class") is None
                    else str(getattr(metadata["mhc_class"], "value", metadata["mhc_class"]))
                ),
            })
        kinds.sort(key=lambda record: record["kind"] or "")
    else:
        kinds = None

    return {
        "model_key": str(model_key),
        "model_class": type(model).__name__,
        "prediction_method_name": stated_method,
        "predictor_version": model_version_str(
            getattr(model, "predictor_version", None)
        ) or None,
        "alleles": alleles,
        "default_peptide_lengths": default_lengths,
        "min_peptide_length": _model_integer(
            getattr(model, "min_peptide_length", None), "min_peptide_length",
            positive=True,
        ),
        "max_peptide_length": _model_integer(
            getattr(model, "max_peptide_length", None), "max_peptide_length",
            positive=True,
        ),
        "uses_flanking_sequences": uses_flanks,
        "protein_flank_lengths": flank_lengths,
        "kinds": kinds,
    }


EPITOPE_WINDOW_KINDS = frozenset({
    "pMHC_affinity",
    "pMHC_presentation",
    "pMHC_stability",
    "pMHC_TCR_binding",
    "immunogenicity",
    "foreignness",
    "antigen_processing",
    "tap_transport",
    "erap_trimming",
})


def model_declared_kinds(model) -> tuple[str, ...]:
    """Return normalized canonical kind names declared by *model*."""
    raw = getattr(model, "supported_kinds", None)
    if raw is None:
        support = getattr(model, "kind_support", None)
        if callable(support):
            reported = support()
            if isinstance(reported, Mapping):
                raw = tuple(reported.keys())
    if raw is None:
        return ()
    return tuple(kind_name(k) for k in raw)


def is_whole_peptide_epitope_model(model) -> bool:
    """Return True if *model* scores epitope-level peptides without protein-window scanning.

    Models with ``predict_proteins_dataframe`` return ``False`` (they scan
    proteins natively). Whole-construct / pharmacokinetic / CPP models (e.g.
    ``serum_half_life``, ``peptide_half_life``, ``cpp_classification``) also
    return ``False`` so ``predict_from_named_sequences()`` continues to reject
    them up front.
    """
    if callable(getattr(model, "predict_proteins_dataframe", None)):
        return False
    if not (
        callable(getattr(model, "predict_dataframe", None))
        or callable(getattr(model, "predict_peptides_dataframe", None))
    ):
        return False
    kinds = model_declared_kinds(model)
    return bool(kinds) and set(kinds).issubset(EPITOPE_WINDOW_KINDS)


def model_peptide_length_bounds(model) -> tuple[int | None, int | None]:
    """Return ``(min_peptide_length, max_peptide_length)`` declared by *model*."""
    min_len = _model_integer(
        getattr(model, "min_peptide_length", None), "min_peptide_length",
        positive=True,
    )
    max_len = _model_integer(
        getattr(model, "max_peptide_length", None), "max_peptide_length",
        positive=True,
    )
    if min_len is None and max_len is None and "erap_trimming" in model_declared_kinds(model):
        epitope_len = _model_integer(
            getattr(model, "epitope_length", None), "epitope_length",
            positive=True,
        )
        if epitope_len is not None:
            min_len = max(9, epitope_len + 1)
            max_len = 16
    return min_len, max_len


def model_accepts_peptide_length(model, length: int) -> bool:
    """Return True if *length* falls within *model*'s supported peptide lengths."""
    if isinstance(model, Panel):
        resolved = model.resolve_peptide_lengths()
        if resolved is not None:
            allowed = {int(x) for x in resolved}
            if allowed:
                return length in allowed
        steps = list(iter_panel_leaf_steps(model))
        if steps:
            return all(model_accepts_peptide_length(step, length) for step in steps)
        return True
    min_len, max_len = model_peptide_length_bounds(model)
    if min_len is not None and length < min_len:
        return False
    if max_len is not None and length > max_len:
        return False
    default_lengths = getattr(model, "default_peptide_lengths", None)
    if default_lengths is not None:
        allowed = {int(x) for x in default_lengths}
        if allowed and length not in allowed:
            return False
    return True


def model_scan_peptide_lengths(model) -> list[int]:
    """Return peptide lengths *model* can scan on its own (or empty if unspecified)."""
    default_lengths = (
        model.resolve_peptide_lengths() if isinstance(model, Panel)
        else getattr(model, "default_peptide_lengths", None)
    )
    if default_lengths is not None:
        lengths = sorted({int(x) for x in default_lengths})
        if lengths:
            return lengths
    if is_whole_peptide_epitope_model(model):
        min_len, max_len = model_peptide_length_bounds(model)
        if min_len is not None and max_len is not None and min_len <= max_len:
            return list(range(min_len, max_len + 1))
    return []
