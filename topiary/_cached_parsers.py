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

"""Internal external-predictor output parsers and converters for CachedPredictor."""

from __future__ import annotations

import functools
import inspect
import re
from typing import Any, Callable, Optional

import pandas as pd

from ._cached_coverage import PredictorSetupError
from ._predictor_frames import from_predictions
from .alleles import _normalize_native_allele_name_or_raw


def _call_mhctools_parser(
    parser: Callable[..., Any],
    *args: Any,
    classic_netmhc: bool = False,
    **kwargs: Any,
) -> Any:
    """Invoke an mhctools stdout parser with Topiary's native allele normalizer.

    Passes ``allele_normalizer`` when the installed mhctools parser accepts it
    so NetMHC's legacy short macaque names (e.g. ``Mamu-A01`` ->
    ``Mamu-A1*001:01``) resolve to canonical identities at load time without
    renaming already-specific alleles.
    """
    params = inspect.signature(parser).parameters
    if "allele_normalizer" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        kwargs["allele_normalizer"] = functools.partial(
            _normalize_native_allele_name_or_raw,
            classic_netmhc=classic_netmhc,
        )
    return parser(*args, **kwargs)


def _read_text(path) -> str:
    with open(path, "r") as f:
        return f.read()


def _bindings_to_dataframe(preds, *, kind: str) -> pd.DataFrame:
    """Convert an mhctools ``list[BindingPrediction]`` into a DataFrame
    shaped for :class:`CachedPredictor`, using mhctools' native conversion.

    ``kind`` is required and stamped on every row — DSL expressions
    like ``Affinity.value <= 500`` filter on the ``kind`` column, and
    mhctools' ``BindingPrediction`` objects don't carry ``kind`` as
    an attribute.  The caller knows the right value based on the tool.
    """
    # to_pred owns the unit-aware conversion (notably Thalf(h) for stability).
    # Copying legacy value/affinity fields independently loses that contract.
    return _predictions_to_dataframe(p.to_pred(kind=kind) for p in preds)


def _predictions_to_dataframe(preds) -> pd.DataFrame:
    """Convert an mhctools ``list[Prediction]`` (multi-kind) into a
    DataFrame shaped for :class:`CachedPredictor`.

    Unlike ``BindingPrediction``, ``Prediction`` exposes ``.kind``
    directly, so callers don't supply it — a NetMHCpan ``-BA`` run
    naturally produces affinity + presentation rows interleaved.
    ``n_flank`` / ``c_flank`` are carried through when present.
    """
    return from_predictions(preds)


# NetMHC-family tools embed their version in the stdout preamble,
# e.g. "NetMHCpan version 4.1b" or "# NetMHCstabpan version 1.0".
# Capture the token after "version" (ignoring surrounding whitespace
# and case) — this is the stamp we put in predictor_version.
_NETMHC_VERSION_RE = re.compile(
    r"(?:NetMHCpan|NetMHCIIpan|NetMHCcons|NetMHCstabpan|NetMHC)\s+version\s+(\S+)",
    re.IGNORECASE,
)


def _version_from_header(text: str) -> Optional[str]:
    """Parse a NetMHC-family version string (e.g. ``"4.1b"``) from
    the stdout preamble.  Returns ``None`` if no version line found.

    Searches the first 10kB of the text; NetMHC tools put the version
    line within the first ~100 lines but the argument-dump preamble
    before it can stretch to several KB when verbose flags are set."""
    m = _NETMHC_VERSION_RE.search(text[:10000])
    return m.group(1) if m else None


def _explode_mhcflurry_kinds(df: pd.DataFrame) -> pd.DataFrame:
    """Convert wide-format mhcflurry output into one row per
    ``(peptide, allele, kind)``.

    mhcflurry's class1_presentation pipeline emits up to three kinds
    in a single CSV row:

    - ``pMHC_affinity``: ``mhcflurry_affinity`` (nM) +
      ``mhcflurry_affinity_percentile``
    - ``pMHC_presentation``: ``mhcflurry_presentation_score`` +
      ``mhcflurry_presentation_percentile``
    - ``antigen_processing``: ``mhcflurry_processing_score``

    Rows whose columns for a given kind are all NaN are skipped — so
    an affinity-only CSV (no presentation columns) produces only the
    ``pMHC_affinity`` rows, and vice versa.
    """
    # (kind, affinity_col, rank_col, score_col) — None = N/A for that kind.
    kind_specs = [
        ("pMHC_affinity",
         "mhcflurry_affinity",
         "mhcflurry_affinity_percentile",
         None),
        ("pMHC_presentation",
         None,
         "mhcflurry_presentation_percentile",
         "mhcflurry_presentation_score"),
        ("antigen_processing",
         None,
         None,
         "mhcflurry_processing_score"),
    ]
    # Provenance / context columns that round-trip with every kind.
    # mhcflurry's predict output emits n_flank / c_flank when the
    # processing model is active; source_sequence_name + offset when
    # called via predict-scan on full proteins; sample_name for
    # multi-sample CSVs.  'offset' is renamed to 'peptide_offset' to
    # match topiary's canonical column naming.
    base_col_aliases = {
        "peptide": "peptide",
        "allele": "allele",
        "peptide_length": "peptide_length",
        "source_sequence_name": "source_sequence_name",
        "offset": "peptide_offset",
        "peptide_offset": "peptide_offset",
        "n_flank": "n_flank",
        "c_flank": "c_flank",
        "sample_name": "sample_name",
    }

    import numpy as np

    if df.empty:
        return df.head(0)

    present_base = [
        (source, target)
        for source, target in base_col_aliases.items()
        if source in df.columns
    ]
    # Keep first source when both 'offset' and 'peptide_offset' exist (matching
    # dict insertion semantics where later key overwrites earlier key).
    dedup_base: dict[str, str] = {}
    for source, target in present_base:
        dedup_base[target] = source

    n_rows = len(df)
    row_positions = np.arange(n_rows, dtype=np.int64)
    parts: list[pd.DataFrame] = []
    n_kinds = len(kind_specs)
    for kind_idx, (kind, aff_col, rank_col, score_col) in enumerate(kind_specs):
        present_cols = [
            c for c in (aff_col, rank_col, score_col)
            if c is not None and c in df.columns
        ]
        if not present_cols:
            continue
        mask = df[present_cols].notna().any(axis=1).to_numpy(copy=False)
        if not bool(mask.any()):
            continue
        idx = row_positions[mask]
        data: dict[str, Any] = {
            target: df[source].to_numpy(copy=False)[idx]
            for target, source in dedup_base.items()
        }
        data["kind"] = kind
        if kind == "antigen_processing":
            data["allele"] = ""
        aff_vals = df[aff_col].to_numpy(copy=False)[idx] if aff_col and aff_col in df.columns else None
        rank_vals = df[rank_col].to_numpy(copy=False)[idx] if rank_col and rank_col in df.columns else None
        score_vals = df[score_col].to_numpy(copy=False)[idx] if score_col and score_col in df.columns else None
        data["affinity"] = aff_vals
        data["percentile_rank"] = rank_vals
        data["score"] = score_vals
        data["value"] = aff_vals if kind == "pMHC_affinity" else score_vals
        data["_explode_order"] = idx * n_kinds + kind_idx
        parts.append(pd.DataFrame(data))

    if not parts:
        return df.head(0)
    combined = pd.concat(parts, ignore_index=True)
    combined = combined.sort_values("_explode_order", kind="mergesort").drop(
        columns=["_explode_order"]
    ).reset_index(drop=True)
    return combined


def mhcflurry_composite_version() -> str:
    """Compose mhcflurry's package version + active model-release
    identifier into a single string for :attr:`CachedPredictor.predictor_version`.

    Returns a string like ``"2.2.1+release-2.2.0"`` — the Python
    package version joined to the mhcflurry model-data release
    currently configured via ``mhcflurry-downloads fetch``. This is
    official-release provenance, not a checksum of the weights.

    Delegates to mhctools' public implementation, also used when loading
    live models. Custom/default-overridden model paths require explicit
    provenance rather than inheriting the official release label.

    Raises
    ------
    RuntimeError
        If mhcflurry isn't installed, or no model release is configured
        (run ``mhcflurry-downloads fetch`` first).
    """
    from mhctools import mhcflurry_composite_version as compose_version

    try:
        return compose_version()
    except RuntimeError as error:
        raise PredictorSetupError(str(error)) from error
