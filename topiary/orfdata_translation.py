"""ORFdata translation efficiency table loading and on-the-fly prediction (#936, #946, #1012).

Extracted from :mod:`topiary.protein_synthesis` to separate external ``orfdata``
release lookup, panel resolution, and RiboNN/SimpleTE scoring from core
unit-typed transcript abundance aggregation. Public entry points remain
re-exported from :mod:`topiary.protein_synthesis` and :mod:`topiary`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pyensembl import normalize_species_name

from .protein_synthesis import (
    DEFAULT_TRANSLATION_EFFICIENCY_ALPHA,
    LINEAR_TRANSLATION_RATE_UNITS,
    LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
    LN_TRANSLATION_EFFICIENCY_COLUMN,
    LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN,
    LN_TRANSLATION_EFFICIENCY_UNITS,
    LOG2_TRANSLATION_EFFICIENCY_COLUMN,
    LOG2_TRANSLATION_EFFICIENCY_UNITS,
    RELATIVE_TRANSLATION_WEIGHT_COLUMN,
    TRANSLATION_RATE_COLUMN,
    _LOG2_TRANSLATION_EFFICIENCY_COLUMN_CANDIDATES,
    _TRANSCRIPT_ID_CANDIDATES,
    _TRANSLATION_RATE_COLUMN_CANDIDATES,
    _coerce_ensembl_release_int,
    _extract_ensembl_release,
    _extract_single_string_meta,
    _extract_translation_units,
    _find_column_optional,
    _format_versioned_transcript_id,
    _normalize_translation_units,
    _pick_column,
    _split_transcript_id_and_version,
    _validate_finite_number,
    normalize_transcript_id,
)

def _resolve_orfdata_attr(orfdata_mod: Any, *names: str) -> Any:
    """Look up a function/symbol on top-level ``orfdata`` or ``orfdata.translation``."""
    for name in names:
        val = getattr(orfdata_mod, name, None)
        if val is not None:
            return val
    try:
        submod = getattr(orfdata_mod, "translation", None)
        if submod is None and getattr(orfdata_mod, "__file__", None):
            import importlib

            submod = importlib.import_module("orfdata.translation")
    except Exception:
        submod = None
    if submod is not None:
        for name in names:
            val = getattr(submod, name, None)
            if val is not None:
                return val
    return None


def _resolve_orfdata_scope(
    orfdata_mod: Any,
    norm_species: str,
    assembly: str | None,
    ensembl_release: int | None,
) -> tuple[str, int]:
    """Resolve explicit or uniquely pinned (assembly, ensembl_release) for orfdata."""
    if assembly is not None and ensembl_release is not None:
        clean_asm = assembly.strip()
        if not clean_asm:
            raise ValueError("assembly must be a non-empty string.")
        return clean_asm, ensembl_release

    releases_fn = _resolve_orfdata_attr(orfdata_mod, "translation_releases")
    if releases_fn is None:
        raise ValueError(
            "Explicit assembly and ensembl_release are required for "
            "orfdata.load_translation_table()."
        )
    candidates = []
    for entry in releases_fn():
        entry_sp = normalize_species_name(str(entry.get("species", "")))
        if entry_sp != norm_species:
            continue
        if assembly is not None and str(entry.get("assembly", "")) != assembly.strip():
            continue
        if ensembl_release is not None and int(entry.get("ensembl_release", -1)) != ensembl_release:
            continue
        candidates.append((str(entry["assembly"]), int(entry["ensembl_release"])))
    unique = sorted(set(candidates))
    if len(unique) == 1:
        return unique[0]
    if not unique:
        raise ValueError(
            f"No pinned orfdata translation release matches species={norm_species!r}, "
            f"assembly={assembly!r}, ensembl_release={ensembl_release!r}."
        )
    raise ValueError(
        f"Multiple pinned orfdata translation releases match species={norm_species!r}: "
        f"{unique}. Specify assembly=... and ensembl_release=... explicitly."
    )


_PANEL_PREFIXES = (
    "ln_translation_efficiency_residual_",
    "ln_translation_efficiency_",
    "translation_efficiency_residual_",
    "translation_efficiency_",
    "te_",
)


def _strip_panel_prefix(name: str) -> str:
    for prefix in _PANEL_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def _resolve_panel_name(panel: str | None, cell_type: str | None) -> str:
    if panel is not None and cell_type is not None:
        p_clean = panel.strip()
        c_clean = cell_type.strip()
        if _strip_panel_prefix(p_clean) != _strip_panel_prefix(c_clean):
            raise ValueError(
                f"Conflicting panel={panel!r} and cell_type={cell_type!r}; pass only one."
            )
    selected = panel if panel is not None else cell_type
    if selected is None:
        return "mean"
    cleaned = selected.strip()
    if not cleaned or cleaned.lower() == "mean":
        return "mean"
    return cleaned


def load_orfdata_translation_table(
    species: str = "human",
    *,
    assembly: str | None = None,
    ensembl_release: int | None = None,
    panel: str | None = None,
    cell_type: str | None = None,
    download: bool = False,
    cache_root: str | Path | None = None,
    path: str | Path | None = None,
    alpha: float | None = None,
) -> pd.DataFrame:
    """Load precomputed transcript-level translation predictions from ``orfdata``.

    Connects to ``orfdata>=0.85.0``'s :func:`orfdata.load_translation_table`
    (RiboNN precomputed reference tables with
    ``units="ln_compositional_regression_residual"`` or ``orfdata 0.85.x``
    ``"compositional_regression_residual"``), while supporting tables in
    ``units="ln_translation_efficiency"`` (``exp(alpha * score)``),
    ``units="log2_translation_efficiency"`` (``2^(alpha * score)``), and
    ``units="linear_translation_rate"`` (or ``"linear_rate"``).

    Unit semantics:

    - For ``units="ln_compositional_regression_residual"`` (also accepting
      ``orfdata 0.85.x`` ``"compositional_regression_residual"``): preserves
      the native transcript score in ``ln_translation_efficiency_residual`` and
      computes dimensionless
      ``relative_translation_weight = exp(ln_translation_efficiency_residual)``.
      Does **not** apply ``2^(alpha * score)`` or claim an independently
      calibrated absolute ``translation_rate``. Pass the returned DataFrame
      directly to ``predict_protein_synthesis_rate(..., transcript_translation=table)``.
    - For ``units="ln_translation_efficiency"`` (UTR-LM translation efficiency
      heads, Cao-RF, MTtrans Ribo-seq tasks): preserves
      ``ln_translation_efficiency`` and computes
      ``translation_rate = exp(alpha * score)``.
    - For ``units="log2_translation_efficiency"`` (classical paired Ribo-seq
      ``log2(RPF / mRNA)``): preserves ``log2_translation_efficiency`` and
      computes ``translation_rate = 2^(alpha * score)``.
    - Preserves ``transcript_version``, ``versioned_transcript_id``,
      ``unavailable_reason``, ``missing_5utr``, ``transfer``, ``species``,
      ``assembly``, ``ensembl_release``, ``model``, ``model_version``,
      ``units``, and ``panel`` so version checks happen before Ensembl
      version stripping.
    - Rejects ``units="linear_mean_ribosome_load"`` / ``"mean_ribosome_load"``,
      unknown score ``units``, unknown tissue panels, and release or assembly
      mismatches.

    Parameters
    ----------
    species : str, default "human"
        Species name normalized via ``pyensembl.normalize_species_name``
        (e.g. ``"human"``, ``"mouse"``, ``"dog"``).
    assembly : str, optional
        Genome assembly (e.g. ``"GRCh38"``, ``"GRCm39"``, ``"ROS_Cfam_1.0"``).
        Auto-resolved only when ``orfdata.translation_releases()`` has a single
        unambiguous release for *species* (and required when *path* is supplied).
    ensembl_release : int, optional
        Ensembl release number (e.g. ``115``).
    panel : str, optional
        Tissue / cell-line panel to select (e.g. ``"HepG2"``, ``"K562"``,
        ``"ln_translation_efficiency_residual_HepG2"``, or upstream
        ``"te_HepG2"``). Defaults to ``"mean"``.
    cell_type : str, optional
        Alias for *panel*.
    download : bool, default False
        Forwarded to ``orfdata.load_translation_table(download=...)``.
    cache_root : str or Path, optional
        Optional DataCache root override forwarded to ``orfdata``.
    path : str or Path, optional
        Optional local Parquet file path forwarded to
        ``orfdata.load_translation_table(path=...)``.
    alpha : float, optional
        Scaling exponent valid only for ``log2_translation_efficiency``
        (``2^(alpha * score)``) or ``ln_translation_efficiency``
        (``exp(alpha * score)``) tables. Rejected on
        ``ln_compositional_regression_residual`` and
        ``linear_translation_rate`` tables.

    Returns
    -------
    pandas.DataFrame
        Normalized transcript-level DataFrame ready for
        :func:`predict_protein_synthesis_rate` /
        :func:`attach_protein_synthesis_rate`.

    Raises
    ------
    NotImplementedError
        If the installed ``orfdata`` package does not expose
        ``load_translation_table`` (requires ``orfdata>=0.85.0``).
    ValueError
        On ``linear_mean_ribosome_load`` / ``mean_ribosome_load`` or unknown
        score ``units``, unknown panel names, or scope mismatches.
    """
    import orfdata

    norm_species = normalize_species_name(species)
    selected_panel = _resolve_panel_name(panel, cell_type)
    if ensembl_release is not None:
        ensembl_release = _coerce_ensembl_release_int(ensembl_release, label="requested")
    alpha_val = (
        DEFAULT_TRANSLATION_EFFICIENCY_ALPHA
        if alpha is None
        else _validate_finite_number("alpha", alpha)
    )
    custom_alpha = alpha is not None and not math.isclose(
        alpha_val, DEFAULT_TRANSLATION_EFFICIENCY_ALPHA, rel_tol=0.0, abs_tol=1e-12
    )

    table_loader = _resolve_orfdata_attr(orfdata, "load_translation_table")
    if table_loader is not None:
        include_tissues = selected_panel != "mean"
        if path is not None:
            if assembly is None or ensembl_release is None:
                raise ValueError(
                    "Explicit assembly and ensembl_release are required when loading a "
                    "local translation table path."
                )
            resolved_assembly, resolved_release = assembly.strip(), ensembl_release
        else:
            resolved_assembly, resolved_release = _resolve_orfdata_scope(
                orfdata, norm_species, assembly, ensembl_release
            )
        load_kwargs: dict[str, Any] = {
            "species": norm_species,
            "assembly": resolved_assembly,
            "ensembl_release": resolved_release,
            "include_tissues": include_tissues,
        }
        if path is not None:
            load_kwargs["path"] = path
        else:
            load_kwargs["download"] = download
            if cache_root is not None:
                load_kwargs["cache_root"] = cache_root
        loaded = table_loader(**load_kwargs)
        raw_df = (
            loaded.frame.reset_index(drop=True)
            if hasattr(loaded, "frame") and isinstance(loaded.frame, pd.DataFrame)
            else loaded
        )
        if not isinstance(raw_df, pd.DataFrame):
            raise TypeError(
                f"orfdata.load_translation_table returned {type(loaded).__name__}, "
                "expected TranslationTable or DataFrame."
            )
        return _normalize_orfdata_translation_frame(
            raw_df,
            species=norm_species,
            assembly=resolved_assembly,
            ensembl_release=resolved_release,
            selected_panel=selected_panel,
            alpha=alpha,
        )

    # Compatibility path for older or custom/mocked orfdata exposing
    # load_translation_rate / load_translation_efficiency.
    legacy_loader = getattr(orfdata, "load_translation_rate", None) or getattr(
        orfdata, "load_translation_efficiency", None
    )
    if legacy_loader is None:
        raise NotImplementedError(
            f"Installed orfdata {getattr(orfdata, '__version__', 'unknown')} does not expose "
            "load_translation_table() (requires orfdata>=0.85.0; tracked in #936 / "
            "openvax/orfdata#282). Upgrade orfdata or pass "
            "transcript_translation=... with translation_units=... directly to "
            "predict_protein_synthesis_rate()."
        )
    legacy_kwargs: dict[str, Any] = {"species": norm_species}
    if ensembl_release is not None:
        legacy_kwargs["ensembl_release"] = ensembl_release
    if selected_panel != "mean":
        legacy_kwargs["cell_type"] = selected_panel
    table = legacy_loader(**legacy_kwargs)
    if not isinstance(table, pd.DataFrame):
        raise TypeError(
            f"orfdata translation loader returned {type(table).__name__}, expected DataFrame."
        )
    stated_units_raw = _extract_translation_units(table, label="orfdata translation table")
    if stated_units_raw is not None:
        stated_units = _normalize_translation_units(
            stated_units_raw,
            context="orfdata translation table",
            allow_relative_weight=False,
        )
        if stated_units in (
            LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
            LN_TRANSLATION_EFFICIENCY_UNITS,
        ):
            return _normalize_orfdata_translation_frame(
                table,
                species=norm_species,
                assembly=assembly,
                ensembl_release=ensembl_release,
                selected_panel=selected_panel,
                alpha=alpha,
            )

    id_col = _pick_column(table, None, _TRANSCRIPT_ID_CANDIDATES, label="orfdata transcript_id")
    out = table.copy()
    if id_col != "transcript_id":
        out["transcript_id"] = out[id_col]
    out["transcript_id"] = out["transcript_id"].map(normalize_transcript_id)

    explicit_panel = None if selected_panel == "mean" else selected_panel
    rate_col = (
        _find_column_optional(
            out, None, _TRANSLATION_RATE_COLUMN_CANDIDATES, label="orfdata translation_rate"
        )
        if explicit_panel is None
        else None
    )
    log2_col = _find_column_optional(
        out,
        explicit_panel,
        _LOG2_TRANSLATION_EFFICIENCY_COLUMN_CANDIDATES,
        label="orfdata log2_translation_efficiency",
    )

    if explicit_panel is not None or custom_alpha:
        if log2_col is None:
            if custom_alpha and rate_col is not None:
                raise ValueError(
                    f"alpha={alpha_val} cannot be applied when orfdata returns only linear "
                    f"{rate_col!r} without a log2_translation_efficiency column."
                )
            log2_col = _pick_column(
                out,
                explicit_panel,
                _LOG2_TRANSLATION_EFFICIENCY_COLUMN_CANDIDATES,
                label="orfdata log2_translation_efficiency",
            )
        out[LOG2_TRANSLATION_EFFICIENCY_COLUMN] = pd.to_numeric(out[log2_col], errors="coerce")
        out[TRANSLATION_RATE_COLUMN] = np.power(
            2.0, alpha_val * out[LOG2_TRANSLATION_EFFICIENCY_COLUMN]
        )
        out.attrs = dict(table.attrs)
        out.attrs["units"] = LOG2_TRANSLATION_EFFICIENCY_UNITS
        out.attrs["translation_score_units"] = LOG2_TRANSLATION_EFFICIENCY_UNITS
        out.attrs["topiary_translation_efficiency_alpha"] = alpha_val
    elif rate_col is not None:
        out[TRANSLATION_RATE_COLUMN] = pd.to_numeric(out[rate_col], errors="coerce")
        out.attrs = dict(table.attrs)
        out.attrs["units"] = LINEAR_TRANSLATION_RATE_UNITS
        out.attrs["translation_score_units"] = LINEAR_TRANSLATION_RATE_UNITS
    else:
        log2_col = _pick_column(
            out,
            None,
            _LOG2_TRANSLATION_EFFICIENCY_COLUMN_CANDIDATES,
            label="orfdata log2_translation_efficiency",
        )
        out[LOG2_TRANSLATION_EFFICIENCY_COLUMN] = pd.to_numeric(out[log2_col], errors="coerce")
        out[TRANSLATION_RATE_COLUMN] = np.power(
            2.0, alpha_val * out[LOG2_TRANSLATION_EFFICIENCY_COLUMN]
        )
        out.attrs = dict(table.attrs)
        out.attrs["units"] = LOG2_TRANSLATION_EFFICIENCY_UNITS
        out.attrs["translation_score_units"] = LOG2_TRANSLATION_EFFICIENCY_UNITS
        out.attrs["topiary_translation_efficiency_alpha"] = alpha_val

    if ensembl_release is not None:
        stated = _extract_ensembl_release(out, label="orfdata translation table")
        if stated is not None and stated != ensembl_release:
            raise ValueError(
                f"orfdata translation table Ensembl release {stated} does not match "
                f"requested release {ensembl_release}."
            )
    return out


def _normalize_orfdata_translation_frame(
    raw_df: pd.DataFrame,
    *,
    species: str,
    assembly: str | None,
    ensembl_release: int | None,
    selected_panel: str,
    alpha: float | None,
) -> pd.DataFrame:
    """Validate scope/units and convert a released orfdata translation frame."""
    stated_units_raw = _extract_translation_units(raw_df, label="orfdata translation table")
    if stated_units_raw is None:
        raise ValueError(
            "orfdata translation table is missing required 'units' metadata."
        )
    stated_units = _normalize_translation_units(
        stated_units_raw,
        context="orfdata translation table",
        allow_relative_weight=False,
    )

    stated_species = _extract_single_string_meta(
        raw_df,
        keys=("species",),
        label="orfdata translation table",
        field_name="species",
        normalize_species=True,
    )
    if stated_species is not None and stated_species != species:
        raise ValueError(
            f"orfdata translation table species {stated_species!r} does not match "
            f"requested species {species!r}."
        )
    stated_assembly = _extract_single_string_meta(
        raw_df,
        keys=("assembly",),
        label="orfdata translation table",
        field_name="assembly",
    )
    if assembly is not None and stated_assembly is not None and stated_assembly != assembly:
        raise ValueError(
            f"orfdata translation table assembly {stated_assembly!r} does not match "
            f"requested assembly {assembly!r}."
        )
    stated_release = _extract_ensembl_release(raw_df, label="orfdata translation table")
    if ensembl_release is not None and stated_release is not None and stated_release != ensembl_release:
        raise ValueError(
            f"orfdata translation table Ensembl release {stated_release} does not match "
            f"requested release {ensembl_release}."
        )

    out = raw_df.copy().reset_index(drop=True)
    id_col = _pick_column(out, None, _TRANSCRIPT_ID_CANDIDATES, label="orfdata transcript_id")
    ver_col = "transcript_version" if "transcript_version" in out.columns else None
    stables: list[str] = []
    versions: list[Any] = []
    versioned_ids: list[str] = []
    for raw_tid, raw_ver in zip(
        out[id_col].tolist(),
        out[ver_col].tolist() if ver_col is not None else [None] * len(out),
        strict=True,
    ):
        stable, ver = _split_transcript_id_and_version(raw_tid, raw_ver)
        stables.append(stable)
        versions.append(ver if ver is not None else pd.NA)
        versioned_ids.append(_format_versioned_transcript_id(stable, ver))
    out["transcript_id"] = stables
    out["transcript_version"] = versions
    out["versioned_transcript_id"] = versioned_ids

    if selected_panel == "mean":
        score_col = _pick_column(
            out,
            None,
            (
                "mean_ln_translation_efficiency_residual",
                "ln_translation_efficiency_residual",
                "mean_translation_efficiency_residual",
                "translation_efficiency_residual",
                "ln_translation_efficiency",
                "natural_log_translation_efficiency",
                "log2_translation_efficiency",
                "mean_predicted_te",
                "mean_te",
                "predicted_te",
                "te_residual",
                "te_log",
                "log_te",
            ),
            label="orfdata mean translation score",
        )
        panel_label = "mean"
    else:
        tissue_cols = sorted(
            str(c)
            for c in out.columns
            if isinstance(c, str) and any(c.startswith(prefix) for prefix in _PANEL_PREFIXES)
        )
        available_panels = sorted({_strip_panel_prefix(c) for c in tissue_cols})
        bare_panel = _strip_panel_prefix(selected_panel)
        matched_col: str | None = None
        for prefix in _PANEL_PREFIXES:
            candidate_col = f"{prefix}{bare_panel}"
            if candidate_col in out.columns:
                matched_col = candidate_col
                break
        if matched_col is None and selected_panel in out.columns:
            matched_col = selected_panel
        if matched_col is None:
            raise ValueError(
                f"Unknown orfdata translation panel {selected_panel!r}; "
                f"available tissue panels: {available_panels}."
            )
        score_col = matched_col
        panel_label = bare_panel

    out.attrs = dict(raw_df.attrs)
    if stated_units == LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS:
        if alpha is not None:
            raise ValueError(
                "alpha applies only to log translation efficiency ratio inputs, not "
                "units='ln_compositional_regression_residual' scores (which transform via "
                "exp(score) into dimensionless relative_translation_weight)."
            )
        scores = pd.to_numeric(out[score_col], errors="coerce").astype("float64")
        out[LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN] = scores
        out[RELATIVE_TRANSLATION_WEIGHT_COLUMN] = np.exp(scores).astype("float64")
    elif stated_units == LN_TRANSLATION_EFFICIENCY_UNITS:
        alpha_val = (
            DEFAULT_TRANSLATION_EFFICIENCY_ALPHA
            if alpha is None
            else _validate_finite_number("alpha", alpha)
        )
        scores = pd.to_numeric(out[score_col], errors="coerce").astype("float64")
        out[LN_TRANSLATION_EFFICIENCY_COLUMN] = scores
        out[TRANSLATION_RATE_COLUMN] = np.exp(alpha_val * scores).astype("float64")
        out.attrs["topiary_translation_efficiency_alpha"] = alpha_val
    elif stated_units == LOG2_TRANSLATION_EFFICIENCY_UNITS:
        alpha_val = (
            DEFAULT_TRANSLATION_EFFICIENCY_ALPHA
            if alpha is None
            else _validate_finite_number("alpha", alpha)
        )
        scores = pd.to_numeric(out[score_col], errors="coerce").astype("float64")
        out[LOG2_TRANSLATION_EFFICIENCY_COLUMN] = scores
        out[TRANSLATION_RATE_COLUMN] = np.power(2.0, alpha_val * scores).astype("float64")
        out.attrs["topiary_translation_efficiency_alpha"] = alpha_val
    else:
        if alpha is not None:
            raise ValueError(
                f"alpha={alpha} cannot be applied to linear_translation_rate translation tables."
            )
        rate_col = _pick_column(
            out, None, _TRANSLATION_RATE_COLUMN_CANDIDATES, label="orfdata translation_rate"
        )
        out[TRANSLATION_RATE_COLUMN] = pd.to_numeric(out[rate_col], errors="coerce").astype("float64")

    if "units" in out.columns:
        out["units"] = stated_units
    out["panel"] = panel_label
    out.attrs["species"] = stated_species or species
    if stated_assembly or assembly:
        out.attrs["assembly"] = stated_assembly or assembly
    if stated_release is not None or ensembl_release is not None:
        out.attrs["ensembl_release"] = (
            stated_release if stated_release is not None else ensembl_release
        )
    out.attrs["units"] = stated_units
    out.attrs["translation_score_units"] = stated_units
    out.attrs["panel"] = panel_label
    for meta_col in ("model", "model_version", "training_revision"):
        meta_val = _extract_single_string_meta(
            out, keys=(meta_col,), label="orfdata translation table", field_name=meta_col
        )
        if meta_val is not None:
            out.attrs[meta_col] = meta_val
    if "transfer" in out.columns and not out["transfer"].dropna().empty:
        transfers: set[bool] = set()
        for raw_val in out["transfer"].dropna().tolist():
            if isinstance(raw_val, (bool, np.bool_)):
                transfers.add(bool(raw_val))
            elif isinstance(raw_val, str):
                token = raw_val.strip().lower()
                if token in {"true", "1", "yes"}:
                    transfers.add(True)
                elif token in {"false", "0", "no"}:
                    transfers.add(False)
                else:
                    raise ValueError(f"Invalid boolean value in 'transfer' column: {raw_val!r}")
            elif isinstance(raw_val, (int, np.integer)) and raw_val in (0, 1):
                transfers.add(bool(raw_val))
            elif isinstance(raw_val, (float, np.floating)) and raw_val in (0.0, 1.0):
                transfers.add(bool(raw_val))
            else:
                raise ValueError(f"Invalid boolean value in 'transfer' column: {raw_val!r}")
        if len(transfers) == 1:
            out.attrs["transfer"] = next(iter(transfers))
    return out


def predict_orfdata_translation_weights(
    transcripts: pd.DataFrame,
    *,
    species: str = "human",
    panel: str | None = None,
    model: Any = None,
    model_mode: str = "auto",
    weight_alpha: float = 1.0,
    assembly: str | None = None,
    ensembl_release: int | None = None,
    download: bool = False,
    cache_root: str | Path | None = None,
) -> pd.DataFrame:
    """Score spliced mRNA transcripts with ``orfdata``'s CPU translation model into ``exp(score)`` weights.

    Validates each row before batch scoring so unscored transcripts (such as
    missing 5' UTRs or ambiguous nucleotides) remain in the output with
    explicit ``NaN`` scores and ``unavailable_reason`` rather than failing the
    entire batch. Preserves native ``ln_translation_efficiency_residual`` scores
    alongside dimensionless
    ``relative_translation_weight = exp(weight_alpha * ln_translation_efficiency_residual)``
    and scope metadata.

    Parameters
    ----------
    transcripts : pandas.DataFrame
        Unique transcript rows with ``transcript_id``, ``tx_sequence``,
        ``utr5_size``, and ``cds_size`` (in nucleotides, including the terminal
        stop codon in ``cds_size``).
    species : str, default "human"
        Target species (e.g. ``"human"``, ``"mouse"``, ``"dog"``, or any
        non-human mammal supported via ``model_mode="joint"`` / ``"auto"``).
    panel : str, optional
        Cell-line panel column (e.g. ``"HepG2"``, ``"K562"``). Defaults to
        ``"mean"``. Not valid for cross-species transfer.
    model : object, optional
        Preloaded ``orfdata`` CPU translation model reused across worker
        batches. When omitted, loads via ``orfdata``.
    model_mode : {"auto", "simple", "joint"}, default "auto"
        Model variant selection: ``"simple"`` uses a single-species human or
        mouse fit; ``"joint"`` uses the joint human+mouse fit (averaging human
        and mouse mean residuals with ``transfer=True`` for other mammals such
        as dog); ``"auto"`` selects ``"simple"`` on human/mouse and ``"joint"``
        on other mammals.
    weight_alpha : float, default 1.0
        Optional damping exponent applied inside
        ``exp(weight_alpha * ln_translation_efficiency_residual)`` (for example
        ``0.5`` to dampen atypical-UTR somatic neoantigen variance).
    assembly : str, optional
        Optional genome assembly label recorded in provenance metadata.
    ensembl_release : int, optional
        Optional Ensembl release number recorded in provenance metadata.
    download : bool, default False
        Forwarded to ``orfdata`` model loading when *model* is not supplied.
    cache_root : str or Path, optional
        Optional DataCache root override forwarded to ``orfdata``.

    Returns
    -------
    pandas.DataFrame
        Transcript-level DataFrame with ``transcript_id``,
        ``transcript_version``, ``versioned_transcript_id``,
        ``ln_translation_efficiency_residual``,
        ``relative_translation_weight``, ``unavailable_reason``, and model /
        scope provenance columns and ``attrs``.
    """
    import orfdata

    if not isinstance(transcripts, pd.DataFrame):
        raise TypeError(
            f"transcripts must be a pandas DataFrame, got {type(transcripts).__name__}."
        )
    required_cols = {"transcript_id", "tx_sequence", "utr5_size", "cds_size"}
    missing_cols = sorted(required_cols - set(transcripts.columns))
    if missing_cols:
        raise ValueError(
            f"transcripts DataFrame missing required spliced-transcript columns: {missing_cols}."
        )
    if model_mode not in ("auto", "simple", "joint"):
        raise ValueError(
            f"model_mode must be 'auto', 'simple', or 'joint', got {model_mode!r}."
        )
    alpha_val = _validate_finite_number("weight_alpha", weight_alpha)
    if alpha_val < 0.0:
        raise ValueError(f"weight_alpha must be non-negative, got {weight_alpha!r}.")

    norm_species = normalize_species_name(species)
    native_map = {"homo_sapiens": "human", "mus_musculus": "mouse"}
    native_sp = native_map.get(norm_species)
    is_transfer = native_sp is None

    if model_mode == "simple" and is_transfer:
        raise ValueError(
            f"orfdata single-species CPU translation model supports human and mouse transcripts "
            f"(got species={species!r}); pass model_mode='joint' / 'auto' or use "
            "load_orfdata_translation_table() for cross-species transfer."
        )
    resolved_mode = (
        ("joint" if is_transfer else "simple") if model_mode == "auto" else model_mode
    )
    selected_panel = _resolve_panel_name(panel, None)
    if is_transfer and selected_panel != "mean":
        raise ValueError(
            f"Cross-species transfer for species={species!r} has no native tissue panels "
            f"(got panel={panel!r}); omit panel or pass panel='mean'."
        )
    if ensembl_release is not None:
        ensembl_release = _coerce_ensembl_release_int(ensembl_release, label="requested")

    if model is None:
        loader = _resolve_orfdata_attr(
            orfdata, "load_simple_translation_efficiency", "load_simple_te"
        )
        if loader is None:
            raise NotImplementedError(
                f"Installed orfdata {getattr(orfdata, '__version__', 'unknown')} does not expose "
                "a CPU translation model loader (requires orfdata>=0.85.0)."
            )
        load_kwargs: dict[str, Any] = {"download": download}
        if cache_root is not None:
            load_kwargs["cache_root"] = cache_root
        target_key = "joint" if resolved_mode == "joint" else str(native_sp)
        model = loader(target_key, **load_kwargs)

    exclusion_fn = _resolve_orfdata_attr(orfdata, "ribonn_exclusion")
    rows_df = transcripts.reset_index(drop=True).copy()
    if rows_df["transcript_id"].isna().any():
        raise ValueError("transcripts['transcript_id'] cannot contain missing values.")
    raw_tids = [str(v).strip() for v in rows_df["transcript_id"].tolist()]
    if any(not tid for tid in raw_tids):
        raise ValueError("transcripts['transcript_id'] cannot contain blank values.")
    if len(set(raw_tids)) != len(raw_tids):
        raise ValueError("transcripts['transcript_id'] values must be unique per batch.")

    reasons: list[str | None] = []
    valid_indices: list[int] = []
    cleaned_batch_rows: list[dict[str, Any]] = []
    for pos, (seq_raw, utr5_raw, cds_raw) in enumerate(
        zip(
            rows_df["tx_sequence"].tolist(),
            rows_df["utr5_size"].tolist(),
            rows_df["cds_size"].tolist(),
            strict=True,
        )
    ):
        if not isinstance(seq_raw, str) or not seq_raw.strip():
            reasons.append("missing_sequence")
            continue
        seq = seq_raw.strip().upper().replace("U", "T")
        if (
            isinstance(utr5_raw, (bool, np.bool_))
            or isinstance(cds_raw, (bool, np.bool_))
            or pd.isna(utr5_raw)
            or pd.isna(cds_raw)
        ):
            reasons.append("incomplete_cds")
            continue
        try:
            utr5_f = float(utr5_raw)
            cds_f = float(cds_raw)
        except (TypeError, ValueError):
            reasons.append("incomplete_cds")
            continue
        if (
            not math.isfinite(utr5_f)
            or not math.isfinite(cds_f)
            or not utr5_f.is_integer()
            or not cds_f.is_integer()
        ):
            reasons.append("incomplete_cds")
            continue
        utr5_int = int(utr5_f)
        cds_int = int(cds_f)
        if utr5_int < 0 or cds_int <= 0 or utr5_int + cds_int > len(seq):
            reasons.append("incomplete_cds")
            continue
        if exclusion_fn is not None:
            try:
                reason = exclusion_fn(seq, utr5_int, utr5_int + cds_int, norm_species)
            except ValueError:
                # Non-human/mouse/dog mammals still check 15-nt leader and canonical CDS via human rules.
                if utr5_int < 15:
                    reason = "missing_5utr"
                else:
                    reason = exclusion_fn(seq, utr5_int, utr5_int + cds_int, "homo_sapiens")
            if reason is not None:
                reasons.append(str(reason))
                continue
        reasons.append(None)
        valid_indices.append(pos)
        cleaned_batch_rows.append({
            "transcript_id": raw_tids[pos],
            "tx_sequence": seq,
            "utr5_size": utr5_int,
            "cds_size": cds_int,
        })

    mean_candidates = (
        "mean_ln_translation_efficiency_residual",
        "mean_translation_efficiency_residual",
        "mean_translation_efficiency",
        "mean_te",
    )

    residual_scores = np.full(len(rows_df), np.nan, dtype="float64")
    human_transfer_scores: np.ndarray | None = (
        np.full(len(rows_df), np.nan, dtype="float64") if is_transfer else None
    )
    mouse_transfer_scores: np.ndarray | None = (
        np.full(len(rows_df), np.nan, dtype="float64") if is_transfer else None
    )
    if cleaned_batch_rows:
        batch_df = pd.DataFrame(cleaned_batch_rows)
        if is_transfer:
            pred_human = model.predict(batch_df, species="human")
            pred_mouse = model.predict(batch_df, species="mouse")
            h_col = next((c for c in mean_candidates if c in pred_human.columns), None)
            m_col = next((c for c in mean_candidates if c in pred_mouse.columns), None)
            if h_col is None or m_col is None:
                raise ValueError(
                    "orfdata CPU translation model prediction frame missing mean score column "
                    f"(tried {mean_candidates})."
                )
            h_vals = pd.to_numeric(pred_human[h_col], errors="coerce").to_numpy(dtype="float64")
            m_vals = pd.to_numeric(pred_mouse[m_col], errors="coerce").to_numpy(dtype="float64")
            assert human_transfer_scores is not None and mouse_transfer_scores is not None
            for out_idx, hv, mv in zip(valid_indices, h_vals, m_vals, strict=True):
                human_transfer_scores[out_idx] = hv
                mouse_transfer_scores[out_idx] = mv
                residual_scores[out_idx] = 0.5 * (hv + mv)
            panel_label = "mean"
        else:
            try:
                pred_df = model.predict(batch_df, species=native_sp)
            except TypeError:
                pred_df = model.predict(batch_df)
            if selected_panel == "mean":
                score_col = next((c for c in mean_candidates if c in pred_df.columns), None)
                if score_col is None:
                    raise ValueError(
                        "orfdata CPU translation model prediction frame missing mean score column "
                        f"(tried {mean_candidates}); available: {list(pred_df.columns)}"
                    )
                panel_label = "mean"
            else:
                bare = _strip_panel_prefix(selected_panel)
                if bare in pred_df.columns:
                    score_col = bare
                    panel_label = bare
                elif selected_panel in pred_df.columns:
                    score_col = selected_panel
                    panel_label = bare
                else:
                    avail = [
                        str(c)
                        for c in pred_df.columns
                        if c not in mean_candidates
                    ]
                    raise ValueError(
                        f"Unknown orfdata CPU translation model panel {selected_panel!r}; "
                        f"available panels: {avail}."
                    )
            scored_vals = pd.to_numeric(pred_df[score_col], errors="coerce").to_numpy(dtype="float64")
            for out_idx, val in zip(valid_indices, scored_vals, strict=True):
                residual_scores[out_idx] = val
    else:
        panel_label = "mean" if selected_panel == "mean" else _strip_panel_prefix(selected_panel)

    stables: list[str] = []
    versions: list[Any] = []
    versioned_ids: list[str] = []
    for raw_tid in raw_tids:
        stable, ver = _split_transcript_id_and_version(raw_tid)
        stables.append(stable)
        versions.append(ver if ver is not None else pd.NA)
        versioned_ids.append(_format_versioned_transcript_id(stable, ver))

    model_name = str(getattr(model, "name", resolved_mode))
    model_version = str(getattr(model, "model_version", ""))
    training_revision = getattr(model, "training_revision", None)

    out_dict: dict[str, Any] = {
        "transcript_id": stables,
        "transcript_version": versions,
        "versioned_transcript_id": versioned_ids,
        LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN: residual_scores,
        RELATIVE_TRANSLATION_WEIGHT_COLUMN: np.exp(alpha_val * residual_scores).astype("float64"),
        "unavailable_reason": [r if r is not None else pd.NA for r in reasons],
        "species": norm_species,
        "model": model_name,
        "model_version": model_version,
        "training_revision": training_revision if training_revision is not None else pd.NA,
        "units": LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
        "panel": panel_label,
        "transfer": is_transfer,
    }
    if is_transfer and human_transfer_scores is not None and mouse_transfer_scores is not None:
        out_dict["human_mean_ln_translation_efficiency_residual"] = human_transfer_scores
        out_dict["mouse_mean_ln_translation_efficiency_residual"] = mouse_transfer_scores
    out = pd.DataFrame(out_dict)
    if assembly is not None:
        out["assembly"] = assembly.strip()
    if ensembl_release is not None:
        out["ensembl_release"] = ensembl_release
    out.attrs = {
        "species": norm_species,
        "model": model_name,
        "model_version": model_version,
        "units": LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
        "translation_score_units": LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
        "panel": panel_label,
        "transfer": is_transfer,
        "topiary_translation_weight_alpha": alpha_val,
    }
    if training_revision is not None:
        out.attrs["training_revision"] = training_revision
    if assembly is not None:
        out.attrs["assembly"] = assembly.strip()
    if ensembl_release is not None:
        out.attrs["ensembl_release"] = ensembl_release
    return out


