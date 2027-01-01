"""End-to-end whole-proteome prediction orchestrator (``topiary.proteome.predict_proteome``, #956).

Connects all five stages into one composable, resumable, species-general Python API:

1. **Corpus & Multi-Context Extraction** (:mod:`topiary.proteome.corpus`):
   exact species/Ensembl release, optional ``orfdata`` ncORFs/viral catalogs,
   custom FASTA/GTF, or pre-extracted somatic ``--input-peptides``.
2. **Transcript Translation Efficiency & RNA Expression**
   (:mod:`topiary.protein_synthesis`, :mod:`topiary.rna`):
   loads or scores ``orfdata`` translation tables / CPU models (``simple`` on
   human/mouse, ``joint`` cross-species transfer on other mammals, or optional
   ``ribonn``), sample transcript/gene TPM, or OncoRef cancer-type cohort
   proxies using Topiary's explicit ``ln_`` / ``log2_`` / ``linear_`` and
   ``*_rate`` vocabulary.
3. **Multi-Model pMHC & Antigen Processing Sweep**
   (:mod:`topiary.proteome.execution`):
   executes via ``runplz`` (``backend="auto"`` -> Modal/cloud when configured)
   or local ``mhctools.hardware`` with declarative capability envelopes,
   Class I presentation+affinity prefiltering, candidate-allele masks,
   on-the-fly 10k reference ``%Rank`` calibration, and incremental per-wave
   Parquet checkpointing.
4. **Peptide-Level Abundance Aggregation & Optional Ranking**:
   aggregates ``peptide_tpm`` and ``relative_protein_synthesis_rate`` /
   ``protein_synthesis_rate`` across all encoding coding transcripts (or
   inherits wildtype-transcript translation weights in ``--input-peptides``
   mode) and optionally evaluates Topiary DSL rankings.
5. **Normalized Parquet Archive & Optional Flat Materializer**
   (:mod:`topiary.proteome.archive`):
   writes atomic ``manifest.json`` and returns :class:`ProteomeArchive` (or
   :class:`ProteomeExecutionPlan` when ``dry_run=True``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import resource
import shutil
import sys
import time
from typing import Any, Literal

import numpy as np
import pandas as pd
from pyensembl import normalize_species_name

from .. import __version__ as TOPIARY_VERSION
from ..protein_synthesis import (
    ALT_PROTEIN_SYNTHESIS_RATE_COLUMN,
    LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
    LN_TRANSLATION_EFFICIENCY_COLUMN,
    LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN,
    LOG2_TRANSLATION_EFFICIENCY_COLUMN,
    PEPTIDE_TPM_COLUMN,
    PROTEIN_SYNTHESIS_RATE_COLUMN,
    RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN,
    RELATIVE_TRANSLATION_WEIGHT_COLUMN,
    TRANSLATION_RATE_COLUMN,
    load_orfdata_translation_table,
    normalize_transcript_id,
    predict_orfdata_translation_weights,
    prepare_transcript_abundance,
)
from ..ranking.kinds import stated_values
from ..rna.expression_loader import load_expression
from ..rna.gene_expression import load_gene_expression
from ..rna.proxy_expression import load_cohort_proxy_expression
from .alleles import (
    AllelePanelResolution,
    CellLineProfile,
    build_allele_catalog_frame,
    build_sample_catalog_frame,
    load_cell_line_multi_omic_expression_batch,
    load_hitlist_cell_line_ligands_batch,
    load_sample_genotypes_file,
    lookup_hitlist_cell_line_ms_studies_batch,
    resolve_allele_panels,
    resolve_cell_line_profile,
)
from .archive import (
    VALID_FLOAT_PRECISIONS,
    ProteomeArchive,
    _attach_sample_bulk_proteomics,
    alleles_parquet_path,
    clear_archive_artifacts,
    clear_calibration_artifacts,
    materialize_sample_table,
    pmhc_parquet_path,
    pmhc_predictor_dir,
    flank_exclusions_path,
    processing_parquet_path,
    read_manifest,
    sample_expression_parquet_path,
    samples_parquet_path,
    work_dir_path,
    write_json_atomic,
    write_parquet_atomic,
)
from .corpus import (
    ProteomeCorpus,
    extract_peptide_contexts,
    load_proteome_corpus,
    sha256_file,
    stream_peptide_contexts_to_parquet,
)
from .dashboard import ProteomeProgressTracker
from .cloud_dag import (
    build_runplz_wave_specs,
    dispatch_runplz_dag,
    make_runplz_group_id,
)
from .local_execution import (
    build_adaptive_prefilter,
    build_candidate_allele_mask,
    is_predictor_complete_in_archive,
    load_calibrator_from_archive,
    release_predictor_gpu_memory,
    run_haplotype_predictor_local,
    run_predictor_local,
)
from .planning import (
    CLASS1_ONLY_MODEL_PRESETS,
    CLASS2_ONLY_MODEL_PRESETS,
    DEFAULT_CLASS1_LENGTHS,
    DEFAULT_CLASS2_LENGTHS,
    PredictorCapability,
    ProteomeExecutionPlan,
    _estimate_per_predictor_stats_from_large_contexts,
    allowed_lengths_for_capability,
    build_allele_compatibility_matrix,
    build_wave_schedule,
    estimate_proteome_context_counts,
    filter_contexts_for_capability,
    resolve_execution_backend,
    resolve_predictor_capability,
    resolve_predictor_list,
    resolve_required_flank_length,
    should_use_local_fast_path,
)
from .qc import (
    audit_allele_depletion,
    audit_tryptic_contamination,
    normalize_excluded_alleles,
    parse_allele_weights,
    validate_allele_exclusion_and_weights,
)
from .scheduling import (
    PilotCalibrationReport,
    PilotWaveMeasurement,
    ProteomeCostAndScheduleEstimate,
    calibrate_estimate_from_pilot,
    estimate_proteome_cost_and_schedule,
    format_pilot_report,
)
from .storage import (
    ProteomeStorageTarget,
    check_storage_transfer_warnings,
    parse_storage_target,
    sync_directory_to_cloud,
    sync_file_to_cloud,
)

from ..defaults import RANKING_PRESETS, VALID_TRANSLATION_MODELS

logger = logging.getLogger(__name__)


def _resolve_translation_model_choice(translation_model: str, norm_species: str) -> str:
    cleaned = str(translation_model).strip().lower().replace("_", "-")
    aliases = {
        "simple-te": "simple",
        "simple-te-joint": "joint",
    }
    cleaned = aliases.get(cleaned, cleaned)
    if cleaned not in VALID_TRANSLATION_MODELS:
        raise ValueError(
            f"Unsupported translation_model {translation_model!r}; "
            f"expected one of {VALID_TRANSLATION_MODELS}."
        )
    if cleaned == "auto":
        return "simple" if norm_species in ("homo_sapiens", "mus_musculus") else "joint"
    return cleaned


def _load_transcript_tpm_input(
    transcript_tpm: Mapping[str, Any] | pd.DataFrame | str | Path | None,
) -> tuple[Mapping[str, Any] | pd.DataFrame | None, dict[str, str]]:
    if transcript_tpm is None:
        return None, {}
    if isinstance(transcript_tpm, (Mapping, pd.DataFrame)):
        return transcript_tpm, {}
    path = Path(transcript_tpm).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"transcript_tpm file not found: {path}")
    digest = {str(path): sha256_file(path)}
    if path.suffix.lower() in (".parquet", ".pq"):
        return pd.read_parquet(path), digest
    df = load_expression(str(path))
    return df, digest


def _resolve_stage2_translation(
    *,
    corpus: ProteomeCorpus,
    resolved_model: str,
    species: str,
    assembly: str | None,
    ensembl_release: int | None,
    translation_panel: str | None,
    translation_weight_alpha: float,
    transcript_translation: Mapping[str, Any] | pd.DataFrame | str | Path | None,
    translation_units: str | None,
    translation_download: bool,
    translation_cache_root: str | Path | None,
    translation_model_obj: Any = None,
) -> tuple[Mapping[str, Any] | pd.DataFrame | None, str | None, dict[str, Any]]:
    """Resolve Stage 2 transcript-level translation efficiency / weight table."""
    meta: dict[str, Any] = {
        "translation_model": resolved_model,
        "translation_panel": translation_panel or "mean",
        "translation_weight_alpha": float(translation_weight_alpha),
    }
    if transcript_translation is not None:
        if isinstance(transcript_translation, (str, Path)):
            path = Path(transcript_translation).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"transcript_translation file not found: {path}")
            meta["translation_input_sha256"] = sha256_file(path)
            if path.suffix.lower() in (".parquet", ".pq"):
                loaded = pd.read_parquet(path)
            elif path.suffix.lower() == ".csv":
                loaded = pd.read_csv(path)
            else:
                loaded = pd.read_csv(path, sep="\t")
            return loaded, translation_units, meta
        return transcript_translation, translation_units, meta

    if resolved_model == "none":
        return None, None, meta

    if resolved_model == "table":
        table = load_orfdata_translation_table(
            species=species,
            assembly=assembly,
            ensembl_release=ensembl_release,
            panel=translation_panel,
            download=translation_download,
            cache_root=translation_cache_root,
        )
        if not math.isclose(translation_weight_alpha, 1.0, rel_tol=0.0, abs_tol=1e-12):
            if LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN in table.columns:
                scores = pd.to_numeric(
                    table[LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN], errors="coerce"
                )
                table = table.copy()
                table[RELATIVE_TRANSLATION_WEIGHT_COLUMN] = np.exp(
                    translation_weight_alpha * scores
                ).astype("float64")
                table.attrs["topiary_translation_weight_alpha"] = translation_weight_alpha
        return table, None, meta

    if resolved_model in ("simple", "joint"):
        if corpus.transcripts_df is not None and not corpus.transcripts_df.empty:
            scored = predict_orfdata_translation_weights(
                corpus.transcripts_df,
                species=species,
                panel=translation_panel,
                model=translation_model_obj,
                model_mode=resolved_model,
                weight_alpha=translation_weight_alpha,
                assembly=assembly,
                ensembl_release=ensembl_release,
                download=translation_download,
                cache_root=translation_cache_root,
            )
            return scored, None, meta
        # No spliced transcript sequences available on this corpus (e.g. FASTA-only without GTF):
        # skip silently if no transcript IDs exist, or try precomputed orfdata table if release is known.
        has_tx_ids = (
            not corpus.proteins_df.empty
            and corpus.proteins_df["transcript_id"].replace("", pd.NA).dropna().any()
        )
        if has_tx_ids and ensembl_release is not None:
            try:
                table = load_orfdata_translation_table(
                    species=species,
                    assembly=assembly,
                    ensembl_release=ensembl_release,
                    panel=translation_panel,
                    download=translation_download,
                    cache_root=translation_cache_root,
                )
                if not math.isclose(translation_weight_alpha, 1.0, rel_tol=0.0, abs_tol=1e-12):
                    if LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN in table.columns:
                        scores = pd.to_numeric(
                            table[LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN], errors="coerce"
                        )
                        table = table.copy()
                        table[RELATIVE_TRANSLATION_WEIGHT_COLUMN] = np.exp(
                            translation_weight_alpha * scores
                        ).astype("float64")
                meta["translation_source"] = "orfdata_reference_table_fallback"
                return table, None, meta
            except Exception as exc:
                logger.info("Could not load precomputed orfdata translation table: %s", exc)
        meta["translation_source"] = "unavailable_no_spliced_transcripts"
        return None, None, meta

    if resolved_model == "ribonn":
        if corpus.transcripts_df is None or corpus.transcripts_df.empty:
            raise ValueError(
                "translation_model='ribonn' requires spliced transcript sequences "
                "(tx_sequence, utr5_size, cds_size) or precomputed transcript_translation=."
            )
        import orfdata

        predict_fn = getattr(orfdata, "predict_translation_efficiency", None)
        if predict_fn is None:
            submod = getattr(orfdata, "translation", None)
            predict_fn = getattr(submod, "predict_translation_efficiency", None) if submod else None
        if predict_fn is None:
            raise NotImplementedError(
                "Installed orfdata does not expose predict_translation_efficiency() for RiboNN."
            )
        pred_rows: list[dict[str, Any]] = []
        for row in corpus.transcripts_df.to_dict(orient="records"):
            tid = str(row["transcript_id"])
            res = predict_fn(
                row["tx_sequence"],
                utr5_size=int(row["utr5_size"]),
                cds_size=int(row["cds_size"]),
                species=species,
                model="ribonn",
            )
            score = getattr(res, "mean_ln_translation_efficiency_residual", None)
            pred_rows.append({
                "transcript_id": tid,
                LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN: float("nan") if score is None else float(score),
                RELATIVE_TRANSLATION_WEIGHT_COLUMN: (
                    float("nan")
                    if score is None
                    else math.exp(translation_weight_alpha * float(score))
                ),
                "unavailable_reason": getattr(res, "unavailable_reason", pd.NA),
                "units": LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
            })
        out_df = pd.DataFrame(pred_rows)
        out_df.attrs["units"] = LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS
        return out_df, None, meta

    return None, None, meta


def _prepare_abundance_enricher(
    *,
    corpus: ProteomeCorpus,
    transcript_tpm_obj: Mapping[str, Any] | pd.DataFrame | None,
    translation_obj: Mapping[str, Any] | pd.DataFrame | None,
    translation_units: str | None,
    translation_weight_alpha: float,
    gene_tpm: str | Path | Mapping[str, float] | None,
    cancer_type: str | None,
    species: str,
    ensembl_release: int | None,
    assembly: str | None,
    cell_line_expr_meta: Mapping[str, Any] | None = None,
) -> tuple[Callable[[pd.DataFrame, pd.DataFrame | None], pd.DataFrame] | None, pd.DataFrame]:
    """Build a reusable per-bucket abundance enricher and ``transcripts.parquet`` summary table.

    Parses transcript TPM, translation efficiency, gene TPM, and OncoRef proxy
    expression tables ONCE so streaming extraction buckets can be enriched in
    bounded memory without re-parsing 200k-transcript tables per bucket.
    """
    tx_summary_df = (
        corpus.transcripts_df.copy()
        if corpus.transcripts_df is not None
        else pd.DataFrame(columns=["transcript_id", "gene_id", "gene_symbol", "biotype"])
    )

    if isinstance(translation_obj, pd.DataFrame) and not translation_obj.empty:
        if tx_summary_df.empty:
            tx_summary_df = translation_obj.copy()
        elif "transcript_id" in translation_obj.columns and "transcript_id" in tx_summary_df.columns:
            tx_left = tx_summary_df.copy()
            tx_left["_norm_tid"] = tx_left["transcript_id"].map(normalize_transcript_id)
            tr_right = translation_obj.copy()
            tr_right["_norm_tid"] = tr_right["transcript_id"].map(normalize_transcript_id)
            add_cols = [c for c in tr_right.columns if c not in tx_left.columns and c != "_norm_tid"]
            if add_cols:
                tx_summary_df = (
                    tx_left.merge(
                        tr_right[["_norm_tid", *add_cols]].drop_duplicates(subset=["_norm_tid"]),
                        on="_norm_tid",
                        how="left",
                    )
                    .drop(columns=["_norm_tid"])
                )
        if (
            LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN in tx_summary_df.columns
            and RELATIVE_TRANSLATION_WEIGHT_COLUMN not in tx_summary_df.columns
        ):
            tx_summary_df[RELATIVE_TRANSLATION_WEIGHT_COLUMN] = np.exp(
                float(translation_weight_alpha)
                * pd.to_numeric(tx_summary_df[LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN], errors="coerce")
            )
        elif (
            LN_TRANSLATION_EFFICIENCY_COLUMN in tx_summary_df.columns
            and TRANSLATION_RATE_COLUMN not in tx_summary_df.columns
        ):
            tx_summary_df[TRANSLATION_RATE_COLUMN] = np.exp(
                float(translation_weight_alpha)
                * pd.to_numeric(tx_summary_df[LN_TRANSLATION_EFFICIENCY_COLUMN], errors="coerce")
            )
        elif (
            LOG2_TRANSLATION_EFFICIENCY_COLUMN in tx_summary_df.columns
            and TRANSLATION_RATE_COLUMN not in tx_summary_df.columns
        ):
            tx_summary_df[TRANSLATION_RATE_COLUMN] = np.power(
                2.0,
                float(translation_weight_alpha)
                * pd.to_numeric(tx_summary_df[LOG2_TRANSLATION_EFFICIENCY_COLUMN], errors="coerce"),
            )

    has_any_enrichment = any(
        x is not None
        for x in (transcript_tpm_obj, translation_obj, gene_tpm, cancer_type)
    )
    if not has_any_enrichment:
        return None, tx_summary_df

    prepared_tx = None
    seq_to_tx = pd.DataFrame(columns=["seq_id", "transcript_id", "biotype"])
    synth_out_cols: list[str] = []
    if not corpus.is_preextracted and (transcript_tpm_obj is not None or translation_obj is not None):
        seq_to_tx = corpus.proteins_df[["seq_id", "transcript_id", "biotype"]].copy()
        seq_to_tx = seq_to_tx[stated_values(seq_to_tx["transcript_id"])].reset_index(drop=True)
        if not seq_to_tx.empty:
            prepared_tx = prepare_transcript_abundance(
                transcript_tpm=transcript_tpm_obj,
                transcript_translation=translation_obj,
                translation_units=translation_units,
                ensembl_release=ensembl_release,
                species=species,
                assembly=assembly,
            )
            synth_out_cols = [c for c in prepared_tx.output_columns("peptide") if c != "peptide"]

    g_map: dict[str, float] | None = None
    if gene_tpm is not None:
        if isinstance(gene_tpm, Mapping):
            g_map = {str(k): float(v) for k, v in gene_tpm.items()}
        else:
            gtab = load_gene_expression(str(gene_tpm))
            g_map = dict(zip(gtab.df["gene_id"].astype(str), gtab.df["value"].astype(float), strict=True))

    proxy = load_cohort_proxy_expression(cancer_type, species=species) if cancer_type is not None else None
    proxy_cache: dict[tuple[str, str], float] = {}
    cl_source = str((cell_line_expr_meta or {}).get("source") or "")

    def _enrich_batch(ctx_batch: pd.DataFrame, occ_batch: pd.DataFrame | None) -> pd.DataFrame:
        enriched = ctx_batch.copy()
        if corpus.is_preextracted:
            if translation_obj is not None and not enriched.empty:
                enriched = _inherit_somatic_translation_weights(
                    enriched,
                    translation_obj=translation_obj,
                    translation_weight_alpha=translation_weight_alpha,
                )
        else:
            if prepared_tx is not None:
                merged_synth = False
                if occ_batch is not None and not occ_batch.empty and not enriched.empty:
                    if "peptide" in occ_batch.columns:
                        pep_seq = occ_batch[["peptide", "seq_id"]].drop_duplicates()
                    else:
                        peps_arr = enriched["peptide"].to_numpy()
                        pep_seq = pd.DataFrame({
                            "peptide": peps_arr[
                                occ_batch["context_local_id"].to_numpy(dtype=np.int64)
                            ],
                            "seq_id": occ_batch["seq_id"].to_numpy(dtype=np.int64),
                        }).drop_duplicates()
                    pep_tx = (
                        pep_seq.merge(seq_to_tx, on="seq_id", how="inner")[
                            ["peptide", "transcript_id", "biotype"]
                        ]
                        .drop_duplicates()
                        .reset_index(drop=True)
                    )
                    if not pep_tx.empty:
                        synth_df = prepared_tx.predict(pep_tx, require_release_match=False)
                        synth_cols = [
                            c for c in synth_df.columns if c != "peptide" and c not in enriched.columns
                        ]
                        if synth_cols:
                            enriched = enriched.merge(
                                synth_df[["peptide", *synth_cols]],
                                on="peptide",
                                how="left",
                            )
                            merged_synth = True
                if not merged_synth and synth_out_cols:
                    for col in synth_out_cols:
                        if col in enriched.columns:
                            continue
                        if col == "unavailable_reasons":
                            enriched[col] = pd.Series([pd.NA] * len(enriched), index=enriched.index, dtype="object")
                        else:
                            enriched[col] = np.full(len(enriched), np.nan, dtype="float64")

            # Additive somatic/overlay rows composed ON TOP of the reference proteome inherit
            # wildtype-transcript translation efficiency weights automatically (#962).
            if (
                translation_obj is not None
                and not enriched.empty
                and "is_mutant" in enriched.columns
                and enriched["is_mutant"].fillna(False).astype(bool).any()
            ):
                mut_mask = enriched["is_mutant"].fillna(False).astype(bool)
                mut_subset = enriched.loc[mut_mask].copy()
                inherited = _inherit_somatic_translation_weights(
                    mut_subset,
                    translation_obj=translation_obj,
                    translation_weight_alpha=translation_weight_alpha,
                )
                for col in (
                    LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN,
                    RELATIVE_TRANSLATION_WEIGHT_COLUMN,
                    RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN,
                    ALT_PROTEIN_SYNTHESIS_RATE_COLUMN,
                ):
                    if col not in inherited.columns:
                        continue
                    if col not in enriched.columns:
                        enriched[col] = np.nan
                    fill_vals = inherited[col]
                    target_empty = enriched.loc[mut_mask, col].isna()
                    update_idx = enriched.loc[mut_mask].index[target_empty]
                    if len(update_idx) > 0:
                        enriched.loc[update_idx, col] = fill_vals.loc[update_idx]

        gene_col = (
            "primary_gene_id"
            if "primary_gene_id" in enriched.columns
            else ("gene_id" if "gene_id" in enriched.columns else None)
        )
        sym_col = (
            "primary_gene_symbol"
            if "primary_gene_symbol" in enriched.columns
            else ("gene_symbol" if "gene_symbol" in enriched.columns else None)
        )

        if g_map is not None and gene_col is not None and not enriched.empty:
            enriched["gene_tpm"] = enriched[gene_col].fillna("").astype(str).map(g_map).astype("float64")
            prov_label = "cell_line_reference" if cl_source else "measured"
            enriched["gene_expression_provenance"] = np.where(
                enriched["gene_tpm"].notna(), prov_label, pd.NA
            )
            if cl_source:
                enriched["cell_line_expression_source"] = cl_source

        if proxy is not None and (gene_col is not None or sym_col is not None) and not enriched.empty:
            gids = (
                enriched[gene_col].fillna("").astype(str).tolist()
                if gene_col is not None
                else [""] * len(enriched)
            )
            gsyms = (
                enriched[sym_col].fillna("").astype(str).tolist()
                if sym_col is not None
                else [""] * len(enriched)
            )
            # Deduplicate unique (gene_id, gene_symbol) pairs (<=20k genes instead of 50M rows)
            for pair in set(zip(gids, gsyms, strict=True)):
                if pair not in proxy_cache:
                    entry = proxy.lookup(gene_id=pair[0] or None, gene_name=pair[1] or None)
                    proxy_cache[pair] = (
                        float(entry.tpm)
                        if entry is not None and entry.tpm is not None
                        else float("nan")
                    )
            enriched["cohort_proxy_gene_tpm"] = np.fromiter(
                (proxy_cache[pair] for pair in zip(gids, gsyms, strict=True)),
                dtype="float64",
                count=len(enriched),
            )
            if "gene_tpm" not in enriched.columns:
                enriched["gene_tpm"] = enriched["cohort_proxy_gene_tpm"]
                enriched["gene_expression_provenance"] = np.where(
                    enriched["gene_tpm"].notna(), "approximated", pd.NA
                )

        return enriched

    return _enrich_batch, tx_summary_df


def _aggregate_abundance_onto_contexts(
    *,
    corpus: ProteomeCorpus,
    occurrences_df: pd.DataFrame,
    contexts_df: pd.DataFrame,
    transcript_tpm_obj: Mapping[str, Any] | pd.DataFrame | None,
    translation_obj: Mapping[str, Any] | pd.DataFrame | None,
    translation_units: str | None,
    translation_weight_alpha: float,
    gene_tpm: str | Path | Mapping[str, float] | None,
    cancer_type: str | None,
    species: str,
    ensembl_release: int | None,
    assembly: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach peptide-level mRNA TPM, translation efficiency, and synthesis rates onto *contexts_df*."""
    enrich_fn, tx_summary_df = _prepare_abundance_enricher(
        corpus=corpus,
        transcript_tpm_obj=transcript_tpm_obj,
        translation_obj=translation_obj,
        translation_units=translation_units,
        translation_weight_alpha=translation_weight_alpha,
        gene_tpm=gene_tpm,
        cancer_type=cancer_type,
        species=species,
        ensembl_release=ensembl_release,
        assembly=assembly,
    )
    if enrich_fn is None:
        return contexts_df.copy(), tx_summary_df
    return enrich_fn(contexts_df, occurrences_df), tx_summary_df


def _inherit_somatic_translation_weights(
    contexts_df: pd.DataFrame,
    *,
    translation_obj: Mapping[str, Any] | pd.DataFrame,
    translation_weight_alpha: float,
) -> pd.DataFrame:
    """Inherit wildtype transcript translation efficiency onto pre-extracted somatic peptides."""
    out = contexts_df.copy()
    if isinstance(translation_obj, Mapping):
        tx_res_map = {normalize_transcript_id(k): float(v) for k, v in translation_obj.items() if v is not None}
        tx_w_map = {k: math.exp(translation_weight_alpha * v) for k, v in tx_res_map.items() if math.isfinite(v)}
        gene_res_map: dict[str, float] = {}
        gene_w_map: dict[str, float] = {}
    else:
        tr = translation_obj.copy()
        tid_col = "transcript_id" if "transcript_id" in tr.columns else tr.columns[0]
        res_col = next(
            (
                c
                for c in (
                    LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN,
                    "mean_ln_translation_efficiency_residual",
                    "mean_predicted_te",
                )
                if c in tr.columns
            ),
            None,
        )
        w_col = RELATIVE_TRANSLATION_WEIGHT_COLUMN if RELATIVE_TRANSLATION_WEIGHT_COLUMN in tr.columns else None
        tx_res_map = {}
        tx_w_map = {}
        gene_res_map = {}
        gene_w_map = {}
        for row in tr.to_dict(orient="records"):
            norm_tid = normalize_transcript_id(row.get(tid_col))
            if not norm_tid:
                continue
            r_val = row.get(res_col) if res_col else None
            w_val = row.get(w_col) if w_col else None
            r_float = float(r_val) if r_val is not None and pd.notna(r_val) and math.isfinite(float(r_val)) else None
            if w_val is not None and pd.notna(w_val) and math.isfinite(float(w_val)):
                w_float: float | None = float(w_val)
            elif r_float is not None:
                w_float = math.exp(translation_weight_alpha * r_float)
            else:
                w_float = None
            if r_float is not None:
                tx_res_map[norm_tid] = r_float
            if w_float is not None:
                tx_w_map[norm_tid] = w_float
            for gkey in (row.get("gene_id"), row.get("gene_symbol"), row.get("gene_name")):
                if gkey and pd.notna(gkey):
                    gstr = str(gkey).strip()
                    if gstr and gstr not in gene_w_map and w_float is not None:
                        gene_w_map[gstr] = w_float
                    if gstr and gstr not in gene_res_map and r_float is not None:
                        gene_res_map[gstr] = r_float

    res_vals: list[float] = []
    w_vals: list[float] = []
    has_tid = "transcript_id" in out.columns
    has_gid = "gene_id" in out.columns
    has_gsym = "gene_symbol" in out.columns

    for idx in range(len(out)):
        r_hit: float | None = None
        w_hit: float | None = None
        if has_tid:
            ntid = normalize_transcript_id(out["transcript_id"].iloc[idx])
            if ntid in tx_w_map:
                w_hit = tx_w_map[ntid]
                r_hit = tx_res_map.get(ntid)
        if w_hit is None and has_gid:
            gid = str(out["gene_id"].iloc[idx] or "").strip()
            if gid in gene_w_map:
                w_hit = gene_w_map[gid]
                r_hit = gene_res_map.get(gid)
        if w_hit is None and has_gsym:
            gsym = str(out["gene_symbol"].iloc[idx] or "").strip()
            if gsym in gene_w_map:
                w_hit = gene_w_map[gsym]
                r_hit = gene_res_map.get(gsym)
        res_vals.append(float("nan") if r_hit is None else r_hit)
        w_vals.append(float("nan") if w_hit is None else w_hit)

    out[LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN] = np.asarray(res_vals, dtype="float64")
    out[RELATIVE_TRANSLATION_WEIGHT_COLUMN] = np.asarray(w_vals, dtype="float64")

    if "alt_tpm" in out.columns:
        alt_tpm = pd.to_numeric(out["alt_tpm"], errors="coerce").astype("float64")
        w_eff = pd.Series(w_vals, dtype="float64").fillna(1.0).to_numpy()
        out[RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN] = alt_tpm.to_numpy() * w_eff
        out[ALT_PROTEIN_SYNTHESIS_RATE_COLUMN] = alt_tpm.to_numpy() * w_eff
    return out


def _compute_corpus_fingerprint(
    corpus: ProteomeCorpus,
    *,
    species: str,
    assembly: str | None,
    ensembl_release: int | None,
    lengths: Sequence[int],
    flank_length: int,
) -> str:
    """Compute a deterministic SHA-256 fingerprint for the corpus sequences and windowing spec."""
    h = hashlib.sha256()
    header = (
        f"{species}|{assembly or ''}|{ensembl_release or ''}|"
        f"{list(lengths)}|{int(flank_length)}|{bool(corpus.is_preextracted)}\n"
    )
    h.update(header.encode("utf-8"))
    if corpus.is_preextracted and corpus.preextracted_peptides_df is not None:
        df = corpus.preextracted_peptides_df
        peps = df["peptide"].fillna("").astype(str).tolist()
        n_flanks = (
            df["n_flank"].fillna("").astype(str).tolist()
            if "n_flank" in df.columns
            else [""] * len(df)
        )
        c_flanks = (
            df["c_flank"].fillna("").astype(str).tolist()
            if "c_flank" in df.columns
            else [""] * len(df)
        )
        for p, nf, cf in sorted(zip(peps, n_flanks, c_flanks, strict=True)):
            h.update(f"{p}|{nf}|{cf}\n".encode("utf-8"))
    elif not corpus.proteins_df.empty and "sequence" in corpus.proteins_df.columns:
        unique_seqs = sorted(corpus.proteins_df["sequence"].dropna().astype(str).unique().tolist())
        for seq in unique_seqs:
            h.update(seq.encode("utf-8"))
            h.update(b"\n")
    if corpus.extra_fragments:
        for frag in corpus.extra_fragments:
            fseq = getattr(frag, "sequence", None) or getattr(frag, "amino_acids", "")
            h.update(f"frag|{getattr(frag, 'fragment_id', '')}|{fseq}\n".encode("utf-8"))
    if corpus.extra_peptides_df is not None and not corpus.extra_peptides_df.empty:
        for p in sorted(corpus.extra_peptides_df["peptide"].dropna().astype(str).unique().tolist()):
            h.update(f"xpep|{p}\n".encode("utf-8"))
    return h.hexdigest()


def _requested_predictor_mhc_classes(
    capabilities: Sequence[PredictorCapability] | None,
    *,
    predictors: Any = None,
    add_predictors: Sequence[Any] | None = None,
) -> tuple[bool, bool]:
    """Return ``(wants_class1, wants_class2)`` for the requested predictors and preset (#1027)."""
    if capabilities is None:
        return True, True

    def _iter_added_caps() -> list[PredictorCapability]:
        added: list[PredictorCapability] = []
        if not add_predictors:
            return added
        for item in add_predictors:
            if isinstance(item, str):
                for part in item.split(","):
                    cleaned = part.strip()
                    if cleaned:
                        added.append(resolve_predictor_capability(cleaned))
            else:
                added.append(resolve_predictor_capability(item))
        return added

    preset_key = predictors.strip().lower() if isinstance(predictors, str) else ""
    if preset_key in CLASS1_ONLY_MODEL_PRESETS:
        added_caps = _iter_added_caps()
        wants_c2 = any(c.mhc_class in ("II", "both") for c in added_caps)
        return True, wants_c2
    if preset_key in CLASS2_ONLY_MODEL_PRESETS:
        added_caps = _iter_added_caps()
        wants_c1 = any(c.mhc_class in ("I", "both") for c in added_caps)
        return wants_c1, True

    wants_c1 = any(c.mhc_class in ("I", "both", "none") for c in capabilities)
    wants_c2 = any(c.mhc_class in ("II", "both") for c in capabilities)
    return wants_c1, wants_c2


def _resolve_length_configuration(
    *,
    lengths: Sequence[int] | None,
    class1_lengths: Sequence[int] | None,
    class2_lengths: Sequence[int] | None,
    resolution: AllelePanelResolution,
    capabilities: Sequence[PredictorCapability] | None = None,
    predictors: Any = None,
    add_predictors: Sequence[Any] | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return ``(all_lengths, class1_lengths, class2_lengths)`` respecting explicit & multi-class defaults."""
    def _clean(seq: Sequence[int]) -> tuple[int, ...]:
        vals = sorted({int(x) for x in seq})
        if not vals or vals[0] < 1:
            raise ValueError(f"Peptide lengths must be positive integers, got {seq!r}.")
        return tuple(vals)

    preds_want_c1, preds_want_c2 = _requested_predictor_mhc_classes(
        capabilities,
        predictors=predictors,
        add_predictors=add_predictors,
    )
    if resolution.alleles:
        has_c1 = bool(resolution.class1_alleles or resolution.other_alleles) and preds_want_c1
        has_c2 = bool(resolution.class2_alleles) and preds_want_c2
    else:
        has_c1 = preds_want_c1
        has_c2 = preds_want_c2

    if class1_lengths is not None or class2_lengths is not None:
        c1 = _clean(class1_lengths) if class1_lengths is not None else (
            _clean(lengths) if (lengths is not None and has_c1) else (DEFAULT_CLASS1_LENGTHS if has_c1 else ())
        )
        c2 = _clean(class2_lengths) if class2_lengths is not None else (
            DEFAULT_CLASS2_LENGTHS if has_c2 else ()
        )
        all_lens = tuple(sorted(set(c1) | set(c2) | (set(_clean(lengths)) if lengths is not None and not (c1 or c2) else set())))
        if not all_lens:
            all_lens = DEFAULT_CLASS1_LENGTHS
        return all_lens, c1, c2

    if lengths is not None:
        explicit = _clean(lengths)
        c1 = explicit if (has_c1 or not has_c2) else ()
        c2 = explicit if has_c2 else ()
        return explicit, c1, c2

    # Default when caller omitted lengths, class1_lengths, and class2_lengths:
    c1 = DEFAULT_CLASS1_LENGTHS if (has_c1 or not has_c2) else ()
    c2 = DEFAULT_CLASS2_LENGTHS if has_c2 else ()
    all_lens = tuple(sorted(set(c1) | set(c2))) or DEFAULT_CLASS1_LENGTHS
    return all_lens, c1, c2


def _normalize_prefilter_spec(
    *,
    prefilter: tuple[str, float] | None,
    prefilter_predictors: str | Sequence[str] | None,
    prefilter_max_rank: float,
    prefilter_scope: str | None,
) -> tuple[tuple[str, ...], float, str] | None:
    """Normalize legacy 2-tuple ``prefilter`` or multi-model ``prefilter_predictors`` into one spec."""
    if prefilter is not None and prefilter_predictors is not None:
        raise ValueError(
            "Specify either prefilter=(predictor, max_rank) OR prefilter_predictors=[...], not both."
        )
    if prefilter is not None:
        pf_name, pf_rank = prefilter
        scope = prefilter_scope if prefilter_scope is not None else "per-peptide"
        if scope not in ("per-allele", "per-peptide"):
            raise ValueError(
                f"prefilter_scope must be 'per-allele' or 'per-peptide', got {scope!r}."
            )
        return (str(pf_name).strip(),), float(pf_rank), scope

    if prefilter_predictors is not None:
        if isinstance(prefilter_predictors, str):
            names = tuple(p.strip() for p in prefilter_predictors.split(",") if p.strip())
        else:
            names = tuple(
                part.strip()
                for item in prefilter_predictors
                for part in str(item).split(",")
                if part.strip()
            )
        if not names:
            raise ValueError("prefilter_predictors cannot be empty when specified.")
        scope = prefilter_scope if prefilter_scope is not None else "per-allele"
        if scope not in ("per-allele", "per-peptide"):
            raise ValueError(
                f"prefilter_scope must be 'per-allele' or 'per-peptide', got {scope!r}."
            )
        return names, float(prefilter_max_rank), scope

    return None


def _node_references_column(node: Any, column_name: str) -> bool:
    """Return True if *node* references ``Column(column_name)`` anywhere in its AST."""
    stack = [node]
    while stack:
        cur = stack.pop()
        if cur is None:
            continue
        if getattr(cur, "col_name", None) == column_name:
            return True
        child_fn = getattr(cur, "child_nodes", None)
        if callable(child_fn):
            stack.extend(child_fn())
    return False


def _evaluate_archive_rankings(
    archive_dir: Path,
    *,
    alleles: Sequence[str],
    rank_expr: str | Any,
    exclude_alleles: Sequence[str] | None = None,
    allele_weights: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Evaluate a Topiary DSL ranking expression over the archive's materialized predictions."""
    from ..ranking import as_dsl_node, evaluate_scores

    expr_str = RANKING_PRESETS.get(rank_expr, rank_expr) if isinstance(rank_expr, str) else rank_expr
    node = as_dsl_node(expr_str)
    weights_map = dict(allele_weights) if allele_weights else {}

    flat = materialize_sample_table(
        archive_dir,
        alleles=alleles if alleles else None,
        include_processing=True,
        include_pmhc=True,
        include_rankings=False,
        exclude_alleles=exclude_alleles or None,
        allele_weights=weights_map or None,
    )
    if flat.empty:
        return pd.DataFrame(columns=["peptide", "n_flank", "c_flank", "allele", "rank_score"])

    # Convert canonical wide pMHC columns into Topiary long-form rows when the expression
    # references Presentation[...] / Affinity[...] / Processing[...], otherwise evaluate directly on flat columns.
    long_rows: list[dict[str, Any]] = []
    meta_cols = [
        c for c in flat.columns
        if c
        in (
            "peptide",
            "n_flank",
            "c_flank",
            "allele",
            "allele_weight",
            PEPTIDE_TPM_COLUMN,
            "alt_tpm",
            "gene_tpm",
            LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN,
            RELATIVE_TRANSLATION_WEIGHT_COLUMN,
            RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN,
            PROTEIN_SYNTHESIS_RATE_COLUMN,
            ALT_PROTEIN_SYNTHESIS_RATE_COLUMN,
            "translation_rate",
            "protein_abundance",
            "pepsickle_human_cterm",
            "pepsickle_human_nterm_cterm",
            "pepsickle_human_internal_survival",
        )
    ]

    method_specs: list[tuple[str, str, str, str]] = [
        ("mhcflurry", "pMHC_presentation", "mhcflurry_pres", "mhcflurry_pres_pr"),
        ("mhcflurry", "pMHC_affinity", "mhcflurry_ba", "mhcflurry_ba_pr"),
        ("mhcprime", "pMHC_presentation", "mhcprime_score", "mhcprime_pr"),
        ("netmhcpan", "pMHC_presentation", "netmhcpan_el", "netmhcpan_el_pr"),
        ("netmhcpan", "pMHC_affinity", "netmhcpan_ba", "netmhcpan_ba_pr"),
        ("netmhciipan", "pMHC_presentation", "netmhciipan_el", "netmhciipan_el_pr"),
        ("netmhciipan", "pMHC_affinity", "netmhciipan_ba", "netmhciipan_ba_pr"),
        ("bigmhc_el", "pMHC_presentation", "bigmhc_el", "bigmhc_el_pr"),
        ("caphla_el", "pMHC_presentation", "caphla_el", "caphla_el_pr"),
        ("hlapollo", "pMHC_presentation", "hlapollo_logit", "hlapollo_per_allele_pr"),
    ]
    # Also surface pinned NetMHCpan / NetMHCIIpan release columns (e.g.
    # netmhcpan_4_2f_el / netmhcpan_4_2f_el_pr, netmhciipan_4_3k_static_el_pr,
    # and *_no_flank variants) under their release-specific method names, and
    # alias a single unambiguous pinned release to "netmhcpan" / "netmhciipan"
    # when generic columns are absent so RANKING_PRESETS work seamlessly.
    _pan_col_re = re.compile(r"^(netmhcpan|netmhciipan)(_[0-9]+_[0-9]+[a-z0-9_]*)?_(el|ba)(_no_flank)?(_pr)?$")
    discovered_pan: dict[tuple[str, str], tuple[str, str, str, str]] = {}
    for col in flat.columns:
        m = _pan_col_re.match(col)
        if not m:
            continue
        fam, ver_tag, mode_tag, nf_tag, _ = m.groups("")
        if not ver_tag and not nf_tag:
            continue  # already handled by canonical generic entries above
        base_prefix = f"{fam}{ver_tag}"
        method_label = f"{base_prefix}{nf_tag}"
        kind_name = "pMHC_affinity" if mode_tag == "ba" else "pMHC_presentation"
        sc_col = f"{base_prefix}_{mode_tag}{nf_tag}"
        pr_col = f"{sc_col}_pr"
        discovered_pan.setdefault((method_label, kind_name), (method_label, kind_name, sc_col, pr_col))

    for spec in discovered_pan.values():
        method_specs.append(spec)

    for fam, mode_tag, kind_name in (
        ("netmhcpan", "el", "pMHC_presentation"),
        ("netmhcpan", "ba", "pMHC_affinity"),
        ("netmhciipan", "el", "pMHC_presentation"),
        ("netmhciipan", "ba", "pMHC_affinity"),
    ):
        if f"{fam}_{mode_tag}" in flat.columns or f"{fam}_{mode_tag}_pr" in flat.columns:
            continue
        flanked_matches = [
            spec
            for (mlabel, kname), spec in discovered_pan.items()
            if kname == kind_name and mlabel.startswith(f"{fam}_") and not mlabel.endswith("_no_flank")
        ]
        if len(flanked_matches) == 1:
            _, kname, sc_col, pr_col = flanked_matches[0]
            method_specs.append((fam, kname, sc_col, pr_col))

    # Surface generic <model>_flank<N> and <model>_no_flank variants (e.g.
    # mhcflurry_flank5_pres, mhcflurry_no_flank_pres, hlapollo_no_flank_logit) (#1007).
    _flank_variant_patterns: tuple[tuple[re.Pattern[str], str, str, str, str], ...] = (
        (
            re.compile(r"^(mhcflurry_(?:flank\d+|no_flank))_pres(?:_pr)?$"),
            "pMHC_presentation",
            "{pfx}_pres",
            "{pfx}_pres_pr",
            "mhcflurry",
        ),
        (
            re.compile(r"^(mhcflurry_(?:flank\d+|no_flank))_ba(?:_pr)?$"),
            "pMHC_affinity",
            "{pfx}_ba",
            "{pfx}_ba_pr",
            "mhcflurry",
        ),
        (
            re.compile(r"^(hlapollo_(?:flank\d+|no_flank))_(?:logit|per_allele_pr)$"),
            "pMHC_presentation",
            "{pfx}_logit",
            "{pfx}_per_allele_pr",
            "hlapollo",
        ),
        (
            re.compile(r"^(deepmhciipro_(?:flank\d+|no_flank))_el(?:_pr)?$"),
            "pMHC_presentation",
            "{pfx}_el",
            "{pfx}_el_pr",
            "deepmhciipro",
        ),
        (
            re.compile(r"^(deepmhciipro_(?:flank\d+|no_flank))_ba(?:_pr)?$"),
            "pMHC_affinity",
            "{pfx}_ba",
            "{pfx}_ba_pr",
            "deepmhciipro",
        ),
    )
    seen_specs = {(s[0], s[1]) for s in method_specs}
    for col in flat.columns:
        for pat, kind_name, sc_tpl, pr_tpl, _ in _flank_variant_patterns:
            m = pat.match(col)
            if not m:
                continue
            pfx = m.group(1)
            key = (pfx, kind_name)
            if key not in seen_specs:
                seen_specs.add(key)
                method_specs.append((pfx, kind_name, sc_tpl.format(pfx=pfx), pr_tpl.format(pfx=pfx)))

    active_specs = [
        spec for spec in method_specs
        if spec[2] in flat.columns or spec[3] in flat.columns
    ]
    pepsickle_col = next(
        (
            c
            for c in (
                "pepsickle_human_nterm_cterm",
                "pepsickle_human_cterm",
                "pepsickle_cterm",
            )
            if c in flat.columns
        ),
        None,
    )
    if active_specs and "allele" in flat.columns:
        base_records: list[dict[str, Any]] = [
            {str(k): v for k, v in rec.items()}
            for rec in flat[meta_cols].to_dict(orient="records")
        ]
        for method_name, kind_name, sc_col, pr_col in active_specs:
            sc_vals = flat[sc_col].tolist() if sc_col in flat.columns else [float("nan")] * len(flat)
            pr_vals = flat[pr_col].tolist() if pr_col in flat.columns else [float("nan")] * len(flat)
            for rec, sc, pr in zip(base_records, sc_vals, pr_vals, strict=True):
                long_rows.append({
                    **rec,
                    "source_sequence_name": f"{rec.get('n_flank', '')}|{rec.get('c_flank', '')}",
                    "peptide_offset": 0,
                    "kind": kind_name,
                    "prediction_method_name": method_name,
                    "predictor_version": "",
                    "score": sc,
                    "value": sc if kind_name == "pMHC_affinity" else float("nan"),
                    "percentile_rank": pr,
                })
        if pepsickle_col is not None:
            # Emit one allele-free antigen_processing row per unique (peptide, n_flank, c_flank)
            # so peptide_view(processing['pepsickle'].score) projects cleanly with zero warnings.
            seen_ctx: set[tuple[str, str, str]] = set()
            pep_vals = flat[pepsickle_col].tolist()
            for rec, psc in zip(base_records, pep_vals, strict=True):
                ctx_key = (
                    str(rec.get("peptide", "")),
                    str(rec.get("n_flank", "")),
                    str(rec.get("c_flank", "")),
                )
                if ctx_key in seen_ctx:
                    continue
                seen_ctx.add(ctx_key)
                long_rows.append({
                    **rec,
                    "allele": "",
                    "source_sequence_name": f"{rec.get('n_flank', '')}|{rec.get('c_flank', '')}",
                    "peptide_offset": 0,
                    "kind": "antigen_processing",
                    "prediction_method_name": "pepsickle",
                    "predictor_version": "",
                    "score": psc,
                    "value": float("nan"),
                    "percentile_rank": float("nan"),
                })
        eval_df = pd.DataFrame(long_rows)
        eval_df["rank_score"] = evaluate_scores(
            eval_df,
            node,
            group_keys=["peptide", "source_sequence_name", "allele"],
        ).to_numpy(dtype="float64")
        # Exclude allele-free processing helper rows from the per-allele rankings table
        allele_rows = eval_df.loc[eval_df["allele"].fillna("").astype(str) != ""]
        key_cols = ["peptide", "n_flank", "c_flank", "allele", "source_sequence_name", "rank_score"]
        if "allele_weight" in allele_rows.columns:
            key_cols.append("allele_weight")
        key_df = (
            allele_rows[key_cols]
            .drop_duplicates(subset=["peptide", "source_sequence_name", "allele"])
            .reset_index(drop=True)
        )
        if weights_map and "allele_weight" in key_df.columns and not _node_references_column(node, "allele_weight"):
            key_df["rank_score"] = (
                key_df["rank_score"].to_numpy(dtype="float64")
                * key_df["allele_weight"].to_numpy(dtype="float64")
            )
        return (
            key_df[["peptide", "n_flank", "c_flank", "allele", "rank_score"]]
            .sort_values("rank_score", ascending=False, na_position="last", kind="mergesort")
            .reset_index(drop=True)
        )

    # Direct column-only expression evaluation
    group_keys = ["peptide", "n_flank", "c_flank"] + (["allele"] if "allele" in flat.columns else [])
    scored = flat[group_keys].copy()
    scored["rank_score"] = evaluate_scores(flat, node, group_keys=group_keys).to_numpy(dtype="float64")
    if weights_map and "allele_weight" in flat.columns and not _node_references_column(node, "allele_weight"):
        scored["rank_score"] = (
            scored["rank_score"].to_numpy(dtype="float64")
            * flat["allele_weight"].to_numpy(dtype="float64")
        )
    out = scored.drop_duplicates(subset=group_keys).reset_index(drop=True)
    return out.sort_values("rank_score", ascending=False, na_position="last", kind="mergesort").reset_index(drop=True)


def _resolve_samples_and_alleles(
    *,
    alleles: Iterable[str] | None,
    allele_panels: str | Sequence[str] | None,
    cell_lines: str | Sequence[str] | None,
    allele_sets: Mapping[str, Sequence[str]] | None,
    samples_file: str | Path | None = None,
    haplotype_mode: bool = False,
    exclude_alleles: str | Iterable[str] | None = None,
) -> tuple[
    AllelePanelResolution,
    dict[str, tuple[str, ...]],
    dict[str, CellLineProfile],
    tuple[str, ...],
    tuple[str, ...],
]:
    """Resolve union alleles plus named sample/cell-line genotypes for haplotype-aware models."""
    excluded_canon = normalize_excluded_alleles(exclude_alleles)
    excluded_set = set(excluded_canon)

    cell_tokens: list[str] = []
    if cell_lines is not None:
        raw_items = [cell_lines] if isinstance(cell_lines, str) else list(cell_lines)
        for item in raw_items:
            for piece in str(item).split(","):
                cleaned = piece.strip()
                if cleaned:
                    cell_tokens.append(cleaned)

    sample_sets: dict[str, tuple[str, ...]] = {}
    cell_profiles: dict[str, CellLineProfile] = {}
    extra_alleles: list[str] = []

    for token in cell_tokens:
        prof = resolve_cell_line_profile(token)
        cell_profiles[prof.name] = prof
        sample_sets[prof.name] = prof.alleles
        extra_alleles.extend(prof.alleles)

    if samples_file is not None:
        file_sets = load_sample_genotypes_file(samples_file)
        for sname, s_als in file_sets.items():
            sample_sets[sname] = s_als
            extra_alleles.extend(s_als)

    if allele_sets is not None:
        for sname, raw_als in allele_sets.items():
            sub_res = resolve_allele_panels(alleles=raw_als)
            sample_sets[str(sname)] = sub_res.alleles
            extra_alleles.extend(sub_res.alleles)

    combined_explicit: list[str] = []
    if alleles is not None:
        combined_explicit.extend(str(a) for a in alleles)
    combined_explicit.extend(extra_alleles)

    resolution = resolve_allele_panels(
        alleles=combined_explicit or None,
        allele_panels=allele_panels,
    )
    if excluded_set:
        resolution = AllelePanelResolution(
            alleles=tuple(a for a in resolution.alleles if a not in excluded_set),
            class1_alleles=tuple(a for a in resolution.class1_alleles if a not in excluded_set),
            class2_alleles=tuple(a for a in resolution.class2_alleles if a not in excluded_set),
            other_alleles=tuple(a for a in resolution.other_alleles if a not in excluded_set),
            sources_by_allele={
                a: s for a, s in resolution.sources_by_allele.items() if a not in excluded_set
            },
            requested_panels=resolution.requested_panels,
        )
        sample_sets = {
            sname: tuple(a for a in sals if a not in excluded_set)
            for sname, sals in sample_sets.items()
        }
    if haplotype_mode and not sample_sets and resolution.alleles:
        sample_sets["sample"] = resolution.alleles

    return resolution, sample_sets, cell_profiles, tuple(cell_profiles.keys()), excluded_canon


def plan_proteome_run(
    *,
    species: str = "human",
    ensembl_release: int | None = None,
    assembly: str | None = None,
    genome: Any = None,
    nc_orf_sources: str | Sequence[str] = "none",
    include_viral: bool = False,
    collections: Sequence[str] | None = None,
    biotypes: Sequence[str] | None = None,
    exclude_noncoding: bool = True,
    proteome_fasta: str | Path | None = None,
    transcriptome_gtf: str | Path | None = None,
    transcript_fasta: str | Path | None = None,
    sequences: Mapping[str, str] | None = None,
    transcript_metadata: pd.DataFrame | None = None,
    input_peptides: str | Path | pd.DataFrame | None = None,
    extra_variants: str | Path | Any | None = None,
    extra_proteins: str | Path | Mapping[str, str] | None = None,
    extra_peptides: str | Path | pd.DataFrame | None = None,
    alleles: Iterable[str] | None = None,
    exclude_alleles: str | Iterable[str] | None = None,
    allele_weights: str | Sequence[str] | Mapping[str, float] | None = None,
    allele_panels: str | Sequence[str] | None = None,
    cell_lines: str | Sequence[str] | None = None,
    allele_sets: Mapping[str, Sequence[str]] | None = None,
    samples_file: str | Path | None = None,
    haplotype_mode: bool = False,
    predictors: str | Sequence[Any] = "fast",
    add_predictors: Sequence[Any] | None = None,
    exclude_predictors: Sequence[str] | None = None,
    strict_alleles: bool = False,
    lengths: Sequence[int] | None = None,
    class1_lengths: Sequence[int] | None = None,
    class2_lengths: Sequence[int] | None = None,
    flank_length: int | None = 15,
    translation_model: str = "auto",
    translation_weight_alpha: float = 1.0,
    prefilter: tuple[str, float] | None = None,
    prefilter_predictors: str | Sequence[str] | None = None,
    prefilter_max_rank: float = 5.0,
    prefilter_retention_fraction: float = 0.08,
    prefilter_scope: str | None = None,
    always_include_peptides: Iterable[str] | None = None,
    accept_noncommercial: bool = False,
    netmhcpan_tarball: str | Path | None = None,
    dtu_tarballs: Sequence[str | Path] | None = None,
    tools_dir: str | Path | None = None,
    dtu_cache: str | Path | None = None,
    float_precision: str = "float32",
    compact_ids: bool = False,
    occurrences_storage: Literal["full", "compact", "none"] = "compact",
    store_flanks: bool = True,
    backend: str = "auto",
    output_dir: str | Path | None = None,
    storage_profile: str | None = None,
    endpoint_url: str | None = None,
    local_staging_dir: str | Path | None = None,
    keep_prefilter_scores: bool = False,
    max_concurrency: int | None = None,
    target_shard_minutes: float = 5.0,
    colocate_pepsickle_on_gpu: bool | None = None,
    detach: bool = False,
    max_cost_usd: float | None = None,
    pilot: bool = False,
    pilot_shards: int = 1,
    spec_source: str | None = None,
    preflight: bool = False,
    corpus: ProteomeCorpus | None = None,
    contexts_df: pd.DataFrame | None = None,
    extraction_stats: dict[str, Any] | None = None,
) -> ProteomeExecutionPlan:
    """Build a complete dry-run :class:`ProteomeExecutionPlan` without executing predictors."""
    if max_cost_usd is not None and float(max_cost_usd) < 0.0:
        raise ValueError(f"max_cost_usd must be >= 0, got {max_cost_usd!r}.")
    if int(pilot_shards) < 1:
        raise ValueError(f"pilot_shards must be >= 1, got {pilot_shards!r}.")
    if float_precision not in VALID_FLOAT_PRECISIONS:
        raise ValueError(
            f"Unsupported float_precision {float_precision!r}; "
            f"expected one of {VALID_FLOAT_PRECISIONS}."
        )
    if occurrences_storage not in ("full", "compact", "none"):
        raise ValueError(
            f"occurrences_storage must be 'full', 'compact', or 'none'; got {occurrences_storage!r}."
        )
    norm_species = normalize_species_name(species)
    backend_info = resolve_execution_backend(backend)
    require_dtu = backend_info["execution_mode"] == "runplz"

    allele_resolution, sample_sets, _, resolved_cell_lines, excluded_canon = _resolve_samples_and_alleles(
        alleles=alleles,
        allele_panels=allele_panels,
        cell_lines=cell_lines,
        allele_sets=allele_sets,
        samples_file=samples_file,
        haplotype_mode=haplotype_mode,
        exclude_alleles=exclude_alleles,
    )
    parsed_allele_weights = parse_allele_weights(allele_weights)
    validate_allele_exclusion_and_weights(excluded_canon, parsed_allele_weights)
    norm_alleles = allele_resolution.alleles
    has_c1 = bool(allele_resolution.class1_alleles or allele_resolution.other_alleles)
    has_c2 = bool(allele_resolution.class2_alleles)

    resolved_preds = resolve_predictor_list(
        predictors,
        species=norm_species,
        accept_noncommercial=accept_noncommercial,
        netmhcpan_tarball=netmhcpan_tarball,
        dtu_tarballs=dtu_tarballs,
        tools_dir=tools_dir,
        dtu_cache=dtu_cache,
        require_dtu_staging=require_dtu,
        add_predictors=add_predictors,
        exclude_predictors=exclude_predictors,
        has_class1_alleles=has_c1 if norm_alleles else None,
        has_class2_alleles=has_c2 if norm_alleles else None,
    )
    caps = tuple(cap for cap, _ in resolved_preds)

    if any(c.is_allele_dependent for c in caps) and not norm_alleles:
        allele_preds = [c.name for c in caps if c.is_allele_dependent]
        raise ValueError(
            f"Allele-dependent predictor(s) {allele_preds} require at least one allele "
            "(pass alleles=[...], allele_panels=[...], --alleles, or --allele-panels)."
        )

    pf_norm = _normalize_prefilter_spec(
        prefilter=prefilter,
        prefilter_predictors=prefilter_predictors,
        prefilter_max_rank=prefilter_max_rank,
        prefilter_scope=prefilter_scope,
    )
    screens = tuple(resolve_predictor_capability(p) for p in pf_norm[0]) if pf_norm else ()
    planned = {c.name: c for c in caps}
    for screen in screens:
        planned.setdefault(screen.name, screen)
    compat_report = build_allele_compatibility_matrix(
        tuple(planned.values()),
        norm_alleles,
        strict_alleles=strict_alleles,
    )
    for warn_msg in compat_report.warnings:
        logger.warning("%s", warn_msg)
    for zero_pred in compat_report.zero_compatible_predictors:
        logger.warning(
            "Predictor %s has no compatible alleles in this run and will be skipped "
            "(pass strict_alleles=True / --strict-alleles to make this an error).",
            zero_pred,
        )

    all_lengths, c1_lengths, c2_lengths = _resolve_length_configuration(
        lengths=lengths,
        class1_lengths=class1_lengths,
        class2_lengths=class2_lengths,
        resolution=allele_resolution,
        capabilities=caps,
        predictors=predictors,
        add_predictors=add_predictors,
    )
    resolved_flank_length = resolve_required_flank_length(tuple(planned.values()), flank_length)

    resolved_tmodel = _resolve_translation_model_choice(translation_model, norm_species)
    if corpus is None:
        corpus = load_proteome_corpus(
            species=norm_species,
            ensembl_release=ensembl_release,
            assembly=assembly,
            genome=genome,
            nc_orf_sources=nc_orf_sources,
            include_viral=include_viral,
            collections=collections,
            biotypes=biotypes,
            exclude_noncoding=exclude_noncoding,
            proteome_fasta=proteome_fasta,
            transcriptome_gtf=transcriptome_gtf,
            transcript_fasta=transcript_fasta,
            sequences=sequences,
            transcript_metadata=transcript_metadata,
            input_peptides=input_peptides,
            extra_variants=extra_variants,
            extra_proteins=extra_proteins,
            extra_peptides=extra_peptides,
        )
    # Use exact extraction on small corpora / tests; use O(N_seqs) length +
    # stratified-sample estimation on large reference proteomes so --dry-run and
    # --max-cost-usd preflight finish in ~0.2 s instead of >8 min (#1020).
    _PLAN_EXACT_MAX_SEQUENCES = 2_000
    _PLAN_EXACT_MAX_RESIDUES = 1_000_000
    _PLAN_EXACT_MAX_CONTEXTS = 100_000

    per_pred: dict[str, dict[str, Any]] = {}
    n_c1_ctx: int
    n_c2_ctx: int
    n_contexts_total: int

    if contexts_df is None or extraction_stats is None:
        unique_seqs = corpus.unique_sequences if not corpus.is_preextracted else pd.DataFrame()
        n_unique_seqs = len(unique_seqs)
        total_residues = (
            int(unique_seqs["protein_length"].sum()) if not unique_seqs.empty else 0
        )
        use_fast_estimate = (
            not corpus.is_preextracted
            and (
                n_unique_seqs > _PLAN_EXACT_MAX_SEQUENCES
                or total_residues > _PLAN_EXACT_MAX_RESIDUES
            )
        )
        if use_fast_estimate:
            extraction_stats, raw_per_pred, n_c1_ctx, n_c2_ctx = (
                estimate_proteome_context_counts(
                    corpus,
                    caps,
                    lengths=all_lengths,
                    class1_lengths=c1_lengths,
                    class2_lengths=c2_lengths,
                    flank_length=resolved_flank_length,
                    always_include_peptides=always_include_peptides,
                )
            )
            n_contexts_total = int(extraction_stats.get("n_unique_contexts", 0))
            for cap in caps:
                compat_als = compat_report.compatible_alleles_by_predictor.get(cap.name, ())
                per_pred[cap.name] = {
                    **raw_per_pred[cap.name],
                    "biological_role": cap.biological_role,
                    "wave_profile": cap.wave_profile,
                    "is_allele_dependent": cap.is_allele_dependent,
                    "compatible_alleles": len(compat_als),
                    "license_tier": cap.license_tier,
                    "requires_calibration": cap.requires_calibration,
                }
        else:
            _, contexts_df, extraction_stats = extract_peptide_contexts(
                corpus,
                lengths=all_lengths,
                flank_length=resolved_flank_length,
                always_include_peptides=always_include_peptides,
                include_occurrences=False,
                include_flanks=False,
            )

    if not per_pred:
        assert contexts_df is not None
        n_contexts_total = int(len(contexts_df))
        if n_contexts_total > _PLAN_EXACT_MAX_CONTEXTS:
            raw_per_pred = _estimate_per_predictor_stats_from_large_contexts(
                contexts_df,
                caps,
                class1_lengths=c1_lengths,
                class2_lengths=c2_lengths,
                all_lengths=all_lengths,
                proteins_df=corpus.proteins_df,
            )
            for cap in caps:
                compat_als = compat_report.compatible_alleles_by_predictor.get(cap.name, ())
                per_pred[cap.name] = {
                    **raw_per_pred[cap.name],
                    "biological_role": cap.biological_role,
                    "wave_profile": cap.wave_profile,
                    "is_allele_dependent": cap.is_allele_dependent,
                    "compatible_alleles": len(compat_als),
                    "license_tier": cap.license_tier,
                    "requires_calibration": cap.requires_calibration,
                }
        else:
            for cap in caps:
                cap_allowed_lens = allowed_lengths_for_capability(
                    cap,
                    class1_lengths=c1_lengths,
                    class2_lengths=c2_lengths,
                    all_lengths=all_lengths,
                )
                _, pstats = filter_contexts_for_capability(
                    contexts_df,
                    cap,
                    allowed_lengths=cap_allowed_lens,
                    proteins_df=corpus.proteins_df,
                )
                compat_als = compat_report.compatible_alleles_by_predictor.get(cap.name, ())
                per_pred[cap.name] = {
                    **pstats,
                    "biological_role": cap.biological_role,
                    "wave_profile": cap.wave_profile,
                    "is_allele_dependent": cap.is_allele_dependent,
                    "compatible_alleles": len(compat_als),
                    "license_tier": cap.license_tier,
                    "requires_calibration": cap.requires_calibration,
                }
        len_series = (
            contexts_df["peptide_length"]
            if (not contexts_df.empty and "peptide_length" in contexts_df.columns)
            else (contexts_df["peptide"].str.len() if not contexts_df.empty else pd.Series(dtype="int64"))
        )
        n_c1_ctx = (
            int(len_series.isin(c1_lengths).sum())
            if (not contexts_df.empty and c1_lengths)
            else n_contexts_total
        )
        n_c2_ctx = (
            int(len_series.isin(c2_lengths).sum())
            if (not contexts_df.empty and c2_lengths)
            else 0
        )

    # Small-job local fast-path for backend="auto" (#964): avoid cloud cold start
    # on small somatic/test runs while ALWAYS honoring explicit cloud backends.
    effective_backend_info = dict(backend_info)
    fast_path_used = False
    if not detach:
        use_fast_path, fp_reason = should_use_local_fast_path(
            n_contexts_total,
            len(norm_alleles),
            caps,
            backend_resolution=effective_backend_info,
        )
        if use_fast_path:
            fast_path_used = True
            effective_backend_info = {
                **effective_backend_info,
                "resolved_backend": "local",
                "execution_mode": "in_process",
                "runplz_backend": None,
                "reason": fp_reason,
                "local_fast_path_applied": True,
            }

    # On cloud backends, colocate Pepsickle onto an active PyTorch GPU wave by
    # default (~100k ctx/s on L4 vs ~620 ctx/s on CPU) unless opted out (#1050).
    effective_colocate_pepsickle = (
        effective_backend_info["execution_mode"] == "runplz"
        if colocate_pepsickle_on_gpu is None
        else bool(colocate_pepsickle_on_gpu)
    )
    waves = build_wave_schedule(caps, colocate_pepsickle_on_gpu=effective_colocate_pepsickle)
    prefilter_info = (
        {
            "predictor": pf_norm[0][0],
            "predictors": list(pf_norm[0]),
            "max_rank": float(pf_norm[1]),
            "retention_fraction": prefilter_retention_fraction,
            "scope": pf_norm[2],
        }
        if pf_norm is not None
        else None
    )
    hap_preds = tuple(
        cap.name for cap in caps if cap.supports_haplotype_mode and sample_sets
    )

    storage_target_dict: dict[str, Any] = {}
    transfer_warnings: tuple[str, ...] = ()
    resolved_output_str: str | None = None
    starget = None
    if output_dir is not None:
        starget = parse_storage_target(
            output_dir,
            local_staging_dir=local_staging_dir,
            endpoint_url=endpoint_url,
            storage_profile=storage_profile,
        )
        storage_target_dict = starget.to_dict()
        resolved_output_str = starget.raw_uri
        transfer_warnings = tuple(
            check_storage_transfer_warnings(
                starget,
                backend=str(effective_backend_info.get("runplz_backend") or effective_backend_info.get("resolved_backend") or "local"),
            )
        )
        for tw in transfer_warnings:
            logger.warning("%s", tw)

    cost_backend = str(
        effective_backend_info.get("runplz_backend")
        or effective_backend_info.get("resolved_backend")
        or "local"
    )
    schedule_estimate = estimate_proteome_cost_and_schedule(
        caps,
        backend=cost_backend,
        n_class1_contexts=n_c1_ctx,
        n_class2_contexts=n_c2_ctx,
        n_class1_alleles=len(allele_resolution.class1_alleles),
        n_class2_alleles=len(allele_resolution.class2_alleles),
        n_other_alleles=len(allele_resolution.other_alleles),
        per_predictor_contexts={k: int(v.get("n_unique_inputs", 0)) for k, v in per_pred.items()},
        compatible_alleles_by_predictor=compat_report.compatible_alleles_by_predictor,
        prefilter_predictors=pf_norm[0] if pf_norm is not None else None,
        prefilter_retention_fraction=prefilter_retention_fraction,
        colocate_pepsickle_on_gpu=effective_colocate_pepsickle,
        max_workers=max_concurrency,
        target_shard_minutes=float(target_shard_minutes),
        max_cost_usd=max_cost_usd,
        storage_target=starget,
        use_runplz_plan_call=(effective_backend_info.get("execution_mode") == "runplz"),
        preflight=preflight,
    )
    for cwarn in schedule_estimate.warnings:
        logger.warning("%s", cwarn)

    return ProteomeExecutionPlan(
        species=norm_species,
        ensembl_release=corpus.provenance.get("ensembl_release", ensembl_release),
        assembly=corpus.provenance.get("assembly", assembly),
        alleles=norm_alleles,
        lengths=all_lengths,
        flank_length=resolved_flank_length,
        translation_model=resolved_tmodel,
        translation_weight_alpha=float(translation_weight_alpha),
        backend_resolution=effective_backend_info,
        capabilities=caps,
        waves=waves,
        corpus_provenance=dict(corpus.provenance),
        extraction_stats=dict(extraction_stats),
        per_predictor_stats=per_pred,
        prefilter=prefilter_info,
        output_dir=resolved_output_str,
        allele_panels=allele_resolution.requested_panels,
        class1_lengths=c1_lengths,
        class2_lengths=c2_lengths,
        allele_compatibility=compat_report.to_dict(),
        float_precision=float_precision,
        compact_ids=bool(compact_ids),
        sample_allele_sets=sample_sets,
        cell_lines=resolved_cell_lines,
        haplotype_predictors=hap_preds,
        storage_target=storage_target_dict,
        transfer_warnings=transfer_warnings,
        local_fast_path_applied=fast_path_used,
        detach=bool(detach),
        keep_prefilter_scores=bool(keep_prefilter_scores),
        max_concurrency=max_concurrency,
        target_shard_minutes=float(target_shard_minutes),
        cost_and_schedule=schedule_estimate.to_dict(),
        max_cost_usd=max_cost_usd,
        pilot=bool(pilot),
        pilot_shards=max(1, int(pilot_shards)),
        spec_source=spec_source,
        excluded_alleles=excluded_canon,
        allele_weights=parsed_allele_weights,
    )


def load_proteome_run_spec(path: str | Path) -> dict[str, Any]:
    """Load a reproducible proteome run specification from ``plan.json``, ``manifest.json``, or YAML (#963).

    Accepts:
    - A frozen ``plan.json`` written by ``predict_proteome()`` or ``--dry-run-json``.
    - A completed archive ``manifest.json``.
    - A user-authored YAML (``.yaml`` / ``.yml``) or JSON run specification file.

    Returns a dictionary of keyword arguments compatible with :func:`predict_proteome`.
    """
    spec_path = Path(path).expanduser()
    if not spec_path.is_file():
        raise FileNotFoundError(f"Proteome run spec file not found: {spec_path}")

    raw_text = spec_path.read_text(encoding="utf-8")
    if spec_path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise ImportError(
                "PyYAML is required to load YAML proteome run specs (pip install pyyaml)."
            ) from exc
        data = yaml.safe_load(raw_text)
    else:
        data = json.loads(raw_text)

    if not isinstance(data, Mapping):
        raise ValueError(f"Proteome run spec must be a JSON/YAML mapping, got {type(data).__name__}.")

    kwargs: dict[str, Any] = {}

    # Direct scalar / sequence fields shared across plan.json, manifest.json, and YAML specs
    direct_keys = (
        "output_dir",
        "species",
        "ensembl_release",
        "assembly",
        "nc_orf_sources",
        "include_viral",
        "collections",
        "biotypes",
        "exclude_noncoding",
        "proteome_fasta",
        "transcriptome_gtf",
        "transcript_fasta",
        "input_peptides",
        "extra_variants",
        "extra_proteins",
        "extra_peptides",
        "alleles",
        "exclude_alleles",
        "allele_weights",
        "allele_panels",
        "cell_lines",
        "samples_file",
        "haplotype_mode",
        "use_cell_line_expression",
        "add_predictors",
        "exclude_predictors",
        "strict_alleles",
        "lengths",
        "class1_lengths",
        "class2_lengths",
        "flank_length",
        "translation_model",
        "translation_panel",
        "translation_weight_alpha",
        "transcript_translation",
        "translation_units",
        "translation_download",
        "transcript_tpm",
        "gene_tpm",
        "cancer_type",
        "prefilter_predictors",
        "prefilter_max_rank",
        "prefilter_retention_fraction",
        "prefilter_scope",
        "always_include_peptides",
        "candidate_alleles_max_rank",
        "candidate_alleles_top_k",
        "calibrate_ranks",
        "calibration_n_peptides",
        "calibration_seed",
        "rank_expr",
        "accept_noncommercial",
        "netmhcpan_tarball",
        "dtu_tarballs",
        "tools_dir",
        "dtu_cache",
        "float_precision",
        "compact_ids",
        "occurrences_storage",
        "store_flanks",
        "storage_profile",
        "endpoint_url",
        "local_staging_dir",
        "keep_prefilter_scores",
        "max_concurrency",
        "target_shard_minutes",
        "colocate_pepsickle_on_gpu",
        "detach",
        "resume",
        "reuse_archives",
        "attach_hitlist_ligands",
        "hitlist_bundle",
        "hitlist_acquisition_modes",
        "max_cost_usd",
        "pilot",
        "pilot_shards",
        "yes",
        "materialize_output",
        "report",
        "report_dir",
    )
    for key in direct_keys:
        if key in data and data[key] is not None:
            val = data[key]
            # Avoid passing empty lists for optional filters like allele_panels/cell_lines
            if key in ("allele_panels", "cell_lines", "reuse_archives", "alleles", "class1_lengths", "class2_lengths") and val == []:
                continue
            kwargs[key] = val

    # Backward compatibility for plan.json / manifest.json "excluded_alleles" field
    if data.get("excluded_alleles") and "exclude_alleles" not in kwargs:
        kwargs["exclude_alleles"] = list(data["excluded_alleles"])

    # Unpack predictors from plan.json (list of dicts), manifest.json (dict), or YAML (str / list[str])
    if "predictors" in data and data["predictors"] is not None:
        raw_preds = data["predictors"]
        if isinstance(raw_preds, str):
            kwargs["predictors"] = raw_preds
        elif isinstance(raw_preds, Mapping):
            kwargs["predictors"] = list(raw_preds.keys())
        elif isinstance(raw_preds, Sequence):
            pred_names: list[str] = []
            for item in raw_preds:
                if isinstance(item, Mapping) and "name" in item:
                    pred_names.append(str(item["name"]))
                elif isinstance(item, str):
                    pred_names.append(item)
            if pred_names:
                kwargs["predictors"] = pred_names

    # Unpack nested backend resolution from plan.json / manifest.json
    if "backend" in data and data["backend"] is not None:
        raw_b = data["backend"]
        if isinstance(raw_b, str):
            kwargs["backend"] = raw_b
        elif isinstance(raw_b, Mapping):
            chosen = raw_b.get("requested_backend") or raw_b.get("resolved_backend")
            if chosen:
                kwargs["backend"] = str(chosen)

    # Unpack nested prefilter block from plan.json / manifest.json
    if isinstance(data.get("prefilter"), Mapping):
        pf = data["prefilter"]
        pf_preds = pf.get("predictors") or ([pf["predictor"]] if pf.get("predictor") else None)
        if pf_preds:
            kwargs.setdefault("prefilter_predictors", list(pf_preds))
        if pf.get("retention_fraction") is not None:
            kwargs.setdefault("prefilter_retention_fraction", float(pf["retention_fraction"]))
        if pf.get("max_rank") is not None:
            kwargs.setdefault("prefilter_max_rank", float(pf["max_rank"]))
        if pf.get("scope"):
            kwargs.setdefault("prefilter_scope", str(pf["scope"]))

    # Unpack nested storage block from plan.json / manifest.json
    if isinstance(data.get("storage"), Mapping):
        st = data["storage"]
        if st.get("float_precision") is not None:
            kwargs.setdefault("float_precision", str(st["float_precision"]))
        if st.get("compact_ids") is not None:
            kwargs.setdefault("compact_ids", bool(st["compact_ids"]))
        if st.get("occurrences_storage") is not None:
            kwargs.setdefault("occurrences_storage", str(st["occurrences_storage"]))
        if st.get("store_flanks") is not None:
            kwargs.setdefault("store_flanks", bool(st["store_flanks"]))
        if st.get("keep_prefilter_scores") is not None:
            kwargs.setdefault("keep_prefilter_scores", bool(st["keep_prefilter_scores"]))
        if isinstance(st.get("target"), Mapping):
            tgt = st["target"]
            if tgt.get("raw_uri") and "output_dir" not in kwargs:
                kwargs["output_dir"] = str(tgt["raw_uri"])
            if tgt.get("storage_profile"):
                kwargs.setdefault("storage_profile", str(tgt["storage_profile"]))
            if tgt.get("endpoint_url"):
                kwargs.setdefault("endpoint_url", str(tgt["endpoint_url"]))

    # Unpack nested translation block from manifest.json
    if isinstance(data.get("translation"), Mapping):
        tr = data["translation"]
        if tr.get("translation_model"):
            kwargs.setdefault("translation_model", str(tr["translation_model"]))
        if tr.get("translation_weight_alpha") is not None:
            kwargs.setdefault("translation_weight_alpha", float(tr["translation_weight_alpha"]))

    # Unpack sample_allele_sets when not driven by cell_lines
    if isinstance(data.get("sample_allele_sets"), Mapping) and data["sample_allele_sets"]:
        if not kwargs.get("cell_lines") and "allele_sets" not in kwargs:
            kwargs["allele_sets"] = {
                str(k): list(v) for k, v in data["sample_allele_sets"].items()
            }

    # Unpack provenance.reuse_archives from manifest.json
    if isinstance(data.get("provenance"), Mapping):
        reuse = data["provenance"].get("reuse_archives")
        if reuse and "reuse_archives" not in kwargs:
            kwargs["reuse_archives"] = list(reuse)

    # Unpack corpus provenance paths when recorded
    if isinstance(data.get("corpus"), Mapping):
        corp = data["corpus"]
        for ckey in (
            "proteome_fasta",
            "transcriptome_gtf",
            "transcript_fasta",
            "input_peptides",
            "extra_variants",
            "extra_proteins",
            "extra_peptides",
        ):
            if corp.get(ckey) and ckey not in kwargs:
                kwargs[ckey] = str(corp[ckey])
        # Backward fallback for older archives that recorded only corpus_mode + input_digests
        if (
            corp.get("corpus_mode") == "proteome_fasta"
            and "proteome_fasta" not in kwargs
            and isinstance(corp.get("input_digests"), Mapping)
            and corp["input_digests"]
        ):
            kwargs["proteome_fasta"] = str(next(iter(corp["input_digests"].keys())))
        elif (
            corp.get("corpus_mode") == "input_peptides"
            and "input_peptides" not in kwargs
            and isinstance(corp.get("input_digests"), Mapping)
            and corp["input_digests"]
        ):
            kwargs["input_peptides"] = str(next(iter(corp["input_digests"].keys())))

    # Auto-enable accept_noncommercial if any serialized predictor is non-open-source
    if isinstance(data.get("predictors"), Sequence) and not isinstance(data["predictors"], str):
        if any(
            isinstance(item, Mapping) and item.get("is_open_source") is False
            for item in data["predictors"]
        ):
            kwargs.setdefault("accept_noncommercial", True)
    elif isinstance(data.get("predictors"), Mapping):
        if any(
            isinstance(v, Mapping) and v.get("is_open_source") is False
            for v in data["predictors"].values()
        ):
            kwargs.setdefault("accept_noncommercial", True)

    return kwargs


def predict_proteome_from_spec(
    spec_path: str | Path,
    **overrides: Any,
) -> ProteomeArchive | ProteomeExecutionPlan:
    """Replay a proteome scan identically from a frozen ``plan.json``, ``manifest.json``, or YAML spec (#963).

    Any explicit keyword arguments in *overrides* supersede values read from *spec_path*.
    """
    spec_kwargs = load_proteome_run_spec(spec_path)
    merged: dict[str, Any] = {**spec_kwargs, **{k: v for k, v in overrides.items() if v is not None}}
    if "output_dir" not in merged or not merged["output_dir"]:
        raise ValueError(
            f"Spec {spec_path} does not define output_dir; supply output_dir=... as an override."
        )
    merged["spec_source"] = str(Path(spec_path).expanduser())
    return predict_proteome(**merged)


def _measure_peak_rss_vram_mb() -> tuple[float | None, float | None]:
    rss_mb: float | None = None
    try:
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # macOS reports bytes; Linux reports KiB
        rss_mb = float(ru) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(ru) / 1024.0
    except Exception:
        rss_mb = None
    vram_mb: float | None = None
    try:
        import torch

        if torch.cuda.is_available():
            vram_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    except Exception:
        vram_mb = None
    return rss_mb, vram_mb


def _run_pilot_calibration(
    *,
    resolved_preds: Sequence[tuple[PredictorCapability, Any | None]],
    enriched_contexts: pd.DataFrame,
    compat_by_pred: Mapping[str, tuple[str, ...]],
    c1_lengths: tuple[int, ...],
    c2_lengths: tuple[int, ...],
    all_lengths: tuple[int, ...],
    initial_estimate: ProteomeCostAndScheduleEstimate,
    out_root: Path,
    species: str,
    pilot_shards: int,
    float_precision: str,
    compact_ids: bool,
    dtu_cache: str | Path | None,
    netmhcpan_tarball: str | Path | None,
    has_prefilter: bool,
    max_cost_usd: float | None,
    proteins_df: pd.DataFrame | None = None,
    flank_length: int | None = None,
) -> PilotCalibrationReport:
    """Execute ``pilot_shards`` compact calibration shard(s) per active predictor to calibrate ETA & USD (#963)."""
    pilot_dir = work_dir_path(out_root) / "pilot"
    if pilot_dir.is_dir():
        shutil.rmtree(pilot_dir, ignore_errors=True)
    pilot_dir.mkdir(parents=True, exist_ok=True)

    # Deterministic compact pilot slice (up to 500 contexts per pilot shard)
    max_ctx = min(len(enriched_contexts), max(1, int(pilot_shards) * 500))
    pilot_contexts = enriched_contexts.iloc[:max_ctx].reset_index(drop=True)

    measurements: list[PilotWaveMeasurement] = []
    for cap, live_obj in resolved_preds:
        cap_alleles = compat_by_pred.get(cap.name, ()) if cap.is_allele_dependent else ()
        if cap.is_allele_dependent and not cap_alleles:
            continue
        pilot_alleles = cap_alleles[: max(1, int(pilot_shards))] if cap.is_allele_dependent else ()
        cap_allowed_lens = allowed_lengths_for_capability(
            cap,
            class1_lengths=c1_lengths,
            class2_lengths=c2_lengths,
            all_lengths=all_lengths,
        )
        t0 = time.monotonic()
        _, pstats = run_predictor_local(
            cap,
            pilot_contexts,
            pilot_alleles,
            archive_dir=pilot_dir,
            species=species,
            live_predictor=live_obj,
            resume=False,
            allowed_lengths=cap_allowed_lens,
            class_lengths={"I": c1_lengths, "II": c2_lengths},
            calibrate_ranks=False,
            float_precision=float_precision,
            compact_ids=compact_ids,
            return_frame=False,
            dtu_cache=dtu_cache,
            netmhcpan_tarball=netmhcpan_tarball,
            proteins_df=proteins_df,
            flank_length=flank_length,
        )
        elapsed = max(1e-4, time.monotonic() - t0)
        n_rows = int(pstats.get("n_scored", 0))
        pq_bytes = 0
        out_p = pstats.get("output_path")
        if out_p:
            p = Path(str(out_p))
            if p.is_file():
                pq_bytes = int(p.stat().st_size)
            elif p.is_dir():
                pq_bytes = sum(f.stat().st_size for f in p.rglob("*.parquet") if f.is_file())
        bpr = float(pq_bytes) / float(n_rows) if n_rows > 0 else float(cap.bytes_per_row_zstd)
        rss_mb, vram_mb = _measure_peak_rss_vram_mb()
        measurements.append(
            PilotWaveMeasurement(
                predictor=cap.name,
                wave_name=cap.wave_profile,
                n_pilot_shards=max(1, int(pilot_shards)),
                n_pilot_rows=n_rows,
                wall_seconds=round(elapsed, 4),
                observed_pairs_per_sec=round(float(max(1, n_rows)) / elapsed, 2),
                parquet_bytes=pq_bytes,
                bytes_per_row_zstd=round(bpr, 2),
                peak_rss_mb=round(rss_mb, 1) if rss_mb is not None else None,
                peak_vram_mb=round(vram_mb, 1) if vram_mb is not None else None,
            )
        )

    shutil.rmtree(pilot_dir, ignore_errors=True)
    n_c1_ctx = (
        int(enriched_contexts["peptide"].str.len().isin(c1_lengths).sum())
        if (not enriched_contexts.empty and c1_lengths)
        else int(len(enriched_contexts))
    )
    n_c2_ctx = (
        int(enriched_contexts["peptide"].str.len().isin(c2_lengths).sum())
        if (not enriched_contexts.empty and c2_lengths)
        else 0
    )
    return calibrate_estimate_from_pilot(
        initial_estimate,
        measurements,
        n_class1_contexts=n_c1_ctx,
        n_class2_contexts=n_c2_ctx,
        has_prefilter=has_prefilter,
        max_cost_usd=max_cost_usd,
    )


def _hydrate_cell_line_expression_and_catalogs(
    *,
    out_root: Path,
    resolved_cell_lines: Sequence[str],
    cell_profiles: Mapping[str, CellLineProfile],
    sample_sets: Mapping[str, tuple[str, ...]],
    use_cell_line_expression: bool,
    gene_tpm: str | Path | Mapping[str, float] | None,
    transcript_tpm: Mapping[str, Any] | pd.DataFrame | str | Path | None,
    cancer_type: str | None,
) -> tuple[
    str | Path | Mapping[str, float] | None,
    Mapping[str, Any] | pd.DataFrame | str | Path | None,
    dict[str, Any],
    dict[str, dict[str, Any]],
    pd.DataFrame | None,
    dict[str, dict[str, Any]],
]:
    """Stage 1b: Hydrate cell-line reference expression and write ``sample_expression.parquet`` / ``samples.parquet`` (#1013)."""
    resolved_gene_tpm = gene_tpm
    resolved_transcript_tpm: Mapping[str, Any] | pd.DataFrame | str | Path | None = transcript_tpm
    cell_line_expr_meta: dict[str, Any] = {}
    cell_line_expr_by_sample: dict[str, dict[str, Any]] = {}
    sample_expr_sources: dict[str, str] = {}
    sample_expr_details: dict[str, str] = {}
    sample_expr_frames: list[pd.DataFrame] = []
    single_line_bulk_prot: pd.DataFrame | None = None
    hitlist_ms_summaries = lookup_hitlist_cell_line_ms_studies_batch(resolved_cell_lines)

    if (
        use_cell_line_expression
        and resolved_cell_lines
        and resolved_transcript_tpm is None
        and resolved_gene_tpm is None
        and cancer_type is None
    ):
        bundles = load_cell_line_multi_omic_expression_batch(resolved_cell_lines)
        for target_line in resolved_cell_lines:
            bundle = bundles.pop(target_line)
            g_map = bundle["gene_tpm"]
            g_meta = bundle["gene_meta"]
            tx_map = bundle["transcript_tpm"]
            tx_meta = bundle["transcript_meta"]
            bp_df = bundle["bulk_proteomics"]
            bp_meta = bundle["bulk_proteomics_meta"]
            cell_line_expr_by_sample[target_line] = {
                "gene": g_meta,
                "transcript": tx_meta,
                "bulk_proteomics": bp_meta,
            }

            if g_map is not None:
                sample_expr_frames.append(
                    pd.DataFrame({
                        "sample_name": [target_line] * len(g_map),
                        "gene_id": list(g_map.keys()),
                        "gene_symbol": [""] * len(g_map),
                        "transcript_id": [""] * len(g_map),
                        "granularity": ["gene"] * len(g_map),
                        "tpm": np.array(list(g_map.values()), dtype="float32"),
                        "protein_abundance": np.full(len(g_map), np.nan, dtype="float32"),
                        "protein_abundance_percentile": np.full(len(g_map), np.nan, dtype="float32"),
                        "source": [str(g_meta.get("source") or "")] * len(g_map),
                        "provenance": [str(g_meta.get("provenance") or "cell_line_reference")] * len(g_map),
                    })
                )
            if tx_map is not None:
                sample_expr_frames.append(
                    pd.DataFrame({
                        "sample_name": [target_line] * len(tx_map),
                        "gene_id": [""] * len(tx_map),
                        "gene_symbol": [""] * len(tx_map),
                        "transcript_id": list(tx_map.keys()),
                        "granularity": ["transcript"] * len(tx_map),
                        "tpm": np.array(list(tx_map.values()), dtype="float32"),
                        "protein_abundance": np.full(len(tx_map), np.nan, dtype="float32"),
                        "protein_abundance_percentile": np.full(len(tx_map), np.nan, dtype="float32"),
                        "source": [str(tx_meta.get("source") or "")] * len(tx_map),
                        "provenance": [str(tx_meta.get("provenance") or "cell_line_reference")] * len(tx_map),
                    })
                )
            if bp_df is not None and not bp_df.empty:
                sample_expr_frames.append(
                    pd.DataFrame({
                        "sample_name": [target_line] * len(bp_df),
                        "gene_id": bp_df["gene_id"].astype(str).tolist(),
                        "gene_symbol": bp_df["gene_symbol"].astype(str).tolist(),
                        "transcript_id": [""] * len(bp_df),
                        "granularity": ["protein"] * len(bp_df),
                        "tpm": np.full(len(bp_df), np.nan, dtype="float32"),
                        "protein_abundance": pd.to_numeric(bp_df["protein_abundance"], errors="coerce").to_numpy(dtype="float32"),
                        "protein_abundance_percentile": pd.to_numeric(bp_df["protein_abundance_percentile"], errors="coerce").to_numpy(dtype="float32"),
                        "source": bp_df["source"].astype(str).tolist(),
                        "provenance": ["cell_line_bulk_proteomics"] * len(bp_df),
                    })
                )

            src_parts = [
                s for s in (g_meta.get("source"), tx_meta.get("source"), bp_meta.get("source")) if s
            ]
            if src_parts:
                sample_expr_sources[target_line] = ",".join(dict.fromkeys(str(s) for s in src_parts))
                detail_bits = []
                if g_map is not None:
                    detail_bits.append(f"gene:{len(g_map)}")
                if tx_map is not None:
                    detail_bits.append(f"transcript:{len(tx_map)}")
                if bp_df is not None and not bp_df.empty:
                    detail_bits.append(f"protein:{len(bp_df)}")
                sample_expr_details[target_line] = "; ".join(detail_bits)

            if len(resolved_cell_lines) == 1:
                cell_line_expr_meta = g_meta
                if g_map is not None:
                    resolved_gene_tpm = g_map
                if tx_map is not None:
                    resolved_transcript_tpm = tx_map
                if bp_df is not None and not bp_df.empty:
                    single_line_bulk_prot = bp_df

        if sample_expr_frames:
            sample_expr_table = (
                sample_expr_frames[0]
                if len(sample_expr_frames) == 1
                else pd.concat(sample_expr_frames, ignore_index=True)
            )
            write_parquet_atomic(sample_expr_table, sample_expression_parquet_path(out_root))

    if sample_sets:
        samples_df = build_sample_catalog_frame(
            sample_sets,
            cell_line_profiles=cell_profiles,
            expression_sources=sample_expr_sources,
            expression_details=sample_expr_details,
            hitlist_ms_summaries=hitlist_ms_summaries,
        )
        write_parquet_atomic(samples_df, samples_parquet_path(out_root))

    return (
        resolved_gene_tpm,
        resolved_transcript_tpm,
        cell_line_expr_meta,
        cell_line_expr_by_sample,
        single_line_bulk_prot,
        hitlist_ms_summaries,
    )


def _extract_and_enrich_proteome_contexts(
    *,
    corpus: ProteomeCorpus,
    out_root: Path,
    all_lengths: tuple[int, ...],
    resolved_flank_length: int,
    always_include_peptides: Iterable[str] | None,
    occurrences_storage: Literal["full", "compact", "none"],
    store_flanks: bool,
    resolved_tmodel: str,
    norm_species: str,
    resolved_assembly: str | None,
    resolved_release: int | None,
    translation_panel: str | None,
    translation_weight_alpha: float,
    transcript_translation: Mapping[str, float] | pd.DataFrame | str | Path | None,
    translation_units: str | None,
    translation_download: bool,
    translation_cache_root: str | Path | None,
    translation_model_obj: Any | None,
    resolved_transcript_tpm: Mapping[str, Any] | pd.DataFrame | str | Path | None,
    resolved_gene_tpm: str | Path | Mapping[str, float] | None,
    cancer_type: str | None,
    cell_line_expr_meta: Mapping[str, Any],
    single_line_bulk_prot: pd.DataFrame | None,
    resolved_cell_lines: Sequence[str],
    attach_hitlist_ligands: bool,
    hitlist_ms_summaries: Mapping[str, dict[str, Any]],
    hitlist_bundle: Any | None,
    hitlist_acquisition_modes: Sequence[str] | None,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, str], dict[str, Any], dict[str, Any], Path | None]:
    """Stage 2: Score translation weights, stream contexts to Parquet, and attach bulk proteomics / Hitlist MS ligands (#1013)."""
    tpm_obj, tpm_digests = _load_transcript_tpm_input(resolved_transcript_tpm)
    translation_obj, resolved_tr_units, translation_meta = _resolve_stage2_translation(
        corpus=corpus,
        resolved_model=resolved_tmodel,
        species=norm_species,
        assembly=resolved_assembly,
        ensembl_release=resolved_release,
        translation_panel=translation_panel,
        translation_weight_alpha=translation_weight_alpha,
        transcript_translation=transcript_translation,
        translation_units=translation_units,
        translation_download=translation_download,
        translation_cache_root=translation_cache_root,
        translation_model_obj=translation_model_obj,
    )
    enrich_batch_fn, transcripts_summary = _prepare_abundance_enricher(
        corpus=corpus,
        transcript_tpm_obj=tpm_obj,
        translation_obj=translation_obj,
        translation_units=resolved_tr_units,
        translation_weight_alpha=translation_weight_alpha,
        gene_tpm=resolved_gene_tpm,
        cancer_type=cancer_type,
        species=norm_species,
        ensembl_release=resolved_release,
        assembly=resolved_assembly,
        cell_line_expr_meta=cell_line_expr_meta,
    )
    ctx_parquet_path, _, extraction_stats = stream_peptide_contexts_to_parquet(
        corpus,
        out_root,
        lengths=all_lengths,
        flank_length=resolved_flank_length,
        always_include_peptides=always_include_peptides,
        occurrences_storage=occurrences_storage,
        store_flanks=store_flanks,
        batch_enrich_fn=enrich_batch_fn,
    )
    write_parquet_atomic(transcripts_summary, out_root / "transcripts.parquet")
    enriched_contexts = pd.read_parquet(ctx_parquet_path)
    if single_line_bulk_prot is not None and not enriched_contexts.empty:
        enriched_contexts = _attach_sample_bulk_proteomics(enriched_contexts, single_line_bulk_prot)
        write_parquet_atomic(enriched_contexts, out_root / "contexts.parquet")

    hitlist_ligands_provenance: dict[str, Any] = {}
    hitlist_ligands_path: Path | None = None
    want_hitlist_ligands = bool(attach_hitlist_ligands or (hitlist_bundle is not None and resolved_cell_lines))
    hitlist_attached_to_contexts = False
    if want_hitlist_ligands and resolved_cell_lines:
        loaded_ligand_frames: list[pd.DataFrame] = []
        ligand_tables = load_hitlist_cell_line_ligands_batch(
            resolved_cell_lines,
            bundle=hitlist_bundle,
            acquisition_modes=hitlist_acquisition_modes,
            study_summaries=hitlist_ms_summaries,
        )
        for line_name, (lig_df, lig_meta) in ligand_tables.items():
            hitlist_ligands_provenance[line_name] = lig_meta
            if lig_df is not None:
                part = lig_df.copy()
                part.insert(0, "cell_line", line_name)
                loaded_ligand_frames.append(part)
                if len(resolved_cell_lines) == 1 and not enriched_contexts.empty:
                    hitlist_attached_to_contexts = True
                    if not lig_df.empty:
                        enriched_contexts = enriched_contexts.merge(
                            lig_df,
                            on="peptide",
                            how="left",
                        )
                        for bcol in ("hitlist_ms_observed", "hitlist_dia_observed", "hitlist_dda_observed"):
                            enriched_contexts[bcol] = enriched_contexts[bcol].fillna(False).astype(bool)
                        for scol in ("hitlist_acquisition_modes", "hitlist_pmids"):
                            enriched_contexts[scol] = enriched_contexts[scol].fillna("").astype(str)
                        enriched_contexts["hitlist_n_observations"] = (
                            enriched_contexts["hitlist_n_observations"].fillna(0).astype("int32")
                        )
                    else:
                        enriched_contexts["hitlist_ms_observed"] = False
                        enriched_contexts["hitlist_dia_observed"] = False
                        enriched_contexts["hitlist_dda_observed"] = False
                        enriched_contexts["hitlist_acquisition_modes"] = ""
                        enriched_contexts["hitlist_pmids"] = ""
                        enriched_contexts["hitlist_n_observations"] = np.int32(0)
        if loaded_ligand_frames:
            all_lig_df = (
                loaded_ligand_frames[0]
                if len(loaded_ligand_frames) == 1
                else pd.concat(loaded_ligand_frames, ignore_index=True)
            )
            hitlist_ligands_path = out_root / "hitlist_ligands.parquet"
            write_parquet_atomic(all_lig_df, hitlist_ligands_path)
    elif want_hitlist_ligands:
        hitlist_ligands_provenance["_info"] = {
            "status": "skipped_no_cell_lines",
            "reason": "Pass cell_lines=[...] or use predict_cell_line(...) to attach Hitlist MS ligands.",
        }

    if hitlist_attached_to_contexts:
        write_parquet_atomic(enriched_contexts, out_root / "contexts.parquet")

    return (
        enriched_contexts,
        extraction_stats,
        tpm_digests,
        translation_meta,
        hitlist_ligands_provenance,
        hitlist_ligands_path,
    )


def _execute_proteome_waves(
    *,
    plan: ProteomeExecutionPlan,
    resolved_preds: Sequence[tuple[PredictorCapability, Any | None]],
    enriched_contexts: pd.DataFrame,
    corpus: ProteomeCorpus,
    out_root: Path,
    storage_target: ProteomeStorageTarget,
    tracker: ProteomeProgressTracker,
    norm_species: str,
    c1_lengths: tuple[int, ...],
    c2_lengths: tuple[int, ...],
    all_lengths: tuple[int, ...],
    sample_sets: Mapping[str, tuple[str, ...]],
    compat_by_pred: Mapping[str, tuple[str, ...]],
    live_by_name: Mapping[str, Any | None],
    caps_by_name: dict[str, PredictorCapability],
    normalized_reuse_archives: Sequence[Path],
    prefilter: tuple[str, float] | None,
    prefilter_predictors: str | Sequence[str] | None,
    prefilter_max_rank: float,
    prefilter_scope: str | None,
    always_include_peptides: Iterable[str] | None,
    candidate_alleles_max_rank: float | None,
    candidate_alleles_top_k: int,
    strict_alleles: bool,
    accept_noncommercial: bool,
    netmhcpan_tarball: str | Path | None,
    dtu_tarballs: Sequence[str | Path] | None,
    tools_dir: str | Path | None,
    dtu_cache: str | Path | None,
    float_precision: str,
    compact_ids: bool,
    calibrate_ranks: bool,
    calibration_n_peptides: int,
    calibration_seed: int,
    resume: bool,
    corpus_changed: bool,
    keep_prefilter_scores: bool,
    max_concurrency: int | None,
    target_shard_minutes: float,
    colocate_pepsickle_on_gpu: bool,
    detach: bool,
    run_group_id: str,
    backend_options: Mapping[str, Any] | None,
) -> tuple[
    pd.DataFrame,
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, Any] | None,
    dict[str, Any],
    dict[str, Any] | None,
]:
    """Stage 3: Execute cloud ``runplz`` DAG or local prefilter, scoring, and haplotype waves (#1013)."""
    scoring_contexts = enriched_contexts
    prefilter_audit: dict[str, Any] | None = None
    per_allele_screen: dict[str, set[str]] | None = None
    candidate_mask: pd.DataFrame | None = None
    predictor_audit: dict[str, dict[str, Any]] = {}
    already_scored: set[str] = set()

    class_lengths = {"I": c1_lengths, "II": c2_lengths}
    pf_spec = _normalize_prefilter_spec(
        prefilter=prefilter,
        prefilter_predictors=prefilter_predictors,
        prefilter_max_rank=prefilter_max_rank,
        prefilter_scope=prefilter_scope,
    )
    wave_receipts: dict[str, Any] = {}
    dag_receipt: dict[str, Any] | None = None
    cost_backend = str(
        plan.backend_resolution.get("runplz_backend")
        or plan.backend_resolution.get("resolved_backend")
        or "local"
    )
    tracker.update_stage(
        "scoring",
        "running",
        detail=f"{len(resolved_preds)} predictor(s) on {cost_backend}",
    )

    if plan.backend_resolution["execution_mode"] == "runplz":
        pf_pred_names: tuple[str, ...] = ()
        pf_max_rank_val = float(prefilter_max_rank)
        pf_scope_val = prefilter_scope or "per-allele"
        if pf_spec is not None:
            pf_raw, pf_max_rank_val, pf_scope_val = pf_spec
            pf_res = resolve_predictor_list(
                list(pf_raw),
                species=norm_species,
                accept_noncommercial=accept_noncommercial,
                netmhcpan_tarball=netmhcpan_tarball,
                dtu_tarballs=dtu_tarballs,
                tools_dir=tools_dir,
                dtu_cache=dtu_cache,
            )
            pf_pred_names = tuple(c.name for c, _ in pf_res)
            for pf_cap, _ in pf_res:
                caps_by_name.setdefault(pf_cap.name, pf_cap)

        allowed_lens_map = {
            cap.name: allowed_lengths_for_capability(
                cap,
                class1_lengths=c1_lengths,
                class2_lengths=c2_lengths,
                all_lengths=all_lengths,
            )
            for cap in caps_by_name.values()
        }
        stage2_caps = [cap for cap, _ in resolved_preds if cap.name not in set(pf_pred_names)]
        if resume and not corpus_changed:
            # Skip already-complete predictors on cloud --resume so we never re-boot
            # finished waves (e.g. dtu_cpu / proc_cpu) just to discover 0 missing rows (#1038).
            pending_stage2_caps: list[PredictorCapability] = []
            for cap in stage2_caps:
                cap_als = compat_by_pred.get(cap.name, ()) if cap.is_allele_dependent else ()
                done, n_cov = is_predictor_complete_in_archive(
                    out_root,
                    cap,
                    enriched_contexts,
                    cap_als,
                    class_lengths=class_lengths,
                    allowed_lengths=allowed_lens_map.get(cap.name),
                    proteins_df=corpus.proteins_df,
                    flank_length=plan.flank_length,
                    require_calibrated_ranks=calibrate_ranks,
                )
                if done:
                    predictor_audit[cap.name] = {
                        "n_alleles": len(cap_als),
                        "alleles_scored": 0,
                        "alleles_reused": len(cap_als),
                        "n_scored": 0,
                        "n_reused": n_cov,
                        "skipped_cloud_wave_already_complete": True,
                    }
                else:
                    pending_stage2_caps.append(cap)
            stage2_caps = pending_stage2_caps

        pending_stage2_names = {cap.name for cap in stage2_caps} | set(pf_pred_names)
        cal_pred_names: list[str] = []
        for cap in caps_by_name.values():
            if not (calibrate_ranks and cap.requires_calibration):
                continue
            if cap.name not in pending_stage2_names:
                continue
            if resume and not corpus_changed:
                cal_obj, _ = load_calibrator_from_archive(
                    out_root,
                    cap,
                    compat_by_pred.get(cap.name, plan.alleles),
                    seed=calibration_seed,
                )
                if cal_obj is not None:
                    continue
            cal_pred_names.append(cap.name)

        rem_waves = build_wave_schedule(
            stage2_caps,
            colocate_pepsickle_on_gpu=colocate_pepsickle_on_gpu,
        )
        runplz_backend_name = str(plan.backend_resolution["runplz_backend"])
        wave_specs = build_runplz_wave_specs(
            rem_waves,
            n_inputs=len(enriched_contexts),
            n_alleles=max(1, len(plan.alleles)),
            target_shard_seconds=float(target_shard_minutes) * 60.0,
            max_concurrency=max_concurrency,
            runplz_backend=runplz_backend_name,
            accept_noncommercial=accept_noncommercial,
        )
        dag_receipt = dispatch_runplz_dag(
            wave_specs,
            runplz_backend=runplz_backend_name,
            archive_dir=out_root,
            contexts_df=enriched_contexts,
            alleles=plan.alleles,
            alleles_by_predictor=compat_by_pred,
            allowed_lengths_by_predictor=allowed_lens_map,
            class_lengths=class_lengths,
            calibration_predictors=cal_pred_names,
            prefilter_predictors=pf_pred_names,
            prefilter_max_rank=pf_max_rank_val,
            prefilter_scope=pf_scope_val,
            always_include_peptides=always_include_peptides,
            keep_prefilter_scores=keep_prefilter_scores,
            sample_allele_sets=sample_sets or None,
            haplotype_predictors=plan.haplotype_predictors,
            storage_target=storage_target,
            dtu_tarball=netmhcpan_tarball,
            dtu_tarballs=dtu_tarballs,
            tools_dir=tools_dir,
            accept_noncommercial=accept_noncommercial,
            species=norm_species,
            float_precision=float_precision,
            compact_ids=compact_ids,
            calibrate_ranks=calibrate_ranks,
            calibration_n_peptides=calibration_n_peptides,
            calibration_seed=calibration_seed,
            resume=resume,
            detach=detach,
            group_id=run_group_id,
            backend_options=backend_options,
            progress_tracker=tracker,
        )
        wave_receipts = dict(dag_receipt.get("waves", {}))
        if dag_receipt.get("stage1_prefilter") is not None:
            prefilter_audit = dag_receipt["stage1_prefilter"].get("stats")
        for wave_res in wave_receipts.values():
            if isinstance(wave_res, Mapping) and isinstance(wave_res.get("predictors"), Mapping):
                for pname, pstats in wave_res["predictors"].items():
                    predictor_audit[str(pname)] = dict(pstats)
    else:
        if pf_spec is not None:
            pf_pred_names_raw, pf_max_rank, pf_scope = pf_spec
            pf_resolved = resolve_predictor_list(
                list(pf_pred_names_raw),
                species=norm_species,
                accept_noncommercial=accept_noncommercial,
                netmhcpan_tarball=netmhcpan_tarball,
                dtu_cache=dtu_cache,
            )
            screen_names: list[str] = []
            for pf_cap, _ in pf_resolved:
                pf_alleles = compat_by_pred.get(pf_cap.name, ())
                if pf_cap.is_allele_dependent and not pf_alleles:
                    continue
                pf_live = live_by_name.get(pf_cap.name)
                pf_resume = resume and not (corpus_changed and pf_cap.requires_calibration)
                pf_allowed_lens = allowed_lengths_for_capability(
                    pf_cap,
                    class1_lengths=c1_lengths,
                    class2_lengths=c2_lengths,
                    all_lengths=all_lengths,
                )
                tracker.start_predictor(
                    pf_cap.name,
                    wave=pf_cap.wave_profile,
                    mhc_class=pf_cap.mhc_class,
                    is_allele_dependent=pf_cap.is_allele_dependent,
                    items_total=len(enriched_contexts) * max(1, len(pf_alleles)),
                )
                _, pf_stats = run_predictor_local(
                    pf_cap,
                    enriched_contexts,
                    pf_alleles,
                    archive_dir=out_root,
                    species=norm_species,
                    live_predictor=pf_live,
                    resume=pf_resume,
                    reuse_archives=normalized_reuse_archives,
                    class_lengths=class_lengths,
                    allowed_lengths=pf_allowed_lens,
                    calibrate_ranks=calibrate_ranks,
                    calibration_n_peptides=calibration_n_peptides,
                    calibration_seed=calibration_seed,
                    float_precision=float_precision,
                    compact_ids=compact_ids,
                    return_frame=False,
                    dtu_cache=dtu_cache,
                    netmhcpan_tarball=netmhcpan_tarball,
                    proteins_df=corpus.proteins_df,
                    flank_length=plan.flank_length,
                )
                tracker.complete_predictor(
                    pf_cap.name,
                    n_scored=int(pf_stats.get("n_scored", 0)),
                    n_reused=int(pf_stats.get("n_reused", 0)),
                    output_path=pf_stats.get("output_path"),
                    wave=pf_cap.wave_profile,
                )
                tracker.check_budget_cap()
                predictor_audit[pf_cap.name] = pf_stats
                caps_by_name.setdefault(pf_cap.name, pf_cap)
                already_scored.add(pf_cap.name)
                screen_names.append(pf_cap.name)

            if screen_names:
                scoring_contexts, per_allele_screen, prefilter_audit = build_adaptive_prefilter(
                    out_root,
                    screen_names,
                    enriched_contexts,
                    plan.alleles,
                    max_rank=pf_max_rank,
                    scope=pf_scope,
                    always_include_peptides=always_include_peptides,
                )
                passing_ctx_ids = set(scoring_contexts["context_id"].tolist()) if "context_id" in scoring_contexts.columns else set()
                enriched_contexts = enriched_contexts.copy()
                enriched_contexts["passed_prefilter"] = enriched_contexts["context_id"].isin(passing_ctx_ids)
                write_parquet_atomic(enriched_contexts, out_root / "contexts.parquet")

                if candidate_alleles_max_rank is not None:
                    first_screen_df = ProteomeArchive(out_root).pmhc(screen_names[0], alleles=plan.alleles)
                    candidate_mask = build_candidate_allele_mask(
                        first_screen_df,
                        max_rank=float(candidate_alleles_max_rank),
                        top_k=candidate_alleles_top_k,
                    )

        remaining_caps = [cap for cap, _ in resolved_preds if cap.name not in already_scored]
        for cap in remaining_caps:
            cap_alleles = compat_by_pred.get(cap.name, ()) if cap.is_allele_dependent else ()
            if cap.is_allele_dependent and not cap_alleles:
                predictor_audit[cap.name] = {
                    "n_alleles": 0,
                    "alleles_scored": 0,
                    "alleles_reused": 0,
                    "n_scored": 0,
                    "n_reused": 0,
                    "skipped_reason": "no_compatible_alleles",
                }
                continue
            use_mask = (
                candidate_mask
                if (candidate_mask is not None and cap.name == "hlapollo")
                else None
            )
            cap_resume = resume and not (corpus_changed and cap.requires_calibration)
            cap_allowed_lens = allowed_lengths_for_capability(
                cap,
                class1_lengths=c1_lengths,
                class2_lengths=c2_lengths,
                all_lengths=all_lengths,
            )
            if cap.is_allele_dependent and per_allele_screen is not None:
                cap_contexts = enriched_contexts
                cap_per_allele = per_allele_screen
            else:
                cap_contexts = scoring_contexts
                cap_per_allele = None

            tracker.start_predictor(
                cap.name,
                wave=cap.wave_profile,
                mhc_class=cap.mhc_class,
                is_allele_dependent=cap.is_allele_dependent,
                items_total=(
                    len(cap_contexts) * max(1, len(cap_alleles))
                    if cap.is_allele_dependent
                    else len(cap_contexts)
                ),
            )
            try:
                _, pstats = run_predictor_local(
                    cap,
                    cap_contexts,
                    cap_alleles,
                    archive_dir=out_root,
                    species=norm_species,
                    live_predictor=live_by_name.get(cap.name),
                    resume=cap_resume,
                    reuse_archives=normalized_reuse_archives,
                    class_lengths=class_lengths,
                    allowed_lengths=cap_allowed_lens,
                    per_allele_peptides=cap_per_allele,
                    candidate_allele_mask=use_mask,
                    calibrate_ranks=calibrate_ranks,
                    calibration_n_peptides=calibration_n_peptides,
                    calibration_seed=calibration_seed,
                    float_precision=float_precision,
                    compact_ids=compact_ids,
                    return_frame=False,
                    dtu_cache=dtu_cache,
                    netmhcpan_tarball=netmhcpan_tarball,
                    proteins_df=corpus.proteins_df,
                    flank_length=plan.flank_length,
                )
            finally:
                if len(remaining_caps) > 1 and live_by_name.get(cap.name) is None:
                    release_predictor_gpu_memory()
            tracker.complete_predictor(
                cap.name,
                n_scored=int(pstats.get("n_scored", 0)),
                n_reused=int(pstats.get("n_reused", 0)),
                output_path=pstats.get("output_path"),
                wave=cap.wave_profile,
            )
            tracker.check_budget_cap()
            predictor_audit[cap.name] = pstats

    haplotype_audit: dict[str, dict[str, Any]] = {}
    if plan.backend_resolution["execution_mode"] == "runplz":
        if dag_receipt is not None and isinstance(dag_receipt.get("stage3b_haplotype"), Mapping):
            haplotype_audit = {
                str(k): dict(v) for k, v in dag_receipt["stage3b_haplotype"].items()
            }
    elif sample_sets:
        for cap, _ in resolved_preds:
            if not cap.supports_haplotype_mode:
                continue
            cap_allowed_lens = allowed_lengths_for_capability(
                cap,
                class1_lengths=c1_lengths,
                class2_lengths=c2_lengths,
                all_lengths=all_lengths,
            )
            hstats = run_haplotype_predictor_local(
                cap,
                enriched_contexts,
                sample_sets,
                archive_dir=out_root,
                species=norm_species,
                live_predictor=live_by_name.get(cap.name),
                resume=resume,
                reuse_archives=normalized_reuse_archives,
                allowed_lengths=cap_allowed_lens,
                float_precision=float_precision,
                dtu_cache=dtu_cache,
                netmhcpan_tarball=netmhcpan_tarball,
                proteins_df=corpus.proteins_df,
            )
            haplotype_audit[cap.name] = hstats

    return (
        enriched_contexts,
        predictor_audit,
        haplotype_audit,
        prefilter_audit,
        wave_receipts,
        dag_receipt,
    )


def _finalize_proteome_archive(
    *,
    out_root: Path,
    plan: ProteomeExecutionPlan,
    corpus: ProteomeCorpus,
    enriched_contexts: pd.DataFrame,
    storage_target: ProteomeStorageTarget,
    tracker: ProteomeProgressTracker,
    run_group_id: str,
    corpus_fingerprint: str,
    tpm_digests: Mapping[str, str],
    extraction_stats: Mapping[str, Any],
    translation_meta: Mapping[str, Any],
    prefilter_audit: Mapping[str, Any] | None,
    wave_receipts: Mapping[str, Any],
    dag_receipt: Mapping[str, Any] | None,
    schedule_estimate: ProteomeCostAndScheduleEstimate,
    pilot_report: PilotCalibrationReport | None,
    caps_by_name: Mapping[str, PredictorCapability],
    predictor_audit: Mapping[str, dict[str, Any]],
    haplotype_audit: Mapping[str, dict[str, Any]],
    prior_manifest: Mapping[str, Any] | None,
    resume: bool,
    corpus_changed: bool,
    excluded_canon: Sequence[str],
    parsed_allele_weights: Mapping[str, float],
    cell_profiles: Mapping[str, CellLineProfile],
    resolved_cell_lines: Sequence[str],
    cell_line_expr_meta: Mapping[str, Any],
    cell_line_expr_by_sample: Mapping[str, Any],
    transcript_tpm: Any,
    gene_tpm: Any,
    cancer_type: str | None,
    hitlist_ms_summaries: Mapping[str, Any],
    hitlist_ligands_provenance: Mapping[str, Any],
    hitlist_ligands_path: Path | None,
    normalized_reuse_archives: Sequence[Path],
    float_precision: str,
    compact_ids: bool,
    occurrences_storage: str,
    store_flanks: bool,
    keep_prefilter_scores: bool,
    rank_expr: Any,
    detach: bool,
    materialize_output: str | Path | None,
    report: bool,
    report_dir: str | Path | None,
) -> ProteomeArchive:
    """Stage 4: Assemble ``manifest.json``, run rankings/MS QC, sync cloud artifacts, and render optional report (#1013)."""
    import mhctools
    import mhcgnomes
    import pyensembl

    try:
        import orfdata

        orfdata_ver: str | None = getattr(orfdata, "__version__", None)
    except ImportError:
        orfdata_ver = None

    manifest_predictors: dict[str, Any] = {}
    if (
        resume
        and not corpus_changed
        and isinstance(prior_manifest, Mapping)
        and isinstance(prior_manifest.get("predictors"), Mapping)
    ):
        for prior_name, prior_entry in prior_manifest["predictors"].items():
            if prior_name in caps_by_name:
                continue
            p_dir = pmhc_predictor_dir(out_root, str(prior_name))
            has_v2 = p_dir.is_dir() and any(p_dir.rglob("*.parquet"))
            if (
                has_v2
                or pmhc_parquet_path(out_root, str(prior_name)).is_file()
                or processing_parquet_path(out_root, str(prior_name)).is_file()
            ):
                manifest_predictors[str(prior_name)] = dict(prior_entry)
    for name in caps_by_name:
        manifest_predictors[name] = {
            **caps_by_name[name].to_dict(),
            **predictor_audit.get(name, {}),
        }

        audit = flank_exclusions_path(out_root, name)
        if audit.is_file():
            import pyarrow.parquet as pq

            manifest_predictors[name]["flank_exclusions"] = str(audit.relative_to(out_root))
            manifest_predictors[name]["n_skipped_unsupported_flank"] = pq.read_metadata(audit).num_rows

    if rank_expr is None:
        (out_root / "rankings.parquet").unlink(missing_ok=True)

    failed_shards_list = (dag_receipt or {}).get("failed_shards") or []
    final_status = (
        "detached"
        if detach
        else ("partial_failure" if failed_shards_list else "succeeded")
    )

    manifest = {
        "schema": "topiary.proteome_archive.v2",
        "status": final_status,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "versions": {
            "topiary": TOPIARY_VERSION,
            "mhctools": getattr(mhctools, "__version__", None),
            "mhcgnomes": getattr(mhcgnomes, "__version__", None),
            "pyensembl": getattr(pyensembl, "__version__", None),
            "orfdata": orfdata_ver,
        },
        "species": plan.species,
        "assembly": plan.assembly,
        "ensembl_release": plan.ensembl_release,
        "alleles": list(plan.alleles),
        "excluded_alleles": list(excluded_canon),
        "allele_weights": dict(parsed_allele_weights),
        "allele_panels": list(plan.allele_panels),
        "cell_lines": list(plan.cell_lines),
        "sample_allele_sets": {k: list(v) for k, v in plan.sample_allele_sets.items()},
        "haplotype_predictors": dict(haplotype_audit),
        "cell_line_expression": dict(cell_line_expr_meta) or None,
        "provenance": {
            "alleles": {
                "panels": list(plan.allele_panels),
                "cell_lines": {
                    name: {
                        "species": prof.species,
                        "genotype_source": prof.genotype_source,
                        "evidence_reference": prof.evidence_reference,
                        "mhc_null_class_i": prof.mhc_null_class_i,
                        "low_endogenous_class_i": prof.low_endogenous_class_i,
                        "engineered_host": prof.engineered_host or None,
                        "transfected_alleles": list(prof.transfected_alleles),
                        "n_class1_alleles": len(prof.class1_alleles),
                        "n_class2_alleles": len(prof.class2_alleles),
                    }
                    for name, prof in cell_profiles.items()
                },
            },
            "expression": {
                "transcript_tpm_provided": transcript_tpm is not None,
                "gene_tpm_provided": gene_tpm is not None,
                "cancer_type_proxy": cancer_type,
                "cell_line_reference": dict(cell_line_expr_meta) or None,
                "cell_lines": dict(cell_line_expr_by_sample) or None,
                "sample_expression_path": (
                    str(sample_expression_parquet_path(out_root))
                    if sample_expression_parquet_path(out_root).is_file()
                    else None
                ),
            },
            "hitlist_ms_studies": dict(hitlist_ms_summaries),
            "hitlist_ligands": dict(hitlist_ligands_provenance) or None,
            "hitlist_ligands_path": str(hitlist_ligands_path) if hitlist_ligands_path is not None else None,
            "reuse_archives": [str(p) for p in normalized_reuse_archives],
        },
        "allele_compatibility": plan.allele_compatibility,
        "lengths": list(plan.lengths),
        "class1_lengths": list(plan.class1_lengths),
        "class2_lengths": list(plan.class2_lengths),
        "flank_length": plan.flank_length,
        "storage": {
            "compression": "zstd",
            "float_precision": float_precision,
            "compact_ids": bool(compact_ids),
            "occurrences_storage": occurrences_storage,
            "store_flanks": bool(store_flanks),
            "pmhc_layout": "per_allele",
            "target": storage_target.to_dict(),
            "transfer_warnings": list(plan.transfer_warnings),
            "keep_prefilter_scores": bool(keep_prefilter_scores),
        },
        "group_id": run_group_id,
        "backend": plan.backend_resolution,
        "local_fast_path_applied": plan.local_fast_path_applied,
        "detached": (dag_receipt or {}).get("detached"),
        "dag": {
            "group_id": run_group_id,
            "status": final_status,
            "storage_mode": (dag_receipt or {}).get("storage_mode"),
            "vm_worker_pool_used": (dag_receipt or {}).get("vm_worker_pool_used", False),
            "stage1_calibration": (dag_receipt or {}).get("stage1_calibration", {}),
            "stage1_prefilter": (dag_receipt or {}).get("stage1_prefilter"),
            "failed_shards": list(failed_shards_list),
        } if dag_receipt is not None else None,
        "corpus": {
            **corpus.provenance,
            "fingerprint": corpus_fingerprint,
            "input_digests": {**corpus.provenance.get("input_digests", {}), **dict(tpm_digests)},
        },
        "extraction": dict(extraction_stats),
        "translation": dict(translation_meta),
        "prefilter": {**(plan.prefilter or {}), **(prefilter_audit or {})} or None,
        "waves": {k: list(v) for k, v in plan.waves.items()},
        "wave_receipts": dict(wave_receipts),
        "cost_and_schedule": schedule_estimate.to_dict(),
        "pilot_calibration": pilot_report.to_dict() if pilot_report is not None else None,
        "progress_files": {
            "plan_json": "plan.json",
            "progress_json": "progress.json",
            "progress_jsonl": "progress.jsonl",
            "dashboard_html": "dashboard.html",
            "pilot_report": "pilot_report.json" if pilot_report is not None else None,
        },
        "predictors": manifest_predictors,
        "rank_expr": None,
        "rankings_path": None,
    }
    write_json_atomic(manifest, out_root / "manifest.json")

    if rank_expr is not None and not detach:
        rankings_df = _evaluate_archive_rankings(
            out_root,
            alleles=plan.alleles,
            rank_expr=rank_expr,
            exclude_alleles=excluded_canon or None,
            allele_weights=parsed_allele_weights or None,
        )
        write_parquet_atomic(rankings_df, out_root / "rankings.parquet")
        manifest["rank_expr"] = rank_expr if isinstance(rank_expr, str) else repr(rank_expr)
        manifest["rankings_path"] = str(out_root / "rankings.parquet")
        write_json_atomic(manifest, out_root / "manifest.json")
        tracker.update_stage("rankings", "succeeded", detail=f"{len(rankings_df):,} ranked rows")

    if (
        not detach
        and "hitlist_ms_observed" in enriched_contexts.columns
        and bool(enriched_contexts["hitlist_ms_observed"].fillna(False).astype(bool).any())
        and plan.alleles
    ):
        try:
            from dataclasses import asdict

            qc_flat = materialize_sample_table(
                out_root,
                alleles=plan.alleles,
                include_processing=False,
                include_pmhc=True,
                include_haplotype=False,
                include_rankings=False,
            )
            loh_records = audit_allele_depletion(qc_flat, ms_col="hitlist_ms_observed")
            tryptic_summary = audit_tryptic_contamination(qc_flat, ms_col="hitlist_ms_observed")
            flagged_loh = [r.allele for r in loh_records if r.flagged_loh]
            if flagged_loh:
                logger.warning(
                    "Functional MHC allele depletion / LOH suspected in MS audit: %s "
                    "(re-run or materialize with --exclude-alleles to mask depleted alleles).",
                    ", ".join(flagged_loh),
                )
            if tryptic_summary.flagged_tryptic_carryover:
                logger.warning(
                    "Tryptic carryover suspected in MS ligands: %.1f%% non-binders (>%.1f%% rank), "
                    "%.1f%% full-tryptic.",
                    tryptic_summary.nonbinder_pct,
                    tryptic_summary.nonbinder_rank_cutoff,
                    tryptic_summary.full_tryptic_pct,
                )
            manifest["qc"] = {
                "flagged_loh_alleles": flagged_loh,
                "allele_depletion": [asdict(r) for r in loh_records],
                "tryptic_contamination": asdict(tryptic_summary),
            }
            write_json_atomic(manifest, out_root / "manifest.json")
        except ValueError as exc:
            logger.debug("Skipped automated MS QC audit: %s", exc)

    tracker.update_stage(
        "scoring",
        "succeeded" if final_status in ("succeeded", "detached") else "failed",
        detail=f"{len(predictor_audit)} predictor(s) completed",
    )
    tracker.finish(status=final_status)

    if storage_target.is_cloud:
        sync_directory_to_cloud(storage_target, include_work=bool(detach))

    if materialize_output is not None and not detach:
        materialize_sample_table(
            out_root,
            alleles=plan.alleles if plan.alleles else None,
            exclude_alleles=excluded_canon or None,
            allele_weights=parsed_allele_weights or None,
            output_path=materialize_output,
        )

    if report and not detach:
        from .report import generate_proteome_report

        target_report_dir = (
            Path(report_dir).expanduser() if report_dir is not None else (out_root / "report")
        )
        sample_label = (
            resolved_cell_lines[0]
            if len(resolved_cell_lines) == 1
            else out_root.name
        )
        report_res = generate_proteome_report(
            out_root,
            target_report_dir,
            sample_id=sample_label,
            exclude_alleles=excluded_canon or None,
        )
        manifest["report"] = {
            "mode": report_res.mode,
            "output_dir": str(report_res.output_dir),
            "pdf_path": str(report_res.pdf_path),
            "summary_json_path": str(report_res.summary_json_path),
            "figure_paths": {k: str(v) for k, v in report_res.figure_paths.items()},
        }
        write_json_atomic(manifest, out_root / "manifest.json")
        if storage_target.is_cloud:
            sync_directory_to_cloud(storage_target, include_work=False)

    return ProteomeArchive(out_root)


def predict_proteome(
    *,
    output_dir: str | Path,
    species: str = "human",
    ensembl_release: int | None = None,
    assembly: str | None = None,
    genome: Any = None,
    nc_orf_sources: str | Sequence[str] = "none",
    include_viral: bool = False,
    collections: Sequence[str] | None = None,
    biotypes: Sequence[str] | None = None,
    exclude_noncoding: bool = True,
    proteome_fasta: str | Path | None = None,
    transcriptome_gtf: str | Path | None = None,
    transcript_fasta: str | Path | None = None,
    sequences: Mapping[str, str] | None = None,
    transcript_metadata: pd.DataFrame | None = None,
    input_peptides: str | Path | pd.DataFrame | None = None,
    extra_variants: str | Path | Any | None = None,
    extra_proteins: str | Path | Mapping[str, str] | None = None,
    extra_peptides: str | Path | pd.DataFrame | None = None,
    alleles: Iterable[str] | None = None,
    exclude_alleles: str | Iterable[str] | None = None,
    allele_weights: str | Sequence[str] | Mapping[str, float] | None = None,
    allele_panels: str | Sequence[str] | None = None,
    cell_lines: str | Sequence[str] | None = None,
    allele_sets: Mapping[str, Sequence[str]] | None = None,
    samples_file: str | Path | None = None,
    haplotype_mode: bool = False,
    use_cell_line_expression: bool = True,
    predictors: str | Sequence[Any] = "fast",
    add_predictors: Sequence[Any] | None = None,
    exclude_predictors: Sequence[str] | None = None,
    strict_alleles: bool = False,
    lengths: Sequence[int] | None = None,
    class1_lengths: Sequence[int] | None = None,
    class2_lengths: Sequence[int] | None = None,
    flank_length: int | None = 15,
    translation_model: str = "auto",
    translation_panel: str | None = None,
    translation_weight_alpha: float = 1.0,
    transcript_translation: Mapping[str, Any] | pd.DataFrame | str | Path | None = None,
    translation_units: str | None = None,
    translation_download: bool = False,
    translation_cache_root: str | Path | None = None,
    translation_model_obj: Any = None,
    transcript_tpm: Mapping[str, Any] | pd.DataFrame | str | Path | None = None,
    gene_tpm: str | Path | Mapping[str, float] | None = None,
    cancer_type: str | None = None,
    prefilter: tuple[str, float] | None = None,
    prefilter_predictors: str | Sequence[str] | None = None,
    prefilter_max_rank: float = 5.0,
    prefilter_retention_fraction: float = 0.08,
    prefilter_scope: str | None = None,
    always_include_peptides: Iterable[str] | None = None,
    candidate_alleles_max_rank: float | None = None,
    candidate_alleles_top_k: int = 2,
    calibrate_ranks: bool = True,
    calibration_n_peptides: int = 10_000,
    calibration_seed: int = 42,
    rank_expr: str | Any | None = None,
    accept_noncommercial: bool = False,
    netmhcpan_tarball: str | Path | None = None,
    dtu_tarballs: Sequence[str | Path] | None = None,
    tools_dir: str | Path | None = None,
    dtu_cache: str | Path | None = None,
    float_precision: str = "float32",
    compact_ids: bool = False,
    occurrences_storage: Literal["full", "compact", "none"] = "compact",
    store_flanks: bool = True,
    backend: str = "auto",
    backend_options: Mapping[str, Any] | None = None,
    storage_profile: str | None = None,
    endpoint_url: str | None = None,
    local_staging_dir: str | Path | None = None,
    keep_prefilter_scores: bool = False,
    max_concurrency: int | None = None,
    target_shard_minutes: float = 5.0,
    colocate_pepsickle_on_gpu: bool | None = None,
    detach: bool = False,
    max_cost_usd: float | None = None,
    pilot: bool = False,
    pilot_shards: int = 1,
    pilot_confirm: Callable[[PilotCalibrationReport], bool] | None = None,
    yes: bool = False,
    spec_source: str | None = None,
    live_progress: bool = True,
    resume: bool = True,
    reuse_archives: str | Path | Sequence[str | Path] | None = None,
    attach_hitlist_ligands: bool = False,
    hitlist_bundle: str | Path | None = None,
    hitlist_acquisition_modes: Sequence[str] | None = None,
    dry_run: bool = False,
    materialize_output: str | Path | None = None,
    report: bool = False,
    report_dir: str | Path | None = None,
    include_transcript_sequences: bool = False,
) -> ProteomeArchive | ProteomeExecutionPlan:
    """Run the end-to-end whole-proteome pMHC, processing, translation efficiency, and expression pipeline.

    Parameters
    ----------
    output_dir : str or Path
        Directory where the normalized Parquet archive and ``manifest.json``
        are written (incrementally extensible with ``resume=True``).
    species : str, default "human"
        Target species normalized via ``pyensembl.normalize_species_name``.
    ensembl_release : int, optional
        Ensembl release number (required for non-human reference proteomes).
    alleles : iterable of str, optional
        MHC alleles canonicalized via ``mhcgnomes``. Required whenever any
        requested predictor is allele-dependent.
    predictors : str or sequence, default "fast"
        Model preset name (``"fast"``, ``"class1-core"``, ``"class1-open"``,
        ``"class1-full"``, ``"class2-core"``, ``"class2-full"``,
        ``"processing-full"``, ``"all-installed"``), list of predictor names,
        or live predictor objects.
    lengths : sequence of int, default (8, 9, 10, 11, 12)
        Peptide lengths to extract.
    flank_length : int, default 15
        Maximum N- and C-terminal flanking residues retained per occurrence.
    translation_model : {"auto", "simple", "joint", "table", "ribonn", "none"}, default "auto"
        Transcript translation-efficiency backend. ``"auto"`` uses ``"simple"``
        on human/mouse and ``"joint"`` cross-species transfer on other mammals.
    translation_weight_alpha : float, default 1.0
        Optional damping exponent inside ``exp(alpha * residual)``.
    prefilter_retention_fraction : float
        Expected fraction retained for cost planning only. Applies only to
        screened alleles. The rank threshold controls actual selection.
    prefilter : tuple of (str, float), optional
        Optional ``(predictor_name, max_rank)`` prefilter screening all
        distinct contexts via ``min(pres_pr, ba_pr) <= max_rank`` before
        running downstream predictors.
    always_include_peptides : iterable of str, optional
        Peptides forced to survive *prefilter*.
    candidate_alleles_max_rank : float, optional
        When set alongside *prefilter*, build a label-blind candidate-allele
        mask (``min(pres_pr, ba_pr) <= max_rank OR top_k``) for slow flanked
        models such as HLApollo.
    rank_expr : str or DSLNode, optional
        Optional Topiary ranking DSL expression (or preset in
        :data:`RANKING_PRESETS`) written to ``rankings.parquet``.
    backend : str, default "auto"
        Execution backend (``"auto"``, ``"local"``, ``"docker"``, ``"modal"``,
        ``"brev"``, ``"ssh"``, ``"gcp"``, ``"aws"``, ``"slurm"``, ``"colab"``,
        ``"cloudflare"``).
    resume : bool, default True
        Reuse already-scored rows in ``processing/*.parquet`` and
        ``pmhc/*.parquet`` so incremental allele/predictor additions only score
        the delta.
    dry_run : bool, default False
        When ``True``, return :class:`ProteomeExecutionPlan` without writing
        predictions or launching remote workers.
    materialize_output : str or Path, optional
        Optional path for a flat joined sample table via
        :func:`materialize_sample_table`.

    Returns
    -------
    ProteomeArchive or ProteomeExecutionPlan
    """
    if occurrences_storage not in ("full", "compact", "none"):
        raise ValueError(
            f"occurrences_storage must be 'full', 'compact', or 'none'; got {occurrences_storage!r}."
        )
    norm_species = normalize_species_name(species)
    resolved_tmodel = _resolve_translation_model_choice(translation_model, norm_species)
    need_tx_seqs = (not dry_run) and (
        include_transcript_sequences
        or (
            resolved_tmodel in ("simple", "joint", "ribonn")
            and transcript_translation is None
            and input_peptides is None
            and proteome_fasta is None
            and sequences is None
        )
    )

    allele_resolution, sample_sets, cell_profiles, resolved_cell_lines, excluded_canon = _resolve_samples_and_alleles(
        alleles=alleles,
        allele_panels=allele_panels,
        cell_lines=cell_lines,
        allele_sets=allele_sets,
        samples_file=samples_file,
        haplotype_mode=haplotype_mode,
        exclude_alleles=exclude_alleles,
    )
    parsed_allele_weights = parse_allele_weights(allele_weights)
    validate_allele_exclusion_and_weights(excluded_canon, parsed_allele_weights)
    has_c1 = bool(allele_resolution.class1_alleles or allele_resolution.other_alleles)
    has_c2 = bool(allele_resolution.class2_alleles)
    # Resolve predictors early so auto flank_length=None promotes to max required flank radius
    # and length extraction is gated on the classes of the requested predictors (#1027).
    backend_preview = resolve_execution_backend(backend)
    resolved_preds = resolve_predictor_list(
        predictors,
        species=norm_species,
        accept_noncommercial=accept_noncommercial,
        netmhcpan_tarball=netmhcpan_tarball,
        dtu_tarballs=dtu_tarballs,
        tools_dir=tools_dir,
        dtu_cache=dtu_cache,
        require_dtu_staging=(backend_preview["execution_mode"] == "runplz"),
        add_predictors=add_predictors,
        exclude_predictors=exclude_predictors,
        has_class1_alleles=has_c1 if allele_resolution.alleles else None,
        has_class2_alleles=has_c2 if allele_resolution.alleles else None,
    )
    resolved_caps = tuple(cap for cap, _ in resolved_preds)
    all_lengths, c1_lengths, c2_lengths = _resolve_length_configuration(
        lengths=lengths,
        class1_lengths=class1_lengths,
        class2_lengths=class2_lengths,
        resolution=allele_resolution,
        capabilities=resolved_caps,
        predictors=predictors,
        add_predictors=add_predictors,
    )
    pf_spec_preview = _normalize_prefilter_spec(
        prefilter=prefilter,
        prefilter_predictors=prefilter_predictors,
        prefilter_max_rank=prefilter_max_rank,
        prefilter_scope=prefilter_scope,
    )
    screens = tuple(resolve_predictor_capability(p) for p in pf_spec_preview[0]) if pf_spec_preview else ()
    resolved_flank_length = resolve_required_flank_length(
        resolved_caps + screens,
        flank_length,
    )

    corpus = load_proteome_corpus(
        species=norm_species,
        ensembl_release=ensembl_release,
        assembly=assembly,
        genome=genome,
        nc_orf_sources=nc_orf_sources,
        include_viral=include_viral,
        collections=collections,
        biotypes=biotypes,
        exclude_noncoding=exclude_noncoding,
        proteome_fasta=proteome_fasta,
        transcriptome_gtf=transcriptome_gtf,
        transcript_fasta=transcript_fasta,
        sequences=sequences,
        transcript_metadata=transcript_metadata,
        input_peptides=input_peptides,
        extra_variants=extra_variants,
        extra_proteins=extra_proteins,
        extra_peptides=extra_peptides,
        include_transcript_sequences=need_tx_seqs,
    )
    plan_common_kwargs: dict[str, Any] = {
        "species": norm_species,
        "ensembl_release": corpus.provenance.get("ensembl_release", ensembl_release),
        "assembly": corpus.provenance.get("assembly", assembly),
        "alleles": alleles,
        "exclude_alleles": exclude_alleles,
        "allele_weights": allele_weights,
        "allele_panels": allele_panels,
        "cell_lines": cell_lines,
        "allele_sets": allele_sets,
        "samples_file": samples_file,
        "haplotype_mode": haplotype_mode,
        "predictors": predictors,
        "add_predictors": add_predictors,
        "exclude_predictors": exclude_predictors,
        "strict_alleles": strict_alleles,
        "lengths": lengths,
        "class1_lengths": class1_lengths,
        "class2_lengths": class2_lengths,
        "flank_length": resolved_flank_length,
        "translation_model": resolved_tmodel,
        "translation_weight_alpha": translation_weight_alpha,
        "prefilter": prefilter,
        "prefilter_predictors": prefilter_predictors,
        "prefilter_max_rank": prefilter_max_rank,
        "prefilter_retention_fraction": prefilter_retention_fraction,
        "prefilter_scope": prefilter_scope,
        "always_include_peptides": always_include_peptides,
        "accept_noncommercial": accept_noncommercial,
        "netmhcpan_tarball": netmhcpan_tarball,
        "dtu_tarballs": dtu_tarballs,
        "tools_dir": tools_dir,
        "dtu_cache": dtu_cache,
        "float_precision": float_precision,
        "compact_ids": compact_ids,
        "backend": backend,
        "output_dir": output_dir,
        "storage_profile": storage_profile,
        "endpoint_url": endpoint_url,
        "local_staging_dir": local_staging_dir,
        "keep_prefilter_scores": keep_prefilter_scores,
        "max_concurrency": max_concurrency,
        "target_shard_minutes": target_shard_minutes,
        "colocate_pepsickle_on_gpu": colocate_pepsickle_on_gpu,
        "detach": detach,
        "max_cost_usd": max_cost_usd,
        "pilot": pilot,
        "pilot_shards": pilot_shards,
        "spec_source": spec_source,
        "corpus": corpus,
    }

    if dry_run:
        return plan_proteome_run(**plan_common_kwargs)

    # Pre-launch budget guardrail (#963): abort before creating archive directories or
    # spawning workers if conservative upper-bound total USD exceeds max_cost_usd.
    preflight_plan: ProteomeExecutionPlan | None = None
    if max_cost_usd is not None:
        preflight_plan = plan_proteome_run(**plan_common_kwargs)
        if preflight_plan.cost_and_schedule is not None and not preflight_plan.cost_and_schedule.get("within_budget", True):
            hi_usd = float(preflight_plan.cost_and_schedule.get("estimated_total_usd_high") or 0.0)
            exp_usd = float(preflight_plan.cost_and_schedule.get("estimated_cost_usd") or 0.0) + float(
                preflight_plan.cost_and_schedule.get("estimated_transfer_usd") or 0.0
            )
            raise ValueError(
                f"Estimated upper-bound proteome run cost (${hi_usd:,.2f} USD; expected "
                f"${exp_usd:,.2f} USD) exceeds max_cost_usd=${float(max_cost_usd):,.2f}. "
                "Aborting before launch. Increase --max-cost-usd, enable --prefilter-predictors, "
                "or run --dry-run to inspect per-wave costs."
            )

    storage_target = parse_storage_target(
        output_dir,
        local_staging_dir=local_staging_dir,
        endpoint_url=endpoint_url,
        storage_profile=storage_profile,
    )
    out_root = storage_target.local_root
    out_root.mkdir(parents=True, exist_ok=True)

    resolved_assembly = corpus.provenance.get("assembly", assembly)
    resolved_release = corpus.provenance.get("ensembl_release", ensembl_release)
    corpus_fingerprint = _compute_corpus_fingerprint(
        corpus,
        species=norm_species,
        assembly=resolved_assembly,
        ensembl_release=resolved_release,
        lengths=all_lengths,
        flank_length=resolved_flank_length,
    )
    run_group_id = make_runplz_group_id(
        norm_species,
        resolved_release,
        corpus_fingerprint,
        output_uri=storage_target.raw_uri,
    )

    prior_manifest: dict[str, Any] | None = None
    if resume and (out_root / "manifest.json").is_file():
        try:
            prior_manifest = read_manifest(out_root)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.debug("Could not read prior manifest.json on resume: %s", exc)
            prior_manifest = None

    if not resume:
        # Fresh runs must never inherit stale rankings, predictors, or calibration
        # artifacts left by an earlier run in the same output directory (#960).
        clear_archive_artifacts(out_root)
        corpus_changed = False
    else:
        prior_fp = (
            prior_manifest.get("corpus", {}).get("fingerprint")
            if isinstance(prior_manifest, Mapping)
            and isinstance(prior_manifest.get("corpus"), Mapping)
            else None
        )
        corpus_changed = prior_manifest is not None and prior_fp != corpus_fingerprint
        if corpus_changed:
            clear_calibration_artifacts(out_root)
        if occurrences_storage == "none":
            (out_root / "peptide_occurrences.parquet").unlink(missing_ok=True)

    # Persist Stage 1 corpus + allele catalog + optional sample/cell-line catalog immediately
    write_parquet_atomic(corpus.proteins_df, out_root / "proteins.parquet")
    alleles_df = build_allele_catalog_frame(allele_resolution)
    write_parquet_atomic(alleles_df, alleles_parquet_path(out_root))

    (
        resolved_gene_tpm,
        resolved_transcript_tpm,
        cell_line_expr_meta,
        cell_line_expr_by_sample,
        single_line_bulk_prot,
        hitlist_ms_summaries,
    ) = _hydrate_cell_line_expression_and_catalogs(
        out_root=out_root,
        resolved_cell_lines=resolved_cell_lines,
        cell_profiles=cell_profiles,
        sample_sets=sample_sets,
        use_cell_line_expression=use_cell_line_expression,
        gene_tpm=gene_tpm,
        transcript_tpm=transcript_tpm,
        cancer_type=cancer_type,
    )

    (
        enriched_contexts,
        extraction_stats,
        tpm_digests,
        translation_meta,
        hitlist_ligands_provenance,
        hitlist_ligands_path,
    ) = _extract_and_enrich_proteome_contexts(
        corpus=corpus,
        out_root=out_root,
        all_lengths=all_lengths,
        resolved_flank_length=resolved_flank_length,
        always_include_peptides=always_include_peptides,
        occurrences_storage=occurrences_storage,
        store_flanks=store_flanks,
        resolved_tmodel=resolved_tmodel,
        norm_species=norm_species,
        resolved_assembly=resolved_assembly,
        resolved_release=resolved_release,
        translation_panel=translation_panel,
        translation_weight_alpha=translation_weight_alpha,
        transcript_translation=transcript_translation,
        translation_units=translation_units,
        translation_download=translation_download,
        translation_cache_root=translation_cache_root,
        translation_model_obj=translation_model_obj,
        resolved_transcript_tpm=resolved_transcript_tpm,
        resolved_gene_tpm=resolved_gene_tpm,
        cancer_type=cancer_type,
        cell_line_expr_meta=cell_line_expr_meta,
        single_line_bulk_prot=single_line_bulk_prot,
        resolved_cell_lines=resolved_cell_lines,
        attach_hitlist_ligands=attach_hitlist_ligands,
        hitlist_ms_summaries=hitlist_ms_summaries,
        hitlist_bundle=hitlist_bundle,
        hitlist_acquisition_modes=hitlist_acquisition_modes,
    )

    plan = (
        preflight_plan
        if (preflight_plan is not None and not preflight_plan.extraction_stats.get("estimated"))
        else plan_proteome_run(
            **plan_common_kwargs,
            contexts_df=enriched_contexts,
            extraction_stats=extraction_stats,
        )
    )

    # Build typed schedule estimate for progress tracking and optional --pilot calibration
    len_series = (
        enriched_contexts["peptide_length"]
        if (not enriched_contexts.empty and "peptide_length" in enriched_contexts.columns)
        else (enriched_contexts["peptide"].str.len() if not enriched_contexts.empty else pd.Series(dtype="int64"))
    )
    n_c1_ctx = (
        int(len_series.isin(c1_lengths).sum())
        if (not enriched_contexts.empty and c1_lengths)
        else int(len(enriched_contexts))
    )
    n_c2_ctx = (
        int(len_series.isin(c2_lengths).sum())
        if (not enriched_contexts.empty and c2_lengths)
        else 0
    )
    cost_backend = str(
        plan.backend_resolution.get("runplz_backend")
        or plan.backend_resolution.get("resolved_backend")
        or "local"
    )
    effective_colocate_pepsickle = (
        plan.backend_resolution["execution_mode"] == "runplz"
        if colocate_pepsickle_on_gpu is None
        else bool(colocate_pepsickle_on_gpu)
    )
    schedule_estimate = estimate_proteome_cost_and_schedule(
        plan.capabilities,
        backend=cost_backend,
        n_class1_contexts=n_c1_ctx,
        n_class2_contexts=n_c2_ctx,
        n_class1_alleles=len(allele_resolution.class1_alleles),
        n_class2_alleles=len(allele_resolution.class2_alleles),
        n_other_alleles=len(allele_resolution.other_alleles),
        per_predictor_contexts={
            k: int(v.get("n_unique_inputs", 0)) for k, v in plan.per_predictor_stats.items()
        },
        compatible_alleles_by_predictor={
            k: tuple(v)
            for k, v in plan.allele_compatibility.get("compatible_alleles_by_predictor", {}).items()
        },
        prefilter_predictors=pf_spec_preview[0] if pf_spec_preview is not None else None,
        prefilter_retention_fraction=prefilter_retention_fraction,
        colocate_pepsickle_on_gpu=effective_colocate_pepsickle,
        max_workers=max_concurrency,
        target_shard_minutes=float(target_shard_minutes),
        max_cost_usd=max_cost_usd,
        storage_target=storage_target,
        use_runplz_plan_call=False,
    )

    # Persist frozen pre-run plan.json for 1-command --spec replay (#963)
    plan_json_path = write_json_atomic(plan.to_dict(), out_root / "plan.json")
    if storage_target.is_cloud:
        try:
            sync_file_to_cloud(plan_json_path, storage_target)
        except Exception as exc:
            logger.debug("Could not pre-sync plan.json to cloud storage: %s", exc)

    tracker = ProteomeProgressTracker(
        out_root,
        run_id=run_group_id,
        species=plan.species,
        backend=cost_backend,
        storage_target=storage_target,
        schedule_estimate=schedule_estimate,
        runplz_group_id=run_group_id,
        max_cost_usd=max_cost_usd,
        live_progress=live_progress,
    )
    tracker.update_stage(
        "corpus",
        "succeeded",
        detail=f"{len(corpus.proteins_df):,} proteins, {len(enriched_contexts):,} unique contexts",
    )
    tracker.update_stage(
        "translation",
        "succeeded",
        detail=f"model={resolved_tmodel}, {len(enriched_contexts):,} enriched contexts",
    )

    normalized_reuse_archives: list[Path] = []
    if reuse_archives is not None:
        raw_reuse = [reuse_archives] if isinstance(reuse_archives, (str, Path)) else list(reuse_archives)
        for item in raw_reuse:
            p = Path(item).expanduser().resolve()
            if not p.is_dir():
                raise FileNotFoundError(f"reuse_archives directory not found: {p}")
            if p != out_root and p not in normalized_reuse_archives:
                normalized_reuse_archives.append(p)

    live_by_name: dict[str, Any | None] = {cap.name: obj for cap, obj in resolved_preds}
    caps_by_name: dict[str, PredictorCapability] = {cap.name: cap for cap, _ in resolved_preds}
    compat_by_pred: dict[str, tuple[str, ...]] = {
        k: tuple(v)
        for k, v in plan.allele_compatibility.get("compatible_alleles_by_predictor", {}).items()
    }

    # Optional Stage 2.5: --pilot 1-shard calibration + confirmation gate (#963)
    pilot_report: PilotCalibrationReport | None = None
    if pilot:
        tracker.update_stage("pilot", "running", detail=f"{pilot_shards} shard(s) per predictor")
        pilot_report = _run_pilot_calibration(
            resolved_preds=resolved_preds,
            enriched_contexts=enriched_contexts,
            compat_by_pred=compat_by_pred,
            c1_lengths=c1_lengths,
            c2_lengths=c2_lengths,
            all_lengths=all_lengths,
            initial_estimate=schedule_estimate,
            out_root=out_root,
            species=norm_species,
            pilot_shards=int(pilot_shards),
            float_precision=float_precision,
            compact_ids=compact_ids,
            dtu_cache=dtu_cache,
            netmhcpan_tarball=netmhcpan_tarball,
            has_prefilter=pf_spec_preview is not None,
            max_cost_usd=max_cost_usd,
            proteins_df=corpus.proteins_df,
            flank_length=plan.flank_length,
        )
        write_json_atomic(pilot_report.to_dict(), out_root / "pilot_report.json")
        logger.info("\n%s", format_pilot_report(pilot_report))
        tracker.update_stage(
            "pilot",
            "succeeded",
            detail=(
                f"calibrated cost ${pilot_report.calibrated_estimate.estimated_cost_usd:,.2f}, "
                f"wall {pilot_report.calibrated_estimate.critical_path_wall_minutes:.1f}m"
            ),
        )
        if max_cost_usd is not None and not pilot_report.calibrated_estimate.within_budget:
            cal_hi = pilot_report.calibrated_estimate.total_cost_usd_high
            msg = (
                f"Pilot-calibrated upper-bound cost (${cal_hi:,.2f} USD) exceeds "
                f"max_cost_usd=${float(max_cost_usd):,.2f}; aborting before full launch."
            )
            tracker.finish(status="budget_halted", error=msg)
            raise ValueError(msg)

        approved = bool(yes)
        if not approved and pilot_confirm is not None:
            approved = bool(pilot_confirm(pilot_report))

        pilot_report = PilotCalibrationReport(
            pilot_shards=pilot_report.pilot_shards,
            measurements=pilot_report.measurements,
            initial_estimate=pilot_report.initial_estimate,
            calibrated_estimate=pilot_report.calibrated_estimate,
            approved_for_full_run=approved,
        )
        write_json_atomic(pilot_report.to_dict(), out_root / "pilot_report.json")

        if not approved:
            tracker.finish(status="pilot_completed")
            pilot_manifest = {
                "schema": "topiary.proteome_archive.v2",
                "status": "pilot_completed",
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "species": plan.species,
                "assembly": plan.assembly,
                "ensembl_release": plan.ensembl_release,
                "alleles": list(plan.alleles),
                "lengths": list(plan.lengths),
                "flank_length": plan.flank_length,
                "group_id": run_group_id,
                "backend": plan.backend_resolution,
                "cost_and_schedule": pilot_report.calibrated_estimate.to_dict(),
                "pilot_calibration": pilot_report.to_dict(),
                "progress_files": {
                    "plan_json": "plan.json",
                    "pilot_report": "pilot_report.json",
                    "progress_json": "progress.json",
                    "progress_jsonl": "progress.jsonl",
                    "dashboard_html": "dashboard.html",
                },
                "predictors": {},
            }
            write_json_atomic(pilot_manifest, out_root / "manifest.json")
            if storage_target.is_cloud:
                sync_directory_to_cloud(storage_target, include_work=False)
            return ProteomeArchive(out_root)

        schedule_estimate = pilot_report.calibrated_estimate

    # Stage 3: Execute predictor waves (cloud DAG or local prefilter + scoring + haplotype)
    (
        enriched_contexts,
        predictor_audit,
        haplotype_audit,
        prefilter_audit,
        wave_receipts,
        dag_receipt,
    ) = _execute_proteome_waves(
        plan=plan,
        resolved_preds=resolved_preds,
        enriched_contexts=enriched_contexts,
        corpus=corpus,
        out_root=out_root,
        storage_target=storage_target,
        tracker=tracker,
        norm_species=norm_species,
        c1_lengths=c1_lengths,
        c2_lengths=c2_lengths,
        all_lengths=all_lengths,
        sample_sets=sample_sets,
        compat_by_pred=compat_by_pred,
        live_by_name=live_by_name,
        caps_by_name=caps_by_name,
        normalized_reuse_archives=normalized_reuse_archives,
        prefilter=prefilter,
        prefilter_predictors=prefilter_predictors,
        prefilter_max_rank=prefilter_max_rank,
        prefilter_scope=prefilter_scope,
        always_include_peptides=always_include_peptides,
        candidate_alleles_max_rank=candidate_alleles_max_rank,
        candidate_alleles_top_k=candidate_alleles_top_k,
        strict_alleles=strict_alleles,
        accept_noncommercial=accept_noncommercial,
        netmhcpan_tarball=netmhcpan_tarball,
        dtu_tarballs=dtu_tarballs,
        tools_dir=tools_dir,
        dtu_cache=dtu_cache,
        float_precision=float_precision,
        compact_ids=compact_ids,
        calibrate_ranks=calibrate_ranks,
        calibration_n_peptides=calibration_n_peptides,
        calibration_seed=calibration_seed,
        resume=resume,
        corpus_changed=corpus_changed,
        keep_prefilter_scores=keep_prefilter_scores,
        max_concurrency=max_concurrency,
        target_shard_minutes=target_shard_minutes,
        colocate_pepsickle_on_gpu=effective_colocate_pepsickle,
        detach=detach,
        run_group_id=run_group_id,
        backend_options=backend_options,
    )

    # Stage 4: Finalize manifest, rankings, MS QC, cloud sync, materialization, and report
    return _finalize_proteome_archive(
        out_root=out_root,
        plan=plan,
        corpus=corpus,
        enriched_contexts=enriched_contexts,
        storage_target=storage_target,
        tracker=tracker,
        run_group_id=run_group_id,
        corpus_fingerprint=corpus_fingerprint,
        tpm_digests=tpm_digests,
        extraction_stats=extraction_stats,
        translation_meta=translation_meta,
        prefilter_audit=prefilter_audit,
        wave_receipts=wave_receipts,
        dag_receipt=dag_receipt,
        schedule_estimate=schedule_estimate,
        pilot_report=pilot_report,
        caps_by_name=caps_by_name,
        predictor_audit=predictor_audit,
        haplotype_audit=haplotype_audit,
        prior_manifest=prior_manifest,
        resume=resume,
        corpus_changed=corpus_changed,
        excluded_canon=excluded_canon,
        parsed_allele_weights=parsed_allele_weights,
        cell_profiles=cell_profiles,
        resolved_cell_lines=resolved_cell_lines,
        cell_line_expr_meta=cell_line_expr_meta,
        cell_line_expr_by_sample=cell_line_expr_by_sample,
        transcript_tpm=transcript_tpm,
        gene_tpm=gene_tpm,
        cancer_type=cancer_type,
        hitlist_ms_summaries=hitlist_ms_summaries,
        hitlist_ligands_provenance=hitlist_ligands_provenance,
        hitlist_ligands_path=hitlist_ligands_path,
        normalized_reuse_archives=normalized_reuse_archives,
        float_precision=float_precision,
        compact_ids=compact_ids,
        occurrences_storage=occurrences_storage,
        store_flanks=store_flanks,
        keep_prefilter_scores=keep_prefilter_scores,
        rank_expr=rank_expr,
        detach=detach,
        materialize_output=materialize_output,
        report=report,
        report_dir=report_dir,
    )


def predict_cell_line(
    cell_line: str,
    *,
    output_dir: str | Path,
    reuse_archives: str | Path | Sequence[str | Path] | None = None,
    predictors: str | Sequence[Any] = "fast",
    species: str | None = None,
    use_cell_line_expression: bool = True,
    attach_hitlist_ligands: bool = False,
    hitlist_bundle: str | Path | None = None,
    hitlist_acquisition_modes: Sequence[str] | None = None,
    haplotype_mode: bool = True,
    report: bool = False,
    report_dir: str | Path | None = None,
    **kwargs: Any,
) -> ProteomeArchive | ProteomeExecutionPlan:
    """High-level one-call entry point to score a cell line with automatic genotype, expression, reuse, and Hitlist MS provenance.

    Resolves *cell_line*'s curated MHC Class I / II genotype (from
    ``hitlist.mhc_genotypes``), auto-infers *species* when omitted,
    reuses any already-scored per-allele ``pmhc/``, allele-independent
    ``processing/``, or matching-genotype ``haplotype/`` tables from
    *reuse_archives* before computing only missing alleles/contexts, attaches
    reference cell-line RNA expression (``hitlist.line_expression`` or cached
    ``oncoref`` HPA/CCLE), and records full allele, expression, and Hitlist
    DIA/DDA MS immunopeptidomics provenance.

    Parameters
    ----------
    cell_line : str
        Public cell line or inbred strain name from ``hitlist.mhc_genotypes``
        (e.g. ``"JY"``, ``"HeLa"``, ``"A549"``, ``"A-375"``, ``"MCF-7"``,
        ``"THP-1"``, ``"B16-F10"``).
    output_dir : str or Path
        Destination archive directory.
    reuse_archives : str, Path, or sequence of paths, optional
        One or more existing proteome archive directories from which to reuse
        already-scored per-allele ``pmhc/``, ``processing/``, and
        matching-genotype ``haplotype/`` tables without recomputing.
    predictors : str or sequence, default "fast"
        Predictor preset, names, or live predictor instances.
    species : str, optional
        Species override. When omitted, automatically inferred from
        :func:`resolve_cell_line_profile`.
    use_cell_line_expression : bool, default True
        Automatically attach reference cell-line gene TPM from ``hitlist`` or
        cached ``oncoref`` HPA/CCLE when explicit expression is not provided.
    attach_hitlist_ligands : bool, default False
        When ``True``, load observed MS MHC ligands (including DIA) for
        *cell_line* from a local Hitlist dataset bundle and attach
        ``hitlist_ms_observed`` / ``hitlist_dia_observed`` / ``hitlist_pmids``
        onto ``contexts.parquet`` (recording honest provenance without
        fabricating observations if no local bundle is built).
    hitlist_bundle : str or Path, optional
        Optional explicit path to a local Hitlist dataset bundle.
    hitlist_acquisition_modes : sequence of str, optional
        Optional acquisition-mode filter when attaching Hitlist ligands
        (e.g. ``["DIA"]``).
    haplotype_mode : bool, default True
        Run haplotype-aware presentation predictors (e.g. MHCflurry) over
        *cell_line*'s joint Class I genotype alongside reusable per-allele
        tables.
    **kwargs
        Forwarded directly to :func:`predict_proteome` (e.g. ``sequences``,
        ``proteome_fasta``, ``extra_variants``, ``lengths``, ``backend``,
        ``dry_run``, ``rank_expr``, etc.).

    Returns
    -------
    ProteomeArchive or ProteomeExecutionPlan
    """
    profile = resolve_cell_line_profile(cell_line)
    inferred_species = species if species is not None else profile.species
    return predict_proteome(
        output_dir=output_dir,
        species=inferred_species,
        cell_lines=[profile.name],
        haplotype_mode=haplotype_mode,
        use_cell_line_expression=use_cell_line_expression,
        reuse_archives=reuse_archives,
        attach_hitlist_ligands=attach_hitlist_ligands,
        hitlist_bundle=hitlist_bundle,
        hitlist_acquisition_modes=hitlist_acquisition_modes,
        predictors=predictors,
        report=report,
        report_dir=report_dir,
        **kwargs,
    )
