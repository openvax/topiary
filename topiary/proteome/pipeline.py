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

from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pyensembl import normalize_species_name

from .. import __version__ as TOPIARY_VERSION
from ..protein_synthesis import (
    ALT_PROTEIN_SYNTHESIS_RATE_COLUMN,
    LN_COMPOSITIONAL_REGRESSION_RESIDUAL_UNITS,
    LN_TRANSLATION_EFFICIENCY_RESIDUAL_COLUMN,
    PEPTIDE_TPM_COLUMN,
    PROTEIN_SYNTHESIS_RATE_COLUMN,
    RELATIVE_PROTEIN_SYNTHESIS_RATE_COLUMN,
    RELATIVE_TRANSLATION_WEIGHT_COLUMN,
    load_orfdata_translation_table,
    normalize_transcript_id,
    predict_orfdata_translation_weights,
    predict_protein_synthesis_rate,
)
from ..ranking.kinds import stated_values
from ..rna.expression_loader import load_expression
from ..rna.gene_expression import load_gene_expression
from ..rna.proxy_expression import load_cohort_proxy_expression
from .archive import (
    ProteomeArchive,
    clear_archive_artifacts,
    clear_calibration_artifacts,
    materialize_sample_table,
    pmhc_parquet_path,
    processing_parquet_path,
    read_manifest,
    write_json_atomic,
    write_parquet_atomic,
)
from .corpus import (
    ProteomeCorpus,
    extract_peptide_contexts,
    load_proteome_corpus,
    sha256_file,
)
from .execution import (
    apply_prefilter,
    build_candidate_allele_mask,
    build_runplz_wave_specs,
    dispatch_runplz_waves,
    run_predictor_local,
)
from .planning import (
    PredictorCapability,
    ProteomeExecutionPlan,
    build_wave_schedule,
    filter_contexts_for_capability,
    normalize_alleles,
    resolve_execution_backend,
    resolve_predictor_list,
)

logger = logging.getLogger(__name__)

VALID_TRANSLATION_MODELS: tuple[str, ...] = (
    "auto",
    "simple",
    "joint",
    "table",
    "ribonn",
    "none",
)

RANKING_PRESETS: dict[str, str] = {
    "open-source-default": (
        "where(mhc_gene == 'C', 0.50, 1.0) * "
        "inv_rank_geomean(presentation['mhcflurry'].rank, presentation['mhcprime'].rank, "
        "floor=0.01, weights=[0.60, 0.40]) * "
        "(1 + relative_protein_synthesis_rate).log2()"
    ),
    "mhcflurry-synthesis": (
        "where(mhc_gene == 'C', 0.50, 1.0) * "
        "presentation['mhcflurry'].rank.inv_rank(0.01) * "
        "(1 + relative_protein_synthesis_rate).log2()"
    ),
}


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
    enriched = contexts_df.copy()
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

    # Pre-extracted somatic peptide mode: wildtype-transcript translation efficiency inheritance
    if corpus.is_preextracted:
        if translation_obj is not None and not enriched.empty:
            enriched = _inherit_somatic_translation_weights(
                enriched,
                translation_obj=translation_obj,
                translation_weight_alpha=translation_weight_alpha,
            )
    elif (transcript_tpm_obj is not None or translation_obj is not None) and not occurrences_df.empty:
        # Join (peptide, seq_id) -> (seq_id, transcript_id, biotype) without double-counting
        # identical (peptide, transcript_id) pairs.
        seq_to_tx = corpus.proteins_df[["seq_id", "transcript_id", "biotype"]].copy()
        seq_to_tx = seq_to_tx[stated_values(seq_to_tx["transcript_id"])]
        if not seq_to_tx.empty:
            pep_tx = (
                occurrences_df[["peptide", "seq_id"]]
                .drop_duplicates()
                .merge(seq_to_tx, on="seq_id", how="inner")[["peptide", "transcript_id", "biotype"]]
                .drop_duplicates()
                .reset_index(drop=True)
            )
            if not pep_tx.empty:
                synth_df = predict_protein_synthesis_rate(
                    pep_tx,
                    transcript_tpm=transcript_tpm_obj,
                    transcript_translation=translation_obj,
                    translation_units=translation_units,
                    ensembl_release=ensembl_release,
                    species=species,
                    assembly=assembly,
                    require_release_match=False,
                )
                synth_cols = [c for c in synth_df.columns if c != "peptide" and c not in enriched.columns]
                if synth_cols:
                    enriched = enriched.merge(
                        synth_df[["peptide", *synth_cols]],
                        on="peptide",
                        how="left",
                    )

    # Optional gene-level TPM or OncoRef cancer-type proxy expression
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

    if gene_tpm is not None and gene_col is not None and not enriched.empty:
        if isinstance(gene_tpm, Mapping):
            g_map = {str(k): float(v) for k, v in gene_tpm.items()}
        else:
            gtab = load_gene_expression(str(gene_tpm))
            g_map = dict(zip(gtab.df["gene_id"].astype(str), gtab.df["value"].astype(float), strict=True))
        enriched["gene_tpm"] = enriched[gene_col].fillna("").astype(str).map(g_map).astype("float64")
        enriched["gene_expression_provenance"] = np.where(
            enriched["gene_tpm"].notna(), "measured", pd.NA
        )

    if cancer_type is not None and (gene_col is not None or sym_col is not None) and not enriched.empty:
        proxy = load_cohort_proxy_expression(cancer_type, species=species)
        proxy_vals: list[float] = []
        for idx in range(len(enriched)):
            gid = str(enriched[gene_col].iloc[idx] or "") if gene_col else ""
            gsym = str(enriched[sym_col].iloc[idx] or "") if sym_col else ""
            entry = proxy.lookup(gene_id=gid or None, gene_name=gsym or None)
            proxy_vals.append(float(entry.tpm) if entry is not None and entry.tpm is not None else float("nan"))
        enriched["cohort_proxy_gene_tpm"] = np.asarray(proxy_vals, dtype="float64")
        if "gene_tpm" not in enriched.columns:
            enriched["gene_tpm"] = enriched["cohort_proxy_gene_tpm"]
            enriched["gene_expression_provenance"] = np.where(
                enriched["gene_tpm"].notna(), "approximated", pd.NA
            )

    return enriched, tx_summary_df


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
    return h.hexdigest()


def _evaluate_archive_rankings(
    archive_dir: Path,
    *,
    alleles: Sequence[str],
    rank_expr: str | Any,
) -> pd.DataFrame:
    """Evaluate a Topiary DSL ranking expression over the archive's materialized predictions."""
    from ..ranking import as_dsl_node, evaluate_scores

    expr_str = RANKING_PRESETS.get(rank_expr, rank_expr) if isinstance(rank_expr, str) else rank_expr
    node = as_dsl_node(expr_str)

    flat = materialize_sample_table(
        archive_dir,
        alleles=alleles if alleles else None,
        include_processing=True,
        include_pmhc=True,
        include_rankings=False,
    )
    if flat.empty:
        return pd.DataFrame(columns=["peptide", "n_flank", "c_flank", "allele", "rank_score"])

    # Convert canonical wide pMHC columns into Topiary long-form rows when the expression
    # references Presentation[...] / Affinity[...], otherwise evaluate directly on flat columns.
    long_rows: list[dict[str, Any]] = []
    meta_cols = [
        c for c in flat.columns
        if c
        in (
            "peptide",
            "n_flank",
            "c_flank",
            "allele",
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

    method_specs = (
        ("mhcflurry", "pMHC_presentation", "mhcflurry_pres", "mhcflurry_pres_pr"),
        ("mhcflurry", "pMHC_affinity", "mhcflurry_ba", "mhcflurry_ba_pr"),
        ("mhcprime", "pMHC_presentation", "mhcprime_score", "mhcprime_pr"),
        ("netmhcpan", "pMHC_presentation", "netmhcpan_el", "netmhcpan_el_pr"),
        ("netmhcpan", "pMHC_affinity", "netmhcpan_ba", "netmhcpan_ba_pr"),
        ("bigmhc_el", "pMHC_presentation", "bigmhc_el", "bigmhc_el_pr"),
        ("caphla_el", "pMHC_presentation", "caphla_el", "caphla_el_pr"),
        ("hlapollo", "pMHC_presentation", "hlapollo_logit", "hlapollo_per_allele_pr"),
    )
    active_specs = [
        spec for spec in method_specs
        if spec[2] in flat.columns or spec[3] in flat.columns
    ]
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
        eval_df = pd.DataFrame(long_rows)
        eval_df["rank_score"] = evaluate_scores(
            eval_df,
            node,
            group_keys=["peptide", "source_sequence_name", "allele"],
        ).to_numpy(dtype="float64")
        key_df = (
            eval_df[
                ["peptide", "n_flank", "c_flank", "allele", "source_sequence_name", "rank_score"]
            ]
            .drop_duplicates(subset=["peptide", "source_sequence_name", "allele"])
            .reset_index(drop=True)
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
    out = scored.drop_duplicates(subset=group_keys).reset_index(drop=True)
    return out.sort_values("rank_score", ascending=False, na_position="last", kind="mergesort").reset_index(drop=True)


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
    alleles: Iterable[str] | None = None,
    predictors: str | Sequence[Any] = "fast",
    lengths: Sequence[int] = (8, 9, 10, 11, 12),
    flank_length: int = 15,
    translation_model: str = "auto",
    translation_weight_alpha: float = 1.0,
    prefilter: tuple[str, float] | None = None,
    always_include_peptides: Iterable[str] | None = None,
    accept_noncommercial: bool = False,
    netmhcpan_tarball: str | Path | None = None,
    dtu_cache: str | Path | None = None,
    backend: str = "auto",
    output_dir: str | Path | None = None,
    corpus: ProteomeCorpus | None = None,
    contexts_df: pd.DataFrame | None = None,
    extraction_stats: dict[str, Any] | None = None,
) -> ProteomeExecutionPlan:
    """Build a complete dry-run :class:`ProteomeExecutionPlan` without executing predictors."""
    norm_species = normalize_species_name(species)
    backend_info = resolve_execution_backend(backend)
    require_dtu = backend_info["execution_mode"] == "runplz"

    resolved_preds = resolve_predictor_list(
        predictors,
        species=norm_species,
        accept_noncommercial=accept_noncommercial,
        netmhcpan_tarball=netmhcpan_tarball,
        dtu_cache=dtu_cache,
        require_dtu_staging=require_dtu,
    )
    caps = tuple(cap for cap, _ in resolved_preds)
    norm_alleles = normalize_alleles(alleles, species=None)
    if any(c.is_allele_dependent for c in caps) and not norm_alleles:
        allele_preds = [c.name for c in caps if c.is_allele_dependent]
        raise ValueError(
            f"Allele-dependent predictor(s) {allele_preds} require at least one allele "
            "(pass alleles=[...] or --alleles)."
        )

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
        )
    if contexts_df is None or extraction_stats is None:
        _, contexts_df, extraction_stats = extract_peptide_contexts(
            corpus,
            lengths=lengths,
            flank_length=flank_length,
            always_include_peptides=always_include_peptides,
        )

    per_pred: dict[str, dict[str, Any]] = {}
    for cap in caps:
        _, pstats = filter_contexts_for_capability(contexts_df, cap)
        per_pred[cap.name] = {
            **pstats,
            "wave_profile": cap.wave_profile,
            "is_allele_dependent": cap.is_allele_dependent,
            "license_tier": cap.license_tier,
            "requires_calibration": cap.requires_calibration,
        }

    waves = build_wave_schedule(caps)
    prefilter_info = (
        {"predictor": prefilter[0], "max_rank": float(prefilter[1])}
        if prefilter is not None
        else None
    )
    return ProteomeExecutionPlan(
        species=norm_species,
        ensembl_release=corpus.provenance.get("ensembl_release", ensembl_release),
        assembly=corpus.provenance.get("assembly", assembly),
        alleles=norm_alleles,
        lengths=tuple(int(x) for x in lengths),
        flank_length=int(flank_length),
        translation_model=resolved_tmodel,
        translation_weight_alpha=float(translation_weight_alpha),
        backend_resolution=backend_info,
        capabilities=caps,
        waves=waves,
        corpus_provenance=dict(corpus.provenance),
        extraction_stats=dict(extraction_stats),
        per_predictor_stats=per_pred,
        prefilter=prefilter_info,
        output_dir=str(Path(output_dir).expanduser()) if output_dir is not None else None,
    )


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
    alleles: Iterable[str] | None = None,
    predictors: str | Sequence[Any] = "fast",
    lengths: Sequence[int] = (8, 9, 10, 11, 12),
    flank_length: int = 15,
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
    always_include_peptides: Iterable[str] | None = None,
    candidate_alleles_max_rank: float | None = None,
    candidate_alleles_top_k: int = 2,
    calibrate_ranks: bool = True,
    calibration_n_peptides: int = 10_000,
    calibration_seed: int = 42,
    rank_expr: str | Any | None = None,
    accept_noncommercial: bool = False,
    netmhcpan_tarball: str | Path | None = None,
    dtu_cache: str | Path | None = None,
    backend: str = "auto",
    backend_options: Mapping[str, Any] | None = None,
    resume: bool = True,
    dry_run: bool = False,
    materialize_output: str | Path | None = None,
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
    norm_species = normalize_species_name(species)
    resolved_tmodel = _resolve_translation_model_choice(translation_model, norm_species)
    need_tx_seqs = include_transcript_sequences or (
        resolved_tmodel in ("simple", "joint", "ribonn")
        and transcript_translation is None
        and input_peptides is None
        and proteome_fasta is None
        and sequences is None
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
        include_transcript_sequences=need_tx_seqs,
    )
    occurrences_df, contexts_df, extraction_stats = extract_peptide_contexts(
        corpus,
        lengths=lengths,
        flank_length=flank_length,
        always_include_peptides=always_include_peptides,
    )

    plan = plan_proteome_run(
        species=norm_species,
        ensembl_release=corpus.provenance.get("ensembl_release", ensembl_release),
        assembly=corpus.provenance.get("assembly", assembly),
        alleles=alleles,
        predictors=predictors,
        lengths=lengths,
        flank_length=flank_length,
        translation_model=resolved_tmodel,
        translation_weight_alpha=translation_weight_alpha,
        prefilter=prefilter,
        always_include_peptides=always_include_peptides,
        accept_noncommercial=accept_noncommercial,
        netmhcpan_tarball=netmhcpan_tarball,
        dtu_cache=dtu_cache,
        backend=backend,
        output_dir=output_dir,
        corpus=corpus,
        contexts_df=contexts_df,
        extraction_stats=extraction_stats,
    )
    if dry_run:
        return plan

    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    corpus_fingerprint = _compute_corpus_fingerprint(
        corpus,
        species=plan.species,
        assembly=plan.assembly,
        ensembl_release=plan.ensembl_release,
        lengths=plan.lengths,
        flank_length=plan.flank_length,
    )
    prior_manifest: dict[str, Any] | None = None
    if resume and (out_root / "manifest.json").is_file():
        try:
            prior_manifest = read_manifest(out_root)
        except Exception:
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

    # Persist Stage 1 corpus tables immediately
    write_parquet_atomic(corpus.proteins_df, out_root / "proteins.parquet")
    write_parquet_atomic(occurrences_df, out_root / "peptide_occurrences.parquet")

    # Stage 2: Transcript translation efficiency + RNA expression -> Stage 4a abundance aggregation
    tpm_obj, tpm_digests = _load_transcript_tpm_input(transcript_tpm)
    translation_obj, resolved_tr_units, translation_meta = _resolve_stage2_translation(
        corpus=corpus,
        resolved_model=resolved_tmodel,
        species=norm_species,
        assembly=plan.assembly,
        ensembl_release=plan.ensembl_release,
        translation_panel=translation_panel,
        translation_weight_alpha=translation_weight_alpha,
        transcript_translation=transcript_translation,
        translation_units=translation_units,
        translation_download=translation_download,
        translation_cache_root=translation_cache_root,
        translation_model_obj=translation_model_obj,
    )
    enriched_contexts, transcripts_summary = _aggregate_abundance_onto_contexts(
        corpus=corpus,
        occurrences_df=occurrences_df,
        contexts_df=contexts_df,
        transcript_tpm_obj=tpm_obj,
        translation_obj=translation_obj,
        translation_units=resolved_tr_units,
        translation_weight_alpha=translation_weight_alpha,
        gene_tpm=gene_tpm,
        cancer_type=cancer_type,
        species=norm_species,
        ensembl_release=plan.ensembl_release,
        assembly=plan.assembly,
    )
    write_parquet_atomic(transcripts_summary, out_root / "transcripts.parquet")
    write_parquet_atomic(enriched_contexts, out_root / "contexts.parquet")

    # Resolve live predictor instances (if passed in predictors list)
    resolved_preds = resolve_predictor_list(
        predictors,
        species=norm_species,
        accept_noncommercial=accept_noncommercial,
        netmhcpan_tarball=netmhcpan_tarball,
        dtu_cache=dtu_cache,
        require_dtu_staging=(plan.backend_resolution["execution_mode"] == "runplz"),
    )
    live_by_name: dict[str, Any | None] = {cap.name: obj for cap, obj in resolved_preds}
    caps_by_name: dict[str, PredictorCapability] = {cap.name: cap for cap, _ in resolved_preds}

    # Stage 3: Execute predictor waves (prefilter first if requested)
    scoring_contexts = enriched_contexts
    prefilter_audit: dict[str, Any] | None = None
    candidate_mask: pd.DataFrame | None = None
    predictor_audit: dict[str, dict[str, Any]] = {}
    already_scored: set[str] = set()

    if prefilter is not None:
        pf_name_raw, pf_max_rank = prefilter
        pf_list = resolve_predictor_list(
            [pf_name_raw],
            species=norm_species,
            accept_noncommercial=accept_noncommercial,
            netmhcpan_tarball=netmhcpan_tarball,
            dtu_cache=dtu_cache,
        )
        pf_cap, _ = pf_list[0]
        pf_live = live_by_name.get(pf_cap.name)
        pf_resume = resume and not (corpus_changed and pf_cap.requires_calibration)
        pf_df, pf_stats = run_predictor_local(
            pf_cap,
            scoring_contexts,
            plan.alleles,
            archive_dir=out_root,
            live_predictor=pf_live,
            resume=pf_resume,
            calibrate_ranks=calibrate_ranks,
            calibration_n_peptides=calibration_n_peptides,
            calibration_seed=calibration_seed,
            dtu_cache=dtu_cache,
            netmhcpan_tarball=netmhcpan_tarball,
        )
        predictor_audit[pf_cap.name] = pf_stats
        already_scored.add(pf_cap.name)
        scoring_contexts, prefilter_audit = apply_prefilter(
            scoring_contexts,
            pf_df,
            max_rank=float(pf_max_rank),
            always_include_peptides=always_include_peptides,
        )
        if candidate_alleles_max_rank is not None:
            candidate_mask = build_candidate_allele_mask(
                pf_df,
                max_rank=float(candidate_alleles_max_rank),
                top_k=candidate_alleles_top_k,
            )

    remaining_caps = [cap for cap, _ in resolved_preds if cap.name not in already_scored]
    wave_receipts: dict[str, Any] = {}

    if plan.backend_resolution["execution_mode"] == "runplz" and remaining_caps:
        rem_waves = build_wave_schedule(remaining_caps)
        wave_specs = build_runplz_wave_specs(rem_waves, n_inputs=len(scoring_contexts))
        wave_receipts = dispatch_runplz_waves(
            wave_specs,
            runplz_backend=str(plan.backend_resolution["runplz_backend"]),
            archive_dir=out_root,
            alleles=plan.alleles,
            resume=resume,
            backend_options=backend_options,
        )
        for wave_res in wave_receipts.values():
            if isinstance(wave_res, Mapping) and isinstance(wave_res.get("predictors"), Mapping):
                for pname, pstats in wave_res["predictors"].items():
                    predictor_audit[str(pname)] = dict(pstats)
    else:
        for cap in remaining_caps:
            use_mask = (
                candidate_mask
                if (candidate_mask is not None and cap.name == "hlapollo")
                else None
            )
            cap_resume = resume and not (corpus_changed and cap.requires_calibration)
            _, pstats = run_predictor_local(
                cap,
                scoring_contexts,
                plan.alleles,
                archive_dir=out_root,
                live_predictor=live_by_name.get(cap.name),
                resume=cap_resume,
                candidate_allele_mask=use_mask,
                calibrate_ranks=calibrate_ranks,
                calibration_n_peptides=calibration_n_peptides,
                calibration_seed=calibration_seed,
                dtu_cache=dtu_cache,
                netmhcpan_tarball=netmhcpan_tarball,
            )
            predictor_audit[cap.name] = pstats

    # Stage 4b & 5: Build manifest with current run's active predictors before evaluating
    # rankings so Stage 4b materialization matches the exact manifest and stale rankings
    # from earlier runs can never leak when rank_expr is None (#960).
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
            if (
                pmhc_parquet_path(out_root, str(prior_name)).is_file()
                or processing_parquet_path(out_root, str(prior_name)).is_file()
            ):
                manifest_predictors[str(prior_name)] = dict(prior_entry)
    for name in caps_by_name:
        manifest_predictors[name] = {
            **caps_by_name[name].to_dict(),
            **predictor_audit.get(name, {}),
        }

    if rank_expr is None:
        (out_root / "rankings.parquet").unlink(missing_ok=True)

    manifest = {
        "schema": "topiary.proteome_archive.v1",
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
        "lengths": list(plan.lengths),
        "flank_length": plan.flank_length,
        "backend": plan.backend_resolution,
        "corpus": {
            **corpus.provenance,
            "fingerprint": corpus_fingerprint,
            "input_digests": {**corpus.provenance.get("input_digests", {}), **tpm_digests},
        },
        "extraction": extraction_stats,
        "translation": translation_meta,
        "prefilter": prefilter_audit,
        "waves": {k: list(v) for k, v in plan.waves.items()},
        "wave_receipts": wave_receipts,
        "predictors": manifest_predictors,
        "rank_expr": None,
        "rankings_path": None,
    }
    write_json_atomic(manifest, out_root / "manifest.json")

    if rank_expr is not None:
        rankings_df = _evaluate_archive_rankings(
            out_root,
            alleles=plan.alleles,
            rank_expr=rank_expr,
        )
        write_parquet_atomic(rankings_df, out_root / "rankings.parquet")
        manifest["rank_expr"] = rank_expr if isinstance(rank_expr, str) else repr(rank_expr)
        manifest["rankings_path"] = str(out_root / "rankings.parquet")
        write_json_atomic(manifest, out_root / "manifest.json")

    if materialize_output is not None:
        materialize_sample_table(
            out_root,
            alleles=plan.alleles if plan.alleles else None,
            output_path=materialize_output,
        )

    return ProteomeArchive(out_root)
