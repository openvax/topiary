"""Normalized Parquet proteome archive I/O, incremental resume/append, and flat materialization (#956).

Canonical archive directory layout::

    <output_dir>/
      proteins.parquet              # (protein_id, transcript_id, gene_id, gene_symbol, biotype, orf_source, protein_length, seq_id)
      transcripts.parquet           # transcript TPM + ln_translation_efficiency_residual / relative_translation_weight
      peptide_occurrences.parquet   # (peptide, seq_id, start_pos, n_flank, c_flank)
      contexts.parquet              # distinct (peptide, n_flank, c_flank) + peptide_tpm + synthesis rate + provenance
      processing/<predictor>.parquet
      pmhc/<predictor>.parquet
      calibration/<predictor>_ref10k.parquet
      rankings.parquet              # optional Topiary DSL ranking output
      manifest.json                 # full versions, species/release, SHA-256 digests, per-predictor audit counts

All writes use temp-file + ``os.replace`` atomic replacement so each completed
predictor wave persists safely on disk and interrupted runs resume cleanly.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from ..alleles import canonical_allele_name
from ..serialization import normalize_python_types


def write_parquet_atomic(df: pd.DataFrame, path: str | Path) -> Path:
    """Write a DataFrame to Parquet atomically via a sibling temporary file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def write_json_atomic(payload: Mapping[str, Any], path: str | Path) -> Path:
    """Write a JSON document atomically with deterministic formatting."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    encoded = json.dumps(normalize_python_types(dict(payload)), indent=2, sort_keys=True) + "\n"
    try:
        tmp_path.write_text(encoded, encoding="utf-8")
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def read_manifest(archive_dir: str | Path) -> dict[str, Any]:
    """Read ``manifest.json`` from a proteome archive directory."""
    path = Path(archive_dir) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"Proteome archive manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def processing_parquet_path(archive_dir: str | Path, predictor_name: str) -> Path:
    """Canonical path for an allele-agnostic processing predictor Parquet file."""
    safe = predictor_name.replace("/", "_")
    return Path(archive_dir) / "processing" / f"{safe}.parquet"


def pmhc_parquet_path(archive_dir: str | Path, predictor_name: str) -> Path:
    """Canonical path for an allele-dependent pMHC predictor Parquet file."""
    safe = predictor_name.replace("/", "_")
    return Path(archive_dir) / "pmhc" / f"{safe}.parquet"


def calibration_parquet_path(archive_dir: str | Path, predictor_name: str) -> Path:
    """Canonical path for an on-the-fly 10k reference calibration Parquet file."""
    safe = predictor_name.replace("/", "_")
    return Path(archive_dir) / "calibration" / f"{safe}_ref10k.parquet"


def clear_calibration_artifacts(archive_dir: str | Path) -> None:
    """Remove persisted ``calibration/*.parquet`` files when refitting on a changed corpus."""
    cal_dir = Path(archive_dir) / "calibration"
    if cal_dir.is_dir():
        for path in cal_dir.glob("*.parquet"):
            path.unlink(missing_ok=True)


def clear_archive_artifacts(archive_dir: str | Path) -> None:
    """Remove known proteome archive artifacts so ``resume=False`` matches a clean directory."""
    root = Path(archive_dir)
    for name in (
        "proteins.parquet",
        "transcripts.parquet",
        "peptide_occurrences.parquet",
        "contexts.parquet",
        "rankings.parquet",
        "manifest.json",
    ):
        (root / name).unlink(missing_ok=True)
    for subdir in ("processing", "pmhc", "calibration"):
        sub_path = root / subdir
        if sub_path.is_dir():
            for path in sub_path.glob("*.parquet"):
                path.unlink(missing_ok=True)


def existing_key_frame(path: Path, key_columns: list[str]) -> pd.DataFrame | None:
    """Load only the key columns from an existing Parquet artifact for delta planning."""
    if not path.is_file():
        return None
    df = pd.read_parquet(path, columns=key_columns)
    return df.drop_duplicates(subset=key_columns).reset_index(drop=True)


def compute_missing_keys(
    requested_keys: pd.DataFrame,
    existing_keys: pd.DataFrame | None,
    key_columns: list[str],
) -> pd.DataFrame:
    """Return rows from *requested_keys* absent from *existing_keys* on *key_columns*."""
    if existing_keys is None or existing_keys.empty or requested_keys.empty:
        return requested_keys.reset_index(drop=True)
    existing_dedup = existing_keys[key_columns].drop_duplicates()
    merged = requested_keys[key_columns].merge(
        existing_dedup,
        on=key_columns,
        how="left",
        indicator=True,
    )
    missing = merged.loc[merged["_merge"] == "left_only", key_columns]
    return missing.reset_index(drop=True)


def merge_parquet_incremental(
    new_df: pd.DataFrame,
    path: Path,
    key_columns: list[str],
) -> pd.DataFrame:
    """Merge *new_df* with any existing Parquet at *path* (deduped on *key_columns*) and write atomically."""
    if path.is_file():
        old_df = pd.read_parquet(path)
        if not old_df.empty and not new_df.empty:
            combined = pd.concat([old_df, new_df], ignore_index=True)
            combined = combined.drop_duplicates(subset=key_columns, keep="last").reset_index(drop=True)
        elif not old_df.empty:
            combined = old_df
        else:
            combined = new_df
    else:
        combined = new_df
    write_parquet_atomic(combined, path)
    return combined


class ProteomeArchive:
    """Handle for inspecting and materializing a normalized Topiary proteome archive."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    @property
    def manifest(self) -> dict[str, Any]:
        return read_manifest(self.root)

    def _manifest_or_none(self) -> dict[str, Any] | None:
        if not self.manifest_path.is_file():
            return None
        return read_manifest(self.root)

    def _allowed_predictor_stems(self) -> set[str] | None:
        manifest = self._manifest_or_none()
        if manifest is None:
            return None
        predictors = manifest.get("predictors")
        if not isinstance(predictors, Mapping):
            return None
        return {str(name).replace("/", "_") for name in predictors}

    def proteins(self) -> pd.DataFrame:
        return pd.read_parquet(self.root / "proteins.parquet")

    def transcripts(self) -> pd.DataFrame | None:
        p = self.root / "transcripts.parquet"
        return pd.read_parquet(p) if p.is_file() else None

    def occurrences(self) -> pd.DataFrame:
        return pd.read_parquet(self.root / "peptide_occurrences.parquet")

    def contexts(self) -> pd.DataFrame:
        return pd.read_parquet(self.root / "contexts.parquet")

    def processing_predictors(self) -> list[str]:
        proc_dir = self.root / "processing"
        if not proc_dir.is_dir():
            return []
        stems = sorted(p.stem for p in proc_dir.glob("*.parquet"))
        allowed = self._allowed_predictor_stems()
        if allowed is not None:
            stems = [s for s in stems if s in allowed]
        return stems

    def pmhc_predictors(self) -> list[str]:
        pmhc_dir = self.root / "pmhc"
        if not pmhc_dir.is_dir():
            return []
        stems = sorted(p.stem for p in pmhc_dir.glob("*.parquet"))
        allowed = self._allowed_predictor_stems()
        if allowed is not None:
            stems = [s for s in stems if s in allowed]
        return stems

    def processing(self, predictor_name: str) -> pd.DataFrame:
        return pd.read_parquet(processing_parquet_path(self.root, predictor_name))

    def pmhc(self, predictor_name: str) -> pd.DataFrame:
        return pd.read_parquet(pmhc_parquet_path(self.root, predictor_name))

    def calibration(self, predictor_name: str) -> pd.DataFrame | None:
        p = calibration_parquet_path(self.root, predictor_name)
        return pd.read_parquet(p) if p.is_file() else None

    def rankings(self) -> pd.DataFrame | None:
        manifest = self._manifest_or_none()
        if manifest is not None and "rankings_path" in manifest:
            recorded = manifest.get("rankings_path")
            if not recorded:
                return None
            candidate = Path(str(recorded))
            if not candidate.is_file():
                candidate = self.root / candidate.name
            return pd.read_parquet(candidate) if candidate.is_file() else None
        p = self.root / "rankings.parquet"
        return pd.read_parquet(p) if p.is_file() else None

    def materialize_sample_table(
        self,
        *,
        alleles: Iterable[str] | None = None,
        output_path: str | Path | None = None,
        include_processing: bool = True,
        include_pmhc: bool = True,
        include_rankings: bool = True,
        cta_gene_ids: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """Convenience wrapper around :func:`materialize_sample_table`."""
        return materialize_sample_table(
            self.root,
            alleles=alleles,
            output_path=output_path,
            include_processing=include_processing,
            include_pmhc=include_pmhc,
            include_rankings=include_rankings,
            cta_gene_ids=cta_gene_ids,
        )


def materialize_sample_table(
    archive_dir: str | Path,
    *,
    alleles: Iterable[str] | None = None,
    output_path: str | Path | None = None,
    include_processing: bool = True,
    include_pmhc: bool = True,
    include_rankings: bool = True,
    cta_gene_ids: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Join a normalized proteome archive into one flat sample table for exploration or downstream handoff.

    Keeps canonical proteins, CTAs, and ncORFs unified with explicit
    ``orf_source`` / ``is_cta`` flags rather than splitting them into separate
    directories. When pMHC predictors are present, expands across the requested
    (or recorded) alleles and joins both flank-sensitive ``(peptide, n_flank_R,
    c_flank_R, allele)`` and flank-blind ``(peptide, allele)`` prediction
    tables along with allele-agnostic processing tables.

    Parameters
    ----------
    archive_dir : str or Path
        Directory created by :func:`predict_proteome`.
    alleles : iterable of str, optional
        Optional allele subset (canonicalized via ``mhcgnomes``). When omitted,
        includes all alleles present in ``pmhc/*.parquet``.
    output_path : str or Path, optional
        Optional Parquet (``.parquet``) or TSV/CSV destination path written
        atomically.
    include_processing : bool, default True
        Join ``processing/*.parquet`` tables.
    include_pmhc : bool, default True
        Join ``pmhc/*.parquet`` tables.
    include_rankings : bool, default True
        Join ``rankings.parquet`` if present.
    cta_gene_ids : iterable of str, optional
        Optional set of Ensembl gene IDs used to stamp a boolean ``is_cta``
        flag onto ``primary_gene_id`` (or ``gene_id``).

    Returns
    -------
    pandas.DataFrame
    """
    archive = ProteomeArchive(archive_dir)
    base = archive.contexts().copy()

    if cta_gene_ids is not None:
        cta_set = {str(g).strip() for g in cta_gene_ids if str(g).strip()}
        gene_col = "primary_gene_id" if "primary_gene_id" in base.columns else (
            "gene_id" if "gene_id" in base.columns else None
        )
        if gene_col is not None:
            base["is_cta"] = base[gene_col].fillna("").astype(str).isin(cta_set)
        else:
            base["is_cta"] = False

    # Join allele-agnostic processing tables onto base contexts first
    if include_processing:
        for pred_name in archive.processing_predictors():
            proc_df = archive.processing(pred_name)
            if proc_df.empty:
                continue
            base = _left_join_context_table(base, proc_df)

    # Collect allele-bearing tables (pMHC predictions and/or allele-specific rankings)
    # so the allele dimension is preserved identically regardless of include_pmhc or
    # Parquet row order (#959).
    pmhc_names = archive.pmhc_predictors() if include_pmhc else []
    target_alleles: list[str] | None = None
    if alleles is not None:
        seen_targets: set[str] = set()
        target_alleles = []
        for a in alleles:
            text = str(a).strip()
            if not text:
                continue
            canon = canonical_allele_name(text)
            if canon not in seen_targets:
                seen_targets.add(canon)
                target_alleles.append(canon)

    observed_alleles_set: set[str] = set()
    has_allele_source = False
    pmhc_frames: list[pd.DataFrame] = []
    for pred_name in pmhc_names:
        p_df = _canonicalize_allele_column(archive.pmhc(pred_name))
        if "allele" in p_df.columns:
            has_allele_source = True
        if p_df.empty:
            continue
        if target_alleles is not None and "allele" in p_df.columns:
            p_df = p_df.loc[p_df["allele"].isin(target_alleles)].reset_index(drop=True)
        if p_df.empty:
            continue
        pmhc_frames.append(p_df)
        if "allele" in p_df.columns:
            observed_alleles_set.update(str(a) for a in p_df["allele"].dropna().unique().tolist())

    rank_df: pd.DataFrame | None = None
    if include_rankings:
        raw_rank_df = archive.rankings()
        if raw_rank_df is not None:
            rank_df = _canonicalize_allele_column(raw_rank_df)
            if "allele" in rank_df.columns:
                has_allele_source = True
                if target_alleles is not None:
                    rank_df = rank_df.loc[rank_df["allele"].isin(target_alleles)].reset_index(drop=True)
                observed_alleles_set.update(
                    str(a) for a in rank_df["allele"].dropna().unique().tolist()
                )

    if has_allele_source:
        allele_grid = target_alleles if target_alleles is not None else sorted(observed_alleles_set)
        if allele_grid and not base.empty:
            allele_df = pd.DataFrame({"allele": allele_grid})
            flat = base.merge(allele_df, how="cross")
        elif target_alleles is not None and len(target_alleles) == 0:
            flat = base.iloc[0:0].copy()
            flat["allele"] = pd.Series(dtype="object")
        else:
            flat = base
    else:
        flat = base

    for p_df in pmhc_frames:
        flat = _left_join_context_table(flat, p_df)

    if rank_df is not None and (not rank_df.empty or has_allele_source):
        flat = _left_join_context_table(flat, rank_df)

    if output_path is not None:
        out_p = Path(output_path).expanduser()
        if out_p.suffix.lower() in (".parquet", ".pq"):
            write_parquet_atomic(flat, out_p)
        elif out_p.suffix.lower() == ".csv":
            out_p.parent.mkdir(parents=True, exist_ok=True)
            flat.to_csv(out_p, index=False)
        else:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            flat.to_csv(out_p, sep="\t", index=False)
    return flat


def _canonicalize_allele_column(df: pd.DataFrame) -> pd.DataFrame:
    """Canonicalize distinct non-null values in ``df['allele']`` via ``mhcgnomes``."""
    if "allele" not in df.columns or df.empty:
        return df
    uniq = df["allele"].dropna().unique().tolist()
    mapping = {a: canonical_allele_name(str(a)) for a in uniq}
    if all(k == v for k, v in mapping.items()):
        return df
    out = df.copy()
    out["allele"] = out["allele"].map(mapping)
    return out


def _left_join_context_table(base: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    """Join a flank-blind or flank-trimmed predictor table onto *base* safely."""
    if base.empty:
        return base
    if "allele" in right.columns and "allele" not in base.columns:
        raise ValueError(
            "Cannot join an allele-specific table onto an allele-free base frame; "
            "expand the base frame over alleles first."
        )
    has_allele = "allele" in right.columns and "allele" in base.columns
    has_flanks = "n_flank" in right.columns and "c_flank" in right.columns
    key_cols = ["peptide"]
    if has_flanks:
        key_cols.extend(["n_flank", "c_flank"])
    if has_allele:
        key_cols.append("allele")

    val_cols = [c for c in right.columns if c not in key_cols and c not in base.columns]
    if not val_cols:
        return base
    if right.empty:
        out = base.copy()
        for col in val_cols:
            dt = right[col].dtype
            target_dtype = "object" if pd.api.types.is_bool_dtype(dt) else dt
            out[col] = pd.Series(index=out.index, dtype=target_dtype)
        return out

    right_clean = right[key_cols + val_cols].drop_duplicates(subset=key_cols, keep="last")
    if not has_flanks:
        return base.merge(right_clean, on=key_cols, how="left")

    # Trim base flanks to the exact radius stored in right_clean so e.g. 10-aa
    # HLApollo or 8-aa Pepsickle tables join cleanly onto 15-aa contexts.
    rn = int(right_clean["n_flank"].fillna("").astype(str).str.len().max() or 0)
    rc = int(right_clean["c_flank"].fillna("").astype(str).str.len().max() or 0)
    tmp_n = "__join_n_flank__"
    tmp_c = "__join_c_flank__"
    work = base.copy()
    work[tmp_n] = work["n_flank"].fillna("").astype(str).str[-rn:] if rn > 0 else ""
    work[tmp_c] = work["c_flank"].fillna("").astype(str).str[:rc] if rc > 0 else ""
    renamed_right = right_clean.rename(columns={"n_flank": tmp_n, "c_flank": tmp_c})
    join_keys = ["peptide", tmp_n, tmp_c] + (["allele"] if has_allele else [])
    merged = work.merge(renamed_right, on=join_keys, how="left")
    return merged.drop(columns=[tmp_n, tmp_c])
