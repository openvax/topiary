"""Normalized Parquet proteome archive I/O, per-allele storage, and streaming materialization (#956, #962).

Canonical flat, human-readable archive layout (schema ``topiary.proteome_archive.v2``)::

    <output_dir>/
      manifest.json                        # versions, species/release, allele compatibility, audit counts
      proteins.parquet                     # (protein_id, transcript_id, gene_id, gene_symbol, biotype, orf_source, protein_length, seq_id)
      transcripts.parquet                  # transcript TPM + ln_translation_efficiency_residual / relative_translation_weight
      peptide_occurrences.parquet          # (peptide, seq_id, start_pos, n_flank, c_flank)
      contexts.parquet                     # distinct (peptide, n_flank, c_flank) + context_id + abundance + context_source/is_mutant
      alleles.parquet                      # canonical alleles, species, MHC class, gene, global frequency, panel source
      processing/<predictor>.parquet       # allele-invariant: scored ONCE regardless of # alleles
      pmhc/<predictor>/<SAFE_ALLELE>.parquet  # ONE immutable ZSTD+BYTE_STREAM_SPLIT file per allele
      calibration/<predictor>_ref10k.parquet
      rankings.parquet                     # optional Topiary DSL ranking output
      .work/                               # hidden ephemeral scratch/shard staging (auto-cleaned on finish)

Schema v1 archives (monolithic ``pmhc/<predictor>.parquet``) remain 100%
readable via :class:`ProteomeArchive` and :func:`materialize_sample_table`.

All writes use temp-file + ``os.replace`` atomic replacement with ZSTD
compression, ``BYTE_STREAM_SPLIT`` float encoding, and dictionary-encoded
categorical strings so multi-hundred-allele archives stay compact and never
rewrite existing allele files when new alleles are appended.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..alleles import canonical_allele_name
from ..serialization import normalize_python_types
from .corpus import contexts_need_flank_reconstruction, reconstruct_context_flanks

VALID_FLOAT_PRECISIONS: tuple[str, ...] = ("float32", "float16", "float64", "preserve")

# Columns whose values are bounded probabilities / percentile ranks / cleavage
# probabilities safe to store in float16 when compact float16 precision is requested.
# Unbounded nM affinities (*_ba) and logits (*_logit) always stay >= float32.
_FLOAT16_SAFE_SUFFIXES: tuple[str, ...] = (
    "_pr",
    "_pres",
    "_pres_no_flank",
    "_el",
    "_el_no_flank",
    "_im",
    "_score",
    "_proc",
    "_proc_no_flank",
    "_cterm",
    "_nterm_cterm",
    "_internal_survival",
    "_cterm_max_internal",
    "_prec",
    "_internal",
    "_k0",
    "_max_k0_4",
    "_max_overhang",
)

_DEFAULT_DICT_COLUMNS: frozenset[str] = frozenset({
    "allele",
    "orf_source",
    "primary_orf_source",
    "context_source",
    "biotype",
    "mhc_class",
    "mhc_gene",
    "mhc_prefix",
    "species",
    "gene_expression_provenance",
})

_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_allele_filename(allele: str) -> str:
    """Return a clean, readable, filesystem-safe filename stem for one MHC allele.

    Examples
    --------
    - ``"HLA-A*02:01"`` -> ``"HLA-A_02_01"``
    - ``"HLA-DQA1*01:01/DQB1*05:01"`` -> ``"HLA-DQA1_01_01__DQB1_05_01"``
    - ``"H2-K*b"`` -> ``"H2-K_b"``
    - ``"DLA-88*508:01"`` -> ``"DLA-88_508_01"``
    """
    text = str(allele).strip()
    if not text:
        raise ValueError("Allele name cannot be empty.")
    try:
        canon = canonical_allele_name(text)
    except Exception:
        canon = text
    # Encode alpha/beta heterodimer '/' distinctly as '__' before replacing '*' and ':'
    encoded = canon.replace("/", "__").replace("*", "_").replace(":", "_")
    encoded = _SAFE_TOKEN_RE.sub("_", encoded).strip("_")
    return encoded or "unknown_allele"


def _downcast_floats_for_parquet(df: pd.DataFrame, float_precision: str) -> pd.DataFrame:
    if float_precision not in VALID_FLOAT_PRECISIONS:
        raise ValueError(
            f"Unsupported float_precision {float_precision!r}; "
            f"expected one of {VALID_FLOAT_PRECISIONS}."
        )
    if float_precision in ("preserve", "float64") or df.empty:
        return df

    out = df.copy()
    for col in out.columns:
        if not pd.api.types.is_float_dtype(out[col].dtype):
            continue
        if float_precision == "float32":
            out[col] = out[col].astype("float32")
        elif float_precision == "float16":
            # Keep unbounded nM affinity (_ba, _ba_no_flank) and logits (_logit) at float32 to prevent overflow
            if col.endswith(_FLOAT16_SAFE_SUFFIXES) and not col.endswith(("_ba", "_ba_no_flank", "_logit")):
                out[col] = out[col].astype("float16")
            else:
                out[col] = out[col].astype("float32")
    return out


def write_parquet_atomic(
    df: pd.DataFrame,
    path: str | Path,
    *,
    compression: str = "zstd",
    compression_level: int | None = 3,
    float_precision: str = "preserve",
    use_byte_stream_split: bool = True,
    dictionary_columns: Sequence[str] | None = None,
) -> Path:
    """Write a DataFrame to Parquet atomically with ZSTD compression and optional float downcasting.

    Uses ``BYTE_STREAM_SPLIT`` on ``float32`` / ``float64`` columns and
    dictionary encoding on low-cardinality categorical columns (``allele``,
    ``orf_source``, ``context_source``, etc.) for ~2.5–3× smaller archives.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{os.getpid()}.tmp")

    prepared = _downcast_floats_for_parquet(df, float_precision)
    table = pa.Table.from_pandas(prepared, preserve_index=False)

    dict_cols = set(_DEFAULT_DICT_COLUMNS)
    if dictionary_columns is not None:
        dict_cols.update(dictionary_columns)
    active_dict_cols = [
        f.name
        for f in table.schema
        if f.name in dict_cols and (pa.types.is_string(f.type) or pa.types.is_large_string(f.type))
    ]

    bss_cols: list[str] = []
    if use_byte_stream_split:
        for f in table.schema:
            if pa.types.is_float32(f.type) or pa.types.is_float64(f.type):
                bss_cols.append(f.name)

    write_kwargs: dict[str, Any] = {
        "compression": compression,
        "use_dictionary": active_dict_cols if active_dict_cols else True,
    }
    if compression_level is not None and compression.lower() in ("zstd", "gzip", "brotli"):
        write_kwargs["compression_level"] = int(compression_level)
    if bss_cols:
        write_kwargs["use_byte_stream_split"] = bss_cols

    try:
        pq.write_table(table, tmp_path, **write_kwargs)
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


def safe_sample_filename(sample_name: str) -> str:
    """Return a clean filesystem-safe filename stem for a sample or cell line."""
    text = str(sample_name).strip()
    if not text:
        raise ValueError("Sample name cannot be empty.")
    encoded = _SAFE_TOKEN_RE.sub("_", text).strip("_")
    return encoded or "sample"


def samples_parquet_path(archive_dir: str | Path) -> Path:
    """Canonical path for ``samples.parquet`` sample / cell-line genotype catalog."""
    return Path(archive_dir) / "samples.parquet"


def haplotype_predictor_dir(archive_dir: str | Path, predictor_name: str) -> Path:
    """Directory holding per-sample joint allele-set predictions under ``haplotype/<predictor>/``."""
    safe = predictor_name.replace("/", "_")
    return Path(archive_dir) / "haplotype" / safe


def haplotype_sample_parquet_path(
    archive_dir: str | Path,
    predictor_name: str,
    sample_name: str,
) -> Path:
    """Canonical path for one sample's joint haplotype predictions: ``haplotype/<predictor>/<SAFE_SAMPLE>.parquet``."""
    return haplotype_predictor_dir(archive_dir, predictor_name) / f"{safe_sample_filename(sample_name)}.parquet"


def alleles_parquet_path(archive_dir: str | Path) -> Path:
    """Canonical path for ``alleles.parquet`` metadata catalog."""
    return Path(archive_dir) / "alleles.parquet"


def processing_parquet_path(archive_dir: str | Path, predictor_name: str) -> Path:
    """Canonical path for an allele-agnostic processing predictor Parquet file."""
    safe = predictor_name.replace("/", "_")
    return Path(archive_dir) / "processing" / f"{safe}.parquet"


def pmhc_parquet_path(archive_dir: str | Path, predictor_name: str) -> Path:
    """Legacy v1 monolithic path for an allele-dependent pMHC predictor Parquet file."""
    safe = predictor_name.replace("/", "_")
    return Path(archive_dir) / "pmhc" / f"{safe}.parquet"


def pmhc_predictor_dir(archive_dir: str | Path, predictor_name: str) -> Path:
    """Schema v2 directory holding one Parquet file per allele under ``pmhc/<predictor>/``."""
    safe = predictor_name.replace("/", "_")
    return Path(archive_dir) / "pmhc" / safe


def pmhc_allele_parquet_path(
    archive_dir: str | Path,
    predictor_name: str,
    allele: str,
) -> Path:
    """Canonical schema v2 path for one allele of a pMHC predictor: ``pmhc/<predictor>/<SAFE_ALLELE>.parquet``."""
    return pmhc_predictor_dir(archive_dir, predictor_name) / f"{safe_allele_filename(allele)}.parquet"


def calibration_parquet_path(archive_dir: str | Path, predictor_name: str) -> Path:
    """Canonical path for an on-the-fly 10k reference calibration Parquet file."""
    safe = predictor_name.replace("/", "_")
    return Path(archive_dir) / "calibration" / f"{safe}_ref10k.parquet"


def work_dir_path(archive_dir: str | Path) -> Path:
    """Hidden ephemeral staging directory ``.work/`` used for in-flight cloud shards."""
    return Path(archive_dir) / ".work"


def clear_calibration_artifacts(archive_dir: str | Path) -> None:
    """Remove persisted ``calibration/*.parquet`` files when refitting on a changed corpus."""
    cal_dir = Path(archive_dir) / "calibration"
    if cal_dir.is_dir():
        for path in cal_dir.rglob("*.parquet"):
            path.unlink(missing_ok=True)


def clear_archive_artifacts(archive_dir: str | Path) -> None:
    """Remove known proteome archive artifacts so ``resume=False`` matches a clean directory."""
    root = Path(archive_dir)
    for name in (
        "proteins.parquet",
        "transcripts.parquet",
        "peptide_occurrences.parquet",
        "contexts.parquet",
        "alleles.parquet",
        "samples.parquet",
        "hitlist_ligands.parquet",
        "rankings.parquet",
        "manifest.json",
    ):
        (root / name).unlink(missing_ok=True)
    for subdir in ("processing", "pmhc", "haplotype", "calibration", ".work"):
        sub_path = root / subdir
        if sub_path.is_dir():
            shutil.rmtree(sub_path, ignore_errors=True)


def existing_key_frame(path: Path, key_columns: list[str]) -> pd.DataFrame | None:
    """Load only the key columns from an existing Parquet artifact for delta planning."""
    if not path.is_file():
        return None
    schema_cols = set(pq.read_schema(path).names)
    available = [c for c in key_columns if c in schema_cols]
    if len(available) != len(key_columns):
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
    *,
    float_precision: str = "float32",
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
    write_parquet_atomic(combined, path, float_precision=float_precision)
    return combined


def _collect_pmhc_files_for_predictor(
    root: Path,
    predictor_name: str,
    target_alleles: Sequence[str] | None = None,
) -> tuple[list[Path], bool]:
    """Locate per-allele v2 files (preferred) or legacy v1 monolithic file for *predictor_name*.

    Returns ``(parquet_paths, is_v2_layout)``.
    """
    pred_dir = pmhc_predictor_dir(root, predictor_name)
    if pred_dir.is_dir():
        if target_alleles is not None:
            matched: list[Path] = []
            for al in target_alleles:
                safe = safe_allele_filename(al)
                direct = pred_dir / f"{safe}.parquet"
                if direct.is_file():
                    matched.append(direct)
                    continue
                sub_dir = pred_dir / safe
                if sub_dir.is_dir():
                    matched.extend(sorted(sub_dir.glob("*.parquet")))
            return matched, True
        files = sorted(
            p for p in pred_dir.rglob("*.parquet") if p.is_file() and not p.name.startswith(".")
        )
        return files, True

    legacy = pmhc_parquet_path(root, predictor_name)
    if legacy.is_file():
        return [legacy], False
    return [], False


def _archive_flank_length(archive_root: Path) -> int:
    manifest_p = archive_root / "manifest.json"
    if manifest_p.is_file():
        try:
            data = json.loads(manifest_p.read_text(encoding="utf-8"))
            if isinstance(data, Mapping) and data.get("flank_length") is not None:
                return int(data["flank_length"])
        except Exception:
            pass
    return 15


def _restore_compact_context_columns(
    df: pd.DataFrame,
    archive_root: Path,
    *,
    contexts_lookup: pd.DataFrame | None = None,
    include_flanks: bool | None = None,
) -> pd.DataFrame:
    """Restore ``peptide`` (and optional ``n_flank``/``c_flank``) when stored via compact ``context_id``."""
    if df.empty or "peptide" in df.columns or "context_id" not in df.columns:
        return df

    if contexts_lookup is None:
        ctx_path = archive_root / "contexts.parquet"
        if not ctx_path.is_file():
            return df
        schema_names = set(pq.read_schema(ctx_path).names)
        if "context_id" not in schema_names:
            return df
        read_cols = ["context_id", "peptide"]
        if include_flanks is not False:
            for c in ("n_flank", "c_flank", "primary_seq_id", "primary_start_pos", "peptide_length"):
                if c in schema_names:
                    read_cols.append(c)
        contexts_lookup = pd.read_parquet(ctx_path, columns=read_cols)

    # Restrict lookup to matched context_ids before optional on-demand flank reconstruction
    needed_ids = set(df["context_id"].dropna().tolist())
    contexts_lookup = contexts_lookup.loc[contexts_lookup["context_id"].isin(needed_ids)].copy()

    if (
        include_flanks is not False
        and contexts_need_flank_reconstruction(contexts_lookup)
        and (archive_root / "proteins.parquet").is_file()
    ):
        proteins_df = pd.read_parquet(archive_root / "proteins.parquet")
        contexts_lookup = reconstruct_context_flanks(
            contexts_lookup,
            proteins_df,
            flank_length=_archive_flank_length(archive_root),
        )

    join_cols = [c for c in ("peptide", "n_flank", "c_flank") if c in contexts_lookup.columns and c not in df.columns]
    if include_flanks is False:
        join_cols = [c for c in join_cols if c == "peptide"]
    if not join_cols:
        return df

    merged = df.merge(
        contexts_lookup[["context_id", *join_cols]].drop_duplicates(subset=["context_id"]),
        on="context_id",
        how="left",
    )
    # Place biological key columns first for clean readability
    lead = [c for c in ("peptide", "n_flank", "c_flank", "allele") if c in merged.columns]
    rest = [c for c in merged.columns if c not in lead and c != "context_id"]
    return merged[lead + rest]


class ProteomeArchive:
    """Handle for inspecting and materializing a normalized Topiary proteome archive (v2 and v1)."""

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

    def occurrences(self, *, restore_sequences: bool = True) -> pd.DataFrame:
        """Read ``peptide_occurrences.parquet``, restoring compact coordinate rows on demand."""
        occ_path = self.root / "peptide_occurrences.parquet"
        df = pd.read_parquet(occ_path)
        if not restore_sequences or "peptide" in df.columns or "context_id" not in df.columns:
            return df
        ctx_path = self.root / "contexts.parquet"
        if not ctx_path.is_file():
            return df
        ctx_schema = set(pq.read_schema(ctx_path).names)
        ctx_cols = [
            c
            for c in ("context_id", "peptide", "peptide_length", "n_flank", "c_flank")
            if c in ctx_schema
        ]
        ctx_df = pd.read_parquet(ctx_path, columns=ctx_cols).drop_duplicates(subset=["context_id"])
        merged = df.merge(ctx_df, on="context_id", how="left")
        if contexts_need_flank_reconstruction(merged) and (self.root / "proteins.parquet").is_file():
            merged = reconstruct_context_flanks(
                merged,
                self.proteins(),
                flank_length=_archive_flank_length(self.root),
                seq_id_col="seq_id",
                start_pos_col="start_pos",
            )
        for col in ("n_flank", "c_flank"):
            if col not in merged.columns:
                merged[col] = ""
        return pd.DataFrame({
            "peptide": merged["peptide"],
            "seq_id": merged["seq_id"].astype("int64"),
            "start_pos": merged["start_pos"].astype("int64"),
            "n_flank": merged["n_flank"],
            "c_flank": merged["c_flank"],
        })

    def contexts(self, *, include_flanks: bool | None = None) -> pd.DataFrame:
        """Read ``contexts.parquet``, reconstructing unstored flanks from ``proteins.parquet`` on demand."""
        ctx_path = self.root / "contexts.parquet"
        if include_flanks is False:
            schema_names = pq.read_schema(ctx_path).names
            keep = [c for c in schema_names if c not in ("n_flank", "c_flank")]
            return pd.read_parquet(ctx_path, columns=keep)
        df = pd.read_parquet(ctx_path)
        if contexts_need_flank_reconstruction(df) and (self.root / "proteins.parquet").is_file():
            reconstructed = reconstruct_context_flanks(
                df,
                self.proteins(),
                flank_length=_archive_flank_length(self.root),
            )
            # Keep biological column order consistent with store_flanks=True archives
            if "peptide" in reconstructed.columns:
                cols = [c for c in reconstructed.columns if c not in ("n_flank", "c_flank")]
                pep_pos = cols.index("peptide") + 1
                ordered = cols[:pep_pos] + ["n_flank", "c_flank"] + cols[pep_pos:]
                return reconstructed[ordered]
            return reconstructed
        return df

    def alleles(self) -> pd.DataFrame | None:
        p = alleles_parquet_path(self.root)
        return pd.read_parquet(p) if p.is_file() else None

    def samples(self) -> pd.DataFrame | None:
        p = samples_parquet_path(self.root)
        return pd.read_parquet(p) if p.is_file() else None

    def hitlist_ligands(self) -> pd.DataFrame | None:
        """Read attached Hitlist observed MS MHC ligands (``hitlist_ligands.parquet``), if present."""
        p = self.root / "hitlist_ligands.parquet"
        return pd.read_parquet(p) if p.is_file() else None

    @property
    def provenance(self) -> dict[str, Any]:
        """Return allele, expression, Hitlist MS ligand, and reuse provenance from ``manifest.json``."""
        prov = self.manifest.get("provenance")
        return dict(prov) if isinstance(prov, Mapping) else {}

    def haplotype_predictors(self) -> list[str]:
        hap_dir = self.root / "haplotype"
        if not hap_dir.is_dir():
            return []
        stems = sorted(
            entry.name
            for entry in hap_dir.iterdir()
            if entry.is_dir() and not entry.name.startswith(".") and any(entry.rglob("*.parquet"))
        )
        allowed = self._allowed_predictor_stems()
        if allowed is not None:
            stems = [s for s in stems if s in allowed]
        return stems

    def haplotype(
        self,
        predictor_name: str,
        *,
        samples: Iterable[str] | None = None,
    ) -> pd.DataFrame:
        """Read joint allele-set (haplotype) predictions for *predictor_name*."""
        pred_dir = haplotype_predictor_dir(self.root, predictor_name)
        if not pred_dir.is_dir():
            raise FileNotFoundError(
                f"No haplotype predictions found for {predictor_name!r} under {self.root / 'haplotype'}"
            )
        if samples is not None:
            files = [
                pred_dir / f"{safe_sample_filename(str(s))}.parquet"
                for s in samples
                if str(s).strip()
            ]
            files = [p for p in files if p.is_file()]
        else:
            files = sorted(
                p for p in pred_dir.glob("*.parquet") if p.is_file() and not p.name.startswith(".")
            )
        if not files:
            return pd.DataFrame()
        frames = [pd.read_parquet(p) for p in files]
        combined = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
        return _restore_compact_context_columns(combined, self.root)

    def processing_predictors(self) -> list[str]:
        proc_dir = self.root / "processing"
        if not proc_dir.is_dir():
            return []
        stems = sorted(p.stem for p in proc_dir.glob("*.parquet") if not p.name.startswith("."))
        allowed = self._allowed_predictor_stems()
        if allowed is not None:
            stems = [s for s in stems if s in allowed]
        return stems

    def pmhc_predictors(self) -> list[str]:
        pmhc_dir = self.root / "pmhc"
        if not pmhc_dir.is_dir():
            return []
        stems_set: set[str] = set()
        for entry in pmhc_dir.iterdir():
            if entry.name.startswith("."):
                continue
            if entry.is_file() and entry.suffix == ".parquet":
                stems_set.add(entry.stem)
            elif entry.is_dir() and any(entry.rglob("*.parquet")):
                stems_set.add(entry.name)
        stems = sorted(stems_set)
        allowed = self._allowed_predictor_stems()
        if allowed is not None:
            stems = [s for s in stems if s in allowed]
        return stems

    def pmhc_alleles(self, predictor_name: str) -> list[str]:
        """List alleles persisted for *predictor_name* without loading full score tables."""
        files, is_v2 = _collect_pmhc_files_for_predictor(self.root, predictor_name)
        if not files:
            return []
        found: set[str] = set()
        for p in files:
            schema_cols = set(pq.read_schema(p).names)
            if "allele" in schema_cols:
                al_df = pd.read_parquet(p, columns=["allele"])
                found.update(str(a) for a in al_df["allele"].dropna().unique().tolist())
            elif is_v2:
                found.add(p.stem)
        return sorted(found)

    def processing(self, predictor_name: str) -> pd.DataFrame:
        df = pd.read_parquet(processing_parquet_path(self.root, predictor_name))
        return _restore_compact_context_columns(df, self.root)

    def pmhc(
        self,
        predictor_name: str,
        *,
        alleles: Iterable[str] | None = None,
        columns: Sequence[str] | None = None,
        restore_peptides: bool = True,
    ) -> pd.DataFrame:
        """Read pMHC predictions for *predictor_name* with per-allele selective Parquet I/O.

        When *alleles* is supplied on a schema v2 archive, opens ONLY the
        matching ``pmhc/<predictor>/<SAFE_ALLELE>.parquet`` files instead of
        scanning the full archive. Seamlessly reads legacy v1 flat files with
        PyArrow predicate pushdown as well.
        """
        target_alleles: list[str] | None = None
        if alleles is not None:
            target_alleles = list(
                dict.fromkeys(
                    canonical_allele_name(str(a).strip())
                    for a in alleles
                    if str(a).strip()
                )
            )
            if not target_alleles:
                return pd.DataFrame()

        files, is_v2 = _collect_pmhc_files_for_predictor(
            self.root, predictor_name, target_alleles=target_alleles
        )
        if not files:
            pred_dir = pmhc_predictor_dir(self.root, predictor_name)
            legacy_file = pmhc_parquet_path(self.root, predictor_name)
            if not is_v2 and not pred_dir.is_dir() and not legacy_file.is_file():
                raise FileNotFoundError(
                    f"No pMHC predictions found for {predictor_name!r} under {self.root / 'pmhc'}"
                )
            # Preserve predictor column schema when requested allele(s) are absent from v2 dir
            if pred_dir.is_dir():
                any_files = sorted(
                    p for p in pred_dir.rglob("*.parquet")
                    if p.is_file() and not p.name.startswith(".")
                )
                if any_files:
                    read_cols = list(columns) if columns is not None else None
                    empty_df = pd.read_parquet(any_files[0], columns=read_cols).iloc[0:0]
                    return _restore_compact_context_columns(empty_df, self.root) if restore_peptides else empty_df
            return pd.DataFrame()

        frames: list[pd.DataFrame] = []
        read_cols = list(columns) if columns is not None else None
        for path in files:
            if not is_v2 and target_alleles is not None:
                # Predicate pushdown on legacy v1 monolithic Parquet file
                schema_names = set(pq.read_schema(path).names)
                if "allele" in schema_names:
                    part = pd.read_parquet(
                        path,
                        columns=read_cols,
                        filters=[("allele", "in", target_alleles)],
                    )
                else:
                    part = pd.read_parquet(path, columns=read_cols)
            else:
                part = pd.read_parquet(path, columns=read_cols)
            if not part.empty:
                frames.append(part)

        if not frames:
            # Preserve schema from first file when all requested slices are empty
            first_df = pd.read_parquet(files[0], columns=read_cols).iloc[0:0]
            return _restore_compact_context_columns(first_df, self.root) if restore_peptides else first_df

        combined = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
        if restore_peptides:
            manifest = self._manifest_or_none()
            pred_meta = (
                manifest.get("predictors", {}).get(predictor_name, {})
                if isinstance(manifest, Mapping) and isinstance(manifest.get("predictors"), Mapping)
                else {}
            )
            uses_flanks = pred_meta.get("uses_flanking_sequences") if isinstance(pred_meta, Mapping) else None
            combined = _restore_compact_context_columns(
                combined,
                self.root,
                include_flanks=uses_flanks,
            )
        return combined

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

    def sample(
        self,
        sample_name: str,
        *,
        output_path: str | Path | None = None,
        attach_cell_line_expression: bool = True,
        include_processing: bool = True,
        include_pmhc: bool = True,
        include_haplotype: bool = True,
        include_rankings: bool = True,
        only_mutants: bool = False,
        exclude_alleles: str | Iterable[str] | None = None,
        allele_weights: str | Sequence[str] | Mapping[str, float] | None = None,
    ) -> pd.DataFrame:
        """One-liner to materialize a cell line or sample's predictions, haplotype scores, and reference expression."""
        return self.materialize_sample_table(
            sample_name=sample_name,
            output_path=output_path,
            include_processing=include_processing,
            include_pmhc=include_pmhc,
            include_haplotype=include_haplotype,
            include_rankings=include_rankings,
            attach_cell_line_expression=attach_cell_line_expression,
            only_mutants=only_mutants,
            exclude_alleles=exclude_alleles,
            allele_weights=allele_weights,
        )

    def cell_line(
        self,
        cell_line_name: str,
        *,
        output_path: str | Path | None = None,
        attach_cell_line_expression: bool = True,
        include_processing: bool = True,
        include_pmhc: bool = True,
        include_haplotype: bool = True,
        include_rankings: bool = True,
        only_mutants: bool = False,
        exclude_alleles: str | Iterable[str] | None = None,
        allele_weights: str | Sequence[str] | Mapping[str, float] | None = None,
    ) -> pd.DataFrame:
        """Alias of :meth:`sample` for retrieving a single cell line's flat joined table."""
        return self.sample(
            cell_line_name,
            output_path=output_path,
            attach_cell_line_expression=attach_cell_line_expression,
            include_processing=include_processing,
            include_pmhc=include_pmhc,
            include_haplotype=include_haplotype,
            include_rankings=include_rankings,
            only_mutants=only_mutants,
            exclude_alleles=exclude_alleles,
            allele_weights=allele_weights,
        )

    def materialize_sample_table(
        self,
        *,
        alleles: Iterable[str] | None = None,
        sample_name: str | None = None,
        output_path: str | Path | None = None,
        include_processing: bool = True,
        include_pmhc: bool = True,
        include_haplotype: bool = True,
        include_rankings: bool = True,
        attach_cell_line_expression: bool = False,
        cta_gene_ids: Iterable[str] | None = None,
        gene_ids: Iterable[str] | None = None,
        context_sources: Iterable[str] | None = None,
        only_mutants: bool = False,
        exclude_alleles: str | Iterable[str] | None = None,
        allele_weights: str | Sequence[str] | Mapping[str, float] | None = None,
    ) -> pd.DataFrame:
        """Convenience wrapper around :func:`materialize_sample_table`."""
        return materialize_sample_table(
            self.root,
            alleles=alleles,
            sample_name=sample_name,
            output_path=output_path,
            include_processing=include_processing,
            include_pmhc=include_pmhc,
            include_haplotype=include_haplotype,
            include_rankings=include_rankings,
            attach_cell_line_expression=attach_cell_line_expression,
            cta_gene_ids=cta_gene_ids,
            gene_ids=gene_ids,
            context_sources=context_sources,
            only_mutants=only_mutants,
            exclude_alleles=exclude_alleles,
            allele_weights=allele_weights,
        )


def materialize_sample_table(
    archive_dir: str | Path,
    *,
    alleles: Iterable[str] | None = None,
    sample_name: str | None = None,
    output_path: str | Path | None = None,
    include_processing: bool = True,
    include_pmhc: bool = True,
    include_haplotype: bool = True,
    include_rankings: bool = True,
    attach_cell_line_expression: bool = False,
    cta_gene_ids: Iterable[str] | None = None,
    gene_ids: Iterable[str] | None = None,
    context_sources: Iterable[str] | None = None,
    only_mutants: bool = False,
    exclude_alleles: str | Iterable[str] | None = None,
    allele_weights: str | Sequence[str] | Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Join a normalized proteome archive into one flat sample table using per-allele streaming I/O.

    Filters ``contexts.parquet`` up front (by *gene_ids*, *context_sources*, or
    *only_mutants*), reads ONLY the requested ``pmhc/<predictor>/<SAFE_ALLELE>.parquet``
    files on v2 archives (or applies PyArrow predicate pushdown on v1 archives),
    and streams one allele at a time so slicing a 6-allele patient view out of a
    150-allele archive never materializes an unfiltered ``contexts x all_alleles``
    cross-join in memory.

    Parameters
    ----------
    archive_dir : str or Path
        Directory created by :func:`predict_proteome`.
    alleles : iterable of str, optional
        Optional allele subset (canonicalized via ``mhcgnomes``). When omitted,
        includes all alleles present in the archive.
    output_path : str or Path, optional
        Optional Parquet (``.parquet``) or TSV/CSV destination path written
        atomically.
    include_processing : bool, default True
        Join ``processing/*.parquet`` tables.
    include_pmhc : bool, default True
        Join ``pmhc/<predictor>/`` tables.
    include_rankings : bool, default True
        Join ``rankings.parquet`` if present.
    cta_gene_ids : iterable of str, optional
        Optional set of Ensembl gene IDs used to stamp a boolean ``is_cta``
        flag onto ``primary_gene_id`` (or ``gene_id``).
    gene_ids : iterable of str, optional
        Optional gene ID subset pushed down before joining pMHC tables.
    context_sources : iterable of str, optional
        Optional ``context_source`` filter (e.g. ``["somatic_variant", "ncorf"]``).
    only_mutants : bool, default False
        When ``True``, restrict to contexts with ``is_mutant == True``.
    exclude_alleles : str or iterable of str, optional
        Canonicalized via ``mhcgnomes``. Excluded (e.g. functionally lost LOH)
        alleles are removed from the materialized allele grid while preserving
        all remaining candidate contexts.
    allele_weights : str, sequence of str, or mapping of str to float, optional
        Optional per-allele presentation weights (e.g.
        ``{"HLA-B*08:01": 0.0, "HLA-C*07:06": 0.25}`` or
        ``"HLA-B*08:01=0.0,HLA-C*07:06=0.25"``). Attached as a float64
        ``allele_weight`` column (defaulting unmentioned alleles to ``1.0``).

    Returns
    -------
    pandas.DataFrame
    """
    from .qc import (
        normalize_excluded_alleles,
        parse_allele_weights,
        validate_allele_exclusion_and_weights,
    )

    excluded_canon = normalize_excluded_alleles(exclude_alleles)
    excluded_set = set(excluded_canon)
    parsed_weights = parse_allele_weights(allele_weights)
    validate_allele_exclusion_and_weights(excluded_canon, parsed_weights)

    archive = ProteomeArchive(archive_dir)
    manifest_data = archive._manifest_or_none()
    manifest_predictors = (
        manifest_data.get("predictors", {})
        if isinstance(manifest_data, Mapping) and isinstance(manifest_data.get("predictors"), Mapping)
        else {}
    )

    def _predictor_flank_radii(pred_name: str) -> tuple[int | None, int | None]:
        meta = manifest_predictors.get(pred_name)
        if not isinstance(meta, Mapping):
            return None, None
        rn = meta.get("flank_radius_n")
        rc = meta.get("flank_radius_c")
        return (int(rn) if rn is not None else None), (int(rc) if rc is not None else None)

    base = archive.contexts().copy()

    # If sample_name is given, resolve its exact allele set from samples.parquet (or cell line registry)
    if sample_name is not None and alleles is None:
        samples_df = archive.samples()
        if samples_df is not None and not samples_df.empty:
            hit = samples_df.loc[samples_df["sample_name"] == str(sample_name)]
            if not hit.empty:
                from ..ranking import split_allele_set

                raw_set = str(hit["allele_set"].iloc[0] or "")
                alleles = list(split_allele_set(raw_set))
        if alleles is None:
            from .alleles import resolve_cell_line_profile

            prof = resolve_cell_line_profile(sample_name)
            alleles = list(prof.alleles)

    # Optionally attach reference cell-line gene TPM on the fly for a specific sample/cell line
    if attach_cell_line_expression and sample_name is not None and not base.empty:
        from .alleles import load_cell_line_expression

        expr_map, expr_meta = load_cell_line_expression(sample_name)
        g_col = "primary_gene_id" if "primary_gene_id" in base.columns else (
            "gene_id" if "gene_id" in base.columns else None
        )
        if expr_map is not None and g_col is not None:
            base["cell_line_gene_tpm"] = base[g_col].fillna("").astype(str).map(expr_map).astype("float64")
            base["cell_line_expression_source"] = str(expr_meta.get("source") or "")
            if "gene_tpm" not in base.columns:
                base["gene_tpm"] = base["cell_line_gene_tpm"]
                base["gene_expression_provenance"] = "cell_line_reference"

    # Early predicate filtering on contexts before any allele expansion
    if only_mutants and "is_mutant" in base.columns:
        base = base.loc[base["is_mutant"].fillna(False).astype(bool)].reset_index(drop=True)
    if context_sources is not None and "context_source" in base.columns:
        src_set = {str(s).strip() for s in context_sources if str(s).strip()}
        base = base.loc[base["context_source"].fillna("").astype(str).isin(src_set)].reset_index(drop=True)
    if gene_ids is not None:
        g_set = {str(g).strip() for g in gene_ids if str(g).strip()}
        g_col = "primary_gene_id" if "primary_gene_id" in base.columns else (
            "gene_id" if "gene_id" in base.columns else None
        )
        if g_col is not None:
            base = base.loc[base[g_col].fillna("").astype(str).isin(g_set)].reset_index(drop=True)

    if cta_gene_ids is not None:
        cta_set = {str(g).strip() for g in cta_gene_ids if str(g).strip()}
        gene_col = "primary_gene_id" if "primary_gene_id" in base.columns else (
            "gene_id" if "gene_id" in base.columns else None
        )
        if gene_col is not None:
            base["is_cta"] = base[gene_col].fillna("").astype(str).isin(cta_set)
        else:
            base["is_cta"] = False

    # Join allele-agnostic processing tables onto filtered base contexts first
    if include_processing:
        for pred_name in archive.processing_predictors():
            proc_df = archive.processing(pred_name)
            if proc_df.empty:
                continue
            rn, rc = _predictor_flank_radii(pred_name)
            base = _left_join_context_table(base, proc_df, flank_radius_n=rn, flank_radius_c=rc)

    # Join sample-level joint haplotype tables onto base contexts when sample_name is specified
    if include_haplotype and sample_name is not None:
        for pred_name in archive.haplotype_predictors():
            hap_df = archive.haplotype(pred_name, samples=[sample_name])
            if hap_df.empty:
                continue
            hap_join = hap_df.drop(columns=["allele"], errors="ignore")
            rn, rc = _predictor_flank_radii(pred_name)
            base = _left_join_context_table(base, hap_join, flank_radius_n=rn, flank_radius_c=rc)

    # Resolve target allele grid without loading unrelated alleles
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
    for pred_name in pmhc_names:
        files, is_v2 = _collect_pmhc_files_for_predictor(archive.root, pred_name)
        if files:
            has_allele_source = True
            if target_alleles is None:
                observed_alleles_set.update(archive.pmhc_alleles(pred_name))

    rank_df: pd.DataFrame | None = None
    if include_rankings:
        raw_rank_df = archive.rankings()
        if raw_rank_df is not None:
            rank_df = _canonicalize_allele_column(raw_rank_df)
            if "allele" in rank_df.columns:
                has_allele_source = True
                if target_alleles is not None:
                    rank_df = rank_df.loc[rank_df["allele"].isin(target_alleles)].reset_index(drop=True)
                else:
                    observed_alleles_set.update(
                        str(a) for a in rank_df["allele"].dropna().unique().tolist()
                    )

    if has_allele_source:
        allele_grid = target_alleles if target_alleles is not None else sorted(observed_alleles_set)
        if excluded_set:
            allele_grid = [a for a in allele_grid if a not in excluded_set]
            if rank_df is not None and "allele" in rank_df.columns:
                rank_df = rank_df.loc[~rank_df["allele"].isin(excluded_set)].reset_index(drop=True)
        if (target_alleles is not None and len(target_alleles) == 0) or (excluded_set and not allele_grid):
            flat = base.iloc[0:0].copy()
            flat["allele"] = pd.Series(dtype="object")
            for pred_name in pmhc_names:
                p_empty = archive.pmhc(pred_name, alleles=None).iloc[0:0]
                if not p_empty.empty or len(p_empty.columns) > 0:
                    flat = _left_join_context_table(flat, p_empty)
            if rank_df is not None:
                flat = _left_join_context_table(flat, rank_df.iloc[0:0])
        elif allele_grid and not base.empty:
            # Stream one allele at a time so each join is strictly O(len(base)), never O(len(base) x N_all_alleles)
            allele_chunks: list[pd.DataFrame] = []
            for al in allele_grid:
                al_frame = base.copy()
                al_frame["allele"] = al
                for pred_name in pmhc_names:
                    p_al = archive.pmhc(pred_name, alleles=[al])
                    if not p_al.empty:
                        p_al = _canonicalize_allele_column(p_al)
                        if "allele" in p_al.columns:
                            p_al = p_al.loc[p_al["allele"] == al].reset_index(drop=True)
                    if not p_al.empty or len(p_al.columns) > 0:
                        rn, rc = _predictor_flank_radii(pred_name)
                        al_frame = _left_join_context_table(
                            al_frame, p_al, flank_radius_n=rn, flank_radius_c=rc
                        )
                if rank_df is not None:
                    r_al = (
                        rank_df.loc[rank_df["allele"] == al].reset_index(drop=True)
                        if "allele" in rank_df.columns
                        else rank_df
                    )
                    al_frame = _left_join_context_table(al_frame, r_al)
                allele_chunks.append(al_frame)
            flat = (
                allele_chunks[0]
                if len(allele_chunks) == 1
                else pd.concat(allele_chunks, ignore_index=True)
            )
        else:
            flat = base.copy()
            for pred_name in pmhc_names:
                p_df = _canonicalize_allele_column(archive.pmhc(pred_name, alleles=target_alleles))
                if excluded_set and "allele" in p_df.columns:
                    p_df = p_df.loc[~p_df["allele"].isin(excluded_set)].reset_index(drop=True)
                if not p_df.empty:
                    rn, rc = _predictor_flank_radii(pred_name)
                    flat = _left_join_context_table(flat, p_df, flank_radius_n=rn, flank_radius_c=rc)
            if rank_df is not None and not rank_df.empty:
                flat = _left_join_context_table(flat, rank_df)
    else:
        flat = base
        if rank_df is not None and not rank_df.empty:
            flat = _left_join_context_table(flat, rank_df)

    if parsed_weights:
        if "allele" in flat.columns:
            flat["allele_weight"] = (
                flat["allele"]
                .map(lambda a: parsed_weights.get(str(a), 1.0))
                .astype("float64")
            )
        else:
            flat["allele_weight"] = pd.Series(1.0, index=flat.index, dtype="float64")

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


def _left_join_context_table(
    base: pd.DataFrame,
    right: pd.DataFrame,
    *,
    flank_radius_n: int | None = None,
    flank_radius_c: int | None = None,
) -> pd.DataFrame:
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

    val_cols = [
        c for c in right.columns
        if c not in key_cols and c != "context_id" and c not in base.columns
    ]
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

    # Trim base flanks to the predictor's exact radius (from manifest when known,
    # else observed max flank length in right_clean) so e.g. 3-aa NetMHCpan 4.2,
    # 10-aa HLApollo, or 8-aa Pepsickle tables join cleanly onto 15-aa contexts.
    obs_rn = int(right_clean["n_flank"].fillna("").astype(str).str.len().max() or 0)
    obs_rc = int(right_clean["c_flank"].fillna("").astype(str).str.len().max() or 0)
    rn = max(int(flank_radius_n), obs_rn) if flank_radius_n is not None else obs_rn
    rc = max(int(flank_radius_c), obs_rc) if flank_radius_c is not None else obs_rc
    tmp_n = "__join_n_flank__"
    tmp_c = "__join_c_flank__"
    work = base.copy()
    work[tmp_n] = work["n_flank"].fillna("").astype(str).str[-rn:] if rn > 0 else ""
    work[tmp_c] = work["c_flank"].fillna("").astype(str).str[:rc] if rc > 0 else ""
    renamed_right = right_clean.rename(columns={"n_flank": tmp_n, "c_flank": tmp_c})
    join_keys = ["peptide", tmp_n, tmp_c] + (["allele"] if has_allele else [])
    merged = work.merge(renamed_right, on=join_keys, how="left")
    return merged.drop(columns=[tmp_n, tmp_c])
