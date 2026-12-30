"""Cloud storage targets, ``runplz.storage`` descriptors, transfer warnings, and artifact sync (#956, #964).

Supports local directories as well as cloud object-store, shared-filesystem,
and Modal volume URIs:

- ``s3://bucket/prefix`` (Amazon S3 or S3-compatible stores)
- ``gs://bucket/prefix`` (Google Cloud Storage)
- ``r2://bucket/prefix`` (Cloudflare R2)
- ``b2://bucket/prefix`` (Backblaze B2)
- ``shared://cluster-root/prefix`` (shared POSIX / NFS cluster storage)
- ``modal://volume-name/prefix`` (Modal persistent Volumes)

Delegates volume staging, direct worker output publication, and cross-region
egress transfer planning to :mod:`runplz.storage` whenever ``runplz`` is
installed, and supports incremental Parquet/JSON sync via ``fsspec``,
``pyarrow.fs``, or ``modal.Volume``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import importlib
import logging
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

CLOUD_STORAGE_SCHEMES: frozenset[str] = frozenset({"s3", "gs", "r2", "b2", "shared", "modal"})


@dataclass(frozen=True)
class ProteomeStorageTarget:
    """Normalized local or cloud storage target for a proteome archive."""

    raw_uri: str
    scheme: str
    is_cloud: bool
    local_root: Path
    bucket_or_volume: str | None = None
    prefix: str = ""
    endpoint_url: str | None = None
    storage_profile: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_uri": self.raw_uri,
            "scheme": self.scheme,
            "is_cloud": self.is_cloud,
            "local_root": str(self.local_root),
            "bucket_or_volume": self.bucket_or_volume,
            "prefix": self.prefix,
            "endpoint_url": self.endpoint_url,
            "storage_profile": self.storage_profile,
        }


def is_cloud_storage_uri(target: str | Path) -> bool:
    """Return True if *target* uses a supported cloud, shared, or Modal storage URI."""
    text = str(target).strip()
    if "://" not in text:
        return False
    scheme = urlparse(text).scheme.lower()
    return scheme in CLOUD_STORAGE_SCHEMES


def parse_storage_target(
    target: str | Path,
    *,
    local_staging_dir: str | Path | None = None,
    endpoint_url: str | None = None,
    storage_profile: str | None = None,
) -> ProteomeStorageTarget:
    """Parse a local path or cloud URI into a :class:`ProteomeStorageTarget`.

    For cloud URIs (``s3://``, ``gs://``, ``r2://``, ``b2://``, ``shared://``,
    ``modal://``), assigns a deterministic local staging directory unless
    *local_staging_dir* is explicitly provided so incremental Parquet writes
    and manifest commits remain atomic before publishing remotely.
    """
    raw = str(target).strip()
    if not raw:
        raise ValueError("Archive output_dir / storage target must be non-empty.")

    if not is_cloud_storage_uri(raw):
        local_root = Path(raw).expanduser().resolve()
        return ProteomeStorageTarget(
            raw_uri=str(local_root),
            scheme="file",
            is_cloud=False,
            local_root=local_root,
            endpoint_url=endpoint_url,
            storage_profile=storage_profile,
        )

    parsed = urlparse(raw)
    scheme = parsed.scheme.lower()
    bucket = parsed.netloc.strip()
    prefix = parsed.path.lstrip("/").rstrip("/")
    if not bucket:
        raise ValueError(
            f"Cloud storage URI {raw!r} must include a bucket, volume, or root name "
            f"(e.g. '{scheme}://my-bucket/proteome-archive')."
        )

    if local_staging_dir is not None:
        stage_root = Path(local_staging_dir).expanduser().resolve()
    else:
        slug = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        stage_root = Path(tempfile.gettempdir()) / f"topiary-proteome-{scheme}-{slug}"

    return ProteomeStorageTarget(
        raw_uri=raw.rstrip("/"),
        scheme=scheme,
        is_cloud=True,
        local_root=stage_root,
        bucket_or_volume=bucket,
        prefix=prefix,
        endpoint_url=endpoint_url,
        storage_profile=storage_profile,
    )


def _storage_ref_kwargs(target: ProteomeStorageTarget) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if target.endpoint_url:
        kwargs["endpoint_url"] = target.endpoint_url
    if target.storage_profile:
        kwargs["profile"] = target.storage_profile
    return kwargs


def _is_directory_or_prefix_ref(src: str | Path) -> bool:
    text = str(src).strip()
    if is_cloud_storage_uri(text):
        lower = text.lower().rstrip("/")
        archive_suffixes = (".tar.gz", ".tgz", ".tar", ".tar.bz2", ".tar.xz", ".zip", ".parquet", ".json")
        return text.endswith("/") or not lower.endswith(archive_suffixes)
    return Path(text).expanduser().is_dir()


def _make_storage_ref(
    ref_fn: Any,
    src: str | Path,
    *,
    is_prefix: bool = False,
    extra_kwargs: dict[str, Any] | None = None,
) -> Any:
    text = str(src).strip()
    if not is_cloud_storage_uri(text):
        text = str(Path(text).expanduser().resolve())
    elif is_prefix and not text.endswith("/"):
        text = text + "/"
    kw: dict[str, Any] = dict(extra_kwargs or {})
    if is_prefix and is_cloud_storage_uri(text):
        kw["kind"] = "prefix"
    try:
        return ref_fn(text, **kw)
    except TypeError:
        kw.pop("kind", None)
        return ref_fn(text, **kw)


def build_runplz_storage_spec(
    target: ProteomeStorageTarget,
    *,
    contexts_dir: str | Path | None = None,
    dtu_tarball: str | Path | None = None,
    dtu_tarballs: Sequence[str | Path] | None = None,
    tools_dir: str | Path | None = None,
    retention: str = "retain",
    keep_prefilter_scores: bool = False,
) -> dict[str, Any]:
    """Build ``runplz.storage`` volume and direct-publication output descriptors (#964, #1001, #1003).

    Stages read-only inputs (``contexts_dir``, optional ``tools_dir`` and
    ``dtu_tarballs`` / ``dtu_tarball`` — supporting both local paths and cloud
    URIs such as ``gs://``, ``s3://``, ``r2://``) via
    ``runplz.storage.volume(runplz.storage.ref(...), access="ro", mode="stage")``
    and configures direct worker-to-storage publication via
    ``runplz.storage.output(..., retention="retain" | "ephemeral")`` so
    gigabytes of shards never hairpin through the launching machine.
    """
    norm_retention = "retain" if str(retention).strip().lower() in ("retain", "permanent") else str(retention).strip().lower()
    pf_ret = "retain" if keep_prefilter_scores else "ephemeral"

    # Collect unique tool/archive inputs (preserving order)
    tool_sources: list[str | Path] = []
    if tools_dir is not None and str(tools_dir).strip():
        tool_sources.append(tools_dir)
    if dtu_tarball is not None and str(dtu_tarball).strip():
        tool_sources.append(dtu_tarball)
    if dtu_tarballs:
        for item in dtu_tarballs:
            if item is not None and str(item).strip() and item not in tool_sources:
                tool_sources.append(item)

    try:
        storage_mod = importlib.import_module("runplz.storage")
    except ImportError:
        return {
            "mode": "cloud_uri_fallback" if target.is_cloud else "local",
            "uri": target.raw_uri,
            "scheme": target.scheme,
            "bucket_or_volume": target.bucket_or_volume,
            "prefix": target.prefix,
            "outputs_dir": str(target.local_root),
            "volumes": {},
            "outputs": [],
            "retention": norm_retention,
            "prefilter_retention": pf_ret,
            "keep_prefilter_scores": bool(keep_prefilter_scores),
        }

    volumes: dict[str, Any] = {}
    ref_fn = getattr(storage_mod, "ref", None)
    vol_fn = getattr(storage_mod, "volume", None)
    out_fn = getattr(storage_mod, "output", None)
    ref_kw = _storage_ref_kwargs(target)

    # Read-only staged contexts directory (kind="prefix" for cloud object stores)
    if contexts_dir is not None and callable(ref_fn) and callable(vol_fn):
        use_cloud_ctx = target.is_cloud and target.scheme != "modal"
        ctx_src: str | Path = (
            _remote_rel_uri(target, ".work/contexts")
            if use_cloud_ctx
            else Path(contexts_dir).expanduser().resolve()
        )
        ctx_ref = _make_storage_ref(
            ref_fn,
            ctx_src,
            is_prefix=True,
            extra_kwargs=(ref_kw if use_cloud_ctx else None),
        )
        volumes["/inputs/contexts"] = vol_fn(ctx_ref, access="ro", mode="stage")

    # Read-only staged DTU / academic tools (directory, single tarball, or multiple tarballs; local or cloud URI)
    if tool_sources and callable(ref_fn) and callable(vol_fn):
        if len(tool_sources) == 1:
            src = tool_sources[0]
            is_dir = _is_directory_or_prefix_ref(src)
            src_ref = _make_storage_ref(
                ref_fn,
                src,
                is_prefix=is_dir,
                extra_kwargs=(ref_kw if is_cloud_storage_uri(src) else None),
            )
            mount_path = "/inputs/dtu" if is_dir else f"/inputs/dtu/{Path(str(src).rstrip('/')).name}"
            # Keep backwards-compatible "/inputs/dtu" key for single tarball/dir while
            # also preserving the archive filename when staging a single file.
            volumes["/inputs/dtu"] = vol_fn(src_ref, access="ro", mode="stage")
            if not is_dir and mount_path != "/inputs/dtu":
                # Store original filename hint for the worker unpacker
                pass
        else:
            for idx, src in enumerate(tool_sources):
                is_dir = _is_directory_or_prefix_ref(src)
                src_ref = _make_storage_ref(
                    ref_fn,
                    src,
                    is_prefix=is_dir,
                    extra_kwargs=(ref_kw if is_cloud_storage_uri(src) else None),
                )
                base_name = Path(str(src).rstrip("/")).name or f"tool_{idx}"
                mount_key = f"/inputs/dtu/{idx:02d}_{base_name}"
                volumes[mount_key] = vol_fn(src_ref, access="ro", mode="stage")

    if not target.is_cloud:
        # Leave outputs=[] for local targets so runplz collects $RUNPLZ_OUT back
        # into each shard's isolated ShardResult.outputs_dir via rsync_down.
        return {
            "mode": "local",
            "uri": target.raw_uri,
            "outputs_dir": str(target.local_root),
            "volumes": volumes,
            "outputs": [],
            "retention": norm_retention,
            "prefilter_retention": pf_ret,
            "keep_prefilter_scores": bool(keep_prefilter_scores),
        }

    if target.scheme == "modal":
        volumes["/archive"] = target.bucket_or_volume
        return {
            "mode": "modal_volume",
            "uri": target.raw_uri,
            "volume_name": target.bucket_or_volume,
            "prefix": target.prefix,
            "mount_path": "/archive",
            "volumes": volumes,
            "outputs": [],
            "retention": norm_retention,
            "prefilter_retention": pf_ret,
            "keep_prefilter_scores": bool(keep_prefilter_scores),
        }

    outputs_list: list[Any] = []
    if callable(out_fn):
        pub_uri = _remote_rel_uri(target, ".work/published")
        out_kw: dict[str, Any] = {
            "name": "proteome_archive",
            "isolate_runs": True,
            "conflict_policy": "overwrite",
            "retention": norm_retention,
            **ref_kw,
        }
        try:
            outputs_list.append(out_fn(pub_uri, **out_kw))
        except TypeError:
            out_kw.pop("retention", None)
            try:
                outputs_list.append(out_fn(pub_uri, **out_kw))
            except TypeError:
                outputs_list.append(out_fn(pub_uri))

    prefilter_outputs: list[Any] = []
    if callable(out_fn):
        pf_uri = _remote_rel_uri(target, ".work/prefilter")
        pf_kw: dict[str, Any] = {
            "name": "proteome_prefilter",
            "isolate_runs": True,
            "conflict_policy": "overwrite",
            "retention": pf_ret,
            **ref_kw,
        }
        try:
            prefilter_outputs.append(out_fn(pf_uri, **pf_kw))
        except TypeError:
            pf_kw.pop("retention", None)
            try:
                prefilter_outputs.append(out_fn(pf_uri, **pf_kw))
            except TypeError:
                prefilter_outputs.append(out_fn(pf_uri))

    return {
        "mode": "runplz_object_store",
        "uri": target.raw_uri,
        "volumes": volumes,
        "outputs": outputs_list,
        "prefilter_outputs": prefilter_outputs,
        "prefilter_retention": pf_ret,
        "retention": norm_retention,
        "keep_prefilter_scores": bool(keep_prefilter_scores),
    }


def check_storage_transfer_warnings(
    target: ProteomeStorageTarget,
    *,
    backend: str,
    volumes: dict[str, Any] | None = None,
    outputs: Sequence[Any] | None = None,
    backend_region: str | None = None,
) -> list[str]:
    """Inspect ``runplz.storage.planning.plan_transfers()`` for egress or region-mismatch warnings (#964).

    Never performs network calls or requires cloud credentials; returns an empty
    list when ``runplz`` is not installed or no transfer hazards are detected.
    """
    if not target.is_cloud or backend in ("local", "in_process"):
        return []
    try:
        plan_mod = importlib.import_module("runplz.storage.planning")
    except ImportError:
        return []
    plan_transfers = getattr(plan_mod, "plan_transfers", None)
    if not callable(plan_transfers):
        return []

    spec = build_runplz_storage_spec(target)
    use_vols = volumes if volumes is not None else spec.get("volumes", {})
    use_outs = list(outputs) if outputs is not None else list(spec.get("outputs", []))
    try:
        plan = plan_transfers(
            backend=backend,
            volumes=use_vols,
            outputs=use_outs,
            backend_region=backend_region,
        )
    except Exception as exc:
        logger.debug("runplz.storage.planning.plan_transfers skipped: %s", exc)
        return []

    warnings: list[str] = []
    for warn in getattr(plan, "warnings", ()) or ():
        text = str(warn).strip()
        if text and text not in warnings:
            warnings.append(text)
    for item in getattr(plan, "transfers", ()) or ():
        cost_class = str(getattr(item, "cost_class", "") or "").lower()
        strategy = str(getattr(item, "strategy", "") or "").lower()
        blocked = bool(getattr(item, "blocked", False))
        uri = str(getattr(item, "destination_uri", None) or getattr(item, "source_uri", "") or target.raw_uri)
        if blocked:
            warnings.append(
                f"Storage transfer blocked for {uri} on backend {backend!r}: "
                f"{getattr(item, 'reason', 'check storage profile / credentials')}."
            )
        elif strategy == "relay":
            warnings.append(
                f"Storage target {uri} would relay through the launching machine on {backend!r}; "
                "configure direct cloud storage credentials to avoid local bottleneck."
            )
        elif cost_class in ("cross_region", "internet_egress", "egress", "inter_region"):
            warnings.append(
                f"Potential cloud egress charge ({cost_class}) between {backend!r} compute "
                f"and storage target {uri}; co-locate compute and bucket region or use R2."
            )
    return warnings


def _remote_rel_uri(target: ProteomeStorageTarget, relative_path: str | Path) -> str:
    rel = str(Path(relative_path).as_posix()).lstrip("/")
    if target.prefix:
        return f"{target.scheme}://{target.bucket_or_volume}/{target.prefix}/{rel}"
    return f"{target.scheme}://{target.bucket_or_volume}/{rel}"


def _shared_posix_path(target: ProteomeStorageTarget, rel: Path) -> Path:
    root = Path(f"/{target.bucket_or_volume}")
    if target.prefix:
        root = root / target.prefix
    return root / rel


def sync_file_to_cloud(
    local_file: Path,
    target: ProteomeStorageTarget,
    *,
    relative_path: str | Path | None = None,
) -> str:
    """Upload one atomic archive artifact (Parquet, JSON, or HTML) to cloud or shared storage.

    Returns the destination URI string. For local targets this is a no-op
    returning the resolved local path string.
    """
    if not target.is_cloud:
        return str(local_file)

    rel = (
        Path(relative_path)
        if relative_path is not None
        else local_file.resolve().relative_to(target.local_root.resolve())
    )
    dest_uri = _remote_rel_uri(target, rel)

    if target.scheme == "shared":
        dst = _shared_posix_path(target, rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_file, dst)
        return dest_uri

    # Prefer fsspec for s3://, gs://, r2://, b2:// when installed
    if target.scheme in ("s3", "gs", "r2", "b2"):
        try:
            fsspec = importlib.import_module("fsspec")
            fs_proto = "s3" if target.scheme in ("s3", "r2", "b2") else "gcs"
            fs_kwargs: dict[str, Any] = {}
            if target.endpoint_url:
                fs_kwargs["client_kwargs"] = {"endpoint_url": target.endpoint_url}
            fs = fsspec.filesystem(fs_proto, **fs_kwargs)
            remote_key = (
                f"{target.bucket_or_volume}/{target.prefix}/{rel.as_posix()}"
                if target.prefix
                else f"{target.bucket_or_volume}/{rel.as_posix()}"
            )
            fs.put_file(str(local_file), remote_key)
            return dest_uri
        except ImportError:
            pass

        # Fallback: pyarrow.fs native S3/GCS filesystem
        try:
            pafs = importlib.import_module("pyarrow.fs")
            if target.scheme in ("s3", "r2", "b2"):
                pa_kwargs: dict[str, Any] = {}
                if target.endpoint_url:
                    pa_kwargs["endpoint_override"] = target.endpoint_url
                fs_pa = pafs.S3FileSystem(**pa_kwargs)
            else:
                fs_pa = pafs.GcsFileSystem()
            remote_key = (
                f"{target.bucket_or_volume}/{target.prefix}/{rel.as_posix()}"
                if target.prefix
                else f"{target.bucket_or_volume}/{rel.as_posix()}"
            )
            with local_file.open("rb") as src, fs_pa.open_output_stream(remote_key) as dst:
                dst.write(src.read())
            return dest_uri
        except Exception as pa_exc:
            # Fallback for GCS: gcloud storage cp (uses active gcloud CLI auth without gcsfs/ADC)
            if target.scheme == "gs" and shutil.which("gcloud"):
                res = subprocess.run(
                    ["gcloud", "storage", "cp", str(local_file), dest_uri],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if res.returncode == 0:
                    return dest_uri
                raise RuntimeError(
                    f"Failed to upload {local_file.name} to {dest_uri}: "
                    f"{res.stderr.strip() or pa_exc}."
                ) from pa_exc
            raise RuntimeError(
                f"Failed to upload {local_file.name} to {dest_uri}: {pa_exc}. "
                "Install 'topiary[cloud]' (runplz) or 's3fs'/'gcsfs' with configured credentials."
            ) from pa_exc

    # Modal volume URI sync via modal SDK if installed
    if target.scheme == "modal":
        volume_name = target.bucket_or_volume
        if not isinstance(volume_name, str) or not volume_name.strip():
            raise ValueError(
                f"Modal volume URI {dest_uri!r} requires a non-empty volume name."
            )
        try:
            modal_mod = importlib.import_module("modal")
            vol = modal_mod.Volume.from_name(volume_name, create_if_missing=True)
            remote_path = f"/{target.prefix}/{rel.as_posix()}" if target.prefix else f"/{rel.as_posix()}"
            with vol.batch_upload(force=True) as batch:
                batch.put_file(str(local_file), remote_path)
            return dest_uri
        except Exception as exc:
            raise RuntimeError(
                f"Failed to upload {local_file.name} to Modal volume {dest_uri}: {exc}. "
                "Ensure 'modal' is installed and authenticated."
            ) from exc

    raise ValueError(f"Unsupported cloud storage scheme {target.scheme!r}.")


def pull_file_from_cloud(
    target: ProteomeStorageTarget,
    relative_path: str | Path,
    local_dest: Path,
) -> Path | None:
    """Download one small metadata file (e.g. ``manifest.json``) from *target* to *local_dest*.

    Returns *local_dest* if downloaded (or already present for local targets),
    or ``None`` if absent.
    """
    rel = Path(relative_path)
    if not target.is_cloud:
        candidate = target.local_root / rel
        return candidate if candidate.is_file() else None

    if target.scheme == "shared":
        src = _shared_posix_path(target, rel)
        if not src.is_file():
            return None
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, local_dest)
        return local_dest

    if target.scheme in ("s3", "gs", "r2", "b2"):
        remote_key = (
            f"{target.bucket_or_volume}/{target.prefix}/{rel.as_posix()}"
            if target.prefix
            else f"{target.bucket_or_volume}/{rel.as_posix()}"
        )
        try:
            fsspec = importlib.import_module("fsspec")
            fs_proto = "s3" if target.scheme in ("s3", "r2", "b2") else "gcs"
            fs_kwargs: dict[str, Any] = {}
            if target.endpoint_url:
                fs_kwargs["client_kwargs"] = {"endpoint_url": target.endpoint_url}
            fs = fsspec.filesystem(fs_proto, **fs_kwargs)
            if not fs.exists(remote_key):
                return None
            local_dest.parent.mkdir(parents=True, exist_ok=True)
            fs.get_file(remote_key, str(local_dest))
            return local_dest
        except Exception:
            pass
        try:
            pafs = importlib.import_module("pyarrow.fs")
            if target.scheme in ("s3", "r2", "b2"):
                pa_kwargs: dict[str, Any] = {}
                if target.endpoint_url:
                    pa_kwargs["endpoint_override"] = target.endpoint_url
                fs_pa = pafs.S3FileSystem(**pa_kwargs)
            else:
                fs_pa = pafs.GcsFileSystem()
            info = fs_pa.get_file_info(remote_key)
            if info.type != pafs.FileType.File:
                return None
            local_dest.parent.mkdir(parents=True, exist_ok=True)
            with fs_pa.open_input_stream(remote_key) as src, local_dest.open("wb") as dst:
                dst.write(src.read())
            return local_dest
        except Exception:
            if target.scheme == "gs" and shutil.which("gcloud"):
                src_uri = _remote_rel_uri(target, rel)
                local_dest.parent.mkdir(parents=True, exist_ok=True)
                res = subprocess.run(
                    ["gcloud", "storage", "cp", src_uri, str(local_dest)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if res.returncode == 0 and local_dest.is_file():
                    return local_dest
            return None

    return None


def sync_directory_to_cloud(
    target: ProteomeStorageTarget,
    *,
    include_work: bool = False,
) -> list[str]:
    """Upload all Parquet, JSON, JSONL, and HTML artifacts under ``target.local_root`` to cloud storage."""
    if not target.is_cloud or not target.local_root.is_dir():
        return []
    uploaded: list[str] = []
    allowed_suffixes = {".parquet", ".json", ".jsonl", ".html"}
    for path in sorted(target.local_root.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        rel = path.relative_to(target.local_root)
        if not include_work and any(part == ".work" for part in rel.parts):
            continue
        if path.suffix.lower() not in allowed_suffixes:
            continue
        uploaded.append(sync_file_to_cloud(path, target, relative_path=rel))
    return uploaded
