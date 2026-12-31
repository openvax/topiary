"""Live progress tracking, shared shard receipt ledger, and HTML dashboard for proteome runs (#963).

Persists three biologist-readable files at the top level of the proteome archive
(and syncs them to cloud object storage at checkpoints so ``--status <archive_uri>``
works from any machine without needing the launching laptop's local state):

- ``progress.jsonl`` — append-only structured event and shard receipt ledger
  (recording ``wave``, ``predictor``, ``allele``, ``shard``, ``n_rows``,
  ``wall_seconds``, ``est_usd``, ``hw``, ``bytes_written``, and ``sha256``).
- ``progress.json`` — live machine-readable snapshot with stage/predictor states,
  observed ``pairs/s`` throughput, rolling ETA, accrued USD spend, compressed
  Parquet bytes, and ``runplz.monitor.group_status(group_id)`` telemetry.
- ``dashboard.html`` — self-contained zero-CDN HTML progress dashboard that
  auto-refreshes while active and becomes a permanent post-run summary report.
  When ``runplz.dashboard.render(report)`` is available with active jobs, also
  writes ``runplz_timeline.html`` with worker occupancy, retries, memory, and
  published byte Gantt timelines.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from html import escape
import importlib
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

from .archive import unique_atomic_temp_path, write_json_atomic
from .corpus import sha256_file
from .scheduling import ProteomeCostAndScheduleEstimate
from .storage import ProteomeStorageTarget, sync_file_to_cloud

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "—"
    sec = int(round(seconds))
    if sec < 60:
        return f"{sec}s"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m {rem:02d}s"
    hrs, rem_m = divmod(mins, 60)
    return f"{hrs}h {rem_m:02d}m"


def _format_bytes(n: int | float | None) -> str:
    if n is None:
        return "—"
    val = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if val < 1024.0 or unit == "TiB":
            return f"{val:,.1f} {unit}" if unit != "B" else f"{int(val):,} B"
        val /= 1024.0
    return f"{val:,.1f} TiB"


def _directory_parquet_bytes(root: Path) -> int:
    if not root.is_dir():
        return 0
    return sum(
        p.stat().st_size
        for p in root.rglob("*.parquet")
        if p.is_file() and not p.name.startswith(".") and ".work" not in p.parts
    )


def _write_text_atomic(text: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = unique_atomic_temp_path(path)
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def load_proteome_progress(archive_dir: str | Path) -> dict[str, Any]:
    """Load the latest ``progress.json`` snapshot from a proteome archive directory."""
    path = Path(archive_dir).expanduser().resolve() / "progress.json"
    if not path.is_file():
        raise FileNotFoundError(f"Proteome progress file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_proteome_ledger(archive_dir: str | Path) -> list[dict[str, Any]]:
    """Read all append-only events and shard receipts from ``progress.jsonl``."""
    path = Path(archive_dir).expanduser().resolve() / "progress.jsonl"
    if not path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        try:
            entries.append(json.loads(cleaned))
        except json.JSONDecodeError:
            continue
    return entries


class ProteomeProgressTracker:
    """Tracks live stage, predictor, and shard progress and renders persistent dashboards (#963)."""

    def __init__(
        self,
        archive_dir: str | Path,
        *,
        run_id: str,
        species: str,
        backend: str,
        storage_target: ProteomeStorageTarget | None = None,
        schedule_estimate: ProteomeCostAndScheduleEstimate | None = None,
        runplz_group_id: str | None = None,
        max_cost_usd: float | None = None,
        live_progress: bool = False,
    ) -> None:
        self.root = Path(archive_dir).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.storage_target = storage_target
        self.run_id = run_id
        self.runplz_group_id = runplz_group_id
        self.max_cost_usd = float(max_cost_usd) if max_cost_usd is not None else None
        self.live_progress = bool(live_progress)
        self._lock = threading.RLock()
        self._start_mono = time.monotonic()
        self._started_at_utc = _utc_now_iso()
        self._schedule = schedule_estimate
        self._shard_receipt_count = 0

        self.state: dict[str, Any] = {
            "schema": "topiary.proteome_progress.v2",
            "run_id": run_id,
            "species": species,
            "backend": backend,
            "storage_uri": storage_target.raw_uri if storage_target else str(self.root),
            "runplz_group_id": runplz_group_id,
            "status": "running",
            "started_at_utc": self._started_at_utc,
            "updated_at_utc": self._started_at_utc,
            "finished_at_utc": None,
            "elapsed_seconds": 0.0,
            "estimated_remaining_seconds": (
                schedule_estimate.critical_path_wall_minutes * 60.0
                if schedule_estimate is not None
                else None
            ),
            "estimated_cost_usd": (
                round(
                    schedule_estimate.estimated_cost_usd + schedule_estimate.estimated_transfer_usd,
                    4,
                )
                if schedule_estimate is not None
                else 0.0
            ),
            "max_cost_usd": self.max_cost_usd,
            "observed_cost_usd": 0.0,
            "parquet_bytes": 0,
            "shard_receipts_logged": 0,
            "runplz_timeline_html": None,
            "stages": {},
            "predictors": {},
            "schedule_summary": schedule_estimate.to_dict() if schedule_estimate else None,
        }

        if schedule_estimate is not None:
            for pe in schedule_estimate.predictor_estimates:
                hw = f"{pe.parallel_workers}x{pe.gpu}" if pe.gpu else f"{pe.parallel_workers}x{pe.cpu}cpu"
                self.state["predictors"][pe.predictor] = {
                    "predictor": pe.predictor,
                    "wave": pe.wave_name,
                    "mhc_class": pe.mhc_class,
                    "is_allele_dependent": pe.is_allele_dependent,
                    "status": "queued",
                    "items_total": pe.n_items,
                    "items_completed": 0,
                    "items_reused": 0,
                    "shards_total": pe.n_shards,
                    "shards_completed": 0,
                    "machine": hw,
                    "hourly_rate_usd_per_worker": pe.hourly_rate_usd_per_worker,
                    "estimated_cost_usd": round(pe.estimated_cost_usd, 4),
                    "observed_cost_usd": 0.0,
                    "estimated_wall_seconds": round(pe.estimated_wall_minutes * 60.0, 1),
                    "elapsed_seconds": 0.0,
                    "items_per_sec": None,
                    "output_bytes": 0,
                    "error": None,
                }

        self._append_event("run_started", {"species": species, "backend": backend})
        self.flush()

    def _append_event(self, event_type: str, payload: Mapping[str, Any]) -> None:
        with self._lock:
            record = {
                "timestamp_utc": _utc_now_iso(),
                "run_id": self.run_id,
                "event": event_type,
                **dict(payload),
            }
            journal_path = self.root / "progress.jsonl"
            with journal_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, sort_keys=True) + "\n")

    def record_shard_receipt(
        self,
        *,
        wave: str,
        predictor: str,
        allele: str | None = None,
        shard: int = 0,
        n_rows: int = 0,
        wall_seconds: float = 0.0,
        est_usd: float | None = None,
        hw: str = "local",
        bytes_written: int | None = None,
        output_path: str | Path | None = None,
        sha256: str | None = None,
    ) -> dict[str, Any]:
        """Append one completed shard receipt to ``progress.jsonl`` and update live metrics (#963)."""
        p = Path(output_path) if output_path is not None else None
        resolved_bytes = bytes_written
        resolved_sha = sha256
        if p is not None and p.is_file():
            if resolved_bytes is None:
                resolved_bytes = int(p.stat().st_size)
            if resolved_sha is None:
                resolved_sha = sha256_file(p)
        resolved_bytes = int(resolved_bytes or 0)

        with self._lock:
            entry = self.state["predictors"].get(predictor)
            if est_usd is None:
                rate = float((entry or {}).get("hourly_rate_usd_per_worker") or 0.0)
                est_usd = (max(0.0, float(wall_seconds)) / 3600.0) * rate

            receipt = {
                "wave": str(wave),
                "predictor": str(predictor),
                "allele": str(allele) if allele is not None else None,
                "shard": int(shard),
                "n_rows": int(n_rows),
                "wall_seconds": round(float(wall_seconds), 4),
                "est_usd": round(float(est_usd), 6),
                "hw": str(hw),
                "bytes_written": resolved_bytes,
                "sha256": resolved_sha,
            }
            self._shard_receipt_count += 1
            self.state["shard_receipts_logged"] = self._shard_receipt_count
            self._append_event("shard_receipt", receipt)

            if entry is not None:
                entry["shards_completed"] = int(entry.get("shards_completed") or 0) + 1
                entry["observed_cost_usd"] = round(
                    float(entry.get("observed_cost_usd") or 0.0) + float(est_usd), 6
                )
                entry["output_bytes"] = int(entry.get("output_bytes") or 0) + resolved_bytes
            return receipt

    def check_budget_cap(self) -> None:
        """Raise ``ValueError`` if accrued ``observed_cost_usd`` has reached ``max_cost_usd``."""
        with self._lock:
            if self.max_cost_usd is None:
                return
            self._recompute_summary()
            observed = float(self.state.get("observed_cost_usd") or 0.0)
            if observed > self.max_cost_usd:
                msg = (
                    f"Accrued proteome run spend (${observed:,.2f} USD) exceeded "
                    f"--max-cost-usd=${self.max_cost_usd:,.2f}; halting before launching additional waves."
                )
                self.finish(status="budget_halted", error=msg)
                raise ValueError(msg)

    def update_stage(
        self,
        stage_name: str,
        status: str,
        *,
        detail: str = "",
        metrics: Mapping[str, Any] | None = None,
    ) -> None:
        """Record a lifecycle transition for a pipeline stage."""
        with self._lock:
            now = _utc_now_iso()
            entry = self.state["stages"].setdefault(
                stage_name,
                {"stage": stage_name, "started_at_utc": now, "status": status, "detail": "", "metrics": {}},
            )
            entry["status"] = status
            entry["updated_at_utc"] = now
            if detail:
                entry["detail"] = detail
            if metrics:
                entry["metrics"] = {**entry.get("metrics", {}), **dict(metrics)}
            if status in ("succeeded", "failed", "skipped"):
                entry["finished_at_utc"] = now
            self._append_event("stage_update", {"stage": stage_name, "status": status, "detail": detail})
            self.flush()

    def start_predictor(
        self,
        predictor: str,
        *,
        wave: str = "",
        mhc_class: str = "I",
        is_allele_dependent: bool = True,
        items_total: int | None = None,
        shards_total: int | None = None,
    ) -> None:
        """Mark one predictor wave as actively running."""
        with self._lock:
            entry = self.state["predictors"].setdefault(
                predictor,
                {
                    "predictor": predictor,
                    "wave": wave,
                    "mhc_class": mhc_class,
                    "is_allele_dependent": is_allele_dependent,
                    "status": "running",
                    "items_total": int(items_total or 0),
                    "items_completed": 0,
                    "items_reused": 0,
                    "shards_total": int(shards_total or 1),
                    "shards_completed": 0,
                    "machine": "local",
                    "hourly_rate_usd_per_worker": 0.0,
                    "estimated_cost_usd": 0.0,
                    "observed_cost_usd": 0.0,
                    "estimated_wall_seconds": 0.0,
                    "elapsed_seconds": 0.0,
                    "items_per_sec": None,
                    "output_bytes": 0,
                    "error": None,
                },
            )
            entry["status"] = "running"
            entry["_started_mono"] = time.monotonic()
            if items_total is not None:
                entry["items_total"] = int(items_total)
            if shards_total is not None:
                entry["shards_total"] = int(shards_total)
            self._append_event(
                "predictor_started", {"predictor": predictor, "items_total": entry["items_total"]}
            )
            self.flush()

    def complete_predictor(
        self,
        predictor: str,
        *,
        n_scored: int,
        n_reused: int = 0,
        output_path: str | Path | None = None,
        shards_completed: int | None = None,
        error: str | None = None,
        wave: str | None = None,
    ) -> None:
        """Mark one predictor wave finished (or reused/failed) and update throughput & cost."""
        with self._lock:
            entry = self.state["predictors"].setdefault(
                predictor,
                {
                    "predictor": predictor,
                    "wave": wave or "",
                    "mhc_class": "I",
                    "is_allele_dependent": True,
                    "status": "running",
                    "items_total": n_scored + n_reused,
                    "items_completed": 0,
                    "items_reused": 0,
                    "shards_total": 1,
                    "shards_completed": 0,
                    "machine": "local",
                    "hourly_rate_usd_per_worker": 0.0,
                    "estimated_cost_usd": 0.0,
                    "observed_cost_usd": 0.0,
                    "estimated_wall_seconds": 0.0,
                    "elapsed_seconds": 0.0,
                    "items_per_sec": None,
                    "output_bytes": 0,
                    "error": None,
                },
            )
            started = entry.pop("_started_mono", None)
            elapsed = max(0.001, time.monotonic() - started) if started is not None else 0.0
            entry["elapsed_seconds"] = round(elapsed, 3)
            entry["items_completed"] = int(n_scored)
            entry["items_reused"] = int(n_reused)
            if entry["items_total"] < n_scored + n_reused:
                entry["items_total"] = int(n_scored + n_reused)
            entry["shards_completed"] = int(
                shards_completed if shards_completed is not None else max(1, int(entry["shards_total"] or 1))
            )
            if n_scored > 0 and elapsed > 0:
                entry["items_per_sec"] = round(float(n_scored) / elapsed, 1)

            rate = float(entry.get("hourly_rate_usd_per_worker") or 0.0)
            computed_usd = (elapsed / 3600.0) * rate
            entry["observed_cost_usd"] = round(
                max(float(entry.get("observed_cost_usd") or 0.0), computed_usd), 4
            )

            out_bytes = 0
            if output_path is not None:
                p = Path(output_path)
                if p.is_file():
                    out_bytes = int(p.stat().st_size)
                elif p.is_dir():
                    out_bytes = sum(f.stat().st_size for f in p.rglob("*.parquet") if f.is_file())
                entry["output_bytes"] = out_bytes

            if error is not None:
                entry["status"] = "failed"
                entry["error"] = error
            elif n_scored == 0 and n_reused > 0:
                entry["status"] = "reused"
            else:
                entry["status"] = "succeeded"

            # Log a summary shard receipt for local completions if no individual shards were logged
            if error is None and n_scored > 0:
                self.record_shard_receipt(
                    wave=wave or str(entry.get("wave") or "local"),
                    predictor=predictor,
                    allele=None,
                    shard=0,
                    n_rows=int(n_scored),
                    wall_seconds=elapsed,
                    est_usd=computed_usd,
                    hw=str(entry.get("machine") or "local"),
                    bytes_written=out_bytes,
                    output_path=output_path if (output_path and Path(output_path).is_file()) else None,
                )

            self._append_event(
                "predictor_completed",
                {
                    "predictor": predictor,
                    "status": entry["status"],
                    "n_scored": n_scored,
                    "n_reused": n_reused,
                    "elapsed_seconds": entry["elapsed_seconds"],
                    "error": error,
                },
            )
            self.flush()

    def finish(self, *, status: str = "succeeded", error: str | None = None) -> None:
        """Finalize the run and write the permanent post-run HTML dashboard."""
        with self._lock:
            self.state["status"] = status
            self.state["finished_at_utc"] = _utc_now_iso()
            self.state["estimated_remaining_seconds"] = 0.0
            if error is not None:
                self.state["error"] = error
            self._append_event("run_finished", {"status": status, "error": error})
            self.flush()

    def _recompute_summary(self) -> None:
        with self._lock:
            self.state["updated_at_utc"] = _utc_now_iso()
            self.state["elapsed_seconds"] = round(time.monotonic() - self._start_mono, 2)
            self.state["parquet_bytes"] = _directory_parquet_bytes(self.root)
            preds = list(self.state["predictors"].values())
            self.state["observed_cost_usd"] = round(
                sum(float(p.get("observed_cost_usd") or 0.0) for p in preds), 4
            )
            if self.state["status"] == "running":
                rem = sum(
                    float(p.get("estimated_wall_seconds") or 0.0)
                    for p in preds
                    if p.get("status") in ("queued", "running")
                )
                self.state["estimated_remaining_seconds"] = round(rem, 1)

            if self.runplz_group_id:
                try:
                    mon = importlib.import_module("runplz.monitor")
                    report = mon.group_status(self.runplz_group_id)
                    self.state["runplz_status"] = report
                    if isinstance(report, Mapping) and report.get("jobs"):
                        dash_mod = importlib.import_module("runplz.dashboard")
                        render_fn = getattr(dash_mod, "render", None)
                        if callable(render_fn):
                            refresh = 10 if self.state.get("status") == "running" else None
                            timeline_html = render_fn(report, refresh=refresh)
                            timeline_path = _write_text_atomic(
                                timeline_html, self.root / "runplz_timeline.html"
                            )
                            self.state["runplz_timeline_html"] = timeline_path.name
                except (ImportError, AttributeError, OSError, ValueError, TypeError, RuntimeError) as exc:
                    logger.debug("Skipping runplz monitor/dashboard refresh: %s", exc)

    def format_terminal_status(self) -> str:
        """Render a concise single-line progress summary for live terminal/log reporting."""
        with self._lock:
            preds = list(self.state["predictors"].values())
            done = sum(1 for p in preds if p.get("status") in ("succeeded", "reused", "skipped"))
            total = len(preds)
            elapsed = _format_duration(self.state.get("elapsed_seconds"))
            eta = _format_duration(self.state.get("estimated_remaining_seconds"))
            obs_usd = float(self.state.get("observed_cost_usd") or 0.0)
            est_usd = float(self.state.get("estimated_cost_usd") or 0.0)
            pq_str = _format_bytes(self.state.get("parquet_bytes"))
            active = [p["predictor"] for p in preds if p.get("status") == "running"]
            active_note = f" | running: {', '.join(active)}" if active else ""
            return (
                f"[topiary proteome] {self.state['status']} {done}/{total} predictors | "
                f"elapsed {elapsed} | ETA {eta} | spend ${obs_usd:.2f}/${est_usd:.2f} | "
                f"Parquet {pq_str}{active_note}"
            )

    def _emit_live_progress(self) -> None:
        if not self.live_progress:
            return
        line = self.format_terminal_status()
        if sys.stderr.isatty():
            try:
                rich_console = importlib.import_module("rich.console")
                console = rich_console.Console(stderr=True)
                console.print(line, highlight=False)
                return
            except (ImportError, AttributeError, OSError, ValueError, RuntimeError) as exc:
                logger.debug("Falling back from rich console progress print: %s", exc)
        logger.info("%s", line)

    def flush(self) -> None:
        """Persist ``progress.json`` and ``dashboard.html`` atomically (and sync to cloud)."""
        with self._lock:
            self._recompute_summary()
            clean_state = {
                **self.state,
                "predictors": {
                    k: {pk: pv for pk, pv in v.items() if not pk.startswith("_")}
                    for k, v in self.state["predictors"].items()
                },
            }
            prog_path = write_json_atomic(clean_state, self.root / "progress.json")
            html = render_proteome_dashboard(
                clean_state,
                refresh_seconds=15 if clean_state.get("status") == "running" else None,
            )
            dash_path = _write_text_atomic(html, self.root / "dashboard.html")
            self._emit_live_progress()

            if self.storage_target is not None and self.storage_target.is_cloud:
                try:
                    sync_file_to_cloud(prog_path, self.storage_target)
                    sync_file_to_cloud(dash_path, self.storage_target)
                    journal_path = self.root / "progress.jsonl"
                    if journal_path.is_file():
                        sync_file_to_cloud(journal_path, self.storage_target)
                    timeline_path = self.root / "runplz_timeline.html"
                    if timeline_path.is_file():
                        sync_file_to_cloud(timeline_path, self.storage_target)
                except (OSError, ValueError, RuntimeError, ImportError) as exc:
                    logger.debug("Cloud dashboard sync skipped: %s", exc)
                    self.state["cloud_dashboard_sync_warning"] = str(exc)


def render_proteome_dashboard(
    progress: Mapping[str, Any],
    *,
    refresh_seconds: int | None = None,
) -> str:
    """Render a self-contained zero-CDN HTML progress dashboard from a ``progress.json`` dict."""
    run_id = escape(str(progress.get("run_id") or "topiary-proteome"))
    status = escape(str(progress.get("status") or "unknown"))
    species = escape(str(progress.get("species") or ""))
    backend = escape(str(progress.get("backend") or "local"))
    storage_uri = escape(str(progress.get("storage_uri") or ""))
    elapsed = _format_duration(progress.get("elapsed_seconds"))
    eta = _format_duration(progress.get("estimated_remaining_seconds"))
    est_cost = float(progress.get("estimated_cost_usd") or 0.0)
    obs_cost = float(progress.get("observed_cost_usd") or 0.0)
    pq_bytes = _format_bytes(progress.get("parquet_bytes"))

    preds = list((progress.get("predictors") or {}).values())
    done_preds = sum(1 for p in preds if p.get("status") in ("succeeded", "reused", "skipped"))
    total_preds = len(preds)
    pct_done = (
        int(round(100.0 * done_preds / total_preds))
        if total_preds
        else (100 if status == "succeeded" else 0)
    )

    stage_rows = []
    for st in (progress.get("stages") or {}).values():
        st_status = escape(str(st.get("status", "unknown")))
        stage_rows.append(
            f"<tr><td><b>{escape(str(st.get('stage', '')))}</b></td>"
            f"<td><span class='badge {st_status}'>{st_status}</span></td>"
            f"<td>{escape(str(st.get('detail', '')))}</td>"
            f"<td>{escape(str(st.get('updated_at_utc', ''))[:19])}</td></tr>"
        )

    pred_rows = []
    for p in preds:
        p_status = escape(str(p.get("status", "queued")))
        total_i = int(p.get("items_total") or 0)
        done_i = int(p.get("items_completed") or 0) + int(p.get("items_reused") or 0)
        p_pct = (
            min(100, int(round(100.0 * done_i / total_i)))
            if total_i > 0
            else (100 if p_status in ("succeeded", "reused") else 0)
        )
        cls_label = (
            "proc (1x)"
            if not p.get("is_allele_dependent", True)
            else f"MHC-{p.get('mhc_class', 'I')}"
        )
        tps = p.get("items_per_sec")
        tps_str = f"{float(tps):,.0f}/s" if tps is not None else "—"
        pred_rows.append(
            f"<tr>"
            f"<td><b>{escape(str(p.get('predictor', '')))}</b><br><small>{escape(str(p.get('wave', '')))}</small></td>"
            f"<td>{escape(cls_label)}</td>"
            f"<td><span class='badge {p_status}'>{p_status}</span></td>"
            f"<td>{escape(str(p.get('machine', '')))}</td>"
            f"<td><div class='bar'><i style='width:{p_pct}%'></i></div><small>{done_i:,} / {total_i:,} ({p_pct}%)</small></td>"
            f"<td>{tps_str}</td>"
            f"<td>{_format_duration(p.get('elapsed_seconds'))}</td>"
            f"<td>${float(p.get('observed_cost_usd') or 0.0):.2f} / ${float(p.get('estimated_cost_usd') or 0.0):.2f}</td>"
            f"<td>{_format_bytes(p.get('output_bytes'))}</td>"
            f"</tr>"
        )

    runplz_section = ""
    mon = progress.get("runplz_status")
    if isinstance(mon, Mapping) and mon.get("counts"):
        counts_html = " · ".join(
            f"{int(cnt)} {escape(str(st))}" for st, cnt in sorted(mon["counts"].items())
        )
        link = ""
        if progress.get("runplz_timeline_html"):
            fname = escape(str(progress["runplz_timeline_html"]))
            link = f" &nbsp; (<a href='{fname}'>Open runplz worker Gantt timeline</a>)"
        runplz_section = (
            f"<h2>Cloud Worker Telemetry (runplz)</h2>"
            f"<p class='card'>Group <code>{escape(str(progress.get('runplz_group_id') or ''))}</code>: "
            f"{counts_html} · {int(mon.get('in_progress') or 0)} active · "
            f"{int(mon.get('known_allocated_gpus') or 0)} GPUs allocated{link}</p>"
        )

    refresh_tag = (
        f'<meta http-equiv="refresh" content="{max(2, int(refresh_seconds))}">'
        if refresh_seconds
        else ""
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">{refresh_tag}
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Topiary Proteome Scan · {run_id}</title>
<style>
*{{box-sizing:border-box}}
body{{margin:0;background:#f8fafc;color:#0f172a;font:14px/1.5 system-ui,-apple-system,sans-serif;font-variant-numeric:tabular-nums}}
main{{max-width:1280px;margin:0 auto;padding:24px}}
header{{display:flex;justify-content:space-between;align-items:baseline;border-bottom:2px solid #0f172a;padding-bottom:12px;margin-bottom:20px}}
h1{{font-size:22px;margin:0}}
h2{{font-size:16px;margin:24px 0 10px;color:#334155}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin-bottom:20px}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:12px 14px}}
.card small{{display:block;color:#64748b;font-size:12px}}
.card b{{font-size:20px;color:#0f172a}}
table{{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e2e8f0;border-radius:8px;overflow:hidden}}
th,td{{padding:9px 11px;text-align:left;border-bottom:1px solid #e2e8f0;vertical-align:middle}}
th{{background:#f1f5f9;font-size:12px;text-transform:uppercase;letter-spacing:.03em;color:#475569}}
.badge{{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;font-weight:600}}
.succeeded,.reused,.pilot_completed{{background:#dcfce7;color:#166534}}
.running{{background:#dbeafe;color:#1d4ed8}}
.queued,.skipped{{background:#f1f5f9;color:#475569}}
.failed,.budget_halted{{background:#fee2e2;color:#991b1b}}
.bar{{height:8px;background:#e2e8f0;border-radius:4px;overflow:hidden;margin-bottom:3px;min-width:120px}}
.bar i{{display:block;height:100%;background:#0284c7}}
footer{{margin-top:24px;color:#64748b;font-size:12px}}
</style></head>
<body><main>
<header>
  <div><h1>Topiary Proteome Dashboard · {run_id}</h1>
  <small>Species: {species} · Backend: {backend} · Storage: {storage_uri}</small></div>
  <div><span class="badge {status}">{status}</span></div>
</header>
<div class="cards">
  <div class="card"><small>Overall Progress</small><b>{done_preds} / {total_preds} ({pct_done}%)</b></div>
  <div class="card"><small>Elapsed / ETA</small><b>{elapsed} / {eta}</b></div>
  <div class="card"><small>Observed / Est. Cost</small><b>${obs_cost:,.2f} / ${est_cost:,.2f}</b></div>
  <div class="card"><small>Compressed Parquet</small><b>{pq_bytes}</b></div>
</div>
{runplz_section}
<h2>Pipeline Stages</h2>
<table><thead><tr><th>Stage</th><th>Status</th><th>Detail</th><th>Updated (UTC)</th></tr></thead>
<tbody>{"".join(stage_rows) or "<tr><td colspan='4'>No stage events recorded yet.</td></tr>"}</tbody></table>
<h2>Predictor Waves &amp; Shards</h2>
<table><thead><tr><th>Predictor</th><th>Scope</th><th>Status</th><th>Machines</th><th>Progress</th><th>Throughput</th><th>Elapsed</th><th>Obs / Est Cost</th><th>Parquet</th></tr></thead>
<tbody>{"".join(pred_rows) or "<tr><td colspan='9'>No predictors scheduled.</td></tr>"}</tbody></table>
<footer>Updated {escape(str(progress.get("updated_at_utc", "")))} · Persistent report generated by <code>topiary.proteome</code> (ZSTD Parquet archive).</footer>
</main></body></html>
"""
