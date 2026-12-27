"""Preflight path-collision checks protecting inputs and planned outputs (#937)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PlannedOutput:
    """Description of one output destination that a CLI or Python API will write.

    Parameters
    ----------
    label : str
        Human-readable flag or argument name (for example ``"--output-fragments"``
        or ``"output_effects_json"``).
    path : str or os.PathLike or None
        Destination path, or ``None`` when not requested.
    is_dir : bool, default False
        Whether this output is a directory tree (such as ``--output-isovar-dir``)
        whose descendants must not overlap any input or other output.
    allow_stdout : bool, default False
        Whether ``"-"`` is accepted to mean stdout.
    """

    label: str
    path: str | os.PathLike[str] | None
    is_dir: bool = False
    allow_stdout: bool = False


def extract_filesystem_paths(value: Any) -> list[Path]:
    """Extract filesystem :class:`pathlib.Path` objects from a path, list, or handle.

    Handles ``str``, ``bytes``, ``os.PathLike``, lists/tuples, ``pysam.AlignmentFile``
    (via ``.filename``), and objects carrying ``.metadata["source_paths"]`` or
    ``.source_path``. Non-path objects (such as ``None``, ``bool``, or in-memory
    tables) return an empty list.
    """
    if value is None or isinstance(value, bool):
        return []
    if isinstance(value, (list, tuple, set)):
        out: list[Path] = []
        for item in value:
            out.extend(extract_filesystem_paths(item))
        return out
    if isinstance(value, (str, bytes, os.PathLike)):
        text = os.fsdecode(value)
        if not text or text == "-":
            return []
        return [Path(text).expanduser()]
    filename = getattr(value, "filename", None)
    if isinstance(filename, (str, bytes, os.PathLike)):
        text = os.fsdecode(filename)
        if text and text != "-":
            return [Path(text).expanduser()]
    metadata = getattr(value, "metadata", None)
    if isinstance(metadata, dict) and metadata.get("source_paths"):
        return extract_filesystem_paths(metadata["source_paths"])
    source_path = getattr(value, "source_path", None)
    if isinstance(source_path, (str, bytes, os.PathLike)):
        return extract_filesystem_paths(source_path)
    return []


def alignment_sidecar_paths(path: Path) -> list[Path]:
    """Return existing BAM/CRAM index sidecars associated with *path*."""
    suffix = path.suffix.lower()
    candidates: list[Path] = []
    if suffix == ".bam":
        candidates.extend([Path(f"{path}.bai"), path.with_suffix(".bai")])
    elif suffix == ".cram":
        candidates.extend([Path(f"{path}.crai"), path.with_suffix(".crai")])
    return [cand for cand in candidates if cand.exists()]


def _paths_collide(
    out_path: Path,
    out_is_dir: bool,
    other_path: Path,
    other_is_dir: bool,
) -> bool:
    if out_path == other_path:
        return True
    if out_path.exists() and other_path.exists():
        try:
            if out_path.samefile(other_path):
                return True
        except OSError:
            pass
    if out_is_dir and out_path in other_path.parents:
        return True
    if (other_is_dir or other_path.is_dir()) and other_path in out_path.parents:
        return True
    return False


def validate_output_paths(
    outputs: Sequence[PlannedOutput],
    inputs: Iterable[tuple[str, Path, bool]] = (),
    *,
    error_type: type[Exception] = ValueError,
) -> dict[str, Path]:
    """Validate that planned outputs do not collide with any input or one another.

    Resolves symlinks and checks ``Path.samefile()`` for hardlinks so no write
    can overwrite an input alignment (BAM/CRAM), VCF, FASTA, cache directory,
    or another planned output before any destination file is opened.

    Parameters
    ----------
    outputs : sequence of PlannedOutput
        Planned output destinations to validate.
    inputs : iterable of (label, Path, is_dir), optional
        Input file or directory paths that outputs must never overwrite or enclose.
    error_type : type of Exception, default ValueError
        Exception class raised on collision or invalid stdout path.

    Returns
    -------
    dict of str to pathlib.Path
        Mapping from each non-null, non-stdout output ``label`` to its resolved
        :class:`pathlib.Path`.

    Raises
    ------
    ValueError or error_type
        If any planned output is blank, passes ``"-"`` when disallowed, collides
        with an input (including symlinks, hardlinks, or enclosing directories),
        or collides with another planned output.
    """
    resolved_inputs: list[tuple[str, Path, bool]] = []
    for label, raw_path, is_dir in inputs:
        res = raw_path.expanduser().resolve()
        resolved_inputs.append((label, res, bool(is_dir) or res.is_dir()))
        for sidecar in alignment_sidecar_paths(raw_path.expanduser()):
            resolved_inputs.append((f"{label} index", sidecar.resolve(), False))

    resolved_outputs: list[tuple[PlannedOutput, Path]] = []
    result: dict[str, Path] = {}
    for spec in outputs:
        if spec.path is None:
            continue
        text = os.fsdecode(spec.path)
        if not text:
            raise error_type(f"{spec.label} requires a non-empty file path")
        if text == "-":
            if spec.allow_stdout:
                continue
            kind = "JSON " if spec.label == "--cache-miss-report" else ""
            raise error_type(f"{spec.label} requires a {kind}file path, not stdout")
        resolved = Path(text).expanduser().resolve()
        resolved_outputs.append((spec, resolved))
        result[spec.label] = resolved

    for idx, (spec, out_path) in enumerate(resolved_outputs):
        for in_label, in_path, in_is_dir in resolved_inputs:
            if _paths_collide(out_path, spec.is_dir, in_path, in_is_dir):
                raise error_type(
                    f"{spec.label} ({out_path}) must differ from input {in_label} ({in_path}); "
                    "refusing to overwrite an input path."
                )
        for other_spec, other_path in resolved_outputs[idx + 1:]:
            if _paths_collide(out_path, spec.is_dir, other_path, other_spec.is_dir):
                raise error_type(
                    f"{spec.label} ({out_path}) must differ from {other_spec.label} ({other_path}); "
                    "planned outputs must not collide."
                )

    return result
