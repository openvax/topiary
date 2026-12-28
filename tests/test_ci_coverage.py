"""Exercise CI downloads, complete coverage aggregation, and upload retries."""

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import runpy
import subprocess
import sys
import textwrap
from threading import Thread
from types import SimpleNamespace
import xml.etree.ElementTree as ET

from coverage import CoverageData
import pytest


@pytest.mark.parametrize("missing", [None, ("EGFR", "annotation"), ("EGFR", "protein"),
                                     ("BRAF", "annotation"), ("BRAF", "protein")])
def test_ensembl_setup_checks_both_runtime_references(monkeypatch, missing):
    lookups = []

    def reference(gene):
        def transcript_by_id(transcript_id):
            lookups.append((gene, transcript_id))
            if missing == (gene, "annotation"):
                raise ValueError(f"Missing {gene} annotation database")
            protein = None if missing == (gene, "protein") else "MAAA"
            return SimpleNamespace(protein_sequence=protein)
        return SimpleNamespace(transcript_by_id=transcript_by_id)

    monkeypatch.setitem(sys.modules, "pyensembl", SimpleNamespace(
        ensembl_grch37=reference("EGFR"), ensembl_grch38=reference("BRAF")))
    script = Path(__file__).resolve().parents[1] / "scripts/check_default_ensembl.py"
    if missing is not None:
        with pytest.raises((RuntimeError, ValueError), match=f"Missing {missing[0]} {missing[1]}"):
            runpy.run_path(str(script), run_name="__main__")
    else:
        runpy.run_path(str(script), run_name="__main__")
    expected = [("EGFR", "ENST00000275493")]
    if missing is None or missing[0] != "EGFR":
        expected.append(("BRAF", "ENST00000496384"))
    assert lookups == expected


@pytest.fixture
def download_server():
    """Serve controlled HTTP failures to the real curl used by the script."""
    responses = []
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            status, body, length = responses[min(len(requests) - 1, len(responses) - 1)]
            self.send_response(status)
            self.send_header("Content-Length", str(length))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/reporter", responses, requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("failure", ["none", "transient", "http", "not-found", "partial", "checksum"])
def test_verified_download_retries_and_fails_closed(tmp_path, download_server, failure):
    url, responses, requests = download_server
    body = b"verified reporter bytes\n"
    success = (200, body, len(body))
    responses.extend({
        "none": [success],
        "transient": [(503, b"unavailable", 11), success],
        "http": [(503, b"unavailable", 11)],
        "not-found": [(404, b"missing", 7)],
        "partial": [(200, body[:4], len(body))],
        "checksum": [(200, b"wrong binary", 12)],
    }[failure])
    destination = tmp_path / "reporter with spaces"
    destination.write_bytes(b"previous verified installation")
    script = Path(__file__).resolve().parents[1] / "scripts/download_verified.sh"
    result = subprocess.run(
        ["bash", str(script), url, hashlib.sha256(body).hexdigest(), str(destination)],
        capture_output=True, text=True, timeout=20,
    )
    if failure in {"none", "transient"}:
        assert result.returncode == 0, result.stderr
        assert destination.read_bytes() == body
        assert len(requests) == (2 if failure == "transient" else 1)
    else:
        assert result.returncode != 0
        assert destination.read_bytes() == b"previous verified installation"
        assert len(requests) == (1 if failure == "checksum" else 4)
        if failure in {"http", "not-found"}:
            assert str(responses[0][0]) in result.stderr
        if failure == "checksum":
            assert "FAILED" in result.stdout
    assert not list(tmp_path.glob("*.download.*"))


@pytest.fixture
def coverage_matrix(tmp_path):
    source = tmp_path / "example.py"
    source.write_text("first = 1\nsecond = 2\nthird = 3\n")
    directory = tmp_path / "coverage-data"
    paths = []
    for line, version in enumerate(["3.11", "3.12", "3.13"], 1):
        path = directory / f"coverage-python-{version}" / ".coverage"
        path.parent.mkdir(parents=True)
        data = CoverageData(basename=str(path))
        data.add_lines({str(source): {line}})
        data.write()
        paths.append(path)
    return directory, source, paths


def _combine(directory, output):
    script = Path(__file__).with_name("combine_coverage.py")
    return subprocess.run(
        [sys.executable, str(script), str(directory), "3", str(output)],
        capture_output=True, text=True, timeout=30,
    )


def test_combine_covers_union_and_reuses_successful_jobs_on_retry(tmp_path, coverage_matrix):
    directory, source, paths = coverage_matrix
    output = tmp_path / "coverage.xml"
    result = _combine(directory, output)
    assert result.returncode == 0, result.stderr
    assert ET.parse(output).getroot().attrib["line-rate"] == "1"
    assert all(path.is_file() for path in paths)

    # Only the retried member changes. Other matrix artifacts are reused,
    # and the old combined result must not leak into the next upload.
    retried = CoverageData(basename=str(paths[-1]))
    retried.erase()
    retried.add_lines({str(source): {2}})
    retried.write()
    result = _combine(directory, output)
    assert result.returncode == 0, result.stderr
    lines = ET.parse(output).findall(".//line")
    assert {int(line.attrib["number"]): int(line.attrib["hits"]) for line in lines} == {
        1: 1, 2: 1, 3: 0,
    }


@pytest.mark.parametrize("failure", ["missing", "extra", "empty", "corrupt", "incompatible"])
def test_combine_refuses_incomplete_or_invalid_matrix(tmp_path, coverage_matrix, failure):
    directory, source, paths = coverage_matrix
    if failure == "missing":
        paths[-1].unlink()
    elif failure == "extra":
        extra = directory / "coverage-python-unexpected" / ".coverage"
        extra.parent.mkdir()
        extra.write_bytes(paths[0].read_bytes())
    elif failure in {"empty", "corrupt"}:
        paths[-1].write_bytes(b"" if failure == "empty" else b"not a coverage database")
    else:
        data = CoverageData(basename=str(paths[-1]))
        data.erase()
        data.add_arcs({str(source): {(-1, 1), (1, -1)}})
        data.write()
    output = tmp_path / "coverage.xml"
    result = _combine(directory, output)
    assert result.returncode != 0
    assert not output.exists()
    assert paths[-1].name in result.stderr or "coverage" in result.stderr.lower()


# CI dependency installs retry a bounded number of times for just-published
# sibling releases (#335), and never change what they ask for.

_REQUIREMENTS = ["-e", ".[isovar]", "isovar>=1.37,<2"]


def _failing_pip(tmp_path, failures):
    """A fake interpreter whose pip fails `failures` times, then succeeds."""
    calls, counter = tmp_path / "pip-calls.log", tmp_path / "pip-count"
    python = tmp_path / "python"
    python.write_text(f"""#!/usr/bin/env bash
printf '%s\\n' "$*" >> "{calls}"
count=$(( $(cat "{counter}" 2>/dev/null || echo 0) + 1 ))
echo "$count" > "{counter}"
(( count > {failures} ))
""")
    python.chmod(0o755)
    return python, calls


@pytest.mark.parametrize("failures,status,attempts", [
    (0, 0, 1),   # nothing to retry
    (1, 0, 2),   # index caught up on the second look
    (2, 0, 3),
    (3, 1, 3),   # bounded: a real failure still fails, after three tries
])
def test_pip_install_retries_a_bounded_number_of_times(tmp_path, failures, status, attempts):
    python, calls = _failing_pip(tmp_path, failures)
    result = subprocess.run(
        ["bash", "scripts/pip_install.sh", *_REQUIREMENTS],
        env=dict(os.environ, PYTHON=str(python), PIP_INSTALL_RETRY_DELAY="0"),
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == status
    invocations = calls.read_text().splitlines()
    assert len(invocations) == attempts
    # The requirements are identical on every attempt; a retry only refetches
    # the index, it never relaxes a floor.
    requested = " ".join(_REQUIREMENTS)
    assert invocations[0] == f"-m pip install {requested}"
    assert all(call == f"-m pip install --no-cache-dir {requested}"
               for call in invocations[1:])
    if status:
        assert "pip install failed after 3 attempts" in result.stderr


@pytest.mark.parametrize("case", ["cpu-ok", "cuda-torch", "nvidia-wheel", "triton-wheel"])
def test_check_cpu_torch_enforces_cpu_only_ci_environment(monkeypatch, case):
    import importlib.metadata

    cuda_version = "13.0" if case == "cuda-torch" else None
    fake_torch = SimpleNamespace(
        __version__="2.15.0+cpu" if cuda_version is None else "2.15.0",
        version=SimpleNamespace(cuda=cuda_version),
    )
    fake_dists = [
        SimpleNamespace(metadata={"Name": "torch"}),
        SimpleNamespace(metadata={"Name": "mhcflurry"}),
    ]
    if case == "nvidia-wheel":
        fake_dists.append(SimpleNamespace(metadata={"Name": "nvidia-cudnn-cu13"}))
    elif case == "triton-wheel":
        fake_dists.append(SimpleNamespace(metadata={"Name": "triton"}))

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(importlib.metadata, "distributions", lambda: fake_dists)
    script = Path(__file__).resolve().parents[1] / "scripts/check_cpu_torch.py"

    if case == "cpu-ok":
        runpy.run_path(str(script), run_name="__main__")
    elif case == "cuda-torch":
        with pytest.raises(RuntimeError, match="Expected a CPU-only torch wheel"):
            runpy.run_path(str(script), run_name="__main__")
    else:
        expected_name = "nvidia-cudnn-cu13" if case == "nvidia-wheel" else "triton"
        with pytest.raises(RuntimeError, match=expected_name):
            runpy.run_path(str(script), run_name="__main__")


def test_ci_workflow_avoids_pip_cache_and_uses_cpu_torch_index():
    import yaml

    workflow_path = Path(__file__).resolve().parents[1] / ".github/workflows/tests.yml"
    workflow = yaml.safe_load(workflow_path.read_text())

    top_env = workflow.get("env", {})
    assert top_env.get("PIP_NO_CACHE_DIR") == "1"
    assert top_env.get("PIP_EXTRA_INDEX_URL") == "https://download.pytorch.org/whl/cpu"

    # PyYAML parses bare YAML 1.1 `on:` as boolean True.
    triggers = workflow.get("on", workflow.get(True, {}))
    assert "pull_request" in triggers
    assert "push" in triggers
    assert "schedule" in triggers
    assert "workflow_dispatch" in triggers

    for job_name, job in workflow["jobs"].items():
        for step in job["steps"]:
            if str(step.get("uses", "")).startswith("actions/setup-python"):
                with_cfg = step.get("with", {})
                assert "cache" not in with_cfg, (
                    f"Job {job_name!r} must not save multi-GB pip caches (#564)"
                )

    pr_jobs = [
        name
        for name, job in workflow["jobs"].items()
        if "github.event_name != 'pull_request'" not in str(job.get("if", ""))
    ]
    assert set(pr_jobs) == {
        "test-and-package",
        "compatibility-floors",
        "isovar-integration",
        "vaxrank-candidate-workflow",
    }
    for name in pr_jobs:
        assert "needs" not in workflow["jobs"][name], (
            f"PR job {name!r} should run in parallel without waiting on another job (#940)"
        )

    for job_name in (
        "test-and-package",
        "compatibility-floors",
        "isovar-integration",
        "vaxrank-candidate-workflow",
        "python-matrix",
        "isovar-floor-integration",
    ):
        runs = "\n".join(
            step.get("run", "") for step in workflow["jobs"][job_name]["steps"]
        )
        assert "--no-deps --index-url https://download.pytorch.org/whl/cpu torch" in runs, job_name
        assert "python -m pip check" in runs, job_name
        assert "python scripts/check_cpu_torch.py" in runs, job_name

    # Preserve Ensembl reference caching, idempotent install, and runtime validation.
    for job_name in ("test-and-package", "compatibility-floors", "python-matrix"):
        steps = workflow["jobs"][job_name]["steps"]
        assert any(
            str(step.get("uses", "")).startswith("actions/cache")
            and "pyensembl-data" in str(step.get("with", {}).get("path", ""))
            for step in steps
        ), job_name
        runs = "\n".join(step.get("run", "") for step in steps)
        assert "pyensembl install --release" in runs, job_name
        assert "python scripts/check_default_ensembl.py" in runs, job_name
