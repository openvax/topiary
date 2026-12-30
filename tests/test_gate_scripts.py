"""Executable contracts for the lint and test shell gates."""

import os
from pathlib import Path
import shutil
import subprocess

import pytest


SOURCE_ROOT = Path(__file__).resolve().parents[1]


def _fake_python(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("""#!/usr/bin/env bash
if [[ "${1:-}" == "-m" && "${2:-}" == "pytest" && -n "${IMPORT_BUDGET_LOG:-}" ]]; then
    echo "$TOPIARY_IMPORT_WORKERS" > "$IMPORT_BUDGET_LOG"
fi
if [[ "${1:-}" == "-c" && "${2:-}" == *fcntl.flock* ]]; then
    exit "${LOCK_STATUS:-0}"
fi
printf '%s\\n' "$*" >> "$PYTHON_INVOCATION_LOG"
if [[ "${1:-}" == "-c" && "${2:-}" == "import xdist" ]]; then
    exit "${XDIST_IMPORT_STATUS:-0}"
fi
exit 0
""")
    path.chmod(0o755)
    return path


def _path_traps(tmp_path):
    trap_dir = tmp_path / "path-traps"
    trap_dir.mkdir()
    for name in ("python", "python3", "pytest", "ruff", "ty"):
        path = trap_dir / name
        path.write_text("""#!/bin/sh
printf '%s\\n' "$0 $*" >> "$PATH_TRAP_LOG"
exit 97
""")
        path.chmod(0o755)
    return trap_dir


def _run_gate(tmp_path, script_name, *args, env_updates=None):
    script = tmp_path / script_name
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy2(SOURCE_ROOT / script_name, script)
    shutil.copy2(
        SOURCE_ROOT / "scripts" / "resolve_python.sh",
        scripts / "resolve_python.sh",
    )
    env = os.environ.copy()
    env.update({
        "PATH": f"{_path_traps(tmp_path)}{os.pathsep}{env['PATH']}",
        "PATH_TRAP_LOG": str(tmp_path / "path-trap.log"),
        "PYTHON": str(_fake_python(tmp_path / "selected python")),
        "PYTHON_INVOCATION_LOG": str(tmp_path / "python-invocations.log"),
        "TEST_SH_MAX": "1",
        "TEST_SH_MIN": "1",
        "TEST_SH_ALLOW_CONCURRENT": "1",
    })
    if env_updates:
        for name, value in env_updates.items():
            if value is None:
                env.pop(name, None)
            else:
                env[name] = value
    result = subprocess.run(
        ["bash", str(script), *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    invocation_log = tmp_path / "python-invocations.log"
    invocations = (
        invocation_log.read_text().splitlines()
        if invocation_log.exists()
        else []
    )
    return result, invocations, tmp_path / "path-trap.log"


@pytest.mark.parametrize("lock_status", [0, 143])
def test_gate_starts_pytest_only_after_acquiring_lock(tmp_path, lock_status):
    result, calls, _ = _run_gate(tmp_path, "test.sh", env_updates={
        "CI": None,
        "GITHUB_ACTIONS": None,
        "OPENVAX_TEST_LOCK_OWNER": None,
        "OPENVAX_TEST_LOCK_FILE": str(tmp_path / "suite.lock"),
        "TEST_SH_ALLOW_CONCURRENT": "0",
        "LOCK_STATUS": str(lock_status),
    })
    assert result.returncode == lock_status, result.stderr
    assert any(call.startswith("-m pytest ") for call in calls) == (lock_status == 0)


def test_lint_uses_selected_python_for_ruff_and_ty(tmp_path):
    result, invocations, trap_log = _run_gate(tmp_path, "lint.sh")

    assert result.returncode == 0, result.stderr
    selected = tmp_path / "selected python"
    assert invocations == [
        "-m ruff check topiary/ tests/",
        f"-m ty check --python {selected} --error-on-warning",
    ]
    assert not trap_log.exists()


@pytest.mark.parametrize("script_name", ("lint.sh", "test.sh"))
@pytest.mark.parametrize("environment", ("active-venv", "repo-venv"))
def test_gate_resolves_virtualenv_python_when_python_is_unset(
        tmp_path, script_name, environment):
    if environment == "active-venv":
        venv = tmp_path / "active venv"
        env_updates = {"PYTHON": None, "VIRTUAL_ENV": str(venv)}
    else:
        venv = tmp_path / ".venv"
        env_updates = {"PYTHON": None, "VIRTUAL_ENV": None}
    selected = _fake_python(venv / "bin" / "python")

    result, invocations, trap_log = _run_gate(
        tmp_path, script_name, env_updates=env_updates,
    )

    assert result.returncode == 0, result.stderr
    expected = [
        "-m ruff check topiary/ tests/",
        f"-m ty check --python {selected} --error-on-warning",
    ]
    if script_name == "test.sh":
        expected = [
            "-c import xdist",
            "-m pytest --cov=topiary/ --cov-report=term-missing tests",
        ]
        assert f"python={selected}" in result.stderr
    assert invocations == expected
    assert not trap_log.exists()


@pytest.mark.parametrize(
    "xdist_status, expected_pytest",
    (
        ("0", "-m pytest --cov=topiary/ --cov-report=term-missing tests selected-test"),
        ("1", "-m pytest --cov=topiary/ --cov-report=term-missing tests selected-test"),
    ),
)
def test_test_gate_uses_same_python_for_xdist_probe_and_pytest(
        tmp_path, xdist_status, expected_pytest):
    result, invocations, trap_log = _run_gate(
        tmp_path,
        "test.sh",
        "selected-test",
        env_updates={"XDIST_IMPORT_STATUS": xdist_status},
    )

    assert result.returncode == 0, result.stderr
    assert invocations == ["-c import xdist", expected_pytest]
    assert not trap_log.exists()


@pytest.mark.parametrize("args, addopts, expected", [
    ((), "", "--dist=loadfile"),
    (("--dist", "worksteal"), "", "--dist worksteal"),
    ((), "--dist=loadscope", ""),
    (("-n", "0"), "", ""),
])
def test_test_gate_groups_files_without_overriding_scheduling(tmp_path, args, addopts, expected):
    result, calls, _ = _run_gate(tmp_path, "test.sh", *args, env_updates={
        "XDIST_IMPORT_STATUS": "0", "TEST_SH_MIN": "2", "TEST_SH_MAX": "2",
        "PYTEST_ADDOPTS": addopts,
    })
    assert result.returncode == 0, result.stderr
    pytest_call = calls[-1]
    assert pytest_call.count("--dist") == int(bool(expected))
    if expected:
        assert expected in pytest_call


@pytest.mark.parametrize("script_name", ("lint.sh", "test.sh"))
def test_gate_rejects_invalid_explicit_python_without_path_fallback(
        tmp_path, script_name):
    invalid = tmp_path / "missing-python"

    result, invocations, trap_log = _run_gate(
        tmp_path,
        script_name,
        env_updates={"PYTHON": str(invalid)},
    )

    assert result.returncode == 1
    assert f"Python interpreter not found or not executable: {invalid}" in result.stderr
    assert invocations == []
    assert not trap_log.exists()


# Each test.sh run gets its own pytest temp root (#295): the default under
# $TMPDIR/pytest-of-$USER is shared by every pytest on the machine, and a
# concurrent suite in a sibling repo emptied it mid-release.


def _temproot_python(tmp_path, status):
    """A fake interpreter recording the temp root pytest would have used."""
    path = tmp_path / "temproot python"
    path.write_text(f"""#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$PYTHON_INVOCATION_LOG"
if [[ "${{1:-}}" == "-c" ]]; then exit 0; fi
if [[ "${{1:-}}" == "-m" && "${{2:-}}" == "pytest" ]]; then
    printf '%s\\n' "${{PYTEST_DEBUG_TEMPROOT:-unset}}" >> "$TEMPROOT_LOG"
    [[ -d "${{PYTEST_DEBUG_TEMPROOT:-/nonexistent}}" ]] || exit 98
    exit {status}
fi
exit 0
""")
    path.chmod(0o755)
    return path


def _temproot_run(tmp_path, name, status=0, root=None):
    work = tmp_path / name
    work.mkdir()
    log = work / "temproot.log"
    env = {
        "PYTHON": str(_temproot_python(work, status)),
        "TEMPROOT_LOG": str(log),
        "TMPDIR": str(tmp_path),
        "PYTEST_DEBUG_TEMPROOT": root,
    }
    result, _, _ = _run_gate(work, "test.sh", env_updates=env)
    return result, log.read_text().splitlines()


def test_each_test_run_gets_its_own_existing_temp_root(tmp_path):
    first, (first_root,) = _temproot_run(tmp_path, "first")
    second, (second_root,) = _temproot_run(tmp_path, "second")
    assert first.returncode == second.returncode == 0
    # Private to the run, under TMPDIR, and existing while pytest runs --
    # the fake interpreter exits 98 if it is missing.
    assert first_root != second_root
    for root in (first_root, second_root):
        assert Path(root).parent == tmp_path
        assert Path(root).name.startswith("topiary-pytest.")


def test_a_passing_run_removes_its_temp_root_and_a_failing_one_keeps_it(tmp_path):
    passed, (passed_root,) = _temproot_run(tmp_path, "passed", status=0)
    failed, (failed_root,) = _temproot_run(tmp_path, "failed", status=1)
    assert passed.returncode == 0 and not Path(passed_root).exists()
    # The failure's status survives the cleanup logic, and its directory is
    # left for inspection.
    assert failed.returncode == 1 and Path(failed_root).is_dir()
    assert f"kept pytest temp root for inspection: {failed_root}" in failed.stderr


def test_a_temp_root_the_caller_chose_is_used_and_left_alone(tmp_path):
    chosen = tmp_path / "release" / "pytest"
    chosen.mkdir(parents=True)
    result, (root,) = _temproot_run(tmp_path, "chosen", root=str(chosen))
    assert result.returncode == 0
    assert root == str(chosen)
    # Not ours to remove, even after a passing run.
    assert chosen.is_dir()


@pytest.mark.parametrize("args, expected", [
    ([], 1),
    (["-n", "0"], 1),
    (["-n", "1"], 1),
    (["-n", "2"], 3),
])
def test_import_children_share_the_pytest_budget(tmp_path, args, expected):
    log = tmp_path / "import-workers"
    result, _, _ = _run_gate(tmp_path, "test.sh", *args, env_updates={
        "TEST_SH_MIN": "4", "TEST_SH_MAX": "4", "XDIST_IMPORT_STATUS": "0",
        "IMPORT_BUDGET_LOG": str(log),
    })
    assert result.returncode == 0, result.stderr
    assert int(log.read_text()) == expected
