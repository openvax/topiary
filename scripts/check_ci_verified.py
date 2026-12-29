#!/usr/bin/env python3
"""Verify that HEAD matches origin/master and has a green GitHub Actions CI run.

Supports both direct runs on ``master`` and squash-merged PR runs whose commit
has the exact same git tree SHA as ``HEAD^{tree}``, so ``./deploy.sh --ci-verified``
can skip a redundant local full-suite pytest run without relaxing release safety.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys


def _run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        raise RuntimeError(f"{' '.join(cmd)} failed: {detail}")
    return proc.stdout.strip()


def _infer_repo_slug(remote: str = "origin") -> str:
    url = _run(["git", "remote", "get-url", remote])
    match = re.search(r"github\.com[:/]([^/]+/[^/.]+?)(?:\.git)?$", url)
    if not match:
        raise RuntimeError(f"Could not infer GitHub owner/repo from remote URL {url!r}")
    return match.group(1)


def _remote_commit_tree_sha(repo: str, commit_sha: str) -> str | None:
    # Try local git first (fast, zero API calls when object is fetched).
    local = subprocess.run(
        ["git", "rev-parse", "--verify", f"{commit_sha}^{{tree}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if local.returncode == 0 and local.stdout.strip():
        return local.stdout.strip()
    proc = subprocess.run(
        ["gh", "api", f"repos/{repo}/git/commits/{commit_sha}", "--jq", ".tree.sha"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return None


def verify_ci_green(
    *,
    workflow: str = "Tests",
    branch: str = "master",
    remote: str = "origin",
    repo: str | None = None,
    limit: int = 25,
) -> dict[str, str]:
    """Return verified run details or raise ``RuntimeError`` if HEAD is not CI-green."""
    _run(["git", "fetch", remote, branch])
    head_sha = _run(["git", "rev-parse", "HEAD"])
    remote_sha = _run(["git", "rev-parse", f"{remote}/{branch}"])
    if head_sha != remote_sha:
        raise RuntimeError(
            f"HEAD ({head_sha[:12]}) does not match {remote}/{branch} ({remote_sha[:12]}). "
            "Pull clean master before deploying with --ci-verified."
        )
    head_tree = _run(["git", "rev-parse", "HEAD^{tree}"])
    repo_slug = repo or _infer_repo_slug(remote)

    runs_json = _run([
        "gh",
        "run",
        "list",
        "--repo",
        repo_slug,
        "--workflow",
        workflow,
        "--status",
        "completed",
        "--limit",
        str(limit),
        "--json",
        "databaseId,headSha,conclusion,event,url",
    ])
    runs = json.loads(runs_json)
    if not isinstance(runs, list):
        raise RuntimeError(f"Unexpected gh run list output: {runs_json!r}")

    # Pass 1: exact HEAD commit match
    for run in runs:
        if run.get("conclusion") == "success" and run.get("headSha") == head_sha:
            return {
                "run_id": str(run["databaseId"]),
                "url": str(run.get("url", "")),
                "head_sha": head_sha,
                "tree_sha": head_tree,
                "match_kind": "commit",
            }

    # Pass 2: squash-merge tree SHA match against a completed green PR run
    for run in runs:
        if run.get("conclusion") != "success":
            continue
        candidate_sha = str(run.get("headSha") or "")
        if not candidate_sha:
            continue
        candidate_tree = _remote_commit_tree_sha(repo_slug, candidate_sha)
        if candidate_tree == head_tree:
            return {
                "run_id": str(run["databaseId"]),
                "url": str(run.get("url", "")),
                "head_sha": candidate_sha,
                "tree_sha": head_tree,
                "match_kind": "tree",
            }

    raise RuntimeError(
        f"No completed green '{workflow}' workflow found in {repo_slug} for HEAD "
        f"{head_sha[:12]} (tree {head_tree[:12]}). Wait for CI or run ./deploy.sh without --ci-verified."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", default="Tests")
    parser.add_argument("--branch", default="master")
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--repo", default=None)
    parser.add_argument("--limit", type=int, default=25)
    args = parser.parse_args(argv)
    try:
        info = verify_ci_green(
            workflow=args.workflow,
            branch=args.branch,
            remote=args.remote,
            repo=args.repo,
            limit=args.limit,
        )
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(
        f"Verified green CI workflow '{args.workflow}' run {info['run_id']} "
        f"({info['match_kind']} match for tree {info['tree_sha'][:12]}): {info['url']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
