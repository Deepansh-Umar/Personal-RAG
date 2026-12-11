"""Public GitHub data: the user's repos, their share of commits, and local shallow clones."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

API = "https://api.github.com"


class GitHubError(RuntimeError):
    pass


def username_from(value: str) -> str:
    """Accept 'name', '@name' or a profile URL."""
    value = value.strip().rstrip("/")
    m = re.search(r"github\.com/([A-Za-z0-9-]+)", value)
    return (m.group(1) if m else value.lstrip("@")).strip()


def _get(path: str) -> Any:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "portfolio-analyzer"}
    token = os.getenv("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(API + path, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        if e.code == 403 and e.headers.get("X-RateLimit-Remaining") == "0":
            raise GitHubError("GitHub rate limit reached (60 requests/hour without a token). "
                              "Set GITHUB_TOKEN or try again later.") from e
        if e.code == 404:
            return None
        raise GitHubError(f"GitHub API {e.code} for {path}") from e
    except urllib.error.URLError as e:
        raise GitHubError(f"cannot reach GitHub: {e.reason}") from e


def list_repos(user: str) -> List[Dict[str, Any]]:
    repos: List[Dict[str, Any]] = []
    page = 1
    while True:
        batch = _get(f"/users/{user}/repos?per_page=100&type=owner&page={page}")
        if batch is None:
            raise GitHubError(f"GitHub user {user!r} not found")
        repos += batch
        if len(batch) < 100:
            return repos
        page += 1


def commit_share(full_name: str, user: str) -> Tuple[Optional[float], int]:
    """(user's share of commits, number of contributors). (None, 0) if unknown."""
    data = _get(f"/repos/{full_name}/contributors?per_page=100")
    if not data:
        return None, 0
    total = sum(c.get("contributions", 0) for c in data)
    mine = sum(c.get("contributions", 0) for c in data if str(c.get("login", "")).lower() == user.lower())
    return (round(mine / total, 3) if total else None), len(data)


def _git(*args: str, cwd: Optional[Path] = None, timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                          timeout=timeout, encoding="utf-8", errors="replace")


def sync_clone(clone_url: str, dest: Path) -> Tuple[str, str]:
    """Make `dest` a shallow checkout of the remote's default branch.
    Returns (head sha, what happened)."""
    if (dest / ".git").exists():
        before = _git("rev-parse", "HEAD", cwd=dest).stdout.strip()
        f = _git("fetch", "--depth", "1", "origin", "HEAD", cwd=dest)
        if f.returncode == 0:
            _git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=dest)
            after = _git("rev-parse", "HEAD", cwd=dest).stdout.strip()
            return after, ("updated" if after != before else "unchanged")
        # a broken cache is re-cloned below
        shutil.rmtree(dest, ignore_errors=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    c = _git("clone", "--depth", "1", "--quiet", clone_url, str(dest))
    if c.returncode != 0:
        raise GitHubError(f"clone failed: {c.stderr.strip()[:200]}")
    return _git("rev-parse", "HEAD", cwd=dest).stdout.strip(), "cloned"
