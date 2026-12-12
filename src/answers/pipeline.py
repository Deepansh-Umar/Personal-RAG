"""
"Load my data": everything a user's answers and resumes depend on, in one step.

  1. GitHub analysis   runs analyze_github.py (only changed repos are re-analysed)
  2. Search index      chunks evidence + repos and embeds what changed

For now a user's "account" is data/career_evidence.yaml (profile, GitHub link,
experience...) plus an LLM key in .env.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Set

import yaml

from .chunks import align_sources, evidence_chunks, portfolio_chunks
from .index import EMBED_MODEL, ChromaStore, Embedder, LocalEmbedder, build_index

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "data" / "career_evidence.yaml"
PORTFOLIO_DB = ROOT / "data" / "portfolio.db"
CLONES = ROOT / "cloned_repos"
VECTORS = ROOT / "data" / "vectors"
FACTS = ROOT / "data" / "application_facts.yaml"
INDEX_META = VECTORS / "index_meta.json"

Log = Callable[[str], None]

# one load at a time per server: two analyzer runs would race on the same clones and DB
LOAD_LOCK = threading.Lock()


def load_evidence(path: Path = EVIDENCE) -> Dict[str, Any]:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}


def github_user(ev: Optional[Dict[str, Any]] = None) -> str:
    from src.portfolio.github import username_from
    ev = load_evidence() if ev is None else ev
    link = (ev.get("profile") or {}).get("github") or ""
    return username_from(link) if link else ""


def open_store(user: Optional[str] = None) -> ChromaStore:
    return ChromaStore(VECTORS, user=user if user is not None else github_user(), embedding_model=EMBED_MODEL)


def refresh_github(log: Log) -> int:
    """Run the GitHub analyzer, streaming its output. Returns its exit code
    (0 ok, 2 some repos failed and will be retried next time)."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen([sys.executable, str(ROOT / "analyze_github.py")], cwd=ROOT, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    assert proc.stdout is not None
    for line in proc.stdout:
        if line.strip():
            log(line.rstrip())
    return proc.wait()


def rebuild_index(log: Log, embedder: Optional[Embedder] = None,
                  store: Optional[ChromaStore] = None) -> Dict[str, Any]:
    ev = load_evidence()
    user = github_user(ev)
    chunks = evidence_chunks(ev)
    log(f"{len(chunks)} chunks from your resume evidence")
    repo_chunks = portfolio_chunks(PORTFOLIO_DB, CLONES, user=user)
    log(f"{len(repo_chunks)} chunks from {len({c.source for c in repo_chunks})} repositories")
    align_sources(chunks, {c.source for c in repo_chunks})
    chunks += repo_chunks
    embedder = embedder or LocalEmbedder()
    store = store or open_store(user)
    log(f"Embedding with {embedder.name} on this machine...")
    stats = build_index(chunks, store, embedder, progress=log)
    meta = {"updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "chunks": stats["total"], "sources": len({c.source for c in chunks}),
            "model": embedder.name, **{k: stats[k] for k in ("embedded", "removed", "unchanged")}}
    INDEX_META.parent.mkdir(parents=True, exist_ok=True)
    INDEX_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"Index ready: {stats['total']} chunks ({stats['embedded']} embedded, "
        f"{stats['unchanged']} unchanged, {stats['removed']} removed)")
    return meta


def confirmed_tech(db_path: Path = PORTFOLIO_DB) -> Optional[Set[str]]:
    """Every technology the scan confirmed in the user's own code, or None without a scan."""
    if not db_path.exists():
        return None
    import sqlite3
    con = sqlite3.connect(db_path)
    try:
        return {t for (t,) in con.execute(
            "SELECT DISTINCT t.tech FROM repo_tech t JOIN repos r ON r.name = t.repo "
            "WHERE t.status = 'confirmed' AND r.is_fork = 0")}
    finally:
        con.close()


def index_status() -> Optional[Dict[str, Any]]:
    try:
        return json.loads(INDEX_META.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
