"""SQLite store for repo facts, LLM analyses and the user's own curation."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS repos (
    name            TEXT PRIMARY KEY,
    url             TEXT,
    homepage        TEXT,
    description     TEXT,
    topics          TEXT,      -- JSON list
    primary_lang    TEXT,
    stars           INTEGER,
    is_fork         INTEGER,
    is_archived     INTEGER,
    created_at      TEXT,
    pushed_at       TEXT,
    head_sha        TEXT,
    commit_share    REAL,      -- user's share of commits, NULL if unknown
    contributors    INTEGER,
    loc             INTEGER,
    file_count      INTEGER,
    languages       TEXT,      -- JSON {language: lines}
    signals         TEXT,      -- JSON list: tests, CI, Docker, deployed, notebooks...
    scanned_at      TEXT
);
CREATE TABLE IF NOT EXISTS repo_tech (
    repo    TEXT REFERENCES repos(name) ON DELETE CASCADE,
    tech    TEXT,
    status  TEXT,              -- confirmed (code/config uses it) | declared (dependency list only)
    sources TEXT,              -- JSON list of where it was found
    PRIMARY KEY (repo, tech)
);
CREATE TABLE IF NOT EXISTS analyses (
    repo            TEXT PRIMARY KEY REFERENCES repos(name) ON DELETE CASCADE,
    head_sha        TEXT,
    model           TEXT,
    prompt_version  INTEGER,
    title           TEXT,
    summary         TEXT,
    category        TEXT,
    project_kind    TEXT,      -- original | coursework | tutorial | notes | profile | other
    complexity      TEXT,      -- small | medium | large
    resume_worthy   INTEGER,
    worthy_reason   TEXT,
    features        TEXT,      -- JSON list
    techniques      TEXT,      -- JSON list
    tech_used       TEXT,      -- JSON list, checked against repo_tech
    raw             TEXT,      -- the model's full JSON answer
    analyzed_at     TEXT
);
CREATE TABLE IF NOT EXISTS bullets (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    repo      TEXT REFERENCES repos(name) ON DELETE CASCADE,
    position  INTEGER,
    text      TEXT,
    skills    TEXT,            -- JSON list of tech named in the bullet
    verified  INTEGER,         -- 1 = passed the fact checks
    issues    TEXT             -- why it did not
);
-- the user's decisions; never overwritten by a re-analysis
CREATE TABLE IF NOT EXISTS curation (
    repo     TEXT PRIMARY KEY,
    include  INTEGER,          -- 1 force in, 0 force out, NULL = follow the analysis
    title    TEXT,             -- display-name override
    note     TEXT
);
"""


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class PortfolioDB:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(path)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA foreign_keys = ON")
        self.con.executescript(SCHEMA)

    def close(self):
        self.con.close()

    # ---- writes -------------------------------------------------------
    def upsert_repo(self, meta: Dict[str, Any], scan: Dict[str, Any], head_sha: str,
                    share: Optional[float], contributors: int):
        self.con.execute("""
            INSERT INTO repos VALUES (:name,:url,:homepage,:description,:topics,:primary_lang,:stars,
                :is_fork,:is_archived,:created_at,:pushed_at,:head_sha,:commit_share,:contributors,
                :loc,:file_count,:languages,:signals,:scanned_at)
            ON CONFLICT(name) DO UPDATE SET url=excluded.url, homepage=excluded.homepage,
                description=excluded.description, topics=excluded.topics,
                primary_lang=excluded.primary_lang, stars=excluded.stars, is_fork=excluded.is_fork,
                is_archived=excluded.is_archived, created_at=excluded.created_at,
                pushed_at=excluded.pushed_at, head_sha=excluded.head_sha,
                commit_share=excluded.commit_share, contributors=excluded.contributors,
                loc=excluded.loc, file_count=excluded.file_count, languages=excluded.languages,
                signals=excluded.signals, scanned_at=excluded.scanned_at
        """, {
            "name": meta["name"], "url": meta.get("html_url"), "homepage": meta.get("homepage") or "",
            "description": meta.get("description") or "", "topics": json.dumps(meta.get("topics") or []),
            "primary_lang": meta.get("language") or "", "stars": meta.get("stargazers_count", 0),
            "is_fork": int(bool(meta.get("fork"))), "is_archived": int(bool(meta.get("archived"))),
            "created_at": meta.get("created_at"), "pushed_at": meta.get("pushed_at"),
            "head_sha": head_sha, "commit_share": share, "contributors": contributors,
            "loc": scan["loc"], "file_count": scan["file_count"],
            "languages": json.dumps(scan["languages"]), "signals": json.dumps(scan["signals"]),
            "scanned_at": now(),
        })
        self.con.execute("DELETE FROM repo_tech WHERE repo=?", (meta["name"],))
        self.con.executemany("INSERT INTO repo_tech VALUES (?,?,?,?)", [
            (meta["name"], t, scan["tech_status"][t], json.dumps(src)) for t, src in scan["tech"].items()
        ])
        self.con.commit()

    def save_analysis(self, repo: str, head_sha: str, model: str, version: int,
                      a: Dict[str, Any], bullets: List[Dict[str, Any]]):
        self.con.execute("DELETE FROM analyses WHERE repo=?", (repo,))
        self.con.execute("DELETE FROM bullets WHERE repo=?", (repo,))
        self.con.execute("INSERT INTO analyses VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            repo, head_sha, model, version, a.get("title", ""), a.get("summary", ""),
            a.get("category", ""), a.get("project_kind", ""), a.get("complexity", ""),
            int(bool(a.get("resume_worthy"))), a.get("worthy_reason", ""),
            json.dumps(a.get("features", [])), json.dumps(a.get("techniques", [])),
            json.dumps(a.get("tech_used", [])), json.dumps(a.get("_raw", {})), now()))
        self.con.executemany(
            "INSERT INTO bullets (repo, position, text, skills, verified, issues) VALUES (?,?,?,?,?,?)",
            [(repo, i, b["text"], json.dumps(b["skills"]), int(b["verified"]), "; ".join(b["issues"]))
             for i, b in enumerate(bullets)])
        self.con.commit()

    def set_curation(self, repo: str, include: Optional[int] = None, title: Optional[str] = None,
                     note: Optional[str] = None):
        self.con.execute("""
            INSERT INTO curation (repo, include, title, note) VALUES (?,?,?,?)
            ON CONFLICT(repo) DO UPDATE SET include=excluded.include,
                title=COALESCE(excluded.title, curation.title), note=COALESCE(excluded.note, curation.note)
        """, (repo, include, title, note))
        self.con.commit()

    # ---- reads --------------------------------------------------------
    def stored_share(self, repo: str):
        """(head_sha, commit_share, contributors) from the last run, or None."""
        row = self.con.execute("SELECT head_sha, commit_share, contributors FROM repos WHERE name=?",
                               (repo,)).fetchone()
        return tuple(row) if row else None

    def needs_analysis(self, repo: str, head_sha: str, model: str, version: int) -> bool:
        row = self.con.execute("SELECT head_sha, model, prompt_version FROM analyses WHERE repo=?",
                               (repo,)).fetchone()
        return row is None or tuple(row) != (head_sha, model, version)

    def projects(self) -> List[Dict[str, Any]]:
        """Every repo with its facts, analysis, bullets and curation, newest first."""
        rows = self.con.execute("""
            SELECT r.*, a.title, a.summary, a.category, a.project_kind, a.complexity,
                   a.resume_worthy, a.worthy_reason, a.features, a.techniques, a.tech_used,
                   a.model, a.analyzed_at, c.include AS cur_include, c.title AS cur_title, c.note AS cur_note
            FROM repos r LEFT JOIN analyses a ON a.repo = r.name
            LEFT JOIN curation c ON c.repo = r.name
            ORDER BY r.pushed_at DESC""").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for k in ("topics", "languages", "signals", "features", "techniques", "tech_used"):
                d[k] = json.loads(d[k]) if d.get(k) else ([] if k != "languages" else {})
            d["tech"] = {t["tech"]: {"status": t["status"], "sources": json.loads(t["sources"])}
                         for t in self.con.execute("SELECT * FROM repo_tech WHERE repo=? ORDER BY tech", (d["name"],))}
            d["bullets"] = [dict(b, skills=json.loads(b["skills"])) for b in self.con.execute(
                "SELECT text, skills, verified, issues FROM bullets WHERE repo=? ORDER BY position", (d["name"],))]
            d["analyzed"] = d.get("analyzed_at") is not None
            d["display_title"] = d.get("cur_title") or d.get("title") or d["name"]
            if d.get("cur_include") is not None:
                d["include"] = bool(d["cur_include"])
            else:
                d["include"] = bool(d.get("resume_worthy")) and not d["is_fork"]
            out.append(d)
        return out
