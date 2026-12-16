"""
Application tracker and answer bank (SQLite, data/applications.db).

  applications   one row per job: posting, status, the resume sent, match details
  history        every status change, so the timeline of each application is kept
  answers        answers to application questions, saved after you edit them; a new
                 question finds the closest earlier one so good answers get reused

Resumes are copied into data/applications/<id>/ so the exact PDF sent stays with
the application even after new resumes are generated.
"""

from __future__ import annotations

import json
import math
import shutil
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

STATUSES = ["saved", "applied", "interviewing", "offer", "rejected", "withdrawn"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS applications (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    url         TEXT UNIQUE,              -- NULL for pasted job descriptions
    title       TEXT,
    company     TEXT,
    location    TEXT,
    source      TEXT,                     -- greenhouse | lever | ashby | jsonld | page | pasted | file
    description TEXT,
    status      TEXT NOT NULL DEFAULT 'saved',
    matched     TEXT,                     -- JSON list of matched skills
    gaps        TEXT,                     -- JSON list of skills asked for and missing
    resume_pdf  TEXT,                     -- path relative to the data folder
    resume_tex  TEXT,
    notes       TEXT DEFAULT '',
    created_at  TEXT,
    updated_at  TEXT,
    applied_at  TEXT
);
CREATE TABLE IF NOT EXISTS history (
    application_id INTEGER REFERENCES applications(id) ON DELETE CASCADE,
    status         TEXT,
    at             TEXT
);
CREATE TABLE IF NOT EXISTS answers (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id INTEGER REFERENCES applications(id) ON DELETE SET NULL,
    question       TEXT NOT NULL,
    answer         TEXT NOT NULL,
    question_vec   TEXT,                  -- JSON embedding of the question, for reuse
    created_at     TEXT,
    updated_at     TEXT
);
"""


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class SimilarAnswer:
    id: int
    question: str
    answer: str
    similarity: float
    company: str


class Tracker:
    def __init__(self, path: Path):
        self.path = path
        self.files = path.parent / "applications"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(path, check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA foreign_keys = ON")
        self.con.executescript(SCHEMA)

    def close(self):
        self.con.close()

    # ---- applications --------------------------------------------------
    def find(self, url: Optional[str] = None, title: str = "", company: str = "") -> Optional[int]:
        """An existing application for the same posting: by link, else by title and company."""
        if url:
            row = self.con.execute("SELECT id FROM applications WHERE url = ?", (url,)).fetchone()
            if row:
                return row["id"]
        if title and company:
            row = self.con.execute(
                "SELECT id FROM applications WHERE url IS NULL AND lower(title) = lower(?) AND lower(company) = lower(?)",
                (title, company)).fetchone()
            if row:
                return row["id"]
        return None

    def save_job(self, *, title: str, company: str, description: str, url: Optional[str] = None,
                 location: str = "", source: str = "pasted", matched: Sequence[str] = (),
                 gaps: Sequence[str] = ()) -> int:
        """Add the job, or update it if it is already tracked. Returns its id."""
        url = url or None
        existing = self.find(url, title, company)
        t = now()
        if existing:
            self.con.execute("""UPDATE applications SET title=?, company=?, location=?, source=?, description=?,
                                matched=?, gaps=?, updated_at=? WHERE id=?""",
                             (title, company, location, source, description, json.dumps(list(matched)),
                              json.dumps(list(gaps)), t, existing))
            self.con.commit()
            return existing
        cur = self.con.execute("""INSERT INTO applications (url, title, company, location, source, description,
                                  status, matched, gaps, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                               (url, title, company, location, source, description, "saved",
                                json.dumps(list(matched)), json.dumps(list(gaps)), t, t))
        app_id = int(cur.lastrowid or 0)
        self.con.execute("INSERT INTO history VALUES (?,?,?)", (app_id, "saved", t))
        self.con.commit()
        return app_id

    def attach_resume(self, app_id: int, pdf: Optional[Path], tex: Optional[Path]) -> None:
        """Copy the resume files next to the application, replacing any earlier ones."""
        folder = self.files / str(app_id)
        folder.mkdir(parents=True, exist_ok=True)
        stored = {}
        for kind, src in (("pdf", pdf), ("tex", tex)):
            if src and src.exists():
                dest = folder / f"resume.{kind}"
                shutil.copyfile(src, dest)
                stored[kind] = dest.relative_to(self.path.parent).as_posix()
        self.con.execute("UPDATE applications SET resume_pdf=COALESCE(?, resume_pdf), "
                         "resume_tex=COALESCE(?, resume_tex), updated_at=? WHERE id=?",
                         (stored.get("pdf"), stored.get("tex"), now(), app_id))
        self.con.commit()

    def resume_path(self, app_id: int, kind: str = "pdf") -> Optional[Path]:
        row = self.con.execute(f"SELECT resume_{'pdf' if kind == 'pdf' else 'tex'} AS p FROM applications "
                               "WHERE id=?", (app_id,)).fetchone()
        return self.path.parent / row["p"] if row and row["p"] else None

    def set_status(self, app_id: int, status: str) -> None:
        if status not in STATUSES:
            raise ValueError(f"unknown status {status!r}")
        row = self.con.execute("SELECT status FROM applications WHERE id=?", (app_id,)).fetchone()
        if not row or row["status"] == status:
            return
        t = now()
        self.con.execute("UPDATE applications SET status=?, updated_at=?, "
                         "applied_at=CASE WHEN ?='applied' AND applied_at IS NULL THEN ? ELSE applied_at END "
                         "WHERE id=?", (status, t, status, t, app_id))
        self.con.execute("INSERT INTO history VALUES (?,?,?)", (app_id, status, t))
        self.con.commit()

    def set_notes(self, app_id: int, notes: str) -> None:
        self.con.execute("UPDATE applications SET notes=?, updated_at=? WHERE id=?", (notes, now(), app_id))
        self.con.commit()

    def delete(self, app_id: int) -> None:
        self.con.execute("DELETE FROM applications WHERE id=?", (app_id,))
        self.con.commit()
        shutil.rmtree(self.files / str(app_id), ignore_errors=True)

    def applications(self) -> List[Dict[str, Any]]:
        rows = self.con.execute("""
            SELECT a.*, (SELECT COUNT(*) FROM answers q WHERE q.application_id = a.id) AS answer_count
            FROM applications a ORDER BY a.updated_at DESC""").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["matched"] = json.loads(d["matched"] or "[]")
            d["gaps"] = json.loads(d["gaps"] or "[]")
            out.append(d)
        return out

    def get(self, app_id: int) -> Optional[Dict[str, Any]]:
        return next((a for a in self.applications() if a["id"] == app_id), None)

    def history(self, app_id: int) -> List[Dict[str, str]]:
        return [dict(r) for r in self.con.execute(
            "SELECT status, at FROM history WHERE application_id=? ORDER BY at, rowid", (app_id,))]

    def counts(self) -> Dict[str, int]:
        got = dict(self.con.execute("SELECT status, COUNT(*) FROM applications GROUP BY status").fetchall())
        return {s: got.get(s, 0) for s in STATUSES}

    # ---- answer bank ----------------------------------------------------
    def save_answer(self, question: str, answer: str, application_id: Optional[int] = None,
                    embed: Optional[Callable[[str], List[float]]] = None) -> int:
        """Save an answer; the same question for the same application is updated, not duplicated."""
        question, answer = question.strip(), answer.strip()
        vec = json.dumps(embed(question)) if embed else None
        t = now()
        row = self.con.execute("SELECT id FROM answers WHERE question = ? AND application_id IS ?",
                               (question, application_id)).fetchone()
        if row:
            self.con.execute("UPDATE answers SET answer=?, question_vec=COALESCE(?, question_vec), updated_at=? "
                             "WHERE id=?", (answer, vec, t, row["id"]))
            self.con.commit()
            return row["id"]
        cur = self.con.execute("INSERT INTO answers (application_id, question, answer, question_vec, created_at, "
                               "updated_at) VALUES (?,?,?,?,?,?)", (application_id, question, answer, vec, t, t))
        self.con.commit()
        return int(cur.lastrowid or 0)

    def answers(self, application_id: Optional[int] = None) -> List[Dict[str, Any]]:
        sql = ("SELECT q.id, q.application_id, q.question, q.answer, q.updated_at, a.company, a.title "
               "FROM answers q LEFT JOIN applications a ON a.id = q.application_id")
        args: tuple = ()
        if application_id is not None:
            sql += " WHERE q.application_id = ?"
            args = (application_id,)
        return [dict(r) for r in self.con.execute(sql + " ORDER BY q.updated_at DESC", args)]

    def delete_answer(self, answer_id: int) -> None:
        self.con.execute("DELETE FROM answers WHERE id=?", (answer_id,))
        self.con.commit()

    def similar_answers(self, question: str, embed: Callable[[str], List[float]],
                        min_similarity: float = 0.78, limit: int = 3) -> List[SimilarAnswer]:
        """Earlier answers to questions that mean nearly the same thing."""
        rows = self.con.execute("SELECT q.id, q.question, q.answer, q.question_vec, a.company FROM answers q "
                                "LEFT JOIN applications a ON a.id = q.application_id "
                                "WHERE q.question_vec IS NOT NULL").fetchall()
        if not rows:
            return []
        qv = embed(question.strip())
        out = []
        for r in rows:
            v = json.loads(r["question_vec"])
            dot = sum(a * b for a, b in zip(qv, v))
            norm = math.sqrt(sum(a * a for a in qv)) * math.sqrt(sum(b * b for b in v)) or 1.0
            sim = dot / norm
            if sim >= min_similarity:
                out.append(SimilarAnswer(r["id"], r["question"], r["answer"], round(sim, 3), r["company"] or ""))
        return sorted(out, key=lambda s: -s.similarity)[:limit]
