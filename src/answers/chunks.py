"""
Turn the candidate's evidence into retrievable chunks.

Sources, in order of trust:
  resume    career_evidence.yaml: experience, education, hand-written projects,
            certifications, achievements, skills (contact details are never indexed)
  analysis  the fact-checked GitHub analysis in portfolio.db (summary, verified bullets)
  readme    each repository's README and notebook notes
  code      the most telling source files of each repository

Every chunk starts with a short header naming its project and section, so a
paragraph like "It caches results for an hour" still says which project it is
about when it is retrieved on its own.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

MAX_CHARS = 900
OVERLAP = 150


@dataclass
class Chunk:
    id: str
    text: str                 # what is embedded and shown to the LLM (header included)
    source: str               # repository name, or "resume"
    kind: str                 # resume | analysis | readme | notebook | code
    title: str                # human name of the project / section
    path: str = ""            # file inside the repository, if any
    url: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def digest(self) -> str:
        """Changes when anything stored about the chunk changes, not just its text."""
        key = "\x1f".join((self.text, self.source, self.kind, self.title, self.path, self.url))
        return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def split_text(text: str, max_chars: int = MAX_CHARS, overlap: int = OVERLAP) -> List[str]:
    """Split on markdown headings and blank lines, then pack paragraphs up to max_chars.
    A paragraph longer than max_chars is cut with some overlap so no sentence is lost."""
    text = text.strip()
    if not text:
        return []
    # keep a heading attached to the paragraph after it
    blocks = [b.strip() for b in re.split(r"\n\s*\n|\n(?=#{1,6} )", text) if b.strip()]
    pieces: List[str] = []
    for b in blocks:
        if len(b) <= max_chars:
            pieces.append(b)
            continue
        start = 0
        while start < len(b):
            end = min(len(b), start + max_chars)
            if end < len(b):                       # prefer to cut at a sentence or line end
                cut = max(b.rfind(". ", start, end), b.rfind("\n", start, end))
                if cut > start + max_chars // 2:
                    end = cut + 1
            pieces.append(b[start:end].strip())
            if end >= len(b):
                break
            start = max(end - overlap, start + 1)
    out: List[str] = []
    cur = ""
    for p in pieces:
        if cur and len(cur) + len(p) + 2 > max_chars:
            out.append(cur)
            cur = p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        out.append(cur)
    return out


def _chunks_from(text: str, base_id: str, header: str, source: str, kind: str, title: str,
                 path: str = "", url: str = "") -> List[Chunk]:
    return [Chunk(id=f"{base_id}:{i}", text=f"{header}\n{part}", source=source, kind=kind,
                  title=title, path=path, url=url)
            for i, part in enumerate(split_text(text))]


def _lines(items: Iterable[Any]) -> str:
    """Bullet lines; evidence bullets may be plain strings or {text: ..., tags: ...}."""
    texts = [str(i.get("text", "")) if isinstance(i, dict) else str(i) for i in items]
    return "\n".join(f"- {t.strip()}" for t in texts if t.strip())


def looks_generated(code: str) -> bool:
    """Bundled or minified files (webpack output, vendored libraries) say nothing about
    what the candidate wrote, and drown real code in retrieval."""
    lines = [l for l in code.splitlines() if l.strip()]
    if not lines:
        return True
    return max(map(len, lines)) > 400 or sum(map(len, lines)) / len(lines) > 160


# ---------------------------------------------------------------- resume
def evidence_chunks(ev: Dict[str, Any]) -> List[Chunk]:
    out: List[Chunk] = []

    def add(cid: str, title: str, text: str, url: str = "", source: str = "resume"):
        out.append(Chunk(id=f"resume:{cid}", text=text.strip(), source=source, kind="resume",
                         title=title, url=url))

    for e in ev.get("education") or []:
        parts = [f"Education and academic background: {e.get('degree', '')} at {e.get('institution', '')}"]
        if e.get("dates"):
            parts.append(f"Dates: {e['dates']}")
        if e.get("cgpa"):
            parts.append(f"CGPA: {e['cgpa']}")
        add(f"education:{e.get('id') or len(out)}", "Education", "\n".join(parts))

    for e in ev.get("experiences") or []:
        head = f"Work experience / internship: {e.get('role', '')} at {e.get('organization', '')}"
        meta = ", ".join(x for x in (e.get("dates"), e.get("location")) if x)
        add(f"experience:{e.get('id') or len(out)}", f"{e.get('role', '')}, {e.get('organization', '')}",
            f"{head}{f' ({meta})' if meta else ''}\n{_lines(e.get('bullets') or [])}")

    for p in ev.get("projects") or []:
        tech = p.get("tech_stack") or []
        tech = ", ".join(tech) if isinstance(tech, list) else str(tech)
        # a resume project that lives on GitHub belongs to that repository, so answers
        # about the repo find the candidate's own write-up of it too
        m = re.search(r"github\.com/[^/\s]+/([^/\s#?]+)", p.get("github_url") or "")
        add(f"project:{p.get('id') or len(out)}", p.get("title", "Project"),
            f"Project (from my resume): {p.get('title', '')}\nTech: {tech}\n{_lines(p.get('bullets') or [])}",
            url=p.get("github_url") or p.get("live_url") or "",
            source=m.group(1).removesuffix(".git") if m else "resume")

    certs = ev.get("certifications") or []
    if certs:
        add("certifications", "Certifications", "Certifications and courses completed:\n" + _lines(
            f"{c.get('name', '')} ({c.get('issuer', '')})" + (f": {', '.join(c['topics'])}" if c.get("topics") else "")
            for c in certs))

    ach = ev.get("achievements") or []
    if ach:
        add("achievements", "Achievements", "Coding achievements and competitive programming practice:\n" + _lines(
            a.get("text", a) if isinstance(a, dict) else a for a in ach))

    groups = ev.get("skill_groups") or {}
    if groups:
        add("skills", "Skills", "Technical skills:\n" + _lines(
            f"{g}: {', '.join(v) if isinstance(v, list) else v}" for g, v in groups.items()))
    self_rep = ev.get("self_reported_skills") or {}
    if self_rep:
        lines = []
        for g, v in self_rep.items():
            v = ", ".join(v) if isinstance(v, list) else str(v)
            label = "Listed by me, no public code yet" if g == "no_public_evidence" else g
            lines.append(f"{label}: {v}")
        add("self_reported", "Self-reported skills", "Self-reported skills (not shown in public code):\n" + _lines(lines))
    return out


# ---------------------------------------------------------------- GitHub
def project_chunks(p: Dict[str, Any], scan: Optional[Dict[str, Any]]) -> List[Chunk]:
    """Chunks for one repository: its analysis, then README, notebook notes and code."""
    name, title = p["name"], p.get("display_title") or p["name"]
    url = p.get("url") or ""
    out: List[Chunk] = []
    if p.get("analyzed"):
        confirmed = sorted(t for t, v in (p.get("tech") or {}).items() if v.get("status") == "confirmed")
        parts = [f"Project: {title} (GitHub repository {name})",
                 p.get("summary") or "",
                 "Features: " + "; ".join(p.get("features") or []),
                 "Techniques: " + "; ".join(p.get("techniques") or []),
                 "Technologies used in the code: " + ", ".join(confirmed)]
        verified = [b["text"] for b in p.get("bullets") or [] if b.get("verified")]
        if verified:
            parts.append("What I built:\n" + _lines(verified))
        out.append(Chunk(id=f"{name}:analysis:0", text="\n".join(x for x in parts if x.strip(": ")),
                         source=name, kind="analysis", title=title, url=url))
    if scan:
        header = f"Project: {title} (repository {name})"
        if scan.get("readme"):
            out += _chunks_from(scan["readme"], f"{name}:readme", f"{header}, README:",
                                name, "readme", title, path="README.md", url=url)
        if scan.get("notebook_markdown"):
            out += _chunks_from(scan["notebook_markdown"], f"{name}:notebook", f"{header}, notebook notes:",
                                name, "notebook", title, url=url)
        for ex in scan.get("excerpts") or []:
            if looks_generated(ex["code"]):
                continue
            safe = re.sub(r"[^\w./-]", "_", ex["path"])
            out += _chunks_from(ex["code"], f"{name}:code:{safe}", f"{header}, file {ex['path']}:",
                                name, "code", title, path=ex["path"], url=url)
    return out


def align_sources(chunks: List[Chunk], repo_names: Iterable[str]) -> List[Chunk]:
    """Point resume projects at the repository they describe even when the link in the
    evidence file differs slightly from the repo's name (renamed repo, typo, case)."""
    import difflib
    by_lower = {r.lower(): r for r in repo_names}
    for c in chunks:
        if c.source == "resume" or c.source in by_lower.values():
            continue
        exact = by_lower.get(c.source.lower())
        close = difflib.get_close_matches(c.source.lower(), list(by_lower), n=1, cutoff=0.85)
        if exact or close:
            c.source = exact or by_lower[close[0]]
    return chunks


def portfolio_chunks(db_path: Path, clones: Path, user: str = "",
                     scanner: Optional[Callable[[Path], Dict[str, Any]]] = None,
                     progress: Optional[Callable[[str], None]] = None) -> List[Chunk]:
    """Chunks for every own (non-fork) repository in the portfolio DB."""
    from src.portfolio.store import PortfolioDB
    if scanner is None:
        from src.portfolio.scan import scan_repo as scanner
    if not db_path.exists():
        return []
    db = PortfolioDB(db_path)
    try:
        projects = db.projects()
    finally:
        db.close()
    out: List[Chunk] = []
    for p in projects:
        if p.get("is_fork") and not p.get("include"):
            continue
        if user and p["name"].lower() == user.lower():        # the profile README repo
            continue
        if p.get("cur_include") == 0:                         # the user excluded it
            continue
        dest = clones / p["name"]
        scan = scanner(dest) if (dest / ".git").exists() or dest.is_dir() else None
        if progress:
            progress(f"chunked {p['name']}")
        out += project_chunks(p, scan)
    return out
