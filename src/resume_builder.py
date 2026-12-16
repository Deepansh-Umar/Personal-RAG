"""
JD -> tailored one-page LaTeX resume -> PDF.

Pipeline:
  1. Load the candidate's evidence (data/career_evidence.yaml, kept out of git).
  2. Find which of the candidate's own skills the JD asks for (plus JD skills
     the candidate lacks, reported as gaps; they are never put on the resume).
  3. Rank projects and bullets by overlap with the JD.
  4. Optionally let an LLM (local Ollama, or your Gemini/OpenAI/Anthropic key) reword the chosen bullets. A rewrite
     is rejected if it adds a number or a skill the original bullet did not have.
  5. Fill the LaTeX template (all text escaped) and compile it, shrinking the
     content until the PDF is a single page.

Personal details are only ever read from the evidence file: nothing here
hard-codes them.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from src.portfolio.llm import LLM, LLMError, get_llm

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVIDENCE = ROOT / "data" / "career_evidence.yaml"
DEFAULT_TEMPLATE = ROOT / "templates" / "classic.tex"


# --------------------------------------------------------------------------
# Skill vocabulary and normalisation
# --------------------------------------------------------------------------

ALIASES = {
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "js": "javascript",
    "ts": "typescript",
    "nodejs": "node.js",
    "node": "node.js",
    "reactjs": "react",
    "react.js": "react",
    "nextjs": "next.js",
    "postgres": "postgresql",
    "llms": "llm",
    "large language models": "llm",
    "large language model": "llm",
    "ml": "machine learning",
    "dl": "deep learning",
    "genai": "generative ai",
    "gen ai": "generative ai",
    "hf": "hugging face",
    "huggingface": "hugging face",
    "rest api": "rest",
    "rest apis": "rest",
    "restful": "rest",
    "k8s": "kubernetes",
    "gcp": "google cloud",
    "tailwindcss": "tailwind",
    "tailwind css": "tailwind",
    "mongo": "mongodb",
    "py": "python",
}

# Common JD terms, used only to report skills the candidate does not list.
COMMON_JD_TERMS = [
    "python", "java", "javascript", "typescript", "c++", "c", "go", "rust", "sql", "r",
    "react", "node.js", "next.js", "django", "flask", "fastapi", "spring", "express",
    "pytorch", "tensorflow", "keras", "scikit-learn", "pandas", "numpy", "xgboost",
    "llm", "rag", "nlp", "computer vision", "langchain", "langgraph", "hugging face",
    "transformers", "machine learning", "deep learning", "generative ai", "mlops",
    "docker", "kubernetes", "aws", "azure", "google cloud", "git", "linux", "ci/cd",
    "postgresql", "mysql", "mongodb", "redis", "kafka", "spark", "airflow",
    "tableau", "power bi", "excel", "statistics", "rest", "graphql", "microservices",
]

CATEGORIES: List[Tuple[str, set]] = [
    ("Programming", {"python", "java", "javascript", "typescript", "c", "c++", "sql", "html",
                   "css", "r", "go", "bash", "kotlin", "rust", "latex"}),
    ("AI / ML", {"pytorch", "tensorflow", "keras", "scikit-learn", "pandas", "numpy", "llm",
                 "rag", "nlp", "langchain", "langgraph", "transformers", "hugging face",
                 "opencv", "matplotlib", "seaborn", "xgboost", "ollama", "gemini", "openai",
                 "chromadb", "faiss", "sentence-transformers", "machine learning",
                 "deep learning", "generative ai", "computer vision", "statistics",
                 "prompt engineering", "embeddings", "vector databases", "tesseract",
                 "ocr", "streamlit", "plotly", "scipy", "nltk", "spacy"}),
    ("Web & Backend", {"react", "node.js", "express", "flask", "fastapi", "django", "next.js",
                       "tailwind", "rest", "vite", "graphql", "chrome extensions",
                       "vue", "angular", "redux", "jwt", "celery"}),
    ("Data & Storage", {"postgresql", "mysql", "mongodb", "sqlite", "redis", "firebase",
                        "supabase", "prisma", "sqlalchemy", "excel", "power bi", "tableau"}),
]


def norm(term: str) -> str:
    t = re.sub(r"\s+", " ", str(term).strip().lower())
    return ALIASES.get(t, t)


def _term_regex(term: str) -> re.Pattern:
    return re.compile(r"(?<![a-z0-9+#])" + re.escape(term) + r"(?![a-z0-9+#])")


def find_terms(text: str, vocabulary: List[str]) -> set:
    """Canonical terms from `vocabulary` (or their aliases) that occur in text."""
    low = text.lower()
    found = set()
    reverse: Dict[str, List[str]] = {}
    for alias, canon in ALIASES.items():
        reverse.setdefault(canon, []).append(alias)
    for term in vocabulary:
        canon = norm(term)
        for variant in [canon] + reverse.get(canon, []):
            # single letters (c, r) are too ambiguous to match in prose
            if len(variant) <= 1:
                continue
            if _term_regex(variant).search(low):
                found.add(canon)
                break
    return found


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------

@dataclass
class Bullet:
    text: str
    skills: List[str] = field(default_factory=list)
    score: float = 0.0
    original: str = ""


@dataclass
class Entry:
    kind: str                     # "experience" | "project"
    title: str
    subtitle: str = ""
    dates: str = ""
    location: str = ""
    links: Dict[str, str] = field(default_factory=dict)
    tech: List[str] = field(default_factory=list)
    bullets: List[Bullet] = field(default_factory=list)
    score: float = 0.0
    order: int = 0
    relevance: float = 0.0        # 0..1, how well the project's evidence covers the JD (by meaning)
    role_fit: bool = False        # the project shows the kind of work the job title asks for
    curated: bool = False         # written up by you in career_evidence.yaml, not by the analyzer


@dataclass
class JobDescription:
    title: str
    company: str
    matched: set                  # candidate skills the JD asks for
    gaps: List[str]               # JD skills the candidate does not list
    raw: str = ""


@dataclass
class BuildResult:
    tex_path: Path
    pdf_path: Optional[Path]
    pages: Optional[int]
    jd: JobDescription
    projects: List[str]
    rewrites_accepted: int = 0
    rewrites_rejected: int = 0
    compiler: Optional[str] = None
    sections: List[str] = field(default_factory=list)
    log: List[str] = field(default_factory=list)


DEFAULT_PORTFOLIO_DB = ROOT / "data" / "portfolio.db"


LINK_WARNING = "Check link: "


def _repo_key(url: str) -> str:
    return str(url or "").lower().rstrip("/").split("github.com/")[-1]


def analyzed_repos(db_path: Path) -> set:
    """Repo keys of every repository the GitHub analyzer has seen (included or not)."""
    if not db_path.exists():
        return set()
    import sqlite3
    con = sqlite3.connect(str(db_path))
    try:
        return {_repo_key(u) for (u,) in con.execute("SELECT url FROM repos") if u}
    except sqlite3.Error:
        return set()
    finally:
        con.close()


def github_projects(db_path: Path) -> List[Dict[str, Any]]:
    """Resume projects from the GitHub analysis DB: repos marked for inclusion,
    with only the bullets that passed the fact checks."""
    if not db_path.exists():
        return []
    from src.portfolio.store import PortfolioDB
    db = PortfolioDB(db_path)
    try:
        rows = db.projects()
    finally:
        db.close()
    out = []
    for p in rows:
        bullets = [b for b in p["bullets"] if b["verified"]]
        if not p["include"] or not bullets:
            continue
        confirmed = [t for t, i in p["tech"].items() if i["status"] == "confirmed"]
        # the model's tech_used first (what the project is about), then other confirmed tech
        tech = [t for t in p["tech_used"] if t in confirmed] + [t for t in confirmed if t not in p["tech_used"]]
        out.append({
            "title": p["display_title"], "github_url": p["url"], "live_url": p.get("homepage") or "",
            "tech_stack": tech[:8],
            "bullets": [{"text": b["text"], "skills": b["skills"]} for b in bullets],
            "source": "github",
        })
    return out


def load_evidence(path: Path = DEFAULT_EVIDENCE,
                  portfolio_db: Optional[Path] = DEFAULT_PORTFOLIO_DB) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Evidence file not found: {path}\n"
            "Create it from tests/fixtures/sample_evidence.yaml (it stays out of git)."
        )
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    data.setdefault("profile", {})
    for key in ("education", "experiences", "projects", "certifications"):
        data[key] = data.get(key) or []
    if portfolio_db:
        # projects you wrote by hand win over the analyzer's version of the same repo
        have = {_repo_key(p.get("github_url")) for p in data["projects"] if p.get("github_url")}
        data["projects"] += [p for p in github_projects(portfolio_db) if _repo_key(p["github_url"]) not in have]
        # a hand-written project whose link names no analyzed repo is a typo'd or renamed
        # link: the resume would print a dead link and the analyzer's copy of the same
        # repo would appear as a second project
        known = analyzed_repos(portfolio_db)
        data["link_warnings"] = [
            f"{p.get('title') or 'A project'}: {p['github_url']} is not one of your GitHub repos"
            for p in data["projects"]
            if known and p.get("github_url") and "github.com/" in str(p["github_url"])
            and _repo_key(p["github_url"]) not in known
        ]
        # skills confirmed in your code anywhere on GitHub (data/skills.yaml)
        from src.portfolio.skills import confirmed_skills
        data["skills"] = list(data.get("skills") or []) + confirmed_skills(portfolio_db.parent / "skills.yaml")
    return data


def candidate_vocabulary(ev: Dict[str, Any]) -> Dict[str, str]:
    """canonical term -> display spelling, for every skill the candidate claims."""
    vocab: Dict[str, str] = {}

    def add(term):
        if term and str(term).strip():
            vocab.setdefault(norm(term), str(term).strip())

    for e in ev["experiences"]:
        for b in e.get("bullets") or []:
            for s in b.get("skills") or []:
                add(s)
    for p in ev["projects"]:
        for s in p.get("tech_stack") or []:
            add(s)
        for b in p.get("bullets") or []:
            for s in b.get("skills") or []:
                add(s)
    for s in ev.get("skills") or []:
        add(s)
    for group in ("skill_groups", "self_reported_skills"):
        for items in (ev.get(group) or {}).values():
            for s in items or []:
                add(s)
    return vocab


# --------------------------------------------------------------------------
# JD analysis
# --------------------------------------------------------------------------

def _guess_title_company(jd: str) -> Tuple[str, str]:
    title, company = "", ""
    m = re.search(r"(?im)^\s*(?:job\s*title|role|position|title)\s*[:\-]\s*(.+)$", jd)
    if m:
        title = m.group(1).strip()
    m = re.search(r"(?im)^\s*(?:company|organi[sz]ation|employer)\s*[:\-]\s*(.+)$", jd)
    if m:
        company = m.group(1).strip()
    if not title:
        for line in jd.splitlines():
            line = line.strip(" #*\t")
            if 3 <= len(line) <= 80:
                title = line
                break
    return title[:80], company[:60]


def analyze_jd(jd_text: str, vocab: Dict[str, str], llm: Optional["LLM"] = None,
               extra_skills: Sequence[str] = ()) -> JobDescription:
    """extra_skills: skills already read from the posting and checked against its text
    (the AI reading of the JD), added to the ones found by keyword."""
    title, company = _guess_title_company(jd_text)
    llm_skills: List[str] = [str(s) for s in extra_skills if str(s).strip()]
    if llm:
        try:
            out = llm.json(
                "Extract from this job description. Reply as JSON with keys "
                '"title" (role title), "company" (or ""), "skills" (list of short '
                "technology/skill names the role requires or prefers).\n\n" + jd_text[:6000]
            )
            title = str(out.get("title") or title)[:80]
            company = str(out.get("company") or company)[:60]
            llm_skills += [str(s) for s in out.get("skills") or [] if isinstance(s, (str, int))]
        except LLMError:
            pass

    # skills come from the job itself, not its legal footer or benefits list
    from src.jobs.understand import strip_boilerplate
    body = strip_boilerplate(jd_text)
    matched = find_terms(body, list(vocab))
    jd_terms = find_terms(body, COMMON_JD_TERMS) | {norm(s) for s in llm_skills}
    matched |= {t for t in jd_terms if t in vocab}
    gaps = sorted(t for t in jd_terms if t not in vocab)
    return JobDescription(title=title, company=company, matched=matched, gaps=gaps, raw=jd_text)


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------

def _score_bullet(b: Bullet, jd: JobDescription) -> float:
    skill_hits = {norm(s) for s in b.skills} & jd.matched
    text_hits = find_terms(b.text, list(jd.matched))
    return 2.0 * len(skill_hits) + 1.0 * len(text_hits - skill_hits)


def _relevance_of(p: Dict[str, Any], relevance: Dict[str, float]) -> float:
    """A project's semantic relevance, found by its repository name (renamed repos and typos too)."""
    import difflib
    if not relevance:
        return 0.0
    lower = {k.lower(): v for k, v in relevance.items()}
    for key in (str(p.get("github_url") or "").rstrip("/").split("/")[-1], str(p.get("title") or "")):
        key = key.lower().strip()
        if not key:
            continue
        if key in lower:
            return lower[key]
        close = difflib.get_close_matches(key, list(lower), n=1, cutoff=0.85)
        if close:
            return lower[close[0]]
    return 0.0


# The kind of work a job title asks for, and the kinds of work a project shows. When a JD
# names little that you have (an SAP ABAP role, say), keyword and meaning scores are all
# near zero and their small differences are noise; the role then decides: software projects
# for a software title, ML projects for an ML title.
ROLE_FAMILIES = [
    ("ml", re.compile(r"\b(machine learning|ml|ai|artificial intelligence|deep learning|nlp|llms?|gen ?ai|"
                      r"computer vision|data scien\w*|research)\b", re.I)),
    ("data", re.compile(r"\b(data analy\w*|analysts?|analytics|business intelligence|bi)\b", re.I)),
    ("software", re.compile(r"\b(software|sde|swe|developer|backend|back-end|frontend|front-end|full[- ]?stack|"
                            r"web|devops|cloud|platform|engineer(ing)?|programmer)\b", re.I)),
]
PROJECT_FAMILIES = {
    "ml": re.compile(r"scikit|sklearn|pytorch|tensorflow|keras|xgboost|lightgbm|catboost|machine learning|"
                     r"classification|regression|nlp|tf-?idf|hugging ?face|transformers|\brag\b|\bllm|"
                     r"embedding|chromadb|neural", re.I),
    "data": re.compile(r"pandas|matplotlib|seaborn|exploratory|\beda\b|visuali[sz]|tableau|power ?bi|"
                       r"dashboard|time series|statistic", re.I),
    "software": re.compile(r"flask|fastapi|django|react|vue|node|express|rest|\bapis?\b|sqlalchemy|postgres|"
                           r"mysql|sqlite|redis|celery|jwt|docker|javascript|typescript|\bjava\b|spring|"
                           r"streamlit|html|css|chrome extension|backend|full[- ]?stack", re.I),
}
# below one matching skill (2): it settles near-ties and noise, never a real skill match
ROLE_WEIGHT = 1.5
# projects you wrote up yourself in career_evidence.yaml are your pick of your best work:
# among projects the JD cannot tell apart, they go first (the analyzer's extras fill in)
CURATED_WEIGHT = 0.5


# the kinds of project and skill line that suit each kind of role
ROLE_ACCEPTS = {"ml": {"ml", "data"}, "data": {"data", "ml"}, "software": {"software"}}
LANGUAGE_GROUP = re.compile(r"programming|languages?", re.I)
GENERAL_GROUP = re.compile(r"tools|core|fundamentals|platforms|other", re.I)
# a resume for a known kind of role keeps at most this many skill lines (other fields' lines go first)
MAX_SKILL_LINES = 6


def role_family(title: str) -> Optional[str]:
    """ml | data | software | None, from a job title ("AI Engineer" is ml, "Software Engineer I" software)."""
    for name, rx in ROLE_FAMILIES:
        if rx.search(title or ""):
            return name
    return None


def project_families(p: Dict[str, Any]) -> set:
    """The kinds of work a project shows, from its title, stack and bullet skills."""
    text = " ".join([str(p.get("title") or ""), " ".join(map(str, p.get("tech_stack") or []))]
                    + [" ".join(map(str, b.get("skills") or [])) for b in p.get("bullets") or []])
    return {name for name, rx in PROJECT_FAMILIES.items() if rx.search(text)}


# how much semantic relevance (0..1) adds to a project's keyword score (a bullet with two
# matching skills scores about 4): enough to lift a project that does what the job asks in
# other words, not enough to bury one that names the job's exact stack
RELEVANCE_WEIGHT = 5.0


def build_entries(ev: Dict[str, Any], jd: JobDescription,
                  relevance: Optional[Dict[str, float]] = None) -> Tuple[List[Entry], List[Entry]]:
    experiences, projects = [], []
    family = role_family(jd.title)
    for i, e in enumerate(ev["experiences"]):
        ent = Entry("experience", e.get("role", ""), e.get("organization", ""),
                    e.get("dates", ""), location=e.get("location", ""), order=i)
        ent.bullets = [Bullet(b.get("text", ""), b.get("skills") or [], original=b.get("text", ""))
                       for b in e.get("bullets") or [] if b.get("text")]
        experiences.append(ent)
    for i, p in enumerate(ev["projects"]):
        links = {k: v for k, v in (("GitHub", p.get("github_url")), ("Live", p.get("live_url"))) if v}
        ent = Entry("project", p.get("title", ""), dates=p.get("dates", ""), links=links,
                    tech=list(p.get("tech_stack") or []), order=i)
        ent.relevance = _relevance_of(p, relevance or {})
        ent.role_fit = bool(family) and family in project_families(p)
        ent.curated = p.get("source") != "github"
        ent.bullets = [Bullet(b.get("text", ""), b.get("skills") or [], original=b.get("text", ""))
                       for b in p.get("bullets") or [] if b.get("text")]
        projects.append(ent)

    for ent in experiences + projects:
        for b in ent.bullets:
            b.score = _score_bullet(b, jd)
        # most relevant bullets first; stable, so ties keep the author's order
        ent.bullets.sort(key=lambda b: -b.score)
        tech_hits = {norm(t) for t in ent.tech} & jd.matched
        ent.score = sum(b.score for b in ent.bullets[:3]) + 1.5 * len(tech_hits) \
            + RELEVANCE_WEIGHT * ent.relevance + ROLE_WEIGHT * ent.role_fit \
            + CURATED_WEIGHT * ent.curated
        # put JD-matching tech first in the project heading
        ent.tech.sort(key=lambda t: norm(t) not in jd.matched)

    projects.sort(key=lambda p: (-p.score, p.order))
    return experiences, projects


def skills_section(vocab: Dict[str, str], jd: JobDescription, per_line: int = 12,
                   groups: Optional[Dict[str, List[str]]] = None) -> List[Tuple[str, List[str]]]:
    """Skill lines for the resume. With `groups` (skill_groups in your evidence file)
    your own categories and wording are kept, and JD-matched items move to the front
    of each line. Without it, your skills are grouped automatically."""
    if groups:
        family = role_family(jd.title)
        wanted = ROLE_ACCEPTS.get(family or "", set())
        ranked = []
        for i, (name, items) in enumerate(groups.items()):
            items = [str(i) for i in (items or []) if str(i).strip()]
            if not items:
                continue
            hit = lambda t: norm(t) in jd.matched or bool(find_terms(t, list(jd.matched)))  # noqa: E731
            items.sort(key=lambda t: not hit(t))
            matched = sum(hit(t) for t in items)
            # how much of the line is the job's kind of work ("Web & Backend" for a software role)
            role_hits = sum(1 for t in items if any(PROJECT_FAMILIES[f].search(t) for f in wanted))
            if LANGUAGE_GROUP.search(name):
                tier = 0                      # programming languages lead every resume
            elif matched or role_hits:
                tier = 1
            elif GENERAL_GROUP.search(name):
                tier = 2
            else:
                tier = 3                      # another field's skills: last, and dropped when space is short
            ranked.append(((tier, -matched, -role_hits, i) if family else (i,), name, items[:per_line]))
        ranked.sort(key=lambda r: r[0])
        rows = [(name, items) for _, name, items in ranked]
        if family:      # other fields' lines are sorted last; they fill the space that is left
            on_role = sum(1 for key, _, _ in ranked if key[0] < 3)
            rows = rows[:max(MAX_SKILL_LINES, on_role)]
        return rows
    auto: Dict[str, List[str]] = {name: [] for name, _ in CATEGORIES}
    auto["Tools & Platforms"] = []
    for canon, display in vocab.items():
        for name, members in CATEGORIES:
            if canon in members:
                auto[name].append(canon)
                break
        else:
            auto["Tools & Platforms"].append(canon)
    rows = []
    for name, terms in auto.items():
        if not terms:
            continue
        terms.sort(key=lambda t: (t not in jd.matched, vocab[t].lower()))
        rows.append((name, [vocab[t] for t in terms[:per_line]]))
    return rows


# --------------------------------------------------------------------------
# Optional closing sections: certifications, coding achievements
# --------------------------------------------------------------------------

# A job that tests problem solving (SDE roles, DSA rounds) values coding achievements.
_CODING_SIGNALS = re.compile(
    r"data structures|algorithms?\b|problem[- ]solving|competitive programming|leetcode|"
    r"hackerrank|codeforces|\bdsa\b|coding (round|test|challenge|assessment)|"
    r"software (development )?(engineer|developer)|\bsde\b|backend (engineer|developer)", re.I)
_CERT_SIGNALS = re.compile(r"certif|accredit", re.I)


@dataclass
class Extra:
    title: str
    items: List[str]
    score: float
    reason: str


def choose_extras(ev: Dict[str, Any], jd: JobDescription, mode: str = "auto") -> List[Extra]:
    """Decide which closing sections this job deserves, most useful first.
    mode: auto | none | certifications | achievements | both"""
    if mode == "none":
        return []
    out: List[Extra] = []
    jd_low = jd.raw.lower()

    # certifications: keep the ones whose topics the job cares about
    certs = []
    for c in ev.get("certifications") or []:
        topics = [str(t) for t in (c.get("topics") or [])] + [str(c.get("name", ""))]
        hits = find_terms(jd.raw, topics) | ({norm(t) for t in topics} & jd.matched)
        certs.append((len(hits), c, sorted(hits)))
    asked = bool(_CERT_SIGNALS.search(jd.raw))
    relevant = [x for x in certs if x[0] > 0]
    if mode in ("certifications", "both") or asked or relevant:
        chosen = sorted(relevant or certs, key=lambda x: -x[0]) if (relevant and not asked and mode == "auto") \
            else sorted(certs, key=lambda x: -x[0])
        items = [tex_free(c.get("name")) + (" -- " + tex_free(c["issuer"])
                 if c.get("issuer") and str(c["issuer"]).lower() not in str(c.get("name", "")).lower() else "")
                 for _, c, _ in chosen]
        why = "the job asks for certifications" if asked else (
            "topics match the job: " + ", ".join(sorted({h for x in relevant for h in x[2]}))[:80] if relevant else "requested")
        if items:
            out.append(Extra("Certifications", items, 1 + sum(x[0] for x in relevant) + (3 if asked else 0), why))

    # coding achievements: when the job tests problem solving
    ach = ev.get("achievements") or []
    signals = sorted({m.group(0).lower() for m in _CODING_SIGNALS.finditer(jd.raw)})
    if ach and (mode in ("achievements", "both") or signals):
        why = ("the job values problem solving (" + ", ".join(signals[:4]) + ")") if signals else "requested"
        out.append(Extra("Coding Achievements", [str(a.get("text") if isinstance(a, dict) else a) for a in ach],
                         2 + len(signals), why))

    if mode == "certifications":
        out = [e for e in out if e.title == "Certifications"]
    elif mode == "achievements":
        out = [e for e in out if e.title == "Coding Achievements"]
    return sorted(out, key=lambda e: -e.score)


def tex_free(x: Any) -> str:
    return str(x or "").strip()


# --------------------------------------------------------------------------
# Optional LLM rewording, with guardrails
# --------------------------------------------------------------------------

_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def check_rewrite(original: str, new: str, bullet_skills: List[str], all_terms: List[str]) -> Optional[str]:
    """Return None if the rewrite is acceptable, else the reason it is not."""
    if not new or not new.strip():
        return "empty"
    if len(new) > 1.35 * len(original) + 25:
        return "too long"
    new_nums = set(_NUM.findall(new)) - set(_NUM.findall(original))
    if new_nums:
        return f"new numbers {sorted(new_nums)}"
    allowed = find_terms(original, all_terms) | {norm(s) for s in bullet_skills}
    added = find_terms(new, all_terms) - allowed
    if added:
        return f"new skills {sorted(added)}"
    return None


def reword_bullets(entries: List[Entry], jd: JobDescription, vocab: Dict[str, str],
                   llm: "LLM", log: List[str], max_bullets: int = 3,
                   progress=None) -> Tuple[int, int]:
    """One request per entry: a CPU-only local model needs ~15-20 s per bullet,
    and one big request would hit the timeout and the context limit."""
    focus = ", ".join(sorted(vocab[t] for t in jd.matched)) or "the role"
    all_terms = list(vocab) + COMMON_JD_TERMS
    accepted = rejected = 0
    for n, ent in enumerate(entries, 1):
        bullets = ent.bullets[:max_bullets]
        if not bullets:
            continue
        if progress:
            progress(f"rewording {n}/{len(entries)}: {ent.title}")
        items = [{"id": str(i), "text": b.text, "skills": b.skills} for i, b in enumerate(bullets)]
        prompt = (
            f"You tailor resume bullets for the role '{jd.title}'. The role values: {focus}.\n"
            "Reword each bullet to be concise, start with a strong past-tense verb, and "
            "foreground whatever in it is relevant to the role.\n"
            "STRICT RULES: keep every fact true to the original; do NOT add any number, "
            "metric, tool, technology or claim that is not in that bullet or its skills list; "
            "keep it about the same length or shorter; plain text, no markdown.\n"
            'Reply as JSON: {"bullets": [{"id": "...", "text": "..."}]}\n\n'
            + json.dumps(items, ensure_ascii=False)
        )
        try:
            out = llm.json(prompt)
        except LLMError as e:
            log.append(f"LLM failed for '{ent.title}' ({e}), kept original bullets")
            continue
        if not isinstance(out.get("bullets"), list):
            log.append(f"LLM gave no usable answer for '{ent.title}', kept original bullets")
            continue
        for item in out["bullets"]:
            try:
                b = bullets[int(str(item.get("id")))]
            except Exception:
                continue
            new = re.sub(r"^[\-\*\u2022\s]+", "", str(item.get("text", ""))).strip()
            reason = check_rewrite(b.original, new, b.skills, all_terms)
            if reason:
                rejected += 1
                log.append(f"rejected rewrite ({reason}): {new[:70]}")
            else:
                b.text = new
                accepted += 1
    return accepted, rejected


# --------------------------------------------------------------------------
# LaTeX rendering
# --------------------------------------------------------------------------

_UNICODE = {
    "\u2013": "--", "\u2014": "---", "\u2018": "`", "\u2019": "'", "\u201c": "``",
    "\u201d": "''", "\u2022": "\\textbullet{}", "\u2026": "\\ldots{}", "\u00a0": "~",
    "\u2192": "$\\rightarrow$", "\u2265": "$\\geq$", "\u2264": "$\\leq$", "\u00d7": "$\\times$",
}
_SPECIAL = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}",
}


def tex(s: Any) -> str:
    out = []
    for ch in str(s or ""):
        if ch in _SPECIAL:
            out.append(_SPECIAL[ch])
        elif ch in _UNICODE:
            out.append(_UNICODE[ch])
        elif ord(ch) > 0x24FF:       # emoji and other symbols the fonts lack
            continue
        else:
            out.append(ch)
    return "".join(out).strip()


def tex_url(u: str) -> str:
    u = str(u or "").strip()
    if u and not re.match(r"^[a-z]+:", u, re.I):
        u = "https://" + u
    return u.replace("\\", "/").replace("%", r"\%").replace("#", r"\#").replace("&", r"\&").replace("{", "").replace("}", "")


def _short_url(u: str) -> str:
    return re.sub(r"^https?://(www\.)?", "", str(u)).rstrip("/")


@dataclass
class Layout:
    projects: int = 4
    bullets_per_project: int = 3
    bullets_per_experience: int = 4
    extras: int = 2            # how many closing sections (certifications, achievements) to keep

    def shrink(self) -> bool:
        """Take one step towards a shorter resume; False when nothing is left to cut."""
        # cut order: a 4th project goes before certifications (as in a typical student resume)
        if self.bullets_per_experience > 3:
            self.bullets_per_experience -= 1
        elif self.projects > 3:
            self.projects -= 1
        elif self.extras > 0:
            self.extras -= 1       # drop the least relevant closing section
        elif self.bullets_per_project > 2:
            self.bullets_per_project -= 1
        elif self.bullets_per_experience > 2:
            self.bullets_per_experience -= 1
        elif self.projects > 2:
            self.projects -= 1
        else:
            return False
        return True


TEMPLATES = {"classic": ROOT / "templates" / "classic.tex", "jake": ROOT / "templates" / "jake.tex"}


def render_latex(ev: Dict[str, Any], experiences: List[Entry], projects: List[Entry],
                 skills: List[Tuple[str, List[str]]], layout: Layout,
                 template_path: Path = DEFAULT_TEMPLATE, extras: Optional[List[Extra]] = None) -> str:
    """Emit the resume as semantic commands (\resumeExperience, \resumeProject...).
    Each template file defines what those commands look like."""
    p = ev["profile"]
    contact = []
    if p.get("email"):
        contact.append(r"\href{mailto:%s}{%s}" % (tex_url(p["email"]).replace("https://", ""), tex(p["email"])))
    if p.get("phone"):
        contact.append(tex(p["phone"]))
    for key, label in (("linkedin", "LinkedIn"), ("github", "GitHub"), ("portfolio", "Portfolio")):
        if p.get(key):
            contact.append(r"\href{%s}{%s}" % (tex_url(p[key]), label))

    def bullets(items: List[Bullet]) -> List[str]:
        if not items:
            return []
        return ["\\begin{resumeBullets}"] + [r"    \resumeItem{%s}" % tex(b.text) for b in items] + ["\\end{resumeBullets}"]

    edu = []
    for e in ev["education"]:
        right = f"CGPA: {e['cgpa']}" if e.get("cgpa") else e.get("location", "")
        edu.append(r"\resumeEducation{%s}{%s}{%s}{%s}" % (
            tex(e.get("institution")), tex(e.get("dates")), tex(e.get("degree")), tex(right)))

    exp = []
    for ent in experiences:
        exp.append(r"\resumeExperience{%s}{%s}{%s}{%s}" % (tex(ent.subtitle), tex(ent.dates), tex(ent.title), tex(ent.location)))
        exp += bullets(ent.bullets[:layout.bullets_per_experience])
        exp.append("")

    proj = []
    for ent in projects[:layout.projects]:
        links = r" \;|\; ".join(r"\href{%s}{%s}" % (tex_url(u), name) for name, u in ent.links.items())
        proj.append(r"\resumeProject{%s}{%s}{%s}" % (tex(ent.title), ", ".join(tex(t) for t in ent.tech[:5]), links))
        proj += bullets(ent.bullets[:layout.bullets_per_project])
        proj.append("")

    skill_lines = [r"\resumeSkillLine{%s}{%s}" % (tex(name), ", ".join(tex(x) for x in items)) for name, items in skills]

    if extras is None:   # no decision made: show certifications, as before
        extras = [Extra("Certifications", [tex_free(c.get("name")) + (" -- " + tex_free(c["issuer"]) if c.get("issuer") else "")
                                           for c in ev["certifications"]], 1, "")] if ev["certifications"] else []
    extra_blocks = []
    for e in extras[:layout.extras]:
        extra_blocks.append(("\\resumeSection{%s}\n\n" % tex(e.title)) + "\n".join(
            ["\\begin{resumeBullets}"] + [r"    \resumeItem{%s}" % tex(i) for i in e.items] + ["\\end{resumeBullets}"]) + "\n")

    def section(name: str, body: List[str]) -> str:
        return "\\resumeSection{%s}\n\n%s\n" % (name, "\n".join(body)) if body else ""

    tpl = template_path.read_text(encoding="utf-8")
    fills = {
        "NAME": tex(p.get("name", "")),
        "CONTACT": r" \resumeSep{} ".join(contact),
        "EDUCATION": section("Education", edu),
        "EXPERIENCE": section("Experience", exp),
        "PROJECTS": section("Projects", proj),
        "SKILLS": section("Technical Skills", ["\\begin{resumeSkills}"] + skill_lines + ["\\end{resumeSkills}"]) if skill_lines else "",
        "EXTRAS": "\n".join(extra_blocks),
        "CERTIFICATIONS": "",     # older templates
    }
    for key, val in fills.items():
        tpl = tpl.replace("%%" + key + "%%", val)
    return tpl


# --------------------------------------------------------------------------
# Compilation
# --------------------------------------------------------------------------

def find_compiler() -> Optional[List[str]]:
    """Command prefix for a LaTeX engine, or None. Override with RESUME_LATEX."""
    override = os.getenv("RESUME_LATEX")
    if override:
        return override.split()
    local = ROOT / "tools" / ("tectonic.exe" if os.name == "nt" else "tectonic")
    if local.exists():
        return [str(local), "--keep-logs"]
    if shutil.which("tectonic"):
        return ["tectonic", "--keep-logs"]
    if shutil.which("latexmk"):
        return ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error"]
    for engine in ("pdflatex", "xelatex", "lualatex"):
        if shutil.which(engine):
            return [engine, "-interaction=nonstopmode", "-halt-on-error"]
    return None


def compile_pdf(tex_path: Path, cmd: List[str]) -> Tuple[Optional[Path], str]:
    proc = subprocess.run(cmd + [tex_path.name], cwd=tex_path.parent,
                          capture_output=True, text=True, timeout=300)
    pdf = tex_path.with_suffix(".pdf")
    if proc.returncode != 0 or not pdf.exists():
        return None, (proc.stdout + proc.stderr)[-3000:]
    return pdf, ""


def count_pages(pdf: Path) -> Optional[int]:
    try:
        from pypdf import PdfReader
        return len(PdfReader(str(pdf)).pages)
    except Exception:
        return None


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:40] or "resume"


def build_resume(jd_text: str, out_dir: Path = ROOT / "output",
                 evidence_path: Path = DEFAULT_EVIDENCE, use_llm: bool = False,
                 model: Optional[str] = None, compile_it: bool = True, provider: Optional[str] = None,
                 template_path: Path = DEFAULT_TEMPLATE, progress=None,
                 portfolio_db: Optional[Path] = DEFAULT_PORTFOLIO_DB, extras_mode: str = "auto",
                 jd_skills: Sequence[str] = (), relevance: Optional[Dict[str, float]] = None) -> BuildResult:
    """jd_skills: skills from the checked AI reading of the JD. relevance: per repository, how well
    its indexed evidence covers the JD's requirements (src.jobs.understand.Evidence.by_source)."""
    log: List[str] = []
    ev = load_evidence(evidence_path, portfolio_db)
    n_gh = sum(1 for p in ev["projects"] if p.get("source") == "github")
    if n_gh:
        log.append(f"{n_gh} extra project(s) available from the GitHub analysis")
    log += [LINK_WARNING + w for w in ev.get("link_warnings") or []]
    vocab = candidate_vocabulary(ev)

    llm = None
    if use_llm:
        try:
            llm = get_llm(provider, model)
            log.append(f"rewording with {llm.label}")
        except LLMError as e:
            log.append(f"LLM unavailable ({e}): continuing without it")

    # Keyword matching against the candidate's own vocabulary is reliable and
    # instant; asking a small local model to parse the JD as well adds little.
    jd = analyze_jd(jd_text, vocab, extra_skills=jd_skills)
    if jd_skills:
        log.append(f"{len(jd_skills)} skill(s) from the AI reading of the job description")
    experiences, projects = build_entries(ev, jd, relevance)
    if relevance:
        lifted = [p.title for p in projects if p.relevance >= 0.5]
        log.append("projects ranked by meaning as well as keywords"
                   + (f"; closest to this job: {', '.join(lifted[:3])}" if lifted else ""))
    skills = skills_section(vocab, jd, groups=ev.get("skill_groups"))

    extras = choose_extras(ev, jd, extras_mode)
    for e in extras:
        log.append(f"section '{e.title}': {e.reason}")
    if not extras:
        log.append("no closing section: nothing relevant to this job (space goes to projects)")
    layout = Layout(projects=min(4, len(projects)), extras=len(extras))
    accepted = rejected = 0
    if llm:
        # only reword what can appear on the page
        chosen = experiences + projects[:layout.projects]
        accepted, rejected = reword_bullets(chosen, jd, vocab, llm, log,
                                            max_bullets=layout.bullets_per_project, progress=progress)

    out_dir.mkdir(parents=True, exist_ok=True)
    name = _slug(f"resume_{jd.company or jd.title}")
    tex_path = out_dir / f"{name}.tex"

    compiler = find_compiler() if compile_it else None
    pdf_path, pages = None, None
    while True:
        tex_path.write_text(render_latex(ev, experiences, projects, skills, layout, template_path, extras), encoding="utf-8")
        if not compiler:
            break
        pdf_path, err = compile_pdf(tex_path, compiler)
        if not pdf_path:
            log.append("LaTeX compile failed:\n" + err)
            break
        pages = count_pages(pdf_path)
        if pages is None or pages <= 1 or not layout.shrink():
            break
        log.append(f"{pages} pages, trimming to fit one page")

    if compile_it and not compiler:
        log.append("No LaTeX compiler found (tectonic, pdflatex, xelatex, latexmk): wrote .tex only")

    kept = [e.title for e in extras[:layout.extras]]
    for e in extras[layout.extras:]:
        log.append(f"dropped '{e.title}' to fit one page")
    return BuildResult(tex_path=tex_path, pdf_path=pdf_path, pages=pages, jd=jd, sections=kept,
                       projects=[p.title for p in projects[:layout.projects]],
                       rewrites_accepted=accepted, rewrites_rejected=rejected,
                       compiler=compiler[0] if compiler else None, log=log)
