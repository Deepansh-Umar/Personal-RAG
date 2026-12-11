"""LLM analysis of one scanned repo, then fact checks on what the model said."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple

from .llm import LLM
from .scan import LANG_BY_EXT, TECH

PROMPT_VERSION = 1

CATEGORIES = ["AI / Machine Learning", "NLP & LLMs", "Data Science & Analytics",
              "Full-Stack Web", "Frontend", "Backend & APIs", "Systems & Low-level",
              "Developer Tools & Automation", "DSA / Competitive Programming", "Other"]
KINDS = ["original", "coursework", "tutorial", "notes", "profile", "other"]

SYSTEM = (
    "You are a senior engineer reviewing a candidate's GitHub repository for their resume. "
    "You only state what the provided README, file list and code show. You never invent "
    "metrics, users, scale, results, or technologies. If something is not shown, leave it out."
)

# Every technology name we know, for spotting claims in the model's text.
# (language labels like "Python (Jupyter)" are normalised to the plain language name)
KNOWN_TECH = sorted({v for v in TECH.values() if v} | {l.replace(" (Jupyter)", "") for l in LANG_BY_EXT.values()} | {
    "Docker", "Kubernetes", "AWS", "Azure", "GCP", "MongoDB", "MySQL", "PostgreSQL", "Redis",
    "Firebase", "GraphQL", "Kafka", "Spark", "Hadoop", "TensorFlow", "PyTorch", "Node.js",
    "Next.js", "React", "Vue", "Angular", "Django", "FastAPI", "Flask", "Spring", "Java",
    "Kotlin", "Swift", "Go", "Rust", "C++", "Tailwind CSS", "Vercel", "Netlify", "Heroku",
    "GitHub Actions", "LangChain", "OpenAI API", "Claude API", "Gemini API", "Hugging Face",
})

_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def _mentions(text: str, terms: List[str]) -> List[str]:
    low = text.lower()
    hits = []
    for t in terms:
        tl = t.lower().replace(" (jupyter)", "")
        if len(tl) <= 1:
            continue
        if re.search(r"(?<![a-z0-9+#])" + re.escape(tl) + r"(?![a-z0-9+#])", low):
            hits.append(t)
    return hits


def build_prompt(meta: Dict[str, Any], scan: Dict[str, Any], share, contributors: int) -> str:
    tech_lines = "\n".join(f"- {t} [{scan['tech_status'][t]}; found in: {', '.join(src[:2])}]"
                           for t, src in scan["tech"].items()) or "- (none detected)"
    team = ""
    if contributors > 1 and share is not None:
        team = (f"TEAM REPO: {contributors} contributors; the candidate made {round(share * 100)}% "
                "of commits. Describe the project, and phrase bullets as contributions to it.\n")
    excerpts = "\n\n".join(f"### {e['path']}\n{e['code']}" for e in scan["excerpts"]) or "(no source excerpts)"
    readme = scan["readme"][:5000] or "(no README)"
    nb = f"\nNOTEBOOK TEXT CELLS:\n{scan['notebook_markdown'][:1500]}\n" if scan.get("notebook_markdown") else ""
    return f"""Analyse this GitHub repository and reply with a JSON object.

REPOSITORY: {meta['name']}
DESCRIPTION: {meta.get('description') or '(none)'}
TOPICS: {', '.join(meta.get('topics') or []) or '(none)'}
HOMEPAGE: {meta.get('homepage') or '(none)'}
FORK OF ANOTHER REPO: {'yes' if meta.get('fork') else 'no'}
{team}LINES OF CODE BY LANGUAGE: {json.dumps(scan['languages'])}
SIGNALS: {', '.join(scan['signals']) or '(none)'}
TECHNOLOGIES DETECTED BY STATIC SCAN ("declared" = only in a dependency list, may be indirect):
{tech_lines}

README:
{readme}
{nb}
FILE LIST:
{scan['tree']}

CODE EXCERPTS:
{excerpts}

Reply with exactly these keys:
"title": short human project name (e.g. "Smart Parking Management System"),
"summary": 1-2 sentences: what it is and what it does,
"category": one of {json.dumps(CATEGORIES)},
"project_kind": one of {json.dumps(KINDS)} ("coursework" = course/certification assignment, "tutorial" = follows a guide, "notes" = study notes or solution collections, "profile" = GitHub profile README),
"complexity": "small" | "medium" | "large",
"features": list of up to 6 concrete things the software does, as short phrases,
"techniques": list of up to 6 engineering or ML techniques actually used (e.g. "JWT authentication", "random forest regression", "REST API design"),
"tech_used": technologies the code really uses, chosen from the detected list,
"resume_bullets": 2 to 4 resume bullets. Each starts with a past-tense action verb, says what was built and with which technology. Use a number ONLY if that exact number appears above. Max 30 words each,
"resume_worthy": true or false: would a recruiter value this on a resume (false for notes, tutorials, profile READMEs, trivial exercises),
"worthy_reason": one short sentence."""


def check(a: Dict[str, Any], meta: Dict[str, Any], scan: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Normalise the model's answer and fact-check it against the repo."""
    source = "\n".join([meta.get("description") or "", scan["readme"], scan.get("notebook_markdown", ""),
                        "\n".join(e["code"] for e in scan["excerpts"])])
    source_low = source.lower()
    source_nums = set(_NUM.findall(source))
    repo_tech = list(scan["tech"])
    repo_tech_low = {t.lower().replace(" (jupyter)", "") for t in repo_tech}

    def as_list(x, n):
        if isinstance(x, str):
            x = [x]
        return [str(i).strip() for i in (x or []) if str(i).strip()][:n]

    out = {
        "title": str(a.get("title") or meta["name"]).strip()[:80],
        "summary": str(a.get("summary") or "").strip()[:500],
        "category": a.get("category") if a.get("category") in CATEGORIES else "Other",
        "project_kind": a.get("project_kind") if a.get("project_kind") in KINDS else "other",
        "complexity": a.get("complexity") if a.get("complexity") in ("small", "medium", "large") else "small",
        "features": as_list(a.get("features"), 6),
        "techniques": as_list(a.get("techniques"), 6),
        "resume_worthy": bool(a.get("resume_worthy")),
        "worthy_reason": str(a.get("worthy_reason") or "").strip()[:200],
        "_raw": a,
    }
    # tech the model names must be something the scan found or the README mentions
    out["tech_used"] = [t for t in as_list(a.get("tech_used"), 20)
                        if t.lower() in repo_tech_low or _mentions(source, [t])]

    bullets = []
    for text in as_list(a.get("resume_bullets"), 4):
        text = re.sub(r"^[\-\*•\s]+", "", text)
        issues = []
        bad_nums = [n for n in _NUM.findall(text) if n not in source_nums]
        if bad_nums:
            issues.append(f"number(s) not in repo: {', '.join(bad_nums)}")
        # every technology a bullet names must be one the code actually uses: a mention in
        # the README, or a line in requirements.txt, is not enough
        status = {t.lower().replace(" (jupyter)", ""): v for t, v in scan["tech_status"].items()}
        for t in _mentions(text, KNOWN_TECH):
            st = status.get(t.lower())
            # "Hugging Face" is backed by a confirmed "Hugging Face Transformers", and so on
            if st != "confirmed" and any(v == "confirmed" and (k.startswith(t.lower() + " ") or t.lower().startswith(k + " "))
                                         for k, v in status.items()):
                st = "confirmed"
            if st == "confirmed":
                continue
            if st == "declared":
                issues.append(f"{t} is only in a dependency list, not used in code")
            elif t.lower() in source_low:
                issues.append(f"{t} is only mentioned in the README, not found in code")
            else:
                issues.append(f"tech not found in repo: {t}")
        if len(text.split()) > 40:
            issues.append("too long")
        bullets.append({"text": text, "skills": _mentions(text, repo_tech),
                        "verified": not issues, "issues": issues})
    if meta.get("fork"):
        out["resume_worthy"] = False
        out["worthy_reason"] = "Fork of someone else's repository."
    return out, bullets


def analyze(llm: LLM, meta: Dict[str, Any], scan: Dict[str, Any], share, contributors: int):
    raw = llm.json(build_prompt(meta, scan, share, contributors), system=SYSTEM)
    return check(raw, meta, scan)
