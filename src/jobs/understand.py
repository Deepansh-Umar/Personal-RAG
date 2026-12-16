"""
Understand a job description beyond keywords.

  requirement_lines   the JD's requirement and responsibility lines, found from its
                      headings and bullets (no AI needed)
  Evidence            your indexed evidence (resume bullets, GitHub analysis, READMEs, code)
                      as one matrix of vectors, loaded once
  semantic_fit        each requirement embedded with the same model as the evidence and
                      compared with every chunk: how well your actual work covers it, and
                      the piece of evidence that covers it best
  understand_jd       an LLM reads the posting into a structured profile (must-haves,
                      eligibility, stipend, rounds, red flags). Everything it returns is
                      checked against the posting: skills and numbers that the text does
                      not contain are dropped, so the profile only restates the posting.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

# bge-small cosine similarity between a requirement and a chunk of your evidence:
# below LOW it is unrelated, from HIGH up the evidence clearly covers it.
# Calibrated on 29 live postings against this project's index (321 chunks): scoring only
# the technical requirement lines, scaled by how many there are (FULL_AT), told tech
# roles from non-tech ones with AUC 0.86; raw similarity over all lines managed 0.72,
# because lines like "good communication skills" are equally close to everything.
LOW, HIGH = 0.60, 0.78
FULL_AT = 5            # a JD with fewer technical requirement lines than this is scaled down

REQ_HEADING = re.compile(
    r"requirement|qualification|what you('| wi)ll (do|bring|need)|you will|you'll|responsibilit|"
    r"skills|must[- ]haves?|nice[- ]to[- ]have|preferred|bonus|about you|who you are|looking for|"
    r"eligibility|what we expect|key (tasks|duties)|role|day[- ]to[- ]day|your impact|you have|you bring", re.I)
OTHER_HEADING = re.compile(
    r"about (us|the company|the team)|benefits|perks|why join|what we offer|equal opportunity|"
    r"diversity|privacy|our (mission|values|culture)|compensation|how to apply|life at|"
    r"what'?s in it for (you|me)|about (?!(the |this )?(job|role|position|opportunity|internship|you)\b)[a-z]+|who we are|we offer|working at|join us", re.I)
BOILERPLATE = re.compile(r"equal (employment )?opportunit|regardless of|reasonable accommodation|privacy (notice|policy|statement)|"
                         r"background check|e-?verify|applicants? (will|must) be|visa sponsorship|"
                         r"protected (classification|class|veteran|characteristic|status)|without regard to|"
                         r"affirmative action|marital status|gender identity|sexual orientation", re.I)


def _is_heading(line: str) -> bool:
    return len(line) <= 70 and not line.endswith(".") and (line.endswith(":") or line.istitle()
                                                          or line.isupper() or len(line.split()) <= 6)


def strip_boilerplate(text: str) -> str:
    """The posting without its legal and marketing text: sections such as "About us",
    "Benefits" or "What's in it for you", and equal-opportunity or privacy lines.
    Skills are matched on what is left, so "any other protected classification" in a
    legal footer does not count as the ML skill Classification."""
    out, skip = [], False
    for raw in (text or "").splitlines():
        line = raw.strip().strip("-•*·▪◦●–").strip()
        if line and _is_heading(line) and len(line.split()) <= 8:
            if REQ_HEADING.search(line):
                skip = False
            elif OTHER_HEADING.search(line):
                skip = True
                continue
            else:
                skip = False
        if skip:
            continue
        if BOILERPLATE.search(line):
            if len(line) <= 300:
                continue
            # a whole posting on one line: drop only its legal sentences
            raw = " ".join(x for x in re.split(r"(?<=[.!?])\s+", raw) if not BOILERPLATE.search(x))
        out.append(raw)
    return "\n".join(out)


def requirement_lines(text: str, limit: int = 20) -> List[str]:
    """Requirement and responsibility lines of a JD, most specific first.

    Lines under headings such as "Requirements", "What you'll do" or "Qualifications"
    are taken first; "About us" and "Benefits" sections are skipped. Postings without
    headings fall back to their bullet points, then to their sentences."""
    section: Optional[bool] = None            # True: requirements, False: other, None: unknown
    under, loose = [], []
    for raw in (text or "").splitlines():
        line = raw.strip().strip("-•*·▪◦●–").strip()
        if not line:
            continue
        if _is_heading(line) and len(line.split()) <= 8:
            section = True if REQ_HEADING.search(line) else (False if OTHER_HEADING.search(line) else section)
            continue
        if not 25 <= len(line) <= 320 or BOILERPLATE.search(line):
            continue
        if section is True:
            under.append(line)
        elif section is None and raw.lstrip()[:1] in "-•*·▪◦●–":
            loose.append(line)
    out = under or loose
    if not out:      # no headings, no bullets: the sentences of the posting
        out = [s.strip() for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text or ""))
               if 40 <= len(s.strip()) <= 320 and not BOILERPLATE.search(s)]
    return list(dict.fromkeys(out))[:limit]


# ---------------------------------------------------------------- semantic fit
@dataclass
class Covered:
    requirement: str
    similarity: float           # cosine similarity with the best evidence chunk
    coverage: float             # 0..1, similarity mapped between LOW and HIGH
    source: str = ""            # where that evidence comes from (repo name, "resume", ...)
    title: str = ""
    url: str = ""
    excerpt: str = ""


@dataclass
class SemanticFit:
    score: Optional[float]              # mean coverage over the requirements, None if nothing to compare
    lines: List[Covered] = field(default_factory=list)

    def strongest(self, n: int = 3) -> List[Covered]:
        return sorted(self.lines, key=lambda c: -c.similarity)[:n]

    def weakest(self, n: int = 3) -> List[Covered]:
        return sorted(self.lines, key=lambda c: c.similarity)[:n]


def is_technical(line: str) -> bool:
    """A requirement naming a technology, tool or technical field."""
    from src.resume_builder import COMMON_JD_TERMS, find_terms
    from .feed import TECH
    return bool(TECH.search(line)) or bool(find_terms(line, COMMON_JD_TERMS))


class Evidence:
    """All your indexed evidence chunks and their vectors, held in memory for fast matching."""

    def __init__(self, store, embedder):
        import numpy as np
        self.embedder = embedder
        self.hits, vecs = store.matrix()
        self.vectors = np.asarray(vecs, dtype="float32") if vecs else np.zeros((0, 0), dtype="float32")

    def __len__(self) -> int:
        return len(self.hits)

    def fit(self, requirements: Sequence[str], technical_only: bool = True) -> SemanticFit:
        """How well your evidence covers the requirements. Only technical lines count by
        default, and a JD with few of them scores lower: there is little to match."""
        import numpy as np
        if not len(self):
            return SemanticFit(None)
        reqs = [r for r in requirements if r.strip() and (not technical_only or is_technical(r))]
        if not reqs:
            return SemanticFit(0.0)
        q = np.asarray(self.embedder.embed_queries(reqs), dtype="float32")
        sims = q @ self.vectors.T                      # unit vectors: dot product = cosine
        best = sims.argmax(axis=1)
        lines = []
        for i, r in enumerate(reqs):
            s = float(sims[i, best[i]])
            h = self.hits[int(best[i])]
            excerpt = re.sub(r"\s+", " ", h.text.split("\n", 1)[-1])[:220]
            lines.append(Covered(r, round(s, 3), round(min(1.0, max(0.0, (s - LOW) / (HIGH - LOW))), 3),
                                 h.source, h.title, h.url, excerpt))
        mean = sum(c.coverage for c in lines) / len(lines)
        return SemanticFit(round(mean * min(1.0, len(lines) / FULL_AT), 3), lines)


    def by_source(self, requirements: Sequence[str]) -> Dict[str, float]:
        """0..1 per evidence source (repository, "resume"): how well that source's chunks cover the
        technical requirements. The resume builder uses it to rank projects by meaning, not only
        by shared keywords."""
        import numpy as np
        reqs = [r for r in requirements if r.strip() and is_technical(r)]
        if not reqs or not len(self):
            return {}
        sims = np.asarray(self.embedder.embed_queries(reqs), dtype="float32") @ self.vectors.T
        sources = np.array([h.source for h in self.hits])
        out = {}
        for src in set(sources.tolist()):
            if not src:
                continue
            best = sims[:, sources == src].max(axis=1)            # per requirement, this source's best chunk
            cov = np.clip((best - LOW) / (HIGH - LOW), 0, 1)
            out[src] = round(float(cov.mean()), 3)
        return out


def combined_score(skill_score: float, semantic: Optional[float]) -> float:
    """Skills named in the JD and how well your actual work covers its requirements, half each.
    Without an evidence index the skill score stands alone."""
    if semantic is None:
        return skill_score
    return round(0.5 * skill_score + 0.5 * semantic, 3)


# ---------------------------------------------------------------- AI read of the JD
PROFILE_PROMPT = """Read this job posting and extract only what it states. Never guess: use "" or [] when the
posting does not say. Reply as JSON with these keys:
  "summary": one plain sentence on what the person will actually work on,
  "role_type": "internship" | "full-time" | "contract" | "",
  "must_have": short names of skills/technologies the posting requires,
  "nice_to_have": short names of skills it lists as preferred, a plus or a bonus,
  "requirements": up to 10 requirements, each one short standalone line (e.g. "Build REST APIs in Python"),
  "responsibilities": up to 6 short lines,
  "eligibility": {{"graduation_years": [years as written], "degrees": [], "min_cgpa": "", "other": ""}},
  "stipend": "", "duration": "", "work_mode": "onsite" | "hybrid" | "remote" | "",
  "locations": [], "deadline": "", "interview_process": [rounds as written],
  "red_flags": [anything a student should double-check: fees, unpaid, vague role, mismatched seniority]

Posting:
{text}"""


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9+#]+", " ", (s or "").lower()).strip()


def _in_text(item: str, text_norm: str) -> bool:
    n = _norm(item)
    return bool(n) and (f" {n} " in f" {text_norm} " or n.replace(" ", "") in text_norm.replace(" ", ""))


def _numbers_in_text(value: str, text: str) -> bool:
    nums = re.findall(r"\d[\d,.]*", value or "")
    digits = re.sub(r"[^\d]", "", text)
    return all(re.sub(r"[^\d]", "", n) in digits for n in nums)


def verify_profile(profile: Dict[str, Any], text: str) -> Dict[str, Any]:
    """Keep only what the posting supports. Dropped items are listed under "dropped"."""
    tn = _norm(text)
    out: Dict[str, Any] = {"dropped": []}
    for key in ("summary", "role_type", "work_mode", "duration", "deadline"):
        out[key] = str(profile.get(key) or "").strip()
    for key in ("requirements", "responsibilities", "interview_process", "red_flags", "locations"):
        out[key] = [str(x).strip() for x in profile.get(key) or [] if str(x).strip()][:10]
    for key in ("must_have", "nice_to_have"):
        kept = []
        for s in profile.get(key) or []:
            s = str(s).strip()
            (kept if _in_text(s, tn) else out["dropped"]).append(s)
        out[key] = list(dict.fromkeys(kept))
    stipend = str(profile.get("stipend") or "").strip()
    if stipend and not _numbers_in_text(stipend, text):
        out["dropped"].append(f"stipend {stipend}")
        stipend = ""
    out["stipend"] = stipend
    el = profile.get("eligibility") or {}
    el = el if isinstance(el, dict) else {}
    years = [str(y) for y in el.get("graduation_years") or [] if str(y).strip()]
    out["eligibility"] = {
        "graduation_years": [y for y in years if _numbers_in_text(y, text)],
        "degrees": [str(d) for d in el.get("degrees") or [] if str(d).strip()][:6],
        "min_cgpa": str(el.get("min_cgpa") or "") if _numbers_in_text(str(el.get("min_cgpa") or ""), text) else "",
        "other": str(el.get("other") or "")[:300]}
    out["dropped"] += [f"graduation year {y}" for y in years if not _numbers_in_text(y, text)]
    return out


def understand_jd(text: str, llm) -> Dict[str, Any]:
    """A checked, structured reading of the posting (raises LLMError when no model answers)."""
    raw = llm.json(PROFILE_PROMPT.format(text=text[:12000]))
    return verify_profile(raw if isinstance(raw, dict) else {}, text)
