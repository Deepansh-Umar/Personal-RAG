"""
Draft an answer to an application-form question from retrieved evidence.

    question -> personal fact?  yes -> answer from application_facts.yaml (no LLM)
                                no  -> retrieve chunks -> LLM drafts from numbered sources
                                       -> checks: cited sources exist, every number in the
                                          answer appears in a cited source, length

The LLM is told to say what is missing rather than fill gaps, and the checks
flag anything it states that the cited sources do not contain.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Set

from src.portfolio.analyze import KNOWN_TECH, _mentions
from src.portfolio.llm import LLM

from .facts import load_facts, match_fact
from .index import Embedder, Hit, VectorStore, search

LENGTHS = {"short": 60, "medium": 120, "long": 200}

SYSTEM = """You help a candidate fill in job-application forms. You write the answer they will paste, in the first person, as them.

Rules:
- Use ONLY facts found in the numbered sources. Never invent projects, employers, numbers, tools, results or dates.
- Prefer concrete details from the sources (what was built, with which tools, what it did) over generic claims.
- If the sources do not support a good answer, write the best honest answer they allow and set "insufficient" to true, saying in "missing" what the candidate should add.
- Do not put citation markers like [1] in the answer text; list the source numbers you used in "sources".
- Plain text only: no markdown, no headings, no bullet symbols unless the question asks for a list.
- Answer in JSON only."""

PROMPT = """Question from the application form:
{question}
{job}
Target length: about {words} words (stay under {limit}).

Sources:
{sources}

Reply with JSON:
{{"answer": "...", "sources": [numbers of the sources you used], "insufficient": true|false, "missing": "what evidence is missing, or empty"}}"""

_NUM = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?\+?%?")


@dataclass
class Answer:
    text: str
    kind: str                      # fact | missing_fact | rag | no_index
    sources: List[Hit] = field(default_factory=list)
    retrieved: List[Hit] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    missing: str = ""
    fact_key: str = ""


def _numbers(text: str) -> set:
    return {n.rstrip("+%").replace(",", "") for n in _NUM.findall(text)}


def _is_confirmed(tech: str, confirmed: Set[str]) -> bool:
    t = tech.lower()
    # "Hugging Face" is backed by a confirmed "Hugging Face Transformers", and the reverse
    return any(c == t or c.startswith(t + " ") or t.startswith(c + " ") for c in confirmed)


def check_answer(text: str, cited: List[Hit], question: str, job_text: str, limit: int,
                 confirmed_tech: Optional[Set[str]] = None) -> List[str]:
    """Problems a reader should know about before pasting the answer."""
    warnings = []
    if confirmed_tech is not None:
        confirmed = {c.lower() for c in confirmed_tech}
        unbacked = [t for t in _mentions(text, KNOWN_TECH) if not _is_confirmed(t, confirmed)
                    and t.lower() not in (question + " " + job_text).lower()]
        if unbacked:
            warnings.append("Not used in your public code: " + ", ".join(sorted(set(unbacked)))
                            + ". Keep it only if you can back it up in an interview.")
    if not cited and text:
        warnings.append("The answer cites no sources.")
    known = _numbers(" ".join(h.text for h in cited) + " " + question + " " + job_text)
    unsupported = sorted(n for n in _numbers(text) if n not in known)
    if unsupported:
        warnings.append("Numbers not found in the cited sources: " + ", ".join(unsupported)
                        + ". Check them before pasting.")
    words = len(text.split())
    if words > limit:
        warnings.append(f"{words} words; the target was under {limit}.")
    return warnings


def answer_question(question: str, store: VectorStore, embedder: Embedder, llm: Optional[LLM],
                    facts_path: Optional[Path] = None, job_text: str = "", length: str = "medium",
                    k: int = 6, confirmed_tech: Optional[Set[str]] = None) -> Answer:
    question = question.strip()
    fact = match_fact(question)
    if fact and facts_path is not None:
        key, label = fact
        value = load_facts(facts_path).get(key)
        if value:
            return Answer(text=value, kind="fact", fact_key=key)
        return Answer(text="", kind="missing_fact", fact_key=key,
                      missing=f"This asks for a personal fact ({label}). Add `{key}:` to "
                              f"{facts_path.name}; it is never guessed.")

    if store.count() == 0:
        return Answer(text="", kind="no_index", missing="Nothing is indexed yet: load your data first.")

    query = question if not job_text else f"{question}\n(Role: {job_text[:300]})"
    hits = search(query, store, embedder, k=k)
    if llm is None:
        return Answer(text="", kind="rag", retrieved=hits,
                      missing="No LLM configured: the evidence below is what an answer would use.")

    words = LENGTHS.get(length, LENGTHS["medium"])
    limit = int(words * 1.3)
    job = f"\nThe job they are applying for:\n{job_text[:1500]}\n" if job_text.strip() else ""
    sources = "\n\n".join(
        f"[{i}] {h.title} ({h.kind}{', ' + h.path if h.path else ''})\n{h.text}" for i, h in enumerate(hits, 1))
    data = llm.json(PROMPT.format(question=question, job=job, words=words, limit=limit, sources=sources),
                    system=SYSTEM)

    text = re.sub(r"\s*\[\d+(?:,\s*\d+)*\]", "", str(data.get("answer", ""))).strip()
    used = []
    for n in data.get("sources") or []:
        try:
            i = int(n)
        except (TypeError, ValueError):
            continue
        if 1 <= i <= len(hits) and hits[i - 1] not in used:
            used.append(hits[i - 1])
    ans = Answer(text=text, kind="rag", sources=used, retrieved=hits,
                 missing=str(data.get("missing") or "").strip() if data.get("insufficient") else "")
    ans.warnings = check_answer(text, used, question, job_text, limit, confirmed_tech)
    if data.get("insufficient"):
        ans.warnings.insert(0, "Your evidence only partly covers this question.")
    return ans
