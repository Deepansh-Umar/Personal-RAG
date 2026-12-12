"""
Questions whose answer is a personal fact, not something to write: notice period,
salary, start date, visa status... An LLM must never guess these, so they are
answered from data/application_facts.yaml, which the candidate fills in once.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

# checked in order: the first match wins, so more specific facts come first
FACTS: List[Tuple[str, str, List[str]]] = [
    ("current_salary", "Current salary / stipend",
     [r"\bcurrent (salary|ctc|stipend|compensation|pay)\b"]),
    ("expected_salary", "Expected salary / stipend",
     [r"\b(expected|desired|expectation)\b.*\b(salary|ctc|stipend|compensation|pay)\b",
      r"\b(salary|ctc|stipend|compensation|pay)\b.*\bexpect", r"\bstipend\b", r"\bctc\b"]),
    ("notice_period", "Notice period", [r"\bnotice period\b", r"\bserving notice\b"]),
    ("start_date", "Earliest start date",
     [r"\bstart(ing)? date\b", r"\bwhen can you (start|join)\b", r"\bjoining date\b",
      r"\b(earliest|soonest)\b.*\b(start|join)\b", r"\bavailab(le|ility) to (start|join)\b",
      r"\bwhen (are|would) you (be )?available\b"]),
    ("internship_duration", "Available duration",
     [r"\b(how long|duration|how many months)\b.*\b(intern|available|commit)", r"\binternship duration\b"]),
    ("graduation", "Graduation / expected graduation",
     [r"\b(graduation|passing out|pass-out) (year|date)\b", r"\bexpected (graduation|to graduate)\b",
      r"\bwhen (do|will) you graduate\b"]),
    ("work_authorization", "Work authorisation / visa",
     [r"\bvisa\b", r"\bsponsorship\b", r"\bwork authori[sz]ation\b", r"\bauthori[sz]ed to work\b",
      r"\bright to work\b"]),
    ("relocation", "Relocation", [r"\breloca"]),
    ("work_mode", "Remote / hybrid / on-site",
     [r"\b(open to|comfortable with|prefer|willing to)\b.*\b(remote|hybrid|on-?site|in-office|work from office)\b",
      r"\bwork (mode|arrangement)\b"]),
    ("location", "Current location", [r"\bwhere are you (based|located)\b", r"\bcurrent (city|location)\b"]),
    ("years_experience", "Years of experience", [r"\byears of (professional |work |relevant )?experience\b"]),
]

_COMPILED = [(key, label, [re.compile(p, re.I) for p in pats]) for key, label, pats in FACTS]


def match_fact(question: str) -> Optional[Tuple[str, str]]:
    """(key, label) of the fact this question asks for, or None."""
    for key, label, pats in _COMPILED:
        if any(p.search(question) for p in pats):
            return key, label
    return None


def load_facts(path: Path) -> Dict[str, str]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}
    return {k: str(v).strip() for k, v in data.items() if v not in (None, "")}
