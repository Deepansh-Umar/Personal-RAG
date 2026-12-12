"""
Retrieval evaluation on hand-labelled questions.

Each question lists the sources (repository names, or "resume") that a good
answer must draw on:

    - q: Describe a project where you used caching to speed things up.
      expect: [ParkEase-V2, URL-shortner]

Metrics
  hit@k     share of questions with at least one expected source in the top k
  recall@k  average share of a question's expected sources found in the top k
  MRR       mean of 1 / rank of the first expected source (0 if none in the top k)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import yaml

from .index import Embedder, VectorStore, search


def load_questions(path: Path) -> List[Dict[str, Any]]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    return [q for q in data if q.get("q") and q.get("expect")]


def evaluate(questions: List[Dict[str, Any]], store: VectorStore, embedder: Embedder, k: int = 6,
             **search_opts: Any) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for item in questions:
        expect = {e.lower() for e in item["expect"]}
        hits = search(item["q"], store, embedder, k=k, **search_opts)
        ranked = []
        for h in hits:                      # distinct sources in rank order
            if h.source.lower() not in ranked:
                ranked.append(h.source.lower())
        found = [s for s in ranked if s in expect]
        first = next((i for i, s in enumerate(ranked, 1) if s in expect), None)
        rows.append({"q": item["q"], "expect": sorted(expect), "got": ranked,
                     "hit": bool(found), "recall": len(found) / len(expect),
                     "rr": 1 / first if first else 0.0})
    n = len(rows) or 1
    return {"k": k, "questions": len(rows),
            "hit": sum(r["hit"] for r in rows) / n,
            "recall": sum(r["recall"] for r in rows) / n,
            "mrr": sum(r["rr"] for r in rows) / n,
            "rows": rows}
