"""
Answer job-application questions from your own evidence.

    python ask.py --index                          # (re)build the search index
    python ask.py "Tell us about a project you are proud of"
    python ask.py "Why are you a fit?" --jd job.txt --length short
    python ask.py --search "caching"               # show retrieved evidence, no LLM
    python ask.py --eval eval/questions.yaml       # retrieval quality on labelled questions

Personal facts (notice period, salary, start date, visa...) are answered from
data/application_facts.yaml and never generated; see examples/application_facts.example.yaml.
"""

import argparse
import io
import sys
from pathlib import Path

if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.answers.answer import LENGTHS, answer_question  # noqa: E402
from src.answers.evaluate import evaluate, load_questions  # noqa: E402
from src.answers.index import LocalEmbedder, search  # noqa: E402
from src.answers.pipeline import FACTS, confirmed_tech, open_store, rebuild_index  # noqa: E402
from src.portfolio.llm import LLMError, get_llm, load_env  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?")
    ap.add_argument("--index", action="store_true", help="rebuild the search index")
    ap.add_argument("--search", metavar="QUERY", help="show the evidence retrieved for QUERY")
    ap.add_argument("--eval", metavar="YAML", help="evaluate retrieval on labelled questions")
    ap.add_argument("--compare", action="store_true",
                    help="with --eval: compare retrieval variants in one table")
    ap.add_argument("--jd", help="job description file, to tailor the answer")
    ap.add_argument("--length", choices=list(LENGTHS), default="medium")
    ap.add_argument("-k", type=int, default=6, help="chunks to retrieve")
    ap.add_argument("--provider", choices=["ollama", "gemini", "openai", "anthropic"])
    ap.add_argument("--model")
    args = ap.parse_args()
    load_env(ROOT / ".env")

    if args.index:
        rebuild_index(print)
        return 0

    embedder, store = LocalEmbedder(), open_store()
    if store.count() == 0:
        print("The index is empty. Run: python ask.py --index")
        return 1

    if args.search:
        for h in search(args.search, store, embedder, k=args.k):
            print(f"{h.score:.3f}  {h.source} / {h.kind} {h.path}\n       {h.text[:160].replace(chr(10), ' ')}")
        return 0

    if args.eval and args.compare:
        qs = load_questions(Path(args.eval))
        print(f"{len(qs)} questions, k={args.k}\n")
        print("| Retrieval | hit@k | recall@k | MRR |\n|---|---|---|---|")
        for label, opts in [("vector only", {"mode": "vector", "per_source": 3}),
                            ("vector, max 2 chunks per repo", {"mode": "vector", "per_source": 2}),
                            ("hybrid (vector + BM25, RRF), max 3 per repo", {"mode": "hybrid", "per_source": 3}),
                            ("hybrid (vector + BM25, RRF), max 2 per repo", {"mode": "hybrid", "per_source": 2})]:
            r = evaluate(qs, store, embedder, k=args.k, **opts)
            print(f"| {label} | {r['hit']:.2f} | {r['recall']:.2f} | {r['mrr']:.2f} |")
        return 0

    if args.eval:
        r = evaluate(load_questions(Path(args.eval)), store, embedder, k=args.k)
        for row in r["rows"]:
            mark = "ok  " if row["hit"] else "MISS"
            print(f"{mark} recall {row['recall']:.2f}  {row['q'][:70]}\n      expected {row['expect']}  got {row['got'][:5]}")
        print(f"\n{r['questions']} questions, k={r['k']}:  hit@k {r['hit']:.2f}   "
              f"recall@k {r['recall']:.2f}   MRR {r['mrr']:.2f}")
        return 0

    if not args.question:
        ap.error("give a question, or --index / --search / --eval")
    try:
        llm = get_llm(args.provider, args.model)
    except LLMError as e:
        print(f"No LLM available ({e}); showing the evidence only.")
        llm = None
    job = Path(args.jd).read_text(encoding="utf-8") if args.jd else ""
    a = answer_question(args.question, store, embedder, llm, facts_path=FACTS, job_text=job,
                        length=args.length, k=args.k, confirmed_tech=confirmed_tech())
    if a.text:
        print(a.text)
    if a.missing:
        print(f"\n[missing] {a.missing}")
    for w in a.warnings:
        print(f"[check] {w}")
    if a.sources or a.retrieved:
        print("\nSources:")
        for h in a.sources or a.retrieved:
            print(f"  - {h.title} ({h.kind}{', ' + h.path if h.path else ''})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
