"""
Make a one-page LaTeX/PDF resume tailored to a job description.

    python main.py --jd path/to/jd.txt            # keyword-based tailoring only
    python main.py --jd jd.txt --llm              # also reword bullets with local Ollama
    python main.py --jd jd.txt --llm --model granite3.3:8b
    type jd.txt | python main.py                  # JD on stdin

Your details come from data/career_evidence.yaml (gitignored).
"""

import argparse
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.portfolio.llm import load_env
from src.resume_builder import DEFAULT_EVIDENCE, DEFAULT_PORTFOLIO_DB, ROOT, TEMPLATES, build_resume


def main() -> int:
    ap = argparse.ArgumentParser(description="JD in, tailored one-page PDF resume out.")
    ap.add_argument("--jd", type=Path, help="text file with the job description (default: stdin)")
    ap.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE, help="your career evidence YAML")
    ap.add_argument("--out", type=Path, default=ROOT / "output", help="output folder")
    ap.add_argument("--llm", action="store_true", help="reword bullets with an LLM (checked: no new facts)")
    ap.add_argument("--provider", choices=["ollama", "gemini", "openai", "anthropic"],
                    help="LLM for --llm (default: the first key in .env, else local Ollama)")
    ap.add_argument("--model", help="model name for the chosen provider")
    ap.add_argument("--template", choices=["classic", "jake"], default="classic", help="resume style")
    ap.add_argument("--extras", default="auto",
                    choices=["auto", "none", "certifications", "achievements", "both"],
                    help="closing sections: decided from the job by default")
    ap.add_argument("--no-github", action="store_true", help="ignore data/portfolio.db (GitHub analysis)")
    ap.add_argument("--tex-only", action="store_true", help="write the .tex but do not compile")
    args = ap.parse_args()
    load_env(ROOT / ".env")

    if args.jd:
        jd_text = args.jd.read_text(encoding="utf-8")
    elif not sys.stdin.isatty():
        jd_text = sys.stdin.read()
    else:
        ap.error("give --jd FILE or pipe the job description on stdin")
    if len(jd_text.strip()) < 30:
        ap.error("the job description looks empty")

    try:
        r = build_resume(jd_text, out_dir=args.out, evidence_path=args.evidence,
                         use_llm=args.llm, model=args.model, provider=args.provider, compile_it=not args.tex_only,
                         progress=lambda msg: print("  ... " + msg, flush=True),
                         portfolio_db=None if args.no_github else DEFAULT_PORTFOLIO_DB,
                         template_path=TEMPLATES[args.template], extras_mode=args.extras)
    except FileNotFoundError as e:
        print(e)
        return 1

    print(f"Role:      {r.jd.title}" + (f" @ {r.jd.company}" if r.jd.company else ""))
    print(f"Matched:   {', '.join(sorted(r.jd.matched)) or '(none)'}")
    if r.jd.gaps:
        print(f"Not on your resume (JD asks for): {', '.join(r.jd.gaps)}")
    print(f"Projects:  {', '.join(r.projects)}")
    print(f"Closing:   {', '.join(r.sections) or '(none)'}")
    if args.llm:
        print(f"Rewrites:  {r.rewrites_accepted} accepted, {r.rewrites_rejected} rejected by guardrails")
    for line in r.log:
        print("  - " + line)
    print(f"\nLaTeX:     {r.tex_path}")
    if r.pdf_path:
        print(f"PDF:       {r.pdf_path}  ({r.pages} page{'s' if r.pages != 1 else ''})")
        return 0
    return 0 if args.tex_only else 2


if __name__ == "__main__":
    sys.exit(main())
