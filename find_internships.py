"""
Find internships in India on companies' own job boards, ranked by fit.

    python find_internships.py                 # check every source, then list the best matches
    python find_internships.py --list          # list from the last check, no network
    python find_internships.py --entry         # include entry-level / new-grad roles
    python find_internships.py --city Hyderabad --min-match 0.4
    python find_internships.py --search "machine learning"   # words in title, company, skills or text
    python find_internships.py --sort posted   # newest postings first (or: match, found)
    python find_internships.py --force         # also re-read Workday sites read in the last day
    python find_internships.py --sources       # show the companies being checked

Sources start from examples/job_sources.yaml and live in data/applications.db. Company boards
that a curated list (DebugWithShubham) links to are added automatically. With the search index
built (Load my data in the app), postings are also matched by meaning against your work.
"""

import argparse
import io
import sys
from pathlib import Path

if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.jobs.feed import Feed  # noqa: E402
from src.resume_builder import DEFAULT_EVIDENCE, DEFAULT_PORTFOLIO_DB, candidate_vocabulary, load_evidence  # noqa: E402

DB = ROOT / "data" / "applications.db"
SEED = ROOT / "examples" / "job_sources.yaml"


def vocabulary() -> dict:
    db = DEFAULT_PORTFOLIO_DB if DEFAULT_PORTFOLIO_DB.exists() else None
    return candidate_vocabulary(load_evidence(DEFAULT_EVIDENCE, db))


def deepen(feed: Feed) -> None:
    """Match new postings by meaning against the search index, when there is one."""
    try:
        from src.answers.index import LocalEmbedder
        from src.answers.pipeline import open_store
        from src.jobs.understand import Evidence
        ev = Evidence(open_store(), LocalEmbedder())
    except Exception as e:           # no index or no embedding model: skills-only scores
        print(f"(matching by skills only: {e})")
        return
    if len(ev):
        feed.deepen(ev)
    else:
        print("(no search index yet: run Load my data in the app to also match by meaning)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list only; do not check the sources")
    ap.add_argument("--entry", action="store_true", help="include entry-level and new-grad roles")
    ap.add_argument("--all-roles", action="store_true", help="include non-tech roles (HR, legal, content...)")
    ap.add_argument("--city", help="only this city (e.g. Bengaluru, Hyderabad, Pune)")
    ap.add_argument("--min-match", type=float, default=0.0)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--search", default="", help="only postings containing all these words")
    ap.add_argument("--sort", choices=["match", "posted", "found"], default="match",
                    help="best match, newest posting date, or most recently found")
    ap.add_argument("--force", action="store_true", help="read every source, even ones checked recently")
    ap.add_argument("--sources", action="store_true", help="show the companies being checked")
    args = ap.parse_args()

    feed = Feed(DB)
    if feed.seed(SEED):
        print(f"Added the starter companies from {SEED.relative_to(ROOT)}")
    if args.sources:
        for s in feed.sources():
            state = "off" if not s["enabled"] else ("ERROR " + s["last_error"] if s["last_error"] else "ok")
            print(f"{s['company'][:24]:<24} {s['kind']:<16} {s['india_count'] or 0:>4} India roles  {state}")
        return 0
    if not args.list:
        t = feed.refresh(vocabulary(), force=args.force)
        print(f"\n{t['new']} new, {t['open']} open, {t['closed']} closed, {t['failed']} sources failed, "
              f"{t['discovered']} company boards discovered, {t['later']} asked us to slow down (read next time)\n")
        deepen(feed)
        feed.verify()                # postings from lists that keep closed jobs: are they still open?

    kinds = ("internship", "entry") if args.entry else ("internship",)
    words = args.search.lower().split()
    rows = [p for p in feed.postings(kinds, tech_only=not args.all_roles, sort=args.sort) if p["score"] >= args.min_match
            and (not args.city or args.city.lower() in [c.lower() for c in p["cities"]])
            and all(w in " ".join([p["title"], p["company"], p["location"], " ".join(p["matched"]),
                                   p["description"] or ""]).lower() for w in words)]
    if not rows:
        print("Nothing matches right now. Internships open in waves: check again in a few days, "
              "or add companies with --sources / in the app.")
    for p in rows[:args.top]:
        where = ", ".join(p["cities"]) or p["location"]
        flag = "  ⚠ " + "; ".join(p["scam"]) if p["scam"] else ""
        via = f"  [via {p['extra']['via']}]" if p["extra"].get("via") else ""
        posted = f"  posted {p['posted_at']}" if p["posted_at"] else ""
        print(f"{p['score']:.0%}  {p['title']} at {p['company']} ({where}){posted}{via}{flag}\n     {p['url']}")
    feed.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
