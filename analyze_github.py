"""
Analyse a GitHub user's public repositories into a portfolio database.

    python analyze_github.py                         # user from data/career_evidence.yaml
    python analyze_github.py --user octocat
    python analyze_github.py --provider gemini       # uses GEMINI_API_KEY
    python analyze_github.py --provider ollama --model granite3.3:8b
    python analyze_github.py --only ParkEase-V2,URL-shortner --force
    python analyze_github.py --scan-only             # facts only, no LLM
    python analyze_github.py --include REPO | --exclude REPO | --rename REPO "Title"

Writes data/portfolio.db (all facts and analyses), data/portfolio.md (a
readable report) and data/skills.yaml (your skills tree).
API keys go in .env (see .env.example). Repos are only re-analysed when their code, the model or the
prompt changed.
"""

import argparse
import json
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import yaml

from src.portfolio import analyze as an
from src.portfolio.github import GitHubError, commit_share, list_repos, sync_clone, username_from
from src.portfolio.llm import LLMError, QuotaExhausted, get_llm, load_env
from src.portfolio.report import write_report
from src.portfolio.skills import write_skills
from src.portfolio.scan import scan_repo
from src.portfolio.store import PortfolioDB

DB_PATH = ROOT / "data" / "portfolio.db"
REPORT_PATH = ROOT / "data" / "portfolio.md"
SKILLS_PATH = ROOT / "data" / "skills.yaml"
CLONES = ROOT / "cloned_repos"


def evidence() -> dict:
    try:
        return yaml.safe_load((ROOT / "data" / "career_evidence.yaml").read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def default_user() -> str:
    try:
        ev = yaml.safe_load((ROOT / "data" / "career_evidence.yaml").read_text(encoding="utf-8"))
        return username_from(ev["profile"]["github"])
    except Exception:
        return ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", help="GitHub username or profile URL")
    ap.add_argument("--provider", choices=["ollama", "gemini", "openai", "anthropic"])
    ap.add_argument("--model")
    ap.add_argument("--api-key", help="LLM key (default: from the environment); never stored")
    ap.add_argument("--only", help="comma-separated repo names")
    ap.add_argument("--force", action="store_true", help="re-analyse even if nothing changed")
    ap.add_argument("--scan-only", action="store_true", help="skip the LLM step")
    ap.add_argument("--no-sync", action="store_true", help="use existing local clones, no git fetch")
    ap.add_argument("--include-forks", action="store_true")
    ap.add_argument("--recheck", action="store_true",
                    help="re-run the fact checks on stored LLM answers (no LLM calls)")
    ap.add_argument("--include", metavar="REPO")
    ap.add_argument("--exclude", metavar="REPO")
    ap.add_argument("--reset", metavar="REPO", help="drop your include/exclude for REPO")
    ap.add_argument("--rename", nargs=2, metavar=("REPO", "TITLE"))
    ap.add_argument("--note", nargs=2, metavar=("REPO", "TEXT"))
    args = ap.parse_args()

    load_env(ROOT / ".env")          # API keys live there, never in code or chat
    db = PortfolioDB(DB_PATH)

    def save_views():
        projects = db.projects()
        write_report(projects, user or "user", REPORT_PATH)
        write_skills(projects, SKILLS_PATH, evidence().get("self_reported_skills"))
    user = username_from(args.user) if args.user else default_user()

    # curation commands only touch the DB and the report
    if args.include or args.exclude or args.reset or args.rename or args.note:
        if args.include:
            db.set_curation(args.include, include=1)
        if args.exclude:
            db.set_curation(args.exclude, include=0)
        if args.reset:
            db.set_curation(args.reset, include=None)
        if args.rename:
            db.set_curation(args.rename[0], title=args.rename[1])
        if args.note:
            db.set_curation(args.note[0], note=args.note[1])
        save_views()
        print(f"Updated. Report: {REPORT_PATH}")
        return 0

    if args.recheck:
        n = 0
        for p in db.projects():
            raw = db.con.execute("SELECT raw, head_sha, model, prompt_version FROM analyses WHERE repo=?",
                                 (p["name"],)).fetchone()
            dest = CLONES / p["name"]
            if not raw or not (dest / ".git").exists():
                continue
            meta = {"name": p["name"], "description": p["description"], "fork": bool(p["is_fork"])}
            analysis, bullets = an.check(json.loads(raw["raw"]), meta, scan_repo(dest))
            db.save_analysis(p["name"], raw["head_sha"], raw["model"], raw["prompt_version"], analysis, bullets)
            n += 1
        save_views()
        print(f"Re-checked {n} stored analyses. Report: {REPORT_PATH}")
        return 0

    if not user:
        ap.error("give --user (no GitHub link found in data/career_evidence.yaml)")

    llm = None
    if not args.scan_only:
        try:
            llm = get_llm(args.provider, args.model, args.api_key)
            print(f"LLM: {llm.label}")
        except LLMError as e:
            print(f"LLM unavailable ({e}). Running the static scan only.")

    try:
        repos = list_repos(user)
    except GitHubError as e:
        print(e)
        return 1
    only = {r.strip().lower() for r in args.only.split(",")} if args.only else None
    repos = [r for r in repos if (not only or r["name"].lower() in only)]
    print(f"{user}: {len(repos)} repositories\n")

    failures = 0
    rate_note = False
    for i, meta in enumerate(sorted(repos, key=lambda r: r["pushed_at"] or "", reverse=True), 1):
        name = meta["name"]
        tag = f"[{i}/{len(repos)}] {name}"
        dest = CLONES / name
        try:
            if args.no_sync and (dest / ".git").exists():
                from src.portfolio.github import _git
                sha, how = _git("rev-parse", "HEAD", cwd=dest).stdout.strip(), "local"
            else:
                sha, how = sync_clone(meta["clone_url"], dest)
        except GitHubError as e:
            print(f"{tag}: {e}")
            failures += 1
            continue
        # commit shares rarely change: reuse the stored one for unchanged repos, and
        # fall back to it if GitHub's hourly limit is hit
        stored = db.stored_share(name)
        if stored and stored[0] == sha and stored[2]:
            share, contributors = stored[1], stored[2]
        else:
            try:
                share, contributors = commit_share(meta["full_name"], user)
            except GitHubError as e:
                share, contributors = (stored[1], stored[2]) if stored else (None, 0)
                if not rate_note:
                    print(f"    ({e} Using stored commit shares.)")
                    rate_note = True

        scan = scan_repo(dest)
        db.upsert_repo(meta, scan, sha, share, contributors)
        line = f"{tag}: {how}, {scan['loc']:,} lines, {len(scan['tech'])} tech"

        skip_llm = (meta.get("fork") and not args.include_forks) or \
                   meta["name"].lower() == user.lower()          # the profile README repo
        if llm and not skip_llm and (args.force or db.needs_analysis(name, sha, llm.label, an.PROMPT_VERSION)):
            print(line + ", analysing...", flush=True)
            t = time.time()
            try:
                analysis, bullets = an.analyze(llm, meta, scan, share, contributors)
            except QuotaExhausted as e:
                print(f"    {e}")
                failures += 1
                break
            except LLMError as e:
                print(f"    LLM failed: {e}")
                failures += 1
                continue
            db.save_analysis(name, sha, llm.label, an.PROMPT_VERSION, analysis, bullets)
            ok = sum(b["verified"] for b in bullets)
            print(f"    {analysis['project_kind']}, {'resume-worthy' if analysis['resume_worthy'] else 'not for resume'}, "
                  f"{ok}/{len(bullets)} bullets verified ({time.time() - t:.0f}s)")
            save_views()   # keep the report and skills tree current during long runs
        else:
            print(line + (", fork (skipped)" if meta.get("fork") else ", up to date" if llm else ""))

    save_views()
    print(f"\nDatabase: {DB_PATH}\nReport:   {REPORT_PATH}\nSkills:   {SKILLS_PATH}")
    if failures:
        print(f"{failures} repositories failed; run again to retry them.")
    db.close()
    return 0 if not failures else 2


if __name__ == "__main__":
    sys.exit(main())
