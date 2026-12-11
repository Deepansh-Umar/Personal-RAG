"""Readable Markdown view of the portfolio DB, for reviewing what the analyzer found."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from .store import now


def _share(p: Dict[str, Any]) -> str:
    if p.get("contributors", 0) > 1 and p.get("commit_share") is not None:
        return f"team ({round(p['commit_share'] * 100)}% yours, {p['contributors']} people)"
    return "solo"


def write_report(projects: List[Dict[str, Any]], user: str, path: Path) -> Path:
    included = [p for p in projects if p["include"]]
    skill_count: Counter = Counter()
    for p in projects:
        if p["include"]:
            for t, info in p["tech"].items():
                if info["status"] == "confirmed":
                    skill_count[t] += 1

    L = [f"# Portfolio analysis: {user}", "",
         f"_Generated {now()} from {len(projects)} public repositories. "
         "Facts come from a static scan; summaries and bullets from an LLM, then fact-checked._", "",
         "**How to read this:** a technology is *confirmed* when the code imports it or a config "
         "file uses it, *declared* when it is only in a dependency list. A bullet marked ⚠ failed a "
         "fact check (a number or technology that is not in the repo) and is never put on a resume.", "",
         "To change what goes on resumes: `python analyze_github.py --include REPO`, "
         "`--exclude REPO`, `--rename REPO \"Title\"`.", "",
         "## Overview", "",
         "| Repo | Project | Kind | Category | Resume | Owner | Lines |",
         "|---|---|---|---|---|---|---|"]
    for p in projects:
        flag = "✅" if p["include"] else ("—" if p["analyzed"] else "not analysed")
        if p.get("cur_include") is not None:
            flag += " (you)"
        L.append(f"| [{p['name']}]({p['url']}) | {p['display_title']} | {p.get('project_kind') or ''} "
                 f"| {p.get('category') or ''} | {flag} | {_share(p)} | {p['loc']:,} |")

    L += ["", "## Skills across resume projects", "",
          "Confirmed technologies, with how many resume-worthy projects use each:", ""]
    L.append(", ".join(f"{t} ({n})" for t, n in skill_count.most_common()) or "_none yet_")

    for heading, group in (("Resume projects", included),
                           ("Other repositories", [p for p in projects if not p["include"]])):
        L += ["", f"## {heading}", ""]
        for p in group:
            L += [f"### {p['display_title']}  ", f"[{p['name']}]({p['url']})"
                  + (f" · [live]({p['homepage']})" if p.get("homepage") else "")
                  + f" · {_share(p)} · {p['loc']:,} lines · last push {str(p.get('pushed_at') or '')[:10]}", ""]
            if p.get("is_fork"):
                L.append("_Fork of another repository._\n")
            if not p["analyzed"]:
                L.append("_Not analysed yet._\n")
            else:
                L.append(p.get("summary") or "")
                L.append("")
                L.append(f"**Kind:** {p.get('project_kind')} · **Category:** {p.get('category')} · "
                         f"**Complexity:** {p.get('complexity')} · **Resume-worthy:** "
                         f"{'yes' if p.get('resume_worthy') else 'no'}: {p.get('worthy_reason') or ''}")
                L.append("")
                if p["features"]:
                    L.append("**Features:** " + "; ".join(p["features"]))
                if p["techniques"]:
                    L.append("**Techniques:** " + "; ".join(p["techniques"]))
            conf = [t for t, i in p["tech"].items() if i["status"] == "confirmed"]
            decl = [t for t, i in p["tech"].items() if i["status"] == "declared"]
            if conf:
                L.append("**Tech (confirmed):** " + ", ".join(conf))
            if decl:
                L.append("**Tech (declared only):** " + ", ".join(decl))
            if p["signals"]:
                L.append("**Signals:** " + ", ".join(p["signals"]))
            if p["bullets"]:
                L.append("")
                for b in p["bullets"]:
                    L.append(f"- {b['text']}" if b["verified"] else f"- ⚠ {b['text']}  \n  _({b['issues']})_")
            if p.get("cur_note"):
                L.append(f"\n_Your note: {p['cur_note']}_")
            L.append(f"\n<sub>analysed by {p.get('model') or '-'}</sub>\n")

    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path
