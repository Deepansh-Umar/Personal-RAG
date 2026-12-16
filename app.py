"""Tailored resumes and grounded answers to application questions.

    streamlit run app.py

Uses your details from data/career_evidence.yaml, the GitHub analysis in
data/portfolio.db (see analyze_github.py) and the search index in data/vectors.
"""

import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Literal

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.answers.answer import LENGTHS, answer_question  # noqa: E402
from src.answers.index import LocalEmbedder  # noqa: E402
from src.answers.pipeline import (  # noqa: E402
    FACTS, LOAD_LOCK, confirmed_tech, index_status, open_store, rebuild_index, refresh_github,
)
from src.jd_import import SUPPORTED, JDImportError, extract_text  # noqa: E402
from src.jobs.boards import CURATED, DWS_PAGE, detect_source  # noqa: E402
from src.jobs.feed import FORM_LINK, MAIN_CITIES, SKILL_ADVICE, Feed, scam_signals  # noqa: E402
from src.jobs.understand import Evidence, requirement_lines, understand_jd  # noqa: E402
from src.jobs.fetch import JobFetchError, fetch_job  # noqa: E402
from src.jobs.tracker import STATUSES, Tracker  # noqa: E402
from src.portfolio.llm import LLMError, get_llm, load_env  # noqa: E402
from src.resume_builder import (  # noqa: E402
    DEFAULT_EVIDENCE, DEFAULT_PORTFOLIO_DB, TEMPLATES, build_resume, candidate_vocabulary, find_compiler,
    LINK_WARNING, role_family,
    load_evidence,
)

load_env(ROOT / ".env")

st.set_page_config(page_title="Application assistant", page_icon=":material/description:", layout="wide")

TEMPLATE_LABELS = {"classic": "Classic", "jake": "Compact"}
EXTRAS_LABELS = {"auto": "Decide from the job", "certifications": "Certifications",
                 "achievements": "Coding achievements", "both": "Both", "none": "None"}
LENGTH_LABELS = {k: f"{k.capitalize()} (~{v} words)" for k, v in LENGTHS.items()}

st.session_state.setdefault("result", None)
st.session_state.setdefault("answer", None)
st.session_state.setdefault("import_note", None)
st.session_state.setdefault("job", None)          # posting details when the JD came from a link or file
TRACKER_DB = ROOT / "data" / "applications.db"
SOURCES_SEED = ROOT / "examples" / "job_sources.yaml"
EMPLOYER_BOARDS = {"greenhouse", "lever", "ashby", "smartrecruiters", "workday", "sitemap", "employer"}
SORT_LABELS = {"match": "Best match", "posted": "Newest posted", "found": "Recently found"}
STATUS_LABELS = {"saved": "Saved", "applied": "Applied", "interviewing": "Interviewing",
                 "offer": "Offer", "rejected": "Rejected", "withdrawn": "Withdrawn"}


@st.cache_resource(show_spinner="Loading the embedding model…")
def embedder() -> LocalEmbedder:
    e = LocalEmbedder()
    _ = e.model           # load once per server, not on the first question
    return e


@st.cache_resource
def store():
    return open_store()


@st.cache_resource
def tracker() -> Tracker:
    return Tracker(TRACKER_DB)


@st.cache_resource
def feed() -> Feed:
    f = Feed(TRACKER_DB)
    f.seed(SOURCES_SEED)          # starter companies, only into an empty source list
    return f


@st.cache_resource(show_spinner="Loading your evidence…")
def evidence():
    """Your indexed evidence as vectors, for semantic matching (None before Load my data)."""
    try:
        ev = Evidence(store(), embedder())
    except Exception:          # no index yet, or the store cannot be opened
        return None
    return ev if len(ev) else None


def jd_profile(text: str) -> dict:
    """The checked AI reading of a JD; raises LLMError when no model is set up."""
    return understand_jd(text, get_llm())


def my_vocabulary() -> dict:
    db = DEFAULT_PORTFOLIO_DB if DEFAULT_PORTFOLIO_DB.exists() else None
    return candidate_vocabulary(load_evidence(DEFAULT_EVIDENCE, db))


def generate(jd_text: str, job: dict, template: str = "classic", extras: str = "auto",
             use_github: bool = True, profile: dict | None = None) -> dict:
    """Build the resume and keep everything the page and the tracker need.
    profile: the checked AI reading of the JD, when there is one."""
    out_dir = Path(tempfile.mkdtemp(prefix="resume_"))
    profile = profile or {}
    ev = evidence()
    reqs = (profile.get("requirements") or []) + (profile.get("responsibilities") or []) \
        or requirement_lines(jd_text)
    relevance = ev.by_source(reqs) if ev else None
    r = build_resume(jd_text, out_dir=out_dir, template_path=TEMPLATES[template], extras_mode=extras,
                     portfolio_db=DEFAULT_PORTFOLIO_DB if use_github and DEFAULT_PORTFOLIO_DB.exists() else None,
                     jd_skills=(profile.get("must_have") or []) + (profile.get("nice_to_have") or []),
                     relevance=relevance)
    res = {
        "pdf": r.pdf_path.read_bytes() if r.pdf_path else None,
        "tex": r.tex_path.read_text(encoding="utf-8"),
        "name": r.tex_path.stem, "pages": r.pages,
        "title": r.jd.title, "company": r.jd.company,
        "matched": sorted(r.jd.matched), "gaps": r.jd.gaps,
        "projects": r.projects, "sections": r.sections, "log": r.log,
        "pdf_path": str(r.pdf_path) if r.pdf_path else None, "tex_path": str(r.tex_path),
        "jd_text": jd_text, "job": job, "app_id": None, "profile": profile,
        # postings from an employer's own board are genuine; anything else gets checked
        "scam": [] if job.get("source") in EMPLOYER_BOARDS else scam_signals(jd_text),
    }
    st.session_state.result = res
    return res


def posting_text(p: dict) -> str:
    head = [f"Title: {p['title']}", f"Company: {p['company']}", f"Location: {p['location']}"]
    return "\n".join(head) + "\n\n" + (p.get("description") or "")


def posting_job(p: dict, text: str) -> dict:
    # employer boards are genuine; postings from curated lists keep their source, so they get checked
    source = p.get("source_kind") if p.get("source_kind") in CURATED else "employer"
    return {"url": p["url"], "source": source, "title": p["title"],
            "company": p["company"], "location": p["location"], "text": text}


def full_posting(p: dict) -> dict:
    """Postings listed without a description (some boards need a page per job) get it on demand,
    and it is kept, so the match is redone with the full text."""
    if len((p.get("description") or "").strip()) >= 100:
        return p
    try:
        job = fetch_job(p["url"])
    except JobFetchError:
        return p
    feed().set_description(p["url"], job.description, my_vocabulary())
    return {**p, "description": job.description}


def read_posting_with_ai(p: dict):
    """AI reading of a posting, checked against its text, stored with it; its requirements then
    drive the semantic fit."""
    full = full_posting(p)
    try:
        profile = jd_profile(posting_text(full))
    except LLMError as e:
        st.session_state[f"ai_err_{p['url']}"] = str(e)
        return
    f = feed()
    f.set_profile(p["url"], profile)
    ev = evidence()
    if ev:
        f.deepen(ev, log=lambda _: None, urls=[p["url"]])


def use_posting(p: dict):
    p = full_posting(p)
    text = posting_text(p)
    st.session_state.jd = text
    st.session_state.job = posting_job(p, text)
    st.session_state.import_note = ("ok", f"Loaded {p['title']} at {p['company']}. Click Generate resume.")
    st.toast("Loaded into the Resume tab.", icon=":material/description:")


def show_profile(profile: dict, have: set):
    """The checked AI reading of a JD."""
    if profile.get("summary"):
        st.markdown(f"**In short:** {profile['summary']}")
    for label, key in (("Must have", "must_have"), ("Nice to have", "nice_to_have")):
        if profile.get(key):
            st.markdown(f"**{label}**")
            with st.container(horizontal=True, gap="small"):
                for sk in profile[key]:
                    ok = sk.lower() in have
                    st.badge(sk, color="blue" if ok else "orange", icon=":material/check:" if ok else ":material/remove:")
    el = profile.get("eligibility") or {}
    facts = [("Batch", ", ".join(el.get("graduation_years") or [])), ("Degree", ", ".join(el.get("degrees") or [])),
             ("Minimum CGPA", el.get("min_cgpa", "")), ("Eligibility", el.get("other", "")),
             ("Stipend", profile.get("stipend", "")), ("Duration", profile.get("duration", "")),
             ("Work mode", profile.get("work_mode", "")), ("Apply by", profile.get("deadline", "")),
             ("Rounds", " → ".join(profile.get("interview_process") or []))]
    st.markdown("\n".join(f"- **{k}:** {v}" for k, v in facts if v) or "_The posting states no eligibility, "
                "stipend or duration._")
    if profile.get("red_flags"):
        st.warning("**Double-check:**\n" + "\n".join(f"- {r}" for r in profile["red_flags"]),
                   icon=":material/flag:")
    if profile.get("dropped"):
        st.caption("Left out because the posting does not say so: " + ", ".join(profile["dropped"]))


def show_match_details(p: dict, key: str):
    """Why a posting scored what it did: requirements your work covers, ones it does not,
    and the AI reading of the JD."""
    with st.expander("Why this match", icon=":material/insights:"):
        lines = p.get("evidence") or []
        if lines:
            good = sorted(lines, key=lambda c: -c["similarity"])[:3]
            weak = [c for c in sorted(lines, key=lambda c: c["similarity"])[:3] if c["coverage"] < 0.5]
            st.markdown("**Requirements your work covers best**")
            for c in good:
                where = c["title"] or c["source"]
                st.markdown(f"- {c['requirement']}  \n  :green[{round(c['coverage'] * 100)}%] closest: "
                            + (f"[{where}]({c['url']})" if c.get("url") else f"**{where}**"))
            if weak:
                st.markdown("**Little evidence for**")
                for c in weak:
                    st.markdown(f"- {c['requirement']}")
        elif p.get("semantic") is None:
            st.caption("Matched on skills only so far. With your data loaded, the next check also compares "
                       "each requirement with your projects and experience.")
        if p.get("profile"):
            show_profile(p["profile"], {s.lower() for s in p["matched"]})
        else:
            st.button("Read this JD with AI", icon=":material/psychology:", key=f"ai_{key}",
                      on_click=read_posting_with_ai, args=(p,),
                      help="Must-haves vs nice-to-haves, eligibility (batch, CGPA), stipend, duration, rounds and "
                           "red flags. Everything is checked against the posting's own text.")
            if err := st.session_state.pop(f"ai_err_{p['url']}", None):
                st.error(f"No AI model answered ({err}).")


def close_posting(url: str, title: str):
    feed().mark_closed(url)
    st.toast(f"Removed {title}: marked closed, it will not come back.", icon=":material/block:")


def recheck_links(urls: list):
    """Open the shown postings' links now and remove the ones that have closed."""
    c = feed().verify(log=lambda _: None, urls=urls)
    st.session_state.recheck_note = (f"Checked {c['checked']} links: {c['closed']} closed and removed"
                                     + (f", {c['unknown']} could not be read (kept)" if c["unknown"] else "") + ".")


def dismiss_posting(url: str):
    feed().dismiss(url)


def embed_question(q: str) -> list:
    """Question-to-question similarity for the answer bank (no query instruction)."""
    return embedder().embed_docs([q])[0]


def day(iso) -> str:
    return iso[:10] if iso else ""


def ago(iso: str) -> str:
    try:
        secs = (datetime.now(timezone.utc) - datetime.fromisoformat(iso.replace("Z", "+00:00"))).total_seconds()
    except ValueError:
        return ""
    for unit, n in (("day", 86400), ("hour", 3600), ("minute", 60)):
        if secs >= n:
            v = int(secs // n)
            return f"{v} {unit}{'s' if v > 1 else ''} ago"
    return "just now"


def import_jd():
    """Fill the job description box from the uploaded file."""
    f = st.session_state.get("jd_file")
    if f is None:
        return
    try:
        st.session_state.jd = extract_text(f.name, f.getvalue())
        st.session_state.job = {"url": None, "source": "file", "title": "", "company": "", "location": "",
                                "text": st.session_state.jd}
        st.session_state.import_note = ("ok", f"Imported {f.name}. Check the text below before generating.")
    except JDImportError as e:
        st.session_state.import_note = ("error", f"{f.name}: {e}")


def track_result():
    """Save the generated resume's job to the tracker, with a copy of this exact resume."""
    res = st.session_state.result
    job = res.get("job") or {}
    app_id = tracker().save_job(
        title=job.get("title") or res["title"], company=job.get("company") or res["company"],
        location=job.get("location", ""), url=job.get("url"), source=job.get("source") or "pasted",
        description=res["jd_text"], matched=res["matched"], gaps=res["gaps"])
    tracker().attach_resume(app_id, Path(res["pdf_path"]) if res["pdf_path"] else None, Path(res["tex_path"]))
    res["app_id"] = app_id
    st.toast("Saved to your tracker with this exact resume.", icon=":material/bookmark_added:")


def job_for(jd_text: str) -> dict:
    """The fetched posting's details, unless the text was replaced or rewritten since."""
    job = st.session_state.job or {}
    same = " ".join(job.get("text", "").split()) == " ".join((jd_text or "").split())
    return dict(job) if job and same else {}


def import_link():
    """Fill the job description box from a job posting link."""
    url = (st.session_state.get("job_url") or "").strip()
    if not url:
        st.session_state.import_note = ("error", "Paste the link to the job posting first.")
        return
    try:
        job = fetch_job(url)
    except JobFetchError as e:
        st.session_state.import_note = ("error", f"Could not fetch that posting: {e}")
        return
    st.session_state.jd = job.as_text()
    st.session_state.job = {"url": job.url, "source": job.source, "title": job.title,
                            "company": job.company, "location": job.location, "text": st.session_state.jd}
    what = " at ".join(x for x in (job.title, job.company) if x) or "the posting"
    st.session_state.import_note = ("ok", f"Fetched {what}. Check the text below before generating.")


# ---------------------------------------------------------------- header
head, load_col = st.columns([4, 1], vertical_alignment="bottom")
with head:
    st.title("Application assistant")
    st.caption("Tailored resumes and answers to application questions, built only from your own "
               "evidence: your resume details and your GitHub code. Nothing is invented.")
with load_col:
    load = st.button("Load my data", icon=":material/sync:", width="stretch", key="load_data",
                     disabled=not DEFAULT_EVIDENCE.exists(),
                     help="Re-analyse your GitHub (only changed repos) and rebuild the search index. "
                          "Run it after setting up or updating your details.")
    loaded_note = st.empty()       # filled in after a load, so it is never stale


def show_loaded_note():
    status = index_status()
    loaded_note.caption(f"Data loaded {ago(status['updated_at'])} · {status['chunks']} pieces of evidence"
                        if status else "Your data has not been loaded yet.")


problems = []
if not DEFAULT_EVIDENCE.exists():
    problems.append(f"Your evidence file is missing: `{DEFAULT_EVIDENCE.relative_to(ROOT)}`. "
                    "Copy `tests/fixtures/sample_evidence.yaml` there and fill it in.")
if find_compiler() is None:
    problems.append("No LaTeX compiler found. Put `tectonic.exe` in `tools/` "
                    "(see README), or install MiKTeX / TeX Live.")
for p in problems:
    st.error(p, title="Setup needed")

if load and not LOAD_LOCK.acquire(blocking=False):
    st.warning("Your data is already being loaded (perhaps in another tab). Wait for it to finish.")
elif load:
    try:
        with st.status("Loading your data…", expanded=True) as s:
            def logger(title: str):
                st.write(title)
                box, lines = st.empty(), []

                def log(line: str):
                    lines.append(line)
                    box.code("\n".join(lines[-12:]), language=None)
                return log

            code = refresh_github(logger("**1. GitHub analysis** (only repositories whose code changed "
                                         "are re-analysed)"))
            if code not in (0, 2):
                s.update(label="GitHub analysis failed; the log above shows why", state="error")
            else:
                meta = rebuild_index(logger("**2. Search index** (embedded on this machine)"),
                                     embedder=embedder(), store=store())
                evidence.clear()                 # matching by meaning uses the new index from now on
                if ev := evidence():
                    feed().forget_semantic()
                    feed().deepen(ev, log=logger("**3. Internship matches** (redone against your new data)"))
                s.update(label=f"Data loaded: {meta['chunks']} pieces of evidence"
                               + (" (some repositories failed; load again to retry them)" if code == 2 else ""),
                         state="complete" if code == 0 else "error", expanded=code != 0)
    finally:
        LOAD_LOCK.release()
show_loaded_note()

find_tab, resume_tab, answers_tab, tracker_tab = st.tabs([":material/travel_explore: Find internships",
                                                          ":material/description: Resume",
                                                ":material/forum: Application questions",
                                                ":material/work_history: Tracker"])

# ---------------------------------------------------------------- find internships
@st.cache_resource
def feed_lock():
    import threading
    return threading.Lock()


with find_tab:
    f = feed()
    srcs = f.sources()
    top_l, top_r = st.columns([3, 2], vertical_alignment="bottom")
    with top_l:
        st.markdown("Internships in India, read straight from companies' own job boards, plus "
                    f"[DebugWithShubham]({DWS_PAGE})'s hand-checked list, ranked by how well your skills "
                    "and your actual work match each posting.")
        checked_note = st.empty()          # filled after a check, so it is never stale
    with top_r:
        check = st.button("Check for new internships", type="primary", icon=":material/refresh:",
                          width="stretch", key="feed_refresh", disabled=not DEFAULT_EVIDENCE.exists())

    if check and not feed_lock().acquire(blocking=False):
        st.warning("A check is already running (perhaps in another tab). Wait for it to finish.")
    elif check:
        try:
            with st.status("Checking company job boards…", expanded=True) as s:
                box, lines = st.empty(), []

                def flog(line: str):
                    lines.append(line)
                    box.code("\n".join(lines[-14:]), language=None)

                totals = f.refresh(my_vocabulary(), log=flog)
                ev = evidence()
                if ev:
                    flog("comparing requirements with your projects and experience…")
                    f.deepen(ev, log=flog)
                else:
                    flog("no search index yet: click Load my data for matching by meaning, not only skills")
                flog("checking whether listed postings are still open…")
                closed_now = f.verify(log=flog)["closed"]
                s.update(label=f"{totals['new']} new · {totals['open']} open roles for students and new grads"
                               + (f" · {closed_now} found closed and removed" if closed_now else "")
                               + (f" · {totals['discovered']} new company boards found" if totals["discovered"] else "")
                               + (f" · {totals['later']} asked us to slow down, read next time" if totals["later"] else "")
                               + (f" · {totals['failed']} companies could not be read" if totals["failed"] else ""),
                         state="complete", expanded=False)
        finally:
            feed_lock().release()
    last = f.last_refresh()
    checked_note.caption((f"Last checked {ago(last[:19] + 'Z')}" if last else "Not checked yet")
                         + f" · {sum(s['enabled'] for s in f.sources())} companies")

    query = st.text_input("Search", key="feed_search", icon=":material/search:", label_visibility="collapsed",
                          placeholder="Search title, company, skill or city (e.g. machine learning, Qualcomm, "
                                      "react, Hyderabad)")
    with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
        show = st.segmented_control("Show", ["internship", "both"], default="internship", required=True,
                                    key="feed_kinds", format_func=lambda k: {"internship": "Internships",
                                                                            "both": "+ entry-level roles"}[k])
        sort = st.segmented_control("Sort by", list(SORT_LABELS), default="match", required=True, key="feed_sort",
                                    format_func=lambda k: SORT_LABELS[k])
        all_postings = f.postings(("internship", "entry") if show == "both" else ("internship",),
                                  tech_only=st.session_state.get("feed_tech", True), sort=sort,
                                  confirmed_only=st.session_state.get("feed_confirmed", True))
        city_counts: dict = {}
        for p in all_postings:
            for c in p["cities"]:
                city_counts[c] = city_counts.get(c, 0) + 1
        city_options = MAIN_CITIES + sorted(c for c in city_counts if c not in MAIN_CITIES)
        picked = st.multiselect("Cities", city_options, key="feed_cities", placeholder="Anywhere in India",
                                format_func=lambda c: f"{c} ({city_counts.get(c, 0)})")
        min_match = st.slider("Minimum match", 0, 100, 0, step=10, format="%d%%", key="feed_min")
        st.toggle("Tech roles only", value=True, key="feed_tech",
                  help="Software, data and AI roles. Turn off to also see HR, legal, content and other roles.")
        st.toggle("Only confirmed open", value=True, key="feed_confirmed",
                  help="Postings whose company board still lists them, or whose link was opened and the job is "
                       "there. Turn off to also see ones whose link could not be checked: pages built with "
                       "JavaScript, Google Forms (need sign-in) and sites that refuse automated checks. "
                       "Some of those may have closed.")

    def matches_query(p: dict, q: str) -> bool:
        """Every word of the search appears in the title, company, location, skills or description."""
        hay = " ".join([p["title"], p["company"], p["location"], " ".join(p["cities"]), " ".join(p["matched"]),
                        " ".join(p["gaps"]), p.get("description") or ""]).lower()
        return all(w in hay for w in q.lower().split())

    rows = [p for p in all_postings if p["score"] * 100 >= min_match
            and (not picked or set(picked) & set(p["cities"]))
            and (not query.strip() or matches_query(p, query))]
    recent = (datetime.now(timezone.utc).timestamp() - 3 * 86400)

    if not srcs:
        st.info("No companies to check. Add some under **Sources** below.", icon=":material/domain_add:")
    elif not all_postings and not f.last_refresh():
        st.info("Click **Check for new internships** to read the companies' job boards. "
                "The first check takes a minute or two.", icon=":material/travel_explore:")
    elif not rows:
        st.info("Nothing matches these filters right now. Internships open in waves: "
                "check again in a few days, widen the filters, or add companies below.", icon=":material/filter_alt:")
    else:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(f"{len(rows)} posting{'s' if len(rows) != 1 else ''}, "
                       + {"match": "best match first", "posted": "newest posting date first",
                          "found": "most recently found first"}[sort]
                       + (f" · showing the first 40" if len(rows) > 40 else ""))
            st.button("Re-check these links", icon=":material/link_off:", key="recheck",
                      on_click=recheck_links, args=([p["url"] for p in rows[:40]],),
                      help="Open each shown posting's link now and remove the ones that have closed. "
                           "Every check also does this for postings from lists that keep closed jobs.")
    if note := st.session_state.pop("recheck_note", None):
        st.success(note, icon=":material/link_off:")
    tracked_urls = {a["url"] for a in tracker().applications() if a["url"]}
    for p in rows[:40]:
        key = str(abs(hash(p["url"])) % 10**10)
        with st.container(border=True):
            head, score_col = st.columns([5, 1], vertical_alignment="center")
            with head:
                st.markdown(f"**{p['title']}**  \n{p['company']} · {', '.join(p['cities']) or p['location']}"
                            + (f" · posted {p['posted_at']}" if p["posted_at"] else ""))
            with score_col:
                pct = round(p["score"] * 100)
                skill_pct = round((p["skill_score"] if p.get("skill_score") is not None else p["score"]) * 100)
                st.badge(f"{pct}% match", color="green" if pct >= 60 else "blue" if pct >= 40 else "gray",
                         help=(f"Skills it names that you have: {skill_pct}%. "
                               + (f"How well your projects and experience cover its requirements: "
                                  f"{round(p['semantic'] * 100)}%." if p.get("semantic") is not None
                                  else "Click Load my data, then check again, to also match by meaning.")))
            with st.container(horizontal=True, gap="small"):
                try:
                    is_new = datetime.fromisoformat(p["first_seen"].replace("Z", "+00:00")).timestamp() >= recent
                except ValueError:
                    is_new = False
                if is_new:
                    st.badge("New", color="violet", icon=":material/fiber_new:")
                if p["kind"] == "entry":
                    st.badge("Entry-level", color="gray")
                extra = p.get("extra") or {}
                if extra.get("via"):
                    st.badge(f"via {extra['via']}", color="gray", icon=":material/verified:")
                if extra.get("stipend"):
                    st.badge(extra["stipend"], color="green", icon=":material/payments:")
                if extra.get("batch"):
                    st.badge(extra["batch"], color="gray", icon=":material/school:")
                if p.get("scam"):
                    st.badge("Check before applying", color="red", icon=":material/gpp_maybe:")
                state = p.get("link_state")
                if FORM_LINK.search(p["url"]):
                    st.badge("Needs sign-in (form)", color="orange", icon=":material/lock:")
                elif state == "unknown":
                    st.badge("Couldn't confirm it's still open", color="orange", icon=":material/help:",
                             help="Its link could not be checked automatically (a JavaScript page, or a site that "
                                  "refuses automated checks). If it says the page doesn't exist, click Closed.")
                elif state is None:
                    st.badge("Link not checked yet", color="gray", icon=":material/schedule:")
                if len(p.get("description") or "") < 200:
                    st.badge("Matched on title only", color="gray", icon=":material/short_text:",
                             help="Its description has not been read yet; the next check tries again, "
                                  "or Use / Tailor reads it now.")
                if p["url"] in tracked_urls:
                    st.badge("Tracked", color="green", icon=":material/bookmark_added:")
                for s in p["matched"][:6]:
                    st.badge(s, color="blue")
                for s in p["gaps"][:4]:
                    st.badge(s, color="orange", icon=":material/remove:")
            with st.container(horizontal=True, gap="small"):
                tailor = st.button("Tailor & track", icon=":material/auto_awesome:", type="primary",
                                   key=f"tt_{key}", disabled=bool(problems),
                                   help="Build a resume for this posting and add it to your tracker")
                st.button("Use on Resume tab", icon=":material/description:", key=f"use_{key}",
                          on_click=use_posting, args=(p,))
                st.link_button("Open posting", p["url"], icon=":material/open_in_new:")
                st.button("Closed", icon=":material/block:", key=f"cls_{key}",
                          on_click=close_posting, args=(p["url"], p["title"]),
                          help="It no longer takes applications: remove it for good")
                st.button("Not interested", icon=":material/visibility_off:", key=f"dis_{key}",
                          on_click=dismiss_posting, args=(p["url"],))
            if p.get("scam"):
                st.warning("\n".join(f"- {w}" for w in p["scam"]), icon=":material/gpp_maybe:")
            show_match_details(p, key)
            if tailor:
                with st.spinner("Building your resume and adding it to the tracker…"):
                    full = full_posting(p)
                    text = posting_text(full)
                    res = generate(text, posting_job(full, text), profile=p.get("profile") or None)
                    if res["pdf"] is not None:
                        track_result()
                if res["pdf"] is None:
                    st.error("The resume could not be compiled; open the Resume tab for the log.")
                else:
                    st.download_button("Download this resume", res["pdf"], file_name=f"{res['name']}.pdf",
                                       mime="application/pdf", icon=":material/download:", on_click="ignore",
                                       key=f"dl_{key}")
                    st.caption("Tracked. The Resume tab shows the full preview; the Application questions "
                               "tab can draft answers for it.")

    with st.expander(f"Sources ({len(srcs)} companies)", icon=":material/domain:"):
        st.caption("Each company's own job board: Greenhouse, Lever, Ashby, SmartRecruiters and Workday "
                   "boards, or a careers sitemap, plus DebugWithShubham's hand-checked list. When that list "
                   "links to a company's own board, the board is added here automatically, so the company is "
                   "watched directly from then on. Sites whose terms forbid automated access are never added.")
        if srcs:
            import pandas as pd
            src_table = pd.DataFrame([{
                "id": s["id"], "On": bool(s["enabled"]), "Company": s["company"], "Board": s["kind"],
                "India roles": s["india_count"] or 0, "Checked": day(s["last_checked"]),
                "Found via": json.loads(s["options"] or "{}").get("found_via", ""),
                "Paused until": (s.get("paused_until") or "")[:16].replace("T", " ")
                if (s.get("paused_until") or "") > datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") else "",
                "Problem": s["last_error"] or "",
            } for s in srcs]).set_index("id")
            edited_src = st.data_editor(src_table, key="sources_table", hide_index=True, width="stretch",
                                        disabled=["Company", "Board", "India roles", "Checked", "Found via",
                                                  "Paused until", "Problem"],
                                        column_config={"Paused until": st.column_config.TextColumn(
                                            "Paused until", help="The site asked us to slow down (UTC time)")})
            for s in srcs:
                if bool(edited_src.loc[s["id"], "On"]) != bool(s["enabled"]):
                    f.set_enabled(s["id"], bool(edited_src.loc[s["id"], "On"]))
        with st.form("add_source", border=False):
            c1, c2, c3 = st.columns([3, 2, 1], vertical_alignment="bottom")
            link = c1.text_input("Careers link", placeholder="e.g. https://jobs.lever.co/company or "
                                                          "https://job-boards.greenhouse.io/company")
            name = c2.text_input("Company name")
            if c3.form_submit_button("Add", icon=":material/add:", width="stretch"):
                src = detect_source(link) if link.strip() else None
                if not src:
                    st.error("That link is not a Greenhouse, Lever, Ashby, SmartRecruiters or Workday board, "
                             "or a sitemap. "
                             "Open one of the company's job postings: its link usually shows which board it uses.")
                else:
                    f.add_source(name.strip() or src["ref"], src["kind"], src["ref"])
                    st.success(f"Added {name.strip() or src['ref']}. It is read on the next check.")

# ---------------------------------------------------------------- resume
with resume_tab:
    form_col, result_col = st.columns([2, 3], gap="large")

    with form_col:
        with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
            st.text_input("Job posting link", key="job_url",
                          placeholder="Greenhouse, Lever, Ashby or a company careers page",
                          help="LinkedIn, Indeed and Glassdoor forbid automated access: paste their text instead.")
            st.button("Fetch", icon=":material/link:", key="fetch_job", on_click=import_link)
            with st.popover("File", icon=":material/upload_file:", help="Import from a file"):
                st.file_uploader("A PDF, Word, text, Markdown or HTML file", type=SUPPORTED,
                                 key="jd_file", on_change=import_jd)
        note = st.session_state.import_note
        if note:
            (st.success if note[0] == "ok" else st.error)(note[1])
            st.session_state.import_note = None

        with st.form("generate", border=True):
            jd_text = st.text_area(
                "Job description", height=320, key="jd",
                placeholder="Paste the full job posting, or import it from a file above.",
            )
            template = st.segmented_control(
                "Style", list(TEMPLATE_LABELS), format_func=lambda k: TEMPLATE_LABELS[k],
                default="classic", required=True, key="template",
            )
            extras = st.segmented_control(
                "Closing section", list(EXTRAS_LABELS), format_func=lambda k: EXTRAS_LABELS[k],
                default="auto", required=True, key="extras",
                help="Certifications and coding achievements are added when the job calls for them.",
            )
            use_github = st.toggle(
                "Include projects from my GitHub analysis",
                value=DEFAULT_PORTFOLIO_DB.exists(), key="use_github",
                disabled=not DEFAULT_PORTFOLIO_DB.exists(),
                help="Fact-checked projects from your GitHub. Click Load my data to create them.",
            )
            use_ai = st.toggle(
                "Read the job description with AI first", value=False, key="use_ai_read",
                help="Separates must-haves from nice-to-haves and reads eligibility, stipend and rounds. "
                     "Its skills are checked against the posting before they are used. Needs an AI key in .env.",
            )
            submitted = st.form_submit_button(
                "Generate resume", type="primary", icon=":material/auto_awesome:",
                width="stretch", disabled=bool(problems), key="submit",
            )

    if submitted:
        if len((jd_text or "").strip()) < 30:
            with form_col:
                st.warning("Paste the whole job description; that looks too short to tailor to.")
        else:
            profile = None
            if use_ai:
                with result_col, st.spinner("Reading the job description…"):
                    try:
                        profile = jd_profile(jd_text)
                    except LLMError as e:
                        st.warning(f"No AI model answered ({e}); tailoring from the text alone.")
            with result_col, st.spinner("Building your resume…"):
                generate(jd_text, job_for(jd_text), template, extras, use_github, profile)

    res = st.session_state.result
    with result_col:
        if res is None:
            st.info("Your resume will appear here.", icon=":material/description:")
        elif res["pdf"] is None:
            st.error("The PDF could not be compiled. The details below show why; "
                     "you can still download the LaTeX source.", title="Compile failed")
            st.download_button("Download .tex", res["tex"], file_name=f"{res['name']}.tex",
                               mime="text/x-tex", icon=":material/code:", on_click="ignore")
            st.code("\n".join(res["log"])[-3000:], language="text")
        else:
            role = res["title"] + (f" at {res['company']}" if res["company"] else "")
            st.subheader(role or "Your resume")
            for line in res["log"]:
                if line.startswith(LINK_WARNING):
                    st.warning(line[len(LINK_WARNING):] + ". Fix its github_url in "
                               "data/career_evidence.yaml, or the project shows twice "
                               "with a dead link.", icon=":material/link_off:")
            if res.get("scam"):
                st.warning("This posting shows signs of a fake or exploitative offer:\n\n"
                           + "\n".join(f"- {s}" for s in res["scam"])
                           + "\n\nCheck the company's own website before applying.",
                           icon=":material/gpp_maybe:")
            with st.container(horizontal=True):
                st.download_button("Download PDF", res["pdf"], file_name=f"{res['name']}.pdf",
                                   mime="application/pdf", type="primary",
                                   icon=":material/download:", on_click="ignore")
                st.download_button("Download .tex", res["tex"], file_name=f"{res['name']}.tex",
                                   mime="text/x-tex", icon=":material/code:", on_click="ignore")
                tracked = res.get("app_id") is not None
                st.button("Update tracked resume" if tracked else "Track this application",
                          icon=":material/bookmark_added:" if tracked else ":material/bookmark_add:",
                          key="track", on_click=track_result)

            st.markdown("**Skills the job asks for that you have**")
            with st.container(horizontal=True, gap="small"):
                for s in res["matched"] or ["none found"]:
                    st.badge(s, color="blue")
            if res["gaps"]:
                st.markdown("**Asked for, not on your resume**")
                with st.container(horizontal=True, gap="small"):
                    for s in res["gaps"]:
                        st.badge(s, color="orange", icon=":material/remove:")

            if res.get("profile"):
                with st.expander("AI reading of the job description", icon=":material/psychology:"):
                    show_profile(res["profile"], {m.lower() for m in res["matched"]})

            st.pdf(res["pdf"], height=820, alt=f"Preview of the tailored resume for {role or 'this job'}")

            with st.expander("Why these choices"):
                st.markdown("**Projects:** " + (", ".join(res["projects"]) or "none"))
                st.markdown("**Closing sections:** " + (", ".join(res["sections"]) or "none"))
                for line in res["log"]:
                    st.markdown(f"- {line}")

# ---------------------------------------------------------------- answers
SKILL_NAMES = {"ci/cd": "CI/CD", "c++": "C++", "node.js": "Node.js", "next.js": "Next.js", "aws": "AWS",
               "nlp": "NLP", "llm": "LLMs", "rag": "RAG", "mlops": "MLOps", "sql": "SQL", "mysql": "MySQL",
               "postgresql": "PostgreSQL", "mongodb": "MongoDB", "graphql": "GraphQL", "power bi": "Power BI",
               "fastapi": "FastAPI", "scikit-learn": "Scikit-learn", "pytorch": "PyTorch",
               "tensorflow": "TensorFlow", "numpy": "NumPy", "xgboost": "XGBoost", "langchain": "LangChain",
               "langgraph": "LangGraph", "javascript": "JavaScript", "typescript": "TypeScript",
               "rest": "REST APIs", "generative ai": "Generative AI"}
FAMILY_LABELS = {"software": "software engineering", "ml": "ML / AI", "data": "data and analytics"}


def skill_name(term: str) -> str:
    return SKILL_NAMES.get(term) or (term if term[:1].isupper() else term.title())


def show_skill_advice(question: str, adv: Dict[str, Any]):
    """Skills to add or learn for a kind of role, counted over the open postings in the feed."""
    st.markdown(f"**{question}**")
    kind = FAMILY_LABELS.get(adv["family"] or "", "tech")
    n = adv["postings"]
    if not n:
        st.info(f"No open {kind} postings with a full description in your feed yet. Refresh the feed in "
                "**Find internships**, then ask again.", icon=":material/travel_explore:")
        return
    st.caption(f"Counted over the {n} open {kind} posting{'s' if n != 1 else ''} in your feed that have a "
               "full description" + ("" if adv["family"] else ". Name a role (SWE, ML, data) to narrow it")
               + ". This is advice for you, not an answer to paste into a form.")
    have_col, miss_col = st.columns(2)
    with miss_col:
        st.markdown("**Worth learning** · asked for, not in your skills")
        if adv["missing"]:
            st.dataframe([{"Skill": skill_name(t), "Postings": c} for t, c in adv["missing"][:12]],
                         hide_index=True, width="stretch")
        else:
            st.caption("Nothing: every skill these postings name is already in your evidence.")
    with have_col:
        st.markdown("**Make these prominent** · asked for, and you have them")
        st.dataframe([{"Skill": skill_name(t), "Postings": c} for t, c in adv["have"][:12]],
                     hide_index=True, width="stretch")
    st.info("Add a skill to your evidence only once you can show it: a repo, a project bullet or a "
            "certificate. Skills you have but never list are the quickest win. Put them in `skill_groups` "
            "in data/career_evidence.yaml, then click **Load my data**.", icon=":material/lightbulb:")


with answers_tab:
    ask_col, ans_col = st.columns([2, 3], gap="large")
    indexed = index_status() is not None

    with ask_col:
        if not indexed:
            st.info("Click **Load my data** first, so there is evidence to answer from.",
                    icon=":material/sync:")
        with st.form("ask", border=True):
            question = st.text_area(
                "Question from the application form", height=140, key="question",
                placeholder="e.g. Describe a project where you solved a hard technical problem.",
            )
            length = st.segmented_control(
                "Length", list(LENGTHS), format_func=lambda k: LENGTH_LABELS[k],
                default="medium", required=True, key="length",
            )
            use_jd = st.toggle(
                "Tailor to the job description in the Resume tab",
                value=bool((st.session_state.get("jd") or "").strip()), key="use_jd",
            )
            asked = st.form_submit_button(
                "Draft answer", type="primary", icon=":material/edit_note:",
                width="stretch", disabled=not indexed, key="ask",
            )
        st.caption("Personal facts (notice period, salary, start date, visa…) are never generated: "
                   f"they come from `{FACTS.relative_to(ROOT).as_posix()}`.")

    if asked:
        if len((question or "").strip()) < 8:
            with ask_col:
                st.warning("Type the question as the form asks it.")
        elif SKILL_ADVICE.search(question):
            # career advice, not a form answer: what the postings in your feed ask for
            family = role_family(question)
            st.session_state.answer = {"q": question, "a": None, "error": None, "similar": [],
                                       "advice": {**feed().skill_demand(family), "family": family}}
        else:
            st.session_state.llm_note = None
            try:
                llm = get_llm()
            except LLMError as e:
                llm = None
                st.session_state.llm_note = str(e)
            with ans_col, st.spinner("Finding your evidence and drafting…"):
                try:
                    a = answer_question(
                        question, store(), embedder(), llm, facts_path=FACTS,
                        job_text=(st.session_state.get("jd") or "") if use_jd else "",
                        length=length, confirmed_tech=confirmed_tech(),
                    )
                    st.session_state.answer = {"q": question, "a": a, "error": None,
                                               "similar": tracker().similar_answers(question, embed_question)}
                except LLMError as e:
                    st.session_state.answer = {"q": question, "a": None, "error": str(e), "similar": []}

    out = st.session_state.answer
    with ans_col:
        if out is None:
            st.info("Your draft will appear here, with the evidence it is based on.",
                    icon=":material/forum:")
        elif out["error"]:
            st.error(out["error"], title="The LLM call failed")
        elif out.get("advice"):
            show_skill_advice(out["q"], out["advice"])
        else:
            a = out["a"]
            st.markdown(f"**{out['q']}**")
            similar = out.get("similar") or []
            if similar:
                with st.expander(f"You answered {len(similar)} similar question{'s' if len(similar) > 1 else ''} "
                                 "before", icon=":material/history:", expanded=True):
                    for s in similar:
                        st.caption(f"{s.question}" + (f" · {s.company}" if s.company else "")
                                   + f" · {s.similarity:.0%} similar")
                        st.code(s.answer, language=None, wrap_lines=True)
            if a.kind == "fact":
                st.code(a.text, language=None, wrap_lines=True)
                st.caption(f"From your application facts (`{a.fact_key}`). Copy with the button on the right.")
            elif a.kind in ("missing_fact", "no_index"):
                st.info(a.missing, icon=":material/edit:")
            else:
                if a.text:
                    st.code(a.text, language=None, wrap_lines=True)
                    st.caption(f"{len(a.text.split())} words. Copy with the button on the right, "
                               "then make it sound like you.")
                elif llm_note := st.session_state.get("llm_note"):
                    st.warning(f"No LLM is set up ({llm_note}), so only the evidence is shown.")
                for w in a.warnings:
                    st.warning(w, icon=":material/fact_check:")
                if a.missing:
                    st.info(f"To answer this better, add: {a.missing}", icon=":material/lightbulb:")
                if a.text:
                    apps = tracker().applications()
                    labels = {None: "No application (general answer)"}
                    labels.update({x["id"]: " at ".join(v for v in (x["title"], x["company"]) if v) or f"#{x['id']}"
                                   for x in apps})
                    current = (st.session_state.result or {}).get("app_id")
                    with st.form("save_answer", border=True):
                        final = st.text_area("Your final answer", value=a.text, height=180,
                                             key=f"final_{abs(hash(out['q'])) % 10**8}",
                                             help="Edit the draft into your own words. Saved answers are "
                                                  "offered again when a similar question comes up.")
                        app_choice = st.selectbox("For application", list(labels), format_func=lambda k: labels[k],
                                                  index=list(labels).index(current) if current in labels else 0)
                        if st.form_submit_button("Save to answer bank", icon=":material/save:", key="save_answer_btn"):
                            tracker().save_answer(out["q"], final, app_choice, embed_question)
                            st.toast("Answer saved.", icon=":material/check:")
                with st.expander(f"Evidence used ({len(a.sources)} of {len(a.retrieved)} retrieved)",
                                 expanded=not a.text):
                    used = {h.id for h in a.sources}
                    for h in a.sources + [h for h in a.retrieved if h.id not in used]:
                        where = f"{h.kind}{' · ' + h.path if h.path else ''}"
                        link = f" · [open]({h.url})" if h.url else ""
                        tag = "" if h.id in used else " · *not used*"
                        st.markdown(f"**{h.title}** · {where}{link}{tag}")
                        st.caption(h.text[:300].replace("\n", " ") + ("…" if len(h.text) > 300 else ""))

# ---------------------------------------------------------------- tracker
def save_status(app_id: int):
    status = st.session_state[f"trk_status_{app_id}"]
    tracker().set_status(app_id, status)
    st.toast(f"Status saved: {STATUS_LABELS[status]}", icon=":material/check:")


def save_notes(app_id: int):
    tracker().set_notes(app_id, st.session_state[f"trk_notes_{app_id}"])
    st.toast("Notes saved", icon=":material/check:")


def delete_application(app_id: int):
    tracker().delete(app_id)
    st.toast("Application deleted", icon=":material/delete:")


STATUS_COLORS: "dict[str, Literal['gray', 'blue', 'violet', 'green', 'red']]" = {"saved": "gray", "applied": "blue", "interviewing": "violet", "offer": "green",
                 "rejected": "red", "withdrawn": "gray"}

with tracker_tab:
    apps = tracker().applications()
    if not apps:
        st.info("Nothing tracked yet. Click **Tailor & track** on a posting in Find internships, or "
                "**Track this application** on the Resume tab.", icon=":material/work_history:")
    else:
        counts = tracker().counts()
        st.caption("One card per application. Change its **status** with the dropdown on the right; it saves "
                   "as soon as you pick. **Details & notes** has your notes (with a Save button), the job, "
                   "the resume you sent, your saved answers and the timeline.")
        with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
            show_status = st.segmented_control(
                "Show", ["all", *STATUSES], default="all", required=True, key="trk_filter",
                format_func=lambda k: f"All ({len(apps)})" if k == "all" else f"{STATUS_LABELS[k]} ({counts[k]})")
            trk_query = st.text_input("Search applications", key="trk_search", icon=":material/search:",
                                      placeholder="Company or role", label_visibility="collapsed")
        shown = [a for a in apps if (show_status == "all" or a["status"] == show_status)
                 and (not trk_query.strip()
                      or trk_query.lower() in f"{a['title'] or ''} {a['company'] or ''}".lower())]
        closed_urls = {r[0] for r in feed().con.execute(
            "SELECT url FROM postings WHERE open=0 AND closed_reason IS NOT NULL").fetchall()}
        if not shown:
            st.caption("No applications match.")
        for a in shown:
            aid = a["id"]
            with st.container(border=True):
                info, status_col = st.columns([4, 1.3], vertical_alignment="center")
                with info:
                    title = a["title"] or "(untitled role)"
                    st.markdown(f"**{title}**" + (f" · {a['company']}" if a["company"] else "")
                                + f"  \n:gray[{' · '.join(v for v in (a['location'], f'added {day(a['created_at'])}', f'updated {ago(a['updated_at'])}') if v)}]")
                    with st.container(horizontal=True, gap="small"):
                        st.badge(STATUS_LABELS[a["status"]], color=STATUS_COLORS.get(a["status"], "gray"))
                        if a["applied_at"]:
                            st.badge(f"applied {day(a['applied_at'])}", color="gray", icon=":material/send:")
                        if a["answer_count"]:
                            st.badge(f"{a['answer_count']} saved answer{'s' if a['answer_count'] > 1 else ''}",
                                     color="gray", icon=":material/forum:")
                        if a["url"] and a["url"] in closed_urls:
                            st.badge("posting has closed", color="red", icon=":material/block:")
                with status_col:
                    st.selectbox("Status", STATUSES, index=STATUSES.index(a["status"]), key=f"trk_status_{aid}",
                                 format_func=lambda k: STATUS_LABELS[k], on_change=save_status, args=(aid,),
                                 help="Saved as soon as you pick")
                with st.expander("Details & notes", icon=":material/notes:"):
                    full = tracker().get(aid) or {}
                    with st.container(horizontal=True, gap="small"):
                        if a["url"]:
                            st.link_button("Open posting", a["url"], icon=":material/open_in_new:")
                        pdf = tracker().resume_path(aid, "pdf")
                        if pdf and pdf.exists():
                            st.download_button("Resume you sent", pdf.read_bytes(), file_name=f"resume_{aid}.pdf",
                                               mime="application/pdf", icon=":material/download:",
                                               on_click="ignore", key=f"trk_pdf_{aid}")
                        with st.popover("Delete", icon=":material/delete:"):
                            st.write("Removes the application and its stored resume. "
                                     "Its saved answers stay in your answer bank.")
                            st.button("Delete for good", type="primary", key=f"trk_del_{aid}",
                                      on_click=delete_application, args=(aid,))
                    notes_tab, job_tab, answers_tab_, time_tab = st.tabs(["Notes", "Job", "Answers", "Timeline"])
                    with notes_tab:
                        st.text_area("Notes", value=a["notes"] or "", key=f"trk_notes_{aid}", height=110,
                                     placeholder="Referral, recruiter's name, interview dates, what went well…",
                                     label_visibility="collapsed")
                        st.button("Save notes", icon=":material/save:", key=f"trk_save_{aid}",
                                  on_click=save_notes, args=(aid,))
                    with job_tab:
                        if full.get("matched"):
                            st.markdown("**Skills matched**")
                            with st.container(horizontal=True, gap="small"):
                                for sk in full["matched"]:
                                    st.badge(sk, color="blue")
                        if full.get("gaps"):
                            st.markdown("**Asked for, not on the resume**")
                            with st.container(horizontal=True, gap="small"):
                                for sk in full["gaps"]:
                                    st.badge(sk, color="orange", icon=":material/remove:")
                        st.text(full.get("description") or "No job description stored.")
                    with answers_tab_:
                        saved = tracker().answers(aid)
                        if not saved:
                            st.caption("Answers you save on the Application questions tab for this job appear here.")
                        for q in saved:
                            st.caption(q["question"])
                            st.code(q["answer"], language=None, wrap_lines=True)
                    with time_tab:
                        for h in tracker().history(aid):
                            st.markdown(f"- {day(h['at'])}: {STATUS_LABELS.get(h['status'], h['status'])}")
