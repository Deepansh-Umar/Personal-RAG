"""Tailored resumes and grounded answers to application questions.

    streamlit run app.py

Uses your details from data/career_evidence.yaml, the GitHub analysis in
data/portfolio.db (see analyze_github.py) and the search index in data/vectors.
"""

import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.answers.answer import LENGTHS, answer_question  # noqa: E402
from src.answers.index import LocalEmbedder  # noqa: E402
from src.answers.pipeline import (  # noqa: E402
    FACTS, LOAD_LOCK, confirmed_tech, index_status, open_store, rebuild_index, refresh_github,
)
from src.jd_import import SUPPORTED, JDImportError, extract_text  # noqa: E402
from src.jobs.fetch import JobFetchError, fetch_job  # noqa: E402
from src.jobs.tracker import STATUSES, Tracker  # noqa: E402
from src.portfolio.llm import LLMError, get_llm, load_env  # noqa: E402
from src.resume_builder import (  # noqa: E402
    DEFAULT_EVIDENCE, DEFAULT_PORTFOLIO_DB, TEMPLATES, build_resume, find_compiler,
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
                s.update(label=f"Data loaded: {meta['chunks']} pieces of evidence"
                               + (" (some repositories failed; load again to retry them)" if code == 2 else ""),
                         state="complete" if code == 0 else "error", expanded=code != 0)
    finally:
        LOAD_LOCK.release()
show_loaded_note()

resume_tab, answers_tab, tracker_tab = st.tabs([":material/description: Resume",
                                                ":material/forum: Application questions",
                                                ":material/work_history: Tracker"])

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
            submitted = st.form_submit_button(
                "Generate resume", type="primary", icon=":material/auto_awesome:",
                width="stretch", disabled=bool(problems), key="submit",
            )

    if submitted:
        if len((jd_text or "").strip()) < 30:
            with form_col:
                st.warning("Paste the whole job description; that looks too short to tailor to.")
        else:
            with result_col, st.spinner("Building your resume…"):
                out_dir = Path(tempfile.mkdtemp(prefix="resume_"))
                r = build_resume(
                    jd_text, out_dir=out_dir, template_path=TEMPLATES[template],
                    extras_mode=extras, portfolio_db=DEFAULT_PORTFOLIO_DB if use_github else None,
                )
            st.session_state.result = {
                "pdf": r.pdf_path.read_bytes() if r.pdf_path else None,
                "tex": r.tex_path.read_text(encoding="utf-8"),
                "name": r.tex_path.stem,
                "pages": r.pages,
                "title": r.jd.title, "company": r.jd.company,
                "matched": sorted(r.jd.matched), "gaps": r.jd.gaps,
                "projects": r.projects, "sections": r.sections, "log": r.log,
                "pdf_path": str(r.pdf_path) if r.pdf_path else None, "tex_path": str(r.tex_path),
                "jd_text": jd_text, "job": job_for(jd_text), "app_id": None,
            }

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

            st.pdf(res["pdf"], height=820, alt=f"Preview of the tailored resume for {role or 'this job'}")

            with st.expander("Why these choices"):
                st.markdown("**Projects:** " + (", ".join(res["projects"]) or "none"))
                st.markdown("**Closing sections:** " + (", ".join(res["sections"]) or "none"))
                for line in res["log"]:
                    st.markdown(f"- {line}")

# ---------------------------------------------------------------- answers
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
with tracker_tab:
    apps = tracker().applications()
    summary = st.container(horizontal=True, gap="medium")
    if not apps:
        st.info("Nothing tracked yet. Generate a resume on the Resume tab and click **Track this application**.",
                icon=":material/work_history:")
    else:
        import pandas as pd

        table = pd.DataFrame([{
            "id": x["id"],
            "Status": x["status"],
            "Role": x["title"] or "(untitled)",
            "Company": x["company"],
            "Location": x["location"],
            "Link": x["url"],
            "Answers": x["answer_count"],
            "Applied": day(x["applied_at"]),
            "Updated": day(x["updated_at"]),
            "Notes": x["notes"] or "",
        } for x in apps]).set_index("id")
        edited = st.data_editor(
            table, key="tracker_table", hide_index=True, width="stretch",
            disabled=["Role", "Company", "Location", "Link", "Answers", "Applied", "Updated"],
            column_config={
                "Status": st.column_config.SelectboxColumn(
                    "Status", options=STATUSES, required=True, width="small",
                    format_func=lambda s: STATUS_LABELS.get(str(s), str(s))),
                "Link": st.column_config.LinkColumn("Link", display_text="open"),
                "Answers": st.column_config.NumberColumn("Answers", help="Saved answers for this application"),
                "Notes": st.column_config.TextColumn("Notes", width="medium"),
            },
        )
        for x in apps:
            row, before = edited.loc[x["id"]], table.loc[x["id"]]
            if row["Status"] != before["Status"]:
                tracker().set_status(x["id"], str(row["Status"]))
            if row["Notes"] != before["Notes"]:
                tracker().set_notes(x["id"], str(row["Notes"] or ""))

        labels = {x["id"]: " at ".join(v for v in (x["title"], x["company"]) if v) or f"#{x['id']}" for x in apps}
        pick = st.selectbox("Details for", list(labels), format_func=lambda k: labels[k], key="tracker_pick")
        app = tracker().get(pick) if pick is not None else None
        if app:
            left, right = st.columns([3, 2], gap="large")
            with left:
                st.subheader(labels[app["id"]])
                st.caption(" · ".join(v for v in (app["location"], f"from {app['source']}",
                                                  f"added {day(app['created_at'])}") if v))
                if app["matched"]:
                    st.markdown("**Skills matched**")
                    with st.container(horizontal=True, gap="small"):
                        for s in app["matched"]:
                            st.badge(s, color="blue")
                if app["gaps"]:
                    st.markdown("**Asked for, not on the resume**")
                    with st.container(horizontal=True, gap="small"):
                        for s in app["gaps"]:
                            st.badge(s, color="orange", icon=":material/remove:")
                with st.expander("Job description"):
                    st.text(app["description"] or "")
                saved = tracker().answers(app["id"])
                st.markdown(f"**Saved answers ({len(saved)})**")
                if not saved:
                    st.caption("Answers saved on the Application questions tab for this job appear here.")
                for q in saved:
                    st.caption(q["question"])
                    st.code(q["answer"], language=None, wrap_lines=True)
            with right:
                pdf = tracker().resume_path(app["id"], "pdf")
                if pdf and pdf.exists():
                    st.download_button("Download the resume sent", pdf.read_bytes(),
                                       file_name=f"resume_{app['id']}.pdf", mime="application/pdf",
                                       icon=":material/download:", on_click="ignore", width="stretch")
                else:
                    st.caption("No resume stored for this application.")
                st.markdown("**Timeline**")
                for h in tracker().history(app["id"]):
                    st.markdown(f"- {day(h['at'])}: {STATUS_LABELS.get(h['status'], h['status'])}")
                with st.popover("Delete application", icon=":material/delete:"):
                    st.write("This removes the application and its stored resume. "
                             "Its saved answers stay in your answer bank.")
                    if st.button("Delete", type="primary", key=f"delete_{app['id']}"):
                        tracker().delete(app["id"])
                        st.rerun()

    with summary:   # filled last, so status edits made in the table above are counted
        for s, n in tracker().counts().items():
            st.metric(STATUS_LABELS[s], n)
