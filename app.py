"""Paste a job description, get a tailored one-page PDF resume.

    streamlit run app.py

Uses your details from data/career_evidence.yaml and, if present, the GitHub
analysis in data/portfolio.db (see analyze_github.py).
"""

import sys
import tempfile
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.portfolio.llm import load_env  # noqa: E402
from src.resume_builder import (  # noqa: E402
    DEFAULT_EVIDENCE, DEFAULT_PORTFOLIO_DB, TEMPLATES, build_resume, find_compiler,
)

load_env(ROOT / ".env")

st.set_page_config(page_title="Tailored resume", page_icon=":material/description:", layout="wide")

TEMPLATE_LABELS = {"classic": "Classic", "jake": "Compact"}
EXTRAS_LABELS = {"auto": "Decide from the job", "certifications": "Certifications",
                 "achievements": "Coding achievements", "both": "Both", "none": "None"}

st.session_state.setdefault("result", None)

st.title("Tailored resume")
st.caption("Paste a job description. The resume is built only from your own evidence: "
           "projects and skills are picked and ordered for the job, never invented.")

# The app cannot work without these; say so plainly instead of failing on submit.
problems = []
if not DEFAULT_EVIDENCE.exists():
    problems.append(f"Your evidence file is missing: `{DEFAULT_EVIDENCE.relative_to(ROOT)}`. "
                    "Copy `tests/fixtures/sample_evidence.yaml` there and fill it in.")
if find_compiler() is None:
    problems.append("No LaTeX compiler found. Put `tectonic.exe` in `tools/` "
                    "(see README), or install MiKTeX / TeX Live.")
for p in problems:
    st.error(p, title="Setup needed")

form_col, result_col = st.columns([2, 3], gap="large")

with form_col:
    with st.form("generate", border=True):
        jd_text = st.text_area(
            "Job description",
            height=320,
            key="jd",
            placeholder="Paste the full job posting: title, company, responsibilities, requirements…",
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
            help="Fact-checked projects from data/portfolio.db. Run analyze_github.py to create it.",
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
