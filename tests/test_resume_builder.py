import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import resume_builder as rb

FIXTURE = Path(__file__).parent / "fixtures" / "sample_evidence.yaml"

ML_JD = """Job Title: Machine Learning Intern
Company: Acme AI
We need Python, PyTorch and NLP experience. RAG with LLMs is a plus.
Kubernetes knowledge preferred."""


@pytest.fixture
def ev():
    return rb.load_evidence(FIXTURE, portfolio_db=None)


def test_jd_analysis_matches_candidate_skills_and_reports_gaps(ev):
    jd = rb.analyze_jd(ML_JD, rb.candidate_vocabulary(ev))
    assert jd.title == "Machine Learning Intern"
    assert jd.company == "Acme AI"
    assert {"python", "pytorch", "nlp", "rag", "llm"} <= jd.matched
    assert "kubernetes" in jd.gaps
    assert "kubernetes" not in jd.matched


def test_relevant_project_ranked_first(ev):
    vocab = rb.candidate_vocabulary(ev)
    jd = rb.analyze_jd(ML_JD, vocab)
    _, projects = rb.build_entries(ev, jd)
    assert projects[0].title == "Sentiment Classifier"
    assert projects[0].tech[0] in ("Python", "PyTorch")


def test_latex_escaping():
    assert rb.tex("R&D 50% $5 #1 a_b") == r"R\&D 50\% \$5 \#1 a\_b"
    assert rb.tex("2023 – 2027 \U0001F680") == "2023 -- 2027"


def test_rewrite_guardrails():
    terms = rb.COMMON_JD_TERMS + ["pytorch"]
    orig = "Fine-tuned a PyTorch classifier reaching 91% F1."
    assert rb.check_rewrite(orig, "Fine-tuned PyTorch classifier to 91% F1.", ["PyTorch"], terms) is None
    assert "numbers" in rb.check_rewrite(orig, "Fine-tuned PyTorch classifier to 95% F1.", ["PyTorch"], terms)
    assert "skills" in rb.check_rewrite(orig, "Fine-tuned a PyTorch classifier on Kubernetes, 91% F1.", ["PyTorch"], terms)


def test_render_contains_no_placeholders_and_escapes(ev, tmp_path):
    vocab = rb.candidate_vocabulary(ev)
    jd = rb.analyze_jd(ML_JD, vocab)
    exps, projs = rb.build_entries(ev, jd)
    out = rb.render_latex(ev, exps, projs, rb.skills_section(vocab, jd), rb.Layout())
    assert "%%" not in out
    assert r"Flask \& SQLite" in out
    assert r"pandas\_reports\_v2 \#notes" in out
    assert "Alex Example" in out
    assert out.count(r"\begin{resumeBullets}") == out.count(r"\end{resumeBullets}") > 0


def test_build_without_compiler_writes_tex(tmp_path):
    r = rb.build_resume(ML_JD, out_dir=tmp_path, evidence_path=FIXTURE, compile_it=False, portfolio_db=None)
    assert r.tex_path.exists()
    assert r.pdf_path is None
    assert r.projects[0] == "Sentiment Classifier"


@pytest.mark.skipif(rb.find_compiler() is None, reason="no LaTeX compiler installed")
def test_build_compiles_to_one_page_pdf(tmp_path):
    r = rb.build_resume(ML_JD, out_dir=tmp_path, evidence_path=FIXTURE, portfolio_db=None)
    assert r.pdf_path and r.pdf_path.exists(), r.log
    assert r.pages == 1


@pytest.mark.parametrize("style", ["classic", "jake"])
@pytest.mark.skipif(rb.find_compiler() is None, reason="no LaTeX compiler installed")
def test_both_templates_compile(tmp_path, style):
    r = rb.build_resume(ML_JD, out_dir=tmp_path, evidence_path=FIXTURE, portfolio_db=None,
                        template_path=rb.TEMPLATES[style])
    assert r.pdf_path and r.pages == 1, r.log


def test_skill_groups_keep_your_wording_and_put_jd_matches_first(ev):
    vocab = rb.candidate_vocabulary(ev)
    jd = rb.analyze_jd(ML_JD, vocab)
    rows = rb.skills_section(vocab, jd, groups={"Programming": ["SQL", "Python"],
                                                "Machine Learning": ["Feature Engineering", "PyTorch"]})
    assert rows == [("Programming", ["Python", "SQL"]), ("Machine Learning", ["PyTorch", "Feature Engineering"])]


def _extras(ev, jd_text, mode="auto"):
    jd = rb.analyze_jd(jd_text, rb.candidate_vocabulary(ev))
    return [(e.title, e.items) for e in rb.choose_extras(ev, jd, mode)]


def test_sde_job_gets_coding_achievements(ev):
    out = dict(_extras(ev, "Software Engineer. Strong data structures and algorithms; coding round on LeetCode-style problems."))
    assert "Coding Achievements" in out


def test_ml_job_gets_only_relevant_certifications(ev):
    out = dict(_extras(ev, "Machine Learning Intern. Python and scikit-learn required."))
    assert out["Certifications"] == ["Machine Learning Foundations -- Example Online"]
    assert "Coding Achievements" not in out


def test_unrelated_job_gets_no_closing_section(ev):
    assert _extras(ev, "Marketing associate for social media campaigns and brand partnerships.") == []


def test_extras_override(ev):
    assert _extras(ev, "Marketing associate for social media campaigns.", mode="both")
    assert _extras(ev, "Software Engineer, algorithms.", mode="none") == []
