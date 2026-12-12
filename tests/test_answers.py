"""Tests for the application-answer assistant: chunking, indexing, retrieval, facts,
answer checks and job-description import. A hashing embedder and a fake LLM keep
them fast and offline; the vector store is a real Chroma folder in tmp_path."""

import hashlib
import io
import math
import re
import zipfile
from pathlib import Path

import pytest
import yaml

from src.answers.answer import answer_question, check_answer
from src.answers.chunks import Chunk, align_sources, evidence_chunks, project_chunks, split_text
from src.answers.evaluate import evaluate
from src.answers.facts import match_fact
from src.answers.index import ChromaStore, Hit, bm25_rank, build_index, search, tokens
from src.jd_import import JDImportError, extract_text

FIXTURE = Path(__file__).parent / "fixtures" / "sample_evidence.yaml"


class HashEmbedder:
    """Bag of hashed words: similar wording gives similar vectors."""
    name = "hash-test"

    def _vec(self, text):
        v = [0.0] * 64
        for w in re.findall(r"[a-z]+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_docs(self, texts):
        self.calls = getattr(self, "calls", 0) + len(texts)
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeLLM:
    label = "fake"

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def json(self, prompt, system="", timeout=0):
        self.prompts.append(prompt)
        return self.reply


def chunk(cid, text, source="repo-a", kind="readme"):
    return Chunk(id=cid, text=text, source=source, kind=kind, title=source)


@pytest.fixture
def evidence():
    return yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture
def store(tmp_path):
    return ChromaStore(tmp_path / "vectors", user="alex-example", embedding_model="hash-test")


# ---------------------------------------------------------------- chunking
def test_split_text_respects_size_and_keeps_everything():
    text = "# Title\n\n" + "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(12))
    parts = split_text(text, max_chars=400, overlap=50)
    assert len(parts) > 3 and all(len(p) <= 400 for p in parts)
    for i in range(12):
        assert any(f"Paragraph {i} " in p for p in parts)


def test_split_text_cuts_a_huge_paragraph_with_overlap():
    parts = split_text("x" * 2000, max_chars=500, overlap=100)
    assert len(parts) >= 4 and all(len(p) <= 500 for p in parts)


def test_evidence_chunks_never_index_contact_details(evidence):
    text = "\n".join(c.text for c in evidence_chunks(evidence))
    for secret in ("alex@example.com", "555 0100", evidence["profile"]["name"]):
        assert secret not in text
    assert "{'text'" not in text                       # bullets rendered as text, not dicts
    assert "AI Engineering Intern at Example Labs" in text


def test_resume_projects_are_attributed_to_their_repository(evidence):
    sources = {c.title: c.source for c in evidence_chunks(evidence) if "Project (from my resume)" in c.text}
    assert sources["Parking Manager"] == "parking"
    assert sources["Portfolio Site"] == "resume"            # no GitHub link


def test_align_sources_matches_renamed_or_misspelt_repos():
    cs = [chunk("1", "x", source="URL-Shortener"), chunk("2", "y", source="parking"),
          chunk("3", "z", source="resume"), chunk("4", "w", source="unrelated-thing")]
    align_sources(cs, ["URL-shortner", "Parking", "other"])
    assert [c.source for c in cs] == ["URL-shortner", "Parking", "resume", "unrelated-thing"]


def test_project_chunks_use_only_verified_bullets():
    p = {"name": "parking", "display_title": "Parking Manager", "url": "u", "analyzed": True,
         "summary": "A booking system.", "features": ["booking"], "techniques": [],
         "tech": {"Flask": {"status": "confirmed"}, "PostgreSQL": {"status": "declared"}},
         "bullets": [{"text": "Built X", "verified": 1}, {"text": "Claimed Y", "verified": 0}]}
    scan = {"readme": "# Parking\n\nBook a spot.", "notebook_markdown": "",
            "excerpts": [{"path": "app.py", "code": "from flask import Flask"}]}
    cs = project_chunks(p, scan)
    analysis = next(c for c in cs if c.kind == "analysis")
    assert "Built X" in analysis.text and "Claimed Y" not in analysis.text
    assert "Flask" in analysis.text and "PostgreSQL" not in analysis.text
    assert {c.kind for c in cs} == {"analysis", "readme", "code"}
    scan["excerpts"].append({"path": "dist/bundle.js", "code": "var a=" + "x," * 600})
    assert not any(c.path == "dist/bundle.js" for c in project_chunks(p, scan))
    assert all(c.text.startswith("Project: Parking Manager") for c in cs)


# ---------------------------------------------------------------- index + retrieval
def test_build_index_is_incremental(store):
    emb = HashEmbedder()
    cs = [chunk("a:0", "Redis caching for fast lookups"), chunk("b:0", "Logistic regression model", "repo-b")]
    assert build_index(cs, store, emb)["embedded"] == 2
    assert build_index(cs, store, emb)["embedded"] == 0                 # nothing changed
    cs[1] = chunk("b:0", "Logistic regression model with scaling", "repo-b")
    cs.append(chunk("c:0", "Vue frontend", "repo-c"))
    stats = build_index(cs, store, emb)
    assert (stats["embedded"], stats["unchanged"]) == (2, 1)
    stats = build_index(cs[:1], store, emb)
    assert stats["removed"] == 2 and store.count() == 1


def test_metadata_change_alone_is_reindexed(store):
    emb = HashEmbedder()
    build_index([chunk("a:0", "same text", source="resume")], store, emb)
    assert build_index([chunk("a:0", "same text", source="parking")], store, emb)["embedded"] == 1
    assert store.documents()[0].source == "parking"


def test_hybrid_search_finds_exact_terms_and_caps_per_repo(store):
    emb = HashEmbedder()
    cs = [chunk(f"big:{i}", f"General notes about the project part {i}", "big") for i in range(6)]
    cs.append(chunk("jwt:0", "Implemented JWT authentication for the REST API", "auth-repo"))
    build_index(cs, store, emb)
    hits = search("JWT authentication", store, emb, k=4, per_source=2)
    assert hits[0].source == "auth-repo"
    assert sum(h.source == "big" for h in hits) <= 2


def test_tokens_and_bm25():
    assert "api" in tokens("REST APIs") and "the" not in tokens("the API")
    docs = [Hit("1", "Redis cache layer", "a", "readme", "a", "", "", 0),
            Hit("2", "Pandas data cleaning", "b", "readme", "b", "", "", 0)]
    assert [h.id for h in bm25_rank("redis", docs)] == ["1"]


def test_users_get_separate_collections(tmp_path):
    emb = HashEmbedder()
    a = ChromaStore(tmp_path / "v", user="alice", embedding_model="hash-test")
    b = ChromaStore(tmp_path / "v", user="bob", embedding_model="hash-test")
    build_index([chunk("x:0", "alice's private project")], a, emb)
    assert a.count() == 1 and b.count() == 0


def test_evaluate_metrics(store):
    emb = HashEmbedder()
    build_index([chunk("a:0", "Redis caching layer", "cache-repo"),
                 chunk("b:0", "Pandas data cleaning", "data-repo")], store, emb)
    r = evaluate([{"q": "Redis caching", "expect": ["cache-repo"]},
                  {"q": "Kubernetes clusters", "expect": ["missing-repo"]}], store, emb, k=1)
    assert r["hit"] == 0.5 and r["mrr"] == 0.5


# ---------------------------------------------------------------- facts
@pytest.mark.parametrize("q,key", [
    ("What is your notice period?", "notice_period"),
    ("What are your salary expectations?", "expected_salary"),
    ("Expected stipend per month", "expected_salary"),
    ("What is your current CTC?", "current_salary"),
    ("When can you start?", "start_date"),
    ("Will you require visa sponsorship?", "work_authorization"),
    ("Are you willing to relocate to Bangalore?", "relocation"),
    ("Are you open to working on-site?", "work_mode"),
    ("Describe a project you are proud of.", None),
    ("Tell us about a remote team you collaborated with.", None),
    ("What tools are available in your stack?", None),
])
def test_match_fact(q, key):
    got = match_fact(q)
    assert (got[0] if got else None) == key


def test_facts_are_answered_verbatim_and_never_generated(tmp_path, store):
    facts = tmp_path / "facts.yaml"
    facts.write_text('notice_period: "Immediately available"\nexpected_salary: ""\n', encoding="utf-8")
    llm = FakeLLM({"answer": "should not be called"})
    a = answer_question("What is your notice period?", store, HashEmbedder(), llm, facts_path=facts)
    assert (a.kind, a.text) == ("fact", "Immediately available")
    b = answer_question("What are your salary expectations?", store, HashEmbedder(), llm, facts_path=facts)
    assert b.kind == "missing_fact" and "expected_salary" in b.missing
    assert llm.prompts == []


# ---------------------------------------------------------------- answers
def test_answer_cites_sources_and_flags_unsupported_claims(store):
    emb = HashEmbedder()
    build_index([chunk("u:0", "URL shortener with Redis caching; redirects take under 15 ms", "url-repo")],
                store, emb)
    llm = FakeLLM({"answer": "I cut redirect time to 15 ms with Redis [1] and served 10000 users on PostgreSQL.",
                   "sources": [1, 7, "x"], "insufficient": False, "missing": ""})
    a = answer_question("Describe a project where you used caching", store, emb, llm,
                        confirmed_tech={"Redis", "Flask"})
    assert a.kind == "rag" and [h.source for h in a.sources] == ["url-repo"]     # bad indices dropped
    assert "[1]" not in a.text
    joined = " ".join(a.warnings)
    assert "10000" in joined and "15" not in joined.split("sources:")[-1]
    assert "PostgreSQL" in joined and "Redis" not in joined


def test_answer_reports_missing_evidence(store):
    emb = HashEmbedder()
    build_index([chunk("a:0", "A CGPA calculator in JavaScript", "calc")], store, emb)
    llm = FakeLLM({"answer": "I have not led a team yet.", "sources": [1], "insufficient": True,
                   "missing": "an example of leading a team"})
    a = answer_question("Tell us about a time you led a team", store, emb, llm)
    assert a.missing == "an example of leading a team"
    assert a.warnings[0].startswith("Your evidence only partly covers")


def test_answer_without_index_or_llm(store, tmp_path):
    emb = HashEmbedder()
    assert answer_question("Describe a project", store, emb, None).kind == "no_index"
    build_index([chunk("a:0", "Some project")], store, emb)
    a = answer_question("Describe a project", store, emb, None)
    assert a.text == "" and a.retrieved


def test_check_answer_length_and_hugging_face_prefix():
    w = check_answer("word " * 50 + "using Hugging Face", [], "q", "", limit=20,
                     confirmed_tech={"Hugging Face Transformers"})
    assert any("words" in x for x in w)
    assert not any("Hugging Face" in x for x in w)


# ---------------------------------------------------------------- JD import
def _docx(paragraphs):
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", f'<w:document xmlns:w="x"><w:body>{body}</w:body></w:document>')
    return buf.getvalue()


def test_import_docx_html_tex_and_text():
    jd = extract_text("jd.docx", _docx(["ML Engineer Intern", "Requirements: Python &amp; PyTorch experience"]))
    assert "ML Engineer Intern\nRequirements: Python & PyTorch" in jd
    html = extract_text("jd.html", b"<html><style>x{}</style><h1>Backend Intern</h1><ul><li>Flask</li>"
                                   b"<li>PostgreSQL and Redis experience</li></ul></html>")
    assert "Backend Intern" in html and "- Flask" in html and "style" not in html
    tex = extract_text("jd.tex", rb"\section{Data Analyst} \textbf{SQL} and Python % comment" + b"\nDashboards in Power BI")
    assert "Data Analyst" in tex and "comment" not in tex
    assert extract_text("jd.md", "Café role: Python developer wanted".encode()) .startswith("Café")


def test_import_rejects_unsupported_and_empty_files():
    with pytest.raises(JDImportError):
        extract_text("jd.exe", b"MZ....")
    with pytest.raises(JDImportError):
        extract_text("jd.txt", b"   ")
    with pytest.raises(JDImportError):
        extract_text("jd.docx", b"not a zip")
