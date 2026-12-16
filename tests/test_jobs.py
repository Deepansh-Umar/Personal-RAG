"""Tests for fetching job postings from links and for the application tracker.
HTTP is faked: each test hands fetch_job a getter that serves canned responses."""

import json
from pathlib import Path

import pytest

from src.jobs.fetch import Job, JobFetchError, fetch_job, html_to_text, http_get
from src.jobs.tracker import STATUSES, Tracker

DESC = "<p>We are hiring an <strong>ML intern</strong> to build models.</p>" + "<p>Python, PyTorch and SQL.</p>" * 5


def serve(routes):
    """A fake HTTP getter: exact URL -> body (dict/list as JSON, str as text)."""
    seen = []

    def get(url):
        seen.append(url)
        if url not in routes:
            raise AssertionError(f"unexpected request {url}")
        body = routes[url]
        return (json.dumps(body) if isinstance(body, (dict, list)) else body).encode()
    get.seen = seen
    return get


def test_greenhouse_link_uses_the_public_api():
    get = serve({"https://boards-api.greenhouse.io/v1/boards/acme/jobs/123": {
        "title": "ML Intern", "location": {"name": "Bengaluru"}, "company_name": "Acme AI",
        "content": "&lt;p&gt;We build &amp;amp; ship.&lt;/p&gt;" + "&lt;p&gt;Python and PyTorch.&lt;/p&gt;" * 6,
        "absolute_url": "https://job-boards.greenhouse.io/acme/jobs/123"}})
    job = fetch_job("https://job-boards.greenhouse.io/acme/jobs/123?utm=x", get=get)
    assert (job.source, job.title, job.company, job.location) == ("greenhouse", "ML Intern", "Acme AI", "Bengaluru")
    assert "We build & ship." in job.description and "<p>" not in job.description
    assert job.as_text().startswith("Title: ML Intern\nCompany: Acme AI\nLocation: Bengaluru\n\n")


def test_greenhouse_embed_link():
    get = serve({"https://boards-api.greenhouse.io/v1/boards/acme/jobs/9": {
        "title": "Intern", "content": "&lt;p&gt;" + "x " * 80 + "&lt;/p&gt;"}})
    assert fetch_job("https://boards.greenhouse.io/embed/job_app?for=acme&token=9", get=get).company == "Acme"


def test_lever_link():
    pid = "6ed76ce8-4156-4b60-b120-403538bd66cd"
    get = serve({f"https://api.lever.co/v0/postings/deep-labs/{pid}": {
        "text": "Data Intern", "categories": {"location": "Remote"},
        "descriptionPlain": "Join our data team. " * 6,
        "lists": [{"text": "Requirements", "content": "<li>SQL</li><li>Pandas</li>"}],
        "additionalPlain": "We value curiosity.", "hostedUrl": f"https://jobs.lever.co/deep-labs/{pid}"}})
    job = fetch_job(f"jobs.lever.co/deep-labs/{pid}", get=get)          # scheme is optional
    assert (job.title, job.company, job.location) == ("Data Intern", "Deep Labs", "Remote")
    assert "Requirements\n- SQL\n- Pandas" in job.description and "curiosity" in job.description


def test_ashby_link_finds_the_posting_on_the_board():
    jid = "0b5e3c1a-1111-2222-3333-444455556666"
    get = serve({"https://api.ashbyhq.com/posting-api/job-board/neo": {"jobs": [
        {"id": "other", "title": "Other"},
        {"id": jid, "title": "AI Engineer Intern", "location": "Hyderabad",
         "descriptionPlain": "Build agents. " * 12, "jobUrl": f"https://jobs.ashbyhq.com/neo/{jid}"}]}})
    job = fetch_job(f"https://jobs.ashbyhq.com/neo/{jid}", get=get)
    assert (job.title, job.location, job.source) == ("AI Engineer Intern", "Hyderabad", "ashby")


def test_ashby_closed_posting():
    get = serve({"https://api.ashbyhq.com/posting-api/job-board/neo": {"jobs": []}})
    with pytest.raises(JobFetchError, match="no longer"):
        fetch_job("https://jobs.ashbyhq.com/neo/0b5e3c1a-1111-2222-3333-444455556666", get=get)


def test_career_page_with_jsonld():
    ld = {"@context": "https://schema.org", "@graph": [{"@type": "Organization", "name": "x"}, {
        "@type": "JobPosting", "title": "Backend Intern", "description": DESC,
        "hiringOrganization": {"@type": "Organization", "name": "Example Corp"},
        "jobLocation": {"@type": "Place", "address": {"addressLocality": "Pune", "addressCountry": "IN"}}}]}
    page = f'<html><head><script type="application/ld+json">{json.dumps(ld)}</script></head><body>menu</body></html>'
    job = fetch_job("https://careers.example.com/jobs/42", get=serve({"https://careers.example.com/jobs/42": page}))
    assert (job.source, job.title, job.company, job.location) == ("jsonld", "Backend Intern", "Example Corp", "Pune, IN")
    assert "ML intern" in job.description


def test_plain_page_falls_back_to_main_text():
    page = "<html><title>SDE Intern | Foo</title><nav>Home</nav><main>" + DESC * 2 + "</main></html>"
    job = fetch_job("https://foo.example/job", get=serve({"https://foo.example/job": page}))
    assert job.source == "page" and job.title == "SDE Intern | Foo" and "Home" not in job.description


def test_javascript_only_page_asks_for_paste():
    get = serve({"https://spa.example/job/1": "<html><body><div id=root></div><script>app()</script></body></html>"})
    with pytest.raises(JobFetchError, match="paste"):
        fetch_job("https://spa.example/job/1", get=get)


@pytest.mark.parametrize("url", ["https://www.linkedin.com/jobs/view/1", "https://in.indeed.com/viewjob?jk=1",
                                 "https://www.glassdoor.co.in/job-listing/x"])
def test_sites_that_forbid_scraping_are_never_requested(url):
    get = serve({})
    with pytest.raises(JobFetchError, match="paste"):
        fetch_job(url, get=get)
    assert get.seen == []


@pytest.mark.parametrize("url", ["http://127.0.0.1:8501/", "http://localhost/", "http://192.168.1.1/admin",
                                 "file:///etc/passwd", "ftp://example.com/x"])
def test_private_addresses_and_other_schemes_are_refused(url):
    with pytest.raises(JobFetchError):
        http_get(url)


def test_html_to_text_lists_and_entities():
    assert html_to_text("<ul><li>A &amp; B</li><li>C</li></ul><script>x()</script>") == "- A & B\n- C"


# ---------------------------------------------------------------- tracker
@pytest.fixture
def tracker(tmp_path):
    t = Tracker(tmp_path / "applications.db")
    yield t
    t.close()


def test_save_job_dedupes_by_link_or_title_and_company(tracker):
    a = tracker.save_job(title="ML Intern", company="Acme", description="d", url="https://x/1")
    assert tracker.save_job(title="ML Intern (updated)", company="Acme", description="d2", url="https://x/1") == a
    b = tracker.save_job(title="SDE Intern", company="Foo", description="d")
    assert tracker.save_job(title="sde intern", company="FOO", description="d") == b
    assert a != b and len(tracker.applications()) == 2
    assert tracker.get(a)["title"] == "ML Intern (updated)"


def test_status_changes_are_recorded(tracker):
    a = tracker.save_job(title="T", company="C", description="d", matched=["Python"], gaps=["Go"])
    tracker.set_status(a, "applied")
    tracker.set_status(a, "applied")                 # no duplicate history entry
    tracker.set_status(a, "interviewing")
    assert [h["status"] for h in tracker.history(a)] == ["saved", "applied", "interviewing"]
    app = tracker.get(a)
    assert app["applied_at"] and app["matched"] == ["Python"] and app["gaps"] == ["Go"]
    assert tracker.counts()["interviewing"] == 1 and set(tracker.counts()) == set(STATUSES)
    with pytest.raises(ValueError):
        tracker.set_status(a, "ghosted")


def test_resume_files_are_kept_with_the_application(tracker, tmp_path):
    pdf, tex = tmp_path / "r.pdf", tmp_path / "r.tex"
    pdf.write_bytes(b"%PDF-1.7 first")
    tex.write_text("tex", encoding="utf-8")
    a = tracker.save_job(title="T", company="C", description="d")
    tracker.attach_resume(a, pdf, tex)
    pdf.write_bytes(b"%PDF-1.7 regenerated later")      # the original file changes afterwards
    stored = tracker.resume_path(a)
    assert stored and stored.read_bytes() == b"%PDF-1.7 first"
    tracker.delete(a)
    assert not stored.exists() and tracker.applications() == []


def test_answer_bank_updates_and_finds_similar_questions(tracker):
    vecs = {"Why do you want to join us?": [1.0, 0.0], "Why are you interested in joining?": [0.95, 0.31],
            "What is your greatest weakness?": [0.0, 1.0]}
    embed = vecs.__getitem__
    a = tracker.save_job(title="T", company="Acme", description="d")
    first = tracker.save_answer("Why do you want to join us?", "Because X.", a, embed)
    assert tracker.save_answer("Why do you want to join us?", "Because X and Y.", a, embed) == first
    tracker.save_answer("What is your greatest weakness?", "Overthinking.", None, embed)
    assert len(tracker.answers()) == 2 and tracker.answers(a)[0]["answer"] == "Because X and Y."
    sim = tracker.similar_answers("Why are you interested in joining?", embed)
    assert [s.answer for s in sim] == ["Because X and Y."] and sim[0].company == "Acme"
    tracker.delete(a)                                    # answers outlive a deleted application
    assert len(tracker.answers()) == 2


def test_job_as_text_without_header_fields():
    assert Job("", "", "", "u", "page", "body").as_text() == "\n\nbody"
