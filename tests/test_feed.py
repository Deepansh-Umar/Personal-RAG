"""Tests for the internship finder: board listing, India/role classification, scam
signs, scoring and the feed's refresh bookkeeping. HTTP is faked throughout."""

import json

import pytest

from src.jobs.boards import (Posting, detect_source, list_ashby, list_greenhouse, list_lever, list_sitemap,
                             list_smartrecruiters)
from src.jobs.fetch import JobFetchError
from src.jobs.feed import Feed, cities, is_india, is_tech, kind_of, match, scam_signals


def serve(routes):
    seen = []

    def get(url):
        seen.append(url)
        if url not in routes:
            raise JobFetchError(f"404 {url}")
        body = routes[url]
        return (json.dumps(body) if isinstance(body, (dict, list)) else body).encode()
    get.seen = seen
    return get


# ---------------------------------------------------------------- classification
@pytest.mark.parametrize("loc,remote,desc,expected", [
    ("Bengaluru, Karnataka, India", False, "", True),
    ("Bangalore", False, "", True),
    ("Gurgaon | Remote", False, "", True),
    ("Indianapolis, Indiana", False, "", False),
    ("Remote", True, "Open to candidates based in India (IST hours)", True),
    ("Remote", True, "US only", False),
    ("London, UK", False, "", False),
])
def test_is_india(loc, remote, desc, expected):
    assert is_india(loc, remote, desc) is expected


def test_cities_are_canonical():
    assert cities("Bangalore | Gurgaon | New Delhi | Bengaluru") == ["Bengaluru", "Delhi", "Gurugram"]


@pytest.mark.parametrize("title,desc,expected", [
    ("Software Engineering Intern", "", "internship"),
    ("Summer Internship 2027 - Technology", "", "internship"),
    ("Graduate Trainee Engineer", "", "internship"),
    ("SDE I", "", "entry"),
    ("Associate Data Scientist", "", "entry"),
    ("Backend Engineer", "We hire freshers and 2026 graduates", "entry"),
    ("Backend Engineer", "3+ years of experience", None),
    ("Python SDE-III", "", None),
    ("SOC L3 Analyst", "", None),
    ("Sr. Executive - Training Academy & Trainee Engagement", "", None),
    ("Internal Controls Performance Controller", "", None),
    ("International Sales Manager", "", None),
])
def test_kind_of(title, desc, expected):
    assert kind_of(title, desc) == expected


@pytest.mark.parametrize("title,expected", [
    ("AI Researcher Intern", True), ("Security Engineer Intern", True), ("Associate SDE", True),
    ("Talent Acquisition Intern - IT Recruitment", False), ("Legal Intern", False),
    ("Content - Intern", False), ("Product Design Intern", True),
])
def test_is_tech(title, expected):
    assert is_tech(title) is expected


def test_scam_signals():
    bad = ("Work from home data entry internship! Pay a registration fee of ₹1,999 to join. "
           "Send your Aadhaar and apply on WhatsApp to hr.hiring.team@gmail.com")
    flags = scam_signals(bad)
    assert len(flags) >= 4 and any("fee" in f for f in flags)
    assert scam_signals("Build ML pipelines in Python with our data team in Bengaluru. Stipend: ₹40,000/month.") == []


def test_match_is_smoothed():
    vocab = {"python": "Python", "pytorch": "PyTorch", "sql": "SQL"}
    one = match("We need Python.", vocab)
    assert one.matched == ["Python"] and one.score < 1.0
    many = match("Python, PyTorch, SQL and Kubernetes", vocab)
    assert many.score > match("Kubernetes, Go, Rust and Python", vocab).score


# ---------------------------------------------------------------- boards
def test_list_greenhouse():
    get = serve({
        "https://boards-api.greenhouse.io/v1/boards/acme/jobs?content=true": {"jobs": [
            {"title": "ML Intern", "absolute_url": "https://x/1", "location": {"name": "Bengaluru"},
             "offices": [{"name": "Pune"}], "first_published": "2026-12-01T10:00:00Z",
             "content": "&lt;p&gt;Python&lt;/p&gt;"}]},
        "https://boards-api.greenhouse.io/v1/boards/acme": {"name": "Acme AI"}})
    p = list_greenhouse("acme", get)[0]
    assert (p.company, p.location, p.posted_at, p.description) == ("Acme AI", "Bengaluru | Pune", "2026-12-01", "Python")


def test_list_lever_and_ashby():
    lever = serve({"https://api.lever.co/v0/postings/fam-pay?mode=json": [
        {"text": "Security Intern", "hostedUrl": "https://l/1", "createdAt": 1764547200000,
         "categories": {"location": "Bengaluru", "allLocations": ["Bengaluru", "Remote"]},
         "descriptionPlain": "Pentesting.", "lists": [{"text": "You have", "content": "<li>Linux</li>"}]}]})
    p = list_lever("fam-pay", lever)[0]
    assert (p.company, p.location, p.posted_at) == ("Fam Pay", "Bengaluru | Remote", "2025-12-01")
    assert "- Linux" in p.description
    ashby = serve({"https://api.ashbyhq.com/posting-api/job-board/neo": {"jobs": [
        {"title": "AI Intern", "jobUrl": "https://a/1", "location": "Remote", "isRemote": True,
         "secondaryLocations": [{"location": "Hyderabad"}], "descriptionPlain": "Agents."},
        {"title": "Hidden", "jobUrl": "https://a/2", "isListed": False}]}})
    posts = list_ashby("neo", ashby)
    assert len(posts) == 1 and posts[0].location == "Remote | Hyderabad" and posts[0].remote


def test_list_smartrecruiters_fetches_details_only_for_wanted_unseen_titles():
    base = "https://api.smartrecruiters.com/v1/companies/Acme/postings"
    get = serve({
        f"{base}?country=in&limit=100&offset=0": {"totalFound": 3, "content": [
            {"id": "1", "name": "Data Intern", "location": {"city": "Pune", "country": "in"}, "ref": f"{base}/1",
             "releasedDate": "2026-12-05T00:00:00Z", "company": {"name": "Acme"}},
            {"id": "2", "name": "Senior Manager", "location": {"city": "Pune", "country": "in"}, "ref": f"{base}/2"},
            {"id": "3", "name": "ML Intern", "location": {"city": "Pune", "country": "in"}, "ref": f"{base}/3"}]},
        f"{base}/1": {"jobAd": {"sections": {"jobDescription": {"text": "<p>SQL and Python</p>"}}}}})
    posts = list_smartrecruiters("Acme", get, wanted=lambda t: "Intern" in t,
                                 seen=lambda url: url.endswith("/3"))
    assert [p.location for p in posts] == ["Pune | India"] * 3
    assert posts[0].description == "SQL and Python" and posts[0].url == "https://jobs.smartrecruiters.com/Acme/1"
    assert f"{base}/2" not in get.seen and f"{base}/3" not in get.seen


SITEMAP = """<?xml version="1.0"?><urlset>
<url><loc>https://careers.bank.example/en/jobs/r-1/2027-technology-summer-internship/</loc></url>
<url><loc>https://careers.bank.example/en/jobs/r-2/senior-vice-president-risk/</loc></url>
<url><loc>https://careers.bank.example/fr/jobs/r-1/2027-technology-summer-internship/</loc></url>
<url><loc>https://careers.bank.example/en/about/</loc></url></urlset>"""
JOB_PAGE = ('<script type="application/ld+json">' + json.dumps({
    "@type": "JobPosting", "title": "2027 Technology Summer Internship", "datePosted": "2026-12-10T00:00:00+00:00",
    "hiringOrganization": {"name": "Example Bank"}, "description": "&lt;p&gt;Java and Python&lt;/p&gt;",
    "jobLocation": [{"address": [{"addressLocality": "Hyderabad", "addressCountry": "India"}]}]}) + "</script>")


def test_list_sitemap_reads_only_candidate_pages_once_and_respects_robots():
    routes = {"https://careers.bank.example/robots.txt": "User-agent: *\nAllow: /",
              "https://careers.bank.example/sitemap.xml": SITEMAP,
              "https://careers.bank.example/en/jobs/r-1/2027-technology-summer-internship/": JOB_PAGE}
    get = serve(routes)
    posts = list_sitemap("https://careers.bank.example/sitemap.xml", "Bank", r"/en/jobs/r-\d+/", "intern",
                         get=get, delay=0)
    assert len(posts) == 1
    p = posts[0]
    assert (p.title, p.company, p.location, p.posted_at) == ("2027 Technology Summer Internship", "Example Bank",
                                                             "Hyderabad, India", "2026-12-10")
    assert not any("senior-vice-president" in u for u in get.seen)          # never opened
    again = list_sitemap("https://careers.bank.example/sitemap.xml", "Bank", r"/en/jobs/r-\d+/", "intern",
                         get=get, delay=0, seen=lambda u: True)
    assert again == []
    routes["https://careers.bank.example/robots.txt"] = "User-agent: *\nDisallow: /"
    with pytest.raises(JobFetchError, match="robots"):
        list_sitemap("https://careers.bank.example/sitemap.xml", "Bank", r"/jobs/", "intern", get=serve(routes))


@pytest.mark.parametrize("link,kind,ref", [
    ("https://job-boards.greenhouse.io/groww/jobs/123", "greenhouse", "groww"),
    ("boards.greenhouse.io/embed/job_app?for=acme&token=1", "greenhouse", "acme"),
    ("https://jobs.lever.co/meesho", "lever", "meesho"),
    ("https://api.lever.co/v0/postings/paytm?mode=json", "lever", "paytm"),
    ("https://jobs.ashbyhq.com/sarvam/abc", "ashby", "sarvam"),
    ("https://jobs.smartrecruiters.com/BoschGroup/7440", "smartrecruiters", "BoschGroup"),
    ("https://www.wellsfargojobs.com/sitemap.xml", "sitemap", "https://www.wellsfargojobs.com/sitemap.xml"),
])
def test_detect_source(link, kind, ref):
    assert detect_source(link) == {"kind": kind, "ref": ref}


def test_detect_source_unknown():
    assert detect_source("https://careers.example.com/jobs") is None


# ---------------------------------------------------------------- feed
def fake_lister(batches):
    """Each call returns the next batch for that source ref."""
    def lister(kind, ref, company="", options=None, seen=None, log=None):
        batch = batches[ref].pop(0)
        if isinstance(batch, Exception):
            raise batch
        return batch
    return lister


def post(n, title="ML Intern", loc="Bengaluru", desc="Python and PyTorch"):
    return Posting(url=f"https://x/{n}", title=title, company="Acme", location=loc, source="lever", description=desc)


def test_feed_refresh_tracks_new_open_closed_and_dismissed(tmp_path):
    feed = Feed(tmp_path / "f.db")
    feed.add_source("Acme", "lever", "acme")
    feed.add_source("Broken", "lever", "broken")
    vocab = {"python": "Python"}
    lister = fake_lister({
        "acme": [[post(1), post(2, "Senior ML Engineer"), post(3, loc="Berlin"), post(4, "SDE I")],
                 [post(1)]],
        "broken": [JobFetchError("boom"), []]})
    t1 = feed.refresh(vocab, log=lambda s: None, lister=lister)
    assert (t1["new"], t1["open"], t1["failed"]) == (2, 2, 1)
    assert [p["title"] for p in feed.postings()] == ["ML Intern"]
    assert {p["title"] for p in feed.postings(("internship", "entry"))} == {"ML Intern", "SDE I"}
    assert feed.postings()[0]["matched"] == ["Python"] and feed.postings()[0]["cities"] == ["Bengaluru"]
    assert next(s for s in feed.sources() if s["company"] == "Broken")["last_error"] == "boom"

    t2 = feed.refresh(vocab, log=lambda s: None, lister=lister)
    assert (t2["new"], t2["closed"]) == (0, 1)                     # SDE I is no longer listed
    assert feed.postings(("internship", "entry"))[0]["title"] == "ML Intern"

    feed.dismiss("https://x/1")
    assert feed.postings() == [] and len(feed.postings(include_dismissed=True)) == 1


def test_feed_seed_and_source_management(tmp_path):
    seed = tmp_path / "sources.yaml"
    seed.write_text("- {company: Acme, kind: lever, ref: acme}\n- {company: Neo, kind: ashby, ref: neo}\n",
                    encoding="utf-8")
    feed = Feed(tmp_path / "f.db")
    assert feed.seed(seed) == 2 and feed.seed(seed) == 0          # each starter is offered once
    sid = feed.sources()[0]["id"]
    feed.set_enabled(sid, False)
    assert not feed.sources()[0]["enabled"]
    assert feed.add_source("Acme", "lever", "acme") == sid        # no duplicates
    feed.remove_source(sid)
    assert [s["company"] for s in feed.sources()] == ["Neo"]
