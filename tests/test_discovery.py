"""Tests for Workday boards, the DebugWithShubham list, discovering company boards from a
curated list, and matching by meaning (requirements against your evidence). HTTP and the
embedding model are faked throughout."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from src.jobs import boards
from src.jobs.boards import (Posting, _india_facet, _posted_on, boards_in, detect_source, list_debugwithshubham,
                             list_workday)
from src.jobs.feed import Feed, cities, clean_company, is_india, scam_signals
from src.jobs.fetch import JobFetchError, fetch_job
from src.jobs.understand import Evidence, combined_score, requirement_lines, verify_profile


def serve(routes):
    seen = []

    def get(url):
        seen.append(url)
        if url not in routes:
            raise JobFetchError(f"the site answered 404 Not Found ({url})")
        body = routes[url]
        return (json.dumps(body) if isinstance(body, (dict, list)) else body).encode()
    get.seen = seen
    return get


# ---------------------------------------------------------------- Workday
WD = "https://acme.wd5.myworkdayjobs.com"
API = f"{WD}/wday/cxs/acme/Careers"
FACETS = [{"facetParameter": "locationMainGroup", "values": [
    {"facetParameter": "locationCountry", "values": [
        {"descriptor": "United States", "id": "us1", "count": 50},
        {"descriptor": "India", "id": "in1", "count": 3}]}]}]


def test_india_facet_found_in_nested_groups():
    assert _india_facet(FACETS) == ("locationCountry", "in1")
    assert _india_facet([{"facetParameter": "jobFamily", "values": [{"descriptor": "Sales", "id": "s"}]}]) is None


def test_posted_on():
    today = datetime(2026, 12, 13, tzinfo=timezone.utc)
    assert _posted_on("Posted Today", today) == "2026-12-13"
    assert _posted_on("Posted Yesterday", today) == "2026-12-12"
    assert _posted_on("Posted 30+ Days Ago", today) == "2026-11-13"
    assert _posted_on("", today) == ""


def workday_routes():
    return {f"{WD}/robots.txt": "User-agent: *\nAllow: /Careers/\nDisallow: /internal/\n",
            f"{API}/job/Hyderabad/Software-Intern_R1": {"jobPostingInfo": {
                "title": "Software Intern", "jobDescription": "<p>Build services in <b>Python</b>.</p>" * 10,
                "location": "Hyderabad", "additionalLocations": ["Bengaluru"], "country": {"descriptor": "India"},
                "remoteType": "Hybrid"}}}


def test_list_workday_filters_to_india_and_reads_details_once():
    posts_sent = []

    def post(url, payload):
        posts_sent.append(payload)
        if not payload["appliedFacets"]:
            return {"total": 53, "facets": FACETS, "jobPostings": []}
        return {"total": 2, "jobPostings": [
            {"title": "Software Intern", "externalPath": "/job/Hyderabad/Software-Intern_R1",
             "locationsText": "2 Locations", "postedOn": "Posted Today"},
            {"title": "Director, Sales", "externalPath": "/job/Mumbai/Director_R2",
             "locationsText": "Mumbai", "postedOn": "Posted 3 Days Ago"}]}

    get = serve(workday_routes())
    out = list_workday("acme.wd5/Careers", get, post, wanted=lambda t: "intern" in t.lower(), delay=0)
    assert posts_sent[1]["appliedFacets"] == {"locationCountry": ["in1"]}
    assert [p.title for p in out] == ["Software Intern", "Director, Sales"]
    intern, director = out
    assert intern.url == f"{WD}/en-US/Careers/job/Hyderabad/Software-Intern_R1"
    assert "Python" in intern.description and intern.location == "Hyderabad | Bengaluru | India"
    assert director.description == "" and director.location == "Mumbai | India"     # not a wanted title
    # already seen: no details request
    get2 = serve(workday_routes())
    list_workday("acme.wd5/Careers", get2, post, wanted=lambda t: True, seen=lambda u: True, delay=0)
    assert not any("/job/" in u for u in get2.seen)


def test_list_workday_respects_robots_and_checks_ref():
    get = serve({f"{WD}/robots.txt": "User-agent: *\nDisallow: /Careers/\n"})
    with pytest.raises(JobFetchError, match="robots"):
        list_workday("acme.wd5/Careers", get, lambda u, p: {}, delay=0)
    with pytest.raises(JobFetchError, match="tenant.wd5"):
        list_workday("not a ref", get, lambda u, p: {}, delay=0)


def test_fetch_job_reads_workday_and_reports_closed_postings():
    get = serve(workday_routes())
    job = fetch_job(f"{WD}/en-US/Careers/job/Hyderabad/Software-Intern_R1", get)
    assert (job.title, job.company, job.source) == ("Software Intern", "Acme", "workday")
    with pytest.raises(JobFetchError, match="closed"):
        fetch_job(f"{WD}/Careers/job/Pune/Gone_R9", get)


def test_fetch_job_reads_smartrecruiters_links():
    get = serve({"https://api.smartrecruiters.com/v1/companies/Acme/postings/744000123456": {
        "name": "Data Intern", "company": {"name": "Acme Ltd"}, "location": {"city": "Hyderabad", "country": "in"},
        "jobAd": {"sections": {"jobDescription": {"text": "<p>" + "SQL and Python. " * 10 + "</p>"}}}}})
    job = fetch_job("https://jobs.smartrecruiters.com/Acme/744000123456-data-intern", get)
    assert (job.title, job.company, job.location) == ("Data Intern", "Acme Ltd", "Hyderabad, IN")


@pytest.mark.parametrize("link,kind,ref", [
    ("https://zoetis.wd5.myworkdayjobs.com/en-US/zoetis_intl/job/Hyderabad/Intern_JR1", "workday", "zoetis.wd5/zoetis_intl"),
    ("https://visa.wd5.myworkdayjobs.com/Visa_Early_Careers/job/IN/SW-Engineer_REF1", "workday", "visa.wd5/Visa_Early_Careers"),
    ("https://debugwithshubham.com/jobs", "debugwithshubham", boards.DWS_API),
])
def test_detect_new_sources(link, kind, ref):
    assert detect_source(link) == {"kind": kind, "ref": ref}


# ---------------------------------------------------------------- DebugWithShubham
def dws_item(n, role, company, url, job_type="Internship", days_ago=1, location="Hyderabad ", batch="Batch: 2027"):
    posted = (datetime.now(timezone.utc) - timedelta(days=days_ago)).strftime("%Y-%m-%dT%H:%M:%S")
    return {"id": str(n), "company_name": company, "role": role, "location": location, "experience": batch,
            "salary": "Stipend: 80,000 ", "apply_url": url + " ", "job_type": job_type, "work_type": "Onsite",
            "posted_at": posted}


def test_list_debugwithshubham_keeps_recent_links_and_reads_descriptions():
    api = boards.DWS_API
    gh = "https://job-boards.greenhouse.io/acme/jobs/123"
    get = serve({
        f"{api}?page=1&limit=300": [
            dws_item(1, "Software Intern", "ACME LABS", gh),
            dws_item(2, "Software Intern", "ACME LABS", gh),                      # duplicate link
            dws_item(3, "Old Intern", "Zed", "https://zed.example/jobs/1", days_ago=90),
            dws_item(4, "Graduate Engineer", "Neo", "https://neo.example/careers/7", job_type="FullTime"),
            dws_item(5, "No link", "Nil", "")],
        "https://boards-api.greenhouse.io/v1/boards/acme/jobs/123": {
            "title": "Software Intern", "content": "&lt;p&gt;" + "Work with Python and React. " * 10 + "&lt;/p&gt;",
            "location": {"name": "Hyderabad"}}})
    out = list_debugwithshubham(api, get, delay=0)
    assert [p.title for p in out] == ["Software Intern", "Graduate Engineer"]
    sw, grad = out
    assert sw.url == gh and "Python" in sw.description and sw.extra["kind"] == "internship"
    assert sw.extra["stipend"] == "Stipend: 80,000" and sw.extra["via"] == "DebugWithShubham"
    assert grad.extra["kind"] == "entry" and grad.description == ""               # its page could not be read
    assert boards_in(p.url for p in out) == [{"kind": "greenhouse", "ref": "acme"}]


# ---------------------------------------------------------------- feed with a curated source
def test_curated_source_discovers_boards_cleans_names_and_checks_for_scams(tmp_path):
    feed = Feed(tmp_path / "f.db")
    feed.add_source("DebugWithShubham", "debugwithshubham", boards.DWS_API)
    curated = [
        Posting("https://jobs.lever.co/neo/0b9e8f4e-1111-2222-3333-444455556666", "Backend Intern",
                "NEO LABS( Last date Dec 15)", "Gachibowli", "debugwithshubham", description="Go and Postgres",
                extra={"kind": "internship", "stipend": "Stipend: 50,000", "via": "DebugWithShubham"}),
        Posting("https://docs.google.com/forms/d/abc", "Data Analyst", "Quickhire", "Bengalore",
                "debugwithshubham", extra={"kind": "entry", "batch": "Batch: 2026", "via": "DebugWithShubham"}),
        Posting("https://x.example/1", "Senior Manager", "Big", "Pune", "debugwithshubham",
                extra={"kind": "entry"})]
    lister = lambda kind, ref, **kw: curated if kind == "debugwithshubham" else []     # noqa: E731
    totals = feed.refresh({"go": "Go"}, log=lambda s: None, lister=lister)
    assert totals["discovered"] == 1
    new = [s for s in feed.sources() if s["kind"] == "lever"]
    assert new[0]["ref"] == "neo" and json.loads(new[0]["options"])["found_via"] == "DebugWithShubham"
    rows = {p["title"]: p for p in feed.postings(("internship", "entry"))}
    assert set(rows) == {"Backend Intern", "Data Analyst"}                      # senior roles stay out
    intern, form = rows["Backend Intern"], rows["Data Analyst"]
    assert intern["company"] == "Neo Labs" and intern["cities"] == ["Hyderabad"]
    assert intern["extra"]["stipend"] == "Stipend: 50,000" and intern["source_kind"] == "debugwithshubham"
    assert intern["scam"] == [] and form["cities"] == ["Bengaluru"]
    assert any("form or short link" in w for w in form["scam"])
    # a second check does not add the board again
    assert feed.refresh({}, log=lambda s: None, lister=lister)["discovered"] == 0


def test_workday_sources_are_read_at_most_once_a_day(tmp_path):
    feed = Feed(tmp_path / "f.db")
    feed.add_source("Acme", "workday", "acme.wd5/Careers")
    feed.add_source("Neo", "lever", "neo")
    calls = []
    lister = lambda kind, ref, **kw: calls.append(kind) or []                   # noqa: E731
    feed.refresh({}, log=lambda s: None, lister=lister)
    feed.refresh({}, log=lambda s: None, lister=lister)
    assert calls.count("workday") == 1 and calls.count("lever") == 2
    feed.refresh({}, log=lambda s: None, lister=lister, force=True)
    assert calls.count("workday") == 2


def test_seed_offers_each_starter_once_even_after_removal(tmp_path):
    seed = tmp_path / "s.yaml"
    seed.write_text("- {company: Acme, kind: lever, ref: acme}\n", encoding="utf-8")
    feed = Feed(tmp_path / "f.db")
    assert feed.seed(seed) == 1
    feed.remove_source(feed.sources()[0]["id"])
    seed.write_text("- {company: Acme, kind: lever, ref: acme}\n- {company: Neo, kind: ashby, ref: neo}\n",
                    encoding="utf-8")
    assert feed.seed(seed) == 1 and [s["company"] for s in feed.sources()] == ["Neo"]


# ---------------------------------------------------------------- places, names, scams
def test_hyderabad_localities_and_misspellings():
    assert cities("HITEC City, Hyderabad | Secunderabad") == ["Hyderabad"]
    assert cities("Bachupalle, IN") == ["Hyderabad"]
    assert cities("Bengalore") == ["Bengaluru"] and cities("Whitefield") == ["Bengaluru"]
    assert is_india("PAN India") and is_india("Gachibowli")


def test_clean_company_and_form_links():
    assert clean_company("Cognizant( Last date December 15)") == "Cognizant"
    assert clean_company("GOOGLE") == "Google" and clean_company("IBM") == "IBM"
    assert scam_signals("", "https://forms.gle/abc") and not scam_signals("", "https://jobs.lever.co/x/1")


# ---------------------------------------------------------------- matching by meaning
JD = """About us
We are a fintech company building payments for India.

What you'll do
- Build REST APIs in Python and FastAPI for our payments platform
- Train machine learning models to detect fraud
- Work with the team on code reviews

Requirements
- Good communication skills and a positive attitude
- Experience with SQL databases such as PostgreSQL

Benefits
- Free lunch and a flexible leave policy
"""


def test_requirement_lines_skip_about_and_benefits():
    lines = requirement_lines(JD)
    assert "Build REST APIs in Python and FastAPI for our payments platform" in lines
    assert "Experience with SQL databases such as PostgreSQL" in lines
    assert not any("lunch" in x or "fintech company" in x for x in lines)


class FakeEmbedder:
    """Bag-of-topics vectors: texts about the same topics are similar."""
    TOPICS = ("python", "api", "machine learning", "fraud", "sql", "react", "design")

    def _vec(self, text):
        import math
        v = [1.0 if t in text.lower() else 0.0 for t in self.TOPICS] + [0.6]
        n = math.sqrt(sum(x * x for x in v))
        return [x / n for x in v]

    def embed_queries(self, texts):
        return [self._vec(t) for t in texts]


class FakeStore:
    def __init__(self, docs):
        from src.answers.index import Hit
        self.docs = [Hit(id=str(i), text=t, source=src, kind="readme", title=src, path="", url="", score=0.0)
                     for i, (src, t) in enumerate(docs)]

    def matrix(self):
        e = FakeEmbedder()
        return self.docs, [e._vec(h.text) for h in self.docs]


def test_semantic_fit_covers_technical_requirements_and_names_the_evidence():
    store = FakeStore([("fraud-detector", "Machine learning model for fraud detection in Python"),
                       ("shop-api", "REST API in Python with SQL storage"),
                       ("portfolio", "React design system")])
    ev = Evidence(store, FakeEmbedder())
    fit = ev.fit(requirement_lines(JD))
    unrelated = Evidence(FakeStore([("portfolio", "React design system")]), FakeEmbedder()).fit(requirement_lines(JD))
    assert fit.score is not None and unrelated.score is not None and fit.score > unrelated.score + 0.2
    assert all("communication" not in c.requirement for c in fit.lines)      # non-technical lines skipped
    best = fit.strongest(1)[0]
    assert best.source in ("fraud-detector", "shop-api")
    rel = ev.by_source(requirement_lines(JD))
    assert rel["portfolio"] < rel["fraud-detector"] and rel["portfolio"] < rel["shop-api"]


def test_semantic_fit_is_low_for_non_technical_jobs():
    ev = Evidence(FakeStore([("shop-api", "REST API in Python with SQL storage")]), FakeEmbedder())
    hr = "Requirements\n- Coordinate interviews with candidates and hiring managers\n- Maintain recruitment trackers"
    assert ev.fit(requirement_lines(hr)).score == 0.0
    assert Evidence(FakeStore([]), FakeEmbedder()).fit(["Python APIs"]).score is None


def test_combined_score():
    assert combined_score(0.6, None) == 0.6 and combined_score(0.6, 0.8) == 0.7


def test_verify_profile_drops_what_the_posting_does_not_say():
    text = "Intern, batch 2027. Stipend 40,000 per month. Must know Python and SQL. React is a plus."
    profile = verify_profile({
        "summary": "Build data tools", "must_have": ["Python", "SQL", "Kubernetes"], "nice_to_have": ["React"],
        "stipend": "₹40,000/month", "eligibility": {"graduation_years": ["2027", "2028"], "min_cgpa": "8.0"}}, text)
    assert profile["must_have"] == ["Python", "SQL"] and profile["nice_to_have"] == ["React"]
    assert profile["stipend"] == "₹40,000/month"
    assert profile["eligibility"]["graduation_years"] == ["2027"] and profile["eligibility"]["min_cgpa"] == ""
    assert {"Kubernetes", "graduation year 2028"} <= set(profile["dropped"])


def test_feed_deepen_stores_semantic_score_and_evidence(tmp_path):
    feed = Feed(tmp_path / "f.db")
    feed.add_source("Acme", "lever", "acme")
    p = Posting("https://x/1", "ML Intern", "Acme", "Hyderabad", "lever", description=JD)
    feed.refresh({"python": "Python"}, log=lambda s: None, lister=lambda *a, **k: [p])
    before = feed.postings()[0]
    assert before["semantic"] is None and before["score"] == before["skill_score"]
    ev = Evidence(FakeStore([("fraud-detector", "Machine learning model for fraud detection in Python")]),
                  FakeEmbedder())
    assert feed.deepen(ev, log=lambda s: None) == 1 and feed.deepen(ev, log=lambda s: None) == 0
    after = feed.postings()[0]
    assert after["semantic"] is not None and after["evidence"][0]["source"] == "fraud-detector"
    assert after["score"] == combined_score(after["skill_score"], after["semantic"])
    feed.forget_semantic()
    assert feed.postings()[0]["semantic"] is None


# ---------------------------------------------------------------- resume: projects ranked by meaning
def test_relevance_lifts_a_project_that_does_what_the_job_asks():
    from src.resume_builder import analyze_jd, build_entries
    ev = {"experiences": [], "projects": [
        {"title": "Keyword Match", "tech_stack": ["Python"], "github_url": "https://github.com/u/kw",
         "bullets": [{"text": "Python scripts", "skills": ["Python"]}]},
        {"title": "Fraud Detector", "tech_stack": ["Go"], "github_url": "https://github.com/u/Fraud-Detector",
         "bullets": [{"text": "Caught card fraud in real time", "skills": ["Go"]}]}]}
    jd = analyze_jd("Python developer to detect fraud", {"python": "Python", "go": "Go"})
    _, plain = build_entries(ev, jd)
    _, ranked = build_entries(ev, jd, {"fraud-detector": 1.0, "kw": 0.0})
    assert plain[0].title == "Keyword Match" and ranked[0].title == "Fraud Detector"
    assert ranked[0].relevance == 1.0


def test_postings_without_a_description_rank_lower_and_are_read_again(tmp_path):
    from src.jobs.feed import TITLE_ONLY
    feed = Feed(tmp_path / "f.db")
    feed.add_source("Acme", "lever", "acme")
    seen_args = []
    batches = [[Posting("https://x/1", "Python Developer Intern", "Acme", "Pune", "lever")],
               [Posting("https://x/1", "Python Developer Intern", "Acme", "Pune", "lever", description=JD)]]

    def lister(kind, ref, seen=None, **kw):
        seen_args.append(seen("https://x/1"))
        return batches.pop(0)
    vocab = {"python": "Python"}
    feed.refresh(vocab, log=lambda s: None, lister=lister)
    first = feed.postings()[0]
    assert first["score"] == round(2 / 3 * TITLE_ONLY, 3)            # Python, from the title only
    feed.refresh(vocab, log=lambda s: None, lister=lister)
    assert seen_args == [False, False]                                 # not read in full yet: try again
    second = feed.postings()[0]
    from src.jobs.feed import match
    full = match(f"Python Developer Intern\n{JD}", vocab).score
    assert second["description"] == JD and second["score"] == second["skill_score"] == full    # no longer scaled


def test_workday_reads_are_spread_and_a_429_means_later_not_failed(tmp_path):
    from src.jobs.feed import WORKDAY_PER_CHECK
    from src.jobs.fetch import RateLimited
    feed = Feed(tmp_path / "f.db")
    for i in range(WORKDAY_PER_CHECK + 2):
        feed.add_source(f"Co{i}", "workday", f"co{i}.wd5/Careers")
    feed.add_source("Other", "workday", "other.wd1/Careers")
    calls = []

    def lister(kind, ref, **kw):
        calls.append(ref)
        if ref == "co0.wd5/Careers":
            raise RateLimited("slow down")
        return []
    totals = feed.refresh({}, log=lambda s: None, lister=lister)
    assert sum(r.endswith(".wd5/Careers") for r in calls) == WORKDAY_PER_CHECK and "other.wd1/Careers" in calls
    assert totals["later"] == 1 and totals["failed"] == 0
    co0 = next(s for s in feed.sources() if s["company"] == "Co0")
    assert co0["last_error"] is None and co0["paused_until"]                # paused, not broken
    calls.clear()
    feed.refresh({}, log=lambda s: None, lister=lister, force=True)
    assert "co0.wd5/Careers" not in calls                                    # even a forced check waits
    assert f"co{WORKDAY_PER_CHECK + 1}.wd5/Careers" in calls                 # the others get their turn
    feed.con.execute("UPDATE sources SET paused_until='2000-01-01T00:00:00Z'")
    calls.clear()
    feed.refresh({}, log=lambda s: None, lister=lister, force=True)
    assert "co0.wd5/Careers" in calls                                        # after the pause, read again


def test_workday_listing_stops_reading_details_on_a_429():
    from src.jobs import fetch
    from src.jobs.fetch import RateLimited

    def post(url, payload):
        if not payload["appliedFacets"]:
            return {"total": 2, "facets": FACETS, "jobPostings": []}
        return {"total": 2, "jobPostings": [
            {"title": "Intern A", "externalPath": "/job/Pune/A_R1", "postedOn": "Posted Today"},
            {"title": "Intern B", "externalPath": "/job/Pune/B_R2", "postedOn": "Posted Today"}]}

    calls = []

    def get(url):
        if url.endswith("robots.txt"):
            raise JobFetchError("404")
        calls.append(url)
        raise RateLimited("429")
    out = list_workday("acme.wd5/Careers", get, post, delay=0)
    assert [p.title for p in out] == ["Intern A", "Intern B"] and len(calls) == 1   # stopped at the first 429
    fetch._wd_paused.clear()


# ---------------------------------------------------------------- closed postings
def test_check_open_reads_the_signs_a_posting_has_closed():
    from src.jobs.fetch import RateLimited, check_open
    live = "<script type='application/ld+json'>{\"@type\": \"JobPosting\", \"title\": \"ML Intern\", " \
           "\"description\": \"" + "Build models in Python. " * 10 + "\"}</script>"
    filled = live.replace("Build models", "This position has been filled. Build models")
    expired = live.replace('"title"', '"validThrough": "2020-01-01", "title"')

    def get(url):
        if url.endswith("/rate"):
            raise RateLimited("429")
        pages = {"https://c.example/live": live, "https://c.example/filled": filled,
                 "https://c.example/expired": expired, "https://c.example/js": "<div id=app></div>"}
        if url not in pages:
            raise JobFetchError("the site answered 404 Not Found: the posting may have closed")
        return pages[url].encode()
    assert check_open("https://c.example/live", get) is True
    assert check_open("https://c.example/filled", get) is False
    assert check_open("https://c.example/expired", get) is False
    assert check_open("https://c.example/gone", get) is False
    assert check_open("https://c.example/js", get) is None          # cannot tell: keep it
    assert check_open("https://c.example/rate", get) is None


def test_verify_closes_gone_postings_and_their_copies_and_they_stay_closed(tmp_path):
    from src.jobs.feed import requisition_id
    assert requisition_id("https://careers.x.com/intern/job/R5058608?") == "R5058608"
    assert requisition_id("https://x.wd5.myworkdayjobs.com/S/job/Hyd/Intern_R5058608-1") == "R5058608"
    assert requisition_id("https://jobs.lever.co/meesho/73db1822-f3de") == ""
    feed = Feed(tmp_path / "f.db")
    feed.add_source("DebugWithShubham", "debugwithshubham", boards.DWS_API)
    feed.add_source("GE", "workday", "ge.wd5/Site")
    feed.add_source("Neo", "lever", "neo")
    listed = {
        "debugwithshubham": [Posting("https://careers.ge.example/intern/job/R5058608", "Software Intern", "GE",
                                     "Hyderabad", "debugwithshubham", extra={"kind": "internship"}),
                             Posting("https://ok.example/job/1", "Data Intern", "Ok", "Hyderabad", "debugwithshubham",
                                     extra={"kind": "internship"})],
        "workday": [Posting("https://ge.wd5.myworkdayjobs.com/en-US/Site/job/Hyd/Intern_R5058608-1", "Software Intern",
                            "GE", "Hyderabad | India", "workday")],
        "lever": [Posting("https://jobs.lever.co/neo/1", "Software Intern", "Neo", "Pune", "lever")]}
    lister = lambda kind, ref, **kw: listed[kind]                               # noqa: E731
    feed.refresh({}, log=lambda s: None, lister=lister)
    checked = []

    def checker(url):
        checked.append(url)
        return False if "careers.ge.example" in url else (None if "ok.example" in url else True)
    c = feed.verify(log=lambda s: None, checker=checker)
    assert "https://jobs.lever.co/neo/1" not in checked                    # its board says when it closes
    assert c["closed"] == 2 and c["unknown"] == 1                            # the GE job and its Workday copy
    assert {p["company"] for p in feed.postings()} == {"Ok", "Neo"}
    assert feed.verify(log=lambda s: None, checker=checker)["checked"] == 0  # once a day
    feed.refresh({}, log=lambda s: None, lister=lister, force=True)          # the list still shows it
    assert {p["company"] for p in feed.postings()} == {"Ok", "Neo"}          # but it stays closed
    feed.mark_closed("https://ok.example/job/1")
    feed.refresh({}, log=lambda s: None, lister=lister, force=True)
    assert [p["company"] for p in feed.postings()] == ["Neo"]


def test_workday_postings_are_not_closed_just_for_dropping_off_the_newest_list(tmp_path):
    feed = Feed(tmp_path / "f.db")
    feed.add_source("GE", "workday", "ge.wd5/Site")
    batches = [[Posting("https://ge.example/job/R1234567", "Software Intern", "GE", "Pune", "workday")], []]
    feed.refresh({}, log=lambda s: None, lister=lambda *a, **k: batches.pop(0))
    assert feed.refresh({}, log=lambda s: None, lister=lambda *a, **k: batches.pop(0), force=True)["closed"] == 0
    assert len(feed.postings()) == 1


def test_sort_orders(tmp_path):
    feed = Feed(tmp_path / "f.db")
    feed.add_source("Acme", "lever", "acme")
    posts = [Posting("https://x/old", "Python Developer Intern", "A", "Pune", "lever", posted_at="2026-11-01",
                     description=JD),
             Posting("https://x/new", "Data Intern", "B", "Pune", "lever", posted_at="2026-12-10"),
             Posting("https://x/undated", "ML Intern", "C", "Pune", "lever")]
    feed.refresh({"python": "Python", "fastapi": "FastAPI"}, log=lambda s: None, lister=lambda *a, **k: posts)
    assert [p["url"] for p in feed.postings(sort="posted")] == ["https://x/new", "https://x/old", "https://x/undated"]
    assert feed.postings(sort="match")[0]["url"] == "https://x/old"
    with pytest.raises(ValueError):
        feed.postings(sort="random")



def test_confirmed_only_shows_listed_and_checked_open_postings(tmp_path):
    feed = Feed(tmp_path / "f.db")
    feed.add_source("DebugWithShubham", "debugwithshubham", boards.DWS_API)
    feed.add_source("Neo", "lever", "neo")
    listed = {"debugwithshubham": [Posting(f"https://c.example/{n}", f"Software Intern {n}", "C", "Pune",
                                           "debugwithshubham", extra={"kind": "internship"}) for n in ("a", "b", "c")],
              "lever": [Posting("https://jobs.lever.co/neo/1", "Software Intern", "Neo", "Pune", "lever")]}
    feed.refresh({}, log=lambda s: None, lister=lambda kind, ref, **kw: listed[kind])
    assert [p["company"] for p in feed.postings(confirmed_only=True)] == ["Neo"]     # curated: not checked yet
    feed.verify(log=lambda s: None, checker=lambda u: {"https://c.example/a": True, "https://c.example/b": None,
                                                       "https://c.example/c": False}[u])
    assert {p["url"] for p in feed.postings(confirmed_only=True)} == {"https://jobs.lever.co/neo/1",
                                                                      "https://c.example/a"}
    states = {p["url"]: p["link_state"] for p in feed.postings()}
    assert states["https://c.example/b"] == "unknown" and "https://c.example/c" not in states


# ---- legal text, role fallback, years of experience ------------------------

ABAP_JD = """Title: Software Engineer I
Company: Example Corp

Required Qualifications
- 4-6 years of experience in SAP ABAP development.
- Hands-on experience with ABAP programming, debugging and HANA SQL.

What's in it For You?
- Hybrid work, learning budget and Python workshops.

Example Corp is proud to be an Equal Employment Opportunity Employer and does not discriminate
on the basis of race, veteran status, or any other protected classification under applicable law.
"""


def test_legal_and_benefits_text_is_not_matched():
    from src.jobs.understand import strip_boilerplate
    from src.resume_builder import analyze_jd
    body = strip_boilerplate(ABAP_JD)
    assert "ABAP programming" in body
    assert "protected classification" not in body and "Python workshops" not in body
    jd = analyze_jd(ABAP_JD, {"classification": "Classification", "python": "Python", "sql": "SQL"})
    assert jd.matched == {"sql"}


def test_about_the_job_heading_is_kept():
    from src.jobs.understand import strip_boilerplate
    jd = "About the job\nBuild REST APIs in Python.\nAbout Example Corp\nWe sell widgets in Java."
    body = strip_boilerplate(jd)
    assert "REST APIs" in body and "widgets" not in body


def test_role_decides_when_nothing_matches():
    from src.resume_builder import analyze_jd, build_entries, role_family
    assert role_family("Software Engineer I") == "software"
    assert role_family("AI Engineer Intern") == "ml"
    assert role_family("Data Analyst Intern") == "data"
    ev = {"experiences": [], "projects": [
        {"title": "Sentiment Classifier", "tech_stack": ["Scikit-learn", "XGBoost"],
         "bullets": [{"text": "Trained a text classifier.", "skills": ["Classification"]}]},
        {"title": "URL Shortener", "tech_stack": ["Flask", "Redis", "PostgreSQL"],
         "bullets": [{"text": "Built a link shortening service.", "skills": ["Flask"]}]},
    ]}
    vocab = {"classification": "Classification", "flask": "Flask"}
    # noise in meaning-relevance favours the ML project; the software title wins over it
    _, swe = build_entries(ev, analyze_jd(ABAP_JD, vocab), {"Sentiment Classifier": 0.16, "URL Shortener": 0.10})
    assert swe[0].title == "URL Shortener"
    ml_jd = "Title: Machine Learning Intern\nRequirements\n- Build models with Python."
    _, ml = build_entries(ev, analyze_jd(ml_jd, vocab))
    assert ml[0].title == "Sentiment Classifier"
    # a real skill match still beats the role fallback
    _, real = build_entries(ev, analyze_jd("Title: Software Engineer\nRequirements\n- Text classification.", vocab))
    assert real[0].title == "Sentiment Classifier"


def test_years_of_experience_is_not_entry_level(tmp_path):
    from src.jobs.feed import asks_for_experience, kind_of, years_required
    assert years_required("4-6 years of experience in SAP ABAP development") == 4
    assert years_required("Experience: 3+ years") == 3
    assert years_required("0-2 years of experience") == 0
    assert kind_of("Software Engineer I", ABAP_JD) is None
    assert kind_of("Software Engineer I", "Requirements\n- Python and SQL.") == "entry"
    assert kind_of("Software Engineer I", "3+ years of experience, freshers also welcome") == "entry"
    assert not asks_for_experience("About Example Corp\nWe have 10 years of experience in retail.\n"
                                   "Requirements\n- Python.")
    assert kind_of("Software Engineering Intern", ABAP_JD) == "internship"


def test_skill_lines_follow_the_role():
    from src.resume_builder import analyze_jd, skills_section
    groups = {"Programming": ["Python", "Java"], "Data Analysis": ["Pandas", "Seaborn"],
              "Machine Learning": ["Scikit-learn", "XGBoost"], "Deep Learning": ["PyTorch"],
              "Statistics": ["Hypothesis Testing"], "Computer Vision": ["OpenCV"],
              "Web & Backend": ["Flask", "REST APIs"], "Tools": ["Git"]}
    vocab = {"python": "Python", "java": "Java", "flask": "Flask"}
    swe = [n for n, _ in skills_section(vocab, analyze_jd("Title: Software Engineer Intern\n- Java.", vocab),
                                        groups=groups)]
    assert swe[:3] == ["Programming", "Web & Backend", "Tools"] and len(swe) == 6
    ml = [n for n, _ in skills_section(vocab, analyze_jd("Title: ML Intern\n- PyTorch.", vocab), groups=groups)]
    assert ml[0] == "Programming" and ml.index("Machine Learning") <= 3 and "Web & Backend" not in ml
    # no recognisable role: your own order, every line kept
    plain = [n for n, _ in skills_section(vocab, analyze_jd("Acme\nwe hire people", vocab), groups=groups)]
    assert plain == list(groups)


def test_skill_advice_questions():
    from src.jobs.feed import SKILL_ADVICE
    assert SKILL_ADVICE.search("what skills should i add for swe role")
    assert SKILL_ADVICE.search("Which tools should I learn for ML internships?")
    assert not SKILL_ADVICE.search("Describe a project where you solved a hard problem")
    assert not SKILL_ADVICE.search("What are your technical skills?")


def test_one_line_posting_keeps_its_requirements():
    from src.jobs.understand import strip_boilerplate
    jd = ("We are hiring a backend intern to build REST APIs in Python and Go. " * 4
          + "We are an equal opportunity employer and value every protected classification.")
    body = strip_boilerplate(jd)
    assert "REST APIs" in body and "protected classification" not in body
