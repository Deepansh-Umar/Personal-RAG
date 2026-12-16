"""
List every open job at a company, from the source the company itself publishes.

  greenhouse  boards-api.greenhouse.io/v1/boards/<board>/jobs?content=true   one request
  lever       api.lever.co/v0/postings/<company>?mode=json                   one request
  ashby       api.ashbyhq.com/posting-api/job-board/<board>                  one request
  smartrecruiters  api.smartrecruiters.com/v1/companies/<id>/postings?country=in, then one
              request per India posting for its description (read once and cached)
  workday     <tenant>.wdN.myworkdayjobs.com: the JSON search its       one request per 20 India
              careers page uses, filtered to India; descriptions are      jobs + one per new
              read only for student/graduate titles, each once            candidate posting
  debugwithshubham  the public list behind debugwithshubham.com/jobs,   one request, + one per
              a hand-checked list of links to official careers pages     new posting's description
              (credited in the app; each posting links to the company)
  sitemap     a careers site's sitemap.xml, then the schema.org JobPosting   one request + one per
              data on each job page (only for job URLs that look like        candidate page, each
              internships or graduate roles; each page is read once)         read once and cached

The company boards are published by the employer for exactly this purpose: postings
come straight from the company, so they are genuine by construction. Curated lists
(debugwithshubham) are not the employer: their postings still get the scam checks.
"""

from __future__ import annotations

import html as html_lib
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional

from .fetch import (WORKDAY_GAP, Getter, JobFetchError, LOCALE, WORKDAY_HOST, RateLimited, _workday_turn,
                    workday_slow_down, _json, _jsonld_jobs, _jsonld_location, fetch_job,
                    html_to_text, http_get, http_post_json)

KINDS = ("greenhouse", "lever", "ashby", "smartrecruiters", "workday", "sitemap", "debugwithshubham")
# sources that are not the employer itself: their postings are checked for scam signs
CURATED = ("debugwithshubham",)
Poster = Callable[[str, Any], Any]


@dataclass
class Posting:
    url: str
    title: str
    company: str
    location: str             # every location the posting lists, joined with " | "
    source: str
    posted_at: str = ""       # ISO date, when the board gives one
    description: str = ""
    remote: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)


def _iso(value: Any) -> str:
    """ISO date from an ISO string or a millisecond timestamp."""
    if value in (None, ""):
        return ""
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value / 1000, timezone.utc).strftime("%Y-%m-%d")
    return str(value)[:10]


# ---------------------------------------------------------------- ATS boards
def list_greenhouse(board: str, get: Getter = http_get) -> List[Posting]:
    d = _json(get, f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs?content=true")
    try:
        company = _json(get, f"https://boards-api.greenhouse.io/v1/boards/{board}").get("name") or board
    except JobFetchError:
        company = board
    out = []
    for j in d.get("jobs") or []:
        locs = [(j.get("location") or {}).get("name", "")] + [o.get("location") or o.get("name", "")
                                                             for o in j.get("offices") or []]
        out.append(Posting(
            url=j.get("absolute_url", ""), title=j.get("title", ""), company=company,
            location=" | ".join(dict.fromkeys(x for x in locs if x)), source="greenhouse",
            posted_at=_iso(j.get("first_published") or j.get("updated_at")),
            description=html_to_text(html_lib.unescape(j.get("content") or ""))))
    return out


def list_lever(company: str, get: Getter = http_get) -> List[Posting]:
    d = _json(get, f"https://api.lever.co/v0/postings/{company}?mode=json")
    if not isinstance(d, list):
        raise JobFetchError(f"no Lever board called {company!r}")
    out = []
    for j in d:
        cats = j.get("categories") or {}
        locs = [cats.get("location", "")] + list(cats.get("allLocations") or [])
        parts = [j.get("descriptionPlain") or ""]
        for block in j.get("lists") or []:
            parts.append(f"{block.get('text', '')}\n{html_to_text(block.get('content') or '')}")
        parts.append(j.get("additionalPlain") or "")
        out.append(Posting(
            url=j.get("hostedUrl", ""), title=j.get("text", ""), company=company.replace("-", " ").title(),
            location=" | ".join(dict.fromkeys(x for x in locs if x)), source="lever",
            posted_at=_iso(j.get("createdAt")), remote=(j.get("workplaceType") == "remote"),
            description="\n\n".join(p for p in parts if p.strip()),
            extra={"commitment": cats.get("commitment", ""), "team": cats.get("team", "")}))
    return out


def list_ashby(board: str, get: Getter = http_get) -> List[Posting]:
    d = _json(get, f"https://api.ashbyhq.com/posting-api/job-board/{board}")
    out = []
    for j in d.get("jobs") or []:
        if j.get("isListed") is False:
            continue
        locs = [j.get("location", "")] + [s.get("location", "") for s in j.get("secondaryLocations") or []]
        country = ((j.get("address") or {}).get("postalAddress") or {}).get("addressCountry", "")
        if country:
            locs.append(country)
        out.append(Posting(
            url=j.get("jobUrl", ""), title=j.get("title", ""),
            company=urllib.parse.unquote(board).replace("-", " ").title(),
            location=" | ".join(dict.fromkeys(x for x in locs if x)), source="ashby",
            posted_at=_iso(j.get("publishedAt")), remote=bool(j.get("isRemote")),
            description=j.get("descriptionPlain") or html_to_text(j.get("descriptionHtml") or ""),
            extra={"employment": j.get("employmentType", "")}))
    return out


def list_smartrecruiters(company_id: str, get: Getter = http_get, country: str = "in",
                         wanted: Optional[Callable[[str], bool]] = None,
                         seen: Optional[Callable[[str], bool]] = None, max_details: int = 40) -> List[Posting]:
    """Postings in one country. Descriptions need a request each, so they are fetched only
    for titles `wanted` accepts and that were not read before (`seen`)."""
    out, offset = [], 0
    while True:
        d = _json(get, f"https://api.smartrecruiters.com/v1/companies/{company_id}/postings"
                       f"?country={country}&limit=100&offset={offset}")
        content = d.get("content") or []
        for j in content:
            loc = j.get("location") or {}
            url = f"https://jobs.smartrecruiters.com/{company_id}/{j.get('id')}"
            out.append(Posting(
                url=url, title=j.get("name", ""), company=(j.get("company") or {}).get("name") or company_id,
                location=" | ".join(x for x in (loc.get("city"), loc.get("region"),
                                                "India" if loc.get("country") == "in" else loc.get("country")) if x),
                source="smartrecruiters", posted_at=_iso(j.get("releasedDate")), remote=bool(loc.get("remote")),
                extra={"ref": j.get("ref", "")}))
        offset += len(content)
        if not content or offset >= int(d.get("totalFound") or 0) or offset >= 1000:
            break
    fetched = 0
    for p in out:
        if fetched >= max_details or not p.extra.get("ref") or (wanted and not wanted(p.title)) or (seen and seen(p.url)):
            continue
        try:
            sections = (_json(get, p.extra["ref"]).get("jobAd") or {}).get("sections") or {}
        except JobFetchError:
            continue
        fetched += 1
        texts = (html_to_text((sections.get(k) or {}).get("text") or "")
                 for k in ("jobDescription", "qualifications", "additionalInformation"))
        p.description = "\n\n".join(x for x in texts if x)
    return out


# ---------------------------------------------------------------- Workday
def _posted_on(text: str, today: Optional[datetime] = None) -> str:
    """'Posted Today' / 'Posted Yesterday' / 'Posted 3 Days Ago' / 'Posted 30+ Days Ago' -> ISO date."""
    from datetime import timedelta
    today = today or datetime.now(timezone.utc)
    t = (text or "").lower()
    if "today" in t:
        days = 0
    elif "yesterday" in t:
        days = 1
    else:
        m = re.search(r"(\d+)\+?\s*days?", t)
        if not m:
            return ""
        days = int(m.group(1))
    return (today - timedelta(days=days)).strftime("%Y-%m-%d")


def _india_facet(facets: List[Dict[str, Any]]) -> Optional[tuple]:
    """(facetParameter, value id) of the 'India' value of a country/location facet, if the site has one."""
    best = None
    stack = [(f.get("facetParameter", ""), f) for f in facets or []]
    while stack:
        param, f = stack.pop()
        for v in f.get("values") or []:
            if v.get("facetParameter"):                      # a nested group of facets
                stack.append((v["facetParameter"], v))
            elif (v.get("descriptor") or "").strip().lower() == "india" and v.get("id"):
                if "country" in param.lower() or best is None:
                    best = (param, v["id"])
    return best


def list_workday(ref: str, get: Getter = http_get, post: Poster = http_post_json,
                 wanted: Optional[Callable[[str], bool]] = None, seen: Optional[Callable[[str], bool]] = None,
                 max_jobs: int = 60, max_details: int = 20, delay: float = WORKDAY_GAP,
                 log: Optional[Callable[[str], None]] = None) -> List[Posting]:
    """India jobs on a Workday careers site. ref is "<tenant>.wdN/<site>", e.g. "salesforce.wd12/External_Career_Site"."""
    m = re.match(r"^([\w-]+)\.(wd\d+)/([\w-]+)$", ref.strip())
    if not m:
        raise JobFetchError(f"Workday sources look like tenant.wd5/Site_Name, not {ref!r}")
    tenant, wd, site = m.groups()
    host = f"https://{tenant}.{wd}.myworkdayjobs.com"
    api = f"{host}/wday/cxs/{tenant}/{site}"
    if not (robots_allows(f"{host}/{site}/", get) and robots_allows(f"{api}/jobs", get)):
        raise JobFetchError(f"{tenant}'s robots.txt does not allow reading this careers site")
    pace = (lambda: _workday_turn(wd, delay)) if delay else (lambda: None)
    try:
        return _read_workday(tenant, wd, site, host, api, get, post, pace, wanted, seen, max_jobs, max_details, log)
    except RateLimited:
        workday_slow_down(wd)       # leave this data centre alone for a while, for every company on it
        raise


def _read_workday(tenant, wd, site, host, api, get, post, pace, wanted, seen, max_jobs, max_details, log):
    pace()
    first = post(f"{api}/jobs", {"appliedFacets": {}, "limit": 20, "offset": 0, "searchText": ""})
    india = _india_facet(first.get("facets") or [])
    facets, search = ({india[0]: [india[1]]}, "") if india else ({}, "India")
    out: List[Posting] = []
    offset, total = 0, None
    while offset < max_jobs and (total is None or offset < total):
        pace()                                               # Workday answers 429 to quick bursts
        d = post(f"{api}/jobs", {"appliedFacets": facets, "limit": 20, "offset": offset, "searchText": search})
        total = int(d.get("total") or 0) if total is None else total
        jobs = d.get("jobPostings") or []
        for j in jobs:
            if not j.get("externalPath"):
                continue
            loc = j.get("locationsText", "")
            out.append(Posting(
                url=f"{host}/en-US/{site}{j['externalPath']}", title=j.get("title", ""),
                company=tenant, location=f"{loc} | India" if india else loc, source="workday",
                posted_at=_posted_on(j.get("postedOn", "")), extra={"path": j["externalPath"]}))
        if not jobs:
            break
        offset += len(jobs)
    if log:
        log(f"{tenant}: {total or 0} jobs in India on Workday" + ("" if india else " (searched for 'India')"))
    fetched = 0
    for p in out:
        if fetched >= max_details or (wanted and not wanted(p.title)) or (seen and seen(p.url)):
            continue
        pace()
        try:
            info = _json(get, f"{api}{p.extra['path']}").get("jobPostingInfo") or {}
        except RateLimited:
            break                   # keep what was listed; the other descriptions come next time
        except JobFetchError:
            continue
        fetched += 1
        p.description = html_to_text(info.get("jobDescription") or "")
        locs = [info.get("location", "")] + list(info.get("additionalLocations") or [])
        country = (info.get("country") or {}).get("descriptor", "")
        p.location = " | ".join(dict.fromkeys(x for x in locs + [country] if x)) or p.location
        p.remote = "remote" in (info.get("remoteType") or "").lower()
    return out


# ---------------------------------------------------------------- curated lists
DWS_API = "https://debugwithshubham-web-page.onrender.com/api/jobs/"
DWS_PAGE = "https://debugwithshubham.com/jobs"


def list_debugwithshubham(api: str = DWS_API, get: Getter = http_get, seen: Optional[Callable[[str], bool]] = None,
                          max_age_days: int = 45, max_details: int = 60, delay: float = 0.5,
                          log: Optional[Callable[[str], None]] = None) -> List[Posting]:
    """The hand-checked list behind debugwithshubham.com/jobs. Every entry is a link to the
    company's own careers page; descriptions are read from there (each posting once)."""
    from datetime import timedelta
    d = _json(get, f"{api}?page=1&limit=300")
    if not isinstance(d, list):
        raise JobFetchError("the DebugWithShubham job list did not come back as expected")
    cutoff = (datetime.now(timezone.utc) - timedelta(days=max_age_days)).strftime("%Y-%m-%d")
    out = []
    for j in d:
        url = (j.get("apply_url") or "").strip()
        posted = _iso(j.get("posted_at"))
        if not url.startswith("http") or (posted and posted < cutoff):
            continue
        job_type = (j.get("job_type") or "").lower().replace(" ", "")
        batch = (j.get("experience") or "").strip()
        hint = "internship" if job_type == "internship" else ("entry" if re.search(r"batch|fresher|0\s*-", batch, re.I)
                                                               else "")
        out.append(Posting(
            url=url, title=" ".join((j.get("role") or "").split()), company=" ".join((j.get("company_name") or "").split()),
            location=" ".join((j.get("location") or "").split()), source="debugwithshubham", posted_at=posted,
            remote=(j.get("work_type") or "").lower() == "remote",
            extra={"kind": hint, "stipend": (j.get("salary") or "").strip(), "batch": batch,
                   "work_type": (j.get("work_type") or "").strip(), "via": "DebugWithShubham"}))
    out = unique(out)
    fetched = 0
    for p in out:
        if fetched >= max_details or (seen and seen(p.url)):
            continue
        if fetched and delay:
            time.sleep(delay)
        fetched += 1
        try:
            job = fetch_job(p.url, get)
        except JobFetchError:
            continue
        p.description = job.description
        if job.location and "|" in job.location:
            p.location = f"{p.location} | {job.location}"
    if log:
        log(f"DebugWithShubham: {len(out)} listings from the last {max_age_days} days, {fetched} pages read")
    return out


def boards_in(links: Iterable[str]) -> List[Dict[str, str]]:
    """The company job boards a list of job links points to, so they can be followed directly."""
    found: Dict[tuple, Dict[str, str]] = {}
    for link in links:
        src = detect_source(link)
        if src and src["kind"] != "sitemap":
            found.setdefault((src["kind"], src["ref"]), src)
    return list(found.values())


# ---------------------------------------------------------------- careers sitemaps
def robots_allows(url: str, get: Getter = http_get) -> bool:
    """Respect the site's robots.txt for pages we read one by one."""
    import urllib.robotparser
    u = urllib.parse.urlparse(url)
    rp = urllib.robotparser.RobotFileParser()
    try:
        rp.parse(get(f"{u.scheme}://{u.netloc}/robots.txt").decode("utf-8", errors="replace").splitlines())
    except JobFetchError:
        return True                    # no robots.txt: no restrictions declared
    return rp.can_fetch("application-assistant", url)
def sitemap_urls(sitemap: str, get: Getter = http_get, depth: int = 0) -> List[str]:
    xml = get(sitemap).decode("utf-8", errors="replace")
    locs = [html_lib.unescape(u).strip() for u in re.findall(r"<loc>(.*?)</loc>", xml, flags=re.S)]
    if "<sitemapindex" in xml and depth < 2:           # an index of sitemaps
        out: List[str] = []
        for sub in locs[:50]:
            out += sitemap_urls(sub, get, depth + 1)
        return out
    return locs


def list_sitemap(sitemap: str, company: str, url_pattern: str, candidate_pattern: str,
                 get: Getter = http_get, seen: Optional[Callable[[str], bool]] = None,
                 max_pages: int = 60, delay: float = 1.0,
                 log: Optional[Callable[[str], None]] = None) -> List[Posting]:
    """Job pages from a careers sitemap.

    url_pattern        which sitemap URLs are job pages (e.g. "/en/jobs/r-\\d+/")
    candidate_pattern  which of those to open, judged from the URL alone
                       (e.g. "intern|graduate|early-career"); others are never requested
    seen               returns True for pages already read on an earlier run, which are skipped
    """
    if not robots_allows(sitemap, get):
        raise JobFetchError(f"{company}'s robots.txt does not allow reading its careers pages")
    url_rx, cand_rx = re.compile(url_pattern, re.I), re.compile(candidate_pattern, re.I)
    jobs = [u for u in dict.fromkeys(sitemap_urls(sitemap, get)) if url_rx.search(u)]
    todo = [u for u in jobs if cand_rx.search(u) and not (seen and seen(u))]
    if log:
        log(f"{company}: {len(jobs)} jobs in the sitemap, {len(todo)} new candidate pages to read")
    out = []
    for i, url in enumerate(todo[:max_pages]):
        if i and delay:
            time.sleep(delay)                          # be gentle with the company's site
        try:
            ld = _jsonld_jobs(get(url).decode("utf-8", errors="replace"))
        except JobFetchError as e:
            if log:
                log(f"  skipped {url}: {e}")
            continue
        if not ld:
            continue
        j = ld[0]
        org = j.get("hiringOrganization") or {}
        locs = j.get("jobLocation") or []
        locs = locs if isinstance(locs, list) else [locs]
        out.append(Posting(
            url=url, title=html_lib.unescape(str(j.get("title", ""))).strip(),
            company=(org.get("name") if isinstance(org, dict) else "") or company,
            location=" | ".join(dict.fromkeys(x for x in (_jsonld_location(l) for l in locs) if x)),
            source="sitemap", posted_at=_iso(j.get("datePosted")),
            remote=str(j.get("jobLocationType", "")).upper() == "TELECOMMUTE",
            description=html_to_text(html_lib.unescape(str(j.get("description", "")))),
            extra={"valid_through": _iso(j.get("validThrough")), "employment": j.get("employmentType", "")}))
    return out


# ---------------------------------------------------------------- detection
def detect_source(link: str) -> Optional[Dict[str, str]]:
    """{kind, ref} for a careers link the app knows how to list, else None."""
    u = urllib.parse.urlparse(link.strip() if "://" in link else "https://" + link.strip())
    host, parts = (u.hostname or "").lower(), [p for p in u.path.split("/") if p]
    if "greenhouse.io" in host:
        q = urllib.parse.parse_qs(u.query)
        board = q.get("for", [None])[0] or (parts[0] if parts and parts[0] not in ("v1", "embed") else None)
        if host.startswith("boards-api") and len(parts) >= 3:
            board = parts[2]
        return {"kind": "greenhouse", "ref": board} if board else None
    if host.endswith("lever.co") and parts:
        return {"kind": "lever", "ref": parts[-1] if host.startswith("api.") else parts[0]}
    if host.endswith("ashbyhq.com") and parts:
        return {"kind": "ashby", "ref": parts[-1] if host.startswith("api.") else parts[0]}
    if host.endswith("smartrecruiters.com") and parts:
        return {"kind": "smartrecruiters", "ref": parts[2] if host.startswith("api.") and len(parts) > 2 else parts[0]}
    wd = WORKDAY_HOST.match(host)
    if wd:
        site = [x for x in parts if not LOCALE.match(x)]
        return {"kind": "workday", "ref": f"{wd.group(1)}.{wd.group(2)}/{site[0]}"} if site else None
    if host.endswith("debugwithshubham.com"):
        return {"kind": "debugwithshubham", "ref": DWS_API}
    if u.path.endswith(".xml"):
        return {"kind": "sitemap", "ref": u.geturl()}
    return None


def list_source(kind: str, ref: str, company: str = "", options: Optional[Dict[str, Any]] = None,
                get: Getter = http_get, seen: Optional[Callable[[str], bool]] = None,
                log: Optional[Callable[[str], None]] = None) -> List[Posting]:
    options = options or {}
    if kind == "greenhouse":
        posts = list_greenhouse(ref, get)
    elif kind == "lever":
        posts = list_lever(ref, get)
    elif kind == "ashby":
        posts = list_ashby(ref, get)
    elif kind == "smartrecruiters":
        posts = list_smartrecruiters(ref, get, wanted=lambda title: bool(re.search(CANDIDATE_TITLE, title, re.I)),
                                     seen=seen)
    elif kind == "workday":
        posts = list_workday(ref, get, wanted=lambda title: bool(re.search(CANDIDATE_TITLE, title, re.I)),
                             seen=seen, max_jobs=int(options.get("max_jobs", 60)), log=log)
    elif kind == "debugwithshubham":
        return list_debugwithshubham(ref or DWS_API, get, seen=seen,
                                     max_age_days=int(options.get("max_age_days", 45)), log=log)
    elif kind == "sitemap":
        posts = list_sitemap(ref, company or ref, options.get("url_pattern", r"/jobs?/"),
                             options.get("candidate_pattern", CANDIDATE_URL), get=get, seen=seen,
                             max_pages=int(options.get("max_pages", 60)), log=log)
    else:
        raise JobFetchError(f"unknown source kind {kind!r}")
    if company:
        for p in posts:
            p.company = company
    return posts


# titles worth a details request on boards that need one per posting
CANDIDATE_TITLE = (r"\bintern|apprentic|trainee|graduate|new grad|campus|early career|fresher|\bassociate\b|\banalyst\b"
                   r"|junior|entry|\bamts\b|\b(engineer|developer|sde)[- ]?(i|1)\b(?![- ]?i)")

# job URLs worth opening on a careers sitemap, judged from the URL slug alone
CANDIDATE_URL = r"intern|apprentic|trainee|graduate|new-grad|campus|early-career|fresher|summer-analyst|summer-associate"


def unique(posts: Iterable[Posting]) -> List[Posting]:
    seen, out = set(), []
    for p in posts:
        if p.url and p.url not in seen:
            seen.add(p.url)
            out.append(p)
    return out
