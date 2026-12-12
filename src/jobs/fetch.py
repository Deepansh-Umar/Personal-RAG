"""
Fetch a job posting from its link.

  Greenhouse, Lever, Ashby   their public job-board APIs (clean JSON, meant for this)
  other career pages         the schema.org JobPosting data most of them embed, else page text
  LinkedIn, Indeed, ...      refused: their terms forbid automated access; paste the text instead

Only http(s) links to public addresses are fetched, so a link can never be used to
reach this machine or the local network.
"""

from __future__ import annotations

import html as html_lib
import ipaddress
import json
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

MAX_BYTES = 3_000_000
TIMEOUT = 20
USER_AGENT = "Mozilla/5.0 (compatible; application-assistant/1.0)"

# sites whose terms of service forbid scraping, with what to do instead
BLOCKED = {
    "linkedin.com": "LinkedIn",
    "indeed.com": "Indeed",
    "indeed.co.in": "Indeed",
    "glassdoor.com": "Glassdoor",
    "glassdoor.co.in": "Glassdoor",
}


class JobFetchError(RuntimeError):
    """The link could not be turned into a job description."""


@dataclass
class Job:
    title: str
    company: str
    location: str
    url: str
    source: str            # greenhouse | lever | ashby | jsonld | page
    description: str

    def as_text(self) -> str:
        """The job description with labelled header lines the resume builder reads."""
        head = [f"Title: {self.title}" if self.title else "",
                f"Company: {self.company}" if self.company else "",
                f"Location: {self.location}" if self.location else ""]
        return "\n".join(h for h in head if h) + "\n\n" + self.description


Getter = Callable[[str], bytes]


# ---------------------------------------------------------------- HTTP
def _check_public(url: str) -> urllib.parse.ParseResult:
    u = urllib.parse.urlparse(url.strip())
    if u.scheme not in ("http", "https") or not u.hostname:
        raise JobFetchError("give a full http(s) link to the job posting")
    try:
        infos = socket.getaddrinfo(u.hostname, None)
    except socket.gaierror as e:
        raise JobFetchError(f"could not find the site {u.hostname}") from e
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise JobFetchError("that link points to a private or local address")
    return u


def http_get(url: str) -> bytes:
    _check_public(url)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                               "Accept": "application/json, text/html;q=0.9"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            _check_public(r.geturl())                 # a redirect must stay public too
            data = r.read(MAX_BYTES + 1)
    except urllib.error.HTTPError as e:
        raise JobFetchError(f"the site answered {e.code} {e.reason}"
                            + (": the posting may have closed" if e.code in (404, 410) else "")) from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise JobFetchError(f"could not reach the site ({getattr(e, 'reason', e)})") from e
    if len(data) > MAX_BYTES:
        raise JobFetchError("the page is too large to be a job posting")
    return data


def _json(get: Getter, url: str) -> Any:
    try:
        return json.loads(get(url).decode("utf-8", errors="replace"))
    except ValueError as e:
        raise JobFetchError("the job board returned something that is not JSON") from e


# ---------------------------------------------------------------- text
def html_to_text(s: str) -> str:
    s = re.sub(r"<(script|style|noscript|svg)[^>]*>.*?</\1>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<br\s*/?>|</(p|div|section|h[1-6]|tr|ul|ol)>", "\n", s, flags=re.I)
    s = re.sub(r"<li[^>]*>", "\n- ", s, flags=re.I)
    s = re.sub(r"<h[1-6][^>]*>", "\n\n", s, flags=re.I)
    s = html_lib.unescape(re.sub(r"<[^>]+>", " ", s))
    s = s.replace(" ", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r" *\n *", "\n", s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def _company_from_slug(slug: str) -> str:
    return re.sub(r"[-_]+", " ", slug).strip().title()


# ---------------------------------------------------------------- job boards
def greenhouse(u: urllib.parse.ParseResult, get: Getter) -> Optional[Job]:
    """boards.greenhouse.io/<board>/jobs/<id>, job-boards.greenhouse.io/<board>/jobs/<id>,
    or an embed link boards.greenhouse.io/embed/job_app?for=<board>&token=<id>."""
    host = u.hostname or ""
    if "greenhouse.io" not in host:
        return None
    m = re.match(r"/([\w-]+)/jobs/(\d+)", u.path)
    q = urllib.parse.parse_qs(u.query)
    if m:
        board, jid = m.group(1), m.group(2)
    elif "for" in q and "token" in q:
        board, jid = q["for"][0], q["token"][0]
    else:
        return None
    d = _json(get, f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs/{jid}")
    text = html_to_text(html_lib.unescape(d.get("content") or ""))
    company = d.get("company_name") or _company_from_slug(board)
    return Job(d.get("title", ""), company, (d.get("location") or {}).get("name", ""),
               d.get("absolute_url") or u.geturl(), "greenhouse", text)


def lever(u: urllib.parse.ParseResult, get: Getter) -> Optional[Job]:
    m = re.match(r"/([\w.-]+)/([0-9a-f-]{36})", u.path)
    if "lever.co" not in (u.hostname or "") or not m:
        return None
    company, pid = m.groups()
    d = _json(get, f"https://api.lever.co/v0/postings/{company}/{pid}")
    parts: List[str] = [d.get("descriptionPlain") or html_to_text(d.get("description") or "")]
    for block in d.get("lists") or []:
        parts.append(f"{block.get('text', '')}\n{html_to_text(block.get('content') or '')}")
    parts.append(d.get("additionalPlain") or html_to_text(d.get("additional") or ""))
    cats = d.get("categories") or {}
    return Job(d.get("text", ""), _company_from_slug(company), cats.get("location", ""),
               d.get("hostedUrl") or u.geturl(), "lever", "\n\n".join(p for p in parts if p.strip()))


def ashby(u: urllib.parse.ParseResult, get: Getter) -> Optional[Job]:
    m = re.match(r"/([\w.%-]+)/([0-9a-f-]{36})", u.path)
    if "ashbyhq.com" not in (u.hostname or "") or not m:
        return None
    board, jid = m.groups()
    d = _json(get, f"https://api.ashbyhq.com/posting-api/job-board/{board}")
    for j in d.get("jobs") or []:
        if j.get("id") == jid or jid in (j.get("jobUrl") or ""):
            text = j.get("descriptionPlain") or html_to_text(j.get("descriptionHtml") or "")
            return Job(j.get("title", ""), _company_from_slug(urllib.parse.unquote(board)),
                       j.get("location", ""), j.get("jobUrl") or u.geturl(), "ashby", text)
    raise JobFetchError("this posting is no longer on the company's Ashby job board")


# ---------------------------------------------------------------- any page
def _jsonld_jobs(page: str) -> List[Dict[str, Any]]:
    out = []
    for block in re.findall(r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
                            page, flags=re.S | re.I):
        try:
            data = json.loads(block.strip())
        except ValueError:
            continue
        stack = data if isinstance(data, list) else [data]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                kind = item.get("@type")
                if kind == "JobPosting" or (isinstance(kind, list) and "JobPosting" in kind):
                    out.append(item)
                stack.extend(v for v in item.values() if isinstance(v, (dict, list)))
            elif isinstance(item, list):
                stack.extend(item)
    return out


def _jsonld_location(loc: Any) -> str:
    loc = loc[0] if isinstance(loc, list) and loc else loc
    if not isinstance(loc, dict):
        return ""
    addr = loc.get("address") or {}
    if isinstance(addr, str):
        return addr
    return ", ".join(x for x in (addr.get("addressLocality"), addr.get("addressRegion"),
                                 addr.get("addressCountry") if isinstance(addr.get("addressCountry"), str) else "")
                     if x)


def generic(u: urllib.parse.ParseResult, get: Getter) -> Job:
    page = get(u.geturl()).decode("utf-8", errors="replace")
    jobs = _jsonld_jobs(page)
    if jobs:
        j = jobs[0]
        org = j.get("hiringOrganization") or {}
        remote = "Remote" if str(j.get("jobLocationType", "")).upper() == "TELECOMMUTE" else ""
        return Job(html_lib.unescape(str(j.get("title", ""))),
                   org.get("name", "") if isinstance(org, dict) else str(org),
                   _jsonld_location(j.get("jobLocation")) or remote, u.geturl(), "jsonld",
                   html_to_text(html_lib.unescape(str(j.get("description", "")))))
    title = re.search(r"<title[^>]*>(.*?)</title>", page, flags=re.S | re.I)
    main = re.search(r"<main[^>]*>(.*?)</main>", page, flags=re.S | re.I)
    text = html_to_text(main.group(1) if main else page)
    if len(text) < 200:
        raise JobFetchError("this page loads its content with JavaScript, so there is no text to read; "
                            "copy the job description from the page and paste it instead")
    return Job(html_lib.unescape(title.group(1)).strip()[:120] if title else "", "", "", u.geturl(), "page", text)


def fetch_job(url: str, get: Getter = http_get) -> Job:
    url = url.strip()
    if url and not re.match(r"^[a-z]+://", url, flags=re.I):
        url = "https://" + url
    u = urllib.parse.urlparse(url)
    host = (u.hostname or "").lower()
    for domain, name in BLOCKED.items():
        if host == domain or host.endswith("." + domain):
            raise JobFetchError(f"{name}'s terms do not allow automated access. Open the posting, copy the "
                                "job description and paste it here (or use the company's own careers link).")
    for handler in (greenhouse, lever, ashby):
        job = handler(u, get)
        if job:
            break
    else:
        job = generic(u, get)
    if len(job.description.strip()) < 100:
        raise JobFetchError("the posting has almost no description; paste the text instead")
    return job
