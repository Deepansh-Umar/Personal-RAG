"""
The internship feed: check every source, keep India internships and entry-level
roles, score them against the candidate's skills, and remember what was seen.

    sources   companies and how to read their jobs (seeded from examples/job_sources.yaml)
    postings  every India posting seen, with first/last seen dates, so new ones stand
              out and closed ones drop off; dismissed postings stay hidden

Stored in data/applications.db next to the tracker.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

import yaml

from .boards import CURATED, Posting, detect_source, list_source
from .fetch import JobFetchError, RateLimited
from .understand import combined_score, requirement_lines, strip_boilerplate

if TYPE_CHECKING:
    from .understand import Evidence

Log = Callable[[str], None]

CITIES = ["Bengaluru", "Bangalore", "Hyderabad", "Pune", "Mumbai", "Navi Mumbai", "Thane", "Gurugram", "Gurgaon",
          "Noida", "Greater Noida", "New Delhi", "Delhi", "Chennai", "Kolkata", "Ahmedabad", "Gandhinagar",
          "Jaipur", "Kochi", "Cochin", "Coimbatore", "Indore", "Chandigarh", "Mohali", "Thiruvananthapuram",
          "Trivandrum", "Mysuru", "Mysore", "Bhubaneswar", "Vadodara", "Nagpur", "Lucknow", "Visakhapatnam",
          "Vizag", "Mangaluru", "Mangalore", "Surat", "Goa", "Kanpur", "Bhopal", "Dehradun", "Guwahati",
          # common misspellings, and tech-park areas that postings name instead of the city
          "Bengalore", "Banglore", "Bangaluru", "Bengaluru Urban", "Gurugaon", "Hyderbad", "Hydrabad",
          "Secunderabad", "Gachibowli", "HITEC City", "Hitech City", "Madhapur", "Kondapur", "Nanakramguda",
          "Financial District", "Kokapet", "Manikonda", "Bachupally", "Bachupalle", "Shamshabad",
          "Whitefield", "Electronic City", "Manyata", "Bellandur", "Koramangala", "Outer Ring Road",
          "Hinjewadi", "Kharadi", "Magarpatta", "Powai", "Andheri", "Sholinganallur", "Guindy", "Taramani",
          "Perungudi", "Siruseri", "Sector 62", "Cyber City", "Technopark", "Infopark"]
CITY_CANON = {"Bangalore": "Bengaluru", "Gurgaon": "Gurugram", "Cochin": "Kochi", "Trivandrum": "Thiruvananthapuram",
              "Mysore": "Mysuru", "Mangalore": "Mangaluru", "Vizag": "Visakhapatnam", "New Delhi": "Delhi",
              "Greater Noida": "Noida", "Navi Mumbai": "Mumbai", "Thane": "Mumbai", "Mohali": "Chandigarh",
              "Gandhinagar": "Ahmedabad",
              **{c: "Bengaluru" for c in ("Bengalore", "Banglore", "Bangaluru", "Bengaluru Urban", "Whitefield",
                                          "Electronic City", "Manyata", "Bellandur", "Koramangala", "Outer Ring Road")},
              **{c: "Hyderabad" for c in ("Hyderbad", "Hydrabad", "Secunderabad", "Gachibowli", "HITEC City",
                                          "Hitech City", "Madhapur", "Kondapur", "Nanakramguda", "Financial District",
                                          "Kokapet", "Manikonda", "Bachupally", "Bachupalle", "Shamshabad")},
              **{c: "Pune" for c in ("Hinjewadi", "Kharadi", "Magarpatta")},
              **{c: "Mumbai" for c in ("Powai", "Andheri")},
              **{c: "Chennai" for c in ("Sholinganallur", "Guindy", "Taramani", "Perungudi", "Siruseri")},
              "Gurugaon": "Gurugram", "Cyber City": "Gurugram", "Sector 62": "Noida",
              "Technopark": "Thiruvananthapuram", "Infopark": "Kochi"}
# the cities the filter always offers, whatever today's postings name
MAIN_CITIES = ["Bengaluru", "Hyderabad", "Pune", "Mumbai", "Chennai", "Gurugram", "Noida", "Delhi", "Kolkata",
               "Ahmedabad", "Kochi", "Jaipur", "Chandigarh", "Indore", "Coimbatore", "Thiruvananthapuram"]
_INDIA = re.compile(r"\b(India|PAN India|" + "|".join(re.escape(c) for c in CITIES) + r")\b", re.I)
_CITY = re.compile(r"\b(" + "|".join(re.escape(c) for c in sorted(CITIES, key=len, reverse=True)) + r")\b", re.I)

# word boundaries matter: "Internal Controls" and "International Sales" are not internships
INTERN = re.compile(r"\bintern(s|ship|ships)?\b", re.I)
INTERN_LIKE = re.compile(r"\bapprentice(ship)?\b|\btrainee\b|\bsummer (analyst|associate)\b|\bco-?op\b"
                         r"|\bindustrial training\b", re.I)
ENTRY = re.compile(r"\b(new grad(uate)?|graduate (engineer|trainee|program|analyst)|campus|early careers?|fresher|"
                   r"entry[- ]level|junior|associate (software|engineer|developer|data|product)|"
                   r"(software|data|ml|ai|backend|frontend|full[- ]?stack) engineer (i|1)\b|sde[- ]?(1|i)\b(?![- ]?i)|"
                   r"associate data scientist|graduate)", re.I)
ENTRY_TEXT = re.compile(r"\b(0\s*[-–to]+\s*[12] years?|fresher|freshers|new grad(uate)?s?|recent graduates?|"
                        r"graduating in 20\d\d|batch of 20\d\d|20\d\d (batch|graduates?|pass(ed)?[- ]?outs?))\b", re.I)
SENIOR = re.compile(r"\b(senior|sr|staff|principal|lead|manager|head|director|vp|architect|chief|executive|"
                    r"(sde|engineer|developer|analyst)[- ]?(ii|iii|iv|2|3|4)|l[3-9]|[3-9]\+? years|1[0-9]\+? years)\b",
                    re.I)
# roles in software, data and AI; the finder shows only these unless asked for all
TECH = re.compile(r"\b(software|engineer(ing)?|developer|sde|programm|data|machine learning|ml|ai|artificial|"
                  r"research|scientist|analytics?|backend|frontend|front-end|full[- ]?stack|devops|cloud|security|"
                  r"cyber|qa|test|automation|platform|infrastructure|sre|mobile|android|ios|web|product|tech|"
                  r"computer vision|nlp|llm|quant|algorithm)\b", re.I)

# common signs of fake or exploitative internship offers in India
SCAM_SIGNS = [
    (re.compile(r"\b(registration|training|security|joining|processing|onboarding|kit)\s+(fee|charges?|deposit|amount)\b"
                r"|\bpay\s+(a|an|the)?\s*(fee|deposit)\b|₹\s?\d+[\d,]*\s*(fee|to (register|join))", re.I),
     "asks you to pay a fee: genuine internships never charge candidates"),
    (re.compile(r"\b(whatsapp|telegram)\b.{0,40}\b(apply|contact|message|join|send)\b|"
                r"\b(apply|contact|send).{0,40}\b(whatsapp|telegram)\b", re.I),
     "applications go through WhatsApp or Telegram instead of a company system"),
    (re.compile(r"[\w.+-]+@(gmail|yahoo|outlook|hotmail|rediffmail)\.(com|in)", re.I),
     "contact address is a personal email, not a company domain"),
    (re.compile(r"\b(aadhaar|aadhar|pan card|bank (account|details)|otp)\b", re.I),
     "asks for identity or bank details up front"),
    (re.compile(r"\b(data entry|copy[- ]?paste|form filling|captcha|like and share|typing work)\b", re.I),
     "low-skill 'earn from home' work typical of scam offers"),
    (re.compile(r"\b(guaranteed|100%)\s+(placement|job|selection)\b|\bcertificate\s+(after|on)\s+payment\b", re.I),
     "promises guaranteed placement or a paid certificate"),
    (re.compile(r"\bearn\s+(up to\s+)?₹?\s?\d{2,3},?\d{3}\s*(per|/|a)\s*(day|week)\b", re.I),
     "promises unusually high daily or weekly earnings"),
]


def is_india(location: str, remote: bool = False, description: str = "") -> bool:
    if _INDIA.search(location or ""):
        return True
    # remote roles count when the posting itself says it is for people in India
    return remote and bool(re.search(r"\b(india|indian|IST)\b", description or "", re.I))


def cities(location: str) -> List[str]:
    """Indian cities named in a location string, in one canonical spelling each."""
    out = set()
    for m in _CITY.findall(location or ""):
        c = next(c for c in CITIES if c.lower() == m.lower())
        out.add(CITY_CANON.get(c, c))
    return sorted(out)


# "4-6 years of experience in SAP ABAP", "3+ yrs of hands-on experience", "Experience: 5 years"
_YEARS = re.compile(
    r"\b(\d{1,2})\s*(?:\+|(?:-|–|to)\s*\d{1,2})?\s*\+?\s*(?:years?|yrs?)\b(?:\s+of)?(?:\s+[\w/&.-]+){0,5}?\s+experience"
    r"|experience\s*(?:of|:|-|–)?\s*(\d{1,2})\s*(?:\+|(?:-|–|to)\s*\d{1,2})?\s*\+?\s*(?:years?|yrs?)\b", re.I)
# a job asking for this many years is not for students or new graduates, whatever its title says
SENIOR_YEARS = 3


def years_required(text: str) -> Optional[int]:
    """The fewest years of experience the posting asks for, or None if it names none."""
    found = [int(a or b) for a, b in _YEARS.findall(text or "")]
    return min(found) if found else None


# "what skills should I add for a SWE role", "which tech should I learn for ML internships"
SKILL_ADVICE = re.compile(
    r"\b(skills?|tech(nolog\w*|\s*stack)?|tools?|languages?|frameworks?)\b.{0,60}\b(add|learn|pick up|improve|"
    r"work on|focus on|get|need|missing|lack)\b|\bwhat (should|do|must) i (learn|add|study|know)\b|"
    r"\b(skill|skills) gaps?\b", re.I)


def asks_for_experience(description: str) -> bool:
    """The posting wants SENIOR_YEARS or more years of experience and never mentions freshers."""
    text = strip_boilerplate((description or "")[:6000])
    years = years_required(text)
    return years is not None and years >= SENIOR_YEARS and not ENTRY_TEXT.search(text)


def kind_of(title: str, description: str = "") -> Optional[str]:
    """internship | entry | None (not for students and new graduates)."""
    if INTERN.search(title):
        return "internship"
    if SENIOR.search(title):          # "Sr. Executive - Trainee Engagement" is not a traineeship
        return None
    if INTERN_LIKE.search(title):
        return "internship"
    text = description[:6000]
    if ENTRY_TEXT.search(text):
        return "entry"
    if ENTRY.search(title):
        # "Software Engineer I" that asks for 4-6 years of experience is not entry level
        return None if asks_for_experience(text) else "entry"
    return None


NON_TECH = re.compile(r"\b(talent|recruit\w*|hr|human resources|people|legal|law|content|copywrit\w*|marketing|"
                      r"sales|business development|finance|accounting|audit|tax|operations? (associate|executive)|"
                      r"customer (support|success|service)|social media|brand|pr|communications?|admin\w*)\b", re.I)


def is_tech(title: str) -> bool:
    """Software, data and AI roles. "Talent Acquisition Intern - IT Recruitment" is HR, not tech."""
    return bool(TECH.search(title)) and not NON_TECH.search(title)


FORM_LINK = re.compile(r"^https?://(docs\.google\.com/forms|forms\.gle|forms\.cloud\.microsoft|forms\.office\.com|"
                       r"[\w.-]*typeform\.com|[\w.-]*jotform\.com|bit\.ly|tinyurl\.com)", re.I)


def scam_signals(text: str, url: str = "") -> List[str]:
    out = [why for rx, why in SCAM_SIGNS if rx.search(text or "")]
    if url and FORM_LINK.search(url):
        out.append("the apply link is a form or short link, not the company's careers site: "
                   "confirm the opening on the company's own site first")
    return out


def requisition_id(url: str) -> str:
    """The employer's job id in a link (R5058608, JR103892, REQ-12345, R0027003), if it has one."""
    m = re.search(r"(?<![A-Za-z0-9])((?:JR|REQ|R)[-_]?\d{5,})(?![0-9])", url or "", re.I)
    return re.sub(r"[-_]", "", m.group(1)).upper() if m else ""


def clean_company(name: str) -> str:
    """'Cognizant( Last date December 15)' -> 'Cognizant', 'GOOGLE' -> 'Google' (short acronyms stay)."""
    name = re.sub(r"\s*[(\[].*?([)\]]|$)", "", name or "").strip(" -|,")
    if name.isupper() and len(name) > 4:
        name = name.title()
    return name


@dataclass
class Match:
    score: float              # 0..1, smoothed share of the job's skills you have (0.5 when it names none)
    matched: List[str]
    gaps: List[str]


def match(text: str, vocab: Dict[str, str]) -> Match:
    from src.resume_builder import analyze_jd
    jd = analyze_jd(text, vocab)
    have, missing = sorted(vocab.get(t, t) for t in jd.matched), list(jd.gaps)
    # smoothed share of the job's skills you have: one skill out of one is not a 100% match
    return Match(round((len(have) + 1) / (len(have) + len(missing) + 2), 3), have, missing)


# ---------------------------------------------------------------- storage
SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    company      TEXT NOT NULL,
    kind         TEXT NOT NULL,          -- greenhouse | lever | ashby | smartrecruiters | sitemap
    ref          TEXT NOT NULL,          -- board name, company id, or sitemap URL
    options      TEXT DEFAULT '{}',      -- JSON, e.g. sitemap url patterns
    enabled      INTEGER DEFAULT 1,
    last_checked TEXT,
    last_error   TEXT,
    india_count  INTEGER DEFAULT 0,
    UNIQUE (kind, ref)
);
CREATE TABLE IF NOT EXISTS seeded (       -- starter sources already offered once
    kind TEXT, ref TEXT, PRIMARY KEY (kind, ref)
);
CREATE TABLE IF NOT EXISTS postings (
    url          TEXT PRIMARY KEY,
    source_id    INTEGER REFERENCES sources(id) ON DELETE CASCADE,
    company      TEXT,
    title        TEXT,
    location     TEXT,
    cities       TEXT,                   -- JSON list of Indian cities
    remote       INTEGER,
    kind         TEXT,                   -- internship | entry
    tech         INTEGER,                -- software / data / AI role
    posted_at    TEXT,
    description  TEXT,
    score        REAL,
    matched      TEXT,
    gaps         TEXT,
    scam         TEXT,                   -- JSON list of warning signs
    first_seen   TEXT,
    last_seen    TEXT,
    open         INTEGER DEFAULT 1,
    dismissed    INTEGER DEFAULT 0,
    skill_score  REAL,                   -- share of the JD's named skills you have
    semantic     REAL,                   -- how well your indexed work covers its requirements
    evidence     TEXT,                   -- JSON: requirement -> closest evidence
    profile      TEXT,                   -- JSON: checked AI reading of the JD
    extra        TEXT,                   -- JSON: stipend, batch, "via" for curated lists
    verified_at  TEXT,                   -- when its link was last checked
    closed_reason TEXT,                  -- "link" (the posting is gone) or "you"; such postings stay closed
    link_state   TEXT                    -- "listed" (its board lists it), "open" (its link shows it),
                                         -- "unknown" (its link could not be read), NULL (not checked yet)
);
"""
# a description shorter than this was not really read (some boards list titles only)
FULL_TEXT = 200
# postings matched on their title alone rank below ones read in full: the title says little
TITLE_ONLY = 0.6
# sources whose postings are checked by opening their links: lists that do not drop closed
# jobs (curated ones), and sources that do not list every open job (sitemaps, Workday's newest)
VERIFY_BY_LINK = ("sitemap", "workday") + CURATED
VERIFY_EVERY_HOURS = 24
# sources read at most this often (hours); the rest are read on every check
CHECK_HOURS = {"workday": 24}
# at most this many Workday companies per data centre in one check (least recently read first):
# Workday limits requests per data centre, across all the companies it hosts there
WORKDAY_PER_CHECK = 6
SORTS = {
    "match": "score DESC, first_seen DESC",
    "posted": "COALESCE(posted_at, '') = '', posted_at DESC, score DESC",
    "found": "first_seen DESC, score DESC",
}
# columns added after the first release, for databases created before them
NEW_COLUMNS = {"skill_score": "REAL", "semantic": "REAL", "evidence": "TEXT", "profile": "TEXT", "extra": "TEXT",
               "verified_at": "TEXT", "closed_reason": "TEXT", "link_state": "TEXT"}
NEW_SOURCE_COLUMNS = {"paused_until": "TEXT"}
# a site that says "slow down" is left alone this long (kept in the database, so restarts respect it)
PAUSE_HOURS = 6


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Feed:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(path, check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA foreign_keys = ON")
        self.con.executescript(SCHEMA)
        have = {r[1] for r in self.con.execute("PRAGMA table_info(postings)")}
        self.con.execute("INSERT OR IGNORE INTO seeded (kind, ref) SELECT kind, ref FROM sources")
        for col, typ in NEW_COLUMNS.items():
            if col not in have:
                self.con.execute(f"ALTER TABLE postings ADD COLUMN {col} {typ}")
        have_src = {r[1] for r in self.con.execute("PRAGMA table_info(sources)")}
        for col, typ in NEW_SOURCE_COLUMNS.items():
            if col not in have_src:
                self.con.execute(f"ALTER TABLE sources ADD COLUMN {col} {typ}")
        self.con.commit()

    def close(self):
        self.con.close()

    # ---- sources --------------------------------------------------------
    def add_source(self, company: str, kind: str, ref: str, options: Optional[Dict[str, Any]] = None) -> int:
        self.con.execute("INSERT OR IGNORE INTO sources (company, kind, ref, options) VALUES (?,?,?,?)",
                         (company, kind, ref, json.dumps(options or {})))
        self.con.commit()
        return self.con.execute("SELECT id FROM sources WHERE kind=? AND ref=?", (kind, ref)).fetchone()["id"]

    def seed(self, path: Path) -> int:
        """Add the starter sources from a YAML file that were never offered before, so new
        starters arrive with updates while a source you removed stays removed."""
        items = yaml.safe_load(path.read_text(encoding="utf-8")) or []
        added = 0
        for s in items:
            key = (s["kind"], str(s["ref"]))
            if self.con.execute("SELECT 1 FROM seeded WHERE kind=? AND ref=?", key).fetchone():
                continue
            self.con.execute("INSERT INTO seeded (kind, ref) VALUES (?,?)", key)
            if not self.con.execute("SELECT 1 FROM sources WHERE kind=? AND ref=?", key).fetchone():
                self.add_source(s["company"], s["kind"], str(s["ref"]), s.get("options"))
                added += 1
        self.con.commit()
        return added

    def sources(self) -> List[Dict[str, Any]]:
        return [dict(r) for r in self.con.execute("SELECT * FROM sources ORDER BY company COLLATE NOCASE")]

    def set_enabled(self, source_id: int, enabled: bool) -> None:
        self.con.execute("UPDATE sources SET enabled=? WHERE id=?", (int(enabled), source_id))
        self.con.commit()

    def remove_source(self, source_id: int) -> None:
        self.con.execute("DELETE FROM sources WHERE id=?", (source_id,))
        self.con.commit()

    def discover(self, posts: List[Posting], via: str) -> int:
        """Add the company job boards that a curated list's links point to, so later checks read
        those companies directly (and see their other openings too). Returns how many are new."""
        added = 0
        for p in posts:
            src = detect_source(p.url)
            if not src or src["kind"] in ("sitemap",) + CURATED:
                continue
            exists = self.con.execute("SELECT 1 FROM sources WHERE kind=? AND ref=?",
                                      (src["kind"], src["ref"])).fetchone()
            if not exists:
                self.add_source(clean_company(p.company) or src["ref"], src["kind"], src["ref"], {"found_via": via})
                added += 1
        return added

    def known(self, url: str) -> bool:
        return self.con.execute("SELECT 1 FROM postings WHERE url=?", (url,)).fetchone() is not None

    # ---- refresh ----------------------------------------------------------
    def refresh(self, vocab: Dict[str, str], log: Log = print,
                lister: Callable[..., List[Posting]] = list_source, workers: int = 8,
                force: bool = False) -> Dict[str, int]:
        """Check every enabled source once. Returns counts of new, still-open and closed postings.

        Sources are read in parallel (each is a different company's site, and each reader keeps
        its own pace with that site); what they return is stored one source at a time."""
        from concurrent.futures import ThreadPoolExecutor, as_completed
        # microseconds: "not seen in this run" must work even for runs a second apart
        run = datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
        totals = {"new": 0, "open": 0, "closed": 0, "failed": 0, "discovered": 0, "later": 0}
        # postings already read in full (threads never touch SQLite); ones stored without a
        # description are tried again
        seen_before = {r[0] for r in self.con.execute(
            "SELECT url FROM postings WHERE length(COALESCE(description, '')) >= ?", (FULL_TEXT,))}

        def read(src: Dict[str, Any]):
            lines: List[str] = []
            try:
                posts = lister(src["kind"], src["ref"], company=src["company"],
                               options=json.loads(src["options"] or "{}"), seen=seen_before.__contains__,
                               log=lines.append)
                return src, posts, None, lines
            except Exception as e:       # one broken source must not stop the others
                return src, None, e, lines

        paused = [x for x in self.sources() if x["enabled"] and (x.get("paused_until") or "") > run[:19] + "Z"]
        if paused:     # even with force: the site asked us to slow down
            log(f"{len(paused)} sources asked us to slow down and are paused: "
                + ", ".join(x["company"] for x in paused[:6]) + ("…" if len(paused) > 6 else ""))
        due = self._spread([x for x in self.sources() if x["enabled"] and x not in paused
                            and (force or self._due(x, run))])
        skipped = sum(x["enabled"] for x in self.sources()) - len(due) - len(paused)
        if skipped:
            log(f"{skipped} Workday companies wait their turn (each is read once a day, a few per check)")
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [pool.submit(read, x) for x in due]
            for fut in as_completed(futures):
                s, posts, err, lines = fut.result()
                for line in lines:
                    log(line)
                if isinstance(err, RateLimited):         # not broken: left alone for a while, then read again
                    until = (datetime.now(timezone.utc) + timedelta(hours=PAUSE_HOURS)).strftime("%Y-%m-%dT%H:%M:%SZ")
                    self.con.execute("UPDATE sources SET paused_until=? WHERE id=?", (until, s["id"]))
                    self.con.commit()
                    log(f"{s['company']}: the site asked us to slow down; paused for {PAUSE_HOURS} hours")
                    totals["later"] += 1
                    continue
                if err is not None or posts is None:
                    self.con.execute("UPDATE sources SET last_checked=?, last_error=? WHERE id=?",
                                     (run, str(err), s["id"]))
                    self.con.commit()
                    log(f"{s['company']}: failed ({err})")
                    totals["failed"] += 1
                    continue
                self._store(s, posts, run, vocab, totals, log)
        self.reclassify()
        return totals

    @staticmethod
    def _spread(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Limit Workday companies per data centre, least recently read first; others all go."""
        by_cluster: Dict[str, List[Dict[str, Any]]] = {}
        rest = []
        for x in sources:
            m = re.match(r"^[\w-]+\.(wd\d+)/", x["ref"]) if x["kind"] == "workday" else None
            (by_cluster.setdefault(m.group(1), []) if m else rest).append(x)
        for group in by_cluster.values():
            group.sort(key=lambda x: x["last_checked"] or "")
            rest += group[:WORKDAY_PER_CHECK]
        return rest

    @staticmethod
    def _due(src: Dict[str, Any], run: str) -> bool:
        """Workday sites are slow to read politely: each is checked at most every CHECK_HOURS
        (a successful check; failed ones are retried). Others are read on every check."""
        hours = CHECK_HOURS.get(src["kind"], 0)
        if not hours or not src["last_checked"] or src["last_error"]:
            return True
        try:
            last = datetime.fromisoformat(src["last_checked"].replace("Z", "+00:00"))
            now_ = datetime.fromisoformat(run.replace("Z", "+00:00"))
        except ValueError:
            return True
        return (now_ - last).total_seconds() >= hours * 3600

    def _store(self, s: Dict[str, Any], posts: List[Posting], run: str, vocab: Dict[str, str],
               totals: Dict[str, int], log: Log) -> None:
        """Keep one source's India student/graduate postings; close the ones it no longer lists."""
        new = kept = 0
        curated = s["kind"] in CURATED
        if curated:     # follow the companies behind a curated list straight to their own boards
            found = self.discover(posts, via=s["company"])
            if found:
                log(f"{s['company']}: found {found} new company job board(s) to watch directly")
            totals["discovered"] += found
        for p in posts:
            if not is_india(p.location, p.remote, p.description):
                continue
            kind = kind_of(p.title, p.description)
            if kind is None and p.extra.get("kind") and not SENIOR.search(p.title):
                kind = p.extra["kind"]          # the list says it is an internship / fresher role
            if kind is None:
                continue
            if curated:
                p.company = clean_company(p.company)
            kept += 1
            extra = {k: v for k, v in p.extra.items() if k in ("stipend", "batch", "work_type", "via") and v}
            if self.known(p.url):      # refresh what may have changed, including the classification
                # a posting found closed (its link is gone, or you said so) stays closed even if a
                # list still shows it; one that only dropped off a listing reopens when it returns
                self.con.execute("UPDATE postings SET last_seen=?, open=(closed_reason IS NULL OR open), "
                                 "link_state=CASE WHEN ? THEN 'listed' ELSE link_state END, title=?, location=?, cities=?, "
                                 "kind=?, tech=? WHERE url=?",
                                 (run, int(not curated), p.title, p.location, json.dumps(cities(p.location)), kind,
                                  int(is_tech(p.title)), p.url))
                old = self.con.execute("SELECT description FROM postings WHERE url=?", (p.url,)).fetchone()[0]
                if len(p.description) >= FULL_TEXT > len(old or ""):     # read in full at last
                    self.set_description(p.url, p.description, vocab, commit=False)
                    if curated:
                        self.con.execute("UPDATE postings SET scam=? WHERE url=?",
                                         (json.dumps(scam_signals(p.description, p.url)), p.url))
                continue
            m = match(f"{p.title}\n{p.description}", vocab)
            score = m.score if len(p.description) >= FULL_TEXT else round(m.score * TITLE_ONLY, 3)
            # employer boards are genuine by construction; curated lists get the scam checks
            scam = scam_signals(p.description, p.url) if curated else []
            self.con.execute("""INSERT INTO postings (url, source_id, company, title, location, cities, remote,
                kind, tech, posted_at, description, score, skill_score, matched, gaps, scam, first_seen, last_seen,
                extra, link_state) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                             (p.url, s["id"], p.company, p.title, p.location, json.dumps(cities(p.location)),
                              int(p.remote), kind, int(is_tech(p.title)), p.posted_at, p.description, score,
                              score, json.dumps(m.matched), json.dumps(m.gaps), json.dumps(scam), run, run,
                              json.dumps(extra), None if curated else "listed"))
            new += 1
        # postings from this source not listed any more have closed. Sitemaps only lead to new
        # pages and Workday lists only its newest jobs, so their postings are checked one by one
        # instead (verify)
        if s["kind"] not in VERIFY_BY_LINK:
            closed = self.con.execute("UPDATE postings SET open=0 WHERE source_id=? AND open=1 AND last_seen<?",
                                      (s["id"], run)).rowcount
            totals["closed"] += closed
        self.con.execute("UPDATE sources SET last_checked=?, last_error=NULL, india_count=? WHERE id=?",
                         (run, kept, s["id"]))
        self.con.commit()
        totals["new"] += new
        totals["open"] += kept
        log(f"{s['company']}: {kept} India roles for students/new grads, {new} new")

    def reclassify(self) -> int:
        """Entry-level postings whose full description asks for years of experience
        ("Software Engineer I" wanting 4-6 years) are hidden: their kind becomes
        "experienced". Their description often arrives after the title did."""
        rows = self.con.execute("SELECT url, title, description FROM postings WHERE kind='entry'").fetchall()
        gone = [r["url"] for r in rows if asks_for_experience(r["description"])]
        self.con.executemany("UPDATE postings SET kind='experienced' WHERE url=?", [(u,) for u in gone])
        self.con.commit()
        return len(gone)

    def rescore(self, vocab: Dict[str, str]) -> int:
        """Recompute skill matches after the candidate's skills change (keeps semantic scores)."""
        rows = self.con.execute("SELECT url, title, description, semantic FROM postings WHERE open=1").fetchall()
        for r in rows:
            m = match(f"{r['title']}\n{r['description']}", vocab)
            skill = m.score if len(r["description"] or "") >= FULL_TEXT else round(m.score * TITLE_ONLY, 3)
            self.con.execute("UPDATE postings SET score=?, skill_score=?, matched=?, gaps=? WHERE url=?",
                             (combined_score(skill, r["semantic"]), skill, json.dumps(m.matched),
                              json.dumps(m.gaps), r["url"]))
        self.con.commit()
        self.reclassify()
        return len(rows)

    def deepen(self, evidence: "Evidence", log: Log = print, limit: Optional[int] = None,
               redo: bool = False, urls: Optional[List[str]] = None) -> int:
        """Semantic fit for open tech postings that have a description: each requirement
        compared with your indexed work. Postings already scored are skipped unless `redo`."""
        sql = "SELECT url, title, description, skill_score, score, profile FROM postings WHERE open=1 AND tech=1 " \
              "AND length(description) > 200"
        args: list = []
        if urls is not None:
            sql += " AND url IN (%s)" % ",".join("?" * len(urls))
            args += urls
        elif not redo:
            sql += " AND semantic IS NULL"
        rows = self.con.execute(sql + " ORDER BY first_seen DESC", args).fetchall()[:limit]
        for r in rows:
            profile = json.loads(r["profile"] or "{}")
            reqs = (profile.get("requirements") or []) + (profile.get("responsibilities") or []) \
                or requirement_lines(r["description"])
            fit = evidence.fit(reqs)
            if fit.score is None:
                continue
            skill = r["skill_score"] if r["skill_score"] is not None else r["score"]
            self.con.execute("UPDATE postings SET semantic=?, score=?, evidence=? WHERE url=?",
                             (fit.score, combined_score(skill, fit.score),
                              json.dumps([asdict(c) for c in fit.lines]), r["url"]))
        self.con.commit()
        if rows:
            log(f"compared {len(rows)} postings' requirements with your work")
        return len(rows)

    def verify(self, log: Log = print, checker: Optional[Callable[[str], Optional[bool]]] = None,
               limit: int = 100, urls: Optional[List[str]] = None, workers: int = 8) -> Dict[str, int]:
        """Open the links of postings whose source cannot tell when they close, and close the ones
        that are gone. Each is checked at most once a day (unless named in `urls`), least recently
        checked first. A link that cannot be read proves nothing and leaves the posting open."""
        from concurrent.futures import ThreadPoolExecutor
        from .fetch import check_open
        checker = checker or check_open
        if urls is not None:
            rows = [r[0] for r in self.con.execute(
                "SELECT url FROM postings WHERE open=1 AND url IN (%s)" % ",".join("?" * len(urls)), urls)]
        else:
            cutoff = (datetime.now(timezone.utc) - timedelta(hours=VERIFY_EVERY_HOURS)).isoformat()
            rows = [r[0] for r in self.con.execute(
                "SELECT p.url FROM postings p JOIN sources s ON s.id = p.source_id WHERE p.open=1 "
                "AND p.dismissed=0 AND s.kind IN (%s) AND (p.verified_at IS NULL OR p.verified_at < ?) "
                "ORDER BY p.verified_at IS NOT NULL, p.verified_at" % ",".join("?" * len(VERIFY_BY_LINK)),
                (*VERIFY_BY_LINK, cutoff))][:limit]
        counts = {"checked": len(rows), "closed": 0, "open": 0, "unknown": 0}
        if not rows:
            return counts
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            results = list(pool.map(lambda u: (u, checker(u)), rows))
        stamp = now()
        for url, state in results:
            if state is False:
                self.con.execute("UPDATE postings SET open=0, closed_reason='link', verified_at=? WHERE url=?",
                                 (stamp, url))
                counts["closed"] += 1 + self._close_copies(url, "link")
            else:
                self.con.execute("UPDATE postings SET verified_at=?, link_state=CASE WHEN link_state='listed' "
                                 "THEN 'listed' ELSE ? END WHERE url=?", (stamp, "open" if state else "unknown", url))
                counts["open" if state else "unknown"] += 1
        self.con.commit()
        log(f"checked {counts['checked']} posting links: {counts['closed']} have closed"
            + (f", {counts['unknown']} could not be read (kept)" if counts["unknown"] else ""))
        return counts

    def _close_copies(self, url: str, reason: str) -> int:
        """The same job reached through another link (a curated list and the company's own board)
        shares its requisition id: close those copies too."""
        rid = requisition_id(url)
        if not rid:
            return 0
        n = 0
        for (other,) in self.con.execute("SELECT url FROM postings WHERE open=1 AND url<>? AND url LIKE ?",
                                         (url, f"%{rid}%")).fetchall():
            if requisition_id(other) == rid:
                self.con.execute("UPDATE postings SET open=0, closed_reason=? WHERE url=?", (reason, other))
                n += 1
        return n

    def mark_closed(self, url: str) -> None:
        """You found it closed: hide it for good (and its copies), even if a list keeps showing it."""
        self.con.execute("UPDATE postings SET open=0, closed_reason='you' WHERE url=?", (url,))
        self._close_copies(url, "you")
        self.con.commit()

    def forget_semantic(self) -> None:
        """Your evidence index changed: semantic scores are recomputed on the next deepen()."""
        self.con.execute("UPDATE postings SET semantic=NULL, evidence=NULL, "
                         "score=COALESCE(skill_score, score)")
        self.con.commit()

    def set_profile(self, url: str, profile: Dict[str, Any], description: Optional[str] = None) -> None:
        """Store the checked AI reading of a posting (and the full description it was read from).
        Its requirements replace the heuristic ones, so the semantic fit is redone."""
        if description:
            self.con.execute("UPDATE postings SET description=? WHERE url=?", (description, url))
        self.con.execute("UPDATE postings SET profile=?, semantic=NULL WHERE url=?", (json.dumps(profile), url))
        self.con.commit()

    def set_description(self, url: str, description: str, vocab: Dict[str, str], commit: bool = True) -> None:
        """A fuller description was fetched: store it and redo the skill match."""
        title = self.con.execute("SELECT title FROM postings WHERE url=?", (url,)).fetchone()
        m = match(f"{title[0] if title else ''}\n{description}", vocab)
        self.con.execute("UPDATE postings SET description=?, skill_score=?, score=?, matched=?, gaps=?, "
                         "semantic=NULL, evidence=NULL WHERE url=?",
                         (description, m.score, m.score, json.dumps(m.matched), json.dumps(m.gaps), url))
        if asks_for_experience(description):
            self.con.execute("UPDATE postings SET kind='experienced' WHERE url=? AND kind='entry'", (url,))
        if commit:
            self.con.commit()

    # ---- reading ------------------------------------------------------------
    def skill_demand(self, family: Optional[str] = None) -> Dict[str, Any]:
        """What open postings for a kind of role ask for: the skills you have (put them on
        your resume) and the ones you lack (worth learning), each with how many postings
        name it. family: ml | data | software (from the job title), or None for all."""
        from collections import Counter
        from src.resume_builder import role_family
        rows = self.con.execute("SELECT title, matched, gaps FROM postings WHERE open=1 AND tech=1 "
                                "AND kind IN ('internship','entry') AND length(description) >= ?",
                                (FULL_TEXT,)).fetchall()
        have: Counter = Counter()
        missing: Counter = Counter()
        n = 0
        for r in rows:
            if family and role_family(r["title"]) != family:
                continue
            n += 1
            have.update(set(json.loads(r["matched"] or "[]")))
            missing.update(set(json.loads(r["gaps"] or "[]")))
        return {"postings": n, "have": have.most_common(), "missing": missing.most_common()}

    def postings(self, kinds=("internship",), include_dismissed: bool = False, only_open: bool = True,
                 since: Optional[str] = None, tech_only: bool = True, sort: str = "match",
                 confirmed_only: bool = False) -> List[Dict[str, Any]]:
        """sort: "match" (best first), "posted" (newest posting date first; undated ones last) or
        "found" (most recently found by the finder first)."""
        sql = "SELECT postings.*, sources.kind AS source_kind FROM postings LEFT JOIN sources " \
              "ON sources.id = postings.source_id WHERE postings.kind IN (%s)" % ",".join("?" * len(kinds))
        args: list = list(kinds)
        if tech_only:
            sql += " AND tech=1"
        if only_open:
            sql += " AND open=1"
        if confirmed_only:      # its board lists it, or its link was opened and the job is there
            sql += " AND link_state IN ('listed', 'open')"
        if not include_dismissed:
            sql += " AND dismissed=0"
        if since:
            sql += " AND first_seen>=?"
            args.append(since)
        order = SORTS.get(sort)
        if order is None:
            raise ValueError(f"unknown sort {sort!r}; use one of {', '.join(SORTS)}")
        rows = self.con.execute(sql + " ORDER BY " + order, args).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for k in ("cities", "matched", "gaps", "scam", "evidence"):
                d[k] = json.loads(d[k] or "[]")
            for k in ("profile", "extra"):
                d[k] = json.loads(d[k] or "{}")
            out.append(d)
        return out

    def dismiss(self, url: str, dismissed: bool = True) -> None:
        self.con.execute("UPDATE postings SET dismissed=? WHERE url=?", (int(dismissed), url))
        self.con.commit()

    def last_refresh(self) -> Optional[str]:
        row = self.con.execute("SELECT MAX(last_checked) FROM sources").fetchone()
        return row[0] if row else None
