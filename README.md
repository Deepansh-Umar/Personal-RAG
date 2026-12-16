# Personal Resume Engine

Turns your GitHub and a short evidence file into a **one-page LaTeX resume tailored to a job description**, and drafts **grounded answers to application-form questions**.

Three parts:

1. **GitHub analyzer** (`analyze_github.py`): scans every public repo you own, works out what you built and with which technologies, and writes a fact-checked portfolio database plus a skills tree.
2. **Resume builder** (`main.py`): reads a job description, picks your most relevant projects, bullets and skills, and compiles a one-page PDF.
3. **Application answers** (`ask.py`): retrieval-augmented answers to questions like "Describe a project you are proud of", built from your repos and resume, with the evidence for each answer and checks on what it claims.

Nothing is invented. Every technology on the resume is one your code actually uses, and every bullet written by an LLM is checked against the repository: a number or a technology that does not appear there keeps the bullet off the resume.

---

## How it works

```
GitHub API ──> shallow clones ──> static scan ──────────> LLM analysis ──> fact checks
                                  (languages, deps,       (summary, features,   (numbers & tech
                                   imports, Docker, CI,    techniques, bullets)  must exist in
                                   tests, README, code)                          the repo)
                                          │                                          │
                                          └──────────> data/portfolio.db <───────────┘
                                                       data/portfolio.md   (readable report)
                                                       data/skills.yaml    (skills tree)

job description ──> match against YOUR skills ──> rank projects & bullets ──> LaTeX ──> one-page PDF
                    (gaps reported, never added)   (fixed: header, education)    (auto-trimmed to fit)
```

**How projects and skills are chosen.** Each project scores on the JD's skills named in its bullets and stack, plus how well its indexed evidence covers the requirements by meaning. The job title adds a smaller push toward the matching kind of work: software projects for a SWE title, ML projects for an ML or AI title. Projects you wrote up in `career_evidence.yaml` edge out the analyzer's. A JD that names nothing you have (an SAP ABAP role, say) still gets your relevant projects rather than noise. Skill lines follow the same role: a software resume leads with languages and Web & Backend and keeps at most six lines. A project whose `github_url` names no repo of yours is flagged in the Resume tab, since it would print a dead link and repeat the analyzer's copy of the same repo.

**Where retrieval is used, and where it is not.** The resume builder ranks a few dozen structured projects, so it scores all of them directly: top-k retrieval would only lose information. Open-ended form questions are different: answering them means searching free text across every README, notebook and source file, which is what the answer assistant's retrieval is for.

**Confirmed vs declared.** A technology is *confirmed* when your code imports it or a config file uses it, and *declared* when it only appears in a dependency list (which often contains indirect packages). Only confirmed technologies reach a resume.

---

## Application answers (RAG)

```
evidence file ─┐                               question ──> personal fact? ──yes──> application_facts.yaml
portfolio.db  ─┼─> chunks ──> local embeddings ──> Chroma          │ no                 (never generated)
READMEs, code ─┘   (header     (bge-small,        (one collection   ▼
                    per chunk)  on your CPU)       per user)    hybrid search: vector + BM25, fused by RRF,
                                                                 at most 2 chunks per repository
                                                                    │
                                                                    ▼
                                         LLM drafts from numbered sources ──> checks: cited sources exist,
                                         ("say what is missing,                numbers appear in them, tech is
                                           never fill gaps")                   confirmed in your code, length
```

- **Indexing stays on your machine.** Embeddings are computed locally. Only the handful of chunks retrieved for a question go to the LLM you configured.
- **Incremental.** Each chunk carries a fingerprint. Re-indexing embeds only what changed and removes what disappeared; minified or bundled files are skipped.
- **Personal facts are never generated.** Notice period, salary, start date, visa and relocation questions are answered verbatim from `data/application_facts.yaml` (template: `examples/application_facts.example.yaml`), or you are told which line to fill in.
- **Every answer shows its evidence.** The answer lists the chunks it used, and warns about anything it cannot back up: a number that is not in the sources, or a technology your public code does not use.

### Retrieval quality

30 typical application questions, each labelled with the repositories (or resume) a good answer has to draw on ([eval/questions.yaml](eval/questions.yaml)), k = 6:

| Retrieval | hit@6 | recall@6 | MRR |
|---|---|---|---|
| vector only | 0.87 | 0.66 | 0.65 |
| vector, max 2 chunks per repo | 0.87 | 0.71 | 0.65 |
| hybrid (vector + BM25, RRF), max 3 per repo | 0.97 | 0.78 | 0.78 |
| **hybrid (vector + BM25, RRF), max 2 per repo** (default) | **1.00** | **0.83** | **0.79** |

hit@6: at least one expected source retrieved. recall@6: share of expected sources retrieved. MRR: mean reciprocal rank of the first expected source.
Keyword search fixes the questions that hinge on exact terms ("REST API", "authentication"), and the per-repo cap stops one long README from taking every slot.
These numbers come from the same questions used while developing the retriever, so they are optimistic; a held-out set would be the honest next step.
Reproduce them with `python ask.py --eval eval/questions.yaml --compare`.

---

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

**LaTeX compiler.** The builder uses whichever it finds: `tools/tectonic.exe`, or `tectonic`, `latexmk`, `pdflatex`, `xelatex` on your PATH. [Tectonic](https://github.com/tectonic-typesetting/tectonic/releases) is a single executable: put it in `tools/`. Its first compile downloads the LaTeX packages it needs.

**LLM for the analyzer.** Copy `.env.example` to `.env` and add a key. `.env` is ignored by git.

| Provider | Setting | Notes |
|---|---|---|
| Gemini | `GEMINI_API_KEY` | Free tier works; requests are paced and retried automatically |
| OpenAI-compatible | `OPENAI_API_KEY`, `OPENAI_BASE_URL` | OpenAI, Groq, OpenRouter, LM Studio |
| Anthropic | `ANTHROPIC_API_KEY` | |
| Ollama | none | Fully local, but slow without a GPU (minutes per repo) |

**Your details.** Copy `tests/fixtures/sample_evidence.yaml` to `data/career_evidence.yaml` and fill in your profile, education, experience and any projects you want to describe by hand. For application forms, also copy `examples/application_facts.example.yaml` to `data/application_facts.yaml`. Everything in `data/` stays out of git.

**Embedding model.** The first index build downloads `BAAI/bge-small-en-v1.5` (about 130 MB); after that it loads from the local cache.

---

## Usage

```bash
# 1. Analyse your GitHub (re-runs only re-analyse repos whose code changed)
python analyze_github.py                      # user taken from your evidence file
python analyze_github.py --user octocat --provider gemini
python analyze_github.py --scan-only          # static facts only, no LLM

# review data/portfolio.md, then curate:
python analyze_github.py --exclude some-repo
python analyze_github.py --include a-fork-you-contributed-to
python analyze_github.py --rename ParkEase-V2 "ParkEase: Smart Parking System"

# 2. Build a resume for a job
python main.py --jd job.txt                   # -> output/resume_<company>.pdf
python main.py --jd job.txt --no-github       # only your hand-written evidence
python main.py --jd job.txt --llm             # also reword bullets with an LLM (guard-railed)
python main.py --jd job.txt --template jake   # compact style instead of classic
python main.py --jd job.txt --extras both     # force Certifications + Coding Achievements
```

```bash
# 3. Answer application questions
python ask.py --index                                   # build / refresh the search index
python ask.py "Describe a project you are proud of" --jd job.txt --length short
python ask.py --search "caching"                        # see what would be retrieved, no LLM
```

`main.py` prints the skills the job asks for that are not on your resume, so you know your gaps.

**Closing section.** With `--extras auto` (the default) the builder decides per job: Certifications appear when their `topics` match the job or it asks for certification, and Coding Achievements appear for software-engineering roles (DSA, algorithms, coding rounds). Use `none`, `certifications`, `achievements` or `both` to override.

**Skills you cannot show in code.** List them under `self_reported_skills` in your evidence file. They join the skills tree, and anything under `no_public_evidence` is marked as such, so you know which claims an interviewer may probe.

### Web page

```bash
streamlit run app.py
```

Or, on Windows especially, `python start_app.py`. It runs the app in the background with a console of its own, so a stop signal meant for the terminal you started it from can't stop it. It also opens the browser and writes any stop signal it receives to `data/app.log`. Stop it with `python start_app.py --stop`; check it with `--status`.

- **Load my data** re-analyses your GitHub (only repositories whose code changed) and refreshes the search index. Run it after setting up or changing your details. Only one load runs at a time.
- **Find internships tab:** internships (optionally entry-level roles too) in India, read straight from companies' own job boards and DebugWithShubham's hand-checked list. A search bar matches title, company, skill, city or text, and the city filter always offers the main tech cities (Hyderabad, Bengaluru, Pune and others). Postings are sorted by best match, newest posting date or most recently found. Each one shows the skills you have and the ones you're missing, plus "New", stipend and batch badges. **Why this match** lists the requirements your projects cover best, with the closest evidence, and the ones you have little evidence for. **Read this JD with AI** adds a checked reading of the posting. **Tailor & track** builds a resume for a posting and adds it to the tracker in one click. **Closed** removes a posting that no longer takes applications, for good. **Re-check these links** opens the shown postings' links and removes the ones that have closed. Under **Sources** you see the companies being checked; add one by pasting its careers link.
- **Resume tab:** paste a job description, **fetch it from a job link**, or import it from a PDF, Word, text, Markdown, LaTeX or HTML file. Choose a style and closing section, optionally have the AI read the job description first, then download the PDF. The page shows a preview and the reasons behind each choice. **Track this application** saves the job together with a copy of the exact resume generated for it.
- **Application questions tab:** paste a question from the form and choose a length. The tab shows a draft, which can be tailored to the job description from the Resume tab, along with the evidence it used. Edit the draft into your own words and **save it to the answer bank**. When a similar question comes up later, your earlier answers are shown first. Ask it for advice instead, such as "what skills should I add for a SWE role?", and it counts what the open postings for that kind of role in your feed ask for: the skills you have (make them prominent) and the ones you don't (worth learning).
- **Tracker tab:** one card per application, filtered by status (with counts) or searched by company or role. The status dropdown on each card (saved, applied, interviewing, offer, rejected, withdrawn) saves as soon as you pick. **Details & notes** has a notes box with a Save button, the posting link, the resume you sent, the job, your saved answers and the timeline. A red badge shows when the posting has closed. Each one keeps its timeline, the resume sent, the skills matched and missing, and the answers saved for it.

**Job links.** Greenhouse, Lever, Ashby, SmartRecruiters and Workday links are read through those boards' public job APIs. Other career pages are read from the structured `JobPosting` data most of them include, or from the page text. LinkedIn, Indeed and Glassdoor are never fetched, because their terms forbid automated access: paste their text instead. Only public `http(s)` addresses are fetched.

**Where internships come from.** Postings come from employers' own boards, which are genuine by construction, and from [DebugWithShubham](https://debugwithshubham.com/jobs)'s hand-checked list of links to official careers pages, credited on every posting.

| Source | How it is read |
|---|---|
| Greenhouse, Lever, Ashby | Their public job-board APIs, one request per company |
| SmartRecruiters | Its public postings API filtered to India, plus one request per relevant posting for its description |
| Workday (e.g. Salesforce, Novartis, NVIDIA) | The JSON search the careers page itself uses, filtered to India: the newest 60 jobs, plus one request per new student/graduate posting for its description. Workday limits request rates per data centre (wd1, wd5, …) across all the companies it hosts there. So requests to one data centre are spaced 3 s apart, at most 6 of its companies are read per check (least recently read first), and each Workday company is read at most once a day (`--force` overrides). On a "429 slow down" the finder leaves that data centre alone for 15 minutes instead of retrying, and the companies it skipped are read on a later check. robots.txt is respected. |
| DebugWithShubham | The public list behind his jobs page, one request per check (listings from the last 45 days). Each description is read once from the company's own page. When a listing links to a company board the finder supports, that board is **added as a source automatically** ("Found via" in Sources), so the company is watched directly from then on, including openings the list never mentions. |
| Careers sitemaps (e.g. Wells Fargo) | The sitemap lists job pages. Only pages whose URL looks like an internship or graduate role are opened, each once, a second apart, and only where robots.txt allows. |

The starter list, [examples/job_sources.yaml](examples/job_sources.yaml), has 58 companies, each checked against its live board, including Hyderabad employers such as Salesforce, Novartis, Evernorth, Thomson Reuters, Broadridge, Carrier, Bristol Myers Squibb, Zoetis, Vanguard, Zenoti and HighRadius. New starters added in later versions reach existing databases too; a source you removed stays removed. Sources are read in parallel. The finder keeps roles located in India (or remote and open to India) that are internships, apprenticeships or trainee roles, or entry-level ones on request. It drops senior titles, entry-level titles whose description asks for 3+ years of experience ("Software Engineer I, 4-6 years of SAP ABAP") unless it also welcomes freshers, and by default non-tech roles. Skills are matched on the job itself: "About us", benefits and equal-opportunity text are left out, so "any protected classification" in a legal footer is not the ML skill Classification. Postings that disappear from a board are marked closed. Lists that keep closed jobs (curated lists), and sources that don't list every open job (Workday's newest, sitemaps), are handled differently: every check opens up to 60 of their posting links, each at most once a day. A posting whose link is gone (404/410, off its board, past its closing date, or whose page says it is closed or filled) is closed, together with copies of the same job reached through other links (matched by requisition id, e.g. R5058608). A link that can't be read proves nothing, so the posting stays. Closed postings never come back, even if a list keeps showing them. Postings from anywhere else (curated lists, pasted text, other sites) are checked for common Indian internship-scam signs: a fee, WhatsApp-only applications, a personal email address, requests for Aadhaar or bank details, data-entry "work from home" offers, or an apply link that is a Google/Microsoft form or a short link instead of a careers site.

**Matching.** A posting's match is half *skills* (the share of the skills it names that you have, smoothed) and half *meaning*. For meaning, its technical requirement lines are embedded with the same local model as your evidence (bge-small) and compared with every chunk of it: resume bullets, GitHub analyses, READMEs and code. Each requirement gets a coverage score and the evidence closest to it. Generic lines ("good communication skills") are left out because they are close to everything. On 29 live postings, this told tech roles from non-tech ones with AUC 0.86, against 0.72 for raw similarity over all lines. Without a search index (before **Load my data**) the match is skills only.

**AI reading of a JD** (optional; uses the LLM in `.env`). It extracts must-haves vs nice-to-haves, requirements, eligibility (graduation years, degrees, CGPA), stipend, duration, work mode, deadline, interview rounds and red flags. Everything is checked against the posting's own text: skills it does not name, and numbers it does not contain, are dropped and listed as dropped. The checked requirements then drive the meaning match. On the Resume tab, its skills feed the tailoring, and projects are also ranked by how well each repository's evidence covers the job's requirements. That lifts a project that does what the job asks without using its exact keywords.

From the command line: `python find_internships.py` (add `--entry`, `--city Hyderabad`, `--search "machine learning"`, `--min-match 0.5`, `--list`, `--force`, `--sources`).

Applications live in `data/applications.db`, with each resume copied to `data/applications/<id>/`; both stay out of git.

---

## Layout

```
analyze_github.py          GitHub analyzer CLI
main.py                    resume builder CLI
ask.py                     application-answer CLI (index, search, answer, eval)
find_internships.py        internship finder CLI
src/
  resume_builder.py        JD matching, selection, LaTeX rendering, compilation
  portfolio/
    github.py              GitHub API, commit shares, shallow clones
    scan.py                deterministic repo scan
    analyze.py             LLM prompt and fact checks
    llm.py                 Ollama / Gemini / OpenAI-compatible / Anthropic
    store.py               SQLite schema
    report.py              portfolio.md
    skills.py              skills.yaml
  answers/
    chunks.py              evidence and repos -> chunks
    index.py               local embeddings, Chroma store, hybrid BM25 + vector search
    facts.py               personal-fact questions (never generated)
    answer.py              grounded drafting and claim checks
    evaluate.py            hit@k / recall@k / MRR
    pipeline.py            "Load my data": GitHub analysis + index refresh
  jd_import.py             job description from PDF / Word / text / HTML
  jobs/
    boards.py              list a company's jobs (Greenhouse / Lever / Ashby / SmartRecruiters / Workday /
                           sitemap / DebugWithShubham), find company boards behind curated links
    feed.py                India + internship filters, scam signs, scoring, refresh bookkeeping
    understand.py          requirement lines, matching by meaning against your evidence, AI JD reading
    fetch.py               job description from a link (Greenhouse / Lever / Ashby / JSON-LD / page)
    tracker.py             applications, status history, answer bank (SQLite)
app.py                     Streamlit app: resume + application questions
eval/questions.yaml        labelled retrieval questions
scripts/license_report.py  dependency license inventory
docs/LICENSING.md          licenses, model / API terms, product obligations
templates/classic.tex      default style
templates/jake.tex         compact style
tests/                     pytest suite (uses a fictional candidate)
```

## Tests

```bash
python -m pytest
```

## Licensing

Copyright (c) 2026 Deepansh Umar. All rights reserved: the code is public for viewing and evaluation only (see [LICENSE](LICENSE)). Third-party licenses, model and API terms, and what a product version would need are tracked in [docs/LICENSING.md](docs/LICENSING.md).
