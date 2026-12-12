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

- **Load my data** re-analyses your GitHub (only repositories whose code changed) and refreshes the search index. Run it after setting up or changing your details. Only one load runs at a time.
- **Resume tab:** paste a job description, **fetch it from a job link**, or import it from a PDF, Word, text, Markdown, LaTeX or HTML file. Choose a style and closing section, then download the PDF. The page shows a preview and the reasons behind each choice. **Track this application** saves the job together with a copy of the exact resume generated for it.
- **Application questions tab:** paste a question from the form and choose a length. The tab shows a draft, which can be tailored to the job description from the Resume tab, along with the evidence it used. Edit the draft into your own words and **save it to the answer bank**. When a similar question comes up later, your earlier answers are shown first.
- **Tracker tab:** every application with its status (saved, applied, interviewing, offer, rejected, withdrawn) and notes, both editable in the table. Each one keeps its timeline, the resume sent, the skills matched and missing, and the answers saved for it.

**Job links.** Greenhouse, Lever and Ashby links are read through those boards' public job APIs. Other career pages are read from the structured `JobPosting` data most of them include, or from the page text. LinkedIn, Indeed and Glassdoor are never fetched, because their terms forbid automated access: paste their text instead. Only public `http(s)` addresses are fetched.

Applications live in `data/applications.db`, with each resume copied to `data/applications/<id>/`; both stay out of git.

---

## Layout

```
analyze_github.py          GitHub analyzer CLI
main.py                    resume builder CLI
ask.py                     application-answer CLI (index, search, answer, eval)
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
