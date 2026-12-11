# Personal Resume Engine

Turns your GitHub and a short evidence file into a **one-page LaTeX resume tailored to a job description**.

Two parts:

1. **GitHub analyzer** (`analyze_github.py`): scans every public repo you own, works out what you built and with which technologies, and writes a fact-checked portfolio database plus a skills tree.
2. **Resume builder** (`main.py`): reads a job description, picks your most relevant projects, bullets and skills, and compiles a one-page PDF.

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

**Why not vector retrieval?** A person has tens of projects, not millions of documents. Everything fits in memory, so the builder scores all of it directly. Embedding and top-k retrieval would only lose information.

**Confirmed vs declared.** A technology is *confirmed* when your code imports it or a config file uses it, and *declared* when it only appears in a dependency list (which often contains indirect packages). Only confirmed technologies reach a resume.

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

**Your details.** Copy `tests/fixtures/sample_evidence.yaml` to `data/career_evidence.yaml` and fill in your profile, education, experience and any projects you want to describe by hand. Everything in `data/` stays out of git.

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

`main.py` prints the skills the job asks for that are not on your resume, so you know your gaps.

**Closing section.** With `--extras auto` (the default) the builder decides per job: Certifications appear when their `topics` match the job or it asks for certification, and Coding Achievements appear for software-engineering roles (DSA, algorithms, coding rounds). Use `none`, `certifications`, `achievements` or `both` to override.

**Skills you cannot show in code.** List them under `self_reported_skills` in your evidence file. They join the skills tree, and anything under `no_public_evidence` is marked as such, so you know which claims an interviewer may probe.

### Web page

```bash
streamlit run app.py
```

One page: paste a job description, choose a style and closing section, and download the PDF (with a preview and the reasons behind each choice).

---

## Layout

```
analyze_github.py          GitHub analyzer CLI
main.py                    resume builder CLI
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
app.py                     Streamlit page: JD in, PDF out
templates/classic.tex      default style
templates/jake.tex         compact style
tests/                     pytest suite (uses a fictional candidate)
```

## Tests

```bash
python -m pytest
```
