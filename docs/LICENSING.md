# Licensing and third-party terms

This page tracks everything this project depends on that comes with conditions:
code licenses, models, external tools, APIs and, if this ever becomes a product,
the obligations that come with handling other people's data.
It reports what each item declares and is **not legal advice**.
Update it whenever a dependency, model, template or external service is added.

## This project's own license

**All rights reserved** (see [LICENSE](../LICENSE)). The repository is public so it
can be read and evaluated, but nobody may reuse, modify or redistribute the code
without permission. GitHub's terms still let visitors view and fork it on GitHub.

If the plan changes, these are the usual alternatives:

The license to choose depends on the plan:

| If the goal is… | Typical choice | Effect |
|---|---|---|
| A portfolio piece anyone may learn from and reuse | MIT or Apache-2.0 | Anyone, including competitors, may use it, even in closed products |
| Open source, but no one may run a closed hosted copy | AGPL-3.0 | Anyone who runs a modified version as a service must publish their changes |
| A product that might be sold, with the code visible | Source-available (e.g. BSL 1.1) or keep "all rights reserved" | Others may read it but not reuse it commercially |

A license can be added later. Code already released under a license stays
available under it, so choose deliberately.

## Python packages

Every package the app installs (108, direct and indirect) is listed with its
declared license in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
Regenerate it after changing `requirements.txt`:

```bash
python scripts/license_report.py           # rewrite the table
python scripts/license_report.py --check   # exit 1 on GPL/AGPL or undeclared licenses (for CI)
```

Status: 105 permissive (MIT, BSD, Apache-2.0…), 3 weak copyleft, 0 strong copyleft.

| Package | License | What it means here |
|---|---|---|
| certifi, orjson, tqdm | MPL-2.0 (orjson and tqdm are dual/multi-licensed) | File-level copyleft: only changes to *their own files* would have to be shared. Using them unmodified places no conditions on this project's code. |

Avoid adding packages under GPL or AGPL (PyMuPDF is AGPL, for example) unless
the project itself adopts a compatible license.

## Models, tools and templates

| Item | License | How it is used | Obligation |
|---|---|---|---|
| `BAAI/bge-small-en-v1.5` embedding model | MIT | Downloaded at first run into the user's Hugging Face cache; not stored in this repo | None while it is downloaded, not redistributed |
| Tectonic (LaTeX engine) | MIT | The user places `tectonic.exe` in `tools/` (ignored by git) | None while not redistributed; include its MIT notice if a bundle ships it |
| LaTeX packages fetched by Tectonic | Mostly LPPL / MIT / public domain | Downloaded at compile time | None for the generated PDFs, which belong to the user |
| `templates/jake.tex` | Derived from Jake Gutierrez's resume template (`jakegut/resume`, MIT), itself based on `sb2nov/resume` (MIT) | Rewritten here to use this project's macros | MIT requires keeping the notice: the original copyright line (2020, Jake Gutierrez) and the license text are in the template's header. |
| `templates/classic.tex` | Original to this project | Default style | None |

## External services

| Service | Terms that matter |
|---|---|
| Gemini API (default LLM) | On the free tier Google may use prompts and responses to improve its products. A paid (billing-enabled) key keeps the data out of that. A product handling other people's resumes should use a paid tier, or let each user bring their own key. Google's terms also set a minimum user age. |
| OpenAI / Anthropic APIs | API inputs are not used for training by default. Usage policies apply to what is generated. |
| GitHub REST API | Public data only. Rate limits apply (60 requests an hour without a token), and the GitHub Terms of Service govern automated access. Repositories are analysed only for the user who owns them. |
| Hugging Face Hub | Used once to download the embedding model. The app then loads it from the local cache, and Hub telemetry is turned off. |
| Job boards | Links are read through Greenhouse's, Lever's and Ashby's public job-board APIs, which exist for showing postings elsewhere. Other career pages are read once, on the user's request, like a browser would. LinkedIn, Indeed and Glassdoor forbid automated access, so the app refuses their links and asks for pasted text. Batch or scheduled crawling would need each site's terms and robots.txt checked first. |

Telemetry: Chroma's anonymous telemetry and Streamlit's usage statistics are both
turned off, so the app sends nothing anywhere except the LLM calls the user configures.

## If this becomes a product that stores other people's data

- **Law:** India's Digital Personal Data Protection Act 2023 (and the GDPR for EU users)
  requires informed consent, use limited to the stated purpose, and deletion on request.
- **Privacy policy:** say exactly what is stored, where, and which LLM provider sees which
  snippets (retrieved chunks are sent to the LLM; embeddings stay on the server).
- **Isolation:** each user has their own vector collection (already the case) and their own
  rows in the application database.
- **Keys:** user-supplied API keys are never written to disk or logs (the current code reads
  them from the environment only).
- **Ownership:** generated resumes and answers belong to the user; the terms should say so.
- **Deletion:** one action that removes a user's clones, database rows, vectors and files.
