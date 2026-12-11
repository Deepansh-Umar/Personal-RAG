"""
The candidate's skills tree, rebuilt from the portfolio DB after every analysed repo.

    category -> skill -> {projects, confirmed_in, strength, last_used}

A skill counts only from the candidate's own (non-fork) repos. "confirmed_in"
lists repos whose code imports or configures it; a skill seen only in
dependency lists is kept but marked declared, and is not offered for resumes.
Techniques the LLM found (e.g. "JWT authentication") are listed as concepts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import yaml

from .store import now

TAXONOMY = {
    "Languages": {"Python", "JavaScript", "TypeScript", "Java", "C", "C++", "Go", "Rust", "SQL",
                  "HTML", "CSS", "Shell", "R", "Kotlin", "PHP", "Ruby", "C#", "Swift", "Dart",
                  "LaTeX", "Vue", "Svelte"},
    "Machine Learning & Data": {"PyTorch", "TensorFlow", "Keras", "Scikit-Learn", "XGBoost",
                                "LightGBM", "CatBoost", "SciPy", "Statsmodels", "OpenCV", "Pillow",
                                "Pandas", "NumPy", "Matplotlib", "Seaborn", "Plotly", "NLTK", "spaCy",
                                "Joblib", "imbalanced-learn", "SHAP", "Tesseract OCR",
                                "Hugging Face Transformers", "Hugging Face Datasets"},
    "ML Techniques": {"TF-IDF", "Bag of Words", "Logistic Regression", "Linear Regression",
                      "Random Forest", "Decision Trees", "Gradient Boosting", "Support Vector Machines",
                      "k-Nearest Neighbours", "Clustering", "PCA", "MLP", "RNN", "CNN", "Transformers",
                      "Hyperparameter Tuning", "Cross-Validation", "Categorical Encoding",
                      "Feature Scaling", "Missing-Value Imputation", "Classification Metrics",
                      "Regression Metrics", "Ensembling", "Class Imbalance Handling",
                      "Text Preprocessing", "Exploratory Data Analysis", "Weights & Biases", "MLflow"},
    "LLMs & GenAI": {"RAG", "LangChain", "LangGraph", "OpenAI API", "Claude API", "Gemini API", "Ollama",
                     "ChromaDB", "FAISS", "Sentence-Transformers"},
    "Frontend": {"React", "Next.js", "Angular", "React Router", "Redux", "Tailwind CSS",
                 "Bootstrap", "Vite", "Chart.js", "Recharts", "D3.js", "Three.js", "Radix UI",
                 "Framer Motion", "React Hook Form", "TanStack Query", "React-PDF", "Axios",
                 "Streamlit", "Gradio"},
    "Backend & APIs": {"Flask", "FastAPI", "Django", "Express", "Node.js", "Celery", "JWT",
                       "Flask-Login", "Flask-RESTful", "Flask-CORS", "Uvicorn", "Pydantic",
                       "Socket.IO", "bcrypt", "Multer", "Nodemailer", "Stripe", "Requests",
                       "HTTPX", "Zod", "CORS"},
    "Databases": {"SQLite", "PostgreSQL", "MySQL", "MongoDB", "Redis", "SQLAlchemy", "Prisma",
                  "Sequelize", "Firebase", "Supabase"},
    "DevOps & Deployment": {"Docker", "Docker Compose", "GitHub Actions", "Vercel", "Netlify",
                            "AWS SDK", "Heroku"},
    "Testing & Tooling": {"pytest", "Jest", "Vitest", "Selenium", "Playwright", "BeautifulSoup",
                          "Click", "Typer", "Rich", "watchdog", "Tkinter", "Pygame", "Electron",
                          "pypdf", "pdfplumber", "Jinja"},
}
_CATEGORY_OF = {t: cat for cat, items in TAXONOMY.items() for t in items}


def build_skills(projects: List[Dict[str, Any]],
                 self_reported: Dict[str, List[str]] | None = None) -> Dict[str, Any]:
    skills: Dict[str, Dict[str, Any]] = {}
    concepts: Dict[str, set] = {}
    for p in projects:
        if p.get("is_fork") and not p.get("include"):
            continue
        last = str(p.get("pushed_at") or "")[:7]
        for tech, info in p["tech"].items():
            s = skills.setdefault(tech, {"projects": set(), "confirmed_in": set(), "last_used": ""})
            s["projects"].add(p["name"])
            if info["status"] == "confirmed":
                s["confirmed_in"].add(p["name"])
            s["last_used"] = max(s["last_used"], last)
        for t in p.get("techniques") or []:
            concepts.setdefault(t, set()).add(p["name"])

    tree: Dict[str, Dict[str, Any]] = {}
    for tech, s in skills.items():
        n = len(s["confirmed_in"])
        entry = {
            "status": "confirmed" if n else "declared",
            "strength": "strong" if n >= 3 else "used" if n >= 1 else "listed only",
            "projects": sorted(s["projects"]),
            "confirmed_in": sorted(s["confirmed_in"]),
            "last_used": s["last_used"],
        }
        tree.setdefault(_CATEGORY_OF.get(tech, "Other Tools"), {})[tech] = entry

    # skills you report yourself (tools, CS fundamentals...). Code evidence always wins.
    have = {t.lower() for cat in tree.values() for t in cat}
    for group, items in (self_reported or {}).items():
        no_evidence = group == "no_public_evidence"
        for t in items or []:
            t = str(t).strip()
            if not t or t.lower() in have:
                continue
            cat = _CATEGORY_OF.get(t, "Other Tools" if no_evidence else group)
            tree.setdefault(cat, {})[t] = {
                "status": "self-reported",
                "strength": "no public evidence" if no_evidence else "self-reported",
                "projects": [], "confirmed_in": [], "last_used": "",
            }
            have.add(t.lower())

    order = list(TAXONOMY) + [c for c in tree if c not in TAXONOMY and c != "Other Tools"] + ["Other Tools"]
    tree = {cat: dict(sorted(tree[cat].items(), key=lambda kv: (-len(kv[1]["confirmed_in"]), kv[0].lower())))
            for cat in order if cat in tree}
    return {
        "generated": now(),
        "note": "Built from your own (non-fork) GitHub repos plus self_reported_skills in your "
                "evidence file. 'confirmed' = the code uses it; 'declared' = only in a dependency "
                "list; 'self-reported' = your own claim, not visible in public code.",
        "skills": tree,
        "concepts": {c: sorted(r) for c, r in sorted(concepts.items(), key=lambda kv: (-len(kv[1]), kv[0].lower()))},
    }


def write_skills(projects: List[Dict[str, Any]], path: Path,
                 self_reported: Dict[str, List[str]] | None = None) -> Dict[str, Any]:
    data = build_skills(projects, self_reported)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100), encoding="utf-8")
    return data


def confirmed_skills(path: Path) -> List[str]:
    """Skill names that are confirmed in code, for the resume builder."""
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [name for cat in (data.get("skills") or {}).values() for name, info in cat.items()
            if info.get("status") == "confirmed"]
