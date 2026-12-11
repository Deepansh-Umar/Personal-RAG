"""
Deterministic scan of a checked-out repository. No LLM: everything here is a
fact with a source (a dependency file, an import, a config file), so the LLM
step can be checked against it.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

SKIP_DIRS = {".git", "node_modules", "__pycache__", "venv", ".venv", "env", "dist", "build",
             ".next", ".idea", ".vscode", "site-packages", ".ipynb_checkpoints", "vendor",
             "coverage", ".pytest_cache", "target", "out"}
MAX_FILE_BYTES = 1_000_000

LANG_BY_EXT = {
    ".py": "Python", ".ipynb": "Python (Jupyter)", ".js": "JavaScript", ".jsx": "JavaScript",
    ".mjs": "JavaScript", ".ts": "TypeScript", ".tsx": "TypeScript", ".html": "HTML",
    ".css": "CSS", ".scss": "CSS", ".java": "Java", ".c": "C", ".h": "C", ".cpp": "C++",
    ".cc": "C++", ".hpp": "C++", ".go": "Go", ".rs": "Rust", ".sql": "SQL", ".sh": "Shell",
    ".r": "R", ".kt": "Kotlin", ".php": "PHP", ".rb": "Ruby", ".cs": "C#", ".swift": "Swift",
    ".dart": "Dart", ".vue": "Vue", ".svelte": "Svelte", ".tex": "LaTeX",
}
SOURCE_EXTS = set(LANG_BY_EXT) - {".tex"}

# package / import name -> technology. Keys are lower-case.
TECH = {
    # Python ML / data
    "torch": "PyTorch", "torchvision": "PyTorch", "tensorflow": "TensorFlow", "keras": "Keras",
    "sklearn": "Scikit-Learn", "scikit-learn": "Scikit-Learn", "xgboost": "XGBoost",
    "lightgbm": "LightGBM", "catboost": "CatBoost", "scipy": "SciPy", "statsmodels": "Statsmodels",
    "cv2": "OpenCV", "opencv-python": "OpenCV", "opencv-python-headless": "OpenCV",
    "pil": "Pillow", "pillow": "Pillow", "pandas": "Pandas", "numpy": "NumPy",
    "matplotlib": "Matplotlib", "seaborn": "Seaborn", "plotly": "Plotly", "nltk": "NLTK",
    "spacy": "spaCy", "transformers": "Hugging Face Transformers", "datasets": "Hugging Face Datasets",
    "sentence_transformers": "Sentence-Transformers", "sentence-transformers": "Sentence-Transformers",
    "chromadb": "ChromaDB", "faiss": "FAISS", "faiss-cpu": "FAISS", "langchain": "LangChain",
    "langchain_core": "LangChain", "langchain_community": "LangChain", "langgraph": "LangGraph",
    "openai": "OpenAI API", "anthropic": "Claude API", "google.genai": "Gemini API",
    "google.generativeai": "Gemini API", "google-genai": "Gemini API",
    "google-generativeai": "Gemini API", "ollama": "Ollama", "pytesseract": "Tesseract OCR",
    "joblib": "Joblib", "imblearn": "imbalanced-learn", "shap": "SHAP",
    # Python web / infra
    "flask": "Flask", "fastapi": "FastAPI", "django": "Django", "streamlit": "Streamlit",
    "gradio": "Gradio", "sqlalchemy": "SQLAlchemy", "flask_sqlalchemy": "SQLAlchemy",
    "flask-sqlalchemy": "SQLAlchemy", "psycopg2": "PostgreSQL", "psycopg2-binary": "PostgreSQL",
    "pymongo": "MongoDB", "redis": "Redis", "celery": "Celery", "jwt": "JWT", "pyjwt": "JWT",
    "flask_jwt_extended": "JWT", "flask-jwt-extended": "JWT", "requests": "Requests",
    "httpx": "HTTPX", "bs4": "BeautifulSoup", "beautifulsoup4": "BeautifulSoup",
    "selenium": "Selenium", "playwright": "Playwright", "pydantic": "Pydantic",
    "pytest": "pytest", "uvicorn": "Uvicorn", "sqlite3": "SQLite", "tkinter": "Tkinter",
    "pygame": "Pygame", "jinja2": "Jinja", "flask_login": "Flask-Login", "flask-login": "Flask-Login",
    "flask_restful": "Flask-RESTful", "flask-restful": "Flask-RESTful", "flask_cors": "Flask-CORS",
    "pypdf": "pypdf", "pdfplumber": "pdfplumber", "yfinance": "yfinance", "boto3": "AWS SDK",
    "docker": "Docker SDK", "wandb": "Weights & Biases", "mlflow": "MLflow",
    "mysql.connector": "MySQL", "pymysql": "MySQL", "mysql-connector-python": "MySQL", "typer": "Typer", "click": "Click", "rich": "Rich", "watchdog": "watchdog",
    # JavaScript
    "react": "React", "next": "Next.js", "vue": "Vue", "@angular/core": "Angular",
    "svelte": "Svelte", "express": "Express", "mongoose": "MongoDB", "mongodb": "MongoDB",
    "pg": "PostgreSQL", "mysql2": "MySQL", "mysql": "MySQL", "prisma": "Prisma",
    "@prisma/client": "Prisma", "sequelize": "Sequelize", "firebase": "Firebase",
    "@supabase/supabase-js": "Supabase", "tailwindcss": "Tailwind CSS", "bootstrap": "Bootstrap",
    "vite": "Vite", "typescript": "TypeScript", "axios": "Axios", "socket.io": "Socket.IO",
    "socket.io-client": "Socket.IO", "jsonwebtoken": "JWT", "bcrypt": "bcrypt", "bcryptjs": "bcrypt",
    "redux": "Redux", "@reduxjs/toolkit": "Redux", "react-router-dom": "React Router",
    "chart.js": "Chart.js", "recharts": "Recharts", "d3": "D3.js", "three": "Three.js",
    "jest": "Jest", "vitest": "Vitest", "zod": "Zod", "electron": "Electron",
    "@google/generative-ai": "Gemini API", "@google/genai": "Gemini API",
    "@anthropic-ai/sdk": "Claude API", "react-hook-form": "React Hook Form",
    "@tanstack/react-query": "TanStack Query", "framer-motion": "Framer Motion",
    "@react-pdf/renderer": "React-PDF", "nodemailer": "Nodemailer", "stripe": "Stripe",
    "multer": "Multer", "cors": "CORS", "dotenv": None, "nodemon": None, "eslint": None,
    "prettier": None, "postcss": None, "autoprefixer": None,
}
for _k in list(TECH):
    if _k.startswith("@radix-ui/"):
        TECH[_k] = "Radix UI"

# Techniques recognised from what the code calls (code only; notebook outputs are stripped).
TECHNIQUES = [
    (r"\bTfidfVectorizer\b", "TF-IDF"),
    (r"\bCountVectorizer\b", "Bag of Words"),
    (r"\bLogisticRegression\b", "Logistic Regression"),
    (r"\b(LinearRegression|Ridge|Lasso|ElasticNet)\(", "Linear Regression"),
    (r"\bRandomForest(Classifier|Regressor)\b", "Random Forest"),
    (r"\b(DecisionTree(Classifier|Regressor))\b", "Decision Trees"),
    (r"\b(GradientBoosting(Classifier|Regressor)|XGB(Classifier|Regressor)|LGBM(Classifier|Regressor)|CatBoost(Classifier|Regressor))\b", "Gradient Boosting"),
    (r"\b(SVC|SVR|LinearSVC)\(", "Support Vector Machines"),
    (r"\bKNeighbors(Classifier|Regressor)\b", "k-Nearest Neighbours"),
    (r"\b(KMeans|DBSCAN|AgglomerativeClustering)\b", "Clustering"),
    (r"\bPCA\(", "PCA"),
    (r"\bMLP(Classifier|Regressor)\b", "MLP"),
    (r"\bnn\.(LSTM|GRU|RNN)\b", "RNN"),
    (r"\bnn\.(Conv1d|Conv2d)\b", "CNN"),
    (r"\b(nn\.Transformer\w*|AutoModel\w*|pipeline\(\s*[\"'](text|sentiment|question))", "Transformers"),
    (r"\b(GridSearchCV|RandomizedSearchCV|optuna)\b", "Hyperparameter Tuning"),
    (r"\b(Stratified)?(Group)?KFold\b|\bcross_val_(score|predict)\b|\bcross_validate\b", "Cross-Validation"),
    (r"\b(OneHotEncoder|get_dummies|LabelEncoder|OrdinalEncoder|TargetEncoder)\b", "Categorical Encoding"),
    (r"\b(StandardScaler|MinMaxScaler|RobustScaler)\b", "Feature Scaling"),
    (r"\b(SimpleImputer|KNNImputer|IterativeImputer)\b|\.fillna\(", "Missing-Value Imputation"),
    (r"\b(confusion_matrix|classification_report|f1_score|roc_auc_score|precision_score|recall_score)\b", "Classification Metrics"),
    (r"\b(mean_squared_error|mean_absolute_error|r2_score|mean_squared_log_error)\b", "Regression Metrics"),
    (r"\bVoting(Classifier|Regressor)\b|\bStacking(Classifier|Regressor)\b", "Ensembling"),
    (r"\bSMOTE\b", "Class Imbalance Handling"),
    (r"\b(word_tokenize|stopwords|WordNetLemmatizer|PorterStemmer)\b", "Text Preprocessing"),
    (r"\b(sns\.|plt\.)(hist|box|heatmap|pairplot|countplot|scatter)", "Exploratory Data Analysis"),
]
TECHNIQUES = [(re.compile(rx), name) for rx, name in TECHNIQUES]

# Services used through config strings or HTTP rather than an import (any source file).
USAGE = [(re.compile(rx, re.I), name) for rx, name in [
    (r"RedisCache|redis://|\bStrictRedis\b|\bredis\.(Redis|from_url)\b", "Redis"),
    (r"postgres(ql)?(\+\w+)?://", "PostgreSQL"),
    (r"mysql(\+\w+)?://", "MySQL"),
    (r"mongodb(\+srv)?://", "MongoDB"),
    (r"supabase\.createClient|\bcreateClient\(\s*SUPABASE|@supabase/supabase-js", "Supabase"),
    (r"generativelanguage\.googleapis\.com|from\s+google\s+import\s+genai|google\.generativeai", "Gemini API"),
    (r"api\.openai\.com", "OpenAI API"),
    (r"api\.anthropic\.com", "Claude API"),
    (r"localhost:11434|\bOLLAMA_HOST\b", "Ollama"),
]]

PY_IMPORT = re.compile(r"^\s*(?:from\s+([\w\.]+)\s+import|import\s+([\w\.]+))", re.M)
PY_FROM = re.compile(r"^\s*from\s+([\w\.]+)\s+import\s+([\w\s,]+)", re.M)
JS_IMPORT = re.compile(r"""(?:import\s[^'"]*?from\s*|import\s*\(?\s*|require\(\s*)['"]([^'"./][^'"]*)['"]""")

ENTRY_HINTS = ("main", "app", "index", "server", "manage", "train", "model", "predict",
               "pipeline", "api", "routes", "views", "App")


def _tech_for(name: str) -> str | None:
    n = name.lower().strip()
    if n in TECH:
        return TECH[n]
    if n.startswith("@radix-ui/"):
        return "Radix UI"
    if n.startswith("@") and "/" in n:
        return TECH.get(n)
    root = n.split(".")[0].split("/")[0]
    return TECH.get(root)


def _req_name(line: str) -> str:
    line = line.split("#")[0].strip()
    if not line or line.startswith(("-", "git+", "http")):
        return ""
    return re.split(r"[<>=!~;\[\s@]", line, maxsplit=1)[0].strip()


def _read(path: Path, limit: int = MAX_FILE_BYTES) -> str:
    if path.suffix.lower() == ".ipynb":
        limit = 40_000_000   # notebooks are mostly saved outputs, which are stripped
    try:
        if path.stat().st_size > limit:
            return ""
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def _notebook_code(text: str) -> Tuple[str, str]:
    """(code, markdown) from an .ipynb, ignoring outputs."""
    try:
        nb = json.loads(text)
    except json.JSONDecodeError:
        return "", ""
    code, md = [], []
    for cell in nb.get("cells", []):
        src = "".join(cell.get("source", [])) if isinstance(cell.get("source"), list) else str(cell.get("source", ""))
        (code if cell.get("cell_type") == "code" else md).append(src)
    return "\n".join(code), "\n".join(md)


def clean_readme(text: str) -> str:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)                 # images / badges
    text = re.sub(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)", "", text)
    text = re.sub(r"<img[^>]*>", "", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)                                # other html
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def scan_repo(root: Path) -> Dict[str, Any]:
    loc: Counter = Counter()
    tech: Dict[str, set] = {}
    signals: set = set()
    files: List[Path] = []
    readme = ""
    nb_markdown = []

    def add(t: str | None, source: str):
        if t:
            tech.setdefault(t, set()).add(source)

    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts) or not path.is_file():
            continue
        files.append(rel)
        name, ext = path.name, path.suffix.lower()
        lname = name.lower()

        if lname.startswith("readme") and (not readme or len(rel.parts) == 1):
            readme = _read(path)
        # dependency manifests
        if re.match(r"requirements.*\.txt$", lname) or lname == "pipfile":
            for line in _read(path).splitlines():
                add(_tech_for(_req_name(line)), name)
        elif lname == "pyproject.toml":
            try:
                data = tomllib.loads(_read(path))
                deps = data.get("project", {}).get("dependencies", []) + \
                    list(data.get("tool", {}).get("poetry", {}).get("dependencies", {}).keys())
                for d in deps:
                    add(_tech_for(_req_name(str(d))), name)
            except Exception:
                pass
        elif lname == "package.json":
            try:
                pj = json.loads(_read(path))
                for d in {**pj.get("dependencies", {}), **pj.get("devDependencies", {})}:
                    add(_tech_for(d), name)
            except Exception:
                pass
        elif lname in ("environment.yml", "environment.yaml"):
            for line in _read(path).splitlines():
                add(_tech_for(_req_name(line.strip(" -"))), name)
        # infrastructure signals
        if lname == "dockerfile" or lname.startswith("dockerfile."):
            signals.add("Docker"); add("Docker", name)
        if lname in ("docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml"):
            signals.add("Docker Compose"); add("Docker Compose", name)
        if ".github" in rel.parts and "workflows" in rel.parts:
            signals.add("CI"); add("GitHub Actions", ".github/workflows")
        if lname == "vercel.json":
            signals.add("deployed"); add("Vercel", name)
        if lname == "netlify.toml":
            signals.add("deployed"); add("Netlify", name)
        if lname == "procfile":
            signals.add("deployed")
        if lname.endswith((".db", ".sqlite", ".sqlite3")):
            add("SQLite", name)
        if re.match(r"(test_.*|.*_test|.*\.test|.*\.spec)\.(py|js|ts|jsx|tsx)$", lname) or "tests" in rel.parts:
            signals.add("tests")
        if lname == "license" or lname.startswith("license."):
            signals.add("license")

        if ext in LANG_BY_EXT:
            text = _read(path)
            if ext == ".ipynb":
                code, md = _notebook_code(text)
                nb_markdown.append(md)
                text = code
                signals.add("notebooks")
            if not text:
                continue
            if name.endswith(".min.js"):
                continue
            loc[LANG_BY_EXT[ext]] += sum(1 for l in text.splitlines() if l.strip())
            for rx, name in USAGE:
                if rx.search(text):
                    add(name, f"code in {rel.as_posix()}")
            if ext in (".py", ".ipynb"):
                for a, b in PY_IMPORT.findall(text):
                    add(_tech_for(a or b), f"import in {rel.as_posix()}")
                for mod, names in PY_FROM.findall(text):     # from google import genai -> google.genai
                    for n in re.findall(r"\w+", names):
                        add(TECH.get(f"{mod}.{n}".lower()), f"import in {rel.as_posix()}")
                for rx, name in TECHNIQUES:
                    if rx.search(text):
                        add(name, f"code in {rel.as_posix()}")
            elif ext in (".js", ".jsx", ".ts", ".tsx", ".mjs", ".vue", ".svelte"):
                for mod in JS_IMPORT.findall(text):
                    add(_tech_for(mod), f"import in {rel.as_posix()}")

    # retrieval-augmented generation: a vector store and an LLM API in the same repo
    if {"ChromaDB", "FAISS"} & set(tech) and {"Gemini API", "OpenAI API", "Claude API", "Ollama", "LangChain"} & set(tech):
        add("RAG", "vector store + LLM API")
    langs = {k: v for k, v in loc.most_common() if v >= 10}
    for lang in langs:
        add(lang.replace(" (Jupyter)", ""), "source files")
    # "confirmed": the code imports it or a config file uses it. "declared": only listed
    # in a dependency file, which often holds indirect packages (pip freeze).
    manifests = ("requirements", "pipfile", "pyproject.toml", "package.json", "environment.y")
    tech_status = {t: ("declared" if all(s.lower().startswith(manifests) for s in src) else "confirmed")
                   for t, src in tech.items()}
    return {
        "languages": langs,
        "tech_status": dict(sorted(tech_status.items())),
        "loc": sum(loc.values()),
        "file_count": len(files),
        "tech": {t: sorted(src)[:4] for t, src in sorted(tech.items())},
        "signals": sorted(signals),
        "readme": clean_readme(readme),
        "notebook_markdown": clean_readme("\n".join(nb_markdown))[:3000],
        "tree": tree_outline(files),
        "excerpts": code_excerpts(root, files),
    }


def tree_outline(files: List[Path], limit: int = 70) -> str:
    shown = sorted(files, key=lambda p: (len(p.parts), str(p).lower()))[:limit]
    out = "\n".join(p.as_posix() for p in sorted(shown, key=lambda p: str(p).lower()))
    if len(files) > limit:
        out += f"\n... and {len(files) - limit} more files"
    return out


def code_excerpts(root: Path, files: List[Path], budget: int = 7000, per_file: int = 2200) -> List[Dict[str, str]]:
    """The heads of the files most likely to show what was built."""
    cands = []
    for rel in files:
        ext = rel.suffix.lower()
        if ext not in SOURCE_EXTS or ext in (".css", ".scss", ".html") or rel.name.endswith(".min.js"):
            continue
        if any(p in ("tests", "test", "migrations", "static", "public") for p in rel.parts):
            continue
        size = (root / rel).stat().st_size
        if size < 200 or (size > MAX_FILE_BYTES and ext != ".ipynb"):
            continue
        stem = rel.stem.lower()
        score = (3 if any(stem == h.lower() or stem.startswith(h.lower()) for h in ENTRY_HINTS) else 0) \
            - 0.5 * (len(rel.parts) - 1) + min(size, 40_000) / 20_000
        cands.append((score, rel))
    if not cands:   # static sites: fall back to HTML / CSS
        for rel in files:
            if rel.suffix.lower() in (".html", ".js", ".css") and not rel.name.endswith(".min.js"):
                size = (root / rel).stat().st_size
                if 200 <= size <= MAX_FILE_BYTES:
                    cands.append(((rel.suffix.lower() == ".html") + (rel.stem.lower() == "index"), rel))
    out, used = [], 0
    for _, rel in sorted(cands, key=lambda c: -c[0]):
        text = _read(root / rel)
        if rel.suffix.lower() == ".ipynb":
            text = _notebook_code(text)[0]
        text = "\n".join(l for l in text.splitlines() if l.strip())[:per_file]
        if not text:
            continue
        if used + len(text) > budget:
            break
        out.append({"path": rel.as_posix(), "code": text})
        used += len(text)
    return out
