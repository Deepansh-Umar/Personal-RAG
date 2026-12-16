import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import resume_builder as rb
from src.portfolio import analyze as an
from src.portfolio.github import username_from
from src.portfolio.llm import LLM, parse_json
from src.portfolio.scan import scan_repo
from src.portfolio.store import PortfolioDB

FIXTURE = Path(__file__).parent / "fixtures" / "sample_evidence.yaml"


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "parking"
    (r / "backend").mkdir(parents=True)
    (r / "README.md").write_text(
        "# Parking App\n![badge](x.svg)\nBook slots online. Supports 3 user roles.\n"
        "<img src='a.png'>Built with Flask and SQLite.", encoding="utf-8")
    (r / "requirements.txt").write_text("flask==3.0\nclick==8.1\nredis>=4\n", encoding="utf-8")
    (r / "backend" / "app.py").write_text(
        "from flask import Flask\nimport sqlite3\n\napp = Flask(__name__)\n" + "x = 1\n" * 60, encoding="utf-8")
    (r / "Dockerfile").write_text("FROM python:3.12\n", encoding="utf-8")
    (r / "node_modules").mkdir()
    (r / "node_modules" / "junk.js").write_text("import React from 'react'\n" * 50, encoding="utf-8")
    return r


META = {"name": "parking", "html_url": "https://github.com/alex-example/parking", "homepage": "",
        "description": "Parking booking app", "topics": [], "language": "Python", "fork": False}


def test_scan_finds_tech_with_status_and_skips_vendor_dirs(repo):
    s = scan_repo(repo)
    assert s["tech_status"]["Flask"] == "confirmed"        # imported in code
    assert s["tech_status"]["SQLite"] == "confirmed"
    assert s["tech_status"]["Redis"] == "declared"          # requirements.txt only
    assert "React" not in s["tech"]                          # node_modules ignored
    assert "Docker" in s["signals"]
    assert "badge" not in s["readme"] and "<img" not in s["readme"]
    assert s["excerpts"][0]["path"] == "backend/app.py"


def test_fact_check_flags_invented_numbers_and_tech(repo):
    s = scan_repo(repo)
    answer = {
        "title": "Parking App", "summary": "Books slots.", "category": "Backend & APIs",
        "project_kind": "original", "complexity": "small", "features": ["slot booking"],
        "techniques": [], "tech_used": ["Flask", "SQLite", "Kubernetes"],
        "resume_bullets": [
            "Built a Flask and SQLite booking API supporting 3 user roles.",
            "Served 10,000 users with Flask.",
            "Deployed the app on Kubernetes.",
        ],
        "resume_worthy": True, "worthy_reason": "Real app",
    }
    out, bullets = an.check(answer, META, s)
    assert out["tech_used"] == ["Flask", "SQLite"]
    assert [b["verified"] for b in bullets] == [True, False, False]
    assert "10,000" in bullets[1]["issues"][0]
    assert "Kubernetes" in bullets[2]["issues"][0]
    assert bullets[0]["skills"] == ["Flask", "SQLite"]


def test_forks_are_never_resume_worthy(repo):
    out, _ = an.check({"resume_worthy": True, "resume_bullets": []}, {**META, "fork": True}, scan_repo(repo))
    assert out["resume_worthy"] is False


class FakeLLM(LLM):
    name, model = "fake", "m1"

    def json(self, prompt, system="", timeout=0):
        assert "parking" in prompt and "Flask" in prompt
        return {"title": "Parking App", "summary": "s", "category": "Backend & APIs",
                "project_kind": "original", "complexity": "medium", "features": [], "techniques": [],
                "tech_used": ["Flask"], "resume_worthy": True, "worthy_reason": "r",
                "resume_bullets": ["Built a Flask booking API with SQLite storage.", "Scaled to 99 servers."]}


def test_db_roundtrip_curation_and_resume_projects(repo, tmp_path):
    db_path = tmp_path / "p.db"
    db = PortfolioDB(db_path)
    s = scan_repo(repo)
    db.upsert_repo({**META, "stargazers_count": 0}, s, "sha1", 1.0, 1)
    assert db.needs_analysis("parking", "sha1", "fake:m1", an.PROMPT_VERSION)
    a, b = an.analyze(FakeLLM(), META, s, 1.0, 1)
    db.save_analysis("parking", "sha1", "fake:m1", an.PROMPT_VERSION, a, b)
    assert not db.needs_analysis("parking", "sha1", "fake:m1", an.PROMPT_VERSION)
    assert db.needs_analysis("parking", "sha2", "fake:m1", an.PROMPT_VERSION)   # new commit
    db.set_curation("parking", title="ParkEase")
    db.close()

    projects = rb.github_projects(db_path)
    assert len(projects) == 1
    p = projects[0]
    assert p["title"] == "ParkEase"
    assert [x["text"] for x in p["bullets"]] == ["Built a Flask booking API with SQLite storage."]
    assert p["tech_stack"][0] == "Flask"

    db = PortfolioDB(db_path)
    db.set_curation("parking", include=0)
    db.close()
    assert rb.github_projects(db_path) == []


def test_hand_written_project_wins_over_github_version(repo, tmp_path):
    db_path = tmp_path / "p.db"
    db = PortfolioDB(db_path)
    s = scan_repo(repo)
    db.upsert_repo({**META, "stargazers_count": 0}, s, "sha1", 1.0, 1)
    a, b = an.analyze(FakeLLM(), META, s, 1.0, 1)
    db.save_analysis("parking", "sha1", "fake:m1", an.PROMPT_VERSION, a, b)
    db.close()
    ev = rb.load_evidence(FIXTURE, portfolio_db=db_path)   # fixture already has .../parking
    assert [p["title"] for p in ev["projects"]].count("Parking Manager") == 1
    assert "Parking App" not in [p["title"] for p in ev["projects"]]
    # the fixture's .../sentiment link names no analyzed repo: flagged, .../parking is not
    assert len(ev["link_warnings"]) == 1 and "alex-example/sentiment" in ev["link_warnings"][0]


def test_helpers():
    assert username_from("https://github.com/Alex-Example/") == "Alex-Example"
    assert username_from("@alex") == "alex"
    assert parse_json('Sure!\n```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('noise {"b": [1]} trailing') == {"b": [1]}


# ---- Gemini pacing, .env, skills tree -------------------------------------

from src.portfolio import llm as llm_mod
from src.portfolio.skills import build_skills


def _gemini(monkeypatch, responses):
    sleeps = []
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: sleeps.append(s))
    calls = iter(responses)

    def fake_post(url, body, headers, timeout):
        r = next(calls)
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(llm_mod, "_post", fake_post)
    return llm_mod.GeminiLLM(api_key="test", min_interval=0), sleeps


OK = {"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]}


def test_gemini_retries_after_rate_limit_using_googles_delay(monkeypatch):
    g, sleeps = _gemini(monkeypatch, [
        llm_mod.HTTPStatusError(429, '{"error": {"details": [{"retryDelay": "37s"}]}}'), OK])
    assert g.json("hi") == {"ok": True}
    assert 37 in sleeps


def test_gemini_stops_on_daily_quota(monkeypatch):
    g, _ = _gemini(monkeypatch, [llm_mod.HTTPStatusError(429, "GenerateRequestsPerDayPerProjectPerModel")])
    with pytest.raises(llm_mod.QuotaExhausted):
        g.json("hi")


def test_gemini_bad_key_is_not_retried(monkeypatch):
    g, sleeps = _gemini(monkeypatch, [llm_mod.HTTPStatusError(400, "API key not valid")])
    with pytest.raises(llm_mod.LLMError, match="API key"):
        g.json("hi")
    assert sleeps == []


def test_load_env_does_not_override_existing(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comment\nFOO_TEST_KEY="abc"\nBAR_TEST_KEY=new\n', encoding="utf-8")
    monkeypatch.delenv("FOO_TEST_KEY", raising=False)
    monkeypatch.setenv("BAR_TEST_KEY", "old")
    llm_mod.load_env(env)
    assert llm_mod.os.environ["FOO_TEST_KEY"] == "abc"
    assert llm_mod.os.environ["BAR_TEST_KEY"] == "old"


def test_skills_tree_groups_and_ignores_forks():
    projects = [
        {"name": "a", "is_fork": 0, "include": True, "pushed_at": "2026-05-01", "techniques": ["JWT authentication"],
         "tech": {"Flask": {"status": "confirmed"}, "Redis": {"status": "declared"}, "Python": {"status": "confirmed"}}},
        {"name": "b", "is_fork": 0, "include": False, "pushed_at": "2026-08-01", "techniques": [],
         "tech": {"Flask": {"status": "confirmed"}}},
        {"name": "forked", "is_fork": 1, "include": False, "pushed_at": "2026-09-01", "techniques": [],
         "tech": {"Kubernetes": {"status": "confirmed"}}},
    ]
    t = build_skills(projects)["skills"]
    assert t["Backend & APIs"]["Flask"]["confirmed_in"] == ["a", "b"]
    assert t["Backend & APIs"]["Flask"]["last_used"] == "2026-08"
    assert t["Databases"]["Redis"]["status"] == "declared"
    assert t["Languages"]["Python"]["status"] == "confirmed"
    assert not any("Kubernetes" in cat for cat in t.values())


def test_python_bullet_is_not_rejected_in_notebook_repo(tmp_path):
    r = tmp_path / "nb"
    r.mkdir()
    nb = {"cells": [{"cell_type": "code", "source": ["import pandas as pd\n"] + ["x = 1\n"] * 20}]}
    (r / "analysis.ipynb").write_text(json.dumps(nb), encoding="utf-8")
    s = scan_repo(r)
    _, bullets = an.check({"resume_bullets": ["Analysed sales data in Python with Pandas."]},
                          {"name": "nb", "fork": False}, s)
    assert bullets[0]["verified"], bullets[0]["issues"]
