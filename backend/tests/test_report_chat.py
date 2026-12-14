"""Tests for the Page 3 RAG assistant (article <-> project results).

No real article is needed: PDF parsing is replaced by synthetic pages that are clearly fake (FAKE values),
and the LLM is monkeypatched. Run from the project root:  python -m pytest -q -p no:cacheprovider backend/tests
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from backend import report_chat as rc  # noqa: E402
from backend import technical_report as tr  # noqa: E402
from backend.main import app  # noqa: E402

FAKE_PAGES = [
    (1, "FAKE TEST PAPER. Abstract. We study skin lesion classification with images and clinical metadata."),
    (2, "Results. The image only network reached a balanced accuracy of 0.111 while the fusion with metadata reached "
        "a balanced accuracy of 0.222. For melanoma the recall was 0.333."),
    (3, "Conclusion. Clinical metadata helps the image network on this fake dataset.\nReferences\n[1] Someone. A paper with 0.999 in it."),
]


@pytest.fixture()
def fake_article(monkeypatch):
    passages = rc.chunk_pages(FAKE_PAGES)
    monkeypatch.setattr(rc, "article", lambda: {"available": True, "file": "fake.pdf", "pages": 3, "passages": passages,
                                                "index": rc._build_index(passages, english=True)})
    return passages


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_chunking_keeps_pages_and_drops_references():
    ps = rc.chunk_pages(FAKE_PAGES)
    assert {p["page"] for p in ps} == {1, 2, 3}
    assert all("0.999" not in p["text"] for p in ps) and all(p["origin"] == "article" for p in ps)
    long = rc.chunk_pages([(5, "Sentence number one is here. " * 120)])
    assert len(long) > 1 and all(len(p["text"]) <= rc.CHUNK_CHARS + 5 for p in long)


def test_report_documents_match_saved_results():
    docs = {d["id"]: d["text"] for d in rc.report_docs()}
    e = next(x for x in tr.report()["inventory"] if x["id"] == "F-IMGTAB-NEWHEAD")
    mf = f"{e['metrics']['macro_f1']['mean']:.3f}".replace(".", ",")
    assert f"macro-F1 {mf}" in docs["R-F-IMGTAB-NEWHEAD"]
    mel = next(p for p in e["metrics"]["per_class"] if p["code"] == "MEL")
    assert f"MEL : précision {mel['precision']:.3f}".replace(".", ",", 1) in docs["R-F-IMGTAB-NEWHEAD"].replace("0.", "0,")
    assert "R-comparabilite" in docs and "VALIDATION" in docs["R-protocole"]


def test_retrieval_returns_both_sources(fake_article):
    f = rc.retrieve("Compare la balanced accuracy de l'article avec notre modèle final")
    assert f["article"] and f["rapport"]
    assert any("0.222" in a["text"] for a in f["article"])
    assert "R-F-IMGTAB-NEWHEAD" in [r["id"] for r in f["rapport"]]


@pytest.mark.parametrize("text, ok", [
    ("Dans l'article, l'exactitude équilibrée de la fusion est de 0,222 [A1]. Dans notre projet, le macro-F1 est de 0,604 [R1].", True),
    ("Dans l'article, l'exactitude équilibrée est de 22,2 % [A1].", True),                    # 0.222 -> 22,2 %
    ("Dans l'article, l'exactitude équilibrée est de 0,604 [A1].", False),                    # project number given to the article
    ("Dans notre projet, l'exactitude équilibrée est de 0,222 [R1].", False),                 # article number given to the project
    ("Dans notre projet, le macro-F1 est de 0,718 [R1].", False),                             # 0,718 is the accuracy
    ("Dans l'article, le rappel du mélanome est de 0,444 [A1].", False),                      # invented
])
def test_check_answer(fake_article, text, ok):
    f = rc.retrieve("Compare la balanced accuracy de l'article avec notre modèle final, et le rappel du mélanome")
    v = rc.check_answer(text, f["article"], f["rapport"], "q")
    assert v["passed"] is ok, v


def test_no_article_and_comparison_question_needs_no_llm(monkeypatch):
    monkeypatch.setattr(rc, "article", lambda: {"available": False, "file": None, "pages": 0, "passages": []})
    monkeypatch.setattr(rc, "_ask", lambda *a, **k: pytest.fail("LLM called"))
    r = rc.answer("Compare nos résultats avec l'article")
    assert r["source"] == "extraits" and "docs/article/" in r["answer"] and r["sources"]


def test_verified_comparison_gets_the_comparability_note(fake_article, monkeypatch):
    monkeypatch.setattr(rc, "_ask", lambda m, seed: "Dans l'article, l'exactitude équilibrée de la fusion est de 0,222 [A1]. "
                                                    "Dans notre projet, le macro-F1 est de 0,604 [R1].")
    r = rc.answer("Compare la balanced accuracy de l'article avec notre modèle final")
    assert r["source"] == "llm" and r["answer"].endswith(rc.COMPARABILITY)
    assert {s["origin"] for s in r["sources"]} == {"article", "rapport"}


def test_unverified_answer_is_replaced_by_extracts(fake_article, monkeypatch):
    monkeypatch.setattr(rc, "_ask", lambda m, seed: "Dans l'article, l'exactitude équilibrée est de 0,95.")
    r = rc.answer("Compare la balanced accuracy de l'article avec notre modèle final")
    assert r["source"] == "extraits" and len(r["rejected"]) == 2


def test_medical_question_is_refused(monkeypatch):
    monkeypatch.setattr(rc, "_ask", lambda *a, **k: pytest.fail("LLM called"))
    assert rc.answer("Quel traitement pour un mélanome ?")["source"] == "hors_sujet"


def test_api(client, monkeypatch):
    monkeypatch.setattr(rc, "_ask", lambda m, seed: rc.NOT_FOUND)
    r = client.post("/api/report/chat", json={"question": "Quelle est la couleur du ciel ?"})
    assert r.status_code == 200 and r.json()["answer"] == rc.NOT_FOUND
    assert client.post("/api/report/chat", json={"question": ""}).status_code == 422
    st = client.get("/api/report/chat/status").json()
    assert st["article_folder"] == "docs/article/" and st["report_documents"] > 50


@pytest.mark.parametrize("question, model_id, needle", [
    ("Quel est le macro-F1 de notre modèle final ?", "F-IMGTAB-NEWHEAD", "macro_f1"),
    ("Quelle est l'exactitude équilibrée de D0-REPRO ?", "D0-REPRO", "balanced_accuracy"),
])
def test_direct_metric_answers_match_saved_results(monkeypatch, question, model_id, needle):
    monkeypatch.setattr(rc, "_ask", lambda *a, **k: pytest.fail("LLM called"))
    r = rc.answer(question)
    e = next(x for x in tr.report()["inventory"] if x["id"] == model_id)
    assert r["source"] == "rapport_direct"
    assert f"{e['metrics'][needle]['mean']:.3f}".replace(".", ",") in r["answer"]


def test_direct_answer_for_designed_only_experiment(monkeypatch):
    monkeypatch.setattr(rc, "_ask", lambda *a, **k: pytest.fail("LLM called"))
    r = rc.answer("Quel est le macro-F1 de D-FT-PARTIAL ?")
    assert r["source"] == "rapport_direct" and "aucune métrique" in r["answer"]
