"""Tests for the Page 2 RAG assistant (dataset only, local LLM, verified answers).

The LLM is never required: generation is monkeypatched or made unreachable.
Run from the project root:  python -m pytest -q -p no:cacheprovider backend/tests
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from backend import dataset_chat as dc  # noqa: E402
from backend.main import app  # noqa: E402

DF = pd.read_csv(ROOT / "metadata.csv")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _doc(doc_id):
    return next(d for d in dc.corpus() if d["id"] == doc_id)


# ------------------------------------------------------------------------------ knowledge base
def test_corpus_is_dataset_only():
    text = json.dumps(dc.corpus(), ensure_ascii=False).lower()
    for word in ("macro", "f1", "accuracy", "exactitude", "checkpoint", ".pt", "fusion", "optimi", "epoch", "modèle", "mobilenet"):
        assert word not in text, word


def test_corpus_facts_match_metadata():
    for code, n in DF["diagnostic"].value_counts().items():
        assert f"{code} (" in _doc("classes")["text"] and f": {n} enregistrements" in _doc("classes")["text"]
    mel = DF[DF["diagnostic"] == "MEL"]
    bleed_yes = int((mel["bleed"].astype(str) == "True").sum())
    known = int(mel["bleed"].astype(str).isin(["True", "False"]).sum())
    assert f"MEL {bleed_yes}/{known}" in _doc("bin_bleed")["text"]
    assert f"{int((DF['smoke'] == True).sum())} oui" in _doc("bin_smoke")["text"]  # noqa: E712
    assert f"Le plus jeune patient a {DF['age'].min()} ans" in _doc("age")["text"]
    top_region = DF["region"].value_counts()
    assert f"({int(top_region.iloc[0])} enregistrements)" in _doc("regions")["text"]
    scc = DF[DF["diagnostic"] == "SCC"]["gender"].value_counts()
    assert f"SCC : {scc['FEMALE']} femmes, {scc['MALE']} hommes" in _doc("sexe")["text"]


@pytest.mark.parametrize("question, expected", [
    ("Combien de mélanomes y a-t-il ?", "classe_MEL"), ("Combien de patients fument ?", "bin_smoke"),
    ("Quelle région est la plus fréquente ?", "regions"), ("Combien de valeurs manquantes ?", "manquants"),
    ("Comment le jeu de données est-il découpé ?", "decoupage"), ("Combien de femmes ont un SCC ?", "sexe"),
    ("Quel est le phototype le plus fréquent ?", "phototype"), ("Les lésions du visage sont de quel type ?", "region_Visage"),
])
def test_retrieval_finds_the_right_fact_sheet(question, expected):
    assert expected in [d["id"] for d in dc.retrieve(question)]


# ------------------------------------------------------------------------------ verification
@pytest.mark.parametrize("question, text, ok", [
    ("Combien de patients fument ?", "Il y a 1292 patients qui fument.", False),          # 1292 = "non"
    ("Combien de patients fument ?", "202 enregistrements correspondent à des fumeurs [2].", True),
    ("Combien de femmes ont un SCC ?", "Il y a 90 femmes qui ont un SCC.", True),
    ("Combien de femmes ont un SCC ?", "Il y a 102 femmes qui ont un SCC.", False),       # 102 = hommes
    ("Combien de femmes ont un SCC ?", "Il y a 153 femmes qui ont un SCC.", False),       # 153 = femmes ACK
    ("Les lésions du visage sont de quel type ?", "Surtout des BCC (Bacille de Koch).", False),
    ("Les lésions du visage sont de quel type ?", "Surtout des BCC (Carcinome basocellulaire).", True),
    ("Combien de valeurs manquantes ?", "Il y a 1 044 valeurs manquantes.", False),
    ("Quel est le phototype le plus fréquent ?", "Le type I, avec 153 enregistrements (25 %).", False),
    ("Combien de patients ont plusieurs images ?", "Il n'y a pas de patients qui ont plusieurs images.", False),
    ("Combien de mélanomes saignent ?", "Il y a 0 mélanomes qui saignent.", True),        # MEL bleed 0/52
    ("Combien de mélanomes y a-t-il ?", "Il y a 52 mélanomes. Un traitement est conseillé.", False),
])
def test_check_answer(question, text, ok):
    v = dc.check_answer(text, dc.retrieve(question), question)
    assert v["passed"] is ok, v


@pytest.mark.parametrize("question, kind", [
    ("Quel est le macro-F1 du modèle ?", dc.OFF_TOPIC_MODEL), ("Quelle est la performance de l'IA ?", dc.OFF_TOPIC_MODEL),
    ("Quel traitement pour un BCC ?", dc.OFF_TOPIC_MEDICAL), ("Que dois-je faire pour mon patient ?", dc.OFF_TOPIC_MEDICAL),
])
def test_out_of_scope_questions_never_reach_the_llm(monkeypatch, question, kind):
    monkeypatch.setattr(dc, "_ask", lambda *a, **k: pytest.fail("LLM called"))
    r = dc.answer(question)
    assert r["source"] == "hors_sujet" and r["answer"] == kind


def test_unreachable_llm_returns_the_extracts(monkeypatch):
    from backend import similar_cases as sc
    monkeypatch.setattr(sc, "OLLAMA_URL", "http://127.0.0.1:9/api/chat")
    r = dc.answer("Combien de mélanomes y a-t-il ?")
    assert r["source"] == "extraits" and r["sources"] and "indisponible" in r["reason"]


def test_verified_answer_is_returned_and_unverified_is_replaced(monkeypatch):
    monkeypatch.setattr(dc, "_ask", lambda messages, seed: "Il y a 52 enregistrements de mélanomes [1].")
    r = dc.answer("Combien de mélanomes y a-t-il ?")
    assert r["source"] == "llm" and r["answer"].startswith("Il y a 52")
    monkeypatch.setattr(dc, "_ask", lambda messages, seed: "Il y a 75 mélanomes.")
    r = dc.answer("Combien de mélanomes y a-t-il ?")
    assert r["source"] == "extraits" and len(r["rejected"]) == 2


def test_not_found_answer_is_accepted(monkeypatch):
    monkeypatch.setattr(dc, "_ask", lambda messages, seed: dc.NOT_FOUND)
    r = dc.answer("Quelle est la couleur des yeux des patients ?")
    assert r["source"] == "llm" and r["answer"] == dc.NOT_FOUND


def test_prompt_contains_only_retrieved_extracts(monkeypatch):
    seen = {}

    def fake(messages, seed):
        seen["m"] = messages
        return dc.NOT_FOUND
    monkeypatch.setattr(dc, "_ask", fake)
    dc.answer("Combien de patients fument ?")
    user = seen["m"][-1]["content"]
    assert user.count("\n[") + user.startswith("[") <= dc.TOP_K and "Question : Combien de patients fument ?" in user
    assert re.search(r"\[\d\] Tabagisme", user)


# ------------------------------------------------------------------------------ API
def test_chat_endpoint(client, monkeypatch):
    monkeypatch.setattr(dc, "_ask", lambda messages, seed: "Il y a 52 enregistrements de mélanomes [1].")
    r = client.post("/api/dataset/chat", json={"question": "Combien de mélanomes ?", "history": []})
    assert r.status_code == 200 and r.json()["source"] == "llm" and r.json()["sources"]
    assert client.post("/api/dataset/chat", json={"question": "   "}).status_code == 422
    assert client.post("/api/dataset/chat", json={"question": "x" * 501}).status_code == 422
    st = client.get("/api/dataset/chat/status").json()
    assert st["documents"] == len(dc.corpus()) and "llm" in st
