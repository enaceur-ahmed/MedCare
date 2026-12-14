"""Tests for case-based retrieval (cas similaires) and the verified local-LLM narration.

The index holds TRAIN images only; validation images are used as queries; test images are never loaded.
The LLM is never required: narration is tested with Ollama made unreachable and with hand-written texts.
Run from the project root:  python -m pytest -q -p no:cacheprovider backend/tests
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from backend import similar_cases as sc  # noqa: E402
from backend.main import app  # noqa: E402

SPLIT = json.loads((ROOT / "experiments/architecture_a/manifests/split_manifest.json").read_text(encoding="utf-8"))
TRAIN, VAL, TEST = (set(SPLIT["img_ids"][k]) for k in ("train", "validation", "test"))


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def idx():
    return sc.get_index()


def _img(img_id):
    from src import data as d
    return d.resolve_image_path(img_id).read_bytes()


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------ index integrity
def test_index_contains_train_images_only(idx):
    assert set(idx.img_ids) == TRAIN and len(idx.img_ids) == len(TRAIN) == idx.meta["n"]
    assert not set(idx.img_ids) & (VAL | TEST)
    assert idx.meta["test_split_loaded"] is False and idx.meta["split"] == "train"
    assert idx.meta["class_counts"] == SPLIT["class_counts"]["train"]
    assert idx.features.shape == (len(TRAIN), 576)
    assert np.allclose(np.linalg.norm(idx.features, axis=1), 1.0, atol=1e-5)


def test_index_is_bound_to_the_unchanged_image_checkpoint(idx):
    assert idx.meta["image_checkpoint_sha256"] == _sha(ROOT / "models/image_branch.pt")
    assert idx.meta["npz_sha256"] == _sha(sc.INDEX_NPZ)
    assert idx.meta["split_manifest_sha256"] == _sha(ROOT / "experiments/architecture_a/manifests/split_manifest.json")


def test_validation_evaluation_is_consistent(idx):
    v = idx.validation
    assert v["evaluated_on"] == "validation" and v["n"] == len(VAL) and v["k"] == sc.K == 10
    knn = v["knn_majority_vote"]
    assert {c: m["support"] for c, m in knn["per_class"].items()} == SPLIT["class_counts"]["validation"]
    assert np.isclose(knn["macro_f1"], np.mean([m["f1"] for m in knn["per_class"].values()]), atol=1e-9)
    assert np.isclose(knn["balanced_accuracy"], np.mean([m["recall"] for m in knn["per_class"].values()]), atol=1e-9)
    assert "Aucune donnée de test" in v["note"]


def test_backend_never_reads_test_images():
    src = inspect.getsource(sc)
    assert "predictions_test" not in src and "cache/test" not in src
    # the only use of the test ids is the overlap assertion in build(); _embed_ids is never called on them
    assert src.count('["test"]') == 1


# ------------------------------------------------------------------------------ search / API
def test_search_returns_k_sorted_train_neighbours(client):
    q = sorted(VAL)[3]
    r = client.post("/api/similar-cases", files={"image": ("q.png", _img(q), "image/png")}, data={"predicted_code": "BCC"})
    assert r.status_code == 200, r.text
    b = r.json()
    sims = [n["similarity"] for n in b["neighbours"]]
    assert len(b["neighbours"]) == 10 and sims == sorted(sims, reverse=True)
    assert all(n["img_id"] in TRAIN for n in b["neighbours"])
    assert sum(b["facts"]["counts"].values()) == 10
    assert b["facts"]["predicted_count"] == b["facts"]["counts"]["BCC"]
    assert b["facts"]["nearest_code"] == b["neighbours"][0]["code"]
    assert sc.check_text(b["template_text"], b["facts"])["passed"]


def test_search_matches_a_direct_computation(idx):
    import torch
    from backend import inference

    q = sorted(VAL)[11]
    pred = inference.get_predictor()
    with torch.no_grad():
        e = pred.bundle["image"].forward_features(pred.image_tensor(_img(q)).unsqueeze(0))[0].numpy()
    e = e / np.linalg.norm(e)
    expected = [idx.img_ids[j] for j in np.argsort(-(idx.features @ e))[:10]]
    assert [n["img_id"] for n in idx.search(_img(q), None)["neighbours"]] == expected


def test_invalid_inputs(client):
    q = _img(sorted(VAL)[0])
    assert client.post("/api/similar-cases", files={"image": ("q.png", q, "image/png")}, data={"predicted_code": "XYZ"}).status_code == 422
    assert client.post("/api/similar-cases", files={"image": ("q.png", b"", "image/png")}).status_code == 422


def test_image_endpoint_serves_index_images_only(client):
    assert client.get(f"/api/similar-cases/image/{sorted(TRAIN)[0]}").status_code == 200
    assert client.get(f"/api/similar-cases/image/{sorted(VAL)[0]}").status_code == 404
    assert client.get(f"/api/similar-cases/image/{sorted(TEST)[0]}").status_code == 404
    assert client.get("/api/similar-cases/image/metadata.csv").status_code == 404
    r = client.get("/api/similar-cases/image/..%2Fmetadata.csv")  # not routed to the image endpoint at all
    assert "patient_id" not in r.text and "text/csv" not in r.headers.get("content-type", "")


# ------------------------------------------------------------------------------ LLM verification
FACTS = {"k": 10, "counts": {"ACK": 7, "BCC": 0, "MEL": 0, "NEV": 0, "SEK": 3, "SCC": 0}, "majority": "ACK",
         "predicted_code": "BCC", "predicted_count": 0, "best_similarity": 0.86, "mean_similarity": 0.83,
         "distinct_patients": 9, "nearest_code": "ACK"}


def test_template_passes_its_own_checks():
    assert sc.check_text(sc.template_text(FACTS), FACTS)["passed"]


@pytest.mark.parametrize("text", [
    "Parmi les 10 cas, 7 ACK et 3 SEK. La classe la plus représentée est ACK. Le modèle a proposé BCC, aucun cas. "
    "Similarité 0,86 pour le cas le plus proche, 0,83 en moyenne.",
])
def test_correct_rephrasing_is_accepted(text):
    v = sc.check_text(text, FACTS)
    assert v["passed"], v


@pytest.mark.parametrize("text, check", [
    ("Parmi les 10 cas, 8 ACK. La classe la plus représentée est ACK. Le modèle a proposé BCC, aucun cas.", "numbers_from_facts_only"),
    ("La classe la plus représentée est ACK, avec 3 cas. Le modèle a proposé BCC, aucun cas.", "numbers_attached_to_the_right_fact"),
    ("La classe la plus représentée est ACK (Acné). Le modèle a proposé BCC, aucun cas.", "class_codes_from_facts_only"),
    ("La classe la plus représentée est ACK. On trouve aussi MEL. Le modèle a proposé BCC, aucun cas.", "class_codes_from_facts_only"),
    ("La classe la plus représentée est ACK. Le modèle a proposé BCC, aucun cas. La similarité moyenne est 0,86.", "numbers_attached_to_the_right_fact"),
    ("La classe la plus représentée est ACK. Le modèle a proposé BCC, aucun cas. Similarité entre les cas : 0,86.", "numbers_attached_to_the_right_fact"),
    ("La classe la plus représentée est ACK. Le cas le plus proche est un SEK. Le modèle a proposé BCC, aucun cas.", "numbers_attached_to_the_right_fact"),
    ("La classe la plus représentée est SEK. Le modèle a proposé BCC, aucun cas.", "key_facts_present"),
    ("La classe la plus représentée est ACK. Le modèle a proposé BCC, aucun cas. Un traitement est conseillé.", "no_forbidden_claims"),
    ("The most represented class is ACK and the model proposed BCC, with none of the cases.", "french"),
])
def test_wrong_texts_are_rejected(text, check):
    v = sc.check_text(text, FACTS)
    assert not v["passed"] and not v["checks"][check], v


def test_clean_llm_text_strips_preamble_and_adds_caveat():
    out = sc.clean_llm_text("Voici la reformulation du texte en français :\n**7 ACK** parmi 10 cas.")
    assert out.startswith("7 ACK") and out.endswith(sc.NOT_A_DIAGNOSIS)


def test_narration_falls_back_to_template_when_ollama_is_unreachable(monkeypatch):
    monkeypatch.setattr(sc, "OLLAMA_URL", "http://127.0.0.1:9/api/chat")
    out = sc.narrate(FACTS)
    assert out["source"] == "template" and out["text"] == sc.template_text(FACTS) and "indisponible" in out["reason"]


def test_narration_rejects_an_unverified_llm_text(monkeypatch):
    monkeypatch.setattr(sc, "_ask_llm", lambda facts, seed: "La classe la plus représentée est ACK, avec 3 cas. Le modèle a proposé BCC, aucun.")
    out = sc.narrate(FACTS)
    assert out["source"] == "template" and out["attempts"] == 2 and len(out["rejected"]) == 2


def test_narration_accepts_a_verified_llm_text(monkeypatch):
    good = "Parmi les 10 cas, 7 ACK et 3 SEK. La classe la plus représentée est ACK. Le modèle a proposé BCC, aucun cas."
    monkeypatch.setattr(sc, "_ask_llm", lambda facts, seed: good)
    out = sc.narrate(FACTS)
    assert out["source"] == "llm" and out["text"].startswith(good) and out["verification"]["passed"]
