"""Backend tests: startup, hash verification, validation, predictions, parity, analytics.

Only TRAIN/VALIDATION records are used (validation images for the parity checks); the guard from
phase4_common rejects any test index. No model is trained.
Run from the project root:  python -m pytest -q -p no:cacheprovider backend/tests
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "architecture_a" / "improvement_study"))
sys.path.insert(0, str(ROOT / "experiments" / "architecture_a" / "improvement_study" / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from backend import dataset_analytics as da  # noqa: E402
from backend import inference  # noqa: E402
from backend import technical_report as tr  # noqa: E402
from backend.main import app  # noqa: E402

TOL = 1e-6
BIN = [k for k, _ in inference.BINARY_FIELDS]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def val_records():
    import phase3_preprocessing as pp
    import phase4_common as pc

    _, val, guard = pc.load_frozen_split()
    records, _, _ = pp.load_project_inputs(pc.SPLIT_MANIFEST)
    return records, guard.check(val, "api parity"), guard


def to_meta(r):
    def yn(v):
        return "unknown" if v is None else ("yes" if v == 1.0 else "no")

    meta = {"age": r["age"], "fitz_pickerick": r["fitz_pickerick"], "diameter_1": r["diameter_1"],
            "diameter_2": r["diameter_2"], "gender": r["gender"] or "unknown", "region": r["region"]}
    meta.update({k: yn(r[k]) for k in BIN})
    return {k: ("unknown" if v is None else v) for k, v in meta.items()}


def image_bytes(img_id):
    from src import data as d

    return d.resolve_image_path(img_id).read_bytes()


def png_bytes(size=(64, 48), fmt="PNG"):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, (180, 120, 100)).save(buf, format=fmt)
    return buf.getvalue()


# --------------------------------------------------------------------- startup / hashes
def test_health_and_hash_verification(client):
    r = client.get("/api/health").json()
    assert r["status"] == "ok" and r["model_loaded"] and r["fusion_head_seed"] == 42
    assert r["checkpoints"]["models/image_branch.pt"]["sha256"].startswith("28bac8da")
    assert all(v["verified"] for v in r["checkpoints"].values()) and len(r["checkpoints"]) == 4


def test_tampered_hash_is_refused(monkeypatch):
    real = inference._sha256
    monkeypatch.setattr(inference, "_sha256", lambda p: "0" * 64 if p.name == "image_branch.pt" else real(p))
    with pytest.raises(RuntimeError, match="hash verification failed"):
        inference.FusionPredictor._verify_hashes()


def test_schema_lists_exactly_the_19_model_inputs(client):
    s = client.get("/api/schema").json()
    f = s["fields"]
    keys = [x["key"] for x in f["numeric"] + f["categorical"] + f["binary"]]
    assert len(keys) == 19 and "biopsed" not in keys
    import pickle

    with open(ROOT / "experiments/architecture_a/artifacts/preprocessor.pkl", "rb") as h:
        prep = pickle.load(h)
    assert set(prep.transformers_[0][2]) | set(prep.transformers_[1][2]) == set(keys)
    cats = prep.named_transformers_["cat"][-1].categories_
    assert [list(c) for c in cats] == [f["categorical"][0]["options"], f["categorical"][1]["options"]]
    assert [c["code"] for c in s["classes"]] == ["ACK", "BCC", "MEL", "NEV", "SEK", "SCC"]


# --------------------------------------------------------------------- parity
def test_prediction_parity_with_streamlit_pipeline_and_saved_validation(client, val_records):
    """Same validation example through (a) the API, (b) app_phase4_fusion's pipeline, (c) the runner's saved CSV."""
    import app_phase4_fusion as stapp
    from src import data as d

    records, val, _ = val_records
    saved = {int(r["record_index"]): r for r in csv.DictReader(open(stapp.RUN_DIR / "predictions_val.csv", encoding="utf-8"))}
    stapp.install()
    bundle = stapp.art.load_primary_bundle(include_text=False)
    checked = with_missing = 0
    for i in val[:12] + [j for j in val if records[j]["gender"] is None][:4]:
        rec = records[i]
        resp = client.post("/api/predict", files={"image": (rec["img_id"], image_bytes(rec["img_id"]), "image/png")},
                           data={"metadata": json.dumps(to_meta(rec))})
        assert resp.status_code == 200, resp.text
        api = np.array([p["probability"] for p in resp.json()["probabilities"]])
        ref = np.asarray(stapp.base.predict_bundle(bundle, rec, image_tensor=d.load_image_tensor(rec["img_id"]))["fusion"], dtype=float)
        assert np.max(np.abs(api - ref)) <= TOL
        assert int(np.argmax(api)) == int(np.argmax(ref))
        row = saved[i]
        assert resp.json()["prediction"]["code"] == row["pred_label"]
        assert abs(api.max() - float(row["confidence"])) <= 1e-5  # runner probs: float64 softmax of float32 logits
        assert abs(api[inference.CLASS_CODES.index(row["true_label"])] - float(row["prob_true"])) <= 1e-5
        checked += 1
        with_missing += rec["gender"] is None
    assert checked == 16 and with_missing >= 4  # records with imputed (missing) fields are covered


def test_modality_decomposition_is_exact(client, val_records):
    records, val, _ = val_records
    rec = records[val[0]]
    r = client.post("/api/predict", files={"image": ("x.png", image_bytes(rec["img_id"]), "image/png")},
                    data={"metadata": json.dumps(to_meta(rec))}).json()
    m = r["modality_analysis"]
    assert m["available"] and m["decomposition_max_abs_error"] < 1e-5
    logits = np.array([c["image_logit"] + c["tabular_logit"] + c["bias_logit"] for c in m["per_class"]])
    p = np.exp(logits - logits.max())
    p /= p.sum()
    assert np.allclose(p, [x["probability"] for x in r["probabilities"]], atol=1e-5)
    assert abs(sum(x["probability"] for x in r["probabilities"]) - 1) < 1e-6


# --------------------------------------------------------------------- validation / errors
@pytest.mark.parametrize("meta,msg", [
    ({"region": "FACE"}, "« Âge » est obligatoire"),
    ({"age": 50}, "« Région anatomique » est obligatoire"),
    ({"age": 150, "region": "FACE"}, "doit être compris entre 0 et 120"),
    ({"age": 50, "region": "MOON"}, "Valeur non valide pour le champ « Région anatomique »"),
    ({"age": 50, "region": "FACE", "fitz_pickerick": 2.5}, "nombre entier"),
    ({"age": 50, "region": "FACE", "smoke": "maybe"}, "yes, no ou unknown"),
    ({"age": 50, "region": "FACE", "biopsed": "yes"}, "Champs non reconnus"),
    ({"age": "abc", "region": "FACE"}, "doit être un nombre"),
])
def test_metadata_validation(client, meta, msg):
    r = client.post("/api/predict", files={"image": ("a.png", png_bytes(), "image/png")}, data={"metadata": json.dumps(meta)})
    assert r.status_code == 422 and msg in r.json()["detail"]


def test_image_validation(client):
    ok_meta = json.dumps({"age": 50, "region": "FACE"})
    for payload, msg in ((b"", "vide"), (b"not an image", "ne peut pas être lu"), (png_bytes(fmt="GIF"), "non pris en charge")):
        r = client.post("/api/predict", files={"image": ("a.bin", payload, "application/octet-stream")}, data={"metadata": ok_meta})
        assert r.status_code == 422 and msg in r.json()["detail"], r.text
    r = client.post("/api/predict", data={"metadata": ok_meta})
    assert r.status_code == 422  # image is required
    r = client.post("/api/predict", files={"image": ("a.png", png_bytes(), "image/png")}, data={"metadata": "[1]"})
    assert r.status_code == 422


def test_jpeg_upload_and_all_unknown_optional_fields(client):
    meta = {"age": 61, "region": "FACE", **{k: "unknown" for k in BIN}, "gender": "unknown",
            "fitz_pickerick": "unknown", "diameter_1": "", "diameter_2": None}
    r = client.post("/api/predict", files={"image": ("a.jpg", png_bytes(fmt="JPEG"), "image/jpeg")}, data={"metadata": json.dumps(meta)})
    assert r.status_code == 200
    body = r.json()
    assert set(body["imputed_fields"]) == set(BIN) | {"gender", "fitz_pickerick", "diameter_1", "diameter_2"}
    assert body["certainty"]["level"] in ("clear", "moderate", "uncertain") and "disclaimer" in body


# --------------------------------------------------------------------- analytics
def test_dataset_endpoints_match_sources(client):
    import pandas as pd

    df = pd.read_csv(ROOT / "metadata.csv")
    split = json.loads((ROOT / "experiments/architecture_a/manifests/split_manifest.json").read_text(encoding="utf-8"))
    o = client.get("/api/dataset/overview").json()
    k = o["kpis"]
    assert k["records"] == len(df) == 2298 and k["patients"] == df.patient_id.nunique() == 1373
    assert k["images_resolved_on_disk"] == 2298 and k["classes"] == 6 and k["clinical_columns"] == 19
    assert k["missing_cells"] == int(df.isna().sum().sum()) and k["total_cells"] == df.size
    parts = {p["name"]: p for p in o["split"]["parts"]}
    assert parts["Entraînement"]["records"] == 758 and parts["Validation"]["records"] == 787 and parts["Test (réservé)"]["records"] == 753
    assert o["split"]["patient_overlap"] == 0 and o["source"]["split_manifest_sha256"].startswith("e9023617")
    c = client.get("/api/dataset/class-distribution").json()
    vc = df.diagnostic.value_counts()
    assert {x["code"]: x["count"] for x in c["classes"]} == {cl: int(vc[cl]) for cl in vc.index}
    assert all(x["train"] == split["class_counts"]["train"][x["code"]] for x in c["classes"])
    m = client.get("/api/dataset/metadata-distribution").json()
    assert sum(b["count"] for b in m["age"]["histogram"]) == 2298
    assert sum(s["count"] for s in m["sex"]) == 2298 and sum(f["count"] for f in m["fitzpatrick"]) == 2298
    assert sum(r["count"] for r in m["region"]) == 2298
    assert all(x["Oui"] + x["Non"] + x["Inconnu"] == 2298 for x in m["clinical_yes_no"])
    assert sum(b["count"] for b in m["diameter_2"]["histogram"]) + m["diameter_2"]["missing"] == 2298
    q = client.get("/api/dataset/quality").json()
    assert {x["column"]: x["missing"] for x in q["missing_by_column"]} == df.isna().sum().to_dict()
    assert q["missing_block"]["rows"] == 804 and q["duplicates"]["byte_identical_image_groups"] == 15


def test_model_endpoints_match_saved_results(client):
    m = client.get("/api/model/metrics").json()
    assert m["split"] == "validation" and "PAS un résultat de test indépendant" in m["note"]
    by = {r["code"]: r for r in m["models"]}
    assert round(by["A-FUSION"]["accuracy"], 4) == 0.7154 and round(by["A-FUSION"]["macro_f1"], 4) == 0.6001
    assert round(by["A-IMG"]["macro_f1"], 4) == 0.5047 and round(by["A-TAB-NN"]["macro_f1"], 4) == 0.5907
    assert round(by["F-IMGTAB-NEWHEAD"]["macro_f1"], 4) == 0.6036 and by["F-IMGTAB-NEWHEAD"]["n_seeds"] == 5
    pc = client.get("/api/model/per-class-metrics").json()
    assert [r["code"] for r in pc["classes"]] == inference.CLASS_CODES and sum(r["support"] for r in pc["classes"]) == 787
    cm = client.get("/api/model/confusion-matrix").json()
    assert cm["matches_saved_metrics"] and cm["n"] == 787 and cm["split"] == "validation"
    assert round(cm["correct"] / cm["n"], 4) == round(by["F-IMGTAB-NEWHEAD seed 42"]["accuracy"], 4)


def test_test_split_never_used_by_backend_sources():
    import inspect

    for mod in (da, inference, tr):
        src = inspect.getsource(mod)
        assert "cache/test" not in src and "predictions_test" not in src and "test_metrics" not in src



# --------------------------------------------------------------------- page 2 = dataset only
def test_dataset_structure_and_no_model_content(client):
    import pandas as pd

    df = pd.read_csv(ROOT / "metadata.csv")
    st = client.get("/api/dataset/structure").json()
    assert [r["column"] for r in st["rows"]] == [c.strip() for c in df.columns] and st["n_rows"] == 2298
    assert all(r["description"] != "Non disponible" and r["type"] != "Non disponible" for r in st["rows"])
    for path in ("overview", "class-distribution", "metadata-distribution", "quality", "structure"):
        body = json.dumps(client.get(f"/api/dataset/{path}").json(), ensure_ascii=False).lower()
        for word in ("macro_f1", "accuracy", "checkpoint", ".pt", "fusion", "optimizer", "epoch"):
            assert word not in body, (path, word)


def test_french_schema_and_messages(client):
    s = client.get("/api/schema").json()
    labels = [f["label"] for f in s["fields"]["numeric"] + s["fields"]["categorical"] + s["fields"]["binary"]]
    assert "Âge" in labels and "Région anatomique" in labels and "Démangeaisons" in labels
    assert s["fields"]["categorical"][1]["option_labels"]["CHEST"] == "Thorax"
    assert s["disclaimer"].startswith("Cette application est un prototype de recherche")


# --------------------------------------------------------------------- page 3 = technical report
@pytest.fixture(scope="module")
def report(client):
    return client.get("/api/report/technical").json()


def _load(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


STUDY_REL = "experiments/architecture_a/improvement_study"


def test_designed_experiments_are_never_shown_as_trained(report):
    inv = {e["id"]: e for e in report["inventory"]}
    matrix = _load(f"{STUDY_REL}/results/phase4_design/experiment_matrix.json")
    for e in matrix["experiments"]:
        executed = (ROOT / STUDY_REL / "results/phase4" / e["workstream"] / e["id"]).exists()
        assert inv[e["id"]]["category"] == ("designed" if not executed else inv[e["id"]]["category"])
        if not executed:
            assert inv[e["id"]]["metrics"] is None and "NON EXÉCUTÉ" in inv[e["id"]]["training"]
    for i in ("D-FT-HEAD", "D-FT-PARTIAL", "D-AUG-GEOM", "D-IMB-WCE"):
        assert inv[i]["category"] == "designed" and inv[i]["checkpoint"] == "Aucun"
    assert all(e["metrics"] is None for e in report["inventory"] if e["category"] in ("designed", "reviewed", "invalidated"))
    for t in report["techniques"]:
        if t["status"] == "executed":
            assert any(inv[i]["category"] in ("existing", "new", "variant", "original_other") for i in t["used_by"])


def test_report_metrics_match_saved_results(report):
    inv = {e["id"]: e for e in report["inventory"]}
    fb = _load(f"{STUDY_REL}/results/phase4/F_fusion/F-IMGTAB-NEWHEAD/batch_summary.json")
    for k in ("accuracy", "macro_f1", "balanced_accuracy"):
        assert abs(inv["F-IMGTAB-NEWHEAD"]["metrics"][k]["mean"] - fb["aggregate"][k]["mean"]) < 1e-12
    refs = fb["references_same_validation_features"]
    for code, key in (("A-IMG", "image_branch head only"), ("A-TAB-NN", "tabular_encoder head only"),
                      ("A-FUSION", "existing_fusion_head (models/fusion_image_tabular.pt)")):
        for k in ("accuracy", "macro_f1", "balanced_accuracy"):
            assert abs(inv[code]["metrics"][k]["mean"] - refs[key][k]) < 1e-9, (code, k)
    tb = _load(f"{STUDY_REL}/results/phase4/tabular_primary/batch_summary.json")["aggregates"]
    for eid, agg in tb.items():
        for k in ("accuracy", "macro_f1", "balanced_accuracy"):
            assert abs(inv[eid]["metrics"][k]["mean"] - agg[k]["mean"]) < 1e-12
            # the summary file stores the population SD; the report uses the sample SD (n-1) of the saved per-seed values
            assert abs(inv[eid]["metrics"][k]["sd"] - float(np.std(agg[k]["values"], ddof=1))) < 1e-12
    an = _load(f"{STUDY_REL}/results/phase3_primary_corrected/analysis_summary.json")
    for key, v in an.items():
        if "__" not in key:
            continue
        cell, model = key.split("__")
        assert abs(inv[f"{cell}__{model}"]["metrics"]["macro_f1"]["mean"] - v["agg"]["macro_f1"][0]) < 1e-12
    with open(ROOT / "results/comparison.csv", encoding="utf-8") as f:
        comp = {r["experiment"]: r for r in csv.DictReader(f)}
    for mid, key in (("TXT-LR", "text"), ("FUS-IMG-TXT", "image+text"), ("FUS-TAB-TXT", "tabular+text"),
                     ("FUS-IMG-TAB-TXT", "image+tabular+text")):
        m = inv[mid]["metrics"]
        assert round(m["accuracy"]["mean"], 4) == float(comp[key]["accuracy"])
        assert round(m["macro_f1"]["mean"], 4) == float(comp[key]["macro_f1"])
        assert round(m["balanced_accuracy"]["mean"], 4) == float(comp[key]["recall_macro"])


def test_d0_is_not_mixed_with_existing_image_checkpoint(report):
    inv = {e["id"]: e for e in report["inventory"]}
    d0, img = inv["D0-REPRO"], inv["A-IMG"]
    assert d0["metrics"]["n_runs"] == 3 and img["metrics"]["n_runs"] == 1
    assert round(d0["metrics"]["macro_f1"]["mean"], 3) == 0.461 and round(img["metrics"]["macro_f1"]["mean"], 4) == 0.5047
    assert "models/image_branch.pt" not in d0["checkpoint"] and "D0-REPRO" in d0["checkpoint"]
    fc = report["final_configuration"]
    paths = [a["path"] for a in fc["artifacts"]]
    assert paths[0] == "models/image_branch.pt" and "seed_42/fusion_head.pt" in paths[3] and fc["selected_seed"] == 42
    assert not any("D0-REPRO" in p for p in paths)


def test_report_architecture_dimensions_from_checkpoints(report):
    a = report["architecture"]
    assert a["image_branch"]["embedding_dim"] == 576 and a["tabular_branch"]["encoded_dim"] == 33
    assert a["tabular_branch"]["embedding_dim"] == 64 and a["fusion"]["input_dim"] == 640
    assert a["fusion"]["params"] == 640 * 6 + 6 and a["tabular_branch"]["params"] == (33 * 32 + 32) + (32 * 64 + 64) + (64 * 6 + 6)
    assert report["split"] == "validation" and "Aucune métrique de test" in report["validation_note"]
