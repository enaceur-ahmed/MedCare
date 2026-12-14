"""Evaluate all seven experiments on the held-out test split (inference only, no retraining)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from . import config, data as d, models as m

ROOT = Path(r"C:/Users/HP/Desktop/projet2000")
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

FUSION_FILES = {
    "image+tabular": "fusion_image_tabular.pt",
    "image+text": "fusion_image_text.pt",
    "tabular+text": "fusion_tabular_text.pt",
    "image+tabular+text": "fusion_image_tabular_text.pt",
}
COMBO_NAMES = {
    "image+tabular": ("image", "tabular"),
    "image+text": ("image", "text"),
    "tabular+text": ("tabular", "text"),
    "image+tabular+text": ("image", "tabular", "text"),
}
MODALITY_DIMS = {"image": config.EMB_IMAGE_DIM, "tabular": config.EMB_TAB_DIM, "text": config.EMB_TXT_DIM}


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=list(range(config.NUM_CLASSES)),
            target_names=list(config.CLASS_NAMES),
            output_dict=True,
        ),
    }


def load_state(model: torch.nn.Module, filename: str) -> torch.nn.Module:
    model.load_state_dict(torch.load(MODELS_DIR / filename, map_location="cpu"))
    model.eval()
    return model


def main() -> None:
    records = d.build_records(d.load_metadata())
    train_idx, _, test_idx = d.patient_level_split(records)
    test_records = [records[i] for i in test_idx]
    y_test = np.array([config.CLASS_TO_IDX[r["diagnostic"]] for r in test_records])

    _, preprocessor, feat_names = d.tabular_matrix([records[i] for i in train_idx], fit=True)
    X_test, _, _ = d.tabular_matrix(test_records, preprocessor=preprocessor)

    image_branch = load_state(m.ImageBranch(pretrained=True), "image_branch.pt")
    tab_state = torch.load(MODELS_DIR / "tabular_encoder.pt", map_location="cpu")
    tab_enc = m.TabularEncoder(input_dim=int(tab_state["net.0.weight"].shape[1]))
    tab_enc.load_state_dict(tab_state)
    tab_enc.eval()
    txt_state = torch.load(MODELS_DIR / "text_encoder.pt", map_location="cpu")
    text_enc = m.TextEncoder(vocab_dim=int(txt_state["proj.weight"].shape[1]))
    text_enc.load_state_dict(txt_state)
    text_enc.eval()

    with open(MODELS_DIR / "tabular_rf.pkl", "rb") as f:
        rf = pickle.load(f)
    with open(MODELS_DIR / "text_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    with open(MODELS_DIR / "text_lr.pkl", "rb") as f:
        text_lr = pickle.load(f)

    tensors = [d.load_image_tensor(r["img_id"]) for r in test_records]
    if any(t is None for t in tensors):
        raise RuntimeError("missing test images")
    with torch.no_grad():
        img_emb = image_branch.forward_features(torch.stack(tensors)).numpy()
        img_pred = image_branch.classify(torch.from_numpy(img_emb)).argmax(dim=1).numpy()

    with torch.no_grad():
        Xd = (X_test.toarray() if hasattr(X_test, "toarray") else np.asarray(X_test)).astype("float32")
        tab_emb = tab_enc(torch.from_numpy(Xd)).numpy()
        vecs = vectorizer.transform([d.text_for_record(r) for r in test_records]).toarray().astype("float32")
        txt_emb = text_enc(torch.from_numpy(vecs)).numpy()

    rf_pred = rf.predict(X_test.toarray() if hasattr(X_test, "toarray") else X_test)
    lr_pred = text_lr.predict(vecs)

    experiments: Dict[str, Any] = {
        "image": evaluate(y_test, img_pred),
        "tabular": evaluate(y_test, rf_pred),
        "text": evaluate(y_test, lr_pred),
    }
    embs = {"image": img_emb, "tabular": tab_emb, "text": txt_emb}
    for name, filename in FUSION_FILES.items():
        path = MODELS_DIR / filename
        if not path.exists():
            print(f"[test] skipping {name}: {filename} missing")
            continue
        combo = COMBO_NAMES[name]
        fusion = m.FusionModel([(c, MODALITY_DIMS[c]) for c in combo])
        fusion.load_state_dict(torch.load(path, map_location="cpu"))
        fusion.eval()
        with torch.no_grad():
            pred = fusion({c: torch.from_numpy(embs[c]) for c in combo}).argmax(dim=1).numpy()
        experiments[name] = evaluate(y_test, pred)

    for name, met in experiments.items():
        print(f"[test] {name}: acc={met['accuracy']:.4f} macro_f1={met['macro_f1']:.4f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "split": "test",
        "split_sizes": {"train": len(train_idx), "test": len(test_idx)},
        "class_names": config.CLASS_NAMES,
        "experiments": experiments,
    }
    with open(RESULTS_DIR / "test_metrics.json", "w") as f:
        json.dump(payload, f, indent=2, default=float)
    print("[test] wrote results/test_metrics.json")


if __name__ == "__main__":
    main()
