"""Smoke-test the trained artifacts on real held-out test lesions.

Runs every modality and every trained fusion combination on sample images from
the patient-level test split, so the Streamlit app's prediction path is
validated end-to-end without retraining anything.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

from . import config, data as d, models as m

ROOT = Path(r"C:/Users/HP/Desktop/projet2000")
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

FUSION_FILES = {
    ("image", "tabular"): "fusion_image_tabular.pt",
    ("image", "text"): "fusion_image_text.pt",
    ("tabular", "text"): "fusion_tabular_text.pt",
    ("image", "tabular", "text"): "fusion_image_tabular_text.pt",
}
MODALITY_DIMS = {"image": config.EMB_IMAGE_DIM, "tabular": config.EMB_TAB_DIM, "text": config.EMB_TXT_DIM}


def load_state(model: torch.nn.Module, filename: str) -> torch.nn.Module:
    model.load_state_dict(torch.load(MODELS_DIR / filename, map_location="cpu"))
    model.eval()
    return model


def load_models() -> Dict[str, Any]:
    image_branch = load_state(m.ImageBranch(pretrained=True), "image_branch.pt")

    tab_state = torch.load(MODELS_DIR / "tabular_encoder.pt", map_location="cpu")
    tab_dim = int(tab_state["net.0.weight"].shape[1])
    tab_enc = m.TabularEncoder(input_dim=tab_dim)
    tab_enc.load_state_dict(tab_state)
    tab_enc.eval()

    txt_state = torch.load(MODELS_DIR / "text_encoder.pt", map_location="cpu")
    vocab_dim = int(txt_state["proj.weight"].shape[1])
    text_enc = m.TextEncoder(vocab_dim=vocab_dim)
    text_enc.load_state_dict(txt_state)
    text_enc.eval()

    with open(MODELS_DIR / "tabular_rf.pkl", "rb") as f:
        tabular_rf = pickle.load(f)
    with open(MODELS_DIR / "text_vectorizer.pkl", "rb") as f:
        text_vectorizer = pickle.load(f)
    with open(MODELS_DIR / "text_lr.pkl", "rb") as f:
        text_lr = pickle.load(f)

    fusions = {}
    for combo, filename in FUSION_FILES.items():
        if (MODELS_DIR / filename).exists():
            specs = [(name, MODALITY_DIMS[name]) for name in combo]
            fusions[combo] = load_state(m.FusionModel(specs), filename)

    return {
        "image_branch": image_branch,
        "tab_enc": tab_enc,
        "text_enc": text_enc,
        "tabular_rf": tabular_rf,
        "text_vectorizer": text_vectorizer,
        "text_lr": text_lr,
        "fusions": fusions,
    }


def embeddings_for(load: Dict[str, Any], rec: Dict[str, Any]) -> Dict[str, np.ndarray]:
    tensor = d.load_image_tensor(rec["img_id"])
    if tensor is None:
        raise RuntimeError(f"missing image {rec['img_id']}")
    with torch.no_grad():
        img_emb = load["image_branch"].forward_features(tensor.unsqueeze(0)).numpy()
        X, _, _ = d.tabular_matrix([rec], preprocessor=load["preprocessor"])
        Xd = (X.toarray() if hasattr(X, "toarray") else np.asarray(X)).astype("float32")
        tab_emb = load["tab_enc"](torch.from_numpy(Xd)).numpy()
        vec = load["text_vectorizer"].transform([d.text_for_record(rec)]).toarray().astype("float32")
        txt_emb = load["text_enc"](torch.from_numpy(vec)).numpy()
    return {"image": img_emb, "tabular": tab_emb, "text": txt_emb}


def main(n_per_class: int = 2) -> None:
    records = d.build_records(d.load_metadata())
    train_idx, val_idx, test_idx = d.patient_level_split(records)
    train_records = [records[i] for i in train_idx]
    _, preprocessor, feat_names = d.tabular_matrix(train_records, fit=True)

    load = load_models()
    load["preprocessor"] = preprocessor

    rng = np.random.default_rng(config.RANDOM_SEED)
    by_class: Dict[str, List[int]] = {c: [] for c in config.CLASS_NAMES}
    for i in test_idx:
        by_class[records[i]["diagnostic"]].append(i)
    sample_idx: List[int] = []
    for c in config.CLASS_NAMES:
        picks = by_class[c]
        k = min(n_per_class, len(picks))
        sample_idx.extend(rng.choice(picks, size=k, replace=False).tolist())

    rows = []
    combo_rows = []
    print(f"[sample-test] {len(sample_idx)} held-out lesions from the patient-level test split")
    for i in sample_idx:
        r = records[i]
        embs = embeddings_for(load, r)
        with torch.no_grad():
            img_logits = load["image_branch"].classify(torch.from_numpy(embs["image"]))
            img_pred = int(img_logits.argmax(dim=1).item())
            X_tab, _, _ = d.tabular_matrix([r], preprocessor=preprocessor)
            rf_pred = int(load["tabular_rf"].predict(X_tab.toarray() if hasattr(X_tab, "toarray") else X_tab)[0])
            vec = load["text_vectorizer"].transform([d.text_for_record(r)])
            lr_pred = int(load["text_lr"].predict(vec.toarray())[0])
            full = load["fusions"][("image", "tabular", "text")]
            probs = torch.softmax(full({k: torch.from_numpy(v) for k, v in embs.items()}), dim=1).numpy()[0]
        fusion_pred = int(probs.argmax())
        rows.append(
            {
                "img_id": r["img_id"],
                "true_class": r["diagnostic"],
                "image_pred": config.CLASS_NAMES[img_pred],
                "tabular_pred": config.CLASS_NAMES[rf_pred],
                "text_pred": config.CLASS_NAMES[lr_pred],
                "fusion_pred": config.CLASS_NAMES[fusion_pred],
                "fusion_confidence": round(float(probs.max()), 4),
            }
        )
        for combo, model in load["fusions"].items():
            tensors = {k: torch.from_numpy(embs[k]) for k in combo}
            with torch.no_grad():
                cp = int(model(tensors).argmax(dim=1).item())
            combo_rows.append(
                {
                    "img_id": r["img_id"],
                    "true_class": r["diagnostic"],
                    "fusion": "+".join(combo),
                    "pred": config.CLASS_NAMES[cp],
                    "correct": config.CLASS_NAMES[cp] == r["diagnostic"],
                }
            )

    df = pd.DataFrame(rows)
    combo_df = pd.DataFrame(combo_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "sample_predictions.csv", index=False)
    combo_df.to_csv(RESULTS_DIR / "sample_fusion_combos.csv", index=False)

    print("\n=== Sample predictions (held-out test lesions) ===")
    print(df.to_string(index=False))
    print("\n=== Fusion combinations on the same samples (accuracy) ===")
    print(combo_df.groupby("fusion")["correct"].mean().round(3).to_string())
    print("[sample-test] wrote results/sample_predictions.csv and results/sample_fusion_combos.csv")


if __name__ == "__main__":
    main()
