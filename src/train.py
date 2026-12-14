"""Training, evaluation and comparison pipeline for the PAD-UFES-20 multimodal project."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

from . import config
from . import data as d
from .models import FusionModel, ImageBranch, TabularEncoder, TextEncoder

MODELS_DIR = Path(r"C:/Users/HP/Desktop/projet2000/models")
RESULTS_DIR = Path(r"C:/Users/HP/Desktop/projet2000/results")


class TensorDataset(Dataset):
    def __init__(self, tensors: List[torch.Tensor], targets: List[int]) -> None:
        self.tensors = tensors
        self.targets = targets

    def __len__(self) -> int:
        return len(self.tensors)

    def __getitem__(self, i):
        return self.tensors[i], self.targets[i]


def _collate(batch):
    return [(b[0], b[1]) for b in batch]


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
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


# ------------------------------------------------------------------ image helpers
def _image_tensors(records: List[Dict[str, Any]]) -> List[torch.Tensor]:
    tensors = []
    for r in records:
        t = d.load_image_tensor(r["img_id"])
        if t is None:
            raise RuntimeError(f"Missing image for {r['img_id']}")
        tensors.append(t)
    return tensors


def _image_embeddings(model: ImageBranch, records: List[Dict[str, Any]], device) -> np.ndarray:
    tensors = _image_tensors(records)
    with torch.no_grad():
        batch = torch.stack(tensors).to(device)
        emb = model.forward_features(batch).cpu().numpy()
    return emb


def train_image_branch(device, records: List[Dict[str, Any]], y_train: np.ndarray) -> ImageBranch:
    model = ImageBranch(pretrained=True).to(device)
    model.train()
    tensors = _image_tensors(records)
    ds = TensorDataset(tensors, [int(v) for v in y_train])
    loader = DataLoader(ds, batch_size=config.BATCH_SIZE, shuffle=True, collate_fn=_collate)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(config.EPOCHS_IMAGE):
        model.train()
        tot = 0.0
        for batch in loader:
            x = torch.stack([b[0] for b in batch]).to(device)
            y = torch.tensor([b[1] for b in batch], dtype=torch.long).to(device)
            optimizer.zero_grad()
            out = model.classify(model.forward_features(x))
            loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()
            tot += loss.item()
        print(f"[image] epoch {epoch + 1}/{config.EPOCHS_IMAGE} loss {tot / len(loader):.4f}")
    model.eval()
    return model


def image_predict(model: ImageBranch, records: List[Dict[str, Any]], device) -> np.ndarray:
    tensors = _image_tensors(records)
    model.eval()
    preds = []
    with torch.no_grad():
        batch = torch.stack(tensors).to(device)
        logits = model.classify(model.forward_features(batch))
        preds = logits.argmax(dim=1).cpu().numpy().tolist()
    return np.array(preds, dtype=int)


# ------------------------------------------------------------------ fusion helpers
def train_fusion(
    specs: List[Tuple[str, int]],
    embs: Dict[str, np.ndarray],
    y_train: np.ndarray,
    device,
    epochs: int = config.EPOCHS_FUSION,
    batch_size: int = config.BATCH_SIZE,
) -> FusionModel:
    model = FusionModel(specs, num_classes=config.NUM_CLASSES).to(device)
    named = [m for m, _ in specs]
    n = len(y_train)
    optimizer = torch.optim.Adam(model.head.parameters(), lr=config.LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        model.train()
        order = np.random.permutation(n)
        tot = 0.0
        cnt = 0
        for start in range(0, n, batch_size):
            b = order[start : start + batch_size]
            xs = {m: torch.tensor(np.asarray(embs[m], dtype=np.float32)[b], device=device) for m in named}
            y = torch.tensor([int(y_train[i]) for i in b], dtype=torch.long, device=device)
            optimizer.zero_grad()
            logits = model(xs)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            tot += loss.item()
            cnt += 1
        print(f"[fusion] epoch {epoch + 1}/{epochs} loss {tot / max(cnt, 1):.4f}")
    model.eval()
    return model


def fusion_predict(
    model: FusionModel,
    embs: Dict[str, np.ndarray],
    subset_records: List[Dict[str, Any]],
    device,
) -> np.ndarray:
    named = [m for m, _ in model.specs]
    model.eval()
    preds = []
    n = len(subset_records)
    with torch.no_grad():
        batch_size = config.BATCH_SIZE
        for start in range(0, n, batch_size):
            b = list(range(start, min(start + batch_size, n)))
            xs = {}
            for m in named:
                xs[m] = torch.tensor(np.stack([np.asarray(embs[m])[j] for j in b]), dtype=torch.float32, device=device)
            out = model(xs)
            preds.extend(out.argmax(dim=1).cpu().tolist())
    return np.array(preds, dtype=int)


# ------------------------------------------------------------------ main
def main() -> None:
    df = d.load_metadata()
    records = d.build_records(df)

    # ---------------------------------------------- integrity checks
    assert len(records) == len(df), "metadata/image record count mismatch"
    unknown = set(str(x) for x in df["diagnostic"].unique()) - set(config.CLASS_NAMES)
    assert not unknown, f"unexpected diagnostic classes: {unknown}"
    for r in records[:3] + records[-3:]:
        assert d.resolve_image_path(r["img_id"]) is not None, f"unresolved image {r['img_id']}"
    print(f"[integrity] OK - {len(records)} lesion records, classes: {list(config.CLASS_NAMES)}")

    train_idx, val_idx, test_idx = d.patient_level_split(records)
    y_train = np.array([config.CLASS_TO_IDX[records[i]["diagnostic"]] for i in train_idx])
    y_val = np.array([config.CLASS_TO_IDX[records[i]["diagnostic"]] for i in val_idx])
    y_test = np.array([config.CLASS_TO_IDX[records[i]["diagnostic"]] for i in test_idx])
    print(f"[split] train={len(train_idx)} val={len(val_idx)} test={len(test_idx)} (patient-level)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[device]", device)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ================================================================= IMAGE
    image_branch = train_image_branch(device, [records[i] for i in train_idx], y_train)
    emb_train_img = _image_embeddings(image_branch, [records[i] for i in train_idx], device)
    emb_val_img = _image_embeddings(image_branch, [records[i] for i in val_idx], device)
    emb_test_img = _image_embeddings(image_branch, [records[i] for i in test_idx], device)
    torch.save(image_branch.state_dict(), MODELS_DIR / "image_branch.pt")
    print("[image] branch trained")

    # ================================================================= TABULAR
    train_records = [records[i] for i in train_idx]
    X_train, preprocessor, feat_names = d.tabular_matrix(train_records, fit=True)
    y_train_np = y_train.astype(int)
    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train_np)
    with open(MODELS_DIR / "tabular_rf.pkl", "wb") as f:
        pickle.dump(rf, f)
    y_pred_rf_val = rf.predict(d.tabular_matrix([records[i] for i in val_idx], preprocessor=preprocessor)[0])
    tab = TabularEncoder(input_dim=int(X_train.shape[1])).to(device)
    tab_opt = torch.optim.Adam(tab.parameters(), lr=config.LEARNING_RATE)
    tab_loss = nn.CrossEntropyLoss()
    tab_ds = TensorDataset(
        [torch.from_numpy(X_train[i].astype(np.float32)) for i in range(X_train.shape[0])],
        [int(v) for v in y_train_np],
    )
    tab_loader = DataLoader(tab_ds, batch_size=config.BATCH_SIZE, shuffle=True, collate_fn=_collate)
    for epoch in range(config.EPOCHS_TABULAR):
        tab.train()
        tot = 0.0
        cnt = 0
        for batch in tab_loader:
            x = torch.stack([b[0] for b in batch]).to(device)
            y = torch.tensor([b[1] for b in batch], dtype=torch.long).to(device)
            tab_opt.zero_grad()
            loss = tab_loss(tab.classify(tab(x)), y)
            loss.backward()
            tab_opt.step()
            tot += loss.item()
            cnt += 1
        print(f"[tabular] epoch {epoch + 1}/{config.EPOCHS_TABULAR} loss {tot / max(cnt, 1):.4f}")
    tab.eval()
    with torch.no_grad():
        emb_train_tab = tab.forward(torch.from_numpy(X_train.astype(np.float32)).to(device)).cpu().numpy()
        emb_val_tab = tab.forward(torch.from_numpy(d.tabular_matrix([records[i] for i in val_idx], preprocessor=preprocessor)[0].astype(np.float32)).to(device)).cpu().numpy()
        emb_test_tab = tab.forward(torch.from_numpy(d.tabular_matrix([records[i] for i in test_idx], preprocessor=preprocessor)[0].astype(np.float32)).to(device)).cpu().numpy()
    torch.save(tab.state_dict(), MODELS_DIR / "tabular_encoder.pt")
    print("[tabular] encoder trained")

    # ================================================================= TEXT
    train_texts = [d.text_for_record(records[i]) for i in train_idx]
    vectorizer = d.build_text_vectorizer(train_texts, fit=True)
    X_train_dense = vectorizer.fit_transform(train_texts).toarray()
    text_enc = TextEncoder(vocab_dim=int(X_train_dense.shape[1])).to(device)
    text_enc_opt = torch.optim.Adam(text_enc.parameters(), lr=config.LEARNING_RATE)
    text_loss = nn.CrossEntropyLoss()
    text_ds = TensorDataset(
        [torch.from_numpy(X_train_dense[i].astype(np.float32)) for i in range(X_train_dense.shape[0])],
        [int(v) for v in y_train_np],
    )
    text_loader = DataLoader(text_ds, batch_size=config.BATCH_SIZE, shuffle=True, collate_fn=_collate)
    for epoch in range(config.EPOCHS_TEXT):
        text_enc.train()
        tot = 0.0
        cnt = 0
        for batch in text_loader:
            x = torch.stack([b[0] for b in batch]).to(device)
            y = torch.tensor([b[1] for b in batch], dtype=torch.long).to(device)
            text_enc_opt.zero_grad()
            loss = text_loss(text_enc.classify(text_enc(x)), y)
            loss.backward()
            text_enc_opt.step()
            tot += loss.item()
            cnt += 1
        print(f"[text] epoch {epoch + 1}/{config.EPOCHS_TEXT} loss {tot / max(cnt, 1):.4f}")
    text_enc.eval()
    with torch.no_grad():
        emb_train_txt = text_enc(torch.from_numpy(X_train_dense.astype(np.float32)).to(device)).cpu().numpy()
        emb_val_txt = text_enc(torch.from_numpy(vectorizer.transform([d.text_for_record(records[i]) for i in val_idx]).toarray().astype(np.float32)).to(device)).cpu().numpy()
        emb_test_txt = text_enc(torch.from_numpy(vectorizer.transform([d.text_for_record(records[i]) for i in test_idx]).toarray().astype(np.float32)).to(device)).cpu().numpy()
    with open(MODELS_DIR / "text_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    torch.save(text_enc.state_dict(), MODELS_DIR / "text_encoder.pt")
    text_lr = LogisticRegression(max_iter=3000, C=1.0)
    text_lr.fit(vectorizer.fit_transform(train_texts).toarray(), y_train_np)
    with open(MODELS_DIR / "text_lr.pkl", "wb") as f:
        pickle.dump(text_lr, f)
    print("[text] encoder trained")

    # ================================================================= EXPERIMENTS
    experiments: Dict[str, Any] = {}

    def add_experiment(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        m = evaluate(y_true, y_pred)
        m["experiment"] = name
        experiments[name] = m
        print(f"[result] {name}: acc={m['accuracy']:.4f} macro_f1={m['macro_f1']:.4f}")

    # image only
    add_experiment("image", y_val, image_predict(image_branch, [records[i] for i in val_idx], device))
    # tabular only (RF baseline)
    add_experiment("tabular", y_val, y_pred_rf_val)
    # text only (TF-IDF + LR baseline)
    y_pred_lr_val = text_lr.predict(vectorizer.transform([d.text_for_record(records[i]) for i in val_idx]).toarray())
    add_experiment("text", y_val, y_pred_lr_val)

    # image + tabular
    fusion = train_fusion([("image", config.EMB_IMAGE_DIM), ("tabular", config.EMB_TAB_DIM)], {"image": emb_train_img, "tabular": emb_train_tab}, y_train, device)
    torch.save(fusion.state_dict(), MODELS_DIR / "fusion_image_tabular.pt")
    p = fusion_predict(fusion, {"image": emb_val_img, "tabular": emb_val_tab}, [records[i] for i in val_idx], device)
    add_experiment("image+tabular", y_val, p)
    # image + text
    fusion = train_fusion([("image", config.EMB_IMAGE_DIM), ("text", config.EMB_TXT_DIM)], {"image": emb_train_img, "text": emb_train_txt}, y_train, device)
    torch.save(fusion.state_dict(), MODELS_DIR / "fusion_image_text.pt")
    p = fusion_predict(fusion, {"image": emb_val_img, "text": emb_val_txt}, [records[i] for i in val_idx], device)
    add_experiment("image+text", y_val, p)
    # tabular + text
    fusion = train_fusion([("tabular", config.EMB_TAB_DIM), ("text", config.EMB_TXT_DIM)], {"tabular": emb_train_tab, "text": emb_train_txt}, y_train, device)
    torch.save(fusion.state_dict(), MODELS_DIR / "fusion_tabular_text.pt")
    p = fusion_predict(fusion, {"tabular": emb_val_tab, "text": emb_val_txt}, [records[i] for i in val_idx], device)
    add_experiment("tabular+text", y_val, p)
    # image + tabular + text
    fusion = train_fusion(
        [("image", config.EMB_IMAGE_DIM), ("tabular", config.EMB_TAB_DIM), ("text", config.EMB_TXT_DIM)],
        {"image": emb_train_img, "tabular": emb_train_tab, "text": emb_train_txt},
        y_train,
        device,
    )
    torch.save(fusion.state_dict(), MODELS_DIR / "fusion_image_tabular_text.pt")
    p = fusion_predict(
        fusion,
        {"image": emb_val_img, "tabular": emb_val_tab, "text": emb_val_txt},
        [records[i] for i in val_idx],
        device,
    )
    add_experiment("image+tabular+text", y_val, p)

    # ================================================================= RESULTS
    results = {
        "num_classes": config.NUM_CLASSES,
        "class_names": config.CLASS_NAMES,
        "split_sizes": {"train": len(train_idx), "val": len(val_idx), "test": len(test_idx)},
        "patient_level_split": {
            "description": "Stratified patient-level split (3-fold StratifiedKFold on patient primary label)",
            "train_patients": len({records[i]["patient_id"] for i in train_idx}),
            "val_patients": len({records[i]["patient_id"] for i in val_idx}),
            "test_patients": len({records[i]["patient_id"] for i in test_idx}),
        },
        "experiments": experiments,
    }
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(results, f, indent=2, default=float)
    print("[done] experiments evaluated:", list(experiments))


if __name__ == "__main__":
    main()
