"""Professional Streamlit interface for the PAD-UFES-20 multimodal skin-lesion project.

Academic research demo only - not a medical device and not for clinical use.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image as PILImage

from src import config, data as d, models as m

ROOT = Path(r"C:/Users/HP/Desktop/projet2000")
RESULTS_PATH = ROOT / "results/metrics.json"
COMPARISON_PATH = ROOT / "results/comparison.csv"
MODELS_DIR = ROOT / "models"

LIFESTYLE_KEYS = [
    ("smoke", "Smoking", ["Yes", "No"]),
    ("drink", "Alcohol intake", ["Yes", "No"]),
    ("pesticide", "Pesticide exposure", ["Yes", "No"]),
    ("has_piped_water", "Piped water", ["Yes", "No"]),
    ("has_sewage_system", "Sewage system", ["Yes", "No"]),
    ("skin_cancer_history", "Skin cancer history", ["Yes", "No"]),
    ("cancer_history", "Cancer history", ["Yes", "No"]),
]
SYMPTOM_KEYS = [
    ("itch", "Itch", ["Yes", "No", "Unknown"]),
    ("grew", "Growth", ["Yes", "No", "Unknown"]),
    ("hurt", "Pain", ["Yes", "No", "Unknown"]),
    ("changed", "Change", ["Yes", "No", "Unknown"]),
    ("bleed", "Bleeding", ["Yes", "No", "Unknown"]),
    ("elevation", "Elevation", ["Yes", "No", "Unknown"]),
]

FUSION_FILES: Dict[Tuple[str, ...], str] = {
    ("image", "tabular"): "fusion_image_tabular.pt",
    ("image", "text"): "fusion_image_text.pt",
    ("tabular", "text"): "fusion_tabular_text.pt",
    ("image", "tabular", "text"): "fusion_image_tabular_text.pt",
}
MODALITY_DIMS = {
    "image": config.EMB_IMAGE_DIM,
    "tabular": config.EMB_TAB_DIM,
    "text": config.EMB_TXT_DIM,
}


def _to_bool_input(v) -> Optional[float]:
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in ("true", "yes", "1", "y"):
        return 1.0
    if s in ("false", "no", "0", "n"):
        return 0.0
    return None


def _load_state(model: torch.nn.Module, filename: str) -> torch.nn.Module:
    state = torch.load(MODELS_DIR / filename, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


@st.cache_resource(show_spinner=False)
def load_all() -> Dict[str, Any]:
    """Load every trained artifact once per Streamlit session."""
    image_branch = _load_state(m.ImageBranch(pretrained=True), "image_branch.pt")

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

    # Rebuild the *same* preprocessing used at training time: it is fit on the
    # deterministic patient-level training split (seed from config), so it does
    # not depend on the user's inputs. Never fit a scaler on a single row.
    records = d.build_records(d.load_metadata())
    train_idx, _, _ = d.patient_level_split(records)
    _, preprocessor, feat_names = d.tabular_matrix([records[i] for i in train_idx], fit=True)
    if int(len(feat_names)) != tab_dim:
        raise RuntimeError(f"tabular preprocessing dim {len(feat_names)} != encoder dim {tab_dim}")

    fusions: Dict[Tuple[str, ...], m.FusionModel] = {}
    for combo, filename in FUSION_FILES.items():
        if not (MODELS_DIR / filename).exists():
            continue
        specs = [(name, MODALITY_DIMS[name]) for name in combo]
        fusions[combo] = _load_state(m.FusionModel(specs), filename)

    results: Dict[str, Any] = {}
    if RESULTS_PATH.exists():
        results = json.loads(RESULTS_PATH.read_text())

    comparison = None
    if COMPARISON_PATH.exists():
        comparison = pd.read_csv(COMPARISON_PATH)

    return {
        "image_branch": image_branch,
        "tabular_rf": tabular_rf,
        "text_vectorizer": text_vectorizer,
        "text_lr": text_lr,
        "text_enc": text_enc,
        "tab_enc": tab_enc,
        "preprocessor": preprocessor,
        "fusions": fusions,
        "results": results,
        "comparison": comparison,
        "split": {"train": len(train_idx), "records": len(records)},
    }


def image_tensor_from_pil(pil_img) -> torch.Tensor:
    size = config.IMG_SIZE
    im = pil_img.convert("RGB").resize((size, size), PILImage.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


def image_embedding(load: Dict[str, Any], pil_img) -> np.ndarray:
    t = image_tensor_from_pil(pil_img).unsqueeze(0)
    with torch.no_grad():
        return load["image_branch"].forward_features(t).cpu().numpy()


def tabular_embedding(load: Dict[str, Any], rec: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    X, _, _ = d.tabular_matrix([rec], preprocessor=load["preprocessor"])
    dense = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    with torch.no_grad():
        emb = load["tab_enc"](torch.from_numpy(dense.astype("float32"))).cpu().numpy()
    return emb, dense


def text_embedding(load: Dict[str, Any], rec: Dict[str, Any]) -> Tuple[np.ndarray, Any]:
    vec = load["text_vectorizer"].transform([d.text_for_record(rec)])
    dense = vec.toarray().astype("float32")
    with torch.no_grad():
        emb = load["text_enc"](torch.from_numpy(dense)).cpu().numpy()
    return emb, vec


def pick_fusion(load: Dict[str, Any], available: List[str]) -> Optional[Tuple[Tuple[str, ...], m.FusionModel]]:
    for combo in (
        ("image", "tabular", "text"),
        ("tabular", "text"),
        ("image", "tabular"),
        ("image", "text"),
    ):
        if set(combo).issubset(set(available)) and combo in load["fusions"]:
            return combo, load["fusions"][combo]
    return None


def fusion_predict(load: Dict[str, Any], embs: Dict[str, np.ndarray]) -> Tuple[Tuple[str, ...], int, np.ndarray]:
    chosen = pick_fusion(load, list(embs))
    if chosen is None:
        raise RuntimeError("No trained fusion model is available for these modalities.")
    combo, model = chosen
    tensors = {k: torch.from_numpy(np.asarray(embs[k], dtype=np.float32)) for k in combo}
    with torch.no_grad():
        logits = model(tensors)
    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    return combo, int(probs.argmax()), probs


def probability_frame(probs: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({"class": config.CLASS_NAMES, "probability": probs.astype(float)})
    return df.sort_values("probability", ascending=False).reset_index(drop=True)


def render_prediction_tab() -> None:
    load = load_all()
    st.header("Lesion image")
    uploaded = st.file_uploader("Upload a skin lesion image (PNG/JPG)", type=["png", "jpg", "jpeg"])
    pil_img = None
    if uploaded is not None:
        pil_img = PILImage.open(uploaded)
        st.image(pil_img, caption="Uploaded lesion", width="stretch")

    st.header("Clinical metadata")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        age = st.number_input("Age", 0, 120, 50, step=1)
    with c2:
        gender = st.selectbox("Gender", ["UNKNOWN", "FEMALE", "MALE"], index=0)
    with c3:
        fitz = st.selectbox("Fitzpatrick skin type", ["UNKNOWN", "1", "2", "3", "4", "5", "6"], index=0)
    with c4:
        region = st.selectbox(
            "Anatomical region",
            [
                "UNKNOWN", "FACE", "BACK", "CHEST", "ARM", "FOREARM", "HAND", "NECK",
                "THIGH", "EAR", "ABDOMEN", "LIP", "SCALP", "FOOT",
            ],
            index=0,
        )
    d1 = st.number_input("Diameter 1 (mm)", 0.0, 100.0, 10.0, step=0.5)
    d2 = st.number_input("Diameter 2 (mm)", 0.0, 100.0, 5.0, step=0.5)

    st.subheader("Lifestyle factors")
    lifestyle: Dict[str, Optional[float]] = {}
    life_cols = st.columns(4)
    for i, (key, label, options) in enumerate(LIFESTYLE_KEYS):
        with life_cols[i % 4]:
            lifestyle[key] = _to_bool_input(st.selectbox(label, options, key=f"life_{key}"))

    st.subheader("Symptoms / lesion evolution")
    symptoms: Dict[str, Optional[float]] = {}
    sym_cols = st.columns(3)
    for i, (key, label, options) in enumerate(SYMPTOM_KEYS):
        with sym_cols[i % 3]:
            symptoms[key] = _to_bool_input(st.selectbox(label, options, key=f"sym_{key}"))

    rec: Dict[str, Any] = {
        "patient_id": "USER",
        "lesion_id": "USER",
        "img_id": "USER",
        "diagnostic": None,
        "age": float(age),
        "fitz_pickerick": float(fitz) if str(fitz).isdigit() else None,
        "gender": None if gender == "UNKNOWN" else gender,
        "region": None if region == "UNKNOWN" else region,
        "diameter_1": float(d1),
        "diameter_2": float(d2),
    }
    rec.update(lifestyle)
    rec.update(symptoms)

    st.caption(
        "Structured text is generated from these metadata fields only. "
        "The diagnostic label is never part of any model input."
    )

    if st.button("🔮 Predict (multimodal fusion)", type="primary"):
        with st.spinner("Running encoders and fusion model..."):
            tab_emb, X_user = tabular_embedding(load, rec)
            txt_emb, txt_vec = text_embedding(load, rec)
            embs: Dict[str, np.ndarray] = {"tabular": tab_emb, "text": txt_emb}
            if pil_img is not None:
                embs["image"] = image_embedding(load, pil_img)
            combo, pred, probs = fusion_predict(load, embs)
            rf_pred = int(load["tabular_rf"].predict(X_user)[0])
            lr_pred = int(load["text_lr"].predict(txt_vec.toarray())[0])
            img_pred = None
            if pil_img is not None:
                t = image_tensor_from_pil(pil_img).unsqueeze(0)
                with torch.no_grad():
                    logits_i = load["image_branch"].classify(load["image_branch"].forward_features(t))
                img_pred = int(logits_i.argmax(dim=1).cpu().numpy()[0])

        st.success(f"Fusion prediction ({' + '.join(combo)}): **{config.CLASS_NAMES[pred]}**")
        if pil_img is None:
            st.info("No image uploaded: the app used the tabular + text fusion model. Upload an image to use the full multimodal fusion.")

        left, right = st.columns([3, 2])
        with left:
            st.markdown("### Class probabilities")
            chart = probability_frame(probs)
            st.bar_chart(chart.set_index("class")["probability"], width="stretch")
        with right:
            st.markdown("### Modality-level predictions")
            st.write(f"Image branch: **{config.CLASS_NAMES[img_pred] if img_pred is not None else 'N/A (no image)'}**")
            st.write(f"Tabular (Random Forest): **{config.CLASS_NAMES[rf_pred]}**")
            st.write(f"Text (TF-IDF + Logistic Regression): **{config.CLASS_NAMES[lr_pred]}**")
            st.markdown("### Generated structured text")
            st.code(d.text_for_record(rec), language="text")

        st.markdown("### Top probabilities")
        st.dataframe(
            probability_frame(probs).assign(probability=lambda x: x["probability"].round(4)),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Research prototype trained on PAD-UFES-20. Predictions are not validated clinical "
            "outputs and must never be used for diagnosis or treatment decisions."
        )


def render_comparison_tab() -> None:
    load = load_all()
    st.header("Experiment comparison")
    results = load["results"]

    if load["comparison"] is not None:
        st.dataframe(load["comparison"], hide_index=True, width="stretch")
    elif results and "experiments" in results:
        rows = []
        for name, met in results["experiments"].items():
            rep = met.get("classification_report", {}).get("macro avg", {})
            rows.append(
                {
                    "experiment": name,
                    "accuracy": round(float(met.get("accuracy", float("nan"))), 4),
                    "precision_macro": round(float(rep.get("precision", float("nan"))), 4),
                    "recall_macro": round(float(rep.get("recall", float("nan"))), 4),
                    "macro_f1": round(float(rep.get("macro_f1", float("nan"))), 4),
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.warning("Run `python -m src.train` to generate the comparison results.")
        return

    if results and "experiments" in results:
        best_name = max(results["experiments"], key=lambda k: results["experiments"][k]["macro_f1"])
        st.caption(
            f"Best macro-F1 on the validation split: **{best_name}**. "
            "Multimodality is not assumed to help; the table shows the measured outcome."
        )
        st.subheader("Confusion matrices (validation split)")
        for name, met in results["experiments"].items():
            with st.expander(f"{name}"):
                cm = np.array(met.get("confusion_matrix", []), dtype=int)
                if cm.size:
                    st.dataframe(
                        pd.DataFrame(cm, index=config.CLASS_NAMES, columns=config.CLASS_NAMES),
                        width="stretch",
                    )
                rep = met.get("classification_report", {})
                if rep:
                    per_class = pd.DataFrame(rep).T.drop(index=["accuracy"], errors="ignore")
                    per_class.index = [
                        config.CLASS_NAMES[int(i)] if str(i).isdigit() and int(i) < len(config.CLASS_NAMES) else i
                        for i in per_class.index
                    ]
                    per_class = per_class.reindex(config.CLASS_NAMES + ["macro avg", "weighted avg"]).dropna(how="all")
                    st.dataframe(per_class.round(3), width="stretch")


def render_sidebar() -> None:
    load = load_all()
    st.sidebar.header("About")
    st.sidebar.write(
        "Academic multimodal ML project on the **PAD-UFES-20** skin-lesion dataset: "
        "image (MobileNetV3-Small), tabular clinical data (Random Forest + MLP encoder), "
        "structured text (TF-IDF + Logistic Regression), and embedding-level fusion."
    )
    st.sidebar.header("Trained artifacts")
    st.sidebar.write(f"Fusion models available: {', '.join('+'.join(c) for c in load['fusions']) or 'none'}")
    st.sidebar.write(f"Dataset records: {load['split']['records']}")
    st.sidebar.header("Disclaimer")
    st.sidebar.warning("Not a medical device. Do not use for clinical decisions.")


def main() -> None:
    st.set_page_config(
        page_title="PAD-UFES-20 Multimodal Skin Lesion Project",
        page_icon="🩺",
        layout="wide",
    )
    st.title("🩺 Multimodal Skin Lesion Diagnosis — PAD-UFES-20")
    st.caption(
        "Academic research demo: image + tabular + text fusion for six diagnostic classes "
        "(ACK, BCC, MEL, NEV, SEK, SCC). **This is not a medical device.**"
    )

    render_sidebar()
    tab1, tab2 = st.tabs(["🔬 Prediction", "📊 Model Comparison"])
    with tab1:
        render_prediction_tab()
    with tab2:
        render_comparison_tab()


if __name__ == "__main__":
    main()
