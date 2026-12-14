"""Dataset loading, integrity checks, patient-level splitting and feature engineering."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image

from . import config


# --------------------------------------------------------------------- helpers
def _fitz_column(df: pd.DataFrame) -> str:
    cols = {str(c).strip().lower(): str(c).strip() for c in df.columns}
    for key in ("fitz_pickerick", "fitzpatrick", "fits_pickerick", "fitz_patrick"):
        if key in cols:
            return cols[key]
    for c in df.columns:
        if "fitz" in str(c).lower() or "patr" in str(c).lower():
            return str(c).strip()
    raise KeyError("Fitzpatrick column not found in metadata")


def _to_float(x: Any) -> Optional[float]:
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return None
        v = float(x)
        return v if np.isfinite(v) else None
    except Exception:
        return None


def _to_bool(x: Any) -> Optional[float]:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    s = str(x).strip().lower()
    if s in ("true", "yes", "1", "y"):
        return 1.0
    if s in ("false", "no", "0", "n"):
        return 0.0
    return None


def _clean_text(x: Any) -> Optional[str]:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    s = str(x).strip().upper()
    return s if s and s != "NAN" and s != "NONE" else None


# --------------------------------------------------------------------- metadata
def load_metadata() -> pd.DataFrame:
    df = pd.read_csv(config.METADATA_PATH)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def resolve_image_path(img_id: str) -> Optional[Path]:
    """Locate the image file corresponding to a metadata ``img_id``."""
    name = str(img_id)
    candidates: List[Path] = []
    if config.IMAGE_ROOT.is_dir():
        for part_dir in sorted(p for p in config.IMAGE_ROOT.iterdir() if p.is_dir()):
            candidates.append(config.IMAGE_ROOT / part_dir.name / name)
            candidates.append(part_dir / name)
        candidates.append(config.IMAGE_ROOT / name)
    for c in candidates:
        if c.is_file():
            return c
    return None


def load_image_tensor(img_id: str, img_size: int = config.IMG_SIZE) -> Optional[torch.Tensor]:
    """Load an image and return a normalised float tensor of shape (C, H, W)."""
    path = resolve_image_path(img_id)
    if path is None:
        return None
    try:
        with Image.open(path) as im:
            im = im.convert("RGB").resize((img_size, img_size), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.float32) / 255.0
    except Exception:
        return None
    tensor = torch.from_numpy(arr).permute(2, 0, 1)  # (C, H, W)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


# --------------------------------------------------------------------- records
def build_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Flatten metadata rows into clinical + image records."""
    fitz_col = _fitz_column(df)
    records: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        r: Dict[str, Any] = {
            "patient_id": str(row["patient_id"]),
            "lesion_id": str(row["lesion_id"]),
            "img_id": str(row["img_id"]),
            "diagnostic": str(row["diagnostic"]),
            "fitz_pickerick": _to_float(row.get(fitz_col)),
        }
        r["age"] = _to_float(row.get("age"))
        r["fitz_pickerick"] = _to_float(row.get(fitz_col))
        r["gender"] = _clean_text(row.get("gender"))
        r["region"] = _clean_text(row.get("region"))
        r["diameter_1"] = _to_float(row.get("diameter_1"))
        r["diameter_2"] = _to_float(row.get("diameter_2"))
        for c in [
            "smoke", "drink", "pesticide", "has_piped_water", "has_sewage_system",
            "skin_cancer_history", "cancer_history", "itch", "grew", "hurt",
            "changed", "bleed", "elevation",
        ]:
            r[c] = _to_bool(row.get(c))
        r["biopsed"] = _to_bool(row.get("biopsed"))
        records.append(r)
    return records


# --------------------------------------------------------------------- split
def patient_level_split(
    records: List[Dict[str, Any]],
    val_ratio: float = config.VAL_SPLIT,
    test_ratio: float = config.TEST_SPLIT,
    seed: int = config.RANDOM_SEED,
) -> Tuple[List[int], List[int], List[int]]:
    """Stratified patient-level split (train / validation / test)."""
    from sklearn.model_selection import StratifiedKFold

    patients = sorted({r["patient_id"] for r in records})
    patient_label: Dict[str, str] = {}
    for r in sorted(records, key=lambda r: r["lesion_id"]):
        patient_label.setdefault(r["patient_id"], r["diagnostic"])
    labels = np.array([patient_label[p] for p in patients])
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    folds = list(skf.split(np.zeros(len(patients)), labels))
    fold_of = {p: i for i, (tr, te) in enumerate(folds) for p in [patients[j] for j in te]}
    val_set = {p for i, p in enumerate(patients) if fold_of[p] == 1}
    test_set = {p for i, p in enumerate(patients) if fold_of[p] == 2}
    train_set = {p for i, p in enumerate(patients) if fold_of[p] == 0}

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []
    for i, r in enumerate(records):
        if r["patient_id"] in train_set:
            train_idx.append(i)
        elif r["patient_id"] in val_set:
            val_idx.append(i)
        else:
            test_idx.append(i)
    return train_idx, val_idx, test_idx


# --------------------------------------------------------------------- tabular
def tabular_matrix(records: List[Dict[str, Any]], fit: bool = False, preprocessor=None):
    """Build the tabular feature matrix (impute + one-hot). Returns (X, preprocessor, feature_names)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    df = pd.DataFrame.from_records(
        [
            {
                "age": r.get("age"),
                "smoke": r.get("smoke"),
                "drink": r.get("drink"),
                "pesticide": r.get("pesticide"),
                "has_piped_water": r.get("has_piped_water"),
                "has_sewage_system": r.get("has_sewage_system"),
                "skin_cancer_history": r.get("skin_cancer_history"),
                "cancer_history": r.get("cancer_history"),
                "itch": r.get("itch"),
                "grew": r.get("grew"),
                "hurt": r.get("hurt"),
                "changed": r.get("changed"),
                "bleed": r.get("bleed"),
                "elevation": r.get("elevation"),
                "gender": r.get("gender"),
                "region": r.get("region"),
                "diameter_1": r.get("diameter_1"),
                "diameter_2": r.get("diameter_2"),
                "fitz_pickerick": r.get("fitz_pickerick"),
            }
            for r in records
        ]
    )
    numeric_cols = [
        "age", "smoke", "drink", "pesticide", "has_piped_water", "has_sewage_system",
        "skin_cancer_history", "cancer_history", "itch", "grew", "hurt", "changed",
        "bleed", "elevation", "diameter_1", "diameter_2", "fitz_pickerick",
    ]
    cat_cols = ["gender", "region"]
    if fit or preprocessor is None:
        num_pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        cat_pipe = make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore"))
        preprocessor = ColumnTransformer(
            transformers=[("num", num_pipe, numeric_cols), ("cat", cat_pipe, cat_cols)],
            remainder="drop",
        )
        preprocessor.fit(df)
    X = preprocessor.transform(df)
    return X, preprocessor, list(preprocessor.get_feature_names_out())


# --------------------------------------------------------------------- text
def text_for_record(r: Dict[str, Any]) -> str:
    """Build a structured clinical text description from metadata (never the diagnostic)."""
    parts: List[str] = ["Skin lesion clinical attributes"]
    if r.get("age") is not None:
        parts.append(f"Age: {r['age']}")
    if r.get("fitz_pickerick") is not None:
        parts.append(f"Fitzpatrick skin type: {r['fitz_pickerick']}")
    if r.get("gender"):
        parts.append(f"Gender: {r['gender']}")
    if r.get("region"):
        parts.append(f"Anatomical region: {r['region']}")
    if r.get("diameter_1") is not None:
        parts.append(f"Maximum diameter: {r['diameter_1']} mm")
    if r.get("diameter_2") is not None:
        parts.append(f"Other diameter: {r['diameter_2']} mm")
    bool_labels = [
        ("Smoking", "smoke"), ("Alcohol intake", "drink"), ("Pesticide exposure", "pesticide"),
        ("Piped water", "has_piped_water"), ("Sewage system", "has_sewage_system"),
        ("Skin cancer history", "skin_cancer_history"), ("Cancer history", "cancer_history"),
        ("Itch", "itch"), ("Growth", "grew"), ("Pain", "hurt"), ("Change", "changed"),
        ("Bleeding", "bleed"), ("Elevation", "elevation"),
    ]
    for label, key in bool_labels:
        v = r.get(key)
        if v is not None:
            parts.append(f"{label}: {'Yes' if float(v) == 1.0 else 'No'}")
    return ". ".join(parts) + "."


def build_text_vectorizer(texts: List[str], fit: bool = True):
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=1500, sublinear_tf=True)
    if fit:
        vectorizer.fit(texts)
    return vectorizer
