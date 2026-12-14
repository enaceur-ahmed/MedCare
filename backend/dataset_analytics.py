"""Dataset statistics and saved model-evaluation results for the analytics page.

Sources (read-only, nothing is recomputed on the test split, no model is evaluated here):
* metadata.csv                                    - descriptive statistics of the full dataset
* experiments/architecture_a/manifests/split_manifest.json - frozen patient-level split (counts only)
* improvement_study/results/dataset_audit_summary.json      - verified image/duplicate audit (Phase 1)
* improvement_study/results/phase4/F_fusion/F-IMGTAB-NEWHEAD/ - saved VALIDATION results of the new
  fusion head (per seed) and the reference models recomputed on the same validation features
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "experiments" / "architecture_a" / "improvement_study"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

METADATA = ROOT / "metadata.csv"
SPLIT = ROOT / "experiments" / "architecture_a" / "manifests" / "split_manifest.json"
AUDIT = STUDY / "results" / "dataset_audit_summary.json"
FUSION_DIR = STUDY / "results" / "phase4" / "F_fusion" / "F-IMGTAB-NEWHEAD"
APP_SEED = 42
CLASSES = ["ACK", "BCC", "MEL", "NEV", "SEK", "SCC"]
BINARY_COLS = ["smoke", "drink", "pesticide", "has_piped_water", "has_sewage_system", "skin_cancer_history",
               "cancer_history", "itch", "grew", "hurt", "changed", "bleed", "elevation"]
BINARY_LABELS = {"smoke": "Tabagisme", "drink": "Consommation d'alcool", "pesticide": "Exposition aux pesticides",
                 "has_piped_water": "Accès à l'eau courante", "has_sewage_system": "Raccordement à l'assainissement",
                 "skin_cancer_history": "Antécédent de cancer cutané", "cancer_history": "Antécédent de cancer",
                 "itch": "Démangeaisons", "grew": "Croissance de la lésion", "hurt": "Douleur",
                 "changed": "Modification de la lésion", "bleed": "Saignement", "elevation": "Lésion surélevée"}
YES, NO, UNKNOWN = "Oui", "Non", "Inconnu"
REGION_FR = {"ABDOMEN": "Abdomen", "ARM": "Bras", "BACK": "Dos", "CHEST": "Thorax", "EAR": "Oreille", "FACE": "Visage",
             "FOOT": "Pied", "FOREARM": "Avant-bras", "HAND": "Main", "LIP": "Lèvre", "NECK": "Cou", "NOSE": "Nez",
             "SCALP": "Cuir chevelu", "THIGH": "Cuisse"}
SEX_FR = {"FEMALE": "Femme", "MALE": "Homme"}
SPLIT_NAMES = (("Entraînement", "train"), ("Validation", "validation"), ("Test (réservé)", "test"))
# French description of every metadata.csv column (PAD-UFES-20 data dictionary; roles/types from the Phase 1
# audit file feature_type_inventory.csv).
COLUMN_FR = {
    "patient_id": "Identifiant anonyme du patient", "lesion_id": "Identifiant de la lésion (unique par patient)",
    "img_id": "Nom du fichier image", "diagnostic": "Diagnostic (classe à prédire)",
    "age": "Âge du patient (années)", "diameter_1": "Plus grand diamètre de la lésion (mm)",
    "diameter_2": "Diamètre perpendiculaire de la lésion (mm)", "fitspatrick": "Phototype de Fitzpatrick (I à VI)",
    "smoke": "Le patient fume", "drink": "Le patient consomme de l'alcool", "pesticide": "Exposition aux pesticides",
    "has_piped_water": "Accès à l'eau courante au domicile", "has_sewage_system": "Raccordement à l'assainissement",
    "skin_cancer_history": "Antécédent personnel de cancer cutané", "cancer_history": "Antécédent de cancer (tout type)",
    "itch": "La lésion démange", "grew": "La lésion a grandi", "hurt": "La lésion est douloureuse",
    "changed": "La lésion s'est modifiée", "bleed": "La lésion a saigné", "elevation": "La lésion est surélevée",
    "gender": "Sexe du patient", "region": "Région anatomique de la lésion",
    "biopsed": "Diagnostic confirmé par biopsie", "background_father": "Origine du père",
    "background_mother": "Origine de la mère",
}
ROLE_FR = {"identifier": "Identifiant", "target": "Étiquette (diagnostic)", "clinical_feature": "Variable clinique",
           "workflow_metadata": "Information de prise en charge", "metadata_not_in_current_model": "Information démographique"}
TYPE_FR = {"string_id": "Texte (identifiant)", "categorical_nominal": "Catégorielle", "numeric_continuous": "Numérique continue",
           "ordinal_integer": "Ordinale (entier)", "binary": "Binaire (oui/non)",
           "categorical_nominal_high_cardinality": "Catégorielle (nombreuses modalités)"}
INVENTORY = STUDY / "results" / "feature_type_inventory.csv"
MODEL_INPUTS = ["age", *BINARY_COLS, "diameter_1", "diameter_2", "fitspatrick", "gender", "region"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _meta() -> pd.DataFrame:
    df = pd.read_csv(METADATA)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _pct(n: int, d: int) -> float:
    return round(100.0 * n / d, 2) if d else 0.0


def _tri(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
        return UNKNOWN
    s = str(v).strip().lower()
    return {"true": YES, "false": NO}.get(s, UNKNOWN)


# --------------------------------------------------------------------- dataset
@lru_cache(maxsize=1)
def overview() -> Dict[str, Any]:
    df, split, audit = _meta(), _json(SPLIT), _json(AUDIT)
    n = len(df)
    sizes = split["sizes"]
    ic = audit["image_correspondence"]
    return {
        "source": {"metadata_csv": "metadata.csv", "metadata_sha256": _sha256(METADATA),
                   "split_manifest": "experiments/architecture_a/manifests/split_manifest.json",
                   "split_manifest_sha256": _sha256(SPLIT)},
        "kpis": {
            "records": n,
            "images_referenced": int(df["img_id"].nunique()),
            "images_resolved_on_disk": int(ic["resolved_image_paths"]),
            "patients": int(df["patient_id"].nunique()),
            "lesions": int(audit["identifiers"]["unique_patient_lesion_composite"]),
            "classes": int(df["diagnostic"].nunique()),
            "dataset_columns": int(df.shape[1]),
            "clinical_columns": _clinical_column_count(),
            "biopsy_confirmed": int(df["biopsed"].astype(bool).sum()),
            "missing_cells": int(df.isna().sum().sum()),
            "unk_cells": int(sum((df[c].astype(str).str.strip().str.upper() == "UNK").sum() for c in df.columns if df[c].dtype != bool)),
            "total_cells": int(df.size),
        },
        "split": {
            "method": split["method"],
            "seed": split["seed"],
            "parts": [{"name": name, "records": int(sizes[key]), "percent": _pct(int(sizes[key]), n),
                       "patients": int(split["patient_counts"][key])}
                      for name, key in SPLIT_NAMES],
            "patient_overlap": _patient_overlap(split),
            "note": ("Découpage au niveau du patient : toutes les images d'un même patient se trouvent dans une seule "
                     "partie. La partie test est seulement dénombrée ici, à partir du manifeste de découpage ; ses "
                     "données ne sont ni chargées ni analysées par cette application."),
        },
    }


def _clinical_column_count() -> int:
    with open(INVENTORY, encoding="utf-8") as f:
        return sum(1 for r in csv.DictReader(f) if r["role"] == "clinical_feature")


def _patient_overlap(split) -> int:
    p = {k: set(v) for k, v in split["patients"].items()}
    return len((p["train"] & p["validation"]) | (p["train"] & p["test"]) | (p["validation"] & p["test"]))


@lru_cache(maxsize=1)
def class_distribution() -> Dict[str, Any]:
    df, split = _meta(), _json(SPLIT)
    vc = df["diagnostic"].value_counts()
    n = len(df)
    by_split = {k: split["class_counts"][k] for k in ("train", "validation", "test")}
    return {
        "total": n,
        "classes": [{"code": c, "count": int(vc.get(c, 0)), "percent": _pct(int(vc.get(c, 0)), n),
                     "train": int(by_split["train"][c]), "validation": int(by_split["validation"][c]),
                     "test": int(by_split["test"][c])} for c in CLASSES],
        "imbalance_ratio_largest_to_smallest": round(int(vc.max()) / int(vc.min()), 2),
        "largest": str(vc.idxmax()), "smallest": str(vc.idxmin()),
    }


@lru_cache(maxsize=1)
def metadata_distribution() -> Dict[str, Any]:
    df = _meta()
    n = len(df)
    edges = list(range(0, 101, 10))
    age_hist = np.histogram(df["age"].dropna(), bins=edges)[0]
    d1 = df["diameter_1"]
    d_edges = [0, 5, 10, 15, 20, 30, 50, 101]
    d_hist = np.histogram(d1.dropna(), bins=d_edges)[0]
    d2 = df["diameter_2"]
    d2_hist = np.histogram(d2.dropna(), bins=d_edges)[0]
    gender = df["gender"].map(lambda v: UNKNOWN if pd.isna(v) else SEX_FR.get(str(v), str(v))).value_counts()
    roman = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI"}
    fitz = df["fitspatrick"].map(lambda v: UNKNOWN if pd.isna(v) else f"Type {roman[int(v)]}").value_counts()
    region = df["region"].map(lambda v: UNKNOWN if pd.isna(v) else REGION_FR.get(str(v), str(v))).value_counts()
    region_class = (df.assign(region=df["region"].map(lambda v: UNKNOWN if pd.isna(v) else REGION_FR.get(str(v), str(v))))
                    .groupby(["region", "diagnostic"]).size().unstack(fill_value=0))
    age_class = df.groupby("diagnostic")["age"].describe()
    return {
        "total": n,
        "age": {"histogram": [{"bin": f"{a}-{a + 9}", "count": int(c)} for a, c in zip(edges[:-1], age_hist)],
                "summary": {k: round(float(v), 1) for k, v in df["age"].describe().items() if k != "count"},
                "missing": int(df["age"].isna().sum()),
                "by_class": [{"code": c, "median": float(age_class.loc[c, "50%"]), "q1": float(age_class.loc[c, "25%"]),
                              "q3": float(age_class.loc[c, "75%"]), "mean": round(float(age_class.loc[c, "mean"]), 1)}
                             for c in CLASSES]},
        "sex": [{"label": str(k), "count": int(v), "percent": _pct(int(v), n)} for k, v in gender.items()],
        "fitzpatrick": [{"label": k, "count": int(fitz.get(k, 0)), "percent": _pct(int(fitz.get(k, 0)), n)}
                        for k in [f"Type {roman[i]}" for i in range(1, 7)] + [UNKNOWN]],
        "region": [{"label": str(k), "count": int(v), "percent": _pct(int(v), n),
                    **{c: int(region_class.loc[k, c]) if c in region_class.columns else 0 for c in CLASSES}}
                   for k, v in region.items()],
        "diameter_1": {"histogram": [{"bin": f"{a}-{b - 1 if b == 101 else b} mm", "count": int(c)}
                                     for a, b, c in zip(d_edges[:-1], d_edges[1:], d_hist)],
                       "missing": int(d1.isna().sum()), "median": float(d1.median())},
        "diameter_2": {"histogram": [{"bin": f"{a}-{b - 1 if b == 101 else b} mm", "count": int(c)}
                                     for a, b, c in zip(d_edges[:-1], d_edges[1:], d2_hist)],
                       "missing": int(d2.isna().sum()), "median": float(d2.median())},
        "clinical_yes_no": [{"key": c, "label": BINARY_LABELS[c],
                             **{lab: int((df[c].map(_tri) == lab).sum()) for lab in (YES, NO, UNKNOWN)}}
                            for c in BINARY_COLS],
    }


def _missing_block(df: pd.DataFrame) -> Dict[str, Any]:
    """Columns whose missing cells occur in exactly the same rows (a block-wise missing pattern)."""
    cols = [c for c in df.columns if df[c].isna().any()]
    if not cols:
        return {"columns": [], "rows": 0, "percent": 0.0}
    anchor = max(cols, key=lambda c: [df[x].isna().equals(df[c].isna()) for x in cols].count(True))
    block = [c for c in cols if df[c].isna().equals(df[anchor].isna())]
    rows = int(df[anchor].isna().sum())
    return {"columns": block, "rows": rows, "percent": _pct(rows, len(df)),
            "unk_columns": [c for c in df.columns if df[c].dtype != bool
                            and (df[c].astype(str).str.strip().str.upper() == "UNK").any()]}


@lru_cache(maxsize=1)
def quality() -> Dict[str, Any]:
    df, audit = _meta(), _json(AUDIT)
    n = len(df)
    missing = []
    for c in df.columns:
        na = int(df[c].isna().sum())
        unk = int((df[c].astype(str).str.strip().str.upper() == "UNK").sum()) if df[c].dtype != bool else 0
        missing.append({"column": c, "missing": na, "missing_percent": _pct(na, n), "unk": unk,
                        "unk_percent": _pct(unk, n), "model_input": c in MODEL_INPUTS})
    per_patient = df.groupby("patient_id").size().value_counts().sort_index()
    ids, ic = audit["identifiers"], audit["image_correspondence"]
    dup = ic["duplicate_group_summary"]
    complete_rows = int(df[[c for c in MODEL_INPUTS if c in df.columns]].isna().any(axis=1).eq(False).sum())
    return {
        "missing_by_column": missing,
        "rows_with_all_model_inputs": complete_rows,
        "rows_with_all_model_inputs_percent": _pct(complete_rows, n),
        "missing_block": _missing_block(df),
        "duplicates": {"duplicate_full_rows": ids["duplicate_full_rows"], "duplicate_img_id_rows": ids["duplicate_img_id_rows"],
                       "byte_identical_image_groups": dup["duplicate_group_count"],
                       "byte_identical_image_files": dup["duplicate_file_count"],
                       "groups_with_label_conflict": dup["groups_with_label_conflict"],
                       "groups_crossing_split": dup["groups_cross_split"], "note": dup["note"]},
        "images": {"metadata_records": ic["metadata_records"], "resolved_image_paths": ic["resolved_image_paths"],
                   "missing_image_paths": ic["missing_image_paths"], "extensions": ic["image_extension_counts"],
                   "verified_by": "Audit du jeu de données (dataset_audit_summary.json) : chaque img_id correspond à un fichier ; "
                                  "le nombre de fichiers et leur taille totale concordent avec le manifeste."},
        "records_per_patient": [{"images": int(k), "patients": int(v)} for k, v in per_patient.items()],
        "patients": int(df["patient_id"].nunique()),
    }


@lru_cache(maxsize=1)
def structure() -> Dict[str, Any]:
    """One row per metadata.csv column: French description, role and type (Phase 1 audit), completeness."""
    df = _meta()
    n = len(df)
    with open(INVENTORY, encoding="utf-8") as f:
        inv = {r["column"]: r for r in csv.DictReader(f)}
    rows = []
    for c in df.columns:
        na = int(df[c].isna().sum())
        unk = int((df[c].astype(str).str.strip().str.upper() == "UNK").sum()) if df[c].dtype != bool else 0
        meta = inv.get(c, {})
        rows.append({"column": c, "description": COLUMN_FR.get(c, "Non disponible"),
                     "role": ROLE_FR.get(meta.get("role", ""), "Non disponible"),
                     "type": TYPE_FR.get(meta.get("type", ""), "Non disponible"), "pandas_dtype": str(df[c].dtype),
                     "unique_values": int(df[c].nunique(dropna=True)), "missing": na, "unk": unk,
                     "complete_percent": _pct(n - na - unk, n)})
    filled = int(df.size - df.isna().sum().sum())
    return {"rows": rows, "n_rows": n, "n_columns": int(df.shape[1]), "completeness_percent": _pct(filled, int(df.size)),
            "source": "metadata.csv ; rôles et types : improvement_study/results/feature_type_inventory.csv"}


# --------------------------------------------------------------------- model results (validation only)
def _seed_metrics(seed: int) -> Dict[str, Any]:
    return _json(FUSION_DIR / f"seed_{seed}" / "metrics.json")["final_epoch"]["metrics"]


@lru_cache(maxsize=1)
def model_metrics() -> Dict[str, Any]:
    s = _json(FUSION_DIR / "batch_summary.json")
    refs = s["references_same_validation_features"]
    names = {"image_branch head only": ("Image seule", "A-IMG", "models/image_branch.pt"),
             "tabular_encoder head only": ("Données cliniques seules", "A-TAB-NN", "models/tabular_encoder.pt"),
             "existing_fusion_head (models/fusion_image_tabular.pt)": ("Fusion existante", "A-FUSION", "models/fusion_image_tabular.pt")}
    rows = []
    for key, (label, code, path) in names.items():
        r = refs[key]
        rows.append({"model": label, "code": code, "artifact": path, "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
                     "balanced_accuracy": r["balanced_accuracy"], "ece": r["ece"], "nll": r["nll"], "sd": None, "n_seeds": 1})
    agg = s["aggregate"]
    seed42 = next(p for p in s["per_seed"] if p["seed"] == APP_SEED)
    rows.append({"model": "Nouvelle fusion (5 graines)", "code": "F-IMGTAB-NEWHEAD", "artifact": "Têtes de fusion de la phase 4, graines 42 à 46",
                 **{k: agg[k]["mean"] for k in ("accuracy", "macro_f1", "balanced_accuracy", "ece", "nll")},
                 "sd": {k: agg[k]["sd"] for k in ("accuracy", "macro_f1", "balanced_accuracy", "ece", "nll")},
                 "n_seeds": s["n_fits"], "highlight": True})
    rows.append({"model": f"Nouvelle fusion, graine {APP_SEED} (utilisée par l'application)", "code": f"F-IMGTAB-NEWHEAD seed {APP_SEED}",
                 "artifact": seed42["checkpoint"]["path"],
                 **{k: seed42[k] for k in ("accuracy", "macro_f1", "balanced_accuracy", "ece", "nll")}, "sd": None, "n_seeds": 1})
    return {"split": "validation", "n_validation": 787, "models": rows,
            "per_seed": [{k: p[k] for k in ("seed", "accuracy", "macro_f1", "balanced_accuracy", "ece", "nll")} for p in s["per_seed"]],
            "source": "experiments/architecture_a/improvement_study/results/phase4/F_fusion/F-IMGTAB-NEWHEAD/batch_summary.json",
            "note": ("Résultats de validation (787 enregistrements de patients non utilisés pour l'entraînement). L'ensemble de "
                     "validation a aussi servi à prendre des décisions de modélisation lors des phases précédentes : ces valeurs "
                     "sont donc optimistes et ne constituent PAS un résultat de test indépendant. Les modèles de référence ont été "
                     "recalculés sur les mêmes caractéristiques de validation et reproduisent exactement les résultats enregistrés.")}


@lru_cache(maxsize=1)
def per_class_metrics() -> Dict[str, Any]:
    seeds = [p["seed"] for p in _json(FUSION_DIR / "batch_summary.json")["per_seed"]]
    all_pc = {sd: {r["class"]: r for r in _seed_metrics(sd)["per_class"]} for sd in seeds}
    rows = []
    for c in CLASSES:
        r = all_pc[APP_SEED][c]
        row = {"code": c, "precision": r["precision"], "recall": r["recall"], "f1": r["f1"], "support": r["support"]}
        for m in ("precision", "recall", "f1"):
            v = np.array([all_pc[sd][c][m] for sd in seeds])
            row[f"{m}_mean"], row[f"{m}_sd"] = float(v.mean()), float(v.std(ddof=1))
        rows.append(row)
    return {"split": "validation", "model": f"Nouvelle fusion (F-IMGTAB-NEWHEAD), graine {APP_SEED}", "seeds_for_mean": seeds, "classes": rows}


@lru_cache(maxsize=1)
def confusion_matrix() -> Dict[str, Any]:
    """Rebuilt from the saved per-record validation predictions and cross-checked with metrics.json."""
    idx = {c: i for i, c in enumerate(CLASSES)}
    cm = np.zeros((6, 6), dtype=int)
    with open(FUSION_DIR / f"seed_{APP_SEED}" / "predictions_val.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if {r["split"] for r in rows} != {"validation"}:
        raise RuntimeError("saved predictions are not validation-only")
    for r in rows:
        cm[idx[r["true_label"]], idx[r["pred_label"]]] += 1
    saved = np.array(_seed_metrics(APP_SEED)["confusion_matrix"])
    return {"split": "validation", "model": f"Nouvelle fusion (F-IMGTAB-NEWHEAD), graine {APP_SEED}", "labels": CLASSES, "matrix": cm.tolist(),
            "n": int(cm.sum()), "correct": int(np.trace(cm)), "matches_saved_metrics": bool(np.array_equal(cm, saved)),
            "source": f"experiments/architecture_a/improvement_study/results/phase4/F_fusion/F-IMGTAB-NEWHEAD/seed_{APP_SEED}/predictions_val.csv"}
