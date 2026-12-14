"""Technical report (page « Rapport technique ») built from the real project artifacts.

Everything numeric is read from saved files; nothing is trained, nothing is evaluated, and the test split is
never read. Statuses (executed / designed only) are derived from the presence of saved results on disk,
cross-checked with the Phase 4 design matrix, so a planned experiment can never be shown as trained.

Sources (read-only):
* models/*.pt / *.pkl state dicts (parameter counts and layer shapes only)
* experiments/architecture_a/results/validation_metrics.json       existing Architecture A models (validation)
* results/metrics.json                                              original project experiments (validation part only)
* improvement_study/results/phase3*/                                Phase 3 gate, P0 v2 verification, corrected matrix
* improvement_study/results/phase4/                                 Phase 4 tabular study, D0-REPRO, F-IMGTAB-NEWHEAD
* improvement_study/results/phase4_design/experiment_matrix.json    designed experiments
* improvement_study/configs/phase3_experiment_plan.json             Phase 3 secondary experiments (designed)
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT / "experiments" / "architecture_a"
STUDY = ARCH / "improvement_study"
RES = STUDY / "results"
P4 = RES / "phase4"
CLASSES = ["ACK", "BCC", "MEL", "NEV", "SEK", "SCC"]
NA = "Non disponible"
APP_SEED = 42

VALIDATION_NOTE = ("Toutes les métriques affichées sont des résultats de VALIDATION (787 enregistrements ; 514 pour la "
                   "population réduite P4). La validation a servi à la sélection des modèles : ces valeurs sont optimistes. "
                   "Aucune métrique de test n'est affichée ; la partie test a déjà été observée lors de phases antérieures "
                   "et ne constitue pas un ensemble de test intact.")


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


# ----------------------------------------------------------------------------- metric helpers
def _stat(values: List[float]) -> Dict[str, Any]:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None, "n": int(len(v))}


def _per_class_from_runs(runs: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """runs: one list of {class, precision, recall, f1, support} per seed -> mean / SD per class."""
    out = []
    for c in CLASSES:
        rows = [next(r for r in run if r["class"] == c) for run in runs]
        item = {"code": c, "support": int(rows[0]["support"])}
        for m in ("precision", "recall", "f1"):
            s = _stat([r[m] for r in rows])
            item[m], item[f"{m}_sd"] = s["mean"], s["sd"]
        out.append(item)
    return out


def _from_metric_dicts(ms: List[Dict[str, Any]], cm_label: str) -> Dict[str, Any]:
    """ms: list of saved per-run metric dicts (keys accuracy, balanced_accuracy, macro_f1, per_class, confusion_matrix)."""
    cm = np.sum([np.asarray(m["confusion_matrix"]) for m in ms], axis=0)
    return {
        "accuracy": _stat([m["accuracy"] for m in ms]),
        "macro_f1": _stat([m["macro_f1"] for m in ms]),
        "balanced_accuracy": _stat([m["balanced_accuracy"] for m in ms]),
        "per_class": _per_class_from_runs([m["per_class"] for m in ms]),
        "confusion": {"matrix": cm.tolist(), "label": cm_label if len(ms) > 1 else "exécution unique"},
        "n_runs": len(ms),
    }


def _single(acc: float, f1: float, bal: float, per_class: Dict[str, Dict[str, float]], cm, bal_note: str = "") -> Dict[str, Any]:
    pcs = [{"code": c, "precision": per_class[c]["precision"], "recall": per_class[c]["recall"],
            "f1": per_class[c].get("f1", per_class[c].get("f1-score")), "support": int(per_class[c]["support"]),
            "precision_sd": None, "recall_sd": None, "f1_sd": None} for c in CLASSES]
    return {"accuracy": _stat([acc]), "macro_f1": _stat([f1]), "balanced_accuracy": _stat([bal]), "per_class": pcs,
            "confusion": {"matrix": cm, "label": "exécution unique"}, "n_runs": 1, "balanced_accuracy_note": bal_note}


# ----------------------------------------------------------------------------- parameter counts
@lru_cache(maxsize=None)
def _state(path: str) -> Dict[str, Any]:
    import torch
    sd = torch.load(ROOT / path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    return {k: tuple(v.shape) for k, v in sd.items() if hasattr(v, "shape")}


def _n_params(path: str, prefix: Optional[str] = None, exclude_buffers: bool = True) -> Optional[int]:
    try:
        shapes = _state(path)
    except Exception:
        return None
    total = 0
    for k, shp in shapes.items():
        if prefix and not k.startswith(prefix):
            continue
        if exclude_buffers and (k.endswith("running_mean") or k.endswith("running_var") or k.endswith("num_batches_tracked")):
            continue
        total += int(np.prod(shp)) if shp else 1
    return total


def _image_params(path: str = "models/image_branch.pt") -> Dict[str, Optional[int]]:
    """Parameters used at inference (backbone.features + head) vs the unused torchvision ImageNet classifier."""
    feats, head = _n_params(path, "backbone.features"), _n_params(path, "head")
    return {"used": (feats or 0) + (head or 0) if feats is not None else None,
            "unused_classifier": _n_params(path, "backbone.classifier")}


IMG_PARAM_NOTE = ("Paramètres utilisés (couches « features » + tête). Le fichier contient aussi la tête de classification "
                  "ImageNet d'origine de torchvision ({n} paramètres), jamais utilisée par forward_features ; poids "
                  "BatchNorm inclus, statistiques courantes exclues.")


def _shape(path: str, key: str) -> Optional[List[int]]:
    try:
        s = _state(path).get(key)
    except Exception:
        return None
    return list(s) if s is not None else None


# ----------------------------------------------------------------------------- inventory
def _existing_models() -> List[Dict[str, Any]]:
    vm = _json(ARCH / "results" / "validation_metrics.json")["models"]

    def metrics(code: str) -> Dict[str, Any]:
        m = vm[code]
        pc = m["per_class"]
        bal = float(np.mean([pc[c]["recall"] for c in CLASSES]))
        return _single(m["accuracy"], m["macro_f1"], bal, pc, m["confusion_matrix"],
                       "Exactitude équilibrée = moyenne des rappels par classe enregistrés.")

    ip = _image_params()
    img_p = ip["used"]
    tab_p = _n_params("models/tabular_encoder.pt")
    fus_p = _n_params("models/fusion_image_tabular.pt")
    rf_src = "experiments/architecture_a/results/validation_metrics.json"
    return [
        {"id": "A-IMG", "name": "Branche image (MobileNetV3-Small)", "category": "existing",
         "architecture": "MobileNetV3-Small (features) → pooling moyen adaptatif → plongement 576-D → Linear(576, 6)",
         "modality": "Image", "dims": "Entrée 3×224×224 → plongement 576 → 6 classes", "params": img_p,
         "params_note": IMG_PARAM_NOTE.format(n=f"{ip['unused_classifier']:,}".replace(",", " ")),
         "training": "Entraîné dans le projet initial (src/train.py::train_image_branch), à partir des poids ImageNet",
         "evaluation": "Évalué en validation (inférence seule, phase 2)", "checkpoint": "models/image_branch.pt",
         "runs": "1 entraînement (graine PyTorch non fixée dans src/train.py)", "metrics": metrics("A-IMG"),
         "role": ("Extrait de la photo un résumé numérique de 576 valeurs. Il est utilisé gelé dans la fusion ; seul, il "
                  "est le modèle le plus faible."), "source": rf_src},
        {"id": "A-TAB-NN", "name": "Branche tabulaire (TabularEncoder)", "category": "existing",
         "architecture": "Linear(33, 32) → ReLU → Dropout(0,2) → Linear(32, 64) ; tête Linear(64, 6)",
         "modality": "Tabulaire", "dims": "19 champs bruts → 33 caractéristiques encodées → plongement 64 → 6 classes",
         "params": tab_p, "training": "Entraîné dans le projet initial (src/train.py, 25 époques)",
         "evaluation": "Évalué en validation", "checkpoint": "models/tabular_encoder.pt",
         "runs": "1 entraînement", "metrics": metrics("A-TAB-NN"),
         "role": ("Transforme les données cliniques en un résumé de 64 valeurs, utilisé gelé dans la fusion. "
                  "Seul, c'est le modèle le mieux calibré."), "source": rf_src},
        {"id": "A-TAB-RF", "name": "Forêt aléatoire tabulaire (référence historique)", "category": "existing",
         "architecture": "RandomForestClassifier, 300 arbres, max_features = sqrt", "modality": "Tabulaire",
         "dims": "33 caractéristiques encodées → 6 classes", "params": None,
         "training": "Entraîné dans le projet initial (src/train.py, random_state = 42)", "evaluation": "Évalué en validation",
         "checkpoint": "models/tabular_rf.pkl", "runs": "1 entraînement", "metrics": metrics("A-TAB-RF"),
         "role": ("Modèle de référence classique sur les données cliniques ; il ne fait pas partie de la fusion. "
                  "Nombre de paramètres : non applicable (modèle à base d'arbres)."), "source": rf_src},
        {"id": "A-FUSION", "name": "Fusion image + tabulaire existante", "category": "existing",
         "architecture": "Concaténation [576 image | 64 tabulaire] = 640 → Dropout(0,25) → Linear(640, 6)",
         "modality": "Image + Tabulaire", "dims": "640 → 6", "params": fus_p,
         "training": "Tête entraînée dans le projet initial sur les plongements gelés (src/train.py::train_fusion)",
         "evaluation": "Évalué en validation", "checkpoint": "models/fusion_image_tabular.pt", "runs": "1 entraînement",
         "metrics": metrics("A-FUSION"),
         "role": ("Ancienne tête de fusion. Elle reste utilisée par l'application Streamlit d'origine (app_arch_a.py), "
                  "mais pas par cette application."), "source": rf_src},
    ]


def _original_text_models() -> List[Dict[str, Any]]:
    ex = _json(ROOT / "results" / "metrics.json")["experiments"]

    def metrics(key: str) -> Dict[str, Any]:
        e = ex[key]
        cr = e["classification_report"]
        pc = {c: cr[str(i)] for i, c in enumerate(CLASSES)}
        return _single(e["accuracy"], e["macro_f1"], float(cr["macro avg"]["recall"]), pc, e["confusion_matrix"],
                       "Exactitude équilibrée = rappel macro enregistré (classification_report).")

    note = ("La « modalité texte » du projet initial n'est pas un compte rendu clinique indépendant : c'est une "
            "réécriture en phrases des 19 mêmes champs cliniques (rapport de diagnostic du projet).")
    specs = [
        ("TXT-LR", "text", "Texte seul (TF-IDF + régression logistique)", "Texte (métadonnées réécrites)",
         "TfidfVectorizer (1-2 grammes, 1500 termes max., sublinear_tf) → LogisticRegression (C = 1, max_iter = 3000)",
         "models/text_vectorizer.pkl, models/text_lr.pkl", None, "Vocabulaire TF-IDF → 6 classes"),
        ("FUS-IMG-TXT", "image+text", "Fusion image + texte", "Image + Texte",
         "Concaténation [576 image | 64 texte] → Dropout(0,25) → Linear", "models/fusion_image_text.pt",
         "models/fusion_image_text.pt", "640 → 6"),
        ("FUS-TAB-TXT", "tabular+text", "Fusion tabulaire + texte", "Tabulaire + Texte",
         "Concaténation [64 tabulaire | 64 texte] → Dropout(0,25) → Linear", "models/fusion_tabular_text.pt",
         "models/fusion_tabular_text.pt", "128 → 6"),
        ("FUS-IMG-TAB-TXT", "image+tabular+text", "Fusion image + tabulaire + texte", "Image + Tabulaire + Texte",
         "Concaténation [576 | 64 | 64] → Dropout(0,25) → Linear", "models/fusion_image_tabular_text.pt",
         "models/fusion_image_tabular_text.pt", "704 → 6"),
    ]
    out = []
    for mid, key, name, modality, arch, ckpt, param_path, dims in specs:
        params = _n_params(param_path) if param_path else None
        out.append({"id": mid, "name": name, "category": "original_other", "architecture": arch, "modality": modality,
                    "dims": dims, "params": params, "training": "Entraîné dans le projet initial (src/train.py)",
                    "evaluation": "Évalué en validation dans le projet initial", "checkpoint": ckpt, "runs": "1 entraînement",
                    "metrics": metrics(key), "role": note + " Ce modèle ne fait pas partie de l'Architecture A.",
                    "source": "results/metrics.json (partie validation uniquement)"})
    te = _n_params("models/text_encoder.pt")
    out.append({"id": "TXT-ENC", "name": "Encodeur de texte (TextEncoder)", "category": "original_other",
                "architecture": "Linear(vocabulaire TF-IDF, 64) ; tête Linear(64, 6)", "modality": "Texte (métadonnées réécrites)",
                "dims": f"{(_shape('models/text_encoder.pt', 'proj.weight') or [None, NA])[1]} termes → 64", "params": te,
                "training": "Entraîné dans le projet initial (15 époques)", "evaluation": "Pas de métrique propre enregistrée",
                "checkpoint": "models/text_encoder.pt", "runs": "1 entraînement", "metrics": None,
                "role": note + " Il fournit le plongement texte (64-D) des fusions avec texte.",
                "source": "src/models.py, src/train.py"})
    return out


def _phase3_entries() -> List[Dict[str, Any]]:
    out = []
    for model, label in (("rf", "A-TAB-RF"), ("mlp", "A-TAB-MLP")):
        g = _json(RES / "phase3" / f"gate_p0_{model}_metrics.json")
        out.append({"id": f"GATE-P0-{model.upper()}", "name": f"Porte de reproductibilité P0 ({label})", "category": "variant",
                    "phase": "Phase 3", "architecture": _model_arch(label), "modality": "Tabulaire",
                    "dims": "33 caractéristiques (P0)", "params": _mlp_params(33) if model == "mlp" else None,
                    "training": "Réentraîné (graine 42)", "evaluation": "Évalué en validation", "checkpoint": "Aucun (non sauvegardé)",
                    "runs": "1 exécution, graine 42", "metrics": _from_metric_dicts([g], ""),
                    "role": ("Vérifie que le prétraitement et l'entraînement d'origine sont reproduits à l'identique avant toute "
                             "expérience (macro-F1 RF identique à la référence, écart 0)."),
                    "source": _rel(RES / "phase3" / f"gate_p0_{model}_metrics.json")})
    out.append({"id": "P3-MATRIX-V1", "name": "Matrice de prétraitement phase 3 — première version", "category": "invalidated",
                "phase": "Phase 3", "architecture": "A-TAB-RF et A-TAB-MLP", "modality": "Tabulaire", "dims": NA, "params": None,
                "training": "Exécutée puis INVALIDÉE", "evaluation": "Résultats non utilisés", "checkpoint": "Aucun",
                "runs": "Cellules P1 à P4 invalidées", "metrics": None,
                "role": ("Un défaut d'ordre des caractéristiques dans le constructeur de prétraitement (P1 à P4) rendait la "
                         "comparaison non contrôlée. Les résultats ont été invalidés et ne sont pas affichés."),
                "source": _rel(RES / "phase3" / "INVALIDATION_NOTICE.json")})
    for model, label in (("rf", "A-TAB-RF"), ("mlp", "A-TAB-MLP")):
        d = _json(RES / "phase3_p0_v2_verification" / f"p0_{model}_metrics.json")
        out.append({"id": f"P0-V2-{model.upper()}", "name": f"Vérification P0 avec le prétraitement corrigé ({label})",
                    "category": "variant", "phase": "Phase 3", "architecture": _model_arch(label), "modality": "Tabulaire",
                    "dims": "33 caractéristiques (P0)", "params": _mlp_params(33) if model == "mlp" else None,
                    "training": "Réentraîné (graine 42)", "evaluation": "Évalué en validation", "checkpoint": "Aucun (non sauvegardé)",
                    "runs": "1 exécution, graine 42", "metrics": _from_metric_dicts([d["metrics"]], ""),
                    "role": "Confirme que le prétraitement corrigé (v2) reproduit exactement P0 avant de relancer la matrice.",
                    "source": _rel(RES / "phase3_p0_v2_verification" / f"p0_{model}_metrics.json")})
    cells = {
        "P3-FULL-P0": ("P0 — prétraitement de référence", "Population complète"),
        "P3-FULL-P1": ("P1 — P0 + indicateur du bloc de 804 valeurs manquantes", "Population complète ; risque de raccourci lié au circuit de prise en charge"),
        "P3-FULL-P2": ("P2 — symptômes « UNK » codés comme catégorie à part", "Population complète"),
        "P3-FULL-P3": ("P3 — P0 + indicateur de bloc + 6 indicateurs « UNK »", "Population complète ; risque de raccourci lié au circuit de prise en charge"),
        "P3-CC-P4": ("P4 — P0 sur une population réduite sans les 804 lignes du bloc manquant", "Population réduite (514 en validation) : non comparable directement"),
    }
    base = RES / "phase3_primary_corrected"
    for cell, (desc, pop) in cells.items():
        for label in ("A-TAB-RF", "A-TAB-MLP"):
            recs = [_json(base / cell / label / f"seed_{s}" / "metrics.json") for s in (42, 43, 44)]
            runs = [r["metrics"] for r in recs]
            nfeat = recs[0]["feature_count"]
            out.append({"id": f"{cell}__{label}", "name": f"{cell} · {label}", "category": "variant", "phase": "Phase 3",
                        "architecture": _model_arch(label), "modality": "Tabulaire", "dims": f"{nfeat} caractéristiques encodées",
                        "params": _mlp_params(nfeat) if label == "A-TAB-MLP" else None, "training": "Réentraîné, 3 graines", "evaluation": "Évalué en validation",
                        "checkpoint": "Aucun (non sauvegardé)", "runs": "3 exécutions, graines 42, 43, 44",
                        "metrics": _from_metric_dicts(runs, "somme sur 3 graines"),
                        "role": f"Étude de sensibilité au prétraitement : {desc}. {pop}.",
                        "source": _rel(base / cell / label)})
    return out


def _mlp_params(n_in: int) -> int:
    """Parameter count of src.models.TabularEncoder(n_in): Linear(n_in,32) + Linear(32,64) + head Linear(64,6)."""
    return (n_in * 32 + 32) + (32 * 64 + 64) + (64 * 6 + 6)


def _model_arch(label: str) -> str:
    return ("TabularEncoder 33 → 32 → 64 → 6 (ReLU, Dropout 0,2), Adam, 25 époques" if label == "A-TAB-MLP"
            else "RandomForestClassifier, 300 arbres")


PHASE4_TAB = {
    "P4T-BASE-RF": ("baseline", "Référence RF (sans pondération)"),
    "P4T-BASE-MLP": ("baseline", "Référence MLP (entropie croisée non pondérée)"),
    "A-RF-BAL": ("A_class_weights", "RF avec class_weight = 'balanced'"),
    "A-RF-BSUB": ("A_class_weights", "RF avec class_weight = 'balanced_subsample'"),
    "A-MLP-WCE-INV": ("A_class_weights", "MLP, entropie croisée pondérée par l'inverse des fréquences"),
    "A-MLP-WCE-EN": ("A_class_weights", "MLP, entropie croisée pondérée par le « nombre effectif » (β = 0,99)"),
    "B-MLP-FL-G1": ("B_focal_loss", "MLP, focal loss γ = 1 (sans α)"),
    "B-MLP-FL-G2": ("B_focal_loss", "MLP, focal loss γ = 2 (sans α)"),
    "C-RF-ROS": ("C_oversampling", "RF, suréchantillonnage aléatoire des lignes d'entraînement"),
    "C-MLP-ROS": ("C_oversampling", "MLP, suréchantillonnage aléatoire des lignes d'entraînement"),
}


def _phase4_tab_entries() -> List[Dict[str, Any]]:
    out = []
    for eid, (ws, desc) in PHASE4_TAB.items():
        d = P4 / ws / eid
        seeds = sorted(int(p.name.split("_")[1]) for p in d.glob("seed_*") if (p / "metrics.json").exists())
        runs = [_json(d / f"seed_{s}" / "metrics.json")["metrics"] for s in seeds]
        label = "A-TAB-MLP" if "MLP" in eid else "A-TAB-RF"
        out.append({"id": eid, "name": eid, "category": "variant", "phase": "Phase 4 (tabulaire)",
                    "architecture": _model_arch(label), "modality": "Tabulaire", "dims": "33 caractéristiques (P0)",
                    "params": _mlp_params(33) if label == "A-TAB-MLP" else None, "training": f"Réentraîné, {len(seeds)} graines", "evaluation": "Évalué en validation",
                    "checkpoint": "Aucun (l'étude tabulaire n'a pas sauvegardé de modèles)",
                    "runs": f"{len(seeds)} exécutions, graines {', '.join(map(str, seeds))}",
                    "metrics": _from_metric_dicts(runs, f"somme sur {len(seeds)} graines"),
                    "role": f"Gestion du déséquilibre des classes : {desc}.", "source": _rel(d), "seeds": seeds})
    return out


def _d0_entry() -> Dict[str, Any]:
    d = P4 / "D_image" / "D0-REPRO"
    seeds = sorted(int(p.name.split("_")[1]) for p in d.glob("seed_*") if (p / "metrics.json").exists())
    recs = [_json(d / f"seed_{s}" / "metrics.json") for s in seeds]
    runs = [r["final_epoch"]["metrics"] for r in recs]
    return {"id": "D0-REPRO", "name": "D0-REPRO — réexécution de la recette image d'origine", "category": "new",
            "phase": "Phase 4 (image)", "architecture": "MobileNetV3-Small → 576 → Linear(576, 6), fine-tuning complet depuis ImageNet",
            "modality": "Image", "dims": "3×224×224 → 576 → 6", "params": _image_params()["used"],
            "params_note": "Même architecture que models/image_branch.pt (paramètres utilisés à l'inférence).",
            "training": f"Nouvellement entraîné, {len(seeds)} graines (dernière époque retenue)", "evaluation": "Évalué en validation",
            "checkpoint": ", ".join(r["checkpoints"]["last"]["path"] for r in recs),
            "runs": f"{len(seeds)} exécutions, graines {', '.join(map(str, seeds))}",
            "metrics": _from_metric_dicts(runs, f"somme sur {len(seeds)} graines"),
            "role": ("Mesure la variabilité de la recette d'origine selon la graine. Ses résultats sont distincts de ceux du "
                     "point de contrôle image existant ; il n'a pas remplacé models/image_branch.pt et aucune fusion n'a été "
                     "entraînée dessus."), "source": _rel(d), "seeds": seeds}


def _fusion_entry() -> Dict[str, Any]:
    d = P4 / "F_fusion" / "F-IMGTAB-NEWHEAD"
    s = _json(d / "batch_summary.json")
    seeds = [p["seed"] for p in s["per_seed"]]
    runs = [_json(d / f"seed_{sd}" / "metrics.json")["final_epoch"]["metrics"] for sd in seeds]
    ck = next(p for p in s["per_seed"] if p["seed"] == APP_SEED)["checkpoint"]["path"]
    return {"id": "F-IMGTAB-NEWHEAD", "name": "Nouvelle tête de fusion (F-IMGTAB-NEWHEAD)", "category": "new",
            "phase": "Phase 4 (fusion)", "architecture": "Dropout(0,25) → Linear(640, 6) sur les branches image et tabulaire gelées",
            "modality": "Image + Tabulaire", "dims": "576 + 64 = 640 → 6", "params": _n_params(ck),
            "training": f"Nouvellement entraîné, {len(seeds)} graines (tête seule, branches gelées)", "evaluation": "Évalué en validation",
            "checkpoint": f"{len(seeds)} fichiers fusion_head.pt ; celui de l'application : {ck}",
            "runs": f"{len(seeds)} exécutions, graines {', '.join(map(str, seeds))}",
            "metrics": _from_metric_dicts(runs, f"somme sur {len(seeds)} graines"),
            "role": ("Réentraînement reproductible et entièrement tracé de la tête de fusion. La graine 42, fixée à l'avance "
                     "(et non choisie selon le score), est le modèle utilisé par la page Prédiction."),
            "source": _rel(d), "seeds": seeds, "selected_seed": APP_SEED, "app_checkpoint": ck}


DESIGNED_FR = {
    "A-MLP-WCE-SQRT": "MLP, pondération par la racine carrée de l'inverse des fréquences (variante plus douce).",
    "B-MLP-FL-G2-AEN": "MLP, focal loss γ = 2 avec α = poids du « nombre effectif ».",
    "D-FT-HEAD": "Image : réseau ImageNet gelé, seule la tête linéaire est entraînée.",
    "D-FT-PARTIAL": "Image : fine-tuning partiel (4 derniers blocs), faible taux d'apprentissage, weight decay, early stopping.",
    "D-AUG-GEOM": "Image : augmentation géométrique prudente pendant l'entraînement.",
    "D-IMB-WCE": "Image : entropie croisée pondérée (nombre effectif) pour améliorer le rappel MEL/SCC.",
    "D-FT-FULL": "Image : fine-tuning complet avec la recette régularisée.",
    "D-AUG-GEOMCOLOR": "Image : augmentation géométrique + légère variation de luminosité/contraste/saturation.",
    "D-IMB-SAMPLER": "Image : échantillonnage équilibré des classes (WeightedRandomSampler).",
    "D-COMBO": "Image : combinaison des meilleures options (optionnel).",
}


def _designed_entries() -> List[Dict[str, Any]]:
    m = _json(RES / "phase4_design" / "experiment_matrix.json")
    out = []
    for e in m["experiments"]:
        if (P4 / e["workstream"] / e["id"]).exists():
            continue
        out.append({"id": e["id"], "name": e["id"], "category": "designed", "phase": "Phase 4 (conception)",
                    "architecture": "Branche image MobileNetV3-Small" if e["branch"] == "image" else _model_arch(e["model"]),
                    "modality": "Image" if e["branch"] == "image" else "Tabulaire", "dims": NA, "params": None,
                    "training": "NON EXÉCUTÉ — conçu uniquement", "evaluation": "Aucun résultat", "checkpoint": "Aucun",
                    "runs": f"Prévu : {len(e.get('seeds', []))} graines ({e['tier']})", "metrics": None,
                    "role": DESIGNED_FR.get(e["id"], NA), "tier": e["tier"],
                    "designed_hyperparameters": e.get("hyperparameters"),
                    "source": "improvement_study/results/phase4_design/experiment_matrix.json"})
    plan = _json(STUDY / "configs" / "phase3_experiment_plan.json")
    for e in plan["experiment_matrix"].get("secondary", []):
        out.append({"id": e["id"], "name": e["id"], "category": "designed", "phase": "Phase 3 (conception)",
                    "architecture": "A-TAB-RF et A-TAB-MLP", "modality": "Tabulaire", "dims": NA, "params": None,
                    "training": "NON EXÉCUTÉ — expérience secondaire conçue uniquement", "evaluation": "Aucun résultat",
                    "checkpoint": "Aucun", "runs": "Prévu : 3 graines", "metrics": None,
                    "role": ("Variante secondaire de sensibilité (indicateurs « UNK » sur population réduite, ou ajout des "
                             "origines des parents) ; jamais exécutée."), "tier": "secondary",
                    "source": "improvement_study/configs/phase3_experiment_plan.json"})
    out.append({"id": "FUSION-PROPOSAL", "name": "Proposition de fusion de la phase 4", "category": "designed",
                "phase": "Phase 4 (conception)", "architecture": NA, "modality": "Image + Tabulaire", "dims": NA, "params": None,
                "training": "NON EXÉCUTÉ — conception non approuvée pour exécution", "evaluation": "Aucun résultat",
                "checkpoint": "Aucun", "runs": "0", "metrics": None,
                "role": "Proposition décrite dans la conception de la phase 4 (section 9), hors matrice d'exécution.",
                "tier": "design",
                "source": "improvement_study/results/phase4_design/experiment_matrix.json (fusion_proposal)"})
    out.append({"id": "SMOTE-SMOTENC", "name": "SMOTE / SMOTENC", "category": "reviewed", "phase": "Phase 1 (recommandation)",
                "architecture": NA, "modality": "Tabulaire", "dims": NA, "params": None,
                "training": "EXAMINÉ, JAMAIS APPLIQUÉ", "evaluation": "Aucun résultat", "checkpoint": "Aucun", "runs": "0",
                "metrics": None,
                "role": ("Recommandation écrite sur les précautions d'un suréchantillonnage synthétique (variables binaires et "
                         "catégorielles, valeurs « UNK »). Aucune donnée synthétique n'a été générée."),
                "source": "improvement_study/reports/SMOTE_SMOTENC_RECOMMENDATION.md"})
    return out


@lru_cache(maxsize=1)
def inventory() -> List[Dict[str, Any]]:
    return (_existing_models() + [_fusion_entry(), _d0_entry()] + _phase4_tab_entries() + _phase3_entries()
            + _original_text_models() + _designed_entries())


# ----------------------------------------------------------------------------- architecture
def architecture() -> Dict[str, Any]:
    fck = _fusion_entry()["app_checkpoint"]
    fus_w = _shape(fck, "head.1.weight")
    tab1 = _shape("models/tabular_encoder.pt", "net.0.weight")
    tab2 = _shape("models/tabular_encoder.pt", "net.3.weight")
    img_head = _shape("models/image_branch.pt", "head.weight")
    return {
        "image_branch": {
            "input": "Photo RGB redimensionnée en 224×224 (interpolation bilinéaire), valeurs /255, normalisation moyenne/écart-type ImageNet",
            "encoder": "MobileNetV3-Small (torchvision, poids initiaux IMAGENET1K_V1) — partie « features »",
            "pooling": "Pooling moyen adaptatif → vecteur",
            "embedding_dim": img_head[1] if img_head else NA,
            "head": f"Linear({img_head[1]}, {img_head[0]})" if img_head else NA,
            "params": _image_params()["used"], "params_unused_classifier": _image_params()["unused_classifier"],
            "params_note": IMG_PARAM_NOTE.format(n=f"{_image_params()['unused_classifier']:,}".replace(",", " ")),
            "checkpoint": "models/image_branch.pt"},
        "tabular_branch": {
            "input": "19 champs cliniques (âge, 13 champs oui/non, 2 diamètres, phototype, sexe, région)",
            "preprocessing": ("Numériques et oui/non (17) : imputation par la médiane + standardisation ; sexe et région : "
                              "imputation par la modalité la plus fréquente + encodage one-hot (2 + 14). Ajusté sur "
                              "l'entraînement uniquement."),
            "encoded_dim": tab1[1] if tab1 else NA,
            "encoder": (f"Linear({tab1[1]}, {tab1[0]}) → ReLU → Dropout(0,2) → Linear({tab2[1]}, {tab2[0]})"
                        if tab1 and tab2 else NA),
            "embedding_dim": tab2[0] if tab2 else NA,
            "params": _n_params("models/tabular_encoder.pt"), "checkpoint": "models/tabular_encoder.pt",
            "preprocessor": "experiments/architecture_a/artifacts/preprocessor.pkl"},
        "fusion": {
            "input_dim": fus_w[1] if fus_w else NA,
            "head": f"Dropout(0,25) → Linear({fus_w[1]}, {fus_w[0]})" if fus_w else NA,
            "output": "6 scores (logits) → softmax → probabilités pour ACK, BCC, MEL, NEV, SEK, SCC",
            "params": _n_params(fck),
            "frozen_branches": True},
        "pipeline": [
            "La photo est redimensionnée et normalisée, puis passe dans MobileNetV3-Small → vecteur image de 576 valeurs.",
            "Les données cliniques passent par le prétraitement enregistré (preprocessor.pkl) → 33 valeurs, puis par l'encodeur tabulaire → vecteur de 64 valeurs.",
            "Les deux vecteurs sont concaténés (640 valeurs).",
            "La tête de fusion (une couche linéaire) calcule 6 scores ; la fonction softmax les transforme en probabilités.",
            "La classe ayant la probabilité la plus élevée est proposée ; aucune règle clinique supplémentaire n'est appliquée.",
        ],
    }


# ----------------------------------------------------------------------------- techniques
def _by_id() -> Dict[str, Dict[str, Any]]:
    return {e["id"]: e for e in inventory()}


def _delta(variant: str, base: str) -> Optional[Dict[str, float]]:
    e = _by_id()
    v, b = e.get(variant), e.get(base)
    if not v or not b or not v.get("metrics") or not b.get("metrics"):
        return None
    return {k: v["metrics"][k]["mean"] - b["metrics"][k]["mean"] for k in ("macro_f1", "balanced_accuracy", "accuracy")}


def techniques() -> List[Dict[str, Any]]:
    inv = _by_id()

    def status(ids: List[str]) -> str:
        cats = {inv[i]["category"] for i in ids if i in inv}
        if cats & {"existing", "new", "variant", "original_other"}:
            return "executed"
        if "reviewed" in cats:
            return "reviewed"
        return "designed"

    def res(pairs):
        out = []
        for v, b in pairs:
            d = _delta(v, b)
            if d:
                out.append({"variant": v, "baseline": b, **d})
        return out

    T = [
        {"name": "Transfert d'apprentissage (poids ImageNet pré-entraînés)", "used_by": ["A-IMG", "D0-REPRO"],
         "what": "Partir d'un réseau déjà entraîné sur des millions d'images générales (ImageNet) au lieu de poids aléatoires.",
         "why": "Le jeu de données ne compte que 758 images d'entraînement : réutiliser des motifs visuels déjà appris est indispensable.",
         "how": "ImageBranch(pretrained=True) charge MobileNet_V3_Small_Weights.IMAGENET1K_V1 (src/models.py)."},
        {"name": "Fine-tuning complet", "used_by": ["A-IMG", "D0-REPRO"],
         "what": "Tous les poids du réseau pré-entraîné sont réajustés sur les images de lésions.",
         "why": "Recette d'origine du projet ; D0-REPRO la réexécute pour mesurer sa variabilité.",
         "how": "Adam sur model.parameters(), lr 1e-3, lot de 8, 12 époques, dernière époque retenue, aucune couche gelée."},
        {"name": "Extraction de caractéristiques gelées + entraînement de la tête seule (fusion)", "used_by": ["A-FUSION", "F-IMGTAB-NEWHEAD"],
         "what": "Les branches image et tabulaire ne sont plus modifiées ; seule la petite couche finale de fusion apprend.",
         "why": "Combiner les deux modalités sans réentraîner les branches, avec très peu de paramètres à apprendre.",
         "how": "Plongements calculés une fois sous no_grad ; Adam sur les seuls paramètres de la tête, 15 époques."},
        {"name": "Entraînement de la tête seule pour l'image (D-FT-HEAD)", "used_by": ["D-FT-HEAD"],
         "what": "Geler tout MobileNetV3-Small et n'entraîner que la couche Linear(576, 6).",
         "why": "Hypothèse : moins de surapprentissage qu'un fine-tuning complet.", "how": "Conçu dans la matrice de la phase 4."},
        {"name": "Fine-tuning partiel", "used_by": ["D-FT-PARTIAL"],
         "what": "N'entraîner que les derniers blocs du réseau, avec un taux d'apprentissage plus faible pour le réseau de base.",
         "why": "Compromis entre adaptation au domaine et surapprentissage.",
         "how": "Conçu : AdamW, lr 1e-3 (tête) / 1e-4 (blocs 9 à 12), weight decay 1e-4, cosinus, early stopping (patience 6)."},
        {"name": "Augmentation de données géométrique (et couleur)", "used_by": ["D-AUG-GEOM", "D-AUG-GEOMCOLOR"],
         "what": "Créer des variantes des images d'entraînement (rotations, retournements, légères variations de couleur).",
         "why": "Réduire l'écart entre entraînement et validation.",
         "how": "Conçue uniquement. L'entraînement d'origine et D0-REPRO n'appliquent aucune augmentation (augmentation_applied_to = none)."},
        {"name": "Pondération des classes de la forêt aléatoire", "used_by": ["A-RF-BAL", "A-RF-BSUB"],
         "what": "Donner plus de poids aux classes rares lors de la construction des arbres.",
         "why": "Les classes MEL (52 cas) et SCC sont rares et mal reconnues.",
         "how": "class_weight = 'balanced' et 'balanced_subsample' (scikit-learn), 5 graines.",
         "results": res([("A-RF-BAL", "P4T-BASE-RF"), ("A-RF-BSUB", "P4T-BASE-RF")])},
        {"name": "Entropie croisée pondérée", "used_by": ["A-MLP-WCE-INV", "A-MLP-WCE-EN", "A-MLP-WCE-SQRT", "D-IMB-WCE"],
         "what": "Les erreurs sur les classes rares coûtent plus cher dans la fonction de perte.",
         "why": "Augmenter le rappel des classes minoritaires.",
         "how": ("Exécutée pour le MLP tabulaire : poids inverses des fréquences et « nombre effectif » (β = 0,99), calculés "
                 "sur l'entraînement. Variantes racine carrée (tabulaire) et image : conçues uniquement."),
         "results": res([("A-MLP-WCE-INV", "P4T-BASE-MLP"), ("A-MLP-WCE-EN", "P4T-BASE-MLP")])},
        {"name": "Focal loss", "used_by": ["B-MLP-FL-G1", "B-MLP-FL-G2", "B-MLP-FL-G2-AEN"],
         "what": "Perte qui réduit l'influence des exemples faciles et concentre l'apprentissage sur les cas difficiles.",
         "why": "Alternative à la pondération pour les classes difficiles.",
         "how": "Exécutée pour le MLP tabulaire avec γ = 1 et γ = 2 (sans α) ; la variante avec α est conçue uniquement.",
         "results": res([("B-MLP-FL-G1", "P4T-BASE-MLP"), ("B-MLP-FL-G2", "P4T-BASE-MLP")])},
        {"name": "Suréchantillonnage aléatoire (RandomOverSampler)", "used_by": ["C-RF-ROS", "C-MLP-ROS"],
         "what": "Dupliquer au hasard des lignes des classes minoritaires jusqu'à l'effectif de la classe majoritaire.",
         "why": "Rééquilibrer les classes sans créer de données synthétiques.",
         "how": ("Appliqué aux seules lignes d'entraînement après le prétraitement (758 → 1 662 lignes), équivalent NumPy de "
                 "RandomOverSampler(sampling_strategy='not majority')."),
         "results": res([("C-RF-ROS", "P4T-BASE-RF"), ("C-MLP-ROS", "P4T-BASE-MLP")])},
        {"name": "Échantillonnage équilibré (WeightedRandomSampler)", "used_by": ["D-IMB-SAMPLER"],
         "what": "Tirer plus souvent les images des classes rares pendant l'entraînement.", "why": "Alternative à la perte pondérée.",
         "how": "Conçu uniquement (branche image, expérience secondaire)."},
        {"name": "SMOTE / SMOTENC", "used_by": ["SMOTE-SMOTENC"],
         "what": "Créer des exemples synthétiques par interpolation entre voisins.",
         "why": "Envisagé pour le déséquilibre des classes.",
         "how": "Examiné dans une recommandation écrite ; jamais appliqué (variables binaires/catégorielles et valeurs « UNK »)."},
        {"name": "Dropout", "used_by": ["A-TAB-NN", "A-FUSION", "F-IMGTAB-NEWHEAD"],
         "what": "Pendant l'entraînement, une partie des neurones est désactivée au hasard pour limiter le surapprentissage.",
         "why": "Régularisation des petits réseaux.", "how": "0,2 dans l'encodeur tabulaire ; 0,25 avant la couche de fusion."},
        {"name": "Prétraitement tabulaire (imputation, standardisation, one-hot)", "used_by": ["A-TAB-NN", "A-TAB-RF", "F-IMGTAB-NEWHEAD"],
         "what": "Compléter les valeurs manquantes, mettre les nombres à la même échelle et coder les catégories en colonnes 0/1.",
         "why": "Les réseaux et la forêt aléatoire exigent des entrées numériques complètes.",
         "how": "Médiane + StandardScaler (17 champs), modalité la plus fréquente + OneHotEncoder (sexe, région) ; ajusté sur l'entraînement uniquement."},
        {"name": "Indicateurs de valeurs manquantes (étude de sensibilité)", "used_by": ["P3-FULL-P1__A-TAB-RF", "P3-FULL-P3__A-TAB-RF"],
         "what": "Ajouter des colonnes signalant qu'une valeur était absente ou « UNK ».",
         "why": "Mesurer l'effet du bloc de 804 lignes incomplètes.",
         "how": "Phase 3, cellules P1 et P3 ; signalées comme à risque de raccourci et non retenues comme modèles cliniquement pertinents."},
        {"name": "Early stopping et weight decay", "used_by": ["D-FT-PARTIAL", "D-AUG-GEOM", "D-IMB-WCE"],
         "what": "Arrêter l'entraînement quand la validation cesse de s'améliorer ; pénaliser les poids trop grands.",
         "why": "Régularisation prévue pour les nouvelles recettes image.",
         "how": "Conçus uniquement. Aucune exécution réalisée n'utilise d'early stopping (weight decay = 0 pour D0-REPRO)."},
        {"name": "Graines multiples et initialisations partagées", "used_by": ["D0-REPRO", "F-IMGTAB-NEWHEAD", "P4T-BASE-RF"],
         "what": "Répéter chaque expérience avec plusieurs graines aléatoires et rapporter moyenne ± écart-type.",
         "why": "Distinguer un vrai effet d'une simple variation due au hasard.",
         "how": "Graines 42 à 46 (tabulaire, fusion), 42 à 44 (D0-REPRO, phase 3) ; initialisations D0 enregistrées et vérifiées."},
    ]
    for t in T:
        t["status"] = status(t["used_by"])
        t.setdefault("results", [])
    return T


# ----------------------------------------------------------------------------- configurations
def configurations() -> List[Dict[str, Any]]:
    p4_mlp = _json(P4 / "baseline" / "P4T-BASE-MLP" / "seed_42" / "config.json")["hyperparameters"]
    p4_rf = _json(P4 / "baseline" / "P4T-BASE-RF" / "seed_42" / "config.json")["hyperparameters"]
    d0 = _json(P4 / "D_image" / "D0-REPRO" / "seed_42" / "config.json")
    fu = _json(P4 / "F_fusion" / "F-IMGTAB-NEWHEAD" / "seed_42" / "config.json")
    dp = next(e for e in _json(RES / "phase4_design" / "experiment_matrix.json")["experiments"] if e["id"] == "D-FT-PARTIAL")
    dh = dp["hyperparameters"]
    no_seed = "Non fixée pour PyTorch dans src/train.py (graine 42 pour le découpage)"
    rows = [
        {"model": "A-IMG (branche image, projet initial)", "status": "executed", "optimizer": "Adam", "lr": "1e-3", "batch": "8",
         "epochs": "12", "loss": "CrossEntropyLoss", "dropout": "Aucun dans la tête", "weight_decay": "0 (valeur par défaut d'Adam)",
         "early_stopping": "Non", "seeds": no_seed, "layers": "Toutes les couches entraînables (fine-tuning complet)",
         "other": "Aucune augmentation ; dernière époque retenue", "source": "src/train.py, src/config.py"},
        {"model": "A-TAB-NN (branche tabulaire, projet initial)", "status": "executed", "optimizer": "Adam", "lr": "1e-3", "batch": "8",
         "epochs": "25", "loss": "CrossEntropyLoss", "dropout": "0,2", "weight_decay": "0 (valeur par défaut d'Adam)",
         "early_stopping": "Non", "seeds": no_seed, "layers": "Toutes entraînables", "other": "33 → 32 → 64 → 6",
         "source": "src/train.py, src/models.py"},
        {"model": "A-TAB-RF (forêt aléatoire, projet initial)", "status": "executed", "optimizer": "Non applicable", "lr": "Non applicable",
         "batch": "Non applicable", "epochs": "Non applicable", "loss": "Critère de Gini", "dropout": "Non applicable",
         "weight_decay": "Non applicable", "early_stopping": "Non applicable", "seeds": "random_state = 42",
         "layers": "Non applicable", "other": "300 arbres, max_features = sqrt", "source": "src/train.py"},
        {"model": "A-FUSION (tête de fusion, projet initial)", "status": "executed", "optimizer": "Adam (tête seule)", "lr": "1e-3",
         "batch": "8", "epochs": "15", "loss": "CrossEntropyLoss", "dropout": "0,25", "weight_decay": "0 (valeur par défaut d'Adam)",
         "early_stopping": "Non", "seeds": no_seed, "layers": "Branches gelées ; seule la tête est entraînée",
         "other": "Entrée 640", "source": "src/train.py::train_fusion"},
        {"model": "Phases 3 et 4 — MLP tabulaire (A-TAB-MLP)", "status": "executed", "optimizer": p4_mlp["optimizer"],
         "lr": str(p4_mlp["learning_rate"]), "batch": str(p4_mlp["batch_size"]), "epochs": str(p4_mlp["epochs"]),
         "loss": "CrossEntropyLoss (ou variante pondérée / focal loss selon l'expérience)", "dropout": str(p4_mlp["dropout"]).replace(".", ","),
         "weight_decay": NA, "early_stopping": "Non", "seeds": "42 à 46 (phase 4) ; 42 à 44 (phase 3)", "layers": "Toutes entraînables",
         "other": p4_mlp["architecture"], "source": _rel(P4 / "baseline" / "P4T-BASE-MLP" / "seed_42" / "config.json")},
        {"model": "Phases 3 et 4 — forêt aléatoire (A-TAB-RF)", "status": "executed", "optimizer": "Non applicable", "lr": "Non applicable",
         "batch": "Non applicable", "epochs": "Non applicable", "loss": "Critère de Gini (pondéré selon l'expérience)",
         "dropout": "Non applicable", "weight_decay": "Non applicable", "early_stopping": "Non applicable",
         "seeds": "random_state = graine (42 à 46)", "layers": "Non applicable",
         "other": f"{p4_rf['n_estimators']} arbres, max_features = {p4_rf['max_features']}, min_samples_leaf = {p4_rf['min_samples_leaf']}",
         "source": _rel(P4 / "baseline" / "P4T-BASE-RF" / "seed_42" / "config.json")},
        {"model": "D0-REPRO (image, phase 4)", "status": "executed", "optimizer": d0["hyperparameters"]["optimizer"],
         "lr": str(d0["hyperparameters"]["lr"]), "batch": str(d0["hyperparameters"]["batch_size"]),
         "epochs": str(d0["hyperparameters"]["epochs"]), "loss": d0["loss"], "dropout": "Aucun dans la tête",
         "weight_decay": str(d0["hyperparameters"]["weight_decay"]), "early_stopping": "Non",
         "seeds": "42, 43, 44 (initialisations partagées enregistrées)",
         "layers": "Toutes entraînables (aucun bloc gelé)" if not d0["frozen_blocks"] else str(d0["frozen_blocks"]),
         "other": "Aucune augmentation ; dernière époque retenue ; CPU, 4 threads",
         "source": _rel(P4 / "D_image" / "D0-REPRO" / "seed_42" / "config.json")},
        {"model": "F-IMGTAB-NEWHEAD (nouvelle tête de fusion)", "status": "executed", "optimizer": fu["recipe"]["optimizer"] + " (tête seule)",
         "lr": str(fu["recipe"]["lr"]), "batch": str(fu["recipe"]["batch_size"]), "epochs": str(fu["recipe"]["epochs"]),
         "loss": fu["recipe"]["loss"], "dropout": str(fu["recipe"]["dropout"]).replace(".", ","), "weight_decay": NA,
         "early_stopping": "Non (dernière époque)", "seeds": "42 à 46 ; graine 42 utilisée par l'application",
         "layers": "Branches image et tabulaire gelées", "other": f"Entrée {fu['architecture']['fusion_input']}",
         "source": _rel(P4 / "F_fusion" / "F-IMGTAB-NEWHEAD" / "seed_42" / "config.json")},
        {"model": "D-FT-PARTIAL (image, CONÇU — non exécuté)", "status": "designed", "optimizer": dh["optimizer"],
         "lr": f"{dh['lr_head']} (tête) / {dh['lr_backbone']} (réseau de base)", "batch": str(dh["batch_size"]),
         "epochs": f"{dh['max_epochs']} au maximum", "loss": dp["loss"], "dropout": NA, "weight_decay": str(dh["weight_decay"]),
         "early_stopping": f"Oui : macro-F1 de validation, patience {dh['early_stopping']['patience']}", "seeds": "42, 43, 44 (prévues)",
         "layers": dh["trainable_blocks"], "other": dh["scheduler"],
         "source": "improvement_study/results/phase4_design/experiment_matrix.json"},
    ]
    return rows


# ----------------------------------------------------------------------------- history & final configuration
def history() -> List[Dict[str, Any]]:
    return [
        {"phase": "Projet initial", "facts": [
            "src/train.py entraîne la branche image, l'encodeur tabulaire, une forêt aléatoire, des modèles « texte » et 4 fusions sur un découpage par patient (758 / 787 / 753).",
            "Points de contrôle enregistrés dans models/ ; résultats de validation et de test dans results/metrics.json."],
         "interpretation": "Point de départ de l'Architecture A (image + tabulaire)."},
        {"phase": "Diagnostic du projet", "facts": [
            "Aucune fuite directe de l'étiquette ni fuite entre patients n'a été trouvée.",
            "La « modalité texte » n'est qu'une réécriture des 19 champs cliniques : elle n'apporte pas d'information indépendante.",
            "804 lignes non biopsiées partagent un même bloc de valeurs manquantes (ACK, NEV et SEK uniquement) : raccourci potentiel lié au circuit de prise en charge."],
         "interpretation": "L'Architecture A se limite donc aux modalités image et tabulaire."},
        {"phase": "Phase 1 — audit du jeu de données", "facts": [
            "Audit des valeurs manquantes, des valeurs « UNK », des doublons (15 groupes d'images identiques) et des types de variables.",
            "Recommandation écrite sur SMOTE / SMOTENC : non appliquée."], "interpretation": ""},
        {"phase": "Phase 2 — évaluation du point de contrôle image", "facts": [
            "models/image_branch.pt évalué en inférence seule : macro-F1 de validation 0,505 (entraînement 0,953), signe d'un fort surapprentissage.",
            "Le point de contrôle a été conservé tel quel (empreinte SHA-256 vérifiée)."], "interpretation": ""},
        {"phase": "Phase 3 — sensibilité au prétraitement tabulaire", "facts": [
            "La porte de reproductibilité P0 reproduit exactement la référence (macro-F1 RF 0,5764, écart 0).",
            "La première matrice a été INVALIDÉE : les cellules P1 à P4 utilisaient un ordre de colonnes différent de P0.",
            "Un nouveau constructeur de prétraitement avec contrôles d'ordre a été écrit et vérifié sur P0, puis la matrice corrigée (30 exécutions) a été relancée.",
            "Aucune stratégie n'est désignée comme « meilleure » ; les cellules avec indicateurs (P1, P3) sont signalées à risque."],
         "interpretation": "Le prétraitement d'origine (P0) reste la référence."},
        {"phase": "Phase 4 — étude tabulaire (50 exécutions)", "facts": [
            "Pondération des classes, focal loss et suréchantillonnage testés sur 5 graines.",
            "Aucune variante ne remplit le critère pré-enregistré d'amélioration du macro-F1 (≥ 4 graines sur 5, etc.).",
            "A-MLP-WCE-INV améliore l'exactitude équilibrée mais réduit l'exactitude : compromis, pas amélioration globale.",
            "Aucun modèle n'a été sauvegardé ; models/tabular_encoder.pt reste la branche tabulaire."], "interpretation": ""},
        {"phase": "Phase 4 — image D0-REPRO", "facts": [
            "La recette d'origine, réexécutée sur 3 graines, donne un macro-F1 de 0,461 ± 0,032, inférieur au point de contrôle existant (0,505) et instable.",
            "Les 12 exécutions image restantes (D-FT-HEAD, D-FT-PARTIAL, D-AUG-GEOM, D-IMB-WCE) n'ont pas été lancées, sur instruction."],
         "interpretation": "D0-REPRO n'est pas un remplaçant de models/image_branch.pt ; le point de contrôle existant est conservé."},
        {"phase": "Phase 4 — nouvelle tête de fusion", "facts": [
            "Tête Dropout(0,25) + Linear(640, 6) entraînée sur 5 graines au-dessus des branches existantes gelées.",
            "Macro-F1 0,604 ± 0,005, équivalent à la fusion existante recalculée sur les mêmes caractéristiques (0,600).",
            "Les modèles de référence recalculés reproduisent exactement les résultats enregistrés, ce qui confirme l'identité du pipeline."],
         "interpretation": "Réentraînement reproductible et entièrement tracé plutôt que gain de performance."},
        {"phase": "Application", "facts": [
            "app_phase4_fusion.py remplace uniquement la tête de fusion (graine 42, fixée à l'avance) après vérification des empreintes.",
            "Cette application web appelle exactement ce pipeline (parité vérifiée à 1e-6)."], "interpretation": ""},
    ]


def final_configuration() -> Dict[str, Any]:
    from . import inference
    rec = _json(STUDY / "results" / "phase4" / "F_fusion" / "F-IMGTAB-NEWHEAD" / f"seed_{APP_SEED}" / "metrics.json")
    head = rec["checkpoint"]["path"]
    return {
        "artifacts": [
            {"role": "Branche image", "path": rec["paired_image_checkpoint"]["path"], "sha256": rec["paired_image_checkpoint"]["sha256"],
             "explanation": "MobileNetV3-Small entraîné dans le projet initial ; produit le vecteur image de 576 valeurs (gelé)."},
            {"role": "Encodeur tabulaire", "path": rec["paired_tabular_checkpoint"]["path"], "sha256": rec["paired_tabular_checkpoint"]["sha256"],
             "explanation": "Transforme les 33 caractéristiques prétraitées en un vecteur de 64 valeurs (gelé)."},
            {"role": "Prétraitement", "path": rec["paired_preprocessor"]["path"], "sha256": rec["paired_preprocessor"]["sha256"],
             "explanation": "Imputation, standardisation et encodage one-hot ajustés sur l'entraînement uniquement."},
            {"role": "Tête de fusion", "path": head, "sha256": rec["checkpoint"]["file_sha256"],
             "explanation": f"Couche Linear(640, 6) entraînée en phase 4, graine {APP_SEED}."},
        ],
        "selected_seed": APP_SEED,
        "dimensions": {"image": 576, "tabular_encoded": 33, "tabular_embedding": 64, "fusion_input": 640, "classes": 6},
        "pipeline_file": "experiments/architecture_a/improvement_study/app_phase4_fusion.py",
        "class_mapping": [{"index": i, "code": c, "name": inference.CLASS_INFO[c]["name"]} for i, c in enumerate(CLASSES)],
    }


GLOSSARY = [
    ("Transfert d'apprentissage", "Réutiliser un modèle déjà entraîné sur une autre tâche (ici, la reconnaissance d'images générales) comme point de départ."),
    ("Fine-tuning", "Poursuivre l'entraînement d'un modèle pré-entraîné sur les nouvelles données, en ajustant tout ou partie de ses poids."),
    ("Extraction de caractéristiques", "Utiliser un réseau gelé pour transformer une entrée (image, données) en vecteur de nombres, sans le modifier."),
    ("Fusion", "Combinaison des informations de plusieurs sources (ici, la photo et les données cliniques) dans un même modèle."),
    ("Plongement (embedding)", "Vecteur de nombres qui résume une entrée ; par exemple, 576 valeurs pour une photo."),
    ("Déséquilibre des classes", "Situation où certaines classes sont beaucoup plus fréquentes que d'autres (845 BCC contre 52 MEL)."),
    ("Poids de classes", "Coefficients qui rendent les erreurs sur les classes rares plus coûteuses pendant l'entraînement."),
    ("Focal loss", "Fonction de perte qui réduit l'importance des exemples faciles pour concentrer l'apprentissage sur les cas difficiles."),
    ("Augmentation de données", "Création de variantes des images d'entraînement (rotation, retournement…) pour rendre le modèle plus robuste."),
    ("Macro-F1", "Moyenne des scores F1 des six classes, chaque classe comptant autant ; sensible aux classes rares."),
    ("Exactitude équilibrée", "Moyenne des rappels des six classes ; elle n'est pas dominée par les classes fréquentes."),
    ("Exactitude (accuracy)", "Proportion de l'ensemble des cas correctement classés."),
    ("Rappel (sensibilité)", "Parmi les vrais cas d'une classe, proportion que le modèle retrouve."),
    ("Précision", "Parmi les cas que le modèle attribue à une classe, proportion qui appartient réellement à cette classe."),
    ("Score F1", "Moyenne harmonique de la précision et du rappel."),
    ("Matrice de confusion", "Tableau croisant le diagnostic réel (lignes) et la classe proposée (colonnes) ; la diagonale contient les bonnes réponses."),
    ("Surapprentissage", "Le modèle apprend par cœur les données d'entraînement et généralise mal (ex. : macro-F1 0,95 en entraînement contre 0,50 en validation)."),
    ("Validation", "Données mises de côté pour comparer et choisir les modèles ; elles ne servent pas à l'entraînement."),
    ("Ensemble de test", "Données réservées à une évaluation finale ; ici déjà observées lors de phases antérieures et non utilisées par l'application."),
    ("Graine aléatoire", "Nombre qui fixe le hasard d'un entraînement ; changer de graine permet de mesurer la variabilité des résultats."),
    ("Calibration (ECE)", "Écart entre la confiance affichée par le modèle et sa justesse réelle ; plus l'ECE est faible, mieux le modèle est calibré."),
    ("Logit", "Score brut calculé par le modèle pour une classe, avant transformation en probabilité par la fonction softmax."),
]


@lru_cache(maxsize=1)
def report() -> Dict[str, Any]:
    inv = inventory()
    perf = [e for e in inv if e.get("metrics")]
    return {
        "split": "validation",
        "validation_note": VALIDATION_NOTE,
        "architecture": architecture(),
        "inventory": inv,
        "techniques": techniques(),
        "configurations": configurations(),
        "performance_ids": [e["id"] for e in perf],
        "history": history(),
        "final_configuration": final_configuration(),
        "glossary": [{"term": t, "definition": d} for t, d in GLOSSARY],
        "counts": {c: sum(1 for e in inv if e["category"] == c)
                   for c in ("existing", "new", "variant", "original_other", "designed", "reviewed", "invalidated")},
    }
