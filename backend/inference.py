"""Architecture A inference for the web API.

Uses EXACTLY the pipeline of experiments/architecture_a/improvement_study/app_phase4_fusion.py:
``install()`` routes the unchanged app_arch_a code through the hash-verified Phase 4 bundle, and
prediction goes through ``base.predict_bundle`` with ``base.image_tensor_from_pil`` (image) and
``base.tabular_features`` (tabular, incl. its dtype anchor for missing values). Nothing is retrained.

Measured extras (no invented explanations):
* the fusion head is Dropout (inactive at inference) + one Linear(640, 6) layer, so its logits split
  EXACTLY into an image part (W[:, :576] @ image_embedding), a tabular part (W[:, 576:] @
  tabular_embedding) and a bias. These are reported as additive contributions to the logits.
* the predictions of the original single-modality heads (image_branch.head, tabular_encoder.head)
  on the same inputs, for comparison.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "experiments" / "architecture_a" / "improvement_study"
for p in (ROOT, STUDY, STUDY / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
sys.dont_write_bytecode = True

import torch  # noqa: E402
from PIL import Image  # noqa: E402

import app_phase4_fusion as app  # noqa: E402

CLASS_CODES = ["ACK", "BCC", "MEL", "NEV", "SEK", "SCC"]
# Standard PAD-UFES-20 diagnostic names (Pacheco et al., 2020). The project code only uses the codes.
CLASS_INFO = {
    "ACK": {"name": "Kératose actinique", "group": "lésion précancéreuse (peut évoluer vers un SCC)"},
    "BCC": {"name": "Carcinome basocellulaire", "group": "cancer cutané malin"},
    "MEL": {"name": "Mélanome", "group": "cancer cutané malin"},
    "NEV": {"name": "Nævus (grain de beauté)", "group": "lésion bénigne"},
    "SEK": {"name": "Kératose séborrhéique", "group": "lésion bénigne"},
    "SCC": {"name": "Carcinome épidermoïde (y compris maladie de Bowen)", "group": "cancer cutané malin"},
}
REGION_LABELS = {"ABDOMEN": "Abdomen", "ARM": "Bras", "BACK": "Dos", "CHEST": "Thorax", "EAR": "Oreille",
                 "FACE": "Visage", "FOOT": "Pied", "FOREARM": "Avant-bras", "HAND": "Main", "LIP": "Lèvre",
                 "NECK": "Cou", "NOSE": "Nez", "SCALP": "Cuir chevelu", "THIGH": "Cuisse"}
GENDER_LABELS = {"FEMALE": "Femme", "MALE": "Homme"}
# French labels of the 13 yes/no inputs (keys and order are those of app_arch_a.BINARY_FIELDS).
BINARY_LABELS_FR = {"smoke": "Tabagisme", "drink": "Consommation d'alcool", "pesticide": "Exposition aux pesticides",
                    "has_piped_water": "Accès à l'eau courante", "has_sewage_system": "Raccordement à l'assainissement",
                    "skin_cancer_history": "Antécédent de cancer cutané", "cancer_history": "Antécédent de cancer",
                    "itch": "Démangeaisons", "grew": "Croissance de la lésion", "hurt": "Douleur",
                    "changed": "Modification de la lésion", "bleed": "Saignement", "elevation": "Lésion surélevée"}
FIELD_LABELS_FR = {"age": "Âge", "fitz_pickerick": "Phototype de Fitzpatrick", "diameter_1": "Diamètre 1 de la lésion",
                   "diameter_2": "Diamètre 2 de la lésion", "gender": "Sexe", "region": "Région anatomique",
                   **BINARY_LABELS_FR}
REGIONS = ["ABDOMEN", "ARM", "BACK", "CHEST", "EAR", "FACE", "FOOT", "FOREARM",
           "HAND", "LIP", "NECK", "NOSE", "SCALP", "THIGH"]
GENDERS = ["FEMALE", "MALE"]
BINARY_FIELDS = [(k, BINARY_LABELS_FR[k]) for k, _ in app.base.BINARY_FIELDS]
ALLOWED_FORMATS = {"PNG", "JPEG"}
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MANIFEST = STUDY / "results" / "phase4_design" / "experiment_manifest.json"


class InputError(ValueError):
    """Invalid user input (reported to the client as HTTP 422)."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def field_schema() -> Dict[str, Any]:
    """The 19 model inputs exactly as src.data.tabular_matrix consumes them (biopsed is NOT an input)."""
    return {
        "numeric": [
            {"key": "age", "label": FIELD_LABELS_FR["age"], "unit": "ans", "min": 0, "max": 120, "step": 1, "required": True},
            {"key": "fitz_pickerick", "label": FIELD_LABELS_FR["fitz_pickerick"], "unit": "I-VI", "min": 1, "max": 6, "step": 1,
             "required": False, "integer": True},
            {"key": "diameter_1", "label": FIELD_LABELS_FR["diameter_1"], "unit": "mm", "min": 0, "max": 100, "step": 0.1, "required": False},
            {"key": "diameter_2", "label": FIELD_LABELS_FR["diameter_2"], "unit": "mm", "min": 0, "max": 100, "step": 0.1, "required": False},
        ],
        "categorical": [
            {"key": "gender", "label": FIELD_LABELS_FR["gender"], "options": GENDERS,
             "option_labels": GENDER_LABELS, "required": False},
            {"key": "region", "label": FIELD_LABELS_FR["region"], "options": REGIONS,
             "option_labels": REGION_LABELS, "required": True},
        ],
        "binary": [{"key": k, "label": label, "required": False} for k, label in BINARY_FIELDS],
        "missing_value_note": ("Les champs laissés sur « Inconnu » sont traités exactement comme les valeurs manquantes "
                               "des données d'entraînement : le prétraitement les remplace par la médiane d'entraînement "
                               "(champs numériques et oui/non) ou par la catégorie la plus fréquente (sexe)."),
    }


class FusionPredictor:
    """Loads the hash-verified bundle once; thread-safe inference."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.hash_report = self._verify_hashes()
        app.install()  # route the unchanged app through the Phase 4 bundle
        self.bundle = app.art.load_primary_bundle(include_text=False)  # verifies fusion-head + pair hashes
        self.base = app.base
        w = self.bundle["fusion"].head[1].weight.detach()
        if tuple(w.shape) != (6, 640):
            raise RuntimeError(f"unexpected fusion head shape {tuple(w.shape)}")
        self.w_img, self.w_tab = w[:, :576], w[:, 576:]
        self.bias = self.bundle["fusion"].head[1].bias.detach()

    @staticmethod
    def _verify_hashes() -> Dict[str, Any]:
        rec = json.loads((app.RUN_DIR / "metrics.json").read_text(encoding="utf-8"))
        protected = json.loads(MANIFEST.read_text(encoding="utf-8"))["protected_inputs_sha256"]
        report = {}
        for key in ("paired_image_checkpoint", "paired_tabular_checkpoint", "paired_preprocessor"):
            pair = rec[key]
            actual = _sha256(ROOT / pair["path"])
            ok = actual == pair["sha256"] == protected[pair["path"]]
            report[pair["path"]] = {"sha256": actual, "verified": ok}
            if not ok:
                raise RuntimeError(f"hash verification failed for {pair['path']}")
        ck = rec["checkpoint"]
        actual = _sha256(ROOT / ck["path"])
        report[ck["path"]] = {"sha256": actual, "verified": actual == ck["file_sha256"]}
        if actual != ck["file_sha256"]:
            raise RuntimeError("hash verification failed for the fusion head")
        return report

    # ------------------------------------------------------------------ inputs
    @staticmethod
    def build_record(meta: Dict[str, Any]) -> Dict[str, Any]:
        def lab(key):
            return f"« {FIELD_LABELS_FR.get(key, key)} »"

        def num(key, lo, hi, required, integer=False):
            v = meta.get(key)
            if v is None or (isinstance(v, str) and v.strip().lower() in ("", "unknown")):
                if required:
                    raise InputError(f"Le champ {lab(key)} est obligatoire.")
                return None
            try:
                f = float(v)
            except (TypeError, ValueError):
                raise InputError(f"Le champ {lab(key)} doit être un nombre.")
            if not np.isfinite(f) or f < lo or f > hi:
                raise InputError(f"Le champ {lab(key)} doit être compris entre {lo} et {hi}.")
            if integer and f != int(f):
                raise InputError(f"Le champ {lab(key)} doit être un nombre entier.")
            return f

        def cat(key, options, required):
            v = meta.get(key)
            if v is None or str(v).strip().lower() in ("", "unknown"):
                if required:
                    raise InputError(f"Le champ {lab(key)} est obligatoire.")
                return None
            s = str(v).strip().upper()
            if s not in options:
                raise InputError(f"Valeur non valide pour le champ {lab(key)}.")
            return s

        record: Dict[str, Any] = {"patient_id": "API", "lesion_id": "API", "img_id": "API", "diagnostic": "UNKNOWN",
                                  "age": num("age", 0, 120, True),
                                  "fitz_pickerick": num("fitz_pickerick", 1, 6, False, integer=True),
                                  "diameter_1": num("diameter_1", 0, 100, False),
                                  "diameter_2": num("diameter_2", 0, 100, False),
                                  "gender": cat("gender", GENDERS, False),
                                  "region": cat("region", REGIONS, True)}
        for key, _ in BINARY_FIELDS:
            v = meta.get(key)
            s = "" if v is None else str(v).strip().lower()
            if s in ("", "unknown"):
                record[key] = None
            elif s in ("yes", "true", "1"):
                record[key] = 1.0
            elif s in ("no", "false", "0"):
                record[key] = 0.0
            else:
                raise InputError(f"Le champ {lab(key)} doit valoir yes, no ou unknown.")
        unknown = set(meta) - {"age", "fitz_pickerick", "diameter_1", "diameter_2", "gender", "region"} - {k for k, _ in BINARY_FIELDS}
        if unknown:
            raise InputError(f"Champs non reconnus : {sorted(unknown)}")
        return record

    def image_tensor(self, data: bytes) -> torch.Tensor:
        if not data:
            raise InputError("Le fichier image est vide.")
        if len(data) > MAX_IMAGE_BYTES:
            raise InputError("L'image dépasse la taille maximale de 20 Mo.")
        try:
            with Image.open(io.BytesIO(data)) as probe:
                fmt = probe.format
                probe.verify()
            if fmt not in ALLOWED_FORMATS:
                raise InputError(f"Format d'image non pris en charge ({fmt}) : utilisez PNG ou JPEG.")
            with Image.open(io.BytesIO(data)) as im:
                return self.base.image_tensor_from_pil(im)
        except InputError:
            raise
        except Exception as exc:
            raise InputError(f"Le fichier ne peut pas être lu comme une image ({exc.__class__.__name__}).")

    # ------------------------------------------------------------------ predict
    def predict(self, image_bytes: bytes, meta: Dict[str, Any]) -> Dict[str, Any]:
        record = self.build_record(meta)
        tensor = self.image_tensor(image_bytes)
        with self._lock, torch.no_grad():
            result = self.base.predict_bundle(self.bundle, record, image_tensor=tensor, include_text=False)
            x = self.base.tabular_features(record, self.bundle["preprocessor"])
            tab_emb = self.bundle["tabular_encoder"](torch.from_numpy(x))[0]
            img_emb = self.bundle["image"].forward_features(tensor.unsqueeze(0))[0]
            img_part = (self.w_img @ img_emb).numpy().astype(float)
            tab_part = (self.w_tab @ tab_emb).numpy().astype(float)
            bias = self.bias.numpy().astype(float)
            img_only = torch.softmax(self.bundle["image"].classify(img_emb.unsqueeze(0)), dim=1)[0].numpy()
        probs = np.asarray(result["fusion"], dtype=float)
        logits = img_part + tab_part + bias
        recomputed = np.exp(logits - logits.max())
        recomputed /= recomputed.sum()
        order = np.argsort(-probs)
        top, second = int(order[0]), int(order[1])
        margin = float(probs[top] - probs[second])
        return {
            "model": {"name": result["primary_name"], "fusion_head_seed": app.APP_SEED,
                      "pipeline": "experiments/architecture_a/improvement_study/app_phase4_fusion.py"},
            "prediction": {"code": CLASS_CODES[top], **CLASS_INFO[CLASS_CODES[top]], "confidence": float(probs[top])},
            "probabilities": [{"code": c, **CLASS_INFO[c], "probability": float(p)} for c, p in zip(CLASS_CODES, probs)],
            "second": {"code": CLASS_CODES[second], **CLASS_INFO[CLASS_CODES[second]], "probability": float(probs[second])},
            "margin": margin,
            "certainty": certainty_label(float(probs[top]), margin),
            "modality_analysis": {
                "available": True,
                "method": ("Décomposition additive exacte des scores bruts (logits) de la tête de fusion : la tête est "
                           "une seule couche linéaire, donc score de chaque classe = part image + part données cliniques + constante."),
                "predicted_class": CLASS_CODES[top],
                "image_logit": float(img_part[top]), "tabular_logit": float(tab_part[top]), "bias_logit": float(bias[top]),
                "per_class": [{"code": c, "image_logit": float(a), "tabular_logit": float(b), "bias_logit": float(z)}
                              for c, a, b, z in zip(CLASS_CODES, img_part, tab_part, bias)],
                "decomposition_max_abs_error": float(np.max(np.abs(recomputed - probs))),
                "single_modality_models": {
                    "image_only": {"code": CLASS_CODES[int(np.argmax(img_only))], "probability": float(np.max(img_only)),
                                   "probabilities": [float(v) for v in img_only]},
                    "clinical_only": {"code": CLASS_CODES[int(np.argmax(result["tabular_nn"]))],
                                      "probability": float(np.max(result["tabular_nn"])),
                                      "probabilities": [float(v) for v in result["tabular_nn"]]},
                },
                "caveat": ("Ces valeurs décrivent la manière dont le modèle a combiné ses deux entrées pour ce cas. Il ne "
                           "s'agit pas d'une explication médicale : elles n'indiquent ni les zones de l'image ni les "
                           "informations cliniques qui ont été déterminantes."),
            },
            "imputed_fields": sorted(k for k, v in record.items() if v is None),
            "not_available": ["cartes de chaleur / cartes de saillance (Grad-CAM)", "importance par variable (par ex. SHAP)"],
        }


def certainty_label(confidence: float, margin: float) -> Dict[str, str]:
    """Plain-language band. Thresholds are presentation conventions, not clinically validated cut-offs."""
    if confidence >= 0.80 and margin >= 0.50:
        return {"level": "clear", "label": "Résultat plutôt net",
                "text": "Une classe domine nettement la sortie du modèle."}
    if confidence >= 0.55 and margin >= 0.20:
        return {"level": "moderate", "label": "Résultat modérément net",
                "text": "Une classe est privilégiée, mais au moins une autre classe conserve une part non négligeable."}
    return {"level": "uncertain", "label": "Résultat incertain",
            "text": "Le modèle ne privilégie clairement aucune classe : plusieurs classes sont proches."}


_predictor: Optional[FusionPredictor] = None
_init_lock = threading.Lock()


def get_predictor() -> FusionPredictor:
    global _predictor
    with _init_lock:
        if _predictor is None:
            _predictor = FusionPredictor()
    return _predictor
