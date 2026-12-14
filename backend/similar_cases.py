"""Case-based retrieval ("cas similaires") + optional local LLM narration (research prototype).

Retrieval (deterministic, no LLM):
* embedding = the 576-d image embedding of the EXISTING, hash-verified image branch
  (``bundle["image"].forward_features``) - the same encoder the fusion model uses. Nothing is trained.
* index = TRAIN split images only (frozen split manifest). The test split is never loaded; the
  validation split is used only to measure retrieval quality (``--build`` writes both files below).
* similarity = cosine similarity of L2-normalised embeddings, K = 10 nearest training images (fixed
  before evaluation, not tuned on validation).

Narration (optional, local only):
* a local Llama 3.2 1B served by Ollama (http://127.0.0.1:11434) rewrites the retrieval facts as a
  short French paragraph. Its output is checked automatically (numbers, class codes, language,
  forbidden claims); if any check fails or Ollama is unavailable, the deterministic template text is
  returned instead. Images and clinical data are never sent to the LLM - only counts and scores.

Build the index (inference only, no training):
    python -B -m backend.similar_cases --build
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import inference
from .inference import CLASS_CODES, CLASS_INFO, ROOT

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
INDEX_NPZ = ARTIFACTS / "similar_cases_index.npz"
INDEX_META = ARTIFACTS / "similar_cases_index.json"
VALIDATION_JSON = ARTIFACTS / "similar_cases_validation.json"
SPLIT = ROOT / "experiments" / "architecture_a" / "manifests" / "split_manifest.json"
IMAGE_CKPT = ROOT / "models" / "image_branch.pt"
K = 10

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "llama3.2:1b"
OLLAMA_TIMEOUT_S = 90


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------- build
def _embed_ids(pred, img_ids: List[str]) -> np.ndarray:
    import torch
    from PIL import Image
    from src import data as d

    out = np.zeros((len(img_ids), 576), dtype=np.float32)
    for i, img_id in enumerate(img_ids):
        path = d.resolve_image_path(img_id)
        if path is None:
            raise FileNotFoundError(img_id)
        with Image.open(path) as im:
            t = pred.base.image_tensor_from_pil(im)
        with torch.no_grad():
            out[i] = pred.bundle["image"].forward_features(t.unsqueeze(0))[0].numpy()
    return out


def _normalise(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _vote(labels: List[str], sims: List[float]) -> str:
    """Majority label among neighbours; ties broken by the larger summed similarity."""
    score = {}
    for lab, s in zip(labels, sims):
        c, t = score.get(lab, (0, 0.0))
        score[lab] = (c + 1, t + s)
    return max(score, key=lambda k: score[k])


def build() -> None:
    import pandas as pd
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support

    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    meta = pd.read_csv(ROOT / "metadata.csv")
    meta.columns = [str(c).strip() for c in meta.columns]
    meta = meta.set_index("img_id")
    train_ids = list(split["img_ids"]["train"])
    val_ids = list(split["img_ids"]["validation"])
    test_ids = set(split["img_ids"]["test"])
    assert not (set(train_ids) | set(val_ids)) & test_ids, "split overlap"

    pred = inference.get_predictor()
    ckpt_before = _sha256(IMAGE_CKPT)
    tr = _normalise(_embed_ids(pred, train_ids))
    va = _normalise(_embed_ids(pred, val_ids))
    tr_lab = [str(meta.loc[i, "diagnostic"]) for i in train_ids]
    va_lab = [str(meta.loc[i, "diagnostic"]) for i in val_ids]

    def _col(i, c):
        v = meta.loc[i, c] if c in meta.columns else None
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else (str(v) if isinstance(v, str) else float(v))

    ARTIFACTS.mkdir(exist_ok=True)
    np.savez_compressed(INDEX_NPZ, features=tr.astype(np.float32), img_ids=np.array(train_ids), labels=np.array(tr_lab),
                        patient_ids=np.array([str(meta.loc[i, "patient_id"]) for i in train_ids]),
                        age=np.array([_col(i, "age") if _col(i, "age") is not None else np.nan for i in train_ids], dtype=float),
                        region=np.array([str(_col(i, "region") or "") for i in train_ids]),
                        diameter_1=np.array([_col(i, "diameter_1") if isinstance(_col(i, "diameter_1"), float) else np.nan
                                             for i in train_ids], dtype=float))

    # ---- validation evaluation (retrieval quality only; K fixed in advance)
    sims = va @ tr.T
    top = np.argsort(-sims, axis=1)[:, :K]
    knn_pred = [_vote([tr_lab[j] for j in row], [float(sims[i, j]) for j in row]) for i, row in enumerate(top)]
    nn1_pred = [tr_lab[row[0]] for row in top]
    agree = [sum(tr_lab[j] == va_lab[i] for j in row) / K for i, row in enumerate(top)]

    def metrics(y_pred):
        p, r, f, n = precision_recall_fscore_support(va_lab, y_pred, labels=CLASS_CODES, zero_division=0)
        return {"accuracy": float(accuracy_score(va_lab, y_pred)),
                "macro_f1": float(f1_score(va_lab, y_pred, labels=CLASS_CODES, average="macro", zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(va_lab, y_pred)),
                "per_class": {c: {"precision": float(p[k]), "recall": float(r[k]), "f1": float(f[k]), "support": int(n[k])}
                              for k, c in enumerate(CLASS_CODES)}}

    per_class_agree = {c: float(np.mean([a for a, y in zip(agree, va_lab) if y == c])) for c in CLASS_CODES}
    created = datetime.now(timezone.utc).isoformat()
    INDEX_META.write_text(json.dumps({
        "created_at": created, "k": K, "embedding": "image_branch.forward_features (576), L2-normalised",
        "similarity": "cosine", "split": "train", "n": len(train_ids),
        "class_counts": {c: tr_lab.count(c) for c in CLASS_CODES},
        "image_checkpoint": "models/image_branch.pt", "image_checkpoint_sha256": ckpt_before,
        "split_manifest_sha256": _sha256(SPLIT), "npz_sha256": _sha256(INDEX_NPZ),
        "test_split_loaded": False,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    VALIDATION_JSON.write_text(json.dumps({
        "created_at": created, "k": K, "evaluated_on": "validation", "n": len(val_ids),
        "note": ("K = 10 fixé avant l'évaluation (non optimisé sur la validation). La validation a déjà servi à d'autres "
                 "décisions du projet : ces chiffres ne sont pas une estimation indépendante. Aucune donnée de test utilisée."),
        "knn_majority_vote": metrics(knn_pred), "nearest_neighbour_1": metrics(nn1_pred),
        "mean_share_of_neighbours_with_true_class": float(np.mean(agree)),
        "mean_share_by_true_class": per_class_agree,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    assert _sha256(IMAGE_CKPT) == ckpt_before, "image checkpoint changed"
    print("index:", INDEX_NPZ, "validation:", json.loads(VALIDATION_JSON.read_text(encoding="utf-8"))["knn_majority_vote"]["macro_f1"])


# ------------------------------------------------------------------------------------- serve
class CaseIndex:
    def __init__(self) -> None:
        meta = json.loads(INDEX_META.read_text(encoding="utf-8"))
        if _sha256(INDEX_NPZ) != meta["npz_sha256"]:
            raise RuntimeError("similar-cases index hash mismatch")
        if _sha256(IMAGE_CKPT) != meta["image_checkpoint_sha256"]:
            raise RuntimeError("index was built with a different image checkpoint")
        z = np.load(INDEX_NPZ, allow_pickle=False)
        self.meta = meta
        self.features = z["features"]
        self.img_ids = [str(x) for x in z["img_ids"]]
        self.labels = [str(x) for x in z["labels"]]
        self.patient_ids = [str(x) for x in z["patient_ids"]]
        self.age = z["age"]
        self.region = [str(x) for x in z["region"]]
        self.diameter_1 = z["diameter_1"]
        self.id_set = set(self.img_ids)
        self.validation = json.loads(VALIDATION_JSON.read_text(encoding="utf-8"))

    def search(self, image_bytes: bytes, predicted_code: Optional[str]) -> Dict[str, Any]:
        import torch

        pred = inference.get_predictor()
        tensor = pred.image_tensor(image_bytes)  # same validation as /api/predict
        with torch.no_grad():
            emb = pred.bundle["image"].forward_features(tensor.unsqueeze(0))[0].numpy().astype(np.float32)
        q = emb / max(float(np.linalg.norm(emb)), 1e-12)
        sims = self.features @ q
        top = np.argsort(-sims)[:K]
        neighbours = [{
            "rank": r + 1, "img_id": self.img_ids[j], "code": self.labels[j], "name": CLASS_INFO[self.labels[j]]["name"],
            "similarity": float(sims[j]), "patient_id": self.patient_ids[j],
            "age": None if np.isnan(self.age[j]) else float(self.age[j]),
            "region": inference.REGION_LABELS.get(self.region[j], self.region[j] or None),
            "diameter_1": None if np.isnan(self.diameter_1[j]) else float(self.diameter_1[j]),
        } for r, j in enumerate(top)]
        counts = {c: sum(n["code"] == c for n in neighbours) for c in CLASS_CODES}
        vote = _vote([n["code"] for n in neighbours], [n["similarity"] for n in neighbours])
        if predicted_code is not None and predicted_code not in CLASS_CODES:
            raise inference.InputError("Code de classe non valide.")
        facts = {
            "k": K, "counts": counts, "majority": vote,
            "predicted_code": predicted_code,
            "predicted_count": counts.get(predicted_code) if predicted_code else None,
            "best_similarity": round(float(sims[top[0]]), 2), "mean_similarity": round(float(np.mean(sims[top])), 2),
            "distinct_patients": len({n["patient_id"] for n in neighbours}),
            "nearest_code": neighbours[0]["code"],
        }
        v = self.validation
        return {
            "k": K, "neighbours": neighbours, "facts": facts, "template_text": template_text(facts),
            "index": {"split": "train", "n": self.meta["n"], "embedding": self.meta["embedding"], "similarity": "cosinus"},
            "validation": {"macro_f1": v["knn_majority_vote"]["macro_f1"], "accuracy": v["knn_majority_vote"]["accuracy"],
                           "balanced_accuracy": v["knn_majority_vote"]["balanced_accuracy"],
                           "per_class": v["knn_majority_vote"]["per_class"],
                           "mean_share_by_true_class": v["mean_share_by_true_class"], "n": v["n"], "note": v["note"]},
            "caveat": ("Les cas affichés sont les images d'entraînement dont la représentation par le modèle est la plus proche. "
                       "Une ressemblance pour le modèle n'est pas une ressemblance clinique validée, et ces cas ne constituent "
                       "pas un diagnostic."),
        }

    def image_path(self, img_id: str) -> Optional[Path]:
        if img_id not in self.id_set:  # whitelist: training images of the index only
            return None
        from src import data as d
        return d.resolve_image_path(img_id)


# --------------------------------------------------------------------------- text (template)
def _fr(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def template_text(f: Dict[str, Any]) -> str:
    parts = [f"{n} {c}" for c, n in sorted(f["counts"].items(), key=lambda kv: -kv[1]) if n]
    s = (f"Parmi les {f['k']} images d'entraînement les plus proches, on trouve : {', '.join(parts)}. "
         f"La classe la plus représentée est {f['majority']} ({CLASS_INFO[f['majority']]['name'].split(' (')[0]}). ")
    if f.get("predicted_code"):
        pc, n = f["predicted_code"], f["predicted_count"]
        s += (f"Le modèle de fusion a proposé {pc} ; {n} des {f['k']} cas similaires portent cette étiquette. "
              if n else f"Le modèle de fusion a proposé {pc}, mais aucun des {f['k']} cas similaires ne porte cette étiquette. ")
    s += (f"Similarité cosinus : {_fr(f['best_similarity'])} pour le cas le plus proche, {_fr(f['mean_similarity'])} en moyenne. "
          "Ces cas illustrent ce que le modèle considère comme proche ; ils ne constituent pas un diagnostic.")
    return s


# ------------------------------------------------------------------------------ text (LLM)
SYSTEM_PROMPT = (
    "Tu es un assistant de rédaction pour un prototype de recherche en dermatologie. On te donne un texte de "
    "référence décrivant le résultat d'une recherche d'images similaires. Reformule-le en français, en 3 ou 4 phrases "
    "simples et claires pour un médecin. Règles strictes : garde exactement les mêmes nombres et les mêmes codes de "
    "classe (ACK, BCC, MEL, NEV, SEK, SCC) ; ne mélange pas la similarité du cas le plus proche et la similarité "
    "moyenne ; n'ajoute aucune information médicale, aucune cause, aucun conseil, aucun traitement ; ne pose pas de "
    "diagnostic. Commence directement par le texte, sans titre ni introduction."
)

FORBIDDEN = ["a utilisé", "traitement", "traiter", "certainement", "sûrement", "surement", "garanti", "confirme", "confirmé",
             "le patient a", "la patiente a", "il s'agit d'un", "il s'agit d'une", "opérer", "chirurg", "médicament"]
ENGLISH = [" the ", " and ", " of ", " is ", " with ", " this ", " are "]


def _facts_for_llm(f: Dict[str, Any]) -> str:
    """The reference text given to the LLM = the template without its fixed closing caveat."""
    return template_text(f).rsplit(" Ces cas illustrent", 1)[0]


def _allowed_numbers(f: Dict[str, Any]) -> set:
    vals = {float(f["k"]), float(f["best_similarity"]), float(f["mean_similarity"])}
    vals |= {float(n) for n in f["counts"].values() if n}
    if f.get("predicted_count") is not None:
        vals.add(float(f["predicted_count"]))
    for s in (f["best_similarity"], f["mean_similarity"]):  # allow percentage form (0,87 -> 87)
        vals.add(round(s * 100, 0))
    for n in f["counts"].values():  # allow "7 sur 10" as 70 %
        vals.add(float(round(100 * n / f["k"])))
    vals.add(round(f["mean_similarity"] * 100, 0))
    return vals


_CODE = r"(ACK|BCC|MEL|NEV|SEK|SCC)"


def _strip_accents(x: str) -> str:
    import unicodedata
    x = x.replace("æ", "ae").replace("Æ", "Ae")
    return "".join(ch for ch in unicodedata.normalize("NFD", x) if unicodedata.category(ch) != "Mn")


def _num(x: str) -> float:
    return float(x.replace(",", "."))


def check_text(text: str, f: Dict[str, Any]) -> Dict[str, Any]:
    """Automatic verification of the LLM text against the retrieval facts (rejects -> template is used)."""
    low = f" {text.lower()} "
    nums = [_num(x) for x in re.findall(r"(?<![\w.,])\d+(?:[.,]\d+)?", text)]
    allowed = _allowed_numbers(f)
    bad_nums = sorted({n for n in nums if not any(abs(n - a) < 1e-9 for a in allowed)})
    present = {c for c, n in f["counts"].items() if n} | ({f["predicted_code"]} if f.get("predicted_code") else set())
    codes = set(re.findall(rf"\b{_CODE}\b", text))
    names_bad = {c for c in CLASS_CODES if c not in present and CLASS_INFO[c]["name"].split(" (")[0].lower() in low}
    bad_codes = sorted((codes - present) | names_bad)
    forbidden = [w for w in FORBIDDEN if w in low]
    for c, inside in re.findall(rf"\b{_CODE}\b\s*\(([^)]*)\)", text):
        official = _strip_accents(CLASS_INFO[c]["name"].split(" (")[0].lower())
        if _strip_accents(inside.split(" (")[0].strip().lower()) not in official:
            bad_codes.append(f"{c} ({inside})")
    for name, c in re.findall(rf"([A-Za-zÀ-ÿ' ]{{3,40}})\s*\(\s*\b{_CODE}\b\s*\)", text):
        official = _strip_accents(CLASS_INFO[c]["name"].split(" (")[0].lower())
        words = _strip_accents(name.strip().lower()).split()
        tail = " ".join(words[-len(official.split()):])
        if tail and tail not in official:
            bad_codes.append(f"{name.strip()} ({c})")
    english = sum(low.count(w) for w in ENGLISH)

    # sentence-level consistency: count next to a class code, and which similarity a decimal refers to
    wrong = []
    best, mean = float(f["best_similarity"]), float(f["mean_similarity"])
    for sent in re.split(r"(?<=[.!?;])\s+", text):
        sl = sent.lower()
        for n, c in re.findall(rf"(\d+)\s+(?:cas\s+)?(?:(?:de|du|des|en|la classe|classés?)\s+)?\b{_CODE}\b", sent):
            if int(n) != f["counts"][c] and not (int(n) == f["k"] and f["counts"][c] == f["k"]):
                wrong.append(f"{n} {c}")
        sent_codes = set(re.findall(rf"\b{_CODE}\b", sent))
        ints = [int(x) for x in re.findall(r"(?<![\d,.])\d+(?![\d,.]*\d)(?![.,]\d)", sent)]
        if len(sent_codes) == 1 and "étiquette" not in sl:
            (c1,) = sent_codes
            expected = {f["counts"][c1], f["k"]}
            for n in ints:
                if n not in expected:
                    wrong.append(f"{n} ~ {c1}")
        if "étiquette" in sl and f.get("predicted_code"):
            for n in ints:
                if n != f["predicted_count"] and n != f["k"]:
                    wrong.append(f"{n} (étiquette proposée)")
        for c in re.findall(rf"plus proche (?:est|était|a|porte|correspond)[^.]{{0,40}}?\b{_CODE}\b", sent):
            if c != f.get("nearest_code"):
                wrong.append(f"plus proche = {c}")
        for c, n in re.findall(rf"\b{_CODE}\b\s*(?:\([^)]*\))?\s*:\s*(\d+)", sent):
            if int(n) != f["counts"][c]:
                wrong.append(f"{c}: {n}")
        for clause in re.split(r"[,;]\s|\bet\b", sent):  # decimals use "0,88" (no space after the comma)
            cl = clause.lower()
            for d in re.findall(r"\d+[.,]\d+", clause):
                v = _num(d)
                if abs(best - mean) < 1e-9:
                    continue
                if "entre" in sl:
                    wrong.append(f"{d} (« entre » : similarité ambiguë)")
                    continue
                if abs(v - best) < 1e-9 and ("moyen" in cl or "proche" not in cl):
                    wrong.append(f"{d} (le plus proche)")
                if abs(v - mean) < 1e-9 and "moyen" not in cl:
                    wrong.append(f"{d} (moyenne)")
    missing = []
    if f["majority"] not in codes:
        missing.append(f["majority"])
    if f.get("predicted_code"):
        if f["predicted_code"] not in codes:
            missing.append(f["predicted_code"])
        if f["predicted_count"] == 0 and "aucun" not in low and not re.search(r"(?<![\d,.])0(?![\d,.])", text):
            missing.append("aucun cas similaire avec la classe proposée")
    checks = {
        "numbers_from_facts_only": not bad_nums, "class_codes_from_facts_only": not bad_codes,
        "numbers_attached_to_the_right_fact": not wrong, "key_facts_present": not missing,
        "no_forbidden_claims": not forbidden, "french": english < 2, "length_ok": 60 <= len(text) <= 1200,
    }
    return {"passed": all(checks.values()), "checks": checks,
            "details": {"unexpected_numbers": bad_nums, "unexpected_classes": bad_codes, "inconsistent": wrong,
                        "missing": missing, "forbidden": forbidden}}


NOT_A_DIAGNOSIS = "Ces cas ne constituent pas un diagnostic."


def clean_llm_text(text: str) -> str:
    """Formatting only: drop a leading preamble line and markdown emphasis, join lines, append the fixed caveat."""
    lines = [ln.strip() for ln in text.replace("**", "").splitlines() if ln.strip()]
    out = " ".join(lines)
    out = re.sub(r"^\s*(voici|résumé|resume)[^:.]{0,80}:\s*", "", out, flags=re.I)
    if "diagnostic" not in out.lower():
        out = f"{out} {NOT_A_DIAGNOSIS}"
    return out


_llm_lock = threading.Lock()


def ollama_status() -> Dict[str, Any]:
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=3) as r:
            models = [m["name"] for m in json.loads(r.read().decode("utf-8")).get("models", [])]
        return {"available": OLLAMA_MODEL in models, "server": True, "model": OLLAMA_MODEL}
    except Exception:
        return {"available": False, "server": False, "model": OLLAMA_MODEL}


LLM_ATTEMPTS = (42, 43)


def _ask_llm(facts: Dict[str, Any], seed: int) -> str:
    body = json.dumps({
        "model": OLLAMA_MODEL, "stream": False,
        "options": {"temperature": 0 if seed == LLM_ATTEMPTS[0] else 0.3, "seed": seed, "num_predict": 260},
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": "Texte de référence :\n" + _facts_for_llm(facts)}],
    }).encode("utf-8")
    req = urllib.request.Request(OLLAMA_URL, data=body, headers={"Content-Type": "application/json"})
    with _llm_lock, urllib.request.urlopen(req, timeout=OLLAMA_TIMEOUT_S) as r:
        return json.loads(r.read().decode("utf-8"))["message"]["content"].strip()


def narrate(facts: Dict[str, Any]) -> Dict[str, Any]:
    """LLM paragraph if it passes every automatic check, otherwise the deterministic template."""
    template = template_text(facts)
    rejected = []
    for seed in LLM_ATTEMPTS:
        try:
            raw = _ask_llm(facts, seed)
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError) as exc:
            return {"source": "template", "text": template, "model": OLLAMA_MODEL, "attempts": len(rejected) + 1,
                    "reason": f"Modèle local indisponible ({exc.__class__.__name__}) : texte de référence utilisé."}
        text = clean_llm_text(raw)
        verdict = check_text(text, facts)
        if verdict["passed"]:
            return {"source": "llm", "text": text, "model": OLLAMA_MODEL, "attempts": len(rejected) + 1,
                    "verification": verdict}
        rejected.append({"text": text, "verification": verdict})
    failed = sorted({k for r in rejected for k, ok in r["verification"]["checks"].items() if not ok})
    return {"source": "template", "text": template, "model": OLLAMA_MODEL, "attempts": len(rejected),
            "rejected": rejected,
            "reason": ("Le texte rédigé par le modèle local n'a pas passé la vérification automatique ("
                       + ", ".join(failed) + ") : texte de référence utilisé.")}


_index: Optional[CaseIndex] = None
_index_lock = threading.Lock()


def get_index() -> CaseIndex:
    global _index
    with _index_lock:
        if _index is None:
            _index = CaseIndex()
    return _index


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    if ap.parse_args().build:
        build()
