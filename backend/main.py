"""FastAPI backend for the Architecture A web application (research prototype).

Run from the project root:
    python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

Predictions come from the real hash-verified Image + Tabular fusion model (Phase 4 head, seed 42) through
the same code path as app_phase4_fusion.py. Analytics endpoints return values from metadata.csv, the frozen
split manifest and saved VALIDATION results. The test split is never loaded or evaluated.
If frontend/dist exists (after `npm run build`) it is served at "/".
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import dataset_analytics as da
from . import dataset_chat as dchat
from . import report_chat as rchat
from . import inference
from . import similar_cases as sc
from . import technical_report as tr
from .schemas import HealthResponse

DISCLAIMER = ("Cette application est un prototype de recherche conçu pour soutenir la recherche médicale. Il ne s'agit pas "
              "d'un système de diagnostic validé cliniquement. Les prédictions ne doivent pas remplacer un examen médical "
              "professionnel ni le jugement clinique.")

@asynccontextmanager
async def lifespan(_app):
    inference.get_predictor()  # load + verify hashes once; fail fast if anything is wrong
    yield


app = FastAPI(title="Architecture A - Skin Lesion Research API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/api/health", response_model=HealthResponse)
def health():
    p = inference.get_predictor()
    return {"status": "ok", "model_loaded": True, "model": p.base.predict_bundle.__module__,
            "fusion_head_seed": inference.app.APP_SEED, "checkpoints": p.hash_report, "disclaimer": DISCLAIMER}


@app.get("/api/schema")
def schema():
    return {"fields": inference.field_schema(), "classes": [{"code": c, **inference.CLASS_INFO[c]} for c in inference.CLASS_CODES],
            "class_name_source": "Catégories diagnostiques standard de PAD-UFES-20 (Pacheco et al., 2020).",
            "image_formats": sorted(inference.ALLOWED_FORMATS), "max_image_mb": inference.MAX_IMAGE_BYTES // (1024 * 1024),
            "disclaimer": DISCLAIMER}


@app.get("/api/dataset/overview")
def dataset_overview():
    return da.overview()


@app.get("/api/dataset/class-distribution")
def dataset_classes():
    return da.class_distribution()


@app.get("/api/dataset/metadata-distribution")
def dataset_metadata():
    return da.metadata_distribution()


@app.get("/api/dataset/quality")
def dataset_quality():
    return da.quality()


@app.get("/api/dataset/structure")
def dataset_structure():
    return da.structure()


@app.get("/api/dataset/chat/status")
def dataset_chat_status():
    return {"llm": sc.ollama_status(), "documents": len(dchat.corpus()),
            "scope": "Jeu de données PAD-UFES-20 uniquement (metadata.csv et effectifs du découpage)."}


@app.post("/api/dataset/chat")
def dataset_chat(payload: dict = Body(...)):
    history = payload.get("history") if isinstance(payload.get("history"), list) else None
    try:
        return dchat.answer(str(payload.get("question", "")), history)
    except dchat.ChatError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/api/report/chat/status")
def report_chat_status():
    return rchat.status()


@app.post("/api/report/chat")
def report_chat(payload: dict = Body(...)):
    history = payload.get("history") if isinstance(payload.get("history"), list) else None
    try:
        return rchat.answer(str(payload.get("question", "")), history)
    except dchat.ChatError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.get("/api/report/technical")
def technical_report():
    return tr.report()


@app.get("/api/model/metrics")
def model_metrics():
    return da.model_metrics()


@app.get("/api/model/per-class-metrics")
def model_per_class():
    return da.per_class_metrics()


@app.get("/api/model/confusion-matrix")
def model_confusion():
    return da.confusion_matrix()


@app.post("/api/predict")
async def predict(image: UploadFile = File(...), metadata: str = Form(...)):
    try:
        meta = json.loads(metadata)
        if not isinstance(meta, dict):
            raise ValueError
    except ValueError:
        raise HTTPException(status_code=422, detail="Les métadonnées doivent être un objet JSON.")
    data = await image.read()
    try:
        result = inference.get_predictor().predict(data, meta)
    except inference.InputError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    result["disclaimer"] = DISCLAIMER
    return result


# ------------------------------------------------------------- cas similaires (train split only)
def _cases_index():
    try:
        return sc.get_index()
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="L'index des cas similaires n'a pas été construit "
                                                    "(python -B -m backend.similar_cases --build).")


def _predicted_code(code):
    code = (code or "").strip().upper() or None
    if code is not None and code not in inference.CLASS_CODES:
        raise HTTPException(status_code=422, detail="Code de classe non valide.")
    return code


@app.get("/api/similar-cases/status")
def similar_cases_status():
    idx = _cases_index()
    return {"index": {"split": "train", "n": idx.meta["n"], "k": idx.meta["k"], "embedding": idx.meta["embedding"],
                      "class_counts": idx.meta["class_counts"]},
            "llm": sc.ollama_status(), "validation_note": idx.validation["note"]}


@app.post("/api/similar-cases")
def similar_cases(image: UploadFile = File(...), predicted_code: str = Form(None)):
    idx = _cases_index()
    try:
        return idx.search(image.file.read(), _predicted_code(predicted_code))
    except inference.InputError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/api/similar-cases/narration")
def similar_cases_narration(image: UploadFile = File(...), predicted_code: str = Form(None)):
    idx = _cases_index()
    try:
        res = idx.search(image.file.read(), _predicted_code(predicted_code))
    except inference.InputError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    out = sc.narrate(res["facts"])
    out["facts"] = res["facts"]
    out["template_text"] = res["template_text"]
    return out


@app.get("/api/similar-cases/image/{img_id}")
def similar_case_image(img_id: str):
    path = _cases_index().image_path(img_id)  # whitelist: training images of the index only
    if path is None:
        raise HTTPException(status_code=404, detail="Image introuvable dans l'index des cas similaires.")
    return FileResponse(path)


DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if DIST.is_dir():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        target = DIST / path
        if path and target.is_file() and DIST in target.resolve().parents:
            return FileResponse(target)
        return FileResponse(DIST / "index.html")
