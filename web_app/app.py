"""
CreatorID — FastAPI Live Demo Server (stile Sfida Audio / VoiceID).
Supporta:
  - Modalità 1-vs-N: Identificazione soggetto su catalogo con centroidi cosenici, soglia live e rifiuto OOD
  - Modalità 1-vs-1: Confronto diretto di qualsiasi coppia (Riferimento vs Generata) caricata in diretta
  - Catalogo Live: Upload / creazione / rimozione di nuovi soggetti e ricalcolo centroidi in diretta
  - Feature & Performance Analysis: API metriche reali e grafici HD generati da evaluate_benchmark.py
  - AI Generativa ("Tecnologia Mai Vista"): Gemini Vision Critic con immagini nel prompt + fallback locale
"""
import json
import sys
import time
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from typing import List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from pydantic import BaseModel

from src.config import (
    REFERENCE_DIR,
    EVAL_DIR,
    METRICS_DIR,
    VALID_IMAGE_EXTS,
    DEFAULT_THRESHOLD,
    FACE_DEFAULT_THRESHOLD,
    FACE_ARCFACE_MIN_GATE,
    UNKNOWN_LABEL,
    TEAM_INFO,
    GEMINI_VISION_MODEL,
    GEMINI_API_KEY,
)
from src.image_utils import InvalidImageError
from creator_id import (
    get_catalog,
    predici_dettagliato,
    compara_coppia,
)

app = FastAPI(
    title="CreatorID — Comparatore Immagini AI & Subject Consistency Lab",
    version="1.0.0",
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/metrics_img", StaticFiles(directory=str(METRICS_DIR)), name="metrics_img")


class EvalSampleRequest(BaseModel):
    folder: str
    filename: str
    soglia: Optional[float] = None
    run_vision_llm: Optional[bool] = False


@app.get("/", response_class=HTMLResponse)
async def index():
    html_file = TEMPLATES_DIR / "index.html"
    if not html_file.exists():
        raise HTTPException(status_code=404, detail="Template index.html non trovato")
    ts = int(time.time() * 1000)
    content = html_file.read_text(encoding="utf-8")
    content = content.replace('src="/static/app.js"', f'src="/static/app.js?v={ts}"')
    content = content.replace('href="/static/style.css"', f'href="/static/style.css?v={ts}"')
    return HTMLResponse(
        content=content,
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/api/info")
async def get_info():
    catalog = get_catalog()
    return {
        "team": TEAM_INFO,
        "default_threshold": DEFAULT_THRESHOLD,
        "face_default_threshold": FACE_DEFAULT_THRESHOLD,
        "face_arcface_min_gate": FACE_ARCFACE_MIN_GATE,
        "num_subjects": len(catalog.subjects),
        "num_face_subjects": len(catalog.face_subjects),
        "num_object_subjects": len(catalog.object_subjects),
        "num_references": len(catalog.ref_paths),
        "vision_llm_enabled": bool(GEMINI_API_KEY),
        "vision_llm_model": GEMINI_VISION_MODEL,
    }


@app.get("/images/reference/{subject}/{filename}")
async def serve_reference_image(subject: str, filename: str):
    path = (REFERENCE_DIR / subject / filename).resolve()
    if not str(path).startswith(str(REFERENCE_DIR.resolve())) or not path.is_file():
        raise HTTPException(status_code=404, detail="Immagine di riferimento non trovata")
    return FileResponse(str(path))


@app.get("/images/eval/{folder}/{filename}")
async def serve_eval_image(folder: str, filename: str):
    path = (EVAL_DIR / folder / filename).resolve()
    if not str(path).startswith(str(EVAL_DIR.resolve())) or not path.is_file():
        raise HTTPException(status_code=404, detail="Immagine eval non trovata")
    return FileResponse(str(path))


# ==============================================================================
# CATALOGO LIVE (CRUD SOGGETTI IN DIRETTA)
# ==============================================================================

@app.get("/api/catalog")
async def api_get_catalog():
    catalog = get_catalog()
    return {
        "subjects": catalog.list_subjects(),
        "total_subjects": len(catalog.subjects),
        "total_references": len(catalog.ref_paths),
        "face_subjects_count": len(catalog.face_subjects),
        "latent_map_base64": catalog.unsupervised.render_latent_map_base64() if catalog.unsupervised.fitted else "",
        "face_latent_map_base64": catalog.unsupervised_face.render_latent_map_base64() if catalog.unsupervised_face.fitted else "",
        "catalog_metrics": catalog.unsupervised.catalog_metrics if catalog.unsupervised.fitted else {},
    }


@app.post("/api/catalog/subject")
async def api_add_subject(
    subject_name: str = Form(...),
    brand_notes: str = Form(""),
    files: List[UploadFile] = File(...),
):
    """Registra un nuovo soggetto (o aggiunge foto di riferimento) live dal browser."""
    if not files:
        raise HTTPException(status_code=400, detail="Carica almeno un'immagine di riferimento.")

    files_data = []
    for f in files:
        raw = await f.read()
        files_data.append((f.filename or "upload.jpg", raw))

    try:
        catalog = get_catalog()
        res = catalog.add_subject_images(subject_name, files_data, brand_notes=brand_notes)
        return JSONResponse(content={
            "status": "ok",
            **res,
            "subjects": catalog.list_subjects(),
            "latent_map_base64": catalog.unsupervised.render_latent_map_base64() if catalog.unsupervised.fitted else "",
        })
    except (InvalidImageError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Errore durante la registrazione soggetto: {e}")


@app.delete("/api/catalog/subject/{subject_id}")
async def api_delete_subject(subject_id: str):
    try:
        catalog = get_catalog()
        res = catalog.delete_subject(subject_id)
        return JSONResponse(content={
            "status": "ok",
            **res,
            "subjects": catalog.list_subjects(),
            "latent_map_base64": catalog.unsupervised.render_latent_map_base64() if catalog.unsupervised.fitted else "",
        })
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ==============================================================================
# CAMPIONI QUICK-TEST (EVAL SET HELD-OUT + OOD / RED TEAM)
# ==============================================================================

@app.get("/api/eval_samples")
async def api_eval_samples():
    """Restituisce i casi held-out dell'eval set e i casi OOD/Red-Team per test rapido 1-click."""
    samples = []
    if EVAL_DIR.is_dir():
        for folder in sorted(EVAL_DIR.iterdir()):
            if not folder.is_dir() or folder.name.startswith("."):
                continue
            is_ood = folder.name == UNKNOWN_LABEL
            for f in sorted(folder.iterdir()):
                if f.is_file() and f.suffix.lower() in VALID_IMAGE_EXTS and not f.name.startswith("."):
                    pretty = f.stem.replace("eval_", "").replace("ood_", "").replace("_", " ").title()
                    samples.append({
                        "folder": folder.name,
                        "filename": f.name,
                        "label": f"{folder.name} • {pretty}" if not is_ood else f"OOD • {pretty}",
                        "is_ood": is_ood,
                        "is_redteam": ("injection" in f.name.lower() or "lowlight" in f.name.lower()),
                        "url": f"/images/eval/{folder.name}/{f.name}",
                    })
    return {"samples": samples}


# ==============================================================================
# PREDIZIONE 1-vs-N (CATALOGO) & COMPARAZIONE 1-vs-1 (COPPIA LIVE)
# ==============================================================================

@app.post("/api/predict_file")
async def api_predict_file(
    image: UploadFile = File(...),
    soglia: Optional[float] = Form(None),
    run_vision_llm: bool = Form(False),
):
    """Riceve un'immagine generata caricata in diretta e identifica il soggetto nel catalogo."""
    try:
        raw = await image.read()
        result = await run_in_threadpool(
            predici_dettagliato,
            raw,
            soglia=(float(soglia) if soglia is not None else None),
            run_vision_llm=bool(run_vision_llm),
            include_resnet=True,
        )
        result["filename"] = image.filename or "upload.jpg"
        return JSONResponse(content=result)
    except (InvalidImageError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Errore di analisi: {e}")


@app.post("/api/predict_eval_sample")
def api_predict_eval_sample(req: EvalSampleRequest):
    """Esegue la predizione live su uno dei casi held-out dell'eval set."""
    path = (EVAL_DIR / req.folder / req.filename).resolve()
    if not str(path).startswith(str(EVAL_DIR.resolve())) or not path.is_file():
        raise HTTPException(status_code=404, detail="Campione eval non trovato")

    try:
        threshold = float(req.soglia) if req.soglia is not None else None
        result = predici_dettagliato(
            path,
            soglia=threshold,
            run_vision_llm=bool(req.run_vision_llm),
            include_resnet=True,
        )
        result["true_label"] = req.folder
        result["is_correct"] = (result["subject"] == req.folder)
        result["filename"] = req.filename
        return JSONResponse(content=result)
    except (InvalidImageError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/compare_pair")
async def api_compare_pair(
    ref_image: UploadFile = File(...),
    gen_image: UploadFile = File(...),
    soglia: Optional[float] = Form(None),
    run_vision_llm: bool = Form(True),
    subject_label: str = Form("Soggetto di Riferimento"),
):
    """Confronto diretto 1-vs-1 tra due immagini caricate in diretta (Reference A vs Generated B)."""
    try:
        raw_ref = await ref_image.read()
        raw_gen = await gen_image.read()
        result = await run_in_threadpool(
            compara_coppia,
            raw_ref,
            raw_gen,
            soglia=(float(soglia) if soglia is not None else None),
            run_vision_llm=bool(run_vision_llm),
            include_resnet=True,
            subject_label=subject_label.strip() or "Soggetto di Riferimento",
        )
        result["ref_filename"] = ref_image.filename or "reference.jpg"
        result["gen_filename"] = gen_image.filename or "generated.jpg"
        return JSONResponse(content=result)
    except (InvalidImageError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Errore nel confronto 1-vs-1: {e}")


# ==============================================================================
# FEATURE & PERFORMANCE ANALYSIS METRICS ENDPOINT
# ==============================================================================

@app.get("/api/metrics")
async def api_metrics():
    """Restituisce i risultati reali del benchmark generati da evaluate_benchmark.py."""
    json_path = METRICS_DIR / "benchmark_summary.json"
    if not json_path.is_file():
        return {"available": False, "message": "Esegui evaluate_benchmark.py per generare le metriche."}

    data = json.loads(json_path.read_text(encoding="utf-8"))
    ts = int(json_path.stat().st_mtime)
    return {
        "available": True,
        "summary": data,
        "charts": {
            "model_comparison": f"/metrics_img/model_comparison.png?v={ts}",
            "cosine_distributions": f"/metrics_img/cosine_distributions.png?v={ts}",
            "confusion_matrix": f"/metrics_img/confusion_matrix.png?v={ts}",
            "feature_space_pca": f"/metrics_img/feature_space_pca.png?v={ts}",
            "threshold_and_latency": f"/metrics_img/threshold_and_latency.png?v={ts}",
            "per_subject_f1": f"/metrics_img/per_subject_f1.png?v={ts}",
            "face_identity_comparison": (
                f"/metrics_img/face_identity_comparison.png?v={ts}"
                if (METRICS_DIR / "face_identity_comparison.png").is_file() else ""
            ),
        },
    }


if __name__ == "__main__":
    import uvicorn
    print("Avvio server CreatorID su http://127.0.0.1:8000 ...")
    uvicorn.run("web_app.app:app", host="127.0.0.1", port=8000, reload=False)
