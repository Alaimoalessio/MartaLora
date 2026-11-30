"""Scarica e mette in cache locale i modelli InsightFace (buffalo_l: SCRFD + ArcFace w600k_r50)
e MediaPipe Face Landmarker (478 landmark 3D) nella directory .face_models del progetto."""
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent.parent
FACE_MODELS_DIR = ROOT / ".face_models"
FACE_MODELS_DIR.mkdir(parents=True, exist_ok=True)

MP_TASK_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MP_TASK_PATH = FACE_MODELS_DIR / "face_landmarker.task"


def prefetch_mediapipe_task():
    if MP_TASK_PATH.is_file() and MP_TASK_PATH.stat().st_size > 1_000_000:
        print(f"[MediaPipe] Già presente: {MP_TASK_PATH} ({MP_TASK_PATH.stat().st_size / 1e6:.1f} MB)")
        return
    print("[MediaPipe] Scaricamento face_landmarker.task...")
    r = requests.get(MP_TASK_URL, timeout=120, stream=True)
    r.raise_for_status()
    with open(MP_TASK_PATH, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 256):
            if chunk:
                f.write(chunk)
    print(f"[MediaPipe] OK -> {MP_TASK_PATH} ({MP_TASK_PATH.stat().st_size / 1e6:.1f} MB)")


def prefetch_insightface():
    from insightface.app import FaceAnalysis
    print("[InsightFace] Inizializzazione e download buffalo_l (det_10g + w600k_r50)...")
    app = FaceAnalysis(
        name="buffalo_l",
        root=str(FACE_MODELS_DIR),
        allowed_modules=["detection", "recognition"],
        providers=["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=-1, det_size=(640, 640))
    print("[InsightFace] buffalo_l OK!")


if __name__ == "__main__":
    prefetch_mediapipe_task()
    prefetch_insightface()
