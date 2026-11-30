"""Configurazione centralizzata del progetto CreatorID (Hackathon Deep Learning, Unsupervised & GenAI)."""
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

# HuggingFace cache locale al progetto per garantire avvio offline/veloce in demo
HF_CACHE_DIR = ROOT_DIR / ".hf_cache"
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
# Se tutti e 3 i backbone sono già presenti in cache locale, evita attese DNS/HEAD di HuggingFace Hub
_hf_hub = HF_CACHE_DIR / "hub"
if (
    (_hf_hub / "models--facebook--dinov2-small").is_dir()
    and (_hf_hub / "models--openai--clip-vit-base-patch32").is_dir()
    and (_hf_hub / "models--microsoft--resnet-50").is_dir()
):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

# Matplotlib cache scrivibile
MPL_CACHE_DIR = ROOT_DIR / ".mpl_cache"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

DATA_DIR = ROOT_DIR / "data"
REFERENCE_DIR = DATA_DIR / "reference"
EVAL_DIR = DATA_DIR / "eval"
CUSTOM_REF_DIR = DATA_DIR / "custom_reference"
METRICS_DIR = ROOT_DIR / "metrics"
CATALOG_CACHE_FILE = DATA_DIR / "catalog_embeddings.npz"
LLM_CACHE_FILE = ROOT_DIR / "cache_vision_llm.json"

for d in (DATA_DIR, REFERENCE_DIR, EVAL_DIR, CUSTOM_REF_DIR, METRICS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Estensioni immagine supportate
VALID_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB limite anti-DoS (Red Team)
MAX_IMAGE_SIDE = 2048  # Downscale di sicurezza per immagini enormi

# Nomi backbone HuggingFace
DINOV2_MODEL_ID = "facebook/dinov2-small"
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
RESNET50_MODEL_ID = "microsoft/resnet-50"

# Pesi di fusione DINOv2 (geometria/istanza) + CLIP (semantica/cross-style)
FUSION_WEIGHT_DINO = 0.55
FUSION_WEIGHT_CLIP = 0.45

# Soglia cosenica di default per rigetto Open-Set (calibrata su eval set; aggiornabile da slider)
DEFAULT_THRESHOLD = 0.62
FACE_DEFAULT_THRESHOLD = 0.44
FACE_ARCFACE_MIN_GATE = 0.38
FACE_MARGIN_RECOVERY_MIN_SIM = 0.35
FACE_MARGIN_RECOVERY_MIN_ARC = 0.31
FACE_MARGIN_RECOVERY_MIN_DELTA = 0.16
FACE_PROFILE_RECOVERY_MIN_DELTA = 0.13
FACE_PROFILE_RECOVERY_MIN_RATIO = 1.50
MARGIN_AMBIGUITY_THRESHOLD = 0.08
SOFTMAX_TEMPERATURE = 0.08

# Etichetta ufficiale per immagini fuori distribuzione / drift / non coerenti
UNKNOWN_LABEL = "sconosciuto"

# Configurazione Gemini Vision API ("Tecnologia mai vista": Immagini nel Prompt)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_VISION_MODEL = os.environ.get("GEMINI_VISION_MODEL", "gemini-flash-lite-latest").strip()

# Metadata descrittivi per i soggetti demo pre-caricati (opzionali per soggetti aggiunti live)
SUBJECT_DISPLAY_META = {
    "kitsune_neon": {
        "display_name": "Kitsune Neon",
        "category": "Mascotte 3D Cyberpunk",
        "brand_notes": "Volpe robotica bianca e arancione, visiera ciano luminosa, sciarpa techwear arancione.",
    },
    "mokabot": {
        "display_name": "MokaBot",
        "category": "Mascotte Tech / Coffee",
        "brand_notes": "Robot espresso sferico verde menta e ottone, occhi ambra tondi, camino vapore superiore.",
    },
    "capitano_micio": {
        "display_name": "Capitano Micio",
        "category": "Personaggio Brand / Plush",
        "brand_notes": "Gatto calico in tuta spaziale bianca e oro, casco trasparente, stella rossa sul petto.",
    },
    "volt_sneaker": {
        "display_name": "VoltZero Sneaker",
        "category": "Prodotto Merch Creator",
        "brand_notes": "Sneaker high-top nero opaco con suola geometrica verde lime fluo e saetta laterale.",
    },
    "ragazza_italiana": {
        "display_name": "Ragazza Italiana (Virtual Character)",
        "category": "Personaggio AI — Ritratto (Face Identity)",
        "brand_notes": "Virtual influencer AI mediterranea: capelli castano scuro, sopracciglia scure definite, occhi nocciola/castani, carnagione calda.",
    },
    "ragazza_nordica": {
        "display_name": "Ragazza Nordica (Virtual Character)",
        "category": "Personaggio AI — Ritratto (Face Identity)",
        "brand_notes": "Virtual influencer AI nordica: capelli biondi chiari, occhi chiari, carnagione porcellana/rosata, lineamenti delicati.",
    },
}

# Metadati del team
TEAM_INFO = {
    "project_name": "CreatorID",
    "tagline": "Comparatore di Immagini AI & Subject Consistency Lab",
    "members": ["Amerigo Di Maria", "Rubak Kannankara", "Alessio Alaimo"],
    "course": "Deep Learning, Unsupervised Learning e AI Generativa — ITS Digital Academy a.a. 2026/2027",
}
