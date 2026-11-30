"""
Motore multi-backbone di estrazione visual embeddings normalizzati L2:
  0. Baseline Handcrafted (192-D): Istogrammi HSV + Griglia cromatica 4x4 + HOG/gradienti bordo
  1. ResNet-50 (2048-D): CNN supervisionata pre-addestrata su ImageNet (transfer learning classico)
  2. DINOv2-small (384-D + 16x16 Patch Tokens): Vision Transformer Self-Supervised (identità geometrica & patch heatmap)
  3. CLIP ViT-B/32 (512-D + Zero-Shot Style Probes): Encoder multimodale contrastive (invarianza cross-style)
  4. Fusion (896-D): Fusione pesata L2-unitaria DINOv2 + CLIP (Source of Truth)
"""
import math
import time
from typing import Dict, Any, Tuple, List, Optional

import numpy as np
import torch
from PIL import Image

from src.config import (
    DINOV2_MODEL_ID,
    CLIP_MODEL_ID,
    RESNET50_MODEL_ID,
    FUSION_WEIGHT_DINO,
    FUSION_WEIGHT_CLIP,
)

DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

# Probe zero-shot per analisi semantica dello stile e dell'illuminazione (CLIP)
STYLE_PROBES = [
    ("3D Studio Render", "a clean 3D rendered mascot or product shot on a studio background"),
    ("2D Anime / Illustrazione", "a vibrant 2D anime, comic book, vector poster or flat illustration"),
    ("Acquerello / Pittura", "a hand-painted watercolor, storybook or concept art painting"),
    ("Foto Scena / Lifestyle", "a real-world photograph or cinematic lifestyle scene with environment"),
    ("Artefatto / Glitch Astratto", "an abstract corrupted glitch image with distorted surreal patterns and no object"),
]

LIGHTING_PROBES = [
    ("Luce Studio Neutra", "bright even neutral white or gray studio lighting"),
    ("Neon / Notturno Cyberpunk", "dark rainy night scene with glowing neon blue, purple and pink lights"),
    ("Luce Calda / Golden Hour", "warm cozy indoor sunset or golden hour sunlight"),
    ("Spotlight Drammatico", "dark moody dramatic studio spotlight or outer space rim lighting"),
    ("Esterno Diurno", "natural outdoor daylight scene"),
]


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return (vec / (norm + 1e-12)).astype(np.float32)


def extract_baseline_embedding(img: Image.Image) -> np.ndarray:
    """
    Baseline Classica Handcrafted (192-D) in puro NumPy/PIL:
      - 32-D: Istogramma HSV globale (16 H, 8 S, 8 V)
      - 96-D: Statistiche RGB (media + std) su griglia spaziale 4x4 (16 celle x 6)
      - 48-D: Istogramma orientamenti gradiente (HOG-like: 8 bin su griglia 2x2 + 16 bin globali)
      - 16-D: Densità di bordo, contrasto locale e statistiche di luminanza
    Cattura colore e layout grezzo ma soffre i cambi di sfondo/stile/illuminazione.
    """
    img_128 = img.resize((128, 128), Image.Resampling.BILINEAR)
    rgb = np.asarray(img_128, dtype=np.float32) / 255.0

    # 1. Istogramma HSV (32-D)
    hsv = np.asarray(img_128.convert("HSV"), dtype=np.float32) / 255.0
    h_hist, _ = np.histogram(hsv[:, :, 0], bins=16, range=(0.0, 1.0))
    s_hist, _ = np.histogram(hsv[:, :, 1], bins=8, range=(0.0, 1.0))
    v_hist, _ = np.histogram(hsv[:, :, 2], bins=8, range=(0.0, 1.0))
    hsv_feat = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32)
    hsv_feat = hsv_feat / (hsv_feat.sum() + 1e-12) * 3.0

    # 2. Griglia spaziale RGB 4x4 (96-D)
    grid_feats = []
    step = 32
    for r in range(4):
        for c in range(4):
            patch = rgb[r * step:(r + 1) * step, c * step:(c + 1) * step, :]
            grid_feats.append(patch.mean(axis=(0, 1)))
            grid_feats.append(patch.std(axis=(0, 1)))
    grid_feat = np.concatenate(grid_feats).astype(np.float32)

    # 3. Gradienti / HOG-like (48-D)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) % np.pi)  # [0, pi)

    hog_parts = []
    for r in range(2):
        for c in range(2):
            m_cell = mag[r * 64:(r + 1) * 64, c * 64:(c + 1) * 64]
            a_cell = ang[r * 64:(r + 1) * 64, c * 64:(c + 1) * 64]
            hist_c, _ = np.histogram(a_cell, bins=8, range=(0.0, np.pi), weights=m_cell)
            hog_parts.append(hist_c / (hist_c.sum() + 1e-12))
    hog_global, _ = np.histogram(ang, bins=16, range=(0.0, np.pi), weights=mag)
    hog_global = hog_global / (hog_global.sum() + 1e-12)
    hog_feat = np.concatenate(hog_parts + [hog_global]).astype(np.float32) * 2.0

    # 4. Statistiche spettrali/bordo/contrasto (16-D)
    edge_q = np.quantile(mag, [0.25, 0.5, 0.75, 0.90, 0.98])
    lum_q = np.quantile(gray, [0.1, 0.25, 0.5, 0.75, 0.9])
    sat_stats = np.array([
        float(hsv[:, :, 1].mean()),
        float(hsv[:, :, 1].std()),
        float(mag.mean()),
        float(mag.std()),
        float((mag > 0.15).mean()),
        float((gray < 0.15).mean()),
    ], dtype=np.float32)
    extra_feat = np.concatenate([edge_q, lum_q, sat_stats]).astype(np.float32)

    raw = np.concatenate([hsv_feat, grid_feat, hog_feat, extra_feat])
    return _l2_normalize(raw)


def fuse_dino_clip(
    dino_emb: np.ndarray,
    clip_emb: np.ndarray,
    w_dino: float = FUSION_WEIGHT_DINO,
    w_clip: float = FUSION_WEIGHT_CLIP,
) -> np.ndarray:
    """
    Fusione unitaria esatta:
    Se ||e_dino||=1 e ||e_clip||=1 e w_dino + w_clip = 1, allora:
      e_fused = [sqrt(w_dino) * e_dino, sqrt(w_clip) * e_clip]
    ha norma unitaria e cos(A, B) = w_dino * cos_dino(A, B) + w_clip * cos_clip(A, B).
    """
    d = _l2_normalize(dino_emb)
    c = _l2_normalize(clip_emb)
    fused = np.concatenate([math.sqrt(w_dino) * d, math.sqrt(w_clip) * c]).astype(np.float32)
    return _l2_normalize(fused)


class VisionEmbeddingEngine:
    """Gestore lazy-loaded dei 3 backbone Deep Learning + Baseline Handcrafted."""

    def __init__(self) -> None:
        self._dino_proc = None
        self._dino_model = None
        self._clip_proc = None
        self._clip_model = None
        self._resnet_proc = None
        self._resnet_model = None
        self._style_text_embs: Optional[np.ndarray] = None
        self._lighting_text_embs: Optional[np.ndarray] = None

    def _load_dinov2(self):
        if self._dino_model is None:
            from transformers import AutoImageProcessor, AutoModel
            self._dino_proc = AutoImageProcessor.from_pretrained(DINOV2_MODEL_ID)
            self._dino_model = AutoModel.from_pretrained(DINOV2_MODEL_ID).to(DEVICE).eval()
        return self._dino_proc, self._dino_model

    def _load_clip(self):
        if self._clip_model is None:
            from transformers import CLIPProcessor, CLIPModel
            self._clip_proc = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
            self._clip_model = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(DEVICE).eval()
        return self._clip_proc, self._clip_model

    def _load_resnet50(self):
        if self._resnet_model is None:
            from transformers import AutoImageProcessor, AutoModel
            self._resnet_proc = AutoImageProcessor.from_pretrained(RESNET50_MODEL_ID)
            self._resnet_model = AutoModel.from_pretrained(RESNET50_MODEL_ID).to(DEVICE).eval()
        return self._resnet_proc, self._resnet_model

    def _ensure_clip_probes(self):
        if self._style_text_embs is not None and self._lighting_text_embs is not None:
            return
        proc, model = self._load_clip()

        def _encode_texts(texts: List[str]) -> np.ndarray:
            inputs = proc(text=texts, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
            with torch.no_grad():
                out = model.get_text_features(**inputs)
                if not isinstance(out, torch.Tensor):
                    out = out.pooler_output if hasattr(out, "pooler_output") else out[0]
            arr = out.detach().cpu().numpy().astype(np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
            return arr / norms

        self._style_text_embs = _encode_texts([p[1] for p in STYLE_PROBES])
        self._lighting_text_embs = _encode_texts([p[1] for p in LIGHTING_PROBES])

    def extract_dinov2(self, img: Image.Image, return_patches: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Estrae embedding globale DINOv2 (384-D) e opzionalmente i patch tokens (N_patch, 384) normalizzati L2."""
        proc, model = self._load_dinov2()
        inputs = proc(images=img, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs = model(**inputs)
        tokens = outputs.last_hidden_state.squeeze(0).detach().cpu().numpy().astype(np.float32)
        cls_emb = _l2_normalize(tokens[0])
        if not return_patches:
            return cls_emb, None
        patches = tokens[1:]  # (256, 384) per 224x224 con patch 14x14
        p_norms = np.linalg.norm(patches, axis=1, keepdims=True) + 1e-12
        patches_norm = (patches / p_norms).astype(np.float32)
        return cls_emb, patches_norm

    def extract_clip(self, img: Image.Image) -> np.ndarray:
        """Estrae embedding multimodale CLIP ViT-B/32 (512-D) normalizzato L2."""
        proc, model = self._load_clip()
        inputs = proc(images=img, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            feats = model.get_image_features(**inputs)
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output if hasattr(feats, "pooler_output") else feats[0]
        arr = feats.squeeze(0).detach().cpu().numpy().astype(np.float32)
        return _l2_normalize(arr)

    def extract_resnet50(self, img: Image.Image) -> np.ndarray:
        """Estrae embedding CNN ResNet-50 (2048-D) normalizzato L2."""
        proc, model = self._load_resnet50()
        inputs = proc(images=img, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs = model(**inputs)
        pooled = outputs.pooler_output.squeeze().detach().cpu().numpy().astype(np.float32)
        return _l2_normalize(pooled)

    def analyze_semantic_attributes(self, clip_emb: np.ndarray) -> Dict[str, Any]:
        """Decompone semanticamente l'immagine (stile e illuminazione) via zero-shot CLIP probing."""
        self._ensure_clip_probes()
        c = _l2_normalize(clip_emb)

        style_sims = self._style_text_embs @ c
        style_exp = np.exp((style_sims - np.max(style_sims)) / 0.07)
        style_probs = style_exp / np.sum(style_exp)
        top_s = int(np.argmax(style_probs))

        light_sims = self._lighting_text_embs @ c
        light_exp = np.exp((light_sims - np.max(light_sims)) / 0.07)
        light_probs = light_exp / np.sum(light_exp)
        top_l = int(np.argmax(light_probs))

        return {
            "dominant_style": STYLE_PROBES[top_s][0],
            "style_confidence": round(float(style_probs[top_s]), 4),
            "style_scores": {
                STYLE_PROBES[i][0]: round(float(style_probs[i]), 4) for i in range(len(STYLE_PROBES))
            },
            "dominant_lighting": LIGHTING_PROBES[top_l][0],
            "lighting_confidence": round(float(light_probs[top_l]), 4),
            "lighting_scores": {
                LIGHTING_PROBES[i][0]: round(float(light_probs[i]), 4) for i in range(len(LIGHTING_PROBES))
            },
            "glitch_risk_score": round(float(style_probs[-1]), 4),
        }

    def compute_patch_similarity_grid(
        self,
        query_patches: np.ndarray,
        ref_patches: np.ndarray,
    ) -> Tuple[np.ndarray, float, float]:
        """
        Calcola per ogni patch spaziale dell'immagine generata la massima similarità cosenica
        rispetto a tutte le patch dell'immagine di riferimento.
        Restituisce (griglia 2D HxW, media top-30% patch foreground, copertura patch > 0.55).
        """
        # Matrix multiply: (N_q, 384) @ (384, N_r) -> (N_q, N_r)
        sim_mat = query_patches @ ref_patches.T
        best_per_patch = np.max(sim_mat, axis=1)  # (N_q,)

        n_patches = len(best_per_patch)
        side = int(round(math.sqrt(n_patches)))
        if side * side == n_patches:
            grid = best_per_patch.reshape(side, side)
        else:
            side = int(math.floor(math.sqrt(n_patches)))
            grid = best_per_patch[:side * side].reshape(side, side)

        top_k = max(1, int(0.30 * len(best_per_patch)))
        top_fg_sim = float(np.mean(np.sort(best_per_patch)[-top_k:]))
        matched_coverage = float(np.mean(best_per_patch >= 0.55))
        return grid, top_fg_sim, matched_coverage

    def extract_all(
        self,
        img: Image.Image,
        include_resnet: bool = True,
        include_patches: bool = False,
    ) -> Dict[str, Any]:
        """Estrae tutti gli embedding e misura i tempi di inferenza per backbone (performance analysis)."""
        timings_ms: Dict[str, float] = {}

        t0 = time.perf_counter()
        emb_base = extract_baseline_embedding(img)
        timings_ms["baseline"] = round((time.perf_counter() - t0) * 1000.0, 2)

        t0 = time.perf_counter()
        emb_dino, patches = self.extract_dinov2(img, return_patches=include_patches)
        timings_ms["dinov2"] = round((time.perf_counter() - t0) * 1000.0, 2)

        t0 = time.perf_counter()
        emb_clip = self.extract_clip(img)
        timings_ms["clip"] = round((time.perf_counter() - t0) * 1000.0, 2)

        emb_resnet = None
        if include_resnet:
            t0 = time.perf_counter()
            emb_resnet = self.extract_resnet50(img)
            timings_ms["resnet50"] = round((time.perf_counter() - t0) * 1000.0, 2)

        emb_fusion = fuse_dino_clip(emb_dino, emb_clip)
        timings_ms["fusion_total"] = round(timings_ms["dinov2"] + timings_ms["clip"], 2)

        return {
            "baseline": emb_base,
            "resnet50": emb_resnet,
            "dinov2": emb_dino,
            "clip": emb_clip,
            "fusion": emb_fusion,
            "dino_patches": patches,
            "timings_ms": timings_ms,
        }


# Singleton globale (Source of Truth)
_ENGINE: Optional[VisionEmbeddingEngine] = None


def get_engine() -> VisionEmbeddingEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = VisionEmbeddingEngine()
    return _ENGINE
