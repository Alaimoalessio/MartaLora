"""
Motore Face Identity & Analisi Tratti del Viso / Segni Distintivi:
  1. InsightFace buffalo_l (SCRFD det_10g + 5-point similarity alignment + ArcFace w600k_r50 512-D)
  2. MediaPipe Face Landmarker (478 landmark 3D su face crop ad alta risoluzione)
  3. Descrittore antropometrico geometrico (16 rapporti invarianti a posa/luce)
  4. Descrittore cromatico locale dentro la maschera viso (iride/occhi, sottotono guance CIELAB,
     contrasto sopracciglia, densità micro-segni/nei/lentiggini via Difference-of-Gaussians)
  5. Confronto multi-zona DINOv2 sul SOLO volto allineato 224x224:
     - Occhi & Sopracciglia
     - Naso & Zigomi
     - Bocca & Mascella
     - Contorno / Pelle & Segni Distintivi
  6. Visualizzazione dark-glass Face Mesh 478 punti + confronto volti allineati + micro-segni
"""
import atexit
import base64
import math
import time
from io import BytesIO
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union

import src.config as cfg  # garantisce MPLCONFIGDIR
import cv2
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FACE_MODELS_DIR = cfg.ROOT_DIR / ".face_models"
MP_TASK_PATH = FACE_MODELS_DIR / "face_landmarker.task"

# Soglia minima di confidenza per instradare automaticamente sulla pipeline Face Identity
FACE_DET_MIN_SCORE = 0.55
FACE_MIN_SIDE_PX = 20

# Pesi di fusione nella pipeline Face Identity:
# ArcFace puro (92%) + Tratti locali MediaPipe-478 (8%).
# Face-DINOv2 (0% nel gate decisionale) resta dedicato al 100% a Patch Heatmap e 4-Zone Breakdown,
# eliminando l'inflazione cross-person (~0.78) che causava falsi positivi su volti diversi/figure intere!
FACE_WEIGHT_ARCFACE = 0.92
FACE_WEIGHT_FACEDINO = 0.00
FACE_WEIGHT_TRAITS = 0.08

# Indici landmark MediaPipe (478 punti con iridi 468..477)
LEFT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LEFT_BROW = [70, 63, 105, 66, 107]
RIGHT_BROW = [300, 293, 334, 296, 336]
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
             400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
NOSE_BRIDGE = [168, 6, 197, 195, 5, 4, 1]
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]
LEFT_CHEEK_PTS = [116, 117, 118, 123, 50, 101, 205]
RIGHT_CHEEK_PTS = [345, 346, 347, 352, 280, 330, 425]

GEOM_TRAIT_NAMES = [
    "Spaziatura Occhi / Zigomi",
    "Proporzione Altezza / Larghezza Viso",
    "Rapporto Mascella / Zigomi",
    "Taglio Occhio Sinistro (H/W)",
    "Taglio Occhio Destro (H/W)",
    "Inclinazione Cantale Occhi",
    "Altezza Sopracciglia",
    "Arco Sopraccigliare",
    "Lunghezza Naso",
    "Larghezza Narici",
    "Proiezione Punta Naso (3D)",
    "Lunghezza Filtro Naso-Labbra",
    "Larghezza Bocca",
    "Pienezza Labbra",
    "Proporzione Mento",
    "Rapporto Parte Alta / Bassa Viso",
]


def _l2(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / (n + 1e-12)).astype(np.float32)


def fuse_face_embeddings(
    arcface_emb: np.ndarray,
    facedino_emb: np.ndarray,
    traits_emb: np.ndarray,
    w_arc: float = FACE_WEIGHT_ARCFACE,
    w_dino: float = FACE_WEIGHT_FACEDINO,
    w_traits: float = FACE_WEIGHT_TRAITS,
) -> np.ndarray:
    """Fusione unitaria L2 esatta per la pipeline Face Identity."""
    a = _l2(arcface_emb)
    d = _l2(facedino_emb)
    t = _l2(traits_emb)
    vec = np.concatenate([
        math.sqrt(w_arc) * a,
        math.sqrt(w_dino) * d,
        math.sqrt(w_traits) * t,
    ]).astype(np.float32)
    return _l2(vec)


def _sample_patch_lab(rgb_img: np.ndarray, pts_px: np.ndarray, radius: int = 5) -> np.ndarray:
    """Campiona il colore CIELAB mediano in una ROI attorno a punti landmark specifici."""
    h, w, _ = rgb_img.shape
    lab = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB).astype(np.float32)
    samples = []
    for x, y in pts_px:
        ix, iy = int(round(x)), int(round(y))
        x0, x1 = max(0, ix - radius), min(w, ix + radius + 1)
        y0, y1 = max(0, iy - radius), min(h, iy + radius + 1)
        if x1 > x0 and y1 > y0:
            samples.append(lab[y0:y1, x0:x1].reshape(-1, 3))
    if not samples:
        return np.array([128.0, 128.0, 128.0], dtype=np.float32)
    all_px = np.vstack(samples)
    return np.median(all_px, axis=0).astype(np.float32)


def _describe_iris_color(lab_iris: np.ndarray, rgb_iris: np.ndarray) -> str:
    r, g, b = float(rgb_iris[0]), float(rgb_iris[1]), float(rgb_iris[2])
    L, a, b_lab = float(lab_iris[0]), float(lab_iris[1]) - 128.0, float(lab_iris[2]) - 128.0
    if L < 72:
        return "Castano scuro / Nero"
    if b_lab < -4.0 or (b > r + 10 and b >= g):
        return "Azzurro / Grigio-blu"
    if g > r + 4 and b_lab < 8.0:
        return "Verde / Nocciola chiaro"
    if L > 115 and abs(a) < 8 and abs(b_lab) < 10:
        return "Grigio / Chiaro"
    return "Castano / Nocciola caldo"


def _describe_skin_undertone(lab_skin: np.ndarray) -> str:
    L = float(lab_skin[0])
    a = float(lab_skin[1]) - 128.0
    b = float(lab_skin[2]) - 128.0
    tone = (
        "Chiara / Porcellana" if L > 185
        else ("Medio-chiara" if L > 152 else ("Olivastra / Ambrata" if L > 105 else "Ebano / Scura calda"))
    )
    under = "sottotono caldo/dorato" if b > a + 4.5 else ("sottotono freddo/rosato" if a >= b - 1.0 else "sottotono neutro")
    return f"{tone} ({under})"


def _sample_hair_lab(rgb_crop: np.ndarray, lm_px: np.ndarray) -> Optional[np.ndarray]:
    """Campiona il colore CIELAB dei capelli ancorato ai landmark fronte/tempie (zero sfondo/abiti)."""
    if lm_px is None or len(lm_px) < 468:
        return None
    h, w, _ = rgb_crop.shape
    forehead = lm_px[10]
    chin = lm_px[152]
    fh = max(10.0, float(np.linalg.norm(chin - forehead)))
    l_temp = lm_px[234]
    r_temp = lm_px[454]
    pts = np.array([
        [forehead[0], max(4.0, forehead[1] - 0.16 * fh)],
        [forehead[0] - 0.16 * fh, max(4.0, forehead[1] - 0.12 * fh)],
        [forehead[0] + 0.16 * fh, max(4.0, forehead[1] - 0.12 * fh)],
        [max(4.0, l_temp[0] - 0.10 * fh), max(4.0, l_temp[1] - 0.14 * fh)],
        [min(w - 5.0, r_temp[0] + 0.10 * fh), max(4.0, r_temp[1] - 0.14 * fh)],
    ], dtype=np.float32)
    return _sample_patch_lab(rgb_crop, pts, radius=8)


def _describe_hair_color(lab_hair: Optional[np.ndarray]) -> str:
    if lab_hair is None:
        return "N/D"
    L = float(lab_hair[0])
    a = float(lab_hair[1]) - 128.0
    b = float(lab_hair[2]) - 128.0
    if L > 155:
        return "Biondo chiaro / Platino" if b < 22 else "Biondo dorato"
    if a > 12.0 and b > 14.0:
        return "Rosso / Rame"
    if L > 95 and b > 16.0:
        return "Castano ramato / Biondo scuro"
    if L < 52:
        return "Nero / Castano scurissimo"
    return "Castano scuro / Bruno"


def _estimate_pose_from_5kps(kps: np.ndarray) -> Tuple[float, float, bool, str]:
    """
    Stima yaw (asimmetria profilo) e pitch (inclinazione testa su/giù) dai 5 landmark canonici:
    [occhio_sx, occhio_dx, punta_naso, bocca_sx, bocca_dx].
    Restituisce (yaw_asymmetry, pitch_ratio, is_profile_pose, pose_label).
    """
    le, re, nose, lm, rm = kps
    dl = abs(float(nose[0] - le[0]))
    dr = abs(float(re[0] - nose[0]))
    yaw_asym = abs(dl - dr) / max(1.0, dl + dr)
    eye_y = 0.5 * float(le[1] + re[1])
    mouth_y = 0.5 * float(lm[1] + rm[1])
    pitch_ratio = float(nose[1] - eye_y) / max(1.0, mouth_y - eye_y)
    is_profile = bool((yaw_asym >= 0.36) or (pitch_ratio >= 0.60) or (pitch_ratio <= 0.36))
    if yaw_asym >= 0.55:
        pose_label = "Profilo laterale"
    elif yaw_asym >= 0.36:
        pose_label = "Tre quarti / Profilo"
    elif pitch_ratio >= 0.60:
        pose_label = "Viso chino verso il basso"
    elif pitch_ratio <= 0.36:
        pose_label = "Viso rivolto verso l'alto"
    else:
        pose_label = "Frontale"
    return round(float(yaw_asym), 3), round(float(pitch_ratio), 3), is_profile, pose_label


def pose_mirror_arcface_sim(
    q_info: Dict[str, Any],
    ref_vecs: np.ndarray,
    mirror_discount: float = 0.96,
    eq_discount: float = 0.98,
) -> Union[float, np.ndarray]:
    """
    Calcola la similarità ArcFace 512-D resistente a:
      - Selfie allo specchio e profili opposti destra/sinistra: max(orig, 0.96 * flip)
      - Controluce / buio estremo (L* < 105): recupera contrasto locale via CLAHE (0.98 * eq)
      - Profili e pose estreme: ri-allineamento 5-punti guidato da MediaPipe 478 (0.99 * mp)
    Supporta sia un singolo vettore (512,) sia una matrice (N, 512).
    """
    q_orig = q_info["arcface"]
    q_flip = q_info.get("arcface_flip")
    q_eq = q_info.get("arcface_eq")
    q_eq_flip = q_info.get("arcface_eq_flip")
    q_mp = q_info.get("arcface_mp")
    q_mp_flip = q_info.get("arcface_mp_flip")

    best = ref_vecs @ q_orig
    if q_flip is not None:
        best = np.maximum(best, mirror_discount * (ref_vecs @ q_flip))
    if q_eq is not None:
        best = np.maximum(best, eq_discount * (ref_vecs @ q_eq))
    if q_eq_flip is not None:
        best = np.maximum(best, mirror_discount * eq_discount * (ref_vecs @ q_eq_flip))
    if q_mp is not None:
        best = np.maximum(best, 0.99 * (ref_vecs @ q_mp))
    if q_mp_flip is not None:
        best = np.maximum(best, 0.99 * mirror_discount * (ref_vecs @ q_mp_flip))
    return float(best) if np.ndim(best) == 0 else best.astype(np.float32)


def _detect_distinctive_skin_marks(
    rgb_crop: np.ndarray,
    lm_px: np.ndarray,
) -> Tuple[List[Tuple[float, float, float]], float]:
    """
    Rileva micro-segni distintivi locali (nei, lentiggini, fossette scure) strettamente dentro
    la maschera delle guance e del ponte nasale (escludendo occhi, sopracciglia, narici e bocca)
    usando un filtro Difference-of-Gaussians (DoG).
    Restituisce (lista di (nx, ny, intensità) normalizzati su crop, densità di micro-texture).
    """
    h, w, _ = rgb_crop.shape
    mask = np.zeros((h, w), dtype=np.uint8)

    # Poligono ovale viso
    oval_pts = lm_px[FACE_OVAL].astype(np.int32)
    cv2.fillPoly(mask, [oval_pts], 255)
    # Riduci leggermente il bordo esterno (evita ombre di contorno capelli)
    kernel = np.ones((15, 15), np.uint8)
    mask = cv2.erode(mask, kernel, iterations=1)

    # Escludi occhi, sopracciglia, labbra e zona narici
    for poly_idx, dil in [
        (LEFT_EYE_CONTOUR, 18),
        (RIGHT_EYE_CONTOUR, 18),
        (LEFT_BROW, 20),
        (RIGHT_BROW, 20),
        (LIPS_OUTER, 20),
        ([1, 2, 98, 327, 129, 358], 16),
    ]:
        pts = lm_px[poly_idx].astype(np.int32)
        hull = cv2.convexHull(pts)
        excl = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(excl, hull, 255)
        excl = cv2.dilate(excl, np.ones((dil, dil), np.uint8), iterations=1)
        mask[excl > 0] = 0

    skin_pixels = int(np.sum(mask > 0))
    if skin_pixels < 200:
        return [], 0.0

    # Canale L* per rilevare macchioline/nei/lentiggini scure rispetto alla pelle locale
    lab = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[:, :, 0]
    g_small = cv2.GaussianBlur(L, (5, 5), 1.0)
    g_large = cv2.GaussianBlur(L, (21, 21), 5.0)
    # Positivo dove c'è un punto localmente più scuro della pelle circostante (neo / lentiggine)
    dog = (g_large - g_small) * (mask > 0)

    valid_vals = dog[mask > 0]
    std_dog = float(np.std(valid_vals))
    thresh = max(8.5, float(np.mean(valid_vals) + 2.8 * std_dog))

    spot_bin = ((dog > thresh) & (mask > 0)).astype(np.uint8)
    num_labels, labels_im, stats, centroids = cv2.connectedComponentsWithStats(spot_bin, connectivity=8)

    marks: List[Tuple[float, float, float]] = []
    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if 3 <= area <= 110:
            cx, cy = float(centroids[cid][0]), float(centroids[cid][1])
            strength = float(np.max(dog[labels_im == cid]))
            marks.append((cx / w, cy / h, strength))

    marks.sort(key=lambda t: t[2], reverse=True)
    marks = marks[:12]
    texture_density = float(np.clip(len(marks) / 12.0, 0.0, 1.0))
    return marks, texture_density


class FaceIdentityEngine:
    """Gestore singleton per InsightFace buffalo_l + MediaPipe Face Landmarker 478 punti."""

    def __init__(self) -> None:
        self._fa = None
        self._mp_landmarker = None

    def _get_face_analysis(self):
        if self._fa is None:
            from insightface.app import FaceAnalysis
            self._fa = FaceAnalysis(
                name="buffalo_l",
                root=str(FACE_MODELS_DIR),
                allowed_modules=["detection", "recognition"],
                providers=["CPUExecutionProvider"],
            )
            self._fa.prepare(ctx_id=-1, det_size=(640, 640))
        return self._fa

    def _get_mediapipe_landmarker(self):
        if self._mp_landmarker is None and MP_TASK_PATH.is_file():
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
            options = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(MP_TASK_PATH)),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.35,
                min_face_presence_confidence=0.35,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self._mp_landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        return self._mp_landmarker

    def _make_padded_face_crop(
        self,
        rgb_arr: np.ndarray,
        bbox: np.ndarray,
        out_size: int = 384,
        scale_factor: float = 1.65,
        enhance_small: bool = False,
    ) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
        h, w, _ = rgb_arr.shape
        x1, y1, x2, y2 = [float(v) for v in bbox]
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        side = max(bw, bh) * scale_factor
        nx1 = max(0, int(round(cx - side * 0.5)))
        ny1 = max(0, int(round(cy - side * 0.54)))
        nx2 = min(w, int(round(cx + side * 0.5)))
        ny2 = min(h, int(round(cy + side * 0.46)))
        crop = rgb_arr[ny1:ny2, nx1:nx2]
        if crop.size == 0:
            crop = rgb_arr
            nx1, ny1, nx2, ny2 = 0, 0, w, h
        pil_crop = Image.fromarray(crop, mode="RGB")
        # Padding quadrato per non distorcere i rapporti geometrici
        cw, ch = pil_crop.size
        sq = max(cw, ch)
        canvas = Image.new("RGB", (sq, sq), (16, 20, 30))
        canvas.paste(pil_crop, ((sq - cw) // 2, (sq - ch) // 2))
        resized = canvas.resize((out_size, out_size), Image.Resampling.LANCZOS)
        # Mild unsharp mask SOLO quando il volto nativo è piccolo (figura intera < 110px)
        if enhance_small and min(bw, bh) < 110.0:
            arr_u = np.asarray(resized, dtype=np.uint8)
            blur = cv2.GaussianBlur(arr_u, (0, 0), sigmaX=1.2)
            sharp = cv2.addWeighted(arr_u, 1.32, blur, -0.32, 0)
            resized = Image.fromarray(sharp, mode="RGB")
        return resized, (nx1, ny1, nx2, ny2)

    def _detect_primary_face(self, bgr: np.ndarray, fa) -> Optional[Tuple[Any, np.ndarray, np.ndarray, float]]:
        """
        Stage 1 multi-scala per figure intere:
          1a) Rilevamento su immagine completa.
          1b) Se nessun volto trovato (o volto molto distante con score incerto) su immagine verticale/grande,
              esegue zoom automatico sulla metà superiore (dove si trova il viso nelle foto a figura intera!)
              e rimappa bbox + keypoints alle coordinate originali.
        """
        h, w, _ = bgr.shape

        def _pick_best(faces_list, offset_x=0, offset_y=0):
            valid = []
            for f in faces_list:
                score = float(getattr(f, "det_score", 0.0))
                bx1, by1, bx2, by2 = [float(v) for v in f.bbox]
                bw, bh = max(0.0, bx2 - bx1), max(0.0, by2 - by1)
                if score >= FACE_DET_MIN_SCORE and min(bw, bh) >= FACE_MIN_SIDE_PX:
                    bbox_orig = np.array([bx1 + offset_x, by1 + offset_y, bx2 + offset_x, by2 + offset_y], dtype=np.float32)
                    kps_orig = np.asarray(f.kps, dtype=np.float32) + np.array([offset_x, offset_y], dtype=np.float32)
                    valid.append((bw * bh * score, f, bbox_orig, kps_orig, score))
            if not valid:
                return None
            valid.sort(key=lambda it: it[0], reverse=True)
            _, best_f, best_bbox, best_kps, best_sc = valid[0]
            return best_f, best_bbox, best_kps, best_sc

        res1 = _pick_best(fa.get(bgr))
        if res1 is not None:
            _, b1, _, sc1 = res1
            if sc1 >= 0.70 and min(b1[2] - b1[0], b1[3] - b1[1]) >= 48.0:
                return res1

        # Pass 1b: Zoom sulla fascia superiore (55% alto) per catturare visi lontani a figura intera
        upper_h = max(64, int(round(h * 0.58)))
        upper_bgr = bgr[:upper_h, :]
        # Se la fascia superiore è piccola, ingrandisci leggermente per SCRFD
        scale_up = 1.0
        if max(upper_bgr.shape[:2]) < 640:
            scale_up = 640.0 / max(upper_bgr.shape[:2])
            upper_in = cv2.resize(upper_bgr, (int(w * scale_up), int(upper_h * scale_up)), interpolation=cv2.INTER_CUBIC)
        else:
            upper_in = upper_bgr

        res_up = _pick_best(fa.get(upper_in))
        if res_up is not None:
            f_u, b_u, k_u, sc_u = res_up
            b_u = b_u / scale_up
            k_u = k_u / scale_up
            if res1 is None or sc_u > res1[3] + 0.03:
                return f_u, b_u, k_u, sc_u
        return res1

    def _extract_mediapipe_traits(self, padded_face_pil: Image.Image) -> Dict[str, Any]:
        """Estrae 478 landmark 3D, 16 rapporti antropometrici e tratti locali (iride, pelle, sopracciglia, segni)."""
        landmarker = self._get_mediapipe_landmarker()
        rgb = np.asarray(padded_face_pil.convert("RGB"), dtype=np.uint8)
        h, w, _ = rgb.shape

        if landmarker is None:
            return {
                "landmarks_detected": False,
                "landmarks_px": None,
                "geom_ratios": np.zeros(16, dtype=np.float32),
                "traits_vector": np.zeros(29, dtype=np.float32),
                "trait_summary": {},
                "marks": [],
            }

        import mediapipe as mp
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = landmarker.detect(mp_img)
        if not res.face_landmarks:
            return {
                "landmarks_detected": False,
                "landmarks_px": None,
                "geom_ratios": np.zeros(16, dtype=np.float32),
                "traits_vector": np.zeros(29, dtype=np.float32),
                "trait_summary": {},
                "marks": [],
            }

        lms = res.face_landmarks[0]
        pts3 = np.array([[p.x * w, p.y * h, p.z * w] for p in lms], dtype=np.float32)
        pts2 = pts3[:, :2]

        def d2(i: int, j: int) -> float:
            return float(np.linalg.norm(pts2[i] - pts2[j]))

        # Centri occhio sinistro e destro + distanza inter-oculare (scala canonica)
        l_eye_c = pts2[LEFT_IRIS[0]] if len(pts2) > 477 else 0.5 * (pts2[33] + pts2[133])
        r_eye_c = pts2[RIGHT_IRIS[0]] if len(pts2) > 477 else 0.5 * (pts2[362] + pts2[263])
        iod = max(1.0, float(np.linalg.norm(r_eye_c - l_eye_c)))

        face_w = max(1.0, d2(234, 454))
        face_h = max(1.0, d2(10, 152))
        jaw_w = d2(172, 397)

        l_eye_w = max(1.0, d2(33, 133))
        l_eye_h = d2(159, 145)
        r_eye_w = max(1.0, d2(362, 263))
        r_eye_h = d2(386, 374)

        # Inclinazione cantale media normalizzata (positivo = occhi leggermente all'insù)
        l_tilt = (pts2[133][1] - pts2[33][1]) / l_eye_w
        r_tilt = (pts2[362][1] - pts2[263][1]) / r_eye_w
        eye_tilt = 0.5 * (l_tilt + r_tilt)

        # Sopracciglia: altezza e arco
        l_brow_h = (l_eye_c[1] - pts2[105][1]) / iod
        r_brow_h = (r_eye_c[1] - pts2[334][1]) / iod
        brow_height = 0.5 * (l_brow_h + r_brow_h)

        l_arch = ((0.5 * (pts2[70][1] + pts2[107][1])) - pts2[105][1]) / max(1.0, d2(70, 107))
        r_arch = ((0.5 * (pts2[300][1] + pts2[336][1])) - pts2[334][1]) / max(1.0, d2(300, 336))
        brow_arch = 0.5 * (l_arch + r_arch)

        # Naso, filtro, bocca, mento
        nose_len = d2(168, 1) / face_h
        nose_w = d2(129, 358) / iod
        eye_plane_z = 0.5 * (pts3[33][2] + pts3[263][2])
        nose_prot = (eye_plane_z - pts3[1][2]) / iod
        philtrum = d2(2, 0) / face_h
        mouth_w = d2(61, 291) / iod
        lip_full = d2(0, 17) / max(1.0, d2(61, 291))
        chin_len = d2(17, 152) / face_h
        upper_lower = d2(10, 168) / max(1.0, d2(168, 152))

        geom_raw = np.array([
            iod / face_w,
            face_h / face_w,
            jaw_w / face_w,
            l_eye_h / l_eye_w,
            r_eye_h / r_eye_w,
            eye_tilt,
            brow_height,
            brow_arch,
            nose_len,
            nose_w,
            nose_prot,
            philtrum,
            mouth_w,
            lip_full,
            chin_len,
            upper_lower,
        ], dtype=np.float32)

        # Centramento rispetto a medie antropometriche tipiche per aumentare discriminazione cosenica
        geom_prior_mean = np.array([
            0.44, 1.28, 0.78, 0.30, 0.30, 0.04, 0.32, 0.14,
            0.34, 0.56, 0.35, 0.09, 0.78, 0.34, 0.19, 0.48,
        ], dtype=np.float32)
        geom_prior_scale = np.array([
            0.05, 0.12, 0.08, 0.07, 0.07, 0.08, 0.07, 0.07,
            0.05, 0.08, 0.12, 0.03, 0.10, 0.09, 0.04, 0.08,
        ], dtype=np.float32)
        geom_z = np.clip((geom_raw - geom_prior_mean) / geom_prior_scale, -3.5, 3.5)

        # Tratti cromatici LOCALI (solo dentro la maschera viso — zero sfondo/vestiti!)
        # Campiona l'ANELLO COLORATO dell'iride (469..472, 474..477), escludendo il centro pupilla nero (468, 473)!
        if len(pts2) > 477:
            iris_ring_pts = np.vstack([pts2[LEFT_IRIS[1:]], pts2[RIGHT_IRIS[1:]]])
            # Punto intermedio tra centro pupilla e bordo iride (zona pigmentata più pura)
            l_mid = 0.55 * pts2[LEFT_IRIS[1:]] + 0.45 * pts2[LEFT_IRIS[0]]
            r_mid = 0.55 * pts2[RIGHT_IRIS[1:]] + 0.45 * pts2[RIGHT_IRIS[0]]
            iris_pts = np.vstack([l_mid, r_mid, iris_ring_pts])
        else:
            iris_pts = np.vstack([l_eye_c, r_eye_c])
        lab_iris = _sample_patch_lab(rgb, iris_pts, radius=2)
        iris_rgb_samples = []
        for ix, iy in iris_pts.astype(int):
            if 2 <= iy < h - 2 and 2 <= ix < w - 2:
                iris_rgb_samples.append(rgb[iy - 1:iy + 2, ix - 1:ix + 2].reshape(-1, 3))
        rgb_iris = np.median(np.vstack(iris_rgb_samples), axis=0) if iris_rgb_samples else np.array([90, 75, 65])

        cheek_pts = np.vstack([pts2[LEFT_CHEEK_PTS], pts2[RIGHT_CHEEK_PTS]])
        lab_skin = _sample_patch_lab(rgb, cheek_pts, radius=7)

        brow_pts = np.vstack([pts2[LEFT_BROW], pts2[RIGHT_BROW]])
        lab_brow = _sample_patch_lab(rgb, brow_pts, radius=4)

        forehead_pts = pts2[[10, 151, 9, 108, 337]]
        lab_forehead = _sample_patch_lab(rgb, forehead_pts, radius=6)
        brow_contrast = float(np.clip((lab_forehead[0] - lab_brow[0]) / 100.0, -0.5, 1.5))

        # Rilevamento segni distintivi locali (nei / lentiggini su guance e ponte naso)
        marks, marks_density = _detect_distinctive_skin_marks(rgb, pts2)

        # Descrittore cromatico locale centrato (10-D)
        local_color_feat = np.array([
            (lab_iris[0] - 95.0) / 45.0,
            (lab_iris[1] - 128.0) / 14.0,
            (lab_iris[2] - 128.0) / 16.0,
            (lab_skin[0] - 165.0) / 40.0,
            (lab_skin[1] - 140.0) / 10.0,
            (lab_skin[2] - 144.0) / 12.0,
            (lab_brow[0] - 90.0) / 45.0,
            (lab_brow[2] - 135.0) / 12.0,
            (brow_contrast - 0.55) / 0.35,
            (marks_density - 0.25) / 0.35,
        ], dtype=np.float32)
        local_color_feat = np.clip(local_color_feat, -3.5, 3.5)

        # Colore capelli ancorato ai landmark fronte/tempie (3-D CIELAB — bilanciato prima della norma L2!)
        lab_hair = _sample_hair_lab(rgb, pts2)
        if lab_hair is not None:
            hair_feat = np.clip(np.array([
                (lab_hair[0] - 90.0) / 55.0,
                (lab_hair[1] - 134.0) / 14.0,
                (lab_hair[2] - 140.0) / 18.0,
            ], dtype=np.float32), -3.5, 3.5)
        else:
            hair_feat = np.zeros(3, dtype=np.float32)

        # Vettore combinato tratti del viso (29-D: 16 geometria + 10 tratti locali + 3 hairline capelli)
        traits_vec = _l2(
            np.concatenate([geom_z * 0.70, local_color_feat * 1.15, hair_feat * 0.85]).astype(np.float32)
        )

        brow_desc = "Sopracciglia scure e definite" if brow_contrast > 0.65 else (
            "Sopracciglia medie" if brow_contrast > 0.35 else "Sopracciglia chiare / morbide"
        )
        face_shape = (
            "Viso allungato / ovale" if geom_raw[1] > 1.33
            else ("Viso tondo / morbido" if geom_raw[1] < 1.20 else "Viso ovale bilanciato")
        )

        trait_summary = {
            "iris_color": _describe_iris_color(lab_iris, rgb_iris),
            "skin_undertone": _describe_skin_undertone(lab_skin),
            "hair_color": _describe_hair_color(lab_hair),
            "eyebrow_profile": f"{brow_desc} (contrasto {brow_contrast:.2f})",
            "face_shape": f"{face_shape} (H/W={geom_raw[1]:.2f}, Mascella/Zigomi={geom_raw[2]:.2f})",
            "distinctive_marks_count": len(marks),
            "distinctive_marks_note": (
                f"{len(marks)} micro-segni locali rilevati (nei/lentiggini su guance/naso)"
                if len(marks) > 0
                else "Incarnato uniforme (nessun neo/lentiggine ad alto contrasto)"
            ),
            "geom_ratios_named": {
                GEOM_TRAIT_NAMES[i]: round(float(geom_raw[i]), 3) for i in range(len(GEOM_TRAIT_NAMES))
            },
        }

        return {
            "landmarks_detected": True,
            "landmarks_px": pts2,
            "geom_ratios": geom_raw,
            "geom_z": _l2(geom_z.astype(np.float32)),
            "traits_vector": traits_vec,
            "trait_summary": trait_summary,
            "marks": marks,
        }

    def analyze_image(self, img: Image.Image) -> Dict[str, Any]:
        """
        Pipeline Face Identity a 2 STADI con RITAGLIO ESPLICITO DEL VISO:
          - Stage 1: Rilevamento volto multi-scala (con zoom automatico fascia alta per figure intere).
          - Stage 2: Ritaglio esplicito del solo volto dall'immagine originale (2.2x bbox -> 512x512,
            con lieve nitidezza se nativo < 110px) e RI-RILEVAMENTO + RI-ALLINEAMENTO 5-punti + ArcFace 512-D
            strettamente SUL VOLTO RITAGLIATO (zero influenza da sfondo, vestiti o posa del corpo!).
        Se nessun volto umano affidabile è presente, restituisce has_face=False.
        """
        t0 = time.perf_counter()
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        h, w, _ = rgb.shape
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        fa = self._get_face_analysis()
        stage1 = self._detect_primary_face(bgr, fa)
        if stage1 is None:
            return {
                "has_face": False,
                "det_score": 0.0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        face1, bbox, kps1, det_score1 = stage1
        bw = float(bbox[2] - bbox[0])
        bh = float(bbox[3] - bbox[1])
        face_area_ratio = float((bw * bh) / max(1.0, float(w * h)))
        is_full_body = (face_area_ratio < 0.05) or (min(bw, bh) < 120.0)

        # STAGE 2: Ritaglio esplicito del viso ad alta risoluzione dall'immagine originale
        crop_512_pil, crop_box = self._make_padded_face_crop(
            rgb, bbox, out_size=512, scale_factor=2.15, enhance_small=is_full_body
        )
        crop_512_bgr = cv2.cvtColor(np.asarray(crop_512_pil, dtype=np.uint8), cv2.COLOR_RGB2BGR)

        from insightface.utils import face_align

        # Ri-rilevamento e ri-allineamento 5-punti SUL SOLO VOLTO RITAGLIATO!
        stage2_faces = fa.get(crop_512_bgr)
        stage2_realigned = False
        if stage2_faces:
            # Scegli il volto più centrato e affidabile dentro il ritaglio 512x512
            def _s2_rank(f):
                cx = 0.5 * (f.bbox[0] + f.bbox[2])
                cy = 0.5 * (f.bbox[1] + f.bbox[3])
                dist_c = math.hypot(cx - 256.0, cy - 256.0) / 256.0
                area_s2 = max(1.0, (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                return float(f.det_score) * area_s2 / (1.0 + dist_c)

            face2 = max(stage2_faces, key=_s2_rank)
            if float(face2.det_score) >= 0.50:
                arc_emb = _l2(np.asarray(face2.embedding, dtype=np.float32))
                kps2 = np.asarray(face2.kps, dtype=np.float32)
                kps_pose = kps2
                det_score = max(det_score1, float(face2.det_score))
                aligned_bgr = face_align.norm_crop(crop_512_bgr, landmark=kps2, image_size=224)
                aligned_112_bgr = face_align.norm_crop(crop_512_bgr, landmark=kps2, image_size=112)
                stage2_realigned = True
            else:
                arc_emb = _l2(np.asarray(face1.embedding, dtype=np.float32))
                kps_pose = kps1
                det_score = det_score1
                aligned_bgr = face_align.norm_crop(bgr, landmark=kps1, image_size=224)
                aligned_112_bgr = face_align.norm_crop(bgr, landmark=kps1, image_size=112)
        else:
            arc_emb = _l2(np.asarray(face1.embedding, dtype=np.float32))
            kps_pose = kps1
            det_score = det_score1
            aligned_bgr = face_align.norm_crop(bgr, landmark=kps1, image_size=224)
            aligned_112_bgr = face_align.norm_crop(bgr, landmark=kps1, image_size=112)

        yaw_asym, pitch_ratio, is_profile_pose, pose_label = _estimate_pose_from_5kps(kps_pose)

        # Pose-Mirror ArcFace (per selfie allo specchio & profili opposti) + Low-Light CLAHE recovery (L* < 105)
        rec_model = fa.models.get("recognition")
        arc_flip = None
        arc_eq = None
        arc_eq_flip = None
        arc_mp = None
        arc_mp_flip = None
        lab_112 = cv2.cvtColor(aligned_112_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab_112)
        face_luminance = float(np.mean(l_ch))
        low_light_clahe_used = False
        if rec_model is not None:
            try:
                arc_flip = _l2(rec_model.get_feat(cv2.flip(aligned_112_bgr, 1)).flatten().astype(np.float32))
                if face_luminance < 105.0:
                    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
                    eq_112_bgr = cv2.cvtColor(cv2.merge([clahe.apply(l_ch), a_ch, b_ch]), cv2.COLOR_LAB2BGR)
                    arc_eq = _l2(rec_model.get_feat(eq_112_bgr).flatten().astype(np.float32))
                    arc_eq_flip = _l2(rec_model.get_feat(cv2.flip(eq_112_bgr, 1)).flatten().astype(np.float32))
                    low_light_clahe_used = True
            except Exception:
                pass

        aligned_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
        aligned_pil = Image.fromarray(aligned_rgb, mode="RGB")

        # Crop 384x384 più stretto sul viso per MediaPipe 478 landmark 3D e pannello visivo
        padded_pil, _ = self._make_padded_face_crop(
            rgb, bbox, out_size=384, scale_factor=1.65, enhance_small=is_full_body
        )
        mp_info = self._extract_mediapipe_traits(padded_pil)

        # Guardrail anti-falso positivo su mascotte stilizzate o sagome lontane prive di lineamenti umani
        if not mp_info["landmarks_detected"] and det_score < 0.72:
            return {
                "has_face": False,
                "det_score": det_score,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # Su profili/pose estreme, estrai anche un allineamento ArcFace guidato dai landmark 3D MediaPipe 478!
        if is_profile_pose and mp_info["landmarks_detected"] and mp_info["landmarks_px"] is not None and rec_model is not None:
            try:
                pts_mp = mp_info["landmarks_px"]
                kps_mp = np.array([
                    np.mean(pts_mp[LEFT_EYE_CONTOUR], axis=0),
                    np.mean(pts_mp[RIGHT_EYE_CONTOUR], axis=0),
                    pts_mp[1],
                    pts_mp[61],
                    pts_mp[291],
                ], dtype=np.float32)
                pad_bgr = cv2.cvtColor(np.asarray(padded_pil, dtype=np.uint8), cv2.COLOR_RGB2BGR)
                a112_mp = face_align.norm_crop(pad_bgr, landmark=kps_mp, image_size=112)
                arc_mp = _l2(rec_model.get_feat(a112_mp).flatten().astype(np.float32))
                arc_mp_flip = _l2(rec_model.get_feat(cv2.flip(a112_mp, 1)).flatten().astype(np.float32))
            except Exception:
                pass

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "has_face": True,
            "det_score": round(det_score, 4),
            "bbox": [round(float(v), 1) for v in bbox],
            "crop_box": list(crop_box),
            "native_face_px": [int(round(bw)), int(round(bh))],
            "face_area_ratio": round(face_area_ratio, 4),
            "is_full_body": bool(is_full_body),
            "stage2_realigned": bool(stage2_realigned),
            "low_res_face_warning": bool(min(bw, bh) < 72.0),
            "yaw_asymmetry": yaw_asym,
            "pitch_ratio": pitch_ratio,
            "is_profile_pose": bool(is_profile_pose),
            "pose_label": pose_label,
            "face_luminance": round(face_luminance, 1),
            "low_light_clahe_used": bool(low_light_clahe_used),
            "arcface": arc_emb,
            "arcface_flip": arc_flip,
            "arcface_eq": arc_eq,
            "arcface_eq_flip": arc_eq_flip,
            "arcface_mp": arc_mp,
            "arcface_mp_flip": arc_mp_flip,
            "aligned_face_pil": aligned_pil,
            "padded_face_pil": padded_pil,
            "landmarks_detected": mp_info["landmarks_detected"],
            "landmarks_px": mp_info["landmarks_px"],
            "geom_ratios": mp_info["geom_ratios"],
            "geom_z": mp_info.get("geom_z", np.zeros(16, dtype=np.float32)),
            "traits_vector": mp_info["traits_vector"],
            "trait_summary": mp_info["trait_summary"],
            "marks": mp_info["marks"],
            "latency_ms": latency_ms,
        }


def compute_facial_region_similarities(
    query_face_patches: np.ndarray,
    ref_face_patches: np.ndarray,
) -> Tuple[Dict[str, float], np.ndarray]:
    """
    Confronta le patch 16x16 DINOv2 del volto allineato (224x224) per 4 regioni anatomiche fisse:
      - occhi_sopracciglia : righe 3..8, colonne 2..14
      - naso_zigomi        : righe 6..11, colonne 4..12
      - bocca_mascella     : righe 10..15, colonne 3..13
      - pelle_segni_contorno: guance e contorno viso (colonne esterne + fronte)
    Restituisce (dict similarità per regione, griglia 16x16 per heatmap del volto).
    """
    n_q = len(query_face_patches)
    side = int(round(math.sqrt(n_q)))
    # Per ogni patch query i, confrontiamo sia la corrispondenza canonica locale (vicinato 3x3)
    # sia il best match su tutti i reference patches
    sim_mat = query_face_patches @ ref_face_patches.T  # (256, 256 * K_ref)
    best_per_patch = np.max(sim_mat, axis=1)
    grid = best_per_patch[:side * side].reshape(side, side)

    # Maschere anatomiche sulla griglia 16x16 del volto allineato ArcFace (224x224)
    eyes_brows = float(np.mean(grid[3:8, 2:14]))
    nose_cheeks = float(np.mean(grid[6:11, 4:12]))
    mouth_jaw = float(np.mean(grid[10:15, 3:13]))
    # Guance esterne + fronte (pelle, lentiggini, attaccatura)
    skin_vals = np.concatenate([
        grid[1:4, 3:13].ravel(),
        grid[7:12, 2:5].ravel(),
        grid[7:12, 11:14].ravel(),
    ])
    skin_marks = float(np.mean(skin_vals))

    regions = {
        "occhi_sopracciglia": round(eyes_brows, 4),
        "naso_zigomi": round(nose_cheeks, 4),
        "bocca_mascella": round(mouth_jaw, 4),
        "pelle_segni_distintivi": round(skin_marks, 4),
    }
    return regions, grid


def render_facial_traits_panel_b64(
    ref_padded_pil: Image.Image,
    query_padded_pil: Image.Image,
    query_landmarks_px: Optional[np.ndarray],
    query_marks: List[Tuple[float, float, float]],
    region_scores: Dict[str, float],
    subject_label: str = "",
) -> str:
    """
    Genera il pannello visivo dark-glass 'Tratti del Viso & Segni Distintivi':
      - Sinistra: Volto di riferimento allineato/centrato
      - Destra: Volto generato con overlay MediaPipe 478 landmark (contorno viso, occhi, iridi,
        sopracciglia, ponte naso, labbra) + cerchietti ambra su eventuali micro-segni/nei rilevati!
    """
    ref_arr = np.asarray(ref_padded_pil.resize((384, 384), Image.Resampling.LANCZOS), dtype=np.uint8)
    q_arr = np.asarray(query_padded_pil.resize((384, 384), Image.Resampling.LANCZOS), dtype=np.uint8).copy()
    h, w, _ = q_arr.shape

    if query_landmarks_px is not None and len(query_landmarks_px) >= 468:
        pts = query_landmarks_px.astype(np.int32)
        overlay = q_arr.copy()

        def draw_poly(idxs, color_rgb, closed=False, thickness=2):
            poly = pts[idxs].reshape((-1, 1, 2))
            cv2.polylines(overlay, [poly], closed, color_rgb, thickness, cv2.LINE_AA)

        # Mesh anatomica leggera e leggibile
        draw_poly(FACE_OVAL, (56, 189, 248), closed=True, thickness=1)       # cyan: ovale/mascella
        draw_poly(LEFT_EYE_CONTOUR, (16, 185, 129), closed=True, thickness=2) # emerald: occhi
        draw_poly(RIGHT_EYE_CONTOUR, (16, 185, 129), closed=True, thickness=2)
        draw_poly(LEFT_BROW, (168, 85, 247), closed=False, thickness=2)       # violet: sopracciglia
        draw_poly(RIGHT_BROW, (168, 85, 247), closed=False, thickness=2)
        draw_poly(NOSE_BRIDGE, (250, 204, 21), closed=False, thickness=2)     # yellow: ponte nasale
        draw_poly(LIPS_OUTER, (244, 63, 94), closed=True, thickness=2)        # rose: labbra

        # Punti iride
        if len(pts) > 477:
            for iris_c in (pts[LEFT_IRIS[0]], pts[RIGHT_IRIS[0]]):
                cv2.circle(overlay, (int(iris_c[0]), int(iris_c[1])), 4, (56, 189, 248), 2, cv2.LINE_AA)

        # Micro-segni distintivi (nei/lentiggini)
        for nx, ny, _ in query_marks[:8]:
            mx, my = int(round(nx * w)), int(round(ny * h))
            cv2.circle(overlay, (mx, my), 7, (251, 191, 36), 1, cv2.LINE_AA)

        q_arr = cv2.addWeighted(overlay, 0.78, q_arr, 0.22, 0)

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.8), dpi=130)
    fig.patch.set_facecolor("#0b1120")

    axes[0].imshow(ref_arr)
    axes[0].set_title(f"Volto Riferimento ({subject_label})", color="#cbd5e1", fontsize=9.2, fontweight="bold", pad=6)
    axes[0].axis("off")

    axes[1].imshow(q_arr)
    axes[1].set_title("MediaPipe 478-Mesh + Segni Distintivi", color="#38bdf8", fontsize=9.2, fontweight="bold", pad=6)
    axes[1].axis("off")

    # Legenda colori compatta in basso
    fig.text(
        0.5, 0.015,
        "Verde: Occhi  ·  Viola: Sopracciglia  ·  Giallo: Naso  ·  Rosa: Labbra  ·  Ciano: Mascella/Iridi  ·  Cerchi Ambra: Micro-segni",
        ha="center", color="#94a3b8", fontsize=7.2,
    )
    plt.tight_layout(rect=[0, 0.05, 1, 0.95], pad=0.9)

    buf = BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


_FACE_ENGINE: Optional[FaceIdentityEngine] = None


def get_face_engine() -> FaceIdentityEngine:
    global _FACE_ENGINE
    if _FACE_ENGINE is None:
        _FACE_ENGINE = FaceIdentityEngine()
    return _FACE_ENGINE


def _cleanup_face_engine() -> None:
    global _FACE_ENGINE
    if _FACE_ENGINE is not None and _FACE_ENGINE._mp_landmarker is not None:
        try:
            _FACE_ENGINE._mp_landmarker.close()
        except Exception:
            pass
        _FACE_ENGINE._mp_landmarker = None


atexit.register(_cleanup_face_engine)
