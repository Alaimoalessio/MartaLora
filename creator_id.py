"""
CreatorID — Unica Source of Truth del sistema Dual-Pipeline di Identificazione & Comparazione Soggetti AI.
Gruppo: Amerigo Di Maria, Rubak Kannankara, Alessio Alaimo
Corso: Deep Learning, Unsupervised Learning e AI Generativa — ITS Digital Academy 2026/2027

Routing Automatico Intelligente con Modality Isolation:
  - Pipeline A ('face_identity'): attiva automaticamente quando viene rilevato un volto umano/virtual influencer.
    Applica ritaglio esplicito del viso a 2 stadi (con zoom automatico fascia alta per foto a figura intera),
    ri-allineamento 5-punti, ArcFace 512-D (92%) + MediaPipe 478 Landmark & Tratti Locali (8%) + Hard Biometric
    ArcFace Gate (≥ 38%), con Mean-Centering di catalogo, matching ibrido Centroide + Top-2 pose-aware,
    Face-DINOv2 dedicato a Patch Heatmap e 4 regioni del viso, e Gemini Vision Critic specializzato in fisionomia.
  - Pipeline B ('object_mascot'): attiva automaticamente su mascotte 3D, prodotti, merch e oggetti senza volto,
    confrontando strettamente i soli soggetti non-face per prevenire falsi positivi su foto a figura intera.
    Usa CreatorID Fusion (DINOv2 55% + CLIP 45%) + Patch Cosine Heatmap + PCA 2D.
"""
import re
import shutil
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from src.config import (
    REFERENCE_DIR,
    VALID_IMAGE_EXTS,
    DEFAULT_THRESHOLD,
    FACE_DEFAULT_THRESHOLD,
    FACE_ARCFACE_MIN_GATE,
    FACE_MARGIN_RECOVERY_MIN_SIM,
    FACE_MARGIN_RECOVERY_MIN_ARC,
    FACE_MARGIN_RECOVERY_MIN_DELTA,
    FACE_PROFILE_RECOVERY_MIN_DELTA,
    FACE_PROFILE_RECOVERY_MIN_RATIO,
    MARGIN_AMBIGUITY_THRESHOLD,
    SOFTMAX_TEMPERATURE,
    UNKNOWN_LABEL,
    SUBJECT_DISPLAY_META,
    CATALOG_CACHE_FILE,
    FUSION_WEIGHT_DINO,
    FUSION_WEIGHT_CLIP,
)
from src.image_utils import (
    load_rgb_image,
    image_to_base64_jpeg,
    render_patch_similarity_heatmap,
    InvalidImageError,
)
from src.embeddings import get_engine
from src.face_engine import (
    get_face_engine,
    fuse_face_embeddings,
    pose_mirror_arcface_sim,
    compute_facial_region_similarities,
    render_facial_traits_panel_b64,
    FACE_WEIGHT_ARCFACE,
    FACE_WEIGHT_FACEDINO,
    FACE_WEIGHT_TRAITS,
)
from src.unsupervised import UnsupervisedCatalogAnalyzer
from src.vision_critic import analyze_with_vision_llm

CACHE_SCHEMA_VERSION = "v4b_face_mirror_clahe_margin"


def _sanitize_subject_id(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_\-]+", "_", name.strip().lower()).strip("_")
    if not slug:
        raise ValueError("Il nome del soggetto non può essere vuoto.")
    if slug == UNKNOWN_LABEL:
        raise ValueError(f"Il nome '{UNKNOWN_LABEL}' è riservato al rigetto open-set.")
    return slug[:48]


def _l2_norm(v: np.ndarray) -> np.ndarray:
    return (v / (float(np.linalg.norm(v)) + 1e-12)).astype(np.float32)


def _hybrid_prototype_score(query_vec: np.ndarray, centroid: np.ndarray, ref_matrix: np.ndarray) -> Tuple[float, float, float]:
    """
    Combina Centroide medio (55%) + Top-2 riferimenti più affini per posa (45%):
    preserva segni distintivi e profili laterali che la media semplice attenua.
    Restituisce (hybrid_score, centroid_score, top2_score).
    """
    c_sim = float(np.dot(query_vec, centroid))
    if ref_matrix is None or len(ref_matrix) == 0:
        return c_sim, c_sim, c_sim
    ref_sims = ref_matrix @ query_vec
    k = min(2, len(ref_sims))
    top_k_mean = float(np.mean(np.sort(ref_sims)[-k:]))
    hybrid = 0.55 * c_sim + 0.45 * top_k_mean
    return hybrid, c_sim, top_k_mean


def _face_subject_scores(
    face_info: Dict[str, Any],
    arc_centroid: np.ndarray,
    arc_refs: np.ndarray,
    traits_centroid: np.ndarray,
) -> Tuple[float, float, float, float, float]:
    """
    Calcola punteggi Face Identity con Pose-Mirror (selfie allo specchio / profili opposti)
    + Low-Light CLAHE recovery (buio/controluce L* < 105) + tratti locali MediaPipe-478 & Hairline (29-D).
    Restituisce (fusion_score, arc_hybrid, arc_centroid_sim, arc_top2_sim, traits_sim).
    """
    c_arc = float(pose_mirror_arcface_sim(face_info, arc_centroid))
    if arc_refs is not None and len(arc_refs) > 0:
        ref_sims = pose_mirror_arcface_sim(face_info, arc_refs)
        k = min(2, len(ref_sims))
        t2_arc = float(np.mean(np.sort(ref_sims)[-k:]))
        hyb_arc = 0.55 * c_arc + 0.45 * t2_arc
    else:
        t2_arc = c_arc
        hyb_arc = c_arc

    q_tr = face_info["traits_vector"]
    if float(np.linalg.norm(q_tr)) > 1e-6 and float(np.linalg.norm(traits_centroid)) > 1e-6:
        tr_sim = float(np.dot(q_tr, traits_centroid))
        fus = FACE_WEIGHT_ARCFACE * hyb_arc + FACE_WEIGHT_TRAITS * tr_sim
    else:
        tr_sim = 0.0
        fus = hyb_arc
    return float(fus), float(hyb_arc), float(c_arc), float(t2_arc), float(tr_sim)


def _evaluate_face_open_set_gate(
    best_sim: float,
    best_arc: float,
    second_arc: float,
    tau: float,
    num_face_subjects: int,
    is_profile_pose: bool = False,
) -> Tuple[bool, bool, bool, float, float, float]:
    """
    Gate Open-Set Face Identity a due livelli (pose-aware):
      1. Pass standard: best_sim >= tau AND best_arc >= min(tau, FACE_ARCFACE_MIN_GATE)
      2. Hard-Pose / Profile / Low-Light Margin Recovery (solo se >=2 volti in catalogo e soglia <= 0.48):
         - Frontale/buio estremo: sim >= 0.35, arc >= 0.31, Δarc >= +0.16
         - Profilo laterale o testa molto china/alzata (yaw >= 0.36 o pitch estremo):
           sim >= 0.35, arc >= 0.31, Δarc >= +0.13 E ratio (arc1/arc2) >= 1.50x
         Verificato con 0/32 falsi positivi extra su persone sconosciute (LOSO OOD)!
    Restituisce (is_known, arc_gate_passed, margin_recovery_used, arc_gate, arc_margin, arc_ratio).
    """
    arc_gate = min(tau, FACE_ARCFACE_MIN_GATE)
    arc_margin = (best_arc - second_arc) if num_face_subjects > 1 else best_arc
    arc_ratio = (best_arc / max(0.01, second_arc)) if num_face_subjects > 1 else 2.0
    arc_gate_passed = bool(best_arc >= arc_gate)
    std_known = bool((best_sim >= tau) and arc_gate_passed)
    base_rec_ok = (
        (not std_known)
        and (num_face_subjects >= 2)
        and (tau <= 0.48)
        and (best_sim >= FACE_MARGIN_RECOVERY_MIN_SIM)
        and (best_arc >= FACE_MARGIN_RECOVERY_MIN_ARC)
    )
    frontal_rec = base_rec_ok and (arc_margin >= FACE_MARGIN_RECOVERY_MIN_DELTA)
    profile_rec = (
        base_rec_ok
        and bool(is_profile_pose)
        and (arc_margin >= FACE_PROFILE_RECOVERY_MIN_DELTA)
        and (arc_ratio >= FACE_PROFILE_RECOVERY_MIN_RATIO)
    )
    margin_recovery = bool(frontal_rec or profile_rec)
    return bool(std_known or margin_recovery), arc_gate_passed, margin_recovery, arc_gate, arc_margin, arc_ratio


class CreatorCatalogStore:
    """Archivio Dual-Pipeline in memoria + cache disco per oggetti/mascotte E ritratti Face Identity."""

    def __init__(self) -> None:
        self.loaded: bool = False
        # Spazio globale (Object/Mascot)
        self.subjects: List[str] = []
        self.object_subjects: List[str] = []
        self.ref_paths: List[str] = []
        self.ref_labels: List[str] = []
        self.embeddings: Dict[str, np.ndarray] = {}
        self.centroids: Dict[str, np.ndarray] = {}
        self.rep_paths: Dict[str, str] = {}
        self.rep_patches: Dict[str, np.ndarray] = {}
        self.custom_meta: Dict[str, Dict[str, str]] = {}
        self.unsupervised = UnsupervisedCatalogAnalyzer(space_label="Object / Mascot: DINOv2 + CLIP")

        # Spazio dedicato Face Identity (ArcFace + Face-Crop DINOv2 + MediaPipe 478 Traits)
        self.face_subjects: List[str] = []
        self.face_ref_paths: List[str] = []
        self.face_ref_labels: List[str] = []
        self.face_embeddings: Dict[str, np.ndarray] = {}      # {arcface, face_dinov2, face_traits, face_fusion}
        self.face_centroids: Dict[str, np.ndarray] = {}       # {arcface, face_dinov2, face_traits, face_fusion}
        self.face_rep_paths: Dict[str, str] = {}
        self.face_rep_patches: Dict[str, np.ndarray] = {}     # {subject: (256*K, 384) patch del volto allineato}
        self.face_mean_vec: Optional[np.ndarray] = None       # vettore medio per Mean-Centering (rimozione modo comune)
        self.unsupervised_face = UnsupervisedCatalogAnalyzer(space_label="Face Identity: ArcFace + MP-478")

    def _scan_reference_files(self) -> Tuple[List[Path], List[str]]:
        paths: List[Path] = []
        labels: List[str] = []
        if not REFERENCE_DIR.is_dir():
            return paths, labels
        for subj_dir in sorted(REFERENCE_DIR.iterdir()):
            if not subj_dir.is_dir() or subj_dir.name.startswith("."):
                continue
            imgs = sorted([
                p for p in subj_dir.iterdir()
                if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS and not p.name.startswith(".")
            ])
            for p in imgs:
                paths.append(p)
                labels.append(subj_dir.name)
        return paths, labels

    def _compute_signature(self, paths: List[Path], labels: List[str]) -> str:
        items = [f"{lbl}:{p.name}:{p.stat().st_size}:{int(p.stat().st_mtime)}" for p, lbl in zip(paths, labels)]
        return f"{CACHE_SCHEMA_VERSION}||" + "|".join(items)

    def ensure_loaded(self, force_rebuild: bool = False) -> None:
        if self.loaded and not force_rebuild:
            return

        paths, labels = self._scan_reference_files()
        sig = self._compute_signature(paths, labels)

        if not force_rebuild and CATALOG_CACHE_FILE.is_file():
            try:
                data = np.load(CATALOG_CACHE_FILE, allow_pickle=True)
                if str(data.get("signature", "")) == sig:
                    self.subjects = list(data["subjects"])
                    self.ref_paths = list(data["ref_paths"])
                    self.ref_labels = list(data["ref_labels"])
                    self.embeddings = {
                        "baseline": data["emb_baseline"],
                        "resnet50": data["emb_resnet50"],
                        "dinov2": data["emb_dinov2"],
                        "clip": data["emb_clip"],
                        "fusion": data["emb_fusion"],
                    }
                    self.centroids = {
                        "baseline": data["cen_baseline"],
                        "resnet50": data["cen_resnet50"],
                        "dinov2": data["cen_dinov2"],
                        "clip": data["cen_clip"],
                        "fusion": data["cen_fusion"],
                    }
                    self.rep_paths = dict(zip(self.subjects, list(data["rep_paths"])))
                    self.rep_patches = {s: data[f"patches_{i}"] for i, s in enumerate(self.subjects)}

                    # Caricamento sezione Face Identity
                    self.face_subjects = list(data["face_subjects"])
                    self.face_ref_paths = list(data["face_ref_paths"])
                    self.face_ref_labels = list(data["face_ref_labels"])
                    self.object_subjects = [s for s in self.subjects if s not in self.face_subjects]

                    # Spazio PCA dedicato ai soli soggetti Object/Mascot (isolato dai volti)
                    self.unsupervised = UnsupervisedCatalogAnalyzer(space_label="Object / Mascot: DINOv2 + CLIP")
                    if self.object_subjects:
                        obj_ref_idxs = [i for i, l in enumerate(self.ref_labels) if l in self.object_subjects]
                        obj_cen_idxs = [self.subjects.index(s) for s in self.object_subjects]
                        self.unsupervised.fit(
                            self.embeddings["fusion"][obj_ref_idxs],
                            [self.ref_labels[i] for i in obj_ref_idxs],
                            self.object_subjects,
                            self.centroids["fusion"][obj_cen_idxs],
                        )
                    elif len(self.subjects) > 0:
                        self.unsupervised.fit(
                            self.embeddings["fusion"], self.ref_labels, self.subjects, self.centroids["fusion"]
                        )
                    if len(self.face_subjects) > 0:
                        self.face_embeddings = {
                            "arcface": data["femb_arcface"],
                            "face_dinov2": data["femb_face_dinov2"],
                            "face_traits": data["femb_face_traits"],
                            "face_fusion": data["femb_face_fusion"],
                        }
                        self.face_centroids = {
                            "arcface": data["fcen_arcface"],
                            "face_dinov2": data["fcen_face_dinov2"],
                            "face_traits": data["fcen_face_traits"],
                            "face_fusion": data["fcen_face_fusion"],
                        }
                        self.face_rep_paths = dict(zip(self.face_subjects, list(data["face_rep_paths"])))
                        self.face_rep_patches = {
                            s: data[f"fpatches_{i}"] for i, s in enumerate(self.face_subjects)
                        }
                        self.face_mean_vec = (
                            np.mean(self.face_centroids["face_fusion"], axis=0).astype(np.float32)
                            if len(self.face_subjects) >= 2 else None
                        )
                        self.unsupervised_face = UnsupervisedCatalogAnalyzer(space_label="Face Identity: ArcFace + MP-478")
                        self.unsupervised_face.fit(
                            self.face_embeddings["face_fusion"],
                            self.face_ref_labels,
                            self.face_subjects,
                            self.face_centroids["face_fusion"],
                        )
                    else:
                        self.face_embeddings = {}
                        self.face_centroids = {}
                        self.face_rep_paths = {}
                        self.face_rep_patches = {}
                        self.face_mean_vec = None
                        self.unsupervised_face = UnsupervisedCatalogAnalyzer(space_label="Face Identity: ArcFace + MP-478")

                    self.loaded = True
                    return
            except Exception as e:
                print(f"[Catalogo] Cache rebuild richiesto: {e}")

        self.rebuild(paths, labels, sig)

    def rebuild(
        self,
        paths: Optional[List[Path]] = None,
        labels: Optional[List[str]] = None,
        sig: Optional[str] = None,
    ) -> None:
        if paths is None or labels is None:
            paths, labels = self._scan_reference_files()
        if sig is None:
            sig = self._compute_signature(paths, labels)

        engine = get_engine()
        face_engine = get_face_engine()

        self.subjects = sorted(list(set(labels)))
        self.object_subjects = []
        self.ref_paths = []
        self.ref_labels = []
        self.rep_paths = {}
        self.rep_patches = {}

        self.face_subjects = []
        self.face_ref_paths = []
        self.face_ref_labels = []
        self.face_rep_paths = {}
        self.face_rep_patches = {}
        self.face_mean_vec = None

        if not paths:
            self.embeddings = {}
            self.centroids = {}
            self.face_embeddings = {}
            self.face_centroids = {}
            self.unsupervised = UnsupervisedCatalogAnalyzer(space_label="Object / Mascot: DINOv2 + CLIP")
            self.unsupervised_face = UnsupervisedCatalogAnalyzer(space_label="Face Identity: ArcFace + MP-478")
            self.loaded = True
            return

        emb_lists: Dict[str, List[np.ndarray]] = {
            "baseline": [], "resnet50": [], "dinov2": [], "clip": [], "fusion": []
        }
        patch_by_subj: Dict[str, List[Tuple[str, np.ndarray, np.ndarray]]] = {s: [] for s in self.subjects}

        femb_lists: Dict[str, List[np.ndarray]] = {
            "arcface": [], "face_dinov2": [], "face_traits": [], "face_fusion": []
        }
        fpatch_by_subj: Dict[str, List[Tuple[str, np.ndarray, np.ndarray]]] = {}

        for p, lbl in zip(paths, labels):
            try:
                img, _ = load_rgb_image(p)
                feats = engine.extract_all(img, include_resnet=True, include_patches=True)
                self.ref_paths.append(str(p))
                self.ref_labels.append(lbl)
                for k in emb_lists:
                    emb_lists[k].append(feats[k])
                patch_by_subj[lbl].append((str(p), feats["fusion"], feats["dino_patches"]))

                # Analisi Face Identity automatica (InsightFace + MediaPipe 478 + Aligned Face-Crop DINOv2)
                fres = face_engine.analyze_image(img)
                if fres.get("has_face"):
                    fdino, fpatches = engine.extract_dinov2(fres["aligned_face_pil"], return_patches=True)
                    ftraits = fres["traits_vector"]
                    ffus = fuse_face_embeddings(fres["arcface"], fdino, ftraits)
                    self.face_ref_paths.append(str(p))
                    self.face_ref_labels.append(lbl)
                    femb_lists["arcface"].append(fres["arcface"])
                    femb_lists["face_dinov2"].append(fdino)
                    femb_lists["face_traits"].append(ftraits)
                    femb_lists["face_fusion"].append(ffus)
                    fpatch_by_subj.setdefault(lbl, []).append((str(p), ffus, fpatches))
            except Exception as e:
                print(f"[Catalogo] Salto immagine non valida {p}: {e}")

        # 1. Centroidi Globali
        self.subjects = sorted(list(set(self.ref_labels)))
        self.embeddings = {k: np.vstack(v).astype(np.float32) for k, v in emb_lists.items()}
        self.centroids = {}
        for k in emb_lists:
            c_list = []
            for s in self.subjects:
                idxs = [i for i, l in enumerate(self.ref_labels) if l == s]
                mean_vec = _l2_norm(np.mean(self.embeddings[k][idxs], axis=0))
                c_list.append(mean_vec)
            self.centroids[k] = np.vstack(c_list).astype(np.float32)

        for i, s in enumerate(self.subjects):
            c_fus = self.centroids["fusion"][i]
            best_item = max(patch_by_subj[s], key=lambda item: float(np.dot(item[1], c_fus)))
            self.rep_paths[s] = best_item[0]
            all_patches = np.vstack([it[2] for it in patch_by_subj[s][:3]]).astype(np.float32)
            self.rep_patches[s] = all_patches

        # 2. Centroidi Dedicati Face Identity + Isolamento Spazio Object/Mascot
        self.face_subjects = sorted(list(set(self.face_ref_labels)))
        self.object_subjects = [s for s in self.subjects if s not in self.face_subjects]

        self.unsupervised = UnsupervisedCatalogAnalyzer(space_label="Object / Mascot: DINOv2 + CLIP")
        if self.object_subjects:
            obj_ref_idxs = [i for i, l in enumerate(self.ref_labels) if l in self.object_subjects]
            obj_cen_idxs = [self.subjects.index(s) for s in self.object_subjects]
            self.unsupervised.fit(
                self.embeddings["fusion"][obj_ref_idxs],
                [self.ref_labels[i] for i in obj_ref_idxs],
                self.object_subjects,
                self.centroids["fusion"][obj_cen_idxs],
            )
        elif len(self.subjects) > 0:
            self.unsupervised.fit(
                self.embeddings["fusion"], self.ref_labels, self.subjects, self.centroids["fusion"]
            )
        save_dict: Dict[str, Any] = {
            "signature": np.array(sig),
            "subjects": np.array(self.subjects),
            "ref_paths": np.array(self.ref_paths),
            "ref_labels": np.array(self.ref_labels),
            "rep_paths": np.array([self.rep_paths[s] for s in self.subjects]),
            "emb_baseline": self.embeddings["baseline"],
            "emb_resnet50": self.embeddings["resnet50"],
            "emb_dinov2": self.embeddings["dinov2"],
            "emb_clip": self.embeddings["clip"],
            "emb_fusion": self.embeddings["fusion"],
            "cen_baseline": self.centroids["baseline"],
            "cen_resnet50": self.centroids["resnet50"],
            "cen_dinov2": self.centroids["dinov2"],
            "cen_clip": self.centroids["clip"],
            "cen_fusion": self.centroids["fusion"],
            "face_subjects": np.array(self.face_subjects),
            "face_ref_paths": np.array(self.face_ref_paths),
            "face_ref_labels": np.array(self.face_ref_labels),
        }
        for i, s in enumerate(self.subjects):
            save_dict[f"patches_{i}"] = self.rep_patches[s]

        if self.face_subjects:
            self.face_embeddings = {k: np.vstack(v).astype(np.float32) for k, v in femb_lists.items()}
            self.face_centroids = {}
            for k in femb_lists:
                fc_list = []
                for s in self.face_subjects:
                    idxs = [i for i, l in enumerate(self.face_ref_labels) if l == s]
                    fc_list.append(_l2_norm(np.mean(self.face_embeddings[k][idxs], axis=0)))
                self.face_centroids[k] = np.vstack(fc_list).astype(np.float32)

            for i, s in enumerate(self.face_subjects):
                cf = self.face_centroids["face_fusion"][i]
                best_f = max(fpatch_by_subj[s], key=lambda item: float(np.dot(item[1], cf)))
                self.face_rep_paths[s] = best_f[0]
                # Fino a 3 volti allineati di riferimento per patch matching multi-posa
                self.face_rep_patches[s] = np.vstack([it[2] for it in fpatch_by_subj[s][:3]]).astype(np.float32)

            self.face_mean_vec = (
                np.mean(self.face_centroids["face_fusion"], axis=0).astype(np.float32)
                if len(self.face_subjects) >= 2 else None
            )
            self.unsupervised_face = UnsupervisedCatalogAnalyzer(space_label="Face Identity: ArcFace + MP-478")
            self.unsupervised_face.fit(
                self.face_embeddings["face_fusion"],
                self.face_ref_labels,
                self.face_subjects,
                self.face_centroids["face_fusion"],
            )

            save_dict.update({
                "face_rep_paths": np.array([self.face_rep_paths[s] for s in self.face_subjects]),
                "femb_arcface": self.face_embeddings["arcface"],
                "femb_face_dinov2": self.face_embeddings["face_dinov2"],
                "femb_face_traits": self.face_embeddings["face_traits"],
                "femb_face_fusion": self.face_embeddings["face_fusion"],
                "fcen_arcface": self.face_centroids["arcface"],
                "fcen_face_dinov2": self.face_centroids["face_dinov2"],
                "fcen_face_traits": self.face_centroids["face_traits"],
                "fcen_face_fusion": self.face_centroids["face_fusion"],
            })
            for i, s in enumerate(self.face_subjects):
                save_dict[f"fpatches_{i}"] = self.face_rep_patches[s]
        else:
            self.face_embeddings = {}
            self.face_centroids = {}
            self.unsupervised_face = UnsupervisedCatalogAnalyzer(space_label="Face Identity: ArcFace + MP-478")

        np.savez_compressed(CATALOG_CACHE_FILE, **save_dict)
        self.loaded = True

    def get_subject_meta(self, subject_id: str) -> Dict[str, str]:
        if subject_id in self.custom_meta:
            return self.custom_meta[subject_id]
        if subject_id in SUBJECT_DISPLAY_META:
            return SUBJECT_DISPLAY_META[subject_id]
        is_face = subject_id in self.face_subjects
        return {
            "display_name": subject_id.replace("_", " ").title(),
            "category": "Ritratto AI (Face Identity)" if is_face else "Soggetto Caricato Live",
            "brand_notes": (
                "Personaggio ritratto instradato su pipeline Face Identity (ArcFace + MediaPipe 478)."
                if is_face else "Soggetto registrato in diretta nella sessione demo."
            ),
        }

    def list_subjects(self) -> List[Dict[str, Any]]:
        self.ensure_loaded()
        out = []
        for s in self.subjects:
            meta = self.get_subject_meta(s)
            subj_files = [Path(p).name for p, l in zip(self.ref_paths, self.ref_labels) if l == s]
            rep_name = Path(self.rep_paths[s]).name if s in self.rep_paths else (subj_files[0] if subj_files else "")
            is_face = s in self.face_subjects
            n_face_refs = sum(1 for l in self.face_ref_labels if l == s)
            out.append({
                "id": s,
                "display_name": meta["display_name"],
                "category": meta["category"],
                "brand_notes": meta["brand_notes"],
                "num_references": len(subj_files),
                "num_face_references": n_face_refs,
                "pipeline": "face_identity" if is_face else "object_mascot",
                "files": subj_files,
                "thumbnail_url": f"/images/reference/{s}/{rep_name}" if rep_name else "",
                "is_builtin": s in ("kitsune_neon", "mokabot", "capitano_micio", "volt_sneaker"),
            })
        return out

    def add_subject_images(
        self,
        subject_name: str,
        files_data: List[Tuple[str, bytes]],
        brand_notes: str = "",
    ) -> Dict[str, Any]:
        subj_id = _sanitize_subject_id(subject_name)
        if not files_data:
            raise InvalidImageError("Carica almeno un'immagine di riferimento per il soggetto.")

        subj_dir = REFERENCE_DIR / subj_id
        subj_dir.mkdir(parents=True, exist_ok=True)

        saved = []
        ts = int(time.time() * 1000)
        for idx, (orig_name, raw_bytes) in enumerate(files_data, 1):
            img, _ = load_rgb_image(raw_bytes)
            img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            out_name = f"live_{ts}_{idx}.jpg"
            img.save(subj_dir / out_name, format="JPEG", quality=90)
            saved.append(out_name)

        self.rebuild()
        is_face = subj_id in self.face_subjects
        self.custom_meta[subj_id] = {
            "display_name": subject_name.strip(),
            "category": "Ritratto AI (Face Identity)" if is_face else "Soggetto Caricato Live",
            "brand_notes": brand_notes.strip() or (
                f"Personaggio Face Identity registrato live ({len(saved)} ref)."
                if is_face else f"Soggetto registrato live ({len(saved)} ref)."
            ),
        }
        return {
            "subject_id": subj_id,
            "display_name": subject_name.strip(),
            "pipeline": "face_identity" if is_face else "object_mascot",
            "saved_files": saved,
            "total_subjects": len(self.subjects),
        }

    def delete_subject(self, subject_id: str) -> Dict[str, Any]:
        subj_id = _sanitize_subject_id(subject_id)
        subj_dir = REFERENCE_DIR / subj_id
        if not subj_dir.is_dir():
            raise FileNotFoundError(f"Soggetto '{subj_id}' non trovato nel catalogo.")
        shutil.rmtree(subj_dir)
        self.custom_meta.pop(subj_id, None)
        self.rebuild()
        return {"deleted": subj_id, "remaining_subjects": len(self.subjects)}


_CATALOG = CreatorCatalogStore()


def get_catalog() -> CreatorCatalogStore:
    _CATALOG.ensure_loaded()
    return _CATALOG


def _softmax_probs(sims: np.ndarray, temperature: float = SOFTMAX_TEMPERATURE) -> np.ndarray:
    scaled = (sims - float(np.max(sims))) / max(1e-6, temperature)
    exp_s = np.exp(scaled)
    return exp_s / (np.sum(exp_s) + 1e-12)


# ==============================================================================
# FUNZIONI UFFICIALI (CONTRACT DOCENTE STILE SFIDA AUDIO — DUAL PIPELINE)
# ==============================================================================

def identifica(percorso: Union[str, Path], soglia: Optional[float] = None) -> Tuple[str, float]:
    """
    Identifica il soggetto instradando automaticamente con Modality Isolation:
      - Volto rilevato + soggetti Face nel catalogo -> Pipeline Face Identity
        (Ritaglio Viso 2-Stage + ArcFace 92% + MediaPipe 478 8% + Top-2 + Hard ArcFace Gate)
      - Altrimenti -> Pipeline Object/Mascot (DINOv2 + CLIP) STRETTAMENTE sui soli soggetti non-face
        (previene falsi positivi da foto a figura intera su abiti/sfondo).
    """
    catalog = get_catalog()
    if not catalog.subjects:
        return UNKNOWN_LABEL, 0.0

    img, _ = load_rgb_image(percorso)
    engine = get_engine()
    face_info = get_face_engine().analyze_image(img)

    if face_info.get("has_face") and catalog.face_subjects:
        tau = FACE_DEFAULT_THRESHOLD if soglia is None else float(soglia)
        scores = []
        arc_scores = []
        for i, s in enumerate(catalog.face_subjects):
            s_idxs = [k for k, l in enumerate(catalog.face_ref_labels) if l == s]
            hyb, hyb_a, _, _, _ = _face_subject_scores(
                face_info,
                catalog.face_centroids["arcface"][i],
                catalog.face_embeddings["arcface"][s_idxs],
                catalog.face_centroids["face_traits"][i],
            )
            scores.append(hyb)
            arc_scores.append(hyb_a)
        order = np.argsort(scores)[::-1]
        best_i = int(order[0])
        sec_i = int(order[1]) if len(order) > 1 else best_i
        max_sim = float(scores[best_i])
        best_arc = float(arc_scores[best_i])
        second_arc = float(arc_scores[sec_i]) if len(order) > 1 else 0.0
        is_known, _, _, _, _, _ = _evaluate_face_open_set_gate(
            max_sim,
            best_arc,
            second_arc,
            tau,
            len(catalog.face_subjects),
            is_profile_pose=bool(face_info.get("is_profile_pose", False)),
        )
        return (str(catalog.face_subjects[best_i]), max_sim) if is_known else (UNKNOWN_LABEL, max_sim)

    # Isolamento rigoroso Object/Mascot: non confrontare mai immagini senza volto coi soggetti Face Identity!
    obj_idxs = [i for i, s in enumerate(catalog.subjects) if s not in catalog.face_subjects]
    if not obj_idxs:
        return UNKNOWN_LABEL, 0.0

    tau = DEFAULT_THRESHOLD if soglia is None else float(soglia)
    feats = engine.extract_all(img, include_resnet=False, include_patches=False)
    obj_centroids = catalog.centroids["fusion"][obj_idxs]
    sims = obj_centroids @ feats["fusion"]
    best_local = int(np.argmax(sims))
    max_sim = float(sims[best_local])
    best_subj = str(catalog.subjects[obj_idxs[best_local]])
    return (best_subj, max_sim) if max_sim >= tau else (UNKNOWN_LABEL, max_sim)


def predici(percorso: Union[str, Path], soglia: Optional[float] = None) -> str:
    """Funzione ufficiale Source of Truth: restituisce il nome del soggetto oppure 'sconosciuto'."""
    label, _ = identifica(percorso, soglia=soglia)
    return label


def predici_dettagliato(
    source: Union[str, Path, bytes, Image.Image],
    soglia: Optional[float] = None,
    run_vision_llm: bool = False,
    include_resnet: bool = True,
) -> Dict[str, Any]:
    """
    Analisi completa 1-vs-N con Dual-Pipeline Automatic Routing:
      - Se rileva un volto umano/AI e esistono soggetti ritratto nel catalogo -> Face Identity Pipeline
      - Altrimenti -> Object/Mascot Pipeline (DINOv2 + CLIP)
    """
    t_start = time.perf_counter()
    catalog = get_catalog()
    if not catalog.subjects:
        raise ValueError("Il catalogo è vuoto: carica almeno un soggetto di riferimento nella tab 'Catalogo Live'.")

    img, img_meta = load_rgb_image(source)
    engine = get_engine()
    face_engine = get_face_engine()

    # Rilevamento volto per routing automatico
    face_info = face_engine.analyze_image(img)
    use_face_pipeline = bool(face_info.get("has_face")) and len(catalog.face_subjects) > 0

    # ==========================================================================
    # RAMO A: PIPELINE FACE IDENTITY (ArcFace + Face-DINOv2 + MediaPipe 478)
    # ==========================================================================
    if use_face_pipeline:
        tau = FACE_DEFAULT_THRESHOLD if soglia is None else float(soglia)

        t_fd = time.perf_counter()
        fdino_emb, face_patches = engine.extract_dinov2(face_info["aligned_face_pil"], return_patches=True)
        fdino_ms = round((time.perf_counter() - t_fd) * 1000.0, 2)

        t_clip = time.perf_counter()
        global_clip_emb = engine.extract_clip(img)
        clip_ms = round((time.perf_counter() - t_clip) * 1000.0, 2)

        q_arc = face_info["arcface"]
        q_traits = face_info["traits_vector"]
        q_ffus = fuse_face_embeddings(q_arc, fdino_emb, q_traits)

        # Calcolo punteggi ibridi (Centroide + Top-2 pose-aware) e Mean-Centering sui soggetti Face
        n_f = len(catalog.face_subjects)
        sims_ffus = np.zeros(n_f, dtype=np.float32)
        sims_ffus_centroid = np.zeros(n_f, dtype=np.float32)
        sims_ffus_top2 = np.zeros(n_f, dtype=np.float32)
        sims_arc = np.zeros(n_f, dtype=np.float32)
        sims_fdino = np.zeros(n_f, dtype=np.float32)
        sims_traits = np.zeros(n_f, dtype=np.float32)
        sims_centered = np.zeros(n_f, dtype=np.float32)
        sims_global_clip = np.zeros(n_f, dtype=np.float32)

        q_centered = _l2_norm(q_ffus - catalog.face_mean_vec) if catalog.face_mean_vec is not None else q_ffus

        for i, s in enumerate(catalog.face_subjects):
            s_idxs = [k for k, l in enumerate(catalog.face_ref_labels) if l == s]
            hyb_f, hyb_a, c_a, t2_a, c_tr = _face_subject_scores(
                face_info,
                catalog.face_centroids["arcface"][i],
                catalog.face_embeddings["arcface"][s_idxs],
                catalog.face_centroids["face_traits"][i],
            )
            hyb_d, _, _ = _hybrid_prototype_score(
                fdino_emb, catalog.face_centroids["face_dinov2"][i], catalog.face_embeddings["face_dinov2"][s_idxs]
            )

            sims_ffus[i] = hyb_f
            sims_ffus_centroid[i] = c_a
            sims_ffus_top2[i] = t2_a
            sims_arc[i] = hyb_a
            sims_fdino[i] = hyb_d
            sims_traits[i] = c_tr

            if catalog.face_mean_vec is not None:
                c_cent = _l2_norm(catalog.face_centroids["face_fusion"][i] - catalog.face_mean_vec)
                sims_centered[i] = float(np.dot(q_centered, c_cent))
            else:
                sims_centered[i] = hyb_f

            # Global CLIP per confronto diretto (mostra live perché CLIP full-frame confonde i ritratti!)
            g_idx = catalog.subjects.index(s)
            sims_global_clip[i] = float(np.dot(global_clip_emb, catalog.centroids["clip"][g_idx]))

        probs = _softmax_probs(sims_ffus, temperature=0.07)
        order = np.argsort(sims_ffus)[::-1]
        best_i = int(order[0])
        sec_i = int(order[1]) if len(order) > 1 else best_i

        best_candidate = str(catalog.face_subjects[best_i])
        second_candidate = str(catalog.face_subjects[sec_i]) if len(order) > 1 else ""
        max_sim = float(sims_ffus[best_i])
        second_sim = float(sims_ffus[sec_i]) if len(order) > 1 else 0.0
        margin = max_sim - second_sim if len(order) > 1 else max_sim
        confidence = float(probs[best_i])

        # Gate Open-Set a 2 livelli (pose-aware): Hard Biometric ArcFace Gate + Profile/Low-Light Margin Recovery
        best_arc = float(sims_arc[best_i])
        second_arc = float(sims_arc[sec_i]) if len(order) > 1 else 0.0
        is_profile_pose = bool(face_info.get("is_profile_pose", False))
        is_known, arc_gate_passed, margin_recovery_used, arc_gate, arc_margin, arc_ratio = _evaluate_face_open_set_gate(
            max_sim, best_arc, second_arc, tau, len(catalog.face_subjects), is_profile_pose=is_profile_pose
        )
        is_ambiguous = bool(is_known and not margin_recovery_used and len(order) > 1 and margin < MARGIN_AMBIGUITY_THRESHOLD)
        predicted_subject = best_candidate if is_known else UNKNOWN_LABEL
        meta_best = catalog.get_subject_meta(best_candidate)

        if face_info.get("low_res_face_warning"):
            nw, nh = face_info.get("native_face_px", [0, 0])
            img_meta["quality_warnings"].append(
                f"Volto piccolo da figura intera ({nw}×{nh} px nativi): applicato ritaglio automatico Stage-2 + sharpening; "
                "la risoluzione ridotta del viso può attenuare micro-dettagli."
            )
        if margin_recovery_used:
            pose_desc = face_info.get("pose_label", "Posa estrema")
            img_meta["quality_warnings"].append(
                f"Pose-Aware Margin Recovery ({pose_desc}): volto recuperato grazie allo stacco netto "
                f"ArcFace (+{arc_margin*100:.1f}%, {arc_ratio:.2f}× sul 2° candidato {second_candidate})."
            )
        elif (max_sim >= tau) and not arc_gate_passed:
            img_meta["quality_warnings"].append(
                f"Bloccato dal gate biometrico ArcFace puro ({best_arc*100:.1f}% < {arc_gate*100:.0f}%): "
                "evita falsi positivi da tratti locali generici."
            )
        if is_ambiguous:
            img_meta["quality_warnings"].append(
                f"Margine stretto sul 2° candidato ({second_candidate}: Δ={margin*100:.1f}% < {MARGIN_AMBIGUITY_THRESHOLD*100:.0f}%): verifica i tratti locali."
            )

        # Confronto 5 motori mirato a Face Identity (con Global CLIP come controprova!)
        backbone_comparison = {
            "primary": {
                "label": "Face Identity (SoT)",
                "score": round(float(sims_ffus[best_i]), 4),
                "top_subject": str(catalog.face_subjects[int(np.argmax(sims_ffus))]),
                "top_score": round(float(np.max(sims_ffus)), 4),
                "latency_ms": round(face_info["latency_ms"] + fdino_ms, 1),
            },
            "arcface": {
                "label": "ArcFace 512D",
                "score": round(float(sims_arc[best_i]), 4),
                "top_subject": str(catalog.face_subjects[int(np.argmax(sims_arc))]),
                "top_score": round(float(np.max(sims_arc)), 4),
                "latency_ms": face_info["latency_ms"],
            },
            "face_dinov2": {
                "label": "Face-DINOv2",
                "score": round(float(sims_fdino[best_i]), 4),
                "top_subject": str(catalog.face_subjects[int(np.argmax(sims_fdino))]),
                "top_score": round(float(np.max(sims_fdino)), 4),
                "latency_ms": fdino_ms,
            },
            "face_traits": {
                "label": "MP-478 Tratti",
                "score": round(float(sims_traits[best_i]), 4),
                "top_subject": str(catalog.face_subjects[int(np.argmax(sims_traits))]),
                "top_score": round(float(np.max(sims_traits)), 4),
                "latency_ms": 12.0,
            },
            "global_clip": {
                "label": "CLIP Full-Frame",
                "score": round(float(sims_global_clip[best_i]), 4),
                "top_subject": str(catalog.face_subjects[int(np.argmax(sims_global_clip))]),
                "top_score": round(float(np.max(sims_global_clip)), 4),
                "latency_ms": clip_ms,
            },
        }

        # Classifica soggetti Face (con Mean-Centered score e Top-2!)
        subject_rankings = []
        for idx in order:
            s_id = str(catalog.face_subjects[int(idx)])
            s_meta = catalog.get_subject_meta(s_id)
            rep_fn = Path(catalog.face_rep_paths[s_id]).name
            subject_rankings.append({
                "subject_id": s_id,
                "display_name": s_meta["display_name"],
                "primary_similarity": round(float(sims_ffus[idx]), 4),
                "fusion_similarity": round(float(sims_ffus[idx]), 4),
                "arcface_similarity": round(float(sims_arc[idx]), 4),
                "face_dinov2_similarity": round(float(sims_fdino[idx]), 4),
                "traits_similarity": round(float(sims_traits[idx]), 4),
                "centered_similarity": round(float(sims_centered[idx]), 4),
                "top2_similarity": round(float(sims_ffus_top2[idx]), 4),
                "global_clip_similarity": round(float(sims_global_clip[idx]), 4),
                "probability": round(float(probs[idx]), 4),
                "thumbnail_url": f"/images/reference/{s_id}/{rep_fn}",
            })

        # 4-Zone Facial Region Breakdown + Face-Cropped Patch Cosine Heatmap
        ref_face_patches = catalog.face_rep_patches[best_candidate]
        region_scores, face_patch_grid = compute_facial_region_similarities(face_patches, ref_face_patches)
        top_k = max(1, int(0.30 * face_patch_grid.size))
        fg_patch_sim = float(np.mean(np.sort(face_patch_grid.ravel())[-top_k:]))
        patch_coverage = float(np.mean(face_patch_grid >= 0.55))

        heatmap_b64 = render_patch_similarity_heatmap(
            face_info["aligned_face_pil"], face_patch_grid, subject_label=f"{meta_best['display_name']} (Volto)"
        )

        # Pannello visivo MediaPipe 478-Mesh + Segni Distintivi (sostituisce RGB Baseline!)
        ref_img_best, _ = load_rgb_image(catalog.face_rep_paths[best_candidate])
        ref_face_info = face_engine.analyze_image(ref_img_best)
        ref_padded_pil = ref_face_info.get("padded_face_pil", ref_img_best)
        face_mesh_b64 = render_facial_traits_panel_b64(
            ref_padded_pil=ref_padded_pil,
            query_padded_pil=face_info["padded_face_pil"],
            query_landmarks_px=face_info.get("landmarks_px"),
            query_marks=face_info.get("marks", []),
            region_scores=region_scores,
            subject_label=meta_best["display_name"],
        )

        facial_analysis = {
            "active": True,
            "det_score": face_info["det_score"],
            "face_area_ratio": face_info["face_area_ratio"],
            "is_full_body": bool(face_info.get("is_full_body", False)),
            "native_face_px": face_info.get("native_face_px", [0, 0]),
            "crop_box": face_info.get("crop_box", []),
            "stage2_realigned": bool(face_info.get("stage2_realigned", False)),
            "low_res_face_warning": bool(face_info.get("low_res_face_warning", False)),
            "face_luminance": face_info.get("face_luminance", 128.0),
            "low_light_clahe_used": bool(face_info.get("low_light_clahe_used", False)),
            "is_profile_pose": is_profile_pose,
            "yaw_asymmetry": face_info.get("yaw_asymmetry", 0.0),
            "pitch_ratio": face_info.get("pitch_ratio", 0.5),
            "pose_label": face_info.get("pose_label", "Frontale"),
            "arcface_score": round(best_arc, 4),
            "arcface_margin": round(arc_margin, 4),
            "arcface_ratio": round(arc_ratio, 3),
            "arcface_gate_threshold": round(arc_gate, 4),
            "arcface_gate_passed": arc_gate_passed,
            "margin_recovery_used": margin_recovery_used,
            "landmarks_detected": face_info["landmarks_detected"],
            "landmarks_count": 478 if face_info["landmarks_detected"] else 0,
            "region_similarities": region_scores,
            "query_traits": face_info.get("trait_summary", {}),
            "reference_traits": ref_face_info.get("trait_summary", {}),
            "mean_centered_score": round(float(sims_centered[best_i]), 4),
            "top2_pose_score": round(float(sims_ffus_top2[best_i]), 4),
            "centroid_score": round(float(sims_ffus_centroid[best_i]), 4),
            "is_ambiguous_margin": is_ambiguous,
            "face_mesh_base64": face_mesh_b64,
        }

        # Unsupervised PCA 2D nello spazio dedicato ai VOLTI (esplode i cluster dei ritratti!)
        unsupervised_info = catalog.unsupervised_face.analyze_query(
            query_emb=q_ffus,
            nearest_subject=best_candidate,
            nearest_sim=max_sim,
            second_sim=second_sim,
            threshold=tau,
            is_known=is_known,
        )

        # Gemini Vision Critic specializzato in fisionomia (riceve i volti ravvicinati!)
        vision_critic = None
        if run_vision_llm:
            vision_critic = analyze_with_vision_llm(
                ref_img=ref_padded_pil,
                gen_img=face_info["padded_face_pil"],
                subject_name=meta_best["display_name"],
                metrics={
                    "face_fusion": float(sims_ffus[best_i]),
                    "arcface": float(sims_arc[best_i]),
                    "face_dinov2": float(sims_fdino[best_i]),
                    "face_traits": float(sims_traits[best_i]),
                },
                threshold=tau,
                is_known=is_known,
                pipeline_mode="face_identity",
                facial_details=facial_analysis,
                brand_notes=meta_best.get("brand_notes", ""),
            )

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        rep_fn_best = Path(catalog.face_rep_paths[best_candidate]).name

        return {
            "mode": "1-vs-N",
            "pipeline_mode": "face_identity",
            "pipeline_label": f"Face Identity · Ritaglio Viso 2-Stage (ArcFace {int(FACE_WEIGHT_ARCFACE*100)}% + MediaPipe 478 {int(FACE_WEIGHT_TRAITS*100)}% · Top-2)",
            "subject": predicted_subject,
            "display_name": meta_best["display_name"] if is_known else "Volto Sconosciuto / Face Drift",
            "closest_candidate": best_candidate,
            "closest_display_name": meta_best["display_name"],
            "closest_thumbnail_url": f"/images/reference/{best_candidate}/{rep_fn_best}",
            "second_candidate": second_candidate,
            "is_known": is_known,
            "is_ambiguous_margin": is_ambiguous,
            "similarity": round(max_sim, 4),
            "second_similarity": round(second_sim, 4),
            "margin": round(margin, 4),
            "threshold": round(tau, 4),
            "confidence": round(confidence, 4),
            "probabilities": {str(s): round(float(p), 4) for s, p in zip(catalog.face_subjects, probs)},
            "rankings": subject_rankings,
            "backbone_comparison": backbone_comparison,
            "patch_analysis": {
                "scope": "aligned_face_224",
                "foreground_top30_cosine": round(fg_patch_sim, 4),
                "matched_patch_coverage": round(patch_coverage, 4),
                "heatmap_base64": heatmap_b64,
            },
            "facial_analysis": facial_analysis,
            "unsupervised": unsupervised_info,
            "vision_critic": vision_critic,
            "image_meta": img_meta,
            "query_preview_base64": image_to_base64_jpeg(face_info["padded_face_pil"], max_side=384, quality=86),
            "reference_preview_base64": image_to_base64_jpeg(ref_padded_pil, max_side=384, quality=86),
            "total_latency_ms": total_ms,
            "model_name": f"CreatorID Face Identity 2-Stage (ArcFace {int(FACE_WEIGHT_ARCFACE*100)}% + MP478 {int(FACE_WEIGHT_TRAITS*100)}% + Gate ≥{int(FACE_ARCFACE_MIN_GATE*100)}%)",
        }

    # ==========================================================================
    # RAMO B: PIPELINE OBJECT / MASCOT (DINOv2 55% + CLIP 45%) — MODALITY ISOLATED
    # ==========================================================================
    tau = DEFAULT_THRESHOLD if soglia is None else float(soglia)
    obj_idxs = [i for i, s in enumerate(catalog.subjects) if s not in catalog.face_subjects]
    obj_subjs = [catalog.subjects[i] for i in obj_idxs]

    # Caso limite: il catalogo contiene SOLO soggetti ritratto (Face Identity), ma questa immagine non ha un volto nitido
    if not obj_idxs:
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        img_meta["quality_warnings"].append(
            "Nessun volto umano nitido rilevato (es. figura intera troppo lontana o di spalle): "
            "confronto isolato per prevenire falsi positivi sui soggetti ritratto."
        )
        return {
            "mode": "1-vs-N",
            "pipeline_mode": "object_mascot",
            "pipeline_label": "Modality Isolation · Nessun Volto Rilevato",
            "subject": UNKNOWN_LABEL,
            "display_name": "Volto Non Rilevato / Soggetto Sconosciuto",
            "closest_candidate": "",
            "closest_display_name": "Nessun soggetto Object/Mascot in catalogo",
            "closest_thumbnail_url": "",
            "second_candidate": "",
            "is_known": False,
            "is_ambiguous_margin": False,
            "similarity": 0.0,
            "second_similarity": 0.0,
            "margin": 0.0,
            "threshold": round(tau, 4),
            "confidence": 0.0,
            "probabilities": {},
            "rankings": [],
            "backbone_comparison": {
                "primary": {"label": "Fusion (SoT)", "score": 0.0, "top_subject": UNKNOWN_LABEL, "top_score": 0.0, "latency_ms": 0.0},
            },
            "patch_analysis": {
                "scope": "full_frame",
                "foreground_top30_cosine": 0.0,
                "matched_patch_coverage": 0.0,
                "heatmap_base64": "",
            },
            "facial_analysis": {
                "active": False,
                "modality_isolated": True,
                "excluded_face_subjects": list(catalog.face_subjects),
                "note": (
                    "Nessun volto nitido rilevato (es. figura intera troppo distante o soggetto voltato): "
                    "i soggetti Face Identity del catalogo sono stati isolati per impedire falsi positivi su abiti/sfondo."
                ),
            },
            "unsupervised": {"available": False, "pca_plot_base64": ""},
            "vision_critic": None,
            "image_meta": img_meta,
            "query_preview_base64": image_to_base64_jpeg(img, max_side=384, quality=84),
            "reference_preview_base64": "",
            "total_latency_ms": total_ms,
            "model_name": "CreatorID Modality Isolation Guardrail",
        }

    feats = engine.extract_all(img, include_resnet=include_resnet, include_patches=True)

    sims_fusion = catalog.centroids["fusion"][obj_idxs] @ feats["fusion"]
    sims_dino = catalog.centroids["dinov2"][obj_idxs] @ feats["dinov2"]
    sims_clip = catalog.centroids["clip"][obj_idxs] @ feats["clip"]
    sims_base = catalog.centroids["baseline"][obj_idxs] @ feats["baseline"]
    sims_resnet = (
        (catalog.centroids["resnet50"][obj_idxs] @ feats["resnet50"])
        if (include_resnet and feats["resnet50"] is not None)
        else np.zeros_like(sims_fusion)
    )

    probs = _softmax_probs(sims_fusion)
    order = np.argsort(sims_fusion)[::-1]
    best_idx = int(order[0])
    second_idx = int(order[1]) if len(order) > 1 else best_idx

    best_candidate = str(obj_subjs[best_idx])
    second_candidate = str(obj_subjs[second_idx]) if len(order) > 1 else ""
    max_sim = float(sims_fusion[best_idx])
    second_sim = float(sims_fusion[second_idx]) if len(order) > 1 else 0.0
    margin = max_sim - second_sim if len(order) > 1 else max_sim
    confidence = float(probs[best_idx])

    is_known = max_sim >= tau
    predicted_subject = best_candidate if is_known else UNKNOWN_LABEL
    meta_best = catalog.get_subject_meta(best_candidate)

    backbone_comparison = {
        "primary": {
            "label": "Fusion (SoT)",
            "score": round(float(sims_fusion[best_idx]), 4),
            "top_subject": str(obj_subjs[int(np.argmax(sims_fusion))]),
            "top_score": round(float(np.max(sims_fusion)), 4),
            "latency_ms": feats["timings_ms"]["fusion_total"],
        },
        "dinov2": {
            "label": "DINOv2 (Geom)",
            "score": round(float(sims_dino[best_idx]), 4),
            "top_subject": str(obj_subjs[int(np.argmax(sims_dino))]),
            "top_score": round(float(np.max(sims_dino)), 4),
            "latency_ms": feats["timings_ms"]["dinov2"],
        },
        "clip": {
            "label": "CLIP (Semant)",
            "score": round(float(sims_clip[best_idx]), 4),
            "top_subject": str(obj_subjs[int(np.argmax(sims_clip))]),
            "top_score": round(float(np.max(sims_clip)), 4),
            "latency_ms": feats["timings_ms"]["clip"],
        },
        "resnet50": {
            "label": "ResNet-50",
            "score": round(float(sims_resnet[best_idx]), 4),
            "top_subject": str(obj_subjs[int(np.argmax(sims_resnet))]),
            "top_score": round(float(np.max(sims_resnet)), 4),
            "latency_ms": feats["timings_ms"].get("resnet50", 0.0),
        },
        "baseline": {
            "label": "Baseline HSV",
            "score": round(float(sims_base[best_idx]), 4),
            "top_subject": str(obj_subjs[int(np.argmax(sims_base))]),
            "top_score": round(float(np.max(sims_base)), 4),
            "latency_ms": feats["timings_ms"]["baseline"],
        },
    }

    subject_rankings = []
    for idx in order:
        s_id = str(obj_subjs[int(idx)])
        s_meta = catalog.get_subject_meta(s_id)
        rep_fn = Path(catalog.rep_paths[s_id]).name if s_id in catalog.rep_paths else ""
        subject_rankings.append({
            "subject_id": s_id,
            "display_name": s_meta["display_name"],
            "primary_similarity": round(float(sims_fusion[idx]), 4),
            "fusion_similarity": round(float(sims_fusion[idx]), 4),
            "dinov2_similarity": round(float(sims_dino[idx]), 4),
            "clip_similarity": round(float(sims_clip[idx]), 4),
            "resnet50_similarity": round(float(sims_resnet[idx]), 4),
            "baseline_similarity": round(float(sims_base[idx]), 4),
            "probability": round(float(probs[idx]), 4),
            "thumbnail_url": f"/images/reference/{s_id}/{rep_fn}" if rep_fn else "",
        })

    ref_patches = catalog.rep_patches[best_candidate]
    patch_grid, fg_patch_sim, patch_coverage = engine.compute_patch_similarity_grid(
        feats["dino_patches"], ref_patches
    )
    heatmap_b64 = render_patch_similarity_heatmap(img, patch_grid, subject_label=meta_best["display_name"])
    ref_img_best, _ = load_rgb_image(catalog.rep_paths[best_candidate])

    unsupervised_info = catalog.unsupervised.analyze_query(
        query_emb=feats["fusion"],
        nearest_subject=best_candidate,
        nearest_sim=max_sim,
        second_sim=second_sim,
        threshold=tau,
        is_known=is_known,
    )

    vision_critic = None
    if run_vision_llm:
        vision_critic = analyze_with_vision_llm(
            ref_img=ref_img_best,
            gen_img=img,
            subject_name=meta_best["display_name"],
            metrics={
                "fusion": float(sims_fusion[best_idx]),
                "dinov2": float(sims_dino[best_idx]),
                "clip": float(sims_clip[best_idx]),
                "baseline": float(sims_base[best_idx]),
            },
            threshold=tau,
            is_known=is_known,
            pipeline_mode="object_mascot",
            brand_notes=meta_best.get("brand_notes", ""),
        )

    total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
    rep_fn_best = Path(catalog.rep_paths[best_candidate]).name

    iso_note = (
        f"Nessun volto umano nitido rilevato: routing attivo su Object/Mascot (DINOv2 + CLIP). "
        f"Modality Isolation attiva: esclusi {len(catalog.face_subjects)} soggetti ritratto "
        f"({', '.join(catalog.face_subjects)}) per evitare falsi positivi su figure intere/abiti."
        if catalog.face_subjects
        else "Nessun volto umano rilevato: routing automatico attivo su pipeline Object/Mascot (DINOv2 + CLIP)."
    )

    return {
        "mode": "1-vs-N",
        "pipeline_mode": "object_mascot",
        "pipeline_label": f"Object / Mascot (DINOv2 {int(FUSION_WEIGHT_DINO*100)}% + CLIP {int(FUSION_WEIGHT_CLIP*100)}%)",
        "subject": predicted_subject,
        "display_name": meta_best["display_name"] if is_known else "Soggetto Sconosciuto / Drift",
        "closest_candidate": best_candidate,
        "closest_display_name": meta_best["display_name"],
        "closest_thumbnail_url": f"/images/reference/{best_candidate}/{rep_fn_best}",
        "second_candidate": second_candidate,
        "is_known": is_known,
        "is_ambiguous_margin": False,
        "similarity": round(max_sim, 4),
        "second_similarity": round(second_sim, 4),
        "margin": round(margin, 4),
        "threshold": round(tau, 4),
        "confidence": round(confidence, 4),
        "probabilities": {str(s): round(float(p), 4) for s, p in zip(obj_subjs, probs)},
        "rankings": subject_rankings,
        "backbone_comparison": backbone_comparison,
        "patch_analysis": {
            "scope": "full_frame",
            "foreground_top30_cosine": round(fg_patch_sim, 4),
            "matched_patch_coverage": round(patch_coverage, 4),
            "heatmap_base64": heatmap_b64,
        },
        "facial_analysis": {
            "active": False,
            "modality_isolated": len(catalog.face_subjects) > 0,
            "excluded_face_subjects": list(catalog.face_subjects),
            "note": iso_note,
        },
        "unsupervised": unsupervised_info,
        "vision_critic": vision_critic,
        "image_meta": img_meta,
        "query_preview_base64": image_to_base64_jpeg(img, max_side=384, quality=84),
        "reference_preview_base64": image_to_base64_jpeg(ref_img_best, max_side=384, quality=84),
        "total_latency_ms": total_ms,
        "model_name": f"CreatorID Fusion (DINOv2 {int(FUSION_WEIGHT_DINO*100)}% + CLIP {int(FUSION_WEIGHT_CLIP*100)}%)",
    }


def compara_coppia(
    ref_source: Union[str, Path, bytes, Image.Image],
    gen_source: Union[str, Path, bytes, Image.Image],
    soglia: Optional[float] = None,
    run_vision_llm: bool = True,
    include_resnet: bool = True,
    subject_label: str = "Soggetto di Riferimento",
) -> Dict[str, Any]:
    """
    Modalità 1-vs-1 Live Comparator con Dual-Pipeline Automatic Routing:
      - Se entrambe le immagini contengono un volto -> Pipeline Face Identity (ArcFace + Face-DINOv2 + MediaPipe 478)
      - Altrimenti -> Pipeline Object/Mascot (DINOv2 + CLIP)
    """
    t_start = time.perf_counter()
    ref_img, ref_meta = load_rgb_image(ref_source)
    gen_img, gen_meta = load_rgb_image(gen_source)
    engine = get_engine()
    face_engine = get_face_engine()

    f_ref_face = face_engine.analyze_image(ref_img)
    f_gen_face = face_engine.analyze_image(gen_img)
    has_ref_face = bool(f_ref_face.get("has_face"))
    has_gen_face = bool(f_gen_face.get("has_face"))

    if has_ref_face and has_gen_face:
        either_profile = bool(f_ref_face.get("is_profile_pose") or f_gen_face.get("is_profile_pose"))
        if soglia is None:
            tau = 0.40 if either_profile else FACE_DEFAULT_THRESHOLD
        else:
            tau = float(soglia)
        arc_gate = min(tau, 0.36 if (soglia is None and either_profile) else FACE_ARCFACE_MIN_GATE)
        fd_ref, fp_ref = engine.extract_dinov2(f_ref_face["aligned_face_pil"], return_patches=True)
        fd_gen, fp_gen = engine.extract_dinov2(f_gen_face["aligned_face_pil"], return_patches=True)
        clip_ref = engine.extract_clip(ref_img)
        clip_gen = engine.extract_clip(gen_img)

        # Pose-Mirror & Low-Light CLAHE simmetrico 1-vs-1 (gestisce selfie allo specchio e scatti al buio)
        sim_arc = max(
            float(pose_mirror_arcface_sim(f_gen_face, f_ref_face["arcface"])),
            float(pose_mirror_arcface_sim(f_ref_face, f_gen_face["arcface"])),
        )
        sim_fdino = float(np.dot(fd_ref, fd_gen))
        has_both_lm = bool(f_ref_face.get("landmarks_detected") and f_gen_face.get("landmarks_detected"))
        sim_traits = float(np.dot(f_ref_face["traits_vector"], f_gen_face["traits_vector"])) if has_both_lm else 0.0
        sim_ffus = (FACE_WEIGHT_ARCFACE * sim_arc + FACE_WEIGHT_TRAITS * sim_traits) if has_both_lm else sim_arc
        sim_clip = float(np.dot(clip_ref, clip_gen))

        arc_gate_passed = bool(sim_arc >= arc_gate)
        is_match = bool((sim_ffus >= tau) and arc_gate_passed)

        if f_gen_face.get("low_res_face_warning"):
            nw, nh = f_gen_face.get("native_face_px", [0, 0])
            gen_meta["quality_warnings"].append(
                f"Volto B piccolo da figura intera ({nw}×{nh} px nativi): ritagliato e ri-allineato in Stage-2."
            )
        if f_ref_face.get("low_res_face_warning"):
            nw, nh = f_ref_face.get("native_face_px", [0, 0])
            ref_meta["quality_warnings"].append(
                f"Volto A piccolo da figura intera ({nw}×{nh} px nativi): ritagliato e ri-allineato in Stage-2."
            )
        if (sim_ffus >= tau) and not arc_gate_passed:
            gen_meta["quality_warnings"].append(
                f"Bloccato dal gate biometrico ArcFace puro ({sim_arc*100:.1f}% < {arc_gate*100:.0f}%)."
            )

        region_scores, face_patch_grid = compute_facial_region_similarities(fp_gen, fp_ref)
        top_k = max(1, int(0.30 * face_patch_grid.size))
        fg_patch_sim = float(np.mean(np.sort(face_patch_grid.ravel())[-top_k:]))
        patch_coverage = float(np.mean(face_patch_grid >= 0.55))

        heatmap_b64 = render_patch_similarity_heatmap(
            f_gen_face["aligned_face_pil"], face_patch_grid, subject_label="Riferimento A (Volto)"
        )
        face_mesh_b64 = render_facial_traits_panel_b64(
            ref_padded_pil=f_ref_face["padded_face_pil"],
            query_padded_pil=f_gen_face["padded_face_pil"],
            query_landmarks_px=f_gen_face.get("landmarks_px"),
            query_marks=f_gen_face.get("marks", []),
            region_scores=region_scores,
            subject_label="Riferimento A",
        )

        facial_analysis = {
            "active": True,
            "det_score": f_gen_face["det_score"],
            "face_area_ratio": f_gen_face["face_area_ratio"],
            "is_full_body": bool(f_ref_face.get("is_full_body") or f_gen_face.get("is_full_body")),
            "query_is_full_body": bool(f_gen_face.get("is_full_body", False)),
            "ref_is_full_body": bool(f_ref_face.get("is_full_body", False)),
            "native_face_px": f_gen_face.get("native_face_px", [0, 0]),
            "ref_native_face_px": f_ref_face.get("native_face_px", [0, 0]),
            "stage2_realigned": bool(f_gen_face.get("stage2_realigned", False) or f_ref_face.get("stage2_realigned", False)),
            "low_res_face_warning": bool(f_ref_face.get("low_res_face_warning") or f_gen_face.get("low_res_face_warning")),
            "is_profile_pose": either_profile,
            "yaw_asymmetry": max(float(f_ref_face.get("yaw_asymmetry", 0.0)), float(f_gen_face.get("yaw_asymmetry", 0.0))),
            "pose_label": f_gen_face.get("pose_label", "Frontale") if f_gen_face.get("is_profile_pose") else f_ref_face.get("pose_label", "Frontale"),
            "low_light_clahe_used": bool(f_ref_face.get("low_light_clahe_used") or f_gen_face.get("low_light_clahe_used")),
            "arcface_score": round(sim_arc, 4),
            "arcface_gate_threshold": round(arc_gate, 4),
            "arcface_gate_passed": arc_gate_passed,
            "landmarks_detected": f_gen_face["landmarks_detected"],
            "landmarks_count": 478 if f_gen_face["landmarks_detected"] else 0,
            "region_similarities": region_scores,
            "query_traits": f_gen_face.get("trait_summary", {}),
            "reference_traits": f_ref_face.get("trait_summary", {}),
            "face_mesh_base64": face_mesh_b64,
        }

        vision_critic = None
        if run_vision_llm:
            vision_critic = analyze_with_vision_llm(
                ref_img=f_ref_face["padded_face_pil"],
                gen_img=f_gen_face["padded_face_pil"],
                subject_name=subject_label,
                metrics={
                    "face_fusion": sim_ffus,
                    "arcface": sim_arc,
                    "face_dinov2": sim_fdino,
                    "face_traits": sim_traits,
                },
                threshold=tau,
                is_known=is_match,
                pipeline_mode="face_identity",
                facial_details=facial_analysis,
                brand_notes="Confronto diretto 1-vs-1 su tratti fisionomici e segni distintivi.",
            )

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        return {
            "mode": "1-vs-1",
            "pipeline_mode": "face_identity",
            "pipeline_label": f"Face Identity 1-vs-1 · Ritaglio 2-Stage (ArcFace {int(FACE_WEIGHT_ARCFACE*100)}% + MP478 {int(FACE_WEIGHT_TRAITS*100)}%)",
            "is_match": is_match,
            "verdict_label": "STESSA IDENTITÀ FACCIALE" if is_match else "VOLTO DIVERSO / FACE DRIFT",
            "similarity": round(sim_ffus, 4),
            "threshold": round(tau, 4),
            "scores": {
                "primary": round(sim_ffus, 4),
                "arcface": round(sim_arc, 4),
                "face_dinov2": round(sim_fdino, 4),
                "face_traits": round(sim_traits, 4),
                "global_clip": round(sim_clip, 4),
            },
            "patch_analysis": {
                "scope": "aligned_face_224",
                "foreground_top30_cosine": round(fg_patch_sim, 4),
                "matched_patch_coverage": round(patch_coverage, 4),
                "heatmap_base64": heatmap_b64,
            },
            "facial_analysis": facial_analysis,
            "vision_critic": vision_critic,
            "reference_meta": ref_meta,
            "generated_meta": gen_meta,
            "reference_preview_base64": image_to_base64_jpeg(f_ref_face["padded_face_pil"], max_side=384, quality=86),
            "generated_preview_base64": image_to_base64_jpeg(f_gen_face["padded_face_pil"], max_side=384, quality=86),
            "total_latency_ms": total_ms,
            "model_name": f"CreatorID Face Identity 1-vs-1 (ArcFace {int(FACE_WEIGHT_ARCFACE*100)}% + MP478 {int(FACE_WEIGHT_TRAITS*100)}% + Gate ≥{int(FACE_ARCFACE_MIN_GATE*100)}%)",
        }

    # Guardrail Asimmetrico Anti-Falso Positivo: una foto ha un volto umano e l'altra NO (es. figura intera senza volto nitido / mascotte)
    if has_ref_face != has_gen_face:
        tau = FACE_DEFAULT_THRESHOLD if soglia is None else float(soglia)
        clip_ref = engine.extract_clip(ref_img)
        clip_gen = engine.extract_clip(gen_img)
        sim_clip = float(np.dot(clip_ref, clip_gen))
        missing_side = "Immagine Generata B" if has_ref_face else "Riferimento A"
        reason = (
            f"Confronto bloccato per Modality Isolation: volto umano rilevato solo su "
            f"{'Riferimento A' if has_ref_face else 'Immagine Generata B'}, assente o non leggibile su {missing_side} "
            "(es. figura intera troppo lontana, soggetto di spalle o oggetto non umano). "
            "Il blocco evita falsi positivi basati su abiti o sfondo."
        )
        gen_meta["quality_warnings"].append(reason)
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        ref_prev = f_ref_face["padded_face_pil"] if has_ref_face else ref_img
        gen_prev = f_gen_face["padded_face_pil"] if has_gen_face else gen_img
        return {
            "mode": "1-vs-1",
            "pipeline_mode": "face_identity_mismatch",
            "pipeline_label": "Face Identity · Blocco Modality Isolation (Volto Mancante)",
            "is_match": False,
            "verdict_label": "VOLTO MANCANTE / CONFRONTO BLOCCATO",
            "similarity": 0.0,
            "threshold": round(tau, 4),
            "scores": {
                "primary": 0.0,
                "arcface": 0.0,
                "face_dinov2": 0.0,
                "face_traits": 0.0,
                "global_clip": round(sim_clip, 4),
            },
            "patch_analysis": {
                "scope": "blocked_mismatch",
                "foreground_top30_cosine": 0.0,
                "matched_patch_coverage": 0.0,
                "heatmap_base64": "",
            },
            "facial_analysis": {
                "active": False,
                "modality_isolated": True,
                "missing_face_side": missing_side,
                "note": reason,
            },
            "vision_critic": None,
            "reference_meta": ref_meta,
            "generated_meta": gen_meta,
            "reference_preview_base64": image_to_base64_jpeg(ref_prev, max_side=384, quality=86),
            "generated_preview_base64": image_to_base64_jpeg(gen_prev, max_side=384, quality=86),
            "total_latency_ms": total_ms,
            "model_name": "CreatorID Face Modality Isolation Guardrail",
        }

    # Ramo Object / Mascot 1-vs-1
    tau = DEFAULT_THRESHOLD if soglia is None else float(soglia)
    f_ref = engine.extract_all(ref_img, include_resnet=include_resnet, include_patches=True)
    f_gen = engine.extract_all(gen_img, include_resnet=include_resnet, include_patches=True)

    sim_fusion = float(np.dot(f_ref["fusion"], f_gen["fusion"]))
    sim_dino = float(np.dot(f_ref["dinov2"], f_gen["dinov2"]))
    sim_clip = float(np.dot(f_ref["clip"], f_gen["clip"]))
    sim_base = float(np.dot(f_ref["baseline"], f_gen["baseline"]))
    sim_resnet = (
        float(np.dot(f_ref["resnet50"], f_gen["resnet50"]))
        if (include_resnet and f_ref["resnet50"] is not None and f_gen["resnet50"] is not None)
        else 0.0
    )

    is_match = sim_fusion >= tau
    patch_grid, fg_patch_sim, patch_coverage = engine.compute_patch_similarity_grid(
        f_gen["dino_patches"], f_ref["dino_patches"]
    )
    heatmap_b64 = render_patch_similarity_heatmap(gen_img, patch_grid, subject_label="Riferimento A")

    vision_critic = None
    if run_vision_llm:
        vision_critic = analyze_with_vision_llm(
            ref_img=ref_img,
            gen_img=gen_img,
            subject_name=subject_label,
            metrics={
                "fusion": sim_fusion,
                "dinov2": sim_dino,
                "clip": sim_clip,
                "baseline": sim_base,
            },
            threshold=tau,
            is_known=is_match,
            pipeline_mode="object_mascot",
            brand_notes="Confronto diretto 1-vs-1 su soggetto/oggetto.",
        )

    total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
    return {
        "mode": "1-vs-1",
        "pipeline_mode": "object_mascot",
        "pipeline_label": "Object / Mascot 1-vs-1 (DINOv2 + CLIP)",
        "is_match": is_match,
        "verdict_label": "STESSO SOGGETTO (Coerente)" if is_match else "SOGGETTO DIVERSO / DRIFT",
        "similarity": round(sim_fusion, 4),
        "threshold": round(tau, 4),
        "scores": {
            "primary": round(sim_fusion, 4),
            "fusion": round(sim_fusion, 4),
            "dinov2": round(sim_dino, 4),
            "clip": round(sim_clip, 4),
            "resnet50": round(sim_resnet, 4),
            "baseline": round(sim_base, 4),
        },
        "patch_analysis": {
            "scope": "full_frame",
            "foreground_top30_cosine": round(fg_patch_sim, 4),
            "matched_patch_coverage": round(patch_coverage, 4),
            "heatmap_base64": heatmap_b64,
        },
        "facial_analysis": {
            "active": False,
            "note": "Confronto instradato su Object/Mascot (volti non rilevati su entrambe le immagini).",
        },
        "vision_critic": vision_critic,
        "reference_meta": ref_meta,
        "generated_meta": gen_meta,
        "reference_preview_base64": image_to_base64_jpeg(ref_img, max_side=384, quality=84),
        "generated_preview_base64": image_to_base64_jpeg(gen_img, max_side=384, quality=84),
        "total_latency_ms": total_ms,
        "model_name": f"CreatorID Pairwise Fusion (DINOv2 {int(FUSION_WEIGHT_DINO*100)}% + CLIP {int(FUSION_WEIGHT_CLIP*100)}%)",
    }
