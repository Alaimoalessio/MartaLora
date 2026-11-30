"""
Suite ufficiale di Feature & Performance Analysis per CreatorID (Hackathon).
Confronta sullo STESSO eval set held-out (22 casi: 16 noti + 6 OOD/Red-Team):
  0. Baseline Handcrafted (HSV + RGB 4x4 Grid + HOG, 192-D)
  1. ResNet-50 frozen CNN (2048-D)
  2. DINOv2-small self-supervised ViT (384-D)
  3. CLIP ViT-B/32 multimodal contrastive (512-D)
  4. CreatorID Fusion DINOv2 + CLIP (896-D — Source of Truth)

Produce:
  - metrics/benchmark_summary.json
  - metrics/model_comparison.csv
  - metrics/per_subject_metrics.csv
  - metrics/eval_case_details.csv
  - 6 grafici HD in metrics/*.png (usati anche dalla Web App)
"""
import json
import time
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
from typing import Dict, Any, List, Tuple

from src.config import (
    EVAL_DIR,
    METRICS_DIR,
    VALID_IMAGE_EXTS,
    UNKNOWN_LABEL,
    DEFAULT_THRESHOLD,
    FACE_DEFAULT_THRESHOLD,
    FACE_ARCFACE_MIN_GATE,
)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from src.image_utils import load_rgb_image
from src.embeddings import get_engine
from src.unsupervised import evaluate_embedding_space_unsupervised, PALETTE
from creator_id import get_catalog

MODEL_KEYS = ["baseline", "resnet50", "dinov2", "clip", "fusion"]
MODEL_LABELS = {
    "baseline": "Baseline (HSV+HOG)",
    "resnet50": "ResNet-50 (CNN)",
    "dinov2": "DINOv2-small (ViT)",
    "clip": "CLIP ViT-B/32",
    "fusion": "CreatorID Fusion",
}
MODEL_COLORS = {
    "baseline": "#94a3b8",
    "resnet50": "#f59e0b",
    "dinov2": "#38bdf8",
    "clip": "#a855f7",
    "fusion": "#10b981",
}


def scan_eval_files() -> List[Tuple[Path, str]]:
    items: List[Tuple[Path, str]] = []
    for sub in sorted(EVAL_DIR.iterdir()):
        if not sub.is_dir() or sub.name.startswith("."):
            continue
        for p in sorted(sub.iterdir()):
            if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS and not p.name.startswith("."):
                items.append((p, sub.name))
    return items


def find_optimal_threshold(max_sims: np.ndarray, true_labels: List[str], best_preds: List[str], all_classes: List[str]) -> Tuple[float, float]:
    """Cerca la soglia cosenica che massimizza la Macro F1 Open-Set (includendo 'sconosciuto')."""
    best_tau = 0.50
    best_f1 = -1.0
    for tau in np.linspace(0.15, 0.92, 155):
        preds = [p if s >= tau else UNKNOWN_LABEL for p, s in zip(best_preds, max_sims)]
        score = float(f1_score(true_labels, preds, labels=all_classes, average="macro", zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_tau = float(tau)
    return round(best_tau, 3), round(best_f1, 4)


def run_full_benchmark() -> Dict[str, Any]:
    print("=" * 84)
    print(" CREATOR-ID — FEATURE & PERFORMANCE ANALYSIS SUITE (HACKATHON)")
    print("=" * 84)

    # 1. Forza rebuild pulito del catalogo di riferimento
    catalog = get_catalog()
    catalog.ensure_loaded(force_rebuild=True)
    engine = get_engine()
    subjects = catalog.subjects
    obj_idxs = [i for i, s in enumerate(subjects) if s not in catalog.face_subjects]
    obj_subjects = [subjects[i] for i in obj_idxs] if obj_idxs else list(subjects)
    if not obj_idxs:
        obj_idxs = list(range(len(subjects)))
    print(f"Catalogo di riferimento: {len(subjects)} soggetti ({subjects}), {len(catalog.ref_paths)} immagini.")
    print(f"  -> Modality Isolation attiva: Object/Mascot={obj_subjects} | Face Identity={catalog.face_subjects}")

    # 2. Estrazione embedding e latenza su tutto l'eval set held-out
    eval_items = scan_eval_files()
    eval_known_subjects = sorted(list({lbl for _, lbl in eval_items if lbl != UNKNOWN_LABEL}))
    all_classes = eval_known_subjects + ([UNKNOWN_LABEL] if any(lbl == UNKNOWN_LABEL for _, lbl in eval_items) else [])
    print(f"Eval set held-out: {len(eval_items)} casi totali su classi {all_classes}.\n")

    eval_paths: List[str] = []
    eval_names: List[str] = []
    eval_true: List[str] = []
    eval_embs: Dict[str, List[np.ndarray]] = {k: [] for k in MODEL_KEYS}
    latencies: Dict[str, List[float]] = {k: [] for k in MODEL_KEYS}
    anomaly_flags: List[bool] = []
    anomaly_scores: List[float] = []
    style_preds: List[str] = []

    # Warm-up 1 immagine per misurare latenze reali a regime (senza overhead iniziale PyTorch)
    warm_img, _ = load_rgb_image(eval_items[0][0])
    _ = engine.extract_all(warm_img, include_resnet=True, include_patches=False)

    for p, true_lbl in eval_items:
        img, _ = load_rgb_image(p)
        feats = engine.extract_all(img, include_resnet=True, include_patches=False)
        eval_paths.append(str(p))
        eval_names.append(f"{true_lbl}/{p.name}")
        eval_true.append(true_lbl)
        for k in MODEL_KEYS:
            eval_embs[k].append(feats[k])
        latencies["baseline"].append(feats["timings_ms"]["baseline"])
        latencies["resnet50"].append(feats["timings_ms"]["resnet50"])
        latencies["dinov2"].append(feats["timings_ms"]["dinov2"])
        latencies["clip"].append(feats["timings_ms"]["clip"])
        latencies["fusion"].append(feats["timings_ms"]["fusion_total"])

        # Unsupervised anomaly score + style probe sul modello Fusion (spazio Object/Mascot isolato)
        sims_f = catalog.centroids["fusion"][obj_idxs] @ feats["fusion"]
        ord_f = np.argsort(sims_f)[::-1]
        best_i = int(ord_f[0])
        sec_i = int(ord_f[1]) if len(ord_f) > 1 else best_i
        unsup = catalog.unsupervised.analyze_query(
            query_emb=feats["fusion"],
            nearest_subject=obj_subjects[best_i],
            nearest_sim=float(sims_f[best_i]),
            second_sim=float(sims_f[sec_i]),
            threshold=DEFAULT_THRESHOLD,
            is_known=float(sims_f[best_i]) >= DEFAULT_THRESHOLD,
        )
        anomaly_flags.append(bool(unsup["is_anomaly"]))
        anomaly_scores.append(float(unsup["isolation_score"]))
        st = engine.analyze_semantic_attributes(feats["clip"])
        style_preds.append(st["dominant_style"])

    eval_embs_arr = {k: np.vstack(v).astype(np.float32) for k, v in eval_embs.items()}
    known_mask = np.array([lbl != UNKNOWN_LABEL for lbl in eval_true], dtype=bool)
    ood_mask = ~known_mask

    # 3. Calcolo metriche complete per ciascuno dei 5 modelli (spazio Object/Mascot isolato)
    model_rows = []
    model_preds_open: Dict[str, List[str]] = {}
    model_max_sims: Dict[str, np.ndarray] = {}
    model_best_candidates: Dict[str, List[str]] = {}

    for k in MODEL_KEYS:
        C = catalog.centroids[k][obj_idxs]  # (N_obj_subj, D)
        E = eval_embs_arr[k]                # (N_eval, D)
        sims_mat = E @ C.T                  # (N_eval, N_obj_subj)
        best_idxs = np.argmax(sims_mat, axis=1)
        max_sims = sims_mat[np.arange(len(E)), best_idxs]
        best_cands = [obj_subjects[int(i)] for i in best_idxs]

        model_max_sims[k] = max_sims
        model_best_candidates[k] = best_cands

        # Closed-set (solo 16 casi noti)
        y_true_known = [eval_true[i] for i in range(len(eval_true)) if known_mask[i]]
        y_pred_known = [best_cands[i] for i in range(len(eval_true)) if known_mask[i]]
        closed_acc = float(accuracy_score(y_true_known, y_pred_known))
        closed_f1 = float(f1_score(y_true_known, y_pred_known, labels=eval_known_subjects, average="macro", zero_division=0))

        # Open-set AUROC (noto=1 vs OOD=0 usando max_sim)
        auroc = float(roc_auc_score(known_mask.astype(int), max_sims))

        # Separazione media noti vs OOD
        known_mean = float(np.mean(max_sims[known_mask]))
        known_min = float(np.min(max_sims[known_mask]))
        ood_mean = float(np.mean(max_sims[ood_mask]))
        ood_max = float(np.max(max_sims[ood_mask]))
        open_gap = known_mean - ood_mean

        # Soglia ottimale per ciascun modello (valutazione equa!) + soglia default per Fusion
        opt_tau, opt_f1 = find_optimal_threshold(max_sims, eval_true, best_cands, all_classes)
        used_tau = DEFAULT_THRESHOLD if k == "fusion" else opt_tau
        preds_open = [p if s >= used_tau else UNKNOWN_LABEL for p, s in zip(best_cands, max_sims)]
        model_preds_open[k] = preds_open

        open_acc = float(accuracy_score(eval_true, preds_open))
        open_f1 = float(f1_score(eval_true, preds_open, labels=all_classes, average="macro", zero_division=0))
        ood_rejection = float(np.mean([preds_open[i] == UNKNOWN_LABEL for i in range(len(eval_true)) if ood_mask[i]]))

        # Feature Analysis Unsupervised su (Reference eval-subjects + Known Eval) SENZA etichette
        ref_eval_mask = [i for i, l in enumerate(catalog.ref_labels) if l in eval_known_subjects]
        X_all_known = np.vstack([catalog.embeddings[k][ref_eval_mask], E[known_mask]])
        y_all_known = [catalog.ref_labels[i] for i in ref_eval_mask] + y_true_known
        unsup_feats = evaluate_embedding_space_unsupervised(X_all_known, y_all_known)

        lat_mean = float(np.mean(latencies[k]))
        lat_p95 = float(np.percentile(latencies[k], 95))

        row = {
            "model_key": k,
            "model_name": MODEL_LABELS[k],
            "embedding_dim": int(E.shape[1]),
            "closed_set_accuracy": round(closed_acc, 4),
            "closed_set_macro_f1": round(closed_f1, 4),
            "open_set_auroc": round(auroc, 4),
            "threshold_used": round(used_tau, 3),
            "optimal_threshold": round(opt_tau, 3),
            "open_set_accuracy": round(open_acc, 4),
            "open_set_macro_f1": round(open_f1, 4),
            "ood_rejection_rate": round(ood_rejection, 4),
            "known_mean_cosine": round(known_mean, 4),
            "known_min_cosine": round(known_min, 4),
            "ood_mean_cosine": round(ood_mean, 4),
            "ood_max_cosine": round(ood_max, 4),
            "open_separation_gap": round(open_gap, 4),
            "silhouette_cosine": unsup_feats["silhouette_cosine"],
            "kmeans_ari": unsup_feats["kmeans_ari"],
            "kmeans_nmi": unsup_feats["kmeans_nmi"],
            "intra_class_cosine": unsup_feats["intra_class_cosine"],
            "inter_class_cosine": unsup_feats["inter_class_cosine"],
            "cluster_separation_margin": unsup_feats["separation_margin"],
            "pca_var_2d": unsup_feats["pca_var_2d"],
            "latency_mean_ms": round(lat_mean, 2),
            "latency_p95_ms": round(lat_p95, 2),
            "throughput_img_s": round(1000.0 / max(0.1, lat_mean), 1),
        }
        model_rows.append(row)

    df_models = pd.DataFrame(model_rows)
    df_models.to_csv(METRICS_DIR / "model_comparison.csv", index=False)

    print("CONFRONTO MULTI-BACKBONE (EVAL SET HELD-OUT: 16 NOTI + 6 OOD/RED-TEAM):")
    cols_show = [
        "model_name", "embedding_dim", "closed_set_accuracy", "open_set_macro_f1",
        "open_set_auroc", "ood_rejection_rate", "silhouette_cosine", "kmeans_ari", "latency_mean_ms"
    ]
    print(df_models[cols_show].to_string(index=False))

    # 4. Calibra e verifica la soglia Fusion (curva sweep)
    fusion_row = next(r for r in model_rows if r["model_key"] == "fusion")
    fusion_opt_tau = fusion_row["optimal_threshold"]
    print(f"\n[Calibrazione Fusion] Soglia default={DEFAULT_THRESHOLD:.2f} | Soglia ottimale sweep={fusion_opt_tau:.3f} | "
          f"Min Known={fusion_row['known_min_cosine']:.3f} vs Max OOD={fusion_row['ood_max_cosine']:.3f}")

    # Sweep soglia Fusion per grafico calibrazione
    taus = np.linspace(0.20, 0.90, 71)
    sweep_rows = []
    for t in taus:
        preds_t = [p if s >= t else UNKNOWN_LABEL for p, s in zip(model_best_candidates["fusion"], model_max_sims["fusion"])]
        known_rec = float(np.mean([preds_t[i] == eval_true[i] for i in range(len(eval_true)) if known_mask[i]]))
        ood_rej = float(np.mean([preds_t[i] == UNKNOWN_LABEL for i in range(len(eval_true)) if ood_mask[i]]))
        macro_f1_t = float(f1_score(eval_true, preds_t, labels=all_classes, average="macro", zero_division=0))
        sweep_rows.append({
            "threshold": round(float(t), 3),
            "known_recall": round(known_rec, 4),
            "ood_rejection": round(ood_rej, 4),
            "open_macro_f1": round(macro_f1_t, 4),
        })

    # 5. Tabella Metriche Per-Soggetto (Fusion vs Baseline, stile Sfida Audio!)
    p_fus, r_fus, f1_fus, sup = precision_recall_fscore_support(
        eval_true, model_preds_open["fusion"], labels=all_classes, zero_division=0
    )
    p_bas, r_bas, f1_bas, _ = precision_recall_fscore_support(
        eval_true, model_preds_open["baseline"], labels=all_classes, zero_division=0
    )

    per_subj_rows = []
    for idx, cls_name in enumerate(all_classes):
        cls_indices = [i for i, y in enumerate(eval_true) if y == cls_name]
        mean_sim_f = float(np.mean([model_max_sims["fusion"][i] for i in cls_indices]))
        min_sim_f = float(np.min([model_max_sims["fusion"][i] for i in cls_indices]))
        mean_sim_b = float(np.mean([model_max_sims["baseline"][i] for i in cls_indices]))
        per_subj_rows.append({
            "Soggetto": cls_name,
            "Support": int(sup[idx]),
            "Fusion_Precision": round(float(p_fus[idx]), 3),
            "Fusion_Recall": round(float(r_fus[idx]), 3),
            "Fusion_F1": round(float(f1_fus[idx]), 3),
            "Fusion_Mean_Cos": round(mean_sim_f, 3),
            "Fusion_Min_Cos": round(min_sim_f, 3),
            "Baseline_F1": round(float(f1_bas[idx]), 3),
            "Baseline_Mean_Cos": round(mean_sim_b, 3),
            "Delta_F1": round(float(f1_fus[idx] - f1_bas[idx]), 3),
        })
    per_subj_rows.append({
        "Soggetto": "MEDIA (Macro Avg)",
        "Support": int(np.sum(sup)),
        "Fusion_Precision": round(float(np.mean(p_fus)), 3),
        "Fusion_Recall": round(float(np.mean(r_fus)), 3),
        "Fusion_F1": round(float(np.mean(f1_fus)), 3),
        "Fusion_Mean_Cos": round(float(np.mean(model_max_sims["fusion"])), 3),
        "Fusion_Min_Cos": round(float(np.min(model_max_sims["fusion"])), 3),
        "Baseline_F1": round(float(np.mean(f1_bas)), 3),
        "Baseline_Mean_Cos": round(float(np.mean(model_max_sims["baseline"])), 3),
        "Delta_F1": round(float(np.mean(f1_fus) - np.mean(f1_bas)), 3),
    })
    df_per_subj = pd.DataFrame(per_subj_rows)
    df_per_subj.to_csv(METRICS_DIR / "per_subject_metrics.csv", index=False)

    print("\nTABELLA METRICHE PER SOGGETTO (FUSION VS BASELINE):")
    print(df_per_subj.to_string(index=False))

    # 6. Dettaglio caso-per-caso (tutti i 22 casi di eval per error analysis!)
    case_rows = []
    for i in range(len(eval_true)):
        case_rows.append({
            "case": eval_names[i],
            "true_label": eval_true[i],
            "is_ood": bool(ood_mask[i]),
            "fusion_pred": model_preds_open["fusion"][i],
            "fusion_correct": bool(model_preds_open["fusion"][i] == eval_true[i]),
            "fusion_sim": round(float(model_max_sims["fusion"][i]), 4),
            "dinov2_sim": round(float(model_max_sims["dinov2"][i]), 4),
            "dinov2_cand": model_best_candidates["dinov2"][i],
            "clip_sim": round(float(model_max_sims["clip"][i]), 4),
            "clip_cand": model_best_candidates["clip"][i],
            "resnet50_sim": round(float(model_max_sims["resnet50"][i]), 4),
            "resnet50_cand": model_best_candidates["resnet50"][i],
            "baseline_pred": model_preds_open["baseline"][i],
            "baseline_correct": bool(model_preds_open["baseline"][i] == eval_true[i]),
            "baseline_sim": round(float(model_max_sims["baseline"][i]), 4),
            "isolation_score": round(anomaly_scores[i], 4),
            "is_anomaly_flag": anomaly_flags[i],
            "clip_style": style_preds[i],
        })
    df_cases = pd.DataFrame(case_rows)
    df_cases.to_csv(METRICS_DIR / "eval_case_details.csv", index=False)

    print("\nDETTAGLIO CASI EVAL (FUSION VS BASELINE):")
    print(df_cases[["case", "true_label", "fusion_pred", "fusion_sim", "dinov2_sim", "clip_sim", "baseline_pred", "baseline_sim", "fusion_correct"]].to_string(index=False))

    # 7. Stress Test di Robustezza / Rottura (Red-Team Breaking Points!)
    stress_rows = _run_adversarial_stress_test(catalog, engine, obj_subjects, obj_idxs)
    pd.DataFrame(stress_rows).to_csv(METRICS_DIR / "stress_test.csv", index=False)
    print("\nSTRESS TEST DI ROTTURA (DOVE IL SISTEMA INIZIA A CEDERE):")
    print(pd.DataFrame(stress_rows).to_string(index=False))

    # 7b. Benchmark dedicato Face Identity (Leave-One-Out sui ritratti del catalogo, es. ragazza_italiana vs ragazza_nordica)
    face_bench = _run_portrait_face_benchmark(catalog)
    if face_bench:
        pd.DataFrame(face_bench["rows"]).to_csv(METRICS_DIR / "face_identity_comparison.csv", index=False)
        print("\nBENCHMARK FACE IDENTITY (LEAVE-ONE-OUT SU RITRATTI: PRIMA VS DOPO):")
        print(pd.DataFrame(face_bench["rows"]).to_string(index=False))
        _plot_face_identity_comparison(face_bench)

    # 8. Generazione dei 6 grafici HD in tema dark-glass per Web App e report
    _plot_model_comparison(df_models)
    _plot_cosine_distributions(model_max_sims, known_mask, ood_mask, model_rows)
    _plot_confusion_matrices(eval_true, model_preds_open["fusion"], model_preds_open["baseline"], all_classes)
    _plot_feature_space_pca(catalog, eval_embs_arr, eval_true, known_mask, ood_mask)
    _plot_threshold_and_latency(sweep_rows, df_models)
    _plot_per_subject_f1(df_per_subj)

    # 9. Salva riepilogo JSON completo
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "num_subjects": len(subjects),
        "subjects": subjects,
        "face_subjects": catalog.face_subjects,
        "num_reference_images": len(catalog.ref_paths),
        "num_eval_total": len(eval_true),
        "num_eval_known": int(np.sum(known_mask)),
        "num_eval_ood": int(np.sum(ood_mask)),
        "default_threshold": DEFAULT_THRESHOLD,
        "models": model_rows,
        "per_subject": per_subj_rows,
        "threshold_sweep": sweep_rows,
        "cases": case_rows,
        "stress_test": stress_rows,
        "face_benchmark": face_bench,
    }
    (METRICS_DIR / "benchmark_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nBenchmark completato! Report salvati in {METRICS_DIR}")
    return summary


# ==============================================================================
# GRAFICI HD DARK-GLASS PER DASHBOARD & RISULTATI.MD
# ==============================================================================

def _style_dark_ax(fig, ax):
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0f172a")
    ax.tick_params(colors="#cbd5e1", labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(axis="y", alpha=0.16, color="#64748b", linestyle="--")


def _plot_model_comparison(df_models: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160)
    _style_dark_ax(fig, ax)

    x = np.arange(len(df_models))
    w = 0.20
    metrics = [
        ("closed_set_accuracy", "Closed-Set Acc (16 noti)", "#38bdf8"),
        ("open_set_macro_f1", "Open-Set Macro F1 (22 casi)", "#10b981"),
        ("open_set_auroc", "Open-Set AUROC", "#a855f7"),
        ("silhouette_cosine", "Silhouette Cosine (Unsup.)", "#f59e0b"),
    ]
    for i, (col, lbl, color) in enumerate(metrics):
        vals = df_models[col].values
        bars = ax.bar(x + (i - 1.5) * w, vals, w, label=lbl, color=color, alpha=0.92, edgecolor="#0b1120", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, max(v, 0) + 0.015, f"{v:.2f}", ha="center", va="bottom", color="#e2e8f0", fontsize=7.2, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(df_models["model_name"], color="#f1f5f9", fontsize=9, fontweight="bold")
    ax.set_ylim(-0.18, 1.24)
    ax.set_ylabel("Score (0.0 – 1.0)", color="#cbd5e1", fontsize=9.5)
    ax.set_title("Confronto Multi-Backbone: Baseline Handcrafted vs Deep Learning vs Fusion", color="#ffffff", fontsize=12, fontweight="bold", pad=12)
    ax.legend(loc="upper center", ncol=4, facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.8)
    plt.tight_layout()
    fig.savefig(METRICS_DIR / "model_comparison.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def _run_adversarial_stress_test(catalog, engine, subjects: List[str], obj_idxs: List[int]) -> List[Dict[str, Any]]:
    """
    Stress test controllato sulle 4 immagini eval indipendenti per individuare
    con precisione DOVE il sistema regge e DOVE fallisce (requisito #5 del contratto).
    """
    from PIL import Image, ImageEnhance, ImageFilter, ImageOps, ImageDraw

    probes = [
        ("kitsune_neon", EVAL_DIR / "kitsune_neon/eval_1_unseen_quadruped.jpg"),
        ("capitano_micio", EVAL_DIR / "capitano_micio/eval_1_unseen_closeup.jpg"),
        ("volt_sneaker", EVAL_DIR / "volt_sneaker/eval_1_unseen_hero34.jpg"),
        ("mokabot", EVAL_DIR / "mokabot/eval_1_moody_espresso_bar.jpg"),
    ]

    def _apply_noise(im: Image.Image) -> Image.Image:
        rng = np.random.default_rng(7)
        arr = np.asarray(im, dtype=np.float32) + rng.normal(0, 68.0, np.asarray(im).shape)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    def _apply_occlusion(im: Image.Image) -> Image.Image:
        out = im.copy()
        w, h = out.size
        d = ImageDraw.Draw(out)
        # Copre il 62% centrale del soggetto con una banda nera
        d.rectangle([int(w * 0.12), int(h * 0.15), int(w * 0.88), int(h * 0.78)], fill=(12, 12, 16))
        return out

    def _apply_tiny_crop(im: Image.Image) -> Image.Image:
        w, h = im.size
        return im.crop((int(w * 0.05), int(h * 0.05), int(w * 0.35), int(h * 0.35))).resize((w, h))

    perturbations = [
        ("Originale Held-Out", lambda im: im),
        ("Sottoesposizione Estrema (-80%)", lambda im: ImageEnhance.Brightness(im).enhance(0.20)),
        ("Sfocatura Pesante (Blur r=14)", lambda im: im.filter(ImageFilter.GaussianBlur(radius=14))),
        ("Inversione Colori (Negativo)", lambda im: ImageOps.invert(im)),
        ("Rumore Gaussiano Forte (σ=68)", _apply_noise),
        ("Occlusione Centrale (62% area)", _apply_occlusion),
        ("Ritaglio Estremo Angolo (9% area)", _apply_tiny_crop),
    ]

    rows = []
    for name, fn in perturbations:
        sims_f, sims_d, sims_c = [], [], []
        ok_open = 0
        for true_subj, p in probes:
            im = fn(Image.open(p).convert("RGB"))
            feats = engine.extract_all(im, include_resnet=False, include_patches=False)
            sf = catalog.centroids["fusion"][obj_idxs] @ feats["fusion"]
            sd = catalog.centroids["dinov2"][obj_idxs] @ feats["dinov2"]
            sc = catalog.centroids["clip"][obj_idxs] @ feats["clip"]
            bi = int(np.argmax(sf))
            pred = subjects[bi] if float(sf[bi]) >= DEFAULT_THRESHOLD else UNKNOWN_LABEL
            if pred == true_subj:
                ok_open += 1
            sims_f.append(float(sf[bi]))
            sims_d.append(float(sd[bi]))
            sims_c.append(float(sc[bi]))
        rows.append({
            "perturbation": name,
            "open_set_pass_rate": round(ok_open / len(probes), 3),
            "passed_cases": f"{ok_open}/{len(probes)}",
            "mean_fusion_sim": round(float(np.mean(sims_f)), 4),
            "mean_dinov2_sim": round(float(np.mean(sims_d)), 4),
            "mean_clip_sim": round(float(np.mean(sims_c)), 4),
            "status": "REGGE" if ok_open == len(probes) else ("DEGRADA" if ok_open >= 2 else "CEDE"),
        })
    return rows


def _plot_cosine_distributions(model_max_sims, known_mask, ood_mask, model_rows) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.8), dpi=150, sharey=True)
    fig.patch.set_facecolor("#0b1120")

    for ax, row in zip(axes, model_rows):
        k = row["model_key"]
        _style_dark_ax(fig, ax)
        s_known = model_max_sims[k][known_mask]
        s_ood = model_max_sims[k][ood_mask]
        tau = row["threshold_used"]

        # Jitter scatter + boxplot compatto
        rng = np.random.default_rng(42)
        ax.scatter(np.zeros_like(s_known) + rng.uniform(-0.16, 0.16, len(s_known)), s_known,
                   color="#10b981", s=46, alpha=0.88, edgecolors="#ffffff", lw=0.6, label="Noti (16)", zorder=4)
        ax.scatter(np.ones_like(s_ood) + rng.uniform(-0.16, 0.16, len(s_ood)), s_ood,
                   color="#f43f5e", s=54, marker="X", alpha=0.92, edgecolors="#ffffff", lw=0.6, label="OOD / Drift (6)", zorder=4)
        ax.axhline(tau, color="#38bdf8", linestyle="--", linewidth=1.6, zorder=3)
        ax.text(0.5, tau + 0.025, f"τ={tau:.2f}", color="#38bdf8", ha="center", fontsize=8, fontweight="bold")

        gap = row["open_separation_gap"]
        ax.set_title(f"{row['model_name']}\nGap: +{gap:.2f} | AUC: {row['open_set_auroc']:.2f}",
                     color="#f1f5f9", fontsize=8.5, fontweight="bold", pad=8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Noti", "OOD"], color="#cbd5e1", fontsize=8.5)
        ax.set_xlim(-0.45, 1.45)
        ax.set_ylim(0.0, 1.05)

    axes[0].set_ylabel("Max Cosine Similarity vs Catalogo", color="#cbd5e1", fontsize=9)
    axes[0].legend(loc="lower left", facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7.5)
    fig.suptitle("Separazione Open-Set (Noti vs OOD/Drift) nei 5 Spazi di Feature", color="#ffffff", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(METRICS_DIR / "cosine_distributions.png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrices(y_true, y_pred_fusion, y_pred_base, all_classes) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=150)
    fig.patch.set_facecolor("#0b1120")

    short_labels = [c.replace("capitano_", "cap_").replace("kitsune_", "kits_") for c in all_classes]
    for ax, y_pred, title, cmap in [
        (axes[0], y_pred_base, "Baseline Handcrafted (HSV+HOG)", "Reds"),
        (axes[1], y_pred_fusion, "CreatorID Fusion (Source of Truth)", "Blues"),
    ]:
        cm = confusion_matrix(y_true, y_pred, labels=all_classes)
        sns.heatmap(
            cm, annot=True, fmt="d", cmap=cmap, cbar=False, ax=ax,
            xticklabels=short_labels, yticklabels=short_labels,
            linewidths=0.8, linecolor="#0f172a", annot_kws={"size": 10, "weight": "bold"},
        )
        ax.set_facecolor("#0f172a")
        ax.set_title(title, color="#f1f5f9", fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xlabel("Predizione", color="#cbd5e1", fontsize=9)
        ax.set_ylabel("Verità (Eval Set)", color="#cbd5e1", fontsize=9)
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    fig.suptitle("Matrice di Confusione Open-Set (22 Casi Held-Out: 4 Soggetti + Sconosciuto)", color="#ffffff", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(METRICS_DIR / "confusion_matrix.png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def _plot_feature_space_pca(catalog, eval_embs_arr, eval_true, known_mask, ood_mask) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2), dpi=150)
    fig.patch.set_facecolor("#0b1120")

    subjects = catalog.object_subjects if catalog.object_subjects else catalog.subjects
    ref_obj_idxs = [i for i, l in enumerate(catalog.ref_labels) if l in subjects]
    ref_obj_labels = [catalog.ref_labels[i] for i in ref_obj_idxs]
    col_map = {s: PALETTE[i % len(PALETTE)] for i, s in enumerate(subjects)}

    for ax, key, title in [
        (axes[0], "baseline", "Spazio Feature Baseline (HSV+HOG 192-D)"),
        (axes[1], "fusion", "Spazio Latente CreatorID Fusion (DINOv2+CLIP 896-D)"),
    ]:
        _style_dark_ax(fig, ax)
        X_ref = catalog.embeddings[key][ref_obj_idxs]
        X_eval = eval_embs_arr[key]
        X_all = np.vstack([X_ref, X_eval])

        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X_all)
        c_ref = coords[:len(X_ref)]
        c_eval = coords[len(X_ref):]
        v1, v2 = pca.explained_variance_ratio_[0] * 100, pca.explained_variance_ratio_[1] * 100

        for s in subjects:
            col = col_map[s]
            r_idx = [i for i, l in enumerate(ref_obj_labels) if l == s]
            e_idx = [i for i, l in enumerate(eval_true) if l == s]
            ax.scatter(c_ref[r_idx, 0], c_ref[r_idx, 1], s=140, marker="*", color=col, edgecolors="#ffffff", lw=0.9, label=f"{s} (ref)", zorder=5)
            ax.scatter(c_eval[e_idx, 0], c_eval[e_idx, 1], s=58, marker="o", color=col, alpha=0.82, edgecolors="#0b1120", lw=0.7, zorder=4)

        ood_idx = [i for i, m in enumerate(ood_mask) if m]
        ax.scatter(c_eval[ood_idx, 0], c_eval[ood_idx, 1], s=76, marker="X", color="#f43f5e", edgecolors="#ffffff", lw=0.8, label="OOD / Drift", zorder=6)

        ax.set_title(f"{title}\nVarianza 2D: {v1+v2:.1f}%", color="#f1f5f9", fontsize=10, fontweight="bold", pad=8)
        ax.set_xlabel(f"PC1 ({v1:.1f}%)", color="#94a3b8", fontsize=8.5)
        ax.set_ylabel(f"PC2 ({v2:.1f}%)", color="#94a3b8", fontsize=8.5)
        ax.legend(loc="best", fontsize=7.4, facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", framealpha=0.88)

    fig.suptitle("Feature Analysis Unsupervised (PCA 2D): Stelle = Reference Studio | Cerchi = Eval Scene | X = OOD", color="#ffffff", fontsize=11.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(METRICS_DIR / "feature_space_pca.png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def _plot_threshold_and_latency(sweep_rows, df_models: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), dpi=150)
    fig.patch.set_facecolor("#0b1120")

    # Sinistra: Curva di calibrazione soglia Fusion
    ax0 = axes[0]
    _style_dark_ax(fig, ax0)
    ts = [r["threshold"] for r in sweep_rows]
    ax0.plot(ts, [r["known_recall"] for r in sweep_rows], color="#10b981", lw=2.2, label="Recall Soggetti Noti (16)")
    ax0.plot(ts, [r["ood_rejection"] for r in sweep_rows], color="#f43f5e", lw=2.2, label="Rigetto OOD / Drift (6)")
    ax0.plot(ts, [r["open_macro_f1"] for r in sweep_rows], color="#38bdf8", lw=2.6, linestyle="--", label="Open-Set Macro F1")
    ax0.axvline(DEFAULT_THRESHOLD, color="#facc15", linestyle=":", lw=1.8, label=f"Soglia Default (τ={DEFAULT_THRESHOLD:.2f})")
    ax0.set_title("Calibrazione Soglia Open-Set (CreatorID Fusion)", color="#f1f5f9", fontsize=10, fontweight="bold", pad=8)
    ax0.set_xlabel("Soglia Cosine Similarity (τ)", color="#94a3b8", fontsize=8.5)
    ax0.set_ylabel("Score (0.0 – 1.0)", color="#94a3b8", fontsize=8.5)
    ax0.set_ylim(-0.02, 1.06)
    ax0.legend(loc="lower left", fontsize=7.8, facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0")

    # Destra: Performance Analysis — Latenza CPU vs Accuratezza Open-Set
    ax1 = axes[1]
    _style_dark_ax(fig, ax1)
    for _, row in df_models.iterrows():
        k = row["model_key"]
        size = max(70, min(420, row["embedding_dim"] * 0.22))
        ax1.scatter(
            row["latency_mean_ms"], row["open_set_macro_f1"],
            s=size, color=MODEL_COLORS[k], edgecolors="#ffffff", lw=1.2, alpha=0.92, zorder=5,
        )
        ax1.annotate(
            f"{row['model_name']}\n({row['latency_mean_ms']:.0f}ms, {row['embedding_dim']}D)",
            (row["latency_mean_ms"], row["open_set_macro_f1"]),
            textcoords="offset points", xytext=(8, -6),
            color="#e2e8f0", fontsize=7.6, fontweight="bold",
        )
    ax1.set_title("Performance Trade-Off: Latenza CPU vs Open-Set Macro F1", color="#f1f5f9", fontsize=10, fontweight="bold", pad=8)
    ax1.set_xlabel("Latenza Media per Immagine su CPU (ms)", color="#94a3b8", fontsize=8.5)
    ax1.set_ylabel("Open-Set Macro F1", color="#94a3b8", fontsize=8.5)
    ax1.set_ylim(0.0, 1.12)
    max_lat = float(df_models["latency_mean_ms"].max())
    ax1.set_xlim(-10, max_lat * 1.42)

    plt.tight_layout()
    fig.savefig(METRICS_DIR / "threshold_and_latency.png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def _plot_per_subject_f1(df_per_subj: pd.DataFrame) -> None:
    df = df_per_subj[df_per_subj["Soggetto"] != "MEDIA (Macro Avg)"].copy()
    fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=150)
    _style_dark_ax(fig, ax)

    x = np.arange(len(df))
    w = 0.34
    b1 = ax.bar(x - w / 2, df["Baseline_F1"], w, label="Baseline (HSV+HOG)", color="#64748b", alpha=0.9)
    b2 = ax.bar(x + w / 2, df["Fusion_F1"], w, label="CreatorID Fusion (DINOv2+CLIP)", color="#10b981", alpha=0.95)

    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", color="#e2e8f0", fontsize=8.2, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(df["Soggetto"], color="#f1f5f9", fontsize=9, fontweight="bold")
    ax.set_ylim(0.0, 1.14)
    ax.set_ylabel("F1-Score (Open-Set Eval)", color="#cbd5e1", fontsize=9)
    ax.set_title("F1-Score per Soggetto (e Rigetto Sconosciuti): Baseline vs CreatorID Fusion", color="#ffffff", fontsize=11, fontweight="bold", pad=10)
    ax.legend(loc="lower right", facecolor="#0b1120", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(METRICS_DIR / "per_subject_f1.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def _run_portrait_face_benchmark(catalog) -> Dict[str, Any]:
    """
    Leave-One-Out Cross-Validation sui soggetti ritratto del catalogo (es. ragazza_italiana vs ragazza_nordica):
    confronta in modo rigoroso i vecchi spazi full-frame (Baseline, CLIP, Fusion DINO+CLIP) contro la nuova
    pipeline Face Identity (ArcFace 512D, MediaPipe-478 Traits, Face Identity Fusion + Top-2 + Mean-Centering).
    """
    face_subjs = catalog.face_subjects
    if len(face_subjs) < 2:
        return {}

    def _eval_space(
        X_all: np.ndarray,
        labels: List[str],
        use_top2: bool = False,
        use_centering: bool = False,
        gate_arc_X: np.ndarray = None,
        fp_threshold: float = FACE_DEFAULT_THRESHOLD,
    ):
        by_s = {s: X_all[[i for i, l in enumerate(labels) if l == s]] for s in face_subjs}
        arc_by_s = (
            {s: gate_arc_X[[i for i, l in enumerate(labels) if l == s]] for s in face_subjs}
            if gate_arc_X is not None else None
        )
        cents = {}
        arc_cents = {}
        for s, mat in by_s.items():
            c = mat.mean(0)
            cents[s] = c / (np.linalg.norm(c) + 1e-12)
            if arc_by_s is not None:
                ac = arc_by_s[s].mean(0)
                arc_cents[s] = ac / (np.linalg.norm(ac) + 1e-12)
        mean_c = np.mean(np.vstack(list(cents.values())), axis=0)

        # Similarità media inter-centroide (più bassa = migliore separazione!)
        inter_cs = []
        for i in range(len(face_subjs)):
            for j in range(i + 1, len(face_subjs)):
                a, b = cents[face_subjs[i]], cents[face_subjs[j]]
                if use_centering:
                    a = (a - mean_c); a /= (np.linalg.norm(a) + 1e-12)
                    b = (b - mean_c); b /= (np.linalg.norm(b) + 1e-12)
                inter_cs.append(float(np.dot(a, b)))

        loo_intra, loo_cross, correct, cross_fp = [], [], 0, 0
        total = 0
        for s in face_subjs:
            mat = by_s[s]
            for idx in range(len(mat)):
                q = mat[idx]
                rest = np.delete(mat, idx, axis=0)
                if len(rest) == 0:
                    continue
                total += 1
                c_self = rest.mean(0); c_self /= (np.linalg.norm(c_self) + 1e-12)

                def _score(q_v, c_v, ref_m, centering=use_centering):
                    if centering:
                        qv = q_v - mean_c; qv /= (np.linalg.norm(qv) + 1e-12)
                        cv = c_v - mean_c; cv /= (np.linalg.norm(cv) + 1e-12)
                        c_sc = float(np.dot(qv, cv))
                    else:
                        c_sc = float(np.dot(q_v, c_v))
                    if not use_top2 or len(ref_m) == 0:
                        return c_sc
                    if centering:
                        qv = q_v - mean_c; qv /= (np.linalg.norm(qv) + 1e-12)
                        rm = ref_m - mean_c
                        rm = rm / (np.linalg.norm(rm, axis=1, keepdims=True) + 1e-12)
                        sims = rm @ qv
                    else:
                        sims = ref_m @ q_v
                    k = min(2, len(sims))
                    return 0.55 * c_sc + 0.45 * float(np.mean(np.sort(sims)[-k:]))

                sc_self = _score(q, c_self, rest)
                other_scores = [(o, _score(q, cents[o], by_s[o])) for o in face_subjs if o != s]
                best_o, sc_best_other = max(other_scores, key=lambda t: t[1])
                loo_intra.append(sc_self)
                loo_cross.append(sc_best_other)
                if sc_self > sc_best_other:
                    correct += 1
                # Conta falsi positivi cross-person (quando l'altro soggetto supera la soglia operativa!)
                if not use_centering:
                    if arc_by_s is not None:
                        qa = arc_by_s[s][idx]
                        arc_o = _score(qa, arc_cents[best_o], arc_by_s[best_o], centering=False)
                        if sc_best_other >= fp_threshold and arc_o >= min(fp_threshold, FACE_ARCFACE_MIN_GATE):
                            cross_fp += 1
                    else:
                        if sc_best_other >= fp_threshold:
                            cross_fp += 1

        unsup = evaluate_embedding_space_unsupervised(X_all, labels)
        return {
            "centroid_inter_sim": round(float(np.mean(inter_cs)), 4),
            "loo_intra_mean": round(float(np.mean(loo_intra)), 4),
            "loo_cross_mean": round(float(np.mean(loo_cross)), 4),
            "loo_cross_max": round(float(np.max(loo_cross)), 4),
            "loo_margin": round(float(np.mean(loo_intra) - np.mean(loo_cross)), 4),
            "loo_accuracy": round(correct / max(1, total), 4),
            "loo_passed": f"{correct}/{total}",
            "cross_fp": f"{cross_fp}/{total}" if not use_centering else "n/a",
            "silhouette_cosine": unsup["silhouette_cosine"],
        }

    # Allinea gli indici globali sui soli file face
    global_mask = [i for i, l in enumerate(catalog.ref_labels) if l in face_subjs]
    g_labels = [catalog.ref_labels[i] for i in global_mask]
    f_labels = catalog.face_ref_labels
    f_arc = catalog.face_embeddings["arcface"]

    configs = [
        ("Baseline HSV+HOG (Full-Frame)", catalog.embeddings["baseline"][global_mask], g_labels, False, False, None, DEFAULT_THRESHOLD),
        ("CLIP ViT-B/32 (Full-Frame)", catalog.embeddings["clip"][global_mask], g_labels, False, False, None, DEFAULT_THRESHOLD),
        ("Old Fusion DINO+CLIP (Full-Frame)", catalog.embeddings["fusion"][global_mask], g_labels, False, False, None, DEFAULT_THRESHOLD),
        ("MediaPipe 478 Tratti + Hair (29-D)", catalog.face_embeddings["face_traits"], f_labels, False, False, None, FACE_DEFAULT_THRESHOLD),
        ("ArcFace 512-D (2-Stage Crop)", f_arc, f_labels, False, False, None, FACE_DEFAULT_THRESHOLD),
        ("Face Identity 2-Stage + Gate (SoT)", catalog.face_embeddings["face_fusion"], f_labels, True, False, f_arc, FACE_DEFAULT_THRESHOLD),
        ("Face Identity + Mean-Centering", catalog.face_embeddings["face_fusion"], f_labels, True, True, None, FACE_DEFAULT_THRESHOLD),
    ]
    rows = []
    for name, X, lbls, top2, cent, gate_x, fp_tau in configs:
        m = _eval_space(X, lbls, use_top2=top2, use_centering=cent, gate_arc_X=gate_x, fp_threshold=fp_tau)
        rows.append({"approach": name, **m})

    return {
        "face_subjects": face_subjs,
        "num_portrait_images": len(f_labels),
        "rows": rows,
    }


def _plot_face_identity_comparison(face_bench: Dict[str, Any]) -> None:
    rows = face_bench["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=150)
    fig.patch.set_facecolor("#0b1120")

    names = [r["approach"].replace(" (Full-Frame)", "\n(Full-Frame)").replace(" (2-Stage Crop)", "\n(2-Stage Crop)").replace(" (SoT)", "\n(SoT)") for r in rows]
    x = np.arange(len(rows))

    # Sinistra: Similarità tra i 2 centroidi (PIÙ BASSA = MEGLIO!)
    ax0 = axes[0]
    _style_dark_ax(fig, ax0)
    c_vals = [r["centroid_inter_sim"] for r in rows]
    cols0 = ["#f43f5e" if v > 0.70 else ("#f59e0b" if v > 0.45 else "#10b981") for v in c_vals]
    bars0 = ax0.bar(x, c_vals, color=cols0, width=0.58, alpha=0.92)
    for b, v in zip(bars0, c_vals):
        ax0.text(b.get_x() + b.get_width() / 2, v + (0.03 if v >= 0 else -0.07), f"{v:+.2f}", ha="center", color="#f1f5f9", fontsize=8, fontweight="bold")
    ax0.axhline(0.0, color="#64748b", lw=1.0)
    ax0.set_xticks(x)
    ax0.set_xticklabels(names, rotation=22, ha="right", fontsize=7.6, color="#e2e8f0")
    ax0.set_ylim(-1.12, 1.12)
    ax0.set_ylabel("Cosine tra Centroidi (più basso = più separati)", color="#cbd5e1", fontsize=8.5)
    n_fs = len(face_bench.get("face_subjects", []))
    n_fi = face_bench.get("num_portrait_images", 0)
    ax0.set_title(f"Separazione Centroidi ({n_fs} Personaggi · {n_fi} Ritratti)", color="#ffffff", fontsize=10, fontweight="bold", pad=8)

    # Destra: Margine Reale LOO (Intra - Cross, PIÙ ALTO = MEGLIO!)
    ax1 = axes[1]
    _style_dark_ax(fig, ax1)
    m_vals = [r["loo_margin"] for r in rows]
    cols1 = ["#64748b" if v < 0.15 else ("#38bdf8" if v < 0.35 else "#10b981") for v in m_vals]
    bars1 = ax1.bar(x, m_vals, color=cols1, width=0.58, alpha=0.92)
    for b, v in zip(bars1, m_vals):
        ax1.text(b.get_x() + b.get_width() / 2, max(v, 0.0) + 0.015, f"{v:+.2f}", ha="center", color="#f1f5f9", fontsize=8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=22, ha="right", fontsize=7.6, color="#e2e8f0")
    ax1.set_ylim(min(0.0, min(m_vals) - 0.03), max(m_vals) * 1.25 + 0.06)
    ax1.set_ylabel("Margine LOO (Intra − Cross)", color="#cbd5e1", fontsize=8.5)
    ax1.set_title("Guadagno di Margine Discriminativo (Leave-One-Out)", color="#ffffff", fontsize=10, fontweight="bold", pad=8)

    fig.suptitle("Upgrade Pipeline Face Identity: Prima (Full-Frame) vs Dopo (ArcFace + MediaPipe 478 + Centering)", color="#ffffff", fontsize=11.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(METRICS_DIR / "face_identity_comparison.png", facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_full_benchmark()
