"""
Modulo Unsupervised Learning (Lab 12-16):
  - Riduzione dimensionale PCA 2D sullo spazio latente degli embedding
  - Clustering non supervisionato (K-Means, Silhouette cosenica, ARI, NMI, margine intra/inter-classe)
  - Anomaly Detection (Isolation Forest + Z-score cosenico sulla dispersione intra-classe)
  - Generazione live della mappa 2D dello spazio latente con proiezione dell'immagine caricata
"""
import base64
from io import BytesIO
from typing import Dict, Any, List, Optional, Tuple

import src.config  # imposta MPLCONFIGDIR prima di matplotlib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PALETTE = [
    "#38bdf8",  # cyan
    "#f97316",  # orange
    "#a855f7",  # violet
    "#22c55e",  # emerald
    "#f43f5e",  # rose
    "#eab308",  # amber
    "#14b8a6",  # teal
    "#ec4899",  # pink
]


def evaluate_embedding_space_unsupervised(
    X: np.ndarray,
    y_labels: List[str],
) -> Dict[str, float]:
    """
    Valuta in modo non supervisionato quanto bene uno spazio di embedding separa i soggetti:
      - Silhouette Score (metrica coseno)
      - K-Means Adjusted Rand Index (ARI) e Normalized Mutual Information (NMI)
      - Similarità cosenica media Intra-Classe vs Inter-Classe e Margine di Separazione
      - Varianza spiegata dalle prime 2 componenti PCA
    """
    X = np.asarray(X, dtype=np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    X_norm = X / norms

    unique_labels = sorted(list(set(y_labels)))
    label_to_idx = {l: i for i, l in enumerate(unique_labels)}
    y_int = np.array([label_to_idx[l] for l in y_labels], dtype=int)
    n_classes = len(unique_labels)
    n_samples = len(X_norm)

    if n_classes < 2 or n_samples <= n_classes:
        return {
            "silhouette_cosine": 0.0,
            "kmeans_ari": 0.0,
            "kmeans_nmi": 0.0,
            "intra_class_cosine": 0.0,
            "inter_class_cosine": 0.0,
            "separation_margin": 0.0,
            "pca_var_2d": 0.0,
        }

    # Silhouette in spazio cosenico
    sil = float(silhouette_score(X_norm, y_int, metric="cosine"))

    # K-Means non supervisionato (senza etichette)
    km = KMeans(n_clusters=n_classes, n_init=20, random_state=42)
    km_pred = km.fit_predict(X_norm)
    ari = float(adjusted_rand_score(y_int, km_pred))
    nmi = float(normalized_mutual_info_score(y_int, km_pred))

    # Matrice di similarità cosenica a coppie (esclusa diagonale)
    sim_mat = X_norm @ X_norm.T
    intra_vals = []
    inter_vals = []
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            if y_int[i] == y_int[j]:
                intra_vals.append(float(sim_mat[i, j]))
            else:
                inter_vals.append(float(sim_mat[i, j]))

    intra_mean = float(np.mean(intra_vals)) if intra_vals else 0.0
    inter_mean = float(np.mean(inter_vals)) if inter_vals else 0.0
    margin = intra_mean - inter_mean

    # Varianza PCA 2D
    n_comp = min(2, n_samples - 1, X_norm.shape[1])
    pca = PCA(n_components=n_comp, random_state=42)
    pca.fit(X_norm)
    var_2d = float(np.sum(pca.explained_variance_ratio_))

    return {
        "silhouette_cosine": round(sil, 4),
        "kmeans_ari": round(ari, 4),
        "kmeans_nmi": round(n_nmi := nmi, 4),
        "intra_class_cosine": round(intra_mean, 4),
        "inter_class_cosine": round(inter_mean, 4),
        "separation_margin": round(margin, 4),
        "pca_var_2d": round(var_2d, 4),
    }


class UnsupervisedCatalogAnalyzer:
    """
    Modello Unsupervised adattato sul catalogo corrente dei soggetti di riferimento:
      - PCA 2D per visualizzazione dello spazio latente
      - Isolation Forest per Anomaly Detection su vettori di embedding
      - Statistiche di dispersione intra-classe per Z-score di drift
    """

    def __init__(self, space_label: str = "Fusion DINOv2 + CLIP") -> None:
        self.space_label: str = space_label
        self.fitted: bool = False
        self.pca: Optional[PCA] = None
        self.iso_forest: Optional[IsolationForest] = None
        self.ref_embs: Optional[np.ndarray] = None
        self.ref_labels: List[str] = []
        self.subjects: List[str] = []
        self.centroids: Optional[np.ndarray] = None
        self.ref_coords_2d: Optional[np.ndarray] = None
        self.centroid_coords_2d: Optional[np.ndarray] = None
        self.explained_var: Tuple[float, float] = (0.0, 0.0)
        self.intra_sim_mean: float = 0.85
        self.intra_sim_std: float = 0.08
        self.catalog_metrics: Dict[str, float] = {}

    def fit(
        self,
        ref_embs: np.ndarray,
        ref_labels: List[str],
        subjects: List[str],
        centroids: np.ndarray,
    ) -> None:
        if len(ref_embs) < 2 or len(subjects) == 0:
            self.fitted = False
            return

        self.ref_embs = np.asarray(ref_embs, dtype=np.float32)
        self.ref_labels = list(ref_labels)
        self.subjects = list(subjects)
        self.centroids = np.asarray(centroids, dtype=np.float32)

        # 1. PCA 2D
        n_comp = min(2, len(self.ref_embs), self.ref_embs.shape[1])
        self.pca = PCA(n_components=n_comp, random_state=42)
        coords = self.pca.fit_transform(self.ref_embs)
        c_coords = self.pca.transform(self.centroids)
        if n_comp == 1:
            coords = np.hstack([coords, np.zeros((len(coords), 1))])
            c_coords = np.hstack([c_coords, np.zeros((len(c_coords), 1))])
            self.explained_var = (float(self.pca.explained_variance_ratio_[0]), 0.0)
        else:
            self.explained_var = (
                float(self.pca.explained_variance_ratio_[0]),
                float(self.pca.explained_variance_ratio_[1]),
            )

        self.ref_coords_2d = coords
        self.centroid_coords_2d = c_coords

        # 2. Dispersione intra-classe (quanto i reference distano dal proprio centroide)
        subj_to_idx = {s: i for i, s in enumerate(self.subjects)}
        intra_sims = []
        for emb, lbl in zip(self.ref_embs, self.ref_labels):
            if lbl in subj_to_idx:
                c = self.centroids[subj_to_idx[lbl]]
                intra_sims.append(float(np.dot(emb, c)))
        if len(intra_sims) >= 2:
            self.intra_sim_mean = float(np.mean(intra_sims))
            self.intra_sim_std = max(0.04, float(np.std(intra_sims)))
        else:
            self.intra_sim_mean = 0.85
            self.intra_sim_std = 0.08

        # 3. Isolation Forest addestrata nello spazio PCA compatto (evita curse of dimensionality con pochi ref)
        n_iso_comp = min(6, len(self.ref_embs) - 1, self.ref_embs.shape[1])
        if n_iso_comp >= 2 and len(self.ref_embs) >= 4:
            self._iso_pca = PCA(n_components=n_iso_comp, random_state=42)
            X_iso = self._iso_pca.fit_transform(self.ref_embs)
            self.iso_forest = IsolationForest(
                n_estimators=120,
                contamination=0.08,
                random_state=42,
            )
            self.iso_forest.fit(X_iso)
        else:
            self._iso_pca = None
            self.iso_forest = None

        # 4. Metriche di clustering sul catalogo di riferimento
        self.catalog_metrics = evaluate_embedding_space_unsupervised(self.ref_embs, self.ref_labels)
        self.fitted = True

    def project_point(self, emb: np.ndarray) -> Tuple[float, float]:
        if not self.fitted or self.pca is None:
            return (0.0, 0.0)
        p = self.pca.transform(emb.reshape(1, -1))[0]
        if len(p) == 1:
            return (float(p[0]), 0.0)
        return (float(p[0]), float(p[1]))

    def analyze_query(
        self,
        query_emb: np.ndarray,
        nearest_subject: str,
        nearest_sim: float,
        second_sim: float,
        threshold: float,
        is_known: bool,
    ) -> Dict[str, Any]:
        """Calcola coordinate PCA 2D, punteggio Isolation Forest, margine cluster e plot base64."""
        if not self.fitted:
            return {
                "available": False,
                "pca_coords": [0.0, 0.0],
                "isolation_score": 0.0,
                "cosine_z_score": 0.0,
                "cluster_margin": round(float(nearest_sim - second_sim), 4),
                "is_anomaly": not is_known,
                "anomaly_level": "N/D",
                "anomaly_reason": "Catalogo con meno di 2 immagini di riferimento.",
                "latent_map_base64": "",
                "explained_variance_2d": [0.0, 0.0],
            }

        qx, qy = self.project_point(query_emb)
        margin = float(nearest_sim - second_sim)

        # Isolation Forest decision score (>0 inlier, <0 outlier)
        iso_score = 0.0
        iso_flag = False
        if self.iso_forest is not None and self._iso_pca is not None:
            q_iso = self._iso_pca.transform(query_emb.reshape(1, -1))
            iso_score = float(self.iso_forest.decision_function(q_iso)[0])
            iso_flag = iso_score < -0.02

        # Z-score rispetto alla coesione intra-classe dei reference
        z_score = float((self.intra_sim_mean - nearest_sim) / (self.intra_sim_std + 1e-9))

        # Combinazione trasparente: anomalia se fuori soglia, oppure isolamento forte + margine basso
        is_anomaly = (not is_known) or (iso_flag and nearest_sim < threshold + 0.08) or (margin < 0.05 and nearest_sim < 0.72)
        if not is_known:
            level = "ALTA (Fuori Distribuzione / Sconosciuto)"
            reason = (
                f"Similarità cosenica ({nearest_sim:.2f}) sotto soglia ({threshold:.2f}) e "
                f"distanza dal cluster elevata (z={z_score:.1f}σ)."
            )
        elif is_anomaly:
            level = "MEDIA (Possibile Drift di Stile o Ambiguità)"
            reason = (
                f"Soggetto compatibile con '{nearest_subject}', ma posizione periferica nello spazio latente "
                f"(Isolation={iso_score:+.3f}, margine sul 2° candidato={margin:+.2f})."
            )
        else:
            level = "BASSA (Coerente con il Cluster)"
            reason = (
                f"Embedding ben allineato al centroide '{nearest_subject}' "
                f"(margine netto={margin:+.2f}, Isolation={iso_score:+.3f})."
            )

        map_b64 = self.render_latent_map_base64(
            query_xy=(qx, qy),
            nearest_subject=nearest_subject,
            nearest_sim=nearest_sim,
            is_known=is_known,
        )

        return {
            "available": True,
            "pca_coords": [round(qx, 4), round(qy, 4)],
            "isolation_score": round(iso_score, 4),
            "cosine_z_score": round(z_score, 2),
            "cluster_margin": round(margin, 4),
            "is_anomaly": bool(is_anomaly),
            "anomaly_level": level,
            "anomaly_reason": reason,
            "explained_variance_2d": [round(self.explained_var[0], 4), round(self.explained_var[1], 4)],
            "catalog_silhouette": self.catalog_metrics.get("silhouette_cosine", 0.0),
            "latent_map_base64": map_b64,
        }

    def render_latent_map_base64(
        self,
        query_xy: Optional[Tuple[float, float]] = None,
        nearest_subject: str = "",
        nearest_sim: float = 0.0,
        is_known: bool = True,
    ) -> str:
        """Disegna lo spazio latente PCA 2D in tema dark-glass e restituisce PNG base64."""
        if not self.fitted or self.ref_coords_2d is None or self.centroid_coords_2d is None:
            return ""

        fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=130)
        fig.patch.set_facecolor("#0b1120")
        ax.set_facecolor("#0f172a")

        color_map = {s: PALETTE[i % len(PALETTE)] for i, s in enumerate(self.subjects)}

        # Plot punti di riferimento e centroidi per ogni soggetto
        for i, subj in enumerate(self.subjects):
            col = color_map[subj]
            idxs = [k for k, lbl in enumerate(self.ref_labels) if lbl == subj]
            pts = self.ref_coords_2d[idxs]
            cx, cy = self.centroid_coords_2d[i]

            if len(pts) > 0:
                ax.scatter(
                    pts[:, 0], pts[:, 1],
                    s=55, color=col, alpha=0.55, edgecolors="#ffffff", linewidths=0.6,
                    label=f"{subj} (ref)", zorder=3,
                )
                # Raggi dal centroide ai reference
                for px, py in pts:
                    ax.plot([cx, px], [cy, py], color=col, alpha=0.22, linewidth=1.0, zorder=2)

            ax.scatter(
                [cx], [cy],
                s=220, marker="*", color=col, edgecolors="#ffffff", linewidths=1.1,
                zorder=5,
            )
            ax.annotate(
                subj,
                (cx, cy),
                textcoords="offset points",
                xytext=(0, 11),
                ha="center",
                fontsize=8,
                fontweight="bold",
                color=col,
                bbox=dict(boxstyle="round,pad=0.2", fc="#0b1120", ec=col, alpha=0.82, lw=0.8),
                zorder=6,
            )

        # Plot punto query live se fornito
        if query_xy is not None:
            qx, qy = query_xy
            q_col = "#10b981" if is_known else "#f43f5e"
            q_txt = f"QUERY ({nearest_sim*100:.0f}%)" if is_known else f"OOD / DRIFT ({nearest_sim*100:.0f}%)"

            if nearest_subject in self.subjects:
                ci = self.subjects.index(nearest_subject)
                cx, cy = self.centroid_coords_2d[ci]
                ax.plot(
                    [qx, cx], [qy, cy],
                    linestyle="--", linewidth=1.8, color=q_col, alpha=0.9, zorder=4,
                )

            ax.scatter(
                [qx], [qy],
                s=210, marker="D", color=q_col, edgecolors="#ffffff", linewidths=1.6,
                label="Immagine Caricata", zorder=7,
            )
            ax.annotate(
                q_txt,
                (qx, qy),
                textcoords="offset points",
                xytext=(0, -16),
                ha="center",
                fontsize=8.5,
                fontweight="bold",
                color="#ffffff",
                bbox=dict(boxstyle="round,pad=0.25", fc=q_col, ec="#ffffff", alpha=0.92, lw=0.9),
                zorder=8,
            )

        v1, v2 = self.explained_var[0] * 100, self.explained_var[1] * 100
        ax.set_title(
            f"Spazio Latente Unsupervised (PCA 2D su {self.space_label})",
            color="#f1f5f9", fontsize=9.8, fontweight="bold", pad=10,
        )
        ax.set_xlabel(f"PC1 ({v1:.1f}% varianza)", color="#94a3b8", fontsize=8)
        ax.set_ylabel(f"PC2 ({v2:.1f}% varianza)", color="#94a3b8", fontsize=8)
        ax.tick_params(colors="#64748b", labelsize=7.5)
        ax.grid(alpha=0.14, color="#64748b", linestyle="--")
        for spine in ax.spines.values():
            spine.set_color("#334155")

        ax.legend(
            loc="best", fontsize=7.2, facecolor="#0b1120", edgecolor="#334155",
            labelcolor="#e2e8f0", framealpha=0.88,
        )
        plt.tight_layout(pad=0.8)

        buf = BytesIO()
        fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode("utf-8")
