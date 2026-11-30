"""Utilità robuste per caricamento immagini, validazione Red-Team e mappe visive di spiegabilità."""
import base64
from io import BytesIO
from pathlib import Path
from typing import Tuple, Union, Dict, Any

from src.config import MAX_IMAGE_SIDE, MAX_UPLOAD_BYTES

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm


class InvalidImageError(ValueError):
    """Errore esplicito per file corrotti, vuoti, troppo grandi o non validi."""


def load_rgb_image(source: Union[str, Path, bytes, Image.Image]) -> Tuple[Image.Image, Dict[str, Any]]:
    """
    Carica in modo sicuro un'immagine da percorso, bytes o PIL.Image.
    Gestisce EXIF rotation, trasparenza RGBA (compositing su sfondo neutro),
    immagini enormi (downscaling protettivo) e rileva casi limite (vuote/monocromatiche).
    """
    if isinstance(source, Image.Image):
        img = source.copy()
        orig_size = img.size
        file_bytes = None
    elif isinstance(source, (bytes, bytearray)):
        if len(source) == 0:
            raise InvalidImageError("File immagine vuoto (0 byte).")
        if len(source) > MAX_UPLOAD_BYTES:
            raise InvalidImageError(f"File troppo grande ({len(source) / (1024*1024):.1f} MB). Limite: {MAX_UPLOAD_BYTES // (1024*1024)} MB.")
        file_bytes = len(source)
        try:
            img = Image.open(BytesIO(source))
            img.load()
        except (UnidentifiedImageError, OSError, SyntaxError) as e:
            raise InvalidImageError(f"Formato immagine non valido o file corrotto: {e}")
        orig_size = img.size
    else:
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Immagine non trovata: {path}")
        size_b = path.stat().st_size
        if size_b == 0:
            raise InvalidImageError(f"File immagine vuoto (0 byte): {path.name}")
        if size_b > MAX_UPLOAD_BYTES:
            raise InvalidImageError(f"File troppo grande ({size_b / (1024*1024):.1f} MB).")
        file_bytes = size_b
        try:
            img = Image.open(path)
            img.load()
        except (UnidentifiedImageError, OSError, SyntaxError) as e:
            raise InvalidImageError(f"Impossibile decodificare l'immagine '{path.name}': {e}")
        orig_size = img.size

    if orig_size[0] < 8 or orig_size[1] < 8:
        raise InvalidImageError(f"Immagine troppo piccola ({orig_size[0]}x{orig_size[1]} px). Minimo richiesto: 8x8 px.")

    # Correzione orientamento EXIF (foto da smartphone)
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass

    # Gestione alfa / palette / CMYK -> RGB pulito
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        bg = Image.new("RGBA", img.size, (240, 240, 240, 255))
        rgba = img.convert("RGBA")
        img = Image.alpha_composite(bg, rgba).convert("RGB")
    elif img.mode != "RGB":
        img = img.convert("RGB")

    # Protezione da immagini enormi (Red Team caso limite)
    was_resized = False
    if max(img.size) > MAX_IMAGE_SIDE:
        img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
        was_resized = True

    # Analisi qualità / entropia di base (es. foto completamente nera / bianca / al buio)
    arr = np.asarray(img.resize((64, 64)), dtype=np.float32) / 255.0
    brightness = float(np.mean(arr))
    contrast = float(np.std(arr))
    is_blank = contrast < 0.015
    is_very_dark = brightness < 0.08
    is_overexposed = brightness > 0.96

    meta = {
        "original_width": orig_size[0],
        "original_height": orig_size[1],
        "processed_width": img.size[0],
        "processed_height": img.size[1],
        "was_resized": was_resized,
        "file_bytes": file_bytes,
        "brightness": round(brightness, 4),
        "contrast": round(contrast, 4),
        "quality_warnings": [],
    }
    if is_blank:
        meta["quality_warnings"].append("Immagine quasi uniforme/vuota (contrasto bassissimo): affidabilità ridotta.")
    elif is_very_dark:
        meta["quality_warnings"].append("Immagine molto scura / sottoesposta: la similarità può calare.")
    elif is_overexposed:
        meta["quality_warnings"].append("Immagine sovraesposta / quasi bianca: dettagli del soggetto persi.")

    return img, meta


def image_to_base64_jpeg(img: Image.Image, max_side: int = 512, quality: int = 86) -> str:
    """Converte una PIL.Image in stringa base64 JPEG (senza prefisso data URI)."""
    copy = img.copy()
    if max(copy.size) > max_side:
        copy.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = BytesIO()
    copy.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def render_patch_similarity_heatmap(
    query_img: Image.Image,
    patch_sim_grid: np.ndarray,
    subject_label: str = "",
) -> str:
    """
    Genera una visualizzazione affiancata (Immagine Analizzata + Mappa Spaziale di Similarità Cosenica
    per patch DINOv2) in stile dark dashboard, restituita come PNG base64.
    """
    display_img = query_img.copy()
    display_img.thumbnail((384, 384), Image.Resampling.LANCZOS)
    w, h = display_img.size

    # Normalizzazione robusta preservando il segnale assoluto in [0.15, 0.85]
    grid = np.asarray(patch_sim_grid, dtype=np.float32)
    grid_norm = np.clip((grid - 0.15) / 0.70, 0.0, 1.0)

    # Upscaling bicubico della griglia patch -> dimensione immagine
    heat_pil = Image.fromarray((grid_norm * 255).astype(np.uint8), mode="L").resize(
        (w, h), Image.Resampling.BICUBIC
    )
    heat_arr = np.asarray(heat_pil, dtype=np.float32) / 255.0

    # Colormap turbo/inferno ad alto contrasto
    colormap = cm.get_cmap("turbo")
    heat_rgba = colormap(heat_arr)
    heat_rgb = (heat_rgba[:, :, :3] * 255).astype(np.uint8)

    orig_arr = np.asarray(display_img, dtype=np.float32)
    alpha = 0.52
    overlay = np.clip((1 - alpha) * orig_arr + alpha * heat_rgb.astype(np.float32), 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), dpi=130)
    fig.patch.set_facecolor("#0b1120")

    axes[0].imshow(display_img)
    axes[0].set_title("Immagine Generata (Input)", color="#e2e8f0", fontsize=9.5, fontweight="bold", pad=6)
    axes[0].axis("off")

    im = axes[1].imshow(overlay)
    title_right = f"Patch Cosine Heatmap vs {subject_label}" if subject_label else "Patch Cosine Heatmap (DINOv2)"
    axes[1].set_title(title_right, color="#38bdf8", fontsize=9.5, fontweight="bold", pad=6)
    axes[1].axis("off")

    # Colorbar compatta
    sm = plt.cm.ScalarMappable(cmap="turbo", norm=plt.Normalize(vmin=0.15, vmax=0.85))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes[1], fraction=0.046, pad=0.03)
    cbar.ax.tick_params(colors="#94a3b8", labelsize=7.5)
    cbar.set_label("Cosine Sim Patch", color="#cbd5e1", fontsize=7.5)

    plt.tight_layout(pad=0.8)
    buf = BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def compute_rgb_histogram_comparison_b64(img_a: Image.Image, img_b: Image.Image, label_a: str = "Riferimento", label_b: str = "Generata") -> str:
    """
    Visualizza il profilo cromatico RGB/Luminanza comparato tra immagine generata e riferimento
    per spiegare visivamente perché la Baseline colore fallisce sui cambi di luce/sfondo.
    """
    arr_a = np.asarray(img_a.resize((128, 128)), dtype=np.float32)
    arr_b = np.asarray(img_b.resize((128, 128)), dtype=np.float32)

    fig, ax = plt.subplots(figsize=(6.4, 2.3), dpi=120)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0f172a")

    bins = np.linspace(0, 255, 33)
    centers = 0.5 * (bins[:-1] + bins[1:])
    colors = [("#ef4444", "R"), ("#22c55e", "G"), ("#3b82f6", "B")]

    for idx, (col, ch) in enumerate(colors):
        ha, _ = np.histogram(arr_a[:, :, idx], bins=bins, density=True)
        hb, _ = np.histogram(arr_b[:, :, idx], bins=bins, density=True)
        ax.plot(centers, ha, color=col, linestyle="--", linewidth=1.2, alpha=0.65, label=f"{ch} ({label_a})")
        ax.plot(centers, hb, color=col, linestyle="-", linewidth=1.8, alpha=0.95, label=f"{ch} ({label_b})")

    ax.set_title("Confronto Distribuzione Cromatica RGB (Baseline vs Input)", color="#cbd5e1", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Intensità pixel (0–255)", color="#94a3b8", fontsize=7.5)
    ax.set_ylabel("Densità", color="#94a3b8", fontsize=7.5)
    ax.tick_params(colors="#94a3b8", labelsize=7)
    ax.grid(alpha=0.15, color="#64748b")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.legend(ncol=3, fontsize=6.5, facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", loc="upper right")
    plt.tight_layout(pad=0.6)

    buf = BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")
