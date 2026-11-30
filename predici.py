"""
Predici — Interfaccia CLI ufficiale del sistema CreatorID (Source of Truth: creator_id.py).
Speculare a predici.py di Sfida Audio.

Uso:
  python3 predici.py <percorso_immagine> [soglia]
  python3 predici.py --compare <immagine_ref> <immagine_gen> [soglia]
"""
import sys
import warnings
warnings.filterwarnings("ignore")

from creator_id import predici, predici_dettagliato, identifica, compara_coppia, DEFAULT_THRESHOLD


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso (1-vs-N catalogo): python3 predici.py <immagine_generata> [soglia]")
        print("Uso (1-vs-1 coppia):   python3 predici.py --compare <ref> <gen> [soglia]")
        sys.exit(1)

    if sys.argv[1] == "--compare":
        if len(sys.argv) < 4:
            print("Specifica entrambe le immagini: python3 predici.py --compare <ref> <gen> [soglia]")
            sys.exit(1)
        soglia = float(sys.argv[4]) if len(sys.argv) > 4 else None
        res = compara_coppia(sys.argv[2], sys.argv[3], soglia=soglia, run_vision_llm=False)
        sc = res.get("scores", {})
        if res["pipeline_mode"].startswith("face_identity"):
            print(
                f"Pipeline: {res['pipeline_mode']} | Verdetto: {res['verdict_label']} | "
                f"FaceSim={res['similarity']:.4f} (τ={res['threshold']:.2f}) | "
                f"ArcFace={sc.get('arcface', 0.0):.4f} | MP478={sc.get('face_traits', 0.0):.4f} | "
                f"CLIP_Full={sc.get('global_clip', 0.0):.4f}"
            )
        else:
            print(
                f"Pipeline: {res['pipeline_mode']} | Verdetto: {res['verdict_label']} | "
                f"Fusion={res['similarity']:.4f} (τ={res['threshold']:.2f}) | "
                f"DINOv2={sc.get('dinov2', 0.0):.4f} | CLIP={sc.get('clip', 0.0):.4f} | "
                f"ResNet50={sc.get('resnet50', 0.0):.4f} | Baseline={sc.get('baseline', 0.0):.4f}"
            )
        sys.exit(0)

    img_path = sys.argv[1]
    soglia = float(sys.argv[2]) if len(sys.argv) > 2 else None
    print(predici(img_path, soglia=soglia))
