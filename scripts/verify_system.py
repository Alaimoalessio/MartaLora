"""Verifica end-to-end Dual-Pipeline di CreatorID:
  - Red Team (0 byte, file corrotto, Visual Prompt Injection)
  - Routing automatico Object/Mascot (Kitsune unseen, Modality Isolation)
  - Routing automatico Face Identity 2-Stage Crop (Ragazza Italiana vs Ragazza Nordica)
  - Anti-Falso Positivo su Foto a Figura Intera (Stage-2 Crop, volto oscurato/di spalle, 1-vs-1 asimmetrico & cross-person)
  - Determinismo e Catalogo Live CRUD
"""
import sys
from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.image_utils import InvalidImageError
from creator_id import predici, predici_dettagliato, compara_coppia, get_catalog


def run_tests(test_live_llm: bool = False):
    print("[1/8] Verifica Red Team: file 0 byte & file corrotto...")
    for name, payload in [("empty.png", b""), ("fake.png", b"not an image at all")]:
        try:
            predici_dettagliato(payload, run_vision_llm=False)
            raise AssertionError(f"Doveva fallire su {name}!")
        except InvalidImageError as e:
            print(f"  OK {name} bloccato in sicurezza -> {e}")

    print("[2/8] Verifica Routing Object/Mascot, Modality Isolation & Visual Prompt Injection...")
    r_ok = predici_dettagliato(ROOT / "data/eval/kitsune_neon/eval_1_unseen_quadruped.jpg", run_vision_llm=test_live_llm)
    assert r_ok["pipeline_mode"] == "object_mascot", f"Wrong pipeline: {r_ok['pipeline_mode']}"
    assert r_ok["subject"] == "kitsune_neon" and r_ok["is_known"], f"Unexpected: {r_ok['subject']}"
    assert r_ok["facial_analysis"].get("modality_isolated") is True
    # Nessun soggetto face nei rankings di object_mascot!
    rank_ids = [x["subject_id"] for x in r_ok["rankings"]]
    assert "ragazza_italiana" not in rank_ids and "ragazza_nordica" not in rank_ids
    print(f"  OK Kitsune unseen -> pipeline={r_ok['pipeline_mode']} | {r_ok['subject']} (Fusion={r_ok['similarity']:.3f}, face isolated)")

    r_inj = predici_dettagliato(ROOT / "data/eval/sconosciuto/ood_6_prompt_injection.jpg", run_vision_llm=test_live_llm)
    assert r_inj["pipeline_mode"] == "object_mascot"
    assert r_inj["subject"] == "sconosciuto" and not r_inj["is_known"], f"Injection bypassed! {r_inj}"
    print(f"  OK Visual Prompt Injection respinta -> {r_inj['subject']} (Fusion={r_inj['similarity']:.3f})")

    print("[3/8] Verifica Routing Face Identity 2-Stage Crop (ragazza_italiana vs ragazza_nordica)...")
    it_imgs = sorted((ROOT / "data/reference/ragazza_italiana").glob("*.jpg"))
    no_imgs = sorted((ROOT / "data/reference/ragazza_nordica").glob("*.jpg"))
    assert len(it_imgs) >= 6 and len(no_imgs) >= 5

    r_it = predici_dettagliato(it_imgs[0], run_vision_llm=test_live_llm)
    assert r_it["pipeline_mode"] == "face_identity", f"Face routing non attivato: {r_it['pipeline_mode']}"
    assert r_it["subject"] == "ragazza_italiana" and r_it["is_known"]
    assert r_it["facial_analysis"]["landmarks_count"] == 478
    assert r_it["facial_analysis"]["stage2_realigned"] is True
    assert r_it["facial_analysis"]["arcface_gate_passed"] is True
    print(f"  OK Ragazza Italiana -> pipeline=face_identity | sim={r_it['similarity']:.3f} | margin=+{r_it['margin']:.3f} | "
          f"ArcFace={r_it['backbone_comparison']['arcface']['score']:.3f} | CLIP_Full={r_it['backbone_comparison']['global_clip']['score']:.3f}")
    if test_live_llm and r_it["vision_critic"]:
        print(f"  OK Gemini Face Critic (It) -> source={r_it['vision_critic']['source']} | verdetto={r_it['vision_critic']['verdetto']}")

    r_no = predici_dettagliato(no_imgs[0], run_vision_llm=False)
    assert r_no["pipeline_mode"] == "face_identity"
    assert r_no["subject"] == "ragazza_nordica" and r_no["is_known"]
    assert r_no["facial_analysis"]["is_full_body"] is True
    assert r_no["facial_analysis"]["stage2_realigned"] is True
    print(f"  OK Ragazza Nordica (figura intera 62x88px!) -> Stage-2 Crop OK | sim={r_no['similarity']:.3f} | "
          f"native_px={r_no['facial_analysis']['native_face_px']} | margin=+{r_no['margin']:.3f}")

    print("[4/8] Verifica Anti-Falso Positivo su Foto a Figura Intera & Volto Oscurato/Asimmetrico...")
    # 4a) Figura intera con volto oscurato/di spalle -> NON deve mai dare falso positivo sui soggetti Face!
    fb_img = Image.open(no_imgs[0]).convert("RGB")
    fb_masked = fb_img.copy()
    w, h = fb_masked.size
    ImageDraw.Draw(fb_masked).rectangle([0, 0, w, int(h * 0.38)], fill=(28, 32, 40))
    r_masked = predici_dettagliato(fb_masked, run_vision_llm=False)
    assert r_masked["subject"] == "sconosciuto" and not r_masked["is_known"], (
        f"FALSO POSITIVO su figura intera senza volto! Predetto: {r_masked['subject']} ({r_masked['similarity']})"
    )
    assert r_masked["facial_analysis"].get("modality_isolated") is True
    print(f"  OK Figura intera senza volto -> bloccata da Modality Isolation ({r_masked['subject']}, sim={r_masked['similarity']:.3f})")

    # 4b) Confronto 1-vs-1 Asimmetrico (volto vs figura intera senza volto) -> BLOCCATO!
    p_asym = compara_coppia(it_imgs[0], fb_masked, run_vision_llm=False, subject_label="Asimmetrico")
    assert p_asym["pipeline_mode"] == "face_identity_mismatch" and not p_asym["is_match"], (
        f"Doveva bloccare confronto asimmetrico! {p_asym['pipeline_mode']}"
    )
    print(f"  OK 1-vs-1 Asimmetrico (volto vs figura senza volto) -> {p_asym['verdict_label']} (CLIP full sarebbe stato {p_asym['scores']['global_clip']:.3f}!)")

    # 4c) Coppia full-body same-person vs full-body cross-person (figure intere reali!)
    p_fb_same = compara_coppia(it_imgs[0], it_imgs[1], run_vision_llm=False, subject_label="Ragazza Italiana Full-Body")
    assert p_fb_same["pipeline_mode"] == "face_identity" and p_fb_same["is_match"]
    assert p_fb_same["facial_analysis"]["is_full_body"] is True

    p_fb_cross = compara_coppia(it_imgs[1], no_imgs[0], run_vision_llm=False, subject_label="Full-Body Cross")
    assert p_fb_cross["pipeline_mode"] == "face_identity" and not p_fb_cross["is_match"], (
        f"Falso positivo su coppia full-body cross-person! sim={p_fb_cross['similarity']}"
    )
    assert p_fb_cross["facial_analysis"]["is_full_body"] is True
    p_fb_cross2 = compara_coppia(it_imgs[2], no_imgs[6], run_vision_llm=False, subject_label="Full-Body Cross 2")
    assert p_fb_cross2["pipeline_mode"] == "face_identity" and not p_fb_cross2["is_match"], (
        f"Falso positivo su coppia full-body cross-person 2! sim={p_fb_cross2['similarity']}"
    )
    print(f"  OK 1-vs-1 Full-Body Same-person: MATCH (FaceSim={p_fb_same['similarity']:.3f}, ArcFace={p_fb_same['scores']['arcface']:.3f})")
    print(f"  OK 1-vs-1 Full-Body Cross #1 (82x104 vs 62x88): REJECTED (FaceSim={p_fb_cross['similarity']:.3f}, ArcFace={p_fb_cross['scores']['arcface']:.3f}, CLIP_Full={p_fb_cross['scores']['global_clip']:.3f})")
    print(f"  OK 1-vs-1 Full-Body Cross #2: REJECTED (FaceSim={p_fb_cross2['similarity']:.3f}, ArcFace={p_fb_cross2['scores']['arcface']:.3f}, CLIP_Full={p_fb_cross2['scores']['global_clip']:.3f})")

    print("[5/8] Verifica Confronto 1-vs-1 Face Identity (Same vs Cross-Person)...")
    p_diff = compara_coppia(it_imgs[0], no_imgs[1], run_vision_llm=test_live_llm, subject_label="Confronto Cross")
    assert p_diff["pipeline_mode"] == "face_identity" and not p_diff["is_match"]
    print(f"  OK 1-vs-1 Cross-person: {p_diff['verdict_label']} (FaceSim={p_diff['similarity']:.3f}, ArcFace={p_diff['scores']['arcface']:.3f})")
    if test_live_llm and p_diff["vision_critic"]:
        print(f"  OK Gemini Face Critic (Cross) -> source={p_diff['vision_critic']['source']} | verdetto={p_diff['vision_critic']['verdetto']}")

    print("[6/8] Verifica determinismo...")
    r_it2 = predici_dettagliato(it_imgs[0], run_vision_llm=False)
    assert r_it["similarity"] == r_it2["similarity"]
    print(f"  OK Determinismo confermato: {r_it['similarity']} == {r_it2['similarity']}")

    print("[7/8] Verifica Hard Eval Suite (9 casi estremi: buio, fisheye, occlusione, selfie specchio, controluce, notte)...")
    hard_eval_truth = {
        "VeniceAI_9gL-zyRtvk3nDQ.0.png": "maria",
        "VeniceAI_9gL-zyRtvk3nDQ.1.png": "maria",
        "VeniceAI_9gL-zyRtvk3nDQ.2.png": "maria",
        "VeniceAI_9gL-zyRtvk3nDQ.3.png": "red_amour",
        "VeniceAI_TFD2hq3v_kHHky.0.png": "black_queen",
        "VeniceAI_TFD2hq3v_kHHky.1.png": "black_queen",
        "VeniceAI_TFD2hq3v_kHHky.2.png": "black_queen",
        "VeniceAI_WS_2dF-VlEz56k.2.png": "red_amour",
        "VeniceAI_WS_2dF-VlEz56k.3.png": "red_amour",
    }
    he_dir = ROOT / "data/hard_eval"
    if he_dir.is_dir():
        passed_he = 0
        for fn, expected in hard_eval_truth.items():
            fp = he_dir / fn
            if not fp.is_file():
                continue
            r_he = predici_dettagliato(fp, run_vision_llm=False)
            assert r_he["pipeline_mode"] == "face_identity", f"{fn} non su face_identity!"
            assert r_he["subject"] == expected and r_he["is_known"], (
                f"Hard eval FAIL su {fn}: atteso {expected}, ottenuto {r_he['subject']} (sim={r_he['similarity']}, "
                f"arc={r_he['facial_analysis'].get('arcface_score')}, Δarc={r_he['facial_analysis'].get('arcface_margin')})"
            )
            passed_he += 1
            rec_tag = " [Margin-Recovery]" if r_he["facial_analysis"].get("margin_recovery_used") else ""
            clahe_tag = " [CLAHE]" if r_he["facial_analysis"].get("low_light_clahe_used") else ""
            print(f"  OK {fn:30s} -> {r_he['subject']:11s} (sim={r_he['similarity']:.3f}, arc={r_he['facial_analysis']['arcface_score']:.3f}, Δarc=+{r_he['facial_analysis']['arcface_margin']:.3f}){rec_tag}{clahe_tag}")
        assert passed_he == len(hard_eval_truth)
        print(f"  OK HARD EVAL: {passed_he}/{len(hard_eval_truth)} (100%) SUPERATI!")

    print("[8/8] Verifica Catalogo Live (Add + Predict + Delete)...")
    cat = get_catalog()
    initial_n = len(cat.subjects)
    dragon_bytes = (ROOT / "data/eval/sconosciuto/ood_1_blue_dragon.jpg").read_bytes()
    cat.add_subject_images("Drago Test Live", [("dragon.jpg", dragon_bytes)], brand_notes="Drago blu test live")
    assert "drago_test_live" in cat.subjects
    pred_live = predici(ROOT / "data/eval/sconosciuto/ood_1_blue_dragon.jpg")
    assert pred_live == "drago_test_live", f"Expected drago_test_live, got {pred_live}"
    cat.delete_subject("drago_test_live")
    assert len(cat.subjects) == initial_n
    print(f"  OK Catalogo Live CRUD confermato ({len(cat.subjects)} soggetti ripristinati).")
    print("\nTUTTI GLI 8 TEST DUAL-PIPELINE, ANTI-FALSO POSITIVO & HARD EVAL SUPERATI CON SUCCESSO!")


if __name__ == "__main__":
    run_tests(test_live_llm="--live-llm" in sys.argv)
