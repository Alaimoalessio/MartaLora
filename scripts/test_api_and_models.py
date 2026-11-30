"""Prefetch HuggingFace vision backbones and verify Gemini Vision API."""
import os
import sys
import base64
from io import BytesIO
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
os.environ["HF_HOME"] = str(ROOT / ".hf_cache")

def prefetch_models():
    from transformers import AutoImageProcessor, AutoModel, CLIPProcessor, CLIPModel
    print("[1/3] Downloading facebook/dinov2-small...")
    AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    AutoModel.from_pretrained("facebook/dinov2-small")
    print("  -> DINOv2-small OK")

    print("[2/3] Downloading microsoft/resnet-50...")
    AutoImageProcessor.from_pretrained("microsoft/resnet-50")
    AutoModel.from_pretrained("microsoft/resnet-50")
    print("  -> ResNet-50 OK")

    print("[3/3] Downloading openai/clip-vit-base-patch32...")
    CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    print("  -> CLIP ViT-B/32 OK")

def test_gemini_vision():
    from PIL import Image
    from openai import OpenAI
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("[API] GEMINI_API_KEY non impostata.")
        return

    # Tiny 32x32 red square image
    img = Image.new("RGB", (32, 32), color=(220, 40, 40))
    buf = BytesIO()
    img.save(buf, format="JPEG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    client = OpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        timeout=30,
        max_retries=1,
    )
    for model_name in ["gemini-flash-lite-latest", "gemini-2.5-flash", "gemini-2.0-flash"]:
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Di che colore è questa immagine? Rispondi in 2 parole in italiano."},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    }
                ],
                temperature=0.0,
                max_tokens=30,
            )
            txt = resp.choices[0].message.content
            print(f"[API] Model {model_name} OK -> {txt!r}")
            return
        except Exception as e:
            print(f"[API] Model {model_name} failed: {type(e).__name__}: {str(e)[:200]}")

if __name__ == "__main__":
    if "--api-only" in sys.argv:
        test_gemini_vision()
    elif "--models-only" in sys.argv:
        prefetch_models()
    else:
        test_gemini_vision()
        prefetch_models()
