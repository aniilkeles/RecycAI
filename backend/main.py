"""
RecycAI — Waste Classification Web App (v2.0)
Loads an EfficientNet-B0 model trained on 8 waste classes and serves predictions.
"""

import json
import io
from pathlib import Path


import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "backend" / "recycling_model__1_.pth"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"
CONFIG_PATH = BASE_DIR / "config.json"
FRONTEND_DIR = BASE_DIR / "frontend"

# ── Load config ──────────────────────────────────────────────────────────────
with open(CONFIG_PATH, "r") as f:
    CONFIG = json.load(f)

IMAGE_SIZE = CONFIG.get("image_size", 224)
MODEL_ARCH = CONFIG.get("model", "efficientnet_b0")
NUM_CLASSES_CONFIG = CONFIG.get("num_classes", 8)

# ── Load class names ─────────────────────────────────────────────────────────
with open(CLASS_NAMES_PATH, "r") as f:
    CLASS_NAMES = json.load(f)

NUM_CLASSES = len(CLASS_NAMES)
assert NUM_CLASSES == NUM_CLASSES_CONFIG, (
    f"class_names.json has {NUM_CLASSES} classes but config.json says {NUM_CLASSES_CONFIG}"
)

# ── Recyclability & suggestion mapping (8 classes) ───────────────────────────
RECYCLABLE_MAP = {
    "battery": False,
    "biological": False,
    "cardboard": True,
    "glass": True,
    "metal": True,
    "paper": True,
    "plastic": True,
    "trash": False,
}

SUGGESTION_MAP = {
    "battery": "🔋 Piller tehlikeli atıktır! Asla çöpe atmayın. Belediye pil toplama kutularına veya elektronik atık noktalarına bırakın.",
    "biological": "🌱 Organik atık! Kompost yapılabilir. Organik atık kutusuna koyun veya bahçe kompostuna ekleyin.",
    "cardboard": "♻️ Kartonu düzleştirip geri dönüşüm kutusuna koyun. Islak/yağlı kartonları ayırın.",
    "glass": "♻️ Cam şişeyi durulayıp geri dönüşüme verin. Kapağı ayırın. Dikkatli olun!",
    "metal": "♻️ Metal kutuyu temizleyip geri dönüşüm kutusuna atın.",
    "paper": "♻️ Kağıdı kuru tutun ve kağıt geri dönüşüm kutusuna koyun.",
    "plastic": "♻️ Plastik numarasını kontrol edin — çoğu geri dönüştürülebilir. Durulayıp geri dönüşüme verin!",
    "trash": "🚮 Bu atık geri dönüştürülemez. Genel çöp kutusuna atın.",
}

# ── Build & load model ───────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if MODEL_ARCH == "efficientnet_b0":
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
elif MODEL_ARCH == "mobilenet_v2":
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, NUM_CLASSES)
else:
    raise ValueError(f"Unsupported model architecture: {MODEL_ARCH}")

model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.to(device)
model.eval()

print(f"✅ Model loaded: {MODEL_ARCH} | Classes: {NUM_CLASSES} | Device: {device}")
print(f"   Classes: {CLASS_NAMES}")

# ── Image preprocessing (ImageNet stats) ─────────────────────────────────────
preprocess = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ── FastAPI app ──────────────────────────────────────────────────────────────
app = FastAPI(title="RecycAI — Waste Classification API", version="2.0")

# Serve frontend static files (background image, etc.)
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the main UI page."""
    index_path = FRONTEND_DIR / "index.html"
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Accept an image upload and return the predicted waste class."""
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": "Invalid image file. Please upload a valid image."},
        )

    # Preprocess
    input_tensor = preprocess(image).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, dim=1)

    predicted_class = CLASS_NAMES[predicted_idx.item()]
    confidence_score = round(confidence.item() * 100, 2)

    # Top 3 predictions
    top3_probs, top3_indices = torch.topk(probabilities, k=min(3, NUM_CLASSES), dim=1)
    top_predictions = [
        {"class": CLASS_NAMES[idx.item()], "confidence": round(prob.item() * 100, 2)}
        for prob, idx in zip(top3_probs[0], top3_indices[0])
    ]

    # Low-confidence guard
    if confidence_score < 40:
        return JSONResponse(content={
            "predicted_class": predicted_class,
            "confidence": confidence_score,
            "recyclable": "Unknown",
            "suggestion": "🤔 Emin değilim — daha net bir görsel yüklemeyi deneyin.",
            "low_confidence": True,
            "top_predictions": top_predictions,
        })

    recyclable = RECYCLABLE_MAP.get(predicted_class, False)
    suggestion = SUGGESTION_MAP.get(predicted_class, "No suggestion available.")

    return JSONResponse(content={
        "predicted_class": predicted_class,
        "confidence": confidence_score,
        "recyclable": "YES" if recyclable else "NO",
        "suggestion": suggestion,
        "low_confidence": False,
        "top_predictions": top_predictions,
    })


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "ok",
        "model": MODEL_ARCH,
        "classes": NUM_CLASSES,
        "class_names": CLASS_NAMES,
        "device": str(device),
    }

from fastapi.responses import FileResponse
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@app.get("/favicon.ico")
async def favicon():
    return FileResponse(os.path.join(BASE_DIR, "frontend", "favicon.png"))