from pathlib import Path

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse

from fitur import fitur_dari_array

BASE = Path(__file__).parent
app = FastAPI()

package = joblib.load(BASE / "model.joblib")
model = package["model"]
N_STAGES = package["n_tahap"]          # 4

LABEL = {1: "Not sweet", 2: "Slightly sweet", 3: "Sweet", 4: "Very sweet"}

ADVICE = {
    1: {
        "status": "Unripe / Not sweet",
        "eat_within": "4–6 days (room temperature)",
        "best_for": ["Fried banana", "Boiled banana", "Banana chips"],
        "tip": "Put it in a paper bag with an apple or ripe banana to speed up ripening.",
    },
    2: {
        "status": "Starting to ripen / Slightly sweet",
        "eat_within": "2–3 days",
        "best_for": ["Banana bread", "Pancakes", "Fried banana", "Smoothie"],
        "tip": "Good for cooking or baking because the texture is still firm.",
    },
    3: {
        "status": "Ripe / Sweet",
        "eat_within": "1–2 days",
        "best_for": ["Eat fresh", "Smoothie", "Cereal", "Milkshake"],
        "tip": "Store in the fridge to slow down ripening if you are not eating it today.",
    },
    4: {
        "status": "Very ripe / Very sweet",
        "eat_within": "Today or tomorrow",
        "best_for": ["Smoothie", "Banana bread", "Milkshake"],
        "tip": "Eat soon, or peel and freeze it for later smoothies.",
    },
}


def analyze_cv_image(img):
    """Analyze an OpenCV image and return prediction dict."""
    warnings = []
    if img.mean() < 60:
        warnings.append("The photo is too dark. Try a brighter spot.")
    if (img.min(axis=2) > 245).mean() > 0.05:
        warnings.append("There is glare on the banana peel. Try a different angle.")

    f = fitur_dari_array(img)
    if f[-1] < 0.08:
        warnings.append("Banana not clearly detected. Fill the frame with the banana on a plain background.")

    score = float(model.predict([f])[0])                 # 0 .. 3
    c = float(np.clip(score + 1, 1, N_STAGES))           # 1 .. 4
    level = int(round(c))

    alternative = None
    diff = c - level
    if abs(diff) >= 0.25:
        alt = int(np.clip(level + (1 if diff > 0 else -1), 1, N_STAGES))
        if alt != level:
            alternative = alt

    return {
        "level": level,
        "max": N_STAGES,
        "label": LABEL[level],
        "score": round(c, 2),
        "alternative": alternative,
        "alternative_label": LABEL[alternative] if alternative else None,
        "warnings": warnings,
        "advice": ADVICE[level],
    }


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > 10 * 1024 * 1024:
        return {"error": "Photo is too large (max 10 MB)."}

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return {"error": "The file is not a valid image."}

    return analyze_cv_image(img)