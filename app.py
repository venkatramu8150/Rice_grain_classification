import os
import io
import numpy as np
from flask import Flask, request, jsonify, render_template
import onnxruntime as ort
from PIL import Image

app = Flask(__name__)

# ==========================================
# Configuration and ONNX Model Loading
# ==========================================
MODEL_PATH = 'rice_classifier.onnx'
CLASS_NAMES_PATH = 'class_names.txt'

# Quality model (optional). Train it with train_quality.py, export to ONNX,
# and drop rice_quality.onnx + quality_class_names.txt here.
# If the quality model is missing, the app falls back to an image-heuristic
# estimator so the feature still works end-to-end (clearly marked as provisional).
QUALITY_MODEL_PATH = 'rice_quality.onnx'
QUALITY_CLASS_NAMES_PATH = 'quality_class_names.txt'

IMG_HEIGHT = 150
IMG_WIDTH = 150

# Default classes as fallback based on dataset directory structure
class_names = ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]
quality_class_names = ["Grade A", "Grade B", "Grade C"]

# ------------------------------------------
# Load the rice VARIETY model
# ------------------------------------------
ort_session = None
if os.path.exists(MODEL_PATH):
    try:
        ort_session = ort.InferenceSession(MODEL_PATH)
        print(f"Successfully loaded ONNX variety model from {MODEL_PATH}")
    except Exception as e:
        print(f"Error loading ONNX variety model: {e}")

if os.path.exists(CLASS_NAMES_PATH):
    with open(CLASS_NAMES_PATH, 'r') as f:
        class_names = f.read().strip().split(',')
        print(f"Loaded variety class names: {class_names}")

# ------------------------------------------
# Load the rice QUALITY model (optional)
# ------------------------------------------
quality_session = None
if os.path.exists(QUALITY_MODEL_PATH):
    try:
        quality_session = ort.InferenceSession(QUALITY_MODEL_PATH)
        print(f"Successfully loaded ONNX quality model from {QUALITY_MODEL_PATH}")
    except Exception as e:
        print(f"Error loading ONNX quality model: {e}")

if os.path.exists(QUALITY_CLASS_NAMES_PATH):
    with open(QUALITY_CLASS_NAMES_PATH, 'r') as f:
        quality_class_names = f.read().strip().split(',')
        print(f"Loaded quality class names: {quality_class_names}")

# ==========================================
# Dish knowledge base
# ==========================================
# Suggested dishes per rice variety. Each dish has a name and a short note.
DISHES_BY_VARIETY = {
    "Arborio": [
        {"name": "Risotto", "note": "The classic use — its high starch gives a creamy texture."},
        {"name": "Arancini", "note": "Fried stuffed rice balls made from leftover risotto."},
        {"name": "Rice Pudding", "note": "Short, starchy grains thicken beautifully."},
        {"name": "Paella (soft style)", "note": "A workable substitute when Bomba rice is unavailable."},
    ],
    "Basmati": [
        {"name": "Biryani", "note": "Long, separate, aromatic grains are ideal for layered biryani."},
        {"name": "Pulao / Pilaf", "note": "Fluffy spiced rice that stays fluffy and non-sticky."},
        {"name": "Jeera (Cumin) Rice", "note": "Simple fragrant side dish."},
        {"name": "Fried Rice", "note": "Firm grains don't clump when stir-fried."},
    ],
    "Ipsala": [
        {"name": "Turkish Pilav", "note": "A staple long-grain pilaf, often cooked with butter and orzo."},
        {"name": "Stuffed Vegetables (Dolma)", "note": "Holds shape well as a filling."},
        {"name": "Rice Soup (Şehriyeli)", "note": "Common in Turkish and Mediterranean soups."},
        {"name": "Sütlaç (Rice Pudding)", "note": "Turkish baked rice pudding."},
    ],
    "Jasmine": [
        {"name": "Steamed Jasmine Rice", "note": "Fragrant, slightly sticky — the default Thai table rice."},
        {"name": "Thai Fried Rice (Khao Pad)", "note": "Soft aromatic grains soak up sauce well."},
        {"name": "Coconut Rice", "note": "Its floral aroma pairs with coconut milk."},
        {"name": "Mango Sticky-Style Desserts", "note": "Works for soft, sweet rice desserts."},
    ],
    "Karacadag": [
        {"name": "Anatolian Pilav", "note": "A prized heirloom rice for a nutty, firm pilaf."},
        {"name": "Stuffed Grape Leaves (Sarma)", "note": "Firm grains hold up in wraps."},
        {"name": "Rice & Lentil Dishes", "note": "Robust texture suits hearty grain dishes."},
        {"name": "Traditional Rice Soup", "note": "Adds body to regional soups."},
    ],
}

# A generic fallback if a variety isn't in the map
DEFAULT_DISHES = [
    {"name": "Steamed Rice", "note": "A safe, universal preparation."},
    {"name": "Fried Rice", "note": "Works with most varieties."},
    {"name": "Rice Pudding / Kheer", "note": "A simple dessert option."},
]

# How the quality grade should influence cooking advice.
QUALITY_ADVICE = {
    "Grade A": "Premium quality — whole, uniform grains. Best for showcase dishes like biryani, pilaf, or risotto where grain integrity matters.",
    "Grade B": "Good everyday quality — minor broken grains or slight discoloration. Great for fried rice, soups, and casseroles.",
    "Grade C": "Lower quality — many broken or discolored grains. Best used for porridge, congee, rice flour, or kheer where appearance matters less.",
}


def get_dishes(variety, grade):
    """Return dish suggestions for a variety plus quality-based advice."""
    dishes = DISHES_BY_VARIETY.get(variety, DEFAULT_DISHES)
    advice = QUALITY_ADVICE.get(grade, "")
    return dishes, advice


# ==========================================
# Image preprocessing
# ==========================================
def preprocess_image(pil_img):
    """
    Preprocesses a PIL image into a numpy array ready for the ONNX model.
    Shape: (1, 150, 150, 3), float32.
    """
    img = pil_img
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img = img.resize((IMG_WIDTH, IMG_HEIGHT))
    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)  # (1, 150, 150, 3)
    return img_array


# ==========================================
# Quality assessment
# ==========================================
def predict_quality_with_model(img_array):
    """Run the trained quality ONNX model. Returns (grade, confidence)."""
    input_name = quality_session.get_inputs()[0].name
    output_name = quality_session.get_outputs()[0].name
    preds = quality_session.run([output_name], {input_name: img_array})[0]
    idx = int(np.argmax(preds[0]))
    confidence = float(np.max(preds[0])) * 100.0
    grade = quality_class_names[idx] if idx < len(quality_class_names) else str(idx)
    return grade, round(confidence, 2)


def estimate_quality_heuristic(pil_img):
    """
    Provisional quality estimate using classical image analysis (no training).
    Used only when the trained quality model is unavailable.

    The estimate focuses on the GRAIN itself (foreground), not the background,
    so it works for both single-grain-on-dark-background lab images and
    bulk/scattered-grain photos.

    Signals (all 0-1, higher = better):
      - whiteness:   how well-milled / bright the grain body is
      - uniformity:  low brightness variation within the grain -> consistent, undamaged
      - clean color: grain color close to neutral white/cream (less yellowing/spotting)
      - sharpness:   in-focus image with crisp grain edges
    These are rough heuristics, NOT a substitute for a trained model.
    """
    img = pil_img.convert('RGB').resize((200, 200))
    arr = np.array(img, dtype=np.float32)
    gray = arr.mean(axis=2)

    # --- Segment the grain (foreground) from the background ---
    # Grain pixels are the brighter region relative to the frame.
    thr = max(0.35 * float(gray.max()), 40.0)
    mask = gray > thr
    coverage = float(mask.mean())

    # If almost nothing is bright (e.g. dark/uniform photo), use the whole frame.
    if coverage < 0.02:
        fg = arr.reshape(-1, 3)
        fg_gray = gray.reshape(-1)
    else:
        fg = arr[mask]           # (N, 3) grain pixels
        fg_gray = gray[mask]     # (N,)   grain brightness

    # 1) Whiteness / brightness of the grain body (0-1)
    whiteness = float(np.clip(fg_gray.mean() / 255.0, 0.0, 1.0))

    # 2) Uniformity: low within-grain brightness spread -> more consistent
    uniformity = float(np.clip(1.0 - (fg_gray.std() / 90.0), 0.0, 1.0))

    # 3) Clean color: how neutral (white/cream) the grain is. A yellow/spotty
    #    grain has a large gap between its color channels.
    ch_mean = fg.mean(axis=0)                      # mean R, G, B of the grain
    channel_spread = float(ch_mean.max() - ch_mean.min()) / 128.0
    clean_color = float(np.clip(1.0 - channel_spread, 0.0, 1.0))

    # 4) Sharpness via a simple gradient-based focus measure
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    focus = (gx.mean() + gy.mean()) / 2.0
    sharpness = float(np.clip(focus / 25.0, 0.0, 1.0))

    # Weighted score
    score = (0.40 * whiteness + 0.30 * uniformity +
             0.20 * clean_color + 0.10 * sharpness)
    score_pct = round(score * 100.0, 2)

    # Map score to the configured grade labels (assumes best -> worst order)
    n = len(quality_class_names)
    if n >= 3:
        if score >= 0.66:
            grade = quality_class_names[0]
        elif score >= 0.45:
            grade = quality_class_names[1]
        else:
            grade = quality_class_names[-1]
    elif n == 2:
        grade = quality_class_names[0] if score >= 0.5 else quality_class_names[1]
    else:
        grade = quality_class_names[0] if n else "Unknown"

    return grade, score_pct


# ==========================================
# Routes
# ==========================================
@app.route('/')
def home():
    """Renders the main frontend page."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Predict rice variety, quality, and suggest dishes from an uploaded image."""

    # 1. Variety model must be loaded
    if ort_session is None:
        return jsonify({
            'error': 'ONNX variety model not loaded. Train the model, convert to ONNX, '
                     'and place rice_classifier.onnx in the folder.'
        }), 500

    # 2. Validate upload
    if 'file' not in request.files:
        return jsonify({'error': 'No image file uploaded.'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file.'}), 400

    try:
        # 3. Load image once, reuse for both models
        image_bytes = file.read()
        pil_img = Image.open(io.BytesIO(image_bytes))
        img_array = preprocess_image(pil_img)

        # 4. Variety prediction
        input_name = ort_session.get_inputs()[0].name
        output_name = ort_session.get_outputs()[0].name
        predictions = ort_session.run([output_name], {input_name: img_array})[0]
        predicted_class_index = int(np.argmax(predictions[0]))
        confidence = round(float(np.max(predictions[0])) * 100.0, 2)
        predicted_class_name = class_names[predicted_class_index]

        # 5. Quality prediction (trained model if available, else heuristic)
        if quality_session is not None:
            grade, quality_confidence = predict_quality_with_model(img_array)
            quality_source = 'model'
        else:
            grade, quality_confidence = estimate_quality_heuristic(pil_img)
            quality_source = 'heuristic'

        # 6. Dish suggestions
        dishes, advice = get_dishes(predicted_class_name, grade)

        # 7. Response
        return jsonify({
            'class': predicted_class_name,
            'confidence': confidence,
            'quality': {
                'grade': grade,
                'confidence': quality_confidence,
                'source': quality_source,  # 'model' or 'heuristic'
                'advice': advice,
            },
            'dishes': dishes,
        })

    except Exception as e:
        print(f"Prediction error: {str(e)}")
        return jsonify({'error': f'Failed to process image: {str(e)}'}), 500


if __name__ == '__main__':
    os.makedirs('static', exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    app.run(debug=True, host='0.0.0.0', port=5000)
