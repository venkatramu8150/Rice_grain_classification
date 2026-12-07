# Rice Grain Classification & Quality Assessment

A full-stack machine learning web application that classifies rice grain varieties from uploaded images, estimates grain quality grades, and recommends dishes tailored to the predicted variety and grade.

Models are trained with TensorFlow/Keras and served locally through **ONNX Runtime** and **Flask** for fast, lightweight inference without requiring TensorFlow at runtime.

---

## Features

1. **Rice Variety Classification** — Classifies 5 rice varieties (**Arborio**, **Basmati**, **Ipsala**, **Jasmine**, **Karacadag**) using a trained CNN exported to ONNX (`rice_classifier.onnx`).
2. **Quality Grading** — Estimates grain quality (**Grade A**, **Grade B**, **Grade C**):
   - Uses a trained ONNX quality model (`rice_quality.onnx`) when present.
   - Falls back to a built-in image-analysis heuristic (whiteness, uniformity, color cleanliness, and sharpness) when `rice_quality.onnx` is not provided, clearly labeled as a provisional estimate.
3. **Dish Recommendations** — Suggests curated dishes for the detected variety along with cooking advice tailored to the predicted quality grade.

---

## Tech Stack

- **Backend:** Python, Flask, ONNX Runtime, NumPy, Pillow
- **Frontend:** HTML, CSS, JavaScript
- **Training (Optional / Colab):** TensorFlow / Keras, `tf2onnx`

---

## Project Structure

```text
Rice_grain_classification/
├── app.py                     # Flask server and ONNX inference API
├── rice_classifier.onnx       # Pre-trained ONNX model for variety classification
├── class_names.txt            # Comma-separated variety labels
├── quality_class_names.txt    # Comma-separated quality grade labels
├── train.py                   # CNN training script for rice varieties
├── train_quality.py           # CNN training script for quality grading
├── requirements.txt           # Runtime Python dependencies
├── templates/
│   └── index.html             # Web interface
└── static/
    ├── style.css              # UI styling
    └── script.js              # Frontend upload and prediction handling
```

---

## Getting Started

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd Rice_grain_classification
```

### 2. Create a Virtual Environment & Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Run the Application

```bash
python app.py
```

Open **http://localhost:5000** in your browser, upload a rice grain image, and click **Analyze**.

---

## Training Your Own Models (Optional)

The repository already includes `rice_classifier.onnx` so you can run the app immediately. If you want to retrain the variety model or train a custom quality grading model (for example, in Google Colab with a GPU):

### Variety Model (`train.py`)
1. Place your dataset in `Rice_Image_Dataset/` with one subfolder per class.
2. Run `train.py` to produce `rice_classifier.h5`.
3. Export to ONNX:
   ```python
   !pip install tf2onnx
   import tensorflow as tf
   model = tf.keras.models.load_model("rice_classifier.h5")
   model.export("rice_model_saved")
   !python -m tf2onnx.convert --saved-model rice_model_saved --output rice_classifier.onnx
   ```
4. Place `rice_classifier.onnx` and `class_names.txt` in the project root.

### Quality Model (`train_quality.py`)
1. Organize your labeled quality dataset into subfolders per grade:
   ```text
   Rice_Quality_Dataset/
       Grade_A/
       Grade_B/
       Grade_C/
   ```
2. Update `DATASET_DIR` in `train_quality.py` if needed and run it.
3. Convert `rice_quality.h5` to `rice_quality.onnx` using `tf2onnx`, then place `rice_quality.onnx` and `quality_class_names.txt` in the project root. `app.py` will automatically detect and use the trained model on startup.

---

## API Reference

### `POST /predict`

Accepts `multipart/form-data` with an image in the `file` field.

**Example Response (`200 OK`):**
```json
{
  "class": "Basmati",
  "confidence": 98.4,
  "quality": {
    "grade": "Grade A",
    "confidence": 91.2,
    "source": "model",
    "advice": "Premium quality — whole, uniform grains. Best for showcase dishes like biryani, pilaf, or risotto where grain integrity matters."
  },
  "dishes": [
    {
      "name": "Biryani",
      "note": "Long, separate, aromatic grains are ideal for layered biryani."
    }
  ]
}
```

- `quality.source` is `"model"` when `rice_quality.onnx` is loaded, or `"heuristic"` when using the built-in image-analysis fallback.

---

## Note on the Heuristic Fallback

When `rice_quality.onnx` is not present, quality grading uses classical image signals (foreground grain brightness, uniformity, color neutrality, and edge sharpness). This provides a provisional estimate for demonstration purposes and is not a substitute for a model trained on labeled quality data.
