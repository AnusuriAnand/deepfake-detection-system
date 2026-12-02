# Deepfake Detection System — AI Image Forensics

A Flask-based deep learning web application for detecting manipulated (**Deepfake / Fake**) versus authentic (**Real**) images using a trained Convolutional Neural Network (CNN), built as a Final Year Project. An **Audio Forensics** module (MFCC + Random Forest) is also structured in the codebase and reserved in the UI as a planned **Future Upgrade**.

---

## Key Features

- **CNN Image Deepfake Verification:** Classifies uploaded images (`JPG`, `JPEG`, `PNG`, `BMP`, `GIF`) as **Authentic (Real)** or **Deepfake (Fake)** with model confidence percentages.
- **Professional Forensic Dashboard UI:**
  - Drag-and-drop batch image upload with thumbnail queue previews
  - Live **Session KPI Strip** (Files Analyzed, Authentic, Manipulated, Average Confidence)
  - Live **Model Status Indicator** (`/api/status`)
  - Clickable **Fullscreen Lightbox Modal** for close image inspection
  - **Light / Dark Theme Toggle** (persisted in browser `localStorage`)
  - **Export Report** button to download session results as JSON
- **Future Upgradation Roadmap (Audio Forensics):** Dedicated UI tab and preserved backend hooks (`audio/`) for synthetic speech detection using 13 MFCC features and a Random Forest classifier.

---

## Project Structure

```text
FinalYear_Project/
├── .gitignore
├── README.md
├── Copy of cnn_advanced_meso_real_and_fake_images.ipynb   # CNN training notebook (Kaggle)
├── Copy of Copy of best_model_image_2.keras               # Backup copy of image CNN model
├── Copy of correctly_classified_images/                   # Sample test images (real/ & fake/)
└── Copy of fake_audio_image_v2/
    ├── app.py                                             # Flask backend & REST API
    ├── requirements.txt                                   # Python dependencies
    ├── templates/
    │   └── base.html                                      # Forensic dashboard frontend
    ├── image/
    │   ├── best_model_image_2.keras                       # Trained Keras CNN model (256x256 RGB)
    │   └── appfakeimage.py                                # Standalone Gradio image demo
    └── audio/                                             # Future upgrade module
        ├── deepfake_audio_model.pkl                       # Pre-trained RandomForest model
        ├── model_metadata.json                            # Feature & accuracy metadata (96.51%)
        └── appfakeaudio.py                                # Standalone audio test script
```

---

## Model & Inference Pipeline

### Image Classification (`best_model_image_2.keras`)
1. **Preprocessing:** Converts uploaded images to 3-channel `RGB` and resizes to `256 × 256` pixels.
2. **Normalization:** Scales pixel values to `[0.0, 1.0]`.
3. **Prediction:** Runs CNN inference and applies a `0.50` sigmoid threshold (`>= 0.50` → **Real**, `< 0.50` → **Fake**).

### Planned Audio Module (`Future Upgrade`)
- Architecture in `audio/`: `RandomForestClassifier` trained on `13` time-averaged MFCC features (`96.51%` test accuracy recorded in `model_metadata.json`).

---

## Getting Started (Windows)

> **Python Version Note:** Use **Python 3.10** or **3.11** for compatibility with the pinned scientific libraries (`numpy==1.26.4`, `scikit-learn==1.2.2`, `numba==0.58.1`) and TensorFlow.

### 1. Clone the Repository
```powershell
git clone https://github.com/AnusuriAnand/deepfake-detection-system.git
cd deepfake-detection-system
```

### 2. Create and Activate a Virtual Environment
```powershell
cd "Copy of fake_audio_image_v2"
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install tensorflow==2.16.2 pillow
```

### 4. Run the Application
```powershell
python app.py
```
Once the console displays:
- `✅ Audio model loaded successfully`
- `✅ Image model loaded successfully`

Open your browser at **`http://127.0.0.1:5000`**.

You can test the classifier immediately using the sample images in `Copy of correctly_classified_images/real` and `Copy of correctly_classified_images/fake`.

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Renders the forensic dashboard UI |
| `GET` | `/api/status` | Returns model readiness and audio metadata |
| `POST` | `/api/detect-image` | Accepts `files` (`multipart/form-data`) and returns predictions |
| `POST` | `/api/detect-audio` | Preserved audio detection endpoint for future upgrade |
| `GET` | `/uploads/<filename>` | Serves uploaded media previews |
