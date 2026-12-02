from flask import Flask, render_template, request, jsonify, send_from_directory
import os
import numpy as np
import pickle
import librosa
import tensorflow as tf
from PIL import Image
from werkzeug.utils import secure_filename
import json
import uuid
from datetime import datetime

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size

# Create uploads folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Allowed extensions
ALLOWED_AUDIO_EXTENSIONS = {'wav', 'mp3', 'm4a', 'flac', 'ogg'}
ALLOWED_IMAGE_EXTENSIONS = {'jpg', 'jpeg', 'png', 'bmp', 'gif'}

# Load models
audio_model = None
image_model = None

def load_audio_model():
    global audio_model
    try:
        model_path = os.path.join(os.path.dirname(__file__), 'audio', 'deepfake_audio_model.pkl')
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                audio_model = pickle.load(f)
            print("✅ Audio model loaded successfully")
        else:
            print("⚠️ Audio model not found at", model_path)
    except Exception as e:
        print(f"Error loading audio model: {e}")

def load_image_model():
    global image_model
    try:
        model_path = os.path.join(os.path.dirname(__file__), 'image', 'best_model_image_2.keras')
        if os.path.exists(model_path):
            image_model = tf.keras.models.load_model(model_path)
            print("✅ Image model loaded successfully")
        else:
            print("⚠️ Image model not found at", model_path)
    except Exception as e:
        print(f"Error loading image model: {e}")

# Load models on startup
load_audio_model()
load_image_model()

def extract_audio_features(file_path):
    """Extract MFCC features from audio file"""
    try:
        audio, sample_rate = librosa.load(file_path, sr=None)
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13)
        return np.mean(mfccs.T, axis=0)
    except Exception as e:
        raise Exception(f"Error extracting audio features: {str(e)}")

def classify_audio(file_path, stored_filename, original_filename=None):
    """Classify audio file as real or fake"""
    if audio_model is None:
        return {"error": "Audio model not loaded", "filename": original_filename or os.path.basename(file_path)}
    
    try:
        features = extract_audio_features(file_path)
        prediction = audio_model.predict([features])
        
        # Assuming binary classification (0=Real, 1=Fake)
        is_fake = bool(prediction[0] > 0.5)
        if hasattr(audio_model, 'predict_proba'):
            probs = audio_model.predict_proba([features])[0]
            confidence = float(probs[1] if is_fake and len(probs) > 1 else probs[0])
        else:
            confidence = float(np.max(prediction)) if hasattr(prediction, '__iter__') else float(prediction)
        
        return {
            "label": "Fake" if is_fake else "Real",
            "confidence": confidence,
            "filename": original_filename or os.path.basename(file_path),
            "file_url": f"/uploads/{stored_filename}"
        }
    except Exception as e:
        return {"error": str(e), "filename": original_filename or os.path.basename(file_path)}

def classify_image(file_path, stored_filename, original_filename=None):
    """Classify image as real or fake"""
    if image_model is None:
        return {"error": "Image model not loaded", "filename": original_filename or os.path.basename(file_path)}
    
    try:
        img = Image.open(file_path).convert('RGB')
        img = img.resize((256, 256))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        prediction = image_model.predict(img_array, verbose=0)[0][0]
        
        if prediction >= 0.5:
            label = 'Real'
            confidence = float(prediction)
        else:
            label = 'Fake'
            confidence = float(1 - prediction)
        
        return {
            "label": label,
            "confidence": confidence,
            "filename": original_filename or os.path.basename(file_path),
            "file_url": f"/uploads/{stored_filename}"
        }
    except Exception as e:
        return {"error": str(e), "filename": original_filename or os.path.basename(file_path)}

def allowed_file(filename, allowed_extensions):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions

@app.route('/')
def index():
    """Render the main page"""
    return render_template('base.html')

@app.route('/api/status', methods=['GET'])
def model_status():
    """Return readiness status of loaded detection models."""
    audio_meta = {}
    meta_path = os.path.join(os.path.dirname(__file__), 'audio', 'model_metadata.json')
    if os.path.exists(meta_path):
        try:
            with open(meta_path, 'r', encoding='utf-8') as f:
                audio_meta = json.load(f)
        except Exception:
            audio_meta = {}

    return jsonify({
        "image_model_loaded": image_model is not None,
        "audio_model_loaded": audio_model is not None,
        "audio_metadata": audio_meta
    })

@app.route('/uploads/<filename>')
def download_file(filename):
    """Serve uploaded files"""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/api/detect-audio', methods=['POST'])
def detect_audio():
    """Handle audio file upload and detection"""
    if 'files' not in request.files:
        return jsonify({"error": "No files provided"}), 400
    
    files = request.files.getlist('files')
    results = []
    
    for file in files:
        if file.filename == '':
            continue
        
        if not allowed_file(file.filename, ALLOWED_AUDIO_EXTENSIONS):
            results.append({
                "filename": file.filename,
                "error": "Invalid file format. Allowed: " + ", ".join(ALLOWED_AUDIO_EXTENSIONS)
            })
            continue
        
        try:
            # Create unique filename
            file_ext = file.filename.rsplit('.', 1)[1].lower()
            unique_filename = f"{uuid.uuid4()}_{int(datetime.now().timestamp() * 1000)}.{file_ext}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            file.save(filepath)
            
            result = classify_audio(filepath, unique_filename, original_filename=file.filename)
            results.append(result)
        except Exception as e:
            results.append({"filename": file.filename, "error": str(e)})
    
    return jsonify({"results": results})

@app.route('/api/detect-image', methods=['POST'])
def detect_image():
    """Handle image file upload and detection"""
    if 'files' not in request.files:
        return jsonify({"error": "No files provided"}), 400
    
    files = request.files.getlist('files')
    results = []
    
    for file in files:
        if file.filename == '':
            continue
        
        if not allowed_file(file.filename, ALLOWED_IMAGE_EXTENSIONS):
            results.append({
                "filename": file.filename,
                "error": "Invalid file format. Allowed: " + ", ".join(ALLOWED_IMAGE_EXTENSIONS)
            })
            continue
        
        try:
            # Create unique filename
            file_ext = file.filename.rsplit('.', 1)[1].lower()
            unique_filename = f"{uuid.uuid4()}_{int(datetime.now().timestamp() * 1000)}.{file_ext}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            file.save(filepath)
            
            result = classify_image(filepath, unique_filename, original_filename=file.filename)
            results.append(result)
        except Exception as e:
            results.append({"filename": file.filename, "error": str(e)})
    
    return jsonify({"results": results})

@app.errorhandler(413)
def too_large(e):
    """Handle file too large error"""
    return jsonify({"error": "File is too large. Maximum size is 100MB"}), 413

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
