import librosa
import numpy as np

def extract_features(file_path):
  audio, sample_rate = librosa.load(file_path, sr=None)
  mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13)
  return np.mean(mfccs.T, axis=0)

import pickle
import numpy as np
import os # Added for os.path.basename

if 'model' not in locals():
    try:
        with open('deepfake_audio_model.pkl', 'rb') as f:
            model = pickle.load(f)
        print("✅ Model 'deepfake_audio_model.pkl' loaded successfully.")
    except FileNotFoundError:
        print("Error: 'deepfake_audio_model.pkl' not found. Please ensure the model is saved.")
        model = None # Set model to None if not found to prevent errors later

# 2. Define the prediction function
def classify_audio_files(audio_files):
    if model is None:
        return "Error: Model not loaded. Cannot perform classification."

    all_features = []
    file_names = []
    results = []

    # 3. and 4. Loop through each filepath and extract features
    for audio_input in audio_files:
        # Gradio's gr.File(file_count='multiple') provides File objects
        # which have a 'filepath' attribute. For direct path input, it's just the path.
        current_filepath = audio_input if isinstance(audio_input, str) else audio_input.filepath
        
        if not os.path.exists(current_filepath):
            results.append(f"File not found: {os.path.basename(current_filepath)}")
            continue

        try:
            features = extract_features(current_filepath)
            all_features.append(features)
            file_names.append(os.path.basename(current_filepath))
        except Exception as e:
            results.append(f"Error processing {os.path.basename(current_filepath)}: {e}")
            continue

    if not all_features:
        return "No valid audio files were processed."

    # 5. Convert the list of features into a numpy array
    X_predict = np.array(all_features)

    # 6. Use the loaded model's .predict() method
    predictions = model.predict(X_predict)

    # 7. Format the predictions into a human-readable string
    for i, pred in enumerate(predictions):
        label = "Real audio" if pred == 0 else "Fake audio"
        results.append(f"'{file_names[i]}' is predicted as: {label}")

    # 8. Return the formatted string
    return "\n".join(results)

print("The `classify_audio_files` function has been defined.")

results = classify_audio_files([r"C:\Users\Vij\Downloads\C_0002_15_D.wav", 
                      r"C:\Users\Vij\Downloads\C_0001_20_B.wav",
                      r"C:\Users\Vij\Downloads\C_0000_15_D.wav",
                      r"C:\Users\Vij\Downloads\C_06336_0_A.wav",
                      r"C:\Users\Vij\Downloads\C_06335_0_A.wav",
                      r"C:\Users\Vij\Downloads\C_06334_10_A.wav"])

print(results)
# Expected output format:
# 'C_0002_15_D.wav' is predicted as: Real audio)