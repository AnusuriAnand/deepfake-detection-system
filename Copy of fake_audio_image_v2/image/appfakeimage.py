import gradio as gr
import tensorflow as tf
from PIL import Image
import numpy as np

# Load the pre-trained model (assuming 'best_model_image_2.keras' is the correct path)
model = tf.keras.models.load_model('best_model_image_2.keras')

# Define the prediction function to accept multiple image paths
def predict_deepfake(image_paths):
    results = []
    for i, path in enumerate(image_paths):
        # Load and preprocess the image
        img = Image.open(path).resize((256, 256))
        img_array = np.array(img) / 255.0  # Normalize to [0, 1]
        img_array = np.expand_dims(img_array, axis=0) # Add batch dimension

        # Make prediction
        prediction = model.predict(img_array, verbose=0)[0][0]

        # Determine label and confidence
        if prediction >= 0.5:
            label = 'Real'
            confidence = prediction
        else:
            label = 'Fake'
            confidence = 1 - prediction

        results.append(f"Image {i+1}: {label} (Confidence: {confidence:.2f})")

    return "\n".join(results)

# Create Gradio interface
iface = gr.Interface(fn=predict_deepfake,
                     inputs=gr.File(file_count="multiple", type="filepath", label="Upload Images"),
                     outputs=gr.Textbox(label="Prediction Results"),
                     title="Multi Image Deepfake Detection",
                     description="Upload one or more images to detect if they are real or deepfakes.")

# Launch the interface
iface.launch(debug=True)