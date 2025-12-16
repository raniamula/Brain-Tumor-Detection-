import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="Brain Tumor Detection", layout="centered")

st.title("🧠 Brain Tumor Detection")
st.write("Upload an MRI image to classify the brain tumor type.")

MODEL_PATH = "brain_tumor_model.h5"
CLASS_NAMES = ["glioma", "meningioma", "pituitary", "notumor"]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

uploaded_file = st.file_uploader(
    "Upload MRI Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded MRI", use_container_width=True)

    img = image.resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    preds = model.predict(img)
    class_idx = np.argmax(preds)
    confidence = preds[0][class_idx] * 100

    st.subheader(f"Prediction: {CLASS_NAMES[class_idx]}")
    st.subheader(f"Confidence: {confidence:.2f}%")

