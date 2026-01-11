import os
import io
import numpy as np
from PIL import Image

import streamlit as st

# Keras for CNN
from tensorflow.keras.models import load_model as load_keras_model

# joblib for SVM
import joblib

# ---------------- CONFIG ---------------- #

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATHS = {
    "cnn": os.path.join(BASE_DIR, "models", "first_model.h5"),
    "svm": os.path.join(BASE_DIR, "models", "svm_model.joblib"),
}

CLASS_LABELS = ["Benign", "Malignant"]  # assuming 2-class output


# ---------------- MODEL LOADING ---------------- #

@st.cache_resource
def load_models():
    """Load CNN and SVM models once and cache them."""
    models = {}
    for name, path in MODEL_PATHS.items():
        if os.path.exists(path):
            try:
                if name == "cnn":
                    # Load Keras CNN model
                    m = load_keras_model(path, compile=False)
                elif name == "svm":
                    # Load scikit-learn SVM model (or pipeline)
                    m = joblib.load(path)
                else:
                    st.warning(f"Unknown model type '{name}' – skipping.")
                    continue

                models[name] = m
            except Exception as e:
                st.error(f"Error loading model '{name}': {e}")
        else:
            st.warning(f"Model file for '{name}' not found at: {path}")
    return models


# ---------------- IMAGE PREPROCESSING ---------------- #

def preprocess_image(image_bytes):
    """Convert uploaded image bytes to model input (for CNN branch)."""
    img = Image.open(io.BytesIO(image_bytes))

    if img.mode != "RGB":
        img = img.convert("RGB")

    # Resize to CNN input size
    img = img.resize((224, 224))

    arr = np.array(img, dtype="float32") / 255.0
    # For CNN: (1, 224, 224, 3)
    arr = np.expand_dims(arr, axis=0)
    return img, arr


# ---------------- PREDICTION ---------------- #

def run_model(model, processed_image, algo: str):
    """
    Run prediction and return (label, confidence, probabilities dict).

    algo: "cnn" or "svm"
    """

    # ---------- CNN BRANCH (Keras) ----------
    if algo == "cnn":
        preds = model.predict(processed_image, verbose=0)[0]  # e.g. (1,) or (2,)

        # Case: model outputs a single probability (binary sigmoid)
        if len(preds) == 1:
            p_malignant = float(preds[0])
            p_benign = float(1.0 - p_malignant)

            probabilities = {
                "Benign": p_benign,
                "Malignant": p_malignant,
            }

            # Decide label based on 0.5 threshold
            if p_malignant >= 0.5:
                predicted_idx = 1  # Malignant
                confidence = p_malignant
            else:
                predicted_idx = 0  # Benign
                confidence = p_benign

        # Case: model outputs two logits/probabilities [Benign, Malignant]
        else:
            predicted_idx = int(np.argmax(preds))
            confidence = float(preds[predicted_idx])

            probabilities = {
                "Benign": float(preds[0]),
                "Malignant": float(preds[1]),
            }

        label = CLASS_LABELS[predicted_idx]
        return label, confidence, probabilities

    # ---------- SVM BRANCH (scikit-learn) ----------
    elif algo == "svm":
        """
        processed_image shape: (1, 224, 224, 3) normalized [0,1].

        But SVM was trained with a different feature size (e.g. 10,000).
        We adapt the image so that the flattened feature vector length
        matches model.n_features_in_.
        """

        # Default: flatten current tensor
        batch_size = processed_image.shape[0]
        flat = processed_image.reshape((batch_size, -1))  # (1, 150528) for 224x224x3

        # Check how many features the SVM expects
        n_features_expected = getattr(model, "n_features_in_", None)

        if n_features_expected is not None and flat.shape[1] != n_features_expected:
            # Try to adapt image to expected feature size
            # Common case: n_features_expected is a perfect square like 100x100 = 10000
            side = int(np.sqrt(n_features_expected))

            if side * side == n_features_expected:
                # Convert back to PIL, make grayscale, resize to (side, side)
                # processed_image is in [0,1]; convert to [0,255] uint8
                img_arr = (processed_image[0] * 255).astype(np.uint8)  # (224, 224, 3)
                pil_img = Image.fromarray(img_arr)
                pil_img = pil_img.convert("L")         # grayscale
                pil_img = pil_img.resize((side, side)) # side x side, e.g. 100x100

                arr = np.array(pil_img, dtype="float32") / 255.0  # (side, side)
                flat = arr.flatten().reshape(1, -1)               # (1, n_features_expected)
            else:
                # If shape still mismatched and not a square, raise a clear error
                raise ValueError(
                    f"SVM expects {n_features_expected} features, but image "
                    f"cannot be reshaped accordingly (current flattened size: {flat.shape[1]}). "
                    "Please ensure training and inference preprocessing match."
                )

        # At this point, flat.shape[1] should match n_features_expected (if available)
        # We assume SVM was trained with probability=True (if predict_proba exists)
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(flat)[0]  # e.g. [p_class0, p_class1]

            # We assume class 0 = Benign, class 1 = Malignant.
            p_benign = float(probs[0])
            p_malignant = float(probs[1])

            probabilities = {
                "Benign": p_benign,
                "Malignant": p_malignant,
            }

            if p_malignant >= 0.5:
                label = "Malignant"
                confidence = p_malignant
            else:
                label = "Benign"
                confidence = p_benign

        else:
            # Fallback: SVM without probability=True (only labels)
            pred = model.predict(flat)[0]

            # If labels are 0/1, map them:
            if pred == 0:
                label = "Benign"
                probabilities = {"Benign": 1.0, "Malignant": 0.0}
                confidence = 1.0
            else:
                label = "Malignant"
                probabilities = {"Benign": 0.0, "Malignant": 1.0}
                confidence = 1.0

        return label, confidence, probabilities

    else:
        raise ValueError(f"Unsupported algorithm: {algo}")


# ---------------- STREAMLIT UI ---------------- #

def main():
    st.set_page_config(
        page_title="Breast Cancer Detection",
        page_icon="🩺",
        layout="centered",
    )

    st.title("🩺 Breast Cancer Detection (CNN & SVM)")
    st.write(
        "Upload a histopathology image and evaluate it using **CNN**, **SVM**, "
        "or compare both models side-by-side."
    )

    # Load models
    with st.spinner("Loading models..."):
        models = load_models()

    if not models:
        st.error("No models loaded. Please check the models folder and file paths.")
        st.stop()

    # Sidebar controls
    st.sidebar.header("Settings")
    mode = st.sidebar.radio(
        "Mode",
        ["Single model", "Compare CNN vs SVM"],
    )

    if mode == "Single model":
        algorithm = st.sidebar.selectbox(
            "Select Algorithm",
            options=["cnn", "svm"],
            format_func=lambda x: "Convolutional Neural Network (CNN)" if x == "cnn" else "svm-50 (SVM)",
        )
    else:
        algorithm = None  # not needed in compare mode

    st.sidebar.markdown("---")
    st.sidebar.caption("Models loaded: " + ", ".join(models.keys()))

    # File uploader
    uploaded = st.file_uploader(
        "Upload histopathology image (PNG, JPG, JPEG)",
        type=["png", "jpg", "jpeg"],
    )

    if uploaded:
        img_bytes = uploaded.read()
        orig_img, processed = preprocess_image(img_bytes)

        # Show uploaded image
        st.image(orig_img, caption="Uploaded Image", use_container_width=True)

        if st.button("Run Prediction"):
            if mode == "Single model":
                # ---- Single model prediction ----
                if algorithm not in models:
                    st.error(f"Model for '{algorithm}' is not loaded.")
                    return

                with st.spinner(f"Running prediction using {algorithm.upper()}..."):
                    label, confidence, probs = run_model(models[algorithm], processed, algorithm)

                st.subheader("Prediction Result")

                if label == "Malignant":
                    st.error(
                        f"Prediction: **{label}**  \n"
                        f"Confidence: **{confidence * 100:.2f}%**"
                    )
                else:
                    st.success(
                        f"Prediction: **{label}**  \n"
                        f"Confidence: **{confidence * 100:.2f}%**"
                    )

                st.markdown("### Class Probabilities")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Benign", f"{probs['Benign'] * 100:.2f}%")
                with col2:
                    st.metric("Malignant", f"{probs['Malignant'] * 100:.2f}%")

                st.info(f"Algorithm used: **{algorithm.upper()}**")

            else:
                # ---- Compare both CNN & SVM ----
                cols = st.columns(2)
                for i, algo in enumerate(["cnn", "svm"]):
                    with cols[i]:
                        st.subheader(algo.upper())
                        if algo not in models:
                            st.error(f"Model '{algo}' not loaded.")
                            continue

                        with st.spinner(f"Predicting with {algo.upper()}..."):
                            label, confidence, probs = run_model(models[algo], processed, algo)

                        if label == "Malignant":
                            st.error(
                                f"Prediction: **{label}**  \n"
                                f"Confidence: **{confidence * 100:.2f}%**"
                            )
                        else:
                            st.success(
                                f"Prediction: **{label}**  \n"
                                f"Confidence: **{confidence * 100:.2f}%**"
                            )

                        st.metric("Benign", f"{probs['Benign'] * 100:.2f}%")
                        st.metric("Malignant", f"{probs['Malignant'] * 100:.2f}%")

                st.caption(
                    "You are seeing predictions from **both models** on the same image. "
                    "Use this to compare how CNN and SVM behave."
                )

        st.caption(
            "⚠️ This demo is for educational purposes only and must **not** be used "
            "for real medical diagnosis."
        )
    else:
        st.info("👆 Please upload an image file to start.")


if __name__ == "__main__":
    main()
