import streamlit as st
from ultralytics import YOLO
from PIL import Image
import tempfile
import os

# =========================
# Page Config
# =========================

st.set_page_config(
    page_title="PCB Defect Detection",
    page_icon="🔍",
    layout="centered"
)

st.title("🔍 PCB Defect Detection using YOLOv8")
st.write("Upload a PCB defect image to detect defects.")

# =========================
# Load Model
# =========================

MODEL_PATH = "best.pt"

model = YOLO(MODEL_PATH)

# =========================
# Upload Image
# =========================

uploaded_file = st.file_uploader(
    "Upload PCB Image",
    type=["jpg", "jpeg", "png"]
)

# =========================
# Run Prediction
# =========================

if uploaded_file is not None:

    # Read image
    image = Image.open(uploaded_file)

    # Display uploaded image
    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:

        # IMPORTANT FIX
        temp_file.write(uploaded_file.getvalue())

        temp_path = temp_file.name

    st.write("Running Detection...")

    # YOLO Prediction
    results = model.predict(
        source=temp_path,
        conf=0.25,
        save=False
    )

    # Get plotted image
    result_image = results[0].plot()

    # Show result image
    st.image(
        result_image,
        caption="Detected Defects",
        use_container_width=True
    )

    # =========================
    # Detection Details
    # =========================

    boxes = results[0].boxes

    if len(boxes) > 0:

        st.subheader("Detected Defects")

        names = model.names

        for box in boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            defect_name = names[class_id]

            st.write(
                f"✅ {defect_name} | Confidence: {confidence:.2f}"
            )

    else:
        st.warning("No defects detected.")

    # Remove temporary file
    os.remove(temp_path)