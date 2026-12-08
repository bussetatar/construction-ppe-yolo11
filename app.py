import io
import os
from PIL import Image
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="Construction PPE Detector", layout="wide")
st.title("Construction PPE Object Detection (YOLO11n)")
st.write("Upload an image to detect construction safety gear and workers.")

MODEL_PATH = "best.pt" if os.path.exists("best.pt") else "weights/best.pt"

@st.cache_resource
def load_model(path: str):
    return YOLO(path)

if not os.path.exists(MODEL_PATH):
    st.error("best.pt not found in the project folder.")
    st.stop()

model = load_model(MODEL_PATH)
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.05, 0.95, 0.25, 0.05)
uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    original_image = Image.open(uploaded_file).convert("RGB")
    results = model.predict(original_image, conf=conf_threshold, verbose=False)
    result = results[0]
    annotated_image = Image.fromarray(result.plot()[:, :, ::-1])

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(original_image, use_container_width=True)
    with col2:
        st.subheader("Detected Objects")
        st.image(annotated_image, use_container_width=True)

    boxes = result.boxes
    total_objects = len(boxes) if boxes is not None else 0
    st.metric("Total Detected Objects", total_objects)

    if total_objects > 0:
        detections = []
        names = result.names
        for box in boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            label = names.get(cls_id, str(cls_id))
            detections.append({"Label": label, "Confidence": f"{conf:.2%}"})
        st.table(detections)

    buf = io.BytesIO()
    annotated_image.save(buf, format="PNG")
    st.download_button(
        label="Download Detection Result",
        data=buf.getvalue(),
        file_name="ppe_detection_result.png",
        mime="image/png"
    )