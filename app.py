import os
import io
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from datetime import datetime
from PIL import Image

# Import utility functions
from utils.detection_utils import load_model, run_detection, draw_detections, get_detection_summary

# PAGE CONFIG
st.set_page_config(
    page_title="Road Pothole Detection",
    page_icon="🕳️",
    layout="wide"
)

# COMPLETE CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
* { font-family: 'Inter', sans-serif !important; }
.stApp { background-color: #0F172A !important; color: #F1F5F9 !important; }
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stSidebar"] {
    background: #1E293B !important;
    border-right: 1px solid #334155 !important;
}
[data-testid="stMetric"] {
    background: #1E293B !important;
    border: 1px solid #334155 !important;
    border-radius: 12px !important;
    padding: 16px !important;
}
[data-testid="stMetricValue"] {
    color: #F1F5F9 !important;
    font-size: 2rem !important;
    font-weight: 800 !important;
}
[data-testid="stMetricLabel"] {
    color: #94A3B8 !important;
    font-size: 12px !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
}
.stButton > button {
    background: linear-gradient(135deg, #EF4444, #DC2626) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    padding: 10px 24px !important;
    width: 100% !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 4px 20px rgba(239,68,68,0.4) !important;
}
[data-testid="stFileUploader"] {
    background: #1E293B !important;
    border: 2px dashed #334155 !important;
    border-radius: 12px !important;
}
.stSlider > div > div > div > div { background: #EF4444 !important; }
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0F172A; }
::-webkit-scrollbar-thumb { background: #334155; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# HEADER SECTION
st.markdown("""
<div style="
    background: linear-gradient(135deg, #1E293B, #0F172A);
    border: 1px solid #334155;
    border-left: 5px solid #EF4444;
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 28px;
">
    <div style="display:flex; align-items:center; gap:16px; margin-bottom:8px;">
        <span style="font-size:36px;">🕳️</span>
        <h1 style="color:#F1F5F9; font-size:28px; font-weight:800; margin:0;">
            Road Pothole Detection System
        </h1>
    </div>
    <p style="color:#94A3B8; margin:0; font-size:14px; padding-left:52px;">
        AI-powered pothole detection using fine-tuned YOLOv8 model
    </p>
</div>
""", unsafe_allow_html=True)

# Define model path
MODEL_PATH = 'models/best.pt'
model_exists = os.path.exists(MODEL_PATH)

# SIDEBAR
with st.sidebar:
    st.markdown("""
    <div style="padding:20px 0; border-bottom:1px solid #334155; margin-bottom:20px;">
        <p style="color:#F1F5F9; font-weight:800; font-size:18px; margin:0;">🕳️ PotholeAI</p>
        <p style="color:#64748B; font-size:11px; margin:4px 0 0 0;">Smart Road Analysis System</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### ⚙️ Detection Settings")

    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.10, max_value=0.90,
        value=0.25, step=0.05,
        help="Minimum confidence for detection"
    )

    iou_threshold = st.slider(
        "IOU Threshold",
        min_value=0.10, max_value=0.90,
        value=0.45, step=0.05,
        help="IOU threshold for NMS"
    )

    # Model status
    if model_exists:
        st.markdown("""
        <div style="background:rgba(16,185,129,0.1); border:1px solid #10B981;
            border-radius:8px; padding:10px; margin-top:16px;">
            <p style="color:#10B981; margin:0; font-size:13px; font-weight:600;">
                ✅ Model Loaded
            </p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style="background:rgba(239,68,68,0.1); border:1px solid #EF4444;
            border-radius:8px; padding:10px; margin-top:16px;">
            <p style="color:#EF4444; margin:0; font-size:13px; font-weight:600;">
                ❌ Model Not Found
            </p>
            <p style="color:#94A3B8; margin:4px 0 0 0; font-size:11px;">
                Run: python train.py
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style="color:#64748B; font-size:12px;">
        <p><b style="color:#94A3B8;">How to use:</b></p>
        <p>1. Upload a road image</p>
        <p>2. Click Detect Potholes</p>
        <p>3. View results and analysis</p>
    </div>
    """, unsafe_allow_html=True)

# MODEL LOADING WITH CACHE
@st.cache_resource
def load_detection_model():
    return load_model(MODEL_PATH)

# MAIN CONTENT FLOW
# If model does not exist, stop app execution and display error instructions
if not model_exists:
    st.error("""
❌ Model not found at models/best.pt

Please follow these steps:
1. Download dataset from Kaggle
2. Run: python prepare_dataset.py
3. Run: python train.py
4. Then restart this app
""")
    st.stop()

# Upload section
uploaded_file = st.file_uploader(
    "📤 Upload Road Image",
    type=["jpg", "jpeg", "png"],
    help="Upload a road image to detect potholes"
)

if uploaded_file is not None:
    try:
        # Convert uploaded file to numpy array using PIL
        pil_image = Image.open(uploaded_file).convert("RGB")
        image_np_rgb = np.array(pil_image)
        # Convert to BGR format for OpenCV and YOLO detection processing
        image_np_bgr = cv2.cvtColor(image_np_rgb, cv2.COLOR_RGB2BGR)
        
        # Show uploaded image preview before running detection
        st.image(pil_image, caption="📷 Uploaded Image", use_column_width=True)
        
        # Detect Potholes Button
        detect_button = st.button("🔍 Detect Potholes")
        
        if detect_button:
            with st.spinner("🔍 Analyzing road image for potholes..."):
                # Load the model
                model = load_detection_model()
                
                # Run detection
                detections = run_detection(model, image_np_bgr, conf_threshold, iou_threshold)
                
                # Draw detections on BGR image
                annotated_image_bgr = draw_detections(image_np_bgr, detections)
                
                # Get summary dictionary
                summary = get_detection_summary(detections, image_np_bgr.shape)
                
            # Results layout — 2 columns
            col_img1, col_img2 = st.columns(2)
            
            with col_img1:
                st.subheader("Original Image")
                st.image(pil_image, caption="📷 Original Image", use_column_width=True)
                
            with col_img2:
                st.subheader("Detection Results")
                # Convert BGR annotated image to RGB for PIL & Streamlit display
                annotated_image_rgb = cv2.cvtColor(annotated_image_bgr, cv2.COLOR_BGR2RGB)
                annotated_pil = Image.fromarray(annotated_image_rgb)
                st.image(annotated_pil, caption="🎯 Detection Results", use_column_width=True)
                
            st.markdown("---")
            st.subheader("📊 Analysis Summary")
            
            # Summary cards — 4 columns using st.metric()
            card1, card2, card3, card4 = st.columns(4)
            with card1:
                st.metric(label="🕳️ Potholes Detected", value=summary['total_potholes'])
            with card2:
                st.metric(label="📊 Avg Confidence", value=f"{summary['avg_confidence']:.1f}%")
            with card3:
                st.metric(label="⚠️ Severity", value=summary['severity'])
            with card4:
                st.metric(label="🗺️ Area Coverage", value=f"{summary['coverage_percent']:.2f}%")
                
            # Severity Alert Banner
            if summary['severity'] == 'High':
                st.error("🚨 HIGH SEVERITY — Immediate road repair required!")
            elif summary['severity'] == 'Medium':
                st.warning("⚠️ MEDIUM SEVERITY — Road maintenance recommended")
            elif summary['severity'] == 'Low':
                st.info("ℹ️ LOW SEVERITY — Monitor road condition")
            else:
                st.success("✅ NO POTHOLES DETECTED — Road condition good")
                
            # Render detection details and action items if potholes exist
            if summary['total_potholes'] > 0:
                st.markdown("### 📋 Detection Details")
                
                details_data = []
                for idx, det in enumerate(detections, 1):
                    x1, y1, x2, y2 = det['bbox']
                    w_px = x2 - x1
                    h_px = y2 - y1
                    area_px = w_px * h_px
                    details_data.append({
                        "Pothole #": f"#{idx}",
                        "Confidence": f"{det['confidence'] * 100:.1f}%",
                        "Width (px)": int(round(w_px)),
                        "Height (px)": int(round(h_px)),
                        "Area (px²)": int(round(area_px))
                    })
                    
                df = pd.DataFrame(details_data)
                # Display DataFrame
                st.dataframe(df, use_container_width=True)
                
                # Download Button for the result image
                buf = io.BytesIO()
                annotated_pil.save(buf, format="JPEG", quality=95)
                
                st.download_button(
                    label="⬇️ Download Result Image",
                    data=buf.getvalue(),
                    file_name=f"pothole_detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg",
                    mime="image/jpeg"
                )
            else:
                st.success("✅ No potholes detected in this image!")
                st.info("Try lowering the confidence threshold if you think potholes exist.")
                
    except Exception as e:
        st.error(f"An error occurred while processing the image: {e}")
