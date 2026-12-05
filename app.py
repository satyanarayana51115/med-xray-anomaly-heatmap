import streamlit as st
import os
import cv2
import matplotlib.pyplot as plt
from src.preprocessor import XRayPreprocessor
from src.analyzer import DensityAnalyzer
from src.visualizer import Visualizer

# Page configuration
st.set_page_config(
    page_title="Medical X-Ray Anomaly Analyzer",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Bold Large Title, Balanced Top Space & Proportionate Columns
st.markdown("""
    <style>
        /* Header transparent with proper visibility for the arrow toggle */
        header[data-testid="stHeader"] {
            background-color: transparent !important;
            z-index: 100 !important;
        }
        
        /* Balanced top padding: Pushes title down without excessive gaps */
        .block-container {
            padding-top: 3.2rem !important;
            padding-bottom: 0.5rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
        }
        
        /* Prominent, Bold Main Title */
        .main-title {
            font-size: 2.35rem !important;
            font-weight: 800 !important;
            color: #ffffff !important;
            letter-spacing: -0.5px !important;
            margin-bottom: 0.2rem !important;
            line-height: 1.25 !important;
        }
        
        /* Clear Subtitle */
        .sub-title {
            font-size: 1.1rem !important;
            color: #94a3b8 !important;
            font-weight: 500 !important;
            margin-bottom: 0.7rem !important;
        }
        
        hr {
            margin-top: 0.2rem !important;
            margin-bottom: 1.2rem !important;
            border-color: #334155 !important;
        }
        
        /* Proportionate Image Boxes - tightens gaps */
        [data-testid="stImage"] img {
            width: 100% !important;
            max-height: 420px !important;
            object-fit: contain !important;
            border-radius: 8px;
        }
        
        /* Metric values */
        [data-testid="stMetricValue"] {
            font-size: 1.85rem !important;
            font-weight: 800 !important;
            color: #ffffff !important;
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.95rem !important;
            font-weight: 600 !important;
            color: #94a3b8 !important;
        }
        
        .stAlert {
            padding: 0.6rem !important;
            font-size: 1rem !important;
            margin-bottom: 0.8rem !important;
            border-radius: 8px !important;
        }
        
        h4 {
            font-size: 1.25rem !important;
            font-weight: 700 !important;
            margin-bottom: 0.4rem !important;
        }
    </style>
""", unsafe_allow_html=True)

# Main Title & Subtitle
st.markdown('<div class="main-title">🫁 Medical Chest X-Ray Anomaly & Heatmap Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Automated Computer Vision Pipeline for Radiographic Density & Opacity Analysis</div>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar Controls
st.sidebar.header("Control Panel")
sample_dir = "sample_images"
available_images = [f for f in os.listdir(sample_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))] if os.path.exists(sample_dir) else []

selected_image = st.sidebar.selectbox("Select a Chest X-Ray Scan:", available_images)
sensitivity = st.sidebar.slider("Density Sensitivity Threshold (Std Dev):", min_value=0.8, max_value=2.5, value=1.5, step=0.1)
run_btn = st.sidebar.button("Run Diagnostic Analysis", type="primary")

# Columns adjusted: [1.2, 1.2, 1.0] with small gap
col1, col2, col3 = st.columns([1.2, 1.2, 1.0], gap="small")

# Only runs processing when button is clicked
if selected_image and run_btn:
    image_path = os.path.join(sample_dir, selected_image)
    
    # Process pipeline
    preprocessor = XRayPreprocessor(target_size=(512, 512))
    analyzer = DensityAnalyzer(threshold_std_factor=sensitivity)
    visualizer = Visualizer()
    
    original, enhanced = preprocessor.process(image_path)
    lung_mask = analyzer.segment_lung_region(enhanced)
    anomaly_mask, metrics = analyzer.detect_high_density_anomalies(enhanced, lung_mask)
    overlay = visualizer.create_heatmap_overlay(original, anomaly_mask)
    
    # 1. Input Image
    with col1:
        st.markdown("#### 1. Input X-Ray")
        st.image(original, use_container_width=True, channels="GRAY")
        st.markdown("<p style='color:#ffffff; font-weight:700; font-size:0.95rem; text-align:left; margin-top:4px;'>Preprocessed Radiograph</p>", unsafe_allow_html=True)
        
    # 2. Heatmap Image
    with col2:
        st.markdown("#### 2. Anomaly Heatmap")
        st.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), use_container_width=True)
        st.markdown("<p style='color:#ffffff; font-weight:700; font-size:0.95rem; text-align:left; margin-top:4px;'>High-Density Opacity Overlay</p>", unsafe_allow_html=True)
        
    # 3. Severity Metrics & Gauge
    with col3:
        st.markdown("#### 3. Severity Metrics")
        
        score = metrics.get("severity_score", 0.0)
        label = metrics.get("severity_label", "N/A")
        ratio = metrics.get("anomaly_ratio_pct", 0.0)
        
        # Two metrics side-by-side
        m1, m2 = st.columns(2)
        m1.metric("Severity Index", f"{score:.1f} / 100")
        m2.metric("Affected Lung", f"{ratio:.1f} %")
        
        # Classification alert box
        st.info(f"**Classification:** {label}")
        
        # Proportional Gauge Chart
        fig, ax = plt.subplots(figsize=(4, 1.4))
        bar_color = "#2ecc71" if score < 15 else ("#f39c12" if score < 45 else "#e74c3c")
        
        ax.barh([0], [100], color="#1e293b", height=0.45)
        ax.barh([0], [score], color=bar_color, height=0.45)
        
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.55, 0.55)
        ax.set_yticks([])
        ax.set_xlabel("Severity Scale (0 - 100)", fontsize=8.5, color="#e2e8f0", fontweight="bold")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        ax.grid(axis="x", linestyle="--", alpha=0.35, color="#64748b")
        fig.patch.set_facecolor('#0e1117')
        ax.set_facecolor('#0e1117')
        
        st.pyplot(fig, use_container_width=True)

# Clean Welcome Banner before clicking the button (100% English)
else:
    st.markdown("""
        <div style="
            background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 2.5rem;
            text-align: center;
            margin-top: 1.5rem;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
        ">
            <h2 style="color: #38bdf8; font-weight: 800; font-size: 2rem; margin-bottom: 0.8rem;">
                👋 Welcome to LinkedIn Family!
            </h2>
            <p style="color: #e2e8f0; font-size: 1.15rem; font-weight: 500; margin-bottom: 1.2rem;">
                Automated Clinical Chest X-Ray AI & Computer Vision Diagnostic System
            </p>
            <div style="
                display: inline-block;
                background-color: #1e3a8a;
                color: #93c5fd;
                padding: 0.6rem 1.4rem;
                border-radius: 30px;
                font-size: 0.95rem;
                font-weight: 600;
                border: 1px solid #2563eb;
            ">
                👈 Select a patient scan from sidebar and click <b>'Run Diagnostic Analysis'</b> to begin!
            </div>
        </div>
    """, unsafe_allow_html=True)