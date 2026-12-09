# 🫁 Medical Chest X-Ray Anomaly & Heatmap Analyzer

A deterministic, **Zero-LLM Computer Vision diagnostic pipeline** built with Python, OpenCV, and Streamlit to detect high-density thoracic opacity anomalies and generate visual heatmaps with automated severity metrics.

---

## 🚀 Key Features

- **Automated Preprocessing (`src/preprocessor.py`):** Normalizes chest radiographs, enhances contrast (CLAHE), and isolates lung fields.

- **Zero-LLM Anomaly Detection (`src/analyzer.py`):** Uses deterministic pixel-intensity thresholding and morphological analysis—zero external LLM API costs or hallucinations.

- **Visual Heatmap Overlay (`src/visualizer.py`):** Generates high-contrast diagnostic heatmaps highlighting affected opacity zones.

- **Interactive 3-Panel Dashboard (`app.py`):** Displays Input Chest X-Ray, Anomaly Density Heatmap, and Quantitative Severity Index side-by-side.

- **Automated Test Suite (`tests/test_pipeline.py`):** End-to-end Pytest verification ensuring pipeline accuracy and schema integrity.

---

## 📁 Project Structure
```text
med-xray-anomaly-heatmap/
├── assets/
│   ├── home_dashboard.png          # Streamlit interactive welcome UI
│   ├── analysis_heatmap.png        # 3-Panel diagnostic heatmap dashboard
│   └── cli_proof.png               # CLI batch diagnostic execution proof
├── data/
│   ├── outputs/
│   │   └── report_Pneumonia_x-ray.png  # Generated 3-panel diagnostic report
│   └── sample_images/
│       └── Pneumonia_x-ray.jpg     # Sample chest X-ray scan
├── src/
│   ├── __init__.py
│   ├── analyzer.py                 # Opacity detection & severity scoring
│   ├── preprocessor.py             # Image normalization & contrast enhancement
│   └── visualizer.py               # Heatmap overlay generation
├── tests/
│   └── test_pipeline.py            # Automated unit test suite
├── .gitignore
├── app.py                          # Streamlit interactive 3-panel UI
├── README.md
├── requirements.txt                # Python dependencies
└── run_agent.py                    # CLI diagnostic execution agent
```
---

## 📸 Visual Execution & Diagnostic Proof

### 1. Streamlit Interactive Control Panel & Heatmap Analysis
![Home Dashboard](assets/home_dashboard.png)
![3-Panel Heatmap Analysis](assets/analysis_heatmap.png)

### 2. CLI Batch Diagnostic Execution & Generated Report
![CLI Execution Proof](assets/cli_proof.png)
![Generated Diagnostic Report](data/outputs/report_Pneumonia_x-ray.png)

---

## 🛠️ How to Run

### 1. Activate virtual environment & install dependencies:
```
python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```
### 2. Launch the Streamlit Dashboard:
```
streamlit run app.py
```
### 3. Run CLI Agent or Automated Tests:
```
python run_agent.py
pytest -v
```
