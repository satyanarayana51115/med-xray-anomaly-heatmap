import os
import numpy as np
from src.preprocessor import XRayPreprocessor
from src.analyzer import DensityAnalyzer
from src.visualizer import Visualizer


def test_end_to_end_pipeline():
    sample_path = os.path.join("sample_images", "normal_or_anomaly.png")
    assert os.path.exists(sample_path), "Sample image must exist for testing"

    # Preprocessing test
    preprocessor = XRayPreprocessor(target_size=(256, 256))
    resized, enhanced = preprocessor.process(sample_path)
    assert resized.shape == (256, 256)
    assert enhanced.shape == (256, 256)

    # Analyzer test
    analyzer = DensityAnalyzer()
    lung_mask = analyzer.segment_lung_region(enhanced)
    anomaly_mask, metrics = analyzer.detect_high_density_anomalies(enhanced, lung_mask)

    assert "severity_score" in metrics
    assert 0.0 <= metrics["severity_score"] <= 100.0

    # Visualizer test
    visualizer = Visualizer()
    overlay = visualizer.create_heatmap_overlay(resized, anomaly_mask)
    assert overlay.shape == (256, 256, 3)