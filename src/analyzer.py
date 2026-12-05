import cv2
import numpy as np


class DensityAnalyzer:
    def __init__(self, threshold_std_factor: float = 1.2):
        self.threshold_std_factor = threshold_std_factor

    def segment_lung_region(self, enhanced_img: np.ndarray) -> np.ndarray:
        """
        Segment the lung field using Otsu thresholding and morphological cleanup.
        Inverts mask to focus on internal lung regions rather than bones/background.
        """
        # Invert so darker lung fields become foreground
        inverted = cv2.bitwise_not(enhanced_img)
        _, thresh = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Morphological opening to remove small artifacts
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
        return mask

    def detect_high_density_anomalies(
        self, enhanced_img: np.ndarray, lung_mask: np.ndarray
    ) -> tuple[np.ndarray, dict]:
        """
        Detect abnormally dense regions (consolidation/opacity patches) within the lungs.
        """
        lung_pixels = enhanced_img[lung_mask > 0]

        if len(lung_pixels) == 0:
            return np.zeros_like(enhanced_img), {
                "mean_density": 0.0,
                "anomaly_ratio_pct": 0.0,
                "severity_score": 0.0,
                "severity_label": "Inconclusive (No lung field detected)",
            }

        mean_val = float(np.mean(lung_pixels))
        std_val = float(np.std(lung_pixels))

        # Dynamic threshold for high-density anomalies
        density_thresh = mean_val + (self.threshold_std_factor * std_val)

        # Generate binary anomaly mask restricted to the lung field
        anomaly_mask = np.zeros_like(enhanced_img, dtype=np.uint8)
        anomaly_mask[(enhanced_img > density_thresh) & (lung_mask > 0)] = 255

        # Calculate metrics
        anomaly_pixel_count = np.count_nonzero(anomaly_mask)
        total_lung_pixels = np.count_nonzero(lung_mask)

        anomaly_ratio = (
            (anomaly_pixel_count / total_lung_pixels) * 100
            if total_lung_pixels > 0
            else 0.0
        )
        severity_score = min(round(anomaly_ratio * 3.5, 2), 100.0)

        if severity_score < 15.0:
            severity_label = "Low (Normal/Mild)"
        elif severity_score < 45.0:
            severity_label = "Moderate (Observation Required)"
        else:
            severity_label = "High (Significant Opacity Detected)"

        metrics = {
            "mean_density": round(mean_val, 2),
            "density_threshold": round(density_thresh, 2),
            "anomaly_pixels": int(anomaly_pixel_count),
            "anomaly_ratio_pct": round(anomaly_ratio, 2),
            "severity_score": severity_score,
            "severity_label": severity_label,
        }

        return anomaly_mask, metrics