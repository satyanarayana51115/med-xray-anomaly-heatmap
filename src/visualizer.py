import cv2
import matplotlib.pyplot as plt
import numpy as np


class Visualizer:
    def __init__(self, colormap: int = cv2.COLORMAP_JET):
        self.colormap = colormap

    def create_heatmap_overlay(
        self, original_img: np.ndarray, anomaly_mask: np.ndarray, alpha: float = 0.55
    ) -> np.ndarray:
        """Blend a color heatmap over the original grayscale image."""
        heatmap_color = cv2.applyColorMap(anomaly_mask, self.colormap)

        if len(original_img.shape) == 2:
            base_bgr = cv2.cvtColor(original_img, cv2.COLOR_GRAY2BGR)
        else:
            base_bgr = original_img.copy()

        overlay = cv2.addWeighted(heatmap_color, alpha, base_bgr, 1 - alpha, 0)
        final_view = np.where(anomaly_mask[:, :, None] > 0, overlay, base_bgr)
        return final_view

    def generate_report_figure(
        self,
        original_img: np.ndarray,
        overlay_img: np.ndarray,
        metrics: dict,
        output_path: str,
    ) -> str:
        """Generate and save a 3-panel visual diagnostic summary with a balanced gauge layout."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Panel 1: Original X-Ray
        axes[0].imshow(original_img, cmap="gray")
        axes[0].set_title("Input Chest X-Ray", fontsize=12, fontweight="bold")
        axes[0].axis("off")

        # Panel 2: Anomaly Heatmap Overlay
        overlay_rgb = cv2.cvtColor(overlay_img, cv2.COLOR_BGR2RGB)
        axes[1].imshow(overlay_rgb)
        axes[1].set_title("Anomaly Density Heatmap", fontsize=12, fontweight="bold")
        axes[1].axis("off")

        # Panel 3: Severity Metric Chart
        score = metrics.get("severity_score", 0.0)
        label = metrics.get("severity_label", "N/A")
        ratio = metrics.get("anomaly_ratio_pct", 0.0)

        bar_color = "#2ecc71" if score < 15 else ("#f39c12" if score < 45 else "#e74c3c")

        # Clean horizontal progress gauge
        axes[2].barh([0], [100], color="#ecf0f1", height=0.2, label="Scale Limit")
        axes[2].barh([0], [score], color=bar_color, height=0.2, label="Score")

        axes[2].set_xlim(0, 100)
        axes[2].set_ylim(-1, 1)
        axes[2].set_yticks([])
        axes[2].set_xlabel("Severity Scale (0 - 100)", fontsize=10, fontweight="bold")
        axes[2].set_title("Quantitative Severity Index", fontsize=12, fontweight="bold")
        axes[2].grid(axis="x", linestyle="--", alpha=0.5)

        # Quantitative summary card
        summary_text = (
            f"• Severity Index: {score:.1f} / 100\n"
            f"• Classification: {label}\n"
            f"• Opacity Area Ratio: {ratio:.1f}%\n"
            f"• Mean Density: {metrics.get('mean_density', 0.0):.1f}"
        )
        axes[2].text(
            50,
            -0.6,
            summary_text,
            ha="center",
            fontsize=11,
            bbox=dict(
                boxstyle="round,pad=0.6",
                facecolor="#ffffff",
                edgecolor="#bdc3c7",
                linewidth=1.5,
            ),
        )

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()
        return output_path