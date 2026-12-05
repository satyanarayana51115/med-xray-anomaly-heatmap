import os
import glob
from src.preprocessor import XRayPreprocessor
from src.analyzer import DensityAnalyzer
from src.visualizer import Visualizer


def process_single_image(
    image_path: str,
    output_dir: str,
    preprocessor: XRayPreprocessor,
    analyzer: DensityAnalyzer,
    visualizer: Visualizer,
) -> None:
    """Process a single radiograph and save its comprehensive diagnostic report."""
    filename = os.path.basename(image_path)
    base_name, _ = os.path.splitext(filename)
    report_output_path = os.path.join(output_dir, f"report_{base_name}.png")

    print(f"\n--> Processing: {filename}")

    # Step 1: Preprocessing & Contrast Enhancement
    original, enhanced = preprocessor.process(image_path)

    # Step 2: Lung Field Segmentation & Anomaly Density Analysis
    lung_mask = analyzer.segment_lung_region(enhanced)
    anomaly_mask, metrics = analyzer.detect_high_density_anomalies(enhanced, lung_mask)

    print(f"    Severity Score : {metrics['severity_score']} / 100")
    print(f"    Classification : {metrics['severity_label']}")
    print(f"    Anomaly Ratio  : {metrics['anomaly_ratio_pct']}%")

    # Step 3: Heatmap Overlay & Visual Diagnostic Report Generation
    overlay = visualizer.create_heatmap_overlay(original, anomaly_mask)
    visualizer.generate_report_figure(original, overlay, metrics, report_output_path)
    print(f"    [✓] Saved report: {report_output_path}")


def main() -> None:
    print("=" * 60)
    print("Medical Visual Heatmap Agent - Batch Processing Pipeline")
    print("=" * 60)

    input_dir = "sample_images"
    output_dir = os.path.join("data", "outputs")
    os.makedirs(output_dir, exist_ok=True)

    # Search for all supported radiograph image formats
    extensions = ("*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG")
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(input_dir, ext)))

    if not image_paths:
        print(f"[!] No input images found in directory: '{input_dir}'")
        return

    print(f"[*] Total images identified for analysis: {len(image_paths)}")

    # Initialize analysis modules
    preprocessor = XRayPreprocessor(target_size=(512, 512))
    analyzer = DensityAnalyzer(threshold_std_factor=1.2)
    visualizer = Visualizer()

    # Sequential batch processing loop
    for idx, img_path in enumerate(image_paths, 1):
        print(f"\n[{idx}/{len(image_paths)}]", end=" ")
        process_single_image(img_path, output_dir, preprocessor, analyzer, visualizer)

    print("\n" + "=" * 60)
    print(f"[SUCCESS] Completed processing for {len(image_paths)} image(s).")
    print(f"All diagnostic reports saved to: '{output_dir}'")
    print("=" * 60)


if __name__ == "__main__":
    main()