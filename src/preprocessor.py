import os
import cv2
import numpy as np


class XRayPreprocessor:
    def __init__(self, target_size=(512, 512)):
        self.target_size = target_size

    def load_image(self, image_path: str) -> np.ndarray:
        """Load and validate the input X-ray image in grayscale mode."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found at: {image_path}")

        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Failed to read image from path: {image_path}")
        return image

    def resize_image(self, image: np.ndarray) -> np.ndarray:
        """Resize image to standard dimensions for uniform processing."""
        return cv2.resize(image, self.target_size, interpolation=cv2.INTER_AREA)

    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """Apply CLAHE to enhance soft tissue and opacity visibility."""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image)

    def denoise(self, image: np.ndarray) -> np.ndarray:
        """Apply Gaussian blur to remove high-frequency noise."""
        return cv2.GaussianBlur(image, (3, 3), 0)

    def process(self, image_path: str) -> tuple[np.ndarray, np.ndarray]:
        """
        Execute full preprocessing pipeline.
        Returns:
            tuple: (resized_original, enhanced_image)
        """
        raw = self.load_image(image_path)
        resized = self.resize_image(raw)
        denoised = self.denoise(resized)
        enhanced = self.enhance_contrast(denoised)
        return resized, enhanced