"""
OpenCV-based image preprocessing pipeline for OCR optimization.
Handles deskewing, denoising, thresholding, and resizing.
"""

from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from app.config import settings
from app.utils.logger import logger


class ImagePreprocessor:
    """
    Preprocessing pipeline that improves OCR accuracy on
    scanned invoices, photos, and low-quality images.
    """

    def __init__(
        self,
        deskew: bool = settings.DESKEW_ENABLED,
        denoise: bool = settings.DENOISE_ENABLED,
        threshold: bool = settings.THRESHOLD_ENABLED,
        resize: bool = settings.RESIZE_ENABLED,
        target_width: int = settings.TARGET_WIDTH,
    ):
        self.deskew = deskew
        self.denoise = denoise
        self.threshold = threshold
        self.resize = resize
        self.target_width = target_width

    def process(self, image: np.ndarray) -> np.ndarray:
        """Run the full preprocessing pipeline."""
        img = image.copy()
        logger.debug(f"Preprocessing input: {img.shape}")

        # Convert to grayscale if colour
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        if self.resize:
            gray = self._resize(gray)

        if self.deskew:
            gray = self._deskew(gray)

        if self.denoise:
            gray = self._denoise(gray)

        if self.threshold:
            gray = self._adaptive_threshold(gray)

        logger.debug(f"Preprocessing output: {gray.shape}")
        return gray

    # ── Individual stages ───────────────────────────────────────────────

    def _resize(self, img: np.ndarray) -> np.ndarray:
        """Scale image so width matches target (preserve aspect ratio)."""
        h, w = img.shape[:2]
        if w == 0:
            return img
        if abs(w - self.target_width) < 100:
            return img  # close enough
        scale = self.target_width / w
        new_w = self.target_width
        new_h = int(h * scale)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        logger.debug(f"Resized: {w}x{h} → {new_w}x{new_h}")
        return resized

    def _deskew(self, img: np.ndarray) -> np.ndarray:
        """
        Correct rotation/skew using the Hough line transform.
        Only applies correction for small angles (< 15°).
        """
        try:
            # Edge detection
            edges = cv2.Canny(img, 50, 150, apertureSize=3)
            lines = cv2.HoughLinesP(
                edges, 1, np.pi / 180,
                threshold=100, minLineLength=100, maxLineGap=10
            )

            if lines is None or len(lines) == 0:
                return img

            angles: list[float] = []
            for line in lines:
                x1, y1, x2, y2 = line[0]
                dx = x2 - x1
                dy = y2 - y1
                if abs(dx) > 0:
                    angle = math.degrees(math.atan2(dy, dx))
                    # Only consider near-horizontal lines
                    if abs(angle) < 15:
                        angles.append(angle)

            if not angles:
                return img

            median_angle = float(np.median(angles))
            if abs(median_angle) < 0.3:
                return img  # already straight

            h, w = img.shape[:2]
            center = (w // 2, h // 2)
            matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
            rotated = cv2.warpAffine(
                img, matrix, (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
            logger.debug(f"Deskewed by {median_angle:.2f}°")
            return rotated

        except Exception as e:
            logger.warning(f"Deskew failed: {e}")
            return img

    @staticmethod
    def _denoise(img: np.ndarray) -> np.ndarray:
        """Apply non-local means denoising."""
        try:
            denoised = cv2.fastNlMeansDenoising(img, h=10, templateWindowSize=7, searchWindowSize=21)
            return denoised
        except Exception as e:
            logger.warning(f"Denoise failed: {e}")
            return img

    @staticmethod
    def _adaptive_threshold(img: np.ndarray) -> np.ndarray:
        """
        Apply adaptive Gaussian thresholding for binarization.
        Falls back to Otsu if adaptive fails.
        """
        try:
            # Increase contrast first
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(img)

            binary = cv2.adaptiveThreshold(
                enhanced, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                blockSize=15,
                C=11,
            )
            return binary
        except Exception:
            # Fallback to Otsu
            try:
                _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                return binary
            except Exception as e:
                logger.warning(f"Threshold failed: {e}")
                return img

    # ── Utility methods ─────────────────────────────────────────────────

    @staticmethod
    def detect_orientation(img: np.ndarray) -> int:
        """
        Attempt to detect text orientation (0, 90, 180, 270).
        Uses Tesseract OSD if available, otherwise returns 0.
        """
        try:
            import pytesseract
            osd = pytesseract.image_to_osd(img, output_type=pytesseract.Output.DICT)
            return int(osd.get("rotate", 0))
        except Exception:
            return 0

    @staticmethod
    def correct_orientation(img: np.ndarray, angle: int) -> np.ndarray:
        """Rotate image by the given angle (must be multiple of 90)."""
        if angle == 0:
            return img
        rotations = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
        rot_code = rotations.get(angle % 360)
        if rot_code is not None:
            return cv2.rotate(img, rot_code)
        return img




