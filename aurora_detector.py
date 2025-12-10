import re
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Tuple, Dict

import cv2
import numpy as np
import pytesseract

logger = logging.getLogger(__name__)


@dataclass
class AuroraDetectorConfig:
    """Configuration for aurora detection."""
    max_size: int = 720
    
    green_h_min: int = 40
    green_h_max: int = 95
    green_s_min: int = 60
    green_v_min: int = 40
    
    morph_kernel_size: int = 5
    morph_open_iter: int = 1
    morph_close_iter: int = 1
    
    min_total_green_ratio: float = 0.005
    min_component_ratio: float = 0.001
    min_aspect_ratio: float = 2.0
    
    ignore_bottom_fraction: float = 0.15


class AuroraDetector:
    """Detector for aurora borealis in images."""
    
    def __init__(self, config: Optional[AuroraDetectorConfig] = None):
        self.cfg = config or AuroraDetectorConfig()
    
    def _resize_keep_aspect(self, img: np.ndarray) -> np.ndarray:
        """Resize image keeping aspect ratio."""
        h, w = img.shape[:2]
        max_dim = max(h, w)
        if max_dim <= self.cfg.max_size:
            return img
        scale = self.cfg.max_size / max_dim
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    def _preprocess(self, img_bgr: np.ndarray) -> np.ndarray:
        """Preprocess image for detection."""
        img = self._resize_keep_aspect(img_bgr)
        return cv2.GaussianBlur(img, (3, 3), 0)
    
    def _mask_green_aurora(self, img_bgr: np.ndarray) -> np.ndarray:
        """Create mask for green aurora colors."""
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        
        lower = np.array([self.cfg.green_h_min, self.cfg.green_s_min, self.cfg.green_v_min], dtype=np.uint8)
        upper = np.array([self.cfg.green_h_max, 255, 255], dtype=np.uint8)
        
        mask = cv2.inRange(hsv, lower, upper)
        
        kernel = np.ones((self.cfg.morph_kernel_size, self.cfg.morph_kernel_size), np.uint8)
        if self.cfg.morph_open_iter > 0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=self.cfg.morph_open_iter)
        if self.cfg.morph_close_iter > 0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=self.cfg.morph_close_iter)
        
        return mask
    
    def _analyze_mask(self, mask: np.ndarray) -> Tuple[bool, Dict]:
        """Analyze mask to detect aurora."""
        h, w = mask.shape
        total_pixels = h * w
        
        green_pixels = cv2.countNonZero(mask)
        total_green_ratio = green_pixels / total_pixels
        
        stats_dict = {
            "total_green_pixels": int(green_pixels),
            "total_pixels": int(total_pixels),
            "total_green_ratio": float(total_green_ratio),
            "max_component_area": 0,
            "max_component_ratio": 0.0,
            "max_component_aspect_ratio": 0.0,
            "aurora_detected": False,
        }
        
        if total_green_ratio < self.cfg.min_total_green_ratio:
            return False, stats_dict
        
        # Ignore bottom fraction
        ignore_h = int(h * self.cfg.ignore_bottom_fraction)
        work_mask = mask.copy()
        if ignore_h > 0:
            work_mask[h - ignore_h : h, :] = 0
        
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(work_mask, connectivity=8)
        
        if num_labels <= 1:
            return False, stats_dict
        
        max_area = 0
        max_ratio = 0.0
        max_aspect = 0.0
        
        for label in range(1, num_labels):
            x, y, w_comp, h_comp, area = stats[label]
            if area <= 0:
                continue
            
            area_ratio = area / total_pixels
            aspect_ratio = max(w_comp, h_comp) / (min(w_comp, h_comp) + 1e-6)
            
            if area > max_area:
                max_area = area
                max_ratio = area_ratio
                max_aspect = aspect_ratio
        
        stats_dict["max_component_area"] = int(max_area)
        stats_dict["max_component_ratio"] = float(max_ratio)
        stats_dict["max_component_aspect_ratio"] = float(max_aspect)
        
        if max_ratio >= self.cfg.min_component_ratio and max_aspect >= self.cfg.min_aspect_ratio:
            stats_dict["aurora_detected"] = True
            return True, stats_dict
        
        return False, stats_dict
    
    def detect_aurora(self, img_bgr: np.ndarray) -> Tuple[bool, Dict, np.ndarray, np.ndarray]:
        """
        Detect aurora in image.
        
        Returns:
            Tuple of (has_aurora, stats_dict, processed_img, mask)
        """
        img = self._preprocess(img_bgr)
        mask = self._mask_green_aurora(img)
        has_aurora, stats = self._analyze_mask(mask)
        return has_aurora, stats, img, mask


def read_timestamp_from_image(img_bgr: np.ndarray, location_name: str = "Unknown") -> Tuple[Optional[datetime], str]:
    """
    Read timestamp from image using OCR.
    
    Args:
        img_bgr: Image in BGR format
        location_name: Name of location for logging
    
    Returns:
        Tuple of (datetime_object or None, raw_text)
    """
    h, w = img_bgr.shape[:2]
    
    # Extract ROI with timestamp (top-left area) - увеличиваем область
    roi = img_bgr[0 : int(0.25 * h), 0 : int(0.60 * w)]
    
    # Convert to grayscale
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    
    # Resize to improve OCR accuracy
    scale_factor = 2.0
    gray_resized = cv2.resize(gray, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)
    
    # Apply Gaussian blur
    gray_resized = cv2.GaussianBlur(gray_resized, (3, 3), 0)
    
    # Try both normal and inverted threshold
    _, th = cv2.threshold(gray_resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th_inv = cv2.bitwise_not(th)
    
    # Try different PSM modes for better recognition
    configs = [
        r"--psm 10 --oem 3 -c tessedit_char_whitelist=0123456789:-/ ",
        r"--psm 7 --oem 3 -c tessedit_char_whitelist=0123456789:-/ ",
        r"--psm 6 --oem 3 -c tessedit_char_whitelist=0123456789:-/ ",
    ]
    
    best_text = ""
    best_score = 0
    
    try:
        for config in configs:
            text1 = pytesseract.image_to_string(th, config=config).strip()
            text2 = pytesseract.image_to_string(th_inv, config=config).strip()
            
            score1 = sum(c.isdigit() for c in text1)
            score2 = sum(c.isdigit() for c in text2)
            
            if score1 > best_score:
                best_score = score1
                best_text = text1
            if score2 > best_score:
                best_score = score2
                best_text = text2
        
        logger.info(f"[{location_name}] OCR recognized: '{best_text}'")
    except Exception as e:
        logger.error(f"[{location_name}] OCR failed: {e}")
        return None, ""
    
    raw_text = best_text.strip()
    
    # Parse date-time format: DD-MM-YYYY or MM-DD-YYYY or DD/MM/YYYY or MM/DD/YYYY
    # Support both "-" and "/" separators
    match = re.search(r"(\d{2}[-/]\d{2}[-/]\d{4})\s*(\d{2}:\d{2}:\d{2})", raw_text)
    if not match:
        logger.warning(f"[{location_name}] Timestamp not recognized in: '{raw_text}'")
        return None, raw_text
    
    date_part = match.group(1)
    time_part = match.group(2)
    
    # Normalize separator to "-"
    date_normalized = date_part.replace("/", "-")
    normalized_text = f"{date_normalized} {time_part}"
    
    # Try both date formats: DD-MM-YYYY and MM-DD-YYYY
    for date_format in ["%d-%m-%Y %H:%M:%S", "%m-%d-%Y %H:%M:%S"]:
        try:
            dt = datetime.strptime(normalized_text, date_format)
            logger.info(f"[{location_name}] ✅ Parsed: {dt.strftime('%Y-%m-%d %H:%M:%S')}")
            return dt, normalized_text
        except ValueError:
            continue
    
    logger.warning(f"[{location_name}] Failed to parse: '{normalized_text}'")
    return None, normalized_text

