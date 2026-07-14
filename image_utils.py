"""
image_utils.py

Classical Computer Vision module for Vietnamese License Plate OCR.
Updated to use robust adaptive filtering and connected components
for improved segmentation yield. No edge detection is used.
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional, Dict

# Normalization constants
NORM_SIZE = 32
PADDING = 4

# ============================================================================
# 1. PREPROCESSING
# ============================================================================

def preprocess(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Preprocesses the BGR image to highlight features."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Simple blur and adaptive threshold for initial plate localization
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    binary = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY_INV, 19, 9
    )
    
    # 3x3 Rectangular Kernel as requested
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    intermediates = {
        "original": image, "gray": gray, "clahe": enhanced,
        "binary": binary, "opened": opened, "closed": closed
    }
    return gray, enhanced, closed, intermediates

# ============================================================================
# 2 & 3. PLATE DETECTION & CORRECTION (Unchanged structurally)
# ============================================================================

def find_plate(original_image: np.ndarray, binary: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]]:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_contour, best_bbox, max_area = None, None, 0
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 3000 < area < 60000:
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = float(w) / h
            if 0.8 < aspect_ratio < 5.0 and (area / (w * h)) > 0.5:
                if area > max_area:
                    max_area = area
                    best_contour = cnt
                    best_bbox = (x, y, w, h)
                    
    if best_contour is not None and best_bbox is not None:
        x, y, w, h = best_bbox
        return original_image[y:y+h, x:x+w].copy(), best_contour, best_bbox
    return None

def correct_perspective(plate: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY) if len(plate.shape) == 3 else plate.copy()
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return plate
        
    largest_contour = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(largest_contour)
    box = cv2.boxPoints(rect).astype(int)
    
    # Order points: TL, TR, BR, BL
    ordered_pts = np.zeros((4, 2), dtype="float32")
    s = box.sum(axis=1)
    ordered_pts[0], ordered_pts[2] = box[np.argmin(s)], box[np.argmax(s)]
    diff = np.diff(box, axis=1)
    ordered_pts[1], ordered_pts[3] = box[np.argmin(diff)], box[np.argmax(diff)]
    
    (tl, tr, br, bl) = ordered_pts
    max_width = max(int(np.linalg.norm(tr - tl)), int(np.linalg.norm(br - bl)))
    max_height = max(int(np.linalg.norm(tl - bl)), int(np.linalg.norm(tr - br)))
    
    dst_pts = np.array([[0, 0], [max_width - 1, 0], [max_width - 1, max_height - 1], [0, max_height - 1]], dtype="float32")
    return cv2.warpPerspective(plate, cv2.getPerspectiveTransform(ordered_pts, dst_pts), (max_width, max_height))

# ============================================================================
# 4. CHARACTER SEGMENTATION (Refactored with Adaptive rules & Connected Comps)
# ============================================================================

def segment_characters(plate: np.ndarray, thresh_method: str = 'adaptive_gaussian') -> Tuple[List[np.ndarray], np.ndarray, List[Tuple[int, int, int, int]]]:
    """
    Segments characters using adaptive dimensions and connected components.
    Supports multiple thresholding pipelines to maximize robustness.
    """
    plate_h, plate_w = plate.shape[:2]
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY) if len(plate.shape) == 3 else plate.copy()
    
    # Step 1: CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Step 2: Thresholding Pipelines
    if thresh_method == 'adaptive_gaussian':
        binary = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 19, 9)
    elif thresh_method == 'otsu':
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    elif thresh_method == 'adaptive_mean':
        binary = cv2.adaptiveThreshold(enhanced, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 19, 9)
    else:
        raise ValueError("Invalid threshold method.")

    # Step 3: Morphology (Strictly Opening -> Closing with 3x3 rect)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    # Step 4: Connected Components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)
    
    # Adaptive Thresholds relative to plate size
    MIN_HEIGHT = 0.35 * plate_h
    MAX_HEIGHT = 0.95 * plate_h
    MIN_WIDTH  = 0.02 * plate_w
    MAX_WIDTH  = 0.30 * plate_w
    MIN_AREA   = 0.005 * plate_h * plate_w
    MAX_AREA   = 0.25 * plate_h * plate_w
    
    chars, boxes = [], []
    vis_image = cv2.cvtColor(plate, cv2.COLOR_GRAY2BGR) if len(plate.shape) == 2 else plate.copy()
    
    # Iterate components (skip 0: background)
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        aspect_ratio = w / float(h) if h > 0 else 0
        
        # Adaptive Filtering (Inherently ignores tiny blobs like decimal points)
        if (MIN_AREA < area < MAX_AREA and 
            MIN_HEIGHT < h < MAX_HEIGHT and 
            MIN_WIDTH < w < MAX_WIDTH and 
            0.15 < aspect_ratio < 1.0):
            
            char_crop = closed[y:y+h, x:x+w]
            chars.append(char_crop)
            boxes.append((x, y, w, h))
            cv2.rectangle(vis_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
    return chars, vis_image, boxes

# ============================================================================
# 5. SORT CHARACTERS (Refactored for Center-based Row Clustering)
# ============================================================================

def sort_characters(boxes: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
    """Automatically detects rows by clustering vertical centers."""
    if not boxes:
        return []
        
    # Calculate vertical centers
    centers = [y + (h / 2.0) for x, y, w, h in boxes]
    avg_cy = sum(centers) / len(centers)
    
    # Differentiate 1-line vs 2-line using the vertical spread
    min_cy, max_cy = min(centers), max(centers)
    avg_h = sum([b[3] for b in boxes]) / len(boxes)
    
    is_two_rows = (max_cy - min_cy) > (avg_h * 0.5)
    
    if is_two_rows:
        # Cluster into Upper and Lower rows
        upper_row = [b for b, cy in zip(boxes, centers) if cy < avg_cy]
        lower_row = [b for b, cy in zip(boxes, centers) if cy >= avg_cy]
        
        # Sort each independently by X coordinate
        upper_row = sorted(upper_row, key=lambda b: b[0])
        lower_row = sorted(lower_row, key=lambda b: b[0])
        return upper_row + lower_row
    else:
        # One line plate
        return sorted(boxes, key=lambda b: b[0])

# ============================================================================
# 6. CHARACTER NORMALIZATION
# ============================================================================

def normalize_character(char_img: np.ndarray) -> np.ndarray:
    h, w = char_img.shape[:2]
    scale = (NORM_SIZE - 2 * PADDING) / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    
    resized = cv2.resize(char_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((NORM_SIZE, NORM_SIZE), dtype=np.uint8)
    
    x_offset = (NORM_SIZE - new_w) // 2
    y_offset = (NORM_SIZE - new_h) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    return canvas

# ============================================================================
# 7. VISUALIZATION
# ============================================================================

def visualize_steps(intermediates: Dict[str, np.ndarray], detected_plate: Optional[np.ndarray] = None, 
                    corrected_plate: Optional[np.ndarray] = None, segmented_vis: Optional[np.ndarray] = None) -> None:
    for name, img in intermediates.items():
        if img is not None: cv2.imshow(f"Preprocess: {name.capitalize()}", img)
    if detected_plate is not None: cv2.imshow("Detected Plate", detected_plate)
    if corrected_plate is not None: cv2.imshow("Perspective Corrected Plate", corrected_plate)
    if segmented_vis is not None: cv2.imshow("Character Segmentation", segmented_vis)
    cv2.waitKey(0)
    cv2.destroyAllWindows()