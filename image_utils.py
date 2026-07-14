"""
image_utils.py

Classical Computer Vision module for Vietnamese License Plate OCR.
Version 2: Refactored to include modular pipelines, advanced quality 
features (Solidity, Stroke Density), K-Means row clustering, and 
a unified segmentation scoring system. Edge detection is strictly avoided.
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional, Dict, Any
from sklearn.cluster import KMeans

# Normalization constants
NORM_SIZE = 32
PADDING = 4

# ============================================================================
# 0. MODULAR HELPERS (Thresholding, Morphology, Scoring)
# ============================================================================

def apply_threshold(image: np.ndarray, method: str = 'adaptive_gaussian') -> np.ndarray:
    """
    Applies a specified thresholding method to a grayscale/enhanced image.
    
    Args:
        image (np.ndarray): Input grayscale image.
        method (str): 'adaptive_gaussian', 'adaptive_mean', or 'otsu'.
        
    Returns:
        np.ndarray: Binarized image.
    """
    if method == 'adaptive_gaussian':
        return cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, 19, 9
        )
    elif method == 'adaptive_mean':
        return cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, 
            cv2.THRESH_BINARY_INV, 19, 9
        )
    elif method == 'otsu':
        _, binary = cv2.threshold(
            image, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
        )
        return binary
    else:
        raise ValueError(f"Invalid threshold method: {method}")

def apply_morphology(binary: np.ndarray, mode: str = 'opening_closing') -> np.ndarray:
    """
    Applies morphological operations using a small 3x3 rectangular kernel.
    
    Args:
        binary (np.ndarray): Binarized input image.
        mode (str): 'none', 'opening', 'closing', or 'opening_closing'.
        
    Returns:
        np.ndarray: Morphologically processed image.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    
    if mode == 'none':
        return binary.copy()
    elif mode == 'opening':
        return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    elif mode == 'closing':
        return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    elif mode == 'opening_closing':
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=1)
    else:
        raise ValueError(f"Invalid morphology mode: {mode}")

def score_segmentation(chars: List[np.ndarray], boxes: List[Tuple[int, int, int, int]], 
                       plate_shape: Tuple[int, int]) -> float:
    """
    Evaluates the quality of a segmentation attempt based on geometric consistency
    and character features. Does NOT use OCR.
    
    Args:
        chars (List[np.ndarray]): List of binary character crops.
        boxes (List[Tuple[int, int, int, int]]): Corresponding bounding boxes.
        plate_shape (Tuple[int, int]): Height and width of the plate.
        
    Returns:
        float: Quality score from 0.0 (worst) to 1.0 (best).
    """
    if not chars or not boxes:
        return 0.0
        
    plate_h, plate_w = plate_shape
    num_chars = len(chars)
    
    # 1. Count Score (Vietnamese plates ideally have 7-9 characters)
    count_diff = abs(num_chars - 8)
    score_count = max(0.0, 1.0 - (count_diff * 0.2)) 
    
    # 2. Geometric Consistency (Heights and Widths)
    heights = [b[3] for b in boxes]
    widths = [b[2] for b in boxes]
    
    cv_h = np.std(heights) / np.mean(heights) if np.mean(heights) > 0 else 1.0
    cv_w = np.std(widths) / np.mean(widths) if np.mean(widths) > 0 else 1.0
    
    score_geometry = max(0.0, 1.0 - (cv_h + cv_w))
    
    # 3. Feature Averages (Solidity & Extent/Stroke Density)
    extents = []
    solidities = []
    
    for c, b in zip(chars, boxes):
        w, h = b[2], b[3]
        white_pixels = cv2.countNonZero(c)
        bbox_area = w * h
        extents.append(white_pixels / bbox_area if bbox_area > 0 else 0)
        
        contours, _ = cv2.findContours(c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            hull = cv2.convexHull(max(contours, key=cv2.contourArea))
            hull_area = cv2.contourArea(hull)
            solidities.append(white_pixels / hull_area if hull_area > 0 else 0)
        else:
            solidities.append(0)
            
    score_features = (np.mean(extents) + np.mean(solidities)) / 2.0
    
    # 4. Border Touching Penalty
    border_touches = 0
    for x, y, w, h in boxes:
        if x <= 2 or y <= 2 or (x + w) >= plate_w - 2 or (y + h) >= plate_h - 2:
            border_touches += 1
            
    penalty_border = border_touches * 0.05
    
    # Weighted Final Score
    final_score = (score_count * 0.3) + (score_geometry * 0.4) + (score_features * 0.3) - penalty_border
    return max(0.0, min(1.0, final_score))

# ============================================================================
# 1. PREPROCESSING
# ============================================================================

def preprocess(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Preprocesses the BGR image to highlight features."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    
    # Utilize modular helpers
    binary = apply_threshold(blurred, method='adaptive_gaussian')
    closed = apply_morphology(binary, mode='opening_closing')
    
    intermediates = {
        "original": image, "gray": gray, "clahe": enhanced,
        "binary": binary, "closed": closed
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
# 4. CHARACTER SEGMENTATION (Refactored w/ Features & Modular Pipelines)
# ============================================================================

def segment_characters(plate: np.ndarray, thresh_method: str = 'adaptive_gaussian', 
                       morph_mode: str = 'opening_closing') -> Tuple[List[np.ndarray], np.ndarray, List[Tuple[int, int, int, int]]]:
    """
    Segments characters using adaptive dimensions, connected components, 
    and advanced quality features. 
    """
    plate_h, plate_w = plate.shape[:2]
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY) if len(plate.shape) == 3 else plate.copy()
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # 1. Modular Threshold & Morphology
    binary = apply_threshold(enhanced, method=thresh_method)
    processed_bin = apply_morphology(binary, mode=morph_mode)
    
    # 2. Connected Components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(processed_bin, connectivity=8)
    
    # 3. Adaptive Thresholds
    MIN_HEIGHT, MAX_HEIGHT = 0.35 * plate_h, 0.95 * plate_h
    MIN_WIDTH, MAX_WIDTH   = 0.02 * plate_w, 0.30 * plate_w
    MIN_AREA, MAX_AREA     = 0.005 * plate_h * plate_w, 0.25 * plate_h * plate_w
    
    chars, boxes = [], []
    vis_image = cv2.cvtColor(plate, cv2.COLOR_GRAY2BGR) if len(plate.shape) == 2 else plate.copy()
    
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        aspect_ratio = w / float(h) if h > 0 else 0
        
        # Fast Geometric Filters
        if not (MIN_AREA < area < MAX_AREA and MIN_HEIGHT < h < MAX_HEIGHT and 
                MIN_WIDTH < w < MAX_WIDTH and 0.15 < aspect_ratio < 1.0):
            continue
            
        char_crop = processed_bin[y:y+h, x:x+w]
        white_pixels = area  # From CC stats
        bbox_area = w * h
        
        # Feature 1 & 2: Stroke Density & Extent
        extent = white_pixels / bbox_area if bbox_area > 0 else 0
        stroke_density = extent  # Equivalent in binary masks
        
        # Feature 3: Solidity
        contours, _ = cv2.findContours(char_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        solidity = 0.0
        if contours:
            largest_cnt = max(contours, key=cv2.contourArea)
            hull = cv2.convexHull(largest_cnt)
            hull_area = cv2.contourArea(hull)
            if hull_area > 0:
                solidity = white_pixels / hull_area
                
        # Filter out unrealistic blobs
        if 0.15 < extent < 0.90 and solidity > 0.30:
            chars.append(char_crop)
            boxes.append((x, y, w, h))
            cv2.rectangle(vis_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
    # Optional: Calculate and log the segmentation score internally if needed
    # seg_score = score_segmentation(chars, boxes, (plate_h, plate_w))
            
    return chars, vis_image, boxes

# ============================================================================
# 5. SORT CHARACTERS (Refactored using K-Means)
# ============================================================================

def sort_characters(boxes: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
    """Automatically detects rows using K-Means clustering on vertical centers."""
    if not boxes:
        return []
        
    # Calculate vertical centers
    centers_y = np.array([y + (h / 2.0) for x, y, w, h in boxes]).reshape(-1, 1)
    heights = [b[3] for b in boxes]
    avg_h = np.mean(heights)
    
    # Differentiate 1-line vs 2-line using vertical spread
    spread_y = np.max(centers_y) - np.min(centers_y)
    is_two_rows = spread_y > (avg_h * 0.5)
    
    if is_two_rows and len(boxes) >= 2:
        # K-Means row clustering
        kmeans = KMeans(n_clusters=2, random_state=42, n_init=10).fit(centers_y)
        labels = kmeans.labels_
        
        # Identify which cluster corresponds to the top row (smaller Y value)
        cluster_centers = kmeans.cluster_centers_.flatten()
        top_cluster = np.argmin(cluster_centers)
        
        top_row = [boxes[i] for i in range(len(boxes)) if labels[i] == top_cluster]
        bottom_row = [boxes[i] for i in range(len(boxes)) if labels[i] != top_cluster]
        
        # Sort each row left-to-right
        top_row = sorted(top_row, key=lambda b: b[0])
        bottom_row = sorted(bottom_row, key=lambda b: b[0])
        
        return top_row + bottom_row
    else:
        # One line plate
        return sorted(boxes, key=lambda b: b[0])

# ============================================================================
# 6. CHARACTER NORMALIZATION (Unchanged structurally)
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
# 7. VISUALIZATION (Unchanged structurally)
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