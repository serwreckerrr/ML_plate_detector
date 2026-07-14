"""
generate_character_dataset.py

Utility script to automatically generate a normalized character dataset 
from raw plate images using an exhaustive grid search over thresholding 
and morphology pipelines. Evaluates and selects the highest-scoring 
segmentation candidate for each plate.
"""

import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

# Reuse existing verified logic from image_utils
from image_utils import (
    apply_morphology,
    score_segmentation,
    sort_characters,
    normalize_character
)

# ============================================================================
# CONFIGURATION CONSTANTS
# ============================================================================

PREVIEW = False  # Set to True to manually view the best candidate

DATASET_DIR = Path("dataset/plate")
LABEL_CSV = Path("dataset/label.csv")
OUTPUT_DIR = Path("character_dataset/train")
DEBUG_DIR = Path("debug_failures")

VALID_CLASSES = set("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# Grid Search Parameters
BLOCK_SIZES = [15, 19, 23, 27, 31]
C_VALUES = [5, 7, 9, 11, 13]
MORPH_MODES = ['none', 'opening', 'closing', 'opening_closing']
THRESH_METHODS = ['adaptive_gaussian', 'adaptive_mean', 'otsu']

MIN_ACCEPTABLE_SCORE = 0.30

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def setup_directories() -> Dict[str, int]:
    """
    Creates the output directory structure for character classes and debug failures.
    
    Returns:
        Dict[str, int]: A dictionary tracking the current file count for each class.
    """
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    
    counters = {}
    for char in VALID_CLASSES:
        class_dir = OUTPUT_DIR / char
        class_dir.mkdir(parents=True, exist_ok=True)
        counters[char] = len(list(class_dir.glob("*.png")))
    return counters

def apply_custom_threshold(enhanced: np.ndarray, params: Dict[str, Any]) -> np.ndarray:
    """
    Applies binarization based on parameter grid dictionaries.
    
    Args:
        enhanced (np.ndarray): CLAHE enhanced grayscale image.
        params (Dict): Dictionary containing method, blockSize, and C.
        
    Returns:
        np.ndarray: Binarized image.
    """
    method = params['method']
    if method == 'otsu':
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        return binary
        
    flag = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if method == 'adaptive_gaussian' else cv2.ADAPTIVE_THRESH_MEAN_C
    return cv2.adaptiveThreshold(
        enhanced, 255, flag, cv2.THRESH_BINARY_INV, 
        params['blockSize'], params['C']
    )

def extract_components(processed_bin: np.ndarray, plate_shape: Tuple[int, int]) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]]:
    """
    Extracts connected components using robust adaptive size filtering.
    
    Args:
        processed_bin (np.ndarray): Binarized and morphologically processed image.
        plate_shape (Tuple[int, int]): Height and width of the original plate.
        
    Returns:
        Tuple: List of character binary crops and their bounding boxes.
    """
    plate_h, plate_w = plate_shape
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(processed_bin, connectivity=8)
    
    # Adaptive Thresholds relative to plate size
    MIN_HEIGHT, MAX_HEIGHT = 0.35 * plate_h, 0.95 * plate_h
    MIN_WIDTH, MAX_WIDTH   = 0.02 * plate_w, 0.30 * plate_w
    MIN_AREA, MAX_AREA     = 0.005 * plate_h * plate_w, 0.25 * plate_h * plate_w
    
    chars, boxes = [], []
    
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        aspect_ratio = w / float(h) if h > 0 else 0
        
        if (MIN_AREA < area < MAX_AREA and MIN_HEIGHT < h < MAX_HEIGHT and 
            MIN_WIDTH < w < MAX_WIDTH and 0.15 < aspect_ratio < 1.0):
            
            char_crop = processed_bin[y:y+h, x:x+w]
            white_pixels = area 
            bbox_area = w * h
            extent = white_pixels / bbox_area if bbox_area > 0 else 0
            
            contours, _ = cv2.findContours(char_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            solidity = 0.0
            if contours:
                hull = cv2.convexHull(max(contours, key=cv2.contourArea))
                hull_area = cv2.contourArea(hull)
                if hull_area > 0:
                    solidity = white_pixels / hull_area
                    
            if 0.15 < extent < 0.90 and solidity > 0.30:
                chars.append(char_crop)
                boxes.append((x, y, w, h))
                
    return chars, boxes

def draw_debug_vis(plate: np.ndarray, boxes: List[Tuple[int, int, int, int]]) -> np.ndarray:
    """Draws bounding boxes on the plate for visualization."""
    vis = cv2.cvtColor(plate, cv2.COLOR_GRAY2BGR) if len(plate.shape) == 2 else plate.copy()
    for x, y, w, h in boxes:
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return vis

def generate_candidates() -> List[Tuple[Dict[str, Any], str]]:
    """
    Generates all combinations of thresholding and morphological parameters.
    
    Returns:
        List[Tuple]: A list of (threshold_params_dict, morph_mode) combinations.
    """
    candidates = []
    for m in MORPH_MODES:
        candidates.append(({'method': 'otsu'}, m))
        
    for method in ['adaptive_gaussian', 'adaptive_mean']:
        for bs in BLOCK_SIZES:
            for c_val in C_VALUES:
                for m in MORPH_MODES:
                    candidates.append(({'method': method, 'blockSize': bs, 'C': c_val}, m))
                    
    return candidates

def log_failure(filename: str, plate: np.ndarray, binary: np.ndarray, vis: np.ndarray, 
                reason: str, thresh_params: Dict[str, Any], morph_mode: str) -> None:
    """
    Saves debug images and textual reasons for failed segmentations.
    """
    base_name = Path(filename).stem
    
    cv2.imwrite(str(DEBUG_DIR / f"{base_name}_0_orig.png"), plate)
    cv2.imwrite(str(DEBUG_DIR / f"{base_name}_1_bin.png"), binary)
    cv2.imwrite(str(DEBUG_DIR / f"{base_name}_2_vis.png"), vis)
    
    with open(DEBUG_DIR / f"{base_name}_log.txt", "w") as f:
        f.write(f"Reason: {reason}\n")
        f.write(f"Threshold Params: {thresh_params}\n")
        f.write(f"Morphology Mode: {morph_mode}\n")

# ============================================================================
# MAIN PIPELINE
# ============================================================================

def generate_dataset() -> None:
    if not LABEL_CSV.exists():
        print(f"Error: Label file not found at {LABEL_CSV}")
        return
        
    df = pd.read_csv(LABEL_CSV)
    class_counters = setup_directories()
    candidates = generate_candidates()
    
    stats = {
        "total": len(df), "success": 0, "fail_count": 0, 
        "fail_score": 0, "fail_empty": 0, "fail_load": 0, "saved_chars": 0
    }
    
    print(f"Starting exhaustive grid search on {stats['total']} images...")
    print(f"Testing {len(candidates)} candidate pipelines per image.\n")
    
    for row_num, (_, row) in enumerate(df.iterrows(), start=1):
        filename = str(row['Name'])
        raw_label = str(row['Label'])
        clean_label = raw_label.replace(" ", "").replace("-", "").replace(".", "").upper()
        
        img_path = DATASET_DIR / filename
        if not img_path.exists():
            stats["fail_load"] += 1
            continue
            
        plate = cv2.imread(str(img_path))
        if plate is None:
            stats["fail_load"] += 1
            continue
            
        # Base Preprocessing (Grayscale + CLAHE)
        gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        best_score = -1.0
        best_candidate_info = None
        best_chars, best_boxes, best_bin, best_vis = [], [], None, None
        
        closest_count = 0
        fallback_info = None  # To log the 'best attempt' if all fail
        
        # Candidate Evaluation Loop
        for thresh_params, morph_mode in candidates:
            binary = apply_custom_threshold(enhanced, thresh_params)
            processed_bin = apply_morphology(binary, mode=morph_mode)
            chars, boxes = extract_components(processed_bin, plate.shape[:2])
            
            num_detected = len(chars)
            
            # Keep track of the closest attempt for debugging
            if fallback_info is None or abs(num_detected - len(clean_label)) < abs(closest_count - len(clean_label)):
                closest_count = num_detected
                fallback_info = (thresh_params, morph_mode, processed_bin, chars, boxes)
            
            # Reject candidates with incorrect counts
            if num_detected != len(clean_label):
                continue
                
            score = score_segmentation(chars, boxes, plate.shape[:2])
            
            if score > best_score:
                best_score = score
                best_candidate_info = (thresh_params, morph_mode)
                best_chars = chars
                best_boxes = boxes
                best_bin = processed_bin
                best_vis = draw_debug_vis(plate, boxes)
                
        # Result Evaluation
        print(f"[{row_num}/{stats['total']}] {filename} (Expected: {len(clean_label)} chars)")
        
        if best_candidate_info is None:
            reason = "Wrong character count"
            if closest_count == 0:
                reason = "No components found"
                stats["fail_empty"] += 1
            else:
                reason = f"Wrong count (Closest was {closest_count} vs {len(clean_label)})"
                stats["fail_count"] += 1
                
            if fallback_info is not None:
                f_thresh, f_morph, f_bin, _, f_boxes = fallback_info
                log_failure(filename, plate, f_bin, draw_debug_vis(plate, f_boxes), reason, f_thresh, f_morph)
            print(f"  -> Failed: {reason}")
            continue
            
        if best_score < MIN_ACCEPTABLE_SCORE:
            stats["fail_score"] += 1
            reason = f"Poor segmentation score ({best_score:.2f})"
            assert best_bin is not None and best_vis is not None, "Expected valid binary and visualization images for failed scoring"
            log_failure(filename, plate, best_bin, best_vis, reason, best_candidate_info[0], best_candidate_info[1])
            print(f"  -> Failed: {reason}")
            continue

        # Valid Segmentation Found
        thresh_params, morph_mode = best_candidate_info
        print(f"  -> Success: Score {best_score:.2f} | Thresh: {thresh_params['method']} | Morph: {morph_mode}")
        
        if PREVIEW:
            assert best_vis is not None, "Expected a visualization image for preview"
            # cv2.imshow accepts numpy arrays; wrapping with cv2.UMat can cause type errors
            # so pass the image array directly.
            cv2.imshow("Candidate Best Visualization", best_vis)
            key = cv2.waitKey(0) & 0xFF
            cv2.destroyAllWindows()
            if key == 27: break
            
        # Process and Save Data
        sorted_boxes = sort_characters(best_boxes)
        ordered_chars = []
        for s_box in sorted_boxes:
            for o_box, char_img in zip(best_boxes, best_chars):
                if s_box == o_box:
                    ordered_chars.append(char_img)
                    break
                    
        for char_img, true_char in zip(ordered_chars, clean_label):
            if true_char not in VALID_CLASSES: continue
            norm_char = normalize_character(char_img)
            class_counters[true_char] += 1
            out_filepath = OUTPUT_DIR / true_char / f"{class_counters[true_char]:06d}.png"
            cv2.imwrite(str(out_filepath), norm_char)
            stats["saved_chars"] += 1
            
        stats["success"] += 1

    # Print Final Statistics
    print("\n" + "="*50)
    print("DATASET GENERATION SUMMARY")
    print("="*50)
    print(f"Total Images Processed : {stats['total']}")
    print(f"Successful Segmentations: {stats['success']}")
    print(f"Failed - Load Error    : {stats['fail_load']}")
    print(f"Failed - No Components : {stats['fail_empty']}")
    print(f"Failed - Wrong Count   : {stats['fail_count']}")
    print(f"Failed - Low Score     : {stats['fail_score']}")
    print(f"\nTotal Characters Saved : {stats['saved_chars']}")
    print("="*50)

if __name__ == "__main__":
    generate_dataset()