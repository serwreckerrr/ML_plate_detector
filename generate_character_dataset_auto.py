"""
generate_character_dataset_auto.py

Fully automatic version: no preview window, no manual review.
An image is kept ONLY if the number of segmented characters exactly
matches the number of characters in its ground-truth label; everything
else (mismatches, unreadable images, missing files, invalid labels) is
skipped automatically.

Utility script to generate a normalized character dataset
from raw plate images and a ground-truth CSV label file.
Used for training classical ML models (HOG + SVM).
"""

import sys
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Any

# Import functions from your existing image processing module
from image_utils import (
    preprocess,
    correct_perspective,
    segment_characters,
    sort_characters,
    normalize_character
)

# ============================================================================
# CONFIGURATION CONSTANTS
# ============================================================================

DATASET_DIR = Path("dataset/gen_plate")
LABEL_CSV = Path("dataset/gen_label.csv")
OUTPUT_DIR = Path("character_dataset/train")

# Quality Filtering thresholds (applied before saving)
QUALITY_MIN_AREA = 50
QUALITY_MAX_AREA = 8000
QUALITY_MIN_AR = 0.05
QUALITY_MAX_AR = 1.2

VALID_CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def setup_directories() -> Dict[str, int]:
    """
    Creates the output directory structure for character classes.
    
    Returns:
        Dict[str, int]: A dictionary tracking the current file count for each class.
    """
    counters = {}
    for char in VALID_CLASSES:
        class_dir = OUTPUT_DIR / char
        class_dir.mkdir(parents=True, exist_ok=True)
        
        # Count existing files to prevent overwriting and resume gracefully
        existing_files = list(class_dir.glob("*.png"))
        counters[char] = len(existing_files)
        
    return counters

def is_valid_character(char_img: np.ndarray) -> bool:
    """
    Checks if a segmented character image passes quality filters.
    
    Args:
        char_img (np.ndarray): Binary character image.
        
    Returns:
        bool: True if valid, False if it should be rejected.
    """
    if char_img is None or char_img.size == 0:
        return False
        
    h, w = char_img.shape[:2]
    area = h * w
    
    if area < QUALITY_MIN_AREA or area > QUALITY_MAX_AREA:
        return False
        
    aspect_ratio = w / float(h) if h > 0 else 0
    if aspect_ratio < QUALITY_MIN_AR or aspect_ratio > QUALITY_MAX_AR:
        return False
        
    # Check for empty (all black) images
    if cv2.countNonZero(char_img) == 0:
        return False
        
    return True

# ============================================================================
# MAIN PIPELINE
# ============================================================================

def generate_dataset() -> None:
    """
    Main pipeline to read the CSV, process images, and save normalized characters.
    """
    if not LABEL_CSV.exists():
        print(f"Error: Label file not found at {LABEL_CSV}")
        return
        
    print("Loading label CSV...")
    df = pd.read_csv(LABEL_CSV)
    
    # Initialize directories and counters
    class_counters = setup_directories()
    
    # Statistics trackers
    stats = {
        "total_images": len(df),
        "success_images": 0,
        "skipped_images": 0,
        "saved_chars": 0
    }
    
    print(f"Starting processing of {stats['total_images']} images...\n")
    
    for idx, (index, row) in enumerate(df.iterrows()):
        # idx is a zero-based integer counter safe for arithmetic; index is the original dataframe index
        filename = str(row['Name'])
        raw_label = str(row['Label'])
        
        # 1. Clean the ground truth label
        clean_label = raw_label.replace(" ", "").replace("-", "").replace(".", "").upper()
        
        # Filter out labels containing unexpected characters
        if not all(c in VALID_CLASSES for c in clean_label):
            print(f"[{idx+1}/{stats['total_images']}] Skipping {filename}: Invalid characters in label.")
            stats["skipped_images"] += 1
            continue
            
        img_path = DATASET_DIR / filename
        if not img_path.exists():
            print(f"[{idx+1}/{stats['total_images']}] Skipping {filename}: File not found.")
            stats["skipped_images"] += 1
            continue
            
        # 2. Load Image
        image = cv2.imread(str(img_path))
        if image is None:
            stats["skipped_images"] += 1
            continue
            
        # 3. Call functions from image_utils.py (Preprocess -> Correct -> Segment)
        # Note: Depending on image state, preprocess() usually highlights features, 
        # but correct_perspective() internally binarizes. We apply perspective correction first.
        corrected_plate = correct_perspective(image)
        
        # Segment characters
        chars, vis_img, boxes = segment_characters(corrected_plate)
        
        # 4. Count detected characters vs Ground Truth
        # Only images where segmentation found EXACTLY the expected number of
        # characters are kept; everything else is skipped automatically.
        if len(chars) != len(clean_label):
            stats["skipped_images"] += 1
            print(f"[{idx+1}/{stats['total_images']}] Skipped {filename}: "
                  f"Count mismatch (Found {len(chars)}, Expected {len(clean_label)})")
            continue
            
        # 5. Sort characters into reading order (left-to-right, top-to-bottom)
        sorted_boxes = sort_characters(boxes)
        
        # Align segmented character images with the sorted bounding boxes
        char_data = list(zip(boxes, chars))
        ordered_chars = []
        for s_box in sorted_boxes:
            for o_box, char_img in char_data:
                if s_box == o_box:
                    ordered_chars.append(char_img)
                    break
                    
        # 6. Quality Filtering and Saving (fully automatic, no manual review)
        saved_in_this_image = 0
        for char_img, true_char in zip(ordered_chars, clean_label):
            # Quality filter before normalization
            if not is_valid_character(char_img):
                continue
                
            # Normalize character to fixed size for HOG (32x32 padded)
            norm_char = normalize_character(char_img)
            
            # Construct sequential filename
            class_counters[true_char] += 1
            file_id = class_counters[true_char]
            out_filename = f"{file_id:06d}.png"
            out_filepath = OUTPUT_DIR / true_char / out_filename
            
            # Save character
            cv2.imwrite(str(out_filepath), norm_char)
            stats["saved_chars"] += 1
            saved_in_this_image += 1
            
        stats["success_images"] += 1
        print(f"[{idx+1}/{stats['total_images']}] Successfully processed {filename} "
              f"({saved_in_this_image}/{len(clean_label)} valid chars saved).")

    # ============================================================================
    # PRINT STATISTICS
    # ============================================================================
    print("\n" + "="*40)
    print("DATASET GENERATION COMPLETE")
    print("="*40)
    print(f"Total images processed : {stats['total_images']}")
    print(f"Successful images      : {stats['success_images']}")
    print(f"Skipped images         : {stats['skipped_images']}")
    print(f"Total characters saved : {stats['saved_chars']}\n")
    
    print("Characters per class:")
    for char in VALID_CLASSES:
        print(f"{char} : {class_counters[char]}")
    print("="*40)

if __name__ == "__main__":
    generate_dataset()