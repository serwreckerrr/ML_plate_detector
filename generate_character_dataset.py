"""
generate_character_dataset.py

Utility script to automatically generate a normalized character dataset 
from raw plate images using multiple adaptive preprocessing pipelines.
"""

import cv2
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from image_utils import (
    correct_perspective,
    segment_characters,
    sort_characters,
    normalize_character
)

# ============================================================================
# CONFIGURATION
# ============================================================================

PREVIEW = False  # Set to True to manually approve/skip

DATASET_DIR = Path("dataset/gen_plate")
LABEL_CSV = Path("dataset/gen_label.csv")
OUTPUT_DIR = Path("character_dataset/train")

VALID_CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
PIPELINES = ['adaptive_gaussian', 'otsu', 'adaptive_mean']

# ============================================================================
# MAIN PIPELINE
# ============================================================================

def setup_directories() -> Dict[str, int]:
    counters = {}
    for char in VALID_CLASSES:
        class_dir = OUTPUT_DIR / char
        class_dir.mkdir(parents=True, exist_ok=True)
        counters[char] = len(list(class_dir.glob("*.png")))
    return counters

def generate_dataset() -> None:
    if not LABEL_CSV.exists():
        print(f"Error: Label file not found at {LABEL_CSV}")
        return
        
    df = pd.read_csv(LABEL_CSV)
    class_counters = setup_directories()
    
    stats = {"total": len(df), "success": 0, "skipped": 0, "saved_chars": 0}
    print(f"Starting processing of {stats['total']} images...\n")
    
    for row_num, (_, row) in enumerate(df.iterrows(), start=1):
        filename = str(row['Name'])
        raw_label = str(row['Label'])
        clean_label = raw_label.replace(" ", "").replace("-", "").replace(".", "").upper()
        
        print(f"[{row_num}/{stats['total']}] Processing {filename} (Expected: {clean_label})")
        
        img_path = DATASET_DIR / filename
        if not img_path.exists():
            print(f"  -> Skipped: File missing.")
            stats["skipped"] += 1
            continue
            
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  -> Skipped: Failed to load image.")
            stats["skipped"] += 1
            continue
            
        corrected_plate = correct_perspective(image)
        
        # Multiple Threshold Pipelines Strategy
        success_chars, success_boxes = None, None
        success_vis_img = None
        used_pipeline = None
        
        for pipe in PIPELINES:
            chars, vis_img, boxes = segment_characters(corrected_plate, thresh_method=pipe)
            
            if len(chars) == len(clean_label):
                success_chars, success_vis_img, success_boxes = chars, vis_img, boxes
                used_pipeline = pipe
                break
            else:
                reason = "Count mismatch"
                if len(chars) == 0: reason = "Empty segmentation"
                elif len(chars) > len(clean_label): reason = "Oversplitting / Noise detected"
                elif len(chars) < len(clean_label): reason = "Undersegmentation / Merged characters"
                
                print(f"    - {pipe}: Failed ({reason}. Detected {len(chars)} vs {len(clean_label)})")
                
        # If all pipelines failed
        if success_chars is None:
            print(f"  -> Skipped: No pipeline could extract exactly {len(clean_label)} valid characters.")
            stats["skipped"] += 1
            continue
            
        assert used_pipeline is not None
        assert success_boxes is not None
        print(f"    - Success using {used_pipeline.upper()} pipeline.")

        # Sort based on newly updated robust row clustering
        sorted_boxes = sort_characters(success_boxes)
        ordered_chars = []
        for s_box in sorted_boxes:
            for o_box, char_img in zip(success_boxes, success_chars):
                if s_box == o_box:
                    ordered_chars.append(char_img)
                    break

        if PREVIEW:
            cv2.imshow("Original Plate", corrected_plate)
            # show the visualization from the successful pipeline
            if success_vis_img is not None:
                cv2.imshow(f"Segmented ({used_pipeline})", success_vis_img)
            key = cv2.waitKey(0) & 0xFF
            cv2.destroyAllWindows()
            if key == 27: break
            elif key in [ord('n'), ord('N')]:
                stats["skipped"] += 1
                continue

        # Normalizing and Saving characters
        for char_img, true_char in zip(ordered_chars, clean_label):
            norm_char = normalize_character(char_img)
            
            class_counters[true_char] += 1
            out_filepath = OUTPUT_DIR / true_char / f"{class_counters[true_char]:06d}.png"
            cv2.imwrite(str(out_filepath), norm_char)
            stats["saved_chars"] += 1
            
        stats["success"] += 1

    # Print final summary
    print("\n" + "="*40)
    print("DATASET GENERATION COMPLETE")
    print("="*40)
    print(f"Total images : {stats['total']}")
    print(f"Successful   : {stats['success']}")
    print(f"Skipped      : {stats['skipped']}")
    print(f"Chars Saved  : {stats['saved_chars']}\n")
    print("="*40)

if __name__ == "__main__":
    generate_dataset()