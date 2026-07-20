"""
main.py

Simplified execution entry point for the Vietnamese License Plate OCR system.
Reads every supported image from the local `test/` folder, runs the full
pipeline (detect -> segment -> classify -> decode), and prints the result
for each image straight to the terminal. No windows, no file output.
"""

import sys
from pathlib import Path
from typing import Optional, Tuple, Any

import cv2
import numpy as np

# Import custom OCR pipeline modules
from image_utils import (
    preprocess,
    find_plate,
    correct_perspective,
    segment_characters,
    sort_characters,
    normalize_character,
)
from features_svm import load_model, predict_batch
from plate_rules import decode_plate

# ============================================================================
# CONFIGURATION CONSTANTS
# ============================================================================

MODEL_PATH = "models/svm.pkl"
TEST_FOLDER = "test"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# ============================================================================
# CORE PIPELINE
# ============================================================================

def process_image(image_path: Path, model: Any) -> Optional[Tuple[str, float, bool]]:
    """
    Executes the complete OCR pipeline on a single image.

    Pipeline: Load -> Preprocess -> Locate -> Perspective Correct ->
              Segment -> Normalize -> HOG/SVM Predict -> Rule Correct

    Args:
        image_path (Path): Path to the input image.
        model (Any): Loaded scikit-learn SVM model.

    Returns:
        Optional[Tuple]: (formatted_plate, confidence, is_valid) or None if it fails.
    """
    # 1. Load Image
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Error: Could not read image at '{image_path}'")
        return None

    # 2. Preprocess (Grayscale, CLAHE, Threshold, Morphology)
    gray, clahe, binary, intermediates = preprocess(image)

    # 3. Locate Plate (Contours, Area/Aspect Ratio Filtering)
    plate_info = find_plate(image, binary)
    if plate_info is None:
        print(f"Warning: No valid license plate detected in '{image_path.name}'.")
        return None

    cropped_plate, contour, bbox = plate_info

    # 4. Perspective Correction (MinAreaRect -> WarpPerspective)
    corrected_plate = correct_perspective(cropped_plate)

    # 5. Character Segmentation (Connected Components)
    chars, segmented_vis, boxes = segment_characters(corrected_plate)
    if not chars:
        print(f"Warning: No characters found in the detected plate for '{image_path.name}'.")
        return None

    # Order characters according to layout (1-row vs 2-row)
    sorted_boxes = sort_characters(boxes)
    char_data = list(zip(boxes, chars))

    ordered_chars = []
    for s_box in sorted_boxes:
        for o_box, char_img in char_data:
            if s_box == o_box:
                ordered_chars.append(char_img)
                break

    # 6. Normalize Characters (Resize to 32x32, add padding)
    normalized_chars = [normalize_character(c) for c in ordered_chars]

    # 7. Machine Learning Prediction (HOG Feature Extraction + SVM)
    predictions_raw = predict_batch(model, normalized_chars)
    pred_chars = [p[0] for p in predictions_raw]
    pred_confs = [p[1] for p in predictions_raw]

    # 8. Vietnamese Plate Rule Correction (Validation, Cleaning, Correction)
    formatted_plate, is_valid, score, category = decode_plate(pred_chars, pred_confs)

    return formatted_plate, score, is_valid

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    model_path = Path(MODEL_PATH)
    test_folder = Path(TEST_FOLDER)

    # 1. Load SVM Model
    print(f"Loading SVM model from '{model_path}'...")
    if not model_path.exists():
        print(f"Error: Model not found at '{model_path}'. Please train the model first.")
        sys.exit(1)

    try:
        model = load_model(str(model_path))
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

    # 2. Validate test folder
    if not test_folder.exists() or not test_folder.is_dir():
        print(f"Error: Test folder '{test_folder}' does not exist.")
        sys.exit(1)

    valid_files = sorted(
        f for f in test_folder.iterdir() if f.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not valid_files:
        print(f"No supported images found in '{test_folder}'.")
        sys.exit(1)

    print(f"Found {len(valid_files)} image(s) in '{test_folder}'.\n")

    # 3. Process every image and print results
    for img_file in valid_files:
        result = process_image(img_file, model)

        print("==================================")
        print(f"Image:\n{img_file.name}")
        if result:
            plate_text, conf, is_valid = result
            print(f"Plate:\n{plate_text}")
            print(f"Confidence:\n{conf*100:.1f}%")
            print(f"Status:\n{'VALID' if is_valid else 'INVALID'}")
        else:
            print("Plate:\nNOT DETECTED")
        print("==================================\n")

if __name__ == "__main__":
    main()