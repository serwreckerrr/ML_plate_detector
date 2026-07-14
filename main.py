"""
main.py

Main execution entry point for the Vietnamese License Plate OCR system.
Connects image processing, feature extraction/SVM prediction, and 
plate validation rules into a single pipeline.
"""

import sys
import argparse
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
    visualize_steps
)
from features import load_model, predict_batch
from plate_rules import decode_plate

# ============================================================================
# CONFIGURATION CONSTANTS
# ============================================================================

DEFAULT_MODEL_PATH = "models/svm.pkl"
DEFAULT_OUTPUT_FOLDER = "results"
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# ============================================================================
# DRAWING UTILITY
# ============================================================================

def draw_prediction(image: np.ndarray, bbox: Tuple[int, int, int, int], 
                    plate_text: str, confidence: float, is_valid: bool) -> np.ndarray:
    """
    Draws the bounding box, predicted plate text, and confidence score on the original image.
    
    Args:
        image (np.ndarray): The original BGR image.
        bbox (Tuple): Bounding box of the plate (x, y, w, h).
        plate_text (str): The formatted plate text.
        confidence (float): Confidence score (0.0 to 1.0).
        is_valid (bool): Whether the plate conforms to formatting rules.
        
    Returns:
        np.ndarray: Annotated BGR image.
    """
    annotated = image.copy()
    x, y, w, h = bbox
    
    # Color coding: Green if valid format, Red if invalid
    box_color = (0, 255, 0) if is_valid else (0, 0, 255)
    
    # Draw bounding box
    cv2.rectangle(annotated, (x, y), (x + w, y + h), box_color, 3)
    
    # Prepare text overlay
    text = f"{plate_text} ({confidence * 100:.1f}%)"
    
    # Draw text background for readability
    (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.rectangle(annotated, (x, y - text_height - 10), (x + text_width, y), box_color, -1)
    
    # Draw text
    cv2.putText(annotated, text, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 
                0.8, (255, 255, 255), 2, cv2.LINE_AA)
                
    return annotated

# ============================================================================
# CORE PIPELINE
# ============================================================================

def process_image(image_path: Path, model: Any, debug: bool = False) -> Optional[Tuple[str, float, np.ndarray, bool]]:
    """
    Executes the complete OCR pipeline on a single image.
    
    Pipeline: Load -> Preprocess -> Locate -> Perspective Correct -> 
              Segment -> Normalize -> HOG/SVM Predict -> Rule Correct -> Draw
              
    Args:
        image_path (Path): Path to the input image.
        model (Any): Loaded scikit-learn SVM model.
        debug (bool): If True, shows intermediate pipeline steps.
        
    Returns:
        Optional[Tuple]: (formatted_plate, confidence, annotated_image, is_valid) or None if fails.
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
    
    # 9. Output Formatting and Annotation
    annotated_image = draw_prediction(image, bbox, formatted_plate, score, is_valid)
    
    if debug:
        visualize_steps(intermediates, cropped_plate, corrected_plate, segmented_vis)
        
    return formatted_plate, score, annotated_image, is_valid

# ============================================================================
# BATCH PROCESSING
# ============================================================================

def process_folder(folder_path: Path, model: Any, output_dir: Path, save_results: bool, debug: bool) -> None:
    """
    Iterates through a folder and processes every supported image.
    
    Args:
        folder_path (Path): Directory containing images.
        model (Any): Loaded scikit-learn SVM model.
        output_dir (Path): Where to save annotated images.
        save_results (bool): Whether to save the output images.
        debug (bool): Whether to show debug visualizations.
    """
    if not folder_path.exists() or not folder_path.is_dir():
        print(f"Error: Directory '{folder_path}' does not exist.")
        return
        
    if save_results:
        output_dir.mkdir(parents=True, exist_ok=True)
        
    valid_files = [f for f in folder_path.iterdir() if f.suffix.lower() in SUPPORTED_EXTENSIONS]
    
    if not valid_files:
        print(f"No supported images found in '{folder_path}'.")
        return
        
    for img_file in valid_files:
        result = process_image(img_file, model, debug=debug)
        
        if result:
            plate_text, conf, annotated_img, is_valid = result
            
            # Print console output
            print("==================================")
            print(f"Image:\n{img_file.name}")
            print(f"Plate:\n{plate_text}")
            print(f"Confidence:\n{conf*100:.1f}%")
            print(f"Status:\n{'VALID' if is_valid else 'INVALID'}")
            print("==================================")
            
            if save_results:
                out_path = output_dir / f"result_{img_file.name}"
                cv2.imwrite(str(out_path), annotated_img)
                print(f"Saved annotated image to: {out_path}\n")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Vietnamese License Plate OCR System")
    parser.add_argument("mode", choices=["image", "folder"], help="Process a single image or a folder.")
    parser.add_argument("path", type=str, help="Path to the image or folder.")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_PATH, help="Path to trained SVM model (.pkl).")
    parser.add_argument("--save", action="store_true", help="Save annotated images to output folder.")
    parser.add_argument("--debug", action="store_true", help="Show intermediate pipeline steps.")
    
    args = parser.parse_args()
    
    target_path = Path(args.path)
    model_path = Path(args.model)
    output_dir = Path(DEFAULT_OUTPUT_FOLDER)
    
    # 1. Load SVM Model (Loaded once for efficiency)
    print(f"Loading SVM model from '{model_path}'...")
    if not model_path.exists():
        print(f"Error: Model not found at '{model_path}'. Please train the model first.")
        sys.exit(1)
        
    try:
        model = load_model(str(model_path))
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
        
    # 2. Route Execution based on mode
    if args.mode == "image":
        if not target_path.exists() or not target_path.is_file():
            print(f"Error: Image file '{target_path}' does not exist.")
            sys.exit(1)
            
        result = process_image(target_path, model, debug=args.debug)
        if result:
            plate_text, conf, annotated_img, is_valid = result
            print("==================================")
            print(f"Image:\n{target_path.name}")
            print(f"Plate:\n{plate_text}")
            print(f"Confidence:\n{conf*100:.1f}%")
            print(f"Status:\n{'VALID' if is_valid else 'INVALID'}")
            print("==================================")
            
            if args.save:
                output_dir.mkdir(parents=True, exist_ok=True)
                out_path = output_dir / f"result_{target_path.name}"
                cv2.imwrite(str(out_path), annotated_img)
                print(f"Saved annotated image to: {out_path}")
                
            # Always show the final result for single images if not headless
            cv2.imshow("Final Result", annotated_img)
            print("Press any key to close...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
    elif args.mode == "folder":
        process_folder(target_path, model, output_dir, args.save, args.debug)

if __name__ == "__main__":
    main()