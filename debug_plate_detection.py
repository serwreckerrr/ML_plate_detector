"""
debug_plate_detection.py

Standalone debug tool: runs preprocess() + find_plate_debug() on a single
image and saves an annotated visualization showing every contour that
cv2.findContours found, color-coded by which filter it passed or failed.

Also prints per-contour numbers (area, aspect ratio, fill ratio) to the
terminal so you can see exactly why an obvious plate isn't being detected
(and tune the thresholds if needed).

Usage:
    python debug_plate_detection.py                # uses test/image.png by default
    python debug_plate_detection.py path/to/other.jpg
"""

import sys
from pathlib import Path

import cv2

from image_utils import preprocess, find_plate_debug, print_candidates_debug

OUTPUT_PATH = "debug_find_plate_result.png"
DEFAULT_IMAGE_PATH = "test/10.jpg"
# DEFAULT_IMAGE_PATH = "test/car_180.jpg"


def main():
    image_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(DEFAULT_IMAGE_PATH)
    if not image_path.exists():
        print(f"Error: '{image_path}' does not exist.")
        sys.exit(1)

    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Error: could not read '{image_path}'.")
        sys.exit(1)

    print(f"Loaded '{image_path.name}' ({image.shape[1]}x{image.shape[0]})")

    # Run the same preprocessing the real pipeline uses
    gray, clahe, binary, intermediates = preprocess(image)

    # Also show the binary mask itself, since a bad binary is the #1 reason
    # find_plate finds nothing or the wrong contours.
    cv2.imwrite("debug_find_plate_binary.png", binary)
    print("Saved binary mask to debug_find_plate_binary.png "
          "(check this first if you see 0 contours or the plate isn't a clean blob)")

    # In bảng điểm chi tiết (score, ratio, solidity, ar_score, child/char count...)
    # của từng candidate top-down đã qua vòng lọc hình học, sắp theo score giảm dần.
    print("\n" + "=" * 50)
    print("BẢNG ĐIỂM CHI TIẾT CÁC CANDIDATE (_run_topdown_detection)")
    print("=" * 50)
    print_candidates_debug(image)

    result, vis = find_plate_debug(image, binary)

    cv2.imwrite(OUTPUT_PATH, vis)
    print(f"\nSaved annotated contour visualization to {OUTPUT_PATH}")
    print("Legend: RED=failed area | ORANGE=failed aspect ratio | "
          "YELLOW=failed fill ratio | GREEN=valid candidate | THICK GREEN=winner")

    if result is None:
        print("\nNo plate detected. Open debug_find_plate_binary.png first:")
        print(" - If the plate region is NOT a clean white blob there, the issue is")
        print("   in preprocess() (thresholding/CLAHE), not find_plate().")
        print(" - If it IS a clean blob but still rejected, check the per-contour")
        print("   printout above and compare against area_range/aspect_range/min_fill_ratio.")


if __name__ == "__main__":
    main()