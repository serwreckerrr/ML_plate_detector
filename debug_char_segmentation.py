"""
debug_char_segmentation.py

Debug tool cho toàn bộ pipeline tách/nhận diện ký tự trong image_utils.py,
in ra ảnh riêng cho TỪNG bước như trong bảng:

  Bước 1  Enhancement          -> debug_step1_enhanced.png
  Bước 2  Dynamic Binarization -> debug_step2_binXX_<method>.png (5 ảnh, 1/config)
  Bước 3  Blob Extraction      -> debug_step3_blobsXX_<method>.png (đỏ = mọi blob,
                                   xanh = blob sống sót sau lọc hình học)
  Bước 4  Quality Scoring      -> bảng điểm in ra console + debug_step4_scores.txt
                                   (đồng thời annotate điểm lên từng ảnh bước 3)
  Bước 5  Row Sorting          -> debug_step5_row_sorting.png (đánh số theo K-Means)
  Bước 6  Normalization        -> debug_step6_normalized.png (dải ảnh 32x32 đưa vào SVM)

Ngoài ra vẫn giữ lại các ảnh tổng quan cũ:
  debug_char_seg_plate.png    - ảnh biển số đã cắt/warp
  debug_char_seg_boxes.png    - box của bộ ký tự tốt nhất (do segment_characters trả về)
  debug_char_seg_sorted.png   - box đã sắp xếp (giống bước 5, để tương thích ngược)
  debug_char_seg_normalized.png - giống bước 6, để tương thích ngược

Usage:
    python debug_char_segmentation.py                # dùng test/3.jpg mặc định
    python debug_char_segmentation.py path/to/other.jpg
"""

import sys
from pathlib import Path

import cv2
import numpy as np

from image_utils import (
    find_plate,
    correct_perspective,
    segment_characters,
    sort_characters,
    normalize_character,
    apply_threshold,
    apply_morphology,
    score_segmentation,
    _single_segment_attempt,
)

DEFAULT_IMAGE_PATH = "test/6.jpg"
#DEFAULT_IMAGE_PATH = "test/b.png"

# Cùng danh sách cấu hình được dùng bên trong segment_characters() ở image_utils.py.
# Nếu bạn đổi search_space trong image_utils.py thì nhớ đổi luôn ở đây để debug
# đúng những gì pipeline thật sự chạy.
SEARCH_SPACE = [
    {"method": "adaptive_gaussian", "block": 19, "c": 5, "morph": "closing_opening"},
    {"method": "adaptive_gaussian", "block": 15, "c": 3, "morph": "closing_opening"},
    {"method": "otsu", "block": 0, "c": 0, "morph": "closing_opening"},
    {"method": "adaptive_mean", "block": 19, "c": 5, "morph": "closing_opening"},
    {"method": "adaptive_gaussian", "block": 23, "c": 7, "morph": "none"},
]


def config_tag(idx: int, config: dict) -> str:
    """Tên file ngắn gọn, duy nhất cho từng cấu hình grid-search."""
    return f"{idx}_{config['method']}_b{config['block']}_c{config['c']}_{config['morph']}"


def build_sorted_vis(plate: np.ndarray, sorted_boxes) -> np.ndarray:
    """Vẽ box theo thứ tự đã sort, có đánh số."""
    vis = plate.copy()
    for idx, (x, y, w, h) in enumerate(sorted_boxes):
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            vis, str(idx), (x, max(0, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA
        )
    return vis


def build_normalized_strip(normalized_chars) -> np.ndarray:
    """Ghép tất cả ảnh ký tự 32x32 đã normalize thành 1 dải ngang."""
    if not normalized_chars:
        return np.zeros((32, 32), dtype=np.uint8)

    sep = np.full((32, 2), 128, dtype=np.uint8)
    parts = []
    for i, c in enumerate(normalized_chars):
        if i > 0:
            parts.append(sep)
        parts.append(c)
    return np.hstack(parts)


def draw_blob_extraction(processed_bin: np.ndarray, kept_boxes) -> np.ndarray:
    """
    Bước 3 (Blob Extraction): chạy lại connectedComponentsWithStats trên ảnh nhị
    phân đã morphology, vẽ TẤT CẢ blob tìm được (đỏ) và tô lại các blob sống sót
    sau bộ lọc hình học + extent/solidity (xanh lá) để so sánh trực quan.
    """
    vis = cv2.cvtColor(processed_bin, cv2.COLOR_GRAY2BGR)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(processed_bin, connectivity=8)

    kept_set = set(kept_boxes)
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        color = (0, 255, 0) if (x, y, w, h) in kept_set else (0, 0, 255)
        thickness = 2 if (x, y, w, h) in kept_set else 1
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, thickness)

    return vis


def annotate_score(image: np.ndarray, text: str) -> np.ndarray:
    """Ghi điểm số lên góc trên-trái của ảnh (dùng cho bước 4)."""
    vis = image.copy()
    cv2.putText(vis, text, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(vis, text, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return vis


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

    # 0. Tìm biển số (bước tiền đề, không nằm trong bảng 6 bước nhưng cần để có input)
    plate_info = find_plate(image)
    if plate_info is None:
        print("No plate detected — nothing to segment. "
              "Run debug_plate_detection.py first to debug that step.")
        sys.exit(1)

    cropped_plate, contour, bbox = plate_info
    corrected_plate = correct_perspective(cropped_plate)
    cv2.imwrite("debug_char_seg_plate.png", corrected_plate)
    print("Saved cropped/warped plate to debug_char_seg_plate.png")

    plate_h, plate_w = corrected_plate.shape[:2]
    gray = cv2.cvtColor(corrected_plate, cv2.COLOR_BGR2GRAY) if len(corrected_plate.shape) == 3 else corrected_plate.copy()

    # ------------------------------------------------------------------
    # Bước 1: Enhancement (Grayscale + CLAHE)
    # ------------------------------------------------------------------
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    cv2.imwrite("debug_step1_enhanced.png", enhanced)
    print("\n[Bước 1] Enhancement -> debug_step1_enhanced.png")

    # ------------------------------------------------------------------
    # Bước 2-4: Dynamic Binarization + Blob Extraction + Quality Scoring
    # Chạy đúng grid-search mà segment_characters() dùng bên trong, nhưng ở đây
    # ta lưu lại ảnh trung gian của TỪNG cấu hình thay vì chỉ giữ cấu hình tốt nhất.
    # ------------------------------------------------------------------
    print("\n[Bước 2] Dynamic Binarization (Grid Search) -> debug_step2_bin_*.png")
    print("[Bước 3] Blob Extraction -> debug_step3_blobs_*.png (đỏ=mọi blob, xanh=giữ lại)")
    print("[Bước 4] Quality Scoring:")
    header = f"  {'#':>2}  {'method':<18}{'block':>6}{'c':>4}{'morph':<16}{'#chars':>7}{'score':>8}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    score_lines = [header]
    results = []  # (score, chars, boxes, processed_bin, tag, config)

    for idx, config in enumerate(SEARCH_SPACE):
        tag = config_tag(idx, config)

        # Bước 2: ảnh nhị phân sau threshold + morphology (đúng như trong image_utils.py)
        binary = apply_threshold(enhanced, config["method"], config["block"], config["c"])
        processed_bin = apply_morphology(binary, mode=config["morph"])
        cv2.imwrite(f"debug_step2_bin_{tag}.png", processed_bin)

        # Bước 2+3+4 thật sự (gọi lại đúng hàm nội bộ để số liệu khớp 100% với pipeline)
        chars, boxes, processed_bin_check = _single_segment_attempt(
            enhanced, (plate_h, plate_w),
            config["method"], config["block"], config["c"], config["morph"]
        )
        score = score_segmentation(chars, boxes, (plate_h, plate_w))
        results.append((score, chars, boxes, processed_bin_check, tag, config))

        # Bước 3: vẽ mọi blob (đỏ) vs blob giữ lại sau lọc (xanh)
        blob_vis = draw_blob_extraction(processed_bin_check, boxes)
        # Bước 4: annotate điểm số lên góc ảnh để dễ so sánh trực quan
        blob_vis = annotate_score(blob_vis, f"score={score:.3f}  kept={len(boxes)}")
        cv2.imwrite(f"debug_step3_blobs_{tag}.png", blob_vis)

        line = (f"  {idx:>2}  {config['method']:<18}{config['block']:>6}{config['c']:>4}"
                f"{config['morph']:<16}{len(boxes):>7}{score:>8.3f}")
        print(line)
        score_lines.append(line)

    # Chọn cấu hình tốt nhất, giống hệt logic trong segment_characters()
    best_score, best_chars, best_boxes, best_bin, best_tag, best_config = max(results, key=lambda r: r[0])
    winner_line = f"\n  => Cấu hình tốt nhất: '{best_tag}' (score={best_score:.3f}, {len(best_boxes)} ký tự)"
    print(winner_line)
    score_lines.append(winner_line)

    Path("debug_step4_scores.txt").write_text("\n".join(score_lines), encoding="utf-8")
    print("  Saved score table to debug_step4_scores.txt")

    # Kiểm tra chéo: kết quả này phải khớp với những gì segment_characters() trả về
    chars_via_public_api, segmented_vis, boxes_via_public_api = segment_characters(corrected_plate)
    cv2.imwrite("debug_char_seg_boxes.png", segmented_vis)
    print(f"\nSaved segmentation boxes (best config, via public API) to debug_char_seg_boxes.png "
          f"({len(boxes_via_public_api)} character(s) kept)")

    if boxes_via_public_api != best_boxes:
        print("  [!] Cảnh báo: kết quả grid-search local khác với segment_characters(). "
              "Kiểm tra lại SEARCH_SPACE ở đầu file này có khớp với image_utils.py không.")

    if not chars_via_public_api:
        print("\nNo characters survived segmentation. Check debug_step2_bin_*.png và "
              "debug_step3_blobs_*.png để xem blob bị mất ở bước nào:")
        print(" - Nếu debug_step1_enhanced.png đã mờ/nhiễu -> vấn đề ở CLAHE hoặc ảnh biển số gốc.")
        print(" - Nếu debug_step2_bin_*.png không tách được nét chữ -> chỉnh threshold/morphology.")
        print(" - Nếu debug_step3_blobs_*.png có nhiều box đỏ nhưng ít/không box xanh -> các")
        print("   ngưỡng area/height/width/aspect/extent/solidity trong _single_segment_attempt()")
        print("   đang quá chặt so với blob thực tế.")
        return

    # ------------------------------------------------------------------
    # Bước 5: Row Sorting (K-Means K=2 + sort theo X)
    # ------------------------------------------------------------------
    sorted_boxes = sort_characters(boxes_via_public_api)
    char_data = list(zip(boxes_via_public_api, chars_via_public_api))

    ordered_chars = []
    for s_box in sorted_boxes:
        for o_box, char_img in char_data:
            if s_box == o_box:
                ordered_chars.append(char_img)
                break

    sorted_vis = build_sorted_vis(corrected_plate, sorted_boxes)
    cv2.imwrite("debug_step5_row_sorting.png", sorted_vis)
    cv2.imwrite("debug_char_seg_sorted.png", sorted_vis)  # tương thích ngược
    print("\n[Bước 5] Row Sorting -> debug_step5_row_sorting.png "
          "(kiểm tra việc tách dòng và thứ tự đọc trái->phải)")

    # ------------------------------------------------------------------
    # Bước 6: Normalization (resize giữ tỷ lệ, đệm về 32x32)
    # ------------------------------------------------------------------
    normalized_chars = [normalize_character(c) for c in ordered_chars]
    strip = build_normalized_strip(normalized_chars)
    cv2.imwrite("debug_step6_normalized.png", strip)
    cv2.imwrite("debug_char_seg_normalized.png", strip)  # tương thích ngược
    print("[Bước 6] Normalization -> debug_step6_normalized.png "
          "(chính xác những gì được đưa vào HOG/SVM)")

    # ------------------------------------------------------------------
    # In bảng chi tiết từng ký tự theo thứ tự đọc
    # ------------------------------------------------------------------
    print("\n--- Character boxes (in sorted/reading order) ---")
    print(f"{'#':>3}  {'x':>5} {'y':>5} {'w':>5} {'h':>5}  {'aspect(w/h)':>12}")
    for idx, (x, y, w, h) in enumerate(sorted_boxes):
        aspect = w / float(h) if h > 0 else 0
        print(f"{idx:>3}  {x:>5} {y:>5} {w:>5} {h:>5}  {aspect:>12.3f}")


if __name__ == "__main__":
    main()


# """
# debug_char_segmentation.py

# Standalone debug tool for the character-segmentation step.
# Runs the full pipeline up through find_plate() -> segment_characters(),
# then saves:

#   1. debug_char_seg_plate.png   - the cropped/warped plate that was fed
#                                    into segment_characters()
#   2. debug_char_seg_boxes.png   - the plate with green boxes drawn around
#                                    every character segment_characters()
#                                    kept (this is the vis_image that
#                                    segment_characters() already builds
#                                    internally, but main.py never saves it)
#   3. debug_char_seg_sorted.png  - same boxes, but numbered in the order
#                                    sort_characters() puts them in (so you
#                                    can check row-splitting / left-to-right
#                                    ordering)
#   4. debug_char_seg_normalized.png - a strip of every character AFTER
#                                    normalize_character() (i.e. exactly
#                                    what gets fed into HOG/SVM), in sorted
#                                    order

# It also prints, per character box, the (x, y, w, h) and aspect ratio, so
# you can see if characters are being merged, split, or dropped.

# Usage:
#     python debug_char_segmentation.py                # uses test/image.png by default
#     python debug_char_segmentation.py path/to/other.jpg
# """

# import sys
# from pathlib import Path

# import cv2
# import numpy as np

# from image_utils import (
#     find_plate,
#     correct_perspective,
#     segment_characters,
#     sort_characters,
#     normalize_character,
# )

# #DEFAULT_IMAGE_PATH = "test/car_181.jpg"
# DEFAULT_IMAGE_PATH = "test/3.jpg"


# def build_sorted_vis(plate: np.ndarray, sorted_boxes) -> np.ndarray:
#     """Draws boxes in sorted order with an index label on each one."""
#     vis = plate.copy()
#     for idx, (x, y, w, h) in enumerate(sorted_boxes):
#         cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
#         cv2.putText(
#             vis, str(idx), (x, max(0, y - 5)),
#             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA
#         )
#     return vis


# def build_normalized_strip(normalized_chars) -> np.ndarray:
#     """Stacks all normalized (32x32) character crops horizontally, with
#     a thin separator between each, so you can eyeball what actually gets
#     passed to the SVM."""
#     if not normalized_chars:
#         return np.zeros((32, 32), dtype=np.uint8)

#     sep = np.full((32, 2), 128, dtype=np.uint8)
#     parts = []
#     for i, c in enumerate(normalized_chars):
#         if i > 0:
#             parts.append(sep)
#         parts.append(c)
#     return np.hstack(parts)


# def main():
#     image_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(DEFAULT_IMAGE_PATH)
#     if not image_path.exists():
#         print(f"Error: '{image_path}' does not exist.")
#         sys.exit(1)

#     image = cv2.imread(str(image_path))
#     if image is None:
#         print(f"Error: could not read '{image_path}'.")
#         sys.exit(1)

#     print(f"Loaded '{image_path.name}' ({image.shape[1]}x{image.shape[0]})")

#     # 1. Locate the plate (same as main.py)
#     plate_info = find_plate(image)
#     if plate_info is None:
#         print("No plate detected — nothing to segment. "
#               "Run debug_plate_detection.py first to debug that step.")
#         sys.exit(1)

#     cropped_plate, contour, bbox = plate_info
#     corrected_plate = correct_perspective(cropped_plate)
#     cv2.imwrite("debug_char_seg_plate.png", corrected_plate)
#     print("Saved cropped/warped plate to debug_char_seg_plate.png")

#     # 2. Segment characters
#     chars, segmented_vis, boxes = segment_characters(corrected_plate)
#     cv2.imwrite("debug_char_seg_boxes.png", segmented_vis)
#     print(f"Saved segmentation boxes to debug_char_seg_boxes.png "
#           f"({len(boxes)} character(s) kept)")

#     if not chars:
#         print("\nNo characters survived segmentation. Check "
#               "debug_char_seg_plate.png first:")
#         print(" - If the plate crop itself looks wrong/skewed, the issue is")
#         print("   upstream in find_plate()/correct_perspective(), not segmentation.")
#         print(" - If the crop looks fine, the thresholds inside "
#               "_single_segment_attempt() (area/height/width/aspect/extent/solidity)")
#         print("   are likely too strict for this plate.")
#         return

#     # 3. Sort characters into reading order (same logic as main.py)
#     sorted_boxes = sort_characters(boxes)
#     char_data = list(zip(boxes, chars))

#     ordered_chars = []
#     for s_box in sorted_boxes:
#         for o_box, char_img in char_data:
#             if s_box == o_box:
#                 ordered_chars.append(char_img)
#                 break

#     sorted_vis = build_sorted_vis(corrected_plate, sorted_boxes)
#     cv2.imwrite("debug_char_seg_sorted.png", sorted_vis)
#     print("Saved numbered/sorted boxes to debug_char_seg_sorted.png "
#           "(check this to verify row-splitting and left-to-right order)")

#     # 4. Normalize (exactly what the SVM sees) and save as one strip
#     normalized_chars = [normalize_character(c) for c in ordered_chars]
#     strip = build_normalized_strip(normalized_chars)
#     cv2.imwrite("debug_char_seg_normalized.png", strip)
#     print("Saved normalized 32x32 character strip to debug_char_seg_normalized.png "
#           "(this is exactly what gets fed into HOG/SVM)")

#     # 5. Print per-character numbers
#     print("\n--- Character boxes (in sorted/reading order) ---")
#     print(f"{'#':>3}  {'x':>5} {'y':>5} {'w':>5} {'h':>5}  {'aspect(w/h)':>12}")
#     for idx, (x, y, w, h) in enumerate(sorted_boxes):
#         aspect = w / float(h) if h > 0 else 0
#         print(f"{idx:>3}  {x:>5} {y:>5} {w:>5} {h:>5}  {aspect:>12.3f}")


# if __name__ == "__main__":
#     main()