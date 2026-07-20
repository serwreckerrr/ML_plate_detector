"""
plate_rules.py

Rule-based module for validating and correcting OCR predictions
for Vietnamese license plates.

Phần lớn module vẫn thuần string-based (không cần ảnh). Riêng nhóm hàm
TOPOLOGY RULES ở cuối file có dùng cv2/numpy trên ảnh ký tự 32x32 đã
normalize (chữ trắng trên nền đen) để "bắt lỗi" SVM cho các cặp ký tự
dễ nhầm về hình dạng (B/H, C/G, A/H/R) mà rule string thuần không phân
biệt được vì cả 2 bên đều là chữ cái hợp lệ.
"""

from typing import List, Tuple, Dict, Optional

import cv2
import numpy as np

# ============================================================================
# CONSTANTS & SUBSTITUTION DICTIONARIES
# ============================================================================

MIN_PLATE_LENGTH = 7  # e.g., 51M1234 (old style car)
MAX_PLATE_LENGTH = 9  # e.g., 59T112345 (new style motorcycle)

# Chuẩn chữ cái biển số dân sự VN (Loại bỏ hoàn toàn I, J, O, Q, W để tránh nhiễu)
VALID_LETTERS = set("ABCDEFGHKLMNPRSTUVXYZ")
VALID_DIGITS = set("0123456789")

# Sửa lỗi ký tự số bị nhận nhầm thành chữ ở vị trí bắt buộc là CHỮ
DIGIT_TO_LETTER: Dict[str, str] = {
    "0": "D",
    "1": "L",
    "2": "Z",
    "5": "S",
    "6": "G",
    "8": "B",
}

# Sửa lỗi chữ bị nhận nhầm thành số ở vị trí bắt buộc là SỐ
LETTER_TO_DIGIT: Dict[str, str] = {
    "O": "0",
    "D": "0",
    "Q": "0",
    "I": "1",
    "T": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "F": "7",
    "B": "8",
}

CONFIDENCE_THRESHOLD = 0.95


# ============================================================================
# FUNCTIONS
# ============================================================================

def clean_prediction(predictions: List[str]) -> List[str]:
    """Loại bỏ ký tự nhiễu như khoảng trắng, dấu chấm, dấu gạch ngang."""
    cleaned = []
    for char in predictions:
        char = char.strip().upper()
        if char.isalnum():
            cleaned.append(char)
    return cleaned


def correct_prediction(predictions: List[str], confidences: List[float]) -> List[str]:
    """Sửa lỗi ký tự thông minh dựa trên cấu trúc hình học động của biển số VN."""
    corrected = []
    total_len = len(predictions)
    
    # Không còn chấp nhận biển đặc biệt 2 chữ cái đầu (NN, NG, LD...),
    # nên luôn coi index 3 là số đối với biển 8 ký tự.
    is_double_letter_prefix = False
            
    for i, (char, conf) in enumerate(zip(predictions, confidences)):
        char = char.strip().upper()
        
        # Định hình cấu trúc kỳ vọng tại từng vị trí index
        expected_type = "any"
        if i in [0, 1]:
            expected_type = "digit"     # Mã tỉnh luôn là số
        elif i == 2:
            expected_type = "letter"    # Ký tự seri bắt đầu bằng chữ
        elif total_len == 7:
            if i >= 3: expected_type = "digit"
        elif total_len == 8:
            if is_double_letter_prefix:
                if i == 3: expected_type = "letter"
                elif i >= 4: expected_type = "digit"
            else:
                if i >= 3: expected_type = "digit"  # Khắc phục lỗi bỏ sót index 3 của biển 5 số
        elif total_len == 9:
            if i >= 3: expected_type = "digit"      # Biển xe máy 5 số (e.g. 59-G1 123.45)

        # Tiến hành ép kiểu và sửa lỗi cục bộ
        if expected_type == "digit" and char not in VALID_DIGITS:
            if char in LETTER_TO_DIGIT:
                char = LETTER_TO_DIGIT[char]
            elif char in ["W", "J"]:
                char = "4"  # Nhiễu nét đứt thường gặp của số 4
                
        elif expected_type == "letter":
            # Nếu vị trí này bị biến thành số, trả về chữ tương thích
            if char in VALID_DIGITS and char in DIGIT_TO_LETTER:
                char = DIGIT_TO_LETTER[char]
            
            # Xử lý triệt để các ký tự ngoại lai do nhiễu nhị phân (Ví dụ: T thành W hoặc I)
            if char in ["W", "I", "J"]:
                char = "T"
            elif char in ["O", "Q"]:
                char = "D"
                
        corrected.append(char)
        
    return corrected


def validate_plate(plate: str) -> bool:
    """Kiểm định nghiêm ngặt cú pháp cấu trúc biển số xe Việt Nam."""
    total_len = len(plate)
    if not (MIN_PLATE_LENGTH <= total_len <= MAX_PLATE_LENGTH):
        return False
        
    # 2 ký tự đầu bắt buộc phải là số mã tỉnh
    if not (plate[0] in VALID_DIGITS and plate[1] in VALID_DIGITS):
        return False
        
    # Ký tự thứ 3 bắt buộc là chữ cái Seri
    if plate[2] not in VALID_LETTERS:
        return False
        
    # Kiểm tra đuôi theo từng phân loại độ dài chuỗi
    if total_len == 8:
        # Chấp nhận cụm số cuối (từ index 4 trở đi phải là số)
        if not all(c in VALID_DIGITS for c in plate[4:]):
            return False
        # Chỉ chấp nhận biển dân sự thường: index 3 bắt buộc là số.
        # Không còn chấp nhận biển đặc biệt 2 chữ cái đầu (NN, NG, LD...).
        return plate[3] in VALID_DIGITS
    elif total_len == 9:
        # Dạng biển xe máy 5 số: 2 số + 1 chữ + 1 số + 5 số đuôi
        return plate[3] in VALID_DIGITS and all(c in VALID_DIGITS for c in plate[4:])
        
    return True


def format_plate(predictions: List[str]) -> str:
    """Định dạng chuỗi ký tự thô thành chuẩn hiển thị (Ví dụ: 30B-975.71)."""
    plate_str = "".join(predictions)
    
    if len(plate_str) >= 8 and plate_str[-5:].isdigit():
        prefix = plate_str[:-5]
        suffix = plate_str[-5:]
        formatted_suffix = f"{suffix[:3]}{suffix[3:]}"
    else:
        prefix = plate_str[:-4]
        suffix = plate_str[-4:]
        formatted_suffix = suffix
        
    return f"{prefix}{formatted_suffix}"


def plate_confidence(confidences: List[float]) -> Tuple[float, str]:
    """Tính toán độ tự tin trung bình của biển số."""
    if not confidences:
        return 0.0, "Low"
    avg_conf = sum(confidences) / len(confidences)
    
    if avg_conf >= 0.85:
        category = "High"
    elif avg_conf >= 0.65:
        category = "Medium"
    else:
        category = "Low"
    return avg_conf, category


# ============================================================================
# TOPOLOGY RULES (dựa trên hình dạng ảnh ký tự 32x32, chữ trắng/nền đen)
# ============================================================================

def _to_binary_gray(char_img: np.ndarray) -> np.ndarray:
    """Đảm bảo ảnh là grayscale nhị phân 0/255, chữ = trắng, nền = đen."""
    img = char_img
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
    return binary


def _count_holes(char_img: np.ndarray, min_hole_area_ratio: float = 0.01) -> int:
    """
    Đếm số lỗ kín (holes) bên trong nét chữ bằng cv2.findContours(RETR_CCOMP).
    Dùng để phân biệt B (2 lỗ) với H (0 lỗ).

    min_hole_area_ratio: lọc bỏ các "lỗ" quá nhỏ (nhiễu hạt/răng cưa do threshold)
    theo tỉ lệ diện tích so với toàn ảnh.
    """
    binary = _to_binary_gray(char_img)
    total_area = binary.shape[0] * binary.shape[1]
    min_area = total_area * min_hole_area_ratio

    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0

    holes = 0
    for i, h in enumerate(hierarchy[0]):
        parent = h[3]
        # Trong RETR_CCOMP, contour có parent != -1 là 1 lỗ (đường viền trong)
        if parent != -1 and cv2.contourArea(contours[i]) >= min_area:
            holes += 1
    return holes


def _roi_white_ratio(char_img: np.ndarray,
                      x_range: Tuple[float, float] = (0.5, 0.9),
                      y_range: Tuple[float, float] = (0.5, 0.9)) -> float:
    """
    Tỉ lệ pixel trắng trong 1 vùng ROI tương đối của ảnh ký tự.
    Dùng để phát hiện "móc" của chữ G ở góc dưới-phải (C không có móc này).

    LƯU Ý HIỆU CHỈNH: khoảng cách density giữa C và G phụ thuộc nhiều vào độ
    dày nét chữ (ảnh hưởng bởi threshold/morphology ở các bước trước đó), nên
    KHÔNG có 1 ngưỡng cố định nào đúng tuyệt đối cho mọi font/độ dày. Trước khi
    dùng production, nên chạy hàm này trên một tập ảnh ký tự C và G thật (đã
    qua đúng pipeline segment_characters + normalize_character) để đo lại
    khoảng phân bố density thực tế và chọn ngưỡng phù hợp trong
    apply_topology_rules(), thay vì tin tưởng giá trị mặc định.
    """
    binary = _to_binary_gray(char_img)
    h, w = binary.shape[:2]
    x0, x1 = int(w * x_range[0]), int(w * x_range[1])
    y0, y1 = int(h * y_range[0]), int(h * y_range[1])
    roi = binary[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0
    return float(np.count_nonzero(roi > 127)) / roi.size


def _top_spread_ratio(char_img: np.ndarray, top_ratio: float = 0.15) -> float:
    """
    Tỉ lệ bề rộng vùng có pixel trắng ở top_ratio đầu ảnh so với toàn bộ chiều
    rộng. Chữ A nhọn ở đỉnh -> spread nhỏ. Chữ H có 2 đỉnh 2 bên -> spread lớn
    (gần full width).
    """
    binary = _to_binary_gray(char_img)
    h, w = binary.shape[:2]
    top_rows = max(1, int(h * top_ratio))
    top = binary[:top_rows, :]
    cols_with_white = np.any(top > 127, axis=0)
    if not cols_with_white.any():
        return 1.0  # không có gì ở đỉnh -> không đủ tin cậy, coi như spread lớn
    xs = np.where(cols_with_white)[0]
    return float(xs.max() - xs.min() + 1) / w


def _vertical_symmetry(char_img: np.ndarray) -> float:
    """
    Độ đối xứng qua trục dọc chính giữa (1.0 = đối xứng hoàn hảo).
    Chữ A đối xứng cao. Chữ R không đối xứng (khuyết góc dưới-trái).
    """
    binary = _to_binary_gray(char_img)
    h, w = binary.shape[:2]
    half = w // 2
    left = binary[:, :half]
    right = binary[:, w - half:]
    right_flipped = cv2.flip(right, 1)
    diff = np.abs(left.astype(np.int32) - right_flipped.astype(np.int32))
    return 1.0 - (float(np.mean(diff)) / 255.0)


def apply_topology_rules(char: str, char_img: Optional[np.ndarray]) -> str:
    """
    Hậu xử lý hình thái học cho 1 ký tự dựa trên ảnh gốc 32x32 của nó, sửa các
    cặp nhầm lẫn kinh điển của SVM mà rule string thuần (correct_prediction)
    không xử lý được vì cả 2 phía đều là chữ cái hợp lệ (VALID_LETTERS).

    Nếu char_img là None (không có ảnh, ví dụ chỉ chạy rule string cũ) thì trả
    nguyên ký tự, không đổi gì.
    """
    if char_img is None:
        return char

    # --- B <-> H: dựa vào số lỗ kín ---
    if char in ("B", "H"):
        holes = _count_holes(char_img)
        if char == "B" and holes == 0:
            return "H"
        if char == "H" and holes >= 2:
            return "B"

    # --- C <-> G: dựa vào mật độ pixel ở góc dưới-phải (móc của chữ G) ---
    elif char in ("C", "G"):
        density = _roi_white_ratio(char_img)
        if char == "C" and density > 0.30:
            return "G"
        # Chiều ngược lại (G->C khi density thấp) rủi ro cao hơn (móc G có thể
        # bị mất nét do threshold/nhiễu), nên tạm thời không ép để tránh sửa sai.

    # --- A <-> H / R: dựa vào độ lan ở đỉnh + độ đối xứng dọc ---
    elif char in ("A", "H", "R"):
        spread = _top_spread_ratio(char_img)
        symmetry = _vertical_symmetry(char_img)
        if char in ("H", "R") and spread < 0.5 and symmetry > 0.85:
            return "A"

    return char


def clean_prediction_with_images(
    predictions: List[str], char_images: List[np.ndarray]
) -> Tuple[List[str], List[np.ndarray]]:
    """
    Giống clean_prediction() nhưng lọc đồng bộ luôn danh sách ảnh ký tự tương
    ứng, để tránh lệch index giữa predictions và char_images sau khi loại bỏ
    ký tự nhiễu (khoảng trắng, dấu câu...).
    """
    cleaned_chars: List[str] = []
    cleaned_images: List[np.ndarray] = []
    for char, img in zip(predictions, char_images):
        c = char.strip().upper()
        if c.isalnum():
            cleaned_chars.append(c)
            cleaned_images.append(img)
    return cleaned_chars, cleaned_images


def decode_plate(predictions: List[str], confidences: List[float],
                  char_images: Optional[List[np.ndarray]] = None) -> Tuple[str, bool, float, str]:
    """
    Pipeline hoàn chỉnh: Làm sạch -> Sửa lỗi -> [Topology] -> Kiểm định -> Định dạng.

    char_images (tuỳ chọn): danh sách ảnh 32x32 đã normalize, cùng thứ tự với
    predictions. Nếu truyền vào, sẽ chạy thêm bước apply_topology_rules() để
    sửa các cặp ký tự dễ nhầm hình dạng (B/H, C/G, A/H/R) mà rule string thuần
    không phân biệt được. Nếu không truyền (None), pipeline hoạt động y hệt
    như trước (chỉ dùng rule string).
    """
    if char_images is not None:
        clean_preds, clean_imgs = clean_prediction_with_images(predictions, char_images)
    else:
        clean_preds = clean_prediction(predictions)
        clean_imgs = None

    valid_confidences = confidences[:len(clean_preds)]

    corrected_preds = correct_prediction(clean_preds, valid_confidences)

    if clean_imgs is not None:
        # clean_prediction_with_images() và clean_prediction() lọc theo cùng
        # điều kiện char.isalnum() nên độ dài/khớp thứ tự với clean_preds sẽ
        # giống nhau; correct_prediction() không thêm/bớt phần tử nên vẫn khớp
        # 1-1 với clean_imgs theo index.
        corrected_preds = [
            apply_topology_rules(c, img) for c, img in zip(corrected_preds, clean_imgs)
        ]

    joined_plate = "".join(corrected_preds)
    
    is_valid = validate_plate(joined_plate)
    
    if is_valid:
        formatted_plate = format_plate(corrected_preds)
    else:
        formatted_plate = joined_plate
        
    score, category = plate_confidence(valid_confidences)
    return formatted_plate, is_valid, score, category