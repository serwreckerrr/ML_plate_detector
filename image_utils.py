import cv2
import numpy as np
from typing import Tuple, List, Optional, Dict, Any

# ==============================================================================
# TOP-DOWN PLATE DETECTION PIPELINE
# ==============================================================================

def detect_by_canny(img_gray: np.ndarray) -> List[np.ndarray]:
    """Tìm khung biển số bằng Canny Edge (Tốt cho xe tối màu/tương phản cao)"""
    v = np.median(img_gray)
    sigma = 0.33
    lower = int(max(0, (1.0 - sigma) * v))
    upper = int(min(255, (1.0 + sigma) * v))
    edged = cv2.Canny(img_gray, lower, upper)
    
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(edged, kernel, iterations=1)
    
    contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)

def detect_by_blackhat(img_gray: np.ndarray) -> List[np.ndarray]:
    """Tìm khung biển số bằng Blackhat (Tốt cho xe trắng biển trắng)"""
    rectKernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
    blackhat = cv2.morphologyEx(img_gray, cv2.MORPH_BLACKHAT, rectKernel)
    
    gradX = cv2.Sobel(blackhat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
    gradX = np.absolute(gradX)
    minVal, maxVal = np.min(gradX), np.max(gradX)
    gradX = (255 * ((gradX - minVal) / (maxVal - minVal + 1e-5)))
    gradX = gradX.astype("uint8")
    
    # Loại bỏ nhiễu dọc
    kernel_vert = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
    vert = cv2.morphologyEx(gradX, cv2.MORPH_OPEN, kernel_vert)
    gradX = cv2.subtract(gradX, vert)
    gradX = cv2.GaussianBlur(gradX, (5, 5), 0)
    
    _, thresh = cv2.threshold(gradX, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, rectKernel)
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    thresh = cv2.erode(thresh, erode_kernel, iterations=2)
    thresh = cv2.dilate(thresh, erode_kernel, iterations=2)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)

def detect_by_horizontal_edges(img_gray: np.ndarray) -> List[np.ndarray]:
    """Tìm khung bằng cạnh ngang (Lọc bỏ các đường chớp dọc của tản nhiệt xe)"""
    blur = cv2.GaussianBlur(img_gray, (5, 5), 0)
    sobelx = cv2.Sobel(blur, cv2.CV_8U, 1, 0, ksize=3)
    
    kernel_vert = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 35))
    vertical_noise = cv2.morphologyEx(sobelx, cv2.MORPH_OPEN, kernel_vert)
    sobel_clean = cv2.subtract(sobelx, vertical_noise)
    
    kernel_hor = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 5))
    plate_mask = cv2.morphologyEx(sobel_clean, cv2.MORPH_CLOSE, kernel_hor)
    _, plate_bin = cv2.threshold(plate_mask, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    contours, _ = cv2.findContours(plate_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)

def order_points(pts: np.ndarray) -> np.ndarray:
    """Sắp xếp 4 điểm theo thứ tự: Top-Left, Top-Right, Bottom-Right, Bottom-Left"""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def _run_topdown_detection(original_image: np.ndarray) -> List[Dict]:
    img_gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
    
    # Gom tất cả contours từ 3 luồng
    contours_canny = detect_by_canny(img_gray)
    contours_blackhat = detect_by_blackhat(img_gray)
    contours_horiz = detect_by_horizontal_edges(img_gray)
    all_contours = contours_canny + contours_blackhat + contours_horiz
    
    # LỌC TOP 100 vùng lớn nhất (Rất quan trọng để tránh bùng nổ ứng viên)
    all_contours = sorted(all_contours, key=cv2.contourArea, reverse=True)[:100]
    
    candidates = []
    for c in all_contours:
        rect = cv2.minAreaRect(c)
        (center, (w, h), angle) = rect
        if w == 0 or h == 0:
            continue
            
        ratio = max(w, h) / min(w, h)
        rect_area = w * h
        real_area = cv2.contourArea(c)
        solidity = real_area / float(rect_area) if rect_area > 0 else 0
        
        # ĐIỀU KIỆN LỌC HÌNH HỌC (Aspect Ratio, Area, Solidity)
        if (1.0 <= ratio <= 6.0) and (rect_area > 500) and (solidity > 0.2):
            box = cv2.boxPoints(rect)
            box = box.astype(np.int32)
            rect_points = order_points(box)
            (tl, tr, br, bl) = rect_points
            
            # Tính toán kích thước ảnh sau khi cắt
            widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
            widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
            maxWidth = max(int(widthA), int(widthB))

            heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
            heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
            maxHeight = max(int(heightA), int(heightB))
            
            # Chấm điểm để chọn ra biển số đẹp nhất
            # Ưu tiên các biển có tỷ lệ gần với 1.35 (biển vuông xe máy) hoặc 3.5 (biển dài)
            ar_score = min(abs(ratio - 1.4), abs(ratio - 3.5))
            score = solidity - (0.1 * ar_score)
            
            candidates.append({
                'contour': c,
                'rect_points': rect_points,
                'dims': (maxWidth, maxHeight),
                'ratio': ratio,
                'solidity': solidity,
                'score': score
            })
            
    # Sắp xếp các ứng viên theo điểm cao nhất
    candidates = sorted(candidates, key=lambda x: x['score'], reverse=True)
    return candidates

# ==============================================================================
# MAIN PUBLIC API COHERENCE (Requirement 10: DO NOT MODIFY STUBS)
# ==============================================================================

def find_plate(original_image: np.ndarray, binary: Optional[np.ndarray] = None) -> Optional[Tuple]:
    """Hàm giao tiếp chính với main.py, trả về biển số sau khi crop."""
    candidates = _run_topdown_detection(original_image)
    if not candidates:
        return None
        
    best = candidates[0] # Lấy biển số có điểm cao nhất
    maxWidth, maxHeight = best['dims']
    
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]
    ], dtype="float32")
    
    # Cắt và kéo thẳng biển số (Perspective Transform)
    M = cv2.getPerspectiveTransform(best['rect_points'], dst)
    warped_plate = cv2.warpPerspective(original_image, M, (maxWidth, maxHeight))
    
    x, y, w, h = cv2.boundingRect(best['contour'])
    
    # Trả về theo định dạng (cropped_plate, contour, bounding_box)
    return (warped_plate, best['contour'], (x, y, w, h))

def find_plate_debug(original_image: np.ndarray, binary: Optional[np.ndarray] = None, score_threshold: float = 0.5) -> Tuple:
    """Hàm dùng để vẽ các box debug (nếu bạn cần xem quá trình bắt khung)."""
    candidates = _run_topdown_detection(original_image)
    vis = original_image.copy()
    
    for idx, c in enumerate(candidates):
        box = c['rect_points'].astype(np.int32)
        # Box tốt nhất màu xanh lá, các box còn lại màu đỏ
        color = (0, 255, 0) if idx == 0 else (0, 0, 255)
        cv2.drawContours(vis, [box], -1, color, 2)
        
        label = f"ID:{idx} Solidity:{c['solidity']:.2f} AR:{c['ratio']:.2f}"
        x, y, w, h = cv2.boundingRect(c['contour'])
        cv2.putText(vis, label, (x, max(10, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
    return (None, vis)

# ==============================================================================
# PRESERVED CONSTANT COMPATIBILITY STUBS (Giữ nguyên cho main.py chạy được)
# ==============================================================================
def preprocess(image: np.ndarray) -> Tuple:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray, gray, gray, {"original": image}

def segment_characters(plate: np.ndarray, thresh_method: str = 'adaptive_gaussian', morph_mode: str = 'opening_closing') -> Tuple:
    return [], plate, []

def correct_perspective(plate: np.ndarray) -> np.ndarray:
    return plate

def sort_characters(boxes: List) -> List:
    return sorted(boxes, key=lambda b: b[0])

def normalize_character(char_img: np.ndarray) -> np.ndarray:
    return cv2.resize(char_img, (32, 32))