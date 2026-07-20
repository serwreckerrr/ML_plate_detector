"""
image_utils.py (HYBRID VERSION)

Sự kết hợp hoàn hảo giữa:
1. Top-Down Localization: Tìm biển số bằng 3 luồng (Canny, Blackhat, Sobel) + Lọc Top 100.
2. Advanced Segmentation: Cắt chữ bằng Connected Components, Solidity, Extent.
3. K-Means Row Sorting: Tự động gom dòng thông minh bằng Machine Learning.
4. Aspect-Ratio Preserving Normalization: Giữ form chữ khi resize cho SVM.
"""

import cv2
import math
import numpy as np
from typing import Tuple, List, Optional, Dict, Any
from sklearn.cluster import KMeans

# ==============================================================================
# HẰNG SỐ CẤU HÌNH
# ==============================================================================
NORM_SIZE = 32
PADDING = 4

# ==============================================================================
# PHẦN 1: TÌM KIẾM VÀ CẮT BIỂN SỐ (TOP-DOWN LOCALIZATION)
# ==============================================================================

def detect_by_canny(img_gray: np.ndarray) -> List[np.ndarray]:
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
    rectKernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
    blackhat = cv2.morphologyEx(img_gray, cv2.MORPH_BLACKHAT, rectKernel)
    
    gradX = cv2.Sobel(blackhat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
    gradX = np.absolute(gradX)
    minVal, maxVal = np.min(gradX), np.max(gradX)
    gradX = (255 * ((gradX - minVal) / (maxVal - minVal + 1e-5)))
    gradX = gradX.astype("uint8")
    
    kernel_vert = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
    vert = cv2.morphologyEx(gradX, cv2.MORPH_OPEN, kernel_vert)
    gradX = cv2.subtract(gradX, vert)
    gradX = cv2.GaussianBlur(gradX, (5, 5), 0)
    
    _, thresh = cv2.threshold(gradX, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, rectKernel)
    small_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    thresh = cv2.erode(thresh, small_kernel, iterations=2)
    thresh = cv2.dilate(thresh, small_kernel, iterations=2)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return list(contours)

def detect_by_horizontal_edges(img_gray: np.ndarray) -> List[np.ndarray]:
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
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0], rect[2] = pts[np.argmin(s)], pts[np.argmax(s)]
    
    diff = np.diff(pts, axis=1)
    rect[1], rect[3] = pts[np.argmin(diff)], pts[np.argmax(diff)]
    return rect

def _run_topdown_detection(original_image: np.ndarray) -> List[Dict]:
    img_gray = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
    
    contours_canny = detect_by_canny(img_gray)
    contours_blackhat = detect_by_blackhat(img_gray)
    contours_horiz = detect_by_horizontal_edges(img_gray)
    all_contours = contours_canny + contours_blackhat + contours_horiz
    
    # Lọc TOP 10 contour lớn nhất để chống nhiễu
    all_contours = sorted(all_contours, key=cv2.contourArea, reverse=True)[:10]
    
    candidates = []
    for c in all_contours:
        rect = cv2.minAreaRect(c)
        (center, (w, h), angle) = rect
        if w == 0 or h == 0: continue
        
        # Tính toán các đặc trưng hình học
        ratio = max(w, h) / min(w, h)
        rect_area = w * h
        real_area = cv2.contourArea(c)
        solidity = real_area / float(rect_area) if rect_area > 0 else 0
        
        # Điều kiện hình học của biển số
        if (1.0 <= ratio <= 6.0) and (rect_area > 500) and (solidity > 0.2):
            # Ensure box points are a numeric ndarray (float32) for order_points
            box = np.array(cv2.boxPoints(rect), dtype=np.float32)
            rect_points = order_points(box)
            (tl, tr, br, bl) = rect_points
            
            maxWidth = max(int(np.linalg.norm(br - bl)), int(np.linalg.norm(tr - tl)))
            maxHeight = max(int(np.linalg.norm(tr - br)), int(np.linalg.norm(tl - bl)))
            
            #chỉ tính điểm hình học
            # ar_score = min(abs(ratio - 1.4), abs(ratio - 3.5))
            # score = solidity - (0.1 * ar_score)

            #tính điểm hình học và điểm có ký tự hay không
            # ar_score = min(abs(ratio - 1.4), abs(ratio - 3.5))
            # char_count = count_inner_blobs(img_gray, rect_points, (maxWidth, maxHeight))
            # char_score = 1.0 if char_count >= 7 else max(0.0, 1.0 - 0.15 * abs(char_count - 7))
            # score = solidity - (0.1 * ar_score) + (0.3 * char_score)

            #tính điểm hình học và điểm số contour nhỏ trong candidate
            # ar_score = min(abs(ratio - 1.4), abs(ratio - 3.5))
            # x, y, w, h = cv2.boundingRect(c)
            # bbox = (x, y, w, h)
            # child_count = count_child_contours(img_gray, c, bbox)
            # child_score = 1.0 if 3 <= child_count <= 9 else 0.0
            # score = solidity - (0.1 * ar_score) + (0.2 * child_score)

            #best so far
            #tính điểm hình học và điểm có ký tự hay không và có contour nhỏ bên trong hay không
            score_square = math.exp(-((ratio - 1.2) ** 2) / (2 * (0.25 ** 2)))
            score_long = math.exp(-((ratio - 5) ** 2) / (2 * (0.35 ** 2)))
            ar_score = max(score_square, score_long)#guassian thay vì linear
            x, y, w, h = cv2.boundingRect(c)
            bbox = (x, y, w, h)
            child_count = count_child_contours(img_gray, c, bbox)
            child_score = 1.0 if child_count >= 3 else 0.0
            char_count = count_inner_blobs(img_gray, rect_points, (maxWidth, maxHeight))
            char_score = 1.0 if char_count >= 7 else max(0.0, 1.0 - 0.15 * abs(char_count - 7))
            score = (0.1 * solidity) + (0.1 * ar_score) + (0.3 * child_score) + (0.3 * char_score)



            candidates.append({
                'contour': c,
                'rect_points': rect_points,
                'dims': (maxWidth, maxHeight),
                'score': score,
                # --- lưu chi tiết từng thành phần điểm để debug ---
                'ratio': ratio,
                'rect_area': rect_area,
                'solidity': solidity,
                'ar_score': ar_score,
                'child_count': child_count,
                'child_score': child_score,
                'char_count': char_count,
                'char_score': char_score,
            })
            
    return sorted(candidates, key=lambda x: x['score'], reverse=True)


# ==============================================================================
# PHẦN 2: TÁCH CHỮ VÀ SẮP XẾP BẰNG HỌC MÁY (ADVANCED SEGMENTATION W/ SCORE)
# ==============================================================================

def score_segmentation(chars: List[np.ndarray], boxes: List[Tuple[int, int, int, int]], 
                       plate_shape: Tuple[int, int]) -> float:
    """Đánh giá chất lượng phân mảnh bộ chữ dựa trên hình học (Không dùng OCR)."""
    if not chars or not boxes: return 0.0
        
    plate_h, plate_w = plate_shape
    num_chars = len(chars)
    
    # 1. Điểm số lượng (Lý tưởng từ 8-9 chữ)
    count_diff = abs(num_chars - 8.5)
    score_count = max(0.0, 1.0 - (count_diff * 0.2)) 
    
    # 2. Điểm đồng đều hình học (Chiều cao và Chiều rộng)
    heights = [b[3] for b in boxes]
    widths = [b[2] for b in boxes]
    
    cv_h = np.std(heights) / np.mean(heights) if np.mean(heights) > 0 else 1.0
    cv_w = np.std(widths) / np.mean(widths) if np.mean(widths) > 0 else 1.0
    score_geometry = max(0.0, 1.0 - (cv_h + cv_w))
    
    # 3. Điểm đặc trưng nét chữ (Solidity & Extent)
    extents, solidities = [], []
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
            
    score_features = (np.mean(extents) + np.mean(solidities)) / 2.0 if extents else 0.0
    
    # 4. Điểm phạt dính viền biển số
    border_touches = 0
    for x, y, w, h in boxes:
        if x <= 2 or y <= 2 or (x + w) >= plate_w - 2 or (y + h) >= plate_h - 2:
            border_touches += 1
    penalty_border = border_touches * 0.05
    
    final_score = (score_count * 0.6) + (score_geometry * 0.4) + (score_features * 0.3) - penalty_border
    return max(0.0, min(1.0, final_score))

def apply_threshold(image: np.ndarray, method: str, block_size: int = 19, c_val: int = 9) -> np.ndarray:
    if method == 'adaptive_gaussian':
        return cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_size, c_val)
    elif method == 'adaptive_mean':
        return cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block_size, c_val)
    elif method == 'otsu':
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        return binary
    return image.copy()

def apply_morphology(binary: np.ndarray, mode: str) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    if mode == 'opening':
        return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    elif mode == 'closing':
        return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    elif mode == 'opening_closing':
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)
    elif mode == 'closing_opening':
        # Giãn nở (Close) trước để hàn gắn các vết nứt/đứt nét (VD: đuôi số 9, eo số 8),
        # sau đó mới bào mòn (Open) để lọc nhiễu, tránh làm mất nét trước khi hàn gắn.
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        return cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)
    return binary.copy()

def _single_segment_attempt(enhanced_gray: np.ndarray, plate_shape: Tuple[int, int], 
                            thresh_method: str, block_size: int, c_val: int, morph_mode: str) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]], np.ndarray]:
    """Thực hiện một lượt cắt chữ thử nghiệm theo tham số truyền vào."""
    plate_h, plate_w = plate_shape
    binary = apply_threshold(enhanced_gray, thresh_method, block_size, c_val)
    processed_bin = apply_morphology(binary, mode=morph_mode)
    
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(processed_bin, connectivity=8)
    
    MIN_HEIGHT, MAX_HEIGHT = 0.30 * plate_h, 0.95 * plate_h
    MIN_WIDTH, MAX_WIDTH   = 0.02 * plate_w, 0.35 * plate_w
    MIN_AREA, MAX_AREA     = 0.005 * plate_h * plate_w, 0.25 * plate_h * plate_w
    
    chars, boxes = [], []
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        aspect_ratio = w / float(h) if h > 0 else 0
        
        if not (MIN_AREA < area < MAX_AREA and MIN_HEIGHT < h < MAX_HEIGHT and 
                MIN_WIDTH < w < MAX_WIDTH and 0.15 < aspect_ratio < 1.0):
            continue
            
        char_crop = processed_bin[y:y+h, x:x+w]
        extent = area / (w * h) if (w * h) > 0 else 0
        
        contours, _ = cv2.findContours(char_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        solidity = 0.0
        if contours:
            largest_cnt = max(contours, key=cv2.contourArea)
            hull = cv2.convexHull(largest_cnt)
            hull_area = cv2.contourArea(hull)
            if hull_area > 0: solidity = area / hull_area
                
        if 0.15 < extent < 0.90 and solidity > 0.30:
            chars.append(char_crop)
            boxes.append((x, y, w, h))
            
    return chars, boxes, processed_bin

def segment_characters(plate: np.ndarray, thresh_method: str = 'otsu', morph_mode: str = 'closing_opening') -> Tuple[List[np.ndarray], np.ndarray, List[Tuple[int, int, int, int]]]:
    """Hàm lõi được nâng cấp lên Dynamic Grid Search: Tự động tìm phương pháp nhị phân tối ưu nhất."""
    if plate is None or plate.size == 0: return [], plate, []
    
    plate_h, plate_w = plate.shape[:2]
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY) if len(plate.shape) == 3 else plate.copy()
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Danh sách các tổ hợp cấu hình khôn ngoan để dò tìm nhanh (Fast Grid Search)
    search_space = [
        {"method": "adaptive_gaussian", "block": 19, "c": 5, "morph": "closing_opening"},
        {"method": "adaptive_gaussian", "block": 15, "c": 3, "morph": "closing_opening"},
        {"method": "otsu", "block": 0, "c": 0, "morph": "closing_opening"},
        {"method": "adaptive_mean", "block": 19, "c": 5, "morph": "closing_opening"},
        {"method": "adaptive_gaussian", "block": 23, "c": 7, "morph": "none"}
    ]
    
    best_chars, best_boxes, best_bin = [], [], None
    best_score = -1.0
    
    # Quét qua không gian cấu hình để chọn ra bộ chữ "đẹp nhất"
    for config in search_space:
        chars, boxes, bin_img = _single_segment_attempt(
            enhanced, (plate_h, plate_w), 
            config["method"], config["block"], config["c"], config["morph"]
        )
        score = score_segmentation(chars, boxes, (plate_h, plate_w))
        
        if score > best_score:
            best_score = score
            best_chars = chars
            best_boxes = boxes
            best_bin = bin_img
            
    # Vẽ visualization từ kết quả tối ưu nhất tìm được
    vis_image = plate.copy()
    for (x, y, w, h) in best_boxes:
        cv2.rectangle(vis_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
    return best_chars, vis_image, best_boxes

def sort_characters(boxes: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
    """Tự động nhận diện dòng bằng thuật toán Machine Learning K-Means."""
    if not boxes: return []
        
    centers_y = np.array([y + (h / 2.0) for x, y, w, h in boxes]).reshape(-1, 1)
    heights = [b[3] for b in boxes]
    avg_h = np.mean(heights)
    
    spread_y = np.max(centers_y) - np.min(centers_y)
    is_two_rows = spread_y > (avg_h * 0.5)
    
    if is_two_rows and len(boxes) >= 2:
        kmeans = KMeans(n_clusters=2, random_state=42, n_init=10).fit(centers_y)
        labels = kmeans.labels_
        
        cluster_centers = kmeans.cluster_centers_.flatten()
        top_cluster = np.argmin(cluster_centers)
        
        top_row = [boxes[i] for i in range(len(boxes)) if labels[i] == top_cluster]
        bottom_row = [boxes[i] for i in range(len(boxes)) if labels[i] != top_cluster]
        
        top_row = sorted(top_row, key=lambda b: b[0])
        bottom_row = sorted(bottom_row, key=lambda b: b[0])
        
        return top_row + bottom_row
    else:
        return sorted(boxes, key=lambda b: b[0])

def normalize_character(char_img: np.ndarray) -> np.ndarray:
    """Giữ nguyên tỷ lệ chữ, đệm viền đen để chữ không bị méo lệch khi đưa vào SVM."""
    h, w = char_img.shape[:2]
    scale = (NORM_SIZE - 2 * PADDING) / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    
    resized = cv2.resize(char_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((NORM_SIZE, NORM_SIZE), dtype=np.uint8)
    
    x_offset = (NORM_SIZE - new_w) // 2
    y_offset = (NORM_SIZE - new_h) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    return canvas


# ==============================================================================
# PHẦN 3: PUBLIC API (Giao tiếp với main.py)
# ==============================================================================

def preprocess(image: np.ndarray) -> Tuple:
    """Stub để main.py có thể gọi hàm tiền xử lý (Dù việc này đã được gộp vào find_plate)"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray, gray, gray, {"original": image}

def find_plate(original_image: np.ndarray, binary: Optional[np.ndarray] = None) -> Optional[Tuple]:
    candidates = _run_topdown_detection(original_image)
    if not candidates: return None
        
    best = candidates[0]
    maxWidth, maxHeight = best['dims']
    
    dst = np.array([[0, 0], [maxWidth - 1, 0], [maxWidth - 1, maxHeight - 1], [0, maxHeight - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(best['rect_points'], dst)
    warped_plate = cv2.warpPerspective(original_image, M, (maxWidth, maxHeight))
    
    x, y, w, h = cv2.boundingRect(best['contour'])
    return (warped_plate, best['contour'], (x, y, w, h))

def correct_perspective(plate: np.ndarray) -> np.ndarray:
    """Trả về ảnh nguyên bản vì find_plate đã thực hiện thao tác Warp (cắt và làm phẳng)."""
    return plate

def find_plate_debug(original_image: np.ndarray, binary: Optional[np.ndarray] = None, score_threshold: float = 0.5) -> Tuple:
    candidates = _run_topdown_detection(original_image)
    vis = original_image.copy()
    
    for idx, c in enumerate(candidates):
        # ensure rect_points is a proper numpy array of int32 for OpenCV
        box = np.array(c['rect_points'], dtype=np.int32)
        color = (0, 255, 0) if idx == 0 else (0, 0, 255) 
        thickness = 3 if idx == 0 else 2
        cv2.drawContours(vis, [box], -1, color, thickness)

        # Vẽ số thứ tự (khớp với cột "#" trong print_candidates_debug) cạnh góc trên-trái
        label_pos = tuple(box[0])  # góc tl sau order_points
        text = str(idx)
        # nền đen phía sau chữ để dễ đọc trên mọi màu ảnh
        cv2.putText(vis, text, label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, text, label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

    return (None, vis)


#additional functions
###########################################
def count_inner_blobs(img_gray, rect_points, dims):
    maxWidth, maxHeight = dims
    dst = np.array([[0,0],[maxWidth-1,0],[maxWidth-1,maxHeight-1],[0,maxHeight-1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect_points, dst)
    warped = cv2.warpPerspective(img_gray, M, (maxWidth, maxHeight))
    
    _, binary = cv2.threshold(warped, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    
    plate_h, plate_w = warped.shape
    count = 0
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        ar = w / float(h) if h > 0 else 0
        # lọc thô: kích thước hợp lý cho 1 ký tự
        if 0.15*plate_h < h < 0.95*plate_h and 0.02*plate_w < w < 0.35*plate_w and 0.1 < ar < 1.0:
            count += 1
    return count


def count_child_contours(img_gray: np.ndarray, outer_contour: np.ndarray, 
                          outer_bbox: Tuple[int, int, int, int]) -> int:
    """
    Đếm số contour nhỏ nằm bên trong vùng bounding box của contour ứng viên.
    Dùng làm tín hiệu phụ để xác nhận "có khả năng chứa ký tự" hay không,
    mà không cần warp + threshold riêng (nhẹ hơn count_inner_blobs).
    """
    x, y, w, h = outer_bbox
    if w <= 0 or h <= 0:
        return 0
    
    # Cắt vùng ROI theo bounding box của ứng viên (không warp, chỉ crop thô)
    roi = img_gray[y:y+h, x:x+w]
    if roi.size == 0:
        return 0
    
    # Nhị phân hóa nhanh bằng Otsu để tìm contour con
    _, binary = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # RETR_LIST lấy tất cả contour, không phân cấp cha-con (đơn giản, đủ dùng ở đây)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    
    MIN_H, MAX_H = 0.15 * h, 0.95 * h
    MIN_W, MAX_W = 0.02 * w, 0.35 * w
    
    count = 0
    for c in contours:
        cx, cy, cw, ch = cv2.boundingRect(c)
        ar = cw / float(ch) if ch > 0 else 0
        
        # Loại các contour dính sát viền ROI (thường là chính contour ngoài, không phải ký tự)
        if cx <= 1 or cy <= 1 or (cx + cw) >= w - 1 or (cy + ch) >= h - 1:
            continue
        
        if MIN_H < ch < MAX_H and MIN_W < cw < MAX_W and 0.1 < ar < 1.0:
            count += 1
            
    return count

def print_candidates_debug(original_image: np.ndarray) -> List[Dict]:
    """
    In bảng điểm chi tiết của các candidate (đã qua lọc hình học) tìm được
    trong _run_topdown_detection, sắp xếp theo score giảm dần.
    Không vẽ ảnh, chỉ in ra console để debug nhanh các thành phần điểm.
    """
    candidates = _run_topdown_detection(original_image)

    if not candidates:
        print("Không tìm thấy candidate nào vượt qua bộ lọc hình học (ratio/area/solidity).")
        return candidates

    header = (
        f"{'#':<3}{'score':>8}{'ratio':>8}{'area':>10}{'solidity':>10}"
        f"{'ar_scr':>8}{'child#':>8}{'child_scr':>10}{'char#':>8}{'char_scr':>9}"
        f"{'dims(WxH)':>14}{'pos(x,y)':>14}"
    )
    print(header)
    print("-" * len(header))

    for idx, cand in enumerate(candidates):
        w, h = cand['dims']
        # Lấy góc trên-trái của rect_points làm tọa độ tham chiếu (khớp với vị trí
        # số thứ tự được vẽ trong find_plate_debug), để dễ dò ra candidate trên ảnh.
        tl_x, tl_y = cand['rect_points'][0]
        print(
            f"{idx:<3}"
            f"{cand['score']:>8.3f}"
            f"{cand['ratio']:>8.2f}"
            f"{cand['rect_area']:>10.0f}"
            f"{cand['solidity']:>10.3f}"
            f"{cand['ar_score']:>8.3f}"
            f"{cand['child_count']:>8d}"
            f"{cand['child_score']:>10.2f}"
            f"{cand['char_count']:>8d}"
            f"{cand['char_score']:>9.3f}"
            f"{f'{w}x{h}':>14}"
            f"{f'({tl_x:.0f},{tl_y:.0f})':>14}"
        )

    print(f"\n=> Candidate được chọn (score cao nhất): #0 (score={candidates[0]['score']:.3f})")
    return candidates


