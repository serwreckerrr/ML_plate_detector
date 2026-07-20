"""
gen_data.py

Synthetic OCR dataset generator for HOG + SVM license plate classifier.
Tailored to produce SOLID white characters on a black background using 
the exact preprocessing utilities from image_utils.py.
"""

import os
import cv2
import random
import string
import numpy as np
from tqdm import tqdm
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# Import existing preprocessing philosophy to prevent code duplication
from image_utils import normalize_character, apply_threshold, apply_morphology

# ==============================================================================
# CONFIGURATION
# ==============================================================================
OUTPUT_DIR = Path("character_dataset/train")
FONTS_DIR = Path("fonts")
IMAGES_PER_CLASS = 1000
CANVAS_SIZE = 96
OUTPUT_SIZE = 32
RANDOM_SEED = 42

CLASSES = string.digits + string.ascii_uppercase  # "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Augmentation Probabilities
PROB_ROTATION = 0.8
PROB_SCALING = 0.8
PROB_MORPH_PRE = 0.0   # Morphological adjustments before thresholding
PROB_BLUR = 0.5
PROB_MOTION_BLUR = 0.3
PROB_NOISE_GAUSS = 0.4
PROB_NOISE_SP = 0.3
PROB_JPEG = 0.4
PROB_MORPH_POST = 0.4  # Morphology after thresholding

# ==============================================================================
# UTILITY FUNCTIONS
# ==============================================================================

def load_fonts(fonts_dir: Path) -> list:
    """Loads all .ttf and .otf files from the specified directory."""
    fonts = list(fonts_dir.glob("*.ttf")) + list(fonts_dir.glob("*.otf"))
    if not fonts:
        raise FileNotFoundError(f"No .ttf or .otf fonts found in {fonts_dir}")
    return fonts

def render_character(char: str, font_path: Path, canvas_size: int) -> np.ndarray:
    """
    Renders a dark character onto a light canvas.
    This matches real license plates so that your pipeline's THRESH_BINARY_INV 
    correctly outputs a solid white character on a black background.
    """
    # Light background, dark text (simulating real plate conditions)
    bg_color = random.randint(200, 255)
    fg_color = random.randint(0, 55)
    
    img = Image.new('L', (canvas_size, canvas_size), color=bg_color)
    draw = ImageDraw.Draw(img)
    
    # Random font size
    font_size = random.randint(int(canvas_size * 0.55), int(canvas_size * 0.8))
    try:
        font = ImageFont.truetype(str(font_path), font_size)
    except OSError:
        font = ImageFont.load_default()
        
    # Get bounding box to center the text
    bbox = draw.textbbox((0, 0), char, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    
    # Random x/y translation (keeping it roughly centered)
    max_offset_x = int((canvas_size - text_w) // 4)
    max_offset_y = int((canvas_size - text_h) // 4)

    # Ensure randint receives integer bounds (type-checkers may infer floats otherwise)
    offset_x = random.randint(int(-max_offset_x), int(max_offset_x)) if max_offset_x > 0 else 0
    offset_y = random.randint(int(-max_offset_y), int(max_offset_y)) if max_offset_y > 0 else 0
    
    x = (canvas_size - text_w) // 2 + offset_x
    y = (canvas_size - text_h) // 2 + offset_y
    
    draw.text((x, y), char, font=font, fill=fg_color)
    return np.array(img)

def apply_augmentations(img: np.ndarray) -> np.ndarray:
    """Applies a combination of geometric and photometric distortions."""
    h, w = img.shape
    center = (w // 2, h // 2)
    
    # 1. Random Rotation (-3 to +3 degrees) & Scaling (95% to 105%)
    if random.random() < PROB_ROTATION or random.random() < PROB_SCALING:
        angle = random.uniform(-3, 3) if random.random() < PROB_ROTATION else 0
        scale = random.uniform(0.95, 1.05) if random.random() < PROB_SCALING else 1.0
        M = cv2.getRotationMatrix2D(center, angle, scale)
        # Replicate border to keep the light background continuous
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        
    # # 2. Random Pre-threshold Morphology (Simulating font weight alterations)
    # if random.random() < PROB_MORPH_PRE:
    #     kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    #     # Note: On a light background, eroding the image expands the dark text (makes it bolder)
    #     if random.choice([True, False]):
    #         img = cv2.erode(img, kernel, iterations=1)
    #     else:
    #         img = cv2.dilate(img, kernel, iterations=1)
            
    # # 3. Motion Blur
    # if random.random() < PROB_MOTION_BLUR:
    #     kernel_size = random.choice([3, 5])
    #     kernel = np.zeros((kernel_size, kernel_size))
    #     if random.choice([True, False]):
    #         kernel[int((kernel_size-1)/2), :] = np.ones(kernel_size)
    #     else:
    #         kernel[:, int((kernel_size-1)/2)] = np.ones(kernel_size)
    #     kernel /= kernel_size
    #     img = cv2.filter2D(img, -1, kernel)
        
    # # 4. Gaussian Blur
    # if random.random() < PROB_BLUR:
    #     k = random.choice([3, 5])
    #     img = cv2.GaussianBlur(img, (k, k), random.uniform(0.5, 1.5))
        
    # # 5. Gaussian Noise
    # if random.random() < PROB_NOISE_GAUSS:
    #     mean, std = 0, random.uniform(5, 12)
    #     noise = np.random.normal(mean, std, img.shape).astype(np.float32)
    #     img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        
    # 7. JPEG Compression Artifacts
    if random.random() < PROB_JPEG:
        quality = random.randint(40, 80)
        _, encimg = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        decoded = cv2.imdecode(encimg, cv2.IMREAD_GRAYSCALE)
        if decoded is not None:
            img = decoded
        
    return img

def create_synthetic_sample(char: str, font_paths: list) -> np.ndarray | None:
    """Generate one synthetic character matching the preprocessing pipeline."""
    font_path = random.choice(font_paths)

    # 1. Render base image (dark character on light background)
    img = render_character(char, font_path, CANVAS_SIZE)

    # 2. Apply augmentations (without salt-and-pepper noise)
    img = apply_augmentations(img)

    # 3. Thresholding
    method = random.choice(['adaptive_gaussian'])

    block_size = random.choice([23])  # Must be odd and >=3
    c_val = random.randint(4, 8)

    binary = apply_threshold(img, method, block_size, c_val)

    # # 4. Optional morphology
    # if random.random() < PROB_MORPH_POST:
    #     binary = apply_morphology(
    #         binary,
    #         random.choice([
    #             'opening',
    #             'closing',
    #             'opening_closing',
    #             'closing_opening'
    #         ])
    #     )

    # 5. Crop character
    coords = cv2.findNonZero(binary)
    if coords is None:
        return None

    x, y, w, h = cv2.boundingRect(coords)

    if w < 6 or h < 6:
        return None

    char_crop = binary[y:y+h, x:x+w]

    # 6. Normalize
    return normalize_character(char_crop)

def save_image(image: np.ndarray, save_dir: Path, idx: int):
    """Saves the generated image to disk with zero-padding."""
    save_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{idx:06d}.png"
    filepath = save_dir / filename
    cv2.imwrite(str(filepath), image)

# ==============================================================================
# MAIN PIPELINE
# ==============================================================================

def generate_dataset():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    print("Initializing synthetic dataset generation (Solid Mode)...")
    fonts = load_fonts(FONTS_DIR)
    print(f"Loaded {len(fonts)} fonts successfully.")
    
    total_images = len(CLASSES) * IMAGES_PER_CLASS
    pbar = tqdm(total=total_images, desc="Generating Dataset", unit="img")
    
    for cls in CLASSES:
        cls_dir = OUTPUT_DIR / cls
        
        generated_count = 0
        while generated_count < IMAGES_PER_CLASS:
            # Generate the solid sample
            sample = create_synthetic_sample(cls, fonts)
            
            # If processing failed or canvas was corrupted, skip and retry
            if sample is None:
                continue
                
            generated_count += 1
            save_image(sample, cls_dir, generated_count)
            
            # Update Progress Bar metrics dynamically
            pbar.set_description(f"Class: {cls} | Count: {generated_count}/{IMAGES_PER_CLASS}")
            pbar.update(1)
            
    pbar.close()
    print(f"\nDataset successfully generated at: {OUTPUT_DIR.absolute()}")

if __name__ == "__main__":
    generate_dataset()