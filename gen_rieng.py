"""
gen_G.py

Regenerate ONLY class "G" using a specific font:
    all_fonts/best_din1451alt G.ttf

Reuses the exact same rendering / augmentation / thresholding / normalization
pipeline as gen_data.py, but:
  - restricts the character set to "G"
  - restricts the font pool to the single specified font
  - overwrites the existing G class folder

Run this from the same directory as gen_data.py and image_utils.py.
"""

import shutil
import random
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Reuse everything from gen_data.py (same folder)
from gen_data import (
    CANVAS_SIZE,
    OUTPUT_DIR,
    IMAGES_PER_CLASS,
    RANDOM_SEED,
    create_synthetic_sample,
    save_image,
)

# ==============================================================================
# CONFIG (override for a class only)
# ==============================================================================
TARGET_CLASS = "L"
FONT_PATH = Path("all_fonts") / "Soxe2banh.ttf"


def generate_class_g(overwrite: bool = True):
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    if not FONT_PATH.exists():
        raise FileNotFoundError(f"Font not found: {FONT_PATH.resolve()}")

    fonts = [FONT_PATH]  # force single-font pool
    print(f"Using font: {FONT_PATH}")

    cls_dir = OUTPUT_DIR / TARGET_CLASS

    if overwrite and cls_dir.exists():
        print(f"Removing existing folder: {cls_dir}")
        shutil.rmtree(cls_dir)

    cls_dir.mkdir(parents=True, exist_ok=True)

    pbar = tqdm(total=IMAGES_PER_CLASS, desc=f"Class {TARGET_CLASS}", unit="img")

    generated_count = 0
    while generated_count < IMAGES_PER_CLASS:
        sample = create_synthetic_sample(TARGET_CLASS, fonts)

        if sample is None:
            continue

        generated_count += 1
        save_image(sample, cls_dir, generated_count)
        pbar.update(1)

    pbar.close()
    print(f"\nClass '{TARGET_CLASS}' regenerated at: {cls_dir.resolve()}")


if __name__ == "__main__":
    generate_class_g()