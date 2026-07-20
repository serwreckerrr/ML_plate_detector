"""
train.py

Trains the SVM character classifier from the character dataset and
saves the resulting model to models/svm.pkl.

Usage:
    python train.py
"""

from pathlib import Path
from features_svm import train_pipeline

DATASET_PATH = "character_dataset/train"
OUTPUT_MODEL = "models/svm.pkl"

if __name__ == "__main__":
    Path("models").mkdir(parents=True, exist_ok=True)
    train_pipeline(DATASET_PATH, OUTPUT_MODEL)