"""
features.py

Classical Machine Learning module for Vietnamese License Plate OCR.
Handles HOG feature extraction, dataset loading, KNN training, 
evaluation, and character prediction.
"""

import os
import cv2
import joblib
import numpy as np
from typing import Tuple, List, Any
from skimage.feature import hog
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ============================================================================
# CONSTANTS
# ============================================================================

# HOG Parameters
ORIENTATIONS = 9
PIXELS_PER_CELL = (4, 4)
CELLS_PER_BLOCK = (2, 2)
BLOCK_NORM = "L2-Hys"

# Image Parameters
IMAGE_SIZE = (48, 48)

# KNN Parameters
KNN_N_NEIGHBORS = 5
KNN_WEIGHTS = "distance"
KNN_METRIC = "minkowski"  # p=2 -> Euclidean distance

# Character classes to exclude from training entirely.
# Vietnamese plates never use I or Q (to avoid confusion with 1 and 0),
# so the model should never be able to predict them.
EXCLUDED_CLASSES = {"I", "Q"}

# ============================================================================
# 1. FEATURE EXTRACTION
# ============================================================================

def extract_hog(image: np.ndarray) -> np.ndarray:
    """
    Computes Histogram of Oriented Gradients (HOG) features for a character image.
    
    Args:
        image (np.ndarray): Normalized character image (ideally 32x32).
        
    Returns:
        np.ndarray: 1D feature vector representing the HOG features.
    """
    # Convert to grayscale if the image has 3 channels
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
    # Ensure the image is the correct size
    if image.shape != IMAGE_SIZE:
        image = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        
    # Extract HOG features
    features = hog(
        image,
        orientations=ORIENTATIONS,
        pixels_per_cell=PIXELS_PER_CELL,
        cells_per_block=CELLS_PER_BLOCK,
        block_norm=BLOCK_NORM,
        visualize=False,
        transform_sqrt=True  # Helps reduce the effect of shadows/illumination
    )
    
    return features

# ============================================================================
# 2. DATASET LOADING
# ============================================================================

def load_dataset(dataset_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Loads character images from folders, extracts HOG features, and assigns labels.
    
    Dataset structure expected:
    dataset/train/0/, dataset/train/A/, etc.
    
    Args:
        dataset_path (str): Path to the root dataset folder.
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: X (feature matrix), y (labels array).
    """
    features_list = []
    labels_list = []
    
    # Iterate through each folder (label) in the dataset path
    for label in os.listdir(dataset_path):
        label_dir = os.path.join(dataset_path, label)
        
        if not os.path.isdir(label_dir):
            continue

        # Skip classes that should never be predicted (e.g. I, Q)
        if label.upper() in EXCLUDED_CLASSES:
            continue
            
        # Iterate through each image in the class directory
        for filename in os.listdir(label_dir):
            img_path = os.path.join(label_dir, filename)
            image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            
            if image is None:
                continue  # Skip unreadable files
                
            # Extract features and append to our lists
            hog_features = extract_hog(image)
            features_list.append(hog_features)
            labels_list.append(label)
            
    X = np.array(features_list)
    y = np.array(labels_list)
    
    return X, y

# ============================================================================
# 3. DATASET SPLITTING
# ============================================================================

def split_dataset(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Splits the dataset into Training (70%), Validation (15%), and Testing (15%).
    Uses stratified splitting to maintain class distribution.
    
    Args:
        X (np.ndarray): Feature matrix.
        y (np.ndarray): Labels array.
        
    Returns:
        Tuple containing: X_train, X_val, X_test, y_train, y_val, y_test
    """
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42,
        stratify=y_temp
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test

# ============================================================================
# 4. MODEL TRAINING
# ============================================================================

def train_knn(X_train: np.ndarray, y_train: np.ndarray) -> KNeighborsClassifier:
    """
    Trains a K-Nearest Neighbors (KNN) classifier.
    
    Args:
        X_train (np.ndarray): Training features.
        y_train (np.ndarray): Training labels.
        
    Returns:
        KNeighborsClassifier: The trained scikit-learn KNN model.
    """
    # To tune the number of neighbors or distance metric, adjust the
    # KNN_N_NEIGHBORS / KNN_WEIGHTS / KNN_METRIC constants above.

    model = KNeighborsClassifier(
        n_neighbors=KNN_N_NEIGHBORS,
        weights=KNN_WEIGHTS,
        metric=KNN_METRIC
    )
    model.fit(X_train, y_train)
    
    return model

# ============================================================================
# 5. MODEL EVALUATION
# ============================================================================

def evaluate_model(model: KNeighborsClassifier, X_test: np.ndarray, y_test: np.ndarray) -> float:
    """
    Evaluates the trained model on the testing set and prints performance metrics.
    
    Args:
        model (KNeighborsClassifier): Trained KNN model.
        X_test (np.ndarray): Testing features.
        y_test (np.ndarray): Testing labels.
        
    Returns:
        float: Accuracy score of the model.
    """
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    # Using 'weighted' average handles potential class imbalances gracefully
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    print("\n--- Model Evaluation ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}\n")
    
    print("--- Confusion Matrix ---")
    print(confusion_matrix(y_test, y_pred))
    
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, zero_division=0))
    
    return float(acc)

# ============================================================================
# 6 & 7. SAVING AND LOADING
# ============================================================================

def save_model(model: KNeighborsClassifier, path: str) -> None:
    """
    Saves the trained model to disk.
    
    Args:
        model (KNeighborsClassifier): Trained model to save.
        path (str): File path (e.g., 'knn_model.pkl').
    """
    joblib.dump(model, path)

def load_model(path: str) -> KNeighborsClassifier:
    """
    Loads a trained model from disk.
    
    Args:
        path (str): File path to the saved model.
        
    Returns:
        KNeighborsClassifier: Loaded scikit-learn model.
    """
    return joblib.load(path)

# ============================================================================
# 8. SINGLE CHARACTER PREDICTION
# ============================================================================

def predict_character(model: KNeighborsClassifier, character_image: np.ndarray) -> Tuple[str, float]:
    """
    Predicts the class of a single normalized character image.
    
    Args:
        model (KNeighborsClassifier): Trained KNN model.
        character_image (np.ndarray): Normalized character image.
        
    Returns:
        Tuple[str, float]: Predicted character and prediction confidence.
    """
    # Extract HOG features and reshape for sklearn (expects 2D array for a single sample)
    features = extract_hog(character_image).reshape(1, -1)

    # Get probabilities for every class the model knows about
    # (derived from neighbor vote proportions for KNN)
    probabilities = model.predict_proba(features)[0]
    classes = model.classes_

    # Safety net: if the model was trained on an older dataset that still
    # included I/Q, never let them be predicted — fall back to the next
    # highest-probability class instead.
    ranked = sorted(zip(classes, probabilities), key=lambda cp: cp[1], reverse=True)
    for cls, prob in ranked:
        if cls not in EXCLUDED_CLASSES:
            return cls, float(prob)

    # Extremely unlikely fallback if every class were excluded
    prediction = model.predict(features)[0]
    confidence = float(np.max(probabilities))
    return prediction, confidence

# ============================================================================
# 9. TRAINING PIPELINE
# ============================================================================

def train_pipeline(dataset_path: str, output_model: str) -> None:
    """
    Executes the entire training pipeline: Load -> Split -> Train -> Evaluate -> Save.
    
    Args:
        dataset_path (str): Path to the dataset directory.
        output_model (str): File path to save the trained model.
    """
    print(f"Step 1: Loading dataset from '{dataset_path}' and extracting HOG features...")
    X, y = load_dataset(dataset_path)
    print(f"Total samples loaded: {len(X)}")
    
    print("Step 2: Splitting dataset into Train, Val, and Test sets...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y)
    print(f"Train size: {len(X_train)} | Val size: {len(X_val)} | Test size: {len(X_test)}")
    
    print("Step 3: Training KNN classifier (this may take a moment)...")
    model = train_knn(X_train, y_train)
    
    print("Step 4: Evaluating the model on the test set...")
    evaluate_model(model, X_test, y_test)
    
    print(f"Step 5: Saving the trained model to '{output_model}'...")
    save_model(model, output_model)
    print("Pipeline complete!")

# ============================================================================
# 10. BATCH CHARACTER PREDICTION
# ============================================================================

def predict_batch(model: KNeighborsClassifier, characters: List[np.ndarray]) -> List[Tuple[str, float]]:
    """
    Predicts classes for a list of character images.
    
    Args:
        model (KNeighborsClassifier): Trained KNN model.
        characters (List[np.ndarray]): List of normalized character images.
        
    Returns:
        List[Tuple[str, float]]: List of (predicted_character, confidence) tuples.
    """
    results = []
    for char_img in characters:
        pred, conf = predict_character(model, char_img)
        results.append((pred, conf))
        
    return results