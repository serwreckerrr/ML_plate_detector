"""
plate_rules.py

Rule-based module for validating and correcting OCR predictions
for Vietnamese license plates. Does not contain any image processing
or machine learning code.
"""

from typing import List, Tuple, Dict

# ============================================================================
# CONSTANTS & SUBSTITUTION DICTIONARIES
# ============================================================================

MIN_PLATE_LENGTH = 7  # e.g., 51M1234 (old style)
MAX_PLATE_LENGTH = 9  # e.g., 59T112345 (motorcycle)

VALID_LETTERS = set("ABCDEFGHIKLMNOPQRSTUVWXYZ")
VALID_DIGITS = set("0123456789")

# Dictionary to fix letters mistakenly identified as numbers
DIGIT_TO_LETTER: Dict[str, str] = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "5": "S",
    "6": "G",
    "8": "B",
}

# Dictionary to fix numbers mistakenly identified as letters
LETTER_TO_DIGIT: Dict[str, str] = {
    "O": "0",
    "D": "0",
    "Q": "0",
    "I": "1",
    "Z": "2",
    "S": "5",
    "G": "6",
    "B": "8",
}

CONFIDENCE_THRESHOLD = 0.90


# ============================================================================
# FUNCTIONS
# ============================================================================

def clean_prediction(predictions: List[str]) -> List[str]:
    """
    Removes obvious OCR noise such as spaces, periods, hyphens, or empty strings.
    
    Args:
        predictions (List[str]): Raw list of predicted characters.
        
    Returns:
        List[str]: Cleaned list containing only alphanumeric characters.
    """
    cleaned = []
    for char in predictions:
        # Strip whitespace and convert to uppercase
        char = char.strip().upper()
        # Keep only alphanumeric characters
        if char.isalnum():
            cleaned.append(char)
            
    return cleaned


def correct_prediction(predictions: List[str], confidences: List[float]) -> List[str]:
    """
    Corrects ambiguous characters based on their expected position in a 
    Vietnamese license plate.
    
    Args:
        predictions (List[str]): Cleaned list of predicted characters.
        confidences (List[float]): Corresponding confidence scores.
        
    Returns:
        List[str]: Corrected list of characters.
    """
    corrected = []
    total_len = len(predictions)
    
    for i, (char, conf) in enumerate(zip(predictions, confidences)):
        # Determine expected character type based on standard VN plate format
        expected_type = "any"
        if i in [0, 1]: 
            expected_type = "digit"  # Province code is always numeric
        elif i == 2:
            expected_type = "letter" # Series code starts with a letter
        elif i >= total_len - 4:
            expected_type = "digit"  # The last 4-5 characters are always numbers

        # Only attempt correction if there's a type mismatch AND confidence is somewhat low
        if expected_type == "digit" and char in VALID_LETTERS:
            if conf < CONFIDENCE_THRESHOLD and char in LETTER_TO_DIGIT:
                char = LETTER_TO_DIGIT[char]
                
        elif expected_type == "letter" and char in VALID_DIGITS:
            if conf < CONFIDENCE_THRESHOLD and char in DIGIT_TO_LETTER:
                char = DIGIT_TO_LETTER[char]
                
        corrected.append(char)
        
    return corrected


def validate_plate(plate: str) -> bool:
    """
    Determines whether a predicted plate follows the general Vietnamese format.
    
    Args:
        plate (str): A continuous string of plate characters (e.g., "51M55555").
        
    Returns:
        bool: True if it matches basic VN rules, False otherwise.
    """
    if not (MIN_PLATE_LENGTH <= len(plate) <= MAX_PLATE_LENGTH):
        return False
        
    # Check if first two characters are digits (Province Code)
    if not (plate[0] in VALID_DIGITS and plate[1] in VALID_DIGITS):
        return False
        
    # Check if the third character is a letter (Series Code)
    if plate[2] not in VALID_LETTERS:
        return False
        
    # Check if the last four characters are strictly digits
    for char in plate[-4:]:
        if char not in VALID_DIGITS:
            return False
            
    return True


def format_plate(predictions: List[str]) -> str:
    """
    Formats a list of valid characters into standard Vietnamese plate notation.
    Supports both 4-digit (old) and 5-digit (new) suffix plates.
    
    Args:
        predictions (List[str]): List of validated characters.
        
    Returns:
        str: Formatted string (e.g., "51M-555.55" or "29A-123.45").
    """
    plate_str = "".join(predictions)
    
    # Assume the trailing digits form the suffix (either 4 or 5 digits)
    # New plates have 5 trailing digits, older plates have 4.
    if len(plate_str) >= 8 and plate_str[-5:].isdigit():
        prefix = plate_str[:-5]
        suffix = plate_str[-5:]
        # Add dot before the last two digits for 5-digit plates
        formatted_suffix = f"{suffix[:3]}.{suffix[3:]}"
    else:
        prefix = plate_str[:-4]
        suffix = plate_str[-4:]
        formatted_suffix = suffix
        
    return f"{prefix}-{formatted_suffix}"


def plate_confidence(confidences: List[float]) -> Tuple[float, str]:
    """
    Calculates the overall confidence score and categorizes it.
    
    Args:
        confidences (List[float]): List of individual character confidences.
        
    Returns:
        Tuple[float, str]: (average_confidence, category ["High", "Medium", "Low"])
    """
    if not confidences:
        return 0.0, "Low"
        
    avg_conf = sum(confidences) / len(confidences)
    
    if avg_conf >= 0.90:
        category = "High"
    elif avg_conf >= 0.75:
        category = "Medium"
    else:
        category = "Low"
        
    return avg_conf, category


def decode_plate(predictions: List[str], confidences: List[float]) -> Tuple[str, bool, float, str]:
    """
    The complete pipeline to clean, correct, validate, and format the OCR output.
    
    Args:
        predictions (List[str]): Raw list of predicted characters.
        confidences (List[float]): Corresponding confidence scores.
        
    Returns:
        Tuple containing:
            - formatted_plate (str)
            - is_valid (bool)
            - score (float)
            - confidence_category (str)
    """
    # 1. Remove obvious noise
    clean_preds = clean_prediction(predictions)
    
    # Ensure confidences match the cleaned length (assuming noise was mostly empty strings)
    # If structural length is lost due to bad predictions, use available confidence limits
    valid_confidences = confidences[:len(clean_preds)] 
    
    # 2. Correct ambiguous characters using contextual rules
    corrected_preds = correct_prediction(clean_preds, valid_confidences)
    joined_plate = "".join(corrected_preds)
    
    # 3. Validate the structural layout
    is_valid = validate_plate(joined_plate)
    
    # 4. Format the final output
    if is_valid:
        formatted_plate = format_plate(corrected_preds)
    else:
        # Fallback formatting if it doesn't meet strict criteria
        formatted_plate = joined_plate
        
    # 5. Calculate overall confidence
    score, category = plate_confidence(valid_confidences)
    
    return formatted_plate, is_valid, score, category