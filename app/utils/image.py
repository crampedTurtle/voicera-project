"""Image processing utilities for face detection and preprocessing."""

import cv2
import numpy as np
from PIL import Image
from typing import Tuple, Optional, List, Union
import mediapipe as mp
from pathlib import Path

from ..config import MODEL_CONFIG


class FaceDetector:
    """Face detection using MediaPipe."""
    
    def __init__(self):
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_drawing = mp.solutions.drawing_utils
        self.face_detection = self.mp_face_detection.FaceDetection(
            model_selection=0,  # 0 for close-range, 1 for full-range
            min_detection_confidence=0.5
        )
    
    def detect_faces(self, image: np.ndarray) -> List[dict]:
        """
        Detect faces in image.
        
        Args:
            image: Input image as numpy array (BGR)
        
        Returns:
            List of face detection results
        """
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_detection.process(rgb_image)
        
        faces = []
        if results.detections:
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                h, w, _ = image.shape
                
                face_info = {
                    'bbox': {
                        'x': int(bbox.xmin * w),
                        'y': int(bbox.ymin * h),
                        'width': int(bbox.width * w),
                        'height': int(bbox.height * h)
                    },
                    'confidence': detection.score[0]
                }
                faces.append(face_info)
        
        return faces
    
    def extract_face(self, image: np.ndarray, face_info: dict, target_size: int = 224) -> np.ndarray:
        """
        Extract and align face from image.
        
        Args:
            image: Input image
            face_info: Face detection result
            target_size: Target size for extracted face
        
        Returns:
            Extracted and resized face
        """
        bbox = face_info['bbox']
        x, y, w, h = bbox['x'], bbox['y'], bbox['width'], bbox['height']
        
        # Add padding
        padding = 0.2
        pad_w = int(w * padding)
        pad_h = int(h * padding)
        
        x = max(0, x - pad_w)
        y = max(0, y - pad_h)
        w = min(image.shape[1] - x, w + 2 * pad_w)
        h = min(image.shape[0] - y, h + 2 * pad_h)
        
        face_crop = image[y:y+h, x:x+w]
        
        # Resize to target size
        face_resized = cv2.resize(face_crop, (target_size, target_size))
        
        return face_resized


def preprocess_image(
    image_path: Union[str, Path],
    target_size: int = 224,
    normalize: bool = True
) -> np.ndarray:
    """
    Preprocess image for model input.
    
    Args:
        image_path: Path to image file
        target_size: Target size for resizing
        normalize: Whether to normalize pixel values
    
    Returns:
        Preprocessed image array
    """
    # Load image
    if isinstance(image_path, str):
        image_path = Path(image_path)
    
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Resize
    image = cv2.resize(image, (target_size, target_size))
    
    # Normalize to [0, 1]
    if normalize:
        image = image.astype(np.float32) / 255.0
    
    return image


def preprocess_image_from_bytes(
    image_bytes: bytes,
    target_size: int = 224,
    normalize: bool = True
) -> np.ndarray:
    """
    Preprocess image from bytes.
    
    Args:
        image_bytes: Image data as bytes
        target_size: Target size for resizing
        normalize: Whether to normalize pixel values
    
    Returns:
        Preprocessed image array
    """
    # Convert bytes to PIL Image
    image = Image.open(io.BytesIO(image_bytes))
    
    # Convert to RGB if necessary
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Convert to numpy array
    image = np.array(image)
    
    # Resize
    image = cv2.resize(image, (target_size, target_size))
    
    # Normalize to [0, 1]
    if normalize:
        image = image.astype(np.float32) / 255.0
    
    return image


def detect_and_extract_faces(
    image: np.ndarray,
    max_faces: int = 1
) -> Tuple[List[np.ndarray], List[dict]]:
    """
    Detect and extract faces from image.
    
    Args:
        image: Input image
        max_faces: Maximum number of faces to extract
    
    Returns:
        Tuple of (extracted_faces, face_info_list)
    """
    detector = FaceDetector()
    faces_info = detector.detect_faces(image)
    
    extracted_faces = []
    for face_info in faces_info[:max_faces]:
        face = detector.extract_face(image, face_info)
        extracted_faces.append(face)
    
    return extracted_faces, faces_info


def compute_image_quality_metrics(image: np.ndarray) -> dict:
    """
    Compute basic image quality metrics.
    
    Args:
        image: Input image array
    
    Returns:
        Dictionary of quality metrics
    """
    # Convert to grayscale for some metrics
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    
    # Laplacian variance (blur detection)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    
    # Brightness
    brightness = np.mean(gray)
    
    # Contrast (standard deviation)
    contrast = np.std(gray)
    
    return {
        'blur_score': laplacian_var,
        'brightness': brightness,
        'contrast': contrast,
        'is_blurry': laplacian_var < 100,  # Threshold for blur detection
        'is_dark': brightness < 50,
        'is_low_contrast': contrast < 30
    }


# Import io for BytesIO
import io
