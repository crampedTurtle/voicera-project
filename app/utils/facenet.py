"""Face recognition utilities using InsightFace (optional fallback to ViT)."""

import numpy as np
from typing import Optional, Tuple, List
import cv2
from pathlib import Path

try:
    import insightface
    from insightface.app import FaceAnalysis
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False

from .image import FaceDetector, preprocess_image


class FaceEmbedder:
    """Face embedding extraction with InsightFace or ViT fallback."""
    
    def __init__(self, use_insightface: bool = True):
        self.use_insightface = use_insightface and INSIGHTFACE_AVAILABLE
        self.face_detector = FaceDetector()
        
        if self.use_insightface:
            try:
                self.face_app = FaceAnalysis(name='buffalo_l')
                self.face_app.prepare(ctx_id=0, det_size=(640, 640))
                print("Using InsightFace for face embeddings")
            except Exception as e:
                print(f"Failed to initialize InsightFace: {e}")
                self.use_insightface = False
        
        if not self.use_insightface:
            print("Using ViT fallback for face embeddings")
            # TODO: Initialize ViT model for face embeddings
            self.vit_model = None
    
    def extract_embedding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract face embedding from image.
        
        Args:
            image: Input image (BGR format)
        
        Returns:
            Face embedding vector or None if no face detected
        """
        if self.use_insightface:
            return self._extract_insightface_embedding(image)
        else:
            return self._extract_vit_embedding(image)
    
    def _extract_insightface_embedding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Extract embedding using InsightFace."""
        try:
            faces = self.face_app.get(image)
            if faces:
                # Return embedding of the largest face
                largest_face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
                return largest_face.embedding
            return None
        except Exception as e:
            print(f"InsightFace embedding extraction failed: {e}")
            return None
    
    def _extract_vit_embedding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Extract embedding using ViT (fallback implementation)."""
        try:
            # Detect faces first
            faces_info = self.face_detector.detect_faces(image)
            if not faces_info:
                return None
            
            # Extract the largest face
            largest_face_info = max(faces_info, key=lambda f: f['bbox']['width'] * f['bbox']['height'])
            face_crop = self.face_detector.extract_face(image, largest_face_info)
            
            # TODO: Implement ViT-based face embedding
            # For now, return a dummy embedding
            dummy_embedding = np.random.randn(512).astype(np.float32)
            dummy_embedding = dummy_embedding / np.linalg.norm(dummy_embedding)
            
            return dummy_embedding
            
        except Exception as e:
            print(f"ViT embedding extraction failed: {e}")
            return None
    
    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding
            embedding2: Second embedding
        
        Returns:
            Cosine similarity score
        """
        # Normalize embeddings
        emb1_norm = embedding1 / np.linalg.norm(embedding1)
        emb2_norm = embedding2 / np.linalg.norm(embedding2)
        
        # Compute cosine similarity
        similarity = np.dot(emb1_norm, emb2_norm)
        
        return float(similarity)
    
    def batch_extract_embeddings(self, images: List[np.ndarray]) -> List[Optional[np.ndarray]]:
        """
        Extract embeddings from multiple images.
        
        Args:
            images: List of input images
        
        Returns:
            List of embeddings (None for images without faces)
        """
        embeddings = []
        for image in images:
            embedding = self.extract_embedding(image)
            embeddings.append(embedding)
        
        return embeddings


def compare_faces(
    image1_path: str,
    image2_path: str,
    threshold: float = 0.62
) -> Tuple[bool, float, dict]:
    """
    Compare two face images and determine if they're the same person.
    
    Args:
        image1_path: Path to first image
        image2_path: Path to second image
        threshold: Similarity threshold for match
    
    Returns:
        Tuple of (is_match, similarity_score, metadata)
    """
    embedder = FaceEmbedder()
    
    # Load and preprocess images
    image1 = cv2.imread(str(image1_path))
    image2 = cv2.imread(str(image2_path))
    
    if image1 is None or image2 is None:
        return False, 0.0, {"error": "Could not load images"}
    
    # Extract embeddings
    embedding1 = embedder.extract_embedding(image1)
    embedding2 = embedder.extract_embedding(image2)
    
    if embedding1 is None or embedding2 is None:
        return False, 0.0, {"error": "No face detected in one or both images"}
    
    # Compute similarity
    similarity = embedder.compute_similarity(embedding1, embedding2)
    is_match = similarity >= threshold
    
    metadata = {
        "embedding_dim": len(embedding1),
        "threshold_used": threshold,
        "method": "insightface" if embedder.use_insightface else "vit_fallback"
    }
    
    return is_match, similarity, metadata


def get_face_embedding_stats(embedding: np.ndarray) -> dict:
    """
    Get statistics about a face embedding.
    
    Args:
        embedding: Face embedding vector
    
    Returns:
        Dictionary of embedding statistics
    """
    return {
        "embedding_dim": len(embedding),
        "norm": float(np.linalg.norm(embedding)),
        "mean": float(np.mean(embedding)),
        "std": float(np.std(embedding)),
        "min": float(np.min(embedding)),
        "max": float(np.max(embedding))
    }
