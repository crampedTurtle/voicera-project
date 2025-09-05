"""Face analysis endpoints."""

from fastapi import APIRouter, HTTPException, status, Depends, Request, UploadFile, File, Form
from ..schemas import FaceAnalysisRequest, FaceAnalysisResponse, EmbeddingStats, ThresholdInfo, ErrorResponse
from ..models.image_embedder import get_image_embedder
from ..models.image_classifiers import get_image_classifier
from ..deps import get_client_ip, save_upload_metadata, validate_file_size, validate_file_extension
from ..utils.io import save_uploaded_file, save_metadata
from ..config import LIMITATIONS, MODEL_CONFIG, UPLOAD_CONFIG
import numpy as np

router = APIRouter()


@router.post("/analyze/face", response_model=FaceAnalysisResponse)
async def analyze_face(
    file1: UploadFile = File(..., description="First image file"),
    file2: UploadFile = File(None, description="Second image file for comparison"),
    consent: bool = Form(..., description="User consent for face analysis"),
    client_request: Request = None,
    client_ip: str = Depends(get_client_ip)
):
    """
    Analyze face images for similarity, mask detection, and blur detection.
    
    Args:
        file1: First image file (required)
        file2: Second image file (optional, for comparison)
        consent: User consent for face analysis
        client_request: FastAPI request object
        client_ip: Client IP address
    
    Returns:
        Face analysis response with similarity, mask/blur probabilities
    """
    if not consent:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Consent is required for face analysis"
        )
    
    try:
        # Validate file extensions
        validate_file_extension(file1.filename, UPLOAD_CONFIG["allowed_image_extensions"])
        if file2:
            validate_file_extension(file2.filename, UPLOAD_CONFIG["allowed_image_extensions"])
        
        # Read file contents
        file1_content = await file1.read()
        validate_file_size(len(file1_content))
        
        file2_content = None
        if file2:
            file2_content = await file2.read()
            validate_file_size(len(file2_content))
        
        # Save files and metadata
        file1_id, file1_saved_name = save_uploaded_file(file1_content, file1.filename, "image")
        save_metadata(file1_id, "image", file1.filename, client_ip)
        
        file2_id = None
        if file2_content:
            file2_id, file2_saved_name = save_uploaded_file(file2_content, file2.filename, "image")
            save_metadata(file2_id, "image", file2.filename, client_ip)
        
        # Get model instances
        embedder = get_image_embedder()
        classifier = get_image_classifier()
        
        # Extract embeddings
        embedding1_result = embedder.extract_face_embedding(file1_content)
        
        if not embedding1_result["face_detected"]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No face detected in the first image"
            )
        
        embedding1 = np.array(embedding1_result["embedding"])
        embedding_stats1 = EmbeddingStats(
            embedding_dim=embedding1_result["embedding_dim"],
            norm=embedding1_result["embedding_stats"]["norm"],
            face_detected=True
        )
        
        embedding_stats_list = [embedding_stats1]
        similarity = None
        
        # Process second image if provided
        if file2_content:
            embedding2_result = embedder.extract_face_embedding(file2_content)
            
            if not embedding2_result["face_detected"]:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="No face detected in the second image"
                )
            
            embedding2 = np.array(embedding2_result["embedding"])
            similarity = embedder.compute_similarity(embedding1, embedding2)
            
            embedding_stats2 = EmbeddingStats(
                embedding_dim=embedding2_result["embedding_dim"],
                norm=embedding2_result["embedding_stats"]["norm"],
                face_detected=True
            )
            embedding_stats_list.append(embedding_stats2)
        
        # Classify mask and blur for first image
        classification_result = classifier.predict_mask_blur(file1_content)
        
        # Create threshold info
        threshold = MODEL_CONFIG["image"]["face_match_threshold"]
        threshold_info = ThresholdInfo(
            threshold=threshold,
            interpretation=f"Similarity scores above {threshold} suggest the same person"
        )
        
        return FaceAnalysisResponse(
            similarity=similarity,
            embedding_stats=embedding_stats_list,
            mask_prob=classification_result["mask_prob"],
            blur_prob=classification_result["blur_prob"],
            threshold_info=threshold_info,
            limitations=LIMITATIONS["face_matching"]
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Face analysis failed: {str(e)}"
        )


@router.get("/analyze/face/model-info")
async def get_face_model_info():
    """Get information about the face analysis models."""
    try:
        embedder = get_image_embedder()
        classifier = get_image_classifier()
        
        return {
            "embedder_info": embedder.get_model_info(),
            "classifier_info": classifier.get_model_info(),
            "threshold": MODEL_CONFIG["image"]["face_match_threshold"]
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get model info: {str(e)}"
        )
