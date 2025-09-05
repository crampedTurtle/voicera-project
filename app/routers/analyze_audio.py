"""Audio analysis endpoints."""

from fastapi import APIRouter, HTTPException, status, Depends, Request, UploadFile, File, Form
from ..schemas import AudioAnalysisRequest, AudioAnalysisResponse, EmotionScore, ErrorResponse
from ..models.audio_emotion import get_audio_emotion_classifier
from ..deps import get_client_ip, save_upload_metadata, validate_file_size, validate_file_extension
from ..utils.io import save_uploaded_file, save_metadata
from ..utils.audio import load_audio, preprocess_audio, validate_audio_file
from ..config import LIMITATIONS, UPLOAD_CONFIG, MODEL_CONFIG
import numpy as np

router = APIRouter()


@router.post("/analyze/audio", response_model=AudioAnalysisResponse)
async def analyze_audio(
    file: UploadFile = File(..., description="Audio file"),
    consent: bool = Form(..., description="User consent for audio analysis"),
    client_request: Request = None,
    client_ip: str = Depends(get_client_ip)
):
    """
    Analyze audio for emotion classification with calibration.
    
    Args:
        file: Audio file
        consent: User consent for audio analysis
        client_request: FastAPI request object
        client_ip: Client IP address
    
    Returns:
        Audio analysis response with emotion predictions and calibration info
    """
    if not consent:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Consent is required for audio analysis"
        )
    
    try:
        # Validate file extension
        validate_file_extension(file.filename, UPLOAD_CONFIG["allowed_audio_extensions"])
        
        # Read file contents
        file_content = await file.read()
        validate_file_size(len(file_content))
        
        # Validate audio file
        if not validate_audio_file(file_content):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid audio file format or corrupted file"
            )
        
        # Save file and metadata
        file_id, saved_filename = save_uploaded_file(file_content, file.filename, "audio")
        save_metadata(file_id, "audio", file.filename, client_ip)
        
        # Load and preprocess audio
        audio, sr = load_audio(
            file_content,
            target_sr=MODEL_CONFIG["audio"]["sample_rate"],
            max_duration=MODEL_CONFIG["audio"]["max_duration"]
        )
        
        # Preprocess audio
        audio = preprocess_audio(audio, sr, normalize=True, remove_silence=True)
        
        # Get emotion classifier
        classifier = get_audio_emotion_classifier()
        
        # Predict emotions
        result = classifier.predict(audio, sample_rate=sr)
        
        # Convert to response format
        top_emotions = [
            EmotionScore(label=emotion["label"], probability=emotion["probability"])
            for emotion in result["top_emotions"]
        ]
        
        return AudioAnalysisResponse(
            top_emotions=top_emotions,
            ece=result["ece"],
            temperature=result["temperature"],
            model=result["model"],
            limitations=LIMITATIONS["emotion_detection"]
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Audio analysis failed: {str(e)}"
        )


@router.get("/analyze/audio/model-info")
async def get_audio_model_info():
    """Get information about the audio emotion classification model."""
    try:
        classifier = get_audio_emotion_classifier()
        return classifier.get_model_info()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get model info: {str(e)}"
        )


@router.post("/analyze/audio/calibrate")
async def calibrate_audio_model(
    logits: list,
    labels: list,
    consent: bool = Form(..., description="User consent for model calibration")
):
    """
    Calibrate the audio emotion model using validation data.
    
    Args:
        logits: Raw model logits (N, num_classes)
        labels: True labels (N,)
        consent: User consent for calibration
    
    Returns:
        Calibration result
    """
    if not consent:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Consent is required for model calibration"
        )
    
    try:
        # Convert to numpy arrays
        logits_array = np.array(logits)
        labels_array = np.array(labels)
        
        # Validate inputs
        if len(logits_array.shape) != 2:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Logits must be 2D array (N, num_classes)"
            )
        
        if len(labels_array.shape) != 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Labels must be 1D array"
            )
        
        if logits_array.shape[0] != labels_array.shape[0]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Number of logits and labels must match"
            )
        
        # Get classifier and calibrate
        classifier = get_audio_emotion_classifier()
        classifier.calibrate(logits_array, labels_array)
        
        return {
            "message": "Model calibrated successfully",
            "temperature": classifier._temperature_scaler.temperature,
            "samples_used": len(labels_array)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model calibration failed: {str(e)}"
        )
