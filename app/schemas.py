"""Pydantic schemas for request and response models."""

from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field, validator
import uuid


class ConsentRequest(BaseModel):
    """Base model for requests requiring consent."""
    consent: bool = Field(..., description="User consent for data processing")
    
    @validator('consent')
    def consent_must_be_true(cls, v):
        if not v:
            raise ValueError('Consent must be explicitly granted')
        return v


class TextAnalysisRequest(BaseModel):
    """Request model for text summarization."""
    text: str = Field(..., min_length=10, max_length=10000, description="Text to summarize")
    max_length: Optional[int] = Field(100, ge=50, le=500, description="Maximum summary length")


class TextAnalysisResponse(BaseModel):
    """Response model for text summarization."""
    summary: str = Field(..., description="Generated summary")
    model: str = Field(..., description="Model used for summarization")
    tokens_in: int = Field(..., description="Number of input tokens")
    tokens_out: int = Field(..., description="Number of output tokens")
    limitations: str = Field(..., description="Usage limitations and disclaimers")


class FaceAnalysisRequest(ConsentRequest):
    """Request model for face analysis."""
    file1: str = Field(..., description="First image file (base64 or file path)")
    file2: Optional[str] = Field(None, description="Second image file for comparison")
    consent: bool = Field(..., description="User consent for face analysis")


class EmbeddingStats(BaseModel):
    """Statistics about face embeddings."""
    embedding_dim: int
    norm: float
    face_detected: bool


class ThresholdInfo(BaseModel):
    """Information about similarity thresholds."""
    threshold: float
    interpretation: str


class FaceAnalysisResponse(BaseModel):
    """Response model for face analysis."""
    similarity: Optional[float] = Field(None, description="Cosine similarity between faces")
    embedding_stats: List[EmbeddingStats] = Field(..., description="Statistics for each embedding")
    mask_prob: float = Field(..., description="Probability of mask detection")
    blur_prob: float = Field(..., description="Probability of blur detection")
    threshold_info: ThresholdInfo = Field(..., description="Threshold interpretation")
    limitations: str = Field(..., description="Usage limitations and disclaimers")


class EmotionScore(BaseModel):
    """Individual emotion classification result."""
    label: str = Field(..., description="Emotion label")
    probability: float = Field(..., ge=0.0, le=1.0, description="Calibrated probability")


class AudioAnalysisRequest(ConsentRequest):
    """Request model for audio emotion analysis."""
    file: str = Field(..., description="Audio file (base64 or file path)")
    consent: bool = Field(..., description="User consent for audio analysis")


class AudioAnalysisResponse(BaseModel):
    """Response model for audio emotion analysis."""
    top_emotions: List[EmotionScore] = Field(..., description="Top 3 emotion predictions")
    ece: float = Field(..., description="Expected Calibration Error")
    temperature: float = Field(..., description="Temperature used for calibration")
    model: str = Field(..., description="Model used for emotion classification")
    limitations: str = Field(..., description="Usage limitations and disclaimers")


class HealthResponse(BaseModel):
    """Health check response."""
    ok: bool = Field(True, description="Service health status")
    version: str = Field(..., description="API version")


class UploadMetadata(BaseModel):
    """Metadata for uploaded files."""
    consent_version: str = Field("1.0", description="Version of consent agreement")
    timestamp: str = Field(..., description="Upload timestamp")
    modality: str = Field(..., description="Data modality (text/audio/image)")
    filename: str = Field(..., description="Original filename")
    client_ip: Optional[str] = Field(None, description="Client IP address")
    file_id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="Unique file identifier")


class ErrorResponse(BaseModel):
    """Error response model."""
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Additional error details")
    code: Optional[str] = Field(None, description="Error code")
