"""Audio processing utilities for emotion classification."""

import librosa
import numpy as np
import soundfile as sf
from typing import Tuple, Optional, Union
from pathlib import Path
import io

from ..config import MODEL_CONFIG


def load_audio(
    audio_path: Union[str, Path, bytes],
    target_sr: int = 16000,
    max_duration: Optional[float] = None
) -> Tuple[np.ndarray, int]:
    """
    Load and preprocess audio file.
    
    Args:
        audio_path: Path to audio file or audio bytes
        target_sr: Target sample rate
        max_duration: Maximum duration in seconds (None for no limit)
    
    Returns:
        Tuple of (audio_array, sample_rate)
    """
    if isinstance(audio_path, bytes):
        # Load from bytes
        audio, sr = librosa.load(io.BytesIO(audio_path), sr=target_sr)
    else:
        # Load from file path
        audio, sr = librosa.load(str(audio_path), sr=target_sr)
    
    # Truncate if too long
    if max_duration is not None:
        max_samples = int(max_duration * target_sr)
        if len(audio) > max_samples:
            audio = audio[:max_samples]
    
    return audio, sr


def preprocess_audio(
    audio: np.ndarray,
    sr: int,
    normalize: bool = True,
    remove_silence: bool = True
) -> np.ndarray:
    """
    Preprocess audio for model input.
    
    Args:
        audio: Audio array
        sr: Sample rate
        normalize: Whether to normalize audio
        remove_silence: Whether to remove leading/trailing silence
    
    Returns:
        Preprocessed audio array
    """
    # Remove silence
    if remove_silence:
        audio, _ = librosa.effects.trim(audio, top_db=20)
    
    # Normalize
    if normalize:
        audio = librosa.util.normalize(audio)
    
    return audio


def extract_audio_features(
    audio: np.ndarray,
    sr: int,
    feature_type: str = "mfcc"
) -> np.ndarray:
    """
    Extract audio features for analysis.
    
    Args:
        audio: Audio array
        sr: Sample rate
        feature_type: Type of features to extract
    
    Returns:
        Feature array
    """
    if feature_type == "mfcc":
        features = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    elif feature_type == "melspectrogram":
        features = librosa.feature.melspectrogram(y=audio, sr=sr)
    elif feature_type == "spectral_centroid":
        features = librosa.feature.spectral_centroid(y=audio, sr=sr)
    else:
        raise ValueError(f"Unknown feature type: {feature_type}")
    
    return features


def compute_audio_quality_metrics(audio: np.ndarray, sr: int) -> dict:
    """
    Compute audio quality metrics.
    
    Args:
        audio: Audio array
        sr: Sample rate
    
    Returns:
        Dictionary of quality metrics
    """
    # RMS energy
    rms = librosa.feature.rms(y=audio)[0]
    avg_rms = np.mean(rms)
    
    # Zero crossing rate
    zcr = librosa.feature.zero_crossing_rate(audio)[0]
    avg_zcr = np.mean(zcr)
    
    # Spectral centroid
    spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    avg_spectral_centroid = np.mean(spectral_centroid)
    
    # Duration
    duration = len(audio) / sr
    
    return {
        'rms_energy': avg_rms,
        'zero_crossing_rate': avg_zcr,
        'spectral_centroid': avg_spectral_centroid,
        'duration': duration,
        'is_silent': avg_rms < 0.01,
        'is_noisy': avg_zcr > 0.1
    }


def chunk_audio(
    audio: np.ndarray,
    chunk_length: float = 5.0,
    sr: int = 16000,
    overlap: float = 0.5
) -> list:
    """
    Split audio into overlapping chunks.
    
    Args:
        audio: Audio array
        chunk_length: Length of each chunk in seconds
        sr: Sample rate
        overlap: Overlap ratio between chunks
    
    Returns:
        List of audio chunks
    """
    chunk_samples = int(chunk_length * sr)
    hop_samples = int(chunk_samples * (1 - overlap))
    
    chunks = []
    for start in range(0, len(audio) - chunk_samples + 1, hop_samples):
        chunk = audio[start:start + chunk_samples]
        chunks.append(chunk)
    
    return chunks


def validate_audio_file(audio_path: Union[str, Path, bytes]) -> bool:
    """
    Validate audio file format and basic properties.
    
    Args:
        audio_path: Path to audio file or audio bytes
    
    Returns:
        True if valid, False otherwise
    """
    try:
        if isinstance(audio_path, bytes):
            audio, sr = librosa.load(io.BytesIO(audio_path), sr=None)
        else:
            audio, sr = librosa.load(str(audio_path), sr=None)
        
        # Check basic properties
        if len(audio) == 0:
            return False
        
        if sr < 8000 or sr > 48000:
            return False
        
        return True
    
    except Exception:
        return False


def get_audio_info(audio_path: Union[str, Path, bytes]) -> dict:
    """
    Get basic information about audio file.
    
    Args:
        audio_path: Path to audio file or audio bytes
    
    Returns:
        Dictionary with audio information
    """
    try:
        if isinstance(audio_path, bytes):
            audio, sr = librosa.load(io.BytesIO(audio_path), sr=None)
        else:
            audio, sr = librosa.load(str(audio_path), sr=None)
        
        duration = len(audio) / sr
        
        return {
            'sample_rate': sr,
            'duration': duration,
            'channels': 1,  # librosa loads as mono
            'samples': len(audio),
            'is_valid': True
        }
    
    except Exception as e:
        return {
            'is_valid': False,
            'error': str(e)
        }
