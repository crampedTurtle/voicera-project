"""Configuration settings for the multimodal transformer demo."""

import os
from pathlib import Path
from typing import Dict, Any

# Base paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
META_DIR = DATA_DIR / "meta"
LABELS_DIR = DATA_DIR / "labels"
GOLD_DIR = DATA_DIR / "gold"

# Model configurations
MODEL_CONFIG = {
    "text": {
        "model_name": "facebook/bart-base",
        "max_length": 512,
        "min_length": 50,
    },
    "audio": {
        "model_name": "superb/wav2vec2-base-superb-er",
        "sample_rate": 16000,
        "max_duration": 30.0,  # seconds
        "temperature": 1.3,  # for calibration
    },
    "image": {
        "embedding_model": "vit_small_patch16_224.dino",
        "face_detection_model": "mediapipe",
        "image_size": 224,
        "face_match_threshold": 0.62,
        "mask_blur_model": "vit_small_patch16_224",  # TODO: implement trained head
    }
}

# API settings
API_CONFIG = {
    "title": "Multimodal Transformer Demo",
    "description": "AI-powered analysis of text, audio, and images using transformer models",
    "version": "1.0.0",
    "host": "0.0.0.0",
    "port": 8000,
    "cors_origins": ["*"],  # Configure appropriately for production
}

# File upload settings
UPLOAD_CONFIG = {
    "max_file_size": 50 * 1024 * 1024,  # 50MB
    "allowed_image_extensions": [".jpg", ".jpeg", ".png", ".bmp"],
    "allowed_audio_extensions": [".wav", ".mp3", ".flac", ".m4a"],
    "allowed_text_max_length": 10000,
}

# Calibration settings
CALIBRATION_CONFIG = {
    "audio_temperature": 1.3,
    "ece_bins": 10,
    "confidence_threshold": 0.5,
}

# Ethics and limitations
LIMITATIONS = {
    "face_matching": "Signal-based similarity indicators. Not suitable for identity verification or security applications.",
    "emotion_detection": "Calibrated emotion classification from audio signals. Not lie detection or psychological assessment.",
    "text_summarization": "Automated summarization may miss nuanced context. Review for accuracy.",
    "general": "All outputs are signal-based indicators with calibration. Not suitable for high-stakes decisions without human oversight."
}

# Create directories if they don't exist
for directory in [DATA_DIR, UPLOADS_DIR, META_DIR, LABELS_DIR, GOLD_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
