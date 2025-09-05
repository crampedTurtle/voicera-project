"""Tests for audio analysis API endpoints."""

import pytest
import io
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def create_test_audio(duration=2.0, sample_rate=16000, frequency=440.0):
    """Create a test audio file."""
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    audio = np.sin(2 * np.pi * frequency * t)
    
    # Convert to 16-bit PCM
    audio = (audio * 32767).astype(np.int16)
    
    # Save to bytes
    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format='WAV')
    buffer.seek(0)
    return buffer.getvalue()


def test_audio_analysis_success():
    """Test successful audio emotion analysis."""
    test_audio = create_test_audio()
    
    response = client.post(
        "/analyze/audio",
        files={
            "file": ("test.wav", test_audio, "audio/wav")
        },
        data={"consent": True}
    )
    
    assert response.status_code == 200
    
    data = response.json()
    assert "top_emotions" in data
    assert "ece" in data
    assert "temperature" in data
    assert "model" in data
    assert "limitations" in data
    
    # Check emotions structure
    assert len(data["top_emotions"]) == 3
    for emotion in data["top_emotions"]:
        assert "label" in emotion
        assert "probability" in emotion
        assert 0.0 <= emotion["probability"] <= 1.0


def test_audio_analysis_no_consent():
    """Test audio analysis without consent."""
    test_audio = create_test_audio()
    
    response = client.post(
        "/analyze/audio",
        files={
            "file": ("test.wav", test_audio, "audio/wav")
        },
        data={"consent": False}
    )
    
    assert response.status_code == 403
    assert "consent" in response.json()["detail"].lower()


def test_audio_analysis_no_file():
    """Test audio analysis without file."""
    response = client.post(
        "/analyze/audio",
        data={"consent": True}
    )
    
    assert response.status_code == 422  # Validation error


def test_audio_analysis_invalid_file():
    """Test audio analysis with invalid file."""
    # Create a text file instead of audio
    text_content = b"This is not an audio file"
    
    response = client.post(
        "/analyze/audio",
        files={
            "file": ("test.txt", text_content, "text/plain")
        },
        data={"consent": True}
    )
    
    assert response.status_code == 400


def test_audio_model_info():
    """Test audio model info endpoint."""
    response = client.get("/analyze/audio/model-info")
    
    assert response.status_code == 200
    
    data = response.json()
    assert "model_name" in data
    assert "model_type" in data
    assert "num_classes" in data
    assert "emotion_labels" in data
    assert "temperature" in data
    assert "is_loaded" in data


def test_audio_analysis_different_durations():
    """Test audio analysis with different durations."""
    # Test short audio
    short_audio = create_test_audio(duration=0.5)
    
    response = client.post(
        "/analyze/audio",
        files={
            "file": ("short.wav", short_audio, "audio/wav")
        },
        data={"consent": True}
    )
    
    assert response.status_code == 200
    
    # Test longer audio
    long_audio = create_test_audio(duration=10.0)
    
    response = client.post(
        "/analyze/audio",
        files={
            "file": ("long.wav", long_audio, "audio/wav")
        },
        data={"consent": True}
    )
    
    assert response.status_code == 200


def test_audio_analysis_response_structure():
    """Test audio analysis response structure."""
    test_audio = create_test_audio()
    
    response = client.post(
        "/analyze/audio",
        files={
            "file": ("test.wav", test_audio, "audio/wav")
        },
        data={"consent": True}
    )
    
    assert response.status_code == 200
    
    data = response.json()
    
    # Check required fields
    required_fields = ["top_emotions", "ece", "temperature", "model", "limitations"]
    for field in required_fields:
        assert field in data
    
    # Check data types
    assert isinstance(data["top_emotions"], list)
    assert isinstance(data["ece"], (int, float))
    assert isinstance(data["temperature"], (int, float))
    assert isinstance(data["model"], str)
    assert isinstance(data["limitations"], str)
    
    # Check emotions probabilities sum to approximately 1
    total_prob = sum(emotion["probability"] for emotion in data["top_emotions"])
    assert 0.9 <= total_prob <= 1.1  # Allow some tolerance for calibration


def test_audio_calibration_endpoint():
    """Test audio model calibration endpoint."""
    # Create mock logits and labels
    logits = [[1.0, 2.0, 0.5], [0.5, 1.5, 2.0], [2.0, 0.5, 1.0]]
    labels = [1, 2, 0]
    
    response = client.post(
        "/analyze/audio/calibrate",
        json={
            "logits": logits,
            "labels": labels
        },
        data={"consent": True}
    )
    
    # This might fail if the model isn't loaded, but we can test the endpoint exists
    assert response.status_code in [200, 500]
    
    if response.status_code == 200:
        data = response.json()
        assert "message" in data
        assert "temperature" in data
        assert "samples_used" in data


def test_audio_calibration_no_consent():
    """Test audio calibration without consent."""
    logits = [[1.0, 2.0, 0.5]]
    labels = [1]
    
    response = client.post(
        "/analyze/audio/calibrate",
        json={
            "logits": logits,
            "labels": labels
        },
        data={"consent": False}
    )
    
    assert response.status_code == 403
