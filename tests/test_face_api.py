"""Tests for face analysis API endpoints."""

import pytest
import io
from PIL import Image
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def create_test_image(width=224, height=224, color=(255, 0, 0)):
    """Create a test image for testing."""
    image = Image.new('RGB', (width, height), color)
    img_byte_arr = io.BytesIO()
    image.save(img_byte_arr, format='PNG')
    img_byte_arr.seek(0)
    return img_byte_arr.getvalue()


def test_face_analysis_single_image():
    """Test face analysis with single image."""
    test_image = create_test_image()
    
    response = client.post(
        "/analyze/face",
        files={
            "file1": ("test1.png", test_image, "image/png")
        },
        data={"consent": True}
    )
    
    # Note: This will likely fail with "no face detected" since we're using a solid color image
    # But we can test the response structure
    assert response.status_code in [200, 400]
    
    if response.status_code == 200:
        data = response.json()
        assert "embedding_stats" in data
        assert "mask_prob" in data
        assert "blur_prob" in data
        assert "threshold_info" in data
        assert "limitations" in data
        assert "similarity" not in data  # No second image provided


def test_face_analysis_two_images():
    """Test face analysis with two images."""
    test_image1 = create_test_image(color=(255, 0, 0))
    test_image2 = create_test_image(color=(0, 255, 0))
    
    response = client.post(
        "/analyze/face",
        files={
            "file1": ("test1.png", test_image1, "image/png"),
            "file2": ("test2.png", test_image2, "image/png")
        },
        data={"consent": True}
    )
    
    # Note: This will likely fail with "no face detected" since we're using solid color images
    assert response.status_code in [200, 400]
    
    if response.status_code == 200:
        data = response.json()
        assert "similarity" in data
        assert "embedding_stats" in data
        assert len(data["embedding_stats"]) == 2


def test_face_analysis_no_consent():
    """Test face analysis without consent."""
    test_image = create_test_image()
    
    response = client.post(
        "/analyze/face",
        files={
            "file1": ("test1.png", test_image, "image/png")
        },
        data={"consent": False}
    )
    
    assert response.status_code == 403
    assert "consent" in response.json()["detail"].lower()


def test_face_analysis_no_file():
    """Test face analysis without file."""
    response = client.post(
        "/analyze/face",
        data={"consent": True}
    )
    
    assert response.status_code == 422  # Validation error


def test_face_analysis_invalid_file_type():
    """Test face analysis with invalid file type."""
    # Create a text file instead of image
    text_content = b"This is not an image"
    
    response = client.post(
        "/analyze/face",
        files={
            "file1": ("test.txt", text_content, "text/plain")
        },
        data={"consent": True}
    )
    
    assert response.status_code == 400


def test_face_model_info():
    """Test face model info endpoint."""
    response = client.get("/analyze/face/model-info")
    
    assert response.status_code == 200
    
    data = response.json()
    assert "embedder_info" in data
    assert "classifier_info" in data
    assert "threshold" in data


def test_face_analysis_response_structure():
    """Test face analysis response structure when successful."""
    # This test assumes we have a way to create images with faces
    # For now, we'll test the expected structure based on the API design
    
    test_image = create_test_image()
    
    response = client.post(
        "/analyze/face",
        files={
            "file1": ("test1.png", test_image, "image/png")
        },
        data={"consent": True}
    )
    
    # Even if it fails due to no face detected, we can check error structure
    if response.status_code == 400:
        data = response.json()
        assert "detail" in data
    elif response.status_code == 200:
        data = response.json()
        # Check required fields
        required_fields = [
            "embedding_stats", "mask_prob", "blur_prob", 
            "threshold_info", "limitations"
        ]
        for field in required_fields:
            assert field in data
        
        # Check data types
        assert isinstance(data["mask_prob"], (int, float))
        assert isinstance(data["blur_prob"], (int, float))
        assert isinstance(data["embedding_stats"], list)
        assert isinstance(data["threshold_info"], dict)
        assert isinstance(data["limitations"], str)
