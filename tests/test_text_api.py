"""Tests for text analysis API endpoints."""

import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_text_summarization_success():
    """Test successful text summarization."""
    test_text = """
    Artificial intelligence (AI) is intelligence demonstrated by machines, 
    in contrast to the natural intelligence displayed by humans and animals. 
    Leading AI textbooks define the field as the study of "intelligent agents": 
    any device that perceives its environment and takes actions that maximize 
    its chance of successfully achieving its goals. The term "artificial intelligence" 
    is often used to describe machines that mimic "cognitive" functions that humans 
    associate with the human mind, such as "learning" and "problem solving".
    """
    
    response = client.post(
        "/analyze/text",
        json={
            "text": test_text,
            "max_length": 100
        }
    )
    
    assert response.status_code == 200
    
    data = response.json()
    assert "summary" in data
    assert "model" in data
    assert "tokens_in" in data
    assert "tokens_out" in data
    assert "limitations" in data
    
    # Check that summary is shorter than input
    assert len(data["summary"]) < len(test_text)
    assert data["tokens_out"] < data["tokens_in"]


def test_text_summarization_min_length():
    """Test text summarization with minimum length requirement."""
    short_text = "AI is cool."
    
    response = client.post(
        "/analyze/text",
        json={
            "text": short_text,
            "max_length": 50
        }
    )
    
    # Should still work with short text
    assert response.status_code == 200


def test_text_summarization_empty_text():
    """Test text summarization with empty text."""
    response = client.post(
        "/analyze/text",
        json={
            "text": "",
            "max_length": 100
        }
    )
    
    assert response.status_code == 400


def test_text_summarization_invalid_max_length():
    """Test text summarization with invalid max_length."""
    test_text = "This is a test text for summarization."
    
    response = client.post(
        "/analyze/text",
        json={
            "text": test_text,
            "max_length": 10  # Too small
        }
    )
    
    assert response.status_code == 400


def test_text_model_info():
    """Test text model info endpoint."""
    response = client.get("/analyze/text/model-info")
    
    assert response.status_code == 200
    
    data = response.json()
    assert "model_name" in data
    assert "model_type" in data
    assert "is_loaded" in data


def test_text_summarization_large_text():
    """Test text summarization with large text."""
    # Create a large text by repeating a paragraph
    paragraph = """
    Machine learning is a subset of artificial intelligence that focuses on 
    algorithms that can learn from data. It has applications in many fields 
    including computer vision, natural language processing, and robotics.
    """
    
    large_text = paragraph * 50  # Make it quite large
    
    response = client.post(
        "/analyze/text",
        json={
            "text": large_text,
            "max_length": 150
        }
    )
    
    assert response.status_code == 200
    
    data = response.json()
    assert len(data["summary"]) > 0
    assert data["tokens_out"] <= 150  # Should respect max_length
