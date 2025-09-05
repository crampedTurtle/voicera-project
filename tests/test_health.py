"""Tests for health check endpoint."""

import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_check():
    """Test health check endpoint returns 200 OK."""
    response = client.get("/health")
    assert response.status_code == 200
    
    data = response.json()
    assert data["ok"] is True
    assert "version" in data
    assert data["version"] == "1.0.0"


def test_health_check_content_type():
    """Test health check returns JSON content type."""
    response = client.get("/health")
    assert response.headers["content-type"] == "application/json"


def test_health_check_structure():
    """Test health check response structure."""
    response = client.get("/health")
    data = response.json()
    
    # Check required fields
    required_fields = ["ok", "version"]
    for field in required_fields:
        assert field in data
    
    # Check data types
    assert isinstance(data["ok"], bool)
    assert isinstance(data["version"], str)
