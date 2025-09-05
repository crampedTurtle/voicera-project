# 🤖 Multimodal Transformer Demo

A production-ready FastAPI application that demonstrates multimodal AI capabilities using transformer models for text summarization, face matching, and audio emotion classification.

## ✨ Features

- **Text Summarization**: BART-based text summarization with configurable length
- **Face Analysis**: Face matching with cosine similarity, mask detection, and blur classification
- **Audio Emotion Classification**: Wav2Vec2-based emotion detection with temperature scaling calibration
- **Consent-First Design**: All uploads require explicit user consent
- **Calibration**: Temperature scaling for confidence estimation with ECE metrics
- **Modern UI**: Clean, responsive web interface
- **Docker Support**: Easy deployment with Docker Compose
- **Comprehensive Testing**: Full test suite with pytest

## 🏗️ Architecture

```
multimodal-transformer-demo/
├── app/                          # FastAPI application
│   ├── main.py                   # Main application entry point
│   ├── config.py                 # Configuration settings
│   ├── schemas.py                # Pydantic models
│   ├── deps.py                   # Dependency injection
│   ├── utils/                    # Utility modules
│   │   ├── io.py                 # File I/O operations
│   │   ├── image.py              # Image processing
│   │   ├── audio.py              # Audio processing
│   │   ├── text.py               # Text processing
│   │   ├── calibration.py        # Model calibration
│   │   └── facenet.py            # Face recognition
│   ├── models/                   # Model implementations
│   │   ├── text_summarizer.py    # BART text summarization
│   │   ├── audio_emotion.py      # Wav2Vec2 emotion classification
│   │   ├── image_embedder.py     # ViT/InsightFace embeddings
│   │   └── image_classifiers.py  # Mask/blur classification
│   ├── routers/                  # API endpoints
│   │   ├── health.py             # Health check
│   │   ├── analyze_text.py       # Text analysis
│   │   ├── analyze_face.py       # Face analysis
│   │   └── analyze_audio.py      # Audio analysis
│   └── static/                   # Frontend assets
│       └── index.html            # Web interface
├── data/                         # Data storage
│   ├── uploads/                  # Uploaded files
│   ├── meta/                     # Metadata
│   ├── labels/                   # Training labels
│   └── gold/                     # Gold standard data
├── tests/                        # Test suite
├── docker-compose.yml            # Docker Compose configuration
├── Dockerfile                    # Docker image definition
├── requirements.txt              # Python dependencies
└── Makefile                      # Development commands
```

## 🚀 Quick Start

### Using Docker (Recommended)

1. **Clone and start the application:**
   ```bash
   git clone <repository-url>
   cd multimodal-transformer-demo
   docker compose up
   ```

2. **Access the application:**
   - Web Interface: http://localhost:8000
   - API Documentation: http://localhost:8000/docs
   - Health Check: http://localhost:8000/health

### Local Development

1. **Install dependencies:**
   ```bash
   make install
   # or
   pip install -r requirements.txt
   ```

2. **Create data directories:**
   ```bash
   make data-dirs
   ```

3. **Run the application:**
   ```bash
   make run
   # or
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```

## 🧪 Testing

```bash
# Run all tests
make test

# Run specific test files
pytest tests/test_health.py -v
pytest tests/test_text_api.py -v
pytest tests/test_face_api.py -v
pytest tests/test_audio_api.py -v

# Run with coverage
pytest --cov=app tests/
```

## 📊 Models Used

### Text Summarization
- **Model**: `facebook/bart-base`
- **Task**: Abstractive text summarization
- **Features**: Configurable length, token counting, compression ratio

### Face Analysis
- **Embedding Model**: `vit_small_patch16_224.dino` (ViT) or InsightFace
- **Face Detection**: MediaPipe
- **Tasks**: Face matching, mask detection, blur classification
- **Similarity**: Cosine similarity with configurable threshold (default: 0.62)

### Audio Emotion Classification
- **Model**: `superb/wav2vec2-base-superb-er`
- **Task**: Emotion classification (7 classes)
- **Calibration**: Temperature scaling with ECE computation
- **Features**: Top-3 emotions, confidence scores, calibration metrics

## 🔧 Configuration

Key configuration options in `app/config.py`:

```python
# Model thresholds
FACE_MATCH_THRESHOLD = 0.62
AUDIO_TEMPERATURE = 1.3

# File upload limits
MAX_FILE_SIZE = 50MB
ALLOWED_IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp"]
ALLOWED_AUDIO_EXTENSIONS = [".wav", ".mp3", ".flac", ".m4a"]
```

## 📡 API Endpoints

### Health Check
```bash
curl http://localhost:8000/health
```

### Text Summarization
```bash
curl -X POST "http://localhost:8000/analyze/text" \
  -H "Content-Type: application/json" \
  -d '{"text": "Your text here...", "max_length": 100}'
```

### Face Analysis
```bash
curl -X POST "http://localhost:8000/analyze/face" \
  -F "file1=@image1.jpg" \
  -F "file2=@image2.jpg" \
  -F "consent=true"
```

### Audio Emotion Analysis
```bash
curl -X POST "http://localhost:8000/analyze/audio" \
  -F "file=@audio.wav" \
  -F "consent=true"
```

## 🔄 Model Swapping

### Text Models
To use T5 instead of BART:
```python
# In app/config.py
MODEL_CONFIG["text"]["model_name"] = "t5-base"
```

### Image Models
To use CLIP instead of ViT:
```python
# In app/config.py
MODEL_CONFIG["image"]["embedding_model"] = "clip-vit-base-patch32"
```

### Audio Models
To use WavLM instead of Wav2Vec2:
```python
# In app/config.py
MODEL_CONFIG["audio"]["model_name"] = "microsoft/wavlm-base"
```

## 🎯 Calibration

The audio emotion classifier includes temperature scaling for better confidence calibration:

- **Temperature Scaling**: Post-hoc calibration using validation data
- **ECE Computation**: Expected Calibration Error for model evaluation
- **Confidence Intervals**: Uncertainty quantification for predictions

To calibrate the model:
```bash
curl -X POST "http://localhost:8000/analyze/audio/calibrate" \
  -H "Content-Type: application/json" \
  -d '{"logits": [[...]], "labels": [...]}' \
  -F "consent=true"
```

## ⚖️ Ethics & Limitations

This demo includes important ethical considerations:

- **Consent-First**: All data processing requires explicit user consent
- **Signal-Based**: Outputs are signal-based indicators, not psychological assessments
- **No Identity Verification**: Face matching is for similarity, not identity verification
- **Not Lie Detection**: Audio emotion analysis is not suitable for lie detection
- **Human Oversight**: All outputs should be reviewed by humans for high-stakes decisions

## 🛠️ Development

### Code Quality
```bash
# Format code
make fmt

# Run linting
make lint

# Full test suite
make test-full
```

### Docker Development
```bash
# Development with hot reload
make docker-run-dev

# View logs
make docker-logs

# Stop containers
make docker-stop
```

## 📈 Performance

- **Memory Usage**: ~2-4GB RAM (depending on models loaded)
- **Response Times**: 
  - Text: ~1-3 seconds
  - Face: ~2-5 seconds
  - Audio: ~3-8 seconds
- **Concurrent Users**: Supports multiple concurrent requests
- **File Limits**: 50MB max file size

## 🔒 Security

- **File Validation**: Strict file type and size validation
- **Consent Tracking**: All uploads logged with consent metadata
- **CORS Configuration**: Configurable cross-origin resource sharing
- **Input Sanitization**: All inputs validated and sanitized

## 📝 License

This project is for demonstration purposes. Please ensure compliance with model licenses and applicable regulations when using in production.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📞 Support

For issues and questions:
- Check the API documentation at `/docs`
- Review the test files for usage examples
- Open an issue in the repository

---

**⚠️ Disclaimer**: This is a demonstration application. All AI outputs should be reviewed by humans and are not suitable for high-stakes decisions without proper validation and oversight.
