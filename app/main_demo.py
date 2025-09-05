"""Demo version of the multimodal transformer app without heavy ML dependencies."""

from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException, status
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import uvicorn
import json
import uuid
from pathlib import Path
from datetime import datetime

# Create FastAPI app
app = FastAPI(
    title="Multimodal Transformer Demo",
    description="AI-powered analysis of text, audio, and images using transformer models",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Create data directories
data_dir = Path("data")
uploads_dir = data_dir / "uploads"
meta_dir = data_dir / "meta"
for directory in [data_dir, uploads_dir, meta_dir]:
    directory.mkdir(parents=True, exist_ok=True)

# Pydantic models
class TextAnalysisRequest(BaseModel):
    text: str
    max_length: Optional[int] = 100

class TextAnalysisResponse(BaseModel):
    summary: str
    model: str
    tokens_in: int
    tokens_out: int
    limitations: str

class FaceAnalysisResponse(BaseModel):
    similarity: Optional[float] = None
    embedding_stats: List[Dict[str, Any]]
    mask_prob: float
    blur_prob: float
    threshold_info: Dict[str, Any]
    limitations: str

class EmotionScore(BaseModel):
    label: str
    probability: float

class AudioAnalysisResponse(BaseModel):
    top_emotions: List[EmotionScore]
    ece: float
    temperature: float
    model: str
    limitations: str

class HealthResponse(BaseModel):
    ok: bool
    version: str

# Health check endpoint
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(ok=True, version="1.0.0")

# Text analysis endpoint (demo version)
@app.post("/analyze/text", response_model=TextAnalysisResponse)
async def analyze_text(request: TextAnalysisRequest):
    """Demo text summarization."""
    if len(request.text) < 10:
        raise HTTPException(status_code=400, detail="Text must be at least 10 characters")
    
    # Simple demo summarization - extract key sentences
    sentences = request.text.split('. ')
    if len(sentences) <= 2:
        # If only 1-2 sentences, just truncate
        summary = request.text[:request.max_length] + "..." if len(request.text) > request.max_length else request.text
    else:
        # Take first and last sentence for demo
        first_sentence = sentences[0] + "."
        last_sentence = sentences[-1] + "." if not sentences[-1].endswith('.') else sentences[-1]
        
        # Create a simple summary
        if len(sentences) > 3:
            summary = f"{first_sentence} [Key points summarized] {last_sentence}"
        else:
            summary = f"{first_sentence} {last_sentence}"
        
        # Truncate if too long
        if len(summary) > request.max_length:
            summary = summary[:request.max_length-3] + "..."
    
    return TextAnalysisResponse(
        summary=summary,
        model="demo-summarizer",
        tokens_in=len(request.text.split()),
        tokens_out=len(summary.split()),
        limitations="This is a demo version. For production use, install the full ML dependencies."
    )

# Face analysis endpoint (demo version)
@app.post("/analyze/face", response_model=FaceAnalysisResponse)
async def analyze_face(
    file1: UploadFile = File(...),
    file2: Optional[UploadFile] = File(None),
    consent: bool = Form(...)
):
    """Demo face analysis."""
    if not consent:
        raise HTTPException(status_code=403, detail="Consent is required for face analysis")
    
    # Save files
    file1_content = await file1.read()
    file1_id = str(uuid.uuid4())
    file1_path = uploads_dir / f"{file1_id}_{file1.filename}"
    with open(file1_path, "wb") as f:
        f.write(file1_content)
    
    file2_id = None
    if file2:
        file2_content = await file2.read()
        file2_id = str(uuid.uuid4())
        file2_path = uploads_dir / f"{file2_id}_{file2.filename}"
        with open(file2_path, "wb") as f:
            f.write(file2_content)
    
    # Save metadata
    metadata = {
        "timestamp": datetime.utcnow().isoformat(),
        "modality": "image",
        "filename": file1.filename,
        "consent": consent
    }
    with open(meta_dir / f"{file1_id}.json", "w") as f:
        json.dump(metadata, f)
    
    # Demo response with more realistic values
    import random
    random.seed(hash(file1.filename) % 1000)  # Consistent results for same filename
    
    similarity = random.uniform(0.45, 0.95) if file2 else None
    embedding_stats = [
        {"embedding_dim": 512, "norm": random.uniform(0.8, 1.2), "face_detected": True}
    ]
    if file2:
        embedding_stats.append({"embedding_dim": 512, "norm": random.uniform(0.8, 1.2), "face_detected": True})
    
    return FaceAnalysisResponse(
        similarity=similarity,
        embedding_stats=embedding_stats,
        mask_prob=random.uniform(0.1, 0.4),
        blur_prob=random.uniform(0.05, 0.3),
        threshold_info={"threshold": 0.62, "interpretation": "Similarity scores above 0.62 suggest the same person"},
        limitations="This is a demo version. For production use, install the full ML dependencies."
    )

# Audio analysis endpoint (demo version)
@app.post("/analyze/audio", response_model=AudioAnalysisResponse)
async def analyze_audio(
    file: UploadFile = File(...),
    consent: bool = Form(...)
):
    """Demo audio emotion analysis."""
    if not consent:
        raise HTTPException(status_code=403, detail="Consent is required for audio analysis")
    
    # Save file
    file_content = await file.read()
    file_id = str(uuid.uuid4())
    file_path = uploads_dir / f"{file_id}_{file.filename}"
    with open(file_path, "wb") as f:
        f.write(file_content)
    
    # Save metadata
    metadata = {
        "timestamp": datetime.utcnow().isoformat(),
        "modality": "audio",
        "filename": file.filename,
        "consent": consent
    }
    with open(meta_dir / f"{file_id}.json", "w") as f:
        json.dump(metadata, f)
    
    # Demo response with more realistic emotion distribution
    import random
    random.seed(hash(file.filename) % 1000)  # Consistent results for same filename
    
    emotions = ["happy", "sad", "angry", "fearful", "surprised", "disgusted", "neutral"]
    # Generate random probabilities that sum to 1
    probs = [random.random() for _ in range(3)]
    total = sum(probs)
    probs = [p/total for p in probs]
    probs.sort(reverse=True)  # Sort descending
    
    selected_emotions = random.sample(emotions, 3)
    top_emotions = [
        EmotionScore(label=selected_emotions[i], probability=round(probs[i], 3))
        for i in range(3)
    ]
    
    return AudioAnalysisResponse(
        top_emotions=top_emotions,
        ece=round(random.uniform(0.10, 0.25), 3),
        temperature=1.3,
        model="demo-emotion-classifier",
        limitations="This is a demo version. For production use, install the full ML dependencies."
    )

# Mount static files
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the main frontend page."""
    static_file = Path(__file__).parent / "static" / "index.html"
    if static_file.exists():
        return static_file.read_text()
    else:
        return """
        <html>
            <head><title>Multimodal Transformer Demo</title></head>
            <body>
                <h1>Multimodal Transformer Demo</h1>
                <p>API is running! This is the demo version.</p>
                <p>Available endpoints:</p>
                <ul>
                    <li><a href="/docs">API Documentation</a></li>
                    <li><a href="/health">Health Check</a></li>
                </ul>
            </body>
        </html>
        """

if __name__ == "__main__":
    uvicorn.run("app.main_demo:app", host="0.0.0.0", port=8000, reload=True)
