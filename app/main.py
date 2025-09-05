"""Main FastAPI application for multimodal transformer demo."""

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from pathlib import Path

from .config import API_CONFIG
from .routers import health, analyze_text, analyze_face, analyze_audio
from .utils.io import ensure_directories

# Ensure data directories exist
ensure_directories()

# Create FastAPI app
app = FastAPI(
    title=API_CONFIG["title"],
    description=API_CONFIG["description"],
    version=API_CONFIG["version"]
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=API_CONFIG["cors_origins"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(health.router, tags=["health"])
app.include_router(analyze_text.router, tags=["text"])
app.include_router(analyze_face.router, tags=["face"])
app.include_router(analyze_audio.router, tags=["audio"])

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
                <p>API is running! Frontend not found.</p>
                <p>Available endpoints:</p>
                <ul>
                    <li><a href="/docs">API Documentation</a></li>
                    <li><a href="/health">Health Check</a></li>
                </ul>
            </body>
        </html>
        """


@app.get("/docs-redirect")
async def redirect_to_docs():
    """Redirect to API documentation."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/docs")


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=API_CONFIG["host"],
        port=API_CONFIG["port"],
        reload=True
    )
