"""File I/O utilities for handling uploads and metadata."""

import json
import uuid
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime
import shutil

from ..config import UPLOADS_DIR, META_DIR
from ..schemas import UploadMetadata


def save_uploaded_file(file_content: bytes, filename: str, modality: str) -> str:
    """Save uploaded file and return unique file ID."""
    file_id = str(uuid.uuid4())
    file_extension = Path(filename).suffix
    saved_filename = f"{file_id}{file_extension}"
    
    file_path = UPLOADS_DIR / saved_filename
    with open(file_path, "wb") as f:
        f.write(file_content)
    
    return file_id, saved_filename


def save_metadata(
    file_id: str,
    modality: str,
    filename: str,
    client_ip: Optional[str] = None,
    additional_data: Optional[Dict[str, Any]] = None
) -> None:
    """Save metadata for uploaded file."""
    metadata = UploadMetadata(
        timestamp=datetime.utcnow().isoformat(),
        modality=modality,
        filename=filename,
        client_ip=client_ip
    )
    
    metadata_dict = metadata.dict()
    if additional_data:
        metadata_dict.update(additional_data)
    
    metadata_path = META_DIR / f"{file_id}.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata_dict, f, indent=2)


def load_metadata(file_id: str) -> Optional[Dict[str, Any]]:
    """Load metadata for a file."""
    metadata_path = META_DIR / f"{file_id}.json"
    if not metadata_path.exists():
        return None
    
    with open(metadata_path, "r") as f:
        return json.load(f)


def get_file_path(file_id: str) -> Optional[Path]:
    """Get file path from file ID."""
    # Find file with matching ID (ignoring extension)
    for file_path in UPLOADS_DIR.glob(f"{file_id}.*"):
        return file_path
    return None


def cleanup_file(file_id: str) -> bool:
    """Remove file and its metadata."""
    success = True
    
    # Remove file
    file_path = get_file_path(file_id)
    if file_path and file_path.exists():
        try:
            file_path.unlink()
        except Exception:
            success = False
    
    # Remove metadata
    metadata_path = META_DIR / f"{file_id}.json"
    if metadata_path.exists():
        try:
            metadata_path.unlink()
        except Exception:
            success = False
    
    return success


def ensure_directories() -> None:
    """Ensure all required directories exist."""
    for directory in [UPLOADS_DIR, META_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
