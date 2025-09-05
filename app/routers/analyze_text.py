"""Text analysis endpoints."""

from fastapi import APIRouter, HTTPException, status, Depends, Request
from ..schemas import TextAnalysisRequest, TextAnalysisResponse, ErrorResponse
from ..models.text_summarizer import get_text_summarizer
from ..utils.text import prepare_text_for_summarization
from ..deps import get_client_ip, save_upload_metadata
from ..config import LIMITATIONS

router = APIRouter()


@router.post("/analyze/text", response_model=TextAnalysisResponse)
async def analyze_text(
    request: TextAnalysisRequest,
    client_request: Request,
    client_ip: str = Depends(get_client_ip)
):
    """
    Analyze and summarize text using BART transformer.
    
    Args:
        request: Text analysis request
        client_request: FastAPI request object
        client_ip: Client IP address
    
    Returns:
        Text analysis response with summary
    """
    try:
        # Prepare text for summarization
        prepared_text = prepare_text_for_summarization(
            request.text,
            max_length=10000,  # From config
            min_length=10
        )
        
        # Get summarizer instance
        summarizer = get_text_summarizer()
        
        # Generate summary
        result = summarizer.summarize(
            prepared_text,
            max_length=request.max_length,
            min_length=50
        )
        
        # Save metadata (for text, we'll create a virtual file ID)
        import uuid
        file_id = str(uuid.uuid4())
        await save_upload_metadata(
            modality="text",
            filename=f"text_input_{file_id[:8]}.txt",
            client_ip=client_ip,
            consent=True  # Text analysis doesn't require explicit consent in this demo
        )
        
        return TextAnalysisResponse(
            summary=result["summary"],
            model=result["model"],
            tokens_in=result["tokens_in"],
            tokens_out=result["tokens_out"],
            limitations=LIMITATIONS["text_summarization"]
        )
        
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Text analysis failed: {str(e)}"
        )


@router.get("/analyze/text/model-info")
async def get_text_model_info():
    """Get information about the text summarization model."""
    try:
        summarizer = get_text_summarizer()
        return summarizer.get_model_info()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get model info: {str(e)}"
        )
