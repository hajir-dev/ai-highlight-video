"""Pydantic schemas for STT API."""

from pydantic import BaseModel, Field


class SegmentSchema(BaseModel):
    """Single transcript segment with timestamps."""

    start: float = Field(..., description="Start time in seconds")
    end: float = Field(..., description="End time in seconds")
    text: str = Field(..., description="Segment text")


class TranscribeResponse(BaseModel):
    """Response for /transcribe endpoint."""

    text: str = Field(..., description="Full transcript text")
    segments: list[SegmentSchema] = Field(
        default_factory=list,
        description="List of segments with timestamps",
    )


class HealthResponse(BaseModel):
    """Response for /health endpoint."""

    status: str = Field(..., description="Health status")
    model: str = Field(..., description="Loaded whisper model name")
    device: str = Field(..., description="Compute device")
