"""Speech-to-text using faster-whisper."""

import os
from typing import Optional

from faster_whisper import WhisperModel

from app.schemas import SegmentSchema, TranscribeResponse

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
DEFAULT_LANGUAGE = "id"

_model: Optional[WhisperModel] = None


def get_model() -> WhisperModel:
    """Lazy-load and return the Whisper model (singleton)."""
    global _model
    if _model is None:
        _model = WhisperModel(
            WHISPER_MODEL,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE,
        )
    return _model


def transcribe(
    audio_path: str,
    language: str = DEFAULT_LANGUAGE,
) -> TranscribeResponse:
    """
    Transcribe audio file at audio_path.
    Returns full text and segments with timestamps.
    """
    model = get_model()
    segments_iter, info = model.transcribe(
        audio_path,
        language=language,
        vad_filter=True,
    )
    segments_list: list[SegmentSchema] = []
    full_parts: list[str] = []
    for seg in segments_iter:
        text = (seg.text or "").strip()
        segments_list.append(
            SegmentSchema(
                start=round(seg.start, 2),
                end=round(seg.end, 2),
                text=text,
            )
        )
        if text:
            full_parts.append(text)
    full_text = " ".join(full_parts).strip()
    return TranscribeResponse(text=full_text, segments=segments_list)
