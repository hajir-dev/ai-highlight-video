"""FastAPI STT application."""

import os
from typing import Any, Optional

import httpx
from dotenv import load_dotenv

load_dotenv()

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response

from app.schemas import HealthResponse, TranscribeResponse
from app.stt import (
    DEFAULT_LANGUAGE,
    WHISPER_DEVICE,
    WHISPER_MODEL,
    transcribe,
)
from app.utils import (
    ALLOWED_EXTENSIONS,
    allowed_file,
    cleanup_temp_file,
    convert_to_wav_16k_mono,
    save_upload_to_temp,
)

N8N_WEBHOOK_URL = os.getenv("N8N_WEBHOOK_URL", "").rstrip("/")

app = FastAPI(
    title="Speech-to-Text API",
    description="Transcribe audio/video using faster-whisper",
    version="1.0.0",
)

ALLOWED_EXTENSIONS_STR = ", ".join(sorted({e.lstrip(".") for e in ALLOWED_EXTENSIONS}))


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service health and model info."""
    return HealthResponse(
        status="ok",
        model=os.getenv("WHISPER_MODEL", WHISPER_MODEL),
        device=os.getenv("WHISPER_DEVICE", WHISPER_DEVICE),
    )


@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe_upload(
    file: UploadFile = File(..., description="Audio or video file to transcribe"),
    language: Optional[str] = None,
) -> TranscribeResponse:
    """
    Upload an audio/video file and get transcript with segments.
    Default language is Indonesian (id).
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    if not allowed_file(file.filename):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {ALLOWED_EXTENSIONS_STR}",
        )

    suffix = os.path.splitext(file.filename)[1].lower() or ""
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    temp_path: Optional[str] = None
    try:
        temp_path = save_upload_to_temp(content, suffix=suffix)
        lang = language or DEFAULT_LANGUAGE
        result = transcribe(temp_path, language=lang)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if temp_path:
            cleanup_temp_file(temp_path)


@app.post("/convert-to-wav")
async def convert_to_wav(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Audio or video file to convert to WAV 16kHz mono"),
) -> FileResponse:
    """
    Convert uploaded audio/video to WAV 16 kHz mono using ffmpeg.
    Returns the WAV file for download.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    if not allowed_file(file.filename):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {ALLOWED_EXTENSIONS_STR}",
        )

    suffix = os.path.splitext(file.filename)[1].lower() or ""
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    input_path: Optional[str] = None
    output_path: Optional[str] = None
    try:
        input_path = save_upload_to_temp(content, suffix=suffix)
        output_path = convert_to_wav_16k_mono(input_path)
        background_tasks.add_task(cleanup_temp_file, input_path)
        background_tasks.add_task(cleanup_temp_file, output_path)
        return FileResponse(
            output_path,
            media_type="audio/wav",
            filename="audio.wav",
        )
    except Exception as e:
        if input_path:
            cleanup_temp_file(input_path)
        if output_path:
            cleanup_temp_file(output_path)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/webhook/video-analysis")
async def webhook_video_analysis(
    file: UploadFile = File(..., description="Video file to forward to n8n webhook"),
) -> Response:
    """
    Menerima upload video lalu meneruskan ke webhook n8n.
    Format request: POST multipart dengan field 'file' (sama seperti curl ke n8n).
    Set N8N_WEBHOOK_URL ke URL webhook n8n, misal: http://your-n8n.com/webhook/video-analysis
    """
    if not N8N_WEBHOOK_URL:
        raise HTTPException(
            status_code=503,
            detail="N8N_WEBHOOK_URL tidak di-set. Set env N8N_WEBHOOK_URL ke URL webhook n8n.",
        )
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    # Forward ke n8n dengan format yang sama: multipart, field 'file'
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            files = {"file": (file.filename or "video.mp4", content, file.content_type)}
            resp = await client.post(N8N_WEBHOOK_URL, files=files)
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=f"Gagal mengirim ke n8n: {e!s}") from e

    # Kembalikan response n8n (body + status)
    body = resp.content
    media_type = resp.headers.get("content-type") or "application/json"
    if media_type.startswith("application/json") and body:
        try:
            return JSONResponse(content=resp.json(), status_code=resp.status_code)
        except Exception:
            pass
    return Response(content=body, status_code=resp.status_code, media_type=media_type)
