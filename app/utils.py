"""File validation, temp file handling, and ffmpeg conversion."""

import os
import subprocess
import tempfile
from pathlib import Path

ALLOWED_EXTENSIONS = frozenset(
    {
        ".wav",
        ".mp3",
        ".m4a",
        ".flac",
        ".ogg",
        ".opus",
        ".webm",
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
        ".mpeg",
        ".mpg",
        ".wma",
        ".aac",
    }
)


def allowed_file(filename: str) -> bool:
    """Return True if filename has an allowed audio/video extension."""
    if not filename or "." not in filename:
        return False
    ext = Path(filename).suffix.lower()
    return ext in ALLOWED_EXTENSIONS


def create_temp_file(suffix: str = "") -> tuple[int, str]:
    """Create a temporary file; return (fd, path). Caller must close fd and remove file."""
    fd, path = tempfile.mkstemp(suffix=suffix)
    return fd, path


def cleanup_temp_file(path: str) -> None:
    """Remove temp file if it exists. Safe to call multiple times."""
    try:
        if path and os.path.isfile(path):
            os.unlink(path)
    except OSError:
        pass


def save_upload_to_temp(upload_content: bytes, suffix: str = "") -> str:
    """
    Write uploaded content to a temp file and return its path.
    Caller is responsible for cleanup_temp_file(path).
    """
    fd, path = create_temp_file(suffix=suffix)
    try:
        os.write(fd, upload_content)
        return path
    finally:
        os.close(fd)


def convert_to_wav_16k_mono(input_path: str) -> str:
    """
    Convert audio/video file to WAV 16 kHz mono using ffmpeg.
    Returns path to the output WAV file. Caller must cleanup_temp_file(output_path).
    """
    fd, output_path = create_temp_file(suffix=".wav")
    os.close(fd)
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                input_path,
                "-acodec",
                "pcm_s16le",
                "-ar",
                "16000",
                "-ac",
                "1",
                output_path,
            ],
            check=True,
            capture_output=True,
        )
        return output_path
    except FileNotFoundError:
        cleanup_temp_file(output_path)
        raise RuntimeError(
            "ffmpeg is not installed or not in PATH. "
            "Install it: macOS: brew install ffmpeg | Ubuntu: apt-get install ffmpeg"
        ) from None
    except subprocess.CalledProcessError as e:
        cleanup_temp_file(output_path)
        raise RuntimeError(
            f"ffmpeg failed: {(e.stderr or b'').decode(errors='replace').strip() or str(e)}"
        ) from e
