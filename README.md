# Speech-to-Text API

FastAPI service for transcribing audio and video using [faster-whisper](https://github.com/SYSTRAN/faster-whisper). Default language is Indonesian (`id`).

## Requirements

- Python 3.11
- ffmpeg (for non-WAV audio/video)

## Install

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Install ffmpeg:

- **macOS:** `brew install ffmpeg`
- **Ubuntu/Debian:** `sudo apt-get install ffmpeg`
- **Windows:** Download from https://ffmpeg.org/

## Run

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

- API: http://localhost:8000
- Docs: http://localhost:8000/docs

## Environment

| Variable | Default | Description |
|----------|---------|-------------|
| `WHISPER_MODEL` | `small` | Whisper model size |
| `WHISPER_DEVICE` | `cpu` | `cpu` or `cuda` |
| `WHISPER_COMPUTE_TYPE` | `int8` | e.g. `int8`, `float16` |

## Test

Health check:

```bash
curl http://localhost:8000/health
```

Transcribe a file:

```bash
curl -X POST http://localhost:8000/transcribe \
  -F "file=@/path/to/audio.mp3"
```

With language (optional, default is Indonesian):

```bash
curl -X POST "http://localhost:8000/transcribe?language=en" \
  -F "file=@/path/to/audio.wav"
```

Response format:

```json
{
  "text": "full transcript text",
  "segments": [
    {"start": 0.0, "end": 3.2, "text": "segment text"}
  ]
}
```

## Docker

Build and run:

```bash
docker build -t stt-api .
docker run -p 8000:8000 stt-api
```

Test:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/transcribe -F "file=@sample.mp3"
```

## Allowed formats

wav, mp3, m4a, flac, ogg, opus, webm, mp4, avi, mov, mkv, mpeg, mpg, wma, aac
