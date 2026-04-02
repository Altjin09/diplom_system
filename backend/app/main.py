from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.schemas import TranscriptionResponse, SummaryRequest, SummaryResponse
from app.transcriber import transcribe_audio
from app.utils import save_upload_file, ensure_upload_dir

app = FastAPI(title="Mongolian Transcriber API")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ensure_upload_dir()
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")


@app.get("/")
def root():
    return {"message": "Mongolian Transcriber API is running"}


@app.post("/api/transcribe", response_model=TranscriptionResponse)
async def transcribe(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Файл олдсонгүй")

    allowed_extensions = [".mp3", ".wav", ".m4a", ".ogg", ".webm", ".mp4", ".mov", ".mpeg", ".mpga"]
    if not any(file.filename.lower().endswith(ext) for ext in allowed_extensions):
        raise HTTPException(status_code=400, detail="Зөвхөн аудио файл upload хийнэ үү")

    saved_name, file_path = save_upload_file(file)

    try:
        transcript = transcribe_audio(file_path)
        return TranscriptionResponse(
            filename=file.filename,
            audio_url=f"http://localhost:8000/uploads/{saved_name}",
            transcript=transcript,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription алдаа: {str(e)}")


@app.post("/api/summarize", response_model=SummaryResponse)
async def summarize(payload: SummaryRequest):
    """
    Одоохондоо placeholder.
    Дараа нь OpenAI LLM endpoint-р сольж болно.
    """
    text = payload.transcript.strip()

    if not text:
        return SummaryResponse(summary="Хураангуй гаргах текст алга.")

    preview = text[:300]
    fake_summary = (
        "Энэ бол түр placeholder summary байна.\n\n"
        f"Гол агуулга: {preview}..."
    )
    return SummaryResponse(summary=fake_summary)