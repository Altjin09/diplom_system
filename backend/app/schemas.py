from pydantic import BaseModel


class TranscriptionResponse(BaseModel):
    filename: str
    audio_url: str
    transcript: str


class SummaryRequest(BaseModel):
    transcript: str


class SummaryResponse(BaseModel):
    summary: str