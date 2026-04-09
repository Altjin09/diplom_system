import os
import torch
import numpy as np
from transformers import (
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    pipeline,
)

MODEL_ID = "Altkajin/whisper-small-mn-ft-v2"
PROCESSOR_ID = "openai/whisper-small"

device      = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

model = AutoModelForSpeechSeq2Seq.from_pretrained(
    MODEL_ID, torch_dtype=torch_dtype, low_cpu_mem_usage=True,
)
if torch.cuda.is_available():
    model = model.to(device)

processor = AutoProcessor.from_pretrained(PROCESSOR_ID)

asr_pipeline = pipeline(
    "automatic-speech-recognition",
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    torch_dtype=torch_dtype,
    device=0 if torch.cuda.is_available() else -1,
    chunk_length_s=30,
    return_timestamps=False,
    generate_kwargs={"language": "mongolian", "task": "transcribe"},
)

def load_audio(file_path):
    import soundfile as sf
    import librosa
    ext = os.path.splitext(file_path)[1].lower()
    if ext in {".wav", ".flac"}:
        try:
            data, sr = sf.read(file_path, dtype="float32")
            if data.ndim > 1:
                data = data.mean(axis=1)
            if sr != 16000:
                data = librosa.resample(data, orig_sr=sr, target_sr=16000)
            return data
        except Exception:
            pass
    data, _ = librosa.load(file_path, sr=16000, mono=True)
    return data

def transcribe_audio(file_path):
    audio = load_audio(file_path)
    result = asr_pipeline({"array": audio, "sampling_rate": 16000})
    if isinstance(result, dict):
        return result.get("text", "").strip()
    return str(result).strip()
