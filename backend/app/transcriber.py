import torch
from transformers import (
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    pipeline,
)

MODEL_ID = "Altkajin/whisper-small-mn-ft-v2"
BASE_PROCESSOR_ID = "openai/whisper-small"

device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

model = AutoModelForSpeechSeq2Seq.from_pretrained(
    MODEL_ID,
    torch_dtype=torch_dtype,
    low_cpu_mem_usage=True,
)

if torch.cuda.is_available():
    model = model.to(device)

processor = AutoProcessor.from_pretrained(BASE_PROCESSOR_ID)

asr_pipeline = pipeline(
    "automatic-speech-recognition",
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    torch_dtype=torch_dtype,
    device=device,
    chunk_length_s=30,
    return_timestamps=False,
    generate_kwargs={
        "language": "mongolian",
        "task": "transcribe",
    },
)


def transcribe_audio(file_path: str) -> str:
    result = asr_pipeline(file_path)
    if isinstance(result, dict):
        return result.get("text", "").strip()
    return str(result).strip()