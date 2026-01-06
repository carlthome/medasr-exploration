"""Test script for Google's MedASR medical speech recognition model."""

import huggingface_hub
from transformers import pipeline

MODEL_ID = "google/medasr"

# Download test audio from the model repository
audio_path = huggingface_hub.hf_hub_download(MODEL_ID, "test_audio.wav")

# Initialize the ASR pipeline
pipe = pipeline("automatic-speech-recognition", model=MODEL_ID)

# Run transcription with chunking for longer audio
result = pipe(
    audio_path,
    chunk_length_s=20,  # Process audio in 20-second chunks
    stride_length_s=2,  # 2-second overlap between chunks
)

print("Transcription result:")
print(result["text"])

