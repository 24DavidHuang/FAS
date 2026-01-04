import os
import sys

# Get the parent directory of the current script's directory
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)

from models.audio_tokenizer.modeling_FAS import FAS
import torchaudio
import torch

# Define emotion labels and mappings
EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
EMOTION_TO_ID = {e: i for i, e in enumerate(EMOTION_LABELS)}
ID_TO_EMOTION = {i: e for i, e in enumerate(EMOTION_LABELS)}

# Initialize the model
model = FAS(
    num_classes=7,
    mingtok_path="/path/to/models/MingTok-Audio",
    whisper_path="/path/to/models/whisper-large-v2",
    checkpoint_path="/path/to/checkpoint/fusion_FAS_final.pth",
    acoustic_dim=64,
    semantic_dim=1280
)

# Load audio (assumed to be at 16kHz)
waveform, sr = torchaudio.load("/path/to/audio.wav")  # [1, T]
assert sr == 16000, "Audio sample rate must be 16kHz"

# Add batch dimension if needed (ensure input shape is [B, T])
waveform = waveform.unsqueeze(0) if waveform.dim() == 1 else waveform  # [B, T]

# Perform inference using the convenient prediction method
predict_emotion = model.predict_emotions(waveform, sample_rate=16000, id_to_emotion=ID_TO_EMOTION)
print("Predicted emotion:", predict_emotion)