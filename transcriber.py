import numpy as np
from faster_whisper import WhisperModel

class Transcriber:
    def __init__(self, model_size: str = "large-v3-turbo", device: str = "cuda", compute_type:  str = "float16"):
        print(f"[transcriber] Loading Whisper '{model_size}' on {device}...")
        try:
            self.model = WhisperModel(model_size, device = device, compute_type = compute_type)
            print(f"[transcriber] Ready ({device})")
        except Exception as e:
            print(f"[transcriber] Ready ({device})")
            self.model = WhisperModel(model_size, device = "cpu", compute_type = "int8")
            print("[transcriber] Ready (CPU)")
    
    def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str:
        audio_np = (np.frombuffer(audio_bytes, dtype = np.int16).astype(np.float32) / 32768.0)
        segments, _info = self.model.transcribe(audio_np, language = "en", beam_size = 5, vad_filter = True, vad_parameters = dict(min_silence_duration_ms=300), no_speech_threshold = 0.6)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        if text:
            print(f"[transcriber] → {text!r}")
        else:
            print("[transcriber] → (no speech detected)")
        return text
