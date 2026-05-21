import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification

# Visual colour hint for the dashboard (hex strings)
EMOTION_COLORS = {
    "angry":    "#ff4444",
    "disgust":  "#cc44ff",
    "fear":     "#ff8844",
    "happy":    "#44ff88",
    "neutral":  "#888888",
    "ps":       "#ffff44",
    "sad":      "#4488ff",
}


class EmotionDetector:
    MODEL_ID = "ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition"

    def __init__(self):
        print(f"[emotion] Loading {self.MODEL_ID}...")
        self.extractor = Wav2Vec2FeatureExtractor.from_pretrained(self.MODEL_ID)
        self.model     = Wav2Vec2ForSequenceClassification.from_pretrained(self.MODEL_ID)
        self.model.eval()

        # Move to GPU if available
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        print(f"[emotion] Ready ({self.device})")

    def detect(self, audio_bytes: bytes, sample_rate: int = 16000) -> tuple[str, float, dict]:
        """
        Returns
        -------
        label   : dominant emotion label
        score   : confidence [0, 1]
        scores  : dict of all emotion labels → probability
        """
        audio_np = (
            np.frombuffer(audio_bytes, dtype=np.int16)
            .astype(np.float32) / 32768.0
        )

        inputs = self.extractor(
            audio_np,
            sampling_rate = 16000,
            return_tensors= "pt",
            padding       = True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits

        probs   = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
        pred_id = int(np.argmax(probs))
        label   = self.model.config.id2label[pred_id]

        scores = {
            self.model.config.id2label[i]: float(probs[i])
            for i in range(len(probs))
        }

        print(f"[emotion] {label} ({probs[pred_id]:.2%})")
        return label, float(probs[pred_id]), scores
