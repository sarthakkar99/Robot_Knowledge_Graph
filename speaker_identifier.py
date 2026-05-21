import numpy as np
import torch
import torchaudio
from speechbrain.inference.speaker import EncoderClassifier
from scipy.spatial.distance import cosine


class SpeakerIdentifier:
    def __init__(self, threshold: float = 0.45):
        """
        threshold:
        Lower cosine distance means more similar.
        If distance < threshold, we treat it as the same speaker.
        """
        self.threshold = threshold  

        self.classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"}
        )

        # In-memory speaker database
        # Later you can persist this in Neo4j or a pickle/json file
        self.speakers = {}
        self.next_id = 1

    def audio_bytes_to_tensor(self, audio_bytes: bytes, sample_rate: int = 16000):
        """
        Converts raw int16 PCM browser audio into torch waveform.
        """
        audio_np = (
            np.frombuffer(audio_bytes, dtype=np.int16)
            .astype(np.float32)
            / 32768.0
        )

        waveform = torch.tensor(audio_np).unsqueeze(0)

        return waveform

    def get_embedding(self, audio_bytes: bytes, sample_rate: int = 16000):
        waveform = self.audio_bytes_to_tensor(audio_bytes, sample_rate)

        with torch.no_grad():
            embedding = self.classifier.encode_batch(waveform)

        embedding = embedding.squeeze().detach().cpu().numpy()
        return embedding

    def identify(self, audio_bytes: bytes):
        """
        Returns:
        speaker_id, is_new_speaker, embedding
        """
        embedding = self.get_embedding(audio_bytes)

        best_speaker = None
        best_distance = float("inf")

        for speaker_id, data in self.speakers.items():
            existing_embedding = data["embedding"]
            distance = cosine(embedding, existing_embedding)

            if distance < best_distance:
                best_distance = distance
                best_speaker = speaker_id

        if best_speaker is not None and best_distance < self.threshold:
            # Existing speaker
            return best_speaker, False, embedding, best_distance

        # New speaker
        speaker_id = f"speaker_{self.next_id:03d}"
        self.next_id += 1

        self.speakers[speaker_id] = {
            "embedding": embedding,
            "name": None
        }

        return speaker_id, True, embedding, None

    def update_name(self, speaker_id: str, name: str):
        if speaker_id in self.speakers:
            self.speakers[speaker_id]["name"] = name

    def get_name(self, speaker_id: str):
        if speaker_id not in self.speakers:
            return None
        return self.speakers[speaker_id].get("name")