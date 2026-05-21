import pyaudio
import webrtcvad
import threading
import time


class AudioStream:
    SAMPLE_RATE    = 16000   # Hz  — required by Whisper & WebRTC VAD
    FRAME_MS       = 30      # ms  — VAD supports 10 / 20 / 30 ms only
    FRAME_SIZE     = int(SAMPLE_RATE * FRAME_MS / 1000)   # = 480 samples
    SILENCE_CUTOFF = 1.5     # seconds of silence before utterance is "done"
    MIN_FRAMES     = 8       # discard very short captures (< ~240 ms)

    def __init__(self, on_speech_ready=None, vad_aggresiveness=3):
        self.on_speech_ready = on_speech_ready
        self.vad = webrtcvad.Vad(vad_aggresiveness)
        self.running = False
        self.muted = False
        self._thread = None
    
    def start(self):
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print("[audio] Stream started — listening for speech")

    # def _find_input_device(self, p:pyaudio.PyAudio) -> int | None:
    #     print("[audio] Available input devices:")
    #     for i in range(p.get_device_count()):
    #         info = p.get_device_info_bu_index(i)
    #         if info["maxInputChannels"] > 0:
    #             print(f"  [{i}] {info['name']}")
    #     return None
    def _find_input_device(self, p: pyaudio.PyAudio) -> int | None:
        print("[audio] Available input devices:")

        first_input = None

        for i in range(p.get_device_count()):
            info = p.get_device_info_by_index(i)

            if info["maxInputChannels"] > 0:
                print(f"  [{i}] {info['name']}")

                if first_input is None:
                    first_input = i

        return first_input
    
    def _loop(self):
        p = pyaudio.PyAudio()
        dev = self._find_input_device(p)
        if dev is None:
            print("[audio] No input microphone found in this environment")
            p.terminate()
            return

        stream = p.open(
            format            = pyaudio.paInt16,
            channels          = 1,
            rate              = self.SAMPLE_RATE,
            input             = True,
            input_device_index= dev,
            frames_per_buffer = self.FRAME_SIZE,
        )

        voiced_frames = []
        silence_elapsed = 0.0

        in_speech = False

        time_per_frame = self.FRAME_MS / 1000.0

        print("[audio] Microphone open — VAD active")

        while self.running:

            try:
                data = stream.read(self.FRAME_SIZE, exception_on_overflow = False)
            except IOError as e:

                print(f"[audio] Read error: {e}")
                continue
            if self.muted:
                continue
            is_speech = self.vad.is_speech(data, self.SAMPLE_RATE)
            if is_speech:
                in_speech       = True
                silence_elapsed = 0.0
                voiced_frames.append(data)
            elif in_speech:
                voiced_frames.append(data)   # keep a bit of trailing silence
                silence_elapsed += time_per_frame

                if silence_elapsed >= self.SILENCE_CUTOFF:
                    # ── Utterance complete ──────────────────────────────────
                    if len(voiced_frames) >= self.MIN_FRAMES and self.on_speech_ready:
                        audio_bytes = b"".join(voiced_frames)
                        self.on_speech_ready(audio_bytes)

                    voiced_frames   = []
                    silence_elapsed = 0.0
                    in_speech       = False

            time.sleep(0.001)   # tiny yield to avoid 100% CPU

        stream.stop_stream()
        stream.close()
        p.terminate()
        print("[audio] PyAudio terminated")
            


