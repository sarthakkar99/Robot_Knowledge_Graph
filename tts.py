# import queue
# import threading
# import pyttsx3

# class TTS:
#     def __init__(self, rate: int = 170, volume: float = 0.9, voice_index: int = 0):
#         self._q = queue.Queue()
#         self.speaking = False
#         self._thread = threading.Thread(target = self._run, daemon = True, name = "tts")
#         self._thread.start()
#         self._rate        = rate
#         self._volume      = volume
#         self._voice_index = voice_index
    
#     def stop(self):
#         self._q.put(None)
#         self._thread.join(timeout = 3)

#     def _run(self):
#         try:
#             engine = pyttsx3.init()
#             engine.setProperty("rate", self._rate)
#             engine.setProperty("volume", self._volume)
#             voices = engine.getProperty("voices")
#             if voices and self._voice_index < len(voices):
#                 engine.setProperty("voice", voices[self._voice_index].id)
#             print(f"[tts] Engine ready — {len(voices)} voice(s) available")
#             while True:
#                 text = self._q.get()
#                 if text is None:
#                     break
#                 self.speaking = True
#                 print(f"[tts] Speaking: {text[:60]}{'…' if len(text) > 60 else ''}")
#                 engine.say(text)
#                 engine.runAndWait()
#                 self.speaking = False
#         except:
#             print(f"[tts] No audio hardware — running silent. ({e})")
#             # drain the queue without speaking
#             while True:
#                 text = self._q.get()
#                 if text is None:
#                     break
#                 print(f"[tts:silent] {text}")
#                 self.speaking = False


"""
tts.py
Offline/silent-safe TTS wrapper.
In remote Jupyter/Nautilus, pyttsx3 may fail because eSpeak/audio hardware is missing.
"""

import queue
import threading
import pyttsx3


class TTS:
    def __init__(self, rate: int = 170, volume: float = 0.9, voice_index: int = 0):
        self._q = queue.Queue()
        self.speaking = False

        self._rate = rate
        self._volume = volume
        self._voice_index = voice_index

        self._thread = threading.Thread(target=self._run, daemon=True, name="tts")
        self._thread.start()

    def speak(self, text: str):
        if text:
            self._q.put(text.strip())

    def stop(self):
        self._q.put(None)
        self._thread.join(timeout=3)

    def _run(self):
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", self._rate)
            engine.setProperty("volume", self._volume)

            voices = engine.getProperty("voices")
            if voices and self._voice_index < len(voices):
                engine.setProperty("voice", voices[self._voice_index].id)

            print(f"[tts] Engine ready — {len(voices)} voice(s) available")

        except Exception as err:
            print(f"[tts] No eSpeak/audio hardware — silent mode enabled. ({err})")

            while True:
                text = self._q.get()

                if text is None:
                    break

                self.speaking = True
                print(f"[tts:silent] {text}")
                self.speaking = False

            return

        while True:
            text = self._q.get()

            if text is None:
                break

            self.speaking = True
            print(f"[tts] Speaking: {text[:60]}{'…' if len(text) > 60 else ''}")

            engine.say(text)
            engine.runAndWait()

            self.speaking = False