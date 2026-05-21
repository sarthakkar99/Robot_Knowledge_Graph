import asyncio
import json
import queue
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
import concurrent.futures
from memory_layer import MemoryLayer
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from audio_stream import AudioStream
from transcriber import Transcriber
from emotion import EmotionDetector
from tts import TTS
from openai_llm import OpenAILLM
from speaker_identifier import SpeakerIdentifier


# ============================================================
# Global state shared with dashboard.html
# ============================================================

state = {
    "status": "initializing",   # initializing | listening | thinking | speaking
    "emotion": "neutral",
    "emotion_color": "#888888",
    "emotion_scores": {},
    "conversation": [],         # [{role, text, speaker?}, ...]
    "logs": [],
}

audio_queue: queue.Queue = queue.Queue(maxsize=3)
memory_layer = None
llm_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)

_loop: asyncio.AbstractEventLoop | None = None
_event_q: asyncio.Queue | None = None
_clients: set[WebSocket] = set()
EMOTION_COLORS = {
    "angry": "#ff4444",
    "disgust": "#cc44ff",
    "fear": "#ff8844",
    "happy": "#44ff88",
    "neutral": "#888888",
    "ps": "#ffff44",
    "sad": "#4488ff",
}


# ============================================================
# Dashboard event helpers
# ============================================================

def push(event_type: str, data: dict):
    """
    Thread-safe push from backend threads into asyncio broadcaster.
    processing_loop runs inside a normal thread, so we cannot directly await.
    """
    if _loop and _event_q:
        _loop.call_soon_threadsafe(
            _event_q.put_nowait,
            {"type": event_type, "data": data}
        )


def broadcast_state():
    """
    Send full state to dashboard.
    This keeps dashboard.html synced with terminal logs.
    """
    push("state", {
        "status": state.get("status", "idle"),
        "emotion": state.get("emotion", "neutral"),
        "emotion_color": state.get("emotion_color", "#888888"),
        "emotion_scores": state.get("emotion_scores", {}),
        "conversation": state.get("conversation", []),
        "logs": state.get("logs", []),
    })


def set_status(status: str):
    state["status"] = status
    push("status", {"status": status})
    broadcast_state()


def log(msg: str):
    state["logs"].append(msg)

    if len(state["logs"]) > 100:
        state["logs"] = state["logs"][-100:]

    print(f"[main] {msg}")
    push("log", {"msg": msg})


# ============================================================
# Optional local mic callback - currently unused in remote mode
# ============================================================

def on_speech_ready(audio_bytes: bytes):
    """
    Used only if local AudioStream is enabled.
    In your current remote setup, browser mic sends audio through /mic.
    """
    if state["status"] != "listening":
        return

    try:
        audio_queue.put_nowait(audio_bytes)
    except queue.Full:
        log("Audio queue full - utterance dropped")


def text_input_loop():
    """
    Fallback when no microphone is available.
    Currently not used because you are using browser microphone.
    """
    print("[main] No mic detected — text mode. Type your message:")

    while True:
        text = input("You: ").strip()

        if text:
            state["conversation"].append({
                "role": "user",
                "text": text
            })

            push("transcript", {
                "role": "user",
                "text": text
            })

            broadcast_state()

            # Not recommended for current audio processing loop,
            # because processing_loop expects audio bytes.
            # Kept here only as a placeholder.
            log("Text input received, but text fallback is not wired into processing_loop.")


# ============================================================
# Component initialization
# ============================================================

def init_all():
    log("Starting component initialisation...")

    # LLM
    llm = OpenAILLM(model="gpt-4.1-mini")
    

    log("Memory layer ready")
    if llm.check_connection():
        log(f"OpenAI connected. Model: {llm.model}")
    else:
        log("WARNING: OPENAI_API_KEY is not set.")
    global memory_layer

    memory_layer = MemoryLayer(
        llm=llm,
        default_speaker="Sarthak",
        threshold=0.45,
    )

    # Transcriber
    log("Loading Whisper (base)...")
    transcriber = Transcriber(
        model_size="base",
        device="cuda",
        compute_type="float16"
    )
    log("Whisper ready")

    # Emotion detector
    log("Loading Wav2Vec2 emotion model...")
    emotion_detector = EmotionDetector()
    log("Emotion detector ready")

    # TTS
    tts = TTS(rate=170)
    log("TTS ready")

    # Speaker identifier
    log("Loading speaker identifier...")
    speaker_identifier = SpeakerIdentifier()
    log("Speaker identifier ready")

    # Browser microphone mode
    log("Remote mode: using browser microphone through dashboard.html")

    set_status("listening")
    log("All systems online — listening...")

    processing_loop(
        transcriber=transcriber,
        emotion_detector=emotion_detector,
        speaker_identifier=speaker_identifier,
        llm=llm,
        tts=tts
    )


# ============================================================
# Main processing loop
# ============================================================
def processing_loop(
    transcriber: Transcriber,
    emotion_detector: EmotionDetector,
    speaker_identifier: SpeakerIdentifier,
    llm,
    tts: TTS
):
    """
    One audio turn:
    audio_queue
    -> transcription
    -> show transcript immediately
    -> memory scoring/storage
    -> speaker ID in background
    -> emotion in background
    -> retrieve memory
    -> LLM response
    -> TTS
    -> listening
    """

    while True:
        audio_bytes = audio_queue.get()

        try:
            set_status("thinking")
            log("Starting transcription...")

            # ----------------------------------------------------
            # 1. Transcribe first
            # ----------------------------------------------------
            try:
                text = transcriber.transcribe(audio_bytes)
            except Exception as e:
                log(f"Transcription error: {e}")
                continue

            log(f"Transcription done: {text!r}")

            # ----------------------------------------------------
            # 2. Ignore empty/noisy audio
            # ----------------------------------------------------
            if not text or len(text.strip()) < 2:
                log("Empty transcription ignored")
                continue

            # ----------------------------------------------------
            # 3. Add transcript immediately
            # ----------------------------------------------------
            # Use stable speaker name during single-user testing.
            # Speaker detection still runs in background for logs.
            speaker_id = "Sarthak"

            state["conversation"].append({
                "role": "user",
                "speaker": speaker_id,
                "text": text,
            })

            push("transcript", {
                "role": "user",
                "speaker": speaker_id,
                "text": text,
            })

            broadcast_state()

            # ----------------------------------------------------
            # 4. Store user transcript into memory
            # ----------------------------------------------------
            try:
                if memory_layer:
                    importance = memory_layer.process_turn(
                        speaker=speaker_id,
                        text=text,
                        emotion_label=state.get("emotion", "neutral"),
                        emotion_score=max(
                            state.get("emotion_scores", {}).values(),
                            default=0.0,
                        ),
                    )

                    log(f"Memory importance score: {importance}")

            except Exception as e:
                log(f"Memory store error: {e}")

            # ----------------------------------------------------
            # 5. Run speaker identification in background
            # ----------------------------------------------------
            def run_speaker_id(audio=audio_bytes, transcript=text):
                try:
                    (
                        detected_speaker_id,
                        is_new_speaker,
                        speaker_embedding,
                        speaker_distance,
                    ) = speaker_identifier.identify(audio)

                    if is_new_speaker:
                        log(f"New speaker detected: {detected_speaker_id}")
                    else:
                        log(
                            f"Known speaker detected: "
                            f"{detected_speaker_id}, distance={speaker_distance:.3f}"
                        )

                    push("speaker", {
                        "speaker_id": detected_speaker_id,
                        "is_new": is_new_speaker,
                        "distance": speaker_distance,
                    })

                    # During single-user testing, do not overwrite UI speaker.
                    # Later, after tuning threshold, you can update speaker here.

                except Exception as e:
                    log(f"Speaker identification error: {e}")

            threading.Thread(
                target=run_speaker_id,
                daemon=True,
            ).start()

            # ----------------------------------------------------
            # 6. Run emotion detection in background
            # ----------------------------------------------------
            def run_emotion(audio=audio_bytes):
                try:
                    label, score, scores = emotion_detector.detect(audio)

                    if score < 0.45:
                        label = "neutral"

                    color = EMOTION_COLORS.get(label, "#888888")

                    state["emotion"] = label
                    state["emotion_color"] = color
                    state["emotion_scores"] = {
                        k: round(v, 3)
                        for k, v in scores.items()
                    }

                    push("emotion", {
                        "label": label,
                        "score": round(score, 3),
                        "color": color,
                        "scores": state["emotion_scores"],
                    })

                    broadcast_state()
                    log(f"Emotion detected: {label} ({round(score, 3)})")

                except Exception as e:
                    log(f"Emotion error: {e}")

            threading.Thread(
                target=run_emotion,
                daemon=True,
            ).start()

            # ----------------------------------------------------
            # 7. Retrieve relevant memory before LLM call
            # ----------------------------------------------------
            memory_context = ""

            try:
                if memory_layer:
                    memory_context = memory_layer.retrieve_context(
                        query=text,
                        top_k=5,
                    )

            except Exception as e:
                log(f"Memory retrieval error: {e}")
                memory_context = ""

            # ----------------------------------------------------
            # 8. Build LLM messages with memory context
            # ----------------------------------------------------
            system_content = llm.system_prompt

            if memory_context:
                system_content += (
                    "\n\nRelevant memory from previous conversations:\n"
                    f"{memory_context}\n\n"
                    "Use this memory only when it is relevant to the user's current message."
                )

            messages = (
                [{"role": "system", "content": system_content}]
                + [
                    {"role": m["role"], "content": m["text"]}
                    for m in state["conversation"]
                    if m.get("role") in ("user", "assistant") and m.get("text")
                ]
            )

            # ----------------------------------------------------
            # 9. Generate LLM response
            # ----------------------------------------------------
            full_response = ""
            push("response_start", {})

            log("Starting LLM response...")

            try:
                log("Calling LLM now...")

                future = llm_executor.submit(llm.chat_once, messages)
                full_response = future.result(timeout=25)

                log(f"LLM response finished: {full_response[:80]!r}")

            except concurrent.futures.TimeoutError:
                log("LLM timeout after 25 seconds")
                full_response = (
                    "I heard you, but the language model took too long to respond. "
                    "Please continue."
                )

            except Exception as e:
                log(f"LLM error type: {type(e).__name__}")
                log(f"LLM error details: {repr(e)}")

                full_response = (
                    "I had trouble reaching the language model. "
                    "Please check the OpenAI connection or API key."
                )

            if not full_response.strip():
                full_response = "I heard you, but I could not generate a response."

            # ----------------------------------------------------
            # 10. Store assistant response
            # ----------------------------------------------------
            state["conversation"].append({
                "role": "assistant",
                "text": full_response,
            })

            push("response_end", {
                "text": full_response,
            })

            broadcast_state()

            try:
                if memory_layer:
                    memory_layer.save_assistant_turn(full_response)
            except Exception as e:
                log(f"Assistant memory save error: {e}")

            # ----------------------------------------------------
            # 11. TTS
            # ----------------------------------------------------
            set_status("speaking")

            try:
                tts.speak(full_response)
            except Exception as e:
                log(f"TTS error: {e}")

            time.sleep(0.2)

        except Exception as e:
            log(f"Processing loop error: {e}")

        finally:
            set_status("listening")
            log("Ready for next audio")

# ============================================================
# FastAPI lifespan and broadcaster
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _loop, _event_q

    _loop = asyncio.get_event_loop()
    _event_q = asyncio.Queue()

    asyncio.create_task(_broadcaster())

    threading.Thread(
        target=init_all,
        daemon=True
    ).start()

    yield


async def _broadcaster():
    global _clients

    while True:
        event = await _event_q.get()
        dead_clients = set()

        for client in list(_clients):
            try:
                await client.send_json(event)
            except Exception:
                dead_clients.add(client)

        _clients -= dead_clients


app = FastAPI(
    title="Memory Agent",
    lifespan=lifespan
)


# ============================================================
# Routes
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def get_dashboard():
    html_path = Path(__file__).parent / "dashboard.html"
    return HTMLResponse(html_path.read_text())


@app.get("/state")
async def get_state():
    return state


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    _clients.add(ws)

    # Immediately send current state to newly connected dashboard
    await ws.send_json({
        "type": "state",
        "data": state
    })

    try:
        while True:
            # Keep websocket alive.
            # Browser usually does not send messages, so this waits.
            await ws.receive_text()

    except WebSocketDisconnect:
        _clients.discard(ws)

    except Exception:
        _clients.discard(ws)


@app.websocket("/mic")
async def mic_endpoint(ws: WebSocket):
    await ws.accept()
    log("Mic websocket connected")

    try:
        audio_bytes = await ws.receive_bytes()
        log(f"Received browser audio: {len(audio_bytes)} bytes")

        # Ignore tiny/noise audio
        if len(audio_bytes) < 8000:
            log("Ignored tiny audio chunk")
            await ws.send_json({
                "status": "ignored",
                "reason": "tiny_audio"
            })
            return

        # Important: only accept browser audio when backend is ready
        if state.get("status") != "listening":
            log(f"Ignored audio because status={state.get('status')}")
            await ws.send_json({
                "status": "ignored",
                "reason": f"backend_status_{state.get('status')}"
            })
            return

        try:
            audio_queue.put_nowait(audio_bytes)

            await ws.send_json({
                "status": "received"
            })

        except queue.Full:
            log("Audio queue full - browser audio dropped")

            await ws.send_json({
                "status": "ignored",
                "reason": "queue_full"
            })

    except WebSocketDisconnect:
        log("Mic websocket disconnected")

    except Exception as e:
        log(f"Mic websocket error: {e}")

    finally:
        try:
            await ws.close()
        except Exception:
            pass


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    print("╔══════════════════════════════════╗")
    print("║   Laptop Memory Agent — Phase 1  ║")
    print("║   http://localhost:8000          ║")
    print("╚══════════════════════════════════╝")

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="warning"
    )