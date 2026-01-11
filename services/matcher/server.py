from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import json
import time
from typing import Dict

from src.audio_buffer import SessionAudioBuffer
from src.fingerprint import compute_spectrogram, find_peaks, generate_hashes
from src.store_redis import redis_client
from src.match import match_hashes

# ------------------------------------------------------------
# App + global resources
# ------------------------------------------------------------

app = FastAPI()

# One Redis connection for the whole server
R = redis_client()

# session_id -> audio buffer
SESSIONS: Dict[str, SessionAudioBuffer] = {}

# ------------------------------------------------------------
# Health check
# ------------------------------------------------------------

@app.get("/health")
def health():
    return {"ok": True, "ts": time.time()}

# ------------------------------------------------------------
# WebSocket endpoint
# ------------------------------------------------------------

@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()

    # Simple per-connection session id
    session_id = str(id(ws))
    buf = SessionAudioBuffer()
    SESSIONS[session_id] = buf

    try:
        # Send hello message
        await ws.send_text(json.dumps({
            "type": "hello",
            "session_id": session_id,
            "sr": buf.target_sr,
        }))

        while True:
            msg = await ws.receive()

            # ------------------------------------------------
            # Binary audio chunk (PCM16)
            # ------------------------------------------------
            if msg.get("bytes") is not None:
                raw = msg["bytes"]
                stats = buf.append_pcm16_bytes(raw)

                resp = {
                    "type": "ack",
                    "session_id": session_id,
                    "samples": stats.get("samples", 0),
                    "buffered_total_samples": int(buf.pcm16.size),
                }

                # --------------------------------------------
                # Run fingerprinting once we have >= 3 seconds
                # --------------------------------------------
                if buf.pcm16.size >= buf.target_sr * 3:
                    audio = buf.get_last_seconds(3.0)

                    # DSP
                    S = compute_spectrogram(audio)
                    peaks = find_peaks(S)
                    hashes = generate_hashes(peaks)

                    # Matching
                    result = match_hashes(R, hashes)

                    if result is not None:
                        meta_raw = R.get(f"track:{result['track_id']}")
                        meta = json.loads(meta_raw) if meta_raw else {}

                        resp["match"] = {
                            "track_id": result["track_id"],
                            "surah": meta.get("surah", ""),
                            "reciter": meta.get("reciter", ""),
                            "confidence": result["confidence"],
                            "votes": result["votes"],
                            "offset": result["offset"],
                        }
                        resp["debug"] = {
                            "num_peaks": len(peaks),
                            "num_hashes": len(hashes),
                            "top_track_votes": result["top_track_votes"],
                        }
                    else:
                        resp["match"] = None
                        resp["debug"] = {
                            "num_peaks": len(peaks),
                            "num_hashes": len(hashes),
                        }

                await ws.send_text(json.dumps(resp))

            # ------------------------------------------------
            # Optional text / control messages
            # ------------------------------------------------
            elif msg.get("text") is not None:
                await ws.send_text(json.dumps({
                    "type": "ack_text",
                    "echo": msg["text"],
                }))

    except WebSocketDisconnect:
        pass

    finally:
        # Cleanup session
        SESSIONS.pop(session_id, None)
