from __future__ import annotations
from dataclasses import dataclass, field
import time
import numpy as np

@dataclass
class SessionAudioBuffer:
    target_sr: int = 16000
    max_seconds: int = 10  # keep last N seconds
    pcm16: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int16))
    last_update_ts: float = field(default_factory=time.time)

    def append_pcm16_bytes(self, raw: bytes) -> dict:
        chunk = np.frombuffer(raw, dtype=np.int16)
        if chunk.size == 0:
            return {"samples": 0}

        self.pcm16 = np.concatenate([self.pcm16, chunk])
        max_samples = self.target_sr * self.max_seconds
        if self.pcm16.size > max_samples:
            self.pcm16 = self.pcm16[-max_samples:]

        self.last_update_ts = time.time()

        peak = int(np.max(np.abs(chunk)))
        rms = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))
        return {"samples": int(chunk.size), "peak": peak, "rms": rms}

    def get_last_seconds(self, seconds: float) -> np.ndarray:
        n = int(self.target_sr * seconds)
        if self.pcm16.size <= n:
            return self.pcm16.copy()
        return self.pcm16[-n:].copy()
