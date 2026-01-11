import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

def load_audio_mono_16k(path: str, target_sr: int = 16000) -> np.ndarray:
    y, sr = sf.read(path, always_2d=False)

    # stereo -> mono
    if y.ndim == 2:
        y = y.mean(axis=1)

    y = y.astype(np.float32)

    if sr != target_sr:
        # high-quality resample
        # resample_poly expects integers; approximate ratio
        # up = target_sr, down = sr works if both int
        y = resample_poly(y, target_sr, sr).astype(np.float32)

    # normalize lightly (avoid clipping)
    peak = np.max(np.abs(y)) + 1e-9
    if peak > 1.0:
        y = y / peak

    return y
