import numpy as np
from scipy.signal import stft
from scipy.ndimage import maximum_filter

def compute_spectrogram(
    y: np.ndarray,
    sr: int = 16000,
    n_fft: int = 4096,
    hop: int = 512,
):
    y = y.astype(np.float32)
    # if looks like int16 scale, normalize
    if np.max(np.abs(y)) > 2.0:
        y = y / 32768.0
    f, t, Z = stft(
        y.astype(np.float32),
        fs=sr,
        nperseg=n_fft,
        noverlap=n_fft - hop,
        window="hann",
        padded=False,
        boundary=None,
    )
    S = np.abs(Z)
    return S


def find_peaks(
    S: np.ndarray,
    freq_neigh: int = 20,
    time_neigh: int = 20,
    amp_percentile: float = 75.0,
    max_peaks: int = 3000,
):
    # local maxima
    neighborhood = (2 * freq_neigh + 1, 2 * time_neigh + 1)
    local_max = S == maximum_filter(S, size=neighborhood)

    amps = S[local_max]
    if amps.size == 0:
        return []

    thresh = np.percentile(amps, amp_percentile)
    coords = np.argwhere(local_max & (S >= thresh))

    # coords: (freq_idx, time_idx)
    coords = sorted(coords, key=lambda x: S[x[0], x[1]], reverse=True)
    coords = coords[:max_peaks]

    # return (time_idx, freq_idx)
    return [(int(t), int(f)) for f, t in coords]


def generate_hashes(
    peaks,
    fanout: int = 15,
    dt_min: int = 1,
    dt_max: int = 200,
):
    peaks = sorted(peaks)
    hashes = []

    for i in range(len(peaks)):
        t1, f1 = peaks[i]
        for j in range(1, fanout + 1):
            if i + j >= len(peaks):
                break
            t2, f2 = peaks[i + j]
            dt = t2 - t1
            if dt_min <= dt <= dt_max:
                h = (f1 << 32) | (f2 << 16) | dt
                hashes.append((h, t1))

    return hashes
