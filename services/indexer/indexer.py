import csv
import os
from pathlib import Path

from services.indexer.src.audio_io import load_audio_mono_16k
from services.matcher.src.fingerprint import compute_spectrogram, find_peaks, generate_hashes  # quick reuse
from services.matcher.src.store_redis import redis_client, store_track_meta, add_hash_postings

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACKS_CSV = REPO_ROOT / "data" / "metadata" / "tracks.csv"

def iter_tracks(csv_path: Path):
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield row

def main():
    r = redis_client()
    print("Connected to Redis")

    # Optional: wipe old index (careful)
    # for k in r.scan_iter("fp:*"):
    #     r.delete(k)
    # for k in r.scan_iter("track:*"):
    #     r.delete(k)

    postings_buffer = []

    for row in iter_tracks(TRACKS_CSV):
        track_id = row["track_id"]
        rel_path = row["path"]
        audio_path = (REPO_ROOT / rel_path).resolve()

        if not audio_path.exists():
            print(f"Missing file: {audio_path}")
            continue

        meta = {
            "track_id": track_id,
            "surah": row.get("surah", ""),
            "reciter": row.get("reciter", ""),
            "path": rel_path,
        }
        store_track_meta(r, track_id, meta)

        y = load_audio_mono_16k(str(audio_path))
        # fingerprint full reference (or limit to first N seconds early on)
        S = compute_spectrogram((y * 32767).astype("int16"), sr=16000)  # expects pcm-like array
        peaks = find_peaks(S)
        hashes = generate_hashes(peaks)

        # hashes: (hash_int, t_anchor)
        for h, t in hashes:
            postings_buffer.append((h, t, track_id))

        # flush per track to keep memory stable
        add_hash_postings(r, postings_buffer)
        print(f"Indexed track {track_id}: peaks={len(peaks)} hashes={len(hashes)}")
        postings_buffer.clear()

    print("Done indexing.")

if __name__ == "__main__":
    main()
