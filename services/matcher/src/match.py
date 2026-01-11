from collections import Counter, defaultdict
import json
from typing import List, Tuple, Dict

from src.store_redis import get_postings

def match_hashes(
    r,
    query_hashes: List[Tuple[int, int]],
    postings_limit: int = 200
):
    """
    query_hashes: list of (hash_int, t_query_anchor)
    Returns best track + score + debug info
    """

    # votes[(track_id, offset)] += 1
    votes = Counter()

    for h, t_q in query_hashes:
        postings = get_postings(r, h, limit=postings_limit)
        for p in postings:
            track_id, t_ref = p.split(":")
            offset = int(t_ref) - int(t_q)
            votes[(track_id, offset)] += 1

    if not votes:
        return None

    (best_track, best_offset), best_votes = votes.most_common(1)[0]

    # compute per-track best offset votes
    per_track_best = defaultdict(int)
    for (track_id, off), v in votes.items():
        if v > per_track_best[track_id]:
            per_track_best[track_id] = v

    # confidence-ish: best track votes / sum of top tracks votes
    top = sorted(per_track_best.values(), reverse=True)[:5]
    denom = sum(top) if sum(top) > 0 else 1
    confidence = float(best_votes / denom)

    return {
        "track_id": best_track,
        "offset": int(best_offset),
        "votes": int(best_votes),
        "confidence": confidence,
        "top_track_votes": dict(sorted(per_track_best.items(), key=lambda kv: kv[1], reverse=True)[:5]),
    }
