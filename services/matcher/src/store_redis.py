import json
import redis
from typing import Iterable, Tuple

def redis_client(host="localhost", port=6379, db=0):
    return redis.Redis(host=host, port=port, db=db, decode_responses=True)

def store_track_meta(r: redis.Redis, track_id: str, meta: dict):
    r.set(f"track:{track_id}", json.dumps(meta))

def add_hash_postings(
    r: redis.Redis,
    postings: Iterable[Tuple[int, int, str]],
    batch_size: int = 5000
):
    """
    postings items: (hash_int, t_anchor, track_id)
    Stored as: key fp:<hash> -> list of "track_id:t_anchor"
    """
    pipe = r.pipeline()
    n = 0
    for h, t, track_id in postings:
        pipe.rpush(f"fp:{h}", f"{track_id}:{t}")
        n += 1
        if n % batch_size == 0:
            pipe.execute()
    if n % batch_size != 0:
        pipe.execute()

def get_postings(r: redis.Redis, h: int, limit: int = 200):
    # limit for speed; you can tune later
    return r.lrange(f"fp:{h}", 0, limit - 1)
