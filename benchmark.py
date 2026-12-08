"""Time one on-the-fly user update on a single CPU thread.

    uv run benchmark.py
"""

import time

import numpy as np
import torch

from features import HISTORY_LENGTH, History
from model import TwoTower

ITEMS, RUNS = 8000, 2000


def main(item_dim, profile_dim):
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    history = History(item_dim)
    for _ in range(HISTORY_LENGTH):
        history.add((rng.random(item_dim) < 0.1).astype(np.float32), float(rng.random()))
    profile = (rng.random(profile_dim) < 0.1).astype(np.float32)
    items = torch.nn.functional.normalize(torch.randn(ITEMS, 32), dim=-1)

    for name, attention in (("averaged history", False), ("attention", True)):
        model = TwoTower(profile_dim + 2 * item_dim + 1, item_dim, 300,
                         attention=attention).eval()
        times = []
        with torch.inference_mode():
            for _ in range(RUNS):
                start = time.perf_counter()
                user = torch.from_numpy(np.concatenate([profile, history.features()]))[None]
                extra = ()
                if attention:
                    events, mask = history.recent()
                    extra = (torch.from_numpy(events)[None], torch.from_numpy(mask)[None])
                vector = model.embed_user(user, *extra)
                times.append(time.perf_counter() - start)
            start = time.perf_counter()
            for _ in range(200):
                (items @ vector[0]).topk(30)
            scoring = (time.perf_counter() - start) / 200
        parameters = sum(p.numel() for p in model.user_tower.parameters())
        if attention:
            parameters += sum(p.numel() for p in model.recent.parameters())
        print(f"{name:18} update p50 {np.percentile(times, 50) * 1000:.3f} ms, "
              f"p99 {np.percentile(times, 99) * 1000:.3f} ms, "
              f"{parameters:,} user-side parameters; "
              f"scoring {ITEMS} items {scoring * 1000:.3f} ms")


if __name__ == "__main__":
    import json
    from features import item_features, profile_features
    with open("data/items.jsonl") as f:
        item_dim = len(item_features(json.loads(f.readline())))
    with open("data/users.jsonl") as f:
        profile_dim = len(profile_features(json.loads(f.readline())))
    main(item_dim, profile_dim)
