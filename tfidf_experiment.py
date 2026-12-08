"""Does TF-IDF weighting of recent items' metadata help? Compared on validation data.

    uv run tfidf_experiment.py
"""

import argparse
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import train as T
from features import DRIVERS, multi_hot
from generate_content import LANGUAGES
from generate_users import CONTENT_TYPES, TEAMS, TOPICS
from model import TwoTower

WINDOWS = (10, 50)
SEEDS = (42, 1, 2)


def metadata(d):
    """Binary metadata per item, including the creator."""
    creators = sorted({x["creator_id"] for x in d["items"]})
    return np.array([
        multi_hot([x["type"]], CONTENT_TYPES) + multi_hot(x["topics"], TOPICS)
        + multi_hot(x["teams"], TEAMS) + multi_hot(x["drivers"], DRIVERS)
        + multi_hot([x["language"]], LANGUAGES) + multi_hot([x["creator_id"]], creators)
        for x in d["items"]], dtype=np.float32)


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8)


def match_scores(d, binary, weights):
    """Cosine between each candidate and the user's recent history, one column per window."""
    items = unit(binary * weights)
    base = d["target"][d["split"] == 0].mean()  # engagement above this counts for, below against
    scores = np.zeros((len(d["target"]), len(WINDOWS)), dtype=np.float32)
    for column, n in enumerate(WINDOWS):
        recent, total = {}, {}
        for k, (u, i, y) in enumerate(zip(d["user"], d["item"], d["target"])):
            queue = recent.setdefault(u, deque())
            summed = total.setdefault(u, np.zeros(binary.shape[1], dtype=np.float32))
            scores[k, column] = unit(summed * weights) @ items[i]  # before adding this event
            queue.append((i, y - base))
            summed += (y - base) * binary[i]
            if len(queue) > n:
                old, value = queue.popleft()
                summed -= value * binary[old]
    return scores


class WithMatch(nn.Module):
    """Two-tower logit plus a learned weight on each match score."""

    def __init__(self, *sizes, attention=False):
        super().__init__()
        self.towers = TwoTower(*sizes, attention=attention)
        self.weight = nn.Linear(len(WINDOWS), 1, bias=False)
        nn.init.zeros_(self.weight.weight)

    def forward(self, d, index):
        logit = self.towers(*T.batch(d, index, True, "cpu"))
        if d.get("match") is not None:
            logit = logit + self.weight(torch.from_numpy(d["match"][index])).squeeze(-1)
        return logit


@torch.no_grad()
def predict(model, d, index):
    model.eval()
    return torch.cat([torch.sigmoid(model(d, index[i:i + 8192]))
                      for i in range(0, len(index), 8192)]).numpy()


def fit(d, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train_index, val = np.flatnonzero(d["split"] == 0), np.flatnonzero(d["split"] == 1)
    model = WithMatch(d["profiles"].shape[1] + d["history"].shape[1],
                      d["item_matrix"].shape[1], len(d["creator_row"]),
                      attention=d.get("attention", False))
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    best, best_p, stale = float("inf"), None, 0
    for _ in range(12):
        model.train()
        rng.shuffle(train_index)
        for start in range(0, len(train_index), 1024):
            index = train_index[start:start + 1024]
            loss = F.binary_cross_entropy_with_logits(model(d, index),
                                                      torch.from_numpy(d["target"][index]))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        p = predict(model, d, val)
        score = F.binary_cross_entropy(torch.from_numpy(p),
                                       torch.from_numpy(d["target"][val])).item()
        if score < best - 1e-4:
            best, best_p, stale = score, p, 0
        else:
            stale += 1
            if stale == 2:
                break
    return best_p


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()

    d = T.load(args.data, False)
    val = np.flatnonzero(d["split"] == 1)
    drifted = T.drifted_impressions(args.data, d, val)
    labels = d["engaged"][val]

    binary = metadata(d)
    # Document frequency over items shown during training only.
    shown = np.unique(d["item"][d["split"] == 0])
    idf = np.log((1 + len(shown)) / (1 + binary[shown].sum(0))).astype(np.float32) + 1
    plain = match_scores(d, binary, np.ones_like(idf))
    weighted = match_scores(d, binary, idf)

    def show(name, runs):
        values = np.array([[T.auc(labels, p), T.auc(labels[drifted], p[drifted]),
                            p[drifted].mean()] for p in runs]).mean(0)
        print(f"{name:34} AUC {values[0]:.4f}   drift-affected AUC {values[1]:.4f}"
              + (f"   predicted {values[2]:.3f}" if values[2] >= 0 else ""))

    print(f"Validation. Observed engagement on drift-affected: {d['target'][val][drifted].mean():.3f}")
    print("\nMatch score on its own (no model, no profile)")
    for kind, scores in (("plain", plain), ("tf-idf", weighted)):
        for column, n in enumerate(WINDOWS):
            s = scores[val, column]
            values = (T.auc(labels, s), T.auc(labels[drifted], s[drifted]))
            print(f"{f'  {kind}, last {n}':34} AUC {values[0]:.4f}   "
                  f"drift-affected AUC {values[1]:.4f}")

    print(f"\nTwo-tower, mean of {len(SEEDS)} seeds")
    profiles, history = d["profiles"], d["history"]
    for name, match in (("current model", None), ("+ plain match scores", plain),
                        ("+ tf-idf match scores", weighted)):
        d["match"] = match
        show(name, [fit(d, seed) for seed in SEEDS])

    # The simpler idea: rescale the averaged history inside the user tower.
    size = d["item_matrix"].shape[1]
    scale = np.log((1 + len(shown)) / (1 + d["item_matrix"][shown].astype(bool).sum(0))) + 1
    d["match"] = None
    d["history"] = history * np.concatenate([scale, scale, [1]]).astype(np.float32)
    show("idf-scaled history in user tower", [fit(d, seed) for seed in SEEDS])


if __name__ == "__main__":
    main()
