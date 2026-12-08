"""Train the two-tower model on the interaction log.

    uv run train.py

Split is by time: the last 7 days are the test set, the 4 days before are validation.
"""

import argparse
import copy
import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from drift import active, touches
from features import (HISTORY_LENGTH, MATCH_WINDOWS, History, RecentMatch, engagement,
                      event_features, inverse_document_frequency, item_features,
                      metadata_features, profile_features, read_jsonl)
from model import TwoTower

TEST_DAYS, VAL_DAYS = 7, 4


def load(data, use_demographics):
    """Build one example per impression. History only ever contains earlier impressions."""
    users = read_jsonl(data / "users.jsonl")
    items = read_jsonl(data / "items.jsonl")
    user_row = {u["user_id"]: i for i, u in enumerate(users)}
    item_row = {x["item_id"]: i for i, x in enumerate(items)}
    profiles = np.stack([profile_features(u, use_demographics) for u in users])
    item_matrix = np.stack([item_features(x) for x in items])

    with open(data / "interactions.csv", newline="", encoding="utf-8") as f:
        rows = [(r["timestamp"], user_row[r["user_id"]], item_row[r["item_id"]],
                 r["session_id"], r["source"] == "explore", int(r["skipped"]),
                 engagement(int(r["skipped"]), float(r["watch_fraction"]), int(r["liked"]),
                            int(r["saved"]), int(r["shared"])))
                for r in csv.DictReader(f)]
    rows.sort(key=lambda r: r[0])

    n, item_dim = len(rows), item_matrix.shape[1]
    times = [r[0] for r in rows]
    end = datetime.fromisoformat(times[-1])
    test_from = (end - timedelta(days=TEST_DAYS)).isoformat()
    val_from = (end - timedelta(days=TEST_DAYS + VAL_DAYS)).isoformat()
    split = np.array([2 if t >= test_from else 1 if t >= val_from else 0 for t in times])

    match_creators = sorted({x["creator_id"] for x in items})
    metadata = np.stack([metadata_features(x, match_creators) for x in items])
    training = [r for r, s in zip(rows, split) if s == 0]
    idf = inverse_document_frequency(metadata[sorted({r[2] for r in training})])
    base = float(np.mean([r[-1] for r in training]))
    match = np.zeros((n, len(MATCH_WINDOWS)), dtype=np.float32)
    matchers = {}
    history = np.zeros((n, 2 * item_dim + 1), dtype=np.float32)
    popularity = np.zeros(n, dtype=np.float32)
    histories, previous = {}, {}
    # For each impression, the rows of the same user's earlier impressions, newest first.
    recent = np.full((n, HISTORY_LENGTH), -1, dtype=np.int32)
    shown, total = np.zeros(len(items)), np.zeros(len(items))
    for k, (_, u, i, *_, target) in enumerate(rows):
        state = histories.setdefault(u, History(item_dim))
        history[k] = state.features()
        earlier = previous.setdefault(u, [])
        recent[k, :len(earlier)] = earlier
        previous[u] = [k] + earlier[:HISTORY_LENGTH - 1]
        # Baseline: smoothed engagement rate of the item so far.
        popularity[k] = (total[i] + 0.4 * 20) / (shown[i] + 20)
        state.add(item_matrix[i], target)
        matcher = matchers.get(u) or matchers.setdefault(u, RecentMatch(idf, base))
        match[k] = matcher.scores(metadata[i])  # before this impression is added
        matcher.add(metadata[i], target)
        shown[i] += 1
        total[i] += target

    # Only creators seen in training get their own embedding.
    seen = sorted({items[r[2]]["creator_id"] for r, s in zip(rows, split) if s == 0})
    creator_row = {c: i + 1 for i, c in enumerate(seen)}
    creators = np.array([creator_row.get(x["creator_id"], 0) for x in items])

    return {
        "users": users, "items": items, "profiles": profiles, "item_matrix": item_matrix,
        "creators": creators, "creator_row": creator_row, "history": history, "recent": recent, "match": match,
        "idf": idf, "base": base, "match_creators": match_creators,
        "user": np.array([r[1] for r in rows]), "item": np.array([r[2] for r in rows]),
        "session": np.array([r[3] for r in rows]),
        "explore": np.array([r[4] for r in rows]),
        "engaged": np.array([1 - r[5] for r in rows]),
        "target": np.array([r[6] for r in rows], dtype=np.float32),
        "popularity": popularity, "split": split, "times": times,
    }


def batch(d, index, use_history, device):
    user = d["profiles"][d["user"][index]]
    history = d["history"][index] if use_history else np.zeros_like(d["history"][index])
    item = d["item"][index]
    tensors = [torch.from_numpy(np.concatenate([user, history], 1)).to(device),
               torch.from_numpy(d["item_matrix"][item]).to(device),
               torch.from_numpy(d["creators"][item]).to(device)]
    if d.get("attention"):
        rows = d["recent"][index]
        mask = rows >= 0
        events = event_features(d["item_matrix"][d["item"][rows]], d["target"][rows])
        events *= mask[..., None]
        tensors += [torch.from_numpy(events).to(device), torch.from_numpy(mask).to(device)]
    return tuple(tensors)


@torch.no_grad()
def predict(model, d, index, use_history, device):
    model.eval()
    parts = []
    for i in range(0, len(index), 8192):
        part = index[i:i + 8192]
        extra = {}
        if model.match is not None:
            extra["match"] = torch.from_numpy(d["match"][part]).to(device)
        parts.append(torch.sigmoid(model(*batch(d, part, use_history, device), **extra)).cpu())
    return torch.cat(parts).numpy()


def auc(labels, scores):
    """Chance that an engaged impression is scored above a skipped one (ties count half)."""
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return (ranks[labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives)


def per_user_auc(users, labels, scores):
    """AUC within each user, weighted by impressions: how well each feed is ordered."""
    order = np.argsort(users, kind="stable")
    edges = np.flatnonzero(np.diff(users[order])) + 1
    results = [(auc(labels[g], scores[g]), len(g)) for g in np.split(order, edges)]
    results = [(a, n) for a, n in results if a is not None]
    return sum(a * n for a, n in results) / sum(n for _, n in results)


def train(d, use_history, args, device, use_match=False):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    train_index = np.flatnonzero(d["split"] == 0)
    val_index = np.flatnonzero(d["split"] == 1)
    user_dim = d["profiles"].shape[1] + d["history"].shape[1]
    model = TwoTower(user_dim, d["item_matrix"].shape[1], len(d["creator_row"]),
                     attention=d.get("attention", False),
                     matches=len(MATCH_WINDOWS) if use_match else 0).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    best, best_state, stale = float("inf"), None, 0
    for epoch in range(args.epochs):
        model.train()
        rng.shuffle(train_index)
        for start in range(0, len(train_index), 1024):
            index = train_index[start:start + 1024]
            target = torch.from_numpy(d["target"][index]).to(device)
            user, item, creator, *events = batch(d, index, use_history, device)
            # Hide some creators so the "unknown" embedding gets trained too.
            creator = creator * (torch.rand(len(creator), device=device) > 0.05)
            scores = torch.from_numpy(d["match"][index]).to(device) if use_match else None
            logits = model(user, item, creator, *events, match=scores)
            loss = F.binary_cross_entropy_with_logits(logits, target)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

        p = predict(model, d, val_index, use_history, device)
        val_loss = F.binary_cross_entropy(torch.from_numpy(p),
                                          torch.from_numpy(d["target"][val_index])).item()
        print(f"  epoch {epoch + 1}: val loss {val_loss:.4f}")
        if val_loss < best - 1e-4:
            best, best_state, stale = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale == 2:
                break
    model.load_state_dict(best_state)
    return model


def report(name, d, index, scores):
    explore = d["explore"][index]
    labels = d["engaged"][index]
    print(f"{name:22} AUC {auc(labels, scores):.3f}   "
          f"per-user AUC {per_user_auc(d['user'][index], labels, scores):.3f}   "
          f"explore-only AUC {auc(labels[explore], scores[explore]):.3f}")


def drifted_impressions(data, d, index):
    """Which impressions involve an item affected by a taste change. Evaluation only."""
    path = data / "ground_truth" / "drift.jsonl"
    changes = {}
    for change in read_jsonl(path) if path.exists() else []:
        changes.setdefault(change["user_id"], []).append(change)
    return np.array([
        any(touches(c, d["items"][d["item"][k]]) for c in
            active(changes.get(d["users"][d["user"][k]]["user_id"], []), d["times"][k]))
        for k in index
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-demographics", action="store_true", help="include age and gender")
    args = parser.parse_args()
    device = "cpu"  # the model is small enough that this is quick

    print("Building features...")
    d = load(args.data, args.use_demographics)
    test = np.flatnonzero(d["split"] == 2)
    print(f"train {(d['split'] == 0).sum()}, val {(d['split'] == 1).sum()}, test {len(test)}")

    print("Training profile-only baseline...")
    baseline = train(d, False, args, device)
    print("Training two-tower with history...")
    averaged = train(d, True, args, device)
    print("Training two-tower with history and TF-IDF match...")
    model = train(d, True, args, device, use_match=True)

    print("\nTest set (0.5 = random)")
    report("popularity", d, test, d["popularity"][test])
    report("profile only", d, test, predict(baseline, d, test, False, device))
    report("profile + history", d, test, predict(averaged, d, test, True, device))
    p = predict(model, d, test, True, device)
    report("+ tf-idf match", d, test, p)

    drifted = drifted_impressions(args.data, d, test)
    if drifted.any():
        before = predict(baseline, d, test, False, device)
        print("\nBy whether the item was affected by a taste change")
        for name, mask in (("affected", drifted), ("unaffected", ~drifted)):
            labels = d["engaged"][test][mask]
            print(f"  {name} ({mask.mean():.1%} of impressions): observed engagement "
                  f"{d['target'][test][mask].mean():.3f}")
            for label, scores in (("profile only", before), ("+ tf-idf match", p)):
                print(f"    {label:18} predicted {scores[mask].mean():.3f}   "
                      f"AUC {auc(labels, scores[mask]):.3f}")

    print("\nCalibration (the surprise gate needs predicted to be close to observed)")
    for part in np.array_split(np.argsort(p), 5):
        print(f"  predicted {p[part].mean():.3f}   observed {d['target'][test][part].mean():.3f}")

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "creator_row": d["creator_row"],
                "user_dim": d["profiles"].shape[1] + d["history"].shape[1],
                "item_dim": d["item_matrix"].shape[1],
                "use_demographics": args.use_demographics,
                "matches": len(MATCH_WINDOWS), "idf": torch.from_numpy(d["idf"]),
                "base": d["base"], "match_creators": d["match_creators"]}, args.out / "two_tower.pt")
    with torch.no_grad():
        model.eval()
        vectors = model.embed_item(torch.from_numpy(d["item_matrix"]),
                                   torch.from_numpy(d["creators"])).numpy()
    np.savez(args.out / "item_vectors.npz", vectors=vectors,
             item_ids=np.array([x["item_id"] for x in d["items"]]))
    print(f"\nSaved model and item vectors to {args.out}/")


if __name__ == "__main__":
    main()
