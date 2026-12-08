"""Suggest content for one user with the trained model. Run train.py first.

    uv run recommend.py u000000
    uv run recommend.py u000000 --new-items new_items.jsonl

New items use the same fields as data/items.jsonl and need an item_id not already used.
This is an offline demo, not a serving system.
"""

import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

from features import (History, RecentMatch, engagement, item_features, metadata_features,
                      profile_features, read_jsonl)
from generate_interactions import FRESH_DAYS
from model import TwoTower

SHORTLIST = 300  # retrieved by vector similarity, then re-ranked with the match scores


class Recommender:
    def __init__(self, model_path):
        self.saved = torch.load(model_path, weights_only=True)
        self.model = TwoTower(self.saved["user_dim"], self.saved["item_dim"],
                              len(self.saved["creator_row"]), matches=self.saved["matches"])
        self.model.load_state_dict(self.saved["state"])
        self.model.eval()
        self.idf = self.saved["idf"].numpy()

    def metadata(self, item):
        return metadata_features(item, self.saved["match_creators"])

    def user_state(self, items, events):
        """Rebuild history from past interactions (rows of interactions.csv, any order)."""
        history = History(self.saved["item_dim"])
        match = RecentMatch(self.idf, self.saved["base"])
        for row in sorted(events, key=lambda r: r["timestamp"]):
            item = items[row["item_id"]]
            target = engagement(int(row["skipped"]), float(row["watch_fraction"]),
                                int(row["liked"]), int(row["saved"]), int(row["shared"]))
            history.add(item_features(item), target)
            match.add(self.metadata(item), target)
        return history, match

    @torch.inference_mode()
    def score(self, user, history, match, candidates, shortlist=SHORTLIST):
        """Return [(predicted engagement, item)] for the candidates, best first."""
        if not candidates:
            return []
        profile = profile_features(user, self.saved["use_demographics"])
        inputs = torch.from_numpy(np.concatenate([profile, history.features()]))[None]
        user_vector = self.model.embed_user(inputs)[0]
        features = torch.from_numpy(np.stack([item_features(x) for x in candidates]))
        creators = torch.tensor([self.saved["creator_row"].get(x["creator_id"], 0)
                                 for x in candidates])
        vectors = self.model.embed_item(features, creators)

        similarity = vectors @ user_vector
        top = similarity.topk(min(shortlist, len(candidates))).indices
        matches = torch.from_numpy(np.stack(
            [match.scores(self.metadata(candidates[i])) for i in top.tolist()]))
        logits = (self.model.log_scale.exp() * similarity[top] + self.model.bias
                  + self.model.match(matches).squeeze(-1))
        order = logits.argsort(descending=True)
        return [(float(torch.sigmoid(logits[i])), candidates[int(top[i])]) for i in order]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("user_id")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/two_tower.pt"))
    parser.add_argument("--new-items", type=Path, help="extra items to consider (JSON lines)")
    parser.add_argument("--top", type=int, default=10)
    args = parser.parse_args()

    users = {u["user_id"]: u for u in read_jsonl(args.data / "users.jsonl")}
    if args.user_id not in users:
        parser.error(f"unknown user {args.user_id}")
    items = {x["item_id"]: x for x in read_jsonl(args.data / "items.jsonl")}
    new = read_jsonl(args.new_items) if args.new_items else []
    if any(x["item_id"] in items for x in new):
        parser.error("a new item reuses an existing item_id")

    events, latest = [], ""
    with open(args.data / "interactions.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            latest = max(latest, row["timestamp"])
            if row["user_id"] == args.user_id:
                events.append(row)

    recommender = Recommender(args.model)
    history, match = recommender.user_state(items, events)

    # Unseen items that are recent or evergreen as of the end of the log, plus any new ones.
    seen = {row["item_id"] for row in events}
    cutoff = (datetime.fromisoformat(latest) - timedelta(days=FRESH_DAYS)).isoformat()
    candidates = [x for x in items.values() if x["item_id"] not in seen
                  and x["published_at"] <= latest
                  and (x["published_at"] >= cutoff or x["is_evergreen"])]
    ranked = recommender.score(users[args.user_id], history, match, candidates + new)

    prefs = users[args.user_id]["preferences"]
    print(f"{args.user_id}: favourite {prefs['favourite_driver']} / {prefs['favourite_team']}, "
          f"onboarding {', '.join(prefs['onboarding_topics']) or 'skipped'}, "
          f"{len(events)} past impressions")
    print(f"\nTop {args.top} of {len(candidates) + len(new)} candidates")
    for p, item in ranked[:args.top]:
        print(f"  {p:.3f}  {item['item_id']}  {item['language']}  {item['title']}")

    if new:
        # Show every new item's score, even those that miss the shortlist.
        print("\nNew items")
        for p, item in recommender.score(users[args.user_id], history, match, new, len(new)):
            rank = next((i + 1 for i, (_, x) in enumerate(ranked) if x is item), None)
            place = f"rank {rank}" if rank else "not shortlisted"
            print(f"  {p:.3f}  {item['item_id']}  {place}  {item['title']}")


if __name__ == "__main__":
    main()
