"""Generate users, content and feed interactions for the F1 app.

    uv run generate_dataset.py --users 2000 --items 8000 --days 28 --seed 42

Everything under <out>/ground_truth/ is hidden state: use it to evaluate, never to train.
"""

import argparse
import csv
import json
import random
from datetime import timedelta
from pathlib import Path

from drift import make_drift
from generate_content import END, make_catalogue
from generate_interactions import simulate_user
from generate_users import make_user

FIELDS = ["user_id", "item_id", "session_id", "timestamp", "position", "source",
          "dwell_seconds", "watch_fraction", "skipped", "liked", "saved", "shared"]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--users", type=int, default=2_000)
    parser.add_argument("--items", type=int, default=8_000)
    parser.add_argument("--days", type=int, default=28, help="length of the interaction log")
    parser.add_argument("--no-drift", action="store_true", help="keep tastes fixed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()

    rng = random.Random(args.seed)
    start = END - timedelta(days=args.days)
    users, tastes = zip(*(make_user(rng, i) for i in range(args.users)))
    items, quality, races = make_catalogue(rng, args.items, start)

    truth = args.out / "ground_truth"
    truth.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "users.jsonl", users)
    write_jsonl(args.out / "items.jsonl", items)
    write_jsonl(truth / "users.jsonl", tastes)
    write_jsonl(truth / "items.jsonl", quality.values())

    # Separate generator, so drift doesn't change which users and items are created.
    drift_rng = random.Random(f"drift-{args.seed}")
    drifts = [[] if args.no_drift else make_drift(drift_rng, user, start, END) for user in users]
    write_jsonl(truth / "drift.jsonl", (change for changes in drifts for change in changes))

    published = [item["published_at"] for item in items]
    evergreen = [i for i, item in enumerate(items) if item["is_evergreen"]]
    count = 0
    # Rows are grouped by user, then time ordered. Sort by timestamp before splitting.
    with (args.out / "interactions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for user, taste, changes in zip(users, tastes, drifts):
            for row in simulate_user(rng, user, taste, items, published, evergreen,
                                     quality, start, races, changes):
                writer.writerow(row)
                count += 1
    print(f"Wrote {len(users)} users, {len(items)} items, {count} interactions to {args.out}/")


if __name__ == "__main__":
    main()
