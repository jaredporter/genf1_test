# genf1

Proof of concept: user embeddings for a short-form, TikTok-style feed of F1 content.

**All data is synthetic.** Users, content, behaviour and the race calendar are invented.
The results show that the pipeline works end to end, not how well it would recommend to
real people.

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and Python 3.13.

```bash
uv run generate_dataset.py   # writes data/
uv run train.py              # trains, evaluates on the test set, writes artifacts/
```

To see suggestions for one user (after the two commands above):

```bash
uv run recommend.py u000000
uv run recommend.py u000000 --new-items new_items.jsonl   # include your own new items
```

New items use the same fields as `data/items.jsonl`, with unused `item_id`s. Unseen
creators get a generic embedding. New topics, teams or drivers need a feature list update
and retraining.

## Data

| Path in `data/` | Contents |
|---|---|
| `users.jsonl` | What the app would know: demographics, favourites, onboarding picks, fan profile |
| `items.jsonl` | Content metadata: type, topics, teams, drivers, creator, language and more |
| `interactions.csv` | Feed impressions: dwell, watch fraction, skip, like, save, share |
| `ground_truth/` | Hidden tastes, item quality and taste drift. **Evaluation only, never model input** |

Defaults are 2,000 users, 8,000 items and 28 days. See `--help` for options;
`--no-drift` keeps tastes fixed.

Taste drift has two forms: short interests in a topic or driver, and lasting changes of
favourite driver. User profiles are deliberately left out of date.

## Model

- **User tower:** profile plus a summary of the last 50 impressions.
- **Item tower:** content metadata, so new items get a vector without retraining.
- **TF-IDF match:** how closely a candidate's metadata matches the last 10 and 50
  impressions, added to the two-tower score.
- **Output:** predicted engagement from 0 to 1.

Age and gender are excluded unless you pass `--use-demographics` to `train.py`.
`features.py` builds the inputs; serving should use the same code.

## Results

Test set (last 7 days), one training seed. AUC is the chance that an engaged item is
scored above a skipped one; 0.5 is random.

| Model | AUC | Per-user AUC |
|---|---|---|
| Popularity | 0.594 | 0.591 |
| Profile only | 0.663 | 0.651 |
| Profile + history | 0.663 | 0.651 |
| Profile + history + TF-IDF | 0.664 | 0.649 |

- History and TF-IDF add very little overall.
- On items affected by drift, the TF-IDF model scores 0.627 against 0.613 for profile
  only, and still under-predicts engagement (0.31 against 0.46 observed).
- A detector given the simulator's hidden settings, but not when or what drifted,
  recovered only about 30% of the drift-affected gap from earlier swipes.
- Attention over recent items (validation data) did no better than TF-IDF and cost more,
  so it is not used by default.

## Other scripts

| Script | What it does |
|---|---|
| `tfidf_experiment.py` | TF-IDF against plain match scores, on validation data |
| `attention_experiment.py` | Averaged history against attention (over 10 minutes) |
| `detectability_check.py` | How much drift can be inferred from earlier swipes |
| `benchmark.py` | Time for one user-tower update, averaged and attention |

## Not built yet

- **Serving loop:** `recommend.py` ranks content offline; nothing serves or updates a live feed.
- **Update gate:** the idea is to re-run the user tower only when behaviour is surprising.
  Add up `(observed - predicted) * item_vector` and update past a threshold or at session
  end. The user tower is cheap (about 0.014 ms on one CPU thread, excluding data
  fetching), so try updating every few swipes first.
- **Direct vector nudge:** a fallback if re-running the tower ever becomes too costly.
- **Spoilers:** the flags exist but do not affect simulated behaviour.

When real metadata and behaviour exist, rerun the TF-IDF and attention comparisons.
`features.py` and the generators assume the current made-up fields.
