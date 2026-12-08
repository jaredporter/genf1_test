"""Averaged history against attention, with and without TF-IDF match scores. Validation only.

    uv run attention_experiment.py
"""

from pathlib import Path

import numpy as np

import tfidf_experiment as X
import train as T

data = Path("data")
d = T.load(data, False)
val = np.flatnonzero(d["split"] == 1)
drifted = T.drifted_impressions(data, d, val)
labels = d["engaged"][val]

binary = X.metadata(d)
shown = np.unique(d["item"][d["split"] == 0])
idf = np.log((1 + len(shown)) / (1 + binary[shown].sum(0))).astype(np.float32) + 1
match = X.match_scores(d, binary, idf)

print(f"Observed engagement on drift-affected: {d['target'][val][drifted].mean():.3f}")
for name, attention, scores in (("averaged history", False, None),
                                ("averaged + tf-idf", False, match),
                                ("attention", True, None),
                                ("attention + tf-idf", True, match)):
    d["attention"], d["match"] = attention, scores
    values = []
    for seed in X.SEEDS:
        p = X.fit(d, seed)
        values.append([T.auc(labels, p), T.auc(labels[drifted], p[drifted]), p[drifted].mean()])
    values = np.array(values)
    mean, low, high = values.mean(0), values.min(0), values.max(0)
    print(f"{name:20} AUC {mean[0]:.4f} [{low[0]:.4f}-{high[0]:.4f}]   "
          f"drift-affected {mean[1]:.4f} [{low[1]:.4f}-{high[1]:.4f}]   "
          f"predicted {mean[2]:.3f}", flush=True)
