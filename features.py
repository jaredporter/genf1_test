"""Turn users, items and history into model inputs. Training and serving must share this."""

import json
import math
from collections import deque

import numpy as np

from generate_content import LANGUAGES
from generate_users import CONTENT_TYPES, DEVICES, DRIVER_TEAM, GENDERS, TEAMS, TOPICS

HISTORY_LENGTH = 50
MATCH_WINDOWS = (10, 50)
DRIVERS = list(DRIVER_TEAM)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def multi_hot(values, vocabulary):
    return [float(v in values) for v in vocabulary]


def engagement(skipped, watch_fraction, liked, saved, shared):
    """Single 0-1 training target. The weights are a product decision: tune them."""
    if skipped:
        return 0.0
    return min(1.0, 0.4 + 0.4 * watch_fraction + 0.3 * liked + 0.4 * saved + 0.5 * shared)


def item_features(item):
    return np.array(
        multi_hot([item["type"]], CONTENT_TYPES)
        + multi_hot(item["topics"], TOPICS)
        + multi_hot(item["teams"], TEAMS)
        + multi_hot(item["drivers"], DRIVERS)
        + multi_hot([item["language"]], LANGUAGES)
        + [math.log1p(item["duration_seconds"]) / 10, item["complexity"] / 5,
           float(item["is_evergreen"]), float(item["is_spoiler"])],
        dtype=np.float32,
    )


def profile_features(user, use_demographics=False):
    demo, prefs, fan = user["demographics"], user["preferences"], user["fan_profile"]
    values = (
        multi_hot([prefs["favourite_team"]], TEAMS)
        + multi_hot([prefs["favourite_driver"]], DRIVERS)
        + multi_hot(prefs["followed_drivers"], DRIVERS)
        + multi_hot(prefs["onboarding_topics"], TOPICS)
        + multi_hot(prefs["onboarding_formats"], CONTENT_TYPES)
        + multi_hot([demo["language"]], LANGUAGES)
        + multi_hot([user["behaviour"]["device"]], DEVICES)
        + [fan["knowledge_level"] / 5, fan["races_watched_pct"],
           (2026 - fan["fan_since_year"]) / 40, float(fan["attended_a_race"]),
           float(user["behaviour"]["subscription"] == "premium"),
           float(prefs["spoiler_free"])]
    )
    if use_demographics:
        values += [demo["age"] / 80] + multi_hot([demo["gender"]], GENDERS)
    return np.array(values, dtype=np.float32)


def metadata_features(item, creators):
    """Binary metadata for TF-IDF matching. A creator not in `creators` is ignored."""
    return np.array(
        multi_hot([item["type"]], CONTENT_TYPES) + multi_hot(item["topics"], TOPICS)
        + multi_hot(item["teams"], TEAMS) + multi_hot(item["drivers"], DRIVERS)
        + multi_hot([item["language"]], LANGUAGES) + multi_hot([item["creator_id"]], creators),
        dtype=np.float32)


def inverse_document_frequency(metadata):
    """Rare metadata values get more weight. `metadata` is one row per item."""
    return (np.log((1 + len(metadata)) / (1 + metadata.sum(0))) + 1).astype(np.float32)


def unit(v):
    return v / (np.linalg.norm(v) + 1e-8)


class RecentMatch:
    """TF-IDF cosine between a candidate and what the user recently engaged with or passed over.

    Engagement above `base` (the training average) counts for an item's metadata, below
    counts against it. Updating costs one vector addition per swipe.
    """

    def __init__(self, idf, base):
        self.idf, self.base = idf, base
        self.queues = [deque() for _ in MATCH_WINDOWS]
        self.sums = [np.zeros(len(idf), dtype=np.float32) for _ in MATCH_WINDOWS]

    def add(self, metadata, target):
        value = target - self.base
        for length, queue, total in zip(MATCH_WINDOWS, self.queues, self.sums):
            queue.append((metadata, value))
            total += value * metadata
            if len(queue) > length:
                old, old_value = queue.popleft()
                total -= old_value * old

    def scores(self, metadata):
        item = unit(metadata * self.idf)
        return np.array([unit(total * self.idf) @ item for total in self.sums], dtype=np.float32)


def event_features(item_vectors, targets):
    """One row per past event for the attention layer: engaged with, passed over, shown."""
    targets = targets[..., None]
    return np.concatenate([item_vectors * targets, item_vectors * (1 - targets),
                           item_vectors, targets], -1).astype(np.float32)


class History:
    """A user's recent interactions, summarised as what they engaged with and what they didn't."""

    def __init__(self, item_dim):
        self.events = deque()
        self.liked = np.zeros(item_dim)
        self.passed = np.zeros(item_dim)
        self.liked_weight = 0.0
        self.passed_weight = 0.0

    def _apply(self, vector, target, sign):
        self.liked += sign * target * vector
        self.liked_weight += sign * target
        self.passed += sign * (1 - target) * vector
        self.passed_weight += sign * (1 - target)

    def add(self, vector, target):
        self.events.append((vector, target))
        self._apply(vector, target, 1)
        if len(self.events) > HISTORY_LENGTH:
            self._apply(*self.events.popleft(), -1)

    def recent(self):
        """(events, mask) for the attention layer, newest first, padded to a fixed length."""
        item_dim = len(self.liked)
        vectors = np.zeros((HISTORY_LENGTH, item_dim), dtype=np.float32)
        targets = np.zeros(HISTORY_LENGTH, dtype=np.float32)
        for slot, (vector, target) in enumerate(reversed(self.events)):
            vectors[slot], targets[slot] = vector, target
        mask = np.arange(HISTORY_LENGTH) < len(self.events)
        return event_features(vectors, targets) * mask[:, None], mask

    def features(self):
        return np.concatenate([
            self.liked / max(self.liked_weight, 1.0),
            self.passed / max(self.passed_weight, 1.0),
            [len(self.events) / HISTORY_LENGTH],
        ]).astype(np.float32)
