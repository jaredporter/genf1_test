"""How much of the drift can be inferred from earlier swipes? Validation data only.

    uv run detectability_check.py

The detector is told things no real model would be: each user's stable tastes, item
quality and the drift settings. It is NOT told when a drift happens or what it is about.
It infers that from earlier skip / no-skip outcomes. It treats possible drifts one at a
time, so it is an approximate guide to what is achievable, not a strict upper bound.
"""

from pathlib import Path

import numpy as np

import train as T
from drift import HOOK_BOOST, HOOK_DAYS, HOOKS_PER_28_DAYS, SWITCH_PROBABILITY, active
from features import DRIVERS, read_jsonl
from generate_interactions import appeal
from generate_users import TOPICS


def engage_probability(score):
    """Chance of not skipping, as in generate_interactions.react (ignoring its extra noise)."""
    return 0.15 + 0.8 / (1 + np.exp(-score))


def main():
    data = Path("data")
    d = T.load(data, False)
    tastes = read_jsonl(data / "ground_truth" / "users.jsonl")
    quality = {x["item_id"]: x["quality"] for x in read_jsonl(data / "ground_truth" / "items.jsonl")}
    changes = {}
    for change in read_jsonl(data / "ground_truth" / "drift.jsonl"):
        changes.setdefault(change["user_id"], []).append(change)

    stamps = np.array(d["times"], dtype="datetime64[s]")
    days = (stamps - stamps[0]) / np.timedelta64(1, "D")
    log_days = days[-1]

    # Chance that a given hook or switch is active, before looking at any swipes.
    mean_hook = sum(HOOK_DAYS) / 2
    active_hooks = HOOKS_PER_28_DAYS / 28 * mean_hook
    hook_prior = {"drivers": active_hooks * 0.5 / len(DRIVERS),
                  "topics": active_hooks * 0.5 / len(TOPICS)}
    switch_prior = SWITCH_PROBABILITY * 0.5 / (len(DRIVERS) - 1)
    # A hook that is active now started `age` days ago, weighted by P(duration > age).
    ages = np.linspace(0.05, HOOK_DAYS[1] - 0.05, 24)
    age_weight = np.clip((HOOK_DAYS[1] - ages) / (HOOK_DAYS[1] - HOOK_DAYS[0]), 0, 1)
    age_weight /= age_weight.sum()

    names, results = ("ignores drift", "inferred from swipes", "knows drift"), []
    users, labels, affected = [], [], []
    for u in range(0, len(d["users"]), 2):  # every second user, to keep this quick
        rows = np.flatnonzero((d["user"] == u) & (d["split"] <= 1))
        val = np.flatnonzero(d["split"][rows] == 1)
        if not len(val):
            continue
        user, taste, mine = d["users"][u], tastes[u], changes.get(d["users"][u]["user_id"], [])
        items = [d["items"][i] for i in d["item"][rows]]
        q = [quality[x["item_id"]] for x in items]
        base = np.array([appeal(user, taste, x, v) for x, v in zip(items, q)])
        y, t = d["engaged"][rows], days[rows]
        old = user["preferences"]["favourite_driver"]

        def evidence(shifted):
            """Running log likelihood ratio: this drift against no drift."""
            p0, p1 = engage_probability(base), engage_probability(shifted)
            ratio = np.where(y == 1, np.log(p1 / p0), np.log((1 - p1) / (1 - p0)))
            return np.concatenate([[0], np.cumsum(ratio)])

        hooks, switches = {}, {}
        for field, values in (("drivers", DRIVERS), ("topics", TOPICS)):
            for value in values:
                has = np.array([value in x[field] for x in items])
                hooks[field, value] = evidence(base + HOOK_BOOST * has)
        for driver in DRIVERS:
            if driver != old:
                change = [{"kind": "switch", "value": driver}]
                switches[driver] = evidence(np.array(
                    [appeal(user, taste, x, v, change) for x, v in zip(items, q)]))

        for k in val:
            item, quality_k, now = items[k], q[k], t[k]

            def posterior(running, starts, weights, prior):
                likelihood = np.exp(running[k] - running[np.searchsorted(t[:k], starts)])
                odds = prior * (likelihood @ weights)
                return odds / (odds + 1 - prior)

            candidates = []  # (chance it is active, score if it is)
            for field in ("drivers", "topics"):
                for value in item[field]:
                    chance = posterior(hooks[field, value], now - ages, age_weight,
                                       hook_prior[field])
                    candidates.append((chance, base[k] + HOOK_BOOST))
            since = np.linspace(0, now, 24)
            for driver, running in switches.items():
                shifted = appeal(user, taste, item, quality_k,
                                 [{"kind": "switch", "value": driver}])
                if shifted != base[k]:
                    prior = switch_prior * now / log_days
                    if prior > 0:
                        chance = posterior(running, since, np.full(24, 1 / 24), prior)
                        candidates.append((chance, shifted))

            plain = engage_probability(base[k])
            inferred = plain + sum(c * (engage_probability(s) - plain) for c, s in candidates)
            truth = active(mine, d["times"][rows[k]])
            known = appeal(user, taste, item, quality_k, truth)
            results.append((base[k], inferred, known))
            users.append(u)
            labels.append(y[k])
            affected.append(rows[k])

    results = np.array(results)
    labels, users = np.array(labels), np.array(users)
    drifted = T.drifted_impressions(data, d, np.array(affected))
    print(f"{len(labels)} validation impressions, {drifted.sum()} drift-affected")
    for column, name in enumerate(names):
        s = results[:, column]
        print(f"{name:22} AUC {T.auc(labels, s):.4f}   "
              f"drift-affected AUC {T.auc(labels[drifted], s[drifted]):.4f}")


if __name__ == "__main__":
    main()
