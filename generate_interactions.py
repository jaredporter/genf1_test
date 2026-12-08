"""Simulate scrolling sessions in a one-item-at-a-time feed."""

import math
from bisect import bisect_right
from datetime import datetime, timedelta

from drift import HOOK_BOOST, active
from generate_content import END
from generate_users import DRIVER_TEAM

CANDIDATES = 60       # items considered per session
EXPLORE_RATE = 0.2    # share of impressions picked at random
FRESH_DAYS = 10


def appeal(user, taste, item, quality, changes=()):
    # `changes` are the drifts active at the time of the impression.
    """How much this user would like this item. Hidden from any model."""
    prefs, demo = user["preferences"], user["demographics"]
    topic = sum(taste["topic_affinity"][t] for t in item["topics"]) / len(item["topics"])
    score = -2.6 + 2.4 * taste["content_type_affinity"][item["type"]] + 2.2 * topic
    favourite, team = prefs["favourite_driver"], prefs["favourite_team"]
    followed = set(prefs["followed_drivers"])
    for change in changes:
        if change["kind"] == "switch":
            followed.discard(favourite)
            favourite = change["value"]
            team = DRIVER_TEAM[favourite]
        elif change["value"] in item[change["field"]]:
            score += HOOK_BOOST
    if favourite in item["drivers"]:
        score += 1.2
    elif followed & set(item["drivers"]):
        score += 0.6
    if team in item["teams"]:
        score += 0.7
    if item["language"] == demo["language"]:
        score += 0.3
    elif item["language"] != "en":
        score -= 3.0
    score -= 0.25 * abs(item["complexity"] - user["fan_profile"]["knowledge_level"])
    return score + 0.5 * quality


def session_times(rng, user, taste, start, races):
    signup = datetime.fromisoformat(user["behaviour"]["signup_date"])
    day = max(start, signup)
    offset = timedelta(hours=user["demographics"]["utc_offset"])
    boost = taste["race_weekend_multiplier"]
    times = []
    while day < END:
        weekend = any(-2 <= (day - race).days <= 0 for race in races)
        expected = taste["sessions_per_week"] / 7 * (boost if weekend else 1)
        count = int(expected) + (rng.random() < expected % 1)
        for _ in range(count):
            local_hour = rng.triangular(6, 24, 20)
            when = day + timedelta(hours=local_hour) - offset  # stored as UTC
            if max(start, signup) <= when < END:
                times.append(when)
        day += timedelta(days=1)
    return sorted(times)


def react(rng, score, item, taste):
    """Turn appeal into what the app would log."""
    p = 1 / (1 + math.exp(-(score + rng.gauss(0, 0.5))))
    skipped = rng.random() > 0.15 + 0.8 * p
    if skipped:
        dwell = min(rng.uniform(0.3, 3.0), item["duration_seconds"])
        fraction = dwell / item["duration_seconds"]
    else:
        fraction = min(1.0, max(0.02, rng.betavariate(1 + 5 * p, 4 - 2.5 * p)))
        # Long pieces rarely get finished in a feed.
        fraction *= min(1.0, (taste["avg_session_minutes"] * 60 / item["duration_seconds"]) ** 0.5)
        dwell = fraction * item["duration_seconds"]
    liked = not skipped and rng.random() < 0.25 * p ** 2
    return {
        "dwell_seconds": round(dwell, 1),
        "watch_fraction": round(fraction, 3),
        "skipped": int(skipped),
        "liked": int(liked),
        "saved": int(not skipped and rng.random() < 0.06 * p ** 2),
        "shared": int(not skipped and rng.random() < 0.04 * p ** 3),
    }


def simulate_user(rng, user, taste, items, published, evergreen, quality, start, races, changes):
    """Yield this user's impressions in time order."""
    seen = set()
    for number, begin in enumerate(session_times(rng, user, taste, start, races)):
        low = bisect_right(published, (begin - timedelta(days=FRESH_DAYS)).isoformat())
        high = bisect_right(published, begin.isoformat())
        pool = rng.sample(range(low, high), min(CANDIDATES, high - low))
        old = evergreen[: bisect_right(evergreen, low - 1)]
        pool += rng.sample(old, min(8, len(old)))
        pool = [i for i in pool if items[i]["item_id"] not in seen]
        now = active(changes, begin)
        scores = {i: appeal(user, taste, items[i], quality[items[i]["item_id"]]["quality"], now)
                  for i in pool}
        # The logging policy is a noisy stand-in for an imperfect existing ranker.
        ranked = sorted(pool, key=lambda i: scores[i] + rng.gauss(0, 1.5), reverse=True)

        budget = rng.lognormvariate(0, 0.4) * taste["avg_session_minutes"] * 60
        clock, position = begin, 0
        while pool and budget > 0 and position < 30:
            if rng.random() < EXPLORE_RATE:
                source, choice = "explore", rng.choice(pool)
            else:
                source, choice = "ranked", next(i for i in ranked if i in scores)
            pool.remove(choice)
            score = scores.pop(choice)
            item = items[choice]
            seen.add(item["item_id"])
            outcome = react(rng, score, item, taste)
            yield {
                "user_id": user["user_id"],
                "item_id": item["item_id"],
                "session_id": f"{user['user_id']}-{number:04d}",
                "timestamp": clock.isoformat(timespec="seconds"),
                "position": position,
                "source": source,
                **outcome,
            }
            spent = outcome["dwell_seconds"] + 1
            clock += timedelta(seconds=spent)
            budget -= spent
            position += 1
