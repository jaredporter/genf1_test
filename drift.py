"""Hidden changes in taste during the log. The user's profile is deliberately never updated.

Two kinds: a hook is a short-lived interest in a topic or driver; a switch is a lasting
change of favourite driver. The settings are invented, not measured from real users.
"""

from datetime import datetime, timedelta

from generate_users import DRIVER_TEAM, TOPICS

HOOKS_PER_28_DAYS = 2.0
HOOK_DAYS = (2, 6)
HOOK_BOOST = 2.0
SWITCH_PROBABILITY = 0.2  # per user, over the whole log


def make_drift(rng, user, start, end):
    """Return this user's changes, each with the period it is active."""
    days = (end - start).days
    changes = []
    expected = HOOKS_PER_28_DAYS * days / 28
    for _ in range(int(expected * 2)):
        if rng.random() >= 0.5:
            continue
        begin = start + timedelta(days=rng.uniform(0, days))
        on_driver = rng.random() < 0.5
        changes.append({
            "user_id": user["user_id"], "kind": "hook",
            "field": "drivers" if on_driver else "topics",
            "value": rng.choice(list(DRIVER_TEAM) if on_driver else TOPICS),
            "from": begin.isoformat(timespec="seconds"),
            "to": (begin + timedelta(days=rng.uniform(*HOOK_DAYS))).isoformat(timespec="seconds"),
        })
    if rng.random() < SWITCH_PROBABILITY:
        old = user["preferences"]["favourite_driver"]
        changes.append({
            "user_id": user["user_id"], "kind": "switch", "field": "drivers",
            "value": rng.choice([d for d in DRIVER_TEAM if d != old]), "old_value": old,
            "from": (start + timedelta(days=rng.uniform(0, days))).isoformat(timespec="seconds"),
            "to": end.isoformat(timespec="seconds"),
        })
    return changes


def active(changes, when):
    stamp = when if isinstance(when, str) else when.isoformat(timespec="seconds")
    return [c for c in changes if c["from"] <= stamp < c["to"]]


def touches(change, item):
    """Does this change alter how appealing the item is?"""
    values = item[change["field"]]
    return change["value"] in values or change.get("old_value") in values
