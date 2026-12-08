"""Synthetic F1 content catalogue with the metadata a recommender would use."""

from datetime import datetime, timedelta

from generate_users import (CONTENT_TYPES, DRIVER_TEAM, REFERENCE_DATE, TEAMS,
                            TEAM_POPULARITY, TOPICS, pick)

END = datetime.combine(REFERENCE_DATE, datetime.min.time())
RACE_EVERY_DAYS = 14  # simplified calendar, not the real one

# type: (share of catalogue, min seconds, max seconds to consume)
FORMATS = {
    "news_article": (18, 40, 240), "long_form_analysis": (7, 240, 900),
    "podcast": (6, 900, 4200), "creator_video": (14, 60, 900),
    "short_clip": (22, 10, 90), "live_timing": (3, 60, 600),
    "stats_dashboard": (6, 30, 300), "race_schedule": (2, 10, 45),
    "meme": (14, 4, 20), "community_thread": (8, 30, 600),
}
LANGUAGES = {"en": 70, "es": 7, "it": 5, "pt": 5, "de": 4, "fr": 4, "nl": 3, "ja": 2}
EVERGREEN_TOPICS = {"f1_history", "regulations", "sim_racing"}


def race_days(start):
    """Race Sundays from a month before the window to the end of it."""
    day = start - timedelta(days=28)
    day += timedelta(days=(6 - day.weekday()) % 7)
    races = []
    while day <= END:
        races.append(day)
        day += timedelta(days=RACE_EVERY_DAYS)
    return races


def make_catalogue(rng, n, start):
    races = race_days(start)
    first = start - timedelta(days=21)  # so the feed isn't empty on day one
    span = (END - first).total_seconds()
    creators = [f"c{i:04d}" for i in range(300)]
    creator_quality = {c: rng.gauss(0, 0.5) for c in creators}
    creator_weights = [1 / (i + 1) ** 0.8 for i in range(len(creators))]

    items, truth = [], {}
    for i in range(n):
        kind = pick(rng, CONTENT_TYPES, (FORMATS[t][0] for t in CONTENT_TYPES))
        topics = rng.sample(TOPICS, pick(rng, [1, 2, 3], [55, 33, 12]))
        published = first + timedelta(seconds=rng.random() * span)
        # Pull a good share of content towards race weekends.
        if rng.random() < 0.45:
            race = rng.choice(races)
            near = race + timedelta(hours=rng.uniform(-48, 60))
            if first <= near < END:
                published = near

        teams, drivers = [], []
        if rng.random() < 0.75:
            teams = [pick(rng, TEAMS, TEAM_POPULARITY)]
            if rng.random() < 0.2:
                teams.append(rng.choice([t for t in TEAMS if t not in teams]))
            drivers = [d for d in DRIVER_TEAM if DRIVER_TEAM[d] in teams and rng.random() < 0.55]

        previous = [r for r in races if r <= published]
        creator = pick(rng, creators, creator_weights)
        low, high = FORMATS[kind][1:]
        subject = (drivers or teams or ["F1"])[0]
        item_id = f"i{i:06d}"
        items.append({
            "item_id": item_id,
            "type": kind,
            "title": f"{subject}: {topics[0].replace('_', ' ')} ({kind.replace('_', ' ')})",
            "topics": topics,
            "teams": teams,
            "drivers": drivers,
            "creator_id": creator,
            "language": pick(rng, LANGUAGES, LANGUAGES.values()),
            "duration_seconds": int(rng.triangular(low, high, low + (high - low) * 0.25)),
            "complexity": (rng.randint(3, 5) if kind in ("long_form_analysis", "stats_dashboard")
                           else rng.randint(1, 4)),
            "published_at": published.isoformat(timespec="seconds"),
            "race_round": len(previous),
            "is_spoiler": ("race_results" in topics and bool(previous)
                           and published - previous[-1] < timedelta(days=2)),
            "is_evergreen": bool(EVERGREEN_TOPICS & set(topics)),
        })
        # Hidden: how good the item is. A model only sees this through engagement.
        truth[item_id] = {"item_id": item_id,
                          "quality": round(creator_quality[creator] + rng.gauss(0, 0.6), 3)}
    items.sort(key=lambda item: item["published_at"])
    return items, truth, races
