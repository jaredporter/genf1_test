"""Synthetic users for an F1 content-feed app.

Each user is drawn from a hidden persona (sometimes blended with a second one).
make_user returns (profile, truth): the profile is what the app would know, the truth
is what drives behaviour in the simulation and must never be used as model input.
Run generate_dataset.py to produce the files.
"""

import random
from datetime import date, timedelta

# Fixed so that the same seed always gives the same data.
REFERENCE_DATE = date(2026, 12, 1)

# 2026 grid
TEAMS = {
    "McLaren": ["Lando Norris", "Oscar Piastri"],
    "Mercedes": ["George Russell", "Kimi Antonelli"],
    "Red Bull": ["Max Verstappen", "Isack Hadjar"],
    "Ferrari": ["Charles Leclerc", "Lewis Hamilton"],
    "Williams": ["Alex Albon", "Carlos Sainz"],
    "Racing Bulls": ["Liam Lawson", "Arvid Lindblad"],
    "Aston Martin": ["Fernando Alonso", "Lance Stroll"],
    "Haas": ["Esteban Ocon", "Oliver Bearman"],
    "Audi": ["Nico Hulkenberg", "Gabriel Bortoleto"],
    "Alpine": ["Pierre Gasly", "Franco Colapinto"],
    "Cadillac": ["Sergio Perez", "Valtteri Bottas"],
}
TEAM_POPULARITY = [18, 12, 14, 24, 7, 3, 6, 3, 4, 4, 5]  # same order as TEAMS
DRIVER_TEAM = {driver: team for team, drivers in TEAMS.items() for driver in drivers}

# country: (weight, language, UTC offset, drivers/teams that get a local boost)
COUNTRIES = {
    "US": (22, "en", -5, ["Cadillac", "Haas"]),
    "GB": (14, "en", 0, ["Lando Norris", "Lewis Hamilton", "George Russell", "Oliver Bearman"]),
    "IT": (8, "it", 1, ["Ferrari", "Kimi Antonelli"]),
    "NL": (6, "nl", 1, ["Max Verstappen"]),
    "BR": (8, "pt", -3, ["Gabriel Bortoleto"]),
    "MX": (7, "es", -6, ["Sergio Perez"]),
    "ES": (6, "es", 1, ["Carlos Sainz", "Fernando Alonso"]),
    "DE": (6, "de", 1, ["Nico Hulkenberg", "Mercedes", "Audi"]),
    "FR": (5, "fr", 1, ["Pierre Gasly", "Esteban Ocon", "Isack Hadjar", "Alpine"]),
    "AU": (5, "en", 10, ["Oscar Piastri"]),
    "IN": (5, "en", 5.5, []),
    "JP": (4, "ja", 9, []),
    "CA": (4, "en", -5, ["Lance Stroll"]),
}

CONTENT_TYPES = [
    "news_article", "long_form_analysis", "podcast", "creator_video", "short_clip",
    "live_timing", "stats_dashboard", "race_schedule", "meme", "community_thread",
]
TOPICS = [
    "race_results", "technical_upgrades", "strategy", "driver_market_rumours",
    "paddock_lifestyle", "team_politics", "regulations", "f1_history",
    "fantasy_and_predictions", "junior_series", "merch_and_fashion", "sim_racing",
]
GENDERS = ["female", "male", "non_binary", "undisclosed"]
AGE_BANDS = [(13, 17), (18, 24), (25, 34), (35, 44), (45, 54), (55, 75)]
DEVICES = ["ios", "android", "web"]

# "content" and "topics" list what the persona over-indexes on; everything else stays low.
PERSONAS = {
    "data_nerd": {
        "weight": 14, "ages": [3, 20, 36, 25, 11, 5], "genders": [22, 70, 3, 5],
        "content": ["stats_dashboard", "live_timing", "long_form_analysis"],
        "topics": ["strategy", "technical_upgrades", "regulations"],
        "knowledge": 4.3, "sessions": 9, "minutes": 14, "since": 2014, "premium": 0.35,
        "devices": [30, 30, 40],
    },
    "drive_to_survive_newcomer": {
        "weight": 20, "ages": [12, 38, 32, 12, 4, 2], "genders": [52, 40, 3, 5],
        "content": ["short_clip", "creator_video", "meme"],
        "topics": ["paddock_lifestyle", "team_politics", "driver_market_rumours"],
        "knowledge": 1.8, "sessions": 6, "minutes": 7, "since": 2022, "premium": 0.08,
        "devices": [62, 32, 6],
    },
    "driver_superfan": {
        "weight": 16, "ages": [18, 42, 25, 9, 4, 2], "genders": [58, 34, 4, 4],
        "content": ["short_clip", "community_thread", "creator_video", "news_article"],
        "topics": ["paddock_lifestyle", "merch_and_fashion", "driver_market_rumours"],
        "knowledge": 2.8, "sessions": 15, "minutes": 9, "since": 2020, "premium": 0.18,
        "devices": [60, 35, 5],
    },
    "long_time_purist": {
        "weight": 12, "ages": [0, 3, 12, 25, 32, 28], "genders": [18, 74, 1, 7],
        "content": ["long_form_analysis", "podcast", "news_article"],
        "topics": ["f1_history", "regulations", "technical_upgrades", "race_results"],
        "knowledge": 4.4, "sessions": 6, "minutes": 18, "since": 1996, "premium": 0.28,
        "devices": [35, 25, 40],
    },
    "casual_follower": {
        "weight": 22, "ages": [6, 18, 28, 22, 15, 11], "genders": [35, 55, 2, 8],
        "content": ["news_article", "race_schedule", "short_clip"],
        "topics": ["race_results", "driver_market_rumours"],
        "knowledge": 2.2, "sessions": 2, "minutes": 4, "since": 2018, "premium": 0.03,
        "devices": [45, 40, 15],
    },
    "fantasy_competitor": {
        "weight": 9, "ages": [5, 28, 38, 19, 7, 3], "genders": [25, 68, 2, 5],
        "content": ["stats_dashboard", "news_article", "podcast", "community_thread"],
        "topics": ["fantasy_and_predictions", "strategy", "race_results"],
        "knowledge": 3.5, "sessions": 10, "minutes": 10, "since": 2019, "premium": 0.30,
        "devices": [45, 40, 15],
    },
    "sim_racer_gamer": {
        "weight": 7, "ages": [20, 40, 28, 9, 2, 1], "genders": [14, 78, 3, 5],
        "content": ["creator_video", "live_timing", "community_thread", "meme"],
        "topics": ["sim_racing", "technical_upgrades", "junior_series"],
        "knowledge": 3.4, "sessions": 8, "minutes": 16, "since": 2019, "premium": 0.15,
        "devices": [20, 30, 50],
    },
}


def clamp(value, low, high):
    return max(low, min(high, value))


def pick(rng, options, weights):
    return rng.choices(list(options), weights=list(weights))[0]


def affinities(rng, keys, favoured_a, favoured_b, blend):
    """Score each key 0-1 as a noisy mix of the primary and secondary persona."""
    scores = {}
    for key in keys:
        base_a = 0.72 if key in favoured_a else 0.18
        base_b = 0.72 if key in favoured_b else 0.18
        mean = (1 - blend) * base_a + blend * base_b
        scores[key] = round(clamp(rng.gauss(mean, 0.12), 0, 1), 3)
    return scores


def stated(rng, scores, most):
    """Pick up to `most` favourites, with noise; some users skip the question."""
    if rng.random() < 0.15:
        return []
    noisy = {key: value + rng.gauss(0, 0.25) for key, value in scores.items()}
    return sorted(noisy, key=noisy.get, reverse=True)[: rng.randint(1, most)]


def make_user(rng, index):
    primary = pick(rng, PERSONAS, (p["weight"] for p in PERSONAS.values()))
    secondary = rng.choice([name for name in PERSONAS if name != primary])
    blend = rng.uniform(0.1, 0.45) if rng.random() < 0.5 else 0.0
    a, b = PERSONAS[primary], PERSONAS[secondary]

    def mix(field):
        return (1 - blend) * a[field] + blend * b[field]

    country = pick(rng, COUNTRIES, (c[0] for c in COUNTRIES.values()))
    _, language, utc_offset, local = COUNTRIES[country]
    age = rng.randint(*pick(rng, AGE_BANDS, a["ages"]))

    # Favourite driver follows team popularity plus a home-country boost.
    drivers = list(DRIVER_TEAM)
    weights = []
    for driver in drivers:
        team = DRIVER_TEAM[driver]
        weight = TEAM_POPULARITY[list(TEAMS).index(team)]
        if driver in local or team in local:
            weight = weight * 3 + 12
        weights.append(weight)
    favourite_driver = pick(rng, drivers, weights)
    if rng.random() < 0.8:
        favourite_team = DRIVER_TEAM[favourite_driver]
    else:
        favourite_team = pick(rng, TEAMS, TEAM_POPULARITY)
    others = [d for d in drivers if d != favourite_driver]
    followed_drivers = [favourite_driver] + rng.sample(others, rng.choice([0, 0, 1, 1, 2, 3]))

    content = affinities(rng, CONTENT_TYPES, a["content"], b["content"], blend)
    topics = affinities(rng, TOPICS, a["topics"], b["topics"], blend)

    # You can't have followed F1 since before you were about six.
    first_possible = REFERENCE_DATE.year - age + 6
    fan_since = round(rng.gauss(mix("since"), 3))
    fan_since = int(clamp(fan_since, min(max(1970, first_possible), 2026), 2026))

    sessions = max(0.2, rng.lognormvariate(0, 0.5) * mix("sessions"))
    session_minutes = max(0.5, rng.lognormvariate(0, 0.35) * mix("minutes"))
    signup = REFERENCE_DATE - timedelta(days=int(rng.triangular(1, 1100, 1)))

    user = {
        "user_id": f"u{index:06d}",
        "demographics": {
            "age": age,
            "gender": pick(rng, GENDERS, a["genders"]),
            "country": country,
            "language": language if rng.random() < 0.85 else "en",
            "utc_offset": utc_offset,
        },
        "preferences": {
            "favourite_team": favourite_team,
            "favourite_driver": favourite_driver,
            "followed_drivers": followed_drivers,
            # What they ticked at onboarding: a noisy, partial view of their real taste.
            "onboarding_topics": stated(rng, topics, 3),
            "onboarding_formats": stated(rng, content, 2),
            "spoiler_free": rng.random() < (0.22 if utc_offset >= 5 or utc_offset <= -5 else 0.08),
            "notifications_enabled": rng.random() < clamp(0.25 + sessions / 25, 0, 0.9),
        },
        "fan_profile": {
            "fan_since_year": fan_since,
            "knowledge_level": int(clamp(round(rng.gauss(mix("knowledge"), 0.6)), 1, 5)),
            "races_watched_pct": round(clamp(rng.gauss(mix("knowledge") / 5, 0.15), 0, 1), 2),
            "attended_a_race": rng.random() < clamp((age - 13) / 100 + mix("premium") / 2, 0, 1),
        },
        "behaviour": {
            "signup_date": signup.isoformat(),
            "device": pick(rng, DEVICES, a["devices"]),
            "subscription": "premium" if age >= 18 and rng.random() < mix("premium") else "free",
        },
    }
    label = {
        "user_id": user["user_id"],
        "primary_persona": primary,
        "secondary_persona": secondary if blend else None,
        "secondary_weight": round(blend, 2),
        "content_type_affinity": content,
        "topic_affinity": topics,
        "sessions_per_week": round(sessions, 2),
        "avg_session_minutes": round(session_minutes, 2),
        "race_weekend_multiplier": round(max(1.0, rng.gauss(2.2, 0.6)), 2),
    }
    return user, label
