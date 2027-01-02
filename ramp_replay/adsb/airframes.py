"""Rough outside dimensions by ICAO type, rounded to 0.1 m, used for clearance shapes only.

These are ordinary published sizes, not survey data. An unknown type falls back to a light single.
"""
# length, wingspan, tail height, propeller (None, "nose" or "wing")
AIRFRAMES = {
    "C150": (7.3, 10.2, 2.6, "nose"), "C152": (7.3, 10.2, 2.6, "nose"), "C172": (8.3, 11.0, 2.7, "nose"), "C182": (8.8, 11.0, 2.8, "nose"),
    "P28A": (7.3, 10.7, 2.2, "nose"), "PA44": (8.4, 11.8, 2.6, "wing"), "SR20": (7.9, 11.7, 2.7, "nose"), "SR22": (7.9, 11.7, 2.7, "nose"),
    "DA40": (8.1, 11.9, 2.0, "nose"), "DA42": (8.6, 13.4, 2.5, "wing"), "BE36": (8.4, 10.2, 2.6, "nose"), "BE76": (8.9, 11.6, 2.9, "wing"),
    "BE58": (9.1, 11.5, 3.0, "wing"), "PC12": (14.4, 16.3, 4.3, "nose"), "BE20": (13.3, 16.6, 4.6, "wing"), "C208": (11.5, 15.9, 4.5, "nose"),
    "C25A": (14.5, 15.1, 4.2, None), "C56X": (16.0, 17.2, 5.2, None), "E55P": (15.6, 16.2, 5.1, None), "CRJ7": (32.5, 23.2, 7.6, None),
    "E75L": (31.7, 28.7, 9.9, None), "A320": (37.6, 35.8, 11.8, None), "B738": (39.5, 35.8, 12.5, None), "B752": (47.3, 38.0, 13.6, None),
}
DEFAULT = "C172"


def airframe(type_code=None):
    return AIRFRAMES.get(type_code or DEFAULT, AIRFRAMES[DEFAULT])
