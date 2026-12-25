"""Paths, trial timing and thresholds shared by every analysis.

Times are in seconds from delay onset.
"""

import os
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("REMNANT_DATA", REPOSITORY / "data")).expanduser()
RESULTS = Path(os.environ.get("REMNANT_RESULTS", REPOSITORY / "results")).expanduser()
METADATA = REPOSITORY / "metadata"

MAIN_RECORDINGS = DATA / "dandi_000894"
WORKERS = int(os.environ.get("REMNANT_WORKERS", "4"))

BIN = 0.01
FIRST_BIN = -2.0
LAST_BIN = 2.6

DELAY = 1.7
DELAY_TOLERANCE = 0.05
LIGHT_END = 0.8

BEFORE_LIGHT = (-0.3, 0.0)
DURING_LIGHT = (0.2, 0.6)
LATE_DELAY = (1.3, 1.7)

CONTROL, LEFT, RIGHT, BOTH = 0, 1, 2, 3

MIN_RATE = 0.5
RATE_OFFSET = 0.5
MIN_NEURONS = 10
MIN_SILENCED_PER_SIDE = 5
MIN_SILENCED_CORRECT_PER_SIDE = 4
MIN_CONTROL_CORRECT_PER_SIDE = 20

BOOTSTRAPS = 4000
