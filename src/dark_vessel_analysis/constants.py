"""Project-wide constants matching the thesis methodology."""

from __future__ import annotations

import pandas as pd

STUDY_START = "2020-02-24"
# Earth Engine end dates are exclusive. This includes 2024-02-23.
STUDY_END_EXCLUSIVE = "2024-02-24"
EVENT_DATE = pd.Timestamp("2022-02-24", tz="UTC")

DEFAULT_BBOX = (7.40, 54.11, 13.26, 57.66)
DEFAULT_WORK_CRS = "EPSG:32632"
DEFAULT_AIS_TIME_TOLERANCE_MINUTES = 15
DEFAULT_STRONG_MATCH_METRES = 300.0
DEFAULT_PLAUSIBLE_MATCH_METRES = 500.0
DEFAULT_DARK_CLUSTER_METRES = 100.0
DEFAULT_TEXTURE_RADIUS_PIXELS = 2  # 5 x 5 window
DEFAULT_RANDOM_SEED = 42

SEASON_ORDER = ("DJF", "MAM", "JJA", "SON")
