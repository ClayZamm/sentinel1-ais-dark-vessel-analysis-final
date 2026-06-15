import pandas as pd

from dark_vessel_analysis.analysis import (
    add_analysis_columns,
    assign_period,
    assign_season,
    mann_whitney_summary,
)


def test_period_breakpoint_is_inclusive():
    assert assign_period(pd.Timestamp("2022-02-23T23:59:59Z")) == "pre"
    assert assign_period(pd.Timestamp("2022-02-24T00:00:00Z")) == "post"


def test_seasons():
    assert assign_season(pd.Timestamp("2022-01-10")) == "DJF"
    assert assign_season(pd.Timestamp("2022-04-10")) == "MAM"
    assert assign_season(pd.Timestamp("2022-07-10")) == "JJA"
    assert assign_season(pd.Timestamp("2022-10-10")) == "SON"


def test_analysis_rate_and_test_summary():
    raw = pd.DataFrame(
        {
            "date": ["2021-01-01", "2021-07-01", "2023-01-01", "2023-07-01"],
            "strong": [5, 4, 2, 1],
            "plausible": [1, 1, 1, 1],
            "dark_vessels": [4, 5, 7, 8],
            "total_detections": [10, 10, 10, 10],
        }
    )
    analysed = add_analysis_columns(raw)
    assert analysed.loc[0, "valid_total"] == 10
    assert analysed.loc[0, "dark_vessel_rate"] == 0.4
    stats = mann_whitney_summary(analysed)
    assert stats["n_pre"] == 2
    assert stats["n_post"] == 2
