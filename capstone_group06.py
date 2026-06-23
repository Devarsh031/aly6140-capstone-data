"""
capstone_group06.py
-------------------
Self-defined helper functions for the ALY6140 Capstone Project
"Preparing a Traffic Accident and Road Safety Dataset for Severity Analysis."

This module groups the most reusable preprocessing steps into named functions
so that the companion Jupyter notebook stays readable and the cleaning logic
is auditable. Each function follows the NumPy-style docstring convention
introduced in ALY6140 Module 2.

Authors : Poe, Devarsh
Course  : ALY6140 - Analytics Systems Technology
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Data loading
# ---------------------------------------------------------------------------
def load_traffic_data(source):
    """
    Load the traffic accident CSV from a local path or a public URL.

    Parameters
    ----------
    source : str
        Either a local file path (e.g. "06_traffic_accidents_dirty.csv")
        or a public URL such as a GitHub raw link.

    Returns
    -------
    df_raw, df : tuple of pandas.DataFrame
        The original raw frame and an independent working copy.
        Returning both lets the notebook reference the untouched
        ``df_raw`` later for comparison if needed.
    """
    df_raw = pd.read_csv(source)
    df = df_raw.copy()
    return df_raw, df


# ---------------------------------------------------------------------------
# 2. Datetime cleaning
# ---------------------------------------------------------------------------
def clean_datetimes(df, cols=("start_time", "end_time")):
    """
    Parse columns that contain mixed datetime formats into proper datetimes.

    The raw dataset combines at least four formats: ISO datetimes,
    day-month-year strings, U.S. month/day/year strings, and date-only
    values. ``pd.to_datetime`` with ``format='mixed'`` handles the
    heterogeneity; any value that cannot be parsed is set to NaT.

    Parameters
    ----------
    df : pandas.DataFrame
        The working dataframe (modified in place).
    cols : iterable of str, default ("start_time", "end_time")
        Names of the datetime columns to parse.

    Returns
    -------
    pandas.DataFrame
        The same dataframe with the specified columns converted to
        ``datetime64[ns]``.
    """
    for col in cols:
        df[col] = pd.to_datetime(df[col], format="mixed", errors="coerce")
    return df


# ---------------------------------------------------------------------------
# 3. Range validation for numeric columns
# ---------------------------------------------------------------------------
def validate_numeric_ranges(df, ranges):
    """
    Replace physically impossible numeric values with NaN.

    Any value outside the provided ``(low, high)`` interval is treated
    as a sentinel or data-entry error and replaced with NaN, so that a
    downstream imputation step can handle it uniformly.

    Parameters
    ----------
    df : pandas.DataFrame
        The working dataframe (modified in place).
    ranges : dict of str -> tuple of (float, float)
        Mapping from column name to the inclusive plausible range, e.g.
        ``{"temperature_c": (-40, 50), "humidity_percent": (0, 100)}``.

    Returns
    -------
    pandas.DataFrame
        The same dataframe with out-of-range values set to NaN.
    """
    for col, (lo, hi) in ranges.items():
        mask = ~df[col].between(lo, hi)
        df.loc[mask, col] = np.nan
    return df


# ---------------------------------------------------------------------------
# 4. Categorical standardization
# ---------------------------------------------------------------------------
def standardize_weather(df, col="weather_condition", mapping=None):
    """
    Standardize noisy weather labels to a controlled vocabulary.

    Strips whitespace, lowercases the text, and maps synonyms to a
    canonical label. Values that do not appear in the mapping become NaN
    so that the caller can decide how to impute them.

    Parameters
    ----------
    df : pandas.DataFrame
        The working dataframe (modified in place).
    col : str, default "weather_condition"
        Name of the weather column to clean.
    mapping : dict, optional
        Mapping from lowercased raw label to canonical label. A sensible
        default is provided.

    Returns
    -------
    pandas.DataFrame
        The same dataframe with a cleaned weather column.
    """
    if mapping is None:
        mapping = {
            "clear": "Clear",
            "cloudy": "Cloudy",
            "rain": "Rain",
            "rainy": "Rain",
            "heavy rain": "Heavy Rain",
            "fog": "Fog",
            "foggy": "Fog",
            "snow": "Snow",
        }
    df[col] = (
        df[col]
        .astype("string")
        .str.strip()
        .str.lower()
        .map(mapping)
    )
    return df


# ---------------------------------------------------------------------------
# 5. Temporal feature engineering
# ---------------------------------------------------------------------------
def engineer_temporal_features(df, time_col="start_time"):
    """
    Derive temporal features from a parsed datetime column.

    Adds six features:
      * ``accident_hour`` -- hour of day (0-23)
      * ``day_of_week``   -- weekday name
      * ``month``         -- calendar month (1-12)
      * ``is_night``      -- 1 if hour < 6 or >= 19, else 0
      * ``is_weekend``    -- 1 if Saturday or Sunday, else 0
      * ``season``        -- mapped from month to Winter/Spring/Summer/Fall

    Parameters
    ----------
    df : pandas.DataFrame
        The working dataframe (modified in place).
    time_col : str, default "start_time"
        Name of the parsed datetime column to derive features from.

    Returns
    -------
    pandas.DataFrame
        The same dataframe with six new columns added.
    """
    df["accident_hour"] = df[time_col].dt.hour
    df["day_of_week"]   = df[time_col].dt.day_name()
    df["month"]         = df[time_col].dt.month
    df["is_night"]      = ((df["accident_hour"] < 6) | (df["accident_hour"] >= 19)).astype(int)
    df["is_weekend"]    = df[time_col].dt.dayofweek.isin([5, 6]).astype(int)

    season_map = {
        12: "Winter", 1: "Winter", 2: "Winter",
        3:  "Spring", 4: "Spring", 5: "Spring",
        6:  "Summer", 7: "Summer", 8: "Summer",
        9:  "Fall",   10: "Fall",  11: "Fall",
    }
    df["season"] = df["month"].map(season_map)
    return df
