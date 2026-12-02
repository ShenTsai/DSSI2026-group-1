"""Read the YouBike open-network inputs produced by data/code/youbike_transition_probs.ipynb.

All tables live in data/processed/youbike_transition/ and share one time grid:

    split      "train_2024" (estimated from 2024 trips only; use for 2025 out-of-sample backtests)
               "full_2024_2025" (estimated from 2024 + 2025; use for the production simulation)
    period     "學期" / "假期" (calendar `semester`)
    day_regime "mon_thu_work" / "fri_work" / "sat_off" / "sun_holiday" (see `day_regime_of`)
    hour       0-23 (rental hour for transitions and rentals; return hour for outside inflow)

Functions
---------
get_matrix(period, day_regime, hour, split=...)          123 x 124 transition matrix P(dest | origin)
get_delay_kernel(period, day_regime, hour, split=...)    arrival-hour kernel for each (origin, dest)
get_travel_time(period, day_regime, hour, split=...)     median / trimmed-mean ride minutes
get_outside_inflow(period, day_regime, hour, split=...)  exogenous returns from outside the study area
get_rent_rates(period, day_regime, hour, split=...)      mean rentals per hour at each origin
day_regime_of(date)                                       (period, day_regime) of a calendar date

Network design: rows are the 123 in-field origin stations; columns are the same 123 stations
plus "區外" (outside the study area). "區外" is a destination only. Bikes entering from outside
are NOT a row of the matrix; they come from `get_outside_inflow`.

Example
-------
>>> import sys; sys.path.insert(0, "data/code")
>>> from transition_matrix import get_matrix, get_delay_kernel, get_outside_inflow, day_regime_of
>>> period, regime = day_regime_of("2025-03-12")            # ("學期", "mon_thu_work")
>>> P = get_matrix(period, regime, 8, split="train_2024")    # 123 x 124, rows sum to 1, no NaN
>>> K = get_delay_kernel(period, regime, 8, split="train_2024")
>>> arrive_next_hour = P * K["p_next_hour"]                  # share of origin-i rentals reaching j at hour 9
>>> mu_out = get_outside_inflow(period, regime, 8)["outside_inflow_per_hr"]   # 123 stations
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

OUTSIDE_ID = "區外"
SPLITS = ("train_2024", "full_2024_2025")
DEFAULT_SPLIT = "full_2024_2025"
PERIODS = ("學期", "假期")
DAY_REGIMES = ("mon_thu_work", "fri_work", "sat_off", "sun_holiday")
N_HOURS = 24

DATA_DIR = Path("data/processed/youbike_transition")
DEFAULT_FILES = {
    "transition_probs": DATA_DIR / "transition_probs.parquet",
    "od_travel_time": DATA_DIR / "od_travel_time.parquet",
    "outside_inflow_rates": DATA_DIR / "outside_inflow_rates.parquet",
    "rent_rates": DATA_DIR / "rent_rates.parquet",
}
CALENDAR_FILES = (Path("data/processed/calendar_2024.csv"), Path("data/processed/calendar_2025.csv"))

# Old API used day_of_week 1-7. It cannot see holidays, so it is mapped by weekday name only.
_LEGACY_DAY_OF_WEEK = {1: "mon_thu_work", 2: "mon_thu_work", 3: "mon_thu_work", 4: "mon_thu_work",
                       5: "fri_work", 6: "sat_off", 7: "sun_holiday"}

_cache = {}


def _find_project_root(start=None):
    start = Path.cwd() if start is None else Path(start)
    for candidate in (start.resolve(), *start.resolve().parents):
        if (candidate / "AGENTS.md").is_file() and (candidate / "templates").is_dir():
            return candidate
    raise FileNotFoundError("Run inside the project containing AGENTS.md and templates/.")


def _resolve(key, path):
    if path is None:
        path = _find_project_root() / DEFAULT_FILES[key]
    return Path(path).resolve()


def _codes(period, day_regime, hour, split):
    """Validate one time cell and return its integer positions (split, period, regime, hour)."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if period not in PERIODS:
        raise ValueError(f"period must be one of {PERIODS}")
    if isinstance(day_regime, (int, np.integer)) and not isinstance(day_regime, bool):
        if int(day_regime) not in _LEGACY_DAY_OF_WEEK:
            raise ValueError("day_of_week must be 1-7")
        warnings.warn("day_of_week (1-7) is deprecated; pass a day_regime such as 'mon_thu_work'. "
                      "The integer is mapped by weekday name only and ignores holidays; "
                      "use day_regime_of(date) for real dates.", DeprecationWarning, stacklevel=3)
        day_regime = _LEGACY_DAY_OF_WEEK[int(day_regime)]
    if day_regime not in DAY_REGIMES:
        raise ValueError(f"day_regime must be one of {DAY_REGIMES}")
    if not 0 <= int(hour) <= 23:
        raise ValueError("hour must be 0-23")
    return SPLITS.index(split), PERIODS.index(period), DAY_REGIMES.index(day_regime), int(hour)


def _load_dense(key, path, station_columns, value_columns):
    """Load a long table once and store its value columns as dense arrays
    indexed by (split, period, day_regime, hour, *stations)."""
    path = _resolve(key, path)
    if path in _cache:
        return _cache[path]
    df = pd.read_parquet(path, engine="pyarrow")
    stations = sorted(df[station_columns[0]].astype(str).unique())
    axes = [stations if col != "dest_id" or len(station_columns) == 1 else stations + [OUTSIDE_ID]
            for col in station_columns]
    if len(station_columns) == 2:
        assert set(df["dest_id"].astype(str)) == set(axes[1]), f"{path.name}: unexpected dest_id values"
    codes = [pd.Categorical(df["split"].astype(str), categories=SPLITS).codes,
             pd.Categorical(df["period"].astype(str), categories=PERIODS).codes,
             pd.Categorical(df["day_regime"].astype(str), categories=DAY_REGIMES).codes,
             df["hour"].to_numpy()]
    codes += [pd.Categorical(df[col].astype(str), categories=axis).codes
              for col, axis in zip(station_columns, axes)]
    if any((c < 0).any() for c in codes):
        raise ValueError(f"{path.name}: key values outside the expected grid")
    shape = (len(SPLITS), len(PERIODS), len(DAY_REGIMES), N_HOURS) + tuple(len(a) for a in axes)
    flat = np.ravel_multi_index(tuple(np.asarray(c, dtype=np.int64) for c in codes), shape)
    if len(df) != int(np.prod(shape)) or len(np.unique(flat)) != len(df):
        raise ValueError(f"{path.name}: the table does not cover the grid exactly once")
    arrays = {}
    for col in value_columns:
        values = df[col].to_numpy()
        arr = np.empty(int(np.prod(shape)), dtype=values.dtype)
        arr[flat] = values
        arrays[col] = arr.reshape(shape)
    entry = {"axes": axes, "arrays": arrays}
    _cache[path] = entry
    return entry


def get_matrix(period, day_regime, hour, split=DEFAULT_SPLIT, value="prob", path=None, fallback=None):
    """Return the transition matrix for one (split, period, day_regime, hour).

    Parameters
    ----------
    period : "學期" or "假期"
    day_regime : "mon_thu_work", "fri_work", "sat_off" or "sun_holiday".
        An integer 1-7 (old day_of_week API) is still accepted with a DeprecationWarning.
    hour : int, rental hour 0-23
    split : "full_2024_2025" (default) or "train_2024" (2024 data only, for 2025 out-of-sample tests)
    value : "prob" (default; smoothed probability), "n_trips" (raw trips origin -> dest),
        "row_total" (raw rentals at the origin, repeated across columns) or
        "prior_weight" (M / (row_total + M), share of the smoothed row taken from the prior).
    path : optional path to transition_probs.parquet
    fallback : ignored; kept so old calls do not fail (rows no longer need a fallback).

    Returns
    -------
    pandas.DataFrame, index = origin_id (123 in-field stations), columns = dest_id
    (123 stations + "區外"). For value="prob": no NaN, all entries >= 0, every row sums to 1.

    Example
    -------
    >>> P = get_matrix("學期", "mon_thu_work", 8, split="train_2024")
    >>> P.shape, float(P.sum(axis=1).max())
    ((123, 124), 1.0)
    """
    if fallback is not None:
        warnings.warn("fallback is no longer used: every row is smoothed and complete.",
                      DeprecationWarning, stacklevel=2)
    allowed = ("prob", "n_trips", "row_total", "prior_weight")
    if value not in allowed:
        raise ValueError(f"value must be one of {allowed}")
    cell = _codes(period, day_regime, hour, split)
    data = _load_dense("transition_probs", path, ["origin_id", "dest_id"], allowed)
    frame = pd.DataFrame(data["arrays"][value][cell].copy(), index=data["axes"][0], columns=data["axes"][1])
    frame.index.name, frame.columns.name = "origin_id", "dest_id"
    return frame


def get_delay_kernel(period, day_regime, hour, split=DEFAULT_SPLIT, path=None):
    """Return the arrival-hour (2-tap) delay kernel for rentals in one rental hour.

    Rentals are recorded at the start of the hour. Assuming departures are uniform within the
    hour, a ride of tau minutes arrives in the same hour with probability max(0, 1 - tau/60)
    and in the next hour with probability min(1, tau/60) (for tau < 60). Each entry is that
    probability averaged over the observed rides (or a pooled / distance-model fallback; see
    `dur_source` in od_travel_time.parquet). Rides of 2+ hours go to p_ge2_hour.

    Returns
    -------
    dict with DataFrames "p_same_hour", "p_next_hour", "p_ge2_hour"
    (index = origin_id, columns = dest_id, same shape as get_matrix); the three sum to 1.

    Example
    -------
    >>> K = get_delay_kernel("學期", "mon_thu_work", 8)
    >>> P = get_matrix("學期", "mon_thu_work", 8)
    >>> arrivals_same_hour = (P * K["p_same_hour"]).T @ rentals   # rentals: Series by origin_id
    """
    cols = ("p_same_hour", "p_next_hour", "p_ge2_hour")
    cell = _codes(period, day_regime, hour, split)
    data = _load_dense("od_travel_time", path, ["origin_id", "dest_id"],
                       cols + ("median_dur_min", "mean_dur_min"))
    out = {}
    for col in cols:
        frame = pd.DataFrame(data["arrays"][col][cell].astype(np.float64), index=data["axes"][0],
                             columns=data["axes"][1])
        frame.index.name, frame.columns.name = "origin_id", "dest_id"
        out[col] = frame
    return out


def get_travel_time(period, day_regime, hour, split=DEFAULT_SPLIT, value="median_dur_min", path=None):
    """Return ride minutes for every (origin, dest) in one cell as a 123 x 124 DataFrame.

    value : "median_dur_min" (default) or "mean_dur_min" (5% trimmed mean).
    """
    if value not in ("median_dur_min", "mean_dur_min"):
        raise ValueError("value must be 'median_dur_min' or 'mean_dur_min'")
    cell = _codes(period, day_regime, hour, split)
    data = _load_dense("od_travel_time", path, ["origin_id", "dest_id"],
                       ("p_same_hour", "p_next_hour", "p_ge2_hour", "median_dur_min", "mean_dur_min"))
    frame = pd.DataFrame(data["arrays"][value][cell].astype(np.float64), index=data["axes"][0],
                         columns=data["axes"][1])
    frame.index.name, frame.columns.name = "origin_id", "dest_id"
    return frame


def _station_table(key, path, period, day_regime, hour, split, station_col):
    si, pi, ri, h = _codes(period, day_regime, hour, split)
    path = _resolve(key, path)
    if path not in _cache:
        _cache[path] = pd.read_parquet(path, engine="pyarrow")
    df = _cache[path]
    rows = df[(df["split"] == SPLITS[si]) & (df["period"] == PERIODS[pi])
              & (df["day_regime"] == DAY_REGIMES[ri]) & (df["hour"] == h)]
    return rows.drop(columns=["split", "period", "day_regime", "hour"]).set_index(station_col).sort_index()


def get_outside_inflow(period, day_regime, hour, split=DEFAULT_SPLIT, path=None):
    """Return exogenous returns from outside the study area for one (split, period, day_regime, hour).

    Here hour is the RETURN hour (when the bike arrives at dest_id), and the date's day_regime is
    taken from the return date.

    Returns
    -------
    pandas.DataFrame, one row per in-field station (index = dest_id, 123 rows), columns:
      n_outside_trips        returns from outside in this cell (whole split)
      n_return_total         all returns at the station in this cell
      n_regime_hours         station-hours in the cell (days of this type after the station opened)
      outside_inflow_per_hr  mu_out = n_outside_trips / n_regime_hours (imputed when hours = 0)
      outside_share          n_outside_trips / n_return_total (imputed when there are no returns)
      median_dur_min         median ride minutes of these inbound rides
      rate_source, share_source, dur_source   how each value was obtained

    Example
    -------
    >>> mu = get_outside_inflow("學期", "mon_thu_work", 9)["outside_inflow_per_hr"]
    """
    return _station_table("outside_inflow_rates", path, period, day_regime, hour, split, "dest_id")


def get_rent_rates(period, day_regime, hour, split=DEFAULT_SPLIT, path=None):
    """Return mean rentals per hour at each origin (index = origin_id, 123 rows).

    Column `mean_rentals_per_day` is the mean number of rentals in this hour per day of this
    type (= rentals per hour). `rate_source` shows whether it was observed or imputed.
    """
    return _station_table("rent_rates", path, period, day_regime, hour, split, "origin_id")


def day_regime_of(date, calendar_paths=None):
    """Return (period, day_regime) for a date "YYYY-MM-DD" using the project calendars.

    Rules (the same as the notebook):
      mon_thu_work  workday (weekday = 1) Monday-Thursday; also make-up workdays on Saturday
      fri_work      workday Friday
      sat_off       Saturday that is not a make-up workday
      sun_holiday   Sunday, national holiday or typhoon day off on Monday-Friday
    period is "學期" when calendar semester = 1, otherwise "假期".
    """
    root = None
    if calendar_paths is None:
        root = _find_project_root()
        calendar_paths = [root / p for p in CALENDAR_FILES]
    key = ("calendar",) + tuple(str(Path(p).resolve()) for p in calendar_paths)
    if key not in _cache:
        cal = pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in calendar_paths])
        _cache[key] = cal.set_index("date")
    cal = _cache[key]
    date = str(pd.Timestamp(date).date())
    if date not in cal.index:
        raise KeyError(f"{date} is not in the calendar files")
    row = cal.loc[date]
    dow, workday = int(row["day_of_week"]), int(row["weekday"])
    if workday == 1:
        regime = "fri_work" if dow == 5 else "mon_thu_work"
    elif dow == 6:
        regime = "sat_off"
    else:
        regime = "sun_holiday"
    return ("學期" if row["semester"] == "1" else "假期"), regime
