"""Shared code for the model inputs, used by BOTH training (03_get_hrrr.py, 04_build_table.py) and the live outlook
(live.py). Keeping one copy means the live model sees inputs computed exactly the way it was trained on.

  open_archive / summarize   HRRR grids -> one row per time per county (dynamical.org archives, CC BY 4.0)
  weather_inputs             one county's h_, tle_, a_, p_, doy_ inputs for a list of hours
  neighbour_inputs           nb_ (touching counties) and st_ (whole state) inputs
"""
import time, warnings
import numpy as np, pandas as pd, icechunk, shapely, xarray as xr
from fe import counties

warnings.filterwarnings("ignore", message=".*All-NaN|Mean of empty")   # forecasts that end early have empty hours
BUCKET = "https://dynamical-noaa-hrrr.s3.us-west-2.amazonaws.com/"
FORECAST, ANALYSIS = "noaa-hrrr-forecast-48-hour/v0.1.0.icechunk", "noaa-hrrr-analysis/v0.2.0.icechunk"
GUST, U10, V10, U80, V80 = "wind_gust_surface", "wind_u_10m", "wind_v_10m", "wind_u_80m", "wind_v_80m"
RAIN, REFL, SNOW = "precipitation_surface", "composite_reflectivity", "snowfall_surface"
TEMP, DEW, MSLP = "temperature_2m", "dew_point_temperature_2m", "pressure_reduced_to_mean_sea_level"
FC_VARS = [GUST, U10, V10, U80, V80, RAIN, REFL, SNOW, TEMP, DEW, MSLP]
FC = ["gust_max", "gust_mean", "gust_share17", "wind_max", "wind80_max", "dir_u", "dir_v", "rain_max", "rain_mean",
      "refl_max", "refl_share40", "snow_mean", "temp_mean", "dew_mean", "mslp_mean"]
V = {name: i for i, name in enumerate(FC)}
ANL = {"gust": ([GUST], ["gust_max"]), "rain": ([RAIN], ["rain_mean"]), "refl": ([REFL], ["refl_max"]),
       "snow": ([SNOW], ["snow_mean"]), "temp": ([TEMP], ["temp_mean"]), "dew": ([DEW], ["dew_mean"]), "mslp": ([MSLP], ["mslp_mean"])}
RUN_DELAY, ANL_DELAY = 2, 1  # hours before a forecast run / an analysis hour is published


def open_archive(name):
    """-> (dataset cropped to the state's box, {county: mask of grid cells inside it})"""
    ds = xr.open_zarr(icechunk.Repository.open(icechunk.http_storage(BUCKET + name)).readonly_session("main").store, chunks=None)
    shapes = counties(); w, s, e, n = shapely.union_all(list(shapes.values())).bounds
    lat, lon = ds.latitude.values, ds.longitude.values
    yy, xx = np.where((lat > s - 0.1) & (lat < n + 0.1) & (lon > w - 0.1) & (lon < e + 0.1))
    box = ds.isel(y=slice(yy.min(), yy.max() + 1), x=slice(xx.min(), xx.max() + 1))
    return box, {f: shapely.contains_xy(g, box.longitude.values, box.latitude.values) for f, g in shapes.items()}


def load(get, what):
    """Fetch arrays with retries (the archive occasionally drops a connection)."""
    for attempt in range(6):
        try:
            return get()
        except Exception as err:
            print("retry", what, str(err)[:80], flush=True); time.sleep(10 * (attempt + 1))
    raise SystemExit(f"gave up on {what}")


def summarize(a, masks, wanted):
    """a: {variable: array[time, y, x]} -> one row per time per county. `wanted` picks the summary columns."""
    w10 = np.hypot(a[U10], a[V10]) if U10 in a else None
    rows = []
    for fips, m in masks.items():
        cell = lambda v: a[v][:, m]
        cols = {
            "gust_max": lambda: cell(GUST).max(1), "gust_mean": lambda: cell(GUST).mean(1),
            "gust_share17": lambda: (cell(GUST) > 17).mean(1),                      # share of the county gusting > 38 mph
            "wind_max": lambda: w10[:, m].max(1), "wind80_max": lambda: np.hypot(cell(U80), cell(V80)).max(1),
            "dir_u": lambda: cell(U10).mean(1), "dir_v": lambda: cell(V10).mean(1),   # mean wind vector (grid-relative)
            "rain_max": lambda: cell(RAIN).max(1) * 3600, "rain_mean": lambda: cell(RAIN).mean(1) * 3600,   # mm per hour
            "refl_max": lambda: cell(REFL).max(1), "refl_share40": lambda: (cell(REFL) >= 40).mean(1),
            "snow_mean": lambda: cell(SNOW).mean(1) * 360000,                       # cm per hour
            "temp_mean": lambda: cell(TEMP).mean(1), "dew_mean": lambda: cell(DEW).mean(1),
            "mslp_mean": lambda: cell(MSLP).mean(1) / 100,                          # hPa
        }
        d = pd.DataFrame({c: cols[c]() for c in wanted}).astype("float32"); d["fips"] = fips
        rows.append(d)
    return rows


def forecast_run(fc, masks, init):
    """One forecast run -> rows (fips, lead, init_time, FC columns)."""
    a = load(lambda: {v: fc[v].sel(init_time=init).values for v in FC_VARS}, init)
    rows = summarize(a, masks, FC)
    for d in rows:
        d["lead"], d["init_time"] = np.arange(len(d)), init
    return pd.concat(rows)


def ahead(s, how, n):
    """Summary of a series over the next n hours (t+1 .. t+n)."""
    return getattr(s[::-1].rolling(n, min_periods=1), how)()[::-1].shift(-1)


def hours_since(flag, cap):
    i = np.arange(len(flag)); last = pd.Series(np.where(flag, i, np.nan)).ffill().values
    return np.minimum(np.nan_to_num(i - last, nan=cap), cap)


def forecast_summary(cube, run, age, full):
    """What forecast `run` says about the hours still ahead. run / age (hours since the run started) are per-hour arrays.
    full=False returns only the four numbers that are averaged across runs."""
    names = ["gust_max", "gustmean_max", "share17_max", "refl40_max"] + ([
        "refl_max", "wind_max", "wind80_max", "gust3h_max", "hrs_gust17", "hrs_gust20", "rain_sum", "rain_max",
        "wetsnow_sum", "mslp_min", "temp_max", "temp_min", "dew_max", "dir_sin", "dir_cos", "window_h"] if full else [])
    R = {n: np.full(len(run), np.nan, np.float32) for n in names}
    usable = (run >= 0) & (age >= RUN_DELAY) & (age <= 40)
    with np.errstate(all="ignore"):
        for a in np.unique(age[usable]):
            s = usable & (age == a)
            w = cube[run[s], a + 1:]                                   # lead hours after "now"
            g = w[:, :, V["gust_max"]]
            col = lambda v: w[:, :, V[v]]
            R["gust_max"][s], R["gustmean_max"][s] = np.nanmax(g, 1), np.nanmax(col("gust_mean"), 1)
            R["share17_max"][s], R["refl40_max"][s] = np.nanmax(col("gust_share17"), 1), np.nanmax(col("refl_share40"), 1)
            if not full:
                continue
            T, snow = col("temp_mean"), col("snow_mean")
            R["refl_max"][s], R["wind_max"][s] = np.nanmax(col("refl_max"), 1), np.nanmax(col("wind_max"), 1)
            R["wind80_max"][s] = np.nanmax(col("wind80_max"), 1)
            R["gust3h_max"][s] = np.nanmax((g[:, :-2] + g[:, 1:-1] + g[:, 2:]) / 3, 1)       # strongest 3-hour stretch
            R["hrs_gust17"][s], R["hrs_gust20"][s] = np.nansum(g > 17, 1), np.nansum(g > 20, 1)   # time above 38 / 45 mph
            R["rain_sum"][s], R["rain_max"][s] = np.nansum(col("rain_mean"), 1), np.nanmax(col("rain_max"), 1)
            R["wetsnow_sum"][s] = np.nansum(np.where((T > -2) & (T < 1.5), snow, 0), 1)       # heavy wet snow loads branches
            R["mslp_min"][s], R["dew_max"][s] = np.nanmin(col("mslp_mean"), 1), np.nanmax(col("dew_mean"), 1)
            R["temp_max"][s], R["temp_min"][s] = np.nanmax(T, 1), np.nanmin(T, 1)
            top = np.nan_to_num(g, nan=-1).argmax(1); i = np.arange(len(top))                 # wind direction at peak gust
            angle = np.arctan2(w[i, top, V["dir_u"]], w[i, top, V["dir_v"]])
            R["dir_sin"][s], R["dir_cos"][s] = np.sin(angle), np.cos(angle)
            R["window_h"][s] = np.isfinite(g).sum(1)                                          # hours the run still covers
    return R


def weather_inputs(g, a, hours, back_days=35, fill_last=0):
    """One county. g: its forecast rows (init_time, lead, FC columns); a: its analysis rows indexed by time_utc.
    -> DataFrame indexed by `hours` with every h_, tle_, a_, p_ and doy_ input.
    back_days: analysis history loaded before the first hour; fill_last: live only - carry the newest analysis hour
    forward this many hours when the archive has not published the latest hours yet."""
    df = pd.DataFrame(index=hours)
    inits = np.sort(g.init_time.unique())
    cube = np.full((len(inits), 49, len(FC)), np.nan, np.float32)                 # run x lead hour x variable
    cube[np.searchsorted(inits, g.init_time.values), g.lead.values] = g[FC].values
    newest = np.searchsorted(inits, (hours - pd.Timedelta(hours=RUN_DELAY)).values, side="right") - 1
    runs = []
    for back in range(4):
        run = newest - back
        age = ((hours.values - inits[np.maximum(run, 0)]) / np.timedelta64(1, "h")).astype(int)
        runs.append(forecast_summary(cube, run, age, full=(back == 0)))
    for name, values in runs[0].items():
        df["h_" + name] = values
    with np.errstate(all="ignore"):
        for name in ("gust_max", "gustmean_max", "share17_max", "refl40_max"):
            df[f"tle_{name}"] = np.nanmean([r[name] for r in runs], 0)
    # ---- weather now and in the past ---------------------------------------------------------------------
    a = a.sort_index().shift(ANL_DELAY, freq="h")
    a = a.reindex(pd.date_range(hours[0] - pd.Timedelta(days=back_days), hours[-1], freq="h"))
    if fill_last:
        a = a.ffill(limit=fill_last)
    roll = lambda c, n, how: getattr(a[c].rolling(n, min_periods=1), how)()
    past = pd.DataFrame({
        "a_temp": a.temp_mean, "a_dew": a.dew_mean, "a_mslp": a.mslp_mean,
        "p_gust_max6": roll("gust_max", 6, "max"), "p_gust_max24": roll("gust_max", 24, "max"),
        "p_gust_max30d": roll("gust_max", 720, "max"),
        "p_rain24": roll("rain_mean", 24, "sum"), "p_rain72": roll("rain_mean", 72, "sum"),
        "p_rain7d": roll("rain_mean", 168, "sum"), "p_rain30d": roll("rain_mean", 720, "sum"),   # soggy ground
        "p_snow72": roll("snow_mean", 72, "sum"), "p_refl_max6": roll("refl_max", 6, "max"),
        "p_hrs_since_rain": hours_since((a.rain_mean > 0.2).values, 720),
        "p_hrs_since_gust20": hours_since((a.gust_max >= 20).values, 2160),       # a recent storm already took the weak trees
    }, index=a.index)
    df = df.join(past)
    df["h_mslp_drop"] = df.a_mslp - df.h_mslp_min
    doy = df.index.dayofyear
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    return df


def neighbour_inputs(t, shapes):
    """t: rows with time_utc, fips and h_ columns for every county -> t with nb_ and st_ columns added."""
    neighbours = {f: [g for g in shapes if g != f and shapes[f].touches(shapes[g])] for f in shapes}
    wide = {c: t.pivot(index="time_utc", columns="fips", values="h_" + c)
            for c in ("gust_max", "gustmean_max", "refl_max", "refl40_max", "rain_sum", "dew_max")}
    parts = []
    for fips in sorted(shapes):
        d = pd.DataFrame({f"nb_{c}": w[neighbours[fips]].max(axis=1) for c, w in wide.items()})
        d["nb_gust_mean"] = wide["gust_max"][neighbours[fips]].mean(axis=1)
        d["st_gust_mean"], d["st_gust20_share"] = wide["gust_max"].mean(axis=1), (wide["gust_max"] >= 20).mean(axis=1)
        parts.append(d.assign(fips=fips).reset_index())
    return t.merge(pd.concat(parts), on=["time_utc", "fips"])
