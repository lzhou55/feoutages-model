"""Step 3: NOAA HRRR weather, summarized over the 3-km grid cells inside each county.

HRRR = NOAA's High-Resolution Rapid Refresh model. Two public archives are read (dynamical.org, CC BY 4.0):
  forecast  48-hour runs started 00/06/12/18 UTC  -> <state>_hrrr_fc/<YYYY-MM>.parquet  (init x lead hour x county)
  analysis  what the weather actually was, hourly -> <state>_hrrr_anl.parquet           (hour x county)
Both exist live, so the model trains on exactly what it will see when it runs for real.
Runs before 2020-12-02 12 UTC stop at 36 h. Safe to re-run: finished forecast months are skipped.
Usage: python 03_get_hrrr.py [threads]
"""
import os, sys, time
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from fe import YEARS, path
from features import ANALYSIS, ANL, FORECAST, forecast_run, load, open_archive, summarize

THREADS = int(sys.argv[1]) if len(sys.argv) > 1 else 16
START, END = pd.Timestamp(f"{YEARS[0]}-01-01"), pd.Timestamp(f"{YEARS[-1] + 1}-01-01")


# ---- forecasts: one file per month ----------------------------------------------------------------------
fc, masks = open_archive(FORECAST)
print({f: int(m.sum()) for f, m in masks.items()}, flush=True)

one_run = lambda init: forecast_run(fc, masks, init)
os.makedirs(path("hrrr_fc"), exist_ok=True)
inits = pd.DatetimeIndex(fc.init_time.values)
inits = inits[(inits >= START - pd.Timedelta(days=3)) & (inits < END)]
only = os.environ.get("FE_ONLY_MONTH")                                    # e.g. 2020-08, for a quick check
for month, runs in pd.Series(inits, index=inits).groupby(inits.to_period("M")):
    out = f"{path('hrrr_fc')}/{month}.parquet"
    if os.path.exists(out) or (only and str(month) != only):
        continue
    t0 = time.time()
    with ThreadPoolExecutor(THREADS) as pool:
        pd.concat(pool.map(one_run, runs.values)).to_parquet(out)
    print(month, len(runs), "runs", f"{time.time() - t0:.0f}s", flush=True)

# ---- hourly analysis: 90-day blocks (the archive's own chunk length) ---------------------------------------
if not os.path.exists(path("hrrr_anl.parquet")) and not only:
    an, masks = open_archive(ANALYSIS)
    T = pd.DatetimeIndex(an.time.values)
    i0, i1 = T.searchsorted(START - pd.Timedelta(days=36)), T.searchsorted(END)      # 36 days back: 30-day rain totals
    blocks = [(max(i0, b * 2160), min(i1, (b + 1) * 2160)) for b in range(i0 // 2160, (i1 - 1) // 2160 + 1)]

    def one_block(job):
        (a, b), (variables, cols) = job
        arrays = load(lambda: {v: an[v].isel(time=slice(a, b)).values for v in variables}, (cols, a))
        rows = summarize(arrays, masks, cols)
        for d in rows:
            d["time_utc"] = T[a:b]
        return pd.concat(rows).set_index(["fips", "time_utc"])

    with ThreadPoolExecutor(8) as pool:
        parts = {g: list(pool.map(one_block, [(b, ANL[g]) for b in blocks])) for g in ANL}
    pd.concat([pd.concat(p) for p in parts.values()], axis=1).sort_index().reset_index().to_parquet(path("hrrr_anl.parquet"))
    print("analysis done", flush=True)
