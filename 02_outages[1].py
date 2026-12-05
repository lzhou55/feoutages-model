"""Step 2: clean hourly outage table for every county in the state, from EAGLE-I's 15-minute counts.

Rules
  - A county with no row while EAGLE-I was recording had 0 customers out. EAGLE-I not recording at all, or a blank
    value, is UNKNOWN - never zero.
  - Data checks (set to unknown): a single reading >= 0.5% of customers that is 5x both neighbours (glitch);
    the exact same count (>= 0.1% of customers) for 12+ hours (frozen feed); more customers out than the county has.
  - SUSTAINED = out continuously for 2+ hours (2-hour rolling minimum). Short equipment trips drop out.
Input : eaglei_fe_states_<year>.zip (step 1)        Output: <state>_outages.csv.gz
"""
import numpy as np, pandas as pd
from fe import STATES, ST, YEARS, path

slots = pd.date_range(f"{YEARS[0]}-01-01", f"{YEARS[-1]}-12-31 23:45", freq="15min")
frames, recording = [], set()
for y in YEARS:
    d = pd.read_csv(f"eaglei_fe_states_{y}.zip", dtype={"fips_code": str}).rename(columns={"sum": "customers_out"})
    d["t"] = pd.to_datetime(d.run_start_time).dt.round("15min")           # a few timestamps are off the 15-min grid
    recording |= set(d.t)                                                 # any FE-state county reported in this slot
    frames.append(d[d.fips_code.str.zfill(5).str.startswith(STATES[ST])])
    print(y, "read", flush=True)
d = pd.concat(frames)
d["fips"] = d.fips_code.astype(int)
customers = d.groupby("fips").total_customers.max()                       # only the 2024 file has this column
recording = slots.isin(list(recording))

tables, checks = [], []
for fips, g in d.groupby("fips"):
    C = customers[fips]
    s = g.groupby("t").customers_out.max()
    x = s.reindex(slots)
    x[~slots.isin(s.index)] = 0
    x[~recording] = np.nan
    before, after = x.shift(1), x.shift(-1)
    spike = (x >= 0.005 * C) & (x > 5 * before) & (x > 5 * after)
    stuck = (x >= 0.001 * C) & (x.groupby((x != before).cumsum()).transform("size") >= 48)
    over = x > C
    checks.append((fips, g.county.iloc[0], int(C), int(x.isna().sum()), int(spike.sum()), int(stuck.sum()), int(over.sum())))
    x[spike | stuck | over] = np.nan
    tables.append(pd.DataFrame({"fips": fips, "county": g.county.iloc[0], "customers": C,
                                "cust_out": x.resample("h").max(),
                                "sust_pct": x.rolling(8, min_periods=6).min().resample("h").max() / C * 100}))
out = pd.concat(tables).rename_axis("time_utc")
out.round(5).to_csv(path("outages.csv.gz"))
print(pd.DataFrame(checks, columns=["fips", "county", "customers", "unknown slots", "spikes", "stuck", "over"]).to_string(index=False))
print(f"{len(out):,} county-hours, {int(out.sust_pct.isna().sum()):,} unknown")
