"""Step 4: the training table - one row per county per hour, built ONLY from data that exists live at that hour.

Inputs to the model (every column the model may use starts with one of these prefixes)
  h_    newest 48-hour HRRR forecast already published (started >= 2 h ago), summarized over the hours still ahead
  tle_  the same summary averaged over the newest 4 forecasts ("time-lagged ensemble": do successive runs agree?)
  nb_   the forecast in adjacent counties, st_ across the whole state (storms often land one county over)
  a_    the weather right now, p_ over the past hours/days (HRRR hourly analysis, published 1 h late)
  doy_  time of year (leaves on the trees, storm season)
Target
  peak48  highest SUSTAINED % of customers out in the next 48 hours
  line    the county's severe line: top 10% of its 48-hour peaks, but never fewer than 1,000 customers
  y       log(peak48 / line)  -> 0 or more means SEVERE
Repair mode = already at/above the line, not rising over 6 h, and calm. Those hours describe old damage, not a new
storm, so they are left out of training and are never scored as warnings.
Inputs : <state>_outages.csv.gz, <state>_hrrr_fc/, <state>_hrrr_anl.parquet        Output: <state>_table.parquet
"""
import glob
import numpy as np, pandas as pd
from fe import HOURS, counties, path
from features import ahead, neighbour_inputs, weather_inputs

WINDOW = 48                  # hours ahead the peak is measured over
SEVERE_PCTL, MIN_CUSTOMERS = 90, 1000
CALM_PCTL = 93               # "calm" = gusts in the last 6 h below this percentile of all hours (NJ: about 13 m/s)

shapes = counties()
outages = pd.read_csv(path("outages.csv.gz"), parse_dates=["time_utc"]).set_index("time_utc")
anl = pd.read_parquet(path("hrrr_anl.parquet")).set_index("time_utc")
FILES = sorted(glob.glob(path("hrrr_fc") + "/*.parquet"))
calm_gust = float(np.nanpercentile(anl.gust_max, CALM_PCTL))


def forecasts():
    """Forecast rows a few counties at a time, so big states fit in memory."""
    ids = sorted(shapes)
    for i in range(0, len(ids), 12):
        fc = pd.concat(pd.read_parquet(p, filters=[("fips", "in", ids[i:i + 12])]) for p in FILES)
        yield from fc.groupby("fips")


tables = []
for fips, g in forecasts():
    df = weather_inputs(g, anl[anl.fips == fips].drop(columns="fips"), HOURS)   # same code as the live outlook
    # ---- outages: target, severe line, repair mode -----------------------------------------------------------
    o = outages[outages.fips == fips]
    customers = float(o.customers.iloc[0])
    df["sust_pct"] = o.sust_pct.reindex(HOURS)
    df["peak48"] = ahead(df.sust_pct, "max", WINDOW)
    steady = ~(df.sust_pct > df.sust_pct.shift(6)) & (df.p_gust_max6 < calm_gust)       # not rising, and calm
    line = df.sust_pct.quantile(0.99)
    for _ in range(2):                                 # the line and repair mode depend on each other: two passes settle it
        repair = (df.sust_pct >= line) & steady
        line = max(df.peak48[~repair].quantile(SEVERE_PCTL / 100), MIN_CUSTOMERS / customers * 100)
    df["repair"] = (df.sust_pct >= line) & steady
    df["line_pct"], df["log_line"], df["customers"] = line, np.log(line), customers
    df["y"] = np.log((df.peak48 + 0.01) / (line + 0.01))
    df["fips"], df["county"], df["year"] = fips, o.county.iloc[0], df.index.year
    tables.append(df)
    print(f"{o.county.iloc[0]:<12} severe line {line:.3f}% = {line / 100 * customers:,.0f} customers, "
          f"repair hours {int(df.repair.sum())}", flush=True)

t = pd.concat(tables).rename_axis("time_utc").reset_index()
t = neighbour_inputs(t, shapes).sort_values(["fips", "time_utc"]).reset_index(drop=True)
t["keep"] = ~t.repair & t.y.notna() & t.h_gust_max.notna()             # hours used for training and testing
t["eligible"] = t.keep & (t.sust_pct < t.line_pct)                     # hours when a NEW warning could be issued
small = [c for c in t.columns if t[c].dtype == "float64" and c not in ("sust_pct", "peak48", "y", "line_pct")]
t[small] = t[small].astype("float32")
t.to_parquet(path("table.parquet"))
print(f"{len(t):,} rows x {t.shape[1]} columns -> {path('table.parquet')}; calm gust = {calm_gust:.1f} m/s")
