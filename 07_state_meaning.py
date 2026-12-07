"""Step 7: the statewide outlook - what the sum of every county's predicted peak has meant.

Each hour, every county's unseen-year score is turned back into a predicted 48-h peak (customers), and the counties are
added up (Quiring's roll-up). Those sums are banded like the county scores, and each band records how often the WHOLE
state then reached its severe line within 48 hours, and how many customers were out at the peak.
  severe line  max(10,000 customers, the statewide 90th percentile of 48-h peaks), rounded to the nearest 1,000
Run:  python 07_state_meaning.py     -> <state>_state_meaning.json   (live.py reads it)
"""
import json
import numpy as np, pandas as pd
from fe import path

t = pd.read_parquet(path("table.parquet"), columns=["time_utc", "fips", "sust_pct", "line_pct", "customers"])
t["score"] = pd.read_parquet(path("predictions.parquet")).score.values
t["out"] = t.sust_pct / 100 * t.customers
t["pred"] = (np.exp(t.score) * (t.line_pct + 0.01) - 0.01).clip(lower=0) / 100 * t.customers
g = t.groupby("time_utc")
s = pd.DataFrame({"out": g.out.sum(min_count=1), "pred": g.pred.sum(min_count=1), "scored": g.score.count(),
                  "known": g.sust_pct.count()})
n = t.fips.nunique()
s["peak48"] = s.out[::-1].rolling(48, min_periods=40).max()[::-1].shift(-1)
s.loc[s.known < 0.95 * n, ["out", "peak48"]] = np.nan                       # too many counties unknown to add up
line = max(10_000, round(float(s.peak48.quantile(0.9)), -3))
e = s[(s.scored >= 0.9 * n) & s.peak48.notna() & (s.out < line)].copy()     # hours when a new statewide event could start
e["score"] = np.log1p(e.pred)
band = pd.cut(e.score.rank(pct=True), [0, .5, .8, .9, .95, .98, .99, .995, 1])
bands = [{"score_from": round(float(b.score.min()), 4), "chance_severe_48h_pct": round(float((b.peak48 >= line).mean() * 100), 1),
          "typical_peak_customers": int(b.peak48.median()), "peak_low_10pct": int(b.peak48.quantile(0.1)),
          "peak_high_90pct": int(b.peak48.quantile(0.9))} for _, b in e.groupby(band, observed=True)]
json.dump({"severe_customers": int(line),
           "note": f"Statewide roll-up: sum of every county's predicted 48-h peak (unseen-year scores 2019-2025). "
                   f"Severe = {int(line):,}+ customers out at once statewide.", "bands": bands},
          open(path("state_meaning.json"), "w"), indent=1)
print(f"severe line {line:,.0f}; statewide 90th percentile {s.peak48.quantile(0.9):,.0f}; {len(e):,} hours")
print(pd.DataFrame(bands).to_string(index=False))
