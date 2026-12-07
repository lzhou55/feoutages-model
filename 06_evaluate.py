"""Step 6: scorecard - the model against the simple rules a model has to beat (Quiring's benchmarks).

Every method gets the same budget in every county: about 3 false warnings a year, and no more hours under warning
than the model uses on average. Each county has its own warning line, and each year's line is chosen from the other
years only (see scorecard.py).
  Forecast gust rule   warn when the strongest gust in the HRRR forecast passes a line
  Gusts right now      weather persistence: the strongest gust of the last 6 hours
  Outages right now    outage persistence: customers out now, relative to the county's severe line
  Long-term average    climatology: how often this county has started a severe episode in this month (other years)
Also reported: lead time, stormy-weather episodes only, results by year and county, and statewide major events.
Run:  python 06_evaluate.py        -> prints the tables and writes <state>_results.json
"""
import json
import numpy as np, pandas as pd
from fe import FALSE_PER_COUNTY_YEAR as BUDGET, HOURS, RECIPE, YEARS, path
MODEL = RECIPE["name"]
from scorecard import LEAD, STACK, Panel, bootstrap, county_lines, hours, onsets

MAJOR_EVENT = 50_000           # customers out statewide at once (the US DOE's major-incident reporting threshold)
CURVE = [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5]

t = pd.read_parquet(path("table.parquet"))
pred = pd.read_parquet(path("predictions.parquet"))
assert (pred.time_utc.values == t.time_utc.values).all() and (pred.fips.values == t.fips.values).all()
t["score"] = pred.score.values
panel = Panel(t)
n_county, n_year, n_ep = len(panel.fips), len(YEARS), len(panel.on)
row_of_start = np.searchsorted(panel.h, panel.on)                       # table row where each episode starts

# Long-term average: share of hours in this county and month that started an episode, from the OTHER years
start = np.zeros(len(t)); start[row_of_start] = 1
month, climatology = t.time_utc.dt.month, np.zeros(len(t))
for y in YEARS:
    rate = pd.Series(start[t.year != y]).groupby([t.fips[t.year != y].values, month[t.year != y].values]).mean()
    rows = (t.year == y).values
    climatology[rows] = rate.reindex(list(zip(t.fips[rows], month[rows]))).fillna(0).values
methods = {MODEL: t.score.values, "Forecast gust rule": t.h_gust_max.values, "Gusts right now": t.p_gust_max6.values,
           "Outages right now": (t.sust_pct / t.line_pct).values, "Long-term average": climatology}

# Stormy episodes: around the start, the HRRR analysis showed strong gusts, a thunderstorm, heavy rain or snow
r = np.minimum(row_of_start + 4, len(t) - 1)                            # 4 h later, so the look-back covers the start
stormy = ((t.p_gust_max6.values[r] >= 15) | (t.p_refl_max6.values[r] >= 45) | (t.p_rain24.values[r] >= 25)
          | (t.p_snow72.values[r] >= 5)) & (t.fips.values[r] == panel.on_fips)

results, detail, max_hours = [], {}, np.inf
for name, score in methods.items():
    lines = county_lines(t, score, CURVE, YEARS, max_hours)
    test = lambda budget, min_lead=1: panel.score(panel.prep(score - lines[budget], min_lead), 0.0)
    caught, false, hrs = test(BUDGET)
    if name == MODEL:
        max_hours = 1.05 * hrs / n_county
    detail[name] = (caught, false, lines[BUDGET])
    results.append({
        "method": name, "caught": int(caught.sum()), "caught_pct": round(100 * caught.mean(), 1),
        "false_warnings": len(false), "false_per_county_year": round(len(false) / n_county / n_year, 1),
        "warnings_right_pct": round(100 * caught.sum() / max(caught.sum() + len(false), 1)),
        "hours_under_warning": hrs, "pct_of_hours": round(100 * hrs / panel.elig.sum(), 2),
        "caught_6h_ahead": int(test(BUDGET, 6)[0].sum()), "caught_24h_ahead": int(test(BUDGET, 24)[0].sum()),
        "stormy_caught": int(caught[stormy].sum()), "stormy_caught_pct": round(100 * caught[stormy].mean(), 1),
        "curve": [int(test(b)[0].sum()) for b in CURVE]})
table = pd.DataFrame(results).set_index("method")
print(f"{n_ep:,} severe episodes in {n_county} counties, {YEARS[0]}-{YEARS[-1]} ({n_ep / n_county / n_year:.1f} per county per year); "
      f"{stormy.sum():,} ({stormy.mean():.0%}) began in stormy weather\n")
print(table.drop(columns="curve").T.to_string())

(mc, mf, ml), (gc, gf, gl) = detail[MODEL], detail["Forecast gust rule"]
ci, ci_false, p_better = bootstrap(panel, mc, mf, gc, gf)
print(f"\n{MODEL} vs forecast gust rule: {mc.sum() - gc.sum():+d} episodes caught "
      f"(95% range {ci[0]:+.0f} to {ci[1]:+.0f}; model ahead in {p_better:.0%} of resampled histories), "
      f"{len(mf) - len(gf):+d} false warnings (95% range {ci_false[0]:+.0f} to {ci_false[1]:+.0f})")

year_of = lambda stacked: HOURS.year.values[stacked % STACK]
by_year = pd.DataFrame({"episodes": pd.Series(panel.on_year).value_counts().sort_index(),
                        "model_caught": pd.Series(panel.on_year[mc]).value_counts(), "gust_caught": pd.Series(panel.on_year[gc]).value_counts(),
                        "model_false": pd.Series(year_of(mf)).value_counts(), "gust_false": pd.Series(year_of(gf)).value_counts()}).fillna(0).astype(int)
fips_of = lambda stacked: panel.fips[stacked // STACK]
info = t.groupby("fips").agg(county=("county", "first"), customers=("customers", "first"), line_pct=("line_pct", "first"))
by_county = info.assign(
    severe_line_customers=(info.line_pct / 100 * info.customers).round().astype(int),
    episodes=pd.Series(panel.on_fips).value_counts(), stormy=pd.Series(panel.on_fips[stormy]).value_counts(),
    model_caught=pd.Series(panel.on_fips[mc]).value_counts(), gust_caught=pd.Series(panel.on_fips[gc]).value_counts(),
    model_false=pd.Series(fips_of(mf)).value_counts(), gust_false=pd.Series(fips_of(gf)).value_counts()).fillna(0)
by_county = by_county.astype({c: int for c in by_county.columns if c not in ("county", "line_pct")}).round({"line_pct": 3})
print("\nBy year:\n", by_year.to_string(), "\n\nBy county:\n", by_county.to_string(index=False))

# Statewide major events: was any county (or 3+) under warning in the 48 hours before the event began?
out = (t.sust_pct / 100 * t.customers).fillna(0).groupby(t.time_utc).sum()
big = hours(onsets(out, MAJOR_EVENT))
major = {"events": len(big)}
for name in (MODEL, "Forecast gust rule"):
    warn = panel.elig & (np.nan_to_num(methods[name] - detail[name][2], nan=-np.inf) >= 0)
    hour, county = panel.h[warn] % STACK, panel.h[warn] // STACK
    warned = [len(np.unique(county[(hour >= b - LEAD) & (hour < b)])) for b in big]
    major[name] = {"warned": int(np.sum(np.array(warned) >= 1)), "warned_3_counties": int(np.sum(np.array(warned) >= 3))}
print(f"\nStatewide major events (>= {MAJOR_EVENT:,} customers out at once): {major}")

json.dump({"episodes": n_ep, "stormy": int(stormy.sum()), "counties": n_county, "budget": BUDGET, "curve_budgets": CURVE,
           "results": table.reset_index().to_dict("records"),
           "vs_gust": {"diff": int(mc.sum() - gc.sum()), "low": float(ci[0]), "high": float(ci[1]), "p_better": p_better,
                       "false_diff": len(mf) - len(gf), "false_low": float(ci_false[0]), "false_high": float(ci_false[1])},
           "by_year": by_year.rename_axis("year").reset_index().to_dict("records"),
           "by_county": by_county.to_dict("records"), "major_events": major},
          open(path("results.json"), "w"), indent=1, default=int)
