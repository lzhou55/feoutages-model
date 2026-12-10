"""Step 5: train the model and test it honestly.

Model: gradient-boosted trees (LightGBM), ONE model for every county, predicting  y = log(48-hour peak / severe line).
  - fe.RECIPE can add other states' tables to the training rows (PA trains on PA + NJ). Only this state is tested.
  - Inputs: the weather columns from step 4, plus what is normal for the county (its usual peaks and how often it
    reaches the severe line), learned from the training years only.
  - Common-sense rule built in: more forecast wind, more of the county under strong gusts, stronger radar echoes or
    more wet snow can never LOWER the prediction ("monotone constraints"). This stops the model fitting noise.
  - The score is the average of 3 models that differ only in their random seed, so results don't hinge on one seed.
Testing: each year 2019-2025 is predicted by a model trained on the other six. Nothing from the tested year is used.
Run:  python 05_train.py                     -> <state>_predictions.parquet (every hour's unseen-year score),
                                                <state>_model.joblib, <state>_counties.csv, <state>_score_meaning.csv
      FE_HOLD_OUT_COUNTIES=3 python 05_train.py   -> extra test: every county is predicted by models that never saw it
"""
import os
import joblib, lightgbm as lgb
import pyarrow.compute as pc, pyarrow.parquet as pq
import numpy as np, pandas as pd
from fe import FALSE_PER_COUNTY_YEAR, RECIPE, ST, YEARS, path
from scorecard import Panel, county_lines

SEEDS = (0, 1, 2)
INPUT_PREFIXES = ("h_", "tle_", "nb_", "st_", "a_", "p_", "doy_")
MORE_IS_WORSE = ("h_gust", "h_share17", "h_wind", "h_hrs_gust", "h_refl", "h_wetsnow", "tle_", "nb_gust", "nb_refl", "st_gust")
NORMAL = ["c_p50", "c_p90", "c_p99", "c_rate"]          # what is normal for the county
HOLD_OUT = int(os.environ.get("FE_HOLD_OUT_COUNTIES", 0))

# ---- data: this state in full, pooled states at every 3rd hour only (those are the only rows training uses) ----
INPUTS = [c for c in pq.read_schema(path("table.parquet")).names if c.startswith(INPUT_PREFIXES)] + ["log_line"]
FEATURES = INPUTS + NORMAL
KEEP = ["time_utc", "fips", "year", "keep", "y", "peak48", "line_pct"]
LATER = ["eligible", "customers", "county", "sust_pct"]              # used for scoring, this state only


def three_hourly(st):
    tm = pq.read_table(f"{st}_table.parquet", columns=["time_utc"]).column(0)
    return pc.equal(pc.modulo(pc.hour(tm), 3), 0)


states = [ST] + list(RECIPE["pool"])
masks = {st: three_hourly(st) for st in RECIPE["pool"]}  # pooled states: every 3rd hour only (the rows training uses)
sizes = [pq.ParquetFile(f"{st}_table.parquet").metadata.num_rows if st == ST else int(pc.sum(masks[st]).as_py())
         for st in states]
N = sizes[0]                                             # rows 0..N-1 are this state; any rows after are pooled states
X = np.empty((sum(sizes), len(FEATURES)), np.float32)   # the 4 county normals are refilled per fit
frames, i = [], 0
for st, size in zip(states, sizes):                      # a few columns at a time, so big states fit in memory
    pick = (lambda tb: tb.filter(masks[st])) if st in masks else (lambda tb: tb)
    for a in range(0, len(INPUTS), 8):
        tb = pick(pq.read_table(f"{st}_table.parquet", columns=INPUTS[a:a + 8]))
        for j, c in enumerate(INPUTS[a:a + 8]):
            X[i:i + size, a + j] = tb.column(c).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        del tb
    frames.append(pick(pq.read_table(f"{st}_table.parquet", columns=KEEP + ([] if st in masks else LATER)))
                  .to_pandas(strings_to_categorical=True))
    i += size
home = frames[0]
t = pd.concat(frames, ignore_index=True) if len(frames) > 1 else home
del frames
monotone = [int(c.startswith(MORE_IS_WORSE)) for c in FEATURES]
every3rd = (t.time_utc.dt.hour % 3 == 0).values          # neighbouring hours are near-copies; a third is plenty to learn from
log_peak, severe = np.log(t.peak48 + 0.01), (t.peak48 >= t.line_pct).astype(float)
is_home = np.arange(len(t)) < N


def county_normals(rows):
    """Per county, from `rows` only: median / 90th / 99th percentile of the 48-h peak, and how often it is severe."""
    q = log_peak[rows].groupby(t.fips[rows]).quantile([0.5, 0.9, 0.99]).unstack()
    q.columns = NORMAL[:3]
    return q.assign(c_rate=severe[rows].groupby(t.fips[rows]).mean())


def fit_predict(train, test, history=None):
    """Train on `train` rows (boolean arrays); return the models, the county normals, and scores for `test` rows.
    `history` = rows the county normals come from (default: the training rows)."""
    normals = county_normals(t.keep.values & (train if history is None else history))
    X[:, -4:] = normals.reindex(t.fips).to_numpy(np.float32)
    rows = t.keep.values & train & every3rd
    settings = dict(n_estimators=300, learning_rate=0.06, num_leaves=31, min_child_samples=300, subsample=0.7,
                    subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0, monotone_constraints=monotone,
                    monotone_constraints_method="advanced", n_jobs=2, verbose=-1,
                    deterministic=True, force_row_wise=True)                  # same data -> same model, every run
    models = []
    for part in RECIPE["parts"]:                         # each part: 3 seeds; the score averages every model
        use = rows & (is_home | part.get("pooled", False))
        w = np.where(is_home, 1.0, part.get("pool_w", 1.0))[use] if part.get("pooled") else None
        models += [lgb.LGBMRegressor(**{**settings, **part.get("params", {}), "random_state": s})
                   .fit(X[use], t.y.values[use], sample_weight=w) for s in SEEDS]
    return models, normals, np.mean([m.predict(X[test]) for m in models], 0) if test.any() else None


# ---- year-by-year test ------------------------------------------------------------------------------------
score = np.full(len(t), np.nan)
group = t.fips.map(dict(zip(np.sort(t.fips.unique()), np.random.default_rng(1).permutation(t.fips.nunique()) % max(HOLD_OUT, 1)))).values
for year in YEARS:
    for g in range(max(HOLD_OUT, 1)):
        other_years, test = (t.year != year).values, (t.keep & (t.year == year)).values & is_home
        train = other_years & (group != g) if HOLD_OUT else other_years       # a held-out county still knows its own past
        test = test & (group == g)
        score[test] = fit_predict(train, test, history=other_years)[2]
    print(year, "done", flush=True)
score_all, score = score, score[:N]                     # scores exist only for this state's rows
t_all, t = t, home
t["score"] = score
suffix = f"_holdout{HOLD_OUT}" if HOLD_OUT else ""
t[["time_utc", "fips", "score"]].to_parquet(path(f"predictions{suffix}.parquet"))

panel, B = Panel(t), FALSE_PER_COUNTY_YEAR
caught, false, hours = panel.score(panel.prep(score - county_lines(t, score, [B], YEARS)[B]), 0.0)
print(f"Honest test{' (counties held out)' if HOLD_OUT else ''}: warned {caught.sum()} of {len(caught)} severe episodes, "
      f"{len(false)} false warnings ({len(false) / len(YEARS) / len(panel.fips):.1f} per county per year), {hours:,} hours under warning")
if HOLD_OUT:
    raise SystemExit

# ---- final model (all years), warning line, and what each score has meant ------------------------------------
t, home = t_all, t                                      # the final model trains on every row (pooled states too)
models, normals, _ = fit_predict(np.ones(len(t), bool), test=np.zeros(len(t), bool))
t = home
normals = normals.loc[np.sort(t.fips.unique())]
lines = {}                                               # each county's warning line, now set from all years
for fips, g in t.groupby("fips"):
    p = Panel(g)
    lines[fips] = p.pick(p.sweep(p.prep(score[g.index.values])), B * len(YEARS))
e = t[t.eligible & t.score.notna()]
band = pd.cut(e.score.rank(pct=True), [0, .5, .8, .9, .95, .98, .99, .995, 1],
              labels=["lowest 50%", "50-80%", "80-90%", "90-95%", "95-98%", "98-99%", "99-99.5%", "top 0.5%"])
peak_customers = e.peak48 / 100 * e.customers
meaning = pd.DataFrame({
    "score_from": e.score.groupby(band, observed=True).min().round(3),
    "chance_severe_48h_pct": ((e.peak48 >= e.line_pct).groupby(band, observed=True).mean() * 100).round(1),
    "typical_peak_customers": peak_customers.groupby(band, observed=True).median().round(0),
    "peak_low_10pct": peak_customers.groupby(band, observed=True).quantile(0.1).round(0),
    "peak_high_90pct": peak_customers.groupby(band, observed=True).quantile(0.9).round(0),
}).rename_axis("score_band")
meaning.to_csv(path("score_meaning.csv"))
counties = (t.groupby("fips").agg(county=("county", "first"), customers=("customers", "first"), line_pct=("line_pct", "first"))
            .join(normals).assign(warning_line=pd.Series(lines)))
counties.round(4).to_csv(path("counties.csv"))
joblib.dump({"models": models, "features": FEATURES, "counties": counties, "score_meaning": meaning},
            path("model.joblib"), compress=3)
gain = pd.Series(np.mean([m.booster_.feature_importance("gain") for m in models], 0), FEATURES)
print("\nWarning line per county (warn when the predicted peak reaches this multiple of the county's severe line):\n",
      counties.assign(multiple=np.exp(counties.warning_line).round(2))[["county", "multiple"]].T.to_string(header=False))
print("\nWhat each score has meant (unseen-year scores):\n", meaning.to_string())
print("\nInputs the model leans on most (% of total gain):\n", (gain / gain.sum() * 100).sort_values(ascending=False).head(12).round(1).to_string())
