"""Live outlook: score every county for the current hour with the trained model -> <state>_outlook.json.
Runs hourly on GitHub Actions. Inputs come from features.py, the same code the training table was built with.
  FE_NOW=2025-08-07T18:00 python live.py   -> score a past hour instead (used to check live = training)
  FE_UPLOAD_URL / FE_UPLOAD_KEY set         -> also send the result to the website"""
import base64, json, os
import joblib, numpy as np, pandas as pd, requests
from fe import RECIPE, ST, counties
from features import ANALYSIS, ANL, FORECAST, RUN_DELAY, forecast_run, load, neighbour_inputs, open_archive, summarize, weather_inputs

NOW = pd.Timestamp(os.environ.get("FE_NOW") or pd.Timestamp.now("UTC").tz_localize(None)).floor("h")
HOURS = pd.DatetimeIndex([NOW])
M = joblib.load(f"{ST}_model.joblib")
C = M["counties"]                                     # per county: name, customers, severe line, normals, warning line
shapes = counties()

# ---- forecasts: the newest published runs (4 are averaged, 2 spare in case the newest is still being written) ----
fc, masks = open_archive(FORECAST)
inits = pd.DatetimeIndex(fc.init_time.values)
inits = inits[inits <= NOW - pd.Timedelta(hours=RUN_DELAY)][-6:]
runs = [forecast_run(fc, masks, i) for i in inits]
runs = [r for r in runs if r.gust_max.notna().sum() > 0.9 * len(r) * (0.75 if r.init_time.iloc[0] < pd.Timestamp("2020-12-02 12:00") else 1)]
fcs = pd.concat(runs)

# ---- hourly analysis: the last 100 days (p_hrs_since_gust20 looks back 90) -----------------------------------
an, amasks = open_archive(ANALYSIS)
T = pd.DatetimeIndex(an.time.values)
i0, i1 = T.searchsorted(NOW - pd.Timedelta(days=100)), T.searchsorted(NOW, side="right")
parts = []
for variables, cols in ANL.values():
    arrays = load(lambda: {v: an[v].isel(time=slice(i0, i1)).values for v in variables}, cols)
    rows = summarize(arrays, amasks, cols)
    for d in rows:
        d["time_utc"] = T[i0:i1]
    parts.append(pd.concat(rows).set_index(["fips", "time_utc"]))
anl = pd.concat(parts, axis=1).reset_index().set_index("time_utc")

# ---- inputs, exactly as in training ----------------------------------------------------------------------------
t = pd.concat(weather_inputs(fcs[fcs.fips == f], anl[anl.fips == f].drop(columns="fips"), HOURS, back_days=100, fill_last=6)
              .assign(fips=f) for f in sorted(shapes)).rename_axis("time_utc").reset_index()
t = neighbour_inputs(t, shapes)
t["log_line"] = np.log(t.fips.map(C.line_pct))
for c in ["c_p50", "c_p90", "c_p99", "c_rate"]:
    t[c] = t.fips.map(C[c])
X = t[M["features"]].to_numpy(np.float32)
t["score"] = np.mean([m.predict(X) for m in M["models"]], 0)

# ---- what each score means ---------------------------------------------------------------------------------------
S = M["score_meaning"]
def band(s):
    return S.iloc[max(0, int(np.searchsorted(S.score_from.values, s, side="right")) - 1)]
def level(chance):
    return "Very high" if chance >= 45 else "High" if chance >= 24 else "Elevated" if chance >= 10 else "Normal"
out = {"generated_utc": pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%MZ"), "hour_utc": NOW.strftime("%Y-%m-%dT%H:00Z"),
       "newest_forecast_utc": runs[-1].init_time.iloc[0].strftime("%Y-%m-%dT%H:00Z"), "model": RECIPE["name"], "state": ST, "counties": []}
for _, r in t.sort_values("score", ascending=False).iterrows():
    b, c = band(r.score), C.loc[r.fips]
    out["counties"].append({
        "fips": int(r.fips), "county": c.county, "score": round(float(r.score), 3),
        "warning": bool(r.score >= c.warning_line),                 # the tested warning: ~3 false warnings per county per year
        "level": level(b.chance_severe_48h_pct), "chance_pct": float(b.chance_severe_48h_pct),
        "typical_customers": int(b.typical_peak_customers), "low_customers": int(b.peak_low_10pct),
        "high_customers": int(b.peak_high_90pct), "severe_customers": int(round(c.line_pct / 100 * c.customers, -1)),
        "gust_mph": round(float(r.h_gust_max) * 2.23694, 2) if np.isfinite(r.h_gust_max) else None})
# ---- the state as a whole: add up every county's predicted peak (Quiring's roll-up) and read it against the same
#      sum in the unseen-year tests (<state>_state_meaning.json; severe = 10,000+ customers out at once) ----------------
SM = json.load(open(f"{ST}_state_meaning.json"))
peak = ((np.exp(t.score) * (t.fips.map(C.line_pct) + 0.01) - 0.01).clip(lower=0) / 100 * t.fips.map(C.customers)).sum()
sb = [b for b in SM["bands"] if np.log1p(peak) >= b["score_from"]] or SM["bands"][:1]
sb = sb[-1]
out["state_outlook"] = {"level": level(sb["chance_severe_48h_pct"]), "chance_pct": sb["chance_severe_48h_pct"],
                        "typical_customers": sb["typical_peak_customers"], "low_customers": sb["peak_low_10pct"],
                        "high_customers": sb["peak_high_90pct"], "severe_customers": SM["severe_customers"]}
json.dump(out, open(f"{ST}_outlook.json", "w"), indent=1)
t.to_parquet(f"{ST}_outlook_inputs.parquet")
print(f"{NOW} newest run {out['newest_forecast_utc']}: state {out['state_outlook']['level']}; " + ", ".join(f"{c['county']} {c['level']}{' WARNING' if c['warning'] else ''}"
                                                              for c in out["counties"][:5]), flush=True)
if os.environ.get("FE_UPLOAD_URL"):
    # Bluehost's firewall (ModSecurity) refuses JSON posted by scripts, so the outlook travels as plain base64 text
    # with an ordinary browser-style name. outlook.php decodes it.
    r = requests.post(os.environ["FE_UPLOAD_URL"], data=base64.b64encode(json.dumps(out).encode()), timeout=60,
                      headers={"Content-Type": "text/plain", "X-Outlook-Key": os.environ["FE_UPLOAD_KEY"].strip(),
                               "User-Agent": "Mozilla/5.0 (compatible; feoutages-outlook/1.0; +https://feoutages.com)"})
    print("upload", r.status_code, r.text[:200])
    r.raise_for_status()
