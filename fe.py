"""Shared settings for the outage-model pipeline (New Jersey, Pennsylvania and Ohio Models).

The pipeline runs for one state at a time and uses nothing state-specific, so the same six steps work for any
state:   FE_STATE=pa python 02_outages.py   (and so on). Files are prefixed with the state: nj_outages.csv.gz, ...

Steps:  01_cut_eaglei.py  national EAGLE-I year file -> the five FirstEnergy states
        02_outages.py     15-minute outages -> clean hourly table per county
        03_get_hrrr.py    NOAA HRRR forecasts + hourly analyses -> county weather summaries
        04_build_table.py one row per county per hour: weather inputs + the outage peak to predict
        05_train.py       year-by-year testing, final model, warning line, "what this score meant" table
        06_evaluate.py    scorecard against the simple rules (gust rule, persistence, climatology)
"""
import json, os
import pandas as pd
from shapely.geometry import shape

STATES = {"nj": "34", "pa": "42", "oh": "39", "md": "24", "wv": "54"}       # state FIPS prefixes
ST = os.environ.get("FE_STATE", "nj")
YEARS = list(range(2019, 2026))
HOURS = pd.date_range(f"{YEARS[0]}-01-01", f"{YEARS[-1]}-12-31 23:00", freq="h")
FALSE_PER_COUNTY_YEAR = 3            # the warning line is set so each county gets about this many false warnings a year

# Per-state model recipe (chosen by the year-by-year tests; see the project's results docs).
#   pool    other states' training tables whose storms are added to training (never scored)
#   parts   the models whose scores are averaged; each part is 3 seeds. pooled=True trains on this state + the pool
#           (pool rows weighted pool_w); params = LightGBM settings that differ from the base settings in 05_train.py.
BIG = dict(n_estimators=600, learning_rate=0.05, num_leaves=63)
RECIPES = {
    "nj": dict(name="New Jersey Model", pool=[], parts=[{}]),
    "pa": dict(name="Pennsylvania Model", pool=["nj"], parts=[dict(pooled=True, params=BIG)]),
    "oh": dict(name="Ohio Model", pool=["nj", "pa"], parts=[{}, dict(pooled=True, params=BIG, pool_w=0.5)]),
}
RECIPE = RECIPES.get(ST, dict(RECIPES["nj"], name=f"{ST.upper()} model"))


def path(name):
    return f"{ST}_{name}"


def counties():
    """{county FIPS: outline} for this state. counties.json = US Census county outlines (GeoJSON)."""
    return {int(f["id"]): shape(f["geometry"])
            for f in json.load(open("counties.json"))["features"] if f["id"].startswith(STATES[ST])}
