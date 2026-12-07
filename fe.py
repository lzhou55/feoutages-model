"""Shared settings for the outage-model pipeline (Model 2ii).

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
#   pool    other states' training tables added to the training rows (their storms teach the model; never scored)
#   params  LightGBM settings that differ from Model 2ii's
BIG = dict(n_estimators=600, learning_rate=0.05, num_leaves=63)
RECIPE = {"nj": dict(name="Model 2ii", pool=[], params={}),
          "pa": dict(name="Model 3", pool=["nj"], params=BIG)}.get(ST, dict(name="Model 2ii", pool=[], params={}))


def path(name):
    return f"{ST}_{name}"


def counties():
    """{county FIPS: outline} for this state. counties.json = US Census county outlines (GeoJSON)."""
    return {int(f["id"]): shape(f["geometry"])
            for f in json.load(open("counties.json"))["features"] if f["id"].startswith(STATES[ST])}
