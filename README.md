# feoutages.com outage model

The 48-hour outage outlook on [feoutages.com/outlook.html](https://feoutages.com/outlook.html).
Every hour, GitHub Actions runs `live.py`, which:

1. reads the newest NOAA HRRR forecasts and the last 100 days of HRRR weather (dynamical.org archives, CC BY 4.0),
2. builds each county's inputs with `features.py`, the same code the training table was built with,
3. scores every county with that state's trained model (`nj_model.joblib`, `pa_model.joblib`, `oh_model.joblib`), and
4. sends the result to the site (one run per state: New Jersey, Pennsylvania, then Ohio).

The outlook is experimental. In testing on 2019–2025 it warned before about 1 in 5 severe outages in New Jersey and
about 1 in 4 in Pennsylvania and Ohio, with about 3 false warnings per county per year.

## Training pipeline (run on your own computer, not here)

| Step | File | Does |
|---|---|---|
| 1 | `01_cut_eaglei.py` | cut the national EAGLE-I outage files down to the FirstEnergy states |
| 2 | `02_outages.py` | clean 15-minute outages into hourly county outages |
| 3 | `03_get_hrrr.py` | download HRRR county weather summaries |
| 4 | `04_build_table.py` | one row per county per hour: inputs + the 48-hour peak to predict |
| 5 | `05_train.py` | year-by-year testing, the final model, warning lines |
| 6 | `06_evaluate.py` | scorecard against simple rules |
| 7 | `07_state_meaning.py` | what the statewide sum of county predictions has meant |

`features.py` is shared by steps 3–4 and the live run. Settings are in `fe.py`; `FE_STATE=pa` runs any step for another state. `fe.RECIPE` holds each state's model recipe:
The New Jersey Model trains on New Jersey only. The Pennsylvania Model trains on Pennsylvania + New Jersey storms with a
larger model. The Ohio Model averages an Ohio-only model with a larger model trained on Ohio + New Jersey + Pennsylvania
storms (those at half weight).

## Notes
- GitHub pauses scheduled runs in a repository with no commits for 60 days. Any commit (for example a retrained model) restarts them.
- `FE_NOW=2025-12-18T09:00 python live.py` scores a past hour, which is how live inputs were checked against training (identical).
