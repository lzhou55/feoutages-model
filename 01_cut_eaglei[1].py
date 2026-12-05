"""Step 1: cut a national EAGLE-I year file down to the five FirstEnergy states.

Run:  python 01_cut_eaglei.py eaglei_outages_2026.zip     ->  eaglei_fe_states_2026.zip
(EAGLE-I = Oak Ridge National Lab's public record of customers without power, per county, every 15 minutes.)
"""
import sys
import pandas as pd
from fe import STATES

src = sys.argv[1]
year = "".join(c for c in src if c.isdigit())[-4:]

parts = []
for chunk in pd.read_csv(src, dtype={"fips_code": str}, chunksize=2_000_000):   # read in pieces so memory stays low
    chunk = chunk.rename(columns={"sum": "customers_out"})                      # older years call this column "sum"
    chunk["fips_code"] = chunk["fips_code"].str.zfill(5)
    # Filter by FIPS code, not state name: some counties are literally named "Ohio".
    parts.append(chunk[chunk["fips_code"].str[:2].isin(STATES.values())])
fe = pd.concat(parts)
fe.to_csv(f"eaglei_fe_states_{year}.zip", index=False,
          compression={"method": "zip", "archive_name": f"eaglei_fe_states_{year}.csv"})
print(f"{year}: {len(fe):,} rows, {fe['fips_code'].nunique()} counties")
print(fe.groupby("state")["fips_code"].nunique().to_string())
