"""Event scorecard: how many severe outage episodes were warned about in time, and how many warnings were false.

Rules
  EPISODE        starts the first hour a county's sustained outages reach its severe line; starts < 24 h apart merge.
  WARNING        hours where a score is at/above a warning line. Only eligible hours count: not already at/above the
                 severe line and not repair mode. Warning hours < 6 h apart are one warning.
  CAUGHT         a warning 1-48 h before the episode starts (or at least `min_lead` hours before).
  FALSE WARNING  a warning with no episode starting from its first hour to 48 h after its last.
  WARNING LINE   one per county, set so each county gets the same number of false warnings a year (county_lines).
All counties are stacked on one time axis (each offset by a big gap), so one pass scores the whole state."""
import numpy as np, pandas as pd
from fe import YEARS

LEAD, GAP_EPISODE, GAP_WARNING, STACK = 48, 24, 6, 10**6
T0 = np.datetime64(f"{YEARS[0]}-01-01")     # hour 0 of the stacked time axis


def hours(t):
    return ((np.asarray(t, "datetime64[ns]") - T0) / np.timedelta64(1, "h")).astype(np.int64)


def onsets(level, cut):
    """Episode start times for one county. level: hourly sustained % out (time index)."""
    t = level.index[(level >= cut).fillna(False).values].values
    return t[np.r_[True, np.diff(t) >= np.timedelta64(GAP_EPISODE, "h")]] if len(t) else t


class Panel:
    def __init__(self, t):
        """t: one row per county-hour, sorted by fips then time, with time_utc, fips, sust_pct, line_pct, eligible."""
        self.fips = np.sort(t.fips.unique()); off = {f: i * STACK for i, f in enumerate(self.fips)}
        self.h = hours(t.time_utc.values) + t.fips.map(off).values
        self.year, self.elig = t.time_utc.dt.year.values, t.eligible.values
        on = {f: onsets(g.set_index("time_utc").sust_pct, g.line_pct.iloc[0]) for f, g in t.groupby("fips")}
        self.on = np.concatenate([hours(o) + off[f] for f, o in on.items()])            # sorted: fips, then time
        self.on_year = np.concatenate([pd.DatetimeIndex(o).year.values for o in on.values()])
        self.on_fips = np.concatenate([np.full(len(o), f) for f, o in on.items()])
        assert (np.diff(self.h) > 0).all(), "rows must be sorted by fips, then time"
        self._lo = np.searchsorted(self.h, self.on - LEAD)

    def prep(self, score, min_lead=1):
        """-> (score with ineligible hours set to -inf, best score in the 48 h .. min_lead h before each episode)"""
        v = np.where(self.elig & np.isfinite(score), score, -np.inf)
        hi = np.searchsorted(self.h, self.on - min_lead + 1)
        return v, np.array([v[a:b].max() if b > a else -np.inf for a, b in zip(self._lo, hi)])

    def score(self, prepped, line, years=None):
        """-> (caught flag per episode, start hour of each false warning, hours under warning)"""
        v, best = prepped
        caught, hit = best >= line, v >= line
        if years is not None:
            caught, hit = caught & np.isin(self.on_year, years), hit & np.isin(self.year, years)
        a = self.h[hit]
        if len(a) == 0:
            return caught, a, 0
        new = np.r_[True, np.diff(a) >= GAP_WARNING]; start, end = a[new], a[np.r_[new[1:], True]]
        i = np.minimum(np.searchsorted(self.on, start), len(self.on) - 1)               # next episode at/after start
        false = ~((self.on[i] >= start) & (self.on[i] <= end + LEAD))
        return caught, start[false], len(a)

    def sweep(self, prepped, years=None, n=160):
        """Try n candidate warning lines -> (lines, false warnings, episodes caught, hours under warning) for each."""
        v = prepped[0]
        lines = np.unique(np.quantile(v[np.isfinite(v)], np.linspace(0.80, 0.99995, n)))
        counts = [(len(f), c.sum(), h) for c, f, h in (self.score(prepped, x, years) for x in lines)]
        return (lines, *np.array(counts).T)

    @staticmethod
    def pick(sweep, max_false, max_hours=np.inf):
        """The line that catches the most episodes within a false-warning (and optional warning-hours) budget.
        If no line fits the budget the answer is infinity: never warn."""
        lines, false, caught, hrs = sweep
        ok = (false <= max_false) & (hrs <= max_hours)
        return lines[ok][caught[ok].argmax()] if ok.any() else np.inf

    def honest_lines(self, score, budgets, years, max_hours=np.inf):
        """{budget: {year: line}}. budget = false warnings allowed per county per year. Each year's line is chosen
        using only the OTHER years, so the tested year never helps set its own line."""
        p = self.prep(score); out = {b: {} for b in budgets}
        for y in years:
            others = [x for x in years if x != y]; sw = self.sweep(p, others)
            for b in budgets:
                out[b][y] = self.pick(sw, b * len(others) * len(self.fips), max_hours * len(others) / len(years))
        return out


def county_lines(t, score, budgets, years, max_hours=np.inf):
    """{budget: the warning line for every row of t}. Every county gets its OWN line (so each county carries the same
    false-warning load), and each year's line is chosen from the other years. A warning is  score - line >= 0.
    max_hours = most hours under warning allowed per county."""
    out = {b: np.full(len(t), np.nan) for b in budgets}
    for _, g in t.groupby("fips"):
        lines = Panel(g).honest_lines(score[g.index.values], budgets, years, max_hours)
        for b in budgets:
            out[b][g.index.values] = g.year.map(lines[b]).values
    return out


def bootstrap(panel, caught_a, false_a, caught_b, false_b, n=2000, seed=0):
    """Is A really better than B? Resample whole weeks (all counties together, so one storm = one draw).
    -> 95% range of (A catches - B catches), 95% range of (A false - B false), share of resamples where A catches more"""
    week = lambda h: (h % STACK) // 168
    nw = int(week(panel.on).max()) + 2
    count = lambda w: np.bincount(w, minlength=nw).astype(float)
    dc = count(week(panel.on[caught_a])) - count(week(panel.on[caught_b]))
    df = count(week(false_a)) - count(week(false_b))
    idx = np.random.default_rng(seed).integers(0, nw, (n, nw))
    return np.percentile(dc[idx].sum(1), [2.5, 97.5]), np.percentile(df[idx].sum(1), [2.5, 97.5]), float((dc[idx].sum(1) > 0).mean())
