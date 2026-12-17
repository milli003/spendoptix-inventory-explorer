"""reach.py - percentage maths and audience-reach modelling.

All reach numbers produced here are MODELLED ESTIMATES, never measured audiences.
"""
from math import prod

import numpy as np
import pandas as pd

from constants import GEO_METROS

ASSUMPTIONS = [
    "Gender, age and income buckets are mutually exclusive, so choosing several buckets inside one "
    "filter (OR) simply adds their shares - nobody is counted twice.",
    "Affinities overlap (one person can be a cricket fan AND a movie buff). Several selected "
    "affinities are combined as a union assuming independence: 1 − Π(1 − pᵢ). This is never larger "
    "than the sum and never smaller than the biggest single affinity.",
    "Different audience filters (gender × age × income × affinity) are combined by multiplying "
    "shares, i.e. they are ASSUMED independent. Real intersections (e.g. women 25–34 AND premium "
    "income) are not available in the source data, so the result is a modelled estimate only.",
    "To give a sense of the uncertainty, the 'upper bound' is the largest the true audience could "
    "possibly be: the smallest single share × the base users. This bound is logically guaranteed.",
    "When Geography is only 'Top 8 Metros', the base is the property's estimated metro users and the "
    "national demographic split is assumed to hold in metros. Otherwise the base is total India users.",
    "Reach is per property. Totals across properties are simple sums and are NOT de-duplicated, "
    "because cross-property overlap of users is unknown.",
]


def to_int_percent(weights, minimum=1):
    """Turn positive weights into whole-number percentages that add up to EXACTLY 100.

    Uses the 'largest remainder' method. Every bucket gets at least `minimum` percent.
    """
    keys = list(weights)
    w = np.array([max(float(weights[k]), 1e-9) for k in keys])
    raw = w / w.sum() * 100
    raw = np.maximum(raw, minimum)
    raw = raw / raw.sum() * 100
    base = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - base))[: 100 - base.sum()]:
        base[i] += 1
    while (base < minimum).any():           # safety net: never leave a bucket below the minimum
        base[int(np.argmax(base))] -= 1
        base[int(np.argmin(base))] += 1
    return {k: int(v) for k, v in zip(keys, base)}


def split_counts(total, pct):
    """Split an integer `total` into whole-number counts following `pct`; counts add up to `total`."""
    total = int(round(total))
    keys = list(pct)
    raw = np.array([pct[k] for k in keys], dtype=float) / 100 * total
    base = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - base))[: total - base.sum()]:
        base[i] += 1
    return {k: int(v) for k, v in zip(keys, base)}


def basis_users(row, geos):
    """Which user base the audience shares are applied to."""
    geos = set(geos or [])
    if geos and geos <= {GEO_METROS}:
        return row["metro_reach"], "Top 8 metro users"
    return row["total_reach"], "Total India users"


def audience_share(row, sel):
    """Return (modelled share, upper-bound share, number of audience dimensions used)."""
    shares = []
    for key in ("gender", "age", "income"):
        chosen = sel.get(key) or []
        if chosen:
            shares.append(sum(row[key].get(c, 0) for c in chosen) / 100)
    affs = sel.get("affinity") or []
    if affs:
        p = [row["affinities"].get(a, 0) / 100 for a in affs]
        shares.append(1 - prod(1 - x for x in p))       # union of overlapping segments
    if not shares:
        return 1.0, 1.0, 0
    return prod(shares), min(shares), len(shares)


def add_target_reach(df, sel):
    """Add modelled target-audience columns for the current filters."""
    df = df.copy()
    shares, uppers, dims, bases, labels = [], [], [], [], []
    for _, row in df.iterrows():
        s, u, d = audience_share(row, sel)
        b, lab = basis_users(row, sel.get("geography"))
        shares.append(s), uppers.append(u), dims.append(d), bases.append(b), labels.append(lab)
    df["target_share"] = shares
    df["target_dims"] = dims
    df["target_basis"] = labels
    base = pd.Series(bases, index=df.index, dtype=float)
    df["target_reach"] = _at_least_one(base * pd.Series(shares, index=df.index))
    df["target_upper"] = _at_least_one(base * pd.Series(uppers, index=df.index))
    return df


def _at_least_one(series):
    """Round to whole users; a live property with users never shows zero."""
    out = series.round()
    out = out.where(~((out < 1) & (series > 0)), 1)
    return out.astype("Float64")
