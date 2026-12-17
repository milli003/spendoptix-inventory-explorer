"""filters.py - the filter engine (pure pandas, no Streamlit).

Rules:
  * several values inside ONE filter  -> OR   (Hindi OR English)
  * different filters                 -> AND  (Hindi/English AND Video AND Female ...)
"""
import pandas as pd

from reach import add_target_reach

FILTER_LABELS = {
    "platform": "Platform", "media_type": "Media Type", "environment": "Environment",
    "geography": "Geography", "category": "Content Category", "language": "Language",
    "cpm_range": "CPM range", "affinity": "Affinity", "gender": "Gender", "age": "Age Group",
    "income": "Household Income", "min_share": "Minimum target-audience share",
}
LIST_KEYS = ["platform", "media_type", "environment", "geography", "category", "language",
             "affinity", "gender", "age", "income"]


def empty_filters():
    return {k: [] for k in LIST_KEYS} | {"cpm_range": None, "cpm_basis": "Floor CPM", "min_share": 0}


def _overlap(series, wanted):
    wanted = set(wanted)
    return series.map(lambda values: bool(wanted & set(values))).astype(bool)


def membership_mask(df, f, full_range):
    """Which properties satisfy the inventory filters (and the affinity filter)."""
    mask = pd.Series(True, index=df.index)
    if df.empty:
        return mask
    if f["platform"]:
        mask &= _overlap(df["platform"], f["platform"])
    if f["media_type"]:
        mask &= _overlap(df["media_type"], f["media_type"])
    if f["environment"]:
        mask &= _overlap(df["environment"], f["environment"])
    if f["geography"]:
        mask &= _overlap(df["geography"], f["geography"])
    if f["language"]:
        mask &= _overlap(df["languages"], f["language"])
    if f["category"]:
        mask &= df["content_category"].isin(f["category"])
    if f["affinity"]:
        mask &= _overlap(df["affinities"].map(list), f["affinity"])
    rng = f.get("cpm_range")
    if rng and tuple(rng) != tuple(full_range):
        col = "floor_cpm" if f.get("cpm_basis", "Floor CPM") == "Floor CPM" else "cpm_inr"
        mask &= df[col].between(rng[0], rng[1]).fillna(False).astype(bool)    # missing CPM never matches
    return mask


def apply_filters(df, f, full_range):
    """Return matching properties with modelled target-reach columns added."""
    out = add_target_reach(df[membership_mask(df, f, full_range)], f)
    if f.get("min_share", 0) > 0 and not out.empty:
        out = out[out["target_share"] * 100 >= f["min_share"]]
    return out


def active_filters(f, full_range):
    keys = [k for k in LIST_KEYS if f[k]]
    if f.get("cpm_range") and tuple(f["cpm_range"]) != tuple(full_range):
        keys.append("cpm_range")
    if f.get("min_share", 0) > 0:
        keys.append("min_share")
    return keys


def _relax(f, key):
    f2 = dict(f)
    f2[key] = 0 if key == "min_share" else None if key == "cpm_range" else []
    return f2


def suggest_relaxations(df, f, full_range):
    """When nothing matches: which filter(s), if removed, give results? -> [(label, count)].

    Tries removing ONE filter first; if that never helps, tries removing any PAIR of filters.
    """
    keys = active_filters(f, full_range)
    found = []
    for key in keys:
        n = len(apply_filters(df, _relax(f, key), full_range))
        if n > 0:
            found.append((FILTER_LABELS[key], n))
    if not found:
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                n = len(apply_filters(df, _relax(_relax(f, a), b), full_range))
                if n > 0:
                    found.append((f"{FILTER_LABELS[a]} + {FILTER_LABELS[b]}", n))
    return sorted(found, key=lambda x: -x[1])
