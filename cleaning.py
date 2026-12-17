"""cleaning.py - load the raw CSV, find problems, merge duplicates.

Golden rule: NEVER silently change source data. Original CPM / user values are kept as text
(`cpm_inr_original`, `monthly_users_original`) and every action is written to the cleaning log.
"""
import difflib
import re

import numpy as np
import pandas as pd

from constants import (
    IQR_FENCE, MAX_PLAUSIBLE_CPM, MAX_PLAUSIBLE_USERS, MIN_PLAUSIBLE_CPM,
    MIN_PLAUSIBLE_USERS, USERS_DISAGREE_PCT,
)

REQUIRED = ["property_name", "type", "cpm_inr", "monthly_users"]
HEADER_ALIASES = {
    "name": "property_name", "property": "property_name", "cpm": "cpm_inr",
    "users": "monthly_users", "mau": "monthly_users", "monthly_active_users": "monthly_users",
}

# words that do not identify a property ("Aaj Tak" == "Aaj Tak Live TV App")
NOISE_WORDS = {
    "the", "app", "apps", "website", "web", "site", "mobile", "mweb", "m", "android", "ios",
    "iphone", "live", "tv", "official", "ott", "india", "indian", "digital", "online", "com",
    "in", "www", "portal", "channel", "hd", "ctv",
}

# non-Indian markers (whole words / phrases). Heuristic - every hit is flagged for review.
NON_INDIAN_MARKERS = [
    "usa", "us", "uk", "uae", "united states", "united kingdom", "canada", "australia",
    "singapore", "malaysia", "pakistan", "bangladesh", "sri lanka", "nepal", "dubai", "gulf",
    "middle east", "south africa", "nigeria", "philippines", "indonesia", "new zealand", "saudi",
    "cnn", "bbc", "fox news", "al jazeera", "hulu", "hbo", "geo tv", "ary digital", "dawn",
    "hum tv", "sky news", "new york times", "washington post", "daily mail", "the guardian",
]


# ---------------------------------------------------------------- loading
def load_raw_csv(source):
    """Read the CSV as text so nothing is altered at load time."""
    df = pd.read_csv(source, dtype=str, keep_default_na=False, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df = df.rename(columns={k: v for k, v in HEADER_ALIASES.items()
                            if k in df.columns and v not in df.columns})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(
            f"CSV is missing required column(s): {', '.join(missing)}. "
            f"Expected: {', '.join(REQUIRED)}. Found: {', '.join(df.columns)}."
        )
    df["source_row"] = range(2, len(df) + 2)       # row number as seen in a spreadsheet
    return df


def parse_number(value):
    """Parse '1,20,000', '₹150', '12M', '1.2 Cr', '850K' ... Returns (float or NaN, note)."""
    s = str(value).strip().lower()
    if s in ("", "na", "n/a", "nan", "null", "none", "-", "--", "unknown", "tbd", "?"):
        return np.nan, "missing"
    s = s.replace("₹", "").replace("rs.", "").replace("rs", "").replace("inr", "").replace(",", "").strip()
    m = re.fullmatch(r"(-?\d*\.?\d+)\s*([a-z]*)", s)
    if not m:
        return np.nan, "unparseable"
    mult = {"": 1, "k": 1e3, "m": 1e6, "mn": 1e6, "mm": 1e6, "b": 1e9, "bn": 1e9,
            "l": 1e5, "lac": 1e5, "lakh": 1e5, "lakhs": 1e5, "cr": 1e7, "crore": 1e7, "crores": 1e7}
    if m.group(2) not in mult:
        return np.nan, "unparseable"
    return float(m.group(1)) * mult[m.group(2)], "ok"


# ---------------------------------------------------------------- name handling
GENERIC_WORDS = NOISE_WORDS | {"hindi", "english", "news", "best", "free", "stream", "watch", "movies",
                               "shows", "series"}


def name_tokens(name):
    """Brand tokens of a name. 'Hindi News:Aaj Tak Live TV App' -> ['aaj','tak']; 'aajtak.in' -> ['aajtak']."""
    # app-store style titles are 'Brand: description' or 'Brand - description'; skip purely generic segments
    segments = [x for x in re.split(r"\s*[:|]\s*|\s+[-–]\s+", str(name).lower()) if x.strip()] or [str(name).lower()]
    chosen = segments[0]
    for seg in segments:
        words = re.sub(r"[^a-z0-9]+", " ", seg).split()
        if words and not set(words) <= GENERIC_WORDS:
            chosen = seg
            break
    text = re.sub(r"[^a-z0-9]+", " ", chosen).split()
    core = [t for t in text if t not in NOISE_WORDS]
    return core if core else text          # e.g. "India TV" would otherwise become empty


def compact_key(name):
    """'Sony Liv' and 'SonyLIV' and 'Sony LIV App' all give 'sonyliv'."""
    return "".join(name_tokens(name))


def non_indian_reason(name, country=""):
    text = " " + re.sub(r"[^a-z0-9]+", " ", str(name).lower()) + " "
    for marker in NON_INDIAN_MARKERS:
        if f" {marker} " in text:
            return f"name contains non-India marker '{marker}'"
    c = str(country).strip().lower()
    if c and c not in ("india", "in", "ind"):
        return f"country column says '{country}'"
    return ""


def _fmt(x):
    return f"{x:,.0f}" if pd.notna(x) else "n/a"


# ---------------------------------------------------------------- main routine
def clean_inventory(raw, merge_across_types=True):
    """Return (clean_df, log_df). One row per UNIQUE property after merging variants.

    merge_across_types=True  : the same brand listed as app + website (or OTT + web) becomes ONE property.
                               CTV listings are never merged with non-CTV ones: they are a different device,
                               rate card and audience (e.g. JioHotstar OTT and JioHotstar CTV stay separate).
    merge_across_types=False : only rows of the same type are merged; other rows stay separate lines.
    """
    log = []

    def add(check, prop, severity, detail, action):
        log.append({"check": check, "property": prop, "severity": severity,
                    "detail": detail, "action": action})

    # 1. parse every raw row ------------------------------------------------
    parsed = []
    for _, r in raw.iterrows():
        name = " ".join(str(r["property_name"]).split())
        if not name:
            add("Blank name", f"row {r['source_row']}", "Warning", "Row has no property name",
                "Row left out of the explorer (still in the raw file)")
            continue
        users, unote = parse_number(r["monthly_users"])
        cpm, cnote = parse_number(r["cpm_inr"])
        parsed.append({
            "name": name, "type": str(r["type"]).strip(), "row": int(r["source_row"]),
            "cpm_raw": str(r["cpm_inr"]).strip(), "users_raw": str(r["monthly_users"]).strip(),
            "cpm": cpm, "cpm_note": cnote, "users": users, "users_note": unote,
            "country": r["country"] if "country" in raw.columns else "",
        })

    # 2. group name variants / duplicates -----------------------------------
    groups = {}
    for p in parsed:
        is_ctv = bool(re.search(r"ctv|smart ?tv", p["type"].lower()))
        suffix = ("|ctv" if is_ctv else "") if merge_across_types else "|" + p["type"].lower()
        groups.setdefault(compact_key(p["name"]) + suffix, []).append(p)

    records = []
    for key, rows in groups.items():
        names = list(dict.fromkeys(p["name"] for p in rows))
        # canonical name = most common, ties -> shortest
        # canonical name: most common, prefer a brand name over a website address, then the shortest
        canon = sorted(names, key=lambda n: (-sum(p["name"] == n for p in rows), "." in n and " " not in n, len(n)))[0]
        flags = []
        if len(rows) > 1:
            same = len({(p["cpm_raw"], p["users_raw"], p["type"]) for p in rows}) == 1
            kind = "exact duplicate rows" if same and len(names) == 1 else "name variants"
            add("Duplicate / variant merged", canon, "Info",
                f"{len(rows)} source rows ({kind}): " + "; ".join(
                    f"row {p['row']} '{p['name']}' [{p['type']}, CPM {p['cpm_raw']}, users {p['users_raw']}]"
                    for p in rows),
                "Merged into one property; all original values kept in the audit columns")
            flags.append(f"Merged {len(rows)} source rows: " + " | ".join(names))

        # monthly users: validate each variant
        valid_users = []
        for p in rows:
            u, note = p["users"], p["users_note"]
            if note != "ok":
                add("Monthly users missing/unparseable", canon, "Warning",
                    f"row {p['row']}: value '{p['users_raw']}' ({note})", "Will be estimated if no other variant has a valid value")
            elif u <= 0:
                add("Monthly users zero/negative", canon, "Warning",
                    f"row {p['row']}: value '{p['users_raw']}'", "Treated as missing; will be estimated")
            elif u > MAX_PLAUSIBLE_USERS:
                add("Monthly users impossible", canon, "Warning",
                    f"row {p['row']}: {_fmt(u)} exceeds India's internet user base (~{MAX_PLAUSIBLE_USERS:,})",
                    "Treated as invalid; will be estimated. Original kept in audit column")
            else:
                valid_users.append(u)
                if u < MIN_PLAUSIBLE_USERS:
                    add("Monthly users suspiciously low", canon, "Warning",
                        f"row {p['row']}: {_fmt(u)} users", "Kept as reported; please verify")
                    flags.append(f"Monthly users suspiciously low ({_fmt(u)})")
        users_used = max(valid_users) if valid_users else np.nan
        if len(valid_users) > 1 and (max(valid_users) - min(valid_users)) / max(valid_users) * 100 > USERS_DISAGREE_PCT:
            add("Merged variants disagree on users", canon, "Warning",
                "values: " + ", ".join(_fmt(v) for v in valid_users),
                "Largest value used as a conservative unique-audience figure (summing would double count shared users)")
            flags.append("Merged variants report different user counts; largest used")

        # CPM: validate each variant
        valid_cpm = []
        for p in rows:
            c, note = p["cpm"], p["cpm_note"]
            if note != "ok" or c <= 0:
                add("CPM missing/invalid", canon, "Warning", f"row {p['row']}: value '{p['cpm_raw']}'",
                    "No CPM can be invented; floor CPM and CPM filters cannot use this value")
            else:
                valid_cpm.append(c)
        cpm_used = float(min(valid_cpm)) if valid_cpm else np.nan
        if len(set(valid_cpm)) > 1:
            by_surface = ", ".join(f"{p['type']} ₹{p['cpm']:g}" for p in rows if p["cpm_note"] == "ok")
            add("Merged variants disagree on CPM", canon, "Info", "CPM by listing: " + by_surface,
                "Lowest listed CPM used as the entry price (an average would match no real price); all values kept in the audit column")
            flags.append(f"Merged listings have different CPMs ({by_surface}); lowest used - check the CPM for your channel")
        if not valid_cpm:
            flags.append("CPM missing or invalid")

        reason = next((r_ for r_ in (non_indian_reason(p["name"], p["country"]) for p in rows) if r_), "")
        if reason:
            add("Non-Indian property", canon, "Warning", reason,
                "Excluded from the explorer by default (can be included from the sidebar)")
            flags.append(f"Possible non-Indian property: {reason}")

        records.append({
            "property_name": canon,
            "type": rows[0]["type"],
            "types_all": list(dict.fromkeys(p["type"] for p in rows if p["type"])),
            "source_names": " | ".join(names),
            "source_rows": ", ".join(str(p["row"]) for p in rows),
            "n_source_rows": len(rows),
            "cpm_inr_original": " | ".join(p["cpm_raw"] for p in rows),
            "monthly_users_original": " | ".join(p["users_raw"] for p in rows),
            "cpm_inr": cpm_used,
            "monthly_users": users_used,
            "is_non_indian": bool(reason),
            "non_indian_reason": reason,
            "flags": flags,
        })

    df = pd.DataFrame(records)
    if not df.empty and df["property_name"].duplicated(keep=False).any():
        dup = df["property_name"].duplicated(keep=False)
        df.loc[dup, "property_name"] = df.loc[dup].apply(lambda r: f"{r['property_name']} ({r['type']})", axis=1)
    if df.empty:
        raise ValueError("No usable rows were found in the CSV.")

    # 3. impute missing monthly users (clearly labelled) ----------------------
    df["users_status"] = np.where(df["monthly_users"].notna(), "Known", "Estimated")
    df["users_method"] = np.where(df["monthly_users"].notna(),
                                  "Original value from the source CSV", "")
    df["type_key"] = df["type"].str.lower().str.strip()
    overall = df["monthly_users"].median()
    for i in df.index[df["monthly_users"].isna()]:
        peers = df[(df["type_key"] == df.at[i, "type_key"]) & df["monthly_users"].notna()]["monthly_users"]
        if len(peers) >= 2:
            df.at[i, "monthly_users"], n = peers.median(), len(peers)
            method = f"Median of {n} properties with source type '{df.at[i, 'type']}'"
        elif pd.notna(overall):
            df.at[i, "monthly_users"] = overall
            method = "Median of all properties with valid users (too few of the same type)"
        else:
            method = "Could not be estimated - no valid user figures in the file"
        df.at[i, "users_method"] = method
        df.at[i, "flags"] = df.at[i, "flags"] + [f"Monthly users missing/invalid → estimated ({method})"]
        add("Monthly users estimated", df.at[i, "property_name"], "Warning", method,
            "Estimate used for reach; confidence set to Low. Original left blank in audit column")
    df = df.drop(columns="type_key")

    # 4. CPM outliers (flag only - values are kept) ---------------------------
    df["cpm_outlier"] = False
    valid = df["cpm_inr"].where(df["cpm_inr"] > 0)

    def fences(values):
        v = np.log10(values.dropna())
        if len(v) < 8:
            return None
        q1, q3 = v.quantile([0.25, 0.75])
        return q1 - IQR_FENCE * (q3 - q1), q3 + IQR_FENCE * (q3 - q1)

    global_f = fences(valid)
    type_key = df["type"].str.lower().str.strip()
    type_f = {t: fences(valid[type_key == t]) for t in type_key.unique()}
    for i, c in valid.dropna().items():
        why = []
        if c < MIN_PLAUSIBLE_CPM or c > MAX_PLAUSIBLE_CPM:
            why.append(f"outside plausible ₹{MIN_PLAUSIBLE_CPM}–₹{MAX_PLAUSIBLE_CPM:,} range")
        fence, scope = (type_f[type_key[i]], f"other {df.at[i, 'type']} properties") if type_f[type_key[i]] \
            else (global_f, "all properties")
        peers = valid[type_key == type_key[i]] if type_f[type_key[i]] else valid
        ratio = c / peers.median()
        # outside the IQR fence AND at least 50% above / below the peer median (tight clusters give tiny fences)
        if fence and not (fence[0] <= np.log10(c) <= fence[1]) and (ratio >= 1.5 or ratio <= 0.5):
            why.append(f"far outside the range of {scope} (median ₹{peers.median():g})")
        if why:
            df.at[i, "cpm_outlier"] = True
            df.at[i, "flags"] = df.at[i, "flags"] + [f"CPM ₹{c:g} flagged: " + "; ".join(why)]
            add("CPM outlier", df.at[i, "property_name"], "Warning", f"CPM ₹{c:g} - " + "; ".join(why),
                "Kept as listed but flagged on screen, in the export and in the CPM KPI note; verify before planning")

    # 5. possible duplicates that were NOT merged (needs a human) -------------
    keys = {n: compact_key(n) for n in df["property_name"]}
    toks = {n: set(name_tokens(n)) for n in df["property_name"]}
    names = list(df["property_name"])
    for a_i in range(len(names)):
        for b_i in range(a_i + 1, len(names)):
            a, b = names[a_i], names[b_i]
            ratio = difflib.SequenceMatcher(None, keys[a], keys[b]).ratio()
            small, big = (toks[a], toks[b]) if len(toks[a]) <= len(toks[b]) else (toks[b], toks[a])
            subset = small < big and (len(small) >= 2 or max(len(t) for t in small) >= 6)
            if keys[a] == keys[b]:
                add("Same brand, kept separate", f"{a}  ↔  {b}", "Info",
                    "same brand listed as CTV and non-CTV",
                    "Not merged: CTV has its own rate card, device and audience")
                for x, y in ((a, b), (b, a)):
                    idx = df.index[df["property_name"] == x][0]
                    df.at[idx, "flags"] = df.at[idx, "flags"] + [
                        f"Same brand also listed as '{y}' - kept separate (different rate card and audience for CTV)"]
            elif ratio >= 0.88 or subset:
                add("Possible duplicate (not merged)", f"{a}  ↔  {b}", "Review",
                    f"names look similar (similarity {ratio:.0%})",
                    "Left separate because they might be genuinely different properties")
                for x, y in ((a, b), (b, a)):
                    idx = df.index[df["property_name"] == x][0]
                    df.at[idx, "flags"] = df.at[idx, "flags"] + [f"Possible duplicate of '{y}' (not merged)"]

    log_df = pd.DataFrame(log, columns=["check", "property", "severity", "detail", "action"])
    return df.reset_index(drop=True), log_df
