"""SpendOptix Inventory Explorer - run with:  streamlit run app.py"""
import hashlib
import io
import math
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitAPIException

from cleaning import clean_inventory, load_raw_csv
from constants import (AFFINITIES, AGES, CATEGORIES, DERIVED_FIELDS, ENVIRONMENTS, GENDERS, GEO_METROS,
                       GEO_NATIONAL, INCOME_RANGES, INCOMES, LANGUAGES, MEDIA_TYPES, PLATFORMS, TOP8_METROS)
from estimation import estimate_inventory, flatten_for_export
from filters import FILTER_LABELS, active_filters, apply_filters, suggest_relaxations
from reach import ASSUMPTIONS, split_counts

NAVY, ACCENT = "#0B1F44", "#2F6FDE"
DATA_DIR = Path(__file__).parent / "data"
DEFAULT_SOURCE = DATA_DIR / "source_inventory.csv"

st.set_page_config(page_title="SpendOptix Inventory Explorer", page_icon="📊", layout="wide")
st.markdown(
    f"""<style>
    h1, h2, h3, h4 {{ color: {NAVY}; }}
    [data-testid="stMetric"] {{ background:#F3F6FB; border:1px solid #DCE5F5; border-radius:8px; padding:10px 14px; }}
    </style>""",
    unsafe_allow_html=True,
)


# ===================================================================== data loading
@st.cache_data(show_spinner="Cleaning data and building estimates…")
def build_dataset(csv_bytes, merge_across_types=True):
    raw = load_raw_csv(io.BytesIO(csv_bytes))
    clean, log = clean_inventory(raw, merge_across_types)
    return estimate_inventory(clean), log, len(raw)


def get_csv_bytes():
    """Uploaded file wins; otherwise data/source_inventory.csv if it exists."""
    with st.sidebar.expander("📂 Data source", expanded=not DEFAULT_SOURCE.exists()):
        up = st.file_uploader("Upload the inventory CSV", type="csv",
                              help="Columns: property_name, type, cpm_inr, monthly_users")
        merge_types = st.checkbox("Merge the same brand across types (app + website; CTV stays separate)", value=True,
                                  help="On: one property per brand (CTV listings stay separate); the lowest listed CPM is used and all values are kept in the audit "
                                       "columns. Off: each type stays a separate line.")
        include_foreign = st.checkbox("Include properties flagged as possibly non-Indian", value=False,
                                      help="They are excluded by default. See the Data Quality tab.")
    if up is not None:
        return up.getvalue(), up.name, include_foreign, merge_types
    if DEFAULT_SOURCE.exists():
        return DEFAULT_SOURCE.read_bytes(), DEFAULT_SOURCE.name, include_foreign, merge_types
    return None, None, include_foreign, merge_types


# ===================================================================== helpers
def fmt_compact(n):
    if n is None or pd.isna(n):
        return "n/a"
    n = float(n)
    if n >= 1e9:
        return f"{n / 1e9:.2f} B"
    if n >= 1e6:
        return f"{n / 1e6:.1f} M"
    if n >= 1e3:
        return f"{n / 1e3:.0f} K"
    return f"{n:.0f}"


def fmt_in(n):
    """Indian digit grouping: 12,34,567."""
    if n is None or pd.isna(n):
        return "n/a"
    s = str(int(round(float(n))))
    if len(s) <= 3:
        return s
    head, tail, parts = s[:-3], s[-3:], []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts + [tail])


def present_options(df, col, canon, extra_sorted=False):
    seen = set()
    for v in df[col]:
        seen.update(v if isinstance(v, (list, dict)) else [v])
    opts = [c for c in canon if c in seen]
    if extra_sorted:
        opts += sorted(seen - set(canon))
    return opts


def bar_chart(values, order, title):
    data = pd.DataFrame({"label": order, "pct": [values.get(k, 0) for k in order]})
    base = alt.Chart(data).encode(x=alt.X("label:N", sort=order, title=None, axis=alt.Axis(labelAngle=-30, labelOverlap=False, labelLimit=120)))
    bars = base.mark_bar(color=ACCENT).encode(y=alt.Y("pct:Q", title="% of audience"), tooltip=["label", "pct"])
    text = base.mark_text(dy=-6, color=NAVY).encode(y="pct:Q", text=alt.Text("pct:Q", format=".0f"))
    return (bars + text).properties(height=230, title=title)


def show_table(df, **kw):
    """st.dataframe stretched to full width on every Streamlit version."""
    for extra in ({"width": "stretch"}, {"use_container_width": True}, {}):
        try:
            return st.dataframe(df, **kw, **extra)
        except TypeError:
            continue
        except StreamlitAPIException:
            continue


# ===================================================================== filter state
FILTER_KEYS = {  # session_state key -> default
    "f_platform": [], "f_media": [], "f_env": [], "f_geo": [], "f_cat": [], "f_lang": [],
    "f_aff": [], "f_gender": [], "f_age": [], "f_income": [], "f_cpm_basis": "Floor CPM", "f_minshare": 0,
}


def default_state():
    state = {k: (list(v) if isinstance(v, list) else v) for k, v in FILTER_KEYS.items()}
    state["f_cpm"] = tuple(st.session_state["cpm_bounds"])
    return state


def clear_filters():
    st.session_state.update(default_state())


def load_test_brief():
    """'Reach women 25–34 in metros, Hindi and English, on premium video, under ₹250 CPM.'"""
    opts = st.session_state["options"]
    lo, hi = st.session_state["cpm_bounds"]
    state = default_state()
    pick = lambda wanted, key: [w for w in wanted if w in opts[key]]
    state.update({
        "f_gender": pick(["Female"], "gender"), "f_age": pick(["25–34"], "age"),
        "f_geo": pick([GEO_METROS], "geo"), "f_lang": pick(["Hindi", "English"], "lang"),
        "f_media": pick(["Video"], "media"), "f_env": pick(["OTT", "CTV"], "env"),
        "f_cpm_basis": "Listed CPM", "f_cpm": (lo, min(250, hi)),
    })
    st.session_state.update(state)


def current_filters():
    s = st.session_state
    return {
        "platform": list(s["f_platform"]), "media_type": list(s["f_media"]), "environment": list(s["f_env"]),
        "geography": list(s["f_geo"]), "category": list(s["f_cat"]), "language": list(s["f_lang"]),
        "affinity": list(s["f_aff"]), "gender": list(s["f_gender"]), "age": list(s["f_age"]),
        "income": list(s["f_income"]), "cpm_range": tuple(s["f_cpm"]), "cpm_basis": s["f_cpm_basis"],
        "min_share": s["f_minshare"],
    }


def toggle_shortlist(name):
    current = list(st.session_state.get("shortlist", []))
    if name in current:
        current.remove(name)
    else:
        current.append(name)
    st.session_state["shortlist"] = current


def sidebar_filters(opts):
    """All filter widgets live inside ONE form: nothing changes until Apply, and no filter resets another."""
    lo, hi = st.session_state["cpm_bounds"]
    with st.sidebar.form("filters"):
        st.markdown("#### Inventory Filters")
        st.multiselect("Platform", opts["platform"], key="f_platform")
        st.multiselect("Media Type", opts["media"], key="f_media")
        st.multiselect("Environment", opts["env"], key="f_env")
        st.multiselect("Geography", opts["geo"], key="f_geo")
        st.multiselect("Content Category", opts["cat"], key="f_cat")
        st.multiselect("Language", opts["lang"], key="f_lang")
        st.radio("CPM range applies to", ["Floor CPM", "Listed CPM"], key="f_cpm_basis", horizontal=True)
        st.slider("CPM range (₹)", min_value=lo, max_value=hi, key="f_cpm")
        st.markdown("#### Audience Filters")
        st.multiselect("Affinity", opts["aff"], key="f_aff")
        st.multiselect("Gender", opts["gender"], key="f_gender")
        st.multiselect("Age Group", opts["age"], key="f_age")
        st.multiselect("Household Income", opts["income"], key="f_income",
                       help="Monthly household income: " + "; ".join(f"{k} {v}" for k, v in INCOME_RANGES.items()))
        st.slider("Minimum target-audience share (%)", 0, 60, key="f_minshare",
                  help="Only keep properties where the selected audience is at least this share of their users.")
        st.form_submit_button("Apply filters", type="primary")
        st.form_submit_button("Clear All", on_click=clear_filters)
        st.form_submit_button("Load test brief", on_click=load_test_brief,
                              help="Women 25–34 in metros, Hindi + English, premium video, under ₹250 CPM")
    st.sidebar.caption("Inside one filter: **OR** · Between filters: **AND**")


# ===================================================================== property detail
def render_detail(row, shortlist):
    name = row["property_name"]
    head, btn = st.columns([5, 1])
    head.markdown(f"### {name}")
    head.caption(f"Source type: {row['type']}" + (f" · merged from: {row['source_names']}" if row["n_source_rows"] > 1 else ""))
    btn.button("★ Remove from shortlist" if name in shortlist else "☆ Add to shortlist", key=f"sl_{name}",
               on_click=toggle_shortlist, args=(name,))

    m = row["meta"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total India monthly users", fmt_in(row["total_reach"]), m["total_reach"]["status"], delta_color="off")
    c2.metric("Est. Top 8 metro reach", fmt_in(row["metro_reach"]), f"Estimated · {row['metro_share']:.0%} of users", delta_color="off")
    c3.metric("CPM (listed)", "n/a" if pd.isna(row["cpm_inr"]) else f"₹{row['cpm_inr']:g}")
    c4.metric("Floor CPM (est.)", "n/a" if pd.isna(row["floor_cpm"]) else f"₹{row['floor_cpm']:g}", f"Confidence: {row['confidence']}", delta_color="off")

    for flag in row["flags"]:
        st.warning(flag, icon="⚠️")

    a, b = st.columns(2)
    a.markdown(
        f"**Platform:** {', '.join(row['platform'])}  \n**Environment:** {', '.join(row['environment'])}  \n"
        f"**Media type:** {', '.join(row['media_type'])}  \n**Content category:** {row['content_category']}")
    b.markdown(f"**Languages:** {', '.join(row['languages'])}  \n**Geography:** {', '.join(row['geography'])}  \n"
               f"**Affinities:** " + ", ".join(f"{k} ({v}%)" for k, v in row["affinities"].items()))

    st.markdown("##### Audience distribution (modelled estimates, not measured)")
    g1, g2, g3 = st.columns(3)
    g1.altair_chart(bar_chart(row["gender"], GENDERS, "Gender"))
    g2.altair_chart(bar_chart(row["age"], AGES, "Age"))
    g3.altair_chart(bar_chart(row["income"], INCOMES, "Household income"))

    counts = split_counts(row["total_reach"], row["gender"])
    gtab = pd.DataFrame({"Gender": list(counts) + ["Total"],
                         "Share %": list(row["gender"].values()) + [sum(row["gender"].values())],
                         "Estimated users": list(counts.values()) + [sum(counts.values())]})
    with st.expander("Gender user counts (add up to total reach)"):
        show_table(gtab, hide_index=True)

    if "target_reach" in row.index and (row["target_dims"] > 0 or row["target_basis"] != "Total India users"):
        st.markdown("##### Reach for the current filters (modelled)")
        r1, r2, r3 = st.columns(3)
        r1.metric("Estimated target reach", fmt_in(row["target_reach"]))
        r2.metric("Upper bound", fmt_in(row["target_upper"]), help="The audience cannot exceed this: smallest single share × base users.")
        r3.metric("Audience share", f"{row['target_share']:.1%}", f"Base: {row['target_basis']}", delta_color="off")
        st.caption("Assumes the selected gender/age/income/affinity shares are independent - see Method & Assumptions.")

    st.markdown("##### Status, method and confidence for every derived field")
    rows = []
    for key, label in DERIVED_FIELDS:
        val = {"total_reach": fmt_in(row["total_reach"]), "metro_reach": fmt_in(row["metro_reach"]),
               "floor_cpm": f"₹{row['floor_cpm']:g}" if pd.notna(row["floor_cpm"]) else "n/a",
               "content_category": row["content_category"]}.get(key)
        if val is None:
            v = row[key]
            val = ", ".join(v) if isinstance(v, list) else "; ".join(f"{k} {x}%" for k, x in v.items())
        rows.append({"Field": label, "Value": val, "Status": m[key]["status"],
                     "Method": m[key]["method"], "Confidence": m[key]["confidence"]})
    show_table(pd.DataFrame(rows), hide_index=True)

    with st.expander("Audit: original source values (never altered)"):
        st.write({"Source names": row["source_names"], "Source CSV rows": row["source_rows"],
                  "Original CPM (₹)": row["cpm_inr_original"], "Original monthly users": row["monthly_users_original"],
                  "CPM used": row["cpm_inr"], "Monthly users used": row["monthly_users"]})


# ===================================================================== explorer tab
def explorer_tab(df, filtered, f, full_range):
    n_active = len(active_filters(f, full_range))
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total properties", len(df))
    k2.metric("Matching properties", len(filtered))
    avg = filtered["cpm_inr"].mean() if len(filtered) else float("nan")
    k3.metric("Average CPM", "n/a" if pd.isna(avg) else f"₹{avg:,.0f}")
    total_reach = filtered["target_reach"].astype(float).sum() if len(filtered) else 0
    k4.metric("Estimated total reach", fmt_compact(total_reach) if len(filtered) else "0")
    if len(filtered):
        n_out = int(filtered["cpm_outlier"].sum())
        st.caption(f"Average CPM is the simple mean of listed CPMs (median ₹{filtered['cpm_inr'].median():,.0f})"
                   + (f"; it includes {n_out} flagged CPM outlier{'s' if n_out != 1 else ''}." if n_out else "."))
    st.caption("Estimated total reach = modelled target audience summed across matching properties. "
               "It is **not de-duplicated** (users of several properties are counted more than once) and is an estimate.")
    if n_active:
        st.caption("Active filters: " + " · ".join(FILTER_LABELS[k] for k in active_filters(f, full_range)))

    if filtered.empty:
        st.info("**No properties match this combination.**")
        tips = suggest_relaxations(df, f, full_range)
        if tips:
            st.markdown("Try loosening one of these filters:")
            for label, n in tips:
                st.markdown(f"- **{label}** - removing it would show **{n}** propert{'y' if n == 1 else 'ies'}")
        else:
            st.markdown("Removing any single filter is not enough. Use **Clear All** and add filters one at a time.")
        return

    # ----- sort + table
    numeric = {"Est. Target Reach": "target_reach", "Audience Share (%)": "target_pct", "CPM (₹)": "cpm_inr", "Floor CPM (₹)": "floor_cpm",
               "Total India Reach": "total_reach", "Top 8 Metro Reach": "metro_reach"}
    s1, s2, s3 = st.columns([2, 1, 3])
    sort_label = s1.selectbox("Sort by", list(numeric))
    ascending = s2.radio("Order", ["Descending", "Ascending"], horizontal=True) == "Ascending"
    shortlist = st.session_state.get("shortlist", [])
    filtered = filtered.assign(target_pct=(filtered["target_share"] * 100).round(1))
    shown = filtered.sort_values(numeric[sort_label], ascending=ascending, na_position="last").reset_index(drop=True)

    whole = lambda s: pd.to_numeric(s, errors="coerce").round().astype("Int64")
    table = pd.DataFrame({
        "★": ["★" if n in shortlist else "" for n in shown["property_name"]],
        "Property Name": shown["property_name"], "Type": shown["type"],
        "Platform": shown["platform"].map(", ".join), "Media Type": shown["media_type"].map(", ".join),
        "Environment": shown["environment"].map(", ".join), "Language": shown["languages"].map(", ".join),
        "Content Category": shown["content_category"],
        "CPM (₹)": shown["cpm_inr"], "Floor CPM (₹)": shown["floor_cpm"],
        "Total India Reach": whole(shown["total_reach"]), "Top 8 Metro Reach": whole(shown["metro_reach"]),
        "Est. Target Reach": whole(shown["target_reach"]), "Audience Share (%)": shown["target_pct"], "Confidence": shown["confidence"],
        "Warnings": shown["flags"].map(len),
    })
    cfg = {c: st.column_config.NumberColumn(c, format="%d") for c in
           ("Total India Reach", "Top 8 Metro Reach", "Est. Target Reach", "Warnings")}
    cfg["Audience Share (%)"] = st.column_config.NumberColumn("Audience Share (%)", format="%.1f")
    cfg["CPM (₹)"] = st.column_config.NumberColumn("CPM (₹)", format="%.0f")
    cfg["Floor CPM (₹)"] = st.column_config.NumberColumn("Floor CPM (₹)", format="%.0f")
    st.markdown("##### Inventory results - click a row to open its details")
    event = show_table(table, hide_index=True, column_config=cfg, on_select="rerun", selection_mode="single-row",
                       key="results_table")
    clicked = 0
    try:
        rows = event.selection.rows
        if rows and rows[0] < len(shown):
            clicked = int(rows[0])
    except AttributeError:
        pass

    export = flatten_for_export(shown)
    st.download_button("⬇ Download filtered results (CSV)", export.to_csv(index=False).encode("utf-8"),
                       file_name="spendoptix_filtered_inventory.csv", mime="text/csv")

    st.divider()
    choice = st.selectbox("Property detail", list(shown["property_name"]), index=clicked)
    render_detail(shown[shown["property_name"] == choice].iloc[0], shortlist)


# ===================================================================== shortlist + budget tab
def shortlist_tab(inv, filtered):
    st.markdown("##### Shortlist")
    st.multiselect("Shortlisted properties (also togglable from any property's detail panel)",
                   list(inv["property_name"]), key="shortlist")
    chosen = inv[inv["property_name"].isin(st.session_state["shortlist"])]
    if chosen.empty:
        st.info("Nothing shortlisted yet. Add properties here or from the detail panel in the Explorer tab.")
    else:
        show_table(pd.DataFrame({
            "Property": chosen["property_name"], "Environment": chosen["environment"].map(", ".join),
            "CPM (₹)": chosen["cpm_inr"], "Floor CPM (₹)": chosen["floor_cpm"],
            "Total India Reach": chosen["total_reach"].round().astype("Int64"), "Confidence": chosen["confidence"],
        }), hide_index=True)

    st.markdown("##### Budget calculator")
    st.latex(r"\text{Impressions} = \frac{\text{Budget}}{\text{CPM}} \times 1{,}000")
    b1, b2, b3 = st.columns(3)
    budget = b1.number_input("Budget (₹)", min_value=0, value=1_000_000, step=50_000)
    pool_name = b2.radio("Properties", ["Shortlist", "Current filtered results"], horizontal=True)
    mode = b3.radio("Budget use", ["Whole budget on each property", "Split equally"], horizontal=True)
    pool = chosen if pool_name == "Shortlist" else filtered
    if pool.empty:
        st.info("Select properties first (shortlist them, or apply filters that match something).")
        return
    pool = pool.copy()
    usable = pool[pool["cpm_inr"].notna() & (pool["cpm_inr"] > 0)]
    if len(usable) < len(pool):
        st.warning(f"{len(pool) - len(usable)} propert{'y has' if len(pool) - len(usable) == 1 else 'ies have'} "
                   "no valid CPM and cannot be budgeted.")
    if usable.empty:
        return
    spend = budget / len(usable) if mode == "Split equally" else budget
    out = pd.DataFrame({"Property": usable["property_name"], "Budget (₹)": spend, "CPM (₹)": usable["cpm_inr"]})
    out["Impressions"] = (out["Budget (₹)"] / out["CPM (₹)"] * 1000).round().astype("Int64")
    reach_col = "target_reach" if "target_reach" in usable.columns else "total_reach"
    out["Est. audience (monthly)"] = usable[reach_col].astype(float).round().astype("Int64")
    out["Impressions per est. user"] = (out["Impressions"].astype(float) / out["Est. audience (monthly)"].astype(float)).round(2)
    show_table(out, hide_index=True)
    if mode == "Split equally":
        st.metric("Total impressions", fmt_in(out["Impressions"].astype(float).sum()))
    st.caption("Uses the listed CPM (floor CPM is only an estimated negotiating floor). 'Impressions per est. user' "
               "is illustrative: it assumes every impression reaches the estimated audience.")


# ===================================================================== data quality + method tabs
def quality_tab(inv, log, n_raw, source_name):
    st.markdown(f"##### Data quality report - `{source_name}`")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Source rows", n_raw)
    q2.metric("Unique properties after merging", len(inv))
    q3.metric("Rows merged or dropped", n_raw - len(inv))
    q4.metric("Possibly non-Indian (excluded by default)", int(inv["is_non_indian"].sum()))
    if log.empty:
        st.success("No data-quality issues were detected.")
    else:
        counts = log["check"].value_counts().rename_axis("Check").reset_index(name="Count")
        show_table(counts, hide_index=True)
        sev = st.multiselect("Show severities", sorted(log["severity"].unique()), default=sorted(log["severity"].unique()))
        show_table(log[log["severity"].isin(sev)], hide_index=True)
        st.download_button("⬇ Download cleaning log (CSV)", log.to_csv(index=False).encode("utf-8"),
                           file_name="spendoptix_cleaning_log.csv", mime="text/csv")
    st.download_button("⬇ Download full cleaned dataset with audit columns (CSV)",
                       flatten_for_export(inv).to_csv(index=False).encode("utf-8"),
                       file_name="spendoptix_cleaned_inventory.csv", mime="text/csv")


def method_tab():
    st.markdown(f"""
##### What is original and what is estimated
* **Original (Known):** `property_name`, `type`, `cpm_inr`, `monthly_users` exactly as in the CSV. They are kept as text in the
  audit columns and are never overwritten. Where the `type` column clearly says App / OTT / CTV / Web, environment is
  mapped from it and labelled **Known**.
* **Estimated:** every other field. Each carries a **status**, a **method** and a **confidence** (High / Medium / Low).
  Audience splits are *model priors* by content category, adjusted for environment, language, words in the name (e.g. 'drama', 'live tv'), CPM rank and audience size.
  They are **not measured audience data** and can be wrong for an individual property.
* **Household income bands** (monthly): {"; ".join(f"{k} {v}" for k, v in INCOME_RANGES.items())}.
* **Top 8 metros** = {TOP8_METROS}. Other definitions exist; metro reach is `total users × estimated metro share`.
* Distributions (gender, age, income) always add to exactly 100 %. Gender user counts add to total reach.
  Floor CPM is never above the listed CPM. Missing user figures are replaced by a labelled estimate, so a live property never shows zero reach.

##### Filter behaviour
Several values inside one filter use **OR**; different filters use **AND**. Filters apply when you press **Apply filters**.
Gender/age/income/affinity change the *modelled audience reach*; the optional minimum-share slider also removes properties whose target
share is too small. Affinity also requires the property to carry that affinity tag.

##### The test brief
"Reach women 25–34 in metros, Hindi and English, on premium video, under ₹250 CPM" is loaded with **Load test brief**:
Female · 25–34 · Top 8 Metros · Hindi + English · Video · OTT + CTV (our reading of "premium video") · listed CPM ≤ ₹250.
You may prefer to also add Household Income = Premium; that is one extra click.

##### Reach assumptions""")
    for a in ASSUMPTIONS:
        st.markdown(f"* {a}")


# ===================================================================== main
def main():
    st.title("SpendOptix Inventory Explorer")
    st.caption("Discover Indian OTT, CTV, app and web advertising inventory. Original values are shown as given; "
               "all derived fields are **estimates** with a stated method and confidence.")

    csv_bytes, source_name, include_foreign, merge_types = get_csv_bytes()
    if csv_bytes is None:
        st.info("Upload the inventory CSV (columns `property_name, type, cpm_inr, monthly_users`) in the sidebar, "
                "or save it as `data/source_inventory.csv` and restart.")
        st.stop()
    try:
        inv_all, log, n_raw = build_dataset(csv_bytes, merge_types)
    except Exception as exc:                                    # unreadable / wrong columns
        st.error(f"Could not process the CSV: {exc}")
        st.stop()

    inv = inv_all if include_foreign else inv_all[~inv_all["is_non_indian"]].reset_index(drop=True)
    if inv.empty:
        st.warning("All properties were flagged as non-Indian. Tick the box in 'Data source' to include them.")
        st.stop()

    # reset filters whenever a different dataset is loaded
    sig = hashlib.md5(csv_bytes).hexdigest() + str(include_foreign) + str(merge_types)
    cpms = pd.concat([inv["cpm_inr"], inv["floor_cpm"]]).dropna()
    lo = int(math.floor(cpms.min())) if len(cpms) else 0
    hi = max(int(math.ceil(cpms.max())) if len(cpms) else 1000, lo + 1)
    st.session_state["cpm_bounds"] = (lo, hi)
    st.session_state["options"] = {
        "platform": present_options(inv, "platform", PLATFORMS), "media": present_options(inv, "media_type", MEDIA_TYPES),
        "env": present_options(inv, "environment", ENVIRONMENTS),
        "geo": present_options(inv, "geography", [GEO_NATIONAL, GEO_METROS], extra_sorted=True),
        "cat": present_options(inv, "content_category", CATEGORIES), "lang": present_options(inv, "languages", LANGUAGES),
        "aff": present_options(inv, "affinities", AFFINITIES), "gender": GENDERS, "age": AGES, "income": INCOMES,
    }
    if st.session_state.get("data_sig") != sig:
        st.session_state.update(default_state())
        st.session_state["data_sig"] = sig
        st.session_state["shortlist"] = []
    st.session_state["shortlist"] = [n for n in st.session_state.get("shortlist", []) if n in set(inv_all["property_name"])]

    sidebar_filters(st.session_state["options"])
    f = current_filters()
    full_range = (lo, hi)
    filtered = apply_filters(inv, f, full_range)

    flagged = int((inv["flags"].map(len) > 0).sum())
    if flagged:
        st.warning(f"{flagged} of {len(inv)} properties have data-quality warnings (merged variants, estimated users, "
                   "CPM outliers…). See the Data Quality tab.", icon="⚠️")

    t1, t2, t3, t4 = st.tabs(["Explorer", "Shortlist & Budget", "Data Quality", "Method & Assumptions"])
    with t1:
        explorer_tab(inv, filtered, f, full_range)
    with t2:
        shortlist_tab(inv_all, filtered)
    with t3:
        quality_tab(inv_all, log, n_raw, source_name)
    with t4:
        method_tab()


main()
