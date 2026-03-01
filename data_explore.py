"""
=============================================================
  Southern Company – UA Innovate 2026
  PHASE 1: Data Exploration & Profiling
=============================================================
  Run:  python explore_data.py
  Requires: pandas, openpyxl
  pip install pandas openpyxl
=============================================================
"""

import pandas as pd
import re
from pathlib import Path

# ── CONFIG ────────────────────────────────────────────────
FILE_PATH = "UAInnovateDataset-SoCo.xlsx"   # <── change if needed

TABS = {
    "SOLID":     "SOLID",
    "SOLID_LOC": "SOLID-Loc",
    "NA":        "NA",
    "PRIME_AP":  "PrimeAP",
    "PRIME_WLC": "PrimeWLC",
    "CAT_CTR":   "CatCtr",
    "DECOM":     "Decom",
    "MODEL":     "ModelData",
    "PRICING":   "Pricing",
}

SEP = "\n" + "=" * 65 + "\n"
sep = "\n" + "-" * 40 + "\n"

# ── HELPERS ───────────────────────────────────────────────

def section(title):
    print(SEP + f"  {title}" + SEP)

def subsection(title):
    print(sep + f"  {title}" + sep)

def profile_tab(df, name):
    """Generic profiling for any tab."""
    section(f"TAB: {name}  ({df.shape[0]:,} rows × {df.shape[1]} cols)")

    # Column types & null rates
    null_df = pd.DataFrame({
        "dtype":    df.dtypes.astype(str),
        "nulls":    df.isnull().sum(),
        "null_%":   (df.isnull().mean() * 100).round(1),
        "unique":   df.nunique(),
        "sample":   [df[c].dropna().iloc[0] if df[c].dropna().shape[0] else "ALL NULL"
                     for c in df.columns]
    })
    print(null_df.to_string())


def value_counts_top(df, col, n=10, label=None):
    label = label or col
    if col not in df.columns:
        print(f"  ⚠  Column '{col}' not found.")
        return
    vc = df[col].value_counts(dropna=False).head(n)
    print(f"\n  Top {n} values — {label}:")
    print(vc.to_string())


def parse_hostname(hostname):
    """Extract state_code and site_code from hostname."""
    if not isinstance(hostname, str) or len(hostname) < 5:
        return None, None
    return hostname[:2].upper(), hostname[2:5].upper()


# ── LOAD ALL TABS ─────────────────────────────────────────

section("LOADING ALL TABS")
dfs = {}
try:
    xl = pd.ExcelFile(FILE_PATH)
    print(f"  Sheets found: {xl.sheet_names}\n")
    for key, sheet in TABS.items():
        if sheet in xl.sheet_names:
            dfs[key] = pd.read_excel(xl, sheet_name=sheet, dtype=str)
            print(f"  ✓  {sheet:20s} → {dfs[key].shape[0]:>6,} rows, {dfs[key].shape[1]:>3} cols")
        else:
            print(f"  ✗  Sheet NOT FOUND: {sheet}")
except FileNotFoundError:
    print(f"\n  ❌  File not found: {FILE_PATH}")
    print("  Make sure the Excel file is in the same folder as this script.")
    raise SystemExit(1)


# ══════════════════════════════════════════════════════════
#  1. SOLID  –  Site Master
# ══════════════════════════════════════════════════════════
if "SOLID" in dfs:
    profile_tab(dfs["SOLID"], "SOLID")
    print(f"\n  Unique site codes : {dfs['SOLID']['Site Code'].nunique()}")
    print(f"  Unique states     : {dfs['SOLID']['State'].nunique()}")
    value_counts_top(dfs["SOLID"], "State", n=15)

if "SOLID_LOC" in dfs:
    profile_tab(dfs["SOLID_LOC"], "SOLID - Loc")
    missing_coords = dfs["SOLID_LOC"][
        dfs["SOLID_LOC"]["Latitude"].isnull() | dfs["SOLID_LOC"]["Longitude"].isnull()
    ].shape[0]
    print(f"\n  ⚠  Sites missing lat/long: {missing_coords}")
    value_counts_top(dfs["SOLID_LOC"], "Owner", n=10, label="Affiliate Owner")


# ══════════════════════════════════════════════════════════
#  2. NA  –  Network Automation (Switches / Routers / VGs)
# ══════════════════════════════════════════════════════════
if "NA" in dfs:
    df_na = dfs["NA"]
    profile_tab(df_na, "NA")

    subsection("Device Status distribution")
    value_counts_top(df_na, "Device Status")

    subsection("Device Vendor distribution")
    value_counts_top(df_na, "Device Vendor")

    subsection("Device Type distribution (pre-normalization)")
    value_counts_top(df_na, "Device Type", n=20)

    # Active / Cisco only
    active_cisco = df_na[
        (df_na["Device Status"].str.lower().str.strip() == "active") &
        (df_na["Device Vendor"].str.lower().str.strip() == "cisco")
    ]
    print(f"\n  Active + Cisco devices : {active_cisco.shape[0]:,}")
    print(f"  Rows removed (inactive/non-Cisco): {df_na.shape[0] - active_cisco.shape[0]:,}")

    subsection("Hostname parsing (State + Site Code)")
    df_na[["parsed_state", "parsed_site"]] = df_na["Host Name"].apply(
        lambda x: pd.Series(parse_hostname(x))
    )
    bad_hostnames = df_na[df_na["parsed_state"].isnull()]
    print(f"  Hostnames successfully parsed : {df_na['parsed_state'].notnull().sum():,}")
    print(f"  Hostnames failed to parse     : {bad_hostnames.shape[0]:,}")
    if not bad_hostnames.empty:
        print("  Sample bad hostnames:")
        print(bad_hostnames["Host Name"].head(10).to_string())
    value_counts_top(df_na, "parsed_state", n=15, label="State (from hostname)")
    value_counts_top(df_na, "parsed_site",  n=15, label="Top site codes (from hostname)")

    subsection("Serial Number — multi-value detection")
    # Common delimiters: comma, semicolon, newline
    multi_serial = df_na["Serial Number"].dropna().apply(
        lambda x: bool(re.search(r"[,;\n]", str(x)))
    )
    print(f"  Cells with multiple serials : {multi_serial.sum():,}")
    if multi_serial.sum() > 0:
        sample = df_na.loc[multi_serial[multi_serial].index[:3], "Serial Number"]
        print("  Sample multi-serial cells:")
        for v in sample:
            print(f"    {v}")

    subsection("Device Model — top 20 + match check preview")
    value_counts_top(df_na, "Device Model", n=20)


# ══════════════════════════════════════════════════════════
#  3. PrimeAP  –  Wireless Access Points (Prime)
# ══════════════════════════════════════════════════════════
if "PRIME_AP" in dfs:
    df_pap = dfs["PRIME_AP"]
    profile_tab(df_pap, "PrimeAP")

    subsection("Reachability (upTime > 0 = active)")
    df_pap["upTime_num"] = pd.to_numeric(df_pap["upTime"], errors="coerce")
    active_ap = df_pap[df_pap["upTime_num"] > 0]
    print(f"  Active (upTime > 0) : {active_ap.shape[0]:,}")
    print(f"  Inactive / null     : {df_pap.shape[0] - active_ap.shape[0]:,}")
    value_counts_top(df_pap, "model", n=10, label="AP Models")

    subsection("Hostname parsing (PrimeAP → 'name')")
    df_pap[["parsed_state", "parsed_site"]] = df_pap["name"].apply(
        lambda x: pd.Series(parse_hostname(x))
    )
    print(f"  Parsed successfully: {df_pap['parsed_state'].notnull().sum():,}")
    print(f"  Failed to parse    : {df_pap['parsed_state'].isnull().sum():,}")


# ══════════════════════════════════════════════════════════
#  4. PrimeWLC  –  Wireless LAN Controllers (Prime)
# ══════════════════════════════════════════════════════════
if "PRIME_WLC" in dfs:
    df_pwlc = dfs["PRIME_WLC"]
    profile_tab(df_pwlc, "PrimeWLC")

    subsection("Reachability distribution")
    value_counts_top(df_pwlc, "reachability")
    value_counts_top(df_pwlc, "productFamily", n=10, label="WLC Product Families")


# ══════════════════════════════════════════════════════════
#  5. CatCtr  –  Catalyst Center (APs + WLCs)
# ══════════════════════════════════════════════════════════
if "CAT_CTR" in dfs:
    df_cat = dfs["CAT_CTR"]
    profile_tab(df_cat, "CatCtr")

    subsection("Reachability distribution")
    value_counts_top(df_cat, "reachabilityStatus")

    subsection("Device family distribution")
    value_counts_top(df_cat, "family", n=15)

    subsection("Hostname parsing (CatCtr → 'hostname')")
    df_cat[["parsed_state", "parsed_site"]] = df_cat["hostname"].apply(
        lambda x: pd.Series(parse_hostname(x))
    )
    print(f"  Parsed successfully: {df_cat['parsed_state'].notnull().sum():,}")

    subsection("Duplicate check: CatCtr vs PrimeAP hostnames")
    if "PRIME_AP" in dfs:
        cat_names  = set(df_cat["hostname"].dropna().str.upper())
        prime_names = set(dfs["PRIME_AP"]["name"].dropna().str.upper())
        overlap = cat_names & prime_names
        print(f"  Hostnames in BOTH CatCtr and PrimeAP : {len(overlap):,}")
        if overlap:
            print("  Sample overlapping names:", list(overlap)[:5])

    subsection("Duplicate check: CatCtr vs PrimeWLC hostnames")
    if "PRIME_WLC" in dfs:
        wlc_names = set(dfs["PRIME_WLC"]["deviceName"].dropna().str.upper())
        overlap_wlc = cat_names & wlc_names
        print(f"  Hostnames in BOTH CatCtr and PrimeWLC: {len(overlap_wlc):,}")
        if overlap_wlc:
            print("  Sample overlapping names:", list(overlap_wlc)[:5])


# ══════════════════════════════════════════════════════════
#  6. DECOM  –  Sites to Exclude
# ══════════════════════════════════════════════════════════
if "DECOM" in dfs:
    df_decom = dfs["DECOM"]
    section(f"TAB: Decom  ({df_decom.shape[0]} sites scheduled for decommission)")
    print(df_decom.to_string(index=False))


# ══════════════════════════════════════════════════════════
#  7. ModelData  –  Lifecycle + Cost per Model
# ══════════════════════════════════════════════════════════
if "MODEL" in dfs:
    df_model = dfs["MODEL"]
    profile_tab(df_model, "ModelData")

    subsection("EoS / EoL date overview")
    for col in ["EoS", "EoL"]:
        if col in df_model.columns:
            parsed = pd.to_datetime(df_model[col], errors="coerce")
            print(f"\n  {col}:")
            print(f"    Parseable dates : {parsed.notnull().sum()}")
            print(f"    Null / unparsed : {parsed.isnull().sum()}")
            print(f"    Earliest        : {parsed.min()}")
            print(f"    Latest          : {parsed.max()}")

    subsection("In Scope distribution")
    value_counts_top(df_model, "In Scope?")

    subsection("Category distribution")
    value_counts_top(df_model, "Category")

    subsection("DNA licensing required?")
    value_counts_top(df_model, "DNA (Y/N)")

    subsection("Cost fields — null check")
    cost_cols = ["Device Cost", "DNA Cost", "Staging Cost", "Material Cost"]
    for c in cost_cols:
        if c in df_model.columns:
            nulls = df_model[c].isnull().sum()
            print(f"  {c:20s}: {nulls:>4} nulls")

    subsection("Model coverage check (NA devices vs ModelData)")
    if "NA" in dfs:
        na_models    = set(dfs["NA"]["Device Model"].dropna().str.strip().str.upper())
        model_models = set(df_model["Model"].dropna().str.strip().str.upper())
        matched   = na_models & model_models
        unmatched = na_models - model_models
        print(f"  Unique models in NA           : {len(na_models):,}")
        print(f"  Models matched in ModelData   : {len(matched):,}")
        print(f"  Models NOT in ModelData (gap) : {len(unmatched):,}")
        if unmatched:
            print("  Sample unmatched models:", list(unmatched)[:10])


# ══════════════════════════════════════════════════════════
#  8. SOLID ↔ Device Hostname Join Rate
# ══════════════════════════════════════════════════════════
section("JOIN RATE: Site Codes (from hostnames) vs SOLID")
if "SOLID" in dfs and "NA" in dfs:
    solid_sites = set(dfs["SOLID"]["Site Code"].dropna().str.strip().str.upper())

    for src_key, name_col, src_name in [
        ("NA",       "Host Name", "NA"),
        ("PRIME_AP", "name",      "PrimeAP"),
        ("PRIME_WLC","deviceName","PrimeWLC"),
        ("CAT_CTR",  "hostname",  "CatCtr"),
    ]:
        if src_key not in dfs:
            continue
        df_src = dfs[src_key]
        sites_from_host = df_src[name_col].dropna().apply(
            lambda x: x[2:5].upper() if isinstance(x, str) and len(x) >= 5 else None
        )
        matched   = sites_from_host[sites_from_host.isin(solid_sites)].shape[0]
        total     = sites_from_host.notnull().shape[0]
        unmatched_sites = set(sites_from_host.dropna()) - solid_sites
        print(f"\n  {src_name:10s}: {matched:,} / {total:,} matched "
              f"({100*matched/total:.1f}%)")
        print(f"             Unmatched site codes: {len(unmatched_sites):,}")
        if unmatched_sites:
            print(f"             Sample: {list(unmatched_sites)[:8]}")


# ══════════════════════════════════════════════════════════
#  9. SUMMARY SCORECARD
# ══════════════════════════════════════════════════════════
section("EXPLORATION SUMMARY SCORECARD")
print("""
  After running this script, you should now know:

  [ ] Total active + Cisco devices per source
  [ ] Percent of hostnames that parse correctly (state + site)
  [ ] How many devices exist in BOTH Prime and CatCtr (dedup scope)
  [ ] How many NA device types need normalization
  [ ] How many serial number cells need splitting
  [ ] Percent of device models that match ModelData (cost coverage)
  [ ] How many decom sites to exclude
  [ ] Which affiliates own the most devices
  [ ] EoS/EoL date range and null rates
  [ ] Sites missing lat/long coordinates

  ──────────────────────────────────────────────────────────
  Next step: data_pipeline.py  →  clean, merge, enrich, score
  ──────────────────────────────────────────────────────────
""")