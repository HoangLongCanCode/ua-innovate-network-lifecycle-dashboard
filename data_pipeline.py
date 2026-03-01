"""
=============================================================
  Southern Company – UA Innovate 2026
  PHASE 2: Data Pipeline  →  Master Device Table
=============================================================
  Run:  python data_pipeline.py
  Output: master_devices.csv
=============================================================
"""

import pandas as pd
import re
from pathlib import Path
from datetime import datetime

# ── CONFIG ────────────────────────────────────────────────
FILE_PATH  = "UAInnovateDataset-SoCo.xlsx"
OUTPUT_CSV = "master_devices.csv"
TODAY      = pd.Timestamp(datetime.today().date())

TABS = {
    "SOLID":     "SOLID",
    "SOLID_LOC": "SOLID-Loc",
    "NA":        "NA",
    "PRIME_AP":  "PrimeAP",
    "PRIME_WLC": "PrimeWLC",
    "CAT_CTR":   "CatCtr",
    "DECOM":     "Decom",
    "MODEL":     "ModelData",
}

# NA Device Type normalization map
DEVICE_TYPE_MAP = {
    "switch":              "Switch",
    "l3switch":            "Switch",
    "application switch":  "Switch",
    "virtual switch":      "Switch",
    "router":              "Router",
    "voice gateway":       "Voice Gateway",
    # wireless → will be removed/overridden anyway, but map for safety
    "wireless controller": "Switch",   # will be dropped later
    "wirelesslc":          "Switch",   # will be dropped later
    # out of scope → will be filtered
    "firewall":            None,
    "virtual firewall":    None,
}

# Risk tier thresholds (months from today)
RISK_TIERS = {
    "Critical": ("past_eol",),
    "High":     ("past_eos",),
    "Medium":   (0, 12),     # months until EoS
    "Low":      (12, 24),
    "Healthy":  (24, 9999),
}

SEP = "\n" + "=" * 65 + "\n"
sep = "\n" + "-" * 40 + "\n"

def section(t):  print(SEP + f"  {t}" + SEP)
def sub(t):      print(sep + f"  {t}" + sep)


# ══════════════════════════════════════════════════════════
#  LOAD
# ══════════════════════════════════════════════════════════
section("STEP 0 — Load all tabs")
xl  = pd.ExcelFile(FILE_PATH)

# Load all tabs as strings EXCEPT ModelData — its EoS/EoL columns are
# real Excel date cells that must be parsed natively by openpyxl.
# Using dtype=str on ModelData converts dates to raw integer serials.
dfs = {}
for k, v in TABS.items():
    if v not in xl.sheet_names:
        continue
    if k == "MODEL":
        dfs[k] = pd.read_excel(xl, sheet_name=v)  # read natively so dates parse correctly
    else:
        dfs[k] = pd.read_excel(xl, sheet_name=v, dtype=str)

print("  Loaded:", {k: dfs[k].shape for k in dfs})


# ══════════════════════════════════════════════════════════
#  HELPER — hostname parser
# ══════════════════════════════════════════════════════════
def parse_host(hostname):
    if not isinstance(hostname, str) or len(hostname) < 5:
        return None, None
    return hostname[:2].upper(), hostname[2:5].upper()


# ══════════════════════════════════════════════════════════
#  STEP 1 — Build DECOM exclusion set
# ══════════════════════════════════════════════════════════
section("STEP 1 — Decom site exclusion set")
decom_sites = set(
    dfs["DECOM"]["Site Cd"].dropna().str.strip().str.upper()
)
print(f"  Decom sites to exclude: {decom_sites}")


# ══════════════════════════════════════════════════════════
#  STEP 2 — Process NA
# ══════════════════════════════════════════════════════════
section("STEP 2 — Process NA (Switches / Routers / Voice Gateways)")

na = dfs["NA"].copy()

# 2a. Active only
na = na[na["Device Status"].str.strip().str.lower() == "active"]
print(f"  After active filter      : {len(na):,}")

# 2b. Cisco only (already all Cisco, but enforce)
na = na[na["Device Vendor"].str.strip().str.lower() == "cisco"]
print(f"  After Cisco filter       : {len(na):,}")

# 2c. Normalize Device Type
na["Device Type Norm"] = (
    na["Device Type"].str.strip().str.lower()
    .map(DEVICE_TYPE_MAP)
)
# Drop out-of-scope types (None mapped = Firewall etc.)
before = len(na)
na = na[na["Device Type Norm"].notna()]
print(f"  After removing firewalls : {len(na):,}  (dropped {before - len(na)})")

# 2d. Parse hostname → state + site
na[["state_code", "site_code"]] = na["Host Name"].apply(
    lambda x: pd.Series(parse_host(x))
)

# 2e. Exclude decom sites
before = len(na)
na = na[~na["site_code"].isin(decom_sites)]
print(f"  After decom exclusion    : {len(na):,}  (dropped {before - len(na)})")

# 2f. Split multi-serial rows  (delimiter: comma or semicolon)
def split_serials(row):
    serials = re.split(r"[,;]", str(row["Serial Number"]))
    serials = [s.strip() for s in serials if s.strip()]
    if len(serials) <= 1:
        return [row]
    rows = []
    for s in serials:
        r = row.copy()
        r["Serial Number"] = s
        rows.append(r)
    return rows

sub("Splitting multi-serial rows")
before = len(na)
expanded = []
for _, row in na.iterrows():
    expanded.extend(split_serials(row))
na = pd.DataFrame(expanded).reset_index(drop=True)
print(f"  Rows before split: {before:,}  →  after: {len(na):,}  (+{len(na)-before:,} devices)")

# 2g. Standardize columns
na_clean = pd.DataFrame({
    "hostname":      na["Host Name"],
    "ip":            na["Device IP"],
    "device_type":   na["Device Type Norm"],
    "model":         na["Device Model"],
    "serial":        na["Serial Number"],
    "sw_version":    na["Software Version"],
    "state_code":    na["state_code"],
    "site_code":     na["site_code"],
    "source":        "NA",
})
print(f"\n  NA clean shape: {na_clean.shape}")


# ══════════════════════════════════════════════════════════
#  STEP 3 — Process CatCtr (source of truth for wireless)
# ══════════════════════════════════════════════════════════
section("STEP 3 — Process CatCtr (APs + WLCs)")

cat = dfs["CAT_CTR"].copy()

# 3a. Reachable only
cat = cat[cat["reachabilityStatus"].str.strip().str.lower().isin(
    ["reachable", "ping reachable"]
)]
print(f"  After reachability filter: {len(cat):,}")

# 3b. Parse hostname
cat[["state_code", "site_code"]] = cat["hostname"].apply(
    lambda x: pd.Series(parse_host(x))
)

# 3c. Exclude decom sites
before = len(cat)
cat = cat[~cat["site_code"].isin(decom_sites)]
print(f"  After decom exclusion    : {len(cat):,}  (dropped {before - len(cat)})")

# 3d. Normalize family → device_type
family_map = {
    "unified ap":          "Access Point",
    "switches and hubs":   "Switch",
    "routers":             "Router",
    "wireless controller": "Wireless Controller",
    "managed":             "Switch",
}
cat["device_type"] = cat["family"].str.strip().str.lower().map(family_map).fillna("Unknown")

# 3e. Standardize columns
cat_clean = pd.DataFrame({
    "hostname":    cat["hostname"],
    "ip":          cat["dnsResolvedManagementAddress"],
    "device_type": cat["device_type"],
    "model":       cat["platformId"],
    "serial":      cat["serialNumber"],
    "sw_version":  cat["softwareVersion"],
    "state_code":  cat["state_code"],
    "site_code":   cat["site_code"],
    "source":      "CatCtr",
})
print(f"\n  CatCtr clean shape: {cat_clean.shape}")


# ══════════════════════════════════════════════════════════
#  STEP 4 — Process PrimeAP  (exclude CatCtr duplicates)
# ══════════════════════════════════════════════════════════
section("STEP 4 — Process PrimeAP (remove CatCtr duplicates)")

pap = dfs["PRIME_AP"].copy()

# 4a. Active only (upTime > 0)
pap["upTime_num"] = pd.to_numeric(pap["upTime"], errors="coerce")
pap = pap[pap["upTime_num"] > 0]
print(f"  After active filter      : {len(pap):,}")

# 4b. Parse hostname
pap[["state_code", "site_code"]] = pap["name"].apply(
    lambda x: pd.Series(parse_host(x))
)

# 4c. Exclude decom sites
before = len(pap)
pap = pap[~pap["site_code"].isin(decom_sites)]
print(f"  After decom exclusion    : {len(pap):,}  (dropped {before - len(pap)})")

# 4d. Remove duplicates that exist in CatCtr
cat_hostnames = set(cat_clean["hostname"].dropna().str.upper())
before = len(pap)
pap = pap[~pap["name"].str.upper().isin(cat_hostnames)]
print(f"  After removing CatCtr dupes: {len(pap):,}  (dropped {before - len(pap)})")

# 4e. Standardize columns
pap_clean = pd.DataFrame({
    "hostname":    pap["name"],
    "ip":          pap["ipAddress"],
    "device_type": "Access Point",
    "model":       pap["model"],
    "serial":      pap["serialNumber"],
    "sw_version":  pap["softwareVersion"],
    "state_code":  pap["state_code"],
    "site_code":   pap["site_code"],
    "source":      "PrimeAP",
})
print(f"\n  PrimeAP clean shape: {pap_clean.shape}")


# ══════════════════════════════════════════════════════════
#  STEP 5 — Process PrimeWLC  (exclude CatCtr duplicates)
# ══════════════════════════════════════════════════════════
section("STEP 5 — Process PrimeWLC (remove CatCtr duplicates)")

pwlc = dfs["PRIME_WLC"].copy()

# 5a. Reachable only
pwlc = pwlc[pwlc["reachability"].str.strip().str.upper() == "REACHABLE"]
print(f"  After reachability filter: {len(pwlc):,}")

# 5b. Parse hostname
pwlc[["state_code", "site_code"]] = pwlc["deviceName"].apply(
    lambda x: pd.Series(parse_host(x))
)

# 5c. Exclude decom
before = len(pwlc)
pwlc = pwlc[~pwlc["site_code"].isin(decom_sites)]
print(f"  After decom exclusion    : {len(pwlc):,}  (dropped {before - len(pwlc)})")

# 5d. Remove CatCtr duplicates (exploration showed 0, but enforce anyway)
before = len(pwlc)
pwlc = pwlc[~pwlc["deviceName"].str.upper().isin(cat_hostnames)]
print(f"  After removing CatCtr dupes: {len(pwlc):,}  (dropped {before - len(pwlc)})")

# 5e. Standardize columns
pwlc_clean = pd.DataFrame({
    "hostname":    pwlc["deviceName"],
    "ip":          pwlc["ipAddress"],
    "device_type": "Wireless Controller",
    "model":       pwlc["manufacturer_part_partNumber"],
    "serial":      pwlc["manufacturer_part_serialNumber"],
    "sw_version":  pwlc["softwareVersion"],
    "state_code":  pwlc["state_code"],
    "site_code":   pwlc["site_code"],
    "source":      "PrimeWLC",
})
print(f"\n  PrimeWLC clean shape: {pwlc_clean.shape}")


# ══════════════════════════════════════════════════════════
#  STEP 6 — Remove wireless devices from NA
#           (APs and WLCs are owned by CatCtr/Prime)
# ══════════════════════════════════════════════════════════
section("STEP 6 — Remove wireless types from NA")

wireless_types = {"wireless controller"}
before = len(na_clean)
na_clean = na_clean[
    ~na_clean["device_type"].str.lower().isin(wireless_types)
]
print(f"  NA after wireless removal: {len(na_clean):,}  (dropped {before - len(na_clean)})")


# ══════════════════════════════════════════════════════════
#  STEP 7 — Union all sources into master device table
# ══════════════════════════════════════════════════════════
section("STEP 7 — Union into master device table")

master = pd.concat(
    [na_clean, cat_clean, pap_clean, pwlc_clean],
    ignore_index=True
)
print(f"  Total devices (pre-enrichment): {len(master):,}")
print(f"  Source breakdown:\n{master['source'].value_counts().to_string()}")
print(f"  Device type breakdown:\n{master['device_type'].value_counts().to_string()}")


# ══════════════════════════════════════════════════════════
#  STEP 8 — Join SOLID + SOLID-Loc (location enrichment)
# ══════════════════════════════════════════════════════════
section("STEP 8 — Join site location data")

solid = dfs["SOLID"][["Site Code", "Site Name", "City", "State", "Zip"]].copy()
solid.columns = ["site_code", "site_name", "city", "state", "zip"]
solid["site_code"] = solid["site_code"].str.strip().str.upper()

solid_loc = dfs["SOLID_LOC"][["Site Code", "Latitude", "Longitude",
                               "PhysicalAddressCounty", "Owner", "Call Group"]].copy()
solid_loc.columns = ["site_code", "latitude", "longitude", "county", "affiliate", "call_group"]
solid_loc["site_code"] = solid_loc["site_code"].str.strip().str.upper()

# Merge SOLID tabs together
site_ref = solid.merge(solid_loc, on="site_code", how="left")

# Join onto master
before = len(master)
master = master.merge(site_ref, on="site_code", how="left")
unmatched = master["site_name"].isnull().sum()
print(f"  Total rows         : {len(master):,}")
print(f"  Matched to a site  : {len(master) - unmatched:,}")
print(f"  Unmatched (no site): {unmatched:,}")


# ══════════════════════════════════════════════════════════
#  STEP 9 — Join ModelData (lifecycle + cost enrichment)
# ══════════════════════════════════════════════════════════
section("STEP 9 — Join ModelData (lifecycle + cost)")

model_cols = [
    "Model", "Model Parent", "EoS", "EoL", "Category",
    "In Scope?", "Repl Device", "DNA (Y/N)", "DNA Part Number",
    "Labor Cost", "Device Cost", "DNA Cost",
    "Staging Cost", "Material Cost", "Tax&OH"
]
model_data = dfs["MODEL"][model_cols].copy()
model_data.columns = [
    "model", "model_parent", "eos_date", "eol_date", "category",
    "in_scope", "repl_device", "dna_required", "dna_part_number",
    "labor_cost", "device_cost", "dna_cost",
    "staging_cost", "material_cost", "tax_oh"
]
# ── Dates already parsed natively by pandas ──────────────
for col in ["eos_date", "eol_date"]:
    model_data[col] = pd.to_datetime(model_data[col], errors="coerce")

print(f"  EoS sample : {model_data['eos_date'].dropna().head(3).tolist()}")
print(f"  EoL sample : {model_data['eol_date'].dropna().head(3).tolist()}")
print(f"  EoS non-null: {model_data['eos_date'].notnull().sum()} / {len(model_data)}")

# ── Numeric costs ──────────────────────────────────────────
for col in ["labor_cost", "device_cost", "dna_cost", "staging_cost", "material_cost"]:
    model_data[col] = pd.to_numeric(model_data[col], errors="coerce")

# ── Normalize model strings ────────────────────────────────
def norm(s):
    if pd.isna(s): return ""
    return str(s).strip().upper()

model_data["model_key"]    = model_data["model"].apply(norm)
model_data["model_parent"] = model_data["model_parent"].apply(norm)

exact_keys = set(model_data["model_key"]) - {"", "NAN"}

# parent → model_key (first match wins)
parent_to_key = {}
for _, row in model_data.iterrows():
    pk, mk = row["model_parent"], row["model_key"]
    if pk and pk not in ("", "NAN") and pk not in parent_to_key:
        parent_to_key[pk] = mk

substr_keys = sorted(exact_keys, key=len, reverse=True)

def resolve_model_key(model_str):
    s = norm(model_str)
    if not s or s == "NAN":
        return None, "unmatched"
    if s in exact_keys:
        return s, "exact"
    parts = s.split("-")
    for i in range(len(parts), 0, -1):
        c = "-".join(parts[:i])
        if c in parent_to_key:
            return parent_to_key[c], "parent"
    if s in parent_to_key:
        return parent_to_key[s], "parent"
    for key in substr_keys:
        if key and key in s:
            return key, "substring"
    return None, "unmatched"

master["model_upper"] = master["model"].apply(norm)
results = master["model_upper"].map(resolve_model_key)
master["resolved_key"] = [r[0] for r in results]
master["match_tier"]   = [r[1] for r in results]

print(f"  Match tier breakdown:")
print(master["match_tier"].value_counts().to_string())

# ── Single clean merge (preserves Timestamps) ─────────────
enrich_cols = [
    "model_key", "model_parent", "eos_date", "eol_date", "category",
    "in_scope", "repl_device", "dna_required", "dna_part_number",
    "labor_cost", "device_cost", "dna_cost",
    "staging_cost", "material_cost", "tax_oh"
]
md_for_merge = model_data[enrich_cols].drop_duplicates(subset=["model_key"])

master = master.merge(
    md_for_merge,
    left_on="resolved_key",
    right_on="model_key",
    how="left"
)
master.drop(columns=["model_key", "model_upper", "resolved_key"], errors="ignore", inplace=True)

# ── Filter: only in-scope categories per glossary ─────────
# LAN, WLAN, VG are in scope. ISE is both. All others excluded.
IN_SCOPE_CATEGORIES = {"LAN", "WLAN", "VG", "ISE"}
before = len(master)
# Only filter rows that HAVE a category (unmatched devices kept)
has_category = master["category"].notna()
wrong_category = has_category & ~master["category"].str.upper().str.strip().isin(IN_SCOPE_CATEGORIES)
master = master[~wrong_category]
print(f"  Category filter: removed {before - len(master):,} out-of-scope devices "
      f"(Sec/SD-WAN, VOICE, etc.)")
print(f"  Remaining: {len(master):,}")

# Ensure dtypes survived the merge
master["eos_date"] = pd.to_datetime(master["eos_date"], errors="coerce")
master["eol_date"] = pd.to_datetime(master["eol_date"], errors="coerce")
for col in ["labor_cost", "device_cost", "dna_cost", "staging_cost", "material_cost"]:
    master[col] = pd.to_numeric(master[col], errors="coerce")

matched   = master["eos_date"].notnull().sum()
unmatched = master["eos_date"].isnull().sum()
print(f"  Devices with lifecycle data    : {matched:,}")
print(f"  Devices WITHOUT lifecycle data : {unmatched:,}")
if master["eos_date"].notnull().any():
    print(f"  EoS range : {master['eos_date'].min().date()} → {master['eos_date'].max().date()}")
    print(f"  EoL range : {master['eol_date'].min().date()} → {master['eol_date'].max().date()}")

# ══════════════════════════════════════════════════════════
#  STEP 10 — Lifecycle Risk Classification
# ══════════════════════════════════════════════════════════
section("STEP 10 — Lifecycle risk classification")

def classify_risk(row):
    eol = row["eol_date"]
    eos = row["eos_date"]

    if pd.isnull(eos) and pd.isnull(eol):
        return "Unknown"

    if pd.notnull(eol) and TODAY > eol:
        return "Critical"      # past End of Life

    if pd.notnull(eos) and TODAY > eos:
        return "High"          # past End of Sale, approaching EoL

    # Months until EoS
    if pd.notnull(eos):
        months_to_eos = (eos - TODAY).days / 30.44
        if months_to_eos <= 12:
            return "Medium"    # EoS within 12 months
        elif months_to_eos <= 24:
            return "Low"       # EoS within 24 months
        else:
            return "Healthy"

    return "Unknown"

master["risk_tier"] = master.apply(classify_risk, axis=1)

print(f"\n  Risk Tier distribution:")
print(master["risk_tier"].value_counts().to_string())


# ══════════════════════════════════════════════════════════
#  STEP 11 — Cost per device (total refresh cost)
# ══════════════════════════════════════════════════════════
section("STEP 11 — Total refresh cost per device")

# material_cost already includes Device + DNA + Staging + Tax&OH
# total_cost = material_cost + labor_cost
master["total_refresh_cost"] = (
    pd.to_numeric(master["material_cost"], errors="coerce").fillna(0) +
    pd.to_numeric(master["labor_cost"],    errors="coerce").fillna(0)
)

total_portfolio_cost = master["total_refresh_cost"].sum()
critical_cost = master.loc[
    master["risk_tier"] == "Critical", "total_refresh_cost"
].sum()

print(f"  Total portfolio refresh cost  : ${total_portfolio_cost:>15,.2f}")
print(f"  Critical devices refresh cost : ${critical_cost:>15,.2f}")


# ══════════════════════════════════════════════════════════
#  STEP 12 — Exception flag column
# ══════════════════════════════════════════════════════════
section("STEP 12 — Exception flag")

# Pre-populate known exceptions: decom sites already excluded.
# This column allows planners to manually flag devices to skip.
master["exception_flag"]   = False
master["exception_reason"] = ""

# Example: devices with no site match flagged as exceptions
master.loc[master["site_name"].isnull(), "exception_flag"]   = True
master.loc[master["site_name"].isnull(), "exception_reason"] = "Site code not in SOLID"

print(f"  Devices flagged as exceptions: {master['exception_flag'].sum():,}")


# ══════════════════════════════════════════════════════════
#  STEP 13 — Final column selection & export
# ══════════════════════════════════════════════════════════
section("STEP 13 — Export master_devices.csv")

output_cols = [
    # Identity
    "hostname", "serial", "ip", "source",
    # Classification
    "device_type", "model", "model_parent", "category",
    # Location
    "state_code", "site_code", "site_name", "city",
    "state", "zip", "county", "latitude", "longitude",
    "affiliate", "call_group",
    # Lifecycle
    "eos_date", "eol_date", "risk_tier",
    "in_scope", "repl_device", "dna_required", "dna_part_number",
    # Cost
    "labor_cost", "device_cost", "dna_cost",
    "staging_cost", "tax_oh", "material_cost", "total_refresh_cost",
    # Software
    "sw_version",
    # Exception
    "exception_flag", "exception_reason",
]

# Keep only columns that exist
output_cols = [c for c in output_cols if c in master.columns]
final = master[output_cols].copy()

final.to_csv(OUTPUT_CSV, index=False)
print(f"  ✓  Saved → {OUTPUT_CSV}")
print(f"  Final shape: {final.shape[0]:,} rows × {final.shape[1]} cols")


# ══════════════════════════════════════════════════════════
#  SUMMARY
# ══════════════════════════════════════════════════════════
section("PIPELINE COMPLETE — SUMMARY")
print(f"""
  Source device counts fed in:
    NA (active Cisco, split serials) : {len(na_clean):>7,}
    CatCtr (reachable)               : {len(cat_clean):>7,}
    PrimeAP (active, deduped)        : {len(pap_clean):>7,}
    PrimeWLC (reachable, deduped)    : {len(pwlc_clean):>7,}

  Master device table                : {len(final):>7,}

  Risk breakdown:
{master['risk_tier'].value_counts().to_string()}

  Total estimated refresh cost  : ${total_portfolio_cost:>15,.2f}
  Critical devices cost         : ${critical_cost:>15,.2f}

  Output file: {OUTPUT_CSV}
  ──────────────────────────────────────────────────────
  Next step: dashboard.py  →  visualize master_devices.csv
  ──────────────────────────────────────────────────────
""")