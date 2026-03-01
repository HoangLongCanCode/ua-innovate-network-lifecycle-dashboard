"""
=============================================================
  Southern Company – UA Innovate 2026
  DASHBOARD  →  Network Equipment Lifecycle Analysis
=============================================================
  Run:  streamlit run dashboard.py
  Requires: master_devices.csv + master_devices_ml.csv
  Install:  pip install streamlit plotly pandas scikit-learn joblib
=============================================================
"""

import os
import re
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── PAGE CONFIG ───────────────────────────────────────────
st.set_page_config(
    page_title="SoCo Network Lifecycle",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');

  html, body, [class*="css"] {
      font-family: 'IBM Plex Sans', sans-serif;
      background-color: #f5f7fa;
      color: #1a1f2e;
  }
  .stApp { background-color: #f5f7fa; }
  [data-testid="stSidebar"] {
      background-color: #ffffff;
      border-right: 1px solid #d0d7de;
  }
  .kpi-card {
      background: #ffffff;
      border: 1px solid #d0d7de;
      border-radius: 8px;
      padding: 18px 20px;
      position: relative;
      overflow: hidden;
      height: 100%;
  }
  .kpi-card::before {
      content: '';
      position: absolute;
      top: 0; left: 0; right: 0;
      height: 3px;
  }
  .kpi-card.critical::before { background: #f85149; }
  .kpi-card.high::before     { background: #e3b341; }
  .kpi-card.cost::before     { background: #0969da; }
  .kpi-card.total::before    { background: #3fb950; }
  .kpi-card.purple::before   { background: #8250df; }
  .kpi-label {
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 0.1em;
      text-transform: uppercase;
      color: #6e7781;
      margin-bottom: 6px;
  }
  .kpi-value {
      font-family: 'IBM Plex Mono', monospace;
      font-size: 26px;
      font-weight: 600;
      line-height: 1.1;
      color: #1a1f2e;
  }
  .kpi-sub { font-size: 11px; color: #6e7781; margin-top: 5px; }
  .section-header {
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: #0969da;
      border-bottom: 2px solid #e8ecf0;
      padding-bottom: 6px;
      margin-bottom: 14px;
  }
  .insight-box {
      background: #ffffff;
      border: 1px solid #d0d7de;
      border-left: 4px solid #0969da;
      border-radius: 6px;
      padding: 12px 16px;
      margin-bottom: 16px;
      font-size: 13px;
      color: #1a1f2e;
  }
  .result-card {
      background: #f6f8fa;
      border: 1px solid #d0d7de;
      border-radius: 8px;
      padding: 18px;
      text-align: center;
  }
  .confidence-box {
      background: #ffffff;
      border: 1px solid #d0d7de;
      border-radius: 8px;
      padding: 20px;
  }
</style>
""", unsafe_allow_html=True)

# ── COLORS & THEME ────────────────────────────────────────
RISK_COLORS = {
    "Critical": "#f85149",
    "High":     "#e3b341",
    "Medium":   "#f0883e",
    "Low":      "#0969da",
    "Healthy":  "#3fb950",
    "Unknown":  "#c9d1d9",
}
PRIORITY_COLORS = {
    "P1 - Immediate": "#f85149",
    "P2 - Urgent":    "#e3b341",
    "P3 - Planned":   "#a0aab4",
    "P4 - Monitor":   "#0969da",
    "P5 - Healthy":   "#3fb950",
}
PLOTLY_BASE = dict(
    paper_bgcolor="#ffffff",
    plot_bgcolor="#ffffff",
    font=dict(family="IBM Plex Sans", color="#1a1f2e", size=12),
    margin=dict(l=16, r=16, t=40, b=16),
)

def theme(**overrides):
    merged = dict(PLOTLY_BASE)
    for k, v in overrides.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = {**merged[k], **v}
        else:
            merged[k] = v
    return merged

def kpi(col, cls, label, val, sub):
    with col:
        st.markdown(f"""<div class="kpi-card {cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{val}</div>
            <div class="kpi-sub">{sub}</div>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
#  DATA LOADING
# ══════════════════════════════════════════════════════════
def _clean_base(df):
    df["eos_date"] = pd.to_datetime(df["eos_date"], errors="coerce")
    df["eol_date"] = pd.to_datetime(df["eol_date"], errors="coerce")
    for c in ["total_refresh_cost","latitude","longitude"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["total_refresh_cost"] = df["total_refresh_cost"].fillna(0)
    for c in ["risk_tier","affiliate","device_type","category","source"]:
        df[c] = df[c].fillna("Unknown")
    return df

def _clean_ml(ml):
    ml["eos_date"] = pd.to_datetime(ml["eos_date"], errors="coerce")
    ml["eol_date"] = pd.to_datetime(ml["eol_date"], errors="coerce")
    for c in ["total_refresh_cost","priority_score","prediction_confidence",
              "latitude","longitude"]:
        ml[c] = pd.to_numeric(ml[c], errors="coerce")
    ml["total_refresh_cost"]    = ml["total_refresh_cost"].fillna(0)
    ml["priority_score"]        = ml["priority_score"].fillna(0)
    ml["prediction_confidence"] = ml["prediction_confidence"].fillna(0)
    for c in ["risk_tier","predicted_risk_tier","affiliate",
              "device_type","category","source"]:
        ml[c] = ml[c].fillna("Unknown")
    return ml

@st.cache_data
def load_base():
    df = pd.read_csv("master_devices.csv", keep_default_na=False, na_values=[""])
    return _clean_base(df)

@st.cache_data
def load_ml():
    if not os.path.exists("master_devices_ml.csv"):
        return None
    ml = pd.read_csv("master_devices_ml.csv", keep_default_na=False, na_values=[""])
    return _clean_ml(ml)

@st.cache_data
def load_base_from_upload(file_bytes):
    """Load and clean base data from an uploaded Excel file."""
    import io
    xls = pd.ExcelFile(io.BytesIO(file_bytes))
    # Try to find the main sheet — prefer 'NA', 'Devices', or just take first sheet
    sheet = xls.sheet_names[0]
    for candidate in ["NA", "Devices", "Sheet1", "Data"]:
        if candidate in xls.sheet_names:
            sheet = candidate
            break
    df = xls.parse(sheet, keep_default_na=False, na_values=[""])
    # Normalise column names to lowercase with underscores
    df.columns = [c.strip().lower().replace(" ", "_").replace("-", "_") for c in df.columns]
    return _clean_base(df)

@st.cache_resource
def load_models():
    try:
        import joblib
        clf      = joblib.load("models/risk_classifier.joblib")
        encoders = joblib.load("models/label_encoders.joblib")
        feat     = joblib.load("models/feature_cols.joblib")
        return clf, encoders, feat
    except Exception:
        return None, None, None

# ── FILE UPLOADER (sidebar) — falls back to org dataset if nothing uploaded ──
# This is rendered early so the upload state is available to all tabs
with st.sidebar:
    st.markdown("---")
    st.markdown("### 📂 Data Source")
    uploaded_file = st.file_uploader(
        "Upload your Excel inventory file",
        type=["xlsx", "xls"],
        help="Drop your network inventory Excel file here. "
             "Leave blank to use the default Southern Company dataset.",
        key="data_uploader",
    )
    if uploaded_file is not None:
        try:
            df = load_base_from_upload(uploaded_file.read())
            ml_df = None  # ML predictions require re-running ml_pipeline.py on new data
            st.success(f"✅ Loaded **{len(df):,}** devices from uploaded file.")
            st.caption("ML predictions unavailable for custom uploads. "
                       "Run `ml_pipeline.py` on the new file to enable them.")
        except Exception as e:
            st.error(f"Failed to load file: {e}")
            df    = load_base()
            ml_df = load_ml()
    else:
        df    = load_base()
        ml_df = load_ml()

clf, encoders, feature_cols = load_models()


# ══════════════════════════════════════════════════════════
#  SIDEBAR — FILTERS
# ══════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚡ SoCo Lifecycle")
    st.markdown("**UA Innovate 2026**")
    st.markdown("---")
    st.markdown("### Filters *(Tab 1)*")

    affiliates   = sorted(df["affiliate"].dropna().unique())
    risk_opts    = ["Critical","High","Medium","Low","Healthy","Unknown"]
    device_opts  = sorted(df["device_type"].dropna().unique())
    source_opts  = sorted(df["source"].dropna().unique())

    sel_aff    = st.multiselect("Affiliate",    affiliates,  default=affiliates,  key="f_aff")
    sel_risk   = st.multiselect("Risk Tier",    risk_opts,   default=risk_opts,   key="f_risk")
    sel_dtype  = st.multiselect("Device Type",  device_opts, default=device_opts, key="f_dtype")
    sel_src    = st.multiselect("Data Source",  source_opts, default=source_opts, key="f_src")

    if st.button("↺ Reset Filters", use_container_width=True):
        for k in ["f_aff","f_risk","f_dtype","f_src"]:
            st.session_state.pop(k, None)
        st.rerun()

    st.markdown("---")
    st.caption("Southern Company Enterprise")

# Apply filters
fdf = df[
    df["affiliate"].isin(sel_aff) &
    df["risk_tier"].isin(sel_risk) &
    df["device_type"].isin(sel_dtype) &
    df["source"].isin(sel_src)
]
pct = len(fdf) / max(len(df), 1) * 100
if pct < 95:
    st.sidebar.warning(f"⚠ {len(fdf):,} / {len(df):,} devices shown")
else:
    st.sidebar.info(f"✓ {len(fdf):,} / {len(df):,} devices shown")


# ══════════════════════════════════════════════════════════
#  TABS
# ══════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs(["📊  Network Overview", "🤖  ML Risk Intelligence", "🗺️  Strategic Planning", "📋  Replacement Queue"])


# ══════════════════════════════════════════════════════════
#  TAB 1 — NETWORK OVERVIEW
# ══════════════════════════════════════════════════════════
with tab1:
    st.markdown(
        "<h1 style='font-size:24px;font-weight:700;margin-bottom:2px;'>"
        "⚡ Network Equipment Lifecycle</h1>"
        "<p style='color:#6e7781;font-size:13px;margin-top:0;'>"
        "Southern Company Enterprise · Ground-truth view</p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # ── KPIs ─────────────────────────────────────────────
    total_dev  = len(fdf)
    crit_cnt   = (fdf["risk_tier"]=="Critical").sum()
    high_cnt   = (fdf["risk_tier"]=="High").sum()
    unk_cnt    = (fdf["risk_tier"]=="Unknown").sum()
    tot_cost   = fdf["total_refresh_cost"].sum()
    crit_cost  = fdf.loc[fdf["risk_tier"]=="Critical","total_refresh_cost"].sum()

    c1,c2,c3,c4,c5,c6 = st.columns(6)
    kpi(c1,"total",    "Total Devices",      f"{total_dev:,}",         "Filtered view")
    kpi(c2,"critical", "Critical",           f"{crit_cnt:,}",          "Past End of Life")
    kpi(c3,"high",     "High Risk",          f"{high_cnt:,}",          "Past End of Sale")
    kpi(c4,"high",     "Unknown Risk",       f"{unk_cnt:,}",           "No lifecycle data")
    kpi(c5,"cost",     "Total Refresh Cost", f"${tot_cost/1e6:.1f}M",  "All filtered")
    kpi(c6,"critical", "Critical Cost",      f"${crit_cost/1e6:.1f}M", "Immediate action")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Risk donut + Cost by affiliate ───────────────────
    col_l, col_r = st.columns([1,2])
    with col_l:
        st.markdown('<div class="section-header">Risk Tier Breakdown</div>',
                    unsafe_allow_html=True)
        rc = fdf["risk_tier"].value_counts().reset_index()
        rc.columns = ["risk_tier","count"]
        fig_r = go.Figure(go.Pie(
            labels=rc["risk_tier"], values=rc["count"], hole=0.62,
            marker=dict(colors=[RISK_COLORS.get(r,"#ccc") for r in rc["risk_tier"]],
                        line=dict(color="#f5f7fa", width=2)),
            textinfo="label+percent", textfont=dict(size=11),
            hovertemplate="<b>%{label}</b><br>%{value:,} devices<extra></extra>",
        ))
        fig_r.add_annotation(
            text=f"<b>{total_dev:,}</b><br><span style='font-size:10px'>devices</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color="#1a1f2e", family="IBM Plex Mono"),
        )
        fig_r.update_layout(**theme(height=320, showlegend=False))
        st.plotly_chart(fig_r, width="stretch")

    with col_r:
        st.markdown('<div class="section-header">Refresh Cost by Affiliate</div>',
                    unsafe_allow_html=True)
        ca = fdf.groupby(["affiliate","risk_tier"])["total_refresh_cost"].sum().reset_index()
        top_affs = ca.groupby("affiliate")["total_refresh_cost"].sum()\
                     .sort_values(ascending=False).index.tolist()
        fig_c = go.Figure()
        for tier in ["Critical","High","Unknown"]:
            td = ca[ca["risk_tier"]==tier].set_index("affiliate")\
                   .reindex(top_affs).fillna(0)
            fig_c.add_trace(go.Bar(
                name=tier, x=top_affs, y=td["total_refresh_cost"]/1e6,
                marker_color=RISK_COLORS.get(tier,"#ccc"),
                hovertemplate=f"<b>{tier}</b><br>%{{x}}<br>${{y:.2f}}M<extra></extra>",
            ))
        fig_c.update_layout(**theme(
            barmode="stack", height=320,
            legend=dict(orientation="h", y=1.08, font=dict(size=11)),
            yaxis=dict(title="Cost ($M)", gridcolor="#e8ecf0"),
            xaxis=dict(gridcolor="#e8ecf0"),
        ))
        st.plotly_chart(fig_c, width="stretch")

    # ── Map ───────────────────────────────────────────────
    st.markdown('<div class="section-header">Geographic Risk Map — Critical & High Sites</div>',
                unsafe_allow_html=True)
    map_src = fdf.dropna(subset=["latitude","longitude"])
    map_src = map_src[map_src["risk_tier"].isin(["Critical","High"])]
    site_map = map_src.groupby(
        ["site_code","site_name","latitude","longitude","affiliate"]
    ).agg(
        total_devices=("hostname","count"),
        critical=("risk_tier", lambda x: (x=="Critical").sum()),
        high=("risk_tier",     lambda x: (x=="High").sum()),
        total_cost=("total_refresh_cost","sum"),
    ).reset_index()
    site_map["dominant_risk"] = site_map.apply(
        lambda r: "Critical" if r["critical"]>0 else "High", axis=1)

    if len(site_map) > 0:
        # Dot size based on local density — count neighbors within ~50 miles
        # Isolated sites get big dots, dense clusters get small dots
        _lats = site_map["latitude"].values
        _lons = site_map["longitude"].values
        _neighbors = np.zeros(len(site_map))
        for _i in range(len(site_map)):
            for _j in range(len(site_map)):
                if _i == _j: continue
                _dlat = np.radians(_lats[_j] - _lats[_i])
                _dlon = np.radians(_lons[_j] - _lons[_i])
                _a = np.sin(_dlat/2)**2 + np.cos(np.radians(_lats[_i]))*np.cos(np.radians(_lats[_j]))*np.sin(_dlon/2)**2
                if 3958.8 * 2 * np.arcsin(np.sqrt(_a)) <= 50:
                    _neighbors[_i] += 1
        # size = 1/(neighbors+1), normalized so isolated=1.0, densest→small
        _raw = 1.0 / (_neighbors + 1)
        site_map = site_map.copy()
        site_map["_dot"] = (_raw / _raw.max()).clip(0.05, 1.0)
        fig_map = px.scatter_map(
            site_map, lat="latitude", lon="longitude",
            color="dominant_risk",
            color_discrete_map={"Critical":"#f85149","High":"#e3b341"},
            size="_dot", size_max=22,
            hover_name="site_name",
            hover_data={"affiliate":True,"critical":True,"high":True,
                        "total_cost":":$,.0f","latitude":False,"longitude":False,
                        "dominant_risk":False,"total_devices":False,"_dot":False},
            zoom=5, center={"lat":33.5,"lon":-86.8},
            map_style="carto-positron", height=460,
        )
        fig_map.update_layout(**theme(
            legend=dict(orientation="h", y=1.02, font=dict(size=11)),
            margin=dict(l=0,r=0,t=0,b=0),
        ))
        st.plotly_chart(fig_map, width="stretch")
    else:
        st.info("No Critical/High sites match current filters.")

    # ── Device type + Top sites ───────────────────────────
    ca2, cb2 = st.columns(2)
    with ca2:
        st.markdown('<div class="section-header">Risk by Device Type</div>',
                    unsafe_allow_html=True)
        dtr = fdf.groupby(["device_type","risk_tier"]).size().reset_index(name="count")
        fig_dt = px.bar(dtr, x="count", y="device_type", color="risk_tier",
                        color_discrete_map=RISK_COLORS, orientation="h", height=300)
        fig_dt.update_layout(**theme(showlegend=False,
            xaxis=dict(title="Devices", gridcolor="#e8ecf0"),
            yaxis=dict(title="", gridcolor="#e8ecf0"),
        ))
        st.plotly_chart(fig_dt, width="stretch")

    with cb2:
        st.markdown('<div class="section-header">Top 10 Sites by Refresh Cost</div>',
                    unsafe_allow_html=True)
        ts = (fdf[fdf["risk_tier"].isin(["Critical","High"])]
              .groupby("site_name")["total_refresh_cost"].sum()
              .nlargest(10).reset_index())
        ts["site_name"] = ts["site_name"].fillna("Unknown")
        fig_ts = px.bar(ts, x="total_refresh_cost", y="site_name",
                        orientation="h", height=300,
                        color_discrete_sequence=["#f85149"])
        fig_ts.update_layout(**theme(showlegend=False,
            xaxis=dict(title="Refresh Cost ($)", gridcolor="#e8ecf0"),
            yaxis=dict(title="", autorange="reversed", gridcolor="#e8ecf0"),
        ))
        st.plotly_chart(fig_ts, width="stretch")

    # ── Device table ──────────────────────────────────────
    st.markdown("---")
    st.markdown('<div class="section-header">Device Inventory</div>',
                unsafe_allow_html=True)
    srch = st.text_input("🔍 Search hostname, model, site, serial...",
                         placeholder="e.g. C9200, ATL, switch...", key="t1_srch")
    t1_cols = ["hostname","device_type","model","serial","site_code","site_name",
               "affiliate","state","risk_tier","eos_date","eol_date",
               "total_refresh_cost","repl_device","source"]
    t1_cols = [c for c in t1_cols if c in fdf.columns]
    t1 = fdf[t1_cols].copy()
    t1["eos_date"] = t1["eos_date"].dt.strftime("%Y-%m-%d").fillna("")
    t1["eol_date"] = t1["eol_date"].dt.strftime("%Y-%m-%d").fillna("")
    t1["total_refresh_cost"] = t1["total_refresh_cost"].apply(
        lambda x: f"${x:,.0f}" if x > 0 else "")
    if srch:
        m = t1.apply(lambda c: c.astype(str)
                     .str.contains(srch, case=False, na=False)).any(axis=1)
        t1 = t1[m]
    st.caption(f"Showing {len(t1):,} devices")
    st.dataframe(t1, width="stretch", height=400, column_config={
        "risk_tier":          st.column_config.TextColumn("Risk",         width="small"),
        "total_refresh_cost": st.column_config.TextColumn("Refresh Cost", width="medium"),
    })

    st.markdown("---")
    st.caption(f"Southern Company · {len(df):,} total devices · "
               f"${df['total_refresh_cost'].sum()/1e6:.1f}M portfolio · UA Innovate 2026")


# ══════════════════════════════════════════════════════════
#  TAB 2 — ML RISK INTELLIGENCE
# ══════════════════════════════════════════════════════════
with tab2:
    st.markdown(
        "<h1 style='font-size:24px;font-weight:700;margin-bottom:2px;'>"
        "🤖 ML Risk Intelligence</h1>"
        "<p style='color:#6e7781;font-size:13px;margin-top:0;'>"
        "How can we use networking equipment data to evaluate current-state costs "
        "and identify opportunities for improvement and optimization?</p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    if ml_df is None:
        st.warning("⚠️ Run `python ml_pipeline.py` first to generate `master_devices_ml.csv`.")
        st.code("python ml_pipeline.py", language="bash")
        st.stop()

    # ── SECTION 1: ML Risk Overview ───────────────────────
    st.markdown("## 1 · ML Risk Classification")
    st.markdown(
        '<div class="insight-box">'
        '🔍 <b>65% of devices had no lifecycle dates</b> — classified as "Unknown". '
        'A Random Forest model trained on the 7,515 devices with known risk tiers '
        'predicts risk for all 14,269 unknowns, converting uncertainty into '
        'actionable priorities.</div>',
        unsafe_allow_html=True,
    )

    unk_before  = (ml_df["risk_tier"]=="Unknown").sum()
    unk_after   = (ml_df["predicted_risk_tier"]=="Unknown").sum()
    resolved    = unk_before - unk_after
    pred_only   = ml_df[ml_df["prediction_confidence"] < 1.0]
    hi_conf     = (pred_only["prediction_confidence"] >= 0.7).sum()
    avg_conf    = pred_only["prediction_confidence"].mean()

    s1,s2,s3,s4,s5 = st.columns(5)
    kpi(s1,"high",   "Unknown Before ML",  f"{unk_before:,}",   "65% of portfolio")
    kpi(s2,"total",  "Resolved by ML",     f"{resolved:,}",     "Now classified")
    kpi(s3,"cost",   "Unknown After ML",   f"{unk_after:,}",    "Truly unclassifiable")
    kpi(s4,"purple", "High Confidence",    f"{hi_conf:,}",      "Confidence ≥ 70%")
    kpi(s5,"total",  "Avg Confidence",     f"{avg_conf:.0%}",   "Predicted devices")

    st.markdown("<br>", unsafe_allow_html=True)

    # Before / After donuts
    d1, d2 = st.columns(2)
    for col, field, title, center_val, center_lbl in [
        (d1, "risk_tier",           "Before ML — Actual Risk",    unk_before, "Unknown"),
        (d2, "predicted_risk_tier", "After ML — Predicted Risk",  resolved,   "resolved"),
    ]:
        with col:
            st.markdown(f'<div class="section-header">{title}</div>',
                        unsafe_allow_html=True)
            vc = ml_df[field].value_counts().reset_index()
            vc.columns = ["tier","count"]
            fig_d = go.Figure(go.Pie(
                labels=vc["tier"], values=vc["count"], hole=0.60,
                marker=dict(colors=[RISK_COLORS.get(r,"#ccc") for r in vc["tier"]],
                            line=dict(color="#f5f7fa", width=2)),
                textinfo="label+percent", textfont=dict(size=11),
                hovertemplate="<b>%{label}</b><br>%{value:,}<extra></extra>",
            ))
            fig_d.add_annotation(
                text=f"<b>{center_val:,}</b><br>"
                     f"<span style='font-size:9px'>{center_lbl}</span>",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=15, color="#1a1f2e", family="IBM Plex Mono"),
            )
            fig_d.update_layout(**theme(height=300, showlegend=False))
            st.plotly_chart(fig_d, width="stretch")

    # Confidence distribution
    st.markdown('<div class="section-header">Model Confidence Distribution</div>',
                unsafe_allow_html=True)
    cf1, cf2 = st.columns([2,1])
    with cf1:
        fig_cf = go.Figure(go.Histogram(
            x=pred_only["prediction_confidence"], nbinsx=20,
            marker_color="#0969da", opacity=0.75,
            hovertemplate="Confidence: %{x:.2f}<br>Devices: %{y:,}<extra></extra>",
        ))
        fig_cf.add_vline(x=0.7, line_dash="dash", line_color="#f85149",
                         annotation_text="70% threshold",
                         annotation_position="top right",
                         annotation_font_color="#f85149")
        fig_cf.update_layout(**theme(height=260,
            xaxis=dict(title="Prediction Confidence", gridcolor="#e8ecf0"),
            yaxis=dict(title="Number of Devices",     gridcolor="#e8ecf0"),
            bargap=0.05,
        ))
        st.plotly_chart(fig_cf, width="stretch")

    with cf2:
        low_c = (pred_only["prediction_confidence"] < 0.5).sum()
        mid_c = ((pred_only["prediction_confidence"] >= 0.5) &
                 (pred_only["prediction_confidence"] < 0.7)).sum()
        hi_c2 = (pred_only["prediction_confidence"] >= 0.7).sum()
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""<div class="confidence-box">
            <div class="kpi-label" style="margin-bottom:14px;">Confidence Bands</div>
            <div style="margin-bottom:14px;">
                <span style="color:#3fb950;font-weight:700;font-size:24px;
                             font-family:'IBM Plex Mono',monospace;">{hi_c2:,}</span><br>
                <span style="color:#6e7781;font-size:12px;">≥ 70% — reliable</span>
            </div>
            <div style="margin-bottom:14px;">
                <span style="color:#e3b341;font-weight:700;font-size:24px;
                             font-family:'IBM Plex Mono',monospace;">{mid_c:,}</span><br>
                <span style="color:#6e7781;font-size:12px;">50–70% — moderate</span>
            </div>
            <div>
                <span style="color:#f85149;font-weight:700;font-size:24px;
                             font-family:'IBM Plex Mono',monospace;">{low_c:,}</span><br>
                <span style="color:#6e7781;font-size:12px;">&lt; 50% — uncertain</span>
            </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── SECTION 2: Predict a Device ───────────────────────
    st.markdown("## 2 · Predict a Device")
    st.markdown(
        '<div class="insight-box">'
        '🔍 Search for a device with <b>missing lifecycle dates</b> to get an '
        'ML-predicted risk tier, confidence score, and estimated refresh cost. '
        'Only devices classified as Unknown (no EoS/EoL data) are shown.</div>',
        unsafe_allow_html=True,
    )

    if clf is None:
        st.warning("⚠️ Models not loaded — run `python ml_pipeline.py` first.")
    else:
        # Only show Unknown devices (missing lifecycle dates)
        unknown_devices = ml_df[ml_df["risk_tier"] == "Unknown"].copy()

        pred_search = st.text_input(
            "🔍 Search device to predict (hostname, model, or site)",
            placeholder="e.g. SW-ATL, C2960, Birmingham...",
            key="pred_search"
        )

        if pred_search:
            pred_candidates = unknown_devices[
                unknown_devices["hostname"].astype(str).str.contains(pred_search, case=False, na=False) |
                unknown_devices["model"].astype(str).str.contains(pred_search, case=False, na=False) |
                unknown_devices["site_name"].astype(str).str.contains(pred_search, case=False, na=False)
            ][["hostname","model","device_type","category","source","affiliate","site_name","predicted_risk_tier","priority_score"]].head(10)

            if len(pred_candidates) == 0:
                st.info("No Unknown devices match that search.")
            else:
                st.dataframe(pred_candidates, width="stretch", height=200, column_config={
                    "predicted_risk_tier": st.column_config.TextColumn("ML Prediction"),
                    "priority_score":      st.column_config.NumberColumn("Priority Score"),
                })
                sel_pred_host = st.selectbox(
                    "Select a device to see full prediction details",
                    pred_candidates["hostname"].tolist(),
                    key="pred_select"
                )

                if sel_pred_host:
                    dev_row = unknown_devices[unknown_devices["hostname"] == sel_pred_host].iloc[0]

                    def extract_family(m):
                        if not isinstance(m, str) or not m: return "UNKNOWN"
                        parts = m.upper().split("-")
                        return f"{parts[0]}-{parts[1]}"                             if len(parts) >= 2 and len(parts[1]) <= 5 else parts[0]

                    def extract_series(m):
                        if not isinstance(m, str): return 0
                        nums = re.findall(r'\d{3,5}', m)
                        return int(nums[0]) if nums else 0

                    p_dtype    = str(dev_row.get("device_type",""))
                    p_category = str(dev_row.get("category",""))
                    p_source   = str(dev_row.get("source",""))
                    p_affiliate= str(dev_row.get("affiliate",""))
                    p_model    = str(dev_row.get("model",""))
                    mfam       = extract_family(p_model)

                    enc_row = []
                    for col_name, val in [("device_type",p_dtype),("category",p_category),
                                          ("source",p_source),("affiliate",p_affiliate),
                                          ("model_family",mfam)]:
                        le = encoders[col_name]
                        v  = val if val in le.classes_ else le.classes_[0]
                        enc_row.append(le.transform([v])[0])
                    enc_row += [extract_series(p_model), len(p_model)]

                    pred_tier  = clf.predict([enc_row])[0]
                    proba      = clf.predict_proba([enc_row])[0]
                    confidence = proba.max()
                    class_prob = dict(zip(clf.classes_, proba))

                    similar = ml_df[
                        (ml_df["device_type"]==p_dtype) &
                        (ml_df["total_refresh_cost"]>0)
                    ]["total_refresh_cost"]
                    est_cost = similar.median() if len(similar)>0 else 0
                    repl_dev = str(dev_row.get("repl_device","")) or "Check ModelData"

                    color    = RISK_COLORS.get(pred_tier,"#ccc")
                    conf_clr = ("#3fb950" if confidence>=0.7 else
                                "#e3b341" if confidence>=0.5 else "#f85149")

                    st.markdown("<br>", unsafe_allow_html=True)
                    r1,r2,r3,r4 = st.columns(4)
                    with r1:
                        st.markdown(f"""<div class="result-card">
                            <div class="kpi-label">Predicted Risk</div>
                            <div style="font-size:24px;font-weight:700;color:{color};
                                        font-family:'IBM Plex Mono',monospace;margin-top:4px;">
                                {pred_tier}</div>
                        </div>""", unsafe_allow_html=True)
                    with r2:
                        st.markdown(f"""<div class="result-card">
                            <div class="kpi-label">Confidence</div>
                            <div style="font-size:24px;font-weight:700;color:{conf_clr};
                                        font-family:'IBM Plex Mono',monospace;margin-top:4px;">
                                {confidence:.0%}</div>
                        </div>""", unsafe_allow_html=True)
                    with r3:
                        cost_str = f"${est_cost:,.0f}" if est_cost>0 else "N/A"
                        st.markdown(f"""<div class="result-card">
                            <div class="kpi-label">Est. Refresh Cost</div>
                            <div style="font-size:24px;font-weight:700;color:#0969da;
                                        font-family:'IBM Plex Mono',monospace;margin-top:4px;">
                                {cost_str}</div>
                            <div class="kpi-sub">Median for {p_dtype}</div>
                        </div>""", unsafe_allow_html=True)
                    with r4:
                        st.markdown(f"""<div class="result-card">
                            <div class="kpi-label">Replacement Model</div>
                            <div style="font-size:14px;font-weight:700;color:#1a1f2e;
                                        font-family:'IBM Plex Mono',monospace;margin-top:6px;">
                                {repl_dev}</div>
                        </div>""", unsafe_allow_html=True)

                    st.markdown("<br>", unsafe_allow_html=True)
                    prob_df = pd.DataFrame({
                        "Risk Tier":   list(class_prob.keys()),
                        "Probability": list(class_prob.values()),
                    }).sort_values("Probability", ascending=True)
                    fig_p = px.bar(
                        prob_df, x="Probability", y="Risk Tier", orientation="h",
                        color="Risk Tier", color_discrete_map=RISK_COLORS, height=220,
                        text=prob_df["Probability"].apply(lambda x: f"{x:.1%}"),
                    )
                    fig_p.update_traces(textposition="outside")
                    fig_p.update_layout(**theme(showlegend=False,
                        title="Class Probability Breakdown",
                        xaxis=dict(title="Probability", tickformat=".0%", gridcolor="#e8ecf0"),
                        yaxis=dict(title="", gridcolor="#e8ecf0"),
                    ))
                    st.plotly_chart(fig_p, width="stretch")

    st.markdown("---")

    # ── SECTION 3: Geographic Priority ────────────────────
    st.markdown("## 3 · Geographic Refresh Priority")
    st.markdown(
        '<div class="insight-box">'
        '📍 Sites sized by P1+P2 refresh cost, colored by average priority score '
        '(green → yellow → red). Identifies which geographic clusters deliver the '
        'greatest risk reduction per dollar spent.</div>',
        unsafe_allow_html=True,
    )

    geo = ml_df.dropna(subset=["latitude","longitude"]).copy()
    geo_agg = geo.groupby(
        ["site_code","site_name","latitude","longitude","affiliate"]
    ).agg(
        avg_priority  =("priority_score","mean"),
        p1_count      =("priority_tier", lambda x: (x=="P1 - Immediate").sum()),
        p2_count      =("priority_tier", lambda x: (x=="P2 - Urgent").sum()),
        total_cost    =("total_refresh_cost","sum"),
        device_count  =("hostname","count"),
    ).reset_index()
    geo_agg["p1p2_cost"] = geo_agg.apply(
        lambda r: r["total_cost"] * (r["p1_count"]+r["p2_count"])
                  / max(r["device_count"],1), axis=1)

    fig_geo = px.scatter_map(
        geo_agg, lat="latitude", lon="longitude",
        color="avg_priority",
        color_continuous_scale=["#3fb950","#e3b341","#f85149"],
        range_color=[geo_agg["avg_priority"].min(), geo_agg["avg_priority"].max()],
        size="p1p2_cost", size_max=25,
        hover_name="site_name",
        hover_data={"affiliate":True,"avg_priority":":.1f",
                    "p1_count":True,"p2_count":True,
                    "total_cost":":$,.0f",
                    "latitude":False,"longitude":False,
                    "p1p2_cost":False,"device_count":False},
        zoom=5, center={"lat":33.5,"lon":-86.8},
        map_style="carto-positron", height=480,
        labels={"avg_priority":"Avg Priority Score"},
    )
    fig_geo.update_layout(**theme(margin=dict(l=0,r=0,t=0,b=0)))
    st.plotly_chart(fig_geo, width="stretch")

    st.markdown('<div class="section-header">Top 10 Highest Priority Sites</div>',
                unsafe_allow_html=True)
    top_geo = geo_agg.nlargest(10,"avg_priority")[
        ["site_name","affiliate","avg_priority","p1_count","p2_count","total_cost"]
    ].copy()
    top_geo["total_cost"]    = top_geo["total_cost"].apply(lambda x: f"${x:,.0f}")
    top_geo["avg_priority"]  = top_geo["avg_priority"].apply(lambda x: f"{x:.1f}")
    st.dataframe(top_geo, width="stretch", height=300, column_config={
        "avg_priority": st.column_config.TextColumn("Avg Score"),
        "total_cost":   st.column_config.TextColumn("Total Cost"),
        "p1_count":     st.column_config.NumberColumn("P1 Devices"),
        "p2_count":     st.column_config.NumberColumn("P2 Devices"),
    })

    st.markdown("---")

    # ── SECTION 4: Cost Optimization Calculator ───────────
    st.markdown("## 4 · Cost Optimization Calculator")
    st.markdown(
        '<div class="insight-box">'
        '💰 Simulate budget scenarios. Devices are ranked by priority score and '
        'selected greedily until the budget is exhausted. See exactly how many '
        'Critical and High devices you can resolve for any given spend.</div>',
        unsafe_allow_html=True,
    )

    tot_portfolio = ml_df["total_refresh_cost"].sum()

    ca_l, ca_r = st.columns([1,1])
    with ca_l:
        budget_m = st.slider(
            "💵 Available Budget ($M)",
            min_value=1.0,
            max_value=float(int(tot_portfolio/1e6)+1),
            value=10.0, step=0.5, key="budget_slider",
        )
    with ca_r:
        calc_tiers = st.multiselect(
            "Include Priority Tiers",
            ["P1 - Immediate","P2 - Urgent","P3 - Planned",
             "P4 - Monitor","P5 - Healthy"],
            default=["P1 - Immediate","P2 - Urgent"],
            key="calc_tiers",
        )

    budget_dollars = budget_m * 1e6
    sim = ml_df[
        ml_df["priority_tier"].isin(calc_tiers) &
        (ml_df["total_refresh_cost"] > 0)
    ].sort_values("priority_score", ascending=False).copy()
    sim["cumulative_cost"] = sim["total_refresh_cost"].cumsum()
    within = sim[sim["cumulative_cost"] <= budget_dollars]

    cost_used    = within["total_refresh_cost"].sum()
    n_refreshed  = len(within)
    bef_crit = (ml_df["predicted_risk_tier"]=="Critical").sum()
    bef_high = (ml_df["predicted_risk_tier"]=="High").sum()
    res_crit = (within["predicted_risk_tier"]=="Critical").sum()
    res_high = (within["predicted_risk_tier"]=="High").sum()

    b1,b2,b3,b4,b5 = st.columns(5)
    kpi(b1,"cost",    "Budget",             f"${budget_m:.1f}M",       "Available")
    kpi(b2,"total",   "Devices Refreshed",  f"{n_refreshed:,}",        "Within budget")
    kpi(b3,"total",   "Cost Used",          f"${cost_used/1e6:.1f}M",  f"of ${budget_m:.1f}M")
    kpi(b4,"critical","Critical Resolved",  f"{res_crit:,}",           f"of {bef_crit:,} total")
    kpi(b5,"high",    "High Resolved",      f"{res_high:,}",           f"of {bef_high:,} total")

    st.markdown("<br>", unsafe_allow_html=True)

    # Pie: devices replaced vs remaining
    total_in_scope = len(sim)
    pie_labels = ["Replaced", "Remaining"]
    pie_values = [n_refreshed, total_in_scope - n_refreshed]
    pie_colors = ["#3fb950", "#f85149"]

    pc1, pc2 = st.columns([1, 1])
    with pc1:
        fig_pie = go.Figure(go.Pie(
            labels=pie_labels,
            values=pie_values,
            hole=0.60,
            marker=dict(colors=pie_colors, line=dict(color="#f5f7fa", width=2)),
            textinfo="label+percent",
            textfont=dict(size=12),
            hovertemplate="<b>%{label}</b><br>%{value:,} devices<extra></extra>",
        ))
        pct_solved = n_refreshed / total_in_scope * 100 if total_in_scope > 0 else 0
        fig_pie.add_annotation(
            text=f"<b>{pct_solved:.0f}%</b><br><span style='font-size:9px'>solved</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=18, color="#1a1f2e", family="IBM Plex Mono"),
        )
        fig_pie.update_layout(**theme(
            height=300, showlegend=True,
            title=f"How much of the problem does ${budget_m:.1f}M solve?",
            legend=dict(orientation="h", y=-0.1),
        ))
        st.plotly_chart(fig_pie, width="stretch")

    with pc2:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""<div class="confidence-box">
            <div class="kpi-label" style="margin-bottom:14px;">Budget Breakdown</div>
            <div style="margin-bottom:12px;">
                <span style="color:#3fb950;font-weight:700;font-size:22px;
                             font-family:'IBM Plex Mono',monospace;">{n_refreshed:,}</span><br>
                <span style="color:#6e7781;font-size:12px;">devices replaced</span>
            </div>
            <div style="margin-bottom:12px;">
                <span style="color:#f85149;font-weight:700;font-size:22px;
                             font-family:'IBM Plex Mono',monospace;">{total_in_scope - n_refreshed:,}</span><br>
                <span style="color:#6e7781;font-size:12px;">devices remaining</span>
            </div>
            <div>
                <span style="color:#0969da;font-weight:700;font-size:22px;
                             font-family:'IBM Plex Mono',monospace;">${cost_used/1e6:.1f}M</span><br>
                <span style="color:#6e7781;font-size:12px;">of ${budget_m:.1f}M used</span>
            </div>
        </div>""", unsafe_allow_html=True)

    # Cluster-based replacement plan
    st.markdown('<div class="section-header">Cluster-Based Replacement Plan</div>',
                unsafe_allow_html=True)
    st.markdown(
        "<p style='font-size:13px;color:#6e7781;margin-bottom:12px;'>"
        "Starting with 5-mile clusters of at-risk sites, expanding radius until "
        "budget is exhausted. Clusters are ordered by average urgency — "
        "highest priority first.</p>",
        unsafe_allow_html=True,
    )

    # ── Helper: cluster sites at a given radius ─────────
    def cluster_sites_at_radius(site_df, radius):
        """Union-find clustering — no closures, pass state explicitly."""
        n = len(site_df)
        if n == 0:
            return np.array([], dtype=int)
        parent = np.arange(n)

        def find(p, i):
            while p[i] != i:
                p[i] = p[p[i]]
                i = p[i]
            return i

        lats = site_df["latitude"].values
        lons = site_df["longitude"].values
        for i in range(n):
            for j in range(i+1, n):
                d = haversine_calc(lats[i], lons[i], lats[j], lons[j])
                if d <= radius:
                    ri, rj = find(parent, i), find(parent, j)
                    if ri != rj:
                        parent[ri] = rj
        return np.array([find(parent, i) for i in range(n)])

    def haversine_calc(lat1, lon1, lat2, lon2):
        R = 3958.8
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
        return R * 2 * np.arcsin(np.sqrt(a))

    # Get at-risk sites with location from ml_df
    sites_for_plan = ml_df.dropna(subset=["latitude","longitude"]).copy()
    sites_for_plan = sites_for_plan[
        sites_for_plan["priority_tier"].isin(calc_tiers) &
        (sites_for_plan["total_refresh_cost"] > 0)
    ]
    site_plan_agg = sites_for_plan.groupby(
        ["site_code","site_name","latitude","longitude","affiliate"]
    ).agg(
        avg_priority=("priority_score","mean"),
        total_cost=("total_refresh_cost","sum"),
        device_count=("hostname","count"),
    ).reset_index().reset_index(drop=True)

    # Expand radius from 5 → 50 mi, collect clusters in budget order
    seen_site_sets = set()   # track which sets of sites already claimed
    best_clusters  = []
    remaining_budget = budget_dollars

    for radius in [100, 150, 200]:
        if remaining_budget <= 0:
            break
        if len(site_plan_agg) == 0:
            break

        cids = cluster_sites_at_radius(site_plan_agg, radius)
        site_plan_agg["_cid"] = cids
        cid_counts = pd.Series(cids).value_counts()

        # Only multi-site clusters
        multi_cids = cid_counts[cid_counts > 1].index.tolist()
        if not multi_cids:
            continue

        # Build candidate clusters for this radius, sorted by urgency
        candidates = []
        for cid in multi_cids:
            grp = site_plan_agg[site_plan_agg["_cid"] == cid]
            site_key = frozenset(grp["site_code"].values)
            if site_key in seen_site_sets:
                continue   # already claimed at a tighter radius
            candidates.append({
                "site_key":    site_key,
                "radius_mi":   radius,
                "sites":       " · ".join(sorted(grp["site_name"].values)),
                "affiliates":  " / ".join(sorted(grp["affiliate"].unique())),
                "num_sites":   len(grp),
                "avg_priority":round(float(grp["avg_priority"].mean()), 1),
                "total_cost":  float(grp["total_cost"].sum()),
                "device_count":int(grp["device_count"].sum()),
                "lat":         float(grp["latitude"].mean()),
                "lon":         float(grp["longitude"].mean()),
            })

        # Sort by avg_priority desc, greedily pick within budget
        candidates.sort(key=lambda x: -x["avg_priority"])
        for c in candidates:
            if c["total_cost"] <= remaining_budget:
                seen_site_sets.add(c["site_key"])
                c["cluster_idx"] = len(best_clusters)   # assign index NOW
                best_clusters.append(c)
                remaining_budget -= c["total_cost"]

    if not best_clusters:
        # Fallback: just show standalone sites ranked by priority
        st.info(
            f"No multi-site clusters found within ${budget_m:.1f}M. "
            "Showing top individual sites ranked by priority instead."
        )
        solo = site_plan_agg.sort_values("avg_priority", ascending=False).head(20).copy()
        solo["total_cost"] = solo["total_cost"].apply(lambda x: f"${x:,.0f}")
        solo["avg_priority"] = solo["avg_priority"].apply(lambda x: f"{x:.1f}")
        st.dataframe(solo[["site_name","affiliate","avg_priority","device_count","total_cost"]],
                     width="stretch", height=300)
    else:
        plan_df = pd.DataFrame(best_clusters).sort_values("avg_priority", ascending=False)

        # Map showing clusters
        # Generate N visually distinct colors by spacing hues evenly around the color wheel
        def make_palette(n):
            import colorsys
            colors = []
            # Use golden ratio increment to maximize hue distance between neighbors
            golden = 0.618033988749895
            h = 0.0
            for i in range(n):
                r, g, b = colorsys.hsv_to_rgb(h % 1.0, 0.72, 0.88)
                colors.append("#{:02x}{:02x}{:02x}".format(int(r*255), int(g*255), int(b*255)))
                h += golden
            return colors

        n_clusters_plan = len(plan_df)
        PLAN_PALETTE = make_palette(n_clusters_plan)
        plan_df["cluster_label"] = [f"Cluster {c['cluster_idx']+1}" for c in best_clusters]
        plan_df["color"] = PLAN_PALETTE

        # Build per-site map data — one dot per site, colored by cluster
        # Ensure every dict in best_clusters has cluster_label set
        for i, c in enumerate(best_clusters):
            c["cluster_label"] = f"Cluster {c.get('cluster_idx', i)+1}"
            c["color"] = PLAN_PALETTE[i]

        site_map_rows = []
        for i, c in enumerate(best_clusters):
            label = c["cluster_label"]
            radius = c["radius_mi"]
            cost = c["total_cost"]
            priority = c["avg_priority"]
            # Find the original sites in this cluster via site_key
            grp = site_plan_agg[site_plan_agg["site_code"].isin(c["site_key"])]
            for _, row in grp.iterrows():
                site_map_rows.append({
                    "site_name":     row["site_name"],
                    "affiliate":     row["affiliate"],
                    "latitude":      row["latitude"],
                    "longitude":     row["longitude"],
                    "device_count":  int(row["device_count"]),
                    "site_cost":     float(row["total_cost"]),
                    "cluster_label": label,
                    "cluster_priority": priority,
                    "cluster_cost":  cost,
                    "radius_mi":     radius,
                })

        site_map_df = pd.DataFrame(site_map_rows)



        # Summary table
        disp_df = plan_df[["cluster_label","radius_mi","sites","affiliates",
                            "num_sites","avg_priority","device_count","total_cost"]].copy()
        disp_df["total_cost"] = disp_df["total_cost"].apply(lambda x: f"${x:,.0f}")
        st.dataframe(disp_df, width="stretch", height=320, column_config={
            "cluster_label":  st.column_config.TextColumn("Cluster"),
            "radius_mi":      st.column_config.NumberColumn("Radius (mi)"),
            "sites":          st.column_config.TextColumn("Sites", width="large"),
            "affiliates":     st.column_config.TextColumn("Affiliates"),
            "num_sites":      st.column_config.NumberColumn("# Sites"),
            "avg_priority":   st.column_config.NumberColumn("Avg Priority"),
            "device_count":   st.column_config.NumberColumn("Devices"),
            "total_cost":     st.column_config.TextColumn("Cluster Cost"),
        })
        st.caption(
            f"${budget_m - remaining_budget/1e6:.1f}M of ${budget_m:.1f}M allocated · "
            f"{len(best_clusters)} clusters · "
            f"${remaining_budget/1e6:.1f}M remaining unallocated"
        )

    st.markdown("---")

    # ── SECTION 5: Priority Ranked Table ──────────────────
    st.markdown("## 5 · Refresh Priority Ranked Device Table")
    st.markdown(
        '<div class="insight-box">'
        '📋 All devices ranked by priority score (0–100). Shows <b>actual risk</b> '
        'alongside <b>ML-predicted risk</b> so planners can validate before acting. '
        'Filter by tier, confidence, and free-text search.</div>',
        unsafe_allow_html=True,
    )

    t5a, t5b = st.columns(2)
    with t5a:
        sel_pt = st.multiselect(
            "Priority Tier",
            ["P1 - Immediate","P2 - Urgent","P3 - Planned",
             "P4 - Monitor","P5 - Healthy"],
            default=["P1 - Immediate","P2 - Urgent"],
            key="t2_pt",
        )
    with t5b:
        t5_srch = st.text_input("🔍 Search", placeholder="hostname, model, site...",
                                key="t5_srch")

    t5 = ml_df[
        ml_df["priority_tier"].isin(sel_pt)
    ].sort_values("priority_score", ascending=False)

    if t5_srch:
        m5 = t5[["hostname","model","site_name","affiliate","device_type"]]\
               .apply(lambda c: c.astype(str)
                      .str.contains(t5_srch, case=False, na=False)).any(axis=1)
        t5 = t5[m5]

    t5_cols = ["hostname","model","device_type","site_name","affiliate",
               "risk_tier","predicted_risk_tier","priority_score","priority_tier",
               "total_refresh_cost","repl_device","eos_date","eol_date"]
    t5_cols = [c for c in t5_cols if c in t5.columns]
    t5d = t5[t5_cols].copy()
    t5d["eos_date"] = pd.to_datetime(t5d["eos_date"], errors="coerce")\
                        .dt.strftime("%Y-%m-%d").fillna("")
    t5d["eol_date"] = pd.to_datetime(t5d["eol_date"], errors="coerce")\
                        .dt.strftime("%Y-%m-%d").fillna("")
    t5d["priority_score"]     = t5d["priority_score"]\
                                  .apply(lambda x: f"{x:.1f}")
    t5d["total_refresh_cost"] = t5d["total_refresh_cost"]\
                                  .apply(lambda x: f"${x:,.0f}" if x>0 else "")

    st.caption(f"Showing {len(t5d):,} devices")
    st.dataframe(t5d, width="stretch", height=500, column_config={
        "priority_score":      st.column_config.TextColumn("Score",       width="small"),
        "priority_tier":       st.column_config.TextColumn("Priority",    width="medium"),
        "risk_tier":           st.column_config.TextColumn("Actual Risk", width="small"),
        "predicted_risk_tier": st.column_config.TextColumn("ML Risk",     width="small"),
        "total_refresh_cost":  st.column_config.TextColumn("Cost",        width="medium"),
        "repl_device":         st.column_config.TextColumn("Replacement", width="medium"),
    })

    st.markdown("---")
    n_known = (ml_df['prediction_confidence']==1.0).sum()
    n_pred  = (ml_df['prediction_confidence']<1.0).sum()
    st.caption(
        f"ML: Random Forest · Trained on {n_known:,} devices · "
        f"Predicted {n_pred:,} unknowns · UA Innovate 2026"
    )



# ══════════════════════════════════════════════════════════
#  TAB 3 — STRATEGIC PLANNING
# ══════════════════════════════════════════════════════════
with tab3:
    st.markdown(
        "<h1 style='font-size:24px;font-weight:700;margin-bottom:2px;'>"
        "🗺️ Strategic Planning</h1>"
        "<p style='color:#6e7781;font-size:13px;margin-top:0;'>"
        "Overdue devices · EoL timeline · Site co-lifecycle clustering · "
        "Lifecycle vs security & cost</p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    TODAY = pd.Timestamp("today").normalize()

    # ── SECTION 1: Overdue Devices (most critical — shown first) ──
    st.markdown("## 1 · Devices Past Recommended Lifecycle — Still in Production")
    st.markdown(
        '<div class="insight-box">'
        '⚠️ <b>These devices are active in production but have already passed their '
        'End of Life or End of Sale date.</b> Past EoL = zero security patches, '
        'no firmware updates, no TAC support. Every day past these dates is '
        'compounding operational and security risk.</div>',
        unsafe_allow_html=True,
    )

    overdue = df.copy()
    overdue["days_past_eol"] = ((TODAY - overdue["eol_date"]).dt.days).clip(lower=0)
    overdue["days_past_eos"] = ((TODAY - overdue["eos_date"]).dt.days).clip(lower=0)

    past_eol_df = overdue[
        overdue["eol_date"].notna() & (overdue["eol_date"] < TODAY)
    ].sort_values("days_past_eol", ascending=False)

    past_eos_only_df = overdue[
        overdue["eos_date"].notna() & (overdue["eos_date"] < TODAY) &
        (overdue["eol_date"].isna() | (overdue["eol_date"] >= TODAY))
    ].sort_values("days_past_eos", ascending=False)

    max_days = int(past_eol_df["days_past_eol"].max()) if len(past_eol_df) > 0 else 0

    od1, od2, od3, od4 = st.columns(4)
    kpi(od1, "critical", "Past End of Life",     f"{len(past_eol_df):,}",
        "No patches or support")
    kpi(od2, "high",     "Past EoS (EoL future)", f"{len(past_eos_only_df):,}",
        "Limited support remaining")
    kpi(od3, "critical", "Longest Overdue",       f"{max_days:,} days",
        f"≈ {max_days//365} yrs past EoL")
    eol_cost = past_eol_df["total_refresh_cost"].sum()
    kpi(od4, "cost",     "Cost to Remediate EoL", f"${eol_cost/1e6:.1f}M",
        "Past EoL devices only")

    st.markdown("<br>", unsafe_allow_html=True)

    # Load queue here so quick-add works
    _od_queue_file = "replacement_queue.csv"
    _od_queue = pd.read_csv(_od_queue_file, keep_default_na=False, na_values=[""])                 if os.path.exists(_od_queue_file) else                 pd.DataFrame(columns=["hostname","serial","model","device_type","site_name",
                                      "affiliate","state","risk_tier","eol_date",
                                      "total_refresh_cost","repl_device","added_by",
                                      "added_date","notes"])
    _already_queued = set(_od_queue["hostname"].tolist())

    def _quick_add_to_queue(source_df, tab_key):
        """Render a quick-add widget below an overdue table."""
        available = source_df[~source_df["hostname"].isin(_already_queued)]["hostname"].tolist()
        if not available:
            st.success("✅ All devices in this list are already in the replacement queue.")
            return
        st.markdown(
            "<p style='font-size:12px;color:#6e7781;margin-top:4px;'>"
            "Select one or more devices below to add directly to the Replacement Queue.</p>",
            unsafe_allow_html=True,
        )
        qa_col1, qa_col2, qa_col3 = st.columns([3, 2, 1])
        with qa_col1:
            qa_selected = st.multiselect(
                "Add to Replacement Queue",
                available,
                placeholder="Select devices...",
                key=f"qa_sel_{tab_key}",
            )
        with qa_col2:
            qa_by = st.text_input("Added by", placeholder="Name / Team",
                                  key=f"qa_by_{tab_key}")
        with qa_col3:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("➕ Add Selected", key=f"qa_btn_{tab_key}",
                         use_container_width=True):
                if qa_selected:
                    new_rows = []
                    for host in qa_selected:
                        row = df[df["hostname"] == host]
                        if len(row) == 0:
                            continue
                        row = row.iloc[0]
                        new_rows.append({
                            "hostname":           host,
                            "serial":             str(row.get("serial","")),
                            "model":              str(row.get("model","")),
                            "device_type":        str(row.get("device_type","")),
                            "site_name":          str(row.get("site_name","")),
                            "affiliate":          str(row.get("affiliate","")),
                            "state":              str(row.get("state","")),
                            "risk_tier":          str(row.get("risk_tier","")),
                            "eol_date":           str(row.get("eol_date",""))[:10],
                            "total_refresh_cost": str(row.get("total_refresh_cost","")),
                            "repl_device":        str(row.get("repl_device","")),
                            "added_by":           qa_by or "Strategic Planning",
                            "added_date":         TODAY.strftime("%Y-%m-%d"),
                            "notes":              "Added from overdue devices list",
                        })
                    updated = pd.concat([_od_queue, pd.DataFrame(new_rows)],
                                        ignore_index=True)
                    updated.to_csv(_od_queue_file, index=False)
                    st.success(f"✅ Added {len(new_rows)} device(s) to the Replacement Queue.")
                    st.rerun()
                else:
                    st.warning("Select at least one device first.")

    od_tab_a, od_tab_b = st.tabs(["🔴 Past End of Life", "🟡 Past End of Sale"])

    with od_tab_a:
        disp_cols = ["hostname","model","device_type","site_name","affiliate",
                     "state","eol_date","days_past_eol","total_refresh_cost","repl_device"]
        disp_cols = [c for c in disp_cols if c in past_eol_df.columns]
        d = past_eol_df[disp_cols].copy()
        d["eol_date"] = d["eol_date"].dt.strftime("%Y-%m-%d")
        d["total_refresh_cost"] = d["total_refresh_cost"].apply(
            lambda x: f"${x:,.0f}" if x > 0 else "")
        st.caption(f"{len(d):,} devices past End of Life — sorted by days overdue (worst first)")
        st.dataframe(d, width="stretch", height=380, column_config={
            "days_past_eol":      st.column_config.NumberColumn("Days Past EoL"),
            "total_refresh_cost": st.column_config.TextColumn("Refresh Cost"),
            "repl_device":        st.column_config.TextColumn("Replacement"),
        })
        _quick_add_to_queue(past_eol_df, "eol")

    with od_tab_b:
        disp_cols2 = ["hostname","model","device_type","site_name","affiliate",
                      "state","eos_date","days_past_eos","eol_date","total_refresh_cost","repl_device"]
        disp_cols2 = [c for c in disp_cols2 if c in past_eos_only_df.columns]
        d2 = past_eos_only_df[disp_cols2].copy()
        d2["eos_date"] = d2["eos_date"].dt.strftime("%Y-%m-%d")
        d2["eol_date"] = d2["eol_date"].dt.strftime("%Y-%m-%d").fillna("—")
        d2["total_refresh_cost"] = d2["total_refresh_cost"].apply(
            lambda x: f"${x:,.0f}" if x > 0 else "")
        st.caption(f"{len(d2):,} devices past End of Sale — EoL date still in the future")
        st.dataframe(d2, width="stretch", height=380, column_config={
            "days_past_eos":      st.column_config.NumberColumn("Days Past EoS"),
            "total_refresh_cost": st.column_config.TextColumn("Refresh Cost"),
            "repl_device":        st.column_config.TextColumn("Replacement"),
        })
        _quick_add_to_queue(past_eos_only_df, "eos")

    st.markdown("---")

    # ── SECTION 2: EoL Timeline ───────────────────────────
    st.markdown("## 2 · Upcoming End of Life Timeline")
    st.markdown(
        '<div class="insight-box">'
        '📅 <b>All EoS dates in this portfolio have already passed.</b> '
        'This section focuses on upcoming <b>End of Life</b> dates — the hard deadline '
        'after which devices receive zero patches, firmware, or support. '
        'Use this to schedule procurement and project execution before EoL hits.</div>',
        unsafe_allow_html=True,
    )

    has_eol = df[df["eol_date"].notna()].copy()
    future_eol = has_eol[has_eol["eol_date"] > TODAY].copy()
    future_eol["months_to_eol"] = ((future_eol["eol_date"] - TODAY).dt.days / 30.44)

    eol_12m = (future_eol["months_to_eol"] <= 12).sum()
    eol_24m = (future_eol["months_to_eol"] <= 24).sum()
    eol_36m = (future_eol["months_to_eol"] <= 36).sum()
    eol_total = len(future_eol)

    tl1, tl2, tl3, tl4 = st.columns(4)
    kpi(tl1, "critical", "EoL ≤ 12 Months", f"{eol_12m:,}",  "Urgent — plan now")
    kpi(tl2, "high",     "EoL ≤ 24 Months", f"{eol_24m:,}",  "This / next FY")
    kpi(tl3, "cost",     "EoL ≤ 36 Months", f"{eol_36m:,}",  "Medium horizon")
    kpi(tl4, "total",    "Total Future EoL", f"{eol_total:,}", "Any future date")

    st.markdown("<br>", unsafe_allow_html=True)

    # Wave chart — by quarter, all future EoL
    if len(future_eol) > 0:
        future_eol["eol_quarter"] = future_eol["eol_date"].dt.to_period("Q").astype(str)
        eol_wave = future_eol.groupby("eol_quarter").agg(
            count=("hostname","count"),
            total_cost=("total_refresh_cost","sum"),
        ).reset_index().sort_values("eol_quarter")

        # Stacked bar by affiliate — each color = one affiliate
        import colorsys
        affiliates_eol = sorted(future_eol["affiliate"].dropna().unique().tolist())
        def _aff_color(i, n):
            h = (i / max(n, 1)) * 0.82  # spread hues across spectrum
            r, g, b = colorsys.hsv_to_rgb(h, 0.65, 0.85)
            return "#{:02x}{:02x}{:02x}".format(int(r*255), int(g*255), int(b*255))
        aff_colors = {a: _aff_color(i, len(affiliates_eol))
                      for i, a in enumerate(affiliates_eol)}

        all_quarters = sorted(future_eol["eol_quarter"].unique().tolist())
        fig_wave = go.Figure()
        for aff in affiliates_eol:
            aff_data = future_eol[future_eol["affiliate"] == aff]
            aff_wave = aff_data.groupby("eol_quarter").size().reindex(
                all_quarters, fill_value=0)
            fig_wave.add_trace(go.Bar(
                x=all_quarters,
                y=aff_wave.values,
                name=aff,
                marker_color=aff_colors[aff],
                hovertemplate=f"<b>%{{x}}</b><br>{aff}: %{{y:,}} devices<extra></extra>",
            ))
        # Cost line on secondary axis
        fig_wave.add_trace(go.Scatter(
            x=eol_wave["eol_quarter"],
            y=eol_wave["total_cost"] / 1e6,
            name="Refresh Cost ($M)",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color="#0969da", width=2),
            marker=dict(size=6),
            hovertemplate="<b>%{x}</b><br>Cost: $%{y:.2f}M<extra></extra>",
        ))
        fig_wave.update_layout(**theme(
            height=380,
            barmode="stack",
            title="Devices Reaching End of Life by Quarter — by Affiliate",
            legend=dict(orientation="h", y=1.1, font=dict(size=10)),
            xaxis=dict(title="Quarter", gridcolor="#e8ecf0", tickangle=-30),
            yaxis=dict(title="Devices Expiring", gridcolor="#e8ecf0"),
            yaxis2=dict(title="Refresh Cost ($M)", overlaying="y",
                        side="right", gridcolor="#e8ecf0", showgrid=False),
        ))
        st.plotly_chart(fig_wave, width="stretch")

        # Upcoming EoL table — next 24 months
        st.markdown('<div class="section-header">Devices with EoL in Next 24 Months</div>',
                    unsafe_allow_html=True)
        upcoming_eol = future_eol[future_eol["months_to_eol"] <= 24]\
                       .sort_values("eol_date")[
                           ["hostname","model","device_type","site_name",
                            "affiliate","state","eol_date",
                            "total_refresh_cost","repl_device"]
                       ].copy()
        upcoming_eol["eol_date"] = upcoming_eol["eol_date"].dt.strftime("%Y-%m-%d")
        upcoming_eol["total_refresh_cost"] = upcoming_eol["total_refresh_cost"].apply(
            lambda x: f"${x:,.0f}" if x > 0 else "")
        st.caption(f"{len(upcoming_eol):,} devices reaching EoL within 24 months")
        st.dataframe(upcoming_eol, width="stretch", height=360, column_config={
            "total_refresh_cost": st.column_config.TextColumn("Refresh Cost"),
            "repl_device":        st.column_config.TextColumn("Replacement"),
        })
    else:
        st.info("No devices with future EoL dates found.")

    st.markdown("---")


    st.markdown("---")

    # ── SECTION 3: Refresh Investment Priority ────────────
    st.markdown("## 3 · Where to Prioritize Refresh to Reduce Operational Risk")
    st.markdown(
        '<div class="insight-box">'
        '🎯 <b>Based on confirmed lifecycle data only</b> — devices with known Critical, High, '
        'Medium, or Low risk tiers. Unknown devices are excluded. Sites are scored by risk '
        'concentration and replacement cost. Circle size on the map reflects urgency — '
        'bigger = higher priority score.</div>',
        unsafe_allow_html=True,
    )

    known_risk = df[df["risk_tier"].isin(["Critical","High","Medium","Low"])].copy()
    known_risk["risk_score"] = known_risk["risk_tier"].map(
        {"Critical":100, "High":75, "Medium":40, "Low":15}
    )

    site_pri = known_risk.dropna(subset=["latitude","longitude"]).groupby(
        ["site_code","site_name","latitude","longitude","affiliate","state"]
    ).agg(
        device_count  =("hostname","count"),
        critical      =("risk_tier", lambda x: (x=="Critical").sum()),
        high          =("risk_tier", lambda x: (x=="High").sum()),
        total_cost    =("total_refresh_cost","sum"),
        avg_risk_score=("risk_score","mean"),
    ).reset_index()

    if len(site_pri) > 0:
        max_cost = site_pri["total_cost"].max() or 1
        site_pri["priority_score"] = (
            0.6 * site_pri["avg_risk_score"] +
            0.4 * (site_pri["total_cost"] / max_cost * 100)
        ).round(1)
        site_pri["priority_tier"] = site_pri["priority_score"].apply(
            lambda s: "P1 — Immediate" if s>=80 else
                      "P2 — Urgent"   if s>=60 else
                      "P3 — Planned"  if s>=40 else "P4 — Monitor"
        )

        p1_sites = (site_pri["priority_tier"]=="P1 — Immediate").sum()
        p2_sites = (site_pri["priority_tier"]=="P2 — Urgent").sum()
        p1_cost  = site_pri.loc[site_pri["priority_tier"]=="P1 — Immediate","total_cost"].sum()
        p12_cost = site_pri.loc[site_pri["priority_tier"].isin(
                       ["P1 — Immediate","P2 — Urgent"]),"total_cost"].sum()

        pk1,pk2,pk3,pk4 = st.columns(4)
        kpi(pk1,"critical","P1 Sites",       f"{p1_sites:,}",         "Immediate action")
        kpi(pk2,"high",    "P2 Sites",       f"{p2_sites:,}",         "Urgent planning")
        kpi(pk3,"cost",    "P1 Invest Cost", f"${p1_cost/1e6:.1f}M",  "To clear P1 sites")
        kpi(pk4,"cost",    "P1+P2 Cost",     f"${p12_cost/1e6:.1f}M", "To clear P1+P2")

        st.markdown("<br>", unsafe_allow_html=True)

        def _hav3(lat1, lon1, lat2, lon2):
            R = 3958.8
            la1,lo1,la2,lo2 = map(np.radians,[lat1,lon1,lat2,lon2])
            a = np.sin((la2-la1)/2)**2+np.cos(la1)*np.cos(la2)*np.sin((lo2-lo1)/2)**2
            return R*2*np.arcsin(np.sqrt(a))

        n_sp = len(site_pri)
        par3 = np.arange(n_sp)
        def _find3(p, i):
            while p[i]!=i: p[i]=p[p[i]]; i=p[i]
            return i
        lats_sp = site_pri["latitude"].values
        lons_sp = site_pri["longitude"].values
        for i in range(n_sp):
            for j in range(i+1,n_sp):
                if _hav3(lats_sp[i],lons_sp[i],lats_sp[j],lons_sp[j]) <= 100:
                    ri,rj = _find3(par3,i),_find3(par3,j)
                    if ri!=rj: par3[ri]=rj
        site_pri = site_pri.copy()
        site_pri["_cid"] = [_find3(par3,i) for i in range(n_sp)]
        cid_priority = site_pri.groupby("_cid")["priority_score"].mean().sort_values(ascending=False)
        cid_label = {cid: f"Zone {i+1}" for i, cid in enumerate(cid_priority.index)}
        site_pri["zone"] = site_pri["_cid"].map(cid_label)

        _pri_raw = site_pri["priority_score"].values
        _pri_min = _pri_raw.min()
        _pri_max = max(_pri_raw.max(), _pri_min+1)
        site_pri["_dot"] = ((_pri_raw - _pri_min) / (_pri_max - _pri_min) * 0.9 + 0.1)

        TIER_COLORS_3 = {
            "P1 — Immediate":"#f85149",
            "P2 — Urgent":   "#e3b341",
            "P3 — Planned":  "#a0aab4",
            "P4 — Monitor":  "#0969da",
        }

        st.markdown('<div class="section-header">Site Priority Map — Circle Size = Urgency Score</div>',
                    unsafe_allow_html=True)
        fig_pri_map = px.scatter_map(
            site_pri,
            lat="latitude", lon="longitude",
            color="priority_tier",
            color_discrete_map=TIER_COLORS_3,
            size="_dot", size_max=24,
            hover_name="site_name",
            hover_data={
                "affiliate":True, "state":True,
                "critical":True, "high":True,
                "priority_score":True,
                "total_cost":":$,.0f",
                "zone":True,
                "priority_tier":False,
                "latitude":False,"longitude":False,
                "_dot":False,"_cid":False,
                "avg_risk_score":False,"device_count":False,
            },
            zoom=5, center={"lat":33.5,"lon":-86.8},
            map_style="carto-positron", height=480,
            category_orders={"priority_tier":[
                "P1 — Immediate","P2 — Urgent","P3 — Planned","P4 — Monitor"]},
        )
        fig_pri_map.update_layout(**theme(
            margin=dict(l=0,r=0,t=0,b=0),
            legend=dict(orientation="h", y=1.02, font=dict(size=11),
                        title=dict(text="Priority")),
        ))
        st.plotly_chart(fig_pri_map, width="stretch")

        st.markdown('<div class="section-header">Site-Level Priority Ranking</div>',
                    unsafe_allow_html=True)
        site_disp = site_pri.sort_values("priority_score", ascending=False)[
            ["site_name","affiliate","state","zone","priority_tier",
             "priority_score","critical","high","device_count","total_cost"]
        ].copy()
        site_disp["priority_score"] = site_disp["priority_score"].apply(lambda x: f"{x:.1f}")
        site_disp["total_cost"]     = site_disp["total_cost"].apply(lambda x: f"${x:,.0f}")
        st.caption(f"{len(site_disp):,} sites with known risk data — ranked by priority score")
        st.dataframe(site_disp, width="stretch", height=420, column_config={
            "site_name":      st.column_config.TextColumn("Site"),
            "priority_tier":  st.column_config.TextColumn("Tier"),
            "priority_score": st.column_config.TextColumn("Score"),
            "critical":       st.column_config.NumberColumn("Critical"),
            "high":           st.column_config.NumberColumn("High"),
            "device_count":   st.column_config.NumberColumn("Devices"),
            "total_cost":     st.column_config.TextColumn("Refresh Cost"),
            "zone":           st.column_config.TextColumn("Zone"),
        })

        st.markdown('<div class="section-header">Investment Priority by Zone (100-Mile Clusters)</div>',
                    unsafe_allow_html=True)
        zone_agg = site_pri.groupby("zone").agg(
            lat       =("latitude","mean"),
            lon       =("longitude","mean"),
            sites     =("site_name","count"),
            affiliates=("affiliate", lambda x: " / ".join(sorted(x.unique()))),
            states    =("state",     lambda x: " / ".join(sorted(x.unique()))),
            critical  =("critical","sum"),
            high      =("high","sum"),
            avg_score =("priority_score","mean"),
            total_cost=("total_cost","sum"),
        ).reset_index().sort_values("avg_score", ascending=False)
        zone_agg["priority_tier"] = zone_agg["avg_score"].apply(
            lambda s: "P1 — Immediate" if s>=80 else
                      "P2 — Urgent"   if s>=60 else
                      "P3 — Planned"  if s>=40 else "P4 — Monitor"
        )
        _zraw = zone_agg["avg_score"].values
        _zmin = _zraw.min()
        _zmax = max(_zraw.max(), _zmin+1)
        zone_agg["_zdot"] = ((_zraw - _zmin)/(_zmax - _zmin)*0.9 + 0.1)

        # Assign each zone a hex color interpolated red→grey by avg_score rank
        def _score_to_color(score, s_min, s_max):
            """Highest score = #f85149 (red), lowest = #a0aab4 (grey)"""
            import colorsys
            t = (score - s_min) / max(s_max - s_min, 1)  # 0=lowest, 1=highest
            r1,g1,b1 = 0xa0/255, 0xaa/255, 0xb4/255  # grey
            r2,g2,b2 = 0xf8/255, 0x51/255, 0x49/255  # red
            r = r1 + (r2-r1)*t
            g = g1 + (g2-g1)*t
            b = b1 + (b2-b1)*t
            return "#{:02x}{:02x}{:02x}".format(int(r*255), int(g*255), int(b*255))

        z_smin = zone_agg["avg_score"].min()
        z_smax = zone_agg["avg_score"].max()
        zone_agg["_zcolor"] = zone_agg["avg_score"].apply(
            lambda s: _score_to_color(s, z_smin, z_smax)
        )
        zone_color_map = dict(zip(zone_agg["zone"], zone_agg["_zcolor"]))

        fig_zone_map = px.scatter_map(
            zone_agg,
            lat="lat", lon="lon",
            color="zone",
            color_discrete_map=zone_color_map,
            size="_zdot", size_max=30,
            hover_name="zone",
            hover_data={
                "affiliates":True, "states":True,
                "sites":True,
                "critical":True, "high":True,
                "avg_score":":.1f",
                "priority_tier":True,
                "total_cost":":$,.0f",
                "lat":False,"lon":False,"_zdot":False,"_zcolor":False,
            },
            zoom=5, center={"lat":33.5,"lon":-86.8},
            map_style="carto-positron", height=400,
        )
        fig_zone_map.update_layout(**theme(
            margin=dict(l=0,r=0,t=0,b=0),
            showlegend=False,
        ))
        st.plotly_chart(fig_zone_map, width="stretch")

        zone_disp = zone_agg[["zone","priority_tier","avg_score","sites",
                               "affiliates","states","critical","high","total_cost"]].copy()
        zone_disp["avg_score"]  = zone_disp["avg_score"].apply(lambda x: f"{x:.1f}")
        zone_disp["total_cost"] = zone_disp["total_cost"].apply(lambda x: f"${x:,.0f}")
        st.dataframe(zone_disp, width="stretch", height=300, column_config={
            "zone":          st.column_config.TextColumn("Zone"),
            "priority_tier": st.column_config.TextColumn("Tier"),
            "avg_score":     st.column_config.TextColumn("Avg Score"),
            "sites":         st.column_config.NumberColumn("# Sites"),
            "affiliates":    st.column_config.TextColumn("Affiliates"),
            "states":        st.column_config.TextColumn("States"),
            "critical":      st.column_config.NumberColumn("Critical"),
            "high":          st.column_config.NumberColumn("High"),
            "total_cost":    st.column_config.TextColumn("Total Refresh Cost"),
        })
    else:
        st.info("No sites with known risk data and location found.")

    st.markdown("---")

    # ── SECTION 4: Site Co-Lifecycle Clustering ────────────
    st.markdown("## 4 · Site Co-Lifecycle Clustering")
    st.markdown(
        '<div class="insight-box">'
        '🚗 <b>Field engineers travel to sites for equipment replacement. '
        'Sites close to each other can be batched into a single mobilization — '
        'reducing travel cost and project overhead.</b> Select a radius to find '
        'which at-risk sites are near enough to refresh in one trip. '
        'The tool shows the combined device count and replacement cost per cluster '
        'so you can prioritize which batches to execute first.</div>',
        unsafe_allow_html=True,
    )

    radius_mi = st.select_slider(
        "Co-Lifecycle Radius (miles) — minimum 25 mi recommended for meaningful batching",
        options=[25, 50, 100],
        value=50,
        key="cluster_radius",
    )

    def haversine(lat1, lon1, lat2, lon2):
        R = 3958.8
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
        return R * 2 * np.arcsin(np.sqrt(a))

    # Build per-site summary — all risk tiers so we show full picture
    site_sum = df.dropna(subset=["latitude","longitude"]).groupby(
        ["site_code","site_name","latitude","longitude","affiliate","state","county"]
    ).agg(
        total_devices   =("hostname","count"),
        critical        =("risk_tier", lambda x: (x=="Critical").sum()),
        high            =("risk_tier", lambda x: (x=="High").sum()),
        unknown         =("risk_tier", lambda x: (x=="Unknown").sum()),
        total_cost      =("total_refresh_cost","sum"),
    ).reset_index()
    site_sum["at_risk"] = site_sum["critical"] + site_sum["high"]

    # Only cluster sites that have at-risk devices
    at_risk_sites = site_sum[site_sum["at_risk"] > 0].reset_index(drop=True)
    n = len(at_risk_sites)

    parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i, j):
        parent[find(i)] = find(j)

    lats = at_risk_sites["latitude"].values
    lons = at_risk_sites["longitude"].values
    for i in range(n):
        for j in range(i+1, n):
            if haversine(lats[i], lons[i], lats[j], lons[j]) <= radius_mi:
                union(i, j)

    at_risk_sites["cluster_id"] = [find(i) for i in range(n)]
    cluster_sizes = at_risk_sites["cluster_id"].value_counts()
    at_risk_sites["cluster_size"] = at_risk_sites["cluster_id"].map(cluster_sizes)

    # Only keep multi-site clusters
    multi = at_risk_sites[at_risk_sites["cluster_size"] > 1].copy()
    standalone = at_risk_sites[at_risk_sites["cluster_size"] == 1].copy()

    # Assign readable cluster labels
    unique_clusters = multi["cluster_id"].unique()
    cluster_label_map = {cid: f"Cluster {i+1}" for i, cid in enumerate(unique_clusters)}
    multi["cluster_label"] = multi["cluster_id"].map(cluster_label_map)
    standalone["cluster_label"] = "Standalone"
    all_sites = pd.concat([multi, standalone])

    n_clusters    = len(unique_clusters)
    n_in_clusters = len(multi)
    batch_cost    = multi["total_cost"].sum()
    batch_devices = multi["at_risk"].sum()

    ck1, ck2, ck3, ck4 = st.columns(4)
    kpi(ck1, "cost",  "Radius",                f"{radius_mi} mi",       "Search distance")
    kpi(ck2, "total", "Batchable Clusters",    f"{n_clusters:,}",        "Groups to co-lifecycle")
    kpi(ck3, "total", "Sites in Clusters",     f"{n_in_clusters:,}",     "Can share mobilization")
    kpi(ck4, "cost",  "Combined At-Risk Cost", f"${batch_cost/1e6:.1f}M","Critical+High in clusters")

    st.markdown("<br>", unsafe_allow_html=True)

    # Map — color by cluster
    CLUSTER_PALETTE = [
        "#e64c4c","#e6844c","#e6c84c","#84c84c","#4cc8a0",
        "#4caae6","#6b4ce6","#c84ce6","#e64ca0","#4ce6e6",
    ]
    def get_color(label):
        if label == "Standalone":
            return "#c9d1d9"
        num = int(label.split(" ")[1]) - 1
        return CLUSTER_PALETTE[num % len(CLUSTER_PALETTE)]

    all_sites["color"] = all_sites["cluster_label"].apply(get_color)

    # Dot size inversely proportional to cluster size —
    # dense clusters get smaller dots to avoid overlap
    all_sites["_dot"] = all_sites["cluster_label"].map(
        lambda lbl: 1.0 / max(1, (all_sites["cluster_label"]==lbl).sum())
        if lbl != "Standalone" else 0.06
    )
    # Normalise so the largest dot hits size_max=16
    _dot_max = all_sites["_dot"].max()
    all_sites["_dot"] = (all_sites["_dot"] / _dot_max).clip(lower=0.01)
    fig_clust = px.scatter_map(
        all_sites,
        lat="latitude", lon="longitude",
        color="cluster_label",
        size="_dot", size_max=16,
        hover_name="site_name",
        hover_data={
            "affiliate":True, "state":True,
            "critical":True, "high":True,
            "at_risk":True,
            "total_cost":":$,.0f",
            "cluster_label":False,
            "latitude":False, "longitude":False,
            "total_devices":False, "cluster_id":False,
            "cluster_size":False, "unknown":False, "color":False,
            "_dot":False,
        },
        zoom=5, center={"lat":33.5, "lon":-86.8},
        map_style="carto-positron", height=480,
        color_discrete_sequence=CLUSTER_PALETTE + ["#c9d1d9"],
    )
    fig_clust.update_layout(**theme(
        margin=dict(l=0,r=0,t=0,b=0),
        legend=dict(orientation="h", y=1.02, font=dict(size=10),
                    title=dict(text="Cluster")),
    ))
    st.plotly_chart(fig_clust, width="stretch")

    # Cluster summary table
    if n_clusters > 0:
        st.markdown('<div class="section-header">Cluster Batching Opportunities</div>',
                    unsafe_allow_html=True)
        st.markdown(
            "<p style='font-size:13px;color:#6e7781;margin-bottom:12px;'>"
            "Each row is one field mobilization. Sort by <b>Combined Cost</b> to find "
            "the highest-value batches, or by <b>At-Risk Devices</b> to prioritize "
            "by urgency.</p>",
            unsafe_allow_html=True,
        )
        cluster_tbl = multi.groupby("cluster_label").agg(
            num_sites      =("site_name","count"),
            sites          =("site_name",   lambda x: " · ".join(sorted(x))),
            states         =("state",       lambda x: " / ".join(sorted(x.unique()))),
            affiliates     =("affiliate",   lambda x: " / ".join(sorted(x.unique()))),
            critical       =("critical",    "sum"),
            high           =("high",        "sum"),
            at_risk_devices=("at_risk",     "sum"),
            total_devices  =("total_devices","sum"),
            combined_cost  =("total_cost",  "sum"),
        ).reset_index().sort_values("combined_cost", ascending=False)
        cluster_tbl["combined_cost"] = cluster_tbl["combined_cost"].apply(
            lambda x: f"${x:,.0f}")
        st.dataframe(cluster_tbl, width="stretch", height=320, column_config={
            "cluster_label":    st.column_config.TextColumn("Cluster"),
            "num_sites":        st.column_config.NumberColumn("# Sites"),
            "sites":            st.column_config.TextColumn("Sites", width="large"),
            "states":           st.column_config.TextColumn("States"),
            "affiliates":       st.column_config.TextColumn("Affiliates"),
            "critical":         st.column_config.NumberColumn("Critical"),
            "high":             st.column_config.NumberColumn("High"),
            "at_risk_devices":  st.column_config.NumberColumn("At-Risk Devices"),
            "total_devices":    st.column_config.NumberColumn("Total Devices"),
            "combined_cost":    st.column_config.TextColumn("Combined Cost"),
        })
    else:
        st.info(f"No sites with at-risk devices found within {radius_mi} miles of each other.")

    st.markdown("---")

    # ── SECTION 5: Lifecycle vs Security & Cost ───────────
    st.markdown("## 5 · Security Exposure from Lifecycle Status")
    st.markdown(
        '<div class="insight-box">'
        '🔒 <b>What this shows:</b> When a device passes End of Life, Cisco stops '
        'releasing security patches and firmware updates. Every vulnerability '
        'discovered after that date is permanently unpatched on that device. '
        'This section quantifies <i>how exposed</i> the portfolio is — '
        'grouping devices by how long they\'ve been without patches — '
        'and shows what it costs to eliminate each exposure tier.</div>',
        unsafe_allow_html=True,
    )

    sec = df.copy()
    def security_tier(row):
        eol, eos = row["eol_date"], row["eos_date"]
        if pd.notnull(eol) and eol < TODAY:
            days = (TODAY - eol).days
            if days > 1825: return "🔴 Critical — 5+ Years Unpatched"
            if days > 730:  return "🔴 Critical — 2–5 Years Unpatched"
            return "🟠 High — Past EoL (<2 Years)"
        if pd.notnull(eos) and eos < TODAY:
            return "🟡 Medium — Past EoS, EoL Future"
        if pd.notnull(eol):
            months = (eol - TODAY).days / 30.44
            if months <= 12: return "🔵 Low — EoL Within 12 Months"
            if months <= 24: return "🟢 Watch — EoL Within 24 Months"
            return "✅ Healthy — EoL 2+ Years Away"
        return "⚪ Unknown — No Lifecycle Data"

    sec["security_tier"] = sec.apply(security_tier, axis=1)

    tier_order = [
        "🔴 Critical — 5+ Years Unpatched",
        "🔴 Critical — 2–5 Years Unpatched",
        "🟠 High — Past EoL (<2 Years)",
        "🟡 Medium — Past EoS, EoL Future",
        "🔵 Low — EoL Within 12 Months",
        "🟢 Watch — EoL Within 24 Months",
        "✅ Healthy — EoL 2+ Years Away",
        "⚪ Unknown — No Lifecycle Data",
    ]
    tier_colors = {
        "🔴 Critical — 5+ Years Unpatched":  "#7d1f1f",
        "🔴 Critical — 2–5 Years Unpatched": "#f85149",
        "🟠 High — Past EoL (<2 Years)":     "#e3b341",
        "🟡 Medium — Past EoS, EoL Future":  "#f0883e",
        "🔵 Low — EoL Within 12 Months":     "#0969da",
        "🟢 Watch — EoL Within 24 Months":   "#3fb950",
        "✅ Healthy — EoL 2+ Years Away":    "#2da44e",
        "⚪ Unknown — No Lifecycle Data":    "#c9d1d9",
    }

    sec_agg = sec.groupby("security_tier").agg(
        device_count=("hostname","count"),
        total_cost=("total_refresh_cost","sum"),
    ).reindex(tier_order).fillna(0).reset_index()
    sec_agg = sec_agg[sec_agg["device_count"] > 0]

    sc1, sc2 = st.columns(2)
    with sc1:
        st.markdown('<div class="section-header">Devices by Security Exposure Tier</div>',
                    unsafe_allow_html=True)
        fig_sec = px.bar(
            sec_agg.sort_values("device_count"),
            x="device_count", y="security_tier",
            orientation="h",
            color="security_tier",
            color_discrete_map=tier_colors,
            text="device_count",
            height=360,
        )
        fig_sec.update_traces(textposition="outside",
                              texttemplate="%{text:,}")
        fig_sec.update_layout(**theme(showlegend=False,
            xaxis=dict(title="Number of Devices", gridcolor="#e8ecf0"),
            yaxis=dict(title="", gridcolor="#e8ecf0"),
        ))
        st.plotly_chart(fig_sec, width="stretch")

    with sc2:
        st.markdown('<div class="section-header">Remediation Cost by Exposure Tier</div>',
                    unsafe_allow_html=True)
        fig_cost = px.bar(
            sec_agg.sort_values("total_cost"),
            x="total_cost", y="security_tier",
            orientation="h",
            color="security_tier",
            color_discrete_map=tier_colors,
            text=sec_agg.sort_values("total_cost")["total_cost"].apply(
                lambda x: f"${x/1e6:.1f}M"),
            height=360,
        )
        fig_cost.update_traces(textposition="outside")
        fig_cost.update_layout(**theme(showlegend=False,
            xaxis=dict(title="Remediation Cost ($)", gridcolor="#e8ecf0"),
            yaxis=dict(title="", gridcolor="#e8ecf0"),
        ))
        st.plotly_chart(fig_cost, width="stretch")

    # Summary table
    st.markdown('<div class="section-header">Security Exposure Summary</div>',
                unsafe_allow_html=True)
    sec_disp = sec_agg.copy()
    sec_disp["total_cost"] = sec_disp["total_cost"].apply(lambda x: f"${x:,.0f}")
    sec_disp["avg_cost"]   = (sec.groupby("security_tier")["total_refresh_cost"]
                               .mean().reindex(sec_agg["security_tier"])
                               .values)
    sec_disp["avg_cost"]   = sec_disp["avg_cost"].apply(
        lambda x: f"${x:,.0f}" if x > 0 else "—")
    st.dataframe(sec_disp, width="stretch", height=280, column_config={
        "security_tier":  st.column_config.TextColumn("Security Exposure Level", width="large"),
        "device_count":   st.column_config.NumberColumn("Devices"),
        "total_cost":     st.column_config.TextColumn("Total Remediation Cost"),
        "avg_cost":       st.column_config.TextColumn("Avg Cost / Device"),
    })





    st.caption("Southern Company · UA Innovate 2026 · Strategic Planning")
# ══════════════════════════════════════════════════════════
#  TAB 4 — REPLACEMENT QUEUE & EXCEPTIONS
# ══════════════════════════════════════════════════════════
with tab4:
    st.markdown(
        "<h1 style='font-size:24px;font-weight:700;margin-bottom:2px;'>"
        "📋 Replacement Queue & Exceptions</h1>"
        "<p style='color:#6e7781;font-size:13px;margin-top:0;'>"
        "Track devices approved for replacement · Flag exceptions to exclude from scope</p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    QUEUE_FILE  = "replacement_queue.csv"
    EXCEPT_FILE = "exceptions.csv"
    TODAY_STR   = pd.Timestamp("today").strftime("%Y-%m-%d")

    QUEUE_COLS  = ["hostname","serial","model","device_type","site_name",
                   "affiliate","state","risk_tier","eol_date","total_refresh_cost",
                   "repl_device","added_by","added_date","notes"]
    EXCEPT_COLS = ["hostname","serial","model","device_type","site_name",
                   "affiliate","state","risk_tier","reason","flagged_by","flagged_date"]

    def load_queue():
        if os.path.exists(QUEUE_FILE):
            return pd.read_csv(QUEUE_FILE, keep_default_na=False, na_values=[""])
        return pd.DataFrame(columns=QUEUE_COLS)

    def load_exceptions():
        if os.path.exists(EXCEPT_FILE):
            return pd.read_csv(EXCEPT_FILE, keep_default_na=False, na_values=[""])
        return pd.DataFrame(columns=EXCEPT_COLS)

    queue_df = load_queue()
    exc_df   = load_exceptions()

    # ── REPLACEMENT QUEUE ─────────────────────────────────
    st.markdown("## 🔄 Replacement Queue")
    st.markdown(
        '<div class="insight-box">'
        '✅ Devices added here have been <b>approved for replacement</b>. '
        'This is your working list for project planning — hand it to procurement, '
        'project managers, or field teams. Removing a device from this list '
        'does not delete it from the portfolio.</div>',
        unsafe_allow_html=True,
    )

    # Queue KPIs
    q_cost  = pd.to_numeric(queue_df["total_refresh_cost"], errors="coerce").sum() \
              if len(queue_df) > 0 else 0
    q1,q2,q3 = st.columns(3)
    kpi(q1,"total",    "Queued for Replacement", f"{len(queue_df):,}",    "Approved devices")
    kpi(q2,"cost",     "Queue Refresh Cost",      f"${q_cost:,.0f}",      "Total replacement cost")
    kpi(q3,"critical", "Remaining Portfolio",
        f"{len(df)-len(queue_df):,}", "Not yet queued")

    st.markdown("<br>", unsafe_allow_html=True)

    # Add device to queue
    with st.expander("➕ Add Device to Replacement Queue", expanded=True):
        add_search = st.text_input("Search by hostname or serial",
                                   placeholder="e.g. SW-ATL-001 or FTX1234...",
                                   key="q_search")
        if add_search:
            candidates = df[
                df["hostname"].astype(str).str.contains(add_search, case=False, na=False) |
                df["serial"].astype(str).str.contains(add_search, case=False, na=False)
            ].head(10)

            show_cols = ["hostname","serial","model","device_type",
                         "site_name","affiliate","risk_tier","total_refresh_cost"]
            show_cols = [c for c in show_cols if c in candidates.columns]

            if len(candidates) > 0:
                st.dataframe(candidates[show_cols], width="stretch", height=180)
                ac1, ac2 = st.columns(2)
                with ac1:
                    sel_host = st.selectbox("Select device",
                                            candidates["hostname"].tolist(),
                                            key="q_select")
                with ac2:
                    added_by = st.text_input("Added by", placeholder="Name / Team",
                                             key="q_addedby")
                notes_val = st.text_input("Notes (optional)",
                                          placeholder="e.g. Include in FY26 Q2 project",
                                          key="q_notes")
                if st.button("✅ Add to Queue", key="q_add_btn"):
                    row = df[df["hostname"]==sel_host].iloc[0]
                    already = queue_df[queue_df["hostname"]==sel_host]
                    if len(already) > 0:
                        st.warning(f"⚠️ {sel_host} is already in the queue.")
                    else:
                        new_row = {
                            "hostname":           sel_host,
                            "serial":             str(row.get("serial","")),
                            "model":              str(row.get("model","")),
                            "device_type":        str(row.get("device_type","")),
                            "site_name":          str(row.get("site_name","")),
                            "affiliate":          str(row.get("affiliate","")),
                            "state":              str(row.get("state","")),
                            "risk_tier":          str(row.get("risk_tier","")),
                            "eol_date":           str(row.get("eol_date",""))[:10],
                            "total_refresh_cost": str(row.get("total_refresh_cost","")),
                            "repl_device":        str(row.get("repl_device","")),
                            "added_by":           added_by or "Unknown",
                            "added_date":         TODAY_STR,
                            "notes":              notes_val,
                        }
                        queue_df = pd.concat(
                            [queue_df, pd.DataFrame([new_row])], ignore_index=True)
                        queue_df.to_csv(QUEUE_FILE, index=False)
                        st.success(f"✅ {sel_host} added to replacement queue.")
                        st.rerun()
            else:
                st.info("No devices found.")

    # Queue table
    if len(queue_df) > 0:
        st.markdown('<div class="section-header">Current Replacement Queue</div>',
                    unsafe_allow_html=True)
        q_srch = st.text_input("🔍 Filter queue", placeholder="hostname, site, model...",
                               key="q_filter")
        q_disp = queue_df.copy()
        if q_srch:
            mask = q_disp.apply(lambda c: c.astype(str)
                                .str.contains(q_srch, case=False, na=False)).any(axis=1)
            q_disp = q_disp[mask]
        st.caption(f"Showing {len(q_disp):,} of {len(queue_df):,} queued devices")
        st.dataframe(q_disp, width="stretch", height=380, column_config={
            "total_refresh_cost": st.column_config.TextColumn("Refresh Cost"),
            "repl_device":        st.column_config.TextColumn("Replacement"),
            "notes":              st.column_config.TextColumn("Notes", width="large"),
        })

        rm1, rm2 = st.columns([3, 1])
        with rm1:
            rem_hosts = st.multiselect(
                "🗑️ Select devices to remove from queue",
                queue_df["hostname"].tolist(),
                placeholder="Select one or more...",
                key="q_remove_multi",
            )
        with rm2:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Remove Selected", key="q_remove_btn",
                         use_container_width=True, type="primary"):
                if rem_hosts:
                    queue_df = queue_df[~queue_df["hostname"].isin(rem_hosts)]
                    queue_df.to_csv(QUEUE_FILE, index=False)
                    st.success(f"Removed {len(rem_hosts)} device(s) from queue.")
                    st.rerun()
                else:
                    st.warning("Select at least one device to remove.")

        q_csv = queue_df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Export Queue CSV", q_csv,
                           file_name="replacement_queue.csv",
                           mime="text/csv", key="q_export")
    else:
        st.info("Replacement queue is empty. Search for devices above to add them.")

    st.markdown("---")

    # ── EXCEPTIONS ────────────────────────────────────────
    st.markdown("## 🚫 Exceptions — Devices to Exclude from Scope")
    st.markdown(
        '<div class="insight-box">'
        '📋 Devices flagged here are <b>active in production but intentionally '
        'excluded</b> from lifecycle projects — e.g. already under a separate '
        'project, being decommissioned, or covered by a special contract. '
        'Exceptions are tracked with a reason and owner for audit purposes.</div>',
        unsafe_allow_html=True,
    )

    exc_cost = pd.to_numeric(exc_df["total_refresh_cost"], errors="coerce").sum() \
               if len(exc_df) > 0 and "total_refresh_cost" in exc_df.columns else 0
    e1,e2,e3 = st.columns(3)
    kpi(e1,"high",  "Total Exceptions",  f"{len(exc_df):,}",     "Excluded from scope")
    kpi(e2,"cost",  "Cost Excluded",     f"${exc_cost:,.0f}",    "Refresh cost set aside")
    kpi(e3,"total", "Net Scope Devices",
        f"{len(df)-len(queue_df)-len(exc_df):,}", "Remaining unaddressed")

    st.markdown("<br>", unsafe_allow_html=True)

    with st.expander("➕ Flag Device as Exception", expanded=True):
        exc_search = st.text_input("Search by hostname or serial",
                                   placeholder="e.g. SW-ATL-001...",
                                   key="exc_search")
        if exc_search:
            exc_cands = df[
                df["hostname"].astype(str).str.contains(exc_search, case=False, na=False) |
                df["serial"].astype(str).str.contains(exc_search, case=False, na=False)
            ].head(10)

            exc_show = ["hostname","serial","model","device_type",
                        "site_name","affiliate","risk_tier"]
            exc_show = [c for c in exc_show if c in exc_cands.columns]

            if len(exc_cands) > 0:
                st.dataframe(exc_cands[exc_show], width="stretch", height=180)
                ec1, ec2 = st.columns(2)
                with ec1:
                    exc_sel = st.selectbox("Select device",
                                           exc_cands["hostname"].tolist(),
                                           key="exc_select")
                    exc_by  = st.text_input("Flagged by", placeholder="Name / Team",
                                            key="exc_by")
                with ec2:
                    exc_reason = st.selectbox("Reason", [
                        "Already planned in separate project",
                        "Being decommissioned — do not lifecycle",
                        "Under extended support contract",
                        "Out of scope — affiliate decision",
                        "Recently refreshed",
                        "Other",
                    ], key="exc_reason")
                if st.button("🚫 Flag as Exception", key="exc_add_btn"):
                    row = df[df["hostname"]==exc_sel].iloc[0]
                    already = exc_df[exc_df["hostname"]==exc_sel] \
                              if len(exc_df) > 0 else pd.DataFrame()
                    if len(already) > 0:
                        st.warning(f"⚠️ {exc_sel} is already flagged.")
                    else:
                        new_exc = {
                            "hostname":           exc_sel,
                            "serial":             str(row.get("serial","")),
                            "model":              str(row.get("model","")),
                            "device_type":        str(row.get("device_type","")),
                            "site_name":          str(row.get("site_name","")),
                            "affiliate":          str(row.get("affiliate","")),
                            "state":              str(row.get("state","")),
                            "risk_tier":          str(row.get("risk_tier","")),
                            "total_refresh_cost": str(row.get("total_refresh_cost","")),
                            "reason":             exc_reason,
                            "flagged_by":         exc_by or "Unknown",
                            "flagged_date":       TODAY_STR,
                        }
                        exc_df = pd.concat(
                            [exc_df, pd.DataFrame([new_exc])], ignore_index=True)
                        exc_df.to_csv(EXCEPT_FILE, index=False)
                        st.success(f"🚫 {exc_sel} flagged as exception: {exc_reason}")
                        st.rerun()
            else:
                st.info("No devices found.")

    if len(exc_df) > 0:
        st.markdown('<div class="section-header">Current Exceptions</div>',
                    unsafe_allow_html=True)
        e_srch = st.text_input("🔍 Filter exceptions", key="exc_filter",
                               placeholder="hostname, reason, site...")
        e_disp = exc_df.copy()
        if e_srch:
            mask = e_disp.apply(lambda c: c.astype(str)
                                .str.contains(e_srch, case=False, na=False)).any(axis=1)
            e_disp = e_disp[mask]
        st.dataframe(e_disp, width="stretch", height=320)

        er1, er2 = st.columns(2)
        with er1:
            exc_rem = st.selectbox("Remove exception",
                                   ["— select —"] + exc_df["hostname"].tolist(),
                                   key="exc_rem")
            if exc_rem != "— select —":
                if st.button("↩️ Remove Exception", key="exc_rem_btn"):
                    exc_df = exc_df[exc_df["hostname"] != exc_rem]
                    exc_df.to_csv(EXCEPT_FILE, index=False)
                    st.success(f"Exception removed for {exc_rem}.")
                    st.rerun()
        with er2:
            e_csv = exc_df.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Export Exceptions CSV", e_csv,
                               file_name="exceptions.csv",
                               mime="text/csv", key="exc_export")
    else:
        st.info("No exceptions flagged yet.")

    st.markdown("---")
    st.caption("Southern Company · UA Innovate 2026 · Replacement Queue & Exceptions")