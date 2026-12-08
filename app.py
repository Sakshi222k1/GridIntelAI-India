"""Streamlit app:  streamlit run app.py"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bot import ForecastBot
from config import REGIONS
from data import india_history, fetch_weather, synthetic_data
from engine import EngineConfig, ForecastEngine, holdout_eval, multi_eval

st.set_page_config(page_title="GridIntel AI | Energy Intelligence", page_icon="⚡", layout="wide")
st.markdown("""<style>
.block-container {max-width: none; padding: 2.5rem 2.5rem 3rem;}
[data-testid="stSidebar"] {background:#101d30; border-right:1px solid #26384e;}
[data-testid="stMetric"] {background:linear-gradient(135deg,#17283d,#101e30); border:1px solid #2b4057; border-radius:16px; padding:20px; min-height:120px;}
[data-testid="stMetricValue"] {color:#eaf5ff; font-size:clamp(1.3rem,2.2vw,2.3rem); font-weight:650;}
[data-testid="stMetricLabel"] {color:#a5bbcf;}
[data-testid="stChatMessage"] {background:#142338;border:1px solid #293e55;border-radius:14px;}
[data-testid="stVerticalBlockBorderWrapper"] {border-color:#293e55; border-radius:16px;}
.stButton button[kind="primary"] {background:#35d9bc;color:#071b24;border:0;width:100%;font-weight:700;}
.hero {background:radial-gradient(ellipse at 90% 0%,#164b52 0%,transparent 55%),linear-gradient(110deg,#14253b,#101c2e);border:1px solid #30485d;border-radius:20px;padding:30px 34px;margin-bottom:12px;}
.hero h1 {font-size:2.5rem;color:#f0f7ff;margin:0;padding:0;letter-spacing:-.04em;}
.hero p {color:#a9c1d7;margin:10px 0 0;}
.eyebrow {color:#35d9bc;font-size:.72rem;letter-spacing:.18em;font-weight:750;margin-bottom:10px;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:5px 8px;border-radius:8px;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#20374b;}
</style>""",unsafe_allow_html=True)

TEAL="#35d9bc"
AMBER="#f2b866"

def style_chart(fig, height=420, ytitle="Demand (MW)"):
    fig.update_layout(template="plotly_dark",height=height,paper_bgcolor="#101e30",plot_bgcolor="#101e30",font=dict(color="#c2d4e5",size=13),margin=dict(l=65,r=30,t=35,b=65),legend=dict(orientation="h",y=-.18),yaxis_title=ytitle,hovermode="x unified")
    fig.update_yaxes(gridcolor="#26394d",zeroline=False)
    fig.update_xaxes(gridcolor="#203247",zeroline=False)
    return fig

def hero(title, subtitle, section):
    st.markdown(f'<div class="hero"><div class="eyebrow">GRIDINTEL / {section}</div><h1>{title}</h1><p>{subtitle}</p></div>',unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ⚡ GridIntel AI")
    st.caption("ENERGY INTELLIGENCE • RESEARCH EDITION 05")
    page = st.radio("WORKSPACE", ["Overview", "Model Lab", "Validation", "Scenario Lab", "AI Copilot", "About"], label_visibility="collapsed")
    st.divider()
    st.caption("FORECAST CONFIGURATION")
    source = st.radio("Data source", ["Indian historical CSV", "Synthetic demo (offline)"])
    region = st.selectbox("Dataset geography", list(REGIONS), format_func=lambda k: f"{k} - {REGIONS[k]['name']}")
    upload = st.file_uploader("Indian demand CSV (optional for All India)", type="csv")
    st.caption("Bundled All India historical data: Jan 2024–Jun 2025.")
    gemini_key = st.text_input("Gemini API key (optional)", value="", type="password")
    horizon = st.select_slider("Forecast horizon (hours)", [24, 48, 72, 168], value=48)
    history_days = st.slider("History to download (days)", 120, 540, 540, 20)
    fast = st.checkbox("Fast mode (14 candidates)", value=True)
    run = st.button("Run tournament & forecast", type="primary")

cfg_tz = REGIONS[region]["tz"]


if run:
    try:
        with st.spinner("Loading data..."):
            if source.startswith("Indian"):
                if upload is None and region != "INDIA":
                    st.error("Upload a regional demand CSV for this geography."); st.stop()
                full = india_history(upload if upload is not None else Path(__file__).parent / "india_hourly_demand.csv", region, history_days)
                # Historical replay: use observed weather, hide final horizon demand.
                hist, fut_temp = full.iloc[:-horizon], full.temp.iloc[-horizon:]
            else:
                full = synthetic_data(days=history_days, future_h=horizon, tz=cfg_tz)
                hist, fut_temp = full.iloc[:-horizon], full.temp.iloc[-horizon:]
        cfg = EngineConfig(
            horizon=horizon,
            train_days=history_days,
            fast=fast,
            tz=cfg_tz,
            n_folds=5 if not fast else 4,
        )
        bar = st.progress(0.0, "Starting tournament...")
        eng = ForecastEngine(cfg).fit(hist, progress=lambda f, t: bar.progress(min(f, 1.0), t))
        fc = eng.predict(fut_temp)
        bar.empty()
        st.session_state.update(eng=eng, fc=fc, full=full, cfg=cfg, region=region, chat=[],
                                bot=ForecastBot(eng, fc, REGIONS[region]["name"], cfg_tz, gemini_key or None),
                                holdout=None, multi=None, source=source)
    except Exception as ex:
        st.error(f"Run failed: {ex}"); st.stop()

if "eng" not in st.session_state:
    hero("Energy intelligence, reimagined.", "Forecast demand. Benchmark models. Explore temperature risk.", "WORKSPACE")
    cols=st.columns(3)
    for col, title, desc in zip(cols,["01 / Forecast", "02 / Validate", "03 / Explore"],["Use bundled historical demand or upload your own CSV and run the model tournament.","Compare historical replays and interval reliability.","Stress-test temperature scenarios and consult the AI copilot."]):
        with col:
            with st.container(border=True):
                st.subheader(title)
                st.write(desc)
    st.info("Choose settings in the sidebar and click **Run tournament & forecast**. "
            "Use the synthetic demo to try the app without any API keys.")
    st.stop()

eng, fc, cfg = st.session_state.eng, st.session_state.fc, st.session_state.cfg
st.caption(f"{REGIONS[st.session_state.region]['name']}  |  {cfg.horizon}-hour horizon  |  {eng.n_candidates} candidates  |  {fc.index[0].tz_convert(cfg.tz):%d %b %Y} – {fc.index[-1].tz_convert(cfg.tz):%d %b %Y}")


if page == "Overview":
    hero("Electricity demand outlook", "Hourly electricity demand • forecast uncertainty • peak planning", "01 / OVERVIEW")
    st.warning("Historical replay using observed weather; not a live forecast." if st.session_state.source.startswith("Indian") else "Synthetic demonstration — not measured Indian demand.")
    hist = eng.hist.iloc[-24 * 5:]
    fig = go.Figure()
    fig.add_scatter(x=hist.index.tz_convert(cfg.tz), y=hist["demand"], name="Actual (last 5 days)", line=dict(color="#94a9be"))
    fig.add_scatter(x=fc.index.tz_convert(cfg.tz), y=fc["upper"], line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=fc.index.tz_convert(cfg.tz), y=fc["lower"], fill="tonexty", fillcolor="rgba(53,217,188,.17)",
                    line=dict(width=0), name="90% interval")
    fig.add_scatter(x=fc.index.tz_convert(cfg.tz), y=fc["forecast"], name="Forecast", line=dict(color=TEAL, width=3))
    fig.update_layout(height=430, yaxis_title="MW", margin=dict(t=20), legend=dict(orientation="h"))
    c = st.columns(4)
    pk = fc["forecast"].idxmax()
    c[0].metric("Peak (MW)", f"{fc.loc[pk,'forecast']:,.0f}")
    c[1].metric("Peak time (local)", pk.tz_convert(cfg.tz).strftime("%a %H:%M"))
    c[2].metric("Mean (MW)", f"{fc['forecast'].mean():,.0f}")
    c[3].metric("Avg 90% band", f"+/-{(fc['upper']-fc['lower']).mean()/2:,.0f}")
    fig.add_scatter(x=[pk.tz_convert(cfg.tz)], y=[fc.loc[pk,"forecast"]], mode="markers", marker=dict(size=11,color=AMBER), name="Peak")
    left,right=st.columns([3,1])
    with left:
        st.markdown("#### Demand trajectory")
        st.plotly_chart(style_chart(fig,460), use_container_width=True)
    with right:
        with st.container(border=True):
            st.markdown("#### Peak intelligence")
            st.metric("Upper bound at peak (MW)",f"{fc.loc[pk,'upper']:,.0f}")
            st.metric("Lower bound at peak (MW)",f"{fc.loc[pk,'lower']:,.0f}")
            st.caption("Nominal 90% interval at the forecast peak hour; not a guaranteed capacity requirement.")
        with st.container(border=True):
            st.markdown("#### Model selection")
            st.write(f"{eng.n_candidates} candidates • {cfg.top_k} ensemble members")
            st.caption("Seasonal baselines are excluded from the ensemble.")
    st.download_button("Download forecast CSV", fc.to_csv().encode(), "forecast.csv")

if page == "Model Lab":
    hero("Model intelligence lab", "Benchmark candidates and inspect ensemble composition", "02 / MODEL LAB")
    st.write(f"**{eng.n_candidates} candidate models** scored on {len(eng.cv_actual)} rolling-origin folds "
             f"x {cfg.horizon} h. Top {cfg.top_k} (non-baseline) are blended with inverse-MSE weights.")
    best=eng.leaderboard.loc[eng.leaderboard.MAE.idxmin()]
    a,b,c=st.columns(3)
    a.metric("Candidates evaluated",eng.n_candidates)
    b.metric("Lowest MAE (MW)",f"{best['MAE']:,.0f}")
    c.metric("Best MAE model MAPE",f"{best['MAPE']:.2f}%")
    st.caption(f"Best by MAE: {best['model']}")
    st.dataframe(eng.leaderboard.round(2), use_container_width=True)
    fam = eng.leaderboard.groupby("family")["MAE"].min().sort_values()
    family_fig = go.Figure(go.Bar(x=fam.index, y=fam.values, marker_color=TEAL))
    family_fig.update_traces(marker_color=[TEAL]+["#577b9e"]*(len(fam)-1))
    left,right=st.columns(2)
    with left:
        st.markdown("#### Best error by model family")
        st.plotly_chart(style_chart(family_fig, 350, "Best MAE (MW)"), use_container_width=True)
    with right:
        st.markdown("#### Ensemble allocation")
        members=pd.DataFrame(eng.members,columns=["model","weight"])
        pie=go.Figure(go.Pie(labels=members.model,values=members.weight,hole=.65,textinfo="percent",marker=dict(colors=[TEAL,"#4d91db","#f2b866","#a38be8","#7897ae"])))
        style_chart(pie,350,"")
        pie.update_layout(showlegend=False,hovermode="closest")
        st.plotly_chart(pie,use_container_width=True)
    st.download_button("Export model leaderboard", eng.leaderboard.to_csv(), "leaderboard.csv")
    st.caption(f"Separate calibration windows: {eng.calibration_count}")
    st.write("**Ensemble members & weights**")
    st.table(pd.DataFrame(eng.members, columns=["model", "weight"]).round(3))

if page == "Validation":
    hero("Validation & reliability", "Historical replay performance and uncertainty calibration", "03 / VALIDATION")
    st.caption("Intervals calibrated on separate later historical windows; nominal coverage is not guaranteed for dependent time series.")
    if st.button("Run four-period validation (slow)"):
        with st.spinner("Running four independent historical replays..."):
            st.session_state.multi = multi_eval(st.session_state.full.loc[:eng.hist.index[-1]], cfg)
    if st.session_state.multi is not None:
        val=st.session_state.multi
        st.dataframe(val.round(2),use_container_width=True)
        if {"MAPE","baseline_MAPE","individual_MAPE"}.issubset(val.columns):
            vf=go.Figure()
            for label,col,color in [("Ensemble","MAPE",TEAL),("Baseline","baseline_MAPE","#7897ae"),("Individual","individual_MAPE",AMBER)]:
                vf.add_bar(x=[f"Period {i+1}" for i in range(len(val))],y=val[col],name=label,marker_color=color)
            vf.update_layout(barmode="group")
            st.plotly_chart(style_chart(vf,340,"MAPE (%)"),use_container_width=True)
        st.download_button("Download validation CSV", st.session_state.multi.to_csv(index=False), "validation.csv")
    st.write("Hides the last horizon of training history, re-runs the whole pipeline on the rest, and compares with what happened.")
    if st.button("Run hold-out test"):
        full = st.session_state.full.loc[:eng.hist.index[-1]]
        bar = st.progress(0.0)
        res, cover, out, _ = holdout_eval(full, cfg, lambda f, t: bar.progress(min(f, 1.0), t))
        bar.empty()
        st.session_state.holdout = (res, cover, out)
    if st.session_state.holdout:
        res, cover, out = st.session_state.holdout
        st.dataframe(res.round(2))
        a,b=st.columns(2)
        a.metric("Observed interval coverage",f"{cover:.1f}%")
        b.metric("Gap vs nominal 90%",f"{cover-90:+.1f} pp")
        f2 = go.Figure()
        f2.add_scatter(x=out.index.tz_convert(cfg.tz), y=out["actual"], name="Actual",line=dict(color="#94a9be"))
        f2.add_scatter(x=out.index.tz_convert(cfg.tz), y=out["forecast"], name="Forecast",line=dict(color=TEAL,width=3))
        f2.add_scatter(x=out.index.tz_convert(cfg.tz), y=out["upper"], line=dict(width=0), showlegend=False)
        f2.add_scatter(x=out.index.tz_convert(cfg.tz), y=out["lower"], fill="tonexty",fillcolor="rgba(53,217,188,.17)", line=dict(width=0), name="90% band")
        st.plotly_chart(style_chart(f2), use_container_width=True)

if page == "Scenario Lab":
    hero("Temperature sensitivity lab", "Explore counterfactual weather-driven demand changes", "04 / SCENARIO LAB")
    st.caption("Counterfactual model simulation: shifts future temperatures uniformly; other inputs and fitted models remain unchanged. Not a live forecast.")
    delta = st.slider("Temperature change (°C)", -10.0, 10.0, 0.0, 0.5)
    try:
        alt = eng.predict(fc["temp"] + delta)
        base_peak, new_peak = fc.forecast.max(), alt.forecast.max()
        base_mean, new_mean = fc.forecast.mean(), alt.forecast.mean()
        a,b,c = st.columns(3)
        a.metric("Scenario peak (MW)", f"{new_peak:,.0f}", f"{(new_peak/base_peak-1)*100:+.2f}%")
        b.metric("Scenario mean (MW)", f"{new_mean:,.0f}", f"{(new_mean/base_mean-1)*100:+.2f}%")
        c.metric("Peak change (MW)", f"{new_peak-base_peak:+,.0f}")
        sf = go.Figure()
        sf.add_scatter(x=fc.index.tz_convert(cfg.tz), y=fc.forecast, name="Original forecast", line=dict(color="#9aacc0", dash="dash"))
        sf.add_scatter(x=alt.index.tz_convert(cfg.tz), y=alt.forecast, name="Temperature scenario", line=dict(color=TEAL, width=3))
        st.plotly_chart(style_chart(sf), use_container_width=True)
        st.download_button("Export scenario CSV", pd.DataFrame({"original_MW":fc.forecast,"scenario_MW":alt.forecast,"original_temp_C":fc.temp,"scenario_temp_C":alt.temp}).to_csv(), "scenario.csv")
    except Exception as ex:
        st.error(f"Scenario failed: {ex}")

if page == "AI Copilot":
    hero("Energy intelligence copilot", "Translate model outputs into planning insights", "05 / AI COPILOT")
    st.caption("Ask about demand peaks, model performance, temperature scenarios or planning implications. Recommendations require human review.")
    bot = st.session_state.bot
    if not bot.api_key:
        st.caption("No Gemini key set - running in offline rule-based mode.")
    for m in st.session_state.chat:
        st.chat_message(m["role"]).write(m["content"])
    st.caption("Suggested questions: When is peak demand? Which model won by MAE? What if temperature rises by 5°C?")
    q = st.chat_input("e.g. When is peak demand? What if it is 6 degrees hotter? Which model won and why?")
    if q:
        st.chat_message("user").write(q)
        with st.spinner("Thinking..."):
            ans = bot.ask(q, st.session_state.chat)
        st.chat_message("assistant").write(ans)
        st.session_state.chat += [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]

if page == "About":
    hero("Inside GridIntel AI", "Methodology, architecture and research boundaries", "06 / ABOUT")
    stages=st.columns(4)
    for col, label, desc in zip(stages,["01 / Ingest","02 / Compete","03 / Calibrate","04 / Interpret"],["Demand + weather","Rolling-origin tournament","Separate interval windows","Forecast + Gemini"]):
        with col:
            with st.container(border=True):
                st.markdown(f"**{label}**")
                st.caption(desc)
    st.markdown("""**Research prototype** — combines historical electricity demand and weather features with a model tournament, weighted ensemble and Gemini-assisted interpretation.

**Workflow:** Data preparation → feature engineering → rolling-origin model selection → separate interval calibration → forecast → validation and scenario analysis.

**Limitations:** Historical replay uses observed weather, not operational weather forecasts. Nominal interval coverage is not guaranteed. The ensemble excludes seasonal baselines and may not outperform them or individual models. National weather is an equal-weight city proxy. AI recommendations are not dispatch instructions.
""")
