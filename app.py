import os, io, certifi, requests
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

st.set_page_config(page_title="Stock Predictor + Tunable Signals", layout="wide")
st.title("📈 Stock Prediction • Breakout & Bounce Entries • Buy/Sell/Hold (Tunable)")

# ============ Sidebar: Tuning ============
st.sidebar.header("Signal Settings")
agg = st.sidebar.selectbox("Signal Aggressiveness", ["Conservative","Standard","Aggressive"], index=1)

# Defaults by mode
DEFAULTS = {
    "Conservative": dict(vol_thresh=1.4, near_tol_pct=0.0, allow_weak_trend=False, rsi_bk=(55,75), rsi_bn=(42,62)),
    "Standard":     dict(vol_thresh=1.3, near_tol_pct=1.0, allow_weak_trend=False, rsi_bk=(50,80), rsi_bn=(40,65)),
    "Aggressive":   dict(vol_thresh=1.15,near_tol_pct=2.0, allow_weak_trend=True,  rsi_bk=(45,85), rsi_bn=(35,70)),
}
cfg = DEFAULTS[agg]

vol_thresh = st.sidebar.slider("Volume threshold (× 20-day avg)", 1.0, 2.0, float(cfg["vol_thresh"]), 0.05)
near_tol_pct = st.sidebar.slider("Near-breakout tolerance (%)", 0.0, 3.0, float(cfg["near_tol_pct"]), 0.25)
allow_weak_trend = st.sidebar.checkbox("Allow weak trend (skip EMA20≥EMA50 check)", value=cfg["allow_weak_trend"])
rsi_bk_low, rsi_bk_high = cfg["rsi_bk"]
rsi_bn_low, rsi_bn_high = cfg["rsi_bn"]

# ============ UI ============
top_col1, top_col2 = st.columns([2,1])
with top_col1:
    ticker = st.text_input("Single Ticker (detailed view)", value="AAPL")
with top_col2:
    period = st.selectbox("History Period", ["1y","2y","5y"], index=1)
go = st.button("Run Detailed View")

st.divider()
st.subheader("🚀 Breakout Scanner (multi-ticker)")
scan_input = st.text_input("Tickers (comma-separated)", value="AAPL, SOFI, CABA, ORIC, DNUT, XUS.TO")
scan_btn = st.button("Scan for Breakouts")

st.subheader("🌎 Full-Market Scan")
universe_mode = st.radio("Universe source", ["Live: S&P500 + Nasdaq-100 + TSX Composite", "Fallback: Built-in (smaller)"], index=0)
full_scan_btn = st.button("Run Full-Market Scan (Top 10)")

# ============ Built-in fallback universe ============
FALLBACK = sorted(set([
    "AAPL","MSFT","NVDA","AMZN","META","GOOGL","GOOG","AVGO","BRK-B","JPM","XOM","V","TSLA","UNH","LLY","JNJ",
    "WMT","PG","MA","HD","BAC","COST","ADBE","KO","PEP","PFE","CSCO","MRK","NFLX","CRM","QCOM","AMD","AMAT","TXN",
    "ORCL","LIN","ACN","NKE","CAT","CVX","IBM","SPGI","NOW","ISRG","PYPL","BKNG","ADP","MU","GILD","REGN","VRTX",
    "PANW","KLAC","LRCX","SNPS","INTU","CRWD","ZS","DDOG","MRVL","ROST","FTNT","CDNS","NXPI","SOFI","CABA","ORIC",
    "DNUT","TGTX","MXL","VVX","RY.TO","TD.TO","ENB.TO","SHOP.TO","BNS.TO","CNQ.TO","BCE.TO","TRP.TO","CNR.TO",
    "BMO.TO","SU.TO","FTS.TO","MFC.TO","T.TO","BAM.TO","CP.TO","ATD.TO","TRI.TO","FNV.TO","AEM.TO","NTR.TO","QSR.TO",
    "EMA.TO","BN.TO","WSP.TO","CSU.TO","IFC.TO","MG.TO","NA.TO","CM.TO"
]))

# ============ Live universe loaders ============
def _requests_session():
    s = requests.Session()
    s.verify = certifi.where()
    s.headers.update({"User-Agent":"Mozilla/5.0 (Mac) AppleWebKit/537.36 (KHTML, like Gecko) Chrome Safari"})
    return s

def load_sp500_live():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    r = _requests_session().get(url, timeout=20); r.raise_for_status()
    tables = pd.read_html(io.BytesIO(r.content)); df = tables[0]
    return sorted(pd.Series(df["Symbol"].astype(str).str.replace(".", "-", regex=False)).unique().tolist())

def load_nasdaq100_live():
    url = "https://en.wikipedia.org/wiki/Nasdaq-100"
    r = _requests_session().get(url, timeout=20); r.raise_for_status()
    tables = pd.read_html(io.BytesIO(r.content))
    for t in tables:
        cols = [str(c).lower() for c in t.columns]
        if "ticker" in cols or "symbol" in cols:
            col = t.columns[cols.index("ticker")] if "ticker" in cols else t.columns[cols.index("symbol")]
            return sorted(pd.Series(t[col].astype(str).str.replace(".", "-", regex=False)).unique().tolist())
    return []

def load_tsx_live():
    url = "https://en.wikipedia.org/wiki/S%26P/TSX_Composite_Index"
    r = _requests_session().get(url, timeout=20); r.raise_for_status()
    tables = pd.read_html(io.BytesIO(r.content))
    for t in tables:
        for c in t.columns:
            if "Symbol" in str(c) or "Ticker" in str(c):
                syms = t[c].astype(str).str.replace(".", "-", regex=False)
                syms = [s if s.endswith(".TO") else (s + ".TO") for s in syms]
                return sorted(pd.Series(syms).unique().tolist())
    return []

def load_universe(mode: str):
    if mode.startswith("Live"):
        try:
            sp = load_sp500_live(); ndx = load_nasdaq100_live(); tsx = load_tsx_live()
            return sorted(pd.Series(sp+ndx+tsx).unique().tolist())
        except Exception as e:
            st.warning(f"Live universe failed ({e}). Using fallback.")
            return FALLBACK
    return FALLBACK

# ============ Helpers ============
def np1d(x): return pd.Series(np.asarray(x, dtype="float64").ravel())

def next_trading_days(start_date: datetime, n: int):
    days, d = [], start_date
    while len(days) < n:
        d += timedelta(days=1)
        if d.weekday() < 5: days.append(d)
    return days

def safe_download(ticker, period="6mo", interval="1d"):
    for _ in range(2):
        try:
            df = yf.download(ticker, period=period, interval=interval, auto_adjust=False, progress=False)
            if isinstance(df, pd.DataFrame) and not df.empty:
                return df.dropna()
        except Exception:
            pass
    return pd.DataFrame()

# ============ Indicators ============
def rsi(close, period=14):
    close = np1d(close)
    delta = close.diff(); gain = delta.clip(lower=0.0); loss = (-delta).clip(lower=0.0)
    avg_gain = gain.rolling(period, min_periods=period).mean()
    avg_loss = loss.rolling(period, min_periods=period).mean()
    rs = avg_gain / (avg_loss.replace(0, np.nan))
    return (100 - (100 / (1 + rs))).fillna(method="bfill")

def ema(series, span): return np1d(series).ewm(span=span, adjust=False).mean()

def atr(df, period=14):
    h, l, c = np1d(df["High"]), np1d(df["Low"]), np1d(df["Close"])
    tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def macd(close, fast=12, slow=26, signal=9):
    close = np1d(close)
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = ema(macd_line, signal)
    return macd_line, signal_line, macd_line - signal_line

# ============ Prediction ============
def predict_next_day(close_series):
    e10 = ema(close_series, 10).iloc[-1]; e20 = ema(close_series, 20).iloc[-1]
    return float(0.6*e10 + 0.4*e20)

def forecast_7_days(close_series):
    s = np1d(close_series).copy(); preds = []
    for _ in range(7):
        e10 = s.ewm(span=10, adjust=False).mean().iloc[-1]
        e20 = s.ewm(span=20, adjust=False).mean().iloc[-1]
        nxt = float(0.6*e10 + 0.4*e20); preds.append(nxt)
        s = pd.concat([s, pd.Series([nxt])], ignore_index=True)
    return np.array(preds)

# ============ Levels ============
def trade_levels(df, lookback=60):
    df = df.copy().dropna(); win = df.tail(lookback)
    close_win = np1d(win["Close"])
    resistance = float(close_win.rolling(10).max().iloc[-1])
    support    = float(close_win.rolling(10).min().iloc[-1])
    atr14      = float(atr(df, 14).iloc[-1])
    vol20      = float(np1d(df["Volume"]).rolling(20).mean().iloc[-1])
    last_close = float(np1d(df["Close"]).iloc[-1]); last_vol = float(np1d(df["Volume"]).iloc[-1])

    entry_breakout = round(resistance + 0.10 * atr14, 2)
    entry_bounce   = round(support + 0.25 * atr14, 2)
    stop_breakout  = round(min(support * 0.99, entry_breakout - 1.5 * atr14), 2)
    stop_bounce    = round(max(support * 0.98, entry_bounce - 1.2 * atr14), 2)
    t5_bo, t10_bo  = round(entry_breakout * 1.05, 2), round(entry_breakout * 1.10, 2)
    t5_bn, t10_bn  = round(entry_bounce * 1.05, 2), round(entry_bounce * 1.10, 2)

    vol_ratio = last_vol / vol20 if vol20 and not np.isnan(vol20) else np.nan
    return {
        "last_close": round(last_close, 2), "resistance": round(resistance, 2), "support": round(support, 2),
        "atr14": round(atr14, 2), "vol20": None if np.isnan(vol20) else int(vol20),
        "last_vol": None if np.isnan(last_vol) else int(last_vol),
        "vol_ratio": None if (vol20 == 0 or np.isnan(vol20)) else round(vol_ratio, 2),
        "entry_breakout": entry_breakout, "stop_breakout": stop_breakout, "tp5_breakout": t5_bo, "tp10_breakout": t10_bo,
        "entry_bounce": entry_bounce, "stop_bounce": stop_bounce, "tp5_bounce": t5_bn, "tp10_bounce": t10_bn
    }

# ============ Recommendation ============
def recommendation_from_signals(levels, close, rsi_val, macd_ok, trend_ok,
                                vol_thresh:float, near_tol_pct:float, allow_weak_trend:bool):
    near_tol = 1.0 - (near_tol_pct/100.0)
    trend_pass = trend_ok or allow_weak_trend
    vol_ok = (levels["vol_ratio"] is not None) and (levels["vol_ratio"] >= vol_thresh)

    # hard risk cut
    if close < min(levels["stop_breakout"], levels["stop_bounce"]):
        return "SELL / AVOID"

    # Breakout ladder
    if close >= levels["entry_breakout"] and vol_ok and (rsi_bk_low <= rsi_val <= rsi_bk_high) and trend_pass and macd_ok:
        if levels["vol_ratio"] >= (vol_thresh + 0.2) and 55 <= rsi_val <= 75:
            return "STRONG BUY (Breakout)"
        return "BUY (Breakout)"

    # Near-breakout (within tolerance below entry)
    if (close >= levels["entry_breakout"] * near_tol) and vol_ok and trend_pass and (rsi_bk_low-5 <= rsi_val <= rsi_bk_high+5):
        return "BUY (Breakout — Near Trigger)"

    # Bounce ladder
    if (levels["support"] <= close <= levels["entry_bounce"]*(1+near_tol_pct/100.0)) and trend_pass and (rsi_bn_low <= rsi_val <= rsi_bn_high):
        if macd_ok:
            return "BUY (Bounce)"
        return "HOLD / WATCH"

    # Neutral zone
    if levels["support"] < close < min(levels["entry_breakout"], levels["entry_bounce"]):
        return "HOLD / WATCH"

    return "HOLD"

# ============ Detailed view ============
if go:
    with st.spinner("Downloading price data..."):
        df_raw = safe_download(ticker, period=period, interval="1d")
        if df_raw.empty: st.error("No data found. Check ticker or network."); st.stop()
        df_adj = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
        df_adj = df_adj.dropna() if isinstance(df_adj, pd.DataFrame) else pd.DataFrame()
        df = df_raw.copy(); df["Adj Close"] = df_adj["Close"] if "Close" in df_adj else df_raw["Close"]

    close = np1d(df["Adj Close"]); ema20_line, ema50_line, r_line = ema(close,20), ema(close,50), rsi(close,14)
    m_line, s_line, _ = macd(close); macd_ok = bool(m_line.iloc[-1] > s_line.iloc[-1])
    trend_ok = bool(close.iloc[-1] >= ema20_line.iloc[-1] >= ema50_line.iloc[-1])

    next_pred = predict_next_day(close); levels = trade_levels(df)
    reco = recommendation_from_signals(levels, close.iloc[-1], r_line.iloc[-1], macd_ok, trend_ok,
                                       vol_thresh, near_tol_pct, allow_weak_trend)

    forecast_vals = forecast_7_days(close); future_dates = next_trading_days(datetime.now(), 7)

    c1, c2, c3 = st.columns(3)
    with c1: st.metric("Last Close", f"{levels['last_close']:.2f}")
    with c2: st.metric("Next-Day Prediction", f"{next_pred:.2f}")
    with c3: st.metric("ATR(14)", f"{levels['atr14']:.2f}")

    st.subheader("Recommendation")
    if "SELL" in reco: st.error(reco)
    elif "BUY" in reco: st.success(reco)
    else: st.info(reco)

    st.subheader("Price with EMAs, Support/Resistance & Entries")
    fig1, ax1 = plt.subplots()
    close.plot(ax=ax1, label="Adj Close"); ema20_line.plot(ax=ax1, label="EMA20"); ema50_line.plot(ax=ax1, label="EMA50")
    ax1.axhline(levels["resistance"], linestyle="--", label=f"Resistance {levels['resistance']}")
    ax1.axhline(levels["support"], linestyle="--", label=f"Support {levels['support']}")
    ax1.axhline(levels["entry_breakout"], linestyle="-.", label=f"Breakout Entry {levels['entry_breakout']}")
    ax1.axhline(levels["entry_bounce"], linestyle=":", label=f"Bounce Entry {levels['entry_bounce']}")
    ax1.set_xlabel("Date"); ax1.set_ylabel("Price"); ax1.legend(); st.pyplot(fig1)

    st.subheader("RSI(14)")
    fig2, ax2 = plt.subplots()
    r_line.plot(ax=ax2, label="RSI14"); ax2.axhline(70, linestyle="--"); ax2.axhline(30, linestyle="--")
    ax2.set_xlabel("Date"); ax2.set_ylabel("RSI"); ax2.legend(); st.pyplot(fig2)

    st.subheader("7-Day Forecast")
    viz_future = pd.Series(forecast_vals, index=pd.to_datetime(future_dates))
    fig3, ax3 = plt.subplots()
    close.tail(180).plot(ax=ax3, label="Adj Close (last 180d)"); viz_future.plot(ax=ax3, label="Forecast (next 7d)")
    ax3.set_xlabel("Date"); ax3.set_ylabel("Price"); ax3.legend(); st.pyplot(fig3)

    st.subheader("🎯 Trade Plan (two styles)")
    st.write(f"**Breakout** → Entry `{levels['entry_breakout']}`, Stop `{levels['stop_breakout']}`, TP +5% `{levels['tp5_breakout']}`, TP +10% `{levels['tp10_breakout']}`")
    st.write(f"**Bounce**   → Entry `{levels['entry_bounce']}`,   Stop `{levels['stop_bounce']}`,   TP +5% `{levels['tp5_bounce']}`,   TP +10% `{levels['tp10_bounce']}`")
    st.write(f"**20d avg vol**: `{levels['vol20']}` • **Last vol**: `{levels['last_vol']}` • **Ratio**: `{levels['vol_ratio']}`×")

# ============ Scanner plumbing ============
def record_for_table(ticker, df_raw):
    levels = trade_levels(df_raw)
    close = np1d(df_raw["Close"]); r_line = rsi(close, 14); m_line, s_line, _ = macd(close)
    macd_ok = bool(m_line.iloc[-1] > s_line.iloc[-1])
    trend_ok = bool(close.iloc[-1] >= ema(close,20).iloc[-1] >= ema(close,50).iloc[-1])
    reco = recommendation_from_signals(levels, close.iloc[-1], r_line.iloc[-1], macd_ok, trend_ok,
                                       vol_thresh, near_tol_pct, allow_weak_trend)

    # Priority for sorting: lower is better
    pri = {"STRONG BUY (Breakout)":0, "BUY (Breakout)":1, "BUY (Breakout — Near Trigger)":2, "BUY (Bounce)":3,
           "HOLD / WATCH":4, "HOLD":5, "SELL / AVOID":6}
    priority = pri.get(reco, 9)

    score_hint = (1.0 if close.iloc[-1] >= levels["entry_breakout"]*(1 - near_tol_pct/100.0) else 0.0) \
               + (1.0 if (levels["vol_ratio"] is not None and levels["vol_ratio"]>=vol_thresh) else 0.0)

    return {
        "Ticker": ticker, "Reco": reco, "Priority": priority, "Score hint": round(score_hint,2),
        "Last": levels["last_close"],
        "Entry (Breakout)": levels["entry_breakout"], "Stop (Breakout)":  levels["stop_breakout"],
        "TP5 (Breakout)":   levels["tp5_breakout"],   "TP10 (Breakout)":  levels["tp10_breakout"],
        "Entry (Bounce)":   levels["entry_bounce"],   "Stop (Bounce)":    levels["stop_bounce"],
        "TP5 (Bounce)":     levels["tp5_bounce"],     "TP10 (Bounce)":    levels["tp10_bounce"],
        "RSI14": round(float(r_line.iloc[-1]),1), "Vol x20d": levels["vol_ratio"],
    }

# ============ Breakout Scanner: user tickers ============
if scan_btn:
    tickers = [t.strip() for t in scan_input.split(",") if t.strip()]
    results, empty_count = [], 0; prog = st.progress(0)
    with st.spinner("Scanning tickers..."):
        for i, t in enumerate(tickers):
            df_raw = safe_download(t, period="6mo", interval="1d")
            if df_raw.empty or len(df_raw) < 40: empty_count += 1
            else: results.append(record_for_table(t, df_raw))
            prog.progress(int((i+1)/max(1,len(tickers))*100))
    if results:
        df_res = pd.DataFrame(results).sort_values(by=["Priority","Score hint"], ascending=[True,False]).reset_index(drop=True)
        st.subheader("Scanner Results (sorted by Reco then Score)")
        st.dataframe(df_res)
        st.caption(f"Counts → " +
                   ", ".join(f"{k}: {(df_res['Reco']==k).sum()}" for k in ["STRONG BUY (Breakout)","BUY (Breakout)","BUY (Breakout — Near Trigger)","BUY (Bounce)","HOLD / WATCH","SELL / AVOID"] if k in set(df_res['Reco'])))
    else:
        st.warning(f"No eligible symbols returned data. Empty/short: {empty_count}")

# ============ Full-Market Scan ============
if full_scan_btn:
    universe = load_universe(universe_mode)
    st.write(f"Universe size: {len(universe)} symbols")
    rows, empty_count = [], 0; prog = st.progress(0)
    for i, t in enumerate(universe):
        df_raw = safe_download(t, period="6mo", interval="1d")
        if df_raw.empty or len(df_raw) < 40: empty_count += 1
        else: rows.append(record_for_table(t, df_raw))
        if (i+1) % 20 == 0: prog.progress(int((i+1)/max(1,len(universe))*100))
    if not rows:
        st.warning(f"No eligible symbols returned data. Empty/short: {empty_count}")
    else:
        df_top = pd.DataFrame(rows).sort_values(by=["Priority","Score hint"], ascending=[True,False]).head(10).reset_index(drop=True)
        st.subheader("Top 10 Candidates (sorted by Reco then Score)")
        st.dataframe(df_top)
        st.caption(f"Counts → " +
                   ", ".join(f"{k}: {(df_top['Reco']==k).sum()}" for k in ["STRONG BUY (Breakout)","BUY (Breakout)","BUY (Breakout — Near Trigger)","BUY (Bounce)","HOLD / WATCH","SELL / AVOID"] if k in set(df_top['Reco'])))
