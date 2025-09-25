# Stocks On — India Stock Predictor
# Full working Streamlit app

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import requests
import time
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_percentage_error
import matplotlib.pyplot as plt
import ta

st.set_page_config(page_title="Stocks On — India Stock Predictor", layout="centered")

st.markdown("""
<style>
body {background: linear-gradient(135deg, #0f172a 0%, #001219 100%); color: #E6EEF8}
.reportview-container .main .block-container{max-width:700px; padding:1rem}
h1 {font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;}
.card {background: rgba(255,255,255,0.03); padding: 14px; border-radius: 12px; box-shadow: 0 6px 18px rgba(2,6,23,0.6);}
.small {font-size:0.9rem; color:#bcd9ff}
</style>
""", unsafe_allow_html=True)

st.markdown("# 📊 Stocks On — India Stock Predictor")
st.markdown("A beginner-friendly predictor using ML + fundamentals (educational only, not financial advice).")


with st.sidebar:
    st.markdown("### Inputs")
    ticker_raw = st.text_input("Ticker (without suffix)", value="RELIANCE")
    auto_ns = st.checkbox("Auto append .NS (NSE) if no suffix", value=True)
    interval = st.selectbox("Prediction interval", ["3-15 days", "1-3 months", "3-6 months", "1-3 years"])
    fmp_key = st.text_input("FMP API Key (optional)")
    submit = st.button("Analyze")


@st.cache_data
def fetch_price_data(ticker, years=5):
    end = datetime.now()
    start = end - timedelta(days=365*years)
    df = yf.Ticker(ticker).history(start=start, end=end)
    return df if not df.empty else None


@st.cache_data
def fetch_fmp_profile(ticker, apikey):
    if not apikey: return None
    url = f"https://financialmodelingprep.com/api/v3/profile/{ticker}?apikey={apikey}"
    try:
        r = requests.get(url, timeout=8)
        if r.ok and isinstance(r.json(), list): return r.json()[0]
    except: return None
    return None


def engineer_features(df):
    d = df.copy()
    d['return_1'] = d['Close'].pct_change(1)
    d['ma_5'] = d['Close'].rolling(5).mean()
    d['ma_20'] = d['Close'].rolling(20).mean()
    d['rsi'] = ta.momentum.rsi(d['Close'], 14)
    return d.dropna()


def prepare_data(d, horizon):
    d['target'] = d['Close'].shift(-horizon)
    d = d.dropna()
    X = d[['Close','return_1','ma_5','ma_20','rsi']]
    y = d['target']
    return X, y, d


def backtest(X, y, model):
    tscv = TimeSeriesSplit(n_splits=3)
    mape, acc = [], []
    for tr, te in tscv.split(X):
        model.fit(X.iloc[tr], y.iloc[tr])
        p = model.predict(X.iloc[te])
        mape.append(mean_absolute_percentage_error(y.iloc[te], p))
        acc.append((np.sign(p-X.iloc[te]['Close']) == np.sign(y.iloc[te]-X.iloc[te]['Close'])).mean())
    return np.mean(mape)*100, np.mean(acc)*100


def fundamentals_score(profile):
    if not profile: return None
    score = 50
    try:
        pe = float(profile.get('pe', profile.get('peRatio', np.nan)))
        if pe>0 and pe<20: score+=20
    except: pass
    return min(100, score)


def recommend(cp, pp, ret, fs, conf):
    if ret>10 and (fs or 50)>=60 and conf>=60: return "Strong BUY — Good upside with solid fundamentals."
    if ret>5: return "BUY — Positive upside, but manage risks."
    if ret<-5: return "SELL/AVOID — Model sees downside."
    return "HOLD/WATCH — No clear trend."


if submit:
    ticker = ticker_raw.strip().upper()
    yf_ticker = ticker+'.NS' if auto_ns and '.' not in ticker else ticker

    horizon_map = {"3-15 days":10, "1-3 months":60, "3-6 months":135, "1-3 years":550}
    horizon = horizon_map[interval]

    with st.spinner("Running analysis..."):
        df = fetch_price_data(yf_ticker, years=5)
        if df is None:
            st.error("No data."); st.stop()

        feats = engineer_features(df)
        X,y,d = prepare_data(feats,horizon)

        rf, lr = RandomForestRegressor(n_estimators=100), LinearRegression()
        rf.fit(X,y); lr.fit(X,y)
        pred = (rf.predict(X.iloc[[-1]])[0] + lr.predict(X.iloc[[-1]])[0]) / 2
        cp = feats['Close'].iloc[-1]
        ret = (pred/cp-1)*100

        mape_rf, acc_rf = backtest(X,y,rf)
        mape_lr, acc_lr = backtest(X,y,lr)
        conf = (acc_rf+acc_lr)/2

        prof = fetch_fmp_profile(ticker,fmp_key)
        fs = fundamentals_score(prof)

    st.metric("Current Price", f"₹{cp:,.2f}")
    st.metric("Predicted Price", f"₹{pred:,.2f}", delta=f"{ret:.1f}%")    
    st.metric("Confidence", f"{conf:.1f}%")    
    st.metric("Fundamentals", f"{fs if fs else 'N/A'}/100")    

    st.info(recommend(cp,pred,ret,fs,conf))

    fig,ax = plt.subplots()
    ax.plot(df['Close'].tail(120)); ax.set_title("Last 120 Days"); st.pyplot(fig)

    st.caption("Disclaimer: Educational only. Not financial advice.")
