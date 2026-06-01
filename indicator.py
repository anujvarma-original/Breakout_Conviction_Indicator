import streamlit as st
import pandas as pd
import yfinance as yf
from pathlib import Path

st.set_page_config(page_title="Price-Volume Conviction Indicator", layout="wide")

TICKER_FILE = "tickers.txt"


def read_tickers(file_path=TICKER_FILE):
    path = Path(file_path)
    if not path.exists():
        return []
    return [
        line.strip().upper()
        for line in path.read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def get_signal(score):
    if score >= 3:
        return "BUY"
    elif score >= 1:
        return "WATCH"
    elif score == 0:
        return "NEUTRAL"
    elif score >= -2:
        return "TRIM"
    else:
        return "SELL"


def analyze_ticker(ticker, period="1y"):
    df = yf.download(ticker, period=period, interval="1d", progress=False)

    if df.empty or len(df) < 60:
        return None

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.dropna()

    df["avg_vol_20"] = df["Volume"].rolling(20).mean()
    df["high_50"] = df["High"].rolling(50).max().shift(1)
    df["low_50"] = df["Low"].rolling(50).min().shift(1)

    latest = df.iloc[-1]
    prev = df.iloc[-2]

    close = latest["Close"]
    high = latest["High"]
    low = latest["Low"]
    volume = latest["Volume"]
    avg_vol_20 = latest["avg_vol_20"]
    high_50 = latest["high_50"]
    low_50 = latest["low_50"]

    if pd.isna(avg_vol_20) or pd.isna(high_50) or pd.isna(low_50):
        return None

    relative_volume = volume / avg_vol_20 if avg_vol_20 else 0
    daily_range = high - low
    close_position = (close - low) / daily_range if daily_range > 0 else 0.5

    score = 0
    reasons = []

    # Conviction breakout
    if close > high_50 and relative_volume >= 1.5:
        score += 3
        reasons.append("New 50-day high on strong volume")

    # Exhaustion breakout
    elif close > high_50 and relative_volume < 1.0:
        score -= 2
        reasons.append("New 50-day high on weak volume")

    # Quiet accumulation
    if relative_volume >= 3.0 and close_position >= 0.5:
        score += 1
        reasons.append("Large volume spike with stable/strong close")

    # Distribution
    if relative_volume >= 2.0 and close_position <= 0.35:
        score -= 2
        reasons.append("High-volume weak close; possible distribution")

    # Selling exhaustion
    if close < low_50 and relative_volume < 1.0:
        score += 1
        reasons.append("New 50-day low on drying volume")

    # Failed breakout check
    recent = df.tail(5)
    recent_breakout = recent["Close"].max() > high_50

    if recent_breakout and close < high_50 and relative_volume >= 1.2:
        score -= 3
        reasons.append("Possible failed breakout")

    return {
        "Ticker": ticker,
        "Close": round(close, 2),
        "Volume": int(volume),
        "20D Avg Volume": int(avg_vol_20),
        "Relative Volume": round(relative_volume, 2),
        "50D High": round(high_50, 2),
        "50D Low": round(low_50, 2),
        "Close Position": round(close_position, 2),
        "Score": score,
        "Signal": get_signal(score),
        "Reasons": "; ".join(reasons) if reasons else "No major price-volume signal",
    }


st.title("Price-Volume Conviction Indicator")
st.caption("Breakout strength, exhaustion, accumulation, and distribution based on price-volume behavior.")

tickers = read_tickers()

manual_tickers = st.text_area(
    "Tickers from tickers.txt are loaded below. You can override or add tickers here:",
    value="\n".join(tickers),
    height=180,
)

tickers = [
    t.strip().upper()
    for t in manual_tickers.splitlines()
    if t.strip()
]

period = st.selectbox("Historical period", ["6mo", "1y", "2y"], index=1)

if st.button("Run Indicator"):
    results = []

    with st.spinner("Analyzing tickers..."):
        for ticker in tickers:
            try:
                result = analyze_ticker(ticker, period=period)
                if result:
                    results.append(result)
            except Exception as e:
                st.warning(f"{ticker}: {e}")

    if results:
        df_results = pd.DataFrame(results)
        df_results = df_results.sort_values(by="Score", ascending=False)

        st.subheader("Signal Dashboard")
        st.dataframe(df_results, use_container_width=True)

        st.subheader("Buy / Watch Candidates")
        st.dataframe(
            df_results[df_results["Signal"].isin(["BUY", "WATCH"])],
            use_container_width=True,
        )

        st.subheader("Trim / Sell Candidates")
        st.dataframe(
            df_results[df_results["Signal"].isin(["TRIM", "SELL"])],
            use_container_width=True,
        )

    else:
        st.info("No valid ticker data found.")
