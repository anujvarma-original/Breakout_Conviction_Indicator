import streamlit as st
import pandas as pd
import yfinance as yf
from pathlib import Path

###############################################################################
# CONFIG
###############################################################################

st.set_page_config(
    page_title="Price-Volume Conviction Indicator",
    layout="wide"
)

TICKER_FILE = "tickers.txt"

###############################################################################
# HELPERS
###############################################################################

def read_tickers(file_path=TICKER_FILE):
    """
    Read tickers from text file.
    One ticker per line.
    """

    path = Path(file_path)

    if not path.exists():
        return []

    return [
        line.strip().upper()
        for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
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


###############################################################################
# ANALYSIS ENGINE
###############################################################################

def analyze_ticker(ticker, period="1y"):

    try:

        stock = yf.Ticker(ticker)

        df = stock.history(
            period=period,
            interval="1d",
            auto_adjust=True
        )

        if df.empty or len(df) < 60:
            return None

        df = df.dropna()

        #######################################################################
        # LIVE PRICE
        #######################################################################

        live_price = None

        try:
            live_price = stock.fast_info.get("last_price", None)
        except:
            pass

        latest = df.iloc[-1]

        last_close = float(latest["Close"])

        eval_price = (
            float(live_price)
            if live_price is not None
            else last_close
        )

        #######################################################################
        # CALCULATIONS
        #######################################################################

        df["avg_vol_20"] = (
            df["Volume"]
            .rolling(20)
            .mean()
        )

        df["high_50"] = (
            df["High"]
            .rolling(50)
            .max()
            .shift(1)
        )

        df["low_50"] = (
            df["Low"]
            .rolling(50)
            .min()
            .shift(1)
        )

        latest = df.iloc[-1]

        avg_vol_20 = latest["avg_vol_20"]
        high_50 = latest["high_50"]
        low_50 = latest["low_50"]

        if pd.isna(avg_vol_20):
            return None

        volume = float(latest["Volume"])

        relative_volume = (
            volume / avg_vol_20
            if avg_vol_20 > 0
            else 0
        )

        day_high = max(float(latest["High"]), eval_price)
        day_low = min(float(latest["Low"]), eval_price)

        day_range = day_high - day_low

        if day_range > 0:
            close_position = (
                (eval_price - day_low)
                / day_range
            )
        else:
            close_position = 0.5

        live_change_pct = (
            (eval_price - last_close)
            / last_close
        ) * 100

        #######################################################################
        # SCORING MODEL
        #######################################################################

        score = 0
        reasons = []

        #
        # 1. Conviction Breakout
        #
        if (
            eval_price > high_50
            and relative_volume >= 1.5
        ):
            score += 3
            reasons.append(
                "New 50D high on strong volume"
            )

        #
        # 2. Exhaustion Breakout
        #
        elif (
            eval_price > high_50
            and relative_volume < 1.0
        ):
            score -= 2
            reasons.append(
                "New 50D high on weak volume"
            )

        #
        # 3. Quiet Accumulation
        #
        if (
            relative_volume >= 3.0
            and close_position >= 0.50
        ):
            score += 1
            reasons.append(
                "Possible accumulation"
            )

        #
        # 4. Distribution Day
        #
        if (
            relative_volume >= 2.0
            and close_position <= 0.35
        ):
            score -= 2
            reasons.append(
                "Possible distribution"
            )

        #
        # 5. Selling Exhaustion
        #
        if (
            eval_price < low_50
            and relative_volume < 1.0
        ):
            score += 1
            reasons.append(
                "Selling exhaustion"
            )

        #
        # 6. Failed Breakout
        #
        recent = df.tail(5)

        breakout_seen = (
            recent["Close"].max()
            > high_50
        )

        if (
            breakout_seen
            and eval_price < high_50
            and relative_volume >= 1.2
        ):
            score -= 3
            reasons.append(
                "Failed breakout"
            )

        #######################################################################
        # RETURN
        #######################################################################

        return {
            "Ticker": ticker,
            "Live Price": round(eval_price, 2),
            "Prev Close": round(last_close, 2),
            "Live %": round(live_change_pct, 2),
            "Volume": int(volume),
            "Rel Volume": round(relative_volume, 2),
            "50D High": round(high_50, 2),
            "50D Low": round(low_50, 2),
            "Score": score,
            "Signal": get_signal(score),
            "Reasons": ", ".join(reasons)
            if reasons
            else "No significant signal"
        }

    except Exception as e:

        return {
            "Ticker": ticker,
            "Live Price": "Error",
            "Prev Close": "",
            "Live %": "",
            "Volume": "",
            "Rel Volume": "",
            "50D High": "",
            "50D Low": "",
            "Score": "",
            "Signal": "",
            "Reasons": str(e)
        }


###############################################################################
# UI
###############################################################################

st.title("Price-Volume Conviction Indicator")

st.markdown("""
Identifies:

- Conviction Breakouts
- Exhaustion Breakouts
- Quiet Accumulation
- Distribution
- Selling Exhaustion
- Failed Breakouts
""")

default_tickers = read_tickers()

ticker_text = st.text_area(
    "Tickers",
    value="\n".join(default_tickers),
    height=200
)

period = st.selectbox(
    "Historical Lookback",
    ["6mo", "1y", "2y"],
    index=1
)

run_button = st.button(
    "Run Analysis",
    type="primary"
)

###############################################################################
# RUN
###############################################################################

if run_button:

    tickers = [
        t.strip().upper()
        for t in ticker_text.splitlines()
        if t.strip()
    ]

    results = []

    progress = st.progress(0)

    total = len(tickers)

    for idx, ticker in enumerate(tickers):

        result = analyze_ticker(
            ticker,
            period
        )

        if result:
            results.append(result)

        progress.progress(
            (idx + 1) / total
        )

    if len(results) > 0:

        df = pd.DataFrame(results)

        if "Score" in df.columns:

            df = df.sort_values(
                by="Score",
                ascending=False
            )

        st.subheader(
            "Price-Volume Conviction Rankings"
        )

        st.dataframe(
            df,
            use_container_width=True
        )

        st.subheader(
            "Buy Candidates"
        )

        buy_df = df[
            df["Signal"].isin(
                ["BUY", "WATCH"]
            )
        ]

        st.dataframe(
            buy_df,
            use_container_width=True
        )

        st.subheader(
            "Sell Candidates"
        )

        sell_df = df[
            df["Signal"].isin(
                ["SELL", "TRIM"]
            )
        ]

        st.dataframe(
            sell_df,
            use_container_width=True
        )

    else:

        st.warning(
            "No valid data returned."
        )
