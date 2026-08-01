from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf


###############################################################################
# CONFIG
###############################################################################

st.set_page_config(
    page_title="Price-Volume Conviction Indicator",
    layout="wide",
)

TICKER_FILE = "tickers.txt"
DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

RESULT_COLUMNS = [
    "Ticker",
    "Live Price",
    "Prev Close",
    "Live %",
    "Volume",
    "Rel Volume",
    "50D High",
    "50D Low",
    "Score",
    "Signal",
    "Reasons",
]

NUMERIC_COLUMNS = [
    "Live Price",
    "Prev Close",
    "Live %",
    "Volume",
    "Rel Volume",
    "50D High",
    "50D Low",
    "Score",
]


###############################################################################
# TYPE-SAFETY HELPERS
###############################################################################

def scalar_float(value: Any, default: float = np.nan) -> float:
    """
    Convert a scalar-like value to a Python float.

    Handles NumPy scalars, one-element Series/arrays/lists and rejects
    multi-value objects. This prevents pandas sort errors caused by storing
    arrays, Series, dictionaries or mixed string/numeric values in Score.
    """
    if value is None:
        return default

    if isinstance(value, pd.Series):
        if len(value) != 1:
            return default
        value = value.iloc[0]

    if isinstance(value, (np.ndarray, list, tuple)):
        array = np.asarray(value).reshape(-1)
        if array.size != 1:
            return default
        value = array[0]

    if isinstance(value, dict):
        return default

    try:
        number = float(value)
    except (TypeError, ValueError):
        return default

    return number if np.isfinite(number) else default


def scalar_int(value: Any, default: int = 0) -> int:
    number = scalar_float(value, np.nan)
    return int(number) if np.isfinite(number) else default


def clean_results_dataframe(results: list[dict[str, Any]]) -> pd.DataFrame:
    """
    Build a stable, sortable results DataFrame.

    All numeric fields are coerced to numeric values. Rows without a valid
    numeric Score are excluded from ranking and should instead be shown in the
    separate error table.
    """
    if not results:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    frame = pd.DataFrame(results)

    for column in RESULT_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan if column in NUMERIC_COLUMNS else ""

    frame = frame[RESULT_COLUMNS].copy()

    for column in NUMERIC_COLUMNS:
        frame[column] = frame[column].apply(scalar_float)
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame["Ticker"] = frame["Ticker"].fillna("").astype(str)
    frame["Signal"] = frame["Signal"].fillna("").astype(str)
    frame["Reasons"] = frame["Reasons"].fillna("").astype(str)

    frame = frame.dropna(subset=["Score"])

    # Score is guaranteed to be a one-dimensional numeric Series here.
    frame["Score"] = frame["Score"].astype(float)

    return (
        frame.sort_values(
            by="Score",
            ascending=False,
            na_position="last",
            kind="stable",
        )
        .reset_index(drop=True)
    )


def clean_saved_dataframe(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize a previously saved CSV before comparison."""
    cleaned = frame.copy()

    if "Ticker" not in cleaned.columns:
        return pd.DataFrame()

    cleaned["Ticker"] = cleaned["Ticker"].fillna("").astype(str).str.upper()

    for column in NUMERIC_COLUMNS:
        if column in cleaned.columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    if "Signal" in cleaned.columns:
        cleaned["Signal"] = cleaned["Signal"].fillna("").astype(str)

    return cleaned


###############################################################################
# GENERAL HELPERS
###############################################################################

def read_tickers(file_path: str = TICKER_FILE) -> list[str]:
    path = Path(file_path)

    if not path.exists():
        return []

    tickers: list[str] = []
    seen: set[str] = set()

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        ticker = raw_line.strip().upper()

        if not ticker or ticker.startswith("#") or ticker in seen:
            continue

        seen.add(ticker)
        tickers.append(ticker)

    return tickers


def parse_tickers(text: str) -> list[str]:
    """Accept one ticker per line or comma-separated symbols."""
    normalized = text.replace(",", "\n")
    tickers: list[str] = []
    seen: set[str] = set()

    for raw_value in normalized.splitlines():
        ticker = raw_value.strip().upper()

        if not ticker or ticker.startswith("#") or ticker in seen:
            continue

        seen.add(ticker)
        tickers.append(ticker)

    return tickers


def get_signal(score: float) -> str:
    if score >= 3:
        return "BUY"
    if score >= 1:
        return "WATCH"
    if score == 0:
        return "NEUTRAL"
    if score >= -2:
        return "TRIM"
    return "SELL"


def save_today_results(frame: pd.DataFrame) -> Path:
    today = date.today().isoformat()
    file_path = DATA_DIR / f"pvci_{today}.csv"
    frame.to_csv(file_path, index=False)
    return file_path


def get_previous_results_file() -> Path | None:
    today_file = DATA_DIR / f"pvci_{date.today().isoformat()}.csv"

    candidates = sorted(
        file_path
        for file_path in DATA_DIR.glob("pvci_*.csv")
        if file_path != today_file
    )

    return candidates[-1] if candidates else None


def compare_with_previous(
    today_df: pd.DataFrame,
) -> tuple[pd.DataFrame | None, Path | None]:
    previous_file = get_previous_results_file()

    if previous_file is None:
        return None, None

    try:
        previous_df = clean_saved_dataframe(pd.read_csv(previous_file))
    except (OSError, pd.errors.ParserError):
        return None, previous_file

    if previous_df.empty:
        return None, previous_file

    required_today = {
        "Ticker",
        "Score",
        "Live Price",
        "Rel Volume",
        "Signal",
    }
    required_previous = required_today.intersection(previous_df.columns)

    if required_previous != required_today:
        return None, previous_file

    current = clean_saved_dataframe(today_df)

    comparison = current.merge(
        previous_df,
        on="Ticker",
        how="inner",
        suffixes=("_Today", "_Previous"),
    )

    if comparison.empty:
        return comparison, previous_file

    numeric_pairs = [
        ("Score_Today", "Score_Previous", "Score Change"),
        ("Live Price_Today", "Live Price_Previous", "Price Change"),
        ("Rel Volume_Today", "Rel Volume_Previous", "Rel Volume Change"),
    ]

    for today_column, previous_column, output_column in numeric_pairs:
        comparison[today_column] = pd.to_numeric(
            comparison[today_column],
            errors="coerce",
        )
        comparison[previous_column] = pd.to_numeric(
            comparison[previous_column],
            errors="coerce",
        )
        comparison[output_column] = (
            comparison[today_column] - comparison[previous_column]
        )

    comparison["Signal Changed"] = (
        comparison["Signal_Today"].fillna("").astype(str)
        != comparison["Signal_Previous"].fillna("").astype(str)
    )

    return comparison, previous_file


###############################################################################
# MARKET DATA
###############################################################################

def normalize_history(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize yfinance output into simple OHLCV columns."""
    if raw.empty:
        return pd.DataFrame()

    frame = raw.copy()

    if isinstance(frame.columns, pd.MultiIndex):
        # yfinance can return a MultiIndex in some versions/configurations.
        if frame.columns.nlevels == 2:
            level_zero = frame.columns.get_level_values(0)
            level_one = frame.columns.get_level_values(1)

            if {"Open", "High", "Low", "Close", "Volume"}.issubset(level_zero):
                frame.columns = level_zero
            elif {"Open", "High", "Low", "Close", "Volume"}.issubset(level_one):
                frame.columns = level_one

    required = ["Open", "High", "Low", "Close", "Volume"]

    if not set(required).issubset(frame.columns):
        return pd.DataFrame()

    frame = frame[required].copy()

    for column in required:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    return frame.dropna(subset=["Open", "High", "Low", "Close"])


def get_live_price(stock: yf.Ticker, fallback: float) -> float:
    """Retrieve a usable scalar live price, otherwise return the latest close."""
    try:
        fast_info = stock.fast_info
        value = fast_info.get("last_price") if fast_info is not None else None
        live_price = scalar_float(value, np.nan)

        if np.isfinite(live_price) and live_price > 0:
            return live_price
    except Exception:
        pass

    return fallback


###############################################################################
# ANALYSIS ENGINE
###############################################################################

def analyze_ticker(
    ticker: str,
    period: str = "1y",
) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
    """
    Analyze one ticker.

    Returns:
        (valid_result, error_result)

    Error information is kept out of the ranked DataFrame so strings such as
    "Error" can never contaminate the numeric Score column.
    """
    try:
        stock = yf.Ticker(ticker)
        history = normalize_history(
            stock.history(
                period=period,
                interval="1d",
                auto_adjust=True,
            )
        )

        if history.empty:
            return None, {
                "Ticker": ticker,
                "Error": "No price history returned.",
            }

        if len(history) < 60:
            return None, {
                "Ticker": ticker,
                "Error": f"Only {len(history)} daily rows returned; at least 60 are required.",
            }

        history["Volume"] = history["Volume"].fillna(0)

        # Exclude today's candle from the rolling average and 50-day boundaries.
        history["avg_vol_20"] = history["Volume"].rolling(20).mean().shift(1)
        history["high_50"] = history["High"].rolling(50).max().shift(1)
        history["low_50"] = history["Low"].rolling(50).min().shift(1)

        latest = history.iloc[-1]

        last_close = scalar_float(latest["Close"])
        avg_vol_20 = scalar_float(latest["avg_vol_20"])
        high_50 = scalar_float(latest["high_50"])
        low_50 = scalar_float(latest["low_50"])
        volume = scalar_float(latest["Volume"], 0.0)

        required_values = {
            "last close": last_close,
            "20-day average volume": avg_vol_20,
            "50-day high": high_50,
            "50-day low": low_50,
        }

        invalid = [
            label
            for label, value in required_values.items()
            if not np.isfinite(value)
        ]

        if invalid:
            return None, {
                "Ticker": ticker,
                "Error": f"Missing calculated value(s): {', '.join(invalid)}.",
            }

        eval_price = get_live_price(stock, last_close)

        relative_volume = (
            volume / avg_vol_20
            if avg_vol_20 > 0
            else 0.0
        )

        day_high = max(scalar_float(latest["High"], eval_price), eval_price)
        day_low = min(scalar_float(latest["Low"], eval_price), eval_price)
        day_range = day_high - day_low

        close_position = (
            (eval_price - day_low) / day_range
            if day_range > 0
            else 0.5
        )

        live_change_pct = (
            ((eval_price - last_close) / last_close) * 100
            if last_close != 0
            else 0.0
        )

        score = 0
        reasons: list[str] = []

        # Conviction breakout
        if eval_price > high_50 and relative_volume >= 1.5:
            score += 3
            reasons.append("New 50D high on strong volume")

        # Exhaustion breakout
        elif eval_price > high_50 and relative_volume < 1.0:
            score -= 2
            reasons.append("New 50D high on weak volume")

        # Quiet accumulation
        if relative_volume >= 3.0 and close_position >= 0.50:
            score += 1
            reasons.append("Possible accumulation")

        # Distribution
        if relative_volume >= 2.0 and close_position <= 0.35:
            score -= 2
            reasons.append("Possible distribution")

        # Selling exhaustion
        if eval_price < low_50 and relative_volume < 1.0:
            score += 1
            reasons.append("Selling exhaustion")

        # Failed breakout:
        # compare each recent close with the prior 50-day high calculated
        # for that same row, rather than comparing every row with one scalar.
        recent = history.tail(5)
        breakout_seen = bool(
            (recent["Close"] > recent["high_50"]).fillna(False).any()
        )

        if breakout_seen and eval_price < high_50 and relative_volume >= 1.2:
            score -= 3
            reasons.append("Failed breakout")

        # Explicit Python scalars only.
        numeric_score = float(score)

        result = {
            "Ticker": str(ticker),
            "Live Price": round(float(eval_price), 2),
            "Prev Close": round(float(last_close), 2),
            "Live %": round(float(live_change_pct), 2),
            "Volume": int(max(volume, 0)),
            "Rel Volume": round(float(relative_volume), 2),
            "50D High": round(float(high_50), 2),
            "50D Low": round(float(low_50), 2),
            "Score": numeric_score,
            "Signal": get_signal(numeric_score),
            "Reasons": (
                ", ".join(reasons)
                if reasons
                else "No significant signal"
            ),
        }

        return result, None

    except Exception as exc:
        return None, {
            "Ticker": ticker,
            "Error": f"{type(exc).__name__}: {exc}",
        }


###############################################################################
# UI
###############################################################################

st.title("Price-Volume Conviction Indicator")

st.markdown(
    """
This app identifies:

- Conviction breakouts
- Exhaustion breakouts
- Quiet accumulation
- Distribution
- Selling exhaustion
- Failed breakouts

It saves each daily run and compares the current results with the most recent
saved run from an earlier date.
"""
)

default_tickers = read_tickers()

ticker_text = st.text_area(
    "Tickers",
    value="\n".join(default_tickers),
    height=200,
    help="Enter one ticker per line or separate tickers with commas.",
)

period = st.selectbox(
    "Historical Lookback",
    ["6mo", "1y", "2y"],
    index=1,
)

run_button = st.button(
    "Run Analysis",
    type="primary",
)


###############################################################################
# RUN
###############################################################################

if run_button:
    tickers = parse_tickers(ticker_text)

    if not tickers:
        st.warning("Enter at least one valid ticker.")
        st.stop()

    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    progress = st.progress(0.0)
    status = st.empty()
    total = len(tickers)

    for index, ticker in enumerate(tickers, start=1):
        status.write(f"Analyzing {ticker} ({index} of {total})...")

        result, error = analyze_ticker(ticker, period)

        if result is not None:
            results.append(result)

        if error is not None:
            errors.append(error)

        progress.progress(index / total)

    status.empty()

    if results:
        df = clean_results_dataframe(results)

        if df.empty:
            st.warning(
                "Data was returned, but no rows contained a valid numeric Score."
            )
        else:
            saved_file = save_today_results(df)

            st.success(f"Today's results saved to: {saved_file}")

            st.subheader("Price-Volume Conviction Rankings")
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("Buy / Watch Candidates")
            buy_df = df[df["Signal"].isin(["BUY", "WATCH"])]
            st.dataframe(
                buy_df,
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("Trim / Sell Candidates")
            sell_df = df[df["Signal"].isin(["TRIM", "SELL"])]
            st.dataframe(
                sell_df,
                use_container_width=True,
                hide_index=True,
            )

            comparison_df, previous_file = compare_with_previous(df)

            if comparison_df is not None and not comparison_df.empty:
                st.subheader("Change Since Previous Saved Run")
                st.caption(f"Compared against: {previous_file}")

                comparison_columns = [
                    "Ticker",
                    "Signal_Previous",
                    "Signal_Today",
                    "Signal Changed",
                    "Score_Previous",
                    "Score_Today",
                    "Score Change",
                    "Live Price_Previous",
                    "Live Price_Today",
                    "Price Change",
                    "Rel Volume_Previous",
                    "Rel Volume_Today",
                    "Rel Volume Change",
                ]

                available_columns = [
                    column
                    for column in comparison_columns
                    if column in comparison_df.columns
                ]

                st.dataframe(
                    comparison_df[available_columns],
                    use_container_width=True,
                    hide_index=True,
                )

                st.subheader("New Signal Changes")
                changed = comparison_df[
                    comparison_df["Signal Changed"].fillna(False)
                ]

                st.dataframe(
                    changed,
                    use_container_width=True,
                    hide_index=True,
                )

            elif previous_file is not None:
                st.info(
                    f"No comparable ticker rows were found in {previous_file}."
                )
            else:
                st.info(
                    "No earlier saved run exists yet. Run the app on a later "
                    "date to see a comparison."
                )

    else:
        st.warning("No valid market data was returned.")

    if errors:
        st.subheader("Ticker Errors")
        st.caption(
            "These rows are excluded from ranking so they cannot contaminate "
            "the numeric Score column."
        )
        st.dataframe(
            pd.DataFrame(errors),
            use_container_width=True,
            hide_index=True,
        )
