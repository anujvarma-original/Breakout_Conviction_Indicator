def analyze_ticker(ticker, period="1y"):
    stock = yf.Ticker(ticker)

    df = stock.history(period=period, interval="1d")

    if df.empty or len(df) < 60:
        return None

    df = df.dropna()

    # Try to get live/current price
    try:
        live_price = stock.fast_info.get("last_price", None)
    except Exception:
        live_price = None

    latest = df.iloc[-1]

    # If live price is unavailable, fall back to latest close
    eval_price = live_price if live_price is not None else latest["Close"]

    df["avg_vol_20"] = df["Volume"].rolling(20).mean()
    df["high_50"] = df["High"].rolling(50).max().shift(1)
    df["low_50"] = df["Low"].rolling(50).min().shift(1)

    latest = df.iloc[-1]

    prior_close = latest["Close"]
    high = max(latest["High"], eval_price)
    low = min(latest["Low"], eval_price)
    volume = latest["Volume"]

    avg_vol_20 = latest["avg_vol_20"]
    high_50 = latest["high_50"]
    low_50 = latest["low_50"]

    if pd.isna(avg_vol_20) or pd.isna(high_50) or pd.isna(low_50):
        return None

    relative_volume = volume / avg_vol_20 if avg_vol_20 else 0

    daily_range = high - low
    close_position = (eval_price - low) / daily_range if daily_range > 0 else 0.5

    live_change_pct = ((eval_price - prior_close) / prior_close) * 100 if prior_close else 0

    score = 0
    reasons = []

    # Conviction breakout using live price
    if eval_price > high_50 and relative_volume >= 1.5:
        score += 3
        reasons.append("Live price above 50-day high on strong volume")

    # Exhaustion breakout using live price
    elif eval_price > high_50 and relative_volume < 1.0:
        score -= 2
        reasons.append("Live price above 50-day high on weak volume")

    # Quiet accumulation
    if relative_volume >= 3.0 and close_position >= 0.5:
        score += 1
        reasons.append("Large volume spike with stable/strong live price")

    # Distribution
    if relative_volume >= 2.0 and close_position <= 0.35:
        score -= 2
        reasons.append("High-volume weak live price; possible distribution")

    # Selling exhaustion
    if eval_price < low_50 and relative_volume < 1.0:
        score += 1
        reasons.append("Live price below 50-day low on drying volume")

    # Failed breakout check
    recent = df.tail(5)
    recent_breakout = recent["Close"].max() > high_50

    if recent_breakout and eval_price < high_50 and relative_volume >= 1.2:
        score -= 3
        reasons.append("Possible failed breakout using live price")

    return {
        "Ticker": ticker,
        "Live Price": round(eval_price, 2),
        "Last Close": round(prior_close, 2),
        "Live Change %": round(live_change_pct, 2),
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
