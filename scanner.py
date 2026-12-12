"""Nifty 50 short-term and long-term screener.

Educational tool. Scores are rule-based ratings, NOT probabilities of profit
and NOT investment advice. Data: Yahoo Finance via yfinance (end of day).
"""
import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
FINANCIAL_SECTORS = {"Financial Services"}


# ---------------------------------------------------------------- indicators
def rsi(close, n=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def atr(df, n=14):
    pc = df["Close"].shift(1)
    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


# ------------------------------------------------------------ short-term score
def short_term_scores(df):
    """Return a DataFrame with a 0-100 score for every day (needs ~200 days)."""
    c, v = df["Close"], df["Volume"]
    sma50, sma200 = c.rolling(50).mean(), c.rolling(200).mean()
    ret63 = c.pct_change(63)
    r = rsi(c)
    ret10 = c.pct_change(10)
    vol_ratio = v.rolling(10).mean() / v.rolling(50).mean()
    ext = c / sma50 - 1

    trend = (
        10 * (c > sma50).astype(float)
        + 10 * (sma50 > sma200).astype(float)
        + 10 * (sma50 > sma50.shift(10)).astype(float)
    )
    momentum = 25 * ((ret63.clip(-0.10, 0.20) + 0.10) / 0.30)
    rsi_pts = pd.Series(0.0, index=c.index)
    rsi_pts[(r >= 40) & (r < 50) | (r > 65) & (r <= 72)] = 10
    rsi_pts[(r >= 50) & (r <= 65)] = 20
    vol_pts = pd.Series(0.0, index=c.index)
    vol_pts[vol_ratio > 1.0] = 5
    vol_pts[(vol_ratio > 1.1) & (ret10 > 0)] = 10
    ext_pts = pd.Series(0.0, index=c.index)
    ext_pts[ext < 0] = 3
    ext_pts[(ext >= 0) & (ext <= 0.08)] = 15
    ext_pts[(ext > 0.08) & (ext <= 0.15)] = 7

    score = (trend + momentum + rsi_pts + vol_pts + ext_pts).round()
    out = pd.DataFrame(
        {
            "score": score,
            "close": c,
            "sma50": sma50,
            "sma200": sma200,
            "ret63": ret63,
            "rsi": r,
            "vol_ratio": vol_ratio,
            "ext": ext,
            "atr": atr(df),
        }
    )
    return out.dropna()


def signal_label(score):
    if score >= 70:
        return "BUY"
    if score >= 50:
        return "WATCH"
    return "AVOID"


def history_stats(scores, horizon=42, threshold=70):
    """How did this same rule do on this stock's own past? (in-sample, honest check)"""
    c = scores["close"]
    fwd = c.shift(-horizon) / c - 1
    valid = fwd.dropna()
    base_hit = float((valid > 0).mean()) if len(valid) else None
    hits = fwd[(scores["score"] >= threshold)].dropna()
    return {
        "signals": int(len(hits)),
        "hit_rate": float((hits > 0).mean()) if len(hits) else None,
        "avg_return": float(hits.mean()) if len(hits) else None,
        "base_hit_rate": base_hit,
        "base_avg_return": float(valid.mean()) if len(valid) else None,
    }


def short_term_row(symbol, df):
    s = short_term_scores(df)
    if s.empty:
        return None
    last = s.iloc[-1]
    price, a = float(last["close"]), float(last["atr"])
    reasons = []
    reasons.append(
        "Price above 50-day average" if last.close > last.sma50 else "Price below 50-day average (weak)"
    )
    reasons.append(
        "50-day above 200-day average (uptrend)" if last.sma50 > last.sma200 else "50-day below 200-day average (downtrend)"
    )
    reasons.append(f"3-month move {last.ret63 * 100:+.1f}%")
    reasons.append(f"RSI {last.rsi:.0f}" + (" (healthy)" if 50 <= last.rsi <= 65 else ""))
    if last.ext > 0.15:
        reasons.append("Stretched far above 50-day average (risk of pullback)")
    return {
        "symbol": symbol,
        "price": round(price, 2),
        "atr": round(a, 2),
        "sma50": round(float(last["sma50"]), 2),
        "sma200": round(float(last["sma200"]), 2),
        "score": int(last["score"]),
        "signal": signal_label(last["score"]),
        "stop_loss": round(price - 3 * a, 2),
        "target": round(price + 5 * a, 2),
        "reasons": reasons,
        "history": history_stats(s),
    }


# ------------------------------------------------------------- long-term score
def _num(x):
    try:
        x = float(x)
        return None if math.isnan(x) else x
    except (TypeError, ValueError):
        return None


def long_term_row(symbol, df, info):
    pts, reasons, missing = 0, [], []

    roe = _num(info.get("returnOnEquity"))
    if roe is None:
        missing.append("ROE")
    else:
        roe *= 100
        pts += 20 if roe >= 18 else 12 if roe >= 12 else 6 if roe >= 8 else 0
        reasons.append(f"Return on equity {roe:.0f}%")

    pm = _num(info.get("profitMargins"))
    if pm is None:
        missing.append("profit margin")
    else:
        pm *= 100
        pts += 10 if pm >= 15 else 6 if pm >= 8 else 3 if pm > 0 else 0
        reasons.append(f"Profit margin {pm:.0f}%")

    eg = _num(info.get("earningsGrowth"))
    if eg is None:
        missing.append("earnings growth")
    else:
        eg *= 100
        pts += 15 if eg >= 15 else 9 if eg >= 5 else 4 if eg > 0 else 0
        reasons.append(f"Earnings growth {eg:+.0f}%")

    rg = _num(info.get("revenueGrowth"))
    if rg is None:
        missing.append("revenue growth")
    else:
        rg *= 100
        pts += 10 if rg >= 10 else 6 if rg >= 5 else 3 if rg > 0 else 0
        reasons.append(f"Revenue growth {rg:+.0f}%")

    de = _num(info.get("debtToEquity"))
    if info.get("sector") in FINANCIAL_SECTORS:
        pts += 6
        reasons.append("Bank/finance firm: debt ratio not scored")
    elif de is None:
        missing.append("debt ratio")
    else:
        pts += 10 if de < 50 else 6 if de < 100 else 2 if de < 200 else 0
        reasons.append(f"Debt-to-equity {de:.0f}%")

    pe = _num(info.get("trailingPE"))
    if pe is None or pe <= 0:
        missing.append("P/E")
        pts += 5
    else:
        pts += 15 if pe <= 20 else 10 if pe <= 30 else 5 if pe <= 45 else 0
        reasons.append(f"P/E {pe:.0f}")

    c = df["Close"]
    years = (c.index[-1] - c.index[0]).days / 365.25
    cagr = (c.iloc[-1] / c.iloc[0]) ** (1 / years) - 1 if years >= 2 else None
    if cagr is not None:
        pts += 15 if cagr >= 0.15 else 10 if cagr >= 0.08 else 5 if cagr > 0 else 0
        reasons.append(f"{years:.0f}-year price growth {cagr * 100:.0f}% a year")
    sma200 = c.rolling(200).mean().iloc[-1]
    if c.iloc[-1] > sma200:
        pts += 8
    else:
        reasons.append("Price below 200-day average")
    dd = c.iloc[-1] / c.tail(252).max() - 1
    pts += 7 if dd >= -0.30 else 3
    reasons.append(f"{dd * 100:.0f}% from 52-week high")

    score = int(round(pts / 110 * 100))  # 110 = maximum possible points
    if score >= 70:
        label = "ACCUMULATE"
    elif score >= 55:
        label = "WATCH"
    else:
        label = "SKIP"
    return {
        "symbol": symbol,
        "name": info.get("shortName") or symbol,
        "sector": info.get("sector") or "",
        "price": round(float(c.iloc[-1]), 2),
        "score": score,
        "signal": label,
        "reasons": reasons,
        "missing": missing,
    }


# ----------------------------------------------------------------- data access
def load_tickers(path=HERE / "tickers.txt"):
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            out.append(line)
    return out


def fetch_all(tickers):
    import yfinance as yf

    data = yf.download(
        [t + ".NS" for t in tickers],
        period="5y",
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        progress=False,
        threads=True,
    )
    prices = {}
    for t in tickers:
        try:
            df = data[t + ".NS"].dropna(subset=["Close"])
            if len(df) > 260:
                prices[t] = df
        except KeyError:
            pass
    return prices


def fetch_info(symbol):
    import yfinance as yf

    try:
        return yf.Ticker(symbol + ".NS").info or {}
    except Exception:
        return {}


def market_status(df):
    """Is the overall market (Nifty 50 index) weak? Simple, transparent rules."""
    c = df["Close"].dropna()
    sma50 = float(c.rolling(50).mean().iloc[-1])
    d1 = float(c.iloc[-1] / c.iloc[-2] - 1)
    d5 = float(c.iloc[-1] / c.iloc[-6] - 1)
    dd = float(c.iloc[-1] / c.tail(252).max() - 1)
    reasons = []
    if d1 <= -0.015:
        reasons.append(f"Nifty fell {d1 * 100:.1f}% in one day")
    if d5 <= -0.03:
        reasons.append(f"Nifty fell {d5 * 100:.1f}% in 5 days")
    below = float(c.iloc[-1]) < sma50
    if below:
        reasons.append("Nifty is below its 50-day average")
    if d1 <= -0.015 or d5 <= -0.03:
        status = "FALLING"
    elif below:
        status = "CAUTION"
    else:
        status = "OK"
    return {
        "status": status,
        "d1": round(d1, 4),
        "d5": round(d5, 4),
        "from_high": round(dd, 4),
        "level": round(float(c.iloc[-1]), 2),
        "reasons": reasons,
    }


def fetch_market():
    import yfinance as yf

    try:
        df = yf.download("^NSEI", period="2y", interval="1d", auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return market_status(df)
    except Exception:
        return None


def fetch_news(symbol, limit=3):
    """Latest headlines for a stock. Returns [] if anything goes wrong."""
    import yfinance as yf

    out = []
    try:
        for item in (yf.Ticker(symbol + ".NS").news or [])[:limit]:
            c = item.get("content", item)  # yfinance changed its format over time
            title = c.get("title")
            link = ((c.get("canonicalUrl") or {}).get("url")) or c.get("link") or ""
            src = (c.get("provider") or {}).get("displayName") or c.get("publisher") or ""
            when = c.get("pubDate") or ""
            if title:
                out.append({"title": title, "link": link, "source": src, "date": str(when)[:10]})
    except Exception:
        pass
    return out


# ----------------------------------------------------------------------- main
def build(prices, info_fn, market=None, news_fn=None):
    short, long_, skipped = [], [], []
    for sym, df in prices.items():
        try:
            row = short_term_row(sym, df)
            if row:
                short.append(row)
            long_.append(long_term_row(sym, df, info_fn(sym)))
        except Exception as e:  # keep going if one stock fails
            skipped.append(f"{sym}: {e}")
    short.sort(key=lambda r: r["score"], reverse=True)
    long_.sort(key=lambda r: r["score"], reverse=True)
    last_date = max(df.index[-1] for df in prices.values()).strftime("%d %b %Y")
    return {
        "as_of": last_date,
        "generated": dt.datetime.now(dt.timezone.utc).strftime("%d %b %Y %H:%M UTC"),
        "short": short,
        "long": long_,
        "market": market,
        "news": {s: news_fn(s) for s in prices} if news_fn else {},
        "skipped": skipped,
    }


def render(result):
    tpl = (HERE / "template.html").read_text(encoding="utf-8")
    return tpl.replace("__DATA__", json.dumps(result))


def main():
    tickers = load_tickers()
    prices = fetch_all(tickers)
    if len(prices) < 10:
        sys.exit(f"Only got data for {len(prices)} stocks - not publishing.")
    result = build(prices, fetch_info, fetch_market(), fetch_news)
    (HERE / "docs").mkdir(exist_ok=True)
    (HERE / "docs" / "data.json").write_text(json.dumps(result, indent=1))
    (HERE / "docs" / "index.html").write_text(render(result), encoding="utf-8")
    print(f"Done: {len(result['short'])} stocks, as of {result['as_of']}")


if __name__ == "__main__":
    main()
