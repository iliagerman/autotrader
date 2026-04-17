"""
Validate the Black-Scholes approximation in backtester.py against real
historical SPY option prices from Polygon.io.

Approach:
  1. Pick a sample of trading days from the primary CV fold window.
  2. For each day: find the ATM 0DTE SPY call + put.
  3. Fetch minute-aggregate bars for those contracts.
  4. Compute real P&L of a 10AM→3PM hold using the minute bars.
  5. Compare to what evaluation.backtester.estimate_option_pnl would have
     predicted given the same SPY entry/exit and VIX.

Output: per-sample and aggregate bias + correlation report.

Run: ../.venv/bin/python evaluation/polygon_validate.py
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import requests
import pandas as pd
import numpy as np

from config.settings import POLYGON
from evaluation.backtester import estimate_option_pnl

DAILY_CACHE = Path(__file__).parent.parent / "data" / "cache" / "prepared_data.pkl"

ET = timezone(timedelta(hours=-5))  # EST; Polygon timestamps are UTC

CACHE_DIR = Path(__file__).parent.parent / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
POLYGON_CACHE = CACHE_DIR / "polygon_spy_samples.pkl"


def _rate_limit(last_call_ts: list[float]) -> None:
    """Basic tier = 5 calls/min. Keep to 4.5/min for safety."""
    now = time.time()
    last_call_ts[:] = [t for t in last_call_ts if now - t < 60]
    if len(last_call_ts) >= 4:
        sleep_for = 60 - (now - last_call_ts[0]) + 1
        print(f"  [rate-limit] sleeping {sleep_for:.0f}s", flush=True)
        time.sleep(max(sleep_for, 0))
    last_call_ts.append(time.time())


def _poly_get(url: str, params: dict, last_call_ts: list[float]) -> dict:
    _rate_limit(last_call_ts)
    params = {**params, "apiKey": POLYGON.api_key}
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def find_0dte_atm_contracts(trade_date: date, spy_price_10am: float, last_call_ts: list[float]) -> tuple[str | None, str | None]:
    """Return (call_ticker, put_ticker) for the ATM 0DTE SPY option on trade_date.

    Returns (None, None) if no 0DTE options exist for that date (weekends,
    some pre-2022 days before daily-expiry SPY options launched).
    """
    iso = trade_date.strftime("%Y-%m-%d")
    url = "https://api.polygon.io/v3/reference/options/contracts"
    # Fetch all SPY contracts expiring on trade_date
    params = {
        "underlying_ticker": "SPY",
        "expiration_date": iso,
        "limit": 1000,
        "expired": "true",  # include contracts that have since expired
    }
    data = _poly_get(url, params, last_call_ts)
    results = data.get("results") or []
    if not results:
        return None, None
    # Find strike closest to spy_price_10am for each contract_type
    calls = [c for c in results if c.get("contract_type") == "call"]
    puts = [c for c in results if c.get("contract_type") == "put"]
    if not calls or not puts:
        return None, None
    best_call = min(calls, key=lambda c: abs(c.get("strike_price", 0) - spy_price_10am))
    best_put = min(puts, key=lambda c: abs(c.get("strike_price", 0) - spy_price_10am))
    return best_call["ticker"], best_put["ticker"]


def fetch_minute_bars(ticker: str, trade_date: date, last_call_ts: list[float]) -> pd.DataFrame:
    """Fetch minute aggregates for `ticker` on `trade_date`. Returns empty DataFrame if none."""
    iso = trade_date.strftime("%Y-%m-%d")
    url = f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/minute/{iso}/{iso}"
    data = _poly_get(url, {"adjusted": "true", "sort": "asc", "limit": 500}, last_call_ts)
    results = data.get("results") or []
    if not results:
        return pd.DataFrame()
    df = pd.DataFrame(results)
    df["dt_utc"] = pd.to_datetime(df["t"], unit="ms", utc=True)
    df["dt_et"] = df["dt_utc"].dt.tz_convert("America/New_York")
    return df


def price_at(bars: pd.DataFrame, target_et: datetime, tolerance_minutes: int = 10) -> float | None:
    """Return option price at ~target_et ET (uses nearest bar within tolerance). None if missing."""
    if bars.empty:
        return None
    diffs = (bars["dt_et"] - pd.Timestamp(target_et, tz="America/New_York")).abs()
    nearest_idx = diffs.idxmin()
    if diffs.loc[nearest_idx] > pd.Timedelta(minutes=tolerance_minutes):
        return None
    # Use close of the bar
    return float(bars.loc[nearest_idx, "c"])


_DAILY_CACHE_DF: pd.DataFrame | None = None


def _load_daily_cache() -> pd.DataFrame:
    """Load the daily system's cached dataframe — has open_10am, close_3pm, vix per day."""
    global _DAILY_CACHE_DF
    if _DAILY_CACHE_DF is None:
        _DAILY_CACHE_DF = pd.read_pickle(DAILY_CACHE)
    return _DAILY_CACHE_DF


def get_spy_intraday_and_vix(trade_date: date) -> tuple[float | None, float | None, float | None]:
    """Return (spy_10am, spy_3pm, vix) for trade_date from the cached daily dataframe."""
    df = _load_daily_cache()
    row = df[df["date"] == trade_date]
    if row.empty:
        return None, None, None
    r = row.iloc[0]
    vix = r.get("vix")
    spy10 = r.get("open_10am")
    spy15 = r.get("close_3pm")
    if pd.isna(spy10) or pd.isna(spy15) or pd.isna(vix):
        return None, None, None
    return float(spy10), float(spy15), float(vix)


@dataclass
class Sample:
    trade_date: date
    direction: int           # +1 call, -1 put
    spy_10am: float
    spy_3pm: float
    vix: float
    real_entry: float        # option price at 10AM
    real_exit: float         # option price at 3PM
    contract: str
    option_cost: float = 1200.0  # IRON_LAWS-like position size


def main():
    sample_dates = [
        # Recent, liquid days spanning different market regimes (2024)
        date(2024, 6, 3),   # Mon — post-weekend normal
        date(2024, 7, 15),  # Mon
        date(2024, 8, 5),   # Black Monday vol spike
        date(2024, 9, 18),  # FOMC
        date(2024, 10, 10), # Normal Thu
        date(2024, 11, 6),  # Post-election Wed
        date(2024, 12, 18), # FOMC decision day
        date(2025, 1, 15),  # CPI day
        date(2025, 2, 12),  # CPI day
        date(2025, 3, 12),  # CPI day
    ]

    last_call_ts: list[float] = []
    rows = []
    for d in sample_dates:
        print(f"\n==> {d.isoformat()}")
        spy10, spy15, vix = get_spy_intraday_and_vix(d)
        if spy10 is None:
            print("  no SPY/VIX data in daily cache")
            continue
        print(f"  SPY 10AM={spy10:.2f}  3PM={spy15:.2f}  VIX={vix:.2f}")

        call_t, put_t = find_0dte_atm_contracts(d, spy10, last_call_ts)
        if call_t is None or put_t is None:
            print("  no 0DTE contracts")
            continue
        print(f"  call={call_t}  put={put_t}")

        for direction, ticker in [(+1, call_t), (-1, put_t)]:
            bars = fetch_minute_bars(ticker, d, last_call_ts)
            if bars.empty:
                print(f"  no bars for {ticker}")
                continue
            entry = price_at(bars, datetime.fromisoformat(f"{d.isoformat()}T10:00:00"))
            exit_ = price_at(bars, datetime.fromisoformat(f"{d.isoformat()}T15:00:00"))
            if entry is None or exit_ is None:
                print(f"  missing entry/exit for {ticker} (entry={entry} exit={exit_})")
                continue
            rows.append(Sample(d, direction, spy10, spy15, vix, entry, exit_, ticker).__dict__)
            print(f"  [{'CALL' if direction>0 else 'PUT '}] entry=${entry:.2f}  exit=${exit_:.2f}  "
                  f"return={(exit_-entry)/entry*100:+.1f}%")

    if not rows:
        print("\nNo samples collected")
        return

    df = pd.DataFrame(rows)
    df.to_pickle(POLYGON_CACHE)
    print(f"\nSaved {len(df)} samples to {POLYGON_CACHE.name}")

    # Compare real vs BS prediction
    option_cost = 1200.0
    real_pnls = []
    bs_pnls = []
    for _, r in df.iterrows():
        # Real P&L: how many contracts did $1200 buy at real price?
        contracts = option_cost / (r["real_entry"] * 100)  # each contract = 100 shares
        real_pnl = contracts * 100 * (r["real_exit"] - r["real_entry"]) * r["direction"]
        # Cap loss at option cost
        real_pnl = max(real_pnl, -option_cost)

        # BS approximation
        bs_pnl = estimate_option_pnl(
            spy_entry_price=r["spy_10am"],
            spy_exit_price=r["spy_3pm"],
            direction=r["direction"],
            hold_hours=5.0,  # 10AM->3PM
            vix=r["vix"],
            option_cost=option_cost,
        )
        real_pnls.append(real_pnl)
        bs_pnls.append(bs_pnl)
        print(f"  {r['trade_date']} {'CALL' if r['direction']>0 else 'PUT '}: "
              f"real=${real_pnl:+.0f}  BS=${bs_pnl:+.0f}  diff=${real_pnl-bs_pnl:+.0f}")

    real = np.array(real_pnls)
    bs = np.array(bs_pnls)
    print("\n--- Aggregate ---")
    print(f"n={len(real)}")
    print(f"Real: mean=${real.mean():+.0f}  median=${np.median(real):+.0f}  std=${real.std():.0f}")
    print(f"BS:   mean=${bs.mean():+.0f}  median=${np.median(bs):+.0f}  std=${bs.std():.0f}")
    print(f"Correlation: {np.corrcoef(real, bs)[0, 1]:.3f}")
    print(f"Sign agreement: {(np.sign(real) == np.sign(bs)).mean():.0%}")
    print(f"Mean BS bias (real - bs): ${(real - bs).mean():+.0f}")
    print(f"|error| median: ${np.abs(real - bs).median() if False else np.median(np.abs(real - bs)):.0f}")
    mape = np.abs(real - bs) / np.abs(real).clip(1e-6, None)
    print(f"|error|/|real| median: {np.median(mape) * 100:.0f}%")


if __name__ == "__main__":
    main()
