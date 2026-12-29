"""Backtest the scanner's BUY rules on past Binance Spot candles. Entry is the next candle's open. Exit is stop-loss, T1, or a time limit. If one candle touches both stop and T1, the stop is assumed (pessimistic). Fees, slippage and the live profitability gate are included. Limits: spread is assumed, and symbols are today's top coins (survivorship bias). """

from __future__ import annotations

import argparse
import time

import pandas as pd

from binance_client import BinanceClient
from config import DEFAULT_BINANCE_BASE_URL
from indicators import calculate_indicators
from profitability import estimate_spot_profitability
from risk_manager import RiskManager
from signal_engine import SignalEngine

MINUTES = {"5m": 5, "15m": 15, "1h": 60}
HIGHER = {"5m": "15m", "15m": "1h", "1h": None}
MAX_HOLD = {"5m": 48, "15m": 32, "1h": 24}  # candles
HALF_SPREAD = 0.0005
INVESTMENT = 10.0


def fetch(client, symbol, interval, start_ms, end_ms):
    rows = []
    while start_ms < end_ms:
        batch = client._request(
            "/api/v3/klines",
            {"symbol": symbol, "interval": interval,
             "startTime": start_ms, "endTime": end_ms, "limit": 1000},
        )
        if not batch:
            break
        rows += batch
        start_ms = batch[-1][6] + 1
        time.sleep(0.1)
    data = pd.DataFrame([r[:7] for r in rows], columns=[
        "open_time", "open", "high", "low", "close", "volume", "close_time"])
    data = data.astype(float)
    data = data[data["close_time"] < end_ms]
    data.index = pd.to_datetime(data["open_time"], unit="ms", utc=True)
    return data


def simulate(symbol, tf, data, higher, btc, risk_manager):
    """Return the list of trades. `btc` (or None) is the market filter."""
    engine = SignalEngine(rsi_threshold=50.0)
    trades = []
    free_at = 0
    close_times = data["close_time"].to_numpy()
    for i in range(50, len(data) - 1):
        if i < free_at:
            continue
        htf = None
        if higher is not None:
            n = higher["close_time"].searchsorted(close_times[i], side="right")
            if n < 50:
                continue
            htf = higher.iloc[n - 1:n]
        if btc is not None:
            n = btc["close_time"].searchsorted(close_times[i], side="right")
            if n < 50 or not btc["close"].iat[n - 1] > btc["ema_21"].iat[n - 1]:
                continue
        signal = engine.detect_signal(symbol, tf, data.iloc[i - 1:i + 1], htf)
        if signal is None:
            continue
        entry = float(data["open"].iat[i + 1])
        # Skip entries that ran away, as the live scanner does.
        if abs(entry - signal.entry_price) > 0.35 * signal.atr:
            continue
        try:
            risk = risk_manager.calculate(entry, signal.atr, "BUY")
            gate = estimate_spot_profitability(
                investment_usdt=INVESTMENT, entry_reference_price=entry,
                stop_price=risk.stop_loss, target_price=risk.t1,
                bid_price=entry * (1 - HALF_SPREAD),
                ask_price=entry * (1 + HALF_SPREAD))
        except ValueError:
            continue
        if not gate.qualifies:
            continue

        last = min(i + MAX_HOLD[tf], len(data) - 1)
        exit_price, exit_index = float(data["close"].iat[last]), last
        for j in range(i + 1, last + 1):
            if data["low"].iat[j] <= risk.stop_loss:
                exit_price = min(risk.stop_loss, float(data["open"].iat[j]))
                exit_index = j
                break
            if data["high"].iat[j] >= risk.t1:
                exit_price, exit_index = risk.t1, j
                break

        fee, slip = 0.001, 0.0005
        quantity = INVESTMENT / (1 + fee) / (entry * (1 + HALF_SPREAD + slip))
        received = quantity * exit_price * (1 - HALF_SPREAD - slip) * (1 - fee)
        trades.append({"symbol": symbol, "tf": tf, "time": data.index[i],
                       "pnl": received - INVESTMENT})
        # One trade per symbol at a time, then 24h cooldown.
        free_at = max(exit_index + 1, i + 24 * 60 // MINUTES[tf])
    return trades


def report(name, trades):
    if not trades:
        print(f"{name:<22} no trades")
        return
    pnl = pd.Series([t["pnl"] for t in trades])
    wins, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    factor = wins / losses if losses else float("inf")
    print(f"{name:<22} trades={len(pnl):<5} win={100 * (pnl > 0).mean():5.1f}% "
          f"net=${pnl.sum():+8.2f} avg=${pnl.mean():+.4f} PF={factor:.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--top", type=int, default=30)
    args = parser.parse_args()

    client = BinanceClient(base_url=DEFAULT_BINANCE_BASE_URL)
    end = client.get_server_time()
    start = end - args.days * 86_400_000
    warmup = 100 * 3_600_000
    managers = {"5m": RiskManager(2.0, 3.0, 4.0, 5.0),
                "15m": RiskManager(2.0, 3.0, 4.0, 5.0),
                "1h": RiskManager()}

    def load(symbol, tf):
        return calculate_indicators(fetch(client, symbol, tf, start - warmup, end))

    btc = load("BTCUSDT", "1h")
    results = {False: [], True: []}
    for symbol in client.get_usdt_symbols(limit=args.top):
        print("testing", symbol, flush=True)
        try:
            frames = {tf: load(symbol, tf) for tf in MINUTES}
        except Exception as exc:
            print(" skipped:", exc)
            continue
        for tf in MINUTES:
            higher = frames.get(HIGHER[tf])
            for use_btc in results:
                results[use_btc] += simulate(
                    symbol, tf, frames[tf], higher,
                    btc if use_btc else None, managers[tf])

    split = pd.to_datetime(start + int((end - start) * 0.7), unit="ms", utc=True)
    for use_btc, trades in results.items():
        print(f"\n=== {'WITH' if use_btc else 'WITHOUT'} BTC trend filter ===")
        for tf in MINUTES:
            chosen = [t for t in trades if t["tf"] == tf]
            report(f"{tf} all", chosen)
            report(f"{tf} older 70%", [t for t in chosen if t["time"] < split])
            report(f"{tf} recent 30%", [t for t in chosen if t["time"] >= split])


if __name__ == "__main__":
    main()
