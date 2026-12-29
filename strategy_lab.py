"""Compare several long-only Spot strategies on the same past data. Signals use closed candles only; entry is the next candle's open. Costs are about 0.4% per round trip. A stop is checked before a target. Limit: symbols are today's high-volume coins (survivorship bias), so real results are likely to be worse than shown here. """

from __future__ import annotations

import pandas as pd

from backtest import fetch
from binance_client import BinanceClient
from config import DEFAULT_BINANCE_BASE_URL
from indicators import calculate_atr, calculate_ema, calculate_rsi

DAYS = 540
COINS = 30
COST = 0.002  # fee + slippage + half spread, per side
# Stablecoins and stock-linked tokens seen in the top-volume list.
SKIP = {"RLUSD", "XUSD", "U", "BFUSD", "USD1", "USDC", "FDUSD",
        "SOXLB", "NVDAB", "SNDKB", "ANTB"}


def prepare(data):
    data = data.copy()
    data["atr"] = calculate_atr(data, 14)
    data["ema50"] = calculate_ema(data["close"], 50)
    data["ema200"] = calculate_ema(data["close"], 200)
    data["rsi"] = calculate_rsi(data["close"], 14)
    data["high_prev"] = data["high"].rolling(48).max().shift(1)
    data["vol_avg"] = data["volume"].rolling(20).mean().shift(1)
    return data


def four_hour(data):
    grouped = data.resample("4h")
    bars = grouped.agg({"open": "first", "high": "max", "low": "min",
                        "close": "last", "volume": "sum"})
    return bars[grouped["close"].count() == 4]


def entries(data, kind):
    if kind == "breakout":
        rule = ((data["close"] > data["high_prev"])
                & (data["volume"] > 1.5 * data["vol_avg"])
                & (data["close"] > data["ema200"]))
    else:  # dip buying inside an uptrend
        rule = ((data["ema50"] > data["ema200"])
                & (data["close"] > data["ema200"])
                & (data["rsi"] < 40))
    return rule.to_numpy()


def simulate(data, signal, exit_kind, allowed):
    o, h, l, c, atr = (data[x].to_numpy()
                       for x in ("open", "high", "low", "close", "atr"))
    trades, i = [], 200
    while i < len(data) - 1:
        if not (signal[i] and allowed[i]):
            i += 1
            continue
        entry, size = o[i + 1], atr[i]
        stop = entry - (2 if exit_kind == "fixed" else 3) * size
        target = entry + 4 * size if exit_kind == "fixed" else float("inf")
        best = entry
        last = min(i + 240, len(data) - 1)
        price, j = c[last], last
        for k in range(i + 1, last + 1):
            if l[k] <= stop:
                price, j = min(stop, o[k]), k
                break
            if h[k] >= target:
                price, j = target, k
                break
            if exit_kind == "trail":
                best = max(best, c[k])
                stop = max(stop, best - 3 * size)
        net = price * (1 - COST) / (entry * (1 + COST)) - 1
        trades.append((data.index[i], 100 * net))
        i = j + 1
    return trades


def stats(values):
    if not values:
        return 0, 0.0, 0.0
    wins = sum(v for v in values if v > 0)
    losses = -sum(v for v in values if v < 0)
    factor = wins / losses if losses else 99.0
    return len(values), sum(values) / len(values), factor


def main():
    client = BinanceClient(base_url=DEFAULT_BINANCE_BASE_URL)
    end = client.get_server_time()
    start = end - DAYS * 86_400_000

    def load(symbol):
        return fetch(client, symbol, "1h", start, end)

    btc_day = load("BTCUSDT")["close"].resample("1D").last()
    # shift(1): only finished days are known.
    btc_up = (btc_day > calculate_ema(btc_day, 50)).shift(1).eq(True)

    results = {}
    symbols = [s for s in client.get_usdt_symbols(limit=80)
               if s[:-4] not in SKIP]
    tested = 0
    for symbol in symbols:
        if tested >= COINS:
            break
        try:
            hourly = load(symbol)
            # Skip young listings and near-flat (pegged) pairs.
            if len(hourly) < 4000 or (
                    (hourly["high"] / hourly["low"] - 1).median() < 0.002):
                continue
            for tf, raw in (("1h", hourly), ("4h", four_hour(hourly))):
                data = prepare(raw)
                market = btc_up.reindex(data.index.floor("D")).eq(True).to_numpy()
                for kind in ("breakout", "dip"):
                    signal = entries(data, kind)
                    for exit_kind in ("fixed", "trail"):
                        for use_btc in (False, True):
                            allowed = market if use_btc else [True] * len(data)
                            key = (tf, kind, exit_kind, "btc" if use_btc else "-")
                            results.setdefault(key, []).extend(
                                simulate(data, signal, exit_kind, allowed))
            tested += 1
            print("tested", tested, symbol, flush=True)
        except Exception as exc:
            print("skipped", symbol, exc)

    split = pd.to_datetime(start + int((end - start) * 0.6), unit="ms", utc=True)
    print("\n=== RESULTS (avg = % per trade after costs) ===")
    print("tf entry exit btc | OLD n avg PF | NEW n avg PF")
    passed = 0
    for key, trades in sorted(results.items()):
        old = stats([v for t, v in trades if t < split])
        new = stats([v for t, v in trades if t >= split])
        good = old[0] >= 100 and new[0] >= 50 and old[2] > 1.2 and new[2] > 1.2
        passed += good
        print(f"{key[0]} {key[1]:<8} {key[2]:<5} {key[3]:<3} |"
              f"{old[0]:5} {old[1]:+6.2f} {old[2]:5.2f} |"
              f"{new[0]:5} {new[1]:+6.2f} {new[2]:5.2f}"
              f"{' <== CANDIDATE' if good else ''}")
    print(f"\nCandidates: {passed} of {len(results)}")


if __name__ == "__main__":
    main()
