
"""BUY and SELL signal detection engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd


SignalSide = Literal["BUY", "SELL"]


@dataclass(frozen=True, slots=True)
class TradingSignal:
    symbol: str
    timeframe: str
    side: SignalSide
    entry_price: float
    atr: float
    timestamp: str


class SignalEngine:
    """Detect EMA crossover signals using closed candle data."""

    VALID_TIMEFRAMES = {"5m", "15m", "1h"}

    REQUIRED_COLUMNS = {
        "close",
        "ema_9",
        "ema_21",
        "rsi_14",
        "atr_14",
    }

    def __init__(
        self,
        rsi_threshold: float = 50.0,
    ) -> None:

        if not 0 < rsi_threshold < 100:
            raise ValueError("Invalid RSI threshold.")

        self.rsi_threshold = rsi_threshold

    def detect_signal(
        self,
        data: pd.DataFrame,
        symbol: str,
        timeframe: str,
    ) -> TradingSignal | None:
        """Detect a BUY or SELL crossover on the latest closed candle."""

        if timeframe not in self.VALID_TIMEFRAMES:
            raise ValueError("Unsupported timeframe.")

        if not isinstance(symbol, str) or not symbol.endswith("USDT"):
            raise ValueError("Only USDT trading pairs are supported.")

        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if not self.REQUIRED_COLUMNS.issubset(data.columns):
            raise ValueError("Required indicator columns are missing.")

        if len(data) < 2:
            return None

        previous = data.iloc[-2]
        current = data.iloc[-1]

        values = [
            previous["ema_9"],
            previous["ema_21"],
            current["close"],
            current["ema_9"],
            current["ema_21"],
            current["rsi_14"],
            current["atr_14"],
        ]

        if any(pd.isna(value) for value in values):
            return None

        try:
            previous_fast = float(previous["ema_9"])
            previous_slow = float(previous["ema_21"])

            close = float(current["close"])
            fast = float(current["ema_9"])
            slow = float(current["ema_21"])
            rsi = float(current["rsi_14"])
            atr = float(current["atr_14"])

        except (TypeError, ValueError):
            return None

        if (
            not all(
                pd.notna(value)
                and abs(value) != float("inf")
                for value in [
                    previous_fast,
                    previous_slow,
                    close,
                    fast,
                    slow,
                    rsi,
                    atr,
                ]
            )
        ):
            return None

        if close <= 0 or atr <= 0:
            return None

        if not 0 <= rsi <= 100:
            return None

        timestamp = str(data.index[-1])

        if "close_time" in data.columns:
            timestamp = str(current["close_time"])

        # BUY crossover
        if (
            previous_fast <= previous_slow
            and fast > slow
            and rsi > self.rsi_threshold
            and close > slow
        ):
            return TradingSignal(
                symbol=symbol,
                timeframe=timeframe,
                side="BUY",
                entry_price=close,
                atr=atr,
                timestamp=timestamp,
            )

        # SELL crossover
        if (
            previous_fast >= previous_slow
            and fast < slow
            and rsi < self.rsi_threshold
            and close < slow
        ):
            return TradingSignal(
                symbol=symbol,
                timeframe=timeframe,
                side="SELL",
                entry_price=close,
                atr=atr,
                timestamp=timestamp,
            )

        return None
