
"""BUY signal detection and technical quality ranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd


SignalSide = Literal["BUY"]


@dataclass(frozen=True, slots=True)
class TradingSignal:
    symbol: str
    timeframe: str
    side: SignalSide
    entry_price: float
    atr: float
    timestamp: str
    rsi: float
    relative_volume: float
    ema_spread_atr: float
    score: float


class SignalEngine:
    """Detect BUY EMA crossovers and rank their technical quality."""

    VALID_TIMEFRAMES = {"5m", "15m", "1h"}

    REQUIRED_COLUMNS = {
        "close",
        "ema_9",
        "ema_21",
        "rsi_14",
        "atr_14",
        "relative_volume",
    }

    MINIMUM_SCORE = 7.0

    def __init__(self, rsi_threshold: float = 50.0) -> None:
        if not 0 < rsi_threshold < 100:
            raise ValueError("Invalid RSI threshold.")

        self.rsi_threshold = rsi_threshold

    @staticmethod
    def calculate_score(
        rsi: float,
        ema_spread_atr: float,
        relative_volume: float,
    ) -> float:
        """Return a transparent technical ranking score out of 10."""

        # RSI strength: maximum 3 points.
        if 60 <= rsi <= 70:
            rsi_score = 3.0
        elif 55 <= rsi < 60 or 70 < rsi <= 75:
            rsi_score = 2.0
        elif 50 < rsi < 55 or 75 < rsi <= 80:
            rsi_score = 1.0
        else:
            rsi_score = 0.0

        # EMA spread relative to ATR: maximum 3 points.
        if ema_spread_atr >= 0.50:
            ema_score = 3.0
        elif ema_spread_atr >= 0.25:
            ema_score = 2.0
        elif ema_spread_atr >= 0.10:
            ema_score = 1.0
        else:
            ema_score = 0.0

        # Relative volume: maximum 4 points.
        if relative_volume >= 1.50:
            volume_score = 4.0
        elif relative_volume >= 1.20:
            volume_score = 3.0
        elif relative_volume >= 1.00:
            volume_score = 2.0
        elif relative_volume >= 0.80:
            volume_score = 1.0
        else:
            volume_score = 0.0

        return round(rsi_score + ema_score + volume_score, 2)

    def detect_signal(
        self,
        data: pd.DataFrame,
        symbol: str,
        timeframe: str,
    ) -> TradingSignal | None:
        """Detect a BUY crossover on the latest supplied closed candle."""

        if timeframe not in self.VALID_TIMEFRAMES:
            raise ValueError("Unsupported timeframe.")

        if not isinstance(symbol, str) or not symbol.endswith("USDT"):
            raise ValueError("Only USDT trading pairs are supported.")

        if not isinstance(data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if not self.REQUIRED_COLUMNS.issubset(data.columns):
            raise ValueError("Required indicator columns are missing.")

        if len(data) < 22:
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
            current["relative_volume"],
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
            relative_volume = float(current["relative_volume"])
        except (TypeError, ValueError):
            return None

        numeric_values = [
            previous_fast,
            previous_slow,
            close,
            fast,
            slow,
            rsi,
            atr,
            relative_volume,
        ]

        if any(
            not pd.notna(value) or abs(value) == float("inf")
            for value in numeric_values
        ):
            return None

        if close <= 0 or atr <= 0 or relative_volume < 0:
            return None

        if not 0 <= rsi <= 100:
            return None

        # Existing BUY entry rules are unchanged.
        buy_condition = (
            previous_fast <= previous_slow
            and fast > slow
            and rsi > self.rsi_threshold
            and close > slow
        )

        if not buy_condition:
            return None

        ema_spread_atr = (fast - slow) / atr

        if ema_spread_atr <= 0:
            return None

        score = self.calculate_score(
            rsi=rsi,
            ema_spread_atr=ema_spread_atr,
            relative_volume=relative_volume,
        )

        if score < self.MINIMUM_SCORE:
            return None

        timestamp = str(data.index[-1])

        if "close_time" in data.columns:
            timestamp = str(current["close_time"])

        return TradingSignal(
            symbol=symbol,
            timeframe=timeframe,
            side="BUY",
            entry_price=close,
            atr=atr,
            timestamp=timestamp,
            rsi=rsi,
            relative_volume=relative_volume,
            ema_spread_atr=ema_spread_atr,
            score=score,
        )
