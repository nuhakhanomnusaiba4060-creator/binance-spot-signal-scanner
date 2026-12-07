
"""BUY signal detection and technical candidate ranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import math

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
    rsi: float = 0.0
    relative_volume: float = 0.0
    score: float = 0.0


class SignalEngine:
    """Detect BUY EMA crossovers and calculate a ranking score."""

    VALID_TIMEFRAMES = {"5m", "15m", "1h"}

    REQUIRED_COLUMNS = {
        "close",
        "ema_9",
        "ema_21",
        "rsi_14",
        "atr_14",
    }

    MINIMUM_RANKING_SCORE = 7.0

    def __init__(self, rsi_threshold: float = 50.0) -> None:
        if not 0 < rsi_threshold < 100:
            raise ValueError("Invalid RSI threshold.")

        self.rsi_threshold = rsi_threshold

    @staticmethod
    def _clamp(value: float) -> float:
        return max(0.0, min(10.0, value))

    @classmethod
    def calculate_ranking_score(
        cls,
        rsi: float,
        ema_fast: float,
        ema_slow: float,
        atr: float,
        relative_volume: float,
    ) -> float:
        """Calculate a transparent 0-10 technical ranking score."""

        rsi_component = cls._clamp(
            ((rsi - 50.0) / 15.0) * 10.0
        )

        ema_atr_ratio = (ema_fast - ema_slow) / atr
        momentum_component = cls._clamp(
            (ema_atr_ratio / 0.5) * 10.0
        )

        if not math.isfinite(relative_volume) or relative_volume <= 0:
            volume_component = 0.0
        else:
            volume_component = cls._clamp(
                ((relative_volume - 1.0) / 1.0) * 10.0
            )

        score = (
            rsi_component * 0.30
            + momentum_component * 0.40
            + volume_component * 0.30
        )

        return round(score, 2)

    def detect_signal(
        self,
        data: pd.DataFrame,
        symbol: str,
        timeframe: str,
    ) -> TradingSignal | None:
        """Detect a BUY crossover on the latest supplied candle."""

        if timeframe not in self.VALID_TIMEFRAMES:
            raise ValueError("Unsupported timeframe.")

        if (
            not isinstance(symbol, str)
            or not symbol.endswith("USDT")
        ):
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

        numeric_values = [
            previous_fast,
            previous_slow,
            close,
            fast,
            slow,
            rsi,
            atr,
        ]

        if not all(math.isfinite(value) for value in numeric_values):
            return None

        if close <= 0 or atr <= 0 or not 0 <= rsi <= 100:
            return None

        # Preserve the existing BUY entry rules.
        buy_condition = (
            previous_fast <= previous_slow
            and fast > slow
            and rsi > self.rsi_threshold
            and close > slow
        )

        if not buy_condition:
            return None

        relative_volume = 0.0

        if "rvol_20" in data.columns:
            try:
                candidate_rvol = float(current["rvol_20"])
                if math.isfinite(candidate_rvol) and candidate_rvol > 0:
                    relative_volume = candidate_rvol
            except (TypeError, ValueError):
                pass

        score = self.calculate_ranking_score(
            rsi=rsi,
            ema_fast=fast,
            ema_slow=slow,
            atr=atr,
            relative_volume=relative_volume,
        )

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
            score=score,
        )
