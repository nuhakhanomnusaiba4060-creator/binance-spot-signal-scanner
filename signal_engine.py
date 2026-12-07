
"""BUY signal detection and technical candidate ranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import math

import pandas as pd


SignalSide = Literal["BUY"]


@dataclass(frozen=True, slots=True)
class TradingSignal:
    """Validated BUY signal with technical ranking metrics."""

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
    """Detect EMA crossover BUY signals and rank candidates."""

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
        if (
            not math.isfinite(rsi_threshold)
            or not 0 <= rsi_threshold <= 100
        ):
            raise ValueError(
                "RSI threshold must be between 0 and 100."
            )

        self.rsi_threshold = float(rsi_threshold)

    @staticmethod
    def _clamp(value: float) -> float:
        """Clamp a numeric component to the 0-10 range."""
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
        """Calculate weighted RSI, EMA momentum and RVOL score."""

        values = (
            rsi,
            ema_fast,
            ema_slow,
            atr,
            relative_volume,
        )

        if not all(math.isfinite(float(value)) for value in values):
            return 0.0

        if atr <= 0:
            return 0.0

        # RSI: 30%
        rsi_component = cls._clamp(
            ((rsi - 50.0) / 15.0) * 10.0
        )

        # EMA momentum relative to ATR: 40%
        ema_atr_ratio = (ema_fast - ema_slow) / atr
        momentum_component = cls._clamp(
            (ema_atr_ratio / 0.5) * 10.0
        )

        # Relative volume: 30%
        if relative_volume <= 0:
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

        return round(cls._clamp(score), 4)

    @staticmethod
    def _read_relative_volume(data: pd.DataFrame) -> float:
        """Read RVOL using either supported column name."""

        for column in ("relative_volume", "rvol_20"):
            if column in data.columns:
                value = pd.to_numeric(
                    data[column],
                    errors="coerce",
                ).iloc[-1]

                if pd.isna(value):
                    return 0.0

                value = float(value)

                if not math.isfinite(value) or value < 0:
                    return 0.0

                return value

        return 0.0

    @staticmethod
    def _timestamp(data: pd.DataFrame) -> str:
        """Return the latest candle timestamp as a string."""

        try:
            value = data.index[-1]

            if hasattr(value, "isoformat"):
                return value.isoformat()

            return str(value)
        except (IndexError, TypeError, AttributeError):
            return ""

    def detect_signal(
        self,
        symbol: str,
        timeframe: str,
        data: pd.DataFrame,
    ) -> TradingSignal | None:
        """Detect a BUY signal from the latest two candles."""

        symbol = str(symbol).upper().strip()
        timeframe = str(timeframe).strip()

        if not symbol.endswith("USDT"):
            return None

        if timeframe not in self.VALID_TIMEFRAMES:
            return None

        if not isinstance(data, pd.DataFrame):
            return None

        if len(data) < 2:
            return None

        if not self.REQUIRED_COLUMNS.issubset(data.columns):
            return None

        try:
            previous = data.iloc[-2]
            current = data.iloc[-1]

            previous_fast = float(previous["ema_9"])
            previous_slow = float(previous["ema_21"])

            fast = float(current["ema_9"])
            slow = float(current["ema_21"])
            close = float(current["close"])
            rsi = float(current["rsi_14"])
            atr = float(current["atr_14"])

            numeric_values = (
                previous_fast,
                previous_slow,
                fast,
                slow,
                close,
                rsi,
                atr,
            )

            if not all(
                math.isfinite(value)
                for value in numeric_values
            ):
                return None

            if close <= 0 or atr <= 0:
                return None

            if not 0 <= rsi <= 100:
                return None

            relative_volume = self._read_relative_volume(data)

            # Preserve the original EMA 9/21 BUY crossover rule.
            buy_condition = (
                previous_fast <= previous_slow
                and fast > slow
                and rsi > self.rsi_threshold
                and close > slow
            )

            if not buy_condition:
                return None

            score = self.calculate_ranking_score(
                rsi=rsi,
                ema_fast=fast,
                ema_slow=slow,
                atr=atr,
                relative_volume=relative_volume,
            )

            # Reject candidates below the approved minimum score.
            if score < self.MINIMUM_RANKING_SCORE:
                return None

            return TradingSignal(
                symbol=symbol,
                timeframe=timeframe,
                side="BUY",
                entry_price=close,
                atr=atr,
                timestamp=self._timestamp(data),
                rsi=rsi,
                relative_volume=relative_volume,
                score=score,
            )

        except (TypeError, ValueError, KeyError, IndexError):
            return None
