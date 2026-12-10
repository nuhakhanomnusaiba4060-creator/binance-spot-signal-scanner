"""BUY signal detection with controlled-frequency, quality-first entry filters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Any
import math

import pandas as pd


SignalSide = Literal["BUY"]


@dataclass(frozen=True, slots=True)
class TradingSignal:
    """Validated BUY signal with ranking and entry-quality metrics."""

    symbol: str
    timeframe: str
    side: SignalSide
    entry_price: float
    atr: float
    timestamp: str
    rsi: float = 0.0
    relative_volume: float = 0.0
    score: float = 0.0
    entry_quality_score: float = 0.0
    setup_type: str = "EMA_CROSSOVER"


@dataclass(frozen=True, slots=True)
class WatchlistCandidate:
    """A near-ready setup that has not passed all BUY entry filters."""

    symbol: str
    timeframe: str
    price: float
    rsi: float
    relative_volume: float
    score: float
    reason: str
    timestamp: str


class SignalEngine:
    """Detect crossover, pullback and continuation BUY setups."""

    VALID_TIMEFRAMES = {"5m", "15m", "1h"}
    REQUIRED_COLUMNS = {"close", "ema_9", "ema_21", "rsi_14", "atr_14"}
    MINIMUM_RANKING_SCORE = 7.0
    MINIMUM_ENTRY_QUALITY_SCORE = 6.5
    MAX_RSI_FOR_ENTRY = 69.9
    MAX_RVOL_FOR_ENTRY = 5.0
    MAX_EMA_EXTENSION_ATR = 0.80
    MAX_CANDLE_BODY_WICK_RATIO = 0.55

    def __init__(self, rsi_threshold: float = 50.0) -> None:
        if not math.isfinite(rsi_threshold) or not 0 <= rsi_threshold <= 100:
            raise ValueError("RSI threshold must be between 0 and 100.")
        self.rsi_threshold = float(rsi_threshold)

    @staticmethod
    def _clamp(value: float) -> float:
        return max(0.0, min(10.0, float(value)))

    @classmethod
    def _rsi_score(cls, rsi: float) -> float:
        # Reward the usable momentum band; reduce score as RSI becomes extended.
        if rsi < 50:
            return cls._clamp((rsi - 45.0) * 0.8)
        if rsi <= 60:
            return 8.0 + (rsi - 50.0) * 0.2
        if rsi <= 65:
            return 10.0
        if rsi < 70:
            return max(5.0, 10.0 - (rsi - 65.0))
        return 0.0

    @classmethod
    def _volume_score(cls, relative_volume: float) -> float:
        # 1.2x–3.0x is the preferred zone; very large spikes are not rewarded.
        if relative_volume <= 0:
            return 0.0
        if relative_volume < 1.2:
            return cls._clamp((relative_volume / 1.2) * 7.0)
        if relative_volume <= 3.0:
            return 10.0
        if relative_volume < 5.0:
            return max(5.0, 10.0 - (relative_volume - 3.0) * 2.5)
        return 0.0

    @classmethod
    def calculate_ranking_score(
        cls,
        rsi: float,
        ema_fast: float,
        ema_slow: float,
        atr: float,
        relative_volume: float,
    ) -> float:
        values = (rsi, ema_fast, ema_slow, atr, relative_volume)
        if not all(math.isfinite(float(v)) for v in values) or atr <= 0:
            return 0.0
        if ema_fast <= ema_slow:
            return 0.0

        rsi_component = cls._rsi_score(rsi)
        ema_atr_ratio = (ema_fast - ema_slow) / atr
        # A modest positive EMA spread receives a base score so the
        # scanner does not become crossover-only or excessively quiet.
        momentum_component = cls._clamp(5.0 + (ema_atr_ratio / 0.30) * 5.0)
        volume_component = cls._volume_score(relative_volume)

        score = (
            rsi_component * 0.30
            + momentum_component * 0.40
            + volume_component * 0.30
        )
        return round(cls._clamp(score), 4)

    @staticmethod
    def _read_relative_volume(data: pd.DataFrame) -> float:
        for column in ("relative_volume", "rvol_20"):
            if column in data.columns:
                value = pd.to_numeric(data[column], errors="coerce").iloc[-1]
                if pd.isna(value):
                    return 0.0
                value = float(value)
                return value if math.isfinite(value) and value >= 0 else 0.0
        return 0.0

    @staticmethod
    def _timestamp(data: pd.DataFrame) -> str:
        try:
            value = data.index[-1]
            return value.isoformat() if hasattr(value, "isoformat") else str(value)
        except (IndexError, TypeError, AttributeError):
            return ""

    @staticmethod
    def _higher_timeframe_is_bullish(data: pd.DataFrame | None) -> bool:
        if data is None:
            return True
        if not isinstance(data, pd.DataFrame) or data.empty:
            return False
        required = {"close", "ema_9", "ema_21"}
        if not required.issubset(data.columns):
            return False
        try:
            row = data.iloc[-1]
            close = float(row["close"])
            fast = float(row["ema_9"])
            slow = float(row["ema_21"])
            if not all(math.isfinite(v) for v in (close, fast, slow)):
                return False
            if "rsi_14" in data.columns:
                rsi = float(row["rsi_14"])
                if not math.isfinite(rsi) or rsi < 48 or rsi >= 75:
                    return False
            return fast > slow and close > slow
        except (TypeError, ValueError, KeyError, IndexError):
            return False

    @classmethod
    def _candle_quality(cls, row: pd.Series) -> tuple[bool, float]:
        # OHLC validation is applied when the data provider supplies these fields.
        if not {"open", "high", "low", "close"}.issubset(row.index):
            return True, 7.5
        try:
            open_price = float(row["open"])
            high = float(row["high"])
            low = float(row["low"])
            close = float(row["close"])
            span = high - low
            if span <= 0 or not all(math.isfinite(v) for v in (open_price, high, low, close)):
                return False, 0.0
            body = close - open_price
            close_position = (close - low) / span
            upper_wick = (high - max(open_price, close)) / span
            valid = body > 0 and close_position >= 0.58 and upper_wick <= 0.45
            score = cls._clamp(
                (close_position * 6.0) + ((1.0 - upper_wick) * 4.0)
            )
            return valid, score
        except (TypeError, ValueError, ZeroDivisionError):
            return False, 0.0

    @staticmethod
    def _setup_type(data: pd.DataFrame, fast: float, slow: float, atr: float) -> str | None:
        previous = data.iloc[-2]
        current = data.iloc[-1]
        previous_fast = float(previous["ema_9"])
        previous_slow = float(previous["ema_21"])
        previous_close = float(previous["close"])
        close = float(current["close"])
        low = float(current["low"]) if "low" in data.columns else close
        current_open = float(current["open"]) if "open" in data.columns else close
        extension = (close - fast) / atr

        crossover = previous_fast <= previous_slow and fast > slow
        if crossover:
            return "EMA_CROSSOVER"

        bullish_alignment = fast > slow and close > slow
        if not bullish_alignment:
            return None

        # Retest: price probes the fast EMA and closes back above it.
        pullback = (
            low <= fast + 0.15 * atr
            and close > fast
            and close > current_open
            and extension <= 0.80
        )
        if pullback:
            return "PULLBACK_RETEST"

        # Continuation: aligned trend resumes with a higher close, without chasing.
        continuation = (
            previous_close > previous_fast
            and close > previous_close
            and close > fast
            and extension <= 0.55
        )
        if continuation:
            return "TREND_CONTINUATION"
        return None

    def detect_signal(
        self,
        symbol: str,
        timeframe: str,
        data: pd.DataFrame,
        higher_timeframe_data: pd.DataFrame | None = None,
        current_price: float | None = None,
    ) -> TradingSignal | None:
        symbol = str(symbol).upper().strip()
        timeframe = str(timeframe).strip()

        if not symbol.endswith("USDT") or timeframe not in self.VALID_TIMEFRAMES:
            return None
        if not isinstance(data, pd.DataFrame) or len(data) < 2:
            return None
        if not self.REQUIRED_COLUMNS.issubset(data.columns):
            return None

        try:
            previous = data.iloc[-2]
            current = data.iloc[-1]
            fast = float(current["ema_9"])
            slow = float(current["ema_21"])
            close = float(current["close"])
            rsi = float(current["rsi_14"])
            atr = float(current["atr_14"])
            values = (fast, slow, close, rsi, atr)
            if not all(math.isfinite(v) for v in values):
                return None
            if close <= 0 or atr <= 0 or not 0 <= rsi <= 100:
                return None
            if close <= slow:
                return None

            relative_volume = self._read_relative_volume(data)
            setup = self._setup_type(data, fast, slow, atr)
            if setup is None:
                return None

            # Reject late/chased entries, overheated RSI and extreme volume spikes.
            extension = (close - fast) / atr
            if extension < -0.10 or extension > self.MAX_EMA_EXTENSION_ATR:
                return None
            if rsi <= self.rsi_threshold or rsi >= 70.0:
                return None
            if relative_volume < 0.80 or relative_volume >= self.MAX_RVOL_FOR_ENTRY:
                return None

            if not self._higher_timeframe_is_bullish(higher_timeframe_data):
                return None

            candle_ok, candle_score = self._candle_quality(current)
            if not candle_ok:
                return None

            ranking_score = self.calculate_ranking_score(
                rsi=rsi,
                ema_fast=fast,
                ema_slow=slow,
                atr=atr,
                relative_volume=relative_volume,
            )
            if ranking_score < self.MINIMUM_RANKING_SCORE:
                return None

            htf_score = 8.0 if higher_timeframe_data is not None else 7.0
            extension_score = self._clamp(10.0 - max(0.0, extension) * 8.0)
            entry_quality = round(
                candle_score * 0.35 + extension_score * 0.35 + htf_score * 0.30,
                4,
            )
            if entry_quality < self.MINIMUM_ENTRY_QUALITY_SCORE:
                return None

            reference_price = close
            if current_price is not None:
                live_price = float(current_price)
                if not math.isfinite(live_price) or live_price <= 0:
                    return None
                # Do not chase a price that has moved materially since candle close.
                if abs(live_price - close) / atr > 0.35:
                    return None
                reference_price = live_price

            return TradingSignal(
                symbol=symbol,
                timeframe=timeframe,
                side="BUY",
                entry_price=reference_price,
                atr=atr,
                timestamp=self._timestamp(data),
                rsi=rsi,
                relative_volume=relative_volume,
                score=ranking_score,
                entry_quality_score=entry_quality,
                setup_type=setup,
            )
        except (TypeError, ValueError, KeyError, IndexError, ZeroDivisionError):
            return None

    def get_watchlist_candidate(
        self,
        symbol: str,
        timeframe: str,
        data: pd.DataFrame,
    ) -> WatchlistCandidate | None:
        """Return near-ready bullish setups without issuing a BUY signal."""
        if (
            not isinstance(data, pd.DataFrame)
            or len(data) < 2
            or not self.REQUIRED_COLUMNS.issubset(data.columns)
            or not str(symbol).upper().endswith("USDT")
            or timeframe not in self.VALID_TIMEFRAMES
        ):
            return None
        try:
            row = data.iloc[-1]
            close = float(row["close"])
            fast = float(row["ema_9"])
            slow = float(row["ema_21"])
            rsi = float(row["rsi_14"])
            atr = float(row["atr_14"])
            rvol = self._read_relative_volume(data)
            if not all(math.isfinite(v) for v in (close, fast, slow, rsi, atr, rvol)):
                return None
            if close <= 0 or atr <= 0 or fast <= slow:
                return None
            extension = (close - fast) / atr
            if extension < -0.25 or extension > 1.5 or rsi < 45 or rsi >= 75 or rvol < 0.6:
                return None

            reasons = []
            if rsi >= 70:
                reasons.append("RSI বেশি; ঠান্ডা হওয়ার অপেক্ষা")
            elif rsi < 50:
                reasons.append("RSI 50-এর ওপরে ওঠার অপেক্ষা")
            if rvol < 1.2:
                reasons.append("Volume confirmation অপেক্ষমাণ")
            if extension > 0.8:
                reasons.append("EMA থেকে দাম দূরে; Pullback অপেক্ষমাণ")
            if "open" in data.columns and float(row["close"]) <= float(row["open"]):
                reasons.append("Bullish candle confirmation অপেক্ষমাণ")
            if not reasons:
                reasons.append("Entry confirmation এখনো সম্পূর্ণ নয়")

            score = self.calculate_ranking_score(rsi, fast, slow, atr, rvol)
            return WatchlistCandidate(
                symbol=str(symbol).upper(),
                timeframe=timeframe,
                price=close,
                rsi=rsi,
                relative_volume=rvol,
                score=score,
                reason="; ".join(reasons),
                timestamp=self._timestamp(data),
            )
        except (TypeError, ValueError, KeyError, IndexError):
            return None
