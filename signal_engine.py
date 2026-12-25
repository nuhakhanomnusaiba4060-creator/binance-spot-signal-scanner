
"""BUY signal detection with controlled-frequency, quality-first entry filters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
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
    entry_quality_score: float = 0.0


class SignalEngine:
    """Detect EMA crossover, pullback and continuation BUY setups."""

    VALID_TIMEFRAMES = {"5m", "15m", "1h"}
    REQUIRED_COLUMNS = {"close", "ema_9", "ema_21", "rsi_14", "atr_14"}
    CANDLE_COLUMNS = {"open", "high", "low", "close"}

    MINIMUM_RANKING_SCORE = 7.0
    MINIMUM_ENTRY_QUALITY_SCORE = 6.5

    MAX_RSI_FOR_ENTRY = 69.9
    MIN_RVOL_FOR_ENTRY = 0.80
    MAX_RVOL_FOR_ENTRY = 5.0

    MAX_EMA_EXTENSION_ATR = 0.80
    MAX_LIVE_PRICE_DEVIATION_ATR = 0.35

    def __init__(self, rsi_threshold: float = 50.0) -> None:
        if not math.isfinite(rsi_threshold) or not 0 <= rsi_threshold <= 100:
            raise ValueError("RSI threshold must be between 0 and 100.")

        self.rsi_threshold = float(rsi_threshold)
        self.last_rejection_reason = "not_checked"

    def _reject(self, reason: str) -> None:
        """Save the reason why the latest BUY evaluation was rejected."""
        self.last_rejection_reason = reason

    @staticmethod
    def _clamp(value: float) -> float:
        if not math.isfinite(float(value)):
            return 0.0
        return max(0.0, min(10.0, float(value)))

    @classmethod
    def _rsi_score(cls, rsi: float) -> float:
        if not math.isfinite(rsi) or rsi < 45 or rsi >= 70:
            return 0.0

        if rsi < 50:
            return cls._clamp((rsi - 45.0) * 0.8)

        if rsi <= 60:
            return cls._clamp(7.5 + (rsi - 50.0) * 0.15)

        if rsi <= 65:
            return 9.0

        return cls._clamp(9.0 - (rsi - 65.0) * 0.8)

    @classmethod
    def _volume_score(cls, relative_volume: float) -> float:
        if not math.isfinite(relative_volume) or relative_volume <= 0:
            return 0.0

        if relative_volume < 1.2:
            return cls._clamp(5.0 + (relative_volume / 1.2) * 3.0)

        if relative_volume <= 3.0:
            return cls._clamp(8.0 + ((relative_volume - 1.2) / 1.8))

        if relative_volume < 5.0:
            return cls._clamp(9.0 - (relative_volume - 3.0) * 2.0)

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

        if not all(math.isfinite(float(v)) for v in values):
            return 0.0

        if atr <= 0 or ema_fast <= ema_slow:
            return 0.0

        rsi_component = cls._rsi_score(rsi)

        ema_atr_ratio = (ema_fast - ema_slow) / atr
        momentum_component = cls._clamp(
            4.0 + (ema_atr_ratio / 0.50) * 4.5
        )

        volume_component = cls._volume_score(relative_volume)

        raw_score = (
            rsi_component * 0.30
            + momentum_component * 0.40
            + volume_component * 0.30
        )

        if raw_score > 7.0:
            raw_score = 7.0 + (raw_score - 7.0) * 0.70

        return round(cls._clamp(raw_score), 4)

    @staticmethod
    def _read_relative_volume(data: pd.DataFrame) -> float:
        for column in ("relative_volume", "rvol_20"):
            if column not in data.columns:
                continue

            try:
                value = pd.to_numeric(
                    data[column], errors="coerce"
                ).iloc[-1]

                if pd.isna(value):
                    return 0.0

                value = float(value)

                if not math.isfinite(value) or value < 0:
                    return 0.0

                return value

            except (TypeError, ValueError, IndexError, KeyError):
                return 0.0

        return 0.0

    @staticmethod
    def _timestamp(data: pd.DataFrame) -> str:
        try:
            value = data.index[-1]
            return value.isoformat() if hasattr(value, "isoformat") else str(value)
        except (IndexError, TypeError, AttributeError):
            return ""

    @staticmethod
    def _higher_timeframe_is_bullish(
        data: pd.DataFrame | None,
    ) -> bool:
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

            if close <= 0 or fast <= slow or close <= slow:
                return False

            if "rsi_14" in data.columns:
                rsi = float(row["rsi_14"])

                if not math.isfinite(rsi) or rsi < 48 or rsi >= 75:
                    return False

            return True

        except (TypeError, ValueError, KeyError, IndexError):
            return False

    @classmethod
    def _candle_quality(cls, row: pd.Series) -> tuple[bool, float]:
        if not cls.CANDLE_COLUMNS.issubset(row.index):
            return False, 0.0

        try:
            open_price = float(row["open"])
            high = float(row["high"])
            low = float(row["low"])
            close = float(row["close"])

            values = (open_price, high, low, close)

            if not all(math.isfinite(v) and v > 0 for v in values):
                return False, 0.0

            if high < low:
                return False, 0.0

            if high < max(open_price, close):
                return False, 0.0

            if low > min(open_price, close):
                return False, 0.0

            span = high - low

            if span <= 0:
                return False, 0.0

            body = close - open_price
            close_position = (close - low) / span
            upper_wick = (high - max(open_price, close)) / span

            valid = (
                body > 0
                and close_position >= 0.58
                and upper_wick <= 0.45
            )

            score = cls._clamp(
                close_position * 6.0
                + (1.0 - upper_wick) * 4.0
            )

            return valid, score

        except (TypeError, ValueError, ZeroDivisionError, KeyError):
            return False, 0.0

    @staticmethod
    def _setup_type(
        data: pd.DataFrame,
        fast: float,
        slow: float,
        atr: float,
    ) -> str | None:
        if len(data) < 2 or atr <= 0:
            return None

        previous = data.iloc[-2]
        current = data.iloc[-1]

        previous_fast = float(previous["ema_9"])
        previous_slow = float(previous["ema_21"])
        previous_close = float(previous["close"])
        close = float(current["close"])

        if not all(
            math.isfinite(v)
            for v in (
                previous_fast,
                previous_slow,
                previous_close,
                close,
            )
        ):
            return None

        low = float(current["low"]) if "low" in data.columns else close
        current_open = (
            float(current["open"]) if "open" in data.columns else close
        )

        if not all(math.isfinite(v) for v in (low, current_open)):
            return None

        extension = (close - fast) / atr

        if previous_fast <= previous_slow and fast > slow:
            return "EMA_CROSSOVER"

        if fast <= slow or close <= slow:
            return None

        pullback = (
            low <= fast + 0.15 * atr
            and close > fast
            and close > current_open
            and -0.10 <= extension <= 0.80
        )

        if pullback:
            return "PULLBACK_RETEST"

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
        self.last_rejection_reason = "not_checked"

        symbol = str(symbol).upper().strip()
        timeframe = str(timeframe).strip()

        if not symbol.endswith("USDT"):
            self._reject("invalid_symbol")
            return None

        if timeframe not in self.VALID_TIMEFRAMES:
            self._reject("invalid_timeframe")
            return None

        if not isinstance(data, pd.DataFrame) or len(data) < 2:
            self._reject("insufficient_data")
            return None

        if not self.REQUIRED_COLUMNS.issubset(data.columns):
            self._reject("missing_columns")
            return None

        try:
            current = data.iloc[-1]

            fast = float(current["ema_9"])
            slow = float(current["ema_21"])
            close = float(current["close"])
            rsi = float(current["rsi_14"])
            atr = float(current["atr_14"])

            if not all(
                math.isfinite(v)
                for v in (fast, slow, close, rsi, atr)
            ):
                self._reject("invalid_market_data")
                return None

            if (
                close <= 0
                or fast <= 0
                or slow <= 0
                or atr <= 0
                or not 0 <= rsi <= 100
            ):
                self._reject("invalid_market_data")
                return None

            if fast <= slow or close <= slow:
                self._reject("bearish_ema_trend")
                return None

            relative_volume = self._read_relative_volume(data)

            if relative_volume < self.MIN_RVOL_FOR_ENTRY:
                self._reject("below_minimum_rvol")
                return None

            if relative_volume >= self.MAX_RVOL_FOR_ENTRY:
                self._reject("excessive_rvol")
                return None

            if rsi <= self.rsi_threshold:
                self._reject("rsi_below_threshold")
                return None

            if rsi > self.MAX_RSI_FOR_ENTRY:
                self._reject("rsi_too_high")
                return None

            setup = self._setup_type(data, fast, slow, atr)

            if setup is None:
                self._reject("no_valid_setup")
                return None

            extension = (close - fast) / atr

            if extension < -0.10:
                self._reject("price_below_ema_extension")
                return None

            if extension > self.MAX_EMA_EXTENSION_ATR:
                self._reject("ema_extension_too_high")
                return None

            if not self._higher_timeframe_is_bullish(
                higher_timeframe_data
            ):
                self._reject("higher_timeframe_not_bullish")
                return None

            candle_ok, candle_score = self._candle_quality(current)

            if not candle_ok:
                self._reject("candle_confirmation_failed")
                return None

            ranking_score = self.calculate_ranking_score(
                rsi,
                fast,
                slow,
                atr,
                relative_volume,
            )

            if ranking_score < self.MINIMUM_RANKING_SCORE:
                self._reject("below_minimum_ranking_score")
                return None

            htf_score = (
                8.0 if higher_timeframe_data is not None else 7.0
            )

            extension_score = self._clamp(
                10.0 - max(0.0, extension) * 8.0
            )

            entry_quality = round(
                candle_score * 0.35
                + extension_score * 0.35
                + htf_score * 0.30,
                4,
            )

            if entry_quality < self.MINIMUM_ENTRY_QUALITY_SCORE:
                self._reject("below_minimum_entry_quality")
                return None

            reference_price = close

            if current_price is not None:
                live_price = float(current_price)

                if not math.isfinite(live_price) or live_price <= 0:
                    self._reject("invalid_live_price")
                    return None

                if (
                    abs(live_price - close) / atr
                    > self.MAX_LIVE_PRICE_DEVIATION_ATR
                ):
                    self._reject("live_price_deviation_too_high")
                    return None

                live_extension = (live_price - fast) / atr

                if live_extension < -0.10:
                    self._reject("live_price_below_extension")
                    return None

                if live_extension > self.MAX_EMA_EXTENSION_ATR:
                    self._reject("live_ema_extension_too_high")
                    return None

                reference_price = live_price

            self.last_rejection_reason = "passed"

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

        except (
            TypeError,
            ValueError,
            KeyError,
            IndexError,
            ZeroDivisionError,
        ):
            self._reject("analysis_exception")
            return None

    def get_watchlist_candidate(
        self,
        symbol: str,
        timeframe: str,
        data: pd.DataFrame,
    ) -> WatchlistCandidate | None:
        """Return near-ready bullish setups without issuing a BUY signal."""

        symbol = str(symbol).upper().strip()
        timeframe = str(timeframe).strip()

        if (
            not isinstance(data, pd.DataFrame)
            or len(data) < 2
            or not self.REQUIRED_COLUMNS.issubset(data.columns)
            or not symbol.endswith("USDT")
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

            if not all(
                math.isfinite(v)
                for v in (close, fast, slow, rsi, atr, rvol)
            ):
                return None

            if (
                close <= 0
                or fast <= 0
                or slow <= 0
                or atr <= 0
                or fast <= slow
                or close <= slow
                or rsi < 45
                or rsi >= 75
                or rvol < 0.60
            ):
                return None

            extension = (close - fast) / atr

            if extension < -0.25 or extension > 1.50:
                return None

            reasons: list[str] = []

            if rsi >= 70:
                reasons.append("RSI বেশি; ঠান্ডা হওয়ার অপেক্ষা")
            elif rsi <= self.rsi_threshold:
                reasons.append("RSI 50-এর ওপরে ওঠার অপেক্ষা")

            if rvol < self.MIN_RVOL_FOR_ENTRY:
                reasons.append("Volume confirmation অপেক্ষমাণ")
            elif rvol < 1.2:
                reasons.append("Volume তুলনামূলক দুর্বল")

            if extension > self.MAX_EMA_EXTENSION_ATR:
                reasons.append("EMA থেকে দাম দূরে; Pullback অপেক্ষমাণ")

            candle_ok, candle_score = self._candle_quality(row)

            if not candle_ok:
                reasons.append("Bullish candle confirmation অপেক্ষমাণ")

            if not reasons:
                reasons.append("Entry confirmation এখনো সম্পূর্ণ নয়")

            ranking_score = self.calculate_ranking_score(
                rsi,
                fast,
                slow,
                atr,
                rvol,
            )

            extension_score = self._clamp(
                10.0 - max(0.0, extension) * 8.0
            )

            entry_quality = round(
                candle_score * 0.50
                + extension_score * 0.50,
                4,
            )

            return WatchlistCandidate(
                symbol=symbol,
                timeframe=timeframe,
                price=close,
                rsi=rsi,
                relative_volume=rvol,
                score=ranking_score,
                reason="; ".join(reasons),
                timestamp=self._timestamp(data),
                entry_quality_score=entry_quality,
            )

        except (
            TypeError,
            ValueError,
            KeyError,
            IndexError,
            ZeroDivisionError,
        ):
            return None
