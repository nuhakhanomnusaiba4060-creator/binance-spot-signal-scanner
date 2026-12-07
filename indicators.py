
"""Technical indicators for Binance Spot Signal Scanner."""

from __future__ import annotations

import numpy as np
import pandas as pd


class IndicatorError(ValueError):
    """Raised when indicator input data is invalid."""


def validate_ohlcv(data: pd.DataFrame) -> None:
    """Validate required OHLCV columns and their values."""

    required = {"open", "high", "low", "close", "volume"}

    if not isinstance(data, pd.DataFrame):
        raise IndicatorError("Input must be a pandas DataFrame.")

    if not required.issubset(data.columns):
        raise IndicatorError("Missing required OHLCV columns.")

    if data.empty:
        raise IndicatorError("OHLCV data is empty.")

    numeric = {}

    for column in required:
        values = pd.to_numeric(data[column], errors="coerce")

        if values.isna().any() or not np.isfinite(values).all():
            raise IndicatorError(f"Invalid values in {column}.")

        if (values < 0).any():
            raise IndicatorError(f"Negative values in {column}.")

        numeric[column] = values

    if (numeric["close"] <= 0).any():
        raise IndicatorError("Close prices must be positive.")

    invalid_ohlc = (
        (numeric["high"] < numeric["low"])
        | (numeric["high"] < numeric["open"])
        | (numeric["high"] < numeric["close"])
        | (numeric["low"] > numeric["open"])
        | (numeric["low"] > numeric["close"])
    )

    if invalid_ohlc.any():
        raise IndicatorError("Invalid OHLC price relationships.")


def calculate_ema(series: pd.Series, period: int) -> pd.Series:
    """Calculate Exponential Moving Average."""

    if period <= 0:
        raise IndicatorError("EMA period must be positive.")

    values = pd.to_numeric(series, errors="coerce")

    if values.isna().any() or not np.isfinite(values).all():
        raise IndicatorError("Invalid EMA input.")

    return values.ewm(
        span=period,
        adjust=False,
        min_periods=period,
    ).mean()


def calculate_rsi(
    close: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Calculate RSI using Wilder's smoothing method."""

    if period <= 0:
        raise IndicatorError("RSI period must be positive.")

    values = pd.to_numeric(close, errors="coerce")

    if values.isna().any() or not np.isfinite(values).all():
        raise IndicatorError("Invalid RSI input.")

    if (values <= 0).any():
        raise IndicatorError("Close prices must be positive.")

    delta = values.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask(
        (avg_loss == 0) & (avg_gain > 0),
        100.0,
    )
    rsi = rsi.mask(
        (avg_gain == 0) & (avg_loss > 0),
        0.0,
    )
    rsi = rsi.mask(
        (avg_gain == 0) & (avg_loss == 0),
        50.0,
    )

    return rsi.clip(0, 100)


def calculate_atr(
    data: pd.DataFrame,
    period: int = 14,
) -> pd.Series:
    """Calculate Average True Range using Wilder's smoothing."""

    if period <= 0:
        raise IndicatorError("ATR period must be positive.")

    validate_ohlcv(data)

    high = pd.to_numeric(data["high"], errors="raise")
    low = pd.to_numeric(data["low"], errors="raise")
    close = pd.to_numeric(data["close"], errors="raise")

    previous_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    return true_range.ewm(
        alpha=1 / period,
        adjust=False,
        min_periods=period,
    ).mean()


def calculate_relative_volume(
    volume: pd.Series,
    period: int = 20,
) -> pd.Series:
    """Compare current volume with the preceding candles' average."""

    if period <= 0:
        raise IndicatorError(
            "Relative volume period must be positive."
        )

    values = pd.to_numeric(volume, errors="coerce")

    if values.isna().any() or not np.isfinite(values).all():
        raise IndicatorError("Invalid volume input.")

    if (values < 0).any():
        raise IndicatorError("Volume cannot be negative.")

    previous_average = values.shift(1).rolling(
        window=period,
        min_periods=period,
    ).mean()

    return values.div(
        previous_average.replace(0, np.nan)
    )


def calculate_indicators(
    data: pd.DataFrame,
    ema_fast: int = 9,
    ema_slow: int = 21,
    rsi_period: int = 14,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Calculate strategy indicators and compatible RVOL columns."""

    validate_ohlcv(data)

    if ema_fast <= 0 or ema_slow <= 0:
        raise IndicatorError("EMA periods must be positive.")

    if ema_fast >= ema_slow:
        raise IndicatorError(
            "Fast EMA must be smaller than slow EMA."
        )

    if ema_fast != 9 or ema_slow != 21:
        raise IndicatorError(
            "This strategy requires EMA 9 and EMA 21."
        )

    result = data.copy()

    for column in ("open", "high", "low", "close", "volume"):
        result[column] = pd.to_numeric(
            result[column],
            errors="raise",
        )

    result["ema_9"] = calculate_ema(
        result["close"], ema_fast
    )
    result["ema_21"] = calculate_ema(
        result["close"], ema_slow
    )
    result["rsi_14"] = calculate_rsi(
        result["close"], rsi_period
    )
    result["atr_14"] = calculate_atr(
        result, atr_period
    )

    relative_volume = calculate_relative_volume(
        result["volume"],
        period=20,
    )

    # Both names contain exactly the same calculation.
    result["rvol_20"] = relative_volume
    result["relative_volume"] = relative_volume

    return result
