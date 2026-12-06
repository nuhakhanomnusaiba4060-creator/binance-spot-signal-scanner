
"""Fetch and prepare closed-candle OHLCV market data."""

from __future__ import annotations

import time

import pandas as pd

from binance_client import BinanceClient


class MarketDataError(Exception):
    """Raised when market data is missing or invalid."""


class MarketDataProvider:
    """Converts Binance klines into clean, closed-candle DataFrames."""

    COLUMNS = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "quote_volume",
        "trades",
        "taker_buy_base",
        "taker_buy_quote",
        "ignore",
    ]

    ALLOWED_TIMEFRAMES = {"5m", "15m", "1h"}

    def __init__(
        self,
        client: BinanceClient,
        candle_limit: int = 100,
    ) -> None:
        if candle_limit < 30:
            raise ValueError("candle_limit must be at least 30")

        self.client = client
        self.candle_limit = candle_limit

    def get_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        limit: int | None = None,
    ) -> pd.DataFrame:
        """Return OHLCV data containing only fully closed candles."""

        symbol = symbol.upper()

        if not symbol.endswith("USDT"):
            raise ValueError("Only USDT trading pairs are supported")

        if timeframe not in self.ALLOWED_TIMEFRAMES:
            raise ValueError(f"Unsupported timeframe: {timeframe}")

        requested_limit = limit or self.candle_limit

        if requested_limit < 30 or requested_limit > 1000:
            raise ValueError("limit must be between 30 and 1000")

        try:
            raw_klines = self.client.get_klines(
                symbol=symbol,
                interval=timeframe,
                limit=requested_limit,
            )
        except Exception as exc:
            raise MarketDataError(
                f"Failed to fetch {symbol} {timeframe} data: {exc}"
            ) from exc

        if not raw_klines:
            raise MarketDataError(
                f"No market data received for {symbol} {timeframe}"
            )

        try:
            data = pd.DataFrame(
                raw_klines,
                columns=self.COLUMNS,
            )

            numeric_columns = [
                "open",
                "high",
                "low",
                "close",
                "volume",
            ]

            for column in numeric_columns:
                data[column] = pd.to_numeric(
                    data[column],
                    errors="raise",
                )

            data["open_time"] = pd.to_numeric(
                data["open_time"],
                errors="raise",
            )

            data["close_time"] = pd.to_numeric(
                data["close_time"],
                errors="raise",
            )

            now_ms = int(time.time() * 1000)

            # Binance close_time is the final millisecond of a candle.
            data = data[data["close_time"] < now_ms].copy()

            if data.empty:
                raise MarketDataError(
                    f"No closed candles available for {symbol} {timeframe}"
                )

            data = data.sort_values("open_time")
            data = data.drop_duplicates(
                subset=["open_time"],
                keep="last",
            )

            data = data.tail(requested_limit)

            data = data.set_index(
                pd.to_datetime(
                    data["open_time"],
                    unit="ms",
                    utc=True,
                )
            )

            data.index.name = "timestamp"

            result = data[
                ["open", "high", "low", "close", "volume", "close_time"]
            ].copy()

            if len(result) < 30:
                raise MarketDataError(
                    f"Insufficient closed candles for {symbol} {timeframe}: "
                    f"{len(result)}"
                )

            if result.isnull().any().any():
                raise MarketDataError(
                    f"Market data contains missing values for {symbol}"
                )

            return result

        except MarketDataError:
            raise
        except (ValueError, TypeError, KeyError) as exc:
            raise MarketDataError(
                f"Invalid Binance kline data for {symbol} {timeframe}: {exc}"
            ) from exc
