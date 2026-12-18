
"""Fetch and prepare validated closed-candle OHLCV market data."""

from __future__ import annotations

import math

import pandas as pd

from binance_client import BinanceClient


class MarketDataError(Exception):
    """Raised when market data is missing or invalid."""


class MarketDataProvider:
    """Converts Binance klines into clean, validated closed-candle DataFrames."""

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

    NUMERIC_COLUMNS = [
        "open",
        "high",
        "low",
        "close",
        "volume",
    ]

    def __init__(
        self,
        client: BinanceClient,
        candle_limit: int = 100,
    ) -> None:
        if not isinstance(candle_limit, int) or isinstance(candle_limit, bool):
            raise ValueError("candle_limit must be an integer")

        if candle_limit < 30 or candle_limit > 1000:
            raise ValueError("candle_limit must be between 30 and 1000")

        self.client = client
        self.candle_limit = candle_limit

    @staticmethod
    def _validate_candles(data: pd.DataFrame, symbol: str) -> None:
        """Reject invalid prices, volumes, timestamps and candle ranges."""

        checked_columns = [
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
        ]

        for column in checked_columns:
            values = data[column].tolist()

            if not all(
                math.isfinite(float(value))
                for value in values
            ):
                raise MarketDataError(
                    f"Non-finite {column} values received for {symbol}"
                )

        prices = data[["open", "high", "low", "close"]]

        if (prices <= 0).any().any():
            raise MarketDataError(
                f"Non-positive price received for {symbol}"
            )

        if (data["volume"] < 0).any():
            raise MarketDataError(
                f"Negative volume received for {symbol}"
            )

        invalid_ranges = (
            (data["high"] < data["low"])
            | (data["high"] < data["open"])
            | (data["high"] < data["close"])
            | (data["low"] > data["open"])
            | (data["low"] > data["close"])
        )

        if invalid_ranges.any():
            raise MarketDataError(
                f"Invalid OHLC candle range received for {symbol}"
            )

        if (data["close_time"] <= data["open_time"]).any():
            raise MarketDataError(
                f"Invalid candle timestamps received for {symbol}"
            )

        if data["open_time"].duplicated().any():
            raise MarketDataError(
                f"Duplicate candle timestamps received for {symbol}"
            )

        if not data["open_time"].is_monotonic_increasing:
            raise MarketDataError(
                f"Unsorted candle timestamps received for {symbol}"
            )

    def _get_server_time_ms(self) -> int:
        """Get Binance server time to avoid local clock drift."""

        try:
            if hasattr(self.client, "get_server_time"):
                response = self.client.get_server_time()
            elif hasattr(self.client, "get_time"):
                response = self.client.get_time()
            else:
                raise MarketDataError(
                    "Binance client does not expose a server-time method"
                )

            if isinstance(response, dict):
                server_time = response.get("serverTime")
                if server_time is None:
                    server_time = response.get("server_time")
            else:
                server_time = response

            server_time = int(server_time)

            if server_time <= 0:
                raise ValueError("Invalid Binance server timestamp")

            return server_time

        except MarketDataError:
            raise

        except Exception as exc:
            raise MarketDataError(
                f"Failed to obtain Binance server time: {exc}"
            ) from exc

    def get_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        limit: int | None = None,
    ) -> pd.DataFrame:
        """Return validated OHLCV data containing only fully closed candles."""

        symbol = symbol.strip().upper()

        if not symbol or not symbol.endswith("USDT"):
            raise ValueError("Only USDT trading pairs are supported")

        if timeframe not in self.ALLOWED_TIMEFRAMES:
            raise ValueError(f"Unsupported timeframe: {timeframe}")

        requested_limit = (
            self.candle_limit if limit is None else limit
        )

        if (
            not isinstance(requested_limit, int)
            or isinstance(requested_limit, bool)
            or requested_limit < 30
            or requested_limit > 1000
        ):
            raise ValueError(
                "limit must be an integer between 30 and 1000"
            )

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

        # Fail closed: if Binance server time is unavailable,
        # do not guess candle closure using the local system clock.
        server_time_ms = self._get_server_time_ms()

        try:
            data = pd.DataFrame(
                raw_klines,
                columns=self.COLUMNS,
            )

            for column in self.NUMERIC_COLUMNS:
                data[column] = pd.to_numeric(
                    data[column],
                    errors="raise",
                )

            for column in ("open_time", "close_time"):
                data[column] = pd.to_numeric(
                    data[column],
                    errors="raise",
                )

            # Binance close_time is the final millisecond of a candle.
            # A candle is closed only when its close_time is strictly
            # earlier than Binance server time.
            data = data[
                data["close_time"] < server_time_ms
            ].copy()

            if data.empty:
                raise MarketDataError(
                    f"No closed candles available for {symbol} {timeframe}"
                )

            data = data.sort_values("open_time")

            data = data.drop_duplicates(
                subset=["open_time"],
                keep="last",
            )

            data = data.tail(requested_limit).copy()

            self._validate_candles(data, symbol)

            if len(data) < 30:
                raise MarketDataError(
                    f"Insufficient closed candles for {symbol} {timeframe}: "
                    f"{len(data)}"
                )

            timestamps = pd.to_datetime(
                data["open_time"].to_numpy(),
                unit="ms",
                utc=True,
            )

            data.index = timestamps
            data.index.name = "timestamp"

            result = data[
                [
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "close_time",
                ]
            ].copy()

            if result.isnull().any().any():
                raise MarketDataError(
                    f"Market data contains missing values for {symbol}"
                )

            return result

        except MarketDataError:
            raise

        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            raise MarketDataError(
                f"Invalid Binance kline data for {symbol} {timeframe}: {exc}"
            ) from exc
