
"""Binance public Spot API client with Top USDT volume selection."""

from __future__ import annotations

import math
import os
import time
from typing import Any
from urllib.parse import urlparse

import requests


class BinanceAPIError(Exception):
    """Raised when Binance API requests fail."""


class BinanceClient:
    """Read-only Binance Spot market data client."""

    TOP_SYMBOL_LIMIT = 300
    SYMBOL_CACHE_SECONDS = 3600

    EXCLUDED_BASE_ASSETS = {
        # Tokenized stock / security products
        "GSB",
        "ASMLB",
        "SHAZB",
        "SQQQB",

        # TradFi / ETF-linked assets
        "SQQQ",
        "TQQQ",
        "MVLL",

        # Explicit leveraged-token exclusions
        "BTCUP",
        "BTCDOWN",
        "ETHBULL",
        "ETHBEAR",

        # Stablecoins and fiat-pegged assets
        "USDT",
        "USDC",
        "BUSD",
        "TUSD",
        "FDUSD",
        "USDP",
        "DAI",
        "UST",
        "USTC",
        "USDE",
        "USDS",
        "PYUSD",
        "EURC",
        "EURI",
        "AEUR",
        "USDD",
        "FRAX",
        "LUSD",
        "GUSD",
        "SUSD",
        "USDJ",
        "USD1",
        "U",
        "RLUSD",
        "XUSD",
        "BFUSD",

        # Fiat currencies and gold-backed tokens
        "EUR",
        "GBP",
        "XAUT",
        "PAXG",

        # Stock-linked tokens
        "NVDAB",
        "SNDKB",
        "SOXLB",
    }

    EXCLUDED_SYMBOLS = {
        "GSBUSDT",
        "ASMLBUSDT",
        "SHAZBUSDT",
        "SQQQUSDT",
        "TQQQUSDT",
        "MVLLUSDT",
        "BTCUPUSDT",
        "BTCDOWNUSDT",
        "ETHBULLUSDT",
        "ETHBEARUSDT",
    }

    def __init__( self, base_url: str = "https://data-api.binance.vision", timeout: float = 10.0, max_retries: int = 3, ) -> None:
        parsed = urlparse(base_url)

        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("A valid HTTPS Binance URL is required.")

        if timeout <= 0:
            raise ValueError("Timeout must be positive.")

        if not 0 <= max_retries <= 10:
            raise ValueError("Invalid retry count.")

        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries

        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Binance-Spot-Signal-Scanner/1.1"
        })

        self._symbol_cache: list[str] = []
        self._symbol_cache_time = 0.0

        self._excluded_assets = set(self.EXCLUDED_BASE_ASSETS)
        self._excluded_symbols = set(self.EXCLUDED_SYMBOLS)

        # Optional additional exclusions, comma-separated.
        extra_assets = os.getenv("EXCLUDED_BASE_ASSETS", "")
        for asset in extra_assets.split(","):
            asset = asset.strip().upper()
            if asset:
                self._excluded_assets.add(asset)

        extra_symbols = os.getenv("EXCLUDED_SYMBOLS", "")
        for symbol in extra_symbols.split(","):
            symbol = symbol.strip().upper()
            if symbol:
                self._excluded_symbols.add(symbol)

    def _request( self, endpoint: str, params: dict[str, Any] | None = None, ) -> Any:
        """Send a public Binance API request with retry handling."""

        url = f"{self.base_url}{endpoint}"

        for attempt in range(self.max_retries + 1):
            try:
                response = self.session.get(
                    url,
                    params=params,
                    timeout=self.timeout,
                )

                if response.status_code in (418, 429):
                    raise BinanceAPIError(
                        f"Binance rate limit: HTTP {response.status_code}"
                    )

                response.raise_for_status()
                return response.json()

            except BinanceAPIError:
                raise

            except requests.RequestException as exc:
                if attempt >= self.max_retries:
                    raise BinanceAPIError(
                        f"Binance connection failed: {exc}"
                    ) from exc

                time.sleep(min(2 ** attempt, 8))

        raise BinanceAPIError("Binance request failed.")

    def get_server_time(self) -> int:
        """Get Binance server time in milliseconds."""

        result = self._request("/api/v3/time")

        if not isinstance(result, dict):
            raise BinanceAPIError("Invalid server time response.")

        try:
            server_time = int(result["serverTime"])
        except (KeyError, TypeError, ValueError) as exc:
            raise BinanceAPIError(
                "Invalid Binance server time."
            ) from exc

        if server_time <= 0:
            raise BinanceAPIError("Invalid Binance server time.")

        return server_time

    def get_exchange_info(self) -> dict:
        """Get Binance Spot exchange information."""

        result = self._request("/api/v3/exchangeInfo")

        if not isinstance(result, dict):
            raise BinanceAPIError("Invalid exchange information.")

        return result

    def get_24h_tickers(self) -> list[dict[str, Any]]:
        """Get 24-hour ticker statistics for Binance symbols."""

        result = self._request("/api/v3/ticker/24hr")

        if not isinstance(result, list):
            raise BinanceAPIError("Invalid 24-hour ticker response.")

        return result

    def _is_excluded_asset(self, base_asset: str) -> bool:
        """Reject explicitly excluded base assets only."""

        asset = base_asset.strip().upper()

        if not asset:
            return True

        return asset in self._excluded_assets

    def _is_excluded_symbol(self, symbol: str) -> bool:
        """Reject explicitly excluded symbols and base assets."""

        normalized = symbol.strip().upper()

        if not normalized or normalized in self._excluded_symbols:
            return True

        if normalized.endswith("USDT"):
            base_asset = normalized[:-4]
            return self._is_excluded_asset(base_asset)

        return False

    def get_usdt_symbols( self, limit: int = TOP_SYMBOL_LIMIT, refresh: bool = False, ) -> list[str]:
        """Return highest-volume eligible Binance Spot USDT pairs. Ranking uses 24-hour quoteVolume in USDT. The result is cached for one hour and capped at TOP_SYMBOL_LIMIT symbols. """

        if not 1 <= limit <= 1000:
            raise ValueError("Symbol limit must be between 1 and 1000.")

        now = time.monotonic()

        if (
            not refresh
            and self._symbol_cache
            and now - self._symbol_cache_time < self.SYMBOL_CACHE_SECONDS
        ):
            return self._symbol_cache[:limit]

        info = self.get_exchange_info()
        tickers = self.get_24h_tickers()

        exchange_symbols = info.get("symbols")

        if not isinstance(exchange_symbols, list):
            raise BinanceAPIError(
                "Invalid symbols field in exchange information."
            )

        ticker_volume: dict[str, float] = {}

        for ticker in tickers:
            if not isinstance(ticker, dict):
                continue

            symbol = ticker.get("symbol")

            try:
                quote_volume = float(ticker.get("quoteVolume"))
            except (TypeError, ValueError):
                continue

            if (
                isinstance(symbol, str)
                and math.isfinite(quote_volume)
                and quote_volume > 0
            ):
                ticker_volume[symbol.strip().upper()] = quote_volume

        eligible: list[tuple[str, float]] = []

        for item in exchange_symbols:
            if not isinstance(item, dict):
                continue

            if (
                item.get("status") != "TRADING"
                or item.get("quoteAsset") != "USDT"
                or item.get("isSpotTradingAllowed") is not True
            ):
                continue

            symbol = item.get("symbol")
            base_asset = item.get("baseAsset")

            if not isinstance(symbol, str) or not isinstance(base_asset, str):
                continue

            normalized_symbol = symbol.strip().upper()
            normalized_base = base_asset.strip().upper()

            if (
                self._is_excluded_asset(normalized_base)
                or self._is_excluded_symbol(normalized_symbol)
            ):
                continue

            quote_volume = ticker_volume.get(normalized_symbol)

            if quote_volume is None:
                continue

            eligible.append((normalized_symbol, quote_volume))

        eligible.sort(key=lambda item: (-item[1], item[0]))

        selected = [
            symbol
            for symbol, _ in eligible[:self.TOP_SYMBOL_LIMIT]
        ]

        self._symbol_cache = selected
        self._symbol_cache_time = time.monotonic()

        return selected[:limit]

    def get_klines( self, symbol: str, interval: str, limit: int = 100, ) -> list:
        """Get klines for an eligible Binance Spot USDT pair."""

        allowed_intervals = {"5m", "15m", "1h"}
        symbol = str(symbol).strip().upper()

        if interval not in allowed_intervals:
            raise ValueError("Unsupported timeframe.")

        if not symbol.endswith("USDT"):
            raise ValueError("Only USDT pairs are supported.")

        if self._is_excluded_symbol(symbol):
            raise ValueError(
                "Excluded or non-crypto symbols are not supported."
            )

        if not 1 <= limit <= 1000:
            raise ValueError("Kline limit must be between 1 and 1000.")

        result = self._request(
            "/api/v3/klines",
            {
                "symbol": symbol,
                "interval": interval,
                "limit": limit,
            },
        )

        if not isinstance(result, list):
            raise BinanceAPIError("Invalid kline response.")

        return result

    def get_ticker_price(self, symbol: str) -> float:
        """Get latest public Spot price for one eligible symbol."""

        symbol = str(symbol).strip().upper()

        if not symbol.endswith("USDT"):
            raise ValueError("Only USDT pairs are supported.")

        if self._is_excluded_symbol(symbol):
            raise ValueError(
                "Excluded or non-crypto symbols are not supported."
            )

        result = self._request(
            "/api/v3/ticker/price",
            {"symbol": symbol},
        )

        if not isinstance(result, dict) or result.get("symbol") != symbol:
            raise BinanceAPIError("Invalid ticker price response.")

        try:
            price = float(result["price"])
        except (KeyError, TypeError, ValueError) as exc:
            raise BinanceAPIError(
                "Invalid ticker price value."
            ) from exc

        if not math.isfinite(price) or price <= 0:
            raise BinanceAPIError(
                "Ticker price must be positive and finite."
            )

        return price

    def get_ticker_prices(self) -> dict[str, float]:
        """Get current public Spot prices for eligible USDT symbols."""

        result = self._request("/api/v3/ticker/price")

        if not isinstance(result, list):
            raise BinanceAPIError("Invalid ticker response.")

        prices: dict[str, float] = {}

        for item in result:
            try:
                symbol = str(item["symbol"]).strip().upper()
                price = float(item["price"])

                if (
                    symbol.endswith("USDT")
                    and not self._is_excluded_symbol(symbol)
                    and math.isfinite(price)
                    and price > 0
                ):
                    prices[symbol] = price

            except (KeyError, TypeError, ValueError):
                continue

        return prices

    def close(self) -> None:
        """Close HTTP session."""

        self.session.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
