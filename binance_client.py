
"""Binance public Spot API client."""

from __future__ import annotations

import time
import requests

from typing import Any
from urllib.parse import urlparse


class BinanceAPIError(Exception):
    """Raised when Binance API requests fail."""


class BinanceClient:
    """Read-only Binance Spot market data client."""

    def __init__(
        self,
        base_url: str = "https://api.binance.com",
        timeout: float = 10.0,
        max_retries: int = 3,
    ) -> None:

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
            "User-Agent": "Binance-Spot-Signal-Scanner/1.0"
        })

    def _request(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
    ) -> Any:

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

                if response.status_code >= 500:
                    response.raise_for_status()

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

    def get_exchange_info(self) -> dict:
        """Get Binance Spot exchange information."""

        result = self._request("/api/v3/exchangeInfo")

        if not isinstance(result, dict):
            raise BinanceAPIError("Invalid exchange information.")

        return result

    def get_usdt_symbols(self) -> list[str]:
        """Return active Spot USDT trading pairs."""

        info = self.get_exchange_info()
        symbols = []

        for item in info.get("symbols", []):
            if (
                item.get("status") == "TRADING"
                and item.get("quoteAsset") == "USDT"
                and item.get("isSpotTradingAllowed") is True
            ):
                symbol = item.get("symbol")

                if isinstance(symbol, str):
                    symbols.append(symbol)

        return sorted(set(symbols))

    def get_klines(
        self,
        symbol: str,
        interval: str,
        limit: int = 100,
    ) -> list:

        allowed_intervals = {"5m", "15m", "1h"}

        if interval not in allowed_intervals:
            raise ValueError("Unsupported timeframe.")

        if not symbol.endswith("USDT"):
            raise ValueError("Only USDT pairs are supported.")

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

    def get_ticker_prices(self) -> dict[str, float]:
        """Get current prices for all available symbols."""

        result = self._request("/api/v3/ticker/price")

        if not isinstance(result, list):
            raise BinanceAPIError("Invalid ticker response.")

        prices = {}

        for item in result:
            try:
                prices[item["symbol"]] = float(item["price"])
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
