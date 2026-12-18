"""Tests for Binance Top 300 Spot USDT symbol selection."""

from __future__ import annotations

import unittest
from unittest.mock import Mock

from binance_client import BinanceClient


class BinanceTop300SelectionTests(unittest.TestCase):

    def setUp(self) -> None:
        self.client = BinanceClient(
            timeout=1,
            max_retries=0,
        )

        self.client._request = Mock(
            side_effect=self.fake_api_response
        )

        self.exchange_info = {
            "symbols": []
        }
        self.tickers = []

    def tearDown(self) -> None:
        self.client.close()

    def fake_api_response(self, endpoint, params=None):
        if endpoint == "/api/v3/exchangeInfo":
            return self.exchange_info

        if endpoint == "/api/v3/ticker/24hr":
            return self.tickers

        raise AssertionError(f"Unexpected endpoint: {endpoint}")

    def add_pair(
        self,
        symbol: str,
        base_asset: str,
        quote_volume: float,
    ) -> None:
        self.exchange_info["symbols"].append({
            "symbol": symbol,
            "baseAsset": base_asset,
            "quoteAsset": "USDT",
            "status": "TRADING",
            "isSpotTradingAllowed": True,
        })

        self.tickers.append({
            "symbol": symbol,
            "quoteVolume": str(quote_volume),
        })

    def test_returns_top_300_by_quote_volume(self) -> None:
        for number in range(305):
            self.add_pair(
                symbol=f"COIN{number}USDT",
                base_asset=f"COIN{number}",
                quote_volume=1000000 - number,
            )

        result = self.client.get_usdt_symbols()

        self.assertEqual(len(result), 300)
        self.assertEqual(result[0], "COIN0USDT")
        self.assertEqual(result[-1], "COIN299USDT")
        self.assertNotIn("COIN300USDT", result)

    def test_excludes_known_non_crypto_assets(self) -> None:
        self.add_pair("GSBUSDT", "GSB", 9000000)
        self.add_pair("ASMLBUSDT", "ASMLB", 8000000)
        self.add_pair("USDCUSDT", "USDC", 7000000)
        self.add_pair("BTCUSDT", "BTC", 6000000)
        self.add_pair("ETHUSDT", "ETH", 5000000)

        result = self.client.get_usdt_symbols()

        self.assertEqual(result, ["BTCUSDT", "ETHUSDT"])
        self.assertNotIn("GSBUSDT", result)
        self.assertNotIn("ASMLBUSDT", result)
        self.assertNotIn("USDCUSDT", result)

    def test_excludes_inactive_and_non_spot_pairs(self) -> None:
        self.exchange_info["symbols"] = [
            {
                "symbol": "BTCUSDT",
                "baseAsset": "BTC",
                "quoteAsset": "USDT",
                "status": "TRADING",
                "isSpotTradingAllowed": True,
            },
            {
                "symbol": "OLDUSDT",
                "baseAsset": "OLD",
                "quoteAsset": "USDT",
                "status": "BREAK",
                "isSpotTradingAllowed": True,
            },
            {
                "symbol": "MARGINUSDT",
                "baseAsset": "MARGIN",
                "quoteAsset": "USDT",
                "status": "TRADING",
                "isSpotTradingAllowed": False,
            },
        ]

        self.tickers = [
            {"symbol": "BTCUSDT", "quoteVolume": "100000"},
            {"symbol": "OLDUSDT", "quoteVolume": "900000"},
            {"symbol": "MARGINUSDT", "quoteVolume": "800000"},
        ]

        result = self.client.get_usdt_symbols()

        self.assertEqual(result, ["BTCUSDT"])

    def test_caches_symbol_list(self) -> None:
        self.add_pair("BTCUSDT", "BTC", 1000000)

        first = self.client.get_usdt_symbols()
        second = self.client.get_usdt_symbols()

        self.assertEqual(first, second)
        self.assertEqual(
            self.client._request.call_count,
            2,
        )

    def test_invalid_limit_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.client.get_usdt_symbols(limit=0)

        with self.assertRaises(ValueError):
            self.client.get_usdt_symbols(limit=1001)

    def test_invalid_volume_is_ignored(self) -> None:
        self.add_pair("BTCUSDT", "BTC", 1000000)

        self.add_pair("BADUSDT", "BAD", float("nan"))
        self.tickers[-1]["quoteVolume"] = "nan"

        self.add_pair("ZEROUSDT", "ZERO", 0)

        result = self.client.get_usdt_symbols()

        self.assertEqual(result, ["BTCUSDT"])

    def test_does_not_exclude_legitimate_symbols_ending_in_up(self) -> None:
        self.add_pair("PUMPUSDT", "PUMP", 9000000)
        self.add_pair("BTCUSDT", "BTC", 8000000)

        result = self.client.get_usdt_symbols()

        self.assertIn("PUMPUSDT", result)
        self.assertIn("BTCUSDT", result)

    def test_excludes_known_leveraged_tokens(self) -> None:
        self.add_pair("BTCUPUSDT", "BTCUP", 9000000)
        self.add_pair("BTCDOWNUSDT", "BTCDOWN", 8000000)
        self.add_pair("ETHBULLUSDT", "ETHBULL", 7000000)
        self.add_pair("ETHBEARUSDT", "ETHBEAR", 6000000)
        self.add_pair("BTCUSDT", "BTC", 5000000)

        result = self.client.get_usdt_symbols()

        self.assertEqual(result, ["BTCUSDT"])


if __name__ == "__main__":
    unittest.main()
