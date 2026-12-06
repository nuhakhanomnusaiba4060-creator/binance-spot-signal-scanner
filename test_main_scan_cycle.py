
"""Tests for the Binance Spot Scanner scan cycle."""

from __future__ import annotations

import logging
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from main import BinanceSpotScanner


class ScanCycleTests(unittest.TestCase):

    def setUp(self) -> None:
        self.scanner = BinanceSpotScanner.__new__(BinanceSpotScanner)

        self.scanner.settings = SimpleNamespace(
            timeframes=("5m", "15m", "1h"),
        )
        self.scanner.client = Mock()
        self.scanner.logger = Mock(spec=logging.Logger)
        self.scanner._stop_requested = False
        self.scanner._closed = False

        self.scanner.client.get_usdt_symbols.return_value = [
            "BTCUSDT",
            "ETHUSDT",
        ]

    def test_all_symbols_and_timeframes_are_checked(self) -> None:
        self.scanner._analyze_market = Mock(
            return_value="no_signal"
        )

        stats = self.scanner.scan_once()

        self.assertEqual(stats["symbols"], 2)
        self.assertEqual(stats["pairs_checked"], 6)
        self.assertEqual(stats["signals"], 0)
        self.assertEqual(
            self.scanner._analyze_market.call_count,
            6,
        )

    def test_signal_count_is_correct(self) -> None:
        self.scanner._analyze_market = Mock(
            side_effect=[
                "signal",
                "no_signal",
                "cooldown",
                "signal",
                "no_data",
                "no_signal",
            ]
        )

        stats = self.scanner.scan_once()

        self.assertEqual(stats["signals"], 2)
        self.assertEqual(stats["cooldown"], 1)
        self.assertEqual(stats["no_data"], 1)
        self.assertEqual(stats["errors"], 0)

    def test_one_pair_error_does_not_stop_other_pairs(self) -> None:
        self.scanner._analyze_market = Mock(
            side_effect=[
                RuntimeError("temporary failure"),
                "signal",
                "no_signal",
                "no_signal",
                "signal",
                "no_signal",
            ]
        )

        stats = self.scanner.scan_once()

        self.assertEqual(stats["errors"], 1)
        self.assertEqual(stats["signals"], 2)
        self.assertEqual(stats["pairs_checked"], 6)

    def test_empty_symbol_list_returns_zero_stats(self) -> None:
        self.scanner.client.get_usdt_symbols.return_value = []
        self.scanner._analyze_market = Mock()

        stats = self.scanner.scan_once()

        self.assertEqual(stats["symbols"], 0)
        self.assertEqual(stats["pairs_checked"], 0)
        self.assertEqual(stats["signals"], 0)
        self.scanner._analyze_market.assert_not_called()

    def test_stop_request_stops_scanning(self) -> None:
        self.scanner._analyze_market = Mock(
            side_effect=["no_signal"]
        )

        def request_stop(*args, **kwargs):
            self.scanner._stop_requested = True
            return "no_signal"

        self.scanner._analyze_market.side_effect = request_stop

        stats = self.scanner.scan_once()

        self.assertEqual(stats["pairs_checked"], 1)
        self.assertEqual(
            self.scanner._analyze_market.call_count,
            1,
        )


if __name__ == "__main__":
    unittest.main()
