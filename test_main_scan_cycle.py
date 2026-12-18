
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
        self.scanner.telegram = Mock()
        self.scanner.telegram.enabled = True
        self.scanner.database = Mock()

        self.scanner._stop_requested = False
        self.scanner._closed = False
        self.scanner._collecting_candidates = False
        self.scanner._candidate_results = []
        self.scanner._watchlist_results = []
        self.scanner._enriched_cache = {}

        self.scanner.client.get_usdt_symbols.return_value = [
            f"COIN{i}USDT" for i in range(1, 301)
        ]

        self.scanner.client.get_24h_tickers.return_value = [
            {
                "symbol": f"COIN{i}USDT",
                "quoteVolume": "10000000",
                "count": 10000,
                "bidPrice": "1.000",
                "askPrice": "1.001",
            }
            for i in range(1, 301)
        ]

        self.scanner._select_top100_symbols = Mock(
            return_value=[
                f"COIN{i}USDT" for i in range(1, 101)
            ]
        )

        self.scanner._select_top50_symbols = Mock(
            return_value=[
                f"COIN{i}USDT" for i in range(1, 51)
            ]
        )

        self.scanner._analyze_market = Mock(
            return_value="no_signal"
        )

        self.scanner._telegram_is_enabled = Mock(
            return_value=True
        )

        self.scanner._send_scan_report = Mock(
            return_value=True
        )

        self.scanner._deliver_candidate = Mock(
            return_value="signal"
        )

    def test_top300_top100_top50_screening(self) -> None:
        stats = self.scanner.scan_once()

        self.assertEqual(stats["symbols"], 300)
        self.assertEqual(stats["top100"], 100)
        self.assertEqual(stats["top50"], 50)

        self.scanner.client.get_usdt_symbols.assert_called_once_with(
            limit=300,
            refresh=True,
        )

        self.scanner._select_top100_symbols.assert_called_once()
        self.scanner._select_top50_symbols.assert_called_once()

        self.assertEqual(stats["pairs_checked"], 150)

    def test_all_selected_symbols_and_timeframes_are_checked(self) -> None:
        stats = self.scanner.scan_once()

        self.assertEqual(stats["symbols"], 300)
        self.assertEqual(stats["top50"], 50)
        self.assertEqual(stats["pairs_checked"], 150)

        self.assertEqual(
            self.scanner._analyze_market.call_count,
            150,
        )

        self.assertEqual(stats["signals"], 0)

    def test_signal_statistics_are_correct(self) -> None:
        outcomes = [
            "candidate",
            "no_signal",
            "cooldown",
            "candidate",
            "no_data",
        ] + ["no_signal"] * 145

        self.scanner._analyze_market.side_effect = outcomes

        self.scanner._candidate_results = []

        stats = self.scanner.scan_once()

        self.assertEqual(stats["pairs_checked"], 150)
        self.assertEqual(stats["cooldown"], 1)
        self.assertEqual(stats["no_data"], 1)
        self.assertEqual(stats["errors"], 0)

    def test_one_pair_error_does_not_stop_other_pairs(self) -> None:
        outcomes = [
            RuntimeError("temporary failure"),
            "no_signal",
            "no_signal",
            "no_signal",
            "no_signal",
        ] + ["no_signal"] * 145

        self.scanner._analyze_market.side_effect = outcomes

        stats = self.scanner.scan_once()

        self.assertEqual(stats["errors"], 1)
        self.assertEqual(stats["pairs_checked"], 150)
        self.assertEqual(
            self.scanner._analyze_market.call_count,
            150,
        )

    def test_empty_top300_returns_zero_stats(self) -> None:
        self.scanner.client.get_usdt_symbols.return_value = []

        stats = self.scanner.scan_once()

        self.assertEqual(stats["symbols"], 0)
        self.assertEqual(stats["top100"], 0)
        self.assertEqual(stats["top50"], 0)
        self.assertEqual(stats["pairs_checked"], 0)
        self.assertEqual(stats["signals"], 0)

        self.scanner._analyze_market.assert_not_called()
        self.scanner._select_top100_symbols.assert_not_called()

    def test_empty_top100_stops_screening(self) -> None:
        self.scanner._select_top100_symbols.return_value = []

        stats = self.scanner.scan_once()

        self.assertEqual(stats["symbols"], 300)
        self.assertEqual(stats["top100"], 0)
        self.assertEqual(stats["top50"], 0)
        self.assertEqual(stats["pairs_checked"], 0)

        self.scanner._select_top50_symbols.assert_not_called()
        self.scanner._analyze_market.assert_not_called()

    def test_empty_top50_stops_analysis(self) -> None:
        self.scanner._select_top50_symbols.return_value = []

        stats = self.scanner.scan_once()

        self.assertEqual(stats["top50"], 0)
        self.assertEqual(stats["pairs_checked"], 0)

        self.scanner._analyze_market.assert_not_called()

    def test_stop_request_stops_scanning(self) -> None:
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

    def test_duplicate_symbols_are_not_scanned_twice(self) -> None:
        self.scanner._select_top50_symbols.return_value = [
            "BTCUSDT",
            "BTCUSDT",
            "ETHUSDT",
        ]

        stats = self.scanner.scan_once()

        self.assertEqual(stats["pairs_checked"], 9)

        checked_symbols = [
            call.args[0]
            for call in self.scanner._analyze_market.call_args_list
        ]

        self.assertEqual(
            checked_symbols.count("BTCUSDT"),
            3,
        )

        self.assertEqual(
            checked_symbols.count("ETHUSDT"),
            3,
        )

    def test_scan_report_is_attempted_after_scan(self) -> None:
        self.scanner.scan_once()

        self.scanner._send_scan_report.assert_called_once()

    def test_maximum_five_unique_buy_alerts(self) -> None:
        candidates = []

        for i in range(1, 9):
            signal = SimpleNamespace(
                symbol=f"COIN{i}USDT",
                timeframe="1h",
                score=9.0 - (i * 0.1),
                entry_quality_score=8.0,
                relative_volume=1.5,
            )

            candidates.append({
                "signal": signal,
                "risk": SimpleNamespace(),
                "record": SimpleNamespace(),
            })

        self.scanner._candidate_results = candidates

        self.scanner._analyze_market.side_effect = (
            lambda *args, **kwargs: "no_signal"
        )

        stats = self.scanner.scan_once()

        self.assertEqual(stats["candidates"], 8)
        self.assertEqual(stats["signals"], 5)
        self.assertEqual(
            self.scanner._deliver_candidate.call_count,
            5,
        )

    def test_duplicate_candidate_alerts_are_removed(self) -> None:
        candidates = [
            {
                "signal": SimpleNamespace(
                    symbol="BTCUSDT",
                    timeframe="5m",
                    score=8.0,
                    entry_quality_score=7.0,
                    relative_volume=1.0,
                ),
                "risk": SimpleNamespace(),
                "record": SimpleNamespace(),
            },
            {
                "signal": SimpleNamespace(
                    symbol="BTCUSDT",
                    timeframe="1h",
                    score=9.0,
                    entry_quality_score=8.0,
                    relative_volume=2.0,
                ),
                "risk": SimpleNamespace(),
                "record": SimpleNamespace(),
            },
        ]

        self.scanner._candidate_results = candidates

        stats = self.scanner.scan_once()

        self.assertEqual(stats["candidates"], 1)
        self.assertEqual(stats["signals"], 1)
        self.scanner._deliver_candidate.assert_called_once()

        selected = self.scanner._deliver_candidate.call_args.args[0]

        self.assertEqual(
            selected["signal"].timeframe,
            "1h",
        )


if __name__ == "__main__":
    unittest.main()
