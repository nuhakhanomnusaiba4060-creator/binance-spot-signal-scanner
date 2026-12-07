
"""Integration tests for the main Binance Spot Scanner orchestration."""

from __future__ import annotations

import logging
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


class MainIntegrationTests(unittest.TestCase):

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "signals.db"

        self.settings = SimpleNamespace(
            database_path=self.database_path,
            log_level="INFO",
            binance_base_url="https://data-api.binance.vision",
            request_timeout_seconds=10,
            max_retries=3,
            kline_limit=100,
            ema_fast_period=9,
            ema_slow_period=21,
            rsi_period=14,
            atr_period=14,
            stop_loss_atr_multiplier=1.5,
            take_profit_atr_multiplier=2.0,
            cooldown_hours=24,
            scan_interval_seconds=60,
            timeframes=("5m", "15m", "1h"),
            telegram_bot_token="test-token",
            telegram_chat_id="test-chat",
            telegram_enabled=True,
        )

        self.signal = SimpleNamespace(
            symbol="BTCUSDT",
            timeframe="5m",
            side="BUY",
            entry_price=50000.0,
            atr=100.0,
        )

        self.risk = SimpleNamespace(
            entry_price=50000.0,
            stop_loss=49850.0,
            take_profit=50200.0,
            risk_reward_ratio=1.333333,
        )

        self.candles = SimpleNamespace(
            empty=False,
            index=[
                datetime(2026, 1, 1, tzinfo=timezone.utc)
            ],
        )

        self.database = Mock()
        self.database.is_in_cooldown.return_value = False

        self.market_data = Mock()
        self.market_data.get_ohlcv.return_value = self.candles

        self.signal_engine = Mock()
        self.signal_engine.detect_signal.return_value = self.signal

        self.risk_manager = Mock()
        self.risk_manager.calculate.return_value = self.risk

        self.telegram = Mock()
        self.telegram.send_signal.return_value = True

        self.client = Mock()

        self.patches = [
            patch("main.get_settings", return_value=self.settings),
            patch(
                "main.setup_logger",
                return_value=Mock(spec=logging.Logger),
            ),
            patch("main.BinanceClient", return_value=self.client),
            patch(
                "main.MarketDataProvider",
                return_value=self.market_data,
            ),
            patch(
                "main.SignalEngine",
                return_value=self.signal_engine,
            ),
            patch(
                "main.RiskManager",
                return_value=self.risk_manager,
            ),
            patch(
                "main.SignalDatabase",
                return_value=self.database,
            ),
            patch(
                "main.TelegramBot",
                return_value=self.telegram,
            ),
            patch(
                "main.calculate_indicators",
                side_effect=lambda data, **kwargs: data,
            ),
        ]

        for item in self.patches:
            item.start()

        from main import BinanceSpotScanner

        self.scanner = BinanceSpotScanner()

    def tearDown(self) -> None:
        self.scanner.close()

        for item in reversed(self.patches):
            item.stop()

        self.temp_dir.cleanup()

    def test_successful_alert_saves_signal(self) -> None:
        result = self.scanner._analyze_market("BTCUSDT", "5m")

        self.assertEqual(result, "signal")
        self.telegram.send_signal.assert_called_once()
        self.database.save_signal.assert_called_once()

    def test_failed_alert_does_not_save_signal(self) -> None:
        self.telegram.send_signal.return_value = False

        result = self.scanner._analyze_market("BTCUSDT", "5m")

        self.assertEqual(result, "alert_failed")
        self.database.save_signal.assert_not_called()

    def test_alert_exception_does_not_save_signal(self) -> None:
        self.telegram.send_signal.side_effect = RuntimeError(
            "Telegram unavailable"
        )

        result = self.scanner._analyze_market("BTCUSDT", "5m")

        self.assertEqual(result, "alert_failed")
        self.database.save_signal.assert_not_called()

    def test_disabled_telegram_does_not_save_signal(self) -> None:
        self.settings.telegram_enabled = False

        result = self.scanner._analyze_market("BTCUSDT", "5m")

        self.assertEqual(result, "telegram_disabled")
        self.telegram.send_signal.assert_not_called()
        self.database.save_signal.assert_not_called()

    def test_cooldown_prevents_signal_processing(self) -> None:
        self.database.is_in_cooldown.return_value = True

        result = self.scanner._analyze_market("BTCUSDT", "5m")

        self.assertEqual(result, "cooldown")
        self.market_data.get_ohlcv.assert_not_called()
        self.telegram.send_signal.assert_not_called()
        self.database.save_signal.assert_not_called()


if __name__ == "__main__":
    unittest.main()
