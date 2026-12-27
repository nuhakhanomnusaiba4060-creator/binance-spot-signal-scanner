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
            take_profit_atr_multiplier=2.25,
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
            score=8.7,
            entry_quality_score=8.1,
            relative_volume=1.4,
            setup_type="EMA_PULLBACK",
        )

        # Gross T1 R:R = (50,225 - 50,000) / (50,000 - 49,850) = 1.5.
        self.risk = SimpleNamespace(
            entry_price=50000.0,
            stop_loss=49850.0,
            take_profit=50225.0,
            t1=50225.0,
            t2=50300.0,
            t3=50400.0,
            atr=100.0,
            risk_reward_ratio=1.5,
        )

        self.candle_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.candles = SimpleNamespace(
            empty=False,
            index=[self.candle_time],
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
        self.telegram.enabled = True
        self.telegram.send_signal.return_value = True

        self.client = Mock()
        self.client.get_ticker_price.return_value = 50000.0

        self.profitability = SimpleNamespace(
            qualifies=True,
            rejection_reason="QUALIFIED",
            net_profit_usdt=1.05,
            net_roi_percent=10.5,
            estimated_stop_loss_usdt=0.45,
            net_reward_risk_ratio=2.33,
        )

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
            patch(
                "main.evaluate_candidate_profitability",
                return_value=self.profitability,
            ),
        ]

        for item in self.patches:
            item.start()

        from main import BinanceSpotScanner

        self.scanner = BinanceSpotScanner()

    def tearDown(self) -> None:
        try:
            self.scanner.close()
        finally:
            for item in reversed(self.patches):
                item.stop()
            self.temp_dir.cleanup()

    def test_successful_alert_saves_signal_and_checks_live_price_once(self) -> None:
        result = self.scanner._analyze_market("BTCUSDT", "5m")

        self.assertEqual(result, "signal")
        self.client.get_ticker_price.assert_called_once_with("BTCUSDT")
        self.signal_engine.detect_signal.assert_called_once()

        call_kwargs = self.signal_engine.detect_signal.call_args.kwargs
        self.assertEqual(call_kwargs["current_price"], 50000.0)

        self.telegram.send_signal.assert_called_once_with(
            self.signal,
            self.risk,
        )
        self.database.save_signal.assert_called_once()

        saved_record = self.database.save_signal.call_args.args[0]
        self.assertEqual(saved_record.side, "BUY")
        self.assertEqual(saved_record.symbol, "BTCUSDT")
        self.assertEqual(saved_record.timestamp, self.candle_time)
        self.assertEqual(saved_record.t1, 50225.0)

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

    def test_profitability_rejection_does_not_send_or_save(self) -> None:
        self.profitability.qualifies = False
        self.profitability.rejection_reason = "NET_PROFIT_BELOW_MINIMUM"

        result = self.scanner._analyze_market("BTCUSDT", "5m")

        self.assertEqual(result, "profitability_rejected")
        self.telegram.send_signal.assert_not_called()
        self.database.save_signal.assert_not_called()

    def test_database_failure_after_confirmed_alert_is_not_retried(self) -> None:
        self.database.save_signal.side_effect = RuntimeError("database offline")

        result = self.scanner._analyze_market("BTCUSDT", "5m")

        self.assertEqual(result, "signal_unrecorded")
        self.telegram.send_signal.assert_called_once()
        self.database.save_signal.assert_called_once()

    def test_disabled_telegram_does_not_send_or_save(self) -> None:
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
        self.client.get_ticker_price.assert_not_called()
        self.signal_engine.detect_signal.assert_not_called()
        self.telegram.send_signal.assert_not_called()
        self.database.save_signal.assert_not_called()

    def test_missing_live_price_rejects_entry(self) -> None:
        self.client.get_ticker_price.side_effect = RuntimeError(
            "Binance ticker unavailable"
        )

        result = self.scanner._analyze_market("BTCUSDT", "5m")

        self.assertEqual(result, "stale_entry")
        self.signal_engine.detect_signal.assert_not_called()
        self.telegram.send_signal.assert_not_called()
        self.database.save_signal.assert_not_called()


if __name__ == "__main__":
    unittest.main()
