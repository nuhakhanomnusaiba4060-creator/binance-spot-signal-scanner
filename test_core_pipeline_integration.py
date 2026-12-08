
"""Real component integration tests for the scanner core pipeline."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from indicators import calculate_indicators
from risk_manager import RiskManager
from signal_database import SignalDatabase
from signal_engine import SignalEngine


class CorePipelineIntegrationTests(unittest.TestCase):

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "signals.db"

        # Construct a real price sequence that produces:
        # - A bullish EMA 9/21 crossover.
        # - RSI above 50.
        # - Sufficient EMA momentum for a score >= 7.
        # - Relative volume of approximately 2.0.
        base_prices = (
            [100.0] * 40
            + list(np.linspace(99.9, 99.0, 10))
        )

        recovery_prices = [
            99.2,
            99.4,
            99.6,
            99.8,
            100.0,
            102.5,
        ]

        closes = base_prices + recovery_prices

        volumes = (
            [1000.0] * (len(closes) - 1)
            + [2000.0]
        )

        self.market_data = pd.DataFrame(
            {
                "open": [price - 0.2 for price in closes],
                "high": [price + 1.0 for price in closes],
                "low": [price - 1.0 for price in closes],
                "close": closes,
                "volume": volumes,
            },
            index=pd.date_range(
                "2026-01-01",
                periods=len(closes),
                freq="5min",
                tz="UTC",
            ),
        )

        self.database = SignalDatabase(
            database_path=str(self.database_path),
            cooldown_hours=24,
        )

    def tearDown(self) -> None:
        self.database.close()
        self.temp_dir.cleanup()

    def _make_record(self, timeframe: str = "5m"):
        return SimpleNamespace(
            symbol="BTCUSDT",
            timeframe=timeframe,
            side="BUY",
            entry_price=100.2,
            stop_loss=98.7,
            take_profit=102.2,
            atr=1.0,
            timestamp=datetime.now(timezone.utc),
        )

    def test_real_indicator_to_signal_pipeline(self) -> None:
        enriched = calculate_indicators(
            data=self.market_data,
            ema_fast=9,
            ema_slow=21,
            rsi_period=14,
            atr_period=14,
        )

        required_columns = {
            "ema_9",
            "ema_21",
            "rsi_14",
            "atr_14",
            "relative_volume",
        }

        self.assertTrue(
            required_columns.issubset(enriched.columns)
        )

        self.assertFalse(
            enriched[list(required_columns)]
            .iloc[-1]
            .isna()
            .any()
        )

        engine = SignalEngine(rsi_threshold=50.0)

        detected = engine.detect_signal(
            data=enriched,
            symbol="BTCUSDT",
            timeframe="5m",
        )

        self.assertIsNotNone(
            detected,
            "Expected a BUY signal from the bullish crossover fixture.",
        )

        self.assertEqual(detected.symbol, "BTCUSDT")
        self.assertEqual(detected.timeframe, "5m")
        self.assertEqual(detected.side, "BUY")
        self.assertGreater(detected.atr, 0)
        self.assertGreaterEqual(detected.score, 7.0)

        risk_manager = RiskManager(
            stop_loss_multiplier=1.5,
            take_profit_multiplier=2.0,
        )

        risk = risk_manager.calculate(
            entry_price=detected.entry_price,
            atr=detected.atr,
            side="BUY",
        )

        self.assertLess(
            risk.stop_loss,
            risk.entry_price,
        )

        self.assertGreater(
            risk.take_profit,
            risk.entry_price,
        )

        self.assertAlmostEqual(
            risk.risk_reward_ratio,
            2.0 / 1.5,
            places=5,
        )

    def test_real_signal_can_be_saved_and_cooldown_applied(self) -> None:
        record = self._make_record()

        self.assertFalse(
            self.database.is_in_cooldown("BTCUSDT", "5m")
        )

        self.database.save_signal(record)

        self.assertTrue(
            self.database.is_in_cooldown("BTCUSDT", "5m")
        )

        recent = self.database.get_recent_signals(limit=10)
        self.assertEqual(len(recent), 1)

    def test_cooldown_is_separate_for_each_timeframe(self) -> None:
        self.database.save_signal(
            self._make_record("5m")
        )

        self.assertTrue(
            self.database.is_in_cooldown("BTCUSDT", "5m")
        )

        self.assertFalse(
            self.database.is_in_cooldown("BTCUSDT", "15m")
        )


if __name__ == "__main__":
    unittest.main()
