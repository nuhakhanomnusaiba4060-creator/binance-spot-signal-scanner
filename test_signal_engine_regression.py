
"""Regression tests for the scanner's EMA/RSI signal rules."""

from __future__ import annotations

import unittest

import pandas as pd

from signal_engine import SignalEngine


class SignalEngineRegressionTests(unittest.TestCase):

    def setUp(self) -> None:
        self.engine = SignalEngine(rsi_threshold=50.0)

    @staticmethod
    def make_data(
        previous_fast: float = 99.0,
        previous_slow: float = 100.0,
        current_fast: float = 101.0,
        current_slow: float = 100.0,
        previous_close: float = 100.0,
        current_close: float = 102.0,
        current_rsi: float = 60.0,
    ) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "close": [previous_close, current_close],
                "ema_9": [previous_fast, current_fast],
                "ema_21": [previous_slow, current_slow],
                "rsi_14": [50.0, current_rsi],
                "atr_14": [2.0, 2.0],
            }
        )

    def detect(self, data: pd.DataFrame):
        return self.engine.detect_signal(
            data=data,
            symbol="BTCUSDT",
            timeframe="5m",
        )

    def test_valid_bullish_crossover_generates_buy(self) -> None:
        result = self.detect(self.make_data())

        self.assertIsNotNone(result)
        self.assertEqual(result.side, "BUY")

    def test_valid_bearish_crossover_generates_sell(self) -> None:
        data = self.make_data(
            previous_fast=101.0,
            previous_slow=100.0,
            current_fast=99.0,
            current_slow=100.0,
            previous_close=100.0,
            current_close=98.0,
            current_rsi=40.0,
        )

        result = self.detect(data)

        self.assertIsNotNone(result)
        self.assertEqual(result.side, "SELL")

    def test_no_crossover_does_not_generate_signal(self) -> None:
        data = self.make_data(
            previous_fast=101.0,
            previous_slow=100.0,
            current_fast=102.0,
            current_slow=100.0,
        )

        self.assertIsNone(self.detect(data))

    def test_buy_is_rejected_when_rsi_is_not_above_50(self) -> None:
        data = self.make_data(current_rsi=50.0)

        self.assertIsNone(self.detect(data))

    def test_sell_is_rejected_when_rsi_is_not_below_50(self) -> None:
        data = self.make_data(
            previous_fast=101.0,
            previous_slow=100.0,
            current_fast=99.0,
            current_slow=100.0,
            current_close=98.0,
            current_rsi=50.0,
        )

        self.assertIsNone(self.detect(data))

    def test_buy_is_rejected_when_close_is_below_slow_ema(self) -> None:
        data = self.make_data(current_close=99.0)

        self.assertIsNone(self.detect(data))

    def test_sell_is_rejected_when_close_is_above_slow_ema(self) -> None:
        data = self.make_data(
            previous_fast=101.0,
            previous_slow=100.0,
            current_fast=99.0,
            current_slow=100.0,
            current_close=101.0,
            current_rsi=40.0,
        )

        self.assertIsNone(self.detect(data))

    def test_insufficient_rows_do_not_generate_signal(self) -> None:
        data = self.make_data().iloc[:1]

        self.assertIsNone(self.detect(data))


if __name__ == "__main__":
    unittest.main()
