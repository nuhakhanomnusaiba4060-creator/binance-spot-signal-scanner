
"""Opt-in live smoke tests for Binance Spot API and Telegram."""

from __future__ import annotations

import os
import unittest

from binance_client import BinanceClient
from config import DEFAULT_BINANCE_BASE_URL
from telegram_bot import TelegramBot


RUN_LIVE_API_TESTS = os.getenv("RUN_LIVE_API_TESTS") == "1"
SEND_TELEGRAM_TEST = os.getenv("SEND_TELEGRAM_SMOKE_TEST") == "1"


@unittest.skipUnless(
    RUN_LIVE_API_TESTS,
    "Set RUN_LIVE_API_TESTS=1 to enable live Binance API tests",
)
class BinanceLiveSmokeTests(unittest.TestCase):

    def setUp(self) -> None:
        self.client = BinanceClient(
            base_url=DEFAULT_BINANCE_BASE_URL,
            timeout=10,
            max_retries=2,
        )

    def tearDown(self) -> None:
        self.client.close()

    def test_binance_returns_spot_exchange_information(self) -> None:
        result = self.client.get_exchange_info()

        self.assertIsInstance(result, dict)
        self.assertIn("symbols", result)
        self.assertTrue(result["symbols"])

    def test_binance_returns_btcusdt_klines(self) -> None:
        result = self.client.get_klines(
            symbol="BTCUSDT",
            interval="5m",
            limit=5,
        )

        self.assertIsInstance(result, list)
        self.assertGreaterEqual(len(result), 1)

        for candle in result:
            self.assertGreaterEqual(len(candle), 6)
            self.assertGreater(float(candle[2]), 0)
            self.assertGreater(float(candle[3]), 0)
            self.assertGreater(float(candle[4]), 0)


@unittest.skipUnless(
    SEND_TELEGRAM_TEST,
    "Set SEND_TELEGRAM_SMOKE_TEST=1 to enable Telegram delivery test",
)
class TelegramLiveSmokeTests(unittest.TestCase):

    def test_telegram_delivery(self) -> None:
        token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()

        self.assertTrue(token, "TELEGRAM_BOT_TOKEN is missing")
        self.assertTrue(chat_id, "TELEGRAM_CHAT_ID is missing")

        bot = TelegramBot(
            bot_token=token,
            chat_id=chat_id,
            timeout=10,
        )

        try:
            result = bot.send_message(
                "Binance Spot Scanner: Telegram smoke test successful."
            )
            self.assertTrue(
                result,
                "Telegram did not confirm successful message delivery",
            )
        finally:
            bot.close()


if __name__ == "__main__":
    unittest.main()
