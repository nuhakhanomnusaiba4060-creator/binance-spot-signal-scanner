
"""Lifecycle and graceful shutdown tests for the main scanner."""

from __future__ import annotations

import logging
import unittest
from unittest.mock import Mock

from main import BinanceSpotScanner


class MainLifecycleTests(unittest.TestCase):

    def setUp(self) -> None:
        self.scanner = BinanceSpotScanner.__new__(
            BinanceSpotScanner
        )

        self.scanner._closed = False
        self.scanner._stop_requested = False
        self.scanner.logger = Mock(spec=logging.Logger)

        self.scanner.telegram = Mock()
        self.scanner.client = Mock()
        self.scanner.database = Mock()

    def test_close_releases_all_resources(self) -> None:
        self.scanner.close()

        self.scanner.telegram.close.assert_called_once()
        self.scanner.client.close.assert_called_once()
        self.scanner.database.close.assert_called_once()
        self.assertTrue(self.scanner._closed)

    def test_repeated_close_does_not_close_resources_again(self) -> None:
        self.scanner.close()
        self.scanner.close()

        self.scanner.telegram.close.assert_called_once()
        self.scanner.client.close.assert_called_once()
        self.scanner.database.close.assert_called_once()

    def test_one_close_failure_does_not_block_other_resources(self) -> None:
        self.scanner.telegram.close.side_effect = RuntimeError(
            "Telegram close failed"
        )

        self.scanner.close()

        self.scanner.telegram.close.assert_called_once()
        self.scanner.client.close.assert_called_once()
        self.scanner.database.close.assert_called_once()
        self.scanner.logger.exception.assert_called_once()
        self.assertTrue(self.scanner._closed)

    def test_stop_request_sets_stop_flag(self) -> None:
        self.scanner.request_stop()

        self.assertTrue(self.scanner._stop_requested)
        self.scanner.logger.info.assert_called_once_with(
            "Stop requested"
        )


if __name__ == "__main__":
    unittest.main()
