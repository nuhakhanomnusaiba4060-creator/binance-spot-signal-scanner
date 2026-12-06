
"""Main entry point for the Binance Spot Signal Scanner."""

from __future__ import annotations

import logging
import signal
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv

from binance_client import BinanceClient
from config import get_settings
from indicators import calculate_indicators
from logger import setup_logger
from market_data import MarketDataProvider
from risk_manager import RiskManager
from signal_database import SignalDatabase
from signal_engine import SignalEngine
from telegram_bot import TelegramBot


@dataclass
class ScannerStats:
    symbols_scanned: int = 0
    markets_analyzed: int = 0
    signals_detected: int = 0
    signals_sent: int = 0
    signals_skipped: int = 0
    errors: int = 0


class BinanceSpotScanner:
    """Coordinates market data, indicators, signals, risk and alerts."""

    def __init__(self) -> None:
        load_dotenv()

        self.settings = get_settings()

        self.logger = setup_logger(
            name="binance_spot_scanner",
            level=self.settings.log_level,
            log_file="scanner.log",
        )

        # Create the configured database directory if necessary.
        database_path = Path(self.settings.database_path)
        if str(database_path) != ":memory:":
            database_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

        self.client = BinanceClient(
            base_url=self.settings.binance_base_url,
            timeout=self.settings.request_timeout_seconds,
            max_retries=self.settings.max_retries,
        )

        self.market_data = MarketDataProvider(
            client=self.client,
            candle_limit=self.settings.kline_limit,
        )

        self.signal_engine = SignalEngine(
            rsi_threshold=50.0,
        )

        self.risk_manager = RiskManager(
            stop_loss_multiplier=self.settings.stop_loss_atr_multiplier,
            take_profit_multiplier=self.settings.take_profit_atr_multiplier,
        )

        self.database = SignalDatabase(
            database_path=str(self.settings.database_path),
            cooldown_hours=self.settings.cooldown_hours,
        )

        self.telegram = TelegramBot(
            bot_token=self.settings.telegram_bot_token,
            chat_id=self.settings.telegram_chat_id,
            timeout=self.settings.request_timeout_seconds,
        )

        self.running = True

    def stop(self, signum=None, frame=None) -> None:
        """Request a graceful shutdown."""

        self.logger.info("Shutdown requested.")
        self.running = False

    def _analyze_market(
        self,
        symbol: str,
        timeframe: str,
        stats: ScannerStats,
    ) -> None:
        """Analyze one symbol and timeframe."""

        try:
            if self.database.is_in_cooldown(symbol, timeframe):
                stats.signals_skipped += 1
                return

            data = self.market_data.get_ohlcv(
                symbol=symbol,
                timeframe=timeframe,
            )

            data = calculate_indicators(
                data=data,
                ema_fast=self.settings.ema_fast_period,
                ema_slow=self.settings.ema_slow_period,
                rsi_period=self.settings.rsi_period,
                atr_period=self.settings.atr_period,
            )

            stats.markets_analyzed += 1

            signal_result = self.signal_engine.detect_signal(
                data=data,
                symbol=symbol,
                timeframe=timeframe,
            )

            if signal_result is None:
                return

            stats.signals_detected += 1

            risk = self.risk_manager.calculate(
                entry_price=signal_result.entry_price,
                atr=signal_result.atr,
                side=signal_result.side,
            )

            # Use the candle's UTC timestamp for database compatibility.
            signal_time = data.index[-1].to_pydatetime()

            if signal_time.tzinfo is None:
                signal_time = signal_time.replace(
                    tzinfo=timezone.utc
                )

            stored_signal = SimpleNamespace(
                symbol=signal_result.symbol,
                timeframe=signal_result.timeframe,
                side=signal_result.side,
                entry_price=risk.entry_price,
                stop_loss=risk.stop_loss,
                take_profit=risk.take_profit,
                atr=signal_result.atr,
                timestamp=signal_time.isoformat(),
            )

            # Save the detected signal before sending the notification.
            self.database.save_signal(stored_signal)

            sent = self.telegram.send_signal(
                signal=signal_result,
                risk=risk,
            )

            if sent:
                stats.signals_sent += 1
                self.logger.info(
                    "Signal sent: %s %s %s",
                    symbol,
                    timeframe,
                    signal_result.side,
                )
            else:
                self.logger.warning(
                    "Signal detected but Telegram is disabled: %s %s",
                    symbol,
                    timeframe,
                )

        except Exception:
            stats.errors += 1
            self.logger.exception(
                "Market analysis failed: %s %s",
                symbol,
                timeframe,
            )

    def scan_once(self) -> ScannerStats:
        """Run one complete scan across available USDT pairs."""

        stats = ScannerStats()

        self.logger.info("Starting market scan.")

        try:
            symbols = self.client.get_usdt_symbols()

            if not symbols:
                self.logger.warning("No USDT trading pairs found.")
                return stats

            stats.symbols_scanned = len(symbols)

            self.logger.info(
                "Found %d USDT trading pairs.",
                len(symbols),
            )

            for symbol in symbols:
                if not self.running:
                    break

                for timeframe in self.settings.timeframes:
                    if not self.running:
                        break

                    self._analyze_market(
                        symbol=symbol,
                        timeframe=timeframe,
                        stats=stats,
                    )

        except Exception:
            stats.errors += 1
            self.logger.exception("Market scan failed.")

        self.logger.info(
            "Scan complete | Symbols: %d | Markets: %d | "
            "Detected: %d | Sent: %d | Skipped: %d | Errors: %d",
            stats.symbols_scanned,
            stats.markets_analyzed,
            stats.signals_detected,
            stats.signals_sent,
            stats.signals_skipped,
            stats.errors,
        )

        return stats

    def run_forever(self) -> None:
        """Run repeated scans until shutdown is requested."""

        self.logger.info("Binance Spot Signal Scanner started.")

        if not self.telegram.enabled:
            self.logger.warning(
                "Telegram credentials are missing. "
                "Signals will be detected but alerts cannot be sent."
            )

        while self.running:
            scan_started = time.monotonic()

            self.scan_once()

            if not self.running:
                break

            elapsed = time.monotonic() - scan_started
            remaining = max(
                0,
                self.settings.scan_interval_seconds - elapsed,
            )

            self.logger.info(
                "Next scan in %.1f seconds.",
                remaining,
            )

            # Sleep in short intervals so shutdown remains responsive.
            deadline = time.monotonic() + remaining

            while self.running and time.monotonic() < deadline:
                time.sleep(min(1.0, deadline - time.monotonic()))

        self.close()

    def close(self) -> None:
        """Release all resources."""

        self.logger.info("Closing scanner resources.")

        try:
            self.telegram.close()
        except Exception:
            self.logger.exception("Telegram shutdown failed.")

        try:
            self.client.close()
        except Exception:
            self.logger.exception("Binance client shutdown failed.")

        self.database.close()

        self.logger.info("Scanner stopped.")


def main() -> None:
    scanner = BinanceSpotScanner()

    signal.signal(signal.SIGINT, scanner.stop)
    signal.signal(signal.SIGTERM, scanner.stop)

    try:
        scanner.run_forever()
    except Exception:
        logging.getLogger("binance_spot_scanner").exception(
            "Fatal scanner error."
        )
        scanner.close()
        raise


if __name__ == "__main__":
    main()
