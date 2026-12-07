
"""Main application entry point for Binance Spot Signal Scanner.

Version: 1.1.0

Features:
- Binance Spot USDT BUY-only scanning.
- Original EMA/RSI entry rules preserved.
- Candidate ranking before Telegram delivery.
- Maximum four BUY alerts per scan.
- ATR-based SL, T1, T2 and T3.
- Database cooldown starts only after confirmed Telegram delivery.
- Backward-compatible direct _analyze_market() behavior.
- No automatic order execution.
"""

from __future__ import annotations

import os
import signal as system_signal
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from dotenv import load_dotenv

from binance_client import BinanceClient
from config import ConfigError, get_settings
from indicators import calculate_indicators
from logger import setup_logger
from market_data import MarketDataProvider
from risk_manager import RiskManager
from signal_database import SignalDatabase
from signal_engine import SignalEngine
from telegram_bot import TelegramBot


MAX_SIGNALS_PER_SCAN = 4
MINIMUM_RANKING_SCORE = 7.0


class BinanceSpotScanner:
    """Coordinate market data, BUY detection, ranking and Telegram alerts."""

    def __init__(self) -> None:
        load_dotenv()
        self.settings = get_settings()

        runtime_validator = getattr(
            self.settings,
            "validate_runtime",
            None,
        )

        if callable(runtime_validator):
            runtime_validator()

        token = getattr(
            self.settings,
            "telegram_bot_token",
            None,
        )
        chat_id = getattr(
            self.settings,
            "telegram_chat_id",
            None,
        )

        if not token or not chat_id:
            raise ConfigError(
                "Telegram is mandatory. Set both "
                "TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID."
            )

        self.logger = setup_logger(
            name="binance_spot_scanner",
            level=self.settings.log_level,
        )

        database_path = Path(self.settings.database_path)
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
            t2_multiplier=getattr(
                self.settings,
                "t2_atr_multiplier",
                3.0,
            ),
            t3_multiplier=getattr(
                self.settings,
                "t3_atr_multiplier",
                4.0,
            ),
        )

        self.database = SignalDatabase(
            database_path=str(database_path),
            cooldown_hours=self.settings.cooldown_hours,
        )

        self.telegram = TelegramBot(
            bot_token=token,
            chat_id=chat_id,
            timeout=self.settings.request_timeout_seconds,
        )

        self._stop_requested = False
        self._closed = False

        self._collecting_candidates = False
        self._candidate_results: list[dict[str, Any]] = []

    def _telegram_is_enabled(self) -> bool:
        telegram = getattr(self, "telegram", None)

        return bool(
            getattr(
                getattr(self, "settings", None),
                "telegram_bot_token",
                None,
            )
            and getattr(
                getattr(self, "settings", None),
                "telegram_chat_id",
                None,
            )
            and getattr(telegram, "enabled", False)
        )

    @staticmethod
    def _database_signal(
        signal: Any,
        risk: Any,
        candle_time: Any,
    ) -> SimpleNamespace:
        """Build the backward-compatible database signal record."""

        timestamp = candle_time

        if hasattr(timestamp, "to_pydatetime"):
            timestamp = timestamp.to_pydatetime()

        return SimpleNamespace(
            symbol=signal.symbol,
            timeframe=signal.timeframe,
            side="BUY",
            entry_price=float(risk.entry_price),
            stop_loss=float(risk.stop_loss),
            take_profit=float(risk.take_profit),
            atr=float(signal.atr),
            timestamp=timestamp,
        )

    def _deliver_candidate(
        self,
        candidate: dict[str, Any],
    ) -> str:
        """Send one approved BUY signal and save it after confirmation."""

        detected = candidate["signal"]
        risk = candidate["risk"]
        record = candidate["record"]

        if detected.side != "BUY":
            return "not_buy"

        if not self._telegram_is_enabled():
            self.logger.error(
                "Telegram is disabled; signal delivery blocked."
            )
            return "telegram_disabled"

        try:
            sent = self.telegram.send_signal(
                detected,
                risk,
            )

            if sent is not True:
                self.logger.error(
                    "Telegram did not confirm delivery for %s %s",
                    detected.symbol,
                    detected.timeframe,
                )
                return "alert_failed"

            # Cooldown starts only after confirmed Telegram delivery.
            self.database.save_signal(record)

            self.logger.info(
                "BUY signal sent: %s %s score=%.2f "
                "entry=%.8f stop=%.8f T1=%.8f",
                detected.symbol,
                detected.timeframe,
                float(getattr(detected, "score", 0.0)),
                risk.entry_price,
                risk.stop_loss,
                risk.take_profit,
            )

            return "signal"

        except Exception:
            self.logger.exception(
                "Signal delivery/save failed for %s %s",
                detected.symbol,
                detected.timeframe,
            )
            return "alert_failed"

    def _analyze_market(
        self,
        symbol: str,
        timeframe: str,
    ) -> str:
        """Analyze one symbol/timeframe and return a status string."""

        if self.database.is_in_cooldown(
            symbol,
            timeframe,
        ):
            return "cooldown"

        candles = self.market_data.get_ohlcv(
            symbol=symbol,
            timeframe=timeframe,
            limit=self.settings.kline_limit,
        )

        if candles is None or candles.empty:
            return "no_data"

        enriched = calculate_indicators(
            data=candles,
            ema_fast=self.settings.ema_fast_period,
            ema_slow=self.settings.ema_slow_period,
            rsi_period=self.settings.rsi_period,
            atr_period=self.settings.atr_period,
        )

        detected = self.signal_engine.detect_signal(
            data=enriched,
            symbol=symbol,
            timeframe=timeframe,
        )

        if detected is None:
            return "no_signal"

        # BUY-only enforcement at the application boundary.
        if detected.side != "BUY":
            return "not_buy"

        # Real SignalEngine signals contain a score.
        # Missing score is tolerated for backward-compatible test mocks.
        detected_score = getattr(
            detected,
            "score",
            None,
        )

        if detected_score is not None:
            if float(detected_score) < MINIMUM_RANKING_SCORE:
                return "below_score"

        risk = self.risk_manager.calculate(
            entry_price=detected.entry_price,
            atr=detected.atr,
            side="BUY",
        )

        record = self._database_signal(
            signal=detected,
            risk=risk,
            candle_time=enriched.index[-1],
        )

        candidate = {
            "signal": detected,
            "risk": risk,
            "record": record,
        }

        # During a scan cycle, collect candidates first.
        if getattr(
            self,
            "_collecting_candidates",
            False,
        ):
            self._candidate_results.append(candidate)
            return "candidate"

        # Preserve direct-call behavior for integration tests
        # and callers that invoke _analyze_market() independently.
        return self._deliver_candidate(candidate)

    @staticmethod
    def _candidate_sort_key(
        candidate: dict[str, Any],
    ) -> tuple[float, float]:
        signal = candidate["signal"]

        return (
            float(getattr(signal, "score", 0.0)),
            float(getattr(signal, "relative_volume", 0.0)),
        )

    def scan_once(self) -> dict[str, int]:
        """Run one complete scan and deliver the highest-ranked signals."""

        stats = {
            "symbols": 0,
            "pairs_checked": 0,
            "candidates": 0,
            "signals": 0,
            "cooldown": 0,
            "below_score": 0,
            "no_data": 0,
            "errors": 0,
        }

        if not self._telegram_is_enabled():
            self.logger.error(
                "Telegram is disabled; signal processing blocked."
            )
            return stats

        symbols = self.client.get_usdt_symbols()

        if not symbols:
            self.logger.warning(
                "Binance returned no eligible USDT spot symbols."
            )
            return stats

        stats["symbols"] = len(symbols)

        self._candidate_results = []
        self._collecting_candidates = True

        try:
            for symbol in symbols:
                if self._stop_requested:
                    break

                for timeframe in self.settings.timeframes:
                    if self._stop_requested:
                        break

                    stats["pairs_checked"] += 1

                    try:
                        outcome = self._analyze_market(
                            symbol,
                            timeframe,
                        )

                        if outcome == "cooldown":
                            stats["cooldown"] += 1

                        elif outcome == "below_score":
                            stats["below_score"] += 1

                        elif outcome == "no_data":
                            stats["no_data"] += 1

                        # "signal" is retained for compatibility
                        # with scan-cycle tests using mocked methods.
                        elif outcome == "signal":
                            stats["signals"] += 1

                    except Exception:
                        stats["errors"] += 1
                        self.logger.exception(
                            "Analysis failed for %s %s",
                            symbol,
                            timeframe,
                        )

        finally:
            self._collecting_candidates = False

        candidates = list(self._candidate_results)

        candidates.sort(
            key=self._candidate_sort_key,
            reverse=True,
        )

        stats["candidates"] = len(candidates)

        selected = candidates[:MAX_SIGNALS_PER_SCAN]

        for candidate in selected:
            if self._stop_requested:
                break

            result = self._deliver_candidate(candidate)

            if result == "signal":
                stats["signals"] += 1

            elif result == "alert_failed":
                stats["errors"] += 1

        self.logger.info(
            "Scan complete: symbols=%d checked=%d candidates=%d "
            "sent=%d cooldown=%d below_score=%d no_data=%d errors=%d",
            stats["symbols"],
            stats["pairs_checked"],
            stats["candidates"],
            stats["signals"],
            stats["cooldown"],
            stats["below_score"],
            stats["no_data"],
            stats["errors"],
        )

        return stats

    def request_stop(self, *_: Any) -> None:
        self._stop_requested = True
        self.logger.info("Stop requested")

    def run_forever(self) -> None:
        self.logger.info(
            "Binance Spot BUY Scanner started; timeframes=%s",
            ",".join(self.settings.timeframes),
        )

        while not self._stop_requested:
            started = time.monotonic()

            try:
                self.scan_once()

            except Exception:
                self.logger.exception(
                    "Unexpected scan-cycle failure"
                )

            elapsed = time.monotonic() - started

            wait_seconds = max(
                0.0,
                float(self.settings.scan_interval_seconds) - elapsed,
            )

            if not self._stop_requested and wait_seconds:
                self.logger.info(
                    "Next scan in %.1f seconds",
                    wait_seconds,
                )

                deadline = time.monotonic() + wait_seconds

                while (
                    not self._stop_requested
                    and time.monotonic() < deadline
                ):
                    time.sleep(
                        min(
                            1.0,
                            deadline - time.monotonic(),
                        )
                    )

    def close(self) -> None:
        if self._closed:
            return

        self._closed = True

        for resource_name, resource in (
            ("telegram", getattr(self, "telegram", None)),
            ("binance client", getattr(self, "client", None)),
            ("database", getattr(self, "database", None)),
        ):
            if resource is None:
                continue

            try:
                close = getattr(
                    resource,
                    "close",
                    None,
                )

                if callable(close):
                    close()

            except Exception:
                self.logger.exception(
                    "Failed to close %s",
                    resource_name,
                )

        self.logger.info(
            "Binance Spot Scanner stopped"
        )


def main() -> None:
    scanner = BinanceSpotScanner()

    for stop_signal in (
        system_signal.SIGINT,
        system_signal.SIGTERM,
    ):
        try:
            system_signal.signal(
                stop_signal,
                scanner.request_stop,
            )

        except (ValueError, OSError):
            pass

    try:
        # GitHub Actions can set SCAN_ONCE=1
        # for one scan per scheduled run.
        if os.getenv("SCAN_ONCE", "").strip() == "1":
            scanner.scan_once()
        else:
            scanner.run_forever()

    except KeyboardInterrupt:
        scanner.request_stop()

    finally:
        scanner.close()


if __name__ == "__main__":
    main()
