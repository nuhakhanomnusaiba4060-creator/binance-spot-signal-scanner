
"""Main application entry point for Binance Spot Signal Scanner."""

from __future__ import annotations

import math
import os
import signal as system_signal
import time
from datetime import datetime, timezone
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


class BinanceSpotScanner:
    """Coordinate market data, BUY signal detection and ranked alerts."""

    MAX_SIGNALS_PER_SCAN = 4

    def __init__(self) -> None:
        load_dotenv()
        self.settings = get_settings()

        runtime_validator = getattr(
            self.settings, "validate_runtime", None
        )
        if callable(runtime_validator):
            runtime_validator()

        if not self._settings_have_telegram_credentials():
            raise ConfigError(
                "Telegram is mandatory. Set both "
                "TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID."
            )

        self.logger = setup_logger(
            name="binance_spot_scanner",
            level=self.settings.log_level,
        )

        database_path = Path(self.settings.database_path)
        database_path.parent.mkdir(parents=True, exist_ok=True)

        self.client = BinanceClient(
            base_url=self.settings.binance_base_url,
            timeout=self.settings.request_timeout_seconds,
            max_retries=self.settings.max_retries,
        )

        self.market_data = MarketDataProvider(
            client=self.client,
            candle_limit=self.settings.kline_limit,
        )

        self.signal_engine = SignalEngine(rsi_threshold=50.0)

        self.risk_manager = RiskManager(
            stop_loss_multiplier=self.settings.stop_loss_atr_multiplier,
            take_profit_multiplier=self.settings.take_profit_atr_multiplier,
        )

        self.database = SignalDatabase(
            database_path=str(database_path),
            cooldown_hours=self.settings.cooldown_hours,
        )

        self.telegram = TelegramBot(
            bot_token=self.settings.telegram_bot_token,
            chat_id=self.settings.telegram_chat_id,
            timeout=self.settings.request_timeout_seconds,
        )

        self._stop_requested = False
        self._closed = False
        self._collecting_scan = False
        self._scan_candidates: list[dict[str, Any]] = []

    def _settings_have_telegram_credentials(self) -> bool:
        token = getattr(self.settings, "telegram_bot_token", None)
        chat_id = getattr(self.settings, "telegram_chat_id", None)
        enabled = getattr(self.settings, "telegram_enabled", None)

        if enabled is not None and not bool(enabled):
            return False

        return bool(
            token and str(token).strip()
            and chat_id and str(chat_id).strip()
        )

    def _telegram_is_enabled(self) -> bool:
        return self._settings_have_telegram_credentials()

    @staticmethod
    def _normalize_timestamp(value: Any) -> str:
        """Normalize supported timestamps to ISO-8601 UTC strings."""

        if value is None:
            raise ValueError("Signal timestamp is missing")

        if hasattr(value, "to_pydatetime"):
            value = value.to_pydatetime()

        if isinstance(value, datetime):
            result = value
        else:
            text = str(value).strip()
            if not text:
                raise ValueError("Signal timestamp is empty")

            numeric: float | None
            try:
                numeric = float(text)
            except (TypeError, ValueError):
                numeric = None

            if numeric is not None:
                if not math.isfinite(numeric):
                    raise ValueError("Signal timestamp is not finite")

                # Binance timestamps are normally milliseconds.
                if abs(numeric) >= 100_000_000_000:
                    numeric /= 1000.0

                result = datetime.fromtimestamp(
                    numeric,
                    tz=timezone.utc,
                )
            else:
                normalized_text = text.replace("Z", "+00:00")
                result = datetime.fromisoformat(normalized_text)

        if result.tzinfo is None:
            result = result.replace(tzinfo=timezone.utc)

        return result.astimezone(timezone.utc).isoformat()

    @classmethod
    def _database_signal(
        cls,
        signal: Any,
        risk: Any,
        candle_time: Any,
    ) -> SimpleNamespace:
        """Create a database record with a normalized UTC timestamp."""

        timestamp = getattr(signal, "timestamp", None)
        if timestamp is None:
            timestamp = candle_time

        normalized_timestamp = cls._normalize_timestamp(timestamp)

        return SimpleNamespace(
            symbol=signal.symbol,
            timeframe=signal.timeframe,
            side="BUY",
            entry_price=float(risk.entry_price),
            stop_loss=float(risk.stop_loss),
            take_profit=float(risk.take_profit),
            atr=float(signal.atr),
            timestamp=normalized_timestamp,
        )

    @staticmethod
    def _numeric_rank_value(signal: Any, attribute: str) -> float:
        """Return a finite ranking value; missing values rank last."""

        value = getattr(signal, attribute, None)
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return float("-inf")

        return numeric if math.isfinite(numeric) else float("-inf")

    @staticmethod
    def _candidate_key(
        candidate: dict[str, Any],
    ) -> tuple[str, str, str]:
        signal = candidate["signal"]
        return (
            str(signal.symbol),
            str(signal.timeframe),
            str(getattr(signal, "timestamp", "")),
        )

    def _deliver_candidate(self, candidate: dict[str, Any]) -> str:
        """Deliver one candidate and save only after confirmed delivery."""

        detected = candidate["signal"]
        risk = candidate["risk"]
        record = candidate["record"]

        if self.database.is_in_cooldown(
            detected.symbol, detected.timeframe
        ):
            return "cooldown"

        try:
            sent = self.telegram.send_signal(detected, risk)
        except Exception:
            self.logger.exception(
                "Telegram delivery failed for %s %s",
                detected.symbol,
                detected.timeframe,
            )
            return "alert_failed"

        if sent is not True:
            self.logger.error(
                "Telegram did not confirm delivery for %s %s",
                detected.symbol,
                detected.timeframe,
            )
            return "alert_failed"

        try:
            self.database.save_signal(record)
        except Exception:
            self.logger.exception(
                "Signal delivered but database save failed: %s %s",
                detected.symbol,
                detected.timeframe,
            )
            # Telegram delivery succeeded, but persistence failed.
            return "persistence_failed"

        self.logger.info(
            "BUY signal sent: %s %s entry=%.8f stop=%.8f target=%.8f",
            detected.symbol,
            detected.timeframe,
            risk.entry_price,
            risk.stop_loss,
            risk.take_profit,
        )
        return "signal"

    def _analyze_market(self, symbol: str, timeframe: str) -> str:
        """Analyze one pair and preserve the string status contract."""

        if self.database.is_in_cooldown(symbol, timeframe):
            return "cooldown"

        if not self._telegram_is_enabled():
            self.logger.error(
                "Telegram is disabled; signal processing blocked."
            )
            return "telegram_disabled"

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

        if str(getattr(detected, "side", "")).upper() != "BUY":
            return "not_buy"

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

        if self._collecting_scan:
            self._scan_candidates.append(candidate)
            return "candidate"

        return self._deliver_candidate(candidate)

    def _send_ranked_candidates(
        self,
        candidates: list[dict[str, Any]],
        stats: dict[str, int],
    ) -> None:
        """Deduplicate and send at most four highest-ranked candidates."""

        unique_candidates: dict[
            tuple[str, str, str], dict[str, Any]
        ] = {}

        for candidate in candidates:
            key = self._candidate_key(candidate)
            existing = unique_candidates.get(key)

            if existing is None:
                unique_candidates[key] = candidate
                continue

            new_score = self._numeric_rank_value(
                candidate["signal"], "score"
            )
            old_score = self._numeric_rank_value(
                existing["signal"], "score"
            )

            if new_score > old_score:
                unique_candidates[key] = candidate

        ranked = sorted(
            unique_candidates.values(),
            key=lambda item: (
                self._numeric_rank_value(item["signal"], "score"),
                self._numeric_rank_value(
                    item["signal"], "relative_volume"
                ),
                self._numeric_rank_value(item["signal"], "rsi"),
                str(item["signal"].symbol),
            ),
            reverse=True,
        )

        stats["qualified_candidates"] = len(ranked)
        selected = ranked[:self.MAX_SIGNALS_PER_SCAN]
        stats["selected"] = len(selected)
        stats["not_selected"] = max(0, len(ranked) - len(selected))

        for candidate in selected:
            if self._stop_requested:
                break

            result = self._deliver_candidate(candidate)

            if result == "signal":
                stats["signals"] += 1
            elif result == "cooldown":
                stats["cooldown"] += 1
            elif result == "alert_failed":
                stats["errors"] += 1
            elif result == "persistence_failed":
                stats["signals"] += 1
                stats["errors"] += 1

    def scan_once(self) -> dict[str, int]:
        """Run one complete scan and deliver no more than four BUY signals."""

        stats = {
            "symbols": 0,
            "pairs_checked": 0,
            "signals": 0,
            "cooldown": 0,
            "no_data": 0,
            "errors": 0,
            "qualified_candidates": 0,
            "selected": 0,
            "not_selected": 0,
        }

        symbols = self.client.get_usdt_symbols()
        if not symbols:
            self.logger.warning(
                "Binance returned no eligible USDT spot symbols"
            )
            return stats

        stats["symbols"] = len(symbols)
        self._scan_candidates = []
        self._collecting_scan = True

        try:
            for symbol in symbols:
                if self._stop_requested:
                    break

                for timeframe in self.settings.timeframes:
                    if self._stop_requested:
                        break

                    stats["pairs_checked"] += 1

                    try:
                        outcome = self._analyze_market(symbol, timeframe)

                        if outcome == "cooldown":
                            stats["cooldown"] += 1
                        elif outcome == "no_data":
                            stats["no_data"] += 1
                        elif outcome == "signal":
                            stats["signals"] += 1
                        elif outcome == "alert_failed":
                            stats["errors"] += 1

                    except Exception:
                        stats["errors"] += 1
                        self.logger.exception(
                            "Analysis failed for %s %s",
                            symbol,
                            timeframe,
                        )
        finally:
            self._collecting_scan = False

        try:
            if not self._stop_requested:
                self._send_ranked_candidates(
                    self._scan_candidates, stats
                )
        finally:
            self._scan_candidates = []

        self.logger.info(
            "Scan complete: symbols=%d checked=%d candidates=%d "
            "selected=%d sent=%d cooldown=%d no_data=%d errors=%d",
            stats["symbols"],
            stats["pairs_checked"],
            stats["qualified_candidates"],
            stats["selected"],
            stats["signals"],
            stats["cooldown"],
            stats["no_data"],
            stats["errors"],
        )
        return stats

    def request_stop(self, *_: Any) -> None:
        self._stop_requested = True
        self.logger.info("Stop requested")

    def run_forever(self) -> None:
        self.logger.info(
            "Binance Spot Scanner started; timeframes=%s",
            ",".join(self.settings.timeframes),
        )

        while not self._stop_requested:
            started = time.monotonic()

            try:
                self.scan_once()
            except Exception:
                self.logger.exception("Unexpected scan-cycle failure")

            elapsed = time.monotonic() - started
            wait_seconds = max(
                0.0,
                float(self.settings.scan_interval_seconds) - elapsed,
            )

            if not self._stop_requested and wait_seconds:
                self.logger.info(
                    "Next scan in %.1f seconds", wait_seconds
                )
                deadline = time.monotonic() + wait_seconds

                while (
                    not self._stop_requested
                    and time.monotonic() < deadline
                ):
                    time.sleep(
                        min(1.0, deadline - time.monotonic())
                    )

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return

        self._closed = True
        resources = (
            ("telegram", getattr(self, "telegram", None)),
            ("binance client", getattr(self, "client", None)),
            ("database", getattr(self, "database", None)),
        )

        for resource_name, resource in resources:
            if resource is None:
                continue

            try:
                close = getattr(resource, "close", None)
                if callable(close):
                    close()
            except Exception:
                self.logger.exception(
                    "Failed to close %s", resource_name
                )

        self.logger.info("Binance Spot Scanner stopped")


def main() -> None:
    scanner = BinanceSpotScanner()

    for stop_signal in (
        system_signal.SIGINT,
        system_signal.SIGTERM,
    ):
        try:
            system_signal.signal(
                stop_signal, scanner.request_stop
            )
        except (ValueError, OSError):
            pass

    try:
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
