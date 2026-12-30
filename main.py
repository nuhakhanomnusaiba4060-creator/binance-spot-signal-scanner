""" Main application entry point for Binance Spot Signal Scanner. Version: 1.5.4 Binance Spot USDT BUY-only scanner. No futures, margin, or automatic order execution. """

from __future__ import annotations

import math
import os
import signal as system_signal
import time

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

from binance_client import BinanceClient
from config import ConfigError, get_settings
from indicators import calculate_indicators
from logger import setup_logger
from market_data import MarketDataProvider
from profitability_gate import evaluate_candidate_profitability
from result_report import build_result_report
from risk_manager import RiskManager
from signal_database import SignalDatabase
from signal_engine import SignalEngine, WatchlistCandidate
from telegram_bot import TelegramBot


MAX_SIGNALS_PER_SCAN = 5
TOP_300_LIMIT = 300
TOP_100_LIMIT = 100
TOP_50_LIMIT = 50

MINIMUM_RANKING_SCORE = 7.0
MINIMUM_T1_RISK_REWARD_RATIO = 1.5

MAXIMUM_SPREAD_PERCENT = 0.80
MINIMUM_RSI_FOR_SCREENING = 35.0
MAXIMUM_RSI_FOR_SCREENING = 78.0
MINIMUM_ATR_PERCENT = 0.05
MAXIMUM_ATR_PERCENT = 12.0

TRACKER_TIMEZONE = ZoneInfo("Asia/Dhaka")
TRACKER_REPORT_HOUR = 9


REJECTION_STAT_KEYS = {
    "invalid_symbol": "reject_invalid_symbol",
    "invalid_timeframe": "reject_invalid_timeframe",
    "insufficient_data": "reject_insufficient_data",
    "missing_columns": "reject_missing_columns",
    "invalid_market_data": "reject_invalid_market_data",
    "bearish_ema_trend": "reject_bearish_ema_trend",
    "below_minimum_rvol": "reject_below_minimum_rvol",
    "excessive_rvol": "reject_excessive_rvol",
    "rsi_below_threshold": "reject_rsi_below_threshold",
    "rsi_too_high": "reject_rsi_too_high",
    "no_valid_setup": "reject_no_valid_setup",
    "price_below_ema_extension": "reject_price_below_ema_extension",
    "ema_extension_too_high": "reject_ema_extension_too_high",
    "higher_timeframe_not_bullish": "reject_higher_timeframe_not_bullish",
    "candle_confirmation_failed": "reject_candle_confirmation_failed",
    "below_minimum_ranking_score": "reject_below_minimum_ranking_score",
    "below_minimum_entry_quality": "reject_below_minimum_entry_quality",
    "invalid_live_price": "reject_invalid_live_price",
    "live_price_deviation_too_high": "reject_live_price_deviation_too_high",
    "live_price_below_extension": "reject_live_price_below_extension",
    "live_ema_extension_too_high": "reject_live_ema_extension_too_high",
    "analysis_exception": "reject_analysis_exception",
}


class BinanceSpotScanner:
    """Coordinate market data, BUY detection, ranking and Telegram alerts."""

    def __init__(self) -> None:
        load_dotenv()
        self.settings = get_settings()

        runtime_validator = getattr(self.settings, "validate_runtime", None)
        if callable(runtime_validator):
            runtime_validator()

        token = getattr(self.settings, "telegram_bot_token", None)
        chat_id = getattr(self.settings, "telegram_chat_id", None)
        telegram_configured_enabled = getattr(
            self.settings, "telegram_enabled", None
        )

        if telegram_configured_enabled is not False and (not token or not chat_id):
            raise ConfigError(
                "Telegram credentials are required when Telegram is enabled. "
                "Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID, or disable Telegram."
            )

        self.logger = setup_logger(
            name="binance_spot_scanner",
            level=self.settings.log_level,
        )

        self.client = None
        self.market_data = None
        self.database = None
        self.telegram = None
        self._closed = False

        try:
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
                t2_multiplier=getattr(self.settings, "t2_atr_multiplier", 3.0),
                t3_multiplier=getattr(self.settings, "t3_atr_multiplier", 4.0),
            )

            self.short_timeframe_risk_manager = RiskManager(
                stop_loss_multiplier=2.0,
                take_profit_multiplier=3.0,
                t2_multiplier=4.0,
                t3_multiplier=5.0,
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

        except Exception:
            self.close()
            raise

        self._stop_requested = False
        self._collecting_candidates = False
        self._candidate_results: list[dict[str, Any]] = []
        self._watchlist_results: list[WatchlistCandidate] = []
        self._enriched_cache: dict[tuple[str, str], Any] = {}

    @staticmethod
    def _rejection_outcome(reason: str | None) -> str:
        normalized = str(reason or "").strip()
        return REJECTION_STAT_KEYS.get(normalized, "reject_other")

    @staticmethod
    def _record_outcome(stats: dict[str, int], outcome: str) -> None:
        if outcome.startswith("reject_"):
            stats["no_signal"] = stats.get("no_signal", 0) + 1
            stats[outcome] = stats.get(outcome, 0) + 1
        elif outcome in stats:
            stats[outcome] += 1

    @staticmethod
    def _rejection_stats_template() -> dict[str, int]:
        return {key: 0 for key in REJECTION_STAT_KEYS.values()} | {
            "reject_other": 0
        }

    def _telegram_is_enabled(self) -> bool:
        settings = getattr(self, "settings", None)
        telegram = getattr(self, "telegram", None)
        if settings is None or telegram is None:
            return False

        if getattr(settings, "telegram_enabled", None) is False:
            return False
        if not getattr(settings, "telegram_bot_token", None):
            return False
        if not getattr(settings, "telegram_chat_id", None):
            return False
        return getattr(telegram, "enabled", False) is not False

    def _send_scan_report( self, stats: dict[str, int], duration_seconds: float, status: str, error_message: str | None = None, ) -> bool:
        telegram = getattr(self, "telegram", None)
        if telegram is None or not self._telegram_is_enabled():
            self.logger.warning("Telegram scan report skipped: Telegram disabled.")
            return False

        try:
            sent = telegram.send_scan_report(
                stats=stats,
                duration_seconds=duration_seconds,
                status=status,
                error_message=error_message,
            )
            if sent is not True:
                self.logger.error("Telegram scan report delivery not confirmed.")
                return False
            self.logger.info("Telegram scan report delivered.")
            return True
        except Exception:
            self.logger.exception("Failed to send Telegram scan report.")
            return False

    @staticmethod
    def _risk_value( risk: Any, primary_name: str, fallback_names: tuple[str, ...] = (), default: float | None = None, ) -> float:
        value = getattr(risk, primary_name, None)
        if value is None:
            for name in fallback_names:
                value = getattr(risk, name, None)
                if value is not None:
                    break
        if value is None:
            if default is None:
                raise AttributeError(f"Risk object has no {primary_name} value.")
            value = default

        result = float(value)
        if not math.isfinite(result):
            raise ValueError(f"Invalid risk value: {primary_name}")
        return result

    @staticmethod
    def _database_signal( signal: Any, risk: Any, candle_time: Any, ) -> SimpleNamespace:
        timestamp = candle_time
        if hasattr(timestamp, "to_pydatetime"):
            timestamp = timestamp.to_pydatetime()

        t1 = BinanceSpotScanner._risk_value(risk, "t1", ("take_profit",))
        t2 = BinanceSpotScanner._risk_value(
            risk, "t2", ("take_profit_2", "second_take_profit"), default=t1
        )
        t3 = BinanceSpotScanner._risk_value(
            risk, "t3", ("take_profit_3", "third_take_profit"), default=t2
        )

        return SimpleNamespace(
            symbol=signal.symbol,
            timeframe=signal.timeframe,
            side="BUY",
            entry_price=float(risk.entry_price),
            stop_loss=float(risk.stop_loss),
            take_profit=t1,
            t1=t1,
            t2=t2,
            t3=t3,
            atr=float(signal.atr),
            timestamp=timestamp,
            score=float(getattr(signal, "score", 0.0)),
            entry_quality_score=float(
                getattr(signal, "entry_quality_score", 0.0)
            ),
            relative_volume=float(getattr(signal, "relative_volume", 0.0)),
            setup_type=str(getattr(signal, "setup_type", "UNKNOWN")),
        )

    @staticmethod
    def _has_minimum_t1_risk_reward(risk: Any) -> bool:
        try:
            entry = float(risk.entry_price)
            stop = float(risk.stop_loss)
            t1_value = getattr(risk, "t1", None)
            if t1_value is None:
                t1_value = getattr(risk, "take_profit")
            t1 = float(t1_value)

            if not all(math.isfinite(v) for v in (entry, stop, t1)):
                return False
            if not (0 < stop < entry < t1):
                return False

            ratio = (t1 - entry) / (entry - stop)
            return math.isfinite(ratio) and (
                ratio >= MINIMUM_T1_RISK_REWARD_RATIO - 1e-9
            )
        except (AttributeError, TypeError, ValueError, ZeroDivisionError):
            return False

    def _deliver_candidate(self, candidate: dict[str, Any]) -> str:
        """Send a BUY only after live net-profitability approval. Telegram has no sendMessage idempotency key. If Telegram confirms a send but the DB write fails, report SIGNAL_UNRECORDED and do not retry this candidate during the current scan. """
        detected = candidate["signal"]
        risk = candidate["risk"]
        record = candidate["record"]

        if getattr(detected, "side", None) != "BUY":
            return "not_buy"
        if not self._has_minimum_t1_risk_reward(risk):
            return "below_risk_reward"

        profitability = evaluate_candidate_profitability(
            client=self.client,
            signal=detected,
            risk=risk,
        )
        if profitability is None or not profitability.qualifies:
            reason = (
                getattr(profitability, "rejection_reason", None)
                if profitability is not None
                else "LIVE_QUOTE_OR_CALCULATION_FAILED"
            )
            self.logger.warning(
                "Profitability rejected %s %s: %s",
                detected.symbol,
                detected.timeframe,
                reason,
            )
            return "profitability_rejected"

        if not self._telegram_is_enabled():
            return "telegram_disabled"

        try:
            sent = self.telegram.send_signal(detected, risk)
        except Exception:
            self.logger.exception(
                "Telegram send raised an exception for %s %s",
                detected.symbol,
                detected.timeframe,
            )
            return "alert_failed"

        if sent is not True:
            self.logger.error(
                "Telegram delivery not confirmed for %s %s",
                detected.symbol,
                detected.timeframe,
            )
            return "alert_failed"

        # Delivery is confirmed. Do not resend if the following DB write fails.
        try:
            self.database.save_signal(record)
        except Exception:
            self.logger.exception(
                "CRITICAL: Telegram delivered %s %s but DB save failed. "
                "The alert is sent but will not be tracked; do not auto-resend.",
                detected.symbol,
                detected.timeframe,
            )
            return "signal_unrecorded"

        self.logger.info(
            "PROFITABLE BUY SENT: %s %s | Net=$%.4f | Net ROI=%.2f%% "
            "| Estimated Loss=$%.4f | Net RR=%.2f",
            detected.symbol,
            detected.timeframe,
            profitability.net_profit_usdt,
            profitability.net_roi_percent,
            profitability.estimated_stop_loss_usdt,
            profitability.net_reward_risk_ratio,
        )
        return "signal"

    @staticmethod
    def _higher_timeframe_for(timeframe: str) -> str | None:
        return {"5m": "15m", "15m": "1h", "1h": None}.get(timeframe)

    def _get_enriched_market_data(self, symbol: str, timeframe: str) -> Any:
        key = (symbol, timeframe)
        if key in self._enriched_cache:
            return self._enriched_cache[key]

        candles = self.market_data.get_ohlcv(
            symbol=symbol,
            timeframe=timeframe,
            limit=self.settings.kline_limit,
        )
        if candles is None or candles.empty:
            self._enriched_cache[key] = None
            return None

        enriched = calculate_indicators(
            data=candles,
            ema_fast=self.settings.ema_fast_period,
            ema_slow=self.settings.ema_slow_period,
            rsi_period=self.settings.rsi_period,
            atr_period=self.settings.atr_period,
        )
        self._enriched_cache[key] = enriched
        return enriched

    @staticmethod
    def _to_utc_datetime(value: Any) -> datetime:
        if hasattr(value, "to_pydatetime"):
            value = value.to_pydatetime()
        if isinstance(value, str):
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if not isinstance(value, datetime):
            raise TypeError(f"Unsupported timestamp type: {type(value).__name__}")
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def _update_signal_tracker(self) -> None:
        try:
            self.database.purge_old_tracking()
        except Exception:
            self.logger.exception("Tracker retention cleanup failed.")

        try:
            active_records = self.database.get_active_tracking()
        except Exception:
            self.logger.exception("Could not load active tracker records.")
            return
        if not active_records:
            return

        grouped: dict[tuple[str, str], list[Any]] = {}
        for record in active_records:
            try:
                key = (str(record["symbol"]).upper(), str(record["timeframe"]))
                grouped.setdefault(key, []).append(record)
            except (KeyError, TypeError):
                self.logger.warning("Skipping malformed tracker record: %r", record)

        for (symbol, timeframe), records in grouped.items():
            try:
                candles = self.market_data.get_ohlcv(
                    symbol=symbol, timeframe=timeframe, limit=1000
                )
                if candles is None or candles.empty:
                    continue
                if not {"high", "low"}.issubset(candles.columns):
                    self.logger.warning(
                        "Tracker candle data missing high/low: %s %s",
                        symbol, timeframe
                    )
                    continue

                for record in records:
                    try:
                        signal_time = self._to_utc_datetime(record["signal_time"])
                        last_value = record.get("last_candle_time")
                        last_time = (
                            self._to_utc_datetime(last_value)
                            if last_value else signal_time
                        )

                        entry = float(record["entry_price"])
                        stop = float(record["stop_loss"])
                        t1 = float(record["t1"])
                        t2 = float(record["t2"])
                        t3 = float(record["t3"])
                        max_high = float(record.get("max_high") or entry)
                        mfe_percent = float(record.get("mfe_percent") or 0.0)
                        t1_hit = bool(record.get("t1_hit"))
                        t2_hit = bool(record.get("t2_hit"))
                        t3_hit = bool(record.get("t3_hit"))
                        status = str(record.get("status") or "ACTIVE")

                        levels = (entry, stop, t1, t2, t3, max_high, mfe_percent)
                        if (
                            not all(math.isfinite(v) for v in levels)
                            or not (0 < stop < entry < t1 <= t2 <= t3)
                            or max_high <= 0
                            or mfe_percent < 0
                        ):
                            self.logger.warning(
                                "Invalid tracker levels: %s %s id=%s",
                                symbol, timeframe, record.get("id")
                            )
                            continue

                        changed = False
                        for candle_index, candle in candles.iterrows():
                            candle_time = self._to_utc_datetime(candle_index)
                            if candle_time <= signal_time or candle_time <= last_time:
                                continue

                            high = float(candle["high"])
                            low = float(candle["low"])
                            if (
                                not math.isfinite(high)
                                or not math.isfinite(low)
                                or high <= 0
                                or low <= 0
                                or high < low
                            ):
                                self.logger.warning(
                                    "Invalid tracker candle: %s %s %s",
                                    symbol, timeframe, candle_time.isoformat()
                                )
                                continue

                            previous_target_hit = t1_hit or t2_hit or t3_hit
                            hit_t1_now = high >= t1 and not t1_hit
                            hit_t2_now = high >= t2 and not t2_hit
                            hit_t3_now = high >= t3 and not t3_hit
                            hit_stop_now = low <= stop
                            any_target_now = hit_t1_now or hit_t2_now or hit_t3_now

                            # OHLC data cannot prove whether target or stop happened first.
                            if hit_stop_now and any_target_now:
                                t1_hit = t1_hit or hit_t1_now
                                t2_hit = t2_hit or hit_t2_now
                                t3_hit = t3_hit or hit_t3_now
                                status = "AMBIGUOUS"
                                changed = True
                                last_time = candle_time
                                break

                            max_high = max(max_high, high)
                            mfe_percent = max(
                                mfe_percent,
                                ((max_high - entry) / entry) * 100.0,
                            )
                            t1_hit = t1_hit or hit_t1_now
                            t2_hit = t2_hit or hit_t2_now
                            t3_hit = t3_hit or hit_t3_now

                            if hit_stop_now:
                                status = (
                                    "STOP_LOSS_AFTER_TARGET"
                                    if previous_target_hit
                                    else "STOP_LOSS"
                                )
                                changed = True
                                last_time = candle_time
                                break

                            if hit_t3_now:
                                status = "T3_HIT"
                                changed = True
                                last_time = candle_time
                                break

                            changed = True
                            last_time = candle_time

                        if changed:
                            self.database.update_tracking(
                                tracking_id=record["id"],
                                status=status,
                                t1_hit=t1_hit,
                                t2_hit=t2_hit,
                                t3_hit=t3_hit,
                                mfe_percent=mfe_percent,
                                max_high=max_high,
                                last_candle_time=last_time,
                            )
                    except Exception:
                        self.logger.exception(
                            "Tracker update failed for record id=%s",
                            record.get("id"),
                        )
            except Exception:
                self.logger.exception(
                    "Tracker candle retrieval failed for %s %s",
                    symbol, timeframe
                )

    def _send_daily_tracker_report(self) -> bool:
        now = datetime.now(TRACKER_TIMEZONE)
        if now.hour < TRACKER_REPORT_HOUR or not self._telegram_is_enabled():
            return False

        report_date = now.date().isoformat()
        try:
            if self.database.get_last_daily_report_date() == report_date:
                return False

            summary = self.database.get_tracker_summary()
            sent = self.telegram.send_tracker_report(summary)
            if sent is not True:
                self.logger.warning("Daily tracker report delivery not confirmed.")
                return False

            self.database.set_last_daily_report_date(report_date)
            self.logger.info("Daily tracker report delivered for %s.", report_date)

            try:
                message = build_result_report(self.client, summary["records"])
                if self.telegram.send_message(message) is not True:
                    self.logger.warning("24h/48h result report not confirmed.")
            except Exception:
                self.logger.exception("24h/48h result report failed.")

            return True
        except Exception:
            self.logger.exception("Daily tracker report failed.")
            return False

    def _select_top100_symbols(self, symbols: list[str]) -> list[str]:
        tickers = self.client.get_24h_tickers()
        if not isinstance(tickers, list):
            raise RuntimeError("Binance 24h ticker data unavailable.")

        ticker_map = {
            str(item.get("symbol", "")).strip().upper(): item
            for item in tickers if isinstance(item, dict)
        }
        reasons = {
            "missing_ticker": 0,
            "invalid_volume": 0,
            "invalid_activity": 0,
            "invalid_bid_ask": 0,
            "excessive_spread": 0,
        }
        ranked: list[tuple[str, float]] = []

        for symbol in symbols:
            item = ticker_map.get(symbol.strip().upper())
            if item is None:
                reasons["missing_ticker"] += 1
                continue
            try:
                quote_volume = float(item["quoteVolume"])
                if not math.isfinite(quote_volume) or quote_volume <= 0:
                    raise ValueError
            except (KeyError, TypeError, ValueError, OverflowError):
                reasons["invalid_volume"] += 1
                continue
            try:
                trade_count_raw = item["count"]
                trade_count = int(trade_count_raw)
                if isinstance(trade_count_raw, bool) or trade_count <= 0:
                    raise ValueError
            except (KeyError, TypeError, ValueError, OverflowError):
                reasons["invalid_activity"] += 1
                continue
            try:
                bid = float(item["bidPrice"])
                ask = float(item["askPrice"])
                if (
                    not math.isfinite(bid) or not math.isfinite(ask)
                    or bid <= 0 or ask <= 0 or ask < bid
                ):
                    raise ValueError
            except (KeyError, TypeError, ValueError, OverflowError):
                reasons["invalid_bid_ask"] += 1
                continue

            mid = (ask + bid) / 2.0
            spread = ((ask - bid) / mid) * 100.0
            if not math.isfinite(spread):
                reasons["invalid_bid_ask"] += 1
                continue
            if spread > MAXIMUM_SPREAD_PERCENT:
                reasons["excessive_spread"] += 1
                continue

            volume_score = math.log10(max(quote_volume, 1.0))
            activity_score = math.log10(max(trade_count, 1))
            spread_score = max(0.0, 1.0 - spread / MAXIMUM_SPREAD_PERCENT)
            score = (
                volume_score * 0.60
                + activity_score * 0.25
                + spread_score * 0.15
            )
            ranked.append((symbol, score))

        ranked.sort(key=lambda item: (-item[1], item[0]))
        selected = [symbol for symbol, _ in ranked[:TOP_100_LIMIT]]
        self.logger.info(
            "Top 100 screening: input=%d selected=%d missing_ticker=%d "
            "invalid_volume=%d invalid_activity=%d invalid_bid_ask=%d "
            "excessive_spread=%d",
            len(symbols), len(selected), reasons["missing_ticker"],
            reasons["invalid_volume"], reasons["invalid_activity"],
            reasons["invalid_bid_ask"], reasons["excessive_spread"]
        )
        return selected

    def _select_top50_symbols(self, symbols: list[str]) -> list[str]:
        reasons = {
            "missing_data": 0,
            "missing_columns": 0,
            "invalid_indicators": 0,
            "invalid_rvol": 0,
        }
        ranked: list[tuple[str, float]] = []

        for symbol in symbols:
            try:
                data = self._get_enriched_market_data(symbol, "1h")
                if data is None or data.empty:
                    reasons["missing_data"] += 1
                    continue

                required = {"close", "ema_9", "ema_21", "rsi_14", "atr_14"}
                if not required.issubset(data.columns):
                    reasons["missing_columns"] += 1
                    continue

                row = data.iloc[-1]
                try:
                    close = float(row["close"])
                    fast_ema = float(row["ema_9"])
                    slow_ema = float(row["ema_21"])
                    rsi = float(row["rsi_14"])
                    atr = float(row["atr_14"])
                except (TypeError, ValueError, OverflowError):
                    reasons["invalid_indicators"] += 1
                    continue

                if (
                    not all(math.isfinite(v) for v in (
                        close, fast_ema, slow_ema, rsi, atr
                    ))
                    or close <= 0 or atr <= 0 or not 0 <= rsi <= 100
                ):
                    reasons["invalid_indicators"] += 1
                    continue

                score = 0.0
                if fast_ema > slow_ema:
                    score += 2.5
                if close > slow_ema:
                    score += 2.5
                if MINIMUM_RSI_FOR_SCREENING <= rsi <= MAXIMUM_RSI_FOR_SCREENING:
                    score += 1.5

                rvol_column = (
                    "relative_volume" if "relative_volume" in data.columns
                    else "rvol_20" if "rvol_20" in data.columns
                    else None
                )
                if rvol_column is not None:
                    try:
                        rvol = float(data[rvol_column].iloc[-1])
                        if not math.isfinite(rvol) or rvol < 0:
                            raise ValueError
                    except (TypeError, ValueError, OverflowError):
                        reasons["invalid_rvol"] += 1
                        continue
                    if rvol >= 0.6:
                        score += 1.5
                    elif rvol >= 0.3:
                        score += 0.75

                atr_percent = (atr / close) * 100.0
                if MINIMUM_ATR_PERCENT <= atr_percent <= MAXIMUM_ATR_PERCENT:
                    score += 1.0
                ranked.append((symbol, score))
            except Exception:
                reasons["missing_data"] += 1
                self.logger.warning(
                    "1h screening failed for %s", symbol, exc_info=True
                )

        ranked.sort(key=lambda item: (-item[1], item[0]))
        selected = [symbol for symbol, _ in ranked[:TOP_50_LIMIT]]
        self.logger.info(
            "Top 50 screening: input=%d selected=%d ranked=%d "
            "missing_data=%d missing_columns=%d invalid_indicators=%d "
            "invalid_rvol=%d",
            len(symbols), len(selected), len(ranked),
            reasons["missing_data"], reasons["missing_columns"],
            reasons["invalid_indicators"], reasons["invalid_rvol"]
        )
        return selected

    def _analyze_market(self, symbol: str, timeframe: str) -> str:
        """Fetch live price first, then run the signal engine exactly once."""
        if self.database.is_in_cooldown(symbol, timeframe):
            return "cooldown"

        enriched = self._get_enriched_market_data(symbol, timeframe)
        if enriched is None or enriched.empty:
            return "no_data"

        higher_timeframe = self._higher_timeframe_for(timeframe)
        higher_data = (
            self._get_enriched_market_data(symbol, higher_timeframe)
            if higher_timeframe else None
        )

        if higher_timeframe and (higher_data is None or higher_data.empty):
            if self._collecting_candidates:
                try:
                    watch = self.signal_engine.get_watchlist_candidate(
                        symbol, timeframe, enriched
                    )
                    if watch is not None:
                        self._watchlist_results.append(watch)
                except Exception:
                    self.logger.exception(
                        "Watchlist evaluation failed for %s %s",
                        symbol, timeframe
                    )
            return "no_htf_data"

        try:
            live_price = float(self.client.get_ticker_price(symbol))
            if not math.isfinite(live_price) or live_price <= 0:
                raise ValueError("Invalid live ticker price.")
        except Exception:
            self.logger.warning(
                "Live ticker unavailable for %s; rejecting entry.", symbol
            )
            if self._collecting_candidates:
                try:
                    watch = self.signal_engine.get_watchlist_candidate(
                        symbol, timeframe, enriched
                    )
                    if watch is not None:
                        self._watchlist_results.append(watch)
                except Exception:
                    self.logger.exception(
                        "Watchlist evaluation failed for %s %s",
                        symbol, timeframe
                    )
            return "stale_entry"

        detected = self.signal_engine.detect_signal(
            data=enriched,
            symbol=symbol,
            timeframe=timeframe,
            higher_timeframe_data=higher_data,
            current_price=live_price,
        )
        if detected is None:
            reason = getattr(
                self.signal_engine, "last_rejection_reason", "unknown"
            )
            if self._collecting_candidates:
                try:
                    watch = self.signal_engine.get_watchlist_candidate(
                        symbol, timeframe, enriched
                    )
                    if watch is not None:
                        self._watchlist_results.append(watch)
                except Exception:
                    self.logger.exception(
                        "Watchlist evaluation failed for %s %s",
                        symbol, timeframe
                    )
            self.logger.debug(
                "BUY rejected: %s %s reason=%s", symbol, timeframe, reason
            )
            return self._rejection_outcome(reason)

        if detected.side != "BUY":
            return "not_buy"
        if float(getattr(detected, "score", 0.0)) < MINIMUM_RANKING_SCORE:
            return "below_score"

        risk_manager = (
            self.short_timeframe_risk_manager
            if timeframe in {"5m", "15m"}
            else self.risk_manager
        )
        risk = risk_manager.calculate(
            entry_price=detected.entry_price,
            atr=detected.atr,
            side="BUY",
        )
        if not self._has_minimum_t1_risk_reward(risk):
            return "below_risk_reward"

        record = self._database_signal(
            signal=detected,
            risk=risk,
            candle_time=enriched.index[-1],
        )
        candidate = {"signal": detected, "risk": risk, "record": record}

        if self._collecting_candidates:
            self._candidate_results.append(candidate)
            return "candidate"
        return self._deliver_candidate(candidate)

    @staticmethod
    def _candidate_sort_key( candidate: dict[str, Any], ) -> tuple[float, float, float]:
        signal = candidate["signal"]
        return (
            float(getattr(signal, "score", 0.0)),
            float(getattr(signal, "entry_quality_score", 0.0)),
            float(getattr(signal, "relative_volume", 0.0)),
        )

    def _deliver_ranked_candidates( self, candidates: list[dict[str, Any]], stats: dict[str, int], ) -> set[str]:
        """Try lower-ranked timeframes if a better candidate fails profitability."""
        grouped: dict[str, list[dict[str, Any]]] = {}
        for candidate in candidates:
            symbol = str(candidate["signal"].symbol).strip().upper()
            grouped.setdefault(symbol, []).append(candidate)

        # Group order follows each symbol's best-ranked candidate.
        ordered_groups = sorted(
            grouped.items(),
            key=lambda pair: self._candidate_sort_key(pair[1][0]),
            reverse=True,
        )

        sent_symbols: set[str] = set()
        for symbol, symbol_candidates in ordered_groups:
            if len(sent_symbols) >= MAX_SIGNALS_PER_SCAN or self._stop_requested:
                break

            symbol_candidates.sort(
                key=self._candidate_sort_key, reverse=True
            )

            for candidate in symbol_candidates:
                result = self._deliver_candidate(candidate)

                if result == "signal":
                    stats["signals"] += 1
                    sent_symbols.add(symbol)
                    break

                if result == "signal_unrecorded":
                    # Telegram confirmed the alert. Do not send another
                    # timeframe for this symbol in this scan.
                    stats["signal_unrecorded"] += 1
                    stats["errors"] += 1
                    sent_symbols.add(symbol)
                    break

                if result == "below_risk_reward":
                    stats["below_risk_reward"] += 1
                    continue

                if result == "profitability_rejected":
                    stats["profitability_rejected"] += 1
                    continue

                if result == "telegram_disabled":
                    stats["telegram_disabled"] += 1
                    break

                if result == "alert_failed":
                    stats["errors"] += 1
                    # Delivery outcome can be uncertain; don't try another
                    # timeframe for the same coin in this scan.
                    break

                if result == "not_buy":
                    continue

        return sent_symbols

    def _build_watchlist(self, sent_symbols: set[str]) -> list[WatchlistCandidate]:
        unique: dict[tuple[str, str], WatchlistCandidate] = {}
        for item in self._watchlist_results:
            symbol = str(item.symbol).strip().upper()
            if symbol in sent_symbols:
                continue
            key = (symbol, str(item.timeframe))
            previous = unique.get(key)
            if previous is None or item.score > previous.score:
                unique[key] = item

        return sorted(
            unique.values(),
            key=lambda item: (item.score, item.relative_volume),
            reverse=True,
        )[:10]

    def scan_once(self) -> dict[str, int]:
        """Run the Top 300 -> Top 100 -> Top 50 scan and send up to five BUYs."""
        started = time.monotonic()
        stats = {
            "symbols": 0,
            "top100": 0,
            "top50": 0,
            "pairs_checked": 0,
            "candidates": 0,
            "watchlist": 0,
            "signals": 0,
            "signal_unrecorded": 0,
            "cooldown": 0,
            "below_score": 0,
            "below_risk_reward": 0,
            "profitability_rejected": 0,
            "stale_entry": 0,
            "no_htf_data": 0,
            "no_data": 0,
            "no_signal": 0,
            "telegram_disabled": 0,
            "errors": 0,
        }
        stats.update(self._rejection_stats_template())

        status = "COMPLETED"
        error_message: str | None = None

        self._candidate_results = []
        self._watchlist_results = []
        self._enriched_cache = {}
        self._collecting_candidates = True

        try:
            top300 = self.client.get_usdt_symbols(
                limit=TOP_300_LIMIT, refresh=True
            )
            stats["symbols"] = len(top300)

            if not top300:
                status = "WARNING"
                error_message = "Binance থেকে যোগ্য USDT Spot কয়েনের তালিকা পাওয়া যায়নি।"
            else:
                top100 = self._select_top100_symbols(top300)
                stats["top100"] = len(top100)

                if not top100:
                    status = "WARNING"
                    error_message = "Top 100 screening-এ যাচাইকৃত Market Data পাওয়া যায়নি।"
                else:
                    top50 = self._select_top50_symbols(top100)
                    stats["top50"] = len(top50)

                    if not top50:
                        status = "WARNING"
                        error_message = "Top 50 screening-এ যাচাইকৃত 1h Data পাওয়া যায়নি।"
                    else:
                        timeframe_order = [
                            tf for tf in ("1h", "15m", "5m")
                            if tf in self.settings.timeframes
                        ]
                        for symbol in top50:
                            if self._stop_requested:
                                break
                            for timeframe in timeframe_order:
                                if self._stop_requested:
                                    break
                                stats["pairs_checked"] += 1
                                try:
                                    outcome = self._analyze_market(
                                        symbol, timeframe
                                    )
                                    self._record_outcome(stats, outcome)
                                except Exception:
                                    stats["errors"] += 1
                                    self.logger.exception(
                                        "Analysis failed for %s %s",
                                        symbol, timeframe
                                    )

                        candidates = sorted(
                            self._candidate_results,
                            key=self._candidate_sort_key,
                            reverse=True,
                        )
                        stats["candidates"] = len(candidates)
                        self._collecting_candidates = False

                        sent_symbols: set[str] = set()
                        if self._telegram_is_enabled():
                            sent_symbols = self._deliver_ranked_candidates(
                                candidates, stats
                            )
                            watchlist = self._build_watchlist(sent_symbols)
                            stats["watchlist"] = len(watchlist)

                            if watchlist:
                                try:
                                    sent = self.telegram.send_watchlist_report(
                                        watchlist
                                    )
                                    if sent is not True:
                                        stats["errors"] += 1
                                        self.logger.warning(
                                            "Watchlist report delivery not confirmed."
                                        )
                                except Exception:
                                    stats["errors"] += 1
                                    self.logger.exception(
                                        "Watchlist report delivery failed."
                                    )
                        else:
                            stats["watchlist"] = len(self._watchlist_results)
                            stats["telegram_disabled"] += len(candidates)

            if self._stop_requested:
                status = "WARNING"
                error_message = (
                    "সব নির্বাচিত ট্রেডিং জোড়া যাচাই করার আগেই স্ক্যান বন্ধ হয়েছে।"
                )
            elif stats["errors"]:
                status = "WARNING"
                error_message = (
                    "এক বা একাধিক কয়েন বিশ্লেষণ অথবা রিপোর্ট পাঠাতে সমস্যা হয়েছে।"
                )

        except Exception as exc:
            status = "ERROR"
            stats["errors"] += 1
            error_message = str(exc)[:500]
            self.logger.exception("Unexpected scan-cycle failure.")

        finally:
            self._collecting_candidates = False
            duration = time.monotonic() - started

            self.logger.info(
                "Scan complete: Top300=%d Top100=%d Top50=%d checked=%d "
                "candidates=%d watchlist=%d sent=%d unrecorded=%d "
                "no_signal=%d errors=%d status=%s duration=%.1fs",
                stats["symbols"], stats["top100"], stats["top50"],
                stats["pairs_checked"], stats["candidates"],
                stats["watchlist"], stats["signals"],
                stats["signal_unrecorded"], stats["no_signal"],
                stats["errors"], status, duration
            )

            rejection_counts = {
                key: value for key, value in stats.items()
                if key.startswith("reject_") and value > 0
            }
            if rejection_counts:
                self.logger.info(
                    "BUY rejection diagnostics: %s",
                    " | ".join(
                        f"{key}={value}"
                        for key, value in sorted(rejection_counts.items())
                    ),
                )

            self._send_scan_report(
                stats=stats,
                duration_seconds=duration,
                status=status,
                error_message=error_message,
            )

            try:
                self._update_signal_tracker()
            except Exception:
                self.logger.exception("Unexpected tracker update failure.")

            try:
                self._send_daily_tracker_report()
            except Exception:
                self.logger.exception("Unexpected daily tracker report failure.")

        return stats

    def request_stop(self, *_: Any) -> None:
        self._stop_requested = True
        logger = getattr(self, "logger", None)
        if logger is not None:
            logger.info("Stop requested.")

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
                    "Unexpected scan-cycle failure outside scan_once."
                )

            elapsed = time.monotonic() - started
            wait_seconds = max(
                0.0,
                float(self.settings.scan_interval_seconds) - elapsed,
            )
            if not self._stop_requested and wait_seconds:
                self.logger.info("Next scan in %.1f seconds", wait_seconds)
                deadline = time.monotonic() + wait_seconds
                while (
                    not self._stop_requested
                    and time.monotonic() < deadline
                ):
                    time.sleep(
                        min(1.0, max(0.0, deadline - time.monotonic()))
                    )

    def close(self) -> None:
        if getattr(self, "_closed", False):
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
                close_method = getattr(resource, "close", None)
                if callable(close_method):
                    close_method()
            except Exception:
                logger = getattr(self, "logger", None)
                if logger is not None:
                    logger.exception("Failed to close %s", resource_name)

        logger = getattr(self, "logger", None)
        if logger is not None:
            logger.info("Binance Spot Scanner stopped.")


def main() -> None:
    scanner = BinanceSpotScanner()
    for stop_signal in (system_signal.SIGINT, system_signal.SIGTERM):
        try:
            system_signal.signal(stop_signal, scanner.request_stop)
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
