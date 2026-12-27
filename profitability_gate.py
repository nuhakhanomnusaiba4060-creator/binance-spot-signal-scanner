
"""Connect the Spot profitability calculator to live Binance quotes."""

from __future__ import annotations

import logging
from typing import Any

from profitability import (
    DEFAULT_FEE_RATE,
    DEFAULT_INVESTMENT,
    DEFAULT_MAXIMUM_ENTRY_DEVIATION_PERCENT,
    DEFAULT_MAXIMUM_LOSS,
    DEFAULT_MAXIMUM_SPREAD_PERCENT,
    DEFAULT_MINIMUM_NET_PROFIT,
    DEFAULT_MINIMUM_NET_RR,
    DEFAULT_SLIPPAGE_RATE,
    estimate_spot_profitability,
)

logger = logging.getLogger(__name__)


def evaluate_candidate_profitability(
    client: Any,
    signal: Any,
    risk: Any,
):
    """Approve a BUY only when estimated Spot profitability passes."""

    if str(getattr(signal, "side", "")).upper() != "BUY":
        return None

    symbol = str(
        getattr(signal, "symbol", "")
    ).strip().upper()

    if not symbol.endswith("USDT"):
        logger.warning(
            "Profitability rejected invalid symbol: %s",
            symbol,
        )
        return None

    try:
        # Fetch Binance Spot 24-hour ticker data.
        tickers = client.get_24h_tickers()

        if not isinstance(tickers, list):
            raise ValueError("Invalid Binance ticker response.")

        ticker = next(
            (
                item
                for item in tickers
                if isinstance(item, dict)
                and str(item.get("symbol", "")).upper() == symbol
            ),
            None,
        )

        if ticker is None:
            raise ValueError("Live ticker not found.")

        bid = float(ticker["bidPrice"])
        ask = float(ticker["askPrice"])

        entry = float(risk.entry_price)
        stop = float(risk.stop_loss)

        target_value = getattr(risk, "t1", None)

        if target_value is None:
            target_value = getattr(risk, "take_profit", None)

        if target_value is None:
            raise ValueError("T1 target is missing.")

        target = float(target_value)

        result = estimate_spot_profitability(
            investment_usdt=DEFAULT_INVESTMENT,
            entry_reference_price=entry,
            stop_price=stop,
            target_price=target,
            bid_price=bid,
            ask_price=ask,
            fee_rate=DEFAULT_FEE_RATE,
            slippage_rate=DEFAULT_SLIPPAGE_RATE,
            minimum_net_profit_usdt=DEFAULT_MINIMUM_NET_PROFIT,
            maximum_loss_usdt=DEFAULT_MAXIMUM_LOSS,
            minimum_net_reward_risk=DEFAULT_MINIMUM_NET_RR,
            maximum_spread_percent=DEFAULT_MAXIMUM_SPREAD_PERCENT,
            maximum_entry_deviation_percent=(
                DEFAULT_MAXIMUM_ENTRY_DEVIATION_PERCENT
            ),
        )

        logger.info(
            "Profitability %s %s | Net=$%.4f | Loss=$%.4f "
            "| Net RR=%.2f | Spread=%.3f%% "
            "| Entry Deviation=%.3f%% | %s",
            symbol,
            getattr(signal, "timeframe", "UNKNOWN"),
            result.net_profit_usdt,
            result.estimated_stop_loss_usdt,
            result.net_reward_risk_ratio,
            result.spread_percent,
            result.entry_deviation_percent,
            result.rejection_reason,
        )

        return result

    except Exception:
        logger.exception(
            "Profitability evaluation failed for %s. BUY rejected.",
            symbol,
        )
        return None
