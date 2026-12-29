
"""Conservative Binance Spot profitability calculator. BUY-only analysis. No order execution. All profit and loss estimates include trading fees and slippage. """

from __future__ import annotations

from dataclasses import dataclass
import math


DEFAULT_INVESTMENT = 10.0
DEFAULT_MINIMUM_NET_PROFIT = 0.10
DEFAULT_MAXIMUM_LOSS = 0.50

DEFAULT_FEE_RATE = 0.001
DEFAULT_SLIPPAGE_RATE = 0.0005

DEFAULT_MINIMUM_NET_RR = 1.2
DEFAULT_MAXIMUM_SPREAD_PERCENT = 0.30

# Stop-loss farther than this, or T1 nearer than this, is rejected.
MAXIMUM_STOP_PERCENT = 3.0
MINIMUM_TARGET_PERCENT = 1.0

# Maximum permitted price increase above the planned entry.
DEFAULT_MAXIMUM_ENTRY_DEVIATION_PERCENT = 0.30


@dataclass(frozen=True, slots=True)
class ProfitabilityEstimate:
    investment_usdt: float
    quantity: float

    estimated_buy_price: float
    estimated_t1_sell_price: float

    buy_fee_usdt: float
    sell_fee_usdt: float

    gross_profit_usdt: float
    net_profit_usdt: float
    net_roi_percent: float

    estimated_stop_loss_usdt: float
    net_reward_risk_ratio: float

    spread_percent: float
    entry_deviation_percent: float

    qualifies: bool
    rejection_reason: str


def estimate_spot_profitability( *, investment_usdt: float, entry_reference_price: float, stop_price: float, target_price: float, bid_price: float, ask_price: float, fee_rate: float = DEFAULT_FEE_RATE, slippage_rate: float = DEFAULT_SLIPPAGE_RATE, minimum_net_profit_usdt: float = DEFAULT_MINIMUM_NET_PROFIT, maximum_loss_usdt: float = DEFAULT_MAXIMUM_LOSS, minimum_net_reward_risk: float = DEFAULT_MINIMUM_NET_RR, maximum_spread_percent: float = DEFAULT_MAXIMUM_SPREAD_PERCENT, maximum_entry_deviation_percent: float = ( DEFAULT_MAXIMUM_ENTRY_DEVIATION_PERCENT ), ) -> ProfitabilityEstimate:
    """Calculate conservative net profitability for a Spot BUY."""

    values = {
        "investment_usdt": investment_usdt,
        "entry_reference_price": entry_reference_price,
        "stop_price": stop_price,
        "target_price": target_price,
        "bid_price": bid_price,
        "ask_price": ask_price,
        "fee_rate": fee_rate,
        "slippage_rate": slippage_rate,
        "minimum_net_profit_usdt": minimum_net_profit_usdt,
        "maximum_loss_usdt": maximum_loss_usdt,
        "minimum_net_reward_risk": minimum_net_reward_risk,
        "maximum_spread_percent": maximum_spread_percent,
        "maximum_entry_deviation_percent": (
            maximum_entry_deviation_percent
        ),
    }

    parsed = {}

    for name, raw in values.items():
        try:
            number = float(raw)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                f"{name} must be a valid number."
            ) from None

        if not math.isfinite(number):
            raise ValueError(f"{name} must be finite.")

        parsed[name] = number

    investment = parsed["investment_usdt"]
    entry = parsed["entry_reference_price"]
    stop = parsed["stop_price"]
    target = parsed["target_price"]

    bid = parsed["bid_price"]
    ask = parsed["ask_price"]

    fee = parsed["fee_rate"]
    slippage = parsed["slippage_rate"]

    minimum_profit = parsed["minimum_net_profit_usdt"]
    maximum_loss = parsed["maximum_loss_usdt"]
    minimum_rr = parsed["minimum_net_reward_risk"]

    maximum_spread = parsed["maximum_spread_percent"]
    maximum_entry_deviation = parsed[
        "maximum_entry_deviation_percent"
    ]

    if investment <= 0:
        raise ValueError("Investment must be positive.")

    if min(entry, stop, target, bid, ask) <= 0:
        raise ValueError("All prices must be positive.")

    if bid > ask:
        raise ValueError("Invalid bid/ask quote.")

    if not 0 <= fee < 1:
        raise ValueError("Invalid fee rate.")

    if not 0 <= slippage < 1:
        raise ValueError("Invalid slippage rate.")

    if minimum_profit < 0:
        raise ValueError("Minimum profit cannot be negative.")

    if maximum_loss <= 0:
        raise ValueError("Maximum loss must be positive.")

    if minimum_rr <= 0:
        raise ValueError("Minimum reward/risk must be positive.")

    if maximum_spread <= 0:
        raise ValueError("Maximum spread must be positive.")

    if maximum_entry_deviation < 0:
        raise ValueError(
            "Maximum entry deviation cannot be negative."
        )

    if not stop < entry < target:
        raise ValueError(
            "BUY levels must satisfy stop < entry < target."
        )

    # Live market spread.
    midpoint = (bid + ask) / 2.0

    spread_percent = (
        (ask - bid) / midpoint
    ) * 100.0

    # Reject if the current Ask is too far above planned Entry.
    entry_deviation_percent = (
        (ask - entry) / entry
    ) * 100.0

    # Conservative estimated execution prices.
    estimated_buy_price = ask * (1.0 + slippage)

    estimated_sell_price = target * (1.0 - slippage)

    estimated_stop_price = stop * (1.0 - slippage)

    # Investment includes the buy fee.
    buy_notional = investment / (1.0 + fee)

    quantity = buy_notional / estimated_buy_price

    buy_fee = buy_notional * fee

    # T1 calculation.
    gross_sell_value = quantity * estimated_sell_price

    sell_fee = gross_sell_value * fee

    net_sell_value = gross_sell_value - sell_fee

    gross_profit = gross_sell_value - buy_notional

    net_profit = net_sell_value - investment

    # Stop Loss calculation.
    stop_gross_value = quantity * estimated_stop_price

    stop_sell_fee = stop_gross_value * fee

    stop_net_value = stop_gross_value - stop_sell_fee

    estimated_loss = max(
        0.0,
        investment - stop_net_value,
    )

    net_rr = (
        net_profit / estimated_loss
        if estimated_loss > 0
        else math.inf
    )

    net_roi = (
        net_profit / investment
    ) * 100.0

    rejection_reasons = []

    if (entry - stop) / entry * 100.0 > MAXIMUM_STOP_PERCENT + 1e-9:
        rejection_reasons.append("STOP_TOO_WIDE")

    if (target - entry) / entry * 100.0 < MINIMUM_TARGET_PERCENT:
        rejection_reasons.append("TARGET_TOO_SMALL")

    if spread_percent > maximum_spread:
        rejection_reasons.append("SPREAD_TOO_HIGH")

    if entry_deviation_percent > maximum_entry_deviation:
        rejection_reasons.append("ENTRY_PRICE_TOO_HIGH")

    if net_profit < minimum_profit:
        rejection_reasons.append("NET_PROFIT_BELOW_MINIMUM")

    if estimated_loss > maximum_loss:
        rejection_reasons.append("LOSS_ABOVE_LIMIT")

    if net_rr < minimum_rr:
        rejection_reasons.append("NET_RR_TOO_LOW")

    qualifies = len(rejection_reasons) == 0

    return ProfitabilityEstimate(
        investment_usdt=investment,
        quantity=quantity,
        estimated_buy_price=estimated_buy_price,
        estimated_t1_sell_price=estimated_sell_price,
        buy_fee_usdt=buy_fee,
        sell_fee_usdt=sell_fee,
        gross_profit_usdt=gross_profit,
        net_profit_usdt=net_profit,
        net_roi_percent=net_roi,
        estimated_stop_loss_usdt=estimated_loss,
        net_reward_risk_ratio=net_rr,
        spread_percent=spread_percent,
        entry_deviation_percent=entry_deviation_percent,
        qualifies=qualifies,
        rejection_reason=(
            ",".join(rejection_reasons)
            if rejection_reasons
            else "QUALIFIED"
        ),
    )
