
"""ATR-based risk management for Binance Spot signals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import math


SignalSide = Literal["BUY", "SELL"]


@dataclass(frozen=True, slots=True)
class RiskLevels:
    """Calculated entry, stop-loss and take-profit levels."""

    entry_price: float
    stop_loss: float
    take_profit: float
    atr: float
    risk_reward_ratio: float


class RiskManager:
    """Calculate risk levels using ATR multipliers."""

    def __init__(
        self,
        stop_loss_multiplier: float = 1.5,
        take_profit_multiplier: float = 2.0,
    ) -> None:

        if (
            not math.isfinite(stop_loss_multiplier)
            or stop_loss_multiplier <= 0
        ):
            raise ValueError(
                "Stop-loss multiplier must be positive."
            )

        if (
            not math.isfinite(take_profit_multiplier)
            or take_profit_multiplier <= 0
        ):
            raise ValueError(
                "Take-profit multiplier must be positive."
            )

        self.stop_loss_multiplier = stop_loss_multiplier
        self.take_profit_multiplier = take_profit_multiplier

    def calculate(
        self,
        entry_price: float,
        atr: float,
        side: SignalSide,
    ) -> RiskLevels:
        """Calculate risk levels for a BUY or SELL signal."""

        if side not in {"BUY", "SELL"}:
            raise ValueError("Side must be BUY or SELL.")

        entry_price = float(entry_price)
        atr = float(atr)

        if not math.isfinite(entry_price) or entry_price <= 0:
            raise ValueError("Entry price must be positive and finite.")

        if not math.isfinite(atr) or atr <= 0:
            raise ValueError("ATR must be positive and finite.")

        stop_distance = atr * self.stop_loss_multiplier
        target_distance = atr * self.take_profit_multiplier

        if side == "BUY":
            stop_loss = entry_price - stop_distance
            take_profit = entry_price + target_distance
        else:
            stop_loss = entry_price + stop_distance
            take_profit = entry_price - target_distance

        if stop_loss <= 0 or take_profit <= 0:
            raise ValueError(
                "Calculated stop-loss or take-profit is invalid."
            )

        risk_reward_ratio = (
            target_distance / stop_distance
        )

        return RiskLevels(
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            atr=atr,
            risk_reward_ratio=risk_reward_ratio,
        )
