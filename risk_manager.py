
"""ATR-based risk management for Binance Spot signals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import math


SignalSide = Literal["BUY", "SELL"]

MINIMUM_T1_RISK_REWARD_RATIO = 1.5


@dataclass(frozen=True, slots=True)
class RiskLevels:
    """Calculated entry, stop-loss and three take-profit levels."""

    entry_price: float
    stop_loss: float
    take_profit: float
    atr: float
    risk_reward_ratio: float
    t2: float
    t3: float

    @property
    def t1(self) -> float:
        """Backward-compatible T1 alias."""
        return self.take_profit

    @property
    def take_profit_2(self) -> float:
        return self.t2

    @property
    def take_profit_3(self) -> float:
        return self.t3

    @property
    def t1_risk_reward_ratio(self) -> float:
        return self.risk_reward_ratio


class RiskManager:
    """Calculate ATR-based stop-loss and three take-profit levels."""

    def __init__(
        self,
        stop_loss_multiplier: float = 1.5,
        take_profit_multiplier: float = 2.25,
        t2_multiplier: float = 3.0,
        t3_multiplier: float = 4.0,
    ) -> None:

        multipliers = {
            "Stop-loss": stop_loss_multiplier,
            "T1": take_profit_multiplier,
            "T2": t2_multiplier,
            "T3": t3_multiplier,
        }

        for name, value in multipliers.items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(
                    f"{name} multiplier must be positive and finite."
                )

        if not (
            take_profit_multiplier < t2_multiplier < t3_multiplier
        ):
            raise ValueError(
                "Target multipliers must satisfy T1 < T2 < T3."
            )

        minimum_t1_multiplier = (
            stop_loss_multiplier
            * MINIMUM_T1_RISK_REWARD_RATIO
        )

        if take_profit_multiplier < minimum_t1_multiplier:
            raise ValueError(
                "T1 risk/reward ratio must be at least 1:1.5. "
                "Increase T1 multiplier or reduce stop-loss multiplier."
            )

        self.stop_loss_multiplier = float(stop_loss_multiplier)
        self.take_profit_multiplier = float(take_profit_multiplier)
        self.t2_multiplier = float(t2_multiplier)
        self.t3_multiplier = float(t3_multiplier)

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
            raise ValueError(
                "Entry price must be positive and finite."
            )

        if not math.isfinite(atr) or atr <= 0:
            raise ValueError(
                "ATR must be positive and finite."
            )

        stop_distance = atr * self.stop_loss_multiplier
        t1_distance = atr * self.take_profit_multiplier
        t2_distance = atr * self.t2_multiplier
        t3_distance = atr * self.t3_multiplier

        if side == "BUY":
            stop_loss = entry_price - stop_distance
            t1 = entry_price + t1_distance
            t2 = entry_price + t2_distance
            t3 = entry_price + t3_distance
        else:
            stop_loss = entry_price + stop_distance
            t1 = entry_price - t1_distance
            t2 = entry_price - t2_distance
            t3 = entry_price - t3_distance

        if min(stop_loss, t1, t2, t3) <= 0:
            raise ValueError(
                "Calculated risk level is invalid."
            )

        risk_reward_ratio = t1_distance / stop_distance

        if (
            not math.isfinite(risk_reward_ratio)
            or risk_reward_ratio < MINIMUM_T1_RISK_REWARD_RATIO
        ):
            raise ValueError(
                "T1 risk/reward ratio is below the minimum 1:1.5."
            )

        return RiskLevels(
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=t1,
            atr=atr,
            risk_reward_ratio=risk_reward_ratio,
            t2=t2,
            t3=t3,
        )
