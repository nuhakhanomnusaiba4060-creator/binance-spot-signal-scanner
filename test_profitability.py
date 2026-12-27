
"""Unit tests for the conservative Spot profitability calculator."""

from __future__ import annotations

import unittest

from profitability import (
    estimate_spot_profitability,
)


class TestSpotProfitability(unittest.TestCase):

    def setUp(self) -> None:
        """Create a standard test scenario."""

        self.valid_trade = {
            "investment_usdt": 10.0,
            "entry_reference_price": 100.0,
            "stop_price": 96.0,
            "target_price": 112.0,
            "bid_price": 99.9,
            "ask_price": 100.1,
            "fee_rate": 0.001,
            "slippage_rate": 0.0005,
            "minimum_net_profit_usdt": 1.0,
            "maximum_loss_usdt": 0.50,
            "minimum_net_reward_risk": 1.5,
            "maximum_spread_percent": 0.30,
        }

    def test_valid_trade_qualifies(self) -> None:
        """A trade meeting all risk and profit limits should qualify."""

        result = estimate_spot_profitability(
            **self.valid_trade
        )

        self.assertTrue(result.qualifies)
        self.assertEqual(
            result.rejection_reason,
            "QUALIFIED",
        )

    def test_net_profit_includes_fees_and_slippage(self) -> None:
        """Net profit must be calculated after fees and slippage."""

        result = estimate_spot_profitability(
            **self.valid_trade
        )

        self.assertGreater(result.gross_profit_usdt, 0)
        self.assertGreater(result.net_profit_usdt, 0)

        self.assertLess(
            result.net_profit_usdt,
            result.gross_profit_usdt,
        )

    def test_profit_below_minimum_is_rejected(self) -> None:
        """A trade below the required net profit must be rejected."""

        parameters = self.valid_trade.copy()
        parameters["target_price"] = 105.0

        result = estimate_spot_profitability(
            **parameters
        )

        self.assertFalse(result.qualifies)
        self.assertIn(
            "NET_PROFIT_BELOW_MINIMUM",
            result.rejection_reason,
        )

    def test_excessive_spread_is_rejected(self) -> None:
        """A trade with excessive bid-ask spread must be rejected."""

        parameters = self.valid_trade.copy()
        parameters["bid_price"] = 99.0
        parameters["ask_price"] = 101.0

        result = estimate_spot_profitability(
            **parameters
        )

        self.assertFalse(result.qualifies)
        self.assertIn(
            "SPREAD_TOO_HIGH",
            result.rejection_reason,
        )

    def test_excessive_stop_loss_is_rejected(self) -> None:
        """A trade exceeding the maximum allowed loss must be rejected."""

        parameters = self.valid_trade.copy()
        parameters["stop_price"] = 90.0

        result = estimate_spot_profitability(
            **parameters
        )

        self.assertFalse(result.qualifies)
        self.assertIn(
            "LOSS_ABOVE_LIMIT",
            result.rejection_reason,
        )

    def test_invalid_buy_levels_are_rejected(self) -> None:
        """BUY levels must satisfy stop < entry < target."""

        parameters = self.valid_trade.copy()
        parameters["stop_price"] = 101.0

        with self.assertRaises(ValueError):
            estimate_spot_profitability(
                **parameters
            )

    def test_invalid_bid_ask_is_rejected(self) -> None:
        """Bid price cannot be higher than ask price."""

        parameters = self.valid_trade.copy()
        parameters["bid_price"] = 101.0
        parameters["ask_price"] = 100.0

        with self.assertRaises(ValueError):
            estimate_spot_profitability(
                **parameters
            )

    def test_zero_investment_is_rejected(self) -> None:
        """Investment must be greater than zero."""

        parameters = self.valid_trade.copy()
        parameters["investment_usdt"] = 0

        with self.assertRaises(ValueError):
            estimate_spot_profitability(
                **parameters
            )

    def test_negative_fee_is_rejected(self) -> None:
        """Negative trading fee is invalid."""

        parameters = self.valid_trade.copy()
        parameters["fee_rate"] = -0.001

        with self.assertRaises(ValueError):
            estimate_spot_profitability(
                **parameters
            )

    def test_negative_slippage_is_rejected(self) -> None:
        """Negative slippage is invalid."""

        parameters = self.valid_trade.copy()
        parameters["slippage_rate"] = -0.001

        with self.assertRaises(ValueError):
            estimate_spot_profitability(
                **parameters
            )

    def test_quantity_must_be_positive(self) -> None:
        """Calculated coin quantity must be positive."""

        result = estimate_spot_profitability(
            **self.valid_trade
        )

        self.assertGreater(result.quantity, 0)

    def test_stop_loss_estimate_must_be_positive(self) -> None:
        """Estimated stop-loss amount must not be negative."""

        result = estimate_spot_profitability(
            **self.valid_trade
        )

        self.assertGreater(
            result.estimated_stop_loss_usdt,
            0,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
