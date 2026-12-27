
"""Unit tests for the conservative Binance Spot profitability calculator."""

import unittest

from profitability import (
    DEFAULT_INVESTMENT,
    DEFAULT_MAXIMUM_ENTRY_DEVIATION_PERCENT,
    DEFAULT_MAXIMUM_LOSS,
    DEFAULT_MAXIMUM_SPREAD_PERCENT,
    DEFAULT_MINIMUM_NET_PROFIT,
    DEFAULT_MINIMUM_NET_RR,
    DEFAULT_SLIPPAGE_RATE,
    DEFAULT_FEE_RATE,
    estimate_spot_profitability,
)


class TestSpotProfitability(unittest.TestCase):

    def setUp(self):
        self.base_params = {
            "investment_usdt": DEFAULT_INVESTMENT,
            "entry_reference_price": 100.0,
            "stop_price": 97.0,
            "target_price": 120.0,
            "bid_price": 99.95,
            "ask_price": 100.05,
            "fee_rate": DEFAULT_FEE_RATE,
            "slippage_rate": DEFAULT_SLIPPAGE_RATE,
            "minimum_net_profit_usdt": DEFAULT_MINIMUM_NET_PROFIT,
            "maximum_loss_usdt": DEFAULT_MAXIMUM_LOSS,
            "minimum_net_reward_risk": DEFAULT_MINIMUM_NET_RR,
            "maximum_spread_percent": DEFAULT_MAXIMUM_SPREAD_PERCENT,
            "maximum_entry_deviation_percent": (
                DEFAULT_MAXIMUM_ENTRY_DEVIATION_PERCENT
            ),
        }

    def calculate(self, **overrides):
        params = self.base_params.copy()
        params.update(overrides)
        return estimate_spot_profitability(**params)

    def test_profitable_candidate_returns_result(self):
        result = self.calculate()

        self.assertIsNotNone(result)
        self.assertGreater(result.quantity, 0)
        self.assertGreater(result.estimated_buy_price, 0)
        self.assertGreater(result.estimated_t1_sell_price, 0)

    def test_fees_and_slippage_are_included(self):
        result = self.calculate()

        self.assertGreater(result.buy_fee_usdt, 0)
        self.assertGreater(result.sell_fee_usdt, 0)
        self.assertLess(
            result.net_profit_usdt,
            result.gross_profit_usdt,
        )

    def test_entry_deviation_010_percent_is_accepted(self):
        result = self.calculate(
            bid_price=100.05,
            ask_price=100.10,
        )

        self.assertAlmostEqual(
            result.entry_deviation_percent,
            0.10,
            places=6,
        )
        self.assertTrue(result.qualifies)

    def test_entry_deviation_030_percent_is_accepted(self):
        result = self.calculate(
            bid_price=100.25,
            ask_price=100.30,
        )

        self.assertAlmostEqual(
            result.entry_deviation_percent,
            0.30,
            places=6,
        )
        self.assertTrue(result.qualifies)

    def test_entry_deviation_050_percent_is_rejected(self):
        result = self.calculate(
            bid_price=100.45,
            ask_price=100.50,
        )

        self.assertAlmostEqual(
            result.entry_deviation_percent,
            0.50,
            places=6,
        )
        self.assertFalse(result.qualifies)
        self.assertEqual(
            result.rejection_reason,
            "ENTRY_PRICE_TOO_HIGH",
        )

    def test_below_minimum_net_profit_is_rejected(self):
        result = self.calculate(
            target_price=105.0,
            minimum_net_profit_usdt=100.0,
        )

        self.assertFalse(result.qualifies)

    def test_excessive_spread_is_rejected(self):
        result = self.calculate(
            bid_price=99.0,
            ask_price=100.0,
            maximum_spread_percent=0.30,
        )

        self.assertFalse(result.qualifies)

    def test_excessive_stop_loss_is_rejected(self):
        result = self.calculate(
            stop_price=90.0,
            maximum_loss_usdt=0.10,
        )

        self.assertFalse(result.qualifies)

    def test_invalid_price_levels_raise_value_error(self):
        with self.assertRaises(ValueError):
            self.calculate(
                stop_price=101.0,
            )

        with self.assertRaises(ValueError):
            self.calculate(
                target_price=99.0,
            )

    def test_invalid_bid_ask_prices_raise_value_error(self):
        with self.assertRaises(ValueError):
            self.calculate(
                bid_price=0,
            )

        with self.assertRaises(ValueError):
            self.calculate(
                ask_price=0,
            )

        with self.assertRaises(ValueError):
            self.calculate(
                bid_price=101.0,
                ask_price=100.0,
            )

    def test_zero_investment_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.calculate(
                investment_usdt=0,
            )

    def test_negative_fee_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.calculate(
                fee_rate=-0.001,
            )

    def test_negative_slippage_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.calculate(
                slippage_rate=-0.001,
            )

    def test_quantity_is_calculated_correctly(self):
        result = self.calculate()

        self.assertGreater(result.quantity, 0)

        expected_buy_notional = (
            DEFAULT_INVESTMENT / (1 + DEFAULT_FEE_RATE)
        )

        expected_quantity = (
            expected_buy_notional / result.estimated_buy_price
        )

        self.assertAlmostEqual(
            result.quantity,
            expected_quantity,
            places=8,
        )

    def test_estimated_stop_loss_is_positive(self):
        result = self.calculate()

        self.assertGreater(
            result.estimated_stop_loss_usdt,
            0,
        )

    def test_net_reward_risk_ratio_is_calculated(self):
        result = self.calculate()

        self.assertGreater(
            result.net_reward_risk_ratio,
            0,
        )

    def test_entry_deviation_limit_is_configurable(self):
        result = self.calculate(
            bid_price=100.45,
            ask_price=100.50,
            maximum_entry_deviation_percent=0.60,
        )

        self.assertTrue(result.qualifies)


if __name__ == "__main__":
    unittest.main()
