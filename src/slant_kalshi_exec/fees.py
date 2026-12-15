"""Exact Kalshi fee calculations (Decimal-exact for settlement + O(1) float for HFT hot loops).

Matches Kalshi's official fee schedule across Soccer, NHL, NBA, and CBB:
  - taker fee = ceil_to_cent(0.07   * M * C * P * (1 - P))
  - maker fee = ceil_to_cent(0.0175 * M * C * P * (1 - P)) on `quadratic_with_maker_fees`
              = ceil_to_cent(0.035  * M * C * P * (1 - P)) on `quadratic_with_combo_maker_fees`
              = $0.00                                      on plain `quadratic`
"""
from __future__ import annotations

import math
from decimal import Decimal, ROUND_CEILING

TAKER_RATE = Decimal("0.07")
MAKER_RATE = Decimal("0.0175")
COMBO_MAKER_RATE = Decimal("0.035")
CENT = Decimal("0.01")


def calc_fee_dollars(price: float, contracts: int | float, fee_type: str,
                     fee_multiplier: float = 1.0, *, maker: bool = False) -> Decimal:
    """Exact Kalshi fee in dollars (rounded up to the nearest cent).

    Unknown fee types conservatively default to taker rate so nothing is silently under-costed.
    """
    p = Decimal(str(price))
    c = Decimal(str(contracts))
    m = Decimal(str(fee_multiplier))
    if not (Decimal(0) <= p <= Decimal(1)):
        raise ValueError(f"price must be in [0, 1], got {p}")
    if c <= 0 or m == 0 or fee_type in ("flat", "none"):
        return Decimal("0.00")
    if maker:
        if fee_type == "quadratic":
            return Decimal("0.00")
        if fee_type == "quadratic_with_maker_fees":
            rate = MAKER_RATE
        elif fee_type == "quadratic_with_combo_maker_fees":
            rate = COMBO_MAKER_RATE
        else:
            rate = TAKER_RATE
    else:
        rate = TAKER_RATE
    raw = rate * m * c * p * (Decimal(1) - p)
    return (raw / CENT).to_integral_value(rounding=ROUND_CEILING) * CENT


def fast_fee_rate(price: float, fee_type: str, fee_multiplier: float = 1.0, *, maker: bool = False) -> float:
    """Fast O(1) per-contract Kalshi fee in dollars (avoids Decimal allocation on every HFT tick)."""
    if fee_multiplier == 0.0 or fee_type in ("flat", "none"):
        return 0.0
    if maker:
        if fee_type == "quadratic":
            return 0.0
        if fee_type == "quadratic_with_maker_fees":
            rate = 0.0175
        elif fee_type == "quadratic_with_combo_maker_fees":
            rate = 0.035
        else:
            rate = 0.07
    else:
        rate = 0.07
    # Exact 100-contract cent-ceiling rate per contract
    return math.ceil(rate * fee_multiplier * 100.0 * price * (1.0 - price) * 100.0 - 1e-9) / 10_000.0
