"""Shared monte-ported HFT microstructure and execution library for Kalshi sports markets."""
from .diagnostics import AdverseSelectionTracker, MarkedCancel, MarkedFill
from .engine import (
    FillEvent,
    HFTConfig,
    KalshiHFTEngine,
    LiveOrder,
    MarketConfig,
    OrderIntent,
    OrderManager,
    OrderStatus,
    StrategyMode,
    _fast_fee_rate,
    round_down_tick,
)
from .fees import calc_fee_dollars, fast_fee_rate
from .microstructure import (
    BookLevel,
    FeedValidityGuard,
    OrderBookState,
    PassiveOFITracker,
    microprice,
    strip_own_orders,
)

__all__ = [
    "AdverseSelectionTracker",
    "BookLevel",
    "FeedValidityGuard",
    "FillEvent",
    "HFTConfig",
    "KalshiHFTEngine",
    "LiveOrder",
    "MarkedCancel",
    "MarkedFill",
    "MarketConfig",
    "OrderBookState",
    "OrderIntent",
    "OrderManager",
    "OrderStatus",
    "PassiveOFITracker",
    "StrategyMode",
    "_fast_fee_rate",
    "calc_fee_dollars",
    "fast_fee_rate",
    "microprice",
    "round_down_tick",
    "strip_own_orders",
]
