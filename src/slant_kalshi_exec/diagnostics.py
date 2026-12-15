"""Adverse-selection and post-cancel markout diagnostics across Kalshi sports engines.

Tracks:
  1. Fill markout drift: `later_mid_side - mid_at_fill_side` (negative = filled into adverse selection!).
  2. Post-cancel drift saved: `mid_at_cancel_side - later_mid_side` (positive = OFI/Microprice guard
     canceled BEFORE the market dropped through our bid!).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MarkedFill:
    ts_s: float
    ticker: str
    side: str
    price: float
    quantity: int
    mid_yes_at_event: float
    is_maker: bool
    markout_yes: float | None = None


@dataclass
class MarkedCancel:
    ts_s: float
    ticker: str
    side: str
    reason: str
    mid_yes_at_event: float
    markout_yes: float | None = None


@dataclass
class AdverseSelectionTracker:
    horizon_s: float = 60.0
    fills: list[MarkedFill] = field(default_factory=list)
    cancels: list[MarkedCancel] = field(default_factory=list)

    def record_fill(self, *, ts_s: float, ticker: str, side: str, price: float,
                    quantity: int, mid_yes: float, is_maker: bool) -> None:
        self.fills.append(MarkedFill(ts_s, ticker, side.upper(), price, quantity, mid_yes, is_maker))

    def record_cancel(self, *, ts_s: float, ticker: str, side: str, reason: str, mid_yes: float) -> None:
        self.cancels.append(MarkedCancel(ts_s, ticker, side.upper(), reason, mid_yes))

    def mark_mid(self, ticker: str, mid_yes: float, ts_s: float) -> None:
        """Update horizon markouts for any fills/cancels on `ticker` older than `horizon_s`."""
        for f in self.fills:
            if f.ticker == ticker and f.markout_yes is None and (ts_s - f.ts_s) >= self.horizon_s:
                f.markout_yes = mid_yes
        for c in self.cancels:
            if c.ticker == ticker and c.markout_yes is None and (ts_s - c.ts_s) >= self.horizon_s:
                c.markout_yes = mid_yes

    def summary(self) -> dict[str, float | int]:
        maker_drifts: list[float] = []
        for f in self.fills:
            if f.is_maker and f.markout_yes is not None:
                sgn = 1.0 if f.side == "YES" else -1.0
                maker_drifts.append(100.0 * sgn * (f.markout_yes - f.mid_yes_at_event))

        cancel_saved: list[float] = []
        for c in self.cancels:
            if c.markout_yes is not None:
                sgn = 1.0 if c.side == "YES" else -1.0
                # Positive means mid moved AGAINST the side we just canceled (saved from pickoff!)
                cancel_saved.append(100.0 * sgn * (c.mid_yes_at_event - c.markout_yes))

        return {
            "n_fills_marked": len(maker_drifts),
            "avg_maker_fill_drift_c": round(sum(maker_drifts) / len(maker_drifts), 3) if maker_drifts else 0.0,
            "n_cancels_marked": len(cancel_saved),
            "avg_cancel_saved_c": round(sum(cancel_saved) / len(cancel_saved), 3) if cancel_saved else 0.0,
            "pct_cancels_protective": round(100.0 * sum(1 for x in cancel_saved if x > 0) / len(cancel_saved), 1) if cancel_saved else 0.0,
        }
