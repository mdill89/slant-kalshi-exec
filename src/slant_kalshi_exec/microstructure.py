"""HFT order-book microstructure signals ported from mdill89/monte for Kalshi prediction markets.

Ports the core adverse-selection & book-imbalance primitives from:
  - monte/crates/signals/src/signals/microprice.rs          (Microprice with exclude_own_orders)
  - monte/crates/signals/src/signals/passive_ofi_impulse.rs (Cont-Kukanov-Stoikov Passive OFI)
  - monte/crates/strategy/src/engine.rs                     (FeedValidity & crossed-book kill-switch)

Venue-agnostic across Kalshi Soccer, NHL, NBA, and CBB so resting maker bids cancel BEFORE
informed sweepers pick them off.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class BookLevel:
    price: float     # dollars in (0, 1)
    quantity: float  # contracts > 0


@dataclass
class OrderBookState:
    """Sorted top-N Kalshi YES book (bids descending, asks ascending)."""
    ticker: str
    ts_s: float
    bids: list[BookLevel] = field(default_factory=list)  # descending price
    asks: list[BookLevel] = field(default_factory=list)  # ascending price

    @property
    def best_bid(self) -> float | None:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> float | None:
        return self.asks[0].price if self.asks else None

    @property
    def midpoint(self) -> float | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return 0.5 * (self.best_bid + self.best_ask)

    @property
    def spread(self) -> float | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return round(self.best_ask - self.best_bid, 6)

    @property
    def is_crossed(self) -> bool:
        return (
            self.best_bid is not None
            and self.best_ask is not None
            and self.best_ask < self.best_bid - 1e-9
        )

    @classmethod
    def from_kalshi_orderbook(cls, ticker: str, resp: dict | None, ts_s: float, max_levels: int = 16) -> "OrderBookState":
        """Parse Kalshi `/markets/{ticker}/orderbook` or WS snapshot into sorted YES bids/asks."""
        bids: list[BookLevel] = []
        asks: list[BookLevel] = []
        if resp:
            ob = resp.get("orderbook_fp") or resp.get("orderbook") or resp
            yes_raw = ob.get("yes_dollars") if ob.get("yes_dollars") is not None else ob.get("yes")
            no_raw = ob.get("no_dollars") if ob.get("no_dollars") is not None else ob.get("no")
            legacy = ob.get("yes_dollars") is None and ob.get("no_dollars") is None
            for lvl in yes_raw or []:
                try:
                    p, q = float(lvl[0]), float(lvl[1])
                except (TypeError, ValueError, IndexError):
                    continue
                if legacy:
                    p /= 100.0
                if 0.0 < p < 1.0 and q > 0.0:
                    bids.append(BookLevel(round(p, 4), q))
            for lvl in no_raw or []:
                try:
                    p_no, q = float(lvl[0]), float(lvl[1])
                except (TypeError, ValueError, IndexError):
                    continue
                if legacy:
                    p_no /= 100.0
                p_yes_ask = round(1.0 - p_no, 4)
                if 0.0 < p_yes_ask < 1.0 and q > 0.0:
                    asks.append(BookLevel(p_yes_ask, q))
        bids.sort(key=lambda x: -x.price)
        asks.sort(key=lambda x: x.price)
        return cls(ticker=ticker, ts_s=ts_s, bids=bids[:max_levels], asks=asks[:max_levels])


def strip_own_orders(levels: list[BookLevel], own_qty_by_price: dict[float, float]) -> list[BookLevel]:
    """Port of monte's `exclude_own_orders`: subtract our resting qty at each price and drop empty levels."""
    if not own_qty_by_price:
        return levels
    out: list[BookLevel] = []
    for lvl in levels:
        mine = own_qty_by_price.get(round(lvl.price, 4), 0.0)
        rem = lvl.quantity - mine
        if rem > 1e-6:
            out.append(BookLevel(lvl.price, rem))
    return out


def microprice(book: OrderBookState, *,
               own_yes_bids: dict[float, float] | None = None,
               own_yes_asks: dict[float, float] | None = None) -> float | None:
    """Port of monte's `Microprice`: quantity-weighted touch price excluding our own resting orders.

    `(best_bid * ask_qty + best_ask * bid_qty) / (bid_qty + ask_qty)`
    Moves toward the thin side (the side more likely to be swept next).
    Returns None if either side is empty or the book is crossed.
    """
    bids = strip_own_orders(book.bids, own_yes_bids or {})
    asks = strip_own_orders(book.asks, own_yes_asks or {})
    if not bids or not asks:
        return None
    bb, ba = bids[0], asks[0]
    if ba.price < bb.price - 1e-9:
        return None
    if abs(ba.price - bb.price) < 1e-9:
        return bb.price
    denom = bb.quantity + ba.quantity
    if denom <= 0.0:
        return None
    return (bb.price * ba.quantity + ba.price * bb.quantity) / denom


class PassiveOFITracker:
    """Port of monte's `PassiveOFIImpulse` + time-decayed EMA (Cont-Kukanov-Stoikov 2014).

    Tracks signed passive order-flow imbalance across top-K levels weighted by harmonic rank
    `1 / (1 + rank)` with square-root impact compression (`power=0.5`) and exponential decay
    (`halflife_s`).

    Interpretation on Kalshi:
      - Strongly NEGATIVE `ema_ofi` -> resting YES bids are being pulled / YES asks stacked
        (competing MMs retreating ahead of a sharp move or lineup/injury leak -> PULL YES BIDS!).
      - Strongly POSITIVE `ema_ofi` -> resting YES asks are being pulled / YES bids stacked
        (competing MMs lifting -> PULL NO BIDS / YES ASKS!).
    """

    def __init__(self, *, levels: int = 3, halflife_s: float = 15.0, power: float = 0.5):
        self.levels = max(1, levels)
        self.halflife_s = max(0.1, halflife_s)
        self.power = power
        self._prev_bids: dict[float, float] = {}
        self._prev_asks: dict[float, float] = {}
        self._prev_bb: float | None = None
        self._prev_ba: float | None = None
        self._last_ts: float | None = None
        self.ema_ofi: float = 0.0
        self.ema_reprice_cancel: float = 0.0
        self.last_impulse: float = 0.0

    def _compress(self, x: float) -> float:
        if x == 0.0 or not math.isfinite(x):
            return 0.0
        if self.power == 0.0:
            return 1.0 if x > 0 else -1.0
        return math.copysign(abs(x) ** self.power, x)

    def update(self, book: OrderBookState, *,
               own_yes_bids: dict[float, float] | None = None,
               own_yes_asks: dict[float, float] | None = None,
               trade_buy_qty: float = 0.0,
               trade_sell_qty: float = 0.0) -> dict[str, float]:
        """Process a book snapshot update and return {impulse, ema_ofi, ema_reprice_cancel, microprice_tilt}."""
        bids = strip_own_orders(book.bids, own_yes_bids or {})[: self.levels]
        asks = strip_own_orders(book.asks, own_yes_asks or {})[: self.levels]
        cur_bids = {lvl.price: lvl.quantity for lvl in bids}
        cur_asks = {lvl.price: lvl.quantity for lvl in asks}
        bb = bids[0].price if bids else None
        ba = asks[0].price if asks else None

        if self._last_ts is None:
            self._prev_bids, self._prev_asks = cur_bids, cur_asks
            self._prev_bb, self._prev_ba = bb, ba
            self._last_ts = book.ts_s
            mp = microprice(book, own_yes_bids=own_yes_bids, own_yes_asks=own_yes_asks)
            mid = book.midpoint
            return {
                "impulse": 0.0,
                "ema_ofi": 0.0,
                "ema_reprice_cancel": 0.0,
                "microprice_tilt": (mp - mid) if (mp is not None and mid is not None) else 0.0,
            }

        dt_s = max(0.0, book.ts_s - self._last_ts)
        decay = math.exp(-math.log(2.0) * dt_s / self.halflife_s)

        raw_ofi = 0.0
        reprice_cancel = 0.0
        bid_prices = sorted(set(cur_bids) | set(self._prev_bids), reverse=True)[: self.levels + 2]
        for rank, p in enumerate(bid_prices):
            prev_q = self._prev_bids.get(p, 0.0)
            cur_q = cur_bids.get(p, 0.0)
            dq = cur_q - prev_q
            if self._prev_bb is not None and abs(p - self._prev_bb) < 1e-9 and dq < 0 and trade_sell_qty > 0:
                dq = min(0.0, dq + trade_sell_qty)
            w = 1.0 / (1.0 + rank)
            raw_ofi += w * dq
            if prev_q > 0 and cur_q == 0 and (self._prev_bb is not None and p >= self._prev_bb - 0.015):
                reprice_cancel -= w * prev_q

        ask_prices = sorted(set(cur_asks) | set(self._prev_asks))[: self.levels + 2]
        for rank, p in enumerate(ask_prices):
            prev_q = self._prev_asks.get(p, 0.0)
            cur_q = cur_asks.get(p, 0.0)
            dq = cur_q - prev_q
            if self._prev_ba is not None and abs(p - self._prev_ba) < 1e-9 and dq < 0 and trade_buy_qty > 0:
                dq = min(0.0, dq + trade_buy_qty)
            w = 1.0 / (1.0 + rank)
            raw_ofi -= w * dq
            if prev_q > 0 and cur_q == 0 and (self._prev_ba is not None and p <= self._prev_ba + 0.015):
                reprice_cancel += w * prev_q

        imp = self._compress(raw_ofi)
        rc_imp = self._compress(reprice_cancel)
        self.ema_ofi = decay * self.ema_ofi + imp
        self.ema_reprice_cancel = decay * self.ema_reprice_cancel + rc_imp
        self.last_impulse = imp

        self._prev_bids, self._prev_asks = cur_bids, cur_asks
        self._prev_bb, self._prev_ba = bb, ba
        self._last_ts = book.ts_s

        mp = microprice(book, own_yes_bids=own_yes_bids, own_yes_asks=own_yes_asks)
        mid = book.midpoint
        return {
            "impulse": imp,
            "ema_ofi": self.ema_ofi,
            "ema_reprice_cancel": self.ema_reprice_cancel,
            "microprice_tilt": (mp - mid) if (mp is not None and mid is not None) else 0.0,
        }


@dataclass
class FeedValidityGuard:
    """Port of monte's feed-validity & crossed-book kill-switch.

    If the model/sharp feed goes stale, the Kalshi book crosses/widens past max_spread,
    or OFI/microprice toxicity breaches threshold against our side, immediately triggers cancel_all.
    """
    max_sharp_age_s: float = 30.0
    max_book_age_s: float = 15.0
    max_spread: float = 0.06
    ofi_cancel_threshold: float = 12.0   # |compressed EMA OFI| pulling against our resting side
    tilt_cancel_threshold: float = 0.008  # 0.8c adverse microprice tilt

    def check(self, now_s: float, book: OrderBookState, sharp_ts_s: float | None) -> tuple[bool, str]:
        if book.is_crossed:
            return False, "book_crossed"
        if book.best_bid is None or book.best_ask is None:
            return False, "one_sided_book"
        if (book.spread or 1.0) > self.max_spread + 1e-9:
            return False, "spread_too_wide"
        if (now_s - book.ts_s) > self.max_book_age_s:
            return False, "kalshi_book_stale"
        if sharp_ts_s is None or (now_s - sharp_ts_s) > self.max_sharp_age_s:
            return False, "sharp_feed_stale"
        return True, "ok"

    def side_is_toxic(self, side: str, ofi_metrics: dict[str, float]) -> tuple[bool, str]:
        """Return (True, reason) if microstructure signals competing MMs retreating against `side`."""
        ema = ofi_metrics.get("ema_ofi", 0.0)
        tilt = ofi_metrics.get("microprice_tilt", 0.0)
        if side.upper() == "YES":
            if ema <= -self.ofi_cancel_threshold:
                return True, f"adverse_ofi_yes({ema:.1f})"
            if tilt <= -self.tilt_cancel_threshold:
                return True, f"adverse_microprice_yes({tilt:+.4f})"
        else:
            if ema >= self.ofi_cancel_threshold:
                return True, f"adverse_ofi_no({ema:.1f})"
            if tilt >= self.tilt_cancel_threshold:
                return True, f"adverse_microprice_no({tilt:+.4f})"
        return False, "clean"
