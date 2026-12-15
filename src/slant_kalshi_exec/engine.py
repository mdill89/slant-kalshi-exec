"""Event-driven Kalshi HFT Quoter + Aggressor + OrderManager ported from mdill89/monte.

Strictly PAPER-ONLY / read-only venue access (no signing or live order endpoints).
Architecture mirrors monte's production crates:
  - OrderManager (monte/crates/execution/src/manager.rs):
      Full order lifecycle, O(1) per-ticker active index, fill-after-cancel accounting,
      and in-flight IOC position reservation.
  - Quoter (monte/crates/actors/src/quoter.rs):
      Post-only multi-level resting ladder with hysteresis (`prop_maintain` cancels tight
      before adverse fills, wider re-quote preserves queue priority), inventory `skewed_edges`,
      per-market lane overrides, and instant microstructure OFI/microprice toxicity cancel.
  - Aggressor (monte/crates/actors/src/aggressor.rs):
      IOC taker sniping whenever a stale Kalshi ask crosses below `fair - taker_fee - min_edge`.
  - StrategyEngine (monte/crates/strategy/src/engine.rs):
      Sub-second event loop reacting immediately to Kalshi orderbook updates, trades,
      model/sharp fair ticks, and external news/lineup/injury kill-switches.
"""
from __future__ import annotations

import enum
import math
from dataclasses import dataclass, field
from typing import Any

from .fees import calc_fee_dollars, fast_fee_rate
from .microstructure import FeedValidityGuard, OrderBookState, PassiveOFITracker, microprice


class OrderStatus(str, enum.Enum):
    PENDING_SUBMIT = "pending_submit"
    RESTING = "resting"
    PENDING_CANCEL = "pending_cancel"
    FILLED = "filled"
    CANCELED = "canceled"
    REJECTED = "rejected"


class StrategyMode(str, enum.Enum):
    NORMAL = "normal"
    REDUCE_ONLY = "reduce_only"
    PAUSED = "paused"
    STOPPED = "stopped"

    @property
    def allows_only_cancels(self) -> bool:
        return self in (StrategyMode.PAUSED, StrategyMode.STOPPED)


@dataclass
class LiveOrder:
    order_id: int
    ticker: str
    side: str               # "YES" or "NO" (always a BUY on that binary side, at price in 0.01..0.99)
    price: float            # dollars (0.01..0.99)
    quantity: int           # original contracts
    remaining: int          # unfilled contracts
    post_only: bool
    is_ioc: bool
    fee_type: str
    fee_multiplier: float
    created_ts: float
    status: OrderStatus = OrderStatus.PENDING_SUBMIT
    filled_qty: int = 0
    total_fee_usd: float = 0.0
    cancel_reason: str | None = None


@dataclass(frozen=True)
class OrderIntent:
    kind: str               # "submit_limit", "submit_ioc", "cancel"
    ticker: str
    side: str = "YES"
    price: float = 0.0
    quantity: int = 0
    post_only: bool = True
    order_id: int | None = None
    reason: str = ""


@dataclass(frozen=True)
class FillEvent:
    ts_s: float
    order_id: int
    ticker: str
    side: str
    price: float
    quantity: int
    fee_usd: float
    is_maker: bool
    fair_at_fill: float
    mid_at_fill: float


@dataclass(frozen=True)
class MarketConfig:
    """Per-market execution overrides (lets NHL lanes & NBA thin props customize risk/fees cleanly)."""
    fee_type: str = "quadratic"
    fee_multiplier: float = 1.0
    max_position: int | None = None
    clip_contracts: int | None = None
    allowed_sides: tuple[str, ...] | None = None   # e.g. ("YES",) or ("NO",) for model-side-only lanes
    min_maker_edge: float | None = None
    min_taker_edge: float | None = None
    allow_taker: bool = True
    paused_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HFTConfig:
    tick_size: float = 0.01
    # Maker Quoter params (ported from monte Quoter)
    base_maker_edge: float = 0.018          # 1.8c target edge for resting bid
    prop_maintain: float = 0.55             # cancel immediately if remaining edge < prop_maintain * target
    prop_improve: float = 0.01              # min edge improvement (1c) required to move an already-safe resting order
    num_levels: int = 2                     # multi-level small clips reduce single-sweep adverse selection
    level_spacing: float = 0.01             # 1c spacing between resting levels
    clip_contracts: int = 25                # contracts per resting level
    post_only: bool = True
    # Inventory skew (monte skewed_edges): shade bid down as long YES position grows
    max_position: int = 150                 # max net contracts per market (+/-)
    inventory_skew_per_100: float = 0.012   # 1.2c fair-value shade per 100 net contracts held
    # Aggressor (IOC taker) params
    min_taker_edge: float = 0.020           # 2.0c net AFTER Kalshi taker fee
    max_ioc_clip: int = 50
    # Rate-limit & safety
    min_requote_interval_s: float = 0.25
    big_gap_threshold: float = 0.08         # NHL rule: >8c gap vs Kalshi mid -> halve size
    big_gap_mult: float = 0.50
    max_distance_from_ask: float = 0.06     # avoid dead stale bids >6c away from touch


class OrderManager:
    """Port of monte's `OrderManager`: tracks order states, positions, in-flight IOCs, and fills.

    Maintains an O(1) active-order index per ticker (`_active_by_ticker`) so high-frequency
    cancel/replace churn never degrades hot-path latency.
    """

    def __init__(self) -> None:
        self._next_id: int = 1
        self.orders: dict[int, LiveOrder] = {}
        self._active_by_ticker: dict[str, set[int]] = {}
        self.positions: dict[str, int] = {}      # net YES contracts (+long YES, -long NO)
        self.cash_flow: dict[str, float] = {}    # cumulative signed cash outlay
        self.fills: list[FillEvent] = []
        self.n_submits: int = 0
        self.n_cancels: int = 0
        self.cancel_reasons: dict[str, int] = {}

    def position(self, ticker: str) -> int:
        return self.positions.get(ticker, 0)

    def set_position(self, ticker: str, net_yes_contracts: int) -> None:
        """Hydrate initial net YES position (+long YES / -long NO) from an external ledger."""
        self.positions[ticker] = int(net_yes_contracts)

    def resting_orders(self, ticker: str, side: str | None = None) -> list[LiveOrder]:
        ids = self._active_by_ticker.get(ticker)
        if not ids:
            return []
        out = []
        for oid in ids:
            o = self.orders[oid]
            if side is not None and o.side != side:
                continue
            out.append(o)
        out.sort(key=lambda x: -x.price)
        return out

    def own_book_quantities(self, ticker: str) -> tuple[dict[float, float], dict[float, float]]:
        """Own resting orders mapped onto the YES book (YES bids + NO bids shown as YES asks)
        so `microprice(..., exclude_own_orders)` never reacts to our own quotes!"""
        yes_bids: dict[float, float] = {}
        yes_asks: dict[float, float] = {}
        ids = self._active_by_ticker.get(ticker)
        if not ids:
            return yes_bids, yes_asks
        for oid in ids:
            o = self.orders[oid]
            if o.status not in (OrderStatus.RESTING, OrderStatus.PENDING_CANCEL):
                continue
            if o.side == "YES":
                p = round(o.price, 4)
                yes_bids[p] = yes_bids.get(p, 0.0) + o.remaining
            else:
                p_ask = round(1.0 - o.price, 4)
                yes_asks[p_ask] = yes_asks.get(p_ask, 0.0) + o.remaining
        return yes_bids, yes_asks

    def in_flight_ioc_qty(self, ticker: str, side: str) -> int:
        ids = self._active_by_ticker.get(ticker)
        if not ids:
            return 0
        return sum(
            self.orders[oid].remaining for oid in ids
            if self.orders[oid].side == side and self.orders[oid].is_ioc
            and self.orders[oid].status == OrderStatus.PENDING_SUBMIT
        )

    def submit(self, intent: OrderIntent, *, fee_type: str, fee_multiplier: float, ts_s: float) -> LiveOrder:
        oid = self._next_id
        self._next_id += 1
        order = LiveOrder(
            order_id=oid,
            ticker=intent.ticker,
            side=intent.side,
            price=round(intent.price, 2),
            quantity=int(intent.quantity),
            remaining=int(intent.quantity),
            post_only=intent.post_only,
            is_ioc=(intent.kind == "submit_ioc"),
            fee_type=fee_type,
            fee_multiplier=fee_multiplier,
            created_ts=ts_s,
            status=OrderStatus.RESTING if intent.kind == "submit_limit" else OrderStatus.PENDING_SUBMIT,
        )
        self.orders[oid] = order
        self._active_by_ticker.setdefault(intent.ticker, set()).add(oid)
        self.n_submits += 1
        return order

    def cancel(self, order_id: int, reason: str = "") -> bool:
        o = self.orders.get(order_id)
        if o is None or o.status not in (OrderStatus.PENDING_SUBMIT, OrderStatus.RESTING):
            return False
        o.status = OrderStatus.CANCELED
        o.remaining = 0
        o.cancel_reason = reason
        if o.ticker in self._active_by_ticker:
            self._active_by_ticker[o.ticker].discard(order_id)
        self.n_cancels += 1
        if reason:
            self.cancel_reasons[reason] = self.cancel_reasons.get(reason, 0) + 1
        return True

    def apply_fill(self, order_id: int, qty: int, *, ts_s: float, fair_yes: float, mid_yes: float) -> FillEvent | None:
        o = self.orders.get(order_id)
        if o is None or qty <= 0:
            return None
        take = min(qty, o.remaining if o.remaining > 0 else qty)
        if take <= 0:
            return None
        is_maker = not o.is_ioc
        fee_usd = float(calc_fee_dollars(o.price, take, o.fee_type, o.fee_multiplier, maker=is_maker))
        o.filled_qty += take
        o.remaining = max(0, o.remaining - take)
        o.total_fee_usd += fee_usd
        if o.remaining == 0 and o.status in (OrderStatus.PENDING_SUBMIT, OrderStatus.RESTING, OrderStatus.PENDING_CANCEL):
            o.status = OrderStatus.FILLED
            if o.ticker in self._active_by_ticker:
                self._active_by_ticker[o.ticker].discard(order_id)

        signed_qty = take if o.side == "YES" else -take
        self.positions[o.ticker] = self.positions.get(o.ticker, 0) + signed_qty
        self.cash_flow[o.ticker] = self.cash_flow.get(o.ticker, 0.0) - (take * o.price + fee_usd)

        fair_side = fair_yes if o.side == "YES" else (1.0 - fair_yes)
        mid_side = mid_yes if o.side == "YES" else (1.0 - mid_yes)
        ev = FillEvent(
            ts_s=ts_s,
            order_id=order_id,
            ticker=o.ticker,
            side=o.side,
            price=o.price,
            quantity=take,
            fee_usd=fee_usd,
            is_maker=is_maker,
            fair_at_fill=fair_side,
            mid_at_fill=mid_side,
        )
        self.fills.append(ev)
        return ev


def round_down_tick(price: float, tick: float = 0.01) -> float:
    return round(math.floor((price + 1e-9) / tick) * tick, 2)


# Backward-compatible alias for soccer callers
_fast_fee_rate = fast_fee_rate


class KalshiHFTEngine:
    """Event-driven StrategyEngine combining monte's Quoter, Aggressor, Microprice, and PassiveOFI."""

    def __init__(
        self,
        cfg: HFTConfig = HFTConfig(),
        guard: FeedValidityGuard = FeedValidityGuard(),
        *,
        enable_ofi_guard: bool = True,
        enable_microprice_guard: bool = True,
        ofi_levels: int = 3,
        ofi_halflife_s: float = 15.0,
    ) -> None:
        self.cfg = cfg
        self.guard = guard
        self.enable_ofi_guard = enable_ofi_guard
        self.enable_microprice_guard = enable_microprice_guard
        self.ofi_levels = ofi_levels
        self.ofi_halflife_s = ofi_halflife_s
        self.om = OrderManager()
        self.mode: StrategyMode = StrategyMode.NORMAL
        self.ofi: dict[str, PassiveOFITracker] = {}
        self.fair_yes: dict[str, tuple[float, float]] = {}   # ticker -> (fair_yes, sharp_ts_s)
        self.market_cfg: dict[str, MarketConfig] = {}
        self.fee_meta: dict[str, tuple[str, float]] = {}     # backward-compatible mirror
        self.last_book: dict[str, OrderBookState] = {}
        self.last_quote_ts: dict[str, float] = {}

    def register_market(
        self,
        ticker: str,
        fee_type: str = "quadratic",
        fee_multiplier: float = 1.0,
        *,
        max_position: int | None = None,
        clip_contracts: int | None = None,
        allowed_sides: tuple[str, ...] | None = None,
        min_maker_edge: float | None = None,
        min_taker_edge: float | None = None,
        allow_taker: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        sides_norm = tuple(s.upper() for s in allowed_sides) if allowed_sides is not None else None
        prev = self.market_cfg.get(ticker)
        self.market_cfg[ticker] = MarketConfig(
            fee_type=fee_type,
            fee_multiplier=fee_multiplier,
            max_position=max_position,
            clip_contracts=clip_contracts,
            allowed_sides=sides_norm,
            min_maker_edge=min_maker_edge,
            min_taker_edge=min_taker_edge,
            allow_taker=allow_taker,
            paused_reason=prev.paused_reason if prev else None,
            metadata=dict(metadata or {}),
        )
        self.fee_meta[ticker] = (fee_type, fee_multiplier)
        if ticker not in self.ofi:
            self.ofi[ticker] = PassiveOFITracker(levels=self.ofi_levels, halflife_s=self.ofi_halflife_s, power=0.5)

    def pause_market(self, ticker: str, reason: str = "news_guard") -> list[OrderIntent]:
        """External kill-switch (e.g., DailyFaceoff goalie swap, NBA 15-min injury PDF shock)."""
        mc = self.market_cfg.get(ticker, MarketConfig())
        self.market_cfg[ticker] = MarketConfig(
            fee_type=mc.fee_type, fee_multiplier=mc.fee_multiplier,
            max_position=mc.max_position, clip_contracts=mc.clip_contracts,
            allowed_sides=mc.allowed_sides, min_maker_edge=mc.min_maker_edge,
            min_taker_edge=mc.min_taker_edge, allow_taker=mc.allow_taker,
            paused_reason=reason, metadata=mc.metadata,
        )
        return self._cancel_all(ticker, reason)

    def resume_market(self, ticker: str) -> None:
        mc = self.market_cfg.get(ticker)
        if mc is not None and mc.paused_reason is not None:
            self.market_cfg[ticker] = MarketConfig(
                fee_type=mc.fee_type, fee_multiplier=mc.fee_multiplier,
                max_position=mc.max_position, clip_contracts=mc.clip_contracts,
                allowed_sides=mc.allowed_sides, min_maker_edge=mc.min_maker_edge,
                min_taker_edge=mc.min_taker_edge, allow_taker=mc.allow_taker,
                paused_reason=None, metadata=mc.metadata,
            )

    def cancel_market(self, ticker: str, reason: str = "external_cancel", side: str | None = None) -> list[OrderIntent]:
        return self._cancel_all(ticker, reason, side=side.upper() if side else None)

    def on_sharp_fair_update(self, ticker: str, fair_yes: float, ts_s: float) -> list[OrderIntent]:
        """Instant reaction cycle when sharp-book / model fair value ticks."""
        self.fair_yes[ticker] = (float(fair_yes), ts_s)
        book = self.last_book.get(ticker)
        if book is None:
            return []
        return self._evaluate(ticker, book, now_s=ts_s, ofi_metrics=None, force_cancel_check=True)

    def on_book_update(self, book: OrderBookState, *, trade_buy_qty: float = 0.0,
                       trade_sell_qty: float = 0.0) -> list[OrderIntent]:
        """Instant reaction cycle on every Kalshi orderbook update."""
        tk = book.ticker
        if tk not in self.ofi:
            self.register_market(tk)
        self.last_book[tk] = book
        own_bids, own_asks = self.om.own_book_quantities(tk)
        metrics = self.ofi[tk].update(
            book, own_yes_bids=own_bids, own_yes_asks=own_asks,
            trade_buy_qty=trade_buy_qty, trade_sell_qty=trade_sell_qty,
        )
        return self._evaluate(tk, book, now_s=book.ts_s, ofi_metrics=metrics, force_cancel_check=False)

    def on_public_trade(self, ticker: str, yes_price: float, count: int, ts_s: float) -> list[FillEvent]:
        """Strict tape-through paper fill check (YES bid at P fills ONLY if yes_price < P)."""
        fills: list[FillEvent] = []
        if count <= 0:
            return fills
        fair_pair = self.fair_yes.get(ticker)
        book = self.last_book.get(ticker)
        fair_y = fair_pair[0] if fair_pair else yes_price
        mid_y = (book.midpoint if (book and book.midpoint is not None) else yes_price)
        no_price = round(1.0 - yes_price, 4)

        rem_qty = count
        for o in list(self.om.resting_orders(ticker)):
            if rem_qty <= 0:
                break
            crossed = (yes_price < o.price - 1e-9) if o.side == "YES" else (no_price < o.price - 1e-9)
            if crossed:
                fill_q = min(rem_qty, o.remaining)
                ev = self.om.apply_fill(o.order_id, fill_q, ts_s=ts_s, fair_yes=fair_y, mid_yes=mid_y)
                if ev:
                    fills.append(ev)
                    rem_qty -= fill_q
        return fills

    def _cancel_all(self, ticker: str, reason: str, side: str | None = None) -> list[OrderIntent]:
        intents: list[OrderIntent] = []
        for o in self.om.resting_orders(ticker, side=side):
            if self.om.cancel(o.order_id, reason=reason):
                intents.append(OrderIntent(kind="cancel", ticker=ticker, side=o.side, order_id=o.order_id, reason=reason))
        return intents

    def _evaluate(self, ticker: str, book: OrderBookState, *, now_s: float,
                  ofi_metrics: dict[str, float] | None, force_cancel_check: bool) -> list[OrderIntent]:
        intents: list[OrderIntent] = []
        if self.mode.allows_only_cancels:
            return self._cancel_all(ticker, "mode_paused")

        mc = self.market_cfg.get(ticker, MarketConfig())
        if mc.paused_reason is not None:
            return self._cancel_all(ticker, mc.paused_reason)

        fair_pair = self.fair_yes.get(ticker)
        if fair_pair is None:
            return self._cancel_all(ticker, "no_fair_value")
        fair_yes, sharp_ts = fair_pair

        ok, why = self.guard.check(now_s, book, sharp_ts)
        if not ok:
            return self._cancel_all(ticker, why)

        fee_type, fee_mult = mc.fee_type, mc.fee_multiplier
        max_pos = mc.max_position if mc.max_position is not None else self.cfg.max_position
        base_clip = mc.clip_contracts if mc.clip_contracts is not None else self.cfg.clip_contracts
        base_maker_edge = mc.min_maker_edge if mc.min_maker_edge is not None else self.cfg.base_maker_edge
        min_taker_edge = mc.min_taker_edge if mc.min_taker_edge is not None else self.cfg.min_taker_edge
        allowed_sides = mc.allowed_sides or ("YES", "NO")

        pos = self.om.position(ticker)
        skew = (pos / 100.0) * self.cfg.inventory_skew_per_100
        adj_fair_yes = max(0.01, min(0.99, fair_yes - skew))
        mid = book.midpoint or fair_yes
        size_mult = self.cfg.big_gap_mult if abs(fair_yes - mid) > self.cfg.big_gap_threshold else 1.0

        own_bids, own_asks = self.om.own_book_quantities(ticker)
        mp = microprice(book, own_yes_bids=own_bids, own_yes_asks=own_asks)
        if ofi_metrics is None:
            tr = self.ofi.get(ticker)
            ofi_metrics = {
                "ema_ofi": tr.ema_ofi if tr else 0.0,
                "microprice_tilt": (mp - mid) if (mp is not None) else 0.0,
            }

        # Cancel any resting orders on disallowed sides immediately
        for side in ("YES", "NO"):
            if side not in allowed_sides:
                intents.extend(self._cancel_all(ticker, "side_disallowed", side=side))

        # ------------------------------------------------------------------
        # 1. AGGRESSOR (IOC Taker Sniping when stale Kalshi ask is mispriced)
        # ------------------------------------------------------------------
        if mc.allow_taker:
            for side in allowed_sides:
                if side == "YES":
                    p_fair = adj_fair_yes
                    best_ask = book.best_ask
                    ask_qty = int(book.asks[0].quantity) if book.asks else 0
                    room = max_pos - pos - self.om.in_flight_ioc_qty(ticker, "YES")
                else:
                    p_fair = 1.0 - adj_fair_yes
                    best_ask = round(1.0 - book.best_bid, 4) if book.best_bid is not None else None
                    ask_qty = int(book.bids[0].quantity) if book.bids else 0
                    room = max_pos + pos - self.om.in_flight_ioc_qty(ticker, "NO")

                if best_ask is None or room <= 0 or ask_qty <= 0:
                    continue
                if self.mode == StrategyMode.REDUCE_ONLY and ((side == "YES" and pos >= 0) or (side == "NO" and pos <= 0)):
                    continue
                t_fee = fast_fee_rate(best_ask, fee_type, fee_mult, maker=False)
                net_taker_ev = p_fair - best_ask - t_fee
                if net_taker_ev >= min_taker_edge:
                    qty = min(max(1, int(self.cfg.max_ioc_clip * size_mult)), room, ask_qty)
                    if qty > 0:
                        intent = OrderIntent(
                            kind="submit_ioc", ticker=ticker, side=side, price=best_ask,
                            quantity=qty, post_only=False, reason=f"aggressor_ev({net_taker_ev:.3f})",
                        )
                        o = self.om.submit(intent, fee_type=fee_type, fee_multiplier=fee_mult, ts_s=now_s)
                        self.om.apply_fill(o.order_id, qty, ts_s=now_s, fair_yes=fair_yes, mid_yes=mid)
                        intents.append(intent)
                        pos = self.om.position(ticker)

        # ------------------------------------------------------------------
        # 2. QUOTER (Post-Only Maker with Hysteresis + OFI/Microprice Guard)
        # ------------------------------------------------------------------
        for side in allowed_sides:
            p_fair = adj_fair_yes if side == "YES" else (1.0 - adj_fair_yes)
            best_ask_side = book.best_ask if side == "YES" else (round(1.0 - book.best_bid, 4) if book.best_bid else None)
            if best_ask_side is None:
                intents.extend(self._cancel_all(ticker, "missing_ask", side=side))
                continue

            toxic = False
            tox_reason = ""
            if self.enable_ofi_guard or self.enable_microprice_guard:
                chk_metrics = {
                    "ema_ofi": ofi_metrics.get("ema_ofi", 0.0) if self.enable_ofi_guard else 0.0,
                    "microprice_tilt": ofi_metrics.get("microprice_tilt", 0.0) if self.enable_microprice_guard else 0.0,
                }
                toxic, tox_reason = self.guard.side_is_toxic(side, chk_metrics)
            if toxic:
                intents.extend(self._cancel_all(ticker, tox_reason, side=side))
                continue

            room = (max_pos - pos) if side == "YES" else (max_pos + pos)
            if room <= 0 or (self.mode == StrategyMode.REDUCE_ONLY and ((side == "YES" and pos >= 0) or (side == "NO" and pos <= 0))):
                intents.extend(self._cancel_all(ticker, "position_limit", side=side))
                continue

            m_fee = fast_fee_rate(max(0.01, min(0.99, p_fair)), fee_type, fee_mult, maker=True)
            req_edge = base_maker_edge + m_fee
            maintain_edge = self.cfg.prop_maintain * base_maker_edge + m_fee

            # Step 2a: Tight HYSTERESIS CANCEL check on every existing resting order
            existing = self.om.resting_orders(ticker, side=side)
            kept: list[LiveOrder] = []
            for o in existing:
                cur_edge = p_fair - o.price
                crosses_ask = self.cfg.post_only and (o.price >= best_ask_side - 1e-9)
                if cur_edge < maintain_edge or crosses_ask:
                    reason = "post_only_cross" if crosses_ask else f"edge_eroded({cur_edge:.3f}<{maintain_edge:.3f})"
                    if self.om.cancel(o.order_id, reason=reason):
                        intents.append(OrderIntent(kind="cancel", ticker=ticker, side=side, order_id=o.order_id, reason=reason))
                else:
                    kept.append(o)

            # Throttle new submissions (never throttle cancels!)
            if not force_cancel_check and (now_s - self.last_quote_ts.get(ticker, -1e9)) < self.cfg.min_requote_interval_s:
                continue

            # Step 2b: Desired multi-level ladder (strictly below best_ask_side)
            top_px = round_down_tick(min(p_fair - req_edge, best_ask_side - self.cfg.tick_size), self.cfg.tick_size)
            if top_px < 0.02 or top_px > 0.98:
                continue

            if best_ask_side - top_px > self.cfg.max_distance_from_ask + 1e-9:
                continue

            clip = max(1, int(base_clip * size_mult))
            desired_prices = [
                round(top_px - lvl * self.cfg.level_spacing, 2)
                for lvl in range(self.cfg.num_levels)
                if (top_px - lvl * self.cfg.level_spacing) >= 0.02
            ]

            kept_prices = set()
            for o in kept:
                if o.price in desired_prices or (top_px - o.price) <= (self.cfg.num_levels * self.cfg.level_spacing + self.cfg.prop_improve):
                    kept_prices.add(o.price)
                else:
                    if self.om.cancel(o.order_id, reason="stale_level"):
                        intents.append(OrderIntent(kind="cancel", ticker=ticker, side=side, order_id=o.order_id, reason="stale_level"))

            open_qty = sum(o.remaining for o in self.om.resting_orders(ticker, side=side))
            for px in desired_prices:
                if px in kept_prices:
                    continue
                q_sub = min(clip, room - open_qty)
                if q_sub <= 0:
                    break
                intent = OrderIntent(
                    kind="submit_limit", ticker=ticker, side=side, price=px,
                    quantity=q_sub, post_only=self.cfg.post_only, reason="quote_ladder",
                )
                self.om.submit(intent, fee_type=fee_type, fee_multiplier=fee_mult, ts_s=now_s)
                intents.append(intent)
                open_qty += q_sub
                self.last_quote_ts[ticker] = now_s

        return intents
