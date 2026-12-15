"""Unit tests for slant-kalshi-exec shared HFT microstructure & execution engine."""
from decimal import Decimal

from slant_kalshi_exec import (
    AdverseSelectionTracker,
    BookLevel,
    FeedValidityGuard,
    HFTConfig,
    KalshiHFTEngine,
    OrderBookState,
    PassiveOFITracker,
    calc_fee_dollars,
    fast_fee_rate,
    microprice,
)


def _book(ticker: str, ts: float, bb: float, bq: float, ba: float, aq: float) -> OrderBookState:
    return OrderBookState(
        ticker=ticker,
        ts_s=ts,
        bids=[BookLevel(bb, bq), BookLevel(round(bb - 0.01, 2), bq)],
        asks=[BookLevel(ba, aq), BookLevel(round(ba + 0.01, 2), aq)],
    )


def test_fee_schedules_match_exact_kalshi_rules():
    # Plain quadratic: $0 maker, 1.75c/ct taker at 50c
    assert calc_fee_dollars(0.50, 100, "quadratic", 1.0, maker=True) == Decimal("0.00")
    assert calc_fee_dollars(0.50, 100, "quadratic", 1.0, maker=False) == Decimal("1.75")
    assert fast_fee_rate(0.50, "quadratic", 1.0, maker=True) == 0.0
    assert abs(fast_fee_rate(0.50, "quadratic", 1.0, maker=False) - 0.0175) < 1e-9

    # Maker fee series (KXNHLGAME, KXNBAGAME, Top-5 soccer GAME)
    assert calc_fee_dollars(0.50, 100, "quadratic_with_maker_fees", 1.0, maker=True) == Decimal("0.44")
    assert abs(fast_fee_rate(0.50, "quadratic_with_maker_fees", 1.0, maker=True) - 0.0044) < 1e-9

    # Combo maker fee series
    assert calc_fee_dollars(0.50, 100, "quadratic_with_combo_maker_fees", 1.0, maker=True) == Decimal("0.88")


def test_microprice_own_order_exclusion_on_thin_prop_book():
    # Thin NBA prop book: 10 contracts on bid (all ours!) + 2 contracts behind at 0.49; 20 on ask at 0.51
    bk = OrderBookState(
        ticker="KXNBAPTS-TEST",
        ts_s=1.0,
        bids=[BookLevel(0.50, 10.0), BookLevel(0.49, 2.0)],
        asks=[BookLevel(0.51, 20.0)],
    )
    mp_raw = microprice(bk)
    mp_excl = microprice(bk, own_yes_bids={0.50: 10.0})
    assert mp_raw is not None and mp_excl is not None
    # Excluding our own 10-ct bid reveals the true underlying bid is only 2 contracts at 0.49!
    assert mp_excl < mp_raw - 0.008


def test_passive_ofi_triggers_before_sweep_and_ignores_trades():
    ofi = PassiveOFITracker(levels=3, halflife_s=15.0, power=0.5)
    b0 = OrderBookState("KXNHLSAVE-TEST", 0.0, [BookLevel(0.50, 100.0), BookLevel(0.49, 100.0)], [BookLevel(0.52, 100.0)])
    ofi.update(b0)

    # Trade fill of 100 contracts wipes 0.50 bid -> passive_only ignores trade removal!
    b1 = OrderBookState("KXNHLSAVE-TEST", 1.0, [BookLevel(0.49, 100.0)], [BookLevel(0.52, 100.0)])
    m_trade = ofi.update(b1, trade_sell_qty=100.0)
    assert abs(m_trade["impulse"]) < 1e-6

    # Competing MM cancels 100 contracts on best bid with ZERO trades -> bearish OFI spike!
    b2 = OrderBookState("KXNHLSAVE-TEST", 2.0, [BookLevel(0.48, 100.0)], [BookLevel(0.52, 100.0)])
    m_pull = ofi.update(b2)
    assert m_pull["ema_ofi"] < -5.0
    assert m_pull["ema_reprice_cancel"] < -5.0


def test_per_market_overrides_allowed_sides_allow_taker_and_news_pause():
    cfg = HFTConfig(base_maker_edge=0.02, clip_contracts=25, max_position=100, min_taker_edge=0.02)
    guard = FeedValidityGuard(max_sharp_age_s=60.0, max_book_age_s=15.0, ofi_cancel_threshold=8.0, tilt_cancel_threshold=0.008)
    eng = KalshiHFTEngine(cfg=cfg, guard=guard)

    # NHL saves lane: maker-only (allow_taker=False), YES side only, clip=10, max_position=50
    eng.register_market(
        "KXNHLSAVE-TEST",
        fee_type="quadratic",
        max_position=50,
        clip_contracts=10,
        allowed_sides=("YES",),
        allow_taker=False,
    )
    # 6c gap (< 8c big_gap_threshold) -> full clip=10, no IOC taker
    eng.on_sharp_fair_update("KXNHLSAVE-TEST", 0.62, ts_s=1.0)
    intents = eng.on_book_update(_book("KXNHLSAVE-TEST", 1.0, 0.55, 80.0, 0.57, 80.0))

    assert not any(i.kind == "submit_ioc" for i in intents)
    submits = [i for i in intents if i.kind == "submit_limit"]
    assert len(submits) == 2
    assert all(i.side == "YES" and i.quantity == 10 for i in submits)

    # DailyFaceoff goalie swap -> pause_market immediately cancels ALL resting orders
    cancels = eng.pause_market("KXNHLSAVE-TEST", reason="dailyfaceoff_goalie_swap")
    assert len(cancels) == 2
    assert all(c.reason == "dailyfaceoff_goalie_swap" for c in cancels)
    assert eng.om.resting_orders("KXNHLSAVE-TEST") == []

    # Subsequent book ticks stay flat while paused
    assert eng.on_book_update(_book("KXNHLSAVE-TEST", 2.0, 0.55, 80.0, 0.57, 80.0)) == []

    # Resume with 10c gap (> 8c big_gap_threshold) -> NHL big_gap_mult halves clip to 5!
    eng.resume_market("KXNHLSAVE-TEST")
    resumed = [i for i in eng.on_sharp_fair_update("KXNHLSAVE-TEST", 0.66, ts_s=3.0) if i.kind == "submit_limit"]
    assert len(resumed) == 2 and all(i.quantity == 5 for i in resumed)


def test_adverse_selection_tracker_measures_saved_cancel_drift():
    tr = AdverseSelectionTracker(horizon_s=30.0)
    tr.record_cancel(ts_s=10.0, ticker="T1", side="YES", reason="adverse_ofi_yes(-14.0)", mid_yes=0.52)
    tr.record_fill(ts_s=10.0, ticker="T1", side="YES", price=0.51, quantity=10, mid_yes=0.52, is_maker=True)

    # 35s later, market dropped from 0.52 to 0.48 -> cancel saved +4.0c, fill suffered -4.0c drift!
    tr.mark_mid("T1", 0.48, ts_s=45.0)
    s = tr.summary()
    assert s["n_cancels_marked"] == 1
    assert abs(s["avg_cancel_saved_c"] - 4.0) < 1e-6
    assert s["pct_cancels_protective"] == 100.0
    assert abs(s["avg_maker_fill_drift_c"] - (-4.0)) < 1e-6
