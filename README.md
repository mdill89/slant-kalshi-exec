# slant-kalshi-exec

Zero-external-dependency Python HFT microstructure, pickoff-guard, and paper/quoting execution library ported from `mdill89/monte` for Kalshi sports markets (**Soccer, NHL, NBA, CBB**).

Strictly **PAPER-ONLY / VENUE-AGNOSTIC** — contains no Kalshi authentication, signing, or live order endpoints.

## Core Modules

- `slant_kalshi_exec.fees` — Exact Kalshi quadratic / maker / combo fee schedules (`calc_fee_dollars`, `fast_fee_rate`).
- `slant_kalshi_exec.microstructure` — `OrderBookState` (parses `orderbook_fp.{yes,no}_dollars` and legacy cents), `microprice` (`exclude_own_orders`), Cont–Kukanov–Stoikov harmonic `PassiveOFITracker` (`reprice_cancel` + passive-only trade exclusion), and `FeedValidityGuard`.
- `slant_kalshi_exec.engine` — `OrderManager` ($O(1)$ active index + fill-after-cancel accounting), hysteresis `Quoter` (`prop_maintain`, `post_only`, multi-level clips, inventory `skewed_edges`), IOC `Aggressor`, per-market lane overrides (`allowed_sides`, `allow_taker`, `max_position`, `clip_contracts`), and external news kill-switch hooks (`pause_market`, `cancel_market`).
- `slant_kalshi_exec.diagnostics` — `AdverseSelectionTracker` measuring post-fill markout drift and post-cancel adverse moves saved by OFI/Microprice cancels.

## Install

```bash
pip install git+https://github.com/mdill89/slant-kalshi-exec.git
# or editable local checkout during development:
pip install -e ../slant-kalshi-exec
```
