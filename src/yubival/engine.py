"""The valuation engine: composes all layers and runs them day by day.

Fair spread of bond b on day t (bps over the G-sec curve):

    raw_b  = base(rating, sector, seniority, tenor, size)     layer 1  matrix grid
           + gbm(static + information features)                layer 4  ML correction
           + mkt[bucket_b]                                     layer 2  market factor
           + graph_signal_b                                    layer 3  comparables
           + event_b                                           credit-event contagion / floor
    spread = no_arbitrage_projection(raw)                      layer 6
    yield  = gsec(t, tenor_b) + spread / 1e4  ->  clean price via day-count conventions

    sigma_b^2 = aleatoric(bucket) + epistemic(n_eff, staleness) + event      layer 5a
    interval  = spread +/- Q_conformal(bucket, alpha_t) * sigma_b            layer 5b

Daily loop (identical in backtest and live use):
    1. advance_to(day)     apply rating actions, decay event effects
    2. snapshot()          price every bond from information strictly before today
    3. absorb trades       validate -> market move -> reject/clip -> update state
    4. conformal update    score the pre-trade intervals against accepted prints
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .arbitrage import ArbitrageProjector
from .base_model import BaseSpreadModel
from .config import EngineConfig
from .conformal import AdaptiveConformal
from .conventions import yield_from_clean
from .curve import CurveSet, ns_yield_rows
from .data import MarketData
from .domain import N_BUCKETS, rating_bucket
from .graph import ComparableGraph, propagate
from .residual_model import ResidualGBM, features
from .state import ResidualState
from .uncertainty import UncertaintyModel

# Trade status codes (recorded for every print)
ACCEPTED, REJECTED_OUTLIER, UNSOLVABLE, DUPLICATE, NOT_TRADABLE = 0, 1, 2, 3, 4
STATUS_NAMES = ["accepted", "rejected_outlier", "unsolvable_price", "duplicate", "not_tradable"]


@dataclass
class Snapshot:
    """Everything the engine believes about every bond at one moment (arrays of n_bonds)."""
    day: int
    tenor: np.ndarray
    rating: np.ndarray
    bucket: np.ndarray
    gsec: np.ndarray  # decimal yield
    base: np.ndarray
    gbm: np.ndarray
    mkt: np.ndarray
    signal: np.ndarray
    event: np.ndarray  # contagion + downgrade floor
    raw: np.ndarray  # pre-projection spread
    spread: np.ndarray  # projected spread (the published fair value)
    var_a: np.ndarray
    var_e: np.ndarray
    sigma: np.ndarray
    n_eff: np.ndarray
    neighbour_support: np.ndarray
    age: np.ndarray
    credit: np.ndarray  # credit-curve component before projection
    credit_pub: np.ndarray  # after no-arbitrage projection
    liquidity: np.ndarray  # bond-specific liquidity premium (size term + ML correction)

    @property
    def yld(self) -> np.ndarray:
        return self.gsec + self.spread * 1e-4


class ValuationEngine:
    def __init__(self, md: MarketData, cfg: EngineConfig = EngineConfig()):
        self.md, self.cfg = md, cfg
        D = md.n_days
        self.curves = CurveSet(md.gsec_quotes)
        self.n_train = int(cfg.train_frac * D)
        self.gbm_end = cfg.warmup_days + int(cfg.gbm_frac_of_train * (self.n_train - cfg.warmup_days))
        self.eval_start = self.n_train + int(cfg.calib_frac * D)
        if self.gbm_end - cfg.warmup_days < 20 or D - self.eval_start < 10:
            raise ValueError(f"horizon of {D} days is too short for warm-up ({cfg.warmup_days}d), "
                             "training, conformal burn-in and evaluation; use at least ~150 days")
        self.projector = ArbitrageProjector(md.bond_issuer, md.bond_seniority, md.remaining_tenor(0))
        self.base: BaseSpreadModel | None = None
        self.gbm: ResidualGBM | None = None
        self.unc: UncertaintyModel | None = None
        self.conformal: AdaptiveConformal | None = None
        self._prepare_trades()

    # ======================================================================= data prep
    def _prepare_trades(self) -> None:
        """Convert every print to a yield and a spread once, up front."""
        md, t = self.md, self.md.trades
        n = len(t)
        T = (md.bond_maturity_ord[t.bond] - md.date_ord[t.day]) / 365.0
        y = np.full(n, np.nan)
        for k in range(n):
            if T[k] <= 0:
                continue
            try:
                y[k] = yield_from_clean(md.bonds[t.bond[k]], md.dates[t.day[k]], float(t.clean_price[k]))
            except ValueError:
                pass
        self.trade_tenor = T
        self.trade_yield = y
        self.trade_spread = (y - ns_yield_rows(self.curves.params[t.day], T)) * 1e4
        self.trades_by_day = [np.empty(0, int)] * md.n_days
        days, starts = np.unique(t.day, return_index=True)
        ends = np.r_[starts[1:], len(t)]
        for d, s, e in zip(days, starts, ends):
            self.trades_by_day[d] = np.arange(s, e)
        # Rating history (issuer x day) from the action log.
        hist = np.zeros((md.n_days, len(md.issuers)), int)
        for d, i, notch in md.rating_actions:
            hist[d:, i] = notch
        self.rating_hist = hist

    # ======================================================================= state
    def reset(self, conformal: bool = False) -> None:
        md = self.md
        self.day = 0
        self.rating = self.rating_hist[0].copy()
        self._actions = [a for a in md.rating_actions if a[0] > 0]
        self._action_ptr = 0
        self.state = ResidualState.empty(md.n_bonds, N_BUCKETS)
        self.event_adj = np.zeros(md.n_bonds)  # contagion (part of the credit curve)
        self.event_floor = np.zeros(md.n_bonds)  # post-projection downgrade floor
        self.event_var = np.zeros(md.n_bonds)
        self.seen_ids: set[str] = set()
        self.graph = None
        self._live_innov: list[list[float]] = [[] for _ in range(N_BUCKETS)]  # live prints awaiting EOD market move
        self.conformal_start = self.n_train  # conformal learns only from post-training prints
        self._rebuild_graph()
        self.projection_enabled = True
        self.conformal = AdaptiveConformal(self.cfg.alpha_grid, N_BUCKETS, self.cfg.conformal_tau,
                                           self.cfg.aci_gamma, self.cfg.conformal_max_scores,
                                           self.cfg.conformal_cap_level) if conformal else None
        self._cache = None

    def _rebuild_graph(self, issuer: int | None = None) -> None:
        """Full build at reset; after a rating action only the issuer's sector block is rebuilt."""
        md = self.md
        if issuer is None or getattr(self, "graph", None) is None:
            self.graph = ComparableGraph(md.bond_issuer, md.bond_sector, md.bond_seniority,
                                         md.remaining_tenor(0), self.rating[md.bond_issuer])
            self.W = self.graph.W
        else:
            sector = md.bond_sector[np.flatnonzero(md.bond_issuer == issuer)[0]]
            self.W = self.graph.update_sector(sector, self.rating[md.bond_issuer])

    def advance_to(self, day: int) -> None:
        """Move the clock forward, decaying event effects and applying rating actions."""
        if day < self.day:
            raise ValueError("the engine clock cannot move backwards")
        steps = day - self.day
        if steps:
            self.close_day()
            self.event_adj *= np.exp(-steps / self.cfg.tau_event)
            self.event_floor *= np.exp(-steps / self.cfg.tau_event)
            self.event_var *= np.exp(-2 * steps / self.cfg.tau_event)
            self.day = day
            self._cache = None
        while self._action_ptr < len(self._actions) and self._actions[self._action_ptr][0] <= day:
            _, issuer, notch = self._actions[self._action_ptr]
            self.apply_rating_action(issuer, notch)
            self._action_ptr += 1

    # ======================================================================= pricing
    def snapshot(self, project: bool | None = None) -> Snapshot:
        """Price every bond from the current state. `project` defaults to
        self.projection_enabled (off during training passes, where only the state matters)."""
        if project is None:
            project = self.projection_enabled
        if project == self.projection_enabled and self._cache is not None:
            return self._cache
        md, cfg, st, d = self.md, self.cfg, self.state, self.day
        T = md.remaining_tenor(d)
        r = self.rating[md.bond_issuer]
        bkt = rating_bucket(r)
        age = st.age(d)
        age_c = np.minimum(age, cfg.age_cap)
        prop = propagate(self.W, st.m, st.own_weight(d, cfg.own_strength, cfg.tau_self),
                         st.neighbour_recency(d, cfg.tau_neighbour), cfg.prior_strength)
        base = self.base.predict(r, md.bond_sector, md.bond_seniority, T, md.bond_size)
        gbm = (self.gbm.predict(features(r, md.bond_sector, md.bond_seniority, T, md.bond_size,
                                         age_c, prop.n_eff, cfg.age_cap))
               if self.gbm is not None else np.zeros(md.n_bonds))
        mkt = st.mkt[bkt]
        # Split the spread into a credit curve (issuer default risk, subject to no-arbitrage)
        # and a bond-specific liquidity premium (size + ML correction, deliberately NOT
        # constrained: a small illiquid issue may rightly yield more than a longer liquid one).
        liquidity = self.base.size_term(md.bond_size) + gbm
        credit = base - self.base.size_term(md.bond_size) + mkt + prop.signal + self.event_adj
        event = self.event_adj + self.event_floor
        raw = credit + liquidity + self.event_floor
        var_a, var_e = self.unc.variances(bkt, prop.n_eff, age_c)
        var_e = var_e + self.event_var
        sigma = np.sqrt(var_a + var_e)
        credit_pub = self.projector.project(credit, 1.0 / sigma ** 2, T) if project else credit
        spread = credit_pub + liquidity + self.event_floor
        snap = Snapshot(d, T, r, bkt, self.curves(d, T), base, gbm, mkt, prop.signal, event,
                        raw, spread, var_a, var_e, sigma, prop.n_eff, prop.neighbour_support, age,
                        credit, credit_pub, liquidity)
        if project == self.projection_enabled:
            self._cache = snap
        return snap

    def influence_bound(self, snap: Snapshot | None = None) -> np.ndarray:
        """Max bps a single manipulated print on bond b can move ANY fair value (vs an honest print)."""
        snap = snap or self.snapshot()
        return 2 * self.cfg.k_clip * snap.sigma + 2 * self.cfg.mkt_eta * self.cfg.mkt_clip_bps

    # ======================================================================= credit events
    def apply_rating_action(self, issuer: int, notch: int) -> None:
        """Reprice on a rating action.

        Downgrade: the issuer reprices through its new rating; graph peers widen by
        contagion_beta x their edge-weighted share of that repricing; and a floor,
        added *after* the no-arbitrage projection, guarantees that no bond linked to
        the issuer publishes a lower spread (higher price) than before the event.
        Upgrade: no contagion, but uncertainty rises for a while (it is new information too).
        """
        old = int(self.rating[issuer])
        if notch == old:
            return
        cfg, md = self.cfg, self.md
        W_old = self.W
        snap_before = self.snapshot()
        before = snap_before.spread
        self.rating[issuer] = notch
        self._rebuild_graph(issuer)
        self._cache = None
        own = md.bond_issuer == issuer
        delta = np.where(own, self.snapshot(project=False).raw - snap_before.raw, 0.0)
        if notch > old:  # downgrade
            src = np.maximum(delta, 0.0)
            num = self.W @ src
            den = np.asarray(self.W.sum(axis=1)).ravel() + cfg.prior_strength
            contagion = np.where(own, 0.0, cfg.contagion_beta * num / den)
            self.event_adj += contagion
            self._cache = None
            after = self.snapshot().spread
            linked = own | (W_old[:, own].sum(axis=1).A1 > 0) | (self.W[:, own].sum(axis=1).A1 > 0)
            self.event_floor += np.where(linked, np.maximum(before - after, 0.0), 0.0)
            self.event_var += (cfg.event_var_mult * (np.abs(delta) + contagion)) ** 2
        else:  # upgrade
            self.event_var += (cfg.event_var_mult * np.abs(delta)) ** 2
        self._cache = None
        # A rating action is news: it must never make us MORE certain about the issuer.
        # Moving bucket (different calibrated noise / conformal multiplier) or gaining
        # fresh peers could narrow the interval, so top up event variance until the
        # published half-width (Q x sigma) is at least what it was before the action.
        after = self.snapshot()
        q_ratio = 1.0
        if self.conformal is not None:
            lvl = int(np.argmin(np.abs(np.asarray(cfg.alpha_grid) - cfg.alpha)))
            q_ratio = self.conformal.Q[lvl, snap_before.bucket] / self.conformal.Q[lvl, after.bucket]
        need = snap_before.sigma * np.maximum(q_ratio, 1.0)
        deficit = np.where(own, np.maximum(need ** 2 - after.sigma ** 2, 0.0), 0.0)
        if np.any(deficit > 0):
            self.event_var += deficit
            self._cache = None

    # ======================================================================= trades
    def absorb_prints(self, items: list[tuple[str, int, float]], record=None, market_move: bool = True) -> list[int]:
        """Fold same-day prints (trade_id, bond_idx, observed spread bps) into the state.
        Returns a status code per print. Shared by the backtest (whole day as one batch) and the
        live API (one print at a time, market_move=False: the market factor then moves once at
        end of day in close_day(), from the same clipped-median rule)."""
        cfg, st = self.cfg, self.state
        snap = self.snapshot()
        status = [ACCEPTED] * len(items)
        self.last_clipped = [False] * len(items)  # accepted but Huber-clipped (influence capped)
        valid = []
        for j, (tid, b, s_obs) in enumerate(items):
            if tid in self.seen_ids:
                status[j] = DUPLICATE
                continue
            self.seen_ids.add(tid)
            if not np.isfinite(s_obs):
                status[j] = UNSOLVABLE
            elif snap.tenor[b] <= 0:
                status[j] = NOT_TRADABLE
            else:
                valid.append(j)
        # 1) market move: clipped median innovation per bucket (robust to single prints)
        move = np.zeros(N_BUCKETS)
        if valid:
            bk = np.array([snap.bucket[items[j][1]] for j in valid])
            innov = np.array([items[j][2] - snap.raw[items[j][1]] for j in valid])
            if market_move:
                move = self._market_move([innov[bk == k] for k in range(N_BUCKETS)])
                st.mkt += move
            else:
                for k, e in zip(bk, innov):
                    self._live_innov[k].append(float(e))
        # Conformal learns from every solvable print, rejected ones included: in production
        # we cannot tell an honest-but-surprising print from a bad one, and leaving the
        # surprises out would make intervals too narrow exactly when the market moves.
        if self.conformal is not None and self.day >= self.conformal_start:
            for j in valid:
                b = items[j][1]
                self.conformal.update(int(snap.bucket[b]), self.day, abs(items[j][2] - snap.spread[b]) / snap.sigma[b])
        # 2) per print: reject far outliers, clip and absorb the rest
        for j in valid:
            tid, b, s_obs = items[j]
            k = snap.bucket[b]
            if abs(s_obs - snap.raw[b] - move[k]) > cfg.k_reject * snap.sigma[b]:
                status[j] = REJECTED_OUTLIER
                continue
            u_obs = s_obs - (snap.base[b] + snap.gbm[b] + st.mkt[k] + snap.event[b])
            self.last_clipped[j] = abs(u_obs - snap.signal[b]) > cfg.k_clip * snap.sigma[b]
            st.absorb(b, self.day, u_obs, snap.signal[b], cfg.k_clip * snap.sigma[b], cfg.tau_self)
            if record is not None:
                record(b, s_obs, u_obs, snap)
        self._cache = None
        return status

    def _market_move(self, innov_by_bucket) -> np.ndarray:
        """Clipped median innovation per rating bucket, scaled by mkt_eta (robust to single prints)."""
        cfg = self.cfg
        move = np.zeros(N_BUCKETS)
        for k, e in enumerate(innov_by_bucket):
            if len(e) >= cfg.mkt_min_prints:
                move[k] = cfg.mkt_eta * np.clip(np.median(e), -cfg.mkt_clip_bps, cfg.mkt_clip_bps)
        return move

    def close_day(self) -> None:
        """End of day for the live path: move the market factor from the day's buffered prints."""
        if any(self._live_innov):
            self.state.mkt += self._market_move([np.array(e) for e in self._live_innov])
            self._live_innov = [[] for _ in range(N_BUCKETS)]
            self._cache = None

    def ingest_trade(self, trade_id: str, bond_id: str, clean_price: float) -> str:
        """Live path: one print on the engine's current day."""
        b = self.md.bond_index[bond_id]
        spec, d = self.md.bonds[b], self.md.dates[self.day]
        try:
            y = yield_from_clean(spec, d, clean_price)
            s = (y - float(self.curves(self.day, [self.md.remaining_tenor(self.day)[b]])[0])) * 1e4
        except ValueError:
            s = float("nan")
        return STATUS_NAMES[self.absorb_prints([(trade_id, b, s)], market_move=False)[0]]

    def day_items(self, d: int) -> list[tuple[str, int, float]]:
        t = self.md.trades
        return [(t.trade_id[k], int(t.bond[k]), float(self.trade_spread[k])) for k in self.trades_by_day[d]]

    # ======================================================================= fitting
    def fit(self, verbose: bool = True) -> None:
        """Walk-forward fit on [0, n_train). Nothing after n_train is touched."""
        md, cfg = self.md, self.cfg
        t = md.trades
        log = print if verbose else (lambda *a, **k: None)

        # Layer 1: base grid on raw training prints (Huber handles outliers).
        tr = (t.day < self.n_train) & np.isfinite(self.trade_spread)
        r_tr = self.rating_hist[t.day[tr], md.bond_issuer[t.bond[tr]]]
        self.base = BaseSpreadModel.fit(r_tr, md.bond_sector[t.bond[tr]], md.bond_seniority[t.bond[tr]],
                                        self.trade_tenor[tr], md.bond_size[t.bond[tr]],
                                        self.trade_spread[tr], rating_bucket(r_tr))
        self.unc = UncertaintyModel.provisional(self.base.scale_by_bucket, cfg.prior_strength, cfg.age_cap)
        log(f"  base grid fit on {tr.sum()} prints; rating grid (bps): {np.round(self.base.rating_grid(), 0)}")

        # Layers 3+4: backfitting. Run the graph state, fit the GBM on what it misses,
        # rerun with the GBM in place and refit.
        for it in range(2):
            S = self._training_pass()
            fit_rows = (S["day"] >= cfg.warmup_days) & (S["day"] < self.gbm_end)
            self.gbm = ResidualGBM(cfg.gbm_params).fit(S["X"][fit_rows], S["target"][fit_rows])
            log(f"  backfit round {it + 1}: GBM fit on {fit_rows.sum()} prints")

        # Layer 5a: variance model on the held-out tail of training, with the final GBM.
        hold = S["day"] >= self.gbm_end
        resid = S["resid"][hold] - (self.gbm.predict(S["X"][hold]) - S["gbm_used"][hold])
        self.unc = UncertaintyModel.fit(resid, S["bucket"][hold], S["n_eff"][hold], S["age"][hold],
                                        cfg.prior_strength, cfg.age_cap)
        log(f"  uncertainty: sigma_aleatoric={np.round(self.unc.sigma_a, 1)} kappa={self.unc.kappa:.1f} "
            f"rho={self.unc.rho:.2f} (fit on {hold.sum()} held-out prints)")

    def _training_pass(self) -> dict:
        cfg = self.cfg
        self.reset()
        rows: dict[str, list] = {k: [] for k in ["day", "X", "target", "resid", "gbm_used", "bucket", "n_eff", "age"]}

        def record(b, s_obs, u_obs, snap):
            age_c = min(snap.age[b], cfg.age_cap)
            rows["day"].append(snap.day)
            rows["X"].append(features([snap.rating[b]], [self.md.bond_sector[b]], [self.md.bond_seniority[b]],
                                      [snap.tenor[b]], [self.md.bond_size[b]], [age_c], [snap.n_eff[b]],
                                      cfg.age_cap)[0])
            rows["target"].append(u_obs + snap.gbm[b] - snap.signal[b])
            rows["resid"].append(s_obs - snap.raw[b])
            rows["gbm_used"].append(snap.gbm[b])
            rows["bucket"].append(snap.bucket[b])
            rows["n_eff"].append(snap.n_eff[b])
            rows["age"].append(age_c)

        self.projection_enabled = False  # state updates use the raw model; skip projection for speed
        for d in range(self.n_train):
            self.advance_to(d)
            items = self.day_items(d)
            if items:
                self.absorb_prints(items, record)
        return {k: np.array(v) for k, v in rows.items()}
