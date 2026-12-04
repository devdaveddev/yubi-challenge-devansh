"""Every engine hyper-parameter in one place, with a sentence on what it controls.

All values are set once, a priori. None of them is tuned on the test window.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EngineConfig:
    # --- walk-forward split (fractions of the horizon) -----------------------
    warmup_days: int = 40  # state burn-in before any training sample is used
    train_frac: float = 0.52  # base + GBM + uncertainty are fit on [0, train)
    gbm_frac_of_train: float = 0.75  # GBM on the first 75%, sigma-model on the rest
    calib_frac: float = 0.12  # conformal burn-in after training; evaluation starts after it

    # --- residual state / graph (layer 3) ------------------------------------
    tau_self: float = 60.0  # days for a bond's own trade info to lose ~63% weight
    tau_neighbour: float = 40.0  # same, for information borrowed from peers
    own_strength: float = 3.0  # own fresh trade counts as 3 peer observations
    prior_strength: float = 0.5  # pseudo-observations pulling toward the matrix price
    age_cap: float = 250.0  # staleness (days) beyond which nothing more is lost

    # --- robustness (layer 0) ------------------------------------------------
    k_clip: float = 2.0  # Huber clip of an accepted print's innovation, in sigmas
    k_reject: float = 5.0  # |innovation| > k_reject sigma => print rejected
    mkt_eta: float = 0.5  # how much of today's median market move is absorbed
    mkt_clip_bps: float = 25.0  # cap on a single day's market-factor move
    mkt_min_prints: int = 3  # need this many prints in a bucket to move its factor

    # --- credit events -------------------------------------------------------
    contagion_beta: float = 0.3  # share of an issuer's repricing passed to graph peers
    tau_event: float = 20.0  # days for event adjustments / event variance to decay
    event_var_mult: float = 0.5  # event std added = mult * |repricing|

    # --- conformal (layer 5) -------------------------------------------------
    alpha: float = 0.10  # headline miscoverage: 90% intervals
    alpha_grid: tuple = (0.5, 0.3, 0.2, 0.1, 0.05)  # levels tracked for the calibration curve
    aci_gamma: float = 0.005  # adaptive-conformal step size
    conformal_tau: float = 60.0  # days; recency weighting of calibration scores
    conformal_max_scores: int = 3000  # per bucket ring buffer
    conformal_cap_level: float = 0.99  # quantile used as the stand-in when ACI asks for an infinite interval

    # --- ML correction (layer 4) ---------------------------------------------
    gbm_params: dict = field(default_factory=lambda: dict(
        loss="squared_error", max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
        min_samples_leaf=40, l2_regularization=1.0, random_state=0, early_stopping=False))
