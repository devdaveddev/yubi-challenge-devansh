"""Value of information: which bond should the desk get a fresh quote or RFQ on next?

If bond k printed today, three things would happen:
  * k's own information becomes fresh:  own weight -> own_strength, staleness -> 0
  * each graph neighbour j gains W_jk * (1 - recency_k) effective observations
  * every affected bond's epistemic variance kappa^2/(prior + n_eff) falls

Score(k) = sum over affected bonds j of (variance reduction at j) x (notional weight of j),
reported in bps^2 x INR crore. Because the uncertainty model is closed-form, this
is exact under the model and costs one sparse pass over the graph. No re-simulation
is needed.
"""
from __future__ import annotations

import numpy as np


def value_of_information(engine, top: int = 10) -> list[dict]:
    cfg, md, unc = engine.cfg, engine.md, engine.unc
    snap = engine.snapshot()
    st, d = engine.state, engine.day
    own = st.own_weight(d, cfg.own_strength, cfg.tau_self)
    rec = st.neighbour_recency(d, cfg.tau_neighbour)
    n_eff = snap.n_eff
    weight = md.bond_size / md.bond_size.sum()
    k2, p = unc.kappa ** 2, unc.prior

    # Gain for neighbours j of k:  dn_jk = W_jk * (1 - rec_k)
    G = engine.W.multiply((1.0 - rec)[None, :]).tocsc()
    scores = np.zeros(md.n_bonds)
    for k in range(md.n_bonds):
        rows = G.indices[G.indptr[k]:G.indptr[k + 1]]
        dn = G.data[G.indptr[k]:G.indptr[k + 1]]
        nb_gain = np.sum(weight[rows] * k2 * (1 / (p + n_eff[rows]) - 1 / (p + n_eff[rows] + dn)))
        dn_self = cfg.own_strength - own[k]
        self_gain = k2 * (1 / (p + n_eff[k]) - 1 / (p + n_eff[k] + dn_self)) + \
            unc.rho ** 2 * min(snap.age[k], cfg.age_cap)
        scores[k] = nb_gain + weight[k] * self_gain
    scores[snap.tenor <= 0] = 0.0  # cannot quote a matured bond
    order = np.argsort(-scores, kind="stable")[:top]
    return [{
        "bond_id": md.bonds[k].bond_id, "issuer_id": md.bonds[k].issuer_id,
        "score": float(scores[k] * md.bond_size.sum()),
        "days_since_trade": None if not np.isfinite(snap.age[k]) else int(snap.age[k]),
        "neighbours_helped": int(G.indptr[k + 1] - G.indptr[k]),
    } for k in order]
