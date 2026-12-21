"""
Risk scores without look-ahead (landmark evaluation).

The piece-wise Cox model summarises each time-dependent covariate per stage over the whole
stage (maximum of the cumulative tests and vaccination, mean of the stringency index). A
survival curve built from these summaries uses, at day t, covariate values observed after t.

Here the risk at day t is computed only from what is known at t (the landmark):

  x_i(t, stage 1) = summary over the stage-1 days <= t
  x_i(t, stage 2) = summary over the stage-2 days <= t            if t is in stage 2,
                    the stage-1 summary at t carried forward        otherwise.

With the cumulative hazard of the fold's model (never trained on country i),

  H_{i,t}(u) = exp(eta_i(t,1)) * H0_1(u) + exp(eta_i(t,2)) * H0_2(u),

where H0_1 / H0_2 are the parts of the baseline cumulative hazard in stage 1 / stage 2, two
scores are available at day t:

  backward  R_i(t, k) = 1 - exp(-[H_{i,t}(t) - H_{i,t}(t - k)])      (the score of the paper)
  forward   P_i(t, h) = 1 - exp(-[H_{i,t}(t + h) - H_{i,t}(t)])      P(RED in (t, t+h] | no RED at t)

``lookahead=True`` keeps the full-stage summaries for every t, which reproduces the curves of
``run_loocv`` (used as a check and as the reference).

Each object exposes ``risk(last, k)`` and ``risk_matrix(last, k_values)`` so that it can be
used in place of a survival curve by ``src.alert_threshold``.
"""
from typing import Sequence

import numpy as np
import pandas as pd

MAX_COLS = ["total_tests_per_thousand", "people_fully_vaccinated_per_hundred"]
MEAN_COLS = ["stringency_index"]
TDP_COLS = MAX_COLS + MEAN_COLS


class LandmarkRisk:
    def __init__(self, fold: dict, cut: int = 561, lookahead: bool = False, horizon_max: int = 400):
        self.cut = cut
        params = fold["params"]
        cols = fold["feature_cols"]
        tdp = fold["tdp_test"].sort_values("days")
        idp = fold["idp_test"].iloc[0]
        days = tdp["days"].to_numpy()
        self.T = int(max(days.max(), idp["duration"]))       # last day of follow-up
        grid = np.arange(0, self.T + 1)

        # summaries known at day t, per stage (forward-filled after the last data day)
        known = {}
        for stage, sel in ((1, days < cut), (2, days >= cut)):
            part = tdp[sel].set_index("days")[TDP_COLS]
            if len(part) == 0:
                known[stage] = None
                continue
            agg = pd.DataFrame(index=part.index)
            for c in MAX_COLS:
                agg[c] = part[c].cummax()
            for c in MEAN_COLS:
                agg[c] = part[c].expanding().mean()
            known[stage] = agg.reindex(grid).ffill()
        s1 = known[1]
        s2 = known[2] if known[2] is not None else s1        # no stage-2 data: carry forward
        in2 = (grid >= cut)[:, None]
        if lookahead:
            last1 = s1.iloc[-1].to_numpy()
            last2 = s2.iloc[-1].to_numpy()
            v1 = np.tile(last1, (len(grid), 1))
            v2 = np.tile(last2, (len(grid), 1))
        else:
            v1 = s1.to_numpy()
            v2 = np.where(in2, s2.to_numpy(), v1)            # stage 2 not reached: carry forward

        static = {c: float(idp[c]) for c in cols if "::strata_" not in c}
        rows = []
        for stage, v in ((1, v1), (2, v2)):
            X = pd.DataFrame(index=grid, columns=cols, dtype=float)
            for c, val in static.items():
                X[c] = val
            for j, c in enumerate(TDP_COLS):
                X[f"{c}::strata_{stage}"] = v[:, j]
                X[f"{c}::strata_{3 - stage}"] = 0.0
            rows.append(X)
        scaler = fold["scaler"]
        eta = [pd.DataFrame(scaler.transform(X[cols]), columns=cols)[params.index].to_numpy()
               @ params.to_numpy() for X in rows]
        self.a = np.exp(eta[0])            # stage-1 hazard multiplier known at day t
        self.b = np.exp(eta[1])            # stage-2 hazard multiplier known at day t

        # baseline cumulative hazard on integer days, split by stage (time = cut is stage 1)
        bch = fold["bch"]
        times = bch.index.to_numpy(dtype=float)
        dH = np.diff(np.insert(bch.to_numpy(dtype=float), 0, 0.0))
        self.U = self.T + horizon_max + 1
        u = np.arange(0, self.U + 1)
        idx = np.searchsorted(times, u, side="right")
        H0 = np.concatenate([[0.0], np.cumsum(dH)])[idx]
        H0_cut = H0[min(cut, self.U)]
        self.H1 = np.where(u <= cut, H0, H0_cut)
        self.H2 = H0 - self.H1
        self.H1[0] = self.H2[0] = 0.0                 # S(u) = 1 for u <= 0

    def _H(self, t: np.ndarray, u: np.ndarray) -> np.ndarray:
        u = np.clip(u, 0, self.U)
        t = np.clip(t, 0, self.T)          # no covariate data after the end of follow-up
        return self.a[t] * self.H1[u] + self.b[t] * self.H2[u]

    def risk(self, last: int, k: int) -> np.ndarray:
        """Backward score R(t, k), t = 0 .. last."""
        t = np.arange(0, last + 1)
        return 1.0 - np.exp(-(self._H(t, t) - self._H(t, t - k)))

    def risk_matrix(self, last: int, k_values: Sequence[int]) -> np.ndarray:
        return np.array([self.risk(last, k).max() for k in k_values])

    def forward(self, last: int, h: int) -> np.ndarray:
        """Forward score P(t, h) = P(RED in (t, t + h] | no RED at t), t = 0 .. last."""
        t = np.arange(0, last + 1)
        return 1.0 - np.exp(-(self._H(t, t + h) - self._H(t, t)))

    def survival_full(self, u: np.ndarray) -> np.ndarray:
        """Survival curve with the covariates known at the end of follow-up (check)."""
        t = np.full_like(u, self.T)
        return np.exp(-self._H(t, u))
