"""Exact backward-induction solver for the same value-to-go problem as value_milp.py.

Because each action's quantity is a fixed function of the SoC, only a finite set of
SoCs is reachable from the starting states within K steps (a few hundred per stage
in practice). We enumerate them forward, then run the Bellman recursion backward:

    V_k(s) = max{ V_{k+1}(s),
                  (lam_k - c) q^d(s) + V_{k+1}(s - q^d(s)/eta_d),
                  V_{k+1}(s + eta_c q^c(s)) - (lam_k + c) q^c(s) }

This gives the same optimum as the MILP (checked in tests) in milliseconds, and
evaluates V at several starting SoCs in one pass.
"""

from __future__ import annotations

import numpy as np

from ..config import BatteryConfig

DECIMALS = 9  # SoCs equal to this many decimals (MWh) are merged


class ValueToGoDP:
    def __init__(self, battery: BatteryConfig):
        self.battery = battery

    def _moves(self, s: np.ndarray):
        b = self.battery
        P = b.p_max * b.dt
        qd = np.minimum(P, b.eta_d * np.maximum(s - b.soc_min, 0.0))
        qc = np.minimum(P, np.maximum(b.soc_max - s, 0.0) / b.eta_c)
        s_d = np.round(np.clip(s - qd / b.eta_d, b.soc_min, b.soc_max), DECIMALS)
        s_c = np.round(np.clip(s + b.eta_c * qc, b.soc_min, b.soc_max), DECIMALS)
        return qd, qc, s_d, s_c

    def values(self, prices: np.ndarray, states) -> np.ndarray:
        """V(s) for each starting SoC in `states` over the price path."""
        b = self.battery
        prices = np.asarray(prices, dtype=float)
        s0 = np.round(np.clip(np.asarray(states, dtype=float), b.soc_min, b.soc_max), DECIMALS)

        stages = [np.unique(s0)]
        for _ in range(len(prices)):
            s = stages[-1]
            _, _, s_d, s_c = self._moves(s)
            stages.append(np.unique(np.concatenate([s, s_d, s_c])))

        deg = b.degradation_cost
        V = np.zeros(len(stages[-1]))
        for k in range(len(prices) - 1, -1, -1):
            s, nxt = stages[k], stages[k + 1]
            qd, qc, s_d, s_c = self._moves(s)
            look = lambda x: V[np.searchsorted(nxt, x)]  # noqa: E731  (x is always in nxt)
            V = np.maximum.reduce([look(s),
                                   (prices[k] - deg) * qd + look(s_d),
                                   look(s_c) - (prices[k] + deg) * qc])
        return V[np.searchsorted(stages[0], s0)]

    def value(self, prices: np.ndarray, s0: float) -> float:
        return float(self.values(prices, [s0])[0])
