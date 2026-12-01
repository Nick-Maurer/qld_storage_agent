"""Bidder from the model document: bid prices are differences of the value-to-go.

Each interval t, with SoC s and forecast lam_hat[t, 0..K]:

  1. Quantities are fixed (discrete action space): full feasible power on each side.
         q^d = max_discharge_mw * dt,   q^c = max_charge_mw * dt     (grid MWh)
  2. Evaluate V_{t+1} over lam_hat[t, 1..K] at three SoCs:
         s - q^d / eta_d,   s,   s + eta_c q^c
     using either the document's MILP (backend="milp", solved with HiGHS or Gurobi)
     or the exact DP that solves the same problem much faster (backend="dp").
  3. Bid prices (Eqs. 1 and 2, plus throughput cost if set):
         p^d = (V(s) - V(s - q^d/eta_d)) / q^d + c_deg
         p^c = (V(s + eta_c q^c) - V(s)) / q^c - c_deg

If V is not concave in s (possible with the discrete action space), p^c can come out
above p^d. Then charging and discharging both beat idling for prices in [p^d, p^c],
and the better of the two switches at
         lam* = (V(s+) - V(s-) + c_deg (q^d - q^c)) / (q^d + q^c).
We bid p^d = lam* and p^c = lam* - tick, which is the exact best response and keeps
the packet valid (a single price can never clear both sides).
"""

from __future__ import annotations

from ..config import MARKET_CAP, MARKET_FLOOR, BatteryConfig
from ..types import BidBand, BidPacket, Forecast, State
from .base import Bidder
from .value_dp import ValueToGoDP
from .value_milp import ValueToGoMILP

TICK = 0.01       # $/MWh gap kept between the charge and discharge prices
MIN_Q_MWH = 1e-6  # below this a side is treated as unavailable
BACKENDS = ("milp", "dp")


class ValueToGoBidder(Bidder):
    def __init__(self, backend: str = "milp", mip_rel_gap: float = 1e-7,
                 time_limit: float | None = None, solver: str = "highs"):
        """backend: "milp" or "dp". solver: MILP solver, "highs" or "gurobi"."""
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        self.backend, self.mip_rel_gap, self.time_limit = backend, mip_rel_gap, time_limit
        self.solver = solver
        self.name = f"value_milp_{solver}" if backend == "milp" else "value_dp"
        self._solver = None
        self.last: dict = {}  # diagnostics from the most recent bid

    def reset(self) -> None:
        self._solver = None
        self.last = {}

    def _make_solver(self, battery: BatteryConfig):
        if self.backend == "dp":
            return ValueToGoDP(battery)
        return ValueToGoMILP(battery, self.mip_rel_gap, self.time_limit, solver=self.solver)

    def bid(self, state: State, forecast: Forecast) -> BidPacket:
        b, s = state.battery, state.soc_mwh
        if self._solver is None or self._solver.battery != b:
            self._solver = self._make_solver(b)
        future = forecast.price[1:]  # k = 1..K: V_{t+1} starts at the next interval
        deg = b.degradation_cost

        qd_mw, qc_mw = state.max_discharge_mw, state.max_charge_mw
        qd, qc = qd_mw * b.dt, qc_mw * b.dt
        has_d, has_c = qd > MIN_Q_MWH, qc > MIN_Q_MWH

        states = [s] + ([s - qd / b.eta_d] if has_d else []) + ([s + b.eta_c * qc] if has_c else [])
        vals = list(self._solver.values(future, states))
        v0 = vals.pop(0)
        v_minus = vals.pop(0) if has_d else v0
        v_plus = vals.pop(0) if has_c else v0

        p_d = (v0 - v_minus) / qd + deg if has_d else None
        p_c = (v_plus - v0) / qc - deg if has_c else None

        crossed = has_d and has_c and p_c >= p_d
        if crossed:
            p_d = (v_plus - v_minus + deg * (qd - qc)) / (qd + qc)
            p_c = p_d - TICK

        if p_d is not None:
            p_d = min(max(p_d, MARKET_FLOOR + TICK), MARKET_CAP)
        if p_c is not None:
            upper = p_d - TICK if p_d is not None else MARKET_CAP
            p_c = min(max(p_c, MARKET_FLOOR), upper)

        self.last = {"v_minus": v_minus, "v0": v0, "v_plus": v_plus,
                     "p_d": p_d, "p_c": p_c, "crossed": crossed}
        return BidPacket(
            discharge=[BidBand(p_d, qd_mw)] if has_d else [],
            charge=[BidBand(p_c, qc_mw)] if has_c else [],
        )

    def params(self) -> dict:
        p = {"backend": self.backend}
        if self.backend == "milp":
            p.update(solver=self.solver, mip_rel_gap=self.mip_rel_gap, time_limit=self.time_limit)
        return p
