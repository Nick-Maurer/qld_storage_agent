"""Value-to-go MILP from the model document (linearised form).

V(s) = max  sum_k  lam_k (w^d_k - w^c_k) - c_deg (w^d_k + w^c_k)

over a discrete action space {charge, idle, discharge}. Each action's quantity is
fixed by the SoC (full power, or whatever the energy limit allows):

    q^d_k = min(dt p_max, eta_d (s_k - s_min))      grid MWh delivered
    q^c_k = min(dt p_max, (s_max - s_k) / eta_c)    grid MWh drawn
    w^d_k = q^d_k x^d_k,  w^c_k = q^c_k x^c_k       (x binary)
    s_{k+1} = s_k - w^d_k / eta_d + eta_c w^c_k

The min() terms are linearised with binaries z and big-M, and the products w = q x
with the bounds from the document. With eta_d = 1, eta_c = eta, s_min = 0 and
c_deg = 0 this is exactly the document's formulation; the general form matches the
harness battery (battery.py), so the bid quantities are always feasible.
Terminal value V_{K+1} = 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from ..config import BatteryConfig

# Per-interval variable offsets inside a block of N_BLOCK columns.
QD, QC, WD, WC, XD, XC, ZD, ZC = range(8)
N_BLOCK = 8


@dataclass
class ValueSolution:
    value: float
    soc: np.ndarray        # (K+1,) SoC path, soc[0] = s0
    discharge: np.ndarray  # (K,) grid MWh discharged per interval
    charge: np.ndarray     # (K,) grid MWh charged per interval


SOLVERS = ("highs", "gurobi")


class ValueToGoMILP:
    """Solves V(s0) for a price path. The model is built once per horizon length.

    solver="highs" uses scipy's bundled HiGHS; solver="gurobi" needs gurobipy and a
    license (found through ~/gurobi.lic or GRB_LICENSE_FILE).
    """

    def __init__(self, battery: BatteryConfig, mip_rel_gap: float = 1e-7,
                 time_limit: float | None = None, solver: str = "highs",
                 threads: int | None = None):
        if solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}")
        self.battery, self.solver = battery, solver
        self.mip_rel_gap, self.time_limit, self.threads = mip_rel_gap, time_limit, threads
        self.options = {"mip_rel_gap": mip_rel_gap, "presolve": True}
        if time_limit is not None:
            self.options["time_limit"] = time_limit
        self._cache: dict[int, tuple] = {}
        self._grb_models: dict[int, tuple] = {}
        self._grb_env = None

    # Column indices: block k occupies [8k, 8k+8); SoC s_k (k = 0..K) follows all blocks.
    @staticmethod
    def _col(k: int, var: int) -> int:
        return N_BLOCK * k + var

    @staticmethod
    def _s(K: int, k: int) -> int:
        return N_BLOCK * K + k

    def _build(self, K: int):
        if K in self._cache:
            return self._cache[K]
        b = self.battery
        P = b.p_max * b.dt
        ed, ec = b.eta_d, b.eta_c
        smin, smax = b.soc_min, b.soc_max
        Md = max(P, ed * (smax - smin))
        Mc = max(P, (smax - smin) / ec)

        rows, cols, vals, lo, hi = [], [], [], [], []
        r = 0

        def add(terms, lower, upper):
            nonlocal r
            for c, v in terms:
                rows.append(r)
                cols.append(c)
                vals.append(v)
            lo.append(lower)
            hi.append(upper)
            r += 1

        c, s = self._col, self._s
        for k in range(K):
            sk = s(K, k)
            # q^d = min(P, eta_d (s_k - s_min)); q^d <= P is a variable bound.
            add([(c(k, QD), 1), (c(k, ZD), -Md)], P - Md, np.inf)
            add([(c(k, QD), 1), (sk, -ed)], -np.inf, -ed * smin)
            add([(c(k, QD), 1), (sk, -ed), (c(k, ZD), Md)], -ed * smin, np.inf)
            # q^c = min(P, (s_max - s_k) / eta_c); q^c <= P is a variable bound.
            add([(c(k, QC), 1), (c(k, ZC), -Mc)], P - Mc, np.inf)
            add([(c(k, QC), 1), (sk, 1 / ec)], -np.inf, smax / ec)
            add([(c(k, QC), 1), (sk, 1 / ec), (c(k, ZC), Mc)], smax / ec, np.inf)
            # w = q x (0 <= w is a variable bound).
            for w, q, x in ((WD, QD, XD), (WC, QC, XC)):
                add([(c(k, w), 1), (c(k, x), -P)], -np.inf, 0)                # w <= P x
                add([(c(k, w), 1), (c(k, q), -1), (c(k, x), -P)], -P, np.inf)  # w >= q - P(1-x)
                add([(c(k, w), 1), (c(k, q), -1)], -np.inf, 0)                # w <= q
            # One action per interval.
            add([(c(k, XD), 1), (c(k, XC), 1)], -np.inf, 1)
            # SoC update.
            add([(s(K, k + 1), 1), (sk, -1), (c(k, WD), 1 / ed), (c(k, WC), -ec)], 0, 0)

        n = N_BLOCK * K + K + 1
        A = coo_matrix((vals, (rows, cols)), shape=(r, n)).tocsr()
        cons = LinearConstraint(A, np.array(lo), np.array(hi))

        lb, ub = np.zeros(n), np.full(n, np.inf)
        integrality = np.zeros(n)
        for k in range(K):
            ub[c(k, QD)] = ub[c(k, QC)] = P
            for v in (XD, XC, ZD, ZC):
                ub[c(k, v)] = 1
                integrality[c(k, v)] = 1
        lb[N_BLOCK * K:], ub[N_BLOCK * K:] = smin, smax
        self._cache[K] = (cons, lb, ub, integrality)
        return self._cache[K]

    def solve(self, prices: np.ndarray, s0: float) -> ValueSolution:
        prices = np.asarray(prices, dtype=float)
        K = len(prices)
        b = self.battery
        s0 = float(np.clip(s0, b.soc_min, b.soc_max))
        if K == 0:
            return ValueSolution(0.0, np.array([s0]), np.zeros(0), np.zeros(0))

        cost = np.zeros(N_BLOCK * K + K + 1)  # minimisation form: negated revenue
        deg = b.degradation_cost
        cost[N_BLOCK * np.arange(K) + WD] = -(prices - deg)
        cost[N_BLOCK * np.arange(K) + WC] = prices + deg

        if self.solver == "gurobi":
            fun, x = self._solve_gurobi(K, cost, s0)
        else:
            fun, x = self._solve_highs(K, cost, s0)
        return ValueSolution(
            value=-fun,
            soc=x[N_BLOCK * K:],
            discharge=x[N_BLOCK * np.arange(K) + WD],
            charge=x[N_BLOCK * np.arange(K) + WC],
        )

    def _solve_highs(self, K: int, cost: np.ndarray, s0: float) -> tuple[float, np.ndarray]:
        cons, lb, ub, integrality = self._build(K)
        lb, ub = lb.copy(), ub.copy()
        lb[self._s(K, 0)] = ub[self._s(K, 0)] = s0
        res = milp(cost, constraints=cons, integrality=integrality, bounds=Bounds(lb, ub),
                   options=self.options)
        if res.x is None:
            raise RuntimeError(f"Value-to-go MILP failed: {res.message}")
        return float(res.fun), res.x

    def _gurobi_model(self, K: int):
        """Build the Gurobi model once per K; later solves only change the objective and s0."""
        if K in self._grb_models:
            return self._grb_models[K]
        import gurobipy as gp  # optional dependency

        if self._grb_env is None:
            self._grb_env = gp.Env(empty=True)
            self._grb_env.setParam("OutputFlag", 0)
            self._grb_env.start()
        cons, lb, ub, integrality = self._build(K)
        m = gp.Model(env=self._grb_env)
        m.Params.MIPGap = self.mip_rel_gap
        if self.time_limit is not None:
            m.Params.TimeLimit = self.time_limit
        if self.threads is not None:
            m.Params.Threads = self.threads
        x = m.addMVar(len(lb), lb=lb, ub=ub, vtype=np.where(integrality == 1, "B", "C"))
        A, lo, hi = cons.A.tocsr(), cons.lb, cons.ub
        eq = lo == hi
        ge = ~eq & np.isfinite(lo)
        le = ~eq & np.isfinite(hi)
        m.addMConstr(A[eq], x, "=", lo[eq])
        m.addMConstr(A[ge], x, ">", lo[ge])
        m.addMConstr(A[le], x, "<", hi[le])
        m.update()
        self._grb_models[K] = (m, x, m.getVars())
        return self._grb_models[K]

    def _solve_gurobi(self, K: int, cost: np.ndarray, s0: float) -> tuple[float, np.ndarray]:
        from gurobipy import GRB

        m, x, gvars = self._gurobi_model(K)
        x.Obj = cost
        s_var = gvars[self._s(K, 0)]
        s_var.LB = s_var.UB = s0
        m.optimize()
        if m.SolCount == 0:
            raise RuntimeError(f"Value-to-go MILP failed: Gurobi status {m.Status}")
        if m.Status not in (GRB.OPTIMAL, GRB.TIME_LIMIT):
            raise RuntimeError(f"Value-to-go MILP failed: Gurobi status {m.Status}")
        return float(m.ObjVal), np.asarray(x.X)

    def value(self, prices: np.ndarray, s0: float) -> float:
        return self.solve(prices, s0).value

    def values(self, prices: np.ndarray, states) -> np.ndarray:
        """V(s) for each starting SoC (one MILP per state)."""
        return np.array([self.value(prices, s) for s in states])
