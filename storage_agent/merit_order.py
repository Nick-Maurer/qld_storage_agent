"""Crude QLD energy-market clearing: single-region merit order on the actual NEM bids.

Each 5-min interval t:
  supply   every generator band (DIRECTION GEN): price = band price / (TLF x DLF) at the
           regional reference node, MW = BANDAVAIL; the unit's total is capped at MAXAVAIL
           (cheapest bands kept) and, for semi-scheduled wind / solar, at its availability (UIGF).
  demand   D_t = TOTALDEMAND + NETINTERCHANGE (fixed at history: QLD demand plus net exports)
           plus every scheduled-load band (DIRECTION LOAD), which consumes when the price is at
           or below its band price; capped at MAXAVAIL (highest-priced bands kept).
  price    the lowest band price p with  S(p) >= D_t + L(p),  S = MW offered at <= p,
           L = load MW bid at >= p. No such p (shortage) -> market price cap.

AEMO's own totals satisfy DISPATCHABLEGENERATION = TOTALDEMAND + NETINTERCHANGE + DISPATCHABLELOAD
exactly, which is the balance used here. Ignored: network and interconnector limits (flows
are fixed at history), ramp rates, unit commitment, FCAS co-optimisation, other participants'
reactions.

Bids and inputs are read from data/merit_order/ (AEMO FY2024-25 QLD bids, regional totals, loss
factors, semi-scheduled availability), downloaded from AEMO's public NEMWeb archive with NEMOSIS.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from .config import MARKET_CAP, MARKET_FLOOR

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "merit_order"
NB = 10
PB = [f"PRICEBAND{i}" for i in range(1, NB + 1)]
BA = [f"BANDAVAIL{i}" for i in range(1, NB + 1)]
STEP = pd.Timedelta("5min")


def cap_bands(q: np.ndarray, maxavail: np.ndarray, from_top: bool = False) -> np.ndarray:
    """Cap each row's band MW so the total is at most maxavail. Generators keep their cheapest
    bands (from_top=False); loads keep their highest-priced bands (from_top=True)."""
    q = np.clip(q, 0.0, None)
    if from_top:
        return cap_bands(q[:, ::-1], maxavail)[:, ::-1]
    before = np.cumsum(q, axis=1) - q
    return np.clip(maxavail[:, None] - before, 0.0, q)


def clear(gen_p, gen_q, load_p, load_q, demand: float) -> tuple[float, float, float]:
    """Merit-order price for one interval. Returns (price, generation MW, scheduled load MW)."""
    gen_p, gen_q = np.asarray(gen_p, float), np.asarray(gen_q, float)
    load_p, load_q = np.asarray(load_p, float), np.asarray(load_q, float)
    keep = gen_q > 0
    gen_p, gen_q = gen_p[keep], gen_q[keep]
    keep = load_q > 0
    load_p, load_q = load_p[keep], load_q[keep]

    cand = np.unique(np.concatenate([gen_p, load_p, [MARKET_FLOOR]]))
    og, ol = np.argsort(gen_p), np.argsort(load_p)
    gcum = np.concatenate([[0.0], np.cumsum(gen_q[og])])      # gcum[k]: MW of the k cheapest bands
    lcum = np.concatenate([[0.0], np.cumsum(load_q[ol])])
    supply = gcum[np.searchsorted(gen_p[og], cand, side="right")]          # offers priced <= cand
    loads = lcum[-1] - lcum[np.searchsorted(load_p[ol], cand, side="left")]  # bids priced >= cand
    ok = np.nonzero(supply >= demand + loads - 1e-6)[0]
    if len(ok) == 0:
        return MARKET_CAP, float(gcum[-1]), float(lcum[-1])
    i = ok[0]
    price = float(np.clip(cand[i], MARKET_FLOOR, MARKET_CAP))
    return price, float(demand + loads[i]), float(loads[i])


def clear_with_participant(gen_p, gen_q, load_p, load_q, demand: float, offer: tuple = ((), ()),
                           bid: tuple = ((), ())) -> tuple[float, float, float]:
    """Clear with a participant's generation offer bands and load bid bands, each (prices, MW),
    added to the others' bands. Returns (price, participant generation MW, participant load MW).

    Bands priced through the clearing price are dispatched in full; bands priced exactly at it
    share the remaining MW pro rata with every other band at that price.
    """
    op, oq = np.asarray(offer[0], float), np.asarray(offer[1], float)
    bp, bq = np.asarray(bid[0], float), np.asarray(bid[1], float)
    gp = np.concatenate([np.asarray(gen_p, float), op])
    gq = np.concatenate([np.asarray(gen_q, float), oq])
    lp = np.concatenate([np.asarray(load_p, float), bp])
    lq = np.concatenate([np.asarray(load_q, float), bq])
    price, _, _ = clear(gp, gq, lp, lq, demand)

    def at(p):
        return np.isclose(p, price, rtol=0.0, atol=1e-9)

    s_lt, s_eq = gq[(gp < price) & ~at(gp)].sum(), gq[at(gp)].sum()
    l_gt, l_eq = lq[(lp > price) & ~at(lp)].sum(), lq[at(lp)].sum()
    need = demand + l_gt + l_eq - s_lt              # generation at the price fills the remainder
    g_frac = float(np.clip(need / s_eq, 0.0, 1.0)) if s_eq > 0 else 0.0
    spare = s_lt + s_eq - demand - l_gt             # load at the price takes what supply has left
    l_frac = float(np.clip(spare / l_eq, 0.0, 1.0)) if l_eq > 0 else 0.0
    dis = oq[(op < price) & ~at(op)].sum() + g_frac * oq[at(op)].sum()
    chg = bq[(bp > price) & ~at(bp)].sum() + l_frac * bq[at(bp)].sum()
    return price, float(dis), float(chg)


@dataclass
class IntervalStack:
    duid: np.ndarray        # (n,) unit of each row
    is_load: np.ndarray     # (n,) bool, DIRECTION == LOAD
    price: np.ndarray       # (n, 10) $/MWh at the regional reference node
    mw: np.ndarray          # (n, 10) MW after MAXAVAIL / availability caps


class QLDMeritOrder:
    """Holds a year of QLD energy bids and clears any 5-min interval, optionally with some
    units' bids replaced (e.g. a battery's)."""

    def __init__(self, data_dir: Path = DATA_DIR, start: Optional[str] = None, end: Optional[str] = None):
        per = pd.read_parquet(data_dir / "QLD_bids_FY2024-25_peroffer.parquet")
        day = pd.read_parquet(data_dir / "QLD_bids_FY2024-25_dayoffer.parquet")
        if start is not None:
            per = per[per.INTERVAL_DATETIME >= pd.Timestamp(start)]
        if end is not None:
            per = per[per.INTERVAL_DATETIME <= pd.Timestamp(end)]
        per = per.merge(day[["SETTLEMENTDATE", "DUID", "DIRECTION"] + PB],
                        on=["SETTLEMENTDATE", "DUID", "DIRECTION"], how="left", validate="many_to_one")
        if per[PB[0]].isna().any():
            raise ValueError("per-interval bids without day prices")
        per = self._attach_loss_factors(per, data_dir)
        per = self._attach_availability(per, data_dir)

        per = per.sort_values(["INTERVAL_DATETIME", "DIRECTION", "DUID"]).reset_index(drop=True)
        is_load = (per.DIRECTION == "LOAD").to_numpy()
        price = per[PB].to_numpy(float) / per.LF.to_numpy()[:, None]
        maxavail = per.MAXAVAIL.to_numpy(float)
        avail = per.AVAIL.to_numpy(float)
        cap = np.where(np.isnan(avail), maxavail, np.minimum(maxavail, avail))
        q = per[BA].to_numpy(float)
        mw = np.where(is_load[:, None], cap_bands(q, cap, from_top=True), cap_bands(q, cap))

        self.duid, self.is_load, self.price, self.mw = per.DUID.to_numpy(), is_load, price, mw
        times = per.INTERVAL_DATETIME.to_numpy()
        self.intervals = pd.DatetimeIndex(pd.unique(times))
        bounds = np.flatnonzero(np.r_[True, times[1:] != times[:-1], True])
        self._rows = dict(zip(self.intervals, zip(bounds[:-1], bounds[1:])))

        rs = pd.read_parquet(data_dir / "QLD_regionsum_FY2024-25.parquet").set_index("timestep")
        self.regionsum = rs
        self.fixed_demand = (rs.TOTALDEMAND + rs.NETINTERCHANGE)

    @staticmethod
    def _attach_loss_factors(per: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
        lf = pd.read_csv(data_dir / "QLD_loss_factors_FY2024-25.csv", parse_dates=["START_DATE", "END_DATE"])
        lf["LF"] = lf.TLF * lf.DLF
        lf = lf.sort_values("START_DATE")[["DUID", "START_DATE", "LF"]].drop_duplicates(["DUID", "START_DATE"], keep="last")
        per = per.sort_values("SETTLEMENTDATE")
        per["SETTLEMENTDATE"] = pd.to_datetime(per.SETTLEMENTDATE)
        out = pd.merge_asof(per, lf, left_on="SETTLEMENTDATE", right_on="START_DATE", by="DUID",
                            direction="backward")
        out["LF"] = out.LF.fillna(1.0)   # units without a record: no adjustment
        return out.drop(columns="START_DATE")

    @staticmethod
    def _attach_availability(per: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
        """Semi-scheduled wind / solar availability (UIGF), 30-min means applied to each 5-min interval."""
        av = pd.read_parquet(data_dir / "QLD_unit_availability_30min.parquet")
        av = av.stack().rename("AVAIL").reset_index()
        av.columns = ["HH", "DUID", "AVAIL"]
        per["HH"] = per.INTERVAL_DATETIME.dt.ceil("30min")
        out = per.merge(av, on=["HH", "DUID"], how="left")
        gen = out.DIRECTION == "GEN"
        out.loc[~gen, "AVAIL"] = np.nan
        return out.drop(columns="HH")

    def stack(self, t: pd.Timestamp) -> IntervalStack:
        a, b = self._rows[pd.Timestamp(t)]
        return IntervalStack(self.duid[a:b], self.is_load[a:b], self.price[a:b], self.mw[a:b])

    def clear(self, t: pd.Timestamp, drop: Iterable[str] = (), gen: tuple = ((), ()),
              load: tuple = ((), ())) -> tuple[float, float, float]:
        """Clear interval t. `drop` removes those DUIDs' bids; `gen` / `load` add (prices, MW)
        offers / bids at the regional reference node (e.g. a replacement battery)."""
        s = self.stack(t)
        keep = ~np.isin(s.duid, list(drop)) if drop else np.ones(len(s.duid), bool)
        g, l = keep & ~s.is_load, keep & s.is_load
        gen_p = np.concatenate([s.price[g].ravel(), np.asarray(gen[0], float)])
        gen_q = np.concatenate([s.mw[g].ravel(), np.asarray(gen[1], float)])
        load_p = np.concatenate([s.price[l].ravel(), np.asarray(load[0], float)])
        load_q = np.concatenate([s.mw[l].ravel(), np.asarray(load[1], float)])
        return clear(gen_p, gen_q, load_p, load_q, float(self.fixed_demand.loc[t]))

    def participant_bands(self, t: pd.Timestamp, duids: Iterable[str]) -> tuple[tuple, tuple]:
        """The (prices, MW) generation and load bands of these DUIDs in interval t."""
        s = self.stack(t)
        m = np.isin(s.duid, list(duids))
        g, l = m & ~s.is_load, m & s.is_load
        return (s.price[g].ravel(), s.mw[g].ravel()), (s.price[l].ravel(), s.mw[l].ravel())

    def clear_participant(self, t: pd.Timestamp, drop: Iterable[str], offer: tuple = ((), ()),
                          bid: tuple = ((), ())) -> tuple[float, float, float]:
        """Clear interval t with the `drop` DUIDs' bids replaced by a participant's generation
        offer bands and load bid bands, each (prices, MW). Returns (price, participant MW
        dispatched as generation, participant MW dispatched as load).

        Bands priced through the clearing price are dispatched in full; bands priced exactly at it
        share the remaining MW pro rata with every other band at that price.
        """
        s = self.stack(t)
        keep = ~np.isin(s.duid, list(drop))
        g, l = keep & ~s.is_load, keep & s.is_load
        return clear_with_participant(s.price[g].ravel(), s.mw[g].ravel(), s.price[l].ravel(),
                                      s.mw[l].ravel(), float(self.fixed_demand.loc[t]), offer, bid)

    def offered_at(self, t: pd.Timestamp, price: float) -> tuple[float, float]:
        """Generation MW offered at or below `price`, and load MW bid at or above it (diagnostic)."""
        s = self.stack(t)
        g = (s.price[~s.is_load] <= price) * s.mw[~s.is_load]
        l = (s.price[s.is_load] >= price) * s.mw[s.is_load]
        return float(g.sum()), float(l.sum())
