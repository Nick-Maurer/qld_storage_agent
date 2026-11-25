import math

import pytest

from storage_agent.battery import max_charge_mw, max_discharge_mw, next_soc
from storage_agent.config import BatteryConfig
from storage_agent.market import clear
from storage_agent.types import BidBand, BidPacket, InvalidBidError


def packet():
    return BidPacket(discharge=[BidBand(100, 30), BidBand(200, 70)],
                     charge=[BidBand(20, 50), BidBand(-50, 50)])


@pytest.mark.parametrize("price, dis, chg", [
    (99.99, 0, 0),
    (100, 30, 0),      # band edge clears
    (150, 30, 0),
    (200, 100, 0),
    (20, 0, 50),       # charge band edge clears
    (0, 0, 50),
    (-50, 0, 100),
    (50, 0, 0),
])
def test_band_clearing(battery, price, dis, chg):
    r = clear(packet(), price, battery, soc=100)
    assert r.discharge_mw == pytest.approx(dis)
    assert r.charge_mw == pytest.approx(chg)


def test_revenue(battery):
    r = clear(packet(), 300, battery, soc=100)
    assert r.revenue == pytest.approx(300 * 100 * 0.5)
    r = clear(packet(), -60, battery, soc=100)
    assert r.revenue == pytest.approx(-60 * -100 * 0.5)  # paid to charge


def test_degradation_cost():
    b = BatteryConfig(degradation_cost=5)
    r = clear(packet(), 300, b, soc=100)
    assert r.revenue == pytest.approx(300 * 100 * 0.5 - 5 * 100 * 0.5)


def test_infeasible_discharge_rejected(battery):
    soc = 10.0  # can deliver at most 10 * eta_d / 0.5 ~= 19 MW
    p = BidPacket(discharge=[BidBand(100, 30)])
    with pytest.raises(InvalidBidError):
        p.validate(battery, soc)
    with pytest.raises(InvalidBidError):
        clear(p, 500, battery, soc)  # clearing refuses infeasible packets too


def test_infeasible_charge_rejected(battery):
    soc = battery.soc_max - 5  # can absorb at most 5 / (eta_c * 0.5) ~= 10.5 MW
    p = BidPacket(charge=[BidBand(0, 20)])
    with pytest.raises(InvalidBidError):
        p.validate(battery, soc)


def test_max_feasible_bid_drains_and_fills_exactly(battery):
    soc = 10.0
    q = max_discharge_mw(battery, soc)
    r = clear(BidPacket(discharge=[BidBand(100, q)]), 500, battery, soc)
    assert r.discharge_mw == pytest.approx(q)
    assert r.soc_end == pytest.approx(battery.soc_min)

    soc = battery.soc_max - 5
    q = max_charge_mw(battery, soc)
    r = clear(BidPacket(charge=[BidBand(0, q)]), -100, battery, soc)
    assert r.charge_mw == pytest.approx(q)
    assert r.soc_end == pytest.approx(battery.soc_max)


def test_feasibility_is_per_side(battery):
    # Empty battery: any discharge offer is infeasible, but a full charge bid is fine.
    BidPacket(charge=[BidBand(20, battery.p_max)]).validate(battery, battery.soc_min)
    with pytest.raises(InvalidBidError):
        BidPacket(discharge=[BidBand(100, 1)]).validate(battery, battery.soc_min)


def test_soc_update_efficiency(battery):
    s = next_soc(battery, 100, charge_mw=100, discharge_mw=0)
    assert s == pytest.approx(100 + math.sqrt(0.9) * 50)
    s = next_soc(battery, 100, charge_mw=0, discharge_mw=100)
    assert s == pytest.approx(100 - 50 / math.sqrt(0.9))
    # A full round trip loses 10% of the energy charged from the grid.
    assert battery.eta_c * battery.eta_d == pytest.approx(0.9)


def test_limits_at_bounds(battery):
    assert max_discharge_mw(battery, battery.soc_min) == 0
    assert max_charge_mw(battery, battery.soc_max) == 0
    assert max_discharge_mw(battery, battery.soc_max) == battery.p_max


def test_validate_rejects_overlap(battery):
    with pytest.raises(InvalidBidError):
        BidPacket(discharge=[BidBand(50, 10)], charge=[BidBand(50, 10)]).validate(battery, 100)


def test_validate_rejects_over_capacity(battery):
    with pytest.raises(InvalidBidError):
        BidPacket(discharge=[BidBand(100, 60), BidBand(200, 60)]).validate(battery, 100)


def test_validate_rejects_bad_price_and_band_count(battery):
    with pytest.raises(InvalidBidError):
        BidPacket(discharge=[BidBand(20000, 10)]).validate(battery, 100)
    with pytest.raises(InvalidBidError):
        BidPacket(discharge=[BidBand(i, 1) for i in range(11)]).validate(battery, 100)
    with pytest.raises(InvalidBidError):
        BidPacket(charge=[BidBand(10, -1)]).validate(battery, 100)


def test_validate_accepts_good_packet(battery):
    packet().validate(battery, 100)
    BidPacket().validate(battery, 100)


def test_flat_round_trip():
    p = packet()
    q = BidPacket.from_flat(p.to_flat())
    assert q == p
    assert BidPacket.from_flat(BidPacket().to_flat()) == BidPacket()
