import numpy as np
import pytest

from storage_agent.config import MARKET_CAP, MARKET_FLOOR
from storage_agent.merit_order import cap_bands, clear


def test_price_is_marginal_band():
    # 10 MW at $10, 10 MW at $50; demand 15 MW -> the $50 band is marginal
    assert clear([10, 50], [10, 10], [], [], 15.0)[0] == 50
    assert clear([10, 50], [10, 10], [], [], 10.0)[0] == 10   # exactly met by the first band


def test_loads_consume_at_or_below_their_price():
    # 5 MW load willing to pay $60: consumes at $50, so demand is 20 and $50 still clears
    p, g, l = clear([10, 50], [10, 10], [60], [5], 15.0)
    assert (p, g, l) == (50, 20, 5)
    # 5 MW load at $30: priced out at $50 (consumes nothing)
    p, g, l = clear([10, 50], [10, 10], [30], [5], 15.0)
    assert (p, l) == (50, 0)
    # cheap enough supply: a $30 load clears at $10
    assert clear([10, 50], [30, 10], [30], [5], 15.0)[:3] == (10, 20, 5)


def test_shortage_hits_cap_and_floor_holds():
    assert clear([10], [5], [], [], 6.0)[0] == MARKET_CAP
    assert clear([-1000, 20], [100, 10], [], [], 50.0)[0] == MARKET_FLOOR


def test_cap_bands_keeps_cheapest_for_generators_and_dearest_for_loads():
    q = np.array([[10.0, 10.0, 10.0]])
    np.testing.assert_allclose(cap_bands(q, np.array([15.0])), [[10, 5, 0]])
    np.testing.assert_allclose(cap_bands(q, np.array([15.0]), from_top=True), [[0, 5, 10]])
    np.testing.assert_allclose(cap_bands(q, np.array([0.0])), [[0, 0, 0]])


def test_participant_dispatch_full_partial_and_none():
    from storage_agent.merit_order import clear_with_participant as cwp
    others = ([10, 50], [10, 10])
    # offer at $30 completes demand exactly: it sets the price and is fully dispatched
    assert cwp(*others, [], [], 15.0, offer=([30], [5])) == (30, 5, 0)
    # more demand: the $50 band is marginal and the battery is dispatched in full
    assert cwp(*others, [], [], 18.0, offer=([30], [5])) == (50, 5, 0)
    # offer at $30 with demand 12: battery is marginal, price $30, dispatched only 2 MW
    assert cwp(*others, [], [], 12.0, offer=([30], [5])) == (30, 2, 0)
    # offer above the clearing price: not dispatched
    assert cwp(*others, [], [], 8.0, offer=([30], [5])) == (10, 0, 0)
    # charge bid at $60 consumes 5 MW and pushes the price onto the $50 band
    assert cwp(*others, [], [], 8.0, bid=([60], [5])) == (50, 0, 5)
    # tie at the marginal price: shared pro rata with the other $50 band (need 5 of 15 MW)
    p, d, _ = cwp(*others, [], [], 15.0, offer=([50], [5]))
    assert p == 50 and d == pytest.approx(5 * 5 / 15)
