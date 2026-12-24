"""Rake masses are class-specific. Davis curves are identified proxies."""
from dataclasses import replace

import pytest

from Module4.cosim import simulate_plan
from Module4.params import IDEAL, LOCOS
from Module4.physics import build_profile, running_resistance_n
from Module4.schemas import Plan


def single_rake(wagon_type, cargo_t, *, tid="T", count=None):
    return Plan(
        trains=[dict(id=tid, origin="A", destination="B", ready_time_hrs=0,
                     wagon_type=wagon_type, wagon_count=count, max_capacity_tons=2800)],
        cargos=[dict(id="C", origin="A", destination="B", weight=cargo_t, due_date_offset_hrs=5)],
        segments=[dict(id="CORRIDOR_MAIN", traversing_time_hrs=1, safe_headway_hrs=0.25)],
        train_sequence=[tid], allocation={"C": tid},
    )


@pytest.mark.parametrize("wagon_type,tare", [("BOXNHL", 20.6), ("BCNHL", 20.8)])
@pytest.mark.parametrize("cargo_t,abc,r80", [
    (0, (1.333973, 0.021983, 0.000242), 4.641413),
    (1400, (0.6438797, 0.01047218, 0.00007323), 1.9503261),
])
def test_wagon_mass_and_proxy_curve(wagon_type, tare, cargo_t, abc, r80):
    run = simulate_plan(single_rake(wagon_type, cargo_t), loco="WAG_9")
    train, loco = run.trains["T"], run.locos["T"]
    assert loco.davis.coefficients == abc
    assert train.wagon_count == 40
    assert train.mass_t == pytest.approx(40 * tare + cargo_t)
    assert running_resistance_n(80 / 3.6, train.mass_t * 1000, loco) == pytest.approx(
        r80 * train.mass_t * 9.81, rel=1e-9)
    if not cargo_t:
        loaded_curve = build_profile(80000, 80 / 3.6, train.mass_t * 1000, LOCOS["WAG_9"])
        assert train.profile.total_time_s > loaded_curve.total_time_s


def test_legacy_id_and_explicit_formation_precedence():
    tid = "TRAIN_BOXNHL_003"
    plan = single_rake(None, 100, tid=tid, count=42)
    plan.allocation["C"] = None
    run = simulate_plan(plan, loco="WAG_9")
    assert run.trains[tid].mass_t == pytest.approx(42 * 20.6)
    assert run.locos[tid].davis.source == "empty BOXNS (draft)"
    plan.trains[0].wagon_type = "BCNHL"
    plan.allocation["C"] = tid
    updated = simulate_plan(plan, loco="WAG_9")
    assert updated.trains[tid].mass_t == pytest.approx(42 * 20.8 + 100)
    assert updated.locos[tid].davis.source == "loaded BOXN"
    assert run.locos[tid].davis != LOCOS["WAG_9"].davis


def test_unsupported_rake_and_custom_resistance():
    generic = simulate_plan(single_rake("BTPN", 0), loco="WAG_9")
    assert generic.trains["T"].mass_t == pytest.approx(840)
    assert generic.locos["T"].davis.source == "loaded BOXN"
    for loco in (IDEAL, replace(LOCOS["WAG_9"], rolling_resistance=0.002)):
        run = simulate_plan(single_rake("BCNHL", 0), loco=loco)
        assert run.locos["T"] == loco
