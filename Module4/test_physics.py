from dataclasses import replace

import pytest
from hypothesis import given, settings, strategies as st
from Module4.params import IDEAL, LOCOS
from Module4.physics import braking_distance_m, accel_mps2, build_profile, running_resistance_n

WAG9 = LOCOS["WAG_9"]


@pytest.mark.parametrize("name, power_w, force_n", [
    ("WAG_9", 4_500_000, 460_000),
    ("WAG_12B", 9_000_000, 706_000),
    ("WDG_4D", 3_094_654.47, 540_000),
])
def test_traction_ratings_and_force_curve(name, power_w, force_n):
    loco = LOCOS[name]
    assert loco.power_w == pytest.approx(power_w, abs=0.01)
    assert loco.tractive_effort_n == force_n
    mass = 4_000_000
    assert accel_mps2(0, mass, loco) * mass == pytest.approx(force_n - 25265.839428)
    assert accel_mps2(20, mass, loco) * mass == pytest.approx(power_w / 20 - 69749.1384552)


@pytest.mark.parametrize("kmh, kgf_per_t", [
    (0, 0.6438797), (40, 1.1799349), (80, 1.9503261), (100, 2.4233977),
])
def test_loaded_boxn_davis_force(kmh, kgf_per_t):
    for mass_t in (1000, 4000):
        force = running_resistance_n(kmh / 3.6, mass_t * 1000, WAG9)
        assert force == pytest.approx(kgf_per_t * mass_t * 9.81, rel=1e-9)


def test_starting_reserve_only_applies_at_rest():
    required_n = 4 * 4000 * 9.81
    weak = replace(WAG9, tractive_effort_n=required_n - 1)
    assert accel_mps2(0, 4e6, weak) == 0
    assert accel_mps2(1, 4e6, weak) > 0
    assert accel_mps2(0, 4e6, replace(weak, tractive_effort_n=required_n)) > 0


def test_custom_and_ideal_resistance_overrides():
    custom = replace(WAG9, rolling_resistance=0.002)
    for speed in (0, 20):
        assert running_resistance_n(speed, 4e6, IDEAL) == 0
        assert running_resistance_n(speed, 4e6, custom) == pytest.approx(78480)


def test_braking_distance_formula():
    assert braking_distance_m(20, 0.5) == pytest.approx(400.0)
    assert braking_distance_m(20, 0.5, delay_s=5) == pytest.approx(500.0)

def test_accel_power_limited_at_speed():
    m = 4.0e6
    assert accel_mps2(1.0, m, WAG9) > accel_mps2(20.0, m, WAG9) > 0

def test_heavier_train_is_slower():
    L, v = 176_000, 80 / 3.6
    assert build_profile(L, v, 6e6, WAG9).total_time_s > build_profile(L, v, 3e6, WAG9).total_time_s

def test_ideal_loco_matches_free_flow():
    L, v = 176_000, 80 / 3.6
    assert build_profile(L, v, 4e6, IDEAL).total_time_s == pytest.approx(L / v, abs=1.0)

def test_short_segment_never_reaches_limit():
    p = build_profile(3_000, 80 / 3.6, 4e6, WAG9)
    assert p.peak_speed_mps < 80 / 3.6 and [ph.kind for ph in p.phases] == ["accel", "brake"]

def test_position_monotone_and_ends_at_length():
    p = build_profile(50_000, 80 / 3.6, 4e6, WAG9)
    xs = [p.position_at(t) for t in range(0, int(p.total_time_s) + 1, 30)]
    assert all(b >= a - 1e-6 for a, b in zip(xs, xs[1:]))
    assert p.position_at(p.total_time_s) == pytest.approx(50_000, abs=1.0)

def test_underpowered_loco_raises():
    with pytest.raises(ValueError):
        build_profile(10_000, 22.0, 1e9, WAG9)

@settings(max_examples=60, deadline=None)
@given(L=st.floats(500, 300_000), mass=st.floats(5e5, 8e6), vkmh=st.floats(20, 100))
def test_property_distance_conserved(L, mass, vkmh):
    p = build_profile(L, vkmh / 3.6, mass, WAG9)
    assert sum(ph.s1 - ph.s0 for ph in p.phases) == pytest.approx(L, rel=1e-6)
    assert p.total_time_s >= L / (vkmh / 3.6) - 1e-6      # physics can't beat free-flow
    assert p.peak_speed_mps <= vkmh / 3.6 + 1e-9
