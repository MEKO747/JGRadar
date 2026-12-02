import math
import struct

import pytest

from jg_radar.config.schema import FortifyConfig
from jg_radar.fortify.geometry import rectangle_coverage
from jg_radar.fortify.policy import assess_fortify
from jg_radar.fortify.supervisor import FortifySupervisor
from rmuc.referee import decode_radar_info


def own_status(*, active=False, chances=1, radius=0, center=(0, 0)):
    return decode_radar_info(struct.pack("<BBHHH", 0, chances << 1 | active, *center, radius))


def test_waits_for_own_referee_status_even_with_enemy_circle():
    assert assess_fortify(FortifyConfig(a_plate_mm2=22500.0), own=None,
                          enemy_radius_mm=30) == {"state": "waiting_for_referee"}


@pytest.mark.parametrize("enemy_radius", [None, 0])
def test_waits_without_an_opponent_circle(enemy_radius):
    result = assess_fortify(FortifyConfig(a_plate_mm2=22500.0), own=own_status(),
                           enemy_radius_mm=enemy_radius)
    assert result["state"] == "waiting_for_enemy_circle"
    assert "estimated_own_area_fraction" not in result


@pytest.mark.parametrize(("plate", "enemy_radius", "chances", "expected"), [
    (None, 30, 1, "waiting_for_plate_area"),
    (22500.0, 100, 1, "invalid_enemy_circle"),
    (22500.0, 35, 1, "area_below_threshold"),
    (22500.0, 30, 0, "waiting_for_opportunity"),
    (22500.0, 30, 1, "waiting_for_plate_geometry"),
])
def test_enemy_circle_evaluates_area_without_choosing_a_center(plate, enemy_radius, chances, expected):
    result = assess_fortify(FortifyConfig(a_plate_mm2=plate), own=own_status(chances=chances),
                           enemy_radius_mm=enemy_radius)
    assert result["state"] == expected


def test_own_active_radius_is_observed_directly_with_unknown_plate_area():
    result = assess_fortify(FortifyConfig(), own=own_status(active=True, radius=40),
                           enemy_radius_mm=None)
    assert result["state"] == "monitoring_active_circle"
    assert result["own_radius_mm"] == 40
    assert result["own_circle_area_mm2"] == pytest.approx(math.pi * 40**2)
    assert result["own_area_fraction"] is None


@pytest.mark.parametrize(("center", "radius", "expected"), [
    ((50, 50), 20, math.pi / 25),
    ((0, 0), 20, math.pi / 100),
    ((-20, 50), 20, 0.0),
    ((50, 50), 80, 1.0),
])
def test_rectangle_coverage_handles_interior_edge_and_exterior_circles(center, radius, expected):
    assert rectangle_coverage((100, 100), center_mm=center, radius_mm=radius) == pytest.approx(expected)


def test_candidate_center_and_coverage_use_configured_face_geometry():
    square = assess_fortify(FortifyConfig(plate_size_mm=(150, 150), center_mm=(10, 20)),
                            own=own_status(), enemy_radius_mm=30)
    narrow = assess_fortify(FortifyConfig(plate_size_mm=(300, 75)),
                            own=own_status(), enemy_radius_mm=30)
    assert square["candidate_center_mm"] == (75, 75)
    assert square["estimated_coverage_fraction"] == pytest.approx(square["estimated_own_area_fraction"])
    assert square["state"] == "coverage_passed"
    assert narrow["candidate_center_mm"] == (150, 37.5)
    assert narrow["estimated_own_area_fraction"] > 0.6
    assert narrow["estimated_coverage_fraction"] < 0.5
    assert narrow["uniform_damage_multiplier"] > 1.0
    assert narrow["state"] == "coverage_below_threshold"


def test_exact_half_coverage_is_not_net_mitigation():
    plate = 5 * math.pi * 30**2
    side = math.sqrt(plate)
    config = FortifyConfig(plate_size_mm=(side, side), a_plate_mm2=plate, k_u_min=0.4)
    result = assess_fortify(config, own=own_status(), enemy_radius_mm=30)
    assert result["estimated_coverage_fraction"] == pytest.approx(0.5)
    assert result["state"] == "coverage_below_threshold"


def test_active_coverage_uses_referee_center_instead_of_candidate_center():
    config = FortifyConfig(plate_size_mm=(100, 100))
    result = assess_fortify(config, own=own_status(active=True, radius=20, center=(0, 0)),
                           enemy_radius_mm=None)
    assert result["own_center_mm"] == (0, 0)
    assert result["own_coverage_fraction"] == pytest.approx(math.pi / 100)


def observe_pair(supervisor, t, enemy_radius):
    supervisor.observe_own(own_status(), now=t)
    supervisor.observe_enemy(enemy_radius, now=t, observed_at=t)


def test_supervisor_restarts_hold_when_radius_crosses_threshold():
    supervisor = FortifySupervisor(FortifyConfig(plate_size_mm=(150, 150), hold_s=1.0),
                                    own_ttl_s=2.0, enemy_ttl_s=1.0)
    observe_pair(supervisor, 0.0, 31)
    observe_pair(supervisor, 0.25, 32)
    assert supervisor.snapshot(now=0.25)["candidate_state"] == "area_below_threshold"
    observe_pair(supervisor, 0.5, 31)
    observe_pair(supervisor, 1.0, 31)
    assert supervisor.snapshot(now=1.0)["state"] == "area_stabilizing"
    assert supervisor.snapshot(now=1.5)["hold_elapsed_s"] == 0.5
    observe_pair(supervisor, 1.5, 31)
    assert supervisor.snapshot(now=1.5)["state"] == "coverage_passed"

    observe_pair(supervisor, 2.0, 32)
    assert supervisor.snapshot(now=2.0)["state"] == "area_stabilizing"
    observe_pair(supervisor, 3.0, 32)
    assert supervisor.snapshot(now=3.0)["state"] == "area_below_threshold"


@pytest.mark.parametrize("stale_side", ["enemy", "own"])
def test_supervisor_does_not_bridge_a_gap_between_updates(stale_side):
    supervisor = FortifySupervisor(FortifyConfig(plate_size_mm=(150, 150), hold_s=1.0),
                                    own_ttl_s=2.0, enemy_ttl_s=1.0)
    observe_pair(supervisor, 0.0, 31)
    observe_pair(supervisor, 1.0, 31)
    assert supervisor.snapshot(now=1.0)["state"] == "coverage_passed"
    if stale_side == "enemy":
        supervisor.observe_own(own_status(), now=2.25)
        supervisor.observe_enemy(31, now=2.25, observed_at=2.25)
    else:
        for t in (1.75, 2.5, 3.25):
            supervisor.observe_enemy(31, now=t, observed_at=t)
        supervisor.observe_own(own_status(), now=3.25)
    assert supervisor.snapshot(now=2.25 if stale_side == "enemy" else 3.25)["hold_elapsed_s"] == 0.0
