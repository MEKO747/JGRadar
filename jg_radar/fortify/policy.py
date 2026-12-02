"""Assess the fortification area after an opponent circle is reported."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

from jg_radar.config.schema import FortifyConfig
from jg_radar.fortify.estimator import estimate_from_circle, k_u_from_own_circle
from jg_radar.fortify.geometry import rectangle_coverage

if TYPE_CHECKING:
    from rmuc.referee import RadarInfo

_MIN_COVERAGE = 0.5


def assess_fortify(config: FortifyConfig, *, own: RadarInfo | None,
                   enemy_radius_mm: int | None) -> dict:
    """Inputs are current referee observations, or ``None`` if unavailable."""
    if own is None:
        return {"state": "waiting_for_referee"}

    result = {"chances_left": own.armor_chances_left}
    size = config.plate_size_mm
    plate = config.a_plate_mm2
    if plate is None and size is not None:
        plate = math.prod(size)

    if own.armor_active:
        radius = own.armor_radius_mm or None
        center = (own.armor_center_x_mm, own.armor_center_y_mm)
        return {
            **result,
            "state": "monitoring_active_circle",
            "own_center_mm": center,
            "own_radius_mm": radius,
            "own_circle_area_mm2": math.pi * radius**2 if radius is not None else None,
            "own_area_fraction": k_u_from_own_circle(radius, plate)
            if radius is not None and plate is not None else None,
            "own_coverage_fraction": rectangle_coverage(size, center_mm=center, radius_mm=radius)
            if radius is not None and size is not None else None,
        }

    # 0x0A05 半径为 0 表示暂无情报。首开必须有正半径报告。
    if not enemy_radius_mm:
        return {**result, "state": "waiting_for_enemy_circle"}
    result["enemy_radius_mm"] = enemy_radius_mm
    if plate is None:
        return {**result, "state": "waiting_for_plate_area"}

    estimate = estimate_from_circle(enemy_radius_mm, plate)
    if estimate is None:
        return {**result, "state": "invalid_enemy_circle"}

    radius = math.sqrt(estimate.k_u * plate / math.pi)
    coverage = None
    if size is not None:
        center = (size[0] / 2, size[1] / 2)
        coverage = rectangle_coverage(size, center_mm=center, radius_mm=radius)
        result.update(candidate_center_mm=center, estimated_coverage_fraction=coverage,
                      uniform_damage_multiplier=1.5 - coverage)

    if estimate.k_u < config.k_u_min:
        state = "area_below_threshold"
    elif own.armor_chances_left == 0:
        state = "waiting_for_opportunity"
    elif coverage is None:
        state = "waiting_for_plate_geometry"
    elif coverage <= _MIN_COVERAGE or math.isclose(coverage, _MIN_COVERAGE, abs_tol=1e-12, rel_tol=0):
        state = "coverage_below_threshold"
    else:
        state = "coverage_passed"

    return {
        **result,
        "state": state,
        "estimated_own_area_fraction": estimate.k_u,
        "estimated_own_radius_mm": radius,
        "area_fraction_threshold": config.k_u_min,
    }
