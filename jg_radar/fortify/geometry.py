"""Coverage of a rectangular armor face by the referee's circle."""
from __future__ import annotations

import math


def rectangle_coverage(size_mm: tuple[float, float], *, center_mm: tuple[float, float],
                       radius_mm: float) -> float:
    """Return the overlap fraction for a plate with its origin at the lower left."""
    width, height = size_mm
    cx, cy = center_mm
    if radius_mm <= 0 or math.hypot(max(0, -cx, cx - width), max(0, -cy, cy - height)) >= radius_mm:
        return 0.0
    if math.hypot(max(abs(cx), abs(width - cx)), max(abs(cy), abs(height - cy))) <= radius_mm:
        return 1.0

    # Compute signed corner integrals on a unit circle, then sum them by inclusion-exclusion.
    left, right = -cx / radius_mm, (width - cx) / radius_mm
    bottom, top = -cy / radius_mm, (height - cy) / radius_mm
    area = (_circle_corner(right, top) - _circle_corner(left, top)
            - _circle_corner(right, bottom) + _circle_corner(left, bottom))
    return max(0.0, min(1.0, area * radius_mm**2 / (width * height)))


def _circle_corner(x: float, y: float) -> float:
    sign = 1 if (x >= 0) == (y >= 0) else -1
    width, height = min(1.0, abs(x)), min(1.0, abs(y))
    if math.hypot(width, height) <= 1.0:
        return sign * width * height

    flat_end = math.sqrt(1.0 - height**2)
    return sign * (flat_end * height + _circle_integral(width) - _circle_integral(flat_end))


def _circle_integral(x: float) -> float:
    """Integral of sqrt(1-x²) from zero to x for 0 <= x <= 1."""
    return (x * math.sqrt(1.0 - x**2) + math.asin(x)) / 2.0
