"""Debounce area decisions using the time covered by fresh telemetry."""
from __future__ import annotations

from typing import TYPE_CHECKING

from jg_radar.config.schema import FortifyConfig
from jg_radar.fortify.policy import assess_fortify

if TYPE_CHECKING:
    from rmuc.referee import RadarInfo


_AREA_STATES = {"area_below_threshold", "coverage_below_threshold", "coverage_passed"}


class FortifySupervisor:
    """Observe every accepted report so a brief reversal resets the hold."""

    def __init__(self, config: FortifyConfig, *, own_ttl_s: float, enemy_ttl_s: float) -> None:
        self._config = config
        self._own_ttl_s = own_ttl_s
        self._enemy_ttl_s = enemy_ttl_s
        self._own: tuple[float, RadarInfo] | None = None
        self._enemy: tuple[float, int | None] | None = None
        self._candidate: str | None = None
        self._since = 0.0

    def observe_own(self, info: RadarInfo, *, now: float) -> None:
        self._reset_after_gap(now)
        self._own = (now, info)
        self._track(now)

    def observe_enemy(self, radius_mm: int | None, *, now: float, observed_at: float) -> None:
        self._reset_after_gap(now)
        self._enemy = (observed_at, radius_mm)
        self._track(now)

    def clear_enemy(self) -> None:
        self._enemy = None
        self._candidate = None

    def _reset_after_gap(self, now: float) -> None:
        # Check the previous pair before replacing either timestamp.
        if (self._own is None or now - self._own[0] > self._own_ttl_s
                or self._enemy is None or now - self._enemy[0] > self._enemy_ttl_s):
            self._candidate = None

    def _assess(self, now: float) -> dict:
        own = self._own
        enemy = self._enemy
        return assess_fortify(
            self._config,
            own=own[1] if own is not None and 0 <= now - own[0] <= self._own_ttl_s else None,
            enemy_radius_mm=enemy[1]
            if enemy is not None and 0 <= now - enemy[0] <= self._enemy_ttl_s else None,
        )

    def _track(self, now: float) -> None:
        state = self._assess(now)["state"]
        candidate = state if state in _AREA_STATES else None
        if self._candidate != candidate:
            self._candidate = candidate
            self._since = now

    def snapshot(self, *, now: float) -> dict:
        result = self._assess(now)
        state = result["state"]
        if state not in _AREA_STATES or self._config.hold_s == 0:
            return result

        # Each stream must cover the hold, including its end. Reading a snapshot
        # repeatedly does not advance either stream.
        assert self._own is not None and self._enemy is not None
        elapsed = max(0.0, min(self._own[0], self._enemy[0]) - self._since)
        if self._candidate != state or elapsed < self._config.hold_s:
            return {**result, "state": "area_stabilizing", "candidate_state": state,
                    "hold_elapsed_s": elapsed, "hold_s": self._config.hold_s}
        return result
