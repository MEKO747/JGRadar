"""RMUC 2027 加固的名义面积估算与近期血量交换诊断。

规则 §5.2 定义 ``k = A/S = ρ²/(2+ρ²)``。由对方生效圆的半径可估算
同一时刻的己方名义面积占比。实际覆盖取圆与有效板面的交集，减伤还取决于落点。
``R_eta`` 仅描述观测到的血量交换，不能估算命中率、散布或加固收益。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:  # pragma: no cover - 只为类型注解，运行时保持零依赖
    from rmuc.referee import RadarInfo as RadarInfoLike
else:  # pragma: no cover
    RadarInfoLike = object

__all__ = [
    "DamageRatio",
    "FortifyEstimate",
    "estimate_from_circle",
    "has_active_zone",
    "k_from_circle",
    "k_from_rho",
    "k_u_from_own_circle",
    "k_u_from_rho_e",
    "rho_from_k",
]


# ---------------------------------------------------------------------------
# 圆 → k → ρ → k_u
# ---------------------------------------------------------------------------
def k_from_circle(radius_mm: float, a_plate_mm2: float) -> float:
    """计算整圆面积与基准板面积之比。"""
    plate = float(a_plate_mm2)
    if not math.isfinite(plate) or plate <= 0:
        raise ValueError("a_plate_mm2 必须为正且有限")
    radius = max(0.0, float(radius_mm))
    return math.pi * radius * radius / plate


def rho_from_k(k: float) -> float:
    """由 ``k = ρ²/(2+ρ²)`` 反解 ``ρ = sqrt(2k/(1−k))``。"""
    k = float(k)
    if not 0.0 <= k < 1.0:
        raise ValueError("k 必须在 [0, 1) 内才能反解有限的 ρ")
    return math.sqrt(2.0 * k / (1.0 - k))


def k_from_rho(rho: float) -> float:
    """相对准确率 → 面积占比 ``ρ²/(2+ρ²)``。"""
    rho = float(rho)
    if math.isnan(rho) or rho < 0:
        raise ValueError("ρ 必须为非负数")
    if math.isinf(rho):
        return 1.0
    return (rho / math.hypot(rho, math.sqrt(2.0))) ** 2


def k_u_from_rho_e(rho_e: float) -> float:
    """对方相对准确率 → 己方名义占比 ``1/(1+2ρ_E²)``。"""
    rho_e = float(rho_e)
    if math.isnan(rho_e) or rho_e < 0:
        raise ValueError("ρ_E 必须为非负数")
    return 1.0 / (1.0 + 2.0 * rho_e * rho_e)


@dataclass(frozen=True)
class FortifyEstimate:
    """一次估计的完整中间量，日志和论文都要能复盘。"""

    radius_mm: float
    k_e: float
    rho_e: float
    k_u: float

    def as_dict(self) -> dict:
        return {"radius_mm": round(self.radius_mm, 2), "k_e": round(self.k_e, 4),
                "rho_e": round(self.rho_e, 4), "k_u": round(self.k_u, 4)}


def estimate_from_circle(radius_mm: float, a_plate_mm2: float) -> FortifyEstimate | None:
    """从新鲜的 ``0x0A05`` 反推名义面积。面积参数须是对方的基准板面积。"""
    radius_mm = float(radius_mm)
    if not math.isfinite(radius_mm) or radius_mm <= 0:
        return None
    k_e = k_from_circle(radius_mm, a_plate_mm2)
    if not 0.0 < k_e < 1.0:
        return None
    return FortifyEstimate(radius_mm=radius_mm, k_e=k_e, rho_e=rho_from_k(k_e),
                           k_u=(1.0 - k_e) / (1.0 + 3.0 * k_e))


def has_active_zone(info: "RadarInfoLike") -> bool:
    """``0x020E``：此刻有没有生效中的加固区——**只看 ``armor_active`` 位**。

    生效位为零时忽略圆心和半径字段。生效圆的半径以最新回报为准。
    """
    return bool(getattr(info, "armor_active", False))


def k_u_from_own_circle(radius_mm: float, a_plate_mm2: float) -> float | None:
    """把生效中的 ``0x020E`` 半径换成名义面积占比。调用方先检查生效位。"""
    radius_mm = float(radius_mm)
    if not math.isfinite(radius_mm) or radius_mm <= 0:
        return None
    return k_from_circle(radius_mm, a_plate_mm2)


# ---------------------------------------------------------------------------
# 伤害比 R_eta
# ---------------------------------------------------------------------------
RECENT_DAMAGE_S = 3.0


class DamageRatio:
    """诊断窗口内的净掉血交换，按造成伤害一方的当前存活数归一。

    两路血量可分别观测。``t`` 和查询的 ``now`` 必须使用同一个单调时钟。
    只累计窗口内相邻观测的下降沿。断流后的第一帧重新建立基线。
    """

    def __init__(self, *, window_s: float = 10.0, min_samples: int = 5,
                 max_gap_s: float = 1.0) -> None:
        if not math.isfinite(window_s) or window_s <= 0:
            raise ValueError("window_s 必须为正且有限")
        if not math.isfinite(max_gap_s) or max_gap_s <= 0:
            raise ValueError("max_gap_s 必须为正且有限")
        self.window_s = float(window_s)
        self.min_samples = int(min_samples)
        self.max_gap_s = float(max_gap_s)
        self._ally: deque[tuple[float, dict[str, int]]] = deque()
        self._enemy: deque[tuple[float, dict[str, int]]] = deque()

    def observe(self, t: float, ally_hp: Mapping[str, int] | None = None,
                enemy_hp: Mapping[str, int] | None = None) -> None:
        if not math.isfinite(t):
            raise ValueError("观测时间必须为有限值")
        if ally_hp:
            self._append(self._ally, t, ally_hp)
        if enemy_hp:
            self._append(self._enemy, t, enemy_hp)

    def _append(self, samples: deque[tuple[float, dict[str, int]]],
                t: float, hp: Mapping[str, int]) -> None:
        if samples:
            gap = t - samples[-1][0]
            if gap <= 0:
                return
            if gap > self.max_gap_s:
                samples.clear()
        # 双倍易伤使用独立的近期掉血窗口，诊断窗口可以更短。
        keep_s = max(self.window_s, RECENT_DAMAGE_S) if samples is self._enemy else self.window_s
        while samples and samples[0][0] < t - keep_s:
            samples.popleft()
        samples.append((t, dict(hp)))

    def enemy_activity(self, *, now: float) -> dict[str, bool] | None:
        """按角色返回存活对手近期是否掉血。None 表示缺少新鲜血量。"""
        if not self._enemy or not 0 <= now - self._enemy[-1][0] <= self.max_gap_s:
            return None
        activity = {}
        for role, current in self._enemy[-1][1].items():
            if current <= 0:
                continue
            activity[role] = False
            for stamp, hp in reversed(self._enemy):
                if now - stamp > RECENT_DAMAGE_S or hp.get(role, 0) <= 0:
                    break  # 复活前的掉血不计入本次交战
                if hp[role] > current:
                    activity[role] = True
                    break
                current = hp[role]
        return activity

    def _summarize(self, samples: deque[tuple[float, dict[str, int]]],
                   now: float) -> tuple[int, int, int]:
        if not samples or not 0 <= now - samples[-1][0] <= self.max_gap_s:
            return 0, 0, 0
        recent = [hp for t, hp in samples if now - t <= self.window_s]
        if not recent:
            return 0, 0, 0
        alive = sum(hp > 0 for hp in recent[-1].values())
        damage = sum(
            max(0, old - after[name])
            for before, after in zip(recent, recent[1:])
            for name, old in before.items()
            if name in after
        )
        return len(recent), alive, damage

    def _measure(self, now: float) -> tuple[float | None, int, int, int]:
        ally_samples, alive_own, d_own = self._summarize(self._ally, now)
        enemy_samples, alive_foe, d_foe = self._summarize(self._enemy, now)
        samples = min(ally_samples, enemy_samples)
        value = None
        if samples >= self.min_samples and d_own > 0:
            our_per_shooter = d_foe / max(1, alive_own)
            their_per_shooter = d_own / max(1, alive_foe)
            value = our_per_shooter / their_per_shooter
        return value, samples, alive_own, alive_foe

    def value(self, *, now: float) -> float | None:
        """样本不足、任一路过期或己方没有观测到掉血时返回 ``None``。"""
        return self._measure(now)[0]

    def snapshot(self, *, now: float) -> dict:
        value, samples, alive_own, alive_foe = self._measure(now)
        return {
            "r_eta": None if value is None else round(value, 3),
            "samples": samples,
            "alive_own": alive_own,
            "alive_foe": alive_foe,
            "window_s": self.window_s,
        }

    def reset(self) -> None:
        self._ally.clear()
        self._enemy.clear()
