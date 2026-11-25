"""装甲加固决策的纯估计量：``k_e → ρ_E → k_u``，以及 ``R_eta`` 兜底。

## 规则原文（2027 规则手册 V1.0.0 §5.2）

- 准确率 ``Λ``，相对准确率 ``ρ = Λ_己方 / Λ_对方``
- 可加固区域面积 ``A = 装甲板面积 × ρ² / (2 + ρ)``
- 服务器下发的是**半径**（`0x020E` / `0x0A05` 的圆），所以先算面积占比
  ``k = π r² / 装甲板面积``，再反解 ``ρ``：由 ``k = ρ²/(2+ρ)`` 得
  ``ρ = (k + sqrt(k² + 8k)) / 2``。
- 己方的 ``k_u`` 用对方的 ``ρ_E`` 反过来算：``ρ_own = 1/ρ_E``，代入面积公式
  得 ``k_u = 1 / (2ρ_E² + ρ_E)``。

三条判据都是**无量纲比值**，毫米数只在配置里（`fortify.a_plate_mm2`、`center_mm`）——
装甲板一改版，改配置就行，代码不动。

判据线换算成半径：``k_u = 0.6`` 恰好落在半径 **35.8946mm**（``ρ_E = 0.6965``）。
协议里 ``armor_radius_mm`` 是整数毫米，所以实操上 **35mm 过、36mm 不过**：
36mm 对应 ``k_u = 0.5968``，已经在 0.6 以下。别把「36mm 就放」写进任何判据。

半径 ≤ 0 在协议里是「**暂无加固情报**」，不是「对方散布无穷大」——所以
``estimate_from_circle`` 对它返回 ``None``，绝不返回 ``k_u = 1.0``（那是 fail-open：
少判一次半径就会变成「能盖满整块板，立刻放」）。我方 ``0x020E`` 有没有区看
``armor_active`` 位，不看半径（没有生效区域时服务器可能仍填上一次的半径）。

两个方向别混：``0x0A05`` 是**对方**的圆，要反解 ``ρ_E`` 再算我们的 ``k_u``；
``0x020E`` 是**我方**的圆，``πr²/A_plate`` 直接就是我方真实的 ``k_u``，
只用于事后验证与论文，不要拿它走反解。

## `R_eta`（没有对手圆时的兜底）

``R_eta = (对方累计掉血 / 己方存活数) / (己方累计掉血 / 对方存活数)``。

两边都除以**出手方**人数，不是挨打方：对方掉的血是我们打出来的，按我们的人数摊；
我们掉的血是对方打出来的，按他们的人数摊。除以挨打方会把「对面掉人」放大到十几倍
——而那恰好是最想出手的时刻，加固又不可撤销。

只累加**下降沿**：回血、复活、上限变化都不算伤害。窗口滑动，
样本不足时返回 ``None``（宁可说"不知道"，也不用半截数据下决策）。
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
    """服务器给的圆半径 → 占装甲板面积的比例 ``k``。

    ``radius_mm`` 是服务器下发的加固圆半径（mm），``a_plate_mm2`` 是单块装甲板
    面积（mm²，配置项）。半径 ≤ 0 或面积 ≤ 0 时返回 0（没有加固区）。
    """
    plate = float(a_plate_mm2)
    if plate <= 0:
        raise ValueError("a_plate_mm2 必须为正")
    radius = max(0.0, float(radius_mm))
    return math.pi * radius * radius / plate


def rho_from_k(k: float) -> float:
    """面积占比 ``k = ρ²/(2+ρ)`` → 相对准确率 ``ρ = (k + sqrt(k²+8k))/2``。"""
    k = max(0.0, float(k))
    return (k + math.sqrt(k * k + 8.0 * k)) / 2.0


def k_from_rho(rho: float) -> float:
    """相对准确率 → 面积占比 ``ρ²/(2+ρ)``。"""
    rho = max(0.0, float(rho))
    return rho * rho / (2.0 + rho)


def k_u_from_rho_e(rho_e: float) -> float:
    """对方相对准确率 → 我们的可加固占比。

    ``ρ_own = 1/ρ_E``，代入 ``ρ²/(2+ρ)`` 化简得 ``1/(2ρ_E² + ρ_E)``。

    注意 ``ρ_E = 0 → 1.0`` 只是**数学极限**（对方散布无穷大），不代表「没有情报」。
    没有情报时服务器给的是半径 0，走 ``estimate_from_circle`` 会返回 ``None``；
    别把这个 1.0 当成「可以放」。
    """
    rho_e = float(rho_e)
    if rho_e <= 0:
        return 1.0
    return 1.0 / (2.0 * rho_e * rho_e + rho_e)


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
    """**对方**的圆 → ``k_e``/``ρ_E``/``k_u``；半径 ≤ 0 返回 ``None``。

    只用于 ``0x0A05``（对方装甲板的加固圆）：由对方的面积占比反解对方的 ``ρ_E``，
    再用 ``k_u = 1/(2ρ_E²+ρ_E)`` 得到我们的可加固占比。

    协议 ``0x0A05`` 字节 45 / ``0x020E`` 的语义是「0 = 暂无加固情报」，
    不是「对方散布无穷大」。这里返回 ``None`` 而不是 ``k_u = 1.0``：
    少判一次半径也只会得到「不知道」，不会得到「立刻放」。
    """
    if float(radius_mm) <= 0:
        return None
    k_e = k_from_circle(radius_mm, a_plate_mm2)
    rho_e = rho_from_k(k_e)
    return FortifyEstimate(radius_mm=float(radius_mm), k_e=k_e, rho_e=rho_e,
                           k_u=k_u_from_rho_e(rho_e))


def has_active_zone(info: "RadarInfoLike") -> bool:
    """``0x020E``：此刻有没有生效中的加固区——**只看 ``armor_active`` 位**。

    没有生效区域时服务器可能仍填上一次的圆心半径，拿半径判会把残留值当成正在生效的
    加固区（``placed`` 锁存也由此判断）。
    """
    return bool(getattr(info, "armor_active", False))


def k_u_from_own_circle(radius_mm: float, a_plate_mm2: float) -> float | None:
    """**我方** ``0x020E`` 的圆 → 我方实际 ``k_u``；半径 ≤ 0 返回 ``None``。

    这是直接量，不做反解：服务器按我方的 ``ρ_own`` 算出加固区面积再下发半径，
    所以 ``πr²/A_plate`` 就是我们真实的 ``k_u``。**不要**把它喂给
    ``estimate_from_circle``——那条路是「对方圆 → ρ_E → 我们的 k_u」，
    套在我方圆上会二次反转，得到一个假数。

    用途是事后验证和论文：圆落下去之后回读，确认服务器真按我们的估计给了面积。
    """
    if float(radius_mm) <= 0:
        return None
    return k_from_circle(radius_mm, a_plate_mm2)


# ---------------------------------------------------------------------------
# 伤害比 R_eta
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _DamageEvent:
    t: float
    side: str      # "own" / "foe"
    amount: float


class DamageRatio:
    """滑动窗口里的「对方掉血/我方掉血」，按存活数归一。

    用法::

        ratio = DamageRatio(window_s=10.0)
        ratio.observe(t=1.0, ally_hp={"1": 200, "3": 150},
                      enemy_hp={"1": 200, "3": 150})
        ...
        value = ratio.value()   # None = 样本不足

    只累加下降沿：``hp`` 变大（回血/复活）不计伤害，之后重新掉血才计。

    ``R_eta`` 用的是**伤害**不是命中数，42mm 和 17mm 单发伤害差很多，它只是
    「命中率之比」的代理量。阈值 2.1 加 10s 去抖能吸收一部分，但这层近似要记住。
    """

    def __init__(self, *, window_s: float = 10.0, min_samples: int = 5) -> None:
        if window_s <= 0:
            raise ValueError("window_s 必须为正")
        self.window_s = float(window_s)
        self.min_samples = int(min_samples)
        self._events: deque[_DamageEvent] = deque()
        self._previous: tuple[float, Mapping[str, int], Mapping[str, int]] | None = None
        self._samples = 0
        self._last_t: float | None = None
        self._alive_own = 0
        self._alive_foe = 0

    # -- 输入 -------------------------------------------------------------
    def observe(self, t: float, ally_hp: Mapping[str, int],
                enemy_hp: Mapping[str, int]) -> None:
        t = float(t)
        self._last_t = t
        self._alive_own = sum(1 for hp in ally_hp.values() if int(hp) > 0)
        self._alive_foe = sum(1 for hp in enemy_hp.values() if int(hp) > 0)
        if self._previous is not None:
            _, prev_ally, prev_foe = self._previous
            self._accumulate(t, prev_ally, ally_hp, "own")
            self._accumulate(t, prev_foe, enemy_hp, "foe")
        else:
            self._samples = 0
        self._previous = (t, dict(ally_hp), dict(enemy_hp))
        self._samples += 1
        self._prune(t)

    def _accumulate(self, t: float, before: Mapping[str, int],
                    after: Mapping[str, int], side: str) -> None:
        for name, old in before.items():
            new = after.get(name)
            if new is None:
                continue
            drop = int(old) - int(new)
            if drop > 0:            # 只认下降沿；回血/复活那一下直接丢
                self._events.append(_DamageEvent(t=t, side=side, amount=float(drop)))

    def _prune(self, now: float) -> None:
        horizon = now - self.window_s
        while self._events and self._events[0].t < horizon:
            self._events.popleft()

    # -- 输出 -------------------------------------------------------------
    def value(self) -> float | None:
        """``R_eta``；样本不足或己方没掉血时为 ``None``。

        两边都除以**出手方**存活数：``d_foe`` 是我们打出来的（除以 ``alive_own``），
        ``d_own`` 是对方打出来的（除以 ``alive_foe``）。除以挨打方会把「对面掉人」
        放大十几倍，而那正是最想出手的时刻。
        """
        if self._samples < self.min_samples:
            return None
        d_own = sum(event.amount for event in self._events if event.side == "own")
        d_foe = sum(event.amount for event in self._events if event.side == "foe")
        if d_own <= 0:
            return None
        our_per_shooter = d_foe / max(1, self._alive_own)
        their_per_shooter = d_own / max(1, self._alive_foe)
        return our_per_shooter / their_per_shooter

    def snapshot(self) -> dict:
        value = self.value()
        return {
            "r_eta": None if value is None else round(value, 3),
            "samples": self._samples,
            "alive_own": self._alive_own,
            "alive_foe": self._alive_foe,
            "window_s": self.window_s,
        }

    def reset(self) -> None:
        self._events.clear()
        self._previous = None
        self._samples = 0
        self._last_t = None
        self._alive_own = 0
        self._alive_foe = 0
