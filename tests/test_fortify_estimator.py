"""加固估计量：圆 → k → ρ → k_u，以及伤害比 R_eta。

规则原文（2027 规则手册 V1.0.0 §5.2）：

- ``A = 装甲板面积 × ρ²/(2+ρ)``
- ``k = A / 装甲板面积``，反解 ``ρ = (k + sqrt(k²+8k))/2``
- 己方的 ``k_u`` 用对方 ``ρ_E`` 反算：``1/(2ρ_E² + ρ_E)``

这三个数必须自洽：``k_e = 0.1815 ↔ ρ_E = 0.70 ↔ k_u = 0.595``，
与手册里「``k_u ≥ 0.6`` 等价 ``ρ_E ≤ 0.70``」对齐。测试把它们钉死。
"""

from __future__ import annotations

import math

import pytest

from jg_radar.fortify.estimator import (
    DamageRatio,
    estimate_from_circle,
    k_from_circle,
    k_from_rho,
    k_u_from_rho_e,
    rho_from_k,
)

A_PLATE = 22500.0  # 15cm×15cm 占位（config/fortify.a_plate_mm2）


def test_the_three_anchor_numbers_from_the_rules():
    """36mm ≈ 18.1% ↔ ρ_E ≈ 0.70 ↔ k_u ≈ 0.596：手册里那两个门槛是同一件事。

    36.0mm 只是工程近似（精确到 ρ_E=0.70 要 36.03mm），所以容差按 1e-3 取，
    不把「18.15%」这种写死的小数当成协议常数。
    """
    k_e = k_from_circle(36.0, A_PLATE)
    assert k_e == pytest.approx(0.181, abs=1e-3)

    rho = rho_from_k(k_e)
    assert rho == pytest.approx(0.70, abs=0.01)

    k_u = k_u_from_rho_e(rho)
    assert k_u == pytest.approx(0.60, abs=0.01)
    # 判据本身：k_u ≥ 0.6 等价于对方 ρ_E ≤ 0.70
    assert k_u >= 0.6 - 0.01


def test_rho_and_k_are_inverses():
    for rho in (0.1, 0.5, 0.7, 1.0, 2.0, 5.0):
        assert rho_from_k(k_from_rho(rho)) == pytest.approx(rho, rel=1e-9)


def test_zero_spread_means_the_whole_plate():
    assert k_u_from_rho_e(0.0) == 1.0
    assert k_from_circle(0.0, A_PLATE) == 0.0


def test_bigger_circle_means_worse_for_us():
    """对方圆越大 = 他们打得越准 = 我们的可加固区域越小。"""
    small = estimate_from_circle(20.0, A_PLATE)
    big = estimate_from_circle(60.0, A_PLATE)
    assert big.k_e > small.k_e
    assert big.rho_e > small.rho_e
    assert big.k_u < small.k_u


def test_plate_area_must_be_positive():
    with pytest.raises(ValueError, match="a_plate_mm2"):
        k_from_circle(36.0, 0.0)


# ---------------------------------------------------------------------------
# 伤害比
# ---------------------------------------------------------------------------
def make_ratio(**kwargs) -> DamageRatio:
    return DamageRatio(window_s=kwargs.pop("window_s", 10.0),
                       min_samples=kwargs.pop("min_samples", 2))


def test_damage_ratio_is_alive_normalized():
    """四打四：双方各掉血 100/人，但对方死了 3 个 → 按存活数归一后对方吃亏。"""
    ratio = make_ratio()
    ratio.observe(0.0, {"1": 200, "3": 200, "4": 200, "7": 200},
                  {"1": 200, "3": 200, "4": 200, "7": 200})
    ratio.observe(1.0, {"1": 100, "3": 200, "4": 200, "7": 200},
                  {"1": 0, "3": 0, "4": 0, "7": 100})
    # d_own=100/4=25；d_foe=700/1=700 → 28
    assert ratio.value() == pytest.approx(28.0)


def test_regeneration_never_counts_as_damage():
    ratio = make_ratio()
    ratio.observe(0.0, {"1": 100, "3": 200}, {"1": 100, "3": 200})
    ratio.observe(1.0, {"1": 100, "3": 200}, {"1": 100, "3": 200})
    ratio.observe(2.0, {"1": 100, "3": 200}, {"1": 100, "3": 200})  # 回血不影响
    ratio.observe(3.0, {"1": 50, "3": 200}, {"1": 60, "3": 200})    # 各掉 50/40
    # R_eta = 对方掉血 / 我方掉血 = 40/50（我方挨打更多 → 比值 <1）
    assert ratio.value() == pytest.approx(40 / 50, rel=1e-9)


def test_respawn_then_damage_counts_only_the_drop():
    ratio = make_ratio()
    ratio.observe(0.0, {"1": 100}, {"1": 100})
    ratio.observe(1.0, {"1": 0}, {"1": 100})      # 己方阵亡：掉 100
    ratio.observe(2.0, {"1": 100}, {"1": 100})    # 复活回满：不算伤害
    ratio.observe(3.0, {"1": 40}, {"1": 100})     # 再掉 60
    # 己方累计 160、对方 0 → R_eta = 0（我们单方面挨打）
    assert ratio.value() == pytest.approx(0.0)


def test_returns_none_until_enough_samples():
    ratio = make_ratio(min_samples=3)
    ratio.observe(0.0, {"1": 100}, {"1": 100})
    assert ratio.value() is None
    ratio.observe(1.0, {"1": 90}, {"1": 80})
    assert ratio.value() is None
    ratio.observe(2.0, {"1": 90}, {"1": 80})
    assert ratio.value() is not None


def test_old_damage_rolls_out_of_the_window():
    ratio = make_ratio(window_s=1.0, min_samples=2)
    ratio.observe(0.0, {"1": 100}, {"1": 100})
    ratio.observe(0.5, {"1": 50}, {"1": 50})       # 各掉 50
    ratio.observe(2.0, {"1": 50}, {"1": 50})       # 时间跳过窗口，老事件滚出
    ratio.observe(2.5, {"1": 40}, {"1": 30})       # 新掉 10/20
    assert ratio.value() == pytest.approx(2.0)


def test_window_s_must_be_positive():
    with pytest.raises(ValueError):
        DamageRatio(window_s=0.0)
