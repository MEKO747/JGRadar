"""加固估计量：圆 → k → ρ → k_u，以及伤害比 R_eta。

规则原文（2027 规则手册 V1.0.0 §5.2）：

- ``A = 装甲板面积 × ρ²/(2+ρ)``
- ``k = A / 装甲板面积``，反解 ``ρ = (k + sqrt(k²+8k))/2``
- 己方的 ``k_u`` 用对方 ``ρ_E`` 反算：``1/(2ρ_E² + ρ_E)``

锚点：``ρ_E = 0.70`` ↔ ``k_e = 0.1815`` ↔ ``k_u = 0.5952``（36.052mm）。
判据线 ``k_u = 0.6`` 落在半径 **35.8946mm**：35.89mm 过（0.6001），
35.90mm 已经不过（0.5998）；36mm 对应 ``k_u = 0.5968``。
协议里半径是整数毫米，所以实操就是 35mm 过、36mm 不过。
"""

from __future__ import annotations

import pytest

from jg_radar.fortify.estimator import (
    DamageRatio,
    estimate_from_circle,
    has_active_zone,
    k_from_circle,
    k_from_rho,
    k_u_from_own_circle,
    k_u_from_rho_e,
    rho_from_k,
)

A_PLATE = 22500.0  # 15cm×15cm 占位（config/fortify.a_plate_mm2）


def test_the_three_anchor_numbers_from_the_rules():
    """ρ_E = 0.70 ↔ k_e = 0.1815 ↔ k_u = 0.5952：手册那两个门槛是同一件事。

    用精确的 ρ_E = 0.70 做锚点，不拿「36mm」当协议常数（36mm 已经是 0.5968）。
    """
    k_e = k_from_rho(0.70)
    assert k_e == pytest.approx(0.1815, abs=1e-4)
    assert rho_from_k(k_e) == pytest.approx(0.70, rel=1e-9)
    k_u = k_u_from_rho_e(0.70)
    assert k_u == pytest.approx(0.5952, abs=1e-4)
    # 判据：k_u ≥ 0.6 等价于对方 ρ_E ≤ 0.70（0.70 处刚好略低于线，符合手册）
    assert k_u < 0.6


def test_the_release_line_is_35_89mm_not_36mm():
    """36mm 已经过不了线（k_u = 0.5968）；边界精确在 35.8946mm。"""
    below = estimate_from_circle(35.89, A_PLATE)
    above = estimate_from_circle(35.90, A_PLATE)
    at_36 = estimate_from_circle(36.0, A_PLATE)
    assert below is not None and above is not None and at_36 is not None
    assert below.k_u > 0.6
    assert above.k_u < 0.6
    assert at_36.k_u == pytest.approx(0.5968, abs=1e-4)
    # 整数毫米：35 过、36 不过
    assert estimate_from_circle(35.0, A_PLATE).k_u > 0.6


def test_no_intel_radius_is_none_not_whole_plate():
    """半径 0 是「暂无加固情报」，必须返回 None；返回 k_u=1.0 就是 fail-open。"""
    assert estimate_from_circle(0.0, A_PLATE) is None
    assert estimate_from_circle(-3.0, A_PLATE) is None


def test_has_active_zone_uses_armor_active_not_radius():
    """我方 0x020E：没有生效区域时服务器可能仍填上一次的半径，只看 armor_active。"""

    class Info:
        def __init__(self, active, radius):
            self.armor_active = active
            self.armor_radius_mm = radius

    assert has_active_zone(Info(False, 36)) is False
    assert has_active_zone(Info(True, 0)) is True


def test_own_circle_radius_is_our_k_u_directly():
    """我方圆的半径占比就是真实 k_u；走反解会得到假数，两种算法必须分开。"""
    # 我方 k_u = 0.6 对应半径 sqrt(0.6 × A_plate / π) ≈ 65.55mm
    assert k_u_from_own_circle(65.55, A_PLATE) == pytest.approx(0.6, abs=1e-3)
    assert k_u_from_own_circle(0.0, A_PLATE) is None

    # 同一个半径走「对方圆 → ρ_E → 我们的 k_u」会得到完全不同的数（二次反转）
    inverted = estimate_from_circle(65.55, A_PLATE)
    assert inverted is not None
    assert inverted.k_u == pytest.approx(0.180, abs=0.01)
    assert inverted.k_u != pytest.approx(0.6, abs=0.05)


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
    assert small is not None and big is not None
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
    """己方 4 活掉 100、对方 1 活掉 700：两边都除以出手方人数。

    d_foe = 700 是我们打出去的 → 除以我方 4 台 = 175；
    d_own = 100 是对方打出来的 → 除以对方 1 台 = 100；
    R_eta = 175/100 = 1.75，不到 2.1 的线 → 不放。
    （除以挨打方会得到 28，差 16 倍。）
    """
    ratio = make_ratio()
    ratio.observe(0.0, {"1": 200, "3": 200, "4": 200, "7": 200},
                  {"1": 200, "3": 200, "4": 200, "7": 200})
    ratio.observe(1.0, {"1": 100, "3": 200, "4": 200, "7": 200},
                  {"1": 0, "3": 0, "4": 0, "7": 100})
    assert ratio.value() == pytest.approx(1.75)


def test_normalization_is_neutral_when_both_sides_are_full():
    """双方存活数相等时，归一不改变结果——除数换了也不该影响这种局面。"""
    ratio = make_ratio()
    ratio.observe(0.0, {"1": 200, "3": 200}, {"1": 200, "3": 200})
    # 我方掉 100（1 号 200→100），对方掉 200（两台各 200→100），双方都还活着
    ratio.observe(1.0, {"1": 100, "3": 200}, {"1": 100, "3": 100})
    # d_foe = 200 / 2 = 100；d_own = 100 / 2 = 50 → 2.0，与不归一 200/100 相同
    assert ratio.value() == pytest.approx(2.0)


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
