"""用规则 §5.2 的独立手算值核对加固面积，并验证掉血诊断的窗口。"""

from __future__ import annotations

import math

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


def test_area_equation_matches_rulebook():
    assert k_from_rho(1.0) == pytest.approx(1 / 3)
    assert k_from_rho(2.0) == pytest.approx(2 / 3)
    assert rho_from_k(0.5) == pytest.approx(math.sqrt(2.0))
    assert k_from_rho(0.70) == pytest.approx(49 / 249)
    assert k_u_from_rho_e(0.70) == pytest.approx(50 / 99)


def test_enemy_circle_inversion_matches_rulebook():
    # 对方占 20% 对应 ρ_E²=1/2，己方名义占比恰为 1/2。
    estimate = estimate_from_circle(math.sqrt(0.2 * A_PLATE / math.pi), A_PLATE)
    assert estimate is not None
    assert estimate.k_e == pytest.approx(0.2)
    assert estimate.rho_e == pytest.approx(math.sqrt(0.5))
    assert estimate.k_u == pytest.approx(0.5)
    assert estimate_from_circle(35.0, A_PLATE).k_u == pytest.approx(0.54784, abs=1e-5)


def test_no_intel_radius_is_none_not_whole_plate():
    """半径 0 是「暂无加固情报」，必须返回 None；返回 k_u=1.0 就是 fail-open。"""
    assert estimate_from_circle(0.0, A_PLATE) is None
    assert estimate_from_circle(-3.0, A_PLATE) is None
    assert estimate_from_circle(float("nan"), A_PLATE) is None
    assert estimate_from_circle(100.0, A_PLATE) is None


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
    assert inverted.k_u == pytest.approx(1 / 7, abs=1e-3)
    assert inverted.k_u != pytest.approx(0.6, abs=0.05)


def test_rho_and_k_are_inverses():
    for rho in (0.1, 0.5, 0.7, 1.0, 2.0, 5.0):
        assert rho_from_k(k_from_rho(rho)) == pytest.approx(rho, rel=1e-9)


def test_zero_enemy_relative_accuracy_gives_the_limit():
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
    R_eta = 175/100 = 1.75。
    （除以挨打方会得到 28，差 16 倍。）
    """
    ratio = make_ratio()
    ratio.observe(0.0, {"1": 200, "3": 200, "4": 200, "7": 200},
                  {"1": 200, "3": 200, "4": 200, "7": 200})
    ratio.observe(1.0, {"1": 100, "3": 200, "4": 200, "7": 200},
                  {"1": 0, "3": 0, "4": 0, "7": 100})
    assert ratio.value(now=1.0) == pytest.approx(1.75)


def test_normalization_is_neutral_when_both_sides_are_full():
    """双方存活数相等时，归一不改变结果——除数换了也不该影响这种局面。"""
    ratio = make_ratio()
    ratio.observe(0.0, {"1": 200, "3": 200}, {"1": 200, "3": 200})
    # 我方掉 100（1 号 200→100），对方掉 200（两台各 200→100），双方都还活着
    ratio.observe(1.0, {"1": 100, "3": 200}, {"1": 100, "3": 100})
    # d_foe = 200 / 2 = 100；d_own = 100 / 2 = 50 → 2.0，与不归一 200/100 相同
    assert ratio.value(now=1.0) == pytest.approx(2.0)


def test_regeneration_never_counts_as_damage():
    ratio = make_ratio()
    ratio.observe(0.0, {"1": 100, "3": 200}, {"1": 100, "3": 200})
    ratio.observe(1.0, {"1": 100, "3": 200}, {"1": 100, "3": 200})
    ratio.observe(2.0, {"1": 100, "3": 200}, {"1": 100, "3": 200})  # 回血不影响
    ratio.observe(3.0, {"1": 50, "3": 200}, {"1": 60, "3": 200})    # 各掉 50/40
    # R_eta = 对方掉血 / 我方掉血 = 40/50（我方挨打更多 → 比值 <1）
    assert ratio.value(now=3.0) == pytest.approx(40 / 50, rel=1e-9)


def test_respawn_then_damage_counts_only_the_drop():
    ratio = make_ratio()
    ratio.observe(0.0, {"1": 100}, {"1": 100})
    ratio.observe(1.0, {"1": 0}, {"1": 100})      # 己方阵亡：掉 100
    ratio.observe(2.0, {"1": 100}, {"1": 100})    # 复活回满：不算伤害
    ratio.observe(3.0, {"1": 40}, {"1": 100})     # 再掉 60
    # 己方累计 160、对方 0 → R_eta = 0（我们单方面挨打）
    assert ratio.value(now=3.0) == pytest.approx(0.0)


def test_returns_none_until_enough_samples():
    ratio = make_ratio(min_samples=3)
    ratio.observe(0.0, {"1": 100}, {"1": 100})
    assert ratio.value(now=0.0) is None
    ratio.observe(1.0, {"1": 90}, {"1": 80})
    assert ratio.value(now=1.0) is None
    ratio.observe(2.0, {"1": 90}, {"1": 80})
    assert ratio.value(now=2.0) is not None


def test_old_damage_rolls_out_of_the_window():
    ratio = make_ratio(window_s=1.0, min_samples=2)
    ratio.observe(0.0, {"1": 100}, {"1": 100})
    ratio.observe(0.5, {"1": 50}, {"1": 50})       # 各掉 50
    ratio.observe(2.0, {"1": 50}, {"1": 50})       # 时间跳过窗口，老事件滚出
    ratio.observe(2.5, {"1": 40}, {"1": 30})       # 新掉 10/20
    assert ratio.value(now=2.5) == pytest.approx(2.0)


def test_sample_count_is_limited_to_the_query_window():
    ratio = make_ratio(window_s=1.0, min_samples=3)
    ratio.observe(0.0, {"1": 100}, {"1": 100})
    ratio.observe(0.5, {"1": 90}, {"1": 80})
    ratio.observe(1.2, {"1": 80}, {"1": 60})
    assert ratio.snapshot(now=1.2)["samples"] == 2
    assert ratio.value(now=1.2) is None


def test_both_hp_streams_must_be_fresh_and_reconnect_sets_a_new_baseline():
    ratio = make_ratio()
    ratio.observe(0.0, {"1": 100}, {"1": 100})
    ratio.observe(0.3, {"1": 90}, {"1": 80})
    assert ratio.value(now=0.3) == pytest.approx(2.0)
    ratio.observe(1.2, ally_hp={"1": 80})
    assert ratio.value(now=1.4) is None
    ratio.observe(1.5, enemy_hp={"1": 30})
    assert ratio.value(now=1.5) is None
    ratio.observe(1.6, enemy_hp={"1": 20})
    assert ratio.value(now=1.6) == pytest.approx(0.5)


def test_window_s_must_be_positive():
    with pytest.raises(ValueError):
        DamageRatio(window_s=0.0)


def test_enemy_activity_uses_only_recent_damage_to_living_targets():
    ratio = DamageRatio()
    assert ratio.enemy_activity(now=0.0) is None
    ratio.observe(0.0, enemy_hp={"1": 200, "3": 120, "4": 100, "7": 0})
    ratio.observe(0.5, enemy_hp={"1": 180, "3": 0, "4": 110, "7": 0})
    assert ratio.enemy_activity(now=0.5) == {"1": True, "4": False}
    ratio.observe(1.0, enemy_hp={"1": 0, "3": 100, "4": 90})
    ratio.observe(1.5, enemy_hp={"1": 200, "3": 100, "4": 90})
    assert ratio.enemy_activity(now=1.5) == {"1": False, "3": False, "4": True}
    for t in (2.5, 3.5, 4.5):
        ratio.observe(t, enemy_hp={"1": 200, "3": 100, "4": 90})
    assert ratio.enemy_activity(now=4.5) == {"1": False, "3": False, "4": False}
    assert ratio.enemy_activity(now=5.6) is None
    ratio.observe(6.0, enemy_hp={"1": 100})
    assert ratio.enemy_activity(now=6.0) == {"1": False}
