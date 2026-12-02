"""配置文件与代码默认值的一致性。

这条测试的存在理由是一起真实事故：`schema.py` 把 `dwell_s` 从 0.3 改成 0.2，
但 `config/default.yaml` 里还写着 0.3——**yaml 覆盖代码默认值**，于是改动在
真实运行里从来没生效过，只有走 dataclass 默认值的单元测试看到的是 0.2。

所以：改任何默认参数，必须同时改 `config/default.yaml`，并且在这里被逐字段
比对。以后再漂移，这条测试先红，而不是等实跑数据对不上才发现。
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from jg_radar.config.loader import load_config
from jg_radar.config.schema import ConfigError, FortifyConfig, FuseConfig, RadarConfig

DEFAULT_YAML = Path(__file__).resolve().parents[1] / "config" / "default.yaml"


@pytest.fixture(scope="module")
def default_config():
    return load_config(DEFAULT_YAML)


def test_dwell_is_two_hundred_ms(default_config):
    """admin 指出的那一条：加载 yaml 后必须是 0.2，不是 0.3。"""
    assert default_config.fuse.dwell_s == pytest.approx(0.2)


def test_stale_mark_is_half_a_second(default_config):
    assert default_config.fuse.stale_mark_s == pytest.approx(0.5)


def test_yaml_fuse_section_does_not_drift_from_schema(default_config):
    """``fuse`` 整段的逐字段比对。

    刻意做**全量**比对而不是只盯几个数：漏掉的字段正是下次会漂移的那个。
    真有需要偏离代码默认值的参数，改 schema 默认值或把它从这份比对里显式
    排除，都比让它悄悄不一致强。
    """
    defaults = FuseConfig()
    drifted = [
        (field.name, getattr(default_config.fuse, field.name), getattr(defaults, field.name))
        for field in dataclasses.fields(FuseConfig)
        if getattr(default_config.fuse, field.name) != getattr(defaults, field.name)
    ]
    assert drifted == [], f"config/default.yaml 与 schema 默认值不一致：{drifted}"


def test_yaml_fortify_section_does_not_drift_from_schema(default_config):
    """``fortify`` 段同样逐字段比对——新加的配置最容易只写一边。"""
    defaults = FortifyConfig()
    drifted = [
        (field.name, getattr(default_config.fortify, field.name), getattr(defaults, field.name))
        for field in dataclasses.fields(FortifyConfig)
        if getattr(default_config.fortify, field.name) != getattr(defaults, field.name)
    ]
    assert drifted == [], f"config/default.yaml 与 schema 默认值不一致：{drifted}"


def test_live_fortify_stays_off_by_default(default_config):
    """红线：模块规格发布前，配置里不许把真机发射打开。"""
    assert default_config.fortify.allow_live_fortify is False


@pytest.mark.parametrize("area", [0, -1, float("inf"), float("nan"), "22500"])
def test_invalid_fortify_plate_area_is_rejected(area):
    with pytest.raises(ConfigError, match=r"fortify\.a_plate_mm2"):
        RadarConfig.from_dict({"fortify": {"a_plate_mm2": area}})


def test_fortify_geometry_defaults_to_unknown_and_accepts_existing_overrides(default_config):
    assert default_config.fortify.a_plate_mm2 is None
    assert default_config.fortify.plate_size_mm is None
    assert default_config.fortify.center_mm is None
    fortify = RadarConfig.from_dict({"fortify": {"a_plate_mm2": 22500, "center_mm": [75, 75]}}).fortify
    assert fortify.a_plate_mm2 == 22500.0
    assert fortify.center_mm == (75.0, 75.0)


def test_fortify_plate_width_and_height_load_from_yaml_shape():
    config = RadarConfig.from_dict({"fortify": {"plate_size_mm": [135, 60]}})
    assert config.fortify.plate_size_mm == (135.0, 60.0)
    with pytest.raises(ConfigError, match=r"fortify\.plate_size_mm"):
        RadarConfig.from_dict({"fortify": {"plate_size_mm": [135, -60]}})
