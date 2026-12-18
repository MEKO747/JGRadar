"""Regression tests using the receiver's generated ROS 2 message classes."""
import json
import struct
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("rclpy")
messages = pytest.importorskip("radar_parse_em_wave.msg")
from jg_radar.config.schema import FortifyConfig
from jg_radar.fortify.estimator import DamageRatio
from jg_radar.fortify.supervisor import FortifySupervisor
from jg_radar.fuse.contract import LatestValueBuffer
from jg_radar.integration.game_radio import RadioAdapter
from jg_radar.integration.ros_radio import RadioBridge
from jg_radar.types import RobotState, SourceKind, SourceSample
from rmuc.coder import BusinessDecoder, SerialFrame
from rmuc.referee import decode_match_hp, decode_radar_info
from rmuc.ros2_bridge import RadarParseEmWaveRos2Bridge
from std_msgs.msg import String


def make_bridge(team, *, fortify_config=None):
    bridge = RadioBridge.__new__(RadioBridge)
    bridge.adapter = RadioAdapter(LatestValueBuffer(), team=team)
    bridge._config = None
    bridge.on_key = None
    fortify = fortify_config or FortifyConfig()
    bridge._telemetry_lock = threading.Lock()
    bridge._fortify = FortifySupervisor(fortify, own_ttl_s=2.0, enemy_ttl_s=1.0)
    bridge._damage_ratio = DamageRatio(window_s=fortify.hp_window_s, min_samples=fortify.hp_min_samples)
    bridge._warn = lambda exc: pytest.fail(str(exc))
    bridge._receive_config(messages.RadarParseEmWaveDemodConfig(team=team, interference_level=3))
    return bridge


def stamp(msg, *, age_s=0):
    stamp_ns = time.time_ns() - round(age_s * 1e9)
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp_ns, 10**9)
    return msg


def test_position_fields_reach_enemy_slots_in_centimetres():
    bridge = make_bridge("blue")
    msg = stamp(messages.RadarParseEmWave0A01RobotPosition(
        hero_x=100, hero_y=500, engineer_x=200, engineer_y=501,
        infantry3_x=300, infantry3_y=502, infantry4_x=400, infantry4_y=503,
        aerial_x=600, aerial_y=504, sentry_x=700, sentry_y=505))
    bridge._position(msg)
    assert [sample.sample.position_cm for sample in bridge.adapter.buffer.snapshot()] == [
        (100, 500), (300, 502), (400, 503), (700, 505)]
    assert bridge.adapter.buffer.get(SourceKind.RADIO, "R7").sample.position_cm == (700, 505)


def test_config_change_clears_positions_and_blocks_wrong_team_or_level():
    bridge = make_bridge("red")
    buffer = bridge.adapter.buffer
    now = time.monotonic()
    vision = SourceSample(source=SourceKind.VISION, name="B1", position_cm=(90, 210),
                          state=RobotState.MEASURED, confidence=1.0,
                          observed_at=now, revision=1, is_predicted=False)
    buffer.put(vision, now=now)
    position = messages.RadarParseEmWave0A01RobotPosition(hero_x=100, hero_y=200)
    bridge._position(stamp(position))
    bridge._receive_config(messages.RadarParseEmWaveDemodConfig(team="red", interference_level=3))
    assert buffer.get(SourceKind.RADIO, "B1") is not None
    for team, level in (("red", 2), ("blue", 3)):
        bridge._receive_config(messages.RadarParseEmWaveDemodConfig(team=team, interference_level=level))
        bridge._position(stamp(position))
        assert buffer.get(SourceKind.RADIO, "B1") is None
        assert buffer.get(SourceKind.VISION, "B1").sample == vision
    assert not bridge.adapter.snapshot(now=time.monotonic())["messages"]


def test_status_payload_retains_native_fields_and_hides_key():
    bridge = make_bridge("red")
    bridge._status_callback("hp")(stamp(messages.RadarParseEmWave0A02RobotHp(hero_hp=100)))
    bridge._status_callback("password")(stamp(messages.RadarParseEmWave0A06InterferenceKey(key="ABC123")))
    payload = bridge.adapter.snapshot(now=time.monotonic())["messages"]
    assert payload["hp"]["data"]["hero_hp"] == 100
    assert "header" not in payload["hp"]["data"]
    assert payload["password"]["valid"]
    assert "data" not in payload["password"]


def test_only_fresh_own_receiver_key_reaches_the_reporter():
    bridge = make_bridge("red")
    reported = []
    bridge.on_key = reported.append
    receive = bridge._status_callback("password")
    key = messages.RadarParseEmWave0A06InterferenceKey(key="ABC123")
    receive(stamp(key, age_s=1))
    receive(stamp(key))
    bridge._receive_config(messages.RadarParseEmWaveDemodConfig(team="blue", interference_level=3))
    receive(stamp(key))
    assert reported == ["ABC123"]


def test_enemy_activity_uses_live_hp_and_resets_on_receiver_change():
    bridge = make_bridge("blue")
    receive = bridge._status_callback("hp")
    receive(stamp(messages.RadarParseEmWave0A02RobotHp(
        hero_hp=200, infantry3_hp=150, infantry4_hp=50), age_s=0.3))
    receive(stamp(messages.RadarParseEmWave0A02RobotHp(
        hero_hp=180, infantry3_hp=150, infantry4_hp=0)))
    now = time.monotonic()
    assert bridge.enemy_activity(now=now) == {"1": True, "3": False}
    assert bridge.enemy_activity(now=now + 1.1) is None
    bridge._receive_config(messages.RadarParseEmWaveDemodConfig(team="blue", interference_level=2))
    assert bridge.enemy_activity(now=now) is None


def test_2027_field_and_armor_reach_the_fusion_status_via_ros_messages(monkeypatch):
    receiver = RadarParseEmWaveRos2Bridge.__new__(RadarParseEmWaveRos2Bridge)
    monkeypatch.setattr(RadarParseEmWaveRos2Bridge, "_fill_header", lambda self, msg, frame: stamp(msg))
    bridge = make_bridge("red")
    field = struct.pack("<HHII", 31, 61, 0x102030, 0x29340015)
    buff = bytearray(47)
    struct.pack_into("<HHH", buff, 41, 120, 230, 50)
    for command, payload, kind in ((0x0A04, field, "state"), (0x0A05, buff, "buff")):
        packet = BusinessDecoder.decode(SerialFrame(command, bytes(payload)), protocol="2027")
        message = receiver._build_packet_message(packet["cmd"], packet)
        bridge._status_callback(kind)(message)

    status = bridge.adapter.snapshot(now=time.monotonic())["messages"]
    assert status["state"]["data"]["terrain_flags"] == 0x29340015
    data = status["buff"]["data"]
    assert data["armor_reported"] is True
    assert (data["armor_center_x_mm"], data["armor_center_y_mm"], data["armor_radius_mm"]) == (120, 230, 50)


def test_match_hp_publishes_decoded_data_and_receive_timestamp():
    bridge = make_bridge("red")
    published = []
    bridge.node = SimpleNamespace(get_clock=lambda: SimpleNamespace(
        now=lambda: SimpleNamespace(nanoseconds=123456789)))
    bridge.match_hp_pub = SimpleNamespace(publish=published.append)
    hp = decode_match_hp(struct.pack("<HHHHhHHHHHHH", 420, 0, 280, 240, -10,
                                     360, 0, 1500, 0, 1500, 0, 0))
    bridge.publish_match_hp(hp)

    assert len(published) == 1
    assert isinstance(published[0], String)
    assert json.loads(published[0].data) == {**hp.as_dict(), "stamp_ns": 123456789}


def test_fortify_status_uses_fresh_enemy_and_own_circle_reports():
    bridge = make_bridge("red", fortify_config=FortifyConfig(plate_size_mm=(150, 150), hold_s=0))
    bridge._referee_topics = SimpleNamespace(publish_radar_info=lambda _: None)
    bridge.publish_radar_info(decode_radar_info(struct.pack("<BBHHH", 0, 2, 0, 0, 0)))
    receiver = RadarParseEmWaveRos2Bridge.__new__(RadarParseEmWaveRos2Bridge)
    receive = bridge._status_callback("buff")

    legacy = stamp(messages.RadarParseEmWave0A05RobotBuff())
    receiver._fill_buff_msg(legacy, BusinessDecoder.decode(SerialFrame(0x0A05, bytes(41))))
    assert not legacy.armor_reported
    receive(legacy)
    assert bridge.status_snapshot(now=time.monotonic())["fortify"]["state"] == "waiting_for_enemy_circle"

    payload = bytearray(47)
    struct.pack_into("<HHH", payload, 41, 75, 75, 30)
    current = stamp(messages.RadarParseEmWave0A05RobotBuff())
    receiver._fill_buff_msg(current, BusinessDecoder.decode(SerialFrame(0x0A05, bytes(payload))))
    assert current.armor_reported and current.armor_radius_mm == 30
    receive(current)
    now = time.monotonic()
    fortify = bridge.status_snapshot(now=now)["fortify"]
    assert fortify["state"] == "coverage_passed"
    assert fortify["candidate_center_mm"] == (75.0, 75.0)
    assert bridge.status_snapshot(now=now + 1.1)["fortify"]["state"] == "waiting_for_enemy_circle"
    assert bridge.status_snapshot(now=now + 2.1)["fortify"]["state"] == "waiting_for_referee"

    no_intel = stamp(messages.RadarParseEmWave0A05RobotBuff())
    receiver._fill_buff_msg(no_intel, BusinessDecoder.decode(SerialFrame(0x0A05, bytes(47))))
    assert no_intel.armor_reported and no_intel.armor_radius_mm == 0
    receive(no_intel)
    assert bridge.status_snapshot(now=time.monotonic())["fortify"]["state"] == "waiting_for_enemy_circle"

    bridge.publish_radar_info(decode_radar_info(struct.pack("<BBHHH", 0, 1, 75, 75, 35)))
    assert bridge.status_snapshot(now=time.monotonic())["fortify"]["own_radius_mm"] == 35
    bridge.publish_radar_info(decode_radar_info(struct.pack("<BBHHH", 0, 1, 75, 75, 38)))
    assert bridge.status_snapshot(now=time.monotonic())["fortify"]["own_radius_mm"] == 38


def test_live_hp_messages_feed_diagnostics_without_changing_fortify_state():
    bridge = make_bridge("red", fortify_config=FortifyConfig(hp_min_samples=2, hp_window_s=4.0))
    bridge.node = SimpleNamespace(get_clock=lambda: SimpleNamespace(
        now=lambda: SimpleNamespace(nanoseconds=123456789)))
    bridge.match_hp_pub = SimpleNamespace(publish=lambda _: None)
    bridge._referee_topics = SimpleNamespace(publish_radar_info=lambda _: None)
    bridge.publish_radar_info(decode_radar_info(struct.pack("<BBHHH", 0, 2, 0, 0, 0)))
    receive = bridge._status_callback("hp")
    for ally, enemy in ((100, 100), (90, 80)):
        bridge.publish_match_hp(decode_match_hp(struct.pack("<12H", ally, *([0] * 11))))
        receive(stamp(messages.RadarParseEmWave0A02RobotHp(hero_hp=enemy)))

    now = time.monotonic()
    result = bridge.status_snapshot(now=now)["fortify"]
    assert result["state"] == "waiting_for_enemy_circle"
    assert result["damage_ratio"]["r_eta"] == 2.0
    assert result["damage_ratio"]["window_s"] == 4.0
    assert bridge.status_snapshot(now=now + 1.1)["fortify"]["damage_ratio"]["r_eta"] is None


def test_position_age_uses_header_stamp_and_rejects_stale_frames():
    bridge = make_bridge("red")
    msg = messages.RadarParseEmWave0A01RobotPosition(hero_x=100, hero_y=500)
    _, age = RadioBridge._timing(stamp(msg, age_s=0.2))
    assert age == pytest.approx(0.2, abs=0.05)
    bridge._position(stamp(msg, age_s=1))
    assert bridge.adapter.position_frames == 0
    with pytest.raises(ValueError):
        RadioBridge._timing(SimpleNamespace(header=messages.RadarParseEmWave0A01RobotPosition().header))
