"""``0x0003``（全场血量与伤害差）解码契约。

协议表 1-8：24 字节、12 个 ``uint16``，其中偏移 8 是 ``int16 damage_difference``。
雷达侧只用它两件事：``damage_diff`` 交叉核对伤害比、己方血量下降沿估吃了多少伤害。
偏移 2 是保留位——**不解释、不假设为 0**，解码器不该拿它做任何判断。
"""

from __future__ import annotations

import struct

import pytest

from rmuc.referee import MATCH_HP_LEN, decode_match_hp
from rmuc.referee_frame import build_frame
from rmuc.referee_worker import RefereeWorker


def payload(*, ally1=200, reserved=0, ally3=150, ally4=150, damage=-37, ally7=100,
            outpost_r=500, ally_base=5000, outpost_b=480, enemy_base=5200,
            ally_ctrl=3, enemy_ctrl=4) -> bytes:
    return struct.pack("<HHHHhHHHHHHH", ally1, reserved, ally3, ally4, damage, ally7,
                       outpost_r, ally_base, outpost_b, enemy_base, ally_ctrl, enemy_ctrl)


def test_layout_matches_table_1_8():
    decoded = decode_match_hp(payload())
    assert MATCH_HP_LEN == 24
    assert decoded.ally_hp == {"1": 200, "3": 150, "4": 150, "7": 100}
    assert decoded.outpost_r == 500
    assert decoded.ally_base == 5000
    assert decoded.outpost_b == 480
    assert decoded.enemy_base == 5200
    assert decoded.ally_control == 3
    assert decoded.enemy_control == 4


def test_damage_difference_is_signed():
    assert decode_match_hp(payload(damage=-37)).damage_diff == -37
    assert decode_match_hp(payload(damage=-32768)).damage_diff == -32768
    assert decode_match_hp(payload(damage=32767)).damage_diff == 32767
    assert decode_match_hp(payload(damage=0)).damage_diff == 0


def test_reserved_slot_is_not_interpreted():
    """偏移 2 是保留位：填 0xFFFF 也不能影响任何字段。"""
    base = decode_match_hp(payload())
    weird = decode_match_hp(payload(reserved=0xFFFF))
    assert weird.ally_hp == base.ally_hp
    assert weird.damage_diff == base.damage_diff


def test_all_zero_frame_decodes():
    decoded = decode_match_hp(bytes(MATCH_HP_LEN))
    assert decoded.ally_hp == {"1": 0, "3": 0, "4": 0, "7": 0}
    assert decoded.damage_diff == 0


@pytest.mark.parametrize("length", [0, 23, 25, 48])
def test_wrong_length_is_rejected(length):
    with pytest.raises(ValueError, match="24"):
        decode_match_hp(bytes(length))


def test_worker_dispatches_0x0003_and_counts_it():
    got = []
    worker = RefereeWorker(read=lambda: b"", on_match_hp=got.append)
    worker.feed(build_frame(0x0003, payload()))
    assert worker.match_hp_frames == 1
    assert worker.rejected_frames == 0
    assert got[0].damage_diff == -37


def test_worker_counts_a_bad_length_as_rejected():
    messages: list[str] = []
    worker = RefereeWorker(read=lambda: b"", on_match_hp=lambda _m: None,
                           warn=messages.append)
    worker.feed(build_frame(0x0003, bytes(23)))
    assert worker.match_hp_frames == 0
    assert worker.rejected_frames == 1
    assert messages and "0x0003" in messages[0]
