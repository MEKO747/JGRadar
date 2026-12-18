# -*- coding: utf-8 -*-
"""2027 雷达侧下行接口：``0x020C``（标记进度）与 ``0x020E``（自主决策同步）。

两条命令都是**服务器发给雷达机器人**的（常规链路，1Hz），字段按
《2027 高校系列赛通信协议 V1.0.0》表格逐位抄录：

``0x020C``（2 字节位图）——对方机器人的「易伤情况」与己方机器人的
「特殊标识」。判定门槛**不对称**：对方是标记进度 ≥100 置 1，己方是 ≥50。
它是裁判系统回给我们的真值，论文里的 P(t) 曲线可以拿它交叉验证，
不用只靠自己推的模型。

``0x020E``（8 字节）——雷达自主决策用到的服务器状态：双倍易伤机会数、
对方是否正在双倍易伤、**己方加密等级**（即对方干扰波难度等级）、现在能不能
改密钥，以及装甲加固区域的生效状态、剩余次数和圆心半径（mm）。

``0x02xx`` 的长度和无线链路的 ``0x0Axx`` 完全不同，解码器按命令字分派，
不会互相干扰。
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass
from threading import Lock
from typing import Callable

#: 标记进度（易伤/特殊标识）位图，服务器 → 雷达。
CMD_MARKING_PROGRESS = 0x020C

#: 雷达自主决策信息同步，服务器 → 雷达。
CMD_RADAR_INFO = 0x020E

#: 全场血量与伤害差，服务器 → 全体机器人（3Hz，协议表 1-5）。
CMD_MATCH_HP = 0x0003

CMD_GAME_STATUS = 0x0001
CMD_ROBOT_INTERACTION = 0x0301
RADAR_DECISION = 0x0121
REFEREE_SERVER = 0x8080
RADAR_IDS = {"red": 9, "blue": 109}
KEY_VERIFY_COOLDOWN_S = 10.0
# 比赛状态和标记反馈每秒下发一次，允许漏收一帧。
MATCH_STATUS_MAX_AGE_S = 2.5
MAX_DUAL_VULNERABILITY_REQUESTS = 2
DUAL_VULNERABILITY_RETRY_S = 3.0
DUAL_VULNERABILITY_DURATION_S = 30
ENDGAME_MARGIN_S = 5
# 0x020C 约 1 Hz，要求跨帧确认，忽略短时间内的重复帧。
STABLE_MARKING_S = 0.75

MARKING_LEN = 2
RADAR_INFO_LEN = 8
MATCH_HP_LEN = 24

#: 0x020C 里每一位对应的槽位名。值是被置 1 时该机器人的状态类型。
#: 对方是「易伤」（标记进度 ≥100），己方是「特殊标识」（≥50）。
MARKING_BITS: tuple[tuple[int, str, str], ...] = (
    (0, "B1", "enemy_vulnerable"),
    (2, "B3", "enemy_vulnerable"),
    (3, "B4", "enemy_vulnerable"),
    (5, "B7", "enemy_vulnerable"),
    (6, "R1", "own_marked"),
    (8, "R3", "own_marked"),
    (9, "R4", "own_marked"),
    (11, "R7", "own_marked"),
)

#: 协议里保留的位。解码时按位保留原样，测试用它证明没有串位。
MARKING_RESERVED_BITS: tuple[int, ...] = (1, 4, 7, 10, 12, 13, 14, 15)


@dataclass(frozen=True)
class MarkingProgress:
    """``0x020C`` 解出来的标记状态。

    以红方视角为例：``B1`` 等是对方（蓝方）机器人，``R1`` 等是己方机器人。
    阵营互换时按 ``own_team`` 解释，见 :func:`decode_marking`。
    """

    raw: int
    #: 对方机器人里正在易伤（标记进度 ≥100）的槽位。
    enemy_vulnerable: tuple[str, ...]
    #: 己方机器人里带特殊标识（标记进度 ≥50）的槽位。
    own_marked: tuple[str, ...]

    @property
    def any_marked(self) -> bool:
        return bool(self.enemy_vulnerable or self.own_marked)

    def as_dict(self) -> dict:
        return {
            "raw": self.raw,
            "enemy_vulnerable": list(self.enemy_vulnerable),
            "own_marked": list(self.own_marked),
        }


@dataclass(frozen=True)
class RadarInfo:
    """``0x020E`` 解出来的自主决策状态。"""

    raw: bytes
    #: 雷达还能触发几次双倍易伤（0~2，开局 0）。
    dual_vulnerability_chances: int
    #: 对方此刻是否正被触发双倍易伤。
    enemy_dual_vulnerable: bool
    #: 己方加密等级 = 对方干扰波难度等级（1~3，开局 1）。
    encryption_level: int
    #: 现在能不能改密钥。
    key_modifiable: bool
    #: 是否存在生效中的装甲加固区域。
    armor_active: bool
    #: 还剩几次装甲加固机会。
    armor_chances_left: int
    #: 加固区域圆心与半径，单位 mm；没有生效区域时服务器可能仍填上一次的值。
    armor_center_x_mm: int
    armor_center_y_mm: int
    armor_radius_mm: int

    def as_dict(self) -> dict:
        return {
            "dual_vulnerability_chances": self.dual_vulnerability_chances,
            "enemy_dual_vulnerable": self.enemy_dual_vulnerable,
            "encryption_level": self.encryption_level,
            "key_modifiable": self.key_modifiable,
            "armor_active": self.armor_active,
            "armor_chances_left": self.armor_chances_left,
            "armor_center_x_mm": self.armor_center_x_mm,
            "armor_center_y_mm": self.armor_center_y_mm,
            "armor_radius_mm": self.armor_radius_mm,
        }


@dataclass(frozen=True)
class MatchHp:
    """``0x0003`` 解出来的全场血量与伤害差。

    协议表 1-8（24 字节，12 个 ``uint16``，其中 ``damage_difference`` 是 ``int16``）。
    只取雷达决策用得上的两个用途：``damage_diff`` 交叉核对 ``R_eta``，
    己方血量下降沿用来估「我们吃了多少伤害」。

    偏移 2 是**保留位**，不解释、不假设为 0。
    """

    raw: bytes
    #: 己方 1/3/4/7 号的血量（重装、3 号、4 号、哨兵）。未上场或罚下为 0。
    ally_hp: dict[str, int]
    #: 己方全队总伤害与对方全队总伤害之差（``int16``，正数 = 己方打得更多）。
    damage_diff: int
    outpost_r: int
    ally_base: int
    outpost_b: int
    enemy_base: int
    ally_control: int
    enemy_control: int

    def as_dict(self) -> dict:
        return {
            "ally_hp": dict(self.ally_hp),
            "damage_diff": self.damage_diff,
            "outpost_r": self.outpost_r,
            "ally_base": self.ally_base,
            "outpost_b": self.outpost_b,
            "enemy_base": self.enemy_base,
            "ally_control": self.ally_control,
            "enemy_control": self.enemy_control,
        }


def decode_match_hp(payload: bytes) -> MatchHp:
    """解 ``0x0003``（24 字节）。长度不对直接抛，不做「猜剩下几个字节」。"""
    if len(payload) != MATCH_HP_LEN:
        raise ValueError(f"0x0003 数据段必须是 {MATCH_HP_LEN} 字节，收到 {len(payload)}")
    (ally_1, _reserved, ally_3, ally_4, damage_diff,
     ally_7, outpost_r, ally_base, outpost_b, enemy_base,
     ally_control, enemy_control) = struct.unpack("<HHHHhHHHHHHH", payload)
    return MatchHp(
        raw=bytes(payload),
        ally_hp={"1": ally_1, "3": ally_3, "4": ally_4, "7": ally_7},
        damage_diff=int(damage_diff),
        outpost_r=outpost_r,
        ally_base=ally_base,
        outpost_b=outpost_b,
        enemy_base=enemy_base,
        ally_control=ally_control,
        enemy_control=enemy_control,
    )


def decode_marking(payload: bytes, *, own_team: str = "R") -> MarkingProgress:
    """解 ``0x020C``。``own_team`` 是 R/B（也认 red/blue）。

    协议表里按「对方 / 己方」写位，槽位名按红方视角记成 ``B*`` / ``R*``；
    己方是蓝方时把前缀对调。
    """
    if len(payload) != MARKING_LEN:
        raise ValueError(f"0x020C 数据段必须是 {MARKING_LEN} 字节，收到 {len(payload)}")
    side = own_team.upper()[:1]
    if side not in ("R", "B"):
        raise ValueError(f"未知阵营 {own_team!r}，应为 R/B 或 red/blue")
    enemy = "B" if side == "R" else "R"
    raw = int.from_bytes(payload, "little")

    def slot_name(slot: str) -> str:
        """表里的 B* 是对方、R* 是己方；换成当前视角的阵营前缀。"""
        return f"{enemy if slot.startswith('B') else side}{slot[1:]}"

    return MarkingProgress(
        raw=raw,
        enemy_vulnerable=tuple(
            slot_name(slot)
            for bit, slot, kind in MARKING_BITS
            if kind == "enemy_vulnerable" and raw >> bit & 1
        ),
        own_marked=tuple(
            slot_name(slot)
            for bit, slot, kind in MARKING_BITS
            if kind == "own_marked" and raw >> bit & 1
        ),
    )


def decode_radar_info(payload: bytes) -> RadarInfo:
    """解 ``0x020E``。"""
    if len(payload) != RADAR_INFO_LEN:
        raise ValueError(f"0x020E 数据段必须是 {RADAR_INFO_LEN} 字节，收到 {len(payload)}")
    first, second = payload[0], payload[1]
    center_x, center_y, radius = struct.unpack_from("<HHH", payload, 2)
    level = (first >> 3) & 0x03
    return RadarInfo(
        raw=bytes(payload),
        dual_vulnerability_chances=first & 0x03,
        enemy_dual_vulnerable=bool(first >> 2 & 1),
        # 协议写「开局为 1，最高为 3」。读到 0 说明服务器还没下发过，
        # 这里原样返回 0，由调用方决定要不要当成"未知"。
        encryption_level=level,
        key_modifiable=bool(first >> 5 & 1),
        armor_active=bool(second & 1),
        armor_chances_left=(second >> 1) & 0x07,
        armor_center_x_mm=center_x,
        armor_center_y_mm=center_y,
        armor_radius_mm=radius,
    )


#: 命令字 → 解码器。给串口读取线程分派用。
DECODERS = {
    CMD_MARKING_PROGRESS: decode_marking,
    CMD_RADAR_INFO: decode_radar_info,
    CMD_MATCH_HP: decode_match_hp,
}


class RadarDecisionReporter:
    """经同一组 0x0121 状态字段请求双倍易伤或验证赛事密钥。"""

    def __init__(self, *, own_team: str, send: Callable[[int, bytes], bool],
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._radar_id = RADAR_IDS[own_team]
        self._send = send
        self._clock = clock
        self._lock = Lock()
        self._last_match_status: float | None = None
        self._remaining_s: int | None = None
        self._last_marking = float("-inf")
        self._marked_since: dict[str, float] = {}
        self._last_key: str | None = None
        self._next_attempt = float("-inf")
        self._vulnerability_count = 0
        self._pending_vulnerability: tuple[int, float] | None = None

    def set_match_active(self, active: bool, remaining_s: int | None = None) -> None:
        with self._lock:
            now = self._clock()
            if not active or not self._match_is_current(now):
                self._marked_since.clear()
            self._last_match_status = now if active else None
            self._remaining_s = remaining_s if active else None
            if not active:
                self._last_key = None
                self._next_attempt = float("-inf")
                self._vulnerability_count = 0
                self._pending_vulnerability = None

    def _match_is_current(self, now: float) -> bool:
        return (self._last_match_status is not None
                and now - self._last_match_status <= MATCH_STATUS_MAX_AGE_S)

    def observe_marking(self, marking: MarkingProgress) -> None:
        with self._lock:
            now = self._clock()
            if not self._match_is_current(now):
                return
            if now - self._last_marking > MATCH_STATUS_MAX_AGE_S:
                self._marked_since.clear()
            self._last_marking = now
            # 0x020C 给出阵营前缀和角色号，血量表按角色号索引。
            self._marked_since = {
                slot[1:]: self._marked_since.get(slot[1:], now)
                for slot in marking.enemy_vulnerable
            }

    def _worth_triggering(self, chances: int, now: float,
                          enemy_activity: dict[str, bool] | None) -> bool:
        if now - self._last_marking > MATCH_STATUS_MAX_AGE_S or self._remaining_s == 0:
            return False
        targets = set(self._marked_since)
        if enemy_activity is not None:
            targets.intersection_update(enemy_activity)  # 只计血量仍为正的目标

        # 为每次 30 秒效果留足时间，再为串口反馈和重试预留 5 秒。
        endgame_s = chances * DUAL_VULNERABILITY_DURATION_S + ENDGAME_MARGIN_S
        if self._remaining_s is not None and self._remaining_s <= endgame_s:
            return bool(targets)

        stable = {role for role in targets
                  if self._last_marking - self._marked_since[role] >= STABLE_MARKING_S}
        if len(stable) < 2:
            return False
        if chances == MAX_DUAL_VULNERABILITY_REQUESTS:
            return True
        if enemy_activity is None:
            return len(stable) >= 3
        return any(enemy_activity[role] for role in stable)

    def observe_radar_info(self, info: RadarInfo, *,
                           enemy_activity: dict[str, bool] | None = None) -> bool:
        """收到本次 0x020E 后评估机会，返回是否写出了一次请求。"""
        with self._lock:
            now = self._clock()
            chances = info.dual_vulnerability_chances
            if not self._match_is_current(now) or not 0 <= chances <= MAX_DUAL_VULNERABILITY_REQUESTS:
                return False
            pending = self._pending_vulnerability
            if pending is not None:
                before, retry_at = pending
                if info.enemy_dual_vulnerable or chances < before:
                    self._pending_vulnerability = None
                    return False
                if now < retry_at:
                    return False
            if not chances or info.enemy_dual_vulnerable:
                return False
            if not self._worth_triggering(chances, now, enemy_activity):
                return False

            # 未确认时重发原计数，避免一次机会重复计数。下一次请求才加 1。
            count = self._vulnerability_count + (1 if pending is None else 0)
            if count > MAX_DUAL_VULNERABILITY_REQUESTS or not self._send_decision(count):
                return False
            self._vulnerability_count = count
            self._pending_vulnerability = (
                chances if pending is None else pending[0], self._clock() + DUAL_VULNERABILITY_RETRY_S
            )
            return True

    def report(self, key: str) -> bool:
        if len(key) != 6 or not key.isascii() or not key.isalnum():
            return False
        with self._lock:
            now = self._clock()
            if (not self._match_is_current(now)
                    or now < self._next_attempt or key == self._last_key):
                return False
            written = self._send_decision(self._vulnerability_count, key=key)
            if written:
                self._last_key = key
                self._next_attempt = self._clock() + KEY_VERIFY_COOLDOWN_S
            return written

    def _send_decision(self, vulnerability_count: int, *, key: str | None = None) -> bool:
        key_type, key_bytes = (0, b"") if key is None else (2, key.encode("ascii"))
        payload = struct.pack("<HHHBB6sBHH", RADAR_DECISION, self._radar_id,
                              REFEREE_SERVER, vulnerability_count, key_type, key_bytes, 0, 0, 0)
        return self._send(CMD_ROBOT_INTERACTION, payload)


RadarKeyReporter = RadarDecisionReporter
