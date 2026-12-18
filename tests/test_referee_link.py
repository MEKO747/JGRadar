"""裁判串口**单点所有权**：一个 fd 既读 0x020C/0x020E，又写 0x0305。

联合启动时串口只能有一个进程持有——旧实现是接收节点开读、runner 开写，
两个进程抢同一个 tty；更糟的是等级改了也不重发配置，融合侧一直用旧值。

这里用 pty 当**真串口**来验（不接 Pluto 也能测到底）：
pty 就是内核 tty，行为和 `/dev/ttyUSB0` 一样，区别只有物理层。
"""

from __future__ import annotations

import os
import pty
import struct
import time

import pytest

from rmuc.coder import SerialFrameDecoder
from rmuc.referee_frame import CMD_RADAR_POSITION, RadarPositionWriter, build_frame
from rmuc.referee_link import RefereeSerialLink

PAYLOAD = bytes(range(48))


def radar_info_frame(level: int) -> bytes:
    """0x020E：byte0 的 bit3~4 是加密等级。"""
    first = (int(level) & 0x03) << 3
    return build_frame(0x020E, bytes([first, 0, 0, 0, 0, 0, 0, 0]), seq=0)


def marking_frame(raw: int) -> bytes:
    return build_frame(0x020C, int(raw).to_bytes(2, "little"), seq=1)


def wait_for(predicate, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def read_available(fd: int, timeout: float = 3.0, *, min_bytes: int = 1) -> bytes:
    os.set_blocking(fd, False)
    data = b""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            chunk = os.read(fd, 4096)
        except BlockingIOError:
            time.sleep(0.005)
            continue
        if chunk:
            data += chunk
            if len(data) >= min_bytes:
                break
    return data


def test_same_fd_reads_referee_frames_and_writes_0x0305():
    master, slave = pty.openpty()
    events = {"marking": [], "info": []}
    link = RefereeSerialLink(
        os.ttyname(slave),
        on_marking=events["marking"].append,
        on_radar_info=events["info"].append,
    )
    writer = RadarPositionWriter(write=link.write)
    try:
        link.start()
        os.write(master, marking_frame(0b0000_0000_0000_0001))
        os.write(master, radar_info_frame(3))
        assert wait_for(lambda: events["marking"] and events["info"]), link.snapshot()
        assert events["info"][-1].encryption_level == 3

        # 写方向走的是同一个句柄
        assert writer(PAYLOAD) is True
        frames = SerialFrameDecoder().feed(read_available(master))
        assert [frame.cmd_id for frame in frames] == [CMD_RADAR_POSITION]
        assert frames[0].payload == PAYLOAD
        assert link.snapshot()["write_frames"] == 1
        assert link.snapshot()["radar_info_frames"] == 1
    finally:
        link.stop()
        os.close(master)
        os.close(slave)


def test_2027_key_reporting_and_position_share_sequence_and_serial_port():
    from rmuc.referee import RadarKeyReporter

    now = [100.0]
    master, slave = pty.openpty()
    link = RefereeSerialLink(os.ttyname(slave))
    reporter = RadarKeyReporter(own_team="blue", send=link.send, clock=lambda: now[0])
    try:
        assert not reporter.report("AbC123")
        link.start()
        reporter.set_match_active(True)
        assert not reporter.report("Ab!123")
        assert reporter.report("AbC123")
        assert link.send_position(PAYLOAD)
        now[0] = 109.9
        reporter.set_match_active(True)
        assert not reporter.report("CdE456")
        now[0] = 110.0
        assert not reporter.report("AbC123")
        assert reporter.report("CdE456")
        now[0] = 120.0
        assert not reporter.report("New456")  # match status has expired
        reporter.set_match_active(False)
        reporter.set_match_active(True)
        assert reporter.report("CdE456")  # the new round may reuse a value
        data = read_available(master, min_bytes=3 * (19 + 9) + (48 + 9))
        frames = SerialFrameDecoder().feed(data)
        assert [frame.cmd_id for frame in frames] == [0x0301, 0x0305, 0x0301, 0x0301]
        assert [frame.payload for frame in frames] == [
            bytes.fromhex("21016d0080800002") + b"AbC123" + bytes(5),
            PAYLOAD,
            bytes.fromhex("21016d0080800002") + b"CdE456" + bytes(5),
            bytes.fromhex("21016d0080800002") + b"CdE456" + bytes(5),
        ]
        assert [data[index] for index in (3, 31, 88, 116)] == [0, 1, 2, 3]
    finally:
        link.stop()
        os.close(master)
        os.close(slave)


def test_match_status_dispatched_only_when_length_and_competition_are_valid():
    from rmuc.referee_worker import RefereeWorker

    statuses = []
    worker = RefereeWorker(read=lambda: b"", on_match_active=statuses.append)
    worker.feed(build_frame(0x0001, b"\x41"))
    worker.feed(build_frame(0x0001, b"\x41" + bytes(10)))
    worker.feed(build_frame(0x0001, b"\x51" + bytes(10)))
    worker.feed(build_frame(0x0001, b"\x42" + bytes(10)))
    assert statuses == [True, False, False]
    assert worker.rejected_frames == 1


def test_unplugged_cable_reports_failure_instead_of_raising():
    """拔线：写失败返回 False、不抛异常，主循环照常跑。"""
    master, slave = pty.openpty()
    link = RefereeSerialLink(os.ttyname(slave))
    writer = RadarPositionWriter(write=link.write)
    try:
        link.start()
        os.close(master)                      # 模拟拔线：master 端消失
        time.sleep(0.1)
        assert link.write(b"\x00" * 48) is False
        assert link.snapshot()["write_failed"] is True
        assert link.snapshot()["last_write_error"]
        assert writer(PAYLOAD) is False       # writer 也不许把失败报成成功
        assert writer.frames_written == 0
    finally:
        link.stop()
        os.close(slave)


@pytest.mark.parametrize("dual_vulnerability", [False, True])
def test_runner_dispatches_referee_feedback_and_preserves_the_shared_serial(dual_vulnerability):
    from jg_radar.integration.level_sync import LevelSync
    from tools.run_radio_vision import _open_referee_link, parse_args

    class FakeBridge:
        def __init__(self):
            self.markings = []
            self.infos = []
            self.match_hp = []
            self.published_levels = []
            self._sync = LevelSync(self.published_levels.append, initial=1)

        def publish_marking(self, marking, *, own_team):
            self.markings.append((marking, own_team))

        def publish_radar_info(self, info):
            self.infos.append(info)

        def publish_match_hp(self, hp):
            self.match_hp.append(hp)

        def enemy_activity(self, *, now):
            return None

        def set_level(self, level):
            return self._sync.set(level)

    master, slave = pty.openpty()
    bridge = FakeBridge()
    flags = ["--referee-dual-vulnerability"] if dual_vulnerability else []
    args = parse_args(["--team", "red", "--radio-only", "--referee-serial", os.ttyname(slave),
                       "--referee-level", "--referee-verify-key", *flags])
    link = _open_referee_link(args, bridge)
    try:
        os.write(master, radar_info_frame(3))
        os.write(master, radar_info_frame(3))   # 重复等级：不该再发
        os.write(master, radar_info_frame(2))
        hp_payload = struct.pack("<12H", 420, 0, 280, 240, 0, 360, 0, 1500, 0, 1500, 0, 0)
        os.write(master, build_frame(0x0003, hp_payload, seq=2))
        os.write(master, build_frame(0x0001, struct.pack("<BHQ", 0x41, 286, 0), seq=3))
        assert wait_for(lambda: bridge.published_levels == [3, 2]), bridge.published_levels
        assert len(bridge.infos) == 3
        assert wait_for(lambda: len(bridge.match_hp) == 1), link.snapshot()
        assert bridge.match_hp[0].ally_hp == {"1": 420, "3": 280, "4": 240, "7": 360}
        assert wait_for(lambda: bridge.on_key("AbC123")), link.snapshot()
        frames = SerialFrameDecoder().feed(read_available(master, min_bytes=28))
        assert [frame.cmd_id for frame in frames] == [0x0301]
        os.write(master, marking_frame(1))
        os.write(master, build_frame(0x020E, b"\x11" + bytes(7)))
        assert wait_for(lambda: len(bridge.infos) == 4), link.snapshot()
        assert read_available(master, timeout=0.25) == b""  # 286 秒，低字节恰好是 30
        os.write(master, build_frame(0x0001, struct.pack("<BHQ", 0x41, 30, 0), seq=4))
        os.write(master, marking_frame(1))
        os.write(master, build_frame(0x020E, b"\x11" + bytes(7)))
        assert wait_for(lambda: len(bridge.infos) == 5), link.snapshot()
        outbound = read_available(master, timeout=0.5, min_bytes=28)
        if dual_vulnerability:
            assert outbound[3] == 1  # 复用密钥验证后的串口帧序号
            frames = SerialFrameDecoder().feed(outbound)
            assert [(frame.cmd_id, frame.payload) for frame in frames] == [
                (0x0301, bytes.fromhex("21010900808001") + bytes(12)),
            ]
        else:
            assert outbound == b""
    finally:
        link.stop()
        os.close(master)
        os.close(slave)


@pytest.mark.parametrize("flags", [[], ["--referee-serial", "/dev/ttyUSB0", "--protocol", "2026"]])
def test_dual_vulnerability_requires_2027_and_a_referee_serial_port(flags, capsys):
    from tools.run_radio_vision import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--team", "red", "--check", "--referee-dual-vulnerability", *flags])
    message = capsys.readouterr().err
    assert "--referee-dual-vulnerability requires" in message
