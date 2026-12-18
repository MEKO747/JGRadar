#!/usr/bin/env python3
"""Run JGRadar live vision and RMUC radio subscriptions on one monotonic clock."""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
import json
import math
from pathlib import Path
import os
import signal
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jg_radar.config.loader import load_config
from jg_radar.integration.game_radio import DEFAULT_PROTOCOL, PROTOCOL_ROLES, RadioAdapter
from jg_radar.integration.referee_tx import DEFAULT_RATE_HZ
from jg_radar.io.sink import JsonlSink
from jg_radar.pipeline.build import build_loop, build_stage_b
from jg_radar.types import FIELD_MAX_X_CM, FIELD_MAX_Y_CM


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team", choices=("red", "blue"), required=True, help="own team")
    parser.add_argument("--protocol", choices=tuple(PROTOCOL_ROLES), default=DEFAULT_PROTOCOL,
                        help="无线接收协议版本，默认 2027")
    parser.add_argument("--config", action="append", default=[], help="vision YAML; repeat to overlay")
    parser.add_argument("--radio-frame", choices=("red_field", "own_team"), default="red_field")
    parser.add_argument("--interference-level", choices=("1", "2", "3", "external"), default=None,
                        help="发射的解调等级；external = 跟着 /rmuc/demod_config。缺省时"
                             "referee-level 驱动用 external，否则 1")
    parser.add_argument("--input-latency", type=float, default=0.0,
                        help="measured RF-to-ROS-publication delay in seconds")
    parser.add_argument("--radio-only", action="store_true", help="subscribe and arbitrate without camera")
    parser.add_argument("--out", default="", help="optional fused JSONL; no IQ recording")
    parser.add_argument("--seconds", type=float, default=0.0, help="stop after this duration; 0=unlimited")
    parser.add_argument("--check", action="store_true", help="check ROS/types/config without opening devices")
    parser.add_argument("--referee-tx", action="store_true",
                        help=f"按 {DEFAULT_RATE_HZ:g}Hz 把融合结果发成 0x0305（雷达→服务器→选手端）")
    parser.add_argument("--referee-serial", default="",
                        help="裁判系统串口，读取比赛反馈并发送坐标和雷达自主决策")
    parser.add_argument("--referee-level", action="store_true",
                        help="用 0x020E 的加密等级驱动解调等级，并在变化时重发 /rmuc/demod_config")
    parser.add_argument("--referee-verify-key", action="store_true",
                        help="比赛中按 2027 协议向裁判服务器验证无线链路收到的密钥")
    parser.add_argument("--referee-dual-vulnerability", action="store_true",
                        help="按稳定易伤目标、近期掉血、剩余机会和比赛倒计时自动请求双倍易伤")
    parser.add_argument("--referee-baud", type=int, default=115200)
    parser.add_argument("--referee-rate-hz", type=float, default=DEFAULT_RATE_HZ,
                        help="发送频率，默认值取自 referee_tx.DEFAULT_RATE_HZ；协议上限 5Hz，写大了会被夹到 5")
    parser.add_argument("--referee-stale-policy", choices=("drop", "send_stale"), default="drop",
                        help="坐标过期后：drop 写 (0,0)，send_stale 照发旧值")
    parser.add_argument("--referee-stale-after", type=float, default=0.5,
                        help="坐标年龄超过多少秒算过期")
    parser.add_argument("--referee-log", default="",
                        help="把每帧 0x0305 的内容按 JSONL 落盘，供对账与论文统计")
    parser.add_argument("--referee-session", default="",
                        help="本次运行的会话标识；缺省按启动时间+pid 生成。"
                             "日志是 append 的，验收器只认同一 session 的行")
    args = parser.parse_args(argv)
    if not math.isfinite(args.seconds) or args.seconds < 0:
        parser.error("--seconds must be finite and nonnegative")
    if not math.isfinite(args.input_latency) or args.input_latency < 0:
        parser.error("--input-latency must be finite and nonnegative")
    if args.referee_level and not args.referee_serial:
        parser.error("--referee-level requires --referee-serial")
    for enabled, option in ((args.referee_verify_key, "--referee-verify-key"),
                            (args.referee_dual_vulnerability, "--referee-dual-vulnerability")):
        if enabled and not args.referee_serial:
            parser.error(f"{option} requires --referee-serial")
        if enabled and args.protocol != "2027":
            parser.error(f"{option} requires --protocol 2027")
    if not args.config and not args.radio_only and not args.check:
        parser.error("live vision requires --config with real camera calibration and models")
    return args


def _referee_package_path() -> None:
    radio_package = ROOT / "radio" / "radar_parse_em_wave"
    if str(radio_package) not in sys.path:
        sys.path.insert(0, str(radio_package))


def _build_referee_tx(args, writer):
    """构造 0x0305 发送端。串口打不开就退化成只统计，不拖垮视觉主循环。"""
    from jg_radar.integration.referee_tx import MAX_RATE_HZ, RobotPositionSender

    if writer is not None:
        send = writer
    else:
        counted = {"frames": 0}

        def send(payload: bytes) -> bool:  # 干跑：只数帧，不碰设备
            """没有串口就不要假装发出去了——返回 False，日志里 write_ok 恒假。"""
            counted["frames"] += 1
            return False

    sender = RobotPositionSender(
        send,
        own_team=args.team,
        rate_hz=args.referee_rate_hz,
        stale_policy=args.referee_stale_policy,
        stale_after_s=args.referee_stale_after,
    )
    if sender.clamped:
        print(json.dumps({"referee_tx_error": f"发送频率被夹到协议上限 {MAX_RATE_HZ:g} Hz",
                          "requested": args.referee_rate_hz, "applied": sender.rate_hz},
                         ensure_ascii=False), flush=True)
    return sender, writer


def _open_referee_link(args, bridge):
    """裁判串口归 runner，同一 fd 用来读状态、写坐标和发送自主决策。

    两个进程抢同一个串口在物理上不成立（读走字节、写没有同步），所以联合启动
    时接收节点完全不碰串口，只订阅 /rmuc/demod_config。
    """
    if not args.referee_serial:
        return None
    _referee_package_path()
    from rmuc.referee import RadarDecisionReporter
    from rmuc.referee_link import RefereeSerialLink

    own_team = lambda: args.team[:1].upper()  # noqa: E731
    reporter = None
    if args.referee_verify_key or args.referee_dual_vulnerability:
        reporter = RadarDecisionReporter(own_team=args.team,
                                         send=lambda cmd, payload: link.send(cmd, payload))

    def on_marking(marking) -> None:
        bridge.publish_marking(marking, own_team=own_team())
        if reporter is not None and args.referee_dual_vulnerability:
            reporter.observe_marking(marking)

    def on_radar_info(info) -> None:
        bridge.publish_radar_info(info)
        # 等级变了就在**变化时**发一次配置：接收节点据此切 SDR，融合侧据此受理 0x0A01
        if args.referee_level:
            bridge.set_level(info.encryption_level)
        if reporter is not None and args.referee_dual_vulnerability:
            reporter.observe_radar_info(info, enemy_activity=bridge.enemy_activity(now=time.monotonic()))

    link = RefereeSerialLink(
        args.referee_serial,
        args.referee_baud,
        on_marking=on_marking,
        on_radar_info=on_radar_info,
        on_match_status=reporter.set_match_active if reporter is not None else None,
        on_match_hp=bridge.publish_match_hp,
        get_own_team=own_team,
        warn=lambda message: print(json.dumps({"referee_serial_warning": message},
                                              ensure_ascii=False), flush=True),
    )
    if reporter is not None and args.referee_verify_key:
        bridge.on_key = reporter.report
    link.start()
    return link


def _log_referee_frame(handle, referee, writer, session_id: str = "") -> None:
    """把发出的一帧 0x0305 记成一行 JSON，供对账和论文统计。

    **必须带 ``write_ok``**：只有组帧时间戳的日志，等于让「没接串口」也能
    通过 uplink 验收。验收器只认 ``write_ok: true`` 的行。
    """
    if handle is None:
        return
    from jg_radar.integration.referee_tx import parse_radar_payload

    payload = referee.last_payload
    record = {
        # 会话标识：日志是 append 的，两次跑接在同一个文件里时，
        # 只有这个字段能把「上一次的 33 行」和「这一次的 33 行」分开。
        "session_id": session_id,
        "t": round(time.monotonic(), 3),
        "own_team": referee.own_team,
        "write_ok": bool(referee.last_write_ok),
        "write_error": referee.last_write_error,
        "write_mode": "serial" if writer is not None else "dry_run",
        # 第三态：裁判服务器到底收没收到，本地**观测不到**。写 None 是为了让
        # 后来人一眼看出这里没数，而不是把 write_ok 当成「服务器收到了」。
        "delivered": None,
        "seq": referee.stats.frames_composed - 1,
        "slots": {
            name: list(point)
            for name, point in parse_radar_payload(payload, own_team=referee.own_team).items()
        },
        "max_age_s": (
            None if referee.stats.last_max_age_s is None
            else round(referee.stats.last_max_age_s, 3)
        ),
        "stale_policy": referee.stale_policy,
        "rate_hz": referee.rate_hz,
    }
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def main(argv=None):
    args = parse_args(argv)
    paths = [ROOT / "config/default.yaml", *args.config]
    cfg = load_config(*paths)
    if (cfg.field.size_x_cm, cfg.field.size_y_cm) != (FIELD_MAX_X_CM, FIELD_MAX_Y_CM):
        raise ValueError("RMUC radio adapter requires a 2800 x 1500 cm field")
    roles = PROTOCOL_ROLES[args.protocol]
    if not all(side + role in cfg.slot_names() for side in ("R", "B") for role in roles):
        raise ValueError(f"radio position slots require both sides and roles {', '.join(roles)}")
    # Keep ROS optional for all existing vision-only tools.
    try:
        from jg_radar.integration.ros_radio import RadioBridge
    except ImportError as exc:
        raise RuntimeError("ROS 2/radar_parse_em_wave unavailable. Use tools/start_radio_vision.sh "
                           "with a ROS-compatible Python environment.") from exc
    if args.check:
        referee = None
        if args.referee_tx:
            from jg_radar.integration.referee_tx import MAX_RATE_HZ
            referee = {
                "serial": args.referee_serial or None,
                "owns_serial": bool(args.referee_serial),
                "referee_level": bool(args.referee_level),
                "interference_level": args.interference_level or (
                    "external" if args.referee_level else "1"),
                "rate_hz": min(args.referee_rate_hz, MAX_RATE_HZ),
                "rate_clamped": args.referee_rate_hz > MAX_RATE_HZ,
                "stale_policy": args.referee_stale_policy,
                "stale_after_s": args.referee_stale_after,
            }
        print(json.dumps({"ros_messages": "ready", "team": args.team,
                          "protocol": f"rmuc_{args.protocol}", "radio_frame": args.radio_frame,
                          "interference_level": args.interference_level or (
                              "external" if args.referee_level else "1"),
                          "referee_verify_key": args.referee_verify_key,
                          "referee_dual_vulnerability": args.referee_dual_vulnerability,
                          "referee_tx": referee,
                          "vision_configs": [str(p) for p in paths]}, ensure_ascii=False))
        return 0
    loop = None
    if args.radio_only:
        stage_b = build_stage_b(cfg)
    else:
        if cfg.detect.backend != "onnx" or not cfg.detect.car_model:
            raise ValueError("live integration requires configured ONNX vision models")
        if tuple(cfg.transform.t) == (0.0, 0.0, 0.0):
            raise ValueError("camera extrinsics are placeholders; load your calibrated YAML")
        # Live ROS data must not be mixed with video/replay timestamps.
        cfg = replace(cfg, io=replace(cfg.io, frame_source="camera"))
        loop = build_loop(cfg, threaded=True)
        stage_b = loop.stage_b
    adapter = RadioAdapter(stage_b.buffer, team=args.team, protocol=args.protocol,
                           coordinate_frame=args.radio_frame, input_latency_s=args.input_latency)
    stop = threading.Event()
    previous_signals = {sig: signal.signal(sig, lambda *_: stop.set())
                        for sig in (signal.SIGINT, signal.SIGTERM)}
    bridge = None
    sink = None
    referee = None
    referee_writer = None
    referee_link = None
    referee_log = None
    iterator = None
    started = time.monotonic()
    referee_session = args.referee_session or (
        f"{datetime.now().astimezone():%Y%m%d_%H%M%S}_{os.getpid()}")
    frames = 0
    last_report = started
    try:
        level_text = args.interference_level or ("external" if args.referee_level else "1")
        level = None if level_text == "external" else int(level_text)
        bridge = RadioBridge(adapter, interference_level=level, fortify_config=cfg.fortify)
        if args.out:
            sink = JsonlSink(args.out)
        if args.referee_serial:
            try:
                referee_link = _open_referee_link(args, bridge)
                referee_writer = referee_link.send_position
            except OSError as exc:
                print(json.dumps({"referee_serial_error": str(exc),
                                  "serial": args.referee_serial,
                                  "mode": "dry_run"}, ensure_ascii=False), flush=True)
        if args.referee_tx:
            referee, referee_writer = _build_referee_tx(args, writer=referee_writer)
            if args.referee_log:
                referee_log = open(args.referee_log, "a", encoding="utf-8")
        if loop is not None:
            iterator = loop.run()
        while not stop.is_set():
            if args.seconds and time.monotonic() - started >= args.seconds:
                break
            if iterator is None:
                out = stage_b.tick(now=time.monotonic())
            else:
                out = next(iterator, None)
                if out is None:
                    break
            bridge.publish(out)
            if sink is not None:
                sink.write(out)
            if referee is not None:
                referee.update(out)
                if referee.tick():
                    _log_referee_frame(referee_log, referee, referee_writer, referee_session)
            frames += 1
            now = time.monotonic()
            if now - last_report >= 2.0:
                active = {name: slot.source.value for name, slot in out.robots.items() if slot.is_valid}
                report = {"frames": frames, "radio_frames": adapter.position_frames,
                          "rejected_radio_frames": adapter.rejected_frames,
                          "active_sources": active,
                          "tier_share": stage_b.publisher.tier_share(),
                          "interference_level": bridge.level_snapshot(),
                          "fortify": bridge.status_snapshot(now=now)["fortify"]}
                if referee is not None:
                    report["referee_tx"] = referee.snapshot()
                print(json.dumps(report, ensure_ascii=False), flush=True)
                last_report = now
            if iterator is None:
                stop.wait(0.05)
    finally:
        if iterator is not None:
            iterator.close()
        elif loop is not None:
            loop.source.close()
        if referee_link is not None:
            bridge.on_key = None
            referee_link.stop()
            print(json.dumps({"referee_serial_final": referee_link.snapshot()},
                             ensure_ascii=False), flush=True)
        if bridge is not None:
            bridge.close()
        if sink is not None:
            sink.close()
        if referee_log is not None:
            referee_log.close()
        if referee is not None:
            print(json.dumps({"referee_tx_final": referee.snapshot(),
                              "referee_session": referee_session}, ensure_ascii=False),
                  flush=True)
        for sig, handler in previous_signals.items():
            signal.signal(sig, handler)
    print(json.dumps({"frames": frames, "radio_frames": adapter.position_frames,
                      "tier_share": stage_b.publisher.tier_share(),
                    "interference_level": bridge.level_snapshot()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as exc:
        print(f"radio/vision: {exc}", file=sys.stderr)
        raise SystemExit(1)
