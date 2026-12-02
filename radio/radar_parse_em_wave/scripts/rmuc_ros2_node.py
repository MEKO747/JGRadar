#!/usr/bin/env python3
"""启动赛场无线电接收节点及其 GNU Radio 流图。"""

import argparse
from pathlib import Path
import signal
import subprocess

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.signals import SignalHandlerOptions

from rmuc.coder import DEFAULT_PROTOCOL, PROTOCOL_AUTO, SUPPORTED_PROTOCOLS
from rmuc.constants import Team
from rmuc.referee_worker import RefereeWorker, open_serial_reader
from rmuc.ros2_bridge import RadarParseEmWaveRos2Bridge
from rmuc.rx import RxWorker
from rmuc.sdr_control import SdrParameterController


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("rx",), default="rx", help="赛场接收模式")
    parser.add_argument("--sdr-uri", help="接收板 IIO URI，默认 ip:192.168.2.1")
    parser.add_argument("--team", choices=tuple(team.value for team in Team), default="red",
                        help="初始己方阵营，可通过 /rmuc/demod_config 更新")
    parser.add_argument("--flowgraph-python", default="/usr/bin/python3", help="GNU Radio 的 Python")
    parser.add_argument("--protocol", choices=(*SUPPORTED_PROTOCOLS, PROTOCOL_AUTO),
                        default=DEFAULT_PROTOCOL,
                        help="无线业务包协议版本，默认 2027；auto 供离线兼容联调")
    parser.add_argument("--referee-serial", default="",
                        help="裁判系统串口（服务器→雷达的 0x020C/0x020E），例如 /dev/ttyUSB0")
    parser.add_argument("--referee-baud", type=int, default=115200)
    parser.add_argument("--referee-level", action="store_true",
                        help="用 0x020E 的加密等级驱动解调等级，并在等级变化时重发 /rmuc/demod_config")
    args, ros_args = parser.parse_known_args()

    share = Path(get_package_share_directory("radar_parse_em_wave"))
    flowgraph = share / "grc" / "RMUC2026_NanoSDR_RX.py"
    if not flowgraph.is_file():
        parser.error(f"流图未安装，请重新构建 radar_parse_em_wave：{flowgraph}")
    command = [args.flowgraph_python, str(flowgraph)]
    if args.sdr_uri:
        command.extend(("--sdr-rx-uri", args.sdr_uri))

    rclpy.init(args=ros_args, signal_handler_options=SignalHandlerOptions.NO)
    node = RadarParseEmWaveRos2Bridge(team=Team(args.team))
    logger = node.get_logger()
    controller = SdrParameterController(
        lambda: node.demod_config,
        lambda message: logger.warning(message, throttle_duration_sec=5),
    )
    receiver = RxWorker(
        controller.active_config, node.publish_decoded_packet, protocol=args.protocol
    )
    referee = None
    if args.referee_serial:
        read, close = open_serial_reader(args.referee_serial, args.referee_baud)
        own_team = lambda: node.demod_config.team.value[:1]  # noqa: E731

        def on_radar_info(info) -> None:
            node.publish_radar_info(info)
            # 等级变了必须**重发一次配置**：只改节点内部值的话，融合侧订阅的
            # /rmuc/demod_config 还是旧等级，会一直按 1 级解（旧实现的坑）。
            if args.referee_level and node.set_interference_level(info.encryption_level):
                node.publish_demod_config()

        referee = RefereeWorker(
            read=read,
            get_own_team=own_team,
            on_marking=lambda marking: node.publish_marking(marking, own_team=own_team()),
            on_radar_info=on_radar_info,
            warn=lambda message: logger.warning(message, throttle_duration_sec=5),
            close=close,
        )
    process = None
    stop_requested = False

    def request_stop(_signum, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    def start_flowgraph() -> None:
        nonlocal process
        if process is not None:
            if process.poll() is None:
                return
            logger.warning(f"GNU Radio 流图已退出（{process.returncode}），正在重启")
        controller.reset_flowgraph()
        process = subprocess.Popen(command)

    try:
        start_flowgraph()
        controller.start()
        receiver.start()
        if referee is not None:
            referee.start()
            logger.info(f"裁判系统串口已连接：{args.referee_serial}")
        node.create_timer(2.0, start_flowgraph, clock=Clock(clock_type=ClockType.STEADY_TIME))
        logger.info("无线电接收节点已启动，等待 SDR 和有效业务帧")
        try:
            while not stop_requested and rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.1)
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        finally:
            if referee is not None:
                referee.stop()
            receiver.stop()
            controller.stop()
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
