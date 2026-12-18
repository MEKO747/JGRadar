# JGRadar

雷达站视觉检测、定位、跟踪和无线电坐标融合。

无线电接收使用 `radio/radar_parse_em_wave/` 中的 JGRadio 赛场接收包。联合入口为 `tools/start_radio_vision.sh`。详见 [无线电与视觉集成说明](docs/radio_integration.md) 和 [视觉架构说明](ARCHITECTURE.md)。调参不靠猜：用 [离线回放与参数扫描](docs/radio_tuning.md) 在真实流图上对同一段 IQ 反复跑。
0x0305 该发什么、能拿多少 P：见 [被标记进度与过期策略](docs/marking_progress.md)。
真机上手先看 [真机链路验证清单](docs/hardware_checklist.md)：每步命令、期望输出、通过判据和失败先查什么。
推理还没到实时：[推理依赖与测速评估](docs/inference_deps.md) 有实测数字、两个安装方案的体积和一条测速命令。

```bash
bash tools/build_radio.sh
bash tools/start_radio_vision.sh red --no-rx --check
```

完整运行需要 GNU Radio、ROS 2、实际相机标定和模型。接收包默认使用 RMUC 2027 业务协议，回放 2026 录制时可指定 `--protocol 2026`。现有 GNU Radio 流图使用 2026 射频参数。

## VS Code 开发容器

用 VS Code 打开 JGRadar 目录，运行 **Dev Containers: Reopen in Container**。首次创建使用 Ubuntu 24.04 和 ROS 2 Jazzy，自动安装 Python 依赖并编译无线电接收包。初始化完成后可在容器终端运行 `bash tools/start_radio_vision.sh red --no-rx --check` 检查消息类型，无需连接硬件。

容器的 Python 环境与接收包产物保存在容器用户目录，由 `JG_RADAR_PYTHON` 和 `JG_RADAR_RADIO_BUILD_DIR` 指定。修改接收包后可在容器中重新运行 `bash tools/build_radio.sh`。
