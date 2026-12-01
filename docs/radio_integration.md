# JGRadio 与 JGRadar 联合运行

JGRadio `game` 的 ROS 2 接收包位于 `radio/radar_parse_em_wave/`，包名为 `radar_parse_em_wave`。Fish Ball SDR 接收官方信号，GNU Radio 解调，接收节点校验并发布 ROS 2 消息。JGRadar 将位置观测写入现有 Stage B 缓冲区，由原有仲裁逻辑和视觉跟踪结果共同确定 `/jg_radar/fused` 的输出。

## 环境与构建

目标环境为 Ubuntu 24.04、ROS 2 Jazzy、Python 3.12 和系统 GNU Radio。依赖列表见 [接收包说明](../radio/radar_parse_em_wave/README.md)。通过 `JG_RADAR_PYTHON` 指定能导入 `rclpy`、接收包消息和视觉依赖的 Python，默认用仓库内的 `.venv/bin/python`。ROS 2 发行版默认用 Jazzy，也可以先加载已安装 ROS 2 的 `setup.bash` 或设置 `ROS_DISTRO`。

```bash
bash tools/build_radio.sh
bash tools/start_radio_vision.sh red --no-rx --check
```

构建产物位于 `build/radio/`。使用 `bash tools/build_radio.sh --ros-only` 可构建 ROS 2 接口和 Python 包，适合软件联调。启动本地 SDR 接收需要完整构建生成的 GNU Radio 流图。`--check` 检查配置和消息类型，无需连接设备。

## 联合启动

首个参数是己方阵营。下例用 3 级接收位置，并将实测相机标定 YAML 放到配置列表最后。

```bash
bash tools/start_radio_vision.sh red --interference-level 3 \
  --config config/camera.yaml --config config/field.yaml \
  --config config/vision_check.yaml \
  --config /absolute/path/to/your_calibrated_camera.yaml
```

接收板默认使用 `ip:192.168.2.1`，可通过 `--sdr-uri` 指定地址。接收节点负责启动和重启 GNU Radio 流图。增加 `--no-rx` 可连接单独启动的接收节点，增加 `--radio-only` 可跳过相机。跨机器联调需要相同的 `ROS_DOMAIN_ID`、可达的 DDS 网络和同步的系统时钟。

JGRadar 每秒在 `/rmuc/demod_config` 发布已选的阵营和等级。默认 1 级，1/2 级接收干扰波密钥，3 级同时接收位置等信息波数据。现场若由外部裁判系统节点确定等级，使用 `--interference-level external`。此模式下外部节点应持续下发有效阵营和等级，融合入口收到配置后开始采纳无线电消息。阵营或等级改变时立即撤回之前的无线电观测。

```bash
bash tools/start_radio_vision.sh blue --radio-only --interference-level 3
bash tools/start_radio_vision.sh blue --no-rx --radio-only --interference-level external
```

`--seconds 10` 可限制运行时间，`--out out/radio_vision.jsonl` 可保存融合输出。

## 诊断：卡在帧同步还是压根没信号

`packet_0x0a0x` 话题没有数据时，两种原因的处理方式完全不同：空口没有信号，
和信号有但解不出来。`tools/radio_probe.py` 用接收包自己的解码器逐级计数，
把这两种情况分开。

```bash
source ~/.jg_env.zsh
python3 tools/radio_probe.py                # 旁听 10 秒，默认
python3 tools/radio_probe.py --seconds 30
python3 tools/radio_probe.py --mode watch   # 打印解出的业务包内容
```

`bits` 模式（默认）连接 GNU Radio 推出的两路比特流——53103 信息波、53104
干扰波——按 `比特 → 空口帧 → 序列帧 → 业务包` 四级统计，然后对每一路给出
一句结论：

| 现象 | 结论 |
| --- | --- |
| 没有任何比特 | 流图没跑，或端口不通 |
| 有比特、空口帧为 0 | 这一路是噪声，空口没有可用信号 |
| 空口帧偶发（< 1 次/秒） | 信号很弱或误码过高，撑不完一帧 |
| 有空口帧、序列帧为 0 | 帧头、长度或 CRC8 不过 |
| 有序列帧、业务包为 0 | CRC16 过了但命令字/长度与当前协议不符 |

它不启动接收节点、不占设备，可以和正在运行的实例同时用。注意空口帧的
Access Code 允许 5 bit 误码，所以「帧同步」这一级本身偏宽松；判断信号
好坏要看后两级的通过率。

## 调参：离线回放与参数扫描

`tools/iq_synth.py` 合成或 `tools/radio_replay.py --record` 录制一段 IQ，
`tools/radio_replay.py` 用**签入流图本身**（只换源块）回放，`tools/radio_sweep.py`
在同一段信号上扫 `loop_bw` / `bt`，输出 CSV、曲线和报告。原理、指标口径和
基线结论见 [解调参数调优](radio_tuning.md)。

## ROS 2 消息和融合坐标

| 接收话题 | 内容 | JGRadar 用途 |
| --- | --- | --- |
| `/rmuc/rx/packet_0x0a01` | 机器人位置 | 进入现有仲裁缓冲 |
| `/rmuc/rx/packet_0x0a02` | 血量 | `hp` 状态 |
| `/rmuc/rx/packet_0x0a03` | 弹量 | `fire` 状态 |
| `/rmuc/rx/packet_0x0a04` | 场地状态 | `state` 状态 |
| `/rmuc/rx/packet_0x0a05` | 机器人增益 | `buff` 状态 |
| `/rmuc/rx/packet_0x0a06` | 干扰波密钥 | `password` 收包状态，密钥值由该强类型话题提供 |

`hero`、`engineer`、`infantry3`、`infantry4`、`aerial`、`sentry` 依次映射为对方的 1、2、3、4、6、7 号槽位。2027 通信协议里只有**重装、3 号步兵、4 号步兵、哨兵**四处有效，工程和空中是保留位，接收端不会发布这两个槽位的坐标。使用厘米，按 2026 场地边界 2800 × 1500 校验。`(0,0)` 或越界值会撤回对应槽位的无线电坐标。默认按红方场地坐标解释。现场若确认源数据以己方视角为基准，使用 `--radio-frame own_team`，蓝方输入会绕场地中心旋转 180°。联调时用已知场地点确认坐标轴方向与原点。

消息 `header.stamp` 记录接收节点解包发布时刻。桥接将它换算到本机单调时钟，拒绝超过 0.5 秒的消息或明显超前的时钟。`--input-latency` 可填实测的空口到发布延迟，默认为 0。断流时，原有 `fuse` 配置和位置误差约束决定无线电数据何时退出仲裁。

`/jg_radar/fused` 和 `/jg_radar/radio_status` 都是 `std_msgs/String` JSON。融合输出沿用 `FrameOutput`。状态输出按消息分别计算 `age_s` 和 `valid`，有效期为 1 秒。状态字段以新接收包的 ROS 消息为准，密钥状态只包含时效信息。

## 上行：把雷达坐标发给选手端（0x0305）

雷达站算出的位置要回给己方选手端的小地图，走的是 `0x0305`（48 字节，
雷达→服务器→己方所有选手端，**频率上限 5 Hz**）。2027 协议里每方只有
**重装(1)、3 号步兵(3)、4 号步兵(4)、哨兵(7)** 四个有效位，工程和空中是
保留位；`x = y = 0` 表示「未发送此机器人坐标」，不是「它在原点」。

发送端在 `jg_radar/integration/referee_tx.py`，接在融合主循环里：

```zsh
# 只统计不发送（没有串口设备时先这么验证节拍）
bash tools/start_radio_vision.sh red --radio-only --referee-tx

# 真发：接裁判系统串口
bash tools/start_radio_vision.sh red --radio-only --referee-tx --referee-serial /dev/ttyUSB0
```

要点：

- 默认 **4.8 Hz**（`referee_tx.DEFAULT_RATE_HZ`），`--referee-rate-hz` 可以写大，
  但代码会夹到 5 Hz 并在日志里说明。**为什么不取 4.7**：验收判据就是 ≥4.7，
  设定值与判据相等等于零余量——启动预热吃掉半拍、或者窗口被硬闸门挡掉一拍，
  实测就掉到 4.68 当场判不过，而链路其实是好的。4.8 相对 5 Hz 上限还有 0.2 余量，
  窗口密度由 `MAX_FRAMES_PER_WINDOW` 的硬闸门兜住，不会超发。
- **但平均频率不保证窗口密度**：节拍器只排程、不拦截。主循环晚到一拍时
  （`due` 已过但只过了不到一个周期）会连发两帧、只隔几十毫秒，一秒钟能挤进
  6 帧。现在发之前查一次「最近 1 秒已发帧数」，到 5 就丢这一拍（记 `throttled`），
  宁可少发也不超协议上限。
- 统计里的 `max_frames_1s` 就是「最近 1 秒窗口最大帧数」，现场直接看它有没有贴线。
- runner 每 2 秒自报里的 `effective_rate_hz` 带 `rate_window_s` 与 `rate_settled`：
  跑不到 30 秒时 `rate_settled: false`，那个数只当粗看（2 秒 10 帧会跳出 5.2，
  看着像超发，其实是分母太小）。
- 验收算频用 `(n-1)/span`，**只在 ≥30 秒窗口下才有意义**：4.8Hz 跑 7 秒算出来是
  4.68，那是首尾两个半周期没算进分母，不是真的慢。短窗口验收器判 `blocked`。
- `--referee-stale-policy drop`（默认）遇到过期坐标写 `(0,0)`；
  `send_stale` 则照发旧值并计入 `sent_stale`。默认选 `drop`：发过期坐标大概率
  被判 `d≥1.6m` 的错误，而错误会重置累计值，比不发更亏。这个结论要用回放里
  整条 P(t) 曲线验证，不能靠直觉。
- `--referee-stale-after` 是「多少秒算过期」，默认 0.5 秒，和仲裁器的
  `stale_mark_s` 对齐。
- `--referee-log out/referee_0305.jsonl` 把每一帧的内容（四个槽位、年龄、
  策略）落盘，用于对账和论文统计。**每行都带 `write_ok`**：`true` = 串口写成功，
  `false` = 只组了帧没写出去（附 `write_error` 与 `write_mode`）。验收器只认
  `write_ok: true` 的行——只有时间戳的旧日志一律判 fail。
- 串口打不开时**不会拖垮视觉**：启动时打印 `referee_tx_error` 并退化成干跑
  （`write_mode: dry_run`，`write_ok` 恒为 false，**不算发送**）；
  运行中拔线则每次写失败都记一次（`frames_failed`），统计里看得见。

### 裁判串口的所有权（联合启动）

联合启动时**串口只归 runner**：它一个 fd 同时做两件事——读 `0x020C`/`0x020E`、
写 `0x0305`。接收节点完全不碰串口，只订阅 `/rmuc/demod_config`。

- 两个进程抢同一个 tty 在物理上不成立（读走字节、写没有同步），所以先定所有权。
- `--referee-level` 打开后，`0x020E` 的加密等级**变化时**发一次
  `/rmuc/demod_config`；不再每秒重发（那会把接收侧刚切好的等级顶回去）。
- 接收节点单独运行时才自己开串口（`rmuc_ros2_node.py --referee-serial`），
  这条路径和联合启动互斥。
- 拔线不崩：写失败返回 `False`（`write_ok: false`），读线程收到异常只报一次警告。

### 离线验收：pty 假串口（C 级证据）

不接 Pluto、不接裁判机也能把「串口单点所有权 + 等级通路 + 拔线」测到底：

```zsh
zsh -c 'source ~/.jg_env.zsh; source /opt/ros/jazzy/setup.zsh; \
        source build/radio/install/local_setup.zsh; \
        python3 tools/referee_pty_check.py --mode e2e'      # 或 --mode unplug
```

结果落 `out/referee_pty/<时间戳>/result.json`（带 commit、脚本哈希、日志哈希）。

它**能**证明：一个 fd 同时读 `0x020C/0x020E` 与写 `0x0305`、等级 1→3→2 只在变化时发布
（启动那次是初始发布，不是定时重发）、同一 pty 上 48 字节帧按 CRC 拆得出来、拔线不崩且
`SerialException` 原文进日志。
它**不能**证明：空口能收到这两条命令、真串口时序、裁判机真的收到 `0x0305`——那些仍是零样本。
按证据分级属 **C**（合成帧），不进阶段 3 验收表。

日志按 **session** 分隔：每次运行生成 `session_id` 写进每一行。日志是 append 的，
两次跑接在同一个文件里会让帧数翻倍（33 帧 → 66 行），所以验收时必须指定
`tools/stage3_accept.py --session <id>`；混了多个 session 又没指定，验收器直接判 fail。

线格式（`0xA5` 帧头 + CRC8 + CRC16）在 `radio/radar_parse_em_wave/rmuc/referee_frame.py`，
和接收方向共用同一份 CRC 表。统计字段分三态：`frames_composed`（组帧）、
`frames_sent`（**串口写成功**）、`frames_failed`（写失败），另有 `throttled`
（被 1 秒窗口硬闸门挡掉的拍）、`write_ok_ratio`、`effective_rate_hz`、
`dropped`（每台因无坐标或过期写成 `(0,0)` 的次数）、`sent_stale`、`last_max_age_s`。
**只有 `frames_sent` 能当成「发出去了」**。

联调验收：连续 10 秒无信号时真实发送 48 帧（4.806 Hz）、每台写 `(0,0)`；
断流 0.6 秒时 `drop` 下该台为 `(0,0)`、`send_stale` 下发出旧值。

## 2027 雷达侧接口（已核对协议原文，**尚未实现**）

除了无线链路的 `0x0A0x`，2027 协议还给雷达站开了三个常规链路接口。字段按
《2027 高校系列赛通信协议 V1.0.0》逐字节抄录，实现前请再对一遍原文。

| 命令 | 长度 | 方向 | 内容 |
| --- | --- | --- | --- |
| `0x0003` | 24B | 服务器→全体机器人 | 己方机器人血量、前哨和基地血量、双方总伤害差（3 Hz） |
| `0x020C` | 2B | 服务器→雷达 | 易伤/特殊标识位图 |
| `0x020E` | 8B | 服务器→雷达 | 自主决策信息同步 |
| `0x0121` | 13B | 雷达→（包在 `0x0301` 里） | 雷达自主决策指令 |

联合入口通过裁判串口读取 `0x0003`，以 `std_msgs/String` 在
`/rmuc/referee/packet_0x0003` 发布 JSON，包含 `ally_hp`、`damage_diff` 和接收时间 `stamp_ns`。
掉血比按同一时间窗口内的两路新鲜样本计算，仅用于诊断。面积占比是名义整圆占比，
决定首开还需评估圆在有效板面内能覆盖的伤害。

**`0x020C`**：bit0 对方重装、bit2 对方 3 号、bit3 对方 4 号、bit5 对方哨兵、
bit6 己方重装、bit8 己方 3 号、bit9 己方 4 号、bit11 己方哨兵，其余保留。
对方的判定是「被标记进度 ≥ 100」，己方是「≥ 50」。

**`0x020E`**：

| 偏移 | 字段 |
| --- | --- |
| byte0 bit0-1 | 雷达拥有触发双倍易伤的机会数（开局 0，至多 2） |
| byte0 bit2 | 对方是否正在被触发双倍易伤 |
| byte0 bit3-4 | **己方加密等级**（即对方干扰波难度，开局 1，最高 3） |
| byte0 bit5 | 当前是否可以修改密钥 |
| byte1 bit0 | 是否存在生效中的装甲加固区域 |
| byte1 bit1-3 | 剩余装甲加固机会数 |
| byte2-3 / byte4-5 / byte6-7 | 加固区域圆心 x、y 与半径，单位 mm |

`byte0 bit3-4` 就是现有文档里 `(radar_info >> 3) & 0x03` 取得加密等级的那两位——
2027 仍然成立，可以直接接到现有的 `interference_level` 通道。

**`0x0121`** 是 `0x0301`（机器人交互数据）的**子内容**，不是独立命令：
`0x0301` = 子内容 ID(2B) + 发送者 ID(2B) + 接收者 ID(2B) + 内容数据段(≤112B)。
它自己的 13 字节是：

| 偏移 | 字段 |
| --- | --- |
| 0 | 雷达是否确认触发双倍易伤：**单调递增、每次只能 +1** |
| 1-7 | 密钥指令：byte1=1 更新己方密钥；byte1=2 上报破解的对方密钥（10 秒冷却） |
| 8 | 雷达是否确认使用装甲加固机会：同样单调递增每次 +1 |
| 9-10 / 11-12 | 加固区域圆心 x、y，单位 mm |

两个计数值每次变化都必须加 1。重发同一申请应保持载荷一致，使用后续 `0x020E`
确认结果。当前协议未约定心跳，也未说明裁判收到但拒绝申请后的同值处理方式。

规则手册 §5.2 的名义面积公式为 `A/S = ρ²/(2+ρ²)`。
[答疑 #50](https://qingflow.com/appView/g79clgn1kk02/shareView/g79clh9dkk02?applyId=800986769)
确认面积实时更新，已生效圆的半径以最新 `0x020E` 为准。
[答疑 #91](https://qingflow.com/appView/g79clgn1kk02/shareView/g79clh9dkk02?applyId=800986810)
确认超出板面的圆面积不会补回。
[答疑 #45](https://qingflow.com/appView/g79clgn1kk02/shareView/g79clh9dkk02?applyId=800986764)
允许消耗一次机会恢复默认状态，当前 `0x0121` 字段表尚未定义取消编码。

联合入口在 `/jg_radar/radio_status` 的 `fortify` 项和定期终端输出中报告加固判断。
首次使用新增的 `0x0A05` ROS 字段前，接收端和联合入口须使用相同的重建产物（`bash tools/build_radio.sh`）。
现阶段等待对方出现有效的 `0x0A05` 加固半径。填入矩形有效受击面的 `fortify.plate_size_mm`
（`[宽, 高]`，单位 mm）后，候选圆心取几何中心。反推名义面积优先使用已配置的裁判基准面积
`fortify.a_plate_mm2`，留空时使用宽乘高。旧 `center_mm` 可读但不用于选圆心。
名义面积占比达到 `fortify.k_u_min` 后，再算有效板面与圆的交集比例。交集比例严格大于 50% 才
报告 `coverage_passed`，表示在均匀受击假设下预计减伤。有效面尺寸未知时等待配置。
面积与覆盖率结论需连续维持 `hold_s` 秒（默认 10 秒）。期间报告 `area_stabilizing`，结论反转或
任一侧遥测过期时重新计时。我方已经加固时，按最新 `0x020E` 的实际圆心和半径报告覆盖率。
该入口输出评估结果，尚未接入 `0x0121` 发送或自动换圆。
`fortify.damage_ratio.r_eta` 只用于诊断，来自己方 `0x0003` 与对方 `0x0A02` 的血量下降沿。
`hp_window_s` 和 `hp_min_samples` 分别控制窗口长度和每侧最少样本数。样本不足或过期时输出 `null`。
