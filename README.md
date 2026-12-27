# VD / M3 轮足狗训练

## M3 当前入口

| 用途 | 文件 |
|---|---|
| V33 横移起步与逐腿方向 | [训练说明](m3/docs/V33.md)、[启动脚本](m3/scripts/train_v33.sh)、[起步测试](m3/tests/bench_onset.py) |
| V32 长距离横移、短训对比和自动评估 | [V32.md](m3/docs/V32.md) |
| V31 / V32 公共配置与独立入口 | [builder.py](m3/rl/versions/builder.py)、[V31](m3/rl/versions/precision_v31.py)、[V32](m3/rl/versions/precision_v32.py) |
| V31 平地步态重训与楼梯保持 | [V31.md](m3/docs/V31.md) |
| V31 启动训练 | [train_v31.sh](m3/scripts/train_v31.sh) |
| V31 奖励与楼梯教师 | [precision_v31.py](m3/rl/versions/precision_v31.py) |
| V32 启动训练 | [train_v32.sh](m3/scripts/train_v32.sh) |
| 回放与传感器仿真 | [common/cli/play.py](common/cli/play.py) 和 [m3/scripts/simulate.py](m3/scripts/simulate.py) |
| 六方向、静止和楼梯回归 | [evaluate.py](m3/scripts/evaluate.py) |
| Jetson 离线打包与采集 | [m3/scripts/deploy_pack/](m3/scripts/deploy_pack/) |
| 独立测试与专项评估 | [m3/tests/](m3/tests/) 中的配置、运动与部署测试 |
| 模型、日志、源码快照 | `logs/m3/precision/<运行目录>/` |

V31、V32 和 V33 分别声明训练配置，只共享通用模块。保留 V27 教师权重和各自选定的初始化权重。历史训练源码可通过 Git 查看。

### M3 代码位置

- `m3/spec/robot.py` 定义机器人模型和执行器，`m3/env/task.py` 组装环境，`m3/registry.py` 注册任务，`m3/play.py` 负责回放。
- `m3/env/locomotion/` 包含速度指令、轮腿接触、坡道、楼梯和停车相关逻辑。
- `m3/rl/training/` 包含环境配置、训练器和损失函数。`m3/rl/pair_training.py` 保留原有镜像函数的导入路径。
- `m3/rl/versions/` 包含两个独立版本入口、公共配置构建器和贴地步态评分函数。新增版本应直接使用公共模块，禁止导入另一个版本的配置。
- `m3/runtime/deploy/` 是 M3 的部署架构：策略加载、历史观测、状态机、传感器估计、独立 MuJoCo 控制和 `jetson/` 实机与影子链路。
- `m3/assets/` 存放 URDF 和网格，`m3/spec/constants.py` 存放训练与部署共用的机器人/控制常量，`m3/config/base.yaml` 是硬件映射配置模板。
- `m3/scripts/` 存放 M3 专用启动、导出、仿真、评估、Jetson 打包与当前训练脚本。
- `m3/tests/` 存放 M3 回归与专项评估脚本。
- `vd/spec/`、`vd/env/`、`vd/rl/`、`vd/runtime/` 是 VD 的对应分层。
- `vd/runtime/deploy/` 只预留 VD 的部署包位置，当前没有 VD 部署代码；VD 目前只有训练与 MJLab 回放。

## 项目结构与历史说明

项目采用 `vd/`、`m3/` 并列结构：每条狗各自拥有机器人定义、观测、动作、奖励和任务注册；`common/` 放训练框架、快照、轨迹记录，以及两条狗共用的楼梯/障碍赛地形、回放场景和站定控制器。当前 `m3/` 已补齐平行实现：`M3-Flat`、`M3-Rough`、`M3-Hybrid`、`M3-Stairs`、`M3-Stairs-Foundation`、`M3-Blind`；模型来自 HIMLoco M3 URDF/STL，机器人和奖励参数与 VD 各自独立，共用 `common/` 的地形、回放场景和站定控制器。

VD 仍然使用原有任务名 `VD-Flat`、`VD-Rough`、`VD-Hybrid`、`VD-Stairs`、`VD-Stairs-Foundation`、`VD-Blind`。新狗使用独立前缀，例如 `M3-Blind`。

当前代码在 V7 基础上移除了人工步态与停车控制器：ManeuverGait、BlindBrake、ParkingController、方向锁定和上坡支撑转移均已删除。策略网络输出 16 维腿轮动作直接驱动执行器，保留底层动作映射、限幅和 NaN 检测。移除前代码快照位于 `logs/validation/2026-12-16_before_remove_controllers/source.zip`（历史快照，旧目录可能已清理）；原 V7 快照位于 `logs/vd/blind/2026-12-14_16-04-31_blind_front_support_v7/source_v7_verified.zip`。

2026-12-17 起回放层新增零指令平地站定控制器 `common/replay/stand.py`：默认启用，仅在零指令、四轮等高接触且机身水平时，把策略动作平滑混合到标定站姿；正常行走和爬楼不受影响。修改前快照位于 `logs/validation/2026-12-17_before_stand_controller/source.zip`。

旧的 V7 停车修正模型依赖已删除的控制器，回放表现会与之前不同，建议用当前代码重新训练。训练中 Actor 仍使用五帧本体历史，未加入地形扫描或楼梯位置。

## 开始续训

本轮的 V7 停车修正版从 `logs/vd/blind/2026-12-14_16-04-31_blind_front_support_v7/model_4999.pt` 恢复 Actor、Critic 和优化器，4096 个环境，再训练 50000 轮，每 500 轮保存。下一次训练应改用新的基础模型和检查点：

```bash
cd ~/下载/rc狗
../unitree_rl_mjlab/.venv/bin/python -u -m common.cli.train VD-Blind \
  --env.scene.num-envs 4096 \
  --agent.resume True \
  --agent.load-run <基础运行目录名> \
  --agent.load-checkpoint <基础检查点> \
  --agent.max-iterations 50000 \
  --agent.save-interval 500 \
  --agent.run-name <新运行名>
```

训练输出位于 `logs/<机器人>/<任务>/日期时间_运行名/`，例如 VD 盲走是 `logs/vd/blind/日期时间_运行名/`，M3 盲走是 `logs/m3/blind/日期时间_运行名/`。每次运行包含参数、TensorBoard、source.zip 与 source_manifest.json。Ctrl+C 会额外保存 model_interrupted.pt。新模型的停车能力需要后续独立验证，有限测试不能保证所有摩擦、速度和姿态都不翻车。

## M3 训练与回放

M3 使用统一的 `python -m common.cli.train` 和 `python -m common.cli.play` 入口，M3 专用启动与评估脚本在 `m3/scripts/`，日志自动写入 `logs/m3/<任务>/`：

```bash
../unitree_rl_mjlab/.venv/bin/python -u -m common.cli.train M3-Blind \
  --env.scene.num-envs 4096 --agent.max-iterations 3000 --agent.save-interval 500 \
  --agent.run-name m3_blind_v1

../unitree_rl_mjlab/.venv/bin/python -m common.cli.play M3-Blind \
  --checkpoint-file logs/m3/blind/<运行目录>/model_xxx.pt --stairs-start race --spawn 1
```

M3 站定控制器使用 `m3/spec/constants.py` 中的小腿偏置 `STAND_CALF_OFFSET = 0.28`（对应机身高度约 0.348m，接近行走高度）；VD 使用 `vd/spec/robot.py` 中的 `STAND_CALF_OFFSET = 0.1375`。

M3 训练和回放默认直接学习左右两个方向，不再启用镜像映射；旧实验中的镜像工具仍保留在 `common/replay/symmetry.py`，回放时如需尝试可用 `--mirror-symmetry` 显式开启。

## 验证

M3 回归评估入口为 `m3/scripts/evaluate.py`，使用 `m3/tests/bench_tracking.py`、`bench_crest.py` 和 `check_motion.py`。长距离横移测试见 `m3/tests/bench_line.py`。

```bash
P=../unitree_rl_mjlab/.venv/bin/python
"$P" m3/tests/check_v32.py
"$P" m3/tests/check_v31.py
"$P" m3/tests/check_cli.py
"$P" m3/tests/check_deploy_pack.py
"$P" m3/scripts/evaluate.py <检查点>
```

验证脚本直接加载策略网络输出动作，不再经过人工步态或停车控制器。

## 代码快照与回退

训练启动和结束时都会把核心代码、配置、URDF、地图和网格写入运行目录的 `source.zip`，并生成 `source_manifest.json` 记录 SHA-256。也可以手动操作：

```bash
# 为指定运行目录（省略则取 logs 下最新运行）生成快照
../unitree_rl_mjlab/.venv/bin/python -m common.train.snapshot snapshot logs/vd/blind/<运行目录>
# 不包含 STL 网格，体积更小
../unitree_rl_mjlab/.venv/bin/python -m common.train.snapshot snapshot logs/vd/blind/<运行目录> --no-assets
# 校验快照
../unitree_rl_mjlab/.venv/bin/python -m common.train.snapshot verify logs/vd/blind/<运行目录>
# 恢复该次运行的代码（默认先备份当前代码到 logs/validation/）
../unitree_rl_mjlab/.venv/bin/python -m common.train.snapshot restore logs/vd/blind/<运行目录>
```

回退到某次训练效果时，先恢复对应目录的代码快照，再用同一目录里的检查点回放或续训。

## 平地站定控制器

`common.cli.play` 默认在策略动作后接入 `FlatStandController`：

- 触发条件：零速度指令、四轮接触、横滚与俯仰小于 6°、四轮高度差小于 3cm、机身水平速度小于 0.08m/s，并持续 0.15s；
- 站定动作：默认站姿加小腿伸展偏置（保持机身高度约 0.333m），四个轮速目标为 0；
- 平滑过渡：进入约 0.3s、退出约 0.25s；任意非零指令、轮子离地、倾斜或轮高差增大时退出；
- 关闭控制器使用 `--no-stand-controller`；打印进出状态使用 `--stand-debug`。

```bash
../unitree_rl_mjlab/.venv/bin/python -m common.cli.play VD-Blind \
  --checkpoint-file <检查点> --stairs-start flat --command 0 0 --headless-steps 1000
```

## 回放地图重生

桌面「机器人训练回放」使用 `common/replay/launcher.py`。也可从项目根目录执行 `/usr/bin/python3.12 -m common.replay.launcher`。仿真和 TensorBoard 使用相邻的 `unitree_rl_mjlab/.venv`。

从「机器人训练回放」启动 VD 轨迹时使用障碍赛地图。仿真窗口内按 `1` 重生到楼梯前，按 `2` 重生到斜坡前，按 `3` 重生到坑区入口前；空格回到当前重生点。重生会清零速度和控制状态。初始重生点也可在命令行指定：

```bash
../unitree_rl_mjlab/.venv/bin/python -m common.cli.play VD-Blind \
  --checkpoint-file <检查点> --stairs-start race --spawn 1
```

## M3-Blind 实机控制模拟（仅仿真）

重新打开「机器人训练回放」，选择 M3-Blind 和检查点，默认勾选「实机控制模拟」，点击「打开控制模拟」。取消勾选时仍使用原 MJLab 回放。模拟模式只使用仿真窗口的键盘，切走焦点会清空运动指令，平台速度框禁用。

1. 初始 PASSIVE 趴地。按 Z，控制器从实测关节角用约 2 秒平滑起立，轮子配合收放腿。等 STAND 稳定约半秒后按 C，进入 RL，等半秒再操作。
2. 按住 W/S 前后、A/D 左右（0.3 m/s），Q/E 左右转（0.6 rad/s）。松开归零，实际减速受模型和地形影响。平地稳定时辅助站定。
3. 按 X 请求停车趴下，等待水平支撑稳定 0.3 秒后收腿。等待中再次按 X 可取消。楼梯或坡面不满足条件时，先取消再走到平地。
4. V 立即切入阻尼并锁定，可能倒地。空格重置当前出生点，1 楼梯、2 斜坡、3 坑区入口。重置后重新按 Z、C。Esc 退出。

在项目根目录可用以下示例独立运行。替换 CKPT 即可测试其他相同结构的 M3-Blind 模型。

```bash
P=../unitree_rl_mjlab/.venv/bin/python
CKPT=$(ls -t logs/m3/blind/*v12_ramp*/model_55500.pt | head -1)
"$P" m3/scripts/simulate.py --checkpoint-file "$CKPT" --spawn 1
"$P" m3/tests/check_fsm.py "$CKPT"
"$P" m3/scripts/export.py "$CKPT" --output /tmp/m3_actor.onnx
```

m3/runtime/deploy/scene.py 使用原生 MuJoCo，400 Hz 关节控制，50 Hz 策略推理。楼梯和斜坡出生点分别前移 17 cm 和 14 cm，避免折腿时后轮与障碍物重叠。接触和摩擦与原训练环境有差异，V12 测试中上坡侧偏更明显。ONNX 仅含策略网络、观测归一化及输出裁剪，不包含历史观测构造、状态机、执行器控制或硬件通信。未接入真机及 Xbox。

### V12 传感器估计模式

重新打开「机器人训练回放」，选择 M3-Blind，勾选「控制模拟」，从下拉框选「仿真真值」或「传感器估计」。重新启动回放后切换生效。窗口标题分别为 TRUTH 和 SENSORS。两者共用原来的 PT 模型及键盘。默认保留真值作对照。

```bash
cd ~/下载/rc狗
P=../unitree_rl_mjlab/.venv/bin/python
CKPT=path/to/v12_model.pt  # 历史示例，若旧模型已清理请替换
"$P" m3/scripts/simulate.py --checkpoint-file "$CKPT" --sensors
"$P" m3/tests/check_fsm.py "$CKPT" --cycles 2 --sensors
"$P" m3/tests/estimator_validation.py "$CKPT"
```

- m3/runtime/deploy/scene.py 在仿真端生成 SensorFrame。模拟机身 IMU 位于基座原点，输出姿态四元数、机身角速度和比力。编码器按 FL、FR、RL、RR 排列，先 12 个腿关节后 4 个轮。使用限幅后的施加力矩模拟理想输出力矩。
- m3/runtime/deploy/robot_state.py 只向估计器传递这些数据。m3/runtime/deploy/kinematics.py 在不加载地图的独立 URDF 模型中将基座平移固定为零，计算轮心相对位置、雅可比及含转子惯量的逆动力学。起趴补偿使用轮心在机身前向轴上的投影。
- m3/runtime/deploy/contact_estimator.py 用力矩残差估算轮端外力，分别判断触碰及承重。策略用触碰和离地计时，调平用承重。m3/runtime/deploy/velocity_estimator.py 对三个速度分量分别进行惯性预测和轮腿里程计卡尔曼更新，按支撑及速度残差降权。没有估计 IMU 偏置，侧滑或长时间腾空可能导致漂移。
- m3/runtime/deploy/posture_estimator.py 通过折腿角、相对高度、姿态、角速度和关节速度估计稳定趴姿。无法识别所有腹部碰撞。真机仍需独立安全保护。
- TensorBoard 选择 tracking/sim_sensors 下同一时间的 actual 和 estimated，搜索 Estimator/。速度为世界坐标系 m/s，轮高误差扣除共同平移。Tracking/ 下的运动指令跟踪仍使用航向坐标。真值保留用于仿真物理、重置、显示和评分，不回填估计器。
- 对照脚本从静止起立后以 0.3 m/s 直行指定时间再停 2 秒。接触一致率统计全部采样时刻，包括持续支撑。结果仅适用于理想无噪声仿真，不代表真实反馈误差。真机接入前应验证时间同步、IMU 安装位置、力矩标定、滤波和轮胎打滑。

### Jetson 上的 V12 离线部署验证

见 [部署与复测说明](m3/runtime/deploy/jetson/README.md)。机载目录 ~/M3_V12_Deploy/shadow 使用独立的 MuJoCo 动力学模型、共享状态机和 ONNX Runtime。仅读文件，无硬件控制输出。
