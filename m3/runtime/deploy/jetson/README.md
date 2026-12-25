# V12 Jetson 文件回放

运行位置为 Jetson 的 ~/M3_V12_Deploy/shadow。默认只读取文件和打印结果，不打开串口、不连接 ROS、不启动电机。单独的 check_wheels.py 不属于这个离线包。

新版本部署包（例如 `~/M3_V30_Deploy`）在根目录增加 `deploy.json`，记录显示标签、检查点文件名、任务名、转向阈值和 `--operate` 确认字符串；`runtime/m3.py` 用它核对模型元数据并生成现场确认提示。没有 `deploy.json` 的旧 V12 包仍按 `model_59331.pt` 校验。

```bash
cd ~/M3_V12_Deploy/shadow
sha256sum -c SHA256SUMS
python3 -B test_shadow.py
python3 -B shadow.py
python3 -B shadow.py --case stairs
```

依赖使用系统 NumPy 和 ONNX Runtime CPU，MuJoCo 3.11.0 在 shadow/lib 私有目录中，仅用于运动学和逆动力学。打包后运行时目录保留顶层 `deploy/` 包，`shadow.py` 以 `from deploy...` 导入；仓库内对应源码位于 `m3/runtime/deploy/`。模型和映射由 ../offline/SHA256SUMS 核验。详见 verified.log。

## 离线比较

四段输入从本机 V12 传感器模拟采集。文件带底层传感器、事件与指令，另存参考动作、观测、状态、接触和速度用于评分。新运行从空历史开始，上一动作来自自身控制器。状态机在读完首帧与 140 帧静置数据后处理指令。仿真日志里的后续传感器不会因为本次输出而改变。接触误差对照本机估计器，不代表真机接触准确率。ms_p50_p95_p99_max 只统计逐步计算，不含硬件收发、调度与日志。turn 末尾包含主动阻尼事件。

## 自有文件

`python3 -B shadow.py --input capture.npz --output diagnostics.npz`。输出必须是新文件。NPZ 不使用 pickle，需包含两个二维数组。

- raw 形状 [N,59]，每行按顺序为单调秒时间戳、16 路原始位置 rad、16 路速度 rad/s、16 路反馈力矩 Nm、机身姿态 wxyz、陀螺仪 rad/s、加速度计比力 m/s²。三组驱动数据均按 mapping.json 槽位，未经符号修正。周期 2.5 ms，回放容差 0.5 ms。仿真姿态和比力取区间开始，速度和编码器取区间末。真实异步采集必须先验证各通道的新鲜度、时基、安装方向和采样对齐。
- commands 形状 [N-141,4]，首列为事件 0 或小写 z/c/x/v 的 ASCII 值，其余为 vx、vy、yaw。初始姿态应为静止趴地。必须经历策略推理才产生结果。
- 输出仅用于分析，含 diagnostics（状态、12 个腿目标、4 个轮目标、4 个接触标志、3 维估计速度）、ticks、obs、actions、compute_ms。目标为模型内部顺序和方向，未转换为驱动命令。
- 现有 legs.jsonl 缺四轮、频率约 50 Hz，不能作为真实策略回放。测试用它验证缺失输入拒绝。离线错误会终止本次处理，没有真实执行器保护功能。

## 本机复建

在 rc狗 目录，使用原有 MJLab 环境。D 指向已保存的 V12 验证目录。下例生成隔离副本。

```bash
D=logs/validation/m3_check
P=../unitree_rl_mjlab/.venv/bin/python
B=$(mktemp -d "$D/rebuild.XXXXXX")
"$P" m3/scripts/deploy_pack/package_shadow.py "$B"
"$P" m3/scripts/deploy_pack/capture_shadow.py path/to/model.pt "$D/offline" "$B"
cp "$D/bench/legs.jsonl" "$B/"
```
