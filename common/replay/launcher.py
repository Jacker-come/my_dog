#!/usr/bin/env python3
"""Browse local training runs, open their charts, and launch their simulators."""

import os
import re
import signal
import subprocess
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import messagebox, ttk

import sys

VD = Path(__file__).resolve().parents[2]
UNITREE = VD.parent / "unitree_rl_mjlab"
sys.path.insert(0, str(VD))

from common.replay.replay_control import (
    COMMAND_FILE, DEFAULT_VELOCITY, FOLLOW_CAMERA, parse_velocity, reset_request_path, write_velocity, write_reset_request,
)

VD_HYBRID_TASK = "VD-Hybrid"
VD_STAIRS_TASK = "VD-Stairs"
VD_BLIND_TASK = "VD-Blind"
VD_FOUNDATION_TASK = "VD-Stairs-Foundation"
VD_PIT_TASK = "VD-Pit"
VD_MIXED_TASK = "VD-Mixed"
VD_COURSE_TASK = "VD-Course"
VD_COURSES = (VD_COURSE_TASK, VD_MIXED_TASK, VD_PIT_TASK, VD_STAIRS_TASK, VD_BLIND_TASK)
M3_FLAT_TASK = "M3-Flat"
M3_ROUGH_TASK = "M3-Rough"
M3_HYBRID_TASK = "M3-Hybrid"
M3_STAIRS_TASK = "M3-Stairs"
M3_FOUNDATION_TASK = "M3-Stairs-Foundation"
M3_BLIND_TASK = "M3-Blind"
M3_PROPRIO_TASK = "M3-Proprio"
M3_MANEUVER_TASK = "M3-Maneuver"
M3_CREST_TASK = "M3-Crest"
M3_PRECISION_TASK = "M3-Precision"
M3_SENSOR_TASKS = (M3_PROPRIO_TASK, M3_MANEUVER_TASK, M3_CREST_TASK, M3_PRECISION_TASK)
M3_SIM_TASKS = (M3_BLIND_TASK, *M3_SENSOR_TASKS)
M3_COURSES = (M3_HYBRID_TASK, M3_STAIRS_TASK, M3_FOUNDATION_TASK, *M3_SIM_TASKS)
STATE = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state")) / "robot-replays"
MODEL = re.compile(r"model_(\d+)\.pt$")
TENSORBOARD_URL = re.compile(r"http://127\.0\.0\.1:\d+/")
REPLAY_SCENES = ("原地形", "障碍赛地图")

# Project, path from its root to the experiment, and its playback task.
EXPERIMENTS = (
    (VD, "logs/vd/flat", "VD-Flat"),
    (VD, "logs/vd/rough", "VD-Rough"),
    (VD, "logs/vd/hybrid", VD_HYBRID_TASK),
    (VD, "logs/vd/stairs", VD_STAIRS_TASK),
    (VD, "logs/vd/mixed", VD_MIXED_TASK),
    (VD, "logs/vd/course", VD_COURSE_TASK),
    (VD, "logs/vd/pit", VD_PIT_TASK),
    (VD, "logs/vd/blind", VD_BLIND_TASK),
    (VD, "logs/vd/stairs_foundation", VD_FOUNDATION_TASK),
    (VD, "logs/m3/flat", M3_FLAT_TASK),
    (VD, "logs/m3/rough", M3_ROUGH_TASK),
    (VD, "logs/m3/hybrid", M3_HYBRID_TASK),
    (VD, "logs/m3/stairs", M3_STAIRS_TASK),
    (VD, "logs/m3/stairs_foundation", M3_FOUNDATION_TASK),
    (VD, "logs/m3/blind", M3_BLIND_TASK),
    (VD, "logs/m3/proprio", M3_PROPRIO_TASK),
    (VD, "logs/m3/maneuver", M3_MANEUVER_TASK),
    (VD, "logs/m3/crest", M3_CREST_TASK),
    (VD, "logs/m3/precision", M3_PRECISION_TASK),
    (UNITREE, "logs/rsl_rl/go2_velocity", None),
)


@dataclass(frozen=True)
class Run:
    project: Path
    folder: Path
    task: str
    checkpoints: tuple[Path, ...]
    modified: float


def preferred_model(run):
    if not run.checkpoints:
        return ""
    if run.project == VD and run.task == "M3-Precision":
        choice = run.folder / "validation" / "recommended.txt"
        try:
            name = choice.read_text().strip()
        except OSError:
            name = ""
        if any(p.name == name for p in run.checkpoints):
            return name
    return run.checkpoints[-1].name


def discover_runs():
    runs = []
    for project, experiment, task in EXPERIMENTS:
        root = project / experiment
        if not root.is_dir():
            continue
        for folder in root.iterdir():
            if not folder.is_dir():
                continue
            models = [(int(match[1]), path) for path in folder.glob("model_*.pt")
                      if (match := MODEL.fullmatch(path.name)) and path.is_file()]
            events = tuple(folder.glob("events.out.tfevents.*"))
            if not models and not events:
                continue
            run_task = task
            if run_task is None:
                config = folder / "params/env.yaml"
                if config.is_file():
                    rough = re.search(r"^    terrain_type:\s+generator\s*$", config.read_text(), re.M)
                    run_task = "Unitree-GO2-Rough" if rough else "Unitree-GO2-Flat"
                else:
                    run_task = "Unitree-GO2-Rough" if "rough" in folder.name.lower() else "Unitree-GO2-Flat"
            checkpoints = tuple(path for _, path in sorted(models))
            latest = checkpoints[-1] if checkpoints else max(events, key=lambda path: path.stat().st_mtime)
            runs.append(Run(project, folder, run_task, checkpoints, latest.stat().st_mtime))
    return sorted(runs, key=lambda run: run.modified, reverse=True)


def replay_command(run, checkpoint, velocity, command_file, follow_camera=False,
                   simulate_m3=False, sensors=False):
    env = os.environ.copy()
    env[COMMAND_FILE] = str(command_file)
    env[FOLLOW_CAMERA] = str(int(follow_camera))
    helper_paths = (str(Path(__file__).resolve().parent), env.get("PYTHONPATH", ""))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, helper_paths))
    if run.project == VD:
        python = VD / ".venv/bin/python"
        if not python.is_file():
            python = UNITREE / ".venv/bin/python"
        args = ["-m", "common.cli.play", run.task, "--checkpoint-file", str(checkpoint),
                "--command", str(velocity[0]), str(velocity[2])]
        if run.task in (VD_HYBRID_TASK, *VD_COURSES, *M3_COURSES):
            args.extend(["--lateral-speed", str(velocity[1])])
        args.extend(["--stairs-start","race"])
        if simulate_m3 and run.task in M3_SIM_TASKS:
            args = ["-m", "m3.scripts.simulate", "--checkpoint-file", str(checkpoint)]
            if sensors or run.task in M3_SENSOR_TASKS:
                args.append("--sensors")
    elif run.project == UNITREE:
        python = run.project / ".venv/bin/python"
        args = ["scripts/play.py", run.task, "--checkpoint-file", str(checkpoint),
                "--num-envs", "1", "--viewer", "native"]
    else:
        raise ValueError(f"不支持该项目 {run.project}")
    if not python.is_file():
        raise FileNotFoundError(f"找不到回放 Python 环境\n{python}")
    return [str(python), "-u", *args], env


def active_playback():
    """Detect a replay process started by another launcher or terminal."""
    for process in Path("/proc").glob("[0-9]*"):
        try:
            args = (process / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if not args or not Path(os.fsdecode(args[0])).name.startswith("python"):
            continue
        arguments = [os.fsdecode(arg) for arg in args[1:] if arg]
        if arguments[:1] == ["-u"]:
            arguments = arguments[1:]
        if any(arg in ("common.cli.play", "m3.scripts.simulate") for arg in arguments):
            return True
        script = next((Path(arg) for arg in arguments if arg.endswith(".py")), None)
        if script is None or "scripts" not in script.parts[:-1]:
            continue
        if script.name in ("play.py", "simulate.py", "simulate_m3.py") or script.name.startswith("play_"):
            return True
    return False


class ReplayLauncher:
    def __init__(self, window):
        self.window = window
        self.runs = []
        self.active_simulation = False
        self.process = None
        self.replay_run = None
        self.command_file = None
        self.pending_velocity = None
        self.viewer_keys = None
        self.log_path = None
        self.chart_process = None
        self.chart_folder = None
        self.chart_url = None
        self.status = tk.StringVar(value="选择一项训练，双击即可回放。")
        self.velocity = tuple(tk.StringVar(value=f"{value:g}") for value in DEFAULT_VELOCITY)
        self.follow_camera = tk.BooleanVar(value=False)
        self.simulate_m3 = tk.BooleanVar(value=True)
        self.m3_feedback = tk.StringVar(value="仿真真值")
        self.scene = tk.StringVar(value=next(iter(REPLAY_SCENES)))
        self.scene_default_speed = DEFAULT_VELOCITY[0]
        self.model = tk.StringVar()

        window.title("机器人训练回放")
        window.geometry("1060x620")
        window.minsize(800, 480)
        window.configure(bg="#f5f7fa")
        window.protocol("WM_DELETE_WINDOW", self.close)
        style = ttk.Style(window)
        style.theme_use("clam")
        style.configure("TFrame", background="#f5f7fa")
        style.configure("TLabel", background="#f5f7fa", foreground="#23354d")
        style.configure("Treeview", rowheight=30, fieldbackground="white")
        style.configure("Treeview.Heading", font=("sans-serif", 10, "bold"))

        frame = ttk.Frame(window, padding=22)
        frame.pack(fill="both", expand=True)
        header = ttk.Frame(frame)
        header.pack(fill="x", pady=(0, 14))
        ttk.Label(header, text="训练回放", font=("sans-serif", 21, "bold")).pack(side="left")
        ttk.Button(header, text="刷新列表", command=self.refresh).pack(side="right")
        ttk.Button(header, text="训练曲线", command=self.open_charts).pack(side="right", padx=(0, 8))

        columns = ("task", "project", "run", "model", "date")
        table_frame = ttk.Frame(frame)
        table_frame.pack(fill="both", expand=True)
        self.table = ttk.Treeview(table_frame, columns=columns, show="headings", selectmode="browse")
        for name, label, width in zip(columns, ("任务", "项目", "训练目录", "最新模型", "保存时间"),
                                      (175, 190, 345, 110, 125)):
            self.table.heading(name, text=label)
            self.table.column(name, width=width, stretch=name == "run")
        scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.table.pack(fill="both", expand=True)
        self.table.bind("<<TreeviewSelect>>", self.update_selection)
        self.table.bind("<Double-1>", self.double_click)

        options = ttk.Frame(frame)
        options.pack(fill="x", pady=(16, 8))
        ttk.Label(options, text="检查点").pack(side="left")
        self.models = ttk.Combobox(options, textvariable=self.model, state="readonly", width=17)
        self.models.pack(side="left", padx=(7, 16))
        ttk.Checkbutton(options, text="跟随镜头（下次打开时生效）",
                        variable=self.follow_camera).pack(side="left", padx=(0, 12))
        self.launch_button = ttk.Button(options, text="打开回放", command=self.launch)
        self.launch_button.pack(side="left", padx=(0, 8))
        ttk.Button(options, text="停止回放", command=self.stop).pack(side="left", padx=(0, 8))
        ttk.Button(options, text="查看回放日志", command=self.show_log).pack(side="left")

        controls = ttk.Frame(frame)
        controls.pack(fill="x", pady=(0, 8))
        labels = ("前＋后− (m/s)", "左移＋右移− (m/s)", "左转＋右转− (rad/s)")
        self.speed_widgets = []
        for index, (label, value) in enumerate(zip(labels, self.velocity)):
            ttk.Label(controls, text=label).pack(side="left")
            entry = ttk.Entry(controls, textvariable=value, width=7)
            entry.pack(side="left", padx=(6, 12))
            self.speed_widgets.append(entry)
            entry.bind("<Return>", lambda _event: self.apply_velocity())
            value.trace_add("write", self.schedule_velocity)
            if index == 1:
                self.lateral_input = entry
        actions = ttk.Frame(frame)
        actions.pack(fill="x", pady=(0, 8))
        self.speed_widgets.append(ttk.Button(actions, text="应用速度", command=self.apply_velocity))
        self.speed_widgets[-1].pack(side="left", padx=(0, 8))
        self.speed_widgets.append(ttk.Button(actions, text="清零", command=self.zero_velocity))
        self.speed_widgets[-1].pack(side="left", padx=(0, 8))
        self.reset_button = ttk.Button(actions, text="回到出生点", command=self.reset_replay,
                                       state="disabled")
        self.reset_button.pack(side="left")
        scene_options = ttk.Frame(frame)
        scene_options.pack(fill="x", pady=(0, 8))
        ttk.Label(scene_options, text="回放场景").pack(side="left")
        self.scenes = ttk.Combobox(scene_options, textvariable=self.scene, state="disabled",
                                   values=tuple(REPLAY_SCENES), width=13)
        self.scenes.pack(side="left", padx=(7, 0))
        self.scenes.bind("<<ComboboxSelected>>", self.update_scene_speed)
        self.sim_box = ttk.Checkbutton(scene_options, text="控制模拟 · Z 起立 / C 接管 / X 趴下 / V 阻尼",
                                       variable=self.simulate_m3, command=self.update_velocity_inputs)
        self.feedback_box = ttk.Combobox(scene_options, textvariable=self.m3_feedback,
            state="readonly", values=("仿真真值", "传感器估计"), width=12)
        ttk.Label(frame, text="仿真窗口内按住 W/S 前后、A/D 左右（0.3 m/s）、Q/E 左右转（VD/M3 0.6，其他 0.3 rad/s） · 松开停止 · 空格重生 · VD/M3 按1楼梯前 / 2斜坡前 / 3坑区入口").pack(anchor="w", pady=(0, 4))
        ttk.Label(frame, textvariable=self.status, wraplength=920).pack(anchor="w")
        self.refresh(auto_select=True)

    def selected(self):
        selection = self.table.selection()
        return self.runs[int(selection[0])] if selection else None

    def refresh(self, auto_select=True):
        current = self.selected()
        self.runs = discover_runs()
        self.table.delete(*self.table.get_children())
        selected = "0"
        for index, run in enumerate(self.runs):
            stamp = datetime.fromtimestamp(run.modified).strftime("%m-%d %H:%M")
            latest = run.checkpoints[-1].name if run.checkpoints else "等待保存"
            project_name = run.project.name
            self.table.insert("", "end", iid=str(index),
                              values=(run.task, project_name, run.folder.name,
                                      latest, stamp))
            if current and run.folder == current.folder:
                selected = str(index)
        if self.runs and auto_select:
            self.table.selection_set(selected)
            self.table.see(selected)
        self.update_selection()
        if not self.runs:
            self.status.set("没有找到训练日志或检查点。")

    def update_selection(self, _event=None):
        run = self.selected()
        if run is not None and run.task in M3_SIM_TASKS:
            self.sim_box.pack(side="left", padx=14)
        else:
            self.sim_box.pack_forget()
        self.update_velocity_inputs()
        self.update_scene_options()
        if run is None:
            self.models.configure(values=())
            self.model.set("")
            return
        self.models.configure(values=[p.name for p in reversed(run.checkpoints)])
        if getattr(self, "_model_folder", None) != run.folder or self.model.get() not in [p.name for p in run.checkpoints]:
            self.model.set(preferred_model(run))
        self._model_folder = run.folder

    def update_scene_options(self, _event=None):
        run = self.selected()
        scene = "障碍赛地图" if run is not None and run.project == VD else "原地形"
        self.scene.set(scene)
        self.scenes.configure(values=(scene,), state="disabled")
        self.update_scene_speed()

    def update_scene_speed(self, _event=None):
        if self.process is not None and self.process.poll() is None:
            return
        run = self.selected()
        speed = 0.0 if run is not None and run.project == VD else DEFAULT_VELOCITY[0]
        if self.velocity[0].get() == f"{self.scene_default_speed:g}":
            self.velocity[0].set(f"{speed:g}")
        self.scene_default_speed = speed

    def double_click(self, event):
        if self.table.identify_row(event.y):
            self.launch()

    def open_charts(self):
        run = self.selected()
        if run is None:
            self.status.set("请先选择一条训练记录。")
            return
        if not any(run.folder.glob("events.out.tfevents.*")):
            self.status.set("这条记录尚未写出 TensorBoard 日志。")
            return
        if self.chart_folder == run.folder and self.chart_process.poll() is None:
            if self.chart_url:
                self.open_chart_browser()
            return

        self.stop_charts()
        python = UNITREE / ".venv/bin/python"
        if not python.is_file():
            messagebox.showerror("TensorBoard 无法启动", f"找不到 Python 环境\n{python}")
            return
        log_path = STATE / "tensorboard.log"
        try:
            STATE.mkdir(parents=True, exist_ok=True)
            with log_path.open("w") as log:
                process = subprocess.Popen(
                    [str(python), "-u", "-m", "tensorboard.main", "--logdir", str(run.folder),
                     "--host", "127.0.0.1", "--port", "0", "--load_fast=false",
                     "--reload_interval", "15", "--samples_per_plugin", "scalars=400"],
                    stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                )
        except OSError as error:
            messagebox.showerror("TensorBoard 无法启动", str(error))
            return
        self.chart_folder = run.folder
        self.chart_process = process
        self.status.set(f"正在加载 {run.folder.name} 的训练曲线。")
        self.window.after(250, self.wait_for_charts, process, log_path, 80)

    def wait_for_charts(self, process, log_path, attempts):
        if process is not self.chart_process:
            return
        if process.poll() is not None or not attempts:
            self.stop_charts()
            self.status.set(f"TensorBoard 启动失败。日志位于 {log_path}")
            return
        match = TENSORBOARD_URL.search(log_path.read_text(errors="replace"))
        if match:
            self.chart_url = match[0]
            self.open_chart_browser()
        else:
            self.window.after(250, self.wait_for_charts, process, log_path, attempts - 1)

    def open_chart_browser(self):
        self.status.set(f"训练曲线已就绪 · {self.chart_url}")
        try:
            subprocess.Popen(["xdg-open", self.chart_url],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            self.status.set(f"请在浏览器中打开训练曲线 · {self.chart_url}")

    def stop_charts(self):
        if self.chart_process is not None and self.chart_process.poll() is None:
            self.chart_process.terminate()
        self.chart_process = self.chart_folder = self.chart_url = None

    def close(self):
        self.stop()
        if self.command_file is not None:
            self.command_file.unlink(missing_ok=True)
            reset_request_path(self.command_file).unlink(missing_ok=True)
        self.stop_charts()
        self.window.destroy()

    def velocity_run(self):
        if self.process is not None and self.process.poll() is None:
            return self.replay_run
        return self.selected()

    def update_velocity_inputs(self):
        run = self.velocity_run()
        lateral_disabled = run is not None and run.project == VD and run.task not in (VD_HYBRID_TASK, *VD_COURSES, *M3_COURSES)
        if lateral_disabled:
            self.velocity[1].set("0")
        running = self.process is not None and self.process.poll() is None
        selected = self.selected()
        m3 = selected is not None and selected.task in M3_SIM_TASKS
        simulated = m3 and self.simulate_m3.get()
        if simulated:
            proprio = selected.task in M3_SENSOR_TASKS
            if proprio:
                self.m3_feedback.set("传感器估计")
            self.feedback_box.configure(state="disabled" if proprio else "readonly")
            self.feedback_box.pack(side="left")
        else:
            self.feedback_box.pack_forget()
        self.launch_button.configure(text="打开控制模拟" if simulated else "普通回放" if m3 else "打开回放")
        keyboard_only = self.active_simulation if running else simulated
        for widget in self.speed_widgets:
            disabled = keyboard_only or (widget is self.lateral_input and lateral_disabled)
            widget.configure(state="disabled" if disabled else "normal")
        self.reset_button.configure(state="normal" if running else "disabled")

    def read_velocity(self, run):
        x, y, yaw = parse_velocity(value.get() for value in self.velocity)
        if run is not None and run.project == VD:
            if abs(x) > 1.5 or abs(yaw) > 1.5:
                raise ValueError("VD 的前后速度和转向速度需在 −1.5 到 1.5 之间。")
            if run.task in (VD_HYBRID_TASK, *VD_COURSES, *M3_COURSES):
                if abs(y) > 0.32:
                    raise ValueError("VD/M3 的横移速度需在 −0.32 到 0.32 m/s 之间。")
            else:
                y = 0.0
        return x, y, yaw

    def schedule_velocity(self, *_args):
        if self.process is None or self.process.poll() is not None:
            return
        if self.pending_velocity is not None:
            self.window.after_cancel(self.pending_velocity)
        self.pending_velocity = self.window.after(350, self.apply_velocity, False)

    def apply_velocity(self, explicit=True):
        if self.pending_velocity is not None:
            self.window.after_cancel(self.pending_velocity)
            self.pending_velocity = None
        try:
            velocity = self.read_velocity(self.velocity_run())
            if self.process is not None and self.process.poll() is None:
                write_velocity(self.command_file, velocity)
            else:
                self.status.set("速度已设定，打开回放时生效。")
        except ValueError as error:
            if explicit:
                messagebox.showerror("无法应用速度", str(error))
        except OSError as error:
            messagebox.showerror("无法应用速度", str(error))

    def zero_velocity(self):
        for value in self.velocity:
            value.set("0")
        self.apply_velocity()

    def keyboard_control(self, held):
        spawn = next((int(key) for key in ("1","2","3") if key in held),None)
        reset = "space" in held or spawn is not None
        if reset:
            held = set()
        forward = int("w" in held) - int("s" in held)
        lateral = int("a" in held) - int("d" in held)
        turn = int("q" in held) - int("e" in held)
        if self.lateral_input.instate(["disabled"]):
            lateral = 0
        yaw_speed = 0.6 if self.replay_run and self.replay_run.project == VD else 0.3
        speed = 0.3 / max(1, (forward**2 + lateral**2)**0.5)
        for field, value in zip(self.velocity, (forward * speed, lateral * speed, turn * yaw_speed)):
            field.set(f"{value:.6g}")
        self.apply_velocity()
        if reset:
            self.reset_replay(spawn=spawn)

    def watch_keyboard(self, process):
        if process is not self.process or process.poll() is not None:
            return
        try:
            if self.viewer_keys is None:
                from common.replay.replay_keyboard import ViewerKeys
                extra = ("1","2","3") if self.replay_run and self.replay_run.project == VD else ()
                self.viewer_keys = ViewerKeys(process.pid,self.keyboard_control,extra_keys=extra)
            self.viewer_keys.poll()
        except Exception as exc:
            self.status.set(f"仿真窗口快捷键不可用，可使用速度输入框。{exc}")
            return
        self.window.after(20 if self.viewer_keys.window else 120, self.watch_keyboard, process)

    def reset_replay(self, spawn=None):
        if self.process is None or self.process.poll() is not None:
            return
        try:
            if self.replay_run and self.replay_run.project == VD and not self.active_simulation:
                self.zero_velocity()
            write_reset_request(self.command_file,spawn=spawn)
        except OSError as error:
            messagebox.showerror("无法回到出生点", str(error))

    def launch(self):
        if self.process is not None and self.process.poll() is None:
            self.status.set("已有回放在运行，关闭仿真窗口或点击「停止回放」后再打开。")
            return
        if active_playback():
            self.status.set("检测到另一个回放正在运行。关闭那个仿真窗口后再打开回放。")
            return
        run = self.selected()
        if run is None:
            return
        if not run.checkpoints:
            self.status.set("这次训练还没有保存检查点，可以先打开训练曲线。")
            return
        checkpoint = next((p for p in run.checkpoints if p.name == self.model.get()), None)
        if checkpoint is None or not checkpoint.is_file():
            messagebox.showerror("检查点不可用", "请刷新列表并重新选择模型。")
            return
        command_file = None
        try:
            simulation = run.task in M3_SIM_TASKS and self.simulate_m3.get()
            velocity = (0., 0., 0.) if simulation else self.read_velocity(run)
            STATE.mkdir(parents=True, exist_ok=True)
            self.log_path = STATE / f"replay-{datetime.now():%Y%m%d-%H%M%S-%f}.log"
            command_file = self.log_path.with_suffix(".json")
            args, env = replay_command(
                run, checkpoint, velocity, command_file, self.follow_camera.get(),
                simulate_m3=simulation, sensors=self.m3_feedback.get() == "传感器估计",
            )
            write_velocity(command_file, velocity)
            with self.log_path.open("w") as log:
                self.process = subprocess.Popen(args, cwd=run.project, env=env, stdout=log,
                                                stderr=subprocess.STDOUT, start_new_session=True)
        except (OSError, ValueError) as error:
            if command_file is not None:
                command_file.unlink(missing_ok=True)
            messagebox.showerror("无法启动回放", str(error))
            return
        if self.viewer_keys is not None:
            self.viewer_keys.close()
            self.viewer_keys = None
        self.command_file = command_file
        self.replay_run = run
        self.active_simulation = simulation
        self.update_velocity_inputs()
        self.status.set(f"正在打开 {run.task} · {checkpoint.name}。首次加载仿真可能要等几秒。")
        # Standalone GLFW consumes key press/release directly, including focus loss.
        if not simulation:
            self.watch_keyboard(self.process)
        self.window.after(500, self.poll, self.process, command_file)

    def poll(self, process, command_file):
        code = process.poll()
        if code is not None:
            command_file.unlink(missing_ok=True)
            reset_request_path(command_file).unlink(missing_ok=True)
        if process is not self.process:
            return
        if code is not None and self.viewer_keys is not None:
            self.viewer_keys.close()
            self.viewer_keys = None
        if code is None:
            try:
                with self.log_path.open("rb") as log:
                    log.seek(max(0, os.fstat(log.fileno()).st_size - 4096))
                    lines = log.read().decode(errors="replace").splitlines()
                for line in reversed(lines):
                    if line.startswith("[replay] "):
                        self.status.set(line.removeprefix("[replay] "))
                        break
            except OSError:
                pass
            self.window.after(500, self.poll, process, command_file)
        elif code in (0, -signal.SIGTERM):
            self.update_velocity_inputs()
            self.status.set("回放已结束。")
        else:
            self.update_velocity_inputs()
            self.status.set(f"回放退出（代码 {code}），点击「查看回放日志」查看原因。")

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def show_log(self):
        if self.log_path is None or not self.log_path.is_file():
            self.status.set("还没有回放日志。")
            return
        panel = tk.Toplevel(self.window)
        panel.title("回放日志")
        box = tk.Text(panel, width=105, height=22, wrap="word")
        box.pack(fill="both", expand=True)
        with self.log_path.open("rb") as log:
            log.seek(max(0, self.log_path.stat().st_size - 20000))
            box.insert("1.0", log.read().decode(errors="replace"))
        box.see("end")
        box.configure(state="disabled")


if __name__ == "__main__":
    root = tk.Tk()
    ReplayLauncher(root)
    root.mainloop()
