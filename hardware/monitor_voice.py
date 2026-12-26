"""Local streaming ASR and dispatch to the shared task lifecycle."""

import asyncio
import threading
import time

import numpy as np

from dual_rgbd import pair_frames, pair_targets
from fixed_points import map_observation
from mic_live import Microphone
from proposals import LABELS, Ears, Turns, propose
from station import observation_pair, check_model
from tray_targets import locate


def current_pair(sensors):
    a, b = sensors
    samples = [s.last for s in sensors]
    if any(x is None for x in samples):
        raise ValueError("等待两台相机出图")
    frames = [x[0] for x in samples]
    return pair_frames(*frames, a.serial, b.serial, time.monotonic()).validate(
        require_shared_clock=True
    )


def capture(sensors):
    pair = current_pair(sensors)
    targets = locate(pair.global_frame)
    image, description = observation_pair(pair, pair_targets(pair))
    description += (
        " Global RGB block candidates in 640x480 pixels (x right, y down), camera optical XYZ in mm: "
        + str(targets)
        + "."
    )
    from monitor import read_can_report

    state = read_can_report()
    if state and state.get("live") and state.get("complete"):
        description += (
            " Measured PiPER arm: "
            + str(
                {
                    k: state[k]
                    for k in (
                        "joint_deg",
                        "enabled_count",
                        "gripper_mm",
                        "control_mode",
                        "arm_status",
                        "teach_status",
                    )
                }
            )
            + ". No motor execution. Classify only."
        )
    solution = getattr(sensors[0], "fixed_solution", None)
    if solution:
        targets = {
            label: map_observation(t, solution, pair.global_frame.serial)
            for label, t in targets.items()
        }
    return image, description, targets, pair.skew_s


def feedback(label, seconds, targets):
    result = f"{LABELS[label]}  ·  {label}  /  {seconds:.2f} s"
    if label in ("PICK_BLUE", "PICK_YELLOW"):
        if label not in targets:
            return result + " · 未定位", None
        result += f" · 全局 Z {targets[label]['xyz_mm'][2] / 10:.1f} cm"
    if label in targets and "base_surface_mm" in targets[label]:
        result += " · 基座表面点 " + str(targets[label]["base_surface_mm"]) + " mm"
    return result, targets.get(label)


class Speech:
    def __init__(self, sensors, tasks=None):
        self.sensors = sensors
        self.tasks = tasks
        self.mode = None
        self.guard = threading.Lock()
        self.stop = threading.Event()
        self.thread = None
        self.lease = 0
        self.revision = 0
        self.previous = "NONE"
        self.state = {
            "running": False,
            "message": "点击开始语音，用中文说出指令",
            "text": "",
            "result": "",
            "level": 0,
        }

    def status(self):
        with self.guard:
            return self.state.copy()

    def update(self, **fields):
        with self.guard:
            self.state.update(fields)

    def preview(self, text):
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 160:
            raise ValueError("指令应为 1 到 160 个字符")
        with self.guard:
            if self.state["running"]:
                raise ValueError("正在收音，请直接说话或先关闭语音")
            self.revision += 1
            revision = self.revision
            previous = self.previous
            self.state.update(
                message="双摄指令测试 · 正在推理…", text=text, result="", target=None
            )
        try:
            image, desc, targets, skew = capture(self.sensors)
            label, elapsed = asyncio.run(propose(text, previous, image, desc))
            current_pair(self.sensors)
            result, target = feedback(label, elapsed, targets)
        except Exception as exc:
            with self.guard:
                if revision == self.revision:
                    self.state.update(
                        message="本次测试未完成 · "
                        + (str(exc)[:80] or type(exc).__name__),
                        result="",
                        target=None,
                    )
            raise
        with self.guard:
            if revision != self.revision:
                return {"discarded": True}
            self.previous = label
            self.state.update(
                message="目标识别完成 · 未发送机械臂动作", result=result, target=target
            )
            return {
                "label": label,
                "motion_sent": False,
                "elapsed": round(elapsed, 3),
                "targets": targets,
                "pair_skew_ms": round(1000 * skew, 1),
            }

    def command(self, action, mode=None):
        with self.guard:
            if action in {"start", "stop"}:
                self.revision += 1
                self.state["target"] = None
                self.previous = "NONE"
            if action == "stop":
                self.stop.set()
                if self.tasks is not None and self.mode is not None:
                    self.tasks.interrupt(source="voice")
                self.state.update(message="语音已关闭", text="", result="", level=0)
            elif action == "start" and not (self.thread and self.thread.is_alive()):
                self.mode = mode
                self.stop.clear()
                self.lease = time.monotonic() + 4
                self.state.update(
                    running=True,
                    mode=mode,
                    message="正在加载中文识别…",
                    text="",
                    result="",
                    level=0,
                )
                self.thread = threading.Thread(target=self.run, daemon=True)
                self.thread.start()
            elif action == "keep":
                self.lease = time.monotonic() + 4

    def alive(self):
        return not self.stop.is_set() and time.monotonic() < self.lease

    def run(self):
        try:
            asyncio.run(self.listen())
        except Exception as exc:  # noqa: BLE001 - give the operator a recoverable error
            self.update(message="语音暂不可用 · " + str(exc)[:95], result="")
        finally:
            if self.tasks is not None and self.mode is not None:
                self.tasks.interrupt(source="voice")
            self.update(running=False, level=0)

    async def listen(self):
        await asyncio.to_thread(check_model)
        ears = await asyncio.to_thread(Ears, language="zh")
        turns = Turns()
        generation = None
        routed = self.tasks is not None and self.mode in ("real", "sim")
        try:
            if not self.alive():
                return
            with Microphone() as mic:
                self.update(message="正在聆听中文 · 模型服务 在线")
                while self.alive():
                    chunk = await asyncio.to_thread(mic.read, 0.8)
                    level = float(np.sqrt(np.mean((chunk.astype(float) / 32768) ** 2)))
                    self.update(level=round(min(100, 1000 * level)))
                    for event in ears.feed(chunk):
                        if not self.alive():
                            break
                        if event["type"] == "onset":
                            turns.onset(event["id"])
                            if routed:
                                generation = self.tasks.onset()
                            self.update(
                                message="正在识别新指令…",
                                text="",
                                result="",
                                target=None,
                            )
                        if event["id"] != turns.current:
                            continue
                        self.update(text=event["text"])
                        if event["type"] == "final":
                            if routed:
                                if generation is not None and self.alive():
                                    try:
                                        task = self.tasks.submit(
                                            event["text"],
                                            self.mode,
                                            source="voice",
                                            expected=generation,
                                        )
                                        self.update(
                                            message="正在聆听中文 · 模型服务 在线",
                                            result="语音任务已提交"
                                            if task["source"] == "voice"
                                            else "",
                                        )
                                    except ValueError as exc:
                                        self.update(message="未提交 · " + str(exc))
                                generation = None
                                continue
                            try:
                                img, desc, targets, _ = await asyncio.to_thread(
                                    capture, self.sensors
                                )
                                if self.alive() and turns.submit(event, img, desc):
                                    self.update(message="双视角已送至 模型服务，正在推理…")
                            except ValueError as exc:
                                self.update(message="未提交 · " + str(exc))
                    try:
                        response = turns.poll()
                        if response and self.alive():
                            current_pair(self.sensors)
                            label, seconds = response
                            result, target = feedback(label, seconds, targets)
                            self.update(
                                message="正在聆听中文 · 模型服务 在线",
                                result=result,
                                target=target,
                            )
                    except Exception as exc:  # noqa: BLE001 - stale camera or inference result
                        turns.invalidate()
                        self.update(message="本轮已丢弃 · " + str(exc)[:75], result="")
        finally:
            turns.invalidate()
            ears.close()
            self.update(message="语音已关闭", text="", result="", target=None, level=0)
