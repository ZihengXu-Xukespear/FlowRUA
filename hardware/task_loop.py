"""Single active RUA task. Inputs select skills, never coordinates or joint targets."""

import asyncio
import math
import re
import threading
import time

from monitor_voice import capture, current_pair
from proposals import LABELS, propose
from tray_targets import locate

STEPS = {
    "recognizing": 1,
    "locating": 2,
    "planning": 3,
    "approach": 4,
    "grasp": 5,
    "lift": 6,
    "verify": 6,
    "succeeded": 6,
}
PICKS = ("PICK_BLUE", "PICK_YELLOW")


class Blocked(RuntimeError):
    """A necessary observation or commissioned skill is unavailable."""


def local_control(text):
    value = re.sub(r"[\s，,。.!！?？]+", "", text.lower())
    if value in {
        "暂停",
        "先暂停",
        "暂停任务",
        "保持",
        "等一下",
        "等等",
        "hold",
        "pause",
    }:
        return "paused"
    if value in {
        "取消",
        "停",
        "停止",
        "停下",
        "取消任务",
        "停止任务",
        "取消当前任务",
        "取消刚才的任务",
        "stop",
        "cancel",
        "cancelthetask",
    }:
        return "cancelled"
    return None


def initial():
    return {
        "id": 0,
        "mode": "real",
        "phase": "idle",
        "label": None,
        "detail": "等待任务",
        "step": 0,
        "motion_sent": False,
        "active": False,
        "metrics": {},
        "text": "",
        "source": "",
        "events": [],
    }


class Tasks:
    def __init__(self, sensors, real=None, sim=None):
        self.sensors = sensors
        self.real = real
        self.sim = sim
        self.guard = threading.RLock()
        self.executor = threading.Lock()
        self.state = initial()
        self.picture = None
        self.generation = 0
        self.previous = "NONE"
        self.closed = False
        self.pending = threading.Event()

    def status(self):
        with self.guard:
            return dict(self.state)

    def frame(self, ident):
        with self.guard:
            return self.picture if self.state["id"] == ident else None

    def _record(self, phase, detail, **data):
        s = self.state
        if s["phase"] != phase or not s["events"]:
            data["events"] = [
                *s["events"][-15:],
                {"phase": phase, "detail": detail, "at": time.time()},
            ]
        s.update(
            phase=phase,
            detail=detail,
            step=STEPS.get(phase, s["step"]),
            active=phase in STEPS and phase != "succeeded",
            **data,
        )

    def interrupt(self, phase="cancelled", detail=None, source=None):
        with self.guard:
            if source and self.state["source"] != source:
                return self.status()
            self.generation += 1
            self.pending.set()
            if phase == "cancelled":
                self.previous = "NONE"
            if self.state["active"] or not source:
                detail = detail or (
                    "任务已暂停，重新下达指令可另起任务"
                    if phase == "paused"
                    else "任务已取消"
                )
                if self.state["motion_sent"]:
                    detail += " · 已取消后续指令，运动停止未确认"
                self._record(phase, detail)
            return self.status()

    def onset(self):
        with self.guard:
            self.interrupt("paused", "检测到新语音，已中断旧任务")
            return self.generation

    def close(self):
        with self.guard:
            self.closed = True
            self.interrupt()

    def submit(self, text, mode, source="text", expected=None):
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= 160:
            raise ValueError("请输入 1 到 160 个字符")
        if mode not in ("real", "sim"):
            raise ValueError("请指定真机或仿真")
        text = text.strip()
        with self.guard:
            if self.closed:
                raise ValueError("工作台已停止")
            if expected is not None and expected != self.generation:
                return self.status()
            control = local_control(text)
            if control:
                return self.interrupt(control)
            if self.state["active"] and self.state["mode"] != mode:
                raise ValueError("请先取消当前任务再切换执行环境")
            if (
                self.state["active"]
                and self.state["text"] == text
                and self.state["mode"] == mode
            ):
                return self.status()
            if self.state["active"] and self.state["motion_sent"]:
                return self.interrupt(
                    "paused", "真机正在执行，已中断，需核对实机状态再下达新任务"
                )
            self.pending.set()
            self.generation += 1
            token = self.generation
            self.pending = stop = threading.Event()
            self.picture = None
            self.state = dict(initial(), id=token, mode=mode, source=source, text=text)
            self._record("recognizing", "正在向 模型服务 提交指令")
            answer = self.status()
            threading.Thread(
                target=self._work,
                args=(token, stop, text, mode, self.previous),
                daemon=True,
            ).start()
            return answer

    def _work(self, token, stop, text, mode, previous):
        def publish(phase, detail, metrics=None, **updates):
            with self.guard:
                if token != self.generation or stop.is_set():
                    return False
                values = {
                    k: round(float(v), 3)
                    for k, v in (metrics or {}).items()
                    if type(v) in (int, float) and math.isfinite(v)
                }
                updates["metrics"] = {**self.state["metrics"], **values}
                self._record(phase, str(detail)[:240], **updates)
                return True

        def frame(data):
            with self.guard:
                if token == self.generation and not stop.is_set() and mode == "sim":
                    self.picture = data

        def dispatch(command):
            # A cancellation and a hardware write are ordered by the same lock.
            with self.guard:
                if token != self.generation or stop.is_set() or mode != "real":
                    raise Blocked("指令已撤销")
                try:
                    command()
                except Exception as exc:
                    self.state["delivery_unknown"] = True
                    raise RuntimeError(
                        "驱动发送状态未知，已阻止后续指令，请核实现场"
                    ) from exc
                self.state["motion_sent"] = True

        try:
            if mode == "real":
                img, desc, _, skew = capture(self.sensors)
            else:
                from PIL import Image

                img = Image.new("RGB", (800, 500), (23, 32, 43))
                desc = (
                    "PiPER simulation with one blue cube and one yellow cube. "
                    "Classify explicit object colors only. No physical camera. "
                    "Return UNKNOWN for spatial references."
                )
                skew = None

            async def infer():
                job = asyncio.create_task(propose(text, previous, img, desc))
                while not job.done():
                    if stop.is_set():
                        job.cancel()
                        return None
                    await asyncio.wait({job}, timeout=0.08)
                return job.result()

            result = asyncio.run(infer())
            if not result or stop.is_set():
                return
            label, seconds = result
            with self.guard:
                if token != self.generation:
                    return
                if label in ("HOLD", "CANCEL", "INSPECT"):
                    self.interrupt("cancelled" if label == "CANCEL" else "paused")
                    return
                if label not in PICKS:
                    raise Blocked(
                        "无法确定可执行目标，目前支持抓蓝块、抓黄块、暂停和取消"
                    )
                if mode == "real" and self.real is not None:
                    request = re.sub(r"[\s，,。.!！?？]+", "", text.lower())
                    color = "蓝" if label == "PICK_BLUE" else "黄"
                    english = "blue" if label == "PICK_BLUE" else "yellow"
                    if not (
                        re.fullmatch(
                            r"(?:等一下)?(?:请|改|现在)?(?:抓起?|夹起?|拿起|抓取|夹取)(?:桌上)?(?:托盘里)?的?"
                            + color
                            + r"色?方?块",
                            request,
                        )
                        or re.fullmatch(
                            r"(?:pickup|grab)(?:the)?" + english + r"(?:cube|block)",
                            request,
                        )
                    ):
                        raise Blocked("真机指令与所选目标不一致，请明确指定蓝块或黄块")
                self.previous = label
                publish(
                    "locating",
                    LABELS[label] + " · 正在重新定位",
                    {"inference_s": seconds},
                    label=label,
                )
            target = None
            if mode == "real":
                # Reacquire after inference. No action uses the old RGB-D coordinates.
                observed = current_pair(self.sensors)
                target = locate(observed.global_frame).get(label)
                if not target:
                    raise Blocked("当前全局画面中未找到目标，任务未下发")
                skew = observed.skew_s
            metrics = (
                {}
                if target is None
                else {"depth_mm": target["xyz_mm"][2], "skew_ms": skew * 1000}
            )
            if not publish("planning", LABELS[label] + " · 正在匹配抓取方案", metrics):
                return
            while not self.executor.acquire(timeout=0.05):
                if stop.is_set():
                    return
            try:
                if stop.is_set():
                    return
                if mode == "sim":
                    run = self.sim
                    if run is None:
                        from task_sim import run
                    outcome = run(label, publish, stop.is_set, frame)
                else:
                    run = self.real
                    if run is None:
                        from task_real import run
                    outcome = run(
                        label, target, self.sensors, publish, stop.is_set, dispatch
                    )
                if stop.is_set():
                    return
                if not isinstance(outcome, dict):
                    raise TypeError("执行器未返回有效反馈")
                success = outcome.get("success") is True
                if success and (
                    self.status()["phase"] != "verify"
                    or (mode == "real" and not self.status()["motion_sent"])
                ):
                    raise RuntimeError("缺少抓取验证反馈")
                publish(
                    "succeeded" if success else "failed",
                    outcome["detail"],
                    outcome.get("metrics"),
                )
            finally:
                self.executor.release()
        except Blocked as exc:
            publish("blocked", str(exc))
        except Exception as exc:  # noqa: BLE001 - report task failures to the operator
            publish("failed", "任务未完成 · " + (str(exc)[:145] or type(exc).__name__))
