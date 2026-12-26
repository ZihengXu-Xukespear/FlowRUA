"""Windows PiPER observation station. No actuator interface in this process."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import math
import queue
import threading
import time

import httpx
import numpy as np
from dual_rgbd import DualRGBD, Pair, compose_pair, pair_targets
from mic_live import Microphone
from PIL import Image
from proposals import LABELS, Ears, Turns, validate_frame
from rgbd_live import RGBD, red_targets

from brain import API_URL, MODEL, api_headers


def check_model(timeout=2.0):
    """Verify the configured model is advertised by the local or remote API."""
    result = httpx.get(API_URL + "/models", headers=api_headers(), trust_env=False, timeout=timeout)
    result.raise_for_status()
    ids = {item.get("id") for item in result.json().get("data", [])}
    if MODEL not in ids:
        raise ValueError(f"Model {MODEL!r} not advertised by the configured endpoint")
    return MODEL


@contextlib.contextmanager
def connection(remote, auto=False):
    # The operator owns any SSH tunnel. The app never starts or stops SSH.
    if remote:
        try:
            check_model()
        except httpx.HTTPError as exc:
            raise RuntimeError("Model endpoint unavailable. Configure FLOWRUA_API_URL or start your SSH tunnel.") from exc
    yield


class Latest:
    def __init__(self):
        self.value = None
        self.failure = None
        self.ready = threading.Event()

    def capture(self, stop, serial, wrist_serial=None, wrist_ir2=False):
        try:
            if wrist_serial is not None:
                with DualRGBD(serial, wrist_serial, wrist_ir2=wrist_ir2) as cameras:
                    while not stop.is_set():
                        self.value = cameras.read()
                        self.ready.set()
                return
            with RGBD(serial) as camera:
                previous = None
                warm = 0
                while not stop.is_set():
                    frame = camera.read()
                    stamp = (frame.color_timestamp_ms, frame.depth_timestamp_ms)
                    if previous and (
                        stamp[0] <= previous[0] or stamp[1] <= previous[1]
                    ):
                        continue
                    previous = stamp
                    warm += 1
                    if warm < 12:
                        continue
                    self.value = frame
                    self.ready.set()
        except Exception as exc:  # noqa: BLE001 - preserve camera failure for the observer
            self.failure = exc
            self.ready.set()

    def get(self):
        if self.failure:
            raise RuntimeError(f"D435 断流或未连接。{self.failure}")
        f = self.value
        if f is None or not 0 <= time.monotonic() - f.monotonic <= 0.5:
            raise RuntimeError("D435 画面过期，所有计划已失效")
        return f


def observation(frame, targets):
    good = validate_frame(frame, time.monotonic())
    measured = (
        "; ".join(f"pixel {t.pixel} at {t.xyz[2]:.3f} m" for t in targets[:4]) or "none"
    )
    context = (
        f"D435 RGB-D. Valid depth {good:.0%}. Red color candidates, not verified objects: "
        f"{measured}. No base calibration. Interpret intent only."
    )
    return Image.fromarray(frame.rgb), context


def observation_pair(pair, targets):
    # Only shared-clock pairs may enter a remote proposal.
    pair.validate(require_shared_clock=True)
    return compose_pair(pair, targets)


async def monitor(args, events, stop):
    def post(kind, **data):
        events.put(dict(kind=kind, **data))

    turns = Turns()
    latest = Latest()
    camera = None
    ears = None
    try:
        if not args.mic_only:
            post("status", text="正在检查 D435 彩色与深度流…")
            camera = threading.Thread(
                target=latest.capture,
                args=(
                    stop,
                    args.global_serial or args.serial,
                    args.wrist_serial,
                    args.wrist_ir2,
                ),
                daemon=True,
            )
            camera.start()
            if not await asyncio.to_thread(latest.ready.wait, 9):
                raise RuntimeError("等待 D435 首帧超时")
            latest.get()
        if stop.is_set():
            return
        if not args.camera_only:
            post("status", text="正在加载本机语音识别…")
            ears = await asyncio.to_thread(
                Ears, threshold=args.threshold, language=args.language
            )
        if stop.is_set():
            return
        with Microphone(args.mic) if ears else contextlib.nullcontext() as mic:
            status = (
                "仅显示 D435，相机坐标未转换为基座坐标"
                if not ears
                else "正在聆听 · " + ("模型服务 只读意图" if args.remote else "仅本机识别")
            )
            post("status", text=status)
            next_frame = 0
            next_level = 0
            quiet = 0
            while not stop.is_set():
                if ears:
                    block = await asyncio.to_thread(mic.read, 0.8)
                    changes = ears.feed(block)
                else:
                    await asyncio.sleep(0.02)
                    changes = []
                frame = latest.get() if camera else None
                now = time.monotonic()
                if frame and now >= next_frame:
                    if isinstance(frame, Pair):
                        targets = await asyncio.to_thread(pair_targets, frame)
                        post("pair", pair=frame, targets=targets)
                    else:
                        targets = await asyncio.to_thread(red_targets, frame)
                        post("frame", frame=frame, targets=targets)
                    next_frame = now + 0.125
                if ears and now >= next_level:
                    rms = float(np.sqrt(np.mean(block.astype(float) ** 2)))
                    post("level", db=20 * math.log10(max(rms, 1) / 32768))
                    if rms <= 1.5:
                        quiet += 1
                        if quiet == 15:
                            post(
                                "status",
                                text="麦克风接近静音，请检查键盘静音键或 Windows 输入设置",
                            )
                    else:
                        if quiet >= 15:
                            post("status", text=status)
                        quiet = 0
                    next_level = now + 0.10
                for event in changes:
                    if event["type"] == "onset":
                        turns.onset(event["id"])
                        post(
                            "model",
                            text="新语音已到，旧提议已撤销"
                            if args.remote
                            else "本地模式",
                        )
                        post("status", text=status)
                    if event["id"] != turns.current:
                        continue
                    post("asr", **event)
                    if event["type"] == "final" and args.remote and not stop.is_set():
                        fresh = latest.get()
                        try:
                            if isinstance(fresh, Pair):
                                hits = await asyncio.to_thread(pair_targets, fresh)
                                img, description = await asyncio.to_thread(
                                    observation_pair, fresh, hits
                                )
                            else:
                                hits = await asyncio.to_thread(red_targets, fresh)
                                img, description = observation(fresh, hits)
                            if turns.submit(event, img, description):
                                post("model", text="定稿已送至 模型服务，等待回复…")
                        except ValueError as exc:
                            post("error", text=str(exc))
                            post("model", text="输入无效，未发送")
                try:
                    reply = turns.poll()
                    if reply:
                        current = latest.get()
                        if isinstance(current, Pair):
                            current.validate(require_shared_clock=True)
                        else:
                            validate_frame(current, time.monotonic())
                        label, seconds = reply
                        post(
                            "model",
                            text=f"{label} · {LABELS[label]} · {seconds:.2f} 秒",
                        )
                except (
                    ValueError,
                    TimeoutError,
                    RuntimeError,
                    httpx.HTTPError,
                    OSError,
                ) as exc:
                    turns.invalidate()
                    post("model", text="提议无效")
                    post("error", text="本轮已丢弃。" + str(exc))
    finally:
        turns.invalidate()
        if ears:
            ears.close()


def worker(args, events, stop):
    try:
        asyncio.run(monitor(args, events, stop))
    except Exception as exc:  # noqa: BLE001 - fail closed and keep the message visible on the panel
        events.put({"kind": "model", "text": "输入已停止，计划已作废"})
        events.put({"kind": "error", "text": str(exc)})
        events.put({"kind": "level", "db": -100})
    finally:
        # Stop the camera thread even when an exception leaves the UI up.
        if not stop.is_set():
            stop.set()


def launch(args):
    from panel import Panel

    stop = threading.Event()
    window_closed = threading.Event()
    events = queue.SimpleQueue()
    with connection(args.remote, args.connect):
        display = Panel(args.remote, {"zh": "中文", "en": "英文"}[args.language])
        thread = threading.Thread(target=worker, args=(args, events, stop), daemon=True)
        thread.start()
        try:
            display.run(events, window_closed)
        finally:
            stop.set()
            thread.join(timeout=7)


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=["zh", "en"], default="zh")
    parser.add_argument("--serial")
    parser.add_argument("--global-serial", help="Fixed external D435 serial")
    parser.add_argument("--wrist-serial", help="Wrist D435 serial")
    parser.add_argument(
        "--wrist-ir2",
        action="store_true",
        help="Use aligned wrist IR2 instead of the default RGB",
    )
    parser.add_argument("--mic", type=int)
    parser.add_argument("--threshold", type=float, default=0.009)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--mic-only", action="store_true")
    modes.add_argument("--camera-only", action="store_true")
    modes.add_argument(
        "--remote",
        action="store_true",
        help="Send final text, RGB frame and depth summary via the configured model endpoint.",
    )
    parser.add_argument(
        "--connect",
        action="store_true",
        help="Check the configured model endpoint",
    )
    args = parser.parse_args(argv)
    if args.connect and not args.remote:
        parser.error("--connect requires --remote")
    if bool(args.global_serial) != bool(args.wrist_serial):
        parser.error("Both --global-serial and --wrist-serial are required")
    if args.wrist_ir2 and not args.wrist_serial:
        parser.error("--wrist-ir2 requires dual-camera serials")
    if args.global_serial and (
        args.serial or args.mic_only or args.global_serial == args.wrist_serial
    ):
        parser.error(
            "Dual cameras require distinct serials and cannot be combined with --serial or --mic-only"
        )
    if not 0.0001 <= args.threshold <= 0.5:
        parser.error("Invalid RMS threshold")
    return args


if __name__ == "__main__":
    launch(options())
