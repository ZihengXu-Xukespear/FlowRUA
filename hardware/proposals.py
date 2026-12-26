"""model service proposal-only inference: no robot or desktop executor."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import numpy as np
from PIL import ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "films"))
sys.path.insert(0, str(ROOT / "manip"))
sys.path.insert(0, str(ROOT / "vendor"))
from brain import Brain
from ears import Ears
from pyrualean.skydive.reflex import SteeringChannel
from pyrualean.skydive.safety import ReleaseGate

RULES = (
    "You are an intent classifier for a PiPER single arm in observation mode. "
    "Do not interact with a desktop. Return ONE label only, in uppercase English. "
    "Read the user's English or Mandarin utterance. Select a proposed intent; never issue code or motor commands. "
    "BLUE, YELLOW, GREEN mean deliver the red block to the named colored pad. "
    "PICK_BLUE means pick up a blue block. PICK_YELLOW means pick up a yellow block. A block color is not a destination. "
    "For a spatial pick request infer the block color from the current GLOBAL image. Near/front means nearer the observer, far/back means farther. Use the global RGB-D positions. If there is no matching block return UNKNOWN. "
    "PICK means pick up a red block. INSPECT means pause for an inspection. STACK means stack red on white. "
    "SWAP means exchange the red and white blocks. PRESS means push the green button. "
    "HOLD means pause. CANCEL means stop or cancel. UNKNOWN for unrelated, incomplete, conflicting or ambiguous requests. "
    "A pause with an explicit purpose of checking, examining or inspecting an object "
    "is INSPECT, including in Chinese (检查、查看、查验). Use HOLD for simply waiting "
    "or staying still without an inspection. Canceling the task is CANCEL. "
    "For impossible simultaneous destinations of a single object, choose UNKNOWN. "
    "A correction that explicitly supersedes a destination is not a conflict. "
    "An explicit new destination replaces the previous one. Do not repeat the previous label. "
    "Output a single word like BLUE. No explanation or punctuation."
)
LABELS = {
    "BLUE": "移至蓝垫",
    "YELLOW": "移至黄垫",
    "GREEN": "移至绿垫",
    "PICK_BLUE": "夹取蓝块",
    "PICK_YELLOW": "夹取黄块",
    "PICK": "夹取红块",
    "STACK": "叠放",
    "SWAP": "交换方块",
    "PRESS": "按下绿键",
    "INSPECT": "暂停检查",
    "HOLD": "保持",
    "CANCEL": "取消",
    "UNKNOWN": "无法确认意图",
}
MAX_CAMERA_AGE = 0.50
MAX_TURN = 6.0


class PreviewBrain(Brain):
    instructions = RULES
    client = "PiPER-Observation"
    state_heading = "\nObservation: "


def parse_label(raw):
    s = raw.strip().upper()
    if s not in LABELS:
        raise ValueError("模型回复不在允许的意图列表中")
    return s


def validate_frame(frame, now):
    if frame is None or not 0 <= now - frame.monotonic <= MAX_CAMERA_AGE:
        raise ValueError("没有新鲜的 D435 画面")
    if min(frame.rgb.shape[:2]) < 2 or frame.rgb.shape[:2] != frame.depth_m.shape:
        raise ValueError("RGB 与深度尺寸不匹配")
    if (
        not np.isfinite([frame.color_timestamp_ms, frame.depth_timestamp_ms]).all()
        or abs(frame.color_timestamp_ms - frame.depth_timestamp_ms) > 80
    ):
        raise ValueError("彩色和深度时间戳不一致")
    valid = np.isfinite(frame.depth_m) & (frame.depth_m > 0)
    if valid.mean() < 0.05:
        raise ValueError("深度有效比例过低")
    return float(valid.mean())


async def propose(text, previous, image, description):
    if not 1 <= len(text.strip()) <= 160:
        raise ValueError("语音指令为空或过长")
    image = ImageOps.pad(image.convert("RGB"), (800, 500), color=(12, 18, 25))
    start = time.monotonic()
    async with asyncio.timeout(MAX_TURN):
        async with PreviewBrain() as session:
            reply = await session.ask(
                text,
                f"{description} Previous intent for context only: {previous}.",
                image,
            )
    label = parse_label(reply["raw"])
    return label, time.monotonic() - start


class Turns:
    """Discard all recognizer and network results from superseded speech."""

    def __init__(self):
        self.current = 0
        self.channel = SteeringChannel(ReleaseGate())
        self.previous = "NONE"
        self.job = None
        self.accepted = False
        self.pending = None

    def onset(self, ident):
        if ident <= self.current:
            return
        self.current = ident
        self.accepted = False
        self.invalidate()
        self.channel.drain()
        self.pending = self.channel.push_steering("speech onset")

    def invalidate(self):
        if self.job is not None:
            self.job.cancel()
            self.job = None

    def submit(self, event, image, description):
        if (
            event["type"] != "final"
            or event["id"] != self.current
            or self.accepted
            or self.pending is None
            or not event["text"].strip()
        ):
            return False
        self.accepted = True
        self.channel.drain()
        self.pending = None
        self.job = asyncio.create_task(
            propose(event["text"], self.previous, image, description)
        )
        return True

    def poll(self):
        if self.job is None or not self.job.done():
            return None
        job, self.job = self.job, None
        label, latency = job.result()
        if self.channel.preempt_flag.is_set():
            return None
        self.previous = label
        return label, latency


__all__ = [
    "LABELS",
    "ROOT",
    "Ears",
    "PreviewBrain",
    "Turns",
    "parse_label",
    "propose",
    "validate_frame",
]
