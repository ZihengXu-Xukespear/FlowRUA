"""只读联调显示面板。画面及文字由调用方通过事件队列提供。"""

from __future__ import annotations

import math
import time
import tkinter as tk
from functools import lru_cache
import os
from pathlib import Path
from queue import Empty
from threading import Event

import numpy as np
from dual_rgbd import MAX_AGE_S, compose_pair, tile_pixel
from PIL import Image, ImageDraw, ImageFont, ImageTk

W, H = 1120, 744
VIDEO = (24, 150, 704, 660)
BG = "#0b1420"
CARD = "#142234"
LINE = "#30435a"
TEXT = "#e6f1fc"
DIM = "#9bb2c9"
CYAN = "#50e0ce"
AMBER = "#ffbd69"
RED = "#ff807d"


@lru_cache(maxsize=40)
def font(size, bold=False):
    names = ("msyhbd.ttc", "msyh.ttc") if bold else ("msyh.ttc", "msyhbd.ttc")
    for name in names:
        try:
            return ImageFont.truetype(str((Path(os.getenv("WINDIR", "C:/Windows")) / "Fonts") / name), size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def label(draw, xy, value, size=15, color=TEXT, bold=False):
    draw.text(xy, str(value), font=font(size, bold), fill=color)


def lines(draw, value, width, size=15, limit=3):
    """Wrap both Chinese and English without splitting a glyph."""
    f = font(size)
    result, row = [], ""
    for char in str(value).replace("\r", ""):
        if char == "\n" or (row and draw.textlength(row + char, font=f) > width):
            result.append(row)
            row = "" if char == "\n" else char
        else:
            row += char
    if row or not result:
        result.append(row)
    if len(result) > limit:
        result = result[:limit]
        result[-1] = result[-1][:-1] + "…"
    return result


def paragraph(draw, xy, value, width, size=15, limit=3, color=TEXT):
    x, y = xy
    for row in lines(draw, value, width, size, limit):
        label(draw, (x, y), row, size, color)
        y += size + 6


class Panel:
    """在主线程构造并调用 run。坐标始终位于相机光学坐标系。"""

    def __init__(self, remote: bool, language: str):
        self.remote, self.language = remote, language
        self.frame = None
        self.pair = None
        self.pair_targets = None
        self.selected_role = "global"
        self.targets = []
        self.selected = None
        self.db = None
        self.asr_type, self.asr_text = "", "等待语音输入"
        self.model_text = "尚无计划"
        self.status, self.error = "等待设备", ""
        self.root = self.canvas = self.photo = self.stop = None
        self.events = None
        self.scale = 1.0
        self.offset = (0, 0)
        self._dirty = True
        self._stale = True
        self._selection_text = ""
        self._timer = None

    def accept(self, event):
        kind = event.get("kind")
        if kind == "frame":
            self.frame = event.get("frame")
            self.pair = self.pair_targets = None
            self.targets = list(event.get("targets") or [])
        elif kind == "pair":
            self.pair = event["pair"]
            self.pair_targets = event["targets"]
            self.frame = self.pair.global_frame
            self.targets = list(self.pair_targets[0])
        elif kind == "level":
            try:
                db = float(event["db"])
                self.db = db if math.isfinite(db) else None
            except (ValueError, TypeError, KeyError):
                self.db = None
        elif kind == "asr":
            self.asr_type = event.get("type", "")
            self.asr_text = str(event.get("text") or "正在聆听…")
        elif kind == "model":
            self.model_text = str(event.get("text", ""))
        elif kind == "status":
            self.status = str(event.get("text", ""))
            self.error = ""
        elif kind == "error":
            self.error = str(event.get("text", ""))
        self._dirty = True

    def stale(self, now=None):
        now = time.monotonic() if now is None else now
        stamp = (
            self.pair.monotonic
            if self.pair is not None
            else (self.frame.monotonic if self.frame is not None else None)
        )
        max_age = MAX_AGE_S if self.pair is not None else 0.6
        return stamp is None or not 0 <= now - stamp <= max_age

    def point(self, u, v, now=None, role="global"):
        if self.stale(now):
            self.selected = None
            self._selection_text = ""
            return None
        frame = (
            self.pair.wrist_frame
            if self.pair is not None and role == "wrist"
            else self.frame
        )
        h, w = frame.rgb.shape[:2]
        if not (0 <= u < w and 0 <= v < h):
            return None
        xyz = frame.point(int(u), int(v))
        if xyz is None or not np.isfinite(xyz).all():
            self.selected = None
            self._selection_text = "该像素深度无效"
            self._dirty = True
            return None
        self.selected = (int(u), int(v))
        self.selected_role = role
        self._selection_text = ""
        self._dirty = True
        return xyz

    def selection(self):
        if self.stale() or self.selected is None:
            return ""
        u, v = self.selected
        frame = (
            self.pair.wrist_frame
            if self.pair is not None and self.selected_role == "wrist"
            else self.frame
        )
        xyz = frame.point(u, v)
        if xyz is None or not np.isfinite(xyz).all():
            self.selected = None
            self._selection_text = "该像素深度无效"
            return ""
        x, y, z = np.asarray(xyz) * 1000
        return f"[{x / 1000:.6f}, {y / 1000:.6f}, {z / 1000:.6f}]"

    def render(self, now=None):
        """生成离屏图像，也可用于合成数据检查。"""
        stale = self.stale(now)
        if stale:
            self.selected = None
            self._selection_text = ""
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, W, 83), fill=CARD)
        d.rectangle((0, 0, 5, 83), fill=CYAN)
        label(d, (24, 10), "PiPER  /  设备联调", 24, TEXT, True)
        label(d, (25, 49), f"只读感知面板  ·  语音 {self.language}", 14, DIM)
        d.rounded_rectangle((738, 17, 1094, 65), radius=9, fill="#38252b", outline=RED)
        label(d, (753, 28), "禁止真机运动  ·  未初始化 CAN", 17, RED, True)
        d.rounded_rectangle((24, 94, 1096, 132), radius=7, fill="#273247")
        notice = (
            "远程模式  ·  定稿文字、单帧画面和深度摘要将发送至 模型服务"
            if self.remote
            else "本地模式  ·  语音与画面保留在本机"
        )
        label(d, (38, 102), notice, 15, AMBER if self.remote else CYAN)
        label(
            d,
            (24, 132),
            (
                f"全局 RGB-D  /  腕部 {self.pair.wrist_modality}"
                if self.pair
                else "RGB-D  /  对齐彩色画面"
            ),
            13,
            DIM,
        )
        d.rounded_rectangle(
            (22, 148, 706, 662), radius=5, fill="#101c2a", outline=LINE, width=2
        )
        if self.pair is not None and not stale:
            try:
                composite, _ = compose_pair(self.pair, self.pair_targets, now=now)
                im.paste(
                    composite.resize((680, 510), Image.Resampling.BILINEAR), VIDEO[:2]
                )
                if self.selected:
                    from dual_rgbd import TILES

                    role_index = 0 if self.selected_role == "global" else 1
                    f = (self.pair.global_frame, self.pair.wrist_frame)[role_index]
                    left, top, right, bottom = TILES[role_index]
                    u, v = self.selected
                    x = 24 + (left + u / f.rgb.shape[1] * (right - left)) * 680 / 800
                    y = 150 + (top + v / f.rgb.shape[0] * (bottom - top)) * 510 / 600
                    d.ellipse((x - 8, y - 8, x + 8, y + 8), outline=AMBER, width=2)
            except ValueError:
                stale = True
        elif self.frame is not None and self.pair is None:
            rgb = np.asarray(self.frame.rgb)
            if rgb.ndim == 3 and rgb.shape[2] == 3:
                image = Image.fromarray(rgb.astype("uint8")).resize(
                    (680, 510), Image.Resampling.BILINEAR
                )
                if stale:
                    image = Image.blend(image, Image.new("RGB", image.size, BG), 0.65)
                im.paste(image, VIDEO[:2])
            if not stale:
                h, w = rgb.shape[:2]
                for target in self.targets:
                    u, v = target.pixel
                    x, y = 24 + u * 680 / w, 150 + v * 510 / h
                    d.ellipse((x - 13, y - 13, x + 13, y + 13), outline=CYAN, width=3)
                    d.line((x - 6, y, x + 6, y), fill=CYAN, width=2)
                    d.line((x, y - 6, x, y + 6), fill=CYAN, width=2)
                if self.selected:
                    u, v = self.selected
                    x, y = 24 + u * 680 / w, 150 + v * 510 / h
                    d.line((x - 15, y, x + 15, y), fill=AMBER, width=2)
                    d.line((x, y - 15, x, y + 15), fill=AMBER, width=2)
                    d.ellipse((x - 9, y - 9, x + 9, y + 9), outline=AMBER, width=2)
        if stale:
            d.rounded_rectangle(
                (202, 375, 526, 427), radius=8, fill=CARD, outline=AMBER
            )
            label(d, (220, 389), "画面未连接或已过期", 18, AMBER, True)
        else:
            d.rounded_rectangle((37, 162, 184, 191), radius=6, fill=BG)
            label(d, (47, 166), f"候选 {len(self.targets)} 个", 14, CYAN)
        d.rounded_rectangle((722, 148, 1096, 237), radius=9, fill=CARD, outline=LINE)
        label(d, (738, 155), "麦克风  /  输入电平", 16, TEXT, True)
        level = "等待输入" if self.db is None else f"{self.db:.1f} dBFS"
        label(d, (938, 158), level, 13, DIM)
        d.rounded_rectangle((738, 200, 1080, 212), radius=5, fill=BG)
        if self.db is not None:
            frac = min(1.0, max(0.0, (self.db + 60) / 60))
            if frac:
                d.rounded_rectangle(
                    (738, 200, 738 + 342 * frac, 212),
                    radius=5,
                    fill=RED if self.db > -2 else CYAN,
                )
        d.rounded_rectangle((722, 247, 1096, 375), radius=9, fill=CARD, outline=LINE)
        state = {"onset": "聆听中", "partial": "识别中", "final": "已定稿"}.get(
            self.asr_type, "待命"
        )
        label(d, (738, 254), f"实时语音  /  {state}", 16, CYAN, True)
        paragraph(d, (738, 286), self.asr_text, 342, 16, 3)
        d.rounded_rectangle((722, 385, 1096, 500), radius=9, fill=CARD, outline=LINE)
        label(d, (738, 392), "模型计划  /  只读", 16, TEXT, True)
        paragraph(d, (738, 424), self.model_text, 342, 15, 3, DIM)
        d.rounded_rectangle((722, 510, 1096, 662), radius=9, fill=CARD, outline=LINE)
        label(d, (738, 517), "像素定位  /  相机坐标", 16, TEXT, True)
        selection = ""
        if self.selected and not stale:
            u, v = self.selected
            selected_frame = (
                self.pair.wrist_frame
                if self.pair is not None and self.selected_role == "wrist"
                else self.frame
            )
            xyz = selected_frame.point(u, v)
            if xyz is None or not np.isfinite(xyz).all():
                self.selected = None
                self._selection_text = "该像素深度无效"
            else:
                x, y, z = np.asarray(xyz) * 1000
                role = (
                    ("腕部 " if self.selected_role == "wrist" else "全局 ")
                    if self.pair
                    else ""
                )
                selection = (
                    f"{role}像素 ({u}, {v})\nX {x:.1f}   Y {y:.1f}   Z {z:.1f} mm"
                )
        paragraph(
            d,
            (738, 547),
            selection or self._selection_text or "点击画面读取深度",
            342,
            14,
            2,
            DIM,
        )
        d.rounded_rectangle(
            (738, 611, 890, 647),
            radius=6,
            fill="#20554f" if selection else BG,
            outline=CYAN if selection else LINE,
        )
        label(d, (758, 617), "复制坐标（米）", 15, CYAN if selection else DIM)
        d.rounded_rectangle((24, 676, 1096, 727), radius=8, fill=CARD, outline=LINE)
        label(d, (39, 686), "状态", 15, DIM, True)
        paragraph(
            d,
            (94, 684),
            self.error or self.status,
            842,
            15,
            2,
            RED if self.error else TEXT,
        )
        d.rounded_rectangle((988, 685, 1080, 717), radius=6, fill=BG, outline=LINE)
        label(d, (1004, 689), "退出 ESC", 14, DIM)
        return im

    def _resize(self, event):
        self.scale = min(event.width / W, event.height / H)
        self.offset = (
            (event.width - W * self.scale) / 2,
            (event.height - H * self.scale) / 2,
        )
        self._dirty = True

    def _click(self, event):
        if not self.scale:
            return
        x = (event.x - self.offset[0]) / self.scale
        y = (event.y - self.offset[1]) / self.scale
        if VIDEO[0] <= x < VIDEO[2] and VIDEO[1] <= y < VIDEO[3]:
            if not self.stale():
                if self.pair is not None:
                    hit = tile_pixel(
                        self.pair, (x - 24) * 800 / 680, (y - 150) * 600 / 510
                    )
                    if hit:
                        role, u, v = hit
                        self.point(u, v, role=role)
                else:
                    h, w = self.frame.rgb.shape[:2]
                    self.point(int((x - 24) * w / 680), int((y - 150) * h / 510))
        elif 738 <= x <= 890 and 611 <= y <= 647:
            value = self.selection()
            if value:
                self.root.clipboard_clear()
                self.root.clipboard_append(value)
                self.status = "已复制相机坐标（米），可粘贴至标定表 camera_xyz"
                self._dirty = True
        elif 988 <= x <= 1080 and 685 <= y <= 717:
            self._close()

    def _close(self, _event=None):
        self.stop.set()
        self.root.destroy()

    def _pump(self):
        for _ in range(512):
            try:
                self.accept(self.events.get_nowait())
            except Empty:
                break
        stale = self.stale()
        if stale != self._stale:
            self._stale = stale
            self._dirty = True
        if self._dirty:
            image = self.render()
            size = (max(1, round(W * self.scale)), max(1, round(H * self.scale)))
            image = image.resize(size, Image.Resampling.BILINEAR)
            self.photo = ImageTk.PhotoImage(image, master=self.root)
            self.canvas.delete("all")
            self.canvas.create_image(*self.offset, anchor="nw", image=self.photo)
            self._dirty = False
        if self.stop.is_set():
            self.root.destroy()
        else:
            self._timer = self.root.after(60, self._pump)

    def run(self, events, stop: Event):
        self.events, self.stop = events, stop
        self.root = tk.Tk()
        self.root.title("PiPER 只读联调")
        self.root.configure(bg=BG)
        self.root.geometry("1120x744")
        self.root.minsize(800, 532)
        self.canvas = tk.Canvas(self.root, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._resize)
        self.canvas.bind("<Button-1>", self._click)
        self.root.bind("<Escape>", self._close)
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.after(0, self._pump)
        self.root.mainloop()


def _demo(path):
    """合成画面离屏检查，不启动设备或窗口。"""
    from types import SimpleNamespace

    rgb = np.zeros((480, 640, 3), np.uint8)
    rgb[:] = (32, 48, 65)
    rgb[160:245, 220:305] = (208, 51, 44)
    frame = SimpleNamespace(
        rgb=rgb,
        monotonic=time.monotonic(),
        point=lambda u, v: np.array([0.12, -0.03, 0.65]),
    )
    p = Panel(True, "英文")
    for event in (
        {
            "kind": "frame",
            "frame": frame,
            "targets": [SimpleNamespace(pixel=(262, 202))],
        },
        {"kind": "level", "db": -23.5},
        {
            "kind": "asr",
            "type": "final",
            "text": "Move the red block to the yellow pad.",
        },
        {"kind": "model", "text": "YELLOW · 将红块放至黄色区域"},
        {"kind": "status", "text": "只读联调中"},
    ):
        p.accept(event)
    p.point(262, 202)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    p.render().save(path)


if __name__ == "__main__":
    _demo(Path(__file__).parent / ".runtime" / "panel.png")
