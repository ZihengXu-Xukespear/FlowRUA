"""Two-camera replay with the actual online ASR revisions and final English captions."""

import hashlib
import json
import os
import subprocess
import sys
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("FLOWRUA_VIDEO_DIR", ROOT.parent / "out" / "videos"))
SLUG = {
    "01": "redirect-at-grasp",
    "02": "inspection-stop",
    "03": "stack-the-blocks",
    "04": "swap-with-buffer",
    "05": "deliver-and-press",
}
TITLE = {
    "01": "Redirect at grasp",
    "02": "Pause for inspection",
    "03": "Stack the blocks",
    "04": "Swap two blocks",
    "05": "Deliver and press",
}
RESULT = {
    "01": "Red block released on yellow",
    "02": "Inspection complete. Red block delivered to yellow.",
    "03": "Red block resting on the white block",
    "04": "Swap complete. Red on blue, white on yellow.",
    "05": "Red block delivered. Button pressed and released.",
}
NIGHT = (7, 16, 27)
SLATE = (16, 31, 48)
WHITE = (243, 248, 255)
MUTED = (161, 187, 210)
SEA = (82, 232, 216)
GOLD = (255, 190, 80)
GOOD = (120, 234, 154)
RULE = (44, 66, 87)


@lru_cache(maxsize=50)
def ft(size, style):
    candidates = {
        "b": ("DejaVuSans-Bold.ttf", "arialbd.ttf"),
        "s": ("DejaVuSans-Bold.ttf", "arialbd.ttf"),
        "r": ("DejaVuSans.ttf", "arial.ttf"),
        "m": ("DejaVuSansMono.ttf", "consola.ttf"),
        "mb": ("DejaVuSansMono-Bold.ttf", "consolab.ttf"),
    }
    for name in candidates[style]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def text(d, x, y, s, size=24, c=WHITE, weight="s", anchor="lm"):
    d.text((x, y), s, fill=c, font=ft(size, weight), anchor=anchor)


def wrapped(draw, x, y, string, limit, c=WHITE):
    q = string.split()
    lines = []
    line = ""
    for word in q:
        joined = (line + " " + word).strip()
        if line and ft(21, "r").getlength(joined) > limit:
            lines.append(line)
            line = word
        else:
            line = joined
    lines.append(line)
    assert len(lines) <= 3, (string, lines)
    for n, line in enumerate(lines):
        text(draw, x, y + 27 * n, line, 21, c, "r")


def caption_lines(string, width=1480, size=54):
    """Fit operator speech into at most two lines at a consistent large size."""
    for current in range(size, 39, -1):
        font = ft(current, "s")
        lines, line = [], ""
        for word in string.split():
            candidate = (line + " " + word).strip()
            if line and font.getlength(candidate) > width:
                lines.append(line)
                line = word
            else:
                line = candidate
        if line:
            lines.append(line)
        if len(lines) <= 2 and all(font.getlength(x) <= width for x in lines):
            return current, lines
    raise ValueError("Operator caption does not fit")


def robot_status(phase, item, dest, held, key):
    if held:
        return (
            "INTERRUPTED",
            "Motion paused while the new instruction is processed",
            GOLD,
        )
    if phase == "done":
        return "COMPLETE", RESULT[key], GOOD
    return "ROBOT STATE", movement(phase, item, dest, 0), SEA


def timestamp(seconds):
    ms = round(seconds * 1000)
    return f"00:{ms // 60000:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def subtitle(cues):
    return "\n".join(
        f"{i}\n{timestamp(start)} --> {timestamp(end)}\n{line}\n"
        for i, (start, end, line) in enumerate(cues, 1)
    )


def movement(phase, item, dest, progress):
    obj = "the " + item + " block"
    goal = "the white block" if dest == "STACK" else "the " + dest.lower() + " pad"
    if phase in ("inspect", "scanning"):
        goal = "the green pad"
    return {
        "idle": "Listening for a task",
        "approach": "Approaching " + obj,
        "descend": "Aligning the gripper",
        "close": "Closing the fingers on " + obj,
        "lift": "Lifting " + obj,
        "inspect": "Moving above the green pad",
        "scanning": "Holding for inspection",
        "transfer": "Carrying " + obj + " to " + goal,
        "lower": "Lowering " + obj,
        "touch": "Setting " + obj + " on " + goal,
        "release": "Releasing " + obj,
        "retreat": "Withdrawing the gripper",
        "aim": "Aligning with the button",
        "press": "Pressing the green button",
        "retract": "Releasing the button",
        "done": "Task complete",
    }[phase]


class Film:
    def __init__(self, k):
        self.k = k
        base = Path(os.environ.get("FLOWRUA_RUNS_DIR", ROOT.parent / "out" / "live")) / k
        OUT.mkdir(parents=True, exist_ok=True)
        self.base = OUT / (k + "-" + SLUG[k])
        self.e = e = json.loads((base / "events.json").read_text())
        assert e["done"]
        self.cache = base / "cache"
        proof = json.loads((self.cache / "map.json").read_text())
        assert (
            proof["source"]
            == hashlib.sha256((base / "trace.npz").read_bytes()).hexdigest()
        )
        self.indices = proof["indices"]
        self.d = d = dict(np.load(base / "trace.npz", allow_pickle=False))
        self.n = len(self.indices)
        assert e["frames"] == self.n and 2 * self.n == len(d["qpos"])
        self.cues = []
        self.master = np.zeros((self.n * 1920, 2), dtype="<i2")
        self.final = [g for g in e["asr"] if g["type"] == "final"]
        self.turns = [g for g in e["turns"] if not g.get("rejected")]
        for letter, ev, (tick, length) in zip(
            "ab", self.final, e["audio"], strict=True
        ):
            with wave.open(str(Path(os.environ.get("FLOWRUA_VOICE_DIR", ROOT.parent / "examples" / "voice")) / (k + letter + ".wav")), "rb") as f:
                samples = np.frombuffer(
                    f.readframes(f.getnframes()), dtype="<i2"
                ).reshape(-1, 2)
            self.master[tick * 960 : tick * 960 + len(samples)] = samples
            self.cues.append(
                (tick * 0.02, tick * 0.02 + len(samples) / 48000, ev["text"])
            )
        self.env = np.sqrt(
            np.mean(self.master.astype(float).reshape(-1, 960) ** 2, axis=1)
        )
        self.env = np.clip(self.env / np.percentile(self.env, 99), 0, 1)
        self.last = -1
        self.press = np.maximum.accumulate(d["button"]) * 1000
        self.openings = np.array([i[0] for i in e["history"] if i[1] == "release"])
        self.done = next(r[0] for r in e["history"] if r[1] == "done")

    def frame(self, n):
        i = n * 2
        e, d = self.e, self.d
        t = i * 0.02
        idx = self.indices[n]
        if idx != self.last:
            with Image.open(self.cache / f"{idx}.jpg") as source:
                self.bg = Image.new("RGB", (1600, 900), NIGHT)
                # Reserve a dedicated status strip inside the simulation panel.
                # The complete overview stays visible without covering the scene.
                overview = source.crop((0, 0, 1120, 700)).resize(
                    (1024, 640), Image.Resampling.LANCZOS
                )
                self.bg.paste(overview, (48, 72))
                self.bg.paste(source.crop((1120, 0, 1536, 286)), (1152, 123))
            self.last = idx
        im = self.bg.copy()
        draw = ImageDraw.Draw(im, "RGBA")
        phase, item, dest = d["phase"][i], d["item"][i], d["dest"][i]
        held = d["paused"][i]
        second = i >= e["interrupt"]
        plans = [x for x in self.turns if x["received"] <= i]
        updates = [x for x in e["asr"] if x["tick"] <= i]
        event = updates[-1] if updates else None
        sentence = next((j for j, c in enumerate(self.cues) if c[0] <= t < c[1]), None)
        color = GOOD if phase == "done" else GOLD if held else SEA
        # Header, overview and second physical camera.
        draw.rounded_rectangle((34, 18, 85, 54), radius=6, fill=SEA)
        text(draw, 59, 36, self.k, 25, NIGHT, "mb", "mm")
        text(draw, 104, 34, TITLE[self.k], 31, WHITE, "b")
        text(draw, 1110, 36, "PiPER    /    CONTACT SIMULATION", 20, MUTED, "mb", "rm")
        text(draw, 1568, 36, "Qwen3.6-35B-A3B", 25, WHITE, "s", "rm")
        draw.line((0, 71, 1600, 71), fill=RULE, width=1)
        draw.line((1120, 72, 1120, 771), fill=RULE, width=2)
        # The robot status is always visible in the overview, even during speech.
        state_title, state_line, state_color = robot_status(
            phase, item, dest, held, self.k
        )
        draw.rectangle((0, 712, 1119, 771), fill=SLATE)
        draw.line((0, 712, 1120, 712), fill=RULE, width=2)
        draw.rectangle((0, 712, 5, 771), fill=state_color)
        text(draw, 20, 731, state_title, 17, state_color, "mb")
        text(draw, 20, 755, state_line, 26, WHITE, "s")
        text(draw, 1152, 97, "GRIPPER CAMERA", 18, MUTED, "mb")
        text(draw, 1568, 97, f"{t:05.2f} s", 20, WHITE, "m", "rm")
        # No command received later than this video tick is exposed here.
        action = plans[-1]["raw"].strip().upper() if plans else "—"
        if held:
            action = "ON HOLD"
        if phase == "done":
            action = "COMPLETE"
        text(draw, 1152, 444, "PLAN", 19, MUTED, "mb")
        text(draw, 1568, 444, action, 23, color, "mb", "rm")
        slot = 1 if item == "white" else 0
        fn = d["fingers"][i, slot]
        if item == "button":
            text(draw, 1152, 489, "BUTTON FORCE", 19, MUTED, "mb")
            text(draw, 1568, 489, f"{d['push'][i]:.2f} N", 23, WHITE, "mb", "rm")
            text(draw, 1152, 534, "PEAK TRAVEL", 19, MUTED, "mb")
            text(draw, 1568, 534, f"{self.press[i]:.1f} mm", 23, SEA, "mb", "rm")
        else:
            text(draw, 1152, 489, "FINGERS  L / R", 19, MUTED, "mb")
            text(
                draw,
                1568,
                489,
                f"{fn[0]:.2f} / {fn[1]:.2f} N",
                22,
                SEA if min(fn) > 0.01 else WHITE,
                "mb",
                "rm",
            )
            z = max(0, d[item][i, 2] * 1000 - 79.9)
            text(draw, 1152, 534, item.upper() + " BLOCK LIFT", 19, MUTED, "mb")
            text(draw, 1568, 534, f"{z:.1f} mm", 23, WHITE, "mb", "rm")
        draw.line((1152, 571, 1568, 571), fill=RULE, width=2)
        # Raw Whisper partials are deliberately left uncorrected. The final
        # transcript is also used as a conventional voice-aligned subtitle.
        text(draw, 1152, 605, "STREAMING ASR", 19, MUTED, "mb")
        state = "READY"
        line = "Waiting for speech"
        if event:
            state = {"onset": "LISTENING", "partial": "DRAFT", "final": "FINAL"}[
                event["type"]
            ]
            line = event["text"] or "Listening…"
        text(draw, 1568, 605, state, 19, SEA if state == "FINAL" else GOLD, "mb", "rm")
        wrapped(draw, 1152, 648, line, 411, WHITE if state == "FINAL" else MUTED)
        # Event tape, drawn only from past events.
        if plans:
            text(draw, 33, 109, "INITIAL PLAN", 17, MUTED, "mb")
            text(draw, 33, 141, plans[0]["raw"].strip(), 25, WHITE, "b")
        if second:
            text(draw, 33, 196, "INTERRUPT", 17, GOLD, "mb")
            text(draw, 33, 227, f"{e['interrupt'] / 50:.2f} s", 25, GOLD, "mb")
        if len(plans) == 2:
            text(draw, 33, 282, "UPDATED PLAN", 17, MUTED, "mb")
            text(draw, 33, 313, plans[1]["raw"].strip(), 23, SEA, "b")
        if self.k == "04" and len(plans) == 2:
            count = int(np.sum(self.openings + 35 <= i))
            text(draw, 33, 375, "TRANSFERS", 17, MUTED, "mb")
            text(draw, 33, 407, f"{count} / 3", 25, WHITE, "mb")
        if self.k == "02" and phase == "scanning":
            text(draw, 33, 375, "INSPECTION", 17, MUTED, "mb")
            text(draw, 33, 407, "HOLD", 25, WHITE, "mb")
        draw.line((0, 772, 1600, 772), fill=RULE, width=2)
        if sentence is not None:
            caption = self.cues[sentence][2]
            col = GOLD if sentence else SEA
            sub = "NEW COMMAND" if sentence else "OPERATOR"
            for j in range(15):
                q = max(0, i * 2 - 14 + j)
                h = 2 + int(self.env[q] * 12)
                draw.rounded_rectangle(
                    (33 + j * 5, 791 - h, 36 + j * 5, 791 + h), radius=1, fill=col
                )
            text(draw, 120, 791, sub, 18, col, "mb")
            size, lines = caption_lines(caption)
            if len(lines) == 1:
                text(draw, 800, 851, lines[0], size, WHITE, "s", "mm")
            else:
                for nline, line in enumerate(lines):
                    text(draw, 800, 826 + nline * 48, line, size, WHITE, "s", "mm")
        draw.rectangle((0, 894, 1600, 899), fill=RULE)
        draw.rectangle((0, 894, round((n + 1) / self.n * 1600), 899), fill=color)
        return im

    def encode(self):
        mix = self.cache / "master.wav"
        with wave.open(str(mix), "wb") as out:
            out.setparams((2, 2, 48000, 0, "NONE", "NONE"))
            out.writeframes(self.master.tobytes())
        self.base.with_suffix(".srt").write_text(subtitle(self.cues), encoding="utf8")
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1600x900",
            "-r",
            "25",
            "-i",
            "pipe:0",
            "-i",
            str(mix),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-threads",
            "5",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-b:a",
            "192k",
            "-metadata:s:a:0",
            "language=eng",
            "-metadata",
            "title=PiPER / " + TITLE[self.k],
            "-movflags",
            "+faststart",
            str(self.base.with_suffix(".mp4")),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            try:
                for n in range(self.n):
                    proc.stdin.write(self.frame(n).tobytes())
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError("encoder failed")
        print(self.k, "encoded", self.n, "frames", flush=True)


if __name__ == "__main__":
    for key in [x for x in sys.argv[1:] if x.isdigit()] or SLUG:
        f = Film(key)
        if "--proof" in sys.argv:
            for n in [
                f.e["interrupt"] // 2 + 35,
                f.turns[-1]["received"] // 2 + 18,
                (f.done // 2) - 35,
            ]:
                f.frame(n).save(f.cache / f"proof-{n}.jpg", quality=93)
                print(key, n)
        else:
            f.encode()
