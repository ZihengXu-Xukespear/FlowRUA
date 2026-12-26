"""Render a dual camera film from a completed local PiPER simulation trace."""

import argparse
import hashlib
import json
import os
import subprocess
import wave
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

# An optional per-process Mesa installation provides CPU rendering on Windows.
_mesa_dll = None
_mesa_directory = None
if os.environ.get("FLOWRUA_MESA_DIR"):
    import ctypes

    _mesa_directory = os.add_dll_directory(os.environ["FLOWRUA_MESA_DIR"])
    _mesa_dll = ctypes.WinDLL(str(Path(os.environ["FLOWRUA_MESA_DIR"]) / "opengl32.dll"))
    os.environ["GALLIUM_DRIVER"] = "llvmpipe"
    os.environ.setdefault("LP_NUM_THREADS", "2")

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from bench import Bench
from dual_view import MOUNTS, DualView
from movie import (
    GOLD,
    MUTED,
    NIGHT,
    RULE,
    SEA,
    SLATE,
    WHITE,
    caption_lines,
    robot_status,
    subtitle,
    text,
    wrapped,
)

ROOT = Path(__file__).resolve().parent
DUAL = Path(os.environ.get("FLOWRUA_DUAL_DIR", ROOT.parent / "out" / "dual"))
VOICE = Path(os.environ.get("FLOWRUA_VOICE_DIR", ROOT.parent / "examples" / "voice"))
W, H, FPS = 1920, 1080, 25


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_video(video, master):
    """Check the encoded stream and compare its decoded audio to the source."""
    metadata = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(video)]
        )
    )
    visual = next(s for s in metadata["streams"] if s["codec_type"] == "video")
    audio = next(s for s in metadata["streams"] if s["codec_type"] == "audio")
    if (visual["width"], visual["height"]) != (W, H):
        raise ValueError("Encoded video dimensions differ")
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video),
            "-map",
            "0:a:0",
            "-f",
            "s16le",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-",
        ]
    )
    decoded = np.frombuffer(raw, "<i2").reshape(-1, 2)[: len(master)].astype(float)
    source = master[: len(decoded)].astype(float)
    correlation = float(
        np.sum(source * decoded) / (np.linalg.norm(source) * np.linalg.norm(decoded))
    )
    if correlation < 0.97:
        raise ValueError("Encoded speech differs from source")
    return {
        "video_codec": visual["codec_name"],
        "audio_codec": audio["codec_name"],
        "audio_sample_rate": int(audio["sample_rate"]),
        "audio_channels": audio["channels"],
        "audio_correlation": round(correlation, 6),
    }


class DualFilm:
    def __init__(self, label, key):
        self.key = key
        self.source = DUAL / label / key
        self.events = json.loads(
            (self.source / "events.json").read_text(encoding="utf8")
        )
        if not self.events.get("done"):
            raise ValueError("A completed simulation is required")
        audit = json.loads(
            (self.source.parent / "audit.json").read_text(encoding="utf8")
        )
        if not any(row["run"] == key and row.get("passed") for row in audit):
            raise ValueError("A passing physical audit is required")
        with np.load(self.source / "trace.npz", allow_pickle=False) as trace:
            self.d = {name: trace[name] for name in trace.files}
        self.n = len(self.d["qpos"]) // 2
        self.b = Bench(key, dual=True)
        if self.d["qpos"].shape[1:] != self.b.data.qpos.shape:
            raise ValueError("Trace does not match the dual camera model")
        self.view = DualView(self.b.model)
        self.gl_renderer = self.check_renderer()
        self.pose_check = self.verify_poses()
        self.cues = []
        self.master = np.zeros((self.n * 1920, 2), dtype="<i2")
        finals = [v for v in self.events["asr"] if v["type"] == "final"]
        for letter, ev, (tick, _) in zip(
            "ab", finals, self.events["audio"], strict=True
        ):
            with wave.open(str(VOICE / (key + letter + ".wav")), "rb") as f:
                if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (
                    48000,
                    2,
                    2,
                ):
                    raise ValueError("Expected 48 kHz stereo PCM")
                samples = np.frombuffer(f.readframes(f.getnframes()), "<i2").reshape(
                    -1, 2
                )
            start = tick * 960
            if start + len(samples) > len(self.master):
                raise ValueError("Speech exceeds video duration")
            self.master[start : start + len(samples)] = samples
            self.cues.append(
                (tick * 0.02, tick * 0.02 + len(samples) / 48000, ev["text"])
            )
        self.env = np.sqrt(
            np.mean(self.master.astype(float).reshape(-1, 960) ** 2, axis=1)
        )
        self.env = np.clip(self.env / max(np.percentile(self.env, 99), 1), 0, 1)
        self.last_q = None
        self.cached = None

    def check_renderer(self):
        from OpenGL import GL

        name = GL.glGetString(GL.GL_RENDERER).decode("utf8")
        if os.environ.get("FLOWRUA_MESA_DIR") and not any(
            software in name.lower() for software in ("llvmpipe", "softpipe", "swr")
        ):
            raise RuntimeError(f"Expected a CPU renderer, got {name}")
        return name

    def verify_poses(self):
        """Compare the first image pose and every recorded request camera pose."""
        initial_time = float(self.b.data.time)
        results = []
        for turn in self.events["turns"]:
            cameras = turn.get("cameras")
            if not cameras:
                raise ValueError("Recorded camera metadata is required")
            tick = round((cameras["sim_time_s"] - initial_time) / 0.02)
            if not 0 <= tick < len(self.d["qpos"]):
                raise ValueError("Recorded camera time is outside the trace")
            self.b.data.qpos[:] = self.d["qpos"][tick]
            mj.mj_forward(self.b.model, self.b.data)
            errors = {}
            for name in MOUNTS:
                saved = cameras["extrinsics"][name]
                camera = self.b.data.cam(name)
                position_error = np.max(np.abs(camera.xpos - saved["pos"]))
                rotation_error = np.max(
                    np.abs(camera.xmat.reshape(3, 3) - saved["rotation"])
                )
                if max(position_error, rotation_error) > 1e-7:
                    raise ValueError(
                        f"Camera {name} differs at recorded tick {tick}: "
                        f"{position_error}, {rotation_error}"
                    )
                errors[name] = {
                    "position_max_error_m": float(position_error),
                    "rotation_max_error": float(rotation_error),
                }
            results.append({"turn": turn["id"], "tick": tick, "errors": errors})
        self.b.data.qpos[:] = self.d["qpos"][0]
        mj.mj_forward(self.b.model, self.b.data)
        global_position = self.b.data.cam("global").xpos
        if not np.allclose(global_position, MOUNTS["global"][0], atol=1e-9):
            raise ValueError("Global camera does not match the configured mount")
        return {"global_position_m": global_position.tolist(), "turns": results}

    def render_views(self, q):
        if self.last_q is None or np.max(np.abs(q - self.last_q)) > 0.00014:
            self.b.data.qpos[:] = q
            mj.mj_forward(self.b.model, self.b.data)
            images = []
            for camera in ("global", "wrist"):
                self.view.renderer.update_scene(self.b.data, camera=camera)
                images.append(Image.fromarray(self.view.renderer.render()).copy())
            self.cached = images
            self.last_q = q.copy()
        return self.cached

    def frame(self, n):
        i = n * 2
        t = i * 0.02
        e, d = self.events, self.d
        global_img, wrist_img = self.render_views(d["qpos"][i])
        im = Image.new("RGB", (W, H), NIGHT)
        im.paste(global_img.resize((1104, 828), Image.Resampling.LANCZOS), (24, 108))
        im.paste(wrist_img.resize((720, 540), Image.Resampling.LANCZOS), (1176, 108))
        draw = ImageDraw.Draw(im, "RGBA")
        text(draw, 24, 42, "PiPER  /  Dual camera manipulation", 33, WHITE, "b")
        text(draw, 1896, 42, f"Qwen3.6-35B-A3B     {t:05.2f} s", 25, MUTED, "mb", "rm")
        draw.line((24, 78, 1896, 78), fill=RULE, width=2)
        for x, label in (
            (24, "01  GLOBAL  /  RIGHT  -  50 CM"),
            (1176, "02  WRIST  /  FLANGE"),
        ):
            draw.rectangle((x + 10, 118, x + 365, 155), fill=(7, 16, 27, 220))
            text(draw, x + 22, 137, label, 19, WHITE, "mb")
        phase, item, dest = d["phase"][i], d["item"][i], d["dest"][i]
        held = bool(d["paused"][i])
        title, line, color = robot_status(phase, item, dest, held, self.key)
        draw.rectangle((24, 866, 1127, 935), fill=(7, 16, 27, 233))
        draw.rectangle((24, 866, 29, 935), fill=color)
        text(draw, 43, 883, title, 18, color, "mb")
        text(draw, 43, 913, line, 27, WHITE, "s")
        draw.rectangle((1176, 660, 1896, 936), fill=SLATE)
        plans = [v for v in e["turns"] if not v.get("rejected") and v["received"] <= i]
        events = [v for v in e["asr"] if v["tick"] <= i]
        asr = events[-1] if events else None
        action = plans[-1]["raw"].strip() if plans else "Waiting"
        text(draw, 1194, 686, "TOOL PLAN", 18, MUTED, "mb")
        text(
            draw,
            1877,
            686,
            "HOLD" if held else action,
            23,
            GOLD if held else SEA,
            "mb",
            "rm",
        )
        text(draw, 1194, 723, "STREAMING ASR", 18, MUTED, "mb")
        status = asr["type"].upper() if asr else "READY"
        text(draw, 1877, 723, status, 18, SEA, "mb", "rm")
        wrapped(
            draw,
            1194,
            751,
            (asr["text"] or "Listening") if asr else "Waiting for speech",
            675,
        )
        draw.line((1194, 842, 1877, 842), fill=RULE, width=2)
        fn = d["fingers"][i, 1 if item == "white" else 0]
        text(draw, 1194, 867, "FINGER CONTACT", 18, MUTED, "mb")
        text(draw, 1877, 867, f"{fn[0]:.2f} / {fn[1]:.2f} N", 22, WHITE, "mb", "rm")
        interrupt = e.get("interrupt")
        if interrupt is not None and i >= interrupt:
            text(draw, 1194, 907, "SPEECH ONSET", 18, MUTED, "mb")
            text(draw, 1877, 907, f"{interrupt * 0.02:.2f} s", 22, GOLD, "mb", "rm")
        draw.line((24, 950, 1896, 950), fill=RULE, width=2)
        cue = next((j for j, (a, b, _) in enumerate(self.cues) if a <= t < b), None)
        if cue is not None:
            color = GOLD if cue else SEA
            for j in range(20):
                q = max(0, i * 2 - 19 + j)
                h = 2 + int(self.env[q] * 15)
                draw.rectangle((30 + 5 * j, 973 - h, 33 + 5 * j, 973 + h), fill=color)
            text(draw, 144, 973, "NEW COMMAND" if cue else "OPERATOR", 18, color, "mb")
            size, lines = caption_lines(self.cues[cue][2], width=1780, size=56)
            if len(lines) == 1:
                text(draw, W / 2, 1024, lines[0], size, WHITE, "s", "mm")
            else:
                for j, line in enumerate(lines):
                    text(draw, W / 2, 1000 + j * 45, line, size, WHITE, "s", "mm")
        draw.rectangle((24, 1067, 1896, 1073), fill=RULE)
        draw.rectangle((24, 1067, 24 + round(1872 * (n + 1) / self.n), 1073), fill=SEA)
        return im

    def encode(self, out):
        out.mkdir(parents=True, exist_ok=True)
        stem = out / (self.key + "-dual")
        audio = stem.with_suffix(".wav")
        with wave.open(str(audio), "wb") as f:
            f.setparams((2, 2, 48000, 0, "NONE", "NONE"))
            f.writeframes(self.master.tobytes())
        stem.with_suffix(".srt").write_text(subtitle(self.cues), encoding="utf8")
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
            f"{W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "pipe:0",
            "-i",
            str(audio),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-threads",
            "4",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-metadata:s:a:0",
            "language=eng",
            "-movflags",
            "+faststart",
            str(stem.with_suffix(".mp4")),
        ]
        try:
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
                try:
                    for n in range(self.n):
                        p.stdin.write(self.frame(n).tobytes())
                        if n and n % 100 == 0:
                            print("Rendered", n, "/", self.n, flush=True)
                finally:
                    p.stdin.close()
                if p.wait():
                    raise RuntimeError("Video encoder failed")
            proof = min(self.n - 1, int(self.events["interrupt"] / 2) + 25)
            self.frame(proof).save(stem.with_suffix(".jpg"), quality=94)
            report = {
                "source": self.source.relative_to(DUAL).as_posix(),
                "trace_sha256": sha(self.source / "trace.npz"),
                "events_sha256": sha(self.source / "events.json"),
                "video_sha256": sha(stem.with_suffix(".mp4")),
                "frames": self.n,
                "fps": FPS,
                "width": W,
                "height": H,
                "duration_s": self.n / FPS,
                "audio": "English prerecorded speech streamed into ASR",
                "views": ["global", "wrist"],
                "audit_passed": True,
                "camera_pose_check": self.pose_check,
                "renderer": self.gl_renderer,
                "preview_time_s": proof / FPS,
                "verification": verify_video(stem.with_suffix(".mp4"), self.master),
            }
            stem.with_suffix(".json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf8"
            )
        finally:
            audio.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--label", default="base30")
    p.add_argument("--key", default="03", choices=["01", "02", "03", "04", "05"])
    p.add_argument("--proof", action="store_true")
    args = p.parse_args()
    if not args.label.isalnum():
        p.error("Label must be alphanumeric")
    out = DUAL / args.label / "media"
    if (out / (args.key + "-dual.mp4")).exists():
        p.error("The output video already exists")
    film = DualFilm(args.label, args.key)
    try:
        if args.proof:
            out.mkdir(parents=True, exist_ok=True)
            n = min(film.n - 1, film.events["interrupt"] // 2 + 25)
            film.frame(n).save(out / (args.key + "-proof.jpg"), quality=94)
            print("Preview frame saved", flush=True)
        else:
            film.encode(out)
            print("Video saved", flush=True)
    finally:
        film.view.close()


if __name__ == "__main__":
    main()
