"""Three-camera software synchronization, MP4 encoding and verified delivery."""

import csv
import json
import os
import secrets
import shutil
import subprocess
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

from recording_upload import SESSION, upload

FPS = 30
NAMES = ("全局视角", "腕部视角", "桌面侧视")
NUM = range(3)
TRACKS = (0, 2)
RESERVE = 1024**3
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class Feeds:
    def __init__(self, serials):
        self.cv = threading.Condition()
        self.serials = serials
        self.frames = [deque(maxlen=65 if i in TRACKS else 1) for i in NUM]
        self.stamps = [deque(maxlen=30) for _ in NUM]
        self.notes = ["正在连接相机"] * 3
        self.count = [0] * 3

    def publish(self, index, jpeg, captured, sequence):
        with self.cv:
            stream = self.frames[index]
            if stream and captured <= stream[-1][0]:
                return
            self.count[index] += 1
            self.stamps[index].append(captured)
            stream.append((captured, sequence, jpeg, self.count[index]))
            self.cv.notify_all()

    def notify(self, index, message):
        with self.cv:
            self.notes[index] = message

    def status(self):
        with self.cv:
            now = time.monotonic()
            rows = []
            for i, stream in enumerate(self.frames):
                live = bool(stream and 0 <= now - stream[-1][0] < 0.65)
                fps = 0
                stamps = self.stamps[i]
                if live and len(stamps) >= 2:
                    fps = (len(stamps) - 1) / max(0.001, stamps[-1] - stamps[0])
                rows.append(
                    {
                        "name": NAMES[i],
                        "serial": self.serials[i],
                        "live": live,
                        "recordable": i in TRACKS,
                        "fps": round(fps, 1),
                        "message": "" if live else self.notes[i],
                    }
                )
            return rows

    def preview(self, i, after):
        with self.cv:
            stream = self.frames[i]
            self.cv.wait_for(lambda: stream and stream[-1][3] != after, timeout=0.35)
            if (
                stream
                and stream[-1][3] != after
                and time.monotonic() - stream[-1][0] < 0.65
            ):
                return stream[-1][2], stream[-1][3]
            return None

    def select(self, stamp, previous, start, end):
        with self.cv:
            if not all(self.frames[i] for i in TRACKS):
                raise RuntimeError("相机数据不完整")
            chosen = []
            # Windows timestamps are quantized. Prefer the next source frame
            # within one output period so clock jitter doesn't duplicate frames.
            for i, last in zip(TRACKS, previous, strict=True):
                stream = [
                    f
                    for f in self.frames[i]
                    if f[0] >= start and (end is None or f[0] < end)
                ]
                if not stream:
                    raise RuntimeError("指定时间内没有可用画面")
                nearest = min(stream, key=lambda x: abs(x[0] - stamp))
                if last is not None and nearest[3] != last + 1:
                    following = next(
                        (x for x in reversed(stream) if x[3] == last + 1), None
                    )
                    if following and abs(following[0] - stamp) <= 1 / FPS:
                        nearest = following
                chosen.append(nearest)
            if max(abs(f[0] - stamp) for f in chosen) > 0.4:
                raise RuntimeError("相机断流或编码落后，已停止并保存已有片段")
            return chosen


def write_json(file, data):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    tmp.replace(file)


def encoder(folder, i):
    return subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-threads",
            "1",
            "-f",
            "mjpeg",
            "-framerate",
            str(FPS),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-g",
            "30",
            "-movflags",
            "+faststart",
            str(folder / f"cam{i + 1}.mp4"),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=HIDDEN,
    )


def verify(file, expected):
    data = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,nb_frames,codec_name",
            "-of",
            "json",
            str(file),
        ],
        timeout=20,
        creationflags=HIDDEN,
    )
    stream = json.loads(data)["streams"][0]
    if (
        stream["codec_name"],
        stream["width"],
        stream["height"],
        int(stream["nb_frames"]),
    ) != ("h264", 640, 480, expected):
        raise RuntimeError("编码视频格式或帧数不符")


def finish(processes):
    for p in processes:
        try:
            p.stdin.close()
        except OSError:
            pass
    errors = []
    for p in processes:
        try:
            if p.wait(30):
                errors.append("编码器异常退出")
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            errors.append("编码器超时")
    if errors:
        raise RuntimeError(errors[0])


class Recorder:
    def __init__(self, root, feeds):
        self.root = Path(root)
        self.root.mkdir(exist_ok=True, parents=True)
        self.receipts = self.root / ".delivery"
        self.receipts.mkdir(exist_ok=True)
        self.feeds = feeds
        self.guard = threading.RLock()
        self.phase = "idle"
        self.started = 0
        self.ended = None
        self.alert = ""
        self.active_id = None
        self.worker = None
        self.history = {}
        self.upload_lock = threading.Lock()
        for folder in sorted(self.root.iterdir(), reverse=True):
            if not SESSION.fullmatch(folder.name) or folder.is_symlink():
                continue
            try:
                item = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
                if item["id"] != folder.name:
                    continue
                receipt = self.receipts / (folder.name + ".json")
                delivery = {"delivery": "local"}
                if receipt.exists():
                    delivery = json.loads(receipt.read_text(encoding="utf8"))
                self.history[folder.name] = {**item, **delivery}
            except (OSError, KeyError, ValueError):
                continue

    def status(self):
        with self.guard:
            duration = (
                (self.ended or time.monotonic()) - self.started if self.active_id else 0
            )
            items = [
                self.history[key].copy()
                for key in sorted(self.history, reverse=True)[:30]
            ]
            return {
                "phase": self.phase,
                "id": self.active_id,
                "elapsed": round(duration, 3),
                "alert": self.alert,
                "cameras": self.feeds.status(),
                "sessions": items,
                "storage": str(self.root),
                "free_gb": round(shutil.disk_usage(self.root).free / 1e9, 1),
            }

    def start(self):
        with self.guard:
            if self.phase != "idle":
                raise ValueError("当前正在录制或保存")
            if not all(c["live"] for c in self.feeds.status() if c["recordable"]):
                raise ValueError("请等待全局和桌面侧视两路上线")
            if shutil.disk_usage(self.root).free < RESERVE:
                raise ValueError("本地磁盘空间不足 1 GiB")
            now = datetime.now().astimezone()
            key = now.strftime("%Y%m%d_%H%M%S_") + secrets.token_hex(3)
            folder = self.root / key
            folder.mkdir()
            self.started = time.monotonic()
            self.ended = None
            self.phase = "recording"
            self.alert = ""
            self.active_id = key
            self.worker = threading.Thread(
                target=self._record, args=(folder, now), daemon=False
            )
            self.worker.start()
            return key

    def stop(self, key):
        with self.guard:
            if self.phase != "recording" or key != self.active_id:
                raise ValueError("录制状态已改变，请刷新")
            self.ended = time.monotonic()
            self.phase = "saving"

    def close(self):
        with self.guard:
            if self.phase == "recording":
                self.stop(self.active_id)
            worker = self.worker
        if worker:
            worker.join(timeout=45)

    def _record(self, folder, date):
        try:
            self._encode(folder, date)
        except Exception as exc:  # noqa: BLE001 - preserve partial output and reset controls
            with self.guard:
                self.alert = f"录制文件未完成，已保留至 {folder}。{str(exc)[:160]}"
        finally:
            with self.guard:
                self.phase = "idle"
                self.active_id = None

    def _encode(self, folder, date):
        streams = []
        last = [None] * len(TRACKS)
        repeats = [0] * len(TRACKS)
        frames = 0
        max_skew = 0
        warning = ""
        try:
            for i in TRACKS:
                streams.append(encoder(folder, i))
            with (folder / "frames.csv").open(
                "x", encoding="utf8", newline=""
            ) as stream:
                csvout = csv.writer(stream)
                csvout.writerow(
                    [
                        "frame",
                        "timeline_ms",
                        *[
                            f"cam{i + 1}_{x}"
                            for i in TRACKS
                            for x in ("seq", "relative_ms")
                        ],
                        "skew_ms",
                    ]
                )
                while True:
                    stamp = self.started + frames / FPS
                    if self.ended is not None and stamp >= self.ended and frames:
                        break
                    # Buffer briefly, then select the nearest frame on a common laptop clock.
                    delay = stamp + 0.090 - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    with self.guard:
                        end = self.ended
                    if end is not None and stamp >= end and frames:
                        break
                    try:
                        selected = self.feeds.select(stamp, last, self.started, end)
                    except RuntimeError as exc:
                        warning = str(exc)
                        break
                    times = [round((v[0] - self.started) * 1000, 2) for v in selected]
                    skew = round(max(times) - min(times), 2)
                    max_skew = max(max_skew, skew)
                    row = [frames, round(frames * 1000 / FPS, 2)]
                    for i, (_, seq, jpeg, count) in enumerate(selected):
                        streams[i].stdin.write(jpeg)
                        row.extend((seq, times[i]))
                        repeats[i] += int(last[i] == count)
                        last[i] = count
                    csvout.writerow([*row, skew])
                    frames += 1
                    if frames % FPS == 0 and shutil.disk_usage(folder).free < RESERVE:
                        warning = "磁盘空间不足，已自动结束录制"
                        break
        finally:
            with self.guard:
                if self.ended is None:
                    self.ended = time.monotonic()
                self.phase = "saving"
            finish(streams)
        if not frames:
            raise RuntimeError(warning or "未采集到画面")
        files = []
        for k, i in enumerate(TRACKS):
            file = folder / f"cam{i + 1}.mp4"
            verify(file, frames)
            files.append(
                {
                    "name": NAMES[i],
                    "serial": self.feeds.serials[i],
                    "file": file.name,
                    "size": file.stat().st_size,
                    "repeated_frames": repeats[k],
                }
            )
        manifest = {
            "id": folder.name,
            "started": date.isoformat(timespec="milliseconds"),
            "duration": round(frames / FPS, 3),
            "fps": FPS,
            "frames": frames,
            "video": "H.264 640x480 RGB",
            "audio": False,
            "cameras": files,
            "bytes": sum(item["size"] for item in files),
            "warning": warning,
            "sync": "nearest to laptop monotonic timeline",
            "max_skew_ms": max_skew,
        }
        write_json(folder / "manifest.json", manifest)
        with self.guard:
            self.alert = warning
            self.history[folder.name] = {**manifest, "delivery": "local"}
        if not warning and os.getenv("FLOWRUA_SSH_HOST"):
            self.deliver(folder.name)

    def deliver(self, key):
        with self.guard:
            item = self.history.get(key)
            if not item or item.get("delivery") not in {"failed", "local"}:
                raise ValueError("当前记录不需要重传")
            item.update(delivery="queued", progress=0, error="")
        thread = threading.Thread(target=self._deliver, args=(key,), daemon=True)
        thread.start()

    def _deliver(self, key):
        with self.upload_lock:

            def progress(done, total):
                with self.guard:
                    self.history[key].update(
                        delivery="uploading", progress=int(100 * done / max(total, 1))
                    )

            progress(0, 1)
            try:
                location = upload(self.root / key, progress=progress)
                details = {"delivery": "verified", "remote": location, "progress": 100}
                write_json(self.receipts / (key + ".json"), details)
            except Exception as exc:  # noqa: BLE001 - local recordings remain available
                details = {"delivery": "failed", "error": str(exc)[:220]}
            with self.guard:
                self.history[key].update(details)
