"""Loopback-only dual-camera monitor and RUA task service."""

import argparse
import io
import json
import math
import os
import threading
import time
import urllib.request
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image

from rgbd_live import RGBD

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "monitor"
PORT = 18635
DEFAULT = (os.getenv("FLOWRUA_GLOBAL_SERIAL", ""), os.getenv("FLOWRUA_WRIST_SERIAL", ""))
LEASE = 8.0
EXPIRE = 0.65
CAN_REPORT = ROOT / ".runtime" / "can_report.json"
CAN_REPORT_MAX_AGE = 300
# Camera-axis depth in metres. Zero and invalid samples have their own colour.
RAMP = np.array(
    [[255, 208, 98], [53, 223, 177], [24, 143, 179], [48, 78, 143], [29, 33, 67]]
)
DEPTH_LUT = np.array(
    [np.interp(np.linspace(0, 4, 256), np.arange(5), c) for c in RAMP.T], dtype=np.uint8
).T
DEVICE_LOCK = threading.Lock()


def depth_colors(z):
    bins = np.clip(
        (np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0) - 0.10) * (255 / 1.10),
        0,
        255,
    ).astype(np.uint8)
    colors = DEPTH_LUT[bins]
    colors[(z <= 0) | ~np.isfinite(z)] = [10, 16, 25]
    return colors


def jpeg(pixels):
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="JPEG", quality=87, subsampling=1)
    return buf.getvalue()


class Sensor:
    def __init__(self, serial):
        self.serial = serial
        self.cv = threading.Condition()
        self.expires = 0.0
        self.last = None
        self.counter = 0
        self.rate = 0.0
        self.state = "idle"
        self.closed = False
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        while not self.closed:
            with self.cv:
                self.cv.wait_for(lambda: self.closed or self.expires > time.monotonic())
                if self.closed:
                    break
                self.state = "starting"
            try:
                # Serialize setup only. The two cameras then read on separate threads.
                with DEVICE_LOCK:
                    camera = RGBD(self.serial)
                    camera.__enter__()
                try:
                    stamps = deque(maxlen=45)
                    while time.monotonic() < self.expires and not self.closed:
                        frame = camera.read()
                        if frame.serial != self.serial:
                            raise ValueError("Camera role mismatch")
                        stamps.append(frame.monotonic)
                        if len(stamps) < 4:
                            continue
                        valid = float(np.mean(frame.depth_m > 0))
                        with self.cv:
                            self.last = (frame, valid)
                            self.rate = (len(stamps) - 1) / max(
                                stamps[-1] - stamps[0], 0.001
                            )
                            self.state = "live"
                            self.counter += 1
                            self.cv.notify_all()
                finally:
                    camera.__exit__(None, None, None)
            except Exception as exc:  # noqa: BLE001 - allow unplug/replug without terminating the other stream
                with self.cv:
                    self.state = "offline"
                    self.last = None
                    self.cv.notify_all()
                print(
                    "Camera",
                    self.serial[-4:],
                    type(exc).__name__,
                    str(exc)[:150],
                    flush=True,
                )
                time.sleep(2)
                continue
            with self.cv:
                self.last = None
                self.state = "idle"

    def fetch(self, after):
        with self.cv:
            self.expires = time.monotonic() + LEASE
            self.cv.notify_all()
            self.cv.wait_for(
                lambda: (
                    (self.last is not None and self.counter != after)
                    or self.state == "offline"
                ),
                timeout=0.40,
            )
            if (
                self.last is None
                or self.counter == after
                or time.monotonic() - self.last[0].monotonic > EXPIRE
            ):
                return None, self.state
            frame, valid = self.last
            return (self.counter, frame, valid, self.rate), self.state

    def stop(self, final=False):
        with self.cv:
            self.expires = 0.0
            self.last = None
            self.closed = final
            self.cv.notify_all()


def read_can_report(path=CAN_REPORT, now=None):
    """Return a recent, bounded diagnostic summary without exposing raw errors."""
    if now is None:
        now = time.time()
    try:
        from feedback_link import latest

        raw = latest() if path == CAN_REPORT else None
        if raw is None:
            with path.open("rb") as f:
                raw = f.read(8193)
            if path == CAN_REPORT and b'"live"' in raw:
                return None
        if len(raw) > 8192:
            return None
        report = json.loads(raw)
        if not isinstance(report, dict):
            return None
        stamp, count, complete = (
            report.get("checked_at"),
            report.get("rx_frames"),
            report.get("complete"),
        )
        if (
            type(stamp) not in (int, float)
            or not math.isfinite(stamp)
            or not 0 <= now - stamp <= CAN_REPORT_MAX_AGE
            or type(count) is not int
            or not 0 <= count <= 2**53 - 1
            or type(complete) is not bool
        ):
            return None
        joints = report.get("joint_deg")
        if not (
            isinstance(joints, list)
            and len(joints) == 6
            and all(type(v) in (int, float) and math.isfinite(v) for v in joints)
        ):
            joints = None
        error = report.get("error")
        if error is not None and not isinstance(error, str):
            return None
        summary = {
            "checked_at": stamp,
            "rx_frames": count,
            "complete": complete and count > 0 and joints is not None and not error,
            "joint_deg": joints,
            "error": bool(error),
        }
        if report.get("live") is True:
            fresh = not error and count > 0 and now - stamp < 1.0
            summary["live"] = fresh
            if not fresh:
                summary.update(complete=False, joint_deg=None)
                return summary
            for key, limit in (
                ("arm_status", 255),
                ("enabled_count", 6),
                ("control_mode", 255),
                ("teach_status", 255),
                ("fault_bits", 65535),
                ("gripper_status", 255),
            ):
                value = report.get(key)
                summary[key] = (
                    value if type(value) is int and 0 <= value <= limit else None
                )
            width = report.get("gripper_mm")
            summary["gripper_mm"] = (
                width
                if type(width) in (int, float)
                and math.isfinite(width)
                and 0 <= width <= 110
                else None
            )
            pose = report.get("pose_mm_deg")
            summary["pose_mm_deg"] = (
                pose
                if isinstance(pose, list)
                and len(pose) == 6
                and all(type(x) in (int, float) and math.isfinite(x) for x in pose)
                else None
            )
        return summary
    except (OSError, ValueError, OverflowError, RecursionError):
        return None


def read_inventory():
    # Both helpers enumerate endpoints only. No sound stream, CAN Bus or network request.
    from preflight import microphone_status

    result = {}
    try:
        m = microphone_status()
        result["mic"] = {"selected": m["selected"]["name"], "muted": m["muted"]}
    except Exception:  # noqa: BLE001 - camera preview must remain available
        result["mic"] = None
    return result


def current_inventory(inventory):
    # Enumerate Windows device interfaces only. Never compete for a CAN handle.
    from winusb_can import adapter_paths

    try:
        channels = list(range(len(adapter_paths())))
    except (AttributeError, OSError):
        channels = None
    return dict(
        inventory, can=channels, can_report=read_can_report() if channels else None
    )


def make_payload(capture, mode, x, y):
    seq, frame, valid, fps = capture
    xyz = (
        frame.point(x, y)
        if abs(frame.color_timestamp_ms - frame.depth_timestamp_ms) <= 80
        else None
    )
    meta = {
        "seq": seq,
        "imager": frame.imager,
        "fps": round(fps, 1),
        "valid": round(100 * valid, 1),
        "xyz": None if xyz is None else (np.asarray(xyz) * 1000).round(1).tolist(),
        "time": round(frame.monotonic * 1000),
        "x": x,
        "y": y,
        "skew": round(abs(frame.color_timestamp_ms - frame.depth_timestamp_ms), 1),
    }
    buf = jpeg(frame.rgb if mode == "rgb" else depth_colors(frame.depth_m))
    return buf, meta


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 24
    if os.name == "nt":
        allow_reuse_address = False

    def __init__(self, port, serials, station=None):
        super().__init__(("127.0.0.1", port), Handler)
        self.host = f"127.0.0.1:{self.server_port}"
        self.url = "http://" + self.host
        self.sensors = [Sensor(serial) for serial in serials]
        from monitor_voice import Speech
        from task_loop import Tasks

        self.station = station
        if station is not None:
            from functools import partial

            import task_real

            self.sensors[0].fixed_solution = station.calibration
            self.tasks = Tasks(
                self.sensors, real=partial(task_real.run, station=station)
            )
        else:
            self.tasks = Tasks(self.sensors)
        self.speech = Speech(self.sensors, self.tasks)
        self.inventory = {"serials": serials}
        threading.Thread(target=self.inventory_worker, daemon=True).start()

    def inventory_worker(self):
        self.inventory.update(read_inventory())

    def server_close(self):
        if hasattr(self, "tasks"):
            self.tasks.close()
        if hasattr(self, "speech"):
            self.speech.command("stop")
        for sensor in getattr(self, "sensors", ()):
            sensor.stop(final=True)
        for sensor in getattr(self, "sensors", ()):
            sensor.thread.join(6)
        super().server_close()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, body=b"", mime="text/plain", status=200, **headers):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob: data:; frame-ancestors 'none'; base-uri 'none'; object-src 'none'",
        )
        for k, v in headers.items():
            self.send_header("X-" + k, v)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_POST(self):
        if (
            self.headers.get("Host") != self.server.host
            or self.headers.get("Origin") != self.server.url
            or self.headers.get("X-Piper-Preview") != "2"
        ):
            return self.reply(status=403)
        if self.path in {
            "/intent",
            "/calibration",
            "/waypoint",
            "/task",
            "/task/cancel",
            "/task/pause",
        }:
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if (
                    not 1 <= size <= (6144 if self.path == "/calibration" else 1024)
                    or self.headers.get_content_type() != "application/json"
                ):
                    self.close_connection = True
                    return self.reply(status=400)
                self.connection.settimeout(10)
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    return self.reply(status=400)
                if self.path == "/task":
                    if set(data) != {"text", "mode"}:
                        raise ValueError("只接受任务文本与执行环境")
                    result = self.server.tasks.submit(data["text"], data["mode"])
                elif self.path in {"/task/cancel", "/task/pause"}:
                    if data:
                        raise ValueError("暂停和取消不接受额外参数")
                    result = self.server.tasks.interrupt(
                        "paused" if self.path.endswith("pause") else "cancelled"
                    )
                elif self.path == "/waypoint":
                    if self.server.tasks.status()["active"]:
                        raise ValueError("请先结束当前任务再记录位姿")
                    from waypoints import record

                    if set(data) != {"stage"}:
                        raise ValueError("只接受采集项，位姿由本机读取")
                    result = record(data["stage"], self.server.sensors)
                elif self.path == "/calibration":
                    if self.server.station is not None:
                        raise ValueError("正在使用已核准的现场标定，无法覆盖")
                    if self.server.tasks.status()["active"]:
                        raise ValueError("请先结束当前任务再标定")
                    from fixed_points import record
                    from monitor_voice import current_pair

                    pair = current_pair(self.server.sensors)
                    result, solution = record(data, pair.global_frame.serial)
                    self.server.sensors[0].fixed_solution = solution
                else:
                    result = self.server.speech.preview(data.get("text"))
                return self.reply(json.dumps(result).encode(), "application/json")
            except Exception as exc:  # noqa: BLE001 - expose a recoverable camera or network error
                return self.reply(
                    json.dumps(
                        {"error": str(exc)[:100] or type(exc).__name__}
                    ).encode(),
                    "application/json",
                    422,
                )
        url = urlsplit(self.path)
        if url.path not in ("/voice/start", "/voice/stop", "/voice/keep"):
            return self.reply(status=404)
        modes = parse_qs(url.query, keep_blank_values=True).get("mode", [None])
        if len(modes) != 1 or modes[0] not in (None, "sim", "real"):
            return self.reply(status=400)
        self.server.speech.command(url.path.rsplit("/", 1)[-1], modes[0])
        return self.reply(
            json.dumps(self.server.speech.status()).encode(), "application/json"
        )

    def do_GET(self):
        try:
            self.route()
        except (ConnectionError, TimeoutError):
            pass

    def route(self):
        if (
            self.headers.get("Host") != self.server.host
            or self.headers.get("Origin", self.server.url) != self.server.url
        ):
            return self.reply(status=403)
        url = urlsplit(self.path)
        static = {
            "/": ("index.html", "text/html"),
            "/app.js": ("app.js", "text/javascript"),
            "/style.css": ("style.css", "text/css"),
        }
        if url.path in static:
            if self.headers.get("Sec-Fetch-Site", "none") not in {
                "none",
                "same-origin",
            }:
                return self.reply(status=403)
            file, mime = static[url.path]
            return self.reply((STATIC / file).read_bytes(), mime + "; charset=utf-8")
        if url.path == "/health":
            return self.reply(b"PiPER-D435-local-v1")
        if self.headers.get("X-Piper-Preview") != "2":
            return self.reply(status=403)
        if url.path == "/task":
            if self.server.station is not None:
                self.server.station.last_ui = time.monotonic()
            return self.reply(
                json.dumps(self.server.tasks.status(), allow_nan=False).encode(),
                "application/json",
            )
        if url.path == "/task/frame":
            try:
                ident = int(parse_qs(url.query).get("id", [""])[0])
            except ValueError:
                return self.reply(status=400)
            picture = self.server.tasks.frame(ident)
            return (
                self.reply(picture, "image/jpeg") if picture else self.reply(status=204)
            )
        if url.path == "/voice":
            return self.reply(
                json.dumps(self.server.speech.status()).encode(), "application/json"
            )
        if url.path == "/inventory":
            status = current_inventory(self.server.inventory)
            if self.server.station is not None:
                try:
                    status["can_report"] = self.server.station.read()
                except (RuntimeError, ValueError, OSError):
                    status["can_report"] = None
            return self.reply(
                json.dumps(status).encode(),
                "application/json",
            )
        if url.path not in {"/frame/0", "/frame/1"}:
            return self.reply(status=404)
        qs = parse_qs(url.query)
        try:
            after = int(qs.get("after", ["-1"])[0])
            x = int(qs.get("x", ["320"])[0])
            y = int(qs.get("y", ["240"])[0])
            mode = qs.get("mode", ["rgb"])[0]
            if not (0 <= x < 640 and 0 <= y < 480 and mode in {"rgb", "depth"}):
                return self.reply(status=400)
        except ValueError:
            return self.reply(status=400)
        sensor = self.server.sensors[int(url.path[-1])]
        sample, state = sensor.fetch(after)
        if sample is None:
            return self.reply(status=204, State=state)
        body, meta = make_payload(sample, mode, x, y)
        return self.reply(
            body, "image/jpeg", Frame=json.dumps(meta, separators=(",", ":"))
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--global-serial", default=DEFAULT[0])
    p.add_argument("--wrist-serial", default=DEFAULT[1])
    p.add_argument("--no-open", action="store_true")
    p.add_argument(
        "--station-profile",
        type=Path,
        help="Locally commissioned PiPER station file; requires exclusive CAN",
    )
    args = p.parse_args()
    if (
        not args.global_serial.isdigit()
        or not args.wrist_serial.isdigit()
        or args.global_serial == args.wrist_serial
    ):
        p.error("Specify two distinct D435 serial numbers")
    url = f"http://127.0.0.1:{args.port}"
    if args.station_profile is not None:
        from piper_station import commissioned

        serials = [args.global_serial, args.wrist_serial]
        with commissioned(args.station_profile, serials) as station:
            serve(LocalServer(args.port, serials, station), args.no_open)
        return
    try:
        server = LocalServer(args.port, [args.global_serial, args.wrist_serial])
    except OSError:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url + "/health", timeout=2) as r:
            if r.read(64) != b"PiPER-D435-local-v1":
                raise RuntimeError("Port already in use") from None
        if not args.no_open:
            webbrowser.open(url)
        return
    serve(server, args.no_open)


def serve(server, no_open):
    print(server.url, flush=True)
    with server:
        if not no_open:
            webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
