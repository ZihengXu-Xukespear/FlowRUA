"""Loopback-only PiPER RGB recorder. Contains no robot control interface."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import httpx

from recording_session import HIDDEN, Feeds, Recorder
from recording_sources import MONITOR, SERIALS, Sources
from recording_upload import SESSION

HERE = Path(__file__).resolve().parent
STATIC = HERE / "studio"
DEFAULT_DIR = Path(os.getenv("FLOWRUA_RECORDINGS_DIR", str(Path.home() / "Videos" / "PiPER-Recordings")))
PORT = 18636
PUBLIC = {
    "/": ("index.html", "text/html"),
    "/studio.css": ("studio.css", "text/css"),
    "/studio.js": ("studio.js", "text/javascript"),
}


def monitor():
    try:
        r = httpx.get(MONITOR + "/health", timeout=2, trust_env=False)
    except httpx.ConnectError:
        # The standard monitor never takes control of the robot.
        subprocess.Popen(
            [sys.executable, "-u", str(HERE / "monitor.py"), "--no-open"],
            cwd=HERE,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=HIDDEN,
        )
    else:
        if r.text != "PiPER-D435-local-v1":
            raise RuntimeError("18636 端口被其他服务使用")


class Studio(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 32
    allow_reuse_address = False

    def __init__(self, port, root):
        super().__init__(("127.0.0.1", port), Handler)
        self.host = f"127.0.0.1:{self.server_port}"
        self.url = "http://" + self.host
        self.feeds = Feeds(SERIALS)
        self.recorder = Recorder(root, self.feeds)
        self.last_view = 0
        self.end = threading.Event()

    def capture(self):
        # Keep a recording alive after tab close, release the cameras when idle.
        sources = None
        try:
            while not self.end.wait(0.35):
                wanted = (
                    time.monotonic() - self.last_view < 15
                    or self.recorder.phase != "idle"
                )
                if wanted and sources is None:
                    sources = Sources(self.feeds.publish, self.feeds.notify)
                    sources.start()
                elif not wanted and sources is not None:
                    sources.close()
                    sources = None
        finally:
            if sources is not None:
                sources.close()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def permitted(self):
        return (
            self.headers.get("Host") == self.server.host
            and self.headers.get("Origin", self.server.url) == self.server.url
            and self.headers.get("Sec-Fetch-Site", "none") in {"none", "same-origin"}
        )

    def reply(self, data=b"", mime="text/plain", status=200, seq=None):
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob: data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
        )
        if seq is not None:
            self.send_header("X-Sequence", str(seq))
        self.end_headers()
        if data:
            self.wfile.write(data)

    def send_json(self, data, status=200):
        self.reply(
            json.dumps(data, ensure_ascii=False, allow_nan=False).encode(),
            "application/json",
            status,
        )

    def do_GET(self):
        try:
            self.get()
        except (ConnectionError, TimeoutError):
            pass

    def get(self):
        linked = (
            self.path == "/"
            and self.headers.get("Host") == self.server.host
            and self.headers.get("Sec-Fetch-Site") == "same-site"
        )
        if not self.permitted() and not linked:
            return self.reply(status=403)
        url = urlsplit(self.path)
        if url.path == "/health":
            return self.reply(b"PiPER-Studio-v1")
        if url.path in PUBLIC:
            name, mime = PUBLIC[url.path]
            return self.reply((STATIC / name).read_bytes(), mime + "; charset=utf-8")
        if url.path.startswith("/clip/"):
            return self.clip(url.path)
        if self.headers.get("X-Studio") != "1":
            return self.reply(status=403)
        if url.path == "/state":
            self.server.last_view = time.monotonic()
            return self.send_json(self.server.recorder.status())
        if re.fullmatch(r"/live/[012]", url.path):
            self.server.last_view = time.monotonic()
            try:
                after = int(parse_qs(url.query).get("after", ["-1"])[0])
            except ValueError:
                return self.reply(status=400)
            frame = self.server.feeds.preview(int(url.path[-1]), after)
            if frame is None:
                return self.reply(status=204)
            return self.reply(frame[0], "image/jpeg", seq=frame[1])
        return self.reply(status=404)

    def clip(self, path):
        parts = path.split("/")
        if (
            len(parts) != 4
            or not SESSION.fullmatch(parts[2])
            or not re.fullmatch(r"cam[13]\.mp4", parts[3])
        ):
            return self.reply(status=404)
        rec = self.server.recorder
        file = rec.root / parts[2] / parts[3]
        if (
            parts[2] not in rec.history
            or file.is_symlink()
            or file.parent.is_symlink()
            or not file.is_file()
        ):
            return self.reply(status=404)
        size = file.stat().st_size
        start, end = 0, size - 1
        span = self.headers.get("Range")
        if span:
            m = re.fullmatch(r"bytes=(\d+)-(\d*)", span)
            if not m:
                return self.reply(status=416)
            start = int(m[1])
            if m[2]:
                end = min(end, int(m[2]))
            if start > end:
                return self.reply(status=416)
        self.send_response(206 if span else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("Content-Length", str(end - start + 1))
        if span:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with file.open("rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(262144, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def do_POST(self):
        if (
            not self.permitted()
            or self.headers.get("Origin") != self.server.url
            or self.headers.get("X-Studio") != "1"
        ):
            self.close_connection = True
            return self.reply(status=403)
        rec = self.server.recorder
        try:
            n = int(self.headers.get("Content-Length", 0))
            if (
                not 1 <= n <= 256
                or self.headers.get_content_type() != "application/json"
            ):
                self.close_connection = True
                return self.reply(status=400)
            data = json.loads(self.rfile.read(n))
            if self.path == "/start" and data == {}:
                rec.start()
            elif (
                isinstance(data, dict)
                and set(data) == {"id"}
                and isinstance(data["id"], str)
                and SESSION.fullmatch(data["id"])
            ):
                key = data["id"]
                if self.path == "/stop":
                    rec.stop(key)
                elif self.path == "/retry":
                    rec.deliver(key)
                elif self.path == "/folder" and key in rec.history:
                    path = rec.root / key
                    if not path.is_dir() or path.is_symlink():
                        raise ValueError("本地录制文件夹已移动")
                    os.startfile(str(path))
                else:
                    return self.reply(status=404)
            else:
                return self.reply(status=400)
            self.send_json(rec.status())
        except (ValueError, OSError) as exc:
            self.send_json({"error": str(exc)[:200]}, 409)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    if not all(s.isdigit() for s in SERIALS) or len(set(SERIALS)) != 3:
        parser.error("Set three distinct camera serials in FLOWRUA_GLOBAL_SERIAL, FLOWRUA_WRIST_SERIAL and FLOWRUA_THIRD_SERIAL")
    for cmd in ("ffmpeg", "ffprobe"):
        if not shutil.which(cmd):
            parser.error(f"未找到 {cmd}")
    try:
        server = Studio(PORT, args.output.resolve())
    except OSError:
        url = f"http://127.0.0.1:{PORT}"
        if (
            httpx.get(url + "/health", timeout=2, trust_env=False).text
            != "PiPER-Studio-v1"
        ):
            raise
        if not args.no_open:
            webbrowser.open(url)
        return
    with server:
        monitor()
        reader = threading.Thread(target=server.capture, daemon=True)
        reader.start()
        print(server.url, server.recorder.root, flush=True)
        if not args.no_open:
            webbrowser.open(server.url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.recorder.close()
            server.end.set()
            reader.join(12)


if __name__ == "__main__":
    main()
