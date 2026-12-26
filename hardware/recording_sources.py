"""Three RGB sources for the local recorder. The first two share monitor frames."""

import io
import os
import json
import threading
import time

import httpx
from PIL import Image

from realsense_local import load_sdk

SERIALS = tuple(os.getenv(k, "") for k in ("FLOWRUA_GLOBAL_SERIAL", "FLOWRUA_WRIST_SERIAL", "FLOWRUA_THIRD_SERIAL"))
MONITOR = "http://127.0.0.1:18635"


def parse_frame(data, metadata, now):
    """Validate a monitor frame and convert its monotonic milliseconds to seconds."""
    if not isinstance(metadata, dict):
        raise ValueError("画面元数据无效")  # noqa: TRY004 - invalid decoded metadata
    seq, stamp = metadata.get("seq"), metadata.get("time")
    if (
        type(seq) is not int
        or seq < 0
        or type(stamp) not in (int, float)
        or not 0 <= now - stamp / 1000 <= 2
        or not data.startswith(b"\xff\xd8")
        or not data.endswith(b"\xff\xd9")
    ):
        raise ValueError("画面已过期或格式无效")
    return stamp / 1000, seq


class Sources:
    def __init__(self, publish, notify):
        self.publish = publish
        self.notify = notify
        self.stop = threading.Event()
        self.threads = []
        self.messages = [None] * 3
        # Loopback requests must not be sent through a system proxy.
        self.http = httpx.Client(
            base_url=MONITOR,
            trust_env=False,
            timeout=2,
            headers={"X-Piper-Preview": "2"},
        )

    def start(self):
        if self.threads:
            return
        self.stop.clear()
        for index in range(3):
            target = self._monitor if index < 2 else self._realsense
            thread = threading.Thread(target=target, args=(index,), daemon=True)
            self.threads.append(thread)
            thread.start()

    def close(self):
        self.stop.set()
        for thread in self.threads:
            thread.join(timeout=4)
        if any(t.is_alive() for t in self.threads):
            raise RuntimeError("摄像头采集线程尚未退出")
        self.threads.clear()
        self.http.close()

    def _get(self, path):
        response = self.http.get(path)
        response.raise_for_status()
        return response.status_code, response.headers, response.content

    def _status(self, index, message):
        if self.messages[index] != message:
            self.messages[index] = message
            self.notify(index, message)

    def _monitor(self, index):
        last = -1
        checked = float("-inf")
        while not self.stop.is_set():
            try:
                if time.monotonic() - checked > 5:
                    _, _, body = self._get("/inventory")
                    serials = json.loads(body).get("serials")
                    if not isinstance(serials, list) or serials[:2] != list(
                        SERIALS[:2]
                    ):
                        raise ValueError("工作台相机序列号不匹配")
                    checked = time.monotonic()
                status, headers, data = self._get(f"/frame/{index}?after={last}")
                if status == 204:
                    self._status(index, "等待工作台画面")
                    self.stop.wait(0.15)
                    continue
                if status != 200:
                    raise ValueError("工作台未返回画面")
                stamp, seq = parse_frame(
                    data, json.loads(headers["X-Frame"]), time.monotonic()
                )
                if seq != last:
                    self.publish(index, data, stamp, seq)
                    last = seq
                    self._status(index, "在线")
            except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError) as exc:
                last, checked = -1, float("-inf")
                self._status(index, "等待工作台重连 · " + str(exc)[:90])
                self.stop.wait(1)

    def _realsense(self, index):
        while not self.stop.is_set():
            pipeline = None
            started = False
            try:
                rs = load_sdk()
                import numpy as np

                pipeline = rs.pipeline()
                config = rs.config()
                config.enable_device(SERIALS[index])
                config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
                pipeline.start(config)
                started = True
                self._status(index, "在线")
                while not self.stop.is_set():
                    frame = pipeline.wait_for_frames(1000).get_color_frame()
                    if not frame:
                        continue
                    stamp = time.monotonic()
                    pixels = np.asanyarray(frame.get_data())
                    output = io.BytesIO()
                    Image.fromarray(pixels).save(output, format="JPEG", quality=85)
                    self.publish(
                        index, output.getvalue(), stamp, int(frame.get_frame_number())
                    )
            except (RuntimeError, OSError, ValueError) as exc:
                self._status(index, "等待第三路重连 · " + str(exc)[:90])
            finally:
                if started:
                    try:
                        pipeline.stop()
                    except RuntimeError:
                        pass
            self.stop.wait(1)
