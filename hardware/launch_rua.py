"""Start the PiPER observation station without opening CAN or enabling motors."""

from __future__ import annotations

import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

import httpx

from station import connection

HERE = Path(__file__).resolve().parent
URL = "http://127.0.0.1:18635"
PAGE = URL + "/?rua=live"
HEALTH = b"PiPER-D435-local-v1"


def monitor_ready():
    """Identify our local monitor before reusing its port."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(URL + "/health", timeout=1) as response:
            if response.read(64) != HEALTH:
                raise RuntimeError("18635 端口已有其他服务，请检查端口占用")
            return True
    except urllib.error.HTTPError as exc:
        raise RuntimeError("18635 端口已有其他服务，请检查端口占用") from exc
    except (urllib.error.URLError, TimeoutError):
        return False


def wait_for_monitor(child, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if monitor_ready():
            return
        if child.poll() is not None:
            raise RuntimeError("本地监看服务提前退出")
        time.sleep(0.2)
    raise TimeoutError("等待本地监看服务超时")


def run():
    # Reuse a healthy monitor. The connection context likewise reuses an
    # authenticated bridge and owns only the SSH process it starts itself.
    ready = monitor_ready()
    child = None
    with connection(remote=True, auto=True):
        try:
            if not ready:
                child = subprocess.Popen(
                    [sys.executable, str(HERE / "monitor.py"), "--no-open"],
                    cwd=HERE,
                )
                wait_for_monitor(child)
            print("PiPER 实时页面", PAGE, flush=True)
            print("点击开始语音后才会采集。当前仅显示意图，不控制机械臂。", flush=True)
            if not webbrowser.open(PAGE):
                print("浏览器未自动打开，请手动访问上面的地址。", flush=True)
            # A newly created connection must remain alive even when a monitor
            # already exists. Keep this launcher open in either case.
            print("保持此窗口打开。按 Ctrl+C 退出本次启动的服务。", flush=True)
            while True:
                if child is not None and child.poll() is not None:
                    raise RuntimeError("本次启动的监看服务已退出")
                time.sleep(1)
        finally:
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def main():
    try:
        run()
    except KeyboardInterrupt:
        print("已退出本次启动器。", flush=True)
        return 0
    except (OSError, RuntimeError, ValueError, TimeoutError, httpx.HTTPError) as exc:
        print(f"启动失败：{exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
