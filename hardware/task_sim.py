"""Run the isolated MuJoCo PiPER worker. No hardware transport is imported."""

import base64
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
WORKER = Path(__file__).with_name("task_sim_worker.py")
LABELS = {"PICK_BLUE", "PICK_YELLOW"}


def run(label, publish, cancelled, frame):
    """Publish physical simulation progress and return measured outcome."""
    if label not in LABELS:
        return {"success": False, "detail": "不支持的仿真目标", "metrics": {}}
    if cancelled():
        return {"success": False, "detail": "任务已取消", "metrics": {}}
    env = {**os.environ, "PYTHONUTF8": "1", "OPENBLAS_NUM_THREADS": "1"}
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    events = queue.Queue()
    try:
        proc = subprocess.Popen(
            [str(PYTHON), "-u", str(WORKER), label],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=flags,
        )
    except OSError as exc:
        return {
            "success": False,
            "detail": "仿真环境启动失败 · " + str(exc),
            "metrics": {},
        }

    def consume(stream, kind):
        try:
            for line in stream:
                events.put((kind, line))
        finally:
            events.put((kind + "_end", ""))

    readers = [
        threading.Thread(target=consume, args=(proc.stdout, "out"), daemon=True),
        threading.Thread(target=consume, args=(proc.stderr, "err"), daemon=True),
    ]
    for reader in readers:
        reader.start()
    result, errors, ended = None, [], False
    deadline = time.monotonic() + 90
    try:
        while not ended:
            if cancelled():
                return {"success": False, "detail": "仿真任务已取消", "metrics": {}}
            if time.monotonic() > deadline:
                return {"success": False, "detail": "仿真运行超时", "metrics": {}}
            try:
                kind, line = events.get(timeout=0.08)
            except queue.Empty:
                continue
            if kind == "err":
                errors = (errors + [line.strip()])[-4:]
            elif kind == "out_end":
                ended = True
            elif kind == "out":
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("type") == "progress":
                    publish(event["phase"], event["detail"], event["metrics"])
                elif event.get("type") == "frame":
                    frame(base64.b64decode(event["jpeg"]))
                elif event.get("type") == "result":
                    result = event["result"]
        proc.wait(timeout=3)
        if result is None or proc.returncode:
            return {
                "success": False,
                "detail": "仿真进程异常退出"
                + (" · " + " ".join(errors)[-160:] if errors else ""),
                "metrics": {},
            }
        return result
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        for reader in readers:
            reader.join(timeout=1)
        proc.stdout.close()
        proc.stderr.close()
