"""Streaming microphone-block ASR with a persistent, isolated CPU Whisper worker.

Only samples already received are ever passed to Whisper. The caller supplies
20 ms stereo PCM blocks, and receives asynchronous events from feed().
"""

from __future__ import annotations

import json
import os
import queue
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = os.environ.get("FLOWRUA_WHISPER_DIR")
ASR_PYTHON = os.environ.get("FLOWRUA_ASR_PYTHON", sys.executable)
HEADER = struct.Struct("<II")
BLOCK = 960


def pcm16k(blocks):
    """Convert complete 48 kHz stereo blocks to 16 kHz mono float samples."""
    a = np.concatenate(blocks, axis=0).astype(np.float32)
    return (a.mean(axis=1).reshape(-1, 3).mean(axis=1) / 32768).astype("<f4")


def read_exact(stream, n):
    data = bytearray()
    while len(data) < n:
        chunk = stream.read(n - len(data))
        if not chunk:
            raise EOFError
        data.extend(chunk)
    return bytes(data)


def worker(language):
    from faster_whisper import WhisperModel

    model = WhisperModel(
        str(Path(MODEL_DIR) / ("whisper-tiny-en" if language == "en" else "whisper-base"))
        if MODEL_DIR else ("tiny.en" if language == "en" else "base"),
        device="cpu",
        compute_type="int8",
        cpu_threads=4,
    )
    print(json.dumps({"ready": True}), flush=True)
    while True:
        try:
            flags, size = HEADER.unpack(read_exact(sys.stdin.buffer, HEADER.size))
            audio = np.frombuffer(read_exact(sys.stdin.buffer, size), dtype="<f4")
        except EOFError:
            return
        start = time.monotonic()
        try:
            segments, _ = model.transcribe(
                audio,
                language=language,
                beam_size=3 if flags & 1 else 1,
                vad_filter=False,
                condition_on_previous_text=False,
                temperature=0.0,
            )
            text = " ".join(s.text.strip() for s in segments).strip()
            print(
                json.dumps({"text": text, "decode_s": time.monotonic() - start}),
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - relay worker failures to the caller
            print(json.dumps({"error": repr(exc)}), flush=True)


class Ears:
    """One instance per input stream. Construct before starting real-time playback."""

    def __init__(
        self,
        threshold=0.009,
        endpoint_s=0.90,
        partial_s=0.8,
        *,
        language="en",
        max_s=15,
    ):
        if language not in ("en", "zh") or not 0 < threshold < 1 or max_s < 2:
            raise ValueError("Invalid ASR configuration")
        self.max_blocks = round(max_s / 0.02)
        if endpoint_s < 0.1 or partial_s < 0.2:
            raise ValueError("Invalid ASR timing")
        self.threshold = threshold
        self.endpoint_blocks = round(endpoint_s / 0.02)
        self.partial_blocks = round(partial_s / 0.02)
        self.events = queue.SimpleQueue()
        self.cv = threading.Condition()
        self.finals = []
        self.partial = None
        self.closed = False
        self.failure = None
        exe = ASR_PYTHON
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")
        self.proc = subprocess.Popen(
            [str(exe), "-I", "-u", str(Path(__file__).resolve()), "--worker", language],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        ready = self.proc.stdout.readline()
        if not ready or json.loads(ready).get("ready") is not True:
            self.proc.kill()
            self.proc.wait()
            raise RuntimeError("Whisper CPU worker failed to initialize")
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        self.pre = []
        self.blocks = []
        self.talking = False
        self.quiet = self.since_partial = self.index = self.tick = 0
        self.begin = 0

    def _schedule(self, final):
        # Copy the accumulated samples now. Subsequent feed() calls cannot alter
        # the snapshot being decoded by the worker.
        job = (self.index, final, pcm16k(self.blocks).tobytes(), self.begin, self.tick)
        with self.cv:
            if final:
                self.finals.append(job)
                if self.partial and self.partial[0] == self.index:
                    self.partial = None
            else:
                # Replace stale intermediate hypotheses when CPU decoding lags.
                self.partial = job
            self.cv.notify()

    def _run(self):
        try:
            while True:
                with self.cv:
                    self.cv.wait_for(
                        lambda: self.closed or self.finals or self.partial is not None
                    )
                    if self.closed:
                        return
                    if self.finals:
                        job = self.finals.pop(0)
                    else:
                        job, self.partial = self.partial, None
                index, final, samples, begin, end = job
                self.proc.stdin.write(HEADER.pack(int(final), len(samples)) + samples)
                self.proc.stdin.flush()
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("Whisper worker exited")
                result = json.loads(line)
                if "error" in result:
                    raise RuntimeError(result["error"])
                self.events.put(
                    {
                        "type": "final" if final else "partial",
                        "text": result["text"],
                        "id": index,
                        "start_s": begin * 0.02,
                        "end_s": end * 0.02,
                        "decode_s": result["decode_s"],
                    }
                )
        except Exception as exc:  # noqa: BLE001 - relay worker failures to the caller
            self.failure = exc

    def feed(self, block):
        """Consume exactly one 20 ms block without waiting for inference."""
        if self.closed:
            raise RuntimeError("ASR is closed")
        if self.failure:
            raise RuntimeError("ASR worker failed") from self.failure
        if (
            not isinstance(block, np.ndarray)
            or block.shape != (BLOCK, 2)
            or block.dtype != np.int16
        ):
            raise ValueError("Expected 960 x 2 int16 PCM at 48 kHz")
        events = []
        while True:
            try:
                events.append(self.events.get_nowait())
            except queue.Empty:
                break
        rms = float(np.sqrt(np.mean((block.astype(np.float32) / 32768) ** 2)))
        loud = rms >= self.threshold
        block = block.copy()
        if not self.talking:
            self.pre.append(block)
            self.pre = self.pre[-5:]
            if loud:
                self.index += 1
                self.begin = self.tick - len(self.pre) + 1
                self.blocks, self.pre = self.pre, []
                self.talking = True
                self.quiet = self.since_partial = 0
                events.append(
                    {
                        "type": "onset",
                        "text": "",
                        "id": self.index,
                        "start_s": self.begin * 0.02,
                    }
                )
        else:
            self.blocks.append(block)
            if len(self.blocks) > getattr(self, "max_blocks", 750):
                raise RuntimeError(
                    "Speech window too long. Stop and check the microphone threshold."
                )
            self.quiet = 0 if loud else self.quiet + 1
            self.since_partial += 1
            if self.quiet >= self.endpoint_blocks:
                self._schedule(True)
                self.talking = False
                self.blocks = []
                self.pre = []
            elif self.since_partial >= self.partial_blocks and loud:
                self._schedule(False)
                self.since_partial = 0
        self.tick += 1
        return events

    def close(self):
        if self.closed:
            return
        with self.cv:
            self.closed = True
            self.cv.notify_all()
        self.proc.terminate()
        self.thread.join(timeout=3)
        self.proc.wait(timeout=5)
        self.proc.stdin.close()
        self.proc.stdout.close()


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--worker":
    worker(sys.argv[2])
