"""Windows microphone input in 20 ms, 48 kHz stereo PCM blocks.

Opening a stream is explicit. The PortAudio callback never waits for consumers.
An overflow or device failure invalidates the stream so callers can stop safely.
"""

from __future__ import annotations

import queue
import threading

import numpy as np

RATE = 48_000
BLOCK = 960


def _sounddevice():
    try:
        import sounddevice
    except ImportError as exc:
        raise RuntimeError("Install sounddevice in the hardware environment") from exc
    return sounddevice


def list_inputs():
    """Enumerate devices without opening an audio stream."""
    sd = _sounddevice()
    hosts = sd.query_hostapis()
    default = sd.default.device[0]
    return [
        {
            "index": index,
            "name": str(device["name"]),
            "channels": int(device["max_input_channels"]),
            "hostapi": str(hosts[device["hostapi"]]["name"]),
            "default_rate": float(device["default_samplerate"]),
            "default": index == default,
        }
        for index, device in enumerate(sd.query_devices())
        if device["max_input_channels"] > 0
    ]


def select_input(inputs, device=None):
    """Resolve an index or unambiguous Unicode name. Prefer a built-in array."""
    if not inputs:
        raise RuntimeError("No microphone input devices found")
    if device is not None:
        if isinstance(device, int):
            matches = [d for d in inputs if d["index"] == device]
        else:
            matches = [
                d for d in inputs if d["name"].casefold() == str(device).casefold()
            ]
        if len(matches) != 1:
            raise ValueError("Microphone selection must match one input device")
        return matches[0]

    def rank(d):
        name = d["name"].casefold()
        array = any(
            s in name
            for s in ("microphone array", "麦克风阵列", "麦克风数组", "麥克風陣列")
        )
        internal = any(
            s in name for s in ("internal", "built-in", "内置", "內建", "内建")
        )
        wasapi = "wasapi" in d["hostapi"].casefold()
        return (array or internal, wasapi, d["default"], array)

    return max(inputs, key=rank)


class Microphone:
    """Context-managed capture. read() returns an independent int16 (960, 2) array."""

    def __init__(self, device=None, queue_blocks=12):
        if queue_blocks < 2:
            raise ValueError("queue_blocks must be at least 2")
        self.device = device
        self.name = None
        self._stream = None
        self._blocks = queue.Queue(maxsize=queue_blocks)
        self._failed = threading.Event()
        self._reason = ""

    def _fail(self, reason):
        if not self._failed.is_set():
            self._reason = str(reason)
            self._failed.set()

    def _callback(self, data, frames, time_info, status):
        if status or frames != BLOCK:
            self._fail(f"PortAudio input discontinuity: {status}, {frames} frames")
            return
        if self._failed.is_set():
            return
        if (
            data.ndim != 2
            or data.shape[0] != BLOCK
            or data.shape[1] < 1
            or data.dtype != np.int16
        ):
            self._fail("Unexpected microphone sample format")
            return
        # Some Intel SST arrays expose only their full four-channel format.
        # Keep the first two channels when the endpoint requires that format.
        block = np.repeat(data, 2, axis=1) if data.shape[1] == 1 else data[:, :2].copy()
        try:
            self._blocks.put_nowait(block)
        except queue.Full:
            self._fail("Microphone queue overflow")

    def _finished(self):
        self._fail("Microphone stream stopped")

    def __enter__(self):
        if self._stream is not None:
            raise RuntimeError("Microphone is already open")
        sd = _sounddevice()
        selected = select_input(list_inputs(), self.device)
        index = selected["index"]
        self.name = selected["name"]
        self._failed.clear()
        self._reason = ""
        while not self._blocks.empty():
            self._blocks.get_nowait()
        channels = None
        # Windows endpoints can require mono, stereo, or the full array format.
        available = selected["channels"]
        counts = list(dict.fromkeys(n for n in (2, 1, available) if n <= available))
        for count in counts:
            try:
                sd.check_input_settings(
                    device=index, channels=count, dtype="int16", samplerate=RATE
                )
                channels = count
                break
            except (ValueError, sd.PortAudioError):
                continue
        if channels is None:
            raise RuntimeError("Selected microphone does not support 48 kHz PCM")
        stream = sd.InputStream(
            device=index,
            samplerate=RATE,
            channels=channels,
            dtype="int16",
            blocksize=BLOCK,
            latency="low",
            callback=self._callback,
            finished_callback=self._finished,
        )
        try:
            stream.start()
        except Exception:
            stream.close()
            raise
        self._stream = stream
        return self

    def read(self, timeout=0.5):
        if self._stream is None:
            raise RuntimeError("Microphone is not open")
        if timeout is None or timeout <= 0:
            raise ValueError("timeout must be positive")
        if self._failed.is_set():
            raise RuntimeError(self._reason)
        try:
            block = self._blocks.get(timeout=timeout)
        except queue.Empty as exc:
            if self._failed.is_set():
                raise RuntimeError(self._reason) from exc
            raise TimeoutError("No microphone block received") from exc
        if self._failed.is_set():
            raise RuntimeError(self._reason)
        return block

    def __exit__(self, exc_type, exc, traceback):
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()
