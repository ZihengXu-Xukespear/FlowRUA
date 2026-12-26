"""Microphone selection and callback tests without opening an audio device."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import mic_live


class FakeStream:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.started = self.stopped = self.closed = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


def inputs():
    return [
        {
            "index": 0,
            "name": "Headset",
            "channels": 1,
            "hostapi": "Windows WASAPI",
            "default": True,
        },
        {
            "index": 1,
            "name": "麦克风阵列 (Realtek)",
            "channels": 2,
            "hostapi": "Windows WASAPI",
            "default": False,
        },
    ]


class MicrophoneTests(unittest.TestCase):
    def test_select_unicode_and_explicit(self):
        self.assertEqual(mic_live.select_input(inputs())["index"], 1)
        self.assertEqual(
            mic_live.select_input(inputs(), "麦克风阵列 (Realtek)")["index"], 1
        )
        self.assertEqual(mic_live.select_input(inputs(), 0)["index"], 0)
        with self.assertRaises(ValueError):
            mic_live.select_input(inputs(), "unknown")
        with self.assertRaises(RuntimeError):
            mic_live.select_input([])

    def test_mono_callback_and_close(self):
        fake = SimpleNamespace(
            PortAudioError=RuntimeError,
            check_input_settings=lambda **kwargs: None,
            InputStream=FakeStream,
        )
        with (
            patch.object(mic_live, "_sounddevice", return_value=fake),
            patch.object(mic_live, "list_inputs", return_value=inputs()),
        ):
            with mic_live.Microphone() as mic:
                stream = mic._stream
                self.assertTrue(stream.started)
                data = np.arange(960, dtype=np.int16).reshape(-1, 1)
                stream.kwargs["callback"](data, 960, None, False)
                block = mic.read()
                self.assertEqual(block.shape, (960, 2))
                np.testing.assert_array_equal(block[:, 0], block[:, 1])
                data[:] = 0
                self.assertEqual(block[-1, 0], 959)
            self.assertTrue(stream.stopped and stream.closed)
            with self.assertRaises(RuntimeError):
                mic.read()

    def test_overflow_and_discontinuity_fail_closed(self):
        mic = mic_live.Microphone(queue_blocks=2)
        mic._stream = object()
        block = np.zeros((960, 2), dtype=np.int16)
        for _ in range(3):
            mic._callback(block, 960, None, False)
        with self.assertRaisesRegex(RuntimeError, "overflow"):
            mic.read()
        mic = mic_live.Microphone()
        mic._stream = object()
        mic._callback(block, 960, None, "input overflow")
        with self.assertRaisesRegex(RuntimeError, "discontinuity"):
            mic.read()

    def test_timeout_and_bad_format(self):
        mic = mic_live.Microphone()
        mic._stream = object()
        with self.assertRaises(TimeoutError):
            mic.read(timeout=0.001)
        mic._callback(np.zeros((100, 2), dtype=np.int16), 100, None, False)
        with self.assertRaisesRegex(RuntimeError, "discontinuity"):
            mic.read()

    def test_mono_fallback(self):
        def check(**kwargs):
            if kwargs["channels"] == 2:
                raise ValueError("mono only")

        fake = SimpleNamespace(
            PortAudioError=RuntimeError,
            check_input_settings=check,
            InputStream=FakeStream,
        )
        with (
            patch.object(mic_live, "_sounddevice", return_value=fake),
            patch.object(
                mic_live, "list_inputs", return_value=inputs()
            ),mic_live.Microphone() as mic
        ):
            self.assertEqual(mic._stream.kwargs["channels"], 1)

    def test_full_array_fallback(self):
        def check(**kwargs):
            if kwargs["channels"] != 4:
                raise ValueError("four channels only")

        fake = SimpleNamespace(
            PortAudioError=RuntimeError,
            check_input_settings=check,
            InputStream=FakeStream,
        )
        selected = [{"index": 1, "name": "Array", "channels": 4}]
        with (
            patch.object(mic_live, "_sounddevice", return_value=fake),
            patch.object(
                mic_live, "list_inputs", return_value=selected
            ),mic_live.Microphone(device=1) as mic
        ):
            stream = mic._stream
            self.assertEqual(stream.kwargs["channels"], 4)
            samples = np.arange(3840, dtype=np.int16).reshape(960, 4)
            stream.kwargs["callback"](samples, 960, None, False)
            np.testing.assert_array_equal(mic.read(), samples[:, :2])


if __name__ == "__main__":
    unittest.main()
