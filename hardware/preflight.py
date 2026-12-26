"""Read-only device inventory. Does not start audio, video or CAN streams."""

import json
import os
from importlib.metadata import version
from pathlib import Path

import httpx

from mic_live import list_inputs, select_input
from realsense_local import enumerate_devices, load_sdk
from station import check_model
from windows_feedback import load_backend

HERE = Path(__file__).resolve().parent


def microphone_status():
    from pycaw.pycaw import AudioUtilities

    selected = select_input(list_inputs())
    endpoint = AudioUtilities.CreateDevice(AudioUtilities.GetMicrophone())
    volume = endpoint.EndpointVolume
    return {
        "selected": selected,
        "default_capture": endpoint.FriendlyName,
        "muted": bool(volume.GetMute()),
        "input_volume_percent": round(volume.GetMasterVolumeLevelScalar() * 100),
    }


def can_inventory():
    load_backend()
    from agx_cando.bus import AgxCandoBus

    return AgxCandoBus._detect_available_configs()


def check():
    data = {"can_initialized": False, "motion_authorized": False}
    for k, read in [
        ("mic", microphone_status),
        ("realsense", lambda: enumerate_devices(load_sdk())),
        ("usb_can", can_inventory),
        ("model_endpoint", check_model),
    ]:
        try:
            data[k] = read()
        except (httpx.ConnectError, httpx.ConnectTimeout):
            data[k] = "Model endpoint unavailable. Check FLOWRUA_API_URL or your SSH tunnel."
        except Exception as error:  # noqa: BLE001 - inventory even when one vendor DLL is unavailable
            data[k] = {"error": str(error)}
    model_dir = os.getenv("FLOWRUA_WHISPER_DIR")
    data["asr_models"] = ({n: (Path(model_dir) / n / "model.bin").is_file() for n in ("whisper-base", "whisper-tiny-en")} if model_dir else "Using the default faster-whisper cache")
    data["packages"] = {}
    for n in ("pyrealsense2", "python-can-agx-cando", "sounddevice", "pyagxarm"):
        try:
            data["packages"][n] = version(n)
        except Exception:
            data["packages"][n] = None
    return data


if __name__ == "__main__":
    print(json.dumps(check(), ensure_ascii=False, indent=2))
