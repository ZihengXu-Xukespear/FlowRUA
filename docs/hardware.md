# PiPER hardware

The Windows workstation hosts cameras, microphone, task interface and optional CAN connection. The model service can run on a separate Linux machine. Normal startup observes the scene. Physical motion requires a locally commissioned station profile and explicit task submission.

## Install

Use 64-bit Python 3.11 on Windows. From the repository root in PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r hardware/requirements.txt
```

For CAN feedback or commissioned motion, install the optional SDK and Windows CAN plugin from the pinned upstream sources.

```powershell
python -m pip install -r hardware/requirements-can.txt
```

The PiPER SDK is LGPL-3.0-only. The CAN plugin is MIT and its upstream package includes the vendor DLL. Install only a trusted compatible driver and follow the manufacturer's wiring and emergency-stop instructions. This repository contains no vendor DLLs. RealSense requires a supported USB connection. FFmpeg and FFprobe must be on PATH for recording. OpenSSH is needed only for optional recording upload.

Speech uses CPU faster-whisper in an isolated worker. On first use, faster-whisper downloads the `tiny.en` or `base` model from Hugging Face to its standard cache. For offline use, set `FLOWRUA_WHISPER_DIR` to a local directory containing CTranslate2 model folders `whisper-tiny-en` and `whisper-base`. Optionally set `FLOWRUA_ASR_PYTHON` to an alternate Python executable with faster-whisper and NumPy installed. Model weights are not included.

## Configure the model

Point the local environment at an OpenAI-compatible vision chat API. If it is on a Linux server, establish an SSH port forward in a separate terminal using your own SSH configuration. Replace the host and remote port with your deployment.

```powershell
ssh -N -L 18973:127.0.0.1:REMOTE_PORT user@your-server
$env:FLOWRUA_API_URL = 'http://127.0.0.1:18973/v1'
$env:FLOWRUA_MODEL = 'Qwen3.6-35B-A3B'
# Set FLOWRUA_API_KEY only if your endpoint requires it.
```

The endpoint must accept image input in chat completions. The launcher checks the advertised model with `GET /models`. For each finalized utterance the model receives text, a composed camera image and a task-state summary. Microphone audio remains local. The model returns an allowlisted intent, and the local controller selects the supported skill. No model response is executed as code.

## Preview and task interface

Enumerate connected RealSense devices without starting streams.

```powershell
python -c "import sys; sys.path.insert(0,'hardware'); from realsense_local import load_sdk,enumerate_devices; print(enumerate_devices(load_sdk()))"
```

Assign the fixed global and wrist cameras using their actual serials. The fixed camera must remain in its calibrated pose. The wrist view is a separate observation and is not a substitute for fixed-camera calibration.

```powershell
$env:FLOWRUA_GLOBAL_SERIAL = 'YOUR_GLOBAL_SERIAL'
$env:FLOWRUA_WRIST_SERIAL = 'YOUR_WRIST_SERIAL'
python hardware/monitor.py
```

The interface opens at [http://127.0.0.1:18635](http://127.0.0.1:18635). It shows paired RGB and depth views, speech controls and task progress. Start speech explicitly in the interface. Normal startup does not open CAN or authorize motor motion. Choose simulation mode to run the isolated MuJoCo worker, which also requires the repository's simulation dependencies and assets. Stop the process with Ctrl+C. For explicit command-line serial selection use `python hardware/monitor.py --global-serial SERIAL --wrist-serial SERIAL`.

An alternative launcher checks the configured model endpoint and starts the same monitor.

```powershell
python hardware/launch_rua.py
```

## Real station

The real execution path supports locally commissioned blue and yellow pick skills. A qualified operator must independently verify the fixture, calibration, tool center point, firmware, workspace, motion limits, trajectory and independent emergency stop. The code cannot validate the physical environment or certify safe operation. Never use estimated camera poses or simulated trajectories as a commissioned profile.

Use `hardware/points.template.json` to record six fixed-camera fit correspondences and three independent checks, in metres. Use measured points in the RealSense optical frame and PiPER base frame. Validate and save a new calibration file.

```powershell
python hardware/extrinsics.py path\to\measured-points.json path\to\calibration.json
```

The station loader expects the `piper.commissioned.v1` schema described by `hardware/piper_station.py`. It checks the robot and firmware identifiers, two serials, a commissioning record, measured TCP, calibration source and per-skill programs. Programs include measured start joints, complete continuous approach and lift paths, surface point, tolerance, lift threshold and gripper width and force values. Units are specified in the field names. No ready-to-run physical trajectory or private calibration is included.

Once a site-specific profile has been independently commissioned, the local operator can start the guarded station explicitly.

```powershell
python hardware/monitor.py --station-profile path\to\commissioned.json
```

This opens the exclusive CAN connection and checks firmware and live feedback. It does not enable drives or switch control modes. The interface can submit supported tasks only when the loaded profile, current feedback and camera observations agree. Pausing or cancelling prevents new segments from being sent. An already transmitted segment may still run, so keep the independent physical stop accessible. There is no automatic homing, retry or recovery motion. Recommission when the setup changes.

## Recording

For a third RealSense camera, configure its serial and start the recorder. It previews three feeds and records the global and side views when Start and Stop are pressed. The wrist view is preview-only. Audio is not recorded.

```powershell
$env:FLOWRUA_THIRD_SERIAL = 'YOUR_SIDE_SERIAL'
$env:FLOWRUA_RECORDINGS_DIR = 'C:\path\to\recordings'
python hardware/recording_studio.py
```

The recorder opens [http://127.0.0.1:18636](http://127.0.0.1:18636). Each completed session contains two MP4 files, a frame log and a manifest. To opt into uploading completed recordings, set `FLOWRUA_SSH_HOST` to a trusted SSH config alias and configure public-key authentication and a verified host key. Optionally set `FLOWRUA_SSH_KEY` to a key file. Uploads are staged and verified with SHA-256 on the Linux host. Local files remain available after upload. Without an SSH host, recordings stay local.

## Offline checks

```powershell
python -m pytest hardware -q
```

The tests use synthetic camera data and mocked transport. The recording integration test uses local FFmpeg when available. They do not certify hardware, calibrations, motion or remote model quality. For a read-only CAN snapshot, `hardware/feedback_report.py` requires an explicit channel, protocol and `--init-adapter`. Initializing the adapter can change the CAN controller state and normal CAN mode can acknowledge frames. Follow the manufacturer procedure and ensure exclusive ownership before using it.

## Source and scope

The hardware interface incorporates the Agilex PiPER SDK and Windows CAN plugin as optional external dependencies. The streaming gate and parser derive from the upstream PyRUA-Lean implementation, with [license notices](../THIRD_PARTY.md). The release contains source and synthetic tests, with runtime recordings, device identifiers and machine-specific calibration excluded.
