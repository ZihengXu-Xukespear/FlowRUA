# Simulation and evaluation

FlowRUA runs a MuJoCo contact simulation of a single PiPER arm. A vision-language model proposes action labels. The local controller validates each label and executes a closed-loop plan. Speech onset pauses updates and the latest final transcript can replace the unfinished plan. The simulator supplies object poses and contact forces. These privileged measurements do not establish physical-camera or real-robot performance.

## Install and replay offline

Use Python 3.12. From the repository root, on Windows PowerShell

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe manip/demo.py --case 03
.\.venv\Scripts\python.exe manip/demo.py --case all
.\.venv\Scripts\python.exe -m pytest -q
~~~

On Linux or macOS use python3.12 -m venv .venv and .venv/bin/python in place of the Windows interpreter. Add --viewer to the demo command for an interactive MuJoCo viewer. Rendering requires a working OpenGL display. Headless Linux installations may need MUJOCO_GL=egl for offscreen rendering.

The five replay fixtures contain recorded plan labels and event ticks. The demo integrates from reset and audits contact, placement and retreat. It does not open a microphone, contact a model, or connect to a robot. The bundled PiPER meshes and XML are checked against the pinned upstream lock when the model is built.

## Run with a vision-language model and speech

Install requirements-asr.txt in the same environment. Supply an OpenAI-compatible vision chat endpoint accepting base64 JPEG images and returning text. Set the following variables in the shell used to launch the program

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-asr.txt
$env:FLOWRUA_API_URL = "http://127.0.0.1:8000/v1"
$env:FLOWRUA_MODEL = "Qwen3.6-35B-A3B"
# Set FLOWRUA_API_KEY only if your endpoint requires a bearer token.
.\.venv\Scripts\python.exe manip/record.py 03
~~~

The model name must match the endpoint model ID. Keep credentials in environment variables. The endpoint receives the rendered scene and instruction. Select a trusted endpoint before sending any images. The local controller restricts model output to allowed labels.

record.py streams the bundled 48 kHz stereo PCM WAV clips through faster-whisper in 20 ms blocks. By default Whisper downloads tiny.en or base from Hugging Face on first use and uses its normal cache. To use local CTranslate2 models, set FLOWRUA_WHISPER_DIR to the parent of whisper-tiny-en and whisper-base. Set FLOWRUA_ASR_PYTHON to a separate Python executable if faster-whisper is installed in another environment. The default is the current interpreter. Set FLOWRUA_VOICE_DIR to override examples/voice. This entry point replays speech clips and does not open a microphone.

Generated runs go to out/live by default. Set FLOWRUA_RUNS_DIR to change that directory. Each case writes events, a trace and input images. To run the dual-view experiment and verify its traces

~~~powershell
.\.venv\Scripts\python.exe manip/dual_live.py base30
.\.venv\Scripts\python.exe manip/dual_verify.py 30
~~~

The global and wrist images in simulation use a fixed camera and a flange-mounted camera. Their poses in manip/dual_view.py are simulation assumptions. The --right-cm argument on dual_live.py selects 20, 30 or 40 cm right of the base. The default output directory is out/dual, overridable with FLOWRUA_DUAL_DIR. Verification expects all five cases.

## Evaluate and render

~~~powershell
.\.venv\Scripts\python.exe manip/interruption_sweep.py
.\.venv\Scripts\python.exe manip/outcome_sweep.py
~~~

Both commands use the five bundled event fixtures and replay three gating policies at nine interruption points per case. Each produces 135 rows in out/evaluation. Timing comes from recorded decisions. The outcome audit checks physical lift, support, placement, retreat and task-specific conditions. Set FLOWRUA_EVAL_DIR to override the output path.

For videos from a newly recorded single-view run, install FFmpeg with H.264 and AAC support and use a working OpenGL renderer

~~~powershell
.\.venv\Scripts\python.exe manip/cameras.py 03
.\.venv\Scripts\python.exe manip/movie.py 03
~~~

This creates a frame cache in the run directory and an MP4 in out/videos. Set FLOWRUA_VIDEO_DIR to change the video directory. dual_video.py --help describes the dual-view renderer. Additional probes in manip inspect recorded traces or query the configured model and require generated run outputs. These tools do not connect to physical actuators.

## Desk reconstruction

examples/desk_scene.json holds a geometry-only example for the approximate tabletop reconstruction. To inspect the offline contact trial and geometry sensitivity

~~~powershell
.\.venv\Scripts\python.exe manip/desk_trial.py examples/desk_scene.json
~~~

The reconstruction is an approximate simulation. Its camera measurements and object locations are not a calibrated robot workspace. Physical hardware requires the separately documented setup and commissioning.

The simulator uses MIT-licensed DVIDIA PiPER mechanics and the pinned MuJoCo Menagerie PiPER assets. The selected streaming parser and gate modules retain their Apache-2.0 notices. See the [third-party notices](../THIRD_PARTY.md).
