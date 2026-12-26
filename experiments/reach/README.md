# PiPER reach-only study

This optional CPU simulation study preserves the earlier reach and streaming-redirection experiment. The primary FlowRUA contact demo lives in manip/demo.py.

## Setup

Install the repository's existing development dependencies from its root using Python 3.12. Then clone the external Piper_rl repository into the ignored local directory and check out the pinned revision.

~~~powershell
git clone https://github.com/vanstrong12138/Piper_rl.git experiments/reach/.local/Piper_rl
git -C experiments/reach/.local/Piper_rl checkout c7f9f9800798deb4582344ad7eb0cbdf1f737bd8
$env:FLOWRUA_PIPER_RL = (Resolve-Path experiments/reach/.local/Piper_rl).Path
~~~

If an existing checkout is already available, set FLOWRUA_PIPER_RL to its absolute path after verifying the revision. The code checks the SHA-256 of the PPO ZIP before reading its named tensor arrays. No Python pickle is deserialized.

## Run

From the repository root in PowerShell, using the existing virtual environment.

~~~powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe experiments/reach/reach.py
.\.venv\Scripts\python.exe experiments/reach/duplex.py
.\.venv\Scripts\python.exe experiments/reach/redirect_eval.py
.\.venv\Scripts\python.exe -m pytest -q experiments/reach/test_bridge.py
~~~

On Linux or macOS substitute .venv/bin/python. Use --out PATH to choose a different result directory for the three scripts. The tests include a loopback SSE server with scripted responses.

The reach benchmark uses 15 fixed seeds, a 5 mm success threshold and a 2,000-step budget. The redirect benchmark switches targets after 100 steps. The original actor and target coordinates come from Piper_rl and the simulator. These tests do not measure camera perception, grasping, speech, physical safety or real-robot success. A valid protocol transition does not imply the new target was reached.

## Optional streaming endpoint

duplex.py runs a scripted stream by default. Its optional --port argument requests a compatible locally hosted PyRUA-Coder-1.0 endpoint at http://127.0.0.1:PORT/v1/chat/completions. Set FLOWRUA_REACH_API_KEY if that server requires a bearer token. The included image and pose fixtures correspond to the fixed demo seeds. The endpoint must support image input and streamed XML tool-call text. Availability and authorization for model weights are the operator's responsibility. The live endpoint was not used to validate this release.

## Attribution

Piper_rl is MIT licensed. The selected PyRUA-Lean parser, gate and steering modules are Apache-2.0 licensed and shared from the repository's vendor directory. See licenses/ for the upstream license and notice files. The simulation-only observation fixtures are included for the optional streamed endpoint.
