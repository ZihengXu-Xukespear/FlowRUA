<p align="center">
  <a href="https://zihengxu-xukespear.github.io/research/rua/"><img src="assets/flowrua.png" width="100%" alt="FlowRUA — Full-duplex robot control with streaming speech"></a>
</p>

<p align="center">
  <a href="https://zihengxu-xukespear.github.io/"><strong>Ziheng Xu</strong></a> · South China University of Technology
</p>
<p align="center">
  <a href="https://zihengxu-xukespear.github.io/research/rua/"><b>Project page</b></a> &nbsp; · &nbsp;
  <a href="#quick-start"><b>Quick start</b></a> &nbsp; · &nbsp;
  <a href="docs/hardware.md"><b>Real robot</b></a> &nbsp; · &nbsp;
  <a href="assets/architecture.pdf"><b>Architecture PDF</b></a> &nbsp; · &nbsp;
  <a href="README.zh-CN.md"><b>中文指南</b></a>
</p>

> **“Wait, take the pen out first.”** A correction can arrive while the arm is already reaching. FlowRUA listens during motion, pauses the current plan at speech onset and uses the completed instruction to decide what to do next.

## On the physical PiPER

<table>
<tr>
  <th width="50%">Clear the tray first</th>
  <th width="50%">Reverse the order</th>
</tr>
<tr>
  <td><a href="https://zihengxu-xukespear.github.io/assets/rua/pen.mp4"><img width="100%" src="assets/pen.gif" alt="PiPER takes the pen out of the tray and moves the green block into it."></a></td>
  <td><a href="https://zihengxu-xukespear.github.io/assets/rua/order.mp4"><img width="100%" src="assets/order.gif" alt="PiPER returns the blue cube, places the green block first and then adds the blue cube."></a></td>
</tr>
<tr>
  <td>“Put the green block in the tray.”<br><strong>“Wait, take the pen out first.”</strong><br><br><a href="https://zihengxu-xukespear.github.io/assets/rua/pen.mp4">▶ Watch with audio · 0:50</a></td>
  <td>“Put the blue cube in the tray.”<br><strong>“Wait, green first, then blue.”</strong><br><br><a href="https://zihengxu-xukespear.github.io/assets/rua/order.mp4">▶ Watch with audio · 1:06</a></td>
</tr>
</table>

[Watch both clips with English or Chinese captions](https://zihengxu-xukespear.github.io/research/rua/#demo). These accelerated previews show physical motion. We added Mandarin narration after filming to illustrate the corrections. The second full video plays at 0.75× speed. The clips do not measure live speech latency.

## Quick start

Run a contact simulation on a CPU with **Python 3.12**. The repository includes the PiPER meshes and five compact event logs. This path needs no GPU, model server, microphone or arm.

```bash
git clone https://github.com/ZihengXu-Xukespear/FlowRUA.git
cd FlowRUA
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-sim.txt
python manip/demo.py
```

<details>
<summary><b>Windows PowerShell</b></summary>

```powershell
git clone https://github.com/ZihengXu-Xukespear/FlowRUA.git
cd FlowRUA
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-sim.txt
.\.venv\Scripts\python.exe manip/demo.py
```

Use `.\.venv\Scripts\python.exe` in place of `python` below if the environment is not activated.
</details>

The default case starts a delivery to the blue pad. At **9.92 s** in simulated time, speech interrupts the transfer. At **14.08 s**, the controller accepts `STACK` and places the red block on the white one. Look for **`Physical audit: PASS`**. The replay reuses recorded decisions and timestamps. MuJoCo computes the motion, contacts and object poses from reset.

```bash
python manip/demo.py --case 03 --viewer  # Watch the stack in a desktop OpenGL window
python manip/demo.py --case all          # Check all five tasks headlessly
```

## Five ways to change a task

Click any frame for the full simulation with speech and captions. The [interactive player](https://zihengxu-xukespear.github.io/research/rua/#simulation) also lets you jump to speech onset, the final transcript, the model reply and task completion.

<table>
<tr>
  <td width="20%" align="center"><a href="https://zihengxu-xukespear.github.io/assets/rua/01.mp4"><img src="assets/01.jpg" alt="Watch case 01, Redirect"><br><b>01 · Redirect</b></a></td>
  <td width="20%" align="center"><a href="https://zihengxu-xukespear.github.io/assets/rua/02.mp4"><img src="assets/02.jpg" alt="Watch case 02, Inspect"><br><b>02 · Inspect</b></a></td>
  <td width="20%" align="center"><a href="https://zihengxu-xukespear.github.io/assets/rua/03.mp4"><img src="assets/03.jpg" alt="Watch case 03, Stack"><br><b>03 · Stack</b></a></td>
  <td width="20%" align="center"><a href="https://zihengxu-xukespear.github.io/assets/rua/04.mp4"><img src="assets/04.jpg" alt="Watch case 04, Swap"><br><b>04 · Swap</b></a></td>
  <td width="20%" align="center"><a href="https://zihengxu-xukespear.github.io/assets/rua/05.mp4"><img src="assets/05.jpg" alt="Watch case 05, Press"><br><b>05 · Press</b></a></td>
</tr>
</table>

| Case | What changes during execution |
| --- | --- |
| 01 | The fingers are closing. Keep the grasp and redirect the block to the yellow pad. |
| 02 | Pause over green for inspection, then finish the original delivery. |
| 03 | Replace a pad destination with the top of another block. |
| 04 | Exchange two blocks using a spare pad as temporary storage. |
| 05 | Deliver to a different pad and press a spring-loaded button after release. |

## How FlowRUA works

[![FlowRUA architecture with speech, paired RGB-D views, intent revision, actuator feedback and a PiPER example](assets/architecture.png)](assets/architecture.pdf)

<p align="center"><a href="assets/architecture.pdf">Zoomable PDF</a> &nbsp; · &nbsp; <a href="assets/architecture.pptx">Editable PowerPoint</a> &nbsp; · &nbsp; <a href="https://zihengxu-xukespear.github.io/research/rua/#method">Detailed method</a></p>

1. **Listen during motion.** The [speech worker](manip/ears.py) consumes 20 ms audio blocks. Speech onset interrupts the current plan. Partial transcripts update the display. Only a final transcript can request a new skill.
2. **Keep the current grasp.** In [simulation](manip/policy.py), the controller holds its last joint and finger targets. Physics continues to advance, so a held object can move under gravity or slip.
3. **Choose a legal revision.** The [planner](manip/planner.py) sends the instruction, a scene image and task state to a vision-language model. Local code checks the returned label against the active object, occupied destinations and current phase. A swap expands into three moves.
4. **Verify the outcome.** The [simulation audit](manip/outcome_sweep.py) checks two-finger contact, lift, support, release and retreat. The [physical dispatcher](hardware/task_real.py) uses measured station programs and feedback. An interrupted physical move needs a state check before another can begin.

The two camera inputs in the figure come from a separate global and wrist camera check. The three timeline frames come from the narrated order-change video.

## Run the speech and vision pipeline

Use a trusted image-capable server with an OpenAI-compatible `/v1/chat/completions` endpoint. Set the model ID to the name your server advertises. The example uses a local port that can be forwarded to a Linux inference server.

```bash
python -m pip install -r requirements-asr.txt
export FLOWRUA_API_URL=http://127.0.0.1:18973/v1
export FLOWRUA_MODEL=Qwen3.6-35B-A3B
python manip/record.py 03
```

This run feeds [two English utterances](examples/voice/transcripts.txt) into local Whisper and makes new model requests. The first run may download the ASR model. The vision service receives the selected image, recognized text and task state. Set `FLOWRUA_API_KEY` in your shell only if needed. No model weights or service credentials are bundled.

The public [HTTP client](films/brain.py) replaces the session service used for the original runs. The [original WebSocket client](films/session_brain.py) is included for reference. Routes, response times and selected labels can vary across servers. See the [simulation guide](docs/simulation.md) for dual-view runs, rendering and replay checks.

## Run the PiPER workstation

The Windows workstation handles the microphone, RealSense cameras, browser interface and optional CAN feedback. A Linux host can serve the model through an SSH tunnel. Start with the camera monitor in a separate PowerShell environment.

```powershell
py -3.11 -m venv .venv-hw
.\.venv-hw\Scripts\python.exe -m pip install -r hardware/requirements.txt
$env:FLOWRUA_GLOBAL_SERIAL = 'YOUR_FIXED_CAMERA_SERIAL'
$env:FLOWRUA_WRIST_SERIAL = 'YOUR_WRIST_CAMERA_SERIAL'
.\.venv-hw\Scripts\python.exe hardware/monitor.py
```

Open [the monitor](http://127.0.0.1:18635/) after supplying the two actual serial numbers. The [hardware guide](docs/hardware.md) covers discovery, microphone input, model forwarding, the optional third-camera recorder, CAN, calibration and commissioning.

**Hardware scope.** Default launch leaves CAN closed. The physical executor supports commissioned blue and yellow pick skills. It requires a local calibration and validated trajectories for the specific installation. The narrated examples illustrate longer tasks and do not ship as executable motion programs.

## Reproduce the timing comparison

```bash
python manip/interruption_sweep.py
python manip/outcome_sweep.py
```

Each script evaluates three pause rules at the same **45 interruption points** across five simulated tasks. The runs hold model decisions and timing fixed. This isolates when the controller pauses. It does not estimate general success on unseen instructions or physical hardware.

| Pause rule | Grip held at reply ↑ | Release started ↓ | Revised task completed ↑ | Median block travel ↓ |
| --- | ---: | ---: | ---: | ---: |
| Model reply | 18/45 | 35/45 | 0/45 | 366.8 mm |
| Final transcript | 27/45 | 22/45 | 0/45 | 358.5 mm |
| **Speech onset** | **45/45** | **0/45** | **45/45** | **9.3 mm** |

Block travel is measured from speech onset to the planner reply. In these replays the delayed rules crossed the controller’s revision window. [Interruption records](https://zihengxu-xukespear.github.io/assets/rua/interruptions.csv) · [Task outcomes](https://zihengxu-xukespear.github.io/assets/rua/outcomes.csv)

The [earlier reach-only experiment](experiments/reach/README.md) has its own setup and optional PPO checkpoint.

## Development and credits

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Rendering tests require generated frame caches. Two optional hardware checks require the PiPER SDK or `python-can`. The [hardware guide](docs/hardware.md) describes the separate driver environment.

FlowRUA’s original code is released under the [MIT License](LICENSE). The runtime uses selected components from [PyRUA-Lean](https://github.com/DAGroup-PKU/PyRUA-Lean), [DVIDIA](https://github.com/Dvidia-Inference/dvidia-training) and [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie). See [third-party notices](THIRD_PARTY.md) for revisions, licenses and attribution.
