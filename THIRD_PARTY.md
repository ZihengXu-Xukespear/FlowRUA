# Third-party software and models

The [MIT license](LICENSE) covers the original FlowRUA source code. The following components retain their own copyrights and terms. The project videos and narration document the experiments. They are separate from the software license.

| Component | Role and pinned source | License in this repository |
| --- | --- | --- |
| PyRUA-Lean | [e5b83b2](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/e5b83b2c1d096893a8d79ffa39f1c30038a8143e) · Selected steering, release gate, parser and support modules in [vendor/pyrualean](vendor/pyrualean). Package initialization is limited to the bundled subset. | [Apache-2.0](vendor/pyrualean/LICENSE) · [NOTICE](vendor/pyrualean/NOTICE) |
| DVIDIA Training | [c9a7258](https://github.com/Dvidia-Inference/dvidia-training/tree/c9a72584b4f35c38ad2616894f56da719bba0182) · Contact environment, reference simulation and robot profile helpers in [vendor/dvidia_training](vendor/dvidia_training). | [MIT](vendor/dvidia_training/LICENSE) |
| PiPER model by RosenYin | [MuJoCo Menagerie 0059d43](https://github.com/google-deepmind/mujoco_menagerie/tree/0059d4335f8156206f63a35662313385f7ad6d74/agilex_piper) · XML, meshes and model documentation under [assets/agilex_piper](assets/agilex_piper). | [MIT](assets/agilex_piper/LICENSE) |
| Piper_rl by Khalil Lee | [c7f9f98](https://github.com/vanstrong12138/Piper_rl/tree/c7f9f9800798deb4582344ad7eb0cbdf1f737bd8) · Protocol used in the optional [reach study](experiments/reach/README.md). Its external policy checkpoint is not bundled. | [MIT](experiments/reach/licenses/Piper_rl-MIT.txt) |

## Optional hardware dependencies

The [Windows CAN requirements](hardware/requirements-can.txt) reference [pyAgxArm](https://github.com/agilexrobotics/pyAgxArm/tree/d90e234ba8e408cfa964b38aa9120b3131fc9f85) and [python-can-agx-cando](https://github.com/agilexrobotics/python-can-agx-cando/tree/fbd76e5c3e6b6d9b30eeb0610c5b595994d8ad94). The feedback decoder follows the [PiPER SDK](https://github.com/agilexrobotics/piper_sdk/tree/b847e5393a7ce6ff8508d713eca7bdd3a42421b4). Install hardware packages and drivers separately under their upstream terms. This repository contains no vendor driver binaries.

## Inference

The default model ID identifies the service used for the demonstrations. Users supply their own image-capable model endpoint. Whisper weights are loaded separately by faster-whisper. The optional [session transport](films/session_brain.py) uses the original gateway protocol and requires a matching WebSocket service. The default HTTP transport has no dependency on that service.
