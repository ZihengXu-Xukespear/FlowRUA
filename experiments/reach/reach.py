"""CPU-only PiPER reach benchmark, using the released deterministic PPO actor.

Protocol adapted from vanstrong12138/Piper_rl (MIT, Khalil Lee 2025).
Keep the upstream sampler, observation, actuator scale and 5 mm criterion.
Use a deterministic physics-step budget in place of GUI/wall-clock termination.
"""

import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
UPSTREAM = Path(os.environ.get("FLOWRUA_PIPER_RL", HERE / ".local" / "Piper_rl")).expanduser().resolve()
ACTOR_SHA = "06cf6eeb3af29d58bf018d5f5c0ba8a835860231c4d808d2cb6761e22a5c9d36"
THRESHOLD_M = 0.005
STEPS = 2000


def require_upstream():
    if not (UPSTREAM / "xml" / "agilex_piper" / "scene.xml").is_file():
        raise FileNotFoundError(
            f"Piper_rl assets not found at {UPSTREAM}. Set FLOWRUA_PIPER_RL "
            "to the pinned Piper_rl checkout described in README.md."
        )


def actor():
    require_upstream()
    # Only read the six named tensor storages in this pinned zip. Never unpickle.
    raw = (UPSTREAM / "piper_ppo_reach_target.zip").read_bytes()
    if hashlib.sha256(raw).hexdigest() != ACTOR_SHA:
        raise ValueError("unrecognized checkpoint")
    with (
        ZipFile(io.BytesIO(raw)) as model,
        ZipFile(io.BytesIO(model.read("policy.pth"))) as net,
    ):
        assert net.read("archive/byteorder") == b"little"

        def tensor(idx, shape):
            return np.frombuffer(net.read(f"archive/data/{idx}"), "<f4").reshape(shape)

        layers = [
            (tensor(i, (h, w)), tensor(i + 1, (h,)))
            for i, h, w in ((1, 256, 9), (3, 128, 256), (9, 6, 128))
        ]

    def predict(obs):
        x = obs.astype(np.float32)
        for weight, bias in layers[:-1]:
            x = np.maximum(weight @ x + bias, 0)
        w, b = layers[-1]
        return np.clip(w @ x + b, -1, 1)

    return predict


class Reach:
    def __init__(self):
        require_upstream()
        self.model = mj.MjModel.from_xml_path(
            str(UPSTREAM / "xml/agilex_piper/scene.xml")
        )
        self.data = mj.MjData(self.model)
        self.predict = actor()
        self.ee = self.data.body("ee_center_body")
        self.ranges = self.model.jnt_range[:6]
        assert self.model.nu == 7 and self.model.nq == 8
        self.reset()

    def reset(self):
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:6] = 0
        mj.mj_forward(self.model, self.data)
        self.home = self.ee.xpos.copy()

    def sample(self, seed):
        rng = np.random.default_rng(seed)
        for _ in range(100000):
            point = rng.uniform([-0.5, -0.5, 0.05], [0.8, 0.5, 0.3])
            if (
                0.4 < np.linalg.norm(point - self.home) < 0.5
                and point[0] > 0.2
                and point[2] > 0.2
            ):
                return point.astype(np.float32)
        raise RuntimeError("no goal sampled")

    def step(self, goal):
        action = self.predict(np.concatenate([self.data.qpos[:6], goal]))
        bounds = self.ranges
        self.data.ctrl[:6] = (
            bounds[:, 0] + (action + 1) * 0.5 * (bounds[:, 1] - bounds[:, 0])
        ).astype(np.float32)
        mj.mj_step(self.model, self.data)
        # Match the original mj_step -> body.xpos observation convention.
        error = float(np.linalg.norm(self.ee.xpos - goal))
        if not np.isfinite(error) or not np.isfinite(self.data.qpos).all():
            raise RuntimeError("non-finite state")
        return error


def run(out: Path, seeds=range(15)):
    env = Reach()
    episodes = []
    for seed in seeds:
        env.reset()
        goal = env.sample(seed)
        min_error = float("inf")
        for n in range(1, STEPS + 1):
            error = env.step(goal)
            min_error = min(min_error, error)
            if error < THRESHOLD_M:
                break
        episodes.append(
            {
                "seed": seed,
                "target_m": goal.tolist(),
                "steps": n,
                "closest_mm": min_error * 1000,
                "final_mm": error * 1000,
                "success": error < THRESHOLD_M,
            }
        )
    report = {
        "policy": "Piper_rl PPO, NumPy deterministic actor",
        "sha256": ACTOR_SHA,
        "simulator": mj.__version__,
        "timestep_s": env.model.opt.timestep,
        "threshold_m": THRESHOLD_M,
        "max_steps": STEPS,
        "episodes": episodes,
        "successes": sum(r["success"] for r in episodes),
        "count": len(episodes),
    }
    out.mkdir(exist_ok=True, parents=True)
    (out / "reach.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"PiPER PPO reach: {report['successes']}/{len(episodes)}")
    for ep in episodes:
        print(ep["seed"], ep["steps"], round(ep["closest_mm"], 3), "mm")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "results")
    run(parser.parse_args().out)
