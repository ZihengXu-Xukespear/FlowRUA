"""Contact manipulation on the pinned PiPER model, using DVIDIA's pose servo."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for directory in ("vendor", "films", "hardware"):
    sys.path.insert(0, str(ROOT / directory))

import mujoco as mj
import numpy as np
from dvidia_training import reference_sim, robot_profiles
from dvidia_training.piper_task import PiperTaskConfig, PiperTaskEnv, _asset_root
from ik import solve

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "assets"
PADS = {"BLUE": (0.346, 0.112), "GREEN": (0.265, 0.015), "YELLOW": (0.369, -0.058)}
COLORS = {
    "BLUE": [0.08, 0.39, 0.97, 1],
    "GREEN": [0.04, 0.77, 0.48, 1],
    "YELLOW": [1, 0.69, 0.055, 1],
}
GEOM = mj.mjtGeom
ARM_INIT = [0.0, 1.57, -1.3485, 0.0, 0.0, 0.0, 0.035, -0.035]
START = {
    "01": (0.29, -0.104),
    "02": (0.318, 0.121),
    "03": (0.295, -0.083),
    "04": PADS["YELLOW"],
    "05": (0.294, -0.122),
}
WHITE = {"03": PADS["GREEN"], "04": PADS["BLUE"]}


def build(key, dual=False):
    item, blobs = robot_profiles._payload("piper", _asset_root(ASSETS))
    spec = reference_sim._spec(blobs, item["folder"], item["model"])
    spec.option.timestep = 0.001
    spec.body("link6").add_site(
        name="piper_task_tcp",
        pos=[0, 0, 0.12003],
        size=[0.003, 0, 0],
        rgba=[0, 0, 0, 0],
    )
    w = spec.worldbody
    w.add_geom(
        name="task_floor",
        type=GEOM.mjGEOM_PLANE,
        size=[2, 2, 0.1],
        rgba=[0.11, 0.15, 0.19, 1],
    )
    w.add_geom(
        name="task_table",
        type=GEOM.mjGEOM_BOX,
        pos=[0.38, 0, 0.038],
        size=[0.17, 0.22, 0.022],
        rgba=[0.27, 0.32, 0.39, 1],
    )
    for color, (x, y) in PADS.items():
        if key == "05" and color == "GREEN":
            w.add_geom(
                name="collar",
                type=GEOM.mjGEOM_CYLINDER,
                pos=[x, y, 0.069],
                size=[0.034, 0.009, 0],
                rgba=[0.09, 0.10, 0.13, 1],
            )
            btn = w.add_body(name="button", pos=[x, y, 0.088])
            btn.add_joint(
                name="plunger",
                type=mj.mjtJoint.mjJNT_SLIDE,
                axis=[0, 0, 1],
                limited=True,
                range=[-0.010, 0],
                stiffness=510,
                damping=3,
            )
            btn.add_geom(
                name="cap",
                type=GEOM.mjGEOM_CYLINDER,
                size=[0.027, 0.008, 0],
                mass=0.027,
                rgba=COLORS[color],
            )
            spec.geom("collar").contype = 0
            spec.geom("collar").conaffinity = 0
            continue
        for j, (size, z, col) in enumerate(
            [
                (0.041, 0.06012, COLORS[color]),
                (0.0375, 0.06030, [v * 0.52 for v in COLORS[color][:3]] + [1]),
                (0.0345, 0.06050, COLORS[color]),
            ]
        ):
            w.add_geom(
                name=f"{color}_{j}",
                type=GEOM.mjGEOM_BOX,
                pos=[x, y, z],
                size=[size, size, 0.00009],
                rgba=col,
                contype=0,
                conaffinity=0,
            )
    for name, xy, clr in [
        ("red", START[key], [0.95, 0.08, 0.055, 1]),
        ("white", WHITE.get(key), [0.99, 0.97, 0.91, 1]),
    ]:
        if xy is None:
            continue
        box = w.add_body(name=name, pos=[*xy, 0.082])
        box.add_freejoint(name=name + "_free")
        box.add_geom(
            name=name + "_geom",
            type=GEOM.mjGEOM_BOX,
            size=[0.020, 0.020, 0.020],
            mass=0.04,
            friction=[1.05, 0.005, 0.0001],
            priority=1,
            condim=4,
            rgba=clr,
        )
    if dual:
        from dual_view import attach_cameras

        attach_cameras(spec)
    model = spec.compile()
    assert model.nu == 7 and model.neq == 1 and not model.nmocap
    return model


class Bench(PiperTaskEnv):
    def __init__(self, key, dual=False, *, model=None, initial=None):
        self.key = key
        self.model = build(key, dual=dual) if model is None else model
        self.config = PiperTaskConfig()
        self.data = mj.MjData(self.model)
        m, d = self.model, self.data
        self.tcp = m.site("piper_task_tcp").id
        self.objects = ["red"] + (["white"] if key in WHITE else [])
        self.oid = {k: m.body(k).id for k in self.objects}
        self.fingers = [m.body(b).id for b in ("link7", "link8")]
        self.button = m.body("button").id if key == "05" else -1
        self.table = m.geom("task_table").id
        self.ready, self.done = True, False
        start = ARM_INIT if initial is None else initial
        d.qpos[:8] = start
        d.ctrl[:] = start[:7]
        mj.mj_forward(m, d)
        mj.mj_step(m, d, nstep=500)
        mj.mj_forward(m, d)
        self.contacts()
        self.ticks = 0
        self.scratch = mj.MjData(m)
        self.ref = None

    def xyz(self, item="red"):
        return self.data.xpos[self.oid[item]].copy()

    def tip(self):
        return self.data.site_xpos[self.tcp].copy()

    def rotation(self):
        return self.data.site_xmat[self.tcp].reshape(3, 3).copy()

    def contacts(self):
        m, d = self.model, self.data
        self.forces = {k: np.zeros(2) for k in self.objects}
        self.support = {k: False for k in self.objects}
        self.stack = False
        self.btn_force = 0.0
        self.travel = 0.0 if self.button < 0 else -float(d.joint("plunger").qpos[0])
        self.table_hit = False
        for i, c in enumerate(d.contact):
            a, b = int(c.geom1), int(c.geom2)
            pair = {int(m.geom_bodyid[a]), int(m.geom_bodyid[b])}
            f = np.zeros(6)
            mj.mj_contactForce(m, d, i, f)
            if f[0] <= 0.01:
                continue
            if self.table in (a, b) and pair.intersection(self.fingers):
                self.table_hit = True
            if self.button in pair and pair.intersection(self.fingers):
                self.btn_force += float(f[0])
            for k, idx in self.oid.items():
                if idx not in pair:
                    continue
                if self.table in (a, b):
                    self.support[k] = True
                for j, finger in enumerate(self.fingers):
                    if finger in pair:
                        self.forces[k][j] += f[0]
            if len(self.objects) > 1 and set(self.oid.values()) == pair:
                self.stack = True

    def advance(self, goal=None, orientation=None, jaw=None):
        d, m = self.data, self.model
        if goal is not None:
            ref = np.r_[goal, orientation]
            if self.ref is None or np.linalg.norm(ref - self.ref) > 0.00045:
                self.ref = ref
                self.origin = d.ctrl[:6].copy()
                self.end, _cost = solve(
                    m, self.scratch, self.tcp, self.origin, goal, orientation
                )
                self.duration = max(
                    0.56, 1.875 * np.max(np.abs(self.end - self.origin)) / 1.42
                )
                self.t = 0.0
            self.t += 0.02
            u = min(self.t / self.duration, 1.0)
            alpha = u**3 * (10 - 15 * u + 6 * u * u)
            targets = np.r_[self.origin + (self.end - self.origin) * alpha, jaw]
        else:
            targets = d.ctrl.copy()
        rate = np.array([0.0015] * 6 + [0.00005])
        for _ in range(20):
            d.ctrl[:] += np.clip(targets - d.ctrl, -rate, rate)
            mj.mj_step(m, d)
        mj.mj_forward(m, d)
        self.ticks += 1
        self.contacts()
        if not np.isfinite(d.qpos).all() or any(w.number for w in d.warning):
            raise RuntimeError("invalid contact simulation")
