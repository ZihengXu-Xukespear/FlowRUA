"""Closed-loop joint servo primitives selected by a replacement high-level plan."""

import mujoco as mj
import numpy as np

from bench import PADS, WHITE

DOWN = (0.0, 0.0, 1.0, 0.0)
UP = (float(np.cos(5 * np.pi / 12)), 0.0, float(np.sin(5 * np.pi / 12)), 0.0)
OPEN = 0.035
CLOSED = 0.0


def vec(xy, z):
    return np.asarray([*xy, z], float)


def legal_labels(b):
    labels = ["BLUE", "YELLOW"]
    if b.key != "05":
        labels.extend(["GREEN", "INSPECT BLUE", "INSPECT YELLOW"])
    if "white" in b.objects:
        labels.append("STACK")
    if b.key == "04":
        labels.append("SWAP")
    if b.key == "05":
        labels.extend(["YELLOW PRESS", "BLUE PRESS"])
    # A pad occupied by white is not a landing zone. STACK targets its top
    # surface explicitly. SWAP frees its destinations in the required order.
    if "white" in b.objects:
        xy = b.xyz("white")[:2] if hasattr(b, "xyz") else WHITE[b.key]
        occupied = {
            name
            for name, pad in PADS.items()
            if np.linalg.norm(np.subtract(xy, pad)) < 0.05
        }
        labels = [name for name in labels if name.split()[-1] not in occupied]
        if "SWAP" in labels and "BLUE" not in occupied:
            labels.remove("SWAP")
    return labels


def safe_plan(raw, b):
    if not isinstance(raw, str):
        raise ValueError("Expected action text")  # noqa: TRY004 - uniform action rejection contract
    actions = raw.strip().upper().split()
    if " ".join(actions) not in legal_labels(b):
        raise ValueError(raw)
    if actions[0] == "SWAP" and len(actions) == 1:
        return [("red", "GREEN"), ("white", "YELLOW"), ("red", "BLUE")]
    goal = actions[1] if actions[0] == "INSPECT" else actions[0]
    moves = [("red", goal)]
    if "PRESS" in actions:
        moves.append(("button", "PRESS"))
    return moves


class Plan:
    def __init__(self, b):
        self.b = b
        self.phase = "idle"
        self.age = 0
        self.item = "red"
        self.dest = ""
        self.todo = []
        self.scan = False
        self.offset = None
        self.history = []
        self.anchor = None
        self.done = False
        self.button_max = 0.0
        self.held = None
        self.last_retarget = None

    def new(self, state):
        self.phase, self.age = state, 0
        self.history.append([self.b.ticks, state, self.item, self.dest])

    def accept(self, raw):
        moves = safe_plan(raw, self.b)
        item, dest = moves[0]
        if self.phase != "idle":
            if item != self.item or self.phase not in {"close", "lift", "transfer"}:
                raise ValueError(f"Cannot retarget {self.item} during {self.phase}")
            if len(moves) == 3 and any(row[1] == "release" for row in self.history):
                raise ValueError("Swap assumes the original two-block layout")
        self.scan = "INSPECT" in raw.upper().split()
        self.todo = moves[1:]
        if self.phase == "idle":
            self.item, self.dest = item, dest
            self.new("approach")
        else:
            self.last_retarget = self.dest
            self.dest = dest
            if self.phase == "transfer":
                self.new("inspect" if self.scan else "transfer")

    def landing_orientation(self):
        # For the outer stack, a vertical approach at the extra cube height
        # saturates joint 5. Tilt five degrees toward +X for the landing.
        if self.dest == "STACK" and self.b.xyz("white")[0] > 0.33:
            half = np.deg2rad(5.0) / 2
            return (np.sin(half), 0.0, np.cos(half), 0.0)
        return DOWN

    def destination(self):
        if self.dest == "STACK":
            return self.b.xyz("white") + np.array([0.0, 0.0, 0.040])
        return vec(PADS[self.dest], 0.08)

    def step(self, paused=False):
        b = self.b
        if paused or self.phase in ("idle", "done"):
            b.advance()
            return
        self.age += 1
        p = self.phase
        if self.age > 185:
            raise RuntimeError(
                f"{p} timeout, {b.tip()} {b.xyz()} {b.forces} {b.travel}"
            )
        tip = b.tip()
        obj = b.xyz(self.item) if self.item in b.objects else None
        orient = (
            UP
            if p
            in (
                "approach",
                "lift",
                "transfer",
                "retreat",
                "inspect",
                "scanning",
                "aim",
                "retract",
            )
            else DOWN
        )
        if p in ("lower", "touch", "release"):
            orient = self.landing_orientation()
        jaw = OPEN
        quat, delta = np.empty(4), np.empty(3)
        mj.mju_mat2Quat(quat, b.rotation().ravel())
        mj.mju_subQuat(delta, np.array(orient), quat)
        aligned = np.linalg.norm(delta) < (0.25 if orient == UP else 0.12)
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, np.array(orient))
        off = (
            rot.reshape(3, 3) @ self.offset if self.offset is not None else np.zeros(3)
        )

        def near(goal, tol=0.006):
            return np.linalg.norm(tip - goal) < tol and aligned

        if p == "approach":
            goal = obj + [0, 0, 0.108]
            if near(goal):
                self.anchor = obj + [0, 0, 0.002]
                self.new("descend")
        elif p == "descend":
            goal = self.anchor
            if near(goal, 0.0018):
                self.new("close")
        elif p == "close":
            goal, jaw = self.anchor, CLOSED
            if min(b.forces[self.item]) > 0.01 and self.age >= 33:
                self.offset = b.rotation().T @ (obj - tip)
                self.held = self.item
                self.new("lift")
        elif p == "lift":
            goal, jaw = self.anchor + [0, 0, 0.108], CLOSED
            if near(goal) and obj[2] > 0.14:
                self.new("inspect" if self.scan else "transfer")
        elif p in ("inspect", "scanning"):
            goal, jaw = vec(PADS["GREEN"], 0.184) - off, CLOSED
            if p == "inspect" and near(goal):
                self.new("scanning")
            if p == "scanning" and self.age >= 80:
                self.scan = False
                self.new("transfer")
        elif p == "transfer":
            goal, jaw = self.destination() - off + [0, 0, 0.105], CLOSED
            if near(goal):
                self.new("lower")
        elif p == "lower":
            goal, jaw = self.destination() - off + np.array([0.0, 0.0, 0.009]), CLOSED
            if near(goal, 0.0035):
                self.touch = tip + (self.destination() - obj) - [0, 0, 0.0015]
                self.new("touch")
        elif p == "touch":
            goal, jaw = self.touch, CLOSED
            supported = b.stack if self.dest == "STACK" else b.support[self.item]
            if (
                supported
                and np.linalg.norm(obj - self.destination()) < 0.018
                and near(goal, 0.009)
            ):
                self.new("release")
        elif p == "release":
            goal = self.touch
            if self.age >= 35 and max(b.forces[self.item]) < 0.01:
                self.held = None
                self.new("retreat")
        elif p == "retreat":
            goal = self.destination() + [0, 0, 0.113]
            if near(goal):
                if self.todo:
                    self.item, self.dest = self.todo.pop(0)
                    self.offset = None
                    self.new("aim" if self.item == "button" else "approach")
                else:
                    self.done = True
                    self.new("done")
        elif p == "aim":
            goal, jaw = vec(PADS["GREEN"], 0.18), 0.003
            if near(goal) and self.age >= 35:
                self.new("press")
        elif p == "press":
            goal, jaw = vec(PADS["GREEN"], 0.1015), 0.003
            if b.btn_force > 0.1 and b.travel >= 0.006:
                self.button_max = b.travel
                self.new("retract")
        elif p == "retract":
            goal = vec(PADS["GREEN"], 0.186)
            if near(goal):
                self.done = True
                self.new("done")
        else:
            raise ValueError(p)
        b.advance(goal, orient, jaw)
