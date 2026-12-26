"""Independent read-only audit of speech-conditioned PiPER contact recordings."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("FLOWRUA_RUNS_DIR", Path(__file__).resolve().parents[1] / "out" / "live"))
MODEL = os.getenv("FLOWRUA_MODEL", "Qwen3.6-35B-A3B")
PADS = {"BLUE": (0.346, 0.112), "GREEN": (0.265, 0.015), "YELLOW": (0.369, -0.058)}
EXPECTED = {
    "01": (("BLUE", "YELLOW"), (("red", "YELLOW"),)),
    "02": (("YELLOW", "INSPECT YELLOW"), (("red", "YELLOW"),)),
    "03": (("BLUE", "STACK"), (("red", "STACK"),)),
    "04": (("GREEN", "SWAP"), (("red", "GREEN"), ("white", "YELLOW"), ("red", "BLUE"))),
    "05": (("BLUE", "YELLOW PRESS"), (("red", "YELLOW"),)),
}
WORDS = {
    "01": (
        "Move the red block to the blue pad",
        "Wait put it on the yellow pad instead",
    ),
    "02": (
        "Carry the red block to the yellow pad",
        "Hold it over the green pad for inspection then finish the delivery",
    ),
    "03": (
        "Put the red block on the blue pad",
        "Change of plan Stack it on the white block",
    ),
    "04": (
        "Move the red block to the green pad",
        "Now swap the red and white blocks Use green as a buffer",
    ),
    "05": (
        "Take the red block to the blue pad",
        "Use the yellow pad instead then press the green button",
    ),
}


def words(text):
    return re.findall(r"[a-z]+", text.lower())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def longest(mask):
    """Length of the longest contiguous true interval, in ticks."""
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    spans = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return int(spans.max(initial=0))


def audit(key):
    key = str(key).zfill(2)
    require(key in EXPECTED, f"unknown run {key}")
    folder = ROOT / key
    e = json.loads((folder / "events.json").read_text(encoding="utf-8"))
    with np.load(folder / "trace.npz", allow_pickle=False) as trace:
        d = {name: trace[name] for name in trace.files}
    require(
        e["key"] == key and e.get("done") is True, "run incomplete or identity mismatch"
    )
    dt = e["dt"]
    require(abs(dt - 0.02) < 1e-9, f"unexpected sampling interval {dt}")
    n = len(d["phase"])
    require(n > 50 and all(len(a) == n for a in d.values()), "trace lengths differ")
    require(
        e["frames"] == n // 2 and abs(e["duration"] - n * dt) < 1e-6,
        "duration mismatch",
    )
    for field in (
        "qpos",
        "qvel",
        "control",
        "tcp",
        "red",
        "white",
        "fingers",
        "button",
        "push",
        "lag",
    ):
        require(np.isfinite(d[field]).all(), f"nonfinite {field}")
    require(not d["table_hit"].any(), "finger/table collision detected")
    require(d["phase"][-1] == "done", "no terminal phase")

    speech = []
    for ident, expected in enumerate(WORDS[key], 1):
        events = [a for a in e["asr"] if a["id"] == ident]
        onsets = [a for a in events if a["type"] == "onset"]
        finals = [a for a in events if a["type"] == "final"]
        partials = [a for a in events if a["type"] == "partial"]
        require(
            len(onsets) == len(finals) == 1 and len(partials) >= 1,
            f"utterance {ident}: missing onset, partial or final",
        )
        onset, final = onsets[0], finals[0]
        require(
            onset["tick"] < final["tick"] and words(final["text"]) == words(expected),
            f"utterance {ident}: unexpected transcript {final['text']!r}",
        )
        for a in partials + finals:
            require(
                onset["tick"] <= a["tick"]
                and a["start_s"] < a["end_s"] <= a["tick"] * dt + 0.021,
                f"utterance {ident}: noncausal ASR result",
            )
            require(a.get("decode_s", -1) >= 0, "missing ASR decode timing")
        require(
            all(a["tick"] <= final["tick"] for a in partials),
            f"utterance {ident}: stale partial after final",
        )
        speech.append(
            {
                "text": final["text"],
                "onset_s": onset["tick"] * dt,
                "final_s": final["tick"] * dt,
                "partials": len(partials),
            }
        )

    turns = [t for t in e["turns"] if not t.get("rejected")]
    require(len(turns) == 2, "expected two accepted model turns")
    for ident, (turn, s, expected) in enumerate(
        zip(turns, speech, EXPECTED[key][0]), 1
    ):
        require(
            turn["id"] == ident and turn["model"] == MODEL, f"turn {ident}: model/ID"
        )
        require(
            turn["raw"].strip() == expected,
            f"turn {ident}: unexpected action {turn['raw']!r}",
        )
        require(
            turn["prompt"].endswith("New operator command: " + s["text"]),
            f"turn {ident}: model input differs from ASR final",
        )
        require(
            turn["sent"] * dt + 1e-6 >= s["final_s"]
            and turn["received"] >= turn["sent"]
            and turn["seconds"] > 0,
            f"turn {ident}: invalid timing",
        )
        digest = hashlib.sha256((folder / f"turn{ident}.jpg").read_bytes()).hexdigest()
        require(digest == turn["jpeg_sha256"], f"turn {ident}: image hash mismatch")

    cut = e["interrupt"]
    require(
        cut == round(speech[1]["onset_s"] / dt) and 0 < cut < n,
        "interruption does not match second speech onset",
    )
    phase = d["phase"][cut]
    require(
        phase in ("close", "lift", "transfer") and phase == e["interrupt_phase"],
        f"interrupted during unexpected phase {phase}",
    )
    require(
        d["item"][cut] == "red" and d["fingers"][cut, 0].min() > 0.01,
        "red block not held bilaterally at interruption",
    )
    require(
        d["paused"][cut : turns[1]["received"]].all(),
        "motion not paused until replacement plan",
    )
    if phase != "close":
        require(
            not d["table"][cut, 0] and d["red"][cut, 2] > 0.10,
            "interrupted transfer without suspended red block",
        )

    placements = []
    prior = 0
    for item, dest in EXPECTED[key][1]:
        retreat = np.flatnonzero(
            (d["phase"] == "retreat")
            & (d["item"] == item)
            & (d["dest"] == dest)
            & (np.arange(n) >= prior)
        )
        require(len(retreat) >= 15, f"{item} to {dest}: missing retreat")
        end = int(retreat[-1])
        idx = retreat[-15:]
        j = 0 if item == "red" else 1
        lifted = (
            (np.arange(n) >= prior)
            & (np.arange(n) < retreat[0])
            & (d["item"] == item)
            & np.isin(d["phase"], ["lift", "transfer", "inspect", "scanning", "lower"])
            & (d["fingers"][:, j].min(axis=1) > 0.01)
            & ~d["table"][:, j]
            & (d[item][:, 2] > 0.10)
        )
        require(
            longest(lifted) * dt >= 0.10,
            f"{item} to {dest}: no sustained bilateral airborne lift",
        )
        require(
            d["fingers"][idx, j].max() < 0.01,
            f"{item} to {dest}: still grasped after release",
        )
        if dest == "STACK":
            require(d["stack"][idx].all(), "stack contact not sustained")
            error = np.linalg.norm(
                d["red"][idx, :2] - d["white"][idx, :2], axis=1
            ).max()
            dz = d["red"][idx, 2] - d["white"][idx, 2]
            require(np.all((dz > 0.035) & (dz < 0.045)), "stack height incorrect")
        else:
            require(d["table"][idx, j].all(), f"{item} to {dest}: no table support")
            error = np.linalg.norm(d[item][idx, :2] - PADS[dest], axis=1).max()
        require(
            error < 0.015, f"{item} to {dest}: position error {error * 1000:.2f} mm"
        )
        require(
            np.linalg.norm(d["tcp"][end] - d[item][end]) > 0.07,
            f"{item} to {dest}: gripper did not retreat",
        )
        placements.append(
            {
                "item": item,
                "destination": dest,
                "max_xy_error_mm": round(error * 1000, 2),
                "airborne_bilateral_s": round(longest(lifted) * dt, 2),
            }
        )
        prior = end + 1

    extra = {}
    if key == "02":
        scan = (
            (d["phase"] == "scanning")
            & (d["fingers"][:, 0].min(axis=1) > 0.01)
            & ~d["table"][:, 0]
            & (d["red"][:, 2] > 0.15)
            & (np.linalg.norm(d["red"][:, :2] - PADS["GREEN"], axis=1) < 0.015)
        )
        seconds = longest(scan) * dt
        require(seconds >= 1.2, f"inspection hold too short: {seconds:.2f}s")
        extra["green_inspection_s"] = round(seconds, 2)
    if key == "03":
        require(d["stack"][-25:].all(), "stack not stable at end")
        extra["stack_contact_s"] = round(longest(d["stack"][-25:]) * dt, 2)
    if key == "05":
        pressed = (d["phase"] == "press") & (d["push"] > 0.1) & (d["button"] >= 0.006)
        require(pressed.any(), "no verified button press")
        require(
            abs(d["button"][-1]) < 0.001 and d["push"][-1] < 0.01,
            "button did not reset or finger still pressing",
        )
        extra.update(
            button_travel_mm=round(float(d["button"].max()) * 1000, 2),
            button_force_n=round(float(d["push"].max()), 2),
            button_final_mm=round(float(d["button"][-1]) * 1000, 3),
        )
    return {
        "run": key,
        "duration_s": e["duration"],
        "interrupt_phase": str(phase),
        "interrupt_s": cut * dt,
        "interrupt_finger_forces_n": d["fingers"][cut, 0].round(3).tolist(),
        "asr": speech,
        "actions": [t["raw"] for t in turns],
        "model_latency_s": [t["seconds"] for t in turns],
        "placements": placements,
        "max_loop_lag_s": float(d["lag"].max()),
        **extra,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", default=list(EXPECTED))
    args = parser.parse_args()
    failed = False
    for key in args.runs:
        try:
            print(json.dumps(audit(key), ensure_ascii=False, indent=2))
        except (ValueError, KeyError, OSError, IndexError) as exc:
            print(f"{key}: FAIL: {exc}")
            failed = True
    raise SystemExit(int(failed))
