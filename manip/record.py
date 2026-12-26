"""Record five real-time, speech-conditioned PiPER contact runs, without a transcript input."""

import asyncio
import json
import os
from pathlib import Path
import sys
import time
import wave

import numpy as np

from bench import HERE, PADS, Bench
from ears import Ears
from planner import Brain, choose
from policy import Plan, legal_labels
from view import View

sys.path.insert(0, str(HERE.parent / "vendor"))
from pyrualean.skydive.reflex import SteeringChannel
from pyrualean.skydive.safety import ReleaseGate

# Which robot phase and tick should start playback of the second utterance.
WHEN = {
    "01": ("close", 20),
    "02": ("transfer", 25),
    "03": ("transfer", 23),
    "04": ("lift", 11),
    "05": ("transfer", 26),
}
RUNS = Path(os.environ.get("FLOWRUA_RUNS_DIR", HERE.parent / "out" / "live"))
VOICE = Path(os.environ.get("FLOWRUA_VOICE_DIR", HERE.parent / "examples" / "voice"))


def wav(name):
    with wave.open(str(VOICE / f"{name}.wav"), "rb") as f:
        assert (f.getframerate(), f.getsampwidth(), f.getnchannels()) == (48000, 2, 2)
        a = np.frombuffer(f.readframes(f.getnframes()), "<i2").reshape(-1, 2)
        return np.pad(a, ((0, -len(a) % 960), (0, 0))).reshape(-1, 960, 2)


def snapshot(b, plan, paused, delay):
    return {
        "qpos": b.data.qpos.copy(),
        "qvel": b.data.qvel.copy(),
        "control": b.data.ctrl.copy(),
        "tcp": b.tip(),
        "red": b.xyz(),
        "white": b.xyz("white") if "white" in b.objects else np.zeros(3),
        "fingers": np.stack([b.forces["red"], b.forces.get("white", np.zeros(2))]),
        "table": [b.support["red"], b.support.get("white", False)],
        "stack": b.stack,
        "button": b.travel,
        "push": b.btn_force,
        "table_hit": b.table_hit,
        "phase": plan.phase,
        "item": plan.item,
        "dest": plan.dest,
        "paused": paused,
        "lag": delay,
    }


def context(b, p):
    status = "Workspace has blue and yellow pads. "
    status += (
        "The green station is a push button. " if b.key == "05" else "Green is a pad. "
    )
    if "white" in b.objects:
        status += "White block is on " + ("blue. " if b.key == "04" else "green. ")
    labels = legal_labels(b)
    if p.phase == "idle":
        return (
            status
            + "Idle. Pick exactly one destination among "
            + ", ".join(label for label in labels if label in PADS)
            + "."
        )
    return (
        status
        + f"Manipulating red. Paused in {p.phase}. Current delivery to {p.dest}. "
        + "Pick one of the following plans among "
        + ", ".join(labels)
        + ". Return the exact label(s) only."
    )


async def episode(k, *, dual=False, root=RUNS):
    out = root / k
    out.mkdir(parents=True, exist_ok=True)
    if (out / "events.json").exists():
        raise FileExistsError(f"Run already exists: {out}")
    b = Bench(k, dual=dual)
    p = Plan(b)
    if dual:
        from dual_view import DualView

        view = DualView(b.model)
    else:
        view = View(b.model, 800, 500)

    def prompt_state():
        if not dual:
            return context(b, p)
        return context(b, p) + " " + view.last_metadata["description"]

    gate = ReleaseGate()
    steering = SteeringChannel(gate)
    ears = Ears()
    a, c = wav(k + "a"), wav(k + "b")
    zero = np.zeros((960, 2), dtype="<i2")
    rows = []
    log = {
        "key": k,
        "pads": PADS,
        "asr": [],
        "turns": [],
        "audio": [[20, len(a)]],
        "dt": 0.02,
    }

    def save():
        log["history"] = p.history
        (out / "events.json").write_text(json.dumps(log, indent=2))
        if rows:
            np.savez_compressed(
                out / "trace.npz",
                **{field: np.asarray([r[field] for r in rows]) for field in rows[0]},
            )

    try:
        async with Brain() as session:
            img = view.frame(b.data)
            job = pending = None
            stop = False
            began = fin = None
            started = time.monotonic()
            for i in range(3800):
                await asyncio.sleep(max(0, started + i * 0.02 - time.monotonic()))
                lag = time.monotonic() - started - i * 0.02
                if began is None and p.phase == WHEN[k][0] and p.age == WHEN[k][1]:
                    began = i
                    log["audio"].append([i, len(c)])
                chunk = zero
                if 20 <= i < 20 + len(a):
                    chunk = a[i - 20]
                if began is not None and 0 <= i - began < len(c):
                    chunk = c[i - began]
                for event in ears.feed(chunk):
                    event["tick"] = i
                    log["asr"].append(event)
                    if event["type"] != "partial":
                        print(k, i, event["type"], event["text"], p.phase, flush=True)
                    if event["type"] == "onset" and event["id"] == 2:
                        steering.begin_pending_transcript()
                        pending = steering.push_steering(
                            "voice onset", source="streaming audio"
                        )
                        stop = True
                        log["interrupt"] = i
                        log["interrupt_phase"] = p.phase
                    elif event["type"] == "final":
                        if event["id"] == 2:
                            steering.resolve_pending_transcript(
                                event["text"], replace_event=pending
                            )
                            assert steering.drain()[-1].message == event["text"]
                        if job or event["id"] > 2:
                            raise RuntimeError("Overlapping requests")
                        if event["id"] == 2:
                            img = view.frame(b.data)
                        job = asyncio.create_task(
                            choose(session, event, prompt_state(), img)
                        )
                        sent = i
                        utterance = event
                        attempts = 0
                if job is not None and job.done():
                    reply = job.result()
                    job = None
                    reply.update(sent=sent, received=i, id=utterance["id"])
                    if dual:
                        reply["cameras"] = view.last_metadata
                    log["turns"].append(reply)
                    file = out / f"turn{utterance['id']}.jpg"
                    file.write_bytes(session.jpg)
                    print(
                        k,
                        i,
                        "Qwen",
                        repr(reply["raw"]),
                        round(reply["seconds"], 3),
                        flush=True,
                    )
                    try:
                        p.accept(reply["raw"])
                    except ValueError:
                        reply["rejected"] = True
                        file.replace(out / f"rejected-{utterance['id']}-{attempts}.jpg")
                        if attempts >= 1:
                            raise
                        attempts += 1
                        sent = i
                        job = asyncio.create_task(
                            choose(
                                session,
                                utterance,
                                prompt_state()
                                + " Last output had invalid syntax. Return a legal label only.",
                                img,
                            )
                        )
                    else:
                        stop = False
                paused = stop or gate.hazard_active or steering.preempt_flag.is_set()
                rows.append(snapshot(b, p, paused, lag))
                if p.done and fin is None:
                    fin = i
                if fin is not None and i - fin >= 72 and (i + 1) % 2 == 0:
                    break
                if i > 650 and p.phase == "idle":
                    raise RuntimeError("No initial plan")
                if began is not None and i - began > 650 and stop:
                    raise RuntimeError("No amended plan")
                p.step(paused=paused)
            else:
                raise RuntimeError("run exceeded time limit")
            log.update(done=p.done, frames=len(rows) // 2, duration=len(rows) / 50)
            print(
                k,
                "DONE",
                len(rows) / 50,
                "s",
                b.xyz(),
                b.xyz("white") if "white" in b.objects else "",
                flush=True,
            )
    finally:
        ears.close()
        view.close()
        save()


async def main():
    for k in sys.argv[1:] or WHEN:
        if k not in WHEN:
            raise ValueError("Expected an episode ID from 01 to 05")
        await episode(k)


if __name__ == "__main__":
    asyncio.run(main())
