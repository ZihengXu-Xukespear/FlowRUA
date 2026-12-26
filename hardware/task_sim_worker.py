"""Isolated contact simulation. This process has no CAN or hardware imports."""

import base64
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "manip"))
import bench
from policy import Plan


def emit(**event):
    print(json.dumps(event, ensure_ascii=True, allow_nan=False), flush=True)


def replay_desk(label, path):
    """Use the captured desk snapshot in the simulator process only."""
    from desk_trial import trial
    from desk_view import DeskView

    scene = json.loads(path.read_text(encoding="utf8"))
    color = "blue" if label == "PICK_BLUE" else "yellow"
    phases = {
        "approach": ("approach", "接近托盘"),
        "align": ("approach", "对齐方块"),
        "descend": ("approach", "下降至抓取位置"),
        "close": ("grasp", "检查双指接触"),
        "lift": ("lift", "抬升方块"),
        "hold": ("verify", "验证双指夹持与离盘高度"),
    }
    start = time.monotonic()
    view, last, previous = None, -1.0, ""
    metrics = {}

    def report(b, state):
        nonlocal view, last, previous, metrics
        elapsed = state["elapsed_s"]
        time.sleep(max(0.0, start + elapsed - time.monotonic()))
        metrics = {
            "width_mm": state["width_mm"],
            "lift_mm": state["lift_mm"],
            "sim_time_s": elapsed,
            "left_force_n": state["finger_n"][0],
            "right_force_n": state["finger_n"][1],
        }
        if state["phase"] == previous and elapsed - last < 0.2:
            return
        previous, last = state["phase"], elapsed
        phase, detail = phases[previous]
        emit(
            type="progress",
            phase=phase,
            detail="桌面估算仿真 · " + detail,
            metrics=metrics,
        )
        if view is False:
            return
        try:
            if view is None:
                view = DeskView(b.model, 640, 400)
            buf = io.BytesIO()
            view.frame(b.data).save(buf, format="JPEG", quality=86)
            emit(type="frame", jpeg=base64.b64encode(buf.getvalue()).decode("ascii"))
        except Exception as exc:  # noqa: BLE001 - OpenGL may be unavailable.
            print("Renderer unavailable: " + str(exc), file=sys.stderr, flush=True)
            if view:
                view.close()
            view = False

    try:
        result = trial(scene, color=color, callback=report)
    finally:
        if view:
            view.close()
    ok = result["success"]
    return {
        "success": ok,
        "detail": "桌面估算仿真 · "
        + ("双指稳定夹持，方块已离开托盘" if ok else "未通过抓取验证"),
        "metrics": metrics,
    }


def run(label):
    if label not in ("PICK_BLUE", "PICK_YELLOW"):
        raise ValueError("Unsupported simulation target")
    snapshot = (
        Path(__file__).resolve().parents[1] / "results" / "desk-replay" / "scene.json"
    )
    if snapshot.is_file():
        return replay_desk(label, snapshot)
    # The pinned contact scene uses a 40 mm cube named red as the grasp
    # target. Color and placement are changed only in this child process.
    blue_xy, yellow_xy = (0.295, -0.083), (0.265, 0.015)
    target_xy, other_xy = (
        (blue_xy, yellow_xy) if label == "PICK_BLUE" else (yellow_xy, blue_xy)
    )
    bench.START["03"], bench.WHITE["03"] = target_xy, other_xy
    b = bench.Bench("03")
    blue, yellow = [0.08, 0.39, 0.97, 1], [1, 0.69, 0.055, 1]
    b.model.geom_rgba[b.model.geom("red_geom").id] = (
        blue if label == "PICK_BLUE" else yellow
    )
    b.model.geom_rgba[b.model.geom("white_geom").id] = (
        yellow if label == "PICK_BLUE" else blue
    )
    plan = Plan(b)
    plan.accept("BLUE")  # Existing servo selects the body named red.
    initial = float(b.xyz()[2])
    last_phase, stable, last_frame = None, 0, -1.0
    view = None
    try:
        from view import View

        view = View(b.model, 640, 400)
    except Exception as exc:  # noqa: BLE001 - OpenGL availability varies by host.
        print("Renderer unavailable: " + str(exc), file=sys.stderr, flush=True)
    start = time.monotonic()
    try:
        for tick in range(800):
            phase = {
                "approach": "approach",
                "descend": "approach",
                "close": "grasp",
                "lift": "lift",
                "transfer": "verify",
            }.get(plan.phase)
            if phase is None:
                raise RuntimeError("Unexpected controller phase")
            if plan.phase == "transfer":
                # Hold the last lift reference while checking contact and
                # object motion. No teleportation or attachment constraints.
                b.advance()
            else:
                plan.step()
            obj = b.xyz()
            lift = 1000 * (obj[2] - initial)
            forces = b.forces["red"]
            width = 1000 * abs(float(b.data.qpos[6] - b.data.qpos[7]))
            metrics = {
                "lift_mm": round(float(lift), 1),
                "width_mm": round(width, 1),
                "depth_mm": round(float(1000 * np.linalg.norm(b.tip() - obj)), 1),
                "left_force_n": round(float(forces[0]), 2),
                "right_force_n": round(float(forces[1]), 2),
                "table_contact": bool(b.support["red"]),
                "sim_time_s": round(float(b.data.time), 2),
            }
            details = {
                "approach": "仿真 · 接近目标并下降",
                "grasp": "仿真 · 闭合夹爪，等待双指接触",
                "lift": "仿真 · 抬升目标",
                "verify": "仿真 · 检查离桌高度与双指接触",
            }
            if phase != last_phase or tick % 10 == 0:
                emit(
                    type="progress", phase=phase, detail=details[phase], metrics=metrics
                )
                last_phase = phase
            now = time.monotonic()
            if view is not None and now - last_frame > 0.4:
                try:
                    buf = io.BytesIO()
                    view.frame(b.data).save(buf, format="JPEG", quality=75)
                    emit(
                        type="frame",
                        jpeg=base64.b64encode(buf.getvalue()).decode("ascii"),
                    )
                except Exception as exc:  # noqa: BLE001 - physics remains available.
                    print("Renderer stopped: " + str(exc), file=sys.stderr, flush=True)
                    view.close()
                    view = None
                last_frame = now
            if phase == "verify":
                good = lift >= 50 and min(forces) > 0.01 and not b.support["red"]
                stable = stable + 1 if good else 0
                if stable >= 15:
                    return {
                        "success": True,
                        "detail": "仿真中双指夹持并离桌稳定抬升",
                        "metrics": metrics,
                    }
                if stable == 0 and tick > 650:
                    break
            # Pace the physical simulation for the live workbench.
            time.sleep(max(0.0, start + (tick + 1) * 0.02 - time.monotonic()))
        return {
            "success": False,
            "detail": "仿真未达到稳定夹持条件",
            "metrics": metrics,
        }
    except RuntimeError as exc:
        return {
            "success": False,
            "detail": "仿真控制失败 · " + str(exc)[:150],
            "metrics": {},
        }
    finally:
        if view is not None:
            view.close()


if __name__ == "__main__":
    try:
        emit(type="result", result=run(sys.argv[1]))
    except Exception as exc:  # noqa: BLE001 - report child failure to parent.
        emit(
            type="result",
            result={
                "success": False,
                "detail": "仿真失败 · " + str(exc)[:150],
                "metrics": {},
            },
        )
