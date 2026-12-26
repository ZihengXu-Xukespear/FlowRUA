"""Replay an approximate RGB-D scene. Pure simulation. No hardware or trajectory export."""

import mujoco as mj
import numpy as np
from bench import ASSETS, Bench, _asset_root, reference_sim, robot_profiles


def rot(degrees):
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def zquat(yaw):
    a = np.deg2rad(yaw) / 2
    return [np.cos(a), 0, 0, np.sin(a)]


def scene_model(scene, yaw_error=0, table_error=0, *, sdk_geometry=True):
    if scene["kind"] != "simulation_only.photo_desk.v1":
        raise ValueError("Expected a simulator scene")
    item, blobs = robot_profiles._payload("piper", _asset_root(ASSETS))
    spec = reference_sim._spec(blobs, item["folder"], item["model"])
    spec.option.timestep = 0.001
    arm = spec.body("link6")
    if sdk_geometry:
        # AgileX piper_sdk/kinematics/piper_fk.py, dh_is_offset=1. Rotate
        # both joint frames locally and remove the legacy lateral flange shift.
        # Never modify encoder readings, the robot, or the source XML.
        for name, angle in (("link2", 2), ("link3", -2)):
            body = spec.body(name)
            out = np.empty(4)
            mj.mju_mulQuat(out, body.quat, np.array(zquat(angle)))
            body.quat = out
        arm.pos[2] = 0
    arm.add_site(
        name="piper_task_tcp", pos=[0, 0, 0.12003], size=[0.003, 0, 0], rgba=[0] * 4
    )
    w = spec.worldbody
    z = (scene["desk_z_mm"] + table_error) / 1000

    def box(name, pos, size, color, angle=0, parent=w):
        parent.add_geom(
            name=name,
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=pos,
            quat=zquat(angle),
            size=size,
            rgba=[*color, 1],
        )

    def world(p):
        camera = np.array([0, -0.29])
        return camera + rot(yaw_error) @ (np.array(p) / 1000 - camera)

    # Nominal mounting plate, camera post and approximate camera housing.
    box("task_floor", [0.24, -0.23, z - 0.019], [0.52, 0.63, 0.019], [0.78, 0.65, 0.48])
    box("plate", [0, -0.29, -0.0045], [0.069, 0.36, 0.0045], [0.1, 0.12, 0.15])
    box("post", [-0.025, -0.29, 0.23], [0.013, 0.013, 0.23], [0.65, 0.69, 0.72])
    box("d435", [0, -0.29, 0.44], [0.015, 0.046, 0.014], [0.2, 0.23, 0.27])
    # Match the optical offset inferred from the two views, in the observed
    # flange frame. Approximate volume only, no claim about the cable sweep.
    box(
        "wrist_camera",
        [-0.070, 0, 0.051],
        [0.016, 0.049, 0.016],
        [0.13, 0.15, 0.16],
        parent=arm,
    )
    box(
        "wrist_bracket",
        [-0.048, 0, 0.042],
        [0.016, 0.018, 0.006],
        [0.16, 0.17, 0.19],
        parent=arm,
    )
    center = world(scene["tray_xy_mm"])
    hx, hy = np.array(scene["tray_length_width_mm"]) / 2000
    tray_yaw = scene["tray_yaw_deg"] + yaw_error
    tray = [0.59, 0.86, 0.89]
    box("task_table", [*center, z + 0.001], [hx, hy, 0.001], tray, tray_yaw)
    for k in (-1, 1):
        for axis, offset, size in [
            ("x", [k * (hx - 0.0015), 0], [0.0015, hy, 0.0075]),
            ("y", [0, k * (hy - 0.0015)], [hx - 0.003, 0.0015, 0.0075]),
        ]:
            pos = center + rot(tray_yaw) @ offset
            box(f"rim_{axis}{k}", [*pos, z + 0.0095], size, tray, tray_yaw)
    for j, (name, color, rgba) in enumerate(
        [
            ("red", "blue", [0.035, 0.30, 0.88, 1]),
            ("white", "yellow", [1, 0.7, 0.03, 1]),
        ]
    ):
        pos = world(scene[color + "_xy_mm"])
        body = w.add_body(
            name=name,
            pos=[*pos, z + 0.023],
            quat=zquat(scene["block_yaw_deg"][j] + yaw_error),
        )
        body.add_freejoint(name=name + "_free")
        body.add_geom(
            name=name + "_geom",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[0.02] * 3,
            mass=0.04,
            friction=[1.05, 0.005, 0.0001],
            priority=1,
            condim=4,
            rgba=rgba,
        )
    model = spec.compile()
    for i, lim in [(3, 100), (5, 170)]:
        model.jnt_range[i] = np.deg2rad([-lim, lim])
        model.actuator_ctrlrange[i] = model.jnt_range[i]
    return model


def orientation(tilt, yaw):
    # Incline around the azimuth of approach. Keep fingers parallel to a cube edge.
    az = -36
    z = np.eye(3)
    z[:2, :2] = rot(az)
    y = np.eye(3)
    y[np.ix_([0, 2], [0, 2])] = rot(tilt)
    down = np.diag([-1.0, 1.0, -1.0])
    down[:2, :2] = rot(yaw) @ down[:2, :2]
    quat = np.empty(4)
    mj.mju_mat2Quat(quat, (z @ y @ z.T @ down).flatten())
    return quat


def prepare(scene, yaw_error=0, table_error=0):
    model = scene_model(scene, yaw_error, table_error)
    opening = scene["observed_opening_mm"] / 2000
    q = np.deg2rad(scene["observed_joints_deg"])
    # The measured J2 is slightly below the nominal lower bound. Clip only for simulation.
    q = np.clip(q, *model.jnt_range[:6].T)
    return Bench("03", model=model, initial=np.r_[q, opening, -opening])
