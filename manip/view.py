"""Visual-only MuJoCo camera and laboratory set dressing for manipulation clips."""

import mujoco as mj
import numpy as np
from PIL import Image


class View:
    """Render the live simulator data with either the overview or TCP camera."""

    def __init__(self, model, width=1120, height=700, closeup=False):
        self.model = model
        self.closeup = closeup
        self.tcp_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, "piper_task_tcp")
        table_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "task_table")
        floor_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "task_floor")
        if min(self.tcp_id, table_id, floor_id) < 0:
            raise ValueError("PiPER task sites and geoms are required")
        self.center = model.geom_pos[table_id, :2].copy()
        self.half = model.geom_size[table_id, :2].copy()
        self.top = float(model.geom_pos[table_id, 2] + model.geom_size[table_id, 2])

        # These arrays affect rendering only. Contacts, mass and actuators are untouched.
        model.geom_rgba[floor_id] = [0.095, 0.145, 0.205, 1]
        model.geom_rgba[table_id] = [0.22, 0.30, 0.37, 1]
        palette = {
            "gray_mat": [0.69, 0.74, 0.79, 1],
            "light_gray_mat": [0.89, 0.92, 0.95, 1],
            "light_medium_gray_mat": [0.73, 0.79, 0.83, 1],
            "dark_gray_mat": [0.105, 0.15, 0.20, 1],
            "darker_gray_mat": [0.075, 0.105, 0.14, 1],
            "white_mat": [0.94, 0.96, 0.98, 1],
            "red_mat": [0.78, 0.17, 0.13, 1],
            "black_mat": [0.045, 0.065, 0.09, 1],
        }
        for name, rgba in palette.items():
            idx = mj.mj_name2id(model, mj.mjtObj.mjOBJ_MATERIAL, name)
            if idx >= 0:
                model.mat_rgba[idx] = rgba
                model.mat_specular[idx] = 0.28
                model.mat_shininess[idx] = 0.35
                model.mat_reflectance[idx] = 0
        model.vis.headlight.ambient[:] = [0.38, 0.42, 0.48]
        model.vis.headlight.diffuse[:] = [0.65, 0.67, 0.70]
        model.vis.headlight.specular[:] = [0.23, 0.25, 0.29]
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height)
        self.renderer = mj.Renderer(model, height=height, width=width, max_geom=3000)
        self.cam = mj.MjvCamera()
        mj.mjv_defaultCamera(self.cam)
        self.cam.azimuth = 230 if closeup else 220
        self.cam.elevation = -43 if closeup else -42
        self.cam.distance = 0.37 if closeup else 1.01
        self.cam.lookat[:] = [self.center[0] - 0.12, self.center[1], self.top + 0.075]
        self.decor = self._make_decor()

    def _make_decor(self):
        """Non-colliding, render-scene-only table inlays and distant floor grid."""
        cx, cy = self.center
        hx, hy = self.half
        z = self.top + 0.00014
        pieces = []

        def box(pos, size, rgba):
            pieces.append(
                (np.asarray(pos), np.asarray(size), np.asarray(rgba, dtype=np.float32))
            )

        # Subtle 5 cm calibration markings on the work surface.
        grid = [0.29, 0.38, 0.45, 1]
        edge = [0.40, 0.53, 0.61, 1]
        for x in np.arange(cx - hx + 0.05, cx + hx - 0.015, 0.05):
            box([x, cy, z], [0.00028, hy - 0.006, 0.00004], grid)
        for y in np.arange(cy - hy + 0.05, cy + hy - 0.015, 0.05):
            box([cx, y, z], [hx - 0.006, 0.00028, 0.00004], grid)
        for sign in (-1, 1):
            box([cx + sign * (hx - 0.003), cy, z], [0.00065, hy - 0.003, 0.00007], edge)
            box([cx, cy + sign * (hy - 0.003), z], [hx - 0.003, 0.00065, 0.00007], edge)
        # Floor lines sit below the table, leaving the model itself unchanged.
        floorline = [0.15, 0.22, 0.28, 1]
        for p in np.arange(-1.0, 1.01, 0.10):
            box([p, 0, 0.00012], [0.00045, 1, 0.00004], floorline)
            box([0, p, 0.00012], [1, 0.00045, 0.00004], floorline)
        return pieces

    def frame(self, data):
        if self.closeup:
            tcp = data.site_xpos[self.tcp_id]
            self.cam.lookat[:] = [
                float(tcp[0]),
                float(tcp[1]),
                max(self.top + 0.025, float(tcp[2]) - 0.025),
            ]
        self.renderer.update_scene(data, camera=self.cam)
        scene = self.renderer.scene
        for pos, size, rgba in self.decor:
            geom = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(
                geom, mj.mjtGeom.mjGEOM_BOX, size, pos, np.eye(3).ravel(), rgba
            )
            scene.ngeom += 1
        return Image.fromarray(self.renderer.render())

    def close(self):
        self.renderer.close()
