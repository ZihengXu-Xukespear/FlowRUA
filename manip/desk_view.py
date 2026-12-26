"""Local rendering of the approximate MuJoCo desk, never a camera feed."""

import argparse
import json
import subprocess
from pathlib import Path

from PIL import ImageDraw
from view import View
from movie import ft

PHASES = {
    "approach": "Approach",
    "align": "Align with the cube",
    "descend": "Lower the gripper",
    "close": "Grasp",
    "lift": "Lift",
    "hold": "Check both contacts",
}


class DeskView(View):
    def __init__(self, model, width=768, height=480):
        super().__init__(model, width, height)
        self.decor = []
        model.geom_rgba[model.geom("task_floor").id] = [0.77, 0.68, 0.53, 1]
        model.geom_rgba[model.geom("task_table").id] = [0.59, 0.86, 0.89, 1]
        self.cam.azimuth = 211
        self.cam.elevation = -29
        self.cam.lookat[:] = [0.16, -0.137, 0.191]
        self.cam.distance = 1.055


def render(scene, path):
    from desk_trial import trial

    w, h = 960, 600
    bold = ft(21, "b")
    small = ft(19, "r")
    view = None
    output = subprocess.Popen(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-video_size",
            f"{w}x{h}",
            "-framerate",
            "25",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "3",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )

    def frame(b, metrics):
        nonlocal view
        if view is None:
            view = DeskView(b.model, w, h)
        picture = view.frame(b.data)
        draw = ImageDraw.Draw(picture, "RGBA")
        draw.rectangle((0, 0, w, 48), fill=(11, 26, 40, 236))
        draw.text((22, 9), "PiPER    /    DESK REPLAY", font=bold, fill="white")
        draw.text(
            (w - 22, 23),
            "MUJOCO SIMULATION    •    ESTIMATED SCENE",
            font=small,
            fill="#a4e8ec",
            anchor="rm",
        )
        draw.rectangle((0, h - 54, w, h), fill=(11, 26, 40, 236))
        draw.text((22, h - 42), PHASES[metrics["phase"]], font=bold, fill="white")
        draw.text(
            (w - 22, h - 28),
            f"Jaw  {metrics['width_mm']:.1f} mm      Lift  {metrics['lift_mm']:.1f} mm      {metrics['elapsed_s']:.2f} s",
            font=small,
            fill="#a4e8ec",
            anchor="rm",
        )
        output.stdin.write(picture.tobytes())
        if metrics["elapsed_s"] in (0.02, 5.6, 8.2):
            picture.save(path.with_name(metrics["phase"] + ".jpg"), quality=93)

    try:
        result = trial(scene, callback=frame)
    finally:
        if view:
            view.close()
        output.stdin.close()
        code = output.wait(timeout=20)
    if code:
        raise RuntimeError("Video encoding failed")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    render(json.loads(args.file.read_text()), args.file.with_name("blue-desk.mp4"))
