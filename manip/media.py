"""Verify and package the five independent movie files. No concatenation."""

import hashlib
import json
import subprocess
import zipfile

import numpy as np
from movie import ROOT, SLUG, Film, subtitle
from PIL import Image


def command(*params):
    return subprocess.check_output(list(map(str, params)))


def inspect(k):
    f = Film(k)
    file = f.base.with_suffix(".mp4")
    sub = f.base.with_suffix(".srt")
    assert sub.read_text() == subtitle(f.cues)
    meta = json.loads(
        command("ffprobe", "-v", "error", "-show_streams", "-of", "json", file)
    )
    v, a = meta["streams"]
    assert (v["codec_name"], v["width"], v["height"], v["avg_frame_rate"]) == (
        "h264",
        1600,
        900,
        "25/1",
    )
    assert (a["codec_name"], a["sample_rate"], a["channels"]) == ("aac", "48000", 2)
    assert int(v["nb_frames"]) == f.n
    assert int(v["bit_rate"]) >= 150_000
    assert max(abs(float(s["duration"]) - f.n / 25) for s in (v, a)) < 0.03
    assert max(abs(float(s["start_time"])) for s in (v, a)) < 0.02
    command("ffmpeg", "-v", "error", "-xerror", "-i", file, "-f", "null", "-")
    raw = command("ffmpeg", "-v", "error", "-i", file, "-vn", "-f", "s16le", "-")
    pcm = np.frombuffer(raw, "<i2")[: f.master.size].reshape(-1, 2)
    corr = []
    for a, b, _ in f.cues:
        x, y = round(a * 48000), round(b * 48000)
        corr.append(float(np.corrcoef(f.master[x:y, 0], pcm[x:y, 0])[0, 1]))
    assert min(corr) > 0.98
    print(k, f.n, "frames", f.n / 25, "s", corr, flush=True)
    return {
        "name": file.name,
        "frames": f.n,
        "seconds": f.n / 25,
        "video_bitrate": int(v["bit_rate"]),
        "audio_correlations": corr,
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
    }, [file, sub]


def preview(paths):
    grid = Image.new("RGB", (1440, 1215))
    for i, (k, t) in enumerate(
        [
            ("01", 8.8),
            ("02", 17.05),
            ("03", 19),
            ("04", 28.0),
            ("04", 37.7),
            ("05", 21.79),
        ]
    ):
        f = paths[k]
        raw = command(
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            str(t),
            "-i",
            f,
            "-frames:v",
            "1",
            "-vf",
            "scale=720:405:flags=lanczos",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        )
        grid.paste(
            Image.frombytes("RGB", (720, 405), raw), ((i % 2) * 720, (i // 2) * 405)
        )
    grid.save(ROOT / "preview.jpg", quality=94, subsampling=0)


if __name__ == "__main__":
    results = {}
    paths = {}
    files = []
    for key in SLUG:
        results[key], pair = inspect(key)
        files += pair
        paths[key] = pair[0]
    preview(paths)
    (ROOT / "media-checks.json").write_text(json.dumps(results, indent=2))
    bundle = ROOT / "PiPER-contact-5-EN.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, path.name)
    with zipfile.ZipFile(bundle) as z:
        assert z.testzip() is None and len(z.namelist()) == 10
    print("All five videos and subtitles verified", bundle.stat().st_size, flush=True)
