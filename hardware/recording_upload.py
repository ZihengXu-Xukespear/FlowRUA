"""Upload a completed recording to the configured Linux SSH host."""

import hashlib
import os
import re
import subprocess
import time
from pathlib import Path

SESSION = re.compile(r"[0-9]{8}_[0-9]{6}_[a-f0-9]{6,32}\Z")
HOST = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
CAMERA = re.compile(r"cam[13]\.mp4\Z")
SSH_OPTIONS = [
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=15",
    "-o",
    "StrictHostKeyChecking=yes",
    "-o",
    "PubkeyAuthentication=yes",
    "-o",
    "PreferredAuthentications=publickey",
]


def ssh_options():
    """Use the SSH agent/config by default, or an explicitly selected key."""
    key = os.getenv("FLOWRUA_SSH_KEY")
    return [*SSH_OPTIONS, *(["-o", "IdentitiesOnly=yes", "-i", key] if key else [])]


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def inventory(folder):
    """Only completed, regular recording files may leave the computer."""
    if folder.is_symlink() or not folder.is_dir() or not SESSION.fullmatch(folder.name):
        raise ValueError("录制目录名称无效")
    files = []
    for path in sorted(folder.iterdir()):
        if (
            path.is_symlink()
            or not path.is_file()
            or not (
                CAMERA.fullmatch(path.name)
                or path.name in {"manifest.json", "frames.csv"}
            )
        ):
            raise ValueError("录制目录含有不支持的文件")
        files.append(path)
    if not {"cam1.mp4", "cam3.mp4", "manifest.json", "frames.csv"}.issubset(
        {p.name for p in files}
    ):
        raise ValueError("录制目录缺少视频或清单")
    return [(path, path.stat().st_size, digest(path)) for path in files]


def command(args, timeout=1800):
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def upload(folder: Path, host: str | None = None, progress=None) -> str:
    """Upload finalized files, verify SHA-256 on Linux and atomically publish.

    A failed attempt retains a content-addressed staging directory for retry.
    OpenSSH must already have noninteractive authentication and a trusted host key.
    """
    folder = Path(folder)
    host = host or os.getenv("FLOWRUA_SSH_HOST", "")
    if not HOST.fullmatch(host):
        raise ValueError("SSH 主机名称无效")
    files = inventory(folder)
    total = sum(size for _, size, _ in files)
    identity = hashlib.sha256(
        "".join(f"{path.name}:{sha}\n" for path, _, sha in files).encode()
    ).hexdigest()[:20]
    base = "$HOME/FlowRUA/recordings"
    final = f"{base}/{folder.name}"
    stage_name = f".{folder.name}.upload-{identity}"
    stage = f"{base}/{stage_name}"
    checks = " ".join(f"'{sha}  {path.name}'" for path, _, sha in files)
    verify = f"printf '%s\\n' {checks} | sha256sum -c - >/dev/null 2>&1"
    # Status 10 means the identical session has already been published.
    prepare = (
        f'set -eu; umask 077; mkdir -p "{base}"; '
        f'if [ -e "{final}" ] || [ -L "{final}" ]; then '
        f'[ ! -L "{final}" ] && (cd "{final}" && {verify}) && exit 10; exit 17; fi; '
        f'[ ! -L "{stage}" ]; mkdir -p "{stage}"'
    )
    publish = (
        f'set -eu; (cd "{stage}" && {verify}); '
        f'[ ! -e "{final}" ] && [ ! -L "{final}" ]; '
        f'mv -T -n -- "{stage}" "{final}"; [ ! -e "{stage}" ]'
    )
    location = f"{host}:~/FlowRUA/recordings/{folder.name}"
    last_error = ""
    for attempt in range(3):
        try:
            start = command(["ssh", *ssh_options(), host, prepare], timeout=60)
            if start.returncode == 10:
                if progress:
                    progress(total, total)
                return location
            if start.returncode == 17:
                raise ValueError("远端同名录制已存在且内容不同")
            if start.returncode:
                raise RuntimeError(start.stderr.strip() or "远端目录准备失败")
            completed = 0
            if progress:
                progress(0, total)
            for path, size, sha in files:
                if (
                    path.is_symlink()
                    or path.stat().st_size != size
                    or digest(path) != sha
                ):
                    raise ValueError("录制文件在上传期间发生变化")
                remote = f"{host}:FlowRUA/recordings/{stage_name}/{path.name}"
                result = command(
                    ["scp", *ssh_options(), "--", str(path.resolve()), remote]
                )
                if result.returncode:
                    raise RuntimeError(result.stderr.strip() or "视频上传失败")
                completed += size
                if progress:
                    progress(completed, total)
            result = command(["ssh", *ssh_options(), host, publish], timeout=300)
            if result.returncode:
                raise RuntimeError(result.stderr.strip() or "远端校验或发布失败")
            return location
        except (OSError, subprocess.TimeoutExpired, RuntimeError) as exc:
            last_error = str(exc)
            if attempt < 2:
                time.sleep(attempt + 1)
    raise RuntimeError(f"录制上传失败，暂存数据可重试。{last_error}")
