"""Original read-only WebSocket adapter. Requires the matching session gateway."""

import asyncio
import os
import hashlib
import io
import json
import struct
import time
from datetime import UTC, datetime

import httpx
import websockets

MODEL = os.getenv("FLOWRUA_MODEL", "Qwen3.6-35B-A3B")
HOST = os.getenv("FLOWRUA_GATEWAY_HOST", "127.0.0.1:18973")
FORMAT = (
    "You are selecting waypoints in a simulated PiPER robot exercise. "
    "Do not interact with the desktop. Use say to answer with only the requested "
    "action label in uppercase. Allowed labels: BLUE for blue sphere, "
    "GREEN for green cylinder, ORANGE for orange cube, PURPLE for purple capsule, "
    "HOLD for stop and stay still, HOME for starting position. "
    "For ordered visits give all requested labels separated by one space. "
    "A new command replaces all unfinished visits. Do not repeat any earlier goals. "
)


class Brain:
    async def __aenter__(self):
        async with httpx.AsyncClient(trust_env=False, timeout=15) as client:
            response = await client.get("http://" + HOST + "/v1/config")
            response.raise_for_status()
            cfg = response.json()
        if cfg.get("model") != MODEL:
            raise RuntimeError(f"Unexpected model {cfg.get('model')}")
        self.ws = await websockets.connect(
            "ws://" + HOST + "/v1/session", max_size=24 * 1024**2, proxy=None
        )
        self.seq = 0
        self.t0 = time.monotonic()
        await self.send(
            "session.create",
            {
                "client": getattr(self, "client", "PiPER-MuJoCo"),
                "mode": "dry-run",
                "modes": ["dry-run"],
                "live": False,
                "capabilities": ["fresh_frame"],
                "displays": [
                    {
                        "id": 1,
                        "width_pt": 800,
                        "height_pt": 500,
                        "scale": 1.0,
                        "origin": [0, 0],
                    }
                ],
            },
        )
        await self.send("live.stop", {})
        return self

    async def __aexit__(self, *args):
        await self.ws.close()

    async def send(self, kind, data):
        await self.ws.send(
            json.dumps({"type": kind, "data": data, "ts": time.monotonic() - self.t0})
        )

    async def frame(self, request=None):
        self.seq += 1
        await self.ws.send(
            struct.pack(">BdI", 1, time.monotonic() - self.t0, self.seq) + self.jpg
        )
        meta = {
            "seq": self.seq,
            "display": 1,
            "width": 800,
            "height": 500,
            "change_ratio": 1.0,
        }
        if request:
            await self.send(
                "media.frame.result", dict(meta, request_id=request, ok=True)
            )
        else:
            await self.send("media.frame.meta", meta)

    async def ask(self, instruction, state, image, debug=False):
        b = io.BytesIO()
        image.convert("RGB").resize((800, 500)).save(b, format="JPEG", quality=91)
        self.jpg = b.getvalue()
        await self.frame()
        prompt = (
            getattr(self, "instructions", FORMAT)
            + getattr(self, "state_heading", "\nSimulation status: ")
            + state
            + "\nNew operator command: "
            + instruction
        )
        utc = datetime.now(UTC).isoformat()
        start = time.monotonic()
        await self.send("input.text.append", {"text": prompt})
        async with asyncio.timeout(35):
            while True:
                raw = await self.ws.recv()
                if not isinstance(raw, str):
                    continue
                event = json.loads(raw)
                kind = event["type"]
                data = event.get("data") or {}
                if debug:
                    print(
                        kind,
                        str(
                            {
                                k: v
                                for k, v in data.items()
                                if k
                                in (
                                    "state",
                                    "text",
                                    "message",
                                    "reason",
                                    "line",
                                    "action",
                                    "error",
                                )
                            }
                        )[:220],
                        flush=True,
                    )
                if kind == "media.frame.request":
                    await self.frame(data["request_id"])
                elif kind == "computer.commands":
                    await self.send(
                        "computer.command.results",
                        {
                            "results": [
                                {
                                    "cmd_id": c["cmd_id"],
                                    "ok": False,
                                    "error": "Simulation accepts only say",
                                }
                                for c in data.get("cmds", [])
                            ]
                        },
                    )
                elif kind == "say":
                    elapsed = time.monotonic() - start
                    return {
                        "model": MODEL,
                        "at": utc,
                        "seconds": elapsed,
                        "prompt": prompt,
                        "jpeg_sha256": hashlib.sha256(self.jpg).hexdigest(),
                        "raw": data["text"],
                    }
                elif kind == "error":
                    raise RuntimeError(data.get("message", "Session error"))
