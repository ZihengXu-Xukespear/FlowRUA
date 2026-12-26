"""Image-conditioned skill selection for an OpenAI-compatible vision endpoint."""

import base64
import hashlib
import io
import os
import time
from datetime import UTC, datetime
from urllib.parse import urlsplit

import httpx

MODEL = os.getenv("FLOWRUA_MODEL", "Qwen3.6-35B-A3B")
API_URL = os.getenv("FLOWRUA_API_URL", "http://127.0.0.1:18973/v1").rstrip("/")
HOST = urlsplit(API_URL).netloc
FORMAT = (
    "Select waypoints in a simulated robot exercise. Return only uppercase "
    "labels separated by spaces. BLUE for blue sphere, GREEN for green cylinder, "
    "ORANGE for orange cube, PURPLE for purple capsule, HOLD to stop, HOME "
    "to return. A correction replaces all unfinished visits."
)


def api_headers():
    token = os.getenv("FLOWRUA_API_KEY")
    return {"Authorization": f"Bearer {token}"} if token else {}


class Brain:
    """One scene and one utterance per request. Local controllers validate replies."""

    def __init__(self, *, transport=None):
        self._transport = transport

    async def __aenter__(self):
        self._client = httpx.AsyncClient(
            trust_env=False,
            timeout=35,
            transport=self._transport,
            headers=api_headers(),
        )
        return self

    async def __aexit__(self, *exc):
        await self._client.aclose()

    async def ask(self, instruction, state, image, debug=False):
        buf = io.BytesIO()
        image.convert("RGB").resize((800, 500)).save(buf, format="JPEG", quality=91)
        self.jpg = buf.getvalue()
        jpeg = base64.b64encode(self.jpg).decode("ascii")
        system = getattr(self, "instructions", FORMAT)
        prompt = (
            getattr(self, "state_heading", "\nSimulation status: ")
            + state
            + "\nNew operator command: "
            + instruction
        )
        request = {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/jpeg;base64," + jpeg},
                        },
                        {"type": "text", "text": prompt},
                    ],
                },
            ],
            "max_tokens": 96,
            "temperature": 0,
        }
        utc = datetime.now(UTC).isoformat()
        start = time.monotonic()
        response = await self._client.post(API_URL + "/chat/completions", json=request)
        response.raise_for_status()
        try:
            choice = response.json()["choices"][0]
            reply = choice["message"]["content"]
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise ValueError("Invalid vision model response") from exc
        if (
            choice.get("finish_reason") not in (None, "stop")
            or choice["message"].get("tool_calls")
            or not isinstance(reply, str)
            or not reply.strip()
        ):
            raise ValueError("Expected a complete text label from the vision model")
        return {
            "model": MODEL,
            "at": utc,
            "seconds": time.monotonic() - start,
            "prompt": system + prompt,
            "jpeg_sha256": hashlib.sha256(self.jpg).hexdigest(),
            "raw": reply.strip(),
        }
