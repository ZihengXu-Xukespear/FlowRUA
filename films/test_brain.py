"""Check the public planner transport without sending images to a real service."""

import asyncio
import base64
import json

import httpx
import pytest
from PIL import Image

from brain import API_URL, MODEL, Brain


def call(handler):
    async def run():
        async with Brain(transport=httpx.MockTransport(handler)) as brain:
            return await brain.ask(
                "Stack it", "holding red", Image.new("RGB", (32, 24))
            )

    return asyncio.run(run())


def test_scene_and_command(monkeypatch):
    monkeypatch.setenv("FLOWRUA_API_KEY", "example-only")

    def handle(request):
        assert str(request.url) == API_URL + "/chat/completions"
        assert request.headers["Authorization"] == "Bearer example-only"
        body = json.loads(request.content)
        assert body["model"] == MODEL
        image, text = body["messages"][1]["content"]
        assert "Stack it" in text["text"] and "holding red" in text["text"]
        jpeg = image["image_url"]["url"].split(",", 1)[1]
        assert base64.b64decode(jpeg).startswith(b"\xff\xd8")
        return httpx.Response(
            200, json={"choices": [{"message": {"content": " STACK "}}]}
        )

    assert call(handle)["raw"] == "STACK"


@pytest.mark.parametrize(
    "choice",
    [
        {},
        {"message": {"content": None}},
        {"message": {"content": "STACK", "tool_calls": [{}]}},
        {"message": {"content": "STACK"}, "finish_reason": "length"},
    ],
)
def test_incomplete_reply_is_rejected(choice):
    with pytest.raises(ValueError):
        call(lambda request: httpx.Response(200, json={"choices": [choice]}))
