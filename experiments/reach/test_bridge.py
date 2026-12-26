"""Exercise real PyRUA streaming modules, MuJoCo and a loopback-only SSE server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from duplex import Bridge, decode, fixture, run
from reach import actor


@pytest.mark.parametrize(
    "statement",
    [
        "robo.reach('red')",
        "robo.reach(color='blue')",
        "other.reach('blue')",
        "robo.reach('blue'); robo.reach('orange')",
        "robo.reach(input())",
        "import os",
        "robo.reach('blue', 1)",
        "robo.reach.__call__('orange')",
    ],
)
def test_no_arbitrary_python(statement):
    with pytest.raises(ValueError):
        decode(statement)


def test_actor_matches_cpu_torch():
    # Independent weights_only torch.load, float32 linear/ReLU/linear/ReLU/linear, clip.
    expected = [
        0.8313173056,
        -0.3516668677,
        -0.1442174315,
        -0.4492610097,
        0.6846877337,
        0.0416220427,
    ]
    np.testing.assert_allclose(
        actor()(np.arange(9, dtype=np.float32) / 10), expected, atol=2e-6
    )


def test_hazard_and_stale_epoch():
    b = Bridge()
    text = "".join(fixture("blue"))
    for char in text:
        b.feed(0, char)
    assert b.active == "blue" and b.accepted[0]["before_close"]
    b.tick()
    before = b.env.data.qpos.copy()
    b.channel.push_safety_stop("pause")
    assert b.tick() is None
    assert np.array_equal(b.env.data.qpos, before)
    b.channel.clear_safety_stop()
    assert b.tick() is None  # no implicit restart on clearing the hazard
    b.redirect("orange")
    b.feed(0, text)
    assert b.active is None and b.rejected == 1
    assert b.tick() is None


def test_simulated_redirect(tmp_path):
    report = run(tmp_path)
    assert report["success"] and report["source"] == "scripted XML replay"
    assert [c["step"] for c in report["commands"]] == [0, 100]
    assert all(c["before_close"] for c in report["commands"])
    assert report["turns"][-1]["error_mm"] < 5


def test_streamed_loopback_with_observations(tmp_path, monkeypatch):
    seen = []

    class Reply(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            assert self.headers["Authorization"] == "Bearer loopback-test"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            image, request = body["messages"][1]["content"]
            assert image["image_url"]["url"].startswith("data:image/png;base64,iVBOR")
            assert body["stream"]
            assert body["model"] == "PyRUA-Coder-1.0"
            assert {item["function"]["name"] for item in body["tools"]} == {
                "python",
                "finish",
            }
            seen.append(request["text"])
            color = "blue" if "sphere" in seen[-1] else "orange"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for token in fixture(color):
                data = json.dumps({"choices": [{"delta": {"content": token}}]})
                self.wfile.write(f"data: {data}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

    monkeypatch.setenv("FLOWRUA_REACH_API_KEY", "loopback-test")
    with HTTPServer(("127.0.0.1", 0), Reply) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            report = run(tmp_path, server.server_port)
        finally:
            server.shutdown()
            worker.join(3)
    assert len(seen) == 2 and report["success"]
