"""Validate the latest transcript through the configured vision language model."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "films"))
from brain import Brain as BaseBrain


class Brain(BaseBrain):
    instructions = (
        "Plan PiPER manipulations on the simulated workbench. Return only action labels "
        "in uppercase English, separated by spaces. BLUE, YELLOW and GREEN move the "
        "red block to the named pad. INSPECT followed by a destination holds the red "
        "block for inspection. STACK places red on white. SWAP exchanges red and white "
        "using the green pad. PRESS follows a destination to push the green button. "
        "Use only the labels requested by the latest instruction. No explanations."
    )


async def choose(session, event, state, img):
    if event["type"] != "final" or not event["text"].strip():
        raise ValueError("A final speech transcript is required")
    return await session.ask(event["text"], state, img)
