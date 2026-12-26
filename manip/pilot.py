"""Offline controller diagnostics only. Not used to make the recordings."""

import sys

import numpy as np

from bench import Bench
from policy import Plan

TESTS = {
    "01": ("BLUE", "YELLOW", "close", 25),
    "02": ("YELLOW", "INSPECT YELLOW", "transfer", 30),
    "03": ("BLUE", "STACK", "transfer", 28),
    "04": ("GREEN", "SWAP", "lift", 15),
    "05": ("BLUE", "YELLOW PRESS", "transfer", 30),
}


def test(k, pause=340):
    a, r, p, n = TESTS[k]
    b = Bench(k)
    plan = Plan(b)
    plan.accept(a)
    interrupted = False
    button, table = 0, 0
    last = ""

    def mm(x):
        return np.round(x * 1000, 1).tolist()

    for _ in range(3000):
        if last != plan.phase:
            last = plan.phase
            print(
                k,
                b.ticks,
                plan.item,
                last,
                mm(b.tip()),
                mm(b.xyz()),
                mm(b.xyz("white")) if "white" in b.objects else "",
                flush=True,
            )
        if plan.phase == p and plan.age == n and not interrupted:
            interrupted = True
            print(k, "INTERRUPT", mm(b.xyz()), b.forces, flush=True)
            for j in range(pause):
                plan.step(True)
            print(k, "RESUME", mm(b.xyz()), b.forces, flush=True)
            plan.accept(r)
        plan.step()
        table += int(b.table_hit)
        button = max(b.travel, button)
        if plan.done:
            break
    print(k, "DONE", plan.done, "table", table, "button", button, flush=True)


if __name__ == "__main__":
    for k in sys.argv[1:] or TESTS:
        test(k)
