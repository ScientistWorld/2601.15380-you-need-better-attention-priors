#!/usr/bin/env python3
"""Run a list of training runs, one worker per visible GPU (no time limits).

Usage: python method/lm/launch.py RUNS.json [RUNS2.json ...]
Each file holds a list of {"name": <run name>, "args": [train_lm.py args...]}.
Runs whose submission already exists are skipped by train_lm.py, so the launcher
can be re-invoked after an interruption. Logs go to logs/<run>.log.
"""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    specs = []
    for path in sys.argv[1:]:
        specs.extend(json.loads(Path(path).read_text()))
    if not specs:
        raise SystemExit("no runs given")
    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
    print(f"launch: {len(specs)} runs on {devices}", flush=True)
    work: queue.Queue = queue.Queue()
    for spec in specs:
        work.put(spec)
    failures: list[str] = []
    (ROOT / "logs").mkdir(exist_ok=True)

    def worker(device: str) -> None:
        while True:
            try:
                spec = work.get_nowait()
            except queue.Empty:
                return
            t0 = time.time()
            cmd = [sys.executable, str(ROOT / "method" / "lm" / "train_lm.py"),
                   "--run-name", spec["name"], "--device", device, *spec["args"]]
            with (ROOT / "logs" / f"{spec['name']}.log").open("a") as log:
                rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT))
            print(f"launch: {spec['name']} on {device} rc={rc} ({time.time() - t0:.0f}s)", flush=True)
            if rc != 0:
                failures.append(spec["name"])

    threads = [threading.Thread(target=worker, args=(d,)) for d in devices]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failures:
        raise SystemExit(f"failed runs: {failures}")


if __name__ == "__main__":
    main()
