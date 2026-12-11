"""D12: run the jobs of ``jobs.txt``, two at a time.

usage: python run_jobs.py [WORKERS]

- A job is one line, ``PROBLEM METHOD NET SEED [STEPS]``: the arguments of ``run.py``.
- A job whose result file exists is skipped. The file is read again whenever a worker is
  free, so lines can be added or reordered while it runs. Lines starting with ``#`` are notes.
- The log of each run goes to ``results/logs/``. An empty file ``results/STOP`` ends the queue
  once the running jobs finish.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE / "results"


def stem(job: list[str]) -> str:
    name, method, net, seed = job[:4]
    return f"{name}_{method.replace('@', '_').replace('+', '_').replace('~', '_').replace('^', '_w')}_{net}_{seed}"


def pending(started: set[str]) -> list[list[str]]:
    jobs = []
    for line in (HERE / "jobs.txt").read_text().splitlines():
        job = line.split("#")[0].split()
        if len(job) >= 4 and stem(job) not in started and not (RESULTS / f"{stem(job)}.json").exists():  # fmt: skip
            jobs.append(job)
    return jobs


def main() -> None:
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    (RESULTS / "logs").mkdir(parents=True, exist_ok=True)
    running: dict[str, subprocess.Popen] = {}
    started: set[str] = set()
    while True:
        for key in [k for k, p in running.items() if p.poll() is not None]:
            print(f"{time.strftime('%H:%M:%S')} done  {key} (exit {running.pop(key).returncode})", flush=True)  # fmt: skip
        if not (RESULTS / "STOP").exists():
            for job in pending(started):
                if len(running) >= workers:
                    break
                log = open(RESULTS / "logs" / f"{stem(job)}.log", "w")
                running[stem(job)] = subprocess.Popen([sys.executable, "-u", str(HERE / "run.py"), *job], stdout=log, stderr=subprocess.STDOUT)  # fmt: skip
                started.add(stem(job))
                print(f"{time.strftime('%H:%M:%S')} start {' '.join(job)}", flush=True)
        if not running and ((RESULTS / "STOP").exists() or not pending(started)):
            break
        time.sleep(2.0)
    print("queue empty", flush=True)


if __name__ == "__main__":
    main()
