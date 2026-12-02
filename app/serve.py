"""Launch a configurable number of HTTP workers and exactly one model service."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path

import uvicorn

from app.settings import WebSettings

_LOG = logging.getLogger(__name__)


def positive_workers(value: str) -> int:
    """Accept any positive HTTP-worker count."""
    workers = int(value)
    if workers < 1:
        raise argparse.ArgumentTypeError("workers must be at least 1")
    return workers


def main() -> None:
    """Keep child processes supervised without initializing CUDA in the parent."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=positive_workers, default=1)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--state-dir", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.state_dir is not None:
        os.environ["SPK_STATE_DIR"] = str(args.state_dir.expanduser().resolve())
    settings = WebSettings.from_env()
    os.environ["SPK_STATE_DIR"] = str(settings.state_dir)
    _LOG.info("Starting %d HTTP worker(s); one inference service; state=%s", args.workers, settings.state_dir)
    worker = subprocess.Popen([sys.executable, "-B", "-m", "app.worker"])
    stopping = threading.Event()

    def monitor() -> None:
        while not stopping.wait(0.2):
            if worker.poll() is not None:
                _LOG.error("Inference service exited with code %s; stopping HTTP workers", worker.returncode)
                os.kill(os.getpid(), signal.SIGINT)
                return

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    try:
        uvicorn.run("app.main:app", host=args.host, port=args.port, workers=args.workers)
    except KeyboardInterrupt:
        pass
    finally:
        stopping.set()
        watcher.join()
        if worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=30)
            except subprocess.TimeoutExpired:
                _LOG.warning("Processing did not stop within 30 seconds; unfinished jobs will be reported on restart")
                worker.kill()
                worker.wait()
    if worker.returncode not in (0, -signal.SIGTERM, -signal.SIGKILL):
        raise SystemExit(worker.returncode or 1)


if __name__ == "__main__":
    main()
