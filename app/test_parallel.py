"""Real HTTP-process sharing and CPU/GPU-stage coordination without ML downloads."""

from __future__ import annotations

import argparse
import multiprocessing
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Awaitable, Callable
from unittest.mock import patch

import httpx
import numpy as np
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response

from app.infer import CountResult, PreparedAudio
from app.benchmark import partitions_equal
from app.jobs import JobStore
from app.main import create_app
from app.serve import positive_workers
from app.settings import WebSettings
from app.test_web import BlockingCounter, StubCounter, WorkerHarness, wav_bytes
from app.worker import InferenceWorker
from app import serve


def http_app() -> Starlette:
    """Expose process identity only in the explicit test-server factory."""
    application = create_app()

    @application.middleware("http")
    async def identify(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        response = await call_next(request)
        response.headers["X-Test-Worker"] = str(os.getpid())
        return response

    return application


def blocked_service(settings: WebSettings) -> None:
    """Create a killable, model-free service for the crash-recovery test."""
    InferenceWorker(settings, BlockingCounter()).run(threading.Event())


class OverlapCounter(StubCounter):
    """Block one fake GPU call while observing preparation of the following file."""

    def __init__(self) -> None:
        super().__init__()
        self.first_entered = threading.Event()
        self.second_prepared = threading.Event()
        self.release = threading.Event()
        self.active = 0
        self.peak_active = 0
        self.lock = threading.Lock()

    def prepare(self, path: str | Path, decode_dir: Path | None = None) -> PreparedAudio:
        prepared = super().prepare(path, decode_dir)
        if prepared.source.name == "second.wav":
            self.second_prepared.set()
        return prepared

    def count_prepared(self, prepared: PreparedAudio) -> CountResult:
        with self.lock:
            self.active += 1
            self.peak_active = max(self.peak_active, self.active)
        try:
            if prepared.source.name == "first.wav":
                self.first_entered.set()
                if not self.release.wait(10):
                    raise RuntimeError("test GPU call was not released")
            return super().count_prepared(prepared)
        finally:
            with self.lock:
                self.active -= 1


class ParallelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.settings = WebSettings(state_dir=Path(self.directory.name), poll_sec=.01)
        self.store = JobStore(self.settings)
        self.store.initialize()

    def tearDown(self) -> None:
        self.directory.cleanup()

    def enqueue(self, name: str) -> Path:
        """Create an upload with exactly the same ownership boundary as production."""
        directory = self.store.uploads / name
        directory.mkdir()
        path = directory / f"{name}.wav"
        path.write_bytes(wav_bytes())
        self.store.enqueue(name, path)
        return path

    def wait_terminal(self, name: str) -> None:
        """Wait for queue execution without using private in-memory job state."""
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            job = self.store.get(name)
            if job is not None and job.status in ("done", "error"):
                return
            time.sleep(.01)
        self.fail(f"Job did not finish: {name}")

    def test_cpu_preparation_overlaps_gpu_work_without_parallel_model_calls(self) -> None:
        self.enqueue("first")
        self.enqueue("second")
        counter = OverlapCounter()
        with WorkerHarness(counter, self.settings) as harness:
            try:
                self.assertTrue(counter.first_entered.wait(3))
                self.assertTrue(counter.second_prepared.wait(3))
                self.assertEqual(self.store.get("first").status, "running")
                self.assertEqual(counter.peak_active, 1)
            finally:
                counter.release.set()
            self.wait_terminal("second")
            self.assertEqual(self.store.get("first").status, "done")
            self.assertEqual(self.store.get("second").status, "done")
            self.assertEqual(len(counter.paths), 2)
            self.assertEqual(counter.peak_active, 1)
        self.assertEqual(harness.errors, [])

    def test_orderly_stop_preserves_prefetched_job_for_the_next_worker(self) -> None:
        self.enqueue("first")
        second = self.enqueue("second")
        counter = OverlapCounter()
        harness = WorkerHarness(counter, self.settings).start()
        try:
            self.assertTrue(counter.first_entered.wait(3))
            self.assertTrue(counter.second_prepared.wait(3))
            harness.stop.set()
        finally:
            counter.release.set()
            harness.close()
        self.assertEqual(self.store.get("second").status, "queued")
        self.assertTrue(second.is_file())
        with WorkerHarness(StubCounter(), self.settings):
            self.wait_terminal("second")
            self.assertEqual(self.store.get("second").status, "done")

    def test_recovery_removes_interrupted_audio_and_keeps_waiting_work(self) -> None:
        interrupted = self.enqueue("interrupted")
        self.store.claim()
        self.enqueue("waiting")
        with WorkerHarness(StubCounter(), self.settings):
            self.wait_terminal("waiting")
            self.assertEqual(self.store.get("interrupted").code, "worker_restarted")
            self.assertFalse(interrupted.parent.exists())
            self.assertEqual(self.store.get("waiting").status, "done")

    def test_launcher_accepts_any_positive_http_worker_count(self) -> None:
        for count in (1, 2, 3, 8):
            self.assertEqual(positive_workers(str(count)), count)
        with self.assertRaises(argparse.ArgumentTypeError):
            positive_workers("0")

    def test_launcher_starts_one_model_service_for_each_http_worker_count(self) -> None:
        for workers in (1, 2, 3):
            with self.subTest(workers=workers), patch.dict(os.environ, {"SPK_STATE_DIR": str(self.settings.state_dir)}):
                with patch.object(sys, "argv", ["app.serve", "--workers", str(workers)]), \
                     patch("app.serve.subprocess.Popen") as launch, patch("app.serve.uvicorn.run") as http:
                    launch.return_value.poll.return_value = None
                    launch.return_value.returncode = 0
                    serve.main()
                    launch.assert_called_once_with([sys.executable, "-B", "-m", "app.worker"])
                    self.assertEqual(http.call_args.kwargs["workers"], workers)
                    launch.return_value.terminate.assert_called_once()
                    launch.return_value.wait.assert_called_once_with(timeout=30)

    def test_partition_comparison_allows_only_label_renaming(self) -> None:
        labels = np.array([0, 0, 1, 1])
        self.assertTrue(partitions_equal(labels, np.array([7, 7, 3, 3])))
        self.assertFalse(partitions_equal(labels, np.array([7, 3, 7, 3])))
        self.assertFalse(partitions_equal(labels, np.array([7, 7, 7, 7])))

    def test_process_death_releases_ownership_and_reports_interrupted_job(self) -> None:
        interrupted = self.enqueue("interrupted")
        process = multiprocessing.get_context("spawn").Process(target=blocked_service, args=(self.settings,))
        process.start()
        try:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                job = self.store.get("interrupted")
                if job.status == "running" and job.stage == "analysing":
                    break
                time.sleep(.01)
            else:
                self.fail("Child service never started the job")
            process.kill()
            process.join(5)
            self.assertFalse(process.is_alive())
            self.enqueue("waiting")
            with WorkerHarness(StubCounter(), self.settings):
                self.wait_terminal("waiting")
                self.assertEqual(self.store.get("interrupted").code, "worker_restarted")
                self.assertFalse(interrupted.parent.exists())
        finally:
            if process.is_alive():
                process.kill()
            process.join(5)

    def test_real_http_workers_share_uploads_and_results_for_one_two_and_three_processes(self) -> None:
        for workers in (1, 2, 3):
            with self.subTest(workers=workers), tempfile.TemporaryDirectory() as directory:
                settings = WebSettings(state_dir=Path(directory), poll_sec=.01)
                counter = StubCounter()
                with WorkerHarness(counter, settings) as harness:
                    self._check_http_processes(workers, settings, counter)
                self.assertEqual(harness.errors, [])

    def _check_http_processes(self, workers: int, settings: WebSettings, counter: StubCounter) -> None:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        environment = {**os.environ, "SPK_STATE_DIR": str(settings.state_dir), "PYTHONDONTWRITEBYTECODE": "1"}
        with tempfile.TemporaryFile(mode="w+") as logs:
            process = subprocess.Popen(
                [sys.executable, "-B", "-m", "uvicorn", "app.test_parallel:http_app", "--factory",
                 "--host", "127.0.0.1", "--port", str(port), "--workers", str(workers), "--log-level", "warning"],
                env=environment, stdout=logs, stderr=logs, start_new_session=True,
            )
            url = f"http://127.0.0.1:{port}"
            try:
                deadline = time.monotonic() + 45
                observed: set[str] = set()
                while time.monotonic() < deadline and len(observed) < workers:
                    if process.poll() is not None:
                        logs.seek(0)
                        self.fail(f"Test HTTP server exited: {logs.read()}")
                    try:
                        response = httpx.get(url + "/healthz", headers={"Connection": "close"}, timeout=1)
                        if response.status_code == 200:
                            observed.add(response.headers["X-Test-Worker"])
                    except httpx.TransportError:
                        time.sleep(.05)
                self.assertEqual(len(observed), workers, "Not every requested HTTP worker served a request")
                response = httpx.post(url + "/diarize", files={"file": ("voice.wav", wav_bytes(), "audio/wav")}, timeout=5)
                self.assertEqual(response.status_code, 202)
                job_id = response.json()["job_id"]
                seen_results: set[str] = set()
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline and len(seen_results) < workers:
                    result = httpx.get(url + "/jobs/" + job_id, headers={"Connection": "close"}, timeout=2)
                    self.assertEqual(result.status_code, 200)
                    if result.json()["status"] == "done":
                        self.assertEqual(result.json()["result"]["num_speakers"], 2)
                        seen_results.add(result.headers["X-Test-Worker"])
                self.assertEqual(seen_results, observed)
                self.assertEqual(len(counter.paths), 1, "The same upload was analysed more than once")
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
