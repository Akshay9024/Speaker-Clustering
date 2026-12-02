"""HTTP and background-job regressions without downloading or loading ML models."""

from __future__ import annotations

import io
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from dataclasses import replace
from types import TracebackType

import numpy as np
import soundfile as sf
from starlette.testclient import TestClient

from app.infer import CountResult, InvalidAudio, PreparedAudio, SpeakerCounter
from app.main import create_app
from app.settings import WebSettings
from app.worker import InferenceWorker


class StubCounter(SpeakerCounter):
    def __init__(self) -> None:
        self.device = "cpu"
        self.paths: list[Path] = []
        self.error: Exception | None = None

    def prepare(self, path: str | Path, decode_dir: Path | None = None) -> PreparedAudio:
        """Provide a small model-free preparation result for API tests."""
        return PreparedAudio(Path(path), Path(path), 3.0, 0.0)

    def count_prepared(self, prepared: PreparedAudio) -> CountResult:
        """Return a deliberately fixed result, only from a test-injected counter."""
        self.paths.append(prepared.source)
        if self.error:
            raise self.error
        return {
            "num_speakers": 2, "num_segments": 3, "speech_sec": 2.5,
            "duration_sec": 3.0, "device": self.device,
        }


class BlockingCounter(StubCounter):
    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def count_prepared(self, prepared: PreparedAudio) -> CountResult:
        self.entered.set()
        if not self.release.wait(5):
            raise RuntimeError("test counter was not released")
        return super().count_prepared(prepared)


class WorkerHarness:
    """Run the real queue loop with explicitly test-only counters."""

    def __init__(self, counter: SpeakerCounter | None, settings: WebSettings) -> None:
        self.settings = settings
        self.worker = InferenceWorker(settings, counter)
        self.stop = threading.Event()
        self.errors: list[BaseException] = []
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        try:
            self.worker.run(self.stop)
        except BaseException as exc:
            self.errors.append(exc)

    def start(self, wait: bool = True) -> WorkerHarness:
        """Start model loading or wait for shared readiness."""
        self.thread.start()
        if wait:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                if self.errors:
                    raise self.errors[0]
                if self.worker.store.readiness()["ok"]:
                    return self
                time.sleep(.01)
            raise RuntimeError("Test worker did not become ready")
        return self

    def close(self) -> None:
        """Drain a small test job and assert that the service actually stopped."""
        self.stop.set()
        self.thread.join(10)
        if self.thread.is_alive():
            raise RuntimeError("Test worker did not stop")

    def __enter__(self) -> WorkerHarness:
        return self.start()

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None) -> None:
        self.close()


def wait_job(client: TestClient, job_id: str) -> dict[str, object]:
    """Wait for a real background queue result with a bounded deadline."""
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        job = client.get("/jobs/" + job_id).json()
        if job["status"] in ("done", "error"):
            return job
        time.sleep(.01)
    raise AssertionError("Job did not finish")


def wait_removed(path: Path) -> None:
    """Allow result persistence to precede asynchronous file cleanup."""
    deadline = time.monotonic() + 3
    while path.exists() and time.monotonic() < deadline:
        time.sleep(.01)
    if path.exists():
        raise AssertionError(f"Temporary directory still exists: {path}")


def wav_bytes() -> bytes:
    """Build a real PCM payload for multipart uploads."""
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(1600, dtype=np.float32), 16000, format="WAV")
    return buffer.getvalue()


class WebTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.settings = WebSettings(state_dir=Path(self.directory.name), poll_sec=.01)
        self.counter = StubCounter()
        self.harness = WorkerHarness(self.counter, self.settings).start()
        self.app = create_app(self.settings)
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.client.close()
        self.harness.close()
        self.assertEqual(self.harness.errors, [])
        self.directory.cleanup()

    def test_shell_and_local_assets_are_served(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("recordTab", response.text)
        for path in ("/static/styles.css", "/static/app.js"):
            self.assertEqual(self.client.get(path).status_code, 200)

    def test_health_exposes_actual_limits(self) -> None:
        response = self.client.get("/healthz")
        self.assertTrue(response.json()["ok"])
        self.assertEqual(response.json()["max_upload_bytes"], 450 * 1024 * 1024)
        self.assertIn("no-store", response.headers["cache-control"])

    def test_upload_returns_result_and_removes_temporary_files(self) -> None:
        response = self.client.post("/diarize", files={"file": ("voice.wav", wav_bytes(), "audio/wav")})
        self.assertEqual(response.status_code, 202)
        job = wait_job(self.client, response.json()["job_id"])
        self.assertEqual(job["status"], "done")
        self.assertEqual(job["result"]["num_speakers"], 2)
        self.assertTrue(self.counter.paths)
        wait_removed(self.counter.paths[0].parent)

    def test_uploaded_filenames_cannot_choose_the_destination(self) -> None:
        response = self.client.post(
            "/diarize", files={"file": ("../../untrusted.wav", wav_bytes(), "audio/wav")}
        )
        self.assertEqual(response.status_code, 202)
        wait_job(self.client, response.json()["job_id"])
        self.assertEqual(self.counter.paths[0].name, "audio.wav")
        self.assertTrue(self.counter.paths[0].parent.name.startswith("spk_upload_"))

    def test_missing_empty_and_multiple_files_are_rejected(self) -> None:
        self.assertEqual(self.client.post("/diarize").status_code, 400)
        self.assertEqual(self.client.post(
            "/diarize", files={"file": ("empty.wav", b"", "audio/wav")}
        ).status_code, 400)
        self.assertEqual(self.client.post("/diarize", files=[
            ("file", ("a.wav", wav_bytes(), "audio/wav")),
            ("file", ("b.wav", wav_bytes(), "audio/wav")),
        ]).status_code, 400)
        with self.app.state.store._connection() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0], 0)

    def test_bad_multipart_is_a_clear_client_error(self) -> None:
        response = self.client.post(
            "/diarize", content=b"bad multipart",
            headers={"Content-Type": "multipart/form-data"},
        )
        self.assertEqual(response.status_code, 400)

    def test_file_size_is_enforced_even_with_small_multipart_overhead(self) -> None:
        client = TestClient(create_app(replace(self.settings, max_upload_bytes=1024)))
        response = client.post("/diarize", files={"file": ("large.wav", b"x" * 2048, "audio/wav")})
        self.assertEqual(response.status_code, 413)
        self.assertFalse(self.counter.paths)

    def test_chunked_upload_cannot_bypass_the_request_limit(self) -> None:
        client = TestClient(create_app(replace(self.settings, max_upload_bytes=1024)))
        parts = [
            b'--boundary\r\nContent-Disposition: form-data; name="file"; filename="large.wav"\r\n'
            b'Content-Type: audio/wav\r\n\r\n',
            b"x" * (128 * 1024), b"\r\n--boundary--\r\n",
        ]
        response = client.post(
            "/diarize", content=iter(parts),
            headers={"Content-Type": "multipart/form-data; boundary=boundary"},
        )
        self.assertEqual(response.status_code, 413)
        self.assertFalse(self.counter.paths)

    def test_invalid_audio_is_a_structured_job_error(self) -> None:
        self.counter.error = InvalidAudio("No readable audio stream")
        response = self.client.post("/diarize", files={"file": ("bad.webm", b"bad", "audio/webm")})
        job = wait_job(self.client, response.json()["job_id"])
        self.assertEqual(job["status"], "error")
        self.assertEqual(job["code"], "invalid_audio")
        wait_removed(self.counter.paths[0].parent)

    def test_unknown_and_expired_jobs_are_not_polled_forever(self) -> None:
        self.assertEqual(self.client.get("/jobs/missing").status_code, 404)
        self.harness.close()
        store = self.app.state.store
        store.enqueue("expired", Path("unused"))
        store.claim()
        store.finish("expired", error="test", code="test")
        store.enqueue("active", Path("unused"))
        store.claim()
        with patch("app.jobs.time.time", return_value=time.time() + 7200):
            self.assertEqual(self.client.get("/jobs/expired").status_code, 404)
            self.assertEqual(self.client.get("/jobs/active").json()["status"], "running")

    def test_running_job_does_not_block_http_and_queue_limits_work(self) -> None:
        counter = BlockingCounter()
        self.harness.close()
        settings = replace(self.settings, max_pending_jobs=1)
        self.harness = WorkerHarness(counter, settings).start()
        app = create_app(settings)
        client = TestClient(app)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(
                client.post, "/diarize",
                files={"file": ("first.wav", wav_bytes(), "audio/wav")},
            )
            try:
                self.assertTrue(counter.entered.wait(3))
                job_id = pending.result(timeout=3).json()["job_id"]
                self.assertEqual(client.get("/jobs/" + job_id).json()["status"], "running")
                self.assertEqual(client.get("/healthz").status_code, 200)
                other = client.post("/diarize", files={"file": ("second.wav", wav_bytes(), "audio/wav")})
                self.assertEqual(other.status_code, 429)
            finally:
                counter.release.set()
            self.assertEqual(pending.result(timeout=5).status_code, 202)
        self.assertEqual(wait_job(client, job_id)["status"], "done")

    def test_page_is_available_while_models_are_loading(self) -> None:
        entered = threading.Event()
        release = threading.Event()

        def load(settings: WebSettings) -> StubCounter:
            entered.set()
            if not release.wait(5):
                raise RuntimeError("warmup test was not released")
            return StubCounter()

        self.harness.close()
        with patch("app.worker.load_models", side_effect=load):
            self.harness = WorkerHarness(None, self.settings).start(wait=False)
            with TestClient(create_app(self.settings)) as client:
                try:
                    self.assertTrue(entered.wait(3))
                    self.assertEqual(client.get("/").status_code, 200)
                    response = client.get("/healthz")
                    self.assertEqual(response.status_code, 503)
                    self.assertEqual(response.json()["status"], "loading")
                    self.assertEqual(client.post("/diarize").status_code, 503)
                finally:
                    release.set()
                for _ in range(100):
                    if client.get("/healthz").status_code == 200:
                        break
                    time.sleep(.01)
                self.assertTrue(client.get("/healthz").json()["ok"])

    def test_missing_models_do_not_prevent_the_website_from_opening(self) -> None:
        self.harness.close()
        with patch("app.worker.load_models", side_effect=RuntimeError("missing model dependency")):
            self.harness = WorkerHarness(None, self.settings).start(wait=False)
            with TestClient(create_app(self.settings)) as client:
                for _ in range(100):
                    if client.get("/healthz").json()["status"] == "error":
                        break
                    time.sleep(.01)
                self.assertEqual(client.get("/").status_code, 200)
                self.assertEqual(client.get("/healthz").json()["status"], "error")
                self.assertEqual(client.post("/diarize").status_code, 503)
            self.harness.close()
            self.assertEqual(len(self.harness.errors), 1)
            self.harness.errors.clear()


if __name__ == "__main__":
    unittest.main()
