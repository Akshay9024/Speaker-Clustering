"""Persistence, atomic ownership and shared capacity checks without models."""

from __future__ import annotations

import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from app.jobs import JobStore, QueueFull
from app.settings import WebSettings
from app.worker import WorkerAlreadyRunning, inference_lock


class JobStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.settings = WebSettings(state_dir=Path(self.directory.name) / "state")
        self.store = JobStore(self.settings)

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_constructor_does_not_create_runtime_files(self) -> None:
        self.assertFalse(self.settings.state_dir.exists())

    def test_results_are_shared_and_survive_store_recreation(self) -> None:
        self.store.enqueue("one", Path("one.wav"))
        other = JobStore(self.settings)
        self.assertEqual(other.get("one").status, "queued")
        self.assertEqual(other.claim().job_id, "one")
        result = {"num_speakers": 2, "num_segments": 4, "speech_sec": 3.0, "duration_sec": 4.0, "device": "cpu"}
        other.finish("one", result=result)
        self.assertEqual(JobStore(self.settings).get("one").result, result)

    def test_global_capacity_is_atomic_across_connections(self) -> None:
        settings = replace(self.settings, max_pending_jobs=2)

        def submit(index: int) -> bool:
            try:
                JobStore(settings).enqueue(str(index), Path(f"{index}.wav"))
                return True
            except QueueFull:
                return False

        with ThreadPoolExecutor(max_workers=8) as pool:
            accepted = list(pool.map(submit, range(8)))
        self.assertEqual(sum(accepted), 2)

    def test_simultaneous_claims_never_duplicate_a_job(self) -> None:
        for index in range(6):
            self.store.enqueue(str(index), Path(f"{index}.wav"))

        def claim(index: int) -> str | None:
            job = JobStore(self.settings).claim()
            return job.job_id if job else None

        with ThreadPoolExecutor(max_workers=8) as pool:
            claimed = [name for name in pool.map(claim, range(8)) if name is not None]
        self.assertEqual(len(claimed), 6)
        self.assertEqual(len(set(claimed)), 6)

    def test_only_terminal_jobs_expire(self) -> None:
        self.store.enqueue("done", Path("one.wav"))
        self.store.claim()
        self.store.finish("done", error="invalid", code="invalid_audio")
        self.store.enqueue("running", Path("two.wav"))
        self.store.claim()
        self.store.enqueue("queued", Path("three.wav"))
        with patch("app.jobs.time.time", return_value=time.time() + 7200):
            self.assertIsNone(self.store.get("done"))
            self.assertEqual(self.store.get("running").status, "running")
            self.assertEqual(self.store.get("queued").status, "queued")

    def test_restart_reports_interrupted_jobs_and_keeps_queued_jobs(self) -> None:
        self.store.enqueue("interrupted", Path("one.wav"))
        self.store.claim()
        self.store.enqueue("waiting", Path("two.wav"))
        interrupted = self.store.recover_interrupted()
        self.assertEqual([job.job_id for job in interrupted], ["interrupted"])
        self.assertEqual(self.store.get("interrupted").code, "worker_restarted")
        self.assertEqual(self.store.claim().job_id, "waiting")

    def test_stale_heartbeat_cannot_advertise_ready(self) -> None:
        self.assertFalse(self.store.readiness()["ok"])
        self.store.announce("ready", "cpu")
        self.assertTrue(self.store.readiness()["ok"])
        with patch("app.jobs.time.time", return_value=time.time() + 60):
            self.assertEqual(self.store.readiness()["status"], "offline")

    def test_second_model_owner_is_rejected_and_lock_is_released(self) -> None:
        with inference_lock(self.store):
            with self.assertRaises(WorkerAlreadyRunning):
                with inference_lock(JobStore(self.settings)):
                    self.fail("A second model service acquired the same lock")
        with inference_lock(JobStore(self.settings)):
            pass

    def test_finished_results_are_bounded_without_pruning_active_work(self) -> None:
        store = JobStore(replace(self.settings, retained_jobs=2))
        for index in range(4):
            store.enqueue(str(index), Path(f"{index}.wav"))
            store.claim()
            store.finish(str(index), error="test", code="test")
        self.assertIsNone(store.get("0"))
        self.assertIsNone(store.get("1"))
        self.assertIsNotNone(store.get("2"))
        self.assertIsNotNone(store.get("3"))


if __name__ == "__main__":
    unittest.main()
