"""One model owner per state directory, with bounded CPU decode prefetch."""

from __future__ import annotations

import fcntl
import logging
import os
import shutil
import signal
import sqlite3
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from app.infer import AudioTooLong, InvalidAudio, PreparedAudio, SpeakerCounter
from app.jobs import Job, JobStore
from app.settings import WebSettings

_LOG = logging.getLogger(__name__)


class WorkerAlreadyRunning(RuntimeError):
    """Another process already owns this queue's models and GPU execution."""


@contextmanager
def inference_lock(store: JobStore) -> Iterator[None]:
    """Hold a host process lock until all model execution and cleanup have stopped."""
    store.initialize()
    with (store.settings.state_dir / "inference.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise WorkerAlreadyRunning("An inference service already owns this state directory.") from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def load_models(settings: WebSettings) -> SpeakerCounter:
    """Load models only in the inference process, never in an HTTP worker."""
    counter = SpeakerCounter(
        config_path=settings.config_path, token=os.environ.get("HF_TOKEN"),
        max_duration_sec=settings.max_duration_sec, decode_timeout_sec=settings.decode_timeout_sec,
        eigen_batch_size=settings.eigen_batch_size,
    )
    counter.warmup()
    return counter


def _remove_upload(store: JobStore, job: Job) -> None:
    directory = job.upload_path.parent
    # Never recursively remove a path outside the directory created by this API.
    if directory.parent.resolve() != store.uploads.resolve():
        raise ValueError("Job upload path is outside the service upload directory")
    try:
        shutil.rmtree(directory)
    except FileNotFoundError:
        return
    except OSError:
        _LOG.exception("Could not remove upload for job %s", job.job_id)


class InferenceWorker:
    """Process one GPU job while preparing at most one following recording."""

    def __init__(self, settings: WebSettings, counter: SpeakerCounter | None = None) -> None:
        self.settings = settings
        self.store = JobStore(settings)
        self.counter = counter

    def _heartbeat(self, stop: threading.Event) -> None:
        while not stop.wait(self.settings.heartbeat_sec):
            try:
                self.store.heartbeat()
            except sqlite3.Error:
                _LOG.exception("Could not update processing-service heartbeat")

    def _prepare(self, job: Job) -> PreparedAudio:
        if self.counter is None:
            raise RuntimeError("Models are not ready")
        return self.counter.prepare(job.upload_path, decode_dir=job.upload_path.parent / "decoded")

    def _error(self, job: Job, exc: Exception) -> None:
        if isinstance(exc, (AudioTooLong, InvalidAudio)):
            code = "too_long" if isinstance(exc, AudioTooLong) else "invalid_audio"
            error = str(exc)
        else:
            _LOG.exception("Speaker analysis failed for job %s", job.job_id)
            code = "analysis_failed"
            error = "Analysis failed. Please try a shorter clip or check the server logs."
        self.store.finish(job.job_id, error=error, code=code)

    def _process(self, job: Job, future: Future[PreparedAudio]) -> None:
        prepared = None
        terminal = False
        try:
            prepared = future.result()
            self.store.stage(job.job_id, "analysing")
            if self.counter is None:
                raise RuntimeError("Models are not ready")
            result = self.counter.count_prepared(prepared)
            self.store.finish(job.job_id, result=result)
            terminal = True
        except Exception as exc:
            self._error(job, exc)
            terminal = True
        finally:
            if prepared is not None:
                try:
                    prepared.cleanup()
                except OSError:
                    _LOG.exception("Could not remove decoded audio for job %s", job.job_id)
            if terminal:
                _remove_upload(self.store, job)

    def _loop(self, stop: threading.Event) -> None:
        pending: tuple[Job, Future[PreparedAudio]] | None = None
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="audio-prepare") as pool:
            try:
                while not stop.is_set():
                    if pending is None:
                        job = self.store.claim()
                        if job is None:
                            stop.wait(self.settings.poll_sec)
                            continue
                        pending = (job, pool.submit(self._prepare, job))
                    job, future = pending
                    pending = None
                    # Bound prefetch to one queued recording and one decoding thread.
                    if self.settings.prefetch_decode and not stop.is_set():
                        following = self.store.claim()
                        if following is not None:
                            pending = (following, pool.submit(self._prepare, following))
                    self._process(job, future)
            finally:
                if pending is not None:
                    job, future = pending
                    try:
                        prepared = future.result()
                        prepared.cleanup()
                    except Exception:
                        _LOG.exception("Could not finish prefetched audio during shutdown")
                    self.store.requeue(job.job_id)

    def run(self, stop: threading.Event) -> None:
        """Own the queue exclusively, recover crashes and serve until a graceful stop."""
        with inference_lock(self.store):
            for job in self.store.recover_interrupted():
                _remove_upload(self.store, job)
            self.store.announce("loading")
            heartbeat_stop = threading.Event()
            heartbeat = threading.Thread(target=self._heartbeat, args=(heartbeat_stop,), daemon=True)
            heartbeat.start()
            failed = False
            try:
                if self.counter is None:
                    self.counter = load_models(self.settings)
                self.store.announce("ready", self.counter.device)
                _LOG.info("Processing service ready on %s; state=%s", self.counter.device, self.settings.state_dir)
                self._loop(stop)
            except BaseException:
                failed = True
                self.store.announce("error")
                raise
            finally:
                heartbeat_stop.set()
                heartbeat.join()
                if not failed:
                    self.store.announce("stopped", self.counter.device if self.counter else None)


def main() -> None:
    """Run independently when HTTP workers are managed by an external supervisor."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    stop = threading.Event()

    def request_stop(signum: int, frame: object) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    InferenceWorker(WebSettings.from_env()).run(stop)


if __name__ == "__main__":
    main()
