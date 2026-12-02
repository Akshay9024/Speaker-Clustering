"""Small transactional queue shared by processes on one GPU host."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Literal, cast

from app.settings import WebSettings

if TYPE_CHECKING:
    from app.infer import CountResult

JobStatus = Literal["queued", "running", "done", "error"]


class QueueFull(RuntimeError):
    """The global pending-job limit has been reached."""


@dataclass(frozen=True)
class Job:
    """One persisted upload and its current processing state."""

    job_id: str
    status: JobStatus
    upload_path: Path
    created_at: float
    updated_at: float
    stage: str
    result: CountResult | None = None
    error: str | None = None
    code: str | None = None

    def payload(self) -> dict[str, object]:
        """Return the existing browser API schema plus an optional processing stage."""
        body: dict[str, object] = {"job_id": self.job_id, "status": self.status, "stage": self.stage}
        if self.result is not None:
            body["result"] = self.result
        if self.error is not None:
            body.update(error=self.error, code=self.code)
        return body


class JobStore:
    """Use short SQLite transactions; never hold a database lock during inference."""

    def __init__(self, settings: WebSettings) -> None:
        self.settings = settings
        self.path = settings.state_dir / "jobs.sqlite3"
        self.uploads = settings.state_dir / "uploads"
        self._initialized = False
        self._init_lock = threading.Lock()

    def initialize(self) -> None:
        """Create metadata lazily, so importing the HTTP app has no disk side effects."""
        with self._init_lock:
            if self._initialized:
                return
            self.settings.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.uploads.mkdir(mode=0o700, exist_ok=True)
            with sqlite3.connect(self.path, timeout=10.0) as connection:
                # The default rollback journal is sufficient for tiny metadata transactions.
                connection.executescript("""
                    CREATE TABLE IF NOT EXISTS jobs (
                        job_id TEXT PRIMARY KEY,
                        status TEXT NOT NULL CHECK(status IN ('queued', 'running', 'done', 'error')),
                        upload_path TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL,
                        stage TEXT NOT NULL,
                        result TEXT,
                        error TEXT,
                        code TEXT
                    );
                    CREATE INDEX IF NOT EXISTS jobs_status_created ON jobs(status, created_at);
                    CREATE TABLE IF NOT EXISTS worker (
                        singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
                        pid INTEGER NOT NULL,
                        status TEXT NOT NULL,
                        device TEXT,
                        heartbeat REAL NOT NULL
                    );
                """)
            os.chmod(self.path, 0o600)
            self._initialized = True

    @contextmanager
    def _connection(self, write: bool = False) -> Iterator[sqlite3.Connection]:
        self.initialize()
        connection = sqlite3.connect(self.path, timeout=10.0)
        connection.row_factory = sqlite3.Row
        try:
            if write:
                connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _prune(self, connection: sqlite3.Connection) -> None:
        connection.execute(
            "DELETE FROM jobs WHERE status IN ('done','error') AND updated_at < ?",
            (time.time() - self.settings.job_ttl_sec,),
        )
        excess = connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] - self.settings.retained_jobs
        if excess > 0:
            connection.execute(
                "DELETE FROM jobs WHERE job_id IN (SELECT job_id FROM jobs "
                "WHERE status IN ('done','error') ORDER BY updated_at, job_id LIMIT ?)",
                (excess,),
            )

    @staticmethod
    def _job(row: sqlite3.Row) -> Job:
        return Job(
            job_id=row["job_id"], status=cast(JobStatus, row["status"]),
            upload_path=Path(row["upload_path"]), created_at=row["created_at"],
            updated_at=row["updated_at"], stage=row["stage"],
            result=cast("CountResult", json.loads(row["result"])) if row["result"] is not None else None,
            error=row["error"], code=row["code"],
        )

    def enqueue(self, job_id: str, path: Path) -> None:
        """Atomically enforce capacity across all HTTP workers and accept a saved file."""
        with self._connection(write=True) as connection:
            self._prune(connection)
            pending = connection.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]
            if pending >= self.settings.max_pending_jobs:
                raise QueueFull("The analysis queue is full. Please try again shortly.")
            now = time.time()
            connection.execute(
                "INSERT INTO jobs(job_id,status,upload_path,created_at,updated_at,stage) VALUES(?,?,?,?,?,?)",
                (job_id, "queued", str(path), now, now, "queued"),
            )

    def get(self, job_id: str) -> Job | None:
        """Read any worker's job; active jobs never expire while being processed."""
        with self._connection() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        job = self._job(row)
        if job.status in ("done", "error") and time.time() - job.updated_at > self.settings.job_ttl_sec:
            with self._connection(write=True) as connection:
                self._prune(connection)
            return None
        return job

    def claim(self) -> Job | None:
        """Claim the oldest queued job exactly once, using a single write transaction."""
        with self._connection(write=True) as connection:
            row = connection.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created_at,job_id LIMIT 1").fetchone()
            if row is None:
                return None
            connection.execute(
                "UPDATE jobs SET status='running',stage='preparing',updated_at=? WHERE job_id=?",
                (time.time(), row["job_id"]),
            )
            claimed = connection.execute("SELECT * FROM jobs WHERE job_id=?", (row["job_id"],)).fetchone()
            return self._job(claimed)

    def stage(self, job_id: str, stage: str) -> None:
        """Publish a running job's current stage without changing its identity."""
        with self._connection(write=True) as connection:
            connection.execute(
                "UPDATE jobs SET stage=?,updated_at=? WHERE job_id=? AND status='running'",
                (stage, time.time(), job_id),
            )

    def finish(self, job_id: str, result: CountResult | None = None, error: str | None = None, code: str | None = None) -> None:
        """Persist a terminal result before its uploaded audio is cleaned up."""
        if (result is None) == (error is None):
            raise ValueError("Provide exactly one of result or error")
        status = "done" if result is not None else "error"
        with self._connection(write=True) as connection:
            cursor = connection.execute(
                "UPDATE jobs SET status=?,stage=?,updated_at=?,result=?,error=?,code=? "
                "WHERE job_id=? AND status='running'",
                (status, status, time.time(), json.dumps(result, allow_nan=False) if result is not None else None, error, code, job_id),
            )
            if cursor.rowcount != 1:
                raise RuntimeError(f"Job {job_id} was not running")
            self._prune(connection)

    def requeue(self, job_id: str) -> None:
        """Return a prefetched job to the queue during an orderly shutdown."""
        with self._connection(write=True) as connection:
            connection.execute(
                "UPDATE jobs SET status='queued',stage='queued',updated_at=? WHERE job_id=? AND status='running'",
                (time.time(), job_id),
            )

    def recover_interrupted(self) -> list[Job]:
        """Report interrupted jobs explicitly; callers must own the GPU service lock."""
        with self._connection(write=True) as connection:
            rows = connection.execute("SELECT * FROM jobs WHERE status='running'").fetchall()
            connection.execute(
                "UPDATE jobs SET status='error',stage='error',updated_at=?,code='worker_restarted',"
                "error='The processing service restarted during analysis. Please upload the recording again.' "
                "WHERE status='running'", (time.time(),),
            )
        return [self._job(row) for row in rows]

    def announce(self, status: str, device: str | None = None) -> None:
        """Set readiness for the process that owns the inference lock."""
        with self._connection(write=True) as connection:
            connection.execute(
                "INSERT INTO worker VALUES(1,?,?,?,?) ON CONFLICT(singleton) DO UPDATE SET "
                "pid=excluded.pid,status=excluded.status,device=excluded.device,heartbeat=excluded.heartbeat",
                (os.getpid(), status, device, time.time()),
            )

    def heartbeat(self) -> None:
        """Keep readiness live while models load or a long GPU job runs."""
        with self._connection(write=True) as connection:
            connection.execute("UPDATE worker SET heartbeat=? WHERE singleton=1 AND pid=?", (time.time(), os.getpid()))

    def readiness(self) -> dict[str, object]:
        """Return shared readiness; a dead or stalled service is never advertised ready."""
        with self._connection() as connection:
            row = connection.execute("SELECT * FROM worker WHERE singleton=1").fetchone()
        status = "offline" if row is None else row["status"]
        if row is not None and time.time() - row["heartbeat"] > self.settings.worker_stale_sec:
            status = "offline"
        return {"ok": status == "ready", "status": status, "device": row["device"] if row else None}
