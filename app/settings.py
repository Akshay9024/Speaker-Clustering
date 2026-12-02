"""Shared settings for HTTP processes and the single GPU service."""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent


def default_state_dir() -> Path:
    """Keep host-local runtime data separate from source and synced experiments."""
    checkout = hashlib.sha256(str(_ROOT).encode()).hexdigest()[:12]
    return Path(tempfile.gettempdir()) / f"speaker-counter-{os.getuid()}-{checkout}"


@dataclass(frozen=True)
class WebSettings:
    """Execution limits; model and research parameters remain in the YAML config."""

    config_path: Path = _ROOT / "configs/voxconverse.yaml"
    state_dir: Path = field(default_factory=default_state_dir)
    max_upload_bytes: int = 450 * 1024 * 1024
    max_duration_sec: float = 3600.0
    decode_timeout_sec: float = 120.0
    max_pending_jobs: int = 8
    retained_jobs: int = 128
    job_ttl_sec: float = 3600.0
    heartbeat_sec: float = 2.0
    worker_stale_sec: float = 30.0
    poll_sec: float = 0.1
    prefetch_decode: bool = True
    eigen_batch_size: int = 1

    def __post_init__(self) -> None:
        for name in ("max_upload_bytes", "max_pending_jobs", "retained_jobs", "eigen_batch_size"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("decode_timeout_sec", "job_ttl_sec", "heartbeat_sec", "worker_stale_sec", "poll_sec"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.worker_stale_sec <= self.heartbeat_sec:
            raise ValueError("worker_stale_sec must exceed heartbeat_sec")
        if not math.isfinite(self.max_duration_sec) or self.max_duration_sec < 0:
            raise ValueError("max_duration_sec must be finite and nonnegative")

    @classmethod
    def from_env(cls) -> WebSettings:
        """Read the same configuration in every process spawned by the launcher."""
        config = Path(os.environ.get("SPK_CONFIG", "configs/voxconverse.yaml")).expanduser()
        return cls(
            config_path=config if config.is_absolute() else _ROOT / config,
            state_dir=Path(os.environ.get("SPK_STATE_DIR", str(default_state_dir()))).expanduser().resolve(),
            max_upload_bytes=int(os.environ.get("SPK_MAX_UPLOAD_MB", "450")) * 1024 * 1024,
            max_duration_sec=float(os.environ.get("SPK_MAX_DURATION_SEC", "3600")),
            decode_timeout_sec=float(os.environ.get("SPK_DECODE_TIMEOUT_SEC", "120")),
            max_pending_jobs=int(os.environ.get("SPK_MAX_PENDING_JOBS", "8")),
            retained_jobs=int(os.environ.get("SPK_RETAINED_JOBS", "128")),
            job_ttl_sec=float(os.environ.get("SPK_JOB_TTL_SEC", "3600")),
            heartbeat_sec=float(os.environ.get("SPK_HEARTBEAT_SEC", "2")),
            worker_stale_sec=float(os.environ.get("SPK_WORKER_STALE_SEC", "30")),
            poll_sec=float(os.environ.get("SPK_QUEUE_POLL_SEC", "0.1")),
            prefetch_decode=os.environ.get("SPK_PREFETCH_DECODE", "1") == "1",
            eigen_batch_size=int(os.environ.get("SPK_CLUSTER_BATCH_SIZE", "1")),
        )
