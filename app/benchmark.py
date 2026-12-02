"""Compare the original full search with optional batching before enabling it."""

from __future__ import annotations

import argparse
import json
import random
import sys
import statistics
import time
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, TypeVar

import numpy as np
import torch

from app.infer import CountResult, SpeakerCounter
from nmesc.config import ClusteringConfig, load_config
from nmesc.nme_sc import NmeScResult, estimate

_T = TypeVar("_T")
_RTOL = 1e-4
_ATOL = 1e-5


def timed(operation: Callable[[], _T], device: str) -> tuple[_T, float, int | None]:
    """Measure completed work, including CUDA synchronization and peak allocation."""
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    result = operation()
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated(device) if device.startswith("cuda") else None
    return result, elapsed, peak


def partitions_equal(reference: np.ndarray, candidate: np.ndarray) -> bool:
    """Require the same partition, allowing only a bijective renaming of speaker IDs."""
    if reference.shape != candidate.shape:
        return False
    pairs = np.column_stack((reference, candidate))
    return len(np.unique(pairs, axis=0)) == len(np.unique(reference)) == len(np.unique(candidate))


def compare(reference: NmeScResult, candidate: NmeScResult) -> dict[str, object]:
    """Gate batching on unchanged decisions, candidate coverage and label partitions."""
    partitions_match = partitions_equal(reference.labels, candidate.labels)
    decisions_match = (
        reference.k, reference.p, reference.n_segments, reference.n_components, reference.single_speaker_shortcut
    ) == (
        candidate.k, candidate.p, candidate.n_segments, candidate.n_components, candidate.single_speaker_shortcut
    )
    sweep_matches = (
        np.array_equal(reference.p_values, candidate.p_values)
        and np.array_equal(reference.k_values, candidate.k_values)
        and np.allclose(reference.r_values, candidate.r_values, rtol=_RTOL, atol=_ATOL)
        and np.allclose(reference.eigenvalues, candidate.eigenvalues, rtol=_RTOL, atol=_ATOL)
    )
    return {
        "equivalence_pass": bool(decisions_match and partitions_match and sweep_matches),
        "decisions_match": bool(decisions_match), "partitions_match": bool(partitions_match),
        "full_search_matches": bool(sweep_matches), "reference_speakers": reference.k,
        "candidate_speakers": candidate.k, "reference_p": reference.p, "candidate_p": candidate.p,
    }


def benchmark_embeddings(paths: list[Path], cfg: ClusteringConfig, batch_size: int, device: str, repeats: int = 3) -> list[dict[str, object]]:
    """Compare full recordings' cached embeddings without rerunning speech models."""
    reports: list[dict[str, object]] = []
    for path in paths:
        embeddings = np.load(path, allow_pickle=False)
        baseline = replace(cfg, device=device, eigen_batch_size=1, p_min=min(cfg.p_min, max(1, len(embeddings) - 1)))
        candidate = replace(baseline, eigen_batch_size=batch_size)
        # Warm the libraries on a small separate problem; measured runs use every segment and candidate.
        warm = embeddings[: min(16, len(embeddings))]
        warm_cfg = replace(baseline, p_min=1, p_max_abs=1)
        estimate(warm, warm_cfg)
        baseline_times: list[float] = []
        candidate_times: list[float] = []
        checks: list[bool] = []
        baseline_peaks: list[int] = []
        candidate_peaks: list[int] = []
        reference: NmeScResult | None = None
        baseline_repeatable = True
        for repeat in range(repeats):
            runs: dict[int, tuple[NmeScResult, float, int | None]] = {}
            for size in ((1, batch_size) if repeat % 2 == 0 else (batch_size, 1)):
                current = baseline if size == 1 else candidate
                runs[size] = timed(lambda: estimate(embeddings, current), device)
            original, original_sec, original_peak = runs[1]
            optimized, optimized_sec, optimized_peak = runs[batch_size]
            baseline_times.append(original_sec)
            candidate_times.append(optimized_sec)
            if original_peak is not None:
                baseline_peaks.append(original_peak)
            if optimized_peak is not None:
                candidate_peaks.append(optimized_peak)
            if reference is not None:
                baseline_repeatable = baseline_repeatable and bool(compare(reference, original)["equivalence_pass"])
            reference = original
            checks.append(bool(compare(original, optimized)["equivalence_pass"]))
        original_sec = statistics.median(baseline_times)
        optimized_sec = statistics.median(candidate_times)
        reports.append({
            "file": str(path), "segments": len(embeddings), "search_candidates": len(original.p_values),
            "baseline_sec": original_sec, "candidate_sec": optimized_sec,
            "speedup": original_sec / optimized_sec, "baseline_peak_bytes": max(baseline_peaks, default=None),
            "candidate_peak_bytes": max(candidate_peaks, default=None), **compare(original, optimized),
            "baseline_samples_sec": baseline_times, "candidate_samples_sec": candidate_times,
            "baseline_repeatable": baseline_repeatable, "equivalence_pass": all(checks) and baseline_repeatable,
        })
        print(f"Compared {path.name}: {original_sec:.3f}s -> {optimized_sec:.3f}s; equivalence={reports[-1]['equivalence_pass']}", file=sys.stderr, flush=True)
    return reports


def benchmark_audio(paths: list[Path], config: Path, batch_size: int, device: str, repeats: int = 3) -> list[dict[str, object]]:
    """Compare the actual website pipeline, reusing the same loaded models."""
    counter = SpeakerCounter(config_path=config, device=device, eigen_batch_size=1)
    counter.warmup()
    reports: list[dict[str, object]] = []
    for path in paths:
        baseline_times: list[float] = []
        candidate_times: list[float] = []
        samples: list[dict[str, object]] = []
        for repeat in range(repeats):
            runs: dict[int, tuple[CountResult, float, int | None]] = {}
            stages: dict[int, dict[str, float]] = {}
            for size in ((1, batch_size) if repeat % 2 == 0 else (batch_size, 1)):
                counter.cfg.clustering = replace(counter.cfg.clustering, eigen_batch_size=size)
                runs[size] = timed(lambda: counter.count(path), device)
                stages[size] = dict(counter.last_timings)
            original, original_sec, original_peak = runs[1]
            optimized, optimized_sec, optimized_peak = runs[batch_size]
            baseline_times.append(original_sec)
            candidate_times.append(optimized_sec)
            samples.append({
                "equivalence_pass": original == optimized, "baseline_result": original,
                "candidate_result": optimized, "baseline_stages": stages[1],
                "candidate_stages": stages[batch_size], "baseline_peak_bytes": original_peak,
                "candidate_peak_bytes": optimized_peak,
            })
        original_sec = statistics.median(baseline_times)
        optimized_sec = statistics.median(candidate_times)
        baseline_repeatable = all(sample["baseline_result"] == samples[0]["baseline_result"] for sample in samples)
        reports.append({
            "file": str(path), "baseline_sec": original_sec, "candidate_sec": optimized_sec,
            "speedup": original_sec / optimized_sec,
            "equivalence_pass": baseline_repeatable and all(bool(sample["equivalence_pass"]) for sample in samples),
            "baseline_repeatable": baseline_repeatable, "samples": samples,
            "baseline_samples_sec": baseline_times, "candidate_samples_sec": candidate_times,
        })
    return reports


def main() -> None:
    """Write a standalone comparison; never automatically change service settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/voxconverse.yaml"))
    parser.add_argument("--embeddings", type=Path, default=Path("work/voxconverse/embeddings"))
    parser.add_argument("--audio", type=Path, nargs="+")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-segments", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.batch_size < 2 or args.limit < 1 or args.repeats < 1 or (args.max_segments is not None and args.max_segments < 2):
        parser.error("batch-size must be >=2; limit/repeats >=1; max-segments >=2")
    if args.output is not None and args.output.exists():
        parser.error(f"Refusing to overwrite existing output: {args.output}")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; run GPU comparisons on the A5000 or explicitly select --device cpu")
    if args.device not in ("cpu", "cuda") and not args.device.startswith("cuda:"):
        parser.error("device must be cpu, cuda or cuda:<index>")
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(0)
    cfg = load_config(args.config)
    if args.audio:
        if any(not path.is_file() for path in args.audio):
            parser.error("Every --audio path must be an existing file")
        reports = benchmark_audio(args.audio, args.config, args.batch_size, args.device, args.repeats)
        mode = "full_audio_pipeline"
    else:
        candidates: list[tuple[int, Path]] = []
        for path in sorted(args.embeddings.glob("*.npy")):
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if array.ndim != 2 or len(array) < 2:
                continue
            if args.max_segments is None or len(array) <= args.max_segments:
                candidates.append((len(array), path))
        candidates.sort()
        if not candidates:
            parser.error("No eligible embeddings found; sync cached embeddings or supply --audio")
        indices = np.linspace(0, len(candidates) - 1, min(args.limit, len(candidates)), dtype=int)
        paths = [candidates[int(index)][1] for index in indices]
        reports = benchmark_embeddings(paths, cfg.clustering, args.batch_size, args.device, args.repeats)
        mode = "cached_embeddings_full_clustering"
    passed = all(bool(report["equivalence_pass"]) for report in reports)
    faster = all(float(report["speedup"]) > 1.0 for report in reports)
    output: dict[str, object] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "mode": mode,
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda, "device": args.device,
        "gpu": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None,
        "batch_size": args.batch_size,
        "baseline_config": asdict(replace(cfg.clustering, device=args.device, eigen_batch_size=1)),
        "candidate_config": asdict(replace(cfg.clustering, device=args.device, eigen_batch_size=args.batch_size)),
        "repeats": args.repeats, "statistic": "median with alternating execution order",
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "rtol": _RTOL, "atol": _ATOL, "equivalence_pass": passed,
        "faster_on_every_case": faster, "candidate_ready_for_review": passed and faster and args.device.startswith("cuda"),
        "cases": reports,
    }
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output = Path("results") / f"parallel_benchmark_{stamp}.json"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as report_file:
        json.dump(output, report_file, indent=2, allow_nan=False)
        report_file.write("\n")
    print(json.dumps(output, indent=2, allow_nan=False))
    print(f"Report saved to {args.output}", file=sys.stderr)
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
