"""Full-search equivalence checks for the optional batched eigensolver."""

from __future__ import annotations

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score

from nmesc.config import ClusteringConfig
from nmesc.nme_sc import estimate


class BatchedClusteringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.threads)

    def embeddings(self, per_speaker: int = 12) -> np.ndarray:
        """Generate repeatable separated speakers without loading an encoder."""
        rng = np.random.default_rng(0)
        centers = rng.normal(size=(3, 16))
        return np.vstack([center + rng.normal(scale=.1, size=(per_speaker, 16)) for center in centers]).astype(np.float32)

    def assert_equivalent(self, cfg: ClusteringConfig, embeddings: np.ndarray | None = None) -> None:
        """Require identical decisions and equivalent partitions over the full grid."""
        embeddings = self.embeddings() if embeddings is None else embeddings
        baseline = estimate(embeddings, replace(cfg, eigen_batch_size=1))
        progress: list[tuple[int, int]] = []
        candidate = estimate(embeddings, cfg, lambda done, total: progress.append((done, total)))
        self.assertEqual((baseline.k, baseline.p, baseline.n_segments), (candidate.k, candidate.p, candidate.n_segments))
        self.assertEqual(adjusted_rand_score(baseline.labels, candidate.labels), 1.0)
        np.testing.assert_array_equal(baseline.p_values, candidate.p_values)
        np.testing.assert_array_equal(baseline.k_values, candidate.k_values)
        np.testing.assert_allclose(baseline.r_values, candidate.r_values, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(baseline.eigenvalues, candidate.eigenvalues, rtol=1e-4, atol=1e-5)
        self.assertEqual(progress, [(i + 1, len(candidate.p_values)) for i in range(len(candidate.p_values))])

    def test_full_grid_matches_for_both_laplacians_and_precisions(self) -> None:
        for laplacian in ("unnormalized", "sym_norm"):
            for dtype in ("float32", "float64"):
                with self.subTest(laplacian=laplacian, dtype=dtype):
                    self.assert_equivalent(ClusteringConfig(
                        device="cpu", p_min=3, k_max=5, laplacian=laplacian,
                        dtype=dtype, eigen_batch_size=4,
                    ))

    def test_original_stride_and_final_short_batch_are_preserved(self) -> None:
        self.assert_equivalent(ClusteringConfig(device="cpu", p_min=3, k_max=5, p_stride=2, eigen_batch_size=3))

    def test_memory_cap_reduces_batch_without_skipping_candidates(self) -> None:
        from nmesc import nme_sc

        with patch("nmesc.nme_sc._batch_eigenvalues", wraps=nme_sc._batch_eigenvalues) as solve:
            self.assert_equivalent(
                ClusteringConfig(device="cpu", p_min=3, k_max=5, eigen_batch_size=1000, eigen_batch_memory_mb=1),
                self.embeddings(per_speaker=96),
            )
        self.assertTrue(solve.call_args_list)
        self.assertTrue(all(len(call.args[1]) == 1 for call in solve.call_args_list))

    def test_cuda_allocation_failure_retries_same_candidates_in_smaller_batches(self) -> None:
        from nmesc import nme_sc

        original = nme_sc._batch_eigenvalues
        attempts: list[int] = []

        def bounded(order: torch.Tensor, candidates: np.ndarray, cfg: ClusteringConfig, dtype: torch.dtype) -> torch.Tensor:
            attempts.append(len(candidates))
            if len(candidates) > 1:
                raise torch.cuda.OutOfMemoryError("simulated allocation failure")
            return original(order, candidates, cfg, dtype)

        with patch("nmesc.nme_sc._batch_eigenvalues", side_effect=bounded), patch("torch.cuda.empty_cache"):
            with self.assertLogs("nmesc.nme_sc", level="WARNING"):
                self.assert_equivalent(ClusteringConfig(device="cpu", p_min=3, k_max=5, eigen_batch_size=4))
        self.assertIn(4, attempts)
        self.assertIn(2, attempts)
        self.assertIn(1, attempts)

    def test_trivial_and_shortcut_paths_remain_identical(self) -> None:
        for n in (0, 1):
            for batch in (1, 4):
                result = estimate(np.ones((n, 16), dtype=np.float32), ClusteringConfig(device="cpu", eigen_batch_size=batch))
                self.assertEqual((result.k, result.n_segments), (1, n))


if __name__ == "__main__":
    unittest.main()
