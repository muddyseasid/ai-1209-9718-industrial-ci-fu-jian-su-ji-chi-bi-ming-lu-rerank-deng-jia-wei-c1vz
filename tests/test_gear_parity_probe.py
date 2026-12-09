import unittest

from servo_ratio_rank.gear_parity_probe.service import (
    generate_synthetic_gear_pairs,
    run_fault_replay,
    run_linear_scaling_bench,
    verify_five_way_parity,
)


class TestGearParityProbe(unittest.TestCase):
    def test_five_way_parity_all_modes_match(self) -> None:
        pairs = generate_synthetic_gear_pairs(36, seed=21, include_padding=True, include_sentinels=True)
        result = verify_five_way_parity(pairs, seed=31)
        self.assertTrue(result.passed)
        self.assertLessEqual(result.max_weight_diff, 1e-11)
        self.assertLessEqual(result.max_loss_diff, 1e-11)
        self.assertLessEqual(result.max_grad_diff, 1e-11)

    def test_five_way_parity_with_prime_batch_and_multiple_shards(self) -> None:
        pairs = generate_synthetic_gear_pairs(53, seed=77, include_padding=False, include_sentinels=False)
        result = verify_five_way_parity(pairs, weights=(0.3, -0.2, 0.4, 0.1, -0.1, 0.25), seed=99)
        self.assertTrue(result.passed)
        self.assertEqual(len(result.mode_weights), 5)

    def test_linear_scaling_bench_bounded_memory(self) -> None:
        metrics = run_linear_scaling_bench(items=300, batch_size=30, seed=5)
        self.assertEqual(metrics.items, 300)
        self.assertGreater(metrics.throughput_items_per_sec, 0.0)
        self.assertGreater(metrics.peak_memory_kb, 0.0)
        self.assertGreater(metrics.linear_scaling_ratio, 0.0)

    def test_fault_replay_all_scenarios_pass(self) -> None:
        report = run_fault_replay(seed=19)
        self.assertTrue(report.all_passed)
        self.assertGreaterEqual(len(report.scenarios), 4)

    def test_synthetic_generator_deterministic_per_seed(self) -> None:
        p1 = generate_synthetic_gear_pairs(12, seed=88, include_padding=True)
        p2 = generate_synthetic_gear_pairs(12, seed=88, include_padding=True)
        self.assertEqual(p1, p2)


if __name__ == "__main__":
    unittest.main()
