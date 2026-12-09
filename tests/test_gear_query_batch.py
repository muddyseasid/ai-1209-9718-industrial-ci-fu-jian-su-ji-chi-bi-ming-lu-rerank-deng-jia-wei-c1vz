import unittest

from servo_ratio_rank.gear_query_batch.contracts import GearCandidatePair, WindowGateConfig
from servo_ratio_rank.gear_query_batch.service import (
    apply_window_gate,
    make_padding_pair,
    parse_candidate_pair,
    slice_micro_batches,
)


def _pair(pair_id: str, ts: int, pos_sku: str = "PGX-10", neg_sku: str = "PLE-20") -> GearCandidatePair:
    return GearCandidatePair(
        pair_id=pair_id,
        query_id="Q-100",
        pos_sku=pos_sku,
        neg_sku=neg_sku,
        catalog_shard="shard-helical",
        timestamp_ms=ts,
        policy_version="v1.0-baseline",
        pos_features=(1.2, 0.8, 1.5, 0.9, 0.95, 25.0),
        neg_features=(0.9, 0.4, 1.1, 0.7, 0.92, 20.0),
    )


class TestGearQueryBatch(unittest.TestCase):
    def test_future_window_leakage_is_blocked(self) -> None:
        cfg = WindowGateConfig(window_start_ms=10_000, window_end_ms=20_000, late_grace_ms=1_500)
        accepted, stats = apply_window_gate([_pair("P-IN", 19_500), _pair("P-FUTURE", 20_001)], cfg)
        self.assertEqual([p.pair_id for p in accepted], ["P-IN"])
        self.assertEqual(stats["rejected_future"], 1)

    def test_expired_late_query_rejected_while_grace_accepted(self) -> None:
        cfg = WindowGateConfig(window_start_ms=10_000, window_end_ms=20_000, late_grace_ms=1_500)
        accepted, stats = apply_window_gate(
            [_pair("P-EXPIRED", 8_499), _pair("P-GRACE", 8_500), _pair("P-CUR", 12_000)],
            cfg,
        )
        self.assertEqual([p.pair_id for p in accepted], ["P-GRACE", "P-CUR"])
        self.assertEqual(stats["rejected_expired"], 1)

    def test_self_comparison_and_empty_identifiers_rejected(self) -> None:
        cfg = WindowGateConfig(window_start_ms=10_000, window_end_ms=20_000, late_grace_ms=0)
        bad_same = _pair("P-SAME", 12_000, pos_sku="PGX-1", neg_sku="PGX-1")
        bad_empty = _pair("P-EMPTY", 12_000, pos_sku="", neg_sku="PLE-2")
        accepted, stats = apply_window_gate([bad_same, bad_empty, _pair("P-OK", 12_000)], cfg)
        self.assertEqual([p.pair_id for p in accepted], ["P-OK"])
        self.assertEqual(stats["rejected_invalid"], 2)

    def test_micro_batch_slicing_with_negative_slot_padding(self) -> None:
        cfg = WindowGateConfig(window_start_ms=10_000, window_end_ms=20_000, late_grace_ms=1_000)
        items = [_pair(f"P-{i}", 10_000 + i * 100) for i in range(5)]
        report = slice_micro_batches(items, cfg, batch_size=3, pad_to_batch=True)
        self.assertEqual(len(report.slices), 2)
        self.assertEqual(report.slices[0].valid_count, 3)
        self.assertEqual(report.slices[0].padding_count, 0)
        self.assertEqual(report.slices[1].valid_count, 2)
        self.assertEqual(report.slices[1].padding_count, 1)
        self.assertTrue(report.slices[1].pairs[-1].is_padding)
        self.assertEqual(report.slices[1].pairs[-1].pair_weight, 0.0)

    def test_parse_candidate_pair_validates_feature_length(self) -> None:
        with self.assertRaises(ValueError):
            parse_candidate_pair(
                {
                    "pair_id": "P-BAD",
                    "query_id": "Q-1",
                    "pos_sku": "A",
                    "neg_sku": "B",
                    "pos_features": [1.0, 2.0],
                    "neg_features": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                }
            )
        pad = make_padding_pair(1, "v1.0-baseline", 15_000)
        self.assertTrue(pad.is_padding)
        self.assertEqual(pad.pair_weight, 0.0)

    def test_canonical_key_independent_of_arrival_order(self) -> None:
        p1 = _pair("P-1", 10_000, pos_sku="PGX-1", neg_sku="PLE-2")
        p2 = _pair("P-2", 10_100, pos_sku="PGX-2", neg_sku="PLE-1")
        self.assertLess(p1.canonical_key(), p2.canonical_key())


if __name__ == "__main__":
    unittest.main()
