from __future__ import annotations

import unittest

from experiments.hierarchical_cache_bench.public_mem_contracts import (
    compute_token_f1_and_containment,
    exact_mcnemar_two_sided_p,
    load_verified_public_mem_bundle,
     parse_self_study_qa_pairs,
    partition_locomo_into_10_slices,
)


class PublicMemContractsUnitTests(unittest.TestCase):
    def test_blind_contexts_exclude_all_oracle_fields_and_hash_matches(self):
        bundle = load_verified_public_mem_bundle()
        blind = bundle["blind_contexts"]
        oracles = bundle["sealed_oracles"]

        self.assertEqual(len(blind["longmemeval_ku20_blind_contexts"]), 20)
        self.assertEqual(len(oracles["longmemeval_ku20_oracles"]), 20)
        self.assertEqual(len(oracles["locomo_conv30_81_oracles"]), 81)

        for item in blind["longmemeval_ku20_blind_contexts"]:
            self.assertEqual(sorted(item.keys()), ["id", "sessions"])
            for sess in item["sessions"]:
                for t in sess["turns"]:
                    self.assertEqual(sorted(t.keys()), ["content", "role"])

        loc_blind = blind["locomo_conv30_19sessions_blind_context"]
        self.assertNotIn("qa", loc_blind)
        self.assertNotIn("observation", loc_blind)
        self.assertNotIn("session_summary", loc_blind)
        slices_10 = partition_locomo_into_10_slices(loc_blind)
        self.assertEqual(len(slices_10), 10)
        self.assertEqual([s["slice_pos"] for s in slices_10], [10 * i for i in range(1, 11)])

    def test_scoring_and_self_study_parser(self):
        r1 = compute_token_f1_and_containment("FINAL_ANSWER: 4", "four")
        self.assertEqual(r1["f1"], 1.0)
        self.assertTrue(r1["contains"])

        r2 = compute_token_f1_and_containment("FINAL_ANSWER: 25:50", "25 minutes and 50 seconds (or 25:50)")
        self.assertTrue(r2["contains"])

        parsed = parse_self_study_qa_pairs("Q1: How many cats do I have?\nA1: 2\nQ2: Where did Rachel move?\nA2: the suburbs")
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[1][1], "the suburbs")

    def test_full_78_longmemeval_ku_bundle_zero_leak_and_mcnemar(self):
        from pathlib import Path

        ku78_dir = Path(__file__).resolve().parent / "data/public_mem_ku78_full"
        bundle = load_verified_public_mem_bundle(ku78_dir)
        blind_list = bundle["blind_contexts"]["longmemeval_ku78_blind_contexts"]
        oracle_list = bundle["sealed_oracles"]["longmemeval_ku78_oracles"]
        self.assertEqual(len(blind_list), 78)
        self.assertEqual(len(oracle_list), 78)
        self.assertEqual(sum(1 for x in oracle_list if x["has_session1_prior_belief"]), 70)
        for item in blind_list:
            self.assertEqual(sorted(item.keys()), ["id", "sessions"])
            for s in item["sessions"]:
                for t in s["turns"]:
                    self.assertEqual(sorted(t.keys()), ["content", "role"])

        mc = exact_mcnemar_two_sided_p([True] * 20 + [False] * 10, [False] * 20 + [False] * 10)
        self.assertEqual(mc["a_only"], 20)
        self.assertEqual(mc["b_only"], 0)
        self.assertLess(mc["two_sided_p"], 1e-5)


if __name__ == "__main__":
    unittest.main()
