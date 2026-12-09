from __future__ import annotations

import os
import sys
import types
import unittest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if "tinyvllm" not in sys.modules:
    _pkg = types.ModuleType("tinyvllm")
    _pkg.__path__ = [os.path.join(_REPO_ROOT, "tinyvllm")]
    sys.modules["tinyvllm"] = _pkg


class KLVerifiedCompactionTests(unittest.TestCase):
    def test_prompts_and_best_verified_core_selector(self):
        from tinyvllm.lora import (
            build_discrepancy_repair_prompt,
            build_initial_symbolic_compaction_prompt,
            select_best_verified_core,
        )

        p0 = build_initial_symbolic_compaction_prompt("MANUAL BODY", max_words=280)
        self.assertIn("<= 280 words", p0)
        self.assertIn("MANUAL BODY", p0)

        pr = build_discrepancy_repair_prompt(
            "MANUAL BODY",
            "DRAFT KERNEL",
            [{"vignette": "Age 80, Albumin 2.8", "full_output": "R3_MOD", "compact_output": "R2_MILD"}],
            max_words=320,
        )
        self.assertIn("Age 80, Albumin 2.8", pr)
        self.assertIn("DRAFT KERNEL", pr)

        res = select_best_verified_core(
            [("draft_v0", 310, 0.75), ("repaired_v1", 345, 0.95), ("repaired_v2", 360, 0.95)],
            original_tokens=3800,
            initial_agreement=0.75,
        )
        self.assertEqual(res.compact_text, "repaired_v1")
        self.assertEqual(res.repair_rounds_used, 1)
        self.assertAlmostEqual(res.repaired_self_audit_agreement, 0.95)
        self.assertLess(res.token_keep_ratio, 0.10)

    def test_sealed_n200_eval_suites_disjoint_and_rule_complete(self):
        import json
        from collections import Counter
        from experiments.cross_domain_prefix_lora.domain_sop_contracts import build_and_verify_cross_domain_dataset
        from experiments.hierarchical_cache_bench.large_scale_n200_med_legal_and_ku78_moe_study import (
            _build_sealed_n200_eval_suite,
        )

        ds = build_and_verify_cross_domain_dataset()
        for dom, expected_rules, rule_key in (
            ("med_triage", {"MED-R01", "MED-R02", "MED-R03", "MED-R04", "MED-R05"}, "rule_id"),
            ("legal_compliance", {"LEG-R01", "LEG-R02", "LEG-R03", "LEG-R04", "LEG-R05", "LEG-R06"}, "primary_rule"),
        ):
            forb = {json.dumps(x["input"], sort_keys=True) for x in ds["public_bundle"][dom]["seeds"]}
            forb.update(json.dumps(x["input"], sort_keys=True) for x in ds["public_bundle"][dom]["unlabeled"])
            forb.update(json.dumps(x["input"], sort_keys=True) for x in ds["public_bundle"][dom]["blind_test_inputs"])
            suite = _build_sealed_n200_eval_suite(dom, forb)
            self.assertEqual(len(suite), 200)
            sigs = {json.dumps(x["input"], sort_keys=True) for x in suite}
            self.assertEqual(len(sigs), 200)
            self.assertTrue(sigs.isdisjoint(forb))
            rule_counts = Counter(x["expected"][rule_key] for x in suite)
            self.assertEqual(set(rule_counts.keys()), expected_rules)


if __name__ == "__main__":
    unittest.main()
