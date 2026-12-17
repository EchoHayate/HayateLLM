from __future__ import annotations

import unittest

from experiments.hierarchical_cache_bench.true_cache_workloads import (
    build_episodic_24turn_suite,
    build_private_sdk_suite,
    evaluate_sdk_candidate_code,
    score_episodic_answer,
)


class TrueCacheWorkloadsUnitTests(unittest.TestCase):
    def test_private_sdk_and_hierarchical_tasks_pass_references_and_reject_guesses(self):
        suite = build_private_sdk_suite()
        self.assertEqual(len(suite["sdk_test_tasks"]), 8)
        self.assertEqual(len(suite["hierarchical_test_tasks"]), 8)

        for t_spec in suite["sdk_test_tasks"] + suite["hierarchical_test_tasks"]:
            res = evaluate_sdk_candidate_code(t_spec["reference"], t_spec)
            self.assertTrue(res["passed"], f"{t_spec['id']} failed reference: {res}")

            naive_guess = f"def {t_spec['entry_point']}(*args, **kwargs):\n    return None\n"
            bad_res = evaluate_sdk_candidate_code(naive_guess, t_spec)
            self.assertFalse(bad_res["passed"], f"{t_spec['id']} accepted naive None guess!")

    def test_episodic_24turn_suite_answers_absent_from_questions(self):
        ep = build_episodic_24turn_suite()
        self.assertEqual(len(ep["test_questions"]), 16)
        for q_obj in ep["test_questions"]:
            self.assertNotIn(q_obj["answer"].lower(), q_obj["question"].lower())
            self.assertIn(q_obj["answer"], ep["transcript"])
            self.assertTrue(score_episodic_answer(f"Recall...\nFINAL_ANSWER: {q_obj['answer']}", q_obj["answer"]))
            self.assertFalse(score_episodic_answer("FINAL_ANSWER: unknown", q_obj["answer"]))


if __name__ == "__main__":
    unittest.main()
