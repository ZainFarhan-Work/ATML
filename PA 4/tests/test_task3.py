"""Task 3 CPU tests: exact speculative sampler on a Markov toy (chi-square) + negative control; helpers.  python -m unittest tests.test_task3 -v"""
import unittest
import torch
from task3_speculative.sampler.validate import chi2_run
from task3_speculative.sampler.speculative import speculative_generate, summarize_rounds
from task3_speculative.sampler.adapters import ToyAdapter
from task3_speculative.data import extract_math, math_correct, short_scores


class T(unittest.TestCase):
    def test_chi2_correct_and_control(self):
        for gamma in (1, 2):
            c = chi2_run(20000, gamma, "positive"); n = chi2_run(20000, gamma, "p")
            self.assertGreater(c["min_expected"], 10); self.assertGreaterEqual(c["p_value"], 0.01)
            self.assertLess(n["p_value"], 0.01)

    def test_self_draft_accepts_everything(self):
        L = torch.log(torch.tensor([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.3, 0.3, 0.4]]))
        a, b = ToyAdapter(L), ToyAdapter(L); gen = torch.Generator().manual_seed(1)
        r = speculative_generate(a, b, [0], 3, 12, set(), gen, ignore_eos=True)
        s = summarize_rounds(r["rounds"]); self.assertEqual(len(r["tokens"]), 12); self.assertEqual(s["accepted_over_proposed"], 1.0)

    def test_truncation_and_eos(self):
        L = torch.log(torch.tensor([[0.2, 0.3, 0.5], [0.3, 0.4, 0.3], [0.3, 0.3, 0.4]]))
        gen = torch.Generator().manual_seed(2)
        for g in (1, 2, 5):
            r = speculative_generate(ToyAdapter(L), ToyAdapter(L.flip(0)), [0], g, 7, set(), gen, ignore_eos=True); self.assertEqual(len(r["tokens"]), 7)
            r = speculative_generate(ToyAdapter(L), ToyAdapter(L.flip(0)), [0], g, 50, {2}, gen)
            self.assertTrue(r["tokens"][-1] == 2 or len(r["tokens"]) == 50); self.assertNotIn(2, r["tokens"][:-1])

    def test_answer_extraction(self):
        self.assertEqual(extract_math("so \\boxed{1,234}."), "1234"); self.assertTrue(math_correct("The answer is 18.", "18")[0])
        self.assertTrue(short_scores("May.", "May")[0]); self.assertFalse(short_scores("The month is May", "May")[0]); self.assertTrue(short_scores("The month is May", "May")[1])


if __name__ == "__main__":
    unittest.main()
