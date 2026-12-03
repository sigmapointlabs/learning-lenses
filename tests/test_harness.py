import unittest
from importlib.util import find_spec
from math import log

from learning_lenses.distributions import Trial
from learning_lenses.harness import score_panel


@unittest.skipUnless(find_spec("lm_eval"), "install the harness extra")
class HarnessIntegration(unittest.TestCase):
    def test_original_probabilities_and_request_grouping(self):
        from lm_eval.api.instance import Instance

        class Backend:
            @staticmethod
            def tok_encode(text):
                return list(map(ord, text))

            def loglikelihood(self, requests):
                self.requests = requests
                return [(log(0.25), True), (log(0.125), False)] * 2

        cases = [
            Trial(
                "w",
                i,
                "11",
                "natural",
                "An answer would be",
                {"a": " A", "b": " B"},
                "a",
            )
            for i in ("one", "two")
        ]
        model = Backend()
        first, second = score_panel(model, cases)
        self.assertTrue(all(isinstance(req, Instance) for req in model.requests))
        self.assertEqual([req.doc_id for req in model.requests], [0, 0, 1, 1])
        self.assertEqual([req.idx for req in model.requests], [0, 1, 0, 1])
        self.assertEqual(first.log2_probabilities, {"a": -2, "b": -3})
        self.assertEqual(first.loss.total, 2)
        self.assertGreater(first.loss.admissibility, 1)
        self.assertEqual(second.greedy_outcomes, {"a"})
