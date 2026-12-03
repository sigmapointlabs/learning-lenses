import re
import unittest

from learning_lenses.cli import LENSES, quick_panel, record, summarize
from learning_lenses.harness import Measurement
from learning_lenses.metrics import coding_loss


class QuickSuite(unittest.TestCase):
    def test_default_selection_retains_paired_conditions(self):
        def encode(text):
            return re.findall(r"\w+|[^\w\s]|\n", text)

        counts = {
            "retention": 12,
            "generalization": 24,
            "relevance": 12,
            "composition": 16,
        }
        for lens in LENSES:
            with self.subTest(lens=lens):
                trials = quick_panel(lens, 1, 42, encode)
                self.assertEqual(len(trials), counts[lens])
                measurements = []
                for trial in trials:
                    scores = {key: -6.0 for key in trial.continuations}
                    measurements.append(
                        Measurement(
                            trial,
                            scores,
                            frozenset(),
                            coding_loss(scores, trial.truth, trial.relevant),
                        )
                    )
                self.assertEqual(set(summarize(lens, measurements).values()), {0})
                result = record(measurements[0])
                self.assertEqual(result["answers"], trials[0].continuations)
                self.assertEqual(result["relevant"], list(trials[0].relevant))
                self.assertEqual(result["prompt"], trials[0].context)

    def test_collapsed_aliases_do_not_claim_to_measure_recall(self):
        with self.assertRaisesRegex(ValueError, "distinct single-token"):
            quick_panel("retention", 1, 42, lambda text: [1])
