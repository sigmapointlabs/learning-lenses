import re
import string
import unittest

from learning_lenses.distributions import pair_representations
from learning_lenses.oracles import entropy_bits
from lenses import composition, generalization, relevance, retention


class ExtractedLenses(unittest.TestCase):
    def test_qa2_worlds_pair_and_rewire(self):
        cases = list(composition.panel(worlds=2))
        pairs = pair_representations(
            [trial for trial, _ in cases], "natural", "symbolic"
        )
        self.assertEqual(len(pairs), 128)
        lookup = {trial.key: trial for trial, _ in cases}
        for trial, oracle in cases:
            arm = trial.condition
            if arm in ("00", "10", "01", "11"):
                self.assertEqual(entropy_bits(oracle), 0 if arm == "11" else 2)
            if arm.startswith("flip"):
                initial = lookup[trial.world, trial.item, "11", trial.representation]
                self.assertNotEqual(initial.truth, trial.truth)
            for partner in ("00", "10", "01", "11", "flip_a", "flip_b"):
                if not arm.startswith("direct"):
                    paired = lookup[
                        trial.world, trial.item, partner, trial.representation
                    ]
                    self.assertEqual(
                        sorted(trial.context.split()), sorted(paired.context.split())
                    )

    def test_relevance_oracle_resolves_independent_evidence(self):
        cases = list(relevance.panel(list(string.ascii_letters), worlds=1))
        self.assertEqual(len(cases), 96)
        expected = {"00": 4, "10": 3, "01": 1, "11": 0, "class_flip": 0, "map_flip": 0}
        for trial, oracle in cases:
            self.assertEqual(entropy_bits(oracle), expected[trial.condition])
            self.assertIn(trial.truth, trial.relevant)

    def test_retention_and_held_out_builders(self):
        def encode(text):
            return re.findall(r"\w+|[^\w\s]|\n", text)

        aliases = list(string.ascii_letters)
        ret = list(retention.panel(encode, aliases, worlds=1))
        gen = list(generalization.panel(encode, aliases, worlds=1))
        self.assertEqual((len(ret), len(gen)), (96, 192))
        self.assertEqual({len(x.relevant) for x in ret + gen}, {8})
        self.assertEqual({len(x.continuations) for x in ret + gen}, {16})
