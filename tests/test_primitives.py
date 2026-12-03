import unittest
from dataclasses import replace
from fractions import Fraction
from itertools import permutations
from math import inf, log2

from learning_lenses.distributions import Trial, pair_representations
from learning_lenses.harness import validate_candidates
from learning_lenses.interventions import factorial, reversal
from learning_lenses.metrics import coding_loss, event_log2
from learning_lenses.oracles import entropy_bits, posterior
from learning_lenses.statistics import (
    bootstrap_worlds,
    paired_world_effects,
    trajectory_differences,
)


class Primitives(unittest.TestCase):
    def test_chain_rule_keeps_invalid_mass(self):
        scores = {k: log2(v) for k, v in {"a": 1 / 64, "b": 7 / 64, "c": 3 / 8}.items()}
        loss = coding_loss(scores, "a", ["a", "b"])
        for actual, expected in zip(
            (loss.admissibility, loss.relevance, loss.discrimination, loss.total),
            (1, 2, 3, 6),
        ):
            self.assertAlmostEqual(actual, expected)
        self.assertIsNone(event_log2({"a": -inf}, ["a"], given=["a"]))
        with self.assertRaises(ValueError):
            coding_loss({"a": 0, "b": 0}, "a")

    def test_factorial_and_reversal_directions(self):
        e = factorial(2, 2, 2, 0)
        self.assertEqual(e.interaction, 2)
        self.assertEqual(
            (e.a_without_b, e.a_with_b, e.b_without_a, e.b_with_a), (0, 2, 0, 2)
        )
        self.assertEqual(reversal(-1, -3, -4, -1), (2, 3))

    def test_weighted_oracle(self):
        result = posterior(
            range(4),
            lambda state: state % 2,
            consistent=lambda state: state != 0,
            weight=lambda state: state,
        )
        self.assertEqual(result, {0: Fraction(1, 3), 1: Fraction(2, 3)})
        exact = posterior(permutations(range(4)), lambda state: state[0])
        self.assertEqual(entropy_bits(exact), 2)

    def test_pairing_and_token_event_overlap(self):
        a = Trial("w", "i", "11", "natural", "ctx", {"a": " a", "b": " b"}, "a")
        b = replace(a, representation="symbolic", continuations={"a": " x", "b": " z"})
        self.assertEqual(pair_representations([b, a], "natural", "symbolic"), [(a, b)])
        with self.assertRaisesRegex(ValueError, "outcome space"):
            pair_representations([a, replace(b, truth="b")], "natural", "symbolic")
        validate_candidates(a, lambda text: list(map(ord, text)))
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_candidates(
                replace(a, continuations={"a": " a", "b": " abc"}),
                lambda t: list(map(ord, t)),
            )
        with self.assertRaisesRegex(ValueError, "boundary"):
            validate_candidates(a, lambda text: [len(text)])

    def test_world_pairing_and_simultaneous_bootstrap(self):
        a = {("w1", "i1"): 2.0, ("w1", "i2"): 4.0, ("w2", "i1"): 8.0}
        b = {k: 1.0 for k in a}
        effect = paired_world_effects(a, b)
        self.assertEqual(effect, {"w1": 2.0, "w2": 7.0})
        values = trajectory_differences(
            {0: effect, 1: {"w1": 1.0, "w2": 3.0}},
            {0: effect, 1: {"w1": 3.0, "w2": 5.0}},
        )
        estimate = bootstrap_worlds(values, seed=1, simultaneous=True)[0, 1]
        self.assertEqual(
            (estimate.mean, estimate.interval, estimate.positive_worlds), (2, (2, 2), 2)
        )
        with self.assertRaisesRegex(ValueError, "same world"):
            paired_world_effects(a, {("other", "i"): 0.0})
