import unittest
from hyp3rf0cus import Metric, Objective, Router, optimize
from hyp3rf0cus.__main__ import problem
from hyp3rf0cus.search import features
import numpy as np


class EngineTests(unittest.TestCase):
    def test_rank(self):
        obj = Objective(dict(score=Metric(maximize=True), cost=Metric(limit=5)))
        self.assertEqual(
            obj.best({"a": dict(score=7, cost=6), "b": dict(score=2, cost=5)}), "b"
        )
        for bad in ({"cost": 5}, {"score": float("nan"), "cost": 1}):
            with self.assertRaises(ValueError):
                obj.vector(bad)

    def test_constraints(self):
        for name in ("valley", "box"):
            b, o, e, p = problem(name)
            calls = []

            def count(x):
                calls.append(x)
                return e(x)

            result = optimize(b, o, count, preview=p, seed=682)
            self.assertEqual(len(calls), 384)
            self.assertTrue(result["feasible"])
            self.assertEqual(result, optimize(b, o, e, preview=p, seed=682))
            self.assertTrue(result["history"][-1]["effects"])
            if name == "box":
                self.assertLessEqual(result["best"]["metrics"]["area"], 150)

    def test_rejections(self):
        b, o, e, p = problem("valley")
        with self.assertRaises(ValueError):
            optimize({"x": (2, 1)}, o, e)
        with self.assertRaises(ValueError):
            Metric(0)
        self.assertEqual(features(np.ones((2, 26))).shape, (2, 26))

    def test_batched_feedback(self):
        r = Router([0.6, 0.4])
        r.predict("a", [1, 1], [-1, -1])
        r.predict("b", [1, 1], [1, 1])
        with self.assertRaises(ValueError):
            r.observe({"a": [1, 1]})
        self.assertEqual(r.memory, {})
        with self.assertRaises(ValueError):
            r.predict("b", [0, 0], [0, 0])
        result = r.observe({"a": [-1, -1], "b": [0, 0]})
        self.assertEqual(len(result), 1)
        self.assertEqual(r.memory, {"a": ["Y"]})

    def test_node_contract(self):
        log = []

        def call(route, body):
            log.append((route, body))
            return {"consolidated": True}

        r = Router([1.0], call)
        r.predict("a", [2], [-1])
        r.predict("b", [1], [3])
        self.assertEqual(len(log), 6)
        self.assertTrue(all(k == "predict/multi" for k, v in log))
        r.observe({"a": [1], "b": [-1]})
        self.assertEqual(len(log), 8)
        self.assertEqual(log[-1][1]["outcome_pool"], 10)
