import unittest
from hyp3rf0cus import ScopePolicy, optimize, Objective, Metric
from hyp3rf0cus.__main__ import problem


def paired(start, benefit=True):
    return [
        dict(
            scope={"task": name},
            trial=i,
            losses=dict(baseline=2, variant=1 if benefit and name == "A" else 3),
        )
        for name in ("A", "B")
        for i in range(start, start + 8)
    ]


class ScopeTests(unittest.TestCase):
    def test_isolate(self):
        policy = ScopePolicy().fit(paired(0), paired(10))
        self.assertEqual(policy.choose({"task": "A"}), "variant")
        for name in ["B", "unseen"]:
            self.assertEqual(policy.choose({"task": name}), "baseline")

    def test_no_cross_split_duplicates(self):
        with self.assertRaises(ValueError):
            ScopePolicy().fit(paired(0), paired(7))

    def test_confirmation_veto(self):
        self.assertFalse(ScopePolicy().fit(paired(0), paired(10, False)).rules)
        self.assertFalse(ScopePolicy().fit(paired(0), paired(10)[:4]).rules)

    def test_live_reversal(self):
        p = ScopePolicy(window=3).fit(paired(0), paired(10))
        for i in range(3):
            p.observe({"task": "A"}, 100 + i, 1, 2)
        self.assertEqual(p.choose({"task": "A"}), "baseline")

    def test_invalid_rollback(self):
        p = ScopePolicy().fit(paired(0), paired(10))
        self.assertEqual(
            p.observe({"task": "A"}, 100, 1, None, valid=False), "baseline"
        )

    def test_batch(self):
        b, o, e, p = problem("valley")
        settings = dict(preview=p, seed=682, differential=True)
        a = optimize(b, o, e, **settings)
        z = optimize(
            b,
            o,
            e,
            evaluate_batch=lambda rows: map(e, rows),
            preview_batch=lambda rows: map(p, rows),
            **settings,
        )
        self.assertEqual(a, z)
        with self.assertRaises(ValueError):
            optimize(b, o, e, evaluate_batch=lambda rows: [])

    def test_motion(self):
        b = {"x": (-2, 2), "y": (-2, 2)}
        o = Objective({"loss": Metric()})

        def f(p):
            return dict(loss=(p["x"] - 0.2) ** 2 + (p["y"] + 1) ** 2)

        better = optimize(b, o, f, quadratic=True)
        self.assertLess(better["best"]["metrics"]["loss"], 1e-16)
        self.assertTrue(any(r["quadratic_proposed"] for r in better["history"]))
        b, o, e, p = problem("box")
        self.assertEqual(optimize(b, o, e), optimize(b, o, e, quadratic=True))
