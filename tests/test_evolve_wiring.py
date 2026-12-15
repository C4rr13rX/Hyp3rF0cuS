import unittest
import numpy as np
from hyp3rf0cus.wiring import encode, ROUTES, N, apply_graph, signals


class WiringTest(unittest.TestCase):
    def sample(self, g, lane=0):
        return dict(
            generation=g,
            lane=lane,
            truth="Y",
            diff=0.1,
            votes={k: ("Y" if k == "static" else "N") for k in ROUTES},
        )

    def test_future_outcomes_cannot_change_earlier_votes(self):
        rows = [self.sample(i) for i in range(4)]
        f, _ = encode(rows)
        rows[2]["truth"] = "N"
        g, _ = encode(rows)
        np.testing.assert_array_equal(f[:3], g[:3])
        self.assertFalse(np.array_equal(f[3], g[3]))

    def test_no_lane_crossover_or_compressed_gap(self):
        _, h = signals([self.sample(1), self.sample(2, 1), self.sample(3)])
        self.assertFalse(h[:2].any())
        self.assertFalse(h[2, 0].any())
        self.assertEqual(h[2, 1, 1], 1)

    def test_inhibition_and_reversal(self):
        rows = [self.sample(1), self.sample(2)]
        graph = np.zeros((3, N, 1 + 4 * N))
        graph[0, 0, 1 + N + 1] = 1
        apply_graph(rows, graph)
        self.assertEqual(rows[0]["votes"]["evolved"], "Y")
        self.assertEqual(rows[1]["votes"]["evolved"], "N")
        self.assertEqual(rows[1]["votes"]["noDelay"], "Y")
        self.assertEqual(rows[1]["votes"]["reverse"], "Y")

    def test_reject_out_of_order(self):
        with self.assertRaises(ValueError):
            signals([self.sample(2), self.sample(1)])
