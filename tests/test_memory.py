import unittest
import numpy as np
from hyp3rf0cus import ResidualMemory


class MemoryTests(unittest.TestCase):
    def test_predict_before_observe(self):
        model = ResidualMemory([1])
        args = ([[1], [-1]], [[0], [0]], [[0], [0]])
        actual = np.array([[1.0], [-1.0]])
        for _ in range(3):
            np.testing.assert_array_equal(model.predict(*args), [0, 0])
            model.observe(*args, actual)
        actual[:] = 0
        for _ in range(2):
            np.testing.assert_allclose(model.predict(*args), [1, -1], atol=0.001)

    def test_window_and_controls(self):
        for mode in ("attention", "uniform", "recent", "shuffled"):
            model = ResidualMemory([1, 2], window=3, mode=mode)
            args = ([[1]], [[0, 0]], [[1, 1]])
            model.observe(*args, [[20, 20]])
            for _ in range(3):
                model.observe(*args, [[1, 1]])
            np.testing.assert_allclose(model.predict(*args), [3])

    def test_validation(self):
        model = ResidualMemory([1])
        model.observe([[1]], [[1]], [[1]], [[1]])
        for edit in ([], [[1, 1]], [[np.nan]]):
            with self.assertRaises(ValueError):
                model.predict(edit, [[1]], [[1]])
        with self.assertRaises(ValueError):
            model.observe([[1]], [[1]], [[1]], [[np.inf]])
        self.assertEqual(model.generation, 1)

    def test_parent_changes_the_effect_of_the_same_move(self):
        model = ResidualMemory([1])
        args = ([[1], [1]], [[0], [0]], [[0], [0]])
        context = dict(parents=[[-1], [0]])
        for _ in range(3):
            model.observe(*args, [[-1], [1]], **context)
        np.testing.assert_allclose(model.predict(*args, **context), [-1, 1], atol=0.003)
        with self.assertRaises(ValueError):
            model.predict(*args)

    def test_group_information_survives_equal_means(self):
        model = ResidualMemory([1])
        args = ([[1], [1]], [[0], [0]], [[0], [0]])
        context = dict(groups=[[[1], [-1]], [[-1], [1]]])
        for _ in range(3):
            model.observe(*args, [[1], [-1]], **context)
        np.testing.assert_allclose(model.predict(*args, **context), [1, -1], atol=0.001)
        for group in ([], [[[1], [0]], [[0], [0]]], np.zeros((2, 3, 1))):
            with self.assertRaises(ValueError):
                model.predict(*args, groups=group)

    def test_combined_schema_stable_after_invalid_observation(self):
        model = ResidualMemory([1])
        args = ([[1, 0]], [[0]], [[0]])
        ctx = dict(parents=[[2, 1]], groups=[[[1], [-1]]])
        with self.assertRaises(ValueError):
            model.observe(*args, [[np.nan]], **ctx)
        self.assertIsNone(model.schema)
        model.observe(*args, [[2]], **ctx)
        self.assertEqual(model.past[0][0].shape, (1, 9))
        np.testing.assert_allclose(model.past[0][0][0, -3:], [1.5, 0.3, 0])
