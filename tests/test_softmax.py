import unittest

import numpy as np

from quantization import softmax_approx, softmax_exact


class SoftmaxApproxTests(unittest.TestCase):
    def test_softmax_approx_bounds(self) -> None:
        x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)
        approx = softmax_approx(x)
        exact = softmax_exact(x)

        self.assertEqual(approx.shape, exact.shape)
        self.assertTrue(np.all(approx >= 0.0))
        self.assertAlmostEqual(float(np.sum(approx)), 1.0, places=3)
        self.assertLessEqual(float(np.max(np.abs(approx - exact))), 0.05)

    def test_softmax_deterministic(self) -> None:
        x = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        first = softmax_approx(x)
        second = softmax_approx(x)
        np.testing.assert_allclose(first, second, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
