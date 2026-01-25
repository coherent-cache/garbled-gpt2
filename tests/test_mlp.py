import unittest

import numpy as np

from quantization import gelu_exact, gelu_piecewise, mlp_quantized


class MlpTests(unittest.TestCase):
    def test_gelu_piecewise_close(self) -> None:
        x = np.array([-3.0, -1.0, 0.0, 1.0, 3.0], dtype=np.float32)
        exact = gelu_exact(x)
        approx = gelu_piecewise(x)
        self.assertLessEqual(float(np.max(np.abs(exact - approx))), 0.05)

    def test_mlp_quantized_deterministic(self) -> None:
        input_vec = np.array([0.5, -1.0], dtype=np.float32)
        fc1_weight = np.array([[1.0, 2.0, -1.0], [0.5, -0.5, 1.0]], dtype=np.float32)
        fc2_weight = np.array([[1.0, -1.0], [0.25, 0.5], [2.0, 0.0]], dtype=np.float32)

        first = mlp_quantized(input_vec, fc1_weight, fc2_weight, 8)
        second = mlp_quantized(input_vec, fc1_weight, fc2_weight, 8)
        np.testing.assert_allclose(first, second, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
