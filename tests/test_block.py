import unittest

import numpy as np

from quantization import layernorm_exact, layernorm_approx, transformer_block_quantized


class BlockTests(unittest.TestCase):
    def test_layernorm_approx_close(self) -> None:
        x = np.array([1.0, -1.0, 0.5, -0.5], dtype=np.float32)
        exact = layernorm_exact(x)
        approx = layernorm_approx(x)
        self.assertLessEqual(float(np.max(np.abs(exact - approx))), 0.1)

    def test_block_deterministic(self) -> None:
        input_vec = np.array([0.2, -0.1], dtype=np.float32)
        qkv_weight = np.array(
            [[0.5, -0.2, 0.1, 0.3, -0.4, 0.2], [0.1, 0.4, -0.3, 0.2, 0.5, -0.1]],
            dtype=np.float32,
        )
        o_weight = np.array([[0.2, -0.3], [0.4, 0.1]], dtype=np.float32)
        fc1_weight = np.array(
            [[0.2, -0.1, 0.3, 0.0], [0.1, 0.4, -0.2, 0.5]], dtype=np.float32
        )
        fc2_weight = np.array(
            [[0.2, 0.1], [-0.1, 0.3], [0.4, -0.2], [0.0, 0.5]],
            dtype=np.float32,
        )

        first = transformer_block_quantized(
            input_vec, qkv_weight, o_weight, fc1_weight, fc2_weight, 8
        )
        second = transformer_block_quantized(
            input_vec, qkv_weight, o_weight, fc1_weight, fc2_weight, 8
        )
        np.testing.assert_allclose(first, second, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
