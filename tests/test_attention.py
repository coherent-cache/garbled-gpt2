import unittest

import numpy as np

from quantization import attention_dot_product, qkv_from_concat


class AttentionTests(unittest.TestCase):
    def test_attention_dot_product(self) -> None:
        q = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        k = np.array([4.0, -1.0, 2.0], dtype=np.float32)
        expected = 1.0 * 4.0 + 2.0 * -1.0 + 3.0 * 2.0
        self.assertAlmostEqual(attention_dot_product(q, k), expected)

    def test_attention_from_qkv(self) -> None:
        input_vec = np.array([1.0, 0.5], dtype=np.float32)
        weight_mat = np.array(
            [[1.0, 0.0, 0.0, 1.0, 2.0, 0.0], [0.0, 1.0, 1.0, 0.0, 0.0, 2.0]],
            dtype=np.float32,
        )
        q_out, k_out, _ = qkv_from_concat(input_vec, weight_mat, 8)
        score = attention_dot_product(q_out, k_out)
        expected = float(q_out @ k_out)
        self.assertAlmostEqual(score, expected)


if __name__ == "__main__":
    unittest.main()
