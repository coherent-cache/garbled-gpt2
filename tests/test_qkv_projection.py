import unittest

import numpy as np

from quantization import qkv_from_concat, quantized_linear


class QkvProjectionTests(unittest.TestCase):
    def test_qkv_from_concat(self) -> None:
        input_vec = np.array([1.0, -1.0], dtype=np.float32)
        weight_mat = np.array(
            [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]],
            dtype=np.float32,
        )

        q_expected = quantized_linear(input_vec, weight_mat[:, :2], 8)
        k_expected = quantized_linear(input_vec, weight_mat[:, 2:4], 8)
        v_expected = quantized_linear(input_vec, weight_mat[:, 4:6], 8)

        q_out, k_out, v_out = qkv_from_concat(input_vec, weight_mat, 8)
        np.testing.assert_allclose(q_out, q_expected, rtol=0, atol=1e-6)
        np.testing.assert_allclose(k_out, k_expected, rtol=0, atol=1e-6)
        np.testing.assert_allclose(v_out, v_expected, rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
