import unittest

import numpy as np

from quantization import mse, quantize_symmetric, quantized_linear


class PlaintextLinearTests(unittest.TestCase):
    def setUp(self) -> None:
        self.input_vec = np.array([0.25, -0.5, 0.75], dtype=np.float32)
        self.weight_mat = np.array(
            [[0.1, -0.2], [0.3, 0.4], [-0.5, 0.6]], dtype=np.float32
        )

    def test_quantized_linear_matches_manual(self) -> None:
        for bits in (8, 4):
            q_input = quantize_symmetric(self.input_vec, bits)
            q_weight = quantize_symmetric(self.weight_mat, bits)
            acc = q_input.values.astype(np.int32) @ q_weight.values.astype(np.int32)
            expected = acc.astype(np.float32) * (q_input.scale * q_weight.scale)

            output = quantized_linear(self.input_vec, self.weight_mat, bits)
            np.testing.assert_allclose(output, expected, rtol=0, atol=1e-6)

    def test_quantized_linear_error_bounds(self) -> None:
        float_out = self.input_vec @ self.weight_mat
        int8_out = quantized_linear(self.input_vec, self.weight_mat, 8)
        int4_out = quantized_linear(self.input_vec, self.weight_mat, 4)

        self.assertLessEqual(mse(float_out, int8_out), 1e-3)
        self.assertLessEqual(mse(float_out, int4_out), 5e-2)


if __name__ == "__main__":
    unittest.main()
