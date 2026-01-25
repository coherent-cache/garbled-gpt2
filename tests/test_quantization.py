import unittest

import numpy as np

from quantization import (
    dequantize,
    mse,
    quantize_symmetric,
    round_half_away_from_zero,
    top1_mismatch,
)


class QuantizationTests(unittest.TestCase):
    def test_round_half_away_from_zero(self) -> None:
        values = np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float32)
        rounded = round_half_away_from_zero(values)
        expected = np.array([-2.0, -1.0, 1.0, 2.0], dtype=np.float32)
        np.testing.assert_array_equal(rounded, expected)

    def test_quantize_symmetric_int4(self) -> None:
        tensor = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
        qt = quantize_symmetric(tensor, 4)
        np.testing.assert_array_equal(qt.values, np.array([-7, 0, 7], dtype=np.int8))

        deq = dequantize(qt)
        np.testing.assert_allclose(deq, tensor, rtol=0, atol=1e-6)

    def test_quantize_clipping(self) -> None:
        tensor = np.array([2.0, -2.0], dtype=np.float32)
        qt = quantize_symmetric(tensor, 4)
        np.testing.assert_array_equal(qt.values, np.array([7, -7], dtype=np.int8))

    def test_metrics(self) -> None:
        a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        b = np.array([1.0, 2.5, 2.5], dtype=np.float32)
        self.assertAlmostEqual(mse(a, b), (0.0 + 0.25 + 0.25) / 3.0)
        self.assertTrue(top1_mismatch(a, b))


if __name__ == "__main__":
    unittest.main()
