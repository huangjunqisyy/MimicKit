import unittest

import torch

from util import numeric_guard


class NumericGuardTests(unittest.TestCase):
    def test_assert_finite_tensor_accepts_finite_values(self):
        x = torch.tensor([1.0, -2.0, 3.5], dtype=torch.float32)

        numeric_guard.assert_finite_tensor("finite_tensor", x)

    def test_assert_finite_tensor_raises_for_nan_and_inf(self):
        x = torch.tensor([0.0, float("nan"), float("inf")], dtype=torch.float32)

        with self.assertRaisesRegex(ValueError, "bad_tensor contains non-finite values"):
            numeric_guard.assert_finite_tensor("bad_tensor", x)

    def test_nonfinite_row_helpers_report_bad_rows(self):
        x = torch.tensor(
            [
                [1.0, 2.0],
                [float("nan"), 5.0],
                [7.0, float("inf")],
            ],
            dtype=torch.float32,
        )

        row_ids = numeric_guard.nonfinite_row_indices(x)
        stats = numeric_guard.format_row_stats(x, row_ids)

        self.assertTrue(torch.equal(row_ids, torch.tensor([1, 2])))
        self.assertIn("rows=[1, 2]", stats)

if __name__ == "__main__":
    unittest.main()
