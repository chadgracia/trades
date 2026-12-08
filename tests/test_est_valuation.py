"""Est. Valuation in the grid's Gross cell for deals with no price (buy and sell)."""
import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
if "boto3" not in sys.modules:
    try:
        import boto3  # noqa: F401
    except ImportError:
        sys.modules["boto3"] = types.SimpleNamespace(client=lambda *a, **k: None)

import lambda_function as lf  # noqa: E402


class EstValuation(unittest.TestCase):
    def test_field_id(self):
        self.assertEqual(lf.EST_VAL_FIELD, "custom_label_4009563")

    def test_parse_billions(self):
        self.assertEqual(lf.est_val_billions("10"), 10.0)
        self.assertEqual(lf.est_val_billions(9.5), 9.5)
        self.assertEqual(lf.est_val_billions("1,250"), 1250.0)

    def test_parse_none(self):
        for v in (None, "", "0", 0, "None", "abc", -1):
            self.assertIsNone(lf.est_val_billions(v), v)

    def test_cell(self):
        html = lf.est_val_cell_html(10.0)
        self.assertIn("Est. ~$10.0B", html)
        self.assertIn("Estimated valuation (no price yet)", html)
        self.assertEqual(lf.est_val_cell_html(None), "")

    def test_gated_overrides_price_cells(self):
        # The gate branch reassigns gross_display after the Est. Valuation step,
        # so gated HTML never carries the estimate.
        src = open(lf.__file__).read()
        ev = src.index("gross_display = est_val_cell_html(_ev)")
        gate = src.index("net_display = gross_display = dg_ph(DG_PH_PRICE)")
        self.assertLess(ev, gate)

    def test_not_in_data_feed(self):
        src = open(lf.__file__).read()
        start = src.index("def feed_row")
        end = src.index("\ndef ", start + 10)
        self.assertNotIn("est_val", src[start:end])


if __name__ == "__main__":
    unittest.main()
