import unittest
from .support_diagnostics import interval_support


class SupportChecks(unittest.TestCase):
    def test_boundaries_included(self):
        self.assertTrue(interval_support([10,20],20)['in_range'])
        self.assertTrue(interval_support([10,20],10)['in_range'])
        self.assertFalse(interval_support([10,20],21)['in_range'])
        self.assertTrue(interval_support([10,20],21)['above_max'])
        self.assertTrue(interval_support([10,20],9)['below_min'])

    def test_rejects_empty_or_nonfinite_reference(self):
        for values in ([],[float('nan')],[float('inf')]):
            with self.assertRaises(ValueError):interval_support(values,2)


if __name__=='__main__':unittest.main()
