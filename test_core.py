import tempfile
import unittest
from pathlib import Path

from ledger import read_trades, record_trade
from signals import select_signal


class SignalTests(unittest.TestCase):
    def test_buy_short_and_abstain(self):
        self.assertEqual(select_signal(.60, .55), ("BUY", .60))
        self.assertEqual(select_signal(.40, .55), ("SHORT", .60))
        self.assertEqual(select_signal(.51, .55), ("NO TRADE", .51))

    def test_invalid_probabilities_and_thresholds(self):
        for value in [-1, 2, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                select_signal(value, .55)
        for value in [.49, .50, 1.1, float('nan')]:
            with self.assertRaises(ValueError):
                select_signal(.6, value)


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'nested' / 'trades.db'

    def test_empty_ledger_contains_no_fabricated_positions(self):
        self.assertEqual(read_trades(self.path), [])

    def test_persistence_and_duplicate_prevention(self):
        self.assertTrue(record_trade(self.path, 'TCS.NS', '2026-12-07', 'BUY', .6, 100, 2))
        self.assertFalse(record_trade(self.path, 'TCS.NS', '2026-12-07', 'SHORT', .7, 105, 3))
        rows = read_trades(self.path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['entry_price'], 100)
        self.assertEqual(rows[0]['quantity'], 2)
        self.assertTrue(record_trade(self.path, 'INFY.NS', '2026-12-07', 'SHORT', .6, 100))

    def test_bad_positions_are_rejected(self):
        for signal, confidence, price, quantity in [('NO TRADE', .6, 100, 1), ('BUY', 2, 100, 1), ('BUY', .6, 0, 1), ('BUY', .6, 100, 0), ('BUY', .6, float('nan'), 1)]:
            with self.assertRaises(ValueError):
                record_trade(self.path, 'TCS.NS', '2026-12-07', signal, confidence, price, quantity)


if __name__ == '__main__':
    unittest.main()
